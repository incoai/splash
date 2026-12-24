// Gemma 4 26B-A4B's target (model/Gemma4.hpp): its 30 layers in llama.cpp's op order,
// on the Qwen targets' prefill/decode loop (QwenTarget::addPrefillLayers),
// the shared paged attention of its two geometries, the Gemma4Ffn ops and the MoE's Gemma routing.
// A layer, its input x the residual stream (hidden[i & 1]):
//   1. normalized = rms(x) * attn_norm; the attention's o_proj rows into attentionOutput (no residual epilogue).
//   2. Gemma4Ffn::addInputs: h = x + rms(o_proj) * post_attention_norm, in place over x, and from rms(h) the dense
//      FFN's input (attentionHidden), the experts' (normalized) and the router's (fullQueries).
//   3. MoE::addRouting of the experts' input, its router reading the router's input.
//   4. Gemma4Ffn::addDense: gate | up (one projection side by side where the pair fuses) into fullPacked, GEGLU into
//      attentionHidden (the dense input, which gate | up has read: dispatches run in order), down into
//      attentionOutput, the attention's rows read already. Not into denseIntermediate: the arena overlays each
//      phase's tensors from one offset (RuntimeArenas.hpp targetArenaLayout), so denseIntermediate is fullPacked's
//      memory, and a GEGLU writing its rows over the gate | up rows other threadgroups still read races run to run.
//   --- the layer's streamed experts load here (QwenTarget::addPrefillLayers) ---
//   5. MoE::addExpertOutputs (no combine), then Gemma4Ffn::addOutput: the layer's output, hidden[(i & 1) ^ 1].
// The rows that outlive step 4 to step 5 are a prefill group's own (RuntimeArenas.hpp targetGroupTensor): h (the
// hidden rows), the experts' input (Normalized), the dense FFN's output (AttentionOutput) and the routing; the
// dense input, router input and gate | up rows are read within steps 2-4 and share the group's scratch.
// A prompt chunk's last layer, when the draft does not capture it, computes each sequence's last row alone past its
// K/V stores (QwenTarget::planOutputRows), as the Qwen targets' do: a decode step, whose head reads every row's
// logits, computes every row. Its steps 2-5 run on the read rows compacted to rows 0..: h over the output rows, the
// layer's output over its input rows, which addReadRows then places.

#include "model/Gemma4.hpp"

#include "model/Gemma4Mtp.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/CpuPrefill.hpp"
#include "ops/Gemma4Ffn.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/Organ.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::model {

std::optional<ops::Projection> denseGateUp(const Gemma4LayerWeights &layer) {
  const std::array<const ops::Projection *, 2> both{&layer.dense.gate, &layer.dense.up};
  return ops::Projection::sideBySide(both);
}

void includeFamilyProjections(QwenTargetGeometry &geometry, const Gemma4Weights &weights) {
  for (const Gemma4LayerWeights &layer : weights.layers)
    if (const std::optional<ops::Projection> gateUp = denseGateUp(layer)) geometry.include(*gateUp);
}

namespace {

// The module names of Gemma 4's MLX conversions (mlx-vlm's gemma4:
// language_model.model.*), whose text model alone the plan reads: their
// vision tower, embed_vision and language_model.mtp.* (an MTP drafter's)
// are no section's source.
constexpr std::string_view kMlxModel = "language_model.model.";
constexpr std::string_view kMlxTable = "language_model.model.embed_tokens";

// A layer's sections in the order loadGemma4Weights reads them
// (GgufImage.cpp Gemma4Gguf's), each named by its source in the checkpoint
// after the layer's prefix, a tensor or a module: the GGUF's names for them
// are attn_norm (input_layernorm), post_attention_norm
// (post_attention_layernorm), ffn_norm (pre_feedforward_layernorm),
// post_ffw_norm_1, pre_ffw_norm_2 and post_ffw_norm_2 (the
// *_feedforward_layernorm_N of each), post_ffw_norm
// (post_feedforward_layernorm), ffn_gate_inp.scale (router.scale, as stored:
// the kernel multiplies by hidden^-1/2), ffn_gate_inp (router.proj) and
// layer_output_scale (layer_scalar). Its norms are the multipliers stored
// (mlx-vlm's RMSNormZeroShift), as the GGUF's are. The routed experts'
// section is named by the layer's prefix alone.
std::vector<gguf::Section> mlxLayerSections(const Gemma4Layout &g, uint32_t index) {
  using Kind = gguf::Section::Kind;
  const std::string p = std::string(kMlxModel) + "layers." + std::to_string(index) + ".";
  const QwenTargetDimensions::AttentionGeometry a = g.attentionGeometry(index);
  const uint64_t hidden = g.hiddenSize;
  std::vector<gguf::Section> sections;
  const auto norm = [&](const char *name, uint64_t width) {
    sections.push_back({Kind::Norm, p + name, width});
  };
  const auto projection = [&](const char *name, uint64_t rows, uint64_t columns) {
    sections.push_back({Kind::Quantized, p + name, rows, columns});
  };
  norm("input_layernorm.weight", hidden);
  projection("self_attn.q_proj", a.queryWidth(), hidden);
  projection("self_attn.k_proj", a.kvWidth(), hidden);
  if (!a.sharedKv) projection("self_attn.v_proj", a.kvWidth(), hidden);
  norm("self_attn.q_norm.weight", a.headDimension);
  norm("self_attn.k_norm.weight", a.headDimension);
  projection("self_attn.o_proj", hidden, a.queryWidth());
  norm("post_attention_layernorm.weight", hidden);
  norm("pre_feedforward_layernorm.weight", hidden);
  projection("mlp.gate_proj", g.intermediateSize, hidden);
  projection("mlp.up_proj", g.intermediateSize, hidden);
  projection("mlp.down_proj", hidden, g.intermediateSize);
  norm("post_feedforward_layernorm_1.weight", hidden);
  norm("pre_feedforward_layernorm_2.weight", hidden);
  norm("router.scale", hidden);
  sections.push_back({Kind::Router, p + "router.proj", g.experts, hidden});
  sections.push_back({Kind::RoutedExperts, p, g.experts, g.expertIntermediateSize});
  norm("post_feedforward_layernorm_2.weight", hidden);
  norm("post_feedforward_layernorm.weight", hidden);
  sections.push_back({Kind::Values, p + "layer_scalar", 1});
  return sections;
}

// A section's sources: its name, but the routed experts' three modules
// (experts.switch_glu.*), the down projection's with router.per_expert_scale
// as its expert scales (mlx-vlm multiplies each kept expert's weight by it,
// as llama.cpp does each expert's down product by the GGUF's
// ffn_down_exps.scale), and the head and the token table, both the tied
// embed_tokens.
std::vector<safetensors::SectionSource> mlxSources(const gguf::Section &section) {
  if (section.kind == gguf::Section::Kind::RoutedExperts) {
    const std::string experts = section.name + "experts.switch_glu.";
    return {{experts + "gate_proj"},
            {experts + "up_proj"},
            {.name = experts + "down_proj", .expertScale = section.name + "router.per_expert_scale"}};
  }
  if (section.name == "output.weight" || section.name == "token_embd.weight") return {{std::string(kMlxTable)}};
  return {{section.name}};
}

} // namespace

// Gemma 4's MLX checkpoints: the GGUF plan's sections but rope_freqs, which
// no checkpoint stores (the full layers' RoPE tables are the layout's:
// GgufImage.cpp Gemma4Gguf), so the head image holds the final norm and the
// tied token table alone; its norms F32, as planTargetImages widens them.
SafetensorsTargetPlan safetensorsTargetPlan(const Gemma4Layout &layout) {
  return {.layerImages = layout.layers,
          .firstMoeLayer = 0,
          .images = [layout](const SafetensorsCheckpoint &checkpoint, gguf::PlanOptions options) {
            if (!checkpoint.find(std::string(kMlxTable) + ".weight"))
              throw WeightStoreError(
                  "the checkpoint holds no Gemma 4 token table: " + std::string(kMlxTable) + " (mlx-vlm's)" +
                  (checkpoint.find("model.embed_tokens.weight") ? "; a text-only mlx-lm conversion (model.*) is not read" : ""));
            std::vector<gguf::Image> images = safetensors::planTargetImages(
                checkpoint, layout, layout.layers, options,
                [&](uint32_t index) { return mlxLayerSections(layout, index); },
                {{gguf::Section::Kind::Norm, std::string(kMlxModel) + "norm.weight", layout.hiddenSize}}, mlxSources);
            // The head image (TargetImages::head) computes logits alone, of
            // whichever rows an output keep-list gathers.
            images[layout.layers].cacheFree = true;
            return SafetensorsTargetPlan::Images{std::move(images), true};
          }};
}

SparseRowStoreOptions streamedTableRows(const Gemma4Layout &) { return {}; }

namespace {

class Gemma4Target final : public QwenTarget {
public:
  Gemma4Target(const Gemma4Weights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
               const ops::ExecutionPlans &operators)
      : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
    // Every layer attends, in one of its two geometries.
    requireLayers(weights.layers.size(), weights.layers.size());
    requireSharedAttention();
    requireDraftRows(false, false);
    if (geometry_.ffnKind != QwenFfnKind::SparseMoe || !geometry_.parallelDenseFfn || !geometry_.sandwichNorms ||
        !geometry_.routerInputScale || !geometry_.layerOutputScale || geometry_.leadingDenseLayers)
      throw std::invalid_argument("Gemma 4's target runs a MoE block beside a dense FFN in every layer");
    gateUps_.reserve(weights.layers.size());
    for (const Gemma4LayerWeights &layer : weights.layers) gateUps_.push_back(denseGateUp(layer));
    if (weights.mtp) mtp_.emplace(backend, *weights.mtp, geometry_, operators);
  }

  void takeCpuPrefill(double share) override {
    std::vector<const ops::Projection *> layers;
    for (const Gemma4LayerWeights &layer : weights_.layers) layers.push_back(&layer.mixer.inputProjection);
    cpuPrefill_ = std::make_shared<ops::CpuPrefill>(backend_, operators_.decodeLinear(), layers, share);
  }

  [[nodiscard]] uint32_t headDraftDepth() const noexcept override { return mtp_ ? weights_.mtp->depth : 0; }
  [[nodiscard]] const ops::OrganSet *organs() const noexcept override { return weights_.organs.get(); }
  bool addHeadDraft(metal::CommandGraph &graph, const kv::PageStorage &kv,
                    const QwenHeadDraftLane &lane) const override {
    if (!mtp_) return QwenTarget::addHeadDraft(graph, kv, lane);
    return mtp_->add(graph, weights_.tokenEmbedding, geometry_.embeddingScale, kv.layers(), lane);
  }

  std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph, std::span<const QwenTargetPrefillChunk> chunks,
                                             const kv::PageStorage &kv, SpilledKvReads &spilled,
                                             QwenPrefillLayers layers, ops::AneFfn *aneFfn) override {
    // A whole split (ops::AneFfn::Shares::whole, --ane-dense-ffn) runs the dense FFN on the Neural Engine
    // beside the experts on the GPU (addPrefillLayer, addPrefillExperts); none: the GPU alone.
    std::vector<PrefillStep> steps = prefillSteps(graph, chunks, kv, spilled, layers, aneFfn);
    for (PrefillStep &step : steps) planAttention(step);
    return addPrefillLayers(std::span(steps), *this, layers);
  }

  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
                    metal::MetalBuffer tokens) const override {
    addOrganHead(graph, operators_.linear(), std::move(hidden), std::move(finalHidden), std::move(logits), rows,
                 scratch, std::move(tokens));
  }

  [[nodiscard]] const ops::NormWeights *finalNorm() const noexcept override { return &weights_.finalNorm; }

private:
  friend class QwenTarget;

  void addPrefillBegin(PrefillStep &) const {}
  [[nodiscard]] bool attends(uint32_t) const { return true; }
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t index) const { return &weights_.layers[index].moe; }

  void addPrefillLayer(PrefillStep &step, uint32_t index) const {
    const Gemma4LayerWeights &layer = weights_.layers[index];
    const QwenTargetPrefillBuffers &b = step.buffers;
    const ops::Linear &linear = this->linear(step);
    const uint32_t hidden = geometry_.hiddenSize;
    planOutputRows(step, index);
    const uint32_t rows = step.outputRows();
    const metal::MetalBuffer input = b.hidden[index & 1];
    // 1. The attention, its o_proj rows alone.
    const ops::PreparedInput normalized =
        ops::Normalization::addRms(step.graph, input, layer.inputNorm, b.normalized, hidden, step.rows,
                                   b.linearScratch, linear.plan(layer.mixer.inputProjection, step.rows).input());
    addPrefillMixer(step, layer.mixer, normalized, {b.attentionOutput, {}});
    // The read rows' residual rows, compacted into the output rows, where h is computed.
    const metal::MetalBuffer residual = step.readRows.empty() ? input : b.hidden[(index & 1) ^ 1];
    for (uint32_t row = 0; row < step.readRows.size(); ++row)
      ops::RowCopy::add(step.graph, input, {step.readRows[row], hidden, 0}, residual, {row, hidden, 0}, 1, hidden);
    // 2. h over x, and its three normed inputs. The dense FFN's input, gate | up and intermediate are
    // the step's tensors whole, as every family binds a projection's: its plans read and write their storage rows
    // (Gemma4Ffn::denseStorageRows; 33 rows store 48), past `rows` (a GPU smoke without it: "projection input buffer
    // holds 185856 bytes, needs 270336" = 33 vs 48 rows of 2816). The router's fp32 input, as
    // llama.cpp's, in fullQueries whole too (a row of 2816 fp32 takes 11264 of its 16384 bytes; gemma4-ffn checks
    // every step's rows fit).
    const metal::MetalBuffer denseInput = b.attentionHidden;
    const metal::MetalBuffer routerInput = b.fullQueries;
    ops::Gemma4Ffn::addInputs(step.graph,
                              {.attention = b.attentionOutput,
                               .residual = residual,
                               .h = residual,
                               .denseInput = denseInput,
                               .moeInput = b.normalized,
                               .routerInput = routerInput},
                              {layer.attentionOutputNorm, layer.denseNorm, layer.moeNorm, layer.routerInputScale},
                              rows, hidden);
    // 3. The routing, from the router's own input.
    step.ffn = {.input = b.normalized,
                .scratch = b.moe,
                .routerInput = routerInput,
                .routerInputType = ops::FloatInput::Float32};
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      step.ffn.lanes = d->step.lanes;
      step.ffn.laneRows = b.laneRows;
    }
    ops::MoE::addRouting(step.graph, step.ffn, layer.moe, *step.moe);
    // 4. The dense FFN into attentionOutput, whose o_proj rows step 2 read. Split, the Neural Engine runs it from the
    // rows packed here, beside the experts the GPU runs next, and joins in step 5; the read rows on the GPU alone.
    if (step.aneFfn && step.readRows.empty()) {
      step.aneFfn->add(step.graph, index, {.normalized = denseInput, .scratch = b.linearScratch}, {},
                       b.attentionOutput, rows);
      return;
    }
    const uint32_t intermediate = geometry_.intermediateSize;
    const std::optional<ops::Projection> &gateUp = gateUps_[index];
    const ops::Gemma4DenseProjections dense{.gate = &layer.dense.gate,
                                            .up = &layer.dense.up,
                                            .down = &layer.dense.down,
                                            .gateUp = gateUp ? &*gateUp : nullptr};
    // Apart, up's rows follow gate's storage rows in fullPacked, which gate's padding rows do not reach, from the
    // next 256 bytes (a row of 2112 bf16 is 33 x 128 bytes: an odd count of rows would start up 128-aligned).
    metal::MetalBuffer up;
    if (!gateUp) {
      const uint64_t gateBytes =
          uint64_t{ops::Gemma4Ffn::denseStorageRows(linear, dense, rows, step.rows)} * intermediate * sizeof(uint16_t);
      const uint64_t upOffset = (gateBytes + 255) / 256 * 256;
      if (b.fullPacked.sizeBytes() < upOffset + gateBytes)
        throw std::logic_error("Gemma 4's packed rows hold no gate and up rows apart");
      up = backend_.view(b.fullPacked, upOffset, b.fullPacked.sizeBytes() - upOffset);
    }
    ops::Gemma4Ffn::addDense(step.graph, linear, dense,
                             {.input = denseInput,
                              .gate = b.fullPacked,
                              .up = up,
                              // Not denseIntermediate, which overlays fullPacked (the header, step 4).
                              .intermediate = denseInput,
                              .output = b.attentionOutput,
                              .scratch = b.linearScratch},
                             rows, step.rows);
  }

  void addPrefillExperts(PrefillStep &step, uint32_t index) const {
    const Gemma4LayerWeights &layer = weights_.layers[index];
    const QwenTargetPrefillBuffers &b = step.buffers;
    const metal::MetalBuffer input = b.hidden[index & 1], output = b.hidden[(index & 1) ^ 1];
    const bool compact = !step.readRows.empty();
    // 5. The routes' outputs, then the layer's output from them, the dense FFN's and h.
    ops::MoE::addExpertOutputs(step.graph, step.ffn, layer.moe, *step.moe);
    // The Neural Engine's dense FFN into attentionOutput, after the experts it ran beside.
    if (step.aneFfn) step.aneFfn->join(step.graph);
    ops::Gemma4Ffn::addOutput(step.graph, b.attentionOutput, step.ffn, *step.moe, compact ? output : input,
                              {layer.denseOutputNorm, layer.moeOutputNorm, layer.ffnOutputNorm,
                               layer.layerOutputScale},
                              compact ? input : output);
    addReadRows(step, input, output);
    addDraftCapture(step, index, output);
  }

  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const {
    const metal::MetalBuffer hidden = step.buffers.hidden[geometry_.layers & 1];
    if (const QwenTargetDecodeBuffers *d = step.decode)
      addOrganHead(step.graph, linear(step), hidden, d->finalHidden, d->logits, step.rows,
                   step.buffers.linearScratch, d->inputTokens);
    return hidden;
  }

  // The head over the final norm, and without writing organs as every target's (addNormalizedHead); observing
  // organs read its rows beside it. With writing organs the norm writes plain rows, the organs rewrite them in
  // place, and the head prepares its own input from them; the MTP drafter reads the rows so rewritten (Runtime
  // captureHeadHidden), so its drafts follow what the target says. A token gate reads each row's input token in
  // `tokens`.
  void addOrganHead(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer hidden,
                    metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                    ops::LinearScratch scratch, metal::MetalBuffer tokens) const {
    if (!weights_.organs || !weights_.organs->writes()) {
      addNormalizedHead(graph, linear, weights_.finalNorm, std::move(hidden), finalHidden, std::move(logits), rows,
                        scratch);
      if (weights_.organs) weights_.organs->add(graph, std::move(finalHidden), rows, std::move(tokens));
      return;
    }
    ops::Normalization::addRms(graph, std::move(hidden), weights_.finalNorm, finalHidden, geometry_.hiddenSize, rows);
    weights_.organs->add(graph, finalHidden, rows, std::move(tokens));
    addHead(graph, linear, std::move(finalHidden), std::move(logits), rows, scratch, {});
  }

  const Gemma4Weights &weights_;
  // Each layer's gate | up (denseGateUp), where its pair fuses.
  std::vector<std::optional<ops::Projection>> gateUps_;
  std::optional<Gemma4MtpChain> mtp_;
};

} // namespace

std::unique_ptr<QwenTarget> makeQwenTarget(const Gemma4Weights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t) {
  return std::make_unique<Gemma4Target>(weights, geometry, backend, operators);
}

} // namespace splash::model
