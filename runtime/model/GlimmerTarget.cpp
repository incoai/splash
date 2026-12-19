// Muse Glimmer's target (model/Glimmer.hpp): its 52 dense layers in llama.cpp b12847's op order
// (src/models/muse-glimmer.cpp), on the Qwen targets' prefill/decode loop (QwenTarget::addPrefillLayers) and their
// shared paged attention (gated, iSWA with NoPE full layers). A layer, its input x the residual stream
// (hidden[i & 1]):
//   1. normalized = rms(x) * attn_norm (the kernels' epsilon, 1e-5: MetalBackend::useRmsEpsilon); the gated
//      attention's o_proj rows into attentionOutput (no residual epilogue).
//   2. GlimmerSandwich::addAttentionResidual: h = x + rms_1e-8(o_proj) * post_attention_norm, in place over x, and
//      the FFN's input rms_1e-5(h) * ffn_norm into normalized.
//   3. The dense SwiGLU of normalized, down's rows alone into attentionOutput (Linear::addSwiGlu, no residual).
//   4. GlimmerSandwich::addFfnResidual: the layer's output h + rms_1e-8(ffn) * post_ffw_norm, hidden[(i & 1) ^ 1].
// The token rows take an unweighted norm first (QwenTarget::addEmbedding, embeddingNorm), and the head's logits
// are multiplied by 0.19611613 before the softcap of 20 (ops::LogitFinish, logitMultiplier). Every row of every
// layer is computed (no last-rows output, QwenTarget::planOutputRows), as Gemma 4's.

#include "model/Glimmer.hpp"

#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/GlimmerSandwich.hpp"
#include "ops/Normalization.hpp"

#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::model {

SafetensorsTargetPlan safetensorsTargetPlan(const GlimmerLayout &layout) {
  return {.layerImages = layout.layers,
          .firstMoeLayer = 0,
          .images = [](const SafetensorsCheckpoint &, gguf::PlanOptions) -> SafetensorsTargetPlan::Images {
            throw std::invalid_argument("Muse Glimmer serves its GGUF alone: its safetensors checkpoints have no plan");
          }};
}

SparseRowStoreOptions streamedTableRows(const GlimmerLayout &) { return {}; }

namespace {

class GlimmerTarget final : public QwenTarget {
public:
  GlimmerTarget(const GlimmerWeights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                const ops::ExecutionPlans &operators)
      : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
    // Every layer attends.
    requireLayers(weights.layers.size(), weights.layers.size());
    requireSharedAttention();
    requireDraftRows(false, false);
    if (geometry_.ffnKind != QwenFfnKind::Dense || !geometry_.attentionGate || !geometry_.embeddingNorm)
      throw std::invalid_argument("Muse Glimmer's target runs a gated attention and a dense FFN in every layer");
  }

  std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph, std::span<const QwenTargetPrefillChunk> chunks,
                                             const kv::PageStorage &kv, SpilledKvReads &spilled,
                                             QwenPrefillLayers layers, ops::AneFfn *) override {
    // Its FFNs run on the GPU alone: no Neural Engine split.
    std::vector<PrefillStep> steps = prefillSteps(graph, chunks, kv, spilled, layers, nullptr);
    for (PrefillStep &step : steps) planAttention(step);
    return addPrefillLayers(std::span(steps), *this, layers);
  }

  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override {
    addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                      std::move(logits), rows, scratch);
  }

private:
  friend class QwenTarget;

  static constexpr ops::GlimmerSandwichEpsilons kEpsilons{.post = GlimmerLayout::kPostNormEpsilon, .norm = 1e-5F};

  void addPrefillBegin(PrefillStep &) const {}
  [[nodiscard]] bool attends(uint32_t) const { return true; }
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t) const { return nullptr; }

  void addPrefillLayer(PrefillStep &step, uint32_t index) const {
    const GlimmerLayerWeights &layer = weights_.layers[index];
    const QwenTargetPrefillBuffers &b = step.buffers;
    const ops::Linear &linear = this->linear(step);
    const uint32_t hidden = geometry_.hiddenSize, rows = step.rows;
    step.readRows.clear();
    const metal::MetalBuffer input = b.hidden[index & 1];
    // 1. The attention, its o_proj rows alone.
    const ops::PreparedInput normalized =
        ops::Normalization::addRms(step.graph, input, layer.inputNorm, b.normalized, hidden, rows, b.linearScratch,
                                   linear.plan(layer.mixer.inputProjection, rows).input());
    addPrefillMixer(step, layer.mixer, normalized, {b.attentionOutput, {}});
    // 2. h over x, and the FFN's input into normalized (plain rows: the SwiGLU's plans prepare their own input).
    ops::GlimmerSandwich::addAttentionResidual(
        step.graph, {.attention = b.attentionOutput, .residual = input, .h = input, .ffnInput = b.normalized},
        layer.attentionOutputNorm, layer.ffnNorm, rows, hidden, kEpsilons);
    // 3. The dense SwiGLU, down's rows alone into attentionOutput, whose o_proj rows step 2 read.
    linear.addSwiGlu(step.graph, layer.ffn.projections(), b.ffn(), {}, b.attentionOutput, rows, rows);
    // 4. The layer's output.
    ops::GlimmerSandwich::addFfnResidual(step.graph, b.attentionOutput, input, layer.ffnOutputNorm,
                                         b.hidden[(index & 1) ^ 1], rows, hidden, kEpsilons);
  }

  void addPrefillExperts(PrefillStep &step, uint32_t index) const {
    // No experts: the draft reads the layer's output rows.
    addDraftCapture(step, index, step.buffers.hidden[(index & 1) ^ 1]);
  }

  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const {
    const metal::MetalBuffer hidden = step.buffers.hidden[geometry_.layers & 1];
    if (const QwenTargetDecodeBuffers *d = step.decode)
      addNormalizedHead(step.graph, linear(step), weights_.finalNorm, hidden, d->finalHidden, d->logits, step.rows,
                        step.buffers.linearScratch);
    return hidden;
  }

  const GlimmerWeights &weights_;
};

} // namespace

std::unique_ptr<QwenTarget> makeQwenTarget(const GlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t) {
  return std::make_unique<GlimmerTarget>(weights, geometry, backend, operators);
}

} // namespace splash::model
