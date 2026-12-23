#include "model/Gemma4Mtp.hpp"

#include "metal/abi/QuantFormat.h"
#include "metal/abi/Sampling.h"
#include "model/DFlashDraft.hpp"
#include "model/GgufImage.hpp"
#include "model/ModelFactory.hpp"
#include "model/GgufPreparation.hpp"
#include "model/RopeScaling.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "ops/Gemma4Ffn.hpp"
#include "ops/LaneRows.hpp"
#include "ops/Normalization.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::model {
namespace {

constexpr std::string_view kPrefix = "language_model.mtp.";
static_assert(kMaximumMtpDepth == SPLASH_TREE_CHAIN_TOKENS);

// Plans one image of the drafter's BF16 tensors, its projections 4-bit
// (af4g64, which Splash quantizes as MLX's affine quantization rounds) or as
// stored.
class Builder {
public:
  Builder(const SafetensorsCheckpoint &checkpoint, std::string name, uint32_t layer, bool bfloat16)
      : checkpoint_(checkpoint), image_(std::move(name), layer, 0), bfloat16_(bfloat16) {}

  void stored(const std::string &name, uint64_t elements, gguf::Conversion conversion = gguf::Conversion::None) {
    const SourceTensor &tensor = require(name, {elements});
    image_.copy({name, ggml::kBF16, tensor.offset, 1, tensor.bytes, {}, tensor.file}, conversion);
  }

  // Its rows `kept`, in their order, where given; all of them without.
  void projection(const std::string &module, uint64_t rows, uint64_t columns, std::span<const uint32_t> kept = {}) {
    const std::string name = module + ".weight";
    const SourceTensor &tensor = require(name, {rows, columns});
    const QuantFormat &af4 = kQuantFormats[GGUF_FMT_AF4G64];
    const gguf::TensorRows all =
        bfloat16_ ? gguf::float16Planes({name, ggml::kBF16, tensor.offset, rows, columns * 2, {}, tensor.file}, columns,
                                        false, {.weights = gguf::Float16Weights::Published})
                  : gguf::TensorRows{name, af4.ggml_type, 0, rows, ggufRowBytes(af4, columns), {}, tensor.file,
                                     {.bfloat16 = &tensor}};
    gguf::Repack repack = image_.planes(bfloat16_ ? gguf_format_of(all.type) : GGUF_FMT_AF4G64,
                                        kept.empty() ? rows : kept.size(), columns, name);
    repack.keep(all, kept);
    image_.repack(std::move(repack));
  }

  [[nodiscard]] gguf::Image finish() { return image_.finish(); }

private:
  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape) const {
    const SourceTensor *tensor = checkpoint_.find(name);
    if (!tensor) throw WeightStoreError("the checkpoint's MTP drafter has no " + name);
    if (tensor->dtype != "BF16" || tensor->shape != shape) {
      const auto list = [](const std::vector<uint64_t> &sizes) {
        std::string text;
        for (const uint64_t size : sizes) text += (text.empty() ? "" : ", ") + std::to_string(size);
        return "[" + text + "]";
      };
      throw WeightStoreError("the checkpoint's MTP drafter tensor " + name + " is " + tensor->dtype + " " +
                             list(tensor->shape) + ", not BF16 " + list(shape));
    }
    return *tensor;
  }

  const SafetensorsCheckpoint &checkpoint_;
  gguf::ImageBuilder image_;
  bool bfloat16_;
};

// The drafter's width and its FFN's, as pre_projection [hidden, 2 * target
// hidden] and the first layer's gate_proj [intermediate, hidden] give them.
std::pair<uint32_t, uint32_t> drafterSizes(const SafetensorsCheckpoint &checkpoint) {
  const auto rows = [&](const std::string &name) -> uint64_t {
    const SourceTensor *tensor = checkpoint.find(name);
    if (!tensor) throw WeightStoreError("the checkpoint's MTP drafter has no " + name);
    if (tensor->shape.size() != 2) throw WeightStoreError("the checkpoint's MTP drafter tensor " + name + " is not 2-D");
    return tensor->shape[0];
  };
  const uint64_t hidden = rows(std::string(kGemma4MtpMarker));
  const uint64_t intermediate = rows(std::string(kPrefix) + "model.layers.0.mlp.gate_proj.weight");
  if (!hidden || hidden > GEMMA4_FFN_MAXIMUM_WIDTH || hidden % 64 || !intermediate || intermediate % 64 ||
      intermediate > (uint64_t{1} << 20))
    throw WeightStoreError("the checkpoint's MTP drafter is " + std::to_string(hidden) + " wide with an FFN of " +
                           std::to_string(intermediate) + ", which Splash does not run");
  return {static_cast<uint32_t>(hidden), static_cast<uint32_t>(intermediate)};
}

std::vector<gguf::Image> planImages(const SafetensorsCheckpoint &checkpoint, const Gemma4Layout &target,
                                    uint64_t hidden, uint64_t intermediate, bool bfloat16,
                                    std::span<const uint32_t> headRows) {
  std::vector<gguf::Image> images;
  for (uint32_t index = 0; index < kGemma4MtpLayers; ++index) {
    const auto attention = target.attentionGeometry(gemma4MtpFullLayer(index) ? target.layers - 1 : 0);
    Builder b(checkpoint, "mtp-layer-" + std::to_string(index) + ".bin", index, bfloat16);
    const std::string p = std::string(kPrefix) + "model.layers." + std::to_string(index) + ".";
    b.stored(p + "input_layernorm.weight", hidden);
    b.projection(p + "self_attn.q_proj", attention.queryWidth(), hidden);
    b.stored(p + "self_attn.q_norm.weight", attention.headDimension, gguf::Conversion::WidenToFloat32);
    b.projection(p + "self_attn.o_proj", hidden, attention.queryWidth());
    b.stored(p + "post_attention_layernorm.weight", hidden);
    b.stored(p + "pre_feedforward_layernorm.weight", hidden);
    b.projection(p + "mlp.gate_proj", intermediate, hidden);
    b.projection(p + "mlp.up_proj", intermediate, hidden);
    b.projection(p + "mlp.down_proj", hidden, intermediate);
    b.stored(p + "post_feedforward_layernorm.weight", hidden);
    b.stored(p + "layer_scalar", 1);
    images.push_back(b.finish());
  }
  Builder b(checkpoint, "mtp.bin", kGemma4MtpLayers, bfloat16);
  b.projection(std::string(kPrefix) + "pre_projection", hidden, 2 * uint64_t{target.hiddenSize});
  b.stored(std::string(kPrefix) + "model.norm.weight", hidden);
  b.projection(std::string(kPrefix) + "model.embed_tokens", target.vocabularySize, hidden);
  if (!headRows.empty()) b.projection(std::string(kPrefix) + "model.embed_tokens", target.vocabularySize, hidden, headRows);
  b.projection(std::string(kPrefix) + "post_projection", target.hiddenSize, hidden);
  images.push_back(b.finish());
  // The drafter reads the target's K/V and writes none.
  for (gguf::Image &image : images) image.cacheFree = true;
  return images;
}

} // namespace

std::vector<float> gemma4MtpInverseFrequencies(const QwenTargetDimensions::AttentionGeometry &g, bool full) {
  std::vector<float> frequencies(full ? g.rotatedPairs : g.rotaryPairs);
  if (full)
    proportionalInverseFrequencies(g.rotaryTheta, g.rotaryPairs, g.rotatedPairs, {}, frequencies);
  else
    rotaryInverseFrequencies(g.rotaryTheta, g.rotaryPairs, {}, frequencies);
  return frequencies;
}

std::vector<uint32_t> readGemma4MtpKeepList(const std::filesystem::path &path, uint32_t vocabulary) {
  const auto refuse = [&](uint64_t line, const std::string &cause) -> void {
    throw WeightStoreError("the keep-list " + path.string() + (line ? ", line " + std::to_string(line) : "") +
                           ": " + cause);
  };
  const auto number = [](std::string_view text, uint32_t &value) {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return !text.empty() && error == std::errc{} && end == text.data() + text.size();
  };
  std::ifstream file(path);
  if (!file) refuse(0, "cannot be read");
  constexpr std::string_view header = "# splash-keep-list v1 vocab=";
  std::string text;
  uint32_t listed = 0;
  if (!std::getline(file, text) || !text.starts_with(header) ||
      !number(std::string_view(text).substr(header.size()), listed))
    refuse(1, "the header is not \"" + std::string(header) + "N\"");
  if (listed != vocabulary)
    refuse(1, "vocab=" + std::to_string(listed) + ", but the model's vocabulary is " + std::to_string(vocabulary));
  std::vector<uint32_t> ids;
  for (uint64_t line = 2; std::getline(file, text); ++line) {
    uint32_t id = 0;
    if (!number(text, id)) refuse(line, "\"" + text.substr(0, 32) + "\" is not a decimal token id");
    if (id >= vocabulary)
      refuse(line, "token id " + std::to_string(id) + " is past the vocabulary of " + std::to_string(vocabulary));
    if (!ids.empty() && id <= ids.back())
      refuse(line, "token id " + std::to_string(id) + " does not ascend past " + std::to_string(ids.back()));
    ids.push_back(id);
  }
  if (file.bad()) refuse(0, "cannot be read");
  if (ids.empty()) refuse(0, "holds no token id");
  return ids;
}

std::vector<uint32_t> readGemma4OutputKeepList(const std::filesystem::path &path, const Gemma4Layout &layout) {
  std::vector<uint32_t> rows = readGemma4MtpKeepList(path, layout.vocabularySize);
  const auto require = [&](uint32_t token) {
    if (token < layout.vocabularySize && !std::ranges::binary_search(rows, token))
      throw WeightStoreError("the output keep-list " + path.string() + " lacks token " + std::to_string(token) +
                             ", which ends a reply");
  };
  for (const uint32_t token : layout.stopTokens.tokens()) require(token);
  const uint64_t units = (rows.size() + kGemma4OutputKeepUnit - 1) / kGemma4OutputKeepUnit * kGemma4OutputKeepUnit;
  rows.resize(units <= layout.vocabularySize ? units : gguf::tiledRows(rows.size()), rows.back());
  return rows;
}

std::optional<Gemma4MtpWeights> loadGemma4Mtp(metal::MetalBackend &backend, WeightImages &images,
                                              const std::filesystem::path &directory, const Gemma4Layout &target,
                                              Gemma4MtpOptions options, std::vector<WeightFileRecord> &records) {
  if (!options.depth) return std::nullopt;
  struct Planned {
    explicit Planned(const std::filesystem::path &directory) : checkpoint(directory) {}
    SafetensorsCheckpoint checkpoint;
    std::vector<gguf::Image> images;
  };
  const auto planned = std::make_shared<Planned>(directory);
  if (!planned->checkpoint.find(kGemma4MtpMarker)) return std::nullopt;
  const auto [hidden, intermediate] = drafterSizes(planned->checkpoint);
  // The narrow head's rows: the keep-list's tokens, the last repeated to whole tiles, whose logits tie its own.
  std::vector<uint32_t> keepList, headRows;
  if (!options.keepList.empty()) {
    keepList = readGemma4MtpKeepList(options.keepList, target.vocabularySize);
    headRows = keepList;
    headRows.resize((headRows.size() + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS, headRows.back());
  }
  planned->images = planImages(planned->checkpoint, target, hidden, intermediate, options.bfloat16, headRows);
  const auto open = [&](size_t index) {
    WeightFile file = loadImage(backend, images, "target/", {planned, &planned->images[index]},
                                [planned] { planned->checkpoint.checkUnchanged(); });
    return file;
  };
  Gemma4MtpWeights result;
  result.depth = options.depth;
  result.hiddenSize = hidden;
  result.intermediateSize = intermediate;
  for (uint32_t index = 0; index < kGemma4MtpLayers; ++index) {
    const auto attention = target.attentionGeometry(gemma4MtpFullLayer(index) ? target.layers - 1 : 0);
    WeightFile file = open(index);
    Gemma4MtpLayerWeights &layer = result.layers.emplace_back();
    layer.inputNorm = readNorm(file, hidden, false, "input-norm", target.rmsEpsilon);
    layer.query = readBlockProjection(file, attention.queryWidth(), hidden, "query");
    layer.queryNorm = readNorm(file, attention.headDimension, true, "query-norm", target.rmsEpsilon);
    layer.output = readBlockProjection(file, hidden, attention.queryWidth(), "attention-output");
    layer.postAttentionNorm = readNorm(file, hidden, false, "post-attention-norm", target.rmsEpsilon);
    layer.preFeedforwardNorm = readNorm(file, hidden, false, "pre-feedforward-norm", target.rmsEpsilon);
    layer.mlp = {readBlockProjection(file, intermediate, hidden, "mlp-gate"),
                 readBlockProjection(file, intermediate, hidden, "mlp-up"),
                 readBlockProjection(file, hidden, intermediate, "mlp-down")};
    layer.postFeedforwardNorm = readNorm(file, hidden, false, "post-feedforward-norm", target.rmsEpsilon);
    layer.layerScalar = file.section(sizeof(uint16_t), "layer-scalar");
    file.finish();
    records.push_back(file.record());
  }
  WeightFile file = open(kGemma4MtpLayers);
  result.preProjection = readBlockProjection(file, hidden, 2 * target.hiddenSize, "pre-projection");
  result.finalNorm = readNorm(file, hidden, false, "final-norm", target.rmsEpsilon);
  result.headRows = target.vocabularySize;
  result.head = readBlockProjection(file, result.headRows, hidden, "head");
  result.head.destination = ops::FloatOutput::Float32;
  if (!headRows.empty()) {
    result.narrowRows = static_cast<uint32_t>(headRows.size());
    result.narrowHead = readBlockProjection(file, result.narrowRows, hidden, "narrow-head");
    result.narrowHead.destination = ops::FloatOutput::Float32;
    result.narrowTokens = backend.allocateBuffer(headRows.size() * sizeof(uint32_t), metal::BufferStorage::Shared,
                                                 "mtp head tokens");
    std::memcpy(result.narrowTokens.contents(), headRows.data(), headRows.size() * sizeof(uint32_t));
    result.keepList = std::move(keepList);
  }
  result.postProjection = readBlockProjection(file, target.hiddenSize, hidden, "post-projection");
  file.finish();
  records.push_back(file.record());
  return result;
}

namespace {

// The last of the target's layers whose geometry is `full`'s.
uint32_t lastLayer(const QwenTargetGeometry &geometry, bool full) {
  for (uint32_t layer = geometry.layers; layer--;)
    if ((geometry.attentionGeometry(layer) == geometry.fullAttentionGeometry()) == full) return layer;
  throw std::invalid_argument("the target has no layer an MTP drafter attends");
}

} // namespace

Gemma4MtpChain::Gemma4MtpChain(metal::MetalBackend &backend, const Gemma4MtpWeights &weights,
                               const QwenTargetGeometry &geometry, const ops::ExecutionPlans &operators)
    : backend_(backend), weights_(weights), geometry_(geometry), linear_(operators.decodeLinear()),
      operators_(operators), slidingLayer_(lastLayer(geometry, false)), fullLayer_(lastLayer(geometry, true)) {
  // Each buffer holds the storage rows of every plan of one row.
  std::vector<const ops::Projection *> projections{&weights.preProjection, &weights.head, &weights.postProjection};
  if (weights.narrowRows) projections.push_back(&weights.narrowHead);
  for (const Gemma4MtpLayerWeights &layer : weights.layers)
    projections.insert(projections.end(), {&layer.query, &layer.output, &layer.mlp.gate, &layer.mlp.up,
                                           &layer.mlp.down});
  uint32_t rows = 1;
  ops::LinearScratchSize scratch;
  for (const ops::Projection *projection : projections) {
    rows = std::max(rows, linear_.storageRows(1, projection->shape()));
    scratch.include(linear_.scratchSize(projection->shape(), 1));
  }
  const auto shared = [&](uint64_t bytes, const char *label) {
    metal::MetalBuffer buffer = backend.allocateBuffer(std::max<uint64_t>(bytes, 16), metal::BufferStorage::Shared,
                                                       label);
    std::memset(buffer.contents(), 0, buffer.sizeBytes());
    return buffer;
  };
  const auto bf16 = [&](uint64_t width, const char *label) { return shared(uint64_t{rows} * width * 2, label); };
  const uint32_t hidden = weights.hiddenSize, target = geometry.hiddenSize;
  const auto sliding = geometry.attentionGeometry(slidingLayer_), full = geometry.attentionGeometry(fullLayer_);
  const uint32_t queryWidth = std::max(sliding.queryWidth(), full.queryWidth());
  input_ = bf16(2 * uint64_t{target}, "mtp input");
  residual_ = bf16(hidden, "mtp residual");
  normalized_ = bf16(hidden, "mtp normalized");
  packed_ = bf16(std::max(ops::PagedAttention::packedRowWidth(sliding.queryHeads, geometry.kvLayout),
                          ops::PagedAttention::packedRowWidth(full.queryHeads, geometry.kvLayout.baseView())),
                 "mtp packed");
  // A lane's staged queries take its chunk stride of rows (a page's), fp32 at the most.
  queries_ = shared(uint64_t{queryWidth} * kv::kPageTokens * 2 * sizeof(float), "mtp queries");
  const ops::AttentionWorkspace slidingWorkspace =
      operators.stepAttentionWorkspace(sliding.queryHeads, geometry.kvLayout, 1);
  const ops::AttentionWorkspace fullWorkspace =
      operators.stepAttentionWorkspace(full.queryHeads, geometry.kvLayout.baseView(), 1);
  partials_ = shared(std::max(slidingWorkspace.partialsBytes, fullWorkspace.partialsBytes), "mtp partials");
  statistics_ = shared(std::max(slidingWorkspace.statisticsBytes, fullWorkspace.statisticsBytes), "mtp statistics");
  attention_ = bf16(queryWidth, "mtp attention");
  output_ = bf16(hidden, "mtp attention output");
  denseInput_ = bf16(hidden, "mtp dense input");
  moeInput_ = bf16(hidden, "mtp unread experts' input");
  routerInput_ = shared(uint64_t{rows} * hidden * sizeof(float), "mtp unread router input");
  gate_ = bf16(weights.intermediateSize, "mtp gate");
  up_ = bf16(weights.intermediateSize, "mtp up");
  intermediate_ = bf16(weights.intermediateSize, "mtp intermediate");
  dense_ = bf16(hidden, "mtp dense output");
  logits_ = shared(uint64_t{rows} * weights.headRows * sizeof(float), "mtp logits");
  hidden_ = bf16(target, "mtp hidden");
  groupValues_ = shared(ops::Gemma4Ffn::kArgmaxGroups * sizeof(float), "mtp argmax values");
  groupIndices_ = shared(ops::Gemma4Ffn::kArgmaxGroups * sizeof(uint32_t), "mtp argmax indices");
  laneRows_ = shared(sizeof(ops::LaneRows), "mtp lane rows");
  *static_cast<ops::LaneRows *>(laneRows_.contents()) = {0, 1};
  for (uint32_t lane = 0; lane < std::max(geometry.lanes, 1U); ++lane)
    slots_.push_back({.hidden = shared(uint64_t{target} * 2, "mtp lane hidden"),
                      .token = shared(sizeof(uint32_t), "mtp lane token"),
                      .slidingCos = shared(uint64_t{sliding.rotatedPairs} * sizeof(float), "mtp sliding rope cos"),
                      .slidingSin = shared(uint64_t{sliding.rotatedPairs} * sizeof(float), "mtp sliding rope sin"),
                      .fullCos = shared(uint64_t{full.rotatedPairs} * sizeof(float), "mtp full rope cos"),
                      .fullSin = shared(uint64_t{full.rotatedPairs} * sizeof(float), "mtp full rope sin")});
  for (uint32_t token = 0; token <= weights.depth; ++token) tokens_.push_back(shared(sizeof(uint32_t), "mtp token"));
  scratch_ = {shared(scratch.input, "mtp scratch input"), shared(scratch.sums, "mtp scratch sums"),
              shared(scratch.partials, "mtp scratch partials"), shared(scratch.counters, "mtp scratch counters"),
              shared(scratch.rotated, "mtp scratch rotated")};
}

bool Gemma4MtpChain::narrow(const QwenHeadDraftLane &lane) const {
  const auto holds = [&](uint32_t token) { return std::ranges::binary_search(weights_.keepList, token); };
  return weights_.narrowRows && holds(lane.token) &&
         std::ranges::all_of(lane.recent.last(std::min<size_t>(lane.recent.size(), DFlashDraft::kVocabularyWindow - 1)),
                             holds);
}

bool Gemma4MtpChain::add(metal::CommandGraph &graph, const ops::EmbeddingWeights &table, float embeddingScale,
                         std::span<const SplashKvLayer> kv, const QwenHeadDraftLane &lane) const {
  const uint32_t target = geometry_.hiddenSize;
  const uint32_t steps = lane.tokens ? lane.steps : weights_.depth;
  if (lane.hidden.size() != target || lane.chunk.chunk_tokens != 1 ||
      lane.pageTables.size() != geometry_.kvLayout.blockPages() || lane.slot >= slots_.size() || !steps ||
      steps > weights_.depth || lane.ran >= steps || (lane.ran && !lane.tokens) ||
      (lane.tokens && lane.tokens.sizeBytes() < uint64_t{steps} * sizeof(uint32_t)))
    throw std::invalid_argument("invalid MTP drafter lane");
  const Slot &slot = slots_[lane.slot];
  std::memcpy(slot.hidden.contents(), lane.hidden.data(), target * sizeof(uint16_t));
  *static_cast<uint32_t *>(slot.token.contents()) = lane.token;
  // Step `step`'s token: the lane's at 0, else the one step - 1 drafted.
  const auto token = [&](uint32_t step) {
    if (!step) return slot.token;
    return lane.tokens ? backend_.view(lane.tokens, uint64_t{step - 1} * sizeof(uint32_t), sizeof(uint32_t))
                       : tokens_[step];
  };
  // The query's RoPE at its position, as the target's tables rotate its keys.
  const auto rope = [&](const QwenTargetDimensions::AttentionGeometry &g, const metal::MetalBuffer &cosines,
                        const metal::MetalBuffer &sines, bool full) {
    const std::vector<float> frequencies = gemma4MtpInverseFrequencies(g, full);
    for (uint32_t pair = 0; pair < g.rotatedPairs; ++pair) {
      const double angle = static_cast<double>(lane.chunk.committed_tokens) * frequencies[pair];
      static_cast<float *>(cosines.contents())[pair] = static_cast<float>(std::cos(angle));
      static_cast<float *>(sines.contents())[pair] = static_cast<float>(std::sin(angle));
    }
  };
  rope(geometry_.attentionGeometry(slidingLayer_), slot.slidingCos, slot.slidingSin, false);
  rope(geometry_.attentionGeometry(fullLayer_), slot.fullCos, slot.fullSin, true);
  const std::span sequences(&lane.chunk, 1);
  const ops::AttentionWorkspace workspace{partials_.sizeBytes(), statistics_.sizeBytes()};
  const ops::AttentionPlan sliding =
      operators_.attention(sequences, geometry_.attentionGeometry(slidingLayer_).queryHeads, geometry_.kvLayout,
                           workspace, ops::StepKind::Decode, {.windowTokens = geometry_.kvLayout.windowTokens});
  const ops::AttentionPlan full =
      operators_.attention(sequences, geometry_.attentionGeometry(fullLayer_).queryHeads,
                           geometry_.kvLayout.baseView(), workspace, ops::StepKind::Decode);
  const uint32_t hidden = weights_.hiddenSize;
  const bool narrowed = narrow(lane);
  const ops::Projection &head = narrowed ? weights_.narrowHead : weights_.head;
  logitRows_ = narrowed ? weights_.narrowRows : weights_.headRows;
  // The slot's hidden row into the input's second half, which each step
  // after the first overwrites with its own, from what the step before it
  // left in normalized_.
  const auto carry = [&] {
    linear_.addProjection(graph, normalized_, weights_.postProjection, hidden_, 1, scratch_);
    ops::RowCopy::add(graph, hidden_, {0, target, 0}, input_, {0, 2 * target, target}, 1, target);
  };
  if (lane.ran) carry();
  else ops::RowCopy::add(graph, slot.hidden, {0, target, 0}, input_, {0, 2 * target, target}, 1, target);
  for (uint32_t step = lane.ran; step < steps; ++step) {
    ops::Gemma4Ffn::addScaledEmbedding(graph, token(step), table, input_, 1, embeddingScale);
    linear_.addProjection(graph, input_, weights_.preProjection, residual_, 1, scratch_);
    for (uint32_t index = 0; index < weights_.layers.size(); ++index) {
      const bool isFull = gemma4MtpFullLayer(index);
      addLayer(graph, weights_.layers[index], isFull, kv, lane, slot, isFull ? full : sliding);
    }
    ops::Normalization::addRms(graph, residual_, weights_.finalNorm, normalized_, hidden, 1);
    linear_.addProjection(graph, normalized_, head, logits_, 1, scratch_);
    ops::Gemma4Ffn::addArgmax(graph, logits_, logitRows_, groupValues_, groupIndices_, token(step + 1),
                              narrowed ? weights_.narrowTokens : metal::MetalBuffer{});
    if (step + 1 < steps) carry();
  }
  return narrowed;
}

void Gemma4MtpChain::addLayer(metal::CommandGraph &graph, const Gemma4MtpLayerWeights &layer, bool full,
                              std::span<const SplashKvLayer> kv, const QwenHeadDraftLane &lane, const Slot &slot,
                              const ops::AttentionPlan &plan) const {
  const uint32_t hidden = weights_.hiddenSize;
  const uint32_t attended = full ? fullLayer_ : slidingLayer_;
  const kv::Layout layout = full ? geometry_.kvLayout.baseView() : geometry_.kvLayout;
  const std::span sequences(&lane.chunk, 1);
  const ops::LaneTable pageTables =
      ops::laneTable({std::span(&lane.pageTables[geometry_.kvLayout.blockPage(attended)], 1)});
  const ops::AttentionRows rows{laneRows_, 1};
  ops::Normalization::addRms(graph, residual_, layer.inputNorm, normalized_, hidden, 1);
  linear_.addProjection(graph, normalized_, layer.query, packed_, 1, scratch_);
  ops::PagedAttention::addQueries(graph, packed_, layer.queryNorm, full ? slot.fullCos : slot.slidingCos,
                                  full ? slot.fullSin : slot.slidingSin, queries_, kv[attended], pageTables, sequences, rows,
                                  geometry_.attentionGeometry(attended).queryHeads, layout,
                                  geometry_.attentionVariant(attended));
  const ops::AttentionHistory history{kv[attended], {}};
  static_cast<void>(ops::PagedAttention::addAttention(
      graph, plan, queries_, partials_, statistics_, sequences, pageTables, std::span(&history, 1), rows,
      {packed_, attention_, ops::AttentionOutput::Every, scratch_, ops::LinearInput::Plain}));
  linear_.addProjection(graph, attention_, layer.output, output_, 1, scratch_);
  ops::Gemma4Ffn::addInputs(graph,
                            {.attention = output_,
                             .residual = residual_,
                             .h = residual_,
                             .denseInput = denseInput_,
                             .moeInput = moeInput_,
                             .routerInput = routerInput_},
                            {layer.postAttentionNorm, layer.preFeedforwardNorm, layer.preFeedforwardNorm,
                             layer.preFeedforwardNorm},
                            1, hidden);
  ops::Gemma4Ffn::addDense(graph, linear_, {.gate = &layer.mlp.gate, .up = &layer.mlp.up, .down = &layer.mlp.down},
                           {.input = denseInput_,
                            .gate = gate_,
                            .up = up_,
                            .intermediate = intermediate_,
                            .output = dense_,
                            .scratch = scratch_},
                           1);
  ops::Gemma4Ffn::addMtpOutput(graph, dense_, residual_, layer.postFeedforwardNorm, layer.layerScalar, residual_, 1,
                               hidden);
}

std::vector<uint32_t> Gemma4MtpChain::tokens() const {
  std::vector<uint32_t> result;
  for (size_t index = 1; index < tokens_.size(); ++index)
    result.push_back(*static_cast<const uint32_t *>(tokens_[index].contents()));
  return result;
}

} // namespace splash::model
