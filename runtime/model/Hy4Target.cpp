#include "model/Hy4Target.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "model/RuntimeArenas.hpp"
#include "ops/Hy4Forward.hpp"
#include "ops/Embedding.hpp"
#include "ops/Engram.hpp"
#include "ops/LatentAttention.hpp"
#include "ops/ManifoldHyperConnection.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>

namespace splash::model {
namespace {

// Hy4's Engram rows at `position`, an image's rows read as having no token
// (engramRows with `embedded`).
void hy4EngramRows(const EngramHashTables &hash, const QwenTargetRequest &request, uint64_t position,
                   uint32_t *out, std::optional<uint32_t> anchor = {}) {
  if (!request.embedded) return engramRows(hash, request.tokens, position, out, anchor);
  engramRows(hash, request.tokens, position, out, anchor, request.embedded);
}

constexpr uint32_t kTile = kHy4PrefillTileRows;
constexpr uint32_t kLanes = ExecutionLimits::maximumBatchWidth;
// A decode step's rows of the most lanes, which Hy4's decode scratch holds.
constexpr uint32_t kDecodeStepRows = kLanes * kDecodeRows;
// Hy4's MoE plans take the decode steps' expert tiles (8 and 32 rows) for
// every step, its prefill tiles too: the 64-row prefill tile is untested on
// its clamped experts.
constexpr ops::StepKind kMoeStep = ops::StepKind::Decode;

uint32_t chainRows(const ops::StepRows &step) {
  return std::min(step.laneCap, step.rows - step.lanes + 1);
}

ops::HyperMixShape mixShape(const Hy4Layout &layout) {
  return {layout.hiddenSize, layout.hy4.normEpsilon, layout.hy4.hcEpsilon, layout.hy4.hcMagnitude};
}

bool windowed(const Hy4Layout &layout, uint32_t layer) { return (layout.slidingLayers >> layer) & 1; }

// addMix, then the read's RMS norm into `normalized`, fused (bit for bit the
// same as addMix and Normalization::addRmsWithEpsilon).
void addMixNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const Hy4MixWeights &mix,
                metal::MetalBuffer coefficients, const ops::NormWeights &norm, metal::MetalBuffer normalized,
                const Hy4Layout &layout, uint32_t rows, bool head = false) {
  ops::Hy4HyperConnection::addReadNorm(graph, streams, mix.fn, mix.scale, mix.base, coefficients, norm, normalized,
                                       mixShape(layout), rows, head);
}

ops::PreparedInput project(const ops::Linear &linear, metal::CommandGraph &graph, metal::MetalBuffer input,
                               const ops::Projection &weights, metal::MetalBuffer output, uint32_t rows,
                               const ops::LinearScratch &scratch, ops::PreparedInput prepared = {}) {
  return linear.add(graph, {.input = input, .output = output, .scratch = scratch, .prepared = prepared},
                    weights, linear.plan(weights, rows));
}

ops::Hy4CacheBindings cacheBindings(std::span<const Hy4Target::LayerStep> steps, uint32_t window,
                                     uint32_t keyLimit = HY4_KEY_POSITION_MASK,
                                     metal::MetalBuffer laneRows = {}, uint32_t rows = 0) {
  ops::Hy4CacheBindings result;
  result.laneRows = laneRows;
  result.params.packed_rows = laneRows ? rows : 0;
  result.sequences = static_cast<uint32_t>(steps.size());
  result.params.window = window;
  result.params.kv = steps.front().kvRegion;
  result.format = window ? kv::Format::BFloat16 : steps.front().format;
  auto addresses = std::make_shared<std::vector<metal::MetalBuffer>>();
  for (uint32_t i = 0; i < steps.size(); ++i) {
    const auto &step = steps[i];
    const uint32_t end = step.position + step.rows;
    result.maximumRows = std::max(result.maximumRows, step.rows);
    result.params.key_stride = std::max(result.params.key_stride, std::min(window ? window : keyLimit, end));
    result.params.sequences[i] = {step.rowBegin, step.rows, step.position, step.ring.sameView(step.ringOut)};
    addresses->push_back(window ? step.ring : step.pageTable);
  }
  if (window)
    for (const auto &step : steps) addresses->push_back(step.ringOut ? step.ringOut : step.ring);
  result.inputs = std::move(addresses);
  return result;
}

ops::Hy4IndexBindings indexBindings(std::span<const Hy4Target::LayerStep> steps,
                                    std::span<const metal::MetalBuffer> tables, float theta, float epsilon,
                                    metal::MetalBuffer laneRows = {}, uint32_t rows = 0) {
  ops::Hy4IndexBindings result;
  result.laneRows = laneRows;
  auto &p = result.params;
  p.sequence_count = static_cast<uint32_t>(steps.size());
  p.index_offset = steps.front().indexOffset;
  p.theta = theta;
  p.epsilon = epsilon;
  result.indices = tables;
  for (uint32_t i = 0; i < p.sequence_count; ++i) {
    const auto &step = steps[i];
    p.sequences[i] = {step.rowBegin, step.rows, step.position, 0};
    p.rows = std::max(p.rows, step.rowBegin + step.rows);
    p.score_stride = std::max(p.score_stride, (step.position + step.rows - 1) / HY4_INDEX_GROUP);
    result.maximumRows = std::max(result.maximumRows, step.rows);
  }
  if (laneRows) p.rows = rows;
  p.mask_words = p.score_stride / 32 + 1;
  return result;
}

} // namespace

struct Hy4Target::Scratch {
  metal::MetalBuffer mix, branch, normalized, qa, qr, q, absorbed, kv, latents, gate, value, gated;
  metal::MetalBuffer keyIndices, keyCounts, scores, parts, positions, ffnGate, ffnProduct;
  metal::MetalBuffer routedInput, routedOutput, sharedOutput, zeros;
  metal::MetalBuffer engramGather, engramNormalized, engramKv;
  metal::MetalBuffer indexQuery, indexRotated, indexWeights, indexKey, indexKeyNorm;
  metal::MetalBuffer indexValue, indexGate, indexScores, indexMask;
  metal::MetalBuffer mtpHistory, mtpDraftPending;
  metal::MetalBuffer mtpEmbedding, mtpInput, mtpProjected, mtpResidual;

  static uint32_t moeTileRows(uint32_t chunks) { return chunks == 1 ? kPrefillRows : kTile; }
  // The rows whose attention projections one dispatch runs: the resident
  // chunk's, as its experts group across it; a streamed target's tile.
  static uint32_t attentionChunkRows(uint32_t chunks) { return moeTileRows(chunks); }

  // `contextTokens`: the window the target serves (QwenTargetGeometry::
  // contextTokens); `partBytes`: the latent attention's sums over parts of
  // the keys (ops::LatentAttention::mostPartBytes).
  template<class Allocate>
  void layout(const Hy4Layout &layout, uint32_t chunks, uint32_t contextTokens, uint64_t partBytes,
              Allocate allocate) {
    const uint64_t ffnRows = moeTileRows(chunks);
    const uint64_t ffnElements = std::max(uint64_t{kTile} * layout.intermediateSize,
                                          ffnRows * layout.expertIntermediateSize);
    const uint64_t rows = kTile, hidden = layout.hiddenSize, heads = layout.attentionQueryHeads;
    // The projections of a resident chunk's attention run once over its rows
    // (addAttentionHalf), so their inputs and outputs hold the chunk's.
    const uint64_t chunkRows = attentionChunkRows(chunks);
    const uint64_t attention = chunkRows * layout.attentionWidth;
    mix = allocate(ffnRows * 2 * HY4_HC_STREAMS * sizeof(float), "hy4/mixes");
    branch = allocate(ffnRows * hidden * sizeof(uint16_t), "hy4/branch");
    normalized = allocate(ffnRows * hidden * sizeof(uint16_t), "hy4/normalized");
    qa = allocate(chunkRows * layout.hy4.queryRank * sizeof(uint16_t), "hy4/query-a");
    qr = allocate(chunkRows * layout.hy4.queryRank * sizeof(uint16_t), "hy4/query-rank");
    q = allocate(attention * sizeof(uint16_t), "hy4/query-b");
    absorbed = allocate(rows * heads * HY4_KEY_WIDTH * sizeof(uint16_t), "hy4/absorbed-query");
    kv = allocate(chunkRows * HY4_KEY_WIDTH * sizeof(uint16_t), "hy4/kv-raw");
    latents = allocate(chunkRows * HY4_KEY_WIDTH * sizeof(uint16_t), "hy4/latents");
    gate = allocate(attention * sizeof(uint16_t), "hy4/gate");
    value = allocate(rows * heads * HY4_LATENT_WIDTH * sizeof(float), "hy4/latent-value");
    gated = allocate(attention * sizeof(uint16_t), "hy4/gated-value");
    const uint64_t keys = rows * std::max(layout.slidingWindow, layout.hy4.indexerTopK);
    keyIndices = allocate(keys * sizeof(uint32_t), "hy4/key-indices");
    keyCounts = allocate(rows * sizeof(uint32_t), "hy4/key-counts");
    scores = allocate(keys * heads * sizeof(float), "hy4/scores");
    parts = allocate(partBytes, "hy4/attention-parts");
    positions = allocate(chunkRows * sizeof(uint32_t), "hy4/positions");
    ffnGate = allocate(ffnElements * sizeof(uint16_t), "hy4/ffn-gate");
    ffnProduct = allocate(ffnElements * sizeof(uint16_t), "hy4/ffn-product");
    // A row's index scores, a group's each, through the last a verify block
    // reaches: SPLASH_SPECULATIVE_SCRATCH_TOKENS past the window.
    const uint64_t groups = (uint64_t{contextTokens} + SPLASH_SPECULATIVE_SCRATCH_TOKENS) / HY4_INDEX_GROUP;
    indexQuery = allocate(rows * HY4_INDEX_HEADS * HY4_INDEX_WIDTH * sizeof(float), "hy4/index-query");
    indexRotated = allocate(rows * HY4_INDEX_HEADS * HY4_INDEX_WIDTH * sizeof(uint16_t), "hy4/index-rotated");
    indexWeights = allocate(rows * HY4_INDEX_HEADS * sizeof(float), "hy4/index-weights");
    indexKey = allocate(rows * HY4_INDEX_WIDTH * sizeof(float), "hy4/index-key");
    indexKeyNorm = allocate(rows * HY4_INDEX_WIDTH * sizeof(uint16_t), "hy4/index-key-norm");
    indexValue = allocate(rows * HY4_INDEX_WIDTH * sizeof(float), "hy4/index-value");
    indexGate = allocate(rows * HY4_INDEX_WIDTH * sizeof(float), "hy4/index-gate");
    indexScores = allocate(rows * groups * sizeof(float), "hy4/index-scores");
    indexMask = allocate(rows * (groups / 32 + 1) * sizeof(uint32_t), "hy4/index-mask");
    const uint64_t latent = ffnRows * layout.expertInputSize * sizeof(uint16_t);
    routedInput = allocate(latent, "hy4/routed-input");
    routedOutput = allocate(latent, "hy4/routed-output");
    sharedOutput = allocate(ffnRows * hidden * sizeof(uint16_t), "hy4/shared-output");
    zeros = allocate(latent, "hy4/zeros");
    const uint64_t lookup = rows * layout.hy4.engramColumns() * layout.hy4.engramHeadDimension * sizeof(uint16_t);
    engramGather = allocate(lookup, "hy4/engram-gather");
    engramNormalized = allocate(lookup, "hy4/engram-normalized");
    engramKv = allocate(rows * hidden * (HY4_HC_STREAMS + 1) * sizeof(uint16_t), "hy4/engram-kv");
  }

  static uint64_t streamsBytes(const Hy4Layout &layout, uint32_t rows) {
    return uint64_t{rows} * layout.hiddenSize * HY4_HC_STREAMS * sizeof(float);
  }
  static uint32_t stageCount(const Hy4Layout &layout, uint32_t rows) {
    return rows * std::popcount(layout.hy4.engramLayers) * layout.hy4.engramColumns();
  }
  static uint64_t batchBytes(const Hy4Layout &layout, uint32_t rows, uint64_t tableRowBytes) {
    return streamsBytes(layout, rows) + uint64_t{stageCount(layout, rows)} * (tableRowBytes + sizeof(uint32_t));
  }
  static uint64_t decodeBytes(const Hy4Layout &layout) {
    return uint64_t{kDecodeStepRows} * HY4_KEY_WIDTH * sizeof(uint16_t) * std::popcount(layout.slidingLayers);
  }
  static uint64_t oneIndexDecodeBytes(const Hy4Layout &layout) {
    return uint64_t{kDecodeStepRows} * HY4_INDEX_WIDTH * sizeof(float) * layout.hy4SparseLayers();
  }
  static uint64_t verifyPriorBytes(const Hy4Layout &layout) {
    return uint64_t{kLanes} * (layout.hy4.engramNgram - 1) * sizeof(uint32_t);
  }
  static uint64_t verifyEngramBytes(const Hy4Layout &layout) {
    return uint64_t{kDecodeStepRows} * std::popcount(layout.hy4.engramLayers) * layout.hy4.engramColumns() *
           sizeof(uint32_t);
  }
  // The DFly drafter's kept key lists, its blocks' tokens, positions and
  // hidden rows, and DFly2.1's drafts' correction ranks and tokens.
  static constexpr uint32_t kDflyRows = kLanes * HY4_DFLY_BLOCK;
  static constexpr uint32_t kDflyDraftRows = kLanes * (HY4_DFLY_BLOCK - 1);
  static uint64_t dflyKeptBytes(const Hy4Layout &layout) {
    return uint64_t{HY4_DFLY_LAYERS} * kDecodeStepRows * (layout.hy4.indexerTopK + 1) * sizeof(uint32_t);
  }
  static uint64_t dflyLaneBytes(const Hy4Layout &layout) {
    return uint64_t{kLanes} * HY4_DFLY_LAYERS * (layout.hy4.indexerTopK + 1) * sizeof(uint32_t);
  }
  static uint64_t dflyBytes(const Hy4Layout &layout) {
    return dflyKeptBytes(layout) + dflyLaneBytes(layout) + 2 * uint64_t{kDflyRows} * sizeof(uint32_t) +
           uint64_t{kDflyRows} * layout.hiddenSize * sizeof(uint16_t) +
           uint64_t{kDflyDraftRows} * (HY4_DFLY_MOST_RANK * sizeof(uint16_t) + sizeof(uint32_t));
  }
  static QwenTargetScratchBytes bytes(const Hy4Layout &layout, uint32_t chunks, uint64_t tableRowBytes,
                                      uint32_t contextTokens, uint64_t partBytes) {
    QwenTargetScratchBytes result{batchBytes(layout, kPrefillRows, tableRowBytes) * chunks,
                                  decodeBytes(layout) + 2 * oneIndexDecodeBytes(layout) +
                                      verifyPriorBytes(layout) + verifyEngramBytes(layout)};
    if (layout.hy4.dflyEnabled) result.decode += dflyBytes(layout);
    if (chunks > 1) result.decode += batchBytes(layout, kDecodeStepRows, tableRowBytes);
    if (layout.hy4.mtpEnabled)
      result.prefill += uint64_t{kTile} * layout.hiddenSize * sizeof(uint16_t) * 7 +
                        uint64_t{kPrefillRows} * chunks * sizeof(uint32_t) + kLanes * layout.hy4PendingLayerBytes();
    else if (layout.hy4.dflyEnabled)
      result.prefill += uint64_t{kTile} * layout.hiddenSize * sizeof(uint16_t) * 7;
    Scratch scratch;
    scratch.layout(layout, chunks, contextTokens, partBytes, [&](uint64_t bytes, const char *) {
      result.prefill += bytes;
      return metal::MetalBuffer{};
    });
    return result;
  }
};

Hy4Target::Hy4Target(const Hy4Weights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                     const ops::ExecutionPlans &operators, uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights), scratch_(std::make_unique<Scratch>()),
      prefillChunks_(std::max(prefillChunks, 1u)) {
  const Hy4Layout &layout = weights_.layout;
  if (!weights_.mtp || !weights_.layers.empty()) requireLayers(weights_.layers.size(), layout.hy4KvLayers());
  const auto allocate = [&](uint64_t bytes, const char *label) {
    return backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  };
  const uint32_t chunks = prefillChunks_;
  // A device's steps take fewer sums over parts than the plan holds for any
  // (ops::LatentAttention::plannedPartBytes): 2 MB without neural
  // accelerators at 64 heads.
  const uint64_t partBytes = ops::LatentAttention::mostPartBytes(layout.attentionQueryHeads, operators.calibration());
  scratch_->layout(layout, chunks, geometry.contextTokens(), partBytes, allocate);
  std::memset(scratch_->zeros.contents(), 0, scratch_->zeros.sizeBytes());
  const uint64_t tableRowBytes = weights_.streamedTable ? weights_.streamedTable->table().rowBytes
                                                       : layout.hy4.engramHeadDimension;
  const auto allocateBatch = [&](uint32_t rows) {
    streams_.push_back(allocate(Scratch::streamsBytes(layout, rows), "hy4/streams"));
    const uint64_t count = Scratch::stageCount(layout, rows);
    engramBatches_.push_back({allocate(count * tableRowBytes, "hy4/engram-rows"),
                              allocate(count * sizeof(uint32_t), "hy4/engram-slots")});
  };
  for (uint32_t c = 0; c < chunks; ++c) {
    allocateBatch(kPrefillRows);
    if (layout.hy4.mtpEnabled)
      mtpPrefillTokens_.push_back(allocate(kPrefillRows * sizeof(uint32_t), "hy4/mtp-prefill-tokens"));
  }
  if (chunks > 1) allocateBatch(kDecodeStepRows);
  decodeLatents_ = allocate(Scratch::decodeBytes(layout), "hy4/decode-latents");
  decodeIndexValues_ = allocate(Scratch::oneIndexDecodeBytes(layout), "hy4/decode-index-value");
  decodeIndexGates_ = allocate(Scratch::oneIndexDecodeBytes(layout), "hy4/decode-index-gate");
  verifyPrior_ = allocate(Scratch::verifyPriorBytes(layout), "hy4/verify-prior");
  verifyEngram_ = allocate(Scratch::verifyEngramBytes(layout), "hy4/verify-engram");
  allocated_ = Scratch::bytes(layout, chunks, tableRowBytes, geometry.contextTokens(), partBytes);
  // DFly2's block runs over the MTP block's input scratch, and its commits
  // keep the trunk's hidden through MTP's history, with or without the block.
  // It is the layout's, as Scratch::bytes counts it, also where the block
  // stays unloaded beside streamed experts (Hy4MtpSource::loads).
  if (layout.hy4.mtpEnabled || layout.hy4.dflyEnabled) {
    const uint64_t bytes = uint64_t{kTile} * layout.hiddenSize * sizeof(uint16_t);
    scratch_->mtpEmbedding = allocate(bytes, "hy4/mtp-embedding");
    scratch_->mtpInput = allocate(2 * bytes, "hy4/mtp-input");
    scratch_->mtpProjected = allocate(bytes, "hy4/mtp-projected");
    scratch_->mtpResidual = allocate(2 * bytes, "hy4/mtp-residual");
    if (layout.hy4.mtpEnabled || layout.hy4.dflyEnabled)
      scratch_->mtpHistory = allocate(bytes, "hy4/mtp-history");
    if (layout.hy4.mtpEnabled)
      scratch_->mtpDraftPending = allocate(kLanes * layout.hy4PendingLayerBytes(), "hy4/mtp-draft-pending");
  }
  if (weights_.dfly) {
    if (!layout.hy4.dflyEnabled) throw std::invalid_argument("the Hy4 DFly drafter's layout does not plan it");
    const uint64_t topK = layout.hy4.indexerTopK;
    dflyKept_ = allocate(uint64_t{HY4_DFLY_LAYERS} * kDecodeStepRows * topK * sizeof(uint32_t), "hy4/dfly-kept");
    dflyKeptCounts_ = allocate(uint64_t{HY4_DFLY_LAYERS} * kDecodeStepRows * sizeof(uint32_t), "hy4/dfly-kept-counts");
    dflyLaneKeys_ = allocate(uint64_t{kLanes} * HY4_DFLY_LAYERS * topK * sizeof(uint32_t), "hy4/dfly-lane-keys");
    dflyLaneCounts_ = allocate(uint64_t{kLanes} * HY4_DFLY_LAYERS * sizeof(uint32_t), "hy4/dfly-lane-counts");
    std::memset(dflyLaneCounts_.contents(), 0, dflyLaneCounts_.sizeBytes());
    dflyTokens_ = allocate(uint64_t{Scratch::kDflyRows} * sizeof(uint32_t), "hy4/dfly-tokens");
    dflyPositions_ = allocate(uint64_t{Scratch::kDflyRows} * sizeof(uint32_t), "hy4/dfly-positions");
    dflyHidden_ = allocate(uint64_t{Scratch::kDflyRows} * layout.hiddenSize * sizeof(uint16_t), "hy4/dfly-hidden");
    dflyLow_ = allocate(uint64_t{Scratch::kDflyDraftRows} * HY4_DFLY_MOST_RANK * sizeof(uint16_t), "hy4/dfly-low");
    dflyDrafts_ = allocate(uint64_t{Scratch::kDflyDraftRows} * sizeof(uint32_t), "hy4/dfly-drafts");
  }
}

Hy4Target::~Hy4Target() = default;

QwenTargetScratchBytes Hy4Target::allocatedScratchBytes() const noexcept { return allocated_; }

metal::MetalBuffer Hy4Target::ring(const metal::MetalBuffer &state, uint32_t layer) const {
  const Hy4Layout &layout = weights_.layout;
  const uint64_t before = std::popcount(layout.slidingLayers & ((uint64_t{1} << layer) - 1));
  return backend_.view(state, before * layout.hy4WindowLayerBytes(), layout.hy4WindowLayerBytes());
}

metal::MetalBuffer Hy4Target::pending(const metal::MetalBuffer &state, uint32_t layer) const {
  const auto &layout = weights_.layout;
  const uint64_t bytes = layout.hy4PendingLayerBytes();
  return backend_.view(state, layout.hy4WindowBytes() + layout.hy4SparseLayer(layer) * bytes, bytes);
}

void Hy4Target::addAttentionTile(metal::CommandGraph &graph, uint32_t index, std::span<const LayerStep> steps,
                                 uint32_t rows, metal::MetalBuffer input, metal::MetalBuffer output,
                                 metal::MetalBuffer latents, const ops::LinearScratch &linearScratch,
                                 metal::MetalBuffer laneRows, metal::MetalBuffer retained,
                                 AttentionTileParts tile) {
  const auto &layout = weights_.layout;
  const auto &d = layout.hy4;
  const bool mtp = index == layout.layers;
  const Hy4LayerWeights &layer = mtp ? weights_.mtp->layer : weights_.layers[index];
  const auto &linear = operators_.linear();
  const bool contextOnly = !output;
  const bool whole = tile.parts == kAttentionAll && !tile.first;
  if (!whole && (mtp || contextOnly)) throw std::invalid_argument("invalid Hy4 attention tile parts");
  const auto part = [&](uint32_t p) { return (tile.parts & p) != 0; };
  // The tile's rows of the scratch its parts share with the chunk's
  // projections, from its first on (the per-head tiles read whole tiles of
  // rows); a tile that runs every part from row 0 takes the buffers.
  std::optional<Scratch> rowsScratch;
  if (!whole) {
    Scratch &t = rowsScratch.emplace(*scratch_);
    const auto of = [&](metal::MetalBuffer &buffer, uint64_t rowBytes) {
      buffer = backend_.view(buffer, tile.first * rowBytes, buffer.sizeBytes() - tile.first * rowBytes);
    };
    of(t.normalized, uint64_t{layout.hiddenSize} * sizeof(uint16_t));
    of(t.mix, 2 * HY4_HC_STREAMS * sizeof(float));
    of(t.qa, uint64_t{d.queryRank} * sizeof(uint16_t));
    of(t.qr, uint64_t{d.queryRank} * sizeof(uint16_t));
    of(t.q, uint64_t{layer.queryB.outputSize} * sizeof(uint16_t));
    of(t.kv, HY4_KEY_WIDTH * sizeof(uint16_t));
    of(t.gate, uint64_t{layer.attentionGate.outputSize} * sizeof(uint16_t));
    of(t.gated, uint64_t{layer.attentionOutput.inputSize} * sizeof(uint16_t));
    of(t.branch, uint64_t{layout.hiddenSize} * sizeof(uint16_t));
    of(t.positions, sizeof(uint32_t));
  }
  const Scratch &s = whole ? *scratch_ : *rowsScratch;
  const uint32_t heads = mtp ? weights_.mtp->heads : d.attentionHeads[index];
  const bool sliding = windowed(layout, index);
  const float theta = sliding ? d.slidingRopeTheta : layout.rotaryTheta;
  auto cache = cacheBindings(steps, sliding ? layout.slidingWindow : 0, d.indexerTopK, laneRows, rows);
  // The live draft's physical slots follow target token positions. Its
  // first logical row has no target token zero and must not write behind
  // the live page when the prefix ends exactly at a shared page boundary.
  cache.params.position_offset = mtp && d.mtpEnabled;
  const uint32_t stride = cache.params.key_stride;
  const auto keyCounts = s.keyCounts;
  if (part(kAttentionRead)) {
    ops::Hy4Cache::addPositions(graph, cache, s.positions, keyCounts);
    if (mtp)
      ops::Normalization::addRmsWithEpsilon(graph, input, layer.attentionNorm, s.normalized, layout.hiddenSize,
                                            rows, d.normEpsilon, ops::FloatOutput::BFloat16, true);
    else
      addMixNorm(graph, input, layer.attentionMix, s.mix, layer.attentionNorm, s.normalized, layout, rows);
  }
  if (contextOnly) {
    project(linear, graph, s.normalized, layer.kvA, s.kv, rows, linearScratch);
    ops::Hy4Latent::addKv(graph, s.kv, layer.kvNorm.buffer, latents, rows, 0, d.normEpsilon, theta, s.positions, true);
  } else {
    // q_a, kv_a and the gate read the same normalized rows, prepared once.
    if (part(kAttentionProjectInput)) {
      auto prepared = project(linear, graph, s.normalized, layer.queryA, s.qa, rows, linearScratch);
      prepared = project(linear, graph, s.normalized, layer.kvA, s.kv, rows, linearScratch, prepared);
      project(linear, graph, s.normalized, layer.attentionGate, s.gate, rows, linearScratch, prepared);
    }
    // The query rank's norm and the KV latent rows read different inputs:
    // one dispatch runs both.
    if (part(kAttentionQueryNorm))
      ops::Hy4Latent::addQueryNormKv(graph, s.qa, layer.queryNorm, s.qr, d.queryRank, s.kv, layer.kvNorm.buffer,
                                     latents, rows, d.normEpsilon, theta, s.positions);
    if (part(kAttentionProjectQuery)) project(linear, graph, s.qr, layer.queryB, s.q, rows, linearScratch);
    const Hy4PerHeadParams keyB{rows, heads, d.qkHeadDimension - HY4_ROPE_WIDTH, HY4_LATENT_WIDTH,
                                d.qkHeadDimension, HY4_KEY_WIDTH, 1, 0};
    // k_b into the absorbed query's latent part and the RoPE into its tail,
    // one dispatch on the decode tile.
    if (part(kAttentionCore) &&
        !ops::Hy4Latent::addPerHeadRope(graph, s.q, layer.keyB, s.absorbed, keyB, heads, d.qkHeadDimension, theta,
                                        s.positions, operators_.calibration())) {
      ops::Hy4Latent::addPerHead(graph, s.q, layer.keyB, s.absorbed, ops::FloatOutput::BFloat16, keyB,
                                 operators_.calibration(), {}, prefillRows_);
      ops::Hy4Latent::addQueryRope(graph, s.q, s.absorbed, rows, heads, d.qkHeadDimension, 0, theta, s.positions,
                                   true);
    }
  }
  const auto keyIndices = s.keyIndices;
  bool sparse = false;
  if (layer.indexer && part(kAttentionCore)) {
    const auto active = std::span(steps);
    const auto gather = [&](metal::MetalBuffer LayerStep::*member) {
      std::array<metal::MetalBuffer, kLanes> buffers{};
      std::transform(active.begin(), active.end(), buffers.begin(), [=](const LayerStep &step) { return step.*member; });
      return buffers;
    };
    const auto tables = gather(&LayerStep::indexTable);
    const auto pendingIn = gather(&LayerStep::pendingIn), pendingOut = gather(&LayerStep::pendingOut);
    auto binding = indexBindings(active, std::span(tables).first(steps.size()), theta, d.normEpsilon,
                                 laneRows, rows);
    // A group completed by the first token of a page lives in that page.
    binding.params.group_offset = cache.params.position_offset;
    sparse = !contextOnly && binding.params.score_stride > HY4_INDEX_TOP;
    const auto &w = *layer.indexer;
    const auto fp = [&](const ops::QuantizedSegment &weight, const metal::MetalBuffer &out) {
      return ops::FloatProjection{&weight, out, weight.outputSize, 0,
                                  linear.floatPlan(rows, weight)};
    };
    const std::array keyAndWeights{fp(w.key, s.indexKey), fp(w.headWeights, s.indexWeights)};
    ops::addGgufFloat(graph, s.normalized, std::span(keyAndWeights).first(sparse ? 2 : 1), rows,
                      ops::FloatOutput::Float32);
    ops::Normalization::addRmsWithEpsilon(graph, s.indexKey, w.keyNorm, s.indexKeyNorm, HY4_INDEX_WIDTH,
                                          rows, d.normEpsilon, ops::FloatOutput::BFloat16);
    const uint32_t first = layout.hy4SparseLayer(index) * kDecodeStepRows;
    const bool decode = !pendingOut.front();
    const auto value = decode ? rowsOf<float>(decodeIndexValues_, first, rows, HY4_INDEX_WIDTH) : s.indexValue;
    const auto gate = decode ? rowsOf<float>(decodeIndexGates_, first, rows, HY4_INDEX_WIDTH) : s.indexGate;
    const std::array pooled{fp(w.compressorValue, value), fp(w.compressorGate, gate)};
    ops::addGgufFloat(graph, s.indexKeyNorm, pooled, rows, ops::FloatOutput::Float32);
    ops::Hy4Indexer::addPool(graph, binding, value, gate, w.compressorApe, w.compressorNorm.buffer,
                            std::span(pendingIn).first(steps.size()), retained);
    if (sparse) {
      const std::array proj{fp(w.query, s.indexQuery)};
      ops::addGgufFloat(graph, s.qr, proj, rows, ops::FloatOutput::Float32);
      ops::Hy4Indexer::addQuery(graph, binding, s.indexQuery, s.positions, s.indexRotated);
      const auto scores = s.indexScores;
      ops::Hy4Indexer::addScores(graph, binding, s.indexRotated, s.indexWeights, scores, operators_.calibration());
      ops::Hy4Indexer::addSelect(graph, binding, scores, s.indexMask);
      ops::Hy4Cache::addSelectedKeys(graph, cache, latents, s.indexMask, binding.params.mask_words, keyIndices, keyCounts);
    }
    if (!decode) {
      for (const auto &step : steps) {
        for (const auto &capture : step.captures) {
          LayerStep prefix = step;
          prefix.rows = capture.row;
          const auto captureBinding = indexBindings(std::span(&prefix, 1), {}, theta, d.normEpsilon);
          const std::array in{step.pendingIn}, out{pending(capture.auxiliary, index)};
          ops::Hy4Indexer::addPending(graph, captureBinding, value, gate, in, out);
        }
      }
      ops::Hy4Indexer::addPending(graph, binding, value, gate, std::span(pendingIn).first(steps.size()),
                                 std::span(pendingOut).first(steps.size()), retained);
    }
  }
  if (contextOnly) {
    ops::Hy4Cache::addStore(graph, cache, latents, retained);
    return;
  }
  // The sliding ring takes the tile's latents: after the write where the tile
  // runs whole, with the attention that reads it where the chunk's tiles run
  // in parts.
  const auto updateRing = [&] {
    if (!sliding || !steps.front().ringOut) return;
    for (const auto &step : steps) {
      for (const auto &capture : step.captures) {
        LayerStep prefix = step;
        prefix.rows = capture.row;
        prefix.ringOut = ring(capture.auxiliary, index);
        const auto captureCache = cacheBindings(std::span(&prefix, 1), layout.slidingWindow);
        ops::Hy4Cache::addRingUpdate(graph, captureCache, latents);
      }
    }
    ops::Hy4Cache::addRingUpdate(graph, cache, latents);
  };
  if (part(kAttentionCore)) {
  if (!sparse) ops::Hy4Cache::addKeys(graph, cache, latents, keyIndices, keyCounts);
  if (dflyCapture_) {
    // A verify keeps its lists of the drafter's target layers for the commit.
    const auto &targets = Hy4DflyLayout::targetLayers;
    if (const auto at = std::find(targets.begin(), targets.end(), index); at != targets.end()) {
      const uint32_t slot = static_cast<uint32_t>(at - targets.begin()), topK = d.indexerTopK;
      Hy4DflyParams p{};
      p.top_k = topK;
      p.source_stride = stride;
      ops::Hy4DflyOps::addStepKeys(graph, keyIndices, keyCounts,
                                   rowsOf<uint32_t>(dflyKept_, slot * kDecodeStepRows, rows, topK),
                                   rowsOf<uint32_t>(dflyKeptCounts_, slot * kDecodeStepRows, rows, 1), rows, p);
    }
  }
  // A rotated format (kv::rotated) holds its rows' latents rotated: the
  // queries rotate alike, and the output rotates back before v_b.
  const bool rotated = kv::rotated(cache.format);
  if (rotated)
    ops::Hy4Latent::addRotation(graph, s.absorbed, rows * heads, HY4_KEY_WIDTH, false, true, cache.format);
  ops::LatentAttention::add(graph, s.absorbed, latents, {cache.inputs, cache.params.kv, cache.format}, keyIndices,
                            keyCounts, layer.attentionSinks, s.scores, s.parts, s.value, heads, stride,
                            1.0f / std::sqrt(float(d.qkHeadDimension)), rows, true, operators_.calibration());
  // The matrix passes write the values in bf16, which v_b reads as its
  // other kernels round them.
  const uint32_t bf16Values = ops::LatentAttention::matrixValues(rows, stride, operators_.calibration());
  if (rotated)
    ops::Hy4Latent::addRotation(graph, s.value, rows * heads, HY4_LATENT_WIDTH, true, bf16Values, cache.format);
  ops::Hy4Latent::addPerHead(graph, s.value, layer.valueB, s.gated, ops::FloatOutput::BFloat16,
                             {rows, heads, HY4_LATENT_WIDTH, d.valueHeadDimension, HY4_LATENT_WIDTH,
                              d.valueHeadDimension, bf16Values, 1},
                             operators_.calibration(), s.gate, prefillRows_);
  if (!whole) updateRing();
  }
  if (part(kAttentionProjectOutput))
    project(linear, graph, s.gated, layer.attentionOutput, s.branch, rows, linearScratch);
  if (part(kAttentionWrite)) {
    if (mtp) {
      ops::Hy4MtpOps::addResidual(graph, s.branch, layer.postAttentionNorm, input, output, layout.hiddenSize,
                                  rows, d.normEpsilon, true);
    } else {
      ops::Hy4HyperConnection::addNormWrite(graph, input, s.branch, layer.postAttentionNorm, d.normEpsilon, s.mix,
                                            output, layout.hiddenSize, rows);
    }
  }
  if (whole) updateRing();
}

void Hy4Target::addAttentionHalf(metal::CommandGraph &graph, uint32_t layer, std::span<const LayerStep> steps,
                                 uint32_t rows, metal::MetalBuffer input, metal::MetalBuffer output,
                                 metal::MetalBuffer latents, const ops::LinearScratch &linearScratch) {
  const bool mtp = layer == weights_.layout.layers && weights_.mtp.has_value();
  if (steps.empty() || steps.size() > kLanes || !rows || rows > kPrefillRows ||
      (mtp ? (rows > kTile || !steps.front().pendingOut || !steps.front().captures.empty())
           : layer >= weights_.layers.size()))
    throw std::invalid_argument("invalid Hy4 attention step");
  uint32_t covered = 0;
  const bool sliding = windowed(weights_.layout, layer);
  const bool indexed = mtp || weights_.layers[layer].indexer.has_value();
  for (const auto &step : steps) {
    if (step.rowBegin != covered || !step.rows || step.rows > rows - covered ||
        step.position > HY4_KEY_POSITION_MASK - step.rows ||
        (sliding ? !step.ring || bool(step.ringOut) != bool(steps.front().ringOut) : !step.pageTable) ||
        (indexed && (!step.indexTable || !step.pendingIn ||
                     bool(step.pendingOut) != bool(steps.front().pendingOut) ||
                     step.indexOffset != steps.front().indexOffset || (!step.pendingOut && step.rows != 1))) ||
        (!sliding && !indexed && step.position + step.rows > weights_.layout.hy4.indexerTopK))
      throw std::invalid_argument("Hy4 attention sequences do not cover the step");
    covered += step.rows;
  }
  if (covered != rows) throw std::invalid_argument("Hy4 attention sequences do not cover the step");
  if (rows <= kTile) {
    addAttentionTile(graph, layer, steps, rows, input, output, latents ? latents : scratch_->latents, linearScratch);
    return;
  }
  const uint32_t width = weights_.layout.hiddenSize * HY4_HC_STREAMS;
  // Tile `first`'s sequences and rows, through `parts` of an attention tile.
  const auto addTile = [&](uint32_t first, uint32_t count, AttentionTileParts parts) {
    std::array<LayerStep, kLanes> tile;
    std::array<std::vector<QwenTargetStateCapture>, kLanes> captures;
    uint32_t sequences = 0;
    for (const auto &step : steps) {
      const uint32_t start = std::max(first, step.rowBegin);
      const uint32_t end = std::min(first + count, step.rowBegin + step.rows);
      if (start >= end) continue;
      auto &tileCaptures = captures[sequences];
      LayerStep &part = tile[sequences++];
      part = step;
      part.position += start - step.rowBegin;
      part.rowBegin = start - first;
      part.rows = end - start;
      if (start > step.rowBegin) {
        part.ring = step.ringOut;
        part.pendingIn = step.pendingOut;
      }
      const uint32_t sequenceStart = start - step.rowBegin;
      for (auto capture : step.captures) {
        if (capture.row <= sequenceStart || capture.row > sequenceStart + part.rows) continue;
        capture.row -= sequenceStart;
        tileCaptures.push_back(std::move(capture));
      }
      part.captures = tileCaptures;
    }
    const bool whole = parts.parts == kAttentionAll && !parts.first;
    auto tileLatents = latents  ? rowsOf<uint16_t>(latents, first, count, HY4_KEY_WIDTH)
                       : whole ? scratch_->latents
                               : rowsOf<uint16_t>(scratch_->latents, first, count, HY4_KEY_WIDTH);
    addAttentionTile(graph, layer, std::span(tile).first(sequences), count, rowsOf<float>(input, first, count, width),
                     rowsOf<float>(output, first, count, width), tileLatents, linearScratch, {}, {}, parts);
  };
  // A resident chunk's projections run once over the rows of its tiles: a
  // 256-row tile gives the output projection 96 threadgroups that each walk
  // 16384 inputs, and q_a and kv_a 32 and 18, which leave most of the GPU
  // idle. Each row is computed as its tile computes it. The tiles run the
  // parts between the projections in their order, on their rows of the
  // scratch. A last partial tile whose plans are not the chunk's (one the
  // decode tiles hold) runs whole after them, on its own plans.
  uint32_t batched = 0;
  if (!mtp && output && Scratch::attentionChunkRows(prefillChunks_) >= rows) {
    const auto &linear = operators_.linear();
    const Hy4LayerWeights &weights = weights_.layers[layer];
    const std::array projections{&weights.queryA, &weights.kvA, &weights.attentionGate, &weights.queryB,
                                 &weights.attentionOutput};
    const uint32_t tail = rows % kTile;
    const bool joined = !tail || std::all_of(projections.begin(), projections.end(), [&](const ops::Projection *p) {
      return linear.plan(*p, tail).configuration() == linear.plan(*p, rows).configuration();
    });
    batched = joined ? rows : rows - tail;
  }
  if (batched > kTile) {
    const Scratch &s = *scratch_;
    const auto &linear = operators_.linear();
    const Hy4LayerWeights &weights = weights_.layers[layer];
    const auto tiles = [&](uint32_t parts) {
      for (uint32_t first = 0; first < batched; first += kTile)
        addTile(first, std::min(kTile, batched - first), {first, parts});
    };
    tiles(kAttentionRead);
    auto prepared = project(linear, graph, s.normalized, weights.queryA, s.qa, batched, linearScratch);
    prepared = project(linear, graph, s.normalized, weights.kvA, s.kv, batched, linearScratch, prepared);
    project(linear, graph, s.normalized, weights.attentionGate, s.gate, batched, linearScratch, prepared);
    tiles(kAttentionQueryNorm);
    project(linear, graph, s.qr, weights.queryB, s.q, batched, linearScratch);
    tiles(kAttentionCore);
    project(linear, graph, s.gated, weights.attentionOutput, s.branch, batched, linearScratch);
    tiles(kAttentionWrite);
  }
  for (uint32_t first = batched > kTile ? batched : 0; first < rows; first += kTile)
    addTile(first, std::min(kTile, rows - first), AttentionTileParts());
}

void Hy4Target::addDenseFfnHalf(metal::CommandGraph &graph, uint32_t index, uint32_t rows, metal::MetalBuffer input,
                                metal::MetalBuffer output, const ops::LinearScratch &linearScratch) {
  const auto &layout = weights_.layout;
  const auto &layer = weights_.layers.at(index);
  const auto &weights = std::get<QwenDenseFfnWeights>(layer.ffn);
  const Scratch &s = *scratch_;
  const auto &linear = operators_.linear();
  const uint32_t width = layout.hiddenSize * HY4_HC_STREAMS;
  for (uint32_t first = 0; first < rows; first += kTile) {
    const uint32_t count = std::min(kTile, rows - first);
    auto x = rowsOf<float>(input, first, count, width), y = rowsOf<float>(output, first, count, width);
    addMixNorm(graph, x, layer.ffnMix, s.mix, layer.ffnNorm, s.normalized, layout, count);
    const ops::SwiGluProjections ffn{&weights.gate, &weights.up, &weights.down};
    linear.addGateUp(graph, ffn, {s.normalized, s.ffnGate, s.ffnProduct, linearScratch}, count, count);
    project(linear, graph, s.ffnProduct, weights.down, s.branch, count, linearScratch);
    ops::Hy4HyperConnection::addNormWrite(graph, x, s.branch, layer.postFfnNorm, layout.hy4.normEpsilon, s.mix, y,
                                          layout.hiddenSize, count);
  }
}

void Hy4Target::addMoeFfnHalf(metal::CommandGraph &graph, uint32_t index, uint32_t rows, metal::MetalBuffer input,
                              metal::MetalBuffer output, const ops::LinearScratch &linearScratch,
                              const ops::MoeScratch &moeScratch) {
  const auto &layout = weights_.layout;
  const bool mtp = index == layout.layers && weights_.mtp.has_value();
  const auto &layer = mtp ? weights_.mtp->layer : weights_.layers.at(index);
  const auto &weights = std::get<Hy4MoeWeights>(layer.ffn);
  const auto &linear = operators_.linear();
  const Scratch &s = *scratch_;
  const auto shape = layout.moeBlockShape();
  const uint32_t width = layout.hiddenSize * (mtp ? 1 : HY4_HC_STREAMS);
  const ops::SwiGluProjections shared{&weights.shared.gate, &weights.shared.up, &weights.shared.down};
  // Group across the resident chunk so each expert has more rows per dispatch.
  // Streamed experts retain the smaller tile budget for the Metal queue.
  const uint32_t capacity = mtp || weights.block.stream ? kTile : Scratch::moeTileRows(prefillChunks_);
  // Preserve the original projection choices for the final partial tile: it
  // joins the group where its projections' plans and its router's tile are
  // the group's (a tail past the decode tiles' rows), and runs alone on its
  // own plans otherwise.
  const uint32_t tail = rows % kTile, wholeTiles = rows - tail;
  const auto joins = [&] {
    using ops::LinearEpilogue;
    const std::array<std::pair<const ops::Projection *, LinearEpilogue>, 5> projections{
        {{&weights.routedDown, LinearEpilogue::None},
         {&weights.shared.gate, LinearEpilogue::None},
         {&weights.shared.up, LinearEpilogue::UpWithGate},
         {&weights.shared.down, LinearEpilogue::None},
         {&weights.routedUp, LinearEpilogue::Residual}}};
    return tail > ops::kMaximumDecodeTileRows &&
           std::all_of(projections.begin(), projections.end(),
                       [&](const auto &p) {
                         return linear.plan(*p.first, tail, p.second).configuration() ==
                                linear.plan(*p.first, rows, p.second).configuration();
                       }) &&
           operators_.moe(shape, geometry_.moeRouterFormat, tail, kMoeStep).configuration().router ==
               operators_.moe(shape, geometry_.moeRouterFormat, kTile, kMoeStep).configuration().router;
  };
  const uint32_t tile = capacity >= rows && wholeTiles && tail && joins()
                            ? rows
                            : std::max(kTile, std::min(capacity, wholeTiles));
  for (uint32_t first = 0; first < rows; first += tile) {
    const uint32_t count = std::min(tile, rows - first);
    auto x = rowsOf<float>(input, first, count, width), y = rowsOf<float>(output, first, count, width);
    if (mtp)
      ops::Normalization::addRmsWithEpsilon(graph, x, layer.ffnNorm, s.normalized, layout.hiddenSize, count,
                                            layout.hy4.normEpsilon, ops::FloatOutput::BFloat16);
    else
      addMixNorm(graph, x, layer.ffnMix, s.mix, layer.ffnNorm, s.normalized, layout, count);
    // Larger batches reuse the 256-row router's accumulation path. Only the
    // grouping spans more rows, with the same M32 expert tile configuration.
    const auto plan = ops::MoE::plan(operators_.moe(shape, geometry_.moeRouterFormat, std::min(count, kTile), kMoeStep),
                                     count, moeScratch);
    const ops::MoeBuffers buffers{.input = s.routedInput, .residual = s.zeros, .output = s.routedOutput,
                                  .scratch = moeScratch, .routerInput = s.normalized};
    // The routed experts' down projection into latent space.
    linear.addProjection(graph, s.normalized, weights.routedDown, s.routedInput, count, linearScratch);
    ops::MoE::addRouting(graph, buffers, weights.block, plan);
    if (weights.block.stream) {
      const ops::MoeLoadPart part{&buffers, &plan};
      const std::function<void()> resident = [&] { ops::MoE::addResident(graph, buffers, weights.block, plan); };
      weights.block.stream->addLoad(graph, std::span(&part, 1), weights.block.streamBlock, std::span(&resident, 1));
    }
    ops::MoE::addRouted(graph, buffers, weights.block, plan);
    // The shared expert, then the routed up projection over its output.
    linear.addGateUp(graph, shared, {s.normalized, s.ffnGate, s.ffnProduct, linearScratch}, count, count);
    linear.addProjection(graph, s.ffnProduct, weights.shared.down, s.sharedOutput, count, linearScratch);
    linear.addResidualProjection(graph, s.routedOutput, weights.routedUp, s.sharedOutput, s.branch,
                                  count, linearScratch);
    if (mtp) {
      ops::Hy4MtpOps::addResidual(graph, s.branch, layer.postFfnNorm, x, y, layout.hiddenSize, count,
                                  layout.hy4.normEpsilon);
    } else {
      ops::Hy4HyperConnection::addNormWrite(graph, x, s.branch, layer.postFfnNorm, layout.hy4.normEpsilon, s.mix, y,
                                            layout.hiddenSize, count);
    }
  }
}

void Hy4Target::addMtpInput(metal::CommandGraph &graph, uint32_t rows, metal::MetalBuffer tokens,
                           metal::MetalBuffer hidden, const ops::LinearScratch &linear,
                           const QwenTargetRequest *request, uint64_t first) {
  if (!weights_.mtp || !rows || rows > kTile) throw std::invalid_argument("invalid Hy4 MTP tile");
  const auto &mtp = *weights_.mtp;
  const uint32_t width = weights_.layout.hiddenSize;
  const float epsilon = weights_.layout.hy4.normEpsilon;
  const auto &s = *scratch_;
  addEmbedding(graph, tokens, s.mtpEmbedding, rows, ops::StepKind::Decode);
  // An image's rows in place of their placeholder tokens' embeddings.
  if (request && request->addEmbeddedRows) request->addEmbeddedRows(graph, s.mtpEmbedding, first, rows, 0);
  ops::Hy4MtpOps::addInput(graph, s.mtpEmbedding, mtp.embeddingNorm, hidden, mtp.hiddenNorm,
                           s.mtpInput, width, rows, epsilon);
  operators_.linear().addProjection(graph, s.mtpInput, mtp.inputProjection, s.mtpProjected, rows, linear);
}

void Hy4Target::addMtp(metal::CommandGraph &graph, std::span<const LayerStep> steps, uint32_t rows,
                      metal::MetalBuffer tokens, metal::MetalBuffer hidden, metal::MetalBuffer draftHidden,
                      const ops::LinearScratch &linear, const ops::MoeScratch &moe,
                      const QwenTargetRequest *request, uint64_t first) {
  addMtpInput(graph, rows, tokens, hidden, linear, request, first);
  const auto &mtp = *weights_.mtp;
  const uint32_t layer = weights_.layout.layers, width = weights_.layout.hiddenSize;
  const float epsilon = weights_.layout.hy4.normEpsilon;
  const auto &s = *scratch_;
  addAttentionHalf(graph, layer, steps, rows, s.mtpProjected, s.mtpResidual, {}, linear);
  addMoeFfnHalf(graph, layer, rows, s.mtpResidual, s.mtpResidual, linear, moe);
  ops::Normalization::addRmsWithEpsilon(graph, s.mtpResidual, mtp.headNorm, draftHidden, width, rows,
                                        epsilon, ops::FloatOutput::BFloat16);
}

metal::MetalBuffer Hy4Target::mtpHidden(const metal::MetalBuffer &state) const {
  const auto &layout = weights_.layout;
  const uint64_t offset = layout.hy4WindowBytes() + layout.hy4KvLayers() * layout.hy4PendingLayerBytes();
  return backend_.view(state, offset, layout.hiddenSize * sizeof(uint16_t));
}

// Pair each token with the preceding trunk's post-norm hidden row. The
// block's own cache positions start at zero with token one of the trunk.
void Hy4Target::addMtpPrefill(metal::CommandGraph &graph, uint32_t batch, const QwenTargetPrefillChunk &chunk,
                             const kv::PageStorage &kv, metal::MetalBuffer hidden) {
  const auto &layout = weights_.layout;
  const uint32_t width = layout.hiddenSize, layer = layout.layers, region = layout.hy4SparseLayer(layer);
  const auto tokens = mtpPrefillTokens_[batch];
  for (const auto &seq : chunk.sequences) {
    const uint32_t position = static_cast<uint32_t>(seq.chunk.committed_tokens);
    const uint32_t skip = position == 0;
    std::memcpy(static_cast<uint32_t *>(tokens.contents()) + seq.rowBegin, seq.request.tokens.data() + position,
                seq.rows * sizeof(uint32_t));
    const auto output = pending(seq.auxiliaryOut, layer);
    for (uint32_t first = skip; first < seq.rows; first += kTile) {
      const uint32_t rows = std::min(kTile, seq.rows - first), begin = seq.rowBegin + first;
      const auto history = scratch_->mtpHistory;
      if (first) {
        ops::RowCopy::add(graph, hidden, {begin - 1, width}, history, {0, width}, rows, width);
      } else {
        ops::RowCopy::add(graph, mtpHidden(seq.auxiliaryIn), {0, width}, history, {0, width}, 1, width);
        if (rows > 1)
          ops::RowCopy::add(graph, hidden, {begin, width}, history, {1, width}, rows - 1, width);
      }
      std::vector<QwenTargetStateCapture> captures;
      for (auto capture : seq.stateCaptures) {
        if (capture.row <= first || capture.row > first + rows) continue;
        capture.row -= first;
        captures.push_back(std::move(capture));
      }
      const LayerStep step{.position = position + first - 1, .rows = rows,
                           .pageTable = seq.pageTables[kv.layout().blockPage(region)],
                           .kvRegion = kv.layers()[region], .captures = captures, .indexTable = seq.indexTable,
                           .pendingIn = first == skip ? pending(seq.auxiliaryIn, layer) : output,
                           .pendingOut = output, .indexOffset = kv.indexOffset(region),
                           .format = kv.layout().format};
      addMtpInput(graph, rows, rowsOf<uint32_t>(tokens, begin, rows, 1), history, chunk.buffers.linearScratch,
                  &seq.request, uint64_t{position} + first);
      addAttentionTile(graph, layer, std::span(&step, 1), rows, scratch_->mtpProjected, {}, scratch_->latents,
                       chunk.buffers.linearScratch);
    }
    for (const auto &capture : seq.stateCaptures)
      ops::RowCopy::add(graph, hidden, {seq.rowBegin + capture.row - 1, width}, mtpHidden(capture.auxiliary),
                        {0, width}, 1, width);
    ops::RowCopy::add(graph, hidden, {seq.rowBegin + seq.rows - 1, width}, mtpHidden(seq.auxiliaryOut),
                      {0, width}, 1, width);
  }
}

// Without the MTP block, DFly2's fusion reads the trunk's hidden row a state
// keeps alone: each capture's and the chunk's last.
void Hy4Target::addHiddenPrefill(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk,
                                 metal::MetalBuffer hidden) {
  const uint32_t width = weights_.layout.hiddenSize;
  for (const auto &seq : chunk.sequences) {
    for (const auto &capture : seq.stateCaptures)
      ops::RowCopy::add(graph, hidden, {seq.rowBegin + capture.row - 1, width}, mtpHidden(capture.auxiliary),
                        {0, width}, 1, width);
    ops::RowCopy::add(graph, hidden, {seq.rowBegin + seq.rows - 1, width}, mtpHidden(seq.auxiliaryOut),
                      {0, width}, 1, width);
  }
}

Hy4Target::LayerStep Hy4Target::mtpStep(std::span<const metal::MetalBuffer> pages, const metal::MetalBuffer &index,
                                          const kv::PageStorage &kv, uint32_t position, uint32_t rows, uint32_t row,
                                          const metal::MetalBuffer &in, const metal::MetalBuffer &out,
                                          uint32_t draftDepth) {
  const auto &layout = weights_.layout;
  const uint32_t layer = layout.layers, region = layout.hy4SparseLayer(layer);
  const uint64_t bytes = layout.hy4PendingLayerBytes();
  const auto stage = backend_.view(scratch_->mtpDraftPending, row * bytes, bytes);
  return {.position = position - 1, .rows = rows, .rowBegin = row, .pageTable = pages[kv.layout().blockPage(region)],
          .kvRegion = kv.layers()[region],
          .indexTable = index, .pendingIn = draftDepth ? stage : pending(in, layer),
          .pendingOut = out ? pending(out, layer) : stage, .indexOffset = kv.indexOffset(region),
          .format = kv.layout().format};
}

void Hy4Target::addMtpCommit(metal::CommandGraph &graph, const ops::StepRows &step,
                             const QwenTargetCommitBuffers &commit, std::span<const LayerStep> sequences,
                             metal::MetalBuffer tokens, metal::MetalBuffer hidden, const ops::LinearScratch &linear) {
  const uint32_t width = weights_.layout.hiddenSize;
  for (uint32_t i = 0; i < step.lanes; ++i)
    ops::Hy4MtpOps::addCommitHidden(graph, hidden, mtpHidden(commit.auxiliaryIn[i]), mtpHidden(commit.auxiliaryOut[i]),
                                  commit.laneRows, commit.retainedRows, scratch_->mtpHistory,
                                  width, chainRows(step), i);
  // Without the block, the hidden its state keeps is all a commit writes.
  if (!weights_.mtp) return;
  addMtpInput(graph, step.rows, tokens, scratch_->mtpHistory, linear);
  addAttentionTile(graph, weights_.layout.layers, sequences, step.rows, scratch_->mtpProjected, {}, scratch_->latents,
                   linear, commit.laneRows, commit.retainedRows);
}

void Hy4Target::addDfly(metal::CommandGraph &graph, std::span<const DflyLane> lanes, const kv::PageStorage &kv,
                        metal::MetalBuffer anchors, metal::MetalBuffer hidden, const ops::LinearScratch &linearScratch) {
  if (!weights_.dfly || lanes.empty() || lanes.size() > kLanes) throw std::invalid_argument("invalid Hy4 DFly block");
  const auto &dfly = *weights_.dfly;
  const auto &layout = weights_.layout;
  const auto &d = layout.hy4;
  const Scratch &s = *scratch_;
  const auto &linear = operators_.linear();
  const uint32_t count = static_cast<uint32_t>(lanes.size()), rows = count * dfly.blockSlots;
  const uint32_t width = layout.hiddenSize, heads = Hy4DflyLayout::heads, topK = d.indexerTopK;
  const float epsilon = d.normEpsilon, theta = layout.rotaryTheta;
  Hy4DflyParams p{};
  p.lanes = count;
  p.rows = rows;
  p.block = dfly.blockSlots;
  p.fusion_slots = dfly.fusionSlots;
  p.mask_token = Hy4DflyLayout::maskToken;
  p.top_k = topK;
  p.key_stride = topK + HY4_DFLY_BLOCK;
  p.width = width;
  auto addresses = std::make_shared<std::vector<metal::MetalBuffer>>();
  for (uint32_t i = 0; i < count; ++i) {
    p.positions[i] = lanes[i].position;
    p.state_lanes[i] = lanes[i].stateLane;
    addresses->push_back(lanes[i].pageTable);
  }
  dflyLanes_ = count;
  ops::Hy4DflyOps::addBlock(graph, anchors, dflyTokens_, dflyPositions_, p);
  addEmbedding(graph, dflyTokens_, s.mtpEmbedding, rows, ops::StepKind::Decode);
  // The block's first fusionSlots slots add the MTP fusion of each lane's
  // anchor's embedding (slot 0's) and the trunk's hidden before it, each
  // through its own gate.
  ops::Hy4MtpOps::addInput(graph, s.mtpEmbedding, dfly.fusionEmbeddingNorm, hidden, dfly.fusionHiddenNorm,
                           s.mtpInput, width, count, epsilon);
  linear.addProjection(graph, s.mtpInput, dfly.fusionProjection, s.mtpProjected, count, linearScratch);
  const auto x = s.mtpResidual;
  ops::Hy4DflyOps::addFuse(graph, s.mtpEmbedding, s.mtpProjected, dfly.fusionGate, x, p);
  for (uint32_t i = 0; i < Hy4DflyLayout::layers; ++i) {
    const Hy4LayerWeights &layer = dfly.layers[i];
    const SplashKvLayer region = kv.layers()[layout.hy4SparseLayer(Hy4DflyLayout::targetLayers[i])];
    ops::Normalization::addRmsWithEpsilon(graph, x, layer.attentionNorm, s.normalized, width, rows, epsilon,
                                          ops::FloatOutput::BFloat16);
    auto prepared = project(linear, graph, s.normalized, layer.queryA, s.qa, rows, linearScratch);
    prepared = project(linear, graph, s.normalized, layer.kvA, s.kv, rows, linearScratch, prepared);
    project(linear, graph, s.normalized, layer.attentionGate, s.gate, rows, linearScratch, prepared);
    ops::Normalization::addRmsWithEpsilon(graph, s.qa, layer.queryNorm, s.qr, d.queryRank, rows, epsilon,
                                          ops::FloatOutput::BFloat16, true);
    project(linear, graph, s.qr, layer.queryB, s.q, rows, linearScratch);
    ops::Hy4Latent::addKv(graph, s.kv, layer.kvNorm.buffer, s.latents, rows, 0, epsilon, theta, dflyPositions_, true);
    ops::Hy4Latent::addPerHead(graph, s.q, layer.keyB, s.absorbed, ops::FloatOutput::BFloat16,
                               {rows, heads, d.qkHeadDimension - HY4_ROPE_WIDTH, HY4_LATENT_WIDTH, d.qkHeadDimension,
                                HY4_KEY_WIDTH, 1, 0},
                               operators_.calibration());
    ops::Hy4Latent::addQueryRope(graph, s.q, s.absorbed, rows, heads, d.qkHeadDimension, 0, theta, dflyPositions_, true);
    // The block's own latents sit beside the target's rotated rows of a
    // rotated format: they rotate too, with the queries, and the output
    // back.
    const kv::Format format = kv.layout().format;
    const bool rotated = kv::rotated(format);
    if (rotated) {
      ops::Hy4Latent::addRotation(graph, s.absorbed, rows * heads, HY4_KEY_WIDTH, false, true, format);
      ops::Hy4Latent::addRotation(graph, s.latents, rows, HY4_KEY_WIDTH, false, true, format);
    }
    p.layer = i;
    ops::Hy4DflyOps::addKeys(graph, dflyLaneKeys_, dflyLaneCounts_, s.keyIndices, s.keyCounts, p);
    ops::LatentAttention::add(graph, s.absorbed, s.latents, {addresses, region, kv.layout().format}, s.keyIndices,
                              s.keyCounts, layer.attentionSinks, s.scores, s.parts, s.value, heads, p.key_stride,
                              1.0f / std::sqrt(float(d.qkHeadDimension)), rows, true, operators_.calibration());
    const uint32_t bf16Values = ops::LatentAttention::matrixValues(rows, p.key_stride, operators_.calibration());
    if (rotated) ops::Hy4Latent::addRotation(graph, s.value, rows * heads, HY4_LATENT_WIDTH, true, bf16Values, format);
    ops::Hy4Latent::addPerHead(graph, s.value, layer.valueB, s.gated, ops::FloatOutput::BFloat16,
                               {rows, heads, HY4_LATENT_WIDTH, d.valueHeadDimension, HY4_LATENT_WIDTH,
                                d.valueHeadDimension, bf16Values, 1},
                               operators_.calibration(), s.gate);
    project(linear, graph, s.gated, layer.attentionOutput, s.branch, rows, linearScratch);
    ops::Hy4MtpOps::addResidual(graph, s.branch, layer.postAttentionNorm, x, x, width, rows, epsilon);
    ops::Normalization::addRmsWithEpsilon(graph, x, layer.ffnNorm, s.normalized, width, rows, epsilon,
                                          ops::FloatOutput::BFloat16);
    const auto &ffn = std::get<QwenDenseFfnWeights>(layer.ffn);
    linear.addGateUp(graph, {&ffn.gate, &ffn.up, &ffn.down}, {s.normalized, s.ffnGate, s.ffnProduct, linearScratch},
                     rows, rows);
    project(linear, graph, s.ffnProduct, ffn.down, s.branch, rows, linearScratch);
    ops::Hy4DflyOps::addAdd(graph, x, s.branch, p);
  }
  ops::Normalization::addRmsWithEpsilon(graph, x, dfly.finalNorm, dflyHidden_, width, rows, epsilon,
                                        ops::FloatOutput::BFloat16);
}

void Hy4Target::addDflyLogits(metal::CommandGraph &graph, uint32_t lanes, uint32_t draft, metal::MetalBuffer previous,
                              metal::MetalBuffer corrected, metal::MetalBuffer logits,
                              const ops::LinearScratch &linearScratch, bool headed) {
  if (!weights_.dfly || lanes != dflyLanes_ || draft + 1 >= HY4_DFLY_BLOCK ||
      weights_.dfly->draftSlot(draft) >= weights_.dfly->blockSlots || (headed && !weights_.dfly->correctionRank))
    throw std::invalid_argument("invalid Hy4 DFly draft");
  const auto &dfly = *weights_.dfly;
  const auto &layout = weights_.layout;
  const Scratch &s = *scratch_;
  const auto &linear = operators_.linear();
  const uint32_t width = layout.hiddenSize, slot = dfly.draftSlot(draft);
  const auto row = rowsOf<uint16_t>(dflyHidden_, slot * lanes, lanes, width);
  addEmbedding(graph, previous, s.mtpEmbedding, lanes, ops::StepKind::Decode);
  // [hidden_norm(h_slot) :: embed_norm(embedding of the token before it)]
  ops::Hy4MtpOps::addInput(graph, row, dfly.correctionHiddenNorm, s.mtpEmbedding, dfly.correctionEmbeddingNorm,
                           s.mtpInput, width, lanes, layout.hy4.normEpsilon);
  linear.addGateUp(graph, {&dfly.correctionGate, &dfly.correctionUp, &dfly.correctionDown},
                   {s.mtpInput, s.ffnGate, s.ffnProduct, linearScratch}, lanes, lanes);
  Hy4DflyParams p{};
  p.lanes = lanes;
  if (!dfly.correctionRank) {
    // DFly2: the head over h + down(...), rounded to bf16.
    project(linear, graph, s.ffnProduct, dfly.correctionDown, s.branch, lanes, linearScratch);
    p.rows = lanes * dfly.blockSlots;
    p.width = width;
    p.slot = slot;
    ops::Hy4DflyOps::addCorrect(graph, dflyHidden_, s.branch, corrected, p);
    addHeadBatch(graph, corrected, corrected, logits, lanes, linearScratch);
    return;
  }
  // DFly2.1: the head over h, plus scale_k * out(down(...)), the rank kept
  // for the draft's confidence. A projection reads and writes whole row
  // tiles, so each draft's ranks take kLanes rows, and the head reads the
  // slot's rows to the end of the block.
  const auto low = rowsOf<uint16_t>(dflyLow_, draft * kLanes, kLanes, dfly.correctionRank);
  project(linear, graph, s.ffnProduct, dfly.correctionDown, low, lanes, linearScratch);
  if (!headed) {
    const auto tail = rowsOf<uint16_t>(dflyHidden_, slot * lanes, Scratch::kDflyRows - slot * lanes, width);
    addHeadBatch(graph, tail, tail, logits, lanes, linearScratch);
  }
  p.vocabulary = geometry_.vocabularySize;
  p.rank = dfly.correctionRank;
  p.scale = static_cast<const float *>(dfly.correctionScale.contents())[draft];
  ops::Hy4DflyOps::addLogits(graph, dfly.correctionOut.plane0, low, logits, p);
}

uint32_t Hy4Target::dflyHeadDrafts(uint32_t lanes, uint32_t first, uint32_t most,
                                   const metal::MetalBuffer &logits) const {
  if (!weights_.dfly || !weights_.dfly->correctionRank || lanes != dflyLanes_) return 0;
  const auto &dfly = *weights_.dfly;
  const uint64_t rowBytes = uint64_t{geometry_.vocabularySize} * sizeof(float);
  const uint32_t slot = dfly.draftSlot(first);
  // The drafts the block holds from `first`, and of those the most whose
  // pass's storage rows the block's rows past the first's and `logits` hold.
  uint32_t count = std::min(most, slot < dfly.blockSlots ? dfly.blockSlots - slot : 0U);
  count = std::min(count, HY4_DFLY_BLOCK - 1 - std::min(first, HY4_DFLY_BLOCK - 1));
  for (; count > 1; --count) {
    const uint32_t storage = operators_.linear().storageRows(count * lanes, vocabularyProjection().shape());
    if (uint64_t{storage} * rowBytes <= logits.sizeBytes() && slot * lanes + storage <= Scratch::kDflyRows) break;
  }
  return count;
}

void Hy4Target::addDflyHeads(metal::CommandGraph &graph, uint32_t lanes, uint32_t first, uint32_t count,
                             metal::MetalBuffer logits, const ops::LinearScratch &linearScratch) const {
  if (!count || dflyHeadDrafts(lanes, first, count, logits) < count)
    throw std::invalid_argument("invalid Hy4 DFly heads");
  const uint32_t slot = weights_.dfly->draftSlot(first);
  const auto rows = rowsOf<uint16_t>(dflyHidden_, slot * lanes, Scratch::kDflyRows - slot * lanes,
                                     geometry_.hiddenSize);
  addHeadBatch(graph, rows, rows, logits, count * lanes, linearScratch);
}

metal::MetalBuffer Hy4Target::dflyDraftLogits(const metal::MetalBuffer &logits, uint32_t lanes, uint32_t index) const {
  const uint64_t offset = uint64_t{index} * lanes * geometry_.vocabularySize * sizeof(float);
  if (offset >= logits.sizeBytes()) throw std::invalid_argument("invalid Hy4 DFly draft logits");
  return backend_.view(logits, offset, logits.sizeBytes() - offset);
}

float Hy4Target::dflyConfidence(uint32_t lane, uint32_t draft) const {
  if (!weights_.dfly || lane >= dflyLanes_ || draft + 1 >= HY4_DFLY_BLOCK ||
      weights_.dfly->draftSlot(draft) >= weights_.dfly->blockSlots)
    throw std::invalid_argument("invalid Hy4 DFly confidence");
  const auto &dfly = *weights_.dfly;
  const uint32_t width = weights_.layout.hiddenSize;
  const auto bf16 = [](uint16_t value) { return std::bit_cast<float>(uint32_t{value} << 16); };
  const auto *row =
      static_cast<const uint16_t *>(dflyHidden_.contents()) + (uint64_t{dfly.draftSlot(draft)} * dflyLanes_ + lane) * width;
  const auto *weight = static_cast<const float *>(dfly.confidence.contents());
  float logit = *static_cast<const float *>(dfly.confidenceBias.contents());
  for (uint32_t at = 0; at < width; ++at) logit += bf16(row[at]) * weight[at];
  if (dfly.confidenceWithCorrection) {
    // Beside the row, the draft's correction rank as its logits scale it.
    const uint32_t rank = dfly.correctionRank;
    const auto *low = static_cast<const uint16_t *>(dflyLow_.contents()) + (uint64_t{draft} * kLanes + lane) * rank;
    const float scale = static_cast<const float *>(dfly.correctionScale.contents())[draft];
    for (uint32_t at = 0; at < rank; ++at) logit += scale * bf16(low[at]) * weight[width + at];
  }
  return logit;
}

void Hy4Target::addDflyKeep(metal::CommandGraph &graph, const QwenTargetCommitBuffers &commit, uint32_t lanes,
                            std::span<const uint32_t> stateLanes) const {
  if (!weights_.dfly || !lanes || lanes > kLanes || stateLanes.size() < lanes)
    throw std::invalid_argument("invalid Hy4 DFly keep");
  Hy4DflyParams p{};
  p.lanes = lanes;
  p.top_k = weights_.layout.hy4.indexerTopK;
  p.step_rows = kDecodeStepRows;
  for (uint32_t i = 0; i < lanes; ++i) {
    if (stateLanes[i] >= kLanes) throw std::invalid_argument("invalid Hy4 DFly state lane");
    p.state_lanes[i] = stateLanes[i];
  }
  ops::Hy4DflyOps::addKeep(graph, dflyKept_, dflyKeptCounts_, commit.laneRows, commit.retainedRows, dflyLaneKeys_,
                           dflyLaneCounts_, p);
}

void Hy4Target::addHeadInput(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer hidden,
                             uint32_t rows) const {
  const auto &layout = weights_.layout;
  const uint32_t width = layout.hiddenSize * HY4_HC_STREAMS;
  for (uint32_t first = 0; first < rows; first += kTile) {
    const uint32_t count = std::min(kTile, rows - first);
    addMixNorm(graph, rowsOf<float>(streams, first, count, width), weights_.headMix, scratch_->mix,
               weights_.finalNorm, rowsOf<uint16_t>(hidden, first, count, layout.hiddenSize), layout, count, true);
  }
}

void Hy4Target::stageEngram(uint32_t batch, std::span<const uint32_t> ids, SparseRowUse use) {
  if (!weights_.streamedTable) throw std::runtime_error("Hy4-flash requires its streamed Engram table");
  EngramBatch &stage = engramBatches_.at(batch);
  weights_.streamedTable->stage(ids, {static_cast<uint8_t *>(stage.rows.contents()), stage.rows.sizeBytes()},
                                {static_cast<uint32_t *>(stage.slots.contents()), stage.slots.sizeBytes() / 4},
                                use);
  stage.count = static_cast<uint32_t>(ids.size());
}

void Hy4Target::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                                  std::span<const uint32_t>) {
  if (lane >= kLanes || request.tokens.size() < position || !request.pendingToken)
    throw std::invalid_argument("Hy4-flash verify lane is missing its token history or anchor");
  const auto hash = weights_.engramHash();
  auto &ids = verifyEngramIds_[lane];
  ids.resize(hash.layers * hash.rowsPerLayer());
  hy4EngramRows(hash, request, position, ids.data(), request.pendingToken);
  const uint32_t history = hash.ngram - 1;
  auto *prior = static_cast<uint32_t *>(verifyPrior_.contents()) + lane * history;
  for (uint32_t back = 1; back <= history; ++back)
    prior[back - 1] = position < back                                          ? hash.padToken
                      : request.embedded && request.embedded(position - back) ? hash.padToken
                                                                               : request.tokens[position - back];
}

void Hy4Target::addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const {
  const auto &step = input.step;
  if (step.rows == step.lanes) return;
  const auto &d = weights_.layout.hy4;
  const auto hash = weights_.engramHash();
  const EngramHashParams params{.rows = step.rows, .lane_rows = step.lanes, .layers = hash.layers,
                               .ngram = d.engramNgram, .heads = d.engramHeads, .pad = d.engramPadToken,
                               .first_rows = {}, .vocabulary = weights_.layout.vocabularySize};
  std::vector<uint32_t> ahead;
  for (uint32_t lane = 0; lane < step.lanes; ++lane)
    ahead.insert(ahead.end(), verifyEngramIds_[lane].begin(), verifyEngramIds_[lane].end());
  auto store = weights_.streamedTable;
  store->prefetch(ahead);
  ops::Engram::addHash(graph, input.tokens, verifyPrior_, weights_.engramTokenMap, weights_.engramMultipliers,
                       weights_.engramPrimes, weights_.engramOffsets, verifyEngram_, params, input.laneRows);
  const uint64_t count = uint64_t{step.rows} * hash.layers * hash.rowsPerLayer();
  graph.host([store, ids = verifyEngram_, count] {
    store->prefetch({static_cast<const uint32_t *>(ids.contents()), count});
  }, {}, metal::HostStepGpu::Awake);
}

void Hy4Target::addVerifyEngramStage(metal::CommandGraph &graph, uint32_t batch) const {
  const auto &stage = engramBatches_[batch];
  graph.host([store = weights_.streamedTable, ids = verifyEngram_, rows = stage.rows, slots = stage.slots,
              count = stage.count] {
    store->stage({static_cast<const uint32_t *>(ids.contents()), count},
                 {static_cast<uint8_t *>(rows.contents()), rows.sizeBytes()},
                 {static_cast<uint32_t *>(slots.contents()), slots.sizeBytes() / sizeof(uint32_t)},
                 SparseRowUse::Decode);
  }, {}, metal::HostStepGpu::Awake);
}

void Hy4Target::stageEngramChunk(uint32_t batch, const QwenTargetPrefillChunk &chunk) {
  const auto hash = weights_.engramHash();
  engramBatches_.at(batch).masked.clear();
  const uint32_t heads = hash.rowsPerLayer(), per = heads * hash.layers;
  std::vector<uint32_t> ids(uint64_t{chunk.rows} * per), rowIds(per);
  const auto save = [&](uint32_t index, std::span<const uint32_t> source) {
    if (source.size() != per) throw std::logic_error("Hy4-flash verify lane was not prepared");
    for (uint32_t layer = 0; layer < hash.layers; ++layer)
      std::copy_n(source.data() + layer * heads, heads, ids.data() + (uint64_t{layer} * chunk.rows + index) * heads);
  };
  for (uint32_t lane = 0; lane < chunk.sequences.size(); ++lane) {
    if (chunk.decode) {
      save(lane, verifyEngramIds_[lane]);
      continue;
    }
    const auto &seq = chunk.sequences[lane];
    const uint64_t first = seq.chunk.committed_tokens;
    if (first + seq.rows > seq.request.tokens.size() || uint64_t{seq.rowBegin} + seq.rows > chunk.rows)
      throw std::invalid_argument("invalid Hy4-flash Engram prefill range");
    for (uint32_t row = 0; row < seq.rows; ++row) {
      hy4EngramRows(hash, seq.request, first + row, rowIds.data());
      save(seq.rowBegin + row, rowIds);
      if (!seq.request.embedded || !seq.request.embedded(first + row)) continue;
      // Image rows, in runs, whose Engram contribution is masked.
      const uint32_t at = seq.rowBegin + row;
      auto &masked = engramBatches_.at(batch).masked;
      if (!masked.empty() && masked.back().second == at) ++masked.back().second;
      else masked.emplace_back(at, at + 1);
    }
  }
  stageEngram(batch, ids, chunk.decode ? SparseRowUse::Decode : SparseRowUse::Prefill);
}

void Hy4Target::readAhead(std::span<const QwenTargetPrefillChunk> chunks) const {
  std::array<const QwenTargetPrefillSequence *, kLanes> last{};
  for (const auto &chunk : chunks)
    for (const auto &sequence : chunk.sequences) last.at(sequence.lane) = &sequence;
  const auto hash = weights_.engramHash();
  const uint32_t per = hash.rowsPerLayer() * hash.layers;
  std::vector<uint32_t> ids;
  uint64_t left = kPrefillRows;
  for (const auto *seq : last) {
    if (!seq || !left) continue;
    const uint64_t start = seq->chunk.committed_tokens + seq->rows;
    const uint64_t end = std::min<uint64_t>(seq->request.tokens.size(), start + left);
    for (uint64_t pos = start; pos < end; ++pos) {
      const size_t offset = ids.size();
      ids.resize(offset + per);
      hy4EngramRows(hash, seq->request, pos, ids.data() + offset);
    }
    if (end > start) left -= end - start;
  }
  if (!ids.empty()) weights_.streamedTable->prefetch(ids);
}

void Hy4Target::addEngram(metal::CommandGraph &graph, uint32_t layer, uint32_t rows, metal::MetalBuffer streams,
                          const ops::LinearScratch &linear, uint32_t batch, metal::MetalBuffer gathered) {
  const auto &layout = weights_.layout;
  const auto &d = layout.hy4;
  const auto &w = *weights_.layers.at(layer).engram;
  const uint32_t index = std::popcount(d.engramLayers & ((uint64_t{1} << layer) - 1));
  const uint32_t heads = d.engramColumns(), width = d.engramHeadDimension;
  const auto &staged = engramBatches_.at(batch);
  const ops::EmbeddingWeights table{staged.count, width, ops::StoredRows(staged.rows, weights_.engramFormat)};
  for (uint32_t first = 0; first < rows; first += kTile) {
    const uint32_t count = std::min(kTile, rows - first);
    // A tile inside one run of image rows has no update: its lookup and projection would feed no gate.
    if (std::ranges::any_of(staged.masked, [&](const auto &run) { return run.first <= first && run.second >= first + count; }))
      continue;
    const auto slots = rowsOf<uint32_t>(staged.slots, index * rows + first, count, heads);
    const auto lookup = gathered ? rowsOf<uint16_t>(gathered, first, count, heads * width) : scratch_->engramGather;
    ops::Engram::addLookup(graph, slots, table, lookup, w.lookupNorm, scratch_->engramNormalized, count, heads);
    operators_.linear().addProjection(graph, scratch_->engramNormalized, w.kv, scratch_->engramKv, count, linear);
    // An image row has no n-gram: llama.cpp's valid = 0 masks its whole
    // contribution (any_t = 0), so the gate updates the text rows alone.
    uint32_t text = first;
    const auto gate = [&](uint32_t end) {
      if (end <= text) return;
      ops::Engram::addHy4Gate(graph, rowsOf<float>(streams, text, end - text, HY4_HC_STREAMS * layout.hiddenSize),
                              rowsOf<uint16_t>(scratch_->engramKv, text - first, end - text,
                                               (HY4_HC_STREAMS + 1) * layout.hiddenSize),
                              w.kvBias, w.gate, w.preGamma, w.hcScale, layout.hiddenSize, end - text);
    };
    for (const auto &[begin, end] : staged.masked) {
      if (end <= first || begin >= first + count) continue;
      gate(std::max(begin, first));
      text = std::min(end, first + count);
    }
    gate(first + count);
  }
}

std::vector<metal::MetalBuffer> Hy4Target::addPrefill(metal::CommandGraph &graph,
                                                    std::span<const QwenTargetPrefillChunk> chunks,
                                                    const kv::PageStorage &kv, SpilledKvReads &,
                                                    QwenPrefillLayers range, ops::AneFfn *) {
  const auto &layout = weights_.layout;
  if (chunks.empty() || chunks.size() > prefillChunks_ || kv.layers().size() != layout.hy4KvLayers() ||
      range.first >= range.end || range.end > weights_.layers.size())
    throw std::invalid_argument("invalid Hy4 forward range");
  std::vector<metal::MetalBuffer> result;
  for (uint32_t i = 0; i < chunks.size(); ++i) {
    const auto &chunk = chunks[i];
    const bool decode = chunk.decode != nullptr;
    const uint32_t batch = decode && prefillChunks_ > 1 ? prefillChunks_ : i;
    const auto streams = streams_[batch];
    if (chunk.sequences.empty() || chunk.sequences.size() > kLanes || !chunk.rows || chunk.rows > kPrefillRows)
      throw std::invalid_argument("invalid Hy4 forward chunk");
    const bool packed = decode && chunk.rows != chunk.sequences.size();
    if (decode && (chunk.rows > kDecodeStepRows || (packed && !chunk.buffers.laneRows)))
      throw std::invalid_argument("invalid Hy4 verify chunk");
    const auto laneRows = packed ? chunk.buffers.laneRows : metal::MetalBuffer{};
    dflyCapture_ = decode && dfly();
    prefillRows_ = !decode;
    if (!range.first) {
      if (packed) {
        engramBatches_[batch].count = chunk.rows * std::popcount(layout.hy4.engramLayers) * layout.hy4.engramColumns();
        engramBatches_[batch].masked.clear();
      }
      else
        stageEngramChunk(batch, chunk);
      ops::ManifoldHyperConnection::addInit(graph, chunk.buffers.hidden[0], streams,
                                           {layout.hiddenSize, 1, 0, 0}, chunk.rows);
    }
    for (uint32_t index = range.first; index < range.end; ++index) {
      if (weights_.layers[index].engram) {
        // SSD lookups of the proposals start as soon as their hash is ready.
        // The embedding and first trunk layer run while those reads are in flight.
        if (packed && index == static_cast<uint32_t>(std::countr_zero(layout.hy4.engramLayers)))
          addVerifyEngramStage(graph, batch);
        addEngram(graph, index, chunk.rows, streams, chunk.buffers.linearScratch, batch);
      }

      std::array<LayerStep, kLanes> steps;
      uint32_t lane = 0;
      for (const auto &sequence : chunk.sequences) {
        LayerStep &step = steps[lane];
        step.position = static_cast<uint32_t>(sequence.chunk.committed_tokens);
        step.rows = decode ? chainRows(chunk.decode->step) : sequence.rows;
        step.rowBegin = decode ? lane : sequence.rowBegin;
        step.captures = sequence.stateCaptures;
        if (windowed(layout, index)) {
          step.ring = ring(sequence.auxiliaryIn, index);
          if (!decode) step.ringOut = ring(sequence.auxiliaryOut, index);
        } else {
          const uint32_t region = layout.hy4SparseLayer(index);
          step.pageTable = sequence.pageTables[kv.layout().blockPage(region)];
          step.kvRegion = kv.layers()[region];
          step.format = kv.layout().format;
          step.indexTable = sequence.indexTable;
          step.indexOffset = kv.indexOffset(region);
          step.pendingIn = pending(sequence.auxiliaryIn, index);
          if (!decode) step.pendingOut = pending(sequence.auxiliaryOut, index);
        }
        if (decode) decodePositions_[lane] = step.position;
        ++lane;
      }
      metal::MetalBuffer latents;
      if (decode && windowed(layout, index))
        latents = rowsOf<uint16_t>(decodeLatents_, (index - layout.hy4SparseLayer(index)) * kDecodeStepRows,
                                    chunk.rows, HY4_KEY_WIDTH);
      if (packed)
        addAttentionTile(graph, index, std::span(steps).first(lane), chunk.rows, streams, streams,
                         latents ? latents : scratch_->latents, chunk.buffers.linearScratch, laneRows);
      else
        addAttentionHalf(graph, index, std::span(steps).first(lane), chunk.rows, streams, streams, latents,
                          chunk.buffers.linearScratch);
      if (index < layout.leadingDenseLayers)
        addDenseFfnHalf(graph, index, chunk.rows, streams, streams, chunk.buffers.linearScratch);
      else
        addMoeFfnHalf(graph, index, chunk.rows, streams, streams, chunk.buffers.linearScratch, chunk.buffers.moe);
    }
    if (range.end == layout.layers) {
      const auto hidden = decode ? chunk.decode->finalHidden : chunk.buffers.hidden[0];
      addHeadInput(graph, streams, hidden, chunk.rows);
      if (!decode && weights_.mtp) addMtpPrefill(graph, i, chunk, kv, hidden);
      else if (!decode && weights_.layout.hy4.dflyEnabled) addHiddenPrefill(graph, chunk, hidden);
      if (decode) addHeadBatch(graph, hidden, hidden, chunk.decode->logits, chunk.rows, chunk.buffers.linearScratch);
      result.push_back(hidden);
    }
    dflyCapture_ = false;
    prefillRows_ = false;
  }
  if (!range.first && !chunks.front().decode) readAhead(chunks);
  return result;
}

void Hy4Target::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                             metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const {
  constexpr uint32_t tile = ops::kMaximumDecodeTileRows;
  for (uint32_t first = 0; first < rows; first += tile) {
    const uint32_t count = std::min(tile, rows - first);
    const uint64_t input = uint64_t{first} * geometry_.hiddenSize * sizeof(uint16_t);
    const uint64_t output = uint64_t{first} * geometry_.vocabularySize * sizeof(float);
    operators_.linear().addProjection(graph, backend_.view(hidden, input, hidden.sizeBytes() - input),
                                       vocabularyProjection(), backend_.view(logits, output, logits.sizeBytes() - output),
                                       count, scratch);
  }
}

void Hy4Target::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                               const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  const auto &layout = weights_.layout;
  const auto packed = step.rows != step.lanes ? buffers.laneRows : metal::MetalBuffer{};
  const uint32_t cap = chainRows(step);
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    std::array<LayerStep, kLanes> sequences;
    if (!windowed(layout, layer)) {
      if (!weights_.layers[layer].indexer) continue;
      std::array<metal::MetalBuffer, kLanes> in, out;
      for (uint32_t lane = 0; lane < step.lanes; ++lane) {
        sequences[lane] = {.position = decodePositions_[lane], .rows = cap, .rowBegin = lane};
        in[lane] = pending(buffers.auxiliaryIn[lane], layer);
        out[lane] = pending(buffers.auxiliaryOut[lane], layer);
      }
      const auto binding = indexBindings(std::span(sequences).first(step.lanes), {}, 0, 0, packed, step.rows);
      const uint32_t first = layout.hy4SparseLayer(layer) * kDecodeStepRows;
      ops::Hy4Indexer::addPending(graph, binding, rowsOf<float>(decodeIndexValues_, first, step.rows, HY4_INDEX_WIDTH),
                                 rowsOf<float>(decodeIndexGates_, first, step.rows, HY4_INDEX_WIDTH),
                                 std::span(in).first(step.lanes), std::span(out).first(step.lanes), buffers.retainedRows);
      continue;
    }
    for (uint32_t lane = 0; lane < step.lanes; ++lane) {
      sequences[lane] = {.position = decodePositions_[lane], .rows = cap, .rowBegin = lane,
                         .ring = ring(buffers.auxiliaryIn[lane], layer), .ringOut = ring(buffers.auxiliaryOut[lane], layer)};
    }
    const auto cache = cacheBindings(std::span(sequences).first(step.lanes), layout.slidingWindow,
                                     HY4_KEY_POSITION_MASK, packed, step.rows);
    const auto latents = rowsOf<uint16_t>(decodeLatents_, (layer - layout.hy4SparseLayer(layer)) * kDecodeStepRows,
                                          step.rows, HY4_KEY_WIDTH);
    ops::Hy4Cache::addRingUpdate(graph, cache, latents, buffers.retainedRows);
  }
}

QwenTargetGeometry qwenTargetGeometry(const Hy4Weights &weights, std::span<const uint32_t> captureLayers) {
  QwenTargetGeometry geometry(weights.layout, captureLayers);
  geometry.kvLayout = weights.layout.kvLayout();
  geometry.stateLayout = weights.layout.gdnStateLayout();
  std::vector<const ops::BlockMoeWeights *> blocks;
  const auto includeLayer = [&](const Hy4LayerWeights &layer) {
    for (const ops::Projection *projection :
         {&layer.queryA, &layer.queryB, &layer.kvA, &layer.attentionGate, &layer.attentionOutput})
      geometry.include(*projection);
    if (layer.engram) geometry.include(layer.engram->kv);
    if (const auto *dense = std::get_if<QwenDenseFfnWeights>(&layer.ffn)) {
      includeDenseFfn(geometry, {&dense->gate, &dense->up, &dense->down});
    } else if (const auto *moe = std::get_if<Hy4MoeWeights>(&layer.ffn)) {
      geometry.include(moe->routedDown);
      geometry.include(moe->routedUp);
      includeDenseFfn(geometry, {&moe->shared.gate, &moe->shared.up, &moe->shared.down});
      blocks.push_back(&moe->block);
    }
  };
  for (const auto &layer : weights.layers) includeLayer(layer);
  if (weights.mtp) {
    includeLayer(weights.mtp->layer);
    geometry.include(weights.mtp->inputProjection);
  }
  geometry.finish(blocks, weights.logitsProjection);
  return geometry;
}

QwenTargetScratchBytes qwenTargetScratchBytes(const Hy4Layout &layout, const QwenTargetGeometry &geometry,
                                             uint32_t chunks, uint64_t tableRowBytes) {
  return Hy4Target::scratchBytes(layout, chunks, tableRowBytes, geometry.contextTokens());
}

QwenTargetScratchBytes Hy4Target::scratchBytes(const Hy4Layout &layout, uint32_t chunks, uint64_t tableRowBytes,
                                               uint32_t contextTokens) {
  // The plan holds the most sums over parts any device takes.
  return Scratch::bytes(layout, std::max(chunks, 1u), tableRowBytes ? tableRowBytes : layout.hy4.engramHeadDimension,
                        contextTokens, ops::LatentAttention::plannedPartBytes(layout.attentionQueryHeads));
}

std::unique_ptr<QwenTarget> makeQwenTarget(const Hy4Weights &weights, const QwenTargetGeometry &geometry,
                                          metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                          uint32_t chunks) {
  return std::make_unique<Hy4Target>(weights, geometry, backend, operators, chunks);
}

} // namespace splash::model
