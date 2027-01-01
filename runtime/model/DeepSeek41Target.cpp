#include "model/DeepSeek41Target.hpp"

#include "metal/abi/LatentAttention.h"
#include "metal/abi/LatentIndex.h"
#include "model/EngramHash.hpp"
#include "model/RuntimeArenas.hpp"
#include "ops/FixedShapes.hpp"
#include "ops/MatrixNorms.hpp"
#include "ops/Embedding.hpp"
#include "ops/Engram.hpp"
#include "ops/LatentAttention.hpp"
#include "ops/LatentIndex.hpp"
#include "ops/LatentIndexLists.hpp"
#include "ops/LatentRotation.hpp"
#include "ops/MoE.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"
#include "ops/StepEnd.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

namespace splash::model {
namespace {

// A lane's page table: its block's one page, as DeepSeek-V4.1's KV keeps its
// windows in its state cells, not in window pages (kv::Layout::blockPages).
const metal::MetalBuffer &onlyPageTable(const QwenTargetPrefillSequence &sequence) {
  if (sequence.pageTables.size() != 1)
    throw std::invalid_argument("a DeepSeek-V4.1 block holds one page, its sequence's page tables another count");
  return sequence.pageTables.front();
}

// The most rows of a lane of a decode step, a verify block, and the most lanes.
constexpr uint32_t kVerifyRows = ExecutionLimits::targetVerifyRows;
constexpr uint32_t kLanes = ExecutionLimits::maximumBatchWidth;
// The rows of a tile of a prefill chunk's layers' work: whole tiles of the
// prefill projections (ops::prefillStorageRows), so that a tile's projections
// read and write inside the chunk's buffers.
constexpr uint32_t kLayerTile = 256;
static_assert(kPrefillRows % kLayerTile == 0, "a prefill chunk is whole tiles");
// The rows of a prefill's indexer layer between host steps. Metal fails a
// wait still unmet 5 s after its queue reached it (MetalBackend.hpp), and an
// indexer's scores of every group grow with the context: at 60K tokens a
// layer's attention of a command's 8192 rows took 2.5 s on an M4 Pro, and
// past 5 s while it was hot. Two tiles take a sixteenth of that, and a
// command's 16 steps a layer keep its buffers within the queue's.
constexpr uint32_t kIndexerStepRows = 2 * kLayerTile;
static_assert(kPrefillRows % kIndexerStepRows == 0, "a prefill chunk is whole indexer steps");
constexpr uint32_t kLatent = LATENT_ATTENTION_DIM;
template <class T> T *contents(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

// LatentRotation::add of fp32 vectors and LatentAttention::addKeys. A decode
// step's (`ahead`) run with their loads in flight before their arithmetic, the
// same bits; `selected` then holds the rows' groups also where selectedStride
// is 0.
void addRotation(metal::CommandGraph &graph, bool ahead, const metal::MetalBuffer &input,
                 const metal::MetalBuffer &norm, const metal::MetalBuffer &frequencies,
                 const metal::MetalBuffer &positions, const metal::MetalBuffer &output,
                 const ops::LatentRotationShape &shape, uint32_t rows, const metal::MetalBuffer &normalized = {}) {
  if (ahead &&
      ops::LatentRotation::addAhead(graph, input, true, norm, frequencies, positions, output, shape, rows, normalized))
    return;
  ops::LatentRotation::add(graph, input, true, norm, frequencies, positions, output, shape, rows, normalized);
}
void addKeys(metal::CommandGraph &graph, bool ahead, const metal::MetalBuffer &positions,
             const metal::MetalBuffer &selected, const metal::MetalBuffer &indices, const metal::MetalBuffer &counts,
             const ops::LatentAttention::SplitKeys &keys, uint32_t selectedStride, uint32_t keyStride, uint32_t rows) {
  if (ahead) {
    const ops::LatentNorms::KeyLists lists{positions, selected,       indices,   counts,
                                           keys,      selectedStride, keyStride, rows};
    ops::LatentNorms::add(graph, nullptr, &lists);
  } else {
    ops::LatentAttention::addKeys(graph, positions, selected, indices, counts, keys, selectedStride, keyStride, rows);
  }
}

// A float projection (F32, BF16 or a quantized type's rows as the GGUF
// stores it) into fp32 rows, on the float tile a router runs on.
void addFloatProjection(metal::CommandGraph &graph, const metal::MetalBuffer &input, const ops::Projection &projection,
                        const metal::MetalBuffer &output, uint32_t rows) {
  ops::addGgufFloat(graph, input, projection.blocks().segments.front(), output, rows, projection.outputSize, 0,
                    ops::FloatOutput::Float32, {ops::FloatTile::Simdgroup});
}

// Whether `rows` rows of a decode step run by the kernels that have their
// shapes in their code and wait for no parameters: a single live row's. Every
// other step keeps its kernels.
bool fixesShapes(bool decode, uint32_t rows) noexcept { return decode && rows == 1; }

} // namespace

// A step's rows of one sequence (a prefill's) or lane (a verify's): from row
// rowBegin of the step, positions committed on, its pages and its state
// before the step and, a prefill's, after its rows and at its captures.
struct DeepSeek41Target::Rows {
  uint32_t rowBegin = 0;
  uint32_t rows = 0;
  uint32_t committed = 0;
  uint32_t lane = 0;
  metal::MetalBuffer pageTable;
  metal::MetalBuffer stateIn;
  metal::MetalBuffer stateOut;
  std::span<const QwenTargetStateCapture> captures;
  // The positions of its groups from its first on (ratio * group), of a
  // paired source's and a single one's.
  std::array<metal::MetalBuffer, 2> groupPositions;
  // A decode step's row count of each lane (a uint32 per lane), past which
  // its rows attend nothing; none for a prefill's.
  metal::MetalBuffer verifyRows;
};

// A step's scratch: what lives across a chunk's layers, its own; a layer's
// work, which a prefill's chunks share; and a decode step's latents of every
// layer, its paired sources' projections of each lane and its lanes' prior
// tokens, which live until its commit, and its rows in its own layout: their
// tokens, each lane's row count and that layout (SplashLaneRows a lane).
struct DeepSeek41Target::Scratch {
  uint32_t rows = 0;
  metal::MetalBuffer streams, attentionMixes, ffnMixes, selected, kept, positions, groupPositions, ffnOut;
  metal::MetalBuffer engramIds, engramSlots, engramStaging;
  metal::MetalBuffer mixChunks, branch, latentsRaw, latents, compressKv, compressGate, pooled, groupNormalized,
      compressed, indexKeysFloat, indexKeys;
  metal::MetalBuffer qa, qr, q, qRotated, indexQueries, indexRotated, indexWeights, indexScores, blockScores;
  metal::MetalBuffer keyIndices, keyCounts, scores, parts, out, rotatedBack, groupInput, groupOutput, joined;
  metal::MetalBuffer engramRows, engramKv;
  metal::MetalBuffer layerLatents, sourceKv, sourceGate, prior, tokens, laneCounts, laneLayout;
  // The arrival counters of the commands in turn (ops::MatrixNorms)
  // and the commands so far.
  metal::MetalBuffer arrivals;
  uint32_t commands = 0;
  // A decode step's inputs before their norms and the arrival counts of the
  // passes that make them.
  metal::MetalBuffer inputs, inputCounts;
  // The numbers that the kernels of a single row do not have in their code, and
  // their memory.
  metal::MetalBuffer records;
  std::shared_ptr<ops::FixedShapes> fixed;
};

namespace {

// The buffers of a scratch of `rows` rows in tiles of `tile` (a decode
// step's one tile), through `allocate(bytes, label)`: with `own`, what lives
// across a chunk's layers; with `work`, a layer's work; with `verify`, what
// lives until a decode step's commit.
template <class Scratch, class Allocate>
void layoutScratch(const DeepSeek41Layout &layout, const ops::ManifoldHyperShape &mhc, uint64_t tableRowBytes,
                   Scratch &s, uint32_t lanes, uint32_t rows, uint32_t tile, bool own, bool work, bool verify,
                   Allocate allocate) {
  const DeepSeek41Dimensions &d = layout.deepseek;
  const uint64_t hidden = layout.hiddenSize, width = layout.attentionWidth, heads = layout.attentionQueryHeads;
  const uint64_t keyStride = layout.slidingWindow + d.indexerTopGroups;
  const uint64_t engramIds =
      uint64_t{static_cast<uint32_t>(std::popcount(d.engramLayers))} * rows * (d.engramNgram - 1) * d.engramHeads;
  s.rows = rows;
  if (own) {
    // A decode step's two sets of streams (otherStreams) take twice the rows of a lane, however few lanes are served.
    const uint64_t streamRows = verify ? std::max<uint32_t>(rows, 2 * kVerifyRows) : rows;
    s.streams = allocate(streamRows * MHC_STREAMS * hidden * 4, "deepseek41/streams");
    s.attentionMixes = allocate(uint64_t{rows} * MHC_MIXES * 4, "deepseek41/mixes");
    s.ffnMixes = allocate(uint64_t{rows} * MHC_MIXES * 4, "deepseek41/mixes");
    s.selected = allocate(uint64_t{rows} * d.indexerTopGroups * 4, "deepseek41/selected");
    s.kept = allocate(uint64_t{rows} * d.candidateTopBlocks * 4, "deepseek41/kept");
    s.positions = allocate(uint64_t{rows} * 4, "deepseek41/positions");
    s.groupPositions = allocate(uint64_t{lanes} * 2 * (rows + 1) * 4, "deepseek41/group-positions");
    s.ffnOut = allocate(rows * hidden * 2, "deepseek41/ffn-out");
    s.engramIds = allocate(engramIds * 4, "deepseek41/engram-ids");
    s.engramSlots = allocate(engramIds * 4, "deepseek41/engram-slots");
    s.engramStaging = allocate(engramIds * std::max<uint64_t>(tableRowBytes, 1), "deepseek41/engram-staging");
  }
  if (work) {
    s.mixChunks = allocate(ops::ManifoldHyperConnection::mixScratchBytes(mhc, rows), "deepseek41/mix");
    s.branch = allocate(rows * hidden * 2, "deepseek41/branch");
    s.latentsRaw = allocate(uint64_t{rows} * kLatent * 2, "deepseek41/kv");
    s.latents = allocate(uint64_t{rows} * kLatent * 2, "deepseek41/latents");
    s.compressKv = allocate(uint64_t{rows + 1} * kLatent * 4, "deepseek41/compress-kv");
    s.compressGate = allocate(uint64_t{rows + 1} * kLatent * 4, "deepseek41/compress-gate");
    s.pooled = allocate(uint64_t{rows + 1} * kLatent * 4, "deepseek41/pooled");
    s.groupNormalized = allocate(uint64_t{rows + 1} * kLatent * 2, "deepseek41/group-normalized");
    s.compressed = allocate(uint64_t{rows + 1} * kLatent * 2, "deepseek41/compressed");
    s.indexKeysFloat = allocate(uint64_t{rows + 1} * LATENT_INDEX_DIM * 4, "deepseek41/index-keys");
    s.indexKeys = allocate(uint64_t{rows + 1} * LATENT_INDEX_DIM * 2, "deepseek41/index-keys");
    s.qa = allocate(uint64_t{tile} * d.queryRank * 2, "deepseek41/qa");
    s.qr = allocate(uint64_t{tile} * d.queryRank * 2, "deepseek41/qr");
    s.q = allocate(tile * width * 2, "deepseek41/q");
    s.qRotated = allocate(tile * width * 2, "deepseek41/q-rotated");
    const uint64_t indexWidth = uint64_t{d.indexerHeads} * d.indexerHeadDimension;
    s.indexQueries = allocate(tile * indexWidth * 4, "deepseek41/index-q");
    s.indexRotated = allocate(tile * indexWidth * 2, "deepseek41/index-q-rotated");
    s.indexWeights = allocate(uint64_t{tile} * d.indexerHeads * 4, "deepseek41/index-weights");
    // An indexer's scores and their blocks of a piece of a tile's rows at
    // once (ops::LatentIndex::pieceRows).
    s.indexScores = allocate(ops::LatentIndex::kScoreBytes, "deepseek41/index-scores");
    s.blockScores = allocate(ops::LatentIndex::blockBytes(d.candidateBlockGroups, tile), "deepseek41/block-scores");
    s.keyIndices = allocate(tile * keyStride * 4, "deepseek41/keys");
    s.keyCounts = allocate(uint64_t{tile} * 4, "deepseek41/key-counts");
    s.scores = allocate(tile * heads * keyStride * 4, "deepseek41/scores");
    // A values pass over few rows splits their keys into at most
    // LATENT_ATTENTION_MAX_SPLITS parts of all of them (LatentAttention::splits).
    s.parts = allocate(uint64_t{LATENT_ATTENTION_MAX_SPLITS} * heads * kLatent * 4, "deepseek41/parts");
    s.out = allocate(tile * heads * kLatent * 4, "deepseek41/attention-out");
    s.rotatedBack = allocate(tile * width * 2, "deepseek41/rotated-back");
    s.groupInput = allocate(uint64_t{tile} * d.groupWidth(layout.attentionWidth) * 2, "deepseek41/group-input");
    s.groupOutput = allocate(uint64_t{tile} * d.outputRank * 2, "deepseek41/group-output");
    s.joined = allocate(uint64_t{tile} * d.outputGroups * d.outputRank * 2, "deepseek41/joined");
    s.engramRows = allocate(uint64_t{tile} * d.engramWidth() * 2, "deepseek41/engram-rows");
    s.engramKv = allocate(tile * (MHC_STREAMS + 1) * hidden * 2, "deepseek41/engram-kv");
  }
  if (verify) {
    const uint64_t paired = static_cast<uint64_t>(std::popcount(d.compressorLayers & d.pairedLayers));
    s.layerLatents = allocate(uint64_t{layout.layers} * rows * kLatent * 2, "deepseek41/layer-latents");
    s.sourceKv = allocate(paired * lanes * (kVerifyRows + 1) * kLatent * 4, "deepseek41/source-kv");
    s.sourceGate = allocate(paired * lanes * (kVerifyRows + 1) * kLatent * 4, "deepseek41/source-gate");
    s.prior = allocate(uint64_t{lanes} * (d.engramNgram - 1) * 4, "deepseek41/prior");
    s.tokens = allocate(uint64_t{rows} * 4, "deepseek41/tokens");
    s.laneCounts = allocate(uint64_t{lanes} * 4, "deepseek41/lane-counts");
    s.laneLayout = allocate(uint64_t{lanes} * sizeof(SplashLaneRows), "deepseek41/lane-layout");
    s.arrivals = allocate(ops::MatrixNorms::kArrivalCommands * ops::MatrixNorms::kArrivalBytes,
                          "deepseek41/arrivals");
    s.inputs = allocate(ops::ManifoldHyperConnection::inputScratchBytes(rows), "deepseek41/inputs");
    s.inputCounts = allocate(ops::ManifoldHyperConnection::kInputCountBytes, "deepseek41/input-counts");
    s.records = allocate(ops::FixedShapes::kBytes, "deepseek41/records");
  }
}

// The fixed buffers beside the scratch: the RoPE frequencies, the first
// mix's weights and the MoE's zeros of a chunk's rows.
uint64_t fixedBytes(const DeepSeek41Layout &layout) {
  return 2 * uint64_t{layout.rotaryPairs} * 4 + uint64_t{kPrefillRows} * MHC_MIXES * 4 +
         uint64_t{kPrefillRows} * layout.hiddenSize * 2;
}

} // namespace

QwenTargetScratchBytes DeepSeek41Target::scratchBytes(const DeepSeek41Layout &layout,
                                                      const ops::ManifoldHyperShape &mhc, uint32_t lanes,
                                                      uint32_t prefillChunks, uint64_t tableRowBytes) {
  QwenTargetScratchBytes bytes{.prefill = fixedBytes(layout)};
  const auto counter = [](uint64_t &total) {
    return [&total](uint64_t size, const char *) {
      total += std::max<uint64_t>(size, 16);
      return metal::MetalBuffer{};
    };
  };
  for (uint32_t chunk = 0; chunk < std::max<uint32_t>(prefillChunks, 1); ++chunk) {
    Scratch s;
    layoutScratch(layout, mhc, tableRowBytes, s, lanes, kPrefillRows, kLayerTile, true, chunk == 0, false,
                  counter(bytes.prefill));
  }
  Scratch s;
  layoutScratch(layout, mhc, tableRowBytes, s, lanes, deepSeek41StepRows(lanes), deepSeek41StepRows(lanes), true, true,
                true, counter(bytes.decode));
  return bytes;
}

DeepSeek41Target::DeepSeek41Target(const DeepSeek41Weights &weights, const QwenTargetGeometry &geometry,
                                   metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                   uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights), d_(weights.layout.deepseek),
      prefillChunks_(std::max<uint32_t>(prefillChunks, 1)) {
  const DeepSeek41Layout &layout = weights.layout;
  if (weights.layers.size() != layout.layers) throw std::invalid_argument("DeepSeek-V4.1 layers mismatch");
  // Its Engram tables only stream (their store's rows staged by each step),
  // which the memory plan always gives memory (StreamedPart::streamsOnly).
  if (!weights.streamedTable || weights.engramFirstRows.size() != static_cast<size_t>(std::popcount(d_.engramLayers)))
    throw std::invalid_argument("DeepSeek-V4.1 runs with its Engram tables streaming, which these weights do not");
  mhc_ = {layout.hiddenSize, d_.sinkhornIterations, d_.hcEpsilon, d_.normEpsilon};
  moeShape_ = geometry_.moeBlockShape();
  for (uint32_t layer = 0; layer < layout.layers; ++layer)
    if (DeepSeek41Dimensions::has(d_.compressorLayers, layer)) {
      pairedOf_.push_back(DeepSeek41Dimensions::has(d_.pairedLayers, layer)
                              ? static_cast<uint32_t>(std::popcount(d_.compressorLayers & d_.pairedLayers &
                                                                    ((uint64_t{1} << layer) - 1)))
                              : UINT32_MAX);
      sources_.push_back(layer);
    }
  if (sources_.size() != geometry_.kvLayout.attentionLayers)
    throw std::invalid_argument("DeepSeek-V4.1 KV sources do not match its pages");
  const auto allocate = [&](uint64_t &total) {
    return [&](uint64_t bytes, const char *label) {
      total += std::max<uint64_t>(bytes, 16);
      return buffers_.emplace_back(
          backend_.allocateBuffer(std::max<uint64_t>(bytes, 16), metal::BufferStorage::Shared, label));
    };
  };
  const auto reserve = [&](uint64_t bytes, const char *label) { return allocate(allocatedPrefill_)(bytes, label); };
  frequencies_ = {reserve(uint64_t{layout.rotaryPairs} * 4, "deepseek41/rope"),
                  reserve(uint64_t{layout.rotaryPairs} * 4, "deepseek41/rope-yarn")};
  firstMixes_ = reserve(uint64_t{kPrefillRows} * MHC_MIXES * 4, "deepseek41/first-mixes");
  zeros_ = reserve(uint64_t{kPrefillRows} * layout.hiddenSize * 2, "deepseek41/zeros");
  for (const DeepSeek41LayerWeights &layer : weights.layers)
    if (layer.engram) engramGates_.push_back(layer.engram->gate);
  const uint64_t rowBytes = weights_.streamedTable->table().rowBytes;
  for (uint32_t chunk = 0; chunk < prefillChunks_; ++chunk) {
    Scratch &s = prefill_.emplace_back();
    if (chunk) s = prefill_.front();
    layoutScratch(layout, mhc_, rowBytes, s, geometry_.lanes, kPrefillRows, kLayerTile, true, chunk == 0, false,
                  allocate(allocatedPrefill_));
  }
  stepKernels_ = operators_.calibration().matmulLanes == ops::MatmulLanes::Quads;
  verify_ = std::make_unique<Scratch>();
  const uint32_t stepRows = deepSeek41StepRows(geometry_.lanes);
  layoutScratch(layout, mhc_, rowBytes, *verify_, geometry_.lanes, stepRows, stepRows, true, true, true,
                allocate(allocatedDecode_));
  verify_->fixed = std::make_shared<ops::FixedShapes>(backend_, verify_->records);
  writeScratchConstants();
}

DeepSeek41Target::~DeepSeek41Target() = default;

QwenTargetScratchBytes DeepSeek41Target::allocatedScratchBytes() const noexcept {
  return {allocatedPrefill_, allocatedDecode_};
}

// Every buffer may be released: a step writes what it reads of its scratch but for writeScratchConstants' part, and a
// lane's state lies in its cells.
std::vector<metal::MetalBuffer> DeepSeek41Target::scratchBuffers() const { return buffers_; }

void DeepSeek41Target::writeScratchConstants() {
  const DeepSeek41Layout &layout = weights_.layout;
  for (uint32_t yarn = 0; yarn < frequencies_.size(); ++yarn) {
    const std::vector<float> values = deepSeek41RopeFrequencies(layout, yarn != 0);
    std::memcpy(frequencies_[yarn].contents(), values.data(), values.size() * sizeof(float));
  }
  float *first = contents<float>(firstMixes_);
  std::fill_n(first, uint64_t{kPrefillRows} * MHC_MIXES, 0.0F);
  for (uint32_t row = 0; row < kPrefillRows; ++row) first[uint64_t{row} * MHC_MIXES] = 1.0F;
  std::memset(zeros_.contents(), 0, uint64_t{kPrefillRows} * layout.hiddenSize * 2);
  // Every pass returns its counts to zero; they start there.
  std::memset(verify_->inputCounts.contents(), 0, verify_->inputCounts.sizeBytes());
  // The records went with their memory: the next step that asks for one writes it again.
  verify_->fixed->clear();
}

uint32_t DeepSeek41Target::sourceOf(uint32_t index) const {
  uint32_t source = 0;
  for (uint32_t s = 0; s < sources_.size(); ++s)
    if (sources_[s] <= index) source = s;
  return source;
}

uint32_t DeepSeek41Target::ratioOf(uint32_t source) const {
  return DeepSeek41Dimensions::has(d_.pairedLayers, sources_[source]) ? 2 : 1;
}

metal::MetalBuffer DeepSeek41Target::ring(const metal::MetalBuffer &state, uint32_t layer) const {
  const uint64_t bytes = uint64_t{weights_.layout.slidingWindow} * kLatent * 2;
  return backend_.view(state, layer * bytes, bytes);
}

metal::MetalBuffer DeepSeek41Target::openGroup(const metal::MetalBuffer &state, uint32_t paired) const {
  const uint64_t bytes = uint64_t{2} * kLatent * sizeof(float);
  return backend_.view(state, weights_.layout.deepseekWindowBytes() + paired * bytes, bytes);
}

metal::MetalBuffer DeepSeek41Target::fromRow(const metal::MetalBuffer &buffer, uint32_t row, uint32_t width,
                                             uint32_t bytes) const {
  const uint64_t at = uint64_t{row} * width * bytes;
  return backend_.view(buffer, at, buffer.sizeBytes() - at);
}

void DeepSeek41Target::project(metal::CommandGraph &graph, metal::MetalBuffer input, const ops::Projection &projection,
                               metal::MetalBuffer output, uint32_t rows, const ops::LinearScratch &linear,
                               uint32_t planRows) const {
  operators_.linear().addProjection(graph, std::move(input), projection, std::move(output), rows, linear, planRows);
}

// Each tile of the step's rows: its Engram rows of the layer, gathered from
// the staging as a table of as many rows as the step staged
// (Qwen4ExpTarget::addPleGather), projected into a key per stream and a
// value, which the gate adds to the streams.
void DeepSeek41Target::addEngram(metal::CommandGraph &graph, const Scratch &s, const ops::LinearScratch &linear,
                                 bool decode, uint32_t index, uint32_t rows, uint32_t staged, uint32_t planRows) const {
  const DeepSeek41LayerWeights &layer = weights_.layers[index];
  const uint32_t table = static_cast<uint32_t>(std::popcount(d_.engramLayers & ((uint64_t{1} << index) - 1)));
  const uint32_t hidden = weights_.layout.hiddenSize, perToken = (d_.engramNgram - 1) * d_.engramHeads;
  const ops::EmbeddingWeights stagedRows{staged, d_.engramHeadDimension,
                                         ops::StoredRows(s.engramStaging, weights_.engramFormat)};
  const uint32_t tile = decode ? rows : kLayerTile;
  for (uint32_t begin = 0; begin < rows; begin += tile) {
    const uint32_t n = std::min(tile, rows - begin);
    ops::Embedding::add(graph, rowsOf<uint32_t>(s.engramSlots, table * rows + begin, n, perToken), stagedRows,
                        s.engramRows, n * perToken);
    if (!fixesShapes(decode && stepKernels_, n) ||
        !operators_.linear().addProjectionFixed(graph, s.engramRows, layer.engram->kv, s.engramKv, n, planRows))
      project(graph, s.engramRows, layer.engram->kv, s.engramKv, n, linear, planRows);
    const auto addGate = decode && stepKernels_ ? ops::Engram::addWideGate : ops::Engram::addGate;
    addGate(graph, rowsOf<float>(s.streams, begin, n, MHC_STREAMS * hidden), s.engramKv, engramGates_[table], hidden,
            d_.normEpsilon, n);
  }
}

// A KV source's groups its rows complete: their latents and index keys into
// the sequence's pages, of the projections of its rows and, of a paired
// source, of its open group's first token before them; and the group left
// open after its rows and at each capture. A decode step keeps a paired source's
// projections for its commit (addStateCommit), and writes no state.
void DeepSeek41Target::addSourceGroups(metal::CommandGraph &graph, const Scratch &s, uint32_t index,
                                       const Rows &sequence, const metal::MetalBuffer &normalized,
                                       std::span<const SplashKvLayer> kvLayers) const {
  const DeepSeek41CompressorWeights &compressor = *weights_.layers[index].compressor;
  const uint32_t source = sourceOf(index), ratio = ratioOf(source), pairs = weights_.layout.rotaryPairs;
  const uint32_t n = sequence.rows, committed = sequence.committed;
  const bool open = ratio > 1 && committed % ratio;
  const uint32_t first = committed / ratio, groups = (n + (open ? 1 : 0)) / ratio;
  const metal::MetalBuffer input = rowsOf<uint16_t>(normalized, sequence.rowBegin, n, weights_.layout.hiddenSize);
  const bool verify = &s == verify_.get();
  const uint32_t paired = pairedOf_[source];
  // The projections from row 1 on, the open group's first token's in row 0.
  metal::MetalBuffer kv = s.compressKv, gate = s.compressGate;
  if (verify && ratio > 1) {
    const uint64_t laneBytes = uint64_t{kVerifyRows + 1} * kLatent * sizeof(float);
    const uint64_t at = (uint64_t{paired} * geometry_.lanes + sequence.lane) * laneBytes;
    kv = backend_.view(s.sourceKv, at, laneBytes);
    gate = backend_.view(s.sourceGate, at, laneBytes);
  }
  // A decode step's two projections of the same rows, in one dispatch where one format holds both.
  const bool fast = verify && stepKernels_;
  if (fast && ratio > 1) {
    const std::array<ops::FloatProjection, 2> both{
        ops::FloatProjection{&compressor.kv.blocks().segments.front(), rowsOf<float>(kv, 1, n, kLatent), kLatent, 0,
                             {ops::FloatTile::Simdgroup}},
        ops::FloatProjection{&compressor.gate->blocks().segments.front(), rowsOf<float>(gate, 1, n, kLatent), kLatent,
                             0, {ops::FloatTile::Simdgroup}}};
    ops::addGgufFloat(graph, input, both, n, ops::FloatOutput::Float32);
  } else {
    addFloatProjection(graph, input, compressor.kv, rowsOf<float>(kv, 1, n, kLatent), n);
    if (ratio > 1) addFloatProjection(graph, input, *compressor.gate, rowsOf<float>(gate, 1, n, kLatent), n);
  }
  // An fp32 row copies as a row of bf16 pairs.
  constexpr uint32_t row = 2 * kLatent;
  if (open) {
    const metal::MetalBuffer state = openGroup(sequence.stateIn, paired);
    ops::RowCopy::add(graph, state, {0, 2 * row, 0}, kv, {0, row, 0}, 1, row);
    ops::RowCopy::add(graph, state, {0, 2 * row, row}, gate, {0, row, 0}, 1, row);
  }
  const uint32_t start = open ? 0 : 1;
  if (groups) {
    const metal::MetalBuffer positions = sequence.groupPositions[ratio > 1 ? 0 : 1];
    metal::MetalBuffer pooled = s.pooled;
    if (ratio > 1)
      ops::LatentIndex::addCompress(graph, rowsOf<float>(kv, start, groups * ratio, kLatent),
                                    rowsOf<float>(gate, start, groups * ratio, kLatent), pooled, groups, kLatent, ratio,
                                    true);
    else
      pooled = rowsOf<float>(kv, start, groups, kLatent);
    const metal::MetalBuffer &freqs = frequencies_[1];
    const ops::LatentRotationShape norm{1, kLatent, 0, false, ops::LatentRounding::None, true, d_.normEpsilon},
        round{1, kLatent, pairs, false, ops::LatentRounding::Fp4E4m3Scale, true, d_.normEpsilon},
        roundKey{1, d_.indexerHeadDimension, pairs, false, ops::LatentRounding::Fp4Pow2Scale, true, d_.normEpsilon};
    // A decode step's one rotation also stores the normed rows.
    if (fast) {
      addRotation(graph, true, pooled, compressor.norm.buffer, freqs, positions, s.compressed, round, groups,
                  s.groupNormalized);
    } else {
      ops::LatentRotation::add(graph, pooled, true, compressor.norm.buffer, freqs, positions, s.groupNormalized, norm,
                               groups);
      ops::LatentRotation::add(graph, pooled, true, compressor.norm.buffer, freqs, positions, s.compressed, round,
                               groups);
    }
    addFloatProjection(graph, s.groupNormalized, compressor.indexKey, s.indexKeysFloat, groups);
    addRotation(graph, fast, s.indexKeysFloat, compressor.indexKeyNorm.buffer, freqs, positions, s.indexKeys, roundKey,
                groups);
    ops::LatentIndex::addStore(graph, s.compressed, s.indexKeys, {sequence.pageTable, kvLayers[source]}, first,
                               groups, ratio);
  }
  if (ratio == 1 || verify) return;
  // The group open after `rows` of the rows: its first token's projections,
  // at an odd count with the open group's before them.
  const auto keepOpen = [&](uint32_t rows, const metal::MetalBuffer &state) {
    const uint32_t count = rows + (open ? 1 : 0);
    if (!(count % 2)) return;
    const metal::MetalBuffer target = openGroup(state, paired);
    const uint32_t last = start + count - 1;
    ops::RowCopy::add(graph, kv, {last, row, 0}, target, {0, 2 * row, 0}, 1, row);
    ops::RowCopy::add(graph, gate, {last, row, 0}, target, {0, 2 * row, row}, 1, row);
  };
  keepOpen(n, sequence.stateOut);
  for (const QwenTargetStateCapture &capture : sequence.captures) keepOpen(capture.row, capture.auxiliary);
}

bool DeepSeek41Target::listsKeys(const Scratch &s, const ops::LinearScratch &linear, uint32_t index,
                                 const Rows &sequence, uint32_t count) const {
  if (!stepKernels_ || !sequence.verifyRows || !weights_.layers[index].indexer)
    return false;
  const uint32_t ratio = ratioOf(sourceOf(index)), groups = (sequence.committed + sequence.rows) / ratio;
  return groups && d_.indexerHeads == LATENT_INDEX_MAX_HEADS && d_.candidateBlockGroups == LATENT_INDEX_TILE &&
         d_.indexerTopGroups == LATENT_LISTS_SELECTED && ops::LatentIndex::tileRatio(ratio) &&
         uint64_t{count} * ops::LatentIndex::tileColumns(groups) * sizeof(float) <= ops::LatentIndex::kScoreBytes &&
         ops::LatentIndexLists::fits(groups, count, s.blockScores, linear.counters);
}

// A sequence's rows [first, first + count) of the step (inside the tile from
// row `begin` on, whose query latents are in s.qr) through the indexer of
// layer `index`: each row's top groups of its KV source, among the
// candidate blocks after the candidate layer, into s.selected; in pieces of
// rows whose scores fit the scratch. Keep the same projection tiles for
// active rows even when the lane is padded or a later indexer scores less.
void DeepSeek41Target::addIndexer(metal::CommandGraph &graph, const Scratch &s, uint32_t index, const Rows &sequence,
                                  uint32_t begin, uint32_t first, uint32_t count,
                                  const metal::MetalBuffer &normalized, std::span<const SplashKvLayer> kvLayers,
                                  const ops::LatentNorms::KeyLists *lists,
                                  const ops::LatentIndexLists::Matrix *beside,
                                  const metal::MetalBuffer &arrivals) const {
  const DeepSeek41IndexerWeights &indexer = *weights_.layers[index].indexer;
  const uint32_t source = sourceOf(index), ratio = ratioOf(source), pairs = weights_.layout.rotaryPairs;
  const uint32_t groups = (sequence.committed + sequence.rows) / ratio;
  const uint32_t heads = d_.indexerHeads, dim = d_.indexerHeadDimension, topK = d_.indexerTopGroups;
  const uint32_t block = d_.candidateBlockGroups, keptStride = d_.candidateTopBlocks;
  const uint32_t blocks = (groups + block - 1) / block;
  // A decode step's indexer on the step's own kernels; a prompt's masks the scores past the candidate layer.
  const bool step = sequence.verifyRows && stepKernels_;
  const bool compact = step && index > d_.candidateLayer &&
                       (sequence.committed + sequence.rows) / ratioOf(sourceOf(d_.candidateLayer)) != 0;
  const uint32_t columns = compact ? std::min<uint64_t>(groups, uint64_t{keptStride} * block) : groups;
  const uint32_t piece = ops::LatentIndex::pieceRows(groups, count);
  const float scale = 1.0F / std::sqrt(float(dim)) / std::sqrt(float(heads));
  // A decode step's few rows through kernels whose lines of scores are whole
  // tiles.
  const bool tiled = step &&
                     heads == LATENT_INDEX_MAX_HEADS && block == LATENT_INDEX_TILE &&
                     ops::LatentIndex::tileRatio(ratio) &&
                     uint64_t{count} * ops::LatentIndex::tileColumns(groups) * sizeof(float) <=
                         ops::LatentIndex::kScoreBytes;
  for (uint32_t at = 0; at < count; at += piece) {
    const uint32_t m = std::min(piece, count - at), row = first + at;
    const metal::MetalBuffer positions = rowsOf<uint32_t>(s.positions, row, m, 1);
    const metal::MetalBuffer latents = rowsOf<uint16_t>(s.qr, row - begin, m, d_.queryRank),
                             hidden = rowsOf<uint16_t>(normalized, row, m, weights_.layout.hiddenSize);
    const ops::QuantizedSegment &query = indexer.query.blocks().segments.front(),
                                &weights = indexer.weights.blocks().segments.front();
    if (tiled && ops::LatentIndex::takesQueries(query, weights, heads, pairs)) {
      ops::LatentIndex::addQueries(graph, latents, query, hidden, weights, frequencies_[1], positions, s.indexRotated,
                                   s.indexWeights, heads, pairs, m);
    } else {
      // A decode step's few long walks of the heads' weights and its queries,
      // which read nothing of each other's, may run at once.
      const bool paired = step &&
                          ops::addGgufFloatPair(
                              graph, {hidden, latents},
                              {{{&weights, s.indexWeights, heads, 0, {ops::FloatTile::Simdgroup}},
                                {&query, s.indexQueries, indexer.query.outputSize, 0, {ops::FloatTile::Simdgroup}}}},
                              m);
      if (!paired) addFloatProjection(graph, latents, indexer.query, s.indexQueries, m);
      addRotation(graph, step, s.indexQueries, weights_.layers[index].queryNorm.buffer,
                  frequencies_[1], positions, s.indexRotated,
                  {heads, dim, pairs, false, ops::LatentRounding::Fp4Pow2Scale, false, 0.0F}, m);
      // The heads' weights, of fewer columns than a 64-row tile, on the float
      // tile alone, as a router's.
      if (!paired)
        ops::addGgufFloat(graph, hidden, weights, s.indexWeights, m, heads, 0, ops::FloatOutput::Float32,
                          {ops::FloatTile::Simdgroup});
    }
    const metal::MetalBuffer kept = rowsOf<uint32_t>(s.kept, row, m, keptStride);
    const metal::MetalBuffer selected = rowsOf<uint32_t>(s.selected, row, m, topK);
    ops::LatentIndex::Filter filter{};
    if (step) {
      filter.live = rowsOf<uint32_t>(sequence.verifyRows, sequence.lane, 1, 1);
      filter.first = row - sequence.rowBegin;
    }
    // While the blocks are no more than the candidates kept, every row keeps
    // each block it reaches: the later layers' columns are the groups, and
    // the candidate layer has none to choose.
    const bool whole = tiled && blocks <= keptStride;
    if (compact && !whole) {
      filter.kept = kept;
      filter.block = block;
      filter.listStride = keptStride;
    }
    // The last threadgroup of a row's scores selects its groups and lists its
    // keys (listsKeys: one piece, of tiles). A start's graphs, which never
    // run, take every form.
    const bool alternates = graph.preparesAlternates();
    if (lists) {
      const ops::LatentIndexLists::Scores scores{.queries = s.indexRotated,
                                                 .weights = s.indexWeights,
                                                 .keys = {sequence.pageTable, kvLayers[source]},
                                                 .positions = positions,
                                                 .scores = s.indexScores,
                                                 .groups = groups,
                                                 .columns = columns,
                                                 .ratio = ratio,
                                                 .weightScale = scale,
                                                 .rows = m,
                                                 .filter = filter,
                                                 .highest = s.blockScores,
                                                 .arrivals = arrivals};
      if (beside) ops::LatentIndexLists::addBeside(graph, scores, *lists, *beside);
      if (!beside || alternates) ops::LatentIndexLists::add(graph, scores, *lists);
    }
    if (tiled) {
      if (!lists || alternates)
        ops::LatentIndex::addTileScores(graph, s.indexRotated, s.indexWeights, {sequence.pageTable, kvLayers[source]},
                                        positions, s.indexScores, groups, columns, ratio, scale, m, filter);
      if (index == d_.candidateLayer && !whole) {
        ops::LatentIndex::addTileBlocks(graph, s.indexScores, positions, s.blockScores, groups, ratio, m, filter);
        ops::LatentIndex::addTileSelect(graph, s.blockScores, kept, blocks, keptStride, keptStride, m, filter);
      }
      if (!lists || alternates)
        ops::LatentIndex::addTileSelect(graph, s.indexScores, selected, columns, topK, topK, m, filter);
      continue;
    }
    ops::LatentIndex::addScores(graph, s.indexRotated, s.indexWeights, {sequence.pageTable, kvLayers[source]},
                                positions, s.indexScores, heads, groups, columns, ratio, scale, m, filter);
    if (index == d_.candidateLayer) {
      ops::LatentIndex::addBlocks(graph, s.indexScores, positions, s.blockScores, groups, groups, block, ratio, m,
                                  filter);
      ops::LatentIndex::addSelect(graph, s.blockScores, kept, blocks, keptStride, blocks, keptStride, m, filter);
    } else if (!step && index > d_.candidateLayer &&
               (sequence.committed + sequence.rows) / ratioOf(sourceOf(d_.candidateLayer))) {
      // A later layer keeps to the blocks the candidate layer chose, which a sequence too short for its groups left it
      // none of.
      ops::LatentIndex::addMask(graph, s.indexScores, kept, groups, groups, block, keptStride, m);
    }
    ops::LatentIndex::addSelect(graph, s.indexScores, selected, columns, topK, columns, topK, m, filter);
  }
}

// A layer's attention of the step's rows: its mix and norm of the streams,
// every row's latent (the step's window latents), a KV source's groups into
// the pages; then by tiles of rows, the queries, and of each sequence's
// rows in the tile its indexer's selection, its key lists and its attention,
// the output's groups and projection into the branch; a prefill's rings
// after each sequence's rows and captures; and the branch into the streams.
void DeepSeek41Target::addAttention(metal::CommandGraph &graph, const Scratch &s, const ops::LinearScratch &linear,
                                    bool decode, uint32_t index, std::span<const Rows> sequences,
                                    uint32_t rows, const metal::MetalBuffer &normalized,
                                    const metal::MetalBuffer &previousMixes,
                                    std::span<const SplashKvLayer> kvLayers, uint32_t planRows,
                                    const metal::MetalBuffer &arrivals) const {
  const DeepSeek41Layout &layout = weights_.layout;
  const DeepSeek41LayerWeights &layer = weights_.layers[index];
  const bool compressed = DeepSeek41Dimensions::has(d_.compressedLayers, index);
  const metal::MetalBuffer &freqs = frequencies_[compressed ? 1 : 0];
  const uint32_t hidden = layout.hiddenSize, heads = layout.attentionQueryHeads, width = layout.attentionWidth;
  const uint32_t pairs = layout.rotaryPairs, window = layout.slidingWindow, topK = d_.indexerTopGroups;
  const uint32_t keyStride = window + topK, source = sourceOf(index);
  const uint32_t groupWidth = d_.groupWidth(width), rank = d_.outputRank, joinedWidth = d_.outputGroups * rank;
  const bool fast = decode && stepKernels_;
  const bool fused = decode && fusesStreams(s, rows);
  const bool ahead = fast && ops::ManifoldHyperConnection::loadsAhead(mhc_);
  if (fused && index && mixesAhead(index)) {
    // The layer before ended this mix and made this input (addDecode).
  } else if (fused && mixesAhead(index)) {
    ops::ManifoldHyperConnection::addFinishAndPreNormAhead(graph, s.mixChunks, layer.attentionMix.scale,
                                                           layer.attentionMix.base,
                                 s.attentionMixes, s.streams, previousMixes, layer.attentionNorm.buffer, normalized,
                                 mhc_, rows);
  } else if (ahead) {
    ops::ManifoldHyperConnection::addMixAndPreNormAhead(graph, s.streams, layer.attentionMix.fn,
                                                        layer.attentionMix.scale,
                              layer.attentionMix.base, s.mixChunks, s.attentionMixes, previousMixes,
                              layer.attentionNorm.buffer, normalized, mhc_, rows);
  } else {
    ops::ManifoldHyperConnection::addMix(graph, s.streams, layer.attentionMix.fn, layer.attentionMix.scale,
                                         layer.attentionMix.base, s.mixChunks, s.attentionMixes, mhc_, rows);
    ops::ManifoldHyperConnection::addPreNorm(graph, s.streams, previousMixes, layer.attentionNorm.buffer,
                                             normalized, mhc_, rows);
  }
  // The rows' latents, normed, rotated at their positions and rounded to
  // FP8; a decode step keeps every layer's for its commit.
  const metal::MetalBuffer latents =
      decode ? rowsOf<uint16_t>(s.layerLatents, index * s.rows, s.rows, kLatent) : s.latents;
  // A row reads the groups of its KV source its last indexer selected, none
  // before its source's first group.
  const auto groupsOf = [&](const Rows &sequence) {
    return compressed ? (sequence.committed + sequence.rows) / ratioOf(source) : 0;
  };
  // The key lists of rows [first, first + count) of a sequence, from row `at`
  // of the tile on.
  const auto keyLists = [&](const Rows &sequence, uint32_t first, uint32_t at, uint32_t count) {
    const uint32_t groups = groupsOf(sequence);
    return ops::LatentNorms::KeyLists{
        .positions = rowsOf<uint32_t>(s.positions, first, count, 1),
        .selected = rowsOf<uint32_t>(s.selected, first, count, topK),
        .indices = rowsOf<uint32_t>(s.keyIndices, at, count, keyStride),
        .counts = rowsOf<uint32_t>(s.keyCounts, at, count, 1),
        .keys = {window, window, sequence.committed, groups ? ratioOf(source) : 0, sequence.verifyRows, sequence.lane},
        .selectedStride = groups ? topK : 0,
        .keyStride = keyStride,
        .rows = count};
  };
  // A decode step projects its queries beside its latents, and one dispatch
  // norms both and, of a lone sequence whose selection stands (no indexer of
  // this layer changes it), lists its keys.
  const bool norms = fast && ops::LatentNorms::fits(d_.queryRank, pairs, topK);
  const bool listed = norms && sequences.size() == 1 && !(layer.indexer && groupsOf(sequences.front()));
  // The kv and the first query projection read the same rows, so a decode step
  // may run both at once.
  const bool paired = fast;
  const auto addInputs = [&] {
    return paired && operators_.linear().addInputs(graph, normalized, {&layer.kv, &layer.queryA},
                                                   {s.latentsRaw, s.qa}, rows, planRows);
  };
  // The second query matrix as a tile beside the lists of the rows
  // [begin, begin + n), where a lone sequence's indexer makes them.
  const auto matrixBeside = [&](uint32_t begin, uint32_t n) -> std::optional<ops::Linear::MatrixTile> {
    if (fast && sequences.size() == 1 && ops::LatentIndexLists::turns(kLatent, pairs))
      if (const Rows &lone = sequences.front(); lone.rowBegin == begin && lone.rows == n && groupsOf(lone) &&
                                                listsKeys(s, linear, index, lone, n))
        return operators_.linear().matrixTile(layer.queryB, s.qr, s.q, n, planRows);
    return std::nullopt;
  };
  bool inputs = false;
  if (norms) {
    const ops::LatentNorms::Vectors vectors{.kv = s.latentsRaw,
                                            .kvNorm = layer.kvNorm.buffer,
                                            .frequencies = freqs,
                                            .positions = s.positions,
                                            .latents = latents,
                                            .query = s.qa,
                                            .queryNorm = layer.queryNorm.buffer,
                                            .normalizedQuery = s.qr,
                                            .normEpsilon = d_.normEpsilon,
                                            .rows = rows};
    const Rows &lone = sequences.front();
    const auto lists = keyLists(lone, lone.rowBegin, lone.rowBegin, lone.rows);
    // The projections' last tiles norm their rows, and the lists are made
    // beside them.
    const bool whole = paired && ops::MatrixNorms::add(graph, operators_.linear(), normalized, layer.kv,
                                                               layer.queryA, vectors, listed ? &lists : nullptr,
                                                               arrivals, planRows);
    if (!whole) {
      if (!addInputs()) {
        project(graph, normalized, layer.kv, s.latentsRaw, rows, linear, planRows);
        project(graph, normalized, layer.queryA, s.qa, rows, linear, planRows);
      }
      ops::LatentNorms::add(graph, &vectors, listed ? &lists : nullptr);
    }
  } else {
    inputs = addInputs();
    if (!inputs) project(graph, normalized, layer.kv, s.latentsRaw, rows, linear, planRows);
    ops::LatentRotation::add(graph, s.latentsRaw, false, layer.kvNorm.buffer, freqs, s.positions, latents,
                             {1, kLatent, pairs, false, ops::LatentRounding::Fp8, true, d_.normEpsilon}, rows);
  }
  if (layer.compressor)
    for (const Rows &sequence : sequences) addSourceGroups(graph, s, index, sequence, normalized, kvLayers);
  const uint32_t tile = decode ? rows : kLayerTile;
  const float scale = 1.0F / std::sqrt(float(kLatent));
  for (uint32_t begin = 0; begin < rows; begin += tile) {
    const uint32_t n = std::min(tile, rows - begin);
    const metal::MetalBuffer positions = rowsOf<uint32_t>(s.positions, begin, n, 1);
    ops::FixedShapes *const fixed = fixesShapes(fast, n) ? s.fixed.get() : nullptr;
    if (!inputs && !norms)
      project(graph, decode ? normalized : fromRow(normalized, begin, hidden, 2), layer.queryA, s.qa, n, linear,
              planRows);
    if (!norms)
      ops::LatentRotation::add(graph, s.qa, false, layer.queryNorm.buffer, freqs, positions, s.qr,
                               {1, d_.queryRank, 0, false, ops::LatentRounding::None, true, d_.normEpsilon}, n);
    // A decode step takes its values from its scores to the rotated output in
    // one dispatch, where that fits every sequence's rows.
    const bool joinsValues = std::ranges::all_of(sequences, [&](const Rows &sequence) {
      return ops::LatentAttention::fitsStep(fast, planRows, heads, keyStride, sequence.rows);
    });
    // A lone sequence's indexer that lists its keys runs beside the second
    // query matrix, which also rotates its queries then.
    std::optional<ops::LatentIndexLists::Matrix> beside;
    if (auto matrix = matrixBeside(begin, n))
      beside = ops::LatentIndexLists::Matrix{.tile = std::move(*matrix),
                                             .input = s.qr,
                                             .output = s.q,
                                             .frequencies = freqs,
                                             .width = kLatent,
                                             .pairs = pairs};
    // A decode step's second query projection rotates its queries before it stores them.
    if (!fast) {
      project(graph, s.qr, layer.queryB, s.q, n, linear, planRows);
      ops::LatentRotation::add(graph, s.q, false, layer.queryNorm.buffer, freqs, positions, s.qRotated,
                               {heads, kLatent, pairs, false, ops::LatentRounding::None, false, 0.0F}, n);
    } else if (!beside || graph.preparesAlternates()) {
      if (!operators_.linear().addProjectionTurned(graph, s.qr, layer.queryB, s.q, {freqs, positions, kLatent, pairs},
                                                   n, linear, planRows, fixed)) {
        project(graph, s.qr, layer.queryB, s.q, n, linear, planRows);
        ops::LatentRotation::addQuery(graph, s.q, freqs, positions, heads, kLatent, pairs, n);
      }
    }
    for (const Rows &sequence : sequences) {
      const uint32_t first = std::max(sequence.rowBegin, begin);
      const uint32_t end = std::min(sequence.rowBegin + sequence.rows, begin + n);
      if (first >= end) continue;
      const uint32_t count = end - first, at = first - begin;
      const ops::LatentNorms::KeyLists lists = keyLists(sequence, first, at, count);
      const bool indexed = layer.indexer && groupsOf(sequence);
      const bool lister = beside || (fast && indexed && listsKeys(s, linear, index, sequence, count));
      if (indexed)
        addIndexer(graph, s, index, sequence, begin, first, count, normalized, kvLayers, lister ? &lists : nullptr,
                   beside ? &*beside : nullptr, linear.counters);
      if (!listed && !lister)
        addKeys(graph, norms, lists.positions, lists.selected, lists.indices, lists.counts, lists.keys,
                lists.selectedStride, lists.keyStride, lists.rows);
      const ops::LatentAttention::WindowLatents recent{
          rowsOf<uint16_t>(latents, sequence.rowBegin, sequence.rows, kLatent), ring(sequence.stateIn, index), window};
      const ops::LatentAttention::CompressedKeys keys{{}, sequence.pageTable, kvLayers[source], fast, planRows};
      const metal::MetalBuffer queries = rowsOf<uint16_t>(fast ? s.q : s.qRotated, at, count, width),
                               scores = rowsOf<float>(s.scores, at, count, heads * keyStride);
      if (joinsValues) {
        ops::LatentAttention::addStepScores(graph, queries, recent, keys, lists.indices, lists.counts, scores, heads,
                                            keyStride, scale, count, fixed);
        ops::LatentAttention::addStepValues(graph, scores, recent, keys, lists.indices, lists.counts, layer.sinks,
                                            freqs, lists.positions,
                                            rowsOf<uint16_t>(s.rotatedBack, at, count, width), heads, keyStride, pairs,
                                            count, fixed);
        continue;
      }
      ops::LatentAttention::add(graph, queries, recent, keys, lists.indices, lists.counts, layer.sinks, scores, s.parts,
                                rowsOf<float>(s.out, at, count, heads * kLatent), heads, keyStride, scale, count);
    }
    if (!joinsValues)
      addRotation(graph, fast, s.out, layer.queryNorm.buffer, freqs, positions, s.rotatedBack,
                  {heads, kLatent, pairs, true, ops::LatentRounding::Fp8, false, 0.0F}, n);
    const bool folded = fast && operators_.linear().addGroupedOutputFold(graph, s.rotatedBack, layer.outputA,
                                                                           s.joined, n, linear, planRows,
                                                                           fixed != nullptr);
    const bool grouped = folded || (fast && operators_.linear().addGroupedOutput(
                                                  graph, s.rotatedBack, layer.outputA, s.joined, n, linear, planRows));
    for (uint32_t group = 0; !grouped && group < d_.outputGroups; ++group) {
      ops::RowCopy::add(graph, s.rotatedBack, {0, width, group * groupWidth}, s.groupInput, {0, groupWidth, 0}, n,
                        groupWidth);
      project(graph, s.groupInput, layer.outputA[group], s.groupOutput, n, linear, planRows);
      ops::RowCopy::add(graph, s.groupOutput, {0, rank, 0}, s.joined, {0, joinedWidth, group * rank}, n, rank);
    }
    const metal::MetalBuffer branch = decode ? s.branch : fromRow(s.branch, begin, hidden, 2);
    if (!fixed || !operators_.linear().addProjectionFixed(graph, s.joined, layer.outputB, branch, n, planRows))
      project(graph, s.joined, layer.outputB, branch, n, linear, planRows);
    // A prefill's indexer layer waits for the host after each
    // kIndexerStepRows of a chunk's rows: the work before a wait is a
    // sixteenth of a command's.
    if (!decode && layer.indexer && (begin + n) % kIndexerStepRows == 0) graph.host([] {});
  }
  if (!decode)
    for (const Rows &sequence : sequences) {
      const metal::MetalBuffer step = rowsOf<uint16_t>(latents, sequence.rowBegin, sequence.rows, kLatent);
      const metal::MetalBuffer before = ring(sequence.stateIn, index);
      ops::LatentAttention::addRingUpdate(graph, before, step, ring(sequence.stateOut, index), {}, sequence.committed,
                                          sequence.rows, window);
      for (const QwenTargetStateCapture &capture : sequence.captures)
        ops::LatentAttention::addRingUpdate(graph, before, step, ring(capture.auxiliary, index), {},
                                            sequence.committed, capture.row, window);
    }
  if (fused)
    ops::ManifoldHyperConnection::addPostMixAndInput(
        graph, s.streams, s.branch, s.attentionMixes, layer.ffnMix.fn, otherStreams(s, rows), s.mixChunks,
        {layer.ffnMix.scale, layer.ffnMix.base, s.ffnMixes, layer.ffnNorm.buffer, normalized, s.inputs, s.inputCounts},
        mhc_, rows, fixesShapes(fast, rows) ? s.fixed.get() : nullptr);
  else
    ops::ManifoldHyperConnection::addPost(graph, s.streams, s.branch, s.attentionMixes, mhc_, rows);
}

bool DeepSeek41Target::fusesStreams(const Scratch &s, uint32_t rows) const noexcept {
  return stepKernels_ && 2 * uint64_t{rows} <= std::max(s.rows, 2 * kVerifyRows) &&
         ops::ManifoldHyperConnection::fusesPasses(mhc_, rows, moeShape_.routesPerToken());
}

bool DeepSeek41Target::mixesAhead(uint32_t index) const noexcept {
  return index < weights_.layout.layers && !weights_.layers[index].engram;
}

metal::MetalBuffer DeepSeek41Target::otherStreams(const Scratch &s, uint32_t rows) const {
  return rowsOf<float>(s.streams, std::max(s.rows, 2 * kVerifyRows) / 2, rows,
                       MHC_STREAMS * weights_.layout.hiddenSize);
}

void DeepSeek41Target::addStreamCapture(metal::CommandGraph &graph, const metal::MetalBuffer &streams, uint32_t slot,
                                        const metal::MetalBuffer &captured, uint32_t destinationRow,
                                        uint32_t rows) const {
  const uint32_t width = geometry_.capturedHiddenSize();
  if (slot >= geometry_.captureLayerCount)
    throw std::logic_error("DeepSeek-V4.1 capture slot past the captured hidden rows");
  ops::ManifoldHyperConnection::addStreamMean(graph, streams, rowsOf<uint16_t>(captured, destinationRow, rows, width),
                                              width, slot * weights_.layout.hiddenSize, mhc_, rows);
}

std::vector<metal::MetalBuffer> DeepSeek41Target::addPrefill(metal::CommandGraph &graph,
                                                             std::span<const QwenTargetPrefillChunk> chunks,
                                                             const kv::PageStorage &kv, SpilledKvReads &,
                                                             QwenPrefillLayers layers, ops::AneFfn *) {
  const DeepSeek41Layout &layout = weights_.layout;
  if (chunks.size() == 1 && chunks.front().decode) {
    if (layers.first >= layers.end || layers.end > layout.layers ||
        (!opened_ && (layers.first || layers.end != layout.layers)))
      throw std::invalid_argument("a DeepSeek-V4.1 decode step runs every layer");
    return addDecode(graph, chunks.front(), kv, layers);
  }
  if (chunks.empty() || chunks.size() > prefill_.size() || kv.layers().size() != sources_.size() ||
      layers.first >= layers.end || layers.end > layout.layers)
    throw std::invalid_argument("invalid DeepSeek-V4.1 prefill");
  const std::span<const SplashKvLayer> kvLayers = kv.layers();
  const uint32_t perToken = (d_.engramNgram - 1) * d_.engramHeads;
  const uint32_t engramLayers = static_cast<uint32_t>(std::popcount(d_.engramLayers));
  const bool begins = !layers.first;
  std::vector<std::vector<Rows>> sequences(chunks.size());
  std::vector<ops::MoePlan> plans;
  std::vector<ops::MoeBuffers> ffn(chunks.size());
  for (uint32_t c = 0; c < chunks.size(); ++c) {
    const QwenTargetPrefillChunk &chunk = chunks[c];
    const Scratch &s = prefill_[c];
    if (chunk.decode || chunk.sequences.empty() || chunk.sequences.size() > geometry_.lanes || !chunk.rows ||
        chunk.rows > s.rows)
      throw std::invalid_argument("invalid DeepSeek-V4.1 prefill chunk");
    plans.push_back(operators_.moe(moeShape_, geometry_.moeRouterFormat, chunk.rows, ops::StepKind::Prefill));
    ffn[c] = {.input = chunk.buffers.normalized, .residual = zeros_, .output = s.ffnOut, .scratch = chunk.buffers.moe};
    for (uint32_t index = 0; index < chunk.sequences.size(); ++index) {
      const QwenTargetPrefillSequence &sequence = chunk.sequences[index];
      if (!sequence.auxiliaryIn || !sequence.auxiliaryOut || sequence.lane >= geometry_.lanes ||
          sequence.rowBegin + sequence.rows > chunk.rows)
        throw std::invalid_argument("invalid DeepSeek-V4.1 prefill sequence");
      Rows rows{.rowBegin = sequence.rowBegin,
                .rows = sequence.rows,
                .committed = static_cast<uint32_t>(sequence.chunk.committed_tokens),
                .lane = sequence.lane,
                .pageTable = onlyPageTable(sequence),
                .stateIn = sequence.auxiliaryIn,
                .stateOut = sequence.auxiliaryOut,
                .captures = sequence.stateCaptures};
      for (uint32_t ratio = 0; ratio < 2; ++ratio)
        rows.groupPositions[ratio] =
            rowsOf<uint32_t>(s.groupPositions, (index * 2 + ratio) * (s.rows + 1), s.rows + 1, 1);
      sequences[c].push_back(rows);
    }
    if (!begins) continue;
    // The rows' positions, each sequence's groups' positions, and its rows'
    // Engram rows, staged from the tables' file; then the streams of the
    // embedded rows.
    auto *positions = contents<uint32_t>(s.positions);
    auto *ids = contents<uint32_t>(s.engramIds);
    const EngramHashTables hash = weights_.engramHash();
    std::vector<uint32_t> rowIds(uint64_t{hash.layers} * hash.rowsPerLayer());
    for (uint32_t index = 0; index < chunk.sequences.size(); ++index) {
      const QwenTargetPrefillSequence &sequence = chunk.sequences[index];
      const Rows &rows = sequences[c][index];
      if (sequence.request.tokens.size() < uint64_t{rows.committed} + rows.rows)
        throw std::logic_error("a DeepSeek-V4.1 prefill sequence lacks its tokens");
      for (uint32_t row = 0; row < rows.rows; ++row) {
        const uint32_t position = rows.committed + row;
        positions[rows.rowBegin + row] = position;
        engramRows(hash, sequence.request.tokens, position, rowIds.data());
        for (uint32_t table = 0; table < engramLayers; ++table)
          std::memcpy(ids + (uint64_t{table} * chunk.rows + rows.rowBegin + row) * perToken,
                      rowIds.data() + uint64_t{table} * perToken, perToken * sizeof(uint32_t));
      }
      for (uint32_t ratio = 1; ratio <= 2; ++ratio) {
        auto *groups = contents<uint32_t>(rows.groupPositions[ratio == 2 ? 0 : 1]);
        const uint32_t firstGroup = rows.committed / ratio;
        for (uint32_t g = 0; g <= rows.rows; ++g) groups[g] = (firstGroup + g) * ratio;
      }
    }
    const uint64_t staged = uint64_t{engramLayers} * chunk.rows * perToken;
    for (uint32_t table = 0; table < engramLayers; ++table)
      for (uint64_t at = uint64_t{table} * chunk.rows * perToken; at < (table + 1ull) * chunk.rows * perToken; ++at)
        ids[at] += weights_.engramFirstRows[table];
    const uint64_t rowBytes = weights_.streamedTable->table().rowBytes;
    weights_.streamedTable->stage({ids, staged}, {contents<uint8_t>(s.engramStaging), staged * rowBytes},
                                  {contents<uint32_t>(s.engramSlots), staged}, SparseRowUse::Prefill);
    ops::ManifoldHyperConnection::addInit(graph, chunk.buffers.hidden[0], s.streams, mhc_, chunk.rows);
  }
  if (begins) readAhead(chunks);
  std::vector<ops::MoeLoadPart> parts;
  for (uint32_t c = 0; c < chunks.size(); ++c) parts.push_back({&ffn[c], &plans[c]});
  for (uint32_t index = layers.first; index < layers.end; ++index) {
    const DeepSeek41LayerWeights &layer = weights_.layers[index];
    for (uint32_t c = 0; c < chunks.size(); ++c) {
      const QwenTargetPrefillChunk &chunk = chunks[c];
      const Scratch &s = prefill_[c];
      if (layer.engram)
        addEngram(graph, s, chunk.buffers.linearScratch, false, index, chunk.rows,
                  engramLayers * chunk.rows * perToken);
      if (const auto slot = geometry_.captureSlot(index))
        for (const QwenTargetPrefillSequence &sequence : chunk.sequences)
          for (const QwenTargetPrefillCapture &capture : sequence.captures) {
            addStreamCapture(graph,
                             rowsOf<float>(s.streams, capture.sourceStart, capture.rows,
                                           MHC_STREAMS * layout.hiddenSize),
                             *slot, chunk.buffers.captured, capture.destinationStart, capture.rows);
          }
      addAttention(graph, s, chunk.buffers.linearScratch, false, index, sequences[c], chunk.rows,
                   chunk.buffers.normalized, index ? s.ffnMixes : firstMixes_, kvLayers);
      ops::ManifoldHyperConnection::addMix(graph, s.streams, layer.ffnMix.fn, layer.ffnMix.scale, layer.ffnMix.base,
                                           s.mixChunks, s.ffnMixes, mhc_, chunk.rows);
      ops::ManifoldHyperConnection::addPreNorm(graph, s.streams, s.attentionMixes, layer.ffnNorm.buffer,
                                               chunk.buffers.normalized, mhc_, chunk.rows);
      ops::MoE::addRouting(graph, ffn[c], layer.ffn, plans[c]);
    }
    // A streamed block's load of the union of the chunks' experts, the first
    // chunk's passes over those resident before it running beside it, each
    // later chunk's after the chunk before it's (QwenTarget::addPrefillLayers).
    const bool streams = layer.ffn.stream != nullptr;
    if (streams) {
      const std::function<void()> beside = [&] { ops::MoE::addResident(graph, ffn[0], layer.ffn, plans[0]); };
      layer.ffn.stream->addLoad(graph, parts, layer.ffn.streamBlock, std::span(&beside, 1));
    }
    for (uint32_t c = 0; c < chunks.size(); ++c) {
      const Scratch &s = prefill_[c];
      if (streams && c) ops::MoE::addResident(graph, ffn[c], layer.ffn, plans[c]);
      ops::MoE::addRouted(graph, ffn[c], layer.ffn, plans[c]);
      ops::ManifoldHyperConnection::addPost(graph, s.streams, s.ffnOut, s.ffnMixes, mhc_, chunks[c].rows);
    }
  }
  std::vector<metal::MetalBuffer> outputs;
  if (layers.end != layout.layers) return outputs;
  for (uint32_t c = 0; c < chunks.size(); ++c) {
    ops::ManifoldHyperConnection::addPreNorm(graph, prefill_[c].streams, prefill_[c].ffnMixes,
                                             weights_.finalNorm.buffer, chunks[c].buffers.hidden[1], mhc_,
                                             chunks[c].rows);
    outputs.push_back(chunks[c].buffers.hidden[1]);
  }
  return outputs;
}

void DeepSeek41Target::readAhead(std::span<const QwenTargetPrefillChunk> chunks) const {
  std::array<const QwenTargetPrefillSequence *, kLanes> last{};
  for (const QwenTargetPrefillChunk &chunk : chunks)
    for (const QwenTargetPrefillSequence &sequence : chunk.sequences) last[sequence.lane] = &sequence;
  const EngramHashTables hash = weights_.engramHash();
  const uint32_t perToken = hash.rowsPerLayer();
  std::vector<uint32_t> ahead, rowIds(uint64_t{hash.layers} * perToken);
  uint64_t budget = uint64_t{prefillChunks_} * kPrefillRows;
  for (const QwenTargetPrefillSequence *sequence : last) {
    if (!sequence) continue;
    const std::span<const uint32_t> prompt = sequence->request.tokens;
    const uint64_t from = sequence->chunk.committed_tokens + sequence->rows;
    const uint64_t end = std::min<uint64_t>(prompt.size(), from + budget);
    if (from >= end) continue;
    for (uint64_t position = from; position < end; ++position) {
      engramRows(hash, prompt, position, rowIds.data());
      for (uint32_t table = 0; table < hash.layers; ++table)
        for (uint32_t i = 0; i < perToken; ++i)
          ahead.push_back(rowIds[uint64_t{table} * perToken + i] + weights_.engramFirstRows[table]);
    }
    budget -= end - from;
    if (!budget) break;
  }
  if (!ahead.empty()) weights_.streamedTable->prefetch(ahead);
}

void DeepSeek41Target::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                                         std::span<const uint32_t> path) {
  if (lane >= geometry_.lanes) throw std::invalid_argument("invalid DeepSeek-V4.1 verify lane");
  if (request.tokens.size() < position) throw std::logic_error("DeepSeek-V4.1 verify history is shorter than its position");
  const uint32_t prior = d_.engramNgram - 1;
  auto *before = contents<uint32_t>(verify_->prior) + uint64_t{lane} * prior;
  for (uint32_t back = 1; back <= prior; ++back)
    before[back - 1] = position >= back ? request.tokens[position - back] : d_.engramPadToken;
  preparedPositions_[lane] = position;
  // A cycle opens in a one-lane engine alone (openVerify), so lane 0's tokens
  // are all it hashes.
  opened_ = false;
  known_.clear();
  if (lane || path.empty()) return;
  knownPrior_ = static_cast<uint32_t>(std::min<uint64_t>(prior, position));
  const std::span<const uint32_t> history = request.tokens.first(position).last(knownPrior_);
  known_.assign(history.begin(), history.end());
  known_.insert(known_.end(), path.begin(), path.end());
}

uint32_t DeepSeek41Target::openingLayers(const ops::StepRows &step) const {
  // A cycle beside other lanes (whose prompts' read-ahead a stage would wait
  // for), a draft whose tokens the host does not know, or a target whose experts
  // stream (whose loads are host steps) runs the forward in one part, its
  // Engram rows hashed on the GPU and staged by a host step.
  const uint32_t opening = static_cast<uint32_t>(std::countr_zero(d_.engramLayers));
  if (!stepKernels_ || geometry_.lanes != 1 || step.lanes != 1 || !geometry_.captureLayers().empty() || !opening ||
      opening >= weights_.layout.layers ||
      std::ranges::any_of(weights_.layers,
                          [](const DeepSeek41LayerWeights &layer) { return layer.ffn.stream != nullptr; }))
    return 0;
  return opening;
}

uint32_t DeepSeek41Target::openVerify(const ops::StepRows &step) {
  opened_ = false;
  // Nor does a warmup, which has no path.
  const uint32_t opening = known_.empty() ? 0 : openingLayers(step);
  if (!opening) return 0;
  // The rows as addVerifyInput lays them out: the lane's path, then its
  // anchor again in the rows past it. Of the path the step's rows hold as
  // much as their chances allow (draft_verify_rows); the rows past those
  // attend nothing, route no expert and are no lane's, whatever their tokens.
  const uint32_t rows = verifyStride(step), anchor = known_[knownPrior_];
  known_.resize(knownPrior_ + rows, anchor);
  engramVerifyRows(weights_.engramHash(), weights_.engramFirstRows, known_, knownPrior_, rows, openedRows_);
  opened_ = true;
  return opening;
}

uint32_t DeepSeek41Target::openVerifyAhead(const ops::StepRows &step, uint64_t position) {
  const uint32_t opening = openingLayers(step);
  if (!opening) return 0;
  preparedPositions_[0] = position;
  opened_ = true;
  return opening;
}

// Reads the rows the cache lacks in the background, once the cycle's first
// part went to the GPU, while the host builds the second.
void DeepSeek41Target::startVerifyReads() {
  if (opened_) weights_.streamedTable->prefetch(openedRows_);
}

// The step's rows into the staging its layers gather them from. The layers
// that run meanwhile touch neither the staging nor the slots.
void DeepSeek41Target::finishVerifyReads() {
  if (!opened_) return;
  const Scratch &s = *verify_;
  const uint64_t count = openedRows_.size(), rowBytes = weights_.streamedTable->table().rowBytes;
  weights_.streamedTable->stage(openedRows_, {contents<uint8_t>(s.engramStaging), count * rowBytes},
                                {contents<uint32_t>(s.engramSlots), count}, SparseRowUse::Decode);
}

void DeepSeek41Target::addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const {
  const ops::StepRows &step = input.step;
  ops::requireStepRows(step);
  const Scratch &s = *verify_;
  const uint32_t lanes = step.lanes, stride = verifyStride(step), rows = lanes * stride;
  // The step's rows in the target's layout, their positions, each lane's row
  // count and its groups' positions.
  std::array<uint32_t, kLanes> committed{};
  for (uint32_t lane = 0; lane < lanes; ++lane) committed[lane] = static_cast<uint32_t>(preparedPositions_[lane]);
  ops::LatentAttention::addLaneRows(graph, input.tokens, s.tokens,
                                    {.packed = input.laneRows,
                                     .counts = s.laneCounts,
                                     .strided = s.laneLayout,
                                     .positions = s.positions,
                                     .groups = s.groupPositions,
                                     .groupStride = s.rows + 1},
                                    std::span(committed).first(lanes), stride, 1, true);
  // An opened cycle's Engram rows are hashed (openVerify) and staged
  // (finishVerifyReads) by the host.
  if (opened_) return;
  const uint32_t engramLayers = static_cast<uint32_t>(std::popcount(d_.engramLayers));
  EngramHashParams params{.rows = rows,
                          .lane_rows = stride,
                          .layers = engramLayers,
                          .ngram = d_.engramNgram,
                          .heads = d_.engramHeads,
                          .pad = d_.engramPadToken,
                          .first_rows = {}};
  for (uint32_t table = 0; table < engramLayers; ++table) params.first_rows[table] = weights_.engramFirstRows[table];
  ops::Engram::addHash(graph, s.tokens, s.prior, weights_.engramTokenMap, weights_.engramMultipliers,
                       weights_.engramPrimes, weights_.engramOffsets, s.engramIds, params);
  // A decode step stages a few rows a lane, most of them cached, so its
  // host step is short and keeps the GPU awake (Qwen4Steps::addVerifyInput).
  const uint64_t count = uint64_t{engramLayers} * rows * (d_.engramNgram - 1) * d_.engramHeads;
  graph.host(
      [store = weights_.streamedTable, ids = s.engramIds, slots = s.engramSlots, staging = s.engramStaging, count] {
        const uint64_t rowBytes = store->table().rowBytes;
        store->stage({contents<const uint32_t>(ids), count}, {contents<uint8_t>(staging), count * rowBytes},
                     {contents<uint32_t>(slots), count}, SparseRowUse::Decode);
      },
      {}, metal::HostStepGpu::Awake);
}

// A decode step's rows, in the target's layout (addVerifyInput), from the
// embedding of their tokens through every layer, as a prompt chunk's, each
// lane's rows past its count attending nothing and routing no expert; the
// final norm's rows go back to the packed layout, which the head reads.
std::vector<metal::MetalBuffer> DeepSeek41Target::addDecode(metal::CommandGraph &graph,
                                                            const QwenTargetPrefillChunk &chunk,
                                                            const kv::PageStorage &kv, QwenPrefillLayers layers) const {
  const DeepSeek41Layout &layout = weights_.layout;
  const QwenTargetDecodeBuffers &d = *chunk.decode;
  const ops::StepRows &step = d.step;
  ops::requireStepRows(step);
  if (chunk.sequences.size() != step.lanes || chunk.rows != step.rows || kv.layers().size() != sources_.size())
    throw std::invalid_argument("invalid DeepSeek-V4.1 decode step");
  const std::span<const SplashKvLayer> kvLayers = kv.layers();
  const Scratch &s = *verify_;
  const uint32_t lanes = step.lanes, stride = verifyStride(step), rows = lanes * stride;
  const uint32_t engramLayers = static_cast<uint32_t>(std::popcount(d_.engramLayers));
  std::vector<Rows> sequences;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const QwenTargetPrefillSequence &sequence = chunk.sequences[lane];
    const uint32_t committed = static_cast<uint32_t>(sequence.chunk.committed_tokens);
    if (preparedPositions_[lane] != committed)
      throw std::logic_error("a DeepSeek-V4.1 decode lane's inputs were prepared for another position");
    if (!sequence.auxiliaryIn) throw std::invalid_argument("DeepSeek-V4.1 decode lane without its state");
    Rows lane_{.rowBegin = lane * stride,
               .rows = stride,
               .committed = committed,
               .lane = lane,
               .pageTable = onlyPageTable(sequence),
               .stateIn = sequence.auxiliaryIn,
               .verifyRows = s.laneCounts};
    for (uint32_t kind = 0; kind < 2; ++kind)
      lane_.groupPositions[kind] = rowsOf<uint32_t>(s.groupPositions, (lane * 2 + kind) * (s.rows + 1), stride + 1, 1);
    sequences.push_back(lane_);
  }
  // The shared expert takes every plan row. At one or two rows it
  // would switch to column sums. Keep its original width while the
  // lane layout still filters the routed experts to the live prefix.
  const uint32_t planRows = lanes * deepSeek41LaneStride(step);
  const auto plan = operators_.moe(moeShape_, geometry_.moeRouterFormat, planRows, ops::StepKind::Decode);
  // Both norms write only the live prefix. Clear the unused tail once
  // before any layer reads it through the router or shared expert.
  if (!layers.first && rows < planRows)
    ops::RowCopy::add(graph, zeros_, {0, layout.hiddenSize, 0}, chunk.buffers.normalized,
                      {rows, layout.hiddenSize, 0}, planRows - rows, layout.hiddenSize);
  const ops::MoeBuffers ffn{.input = chunk.buffers.normalized,
                            .residual = zeros_,
                            .output = s.ffnOut,
                            .scratch = chunk.buffers.moe,
                            .lanes = lanes,
                            .laneRows = s.laneLayout,
                            .liveRows = stepKernels_ ? rows : 0,
                            .arrivals = chunk.buffers.linearScratch.counters,
                            .fixed = fixesShapes(stepKernels_, rows) ? s.fixed.get() : nullptr};
  const ops::LinearScratch &linear = chunk.buffers.linearScratch;
  const metal::MetalBuffer arrivals =
      ops::MatrixNorms::clearedArrivals(backend_, s.arrivals, verify_->commands++);
  const metal::MetalBuffer hidden = chunk.buffers.hidden[1];
  const bool fused = fusesStreams(s, rows);
  const bool ahead = stepKernels_ && ops::ManifoldHyperConnection::loadsAhead(mhc_);
  const metal::MetalBuffer afterAttention = fused ? otherStreams(s, rows) : s.streams;
  if (!layers.first) {
    addEmbedding(graph, s.tokens, hidden, rows, ops::StepKind::Decode);
    if (fused && mixesAhead(0))
      ops::ManifoldHyperConnection::addInitAndMix(graph, hidden, weights_.layers[0].attentionMix.fn, s.streams,
                                                  s.mixChunks, mhc_, rows);
    else
      ops::ManifoldHyperConnection::addInit(graph, hidden, s.streams, mhc_, rows);
  }
  for (uint32_t index = layers.first; index < layers.end; ++index) {
    const DeepSeek41LayerWeights &layer = weights_.layers[index];
    if (layer.engram)
      addEngram(graph, s, linear, true, index, rows, engramLayers * rows * (d_.engramNgram - 1) * d_.engramHeads,
                planRows);
    if (const auto slot = geometry_.captureSlot(index))
      addStreamCapture(graph, s.streams, *slot, d.capturedTargetHidden, 0, rows);
    addAttention(graph, s, linear, true, index, sequences, rows, chunk.buffers.normalized,
                 index ? s.ffnMixes : firstMixes_, kvLayers, rows == planRows ? 0 : planRows, arrivals);
    // Where the passes are fused, the attention's ended this mix and made this input.
    if (!fused && ahead) {
      ops::ManifoldHyperConnection::addMixAndPreNormAhead(graph, s.streams, layer.ffnMix.fn, layer.ffnMix.scale,
                                                          layer.ffnMix.base, s.mixChunks, s.ffnMixes, s.attentionMixes,
                                                          layer.ffnNorm.buffer, chunk.buffers.normalized, mhc_, rows);
    } else if (!fused) {
      ops::ManifoldHyperConnection::addMix(graph, s.streams, layer.ffnMix.fn, layer.ffnMix.scale, layer.ffnMix.base,
                                           s.mixChunks, s.ffnMixes, mhc_, rows);
      ops::ManifoldHyperConnection::addPreNorm(graph, s.streams, s.attentionMixes, layer.ffnNorm.buffer,
                                               chunk.buffers.normalized, mhc_, rows);
    }
    ops::MoE::addRouting(graph, ffn, layer.ffn, plan);
    if (layer.ffn.stream) {
      const ops::MoeLoadPart part{&ffn, &plan};
      const std::function<void()> beside = [&] { ops::MoE::addResident(graph, ffn, layer.ffn, plan); };
      layer.ffn.stream->addLoad(graph, std::span(&part, 1), layer.ffn.streamBlock, std::span(&beside, 1));
    }
    if (!fused) {
      ops::MoE::addRouted(graph, ffn, layer.ffn, plan);
      ops::ManifoldHyperConnection::addPost(graph, s.streams, s.ffnOut, s.ffnMixes, mhc_, rows);
      continue;
    }
    ops::MoE::addExpertOutputs(graph, ffn, layer.ffn, plan);
    const ops::MoeCombine combine{ffn.scratch.expertOutput, ffn.scratch.routeRows,
                                  ffn.scratch.routingWeights, ffn.residual,
                                  {plan.rows(), layout.hiddenSize, moeShape_.routesPerToken(), 1u}};
    if (mixesAhead(index + 1)) {
      const DeepSeek41LayerWeights &after = weights_.layers[index + 1];
      ops::ManifoldHyperConnection::addCombinePostMixAndInput(
          graph, afterAttention, combine, s.ffnMixes, after.attentionMix.fn, s.streams, s.mixChunks,
          {after.attentionMix.scale, after.attentionMix.base, s.attentionMixes, after.attentionNorm.buffer,
           chunk.buffers.normalized, s.inputs, s.inputCounts},
          mhc_, rows, ffn.fixed);
    } else {
      ops::ManifoldHyperConnection::addCombineAndPost(graph, afterAttention, combine, s.ffnMixes, s.streams, mhc_,
                                                      rows);
    }
  }
  if (layers.end != layout.layers) return {};
  const auto finalNorm = ahead ?
      ops::ManifoldHyperConnection::addPreNormAhead : ops::ManifoldHyperConnection::addPreNorm;
  finalNorm(graph, s.streams, s.ffnMixes, weights_.finalNorm.buffer, hidden, mhc_, rows);
  std::array<uint32_t, kLanes> committed{};
  // A step of one row has it at row 0 in either layout: the head takes its
  // final norm where it is, with no row to scatter.
  const bool single = stepKernels_ && lanes == 1 && rows == 1;
  if (!single)
    ops::LatentAttention::addLaneRows(graph, hidden, d.finalHidden, {.packed = chunk.buffers.laneRows},
                                      std::span(committed).first(lanes), stride, layout.hiddenSize / 2, false);
  // The head computes each row as the plan of the lanes' rows does, as the
  // layers did, whatever rows the packed layout holds.
  const metal::MetalBuffer &normed = single ? hidden : d.finalHidden;
  operators_.linear().addProjection(graph, normed, weights_.logitsProjection, d.logits, step.rows, linear, planRows);
  return {normed};
}

void DeepSeek41Target::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const {
  project(graph, std::move(hidden), vocabularyProjection(), std::move(logits), rows, scratch);
}

void DeepSeek41Target::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                      const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  const Scratch &s = *verify_;
  const uint32_t window = weights_.layout.slidingWindow, stride = verifyStride(step);
  if (!stepKernels_) {
    // Each lane's retained rows are the path its acceptance wrote, a chain's first rows
    // (QwenTargetCommitBuffers::retainedRows).
    for (uint32_t lane = 0; lane < step.lanes; ++lane) {
      const uint32_t committed = static_cast<uint32_t>(preparedPositions_[lane]);
      for (uint32_t layer = 0; layer < weights_.layout.layers; ++layer)
        ops::LatentAttention::addRingUpdate(
            graph, ring(buffers.auxiliaryIn[lane], layer),
            rowsOf<uint16_t>(s.layerLatents, layer * s.rows + lane * stride, stride, kLatent),
            ring(buffers.auxiliaryOut[lane], layer), buffers.retainedRows, committed, stride, window, lane);
      for (uint32_t source = 0; source < sources_.size(); ++source) {
        if (ratioOf(source) == 1) continue;
        const uint32_t paired = pairedOf_[source];
        const uint64_t laneBytes = uint64_t{kVerifyRows + 1} * kLatent * sizeof(float);
        const uint64_t at = (uint64_t{paired} * geometry_.lanes + lane) * laneBytes;
        ops::LatentAttention::addOpenCommit(graph, backend_.view(s.sourceKv, at, laneBytes),
                                            backend_.view(s.sourceGate, at, laneBytes),
                                            openGroup(buffers.auxiliaryOut[lane], paired), buffers.retainedRows,
                                            committed, kLatent, lane);
      }
    }
    return;
  }
  // Every ring and open group of a lane in one dispatch, of the rings only
  // the rows the state it writes lacks. A step of one row always retains
  // it, so its commit reads nothing acceptance wrote.
  const bool single = step.lanes == 1 && step.rows == 1;
  const auto paired = static_cast<uint32_t>(std::popcount(d_.compressorLayers & d_.pairedLayers));
  for (uint32_t lane = 0; lane < step.lanes; ++lane) {
    const uint32_t projections = lane * (kVerifyRows + 1);
    ops::StepEnd::addStateCommit(
        graph, {.stateIn = buffers.auxiliaryIn[lane],
                .stateOut = buffers.auxiliaryOut[lane],
                .latents = fromRow(s.layerLatents, lane * stride, kLatent, sizeof(uint16_t)),
                .layerRows = s.rows,
                .kv = paired ? fromRow(s.sourceKv, projections, kLatent, sizeof(float)) : metal::MetalBuffer{},
                .gate = paired ? fromRow(s.sourceGate, projections, kLatent, sizeof(float)) : metal::MetalBuffer{},
                .sourceRows = geometry_.lanes * (kVerifyRows + 1),
                .layers = weights_.layout.layers,
                .sources = paired,
                .ring = window,
                .committed = static_cast<uint32_t>(preparedPositions_[lane]),
                .rows = single ? 1 : stride,
                .retained = single ? metal::MetalBuffer{} : buffers.retainedRows,
                .lane = lane,
                .behind = buffers.behindRows[lane]});
  }
}

QwenTargetGeometry qwenTargetGeometry(const DeepSeek41Weights &weights, std::span<const uint32_t> captureLayers) {
  QwenTargetGeometry geometry(weights.layout, captureLayers);
  geometry.kvLayout = weights.layout.kvLayout();
  geometry.stateLayout = weights.layout.gdnStateLayout();
  std::vector<const ops::BlockMoeWeights *> moeBlocks;
  for (const DeepSeek41LayerWeights &layer : weights.layers) {
    for (const ops::Projection *projection : {&layer.queryA, &layer.queryB, &layer.kv, &layer.outputB})
      geometry.include(*projection);
    for (const ops::Projection &group : layer.outputA) geometry.include(group);
    if (layer.engram) geometry.include(layer.engram->kv);
    moeBlocks.push_back(&layer.ffn);
  }
  geometry.finish(moeBlocks, weights.logitsProjection);
  return geometry;
}

std::unique_ptr<QwenTarget> makeQwenTarget(const DeepSeek41Weights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<DeepSeek41Target>(weights, geometry, backend, operators, prefillChunks);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const DeepSeek41Layout &layout, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t tableRowBytes) {
  const DeepSeek41Dimensions &d = layout.deepseek;
  return DeepSeek41Target::scratchBytes(layout, {layout.hiddenSize, d.sinkhornIterations, d.hcEpsilon, d.normEpsilon},
                                        geometry.lanes, prefillChunks, tableRowBytes);
}

// A step stages the Engram rows of its rows, every Engram layer's at once
// (each Engram layer reads (n-gram - 1) * heads rows of a token), and the
// read-ahead of the next prefill command, a group's chunks at most, may have
// them queued or in flight beside a chunk's more.
SparseRowStoreOptions streamedTableRows(const DeepSeek41Layout &layout) {
  const DeepSeek41Dimensions &d = layout.deepseek;
  const uint32_t stageRows = ExecutionLimits::prefillTokenBudget * static_cast<uint32_t>(std::popcount(d.engramLayers)) *
                             (d.engramNgram - 1) * d.engramHeads;
  return {.prefetchRows = (kPrefillGroupChunks + 1) * stageRows, .stageRows = stageRows};
}

} // namespace splash::model
