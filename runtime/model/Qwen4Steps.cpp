#include "model/Qwen4Steps.hpp"

#include "Checked.hpp"
#include "metal/abi/BlockIndexer.h"
#include "metal/abi/NgramEmbedding.h"
#include "model/Qwen4Exp.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/NgramEmbedding.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace splash::model {
namespace {

constexpr uint32_t kLanes = ExecutionLimits::maximumBatchWidth;
constexpr uint32_t kChunkRows = ExecutionLimits::prefillTokenBudget;
// A row scores every block of the context, so a chunk is scored in batches of this many rows at the native window.
constexpr uint32_t kPrefillScoreRows = 256;
constexpr uint32_t kIndexWidth = BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION;

// The blocks whose last row is one of `rows` rows from `position`.
constexpr uint32_t blockCount(uint64_t position, uint32_t rows) noexcept {
  return static_cast<uint32_t>((position + rows) / BLOCK_INDEXER_BLOCK - position / BLOCK_INDEXER_BLOCK);
}
// Each sequence may complete one block more than its rows hold whole.
constexpr uint64_t chunkBlockBytes(const QwenTargetGeometry &g) noexcept {
  return (kChunkRows / BLOCK_INDEXER_BLOCK + g.lanes) * sizeof(BlockIndexerBlock);
}
constexpr uint32_t kBlockRows = ExecutionLimits::targetVerifyRows;
constexpr uint64_t kLaneBlockBytes =
    (kBlockRows + BLOCK_INDEXER_BLOCK - 1) / BLOCK_INDEXER_BLOCK * sizeof(BlockIndexerBlock);

// The words of a row's block bitmap: one bit per block that a verify at the window's last position can reach, plus
// those that the select writes past them (BLOCK_INDEXER_TILE_SLACK).
constexpr uint32_t maskWords(uint32_t contextTokens) {
  return ((contextTokens + SPLASH_SPECULATIVE_SCRATCH_TOKENS) / BLOCK_INDEXER_BLOCK + 1 + BLOCK_INDEXER_TILE_SLACK +
          31) /
         32;
}
uint32_t maskWords(const QwenTargetGeometry &g) { return maskWords(g.contextTokens()); }
uint32_t scoreStride(const QwenTargetGeometry &g) { return maskWords(g) * 32; }
uint32_t decodeScoreStride(const QwenTargetGeometry &g) {
  return g.contextTokens() > BLOCK_INDEXER_SBOX_THRESHOLD_BLOCKS * BLOCK_INDEXER_BLOCK
             ? std::min(scoreStride(g), BLOCK_INDEXER_DECODE_MAX_SCORE_STRIDE)
             : scoreStride(g);
}
// A prefill's score scratch: at least half a batch at the window's end, and at least one full
// BLOCK_INDEXER_PREFILL_ROWS tile (plus byCodes headroom) past 1M. PLE's rows, 4 streams wide, lie over it too.
uint64_t prefillScoreBytes(const QwenTargetGeometry &g) {
  const uint32_t stride = scoreStride(g);
  const uint64_t rows = stride > 262'432 ? BLOCK_INDEXER_PREFILL_ROWS : kPrefillScoreRows / 2;
  const uint64_t byCodesMin =
      ops::BlockIndexer::codeBytes(kChunkRows, stride) +
      bytesFor<uint16_t>(uint64_t{BLOCK_INDEXER_PREFILL_ROWS} * stride);
  return std::max({bytesFor<float>(rows * stride), byCodesMin,
                   4 * bytesFor<uint16_t>(uint64_t{kChunkRows} * g.streamWidth())});
}

// The block lists are sized as lists of four rows.
static_assert(kv::attentionListStride(512) >= 2 * kv::attentionListStride(512, kv::kAttentionPairRows),
              "two lists of a pair of rows take no more entries");
uint32_t listStride(const QwenTargetGeometry &g) { return kv::attentionListStride(g.indexerTopBlocks); }

// The tokens before a lane's verify rows that their n-grams reach.
uint32_t priorCount(const QwenTargetGeometry &g) { return g.pleNgram - 1; }

// A scratch tensor's bytes. `carried`: each chunk of a prefill group holds its own, as it is read after the group's
// expert load or written by the CPU before the command runs. `transient`: QwenTargetScratchBytes::transient.
struct Tensor final {
  metal::MetalBuffer Qwen4Scratch::*field;
  uint64_t rowBytes;
  uint64_t fixedBytes;
  bool carried;
  bool transient = false;
};

// A decode step keeps every layer's raw keys for its commit; a prefill chunk's are read within the layer.
uint64_t keyRowBytes(bool decode) { return decode ? 0 : bytesFor<uint16_t>(BLOCK_INDEXER_DIMENSION); }
uint64_t keyFixedBytes(const QwenTargetGeometry &g, bool decode) {
  return decode ? bytesFor<uint16_t>(uint64_t{g.attentionLayerCount()} * g.stepRows() * BLOCK_INDEXER_DIMENSION) : 0;
}

// `pleRowBytes` is zero for a table in memory. A looped layout's tensors come last, so that the others do not move.
std::vector<Tensor> tensors(const QwenTargetGeometry &g, uint64_t pleRowBytes, bool decode, bool looped) {
  const bool own = !decode && g.joinsExperts();
  const bool transient = !decode;
  const uint64_t stream = bytesFor<uint16_t>(g.streamWidth());
  const uint64_t scores =
      decode ? bytesFor<float>(uint64_t{g.stepRows()} * decodeScoreStride(g)) : prefillScoreBytes(g);
  const uint64_t ple = bytesFor<uint16_t>(g.pleWidth()), pleValue = bytesFor<uint16_t>(g.hiddenSize);
  std::vector<Tensor> result{
      {&Qwen4Scratch::streams, g.streamRowBytes(), 0, true},
      {&Qwen4Scratch::low, bytesFor<uint16_t>(g.hyperRank), 0, false},
      {&Qwen4Scratch::weights, bytesFor<float>(g.hyperConnections), 0, own},
      {&Qwen4Scratch::ffnWeights, bytesFor<float>(g.hyperConnections), 0, true},
      {&Qwen4Scratch::normPartials, 0, ops::HyperNormScratch::kPartialsBytes, false},
      {&Qwen4Scratch::normCounters, 0, ops::HyperNormScratch::kCountersBytes, false},
      {&Qwen4Scratch::branch, bytesFor<uint16_t>(g.hiddenSize), 0, own},
      {&Qwen4Scratch::ffnBranch, bytesFor<uint16_t>(g.hiddenSize), 0, own},
      {&Qwen4Scratch::pleIndices, bytesFor<uint32_t>(g.pleHeads()), 0, true},
      {&Qwen4Scratch::indexerQuery, bytesFor<float>(kIndexWidth), 0, false, transient},
      {&Qwen4Scratch::indexerKey, bytesFor<float>(BLOCK_INDEXER_DIMENSION), 0, false, transient},
      {&Qwen4Scratch::qsaQueries, bytesFor<uint16_t>(kIndexWidth), 0, false, transient},
      {&Qwen4Scratch::qsaKeys, keyRowBytes(decode), keyFixedBytes(g, decode), false, transient},
      // In a prefill the residual mix and the PLE rows reuse the scores' and the bitmaps' memory.
      {&Qwen4Scratch::qsaScores, 0, scores, false, transient},
      {&Qwen4Scratch::qsaMask, std::max(bytesFor<uint32_t>(maskWords(g)), decode ? 0 : ple + pleValue), 0, false,
       transient},
      // Rows fill whole tiles but for the last tile of each sequence, of which there is at most one a lane.
      {&Qwen4Scratch::qsaLists,
       bytesFor<uint32_t>((listStride(g) + kv::kAttentionListRows - 1) / kv::kAttentionListRows),
       bytesFor<uint32_t>(uint64_t{g.lanes} * SPLASH_SPARSE_PARTS * listStride(g)), false},
      {&Qwen4Scratch::qsaListCounts, bytesFor<uint32_t>(1), bytesFor<uint32_t>(g.lanes), false},
  };
  if (decode) {
    result.push_back({&Qwen4Scratch::pleRows, ple, 0, false});
    result.push_back({&Qwen4Scratch::pleValue, pleValue, 0, false});
    result.push_back({&Qwen4Scratch::normalized, stream, 0, false});
    result.push_back({&Qwen4Scratch::gate, stream, 0, false});
    result.push_back({&Qwen4Scratch::pleGated, bytesFor<float>(g.streamWidth()), 0, false});
    result.push_back({&Qwen4Scratch::pleConvolution, stream, 0, false});
    result.push_back({&Qwen4Scratch::qsaBlockKeys, 0, keyFixedBytes(g, true), false});
    result.push_back({&Qwen4Scratch::qsaRowMasks, bytesFor<uint32_t>(1), 0, false});
    if (g.shardedSelection && ops::BlockIndexer::shardsSelection(g.contextTokens()))
      result.push_back({&Qwen4Scratch::qsaSelectScratch, ops::BlockIndexer::selectScratchRowBytes(), 0, false});
    if (g.contextTokens() > BLOCK_INDEXER_SBOX_THRESHOLD_BLOCKS * BLOCK_INDEXER_BLOCK)
      result.push_back({&Qwen4Scratch::qsaSboxList, 0,
                        bytesFor<uint32_t>(uint64_t{g.lanes} * BLOCK_INDEXER_SBOX_LIST_STRIDE), false});
  }
  if (pleRowBytes) {
    result.push_back({&Qwen4Scratch::pleSlots, bytesFor<uint32_t>(g.pleHeads()), 0, own});
    result.push_back({&Qwen4Scratch::pleStaging, uint64_t{g.pleHeads()} * pleRowBytes, 0, own});
    if (!decode) {
      result.push_back({&Qwen4Scratch::leadRows, 0, bytesFor<SplashLaneRows>(2), false});
      result.push_back({&Qwen4Scratch::leadState, 0, g.stateLayout.groupCellBytes(), false});
    }
  }
  if (g.sharedExpertLora) {
    const uint64_t width = uint64_t{g.sharedExpertSlices} * g.expertIntermediateSize;
    result.push_back({&Qwen4Scratch::zeros, bytesFor<uint16_t>(g.hiddenSize), 0, false});
    result.push_back({&Qwen4Scratch::sharedGate, bytesFor<uint16_t>(width), 0, false});
    result.push_back({&Qwen4Scratch::sharedInter, bytesFor<uint16_t>(width), 0, false});
  }
  if (looped) {
    result.push_back({&Qwen4Scratch::loopAnchor, g.streamRowBytes(), 0, true});
    result.push_back({&Qwen4Scratch::loopExit, g.streamRowBytes(), 0, true});
    result.push_back({&Qwen4Scratch::loopInput, bytesFor<uint16_t>(2 * g.streamWidth()), 0, false});
    result.push_back({&Qwen4Scratch::loopDelta, bytesFor<float>(g.streamWidth()), 0, false});
  }
  return result;
}

uint64_t bytesOf(const Tensor &tensor, uint64_t rows) noexcept { return tensor.rowBytes * rows + tensor.fixedBytes; }

struct Layout final {
  uint64_t prefillBlocks = 0;
  uint64_t prefillBytes = 0;
  uint64_t prefillTransient = 0;
  uint64_t decodeBlocks = 0;
  uint64_t decodePrior = 0;
  uint64_t decodeBytes = 0;
};

Layout layout(const QwenTargetGeometry &g, uint64_t pleRowBytes, uint32_t chunks, bool looped) {
  Layout result;
  for (const Tensor &tensor : tensors(g, pleRowBytes, false, looped))
    (tensor.transient ? result.prefillTransient : result.prefillBlocks) +=
        alignUp(bytesOf(tensor, kChunkRows)) * (tensor.carried ? chunks : 1);
  result.prefillBytes = result.prefillBlocks + alignUp(chunkBlockBytes(g)) * chunks;
  for (const Tensor &tensor : tensors(g, pleRowBytes, true, looped))
    result.decodeBlocks += alignUp(bytesOf(tensor, g.stepStorageRows()));
  result.decodePrior = result.decodeBlocks + alignUp(g.lanes * kLaneBlockBytes);
  result.decodeBytes = result.decodePrior + alignUp(bytesFor<uint32_t>(g.lanes * priorCount(g)));
  return result;
}

template <class T> T *contents(const metal::MetalBuffer &buffer) {
  if (!buffer.contents()) throw std::logic_error("Qwen4's step scratch is not CPU-visible");
  return static_cast<T *>(buffer.contents());
}

// Records every block whose last row is one of `rows` rows from `position`.
void writeBlocks(uint64_t position, uint32_t rows, const QwenTargetRequest &request, BlockIndexerBlock *out) {
  for (uint64_t last = position; last < position + rows; ++last) {
    if (last % BLOCK_INDEXER_BLOCK != BLOCK_INDEXER_BLOCK - 1) continue;
    const uint64_t first = last + 1 - BLOCK_INDEXER_BLOCK;
    const std::array<uint32_t, 3> rope = request.rotary(first);
    *out++ = {static_cast<uint32_t>(first), {rope[0], rope[1], rope[2]}};
  }
}

// Zero for a table in memory.
uint64_t pleRowBytes(const Qwen4ExpWeights &weights) {
  return weights.streamedTable ? weights.streamedTable->table().rowBytes : 0;
}

} // namespace

Qwen4Steps::Qwen4Steps(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                       metal::MetalBackend &backend, uint32_t prefillChunks)
    : weights_(weights), geometry_(geometry), backend_(backend), prefillChunks_(prefillChunks),
      pleRowBytes_(pleRowBytes(weights)), looped_(weights.layout.looped()) {
  if (!prefillChunks_ || geometry_.pleNgram < 2 || geometry_.pleNgram > NGRAM_EMBEDDING_MAXIMUM_NGRAM)
    throw std::invalid_argument("invalid Qwen4 step geometry");
  const Layout bytes = layout(geometry_, pleRowBytes_, prefillChunks_, looped_);
  prefill_ = backend_.allocateBuffer(bytes.prefillBytes, metal::BufferStorage::Shared, "qwen4-prefill-scratch");
  decode_ = backend_.allocateBuffer(bytes.decodeBytes, metal::BufferStorage::Shared, "qwen4-decode-scratch");
  prefillBlocksOffset_ = bytes.prefillBlocks;
  decodeBlocksOffset_ = bytes.decodeBlocks;
  decodePriorOffset_ = bytes.decodePrior;
  uint64_t cursor = 0, transient = 0;
  for (const Tensor &tensor : tensors(geometry_, pleRowBytes_, false, looped_)) {
    uint64_t &at = tensor.transient ? transient : cursor;
    prefillTensors_.push_back(
        {tensor.field, tensor.rowBytes, tensor.fixedBytes, tensor.carried, at, tensor.transient});
    at += alignUp(bytesOf(tensor, kChunkRows)) * (tensor.carried ? prefillChunks_ : 1);
  }
  cursor = 0;
  for (const Tensor &tensor : tensors(geometry_, pleRowBytes_, true, looped_)) {
    decodeTensors_.push_back({tensor.field, tensor.rowBytes, tensor.fixedBytes, tensor.carried, cursor});
    cursor += alignUp(bytesOf(tensor, geometry_.stepStorageRows()));
  }
  writeConstants();
}

std::vector<metal::MetalBuffer> Qwen4Steps::buffers() const { return {prefill_, decode_}; }

void Qwen4Steps::writeConstants() const {
  // An adapted shared expert adds its output to `zeros`, and the mix norms count from zero.
  for (const Qwen4Scratch &scratch : {prefillScratch(0), verifyScratch(geometry_.stepStorageRows())})
    for (const metal::MetalBuffer &zeros : {scratch.zeros, scratch.normCounters})
      if (zeros) std::memset(zeros.contents(), 0, zeros.sizeBytes());
}

QwenTargetScratchBytes Qwen4Steps::scratchBytes(const QwenTargetGeometry &geometry, uint64_t tableRowBytes,
                                                uint32_t prefillChunks, bool looped) {
  const Layout bytes = layout(geometry, tableRowBytes, prefillChunks, looped);
  return {bytes.prefillBytes, bytes.decodeBytes, bytes.prefillTransient};
}

QwenTargetScratchBytes Qwen4Steps::allocatedBytes() const noexcept {
  return {prefill_.sizeBytes(), decode_.sizeBytes()};
}

Qwen4Scratch Qwen4Steps::prefillScratch(uint32_t index, const metal::MetalBuffer &transient, uint32_t end) const {
  if (index >= prefillChunks_) throw std::out_of_range("Qwen4 prefill chunk");
  const uint32_t words = maskWords(end);
  Qwen4Scratch scratch{.scoreRows = static_cast<uint32_t>(std::min<uint64_t>(
                           kPrefillScoreRows, prefillScoreBytes(geometry_) / bytesFor<float>(uint64_t{words} * 32) /
                                                  BLOCK_INDEXER_PREFILL_ROWS * BLOCK_INDEXER_PREFILL_ROWS)),
                       .maskWords = words,
                       .listStride = listStride(geometry_)};
  for (const Placed &tensor : prefillTensors_) {
    if (tensor.transient && !transient) continue;
    const uint64_t bytes = tensor.rowBytes * kChunkRows + tensor.fixedBytes;
    const uint64_t each = alignUp(bytes), first = tensor.carried ? index * each : 0;
    scratch.*tensor.field = backend_.view(tensor.transient ? transient : prefill_, tensor.offset + first,
                                          tensor.carried ? (prefillChunks_ - index - 1) * each + bytes : bytes);
  }
  if (!transient) return scratch;
  // Over the QSA scores and bitmaps, live only between mixes; a verify keeps its convolution until its commit.
  const uint64_t bytes = bytesFor<uint16_t>(uint64_t{kChunkRows} * geometry_.streamWidth());
  scratch.normalized = backend_.view(scratch.qsaScores, 0, bytes);
  scratch.gate = backend_.view(scratch.qsaScores, bytes, bytes);
  scratch.pleConvolution = scratch.normalized;
  scratch.pleGated = backend_.view(scratch.qsaScores, 2 * bytes, 2 * bytes);
  const uint64_t rows = bytesFor<uint16_t>(uint64_t{kChunkRows} * geometry_.pleWidth());
  scratch.pleRows = backend_.view(scratch.qsaMask, 0, rows);
  scratch.pleValue =
      backend_.view(scratch.qsaMask, rows, bytesFor<uint16_t>(uint64_t{kChunkRows} * geometry_.hiddenSize));
  return scratch;
}

uint32_t Qwen4Steps::completedBlocks(const QwenTargetPrefillSequence &sequence) noexcept {
  return blockCount(sequence.chunk.committed_tokens, sequence.rows);
}

Qwen4Scratch Qwen4Steps::rowsFrom(Qwen4Scratch scratch, uint32_t row) const {
  for (const Placed &tensor : prefillTensors_) {
    if (tensor.transient || !tensor.rowBytes) continue;
    metal::MetalBuffer &view = scratch.*tensor.field;
    view = backend_.view(view, row * tensor.rowBytes, view.sizeBytes() - row * tensor.rowBytes);
  }
  return scratch;
}

std::vector<Qwen4Blocks> Qwen4Steps::prefillBlocks(uint32_t index, const QwenTargetPrefillChunk &chunk) const {
  if (index >= prefillChunks_) throw std::out_of_range("Qwen4 prefill chunk");
  const metal::MetalBuffer records =
      backend_.view(prefill_, prefillBlocksOffset_ + index * alignUp(chunkBlockBytes(geometry_)),
                    chunkBlockBytes(geometry_));
  std::vector<Qwen4Blocks> blocks;
  uint64_t written = 0;
  for (const QwenTargetPrefillSequence &sequence : chunk.sequences) {
    const uint32_t count = completedBlocks(sequence);
    const uint64_t bytes = count * sizeof(BlockIndexerBlock);
    if (sequence.request.tokens.size() < uint64_t{sequence.chunk.committed_tokens} + sequence.rows ||
        uint64_t{sequence.rowBegin} + sequence.rows > chunk.rows || written + bytes > chunkBlockBytes(geometry_))
      throw std::invalid_argument("invalid Qwen4 prefill sequence");
    blocks.push_back(count ? Qwen4Blocks{backend_.view(records, written, bytes), count} : Qwen4Blocks{});
    written += bytes;
  }
  return blocks;
}

std::vector<Qwen4Blocks> Qwen4Steps::preparePrefill(uint32_t index, const QwenTargetPrefillChunk &chunk) {
  const Qwen4Scratch scratch = prefillScratch(index);
  auto *indices = contents<uint32_t>(scratch.pleIndices);
  std::vector<Qwen4Blocks> blocks = prefillBlocks(index, chunk);
  for (size_t at = 0; at < chunk.sequences.size(); ++at) {
    const QwenTargetPrefillSequence &sequence = chunk.sequences[at];
    const uint64_t position = sequence.chunk.committed_tokens;
    qwen4PleRows(weights_, position, sequence.request.tokens.subspan(position, sequence.rows), sequence.request.tokens,
                 indices + uint64_t{sequence.rowBegin} * geometry_.pleHeads());
    if (blocks[at].count)
      writeBlocks(position, sequence.rows, sequence.request, contents<BlockIndexerBlock>(blocks[at].records));
  }
  return blocks;
}

void Qwen4Steps::addPrefillStage(metal::CommandGraph &graph, std::vector<std::pair<Qwen4Scratch, uint32_t>> chunks,
                                 std::vector<uint32_t> ahead) const {
  if (!weights_.streamedTable) return;
  std::vector<metal::MetalBuffer> writes;
  for (const auto &[scratch, count] : chunks) writes.insert(writes.end(), {scratch.pleSlots, scratch.pleStaging});
  // Idle: the step is as long as its reads, and the GPU must not spin through it. The read-ahead may run after its
  // command was given up, so it holds its own ids.
  graph.hostBeside([store = weights_.streamedTable, rowBytes = pleRowBytes_, chunks = std::move(chunks)] {
    for (const auto &[scratch, count] : chunks) stage(*store, rowBytes, scratch, count, true);
  }, metal::HostStepGpu::Idle, std::move(writes),
                   [store = weights_.streamedTable, ahead = std::move(ahead)] { store->prefetch(ahead); });
}

std::vector<uint32_t> Qwen4Steps::readAhead(std::span<const QwenTargetPrefillChunk> chunks) const {
  std::vector<uint32_t> ahead;
  if (!weights_.streamedTable) return ahead;
  std::array<const QwenTargetPrefillSequence *, kLanes> last{};
  for (const QwenTargetPrefillChunk &chunk : chunks)
    for (const QwenTargetPrefillSequence &sequence : chunk.sequences) {
      if (sequence.lane >= geometry_.lanes) throw std::invalid_argument("invalid Qwen4 prefill lane");
      last[sequence.lane] = &sequence;
    }
  for (const QwenTargetPrefillSequence *sequence : last)
    if (sequence)
      addPromptRows(ahead, sequence->request.tokens, sequence->chunk.committed_tokens + sequence->rows,
                    geometry_.commandRows - ahead.size() / geometry_.pleHeads());
  return ahead;
}

uint64_t Qwen4Steps::tokensAhead() const {
  return weights_.streamedTable->prefetchRows() / geometry_.pleHeads() - geometry_.commandRows;
}

void Qwen4Steps::start(std::span<const uint32_t> prompt, uint32_t from) {
  std::vector<uint32_t> rows;
  addPromptRows(rows, prompt, from, kChunkRows);
  weights_.streamedTable->prefetch(rows, true);
}

double Qwen4Steps::milliseconds(std::span<const uint32_t> prompt, uint32_t from) {
  const uint32_t headsReadTogether = weights_.layout.pleHeadsPerNgram;
  std::vector<uint32_t> rows;
  addPromptRows(rows, prompt, from, kChunkRows);
  const size_t grams = rows.size() / headsReadTogether;
  for (size_t gram = 0; gram < grams; ++gram) rows[gram] = rows[gram * headsReadTogether];
  return headsReadTogether * weights_.streamedTable->readMilliseconds(std::span(rows).first(grams));
}

void Qwen4Steps::addPromptRows(std::vector<uint32_t> &rows, std::span<const uint32_t> prompt, uint64_t from,
                               uint64_t count) const {
  const uint64_t end = std::min<uint64_t>(prompt.size(), from + count);
  if (from >= end) return;
  const size_t base = rows.size();
  rows.resize(base + (end - from) * geometry_.pleHeads());
  qwen4PleRows(weights_, from, prompt.subspan(from, end - from), prompt, rows.data() + base);
}

Qwen4Scratch Qwen4Steps::verifyScratch(uint32_t rows) const {
  if (!rows || rows > geometry_.stepStorageRows()) throw std::out_of_range("Qwen4 verify rows");
  Qwen4Scratch scratch{.scoreRows = geometry_.stepRows(),
                       .maskWords = maskWords(geometry_),
                       .listStride = listStride(geometry_),
                       .keyLayerRows = geometry_.stepRows(),
                       .decodeScoreStride = decodeScoreStride(geometry_)};
  for (const Placed &tensor : decodeTensors_)
    scratch.*tensor.field = backend_.view(decode_, tensor.offset, tensor.rowBytes * rows + tensor.fixedBytes);
  return scratch;
}

void Qwen4Steps::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                                   std::span<const uint32_t> path) {
  if (lane >= geometry_.lanes) throw std::invalid_argument("invalid Qwen4 verify lane");
  if (request.tokens.size() < position)
    throw std::logic_error("Qwen4 verify history is shorter than its position");
  // The rows of the path as the GPU will hash them.
  if (!lane) pathRows_.clear();
  if (!path.empty() && weights_.streamedTable) {
    const size_t at = pathRows_.size();
    pathRows_.resize(at + path.size() * geometry_.pleHeads());
    qwen4PleRows(weights_, position, path, request.tokens, pathRows_.data() + at);
  }
  const uint32_t prior = priorCount(geometry_);
  uint32_t *before = contents<uint32_t>(priorTokens()) + lane * prior;
  for (uint32_t back = 1; back <= prior; ++back)
    before[back - 1] = position >= back ? request.tokens[position - back] : NGRAM_EMBEDDING_NONE;
  preparedPositions_[lane] = position;
  if (blockCount(position, kBlockRows))
    writeBlocks(position, kBlockRows, request,
                contents<BlockIndexerBlock>(backend_.view(decode_, decodeBlocksOffset_ + lane * kLaneBlockBytes,
                                                          kLaneBlockBytes)));
}

// Called while the draft runs, which outlasts these reads. A read ahead is only a hint.
void Qwen4Steps::startVerifyReads() {
  if (!pathRows_.empty() && weights_.streamedTable) weights_.streamedTable->prefetch(pathRows_);
  pathRows_.clear();
}

Qwen4LaneBlocks Qwen4Steps::verifyBlocks(std::span<const uint32_t> positions) const {
  if (positions.empty() || positions.size() > geometry_.lanes)
    throw std::invalid_argument("invalid Qwen4 lanes");
  Qwen4LaneBlocks blocks{.records = backend_.view(decode_, decodeBlocksOffset_, geometry_.lanes * kLaneBlockBytes),
                         .counts = {},
                         .laneRecords = kLaneBlockBytes / sizeof(BlockIndexerBlock)};
  for (uint32_t lane = 0; lane < positions.size(); ++lane) {
    if (preparedPositions_[lane] != positions[lane])
      throw std::logic_error("a Qwen4 verify lane's inputs were prepared for another position");
    blocks.counts[lane] = blockCount(positions[lane], kBlockRows);
  }
  return blocks;
}

std::array<uint32_t, ExecutionLimits::maximumBatchWidth> Qwen4Steps::verifyPositions(uint32_t lanes) const {
  if (!lanes || lanes > geometry_.lanes) throw std::invalid_argument("invalid Qwen4 lanes");
  std::array<uint32_t, kLanes> positions{};
  for (uint32_t lane = 0; lane < lanes; ++lane) positions[lane] = static_cast<uint32_t>(preparedPositions_[lane]);
  return positions;
}

metal::MetalBuffer Qwen4Steps::qsaPending(const metal::MetalBuffer &auxiliary, uint32_t layer) const {
  if (layer >= geometry_.attentionLayerCount())
    throw std::out_of_range("Qwen4 QSA pending layers");
  return backend_.view(auxiliary, qsaPendingOffset(layer), qsaPendingOffset(layer + 1) - qsaPendingOffset(layer));
}

uint32_t Qwen4Steps::qsaPendingOffset(uint32_t layer) const {
  const uint64_t layerBytes = geometry_.indexerPendingBytes() / geometry_.attentionLayerCount();
  return static_cast<uint32_t>(geometry_.pleHistoryBytes() + layer * layerBytes);
}

metal::MetalBuffer Qwen4Steps::priorTokens() const {
  return backend_.view(decode_, decodePriorOffset_, bytesFor<uint32_t>(geometry_.lanes * priorCount(geometry_)));
}

void Qwen4Steps::addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const {
  const Qwen4ExpLayout &layout = weights_.layout;
  const Qwen4PleHash &hash = weights_.pleHash;
  const uint32_t heads = layout.pleHeads();
  if (heads > NGRAM_EMBEDDING_MAXIMUM_HEADS || hash.headVocabularies.size() != heads ||
      hash.headOffsets.size() != heads)
    throw std::logic_error("PLE hash geometry mismatch");
  NgramHashParams params{};
  params.ngram = layout.pleNgram;
  params.heads_per_ngram = layout.pleHeadsPerNgram;
  params.eos = layout.pleEosToken;
  std::copy(hash.multipliers.begin(), hash.multipliers.end(), params.multipliers);
  std::copy(hash.headVocabularies.begin(), hash.headVocabularies.end(), params.vocabularies);
  std::copy(hash.headOffsets.begin(), hash.headOffsets.end(), params.offsets);
  const uint32_t rows = input.step.rows;
  const Qwen4Scratch scratch = verifyScratch(rows);
  ops::NgramEmbedding::addHash(graph, {input.tokens, input.treeRows, input.laneRows, priorTokens(), scratch.pleIndices},
                               params, input.step, heads);
  // Awake: most rows are in the cache, so the host step is short, and the GPU works on up to their gather.
  if (weights_.streamedTable)
    graph.hostBeside([store = weights_.streamedTable, rowBytes = pleRowBytes_, scratch,
                      count = rows * heads] { stage(*store, rowBytes, scratch, count, false); },
                     metal::HostStepGpu::Awake, {scratch.pleSlots, scratch.pleStaging});
}

std::vector<uint32_t> Qwen4Steps::verifyPleRows(const ops::LaneRows &rows) const {
  if (uint64_t{rows.first} + rows.rows > geometry_.stepRows()) throw std::out_of_range("Qwen4 verify rows");
  const uint32_t heads = geometry_.pleHeads();
  const auto *indices = contents<const uint32_t>(verifyScratch(geometry_.stepRows()).pleIndices);
  return {indices + uint64_t{rows.first} * heads, indices + (uint64_t{rows.first} + rows.rows) * heads};
}

// The products stay below 2^63, as loading bounds the multipliers, so this unsigned hash equals the reference's signed.
void qwen4PleRows(const Qwen4ExpWeights &weights, uint64_t position, std::span<const uint32_t> tokens,
                  std::span<const uint32_t> history, uint32_t *out) {
  const Qwen4ExpLayout &layout = weights.layout;
  const Qwen4PleHash &hash = weights.pleHash;
  const uint32_t eos = layout.pleEosToken;
  if (history.size() < position) throw std::logic_error("Qwen4 PLE history is shorter than its position");
  const auto token = [&](uint64_t at) { return at >= position ? tokens[at - position] : history[at]; };
  for (uint32_t row = 0; row < tokens.size(); ++row) {
    std::array<uint64_t, NGRAM_EMBEDDING_MAXIMUM_NGRAM> context{tokens[row]};
    bool cut = false;
    // The start of the sequence cuts the window as an EOS does.
    for (uint32_t back = 1; back < layout.pleNgram; ++back) {
      cut = cut || position + row < back || token(position + row - back) == eos;
      context[back] = cut ? eos : token(position + row - back);
    }
    uint32_t *rowHeads = out + uint64_t{row} * layout.pleHeads();
    for (uint32_t gram = 2; gram <= layout.pleNgram; ++gram) {
      uint64_t mixed = context[0] * hash.multipliers[0];
      for (uint32_t j = 1; j < gram; ++j) mixed ^= context[j] * hash.multipliers[j];
      for (uint32_t g = 0; g < layout.pleHeadsPerNgram; ++g) {
        const uint32_t head = (gram - 2) * layout.pleHeadsPerNgram + g;
        rowHeads[head] = static_cast<uint32_t>(mixed % hash.headVocabularies[head] + hash.headOffsets[head]);
      }
    }
  }
}

// Needs no lock: the engine runs one command at a time. A row that cannot be read throws, which stops the engine.
void Qwen4Steps::stage(SparseRowStore &store, uint64_t rowBytes, const Qwen4Scratch &scratch, uint32_t count,
                       bool prefill) {
  if (scratch.pleIndices.sizeBytes() < bytesFor<uint32_t>(count) ||
      scratch.pleSlots.sizeBytes() < bytesFor<uint32_t>(count) || scratch.pleStaging.sizeBytes() < count * rowBytes)
    throw std::logic_error("PLE staging is smaller than its step");
  store.stage({contents<const uint32_t>(scratch.pleIndices), count},
              {contents<uint8_t>(scratch.pleStaging), count * rowBytes}, {contents<uint32_t>(scratch.pleSlots), count},
              prefill ? SparseRowUse::Prefill : SparseRowUse::Decode);
}

} // namespace splash::model
