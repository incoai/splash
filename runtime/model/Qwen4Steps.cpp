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
#include <optional>
#include <stdexcept>

namespace splash::model {
namespace {

constexpr uint32_t kLanes = ExecutionLimits::maximumBatchWidth;
constexpr uint32_t kChunkRows = ExecutionLimits::prefillTokenBudget;
// The QSA selection scores a prefill chunk's rows in batches, which bounds
// its score scratch (a row scores every block of the context): of this many
// rows at the native window (prefillScoreRows); a verify scores every lane's
// rows at once.
constexpr uint32_t kPrefillScoreRows = 256;
constexpr uint32_t kIndexWidth = BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION;

template <class T> constexpr uint64_t bytesFor(uint64_t elements) noexcept { return elements * sizeof(T); }

// The QSA blocks whose last row is one of `rows` rows from `position`.
constexpr uint32_t blockCount(uint64_t position, uint32_t rows) noexcept {
  return static_cast<uint32_t>((position + rows) / BLOCK_INDEXER_BLOCK - position / BLOCK_INDEXER_BLOCK);
}
// A prefill chunk's blocks, each sequence's after the one before it: a
// sequence completes at most one block more than its rows hold whole, and a
// chunk holds at most a sequence per lane. A verify lane's: those a path of
// a verify block's most rows may complete.
constexpr uint64_t chunkBlockBytes(const QwenTargetGeometry &g) noexcept {
  return (kChunkRows / BLOCK_INDEXER_BLOCK + g.lanes) * sizeof(BlockIndexerBlock);
}
constexpr uint32_t kBlockRows = ExecutionLimits::targetVerifyRows;
constexpr uint64_t kLaneBlockBytes =
    (kBlockRows + BLOCK_INDEXER_BLOCK - 1) / BLOCK_INDEXER_BLOCK * sizeof(BlockIndexerBlock);

// The words of a row's QSA bitmap in a window of `contextTokens`: a bit per
// block a lane's rows may reach, its anchor at the window's last position
// and a verify block's rows from it into the KV slots past the context
// (SPLASH_SPECULATIVE_SCRATCH_TOKENS), whatever the step's lane cap, and
// the blocks past them that a tile's lists read, as far as the select writes
// (BLOCK_INDEXER_TILE_SLACK): with the context's blocks and the slack alone,
// an 8-row tile's, a 16-row lane at the end of a window of 300,020 tokens
// found its bitmap a block short. A row's scores: one per block its bitmap
// covers. Both follow the window the target serves.
constexpr uint32_t maskWords(uint32_t contextTokens) {
  return ((contextTokens + SPLASH_SPECULATIVE_SCRATCH_TOKENS) / BLOCK_INDEXER_BLOCK + 1 + BLOCK_INDEXER_TILE_SLACK +
          31) /
         32;
}
uint32_t maskWords(const QwenTargetGeometry &g) { return maskWords(g.contextTokens()); }
uint32_t scoreStride(const QwenTargetGeometry &g) { return maskWords(g) * 32; }
// The rows of a prefill chunk a batch of the selection scores: those whose
// scores take the native window's kPrefillScoreRows rows' scratch, in whole
// 8-row tiles (BLOCK_INDEXER_SCORE_ROWS), fewer at a window YaRN stretches.
uint32_t prefillScoreRows(const QwenTargetGeometry &g) {
  const uint64_t nativeScores = uint64_t{kPrefillScoreRows} * maskWords(g.nativeContextTokens) * 32;
  return static_cast<uint32_t>(nativeScores / scoreStride(g) / BLOCK_INDEXER_SCORE_ROWS * BLOCK_INDEXER_SCORE_ROWS);
}

// The attention's parts of tiles of rows, whose block masks become a block
// list each (ops::PagedAttention::addBlockLists), of kv::attentionListStride
// entries.
constexpr uint32_t kListRows = SPLASH_ATTENTION_LIST_ROWS;
uint32_t listStride(const QwenTargetGeometry &g) { return kv::attentionListStride(g.indexerTopBlocks); }

// The tokens before a lane's verify rows that its rows' n-grams reach.
uint32_t priorCount(const QwenTargetGeometry &g) { return g.pleNgram - 1; }

// A scratch tensor (Qwen4Scratch): its bytes per row of a step and its fixed
// bytes, and whether a prefill group's chunks each hold their own: the
// residual streams and injection weights, which a layer's combine reads after
// the group's load of the layer's experts (QwenTarget::addPrefill), and the
// inputs the CPU writes before the command runs.
struct Tensor final {
  metal::MetalBuffer Qwen4Scratch::*field;
  uint64_t rowBytes;
  uint64_t fixedBytes;
  bool carried;
};

// A step's QSA raw keys: a prefill chunk's of the layer it runs, which its
// pool reads; a decode step's of every attention layer, which its commit
// reads after the last, as it does a decode step's block keys
// (ops::BlockIndexer::addTreePool).
uint64_t keyRowBytes(bool decode) { return decode ? 0 : bytesFor<uint16_t>(BLOCK_INDEXER_DIMENSION); }
uint64_t keyFixedBytes(const QwenTargetGeometry &g, bool decode) {
  return decode ? bytesFor<uint16_t>(uint64_t{g.attentionLayerCount()} * g.stepRows() * BLOCK_INDEXER_DIMENSION) : 0;
}

// A prefill chunk's or a decode step's tensors; a streamed PLE table's rows
// are `pleRowBytes` each (zero for a table in memory). A looped layout's
// come last, so that the others sit where they do without a loop.
std::vector<Tensor> tensors(const QwenTargetGeometry &g, uint64_t pleRowBytes, bool decode, bool looped) {
  const uint32_t scoreRows = decode ? g.stepRows() : prefillScoreRows(g);
  const uint64_t stream = bytesFor<uint16_t>(g.streamWidth());
  const uint64_t scores = bytesFor<float>(uint64_t{scoreRows} * scoreStride(g));
  std::vector<Tensor> result{
      {&Qwen4Scratch::streams, bytesFor<float>(g.streamWidth()), 0, true},
      {&Qwen4Scratch::low, bytesFor<uint16_t>(g.hyperRank), 0, false},
      {&Qwen4Scratch::weights, bytesFor<float>(g.hyperConnections), 0, true},
      {&Qwen4Scratch::normPartials, 0, ops::HyperNormScratch::kPartialsBytes, false},
      {&Qwen4Scratch::normCounters, 0, ops::HyperNormScratch::kCountersBytes, false},
      {&Qwen4Scratch::branch, bytesFor<uint16_t>(g.hiddenSize), 0, false},
      {&Qwen4Scratch::zeros, bytesFor<uint16_t>(g.hiddenSize), 0, false},
      {&Qwen4Scratch::pleIndices, bytesFor<uint32_t>(g.pleHeads()), 0, true},
      {&Qwen4Scratch::pleRows, bytesFor<uint16_t>(g.pleWidth()), 0, false},
      {&Qwen4Scratch::pleValue, bytesFor<uint16_t>(g.hiddenSize), 0, false},
      {&Qwen4Scratch::indexerQuery, bytesFor<float>(kIndexWidth), 0, false},
      {&Qwen4Scratch::indexerKey, bytesFor<float>(BLOCK_INDEXER_DIMENSION), 0, false},
      {&Qwen4Scratch::qsaQueries, bytesFor<uint16_t>(kIndexWidth), 0, false},
      {&Qwen4Scratch::qsaKeys, keyRowBytes(decode), keyFixedBytes(g, decode), false},
      // A prefill overlays the scores with two bf16 streams and an fp32
      // stream while the layer mixes or gathers its PLE (prefillScratch).
      {&Qwen4Scratch::qsaScores, 0, decode ? scores : std::max(scores, 4 * stream * kChunkRows), false},
      {&Qwen4Scratch::qsaMask, bytesFor<uint32_t>(maskWords(g)), 0, false},
      // A list of listStride entries per part of a tile of rows, and a word
      // per row for the lists' counts: a step's rows fill whole tiles but
      // the last of each of its sequences (at most one a lane), which may
      // hold fewer.
      {&Qwen4Scratch::qsaLists, bytesFor<uint32_t>((listStride(g) + kListRows - 1) / kListRows),
       bytesFor<uint32_t>(uint64_t{g.lanes} * SPLASH_SPARSE_PARTS * listStride(g)), false},
      {&Qwen4Scratch::qsaListCounts, bytesFor<uint32_t>(1), bytesFor<uint32_t>(g.lanes), false},
  };
  // A decode step's block keys of every attention layer and each row's mask
  // of its lane's rows it attends (ops::BlockIndexer::addTreeSelect).
  if (decode) {
    result.push_back({&Qwen4Scratch::normalized, stream, 0, false});
    result.push_back({&Qwen4Scratch::gate, stream, 0, false});
    result.push_back({&Qwen4Scratch::pleGated, bytesFor<float>(g.streamWidth()), 0, false});
    result.push_back({&Qwen4Scratch::pleConvolution, stream, 0, false});
    result.push_back({&Qwen4Scratch::qsaBlockKeys, 0, keyFixedBytes(g, true), false});
    result.push_back({&Qwen4Scratch::qsaRowMasks, bytesFor<uint32_t>(1), 0, false});
    // Sharded selection's scratch, only where the context the runtime
    // serves reaches it.
    if (g.shardedSelection && ops::BlockIndexer::shardsSelection(g.contextTokens()))
      result.push_back({&Qwen4Scratch::qsaSelectScratch, ops::BlockIndexer::selectScratchRowBytes(), 0, false});
  }
  // A streamed table's step stages up to every row id's row, each distinct
  // one once, and each id's slot, one for all of a prefill command's chunks,
  // which stage in turn: a chunk's stage runs once the work before it, the
  // gather of the chunk before it included, completed (addPrefillStage).
  if (pleRowBytes) {
    result.push_back({&Qwen4Scratch::pleSlots, bytesFor<uint32_t>(g.pleHeads()), 0, false});
    result.push_back({&Qwen4Scratch::pleStaging, uint64_t{g.pleHeads()} * pleRowBytes, 0, false});
  }
  // A runtime LoRA adapter's shared-expert FFN beside the MoE passes
  // (QwenTargetGeometry::sharedExpertLora), of a target that is not looped.
  if (g.sharedExpertLora) {
    const uint64_t width = uint64_t{g.sharedExpertSlices} * g.expertIntermediateSize;
    result.push_back({&Qwen4Scratch::sharedGate, bytesFor<uint16_t>(width), 0, false});
    result.push_back({&Qwen4Scratch::sharedInter, bytesFor<uint16_t>(width), 0, false});
  }
  if (looped) {
    result.push_back({&Qwen4Scratch::loopAnchor, bytesFor<float>(g.streamWidth()), 0, true});
    result.push_back({&Qwen4Scratch::loopExit, bytesFor<float>(g.streamWidth()), 0, true});
    result.push_back({&Qwen4Scratch::loopInput, bytesFor<uint16_t>(2 * g.streamWidth()), 0, false});
    result.push_back({&Qwen4Scratch::loopDelta, bytesFor<float>(g.streamWidth()), 0, false});
  }
  return result;
}

uint64_t bytesOf(const Tensor &tensor, uint64_t rows) noexcept { return tensor.rowBytes * rows + tensor.fixedBytes; }

// Where the scratch's regions start and the bytes of each of its buffers.
struct Layout final {
  uint64_t prefillBlocks = 0;
  uint64_t prefillBytes = 0;
  uint64_t decodeBlocks = 0;
  uint64_t decodePrior = 0;
  uint64_t decodeBytes = 0;
};

Layout layout(const QwenTargetGeometry &g, uint64_t pleRowBytes, uint32_t chunks, bool looped) {
  Layout result;
  for (const Tensor &tensor : tensors(g, pleRowBytes, false, looped))
    result.prefillBlocks += alignUp(bytesOf(tensor, kChunkRows)) * (tensor.carried ? chunks : 1);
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

// The records of the blocks whose last row is one of `rows` rows from
// `position`, each its first token's position and RoPE position.
void writeBlocks(uint64_t position, uint32_t rows, const QwenTargetRequest &request, BlockIndexerBlock *out) {
  for (uint64_t last = position; last < position + rows; ++last) {
    if (last % BLOCK_INDEXER_BLOCK != BLOCK_INDEXER_BLOCK - 1) continue;
    const uint64_t first = last + 1 - BLOCK_INDEXER_BLOCK;
    const std::array<uint32_t, 3> rope = request.rotary(first);
    *out++ = {static_cast<uint32_t>(first), {rope[0], rope[1], rope[2]}};
  }
}

// The bytes of a row the PLE table streams, which a step stages; none for a
// table in memory.
uint64_t pleRowBytes(const Qwen4ExpWeights &weights) {
  return weights.streamedTable ? weights.streamedTable->table().rowBytes : 0;
}

} // namespace

Qwen4Steps::Qwen4Steps(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                       metal::MetalBackend &backend, uint32_t prefillChunks)
    : weights_(weights), geometry_(geometry), backend_(backend), prefillChunks_(prefillChunks),
      pleRowBytes_(pleRowBytes(weights)), looped_(weights.layout.looped()) {
  // The hash keeps at most NGRAM_EMBEDDING_MAXIMUM_NGRAM tokens of a row's n-grams.
  if (!prefillChunks_ || geometry_.pleNgram < 2 || geometry_.pleNgram > NGRAM_EMBEDDING_MAXIMUM_NGRAM)
    throw std::invalid_argument("invalid Qwen4 step geometry");
  const Layout bytes = layout(geometry_, pleRowBytes_, prefillChunks_, looped_);
  prefill_ = backend_.allocateBuffer(bytes.prefillBytes, metal::BufferStorage::Shared, "qwen4-prefill-scratch");
  decode_ = backend_.allocateBuffer(bytes.decodeBytes, metal::BufferStorage::Shared, "qwen4-decode-scratch");
  prefillBlocksOffset_ = bytes.prefillBlocks;
  decodeBlocksOffset_ = bytes.decodeBlocks;
  decodePriorOffset_ = bytes.decodePrior;
  uint64_t cursor = 0;
  for (const Tensor &tensor : tensors(geometry_, pleRowBytes_, false, looped_)) {
    prefillTensors_.push_back({tensor.field, tensor.rowBytes, tensor.fixedBytes, tensor.carried, cursor});
    cursor += alignUp(bytesOf(tensor, kChunkRows)) * (tensor.carried ? prefillChunks_ : 1);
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
  // The rows the MoE adds a block's output to, and the mix norms' counters.
  for (const Qwen4Scratch &scratch : {prefillScratch(0), verifyScratch(geometry_.stepStorageRows())})
    for (const metal::MetalBuffer &zeros : {scratch.zeros, scratch.normCounters})
      std::memset(zeros.contents(), 0, zeros.sizeBytes());
}

QwenTargetScratchBytes Qwen4Steps::scratchBytes(const QwenTargetGeometry &geometry, uint64_t tableRowBytes,
                                                uint32_t prefillChunks, bool looped) {
  const Layout bytes = layout(geometry, tableRowBytes, prefillChunks, looped);
  return {bytes.prefillBytes, bytes.decodeBytes};
}

QwenTargetScratchBytes Qwen4Steps::allocatedBytes() const noexcept {
  return {prefill_.sizeBytes(), decode_.sizeBytes()};
}

Qwen4Scratch Qwen4Steps::prefillScratch(uint32_t index) const {
  if (index >= prefillChunks_) throw std::out_of_range("Qwen4 prefill chunk");
  Qwen4Scratch scratch{.scoreRows = prefillScoreRows(geometry_),
                       .scoreStride = scoreStride(geometry_),
                       .maskWords = maskWords(geometry_),
                       .listStride = listStride(geometry_)};
  for (const Placed &tensor : prefillTensors_) {
    const uint64_t bytes = tensor.rowBytes * kChunkRows + tensor.fixedBytes;
    scratch.*tensor.field =
        backend_.view(prefill_, tensor.offset + (tensor.carried ? index * alignUp(bytes) : 0), bytes);
  }
  // A prompt chunk's normalized, gate, PLE convolution and gated rows lie
  // over its QSA scores, by the order in which
  // Qwen4ExpTarget::addPrefillLayer uses them, which notes it there. PLE
  // reads gate and writes the convolution and gated rows. Once its
  // histories are captured the mix can overwrite the convolution. QSA
  // scores only between mixes, after both normalized and gate are dead.
  // Verify keeps the convolution until commit and uses separate buffers.
  const uint64_t bytes = bytesFor<uint16_t>(uint64_t{kChunkRows} * geometry_.streamWidth());
  scratch.normalized = backend_.view(scratch.qsaScores, 0, bytes);
  scratch.gate = backend_.view(scratch.qsaScores, bytes, bytes);
  scratch.pleConvolution = scratch.normalized;
  scratch.pleGated = backend_.view(scratch.qsaScores, 2 * bytes, 2 * bytes);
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
    const uint32_t count = blockCount(sequence.chunk.committed_tokens, sequence.rows);
    const uint64_t bytes = count * sizeof(BlockIndexerBlock);
    if (sequence.tokens.size() != sequence.rows || uint64_t{sequence.rowBegin} + sequence.rows > chunk.rows ||
        written + bytes > chunkBlockBytes(geometry_))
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
    qwen4PleRows(weights_, position, sequence.tokens, sequence.request.tokens,
                 indices + uint64_t{sequence.rowBegin} * geometry_.pleHeads());
    if (blocks[at].count)
      writeBlocks(position, sequence.rows, sequence.request, contents<BlockIndexerBlock>(blocks[at].records));
  }
  return blocks;
}

void Qwen4Steps::addPrefillStage(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t count,
                                 std::vector<uint32_t> ahead) const {
  if (!weights_.streamedTable) return;
  // A chunk's rows at once, so that its lanes share their rows. The step is
  // as long as its reads, so the GPU does not spin through it
  // (metal::HostStepGpu::Idle); the work added after it runs beside it, up
  // to the chunk's gather at the latest, which joins the step before it
  // reads the slots (Qwen4ExpTarget::addPleGather), and the next chunk's
  // step, which writes the same staging, comes after that gather. The
  // read-ahead starts once the work after the step went, of ids the step
  // holds: it may run after its command was given up (metal::EventStep).
  graph.hostBeside([store = weights_.streamedTable, rowBytes = pleRowBytes_, scratch,
                    count] { stage(*store, rowBytes, scratch, count, true); },
                   metal::HostStepGpu::Idle, {scratch.pleSlots, scratch.pleStaging},
                   [store = weights_.streamedTable, ahead = std::move(ahead)] { store->prefetch(ahead); });
}

std::vector<uint32_t> Qwen4Steps::readAhead(std::span<const QwenTargetPrefillChunk> chunks) const {
  std::vector<uint32_t> ahead;
  if (!weights_.streamedTable) return ahead;
  // Each lane's last sequence of the command, which ends its rows there.
  std::array<const QwenTargetPrefillSequence *, kLanes> last{};
  for (const QwenTargetPrefillChunk &chunk : chunks)
    for (const QwenTargetPrefillSequence &sequence : chunk.sequences) {
      if (sequence.lane >= geometry_.lanes) throw std::invalid_argument("invalid Qwen4 prefill lane");
      last[sequence.lane] = &sequence;
    }
  const uint32_t heads = geometry_.pleHeads();
  // The next command's rows: a command's chunks of rows at most.
  uint64_t budget = uint64_t{prefillChunks_} * kChunkRows;
  for (const QwenTargetPrefillSequence *sequence : last) {
    if (!sequence) continue;
    const std::span<const uint32_t> prompt = sequence->request.tokens;
    const uint64_t from = sequence->chunk.committed_tokens + sequence->rows;
    const uint64_t end = std::min<uint64_t>(prompt.size(), from + budget);
    if (from >= end) continue;
    const size_t base = ahead.size();
    ahead.resize(base + (end - from) * heads);
    qwen4PleRows(weights_, from, prompt.subspan(from, end - from), prompt, ahead.data() + base);
    budget -= end - from;
    if (!budget) break;
  }
  return ahead;
}

Qwen4Scratch Qwen4Steps::verifyScratch(uint32_t rows) const {
  if (!rows || rows > geometry_.stepStorageRows()) throw std::out_of_range("Qwen4 verify rows");
  Qwen4Scratch scratch{.scoreRows = geometry_.stepRows(),
                       .scoreStride = scoreStride(geometry_),
                       .maskWords = maskWords(geometry_),
                       .listStride = listStride(geometry_),
                       .keyLayerRows = geometry_.stepRows()};
  for (const Placed &tensor : decodeTensors_)
    scratch.*tensor.field = backend_.view(decode_, tensor.offset, tensor.rowBytes * rows + tensor.fixedBytes);
  return scratch;
}

void Qwen4Steps::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                                   std::span<const uint32_t> path) {
  if (lane >= geometry_.lanes) throw std::invalid_argument("invalid Qwen4 verify lane");
  if (request.tokens.size() < position)
    throw std::logic_error("Qwen4 verify history is shorter than its position");
  // The path's rows, as the step's hash computes them for the rows it
  // verifies of it (ngram_embedding_hash: a row's token, then its parents'
  // up to the anchor, then the history), after the lanes before it.
  if (!lane) pathRows_.clear();
  if (!path.empty() && weights_.streamedTable) {
    const size_t at = pathRows_.size();
    pathRows_.resize(at + path.size() * geometry_.pleHeads());
    qwen4PleRows(weights_, position, path, request.tokens, pathRows_.data() + at);
  }
  const uint32_t prior = priorCount(geometry_);
  uint32_t *before = contents<uint32_t>(priorTokens()) + lane * prior;
  // None before the sequence's start.
  for (uint32_t back = 1; back <= prior; ++back)
    before[back - 1] = position >= back ? request.tokens[position - back] : NGRAM_EMBEDDING_NONE;
  preparedPositions_[lane] = position;
  if (blockCount(position, kBlockRows))
    writeBlocks(position, kBlockRows, request,
                contents<BlockIndexerBlock>(backend_.view(decode_, decodeBlocksOffset_ + lane * kLaneBlockBytes,
                                                          kLaneBlockBytes)));
}

// The step's stage, after the draft, finds the rows in the cache: the draft's
// GPU work, about 1 ms, outlasts their reads. A read ahead is a hint, and its
// rows the same bytes.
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
  // A verify step stages a few rows per lane, most of them already in the
  // cache, so its host step is short and keeps the GPU awake
  // (metal::HostStepGpu::Awake). The work after it that reads no staged row
  // runs beside it, up to their gather (Qwen4ExpTarget::addPleGather): the
  // step's RoPE tables and embedding, the streams' start and the layers
  // before the PLE layer, about 0.55 ms of a 16-row stage's 0.9 ms on a
  // 16-core M5 Pro, which the GPU spun through.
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

// The products stay below 2^63 (readPleHash bounds each multiplier by
// INT64_MAX / vocabulary), so the unsigned hash equals the reference's signed
// one.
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
    // The sequence's start cuts the window as an EOS does.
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

// The command that reads the staged rows continues past the stage's host
// step. No other command reading the scratch is in flight: the engine runs
// one command at a time. A row that cannot be read throws, the host step's
// failure, which stops the engine. A prefill's stage takes the rows the
// prefill command before it read ahead.
void Qwen4Steps::stage(SparseRowStore &store, uint64_t rowBytes, const Qwen4Scratch &scratch, uint32_t count,
                       bool prefill) {
  if (scratch.pleIndices.sizeBytes() < bytesFor<uint32_t>(count) ||
      scratch.pleSlots.sizeBytes() < bytesFor<uint32_t>(count) || scratch.pleStaging.sizeBytes() < count * rowBytes)
    throw std::logic_error("PLE staging is smaller than its step");
  store.stage({contents<const uint32_t>(scratch.pleIndices), count},
              {contents<uint8_t>(scratch.pleStaging), count * rowBytes}, {contents<uint32_t>(scratch.pleSlots), count},
              prefill ? SparseRowUse::Prefill : SparseRowUse::Decode, prefill);
}

} // namespace splash::model
