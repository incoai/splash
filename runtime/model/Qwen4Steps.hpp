#pragma once

// What the Qwen4 architecture (model/Qwen4Exp.hpp) needs of a step beyond its
// weights and the buffers every Qwen target binds, which its target keeps
// (model/Qwen4ExpTarget.hpp): the scratch of its hyper-connected streams, its
// PLE layer and its QSA attention, and the inputs it makes of a step's tokens
// on the CPU. Those are the PLE rows of prompt rows (the n-gram hashes of
// their tokens), the tokens before a decode lane's rows (from which the GPU
// hashes the rows' PLE rows, since only it has their proposals), the QSA
// blocks a step's rows complete, and, when the PLE table streams from its
// file (--ple-memory), each step's PLE rows staged from the table in a host
// step of its command: a prefill's before its PLE layer's gather, a verify's
// between the hash and the gather.

#include "model/QwenTarget.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::model {

struct Qwen4ExpWeights;
class SparseRowStore;

// The scratch of a step's rows (a prefill chunk's or a decode step's): the
// fp32 residual streams, a mix's normalized streams, low-rank and gate rows
// and injection weights, and the injection dots' parts and counters of a
// mix of few rows (ops::HyperNormScratch), a block's branch and the zero rows
// the MoE adds its output to, the PLE layer's row ids, gathered rows, projections, gated
// values and convolution inputs, and the QSA indexer's projections, prepared
// queries, raw keys (a decode step's keys of every attention layer,
// keyLayerRows rows apart, which its commit reads), scores of scoreRows rows
// of scoreStride each, block bitmaps of maskWords words per row, and the
// block lists of the attention's tiles' parts (listStride entries each,
// ops::AttentionBlocks) with their counts; a decode step's also its rows'
// block keys of every attention layer (as its raw keys) and row masks
// (ops::BlockIndexer::addTreePool, addTreeSelect). A streamed PLE
// table's step also stages each distinct row it gathers once (pleStaging)
// and each row id's row there (pleSlots).
struct Qwen4Scratch final {
  metal::MetalBuffer streams;
  metal::MetalBuffer normalized;
  metal::MetalBuffer low;
  metal::MetalBuffer gate;
  metal::MetalBuffer weights;
  metal::MetalBuffer normPartials;
  metal::MetalBuffer normCounters;
  metal::MetalBuffer branch;
  metal::MetalBuffer zeros;
  // Gate and intermediate rows for an adapted shared expert.
  metal::MetalBuffer sharedGate;
  metal::MetalBuffer sharedInter;
  metal::MetalBuffer pleIndices;
  metal::MetalBuffer pleSlots;
  metal::MetalBuffer pleStaging;
  metal::MetalBuffer pleRows;
  metal::MetalBuffer pleValue;
  metal::MetalBuffer pleGated;
  metal::MetalBuffer pleConvolution;
  metal::MetalBuffer indexerQuery;
  metal::MetalBuffer indexerKey;
  metal::MetalBuffer qsaQueries;
  metal::MetalBuffer qsaKeys;
  metal::MetalBuffer qsaScores;
  metal::MetalBuffer qsaMask;
  metal::MetalBuffer qsaLists;
  metal::MetalBuffer qsaListCounts;
  metal::MetalBuffer qsaBlockKeys;
  metal::MetalBuffer qsaRowMasks;
  metal::MetalBuffer qsaSelectScratch;
  // A looped layout's adapter steps' (Qwen4ExpTarget::addLoop): the streams
  // entering the loop's first pass and the pass before's exit, each a row's
  // through the loop, and the entry's projection input and a step's delta.
  metal::MetalBuffer loopAnchor;
  metal::MetalBuffer loopExit;
  metal::MetalBuffer loopInput;
  metal::MetalBuffer loopDelta;
  uint32_t scoreRows = 0;
  uint32_t scoreStride = 0;
  uint32_t maskWords = 0;
  uint32_t listStride = 0;
  uint32_t keyLayerRows = 0;
};

// The PLE rows of `tokens` from `position` on into `out`, each row's heads'
// in order: the 2- to n-gram hashes of a row's token and the ones before it,
// which come from `history` before `position`, an EOS or the sequence start
// cutting the window there, each n-gram's heads taking its hash modulo their
// row counts.
void qwen4PleRows(const Qwen4ExpWeights &weights, uint64_t position, std::span<const uint32_t> tokens,
                  std::span<const uint32_t> history, uint32_t *out);

// The QSA blocks a prefill sequence's rows complete, which its attention
// layers pool: `count` BlockIndexerBlock records (none without a block).
struct Qwen4Blocks final {
  metal::MetalBuffer records;
  uint32_t count = 0;
};

// The QSA blocks a verify step's lanes may complete: lane l's counts[l]
// records from record l * laneRecords of `records`, those a path of a verify
// block's most rows completes from the lane's position.
struct Qwen4LaneBlocks final {
  metal::MetalBuffer records;
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> counts{};
  uint32_t laneRecords = 0;
};

class Qwen4Steps final {
public:
  // Scratch for prefill commands of up to `prefillChunks` chunks.
  Qwen4Steps(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
             uint32_t prefillChunks);
  // The scratch of a target whose streamed table's rows are `tableRowBytes`
  // each (zero: the table loads), and with a loop adapter's when `looped`.
  [[nodiscard]] static QwenTargetScratchBytes scratchBytes(const QwenTargetGeometry &geometry, uint64_t tableRowBytes,
                                                           uint32_t prefillChunks, bool looped);
  // What the constructor allocated, scratchBytes' of its geometry.
  [[nodiscard]] QwenTargetScratchBytes allocatedBytes() const noexcept;
  // Its whole buffers, and what a step finds in them before any writes
  // there: at construction, and again once their memory came back
  // (QwenTarget::scratchBuffers, writeScratchConstants).
  [[nodiscard]] std::vector<metal::MetalBuffer> buffers() const;
  void writeConstants() const;

  // Chunk `index`'s scratch of a prefill command.
  [[nodiscard]] Qwen4Scratch prefillScratch(uint32_t index) const;
  // Writes the PLE rows and QSA blocks of chunk `index`'s sequences. Returns
  // each sequence's blocks.
  [[nodiscard]] std::vector<Qwen4Blocks> preparePrefill(uint32_t index, const QwenTargetPrefillChunk &chunk);
  // When the table streams, a host step that stages the `count` PLE rows
  // preparePrefill wrote for the chunk of `scratch`, before the work added
  // after it gathers them, and then starts reading the rows of `ahead`
  // (readAhead's, for a command's last chunk): on the backend's host-step
  // thread, so that the engine's loop goes on answering the server while a
  // slow volume reads them, and the command watchdog bounds the reads, not
  // the loop's 30 s (supervision::kLoopStall).
  void addPrefillStage(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t count,
                       std::vector<uint32_t> ahead) const;
  // Each sequence's blocks preparePrefill wrote, which the chunk's later
  // passes over the layers read on (QwenPrefillLayers).
  [[nodiscard]] std::vector<Qwen4Blocks> prefillBlocks(uint32_t index, const QwenTargetPrefillChunk &chunk) const;
  // When the table streams, the PLE rows of the prompt rows that follow each
  // lane's rows of a prefill command, at most a command's chunks' worth and
  // its lanes' in order: the command's last stage starts reading them into
  // the table's cache once it staged its own rows (addPrefillStage), as a
  // prefill's stage finishes every read ahead in flight, and the next
  // command's first stage finishes them for all of its chunks.
  [[nodiscard]] std::vector<uint32_t> readAhead(std::span<const QwenTargetPrefillChunk> chunks) const;

  // The scratch of a decode step's first `rows` rows, which a step's forward
  // (Qwen4ExpTarget) takes at its most rows (stepRows).
  [[nodiscard]] Qwen4Scratch verifyScratch(uint32_t rows) const;
  // Writes batch lane `lane`'s inputs of its verify rows from `position` on:
  // the tokens before them and the records of the QSA blocks a path of a
  // verify block's most rows from it may complete; when the table streams,
  // the PLE rows of the rows of `path` (the lane's verify path from its
  // first row that the CPU knows), which startVerifyReads reads.
  void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                         std::span<const uint32_t> path);
  // Starts reading the PLE rows the cycle's lanes prepared into the table's
  // cache, on the readers the draft's GPU work leaves the SSD to before the
  // step's stage (addVerifyInput).
  void startVerifyReads();
  // The blocks prepareVerifyLane wrote for each lane of a step, whose rows
  // start at positions[lane].
  [[nodiscard]] Qwen4LaneBlocks verifyBlocks(std::span<const uint32_t> positions) const;
  // The positions prepareVerifyLane prepared the first `lanes` lanes for.
  [[nodiscard]] std::array<uint32_t, ExecutionLimits::maximumBatchWidth> verifyPositions(uint32_t lanes) const;
  // The QSA pending keys of `layers` attention layers from `layer` on in a
  // state cell's auxiliary state, and the bytes before attention layer
  // `layer`'s there.
  [[nodiscard]] metal::MetalBuffer qsaPending(const metal::MetalBuffer &auxiliary, uint32_t layer,
                                              uint32_t layers = 1) const;
  [[nodiscard]] uint32_t qsaPendingOffset(uint32_t layer) const;
  // The GPU's PLE rows of a verify step's rows, each from its token and the
  // tokens before it on its path, and, when the table streams, the host step
  // that stages them, beside the work after it up to their gather.
  void addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const;
  // The PLE rows of a lane's rows of the last step (`rows`), each row's
  // heads' in order.
  [[nodiscard]] std::vector<uint32_t> verifyPleRows(const ops::LaneRows &rows) const;

private:
  // A scratch tensor placed in its buffer (Qwen4Steps.cpp tensors()).
  struct Placed final {
    metal::MetalBuffer Qwen4Scratch::*field;
    uint64_t rowBytes;
    uint64_t fixedBytes;
    bool carried;
    uint64_t offset;
  };

  // Stages from `store` the rows, of rowBytes each, of the first `count` row
  // ids of `scratch`. A static function, so that a host step that stages
  // holds what it uses rather than this object.
  static void stage(SparseRowStore &store, uint64_t rowBytes, const Qwen4Scratch &scratch, uint32_t count,
                    bool prefill);
  // Each lane's tokens before its verify rows, which the hash reads.
  [[nodiscard]] metal::MetalBuffer priorTokens() const;

  const Qwen4ExpWeights &weights_;
  QwenTargetGeometry geometry_;
  metal::MetalBackend &backend_;
  uint32_t prefillChunks_ = 0;
  // The bytes of a row of a streamed PLE table, which a step stages; zero
  // for a table in memory.
  uint64_t pleRowBytes_ = 0;
  bool looped_ = false;
  // The prefill scratch: its tensors, a carried one's per chunk, then each
  // chunk's QSA blocks from byte prefillBlocksOffset_. The decode scratch:
  // its tensors for a step's most rows, then each lane's QSA blocks from byte
  // decodeBlocksOffset_ and the tokens before its rows from byte
  // decodePriorOffset_.
  metal::MetalBuffer prefill_;
  metal::MetalBuffer decode_;
  std::vector<Placed> prefillTensors_;
  std::vector<Placed> decodeTensors_;
  uint64_t prefillBlocksOffset_ = 0;
  uint64_t decodeBlocksOffset_ = 0;
  uint64_t decodePriorOffset_ = 0;
  // The position each lane's verify inputs were prepared for.
  std::array<uint64_t, ExecutionLimits::maximumBatchWidth> preparedPositions_{};
  // The PLE rows of the cycle's lanes' known verify paths (prepareVerifyLane).
  std::vector<uint32_t> pathRows_;
};

} // namespace splash::model
