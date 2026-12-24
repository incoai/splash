#pragma once

// What a Qwen4 step needs beyond any other Qwen target's: scratch, and inputs the CPU makes from the step's tokens.

#include "model/QwenTarget.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::model {

struct Qwen4ExpWeights;
class SparseRowStore;

struct Qwen4Scratch final {
  metal::MetalBuffer streams;
  metal::MetalBuffer normalized;
  metal::MetalBuffer low;
  // A decode step's low rows as the up projection's table with its sums, which the down projection writes while it
  // reads its own from the linear scratch.
  metal::MetalBuffer lowTable;
  metal::MetalBuffer lowSums;
  metal::MetalBuffer gate;
  metal::MetalBuffer normPartials;
  metal::MetalBuffer normCounters;
  // A decode step's spans' parts and the streams' scales of a mix whose down projection scales them (ops::HyperScales).
  metal::MetalBuffer normSpans;
  metal::MetalBuffer normScales;
  // The outputs of a layer's mixer and of its FFN, and the injection weights they join the streams with.
  metal::MetalBuffer branch, ffnBranch;
  metal::MetalBuffer weights, ffnWeights;
  // An adapted shared expert's residual of zeros, and its gate and intermediate rows.
  metal::MetalBuffer zeros;
  metal::MetalBuffer sharedGate;
  metal::MetalBuffer sharedInter;
  metal::MetalBuffer pleIndices;
  metal::MetalBuffer pleSlots;   // each row id's row in pleStaging
  metal::MetalBuffer pleStaging; // the distinct rows gathered from a streamed table
  metal::MetalBuffer pleRows;
  metal::MetalBuffer pleValue;
  metal::MetalBuffer pleGated;
  metal::MetalBuffer pleConvolution;
  // A lead's: SplashLaneRows of its rows and of those behind it, and the state between them, as a group's cell.
  metal::MetalBuffer leadRows;
  metal::MetalBuffer leadState;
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
  // Looped layouts only: the streams entering the first pass, those leaving the pass before, the entry projection's
  // input, and a step's delta.
  metal::MetalBuffer loopAnchor;
  metal::MetalBuffer loopExit;
  metal::MetalBuffer loopInput;
  metal::MetalBuffer loopDelta;
  uint32_t scoreRows = 0;
  uint32_t maskWords = 0;
  uint32_t listStride = 0;
  uint32_t keyLayerRows = 0; // rows from one attention layer to the next in qsaKeys and qsaBlockKeys
};

// The table rows of the 2- to n-gram hashes that end at each token, head by head. `history` holds the tokens before
// `position`; an EOS or the start of the sequence cuts the window.
void qwen4PleRows(const Qwen4ExpWeights &weights, uint64_t position, std::span<const uint32_t> tokens,
                  std::span<const uint32_t> history, uint32_t *out);

// The blocks that a prefill sequence's rows complete; `records` is empty without one.
struct Qwen4Blocks final {
  metal::MetalBuffer records;
  uint32_t count = 0;
};

// The blocks that a verify step's lanes may complete; lane l's records start at l * laneRecords.
struct Qwen4LaneBlocks final {
  metal::MetalBuffer records;
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> counts{};
  uint32_t laneRecords = 0;
};

class Qwen4Steps final : public PromptReads {
public:
  // For prefill commands of up to `prefillChunks` chunks.
  Qwen4Steps(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
             uint32_t prefillChunks);
  // `tableRowBytes` is zero for a PLE table in memory.
  [[nodiscard]] static QwenTargetScratchBytes scratchBytes(const QwenTargetGeometry &geometry, uint64_t tableRowBytes,
                                                           uint32_t prefillChunks, bool looped);
  [[nodiscard]] QwenTargetScratchBytes allocatedBytes() const noexcept;
  // Call writeConstants again after the buffers' memory was released and came back.
  [[nodiscard]] std::vector<metal::MetalBuffer> buffers() const;
  void writeConstants() const;

  // `transient` views the arena's memory for it; without one those tensors are empty. No row lies at `end` or past it.
  [[nodiscard]] Qwen4Scratch prefillScratch(uint32_t index, const metal::MetalBuffer &transient = {},
                                            uint32_t end = 0) const;
  // The scratch of a prefill chunk's rows from `row` on; what no layer leaves to the next is the same.
  [[nodiscard]] Qwen4Scratch rowsFrom(Qwen4Scratch scratch, uint32_t row) const;
  // Writes the PLE rows and QSA blocks of the chunk's sequences, and returns each sequence's blocks.
  [[nodiscard]] std::vector<Qwen4Blocks> preparePrefill(uint32_t index, const QwenTargetPrefillChunk &chunk);
  // The blocks whose last row is one of the sequence's rows.
  [[nodiscard]] static uint32_t completedBlocks(const QwenTargetPrefillSequence &sequence) noexcept;
  // Streamed table only: stages the chunk's `count` PLE rows on the host-step thread, so that a slow volume does not
  // stall the engine's loop, and then starts reading `ahead`. The rows' gather must join it.
  void addPrefillStage(metal::CommandGraph &graph, std::vector<std::pair<Qwen4Scratch, uint32_t>> chunks,
                       std::vector<uint32_t> ahead) const;
  // What preparePrefill returned, for the chunk's later passes over the layers.
  [[nodiscard]] std::vector<Qwen4Blocks> prefillBlocks(uint32_t index, const QwenTargetPrefillChunk &chunk) const;
  // Streamed table only: the PLE rows of the prompt rows after this command, at most one command's worth.
  [[nodiscard]] std::vector<uint32_t> readAhead(std::span<const QwenTargetPrefillChunk> chunks) const;
  [[nodiscard]] uint64_t tokensAhead() const override;
  void start(std::span<const uint32_t> prompt, uint32_t from) override;
  [[nodiscard]] double milliseconds(std::span<const uint32_t> prompt, uint32_t from) override;

  // The scratch of a decode step's first `rows` rows.
  [[nodiscard]] Qwen4Scratch verifyScratch(uint32_t rows) const;
  // `path`: the part of the lane's verify path the CPU knows, whose PLE rows startVerifyReads reads.
  void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                         std::span<const uint32_t> path);
  // Starts reading the prepared lanes' PLE rows while the draft's GPU work leaves the SSD free.
  void startVerifyReads();
  // The blocks that prepareVerifyLane wrote; the rows of a lane start at positions[lane].
  [[nodiscard]] Qwen4LaneBlocks verifyBlocks(std::span<const uint32_t> positions) const;
  // The positions that the first `lanes` lanes were prepared for.
  [[nodiscard]] std::array<uint32_t, ExecutionLimits::maximumBatchWidth> verifyPositions(uint32_t lanes) const;
  // An attention layer's pending keys in a state cell's auxiliary state, and their byte offset there.
  [[nodiscard]] metal::MetalBuffer qsaPending(const metal::MetalBuffer &auxiliary, uint32_t layer) const;
  [[nodiscard]] uint32_t qsaPendingOffset(uint32_t layer) const;
  // The GPU hashes the rows, since only it has the draft's proposals. A streamed table's rows are staged too.
  void addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const;
  // Of the last step; each row's heads in order.
  [[nodiscard]] std::vector<uint32_t> verifyPleRows(const ops::LaneRows &rows) const;

private:
  // A scratch tensor's place in its buffer.
  struct Placed final {
    metal::MetalBuffer Qwen4Scratch::*field;
    uint64_t rowBytes;
    uint64_t fixedBytes;
    bool carried;
    uint64_t offset;
    bool transient = false;
  };

  // Static, so that a host step holds only what it uses, not this object.
  static void stage(SparseRowStore &store, uint64_t rowBytes, const Qwen4Scratch &scratch, uint32_t count,
                    bool prefill);
  void addPromptRows(std::vector<uint32_t> &rows, std::span<const uint32_t> prompt, uint64_t from,
                     uint64_t count) const;
  // Each lane's tokens before its verify rows, which the hash reads.
  [[nodiscard]] metal::MetalBuffer priorTokens() const;

  const Qwen4ExpWeights &weights_;
  QwenTargetGeometry geometry_;
  metal::MetalBackend &backend_;
  uint32_t prefillChunks_ = 0;
  uint64_t pleRowBytes_ = 0;
  bool looped_ = false;
  // Each buffer holds its tensors, then the QSA blocks; decode_ then the tokens before each lane's rows.
  metal::MetalBuffer prefill_;
  metal::MetalBuffer decode_;
  std::vector<Placed> prefillTensors_;
  std::vector<Placed> decodeTensors_;
  uint64_t prefillBlocksOffset_ = 0;
  uint64_t decodeBlocksOffset_ = 0;
  uint64_t decodePriorOffset_ = 0;
  std::array<uint64_t, ExecutionLimits::maximumBatchWidth> preparedPositions_{};
  // The PLE rows of the prepared lanes' known verify paths.
  std::vector<uint32_t> pathRows_;
};

} // namespace splash::model
