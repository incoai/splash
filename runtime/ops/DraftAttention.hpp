#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/LaneRows.hpp"
#include "ops/LaneTable.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// A draft's attention: its widths, its heads (one of the pairs the kernels
// are compiled for, metal/abi/DraftAttention.h) and whether a block row sees
// only the block rows up to its own (causal) or all of them; every row sees
// the ring window it reaches either way. `epsilon` is that of its q/k norms,
// whose weights are bf16: one its prepare and its context writers are
// compiled for, SPLASH_RMS_EPSILON unless the draft's family states another.
struct DraftAttentionShape final {
  uint32_t hiddenSize = 0;
  uint32_t dynamicSize = 0;
  uint32_t qkvSize = 0;
  uint32_t attentionSize = 0;
  uint32_t queryHeads = 0;
  uint32_t kvHeads = 0;
  uint32_t headDimension = 0;
  bool causal = false;
  double epsilon = SPLASH_RMS_EPSILON;

  bool operator==(const DraftAttentionShape &) const = default;
};

struct DraftAttentionWorkspace final {
  uint64_t convolutionBytes = 0;
  uint64_t qkvBytes = 0;
  uint64_t groupedQueriesBytes = 0;
  uint64_t queryKeysBytes = 0;
  uint64_t queryValuesBytes = 0;
};

// Constructed only by DraftAttention::plan so the shape, physical rows, split
// count and workspace cannot disagree. The grouped-queries tensor also
// carries the split partials of the attention core behind the query rows, so
// the core needs no device scratch beyond these tensors.
class DraftAttentionPlan final {
public:
  [[nodiscard]] DraftAttentionShape shape() const noexcept { return shape_; }
  [[nodiscard]] uint32_t lanes() const noexcept { return lanes_; }
  // The attention core's history splits of each (lane, query group).
  [[nodiscard]] uint32_t splits() const noexcept { return splits_; }
  [[nodiscard]] DraftAttentionWorkspace workspace() const noexcept;

private:
  DraftAttentionPlan(DraftAttentionShape shape, uint32_t lanes, uint32_t splits)
      : shape_(shape), lanes_(lanes), splits_(splits) {}

  DraftAttentionShape shape_;
  uint32_t lanes_;
  uint32_t splits_;

  friend class DraftAttention;
};

enum class DraftConvolutionStage : uint8_t { Prepare, Residual };

struct DraftConvolutionBuffers final {
  metal::MetalBuffer input;
  metal::MetalBuffer dynamic;
  metal::MetalBuffer weights;
  metal::MetalBuffer residual;
  metal::MetalBuffer output;
};

struct DraftPrepareBuffers final {
  metal::MetalBuffer qkv;
  metal::MetalBuffer groupedQueries;
  metal::MetalBuffer queryNorm;
  metal::MetalBuffer keyNorm;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  metal::MetalBuffer queryKeys;
  metal::MetalBuffer queryValues;
};

struct DraftDecodeAttentionBuffers final {
  // The prepared query rows, grouped by query head, and the split partials
  // behind them. The attention leaves its rows in the query rows' place, in
  // [row][query head][dimension] order, the output projection's input.
  metal::MetalBuffer groupedQueries;
  // Each lane's key and value rings of the layer, a table of those two sets
  // (laneTable).
  LaneTable rings;
  metal::MetalBuffer queryKeys;
  metal::MetalBuffer queryValues;
};

class DraftAttention final {
public:
  // `lanes` lanes' plan whose attention core splits each (lane, query
  // group)'s history `splits` ways (1 to SPLASH_DRAFT_ATTENTION_MOST_SPLITS).
  [[nodiscard]] static DraftAttentionPlan plan(DraftAttentionShape shape, uint32_t lanes, uint32_t splits);

  static void addConvolution(metal::CommandGraph &graph,
                             DraftConvolutionBuffers buffers,
                             const DraftAttentionPlan &plan,
                             DraftConvolutionStage stage);
  static void addPrepare(metal::CommandGraph &graph,
                         DraftPrepareBuffers buffers,
                         const DraftAttentionPlan &plan);
  // The attention over each lane's history up to its cache length in
  // `lengths`, a DraftAttentionBatchParams of this plan's, which the host
  // (writeLengths) or the GPU (addAhead) writes before the step runs.
  static void addDecode(
      metal::CommandGraph &graph, DraftDecodeAttentionBuffers buffers,
      const metal::MetalBuffer &lengths, const DraftAttentionPlan &plan,
      DraftLayerWindowParams layerWindow = {SPLASH_DRAFT_SLIDING_WINDOW,
                                            SPLASH_DRAFT_SLIDING_WINDOW});
  // Writes the attention's parameters of `plan` to `lengths` from the host,
  // each lane's cache length of `cacheLengths`, as addAhead writes them; no
  // command that reads them may be in flight.
  static void writeLengths(const metal::MetalBuffer &lengths,
                           std::span<const uint32_t> cacheLengths,
                           const DraftAttentionPlan &plan);
  // The inputs of the draft step of `plan` that follows a verify, from what
  // it left (metal/abi/DraftAttention.h DraftAheadParams): each lane's
  // positions of its verify block in `positions` (a lane's kRopeRows, from
  // `starts[lane]`, its position before the verify, plus the rows it
  // retained, `retained`, a count a lane), its draft block's tokens in
  // `tokens` (its anchor, the last of `outputTokens` it retained by its lane
  // rows `laneRows`, then `maskToken`), and in `lengths` the attention's
  // parameters with each lane's cache length, its first position.
  static void addAhead(metal::CommandGraph &graph, metal::MetalBuffer retained, metal::MetalBuffer laneRows,
                       metal::MetalBuffer outputTokens, metal::MetalBuffer tokens, metal::MetalBuffer positions,
                       metal::MetalBuffer lengths, std::span<const uint32_t> starts, uint32_t maskToken,
                       const DraftAttentionPlan &plan);
  // The context writers. A row of contextKv holds its keys, then its values
  // (kvHeads * headDimension each); its normalized, rotated keys and its
  // values go to its position's slot of the ring.
  static void addContextPrefill(
      metal::CommandGraph &graph, metal::MetalBuffer contextKv,
      metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
      metal::MetalBuffer ropeSin, metal::MetalBuffer keys,
      metal::MetalBuffer values, uint32_t tokens, uint32_t startPosition,
      DraftAttentionShape shape,
      DraftLayerWindowParams layerWindow = {SPLASH_DRAFT_SLIDING_WINDOW,
                                            SPLASH_DRAFT_SLIDING_WINDOW});
  // Each lane's retained rows of a decode step (a GPU mask of its rows, which
  // acceptance writes) among its rows of the step (laneRows, SplashLaneRows,
  // which the step's proposer writes): the path's context rows among the
  // lane's of contextKv, its i-th at the lane's start position plus i,
  // rotated by the lane's RoPE row i (a lane's RoPE rows hold its verify
  // block's positions, SPLASH_TARGET_VERIFY_ROWS a lane), into the lane's
  // key and value rings, a table of those two sets (laneTable).
  static void addContextCommit(
      metal::CommandGraph &graph, metal::MetalBuffer contextKv,
      metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
      metal::MetalBuffer ropeSin, const LaneTable &rings,
      metal::MetalBuffer retainedRows, metal::MetalBuffer laneRows,
      std::span<const uint32_t> startPositions, const StepRows &step,
      DraftAttentionShape shape,
      DraftLayerWindowParams layerWindow = {SPLASH_DRAFT_SLIDING_WINDOW,
                                            SPLASH_DRAFT_SLIDING_WINDOW});

  // A context window: for each slot of a ring, the bf16 context row of
  // `width` values the slot's keys and values are computed from, in 4-bit
  // codes of 64-value groups with each group's fp16 scale and minimum
  // (metal/abi/DraftAttention.h). Positions map to slots as in the rings.
  [[nodiscard]] static uint64_t contextWindowBytes(uint32_t width);
  // Stores `rows` context rows in the slots of positions startPosition on.
  static void addWindowStore(metal::CommandGraph &graph,
                             metal::MetalBuffer context,
                             metal::MetalBuffer window, uint32_t rows,
                             uint32_t startPosition, uint32_t width);
  // Stores the first `rows` (at most a verify block's) of the context rows a
  // lane retained of its rows of a decode step of `contextRows` context rows
  // (`retained`, its acceptance's mask of them, metal/abi/VerifyTree.h, among
  // its rows `laneRows`, SplashLaneRows), the path's i-th at position
  // startPosition + i, as addWindowStore does.
  static void addWindowCommit(metal::CommandGraph &graph,
                              metal::MetalBuffer context,
                              metal::MetalBuffer window,
                              metal::MetalBuffer retained,
                              metal::MetalBuffer laneRows,
                              uint32_t contextRows, uint32_t rows,
                              uint32_t startPosition, uint32_t width);
  // Loads the rows of positions startPosition on back into `rows` rows.
  static void addWindowLoad(metal::CommandGraph &graph,
                            metal::MetalBuffer window,
                            metal::MetalBuffer context, uint32_t rows,
                            uint32_t startPosition, uint32_t width);
};

} // namespace splash::ops
