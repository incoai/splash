#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/LaneRows.hpp"
#include "ops/LaneTable.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// A causal block row sees only the block rows up to its own; every row sees the ring window it reaches. `epsilon` is
// that of the q/k norms, `rows` a block's, `convTaps` the dynamic convolution width (2 or 4).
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
  uint32_t rows = SPLASH_DRAFT_QUERY_ROWS;
  uint32_t convTaps = SPLASH_DRAFT_CONVOLUTION_TAPS;

  bool operator==(const DraftAttentionShape &) const = default;
};

struct DraftAttentionWorkspace final {
  uint64_t convolutionBytes = 0;
  uint64_t qkvBytes = 0;
  uint64_t groupedQueriesBytes = 0;
  uint64_t queryKeysBytes = 0;
  uint64_t queryValuesBytes = 0;
};

// Made only by DraftAttention::plan, so that shape, rows, splits and workspace agree.
class DraftAttentionPlan final {
public:
  [[nodiscard]] DraftAttentionShape shape() const noexcept { return shape_; }
  [[nodiscard]] uint32_t lanes() const noexcept { return lanes_; }
  // Of each (lane, query group)'s history.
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
  // Grouped by query head, the split partials behind; the attention leaves [row][query head][dimension] in place.
  metal::MetalBuffer groupedQueries;
  // Each lane's key and value rings of the layer.
  LaneTable rings;
  metal::MetalBuffer queryKeys;
  metal::MetalBuffer queryValues;
};

class DraftAttention final {
public:
  // `splits`: 1 to SPLASH_DRAFT_ATTENTION_MOST_SPLITS.
  [[nodiscard]] static DraftAttentionPlan plan(DraftAttentionShape shape, uint32_t lanes, uint32_t splits);

  static void addConvolution(metal::CommandGraph &graph,
                             DraftConvolutionBuffers buffers,
                             const DraftAttentionPlan &plan,
                             DraftConvolutionStage stage);
  static void addPrepare(metal::CommandGraph &graph,
                         DraftPrepareBuffers buffers,
                         const DraftAttentionPlan &plan,
                         bool useRope = true);
  // `lengths` holds a DraftAttentionBatchParams, which writeLengths or addAhead writes before the step runs.
  static void addDecode(metal::CommandGraph &graph,
                        DraftDecodeAttentionBuffers buffers,
                        const metal::MetalBuffer &lengths,
                        const DraftAttentionPlan &plan);
  // No command that reads `lengths` may be in flight.
  static void writeLengths(const metal::MetalBuffer &lengths,
                           std::span<const uint32_t> cacheLengths,
                           const DraftAttentionPlan &plan);
  // On the GPU, the inputs of the draft step after a verify, from the rows each lane retained (DraftAheadParams).
  static void addAhead(metal::CommandGraph &graph, metal::MetalBuffer retained, metal::MetalBuffer laneRows,
                       metal::MetalBuffer outputTokens, metal::MetalBuffer tokens, metal::MetalBuffer positions,
                       metal::MetalBuffer lengths, std::span<const uint32_t> starts, uint32_t maskToken,
                       const DraftAttentionPlan &plan);
  // A row of contextKv holds its keys, then its values; both go to its position's slot of the ring.
  static void addContextPrefill(
      metal::CommandGraph &graph, metal::MetalBuffer contextKv,
      metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
      metal::MetalBuffer ropeSin, metal::MetalBuffer keys,
      metal::MetalBuffer values, uint32_t tokens, uint32_t startPosition,
      DraftAttentionShape shape, bool useRope = true);
  // `retained`: a GPU mask of a lane's rows of the step; the path's i-th goes to its start position + i.
  static void addContextCommit(
      metal::CommandGraph &graph, metal::MetalBuffer contextKv,
      metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
      metal::MetalBuffer ropeSin, const LaneTable &rings,
      metal::MetalBuffer retainedRows, metal::MetalBuffer laneRows,
      std::span<const uint32_t> startPositions, const StepRows &step,
      DraftAttentionShape shape, bool useRope = true);

  // A window holds each slot's context row as 4-bit codes, each 64 values with an fp16 scale and minimum.
  [[nodiscard]] static uint64_t contextWindowBytes(uint32_t width);
  static void addWindowStore(metal::CommandGraph &graph,
                             metal::MetalBuffer context,
                             metal::MetalBuffer window, uint32_t rows,
                             uint32_t startPosition, uint32_t width);
  // The first `rows` rows of the path a lane retained, its i-th at position startPosition + i.
  static void addWindowCommit(metal::CommandGraph &graph,
                              metal::MetalBuffer context,
                              metal::MetalBuffer window,
                              metal::MetalBuffer retained,
                              metal::MetalBuffer laneRows,
                              uint32_t contextRows, uint32_t rows,
                              uint32_t startPosition, uint32_t width);
  static void addWindowLoad(metal::CommandGraph &graph,
                            metal::MetalBuffer window,
                            metal::MetalBuffer context, uint32_t rows,
                            uint32_t startPosition, uint32_t width);
};

} // namespace splash::ops
