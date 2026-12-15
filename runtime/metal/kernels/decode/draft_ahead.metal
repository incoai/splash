#include "metal/abi/DraftAttention.h"
#include "metal/abi/VerifyTree.h"

// The draft's inputs of the step after a verify, from what the verify left
// (DraftAheadParams): a thread a verify row of a lane, which writes the row's
// position, the row's token of the draft's block, and with the lane's first
// row the lane's cache length. A lane past the step's has a cache length of
// zero, unread; a count past a verify block, which no verify retains, reads
// no token.
kernel void draft_ahead(device const uint *retained [[buffer(0)]],
                        device const SplashLaneRows *lane_rows [[buffer(1)]],
                        device const uint *output_tokens [[buffer(2)]],
                        device uint *draft_tokens [[buffer(3)]],
                        device uint *draft_positions [[buffer(4)]],
                        device DraftAttentionBatchParams *attention [[buffer(5)]],
                        constant DraftAheadParams &params [[buffer(6)]],
                        uint thread_index [[thread_position_in_grid]]) {
  constexpr uint DraftRows = SPLASH_DRAFT_QUERY_ROWS, VerifyRows = SPLASH_TARGET_VERIFY_ROWS;
  const uint lane = thread_index / VerifyRows, row = thread_index % VerifyRows;
  if (lane >= SPLASH_MAXIMUM_BATCH_WIDTH)
    return;
  if (thread_index == 0) {
    attention->value_stride = params.value_stride;
    attention->lanes = params.lanes;
    attention->splits = params.splits;
  }
  if (lane >= params.lanes) {
    if (row == 0)
      attention->cache_length[lane] = 0;
    return;
  }
  const uint kept = retained[lane];
  const uint position = params.position[lane] + kept;
  draft_positions[lane * VerifyRows + row] = position + row;
  if (row == 0)
    attention->cache_length[lane] = position;
  if (row < DraftRows) {
    const uint source = lane_rows[lane].first + kept - 1;
    const bool anchor = row == 0 && kept && kept <= VerifyRows && source < params.output_rows;
    draft_tokens[lane * DraftRows + row] = anchor ? output_tokens[source] : params.mask_token;
  }
}
