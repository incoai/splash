#include "metal/abi/DraftAttention.h"
#include "metal/abi/VerifyTree.h"

// The draft's inputs of the step after a verify, a thread per verify row of each lane.
kernel void draft_ahead(device const uint *retained [[buffer(0)]],
                        device const SplashLaneRows *lane_rows [[buffer(1)]],
                        device const uint *output_tokens [[buffer(2)]],
                        device uint *draft_tokens [[buffer(3)]],
                        device uint *draft_positions [[buffer(4)]],
                        device DraftAttentionBatchParams *attention [[buffer(5)]],
                        constant DraftAheadParams &params [[buffer(6)]],
                        uint thread_index [[thread_position_in_grid]]) {
  constexpr uint VerifyRows = SPLASH_LONGEST_VERIFY_ROWS;
  const uint lane = thread_index / VerifyRows, row = thread_index % VerifyRows;
  if (thread_index == 0) {
    attention->value_stride = params.value_stride;
    attention->lanes = params.lanes;
    attention->splits = params.splits;
  }
  const uint kept = retained[lane];
  const uint position = params.position[lane] + kept;
  draft_positions[lane * VerifyRows + row] = position + row;
  if (row == 0)
    attention->cache_length[lane] = position;
  if (row < params.rows) {
    const uint source = lane_rows[lane].first + kept - 1;
    const bool anchor = row == 0 && kept && kept <= VerifyRows && source < params.output_rows;
    draft_tokens[lane * params.rows + row] = anchor ? output_tokens[source] : params.mask_token;
  }
}
