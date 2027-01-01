#include "metal/kernels/common/fixed_shapes.h"
#include "metal/kernels/shared/moe_few_routes.metal"

// moe_few_routes_rows (kernels/shared/moe_few_routes.metal) at one live row of one lane, which the scores know at
// compile time, so that their first loads wait for no parameters. Buffer 13 holds the record of the rest
// (common/fixed_shapes.h): the step's rows, the experts of a token, all experts and the gate/up pass's columns, then
// the down pass's, the lanes, whether the passes are chained, and the scale. The selection and the grouping take the
// live rows, one, from the lanes, which keeps their loops those of the general kernel.
[[max_total_threads_per_threadgroup(128)]] kernel void moe_few_routes_fixed(
    device const bfloat *input [[buffer(0)]], device const bfloat *router [[buffer(1)]],
    device coherent(device) float *partials [[buffer(2)]], device atomic_uint *arrivals [[buffer(3)]],
    device const float *bias [[buffer(4)]], device float *scores [[buffer(5)]], device uint *selected [[buffer(6)]],
    device float *routing_weights [[buffer(7)]], device MoeTileDescriptor *tiles [[buffer(8)]],
    device MoeTileCount *tile_count [[buffer(9)]], device uint *grouped_routes [[buffer(10)]],
    device uint *route_rows [[buffer(11)]], device const SplashLaneRows *lane_rows [[buffer(12)]],
    device const uint4 *record [[buffer(13)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const FixedRecord w = fixed_record(record, simd_group);
  MoeFewRoutesParams params{{w.low.x, w.low.y, 0, w.low.z, w.low.w, w.high.x, 0, w.high.y, w.high.z, 0},
                            1,
                            as_type<float>(w.high.w)};
  threadgroup uint arrival;
  MOE_FEW_MEMORY(1)
  moe_few::score_part<1, 4, moe_few::kSteps / 2>(input, router, partials, params, group, simd_group, lane, words);
  constexpr uint Groups = MOE_FEW_EXPERTS / MOE_FEW_COLUMNS / 4 * MOE_FEW_PARTS;
  if (!split_arrive_last(arrivals, Groups, simd_group * 32 + lane, &arrival)) return;
  split_release(arrivals, simd_group * 32 + lane);
  params.live = params.group.lanes;
  moe_few::route_step<1, 4>(partials, bias, lane_rows, params, simd_group, lane, routes, out);
}
#undef MOE_FEW_MEMORY
