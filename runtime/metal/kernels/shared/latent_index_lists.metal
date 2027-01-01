#include "metal/kernels/common/latent_index_lists.h"

// A decode step's index scores, selection and key lists in one dispatch
// (metal/abi/LatentIndexLists.h).

// Grid (rows, threadgroups of a row's tiles).
[[max_total_threads_per_threadgroup(LATENT_LISTS_THREADS)]] kernel void latent_index_lists(
    device const bfloat *q [[buffer(0)]], device const float *weights [[buffer(1)]],
    device const SplashKvPage *pages [[buffer(2)]], device const uint *positions [[buffer(3)]],
    device coherent(device) float *scores [[buffer(4)]], device const uint *limits [[buffer(5)]],
    device const uint *kept [[buffer(6)]], device coherent(device) uint *highest [[buffer(7)]],
    device uint *selected [[buffer(8)]], device uint *indices [[buffer(9)]], device uint *counts [[buffer(10)]],
    device atomic_uint *arrivals [[buffer(11)]], constant LatentListsParams &p [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  using namespace latent_lists;
  threadgroup float row_weights[kRowWeights], dots[kDots];
  threadgroup uint head_spans[kHeads], key_spans[kSimdgroups * kTile];
  threadgroup atomic_uint bins[2 * kBins];
  threadgroup uint shares[kShares<LATENT_LISTS_THREADS>], listed[kLists], arrival;
  score_and_list(q, weights, pages, positions, scores, limits, kept, highest, selected, indices, counts, arrivals, p,
                 group.x, group.y, lane, sg, row_weights, dots, head_spans, key_spans, bins, shares, listed, &arrival);
}
