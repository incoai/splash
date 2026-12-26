#pragma clang fp reassociate(off)
#include "metal/kernels/common/routed_lora.h"

// Each dispatch covers the grouped tiles of one of gate, up, and down.
// The routed tile's expert is logical, independent of its residency slot.
kernel void routed_lora_ax(device const bfloat *input [[buffer(0)]],
                           device const MoeTileDescriptor *tiles [[buffer(1)]],
                           device const uint *count [[buffer(2)]],
                           constant RoutedLoraParams &p [[buffer(3)]],
                           constant ulong *addresses [[buffer(4)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  const uint t = moe_first_tile(count, p.base.tiles) + group.y;
  if (t >= moe_end_tile(count, p.base.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  if (tile.expert >= p.base.experts) return;
  const uint projection = p.projectionOffset + group.x;
  device const uint *routes = reinterpret_cast<device const uint *>(addresses[p.addressBase + 2 * SPLASH_MAXIMUM_BATCH_WIDTH + 1]);
  device float *scratch = reinterpret_cast<device float *>(addresses[p.addressBase + 2 * SPLASH_MAXIMUM_BATCH_WIDTH] + p.rankOffset);
  for (uint i = tid; i < tile.rows * p.maxRank; i += 256) {
    const uint grouped = tile.first_row + i / p.maxRank, rank = i % p.maxRank;
    const uint owner = routed_lora_owner(grouped, p, addresses);
    if (owner >= p.ownerCount || !(p.presentMask & (uint64_t{1} << owner))) continue;
    device const uchar *weights = reinterpret_cast<device const uchar *>(addresses[p.addressBase + 2 * owner]);
    device const RoutedLoraEntry *entries = reinterpret_cast<device const RoutedLoraEntry *>(addresses[p.addressBase + 2 * owner + 1]);
    const RoutedLoraEntry entry = entries[projection * p.base.experts + tile.expert];
    if (rank >= entry.rank) continue;
    const uint row = projection == 2 || !p.base.input_rows ? grouped : routes[grouped] / p.base.routes_per_row;
    device const uchar *a = weights + entry.aOffset;
    device const bfloat *x = input + ulong(row) * entry.inputSize;
    float sum = 0.0f;
    for (uint k = 0; k < entry.inputSize; ++k) {
      const ulong at = ulong(rank) * entry.inputSize + k;
      const float value = (entry.floatFactors & 1) ? reinterpret_cast<device const float *>(a)[at] :
                          float(reinterpret_cast<device const bfloat *>(a)[at]);
      sum += value * float(x[k]);
    }
    scratch[(ulong(projection) * p.groupedRows + grouped) * p.maxRank + rank] = sum;
  }
}
