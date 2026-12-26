#pragma once
#include "metal/abi/RoutedLora.h"
#include "metal/abi/VerifyTree.h"
#include <metal_stdlib>
using namespace metal;

inline uint routed_lora_owner(uint grouped, constant RoutedLoraParams &p, constant ulong *addresses) {
  device const uint *routes = reinterpret_cast<device const uint *>(addresses[p.addressBase + 2 * SPLASH_MAXIMUM_BATCH_WIDTH + 1]);
  const uint route = routes[grouped];
  if (route == ~0u) return p.ownerCount;
  const uint row = route / p.base.routes_per_row;
  if (p.lanes) {
    device const SplashLaneRows *lanes = reinterpret_cast<device const SplashLaneRows *>(addresses[p.addressBase + 2 * SPLASH_MAXIMUM_BATCH_WIDTH + 2]);
    for (uint i = 0; i < p.lanes; ++i)
      if (row >= lanes[i].first && row - lanes[i].first < lanes[i].rows) return i;
  } else {
    for (uint i = 0; i < p.ownerCount; ++i)
      if (row >= p.rowBegin[i] && row < p.rowEnd[i]) return i;
  }
  return p.ownerCount;
}

inline float routed_lora_apply(uint projection, uint grouped, uint expert, uint column, float base,
                               constant RoutedLoraParams &p, constant ulong *addresses) {
  if (expert >= p.base.experts) return base;
  const uint owner = routed_lora_owner(grouped, p, addresses);
  if (owner >= p.ownerCount || !(p.presentMask & (uint64_t{1} << owner))) return base;
  device const uchar *weights = reinterpret_cast<device const uchar *>(addresses[p.addressBase + 2 * owner]);
  device const RoutedLoraEntry *entries = reinterpret_cast<device const RoutedLoraEntry *>(addresses[p.addressBase + 2 * owner + 1]);
  const RoutedLoraEntry entry = entries[projection * p.base.experts + expert];
  if (!entry.rank) return base;
  device const uchar *b = weights + entry.bOffset;
  device const float *scratch = reinterpret_cast<device const float *>(addresses[p.addressBase + 2 * SPLASH_MAXIMUM_BATCH_WIDTH] + p.rankOffset);
  const ulong offset = (ulong(projection) * p.groupedRows + grouped) * p.maxRank;
  float sum = 0.0f;
  for (uint r = 0; r < entry.rank; ++r)
    sum += ((entry.floatFactors & 2) ? reinterpret_cast<device const float *>(b)[ulong(column) * entry.rank + r] :
            float(reinterpret_cast<device const bfloat *>(b)[ulong(column) * entry.rank + r])) * scratch[offset + r];
  const float ratio = entry.ratioOffset ? reinterpret_cast<device const float *>(weights + entry.ratioOffset)[column] : 1.0f;
  const float bias = entry.biasOffset ? reinterpret_cast<device const float *>(weights + entry.biasOffset)[column] : 0.0f;
  return ratio * (base + sum) + bias;
}
