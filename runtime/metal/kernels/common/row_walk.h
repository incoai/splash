#pragma once
#include <metal_stdlib>
using namespace metal;

// The (column tile, row group) of threadgroup x: a column tile's groups, or each `block` of them, lie side by side, so
// that its weights stream from DRAM once for all of them.
inline uint2 row_group_walk(uint x, uint width, uint groups, uint block) {
  if (block == 0 || block >= groups) return uint2(x / groups, x % groups);
  const uint each = width / groups * block, b = x / each, rest = x % each, across = min(block, groups - b * block);
  return uint2(rest / across, b * block + rest % across);
}
