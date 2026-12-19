#pragma once
#include <metal_stdlib>
using namespace metal;

// The (column tile, row group) of threadgroup x of a grid `width` wide of column tiles by `groups` row groups: the
// groups of a column tile lie side by side, so that its weights stream from DRAM once for all of them, or for each
// `block` of them where that is fewer: every column tile of one block of groups then comes before the next's, whose
// rows stay cached for all the column tiles.
inline uint2 row_group_walk(uint x, uint width, uint groups, uint block) {
  if (block == 0 || block >= groups) return uint2(x / groups, x % groups);
  const uint each = width / groups * block, b = x / each, rest = x % each, across = min(block, groups - b * block);
  return uint2(rest / across, b * block + rest % across);
}
