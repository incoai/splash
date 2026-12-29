#pragma once
#include <metal_stdlib>
using namespace metal;

// (row, column) of a patch token where each four consecutive ones are a 2 x 2 merge block, the blocks in row order.
inline uint2 merge_block_position(uint token, uint grid_width) {
  constexpr ushort Merge = 2;
  const uint blocks_w = grid_width / Merge, block = token / (Merge * Merge), inner = token % (Merge * Merge);
  return uint2(block / blocks_w * Merge + inner / Merge, block % blocks_w * Merge + inner % Merge);
}
