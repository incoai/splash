#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_paging.h"
#include "metal/kernels/common/lane_table.h"
#include <metal_stdlib>

using namespace metal;

// One read at any width, as the host lists the tiles' sequences.
inline uint splash_attention_sequence_of_tile(constant SplashAttentionParams &params, uint tile) {
  return params.tile_sequence[tile];
}

// Which of its part's history splits place `p` is; the float hides the byte's range, which slows the page loops.
inline uint splash_attention_split_index(constant SplashAttentionSplits &splits, uint p) {
  return uint(float(splits.index[p]) + 0.5f);
}

inline device const SplashKvPage *splash_attention_page_table(constant ulong *page_tables,
                                                              constant SplashAttentionParams &params, uint s) {
  return splash_lane_buffer<const SplashKvPage>(page_tables, params.first_sequence + s);
}

// The bounds the host checks too (ops::PagedAttention).
inline bool splash_attention_rows_valid(constant SplashAttentionParams &params, constant SplashAttentionSequence &s) {
  return s.row_bound > 0 && s.row_bound <= SPLASH_PREFILL_TOKEN_BUDGET && s.chunk_stride >= s.row_bound &&
         s.chunk_stride <= SPLASH_PREFILL_TOKEN_BUDGET && s.chunk_stride % SPLASH_TARGET_KV_BLOCK_TOKENS == 0 &&
         ulong(s.committed_tokens) + s.row_bound <= ulong(SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS) &&
         s.page_table_entries >= (s.committed_tokens + s.row_bound + SplashKvPageTokens - 1) / SplashKvPageTokens &&
         params.kv.extent_pages > 0;
}

// Its first packed row and its count, 0 past the bounds.
struct SplashAttentionRows {
  uint first;
  uint rows;
};

inline SplashAttentionRows splash_attention_rows(device const SplashLaneRows *layout,
                                                 constant SplashAttentionParams &params, uint s) {
  const SplashLaneRows entry = layout[params.first_sequence + s];
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const uint rows = entry.rows - min(entry.rows, sequence.layout_row);
  if (rows > sequence.row_bound || ulong(entry.first) + entry.rows > params.rows)
    return {0, 0};
  return {entry.first + sequence.layout_row, rows};
}

// With last_rows only the sequence's last row is written, at the sequence's place among the command's.
struct SplashAttentionOutput {
  ulong packed;
  ulong output;
  bool writes;
};

inline SplashAttentionOutput splash_attention_output(constant SplashAttentionParams &params, uint s,
                                                     SplashAttentionRows rows, uint row) {
  const ulong packed = ulong(rows.first) + row;
  return {packed, params.last_rows ? ulong(params.first_sequence) + s : packed,
          row < rows.rows && (!params.last_rows || row + 1 == rows.rows)};
}
