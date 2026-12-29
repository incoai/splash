#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"

// A packed row holds each head's queries, then its gate; with GatesAfterQueries every head's queries, then their gates.
template <uint QHeads, uint KHeads, uint HeadDim, bool Gated, bool Table, bool GatesAfterQueries = false>
inline void splash_attention_output_row(bfloat value, device const bfloat *packed_qkv, device bfloat *hidden,
                                        device bfloat *table, device float *sums, ulong packed, ulong output,
                                        uint query_head, uint dimension, bool writes, threadgroup bfloat *pairs) {
  constexpr uint Width = QHeads * HeadDim;
  static_assert(HeadDim % 64 == 0, "a head's elements fill whole simdgroups of pairs");
  bfloat element = value;
  if constexpr (Gated) {
    constexpr uint PackedStride = QHeads * 2 * HeadDim + 2 * KHeads * HeadDim;
    if (writes) {
      // Each layout keeps its own index: an offset common to both narrows the default's 64-bit sum.
      const float gate =
          GatesAfterQueries
              ? float(packed_qkv[packed * PackedStride + (QHeads + query_head) * HeadDim + dimension])
              : float(packed_qkv[packed * PackedStride + query_head * 2 * HeadDim + HeadDim + dimension]);
      element = bfloat(float(value) * splash_sigmoid(gate));
    }
  }
  if (writes)
    hidden[output * Width + query_head * HeadDim + dimension] = element;
  if constexpr (Table) {
    pairs[dimension] = element;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (writes && dimension < HeadDim / 2) {
      const uint first = query_head * HeadDim + 2 * dimension;
      gguf_sg::Table16::write(table + output / 8 * Width * 8,
                              sums + output / 8 * gguf_sg::Table16::sums_per_tile(Width), Width, first / 64,
                              output % 8, dimension % 32, pairs[2 * dimension], pairs[2 * dimension + 1]);
    }
  }
}
