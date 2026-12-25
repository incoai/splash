// Test-only entry points expose the production dequantizer before matmul/output rounding: the staged tiles' of few rows
// and of 32 and more (wide), and the matrix tiles', a chunk at a time (direct).
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_staged.h"

// `Decode` writes group j of the meta unit at m, with its planes at p0 and p1, to dst.
#define DEQUANT_TEST(F, name, Decode) \
kernel void gguf_test_dequant_##name(device uchar *w0 [[buffer(0)]], \
    device uchar *w1 [[buffer(1)]], device uchar *meta [[buffer(2)]], \
    device half *output [[buffer(3)]], constant GgufDecodeParams &p [[buffer(4)]], \
    uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) { \
  threadgroup half2 lut[256]; \
  threadgroup half stage[32 * 32]; \
  quant_pair_table<F>(lut, lane, 32); \
  const uint groups = p.input_size / 32, row = tid / groups, g = tid % groups; \
  const ulong payload = quant_tile_index(row, g, groups); \
  const ulong header = quant_tile_index(row, g / F::MetaGroups, groups / F::MetaGroups); \
  device uchar *p0 = w0 + payload * F::P0, *p1 = w1 + payload * F::P1, *m = meta + header * F::MetaBytes; \
  const ushort j = g % F::MetaGroups; \
  threadgroup half *dst = stage + lane * 32; \
  Decode \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint i = 0; i < 32; ++i) output[ulong(tid) * 32 + i] = stage[lane * 32 + i]; \
}
#define DEQUANT_STAGED(F, Wide) dequant32<F, Wide>(F::load(p0, p1), F::loadMeta(m), j, lut, dst);
#define DEQUANT_DIRECT(F) \
  for (ushort c = 0; c < 4; ++c) { \
    const typename F::Chunk q = F::loadChunk(p0, p1, c); \
    half4 lo, hi; \
    dequant_chunk<F>(q, dequant_coef_at<F>(m, j, q), lut, lo, hi); \
    *((threadgroup half4 *)(dst + 4 * c)) = lo; *((threadgroup half4 *)(dst + 16 + 4 * c)) = hi; \
  }

#define DEQUANT_TESTS(F, name) \
  DEQUANT_TEST(F, name, DEQUANT_STAGED(F, false)) DEQUANT_TEST(F, wide_##name, DEQUANT_STAGED(F, true)) \
  DEQUANT_TEST(F, direct_##name, DEQUANT_DIRECT(F))
QUANT_FORMATS(DEQUANT_TESTS)
