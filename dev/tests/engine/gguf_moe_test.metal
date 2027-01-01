// The gate and up passes that a production gate/up pass runs in one, apart, each on the down pass's expert tile and in
// production flags: the production intermediate must be bitwise theirs.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/moe_formats.h"
#include "metal/kernels/common/moe_gguf_expert_tile.h"
#include "metal/kernels/common/quant_entries.h"
#include "metal/kernels/common/softcapped_swiglu.h"

template <class F> struct gguf_moe_test_format {
  template <class Body> void operator()(uint, Body body) const { body(F()); }
};

// A three-row expert followed by a different one, read as the chained down pass reads. The discarded rows of the 8-row
// matmul are written too, to expose any neighbour it read.
kernel void gguf_moe_test_partial(device coherent(device) bfloat *input [[buffer(0)]],
                                  device uchar *weights [[buffer(1)]], device uchar *meta [[buffer(2)]],
                                  device float *output [[buffer(3)]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup half stage[kStagedSimdgroupStage];
  threadgroup half2 table[kQuantPairTableEntries];
  auto acc = staged_accumulator<8, 32, 32>(input, 64, stage);
  gguf_zero(acc);
  staged_accumulate_any<8, 32, 32>(GGUF_FMT_BF1664, input, weights, weights, meta, 64, 0, stage, table,
                                   lane, lane, 0, 2, 0, acc, gguf_moe_test_format<FmtBF1664>(),
                                   moe_tile_input_rows<8, true>(3));
  gguf_elements(acc, [&](uint r, uint c, float v) { output[r * 32 + c] = v; });
}

// A grid lookup format's group by chunk (dequant32_chunks) and by entry (quant_entries.h).
kernel void gguf_moe_test_entries(device uchar *w0 [[buffer(0)]], device uchar *w1 [[buffer(1)]],
                                  device uchar *meta [[buffer(2)]], device half4 *chunks [[buffer(3)]],
                                  device half4 *entries [[buffer(4)]], constant uint2 &p [[buffer(5)]],
                                  uint2 at [[thread_position_in_grid]]) {
  quant_format_switch(p.x, [&](auto format) {
    using F = decltype(format);
    if constexpr (QuantEntries<F>::value) {
      const uint tile = at.y / QUANT_TILE_ROWS, row = at.y % QUANT_TILE_ROWS, g = at.x;
      device uchar *p0 = w0 + (ulong(tile * p.y + g) * QUANT_TILE_ROWS + row) * F::P0,
                   *p1 = w1 + (ulong(tile * p.y + g) * QUANT_TILE_ROWS + row) * F::P1;
      const typename F::Meta m = F::loadMeta(
          meta + (ulong(tile * (p.y / F::MetaGroups) + g / F::MetaGroups) * QUANT_TILE_ROWS + row) * F::MetaBytes);
      const ushort j = g % F::MetaGroups;
      const ulong out = (ulong(at.y) * p.y + g) * 8;
      dequant32_chunks<F>(F::load(p0, p1), m, j, nullptr, [&](ushort c, half4 lo, half4 hi) {
        chunks[out + c] = lo;
        chunks[out + 4 + c] = hi;
      });
      for (ushort l = 0; l < 4; ++l) {
        half4 lo, hi;
        QuantEntries<F>::decode(p0, p1, quant_entry_scale<F>(m, j, l), l, lo, hi);
        entries[out + 2 * l] = lo;
        entries[out + 2 * l + 1] = hi;
      }
    }
  });
}

// Out of line: inlined, the 32-row passes of every format computed wrongly on Apple9 under shader validation.
template <class F, ushort Rows, uint Shared, bool Up, class Activation>
__attribute__((noinline)) void gguf_moe_test_tile(device bfloat *input, device const MoeTileDescriptor *tiles,
                                                  device const uint *tile_count, device uchar *sw0, device uchar *sw1,
                                                  device uchar *smeta, device bfloat *output, device const bfloat *aux,
                                                  device const uint *slots, device const float *expert_scales,
                                                  constant MoeGgufExpertParams &p, constant ulong *chunks, uint2 group,
                                                  uint simd_lane, uint simd_group, threadgroup half *stage,
                                                  threadgroup half2 *tl) {
  moe_gguf_expert_tile<Rows, Shared, Up ? 1 : 0>(
      input, tiles, tile_count, sw0, sw1, smeta, slots, expert_scales, p, chunks, group, simd_lane, simd_group, stage, tl,
      [&](ulong o, float v) {
        if constexpr (Up && is_same<Activation, void>::value) output[o] = gguf_epilogue<EpUpWithGate>(v, aux, o);
        else if constexpr (Up) output[o] = bfloat(Activation::value(float(bfloat(v)), float(aux[o])));
        else output[o] = bfloat(v);
      },
      gguf_moe_test_format<F>());
}

// Each tile in its expert's format, the routed or the shared experts'.
template <ushort Rows, uint Shared, bool Up, class Activation = void>
kernel void gguf_moe_test_pass(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                               device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                               device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                               device bfloat *output [[buffer(6)]], device const bfloat *aux [[buffer(7)]],
                               device const uint *slots [[buffer(8)]], device const float *expert_scales [[buffer(9)]],
                               constant MoeGgufExpertParams &p [[buffer(10)]], constant ulong *chunks [[buffer(11)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const uint format = moe_shared_slice(tiles[t].expert, p.experts) < Shared ? p.shared_format : p.routed_format;
  moe_formats<2>()(format, [&](auto f) {
    gguf_moe_test_tile<decltype(f), Rows, Shared, Up, Activation>(input, tiles, tile_count, sw0, sw1, smeta, output,
                                                                  aux, slots, expert_scales, p, chunks, group,
                                                                  simd_lane, simd_group, stage, tl);
  });
}
using GgufMoeTestPass = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                             device uchar *, device uchar *, device bfloat *, device const bfloat *,
                             device const uint *, device const float *, constant MoeGgufExpertParams &,
                             constant ulong *, uint2, uint, uint);
template [[host_name("gguf_moe_test_m8_gate")]] kernel GgufMoeTestPass gguf_moe_test_pass<8, 1, false>;
template [[host_name("gguf_moe_test_m8_up")]] kernel GgufMoeTestPass gguf_moe_test_pass<8, 1, true>;
template [[host_name("gguf_moe_test_m16_gate")]] kernel GgufMoeTestPass gguf_moe_test_pass<16, 1, false>;
template [[host_name("gguf_moe_test_m16_up")]] kernel GgufMoeTestPass gguf_moe_test_pass<16, 1, true>;
template [[host_name("gguf_moe_test_m32_gate")]] kernel GgufMoeTestPass gguf_moe_test_pass<32, 1, false>;
template [[host_name("gguf_moe_test_m32_up")]] kernel GgufMoeTestPass gguf_moe_test_pass<32, 1, true>;
template [[host_name("gguf_moe_test_m8_gate_s2")]] kernel GgufMoeTestPass gguf_moe_test_pass<8, 2, false>;
template [[host_name("gguf_moe_test_m8_up_s2")]] kernel GgufMoeTestPass gguf_moe_test_pass<8, 2, true>;
template [[host_name("gguf_moe_test_m32_gate_s2")]] kernel GgufMoeTestPass gguf_moe_test_pass<32, 2, false>;
template [[host_name("gguf_moe_test_m32_up_s2")]] kernel GgufMoeTestPass gguf_moe_test_pass<32, 2, true>;
template [[host_name("gguf_moe_test_m8_gate_s0_softcap4_25")]] kernel GgufMoeTestPass gguf_moe_test_pass<8, 0, false>;
template [[host_name("gguf_moe_test_m8_up_s0_softcap4_25")]] kernel GgufMoeTestPass
    gguf_moe_test_pass<8, 0, true, SoftcappedSwiglu<4, 25>>;
template [[host_name("gguf_moe_test_m32_gate_s0_softcap4_25")]] kernel GgufMoeTestPass gguf_moe_test_pass<32, 0, false>;
template [[host_name("gguf_moe_test_m32_up_s0_softcap4_25")]] kernel GgufMoeTestPass
    gguf_moe_test_pass<32, 0, true, SoftcappedSwiglu<4, 25>>;
// DeepSeek-V4.1's clamped routing: its up passes; its gate passes are the plain ones.
template [[host_name("gguf_moe_test_m8_up_clamp10")]] kernel GgufMoeTestPass
    gguf_moe_test_pass<8, 1, true, ClampedSwiglu<10>>;
template [[host_name("gguf_moe_test_m16_up_clamp10")]] kernel GgufMoeTestPass
    gguf_moe_test_pass<16, 1, true, ClampedSwiglu<10>>;
template [[host_name("gguf_moe_test_m32_up_clamp10")]] kernel GgufMoeTestPass
    gguf_moe_test_pass<32, 1, true, ClampedSwiglu<10>>;
