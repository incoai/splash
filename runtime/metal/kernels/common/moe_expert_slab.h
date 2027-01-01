#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/abi/MoE.h"
#include "metal/abi/QuantFormat.h"
#include "metal/kernels/common/moe_expert_chunk.h"

// A tile's matmul may read rows past its live ones, which the scratch holds (ops::MoeScratch). An expert's tiles run
// one tile kind, or a route's output would depend on the order the grouping's atomics gave.

// Runs run(integral_constant<ushort, R>{}) for R = moe_matmul_rows(rows, Max).
template <ushort Max, typename Run>
inline void moe_live_rows(uint rows, Run run) {
  static_assert(Max <= 32, "expert tiles hold up to 32 rows");
  const uint matmul = moe_matmul_rows(rows, Max);
  if constexpr (8 < Max) {
    if (matmul == 8)
      return run(integral_constant<ushort, 8>{});
  }
  if constexpr (16 < Max) {
    if (matmul == 16)
      return run(integral_constant<ushort, 16>{});
  }
  run(integral_constant<ushort, Max>{});
}

// The shared slice `id` names, slices taking the ids from `first` on; a routed id wraps past every slice.
inline uint moe_shared_slice(uint id, uint first) { return id - first; }

// One tile's weights of an expert; w1 is the meta plane for formats without a second plane, as the host binds it.
struct MoeGgufSegment {
  device uchar *w0;
  device uchar *w1;
  device uchar *meta;
  uint format;
};

// The planes from row `row` on, of `groups` groups of 32 inputs a row.
inline MoeGgufSegment moe_gguf_planes(constant QuantFormat &f, uint format, device uchar *w0, device uchar *w1,
                                      device uchar *meta, ulong row, ulong groups) {
  return {w0 + row * groups * f.plane0_bytes, w1 + row * groups * f.plane1_bytes,
          meta + row * (groups / f.meta_groups) * f.meta_bytes, format};
}
template <uint Shared>
inline MoeGgufSegment moe_gguf_segment(uint expert, uint experts, uint input_size, uint output_size,
                                       uint routed_format, uint shared_format, uint slot_bytes,
                                       device const uint *slots, constant ulong *chunks, uint floor_slots,
                                       uint chunk_slots, uint projection, device uchar *shared_w0,
                                       device uchar *shared_w1, device uchar *shared_meta) {
  const uint slice = moe_shared_slice(expert, experts);
  if (slice < Shared) {
    constant QuantFormat &f = kQuantFormats[shared_format];
    return moe_gguf_planes(f, shared_format, shared_w0, shared_w1, shared_meta, ulong(slice) * output_size,
                           input_size / 32);
  }
  constant QuantFormat &f = kQuantFormats[routed_format];
  const MoeExpertChunk c = moe_expert_chunk(chunks, floor_slots, chunk_slots, slots[expert], projection);
  // A store's uniform slot keeps an expert's planes together, slot_bytes from the next slot's.
  if (slot_bytes) {
    const ulong at = ulong(c.local) * slot_bytes;
    return {c.w0 + at, c.w1 + at, c.meta + at, routed_format};
  }
  return moe_gguf_planes(f, routed_format, c.w0, c.w1, c.meta, ulong(c.local) * output_size, input_size / 32);
}

template <uint Shared>
inline MoeGgufSegment moe_gate_up_segment(bool up, uint expert, constant MoeGgufGateUpParams &p,
                                          device const uint *slots, constant ulong *chunks, device uchar *gsw0,
                                          device uchar *gsw1, device uchar *gsmeta, device uchar *usw0,
                                          device uchar *usw1, device uchar *usmeta) {
  if (up)
    return moe_gguf_segment<Shared>(expert, p.experts, p.input_size, p.output_size, p.up_routed_format,
                                    p.up_shared_format, p.routed_slot_bytes, slots, chunks, p.floor_slots,
                                    p.chunk_slots, 1, usw0, usw1, usmeta);
  return moe_gguf_segment<Shared>(expert, p.experts, p.input_size, p.output_size, p.gate_routed_format,
                                  p.gate_shared_format, p.routed_slot_bytes, slots, chunks, p.floor_slots,
                                  p.chunk_slots, 0, gsw0, gsw1, gsmeta);
}

// The scale of projection 0 (gate), 1 (up) or 2 (down) of a routed expert, `scales` being [3][experts]; 1 for a shared
// slice.
inline float moe_expert_scale(device const float *scales, uint expert, uint experts, uint projection) {
  return expert < experts ? scales[projection * experts + expert] : 1.0f;
}
