#include "metal/abi/KernelABI.h"
#include "metal/abi/SealKv.h"
#include "metal/kernels/common/seal_kv_decode.h"

// Reference layout probe for the shared decoder: one thread writes one value
// of one token from a packed K or V block. The fused attention path calls the
// same inline reconstruction directly into its matrix operands.
kernel void seal_kv_decode_reference(
    device const uchar *payload [[buffer(0)]], device const uchar *mean_codes [[buffer(1)]],
    device const ushort *mean_scale [[buffer(2)]], device const ushort *residual_scales [[buffer(3)]],
    device const bfloat *codebook [[buffer(4)]], device bfloat *output [[buffer(5)]],
    constant SplashSealKvDecodeParams &params [[buffer(6)]],
    uint2 group [[thread_position_in_grid]]) {
  if (params.payload_bits != 2 && params.payload_bits != 4) return;
  if (params.dimensions < 8 || params.dimensions % 4 ||
      params.payload_row_bytes != params.dimensions * params.payload_bits / 8 || group.x >= params.dimensions ||
      group.y >= 16)
    return;
  device const uchar *row = payload + ulong(group.y) * params.payload_row_bytes;
  output[ulong(group.y) * params.dimensions + group.x] = bfloat(splash_seal_kv_decode_value(
      row, params.dimensions, params.payload_bits, group.x, codebook, mean_codes, mean_scale,
      residual_scales + group.y));
}

// Materializes one compressed Page32 into a single reusable page scratch
// tensor. Attention calls the same inline helper in its page loop so this
// reference also pins the sidecar-to-page address arithmetic.
kernel void seal_kv_decode_page_reference(
    device const uchar *sidecar [[buffer(0)]],
    device const bfloat *codebook [[buffer(1)]],
    device bfloat *output [[buffer(2)]],
    constant SplashSealKvPageParams &params [[buffer(3)]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  if ((params.payload_bits != 2 && params.payload_bits != 4) ||
      params.dimensions < 8 || params.dimensions % 4 ||
      params.payload_row_bytes != params.dimensions * params.payload_bits / 8 ||
      params.token_record_bytes < params.payload_row_bytes ||
      params.block_bytes < params.mean_record_bytes + 16 * params.token_record_bytes)
    return;
  threadgroup bfloat page[32 * 256];
  splash_seal_kv_decode_page_role(sidecar, codebook, page, params,
                                  thread_index, 256);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint linear = thread_index; linear < 32 * params.dimensions; linear += 256)
    output[linear] = page[linear];
}
