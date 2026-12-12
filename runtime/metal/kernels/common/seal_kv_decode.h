#pragma once

#include <metal_stdlib>

using namespace metal;

// One reconstructed CPTC value from a tightly packed circular stream. The
// 10-bit window may wrap at the end of the D-value row, as specified by
// SealKV Appendix F, Equation (8).
inline float splash_seal_kv_cptc(device const uchar *payload, uint dimensions, uint payload_bits,
                                 uint dimension, device const bfloat *codebook) {
  const uint total_bits = dimensions * payload_bits;
  const uint first_bit = dimension * payload_bits;
  const uint byte_count = total_bits >> 3;
  const uint byte = first_bit >> 3;
  const uint shift = first_bit & 7u;
  // D is a multiple of four and b is 2 or 4, so the circular stream is byte
  // aligned. A 10-bit window needs at most three bytes; wrapping the byte
  // indices preserves the paper's circular tail-biting reconstruction while
  // avoiding ten dependent bit loads and integer divisions per value.
  const uint next = byte + 1u == byte_count ? 0u : byte + 1u;
  const uint after_next = next + 1u == byte_count ? 0u : next + 1u;
  const uint packed = uint(payload[byte]) | (uint(payload[next]) << 8) |
                      (uint(payload[after_next]) << 16);
  const uint window = (packed >> shift) & 0x3ffu;
  return float(codebook[window]);
}

inline float splash_seal_kv_decode_value(device const uchar *payload, uint dimensions, uint payload_bits,
                                         uint dimension, device const bfloat *codebook,
                                         device const uchar *mean_codes, device const ushort *mean_scale,
                                         device const ushort *residual_scale) {
  const uchar packed_mean = mean_codes[dimension >> 1];
  const uint mean_code = dimension & 1u ? packed_mean >> 4 : packed_mean & 0x0fu;
  const float mean = as_type<float>(uint(*mean_scale) << 16) * (float(mean_code) - 8.0f);
  const float scale = as_type<float>(uint(*residual_scale) << 16);
  return scale * splash_seal_kv_cptc(payload, dimensions, payload_bits, dimension, codebook) + mean;
}

inline void splash_seal_kv_decode_page_role(
    device const uchar *sidecar, device const bfloat *codebook,
    threadgroup bfloat *output, constant SplashSealKvPageParams &params,
    uint thread_index, uint threads) {
  const uint values = 32u * params.dimensions;
  for (uint linear = thread_index; linear < values; linear += threads) {
    const uint token = linear / params.dimensions;
    const uint dimension = linear - token * params.dimensions;
    const uint block = token >> 4;
    const uint block_token = token & 15u;
    const ulong block_base = params.page_offset + ulong(block) * params.block_bytes;
    const ulong token_base = block_base + params.mean_record_bytes +
                             ulong(block_token) * params.token_record_bytes;
    const device uchar *payload = sidecar + token_base + params.code_offset;
    const device uchar *mean_codes = sidecar + block_base + params.mean_codes_offset;
    const device ushort *mean_scale = reinterpret_cast<device const ushort *>(
        sidecar + block_base + params.mean_scale_offset);
    const device ushort *residual_scale = reinterpret_cast<device const ushort *>(
        sidecar + token_base + params.residual_scale_offset);
    output[linear] = bfloat(splash_seal_kv_decode_value(
        payload, params.dimensions, params.payload_bits, dimension, codebook,
        mean_codes, mean_scale, residual_scale));
  }
}
