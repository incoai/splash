#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Decode one completed SealKV role block (keys or values) against the shared
// BF16 CPTC codebook. The row payloads are tightly packed and LSB-first.
struct SplashSealKvDecodeParams {
  uint32_t dimensions;
  uint32_t payload_bits;
  uint32_t payload_row_bytes;
};

static_assert(sizeof(SplashSealKvDecodeParams) == 12, "SealKV decode parameters are shared with Metal");

// One tensor (K or V) of a 32-token cache page reconstructed from its two
// adjacent 16-token SealKV blocks. Offsets are relative to each block and to
// each token record, allowing K and V to use different payload widths.
struct SplashSealKvPageParams {
  uint64_t page_offset;
  uint32_t dimensions;
  uint32_t payload_bits;
  uint32_t block_bytes;
  uint32_t mean_record_bytes;
  uint32_t token_record_bytes;
  uint32_t payload_row_bytes;
  uint32_t mean_scale_offset;
  uint32_t mean_codes_offset;
  uint32_t code_offset;
  uint32_t residual_scale_offset;
};

static_assert(sizeof(SplashSealKvPageParams) == 48,
              "SealKV page parameters are shared with Metal");
