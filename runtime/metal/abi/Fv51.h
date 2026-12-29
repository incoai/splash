#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Host/Metal ABI for Fermion Research Neutrino-2 (FV51MAC1 / fermion_v51_mac_v1)
// weights on Inkling-2-Mini (inkling2_loop).

struct Fv51R51Params {
  uint32_t rows;
  uint32_t width;       // 2304 or 3072
  uint32_t has_eora;    // 1 if eora_b runs alongside rotation
  uint32_t full_stride; // non-zero to also run 24-row sink projection into full_packed + 6528
};
static_assert(sizeof(Fv51R51Params) == 16, "Fv51R51Params is 16 bytes on both sides");

struct Fv51EmbedParams {
  uint32_t rows;
  uint32_t vocab_size; // 200058
  uint32_t tail_r;     // 7
  uint32_t _pad;
};
static_assert(sizeof(Fv51EmbedParams) == 16, "Fv51EmbedParams is 16 bytes on both sides");

struct Fv51LinearParams {
  uint32_t rows;
  uint32_t out_cols;
  uint32_t in_cols;
  uint32_t out_stride;
  uint32_t out_offset;
  uint32_t has_eora; // 1 to fuse EoRA A*t addition before writing
};
static_assert(sizeof(Fv51LinearParams) == 24, "Fv51LinearParams is 24 bytes on both sides");

struct Fv51AttnQkvParams {
  uint32_t rows;
  uint32_t full_stride; // 6592
  uint32_t has_eora;    // 1 for loop layers L06..L17
  uint32_t include_kv;  // 1 when inputs[0]==inputs[1]==inputs[2]
  uint32_t k_bits;      // 4 or 5
  uint32_t v_bits;      // 4 or 5
};
static_assert(sizeof(Fv51AttnQkvParams) == 24, "Fv51AttnQkvParams is 24 bytes on both sides");

struct Fv51MoeParams {
  uint32_t rows;
  uint32_t routes_per_row; // 8
  uint32_t out_cols;       // 2304
  uint32_t in_cols;        // 2304 for gu, 1152 for dn
};
static_assert(sizeof(Fv51MoeParams) == 16, "Fv51MoeParams is 16 bytes on both sides");

struct Fv51LmHeadParams {
  uint32_t rows;
  uint32_t tier_rows;
  uint32_t perm_offset;
  uint32_t vocab_stride; // 201024
  uint32_t vocab_tokens; // 200058
  uint32_t _pad;
};
static_assert(sizeof(Fv51LmHeadParams) == 24, "Fv51LmHeadParams is 24 bytes on both sides");
