#pragma once

// KV pages live in extents of equally many pages, which kernels reach only through a request's table entries. An
// extent's index plane follows every layer's K/V region.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"

// The 16 KiB-aligned GPU address of the page's extent, or of its index plane, with the page's index in the low bits; a
// single-page layer may use the page's own address.
typedef uint64_t SplashKvPage;
#define SPLASH_KV_PAGE_INDEX_BITS 14u
#define SPLASH_KV_PAGE_INDEX_MASK ((1u << SPLASH_KV_PAGE_INDEX_BITS) - 1u)
// The K/V entry of a page that holds only its blocks' index: reading through it faults on the null address.
#define SPLASH_KV_PAGE_ABSENT ((SplashKvPage)0)

// A row of a shared key-value latent (kv::Layout::latentRows) in `bits` a code: its codes, for 4-bit ones an int8 factor
// of the scale each 32 of them, the last SPLASH_KV_LATENT_ROPE values, which carry RoPE unnormalized, in bf16, then an
// fp32 scale a group. 576 values take 656 bytes in 8 bits and 416 in 4.
#define SPLASH_KV_LATENT_ROPE 64u
#define SPLASH_KV_LATENT_GROUP 128u
#define SPLASH_KV_LATENT_ROW_BYTES(head_dimension, bits)                                        \
  (((head_dimension) - SPLASH_KV_LATENT_ROPE) * (bits) / 8u +                                    \
   ((bits) < 8u ? ((head_dimension) - SPLASH_KV_LATENT_ROPE) / 32u : 0u) + 2u * SPLASH_KV_LATENT_ROPE + \
   ((head_dimension) - SPLASH_KV_LATENT_ROPE) / SPLASH_KV_LATENT_GROUP * 4u)
// The store's 32 simd lanes write whole scale groups, and whole factor groups of 4-bit codes, so a latent holds 128 to
// 4096 values in a power of two in 8 bits and 128 to 1024 in 4.
#define SPLASH_KV_LATENT_FITS(latent, bits)                                                     \
  ((latent) != 0u && (latent) % SPLASH_KV_LATENT_GROUP == 0u &&                                 \
   ((bits) < 8u ? 32u : SPLASH_KV_LATENT_GROUP) % ((latent) / 32u) == 0u)
// Whether a head takes a rotated format: the transform runs whole simdgroups of a power of two.
#define SPLASH_KV_ROTATION_FITS(dimension) ((dimension) % 32u == 0u && ((dimension) & ((dimension) - 1u)) == 0u)

// In the order of a layer's region of an extent; BF16's scales take zero bytes.
#define SPLASH_KV_KEYS 0u
#define SPLASH_KV_KEY_SCALES 1u
#define SPLASH_KV_VALUES 2u
#define SPLASH_KV_VALUE_SCALES 3u

inline uint32_t splash_kv_page_bytes(uint32_t data_bytes, uint32_t scale_bytes,
                                     uint32_t tensor) {
  return tensor % 2 ? scale_bytes : data_bytes;
}

// The overloads with value_bytes are for formats whose keys and values differ in width.
inline uint32_t splash_kv_page_bytes(uint32_t key_bytes, uint32_t value_bytes, uint32_t scale_bytes,
                                     uint32_t tensor) {
  return tensor % 2 ? scale_bytes : tensor ? value_bytes : key_bytes;
}

// In elements of a page's slab of the tensor: keys token-major, values dimension-major, one scale per (head, token).
inline uint64_t splash_kv_key_element(uint32_t head, uint32_t token,
                                      uint32_t dimension, uint32_t head_dimension) {
  return (uint64_t(head) * SPLASH_TARGET_KV_BLOCK_TOKENS + token) *
             head_dimension +
         dimension;
}

inline uint64_t splash_kv_value_element(uint32_t head, uint32_t token,
                                        uint32_t dimension, uint32_t head_dimension) {
  return (uint64_t(head) * head_dimension + dimension) *
             SPLASH_TARGET_KV_BLOCK_TOKENS +
         token;
}

// In INT8 blocks of four tokens: [32 dimensions][dimension % 8][dimension % 32 / 8][token], 16 bytes a matmul's lane.
inline uint64_t splash_kv_block_element(uint32_t head, uint32_t token,
                                        uint32_t dimension,
                                        uint32_t head_dimension) {
  return splash_kv_key_element(head, token / 4 * 4, 0, head_dimension) + dimension / 32 * 128 +
         dimension % 8 * 16 + dimension % 32 / 8 * 4 + token % 4;
}

inline uint64_t splash_kv_scale_element(uint32_t head, uint32_t token) {
  return uint64_t(head) * SPLASH_TARGET_KV_BLOCK_TOKENS + token;
}

// In bytes; a layer's region holds every page's keys, then their key scales, values and value scales.
inline uint64_t splash_kv_offset(uint32_t extent_pages, uint32_t data_bytes,
                                 uint32_t scale_bytes, uint32_t layer,
                                 uint32_t tensor, uint32_t index) {
  const uint64_t region =
      uint64_t(layer) * extent_pages * 2 * (uint64_t(data_bytes) + scale_bytes);
  const uint64_t before =
      (tensor + 1) / 2 * uint64_t(data_bytes) + tensor / 2 * uint64_t(scale_bytes);
  return region + extent_pages * before +
         uint64_t(index) * splash_kv_page_bytes(data_bytes, scale_bytes, tensor);
}

inline uint64_t splash_kv_offset(uint32_t extent_pages, uint32_t key_bytes, uint32_t value_bytes,
                                 uint32_t scale_bytes, uint32_t layer, uint32_t tensor, uint32_t index) {
  const uint64_t region =
      uint64_t(layer) * extent_pages * (uint64_t(key_bytes) + value_bytes + 2 * uint64_t(scale_bytes));
  const uint64_t before = (tensor > 0 ? uint64_t(key_bytes) : 0) + (tensor > 2 ? uint64_t(value_bytes) : 0) +
                          tensor / 2 * uint64_t(scale_bytes);
  return region + extent_pages * before +
         uint64_t(index) * splash_kv_page_bytes(key_bytes, value_bytes, scale_bytes, tensor);
}

struct SplashKvLayer {
  uint32_t extent_pages;
  uint32_t offset;
};

static_assert(sizeof(SplashKvLayer) == 8, "KV layer placement is 8 bytes on both sides");

inline SplashKvLayer splash_kv_layer(uint32_t extent_pages, uint32_t data_bytes,
                                     uint32_t scale_bytes, uint32_t layer) {
  return {extent_pages, uint32_t(splash_kv_offset(extent_pages, data_bytes, scale_bytes,
                                                  layer, SPLASH_KV_KEYS, 0))};
}

inline SplashKvLayer splash_kv_layer(uint32_t extent_pages, uint32_t key_bytes, uint32_t value_bytes,
                                     uint32_t scale_bytes, uint32_t layer) {
  return {extent_pages, uint32_t(splash_kv_offset(extent_pages, key_bytes, value_bytes, scale_bytes, layer,
                                                  SPLASH_KV_KEYS, 0))};
}

inline SplashKvPage splash_kv_page_entry(uint64_t extent_address, uint32_t index) {
  return extent_address | index;
}
