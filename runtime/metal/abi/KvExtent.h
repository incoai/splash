#pragma once

// Where KV pages live, shared by the host and the kernels. A pool's pages sit
// in extents: ordinary shared Metal buffers that all hold the same number of
// pages, allocated when the pool grows; an empty one is released by the next
// reclaim pass between commands. With a block index, an extent holds its
// pages' index after every layer's K/V region, as its index plane, and an
// extent of pages that hold only their index (kv::PageForm::Index) holds only
// that plane. Kernels reach extents only through the page entries of a
// request's tables, never through a bound buffer: a page table's entries reach
// the pages' K/V, an index table's their index plane.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"

// One KV page as kernels address it: the GPU address of the extent that holds
// it, or of its index plane, 16 KiB-aligned, with the page's index in the
// extent in the low bits. A single-page layer (extent_pages == 1) can
// instead use the page's address directly, with no index bits.
typedef uint64_t SplashKvPage;
#define SPLASH_KV_PAGE_INDEX_BITS 14u
#define SPLASH_KV_PAGE_INDEX_MASK ((1u << SPLASH_KV_PAGE_INDEX_BITS) - 1u)
// The K/V entry of a page that holds only its blocks' index (kv::PageForm::
// Index): no K/V to reach. A kernel that reads through it faults, loudly, on
// the null address; the target's dense-history rule keeps every read that
// goes through a page table off such pages.
#define SPLASH_KV_PAGE_ABSENT ((SplashKvPage)0)

// The dimension of the KV heads of Qwen3.5's pages, the default of the
// element functions below. A layout holds its own (kv::Layout::
// headDimension); a kernel takes its own as a template value, HeadDim
// (kernels/common/kv_paging.h).
#define SPLASH_KV_HEAD_DIMENSION 256u

// A row of a page whose row a token is both its key and its value
// (kv::Layout::sharedKeyValue, absorbed latent attention) in a quantized
// format of one width `bits` for keys and values (kv::Layout::latentRows):
// the key's first head_dimension - SPLASH_KV_LATENT_ROPE values, its latent,
// as codes; for 4-bit codes an int8 factor of the scale for each 32 of them;
// the last SPLASH_KV_LATENT_ROPE (the unnormalized RoPE part) as bf16; then
// an fp32 scale for each SPLASH_KV_LATENT_GROUP latent values, their largest
// magnitude over 127. INT8 and Rotated8 store a code a byte, the value times
// 127 over that magnitude, rounded to even; Rotated4 two codes a byte, those
// of the format's pages (kv_packed.h) at the group's scale. A rotated format
// stores the latent rotated (kv_rotation.h), the RoPE part as it is
// (kernels/common/kv_latent.h). 576-wide keys take 656 bytes in 8 bits and
// 416 in 4, 16-byte aligned.
#define SPLASH_KV_LATENT_ROPE 64u
#define SPLASH_KV_LATENT_GROUP 128u
#define SPLASH_KV_LATENT_ROW_BYTES(head_dimension, bits)                                        \
  (((head_dimension) - SPLASH_KV_LATENT_ROPE) * (bits) / 8u +                                    \
   ((bits) < 8u ? ((head_dimension) - SPLASH_KV_LATENT_ROPE) / 32u : 0u) + 2u * SPLASH_KV_LATENT_ROPE + \
   ((head_dimension) - SPLASH_KV_LATENT_ROPE) / SPLASH_KV_LATENT_GROUP * 4u)
// Whether rows of a latent this wide are stored in `bits`: whole scale
// groups, each stored by whole lanes of a simdgroup's 32, and for 4 bits
// each factor group of 32 codes too (splash_kv_latent_store), so a latent of
// 128 to 4096 values in a power of two in 8 bits and 128 to 1024 in 4. The
// host admits a layout (kv::Layout::latentRows) and the store compiles by
// this one rule.
#define SPLASH_KV_LATENT_FITS(latent, bits)                                                     \
  ((latent) != 0u && (latent) % SPLASH_KV_LATENT_GROUP == 0u &&                                 \
   ((bits) < 8u ? 32u : SPLASH_KV_LATENT_GROUP) % ((latent) / 32u) == 0u)

// Whether a head this wide takes a rotated format (kv::rotated): its
// transform (splash_kv_hadamard) runs whole simdgroups of a power of two.
#define SPLASH_KV_ROTATION_FITS(dimension) ((dimension) % 32u == 0u && ((dimension) & ((dimension) - 1u)) == 0u)

// The tensors of a layer, in the order they sit in its region of an extent.
// BF16 has no scales: their bytes are zero.
#define SPLASH_KV_KEYS 0u
#define SPLASH_KV_KEY_SCALES 1u
#define SPLASH_KV_VALUES 2u
#define SPLASH_KV_VALUE_SCALES 3u

// The bytes one page holds of one tensor of one layer: data_bytes for keys
// and values, scale_bytes for their scales.
inline uint32_t splash_kv_page_bytes(uint32_t data_bytes, uint32_t scale_bytes,
                                     uint32_t tensor) {
  return tensor % 2 ? scale_bytes : data_bytes;
}

// The same of a format that stores keys and values at widths of their own
// (a rotated format's, kv::Layout::valueBytesPerLayerPage): key_bytes and
// value_bytes for each. With value_bytes data_bytes it is the above.
inline uint32_t splash_kv_page_bytes(uint32_t key_bytes, uint32_t value_bytes, uint32_t scale_bytes,
                                     uint32_t tensor) {
  return tensor % 2 ? scale_bytes : tensor ? value_bytes : key_bytes;
}

// Where one element of one KV head sits in a page's slab of a tensor, in
// elements, for `token` of the page's SPLASH_TARGET_KV_BLOCK_TOKENS, in heads
// of head_dimension dimensions: keys token-major, values dimension-major, and
// one scale per (head, token) for either of them.
inline uint64_t splash_kv_key_element(uint32_t head, uint32_t token,
                                      uint32_t dimension,
                                      uint32_t head_dimension = SPLASH_KV_HEAD_DIMENSION) {
  return (uint64_t(head) * SPLASH_TARGET_KV_BLOCK_TOKENS + token) *
             head_dimension +
         dimension;
}

inline uint64_t splash_kv_value_element(uint32_t head, uint32_t token,
                                        uint32_t dimension,
                                        uint32_t head_dimension = SPLASH_KV_HEAD_DIMENSION) {
  return (uint64_t(head) * head_dimension + dimension) *
             SPLASH_TARGET_KV_BLOCK_TOKENS +
         token;
}

inline uint64_t splash_kv_scale_element(uint32_t head, uint32_t token) {
  return uint64_t(head) * SPLASH_TARGET_KV_BLOCK_TOKENS + token;
}

// Where one tensor of one page of one layer sits in its extent, in bytes.
// Every extent of a pool holds extent_pages pages. Per attention layer a
// region holds the keys of every page, then their key scales, values and
// value scales.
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

// The same with keys and values of their own widths.
inline uint64_t splash_kv_offset(uint32_t extent_pages, uint32_t key_bytes, uint32_t value_bytes,
                                 uint32_t scale_bytes, uint32_t layer, uint32_t tensor, uint32_t index) {
  const uint64_t region =
      uint64_t(layer) * extent_pages * (uint64_t(key_bytes) + value_bytes + 2 * uint64_t(scale_bytes));
  const uint64_t before = (tensor > 0 ? uint64_t(key_bytes) : 0) + (tensor > 2 ? uint64_t(value_bytes) : 0) +
                          tensor / 2 * uint64_t(scale_bytes);
  return region + extent_pages * before +
         uint64_t(index) * splash_kv_page_bytes(key_bytes, value_bytes, scale_bytes, tensor);
}

// Where one attention layer sits in every extent of a pool: its region
// begins `offset` bytes into each extent.
struct SplashKvLayer {
  uint32_t extent_pages;
  uint32_t offset;
};

static_assert(sizeof(SplashKvLayer) == 8, "KV layer placement is 8 bytes on both sides");

// The placement of `layer` in a pool of extents of extent_pages pages.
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

// The entry of the page at `index` of the extent whose GPU address is
// extent_address.
inline SplashKvPage splash_kv_page_entry(uint64_t extent_address, uint32_t index) {
  return extent_address | index;
}
