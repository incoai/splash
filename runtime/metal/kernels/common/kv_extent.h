#pragma once

#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_paging.h"
#include "metal/kernels/common/kv_packed.h"
#include <metal_stdlib>

using namespace metal;

// Kernels reach a KV page through its entry (abi/KvExtent.h): the GPU address
// of the extent that holds it, with the page's index in the low bits. Every
// kernel that touches KV pages forms the pointers to one KV head's slab of
// each of a page's tensors in one layer the same way, with
// SplashKvAddressing: splash_kv_offset places the layer's regions in the
// extent, whose 64-bit offsets it adds to the extent's address, and the page
// index functions of kv_paging.h place the page and the head in each region.

inline uint splash_kv_page_index(SplashKvPage page) {
  return uint(page) & SPLASH_KV_PAGE_INDEX_MASK;
}

inline device uchar *splash_kv_extent(SplashKvPage page, uint index) {
  return reinterpret_cast<device uchar *>(page - index);
}

// The elements a token of a head's slab of a tensor of `Bits` holds of a
// page: a 4- or 5-bit tensor's codes and factors (kv_packed.h).
template <uint HeadDim, uint Bits> constexpr uint splash_kv_slab_dim() {
  return Bits >= 8 ? HeadDim : splash_kv_packed_token_bytes<HeadDim, Bits>();
}

// One page's bytes of keys, of values and of each one's scales in one layer.
template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvPageBytes {
  using Format = SplashKvFormat<CacheElement>;
  static constexpr constant bool Quantized = Format::Quantized;
  static constexpr constant uint Keys = KVHeads * SplashKvPageTokens *
                                        splash_kv_slab_dim<HeadDim, Format::KeyBits>() *
                                        sizeof(typename Format::Key);
  static constexpr constant uint Values = KVHeads * SplashKvPageTokens *
                                          splash_kv_slab_dim<HeadDim, Format::ValueBits>() *
                                          sizeof(typename Format::Value);
  static constexpr constant uint Scale =
      Quantized ? KVHeads * SplashKvPageTokens * sizeof(float) : 0;
};

// One KV head's slab of each tensor of a page; BF16 has no scales.
template <typename CacheElement> struct SplashKvPageTensors {
  device typename SplashKvFormat<CacheElement>::Key *keys;
  device typename SplashKvFormat<CacheElement>::Value *values;
  device float *key_scales;
  device float *value_scales;
};

// A format's pages are addressed by element: a head of HeadDim values holds
// HeadDim / KeyValues elements of keys a token and HeadDim / ValueValues of
// values (kv_paging.h SplashKvFormat), KeyDim and ValueDim, and a 4-bit
// or 5-bit tensor's slab adds its fifth bits and factors past them (KeySlab,
// ValueSlab).
template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvAddressing {
  using Bytes = SplashKvPageBytes<KVHeads, HeadDim, CacheElement>;
  using Format = SplashKvFormat<CacheElement>;
  static constexpr constant uint KeyDim = HeadDim / Format::KeyValues;
  static constexpr constant uint ValueDim = HeadDim / Format::ValueValues;
  static constexpr constant uint KeySlab = splash_kv_slab_dim<HeadDim, Format::KeyBits>();
  static constexpr constant uint ValueSlab = splash_kv_slab_dim<HeadDim, Format::ValueBits>();
  uint layer_offset;
  uint head;
  ulong key_scales_offset;
  ulong values_offset;
  ulong value_scales_offset;

  SplashKvAddressing(SplashKvLayer kv, uint kv_head)
      : layer_offset(kv.offset), head(kv_head),
        key_scales_offset(splash_kv_offset(kv.extent_pages, Bytes::Keys, Bytes::Values, Bytes::Scale,
                                           0, SPLASH_KV_KEY_SCALES, 0)),
        values_offset(splash_kv_offset(kv.extent_pages, Bytes::Keys, Bytes::Values, Bytes::Scale,
                                       0, SPLASH_KV_VALUES, 0)),
        value_scales_offset(splash_kv_offset(kv.extent_pages, Bytes::Keys, Bytes::Values,
                                             Bytes::Scale, 0,
                                             SPLASH_KV_VALUE_SCALES, 0)) {}

  SplashKvPageTensors<CacheElement> page(SplashKvPage entry) const {
    const uint index = splash_kv_page_index(entry);
    device uchar *region = splash_kv_extent(entry, index) + layer_offset;
    SplashKvPageTensors<CacheElement> tensors{};
    tensors.keys = reinterpret_cast<device typename Format::Key *>(region) +
                   splash_kv_key_index<KVHeads, KeySlab>(index, head, 0, 0);
    tensors.values = reinterpret_cast<device typename Format::Value *>(region + values_offset) +
                     splash_kv_value_index<KVHeads, ValueSlab>(index, head, 0, 0);
    if constexpr (Bytes::Quantized) {
      const ulong scale_index = splash_q8_scale_index<KVHeads>(index, head, 0);
      tensors.key_scales =
          reinterpret_cast<device float *>(region + key_scales_offset) + scale_index;
      tensors.value_scales =
          reinterpret_cast<device float *>(region + value_scales_offset) + scale_index;
    }
    return tensors;
  }
};
