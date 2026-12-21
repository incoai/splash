#pragma once

#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_paging.h"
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

// One page's bytes of keys (or values) and of their scales in one layer, and
// a (KV head, token)'s (kv_paging.h SplashKvFormat). A format that stores
// values at a width of their own (kv_paging.h SplashKvPlanes) has values'
// bytes of their own, TokenValueData and ValueData; any other's are Data's.
template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvPageBytes {
  static constexpr constant uint TokenData = splash_kv_data_bytes<CacheElement, HeadDim>();
  static constexpr constant uint TokenScale = splash_kv_scale_bytes<CacheElement, HeadDim>();
  static constexpr constant uint Data = KVHeads * SplashKvPageTokens * TokenData;
  static constexpr constant uint Scale = KVHeads * SplashKvPageTokens * TokenScale;
  static constexpr constant uint TokenValueData = splash_kv_data_bytes<CacheElement, HeadDim, true>();
  static constexpr constant uint ValueData = KVHeads * SplashKvPageTokens * TokenValueData;
};

// Where the layer `layer` of a pool of extents of extent_pages pages sits
// (abi/KvExtent.h splash_kv_layer), by a format's page bytes.
template <class Bytes> inline SplashKvLayer splash_kv_layer_of(uint extent_pages, uint layer) {
  if constexpr (Bytes::ValueData == Bytes::Data)
    return splash_kv_layer(extent_pages, Bytes::Data, Bytes::Scale, layer);
  else
    return splash_kv_layer(extent_pages, Bytes::Data, Bytes::ValueData, Bytes::Scale, layer);
}

// Where tensor `tensor` of a layer's first page sits in its region, by a
// format's page bytes.
template <class Bytes> inline ulong splash_kv_tensor_offset(uint extent_pages, uint tensor) {
  if constexpr (Bytes::ValueData == Bytes::Data)
    return splash_kv_offset(extent_pages, Bytes::Data, Bytes::Scale, 0, tensor, 0);
  else
    return splash_kv_offset(extent_pages, Bytes::Data, Bytes::ValueData, Bytes::Scale, 0, tensor, 0);
}

// One KV head's slab of each tensor of a page, its format's stored elements
// (each plane's, kv_paging.h SplashKvPlanes) and scales; a format without
// scales has none.
template <typename CacheElement> struct SplashKvPageTensors {
  device typename SplashKvPlanes<CacheElement>::Key *keys;
  device typename SplashKvPlanes<CacheElement>::Value *values;
  device typename SplashKvFormat<CacheElement>::Scale *key_scales;
  device typename SplashKvFormat<CacheElement>::Scale *value_scales;
};

// A page's slabs, by bytes of the format's: a head's slab of a tensor starts
// at its page's bytes and the heads' before it, a slab holding the head's
// rows of every token of the page, its scales likewise.
template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvAddressing {
  using Bytes = SplashKvPageBytes<KVHeads, HeadDim, CacheElement>;
  using Format = SplashKvFormat<CacheElement>;
  uint index_mask;
  uint layer_offset;
  uint head;
  ulong key_scales_offset;
  ulong values_offset;
  ulong value_scales_offset;

  SplashKvAddressing(SplashKvLayer kv, uint kv_head)
      : index_mask(kv.extent_pages == 1 ? 0u : SPLASH_KV_PAGE_INDEX_MASK),
        layer_offset(kv.offset), head(kv_head),
        key_scales_offset(splash_kv_tensor_offset<Bytes>(kv.extent_pages, SPLASH_KV_KEY_SCALES)),
        values_offset(splash_kv_tensor_offset<Bytes>(kv.extent_pages, SPLASH_KV_VALUES)),
        value_scales_offset(splash_kv_tensor_offset<Bytes>(kv.extent_pages, SPLASH_KV_VALUE_SCALES)) {}

  // A format of one element a dimension (INT8, BF16, rotated INT8) places
  // its slabs by the element index functions (kv_paging.h), whose elements
  // are its bytes a (KV head, token) over its element's; any other by those
  // bytes, a plane's own (a rotated format's of 4-bit codes).
  SplashKvPageTensors<CacheElement> page(SplashKvPage entry) const {
    using Stored = typename Format::Stored;
    using Scale = typename Format::Scale;
    using Key = typename SplashKvPlanes<CacheElement>::Key;
    using Value = typename SplashKvPlanes<CacheElement>::Value;
    // A single-page layout carries the page address itself, including its low bits.
    const uint index = uint(entry) & index_mask;
    device uchar *region = splash_kv_extent(entry, index) + layer_offset;
    SplashKvPageTensors<CacheElement> tensors{};
    if constexpr (splash_kv_element_per_dimension<CacheElement>()) {
      static_assert(Bytes::TokenData == HeadDim * sizeof(Stored) &&
                        (!Format::TokenScales || Bytes::TokenScale == sizeof(Scale)),
                    "an element a dimension and a scale a (KV head, token)");
      tensors.keys = reinterpret_cast<device Stored *>(region) + splash_kv_key_index<KVHeads, HeadDim>(index, head, 0, 0);
      tensors.values = reinterpret_cast<device Stored *>(region + values_offset) +
                       splash_kv_value_index<KVHeads, HeadDim>(index, head, 0, 0);
      if constexpr (Format::TokenScales) {
        const ulong scale_index = splash_q8_scale_index<KVHeads>(index, head, 0);
        tensors.key_scales = reinterpret_cast<device Scale *>(region + key_scales_offset) + scale_index;
        tensors.value_scales = reinterpret_cast<device Scale *>(region + value_scales_offset) + scale_index;
      }
    } else {
      const ulong data = ulong(index) * Bytes::Data + ulong(head) * SplashKvPageTokens * Bytes::TokenData;
      const ulong scale = ulong(index) * Bytes::Scale + ulong(head) * SplashKvPageTokens * Bytes::TokenScale;
      ulong value_data = data;
      if constexpr (Bytes::ValueData != Bytes::Data)
        value_data = ulong(index) * Bytes::ValueData + ulong(head) * SplashKvPageTokens * Bytes::TokenValueData;
      tensors.keys = reinterpret_cast<device Key *>(region + data);
      tensors.values = reinterpret_cast<device Value *>(region + values_offset + value_data);
      tensors.key_scales = reinterpret_cast<device Scale *>(region + key_scales_offset + scale);
      tensors.value_scales = reinterpret_cast<device Scale *>(region + value_scales_offset + scale);
    }
    return tensors;
  }
};
