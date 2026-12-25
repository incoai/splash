#pragma once

#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_paging.h"
#include <metal_stdlib>

using namespace metal;

inline uint splash_kv_page_index(SplashKvPage page) {
  return uint(page) & SPLASH_KV_PAGE_INDEX_MASK;
}

inline device uchar *splash_kv_extent(SplashKvPage page, uint index) {
  return reinterpret_cast<device uchar *>(page - index);
}

// Of keys (or values) and of their scales: a page's in one layer, and a (KV head, token)'s.
template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvPageBytes {
  static constexpr constant uint TokenData = splash_kv_data_bytes<CacheElement, HeadDim>();
  static constexpr constant uint TokenScale = splash_kv_scale_bytes<CacheElement, HeadDim>();
  static constexpr constant uint Data = KVHeads * SplashKvPageTokens * TokenData;
  static constexpr constant uint Scale = KVHeads * SplashKvPageTokens * TokenScale;
  static constexpr constant uint TokenValueData = splash_kv_data_bytes<CacheElement, HeadDim, true>();
  static constexpr constant uint ValueData = KVHeads * SplashKvPageTokens * TokenValueData;
};

template <class Bytes> inline SplashKvLayer splash_kv_layer_of(uint extent_pages, uint layer) {
  if constexpr (Bytes::ValueData == Bytes::Data)
    return splash_kv_layer(extent_pages, Bytes::Data, Bytes::Scale, layer);
  else
    return splash_kv_layer(extent_pages, Bytes::Data, Bytes::ValueData, Bytes::Scale, layer);
}

template <class Bytes> inline ulong splash_kv_tensor_offset(uint extent_pages, uint tensor) {
  if constexpr (Bytes::ValueData == Bytes::Data)
    return splash_kv_offset(extent_pages, Bytes::Data, Bytes::Scale, 0, tensor, 0);
  else
    return splash_kv_offset(extent_pages, Bytes::Data, Bytes::ValueData, Bytes::Scale, 0, tensor, 0);
}

// One KV head's slab of each tensor of a page; a format without scales has none.
template <typename CacheElement> struct SplashKvPageTensors {
  device typename SplashKvPlanes<CacheElement>::Key *keys;
  device typename SplashKvPlanes<CacheElement>::Value *values;
  device typename SplashKvFormat<CacheElement>::Scale *key_scales;
  device typename SplashKvFormat<CacheElement>::Scale *value_scales;
};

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

  // A format of one element a dimension is placed by elements, any other by bytes.
  SplashKvPageTensors<CacheElement> page(SplashKvPage entry) const {
    using Stored = typename Format::Stored;
    using Scale = typename Format::Scale;
    using Key = typename SplashKvPlanes<CacheElement>::Key;
    using Value = typename SplashKvPlanes<CacheElement>::Value;
    // A single-page layout's entry is the page address itself, low bits included.
    const uint index = uint(entry) & index_mask;
    device uchar *region = splash_kv_extent(entry, index) + layer_offset;
    SplashKvPageTensors<CacheElement> tensors{};
    if constexpr (splash_kv_element_per_dimension<CacheElement>()) {
      static_assert(Bytes::TokenData == HeadDim * sizeof(Stored) &&
                        (!Format::TokenScales || Bytes::TokenScale == sizeof(Scale)),
                    "an element a dimension and a scale a (KV head, token)");
      constexpr ulong Tokens = ulong(KVHeads) * SplashKvPageTokens;
      const ulong first = ulong(index) * (Tokens * HeadDim) + splash_kv_key_element(head, 0, 0, HeadDim);
      tensors.keys = reinterpret_cast<device Stored *>(region) + first;
      tensors.values = reinterpret_cast<device Stored *>(region + values_offset) + first;
      if constexpr (Format::TokenScales) {
        const ulong scale_index = ulong(index) * Tokens + splash_kv_scale_element(head, 0);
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
