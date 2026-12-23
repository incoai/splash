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
// a (KV head, token)'s (kv_paging.h SplashKvFormat).
template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvPageBytes {
  static constexpr constant uint TokenData = splash_kv_data_bytes<CacheElement, HeadDim>();
  static constexpr constant uint TokenScale = splash_kv_scale_bytes<CacheElement, HeadDim>();
  static constexpr constant uint Data = KVHeads * SplashKvPageTokens * TokenData;
  static constexpr constant uint Scale = KVHeads * SplashKvPageTokens * TokenScale;
};

// One KV head's slab of each tensor of a page, its format's stored elements
// and scales; a format without scales has none.
template <typename CacheElement> struct SplashKvPageTensors {
  device typename SplashKvFormat<CacheElement>::Stored *keys;
  device typename SplashKvFormat<CacheElement>::Stored *values;
  device typename SplashKvFormat<CacheElement>::Scale *key_scales;
  device typename SplashKvFormat<CacheElement>::Scale *value_scales;
};

// A page's slabs, by bytes of the format's: a head's slab of a tensor starts
// at its page's bytes and the heads' before it, a slab holding the head's
// rows of every token of the page, its scales likewise.
// PageKVHeads and PageHeadDim: the geometry the pages are laid out
// in, by default the addressing's own. A view's (kv::Layout::baseView: Gemma
// 4's 2 heads of 512 in pages of 8 of 256) places the layer's regions and its
// pages by the pages' geometry and its heads by its own
// (splash_kv_view_slab); a kernel indexes inside a head's slabs at its own
// head dimension as before. A view takes a format of one element a dimension
// (INT8, BF16) alone.
template <uint KVHeads, uint HeadDim, typename CacheElement, uint PageKVHeads = KVHeads, uint PageHeadDim = HeadDim>
struct SplashKvAddressing {
  static_assert(KVHeads <= PageKVHeads && HeadDim % PageHeadDim == 0 && KVHeads * HeadDim <= PageKVHeads * PageHeadDim,
                "a view's heads fit its pages' slot");
  static constexpr constant bool View = PageKVHeads != KVHeads || PageHeadDim != HeadDim;
  static_assert(!View || splash_kv_element_per_dimension<CacheElement>(), "a view's format has an element a dimension");
  using Bytes = SplashKvPageBytes<PageKVHeads, PageHeadDim, CacheElement>;
  using Format = SplashKvFormat<CacheElement>;
  uint index_mask;
  uint layer_offset;
  uint head;
  ulong key_scales_offset;
  ulong values_offset;
  ulong value_scales_offset;

  // A view's head moves by its layer's place (kv::Layout::packedBase):
  // place p's heads follow the KVHeads heads of each place before it.
  SplashKvAddressing(SplashKvLayer kv, uint kv_head)
      : index_mask(kv.extent_pages == 1 ? 0u : SPLASH_KV_PAGE_INDEX_MASK),
        layer_offset(splash_kv_region(kv)), head(View ? splash_kv_place(kv) * KVHeads + kv_head : kv_head),
        key_scales_offset(splash_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale,
                                           0, SPLASH_KV_KEY_SCALES, 0)),
        values_offset(splash_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale,
                                       0, SPLASH_KV_VALUES, 0)),
        value_scales_offset(splash_kv_offset(kv.extent_pages, Bytes::Data,
                                             Bytes::Scale, 0,
                                             SPLASH_KV_VALUE_SCALES, 0)) {}

  // A format of one element a dimension (INT8, BF16) places its slabs by
  // the element index functions (kv_paging.h), whose elements are its bytes
  // a (KV head, token) over its element's; any other by those bytes.
  SplashKvPageTensors<CacheElement> page(SplashKvPage entry) const {
    using Stored = typename Format::Stored;
    using Scale = typename Format::Scale;
    // A single-page layout carries the page address itself, including its low bits.
    const uint index = uint(entry) & index_mask;
    device uchar *region = splash_kv_extent(entry, index) + layer_offset;
    SplashKvPageTensors<CacheElement> tensors{};
    if constexpr (View) {
      const ulong slab = splash_kv_view_slab(index, PageKVHeads, PageHeadDim, head, HeadDim);
      tensors.keys = reinterpret_cast<device Stored *>(region) + slab;
      tensors.values = reinterpret_cast<device Stored *>(region + values_offset) + slab;
      if constexpr (Format::TokenScales) {
        const ulong scale_index = splash_kv_view_scale_slab(index, PageKVHeads, head);
        tensors.key_scales = reinterpret_cast<device Scale *>(region + key_scales_offset) + scale_index;
        tensors.value_scales = reinterpret_cast<device Scale *>(region + value_scales_offset) + scale_index;
      }
    } else if constexpr (splash_kv_element_per_dimension<CacheElement>()) {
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
      tensors.keys = reinterpret_cast<device Stored *>(region + data);
      tensors.values = reinterpret_cast<device Stored *>(region + values_offset + data);
      tensors.key_scales = reinterpret_cast<device Scale *>(region + key_scales_offset + scale);
      tensors.value_scales = reinterpret_cast<device Scale *>(region + value_scales_offset + scale);
    }
    return tensors;
  }
};
