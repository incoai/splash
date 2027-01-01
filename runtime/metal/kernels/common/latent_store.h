#pragma once

#include "metal/kernels/common/kv_extent.h"

// Where DeepSeek-V4.1's layers keep latents and index keys: one KV head of `Width` bf16 values, both tensors
// token-major. The place of `token` of page `index` of an extent, in elements from the tensor's start in a layer's
// region.
template <uint Width> inline ulong latent_store_place(uint index, uint token) {
  return ulong(index) * (ulong(SplashKvPageTokens) * Width) + splash_kv_key_element(0, token, 0, Width);
}
