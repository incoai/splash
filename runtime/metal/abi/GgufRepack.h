#pragma once

// Shared by model/GgufPreparation.cpp and kernels/shared/gguf_repack.metal: plane0 at 0, then plane1 and meta.
#include "metal/abi/QuantFormat.h"

struct GgufRepackParams {
  uint32_t rows;          // a multiple of QUANT_TILE_ROWS
  uint32_t input_size;    // K, a multiple of 256
  uint32_t fmt;           // GGUF_FMT_*
  uint32_t src_row_bytes;
  uint32_t dst_plane1;    // byte offsets in the output buffer
  uint32_t dst_meta;
};
static_assert(sizeof(GgufRepackParams) == 24, "GGUF repack parameters are 24 bytes on both sides");
