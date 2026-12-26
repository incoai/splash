#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif
#include "metal/abi/MoE.h"

// Offsets are bytes into weights. A is [rank, input_size], B is
// [output_size, rank], both contiguous; B includes the adapter scale.
struct RoutedLoraEntry {
  uint64_t aOffset;
  uint64_t bOffset;
  uint64_t biasOffset;
  uint64_t ratioOffset;
  uint32_t rank;
  uint32_t inputSize;
  uint32_t outputSize;
  uint32_t floatFactors; // bit 0: A is F32; bit 1: B is F32 (otherwise BF16)
};
static_assert(sizeof(RoutedLoraEntry) == 48, "routed LoRA entry ABI");

// Addresses following the base expert chunks: two per owner (weights,
// entries), then scratch, grouped routes, and the decode lane layout.
struct RoutedLoraParams {
  MoeGgufGateUpParams base;
  uint32_t ownerCount;
  uint32_t lanes;
  uint32_t maxRank;
  uint32_t groupedRows;
  uint32_t addressBase;
  uint64_t presentMask;
  uint32_t projectionOffset;
  uint32_t rowBegin[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t rowEnd[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint64_t rankOffset;
};

struct RoutedLoraDownParams {
  MoeGgufExpertParams down;
  RoutedLoraParams lora;
};
