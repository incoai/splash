#pragma once

// Parameter layouts for Looped-Qwen3.8-27B recurrent workspace, cross-pass
// mixing, LoRA slice addition, unfused SwiGLU, and LoopCD-Hidden.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct LoopedWorkspacePrepParams {
  uint32_t rows;
  uint32_t hidden;
  float norm_eps;
  float match_eps;
};
static_assert(sizeof(LoopedWorkspacePrepParams) == 16,
              "LoopedWorkspacePrepParams is 16 bytes");

struct LoopedCombineParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(sizeof(LoopedCombineParams) == 16,
              "LoopedCombineParams is 16 bytes");

struct LoopedAddSliceParams {
  uint32_t rows;
  uint32_t width;
  uint32_t dst_stride;
  uint32_t dst_offset;
};
static_assert(sizeof(LoopedAddSliceParams) == 16,
              "LoopedAddSliceParams is 16 bytes");

struct LoopedLoraBAddParams {
  uint32_t rows;
  uint32_t out_width;
  uint32_t rank;
  uint32_t dst_stride;
  uint32_t dst_offset;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(LoopedLoraBAddParams) == 32,
              "LoopedLoraBAddParams is 32 bytes");

struct LoopedSwiGluParams {
  uint32_t count;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(LoopedSwiGluParams) == 16,
              "LoopedSwiGluParams is 16 bytes");

struct LoopedCdParams {
  uint32_t rows;
  uint32_t hidden;
  float omega;
  uint32_t rms_match;
};
static_assert(sizeof(LoopedCdParams) == 16,
              "LoopedCdParams is 16 bytes");

struct LoopedHcNormParams {
  uint32_t rows;
  uint32_t hc_count;
  uint32_t hidden;
  float eps;
};
static_assert(sizeof(LoopedHcNormParams) == 16,
              "LoopedHcNormParams is 16 bytes");

struct LoopedExtractGateParams {
  uint32_t rows;
  uint32_t routes_per_row;
  uint32_t shared_slot;
  uint32_t _pad0;
};
static_assert(sizeof(LoopedExtractGateParams) == 16,
              "LoopedExtractGateParams is 16 bytes");

struct LoopedScaledAddParams {
  uint32_t rows;
  uint32_t width;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(sizeof(LoopedScaledAddParams) == 16,
              "LoopedScaledAddParams is 16 bytes");
