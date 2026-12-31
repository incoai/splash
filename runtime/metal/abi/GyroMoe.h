#pragma once

// Parameter layouts for AgentionAI's Gyro trellis MoE passes (TQ2_T, TQK6, TQK7) and block-128 Hadamard rotation.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define GYRO_ROTATE_THREADS 128u
#define GYRO_THREADS 256u
#define GYRO_UP_COLUMNS 256u
#define GYRO_DOWN_COLUMNS 64u
#define GYRO_DOWN_PARTS 4u

struct MoeGyroRotateParams {
  uint32_t width;      // multiple of 128
  uint32_t rows;       // live rows (gguf_rotate_b128) or routes_per_row (moe_gyro_gather_rotate_b128)
  uint32_t has_signs;  // 1: multiply by int8 signs before WHT
};
static_assert(sizeof(MoeGyroRotateParams) == 12, "Gyro rotation parameters are 12 bytes on both sides");

struct MoeGyroUpParams {
  uint32_t input_size;
  uint32_t output_size;  // per expert, multiple of 128
  uint32_t experts;
  uint32_t format;       // GGUF_FMT_TQ2T, GGUF_FMT_TQK6 or GGUF_FMT_TQK7
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles;        // MOE_TILES_*
  uint32_t has_down_rot; // 1: fuse down-input D_down + H_128 / sqrt(128) after ClampedSquare
};
static_assert(sizeof(MoeGyroUpParams) == 32, "Gyro MoE up parameters are 32 bytes on both sides");

struct MoeGyroDownParams {
  uint32_t input_size;   // per expert, multiple of 128
  uint32_t output_size;  // per expert, multiple of 32
  uint32_t experts;
  uint32_t format;       // GGUF_FMT_TQ2T, GGUF_FMT_TQK6 or GGUF_FMT_TQK7
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles;        // MOE_TILES_*
};
static_assert(sizeof(MoeGyroDownParams) == 28, "Gyro MoE down parameters are 28 bytes on both sides");
