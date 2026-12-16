#pragma once

// Parameters of the projective steer kernels (kernels/shared/steer_project.metal,
// ops/Steering.cpp): a layer's rows projected off unit-norm directions. fp32
// residual rows and bf16 attention-writer rows use SteerParams, a threadgroup a
// row. A hyper-connection fold uses SteerFoldParams over fp32 streams
// [rows][streams][hidden]: the projection of the streams' mean is subtracted
// from every stream copy.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// A threadgroup a row: the row's dot product with the direction is reduced
// over the threads, then every thread subtracts its columns' share.
#define STEER_THREADS 256u

struct SteerParams {
  uint32_t rows;
  uint32_t hidden;
  float alpha;
  // Zero: keeps the struct's size explicit on both sides.
  float reserved;
};

static_assert(sizeof(SteerParams) == 16, "Steer parameters are 16 bytes on both sides");

struct SteerFoldParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t streams;
  float alpha;
};

static_assert(sizeof(SteerFoldParams) == 16, "Steer fold parameters are 16 bytes on both sides");

// A decode step's row shares from its lanes' (steer_lane_scales): a thread a row.
struct SteerLaneScaleParams {
  uint32_t lanes;
  uint32_t rows;
};

static_assert(sizeof(SteerLaneScaleParams) == 8, "Steer lane scale parameters are 8 bytes on both sides");
