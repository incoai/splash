// Modified for activation steering. See NOTICE.
#pragma once

// Parameter layout shared by host steering dispatch and steering.metal.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Applies additive and/or projection steering to `rows` bf16 or fp32 rows
// of `hidden` values in place (ops::Steering).
struct SteeringParams {
  uint32_t rows;
  uint32_t hidden;
  float proj_scale;
  float add_scale;
};

static_assert(sizeof(SteeringParams) == 16,
              "Steering parameters are 16 bytes on both sides");

// Same steering op over one decode lane's rows in SplashLaneRows (ops::Steering::addLane).
struct SteeringLaneParams {
  uint32_t lane;
  uint32_t lane_cap;
  uint32_t hidden;
  float proj_scale;
  float add_scale;
  uint32_t streams;
  uint32_t capacity;
};

static_assert(sizeof(SteeringLaneParams) == 28,
              "Steering lane parameters are 28 bytes on both sides");

#define STEERING_CONSTANT_WIDTH 0

enum : uint32_t {
  kSteeringDirections = 8,
  kSteeringColumns = 8192,
  kSteeringSimd = 32,
  kSteeringNarrow = 128,
  kSteeringWide = 512,
};

// Small grids use more physical SIMD groups per row. The logical
// reduction is always kSteeringWide, independent of how rows are batched.
inline constexpr uint32_t steering_threads(uint32_t groups) {
  return groups <= 64 ? kSteeringWide : kSteeringNarrow;
}

struct SteeringResidualParams {
  uint64_t active;
  uint32_t rows, hidden, join, last;
};
static_assert(sizeof(SteeringResidualParams) == 24);

struct SteeringSequenceParams {
  uint32_t rows, hidden, count;
  uint32_t lane, streams, capacity; // streams == 0 for contiguous rows
  float proj[kSteeringDirections];
  float add[kSteeringDirections];
};
static_assert(sizeof(SteeringSequenceParams) == 88);
