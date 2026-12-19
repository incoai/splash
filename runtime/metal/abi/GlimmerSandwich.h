#pragma once

// Parameters of Muse Glimmer's sandwich norms (kernels/shared/glimmer_sandwich.metal, ops/GlimmerSandwich.hpp).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// A threadgroup a row of 256 threads, each holding its columns thread + 256 i in fp32 registers: 26 columns hold a
// row of Glimmer's 6656 (26 x 256 exactly).
#define GLIMMER_SANDWICH_THREADS 256u
#define GLIMMER_SANDWICH_COLUMNS 26u
#define GLIMMER_SANDWICH_MAXIMUM_WIDTH (GLIMMER_SANDWICH_THREADS * GLIMMER_SANDWICH_COLUMNS)

// `rows` rows of `width` values; the post-norms' epsilon (1e-8, Glimmer's post_norm_eps) and the FFN input norm's
// (1e-5, its rms_norm_eps), as llama.cpp b12847 muse-glimmer.cpp takes them.
struct GlimmerSandwichParams {
  uint32_t rows;
  uint32_t width;
  float post_epsilon;
  float norm_epsilon;
};

static_assert(sizeof(GlimmerSandwichParams) == 16, "Glimmer sandwich parameters are 16 bytes on both sides");
