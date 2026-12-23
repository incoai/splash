#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define SPLASH_ORGAN_MAXIMUM 8
#define SPLASH_ORGAN_MAXIMUM_RANK 64
#define SPLASH_ORGAN_MAXIMUM_WIDTH 4096
#define SPLASH_ORGAN_THREADS 256
// The counters a dispatch adds to, each a pair of 32-bit words (low, high):
// rows seen, rows where any organ fired, then each organ's rows fired.
#define SPLASH_ORGAN_COUNTERS (2 + SPLASH_ORGAN_MAXIMUM)

// One organ's tensors in the weights buffer, as fp32 offsets: A [width][rank],
// b [rank], B [rank][width], and mu, sd [width] where `standardized`; with a
// token gate (`e_rows` nonzero) E_vocab [e_rows][rank] at `e`, whose row of a
// row's input token adds to z. An `observe` organ counts where it fires and
// writes nothing.
struct OrganLayout {
  uint32_t rank;
  uint32_t a;
  uint32_t b;
  uint32_t b_out;
  uint32_t mu;
  uint32_t sd;
  uint32_t standardized;
  uint32_t observe;
  uint32_t e;
  uint32_t e_rows;
};
static_assert(sizeof(OrganLayout) == 40, "organ layouts are 40 bytes on both sides");

// `rows` bf16 rows of `width` values, each rewritten in place by the
// `organs` organs (ops::OrganSet).
struct OrganParams {
  uint32_t rows;
  uint32_t width;
  uint32_t organs;
  uint32_t padding;
  struct OrganLayout organ[SPLASH_ORGAN_MAXIMUM];
};
static_assert(sizeof(OrganParams) == 16 + 40 * SPLASH_ORGAN_MAXIMUM, "organ parameters match on both sides");
