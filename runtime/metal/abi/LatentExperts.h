#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define LATENT_WIDTH 768u
#define LATENT_HIDDEN 4096u
#define LATENT_EXPERTS 512u
#define LATENT_ROUTES 10u
#define WIDE_WIDTH 3072u

#define TEXT_ALLOW_END 1u
#define TEXT_ALLOW_END_THINK 2u
#define TEXT_ALLOW_CALL 4u
#define TEXT_ALLOW_ARGS 8u
#define TEXT_ALLOW_ALL 16u
#define TEXT_ALLOW_MASKED 32u

struct TextProjectionParams {
  uint32_t inputs;
  uint32_t outputs;
  uint32_t rows;
};

struct TextArgmaxParams {
  uint32_t inputs;
  uint32_t outputs;
  uint32_t rows;
  uint32_t allow_mask;
  float inv_temperature;
  uint32_t seed_lo;
  uint32_t seed_hi;
  uint32_t write_logits;
};

struct TextArgmaxReduceParams {
  uint32_t groups;
  uint32_t rows;
};

struct TextDraftRowParams {
  uint32_t allow_mask;
  float inv_temperature;
  uint32_t seed_lo;
  uint32_t seed_hi;
  uint32_t write_logits;
  uint32_t pad[3];
};

struct TextLogitsArgmaxParams {
  uint32_t outputs;
  uint32_t rows;
  uint32_t groups;
};

struct TextPackCacheParams {
  uint32_t width;
  uint32_t lanes;
};
