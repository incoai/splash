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

struct TextProjectionParams {
  uint32_t inputs;
  uint32_t outputs;
};
