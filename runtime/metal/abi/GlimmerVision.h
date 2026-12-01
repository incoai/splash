#pragma once

// Parameter layouts shared by host dispatch code and the kernels of Muse
// Glimmer's vision tower (kernels/shared/glimmer_vision.metal).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The epsilon of the tower's LayerNorms (layer_norm_eps) and of the RMS norm
// of its output rows (perception_emb_norm, the text model's rms_norm_eps).
#define SPLASH_GLIMMER_VISION_NORM_EPSILON 1e-5

// One image's patch grid, which places every token of the tower's order
// (shared/glimmer_vision.metal), and its patch rows padded to the 128-key
// tile of the attention.
struct GlimmerVisionGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t tokens;
  uint32_t padded_tokens;
};

static_assert(sizeof(GlimmerVisionGridParams) == 16,
              "Glimmer vision grid parameters are 16 bytes on both sides");

// The side in patches of a windowed block's windows (window_attention).
#define SPLASH_GLIMMER_VISION_WINDOW 32u

// Query rows of one head a glimmer_vision_attention threadgroup takes, and
// its threads, as SPLASH_VISION_ATTENTION_ROWS and _THREADS.
#define SPLASH_GLIMMER_VISION_ATTENTION_ROWS 32u
#define SPLASH_GLIMMER_VISION_ATTENTION_THREADS 128u

// An attention block's grid and its scale; `windowed` nonzero for a block
// whose rows attend only their 32x32 window of the grid.
struct GlimmerVisionAttentionParams {
  GlimmerVisionGridParams grid;
  float scale;
  uint32_t windowed;
};

static_assert(sizeof(GlimmerVisionAttentionParams) == 24,
              "Glimmer vision attention parameters are 24 bytes on both sides");

// The output rows' grid and their width, the language width.
struct GlimmerVisionOutputParams {
  GlimmerVisionGridParams grid;
  uint32_t width;
};

static_assert(sizeof(GlimmerVisionOutputParams) == 20,
              "Glimmer vision output parameters are 20 bytes on both sides");
