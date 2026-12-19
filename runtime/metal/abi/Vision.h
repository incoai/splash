#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The epsilon of each vision tower's LayerNorms, which its GGUF must state:
// Qwen3.5's, Inkling 2's and Hy4's (for its LayerNorms and the RMSNorm before
// its merger); unsuffixed, as SPLASH_RMS_EPSILON.
#define SPLASH_VISION_NORM_EPSILON 1e-6
#define SPLASH_INKLING_VISION_NORM_EPSILON 1e-5
#define SPLASH_HY4_VISION_NORM_EPSILON 1e-5
// The base of Inkling 2's axial RoPE, transformers' default, which a
// config states only as rope_parameters.rope_theta.
#define SPLASH_INKLING_VISION_ROPE_THETA 10000.0
// Muse Glimmer 1.5's LayerNorms' epsilon, which its mmproj states, and its
// axial RoPE's base, which its projector type fixes and its config states as
// rope_parameters.rope_theta.
#define SPLASH_MUSE_GLIMMER_VISION_NORM_EPSILON 1e-5
#define SPLASH_MUSE_GLIMMER_VISION_ROPE_THETA 10000.0

struct VisionGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
};

static_assert(sizeof(VisionGridParams) == 8,
              "Vision grid parameters are 8 bytes on both sides");

// Muse Glimmer's patchify and merge: its grid in patches, the frames its
// pixels hold (an image's one, which fills both temporal slots of a patch,
// or a video group's two, one a slot) and the pool of a video's group (1 for
// an image), averaging pool x pool patches before the merge.
struct MuseGlimmerGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t frames;
  uint32_t pool;
};

static_assert(sizeof(MuseGlimmerGridParams) == 16,
              "Muse Glimmer grid parameters are 16 bytes on both sides");

// Inkling 2's patchify: its grid in patches and the image's own pixels at its
// top left; the rest is its padding, which the encoder takes as the reference
// pads it (-1 on the 0-255 scale), where the frame's bytes hold zero.
struct InklingPatchifyParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t content_height;
  uint32_t content_width;
};

static_assert(sizeof(InklingPatchifyParams) == 16,
              "Inkling patchify parameters are 16 bytes on both sides");
// Hy4's newline rows: merged_width tokens of each of the merged rows, then
// the newline embedding, width values each.
struct VisionNewlineParams {
  uint32_t merged_width;
  uint32_t width;
};

static_assert(sizeof(VisionNewlineParams) == 8,
              "Vision newline parameters are 8 bytes on both sides");

struct VisionQkvParams {
  uint32_t tokens;
  uint32_t padded_tokens;
};

static_assert(sizeof(VisionQkvParams) == 8,
              "Vision QKV parameters are 8 bytes on both sides");
