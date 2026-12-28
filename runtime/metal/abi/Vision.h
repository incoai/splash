#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// LayerNorm epsilons, unsuffixed as SPLASH_RMS_EPSILON.
#define SPLASH_VISION_NORM_EPSILON 1e-6
#define SPLASH_INKLING_VISION_NORM_EPSILON 1e-5
#define SPLASH_MUSE_GLIMMER_VISION_NORM_EPSILON 1e-5
#define SPLASH_HY4_VISION_NORM_EPSILON 1e-5
// The bases of the axial RoPE.
#define SPLASH_INKLING_VISION_ROPE_THETA 10000.0
#define SPLASH_MUSE_GLIMMER_VISION_ROPE_THETA 10000.0
#define SPLASH_PIXTRAL_VISION_ROPE_THETA 10000.0
// CLIP's normalization of pixels in [0, 1], by channel.
#define SPLASH_PIXTRAL_VISION_MEAN {0.48145466, 0.4578275, 0.40821073}
#define SPLASH_PIXTRAL_VISION_DEVIATION {0.26862954, 0.26130258, 0.27577711}

struct VisionGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
};

static_assert(sizeof(VisionGridParams) == 8,
              "Vision grid parameters are 8 bytes on both sides");

// Grid in patches; frames: 1 for an image, which fills both temporal slots, or
// 2; pool x pool patches are averaged before the merge.
struct MuseGlimmerGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t frames;
  uint32_t pool;
};

static_assert(sizeof(MuseGlimmerGridParams) == 16,
              "Muse Glimmer grid parameters are 16 bytes on both sides");

// Grid in patches; the content's pixels lie at its top left and the rest is padding, -1 on the 0-255 scale.
struct InklingPatchifyParams {
  uint32_t grid_width;
  uint32_t content_height;
  uint32_t content_width;
};

static_assert(sizeof(InklingPatchifyParams) == 12,
              "Inkling patchify parameters are 12 bytes on both sides");

// Hy4's rows of merged tokens, each followed by the newline embedding.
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
