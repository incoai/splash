#pragma once

// Parameters of the kernels that run DeepSeek-V4.1's small norms, rotations and key lists with a row's loads in flight
// before its arithmetic (kernels/shared/latent_norms.metal, ops::LatentNorms and ops::LatentRotation::addAhead): the
// bits of latent_rotation.metal and latent_attention_keys at the widths a decode step has.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/LatentAttention.h"
#include "metal/abi/LatentRotation.h"

// The jobs of latent_decode_norms, one simdgroup each for every row: the kv projection's row RMS normalized, its last
// pairs rotated, rounded to FP8; the first query projection's row RMS normalized; the row's key list.
#define LATENT_NORMS_WINDOW 0u
#define LATENT_NORMS_QUERY 1u
#define LATENT_NORMS_KEYS 2u
#define LATENT_NORMS_JOBS 3u
// What the kernels are compiled for beside LATENT_ATTENTION_DIM: the width of a query latent and of an index key, the
// pairs a rotation turns, and the groups a row selects where it selects any.
#define LATENT_NORMS_QUERY_WIDTH 1280u
#define LATENT_NORMS_INDEX_WIDTH 128u
#define LATENT_NORMS_PAIRS 32u
#define LATENT_NORMS_SELECTED 512u

struct LatentNormsParams {
  // The rows of the window and query latents. The key lists have keys.rows.
  uint32_t rows;
  // The job of the grid's first column.
  uint32_t first_job;
  // LATENT_ATTENTION_DIM and LATENT_NORMS_QUERY_WIDTH, which a mean square divides by. The kernels compare them with
  // nothing: a compiler that knew 1280 could multiply by its rounded inverse.
  uint32_t window_width;
  uint32_t query_width;
  float norm_epsilon;
  // 0. The kernels cannot know it, which keeps a sum's order (`pinned`).
  uint32_t zero;
  // latent_attention_keys' own.
  struct LatentAttentionKeysParams keys;
};

static_assert(sizeof(LatentNormsParams) == 64, "latent norms parameters are 64 bytes on both sides");

// latent_rotation.metal's parameters, and the zero of LatentNormsParams.
struct LatentRotationAheadParams {
  struct LatentRotationParams rotation;
  uint32_t zero;
};

static_assert(sizeof(LatentRotationAheadParams) == 36, "latent rotation ahead parameters are 36 bytes on both sides");
