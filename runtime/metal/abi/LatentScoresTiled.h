#pragma once

// Parameters of the tiled latent attention scores (kernels/shared/latent_scores_tiled.metal,
// ops::LatentAttention::addStepScores): what latent_attention_scores_paged computes for a decode step of DeepSeek-V4.1,
// from the same buffers, a row's heads and keys cut into tiles.
#include "metal/abi/LatentAttention.h"

// The heads of a row and the keys its list holds room for.
#define LATENT_SCORES_TILED_HEADS 64u
#define LATENT_SCORES_TILED_KEYS 640u

struct LatentScoresTiledParams {
  LatentAttentionParams attention;
  // 0. The kernels' compiler does not know that, so a value XORed with it
  // stays the value of the operations written before it.
  uint32_t zero;
};

static_assert(sizeof(LatentScoresTiledParams) == 36, "tiled latent scores parameters are 36 bytes on both sides");
