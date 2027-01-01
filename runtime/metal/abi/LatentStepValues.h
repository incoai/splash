#pragma once

// Parameters of a decode step's attention values (kernels/shared/latent_attention_step_values.metal,
// ops::LatentAttention::addStepValues): what latent_attention_softmax, latent_attention_values_paged,
// latent_attention_sum and the inverse latent_rotation_f32 compute for a decode step of DeepSeek-V4.1 in four
// dispatches, computed in one. A threadgroup takes LATENT_STEP_HEADS heads of a row and LATENT_STEP_VALUES of the
// latent values, which are one 128-byte line of each key and two of the output's rounding blocks.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/KvExtent.h"

#define LATENT_STEP_HEADS 8u
#define LATENT_STEP_VALUES 64u
#define LATENT_STEP_THREADS 256u
// The keys a row's list holds room for, and the parts its keys are summed in: those of a plan of eight rows
// (LatentAttention::splits).
#define LATENT_STEP_KEYS 640u
#define LATENT_STEP_SPLITS 2u

struct LatentStepParams {
  uint32_t rows;
  uint32_t heads;
  // LATENT_STEP_KEYS and LATENT_STEP_SPLITS.
  uint32_t key_stride;
  uint32_t splits;
  // As LatentAttentionParams::ring: window keys below it name the ring's latents, those at or past it the step's own.
  uint32_t ring;
  // As LatentRotationParams: the pairs rotated at each head's end, and whether they rotate back.
  uint32_t rope_pairs;
  uint32_t inverse;
  // The compressed keys' layer region in every extent.
  SplashKvLayer kv;
};

static_assert(sizeof(LatentStepParams) == 36, "latent step parameters are 36 bytes on both sides");
