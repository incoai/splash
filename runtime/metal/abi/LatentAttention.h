#pragma once

// Parameters of Hy4's latent attention kernels (kernels/shared/latent_attention.metal,
// ops/LatentAttention.cpp): every query head attends to the same keys, each
// key its own value (the first LATENT_ATTENTION_DIM of its
// LATENT_ATTENTION_ABSORBED_KEY_DIM values), plus a sink logit of its own. A
// row's keys are a list of indices: of the step's own bf16 latents, an index
// with LATENT_ATTENTION_WINDOW_KEY set, or of Hy4's cached latents through an
// address table (HY4_KEY_* in Hy4Forward.h).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/KvExtent.h"
#include "metal/abi/VerifyTree.h"

// The latent width the values are (head_dim), and the width of a key: the
// latent and its RoPE part.
#define LATENT_ATTENTION_DIM 512u
#define LATENT_ATTENTION_ABSORBED_KEY_DIM 576u
// The bit of a key index that names the step's own latents.
#define LATENT_ATTENTION_WINDOW_KEY 0x80000000u
#define LATENT_ATTENTION_THREADS 256u
// The heads a values threadgroup sums, each of its threads four values of
// each head.
#define LATENT_ATTENTION_HEAD_BLOCK 8u
// The keys a decode scores threadgroup of Hy4's cached keys takes, a
// simdgroup each, its lanes 32 heads (latent_attention_576_scores_heads_cached).
#define LATENT_ATTENTION_HEAD_KEYS 8u
#define LATENT_ATTENTION_VALUE_THREADS (LATENT_ATTENTION_DIM / 4u)
// The matrix passes of a step of more rows than LATENT_ATTENTION_MAX_SPLITS,
// whose values pass splits no keys: a scores threadgroup takes
// LATENT_ATTENTION_MMA_KEYS keys of a row for every head, a values
// threadgroup LATENT_ATTENTION_MMA_VALUES of a row's latent values for every
// head, each in LATENT_ATTENTION_MMA_THREADS threads by 8x8 simdgroup
// matrices.
#define LATENT_ATTENTION_MMA_THREADS 128u
#define LATENT_ATTENTION_MMA_KEYS 64u
#define LATENT_ATTENTION_MMA_VALUES 64u
// Hy4's 576-wide matrix passes on the matmul units (latent_mpp): a
// threadgroup of LATENT_ATTENTION_MPP_THREADS takes LATENT_ATTENTION_MPP_TILE
// keys (scores) or latent values (values) for two groups of 32 query lines:
// a row's 64 heads, or two rows' 32 (the _pair passes, a layer of at most 32
// heads), staging LATENT_ATTENTION_MPP_STEP latent values or keys at a time.
#define LATENT_ATTENTION_MPP_TILE 128u
#define LATENT_ATTENTION_MPP_STEP 16u
#define LATENT_ATTENTION_MPP_THREADS 128u
// The scale of the fp16 weights the values pass multiplies (exact, a power
// of two): weights down to 2^-28 stay normal, the largest, 1, is 2^14.
#define LATENT_ATTENTION_MPP_WEIGHT_SCALE 16384.0f
// latent_attention_softmax_parts: the threads of a row's head, and the most
// keys of a row it takes (a whole number of threads' worth).
#define LATENT_ATTENTION_SOFTMAX_THREADS 256u
#define LATENT_ATTENTION_SOFTMAX_KEYS 4096u
// The most parts a values pass splits a row's keys into, so that a decode's
// few rows fill the GPU: each part's sums apart, then added in part order
// (latent_attention_sum).
#define LATENT_ATTENTION_MAX_SPLITS 16u
// The most parts of a step's rows the matmul units' passes take, rows times
// a row's parts, which the step's scratch holds: 8 MB of sums at 64 heads.
#define LATENT_ATTENTION_MAX_PARTS 64u
// The most heads a row has: a scores lane holds two of them.
#define LATENT_ATTENTION_MAX_HEADS 64u

struct LatentAttentionParams {
  uint32_t rows;
  uint32_t heads;
  // The indices a row's list holds room for, and the scores it may write.
  uint32_t key_stride;
  // The scores' scale, head_dim^-0.5.
  float scale;
  // The parts the values pass splits each row's keys into.
  uint32_t splits;
  // The cached keys' layer region in every extent.
  SplashKvLayer kv;
  // The parts the matmul units' scores pass splits a row's 576-wide dot
  // products into (0 or 1: none), part s at row s * rows + row of the scores;
  // latent_attention_softmax_parts adds them in part order.
  uint32_t score_splits;
};

static_assert(sizeof(LatentAttentionParams) == 32,
              "latent attention parameters are 32 bytes on both sides");
