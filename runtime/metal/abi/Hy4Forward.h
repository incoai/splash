#pragma once

#include "metal/abi/KvExtent.h"
#include "metal/abi/VerifyTree.h"

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#define HY4_HC_STREAMS 4u
#define HY4_LATENT_WIDTH 512u
#define HY4_ROPE_WIDTH 64u
#define HY4_KEY_WIDTH (HY4_LATENT_WIDTH + HY4_ROPE_WIDTH)
// A quantized paged key is a latent row of its key (KvExtent.h
// SPLASH_KV_LATENT_ROW_BYTES): 656 bytes in 8 bits.
static_assert(HY4_ROPE_WIDTH == SPLASH_KV_LATENT_ROPE && HY4_LATENT_WIDTH % SPLASH_KV_LATENT_GROUP == 0 &&
                  SPLASH_KV_LATENT_ROW_BYTES(HY4_KEY_WIDTH, 8) == 656,
              "Hy4's quantized key row is the latent row of its key");
#define HY4_REDUCE_THREADS 256u
#define HY4_HEAD_MMA_THREADS 128u
#define HY4_HEAD_MMA_ROWS 8u
#define HY4_HEAD_MMA_COLUMNS 64u
// Loads in flight a hy4_hc_mix thread overlaps.
#define HY4_MIX_LOADS 8u
// The prefill per-head tile on the matmul units (kernels/prefill/hy4_per_head.metal):
// HY4_HEAD_MPP_SIMDGROUPS simdgroups of HY4_HEAD_MPP_SIMDGROUP_ROWS rows by
// HY4_HEAD_MPP_COLUMNS columns, staging HY4_HEAD_MPP_STEP inputs of weights a step.
#define HY4_HEAD_MPP_SIMDGROUP_ROWS 32u
#define HY4_HEAD_MPP_SIMDGROUPS 4u
#define HY4_HEAD_MPP_ROWS (HY4_HEAD_MPP_SIMDGROUP_ROWS * HY4_HEAD_MPP_SIMDGROUPS)
#define HY4_HEAD_MPP_COLUMNS 64u
#define HY4_HEAD_MPP_STEP 64u
#define HY4_HEAD_MPP_THREADS (HY4_HEAD_MPP_SIMDGROUPS * 32u)
// Loads in flight a decode per-head lane overlaps (hy4_per_head_dot).
#define HY4_HEAD_LOADS 4u
// The threads, and the widest row, of the fused HC read + RMS and RMS + HC
// write passes (hy4_hc_read_rms, hy4_rms_hc_write), which stage a row in
// threadgroup memory.
#define HY4_FUSED_THREADS 1024u
#define HY4_FUSED_MAX_HIDDEN 4096u

struct Hy4MixParams {
  uint32_t hidden, rows, mixes;
  float rms_epsilon, mix_epsilon, post_magnitude;
};

struct RuntimeRmsParams {
  uint32_t width, rows;
  float epsilon;
};

struct Hy4FusedNormParams {
  uint32_t hidden, rows, mixes;
  float epsilon;
};

struct Hy4RopeParams {
  uint32_t rows, heads, input_width, first_position, use_positions, input_bf16;
  float epsilon, theta;
};

struct Hy4PerHeadParams {
  uint32_t rows, heads, input_width, output_width, input_stride, output_stride;
  uint32_t input_bf16, gate_bf16;
};

// hy4_q_norm_kv_latent: the query rank rows' RMS norm and the KV latent rows'.
struct Hy4QueryNormKvParams {
  RuntimeRmsParams query;
  Hy4RopeParams kv;
};

// hy4_per_head_dot_bf16_rope: k_b's per-head projection and the query RoPE.
struct Hy4PerHeadRopeParams {
  Hy4PerHeadParams head;
  Hy4RopeParams rope;
};

static_assert(sizeof(Hy4MixParams) == 24);
static_assert(sizeof(RuntimeRmsParams) == 12);
static_assert(sizeof(Hy4FusedNormParams) == 16);
static_assert(sizeof(Hy4RopeParams) == 32);
static_assert(sizeof(Hy4PerHeadParams) == 32);

// Each cache-list index names a batch row, a ring slot, or a paged token.
#define HY4_KEY_STEP 0x80000000u
#define HY4_KEY_RING 0x40000000u
#define HY4_KEY_LANE_SHIFT 24u
#define HY4_KEY_LANE_MASK 0x3fu
#define HY4_KEY_POSITION_MASK ((1u << HY4_KEY_LANE_SHIFT) - 1u)

struct Hy4CacheSequence {
  uint32_t row_begin, rows, position, update_in_place;
};

struct Hy4CacheParams {
  Hy4CacheSequence sequences[SPLASH_MAXIMUM_BATCH_WIDTH];
  SplashKvLayer kv;
  // Zero for a host-packed prompt, otherwise the verify grid's row bound.
  uint32_t key_stride, window, packed_rows, position_offset;
};

#ifdef __METAL_VERSION__
inline Hy4CacheSequence hy4Sequence(Hy4CacheSequence seq, device const SplashLaneRows *lanes,
                                    uint32_t lane, bool packed) {
  if (packed) {
    const SplashLaneRows place = lanes[lane];
    seq.row_begin = place.first;
    seq.rows = place.rows;
  }
  return seq;
}
#endif

// The DFly2 drafter (model/Hy4Target.cpp addDfly): a block of up to
// HY4_DFLY_BLOCK slots a lane (`block`), its anchor and mask tokens after it,
// its rows slot-major (slot s of lane l is row s * lanes + l), each of its
// HY4_DFLY_LAYERS layers reading one target layer's latents at the indexer
// picks of the lane's last accepted row, which a verify keeps per state lane.
#define HY4_DFLY_LAYERS 5u
// Eight slots, the block its training used (AngelSpec's dflash_block_size);
// the verify budget chooses how many of its seven drafts a cycle verifies.
#define HY4_DFLY_BLOCK 8u
// The slots a drafter adds its fused anchor to at most (DFly2.1's fuse012).
#define HY4_DFLY_FUSION_SLOTS 3u
// A logit correction's largest rank (a multiple of 4), the lanes of it
// hy4_dfly_logits holds in threadgroup memory at once, and the vocabulary rows
// each of its simdgroups takes.
#define HY4_DFLY_MOST_RANK 128u
#define HY4_DFLY_LOGIT_LANES 16u
#define HY4_DFLY_LOGIT_ROWS 4u

struct Hy4DflyParams {
  // Lanes of the block or the commit; the block's rows (lanes * block).
  uint32_t lanes, rows;
  // The drafter's mask token; the layer a key list or keep reads.
  uint32_t mask_token, layer;
  // Keys a kept list holds at most (the target's top-k), the stride of a
  // step's key lists, and of the block's (top-k + HY4_DFLY_BLOCK).
  uint32_t top_k, source_stride, key_stride;
  // Rows of a step's kept lists per layer (kDecodeStepRows); hidden width.
  uint32_t step_rows, width;
  // The block's slot a correction reads.
  uint32_t slot;
  // Slots a lane's block holds, and how many of its first the fused anchor
  // joins (1, or DFly2.1's 3).
  uint32_t block, fusion_slots;
  // A logit correction's vocabulary and rank, and its draft's scale.
  uint32_t vocabulary, rank;
  float scale;
  uint32_t positions[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t state_lanes[SPLASH_MAXIMUM_BATCH_WIDTH];
};

#ifndef __METAL_VERSION__
static_assert(sizeof(Hy4DflyParams) == 60 + 8 * SPLASH_MAXIMUM_BATCH_WIDTH);
#endif
