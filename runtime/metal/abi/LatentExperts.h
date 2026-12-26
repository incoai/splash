#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define LATENT_WIDTH 768u
#define LATENT_HIDDEN 4096u
#define LATENT_EXPERTS 512u
// The experts the model mixes for a token, the most it can be served with.
#define LATENT_ROUTES 10u
// The function constant that gives the kernels over routes the count served
// (ops::HybridText).
#define LATENT_CONSTANT_ROUTES 0

// Each thread stages one column of a 32-value MXFP4 block.
#define LATENT_EXPAND_TILE 32u
#define LATENT_CONTRACT_TILE 64u
#define LATENT_INT8_TILE 64u
#define WIDE_WIDTH 3072u

// One W2 output channel, and its half-open range of exceptional block IDs.
struct LatentInt8Correction {
  uint32_t channel;
  uint32_t begin;
  uint32_t end;
};

// Streamed MXFP4 routed expert slot layout (w1 codes, w1 scales, w2 codes, w2 scales).
// Stride adds one 16 KiB host page so direct F_NOCACHE pread lands page-aligned
// in file and memory before an in-place memmove aligns slot base to 16 KiB.
#define LATENT_W1_CODES_BYTES (LATENT_HIDDEN * (LATENT_WIDTH / 2u))
#define LATENT_W1_SCALES_BYTES (LATENT_HIDDEN * (LATENT_WIDTH / 32u))
#define LATENT_W2_CODES_BYTES (LATENT_WIDTH * (LATENT_HIDDEN / 2u))
#define LATENT_W2_SCALES_BYTES (LATENT_WIDTH * (LATENT_HIDDEN / 32u))
#define LATENT_W1_SCALES_OFF LATENT_W1_CODES_BYTES
#define LATENT_W2_CODES_OFF (LATENT_W1_CODES_BYTES + LATENT_W1_SCALES_BYTES)
#define LATENT_W2_SCALES_OFF (LATENT_W2_CODES_OFF + LATENT_W2_CODES_BYTES)
#define LATENT_EXPERT_SLOT_BYTES (LATENT_W2_SCALES_OFF + LATENT_W2_SCALES_BYTES)
#define LATENT_EXPERT_SLOT_STRIDE (LATENT_EXPERT_SLOT_BYTES + 16384u)
#define LATENT_EXPERT_MAX_CHUNKS 64u

// The slot table entry of an expert without a slot. A failed host load leaves
// it, and the commands queued behind the load still run: they skip the expert.
#define LATENT_EXPERT_NO_SLOT 0xFFFFFFFFu

// Where one matrix of a streamed expert lies in its slot, and how far apart
// the slots of its pool are. GGUF grid formats keep three planes per matrix,
// row after row: plane0 and plane1 per group of 32 weights and the scales per
// block of 256 (metal/abi/QuantFormat.h); MXFP4 keeps its codes in plane0 and
// its exponents in meta.
struct LatentSlotParams {
  uint32_t stride;
  uint32_t plane0;
  uint32_t plane1;
  uint32_t meta;
};

#define TEXT_ALLOW_END 1u
#define TEXT_ALLOW_END_THINK 2u
#define TEXT_ALLOW_CALL 4u
#define TEXT_ALLOW_ARGS 8u
#define TEXT_ALLOW_ALL 16u
#define TEXT_ALLOW_MASKED 32u

#define TEXT_MAX_CANDIDATES 2048u
#define TEXT_FILTER_GROUPS 256u

struct TextProjectionParams {
  uint32_t inputs;
  uint32_t outputs;
  uint32_t rows;
  // Values between a row of the result and the next; 0 means outputs. Read by
  // the Q8_0 and K-quant kernels, whose matrix may be one part of a wider one.
  uint32_t stride = 0;
};

// The delta projection's transposes to and from the Neural Engine's
// channel-major surfaces (ops/AneDelta.hpp): `stride` halves a channel; the
// GPU's rows of `width` values, of which ane_delta_out writes the channels from
// column `first`.
struct AneDeltaParams {
  uint32_t stride;
  uint32_t first;
  uint32_t width;
};

// Direct INT8xINT8->INT32 NAX prefill tile for split Q8_0 trunk projections
// (per-64 dynamic INT8 activations x per-32 BF16-scaled INT8 weights -> FP32 fold).
#define TEXT_INT8_ROWS 32u
#define TEXT_INT8_FRAG_ROWS 16u
#define TEXT_INT8_FRAG_N 32u
#define TEXT_INT8_STACK 4u
#define TEXT_INT8_ACROSS 2u
#define TEXT_INT8_TILE_M (TEXT_INT8_ROWS * TEXT_INT8_STACK)
#define TEXT_INT8_TILE_N (TEXT_INT8_FRAG_N * TEXT_INT8_ACROSS)

struct TextInt8QuantParams {
  uint32_t rows;
  uint32_t inputs;
  uint32_t storage_rows;
  uint32_t padding;
};

struct TextInt8GemmParams {
  uint32_t rows;
  uint32_t outputs;
  uint32_t inputs;
  uint32_t walk_tgs;
};

// Tiled INT8 activation codes: [M / 32][K / 32][8 y][4 cx][2 half_k][4 r][4 bytes].
inline constexpr uint64_t text_int8_tiles_codes(uint32_t groups32, uint32_t m, uint32_t k) {
  return (((uint64_t(m / TEXT_INT8_ROWS) * groups32 + k / 32u) * 8u + m % 8u) * 4u + (k / 4u) % 4u) * 32u +
         ((k / 16u) % 2u) * 16u + ((m % TEXT_INT8_ROWS) / 8u) * 4u + (k % 4u);
}

// Per-64 activation FP32 scales: [M / 32][K / 64][8 y][4 r] (r in 0..3 is one contiguous float4).
inline constexpr uint64_t text_int8_tiles_scale64(uint32_t groups64, uint32_t m, uint32_t g64) {
  return ((uint64_t(m / TEXT_INT8_ROWS) * groups64 + g64) * 8u + m % 8u) * 4u + (m % TEXT_INT8_ROWS) / 8u;
}

struct TextSplit2Params {
  uint32_t inputs;
  uint32_t out0;
  uint32_t out1;
  uint32_t rows;
};

struct TextSplit3Params {
  uint32_t inputs;
  uint32_t out0;
  uint32_t out1;
  uint32_t out2;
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
  uint32_t row_masks[8];
};

struct TextLogitsFilterRow {
  uint32_t allow_mask;
  float inv_temperature;
  float cutoff_offset;
  uint32_t collect_candidates;
};

struct TextLogitsFilterParams {
  uint32_t outputs;
  uint32_t rows;
  uint32_t groups;
  uint32_t max_candidates;
};

struct TextLogitsSummary {
  float max_val;
  uint32_t nonfinite;
  uint32_t count;
  uint32_t overflow;
};

struct TextCandidate {
  uint32_t id;
  float score;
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

// 2-bit unshrunk least-squares proxy draft head: 32,768 sequential base tokens
// plus a 512-token dynamic context ring, rescored exactly against top-64 rows
// of weights.output for both greedy and lossless sampled MTP drafting.
#define TEXT_PROXY_BASE_ROWS 32768u
#define TEXT_PROXY_CTX_ROWS 512u
#define TEXT_PROXY_TOTAL_ROWS (TEXT_PROXY_BASE_ROWS + TEXT_PROXY_CTX_ROWS)
#define TEXT_PROXY_TILE_ROWS 32u
// The most rows one proposal screens: a whole target head (--head-screen). Four candidates a tile, read in steps
// of 512 by the rescore's threads.
#define TEXT_PROXY_MAX_ROWS 262144u
#define TEXT_PROXY_SELECT_STEPS (TEXT_PROXY_MAX_ROWS / TEXT_PROXY_TILE_ROWS * 4u / 512u)
#define TEXT_PROXY_TILES (TEXT_PROXY_TOTAL_ROWS / TEXT_PROXY_TILE_ROWS)
#define TEXT_PROXY_BLOCKS (WIDE_WIDTH / 32u)
#define TEXT_PROXY_GPS (WIDE_WIDTH / 64u)
#define TEXT_PROXY_TOP_CANDS 64u

// The logit of a token a kept head holds no row of: never chosen or sampled,
// and finite, as a logit that is not counts as a failed step. Times any
// penalty it stays finite.
#define TEXT_LOGIT_OFF (-1.0e30f)

struct TextKeptParams {
  uint32_t rows;
  uint32_t vocabulary;
  uint32_t kept_rows;
};

struct TextProxyPackParams {
  uint32_t inputs;
  uint32_t count;
  uint32_t sequential;
  uint32_t base_row;
};

struct TextProxyScoreParams {
  uint32_t inputs;
  uint32_t vocab_size;
  uint32_t n_tiles;
  uint32_t rows;
};

struct TextProxyRescoreParams {
  uint32_t inputs;
  uint32_t vocab_size;
  uint32_t n_cands;
  uint32_t rows;
};

struct TextProxySampleDist {
  uint32_t token;
  uint32_t count;
  uint32_t ids[TEXT_PROXY_TOP_CANDS];
  float probs[TEXT_PROXY_TOP_CANDS];
};
