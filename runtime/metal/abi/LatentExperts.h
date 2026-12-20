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

// Each thread stages one column of a 32-value MXFP4 block.
#define LATENT_EXPAND_TILE 32u
#define LATENT_CONTRACT_TILE 64u
#define WIDE_WIDTH 3072u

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
#define LATENT_EXPERT_INVALID_SLOT 0xffffffffu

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
};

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
