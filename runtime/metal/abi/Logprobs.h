#pragma once

// Parameter and output layouts shared by host dispatch code and the
// decode_logprobs_rows Metal kernel.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define SPLASH_LOGPROBS_MAX_TOP 20u

struct LogprobsRowParams {
  uint32_t vocabulary;
  uint32_t row_count;
  uint32_t top_k;
  uint32_t row_stride;
};

static_assert(sizeof(LogprobsRowParams) == 16,
              "LogprobsRowParams is 16 bytes on both sides");

struct LogprobsRowOutput {
  float selected_logprob;
  uint32_t top_count;
  uint32_t invalid;
  uint32_t reserved;
  uint32_t top_tokens[SPLASH_LOGPROBS_MAX_TOP];
  float top_logprobs[SPLASH_LOGPROBS_MAX_TOP];
};

static_assert(sizeof(LogprobsRowOutput) == 16 + 8 * SPLASH_LOGPROBS_MAX_TOP,
              "LogprobsRowOutput layout matches on both sides");
