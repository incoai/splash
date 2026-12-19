#pragma once

// Parameters of the logit finish (kernels/shared/logit_finish.metal,
// ops/LogitFinish.cpp): what a model's head does to its fp32 logits after its
// projection, before anything reads them.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define LOGIT_FINISH_THREADS 256u

// `rows` rows of `vocabulary` logits: those of the first `tokens` tokens
// become softcap * tanh(scale * logit / softcap) (scale * logit with a
// softcap of 0; a scale of 1 leaves the logit exact, Muse Glimmer's
// output_multiplier is 0.196), those past them, rows a checkpoint's head was
// padded with to whole tiles, -infinity, which no selection or sampling takes.
struct LogitFinishParams {
  uint32_t rows;
  uint32_t vocabulary;
  uint32_t tokens;
  float softcap;
  float scale;
};

static_assert(sizeof(LogitFinishParams) == 20, "logit finish parameters are 20 bytes on both sides");
