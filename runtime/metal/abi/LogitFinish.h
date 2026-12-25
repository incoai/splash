#pragma once

// Parameters of the logit finish (kernels/shared/logit_finish.metal, ops/LogitFinish.cpp).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define LOGIT_FINISH_THREADS 256u

// A row's first `tokens` logits become softcap * tanh(logit / softcap), unchanged at softcap 0;
// the padding past them becomes -infinity.
struct LogitFinishParams {
  uint32_t rows;
  uint32_t vocabulary;
  uint32_t tokens;
  float softcap;
  uint32_t ranked;  // whether the rows' GgufRankedRow are bound
};

static_assert(sizeof(LogitFinishParams) == 20, "logit finish parameters are 20 bytes on both sides");
