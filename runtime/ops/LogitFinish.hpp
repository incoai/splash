#pragma once

// The finish of a head's fp32 logits: a softcap, and -infinity for the rows a checkpoint padded its head with.

#include "metal/CommandGraph.hpp"

#include <cstdint>

namespace splash::ops {

// softcap 0: none; `tokens` of the vocabulary rows are real tokens.
struct LogitFinishValues final {
  float softcap = 0.0f;
  uint32_t tokens = 0;
};

struct LogitFinish final {
  // In place: c tanh(l / c) for t < tokens, -infinity past them; `ranks` (HeadRanks::rows), if any, follow.
  static void add(metal::CommandGraph &graph, metal::MetalBuffer logits, uint32_t vocabulary, uint32_t rows,
                  LogitFinishValues values, const metal::MetalBuffer &ranks = {});
};

} // namespace splash::ops
