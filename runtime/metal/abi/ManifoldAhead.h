#pragma once

// Parameters of the hyper-connection kernels that load ahead of their sums (kernels/decode/manifold_ahead.metal,
// ops/ManifoldHyperConnection.cpp): the end of a decode sublayer's mix and its pre-norm at one width, whose loops have
// fixed counts, so that every load of a thread is in flight at once.
#include "metal/abi/ManifoldHyperConnection.h"

// The values a stream holds in those kernels, DeepSeek-V4.1-Flash's.
#define MHC_AHEAD_HIDDEN 5120u

struct ManifoldAheadParams {
  ManifoldHyperParams mix;
  // 0. A value xor a zero that the compiler does not know is the value, and no
  // sum or product is regrouped across it, as fast math would once the values
  // it combines are loaded in another order than in the plain kernels.
  uint32_t zero;
};

static_assert(sizeof(ManifoldAheadParams) == 24,
              "parameters of the hyper-connection kernels that load ahead are 24 bytes on both sides");
