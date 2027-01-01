#pragma once

// The buffers of the streams' passes that also end the next sublayer's mix and
// make its input (kernels/decode/manifold_stream_input.metal,
// ops/ManifoldHyperConnection.cpp). Their
// parameters are ManifoldAheadParams.
#include "metal/abi/ManifoldAhead.h"

// The most rows of a step.
#define MHC_INPUT_ROWS 8u
// A row's input before its norm: each four of its values, then the four weights of the norm that scale them.
#define MHC_INPUT_ROW_VALUES (2u * MHC_AHEAD_HIDDEN)
// The arrival counts, a cache line each, zero before and after every dispatch: those of each row's input groups, then
// those of each row tile's sums.
#define MHC_INPUT_COUNT_WORDS 32u
#define MHC_INPUT_COUNTS (2u * MHC_INPUT_ROWS)
