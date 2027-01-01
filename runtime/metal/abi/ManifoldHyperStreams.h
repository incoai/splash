#pragma once

// Parameters of the fused passes over DeepSeek-V4.1's residual streams (kernels/decode/manifold_hyper_streams.metal,
// ops/ManifoldHyperConnection.cpp, ops::ManifoldHyperConnection): a sublayer's output into the streams and, in the same
// dispatch, the partial sums of the next sublayer's mix over them.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The routes of a row whose experts' outputs a fused pass combines: DeepSeek's six routed experts and its shared one.
// The kernels load them at once.
#define MHC_STREAM_ROUTES 7u
// The threads of mhc_combine_post's threadgroups, four values of a row each.
#define MHC_COMBINE_POST_THREADS 64u

struct ManifoldHyperStreamParams {
  uint32_t rows;
  uint32_t hidden;
  // 0, which the compiler does not know: a sum that passes through an exclusive or with it keeps its place in its chain
  // (`pinned`).
  uint32_t zero;
};

static_assert(sizeof(ManifoldHyperStreamParams) == 12,
              "manifold hyper-connection stream parameters are 12 bytes on both sides");
