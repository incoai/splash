#pragma once

// Parameters of the hyper-connection kernels
// (kernels/shared/manifold_hyper_connection.metal,
// ops/ManifoldHyperConnection.cpp): MHC_STREAMS parallel fp32 streams of
// `hidden` values per row. A sublayer's mix has MHC_MIXES weights: the pre
// weights that sum the streams into a sublayer's input, the post weights
// that scale its output into each stream, and the comb matrix that mixes the
// streams themselves.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define MHC_STREAMS 4u
// A row's mix weights: MHC_STREAMS pre, MHC_STREAMS post, then the comb
// matrix, row i (the stream it reads) of column j (the stream it writes) at
// 2 * MHC_STREAMS + i * MHC_STREAMS + j.
#define MHC_MIXES (2u * MHC_STREAMS + MHC_STREAMS * MHC_STREAMS)
// Threads of every kernel's threadgroup.
#define MHC_THREADS 256u
// The most values a stream holds.
#define MHC_MAX_HIDDEN 8192u

struct ManifoldHyperParams {
  uint32_t rows;
  uint32_t hidden;
  // Sinkhorn iterations of the comb matrix, the first of them its softmax.
  uint32_t iterations;
  // The epsilon of the weights (hc_eps) and of the RMS norms.
  float hc_epsilon;
  float norm_epsilon;
};

static_assert(sizeof(ManifoldHyperParams) == 20,
              "manifold hyper-connection parameters are 20 bytes on both sides");
