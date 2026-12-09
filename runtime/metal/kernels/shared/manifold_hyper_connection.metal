#include "metal/abi/ManifoldHyperConnection.h"

#include <metal_stdlib>

using namespace metal;

// Hyper-connections (metal/abi/ManifoldHyperConnection.h): the streams are
// fp32 [rows][MHC_STREAMS][hidden].

constant constexpr uint kStreams = MHC_STREAMS;
constant constexpr uint kThreads = MHC_THREADS;

// The streams of each row, copies of its embedding (bf16 [rows][hidden]). A
// thread per row and value.
kernel void mhc_init(device const bfloat *embedding [[buffer(0)]],
                     device float *streams [[buffer(1)]],
                     constant ManifoldHyperParams &p [[buffer(2)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float e = float(embedding[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * kStreams * p.hidden + d;
  for (uint s = 0; s < kStreams; ++s) x[s * p.hidden] = e;
}
