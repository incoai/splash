#include "metal/abi/KernelABI.h"
#include "metal/abi/LogitFinish.h"
#include "metal/kernels/common/logit_key.h"

#include <metal_stdlib>

using namespace metal;

// In place, a thread a logit; tanh is the precise one, as the softcap's fp32 reference computes it. A ranked row's floor
// follows, less 16 steps of fp32 for tanh's error.
kernel void logit_finish(device float *logits [[buffer(0)]], device GgufRankedRow *ranks [[buffer(1)]],
                         constant LogitFinishParams &p [[buffer(2)]],
                         uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint token = group.x * LOGIT_FINISH_THREADS + tid, row = group.y;
  if (token >= p.vocabulary || row >= p.rows) return;
  if (p.ranked && p.softcap != 0.0f && !token && ranks[row].floor)
    ranks[row].floor = logit_key(p.softcap * precise::tanh(key_logit(ranks[row].floor) / p.softcap)) - 16;
  device float &logit = logits[ulong(row) * p.vocabulary + token];
  if (token >= p.tokens)
    logit = -INFINITY;
  else if (p.softcap != 0.0f)
    logit = p.softcap * precise::tanh(logit / p.softcap);
}
