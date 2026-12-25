#pragma once

#include "metal/kernels/common/activation.h"

#include <metal_stdlib>
using namespace metal;

struct MoeSiluGate {
  static float value(float up, float gate) { return up * splash_silu(gate); }
};
template <uint Limit> struct ClampedSwiglu {
  static float value(float up, float gate) {
    const float limit = float(Limit);
    return clamp(up, -limit, limit) * splash_silu(min(gate, limit));
  }
};
// The sigmoid sees the raw gate; only the linear factors are softcapped.
template <uint GateCap, uint UpCap> struct SoftcappedSwiglu {
  static float value(float up, float gate) {
    const float gate_cap = float(GateCap), up_cap = float(UpCap);
    return gate_cap * precise::tanh(gate / gate_cap) * splash_sigmoid(gate) *
           (up_cap * precise::tanh(up / up_cap));
  }
};
