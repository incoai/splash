#pragma once
#include <metal_stdlib>
using namespace metal;

// relu(16 tanh(v / 16))^2. The fast tanh is 1 at 10 already and NaN far past it.
struct ClampedSquare {
  static constexpr constant bool Unsigned = true;
  static float value(float v) {
    const float bounded = 16.0f * fast::tanh(clamp(v, 0.0f, 160.0f) / 16.0f);
    return bounded * bounded;
  }
};
