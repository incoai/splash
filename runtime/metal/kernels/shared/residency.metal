#include <metal_stdlib>

using namespace metal;

// Dispatched to end residency, which Metal applies only at its next GPU operation (metal/Residency.hpp).
kernel void residency_kick(device uint *target [[buffer(0)]]) {
  target[0] = 0;
}
