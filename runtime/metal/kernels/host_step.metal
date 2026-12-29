// The system memory scope, which Metal's public headers leave out: only a fence of it lets a running kernel see a
// store of the CPU.
#pragma METAL internals : enable
#include <metal_stdlib>

using namespace metal;

constexpr constant thread_scope kSystemScope = static_cast<thread_scope>(3);

// Keeps the GPU awake through a host step: spins until `released` reaches release.x, at most release.y loads, then
// writes release.x to seen[0] and its loads to seen[1].
kernel void host_step_wait(volatile coherent(system) device const uint *released [[buffer(0)]],
                           constant uint2 &release [[buffer(1)]], device uint *seen [[buffer(2)]]) {
  for (uint n = 0; n < release.y; ++n) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, kSystemScope);
    if (as_type<int>(released[0] - release.x) >= 0) {
      seen[1] = n;
      seen[0] = release.x;
      return;
    }
  }
}
