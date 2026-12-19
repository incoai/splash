#include "metal/kernels/common/kv_nvfp4.h"

// The NVFP4 codec's steps (kernels/common/kv_nvfp4.h) one input a thread,
// compiled as the engine compiles them, under the fast math that may fold a
// NaN test away, for paged_attention_plan_test's check of every input
// against the fp64 reference (Nvfp4PageFormatReference.hpp).

// The scale byte of a block of 16 lanes that all hold values[i / 16]: a
// block's largest magnitude, and a non-finite block's 0x7F.
kernel void test_nvfp4_scale(device const ushort *values [[buffer(0)]], device uchar *scales [[buffer(1)]],
                             uint index [[thread_position_in_grid]]) {
  const SplashNvfp4Lane lane = splash_nvfp4_quantize_lane(as_type<bfloat>(values[index / 16]));
  if (index % 16 == 0)
    scales[index / 16] = uchar(lane.scale);
}

// The code of BF16 value x at scale byte y + 1 (0x01 to 0x7E), in
// codes[y * 65536 + x].
kernel void test_nvfp4_code(device uchar *codes [[buffer(0)]], uint2 index [[thread_position_in_grid]]) {
  codes[ulong(index.y) * 65536 + index.x] =
      uchar(splash_nvfp4_code(as_type<bfloat>(ushort(index.x)), splash_nvfp4_scaled_of(index.y + 1) / SplashNvfp4CodeScale));
}

// The 16 values of the codes 0 to 15, at scale byte i, as BF16 bits in
// values[16 i ..].
kernel void test_nvfp4_expand(device ushort *values [[buffer(0)]], uint index [[thread_position_in_grid]]) {
  uint4 low, high;
  splash_nvfp4_expand(uint2(0x76543210u, 0xFEDCBA98u), index, low, high);
  device uint4 *target = reinterpret_cast<device uint4 *>(values + 16 * index);
  target[0] = low;
  target[1] = high;
}
