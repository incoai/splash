// Test kernel that decodes repacked TQ2_T / TQK6 / TQK7 planes via GyroBlock<Fmt> to verify bit-exact parity
// against Strata's CPU reference dequantizer.
#include "metal/abi/QuantFormat.h"
#include "metal/kernels/common/gyro_tq.h"
#include <metal_stdlib>

using namespace metal;

struct GyroDequantTestParams {
  uint32_t rows;
  uint32_t cols;
};

template <uint Fmt>
kernel void test_gyro_dequant(device const uchar *w0 [[buffer(0)]], device const uchar *meta [[buffer(1)]],
                              device float *output [[buffer(2)]], constant GyroDequantTestParams &p [[buffer(3)]],
                              uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint lut[2048];
  gyro_load_lut(lut, tid);
  const uint row = group.y;
  const uint b = group.x;
  if (row >= p.rows || b >= p.cols / 128u || tid != 0u) return;
  constexpr uint P0 = GyroBlock<Fmt>::P0;
  const uint groups = p.cols / 32u, units = p.cols / 128u;
  const uint plane_tile = row / QUANT_TILE_ROWS, plane_row = row % QUANT_TILE_ROWS;
  device const uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * P0;
  device const uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * 2u;
  GyroBlock<Fmt> blk;
  blk.load(tw0 + ulong(4u * b) * QUANT_TILE_ROWS * P0, tmeta + ulong(b) * QUANT_TILE_ROWS * 2u);
  const float df = float(blk.d);
  device float *out = output + ulong(row) * p.cols + ulong(b) * 128u;
  for (uint k = 0; k < 8u; ++k) {
    uint s[4];
    blk.states4(k, s);
    for (uint i = 0; i < 4u; ++i) {
      const float4 w = float4(gyro_step_weights(s[i], lut));
      const uint base = k * 16u + i * 4u;
      out[base + 0u] = w.x * df;
      out[base + 1u] = w.y * df;
      out[base + 2u] = w.z * df;
      out[base + 3u] = w.w * df;
    }
  }
}

template [[host_name("test_gyro_dequant_tq2t")]] kernel decltype(test_gyro_dequant<GGUF_FMT_TQ2T>)
    test_gyro_dequant<GGUF_FMT_TQ2T>;
template [[host_name("test_gyro_dequant_tqk6")]] kernel decltype(test_gyro_dequant<GGUF_FMT_TQK6>)
    test_gyro_dequant<GGUF_FMT_TQK6>;
template [[host_name("test_gyro_dequant_tqk7")]] kernel decltype(test_gyro_dequant<GGUF_FMT_TQK7>)
    test_gyro_dequant<GGUF_FMT_TQK7>;
