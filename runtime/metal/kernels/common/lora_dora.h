#pragma once
#include "metal/kernels/common/gguf_staged.h"
#include "metal/kernels/common/gguf_embedding_formats.h"

template <class F> struct DoraNative;
#define DORA_NATIVE_TOKEN(token, Native) struct DoraNativeToken_##token { using type = Native; };
GGUF_EMBEDDING_FORMATS(DORA_NATIVE_TOKEN)
#undef DORA_NATIVE_TOKEN
#define DORA_NATIVE_BIND(F, token) template <> struct DoraNative<F> { using type = typename DoraNativeToken_##token::type; };
QUANT_FORMATS(DORA_NATIVE_BIND)
// The uniform Q4_K specialization changes only the staged header. Native
// rows still hold the original Q4_K blocks.
DORA_NATIVE_BIND(FmtQ4KUniform, q4k)
#undef DORA_NATIVE_BIND

inline float dora_delta(device const uchar *a, device const uchar *b, constant LoraDoraParams &p,
                        uint row, uint k) {
  float sum = 0;
  for (uint r = 0; r < p.rank; ++r) {
    const ulong ai = (ulong(p.slot) * p.rank + r) * p.inputs + k, bi = ulong(row) * p.rank + r;
    const float av = (p.float_factors & 1) ? reinterpret_cast<device const float *>(a)[ai] :
                     float(reinterpret_cast<device const bfloat *>(a)[ai]);
    const float bv = (p.float_factors & 2) ? reinterpret_cast<device const float *>(b)[bi] :
                     float(reinterpret_cast<device const bfloat *>(b)[bi]);
    sum += av * bv;
  }
  return sum;
}

kernel void lora_dora_ratios(device uchar *base0 [[buffer(0)]], device uchar *base1 [[buffer(1)]],
                             device uchar *meta [[buffer(2)]], device const uchar *a [[buffer(3)]],
                             device const uchar *b [[buffer(4)]], device const float *magnitude [[buffer(5)]],
                             device float *ratios [[buffer(6)]], device const char *signs [[buffer(7)]],
                             constant LoraDoraParams &p [[buffer(8)]],
                             uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const float trainedMagnitude = magnitude[row];
  // Magnitudes and ratios can be the same buffer.
  threadgroup_barrier(mem_flags::mem_device);
  if (isnan(trainedMagnitude)) {
    if (!lane) ratios[row] = 1.0f;
    return;
  }
  float squared = 0;
  if (p.rotated) {
    // Orthogonality permits ||D H W + BA|| = ||W + H D BA||.
    // Rotate the correction in FP32, using the projection's physical signs.
    threadgroup float delta[GGUF_ROTATION_BLOCK];
    threadgroup half2 table[kQuantPairTableEntries];
    head_quant_format::run(p.format, [&](auto format) {
      using F = decltype(format);
      quant_pair_table<F, half2>(table, lane, 128);
      const uint groups = p.inputs / 32, units = groups / F::MetaGroups;
      const uint tile = row / QUANT_TILE_ROWS, within = row % QUANT_TILE_ROWS;
      for (uint start = 0; start < p.inputs; start += GGUF_ROTATION_BLOCK) {
        for (uint j = lane; j < GGUF_ROTATION_BLOCK; j += 128)
          delta[j] = dora_delta(a, b, p, row, start + j) * float(signs[start + j]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 1; stride < GGUF_ROTATION_BLOCK; stride *= 2) {
          for (uint pair = lane; pair < GGUF_ROTATION_BLOCK / 2; pair += 128) {
            const uint i = (pair / stride) * (2 * stride) + pair % stride;
            const float x = delta[i], y = delta[i + stride];
            delta[i] = x + y;
            delta[i + stride] = x - y;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint local = lane; local < GGUF_ROTATION_BLOCK / 32; local += 128) {
          const uint g = start / 32 + local;
          const ulong wi = (ulong(tile) * groups + g) * QUANT_TILE_ROWS + within;
          const ulong mi = (ulong(tile) * units + g / F::MetaGroups) * QUANT_TILE_ROWS + within;
          const auto packed = F::load(base0 + wi * F::P0, base1 + wi * F::P1);
          const auto header = F::loadMeta(meta + mi * F::MetaBytes);
          dequant32_chunks<F>(packed, header, g % F::MetaGroups, table, [&](ushort chunk, half4 lo, half4 hi) {
            for (uint i = 0; i < 4; ++i) {
              const uint j = local * 32 + chunk * 4 + i;
              const float v0 = p.base_scale * float(lo[i]) + delta[j] * (1.0f / 32.0f);
              const float v1 = p.base_scale * float(hi[i]) + delta[j + 16] * (1.0f / 32.0f);
              squared += v0 * v0 + v1 * v1;
            }
          });
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    });
  } else if (p.layout < 2) {
    for (uint k = lane; k < p.inputs; k += 128) {
      const ulong at = ulong(row) * p.inputs + k;
      const float base = p.layout == 0 ? reinterpret_cast<device float *>(base0)[at] :
                                         float(reinterpret_cast<device bfloat *>(base0)[at]);
      const float v = p.base_scale * base + dora_delta(a, b, p, row, k);
      squared += v * v;
    }
  } else if (p.layout == 3) {
    quant_format_switch(p.format, [&](auto format) {
      using Native = typename DoraNative<decltype(format)>::type;
      const ulong rowBytes = ulong(p.inputs / Native::Weights) * Native::Bytes;
      device const uchar *stored = base0 + ulong(row) * rowBytes;
      for (uint k = lane; k < p.inputs; k += 128) {
        const float v = p.base_scale * Native::decode(stored + ulong(k / Native::Weights) * Native::Bytes, k) +
                        dora_delta(a, b, p, row, k);
        squared += v * v;
      }
    });
  } else {
    threadgroup half2 table[kQuantPairTableEntries];
    head_quant_format::run(p.format, [&](auto format) {
      using F = decltype(format);
      quant_pair_table<F, half2>(table, lane, 128);
      const uint groups = p.inputs / 32, units = groups / F::MetaGroups;
      const uint tile = row / QUANT_TILE_ROWS, within = row % QUANT_TILE_ROWS;
      for (uint g = lane; g < groups; g += 128) {
        const ulong wi = (ulong(tile) * groups + g) * QUANT_TILE_ROWS + within;
        const ulong mi = (ulong(tile) * units + g / F::MetaGroups) * QUANT_TILE_ROWS + within;
        const auto packed = F::load(base0 + wi * F::P0, base1 + wi * F::P1);
        const auto header = F::loadMeta(meta + mi * F::MetaBytes);
        dequant32_chunks<F>(packed, header, g % F::MetaGroups, table, [&](ushort chunk, half4 lo, half4 hi) {
          for (uint i = 0; i < 4; ++i) {
            const uint k = g * 32 + chunk * 4 + i;
            const float v0 = p.base_scale * float(lo[i]) + dora_delta(a, b, p, row, k);
            const float v1 = p.base_scale * float(hi[i]) + dora_delta(a, b, p, row, k + 16);
            squared += v0 * v0 + v1 * v1;
          }
        });
      }
    });
  }
  threadgroup float parts[128];
  parts[lane] = squared;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 64; stride; stride >>= 1) {
    if (lane < stride) parts[lane] += parts[lane + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!lane) ratios[row] = parts[0] > 0.0f && isfinite(parts[0]) ? trainedMagnitude / sqrt(parts[0]) :
                                                                       as_type<float>(0x7fc00000u);
}
