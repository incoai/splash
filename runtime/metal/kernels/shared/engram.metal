#include "metal/abi/Engram.h"
#include "metal/kernels/common/activation.h"

#include <metal_stdlib>

using namespace metal;

// DeepSeek-V4.1's Engram gate (metal/abi/Engram.h), as engram.py computes it
// (in dev/tools/deepseek41_reference.py Forward.engram): for each stream s of
// a row, dot = sum(h_s * w_s * key_s) / RMS(h_s) / RMS(key_s) / sqrt(hidden),
// gate = sigmoid(sign(dot) sqrt(max(|dot|, floor))), and h_s += gate value.
// A threadgroup per row, which reads the row's streams twice: for the sums,
// then to add the gated value.

constant constexpr uint kStreams = MHC_STREAMS;
constant constexpr uint kThreads = ENGRAM_THREADS;
constant constexpr uint kSimdgroups = kThreads / 32;

kernel void engram_gate(device float *streams [[buffer(0)]],
                        device const bfloat *kv [[buffer(1)]],
                        device const float *weights [[buffer(2)]],
                        constant EngramParams &p [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  // Each stream's sums of h^2, key^2 and h w key.
  threadgroup float partials[kSimdgroups][3 * kStreams];
  threadgroup float gates[kStreams];
  if (row >= p.rows) return;
  device float *h = streams + ulong(row) * kStreams * p.hidden;
  device const bfloat *row_kv = kv + ulong(row) * (kStreams + 1) * p.hidden;
  float sums[3 * kStreams];
  for (uint i = 0; i < 3 * kStreams; ++i) sums[i] = 0.0f;
  for (uint s = 0; s < kStreams; ++s)
    for (uint d = tid; d < p.hidden; d += kThreads) {
      const float x = h[s * p.hidden + d], key = float(row_kv[s * p.hidden + d]);
      sums[3 * s] = fma(x, x, sums[3 * s]);
      sums[3 * s + 1] = fma(key, key, sums[3 * s + 1]);
      sums[3 * s + 2] = fma(x * weights[s * p.hidden + d], key, sums[3 * s + 2]);
    }
  for (uint i = 0; i < 3 * kStreams; ++i) {
    const float sum = simd_sum(sums[i]);
    if (lane == 0) partials[sg][i] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < kStreams) {
    float total[3] = {0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < kSimdgroups; ++g)
      for (uint i = 0; i < 3; ++i) total[i] += partials[g][3 * tid + i];
    const float width = float(p.hidden);
    const float inverse = precise::divide(1.0f, precise::sqrt(total[0] / width + p.norm_epsilon)) /
                          precise::sqrt(total[1] / width + p.norm_epsilon);
    const float dot = total[2] * inverse * rsqrt(width);
    gates[tid] = splash_sigmoid(sign(dot) * sqrt(max(fabs(dot), p.magnitude_floor)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const bfloat *value = row_kv + kStreams * p.hidden;
  for (uint s = 0; s < kStreams; ++s)
    for (uint d = tid; d < p.hidden; d += kThreads) h[s * p.hidden + d] += gates[s] * float(value[d]);
}

// 功能：四路向量化（float4 / bfloat4 合并读写）计算 Engram 门控并单趟回写 4 流，value 仅读取一次（与标量 engram_gate 数值等价）。
// 参数：streams 流形状态；kv Engram 键值缓冲（bf16）；weights 门控权重；p 参数；row/tid/lane/sg 线程坐标。
// 返回值：无（原地更新 streams）。
kernel void engram_gate_vec4(device float4 *streams [[buffer(0)]],
                             device const bfloat4 *kv [[buffer(1)]],
                             device const float4 *weights [[buffer(2)]],
                             constant EngramParams &p [[buffer(3)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[kSimdgroups][3 * kStreams];
  threadgroup float gates[kStreams];
  if (row >= p.rows) return;
  const uint hidden4 = p.hidden >> 2;
  device float4 *h = streams + ulong(row) * kStreams * hidden4;
  device const bfloat4 *row_kv = kv + ulong(row) * (kStreams + 1) * hidden4;
  float4 sums[3 * kStreams];
  for (uint i = 0; i < 3 * kStreams; ++i) sums[i] = 0.0f;
  for (uint s = 0; s < kStreams; ++s) {
    device const float4 *hs = h + s * hidden4;
    device const bfloat4 *ks = row_kv + s * hidden4;
    device const float4 *ws = weights + s * hidden4;
    for (uint d4 = tid; d4 < hidden4; d4 += kThreads) {
      const float4 x = hs[d4], key = float4(ks[d4]);
      sums[3 * s] = fma(x, x, sums[3 * s]);
      sums[3 * s + 1] = fma(key, key, sums[3 * s + 1]);
      sums[3 * s + 2] = fma(x * ws[d4], key, sums[3 * s + 2]);
    }
  }
  for (uint i = 0; i < 3 * kStreams; ++i) {
    const float4 sv = sums[i];
    const float sum = simd_sum((sv.x + sv.y) + (sv.z + sv.w));
    if (lane == 0) partials[sg][i] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < kStreams) {
    float total[3] = {0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < kSimdgroups; ++g)
      for (uint i = 0; i < 3; ++i) total[i] += partials[g][3 * tid + i];
    const float width = float(p.hidden);
    const float inverse = precise::divide(1.0f, precise::sqrt(total[0] / width + p.norm_epsilon)) /
                          precise::sqrt(total[1] / width + p.norm_epsilon);
    const float dot = total[2] * inverse * rsqrt(width);
    gates[tid] = splash_sigmoid(sign(dot) * sqrt(max(fabs(dot), p.magnitude_floor)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const bfloat4 *value = row_kv + kStreams * hidden4;
  const float g0 = gates[0], g1 = gates[1], g2 = gates[2], g3 = gates[3];
  for (uint d4 = tid; d4 < hidden4; d4 += kThreads) {
    const float4 v = float4(value[d4]);
    h[d4] += g0 * v;
    h[hidden4 + d4] += g1 * v;
    h[2u * hidden4 + d4] += g2 * v;
    h[3u * hidden4 + d4] += g3 * v;
  }
}

// 功能：带视觉掩码的标量 Engram 门控核，图像行（visual_mask[row] != 0）门控强制置 0 并透传残差流。
// 参数：streams 流形状态；kv Engram 键值；weights 门控权重；visual_mask 视觉行掩码；p 参数。
// 返回值：无（原地更新 streams）。
kernel void engram_gate_masked(device float *streams [[buffer(0)]],
                               device const bfloat *kv [[buffer(1)]],
                               device const float *weights [[buffer(2)]],
                               device const uchar *visual_mask [[buffer(3)]],
                               constant EngramParams &p [[buffer(4)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[kSimdgroups][3 * kStreams];
  threadgroup float gates[kStreams];
  if (row >= p.rows || visual_mask[row] != 0u) return;
  device float *h = streams + ulong(row) * kStreams * p.hidden;
  device const bfloat *row_kv = kv + ulong(row) * (kStreams + 1) * p.hidden;
  float sums[3 * kStreams];
  for (uint i = 0; i < 3 * kStreams; ++i) sums[i] = 0.0f;
  for (uint s = 0; s < kStreams; ++s)
    for (uint d = tid; d < p.hidden; d += kThreads) {
      const float x = h[s * p.hidden + d], key = float(row_kv[s * p.hidden + d]);
      sums[3 * s] = fma(x, x, sums[3 * s]);
      sums[3 * s + 1] = fma(key, key, sums[3 * s + 1]);
      sums[3 * s + 2] = fma(x * weights[s * p.hidden + d], key, sums[3 * s + 2]);
    }
  for (uint i = 0; i < 3 * kStreams; ++i) {
    const float sum = simd_sum(sums[i]);
    if (lane == 0) partials[sg][i] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < kStreams) {
    float total[3] = {0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < kSimdgroups; ++g)
      for (uint i = 0; i < 3; ++i) total[i] += partials[g][3 * tid + i];
    const float width = float(p.hidden);
    const float inverse = precise::divide(1.0f, precise::sqrt(total[0] / width + p.norm_epsilon)) /
                          precise::sqrt(total[1] / width + p.norm_epsilon);
    const float dot = total[2] * inverse * rsqrt(width);
    gates[tid] = splash_sigmoid(sign(dot) * sqrt(max(fabs(dot), p.magnitude_floor)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const bfloat *value = row_kv + kStreams * p.hidden;
  for (uint s = 0; s < kStreams; ++s)
    for (uint d = tid; d < p.hidden; d += kThreads) h[s * p.hidden + d] += gates[s] * float(value[d]);
}

// 功能：带视觉掩码的四路向量化 Engram 门控核，图像行（visual_mask[row] != 0）门控置 0 跳过写入。
// 参数：streams 流形状态；kv Engram 键值；weights 门控权重；visual_mask 视觉行掩码；p 参数。
// 返回值：无（原地更新 streams）。
kernel void engram_gate_vec4_masked(device float4 *streams [[buffer(0)]],
                                    device const bfloat4 *kv [[buffer(1)]],
                                    device const float4 *weights [[buffer(2)]],
                                    device const uchar *visual_mask [[buffer(3)]],
                                    constant EngramParams &p [[buffer(4)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[kSimdgroups][3 * kStreams];
  threadgroup float gates[kStreams];
  if (row >= p.rows || visual_mask[row] != 0u) return;
  const uint hidden4 = p.hidden >> 2;
  device float4 *h = streams + ulong(row) * kStreams * hidden4;
  device const bfloat4 *row_kv = kv + ulong(row) * (kStreams + 1) * hidden4;
  float4 sums[3 * kStreams];
  for (uint i = 0; i < 3 * kStreams; ++i) sums[i] = 0.0f;
  for (uint s = 0; s < kStreams; ++s) {
    device const float4 *hs = h + s * hidden4;
    device const bfloat4 *ks = row_kv + s * hidden4;
    device const float4 *ws = weights + s * hidden4;
    for (uint d4 = tid; d4 < hidden4; d4 += kThreads) {
      const float4 x = hs[d4], key = float4(ks[d4]);
      sums[3 * s] = fma(x, x, sums[3 * s]);
      sums[3 * s + 1] = fma(key, key, sums[3 * s + 1]);
      sums[3 * s + 2] = fma(x * ws[d4], key, sums[3 * s + 2]);
    }
  }
  for (uint i = 0; i < 3 * kStreams; ++i) {
    const float4 sv = sums[i];
    const float sum = simd_sum((sv.x + sv.y) + (sv.z + sv.w));
    if (lane == 0) partials[sg][i] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < kStreams) {
    float total[3] = {0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < kSimdgroups; ++g)
      for (uint i = 0; i < 3; ++i) total[i] += partials[g][3 * tid + i];
    const float width = float(p.hidden);
    const float inverse = precise::divide(1.0f, precise::sqrt(total[0] / width + p.norm_epsilon)) /
                          precise::sqrt(total[1] / width + p.norm_epsilon);
    const float dot = total[2] * inverse * rsqrt(width);
    gates[tid] = splash_sigmoid(sign(dot) * sqrt(max(fabs(dot), p.magnitude_floor)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const bfloat4 *value = row_kv + kStreams * hidden4;
  const float g0 = gates[0], g1 = gates[1], g2 = gates[2], g3 = gates[3];
  for (uint d4 = tid; d4 < hidden4; d4 += kThreads) {
    const float4 v = float4(value[d4]);
    h[d4] += g0 * v;
    h[hidden4 + d4] += g1 * v;
    h[2u * hidden4 + d4] += g2 * v;
    h[3u * hidden4 + d4] += g3 * v;
  }
}

// A verify step's rows' Engram rows (EngramHashParams): a thread per row and
// Engram layer. The products and the XOR wrap as int64 does, and a row is
// the running XOR's modulo of the head's prime as Python's, never negative.
kernel void engram_hash(device const uint *tokens [[buffer(0)]], device const uint *prior [[buffer(1)]],
                        device const int *token_map [[buffer(2)]], device const long *multipliers [[buffer(3)]],
                        device const long *primes [[buffer(4)]], device const long *offsets [[buffer(5)]],
                        device uint *out [[buffer(6)]], constant EngramHashParams &p [[buffer(7)]],
                        uint2 at [[thread_position_in_grid]]) {
  const uint row = at.x, layer = at.y;
  if (row >= p.rows || layer >= p.layers) return;
  const uint lane = row / p.lane_rows, inLane = row % p.lane_rows, per = (p.ngram - 1) * p.heads;
  device uint *rows = out + (ulong(layer) * p.rows + row) * per;
  ulong rolling = 0;
  for (uint n = 0; n < p.ngram; ++n) {
    const uint token = n <= inLane ? tokens[row - n] : prior[lane * (p.ngram - 1) + (n - inLane - 1)];
    const ulong product = ulong(long(token_map[token])) * ulong(multipliers[layer * p.ngram + n]);
    rolling = n == 0 ? product : rolling ^ product;
    if (n == 0) continue;
    for (uint h = 0; h < p.heads; ++h) {
      const uint index = layer * per + (n - 1) * p.heads + h;
      const long prime = primes[index];
      long value = long(rolling) % prime;
      if (value < 0) value += prime;
      rows[(n - 1) * p.heads + h] = uint(value + offsets[index]) + p.first_rows[layer];
    }
  }
}

// 功能：以纯整数位运算将 FP8 E4M3FN 码与 E8M0 指数精确解码为 bf16 位模式（规避 Metal 次正规数归零 FTZ，与 ds4_engram.c 全量位级一致）。
// 参数：code 为 8 位 E4M3FN 编码；scale 为 8 位无符号 E8M0 偏置指数（偏移 127）。
// 返回值：解码后的 bfloat 值（非有限码或 0xFF 指数返回 0.0）。
inline bfloat decode_engram_e4m3_e8m0(uchar code, uchar scale) {
  if ((code & 0x7Fu) == 0x7Fu || scale == 0xFFu) return bfloat(0.0f);
  const ushort sign = ushort(code & 0x80u) << 8;
  const uint c_exp = (code >> 3) & 0xFu;
  const uint c_man = code & 0x7u;
  if (c_exp == 0u && c_man == 0u) return as_type<bfloat>(sign);
  int be;
  uint sig4;
  if (c_exp != 0u) {
    be = int(c_exp) + int(scale) - 7;
    sig4 = 8u | c_man;
  } else {
    const uint shift = (c_man >= 4u) ? 1u : (c_man >= 2u) ? 2u : 3u;
    be = int(scale) - 6 - int(shift);
    sig4 = c_man << shift;
  }
  if (be >= 255) return as_type<bfloat>(ushort(sign | 0x7F80u));
  if (be >= 1) return as_type<bfloat>(ushort(sign | (uint(be) << 7) | ((sig4 & 7u) << 4)));
  const uint rshift = uint(1 - be);
  if (rshift >= 9u) return as_type<bfloat>(sign);
  const uint full = sig4 << 4;
  uint q = full >> rshift;
  const uint rem = full & ((1u << rshift) - 1u);
  const uint half_bit = 1u << (rshift - 1u);
  if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
  return as_type<bfloat>(ushort(sign | q));
}

// 功能：从暂存的 ds4 E4M3+E8M0 264 字节行中按索引查表并解码为 bf16 行输出。
// 参数：indices 行索引数组 [count]；table 暂存原始字节表；out 解码输出 [count][dim]；p 参数；gid 为 (col, row)。
// 返回值：无（结果写入 out）。
kernel void engram_gather_e4m3_e8m0(device const uint *indices [[buffer(0)]],
                                    device const uchar *table [[buffer(1)]],
                                    device bfloat *out [[buffer(2)]],
                                    constant EngramGatherE4m3Params &p [[buffer(3)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x, row = gid.y;
  if (row >= p.count || col >= p.dim) return;
  const ulong src = ulong(indices[row]) * p.row_bytes;
  const uchar code = table[src + col];
  const uchar scale = table[src + p.dim + (col >> 5)];
  out[ulong(row) * p.dim + col] = decode_engram_e4m3_e8m0(code, scale);
}

// 功能：四路向量化查表解码 ds4 E4M3+E8M0 行（每线程读取 4 个连续 E4M3 码并复用同组 E8M0 缩放字节，合并 8 字节 bfloat4 写出）。
// 参数：indices 槽位索引数组 [count]；table 暂存原始字节表；out 解码输出 [count][dim/4]；p 参数；gid 为 (col4, row)。
// 返回值：无（与标量 engram_gather_e4m3_e8m0 逐比特一致）。
kernel void engram_gather_e4m3_e8m0_vec4(device const uint *indices [[buffer(0)]],
                                         device const uchar *table [[buffer(1)]],
                                         device bfloat4 *out [[buffer(2)]],
                                         constant EngramGatherE4m3Params &p [[buffer(3)]],
                                         uint2 gid [[thread_position_in_grid]]) {
  const uint dim4 = p.dim >> 2;
  const uint col4 = gid.x, row = gid.y;
  if (row >= p.count || col4 >= dim4) return;
  const uint col = col4 << 2;
  const ulong src = ulong(indices[row]) * p.row_bytes;
  const uchar scale = table[src + p.dim + (col >> 5)];
  uchar4 codes;
  if ((p.row_bytes & 3u) == 0u) {
    codes = *reinterpret_cast<device const uchar4 *>(table + src + col);
  } else {
    codes = uchar4(table[src + col], table[src + col + 1u], table[src + col + 2u], table[src + col + 3u]);
  }
  out[ulong(row) * dim4 + col4] = bfloat4(decode_engram_e4m3_e8m0(codes.x, scale),
                                          decode_engram_e4m3_e8m0(codes.y, scale),
                                          decode_engram_e4m3_e8m0(codes.z, scale),
                                          decode_engram_e4m3_e8m0(codes.w, scale));
}
