// Prism ML's input rotation (metal/abi/Gguf.h): the normalized Walsh-Hadamard transform of every block of
// GGUF_ROTATION_BLOCK values, in fp32 and rounded once to bf16. Thread tid holds values tid + 256 i of a block;
// butterfly stages of strides below 32 pair values of one simdgroup, the others pass through threadgroup memory.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/abi/Trellis.h"
#include "metal/kernels/common/hadamard.h"
#include "metal/kernels/common/gguf_embedding_formats.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/trellis_tile.h"
#include <metal_stdlib>

using namespace metal;

static_assert(GGUF_ROTATION_BLOCK == 4 * GGUF_ROTATION_THREADS, "a rotation thread holds four values of its block");
// 1 / sqrt(GGUF_ROTATION_BLOCK), which normalizes the transform.
constant constexpr float kRotationScale = 1.0f / 32.0f;
static_assert(GGUF_ROTATION_BLOCK == 1024, "kRotationScale is 1 / sqrt(GGUF_ROTATION_BLOCK)");

// The unnormalized transform of a block, v[i] being value tid + 256 i: each stage maps the pair (x, y) of values
// `stride` apart to (x + y, x - y). The transformed block is left in `values`.
inline void rotation_butterflies(float4 v, threadgroup float *values, uint tid) {
  v = hadamard32(v, tid);
  for (uint i = 0; i < 4; ++i) values[tid + i * GGUF_ROTATION_THREADS] = v[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 32; stride < GGUF_ROTATION_BLOCK; stride *= 2) {
    for (uint pair = tid; pair < GGUF_ROTATION_BLOCK / 2; pair += GGUF_ROTATION_THREADS) {
      const uint a = (pair / stride) * (2 * stride) + pair % stride;
      const float x = values[a], y = values[a + stride];
      values[a] = x + y;
      values[a + stride] = x - y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// The rotated input of a projection whose weights were stored for it: output = H (D input) per block of each row.
// Grid (width / GGUF_ROTATION_BLOCK, rows).
kernel void gguf_rotate(device const bfloat *input [[buffer(0)]], device const char *signs [[buffer(1)]],
                        device bfloat *output [[buffer(2)]], constant GgufRotationParams &p [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float values[GGUF_ROTATION_BLOCK];
  const uint column = group.x * GGUF_ROTATION_BLOCK;
  const ulong row = ulong(group.y) * p.width + column;
  float4 v;
  for (uint i = 0; i < 4; ++i) {
    const uint j = tid + i * GGUF_ROTATION_THREADS;
    v[i] = float(input[row + j]) * float(signs[column + j]);
  }
  rotation_butterflies(v, values, tid);
  for (uint i = 0; i < 4; ++i) {
    const uint j = tid + i * GGUF_ROTATION_THREADS;
    output[row + j] = bfloat(values[j] * kRotationScale);
  }
}

// The explicit-post form (sign_mode "explicit-post"): output = D (H input) per block of each row, the signs applied
// to the transformed values before the bf16 rounding. Grid and buffers as gguf_rotate's.
kernel void gguf_rotate_post(device const bfloat *input [[buffer(0)]], device const char *signs [[buffer(1)]],
                             device bfloat *output [[buffer(2)]], constant GgufRotationParams &p [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float values[GGUF_ROTATION_BLOCK];
  const uint column = group.x * GGUF_ROTATION_BLOCK;
  const ulong row = ulong(group.y) * p.width + column;
  float4 v;
  for (uint i = 0; i < 4; ++i) v[i] = float(input[row + tid + i * GGUF_ROTATION_THREADS]);
  rotation_butterflies(v, values, tid);
  for (uint i = 0; i < 4; ++i) {
    const uint j = tid + i * GGUF_ROTATION_THREADS;
    output[row + j] = bfloat(values[j] * kRotationScale * float(signs[column + j]));
  }
}

// The int8 rows of the int8 decode tiles (metal/abi/Gguf.h GgufRotationInt8Params): gguf_rotate's bf16 values H (D x),
// each rotation block of a row quantized by the int8-activation rule (kernels/common/int8_activations.h), in the
// tiles' stage order (gguf_decode_int8_position), each row group's p.rows rows (ops::int8RowGroups) their codes then
// their scales. Grid (width / GGUF_ROTATION_BLOCK, rows of a group, row groups), as the int8 tiles' row groups, which
// function constant GGUF_CONSTANT_INT8_ROW_GROUPS gives (the host sets it on every dispatch): a pipeline of one group
// takes no group offsets (on a 20-core M5 Pro they took a Ternary-Bonsai 16-row cycle's rotations 1.73 ms against
// 1.7.0's 1.58-1.69).
constant uint kInt8RowGroups [[function_constant(GGUF_CONSTANT_INT8_ROW_GROUPS)]];
kernel void gguf_rotate_int8(device const bfloat *input [[buffer(0)]], device const char *signs [[buffer(1)]],
                             device uchar *output [[buffer(2)]], constant GgufRotationInt8Params &p [[buffer(3)]],
                             uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[GGUF_ROTATION_BLOCK];
  threadgroup float peak[GGUF_ROTATION_THREADS / 32];
  threadgroup uint simd_finite[GGUF_ROTATION_THREADS / 32];
  const uint K = p.width, column = group.x * GGUF_ROTATION_BLOCK;
  // Row group z: its rows' inputs, and their int8 rows and scales, in a pipeline of several.
  if (kInt8RowGroups > 1) {
    input += ulong(group.z) * p.rows * K;
    output += group.z * gguf_rotation_int8_bytes(K, p.rows);
  }
  const ulong row = ulong(group.y) * K + column;
  float4 v;
  bool finite = true;
  for (uint i = 0; i < 4; ++i) {
    const uint j = tid + i * GGUF_ROTATION_THREADS;
    const bfloat value = input[row + j];
    finite &= !int8_activation_not_finite(value);
    v[i] = float(value) * float(signs[column + j]);
  }
  rotation_butterflies(v, values, tid);
  float4 x;
  for (uint i = 0; i < 4; ++i) x[i] = float(bfloat(values[4 * tid + i] * kRotationScale));
  float m = simd_max(max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
  finite = simd_all(finite);
  if (lane == 0) {
    peak[simd_group] = m;
    simd_finite[simd_group] = finite;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = peak[0];
  for (uint i = 1; i < GGUF_ROTATION_THREADS / 32; ++i) m = max(m, peak[i]);
  const Int8Block block = int8_activation_block(m);
  for (uint i = 0; i < 4; ++i) {
    const uint k = column + 4 * tid + i;
    output[row - column + (k & ~31u) + gguf_decode_int8_position(k & 31u)] =
        uchar(char(int8_activation_code(x[i], block.inverse)));
  }
  if (tid != 0) return;
  for (uint i = 0; i < GGUF_ROTATION_THREADS / 32; ++i) finite &= simd_finite[i] != 0;
  device uint *scale = (device uint *)(output + ulong(p.rows) * K) + group.y * (K / GGUF_ROTATION_BLOCK) + group.x;
  *scale = int8_activation_bits(block.scale, finite);
}

// gguf_rotate_int8 of the explicit-post form: the bf16 values D (H x) quantized by the same rule, the signs
// multiplying each transformed value at its transformed index before its code is written. Grid and buffers as
// gguf_rotate_int8's.
kernel void gguf_rotate_int8_post(device const bfloat *input [[buffer(0)]], device const char *signs [[buffer(1)]],
                                  device uchar *output [[buffer(2)]], constant GgufRotationInt8Params &p [[buffer(3)]],
                                  uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[GGUF_ROTATION_BLOCK];
  threadgroup float peak[GGUF_ROTATION_THREADS / 32];
  threadgroup uint simd_finite[GGUF_ROTATION_THREADS / 32];
  const uint K = p.width, column = group.x * GGUF_ROTATION_BLOCK;
  if (kInt8RowGroups > 1) {
    input += ulong(group.z) * p.rows * K;
    output += group.z * gguf_rotation_int8_bytes(K, p.rows);
  }
  const ulong row = ulong(group.y) * K + column;
  float4 v;
  bool finite = true;
  for (uint i = 0; i < 4; ++i) {
    const uint j = tid + i * GGUF_ROTATION_THREADS;
    const bfloat value = input[row + j];
    finite &= !int8_activation_not_finite(value);
    v[i] = float(value);
  }
  rotation_butterflies(v, values, tid);
  float4 x;
  for (uint i = 0; i < 4; ++i)
    x[i] = float(bfloat(values[4 * tid + i] * kRotationScale)) * float(signs[column + 4 * tid + i]);
  float m = simd_max(max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
  finite = simd_all(finite);
  if (lane == 0) {
    peak[simd_group] = m;
    simd_finite[simd_group] = finite;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = peak[0];
  for (uint i = 1; i < GGUF_ROTATION_THREADS / 32; ++i) m = max(m, peak[i]);
  const Int8Block block = int8_activation_block(m);
  for (uint i = 0; i < 4; ++i) {
    const uint k = column + 4 * tid + i;
    output[row - column + (k & ~31u) + gguf_decode_int8_position(k & 31u)] =
        uchar(char(int8_activation_code(x[i], block.inverse)));
  }
  if (tid != 0) return;
  for (uint i = 0; i < GGUF_ROTATION_THREADS / 32; ++i) finite &= simd_finite[i] != 0;
  device uint *scale = (device uint *)(output + ulong(p.rows) * K) + group.y * (K / GGUF_ROTATION_BLOCK) + group.x;
  *scale = int8_activation_bits(block.scale, finite);
}

// The token rows of a PQ2_0 table stored rotated (GgufEmbedPQ20), as D (H r): the gathered values enter the
// transform in fp32, so each output rounds once. Grid (hidden / GGUF_ROTATION_BLOCK, rows).
kernel void gguf_embed_rotated_pq20(device const uint *tokens [[buffer(0)]], device const uchar *table [[buffer(1)]],
                                    device const char *signs [[buffer(2)]], device bfloat *output [[buffer(3)]],
                                    constant GgufEmbedParams &p [[buffer(4)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  using F = GgufEmbedPQ20;
  threadgroup float values[GGUF_ROTATION_BLOCK];
  // The runtime validates every token; the guard keeps a direct call inside the table.
  const uint token = tokens[group.y] < p.vocabulary ? tokens[group.y] : 0;
  const uint column = group.x * GGUF_ROTATION_BLOCK;
  device const uchar *row = table + ulong(token) * (p.hidden / F::Weights) * F::Bytes;
  float4 v;
  for (uint i = 0; i < 4; ++i) {
    const uint dim = column + tid + i * GGUF_ROTATION_THREADS;
    v[i] = F::decode(row + (dim / F::Weights) * F::Bytes, dim);
  }
  rotation_butterflies(v, values, tid);
  for (uint i = 0; i < 4; ++i) {
    const uint j = tid + i * GGUF_ROTATION_THREADS;
    output[ulong(group.y) * p.hidden + column + j] = bfloat(values[j] * kRotationScale * float(signs[column + j]));
  }
}

// An oQh tensor's input rotation (ops::InputRotation with bit signs, metal/abi/Trellis.h): H (D x) / sqrt(Block) of
// each block of a row (trellis_rotate_block) in bf16, and for the plans of an fp32 destination (`_f32`) the low parts
// `low_offset` bytes past the rows, and the block sums of the rows, `sums_offset` bytes past them, for the codes whose
// centre the tiles correct. Grid (width / Block, rows), trellis_rotation_threads(Block) threads.
#define GGUF_ROTATE_BITS_AS(Name, Block, Split)                                                                      \
  kernel void Name(device const bfloat *input [[buffer(0)]], device const uint *signs [[buffer(1)]],                 \
                   device uchar *output [[buffer(2)]], constant TrellisRotationParams &p [[buffer(3)]],             \
                   uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {        \
    threadgroup float values[Block];                                                                                  \
    threadgroup float partial[trellis_rotation_threads(Block) / 32];                                                  \
    const uint column = group.x * Block;                                                                              \
    const ulong row = ulong(group.y) * p.width + column;                                                              \
    const float sum = trellis_rotate_block<Block, Split>(                                                             \
        [&](uint j) { return float(input[row + j]); }, signs, column, reinterpret_cast<device bfloat *>(output) + row, \
        reinterpret_cast<device bfloat *>(output + p.low_offset) + row, tid, values, partial);                       \
    if (tid == 0)                                                                                                     \
      reinterpret_cast<device float *>(output + p.sums_offset)[ulong(group.y) * (p.width / Block) + group.x] = sum;  \
  }
#define GGUF_ROTATE_BITS(Block)                                                                                       \
  GGUF_ROTATE_BITS_AS(gguf_rotate_bits_b##Block, Block, false)                                                        \
  GGUF_ROTATE_BITS_AS(gguf_rotate_bits_f32_b##Block, Block, true)
GGUF_ROTATE_BITS(64)
GGUF_ROTATE_BITS(128)
GGUF_ROTATE_BITS(256)
GGUF_ROTATE_BITS(512)
GGUF_ROTATE_BITS(1024)
GGUF_ROTATE_BITS(2048)
GGUF_ROTATE_BITS(4096)
#undef GGUF_ROTATE_BITS
#undef GGUF_ROTATE_BITS_AS
