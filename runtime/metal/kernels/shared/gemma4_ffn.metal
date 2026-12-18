// Gemma 4's sandwich norms and the ends of its FFN block (ops/Gemma4Ffn.hpp), in llama.cpp's
// op order:
//   h      = residual + rms_norm(attention) * post_attention_norm                      (attn_out)
//   dense  = rms_norm(h) * ffn_norm            -> gate/up, gelu(gate) * up, down       (ffn_norm_1, build_ffn)
//   experts= rms_norm(h) * pre_ffw_norm_2      -> the MoE block's experts              (ffn_norm_2)
//   router = rms_norm(h) * width^-1/2 * ffn_gate_inp.scale -> router logits            (ffn_moe_logits)
//   ffn    = rms_norm(rms_norm(dense_out) * post_ffw_norm_1 + rms_norm(moe_out) * post_ffw_norm_2) * post_ffw_norm
//   output = (ffn + h) * layer_output_scale                                            (out_scaled)
// Every norm is the weighted RMS norm of every Splash norm, x * rsqrt(mean(x^2) + SPLASH_RMS_EPSILON) * w, epsilon
// 1e-6, Gemma 4's (not Gemma 2/3's 1 + w). Each kernel holds a row in fp32 registers between its norms and rounds to
// bf16 only what it stores: h, the dense and experts' inputs (the router's stays fp32), and the layer's output; the MoE block's sum of its routes,
// which llama.cpp keeps in fp32, never reaches memory (the block runs ops::MoE::addExpertOutputs, no combine).
// Weights W are a GGUF's F32 norms (the _f32 entry points) or bf16 (an MLX checkpoint's), both widened to fp32.
#include "metal/abi/Gemma4Ffn.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_embedding_formats.h"
#include "metal/kernels/common/rms_inverse.h"

static_assert(GEMMA4_FFN_THREADS == 256, "rms_inverse_of_sums reduces 8 simdgroups of 32");

// The row's columns thread + GEMMA4_FFN_THREADS i, widened to fp32, zero past its end, and their sum of squares in
// column order (zeros add nothing).
template <class T>
inline float gemma4_load_row(device const T *row, uint width, uint thread_index,
                             thread float (&x)[GEMMA4_FFN_COLUMNS]) {
#pragma clang fp reassociate(off)
  float squares = 0.0f;
  for (uint i = 0; i < GEMMA4_FFN_COLUMNS; ++i) {
    const uint column = thread_index + GEMMA4_FFN_THREADS * i;
    x[i] = column < width ? float(row[column]) : 0.0f;
    squares += x[i] * x[i];
  }
  return squares;
}

// The sum of squares of a row in registers, in column order.
inline float gemma4_squares(thread const float (&x)[GEMMA4_FFN_COLUMNS]) {
#pragma clang fp reassociate(off)
  float squares = 0.0f;
  for (uint i = 0; i < GEMMA4_FFN_COLUMNS; ++i)
    squares += x[i] * x[i];
  return squares;
}

// gemma4_ffn_inputs: one row's post-attention sandwich norm onto the residual, then its three FFN inputs
// from one reduction of h. h is held in fp32 for its norm, as llama.cpp's attn_out, and stored as bf16, the residual
// the output kernel adds. Each thread reads its columns of `residual` before it writes them to `h`, so h may be the
// residual's own rows.
template <class W>
inline void gemma4_ffn_inputs_row(device const bfloat *attention, device const bfloat *residual,
                                  device const W *attention_norm, device const W *dense_norm,
                                  device const W *moe_norm, device const W *router_norm, device bfloat *h,
                                  device bfloat *dense_input, device bfloat *moe_input,
                                  device float *router_input, constant Gemma4FfnInputParams &p, uint row,
                                  uint thread_index, uint lane, uint simd_group,
                                  threadgroup float (&reductions)[2][8]) {
#pragma clang fp reassociate(off)
  if (row >= p.rows)
    return;
  const ulong base = ulong(row) * p.width;
  float x[GEMMA4_FFN_COLUMNS];
  const float attention_inverse =
      rms_inverse_of_sums(gemma4_load_row(attention + base, p.width, thread_index, x), p.width, reductions[0],
                          thread_index, lane, simd_group);
  for (uint i = 0; i < GEMMA4_FFN_COLUMNS; ++i) {
    const uint column = thread_index + GEMMA4_FFN_THREADS * i;
    if (column >= p.width)
      continue;
    // attn_post_norm, then attn_out = it + the layer's input.
    x[i] = (x[i] * attention_inverse) * float(attention_norm[column]) + float(residual[base + column]);
    h[base + column] = bfloat(x[i]);
  }
  const float h_inverse =
      rms_inverse_of_sums(gemma4_squares(x), p.width, reductions[1], thread_index, lane, simd_group);
  for (uint i = 0; i < GEMMA4_FFN_COLUMNS; ++i) {
    const uint column = thread_index + GEMMA4_FFN_THREADS * i;
    if (column >= p.width)
      continue;
    const float normed = x[i] * h_inverse;
    dense_input[base + column] = bfloat(normed * float(dense_norm[column]));
    moe_input[base + column] = bfloat(normed * float(moe_norm[column]));
    // ggml_rms_norm, ggml_scale(1 / sqrt(width)), ggml_mul(ffn_gate_inp.scale), in that order, kept in fp32 for
    // the F32 router as llama.cpp keeps it (: a bf16 router input moved routing weights by up to 2.2e-3).
    router_input[base + column] = (normed * p.router_scale) * float(router_norm[column]);
  }
}
#define GEMMA4_FFN_INPUTS(Name, W)                                                                                    \
  kernel void Name(device const bfloat *attention [[buffer(0)]], device const bfloat *residual [[buffer(1)]],       \
                   device const W *attention_norm [[buffer(2)]], device const W *dense_norm [[buffer(3)]],          \
                   device const W *moe_norm [[buffer(4)]], device const W *router_norm [[buffer(5)]],               \
                   device bfloat *h [[buffer(6)]], device bfloat *dense_input [[buffer(7)]],                        \
                   device bfloat *moe_input [[buffer(8)]], device float *router_input [[buffer(9)]],                \
                   constant Gemma4FfnInputParams &p [[buffer(10)]], uint row [[threadgroup_position_in_grid]],      \
                   uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],      \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                                            \
    threadgroup float reductions[2][8];                                                                              \
    gemma4_ffn_inputs_row(attention, residual, attention_norm, dense_norm, moe_norm, router_norm, h, dense_input,   \
                          moe_input, router_input, p, row, thread_index, lane, simd_group, reductions);            \
  }
GEMMA4_FFN_INPUTS(gemma4_ffn_inputs, bfloat)
GEMMA4_FFN_INPUTS(gemma4_ffn_inputs_f32, float)
#undef GEMMA4_FFN_INPUTS

// gemma4_ffn_output: one row's FFN end. The MoE block's output is the sum of its routes' expert outputs
// times their routing weights in route order, in fp32 (as moe_combine sums them, without its residual and rounding);
// a route a verified grouping left out (route_rows ~0u) adds nothing. Then post_ffw_norm_1 of the dense FFN's
// output plus post_ffw_norm_2 of the MoE's, post_ffw_norm of that sum, + h, times layer_output_scale.
template <class W>
inline void gemma4_ffn_output_row(device const bfloat *dense, device const bfloat *expert_output,
                                  device const uint *route_rows, device const float *routing_weights,
                                  device const bfloat *h, device const W *dense_output_norm,
                                  device const W *moe_output_norm, device const W *ffn_output_norm,
                                  device const float *layer_output_scale, device bfloat *output,
                                  constant Gemma4FfnOutputParams &p, uint row, uint thread_index, uint lane,
                                  uint simd_group, threadgroup float (&reductions)[3][8]) {
#pragma clang fp reassociate(off)
  if (row >= p.rows)
    return;
  const ulong base = ulong(row) * p.width;
  float d[GEMMA4_FFN_COLUMNS], m[GEMMA4_FFN_COLUMNS];
  const float dense_squares = gemma4_load_row(dense + base, p.width, thread_index, d);
  const ulong first_route = ulong(row) * p.routes_per_row;
  for (uint i = 0; i < GEMMA4_FFN_COLUMNS; ++i)
    m[i] = 0.0f;
  for (uint slot = 0; slot < p.routes_per_row; ++slot) {
    const uint grouped = route_rows[first_route + slot];
    if (grouped == ~0u)
      continue;
    const float weight = routing_weights[first_route + slot];
    device const bfloat *expert_row = expert_output + ulong(grouped) * p.width;
    for (uint i = 0; i < GEMMA4_FFN_COLUMNS; ++i) {
      const uint column = thread_index + GEMMA4_FFN_THREADS * i;
      if (column < p.width)
        m[i] += weight * float(expert_row[column]);
    }
  }
  const float dense_inverse =
      rms_inverse_of_sums(dense_squares, p.width, reductions[0], thread_index, lane, simd_group);
  float moe_inverse =
      rms_inverse_of_sums(gemma4_squares(m), p.width, reductions[1], thread_index, lane, simd_group);
  // Under mass the weights sum to the top routes' share of the mass ranks', the
  // factor the norm would otherwise take back.
  if (p.mass) {
    float total = 0.0f;
    for (uint slot = 0; slot < p.routes_per_row; ++slot)
      total += routing_weights[first_route + slot];
    moe_inverse *= total;
  }
  for (uint i = 0; i < GEMMA4_FFN_COLUMNS; ++i) {
    const uint column = thread_index + GEMMA4_FFN_THREADS * i;
    // ffn_moe_combined = ffn_mlp + ffn_moe.
    d[i] = column < p.width ? (d[i] * dense_inverse) * float(dense_output_norm[column]) +
                                  (m[i] * moe_inverse) * float(moe_output_norm[column])
                            : 0.0f;
  }
  const float sum_inverse = rms_inverse_of_sums(gemma4_squares(d), p.width, reductions[2], thread_index, lane,
                                                simd_group);
  const float scale = layer_output_scale[0];
  for (uint i = 0; i < GEMMA4_FFN_COLUMNS; ++i) {
    const uint column = thread_index + GEMMA4_FFN_THREADS * i;
    if (column < p.width)
      output[base + column] =
          bfloat(((d[i] * sum_inverse) * float(ffn_output_norm[column]) + float(h[base + column])) * scale);
  }
}
#define GEMMA4_FFN_OUTPUT(Name, W)                                                                                    \
  kernel void Name(device const bfloat *dense [[buffer(0)]], device const bfloat *expert_output [[buffer(1)]],      \
                   device const uint *route_rows [[buffer(2)]], device const float *routing_weights [[buffer(3)]],  \
                   device const bfloat *h [[buffer(4)]], device const W *dense_output_norm [[buffer(5)]],           \
                   device const W *moe_output_norm [[buffer(6)]], device const W *ffn_output_norm [[buffer(7)]],    \
                   device const float *layer_output_scale [[buffer(8)]], device bfloat *output [[buffer(9)]],       \
                   constant Gemma4FfnOutputParams &p [[buffer(10)]], uint row [[threadgroup_position_in_grid]],     \
                   uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],      \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                                            \
    threadgroup float reductions[3][8];                                                                              \
    gemma4_ffn_output_row(dense, expert_output, route_rows, routing_weights, h, dense_output_norm,                  \
                          moe_output_norm, ffn_output_norm, layer_output_scale, output, p, row, thread_index, lane, \
                          simd_group, reductions);                                                                   \
  }
GEMMA4_FFN_OUTPUT(gemma4_ffn_output, bfloat)
GEMMA4_FFN_OUTPUT(gemma4_ffn_output_f32, float)
#undef GEMMA4_FFN_OUTPUT

// gemma4_geglu: the dense FFN's intermediate, bf16(up) * gelu_pytorch_tanh(bf16(gate)) rounded to bf16, the
// value the MoE experts' gate/up pass writes (activation.h GeluTanhGate) and llama.cpp's
// ggml_geglu_split(gate, up). Threadgroup (row, part) runs 256 columns of a row, a thread each.
kernel void gemma4_geglu(device const bfloat *gate [[buffer(0)]], device const bfloat *up [[buffer(1)]],
                         device bfloat *output [[buffer(2)]], constant Gemma4GegluParams &p [[buffer(3)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint thread_index [[thread_index_in_threadgroup]]) {
  const uint row = group.x, column = group.y * GEMMA4_FFN_THREADS + thread_index;
  if (row >= p.rows || column >= p.width)
    return;
  const float g = float(gate[ulong(row) * p.gate_stride + p.gate_offset + column]);
  const float u = float(up[ulong(row) * p.up_stride + p.up_offset + column]);
  output[ulong(row) * p.width + column] = bfloat(GeluTanhGate::value(u, g));
}

// gemma4_embed_<format>: the gather of embedding.metal (gguf_embed_<format>) with the embedding scale
// applied to each value's fp32 decode before its one rounding to bf16, as llama.cpp scales its F32 rows by
// sqrt(hidden); a thread a value. It replaces a bf16 gather and a bf16 scale after it, which rounded twice.
template <class F>
__attribute__((always_inline)) inline void gemma4_embedding(device const uint *tokens, device const uchar *table,
                                                           device bfloat *output, constant Gemma4EmbedParams &p,
                                                           uint index) {
  const uint elements = p.rows * p.hidden;
  if (index >= elements)
    return;
  const uint row = index / p.hidden, dim = index % p.hidden;
  uint token = tokens[row];
  token = token < p.vocabulary ? token : 0;
  device const uchar *block = table + (ulong(token) * (p.hidden / F::Weights) + dim / F::Weights) * F::Bytes;
  output[index] = bfloat(float(F::decode(block, dim)) * p.scale);
}
#define GEMMA4_EMBED(f, F)                                                                                           \
  kernel void gemma4_embed_##f(device const uint *tokens [[buffer(0)]], device const uchar *table [[buffer(1)]],   \
                               device bfloat *output [[buffer(2)]], constant Gemma4EmbedParams &p [[buffer(3)]],  \
                               uint index [[thread_position_in_grid]]) {                                            \
    gemma4_embedding<F>(tokens, table, output, p, index);                                                           \
  }
GGUF_EMBEDDING_FORMATS(GEMMA4_EMBED)
#undef GEMMA4_EMBED

// gemma4_mtp_output: (h + rms_norm(ffn) * norm) * scalar, a row a threadgroup. Each thread reads its columns of h
// before it writes them, so output may be h's own rows.
kernel void gemma4_mtp_output(device const bfloat *ffn [[buffer(0)]], device const bfloat *h [[buffer(1)]],
                              device const bfloat *norm [[buffer(2)]], device const bfloat *scalar [[buffer(3)]],
                              device bfloat *output [[buffer(4)]], constant Gemma4MtpOutputParams &p [[buffer(5)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint simd_group [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
  threadgroup float reductions[8];
  if (row >= p.rows)
    return;
  const ulong base = ulong(row) * p.width;
  float x[GEMMA4_FFN_COLUMNS];
  const float inverse =
      rms_inverse_of_sums(gemma4_load_row(ffn + base, p.width, thread_index, x), p.width, reductions, thread_index,
                          lane, simd_group);
  const float scale = float(scalar[0]);
  for (uint i = 0; i < GEMMA4_FFN_COLUMNS; ++i) {
    const uint column = thread_index + GEMMA4_FFN_THREADS * i;
    if (column < p.width)
      output[base + column] = bfloat(((x[i] * inverse) * float(norm[column]) + float(h[base + column])) * scale);
  }
}

// The better of two (value, index) candidates: the larger value, the lower index of equal ones.
inline void gemma4_argmax_take(thread float &value, thread uint &index, float other, uint other_index) {
  if (other > value || (other == value && other_index < index)) {
    value = other;
    index = other_index;
  }
}

inline void gemma4_argmax_reduce(thread float &value, thread uint &index, threadgroup float *values,
                                 threadgroup uint *indices, uint thread_index, uint lane, uint simd_group) {
  for (ushort offset = 16; offset; offset >>= 1)
    gemma4_argmax_take(value, index, simd_shuffle_down(value, offset), simd_shuffle_down(index, offset));
  if (lane == 0) {
    values[simd_group] = value;
    indices[simd_group] = index;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0)
    for (uint i = 1; i < GEMMA4_FFN_THREADS / 32; ++i)
      gemma4_argmax_take(value, index, values[i], indices[i]);
}

kernel void gemma4_argmax_partial(device const float *logits [[buffer(0)]], device float *values [[buffer(1)]],
                                  device uint *indices [[buffer(2)]], device const uint *index_tokens [[buffer(3)]],
                                  constant Gemma4ArgmaxParams &p [[buffer(4)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint thread_index [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float best_values[GEMMA4_FFN_THREADS / 32];
  threadgroup uint best_indices[GEMMA4_FFN_THREADS / 32];
  float value = -INFINITY;
  uint index = ~0u;
  const uint first = group * p.span, end = min(first + p.span, p.values);
  for (uint i = first + thread_index; i < end; i += GEMMA4_FFN_THREADS)
    gemma4_argmax_take(value, index, logits[i], p.mapped ? index_tokens[i] : i);
  gemma4_argmax_reduce(value, index, best_values, best_indices, thread_index, lane, simd_group);
  if (thread_index == 0) {
    values[group] = value;
    indices[group] = index;
  }
}

kernel void gemma4_argmax_final(device const float *values [[buffer(0)]], device const uint *indices [[buffer(1)]],
                                device uint *token [[buffer(2)]], constant Gemma4ArgmaxParams &p [[buffer(3)]],
                                uint thread_index [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float best_values[GEMMA4_FFN_THREADS / 32];
  threadgroup uint best_indices[GEMMA4_FFN_THREADS / 32];
  float value = -INFINITY;
  uint index = ~0u;
  for (uint i = thread_index; i < p.groups; i += GEMMA4_FFN_THREADS)
    gemma4_argmax_take(value, index, values[i], indices[i]);
  gemma4_argmax_reduce(value, index, best_values, best_indices, thread_index, lane, simd_group);
  if (thread_index == 0)
    token[0] = index == ~0u ? 0 : index;
}
