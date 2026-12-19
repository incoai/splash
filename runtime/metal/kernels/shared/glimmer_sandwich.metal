// Muse Glimmer's sandwich norms around a layer's attention and FFN (ops/GlimmerSandwich.hpp), in llama.cpp b12847's
// op order (src/models/muse-glimmer.cpp):
//   h      = residual + rms_norm_1e-8(attention) * post_attention_norm          (attn_post_norm, + inpSA)
//   input  = rms_norm_1e-5(h) * ffn_norm                                         (ffn_norm -> gate/up, silu, down)
//   output = h + rms_norm_1e-8(ffn) * post_ffw_norm                              (ffn_post_norm, + ffn_inp)
// Each norm is x * rsqrt(mean(x^2) + epsilon) * w with the epsilon its params state (rms_inverse_of_sums). A kernel
// holds a row in fp32 registers between its norms and rounds to bf16 only what it stores: h, the FFN's input and
// the layer's output. Weights are the GGUF's F32 norms (Glimmer serves its GGUF alone), which hold its weight + 1.
#include "metal/abi/GlimmerSandwich.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/rms_inverse.h"

static_assert(GLIMMER_SANDWICH_THREADS == 256, "rms_inverse_of_sums reduces 8 simdgroups of 32");

// The row's columns thread + GLIMMER_SANDWICH_THREADS i, widened to fp32, zero past its end, and their sum of
// squares in column order (zeros add nothing).
inline float glimmer_load_row(device const bfloat *row, uint width, uint thread_index,
                              thread float (&x)[GLIMMER_SANDWICH_COLUMNS]) {
#pragma clang fp reassociate(off)
  float squares = 0.0f;
  for (uint i = 0; i < GLIMMER_SANDWICH_COLUMNS; ++i) {
    const uint column = thread_index + GLIMMER_SANDWICH_THREADS * i;
    x[i] = column < width ? float(row[column]) : 0.0f;
    squares += x[i] * x[i];
  }
  return squares;
}

// glimmer_attention_residual: one row's post-attention norm onto the residual (h, held in fp32 for the FFN input's
// norm and stored as bf16), then the FFN's input. Each thread reads its columns of `residual` before it writes them
// to `h`, so h may be the residual's own rows.
kernel void glimmer_attention_residual(device const bfloat *attention [[buffer(0)]],
                                       device const bfloat *residual [[buffer(1)]],
                                       device const float *attention_norm [[buffer(2)]],
                                       device const float *ffn_norm [[buffer(3)]], device bfloat *h [[buffer(4)]],
                                       device bfloat *ffn_input [[buffer(5)]],
                                       constant GlimmerSandwichParams &p [[buffer(6)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint thread_index [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint simd_group [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
  threadgroup float reductions[2][8];
  if (row >= p.rows)
    return;
  const ulong base = ulong(row) * p.width;
  float x[GLIMMER_SANDWICH_COLUMNS];
  const float attention_inverse = rms_inverse_of_sums(glimmer_load_row(attention + base, p.width, thread_index, x),
                                                      p.width, reductions[0], thread_index, lane, simd_group,
                                                      p.post_epsilon);
  float squares = 0.0f;
  for (uint i = 0; i < GLIMMER_SANDWICH_COLUMNS; ++i) {
    const uint column = thread_index + GLIMMER_SANDWICH_THREADS * i;
    if (column >= p.width) {
      x[i] = 0.0f;
      continue;
    }
    x[i] = (x[i] * attention_inverse) * attention_norm[column] + float(residual[base + column]);
    h[base + column] = bfloat(x[i]);
    squares += x[i] * x[i];
  }
  const float h_inverse =
      rms_inverse_of_sums(squares, p.width, reductions[1], thread_index, lane, simd_group, p.norm_epsilon);
  for (uint i = 0; i < GLIMMER_SANDWICH_COLUMNS; ++i) {
    const uint column = thread_index + GLIMMER_SANDWICH_THREADS * i;
    if (column < p.width)
      ffn_input[base + column] = bfloat((x[i] * h_inverse) * ffn_norm[column]);
  }
}

// glimmer_ffn_residual: one row's post-FFN norm onto h, the layer's output (the next layer's residual). output may
// be h's own rows, as above.
kernel void glimmer_ffn_residual(device const bfloat *ffn [[buffer(0)]], device const bfloat *h [[buffer(1)]],
                                 device const float *ffn_output_norm [[buffer(2)]], device bfloat *output [[buffer(3)]],
                                 constant GlimmerSandwichParams &p [[buffer(4)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
  threadgroup float reductions[8];
  if (row >= p.rows)
    return;
  const ulong base = ulong(row) * p.width;
  float x[GLIMMER_SANDWICH_COLUMNS];
  const float inverse = rms_inverse_of_sums(glimmer_load_row(ffn + base, p.width, thread_index, x), p.width,
                                            reductions, thread_index, lane, simd_group, p.post_epsilon);
  for (uint i = 0; i < GLIMMER_SANDWICH_COLUMNS; ++i) {
    const uint column = thread_index + GLIMMER_SANDWICH_THREADS * i;
    if (column < p.width)
      output[base + column] = bfloat((x[i] * inverse) * ffn_output_norm[column] + float(h[base + column]));
  }
}
