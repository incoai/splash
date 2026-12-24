#pragma once

// Parameter layouts of Gemma 4's sandwich norms and FFN block
// (kernels/shared/gemma4_ffn.metal) and their host dispatch
// (ops/Gemma4Ffn.hpp). Op order: llama.cpp's Gemma 4 graph.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// One threadgroup a row, of GEMMA4_FFN_THREADS threads, each holding the
// columns thread + GEMMA4_FFN_THREADS i in registers: rows of at most
// GEMMA4_FFN_THREADS * GEMMA4_FFN_COLUMNS values (Gemma 4 26B-A4B's 2816 take
// 11 a thread).
#define GEMMA4_FFN_THREADS 256u
#define GEMMA4_FFN_COLUMNS 16u
#define GEMMA4_FFN_MAXIMUM_WIDTH (GEMMA4_FFN_THREADS * GEMMA4_FFN_COLUMNS)

// gemma4_ffn_inputs: a layer's attention output (o_proj's rows) through the
// sandwich norm post_attention_norm onto the residual (h), then h's three
// norms, one reduction for all three: the dense FFN's input (ffn_norm), the
// experts' (pre_ffw_norm_2) and the router's, rms_norm(h) * router_scale *
// ffn_gate_inp.scale (router_scale = width^-1/2). `rows` rows of `width`
// values.
struct Gemma4FfnInputParams {
  uint32_t rows;
  uint32_t width;
  float router_scale;
  uint32_t padding;
};

// gemma4_ffn_output: the dense FFN's output rows and the MoE block's routes
// (each row's routes_per_row grouped expert outputs and fp32 routing
// weights, ops::MoE::addExpertOutputs) through post_ffw_norm_1 and
// post_ffw_norm_2, summed, through post_ffw_norm, onto h, times the layer's
// layer_output_scale. With mass set, the normed MoE output is times the sum
// of its row's routing weights (ops::MoeShape::massRanks).
struct Gemma4FfnOutputParams {
  uint32_t rows;
  uint32_t width;
  uint32_t routes_per_row;
  uint32_t mass;
};

// gemma4_geglu: gelu_pytorch_tanh(gate) * up of `rows` rows of `width`
// values into rows of `width`: gate's from column gate_offset of rows
// gate_stride apart, up's from up_offset of rows up_stride apart (two
// buffers, or one of rows gate | up, Projection::sideBySide).
struct Gemma4GegluParams {
  uint32_t rows;
  uint32_t width;
  uint32_t gate_stride;
  uint32_t up_stride;
  uint32_t gate_offset;
  uint32_t up_offset;
  uint32_t padding[2];
};

// gemma4_embed_<format>: the token table's rows of `rows`
// tokens, each value its format's fp32 decode times `scale`, rounded to bf16
// once: the rows the first layer reads, times sqrt(hidden)
// (QwenTargetDimensions::embeddingScale), as llama.cpp scales its F32 rows.
// A token past `vocabulary` reads token 0's row (the gather's rule).
struct Gemma4EmbedParams {
  uint32_t rows;
  uint32_t vocabulary;
  uint32_t hidden;
  float scale;
};

// gemma4_mtp_output: an MTP drafter layer's end, (h + rms_norm(ffn) *
// post_feedforward_norm) * layer_scalar, of `rows` rows of `width` values,
// its norm and scalar bf16.
struct Gemma4MtpOutputParams {
  uint32_t rows;
  uint32_t width;
  uint32_t padding[2];
};
// gemma4_argmax_partial and _final: the first index of the largest of
// `values` fp32 logits, each of `groups` threadgroups over its `span` of
// them, then one threadgroup over the groups' results; where `mapped`, the
// partial reads each index's token from its map (ascending) in its place.
struct Gemma4ArgmaxParams {
  uint32_t values;
  uint32_t span;
  uint32_t groups;
  uint32_t mapped;
};
static_assert(sizeof(Gemma4MtpOutputParams) == 16, "Gemma 4 MTP output parameters are 16 bytes on both sides");
static_assert(sizeof(Gemma4ArgmaxParams) == 16, "Gemma 4 argmax parameters are 16 bytes on both sides");
static_assert(sizeof(Gemma4FfnInputParams) == 16, "Gemma 4 FFN input parameters are 16 bytes on both sides");
static_assert(sizeof(Gemma4FfnOutputParams) == 16, "Gemma 4 FFN output parameters are 16 bytes on both sides");
static_assert(sizeof(Gemma4GegluParams) == 32, "Gemma 4 GEGLU parameters are 32 bytes on both sides");
static_assert(sizeof(Gemma4EmbedParams) == 16, "Gemma 4 embedding parameters are 16 bytes on both sides");
