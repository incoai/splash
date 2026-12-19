#pragma once
// Muse Glimmer's sandwich norms (kernels/shared/glimmer_sandwich.metal), in llama.cpp b12847's op order
// (src/models/muse-glimmer.cpp). A layer, after its attention's o_proj rows:
//   1. addAttentionResidual: h = residual + rms_post(attention) * post_attention_norm, and the FFN's input
//      rms_norm(h) * ffn_norm, one dispatch.
//   2. The dense SwiGLU of the input (Linear, as every dense family's).
//   3. addFfnResidual: output = h + rms_post(ffn) * post_ffw_norm, the next layer's residual.
// The post-norms' epsilon is Glimmer's post_norm_eps (1e-8), the FFN input norm's its rms_norm_eps (1e-5); both
// given here, not the kernels' kRmsEpsilon. Norm weights are F32 (a GGUF's).
#include "metal/CommandGraph.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>

namespace splash::ops {

struct GlimmerSandwichEpsilons final {
  float post = 1e-8F;
  float norm = 1e-5F;
};

// Step 1's buffers, bf16 rows of the hidden size: the attention's o_proj rows and the layer's input in; h and the
// FFN's input out. h may be the residual's own rows (each thread reads its columns before it writes them).
struct GlimmerAttentionResidualBuffers final {
  metal::MetalBuffer attention;
  metal::MetalBuffer residual;
  metal::MetalBuffer h;
  metal::MetalBuffer ffnInput;
};

struct GlimmerSandwich final {
  // `rows` rows of `width` (1 to GLIMMER_SANDWICH_MAXIMUM_WIDTH), F32 weights of `width` values: throws otherwise.
  static void addAttentionResidual(metal::CommandGraph &graph, const GlimmerAttentionResidualBuffers &buffers,
                                   const NormWeights &attentionOutputNorm, const NormWeights &ffnNorm,
                                   uint32_t rows, uint32_t width, GlimmerSandwichEpsilons epsilons);
  // Step 3: `ffn` (bf16 rows), onto `h`, into `output` (which may be h's rows).
  static void addFfnResidual(metal::CommandGraph &graph, const metal::MetalBuffer &ffn, const metal::MetalBuffer &h,
                             const NormWeights &ffnOutputNorm, const metal::MetalBuffer &output, uint32_t rows,
                             uint32_t width, GlimmerSandwichEpsilons epsilons);
};

} // namespace splash::ops
