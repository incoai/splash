#pragma once

// Gemma 4's sandwich norms and FFN block (kernels/shared/gemma4_ffn.metal), in llama.cpp's op
// order. A layer, after its attention's o_proj rows:
//   1. addInputs: h = residual + rms(attention) * post_attention_norm, and from rms(h) the dense FFN's input
//      (* ffn_norm), the experts' (* pre_ffw_norm_2) and the router's (* hidden^-1/2 * ffn_gate_inp.scale), one
//      dispatch.
//   2. The MoE block on the experts' input, its router on the router's (MoeBuffers::routerInput): MoE::addRouting,
//      the load of streamed experts, MoE::addResident / addExpertOutputs (no combine: step 4 sums the routes). Its
//      shape is the layout's moeBlockShape(): Softmax, no shared expert, GELU-tanh experts, each expert's down
//      product times its ffn_down_exps.scale (BlockMoeWeights::expertScales[2]).
//   3. addDense: the dense FFN, down(gelu_tanh(gate x) * up x), beside the MoE block (it may run beside a streamed
//      block's load).
//   4. addOutput: rms(rms(dense) * post_ffw_norm_1 + rms(sum of routes) * post_ffw_norm_2) * post_ffw_norm + h,
//      times layer_output_scale: the layer's output, the next layer's residual. Under MoeShape::massRanks
//      rms(sum of routes) is times the row's routing weights' sum (arXiv 2612.13386's token alpha, after the norm).
// Every norm's epsilon is SPLASH_RMS_EPSILON (1e-6, Gemma's), its weights plain w (not 1 + w).

#include "metal/CommandGraph.hpp"
#include "metal/abi/Gemma4Ffn.h"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>

namespace splash::ops {

// The router's input scale, hidden^-1/2, as llama.cpp computes it: 1.0f / sqrtf((float) n_embd) in fp32
// (gemma4.cpp:393). The one place it is computed.
[[nodiscard]] float gemma4RouterScale(uint32_t hiddenSize) noexcept;

// Step 1's buffers, bf16 rows of the hidden size: the attention's o_proj rows and the layer's input (the residual
// stream) in; h and the three normed inputs out, the router's in fp32 (, MoeBuffers::routerInputType).
// h may be the residual's own rows: each thread reads its columns of the residual before it writes them, and a
// command's dispatches run in order on one serial encoder, which binds a buffer at two indices as Metal allows.
struct Gemma4FfnInputBuffers final {
  metal::MetalBuffer attention;
  metal::MetalBuffer residual;
  metal::MetalBuffer h;
  metal::MetalBuffer denseInput;
  metal::MetalBuffer moeInput;
  metal::MetalBuffer routerInput;
};
// Step 1's weights, all F32 (a GGUF's) or all bf16: post_attention_norm, ffn_norm, pre_ffw_norm_2 and
// ffn_gate_inp.scale as stored (the kernel multiplies by gemma4RouterScale).
struct Gemma4FfnInputWeights final {
  NormWeights attentionOutputNorm;
  NormWeights denseNorm;
  NormWeights moeNorm;
  NormWeights routerInputScale;
};

// Step 3's projections: gate, up, down of the dense FFN, and optionally gate and up side by side
// (Projection::sideBySide({gate, up}), owned by the caller), which then runs as one projection whose segments give
// each tensor's bits of its own plan.
struct Gemma4DenseProjections final {
  const Projection *gate = nullptr;
  const Projection *up = nullptr;
  const Projection *down = nullptr;
  const Projection *gateUp = nullptr;
};
// Step 3's buffers, bf16 rows: the normed input (hidden); gate's output (intermediate), or with gate and up side by
// side both (rows of gate | up, twice the intermediate); up's output (intermediate) where they run apart, else
// unbound; the intermediate; the output (hidden); and the projections' scratch.
// Each projection's input and output hold its plan's storage rows (LinearPlan::storageRows), which
// past a tile's height pad the rows (33 -> 48, 1363 -> 1408): a buffer of exactly `rows` rows is refused
// (Linear::add). denseStorageRows gives the most of the block's plans, where a caller places up after gate.
struct Gemma4DenseBuffers final {
  metal::MetalBuffer input;
  metal::MetalBuffer gate;
  metal::MetalBuffer up;
  metal::MetalBuffer intermediate;
  metal::MetalBuffer output;
  LinearScratch scratch;
};

// Step 4's weights: post_ffw_norm_1, post_ffw_norm_2, post_ffw_norm (all F32 or all bf16) and layer_output_scale,
// one F32.
struct Gemma4FfnOutputWeights final {
  NormWeights denseOutputNorm;
  NormWeights moeOutputNorm;
  NormWeights ffnOutputNorm;
  metal::MetalBuffer layerOutputScale;
};

struct Gemma4Ffn final {
  // The kernels' parameters, checked: 1 to SPLASH_PREFILL_TOKEN_BUDGET rows of 1 to GEMMA4_FFN_MAXIMUM_WIDTH values,
  // and at least one route a row. Throw std::invalid_argument otherwise.
  [[nodiscard]] static Gemma4FfnInputParams inputParams(uint32_t rows, uint32_t width);
  // With `mass`, the normed MoE output is times its routing weights' sum (MoeShape::massRanks).
  [[nodiscard]] static Gemma4FfnOutputParams outputParams(uint32_t rows, uint32_t width, uint32_t routesPerRow,
                                                          bool mass = false);
  // gelu(gate) * up of rows of `width`, gate's from column gateOffset of rows gateStride apart, up's from upOffset of
  // rows upStride apart, each within its stride.
  [[nodiscard]] static Gemma4GegluParams gegluParams(uint32_t rows, uint32_t width, uint32_t gateStride,
                                                     uint32_t gateOffset, uint32_t upStride, uint32_t upOffset);
  // The kernel of weights all F32 ("<name>_f32") or all bf16 ("<name>"); throws for a mix or a buffer short of
  // `width` values.
  [[nodiscard]] static std::string kernel(std::string_view name, std::initializer_list<const NormWeights *> weights,
                                          uint32_t width);

  // Step 1 for `rows` rows of `width`.
  static void addInputs(metal::CommandGraph &graph, const Gemma4FfnInputBuffers &buffers,
                        const Gemma4FfnInputWeights &weights, uint32_t rows, uint32_t width);
  // Step 3 for `rows` rows on `linear`'s plans of a chunk of `chunkRows` rows (0: `rows`): gate and up (side by
  // side where given, into buffers.gate), gemma4_geglu into the intermediate, down into the output.
  static void addDense(metal::CommandGraph &graph, const Linear &linear, const Gemma4DenseProjections &projections,
                       const Gemma4DenseBuffers &buffers, uint32_t rows, uint32_t chunkRows = 0);
  // The rows of storage addDense's plans of `rows` rows (of a chunk of `chunkRows`, 0: `rows`) bind:
  // the most LinearPlan::storageRows of gate | up (or gate and up apart) and down. Each of its buffers holds at
  // least these rows of its width.
  [[nodiscard]] static uint32_t denseStorageRows(const Linear &linear, const Gemma4DenseProjections &projections,
                                                 uint32_t rows, uint32_t chunkRows = 0);
  // Step 4 of the MoE step `plan` (its rows, hidden size and routes a row), whose routes' outputs the scratch of
  // `moe` holds (MoE::addExpertOutputs), and the dense FFN's output rows `dense`, onto `h`, into `output`.
  static void addOutput(metal::CommandGraph &graph, const metal::MetalBuffer &dense, const MoeBuffers &moe,
                        const MoePlan &plan, const metal::MetalBuffer &h, const Gemma4FfnOutputWeights &weights,
                        const metal::MetalBuffer &output);
  // Embedding::add's gather of `rows` tokens' rows of `table` into bf16 `output`, each value its fp32
  // decode times `scale` before its one rounding (gemma4_embed_<format>): the rows the first layer reads, times the
  // layout's embeddingScale (QwenTarget::addEmbedding), as llama.cpp scales its F32 rows.
  static void addScaledEmbedding(metal::CommandGraph &graph, const metal::MetalBuffer &tokens,
                                 const EmbeddingWeights &table, const metal::MetalBuffer &output, uint32_t rows,
                                 float scale);
  // An MTP drafter layer's end (gemma4_mtp_output) of `rows` rows of `width`: (h + rms(ffn) * norm) * scalar, its
  // norm and scalar bf16, into `output`, which may be h.
  static void addMtpOutput(metal::CommandGraph &graph, const metal::MetalBuffer &ffn, const metal::MetalBuffer &h,
                           const NormWeights &norm, const metal::MetalBuffer &scalar, const metal::MetalBuffer &output,
                           uint32_t rows, uint32_t width);
  // The first index of the largest of `values` fp32 logits into token[0], through kArgmaxGroups values and indices;
  // with `indexTokens`, `values` ascending U32s, the one at that index, ties going to the least.
  static constexpr uint32_t kArgmaxGroups = 256;
  static void addArgmax(metal::CommandGraph &graph, const metal::MetalBuffer &logits, uint32_t values,
                        const metal::MetalBuffer &groupValues, const metal::MetalBuffer &groupIndices,
                        const metal::MetalBuffer &token, const metal::MetalBuffer &indexTokens = {});
};

} // namespace splash::ops
