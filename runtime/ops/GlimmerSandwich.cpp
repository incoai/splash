#include "ops/GlimmerSandwich.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/GlimmerSandwich.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

GlimmerSandwichParams params(uint32_t rows, uint32_t width, GlimmerSandwichEpsilons epsilons) {
  if (!rows || rows > SPLASH_PREFILL_TOKEN_BUDGET)
    throw std::invalid_argument("Glimmer sandwich rows: 1 to " + std::to_string(SPLASH_PREFILL_TOKEN_BUDGET));
  if (!width || width > GLIMMER_SANDWICH_MAXIMUM_WIDTH)
    throw std::invalid_argument("Glimmer sandwich width: 1 to " + std::to_string(GLIMMER_SANDWICH_MAXIMUM_WIDTH));
  if (!(epsilons.post > 0.0F) || !(epsilons.norm > 0.0F))
    throw std::invalid_argument("Glimmer sandwich epsilons are positive");
  return {rows, width, epsilons.post, epsilons.norm};
}

void requireF32(const NormWeights &weights, uint32_t width, const char *what) {
  if (!weights.float32) throw std::invalid_argument(std::string(what) + " is F32 (a GGUF's)");
  requireBytes(weights.buffer, weights.bytes(width), what);
}

uint64_t bf16Rows(uint32_t rows, uint32_t width) { return uint64_t{rows} * width * sizeof(uint16_t); }

} // namespace

void GlimmerSandwich::addAttentionResidual(metal::CommandGraph &graph, const GlimmerAttentionResidualBuffers &b,
                                           const NormWeights &attentionOutputNorm, const NormWeights &ffnNorm,
                                           uint32_t rows, uint32_t width, GlimmerSandwichEpsilons epsilons) {
  const GlimmerSandwichParams p = params(rows, width, epsilons);
  requireF32(attentionOutputNorm, width, "Glimmer post_attention_norm");
  requireF32(ffnNorm, width, "Glimmer ffn_norm");
  const uint64_t bytes = bf16Rows(rows, width);
  for (const auto &[buffer, what] : {std::pair{&b.attention, "Glimmer attention output"},
                                     std::pair{&b.residual, "Glimmer residual"}, std::pair{&b.h, "Glimmer h"},
                                     std::pair{&b.ffnInput, "Glimmer FFN input"}})
    requireBytes(*buffer, bytes, what);
  graph.add("glimmer_attention_residual",
            {b.attention, b.residual, attentionOutputNorm.buffer, ffnNorm.buffer, b.h, b.ffnInput}, p,
            {rows, 1, 1}, {GLIMMER_SANDWICH_THREADS, 1, 1});
}

void GlimmerSandwich::addFfnResidual(metal::CommandGraph &graph, const metal::MetalBuffer &ffn,
                                     const metal::MetalBuffer &h, const NormWeights &ffnOutputNorm,
                                     const metal::MetalBuffer &output, uint32_t rows, uint32_t width,
                                     GlimmerSandwichEpsilons epsilons) {
  const GlimmerSandwichParams p = params(rows, width, epsilons);
  requireF32(ffnOutputNorm, width, "Glimmer post_ffw_norm");
  const uint64_t bytes = bf16Rows(rows, width);
  requireBytes(ffn, bytes, "Glimmer FFN output");
  requireBytes(h, bytes, "Glimmer h");
  requireBytes(output, bytes, "Glimmer layer output");
  graph.add("glimmer_ffn_residual", {ffn, h, ffnOutputNorm.buffer, output}, p, {rows, 1, 1},
            {GLIMMER_SANDWICH_THREADS, 1, 1});
}

} // namespace splash::ops
