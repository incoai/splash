#include "ops/Pixtral.hpp"

#include "metal/abi/LatentExperts.h"
#include "metal/abi/Vision.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"

#include <algorithm>
#include <cmath>

namespace splash::ops {

using metal::CommandGraph;
using metal::MetalBuffer;

uint64_t Pixtral::plannedArenaBytes(uint32_t maximumPatches) noexcept {
  const uint32_t patches = std::min(maximumPatches, maxSide * maxSide);
  if (patches < 4) return 0;
  const uint64_t padded = DenseAttention::paddedKeys(patches);
  return (uint64_t{5} * hidden * padded + uint64_t{2} * intermediate * padded + intermediate) * 2ULL;
}

Pixtral::Pixtral(metal::MetalBackend &backend, PixtralWeights weights, uint32_t maximumPatches)
    : linear_(backend.capabilities()), attention_(backend.capabilities()), weights_(std::move(weights)),
      patches_(std::min(maximumPatches, maxSide * maxSide)) {
  if (patches_ < 4) throw std::invalid_argument("Pixtral requires a complete 2x2 grid");
  const auto buffer = [&](uint64_t values) {
    auto b = backend.allocateBuffer(values * 2, metal::BufferStorage::Shared, "Pixtral scratch");
    bytes_ += b.allocatedBytes();
    return b;
  };
  const auto padded = DenseAttention::paddedKeys(patches_);
  zeros_ = buffer(intermediate);
  initializeConstants();
  residual_ = buffer(padded * hidden);
  norm_ = buffer(padded * hidden);
  q_ = buffer(padded * hidden);
  k_ = buffer(padded * hidden);
  v_ = buffer(padded * hidden);
  gate_ = buffer(padded * intermediate);
  up_ = buffer(padded * intermediate);
}

std::array<MetalBuffer, 8> Pixtral::scratchBuffers() const noexcept {
  return {zeros_, residual_, norm_, q_, k_, v_, gate_, up_};
}

void Pixtral::initializeConstants() const noexcept {
  std::fill_n(static_cast<uint16_t *>(zeros_.contents()), intermediate, uint16_t{0});
}

void Pixtral::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                     const MetalBuffer &embeddings) const {
  if (!grid.valid() || grid.height > maxSide || grid.width > maxSide || grid.patches() > patches_)
    throw std::invalid_argument("image exceeds Pixtral grid");
  const auto rows = static_cast<uint32_t>(grid.patches()), merged = grid.mergedTokens();
  const VisionGridParams size{grid.height, grid.width};
  const auto &w = weights_;
  requireBytes(pixels, grid.pixelBytes(patch), "Pixtral pixels");
  requireBytes(embeddings, merged * output * 2, "Pixtral embeddings");
  requireBytes(w.patches, hidden * 588 * 2, "Pixtral convolution");
  auto norm = [&](MetalBuffer input, MetalBuffer scale, MetalBuffer out) {
    requireBytes(scale, hidden * 2, "Pixtral RMS scale");
    graph.add("pixtral_norm", {input, scale, out}, {rows, 1, 1});
  };
  auto project = [&](MetalBuffer x, MetalBuffer weight, MetalBuffer out, uint32_t inputs, uint32_t outputs,
                     uint32_t count, DenseEpilogue epilogue = DenseEpilogue::None) {
    const DenseWeights matrix{weight, zeros_};
    DenseLinear::requireWeights(matrix, outputs, inputs, "Pixtral projection");
    linear_.add(graph, matrix, outputs, inputs, x, out, count, epilogue);
  };
  auto add = [&] { graph.add("shared_routed_sum", {residual_, q_}, {rows * hidden / 256, 1, 1}); };
  graph.add("pixtral_patches", {pixels, gate_}, size, {rows * 3, 1, 1}, {196, 1, 1});
  graph.add("text_project_bf16", {gate_, w.patches, norm_}, TextProjectionParams{588, hidden, rows},
            {hidden / 8, (rows + 7) / 8, 1});
  norm(norm_, w.inputNorm, residual_);
  const auto heads = [](MetalBuffer b) { return HeadTensor{b, 128, hidden}; };
  const DenseAttentionTensors attention{heads(q_), heads(k_), heads(v_), heads(norm_)};
  for (const auto &block : w.blocks) {
    norm(residual_, block.attentionNorm, norm_);
    project(norm_, block.q, q_, hidden, hidden, rows);
    project(norm_, block.k, k_, hidden, hidden, rows);
    project(norm_, block.v, v_, hidden, hidden, rows);
    graph.add("pixtral_rope", {q_, k_}, size, {rows * hidden / 512, 1, 1});
    attention_.add(graph, attention, 16, 128, rows, 1.0F / std::sqrt(128.0F));
    project(norm_, block.out, q_, hidden, hidden, rows);
    add();
    norm(residual_, block.ffnNorm, norm_);
    project(norm_, block.gate, gate_, hidden, intermediate, rows);
    project(norm_, block.up, up_, hidden, intermediate, rows);
    graph.add("pixtral_swiglu", {gate_, up_}, {rows * intermediate / 256, 1, 1});
    project(gate_, block.down, q_, intermediate, hidden, rows);
    add();
  }
  norm(residual_, w.mergerNorm, norm_);
  graph.add("pixtral_merge", {norm_, gate_}, size, {rows * hidden / 256, 1, 1});
  project(gate_, w.merge, norm_, hidden * 4, hidden, merged);
  project(norm_, w.adaptIn, up_, hidden, output, merged, DenseEpilogue::GeluTanh);
  project(up_, w.adaptOut, embeddings, output, output, merged);
}

void Pixtral::inject(CommandGraph &graph, const MetalBuffer &rows, const MetalBuffer &streams,
                     uint32_t start, uint32_t count) {
  requireBytes(rows, uint64_t{count} * output * 2, "Pixtral rows");
  requireBytes(streams, (uint64_t{start} + count) * 3 * output * 4, "Pixtral residuals");
  graph.add("pixtral_inject", {rows, streams}, start, {count * output / 256, 1, 1});
}

} // namespace splash::ops
