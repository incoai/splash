#include "model/Qwen3_8.hpp"
#include "model/QwenTargetLoader.hpp"

#include <cstring>
#include <map>

namespace splash::model {
namespace {

// Attaches a Prism ML GGUF's input rotation (ops::InputRotation) to the
// projections the metadata names (GgufRotation::weights, checked by
// gguf::planImages to name every repacked tensor but output.weight, which a
// GGUF may leave unrotated), and to the token table only when the metadata
// names it as a rotated table. A named projection multiplies H (D x), or
// D (H x) of the explicit-post form; the token table gathers D (H r). The
// GDN writes its value heads grouped, the order of its rotated output
// projection's inputs. One signs buffer per input width; the manifest
// fingerprint covers the signs and the form.
void rotateInputs(metal::MetalBackend &backend, Qwen3_8Weights &weights, const GgufRotation &rotation) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  std::map<uint32_t, metal::MetalBuffer> signs;
  std::string identity = weights.manifestFingerprintSha256 + " input rotation" +
                         (rotation.explicitPost ? " explicit-post" : " explicit");
  for (const auto &[width, values] : rotation.signs) {
    metal::MetalBuffer buffer = backend.allocateBuffer(width, metal::BufferStorage::Shared, "rotation-signs");
    std::memcpy(buffer.contents(), values.data(), width);
    identity += " " + std::to_string(width) + ":" +
                weightDigest(std::span(reinterpret_cast<const uint8_t *>(values.data()), values.size()));
    signs.emplace(width, std::move(buffer));
  }
  const auto signsOf = [&](uint32_t width) {
    const auto found = signs.find(width);
    if (found == signs.end()) throw WeightStoreError("the rotation has no signs of width " + std::to_string(width));
    return found->second;
  };
  const auto named = [&](const std::string &tensor) { return rotation.weights.contains(tensor); };
  const auto rotate = [&](ops::Projection &projection, bool apply) {
    if (!apply) return;
    projection.rotation.signs = signsOf(projection.inputSize);
    projection.rotation.explicitPost = rotation.explicitPost;
  };
  for (uint32_t index = 0; index < weights.layers.size(); ++index) {
    auto &layer = weights.layers[index];
    // The GGUF tensor names of this layer's projections, in the planner's
    // (GgufImage.cpp mixerImage/ffnImage): a fused projection takes either
    // its tensors' names or the fused tensor's.
    const std::string prefix = "blk." + std::to_string(index) + ".";
    if (auto *attention = std::get_if<QwenAttentionWeights>(&layer.mixer)) {
      rotate(attention->inputProjection,
             named(prefix + "attn_q.weight") || named(prefix + "attn_k.weight") ||
                 named(prefix + "attn_v.weight"));
      rotate(attention->outputProjection, named(prefix + "attn_output.weight"));
    } else if (auto *gdn = std::get_if<QwenGdnWeights>(&layer.mixer)) {
      rotate(gdn->inputProjection,
             named(prefix + "attn_qkv.weight") || named(prefix + "attn_gate.weight") ||
                 named(prefix + "attn_qkv_gate.weight"));
      rotate(gdn->outputProjection, named(prefix + "ssm_out.weight"));
      if (named(prefix + "ssm_out.weight")) gdn->outputHeadOrder = ops::GdnHeadOrder::Grouped;
    }
    rotate(layer.gateProjection, named(prefix + "ffn_gate.weight"));
    rotate(layer.upProjection, named(prefix + "ffn_up.weight"));
    rotate(layer.downProjection, named(prefix + "ffn_down.weight"));
  }
  rotate(weights.logitsProjection, named("output.weight"));
  if (rotation.tables.contains("token_embd.weight")) {
    weights.tokenEmbedding.rotation.signs = signsOf(weights.tokenEmbedding.inputSize);
    weights.tokenEmbedding.rotation.explicitPost = rotation.explicitPost;
  }
  weights.manifestFingerprintSha256 = weightDigest(identity);
  weights.actualAllocatedBytes += metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

} // namespace

const ops::BlockMoeWeights *qwenMoeBlock(const Qwen3_8LayerWeights &) noexcept { return nullptr; }
std::optional<ops::SwiGluProjections> denseFfn(const Qwen3_8LayerWeights &layer) noexcept {
  return ops::SwiGluProjections{&layer.gateProjection, &layer.upProjection, &layer.downProjection};
}

Qwen3_8Weights loadQwen3_8Weights(metal::MetalBackend &backend, Qwen3_8Layout layout,
                                  const QwenTargetFiles &files) {
  const auto readFfn = [&](WeightFile &file, Qwen3_8LayerWeights &layer, const BlockTargetFormat &format, uint32_t) {
    layer.gateProjection =
        format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
    layer.upProjection =
        format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
    layer.downProjection =
        format.projection(file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
  };
  Qwen3_8Weights weights = loadQwenTarget<Qwen3_8Weights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        return readQwenTargetWeights<Qwen3_8Weights>(layout, loader, format, readFfn);
      });
  if (const auto *gguf = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files))
    if (const std::optional<GgufRotation> &rotation = gguf->get().rotation()) rotateInputs(backend, weights, *rotation);
  return weights;
}

} // namespace splash::model
