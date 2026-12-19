#include "model/Glimmer.hpp"

#include "model/QwenTargetLoader.hpp"

#include <stdexcept>
#include <variant>

namespace splash::model {

// A layer image holds, in order (GgufImage.cpp GlimmerGguf): attn_norm; the
// gated query projection (q and attn_gate zipped per head), attn_k and
// attn_v, which readQwenAttention reads as one fused projection of
// packedFullWidth (8192 + 256 + 256 rows), the q and k norms and attn_output;
// post_attention_norm; ffn_norm; ffn_gate, ffn_up, ffn_down; post_ffw_norm.
// The head image holds output_norm and the untied output (readQwenTargetHead).
GlimmerWeights loadGlimmerWeights(metal::MetalBackend &backend, GlimmerLayout layout, const QwenTargetFiles &files) {
  if (!std::holds_alternative<std::reference_wrapper<GgufTargetLoader>>(files))
    throw std::invalid_argument("Muse Glimmer loads from a GGUF alone");
  return loadQwenTarget<GlimmerWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        GlimmerWeights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        const uint32_t hidden = layout.hiddenSize;
        for (uint32_t index = 0; index < layout.layers; ++index) {
          WeightFile file = loader.layer(index);
          GlimmerLayerWeights &layer = result.layers.emplace_back();
          layer.inputNorm = format.norm(file, hidden, "input-norm");
          layer.mixer = readQwenAttention(file, format, layout);
          layer.attentionOutputNorm = format.norm(file, hidden, "post-attention-norm");
          layer.ffnNorm = format.norm(file, hidden, "ffn-norm");
          layer.ffn = GlimmerFfnWeights{format.projection(file, layout.intermediateSize, hidden, "mlp-gate"),
                                        format.projection(file, layout.intermediateSize, hidden, "mlp-up"),
                                        format.projection(file, hidden, layout.intermediateSize, "mlp-down")};
          layer.ffnOutputNorm = format.norm(file, hidden, "ffn-output-norm");
          file.finish();
          result.files.push_back(file.record());
        }
        readQwenTargetHead(result, layout, loader, format);
        return result;
      });
}

const ops::BlockMoeWeights *qwenMoeBlock(const GlimmerLayerWeights &) noexcept { return nullptr; }

std::optional<ops::SwiGluProjections> denseFfn(const GlimmerLayerWeights &layer) noexcept {
  return layer.ffn.projections();
}

} // namespace splash::model
