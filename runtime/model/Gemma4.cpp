#include "model/Gemma4.hpp"

#include "model/QwenTargetLoader.hpp"

#include <algorithm>
#include <span>
#include <stdexcept>

namespace splash::model {

// A layer image holds, in order (GgufImage.cpp Gemma4Gguf): attn_norm; the
// attention's q, k and (a sliding layer's) v as one fused projection, its q
// and k norms of its head dimension and its output projection;
// post_attention_norm; ffn_norm, the dense gate, up and down, post_ffw_norm_1;
// pre_ffw_norm_2, the router's input scale, the MoE block (readMoeBlock:
// router, routed experts, expert scales); post_ffw_norm_2; post_ffw_norm;
// layer_output_scale. The head image holds output_norm, a GGUF's rope_freqs
// and the logits projection. An MLX checkpoint's images hold the same
// sections from its own tensors (Gemma4Target.cpp safetensorsTargetPlan) but
// rope_freqs, which it does not store: ropeFactors stays empty, and no kernel
// reads it (the RoPE tables are the layout's).
Gemma4Weights loadGemma4Weights(metal::MetalBackend &backend, Gemma4Layout layout, const QwenTargetFiles &files) {
  const bool gguf = std::holds_alternative<std::reference_wrapper<GgufTargetLoader>>(files);
  return loadQwenTarget<Gemma4Weights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &experts) {
        Gemma4Weights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        const uint32_t hidden = layout.hiddenSize;
        for (uint32_t index = 0; index < layout.layers; ++index) {
          const auto attention = layout.attentionGeometry(index);
          WeightFile file = loader.layer(index);
          Gemma4LayerWeights &layer = result.layers.emplace_back();
          layer.inputNorm = format.norm(file, hidden, "input-norm");
          layer.mixer.inputProjection =
              attention.sharedKv ? format.fused(file, attention.projectedWidth(), hidden, {"attn-q", "attn-k"})
                                 : format.fused(file, attention.projectedWidth(), hidden, {"attn-q", "attn-k", "attn-v"});
          layer.mixer.queryNorm = format.norm(file, attention.headDimension, "query-norm");
          layer.mixer.keyNorm = format.norm(file, attention.headDimension, "key-norm");
          layer.mixer.outputProjection = format.projection(file, hidden, attention.queryWidth(), "attention-output");
          layer.attentionOutputNorm = format.norm(file, hidden, "post-attention-norm");
          layer.denseNorm = format.norm(file, hidden, "dense-ffn-norm");
          layer.dense = Gemma4DenseFfnWeights{format.projection(file, layout.intermediateSize, hidden, "mlp-gate"),
                                              format.projection(file, layout.intermediateSize, hidden, "mlp-up"),
                                              format.projection(file, hidden, layout.intermediateSize, "mlp-down")};
          layer.denseOutputNorm = format.norm(file, hidden, "dense-ffn-output-norm");
          layer.moeNorm = format.norm(file, hidden, "moe-norm");
          layer.routerInputScale = format.norm(file, hidden, "router-input-scale");
          layer.moe = readMoeBlock(file, layout, experts, layout.moeBlock(index));
          layer.moeOutputNorm = format.norm(file, hidden, "moe-output-norm");
          layer.ffnOutputNorm = format.norm(file, hidden, "ffn-output-norm");
          layer.layerOutputScale = file.section(kFloat32Bytes, "layer-output-scale");
          file.finish();
          result.files.push_back(file.record());
        }
        {
          WeightFile file = loader.head();
          result.finalNorm = format.norm(file, hidden, "final-norm");
          if (gguf)
            result.ropeFactors =
                file.section(uint64_t{layout.fullAttentionRotaryPairs} * kFloat32Bytes, "rope-factors");
          // Under an output keep-list the rows of its tokens alone, of each
          // vocabulary token its row, the first that holds it, and of each
          // row but the padding its token (a DFlash2 draft's columns).
          const std::span<const uint32_t> kept =
              gguf ? std::span<const uint32_t>{}
                   : std::get<std::reference_wrapper<SafetensorsTargetLoader>>(files).get().headRows();
          const uint32_t rows = kept.empty() ? layout.vocabularySize : static_cast<uint32_t>(kept.size());
          result.logitsProjection = format.projection(file, rows, hidden, "logits");
          if (!kept.empty()) {
            result.headTokenRows = backend.allocateBuffer(layout.vocabularySize * sizeof(uint32_t),
                                                          metal::BufferStorage::Shared, "head token rows");
            const std::span tokenRows(static_cast<uint32_t *>(result.headTokenRows.contents()), layout.vocabularySize);
            std::ranges::fill(tokenRows, ~0u);
            for (uint32_t row = rows; row-- > 0;) tokenRows[kept[row]] = row;
            const uint32_t tokens = tokenRows[kept.back()] + 1;
            result.headColumnTokens = {backend.allocateBuffer(tokens * sizeof(uint32_t),
                                                              metal::BufferStorage::Shared, "head column tokens"),
                                       tokens};
            std::ranges::copy(kept.first(tokens), static_cast<uint32_t *>(result.headColumnTokens.tokens.contents()));
          }
          // bf16 logits would round near-ties together (readQwenTargetHead).
          result.logitsProjection.destination = ops::FloatOutput::Float32;
          file.finish();
          result.files.push_back(file.record());
        }
        {
          WeightFile file = loader.embedding();
          result.tokenEmbedding = format.embedding(file, layout.vocabularySize, hidden);
          file.finish();
          result.files.push_back(file.record());
        }
        return result;
      });
}

const ops::BlockMoeWeights *qwenMoeBlock(const Gemma4LayerWeights &layer) noexcept { return &layer.moe; }

std::optional<ops::SwiGluProjections> denseFfn(const Gemma4LayerWeights &layer) noexcept {
  return layer.dense.projections();
}

} // namespace splash::model
