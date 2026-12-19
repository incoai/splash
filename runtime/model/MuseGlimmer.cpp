#include "model/MuseGlimmer.hpp"

#include "model/GgufTarget.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SparseRowStore.hpp"

namespace splash::model {

// A layer image holds its input norm, its attention (readQwenAttention: the
// queries with every head's gate after them, a segment of their own where
// the gate's format is not the queries', k and v, the q/k norms and the
// output projection), the attention output's post norm, the norm before its
// FFN, the dense gate, up and down, and the FFN output's post norm
// (GgufImage.cpp MuseGlimmerGguf, and SafetensorsImage.cpp's from an MLX
// checkpoint), every norm F32. The norms before its attention and its FFN,
// its q/k norms and its final norm run at its stated epsilon
// (statedNormEpsilon); its post norms at postNormEpsilon.
MuseGlimmerWeights loadMuseGlimmerWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                          const QwenTargetFiles &files) {
  return loadQwenTarget<MuseGlimmerWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        MuseGlimmerWeights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        for (uint32_t index = 0; index < layout.layers; ++index) {
          WeightFile file = loader.layer(index);
          MuseGlimmerLayerWeights &layer = result.layers.emplace_back();
          layer.inputNorm = format.norm(file, layout.hiddenSize, "input-norm");
          layer.mixer = readQwenAttention(file, format, layout);
          layer.postMixerNorm = format.norm(file, layout.hiddenSize, "post-mixer-norm");
          layer.postAttentionNorm = format.norm(file, layout.hiddenSize, "post-attention-norm");
          layer.gateProjection = format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
          layer.upProjection = format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
          layer.downProjection = format.projection(file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
          layer.postFfnNorm = format.norm(file, layout.hiddenSize, "post-ffn-norm");
          QwenAttentionWeights &attention = std::get<QwenAttentionWeights>(layer.mixer);
          for (ops::NormWeights *norm : {&layer.inputNorm, &layer.postAttentionNorm, &attention.queryNorm,
                                         &attention.keyNorm})
            norm->epsilon = layout.statedNormEpsilon;
          for (ops::NormWeights *norm : {&layer.postMixerNorm, &layer.postFfnNorm})
            norm->epsilon = layout.postNormEpsilon;
          file.finish();
          result.files.push_back(file.record());
        }
        readQwenTargetHead(result, layout, loader, format);
        result.finalNorm.epsilon = layout.statedNormEpsilon;
        return result;
      });
}

const ops::BlockMoeWeights *qwenMoeBlock(const MuseGlimmerLayerWeights &) noexcept { return nullptr; }

ops::SwiGluProjections denseFfn(const MuseGlimmerLayerWeights &layer) noexcept {
  return {&layer.gateProjection, &layer.upProjection, &layer.downProjection};
}

SparseRowStoreOptions streamedTableRows(const MuseGlimmerLayout &) { return {}; }

SafetensorsTargetPlan safetensorsTargetPlan(const MuseGlimmerLayout &layout) {
  return {.layerImages = layout.layers,
          .firstMoeLayer = layout.leadingDenseLayers,
          .images = [layout](const SafetensorsCheckpoint &checkpoint, gguf::PlanOptions options) {
            return SafetensorsTargetPlan::Images{safetensors::planMuseGlimmerImages(checkpoint, layout, options), true};
          }};
}

} // namespace splash::model
