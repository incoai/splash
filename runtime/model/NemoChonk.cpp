#include "model/NemoChonk.hpp"

#include "model/QwenTargetLoader.hpp"

#include <cstdint>
#include <cstring>
#include <map>
#include <string_view>

namespace splash::model {
namespace {

constexpr uint32_t kStreams = NemoChonkLayout::kStreams;

metal::MetalBuffer readFactors(WeightFile &file, uint32_t count, std::string_view label) {
  return file.section(count * kFloat32Bytes, label);
}

ops::LayerNormWeights readLayerNorm(WeightFile &file, uint32_t width, std::string_view label) {
  const metal::MetalBuffer weight = file.section(width * kBFloat16Bytes, label);
  return {weight, file.section(width * kBFloat16Bytes, label)};
}

NemoChonkDeltaWeights readDeltaProduct(WeightFile &file, const BlockTargetFormat &format,
                                       const NemoChonkLayout &layout) {
  const ops::DeltaProductShape &shape = layout.deltaProduct;
  NemoChonkDeltaWeights delta;
  delta.inputProjection = format.fused(file, shape.packedWidth, layout.hiddenSize,
                                       {{"delta-qkvz", shape.channels() + shape.outputWidth()}, "delta-beta-alpha"});
  delta.inputProjection.bf16Inputs = true;
  delta.rule.convolution =
      file.section(uint64_t{shape.channels()} * kGdnConvolutionTaps * kBFloat16Bytes, "delta-convolution");
  delta.rule.decay = file.section(shape.heads * kFloat32Bytes, "delta-decay");
  delta.rule.timeBias = file.section(shape.heads * kFloat32Bytes, "delta-time-bias");
  delta.rule.norm = format.norm(file, shape.outputWidth(), "delta-norm");
  delta.outputProjection = format.projection(file, layout.hiddenSize, shape.outputWidth(), "delta-output");
  delta.outputProjection.bf16Inputs = true;
  return delta;
}

NemoChonkAttentionWeights readAttention(WeightFile &file, const BlockTargetFormat &format,
                                        const NemoChonkLayout &layout) {
  const uint32_t packedWidth = layout.attention().packedWidth();
  NemoChonkAttentionWeights attention;
  attention.inputProjection = format.fused(file, packedWidth, layout.hiddenSize, {{"attn-qkv", packedWidth}});
  attention.inputProjection.int8BySegment = true;
  attention.indexer.queryNorm = readLayerNorm(file, layout.hiddenSize, "indexer-query-norm");
  attention.indexer.query = readFloatSegment(file, "indexer-query");
  attention.indexer.key = readFloatSegment(file, "indexer-key");
  attention.indexer.keyNorm = readLayerNorm(file, layout.indexerHeadDimension, "indexer-key-norm");
  attention.indexer.headWeights = readFloatSegment(file, "indexer-head-weights");
  attention.outputProjection = format.projection(file, layout.hiddenSize, layout.attentionWidth, "attention-output");
  return attention;
}

// A block's image, in its order (NemoChonkGguf.cpp).
NemoChonkLayerWeights readLayer(WeightFile &file, const BlockTargetFormat &format, const NemoChonkLayout &layout,
                                const MoeExperts &experts, uint32_t block) {
  const uint32_t hidden = layout.hiddenSize, latent = layout.sizes.latentSize;
  NemoChonkLayerWeights layer;
  layer.mixerRead = readFactors(file, kStreams, "mixer-read");
  layer.mixerNorm = format.norm(file, hidden, "mixer-norm");
  if (layout.isFullAttentionLayer(block)) layer.mixer = readAttention(file, format, layout);
  else layer.mixer = readDeltaProduct(file, format, layout);
  layer.mixerWrite = readFactors(file, 2 * kStreams, "mixer-write");
  const bool mixes = layout.mixes(block);
  if (!mixes && !layout.dense(block)) return layer;
  layer.ffnRead = readFactors(file, kStreams, "ffn-read");
  layer.ffnNorm = format.norm(file, hidden, "ffn-norm");
  layer.ffnWrite = readFactors(file, 2 * kStreams, "ffn-write");
  const uint32_t width = mixes ? layout.expertIntermediateSize : layout.intermediateSize;
  NemoChonkFfnWeights &ffn = layer.ffn.emplace();
  ffn.up = format.projection(file, width, hidden, "ffn-up");
  ffn.down = format.projection(file, hidden, width, "ffn-down");
  if (!mixes) return layer;
  NemoChonkMixtureWeights &mixture = layer.mixture.emplace();
  mixture.read = readFactors(file, kStreams, "mixture-read");
  mixture.norm = format.norm(file, hidden, "mixture-norm");
  mixture.latentDown = format.projection(file, latent, hidden, "latent-down");
  mixture.latentUp = format.projection(file, hidden, latent, "latent-up");
  mixture.latentDown.bf16Inputs = mixture.latentUp.bf16Inputs = true;
  mixture.routedNorm = format.norm(file, latent, "routed-norm");
  mixture.experts = readMoeBlock(file, layout, experts, layout.moeBlock(block));
  return layer;
}

void rotateExperts(metal::MetalBackend &backend, NemoChonkWeights &weights, const GgufRotation &rotation) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  std::map<uint32_t, metal::MetalBuffer> signs;
  for (const auto &[width, values] : rotation.signs) {
    metal::MetalBuffer buffer = backend.allocateBuffer(width, metal::BufferStorage::Shared, "gyro-rotation-signs");
    std::memcpy(buffer.contents(), values.data(), width);
    signs.emplace(width, std::move(buffer));
  }
  const auto signsOf = [&](uint32_t width) {
    const auto found = signs.find(width);
    if (found == signs.end()) throw WeightStoreError("the rotation has no signs of width " + std::to_string(width));
    return found->second;
  };
  const metal::MetalBuffer upSigns = signsOf(weights.layout.sizes.latentSize);
  const metal::MetalBuffer downSigns = signsOf(weights.layout.expertIntermediateSize);
  for (NemoChonkLayerWeights &layer : weights.layers) {
    if (!layer.mixture) continue;
    layer.mixture->experts.upRotationSigns = upSigns;
    layer.mixture->experts.downRotationSigns = downSigns;
  }
  weights.actualAllocatedBytes += metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

} // namespace

void requireQwenLayout(const NemoChonkLayout &layout) {
  if (!layout.sizes.valid()) throw WeightStoreError("NemoChonk layout is inconsistent");
}

NemoChonkWeights loadTargetWeights(metal::MetalBackend &backend, NemoChonkLayout layout, const QwenTargetFiles &files) {
  NemoChonkWeights weights = loadQwenTarget<NemoChonkWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &experts) {
        NemoChonkWeights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        for (uint32_t block = 0; block < layout.layers; ++block) {
          WeightFile file = loader.layer(block);
          result.layers.push_back(readLayer(file, format, layout, experts, block));
          result.files.push_back(file.finish());
        }
        readQwenTargetHead(result, layout, loader, format, [&](WeightFile &file) {
          result.headRead = readFactors(file, kStreams, "head-read");
        });
        return result;
      });
  if (const auto *gguf = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files))
    if (const std::optional<GgufRotation> &rotation = gguf->get().rotation()) rotateExperts(backend, weights, *rotation);
  return weights;
}

} // namespace splash::model
