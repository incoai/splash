#include "model/QwenTargetLoader.hpp"
#include "Checked.hpp"

#include <utility>
#include <vector>

namespace splash::model {
namespace {

// A projection of `segments` in output column order.
ops::Projection tiled(uint32_t outputSize, uint32_t inputSize, std::vector<ops::QuantizedSegment> segments) {
  ops::BlockWeights weights;
  uint32_t offset = 0;
  for (ops::QuantizedSegment &s : segments) {
    s.columnOffset = offset;
    offset += s.outputSize;
    weights.segments.push_back(std::move(s));
  }
  return {outputSize, inputSize, std::move(weights)};
}

} // namespace

ops::Projection BlockTargetFormat::fused(WeightFile &file, uint32_t outputSize, uint32_t inputSize,
                                         std::initializer_list<std::string_view> tensors) const {
  std::vector<ops::QuantizedSegment> segments;
  for (std::string_view tensor : tensors) segments.push_back(readQuantizedSegment(file, tensor));
  return tiled(outputSize, inputSize, std::move(segments));
}

QwenAttentionWeights readQwenAttention(WeightFile &file, const BlockTargetFormat &format,
                                       const QwenTargetDimensions &target) {
  QwenAttentionWeights attention;
  // Gates after every head's queries (gatesAfterQueries) are rows of the
  // queries' segment where both are of one format, else a segment of their
  // own after the queries' attentionWidth rows (GgufImage.cpp
  // Builder::rotaryHeads).
  std::vector<ops::QuantizedSegment> segments;
  segments.push_back(readQuantizedSegment(file, "attn-q"));
  if (target.gatesAfterQueries && segments.front().outputSize == target.attentionWidth)
    segments.push_back(readQuantizedSegment(file, "attn-gate"));
  for (std::string_view tensor : {"attn-k", "attn-v"}) segments.push_back(readQuantizedSegment(file, tensor));
  attention.inputProjection = tiled(target.packedFullWidth, target.hiddenSize, std::move(segments));
  attention.queryNorm = format.norm(file, target.attentionHeadDimension, "query-norm");
  attention.keyNorm = format.norm(file, target.attentionHeadDimension, "key-norm");
  attention.outputProjection = format.projection(file, target.hiddenSize, target.attentionWidth, "attention-output");
  return attention;
}

QwenMixerWeights readQwenMixer(WeightFile &file, const BlockTargetFormat &format,
                               const QwenTargetDimensions &target, bool fullAttention) {
  if (fullAttention) return readQwenAttention(file, format, target);
  QwenGdnWeights gdn;
  gdn.inputProjection = format.fused(file, target.packedGdnWidth, target.hiddenSize, {"gdn-qkv", "gdn-z", "gdn-ab"});
  gdn.convolutionWeights = file.section(
      checkedMultiply<WeightStoreError>(
          checkedMultiply<WeightStoreError>(target.convolutionDimension,
                                            kGdnConvolutionTaps,
                                            "convolution elements"),
          kBFloat16Bytes, "convolution bytes"),
      "gdn-convolution");
  gdn.decay = file.section(
      checkedMultiply<WeightStoreError>(target.gdnValueHeads, kFloat32Bytes,
                                        "GDN decay bytes"),
      "gdn-decay");
  gdn.timeBias = file.section(
      checkedMultiply<WeightStoreError>(target.gdnValueHeads, kBFloat16Bytes,
                                        "GDN time bias bytes"),
      "gdn-time-bias");
  gdn.mixerNorm = format.norm(file, target.gdnHeadDimension, "gdn-norm");
  gdn.outputProjection =
      format.projection(file, target.hiddenSize, target.attentionWidth, "gdn-output");
  gdn.outputHeadOrder = format.gdnOutputOrder;
  return gdn;
}

MoeExperts openMoeExperts(metal::MetalBackend &backend, const QwenTargetFiles &files,
                          const QwenTargetDimensions &target) {
  return std::visit(
      [&](const auto &source) {
        const auto &loader = source.get();
        MoeExperts result{.experts = target.experts};
        if (!loader.streamsExperts()) {
          result.resident = residentExpertSlots(backend, target.experts);
          return result;
        }
        result.store = std::make_shared<ExpertStore>(backend, loader.streamedExperts(), target.moeBlockShape(),
                                                     loader.expertStoreOptions());
        return result;
      },
      files);
}

ops::BlockMoeWeights readMoeBlock(WeightFile &file, const QwenTargetDimensions &target, const MoeExperts &experts,
                                  uint32_t block) {
  ops::BlockMoeWeights ffn;
  ffn.router = readFloatSegment(file, "router");
  if (!experts.store) {
    ffn.gate.routed = readQuantizedSegment(file, "experts-gate", experts.experts);
    ffn.up.routed = readQuantizedSegment(file, "experts-up", experts.experts);
    ffn.down.routed = readQuantizedSegment(file, "experts-down", experts.experts);
    ffn.slotTable = experts.resident;
    ffn.slots = experts.experts;
    const bool trellis = ffn.gate.routed.isTrellis();
    if (trellis != ffn.up.routed.isTrellis() || trellis != ffn.down.routed.isTrellis())
      throw WeightStoreError("mixed trellis and GGUF routed experts");
    ffn.chunks = ops::residentExpertChunks(ffn);
  }
  ffn.expertScales = file.section(
      checkedMultiply<WeightStoreError>(3 * target.experts, kFloat32Bytes, "expert scale bytes"), "expert-scales");
  if (target.sharedExpertSlices) {
    ffn.gate.shared = readQuantizedSegment(file, "shared-expert-gate");
    ffn.up.shared = readQuantizedSegment(file, "shared-expert-up");
    ffn.down.shared = readQuantizedSegment(file, "shared-expert-down");
  }
  if (target.sharedExpertGate) ffn.sharedScalarGate = readQuantizedSegment(file, "shared-expert-scalar-gate");
  if (target.expertSelectionBias)
    ffn.selectionBias = file.section(
        checkedMultiply<WeightStoreError>(target.experts, kFloat32Bytes, "selection bias bytes"), "selection-bias");
  // The store keeps the block's router, scalar gate and selection bias, which
  // predict its routes: it binds once they are read.
  if (experts.store) experts.store->bind(block, ffn);
  if (target.sharedExpertSlices) {
    const bool trellis = ffn.gate.routed.isTrellis();
    if (trellis != ffn.gate.shared.isTrellis() || trellis != ffn.up.shared.isTrellis() ||
        trellis != ffn.down.shared.isTrellis())
      throw WeightStoreError("mixed trellis and GGUF shared experts");
    // The two halves of each oQh gate_up_proj share the same input signs.
    ffn.fusedTrellisGateUp = trellis;
  }
  return ffn;
}

} // namespace splash::model
