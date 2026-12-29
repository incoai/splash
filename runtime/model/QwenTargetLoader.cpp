#include "model/QwenTargetLoader.hpp"
#include "Checked.hpp"

#include <utility>

namespace splash::model {

ops::Projection BlockTargetFormat::fused(WeightFile &file, uint32_t outputSize, uint32_t inputSize,
                                         std::initializer_list<FusedTensor> tensors) const {
  ops::BlockWeights weights;
  uint32_t offset = 0;
  for (const FusedTensor &tensor : tensors) {
    const uint32_t end = offset + tensor.columns;
    do {
      ops::QuantizedSegment s = readQuantizedSegment(file, tensor.label);
      s.columnOffset = offset;
      offset += s.outputSize;
      weights.segments.push_back(std::move(s));
    } while (offset < end);
  }
  return {outputSize, inputSize, std::move(weights)};
}

QwenAttentionWeights readQwenAttention(WeightFile &file, const BlockTargetFormat &format,
                                       const QwenTargetDimensions &target) {
  QwenAttentionWeights attention;
  const uint32_t queryColumns = target.attentionGatesAfterQueries ? 2 * target.attentionWidth : 0;
  attention.inputProjection = format.fused(file, target.packedFullWidth, target.hiddenSize,
                                           {{"attn-q", queryColumns}, "attn-k", "attn-v"});
  attention.queryNorm = format.norm(file, target.attentionHeadDimension, "query-norm");
  attention.keyNorm = format.norm(file, target.attentionHeadDimension, "key-norm");
  attention.outputProjection = format.projection(file, target.hiddenSize, target.attentionWidth, "attention-output");
  if (target.attentionSinks)
    attention.sinks = file.section(uint64_t{target.attentionQueryHeads} * kFloat32Bytes, "attention-sinks");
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

QwenDenseFfnWeights readDenseFfn(WeightFile &file, const BlockTargetFormat &format,
                                 const QwenTargetDimensions &target) {
  return {format.projection(file, target.intermediateSize, target.hiddenSize, "mlp-gate"),
          format.projection(file, target.intermediateSize, target.hiddenSize, "mlp-up"),
          format.projection(file, target.hiddenSize, target.intermediateSize, "mlp-down")};
}

MoeExperts openMoeExperts(metal::MetalBackend &backend, const QwenTargetFiles &files,
                          const QwenTargetDimensions &target) {
  return std::visit(
      [&](const auto &source) {
        const auto &loader = source.get();
        MoeExperts result;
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
  ffn.routerProjection = ops::Projection(ffn.router.outputSize, ffn.router.inputSize, ops::BlockWeights{{ffn.router}});
  if (!experts.store) {
    if (target.moeBlockShape().gated()) ffn.gate.routed = readQuantizedSegment(file, "experts-gate", target.experts);
    ffn.up.routed = readQuantizedSegment(file, "experts-up", target.experts);
    ffn.down.routed = readQuantizedSegment(file, "experts-down", target.experts);
    ffn.slotTable = experts.resident;
    ffn.slots = target.experts;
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
  if (target.sharedExpertGate) {
    ffn.sharedScalarGate = readQuantizedSegment(file, "shared-expert-scalar-gate");
    ffn.sharedScalarGateProjection = ops::Projection(ffn.sharedScalarGate.outputSize, ffn.sharedScalarGate.inputSize,
                                                     ops::BlockWeights{{ffn.sharedScalarGate}});
  }
  if (target.expertSelectionBias)
    ffn.selectionBias = file.section(
        checkedMultiply<WeightStoreError>(target.experts, kFloat32Bytes, "selection bias bytes"), "selection-bias");
  // Bound once the tensors that predict the block's routes are read.
  if (experts.store) experts.store->bind(block, ffn);
  if (target.sharedExpertSlices) {
    const bool trellis = ffn.gate.routed.isTrellis();
    if (trellis != ffn.gate.shared.isTrellis() || trellis != ffn.up.shared.isTrellis() ||
        trellis != ffn.down.shared.isTrellis())
      throw WeightStoreError("mixed trellis and GGUF shared experts");
    // The two halves of each oQh gate_up_proj share the same input signs.
    ffn.fusedTrellisGateUp = trellis;
    if (!trellis && target.sharedExpertSlices == 1) ffn.prepareSharedViews();
  }
  return ffn;
}

} // namespace splash::model
