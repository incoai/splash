#include "model/NemotronH.hpp"

#include "Checked.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SparseRowStore.hpp"

#include <string>
#include <utility>

namespace splash::model {
namespace {

constexpr uint64_t floatBytes(uint64_t count) noexcept { return count * kFloat32Bytes; }

NemotronHMoeWeights readMoe(WeightFile &file, const NemotronHLayout &layout, const BlockTargetFormat &format,
                            const MoeExperts &experts, uint32_t moeBlock) {
  NemotronHMoeWeights moe;
  moe.routed = readMoeBlock(file, layout, experts, moeBlock);
  moe.sharedUp = format.projection(file, layout.intermediateSize, layout.hiddenSize, "shared-up");
  moe.sharedDown = format.projection(file, layout.hiddenSize, layout.intermediateSize, "shared-down");
  return moe;
}

// The MTP head's two images (nemotron::mtpSections), after the layers'; its
// MoE block is block `moeBlock`, after theirs.
NemotronHMtpWeights readMtpHead(TargetImages &loader, const NemotronHLayout &layout, const BlockTargetFormat &format,
                                const MoeExperts &experts, uint32_t moeBlock, std::vector<WeightFileRecord> &files) {
  const uint32_t hidden = layout.hiddenSize;
  NemotronHMtpWeights head;
  {
    WeightFile file = loader.layer(layout.layers);
    head.attentionNorm = format.norm(file, hidden, "mtp-attention-norm");
    head.query = format.projection(file, layout.attentionWidth, hidden, "mtp-attn-q");
    head.keyValue = format.fused(file, layout.mtpKvWidth(), hidden, {"mtp-attn-k", "mtp-attn-v"});
    head.output = format.projection(file, hidden, layout.attentionWidth, "mtp-attn-output");
    head.fusion = format.projection(file, hidden, 2 * hidden, "mtp-fusion");
    head.embeddingNorm = format.norm(file, hidden, "mtp-embedding-norm");
    head.hiddenNorm = format.norm(file, hidden, "mtp-hidden-norm");
    file.finish();
    files.push_back(file.record());
  }
  WeightFile file = loader.layer(layout.layers + 1);
  head.moeNorm = format.norm(file, hidden, "mtp-moe-norm");
  head.moe = readMoe(file, layout, format, experts, moeBlock);
  head.finalNorm = format.norm(file, hidden, "mtp-final-norm");
  file.finish();
  files.push_back(file.record());
  return head;
}

NemotronHLayerWeights readLayer(WeightFile &file, const NemotronHLayout &layout, const BlockTargetFormat &format,
                                const MoeExperts &experts, uint32_t index, uint32_t &moeBlock) {
  const uint32_t hidden = layout.hiddenSize;
  NemotronHLayerWeights layer;
  layer.norm = format.norm(file, hidden, "layer-norm");
  switch (layout.layerKind(index)) {
  case NemotronHLayerKind::Mamba2: {
    const ops::Mamba2Shape shape = layout.mamba2Shape();
    NemotronHMamba2Weights m;
    m.inputProjection = format.projection(file, shape.packedWidth(), hidden, "ssm-in");
    m.mamba.convolution = file.section(floatBytes(uint64_t{shape.convolutionDimension()} * kGdnConvolutionTaps),
                                       "ssm-conv1d-weight");
    m.mamba.convolutionBias = file.section(floatBytes(shape.convolutionDimension()), "ssm-conv1d-bias");
    m.mamba.a = file.section(floatBytes(shape.heads), "ssm-a");
    m.mamba.dtBias = file.section(floatBytes(shape.heads), "ssm-dt-bias");
    m.mamba.d = file.section(floatBytes(shape.heads), "ssm-d");
    m.mamba.norm = file.section(floatBytes(shape.innerSize()), "ssm-norm");
    m.outputProjection = format.projection(file, hidden, shape.innerSize(), "ssm-out");
    layer.mixer = std::move(m);
    break;
  }
  case NemotronHLayerKind::Moe:
    layer.mixer = readMoe(file, layout, format, experts, moeBlock++);
    break;
  case NemotronHLayerKind::Attention: {
    QwenAttentionWeights attn;
    attn.inputProjection = format.fused(file, layout.packedFullWidth, hidden, {"attn-q", "attn-k", "attn-v"});
    attn.outputProjection = format.projection(file, hidden, layout.attentionWidth, "attn-output");
    layer.mixer = std::move(attn);
    break;
  }
  }
  return layer;
}

} // namespace

void requireNemotronHLayout(const NemotronHLayout &layout) {
  const ops::Mamba2Shape mamba = layout.mamba2Shape();
  const kv::Layout kv = layout.kvLayout();
  const GdnStateLayout state = layout.gdnStateLayout();
  const uint32_t mambaLayers = layout.gdnLayerCount();
  const uint32_t attnLayers = layout.attentionLayerCount();
  const uint32_t moeLayers = layout.moeLayerCount();
  if (!layout.layers || layout.layers != layout.layerPattern.size() || layout.layers > 64 ||
      mambaLayers + attnLayers + moeLayers != layout.layers || !mambaLayers || !attnLayers || !moeLayers ||
      mamba.compiledSuffix().empty() || layout.packedGdnWidth != mamba.packedWidth() ||
      layout.convolutionDimension != mamba.convolutionDimension() || !kv.valid() || !state.valid() ||
      state.cachedCodes || layout.attentionWidth != layout.attentionQueryHeads * layout.attentionHeadDimension ||
      layout.packedFullWidth !=
          layout.attentionWidth + 2 * layout.attentionKvHeads * layout.attentionHeadDimension ||
      layout.attentionGate || layout.attentionSinks || layout.rotaryPairs != 0 ||
      layout.ffnKind != QwenFfnKind::SparseMoe || !layout.moeBlockShape().valid() ||
      !layout.expertUngatedRelu2 || !layout.intermediateSize || layout.intermediateSize % 64 != 0 ||
      layout.mtpDepth > kMaximumMtpDepth)
    throw WeightStoreError("Nemotron-H layout is inconsistent");
}

NemotronHWeights loadNemotronHWeights(metal::MetalBackend &backend, NemotronHLayout layout,
                                      const QwenTargetFiles &files) {
  requireNemotronHLayout(layout);
  TargetImages &loader = std::visit([](const auto &source) -> TargetImages & { return source.get(); }, files);
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const MoeExperts experts = openMoeExperts(backend, files, layout);
  const BlockTargetFormat format{.rmsEpsilon = layout.rmsEpsilon};
  NemotronHWeights result;
  result.layout = layout;
  result.layers.reserve(layout.layers);
  uint32_t moeBlock = 0;
  for (uint32_t index = 0; index < layout.layers; ++index) {
    WeightFile file = loader.layer(index);
    result.layers.push_back(readLayer(file, layout, format, experts, index, moeBlock));
    file.finish();
    result.files.push_back(file.record());
  }
  if (layout.mtpDepth) result.mtp = readMtpHead(loader, layout, format, experts, moeBlock, result.files);
  {
    WeightFile file = loader.head();
    result.finalNorm = format.norm(file, layout.hiddenSize, "final-norm");
    result.logitsProjection = format.projection(file, layout.vocabularySize, layout.hiddenSize, "logits");
    result.logitsProjection.destination = ops::FloatOutput::Float32;
    file.finish();
    result.files.push_back(file.record());
  }
  {
    WeightFile file = loader.embedding();
    result.tokenEmbedding = format.embedding(file, layout.vocabularySize, layout.hiddenSize);
    file.finish();
    result.files.push_back(file.record());
  }
  result.experts = experts.store;
  result.manifestFingerprintSha256 = weightManifestFingerprint(result.files);
  result.actualAllocatedBytes = metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

SparseRowStoreOptions streamedTableRows(const NemotronHLayout &) { return {}; }

} // namespace splash::model
