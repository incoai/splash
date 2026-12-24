#include "model/Hy4.hpp"

#include "model/GgufTarget.hpp"
#include "model/Hy4Gguf.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/WeightSource.hpp"

#include <bit>
#include <cmath>

namespace splash::model {
namespace {

metal::MetalBuffer floats(WeightFile &file, uint64_t values, std::string_view label) {
  return file.section(values * kFloat32Bytes, label);
}

Hy4MixWeights readMix(WeightFile &file, const Hy4Layout &layout, uint32_t mixes, uint32_t scales) {
  return {floats(file, uint64_t{layout.hy4.hcStreams} * layout.hiddenSize * mixes, "hc-fn"),
          floats(file, scales, "hc-scale"), floats(file, mixes, "hc-base")};
}

Hy4LayerWeights readLayer(WeightFile &file, const Hy4Layout &layout, const MoeExperts *experts, uint32_t index) {
  const BlockTargetFormat format{.rmsEpsilon = layout.rmsEpsilon};
  const Hy4Dimensions &d = layout.hy4;
  const uint32_t hidden = layout.hiddenSize, streams = d.hcStreams, heads = d.attentionHeads[index];
  const uint32_t headOutput = heads * d.valueHeadDimension;
  Hy4LayerWeights layer;
  const bool mtp = index == layout.layers;
  if (experts && (d.engramLayers >> index & 1)) {
    const uint32_t gathered = d.engramColumns() * d.engramHeadDimension;
    layer.engram = Hy4EngramWeights{
        format.projection(file, (streams + 1) * hidden, gathered, "engram-kv"),
        floats(file, (streams + 1) * hidden, "engram-kv-bias"),
        floats(file, streams * hidden, "engram-gate"),
        floats(file, gathered, "engram-lookup-norm"),
        floats(file, hidden, "engram-pre-gamma"),
        floats(file, streams * hidden, "engram-hc-scale"),
    };
  }
  if (!mtp) layer.attentionMix = readMix(file, layout, 2 * streams, 2);
  layer.attentionNorm = format.norm(file, hidden, "attention-norm");
  layer.queryA = format.projection(file, d.queryRank, hidden, "query-a");
  layer.queryNorm = format.norm(file, d.queryRank, "query-norm");
  layer.queryB = format.projection(file, heads * d.qkHeadDimension, d.queryRank, "query-b");
  layer.kvA = format.projection(file, layout.attentionHeadDimension, hidden, "kv-a");
  layer.kvNorm = format.norm(file, d.kvRank, "kv-norm");
  layer.keyB = readFloatSegment(file, "key-b");
  layer.valueB = readFloatSegment(file, "value-b");
  layer.attentionGate = format.projection(file, headOutput, hidden, "attention-gate");
  layer.attentionOutput = format.projection(file, hidden, headOutput, "attention-output");
  layer.attentionSinks = floats(file, heads, "attention-sinks");
  layer.postAttentionNorm = format.norm(file, hidden, "post-attention-norm");
  if (experts && (mtp || (d.indexerLayers >> index & 1))) {
    layer.indexer = Hy4IndexerWeights{
        readFloatSegment(file, "indexer-query"),
        readFloatSegment(file, "indexer-key"),
        format.norm(file, d.indexerHeadDimension, "indexer-key-norm"),
        readFloatSegment(file, "indexer-head-weights"),
        readFloatSegment(file, "indexer-compressor-value"),
        readFloatSegment(file, "indexer-compressor-gate"),
        floats(file, d.indexerPool * d.indexerHeadDimension, "indexer-compressor-ape"),
        format.norm(file, d.indexerHeadDimension, "indexer-compressor-norm"),
    };
  }
  if (!experts && layout.isMoeLayer(index)) return layer;
  if (!mtp) layer.ffnMix = readMix(file, layout, 2 * streams, 2);
  layer.ffnNorm = format.norm(file, hidden, "ffn-norm");
  if (layout.isMoeLayer(index)) {
    layer.ffn = Hy4MoeWeights{
        format.projection(file, d.expertLatentSize, hidden, "ffn-routed-down"),
        format.projection(file, hidden, d.expertLatentSize, "ffn-routed-up"),
        readMoeBlock(file, layout, *experts, mtp ? 0 : layout.moeBlock(index)),
        {format.projection(file, layout.expertIntermediateSize, hidden, "ffn-shared-gate"),
         format.projection(file, layout.expertIntermediateSize, hidden, "ffn-shared-up"),
         format.projection(file, hidden, layout.expertIntermediateSize, "ffn-shared-down")},
    };
  } else {
    layer.ffn = Hy4DenseWeights{
        format.projection(file, layout.intermediateSize, hidden, "ffn-gate"),
        format.projection(file, layout.intermediateSize, hidden, "ffn-up"),
        format.projection(file, hidden, layout.intermediateSize, "ffn-down"),
    };
  }
  layer.postFfnNorm = format.norm(file, hidden, "post-ffn-norm");
  return layer;
}

Hy4Weights loadHy4LayersAndHead(Hy4Layout layout, GgufTargetLoader &loader, const MoeExperts *experts) {
  const BlockTargetFormat format{.rmsEpsilon = layout.rmsEpsilon};
  Hy4Weights result;
  result.layout = layout;
  result.layers.reserve(layout.layers);
  for (uint32_t index = 0; index < layout.layers; ++index) {
    WeightFile file = loader.layer(index);
    result.layers.push_back(readLayer(file, layout, experts, index));
    file.finish();
    result.files.push_back(file.record());
  }
  {
    WeightFile file = loader.head();
    result.headMix = readMix(file, layout, layout.hy4.hcStreams, 1);
    result.finalNorm = format.norm(file, layout.hiddenSize, "final-norm");
    result.logitsProjection = format.projection(file, layout.vocabularySize, layout.hiddenSize, "logits");
    result.logitsProjection.destination = ops::FloatOutput::Float32;
    file.finish();
    result.files.push_back(file.record());
  }
  return result;
}

} // namespace

void requireHy4Layout(const Hy4Layout &layout) {
  const auto fail = [] { throw WeightStoreError("Hy4-flash layout is inconsistent"); };
  const Hy4Dimensions &d = layout.hy4;
  if (!layout.layers || layout.layers >= d.attentionHeads.size()) fail();
  const uint64_t trunk = (uint64_t{1} << layout.layers) - 1;
  if (!d.present() || layout.gdnLayerCount() || layout.attentionKvHeads != 1 ||
      layout.attentionHeadDimension != d.kvRank + 2 * layout.rotaryPairs ||
      d.qkHeadDimension <= 2 * layout.rotaryPairs || !d.valueHeadDimension ||
      layout.attentionWidth != layout.attentionQueryHeads * d.valueHeadDimension ||
      !layout.leadingDenseLayers || layout.leadingDenseLayers >= layout.layers ||
      layout.ffnKind != QwenFfnKind::SparseMoe || layout.moeRouter != ops::MoeRouter::SigmoidNormalized ||
      !layout.expertSelectionBias || !(layout.expertRoutedScale > 0.0F) ||
      !d.expertLatentSize || !layout.expertIntermediateSize || !layout.expertsPerToken ||
      layout.expertsPerToken > layout.experts || layout.sharedExpertSlices != 1 || layout.sharedExpertGate ||
      !d.engramLayers || d.engramLayers & ~trunk || !d.engramHeads || d.engramNgram < 2 ||
      !d.engramHeadDimension || !layout.slidingLayers || !d.indexerLayers ||
      (layout.slidingLayers & d.indexerLayers) || (layout.slidingLayers | d.indexerLayers) != trunk ||
      !layout.kvLayout().valid())
    fail();
  uint32_t maximum = 0;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    if (!d.attentionHeads[layer]) fail();
    maximum = std::max(maximum, d.attentionHeads[layer]);
  }
  if (maximum != layout.attentionQueryHeads) fail();
}

uint32_t hy4MtpHeads(const GgufFile &file, const QwenTargetDimensions &layout) {
  const std::string prefix = file.metadata().architecture() + ".attention.";
  const auto heads = file.numericArray(prefix + "head_count");
  const auto windows = file.numericArray(prefix + "sliding_window_pattern");
  const uint32_t layer = layout.layers;
  if (!layout.hy4.nextnLayers || layer >= layout.hy4.attentionHeads.size() ||
      !heads || !windows || heads->size() <= layer || windows->size() <= layer || (*windows)[layer] != 0)
    throw GgufError("Hy4 MTP requires a non-windowed nextn block");
  const double count = (*heads)[layer];
  if (!(count > 0 && count <= layout.attentionQueryHeads) || count != std::floor(count))
    throw GgufError("invalid Hy4 MTP head count");
  return static_cast<uint32_t>(count);
}

Hy4EngramTable hy4EngramTable(const GgufFile &target, const Hy4Dimensions &d) {
  const GgufTensor &tensor = target.require("per_layer_token_embd.weight");
  const uint32_t format = gguf_stored_format_of(tensor.type);
  const uint64_t rowBytes = gguf_stored_row_bytes(format, d.engramHeadDimension);
  if (!rowBytes || rowBytes > UINT32_MAX || tensor.dims.size() != 2 || tensor.columns() != d.engramHeadDimension)
    throw GgufError("Hy4-flash Engram table format " + ggmlTypeName(tensor.type) + " cannot stream at its head width");
  const std::string prefix = target.metadata().architecture() + ".ple.";
  const auto offsets = target.numericArray(prefix + "head_offsets");
  const auto sizes = target.numericArray(prefix + "head_vocab_sizes");
  const uint32_t heads = std::popcount(d.engramLayers) * d.engramColumns();
  if (!offsets || !sizes || offsets->size() != heads || sizes->size() != heads)
    throw GgufError("Hy4-flash Engram head offsets or sizes are missing or invalid");
  uint64_t rows = 0;
  for (uint32_t head = 0; head < heads; ++head) {
    const double size = (*sizes)[head];
    if ((*offsets)[head] != rows || !(size > 0 && size <= UINT32_MAX) || size != std::floor(size))
      throw GgufError("Hy4-flash Engram heads must be contiguous and have positive row counts");
    rows += static_cast<uint64_t>(size);
  }
  if (tensor.rows() != rows || tensor.bytes != rows * rowBytes)
    throw GgufError("Hy4-flash Engram row count does not match its head sizes");
  SparseRowTable table{.name = "engram",
                       .rows = rows,
                       .rowBytes = static_cast<uint32_t>(rowBytes),
                       .offset = target.source(tensor.file).dataOffset() + tensor.offset};
  table.validate();
  return {.table = std::move(table), .format = format};
}

uint64_t hy4EngramHashBytes(const Hy4Layout &layout) {
  const auto &d = layout.hy4;
  return uint64_t{layout.vocabularySize} * sizeof(int32_t) +
         std::popcount(d.engramLayers) * (d.engramNgram + 2 * d.engramColumns()) * sizeof(int64_t);
}

EngramHashTables Hy4Weights::engramHash() const noexcept {
  const auto &d = layout.hy4;
  const uint32_t layers = std::popcount(d.engramLayers);
  const uint32_t hashes = layers * d.engramColumns();
  const auto span = []<class T>(const metal::MetalBuffer &buffer, size_t count) {
    return std::span<const T>(static_cast<const T *>(buffer.contents()), buffer ? count : 0);
  };
  return {span.operator()<int32_t>(engramTokenMap, layout.vocabularySize),
          span.operator()<int64_t>(engramMultipliers, layers * d.engramNgram),
          span.operator()<int64_t>(engramPrimes, hashes), span.operator()<int64_t>(engramOffsets, hashes),
          layers, d.engramNgram, d.engramHeads, d.engramPadToken, true};
}

namespace {

void loadEngramHash(metal::MetalBackend &backend, const GgufFile &file, Hy4Weights &weights) {
  const auto &d = weights.layout.hy4;
  const std::string prefix = file.metadata().architecture() + ".";
  const uint32_t layers = std::popcount(d.engramLayers), hashes = layers * d.engramColumns();
  const auto load = [&]<class T>(const char *name, uint32_t count, double limit) {
    const auto values = file.numericArray(prefix + name);
    if (!values || values->size() != count) throw GgufError(std::string("Hy4 Engram metadata is missing: ") + name);
    const auto buffer = backend.allocateBuffer(uint64_t{count} * sizeof(T), metal::BufferStorage::Shared, name);
    auto *dst = static_cast<T *>(buffer.contents());
    for (uint32_t i = 0; i < count; ++i) {
      const double value = (*values)[i];
      if (!(value >= 0 && value < limit) || value != std::floor(value))
        throw GgufError(std::string("invalid Hy4 Engram metadata: ") + name);
      dst[i] = static_cast<T>(value);
    }
    return buffer;
  };
  weights.engramTokenMap = load.operator()<int32_t>("engram.token_map", weights.layout.vocabularySize, INT32_MAX);
  weights.engramMultipliers = load.operator()<int64_t>("ple.layer_multipliers", layers * d.engramNgram, 0x1p53);
  weights.engramPrimes = load.operator()<int64_t>("ple.head_vocab_sizes", hashes, 0x1p32);
  weights.engramOffsets = load.operator()<int64_t>("ple.head_offsets", hashes, 0x1p32);
}

} // namespace

SparseRowStoreOptions streamedTableRows(const Hy4Layout &layout) {
  const Hy4Dimensions &d = layout.hy4;
  const uint32_t stageRows = ExecutionLimits::prefillTokenBudget * std::popcount(d.engramLayers) * d.engramColumns();
  return {.prefetchRows = (kPrefillGroupChunks + 1) * stageRows, .stageRows = stageRows};
}

Hy4Weights loadHy4Weights(metal::MetalBackend &backend, Hy4Layout layout, const QwenTargetFiles &files) {
  requireHy4Layout(layout);
  const auto *gguf = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files);
  if (!gguf) throw WeightStoreError("Hy4-flash loads from a GGUF only");

  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const MoeExperts experts = openMoeExperts(backend, files, layout);
  GgufTargetLoader &loader = gguf->get();
  Hy4Weights result = loadHy4LayersAndHead(layout, loader, &experts);
  const BlockTargetFormat format{.rmsEpsilon = layout.rmsEpsilon};
  {
    WeightFile file = loader.embedding();
    result.tokenEmbedding = format.embedding(file, layout.vocabularySize, layout.hiddenSize);
    file.finish();
    result.files.push_back(file.record());
  }
  result.experts = experts.store;
  if (const SparseRowStoreOptions &rows = loader.tableOptions(); rows.cacheBytes) {
    const GgufFile &target = loader.file();
    const GgufTensor &tensor = target.require("per_layer_token_embd.weight");
    auto source = std::make_shared<WeightSource>(target.source(tensor.file).path());
    auto table = hy4EngramTable(target, layout.hy4);
    result.engramFormat = table.format;
    result.streamedTable = std::make_shared<SparseRowStore>(
        std::move(table.table), openRowReader(std::move(source)), rows);
    loadEngramHash(backend, target, result);
  }
  result.manifestFingerprintSha256 = weightManifestFingerprint(result.files);
  result.actualAllocatedBytes = metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

namespace {

// The MTP block from the images of planHy4MtpImages.
void loadHy4MtpWeights(metal::MetalBackend &backend, Hy4Weights &result, GgufTargetLoader &loader) {
  Hy4Layout layout = Hy4MtpSource::layout(result.layout);
  requireHy4Layout(layout);
  layout.hy4.attentionHeads[layout.layers] = hy4MtpHeads(loader.file(), layout);
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const MoeExperts experts = openMoeExperts(backend, std::ref(loader), layout);
  const BlockTargetFormat format{.rmsEpsilon = layout.rmsEpsilon};
  {
    WeightFile file = loader.layer(0);
    const uint32_t hidden = layout.hiddenSize;
    auto &mtp = result.mtp.emplace();
    mtp.heads = layout.hy4.attentionHeads[layout.layers];
    mtp.embeddingNorm = format.norm(file, hidden, "mtp-enorm");
    mtp.hiddenNorm = format.norm(file, hidden, "mtp-hnorm");
    mtp.inputProjection = format.projection(file, hidden, 2 * hidden, "mtp-eh-proj");
    mtp.headNorm = format.norm(file, hidden, "mtp-head-norm");
    mtp.layer = readLayer(file, layout, &experts, layout.layers);
    file.finish();
    result.files.push_back(file.record());
  }
  if (result.layers.empty()) {
    WeightFile file = loader.head();
    result.logitsProjection = format.projection(file, layout.vocabularySize, layout.hiddenSize, "logits");
    result.logitsProjection.destination = ops::FloatOutput::Float32;
    file.finish();
    result.files.push_back(file.record());
  }
  if (result.layers.empty()) {
    WeightFile file = loader.embedding();
    result.tokenEmbedding = format.embedding(file, layout.vocabularySize, layout.hiddenSize);
    file.finish();
    result.files.push_back(file.record());
  }
  result.manifestFingerprintSha256 = weightManifestFingerprint(result.files);
  result.mtp->actualAllocatedBytes = metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  result.actualAllocatedBytes += result.mtp->actualAllocatedBytes;
}

// The DFly2 drafter from the images of planHy4DflyImages.
void loadHy4DflyWeights(metal::MetalBackend &backend, Hy4Weights &result, GgufTargetLoader &loader) {
  const Hy4Layout &layout = result.layout;
  const Hy4Dimensions &d = layout.hy4;
  const BlockTargetFormat format{.rmsEpsilon = layout.rmsEpsilon};
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const uint32_t hidden = layout.hiddenSize, heads = Hy4DflyLayout::heads;
  const uint32_t headOutput = heads * d.valueHeadDimension;
  auto &dfly = result.dfly.emplace();
  uint32_t correctionWidth = hidden;
  {
    const GgufTensor *gate = loader.file().find("blk.0.ffn_gate.weight");
    if (!gate) throw WeightStoreError("the Hy4 DFly GGUF has no blk.0.ffn_gate");
    dfly.intermediateSize = static_cast<uint32_t>(gate->rows());
    if (const GgufTensor *correction = loader.file().find("dfly.correction_gate.weight"))
      correctionWidth = static_cast<uint32_t>(correction->rows());
    const Hy4DflyVariant variant = hy4DflyVariant(loader.file());
    dfly.blockSlots = variant.blockSlots;
    dfly.fusionSlots = variant.fusionSlots;
    dfly.sampleFromAnchor = variant.sampleFromAnchor;
    dfly.correctionRank = variant.correctionRank;
    dfly.confidenceWithCorrection = variant.confidenceWithCorrection;
  }
  const uint32_t rank = dfly.correctionRank;
  for (uint32_t index = 0; index < Hy4DflyLayout::layers; ++index) {
    WeightFile file = loader.layer(index);
    Hy4LayerWeights &layer = dfly.layers.emplace_back();
    layer.attentionNorm = format.norm(file, hidden, "dfly-attention-norm");
    layer.queryA = format.projection(file, d.queryRank, hidden, "dfly-query-a");
    layer.queryNorm = format.norm(file, d.queryRank, "dfly-query-norm");
    layer.queryB = format.projection(file, heads * d.qkHeadDimension, d.queryRank, "dfly-query-b");
    layer.kvA = format.projection(file, layout.attentionHeadDimension, hidden, "dfly-kv-a");
    layer.kvNorm = format.norm(file, d.kvRank, "dfly-kv-norm");
    layer.keyB = readFloatSegment(file, "dfly-key-b");
    layer.valueB = readFloatSegment(file, "dfly-value-b");
    layer.attentionGate = format.projection(file, headOutput, hidden, "dfly-attention-gate");
    layer.attentionOutput = format.projection(file, hidden, headOutput, "dfly-attention-output");
    layer.attentionSinks = floats(file, heads, "dfly-attention-sinks");
    layer.postAttentionNorm = format.norm(file, hidden, "dfly-post-attention-norm");
    layer.ffnNorm = format.norm(file, hidden, "dfly-ffn-norm");
    layer.ffn = Hy4DenseWeights{
        format.projection(file, dfly.intermediateSize, hidden, "dfly-ffn-gate"),
        format.projection(file, dfly.intermediateSize, hidden, "dfly-ffn-up"),
        format.projection(file, hidden, dfly.intermediateSize, "dfly-ffn-down"),
    };
    file.finish();
    dfly.files.push_back(file.record());
  }
  {
    WeightFile file = loader.head();
    dfly.fusionEmbeddingNorm = format.norm(file, hidden, "dfly-fusion-enorm");
    dfly.fusionHiddenNorm = format.norm(file, hidden, "dfly-fusion-hnorm");
    dfly.fusionProjection = format.projection(file, hidden, 2 * hidden, "dfly-fusion-eh-proj");
    dfly.fusionGate = floats(file, uint64_t{dfly.fusionSlots} * hidden, "dfly-fusion-gate");
    dfly.correctionHiddenNorm = format.norm(file, hidden, "dfly-correction-hidden-norm");
    dfly.correctionEmbeddingNorm = format.norm(file, hidden, "dfly-correction-embed-norm");
    dfly.correctionGate = format.projection(file, correctionWidth, 2 * hidden, "dfly-correction-gate");
    dfly.correctionUp = format.projection(file, correctionWidth, 2 * hidden, "dfly-correction-up");
    dfly.correctionDown = format.projection(file, rank ? rank : hidden, correctionWidth, "dfly-correction-down");
    if (rank) {
      dfly.correctionOut = readFloatSegment(file, "dfly-correction-out");
      dfly.correctionScale = floats(file, HY4_DFLY_BLOCK - 1, "dfly-correction-scale");
    }
    dfly.finalNorm = format.norm(file, hidden, "dfly-final-norm");
    file.finish();
    dfly.files.push_back(file.record());
  }
  {
    WeightFile file = loader.embedding();
    dfly.confidence =
        floats(file, hidden + (dfly.confidenceWithCorrection ? rank : 0), "dfly-confidence");
    dfly.confidenceBias = floats(file, 1, "dfly-confidence-bias");
    file.finish();
    dfly.files.push_back(file.record());
  }
  dfly.actualAllocatedBytes = metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

} // namespace

void loadHy4Drafts(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &root,
                   const Hy4Layout &layout, bool expertsStream, gguf::Float16Weights weights, Hy4Weights &target) {
  if (Hy4MtpSource::loads(layout, expertsStream)) {
    GgufTargetLoader mtp(
        backend, images, findTargetGgufs(root / (layout.hy4.mtpExternal ? Hy4MtpSource::directory : "target")),
        [&](const GgufFile &file, gguf::PlanOptions plan) {
          return planHy4MtpImages(file, Hy4MtpSource::layout(layout), plan);
        },
        1, weights, "mtp");
    loadHy4MtpWeights(backend, target, mtp);
  }
  if (layout.hy4.dflyEnabled) {
    GgufTargetLoader dfly(
        backend, images, {root / Hy4DflyLayout::directory / Hy4DflyLayout::fileName},
        [&](const GgufFile &file, gguf::PlanOptions plan) { return planHy4DflyImages(file, layout, plan); },
        Hy4DflyLayout::layers, weights, "dfly");
    loadHy4DflyWeights(backend, target, dfly);
  }
}

DFlashDraftWeights takeHy4Drafts(Hy4Weights &target, DFlashDraftLayout &layout) {
  DFlashDraftWeights draft;
  draft.layout = layout;
  // The MTP block's weights, where the GGUF holds one (DFly2 drafts alone
  // on one without).
  draft.actualAllocatedBytes = target.mtp ? target.mtp->actualAllocatedBytes : 0;
  target.actualAllocatedBytes -= draft.actualAllocatedBytes;
  if (target.dfly) {
    draft.actualAllocatedBytes += target.dfly->actualAllocatedBytes;
    draft.files = target.dfly->files;
  }
  if (!target.mtp && !target.dfly) layout = draft.layout = {};
  return draft;
}

} // namespace splash::model
