#include "model/DSpark.hpp"

#include "model/GgufImage.hpp"
#include "model/GgufTarget.hpp"
#include "model/QwenTargetLoader.hpp"

#include <algorithm>
#include <functional>
#include <string>

namespace splash::model {

// 功能：从草稿 GGUF 文件读取 DSpark 布局（兼容 llama.cpp 的 dflash 与 ds4 的 deepseek41-dspark 架构）。
// 参数：file 草稿 GGUF 文件；target 对应的 DeepSeek-V4.1 目标模型布局。
// 返回值：完整校验后的 DSparkLayout 配置。
DSparkLayout readDSparkLayout(const GgufFile &file, const DeepSeek41Layout &target) {
  const GgufMetadata &metadata = file.metadata();
  const std::string arch = metadata.architecture();
  const bool ds4 = arch == "deepseek41-dspark";
  if (!ds4 && arch != "dflash")
    throw GgufError("GGUF architecture is " + arch + ", but a DSpark draft's is dflash or deepseek41-dspark");
  const auto value = [&](const std::string &key) {
    const std::optional<uint64_t> found = metadata.unsignedValue(key);
    if (!found) throw GgufError("a DSpark GGUF states no " + key);
    return *found;
  };
  DSparkLayout layout;
  DeepSeek41Layout &layers = layout.layers;
  layers = target;
  if (ds4) {
    if (metadata.stringValue("dspark.target_architecture") != "deepseek41")
      throw GgufError("a ds4 DSpark GGUF's target_architecture is not deepseek41");
    uint32_t blockCount = 0;
    while (file.find("mtp." + std::to_string(blockCount) + ".attn_norm.weight")) ++blockCount;
    layers.layers = blockCount;
    layers.experts = static_cast<uint32_t>(value("dspark.n_routed_experts"));
    layers.expertsPerToken = static_cast<uint32_t>(value("dspark.num_experts_per_tok"));
  } else {
    layers.layers = static_cast<uint32_t>(value("dflash.block_count"));
    layers.experts = static_cast<uint32_t>(value("dflash.expert_count"));
    layers.expertsPerToken = static_cast<uint32_t>(value("dflash.expert_used_count"));
    layers.expertIntermediateSize = static_cast<uint32_t>(value("dflash.expert_feed_forward_length"));
    if (const std::optional<double> base = metadata.floatValue("dflash.rope.freq_base"))
      layers.rotaryTheta = static_cast<float>(*base);
  }
  if (!layers.layers || layers.layers >= 64) throw GgufError("a DSpark GGUF's block_count is out of range");
  const uint64_t every = (uint64_t{1} << layers.layers) - 1;
  layers.slidingLayers = every;
  DeepSeek41Dimensions &d = layers.deepseek;
  d.compressedLayers = d.pairedLayers = d.compressorLayers = d.indexerLayers = d.engramLayers = 0;
  requireDeepSeek41Layout(layers);

  layout.blockSize = static_cast<uint32_t>(value(ds4 ? "dspark.block_size" : "dflash.block_size"));
  layout.noiseToken = static_cast<uint32_t>(value(ds4 ? "dspark.noise_token_id" : "tokenizer.ggml.mask_token_id"));
  const std::string markovName =
      ds4 ? "mtp." + std::to_string(layers.layers - 1) + ".markov_head.markov_w1.weight" : "markov_w1.weight";
  const GgufTensor *markov = file.find(markovName);
  if (!markov) throw GgufError("a DSpark GGUF holds no " + markovName);
  layout.markovRank = static_cast<uint32_t>(markov->columns());
  if (ds4 && value("dspark.markov_rank") != layout.markovRank)
    throw GgufError("a ds4 DSpark GGUF's markov_rank does not match " + markovName);
  const auto targets = file.numericArray(ds4 ? "dspark.target_layer_ids" : "dflash.target_layers");
  if (!targets || targets->empty() || targets->size() > layout.targetLayerValues.size())
    throw GgufError("a DSpark GGUF's target_layers are out of range");
  for (const double layer : *targets) {
    if (layer < 0 || layer >= target.layers || layer != static_cast<uint32_t>(layer) ||
        (layout.targetLayerCount && layer <= layout.targetLayerValues[layout.targetLayerCount - 1]))
      throw GgufError("a DSpark GGUF's target_layers are not ascending layers of its target");
    layout.targetLayerValues[layout.targetLayerCount++] = static_cast<uint32_t>(layer);
  }
  if (!layout.blockSize || layout.blockSize > ExecutionLimits::draftProposalTokens ||
      layout.noiseToken >= target.vocabularySize || !layout.markovRank)
    throw GgufError("a DSpark GGUF's block size, noise token or Markov rank is out of range");
  return layout;
}

DFlashDraftLayout dsparkDraftLayout(const DSparkLayout &layout) {
  const DeepSeek41Layout &layers = layout.layers;
  DFlashDraftLayout result{.kind = DraftKind::DSpark,
                           .layers = layers.layers,
                           .hiddenSize = layers.hiddenSize,
                           .vocabularySize = layers.vocabularySize,
                           .attentionHeadDimension = layers.attentionHeadDimension,
                           .rotaryTheta = layers.rotaryTheta,
                           .kvHeads = layers.attentionKvHeads,
                           .targetLayerCount = layout.targetLayerCount,
                           .blockSize = layout.blockSize};
  std::ranges::copy(layout.targetLayers(), result.targetLayers.begin());
  return result;
}

std::optional<std::filesystem::path> findDSparkGguf(const std::filesystem::path &directory) {
  std::optional<std::filesystem::path> found;
  if (!std::filesystem::is_directory(directory)) return found;
  for (const std::filesystem::directory_entry &entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".gguf") continue;
    if (found) throw GgufError("a draft directory holds more than one GGUF: " + directory.string());
    found = entry.path();
  }
  return found;
}

DSparkWeights loadDSparkWeights(metal::MetalBackend &backend, WeightImages &images,
                                const std::filesystem::path &path, const DSparkLayout &layout) {
  const DeepSeek41Layout &layers = layout.layers;
  GgufTargetLoader loader(
      backend, images, {path},
      [&](const GgufFile &file) {
        return gguf::planDSparkImages(file, layers, layout.targetLayerCount, layout.markovRank);
      },
      layers.layers, "draft/");
  const MoeExperts experts = openMoeExperts(backend, QwenTargetFiles{std::ref(loader)}, layers);
  const BlockTargetFormat format;
  DSparkWeights result;
  result.layout = layout;
  result.expertSlots = experts.resident;
  for (uint32_t index = 0; index < layers.layers; ++index) {
    WeightFile file = loader.layer(index);
    result.layers.push_back(readDeepSeek41Layer(file, format, layers, experts, index));
    file.finish();
    result.files.push_back(file.record());
  }
  {
    WeightFile file = loader.head();
    result.mainNorm = format.norm(file, layers.hiddenSize, "main-norm");
    result.mainProjection =
        format.projection(file, layers.hiddenSize, layout.targetLayerCount * layers.hiddenSize, "main-projection");
    result.outputNorm = format.norm(file, layers.hiddenSize, "output-norm");
    result.markovHead = format.projection(file, layers.vocabularySize, layout.markovRank, "markov-head");
    result.markovHead.destination = ops::FloatOutput::Float32;
    result.confidence =
        file.section(uint64_t{layers.hiddenSize + layout.markovRank} * kFloat32Bytes, "confidence");
    file.finish();
    result.files.push_back(file.record());
  }
  {
    WeightFile file = loader.embedding();
    result.markovEmbedding = format.embedding(file, layers.vocabularySize, layout.markovRank);
    file.finish();
    result.files.push_back(file.record());
  }
  return result;
}

} // namespace splash::model
