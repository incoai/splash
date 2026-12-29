#include "model/DraftCheckpoint.hpp"
#include "metal/abi/DraftAttention.h"
#include "model/DFlashDraft.hpp"
#include "model/GgufPreparation.hpp"
#include "model/SafetensorsImage.hpp"

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// Integers, which hold a quantization's codes, or 8-bit floats (F8_E4M3).
bool quantizedStorage(const std::string &dtype) {
  return dtype.starts_with('U') || dtype.starts_with('I') || dtype.starts_with("F8");
}

class Builder {
public:
  Builder(const SafetensorsCheckpoint &checkpoint, std::string name, uint32_t layer, uint32_t type,
          const gguf::PlanOptions &options)
      : checkpoint_(checkpoint), image_(std::move(name), layer, type, false, options.uniformQ4K) {}

  void stored(const std::string &name, const std::vector<uint64_t> &shape) {
    const SourceTensor &tensor = require(name, shape);
    const uint64_t rows = shape.front();
    image_.copy({name, ggml::kBF16, tensor.offset, rows, tensor.bytes / rows, {}, tensor.file});
  }

  // Rows of the parts in order: af4g64 planes of BF16 tensors or, with `fractionalQ4`, Q4_K planes of INT4 modules.
  void projection(std::initializer_list<std::pair<std::string, uint64_t>> parts, uint64_t columns,
                  bool fractionalQ4 = false) {
    const uint32_t id = fractionalQ4 ? GGUF_FMT_Q4K : GGUF_FMT_AF4G64;
    const QuantFormat &format = kQuantFormats[id];
    std::vector<gguf::TensorRows> sources;
    uint64_t rows = 0;
    for (const auto &[name, count] : parts) {
      if (fractionalQ4) {
        if (checkpoint_.find(name + ".weight"))
          throw WeightStoreError("expected a packed INT4 draft projection: " + name);
        sources.push_back(safetensors::fractionalQuantized(checkpoint_, name, count, columns));
      } else {
        if (checkpoint_.find(name + ".weight_packed") || checkpoint_.find(name + ".weight_scale") ||
            checkpoint_.find(name + ".weight_offset"))
          throw WeightStoreError("expected a BF16 draft projection: " + name);
        const SourceTensor &tensor = require(name + ".weight", {count, columns});
        sources.push_back({.name = name, .type = format.ggml_type, .offset = tensor.offset, .rows = count,
                           .rowBytes = ggufRowBytes(format, columns), .file = tensor.file,
                           .origin = gguf::RowOrigin::QuantizedFloat16, .fileType = ggml::kBF16,
                           .fileRowBytes = columns * 2});
      }
      rows += count;
    }
    gguf::Repack repack = image_.planes(id, rows, columns, parts.begin()->first);
    repack.sources = std::move(sources);
    image_.repack(std::move(repack));
  }

  [[nodiscard]] gguf::Image finish() { return image_.finish(); }

private:
  // A quantized draft holds no tensor of the release's to read, so its dtype gets a message of its own.
  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape) const {
    const SourceTensor &tensor = checkpoint_.require(name);
    if (tensor.dtype != "BF16")
      throw WeightStoreError("expected a BF16 draft tensor, but " + name + " is " + tensor.dtype +
                             (quantizedStorage(tensor.dtype) ? ", as a draft quantized before stores it" : ""));
    if (tensor.shape != shape) throw WeightStoreError("source tensor shape does not match: " + name);
    return tensor;
  }

  const SafetensorsCheckpoint &checkpoint_;
  gguf::ImageBuilder image_;
};

// Image type tags, named in each image header.
enum : uint32_t { kLayerContext, kModelContext, kLayerProposal, kModelProposal };

// Builds a layer's context image from the query, key, and value projections and key norm used to create context rows.
gguf::Image layerContextImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout,
                              uint32_t layer, const gguf::PlanOptions &options) {
  Builder b(checkpoint, "layer-" + std::to_string(layer) + ".bin", layer, kLayerContext, options);
  const std::string attention = "layers." + std::to_string(layer) + ".self_attn.";
  const uint64_t hidden = layout.hiddenSize, kv = uint64_t{layout.kvHeads} * layout.attentionHeadDimension;
  b.projection({{attention + "q_proj", layout.attentionSize}, {attention + "k_proj", kv}, {attention + "v_proj", kv}},
               hidden, layout.fractionalQ4);
  b.stored(attention + "k_norm.weight", {layout.attentionHeadDimension});
  return b.finish();
}

// Builds the remaining layer image, used only by proposal rows.
gguf::Image layerProposalImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout,
                               uint32_t layer, const gguf::PlanOptions &options) {
  Builder b(checkpoint, "proposal-" + std::to_string(layer) + ".bin", layer, kLayerProposal, options);
  const std::string prefix = "layers." + std::to_string(layer) + ".";
  const std::string attention = prefix + "self_attn.";
  const uint64_t hidden = layout.hiddenSize;
  const auto convolution = [&](const std::string &name) {
    b.stored(name + ".base_kernel", {SPLASH_DRAFT_CONVOLUTION_STAGES, SPLASH_DRAFT_CONVOLUTION_TAPS, hidden});
    b.projection({{name + ".kernel_projection", layout.dynamicSize}}, hidden);
  };
  b.stored(prefix + "input_layernorm.weight", {hidden});
  convolution(prefix + "attention_conv");
  b.stored(attention + "q_norm.weight", {layout.attentionHeadDimension});
  b.projection({{attention + "o_proj", hidden}}, layout.attentionSize, layout.fractionalQ4);
  b.stored(prefix + "post_attention_layernorm.weight", {hidden});
  convolution(prefix + "mlp_conv");
  b.projection({{prefix + "mlp.gate_proj", layout.intermediateSize}}, hidden, layout.fractionalQ4);
  b.projection({{prefix + "mlp.up_proj", layout.intermediateSize}}, hidden, layout.fractionalQ4);
  b.projection({{prefix + "mlp.down_proj", hidden}}, layout.intermediateSize, layout.fractionalQ4);
  return b.finish();
}

gguf::Image modelContextImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout,
                              const gguf::PlanOptions &options) {
  Builder b(checkpoint, "model.bin", layout.layers, kModelContext, options);
  b.projection({{"fc", layout.hiddenSize}}, layout.targetHiddenSize(), layout.fractionalQ4);
  b.stored("hidden_norm.weight", {layout.hiddenSize});
  return b.finish();
}

gguf::Image modelProposalImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout,
                               const gguf::PlanOptions &options) {
  Builder b(checkpoint, "proposal.bin", layout.layers, kModelProposal, options);
  const std::string selector = "candidate_selector.";
  const uint64_t hidden = layout.hiddenSize;
  b.stored("norm.weight", {hidden});
  b.projection({{selector + "hidden_projection", layout.selectorRank}}, hidden);
  b.stored(selector + "predecessor_codebook", {layout.vocabularySize, layout.selectorRank});
  b.stored(selector + "successor_codebook", {layout.vocabularySize, layout.selectorRank});
  if (checkpoint.find(kDraftMaskEmbedding)) b.stored(std::string(kDraftMaskEmbedding), {hidden});
  return b.finish();
}

} // namespace

std::vector<gguf::Image> planDraftImages(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout) {
  return gguf::planUniformQ4K(readingValues({}), [&](const gguf::PlanOptions &options) {
    std::vector<gguf::Image> images;
    for (uint32_t layer = 0; layer < layout.layers; ++layer)
      images.push_back(layerContextImage(checkpoint, layout, layer, options));
    images.push_back(modelContextImage(checkpoint, layout, options));
    for (uint32_t layer = 0; layer < layout.layers; ++layer)
      images.push_back(layerProposalImage(checkpoint, layout, layer, options));
    images.push_back(modelProposalImage(checkpoint, layout, options));
    return images;
  });
}

uint64_t draftImageBytes(const std::filesystem::path &directory, const DFlashDraftLayout &layout) {
  const SafetensorsCheckpoint checkpoint(directory);
  uint64_t bytes = 0;
  for (const gguf::Image &image : planDraftImages(checkpoint, layout)) bytes += image.bytes;
  return bytes;
}

DraftCheckpointLoader::DraftCheckpointLoader(metal::MetalBackend &backend, WeightImages &images,
                                             const std::filesystem::path &directory, const DFlashDraftLayout &layout)
    : backend_(backend), images_(images), planned_(std::make_shared<Planned>(directory)) {
  planned_->images = planDraftImages(planned_->checkpoint, layout);
}

WeightFile DraftCheckpointLoader::open(size_t index) {
  return loadImage(backend_, images_, "draft/", {planned_, &planned_->images[index]},
                   [planned = planned_] { planned->checkpoint.checkUnchanged(); });
}

// The first half of the images holds layer weights; the second holds model weights.
size_t DraftCheckpointLoader::layerIndex(uint32_t layer) const {
  if (layer >= planned_->images.size() / 2 - 1) throw WeightStoreError("draft layer is out of range");
  return layer;
}

WeightFile DraftCheckpointLoader::layerContext(uint32_t layer) { return open(layerIndex(layer)); }

WeightFile DraftCheckpointLoader::modelContext() { return open(planned_->images.size() / 2 - 1); }

WeightFile DraftCheckpointLoader::layerProposal(uint32_t layer) {
  return open(planned_->images.size() / 2 + layerIndex(layer));
}

WeightFile DraftCheckpointLoader::modelProposal() { return open(planned_->images.size() - 1); }

bool DraftCheckpointLoader::hasMaskEmbedding() const noexcept {
  return planned_->checkpoint.find(kDraftMaskEmbedding) != nullptr;
}

} // namespace splash::model
