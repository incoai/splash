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

// Whether a tensor's dtype is a quantization's storage: integers, which hold
// codes (MLX's 4-bit ones eight to a U32), or 8-bit floats (F8_E4M3).
bool quantizedStorage(const std::string &dtype) {
  return dtype.starts_with('U') || dtype.starts_with('I') || dtype.starts_with("F8");
}

// Plans one image from the checkpoint's tensors, which must have the
// shapes the draft reads.
class Builder {
public:
  Builder(const SafetensorsCheckpoint &checkpoint, std::string name, uint32_t layer, uint32_t type)
      : checkpoint_(checkpoint), image_(std::move(name), layer, type) {}

  // A tensor copied as stored: a norm, a convolution's base kernel or a
  // selector codebook.
  void stored(const std::string &name, const std::vector<uint64_t> &shape) {
    const SourceTensor &tensor = require(name, shape);
    image_.copy({name, ggml::kBF16, tensor.offset, 1, tensor.bytes, {}, tensor.file});
  }

  // A projection of `columns` inputs: its parts' rows in order, af4g64
  // planes of BF16 tensors, or with `fractionalQ4` Q4_K planes of packed INT4
  // modules (safetensors::fractionalQuantized); a part stored the other way
  // is refused.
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
        sources.push_back({name, format.ggml_type, 0, count, ggufRowBytes(format, columns), {}, tensor.file,
                           {.bfloat16 = &tensor}});
      }
      rows += count;
    }
    gguf::Repack repack = image_.planes(id, rows, columns, parts.begin()->first);
    repack.sources = std::move(sources);
    image_.repack(std::move(repack));
  }

  [[nodiscard]] gguf::Image finish() { return image_.finish(); }

private:
  // Outside the packed projections the draft requires BF16 tensors.
  // Another dtype is refused by name; a quantization's (quantizedStorage) is
  // a draft quantized before, as an MLX 4-bit conversion of the release
  // stores its projections (U32 codes beside scales and biases), and holds no
  // tensor of the release's to read. A norm stored as F32 is only not BF16.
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

gguf::Image layerImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout, uint32_t layer) {
  Builder b(checkpoint, "layer-" + std::to_string(layer) + ".bin", layer, 0);
  const std::string prefix = "layers." + std::to_string(layer) + ".";
  const std::string attention = prefix + "self_attn.";
  const uint64_t hidden = layout.hiddenSize, kv = uint64_t{layout.kvHeads} * layout.attentionHeadDimension;
  const auto convolution = [&](const std::string &name) {
    b.stored(name + ".base_kernel", {SPLASH_DRAFT_CONVOLUTION_STAGES, SPLASH_DRAFT_CONVOLUTION_TAPS, hidden});
    b.projection({{name + ".kernel_projection", layout.dynamicSize}}, hidden);
  };
  b.stored(prefix + "input_layernorm.weight", {hidden});
  convolution(prefix + "attention_conv");
  b.projection({{attention + "q_proj", layout.attentionSize}, {attention + "k_proj", kv}, {attention + "v_proj", kv}},
               hidden, layout.fractionalQ4);
  b.stored(attention + "q_norm.weight", {layout.attentionHeadDimension});
  b.stored(attention + "k_norm.weight", {layout.attentionHeadDimension});
  b.projection({{attention + "o_proj", hidden}}, layout.attentionSize, layout.fractionalQ4);
  b.stored(prefix + "post_attention_layernorm.weight", {hidden});
  convolution(prefix + "mlp_conv");
  b.projection({{prefix + "mlp.gate_proj", layout.intermediateSize}}, hidden, layout.fractionalQ4);
  b.projection({{prefix + "mlp.up_proj", layout.intermediateSize}}, hidden, layout.fractionalQ4);
  b.projection({{prefix + "mlp.down_proj", hidden}}, layout.intermediateSize, layout.fractionalQ4);
  return b.finish();
}

gguf::Image modelImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout) {
  Builder b(checkpoint, "model.bin", layout.layers, 1);
  const std::string selector = "candidate_selector.";
  const uint64_t hidden = layout.hiddenSize;
  b.projection({{"fc", hidden}}, layout.targetHiddenSize(), layout.fractionalQ4);
  b.stored("hidden_norm.weight", {hidden});
  b.stored("norm.weight", {hidden});
  b.projection({{selector + "hidden_projection", layout.selectorRank}}, hidden);
  b.stored(selector + "predecessor_codebook", {layout.vocabularySize, layout.selectorRank});
  b.stored(selector + "successor_codebook", {layout.vocabularySize, layout.selectorRank});
  if (checkpoint.find(kDraftMaskEmbedding)) b.stored(std::string(kDraftMaskEmbedding), {hidden});
  return b.finish();
}

} // namespace

std::vector<gguf::Image> planDraftImages(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout) {
  std::vector<gguf::Image> images;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) images.push_back(layerImage(checkpoint, layout, layer));
  images.push_back(modelImage(checkpoint, layout));
  return images;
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

WeightFile DraftCheckpointLoader::layer(uint32_t index) {
  if (index >= planned_->images.size() - 1) throw WeightStoreError("draft layer is out of range");
  return open(index);
}

WeightFile DraftCheckpointLoader::model() { return open(planned_->images.size() - 1); }

bool DraftCheckpointLoader::hasMaskEmbedding() const noexcept {
  return planned_->checkpoint.find(kDraftMaskEmbedding) != nullptr;
}

} // namespace splash::model
