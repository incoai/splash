#include "model/DraftCheckpoint.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/QuantFormat.h"
#include "model/DFlashDraft.hpp"
#include "model/GgufPreparation.hpp"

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

// Plans one image from the checkpoint's BF16 tensors, which must have the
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

  // A projection of `columns` inputs: its parts' rows in order, af4g64 planes.
  void projection(std::initializer_list<std::pair<std::string, uint64_t>> parts, uint64_t columns) {
    const QuantFormat &format = kQuantFormats[GGUF_FMT_AF4G64];
    std::vector<gguf::TensorRows> sources;
    uint64_t rows = 0;
    for (const auto &[name, count] : parts) {
      const SourceTensor &tensor = require(name + ".weight", {count, columns});
      sources.push_back({name, format.ggml_type, 0, count, ggufRowBytes(format, columns), {}, tensor.file,
                         {.bfloat16 = &tensor}});
      rows += count;
    }
    gguf::Repack repack = image_.planes(GGUF_FMT_AF4G64, rows, columns, parts.begin()->first);
    repack.sources = std::move(sources);
    image_.repack(std::move(repack));
  }

  // Rows of a tensor of `shape`: `rows` rows from row `first` on, those of
  // one layer among a stack of them.
  struct Rows final {
    std::string name;
    std::vector<uint64_t> shape;
    uint64_t first = 0, rows = 0;
  };
  // A projection of `columns` inputs kept in its BF16 values, its parts'
  // rows in order, as a DSpine bridge's are (its refinement reads them at
  // their release's rounding).
  void float16Projection(std::initializer_list<Rows> parts, uint64_t columns) {
    const uint32_t format = quant_float16_form(GGUF_FMT_BF16, columns);
    std::vector<gguf::TensorRows> sources;
    uint64_t rows = 0;
    for (const Rows &part : parts) {
      const SourceTensor &tensor = require(part.name, part.shape);
      sources.push_back({part.name, kQuantFormats[format].ggml_type, tensor.offset + part.first * columns * 2,
                         part.rows, columns * 2, {}, tensor.file});
      rows += part.rows;
    }
    gguf::Repack repack = image_.planes(format, rows, columns, parts.begin()->name);
    repack.sources = std::move(sources);
    image_.repack(std::move(repack));
  }

  // A version scalar of the release (I64), which must be `version`.
  void requireVersion(const std::string &name, int64_t version) const {
    const SourceTensor &tensor = checkpoint_.require(name);
    int64_t value = 0;
    if (tensor.dtype != "I64" || !tensor.shape.empty() || tensor.bytes != sizeof(value))
      throw WeightStoreError("a DSpine draft's " + name + " is one I64");
    tensor.read(0, {reinterpret_cast<uint8_t *>(&value), sizeof(value)});
    if (value != version)
      throw WeightStoreError("a DSpine draft's " + name + " is " + std::to_string(value) + ", not " +
                             std::to_string(version));
  }

  // A BF16 tensor of `shape` the draft does not read, which must be zeros
  // (each value +0 or -0), so that a release whose tensor would act is
  // refused.
  void requireZeros(const std::string &name, const std::vector<uint64_t> &shape) const {
    const SourceTensor &tensor = require(name, shape);
    std::vector<uint8_t> chunk(1 << 20);
    for (uint64_t at = 0; at < tensor.bytes; at += chunk.size()) {
      const uint64_t count = std::min<uint64_t>(chunk.size(), tensor.bytes - at);
      tensor.read(at, {chunk.data(), count});
      for (uint64_t i = 0; i < count; i += 2)
        if (chunk[i] || (chunk[i + 1] & 0x7f))
          throw WeightStoreError("a DSpine draft's " + name + " is not zeros, so the draft would not run as released");
    }
  }

  [[nodiscard]] gguf::Image finish() { return image_.finish(); }

private:
  // A draft loads from its release's BF16 tensors, which it quantizes itself.
  // Another dtype is refused by name; a quantization's (quantizedStorage) is
  // a draft quantized before, as an MLX 4-bit conversion of the release
  // stores its projections (U32 codes beside scales and biases), and holds no
  // tensor of the release's to read. A norm stored as F32 is only not BF16.
  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape) const {
    const SourceTensor &tensor = checkpoint_.require(name);
    if (tensor.dtype != "BF16")
      throw WeightStoreError("a DFlash2 draft loads from its release's BF16 tensors, which Splash quantizes itself: " +
                             name + " is " + tensor.dtype +
                             (quantizedStorage(tensor.dtype) ? ", as a draft quantized before stores it" : ""));
    if (tensor.shape != shape) throw WeightStoreError("source tensor shape does not match: " + name);
    return tensor;
  }

  const SafetensorsCheckpoint &checkpoint_;
  gguf::ImageBuilder image_;
};

// A layer's image: its attention and MLP, with DFlash2's convolutions around
// each, or DSpine's bridge read and write after them (the read of the last
// layer the bridge's read_weight, of the others their early_read_weights).
gguf::Image layerImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout, uint32_t layer) {
  Builder b(checkpoint, "layer-" + std::to_string(layer) + ".bin", layer, 0);
  const std::string prefix = "layers." + std::to_string(layer) + ".";
  const std::string attention = prefix + "self_attn.";
  const uint64_t hidden = layout.hiddenSize, kv = uint64_t{layout.kvHeads} * layout.attentionHeadDimension;
  const bool dspine = layout.kind == DraftKind::DSpine;
  const auto convolution = [&](const std::string &name) {
    if (dspine) return;
    b.stored(name + ".base_kernel", {SPLASH_DRAFT_CONVOLUTION_STAGES, SPLASH_DRAFT_CONVOLUTION_TAPS, hidden});
    b.projection({{name + ".kernel_projection", layout.dynamicSize}}, hidden);
  };
  b.stored(prefix + "input_layernorm.weight", {hidden});
  convolution(prefix + "attention_conv");
  b.projection({{attention + "q_proj", layout.attentionSize}, {attention + "k_proj", kv}, {attention + "v_proj", kv}},
               hidden);
  b.stored(attention + "q_norm.weight", {layout.attentionHeadDimension});
  b.stored(attention + "k_norm.weight", {layout.attentionHeadDimension});
  b.projection({{attention + "o_proj", hidden}}, layout.attentionSize);
  b.stored(prefix + "post_attention_layernorm.weight", {hidden});
  convolution(prefix + "mlp_conv");
  b.projection({{prefix + "mlp.gate_proj", layout.intermediateSize}}, hidden);
  b.projection({{prefix + "mlp.up_proj", layout.intermediateSize}}, hidden);
  b.projection({{prefix + "mlp.down_proj", hidden}}, layout.intermediateSize);
  if (dspine) {
    const std::string bridge = "selected_prefix_bridge.";
    const uint64_t code = layout.codeSize, rank = layout.bridgeRank, layers = layout.layers;
    if (layer + 1 == layers)
      b.float16Projection({{bridge + "read_weight", {code, hidden}, 0, code}}, hidden);
    else
      b.float16Projection({{bridge + "early_read_weights", {layers - 1, code, hidden}, layer * code, code}}, hidden);
    b.float16Projection({{bridge + "feature_write_weights", {layers, hidden, rank}, layer * hidden, hidden}}, rank);
  }
  return b.finish();
}

// The image of the rest: the context projection and norms, then DFlash2's
// selector, or DSpine's bridge's gate, predecessor gate and predecessor value
// projections as one ([q; p; v] of a code), the gate's bias and the codebook
// of its anchor codes. A DSpine release's version scalars must be those this
// draft reads: block-causal (draft_block_causal_version), its last write
// redone with each predecessor (last_write_refine_version), independent
// writes and no terminal write, whose projection (out) it leaves unread and
// which must be zeros of its shape (1024 x 512 for the release).
gguf::Image modelImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout) {
  Builder b(checkpoint, "model.bin", layout.layers, 1);
  const uint64_t hidden = layout.hiddenSize;
  b.projection({{"fc", hidden}}, layout.targetHiddenSize());
  b.stored("hidden_norm.weight", {hidden});
  b.stored("norm.weight", {hidden});
  if (layout.kind == DraftKind::DSpine) {
    const std::string bridge = "selected_prefix_bridge.";
    const uint64_t code = layout.codeSize, rank = layout.bridgeRank;
    for (const char *version : {"draft_block_causal_version", "last_write_refine_version"})
      b.requireVersion(version, 1);
    for (const char *version : {"independent_write_version", "terminal_disabled_version"})
      b.requireVersion(bridge + version, 1);
    b.float16Projection({{bridge + "gate.weight", {rank, code}, 0, rank},
                         {bridge + "predecessor_gate.weight", {rank, code}, 0, rank},
                         {bridge + "prev.weight", {rank, code}, 0, rank}},
                        code);
    b.stored(bridge + "gate.bias", {rank});
    b.stored(bridge + "codebook", {layout.vocabularySize, code});
    b.requireZeros(bridge + "out.weight", {code, rank});
  } else {
    const std::string selector = "candidate_selector.";
    b.projection({{selector + "hidden_projection", layout.selectorRank}}, hidden);
    b.stored(selector + "predecessor_codebook", {layout.vocabularySize, layout.selectorRank});
    b.stored(selector + "successor_codebook", {layout.vocabularySize, layout.selectorRank});
  }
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

uint64_t draftLoadedBytes(const std::filesystem::path &directory, const DFlashDraftLayout &layout) {
  const SafetensorsCheckpoint checkpoint(directory);
  uint64_t bytes = 0;
  for (const gguf::Image &image : planDraftImages(checkpoint, layout)) bytes += image.bytes;
  return bytes + uint64_t{layout.bridgeRank} * layout.vocabularySize * 2;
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
