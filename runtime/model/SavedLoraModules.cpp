#include "model/SavedLoraModules.hpp"
#include "model/LoraAdapter.hpp"

#include "model/ModelDescriptor.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"
#include "ops/Embedding.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <string_view>
#include <vector>

namespace splash::model {
namespace {
enum class Module { None, Head, Embedding };

// The PEFT base_model.model prefix and the model/language_model nesting used
// by the supported text models are the only accepted module paths.
Module moduleOf(std::string_view name) {
  if (name.starts_with("base_model.model.")) name.remove_prefix(sizeof("base_model.model.") - 1);
  constexpr std::array<std::string_view, 7> prefixes{
      "", "model.", "language_model.", "model.model.", "model.language_model.",
      "language_model.model.", "model.language_model.model."};
  for (const auto prefix : prefixes) {
    if (!name.starts_with(prefix)) continue;
    const auto leaf = name.substr(prefix.size());
    if (leaf == "lm_head") return Module::Head;
    if (leaf == "embed_tokens") return Module::Embedding;
  }
  return Module::None;
}

uint64_t product(uint64_t a, uint64_t b) {
  if (a && b > std::numeric_limits<uint64_t>::max() / a)
    throw WeightStoreError("Saved LoRA module is too large");
  return a * b;
}
uint64_t aligned(uint64_t size) {
  if (size > std::numeric_limits<uint64_t>::max() - 63)
    throw WeightStoreError("Saved LoRA module is too large");
  return (size + 63) & ~uint64_t{63};
}
void addBytes(uint64_t &total, uint64_t size) {
  size = aligned(size);
  if (total > std::numeric_limits<uint64_t>::max() - size)
    throw WeightStoreError("Saved LoRA modules are too large");
  total += size;
}
uint64_t packedBytes(const SourceTensor &tensor, uint32_t hidden, uint32_t vocab) {
  const uint64_t count = product(hidden, vocab);
  return product(count, tensor.dtype == "BF16" ? 2 : 4);
}
void validate(const SourceTensor &tensor, std::string_view name, uint32_t hidden, uint32_t vocab) {
  if (tensor.shape != std::vector<uint64_t>{vocab, hidden} ||
      (tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32"))
    throw WeightStoreError("Saved LoRA module shape or dtype does not match the base model: " + std::string(name));
  const uint64_t expected = product(product(vocab, hidden), tensor.dtype == "F32" ? 4 : 2);
  if (tensor.bytes != expected)
    throw WeightStoreError("Invalid saved LoRA module byte size: " + std::string(name));
}

uint16_t toBfloat(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
  if ((rounded & 0x7fffu) >= 0x7f80u)
    return static_cast<uint16_t>(((bits >> 16) & 0x8000u) | 0x7f7fu);
  return static_cast<uint16_t>(rounded);
}

// Convert only when the execution formats require it, and retain at most one
// small source chunk while writing directly into the final Metal allocation.
void writeRows(const SourceTensor &tensor, void *destination) {
  constexpr size_t chunkBytes = 64 * 1024;
  std::array<uint8_t, chunkBytes> chunk;
  const uint64_t width = tensor.dtype == "F32" ? 4 : 2;
  const bool native = tensor.dtype == "BF16" || tensor.dtype == "F32";
  auto *out = static_cast<uint8_t *>(destination);
  for (uint64_t offset = 0; offset < tensor.bytes;) {
    const size_t size = static_cast<size_t>(std::min<uint64_t>(chunk.size(), tensor.bytes - offset));
    uint8_t *input = native ? out + offset : chunk.data();
    tensor.read(offset, std::span<uint8_t>(input, size));
    for (size_t at = 0; at < size; at += width) {
      float value;
      if (width == 4) std::memcpy(&value, input + at, 4);
      else {
        uint16_t bits;
        std::memcpy(&bits, input + at, 2);
        value = tensor.dtype == "F16" ? static_cast<float>(std::bit_cast<_Float16>(bits))
                                      : std::bit_cast<float>(uint32_t{bits} << 16);
      }
      if (!std::isfinite(value)) throw WeightStoreError("Saved LoRA module contains a non-finite value");
      if (!native) {
        const uint64_t index = (offset + at) / width;
        std::memcpy(out + index * 4, &value, 4);
      }
    }
    offset += size;
  }
}

// PEFT's A is [rank, vocab], so transpose as it is read. B is already
// [hidden, rank]; fold the adapter scale into it, as in other LoRA paths.
void writeFactor(const SourceTensor &tensor, uint16_t *destination, uint32_t vocab, uint32_t rank,
                 bool transpose, float scale) {
  std::array<uint8_t, 64 * 1024> chunk;
  const uint64_t width = tensor.dtype == "F32" ? 4 : 2;
  for (uint64_t offset = 0; offset < tensor.bytes;) {
    const size_t size = static_cast<size_t>(std::min<uint64_t>(chunk.size(), tensor.bytes - offset));
    tensor.read(offset, std::span<uint8_t>(chunk.data(), size));
    for (size_t at = 0; at < size; at += width) {
      float value;
      if (width == 4) std::memcpy(&value, chunk.data() + at, 4);
      else {
        uint16_t bits;
        std::memcpy(&bits, chunk.data() + at, 2);
        value = tensor.dtype == "F16" ? static_cast<float>(std::bit_cast<_Float16>(bits))
                                      : std::bit_cast<float>(uint32_t{bits} << 16);
      }
      value *= scale;
      if (!std::isfinite(value)) throw WeightStoreError("Embedding LoRA factor contains a non-finite scaled value");
      const uint64_t index = (offset + at) / width;
      const uint64_t target = transpose ? (index % vocab) * rank + index / vocab : index;
      destination[target] = toBfloat(value);
    }
    offset += size;
  }
}
} // namespace

SavedLoraModulesPlan planSavedLoraModules(const SafetensorsCheckpoint &checkpoint,
                                           std::span<const std::string> modulesToSave,
                                           uint32_t hidden, uint32_t vocab, const LoraAdapterLayout *layout) {
  SavedLoraModulesPlan plan;
  plan.checkpoint_ = &checkpoint;
  plan.hidden_ = hidden;
  plan.vocab_ = vocab;
  bool head = false, embedding = false;
  for (const auto &selector : modulesToSave) {
    const Module module = moduleOf(selector);
    if (module == Module::None) throw WeightStoreError("Unsupported LoRA modules_to_save target: " + selector);
    bool &selected = module == Module::Head ? head : embedding;
    if (selected) throw WeightStoreError("Duplicate LoRA modules_to_save target: " + selector);
    selected = true;
  }
  const bool extended = layout && !layout->addedTokens.empty();
  uint32_t logicalRows = vocab;
  if (extended) {
    if (!layout->firstAddedToken || layout->firstAddedToken >= vocab ||
        layout->addedTokens.size() > vocab - layout->firstAddedToken)
      throw WeightStoreError("added tokens exceed the target vocabulary");
    if (!layout->invocationTokens.empty())
      throw WeightStoreError("aLoRA cannot change the tokenizer before its invocation");
    logicalRows = layout->firstAddedToken + static_cast<uint32_t>(layout->addedTokens.size());
    // PEFT also saves ordinary embedding/head weights for a resized tokenizer.
    head = true;
    if (layout->trainableTokens.empty()) embedding = true;
  }
  if ((head || embedding) && (!hidden || !vocab))
    throw WeightStoreError("Saved LoRA module requires a nonzero hidden size and vocabulary");

  std::string factorModule;
  if (layout && !layout->trainableTokens.empty()) {
    plan.tokenIds_ = layout->trainableTokens;
    auto sorted = plan.tokenIds_;
    std::ranges::sort(sorted);
    if (!hidden || !vocab || sorted.back() >= vocab || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
      throw WeightStoreError("Invalid trainable token indices for embedding");
  }
  for (const std::string &name : checkpoint.names("")) {
    std::string_view factorName(name);
    if (factorName.ends_with(".weight")) factorName.remove_suffix(sizeof(".weight") - 1);
    constexpr std::string_view tokenSuffix = ".trainable_tokens_delta";
    std::string_view tokenName = factorName;
    if (tokenName.ends_with(".default")) tokenName.remove_suffix(sizeof(".default") - 1);
    if (tokenName.ends_with(tokenSuffix)) {
      tokenName.remove_suffix(tokenSuffix.size());
      if (tokenName.ends_with(".token_adapter")) tokenName.remove_suffix(sizeof(".token_adapter") - 1);
      if (moduleOf(tokenName) == Module::Embedding) {
        if (plan.tokenIds_.empty()) throw WeightStoreError("Embedding token rows require trainable_token_indices: " + name);
        if (plan.tokenRows_) throw WeightStoreError("Duplicate trainable embedding token rows: " + name);
        plan.tokenRows_ = &checkpoint.require(name);
        validate(*plan.tokenRows_, name, hidden, static_cast<uint32_t>(plan.tokenIds_.size()));
        plan.names_.insert(name);
        continue;
      }
    }
    constexpr std::string_view magnitudeSuffix = ".lora_magnitude_vector";
    if (factorName.ends_with(magnitudeSuffix)) {
      auto module = factorName.substr(0, factorName.size() - magnitudeSuffix.size());
      if (moduleOf(module) == Module::Embedding) {
        if (module.starts_with("base_model.model.")) module.remove_prefix(sizeof("base_model.model.") - 1);
        if (!factorModule.empty() && factorModule != module)
          throw WeightStoreError("Embedding LoRA tensors name different modules: " + name);
        factorModule = module;
        if (plan.embeddingMagnitude_) throw WeightStoreError("Duplicate embedding DoRA magnitude: " + name);
        plan.embeddingMagnitude_ = &checkpoint.require(name);
        plan.names_.insert(name);
        continue;
      }
    }
    constexpr std::string_view aSuffix = ".lora_embedding_A", bSuffix = ".lora_embedding_B";
    const bool isA = factorName.ends_with(aSuffix), isB = factorName.ends_with(bSuffix);
    if (isA || isB) {
      factorName.remove_suffix(isA ? aSuffix.size() : bSuffix.size());
      if (moduleOf(factorName) == Module::Embedding) {
        if (factorName.starts_with("base_model.model."))
          factorName.remove_prefix(sizeof("base_model.model.") - 1);
        if (!factorModule.empty() && factorModule != factorName)
          throw WeightStoreError("Embedding LoRA factors name different modules: " + name);
        factorModule = factorName;
        const SourceTensor *&slot = isA ? plan.embeddingA_ : plan.embeddingB_;
        if (slot) throw WeightStoreError("Duplicate embedding LoRA factor: " + name);
        slot = &checkpoint.require(name);
        plan.names_.insert(name);
        continue;
      }
    }
    std::string_view moduleName(name);
    bool wrapped = false;
    constexpr std::string_view wrapper = ".modules_to_save.default.weight";
    constexpr std::string_view wrapperWithoutAdapter = ".modules_to_save.weight";
    if (moduleName.ends_with(wrapper)) { moduleName.remove_suffix(wrapper.size()); wrapped = true; }
    else if (moduleName.ends_with(wrapperWithoutAdapter)) {
      moduleName.remove_suffix(wrapperWithoutAdapter.size()); wrapped = true;
    } else if (moduleName.ends_with(".weight")) moduleName.remove_suffix(sizeof(".weight") - 1);
    else continue;
    const Module module = moduleOf(moduleName);
    if (module == Module::None) continue;
    const bool selected = module == Module::Head ? head : embedding;
    if (!selected) {
      if (wrapped) throw WeightStoreError("Saved LoRA module is not selected by modules_to_save: " + name);
      continue; // An ordinary base tensor is not a replacement.
    }
    const SourceTensor *tensor = checkpoint.find(name);
    const SourceTensor *&slot = module == Module::Head ? plan.head_ : plan.embedding_;
    if (slot) throw WeightStoreError("Duplicate saved LoRA module: " + name);
    validate(*tensor, name, hidden, !tensor->shape.empty() && tensor->shape[0] == logicalRows ? logicalRows : vocab);
    slot = tensor;
    plan.names_.insert(name);
  }
  if (!plan.tokenIds_.empty() && !plan.tokenRows_) throw WeightStoreError("Missing trainable embedding token rows");
  if (extended && !embedding) {
    for (uint32_t id = layout->firstAddedToken; id < logicalRows; ++id)
      if (std::ranges::find(plan.tokenIds_, id) == plan.tokenIds_.end())
        throw WeightStoreError("added token has no saved embedding row: " + std::to_string(id));
  }
  if (plan.embeddingMagnitude_ && (!layout || !layout->useDora || !plan.embeddingA_ || !plan.embeddingB_))
    throw WeightStoreError("Unexpected embedding DoRA magnitude");
  if (head && !plan.head_) throw WeightStoreError("modules_to_save selects lm_head but its weight is missing");
  if (embedding && !plan.embedding_) throw WeightStoreError("modules_to_save selects embed_tokens but its weight is missing");
  if (plan.embeddingA_ || plan.embeddingB_) {
    if (embedding) throw WeightStoreError("Saved embed_tokens conflicts with embedding LoRA factors");
    if (!plan.embeddingA_ || !plan.embeddingB_)
      throw WeightStoreError("Incomplete embedding LoRA factors for " + factorModule +
                             (plan.embeddingA_ ? ": missing lora_embedding_B" : ": missing lora_embedding_A"));
    if (!layout) throw WeightStoreError("Embedding LoRA factors require adapter layout");
    if (layout->targetModulesKind == LoraAdapterLayout::TargetModules::AllLinear ||
        !layout->selectsModule(factorModule))
      throw WeightStoreError("Embedding LoRA factor module is not selected by target_modules: " + factorModule);
    if (layout->useDora && !plan.embeddingMagnitude_)
      throw WeightStoreError("Embedding DoRA magnitude is missing: " + factorModule);
    if (plan.embeddingMagnitude_) {
      const auto &m = *plan.embeddingMagnitude_;
      if (m.shape != std::vector<uint64_t>{hidden} || (m.dtype != "BF16" && m.dtype != "F16" && m.dtype != "F32") ||
          m.bytes != product(hidden, m.dtype == "F32" ? 4 : 2))
        throw WeightStoreError("Embedding DoRA magnitude shape or dtype does not match the model: " + factorModule);
    }
    if (!hidden || !vocab) throw WeightStoreError("Embedding LoRA requires nonzero model dimensions");
    plan.rank_ = layout->rankFor(factorModule).value_or(layout->rank);
    const auto alpha = layout->alphaFor(factorModule);
    if (!plan.rank_ || plan.rank_ > LoraAdapterLayout::kMaximumRank)
      throw WeightStoreError("Invalid embedding LoRA rank: " + factorModule);
    plan.scale_ = plan.rank_ == layout->rank && !alpha
        ? layout->scale
        : static_cast<float>(alpha.value_or(layout->alpha) /
                             (layout->rsLora ? std::sqrt(double(plan.rank_)) : double(plan.rank_)));
    if (!std::isfinite(plan.scale_) || plan.scale_ <= 0)
      throw WeightStoreError("Invalid embedding LoRA scale: " + factorModule);
    const auto validateFactor = [&](const SourceTensor &t, std::vector<uint64_t> shape) {
      if (t.shape != shape || (t.dtype != "BF16" && t.dtype != "F16" && t.dtype != "F32") ||
          t.bytes != product(product(shape[0], shape[1]), t.dtype == "F32" ? 4 : 2))
        throw WeightStoreError("Embedding LoRA factor shape or dtype does not match the model: " + factorModule);
    };
    validateFactor(*plan.embeddingA_, {plan.rank_, vocab});
    validateFactor(*plan.embeddingB_, {hidden, plan.rank_});
  }
  if (plan.head_) addBytes(plan.bytes_, packedBytes(*plan.head_, hidden, vocab));
  if (plan.embedding_) addBytes(plan.bytes_, packedBytes(*plan.embedding_, hidden, vocab));
  if (plan.embeddingA_) {
    addBytes(plan.bytes_, product(product(vocab, plan.rank_), 2));
    addBytes(plan.bytes_, product(product(hidden, plan.rank_), 2));
    if (plan.embeddingMagnitude_) addBytes(plan.bytes_, product(hidden, 4));
  }
  if (plan.tokenRows_) {
    addBytes(plan.bytes_, product(plan.tokenIds_.size(), 4));
    addBytes(plan.bytes_, packedBytes(*plan.tokenRows_, hidden, static_cast<uint32_t>(plan.tokenIds_.size())));
  }
  return plan;
}

PreparedSavedLoraModules SavedLoraModulesPlan::prepare(metal::MetalBackend &backend) const {
  const LoraPackingDevice device{[&](uint64_t size, const char *label) {
    return backend.allocateBuffer(size, metal::BufferStorage::Shared, label);
  }, {}};
  return prepare(device);
}

PreparedSavedLoraModules SavedLoraModulesPlan::prepare(const LoraPackingDevice &device,
                                                        const ops::EmbeddingWeights *baseEmbedding) const {
  PreparedSavedLoraModules result;
  if (!bytes_) return result;
  checkpoint_->checkUnchanged();
  if (device.geometryOnly) {
    if (head_) {
      ops::QuantizedSegment rows;
      rows.outputSize = vocab_;
      rows.inputSize = hidden_;
      rows.formatId = head_->dtype == "BF16" ? GGUF_FMT_BF16 : ops::QuantizedSegment::kFloat32;
      result.head.emplace(vocab_, hidden_, ops::BlockWeights{{std::move(rows)}});
      result.head->destination = ops::FloatOutput::Float32;
    }
    return result;
  }
  const auto buffer = device.allocate(bytes_, "saved lora modules");
  uint64_t offset = 0;
  if (head_) {
    const uint64_t size = packedBytes(*head_, hidden_, vocab_);
    auto view = buffer.view(offset, size);
    writeRows(*head_, view.contents());
    const uint64_t used = packedBytes(*head_, hidden_, static_cast<uint32_t>(head_->shape[0]));
    if (used < size) std::memset(static_cast<uint8_t *>(view.contents()) + used, 0, size - used);
    const uint32_t format = head_->dtype == "BF16" ? GGUF_FMT_BF16 : ops::QuantizedSegment::kFloat32;
    auto rows = ops::QuantizedSegment::rows(format, vocab_, hidden_, std::move(view));
    result.head.emplace(vocab_, hidden_, ops::BlockWeights{{std::move(rows)}});
    result.head->destination = ops::FloatOutput::Float32;
    offset += aligned(size);
  }
  if (embedding_) {
    const uint64_t size = packedBytes(*embedding_, hidden_, vocab_);
    auto view = buffer.view(offset, size);
    writeRows(*embedding_, view.contents());
    const uint64_t used = packedBytes(*embedding_, hidden_, static_cast<uint32_t>(embedding_->shape[0]));
    if (used < size) std::memset(static_cast<uint8_t *>(view.contents()) + used, 0, size - used);
    const uint32_t format = embedding_->dtype == "BF16" ? GGUF_FMT_BF16 : ops::QuantizedSegment::kFloat32;
    result.embedding = ops::QuantizedSegment::rows(format, vocab_, hidden_, std::move(view));
    offset += aligned(size);
  }
  if (tokenRows_) {
    PreparedEmbeddingTokens tokens;
    tokens.count = static_cast<uint32_t>(tokenIds_.size());
    tokens.formatId = tokenRows_->dtype == "BF16" ? GGUF_FMT_BF16 : ops::QuantizedSegment::kFloat32;
    const uint64_t idBytes = uint64_t{tokens.count} * 4,
                   rowBytes = packedBytes(*tokenRows_, hidden_, tokens.count);
    tokens.tokenIds = buffer.view(offset, idBytes);
    offset += aligned(idBytes);
    tokens.rows = buffer.view(offset, rowBytes);
    offset += aligned(rowBytes);
    std::memcpy(tokens.tokenIds.contents(), tokenIds_.data(), idBytes);
    writeRows(*tokenRows_, tokens.rows.contents());
    result.embeddingTokens = std::move(tokens);
  }
  if (embeddingA_) {
    const uint64_t aBytes = product(product(vocab_, rank_), 2);
    const uint64_t bBytes = product(product(hidden_, rank_), 2);
    PreparedEmbeddingLora factors;
    factors.rank = rank_;
    factors.tokenRows = buffer.view(offset, aBytes);
    offset += aligned(aBytes);
    factors.hiddenColumns = buffer.view(offset, bBytes);
    offset += aligned(bBytes);
    writeFactor(*embeddingA_, static_cast<uint16_t *>(factors.tokenRows.contents()), vocab_, rank_, true, 1);
    writeFactor(*embeddingB_, static_cast<uint16_t *>(factors.hiddenColumns.contents()), vocab_, rank_, false, scale_);
    if (embeddingMagnitude_) {
      if (!baseEmbedding || !device.finishDora || baseEmbedding->inputSize != hidden_ || baseEmbedding->outputSize != vocab_)
        throw WeightStoreError("Embedding DoRA requires the resident base token table");
      factors.magnitudes = buffer.view(offset, uint64_t{hidden_} * 4);
      offset += aligned(uint64_t{hidden_} * 4);
      const auto &m = *embeddingMagnitude_;
      std::vector<uint8_t> bytes(m.bytes);
      m.read(0, bytes);
      auto *out = static_cast<float *>(factors.magnitudes.contents());
      for (uint32_t i = 0; i < hidden_; ++i) {
        float value;
        if (m.dtype == "F32") std::memcpy(&value, bytes.data() + uint64_t{i} * 4, 4);
        else {
          uint16_t bits;
          std::memcpy(&bits, bytes.data() + uint64_t{i} * 2, 2);
          value = m.dtype == "F16" ? static_cast<float>(std::bit_cast<_Float16>(bits))
                                    : std::bit_cast<float>(uint32_t{bits} << 16);
        }
        if (!std::isfinite(value)) throw WeightStoreError("Embedding DoRA magnitude is non-finite");
        out[i] = value;
      }
      if (!device.geometryOnly) {
        constexpr uint32_t chunk = 256;
        const uint32_t chunks = (vocab_ + chunk - 1) / chunk;
        auto ids = device.allocate(uint64_t{vocab_} * 4, "embedding DoRA token ids");
        auto *id = static_cast<uint32_t *>(ids.contents());
        for (uint32_t i = 0; i < vocab_; ++i) id[i] = i;
        const auto element = device.embeddingElement;
        auto scratch = device.allocate(uint64_t{std::min(chunk, vocab_)} * hidden_ * ops::elementBytes(element),
                                       "embedding DoRA scratch");
        auto partials = device.allocate(uint64_t{chunks} * hidden_ * 4, "embedding DoRA partials");
        metal::CommandGraph graph;
        const auto *replacement = result.embeddingTokens ? &*result.embeddingTokens : nullptr;
        ops::Embedding::addDoraNorm(graph, *baseEmbedding, factors.tokenRows, factors.hiddenColumns,
                                     factors.magnitudes, ids, scratch, partials, rank_,
                                     replacement ? replacement->tokenIds : metal::MetalBuffer{},
                                     replacement ? replacement->rows : metal::MetalBuffer{},
                                     replacement ? replacement->count : 0, element,
                                     replacement ? replacement->formatId : GGUF_FMT_BF16);
        device.finishDora(std::move(graph));
        for (uint32_t i = 0; i < hidden_; ++i)
          if (!std::isfinite(out[i])) throw WeightStoreError("Invalid embedding DoRA norm");
      }
    }
    result.embeddingLora = std::move(factors);
  }
  checkpoint_->checkUnchanged();
  return result;
}
} // namespace splash::model
