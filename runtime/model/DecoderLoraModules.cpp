#include "model/DecoderLoraModules.hpp"

#include "model/LoraAdapter.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

namespace splash::model {
namespace {
uint64_t product(uint64_t a, uint64_t b) {
  if (a && b > std::numeric_limits<uint64_t>::max() / a)
    throw WeightStoreError("Saved decoder module is too large");
  return a * b;
}
uint64_t aligned(uint64_t size) {
  if (size > std::numeric_limits<uint64_t>::max() - 63)
    throw WeightStoreError("Saved decoder module is too large");
  return (size + 63) & ~uint64_t{63};
}
void addBytes(uint64_t &total, uint64_t size) {
  size = aligned(size);
  if (total > std::numeric_limits<uint64_t>::max() - size)
    throw WeightStoreError("Saved decoder modules are too large");
  total += size;
}
bool selected(std::string_view module, std::span<const std::string> selectors) {
  return std::ranges::any_of(selectors, [&](const auto &selector) {
    return module == selector || (module.size() > selector.size() && module.ends_with(selector) &&
                                  module[module.size() - selector.size() - 1] == '.');
  });
}
uint64_t packedBytes(const SourceTensor &tensor, uint64_t values, bool bias) {
  return product(values, !bias && tensor.dtype == "BF16" ? 2 : 4);
}
void validate(const SourceTensor &tensor, const std::vector<uint64_t> &shape, std::string_view name) {
  if (tensor.shape != shape || (tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32"))
    throw WeightStoreError("Saved decoder module has incompatible shape or dtype: " + std::string(name));
  uint64_t count = 1;
  for (uint64_t size : shape) count = product(count, size);
  if (tensor.bytes != product(count, tensor.dtype == "F32" ? 4 : 2))
    throw WeightStoreError("Saved decoder module has invalid byte size: " + std::string(name));
}
// Preserve BF16 matrices; widen F16 and all biases to F32 in bounded chunks.
void writeTensor(const SourceTensor &tensor, void *destination, bool bias, DecoderLoraInputOrder order = {}) {
  constexpr size_t chunkBytes = 64 * 1024;
  std::array<uint8_t, chunkBytes> chunk;
  const uint64_t width = tensor.dtype == "F32" ? 4 : 2;
  const bool permuted = order.keyHeads != 0;
  const bool native = !permuted && (tensor.dtype == "F32" || (!bias && tensor.dtype == "BF16"));
  const bool bf16 = !bias && tensor.dtype == "BF16";
  const uint64_t outputWidth = bf16 ? 2 : 4;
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
      if (!std::isfinite(value)) throw WeightStoreError("Saved decoder module contains a non-finite value");
      if (!native) {
        const uint64_t index = (offset + at) / width;
        uint64_t target = index;
        if (permuted) {
          const uint64_t columns = uint64_t{order.valueHeads} * order.headDimension;
          const uint64_t column = index % columns;
          const uint32_t head = uint32_t(column / order.headDimension);
          const uint32_t perKey = order.valueHeads / order.keyHeads;
          const uint32_t tiled = (head % perKey) * order.keyHeads + head / perKey;
          target = index / columns * columns + uint64_t{tiled} * order.headDimension + column % order.headDimension;
        }
        if (bf16) std::memcpy(out + target * outputWidth, input + at, 2);
        else std::memcpy(out + target * outputWidth, &value, 4);
      }
    }
    offset += size;
  }
}
} // namespace

ops::ProjectionReplacement sliceDecoderLoraReplacement(const ops::ProjectionReplacement &source,
                                                         uint32_t firstColumn, uint32_t columns) {
  ops::ProjectionReplacement result;
  const uint64_t end = uint64_t{firstColumn} + columns;
  for (const auto &slice : source.slices) {
    const uint64_t begin = std::max<uint64_t>(slice.column, firstColumn);
    const uint64_t limit = std::min<uint64_t>(uint64_t{slice.column} + slice.rows, end);
    if (begin >= limit) continue;
    const uint64_t rowBytes = uint64_t{slice.inputs} * (slice.float32 ? 4 : 2);
    const uint64_t skip = begin - slice.column, count = limit - begin;
    ops::ProjectionReplacement::Slice part;
    part.column = static_cast<uint32_t>(begin - firstColumn);
    part.rows = static_cast<uint32_t>(count);
    part.inputs = slice.inputs;
    part.float32 = slice.float32;
    part.weight = slice.weight.view(skip * rowBytes, count * rowBytes);
    if (slice.bias) part.bias = slice.bias.view(skip * sizeof(float), count * sizeof(float));
    result.slices.push_back(std::move(part));
  }
  return result;
}

DecoderLoraModulesPlan planDecoderLoraModules(const SafetensorsCheckpoint &checkpoint,
                                               std::span<const std::string> modulesToSave,
                                               const DecoderLoraResolver &resolver) {
  DecoderLoraModulesPlan plan;
  plan.checkpoint_ = &checkpoint;
  std::map<std::string, size_t, std::less<>> byModule;
  for (const std::string &name : checkpoint.names("")) {
    std::string_view stem(name);
    bool bias;
    if (stem.ends_with(".weight")) { stem.remove_suffix(7); bias = false; }
    else if (stem.ends_with(".bias")) { stem.remove_suffix(5); bias = true; }
    else continue;
    for (const auto suffix : {std::string_view(".modules_to_save.default"), std::string_view(".modules_to_save")})
      if (stem.ends_with(suffix)) { stem.remove_suffix(suffix.size()); break; }
    if (stem.starts_with("base_model.model.")) stem.remove_prefix(sizeof("base_model.model.") - 1);
    if (!selected(stem, modulesToSave)) continue;
    const auto target = resolver(stem);
    if (!target) {
      // Head and embeddings are owned by SavedLoraModules, not this helper.
      if (stem.find("layers.") != std::string_view::npos)
        throw WeightStoreError("Unsupported saved decoder module: " + std::string(stem));
      continue;
    }
    if (!target->rows || !target->inputs)
      throw WeightStoreError("Saved decoder module does not exist in this layer: " + std::string(stem));
    const auto [it, inserted] = byModule.try_emplace(std::string(stem), plan.entries_.size());
    if (inserted) plan.entries_.push_back({std::string(stem), *target});
    auto &entry = plan.entries_[it->second];
    const SourceTensor *&slot = bias ? entry.bias : entry.weight;
    if (slot) throw WeightStoreError("Duplicate saved decoder module tensor: " + name);
    slot = &checkpoint.require(name);
    validate(*slot, bias ? std::vector<uint64_t>{target->rows}
                         : std::vector<uint64_t>{target->rows, target->inputs}, name);
    plan.names_.insert(name);
  }
  for (size_t i = 0; i < plan.entries_.size(); ++i) {
    const auto &entry = plan.entries_[i];
    if (!entry.weight) throw WeightStoreError("Saved decoder module is missing its weight: " + entry.module);
    for (size_t j = 0; j < i; ++j) {
      const auto &other = plan.entries_[j];
      if (entry.target.layer == other.target.layer && entry.target.projection == other.target.projection &&
          uint64_t{entry.target.column} < uint64_t{other.target.column} + other.target.rows &&
          uint64_t{other.target.column} < uint64_t{entry.target.column} + entry.target.rows)
        throw WeightStoreError("Overlapping saved decoder modules: " + other.module + " and " + entry.module);
    }
    addBytes(plan.bytes_, packedBytes(*entry.weight, product(entry.target.rows, entry.target.inputs), false));
    if (entry.bias) addBytes(plan.bytes_, packedBytes(*entry.bias, entry.target.rows, true));
  }
  return plan;
}

std::vector<PreparedDecoderLoraModule> DecoderLoraModulesPlan::prepare(const LoraPackingDevice &device,
                                                                       const DecoderLoraOrder &order) const {
  std::vector<PreparedDecoderLoraModule> result;
  if (!bytes_) return result;
  checkpoint_->checkUnchanged();
  const auto storage = device.allocate(bytes_, "saved decoder lora modules");
  uint64_t offset = 0;
  for (const auto &entry : entries_) {
    auto it = std::find_if(result.begin(), result.end(), [&](const auto &module) {
      return module.layer == entry.target.layer && module.projection == entry.target.projection;
    });
    if (it == result.end()) {
      result.push_back({entry.target.layer, entry.target.projection, {}});
      it = result.end() - 1;
    }
    ops::ProjectionReplacement::Slice slice;
    slice.column = entry.target.column;
    slice.rows = entry.target.rows;
    slice.inputs = entry.target.inputs;
    slice.float32 = entry.weight->dtype != "BF16";
    const uint64_t weightBytes = packedBytes(*entry.weight, product(slice.rows, slice.inputs), false);
    slice.weight = storage.view(offset, weightBytes);
    const DecoderLoraInputOrder permutation = order ? order(entry.target) : DecoderLoraInputOrder{};
    if (permutation.keyHeads && (!permutation.valueHeads || !permutation.headDimension ||
        permutation.valueHeads % permutation.keyHeads ||
        uint64_t{permutation.valueHeads} * permutation.headDimension != slice.inputs))
      throw WeightStoreError("Invalid saved decoder module input head order: " + entry.module);
    writeTensor(*entry.weight, slice.weight.contents(), false, permutation);
    offset += aligned(weightBytes);
    if (entry.bias) {
      const uint64_t biasBytes = packedBytes(*entry.bias, slice.rows, true);
      slice.bias = storage.view(offset, biasBytes);
      writeTensor(*entry.bias, slice.bias.contents(), true);
      offset += aligned(biasBytes);
    }
    it->replacement.slices.push_back(std::move(slice));
  }
  checkpoint_->checkUnchanged();
  return result;
}
} // namespace splash::model
