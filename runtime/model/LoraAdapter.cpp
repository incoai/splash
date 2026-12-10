#include "LoraAdapter.hpp"

#include "model/Bfloat16.hpp"
#include "model/GgufFile.hpp"
#include "model/WeightStore.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace splash::model {
namespace {

std::vector<uint16_t> readBfloat16(const WeightSource &source, const GgufTensor &tensor, uint64_t elements) {
  const uint64_t width =
      tensor.type == ggml::kF32 ? 4 : (tensor.type == ggml::kF16 || tensor.type == ggml::kBF16) ? 2 : 0;
  if (!width) throw LoraError("LoRA tensor " + tensor.name + " is not F16, BF16 or F32");
  if (tensor.bytes % width || tensor.bytes / width != elements)
    throw LoraError("LoRA tensor " + tensor.name + " has unexpected byte size");
  std::vector<uint8_t> raw(tensor.bytes);
  source.readData(tensor.offset, raw);
  std::vector<uint16_t> values(elements);
  for (uint64_t i = 0; i < elements; ++i) {
    float value = 0.0F;
    if (tensor.type == ggml::kF32) {
      std::memcpy(&value, raw.data() + i * 4, 4);
    } else {
      uint16_t bits;
      std::memcpy(&bits, raw.data() + i * 2, 2);
      value = tensor.type == ggml::kF16 ? static_cast<float>(std::bit_cast<__fp16>(bits)) : widenBfloat16(bits);
    }
    if (!std::isfinite(value)) throw LoraError("LoRA tensor " + tensor.name + " holds a non-finite value");
    values[i] = roundBfloat16(value);
    if (!std::isfinite(widenBfloat16(values[i]))) throw LoraError("LoRA tensor " + tensor.name + " overflows BF16");
  }
  return values;
}

} // namespace

LoraAdapter LoraAdapter::load(const std::filesystem::path &path) {
  OpenGguf open(std::vector<std::filesystem::path>{path});
  const GgufFile &file = open.file();
  if (file.metadata().stringValue("adapter.type") != "lora")
    throw LoraError(path.string() + " is not a LoRA adapter GGUF");
  std::optional<double> alpha = file.metadata().floatValue("adapter.lora.alpha");
  if (!alpha) {
    if (const auto integer = file.metadata().unsignedValue("adapter.lora.alpha")) {
      if (static_cast<int64_t>(*integer) < 0)
        throw LoraError(path.string() + " names a negative or out-of-range integer adapter.lora.alpha");
      alpha = static_cast<double>(*integer);
    }
  }
  if (!alpha || !std::isfinite(*alpha) || !std::isfinite(static_cast<float>(*alpha)))
    throw LoraError(path.string() + " names no finite adapter.lora.alpha");
  LoraAdapter adapter;
  adapter.path_ = path;
  adapter.alpha_ = static_cast<float>(*alpha);
  std::map<std::string, std::array<const GgufTensor *, 2>, std::less<>> halves;
  for (const GgufTensor &tensor : file.tensors()) {
    const bool isA = tensor.name.ends_with(".lora_a"), isB = tensor.name.ends_with(".lora_b");
    if (!isA && !isB) {
      adapter.skipped_.push_back(
          {tensor.name, tensor.dims.size() == 1 ? "1-D tensor"
                        : tensor.dims.size() == 3 ? "3-D tensor"
                                                  : "not a LoRA pair"});
      continue;
    }
    const std::string base = tensor.name.substr(0, tensor.name.size() - 7);
    if (base.empty()) throw LoraError("LoRA tensor " + tensor.name + " names no base tensor");
    halves[base][isA ? 0 : 1] = &tensor;
  }
  if (halves.empty()) throw LoraError(path.string() + " holds no LoRA pairs");
  constexpr uint64_t kMaxDim = std::numeric_limits<uint32_t>::max();
  for (const auto &[base, pair] : halves) {
    if (!pair[0] || !pair[1]) throw LoraError("LoRA adapter holds only one half of " + base);
    const GgufTensor &a = *pair[0], &b = *pair[1];
    if (a.dims.size() == 1 && b.dims.size() == 1) {
      adapter.skipped_.push_back({base, "1-D tensor"});
      continue;
    }
    if (a.dims.size() == 3 && b.dims.size() == 3) {
      adapter.skipped_.push_back({base, "3-D routed-expert tensor"});
      continue;
    }
    if (a.dims.size() != 2 || b.dims.size() != 2) throw LoraError("LoRA pair of " + base + " is not two matrices");
    const uint64_t inputs = a.columns(), rank = a.rows(), outputs = b.rows();
    if (b.columns() != rank || !rank || !inputs || !outputs || inputs > kMaxDim || rank > kMaxDim || outputs > kMaxDim)
      throw LoraError("LoRA pair of " + base + " has mismatched ranks");
    const float scale = static_cast<float>(*alpha / static_cast<double>(rank));
    if (!std::isfinite(scale)) throw LoraError("LoRA pair of " + base + " has non-finite scale");
    adapter.index_[base] = adapter.pairs_.size();
    adapter.pairs_.push_back({base, scale, static_cast<uint32_t>(rank), static_cast<uint32_t>(inputs),
                              static_cast<uint32_t>(outputs), readBfloat16(file.source(), a, rank * inputs),
                              readBfloat16(file.source(), b, outputs * rank)});
  }
  return adapter;
}

std::string LoraAdapter::fingerprint() const {
  std::string canonical("lora-v1\0", 8);
  const auto put = [&](auto value) { canonical.append(reinterpret_cast<const char *>(&value), sizeof value); };
  put(std::bit_cast<uint32_t>(alpha_));
  for (const LoraPair &pair : pairs_) {
    canonical.append(pair.tensor).push_back('\0');
    put(pair.rank);
    put(pair.inputs);
    put(pair.outputs);
    put(std::bit_cast<uint32_t>(pair.scale));
    canonical.append(reinterpret_cast<const char *>(pair.a.data()), pair.a.size() * sizeof(uint16_t));
    canonical.append(reinterpret_cast<const char *>(pair.b.data()), pair.b.size() * sizeof(uint16_t));
  }
  return weightDigest(canonical);
}

const LoraPair *LoraAdapter::find(std::string_view tensor) const noexcept {
  const auto it = index_.find(tensor);
  return it == index_.end() ? nullptr : &pairs_[it->second];
}

} // namespace splash::model
