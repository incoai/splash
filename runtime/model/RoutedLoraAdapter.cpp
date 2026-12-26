#include "model/RoutedLoraAdapter.hpp"
#include "model/LoraAdapter.hpp"

#include "model/ModelDescriptor.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"
#include "ops/Lora.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <tuple>

namespace splash::model {
namespace {
constexpr uint32_t kAll = UINT32_MAX;
constexpr std::string_view kA = ".lora_A.weight", kB = ".lora_B.weight";

uint64_t product(uint64_t a, uint64_t b) {
  if (b && a > UINT64_MAX / b) throw WeightStoreError("Routed LoRA tensor size overflows");
  return a * b;
}
uint64_t add(uint64_t a, uint64_t b) {
  if (a > UINT64_MAX - b) throw WeightStoreError("Routed LoRA buffer size overflows");
  return a + b;
}
uint64_t aligned(uint64_t bytes) { return add(bytes, 63) & ~uint64_t{63}; }
bool suffix(std::string_view text, std::string_view key) {
  return text == key || (text.size() > key.size() && text.ends_with(key) && text[text.size() - key.size() - 1] == '.');
}
// gate_up is a single factor pair whose output rows concatenate gate and up.
std::optional<uint32_t> projection(std::string_view s) {
  if (s == "gate_proj") return 0;
  if (s == "up_proj") return 1;
  if (s == "down_proj") return 2;
  if (s == "gate_up_proj") return 3;
  return std::nullopt;
}
struct Pair {
  std::string name;
  const SourceTensor *a = nullptr, *b = nullptr, *bias = nullptr, *magnitude = nullptr;
  uint32_t layer = 0, expert = kAll, projection = 0, rank = 0;
  float scale = 0;
  bool floatA = false, floatB = false;
};
struct Part {
  Pair pair;
  uint32_t expert = 0, projection = 0, input = 0, output = 0, rowStart = 0;
  uint64_t aOffset = 0, bOffset = 0, biasOffset = 0, ratioOffset = 0;
};
struct LayerPlan {
  uint32_t experts = 0;
  uint64_t weightsBytes = 0;
  std::vector<uint8_t> occupied;
  std::vector<Part> parts;
};

bool validFloat(const SourceTensor &t) { return t.dtype == "F32" || t.dtype == "F16" || t.dtype == "BF16"; }
template<class F> void readValues(const SourceTensor &t, uint64_t start, uint64_t count, F consume) {
  std::array<uint8_t, 16384> bytes;
  const uint64_t width = t.dtype == "F32" ? 4 : 2;
  while (count) {
    const uint64_t n = std::min<uint64_t>(count, bytes.size() / width);
    t.read(product(start, width), std::span<uint8_t>(bytes.data(), n * width));
    for (uint64_t i = 0; i < n; ++i) {
      float value;
      if (width == 4) std::memcpy(&value, bytes.data() + 4 * i, 4);
      else {
        uint16_t bits;
        std::memcpy(&bits, bytes.data() + 2 * i, 2);
        value = t.dtype == "F16" ? float(std::bit_cast<_Float16>(bits)) : std::bit_cast<float>(uint32_t(bits) << 16);
      }
      if (!std::isfinite(value)) throw WeightStoreError("Routed LoRA tensor contains a non-finite value");
      consume(value);
    }
    start += n;
    count -= n;
  }
}
uint16_t bf16(float value) {
  if (!std::isfinite(value)) throw WeightStoreError("Routed LoRA scaled value overflowed");
  uint32_t bits = std::bit_cast<uint32_t>(value);
  uint32_t rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
  if ((rounded & 0x7fffu) >= 0x7f80u) return uint16_t(((bits >> 16) & 0x8000u) | 0x7f7fu);
  return uint16_t(rounded);
}
} // namespace

struct RoutedLoraPlan::Impl {
  const SafetensorsCheckpoint *checkpoint;
  std::set<std::string, std::less<>> names;
  std::vector<LayerPlan> layers;
  uint64_t bytes = 0;
};

RoutedLoraPlan planRoutedLora(const SafetensorsCheckpoint &checkpoint, const LoraAdapterLayout &layout,
                              std::span<const RoutedLoraShape> shapes, std::span<const std::string> targets) {
  auto plan = std::make_shared<RoutedLoraPlan::Impl>();
  plan->checkpoint = &checkpoint;
  plan->layers.resize(shapes.size());
  for (const auto &target : targets) {
    auto dot = target.rfind('.');
    if (dot == std::string::npos || !projection(std::string_view(target).substr(dot + 1)) ||
        !std::string_view(target).substr(0, dot).ends_with("mlp.experts"))
      throw WeightStoreError("Unsupported routed LoRA target parameter: " + target);
  }
  std::map<std::tuple<uint32_t, uint32_t, uint32_t>, Pair> pairs;
  std::optional<std::string_view> layerPrefix;
  bool mixedPrefixes = false;
  for (const std::string &text : checkpoint.names("")) {
    std::string_view name(text);
    constexpr std::string_view kBias = ".lora_B.bias", kMagnitude = ".lora_magnitude_vector", kMagnitudeWeight = ".lora_magnitude_vector.weight";
    const bool isA = name.ends_with(kA), isBias = name.ends_with(kBias);
    const bool isMagnitude = name.ends_with(kMagnitude) || name.ends_with(kMagnitudeWeight);
    if (!isA && !isBias && !isMagnitude && !name.ends_with(kB)) continue;
    const size_t ending = isBias ? kBias.size() : name.ends_with(kMagnitudeWeight) ? kMagnitudeWeight.size() :
                          isMagnitude ? kMagnitude.size() : kA.size();
    std::string_view stem = name.substr(0, name.size() - ending);
    if (stem.starts_with("base_model.model.")) stem.remove_prefix(sizeof("base_model.model.") - 1);
    const std::string peftName(stem);
    if (stem.starts_with("model.language_model.")) stem.remove_prefix(sizeof("model.language_model.") - 1);
    else if (stem.starts_with("model.")) stem.remove_prefix(sizeof("model.") - 1);
    if (!stem.starts_with("layers.")) continue;
    const std::string_view prefix = peftName.starts_with("model.language_model.") ? "model.language_model." :
                                    peftName.starts_with("model.") ? "model." : "";
    if (layerPrefix && *layerPrefix != prefix) mixedPrefixes = true;
    layerPrefix = prefix;
    size_t dot = stem.find('.', 7);
    if (dot == std::string_view::npos) continue;
    uint32_t layer = 0;
    auto parsed = std::from_chars(stem.data() + 7, stem.data() + dot, layer);
    if (parsed.ec != std::errc{} || parsed.ptr != stem.data() + dot) continue;
    stem.remove_prefix(dot + 1);
    if (stem != "mlp.experts" && !stem.starts_with("mlp.experts.")) continue;
    stem.remove_prefix(sizeof("mlp.experts") - 1);
    uint32_t expert = kAll;
    std::optional<uint32_t> proj;
    if (!stem.empty()) {
      stem.remove_prefix(1);
      size_t next = stem.find('.');
      if (next != std::string_view::npos) {
        auto id = std::from_chars(stem.data(), stem.data() + next, expert);
        if (id.ec != std::errc{} || id.ptr != stem.data() + next || expert == kAll) continue;
        stem.remove_prefix(next + 1);
      }
      proj = projection(stem);
      if (!proj) continue;
    } else {
      // Parent-wrapped parameters have no projection name in the saved key.
      // Use both factor shapes to distinguish candidates, never target order.
      if (layer >= shapes.size()) throw WeightStoreError("Routed LoRA layer does not exist: " + text);
      const auto *a = checkpoint.find(std::string(name.substr(0, name.size() - ending)) + std::string(kA));
      const auto *b = checkpoint.find(std::string(name.substr(0, name.size() - ending)) + std::string(kB));
      const auto shape = shapes[layer];
      for (const auto &target : targets) {
        const size_t pos = target.rfind('.');
        const std::string candidate = peftName + "." + target.substr(pos + 1);
        if (!suffix(candidate, target)) continue;
        const uint32_t p = *projection(std::string_view(target).substr(pos + 1));
        if (a && b && !a->shape.empty()) {
          const uint64_t in = p == 2 ? shape.intermediate : shape.hidden;
          const uint64_t rows = (p == 2 ? shape.hidden : shape.intermediate) * (p == 3 ? 2u : 1u);
          if (!shape.experts || a->shape.back() != in) continue;
          const uint64_t er = a->shape.size() == 3 && a->shape[0] == shape.experts ? a->shape[1] * shape.experts :
                              a->shape.size() == 2 ? a->shape[0] : 0;
          if (!er || er % shape.experts) continue;
          const uint64_t r = er / shape.experts;
          if (b->shape != std::vector<uint64_t>{shape.experts, rows, r} &&
              b->shape != std::vector<uint64_t>{rows, er}) continue;
        }
        if (proj && *proj != p) throw WeightStoreError("Ambiguous routed LoRA parameter factors: " + text);
        proj = p;
      }
      if (!proj) throw WeightStoreError("Routed LoRA factors need an unambiguous target_parameters entry: " + text);
    }
    if (layer >= shapes.size() || !shapes[layer].experts || !shapes[layer].hidden || !shapes[layer].intermediate ||
        (expert != kAll && expert >= shapes[layer].experts))
      throw WeightStoreError("Routed LoRA module does not identify a model expert: " + text);
    const std::string resolvedName = peftName.ends_with("mlp.experts")
        ? peftName + "." + std::string(*proj == 0 ? "gate_proj" : *proj == 1 ? "up_proj" : *proj == 2 ? "down_proj" : "gate_up_proj")
        : peftName;
    auto rankPattern = layout.rankFor(resolvedName);
    auto alpha = layout.alphaFor(resolvedName);
    if (resolvedName != peftName) {
      if (!rankPattern) rankPattern = layout.rankFor(peftName);
      if (!alpha) alpha = layout.alphaFor(peftName);
    }
    const uint32_t rank = rankPattern.value_or(layout.rank);
    if (!rank || rank > LoraAdapterLayout::kMaximumRank) throw WeightStoreError("Invalid routed LoRA rank: " + text);
    float scale = rank == layout.rank && !alpha ? layout.scale : float(alpha.value_or(layout.alpha) / (layout.rsLora ? std::sqrt(double(rank)) : double(rank)));
    if (!std::isfinite(scale) || scale <= 0) throw WeightStoreError("Invalid routed LoRA scale: " + text);
    auto &pair = pairs[{layer, expert, *proj}];
    if (pair.name.empty()) {
      if (peftName.size() > 256) throw WeightStoreError("Routed LoRA factor module name is too long");
      bool selectedParameter = false;
      for (const auto &target : targets)
        if (suffix(resolvedName, target)) selectedParameter = true;
      // Packed tensors have the same parent whether the saved key names the projection or not.
      const auto parent = std::string_view(resolvedName).substr(0, resolvedName.rfind('.'));
      if (layout.excludesModule(resolvedName) || (expert == kAll && layout.excludesModule(parent)) ||
          (!selectedParameter && (expert == kAll || !layout.selectsModule(peftName))))
        throw WeightStoreError("Routed LoRA factor is not selected by target_parameters or target_modules: " + peftName);
    }
    if (!pair.name.empty() && pair.name != peftName) throw WeightStoreError("Mismatched routed LoRA factor names: " + text);
    if (isBias && (!layout.loraBias || expert == kAll))
      throw WeightStoreError("Routed B bias requires an indexed expert and lora_bias: " + text);
    if (isMagnitude && (!layout.useDora || expert == kAll))
      throw WeightStoreError("Routed DoRA requires an indexed expert and use_dora: " + text);
    auto &slot = isBias ? pair.bias : isMagnitude ? pair.magnitude : isA ? pair.a : pair.b;
    if (slot) throw WeightStoreError("Duplicate routed LoRA factor: " + text);
    slot = &checkpoint.require(text);
    pair.name = peftName; pair.layer = layer; pair.expert = expert; pair.projection = *proj; pair.rank = rank; pair.scale = scale;
    plan->names.insert(text);
  }
  for (const auto &target : targets) {
    std::string_view qualified(target);
    if (qualified.starts_with("base_model.model.")) qualified.remove_prefix(sizeof("base_model.model.") - 1);
    const auto dot = qualified.rfind('.');
    const auto leaf = qualified.substr(dot + 1);
    const auto selector = qualified.substr(0, dot);
    const uint32_t proj = *projection(leaf);
    bool selected = false;
    // A suffix selects each matching packed parent, not one projection
    // somewhere in the checkpoint. Indexed modules are independent.
    for (const auto &[key, pair] : pairs) {
      if (pair.expert != kAll) continue;
      std::string_view parent = pair.name;
      if (!parent.ends_with("mlp.experts")) parent = parent.substr(0, parent.rfind('.'));
      if (!suffix(parent, selector)) continue;
      selected = true;
      if (layout.excludesModule(parent) || layout.excludesModule(std::string(parent) + "." + std::string(leaf))) continue;
      if (!pairs.contains({pair.layer, kAll, proj}))
        throw WeightStoreError("Missing routed LoRA factors for target parameter: " + target +
                               " in layer " + std::to_string(pair.layer));
    }
    if (selected) continue;
    // Only an entirely omitted parent needs a reconstructed path. Evaluate
    // shorthand layer selectors in the same namespace as the saved factors.
    if (selector.starts_with("model.layers.") || selector.starts_with("model.language_model.layers.") ||
        selector.starts_with("layers.")) {
      const auto excluded = [&](std::string_view path) {
        return layout.excludesModule(path) || layout.excludesModule(path.substr(0, path.rfind('.')));
      };
      if (!selector.starts_with("layers.")) {
        if (excluded(qualified)) continue;
      } else if (layerPrefix && !mixedPrefixes) {
        if (excluded(std::string(*layerPrefix).append(qualified))) continue;
      } else {
        // No unique layer namespace: omission is safe only if every possible
        // expansion excludes this target. A regex on the shorthand is not enough.
        if (excluded(qualified) && excluded(std::string("model.").append(qualified)) &&
            excluded(std::string("model.language_model.").append(qualified))) continue;
      }
    }
    throw WeightStoreError("Missing routed LoRA factors for target parameter: " + target);
  }
  for (auto &[key, p] : pairs) {
    if (!p.a || !p.b) throw WeightStoreError("Missing routed LoRA factor for " + p.name);
    p.floatA = p.a->dtype != "BF16";
    p.floatB = p.b->dtype != "BF16" || p.scale != 1.0f;
    if (layout.loraBias && !p.bias) throw WeightStoreError("Missing routed LoRA B bias for " + p.name);
    if (layout.useDora && !p.magnitude) throw WeightStoreError("Missing routed DoRA magnitude for " + p.name);
    const auto shape = shapes[p.layer];
    uint32_t in = p.projection == 2 ? shape.intermediate : shape.hidden;
    uint32_t out = p.projection == 2 ? shape.hidden : shape.intermediate;
    uint64_t rows = product(out, p.projection == 3 ? 2 : 1);
    uint64_t er = product(shape.experts, p.rank);
    bool indexed = p.expert != kAll;
    bool aOk = indexed ? p.a->shape == std::vector<uint64_t>{p.rank, in}
                       : p.a->shape == std::vector<uint64_t>{shape.experts, p.rank, in} || p.a->shape == std::vector<uint64_t>{er, in};
    bool bOk = indexed ? p.b->shape == std::vector<uint64_t>{rows, p.rank}
                       : p.b->shape == std::vector<uint64_t>{shape.experts, rows, p.rank} || p.b->shape == std::vector<uint64_t>{rows, er};
    if (!validFloat(*p.a) || !validFloat(*p.b) || !aOk || !bOk ||
        (p.bias && (!validFloat(*p.bias) || p.bias->shape != std::vector<uint64_t>{rows})) ||
        (p.magnitude && (!validFloat(*p.magnitude) || p.magnitude->shape != std::vector<uint64_t>{rows})))
      throw WeightStoreError("Routed LoRA factor shape or dtype does not match " + p.name);
    LayerPlan &layer = plan->layers[p.layer];
    layer.experts = shape.experts;
    if (layer.occupied.empty()) layer.occupied.resize(shape.experts);
    uint32_t first = indexed ? p.expert : 0, end = indexed ? p.expert + 1 : shape.experts;
    for (uint32_t e = first; e < end; ++e) {
      layer.weightsBytes = add(layer.weightsBytes, 3) & ~uint64_t{3};
      const uint64_t aOffset = layer.weightsBytes;
      layer.weightsBytes = add(layer.weightsBytes, product(product(p.rank, in), p.floatA ? 4 : 2));
      for (uint32_t half = 0; half < (p.projection == 3 ? 2u : 1u); ++half) {
        uint32_t pr = p.projection == 3 ? half : p.projection;
        const uint8_t bit = uint8_t(1u << pr);
        if (layer.occupied[e] & bit) throw WeightStoreError("Overlapping routed LoRA updates for " + p.name);
        layer.occupied[e] |= bit;
        Part part{p, e, pr, in, out, half * out};
        part.aOffset = aOffset;
        layer.weightsBytes = add(layer.weightsBytes, 3) & ~uint64_t{3};
        part.bOffset = layer.weightsBytes;
        layer.weightsBytes = add(layer.weightsBytes, product(product(out, p.rank), p.floatB ? 4 : 2));
        if (p.bias) {
          layer.weightsBytes = add(layer.weightsBytes, 3) & ~uint64_t{3};
          part.biasOffset = layer.weightsBytes;
          layer.weightsBytes = add(layer.weightsBytes, product(out, sizeof(float)));
        }
        if (p.magnitude) {
          layer.weightsBytes = add(layer.weightsBytes, 3) & ~uint64_t{3};
          part.ratioOffset = layer.weightsBytes;
          layer.weightsBytes = add(layer.weightsBytes, product(out, sizeof(float)));
        }
        layer.parts.push_back(std::move(part));
      }
    }
  }
  for (const LayerPlan &layer : plan->layers) if (!layer.parts.empty())
    plan->bytes = add(plan->bytes, add(aligned(layer.weightsBytes),
                                      aligned(product(product(3, layer.experts), sizeof(ops::RoutedLoraEntry)))));
  checkpoint.checkUnchanged();
  return RoutedLoraPlan(std::move(plan));
}

const std::set<std::string, std::less<>> &RoutedLoraPlan::claimedTensorNames() const noexcept { return impl_->names; }
uint64_t RoutedLoraPlan::bytes() const noexcept { return impl_->bytes; }

std::vector<ops::RoutedLoraLayer> RoutedLoraPlan::geometry() const {
  // The startup arena must match the active rank after zero-factor elision.
  // Use the packer's exact selection without constructing any weight buffers.
  std::vector<ops::RoutedLoraLayer> result(impl_->layers.size());
  uint64_t offset = 0;
  for (uint32_t i = 0; i < result.size(); ++i) result[i] = packLayerInto(i, {}, offset);
  impl_->checkpoint->checkUnchanged();
  return result;
}

ops::RoutedLoraLayer RoutedLoraPlan::packLayerInto(uint32_t layerIndex, const metal::MetalBuffer &buffer,
                                                   uint64_t &offset) const {
  const LayerPlan &layer = impl_->layers[layerIndex];
  if (layer.parts.empty()) return {};
  ops::RoutedLoraLayer result;
  uint8_t *weights = nullptr;
  ops::RoutedLoraEntry *entries = nullptr;
  if (buffer) {
    result.weights = buffer.view(offset, layer.weightsBytes);
    offset += aligned(layer.weightsBytes);
    const uint64_t entryBytes = product(product(3, layer.experts), sizeof(ops::RoutedLoraEntry));
    result.entries = buffer.view(offset, entryBytes);
    offset += aligned(entryBytes);
    weights = static_cast<uint8_t *>(result.weights.contents());
    entries = static_cast<ops::RoutedLoraEntry *>(result.entries.contents());
    std::memset(weights, 0, result.weights.sizeBytes());
    std::memset(entries, 0, result.entries.sizeBytes());
  }
  bool nonzeroA = false; // The two halves of gate_up share A.
  std::vector<uint8_t> flatActivity;
  for (size_t index = 0; index < layer.parts.size(); ++index) {
    const Part &part = layer.parts[index];
    const Pair &p = part.pair;
    const auto store = [weights](uint64_t offset, uint64_t i, float value, bool f32) {
      if (!std::isfinite(value)) throw WeightStoreError("Routed LoRA scaled value overflowed");
      if (weights) {
        if (f32) reinterpret_cast<float *>(weights + offset)[i] = value;
        else reinterpret_cast<uint16_t *>(weights + offset)[i] = bf16(value);
      }
      // Only unscaled BF16 sources are stored as BF16; all other factors use F32.
      return value != 0.0f;
    };
    const uint64_t expert = p.expert == kAll ? part.expert : 0;
    if (!part.rowStart) {
      nonzeroA = false;
      const uint64_t aCount = uint64_t(p.rank) * part.input;
      uint64_t i = 0;
      readValues(*p.a, expert * aCount, aCount, [&](float v) {
        nonzeroA |= store(part.aOffset, i++, v, p.floatA);
      });
    }
    const uint64_t rows = uint64_t(part.output) * (p.projection == 3 ? 2 : 1);
    const bool flat = p.expert == kAll && p.b->shape.size() == 2;
    bool nonzeroB = false;
    if (flat) {
      // The flat PEFT B is [row, expert, rank]. Read it once in file order
      // and scatter straight into the expert-major views. A pair's parts
      // were appended consecutively, one or two projections per expert.
      if (!part.expert && !part.rowStart) {
        const uint32_t projections = p.projection == 3 ? 2 : 1;
        flatActivity.assign(layer.experts * projections, 0);
        uint64_t at = 0;
        readValues(*p.b, 0, rows * layer.experts * p.rank, [&](float value) {
          const uint64_t group = at / p.rank, row = group / layer.experts;
          const auto slot = (group % layer.experts) * projections + row / part.output;
          const auto &destination = layer.parts[index + slot];
          flatActivity[slot] |= store(destination.bOffset, (row % part.output) * p.rank + at % p.rank,
                                      value * p.scale, p.floatB);
          ++at;
        });
      }
      nonzeroB = flatActivity[part.expert * (p.projection == 3 ? 2 : 1) + part.rowStart / part.output];
    } else {
      uint64_t dest = 0;
      readValues(*p.b, (expert * rows + part.rowStart) * p.rank, uint64_t(part.output) * p.rank,
                 [&](float v) { nonzeroB |= store(part.bOffset, dest++, v * p.scale, p.floatB); });
    }
    bool nonzeroBias = false;
    if (p.bias) {
      uint32_t row = 0;
      readValues(*p.bias, part.rowStart, part.output, [&](float v) {
        nonzeroBias |= store(part.biasOffset, row++, v * p.scale, true);
      });
    }
    if (weights && p.magnitude) {
      auto *dst = reinterpret_cast<float *>(weights + part.ratioOffset);
      uint32_t row = 0;
      readValues(*p.magnitude, part.rowStart, part.output, [&](float v) { dst[row++] = v; });
    }
    if ((nonzeroA && nonzeroB) || nonzeroBias || p.magnitude) {
      result.projectionMask |= 1u << part.projection;
      result.maxRank = std::max(result.maxRank, p.rank);
      if (!entries) continue;
      auto &entry = entries[uint64_t(part.projection) * layer.experts + part.expert];
      entry.aOffset = part.aOffset; entry.bOffset = part.bOffset; entry.biasOffset = part.biasOffset;
      entry.ratioOffset = part.ratioOffset; entry.rank = p.rank;
      entry.inputSize = part.input; entry.outputSize = part.output;
      entry.floatFactors = (p.floatA ? 1u : 0u) | (p.floatB ? 2u : 0u);
    }
  }
  return result;
}
std::vector<ops::RoutedLoraLayer> RoutedLoraPlan::pack(metal::MetalBackend &backend) const {
  const LoraPackingDevice device{[&](uint64_t size, const char *label) {
    return backend.allocateBuffer(size, metal::BufferStorage::Shared, label);
  }, {}};
  return pack(device);
}
std::vector<ops::RoutedLoraLayer> RoutedLoraPlan::pack(const LoraPackingDevice &device,
                                                        std::span<const LoraLayerTargets> targets) const {
  impl_->checkpoint->checkUnchanged();
  std::vector<ops::RoutedLoraLayer> result;
  result.reserve(impl_->layers.size());
  if (!impl_->bytes) {
    result.resize(impl_->layers.size());
    return result;
  }
  auto buffer = device.allocate(impl_->bytes, "routed lora");
  uint64_t offset = 0;
  for (uint32_t i = 0; i < impl_->layers.size(); ++i) result.push_back(packLayerInto(i, buffer, offset));
  metal::CommandGraph dora;
  std::vector<metal::MetalBuffer> ratios;
  for (uint32_t i = 0; i < impl_->layers.size(); ++i) {
    const auto &layer = impl_->layers[i];
    for (const auto &part : layer.parts) {
      if (!part.pair.magnitude) continue;
      if (i >= targets.size() || !targets[i].moe || targets[i].moe->stream ||
          targets[i].moe->slots != layer.experts)
        throw WeightStoreError("Routed DoRA requires all base experts resident: " + part.pair.name);
      const auto &moe = *targets[i].moe;
      const auto &geometry = part.projection == 0 ? moe.gate.routed : part.projection == 1 ? moe.up.routed : moe.down.routed;
      if (geometry.isTrellis()) throw WeightStoreError("Routed DoRA does not support trellis experts: " + part.pair.name);
      if (geometry.outputSize != uint64_t(part.output) * layer.experts || geometry.inputSize != part.input)
        throw WeightStoreError("Resident expert geometry does not match routed DoRA: " + part.pair.name);
      if (device.geometryOnly) continue;
      const auto *scales = static_cast<const float *>(moe.expertScales.contents());
      if (!scales) throw WeightStoreError("Routed DoRA requires accessible resident expert scales: " + part.pair.name);
      const float baseScale = scales[uint64_t(part.projection) * layer.experts + part.expert];
      if (!std::isfinite(baseScale)) throw WeightStoreError("Invalid resident expert scale: " + part.pair.name);
      auto base = part.projection == 0 ? moe.gate.routed : part.projection == 1 ? moe.up.routed : moe.down.routed;
      const auto expertView = [&](const metal::MetalBuffer &plane) {
        if (!plane) return metal::MetalBuffer{};
        if (plane.sizeBytes() % layer.experts) throw WeightStoreError("Invalid resident expert plane extent");
        const uint64_t size = plane.sizeBytes() / layer.experts;
        return plane.view(uint64_t(part.expert) * size, size);
      };
      base.outputSize = part.output;
      base.plane0 = expertView(base.plane0);
      base.plane1 = expertView(base.plane1);
      base.meta = expertView(base.meta);
      auto weights = result[i].weights;
      const auto a = weights.view(part.aOffset, uint64_t(part.pair.rank) * part.input * (part.pair.floatA ? 4 : 2));
      const auto b = weights.view(part.bOffset, uint64_t(part.pair.rank) * part.output * (part.pair.floatB ? 4 : 2));
      const auto ratio = weights.view(part.ratioOffset, uint64_t(part.output) * sizeof(float));
      ops::lora::addDoraRatios(dora, base, a, b, ratio, ratio, part.pair.rank, 0, {}, baseScale,
                               (part.pair.floatA ? 1u : 0u) | (part.pair.floatB ? 2u : 0u));
      ratios.push_back(ratio);
    }
  }
  if (!dora.empty()) {
    if (!device.finishDora) throw WeightStoreError("Routed DoRA requires GPU normalization");
    device.finishDora(std::move(dora));
    for (const auto &ratio : ratios) {
      const auto *values = static_cast<const float *>(ratio.contents());
      for (uint64_t i = 0; i < ratio.sizeBytes() / sizeof(float); ++i)
        if (!std::isfinite(values[i])) throw WeightStoreError("Invalid routed DoRA normalization");
    }
  }
  impl_->checkpoint->checkUnchanged();
  return result;
}
} // namespace splash::model
