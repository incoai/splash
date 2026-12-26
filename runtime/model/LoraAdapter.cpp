#include "model/LoraAdapter.hpp"
#include "model/DecoderLoraModules.hpp"
#include "ops/Linear.hpp"

#include "Bfloat16.hpp"
#include "metal/abi/Gguf.h"
#include "metal/CommandGraph.hpp"
#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"
#include "ops/Lora.hpp"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

namespace splash::model {
namespace {

// Query and attention gate share a packed slot, followed by key and value.
enum class Module : uint32_t { Query, AttentionGate, Key, Value, IndexerQk, AttentionOutput, Gate, Up, Down, GdnQkv, GdnZ, GdnOut,
                               SharedGate, SharedUp, SharedDown, GdnBeta, GdnAlpha, Router, SharedScalarGate,
                               PleKey, PleValue, FinalHyperDown, FinalHyperUp, MixerHyperDown, MixerHyperUp, FfnHyperDown, FfnHyperUp, LmHead };
constexpr std::string_view kModuleNames[] = {"self_attn.q_proj", "self_attn.gate_proj", "self_attn.k_proj", "self_attn.v_proj",
                                             "self_attn.indexer.index_qk_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                                             "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                                             "linear_attn.out_proj",   "mlp.shared_expert.gate_proj",
                                             "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
                                             "linear_attn.in_proj_b",  "linear_attn.in_proj_a",
                                             "mlp.gate", "mlp.shared_expert_gate", "ple.key_proj", "ple.value_proj",
                                             "hyper_connection_mixer.input_mix_weight_down",
                                             "hyper_connection_mixer.input_mix_weight_up",
                                             "attn_hyper_connection.input_mix_weight_down",
                                             "attn_hyper_connection.input_mix_weight_up",
                                             "mlp_hyper_connection.input_mix_weight_down",
                                             "mlp_hyper_connection.input_mix_weight_up"};
constexpr uint32_t kModuleCount = sizeof(kModuleNames) / sizeof(kModuleNames[0]);
static_assert(kModuleCount == uint32_t(Module::LmHead));
constexpr std::string_view kA = ".lora_A.weight", kB = ".lora_B.weight";
constexpr std::string_view kBias = ".lora_B.bias", kMagnitude = ".lora_magnitude_vector";
constexpr std::string_view kMagnitudeWeight = ".lora_magnitude_vector.weight";
// PEFT saves a module of the model's name "<name>" as "base_model.model.<name>".
constexpr std::string_view kPeftPrefix = "base_model.model.";
constexpr uint64_t kAlignment = 64;

struct ModuleTensors final {
  std::string name;
  const SourceTensor *a = nullptr, *b = nullptr, *bias = nullptr, *magnitude = nullptr;
  // The module's own rank and scale (LoraAdapterLayout).
  uint32_t rank = 0;
  float scale = 0.0f;
};
// By layer and module.
using Modules = std::map<std::pair<uint32_t, uint32_t>, ModuleTensors>;

// Whole steps of the staged tile; the rows past the adapter's own are zeros.
constexpr uint32_t paddedRank(uint32_t rank) {
  return (rank + GGUF_STAGED_STEP - 1) / GGUF_STAGED_STEP * GGUF_STAGED_STEP;
}
uint64_t aligned(uint64_t bytes) { return (bytes + kAlignment - 1) / kAlignment * kAlignment; }

std::string_view moduleName(Module module) {
  const uint32_t index = static_cast<uint32_t>(module);
  return kModuleCount > index ? kModuleNames[index] : "lm_head";
}

// The modules Splash applies, as a refusal names them.
std::string appliedModules() {
  std::string text = "lm_head";
  for (const std::string_view module : kModuleNames) text += ", " + std::string(module);
  return text;
}

// Names as a refusal lists them: a decoder layer's once, its layer as N, A and B as one.
std::string strayNames(const std::vector<std::string> &names) {
  std::map<std::string, std::vector<uint32_t>> grouped;
  for (std::string name : names) {
    for (const std::string_view side : {".lora_A.", ".lora_B."})
      if (const size_t at = name.find(side); at != std::string::npos) name.replace(at, side.size(), ".lora_A|B.");
    const size_t layers = name.rfind("layers.");
    uint32_t layer = 0;
    const char *digits = layers == std::string::npos ? nullptr : name.data() + layers + 7;
    const auto parsed = digits ? std::from_chars(digits, name.data() + name.size(), layer)
                               : std::from_chars_result{nullptr, std::errc::invalid_argument};
    if (digits && (layers == 0 || std::string_view(name).substr(0, layers).ends_with("model.")) &&
        parsed.ec == std::errc{} && parsed.ptr != digits && *parsed.ptr == '.') {
      std::vector<uint32_t> &of = grouped[name.substr(0, layers + 7) + "N" + std::string(parsed.ptr)];
      if (std::find(of.begin(), of.end(), layer) == of.end()) of.push_back(layer);
    } else {
      grouped.try_emplace(name);
    }
  }
  std::string text;
  for (auto &[name, layers] : grouped) {
    text += (text.empty() ? "" : ", ") + name;
    if (layers.empty()) continue;
    std::sort(layers.begin(), layers.end());
    text += " (layers ";
    for (size_t i = 0; i < layers.size();) {
      size_t j = i;
      while (j + 1 < layers.size() && layers[j + 1] == layers[j] + 1) ++j;
      text += (i ? " " : "") + std::to_string(layers[i]) + (j > i ? "-" + std::to_string(layers[j]) : "");
      i = j + 1;
    }
    text += ")";
  }
  return text;
}

// The checkpoint's modules: every tensor is the A or the B of a module of a
// layer, or of the lm_head (incoai/splash#996), of the module's rank (the
// adapter's, or its rank_pattern's), and each module has both. Tensors of no
// such module refuse the adapter, which names each of them.
Modules indexModules(const SafetensorsCheckpoint &checkpoint, const LoraAdapterLayout &layout,
                     const std::set<std::string, std::less<>> &routed,
                     const std::set<std::string, std::less<>> &saved) {
  Modules modules;
  std::vector<std::string> strays;
  for (const std::string &text : checkpoint.names("")) {
    if (routed.contains(text) || saved.contains(text)) continue;
    const std::string_view name = text;
    const auto ending = [&] {
      for (const auto suffix : {kA, kB, kBias, kMagnitude, kMagnitudeWeight})
        if (name.ends_with(suffix)) return suffix;
      return std::string_view{};
    }();
    if (ending.empty()) {
      strays.push_back(text);
      continue;
    }
    const bool isA = ending == kA, isBias = ending == kBias;
    const bool isMagnitude = ending == kMagnitude || ending == kMagnitudeWeight;
    if ((isBias && !layout.loraBias) || (isMagnitude && !layout.useDora))
      throw WeightStoreError("LoRA tensor has no matching variant in the config: " + text);
    const std::string_view stem = name.substr(0, name.size() - ending.size());
    // PEFT wraps the model once. Match complete decoder paths, so neither a
    // vision tower nor a prediction head can supply the text model's weights.
    const std::string peftName(stem.starts_with(kPeftPrefix) ? stem.substr(kPeftPrefix.size()) : stem);
    const bool lmHead = peftName == "lm_head" || peftName == "model.lm_head" ||
                        peftName == "language_model.lm_head" || peftName == "model.language_model.lm_head";
    std::string_view path = peftName;
    if (path.starts_with("model.language_model.")) path.remove_prefix(sizeof("model.language_model.") - 1);
    else if (path.starts_with("model.")) path.remove_prefix(sizeof("model.") - 1);
    const size_t dot = path.starts_with("layers.") ? path.find('.', 7) : std::string_view::npos;
    uint32_t layer = 0;
    Module module = Module::LmHead;
    bool named = lmHead;
    if (path == kModuleNames[uint32_t(Module::FinalHyperDown)]) {
      module = Module::FinalHyperDown;
      named = true;
    } else if (path == kModuleNames[uint32_t(Module::FinalHyperUp)]) {
      module = Module::FinalHyperUp;
      named = true;
    } else if (!lmHead && dot != std::string_view::npos) {
      const auto found = std::find(std::begin(kModuleNames), std::end(kModuleNames), path.substr(dot + 1));
      const auto parsed = std::from_chars(path.data() + 7, path.data() + dot, layer);
      if (found != std::end(kModuleNames) && found != std::begin(kModuleNames) + uint32_t(Module::FinalHyperDown) &&
          found != std::begin(kModuleNames) + uint32_t(Module::FinalHyperUp) &&
          parsed.ec == std::errc{} && parsed.ptr == path.data() + dot) {
        module = static_cast<Module>(found - kModuleNames);
        named = true;
      }
    }
    if (!named) {
      strays.push_back(text);
      continue;
    }
    // The module's rank and alpha, by the name PEFT matched its patterns
    // against: the model's own, past the prefix PEFT saves it under.
    const uint32_t rank = layout.rankFor(peftName).value_or(layout.rank);
    const std::optional<double> alpha = layout.alphaFor(peftName);
    const float scale = rank == layout.rank && !alpha
                            ? layout.scale
                            : static_cast<float>(alpha.value_or(layout.alpha) /
                                                 (layout.rsLora ? std::sqrt(double(rank)) : double(rank)));
    if (!std::isfinite(scale) || scale <= 0.0f)
      throw WeightStoreError("LoRA adapter module's scale is not a positive finite float: " + std::string(name));
    const SourceTensor &tensor = checkpoint.require(name);
    const bool vector = isBias || isMagnitude;
    if (tensor.shape.size() != (vector ? 1u : 2u) || (!vector && tensor.shape[isA ? 0 : 1] != rank) ||
        (tensor.dtype != "F32" && tensor.dtype != "F16" && tensor.dtype != "BF16"))
      throw WeightStoreError("LoRA tensor has the wrong shape or dtype for " + std::string(name) +
                             (vector ? std::string{} : " (expected rank " + std::to_string(rank) + ")"));
    ModuleTensors &tensors = modules[{layer, static_cast<uint32_t>(module)}];
    const SourceTensor *&slot = isBias ? tensors.bias : isMagnitude ? tensors.magnitude : isA ? tensors.a : tensors.b;
    if (slot) throw WeightStoreError("LoRA adapter holds duplicate factors for " + peftName);
    // Both tensors must match the same PEFT name, hence the same rank and alpha patterns.
    if (!tensors.name.empty() && tensors.name != peftName)
      throw WeightStoreError("LoRA adapter A and B name different modules: " + tensors.name + " and " + peftName);
    tensors.name = peftName;
    slot = &tensor;
    tensors.rank = rank;
    tensors.scale = scale;
  }
  if (!strays.empty())
    throw WeightStoreError("LoRA adapter holds " + std::to_string(strays.size()) +
                           " tensors that are no A or B of a module Splash applies (" + appliedModules() +
                           ", each of a decoder layer but lm_head): " + strayNames(strays));
  for (const auto &[key, tensors] : modules) {
    if (tensors.name.size() > 256)
      throw WeightStoreError("LoRA factor module name is too long");
    if (!layout.selectsModule(tensors.name, key.second == uint32_t(Module::LmHead)))
      throw WeightStoreError("LoRA factor module is not selected by target_modules: " + tensors.name);
    if (!tensors.a || !tensors.b)
      throw WeightStoreError("LoRA adapter module has no " + std::string(tensors.a ? "B" : "A") + ": layer " +
                             std::to_string(key.first) + " " +
                             std::string(moduleName(static_cast<Module>(key.second))));
    if (layout.useDora && !tensors.magnitude)
      throw WeightStoreError("DoRA module is missing its magnitude: " + tensors.name);
    if (layout.loraBias && !tensors.bias)
      throw WeightStoreError("LoRA module is missing its trained B bias: " + tensors.name);
  }
  if (modules.empty() && routed.empty() && saved.empty()) throw WeightStoreError("LoRA adapter holds no modules");
  return modules;
}

bool sharedModule(uint32_t module) {
  return module == uint32_t(Module::SharedGate) || module == uint32_t(Module::SharedUp) ||
         module == uint32_t(Module::SharedDown);
}

// The projections of a layer a module updates, each one ops::ProjectionLora.
using Target = LoraProjection;
struct Place final {
  Target target;
  size_t slot = 0;
  LoraSegment LoraTargetShapes::Layer::*shape = nullptr;
};
Place place(Module module) {
  using L = LoraTargetShapes::Layer;
  switch (module) {
  case Module::Query: return {Target::AttentionInput, 0, &L::query};
  case Module::AttentionGate: return {Target::AttentionInput, 0, &L::attentionGate};
  case Module::Key: return {Target::AttentionInput, 1, &L::key};
  case Module::Value: return {Target::AttentionInput, 2, &L::value};
  case Module::IndexerQk: return {Target::IndexerQuery, 0, &L::indexerQuery};
  case Module::AttentionOutput: return {Target::AttentionOutput, 0, &L::attentionOutput};
  case Module::Gate: return {Target::Gate, 0, &L::gate};
  case Module::Up: return {Target::Up, 0, &L::up};
  case Module::Down: return {Target::Down, 0, &L::down};
  case Module::GdnQkv: return {Target::GdnInput, 0, &L::gdnQkv};
  case Module::GdnZ: return {Target::GdnInput, 1, &L::gdnZ};
  case Module::GdnBeta: return {Target::GdnInput, 2, &L::gdnBeta};
  case Module::GdnAlpha: return {Target::GdnInput, 2, &L::gdnAlpha};
  case Module::GdnOut: return {Target::GdnOutput, 0, &L::gdnOutput};
  case Module::SharedGate: return {Target::SharedGate, 0, &L::sharedGate};
  case Module::SharedUp: return {Target::SharedUp, 0, &L::sharedUp};
  case Module::SharedDown: return {Target::SharedDown, 0, &L::sharedDown};
  case Module::Router: return {Target::Router, 0, &L::router};
  case Module::SharedScalarGate: return {Target::SharedScalarGate, 0, &L::sharedScalarGate};
  case Module::PleKey: return {Target::PleKey, 0, &L::pleKey};
  case Module::PleValue: return {Target::PleValue, 0, &L::pleValue};
  case Module::FinalHyperDown: return {Target::FinalHyperDown, 0, &L::finalHyperDown};
  case Module::FinalHyperUp: return {Target::FinalHyperUp, 0, &L::finalHyperUp};
  case Module::MixerHyperDown: return {Target::MixerHyperDown, 0, &L::mixerHyperDown};
  case Module::MixerHyperUp: return {Target::MixerHyperUp, 0, &L::mixerHyperUp};
  case Module::FfnHyperDown: return {Target::FfnHyperDown, 0, &L::ffnHyperDown};
  case Module::FfnHyperUp: return {Target::FfnHyperUp, 0, &L::ffnHyperUp};
  case Module::LmHead: return {Target::Head, 0, nullptr};
  }
  return {Target::Head, 0, nullptr};
}

// rowOffset is in the rows of its slot, rankOffset in the update's rank.
struct Part final {
  uint32_t layer = 0;
  Module module = Module::LmHead;
  ModuleTensors tensors;
  uint32_t rowOffset = 0, rankOffset = 0, sourceRow = 0, sourceRows = 0;
};
// The projection's rows [firstRow, firstRow + rows).
struct SlotPlan final {
  size_t slot = 0;
  uint32_t firstRow = 0, rows = 0;
  std::vector<Part> parts;
  [[nodiscard]] bool hasBias() const noexcept { return parts.front().tensors.bias != nullptr; }
  [[nodiscard]] bool hasMagnitude() const noexcept { return parts.front().tensors.magnitude != nullptr; }
  [[nodiscard]] uint32_t rank() const noexcept {
    uint32_t sum = 0;
    for (const Part &part : parts) sum += part.tensors.rank;
    return sum;
  }
};
struct UpdatePlan final {
  uint32_t layer = 0;
  Target target = Target::Head;
  uint32_t inputs = 0;
  std::vector<SlotPlan> slots;
  [[nodiscard]] uint32_t rank() const noexcept {
    uint32_t largest = 0;
    for (const SlotPlan &slot : slots) largest = std::max(largest, slot.rank());
    return paddedRank(largest);
  }
};

std::string label(uint32_t layer, Module module) {
  return module == Module::LmHead ? std::string("lm_head")
                                  : "layer " + std::to_string(layer) + " " + std::string(moduleName(module));
}

// The projections are in the order of their first module, which fixes the buffer's layout and so
// the fingerprint.
std::vector<UpdatePlan> planUpdates(const Modules &modules, const LoraTargetShapes &shapes) {
  std::vector<UpdatePlan> plans;
  for (const auto &[key, tensors] : modules) {
    const auto [layer, moduleId] = key;
    const Module module = static_cast<Module>(moduleId);
    const std::string where = label(layer, module);
    const Place at = place(module);
    LoraSegment segment = shapes.head;
    // The slot's first row in the projection, the module's in the slot, and the slot's rows.
    uint32_t firstRow = 0, rowOffset = 0, sharedRows = segment.rows;
    if (module != Module::LmHead) {
      if (sharedModule(moduleId) && (layer >= shapes.layers.size() || !(shapes.layers[layer].*at.shape).rows))
        throw WeightStoreError("LoRA adapter module updates a shared expert the model takes no update of: " + where);
      segment = layer < shapes.layers.size() ? shapes.layers[layer].*at.shape : LoraSegment{};
      sharedRows = 0;
      for (uint32_t id = 0; segment.rows && id < kModuleCount; ++id) {
        const Place other = place(static_cast<Module>(id));
        if (other.target != at.target || other.slot > at.slot) continue;
        const uint32_t rows = (shapes.layers[layer].*other.shape).rows;
        (other.slot < at.slot ? firstRow : sharedRows) += rows;
        if (other.slot == at.slot && id < moduleId) rowOffset += rows;
      }
    }
    if (!segment.rows)
      throw WeightStoreError("LoRA adapter module updates a projection the target does not have: " + where);
    // A GDN's b and a share the third segment, whole column tiles together,
    // in a B of the rows the loaders may pad it to; any other module's rows
    // are whole tiles, a segment's of their own or with their slot's others.
    const uint32_t slotRows = static_cast<uint32_t>(gguf::tiledRows(sharedRows));
    const LoraSegment indexerKey = module == Module::IndexerQk ? shapes.layers[layer].indexerKey : LoraSegment{};
    const uint32_t moduleRows = segment.rows + indexerKey.rows;
    if (module == Module::IndexerQk && (!indexerKey.rows || indexerKey.inputs != segment.inputs))
      throw WeightStoreError("LoRA indexer projection has incompatible query and key views: " + where);
    if (tensors.a->shape[1] != segment.inputs || tensors.b->shape[0] != moduleRows ||
        (tensors.bias && tensors.bias->shape[0] != moduleRows) ||
        (tensors.magnitude && tensors.magnitude->shape[0] != moduleRows) || segment.inputs % 32)
      throw WeightStoreError("LoRA adapter module does not match its projection of " + std::to_string(segment.rows) +
                             " x " + std::to_string(segment.inputs) + ": " + where);
    const uint32_t planLayer = module == Module::LmHead ? 0 : layer;
    auto of = std::find_if(plans.begin(), plans.end(),
                           [&](const UpdatePlan &p) { return p.layer == planLayer && p.target == at.target; });
    if (of == plans.end()) of = plans.insert(plans.end(), {planLayer, at.target, segment.inputs, {}});
    auto slot = std::find_if(of->slots.begin(), of->slots.end(), [&](const SlotPlan &s) { return s.slot == at.slot; });
    if (slot == of->slots.end()) slot = of->slots.insert(of->slots.end(), {at.slot, firstRow, slotRows, {}});
    const uint32_t rankOffset = slot->rank();
    slot->parts.push_back({layer, module, tensors, rowOffset, rankOffset, 0, segment.rows});
    if (module == Module::IndexerQk) {
      UpdatePlan keyPlan{layer, Target::IndexerKey, segment.inputs, {}};
      keyPlan.slots.push_back({0, 0, static_cast<uint32_t>(gguf::tiledRows(indexerKey.rows)),
                               {{layer, module, tensors, 0, 0, segment.rows, indexerKey.rows}}});
      plans.push_back(std::move(keyPlan));
    }
  }
  return plans;
}

uint64_t adapterBytes(const std::vector<UpdatePlan> &plans) {
  uint64_t bytes = 0;
  for (const UpdatePlan &plan : plans) {
    const uint32_t rank = plan.rank();
    bytes += aligned(plan.slots.size() * uint64_t{rank} * plan.inputs * sizeof(uint16_t));
    for (const SlotPlan &slot : plan.slots) {
      bytes += aligned(uint64_t{slot.rows} * rank * sizeof(uint16_t));
      if (slot.hasBias()) bytes += aligned(uint64_t{slot.rows} * sizeof(float));
      if (slot.hasMagnitude()) bytes += aligned(uint64_t{slot.rows} * sizeof(float));
    }
  }
  return bytes;
}

std::vector<float> values(const SourceTensor &tensor) {
  std::vector<uint8_t> bytes(tensor.bytes);
  tensor.read(0, bytes);
  const uint64_t count = tensor.shape[0] * (tensor.shape.size() == 2 ? tensor.shape[1] : 1);
  std::vector<float> result(count);
  if (tensor.dtype == "F32") {
    std::memcpy(result.data(), bytes.data(), bytes.size());
  } else {
    const bool half = tensor.dtype == "F16";
    for (uint64_t i = 0; i < count; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, bytes.data() + 2 * i, 2);
      result[i] = widenFloat16(bits, half);
    }
  }
  for (const float value : result)
    if (!std::isfinite(value)) throw WeightStoreError("LoRA adapter tensor holds a value that is not finite");
  return result;
}

// Rounded to nearest even; finite values past the largest bf16 saturate.
uint16_t bf16(float value) {
  if (!std::isfinite(value))
    throw WeightStoreError("LoRA adapter scaled value overflowed float range");
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t rounded = (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
  if ((rounded & 0x7FFFu) >= 0x7F80u) return static_cast<uint16_t>((bits >> 16 & 0x8000u) | 0x7F7Fu);
  return static_cast<uint16_t>(rounded);
}

// Decode bounded chunks, validating even elements outside a split projection.
template <typename F>
void streamValues(const SourceTensor &tensor, F consume) {
  constexpr size_t chunk = 4096;
  std::array<uint8_t, chunk * sizeof(float)> bytes;
  const uint64_t count = tensor.shape[0] * (tensor.shape.size() == 2 ? tensor.shape[1] : 1);
  const size_t width = tensor.dtype == "F32" ? 4 : 2;
  for (uint64_t at = 0; at < count; at += chunk) {
    const size_t n = std::min<uint64_t>(chunk, count - at);
    tensor.read(at * width, std::span(bytes.data(), n * width));
    for (size_t i = 0; i < n; ++i) {
      float value;
      if (width == 4) {
        std::memcpy(&value, bytes.data() + i * width, width);
      } else {
        uint16_t bits;
        std::memcpy(&bits, bytes.data() + i * width, width);
        value = tensor.dtype == "F16" ? static_cast<float>(std::bit_cast<_Float16>(bits))
                                       : std::bit_cast<float>(uint32_t{bits} << 16);
      }
      if (!std::isfinite(value)) throw WeightStoreError("LoRA adapter tensor holds a value that is not finite");
      if constexpr (std::is_same_v<std::invoke_result_t<F, uint64_t, float>, bool>) {
        if (consume(at + i, value)) return;
      } else {
        consume(at + i, value);
      }
    }
  }
}

// Match weightDigest over the decoded float bytes without retaining the tensor.
std::string decodedDigest(const SourceTensor &tensor) {
  CC_SHA256_CTX context;
  CC_SHA256_Init(&context);
  std::array<float, 4096> chunk;
  size_t used = 0;
  streamValues(tensor, [&](uint64_t, float value) {
    chunk[used++] = value;
    if (used == chunk.size()) {
      CC_SHA256_Update(&context, chunk.data(), used * sizeof(float));
      used = 0;
    }
  });
  if (used) CC_SHA256_Update(&context, chunk.data(), used * sizeof(float));
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(digest, &context);
  constexpr char hex[] = "0123456789abcdef";
  std::string result;
  result.reserve(2 * sizeof(digest));
  for (const auto byte : digest) {
    result += hex[byte >> 4];
    result += hex[byte & 15];
  }
  return result;
}

} // namespace

LoraTargetShapes loraTargetShapes(const QwenTargetDimensions &g, bool sharedExpert) {
  LoraTargetShapes shapes;
  shapes.layers.resize(g.layers);
  shapes.routed.resize(g.layers);
  const uint32_t hidden = g.hiddenSize, valueRows = g.gdnValueHeads * g.gdnHeadDimension;
  if (g.hyperConnected() && !shapes.layers.empty()) {
    shapes.layers[0].finalHyperDown = {g.hyperRank, g.streamWidth()};
    shapes.layers[0].finalHyperUp = {g.streamWidth(), g.hyperRank};
  }
  for (uint32_t index = 0; index < g.layers; ++index) {
    LoraTargetShapes::Layer &layer = shapes.layers[index];
    if (g.hyperConnected()) {
      layer.mixerHyperDown = layer.ffnHyperDown = {g.hyperRank, g.streamWidth()};
      layer.mixerHyperUp = layer.ffnHyperUp = {g.streamWidth(), g.hyperRank};
    }
    if (g.pleWidth() && index == g.pleLayer) {
      layer.pleKey = {g.streamWidth(), g.pleWidth()};
      layer.pleValue = {hidden, g.pleWidth()};
    }
    if (g.isFullAttentionLayer(index)) {
      const uint32_t kvRows = g.attentionKvHeads * g.attentionHeadDimension;
      // Each head's gates follow its queries in one module, or are a module of a row per query row.
      const bool gateModule = g.attentionGate && g.attentionGatesAfterQueries;
      layer.query = {(g.attentionGate && !gateModule ? 2u : 1u) * g.attentionWidth, hidden};
      if (gateModule) layer.attentionGate = {g.attentionWidth, hidden};
      layer.key = layer.value = {kvRows, hidden};
      layer.attentionOutput = {hidden, g.attentionWidth};
      if (g.hasIndexer()) {
        layer.indexerQuery = {g.indexerHeads * g.indexerHeadDimension, hidden};
        layer.indexerKey = {g.indexerHeadDimension, hidden};
      }
    } else {
      layer.gdnQkv = {g.convolutionDimension, hidden};
      layer.gdnZ = {valueRows, hidden};
      layer.gdnBeta = layer.gdnAlpha = {g.gdnValueHeads, hidden};
      layer.gdnOutput = {hidden, valueRows};
    }
    if (!g.isMoeLayer(index)) {
      layer.gate = layer.up = {g.intermediateSize, hidden};
      layer.down = {hidden, g.intermediateSize};
    } else {
      shapes.routed[index] = {g.experts, hidden, g.expertIntermediateSize};
      layer.router = {g.experts, hidden};
      if (g.sharedExpertGate) layer.sharedScalarGate = {1, hidden};
      if (sharedExpert) {
        layer.sharedGate = layer.sharedUp = {g.expertIntermediateSize, hidden};
        layer.sharedDown = {hidden, g.expertIntermediateSize};
      }
    }
  }
  shapes.head = {g.vocabularySize, hidden};
  return shapes;
}

LoraTargetShapes loraTargetShapes(std::span<const LoraLayerTargets> layers, const ops::Projection &head,
                                  bool sharedExpert, LoraGdnHeads gdnHeads) {
  const auto of = [](const ops::Projection *projection, size_t segment) {
    if (!projection || segment >= projection->blocks().segments.size()) return LoraSegment{};
    return LoraSegment{projection->blocks().segments[segment].outputSize, projection->inputSize};
  };
  // Rows [first, first + rows) where one segment holds them all, else none.
  const auto within = [](const ops::Projection &projection, uint32_t first, uint32_t rows) {
    for (const ops::QuantizedSegment &s : projection.blocks().segments)
      if (first >= s.columnOffset && rows <= s.outputSize && first - s.columnOffset <= s.outputSize - rows)
        return LoraSegment{rows, projection.inputSize};
    return LoraSegment{};
  };
  const auto beginning = [](const ops::Projection &projection, uint32_t row) {
    const auto &segments = projection.blocks().segments;
    return static_cast<size_t>(std::ranges::find(segments, row, &ops::QuantizedSegment::columnOffset) -
                               segments.begin());
  };
  LoraTargetShapes shapes;
  shapes.layers.reserve(layers.size());
  shapes.routed.reserve(layers.size());
  for (const LoraLayerTargets &targets : layers) {
    LoraTargetShapes::Layer &layer = shapes.layers.emplace_back();
    if (const uint32_t gates = targets.attentionInput ? targets.attentionGateRows : 0) {
      // The packed input holds the queries, gates, keys and values; one segment may hold the first two.
      const ops::Projection &input = *targets.attentionInput;
      const size_t keys = beginning(input, 2 * gates);
      const LoraSegment queries = within(input, 0, gates), gate = within(input, gates, gates);
      if (queries.rows && gate.rows && of(&input, keys).rows) {
        layer.query = queries;
        layer.attentionGate = gate;
        layer.key = of(&input, keys);
        layer.value = of(&input, keys + 1);
      }
    } else {
      layer.query = of(targets.attentionInput, 0);
      layer.key = of(targets.attentionInput, 1);
      layer.value = of(targets.attentionInput, 2);
    }
    layer.indexerQuery = of(targets.indexerQuery, 0);
    layer.indexerKey = of(targets.indexerKey, 0);
    layer.attentionOutput = of(targets.attentionOutput, 0);
    layer.gate = of(targets.gate, 0);
    layer.up = of(targets.up, 0);
    layer.down = of(targets.down, 0);
    layer.router = of(targets.router, 0);
    layer.sharedScalarGate = of(targets.sharedScalarGate, 0);
    layer.pleKey = of(targets.pleKey, 0);
    layer.pleValue = of(targets.pleValue, 0);
    layer.finalHyperDown = of(targets.finalHyperDown, 0);
    layer.finalHyperUp = of(targets.finalHyperUp, 0);
    layer.mixerHyperDown = of(targets.mixerHyperDown, 0);
    layer.mixerHyperUp = of(targets.mixerHyperUp, 0);
    layer.ffnHyperDown = of(targets.ffnHyperDown, 0);
    layer.ffnHyperUp = of(targets.ffnHyperUp, 0);
    layer.gdnQkv = of(targets.gdnInput, 0);
    layer.gdnZ = of(targets.gdnInput, 1);
    // The loaders write beta | alpha into one segment, as is or padded to whole tiles.
    const LoraSegment ab = of(targets.gdnInput, 2);
    const uint32_t heads = gdnHeads.valueHeads;
    if (heads && ab.rows >= 2 * heads && ab.rows <= gguf::tiledRows(2 * heads) && ab.rows % GGUF_STAGED_COLUMNS == 0)
      layer.gdnBeta = layer.gdnAlpha = {heads, ab.inputs};
    layer.gdnOutput = of(targets.gdnOutput, 0);
    auto &routed = shapes.routed.emplace_back();
    if (targets.moe) {
      const ops::BlockMoeWeights &moe = *targets.moe;
      routed = {static_cast<uint32_t>(moe.expertScales.sizeBytes() / (3 * sizeof(float))),
                moe.gate.routed.inputSize, moe.down.routed.inputSize};
      if (sharedExpert) {
        layer.sharedGate = {moe.gate.shared.outputSize, moe.gate.shared.inputSize};
        layer.sharedUp = {moe.up.shared.outputSize, moe.up.shared.inputSize};
        layer.sharedDown = {moe.down.shared.outputSize, moe.down.shared.inputSize};
      }
    }
  }
  shapes.head = of(&head, 0);
  return shapes;
}

namespace {

// PEFT names use the text model's logical layers, not compact mixer indices.
std::optional<uint32_t> decoderLayer(std::string_view &path) {
  if (path.starts_with(kPeftPrefix)) path.remove_prefix(kPeftPrefix.size());
  if (path.starts_with("model.language_model.")) path.remove_prefix(sizeof("model.language_model.") - 1);
  else if (path.starts_with("model.")) path.remove_prefix(sizeof("model.") - 1);
  if (!path.starts_with("layers.")) return {};
  uint32_t index;
  const auto parsed = std::from_chars(path.data() + 7, path.data() + path.size(), index);
  if (parsed.ec != std::errc{} || parsed.ptr == path.data() + path.size() || *parsed.ptr != '.') return {};
  path.remove_prefix(parsed.ptr - path.data() + 1);
  return index;
}

std::optional<DecoderLoraTarget> decoderTarget(const LoraTargetShapes &shapes, std::string_view path) {
  const auto layerIndex = decoderLayer(path);
  const auto found = std::ranges::find(kModuleNames, path);
  if (found == std::end(kModuleNames)) return {};
  const Module module = static_cast<Module>(found - std::begin(kModuleNames));
  const bool global = module == Module::FinalHyperDown || module == Module::FinalHyperUp;
  if (global == layerIndex.has_value()) return {};
  const uint32_t index = layerIndex.value_or(0);
  if (index >= shapes.layers.size()) return {};
  const auto at = place(module);
  const auto &layer = shapes.layers[index];
  auto segment = layer.*at.shape;
  if (!segment.rows || !segment.inputs) return {};
  if (module == Module::IndexerQk) {
    if (!layer.indexerKey.rows || layer.indexerKey.inputs != segment.inputs) return {};
    segment.rows += layer.indexerKey.rows;
  }
  uint32_t column = 0;
  if (module == Module::AttentionGate) column = layer.query.rows;
  if (module == Module::Key || module == Module::Value) column = layer.query.rows + layer.attentionGate.rows;
  if (module == Module::Value) column += layer.key.rows;
  if (module == Module::GdnZ || module == Module::GdnBeta || module == Module::GdnAlpha) column = layer.gdnQkv.rows;
  if (module == Module::GdnBeta || module == Module::GdnAlpha) column += layer.gdnZ.rows;
  if (module == Module::GdnAlpha) column += layer.gdnBeta.rows;
  return DecoderLoraTarget{index, uint32_t(at.target), column, segment.rows, segment.inputs};
}

struct AdapterPlans final {
  RoutedLoraPlan routed;
  SavedLoraModulesPlan saved;
  DecoderLoraModulesPlan decoder;
  std::vector<UpdatePlan> projections;
  std::map<uint32_t, const SourceTensor *> timeBias;
  [[nodiscard]] uint64_t biasBytes() const {
    uint64_t bytes = 0;
    for (const auto &[layer, tensor] : timeBias) bytes += aligned(tensor->shape[0] * sizeof(uint16_t));
    return bytes;
  }
  [[nodiscard]] uint64_t bytes() const {
    return adapterBytes(projections) + routed.bytes() + saved.bytes() + decoder.bytes() + biasBytes();
  }
};

AdapterPlans planAdapter(const SafetensorsCheckpoint &checkpoint, const LoraAdapterLayout &layout,
                         const LoraTargetShapes &shapes) {
  if (std::ranges::any_of(layout.invocationTokens, [&](uint32_t token) { return token >= shapes.head.rows; }))
    throw WeightStoreError("aLoRA invocation token is outside the base vocabulary");
  auto routed = planRoutedLora(checkpoint, layout, shapes.routed, layout.targetParameters);
  std::vector<std::string> vocabularyNames, decoderNames;
  for (const auto &name : layout.modulesToSave) {
    const bool vocab = name == "lm_head" || name.ends_with(".lm_head") || name == "embed_tokens" ||
                       name.ends_with(".embed_tokens");
    (vocab ? vocabularyNames : decoderNames).push_back(name);
  }
  auto saved = planSavedLoraModules(checkpoint, vocabularyNames, shapes.head.inputs, shapes.head.rows, &layout);
  auto decoder = planDecoderLoraModules(checkpoint, decoderNames, [&](std::string_view path) {
    return decoderTarget(shapes, path);
  });
  for (const auto &selector : decoderNames) {
    const auto matches = [&](const DecoderLoraModulesPlan::Entry &entry) {
      const std::string_view path = entry.module;
      return path == selector || (path.size() > selector.size() && path.ends_with(selector) &&
                                  path[path.size() - selector.size() - 1] == '.');
    };
    if (!std::ranges::any_of(decoder.entries(), matches))
      throw WeightStoreError("modules_to_save has no matching saved decoder weight: " + selector);
  }
  auto claimed = saved.claimedTensorNames();
  claimed.insert(decoder.claimedTensorNames().begin(), decoder.claimedTensorNames().end());
  // Qwen text linears have no base bias. PEFT bias=all also saves the
  // learned time offset of every recurrent layer, not a scaled B bias.
  std::map<uint32_t, const SourceTensor *> timeBias;
  if (layout.baseBias == LoraAdapterLayout::BaseBias::All) {
    for (const auto &name : checkpoint.names("")) {
      if (!name.ends_with(".dt_bias")) continue;
      std::string_view path = name;
      const auto layer = decoderLayer(path);
      const auto &t = checkpoint.require(name);
      if (!layer || *layer >= shapes.layers.size() || path != "linear_attn.dt_bias" || t.shape.size() != 1 ||
          !shapes.layers[*layer].gdnAlpha.rows || t.shape[0] != shapes.layers[*layer].gdnAlpha.rows ||
          (t.dtype != "F32" && t.dtype != "F16" && t.dtype != "BF16") || !timeBias.emplace(*layer, &t).second)
        throw WeightStoreError("invalid or duplicate trained GDN bias: " + name);
      claimed.insert(name);
    }
    for (uint32_t i = 0; i < shapes.layers.size(); ++i)
      if (shapes.layers[i].gdnAlpha.rows && !timeBias.contains(i))
        throw WeightStoreError("bias=all adapter is missing linear_attn.dt_bias for layer " + std::to_string(i));
  }
  auto modules = indexModules(checkpoint, layout, routed.claimedTensorNames(), claimed);
  for (const auto &entry : decoder.entries()) {
    for (const auto &[key, tensor] : modules) {
      if (key.first != entry.target.layer || key.second == uint32_t(Module::LmHead)) continue;
      const auto selected = decoderTarget(shapes, tensor.name);
      if (selected && selected->projection == entry.target.projection && selected->column == entry.target.column)
        throw WeightStoreError("saved module and LoRA factors target the same projection: " + entry.module);
    }
  }
  auto projections = planUpdates(modules, shapes);
  if (layout.savesHead() &&
      std::ranges::any_of(projections, [](const auto &p) { return p.target == Target::Head; }))
    throw WeightStoreError("a saved vocabulary head and LoRA factors cannot target the same head");
  return {std::move(routed), std::move(saved), std::move(decoder), std::move(projections), std::move(timeBias)};
}

} // namespace

uint64_t loraAdapterBytes(const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                          const LoraTargetShapes &shapes) {
  return loraAdapterBytes(SafetensorsCheckpoint(directory), layout, shapes);
}

uint64_t loraAdapterBytes(const SafetensorsCheckpoint &checkpoint, const LoraAdapterLayout &layout,
                          const LoraTargetShapes &shapes) {
  return planAdapter(checkpoint, layout, shapes).bytes();
}

namespace {

// Shared experts use dense views made only when binding an active update.
template <class Projection>
Projection *ordinaryProjection(std::span<const LoraLayerTargets> layers, Projection &head, uint32_t layerIndex,
                               Target target) {
  if (target == Target::Head) return &head;
  const auto &layer = layers[layerIndex];
  switch (target) {
  case Target::AttentionInput: return layer.attentionInput;
  case Target::IndexerQuery: return layer.indexerQuery;
  case Target::IndexerKey: return layer.indexerKey;
  case Target::AttentionOutput: return layer.attentionOutput;
  case Target::Gate: return layer.gate;
  case Target::Up: return layer.up;
  case Target::Down: return layer.down;
  case Target::Router: return layer.router;
  case Target::SharedScalarGate: return layer.sharedScalarGate;
  case Target::PleKey: return layer.pleKey;
  case Target::PleValue: return layer.pleValue;
  case Target::FinalHyperDown: return layer.finalHyperDown;
  case Target::FinalHyperUp: return layer.finalHyperUp;
  case Target::MixerHyperDown: return layer.mixerHyperDown;
  case Target::MixerHyperUp: return layer.mixerHyperUp;
  case Target::FfnHyperDown: return layer.ffnHyperDown;
  case Target::FfnHyperUp: return layer.ffnHyperUp;
  case Target::GdnInput: return layer.gdnInput;
  case Target::GdnOutput: return layer.gdnOutput;
  default: return nullptr;
  }
}

} // namespace

std::string loraAdapterSourceFingerprint(const SafetensorsCheckpoint &checkpoint, const LoraAdapterLayout &layout,
                                         const std::function<void()> &checkCancelled) {
  std::string source = checkpoint.contentDigest(checkCancelled);
  const auto number = [&](uint64_t value) {
    source.append(reinterpret_cast<const char *>(&value), sizeof(value));
  };
  const auto text = [&](std::string_view value) {
    number(value.size());
    source.append(value);
  };
  number(layout.rank);
  number(std::bit_cast<uint32_t>(layout.scale));
  number(std::bit_cast<uint64_t>(layout.alpha));
  number(layout.rsLora);
  number(layout.useDora);
  number(layout.loraBias);
  number(static_cast<uint64_t>(layout.baseBias));
  number(layout.firstAddedToken);
  number(layout.addedTokens.size());
  for (const auto &token : layout.addedTokens) text(token);
  number(layout.trainableTokens.size());
  for (uint32_t token : layout.trainableTokens) number(token);
  number(layout.rankPattern.size());
  for (const auto &[name, rank] : layout.rankPattern) { text(name); number(rank); }
  number(layout.alphaPattern.size());
  for (const auto &[name, alpha] : layout.alphaPattern) { text(name); number(std::bit_cast<uint64_t>(alpha)); }
  number(layout.rankPatternOrder.size());
  for (const auto &name : layout.rankPatternOrder) text(name);
  number(layout.alphaPatternOrder.size());
  for (const auto &name : layout.alphaPatternOrder) text(name);
  number(static_cast<uint64_t>(layout.targetModulesKind));
  number(layout.targetModules.size());
  for (const auto &module : layout.targetModules) text(module);
  text(layout.targetModulesRegex);
  number(static_cast<uint64_t>(layout.excludeModulesKind));
  number(layout.excludeModules.size());
  for (const auto &module : layout.excludeModules) text(module);
  text(layout.excludeModulesRegex);
  number(layout.layersToTransform.size());
  for (uint32_t layer : layout.layersToTransform) number(layer);
  number(layout.layersPattern.size());
  for (const auto &pattern : layout.layersPattern) text(pattern);
  number(layout.targetParameters.size());
  for (const auto &parameter : layout.targetParameters) text(parameter);
  number(layout.modulesToSave.size());
  for (const auto &module : layout.modulesToSave) text(module);
  number(layout.invocationTokens.size());
  for (uint32_t token : layout.invocationTokens) number(token);
  return weightDigest(source);
}

const ops::ProjectionReplacement *PreparedLoraAdapter::findReplacement(uint32_t layer, LoraProjection target) const noexcept {
  const std::pair key{layer, target};
  const auto it = std::ranges::lower_bound(replacements_, key, {}, &Replacement::key);
  return it != replacements_.end() && it->key == key ? &it->weights : nullptr;
}

const ops::ProjectionLora *PreparedLoraAdapter::find(uint32_t layer, LoraProjection target) const noexcept {
  const std::pair key{layer, target};
  const auto update = std::ranges::lower_bound(updates_, key, {}, &Update::key);
  return update != updates_.end() && update->key == key ? &update->factors : nullptr;
}

PreparedLoraAdapter prepareLoraAdapter(metal::MetalBackend &backend, std::span<const LoraLayerTargets> layers,
                                       const ops::Projection &head, const std::filesystem::path &directory,
                                       const LoraAdapterLayout &layout, bool sharedExpert, LoraGdnHeads gdnHeads,
                                       const ops::EmbeddingWeights *embedding, bool geometryOnly, float headBiasScale,
                                       ops::FloatOutput embeddingElement) {
  const LoraPackingDevice device{
      [&](uint64_t size, const char *label) {
        return backend.allocateBuffer(size, metal::BufferStorage::Shared, label);
      },
      [&](metal::CommandGraph graph) {
        static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
      }, embedding, geometryOnly, embeddingElement};
  return prepareLoraAdapter(device, layers, head, SafetensorsCheckpoint(directory), layout, sharedExpert, gdnHeads, {},
                            headBiasScale);
}

PreparedLoraAdapter prepareLoraAdapter(const LoraPackingDevice &device, std::span<const LoraLayerTargets> layers,
                                       const ops::Projection &head, const SafetensorsCheckpoint &checkpoint,
                                       const LoraAdapterLayout &layout, bool sharedExpert, LoraGdnHeads gdnHeads,
                                       std::string sourceFingerprint, float headBiasScale) {
  // Validate against the actual loaded projection geometry before packing.
  const auto admission = planAdapter(checkpoint, layout, loraTargetShapes(layers, head, sharedExpert, gdnHeads));
  const auto &[routed, saved, decoder, plans, timeBias] = admission;
  // A GGUF's GDN writes its output, out_proj's input, in llama.cpp's tiled
  // value-head order (QwenGdnWeights::outputHeadOrder).
  for (const UpdatePlan &plan : plans)
    for (const SlotPlan &slot : plan.slots)
      for (const Part &part : slot.parts)
        if (part.module == Module::GdnOut && layers[part.layer].gdnOutputOrder == ops::GdnHeadOrder::Tiled &&
            (!gdnHeads.keyHeads || gdnHeads.valueHeads % gdnHeads.keyHeads ||
             uint64_t{gdnHeads.valueHeads} * gdnHeads.headDimension != plan.inputs))
          throw WeightStoreError("LoRA adapter module's GDN heads do not tile its projection's inputs: " +
                                 label(part.layer, part.module));
  if (device.geometryOnly) {
    PreparedLoraAdapter prepared;
    prepared.bytes_ = admission.bytes();
    const auto includeRotation = [&](const ops::Projection *p) {
      if (p && p->isTrellis() && p->destination != ops::FloatOutput::Float32)
        prepared.rotationBytes_ = std::max<uint64_t>(prepared.rotationBytes_, ops::trellisRotatedBytes(
            ExecutionLimits::prefillTokenBudget, p->inputSize, p->rotation.block, sizeof(float)));
    };
    for (const UpdatePlan &plan : plans) {
      const auto *projection = ordinaryProjection(layers, head, plan.layer, plan.target);
      if (layout.useDora && projection && projection->isTrellis())
        throw WeightStoreError("DoRA requires decoded oQh output rows: " + plan.slots.front().parts.front().tensors.name);
      if (sharedModule(uint32_t(plan.slots.front().parts.front().module)) &&
          layers[plan.layer].moe->gate.shared.isTrellis())
        throw WeightStoreError("LoRA cannot separate the fused oQh shared expert: " + plan.slots.front().parts.front().tensors.name);
      // Match the resident loader's active slots without packing or allocating.
      // Stop as soon as a projection is known active; B is usually initialized
      // to zero, so avoid reading A at all for that common case.
      bool active = !checkpoint.holdsValues();
      for (const SlotPlan &slot : plan.slots) {
        if (active || slot.hasMagnitude()) { active = true; break; }
        for (const Part &part : slot.parts) {
          const auto &tensors = part.tensors;
          const uint64_t first = part.sourceRow, end = first + part.sourceRows;
          if (tensors.bias) {
            streamValues(*tensors.bias, [&](uint64_t i, float value) {
              if (i < first || i >= end) return false;
              const float scaled = value * tensors.scale * (part.module == Module::LmHead ? headBiasScale : 1.0f);
              if (!std::isfinite(scaled)) throw WeightStoreError("LoRA B bias exceeds float range: " + tensors.name);
              return active = scaled != 0.0f;
            });
            if (active) break;
          }
          const uint64_t bFirst = first * tensors.rank, bEnd = end * tensors.rank;
          bool nonzeroB = false;
          streamValues(*tensors.b, [&](uint64_t i, float value) {
            return nonzeroB = i >= bFirst && i < bEnd && value != 0.0f;
          });
          if (!nonzeroB) continue;
          streamValues(*tensors.a, [&](uint64_t, float value) { return active = value != 0.0f; });
          if (active) break;
        }
      }
      if (!active) continue;
      ops::ProjectionLora update;
      update.rank = plan.rank();
      update.slots = static_cast<uint32_t>(plan.slots.size());
      includeRotation(projection);
      prepared.inputWidth_ = std::max(prepared.inputWidth_, plan.inputs);
      prepared.rankWidth_ = std::max(prepared.rankWidth_, update.values());
      if (plan.target != Target::Head) {
        const auto &layer = layers[plan.layer];
        const uint32_t output = projection ? projection->outputSize
                                : plan.target == Target::SharedGate ? layer.moe->gate.shared.outputSize
                                : plan.target == Target::SharedUp ? layer.moe->up.shared.outputSize
                                                                 : layer.moe->down.shared.outputSize;
        prepared.sumWidth_ = std::max(prepared.sumWidth_, output);
      }
      prepared.updates_.push_back({{plan.layer, plan.target}, std::move(update)});
    }
    std::ranges::sort(prepared.updates_, {}, &PreparedLoraAdapter::Update::key);
    for (const auto &entry : decoder.entries()) {
      const auto target = LoraProjection(entry.target.projection);
      const auto *physical = ordinaryProjection(layers, head, entry.target.layer, target);
      const auto &layer = layers[entry.target.layer];
      if (!physical && (!layer.moe || layer.moe->gate.shared.isTrellis()))
        throw WeightStoreError("saved projection cannot replace an unavailable or fused oQh expert");
      includeRotation(physical);
      const uint32_t output = physical ? physical->outputSize : target == Target::SharedDown ?
          layer.moe->down.shared.outputSize : layer.moe->gate.shared.outputSize;
      prepared.sumWidth_ = std::max(prepared.sumWidth_, output);
      if (target == Target::IndexerQuery) {
        includeRotation(layer.indexerKey);
        prepared.sumWidth_ = std::max(prepared.sumWidth_, layer.indexerKey->outputSize);
      }
      if (target == Target::GdnOutput && layer.gdnOutputOrder == ops::GdnHeadOrder::Tiled &&
          (!gdnHeads.keyHeads || !gdnHeads.valueHeads || !gdnHeads.headDimension ||
           gdnHeads.valueHeads % gdnHeads.keyHeads ||
           uint64_t{gdnHeads.valueHeads} * gdnHeads.headDimension != entry.target.inputs))
        throw WeightStoreError("Invalid saved decoder module input head order: " + entry.module);
      const auto addReplacement = [&](Target projection) {
        const std::pair key{entry.target.layer, projection};
        auto it = std::ranges::find(prepared.replacements_, key, &PreparedLoraAdapter::Replacement::key);
        if (it == prepared.replacements_.end()) {
          prepared.replacements_.push_back({key, {}});
          it = prepared.replacements_.end() - 1;
        }
        it->weights.slices.emplace_back();
      };
      addReplacement(target);
      if (target == Target::IndexerQuery) addReplacement(Target::IndexerKey);
    }
    std::ranges::sort(prepared.replacements_, {}, &PreparedLoraAdapter::Replacement::key);
    prepared.routed_ = routed.geometry();
    for (const auto &entry : prepared.routed_) prepared.routedRank_ = std::max(prepared.routedRank_, entry.maxRank);
    prepared.saved_ = saved.prepare(device, device.baseEmbedding);
    prepared.firstAddedToken_ = layout.firstAddedToken;
    prepared.addedTokens_ = layout.addedTokens;
    checkpoint.checkUnchanged();
    return prepared;
  }
  // The fingerprint includes the modules and ranks dividing the buffer, even for zero updates.
  std::string modules;
  metal::MetalBuffer buffer;
  if (const uint64_t size = adapterBytes(plans))
    buffer = device.allocate(size, "lora adapter");
  auto *base = static_cast<uint8_t *>(buffer.contents());
  if (buffer) std::memset(base, 0, buffer.sizeBytes());
  PreparedLoraAdapter prepared;
  const auto includeRotation = [&](const ops::Projection *p) {
    if (p && p->isTrellis() && p->destination != ops::FloatOutput::Float32)
      prepared.rotationBytes_ = std::max<uint64_t>(prepared.rotationBytes_, ops::trellisRotatedBytes(
          ExecutionLimits::prefillTokenBudget, p->inputSize, p->rotation.block, sizeof(float)));
  };
  metal::CommandGraph dora;
  std::vector<std::pair<metal::MetalBuffer, uint32_t>> doraRows;
  uint64_t offset = 0;
  const auto take = [&](uint64_t size) {
    const metal::MetalBuffer view = buffer.view(offset, size);
    offset += aligned(size);
    return view;
  };
  for (const UpdatePlan &plan : plans) {
    const uint32_t inputSize = plan.inputs, slots = static_cast<uint32_t>(plan.slots.size()), rank = plan.rank();
    ops::ProjectionLora update;
    update.rank = rank;
    update.slots = slots;
    // The slots' A, one after another at the padded rank.
    const uint64_t aBytes = uint64_t{rank} * inputSize * sizeof(uint16_t);
    const uint64_t aOffset = offset;
    offset += aligned(slots * aBytes);
    const auto *projection = ordinaryProjection(layers, head, plan.layer, plan.target);
    if (layout.useDora && projection && projection->isTrellis())
      throw WeightStoreError("DoRA requires decoded oQh output rows: " + plan.slots.front().parts.front().tensors.name);
    if (sharedModule(uint32_t(plan.slots.front().parts.front().module)) &&
        layers[plan.layer].moe->gate.shared.isTrellis())
      throw WeightStoreError("LoRA cannot separate the fused oQh shared expert: " + plan.slots.front().parts.front().tensors.name);
    update.a = ops::QuantizedSegment::rows(GGUF_FMT_BF16, slots * rank, inputSize,
                                           buffer.view(aOffset, slots * aBytes));
    for (uint32_t index = 0; index < slots; ++index) {
      const SlotPlan &slot = plan.slots[index];
      modules += slot.hasBias() ? "bias;" : "no-bias;";
      modules += slot.hasMagnitude() ? "dora;" : "no-dora;";
      bool active = false;
      const metal::MetalBuffer bView = take(uint64_t{slot.rows} * rank * sizeof(uint16_t));
      const uint64_t vectorBytes = uint64_t{slot.rows} * sizeof(float);
      const metal::MetalBuffer bias = slot.hasBias() ? take(vectorBytes) : metal::MetalBuffer{};
      const metal::MetalBuffer ratios = slot.hasMagnitude() ? take(vectorBytes) : metal::MetalBuffer{};
      auto *biasRows = static_cast<float *>(bias.contents());
      auto *ratioRows = static_cast<float *>(ratios.contents());
      if (ratioRows) std::fill_n(ratioRows, slot.rows, std::numeric_limits<float>::quiet_NaN());
      auto *bRows = static_cast<uint16_t *>(bView.contents());
      auto *aRows = reinterpret_cast<uint16_t *>(base + aOffset + index * aBytes);
      for (const Part &part : slot.parts) {
        const ModuleTensors &tensors = part.tensors;
        const uint32_t moduleRank = tensors.rank, outputSize = part.sourceRows;
        modules += label(part.layer, part.module) + ":" + std::to_string(moduleRank) + ";";
        if (biasRows) {
          streamValues(*tensors.bias, [&](uint64_t i, float value) {
            if (i < part.sourceRow || i >= uint64_t{part.sourceRow} + outputSize) return;
            const float scaled = value * tensors.scale * (part.module == Module::LmHead ? headBiasScale : 1.0f);
            if (!std::isfinite(scaled)) throw WeightStoreError("LoRA B bias exceeds float range: " + tensors.name);
            biasRows[part.rowOffset + i - part.sourceRow] = scaled;
            active |= scaled != 0.0f;
          });
        }
        if (ratioRows) {
          streamValues(*tensors.magnitude, [&](uint64_t i, float value) {
            if (i >= part.sourceRow && i < uint64_t{part.sourceRow} + outputSize)
              ratioRows[part.rowOffset + i - part.sourceRow] = value;
          });
          active = true;
        }
        bool zeroA = true, zeroB = true;
        double peak = 0.0;
        streamValues(*tensors.a, [&](uint64_t, float value) { zeroA &= value == 0; });
        const uint64_t bStart = uint64_t{part.sourceRow} * moduleRank;
        const uint64_t bEnd = bStart + uint64_t{outputSize} * moduleRank;
        streamValues(*tensors.b, [&](uint64_t i, float value) {
          if (i < bStart || i >= bEnd) return;
          zeroB &= value == 0;
          peak = std::max(peak, std::abs(double(value) * double(tensors.scale)));
        });
        // Keep both sides zero for an inactive update, including shared GDN slots.
        if (zeroA || zeroB) {
          modules += zeroA ? "A0:" : "B0:";
          modules += decodedDigest(zeroA ? *tensors.b : *tensors.a);
          continue;
        }
        active = true;
        int exponent = 0;
        static_cast<void>(std::frexp(peak, &exponent));
        exponent = std::clamp(exponent, -120, 120);
        const double bScale = std::ldexp(double(tensors.scale), -exponent), aScale = std::ldexp(1.0, exponent);
        const bool tiled = part.module == Module::GdnOut &&
                           layers[part.layer].gdnOutputOrder == ops::GdnHeadOrder::Tiled;
        streamValues(*tensors.a, [&](uint64_t i, float value) {
          uint64_t column = i % inputSize;
          if (tiled) {
            const uint32_t h = column / gdnHeads.headDimension, perKey = gdnHeads.valueHeads / gdnHeads.keyHeads;
            column = uint64_t{(h % perKey) * gdnHeads.keyHeads + h / perKey} * gdnHeads.headDimension +
                     column % gdnHeads.headDimension;
          }
          aRows[(uint64_t{part.rankOffset} + i / inputSize) * inputSize + column] =
              bf16(static_cast<float>(double(value) * aScale));
        });
        streamValues(*tensors.b, [&](uint64_t i, float value) {
          if (i < bStart || i >= bEnd) return;
          const uint64_t relative = i - bStart;
          bRows[(uint64_t{part.rowOffset} + relative / moduleRank) * rank + part.rankOffset + relative % moduleRank] =
              bf16(static_cast<float>(double(value) * bScale));
        });
      }
      if (active) {
        if (update.segments.empty()) update.segments.resize(projection ? projection->blocks().segments.size() : 1);
        const auto install = [&](size_t s, uint32_t row, const ops::QuantizedSegment &segment) {
          const uint64_t skip = row - slot.firstRow;
          const uint64_t bSkip = skip * rank * sizeof(uint16_t);
          const auto b = bSkip ? bView.view(bSkip, bView.sizeBytes() - bSkip) : bView;
          const auto slice = [skip](const metal::MetalBuffer &v) {
            const uint64_t bytes = skip * sizeof(float);
            return v && bytes ? v.view(bytes, v.sizeBytes() - bytes) : v;
          };
          const auto segmentBias = slice(bias), segmentRatios = slice(ratios);
          update.segments[s] = {b, index, segmentBias, segmentRatios};
          if (segmentRatios && !device.geometryOnly) {
            ops::lora::addDoraRatios(dora, segment, update.a.plane0, b, segmentRatios, segmentRatios, rank, index,
                                     projection ? projection->rotation : ops::InputRotation{});
            doraRows.emplace_back(segmentRatios, segment.outputSize);
          }
        };
        if (projection) {
          const auto &segments = projection->blocks().segments;
          for (size_t s = 0; s < segments.size(); ++s) {
            const uint32_t row = segments[s].columnOffset;
            if (row >= slot.firstRow && row - slot.firstRow < slot.rows) install(s, row, segments[s]);
          }
        } else {
          const auto &moe = *layers[plan.layer].moe;
          const auto &segment = plan.target == Target::SharedGate ? moe.gate.shared
                                : plan.target == Target::SharedUp ? moe.up.shared : moe.down.shared;
          install(0, slot.firstRow, segment);
        }
      }
    }
    if (update.segments.empty()) continue;
    includeRotation(projection);
    prepared.inputWidth_ = std::max(prepared.inputWidth_, inputSize);
    prepared.rankWidth_ = std::max(prepared.rankWidth_, update.values());
    if (plan.target != Target::Head) {
      const auto *projection = ordinaryProjection(layers, head, plan.layer, plan.target);
      const auto &layer = layers[plan.layer];
      const uint32_t output = projection ? projection->outputSize
                              : plan.target == Target::SharedGate ? layer.moe->gate.shared.outputSize
                              : plan.target == Target::SharedUp   ? layer.moe->up.shared.outputSize
                                                                 : layer.moe->down.shared.outputSize;
      prepared.sumWidth_ = std::max(prepared.sumWidth_, output);
    }
    prepared.updates_.push_back({{plan.layer, plan.target}, std::move(update)});
  }
  if (!dora.empty()) {
    device.finishDora(std::move(dora));
    for (const auto &[ratio, count] : doraRows) {
      const auto rows = std::span(static_cast<const float *>(ratio.contents()), count);
      if (!std::ranges::all_of(rows, [](float value) { return std::isfinite(value); }))
        throw WeightStoreError("DoRA projection has a zero or non-finite adapted weight norm");
    }
  }
  std::ranges::sort(prepared.updates_, {}, &PreparedLoraAdapter::Update::key);
  if (!prepared.updates_.empty()) prepared.bytes_ = buffer.allocatedBytes();
  std::string fingerprintMaterial = " lora " + weightDigest(modules) + " " +
                                weightDigest(std::span(static_cast<const uint8_t *>(base), buffer.sizeBytes()));
  if (!timeBias.empty()) {
    const auto storage = device.allocate(admission.biasBytes(), "trained GDN time biases");
    prepared.bytes_ += storage.allocatedBytes();
    prepared.timeBias_.resize(layers.size());
    uint64_t at = 0;
    for (const auto &[index, tensor] : timeBias) {
      const auto data = values(*tensor);
      const uint64_t length = data.size() * sizeof(uint16_t);
      auto view = storage.view(at, length);
      std::ranges::transform(data, static_cast<uint16_t *>(view.contents()), bf16);
      fingerprintMaterial += " dt_bias " + std::to_string(index) + ":" +
          weightDigest(std::span(static_cast<const uint8_t *>(view.contents()), length));
      prepared.timeBias_[index] = std::move(view);
      at += aligned(length);
    }
  }
  if (decoder.bytes()) {
    bool charged = false;
    const auto order = [&](const DecoderLoraTarget &target) -> DecoderLoraInputOrder {
      if (LoraProjection(target.projection) == Target::GdnOutput &&
          layers[target.layer].gdnOutputOrder == ops::GdnHeadOrder::Tiled)
        return {gdnHeads.keyHeads, gdnHeads.valueHeads, gdnHeads.headDimension};
      return {};
    };
    for (auto &item : decoder.prepare(device, order)) {
      const auto target = LoraProjection(item.projection);
      const auto *physical = ordinaryProjection(layers, head, item.layer, target);
      includeRotation(physical);
      const auto &layer = layers[item.layer];
      if (!physical && (!layer.moe || layer.moe->gate.shared.isTrellis()))
        throw WeightStoreError("saved projection cannot replace an unavailable or fused oQh expert");
      const uint32_t output = physical ? physical->outputSize : target == Target::SharedDown ?
          layer.moe->down.shared.outputSize : layer.moe->gate.shared.outputSize;
      prepared.sumWidth_ = std::max(prepared.sumWidth_, output);
      fingerprintMaterial += " decoder " + std::to_string(item.layer) + ":" + std::to_string(item.projection);
      for (const auto &slice : item.replacement.slices) {
        if (!charged) { prepared.bytes_ += slice.weight.allocatedBytes(); charged = true; }
        const auto digest = [](const metal::MetalBuffer &view) {
          return weightDigest(std::span(static_cast<const uint8_t *>(view.contents()), view.sizeBytes()));
        };
        fingerprintMaterial += ":" + std::to_string(slice.column) + ":" + std::to_string(slice.rows) +
            (slice.float32 ? " F32 " : " BF16 ") + digest(slice.weight);
        if (slice.bias) fingerprintMaterial += " bias " + digest(slice.bias);
      }
      if (target == Target::IndexerQuery) {
        const auto *key = layer.indexerKey;
        includeRotation(key);
        prepared.sumWidth_ = std::max(prepared.sumWidth_, key->outputSize);
        prepared.replacements_.push_back({{item.layer, Target::IndexerKey},
            sliceDecoderLoraReplacement(item.replacement, output, key->outputSize)});
        item.replacement = sliceDecoderLoraReplacement(item.replacement, 0, output);
      }
      prepared.replacements_.push_back({{item.layer, target}, std::move(item.replacement)});
    }
    std::ranges::sort(prepared.replacements_, {}, &PreparedLoraAdapter::Replacement::key);
  }
  if (routed.bytes()) {
    prepared.routed_ = routed.pack(device, layers);
    std::string expertDigests;
    bool charged = false;
    for (uint32_t layer = 0; layer < prepared.routed_.size(); ++layer) {
      auto &entry = prepared.routed_[layer];
      if (!entry.weights) continue;
      if (layers[layer].moe->gate.routed.isTrellis())
        throw WeightStoreError("LoRA cannot update a fused oQh routed expert in layer " + std::to_string(layer));
      if (entry.projectionMask && !charged) {
        prepared.bytes_ += entry.weights.allocatedBytes();
        charged = true;
      }
      prepared.routedRank_ = std::max(prepared.routedRank_, entry.maxRank);
      const auto digest = [](const metal::MetalBuffer &view) {
        return weightDigest(std::span(static_cast<const uint8_t *>(view.contents()), view.sizeBytes()));
      };
      expertDigests += std::to_string(layer) + ":" + digest(entry.entries) + ":" + digest(entry.weights) + ";";
      // Only active layers transfer ownership to the target. Release unused
      // views before startup measures the retained Metal allocation.
      if (!entry.projectionMask) entry = {};
    }
    fingerprintMaterial += " experts " + weightDigest(expertDigests);
  }
  if (saved.bytes()) {
    prepared.saved_ = saved.prepare(device, device.baseEmbedding);
    const auto digest = [](const metal::MetalBuffer &view) {
      return weightDigest(std::span(static_cast<const uint8_t *>(view.contents()), view.sizeBytes()));
    };
    if (auto &head = prepared.saved_.head) {
      head->destination = ops::FloatOutput::Float32;
      const auto &segment = head->blocks().segments.front();
      prepared.bytes_ += segment.plane0.allocatedBytes();
      fingerprintMaterial += " saved head " + std::to_string(segment.formatId) + ":" + digest(segment.plane0);
    } else if (prepared.saved_.embedding) {
      prepared.bytes_ += prepared.saved_.embedding->plane0.allocatedBytes();
    } else if (prepared.saved_.embeddingLora) {
      prepared.bytes_ += prepared.saved_.embeddingLora->tokenRows.allocatedBytes();
    } else {
      prepared.bytes_ += prepared.saved_.embeddingTokens->rows.allocatedBytes();
    }
    if (const auto &embedding = prepared.saved_.embedding)
      fingerprintMaterial += " saved embedding " + digest(embedding->plane0);
    if (const auto &embed = prepared.saved_.embeddingLora) {
      fingerprintMaterial += " embedding factors " + std::to_string(embed->rank) + ":" +
                             digest(embed->tokenRows) + ":" + digest(embed->hiddenColumns);
      if (embed->magnitudes) fingerprintMaterial += " DoRA " + digest(embed->magnitudes);
    }
    if (const auto &tokens = prepared.saved_.embeddingTokens)
      fingerprintMaterial += " token rows " + digest(tokens->tokenIds) + ":" + digest(tokens->rows);
  }
  if (!layout.invocationTokens.empty()) {
    prepared.invocationTokens_ = layout.invocationTokens;
    const auto invocations = std::as_bytes(std::span(layout.invocationTokens));
    fingerprintMaterial += " invocation " +
        weightDigest(std::span(reinterpret_cast<const uint8_t *>(invocations.data()), invocations.size()));
  }
  if (!layout.addedTokens.empty()) {
    prepared.firstAddedToken_ = layout.firstAddedToken;
    prepared.addedTokens_ = layout.addedTokens;
    fingerprintMaterial += " tokenizer " + std::to_string(layout.firstAddedToken) + ":";
    for (const auto &token : layout.addedTokens)
      fingerprintMaterial += std::to_string(token.size()) + ":" + token;
  }
  prepared.fingerprint_ = weightDigest(fingerprintMaterial);
  const char *hash = prepared.fingerprint_.data();
  for (size_t i = 0; i < prepared.cacheKey_.size(); ++i)
    std::from_chars(hash + i * 16, hash + (i + 1) * 16, prepared.cacheKey_[i], 16);
  // Leave the all-zero and explicit-base keys to unadapted requests.
  prepared.cacheKey_[1] |= uint64_t{1} << 63;
  checkpoint.checkUnchanged();
  prepared.sourceFingerprint_ = std::move(sourceFingerprint);
  // Active updates own their views; an all-zero adapter retains no allocation.
  return prepared;
}

namespace {

ops::Projection &bindingProjection(std::span<const LoraLayerTargets> layers, ops::Projection &head,
                                   uint32_t layer, Target target) {
  if (auto *projection = ordinaryProjection(layers, head, layer, target)) return *projection;
  auto &moe = *layers[layer].moe;
  if (!moe.sharedLora) {
    moe.prepareSharedViews();
    moe.sharedLora = true;
  }
  return target == Target::SharedGate ? moe.sharedGateProjection
         : target == Target::SharedUp ? moe.sharedUpProjection
                                       : moe.sharedDownProjection;
}

} // namespace

void attachLoraAdapter(metal::MetalBackend &backend, std::span<const LoraLayerTargets> layers,
                       const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                       QwenTargetWeightsBase &weights, bool sharedExpert, LoraGdnHeads gdnHeads, bool geometryOnly,
                       float headBiasScale, ops::FloatOutput embeddingElement) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  auto prepared = prepareLoraAdapter(backend, layers, weights.logitsProjection, directory, layout, sharedExpert, gdnHeads,
                                     &weights.tokenEmbedding, geometryOnly, headBiasScale, embeddingElement);
  auto fingerprint = geometryOnly ? std::string{} :
      weightDigest(weights.manifestFingerprintSha256 + " lora " + prepared.fingerprint_);
  for (auto &update : prepared.updates_)
    bindingProjection(layers, weights.logitsProjection, update.key.first, update.key.second).lora =
        std::move(update.factors);
  for (uint32_t layer = 0; layer < prepared.routed_.size(); ++layer)
    if (prepared.routed_[layer].projectionMask)
      layers[layer].moe->routedLora = std::move(prepared.routed_[layer]);
  weights.startupSavedHead = std::move(prepared.saved_.head);
  weights.startupTokenizerSize = prepared.tokenizerSize();
  weights.startupSavedEmbedding = std::move(prepared.saved_.embedding);
  weights.startupEmbeddingLora = std::move(prepared.saved_.embeddingLora);
  weights.startupEmbeddingTokens = std::move(prepared.saved_.embeddingTokens);
  weights.startupTimeBias = std::move(prepared.timeBias_);
  for (auto &replacement : prepared.replacements_)
    bindingProjection(layers, weights.logitsProjection, replacement.key.first, replacement.key.second).replacement =
        std::move(replacement.weights);
  if (!geometryOnly) weights.manifestFingerprintSha256 = std::move(fingerprint);
  weights.actualAllocatedBytes += metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

} // namespace splash::model
