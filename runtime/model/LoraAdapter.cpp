#include "model/LoraAdapter.hpp"

#include "Bfloat16.hpp"
#include "metal/abi/Gguf.h"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace splash::model {

LoraAdapterLayout ggufLoraAdapterLayout(const GgufFile &file) {
  const GgufMetadata &metadata = file.metadata();
  if (metadata.stringValue("general.type") != "adapter" || metadata.stringValue("adapter.type") != "lora")
    throw WeightStoreError("GGUF file is not a LoRA adapter");
  LoraAdapterLayout layout;
  layout.ggufArchitecture = metadata.architecture();
  const auto alpha = metadata.floatValue("adapter.lora.alpha");
  const auto legacyAlpha = metadata.floatValue("adapter.lora_alpha");
  layout.alpha = alpha.value_or(legacyAlpha.value_or(0.0));
  if (layout.ggufArchitecture.empty() || !std::isfinite(layout.alpha) ||
      (file.hasMetadata("adapter.lora.alpha") && !alpha) ||
      (file.hasMetadata("adapter.lora_alpha") && !legacyAlpha) ||
      (alpha && legacyAlpha && *alpha != *legacyAlpha))
    throw WeightStoreError("invalid GGUF LoRA adapter architecture or alpha");
  if (file.hasMetadata("adapter.alora.invocation_tokens") || file.rotation())
    throw WeightStoreError("unsupported GGUF LoRA adapter activation or rotation");
  return layout;
}

namespace {

// The modules, in the order the attention's packed input holds q, its gates
// where they are a module of their own, k and v. That module is the
// attention's gate_proj and Gate the FFN's: their paths tell them apart.
enum class Module : uint32_t { Query, AttentionGate, Key, Value, AttentionOutput, Gate, Up, Down, GdnQkv, GdnZ,
                               GdnOut, SharedGate, SharedUp, SharedDown, GdnBeta, GdnAlpha, RoutedDown, PleValue, LmHead, Embedding };
constexpr std::string_view kModuleNames[] = {"self_attn.q_proj",       "self_attn.gate_proj",     "self_attn.k_proj",
                                             "self_attn.v_proj",       "self_attn.o_proj",        "mlp.gate_proj",
                                             "mlp.up_proj",            "mlp.down_proj",
                                             "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                                             "linear_attn.out_proj",   "mlp.shared_expert.gate_proj",
                                             "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
                                             "linear_attn.in_proj_b",  "linear_attn.in_proj_a", "mlp.experts.down_proj", "ple.value"};
constexpr uint32_t kModuleCount = sizeof(kModuleNames) / sizeof(kModuleNames[0]);
static_assert(kModuleCount == uint32_t(Module::LmHead));
constexpr std::string_view kA = ".lora_A.weight", kB = ".lora_B.weight";

// GGUF uses the base model's tensor names followed by .lora_a or .lora_b.
// Map those names to the same modules as a PEFT checkpoint.
constexpr std::string_view kGgufModuleNames[] = {"attn_q", "attn_gate", "attn_k", "attn_v", "attn_output",
    "ffn_gate", "ffn_up", "ffn_down", "attn_qkv", "attn_gate", "ssm_out", "ffn_gate_shexp", "ffn_up_shexp",
    "ffn_down_shexp", "ssm_beta", "ssm_alpha", "ffn_down_exps", "ple_value"};
static_assert(std::size(kGgufModuleNames) == kModuleCount);

std::string ggufModuleName(std::string_view name, std::string_view architecture) {
  const bool isA = name.ends_with(".weight.lora_a");
  if (!isA && !name.ends_with(".weight.lora_b"))
    throw WeightStoreError("unsupported GGUF LoRA adapter tensor: " + std::string(name));
  const std::string_view suffix = isA ? kA : kB;
  name.remove_suffix(sizeof(".weight.lora_a") - 1);
  if (name == "output") return "lm_head" + std::string(suffix);
  if (name == "token_embd") return "token_embd" + std::string(suffix);
  if (name.starts_with("blk.")) {
    const size_t dot = name.find('.', 4);
    if (dot != std::string_view::npos) {
      const auto stem = name.substr(dot + 1);
      for (uint32_t id = 0; id < kModuleCount; ++id) {
        if (stem != kGgufModuleNames[id]) continue;
        if (id == uint32_t(Module::AttentionGate) && architecture != "muse-glimmer") continue;
        if (id == uint32_t(Module::GdnZ) && architecture == "muse-glimmer") continue;
        return "layers." + std::string(name.substr(4, dot - 4)) + "." + std::string(kModuleNames[id]) +
               std::string(suffix);
      }
    }
  }
  throw WeightStoreError("unsupported GGUF LoRA adapter module: " + std::string(name));
}

// Both formats expose the same row-major A and B matrices to the planner.
class AdapterCheckpoint final {
public:
  AdapterCheckpoint(const std::filesystem::path &directory, const LoraAdapterLayout &layout) {
    if (layout.ggufArchitecture.empty()) {
      peft_ = std::make_unique<SafetensorsCheckpoint>(directory);
      return;
    }
    gguf_ = std::make_unique<OpenGguf>(std::vector{directory / "adapter.gguf"});
    const GgufFile &file = gguf_->file();
    const LoraAdapterLayout current = ggufLoraAdapterLayout(file);
    if (current.ggufArchitecture != layout.ggufArchitecture || current.alpha != layout.alpha)
      throw WeightStoreError("GGUF LoRA adapter metadata changed while loading");
    for (const GgufTensor &tensor : file.tensors()) {
      const std::string name = ggufModuleName(tensor.name, layout.ggufArchitecture);
      if ((tensor.dims.size() != 2 && tensor.dims.size() != 3) || (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
                                     tensor.type != ggml::kBF16 && tensor.type != ggml::kQ8_0))
        throw WeightStoreError("unsupported GGUF LoRA adapter tensor shape or type: " + tensor.name);
      std::vector<uint64_t> shape(tensor.dims.rbegin(), tensor.dims.rend());
      if (!tensors_.emplace(name, SourceTensor{&file.source(tensor.file), ggmlTypeName(tensor.type),
              std::move(shape), tensor.offset, tensor.bytes}).second)
        throw WeightStoreError("duplicate GGUF LoRA adapter tensor: " + tensor.name);
    }
  }

  [[nodiscard]] std::vector<std::string> names() const {
    if (peft_) return peft_->names("");
    std::vector<std::string> names;
    for (const auto &[name, tensor] : tensors_) names.push_back(name);
    return names;
  }
  [[nodiscard]] const SourceTensor &require(const std::string &name) const {
    return peft_ ? peft_->require(name) : tensors_.at(name);
  }
  void checkUnchanged() const {
    if (peft_) peft_->checkUnchanged();
    else gguf_->checkUnchanged();
  }

private:
  std::unique_ptr<SafetensorsCheckpoint> peft_;
  std::unique_ptr<OpenGguf> gguf_;
  std::map<std::string, SourceTensor> tensors_;
};
// PEFT saves a module of the model's name "<name>" as "base_model.model.<name>".
constexpr std::string_view kPeftPrefix = "base_model.model.";
// Each buffer view starts on a cache line.
constexpr uint64_t kAlignment = 64;

struct ModuleTensors final {
  std::string name;
  const SourceTensor *a = nullptr, *b = nullptr;
  // The module's own rank and scale (LoraAdapterLayout).
  uint32_t rank = 0;
  float scale = 0.0f;
};
// By layer and module.
using Modules = std::map<std::pair<uint32_t, uint32_t>, ModuleTensors>;

// The rank the updates run at: whole steps of the staged tile, the rows
// past the adapter's own of zeros.
constexpr uint32_t paddedRank(uint32_t rank) {
  return (rank + GGUF_STAGED_STEP - 1) / GGUF_STAGED_STEP * GGUF_STAGED_STEP;
}
uint64_t aligned(uint64_t bytes) { return (bytes + kAlignment - 1) / kAlignment * kAlignment; }

std::string_view moduleName(Module module) {
  const uint32_t index = static_cast<uint32_t>(module);
  return kModuleCount > index ? kModuleNames[index] : module == Module::Embedding ? "token_embd" : "lm_head";
}

// Keep the original expert weights and attach the update to a dense view.
ops::Projection sharedProjection(const ops::QuantizedSegment &segment) {
  return ops::Projection(segment.outputSize, segment.inputSize, ops::BlockWeights{{segment}});
}

// Whether `key` matches `name` as PEFT's get_pattern_key matches one,
// re.match(r"(.*\.)?(key)$", name): a key holds letters, digits, '_' and
// '.' alone (describeLoraAdapter), so it matches the end of the name its
// length long, each '.' of it any character, where that end is the whole
// name or follows a '.'.
bool patternMatches(std::string_view key, std::string_view name) {
  if (key.size() > name.size()) return false;
  const size_t at = name.size() - key.size();
  if (at && name[at - 1] != '.') return false;
  for (size_t i = 0; i < key.size(); ++i)
    if (key[i] != '.' && key[i] != name[at + i]) return false;
  return true;
}

// The value of the pattern key that matches `name` (patternMatches); none
// where no key does. Keys that match with different values refuse the
// adapter: PEFT takes the first in the file's order, which the config's
// dictionary does not keep.
template <class Value>
std::optional<Value> patternValue(const std::map<std::string, Value> &pattern, const std::string &name,
                                  std::string_view what) {
  std::optional<Value> result;
  std::string first;
  for (const auto &[key, value] : pattern) {
    if (!patternMatches(key, name)) continue;
    if (result && *result != value)
      throw WeightStoreError("LoRA adapter's " + std::string(what) + " keys " + first + " and " + key +
                             " both match " + name + " with different values");
    if (!result) first = key;
    result = value;
  }
  return result;
}

// The modules Splash applies, as a refusal names them.
std::string appliedModules() {
  std::string text = "lm_head";
  for (const std::string_view module : kModuleNames) text += ", " + std::string(module);
  return text;
}

// Tensors' names as a refusal lists them: each decoder layer's of one name
// once, its layer as N and the layers after it, A and B as one.
std::string strayNames(const std::vector<std::string> &names) {
  std::map<std::string, std::vector<uint32_t>> grouped;
  for (std::string name : names) {
    for (const std::string_view side : {".lora_A.", ".lora_B."})
      if (const size_t at = name.find(side); at != std::string::npos) name.replace(at, side.size(), ".lora_A|B.");
    const size_t layers = name.rfind("layers.");
    uint32_t layer = 0;
    // The layer's digits, past "layers." where the name has it.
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
Modules indexModules(const AdapterCheckpoint &checkpoint, const LoraAdapterLayout &layout) {
  Modules modules;
  std::vector<std::string> strays;
  const bool gguf = !layout.ggufArchitecture.empty();
  for (const std::string &text : checkpoint.names()) {
    const std::string_view name = text;
    const bool isA = name.ends_with(kA);
    if (!isA && !name.ends_with(kB)) {
      strays.push_back(text);
      continue;
    }
    const std::string_view stem = name.substr(0, name.size() - kA.size());
    // PEFT wraps the model once. Match complete decoder paths, so neither a
    // vision tower nor a prediction head can supply the text model's weights.
    const std::string peftName(stem.starts_with(kPeftPrefix) ? stem.substr(kPeftPrefix.size()) : stem);
    const bool lmHead = peftName == "lm_head";
    const bool embedding = gguf && peftName == "token_embd";
    std::string_view path = peftName;
    if (path.starts_with("model.language_model.")) path.remove_prefix(sizeof("model.language_model.") - 1);
    else if (path.starts_with("model.")) path.remove_prefix(sizeof("model.") - 1);
    const size_t dot = path.starts_with("layers.") ? path.find('.', 7) : std::string_view::npos;
    uint32_t layer = 0;
    Module module = embedding ? Module::Embedding : Module::LmHead;
    bool named = lmHead || embedding;
    if (!named && dot != std::string_view::npos) {
      const auto found = std::find(std::begin(kModuleNames), std::end(kModuleNames), path.substr(dot + 1));
      const auto parsed = std::from_chars(path.data() + 7, path.data() + dot, layer);
      if (found != std::end(kModuleNames) && parsed.ec == std::errc{} && parsed.ptr == path.data() + dot) {
        module = static_cast<Module>(found - kModuleNames);
        named = true;
      }
    }
    if (!named || (!gguf && (module == Module::RoutedDown || module == Module::PleValue))) {
      strays.push_back(text);
      continue;
    }
    // The module's rank and alpha, by the name PEFT matched its patterns
    // against: the model's own, past the prefix PEFT saves it under.
    const SourceTensor &tensor = checkpoint.require(text);
    const size_t dimensions = module == Module::RoutedDown ? 3 : 2;
    const size_t rankAxis = module == Module::Embedding ? 1 : dimensions - (isA ? 2 : 1);
    const uint64_t tensorRank = tensor.shape.size() == dimensions ? tensor.shape[rankAxis] : 0;
    if (gguf && (!tensorRank || tensorRank > LoraAdapterLayout::kMaximumRank))
      throw WeightStoreError("invalid GGUF LoRA adapter rank: " + text);
    const uint32_t rank = gguf ? static_cast<uint32_t>(tensorRank)
                               : patternValue(layout.rankPattern, peftName, "rank_pattern").value_or(layout.rank);
    const std::optional<double> alpha = patternValue(layout.alphaPattern, peftName, "alpha_pattern");
    const float scale = gguf ? (layout.alpha == 0.0 ? 1.0f : static_cast<float>(layout.alpha / rank))
                        : rank == layout.rank && !alpha
                            ? layout.scale
                            : static_cast<float>(alpha.value_or(layout.alpha) /
                                                 (layout.rsLora ? std::sqrt(double(rank)) : double(rank)));
    if (!std::isfinite(scale) || (gguf ? scale == 0.0f : scale <= 0.0f))
      throw WeightStoreError(std::string("LoRA adapter module's scale is not a ") +
                             (gguf ? "nonzero finite float: " : "positive finite float: ") + std::string(name));
    if (tensor.shape.size() != dimensions || tensor.shape[rankAxis] != rank ||
        (tensor.dtype != "F32" && tensor.dtype != "F16" && tensor.dtype != "BF16" && !(gguf && tensor.dtype == "Q8_0")))
      throw WeightStoreError("LoRA adapter tensor is not a float matrix of its module's rank " + std::to_string(rank) +
                             ": " + std::string(name));
    ModuleTensors &tensors = modules[{layer, static_cast<uint32_t>(module)}];
    const SourceTensor *&slot = isA ? tensors.a : tensors.b;
    if (slot)
      throw WeightStoreError("LoRA adapter holds duplicate " + std::string(isA ? "A" : "B") + " tensor for layer " +
                             std::to_string(layer) + " " + std::string(moduleName(module)));
    // Both tensors must match the same PEFT name, hence the same rank and alpha patterns.
    if (!tensors.name.empty() && tensors.name != peftName)
      throw WeightStoreError("LoRA adapter A and B name different modules: " + tensors.name + " and " + peftName);
    if (gguf && tensors.rank && tensors.rank != rank)
      throw WeightStoreError("GGUF LoRA adapter A and B have different ranks: " + text);
    tensors.name = peftName;
    slot = &tensor;
    tensors.rank = rank;
    tensors.scale = scale;
  }
  if (!strays.empty())
    throw WeightStoreError("LoRA adapter holds " + std::to_string(strays.size()) +
                           " tensors that are no A or B of a module Splash applies (" + appliedModules() +
                           ", each of a decoder layer but lm_head): " + strayNames(strays));
  for (const auto &[key, tensors] : modules)
    if (!tensors.a || !tensors.b)
      throw WeightStoreError("LoRA adapter module has no " + std::string(tensors.a ? "B" : "A") + ": layer " +
                             std::to_string(key.first) + " " +
                             std::string(moduleName(static_cast<Module>(key.second))));
  if (modules.empty()) throw WeightStoreError("LoRA adapter holds no modules");
  return modules;
}

bool sharedModule(uint32_t module) {
  return module == uint32_t(Module::SharedGate) || module == uint32_t(Module::SharedUp) ||
         module == uint32_t(Module::SharedDown);
}

// The projections of a layer a module updates, each one ops::ProjectionLora.
enum class Target : uint32_t { AttentionInput, AttentionOutput, Gate, Up, Down, GdnInput, GdnOutput, SharedGate,
                               SharedUp, SharedDown, Head, RoutedDown, PleValue, Embedding };
// A module's projection, the slot of its update there, the slots in the order
// of the projection's rows they update, and the segment of `shapes` it
// updates. Modules of one slot share it, one's rows after another's in the
// modules' order and their ranks together: a GDN's b and then its a, and an
// attention's queries and then its gates where those are a module of their
// own.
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
  case Module::RoutedDown: return {Target::RoutedDown, 0, &L::routedDown};
  case Module::PleValue: return {Target::PleValue, 0, &L::pleValue};
  case Module::Embedding: return {Target::Embedding, 0, nullptr};
  case Module::LmHead: return {Target::Head, 0, nullptr};
  }
  return {Target::Head, 0, nullptr};
}

// A module's part of a projection's update: its A's rows from `rankOffset`
// of the update's t, its B's rows from `rowOffset` of its slot.
struct Part final {
  uint32_t layer = 0;
  Module module = Module::LmHead;
  ModuleTensors tensors;
  uint32_t rowOffset = 0, rankOffset = 0;
};
// A slot of a projection's update: of the projection's rows from `firstRow`,
// `rows` of them, and of its parts' ranks together.
struct SlotPlan final {
  size_t slot = 0;
  uint32_t firstRow = 0, rows = 0;
  std::vector<Part> parts;
  [[nodiscard]] uint32_t rank() const noexcept {
    uint32_t sum = 0;
    for (const Part &part : parts) sum += part.tensors.rank;
    return sum;
  }
};
// A projection's update: of `inputs`, at the padded rank of its largest slot.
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
  return module == Module::LmHead || module == Module::Embedding ? std::string(moduleName(module))
                                  : "layer " + std::to_string(layer) + " " + std::string(moduleName(module));
}

// The adapter's updates over a target of `shapes`, each module mapped whole
// to the rows it updates; any module that does not refuses the adapter.
// The projections in the order of their first module, which lays the buffer
// out and so the fingerprint the same way at every start.
std::vector<UpdatePlan> planUpdates(const Modules &modules, const LoraTargetShapes &shapes) {
  std::vector<UpdatePlan> plans;
  for (const auto &[key, tensors] : modules) {
    const auto [layer, moduleId] = key;
    const Module module = static_cast<Module>(moduleId);
    const std::string where = label(layer, module);
    const Place at = place(module);
    LoraSegment segment = module == Module::Embedding ? shapes.embedding : shapes.head;
    // Where the module's rows lie in its projection: its slot's first row,
    // after the rows of the slots before it; its own first row there, after
    // the slot's modules before it; and the rows of the slot's modules
    // together.
    uint32_t firstRow = 0, rowOffset = 0, sharedRows = segment.rows;
    if (module != Module::LmHead && module != Module::Embedding) {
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
    const bool half = module == Module::GdnBeta || module == Module::GdnAlpha;
    const uint32_t slotRows = half ? static_cast<uint32_t>(gguf::tiledRows(sharedRows)) : sharedRows;
    const bool routed = module == Module::RoutedDown;
    const bool embedding = module == Module::Embedding;
    const bool matches = routed ? tensors.a->shape[0] == segment.planes && tensors.b->shape[0] == segment.planes &&
                                      tensors.a->shape[2] == segment.inputs && tensors.b->shape[1] == segment.rows
                         : embedding ? tensors.a->shape[0] == segment.rows && tensors.b->shape[0] == segment.inputs
                                     : tensors.a->shape[1] == segment.inputs && tensors.b->shape[0] == segment.rows;
    if (!matches || (!routed && !embedding && ((half ? sharedRows : segment.rows) % GGUF_STAGED_COLUMNS ||
                                               segment.inputs % 32)))
      throw WeightStoreError("LoRA adapter module does not match its projection of " + std::to_string(segment.rows) +
                             " x " + std::to_string(segment.inputs) + ": " + where);
    const uint32_t planLayer = module == Module::LmHead || embedding ? 0 : layer;
    auto of = std::find_if(plans.begin(), plans.end(),
                           [&](const UpdatePlan &p) { return p.layer == planLayer && p.target == at.target; });
    if (of == plans.end()) of = plans.insert(plans.end(), {planLayer, at.target, segment.inputs, {}});
    auto slot = std::find_if(of->slots.begin(), of->slots.end(), [&](const SlotPlan &s) { return s.slot == at.slot; });
    if (slot == of->slots.end()) slot = of->slots.insert(of->slots.end(), {at.slot, firstRow, slotRows, {}});
    const uint32_t rankOffset = slot->rank();
    slot->parts.push_back({layer, module, tensors, rowOffset, rankOffset});
  }
  return plans;
}

// The bytes of the adapter's A and B rows: one buffer, each view aligned.
uint64_t adapterBytes(const std::vector<UpdatePlan> &plans) {
  uint64_t bytes = 0;
  for (const UpdatePlan &plan : plans) {
    if (plan.target == Target::RoutedDown || plan.target == Target::Embedding) {
      const ModuleTensors &tensors = plan.slots.front().parts.front().tensors;
      for (const SourceTensor *tensor : {tensors.a, tensors.b}) {
        uint64_t count = 1;
        for (const uint64_t dimension : tensor->shape) count *= dimension;
        bytes += aligned(count * sizeof(float));
      }
      continue;
    }
    const uint32_t rank = plan.rank();
    bytes += aligned(plan.slots.size() * uint64_t{rank} * plan.inputs * sizeof(uint16_t));
    for (const SlotPlan &slot : plan.slots) bytes += aligned(uint64_t{slot.rows} * rank * sizeof(uint16_t));
  }
  return bytes;
}

// The tensor's values.
std::vector<float> values(const SourceTensor &tensor) {
  std::vector<uint8_t> bytes(tensor.bytes);
  tensor.read(0, bytes);
  uint64_t count = 1;
  for (const uint64_t dimension : tensor.shape) count *= dimension;
  std::vector<float> result(count);
  if (tensor.dtype == "F32") {
    std::memcpy(result.data(), bytes.data(), bytes.size());
  } else if (tensor.dtype == "Q8_0") {
    // Each GGML Q8_0 block stores an F16 scale then 32 signed codes.
    for (uint64_t i = 0; i < count / 32; ++i) {
      const uint8_t *block = bytes.data() + i * 34;
      uint16_t scaleBits;
      std::memcpy(&scaleBits, block, sizeof(scaleBits));
      const float scale = widenFloat16(scaleBits, true);
      for (uint64_t j = 0; j < 32; ++j)
        result[i * 32 + j] = scale * std::bit_cast<int8_t>(block[2 + j]);
    }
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

// bf16, rounded to nearest even; finite values that round past the largest
// finite bf16 saturate instead of becoming infinities.
uint16_t bf16(float value) {
  if (!std::isfinite(value))
    throw WeightStoreError("LoRA adapter scaled value overflowed float range");
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t rounded = (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
  if ((rounded & 0x7FFFu) >= 0x7F80u) return static_cast<uint16_t>((bits >> 16 & 0x8000u) | 0x7F7Fu);
  return static_cast<uint16_t>(rounded);
}

// A's rows [rank][value heads * head dimension] with each row's value heads
// moved from the grouped order (h = key head * heads per key + value head)
// to the tiled one, h at (h % heads per key) * key heads + h / heads per key
// (ops::GdnHeadOrder).
std::vector<float> tiledColumns(const std::vector<float> &a, uint32_t rank, LoraGdnHeads heads) {
  const uint32_t perKey = heads.valueHeads / heads.keyHeads, width = heads.valueHeads * heads.headDimension;
  std::vector<float> result(a.size());
  for (uint32_t row = 0; row < rank; ++row)
    for (uint32_t h = 0; h < heads.valueHeads; ++h) {
      const uint32_t to = (h % perKey) * heads.keyHeads + h / perKey;
      std::copy_n(a.begin() + uint64_t{row} * width + uint64_t{h} * heads.headDimension, heads.headDimension,
                  result.begin() + uint64_t{row} * width + uint64_t{to} * heads.headDimension);
    }
  return result;
}

// GGUF's Qwen converters tile V heads. The engine's input projections use
// grouped rows regardless of source; its output projection can use either
// order. GGUF Muse Glimmer query/key rows are paired for interleaved RoPE.
void reorderGgufUpdate(std::vector<float> &a, std::vector<float> &b, const Part &part,
                       const LoraAdapterLayout &layout, LoraGdnHeads heads, ops::GdnHeadOrder outputOrder) {
  const uint32_t rank = part.tensors.rank;
  if (layout.ggufArchitecture == "muse-glimmer" && (part.module == Module::Query || part.module == Module::Key)) {
    const uint32_t head = layout.attentionHeadDimension;
    if (!head || head % 2 || b.size() % (uint64_t{rank} * head))
      throw WeightStoreError("invalid GGUF LoRA attention head dimensions");
    std::vector<float> paired = b;
    for (size_t row = 0; row < b.size() / rank; ++row) {
      const size_t at = row % head, half = head / 2;
      const size_t source = row - at + (at < half ? 2 * at : 2 * (at - half) + 1);
      std::copy_n(paired.begin() + source * rank, rank, b.begin() + row * rank);
    }
  }
  const bool output = part.module == Module::GdnOut;
  const bool matrixRows = part.module == Module::GdnQkv || part.module == Module::GdnZ;
  const bool scalarRows = part.module == Module::GdnBeta || part.module == Module::GdnAlpha;
  if (!output && !matrixRows && !scalarRows) return;
  if (!heads.keyHeads || !heads.valueHeads || heads.valueHeads % heads.keyHeads || !heads.headDimension)
    throw WeightStoreError("invalid GGUF LoRA GDN head dimensions");
  const uint32_t perKey = heads.valueHeads / heads.keyHeads;
  if (output) {
    if (a.size() != uint64_t{rank} * heads.valueHeads * heads.headDimension)
      throw WeightStoreError("invalid GGUF LoRA GDN output dimensions");
    if (outputOrder == ops::GdnHeadOrder::Grouped)
      a = tiledColumns(a, rank, {perKey, heads.valueHeads, heads.headDimension});
    return;
  }
  const uint32_t headRows = scalarRows ? 1 : heads.headDimension;
  const size_t rowCount = b.size() / rank;
  const size_t valueRows = uint64_t{heads.valueHeads} * headRows;
  if (rowCount < valueRows || (part.module != Module::GdnQkv && rowCount != valueRows))
    throw WeightStoreError("invalid GGUF LoRA GDN value rows");
  const size_t first = rowCount - valueRows;
  std::vector<float> tiled = b;
  for (uint32_t h = 0; h < heads.valueHeads; ++h) {
    const uint32_t from = (h % perKey) * heads.keyHeads + h / perKey;
    std::copy_n(tiled.begin() + (first + uint64_t{from} * headRows) * rank, uint64_t{headRows} * rank,
                b.begin() + (first + uint64_t{h} * headRows) * rank);
  }
}

} // namespace

LoraTargetShapes loraTargetShapes(const QwenTargetDimensions &g, bool sharedExpert) {
  LoraTargetShapes shapes;
  shapes.layers.resize(g.layers);
  const uint32_t hidden = g.hiddenSize, valueRows = g.gdnValueHeads * g.gdnHeadDimension;
  for (uint32_t index = 0; index < g.layers; ++index) {
    LoraTargetShapes::Layer &layer = shapes.layers[index];
    if (g.isFullAttentionLayer(index)) {
      const uint32_t kvRows = g.attentionKvHeads * g.attentionHeadDimension;
      // Its queries' module holds each head's gates after its queries, or
      // its gates are a module of their own, a row a query row, whose rows
      // follow every head's queries (Muse Glimmer's self_attn.gate_proj).
      const bool gateModule = g.attentionGate && g.attentionGatesAfterQueries;
      layer.query = {(g.attentionGate && !gateModule ? 2u : 1u) * g.attentionWidth, hidden};
      if (gateModule) layer.attentionGate = {g.attentionWidth, hidden};
      layer.key = layer.value = {kvRows, hidden};
      layer.attentionOutput = {hidden, g.attentionWidth};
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
      layer.routedDown = {hidden, g.expertIntermediateSize, g.experts};
    }
    if (g.isMoeLayer(index) && sharedExpert) {
      layer.sharedGate = layer.sharedUp = {g.expertIntermediateSize, hidden};
      layer.sharedDown = {hidden, g.expertIntermediateSize};
    }
    if (g.pleNgram && index == g.pleLayer) layer.pleValue = {hidden, g.pleWidth()};
  }
  shapes.head = {g.vocabularySize, hidden};
  shapes.embedding = shapes.head;
  return shapes;
}

LoraTargetShapes loraTargetShapes(std::span<const LoraLayerTargets> layers, const ops::Projection &head,
                                  bool sharedExpert, LoraGdnHeads gdnHeads, const ops::EmbeddingWeights *embedding) {
  const auto of = [](const ops::Projection *projection, size_t segment) {
    if (!projection || segment >= projection->blocks().segments.size()) return LoraSegment{};
    return LoraSegment{projection->blocks().segments[segment].outputSize, projection->inputSize};
  };
  // The rows [first, first + rows) of a projection where one of its segments
  // holds them all, and its segment that begins at a row; none otherwise.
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
  for (const LoraLayerTargets &targets : layers) {
    LoraTargetShapes::Layer &layer = shapes.layers.emplace_back();
    if (const uint32_t gates = targets.attentionInput ? targets.attentionGateRows : 0) {
      // Its gates are a module of their own, a row a query row: the packed
      // input holds the queries' rows and then the gates', in one segment or
      // in two as their image holds them, before its keys' segment and its
      // values'.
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
    layer.attentionOutput = of(targets.attentionOutput, 0);
    layer.gate = of(targets.gate, 0);
    layer.up = of(targets.up, 0);
    layer.down = of(targets.down, 0);
    layer.gdnQkv = of(targets.gdnInput, 0);
    layer.gdnZ = of(targets.gdnInput, 1);
    // b's rows, then a's, of the segment the loaders write beta | alpha in,
    // as is or padded to whole tiles.
    const LoraSegment ab = of(targets.gdnInput, 2);
    const uint32_t heads = gdnHeads.valueHeads;
    if (heads && ab.rows >= 2 * heads && ab.rows <= gguf::tiledRows(2 * heads) && ab.rows % GGUF_STAGED_COLUMNS == 0)
      layer.gdnBeta = layer.gdnAlpha = {heads, ab.inputs};
    layer.gdnOutput = of(targets.gdnOutput, 0);
    layer.pleValue = of(targets.pleValue, 0);
    if (targets.moe) {
      const ops::BlockMoeWeights &moe = *targets.moe;
      if (moe.slots && moe.down.routed.outputSize % moe.slots == 0)
        layer.routedDown = {moe.down.routed.outputSize / moe.slots, moe.down.routed.inputSize, moe.router.outputSize};
    }
    if (targets.moe && sharedExpert) {
      const ops::BlockMoeWeights &moe = *targets.moe;
      layer.sharedGate = {moe.gate.shared.outputSize, moe.gate.shared.inputSize};
      layer.sharedUp = {moe.up.shared.outputSize, moe.up.shared.inputSize};
      layer.sharedDown = {moe.down.shared.outputSize, moe.down.shared.inputSize};
    }
  }
  shapes.head = of(&head, 0);
  if (embedding) shapes.embedding = {embedding->outputSize, embedding->inputSize};
  return shapes;
}

uint64_t loraAdapterBytes(const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                          const LoraTargetShapes &shapes) {
  const AdapterCheckpoint checkpoint(directory, layout);
  return adapterBytes(planUpdates(indexModules(checkpoint, layout), shapes));
}

void attachLoraAdapter(metal::MetalBackend &backend, std::span<const LoraLayerTargets> layers,
                       const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                       QwenTargetWeightsBase &weights, bool sharedExpert, LoraGdnHeads gdnHeads) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const AdapterCheckpoint checkpoint(directory, layout);
  // The checks loraAdapterBytes made before the weights loaded, against the
  // projections they loaded as.
  const std::vector<UpdatePlan> plans = planUpdates(
      indexModules(checkpoint, layout), loraTargetShapes(layers, weights.logitsProjection, sharedExpert, gdnHeads, &weights.tokenEmbedding));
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
  // The fingerprint includes the modules and ranks dividing the buffer, even for zero updates.
  std::string modules;
  metal::MetalBuffer buffer = backend.allocateBuffer(adapterBytes(plans), metal::BufferStorage::Shared, "lora adapter");
  auto *base = static_cast<uint8_t *>(buffer.contents());
  std::memset(base, 0, buffer.sizeBytes());
  // The projection a plan updates; a shared expert's the projections of its
  // segments (sharedProjection).
  const auto projectionOf = [&](const UpdatePlan &plan) -> ops::Projection & {
    if (plan.target == Target::Head) return weights.logitsProjection;
    const LoraLayerTargets &layer = layers[plan.layer];
    switch (plan.target) {
    case Target::AttentionInput: return *layer.attentionInput;
    case Target::AttentionOutput: return *layer.attentionOutput;
    case Target::Gate: return *layer.gate;
    case Target::Up: return *layer.up;
    case Target::Down: return *layer.down;
    case Target::GdnInput: return *layer.gdnInput;
    case Target::GdnOutput: return *layer.gdnOutput;
    case Target::PleValue: return *layer.pleValue;
    default: break;
    }
    ops::BlockMoeWeights &moe = *layer.moe;
    if (!moe.sharedLora) {
      moe.sharedGateProjection = sharedProjection(moe.gate.shared);
      moe.sharedUpProjection = sharedProjection(moe.up.shared);
      moe.sharedDownProjection = sharedProjection(moe.down.shared);
      moe.sharedLora = true;
    }
    return plan.target == Target::SharedGate ? moe.sharedGateProjection
           : plan.target == Target::SharedUp ? moe.sharedUpProjection
                                             : moe.sharedDownProjection;
  };
  uint64_t offset = 0;
  const auto take = [&](uint64_t size) {
    const metal::MetalBuffer view = backend.view(buffer, offset, size);
    offset += aligned(size);
    return view;
  };
  for (const UpdatePlan &plan : plans) {
    if (plan.target == Target::RoutedDown || plan.target == Target::Embedding) {
      const Part &part = plan.slots.front().parts.front();
      const ModuleTensors &tensors = part.tensors;
      const auto store = [&](const SourceTensor &tensor) {
        const std::vector<float> data = values(tensor);
        const auto view = take(data.size() * sizeof(float));
        std::memcpy(view.contents(), data.data(), data.size() * sizeof(float));
        return view;
      };
      ops::IndexedLora update{store(*tensors.a), store(*tensors.b), tensors.rank, tensors.scale};
      modules += label(part.layer, part.module) + ":" + std::to_string(tensors.rank) + ":" +
                 std::to_string(std::bit_cast<uint32_t>(tensors.scale)) + ";";
      if (plan.target == Target::Embedding)
        weights.tokenEmbedding.lora = std::move(update);
      else
        layers[plan.layer].moe->routedDownLora = std::move(update);
      continue;
    }
    const uint32_t inputSize = plan.inputs, slots = static_cast<uint32_t>(plan.slots.size()), rank = plan.rank();
    ops::Projection *projection = nullptr;
    ops::ProjectionLora update;
    update.rank = rank;
    update.slots = slots;
    // The slots' A one after another; the views are of whole slots, so the
    // padding of each lies between them.
    const uint64_t aBytes = uint64_t{rank} * inputSize * sizeof(uint16_t);
    const uint64_t aOffset = offset;
    offset += aligned(slots * aBytes);
    for (uint32_t index = 0; index < slots; ++index) {
      const SlotPlan &slot = plan.slots[index];
      bool active = false;
      const uint64_t rowBytes = uint64_t{rank} * sizeof(uint16_t);
      const metal::MetalBuffer bView = take(slot.rows * rowBytes);
      auto *bRows = static_cast<uint16_t *>(bView.contents());
      auto *aRows = reinterpret_cast<uint16_t *>(base + aOffset + index * aBytes);
      for (const Part &part : slot.parts) {
        const ModuleTensors &tensors = part.tensors;
        const uint32_t moduleRank = tensors.rank, outputSize = static_cast<uint32_t>(tensors.b->shape[0]);
        std::vector<float> a = values(*tensors.a), b = values(*tensors.b);
        modules += label(part.layer, part.module) + ":" + std::to_string(moduleRank) + ";";
        // A GDN's b and a can share a slot. Keep both sides of a zero update
        // zero there: a large unused A x could overflow before its zero B is applied.
        const bool zeroA = std::ranges::all_of(a, [](float v) { return v == 0; });
        if (zeroA || std::ranges::all_of(b, [](float v) { return v == 0; })) {
          const auto &other = zeroA ? b : a;
          modules += zeroA ? "A0:" : "B0:";
          modules += weightDigest({reinterpret_cast<const uint8_t *>(other.data()), other.size() * sizeof(float)});
          continue;
        }
        active = true;
          if (!layout.ggufArchitecture.empty()) {
            const auto order = plan.target == Target::Head ? ops::GdnHeadOrder::Grouped : layers[part.layer].gdnOutputOrder;
            reorderGgufUpdate(a, b, part, layout, gdnHeads, order);
          } else if (part.module == Module::GdnOut && layers[part.layer].gdnOutputOrder == ops::GdnHeadOrder::Tiled)
          a = tiledColumns(a, moduleRank, gdnHeads);
        // Split the scale using a power of two to keep B normalized.
        // Compute in double and bound the exponent for extreme scales.
        double peak = 0.0;
        for (const float value : b) peak = std::max(peak, std::abs(double(value) * double(tensors.scale)));
        int exponent = 0;
        static_cast<void>(std::frexp(peak, &exponent));
        exponent = std::clamp(exponent, -120, 120);
        const double bScale = std::ldexp(double(tensors.scale), -exponent), aScale = std::ldexp(1.0, exponent);
        for (uint64_t i = 0; i < uint64_t{moduleRank} * inputSize; ++i)
          aRows[uint64_t{part.rankOffset} * inputSize + i] = bf16(static_cast<float>(double(a[i]) * aScale));
        for (uint32_t row = 0; row < outputSize; ++row)
          for (uint32_t j = 0; j < moduleRank; ++j)
            bRows[uint64_t{part.rowOffset + row} * rank + part.rankOffset + j] =
                bf16(static_cast<float>(double(b[uint64_t{row} * moduleRank + j]) * bScale));
      }
      if (active) {
        if (!projection) {
          projection = &projectionOf(plan);
          update.segments.resize(projection->blocks().segments.size());
        }
        // The projection's segments that begin in the slot's rows, one, or
        // the two an image holds an attention's queries and gates in, read
        // its B from their own first row on.
        const auto &segments = projection->blocks().segments;
        for (size_t s = 0; s < segments.size(); ++s) {
          const uint32_t row = segments[s].columnOffset;
          if (row < slot.firstRow || row - slot.firstRow >= slot.rows) continue;
          const uint64_t skip = (row - slot.firstRow) * rowBytes;
          update.segments[s] = {skip ? backend.view(bView, skip, bView.sizeBytes() - skip) : bView, index};
        }
      }
    }
    if (!projection) continue;
    update.a = ops::QuantizedSegment::rows(GGUF_FMT_BF16, slots * rank, inputSize,
                                           backend.view(buffer, aOffset, slots * aBytes));
    projection->lora = std::move(update);
  }
  checkpoint.checkUnchanged();
  weights.manifestFingerprintSha256 =
      weightDigest(weights.manifestFingerprintSha256 + " lora " + weightDigest(modules) + " " +
                   weightDigest(std::span(static_cast<const uint8_t *>(base), buffer.sizeBytes())));
  // Active projections own their views. A wholly inactive adapter retains no allocation.
  buffer = {};
  weights.actualAllocatedBytes += metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

} // namespace splash::model
