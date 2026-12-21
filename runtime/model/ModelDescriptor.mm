#include "ModelDescriptor.hpp"
#include "GgufImage.hpp"
#include "GgufTarget.hpp"
#include "SafetensorsImage.hpp"
#include "SafetensorsTarget.hpp"
#include "VisionLoader.hpp"
#include "WeightStore.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/PagedAttention.h"
#include "metal/abi/Vision.h"
#include "ops/MoE.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace splash::model {
namespace {

// A model's records and configurations are kilobytes of JSON: a file past
// this is not one and is not read.
constexpr uint64_t kMaximumJsonBytes = 1 << 20;

// The bytes of the file at `path`, which errors name as `label`.
NSData *readFile(const std::filesystem::path &path, std::string_view label) {
  NSString *nativePath = [NSString stringWithUTF8String:path.c_str()];
  if (!nativePath)
    throw std::invalid_argument(std::string(label) +
                                " path is not representable");
  NSError *readError = nil;
  NSData *data = [NSData dataWithContentsOfFile:nativePath
                                        options:0
                                          error:&readError];
  if (!data) {
    const char *description = readError.localizedDescription.UTF8String;
    throw std::invalid_argument("could not read " + std::string(label) +
                                ": " +
                                (description ? description
                                             : "unknown read error"));
  }
  return data;
}

// The SHA-256 of the file at `path` (weightDigest).
std::string fileDigest(const std::filesystem::path &path, std::string_view label) {
  NSData *data = readFile(path, label);
  return weightDigest(std::span<const uint8_t>(static_cast<const uint8_t *>(data.bytes), data.length));
}

// The JSON object of the file at path; with sha256, the SHA-256 of its bytes
// too.
NSDictionary *readObject(const std::filesystem::path &path,
                         std::string_view label, std::string *sha256 = nullptr) {
  std::error_code sizeError;
  const uintmax_t bytes = std::filesystem::file_size(path, sizeError);
  if (!sizeError && bytes > kMaximumJsonBytes)
    throw std::invalid_argument(std::string(label) + " exceeds " +
                                std::to_string(kMaximumJsonBytes) + " bytes");
  NSData *data = readFile(path, label);
  if (sha256)
    *sha256 = weightDigest(std::span<const uint8_t>(static_cast<const uint8_t *>(data.bytes), data.length));
  NSError *parseError = nil;
  id value = [NSJSONSerialization JSONObjectWithData:data
                                             options:0
                                               error:&parseError];
  if (![value isKindOfClass:[NSDictionary class]]) {
    const char *description = parseError.localizedDescription.UTF8String;
    throw std::invalid_argument("could not parse " + std::string(label) +
                                ": " +
                                (description ? description
                                             : "expected a JSON object"));
  }
  return static_cast<NSDictionary *>(value);
}

NSDictionary *requireObject(NSDictionary *object, NSString *key,
                            std::string_view label) {
  id value = object[key];
  if (![value isKindOfClass:[NSDictionary class]])
    throw std::invalid_argument(std::string(label) + " must be an object");
  return static_cast<NSDictionary *>(value);
}

NSArray *requireArray(NSDictionary *object, NSString *key,
                      std::string_view label) {
  id value = object[key];
  if (![value isKindOfClass:[NSArray class]])
    throw std::invalid_argument(std::string(label) + " must be an array");
  return static_cast<NSArray *>(value);
}

std::string requireString(NSDictionary *object, NSString *key,
                          std::string_view label) {
  id value = object[key];
  if (![value isKindOfClass:[NSString class]])
    throw std::invalid_argument(std::string(label) + " must be a string");
  const char *text = static_cast<NSString *>(value).UTF8String;
  if (!text || !*text)
    throw std::invalid_argument(std::string(label) + " must not be empty");
  return text;
}

// A value that is not the runtime's is refused naming its source, what the
// model was installed from or the assembly's own record, beside the runtime:
// "mismatch: safetensors 47, runtime 48".
void requireEqual(std::string_view actual, std::string_view expected,
                  std::string_view source, std::string_view label) {
  if (actual != expected) {
    throw std::invalid_argument(std::string(label) + " mismatch: " + std::string(source) +
                                " " + std::string(actual) + ", runtime " +
                                std::string(expected));
  }
}

// The one rule every number of a record or configuration is read by: a JSON
// number, never a boolean.
NSNumber *requireNumber(id value, std::string_view label) {
  if (![value isKindOfClass:[NSNumber class]] ||
      CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
    throw std::invalid_argument(std::string(label) + " must be a number");
  return value;
}

// A number equal to the value expected. A config saved from Python may write
// a whole number as a float, rope_theta=1e7 as 10000000.0, which equals that
// integer; every value expected is exact as a double.
void requireNumber(id value, double expected, std::string_view source,
                   std::string_view label) {
  NSNumber *number = requireNumber(value, label);
  if (number.doubleValue != expected)
    throw std::invalid_argument(std::string(label) + " mismatch: " + std::string(source) +
                                " " + number.description.UTF8String + ", runtime " +
                                @(expected).description.UTF8String);
}

// A whole number from 0 to 2^32 - 1, which may be written as a float.
uint32_t requireWhole(id value, std::string_view label) {
  const double number = requireNumber(value, label).doubleValue;
  if (!(number >= 0 && number <= UINT32_MAX) || number != std::floor(number))
    throw std::invalid_argument(std::string(label) + " must be a whole number");
  return static_cast<uint32_t>(number);
}

// A key and the number it must hold.
struct ExpectedNumber final {
  template <class Number>
  ExpectedNumber(const char *key, Number value)
      : key(key), value(static_cast<double>(value)) {}
  const char *key;
  double value;
};

// The numbers object holds at the keys, which errors name after `where`.
void requireNumbers(NSDictionary *object, std::string_view source, std::string_view where,
                    std::initializer_list<ExpectedNumber> fields) {
  for (const ExpectedNumber &field : fields)
    requireNumber(object[@(field.key)], field.value, source,
                  std::string(where) + " " + field.key);
}

// The JSON booleans, never numbers, object holds at the keys.
void requireBooleans(NSDictionary *object, std::string_view where,
                     std::initializer_list<std::pair<const char *, bool>> fields) {
  for (const auto &[key, expected] : fields) {
    id value = object[@(key)];
    if (![value isKindOfClass:[NSNumber class]] ||
        CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID() ||
        [value boolValue] != expected)
      throw std::invalid_argument(std::string(where) + " " + key + " must be " +
                                  (expected ? "true" : "false"));
  }
}

// The value at key, or nil where the object leaves it out or states null,
// as a config saved from Python states an option left unset (RadixArk's
// DFlash2 config: num_target_layers, final_logit_softcapping, ... null):
// an optional key reads either as absent.
id stated(NSDictionary *object, NSString *key) {
  id value = object[key];
  return [value isKindOfClass:[NSNull class]] ? nil : value;
}

// A JSON boolean, never a number.
bool requireBoolean(NSDictionary *object, NSString *key, std::string_view label) {
  id value = object[key];
  if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID())
    throw std::invalid_argument(std::string(label) + " must be true or false");
  return [value boolValue];
}

// The booleans object states at keys, where it states them (stated): each
// the one expected.
void requireStatedBooleans(NSDictionary *object, std::string_view where,
                           std::initializer_list<std::pair<const char *, bool>> fields) {
  for (const auto &[key, expected] : fields)
    if (stated(object, @(key)))
      requireBooleans(object, where, {{key, expected}});
}

// Each of `layers` layers' type in a layer_types array, the one
// `expected(layer)` names, asked in layer order.
template <class Expected>
void requireLayerTypes(NSArray *types, uint32_t layers, Expected expected, std::string_view source,
                       std::string_view label) {
  if (types.count != layers)
    throw std::invalid_argument(std::string(label) + " count mismatch: " + std::string(source) + " " +
                                std::to_string(types.count) + ", runtime " + std::to_string(layers));
  for (uint32_t layer = 0; layer < layers; ++layer) {
    NSString *type = expected(layer);
    if (![types[layer] isEqual:type])
      throw std::invalid_argument(std::string(label) + " " + std::to_string(layer) + " must be " + type.UTF8String);
  }
}

// A target's: linear_attention for a GDN layer; for an attention layer,
// sliding_attention where a window bounds it (kv::Layout::windowed), else
// full_attention.
void requireLayerTypes(NSArray *types, const QwenHybridLayout &target,
                       std::string_view source, std::string_view label) {
  uint32_t attention = 0;
  requireLayerTypes(
      types, target.layers,
      [&](uint32_t layer) {
        return !target.isFullAttentionLayer(layer)       ? @"linear_attention"
               : target.kvLayout().windowed(attention++) ? @"sliding_attention"
                                                         : @"full_attention";
      },
      source, label);
}

// Each family's native window, which its config's max_position_embeddings
// states, and the window YaRN stretches it to fit the runtime's KV ceiling.
template <class Layout> constexpr bool fitsKvCeiling(const Layout &layout) {
  return layout.nativeContextTokens <= kv::kMaximumLogicalTokens &&
         layout.yarnContextTokens <= kv::kMaximumLogicalTokens;
}
static_assert([] {
  bool fits = true;
  forEachFamily([&](const auto &layout) { fits = fits && fitsKvCeiling(layout); });
  return fits;
}(), "a family's window exceeds the runtime's KV ceiling");

// The name errors give an upstream target's source: its format, safetensors
// for MLX, Model Optimizer and compressed-tensors checkpoints alike.
std::string_view sourceName(TargetSource source) {
  return source == TargetSource::Safetensors ? "safetensors" : "GGUF";
}

// The model README.md's Models table lists for a family whose name is not
// the family's, its fine-tune of the family's architecture.
constexpr std::pair<std::string_view, std::string_view> kListedModels[]{
    {"Qwen3.5-122B-A10B", "Ornith-1.5-122B"},
};

// Whether a text config of model type `type` is of `layout`'s architecture:
// its modelType or another its checkpoints name (otherModelTypes).
template <class Layout> bool readsModelType(const Layout &layout, std::string_view type) {
  return layout.modelType == type || std::ranges::find(Layout::otherModelTypes, type) != Layout::otherModelTypes.end();
}

// The refusal of a model of none of the families Splash serves: what tells it
// from the family its config's model type names, or that it names none. Each
// family is named, and after it the model the README lists for it where that
// is another name, so a user finds the model they read of.
std::invalid_argument unsupportedModel(const std::string &difference) {
  std::string supported;
  forEachFamily([&](const auto &layout) {
    supported += (supported.empty() ? "" : ", ") + std::string(layout.family);
    for (const auto &[family, listed] : kListedModels)
      if (family == layout.family) supported += " (" + std::string(listed) + ")";
  });
  return std::invalid_argument("no supported model has this architecture (" + difference + "); supported: " +
                               supported);
}

// How a text configuration differs from a family in the sizes every one
// holds, which tell the family's target from other models of its
// architecture: the first that differs, after `matched` that agree.
struct SizeDifference final {
  size_t matched;
  std::string difference;
};
std::optional<SizeDifference> sizeDifference(NSDictionary *text, std::string_view family, TargetSource source,
                                             std::initializer_list<ExpectedNumber> sizes) {
  size_t matched = 0;
  for (const ExpectedNumber &size : sizes) {
    const std::string label = std::string("text config ") + size.key;
    NSNumber *value = requireNumber(text[@(size.key)], label);
    if (value.doubleValue != size.value)
      return SizeDifference{matched, label + ": " + std::string(sourceName(source)) + " " +
                                         value.description.UTF8String + ", " + std::string(family) + " " +
                                         @(size.value).description.UTF8String};
    ++matched;
  }
  return std::nullopt;
}
std::optional<SizeDifference> sizeDifference(NSDictionary *text, const QwenHybridLayout &target,
                                             TargetSource source) {
  return sizeDifference(text, target.family, source,
                        {{"hidden_size", target.hiddenSize},
                         {"num_hidden_layers", target.layers},
                         {"vocab_size", target.vocabularySize},
                         {"max_position_embeddings", target.nativeContextTokens},
                         {"num_attention_heads", target.attentionQueryHeads},
                         {"num_key_value_heads", target.attentionKvHeads},
                         {"head_dim", target.attentionHeadDimension}});
}
// Inkling-2-Mini's sizes: its weight layers, which its steps run more
// applications of, and its own window (modelContextTokens, above the context
// it is served at) at model_max_length, its release config's key, which the
// config the installer derives states too.
std::optional<SizeDifference> sizeDifference(NSDictionary *text, const Inkling2LoopLayout &target,
                                             TargetSource source) {
  return sizeDifference(text, target.family, source,
                        {{"hidden_size", target.hiddenSize},
                         {"num_hidden_layers", target.weightLayers},
                         {"vocab_size", target.vocabularySize},
                         {"model_max_length", target.modelContextTokens},
                         {"num_attention_heads", target.attentionQueryHeads},
                         {"num_key_value_heads", target.attentionKvHeads},
                         {"head_dim", target.attentionHeadDimension}});
}

// The target's text configuration, of its family (describeSourceModel), whose
// sizes it holds (sizeDifference). A safetensors target's config.json also
// holds the rest of what the kernels compute; a GGUF's is what the installer
// derived from the GGUF's metadata, which the GGUF planner checks
// (gguf::planImages).
void validateTextConfig(NSDictionary *text, const QwenHybridLayout &target, TargetSource source,
                        bool statesAttentionGate = true) {
  const std::string_view name = sourceName(source);
  if (const auto difference = sizeDifference(text, target, source)) throw unsupportedModel(difference->difference);
  if (source != TargetSource::Safetensors) return;
  requireNumbers(text, name, "text config",
                 {{"linear_num_key_heads", target.gdnKeyHeads},
                  {"linear_num_value_heads", target.gdnValueHeads},
                  {"linear_key_head_dim", target.gdnHeadDimension},
                  {"linear_value_head_dim", target.gdnHeadDimension},
                  {"linear_conv_kernel_dim", kGdnConvolutionTaps},
                  {"full_attention_interval", target.fullAttentionPeriod},
                  {"rms_norm_eps", target.rmsEpsilon}});
  if (target.ffnKind == QwenFfnKind::SparseMoe)
    requireNumbers(text, name, "text config",
                   {{"num_experts", target.experts},
                    {"num_experts_per_tok", target.expertsPerToken},
                    {"moe_intermediate_size", target.expertIntermediateSize},
                    {"shared_expert_intermediate_size",
                     target.sharedExpertSlices * target.expertIntermediateSize}});
  else
    requireNumbers(text, name, "text config",
                   {{"intermediate_size", target.intermediateSize}});
  requireBooleans(text, "text config",
                  {{"attention_bias", false},
                   {"tie_word_embeddings", false}});
  if (statesAttentionGate) requireBooleans(text, "text config", {{"attn_output_gate", true}});
  // The gate of the GDN's gated norm, where a config names it.
  if (text[@"output_gate_type"])
    requireEqual(requireString(text, @"output_gate_type", "text config output_gate_type"),
                 target.gdnSigmoidGate ? "sigmoid" : "swish", name, "text config output_gate_type");
  requireEqual(requireString(text, @"hidden_act", "text config hidden_act"),
               "silu", name, "text config hidden_act");
  requireLayerTypes(requireArray(text, @"layer_types", "text config layer_types"),
                    target, name, "text config layer_types");
  NSDictionary *rope =
      requireObject(text, @"rope_parameters", "text config rope_parameters");
  requireNumbers(rope, name, "text config rope_parameters",
                 {{"rope_theta", target.rotaryTheta},
                  {"partial_rotary_factor", 2.0 * target.rotaryPairs /
                                                target.attentionHeadDimension}});
  // Transformers also reads the rope type from the older `type` key, which
  // fine-tunes such as Ornith 1.5 still write.
  NSString *typeKey = rope[@"rope_type"] ? @"rope_type" : @"type";
  const std::string typeLabel =
      std::string("text config rope_parameters ") + typeKey.UTF8String;
  requireEqual(requireString(rope, typeKey, typeLabel), "default", name, typeLabel);
}

// The whole numbers of a JSON array, which must be `expected`, in order.
void requireWholes(NSArray *values, std::span<const uint32_t> expected, std::string_view source,
                   const std::string &label) {
  std::vector<uint32_t> found;
  for (id value in values) found.push_back(requireWhole(value, label + " " + std::to_string(found.size())));
  if (std::ranges::equal(found, expected)) return;
  const auto text = [](std::span<const uint32_t> numbers) {
    std::string list = "[";
    for (const uint32_t number : numbers) list += (list.size() > 1 ? ", " : "") + std::to_string(number);
    return list + "]";
  };
  throw std::invalid_argument(label + " mismatch: " + std::string(source) + " " + text(found) + ", runtime " +
                              text(expected));
}

// The Qwen4 architecture's text configuration: the hybrid's (validateTextConfig
// above) but attn_output_gate, which it leaves unstated (its attention is
// gated: Qwen4ExpLayout's packedFullWidth), then, where a safetensors config
// states them (a GGUF's metadata
// does, which its planner checks), its hyper-connections, its QSA indexer
// (its heads, head width, one key head, the tokens of a block and the tokens
// its blocks select), its PLE n-gram embedding (n-grams, heads, convolution,
// width, its layer by its 1-based id), and the end-of-sequence token its
// hash reads (Qwen4ExpLayout::pleEosToken).
void validateTextConfig(NSDictionary *text, const Qwen4ExpLayout &target, TargetSource source) {
  validateTextConfig(text, static_cast<const QwenHybridLayout &>(target), source, false);
  if (source != TargetSource::Safetensors) return;
  requireNumbers(text, sourceName(source), "text config",
                 {{"hc_count", target.hyperConnections},
                  {"hc_lowrank", target.hyperRank},
                  {"indexer_n_heads", target.indexerHeads},
                  {"indexer_head_dim", target.indexerHeadDimension},
                  {"indexer_kv_heads", 1},
                  {"indexer_compress_ratio", target.indexerBlockTokens},
                  {"indexer_budget", target.indexerTokens()},
                  {"ngram_size", target.pleNgram},
                  {"heads_per_ngram", target.pleHeadsPerNgram},
                  {"ple_conv_kernel_size", target.pleConvolutionTaps},
                  {"ple_embed_dim", target.pleWidth()},
                  {"eos_token_id", target.pleEosToken}});
  const std::array<uint32_t, 1> pleLayers{target.pleLayer + 1};
  requireWholes(requireArray(text, @"ple_layer_ids", "text config ple_layer_ids"), pleLayers, sourceName(source),
                "text config ple_layer_ids");
  // The seed its PLE hash's multipliers derive from where a checkpoint keeps
  // no hash buffers (Qwen4ExpLayout::pleSeed), where its config states one.
  if (stated(text, @"seed")) requireNumbers(text, sourceName(source), "text config", {{"seed", double(target.pleSeed)}});
}

// The layers of `mask` among `layers`, a bit each, in order.
std::vector<uint32_t> layersOf(uint64_t mask, uint32_t layers) {
  std::vector<uint32_t> result;
  for (uint32_t layer = 0; layer < layers && layer < 64; ++layer)
    if (mask >> layer & 1) result.push_back(layer);
  return result;
}

// Flint's text configuration, its config.json at the top level: the sizes
// every family's holds (sizeDifference), then the rest as the layout's
// values make them: its dense, routed and shared FFN widths, the experts a
// token takes and how its router weighs them, its leading dense layers
// (mlp_only_layers), its window, the layers that slide (layer_types) and
// those without RoPE (no_rope_layer_indices), and its stop tokens. A
// config the installer derives from a GGUF states those, as the header
// holds them; where a config states them too (the release's config.json
// does), its learned sinks, RoPE base, RMS epsilon, activation, bias-free
// attention and untied head.
void validateTextConfig(NSDictionary *text, const FlintLayout &target, TargetSource source) {
  const std::string_view name = sourceName(source);
  if (const auto difference = sizeDifference(text, target, source)) throw unsupportedModel(difference->difference);
  requireNumbers(text, name, "text config",
                 {{"intermediate_size", target.intermediateSize},
                  {"moe_intermediate_size", target.expertIntermediateSize},
                  {"shared_expert_intermediate_size", target.sharedExpertSlices * target.expertIntermediateSize},
                  {"num_experts_per_tok", target.expertsPerToken},
                  {"sliding_window", target.slidingWindow}});
  const bool sigmoid = target.moeRouter == ops::MoeRouter::SigmoidNormalized;
  requireEqual(requireString(text, @"router_score_function", "text config router_score_function"),
               sigmoid ? "sigmoid" : "softmax", name, "text config router_score_function");
  requireBooleans(text, "text config", {{"norm_topk_prob", true}});
  requireLayerTypes(requireArray(text, @"layer_types", "text config layer_types"), target, name,
                    "text config layer_types");
  std::vector<uint32_t> dense(target.leadingDenseLayers);
  std::iota(dense.begin(), dense.end(), 0u);
  requireWholes(requireArray(text, @"mlp_only_layers", "text config mlp_only_layers"), dense, name,
                "text config mlp_only_layers");
  requireWholes(requireArray(text, @"no_rope_layer_indices", "text config no_rope_layer_indices"),
                layersOf(target.unrotatedLayers, target.layers), name, "text config no_rope_layer_indices");
  requireWholes(requireArray(text, @"eos_token_id", "text config eos_token_id"), target.stopTokens.tokens(), name,
                "text config eos_token_id");
  if (text[@"softmax_type"])
    requireEqual(requireString(text, @"softmax_type", "text config softmax_type"), "learnable", name,
                 "text config softmax_type");
  if (text[@"rope_theta"]) requireNumbers(text, name, "text config", {{"rope_theta", target.rotaryTheta}});
  if (text[@"rms_norm_eps"]) requireNumbers(text, name, "text config", {{"rms_norm_eps", target.rmsEpsilon}});
  if (text[@"hidden_act"])
    requireEqual(requireString(text, @"hidden_act", "text config hidden_act"), "silu", name, "text config hidden_act");
  for (const char *key : {"attention_bias", "tie_word_embeddings"})
    if (text[@(key)]) requireBooleans(text, "text config", {{key, false}});
}

// Inkling-2-Mini's text configuration, in its config.json's text_config (its
// release's or an MLX conversion's, or the one the installer derives from its
// GGUF, whose metadata its plan checks, ggufTargetPlan): the sizes
// (sizeDifference), then the rest as the layout's values make them: its
// tokens (unpadded_vocab_size), its window and sliding layers
// (local_layer_ids), its loop (loop_config: its layers, passes and gate
// rank, the same passes for every token), and the experts a token takes and
// their width (intermediate_size). Where a config states them (the release's
// states most, the derived one those its header holds), its sliding heads,
// relative bias, clips, log scaling, value norm, convolutions, block
// residual, softcaps, router bias and scale, shared experts (none), stop
// token, RMS epsilon and bias-free attention; its clip and log-scaling alpha
// are held as the layout's F32 values, the nearest F32 of the config's.
void validateTextConfig(NSDictionary *text, const Inkling2LoopLayout &target, TargetSource source) {
  const std::string_view name = sourceName(source);
  if (const auto difference = sizeDifference(text, target, source)) throw unsupportedModel(difference->difference);
  requireNumbers(text, name, "text config",
                 {{"unpadded_vocab_size", target.vocabularyTokens},
                  {"sliding_window_size", target.slidingWindow},
                  {"num_experts_per_tok", target.expertsPerToken},
                  {"intermediate_size", target.expertIntermediateSize}});
  std::vector<uint32_t> sliding;
  for (uint32_t layer = 0; layer < target.weightLayers; ++layer)
    if (target.slides(layer)) sliding.push_back(layer);
  requireWholes(requireArray(text, @"local_layer_ids", "text config local_layer_ids"), sliding, name,
                "text config local_layer_ids");
  NSDictionary *loop = requireObject(text, @"loop_config", "text config loop_config");
  requireNumbers(loop, name, "text config loop_config",
                 {{"core_start", target.loopFirstLayer},
                  {"core_end", target.loopEndLayer},
                  {"num_passes", target.loopPasses},
                  {"gate_rank", target.loopGateRank}});
  if (loop[@"is_varloop"]) requireBooleans(loop, "text config loop_config", {{"is_varloop", false}});
  for (const ExpectedNumber &stated : {ExpectedNumber{"swa_head_dim", target.attentionHeadDimension},
                                       ExpectedNumber{"swa_num_attention_heads", target.attentionQueryHeads},
                                       ExpectedNumber{"swa_num_key_value_heads", target.attentionKvHeads},
                                       ExpectedNumber{"d_rel", target.relativeRank},
                                       ExpectedNumber{"rel_extent", target.relativeExtent},
                                       ExpectedNumber{"rel_l2_clip_threshold", target.relativeClip},
                                       ExpectedNumber{"log_scaling_n_floor", target.logScalingFloor},
                                       ExpectedNumber{"sconv_kernel_size", target.convolutionTaps},
                                       ExpectedNumber{"n_layers_per_attn_res_block", target.blockResidualPeriod},
                                       ExpectedNumber{"mlp_gate_softcap", target.expertGateSoftcap},
                                       ExpectedNumber{"mlp_up_softcap", target.expertUpSoftcap},
                                       ExpectedNumber{"final_logit_softcapping", target.logitSoftcap},
                                       ExpectedNumber{"route_scale", target.expertRoutedScale},
                                       ExpectedNumber{"n_shared_experts", target.sharedExpertSlices},
                                       ExpectedNumber{"eos_token_id", target.stopTokens.ids[0]},
                                       ExpectedNumber{"rms_norm_eps", target.rmsEpsilon}})
    if (text[@(stated.key)]) requireNumbers(text, name, "text config", {stated});
  for (const auto &[key, expected] : {std::pair{"qk_l2_clip_threshold", target.queryClip},
                                      std::pair{"log_scaling_alpha", target.logScalingAlpha}}) {
    if (!text[@(key)]) continue;
    const std::string label = std::string("text config ") + key;
    NSNumber *number = requireNumber(text[@(key)], label);
    if (number.floatValue != expected)
      throw std::invalid_argument(label + " mismatch: " + std::string(name) + " " + number.description.UTF8String +
                                  ", runtime " + @(expected).description.UTF8String);
  }
  for (const auto &[key, expected] : {std::pair{"use_value_norm_no_gamma", true},
                                      std::pair{"attn_res_normalize_values", true},
                                      std::pair{"use_gate_bias", true}, std::pair{"q_bias", false},
                                      std::pair{"o_bias", false}})
    if (text[@(key)]) requireBooleans(text, "text config", {{key, expected}});
}

// Numbers the layout holds as floats, which a config states as the float's
// value or, derived from a GGUF's float32 header (install/gguf.py), as that
// value widened: each must round to the layout's float.
void requireFloats(NSDictionary *object, std::string_view source, std::string_view where,
                   std::initializer_list<std::pair<const char *, float>> fields) {
  for (const auto &[key, expected] : fields) {
    const std::string label = std::string(where) + " " + key;
    NSNumber *number = requireNumber(object[@(key)], label);
    if (static_cast<float>(number.doubleValue) != expected)
      throw std::invalid_argument(label + " mismatch: " + std::string(source) + " " + number.description.UTF8String +
                                  ", runtime " + @(expected).description.UTF8String);
  }
}

// Muse Glimmer's text configuration, in its config.json's text_config (its
// release's or its Model Optimizer checkpoint's, which its safetensors plan
// reads, MuseGlimmerSafetensors.cpp, or the one the installer derives from its
// GGUF, whose metadata its plan checks, MuseGlimmerGguf.cpp): the sizes
// (sizeDifference), then the rest as the layout's values make them: its FFN's
// width, its window, the layers that slide (layer_types) and its stop tokens
// (eos_token_id: both, as its generation config and a derived config state
// them, or one of them, as its release's config.json states the first
// alone). Where a config states them (its release's and its Model Optimizer
// checkpoint's state all), each layer's RoPE base, none (0) on its full
// layers, its norms' and post norms' epsilons, its queries' scale and its
// logits' multiplier, each held as its F32 value: a GGUF's header holds such
// a value as an F32, which a config derived from it states widened or as its
// shortest decimal; its softcap, its activation, bias-free attention and
// untied head.
void validateTextConfig(NSDictionary *text, const MuseGlimmerLayout &target, TargetSource source) {
  const std::string_view name = sourceName(source);
  if (const auto difference = sizeDifference(text, target, source)) throw unsupportedModel(difference->difference);
  requireNumbers(text, name, "text config",
                 {{"intermediate_size", target.intermediateSize}, {"sliding_window", target.slidingWindow}});
  requireLayerTypes(requireArray(text, @"layer_types", "text config layer_types"), target, name,
                    "text config layer_types");
  NSArray *stops = [text[@"eos_token_id"] isKindOfClass:[NSArray class]] ? text[@"eos_token_id"] : nil;
  if (stops || !target.stopTokens.contains(requireWhole(text[@"eos_token_id"], "text config eos_token_id")))
    requireWholes(stops ?: @[ text[@"eos_token_id"] ], target.stopTokens.tokens(), name, "text config eos_token_id");
  if (text[@"layer_rope_theta"]) {
    NSArray *bases = requireArray(text, @"layer_rope_theta", "text config layer_rope_theta");
    if (bases.count != target.layers)
      throw std::invalid_argument("text config layer_rope_theta count mismatch: " + std::string(name) + " " +
                                  std::to_string(bases.count) + ", runtime " + std::to_string(target.layers));
    for (uint32_t layer = 0; layer < target.layers; ++layer)
      requireNumber(bases[layer], target.unrotatedLayers >> layer & 1 ? 0.0 : target.rotaryTheta, name,
                    "text config layer_rope_theta " + std::to_string(layer));
  }
  if (text[@"rope_parameters"]) {
    NSDictionary *rope = requireObject(text, @"rope_parameters", "text config rope_parameters");
    if (rope[@"rope_theta"])
      requireNumbers(rope, name, "text config rope_parameters", {{"rope_theta", target.rotaryTheta}});
    if (rope[@"rope_type"])
      requireEqual(requireString(rope, @"rope_type", "text config rope_parameters rope_type"), "default", name,
                   "text config rope_parameters rope_type");
  }
  for (const auto &[key, expected] : {std::pair{"rms_norm_eps", static_cast<float>(target.rmsEpsilon)},
                                      std::pair{"post_norm_eps", static_cast<float>(target.postNormEpsilon)},
                                      std::pair{"qk_scale_factor", MuseGlimmerLayout::queryScale},
                                      std::pair{"output_multiplier", static_cast<float>(target.logitMultiplier)}}) {
    if (!text[@(key)]) continue;
    const std::string label = std::string("text config ") + key;
    NSNumber *number = requireNumber(text[@(key)], label);
    if (number.floatValue != expected)
      throw std::invalid_argument(label + " mismatch: " + std::string(name) + " " + number.description.UTF8String +
                                  ", runtime " + @(expected).description.UTF8String);
  }
  if (text[@"final_logit_softcapping"])
    requireNumbers(text, name, "text config", {{"final_logit_softcapping", target.logitSoftcap}});
  if (text[@"hidden_activation"])
    requireEqual(requireString(text, @"hidden_activation", "text config hidden_activation"), "silu", name,
                 "text config hidden_activation");
  for (const char *key : {"attention_bias", "tie_word_embeddings"})
    if (text[@(key)]) requireBooleans(text, "text config", {{key, false}});
}

// The mask token a DFlash2 draft of a family whose drafts choose theirs
// names (dflash_config.mask_token_id), which must be one of the target's
// reserved tokens; readDraftLayout then holds the draft to it.
uint32_t draftMaskToken(NSDictionary *draft, const QwenTargetDimensions &target) {
  NSDictionary *flash = requireObject(draft, @"dflash_config", "draft config dflash_config");
  const uint32_t token = requireWhole(flash[@"mask_token_id"], "draft config dflash_config mask_token_id");
  if (token < target.firstDraftMaskToken || token > target.lastDraftMaskToken)
    throw std::invalid_argument("draft config dflash_config mask_token_id " + std::to_string(token) +
                                " is not one of the target's reserved tokens " +
                                std::to_string(target.firstDraftMaskToken) + " to " +
                                std::to_string(target.lastDraftMaskToken));
  return token;
}

// The routed experts of a GGUF target of `target`'s family: its header's
// expert_count, which the installer derives into the config's num_experts
// (gguf.model_config), fewer than the family's in a pruned release. A count
// is served when it is at most the family's, a shape the MoE kernels route
// (ops::MoeShape: from the experts each token takes to the wide slots), and
// whole 8-column tiles of the router's float projection (GgufFloatParams);
// every start's planner holds the header and each expert tensor to it
// (gguf::planImages). A config without it, which an earlier release
// derived, states the family's.
uint32_t ggufRoutedExperts(NSDictionary *text, const QwenHybridLayout &target) {
  if (!text[@"num_experts"]) return target.experts;
  constexpr uint32_t routerTile = 8;
  const auto served = [&](uint32_t experts) {
    ops::MoeShape shape = target.moeBlockShape();
    shape.experts = experts;
    return experts <= target.experts && experts % routerTile == 0 && shape.valid();
  };
  const uint32_t experts = requireWhole(text[@"num_experts"], "text config num_experts");
  if (served(experts)) return experts;
  // The refusal names the counts served, from the fewest to the family's.
  uint32_t fewest = routerTile;
  while (fewest < target.experts && !served(fewest)) fewest += routerTile;
  throw unsupportedModel("text config num_experts: GGUF " + std::to_string(experts) + ", " +
                         std::string(target.family) + " a multiple of " + std::to_string(routerTile) + " from " +
                         std::to_string(fewest) + " to " + std::to_string(target.experts));
}

uint32_t ggufRoutedExperts(NSDictionary *text, const Hy4Layout &target) {
  requireNumbers(text, "GGUF", "text config", {{"num_experts", target.experts}});
  return target.experts;
}

uint64_t hy4LayerMask(NSArray *ids, uint32_t layers, std::string_view label) {
  uint64_t mask = 0;
  for (id value in ids) {
    const uint32_t layer = requireWhole(value, label);
    if (layer >= layers || (mask >> layer & 1))
      throw std::invalid_argument(std::string(label) + " contains an invalid or duplicate layer");
    mask |= uint64_t{1} << layer;
  }
  return mask;
}

void validateTextConfig(NSDictionary *text, Hy4Layout &target, TargetSource source) {
  const std::string_view name = sourceName(source);
  if (const auto difference = sizeDifference(text, target, source)) throw unsupportedModel(difference->difference);
  Hy4Dimensions &d = target.hy4;
  id nextn = stated(text, @"nextn_predict_layers");
  d.nextnLayers = nextn ? requireWhole(nextn, "text config nextn_predict_layers") : 0;
  if (d.nextnLayers > 1)
    throw std::invalid_argument("Hy4-flash supports a single nextn block");
  requireNumbers(text, name, "text config",
                 {{"intermediate_size", target.intermediateSize},
                  {"moe_intermediate_size", target.expertIntermediateSize},
                  {"expert_latent_size", d.expertLatentSize},
                  {"num_experts_per_tok", target.expertsPerToken},
                  {"num_shared_experts", target.sharedExpertSlices},
                  {"q_lora_rank", d.queryRank},
                  {"kv_lora_rank", d.kvRank},
                  {"value_head_dim", d.kvRank},
                  {"qk_head_dim_mla", d.qkHeadDimension},
                  {"value_head_dim_mla", d.valueHeadDimension},
                  {"rotary_dim", 2 * target.rotaryPairs},
                  {"sliding_window", target.slidingWindow},
                  {"indexer_heads", d.indexerHeads},
                  {"indexer_head_dim", d.indexerHeadDimension},
                  {"indexer_top_k", d.indexerTopK},
                  {"indexer_pool", d.indexerPool},
                  {"hc_streams", d.hcStreams},
                  {"engram_ngram", d.engramNgram},
                  {"engram_heads", d.engramHeads},
                  {"engram_head_dim", d.engramHeadDimension},
                  {"engram_pad_token_id", d.engramPadToken},
                  {"eos_token_id", target.stopTokens.tokens().front()}});
  const float normEpsilon = requireNumber(text[@"rms_norm_eps"], "text config rms_norm_eps").floatValue;
  if (!(normEpsilon > 0.0F) || !std::isfinite(normEpsilon))
    throw std::invalid_argument("Hy4-flash requires a finite positive RMS epsilon");
  d.normEpsilon = normEpsilon;
  requireFloats(text, name, "text config",
                {{"rope_theta", target.rotaryTheta},
                 {"rope_theta_swa", d.slidingRopeTheta},
                 {"routed_scaling_factor", target.expertRoutedScale},
                 {"hc_eps", d.hcEpsilon},
                 {"hc_magnitude", d.hcMagnitude}});
  requireBooleans(text, "text config", {{"indexer_pool_select_tail", true}, {"norm_topk_prob", true}});
  requireEqual(requireString(text, @"router_score_function", "text config router_score_function"), "sigmoid",
               name, "text config router_score_function");
  const std::vector<uint32_t> dense = layersOf((uint64_t{1} << target.leadingDenseLayers) - 1, target.layers);
  requireWholes(requireArray(text, @"mlp_only_layers", "text config mlp_only_layers"),
                dense, name, "text config mlp_only_layers");

  NSArray *heads = requireArray(text, @"attention_heads_by_layer", "text config attention_heads_by_layer");
  NSArray *types = requireArray(text, @"layer_types", "text config layer_types");
  NSArray *clamps = requireArray(text, @"swiglu_clamp_exp", "text config swiglu_clamp_exp");
  if (heads.count != target.layers || types.count != target.layers || clamps.count != target.layers)
    throw std::invalid_argument("Hy4-flash text config must describe each trunk layer");
  for (uint32_t layer = 0; layer < target.layers; ++layer) {
    d.attentionHeads[layer] = requireWhole(heads[layer], "text config attention_heads_by_layer");
    if ([types[layer] isEqual:@"sliding_attention"]) target.slidingLayers |= uint64_t{1} << layer;
    else if (![types[layer] isEqual:@"full_attention"])
      throw std::invalid_argument("Hy4-flash text config layer_types contains an unknown type");
    requireNumber(clamps[layer], d.swigluLimit, name, "text config swiglu_clamp_exp");
  }
  d.indexerLayers = hy4LayerMask(requireArray(text, @"indexer_layers", "text config indexer_layers"),
                                 target.layers, "text config indexer_layers");
  d.engramLayers = hy4LayerMask(requireArray(text, @"engram_layers", "text config engram_layers"),
                                target.layers, "text config engram_layers");
  requireHy4Layout(target);
}

// An MLX target's quantization, the "quantization" object of its config.json:
// the object and each module's own entry name a format the block kernels hold
// (metal/abi/QuantFormat.h), as MLX loads it: an entry's mode is MLX's default,
// affine, unless it names another. The object states its bits and group size; a
// module's entry that omits either takes its mode's default, as MLX's
// to_quantized does: affine 4 bits in groups of 64, mxfp4 4 bits and mxfp8 8
// bits in groups of 32, nvfp4 4 bits in groups of 16. The images read each
// module's format from its tensors, as MLX does (model/SafetensorsImage.hpp).
// An entry that is not an object, false as MLX writes for a module it leaves
// unquantized, names nothing to check: the images load such a projection as
// Q8_0 (as stored under --weights original, gguf::float16Planes) and any
// other module as they read it unquantized.
void requireMlxQuantization(NSDictionary *quantization) {
  const auto require = [](NSDictionary *entry, const std::string &label, bool module) {
    NSString *mode = entry[@"mode"] ?: @"affine";
    if (![mode isKindOfClass:[NSString class]]) throw std::invalid_argument(label + " mode must be a string");
    const bool affine = [mode isEqual:@"affine"], nvfp4 = [mode isEqual:@"nvfp4"];
    const auto number = [&](NSString *key, uint32_t modeDefault) {
      return module && !entry[key] ? modeDefault : requireWhole(entry[key], label + " " + key.UTF8String);
    };
    const uint32_t bits = number(@"bits", [mode isEqual:@"mxfp8"] ? 8 : 4),
                   group = number(@"group_size", affine ? 64 : nvfp4 ? 16 : 32);
    if (safetensors::mlxFormat(mode.UTF8String ?: "", bits, group) == GGUF_FMT_COUNT)
      throw std::invalid_argument(label + " is " + mode.UTF8String + " " + std::to_string(bits) +
                                  "-bit in groups of " + std::to_string(group) + "; MLX weights load as " +
                                  std::string(safetensors::kMlxAffineFormats) + ", or as " +
                                  std::string(safetensors::kMlxFloatFormats));
  };
  require(quantization, "quantization", false);
  // A module's entry is an object; the object's other values are its own.
  for (NSString *module in quantization)
    if ([quantization[module] isKindOfClass:[NSDictionary class]])
      require(quantization[module], "quantization " + std::string(module.UTF8String ?: ""), true);
}

// The rows and columns of the blocks of a block-scaled FP8 checkpoint the
// images load (FP8_128, metal/abi/QuantFormat.h).
constexpr uint32_t kFp8BlockSize = 128;

// A Model Optimizer target's quantization, its config.json's
// quantization_config of quant_method "modelopt": each layer it quantizes, by
// its quantized_layers or else by its quant_algo, holds NVFP4 in groups of 16
// (NVFP4, W4A16_NVFP4), FP8 with a scale per tensor (FP8), FP8 with a scale
// per 128 x 128 block (FP8_PB_WO, its group_size the block's, 128 unless
// stated; FP8_BLOCK_SCALES, the name early Qwen3.8-Flash-Next checkpoints
// give it, as vLLM's and SGLang's modelopt configs read) or MXFP8 in groups
// of 32 (MXFP8), which the block kernels read weights-only, its scales as
// Model Optimizer writes them by default (no weight_scale_encoding); a
// projection it leaves unquantized loads as Q8_0 or as stored, as --weights
// says (model/SafetensorsImage.hpp). Its activation and KV cache quantization
// play no part: the kernels read activations in bf16 and keep Splash's own KV
// formats.
void requireModelOptimizerQuantization(NSDictionary *quantization, std::vector<gguf::IntegerScheme> &) {
  const auto requireAlgorithm = [](NSDictionary *entry, const std::string &label) {
    const std::string algorithm = requireString(entry, @"quant_algo", label + " quant_algo");
    if (stated(entry, @"weight_scale_encoding"))
      throw std::invalid_argument(label + " encodes its scales as " +
                                  requireString(entry, @"weight_scale_encoding", label + " weight_scale_encoding") +
                                  "; Model Optimizer weights load with the scales it writes by default");
    if (algorithm == "FP8") return;
    if (algorithm == "FP8_PB_WO" || algorithm == "FP8_BLOCK_SCALES") {
      if (entry[@"group_size"] && requireWhole(entry[@"group_size"], label + " group_size") != kFp8BlockSize)
        throw std::invalid_argument(label + " is " + algorithm + " in blocks of " +
                                    std::to_string(requireWhole(entry[@"group_size"], label + " group_size")) +
                                    "; Model Optimizer block FP8 loads in blocks of 128");
      return;
    }
    const bool mxfp8 = algorithm == "MXFP8";
    if (algorithm != "NVFP4" && algorithm != "W4A16_NVFP4" && !mxfp8)
      throw std::invalid_argument(label + " is " + algorithm +
                                  "; Model Optimizer weights load as NVFP4, W4A16_NVFP4, FP8, FP8_PB_WO or MXFP8");
    const uint32_t group = mxfp8 ? 32 : 16;
    if (entry[@"group_size"] && requireWhole(entry[@"group_size"], label + " group_size") != group)
      throw std::invalid_argument(label + " is " + algorithm + " in groups of " +
                                  std::to_string(requireWhole(entry[@"group_size"], label + " group_size")) +
                                  "; Model Optimizer " + (mxfp8 ? "MXFP8" : "NVFP4") + " loads in groups of " +
                                  std::to_string(group));
  };
  NSDictionary *layers = quantization[@"quantized_layers"];
  if (![layers isKindOfClass:[NSDictionary class]]) return requireAlgorithm(quantization, "quantization_config");
  for (NSString *module in layers) {
    const std::string label = "quantization_config quantized_layers " + std::string(module.UTF8String ?: "");
    if (![layers[module] isKindOfClass:[NSDictionary class]]) throw std::invalid_argument(label + " must be an object");
    requireAlgorithm(layers[module], label);
  }
}

// The integer weights of a GPTQ, AWQ, AutoRound or compressed-tensors
// checkpoint, `label`'s code bits and group size, which a zero-point format
// holds (metal/abi/QuantFormat.h): 4 or 8 bits in groups of a multiple of 32
// elements, or of a whole row (a group size of -1). Keep the declaration
// for the image planner: 512 columns in groups of 128 or 160 both store four scales.
gguf::IntegerScheme requireIntegerWeights(gguf::IntegerLayout layout, id bits, id groupSize, const std::string &label) {
  const uint32_t codeBits = requireWhole(bits, label + " bits");
  const bool channel = requireNumber(groupSize, label + " group_size").doubleValue == -1;
  const uint32_t group = channel ? 0 : requireWhole(groupSize, label + " group_size");
  if ((codeBits != 4 && codeBits != 8) || (!channel && (!group || group % 32)))
    throw std::invalid_argument(label + " is " + std::to_string(codeBits) + "-bit integers in groups of " +
                                (channel ? "-1" : std::to_string(group)) +
                                "; integer weights load as 4 or 8 bits in groups of a multiple of 32 elements "
                                "or of whole rows (-1)");
  return {layout, codeBits, group, true};
}

// A compressed-tensors target's quantization, its config.json's
// quantization_config of quant_method "compressed-tensors" (llm-compressor's,
// as unsloth's NVFP4 releases are): each config group's weights are NVFP4
// (nvfp4-pack-quantized: float 4-bit by tensor_group in groups of 16), FP8
// (float-quantized: float 8-bit by channel, tensor or block, the block's
// block_structure [128, 128]), MXFP4 (mxfp4-pack-quantized: float 4-bit by
// group in groups of 32), MXFP8 (mxfp8-quantized: float 8-bit by group in
// groups of 32) or integers (pack-quantized: int 4 or 8 bits by group or
// channel, symmetric or not, requireIntegerWeights), each the one its scheme
// names in a mixed-precision checkpoint, whose groups state none (a group's
// null format is the checkpoint's, as AutoRound's writes it); all in their
// stored column order (no actorder "group", or its alias "dynamic", whose
// columns' groups are permuted); a projection no group quantizes loads as
// Q8_0 or as stored, as --weights says (model/SafetensorsImage.hpp). Its activation and KV cache schemes play no
// part. Its transforms (transform_config: QuIP's and SpinQuant's rotations) are each at a weight's input or output,
// which the values stored hold; one at a module's input or output, or at attention's queries or keys, runs at
// inference, as vLLM applies it, and is refused.
void requireCompressedTensorsQuantization(NSDictionary *quantization, std::vector<gguf::IntegerScheme> &schemes) {
  if (id transform = stated(quantization, @"transform_config")) {
    if (![transform isKindOfClass:[NSDictionary class]])
      throw std::invalid_argument("quantization_config transform_config must be an object");
    NSDictionary *schemes = stated(transform, @"config_groups");
    if (schemes && ![schemes isKindOfClass:[NSDictionary class]])
      throw std::invalid_argument("quantization_config transform_config config_groups must be an object");
    for (NSString *name in schemes) {
      const std::string label =
          "quantization_config transform_config config_groups " + std::string(name.UTF8String ?: "");
      NSDictionary *scheme = schemes[name];
      NSArray *apply = [scheme isKindOfClass:[NSDictionary class]] ? stated(scheme, @"apply") : nil;
      if (![apply isKindOfClass:[NSArray class]]) throw std::invalid_argument(label + " apply must be a list");
      for (NSDictionary *entry in apply) {
        if (![entry isKindOfClass:[NSDictionary class]])
          throw std::invalid_argument(label + " apply must be a list of objects");
        const std::string location = requireString(entry, @"location", label + " apply location");
        if (location != "weight_input" && location != "weight_output")
          throw std::invalid_argument(label + " is a " +
                                      (stated(scheme, @"type") ? requireString(scheme, @"type", label + " type")
                                                               : std::string("rotation")) +
                                      " transform at " + location +
                                      "; Splash loads transforms at a weight's input or output (weight_input, "
                                      "weight_output), which its stored values hold");
      }
    }
  }
  NSDictionary *groups = quantization[@"config_groups"];
  if (![groups isKindOfClass:[NSDictionary class]] || !groups.count)
    throw std::invalid_argument("quantization_config config_groups must be a non-empty object");
  const std::string format =
      quantization[@"format"] ? requireString(quantization, @"format", "quantization_config format") : "";
  for (NSString *name in groups) {
    const std::string label = "quantization_config config_groups " + std::string(name.UTF8String ?: "");
    NSDictionary *group = groups[name], *weights = nil;
    if ([group isKindOfClass:[NSDictionary class]]) weights = group[@"weights"];
    if (![weights isKindOfClass:[NSDictionary class]])
      throw std::invalid_argument(label + " weights must be an object");
    const std::string groupFormat =
        stated(group, @"format") ? requireString(group, @"format", label + " format") : format;
    const bool mixed = groupFormat == "mixed-precision";
    const auto is = [&](std::string_view named) { return mixed || groupFormat == named; };
    const std::string type = requireString(weights, @"type", label + " weights type");
    const std::string strategy = requireString(weights, @"strategy", label + " weights strategy");
    const uint64_t bits = requireWhole(weights[@"num_bits"], label + " weights num_bits");
    const uint64_t groupSize = weights[@"group_size"] && weights[@"group_size"] != [NSNull null]
                                   ? requireWhole(weights[@"group_size"], label + " weights group_size")
                                   : 0;
    const bool nvfp4 = is("nvfp4-pack-quantized") && type == "float" && bits == 4 && strategy == "tensor_group" &&
                       groupSize == 16;
    NSArray *blockStructure = stated(weights, @"block_structure");
    const bool blocks128 = [blockStructure isKindOfClass:[NSArray class]] && blockStructure.count == 2 &&
                           requireWhole(blockStructure[0], label + " weights block_structure") == kFp8BlockSize &&
                           requireWhole(blockStructure[1], label + " weights block_structure") == kFp8BlockSize;
    const bool fp8 = is("float-quantized") && type == "float" && bits == 8 &&
                     (strategy == "channel" || strategy == "tensor" || (strategy == "block" && blocks128));
    const bool mxfp4 = is("mxfp4-pack-quantized") && type == "float" && bits == 4 && strategy == "group" &&
                       groupSize == 32;
    const bool mxfp8 = is("mxfp8-quantized") && type == "float" && bits == 8 && strategy == "group" &&
                       groupSize == 32;
    const bool integer = is("pack-quantized") && type == "int" && (strategy == "group" || strategy == "channel");
    if (!nvfp4 && !fp8 && !mxfp4 && !mxfp8 && !integer)
      throw std::invalid_argument(label + " is " + groupFormat + ": " + type + " " + std::to_string(bits) + "-bit by " +
                                  strategy + (groupSize ? " in groups of " + std::to_string(groupSize) : "") +
                                  "; compressed-tensors weights load as NVFP4 (nvfp4-pack-quantized: float 4-bit by "
                                  "tensor_group in groups of 16), FP8 (float-quantized: float 8-bit by channel, "
                                  "tensor or block of [128, 128]), MXFP4 or MXFP8 (mxfp4-pack-quantized, "
                                  "mxfp8-quantized: float 4- or 8-bit by group in groups of 32) or integers "
                                  "(pack-quantized: int 4- or 8-bit by group or channel)");
    if (integer) {
      auto scheme = requireIntegerWeights(gguf::IntegerLayout::Rows, weights[@"num_bits"],
                                          strategy == "channel" ? @(-1) : weights[@"group_size"], label + " weights");
      scheme.zeroPoints = !requireBoolean(weights, @"symmetric", label + " weights symmetric");
      // Literal names select their own scheme. For classes and patterns
      // the packing and tensor geometry must identify the scheme.
      NSArray *targets = stated(group, @"targets") ? requireArray(group, @"targets", label + " targets") : @[];
      bool general = !targets.count;
      for (NSString *target in targets) {
        if (![target isKindOfClass:[NSString class]] || !target.length)
          throw std::invalid_argument(label + " targets must name modules");
        if ([target hasPrefix:@"re:"] || [target isEqual:@"Linear"] || [target isEqual:@"Embedding"]) {
          general = true;
        } else {
          scheme.module = target.UTF8String;
          schemes.push_back(scheme);
        }
      }
      if (general) {
        scheme.module.clear();
        schemes.push_back(scheme);
      }
    }
    if ((!integer && [weights[@"symmetric"] isEqual:@NO]) || [weights[@"actorder"] isEqual:@"group"] ||
        [weights[@"actorder"] isEqual:@"dynamic"] || [weights[@"actorder"] isEqual:@YES])
      throw std::invalid_argument(label + " is asymmetric or ordered by activation groups; Splash loads "
                                  "compressed-tensors weights in their stored column order, asymmetric ones as "
                                  "integers");
  }
}

// A GPTQ target's quantization, its config.json's quantization_config of
// quant_method "gptq" (AutoGPTQ's, GPTQModel's): integer weights
// (requireIntegerWeights) in GPTQ's v1 format, its checkpoint_format "gptq"
// or none, whose asymmetric zeros are stored 1 below (model/GgufImage.hpp
// IntegerLayout::Gptq), each group's columns consecutive: an act-order
// checkpoint (desc_act) groups its columns by activation unless its groups
// are static (static_groups) or whole rows. A dynamic entry (GPTQModel's
// override of the modules its name matches) states its own bits, group size
// and act order, each the checkpoint's where it states none, or leaves them
// unquantized ("-:" names).
void requireGptqQuantization(NSDictionary *quantization, std::vector<gguf::IntegerScheme> &schemes) {
  for (NSString *key in @[ @"checkpoint_format", @"format" ])
    if (stated(quantization, key)) {
      const std::string label = "quantization_config " + std::string(key.UTF8String);
      const std::string format = requireString(quantization, key, label);
      if (format != "gptq")
        throw std::invalid_argument(label + " is " + format + "; GPTQ weights load in its v1 format (gptq)");
    }
  // The bits, group size and act order of `entry`, the checkpoint's own or a
  // dynamic entry's (`label`), its keys the checkpoint's where it states none.
  const auto require = [&](NSDictionary *entry, const std::string &label) {
    schemes.push_back(requireIntegerWeights(gguf::IntegerLayout::Gptq, entry[@"bits"] ?: quantization[@"bits"],
                                             entry[@"group_size"] ?: quantization[@"group_size"], label));
    const auto flag = [&](NSString *key) {
      NSDictionary *from = stated(entry, key) ? entry : quantization;
      return stated(from, key) &&
             requireBoolean(from, key, (from == entry ? label : "quantization_config") + " " + key.UTF8String);
    };
    schemes.back().symmetric = flag(@"sym");
    if (flag(@"desc_act") && !flag(@"static_groups") && schemes.back().group)
      throw std::invalid_argument(label + " desc_act: GPTQ ordered by activation groups its columns out of order; "
                                          "Splash loads GPTQ whose groups' columns are consecutive (desc_act false, "
                                          "or static_groups)");
  };
  require(quantization, "quantization_config");
  NSDictionary *dynamic = stated(quantization, @"dynamic");
  if (dynamic && ![dynamic isKindOfClass:[NSDictionary class]])
    throw std::invalid_argument("quantization_config dynamic must be an object");
  for (NSString *pattern in dynamic) {
    NSDictionary *entry = dynamic[pattern];
    const std::string label = "quantization_config dynamic " + std::string(pattern.UTF8String ?: "");
    if (![entry isKindOfClass:[NSDictionary class]]) throw std::invalid_argument(label + " must be an object");
    if (![pattern hasPrefix:@"-:"]) require(entry, label);
  }
}

// An AWQ target's quantization, its config.json's quantization_config of
// quant_method "awq" (AutoAWQ's): 4-bit integers in its GEMM packing
// (version "gemm", of either case) with zero points (zero_point true), in
// groups of a multiple of 32 elements (requireIntegerWeights).
void requireAwqQuantization(NSDictionary *quantization, std::vector<gguf::IntegerScheme> &schemes) {
  const std::string version = requireString(quantization, @"version", "quantization_config version");
  if ([@(version.c_str()) caseInsensitiveCompare:@"gemm"] != NSOrderedSame)
    throw std::invalid_argument("quantization_config version is " + version +
                                "; AWQ weights load in its GEMM packing (gemm)");
  if (!requireBoolean(quantization, @"zero_point", "quantization_config zero_point"))
    throw std::invalid_argument("quantization_config zero_point is false; AWQ weights load with zero points");
  schemes.push_back(requireIntegerWeights(gguf::IntegerLayout::Awq, quantization[@"bits"], quantization[@"group_size"],
                                           "quantization_config"));
  if (schemes.back().bits != 4)
    throw std::invalid_argument("quantization_config is 8-bit AWQ; AWQ weights load as 4 bits");
}

// An AutoRound target's quantization, its config.json's quantization_config
// of quant_method "auto-round" (Intel's): integer weights (data_type "int",
// requireIntegerWeights) packed as GPTQ's (packing_format
// "auto_round:auto_gptq", its default, model/GgufImage.hpp
// IntegerLayout::Gptq) or AWQ's ("auto_round:auto_awq"). An extra_config
// entry states a module's own bits, group size and data type, 16 bits or
// more leaving it unquantized.
void requireAutoRoundQuantization(NSDictionary *quantization, std::vector<gguf::IntegerScheme> &schemes) {
  const std::string packing = stated(quantization, @"packing_format")
                                  ? requireString(quantization, @"packing_format", "quantization_config packing_format")
                                  : "auto_round:auto_gptq";
  if (packing != "auto_round:auto_gptq" && packing != "auto_round:auto_awq")
    throw std::invalid_argument("quantization_config packing_format is " + packing +
                                "; AutoRound weights load packed as GPTQ's or AWQ's (auto_round:auto_gptq, "
                                "auto_round:auto_awq)");
  const auto layout = packing == "auto_round:auto_awq" ? gguf::IntegerLayout::Awq : gguf::IntegerLayout::Gptq;
  const auto require = [&](NSDictionary *entry, const std::string &label, const std::string &module) {
    id bits = entry[@"bits"] ?: quantization[@"bits"];
    const uint32_t width = requireWhole(bits, label + " bits");
    if (width >= 16) {
      if (!module.empty()) schemes.push_back({layout, width, 0, false, module});
      return;
    }
    const std::string type = stated(entry, @"data_type") ? requireString(entry, @"data_type", label + " data_type")
                             : stated(quantization, @"data_type")
                                 ? requireString(quantization, @"data_type", "quantization_config data_type")
                                 : "int";
    if (type != "int")
      throw std::invalid_argument(label + " is " + type + "; AutoRound weights load as integers (int)");
    auto scheme = requireIntegerWeights(layout, bits, entry[@"group_size"] ?: quantization[@"group_size"], label);
    if (layout == gguf::IntegerLayout::Awq && scheme.bits != 4)
      throw std::invalid_argument(label + " is 8-bit AWQ; AWQ weights load as 4 bits");
    scheme.module = module;
    schemes.push_back(std::move(scheme));
  };
  require(quantization, "quantization_config", {});
  NSDictionary *extra = stated(quantization, @"extra_config");
  if (extra && ![extra isKindOfClass:[NSDictionary class]])
    throw std::invalid_argument("quantization_config extra_config must be an object");
  for (NSString *module in extra) {
    const std::string name = module.UTF8String;
    const std::string label = "quantization_config extra_config " + name;
    if (![extra[module] isKindOfClass:[NSDictionary class]]) throw std::invalid_argument(label + " must be an object");
    // AutoRound exports literal paths and patterns together. Its regex
    // markers exclude the dots separating module names. As for GPTQ dynamic,
    // let tensor geometry and g_idx distinguish the candidate packings.
    const bool pattern = name.find_first_of("*{}^$|()[]?+\\") != std::string::npos;
    require(extra[module], label, pattern ? std::string{} : name);
  }
}

// A transformers fine-grained FP8 target's quantization, its config.json's
// quantization_config of quant_method "fp8" (Qwen's FP8 releases): E4M3
// weights (fmt e4m3, where stated) times a scale per 128 x 128 block
// (weight_block_size, [128, 128] unless stated; null scales each tensor as a
// whole), which the images load as FP8_128 and the block kernels read
// weights-only (model/SafetensorsImage.hpp); the F32 or BF16 multipliers of
// either scale_fmt, float or ue8m0 (powers of two), are those values. A
// projection it leaves unquantized (modules_to_not_convert) loads as Q8_0 or
// as stored, as --weights says. Its activation scheme plays no part.
void requireFineGrainedFp8Quantization(NSDictionary *quantization, std::vector<gguf::IntegerScheme> &) {
  if (NSArray *block = stated(quantization, @"weight_block_size")) {
    if (![block isKindOfClass:[NSArray class]] || block.count != 2 ||
        requireWhole(block[0], "quantization_config weight_block_size") != kFp8BlockSize ||
        requireWhole(block[1], "quantization_config weight_block_size") != kFp8BlockSize)
      throw std::invalid_argument("quantization_config weight_block_size must be [128, 128]; fine-grained FP8 loads "
                                  "in blocks of 128 x 128");
  }
  if (stated(quantization, @"fmt")) {
    const std::string values = requireString(quantization, @"fmt", "quantization_config fmt");
    if (values != "e4m3")
      throw std::invalid_argument("quantization_config fmt is " + values + "; fine-grained FP8 loads E4M3 weights");
  }
  if (stated(quantization, @"scale_fmt")) {
    const std::string scales = requireString(quantization, @"scale_fmt", "quantization_config scale_fmt");
    if (scales != "float" && scales != "ue8m0")
      throw std::invalid_argument("quantization_config scale_fmt is " + scales +
                                  "; fine-grained FP8 loads scales of float or ue8m0");
  }
}

// Meta's packed INT4 target's quantization, its config.json's
// quantization_config of quant_method "fractional_q4"
// (meta-models/Muse-Glimmer-1.5-30B-INT4): 4-bit codes, two a byte, in
// groups of a block_q4_K's 256 values with an F16 scale and an F16
// fractional zero point each (format "packed", where stated), which the
// images load as the Q4_K its GGUF's converter writes of them, a block a
// group (model/SafetensorsImage.cpp fractionalQuantized). Its vision
// encoder's and its activations' schemes play no part in the text model's
// weights.
void requireFractionalQ4Quantization(NSDictionary *quantization, std::vector<gguf::IntegerScheme> &) {
  const uint32_t group = kQuantFormats[GGUF_FMT_Q4K].block_elements;
  if (requireWhole(quantization[@"bits"], "quantization_config bits") != 4 ||
      requireWhole(quantization[@"group_size"], "quantization_config group_size") != group)
    throw std::invalid_argument("quantization_config of fractional_q4 must be 4 bits in groups of " +
                                std::to_string(group));
  if (stated(quantization, @"format") &&
      requireString(quantization, @"format", "quantization_config format") != "packed")
    throw std::invalid_argument("quantization_config format of fractional_q4 must be packed");
}

// The quantization methods of a transformers quantization_config whose
// weights the images load, each with the check of its configuration: the one
// list both the check and its refusal of any other method read.
struct QuantizationMethod final {
  std::string_view name;
  void (*check)(NSDictionary *, std::vector<gguf::IntegerScheme> &);
};
constexpr QuantizationMethod kQuantizationMethods[]{
    {"modelopt", requireModelOptimizerQuantization},
    {"compressed-tensors", requireCompressedTensorsQuantization},
    {"fp8", requireFineGrainedFp8Quantization},
    {"gptq", requireGptqQuantization},
    {"awq", requireAwqQuantization},
    {"auto-round", requireAutoRoundQuantization},
    {"fractional_q4", requireFractionalQ4Quantization},
};

// The oQh manifest covers only the converted projections. The rest still
// use the ordinary MLX declaration, even when its default is affine.
bool oqhModule(std::string_view path, const Qwen4ExpLayout &layout) {
  if (path.starts_with("language_model.")) path.remove_prefix(sizeof("language_model.") - 1);
  if (!path.starts_with("model.layers.")) return false;
  path.remove_prefix(sizeof("model.layers.") - 1);
  uint32_t layer = 0;
  const auto [end, error] = std::from_chars(path.data(), path.data() + path.size(), layer);
  if (error != std::errc{} || layer >= layout.layers || (end - path.data() > 1 && path.front() == '0')) return false;
  path.remove_prefix(end - path.data());
  if (path == ".mlp.switch_mlp.gate_up_proj" || path == ".mlp.switch_mlp.down_proj" ||
      path == ".mlp.shared_expert.gate_up_proj" || path == ".mlp.shared_expert.down_proj")
    return true;
  if (layer == layout.pleLayer && (path == ".ple.key_proj" || path == ".ple.value_proj")) return true;
  if (layout.isFullAttentionLayer(layer))
    return path == ".self_attn.q_proj" || path == ".self_attn.k_proj" || path == ".self_attn.v_proj" ||
           path == ".self_attn.o_proj" || path == ".self_attn.indexer.index_qk_proj";
  return path == ".linear_attn.in_proj_qkv" || path == ".linear_attn.in_proj_z" || path == ".linear_attn.out_proj";
}

OqhManifest readOqh(NSDictionary *config, const TargetLayout &target) {
  if (!config[@"omlx_oqh"]) return {};
  NSDictionary *block = requireObject(config, @"omlx_oqh", "omlx_oqh");
  if (requireWhole(block[@"version"], "omlx_oqh version") != 2)
    throw std::invalid_argument("unsupported oQh version; Splash reads omlx_oqh version 2");
  const auto *layout = std::get_if<Qwen4ExpLayout>(&target);
  if (!layout || *layout != kQwen4_35BLayout)
    throw std::invalid_argument("oQh version 2 requires Qwen4-35B-A3B");
  NSDictionary *tensors = requireObject(block, @"tensors", "omlx_oqh tensors");
  if (!tensors.count) throw std::invalid_argument("omlx_oqh tensors must not be empty");
  OqhManifest result;
  for (NSString *key in tensors) {
    const std::string path = key.UTF8String;
    if (path.size() != [key lengthOfBytesUsingEncoding:NSUTF8StringEncoding] || !oqhModule(path, *layout))
      throw std::invalid_argument("unsupported oQh module: " + path);
    NSDictionary *entry = requireObject(tensors, key, path);
    const auto code = requireString(entry, @"code", path + " oQh code");
    if (code.size() != [entry[@"code"] lengthOfBytesUsingEncoding:NSUTF8StringEncoding])
      throw std::invalid_argument("invalid oQh code: " + path);
    result.emplace(path, oqhCode(code));
  }
  return result;
}

// A safetensors target's quantization: MLX's "quantization" object, or a
// transformers quantization_config of a method the images load
// (kQuantizationMethods). A checkpoint that states neither (or states null,
// as a config saved from Python may) holds its weights unquantized, as the
// releases of every family do: the images load them as 16-bit weights and
// refuse a tensor of another type by name, which its dtype keys do not tell
// (Qwen's releases state theirs in text_config, Flint's as torch_dtype).
void requireQuantization(NSDictionary *config, std::vector<gguf::IntegerScheme> &schemes) {
  NSDictionary *mlxQuantization = config[@"quantization"];
  if ([mlxQuantization isKindOfClass:[NSDictionary class]]) return requireMlxQuantization(mlxQuantization);
  id quantization = stated(config, @"quantization_config");
  if (!quantization) return;
  if (![quantization isKindOfClass:[NSDictionary class]])
    throw std::invalid_argument("quantization_config must be an object");
  const std::string method = requireString(quantization, @"quant_method", "quantization_config quant_method");
  for (const QuantizationMethod &known : kQuantizationMethods)
    if (method == known.name) return known.check(quantization, schemes);
  std::string methods;
  for (const QuantizationMethod &known : kQuantizationMethods)
    methods += (methods.empty() ? "" : &known == std::end(kQuantizationMethods) - 1 ? " or " : ", ") +
               std::string(known.name);
  throw std::invalid_argument("quantization_config quant_method " + method +
                              " is no method Splash loads: it loads checkpoints of quant_method " + methods +
                              ", MLX checkpoints (" + std::string(safetensors::kMlxAffineFormats) + ", " +
                              std::string(safetensors::kMlxFloatFormats) +
                              "), unquantized BF16 or F16 checkpoints and supported GGUFs");
}

// A DFlash2 checkpoint's config: the draft's layout. Its attention heads
// (one of their pairs, causal or not), window, convolutions and selector must
// be those the draft kernels are built for, and its block at least their
// rows; its hidden size, vocabulary, mask token, RMS epsilon, the finish of
// its logits and how it reads its target the target's; and the target layers
// it reads (target_layer_ids) some of the target's, ascending. Its layers,
// intermediate size and rotary base are its own. The target's values that
// say how it reads its target (num_target_layers, target_hidden_reduction,
// embedding_normalization, capture_final_norm) and the target's tokens
// (valid_vocab_size) it states or leaves to its target, as
// Inkling-2-Mini-DFlash2's release leaves three of them to its serving
// adapter: a config without one takes its target's, and one that states
// another is refused.
DFlashDraftLayout readDraftLayout(NSDictionary *draft, const QwenTargetDimensions &target) {
  NSArray *architectures =
      requireArray(draft, @"architectures", "draft architectures");
  if (architectures.count != 1 ||
      ![architectures[0] isEqual:@"DFlash2DraftModel"])
    throw std::invalid_argument("draft is not a DFlash2 model");
  requireNumbers(draft, "checkpoint", "draft config",
                 {{"hidden_size", target.hiddenSize},
                  {"vocab_size", target.vocabularySize},
                  {"head_dim", SPLASH_DRAFT_HEAD_DIMENSION},
                  {"sliding_window", ExecutionLimits::draftContextTokens},
                  {"rms_norm_eps", target.rmsEpsilon}});
  // Its attention heads, a pair the kernels are built for (draftLayout
  // refuses another), and whether its block rows attend causally
  // (is_causal): Qwen4-35B-A3B's drafts' do, the other families' drafts'
  // see the whole block.
  const DraftAttentionHeads heads{
      .query = requireWhole(draft[@"num_attention_heads"], "draft config num_attention_heads"),
      .kv = requireWhole(draft[@"num_key_value_heads"], "draft config num_key_value_heads"),
      .causal = requireBoolean(draft, @"is_causal", "draft config is_causal")};
  requireBooleans(draft, "draft config",
                  {{"attention_bias", false},
                   {"tie_word_embeddings", false}});
  // What the draft kernels do not run, where a config states it: learned
  // attention sinks, Gemma's norms (1 + w), a token table of the draft's own
  // (it reads its target's rows) and a rotation of interleaved pairs (its
  // RoPE rotates each half against the other, the NeoX style).
  requireStatedBooleans(draft, "draft config",
                        {{"attention_sink_bias", false},
                         {"use_gemma_norm", false},
                         {"has_embed_tokens", false},
                         {"rope_is_neox_style", true},
                         {"is_neox_style", true}});
  // Its output vocabulary, where a config states one of its own
  // (draft_vocab_size): its target's whole vocabulary, which its selector's
  // codebooks hold.
  if (stated(draft, @"draft_vocab_size"))
    requireNumbers(draft, "checkpoint", "draft config", {{"draft_vocab_size", target.vocabularySize}});
  // The count of target layers its ids number, where its config states it
  // (num_target_layers): its target's, so that its ids name the target's
  // layers (a draft numbered by another count, such as Inkling 2's weight
  // layers beside its 48 applications, would read other rows).
  if (stated(draft, @"num_target_layers"))
    requireNumbers(draft, "checkpoint", "draft config", {{"num_target_layers", target.layers}});
  requireEqual(requireString(draft, @"hidden_act", "draft config hidden_act"),
               "silu", "checkpoint", "draft config hidden_act");
  NSDictionary *rope =
      requireObject(draft, @"rope_parameters", "draft config rope_parameters");
  requireEqual(requireString(rope, @"rope_type",
                             "draft config rope_parameters rope_type"),
               "default", "checkpoint", "draft config rope_parameters rope_type");
  // Its rotary dimensions, every one of a head's (partial_rotary_factor 1, as
  // a config may state it beside rope_parameters too), without FoPE.
  for (NSDictionary *object : {draft, rope})
    if (stated(object, @"partial_rotary_factor"))
      requireNumbers(object, "checkpoint", object == rope ? "draft config rope_parameters" : "draft config",
                     {{"partial_rotary_factor", 1.0}});
  requireStatedBooleans(rope, "draft config rope_parameters", {{"use_fope", false}});
  NSDictionary *flash =
      requireObject(draft, @"dflash_config", "draft config dflash_config");
  if (stated(flash, @"num_target_layers"))
    requireNumbers(flash, "checkpoint", "draft config dflash_config", {{"num_target_layers", target.layers}});
  requireStatedBooleans(flash, "draft config dflash_config", {{"attention_sink_bias", false}});
  // Its attention as the kernels run it, where a config names it: grouped
  // query heads (attention_mode gqa), scores scaled by the head width alone
  // (no attention_value_scale) and no projector of the target's rows beyond
  // its fc.
  if (stated(flash, @"attention_mode"))
    requireEqual(requireString(flash, @"attention_mode", "draft config dflash_config attention_mode"), "gqa",
                 "checkpoint", "draft config dflash_config attention_mode");
  for (NSString *key : {@"attention_value_scale", @"projector_type"})
    if (stated(flash, key))
      throw std::invalid_argument("draft config dflash_config " + std::string(key.UTF8String) +
                                  " is unsupported: the draft kernels run none");
  requireNumbers(flash, "checkpoint", "draft config dflash_config",
                 {{"conv_group_size", SPLASH_DRAFT_CONVOLUTION_GROUP},
                  {"conv_kernel_size", SPLASH_DRAFT_CONVOLUTION_TAPS},
                  {"selector_rank", SPLASH_DRAFT_SELECTOR_RANK},
                  {"selector_top_k", SPLASH_DRAFT_CANDIDATES},
                  {"mask_token_id", target.maskToken}});
  // Scales the draft kernels do not take, 1 where a config states them: its
  // logits' multiplier before any softcap (output_multiplier) and its token
  // rows' scale (input_embedding_scale).
  for (const char *scale : {"output_multiplier", "input_embedding_scale"})
    if (stated(flash, @(scale))) requireNumbers(flash, "checkpoint", "draft config dflash_config", {{scale, 1.0}});
  // The block it was trained to fill: the kernels' rows or more, of which a
  // cycle drafts the first (Ornith-1.5-122B's fills 16). Its weights have no
  // part of the block's length.
  if (requireWhole(flash[@"block_size"], "draft config dflash_config block_size") <
      ExecutionLimits::draftQueryRows)
    throw std::invalid_argument("draft config dflash_config block_size is less than the " +
                                std::to_string(ExecutionLimits::draftQueryRows) + " rows a cycle drafts");
  // How a target layer's output row becomes the hidden values the draft reads
  // of it, as the draft was trained (target_hidden_reduction): a
  // hyper-connected target's streams by their mean (Qwen4ExpTarget's
  // capture) or, where its family's drafts read the next layer's mix
  // (QwenTargetDimensions::draftReadsNextMix), the mix of them the next
  // layer's mixer reads; another's row as it is. A config without it states
  // its target's.
  const std::string_view reduction =
      !target.hyperConnected() ? "none" : target.draftReadsNextMix ? "next_layer_mix" : "stream_mean";
  if (stated(flash, @"target_hidden_reduction"))
    requireEqual(requireString(flash, @"target_hidden_reduction", "draft config target_hidden_reduction"),
                 reduction, "checkpoint", "draft config dflash_config target_hidden_reduction");
  // Its rows of its own tokens as they were made (embedding_normalization):
  // the token table's rows through their norm where its target's first layer
  // reads them so (QwenTargetDimensions::draftEmbeddingNorm), else as stored.
  if (stated(flash, @"embedding_normalization"))
    requireEqual(requireString(flash, @"embedding_normalization", "draft config embedding_normalization"),
                 target.draftEmbeddingNorm ? "folded_rmsnorm" : "none", "checkpoint",
                 "draft config dflash_config embedding_normalization");
  // Its head's finish, its target's (QwenTargetDimensions::logitSoftcap and
  // vocabularyTokens): the softcap, which its selector's scores take after
  // their edges (selector_softcap_mode after_correction, the one placement
  // the selector runs), stated where its target has one; and its tokens
  // (valid_vocab_size). The drafts of a target whose drafts take no softcap
  // (QwenTargetDimensions::draftSoftcap) state none, or 0, and no placement
  // of one.
  if (!target.draftSoftcap) {
    if (stated(flash, @"final_logit_softcapping"))
      requireNumbers(flash, "checkpoint", "draft config dflash_config", {{"final_logit_softcapping", 0}});
    if (stated(flash, @"selector_softcap_mode"))
      throw std::invalid_argument("draft config dflash_config selector_softcap_mode places a softcap, and the "
                                  "target's drafts take none");
  } else if (target.logitSoftcap != 0.0F || stated(flash, @"final_logit_softcapping")) {
    requireNumbers(flash, "checkpoint", "draft config dflash_config",
                   {{"final_logit_softcapping", target.logitSoftcap}});
    requireEqual(requireString(flash, @"selector_softcap_mode", "draft config selector_softcap_mode"),
                 "after_correction", "checkpoint", "draft config dflash_config selector_softcap_mode");
  }
  if (stated(flash, @"valid_vocab_size"))
    requireNumbers(flash, "checkpoint", "draft config dflash_config", {{"valid_vocab_size", target.tokens()}});
  // The ids of the rows it reads (QwenTargetDimensions::draftReadsLayerInputs):
  // a target layer's output rows, or the rows passed into a layer, the id
  // past the target's layers its final norm's rows, whether it reads them
  // (capture_final_norm).
  NSArray *ids = requireArray(flash, @"target_layer_ids", "draft config target_layer_ids");
  std::vector<uint32_t> targetLayers;
  for (id value : ids) {
    targetLayers.push_back(
        requireWhole(value, "draft config target_layer_ids " + std::to_string(targetLayers.size())));
    if (targetLayers.back() >= target.draftReadableLayers())
      throw std::invalid_argument(target.draftReadsNextMix
                                      ? "draft config target_layer_ids names the target's last layer or past it, "
                                        "which no next layer's mix follows"
                                      : "draft config target_layer_ids names a layer past the target's");
  }
  const bool finalNorm = !targetLayers.empty() && targetLayers.back() == target.layers;
  if (stated(flash, @"capture_final_norm"))
    requireBooleans(flash, "draft config dflash_config", {{"capture_final_norm", finalNorm}});
  const DFlashDraftLayout layout =
      draftLayout(target.hiddenSize, target.vocabularySize,
                  requireWhole(draft[@"num_hidden_layers"], "draft config num_hidden_layers"),
                  requireWhole(draft[@"intermediate_size"], "draft config intermediate_size"),
                  requireNumber(rope[@"rope_theta"], "draft config rope_parameters rope_theta").floatValue,
                  targetLayers, heads, target.rmsEpsilon);
  // Every layer slides (layer_types), as the draft kernels attend each
  // layer's window (sliding_window) alone: a full layer read as sliding
  // drafts from keys it was not trained on, and decodes slower.
  requireLayerTypes(requireArray(draft, @"layer_types", "draft config layer_types"), layout.layers,
                    [](uint32_t) { return @"sliding_attention"; }, "checkpoint", "draft config layer_types");
  return layout;
}

// Muse Glimmer 1.5's vision config (muse_glimmer_vision), as its release's
// config.json and the installer's derivation from its mmproj state it: the
// tower the layout describes, of a video group's temporal frames, its exact
// GELU, its windows and full layers (ops::museGlimmerAttendsWhole), its
// RoPE's base, and the 1.5 tower's position sampling and video compression,
// the patches its pool averages (a config of another is another tower,
// whatever the tower serves of it).
void validateMuseGlimmerVisionConfig(NSDictionary *vision, const ops::VisionLayout &layout, TargetSource source) {
  requireEqual(requireString(vision, @"model_type", "vision config model_type"), "muse_glimmer_vision",
               sourceName(source), "vision config model_type");
  requireNumbers(vision, sourceName(source), "vision config",
                 {{"num_hidden_layers", layout.depth},
                  {"hidden_size", layout.hiddenSize},
                  {"num_attention_heads", layout.heads},
                  {"intermediate_size", layout.intermediateSize},
                  {"patch_size", layout.patchSize},
                  {"merge_size", layout.spatialMerge},
                  {"patch_temporal", ops::kVideoGroupFrames},
                  {"pos_emb_height", layout.positionGridSide},
                  {"pos_emb_width", layout.positionGridSide},
                  {"layer_norm_eps", SPLASH_MUSE_GLIMMER_VISION_NORM_EPSILON},
                  {"video_compression_ratio", layout.videoPool * layout.videoPool}});
  requireEqual(requireString(vision, @"hidden_act", "vision config hidden_act"), "gelu", sourceName(source),
               "vision config hidden_act");
  requireBooleans(vision, "vision config", {{"use_ij_pos_encoding", true}});
  requireLayerTypes(
      requireArray(vision, @"layer_types", "vision config layer_types"), layout.depth,
      [&](uint32_t layer) {
        return ops::museGlimmerAttendsWhole(layer, layout.depth) ? @"full_attention" : @"window_attention";
      },
      sourceName(source), "vision config layer_types");
  if (vision[@"rope_parameters"])
    requireNumbers(requireObject(vision, @"rope_parameters", "vision config rope_parameters"), sourceName(source),
                   "vision config rope_parameters", {{"rope_theta", SPLASH_MUSE_GLIMMER_VISION_ROPE_THETA}});
}

// The vision tower's config, config.json's vision_config, which the
// installer derives from a GGUF's mmproj too: the tower the layout describes,
// a Qwen tower over RGB patches of two frames, without deepstack layers; or
// Inkling's (inkling2_vision, in transformers' names as its config.json
// states them: its patches' side and merge as native_patch_size and
// adapter_merge_size or patch_size and spatial_merge_size, its MLP as a
// ratio of its width), over RGB patches of one frame into a projector
// without biases, of the exact GELU transformers' default activation is.
void validateVisionConfig(NSDictionary *vision, const ops::VisionLayout &layout,
                          TargetSource source) {
  // Hy4's, in the keys of tencent's config.json, which the installer writes
  // from a hy_v4_flash mmproj: one frame of RGB patches, a position grid of
  // max_image_size / patch_size a side and the rmsnorm_mlp_adapter projector.
  if (layout.tower == ops::VisionTower::Hy4) {
    requireNumbers(vision, sourceName(source), "vision config",
                   {{"num_hidden_layers", layout.depth},
                    {"hidden_size", layout.hiddenSize},
                    {"num_attention_heads", layout.heads},
                    {"intermediate_size", layout.intermediateSize},
                    {"out_hidden_size", layout.outputHiddenSize},
                    {"patch_size", layout.patchSize},
                    {"spatial_merge_size", layout.spatialMerge},
                    {"num_channels", ops::kImageChannels},
                    {"max_image_size", layout.positionGridSide * layout.patchSize}});
    requireEqual(requireString(vision, @"projector_type", "vision config projector_type"), "rmsnorm_mlp_adapter",
                 sourceName(source), "vision config projector_type");
    return;
  }
  if (layout.tower == ops::VisionTower::MuseGlimmer) {
    validateMuseGlimmerVisionConfig(vision, layout, source);
    return;
  }
  if (layout.tower == ops::VisionTower::Inkling) {
    // Its model type and the width it projects into, its text model's, where
    // it states them: a vision config that names neither is its checkpoint's
    // tower, as a text_config that names no model type is its checkpoint's
    // text model (describeSourceModel; ddalcu/Inkling-2-Mini-MLX-8bit's).
    if (vision[@"model_type"])
      requireEqual(requireString(vision, @"model_type", "vision config model_type"), "inkling2_vision",
                   sourceName(source), "vision config model_type");
    if (vision[@"text_hidden_size"])
      requireNumbers(vision, sourceName(source), "vision config", {{"text_hidden_size", layout.outputHiddenSize}});
    requireNumbers(vision, sourceName(source), "vision config",
                   {{"num_hidden_layers", layout.depth},
                    {"hidden_size", layout.hiddenSize},
                    {"num_attention_heads", layout.heads},
                    {"mlp_ratio", double(layout.intermediateSize) / layout.hiddenSize},
                    {"projection_hidden_dim", layout.mergedHiddenSize},
                    {"posemb_grid_size", layout.positionGridSide},
                    {"layer_norm_eps", SPLASH_INKLING_VISION_NORM_EPSILON}});
    // Its patches' side and merge, which transformers stores as patch_size
    // and spatial_merge_size, the release's names its aliases: either, or
    // both alike.
    struct Spelling final {
      const char *release, *stored;
      uint32_t value;
    };
    for (const Spelling &size : {Spelling{"native_patch_size", "patch_size", layout.patchSize},
                                 Spelling{"adapter_merge_size", "spatial_merge_size", layout.spatialMerge}}) {
      if (vision[@(size.stored)])
        requireNumbers(vision, sourceName(source), "vision config", {{size.stored, size.value}});
      if (vision[@(size.release)] || !vision[@(size.stored)])
        requireNumbers(vision, sourceName(source), "vision config", {{size.release, size.value}});
    }
    requireBooleans(vision, "vision config", {{"projector_bias", false}});
    if (vision[@"hidden_act"])
      requireEqual(requireString(vision, @"hidden_act", "vision config hidden_act"), "gelu", sourceName(source),
                   "vision config hidden_act");
    // Its RoPE, axial over the encoder's base, which a config states only to
    // set transformers' defaults.
    if (vision[@"rope_parameters"]) {
      NSDictionary *rope = requireObject(vision, @"rope_parameters", "vision config rope_parameters");
      if (rope[@"rope_type"])
        requireEqual(requireString(rope, @"rope_type", "vision config rope_type"), "axial", sourceName(source),
                     "vision config rope_type");
      if (rope[@"rope_theta"])
        requireNumbers(rope, sourceName(source), "vision config rope_parameters",
                       {{"rope_theta", SPLASH_INKLING_VISION_ROPE_THETA}});
    }
    return;
  }
  requireNumbers(vision, sourceName(source), "vision config",
                 {{"depth", layout.depth},
                  {"hidden_size", layout.hiddenSize},
                  {"num_heads", layout.heads},
                  {"intermediate_size", layout.intermediateSize},
                  {"out_hidden_size", layout.outputHiddenSize},
                  {"patch_size", layout.patchSize},
                  {"spatial_merge_size", layout.spatialMerge},
                  {"temporal_patch_size", 2},
                  {"in_channels", ops::kImageChannels},
                  {"num_position_embeddings", layout.positionGridSide * layout.positionGridSide}});
  requireEqual(requireString(vision, @"hidden_act", "vision config hidden_act"), "gelu_pytorch_tanh",
               sourceName(source), "vision config hidden_act");
  if (requireArray(vision, @"deepstack_visual_indexes", "vision config deepstack_visual_indexes").count)
    throw std::invalid_argument("vision deepstack layers are unsupported");
}

// The descriptor, named name, of an upstream model of the family its text
// config's model type names, from the source formats its record names, with
// each config checked: the target's, as those formats require, its vision
// tower's, and its DFlash2 draft's, whose layout it reads (readDraftLayout),
// unless draft is nil. A GGUF MoE target has the routed experts its config
// states (ggufRoutedExperts).
ModelDescriptor describeSourceModel(std::string name, std::string_view targetFormat,
                                    std::string_view visionFormat, NSDictionary *config,
                                    NSDictionary *draft) {
  // A family whose config is flat (flatConfig) holds its text model's keys
  // in the config itself, which then names its model type.
  bool flat = false;
  forEachFamily([&](const auto &layout) {
    flat = flat || (layout.flatConfig && [config[@"model_type"] isEqual:@(std::string(layout.modelType).c_str())]);
  });
  NSDictionary *text = flat ? config : config[@"text_config"];
  if (![text isKindOfClass:[NSDictionary class]]) throw unsupportedModel("its config has no text_config");
  // A text_config that names no model type is its checkpoint's text model,
  // whose type is the one its config names with _text after it, as every
  // family's checkpoints name theirs (inkling2_loop_text of inkling2_loop;
  // ddalcu/Inkling-2-Mini-MLX-8bit's text_config names none, and
  // install/gguf.py names a GGUF's checkpoint by the same rule).
  const std::string type = text[@"model_type"] ? requireString(text, @"model_type", "text model type")
                                               : requireString(config, @"model_type", "model type") + "_text";
  // The rest of the text model's keys: text_config's, and where it states
  // none, the config's own, where transformers' composite configs keep the
  // keys their model reads beside its text model (its head's
  // tie_word_embeddings, its generation's eos_token_id): the releases of
  // Qwen3.5-122B-A10B state tie_word_embeddings, and Inkling 2's
  // eos_token_id, at their top level alone.
  if (!flat) {
    NSMutableDictionary *keys = [config mutableCopy];
    [keys addEntriesFromDictionary:text];
    text = keys;
  }
  TargetSource targetSource;
  // "mlx-affine" names every safetensors target, as installations record it.
  if (targetFormat == "mlx-affine") targetSource = TargetSource::Safetensors;
  else if (targetFormat == "gguf") targetSource = TargetSource::Gguf;
  else throw std::invalid_argument("unsupported target source format: " + std::string(targetFormat));
  // The family of the model type whose sizes the config holds, as
  // Qwen3.6-35B-A3B's and Qwen3.5-122B-A10B's tell those two apart; of none,
  // the refusal names how it differs from the one it matches furthest.
  std::optional<TargetLayout> target;
  std::optional<SizeDifference> nearest;
  forEachFamily([&](const auto &layout) {
    if (!readsModelType(layout, type) || layout.flatConfig != flat || target) return;
    auto difference = sizeDifference(text, layout, targetSource);
    if (!difference) target = layout;
    else if (!nearest || difference->matched > nearest->matched) nearest = std::move(difference);
  });
  if (!target) throw unsupportedModel(nearest ? nearest->difference : "text model type " + type);
  VisionSource visionSource;
  if (visionFormat == "none") visionSource = VisionSource::None;
  else if (visionFormat == "safetensors") visionSource = VisionSource::Safetensors;
  else if (visionFormat == "gguf") visionSource = VisionSource::Gguf;
  else throw std::invalid_argument("unsupported vision source format: " + std::string(visionFormat));
  // Without a draft config the descriptor has no draft: the installer's check
  // before it chose one (inspectSourceConfiguration), or a model installed
  // without one.
  DFlashDraftLayout dflashLayout;
  std::vector<gguf::IntegerScheme> schemes;
  std::visit([&](auto &layout) {
    validateTextConfig(text, layout, targetSource);
    if (targetSource == TargetSource::Safetensors) requireQuantization(config, schemes);
    if (targetSource == TargetSource::Gguf && layout.ffnKind == QwenFfnKind::SparseMoe)
      layout.experts = ggufRoutedExperts(text, layout);
    if constexpr (std::is_same_v<std::decay_t<decltype(layout)>, Hy4Layout>) {
      if (draft) throw std::invalid_argument("Hy4-flash drafts with its MTP block or DFly2, not a DFlash2 draft");
      if (visionSource == VisionSource::Safetensors)
        throw std::invalid_argument("Hy4-flash's vision tower loads from a GGUF mmproj only");
    }
    if (draft && layout.latentFamily())
      throw std::invalid_argument(std::string(layout.family) + " decodes without a DFlash2 draft");
    if (draft && layout.draftChoosesMaskToken()) layout.maskToken = draftMaskToken(draft, layout);
    if (draft) dflashLayout = readDraftLayout(draft, layout);
  }, *target);
  if (draft && stated(draft, @"quantization_config")) {
    NSDictionary *quantization = requireObject(draft, @"quantization_config", "draft quantization_config");
    if (!std::holds_alternative<MuseGlimmerLayout>(*target) ||
        ![quantization[@"quant_method"] isEqual:@"fractional_q4"])
      throw std::invalid_argument("only Muse Glimmer's fractional_q4 draft loads quantized weights");
    requireFractionalQ4Quantization(quantization, schemes);
    dflashLayout.fractionalQ4 = true;
  }
  // The family's tower, projecting into its text model's width.
  const ops::VisionLayout vision = std::visit(
      [](const auto &layout) { return ops::visionLayout(layout.visionTower, layout.hiddenSize); }, *target);
  ModelDescriptor result =
      makeModelDescriptor(std::move(name), *target, dflashLayout, vision, targetSource, visionSource);
  // An AutoRound export can have thousands of per-module overrides.
  std::ranges::sort(schemes, {}, &gguf::IntegerScheme::module);
  result.integerSchemes = std::move(schemes);
  if (targetSource == TargetSource::Safetensors) result.oqh = readOqh(config, *target);
  if (result.hasVision())
    validateVisionConfig(requireObject(config, @"vision_config", "vision config"), result.vision,
                         result.targetSource);
  return result;
}

// The attention of a target whose full-attention layers select blocks (a
// block indexer): a verify row attends its top blocks, and a row whose
// history holds no more than those attends it all, through its page table.
// None for a target whose rows attend every token.
std::optional<SparseKvShape> sparseKvShape(const QwenHybridLayout &layout) {
  if (layout.kvLayout().reads != kv::Reads::SelectedBlocks) return std::nullopt;
  return SparseKvShape{.blockTokens = layout.indexerBlockTokens,
                       .selectedBlocks = layout.indexerTopBlocks,
                       .verifyRows = ExecutionLimits::targetVerifyRows,
                       .denseHistoryTokens = layout.indexerTokens()};
}

} // namespace

ModelDescriptor makeModelDescriptor(std::string name, TargetLayout target,
                                    DFlashDraftLayout draft,
                                    ops::VisionLayout vision,
                                    TargetSource targetSource,
                                    VisionSource visionSource) {
  ModelDescriptor result;
  result.name = std::move(name);
  result.target = target;
  result.draft = draft;
  result.vision = vision;
  result.targetSource = targetSource;
  result.visionSource = visionSource;
  std::visit(
      [&](const auto &layout) {
        result.capabilities = {layout.vocabularySize,
                               layout.nativeContextTokens,
                               sparseKvShape(layout),
                               vision.patchSize,
                               vision.videoPool,
                               vision.tower == ops::VisionTower::Hy4};
        result.targetKvLayout = layout.kvLayout();
        result.stateLayout = {layout.gdnStateLayout(), draft.stateLayout()};
      },
      target);
  return result;
}

bool ModelDescriptor::valid() const noexcept {
  // A loop adapter's folder exactly with a looped target (withLoopAdapter).
  const auto *qwen4 = std::get_if<Qwen4ExpLayout>(&target);
  if (loopAdapter.has_value() != (qwen4 && qwen4->looped())) return false;
  if (name.empty() || targetSource == TargetSource{} || visionSource == VisionSource{} ||
      !capabilities.vocabularySize ||
      !capabilities.maximumContextTokens ||
      !targetKvLayout.valid() || !stateLayout.valid() ||
      stateLayout.draft != draft.stateLayout()) {
    return false;
  }
  return std::visit(
      [&](const auto &layout) {
        // A draft reads the target's rows and shares its vocabulary head; a
        // model without one decodes one token a cycle.
        const bool draftFits =
            draft.mtp() ? ((layout.hy4.mtpEnabled ? layout.hy4.nextnLayers == (layout.hy4.mtpExternal ? 0 : 1)
                                                   : layout.hy4.dflyEnabled && !layout.hy4.nextnLayers) &&
                           draft.hiddenSize == layout.hiddenSize && draft.vocabularySize == layout.vocabularySize)
            // Hy4 may run without a drafter (--draft-model none).
            : (!draft.present() && layout.hy4.present()) ||
                  (layout.hiddenSize == draft.hiddenSize && draft.targetLayerCount &&
                   draft.targetLayerCount <= ExecutionLimits::maximumDraftTargetLayers &&
                   draft.targetLayers[draft.targetLayerCount - 1] < layout.draftReadableLayers() &&
                   // A family whose drafts choose the mask token holds its draft's.
                   (!layout.draftChoosesMaskToken() ||
                    (layout.maskToken >= layout.firstDraftMaskToken &&
                     layout.maskToken <= layout.lastDraftMaskToken)));
        return layout.vocabularySize == capabilities.vocabularySize &&
               vision.outputHiddenSize == layout.hiddenSize && draftFits &&
               layout.servedContextTokens(ropeScaling) ==
                   capabilities.maximumContextTokens &&
               // YaRN stretches the native window, at most to the family's
               // YaRN window.
               (!ropeScaling.yarn() ||
                (ropeScaling.originalContextTokens == layout.nativeContextTokens &&
                 capabilities.maximumContextTokens <= layout.yarnContextTokens)) &&
               capabilities.sparseKv == sparseKvShape(layout) &&
               (!capabilities.sparseKv || capabilities.sparseKv->blockTokens == SPLASH_ATTENTION_BLOCK_TOKENS) &&
               vision.tower == layout.visionTower && capabilities.imagePatchPixels == vision.patchSize &&
               capabilities.videoPool == vision.videoPool &&
               capabilities.imageRowNewlines == (vision.tower == ops::VisionTower::Hy4) &&
               layout.kvLayout() == targetKvLayout &&
               layout.gdnStateLayout() == stateLayout.target;
      },
      target);
}

ModelDescriptor servedFor(ModelDescriptor model, uint32_t contextTokens) {
  if (model.ropeScaling.yarn())
    throw std::invalid_argument("the target's RoPE is already scaled");
  std::visit(
      [&](const auto &layout) {
        if (contextTokens <= layout.nativeContextTokens)
          return;
        if (contextTokens > layout.yarnContextTokens)
          throw std::invalid_argument(
              std::string(layout.family) + " serves at most " +
              std::to_string(layout.maximumContextTokens()) + " tokens of context");
        model.ropeScaling = {.factor = static_cast<double>(contextTokens) / layout.nativeContextTokens,
                             .originalContextTokens = layout.nativeContextTokens};
        model.capabilities.maximumContextTokens = layout.servedContextTokens(model.ropeScaling);
      },
      model.target);
  return model;
}

ModelDescriptor withLoopAdapter(ModelDescriptor model, const std::filesystem::path &adapter) {
  @autoreleasepool {
    const auto *target = std::get_if<Qwen4ExpLayout>(&model.target);
    if (!target || !target->hyperConnected())
      throw std::invalid_argument("a loop adapter runs on a Qwen4 target alone");
    std::string manifestDigest;
    NSDictionary *manifest = readObject(adapter / kLoopAdapterManifest, "loop adapter manifest", &manifestDigest);
    const std::string weightsDigest = fileDigest(adapter / kLoopAdapterWeights, "loop adapter weights");
    // The open-channel recurrence the target's loop steps run
    // (model/Qwen4Loop.hpp): each pass's entry from the pass before's exit
    // and the loop's anchor, matched in RMS, and its mixers from that exit;
    // no contrast after the loop, no LoRA and no draft bridges.
    const std::string_view where = "loop adapter";
    requireEqual(requireString(manifest, @"format", "loop adapter format"), "mlx_serve_looped_qwen4_exp_v1",
                 "adapter", "loop adapter format");
    requireNumbers(manifest, "adapter", where,
                   {{"hc_count", target->hyperConnections}, {"hidden_size", target->hiddenSize},
                    {"loop_cd_omega", 0}, {"coda_lora_layers", 0}});
    requireEqual(requireString(manifest, @"mixer_source", "loop adapter mixer_source"), "core_exit", "adapter",
                 "loop adapter mixer_source");
    requireEqual(requireString(manifest, @"s_hat_mode", "loop adapter s_hat_mode"), "rms_match", "adapter",
                 "loop adapter s_hat_mode");
    requireBooleans(manifest, where, {{"delta_rms_match", true}});
    requireStatedBooleans(manifest, where, {{"sushi_compat", false}, {"has_dflash_bridges", false}});
    const uint32_t first = requireWhole(manifest[@"core_start"], "loop adapter core_start");
    const uint32_t end = requireWhole(manifest[@"core_end"], "loop adapter core_end");
    const uint32_t passes = requireWhole(manifest[@"num_passes"], "loop adapter num_passes");
    uint64_t mixers = 0;
    for (id value : requireArray(manifest, @"mixer_layers", "loop adapter mixer_layers")) {
      const uint32_t layer = requireWhole(value, "loop adapter mixer_layers");
      if (layer >= 64) throw std::invalid_argument("loop adapter mixer layer past 63");
      mixers |= uint64_t{1} << layer;
    }
    if (!target->loopFits(first, end, passes, mixers))
      throw std::invalid_argument("the loop adapter's loop does not fit " + std::string(target->family) +
                                  ": whole periods of its attention layers after its PLE layer, its mixers inside, "
                                  "at least two passes");
    const Qwen4ExpLayout looped = target->withLoop(first, end, passes, mixers);
    // The draft reads each layer's last pass, whose rows the layers after it read.
    for (uint32_t index = 0; index < model.draft.targetLayerCount; ++index)
      model.draft.targetLayers[index] = looped.loop().lastApplication(model.draft.targetLayers[index]);
    model.target = looped;
    model.targetKvLayout = looped.kvLayout();
    model.stateLayout.target = looped.gdnStateLayout();
    model.sourceIdentity = weightDigest(model.sourceIdentity + "\n" + manifestDigest + "\n" + weightsDigest);
    model.loopAdapter = adapter;
    if (!model.valid()) throw std::invalid_argument("the looped model is invalid");
    return model;
  }
}

std::vector<FamilyFacts> familyFacts() {
  std::vector<FamilyFacts> facts;
  forEachFamily([&](const auto &layout) {
    facts.push_back({.family = layout.family,
                     .experts = layout.ffnKind == QwenFfnKind::SparseMoe,
                     .recurrentState = layout.gdnStateLayout().layers > 0,
                     .pleTable = layout.pleNgram > 0 || layout.hy4.engramNgram > 0,
                     .sparseKv = sparseKvShape(layout).has_value(),
                     .denseFfn = layout.ffnKind == QwenFfnKind::Dense,
                     .contextTokens = layout.nativeContextTokens,
                     .maximumContextTokens = layout.maximumContextTokens(),
                     .activations = layout.activations == ops::Int8Activations::On ? "auto" : "bf16",
                     .kvFormats = layout.kvFormats});
  });
  return facts;
}

std::optional<std::string> kvFormatRefusal(const ModelDescriptor &model, kv::Format format) {
  if (model.kvFormats() & kv::formatBit(format)) return std::nullopt;
  // A rotated format turns each head by a Hadamard rotation of its width
  // (SPLASH_KV_ROTATION_FITS), which a family takes where its heads fit it
  // and its attention kernels read rotated heads; a row that is a token's key
  // and its value at once (kv::Layout::sharedKeyValue) takes those of one
  // width for both.
  if (kv::rotated(format))
    return "--kv-format " + std::string(kv::formatName(format)) +
           (model.targetKvLayout.sharedKeyValue
                ? " stores keys and values at two widths, and " + std::string(model.family()) +
                      " keeps one row a token as both its key and its value"
                : std::string(" takes KV heads a power of two of at least 32 dimensions wide and attention kernels "
                              "that read them rotated")) +
           "; " + std::string(model.family()) + " takes " + kv::formatChoices(model.kvFormats());
  // The families trained with it, beside the formats every family takes.
  std::string trained;
  forEachFamily([&](const auto &family) {
    if (family.kvFormats & ~kv::kElementFormats & kv::formatBit(format))
      trained += (trained.empty() ? "" : " and ") + std::string(family.family);
  });
  return "--kv-format " + std::string(kv::formatName(format)) +
         (trained.empty() ? " is no KV format Splash serves" : " is the KV format " + trained + " was trained with") +
         "; " + std::string(model.family()) + " takes " + kv::formatChoices(model.kvFormats());
}

namespace {

// A PEFT LoRA adapter's configuration, of the plain kind Splash applies: a
// rank and alpha for every module, or a module's own from rank_pattern and
// alpha_pattern, B (A x) alone. A variant that changes what a module
// computes (DoRA, a bias) or what the adapter holds beside its modules is
// refused rather than applied as if it were plain.
LoraAdapterLayout describeLoraAdapter(NSDictionary *config) {
  const std::string label = "LoRA adapter config";
  if (requireString(config, @"peft_type", label + " peft_type") != "LORA")
    throw std::invalid_argument("the LoRA adapter is not a PEFT LoRA (peft_type)");
  // PEFT initializes a layer before loading A and B. Only initializers
  // that leave the base weight intact preserve the saved additive update.
  if (id init = stated(config, @"init_lora_weights")) {
    if (![init isKindOfClass:[NSString class]]) {
      requireBoolean(config, @"init_lora_weights", label + " init_lora_weights");
    } else if (![@[@"gaussian", @"eva", @"orthogonal", @"mica", @"nora"] containsObject:[init lowercaseString]]) {
      throw std::invalid_argument("unsupported LoRA init_lora_weights: export a standard PEFT LoRA adapter "
                                  "for the original base model before loading it in Splash");
    }
  }
  const auto set = [&](NSString *key) {
    id value = config[key];
    if (!value || value == [NSNull null]) return false;
    // An empty KaSA config enables default base truncation and a learned diagonal.
    if ([key isEqualToString:@"kasa_config"]) return true;
    if ([value isKindOfClass:[NSNumber class]]) return static_cast<bool>([value boolValue]);
    if ([value isKindOfClass:[NSString class]]) return ![value isEqualToString:@"none"];
    if ([value respondsToSelector:@selector(count)]) return [value count] != 0;
    return true;
  };
  // Every such key the adapter sets, named at once; PEFT's target_parameters
  // are the routed experts' fused weights (a MoE's mlp.experts), on which
  // Splash runs no update. layers_to_transform and layers_pattern are none:
  // they choose the layers PEFT trains, whose modules alone the adapter's
  // file holds, and the file's modules are what Splash applies.
  std::string variants;
  for (NSString *key in @[@"use_dora", @"bias", @"lora_bias", @"fan_in_fan_out",
                         @"modules_to_save", @"use_qalora", @"trainable_token_indices",
                         @"layer_replication", @"alora_invocation_tokens", @"target_parameters", @"arrow_config",
                         @"use_bdlora", @"megatron_config", @"kasa_config"])
    if (set(key)) {
      std::string named = key.UTF8String;
      if ([key isEqualToString:@"target_parameters"]) {
        id parameters = config[key];
        std::string list;
        if ([parameters isKindOfClass:[NSArray class]])
          for (id parameter in (NSArray *)parameters)
            if ([parameter isKindOfClass:[NSString class]]) list += (list.empty() ? "" : ", ") + std::string([parameter UTF8String]);
        named += " (" + (list.empty() ? std::string("parameters") : list) +
                 ": LoRA of routed experts, which Splash runs none of; it applies lm_head and the decoder layers' "
                 "self_attn q_proj, k_proj, v_proj, o_proj and gate_proj, linear_attn in_proj_qkv, in_proj_z, "
                 "in_proj_b, in_proj_a and out_proj, mlp gate_proj, up_proj and down_proj, and mlp.shared_expert's)";
      }
      variants += (variants.empty() ? "" : ", ") + named;
    }
  if (!variants.empty())
    throw std::invalid_argument("the LoRA adapter sets " + variants + ", which Splash does not apply");
  const double rank = requireNumber(config[@"r"], label + " r").doubleValue;
  const double alpha = requireNumber(config[@"lora_alpha"], label + " lora_alpha").doubleValue;
  if (rank < 1 || rank > LoraAdapterLayout::kMaximumRank || rank != std::floor(rank) || !std::isfinite(alpha) ||
      alpha <= 0)
    throw std::invalid_argument("the LoRA adapter's rank is not in [1, " +
                                std::to_string(LoraAdapterLayout::kMaximumRank) + "] or its alpha is not positive");
  const bool useRslora = stated(config, @"use_rslora") && requireBoolean(config, @"use_rslora", label + " use_rslora");
  // rsLoRA scales by alpha over the rank's root.
  const double scale = alpha / (useRslora ? std::sqrt(rank) : rank);
  const float scaleFloat = static_cast<float>(scale);
  if (!std::isfinite(scaleFloat) || scaleFloat <= 0.0f)
    throw std::invalid_argument("the LoRA adapter's scale is not a positive finite float");
  LoraAdapterLayout layout;
  layout.rank = static_cast<uint32_t>(rank);
  layout.scale = scaleFloat;
  layout.alpha = alpha;
  layout.rsLora = useRslora;
  // Each pattern's keys: module names or their trailing parts, of the
  // characters PEFT's re and std::regex read alike, as PEFT matches them.
  const auto pattern = [&](NSString *key, const auto &take) {
    id value = config[key];
    if (!value || value == [NSNull null]) return;
    if (![value isKindOfClass:[NSDictionary class]])
      throw std::invalid_argument("the LoRA adapter's " + std::string(key.UTF8String) + " is not an object");
    for (id name in (NSDictionary *)value) {
      const std::string text = [name isKindOfClass:[NSString class]] ? std::string([name UTF8String]) : "";
      if (text.empty() || !std::all_of(text.begin(), text.end(), [](char c) {
            return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.';
          }))
        throw std::invalid_argument("the LoRA adapter's " + std::string(key.UTF8String) + " key \"" + text +
                                    "\" is not a module name Splash matches");
      take(text, requireNumber(((NSDictionary *)value)[name], label + " " + key.UTF8String + " " + text).doubleValue);
    }
  };
  pattern(@"rank_pattern", [&](const std::string &name, double value) {
    if (value < 1 || value > LoraAdapterLayout::kMaximumRank || value != std::floor(value))
      throw std::invalid_argument("the LoRA adapter's rank_pattern rank of " + name + " is not in [1, " +
                                  std::to_string(LoraAdapterLayout::kMaximumRank) + "]");
    layout.rankPattern[name] = static_cast<uint32_t>(value);
  });
  pattern(@"alpha_pattern", [&](const std::string &name, double value) {
    if (!std::isfinite(value) || value <= 0)
      throw std::invalid_argument("the LoRA adapter's alpha_pattern alpha of " + name + " is not positive");
    layout.alphaPattern[name] = value;
  });
  return layout;
}

} // namespace

ModelDescriptor inspectModelRoot(const std::filesystem::path &root) {
  @autoreleasepool {
    std::string sourceIdentity;
    NSDictionary *record = readObject(root / "model.json", "resolved model", &sourceIdentity);
    requireNumbers(record, "assembly", "model record", {{"version", 1}});
    std::string name = requireString(record, @"model", "model name");
    const std::string targetFormat = requireString(record, @"target_format", "target format");
    const std::string visionFormat = requireString(record, @"vision_format", "vision format");
    NSDictionary *config = readObject(root / "config.json", "upstream model config");
    // A model decodes with its draft, in draft/: a DFlash2 draft; or,
    // installed without one (--draft-model none), one token a cycle.
    // Hy4-flash's DFly2, its GGUF there, drafts beside the embedded MTP
    // block, or alone on a GGUF without one.
    const bool hy4Dfly = std::filesystem::exists(root / Hy4DflyLayout::directory / Hy4DflyLayout::fileName);
    // Another Hy4-flash GGUF's MTP block, for a target without one: the files
    // the model record lists under mtp/. The record names them, and not the
    // folder's mere presence, so that the model's identity, which keys its
    // caches and its step costs, changes with the block.
    bool hy4Mtp = false;
    if (NSDictionary *files = record[@"files"]; [files isKindOfClass:[NSDictionary class]]) {
      const std::string prefix = std::string(Hy4MtpSource::directory) + "/";
      for (NSString *file in files)
        hy4Mtp = hy4Mtp || [file hasPrefix:[NSString stringWithUTF8String:prefix.c_str()]];
    }
    if (hy4Mtp && !std::filesystem::is_directory(root / Hy4MtpSource::directory))
      throw std::invalid_argument("the model record lists an MTP block's files, but the model holds no mtp/");
    NSDictionary *draft = std::filesystem::exists(root / "draft") && !hy4Dfly
                              ? readObject(root / "draft" / "config.json", "draft config")
                              : nil;
    ModelDescriptor result = describeSourceModel(std::move(name), targetFormat, visionFormat, config, draft);
    // Every family but Hy4-flash decodes with its DFlash2 draft, in draft/.
    if (!std::holds_alternative<Hy4Layout>(result.target) && !std::filesystem::exists(root / "draft"))
      throw std::invalid_argument("the model's root holds no draft/ for its DFlash2 draft");
    NSDictionary *sources = record[@"sources"];
    NSDictionary *draftSource = [sources isKindOfClass:[NSDictionary class]] ? sources[@"draft"] : nil;
    id draftRepo = [draftSource isKindOfClass:[NSDictionary class]] ? draftSource[@"repo"] : nil;
    if ([draftRepo isEqual:@"hy4-mtp"] || hy4Dfly || hy4Mtp) {
      auto *hy4 = std::get_if<Hy4Layout>(&result.target);
      if (hy4 && hy4Mtp && hy4->hy4.nextnLayers)
        throw std::invalid_argument("another GGUF's MTP block requires a Hy4-flash GGUF without a nextn block");
      if (!hy4 || hy4->hy4.nextnLayers > 1 || (!hy4Dfly && !hy4Mtp && hy4->hy4.nextnLayers != 1) ||
          result.draft.present())
        throw std::invalid_argument(hy4Dfly ? "a DFly2 draft requires a Hy4-flash GGUF with at most one nextn block"
                                            : "an embedded MTP draft requires a Hy4-flash GGUF with one nextn block");
      // The MTP block wherever the GGUF holds it, or another GGUF's.
      hy4->hy4.mtpExternal = hy4Mtp;
      hy4->hy4.mtpEnabled = hy4->hy4.nextnLayers == 1 || hy4Mtp;
      // The DFly2 block drafter beside it, or alone: blocks of an anchor and
      // seven drafts. It accepts more tokens a cycle than MTP but costs more
      // a cycle, so MTP serves unless --draft-model names it
      // (docs/models.md).
      hy4->hy4.dflyEnabled = hy4Dfly;
      const DFlashDraftLayout mtp{.kind = DraftKind::Mtp, .layers = 1, .hiddenSize = hy4->hiddenSize,
                                  .vocabularySize = hy4->vocabularySize,
                                  .blockSize = hy4->hy4.dflyEnabled ? Hy4DflyLayout::blockSize : 4};
      result = makeModelDescriptor(std::move(result.name), result.target, mtp, result.vision,
                                   result.targetSource, result.visionSource);
    }
    result.sourceIdentity = std::move(sourceIdentity);
    if (!result.valid()) throw std::invalid_argument("incompatible target and draft model");
    if (std::filesystem::exists(root / "lora")) {
      // An adapted shared expert needs the dense SwiGLU path, which
      // cannot run trellis projections.
      if (!result.oqh.empty())
        throw std::invalid_argument("LoRA adapters are not supported with oQh models. Remove the adapter or "
                                    "choose a different base model.");
      // The modules are the projections of the Qwen layers' mixers and FFNs
      // (model/LoraAdapter.hpp): a family whose layers hold others takes
      // none (QwenTargetDimensions::loraAdapters).
      if (!std::visit([](const auto &layout) { return layout.loraAdapters; }, result.target))
        throw std::invalid_argument("Splash applies no LoRA adapter to " + std::string(result.family()));
      result.lora = loraAdapterLayout(root / "lora");
    }
    return result;
  }
}

LoraAdapterLayout loraAdapterLayout(const std::filesystem::path &directory) {
  @autoreleasepool {
    return describeLoraAdapter(readObject(directory / "adapter_config.json", "LoRA adapter config"));
  }
}

std::string_view inspectSourceConfiguration(std::string_view targetFormat, std::string_view visionFormat,
                                            const std::filesystem::path &config,
                                            const std::optional<std::filesystem::path> &targetHeaders,
                                            const std::optional<std::filesystem::path> &draft,
                                            std::optional<gguf::WeightModes> *weights) {
  @autoreleasepool {
    NSDictionary *target = readObject(config, "upstream model config");
    NSDictionary *checkpoint = draft ? readObject(*draft, "draft config") : nil;
    // Unnamed: the record names an installation, which this precedes.
    const ModelDescriptor descriptor = describeSourceModel({}, targetFormat, visionFormat, target, checkpoint);
    if (descriptor.targetSource == TargetSource::Gguf) {
      if (!targetHeaders) throw std::invalid_argument("a GGUF target is checked with its headers");
      const OpenGguf headers(findTargetGgufs(*targetHeaders), SourceContents::Headers);
      const gguf::WeightModes modes = std::visit(
          [&](const auto &layout) {
            const GgufTargetPlan plan = ggufTargetPlan(layout);
            return gguf::weightModes(
                [&](const gguf::PlanOptions &options) { return plan.images(headers.file(), options); },
                plan.layerImages + 2);
          },
          descriptor.target);
      if (weights) *weights = modes;
    } else if (targetHeaders) {
      // The checkpoint planned from its shards' headers as every start plans
      // it, which refuses it where a start would: a tensor missing, or of a
      // type or shape the images do not read.
      try {
        const SafetensorsCheckpoint checkpoint(*targetHeaders, SourceContents::Headers, &descriptor.oqh);
        const gguf::WeightModes modes = std::visit(
            [&](const auto &layout) {
              return weightModes(safetensorsTargetPlan(layout, descriptor.integerSchemes), checkpoint);
            },
            descriptor.target);
        if (weights) *weights = modes;
      } catch (const WeightStoreError &error) {
        throw WeightStoreError(std::string("safetensors weights this build cannot load: ") + error.what());
      }
    }
    return descriptor.family();
  }
}

void checkVisionSource(std::string_view targetFormat, std::string_view visionFormat,
                       const std::filesystem::path &config, const std::filesystem::path &root,
                       SourceContents contents) {
  @autoreleasepool {
    const ModelDescriptor descriptor =
        describeSourceModel({}, targetFormat, visionFormat, readObject(config, "upstream model config"), nil);
    if (descriptor.visionSource != VisionSource::Safetensors && descriptor.visionSource != VisionSource::Gguf)
      throw std::invalid_argument("a vision check needs a vision source");
    const VisionLoader tower(root / "vision", descriptor.visionSource, descriptor.vision, contents);
    if (contents == SourceContents::Files) tower.check();
  }
}

std::span<const std::string_view> visionTensorPrefixes() noexcept { return vision::kCheckpointPrefixes; }

} // namespace splash::model
