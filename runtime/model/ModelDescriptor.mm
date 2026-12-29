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
#include <cstring>
#include <functional>
#include <fstream>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace splash::model {
namespace {

// Model JSON files are kilobytes; a larger file is refused unread.
constexpr uint64_t kMaximumJsonBytes = 1 << 20;

// Tokenizer vocabularies can be much larger than model configuration JSON.
constexpr uint64_t kMaximumTokenizerJsonBytes = uint64_t{256} << 20;

NSData *readBoundedFile(const std::filesystem::path &path, std::string_view label, uint64_t maximum) {
  std::error_code error;
  const auto bytes = std::filesystem::file_size(path, error);
  if (error) throw std::invalid_argument("could not read " + std::string(label) + ": " + error.message());
  if (bytes > maximum)
    throw std::invalid_argument(std::string(label) + " exceeds " + std::to_string(maximum) + " bytes");
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::invalid_argument("could not read " + std::string(label));
  // Read at most one byte beyond the observed size, even if the file grows.
  NSMutableData *data = [NSMutableData dataWithLength:static_cast<NSUInteger>(bytes + 1)];
  file.read(static_cast<char *>(data.mutableBytes), static_cast<std::streamsize>(bytes + 1));
  const auto count = file.gcount();
  if (file.bad()) throw std::invalid_argument("could not read " + std::string(label));
  if (static_cast<uint64_t>(count) != bytes)
    throw std::invalid_argument(std::string(label) + " changed while reading");
  data.length = static_cast<NSUInteger>(count);
  return data;
}

NSData *readTokenizerFile(const std::filesystem::path &path, std::string_view label) {
  return readBoundedFile(path, label, path.extension() == ".jinja" ? kMaximumJsonBytes : kMaximumTokenizerJsonBytes);
}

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

std::string fileDigest(const std::filesystem::path &path, std::string_view label) {
  NSData *data = readFile(path, label);
  return weightDigest(std::span<const uint8_t>(static_cast<const uint8_t *>(data.bytes), data.length));
}

NSDictionary *readObject(const std::filesystem::path &path,
                         std::string_view label, std::string *sha256 = nullptr, std::string *raw = nullptr) {
  NSData *data = readBoundedFile(path, label, kMaximumJsonBytes);
  if (raw) raw->assign(static_cast<const char *>(data.bytes), data.length);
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

void requireEqual(std::string_view actual, std::string_view expected,
                  std::string_view source, std::string_view label) {
  if (actual != expected) {
    throw std::invalid_argument(std::string(label) + " mismatch: " + std::string(source) +
                                " " + std::string(actual) + ", runtime " +
                                std::string(expected));
  }
}

// NSNumber also holds JSON booleans, which are refused.
NSNumber *requireNumber(id value, std::string_view label) {
  if (![value isKindOfClass:[NSNumber class]] ||
      CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
    throw std::invalid_argument(std::string(label) + " must be a number");
  return value;
}

// Configs saved from Python may write a whole number as a float, such as rope_theta=10000000.0.
void requireNumber(id value, double expected, std::string_view source,
                   std::string_view label) {
  NSNumber *number = requireNumber(value, label);
  if (number.doubleValue != expected)
    throw std::invalid_argument(std::string(label) + " mismatch: " + std::string(source) +
                                " " + number.description.UTF8String + ", runtime " +
                                @(expected).description.UTF8String);
}

uint32_t requireWhole(id value, std::string_view label) {
  const double number = requireNumber(value, label).doubleValue;
  if (!(number >= 0 && number <= UINT32_MAX) || number != std::floor(number))
    throw std::invalid_argument(std::string(label) + " must be a whole number");
  return static_cast<uint32_t>(number);
}

struct ExpectedNumber final {
  template <class Number>
  ExpectedNumber(const char *key, Number value)
      : key(key), value(static_cast<double>(value)) {}
  const char *key;
  double value;
};

void requireNumbers(NSDictionary *object, std::string_view source, std::string_view where,
                    std::initializer_list<ExpectedNumber> fields) {
  for (const ExpectedNumber &field : fields)
    requireNumber(object[@(field.key)], field.value, source,
                  std::string(where) + " " + field.key);
}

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

// Nil where the key is absent or null: Python writes null for an option left unset.
id stated(NSDictionary *object, NSString *key) {
  id value = object[key];
  return [value isKindOfClass:[NSNull class]] ? nil : value;
}

bool requireBoolean(NSDictionary *object, NSString *key, std::string_view label) {
  id value = object[key];
  if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID())
    throw std::invalid_argument(std::string(label) + " must be true or false");
  return [value boolValue];
}

void requireStatedBooleans(NSDictionary *object, std::string_view where,
                           std::initializer_list<std::pair<const char *, bool>> fields) {
  for (const auto &[key, expected] : fields)
    if (stated(object, @(key)))
      requireBooleans(object, where, {{key, expected}});
}

// Where the object states them, compared as F32, as a GGUF holds them.
void requireStatedFloats(NSDictionary *object, std::string_view source, std::string_view where,
                         std::initializer_list<std::pair<const char *, float>> fields) {
  for (const auto &[key, expected] : fields) {
    if (!object[@(key)]) continue;
    const std::string label = std::string(where) + " " + key;
    NSNumber *number = requireNumber(object[@(key)], label);
    if (number.floatValue != expected)
      throw std::invalid_argument(label + " mismatch: " + std::string(source) + " " + number.description.UTF8String +
                                  ", runtime " + @(expected).description.UTF8String);
  }
}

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

template <class Layout> constexpr bool fitsKvCeiling(const Layout &layout) {
  return layout.nativeContextTokens <= kv::kMaximumLogicalTokens &&
         layout.yarnContextTokens <= kv::kMaximumLogicalTokens;
}
static_assert([] {
  bool fits = true;
  forEachFamily([&](const auto &layout) { fits = fits && fitsKvCeiling(layout); });
  return fits;
}(), "a family's window exceeds the runtime's KV ceiling");

// MLX, Model Optimizer and compressed-tensors checkpoints are all named safetensors.
std::string_view sourceName(TargetSource source) {
  return source == TargetSource::Safetensors ? "safetensors" : "GGUF";
}

// Families that the README lists under another model's name, which errors also give.
constexpr std::pair<std::string_view, std::string_view> kListedModels[]{
    {"Qwen3.5-122B-A10B", "Ornith-1.5-122B"},
    {"NemoChonk-Nano-95B-A7B", "Mistral 5 Nano"},
};

template <class Layout> bool readsModelType(const Layout &layout, std::string_view type) {
  return layout.modelType == type || std::ranges::find(Layout::otherModelTypes, type) != Layout::otherModelTypes.end();
}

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

// The first size that differs from the family's, after `matched` sizes that agree.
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
// num_hidden_layers counts the weight layers, some of which run in several passes; model_max_length is the
// model's own window, above the context Splash serves.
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

// A GGUF's config is derived from its metadata, which the GGUF planner checks, so only its sizes are checked here.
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
  // Some fine-tunes still write the older `type` key, which Transformers reads too.
  NSString *typeKey = rope[@"rope_type"] ? @"rope_type" : @"type";
  const std::string typeLabel =
      std::string("text config rope_parameters ") + typeKey.UTF8String;
  requireEqual(requireString(rope, typeKey, typeLabel), "default", name, typeLabel);
}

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

// Qwen4 configs leave attn_output_gate unstated.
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
  // ple_layer_ids are 1-based.
  const std::array<uint32_t, 1> pleLayers{target.pleLayer + 1};
  requireWholes(requireArray(text, @"ple_layer_ids", "text config ple_layer_ids"), pleLayers, sourceName(source),
                "text config ple_layer_ids");
  // The PLE hash's multipliers derive from this seed where a checkpoint keeps no hash buffers.
  if (stated(text, @"seed")) requireNumbers(text, sourceName(source), "text config", {{"seed", double(target.pleSeed)}});
}

std::vector<uint32_t> layersOf(uint64_t mask, uint32_t layers) {
  std::vector<uint32_t> result;
  for (uint32_t layer = 0; layer < layers && layer < 64; ++layer)
    if (mask >> layer & 1) result.push_back(layer);
  return result;
}

// Keys that only some configs state are checked where they are present.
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
  requireStatedBooleans(text, "text config", {{"attention_bias", false}, {"tie_word_embeddings", false}});
}

// Keys that only some configs state are checked where present; the clip and the log-scaling alpha compare as F32.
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
  requireStatedBooleans(loop, "text config loop_config", {{"is_varloop", false}});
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
  requireStatedFloats(text, name, "text config",
                      {{"qk_l2_clip_threshold", target.queryClip}, {"log_scaling_alpha", target.logScalingAlpha}});
  for (const auto &[key, expected] : {std::pair{"use_value_norm_no_gamma", true},
                                      std::pair{"attn_res_normalize_values", true},
                                      std::pair{"use_gate_bias", true}, std::pair{"q_bias", false},
                                      std::pair{"o_bias", false}})
    if (text[@(key)]) requireBooleans(text, "text config", {{key, expected}});
}

// Keys that only some configs state are checked where present; epsilons and scales compare as F32, as in a GGUF.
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
  requireStatedFloats(text, name, "text config",
                      {{"rms_norm_eps", static_cast<float>(target.rmsEpsilon)},
                       {"post_norm_eps", static_cast<float>(target.postNormEpsilon)},
                       {"qk_scale_factor", MuseGlimmerLayout::queryScale},
                       {"output_multiplier", static_cast<float>(target.logitMultiplier)}});
  if (text[@"final_logit_softcapping"])
    requireNumbers(text, name, "text config", {{"final_logit_softcapping", target.logitSoftcap}});
  if (text[@"hidden_activation"])
    requireEqual(requireString(text, @"hidden_activation", "text config hidden_activation"), "silu", name,
                 "text config hidden_activation");
  requireStatedBooleans(text, "text config", {{"attention_bias", false}, {"tie_word_embeddings", false}});
}

// Keys that only some configs state are checked where present.
void validateTextConfig(NSDictionary *text, const NemoChonkLayout &target, TargetSource source) {
  const std::string_view name = sourceName(source);
  const auto requireText = [&](NSString *key, std::string_view expected) {
    const std::string label = std::string("text config ") + key.UTF8String;
    requireEqual(requireString(text, key, label), expected, name, label);
  };
  std::string pattern;
  for (uint32_t block = 0; block < target.layers; ++block)
    pattern += std::string(target.isFullAttentionLayer(block) ? "*" : "M") +
               (target.mixes(block) ? "E" : target.dense(block) ? "-" : "");
  requireText(@"hybrid_layer_pattern", pattern);
  requireNumbers(text, name, "text config",
                 {{"intermediate_size", target.intermediateSize},
                  {"num_residual_streams", target.residualStreams},
                  {"linear_num_key_heads", target.deltaProduct.heads},
                  {"linear_key_head_dim", DELTA_PRODUCT_KEY},
                  {"linear_value_head_dim", DELTA_PRODUCT_VALUE},
                  {"linear_conv_kernel_dim", kGdnConvolutionTaps},
                  {"n_routed_experts", target.experts},
                  {"num_experts_per_tok", target.expertsPerToken},
                  {"moe_intermediate_size", target.expertIntermediateSize},
                  {"moe_latent_size", target.expertInputSize},
                  {"n_shared_experts", 1},
                  {"index_topk", target.indexerTopBlocks},
                  {"index_n_heads", target.indexerHeads},
                  {"index_head_dim", target.indexerHeadDimension}});
  for (const ExpectedNumber &number : {ExpectedNumber{"linear_num_value_heads", target.deltaProduct.heads},
                                       ExpectedNumber{"linear_num_householder", DELTA_PRODUCT_UPDATES},
                                       ExpectedNumber{"eos_token_id", target.stopTokens.ids[0]}})
    if (text[@(number.key)]) requireNumbers(text, name, "text config", {number});
  requireStatedFloats(text, name, "text config",
                      {{"rms_norm_eps", static_cast<float>(target.rmsEpsilon)},
                       {"indexer_norm_eps", TOKEN_INDEXER_EPSILON},
                       {"routed_scaling_factor", target.expertRoutedScale},
                       {"activation_tanh_clamp_scale", 16.0F},
                       {"wide_residual_max_forget", 0.1F}});
  // Which the selection adds the bias to: a score, not a logit.
  requireText(@"router_bias_space", "score");
  requireText(@"scoring_func", "sigmoid");
  requireBooleans(text, "text config", {{"norm_topk_prob", true}});
  requireStatedBooleans(text, "text config", {{"tie_word_embeddings", false}});
  if (stated(text, @"linear_decay_lower_bound"))
    throw std::invalid_argument("text config linear_decay_lower_bound is unsupported: the decay has no limit");
  // Each attending block has an indexer of its own.
  if (text[@"index_topk_pattern"])
    for (id indexer in requireArray(text, @"index_topk_pattern", "text config index_topk_pattern"))
      if (![@[ @"F", @"D" ] containsObject:indexer])
        throw std::invalid_argument("text config index_topk_pattern shares an indexer, which is unsupported");
}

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

// A pruned release holds fewer experts than its family. The count must be whole 8-column tiles of the router's
// projection; configs of older installations leave it out.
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
  uint32_t fewest = routerTile;
  while (fewest < target.experts && !served(fewest)) fewest += routerTile;
  throw unsupportedModel("text config num_experts: GGUF " + std::to_string(experts) + ", " +
                         std::string(target.family) + " a multiple of " + std::to_string(routerTile) + " from " +
                         std::to_string(fewest) + " to " + std::to_string(target.experts));
}

// Omitted bits and group sizes take the mode's defaults, as MLX's to_quantized does. An entry that is not an
// object marks a module MLX left unquantized.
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
  for (NSString *module in quantization)
    if ([quantization[module] isKindOfClass:[NSDictionary class]])
      require(quantization[module], "quantization " + std::string(module.UTF8String ?: ""), true);
}

// Rows and columns of a scale's block in block-scaled FP8.
constexpr uint32_t kFp8BlockSize = 128;

// Weights only: Splash reads activations as bf16 and keeps its own KV formats, whatever the config says of them.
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

// A group size of -1 is a whole row. The declared size is kept because the tensors do not tell it: 512 columns
// in groups of 128 or 160 both store four scales.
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

// A transform at a weight's input or output is already in the stored values; any other runs at inference and is
// refused. Activation and KV cache schemes are ignored.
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
          // A class or pattern names no single module, so the tensors' geometry must identify the scheme.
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

// Keys that a dynamic entry leaves out are the checkpoint's; a "-:" pattern leaves its modules unquantized.
// Activation order is refused unless each group's columns stay consecutive.
void requireGptqQuantization(NSDictionary *quantization, std::vector<gguf::IntegerScheme> &schemes) {
  for (NSString *key in @[ @"checkpoint_format", @"format" ])
    if (stated(quantization, key)) {
      const std::string label = "quantization_config " + std::string(key.UTF8String);
      const std::string format = requireString(quantization, key, label);
      if (format != "gptq")
        throw std::invalid_argument(label + " is " + format + "; GPTQ weights load in its v1 format (gptq)");
    }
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

// An extra_config entry overrides one module's scheme; 16 bits or more leave the module unquantized.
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
    // Regex markers, but not the dots of module names, mark a pattern, whose scheme the tensors' geometry identifies.
    const bool pattern = name.find_first_of("*{}^$|()[]?+\\") != std::string::npos;
    require(extra[module], label, pattern ? std::string{} : name);
  }
}

// Weights only: the activation scheme is ignored. Null weight_block_size scales each tensor as a whole.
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

// Meta's packed INT4: 4-bit codes in groups of 256 with an F16 scale and an F16 fractional zero point each.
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

// The oQh manifest covers only the converted projections; the rest use the ordinary MLX declaration.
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
  if (!layout)
    throw std::invalid_argument("oQh version 2 requires a Qwen4Exp-family target");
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

// A checkpoint that states no quantization holds 16-bit weights; the images refuse a tensor of another type.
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

// Values that describe the target may be absent, and then are the target's; stated ones must match it.
template <class Layout> DFlashDraftLayout readDraftLayout(NSDictionary *draft, const Layout &target) {
  NSArray *architectures =
      requireArray(draft, @"architectures", "draft architectures");
  if (architectures.count != 1 ||
      ![architectures[0] isEqual:@"DFlash2DraftModel"])
    throw std::invalid_argument("draft is not a DFlash2 model");
  requireNumbers(draft, "checkpoint", "draft config",
                 {{"hidden_size", target.hiddenSize},
                  {"vocab_size", target.vocabularySize},
                  {"head_dim", SPLASH_DRAFT_HEAD_DIMENSION},
                  {"sliding_window", ExecutionLimits::draftContextTokens}});
  // Its own or its target's; every draft attention is compiled for the first.
  const double epsilon = requireNumber(draft[@"rms_norm_eps"], "draft config rms_norm_eps").doubleValue;
  if (epsilon != SPLASH_RMS_EPSILON)
    requireNumbers(draft, "checkpoint", "draft config", {{"rms_norm_eps", target.rmsEpsilon}});
  DraftAttentionHeads heads{
      .query = requireWhole(draft[@"num_attention_heads"], "draft config num_attention_heads"),
      .kv = requireWhole(draft[@"num_key_value_heads"], "draft config num_key_value_heads"),
      .causal = requireBoolean(draft, @"is_causal", "draft config is_causal")};
  requireBooleans(draft, "draft config",
                  {{"attention_bias", false},
                   {"tie_word_embeddings", false}});
  // Features the draft kernels do not run, refused where a config states them.
  requireStatedBooleans(draft, "draft config",
                        {{"attention_sink_bias", false},
                         {"use_gemma_norm", false},
                         {"has_embed_tokens", false},
                         {"rope_is_neox_style", true},
                         {"is_neox_style", true}});
  // The selector's codebooks hold the target's whole vocabulary.
  if (stated(draft, @"draft_vocab_size"))
    requireNumbers(draft, "checkpoint", "draft config", {{"draft_vocab_size", target.vocabularySize}});
  // A draft that numbers its target's layers by another count would read other rows.
  if (stated(draft, @"num_target_layers"))
    requireNumbers(draft, "checkpoint", "draft config", {{"num_target_layers", target.draftLayers()}});
  requireEqual(requireString(draft, @"hidden_act", "draft config hidden_act"),
               "silu", "checkpoint", "draft config hidden_act");
  NSDictionary *rope =
      requireObject(draft, @"rope_parameters", "draft config rope_parameters");
  requireEqual(requireString(rope, @"rope_type",
                             "draft config rope_parameters rope_type"),
               "default", "checkpoint", "draft config rope_parameters rope_type");
  for (NSDictionary *object : {draft, rope})
    if (stated(object, @"partial_rotary_factor"))
      requireNumbers(object, "checkpoint", object == rope ? "draft config rope_parameters" : "draft config",
                     {{"partial_rotary_factor", 1.0}});
  requireStatedBooleans(rope, "draft config rope_parameters", {{"use_fope", false}});
  NSDictionary *flash =
      requireObject(draft, @"dflash_config", "draft config dflash_config");
  if (stated(flash, @"num_target_layers"))
    requireNumbers(flash, "checkpoint", "draft config dflash_config", {{"num_target_layers", target.draftLayers()}});
  requireStatedBooleans(flash, "draft config dflash_config", {{"attention_sink_bias", false}});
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
                  {"mask_token_id", target.maskToken}});
  // The best of the candidates it was trained to rank.
  if (requireWhole(flash[@"selector_top_k"], "draft config dflash_config selector_top_k") < SPLASH_DRAFT_CANDIDATES)
    throw std::invalid_argument("draft config dflash_config selector_top_k is less than the " +
                                std::to_string(SPLASH_DRAFT_CANDIDATES) + " candidates the selector keeps");
  if (target.draftReads == DraftReads::MixerInputs && stated(flash, @"tap_mode"))
    requireEqual(requireString(flash, @"tap_mode", "draft config dflash_config tap_mode"), "readout", "checkpoint",
                 "draft config dflash_config tap_mode");
  // The draft kernels apply neither scale.
  for (const char *scale : {"output_multiplier", "input_embedding_scale"})
    if (stated(flash, @(scale))) requireNumbers(flash, "checkpoint", "draft config dflash_config", {{scale, 1.0}});
  const uint32_t trainedRows = requireWhole(flash[@"block_size"], "draft config dflash_config block_size");
  if (trainedRows < ExecutionLimits::draftQueryRows)
    throw std::invalid_argument("draft config dflash_config block_size is less than the " +
                                std::to_string(ExecutionLimits::draftQueryRows) + " rows a cycle drafts");
  // A draft fills no more rows than it was trained to.
  if (trainedRows >= SPLASH_DRAFT_LONG_QUERY_ROWS) heads.longestBlock = SPLASH_DRAFT_LONG_QUERY_ROWS;
  // How a target layer's output becomes the hidden values that the draft reads; it must be as the draft was trained.
  const std::string_view reduction =
      !target.hyperConnected() ? "none" : target.draftReads == DraftReads::NextMix ? "next_layer_mix" : "stream_mean";
  if (stated(flash, @"target_hidden_reduction"))
    requireEqual(requireString(flash, @"target_hidden_reduction", "draft config target_hidden_reduction"),
                 reduction, "checkpoint", "draft config dflash_config target_hidden_reduction");
  if (stated(flash, @"embedding_normalization"))
    requireEqual(requireString(flash, @"embedding_normalization", "draft config embedding_normalization"),
                 target.draftEmbeddingNorm ? "folded_rmsnorm" : "none", "checkpoint",
                 "draft config dflash_config embedding_normalization");
  // Some families' drafts take no softcap; for the rest the selector applies it only after its edge correction.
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
  // Where an id names the rows into a layer, the id past the last layer is the final norm's rows.
  NSArray *ids = requireArray(flash, @"target_layer_ids", "draft config target_layer_ids");
  std::vector<uint32_t> targetLayers;
  for (id value : ids) {
    const uint32_t id = requireWhole(value, "draft config target_layer_ids " + std::to_string(targetLayers.size()));
    const std::optional<uint32_t> layer = target.draftLayer(id);
    if (!layer)
      throw std::invalid_argument("draft config target_layer_ids " + std::to_string(id) +
                                  " names no mixer of the target's");
    targetLayers.push_back(*layer);
    if (*layer >= target.draftReadableLayers())
      throw std::invalid_argument(target.draftReads == DraftReads::NextMix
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
                  targetLayers, heads, epsilon);
  // A full layer read as sliding would draft from keys it was not trained on.
  requireLayerTypes(requireArray(draft, @"layer_types", "draft config layer_types"), layout.layers,
                    [](uint32_t) { return @"sliding_attention"; }, "checkpoint", "draft config layer_types");
  return layout;
}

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

// The projector's keys stand beside the vision config.
void validatePixtralVisionConfig(NSDictionary *config, NSDictionary *vision, const ops::VisionLayout &layout,
                                 TargetSource source) {
  requireEqual(requireString(vision, @"model_type", "vision config model_type"), "pixtral", sourceName(source),
               "vision config model_type");
  requireNumbers(vision, sourceName(source), "vision config",
                 {{"num_hidden_layers", layout.depth},
                  {"hidden_size", layout.hiddenSize},
                  {"num_attention_heads", layout.heads},
                  {"intermediate_size", layout.intermediateSize},
                  {"patch_size", layout.patchSize},
                  {"rope_theta", SPLASH_PIXTRAL_VISION_ROPE_THETA}});
  if (stated(vision, @"rms_norm_eps"))
    requireNumbers(vision, sourceName(source), "vision config", {{"rms_norm_eps", SPLASH_RMS_EPSILON_E5}});
  requireEqual(requireString(vision, @"hidden_act", "vision config hidden_act"), "silu", sourceName(source),
               "vision config hidden_act");
  requireNumbers(config, sourceName(source), "config", {{"spatial_merge_size", layout.spatialMerge}});
  requireBooleans(config, "config",
                  {{"projector_gelu_tanh_approximate", true}, {"add_pre_mm_projector_layer_norm", true},
                   {"adapter_bias", false}});
}

void validateVisionConfig(NSDictionary *config, const ops::VisionLayout &layout, TargetSource source) {
  NSDictionary *vision = requireObject(config, @"vision_config", "vision config");
  if (layout.tower == ops::VisionTower::Pixtral) {
    validatePixtralVisionConfig(config, vision, layout, source);
    return;
  }
  if (layout.tower == ops::VisionTower::MuseGlimmer) {
    validateMuseGlimmerVisionConfig(vision, layout, source);
    return;
  }
  if (layout.tower == ops::VisionTower::Inkling) {
    // Some conversions leave out the model type and the text width.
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
    // Transformers' names and the release's are aliases; a config may state either or both.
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

// A nil draft leaves the descriptor without one, and so not valid.
ModelDescriptor describeSourceModel(std::string name, std::string_view targetFormat,
                                    std::string_view visionFormat, NSDictionary *config,
                                    NSDictionary *draft) {
  // A flat config holds the text model's keys at its top level.
  bool flat = false;
  forEachFamily([&](const auto &layout) {
    for (const std::string_view type : layout.flatModelTypes)
      flat = flat || [config[@"model_type"] isEqual:@(std::string(type).c_str())];
  });
  NSDictionary *text = flat ? config : config[@"text_config"];
  if (![text isKindOfClass:[NSDictionary class]]) {
    NSString *named = config[@"model_type"];
    throw unsupportedModel("its config has no text_config" +
                           ([named isKindOfClass:[NSString class]]
                                ? " and is of model type " + std::string(named.UTF8String ?: "")
                                : std::string()));
  }
  // A text_config may name no model type; it is then the config's own with _text after it.
  const std::string type = text[@"model_type"] ? requireString(text, @"model_type", "text model type")
                                               : requireString(config, @"model_type", "model type") + "_text";
  // Composite configs keep some text keys (eos_token_id, tie_word_embeddings) only at the top level.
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
  // Families may share a model type, so the sizes choose; a refusal reports the family that matches furthest.
  std::optional<TargetLayout> target;
  std::optional<SizeDifference> nearest;
  forEachFamily([&](const auto &layout) {
    const bool readsFlat = std::ranges::find(layout.flatModelTypes, type) != layout.flatModelTypes.end();
    if (!readsModelType(layout, type) || readsFlat != flat || target) return;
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
  DFlashDraftLayout dflashLayout;
  std::vector<gguf::IntegerScheme> schemes;
  std::visit([&](auto &layout) {
    validateTextConfig(text, layout, targetSource);
    if (targetSource == TargetSource::Safetensors) requireQuantization(config, schemes);
    if (targetSource == TargetSource::Gguf && layout.ffnKind == QwenFfnKind::SparseMoe)
      layout.experts = ggufRoutedExperts(text, layout);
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
  const ops::VisionLayout vision = std::visit(
      [](const auto &layout) { return ops::visionLayout(layout.visionTower, layout.hiddenSize); }, *target);
  ModelDescriptor result =
      makeModelDescriptor(std::move(name), *target, dflashLayout, vision, targetSource, visionSource);
  // Sorted for lookup: an AutoRound export can have thousands of per-module overrides.
  std::ranges::sort(schemes, {}, &gguf::IntegerScheme::module);
  result.integerSchemes = std::move(schemes);
  if (targetSource == TargetSource::Safetensors) result.oqh = readOqh(config, *target);
  if (result.hasVision())
    validateVisionConfig(config, result.vision, result.targetSource);
  return result;
}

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
        result.capabilities = {layout.vocabularySize, layout.nativeContextTokens, sparseKvShape(layout),
                               vision.patchSize, vision.videoPool, vision.rowBreaks};
        result.targetKvLayout = layout.kvLayout();
        result.stateLayout = {layout.gdnStateLayout(), draft.stateLayout()};
      },
      target);
  return result;
}

bool ModelDescriptor::valid() const noexcept {
  const auto *qwen4 = std::get_if<Qwen4ExpLayout>(&target);
  if (loopAdapter.has_value() != (qwen4 && qwen4->looped())) return false;
  if (name.empty() || targetSource == TargetSource{} || visionSource == VisionSource{} ||
      !capabilities.vocabularySize ||
      !capabilities.maximumContextTokens ||
      !targetKvLayout.valid() || !stateLayout.valid() ||
      stateLayout.draft != draft.stateLayout() ||
      vision.outputHiddenSize != draft.hiddenSize) {
    return false;
  }
  return std::visit(
      [&](const auto &layout) {
        return layout.vocabularySize == capabilities.vocabularySize &&
               layout.servedContextTokens(ropeScaling) ==
                   capabilities.maximumContextTokens &&
               (!ropeScaling.yarn() ||
                (ropeScaling.originalContextTokens == layout.nativeContextTokens &&
                 capabilities.maximumContextTokens <= layout.yarnContextTokens)) &&
               capabilities.sparseKv == sparseKvShape(layout) &&
               (!capabilities.sparseKv || capabilities.sparseKv->blockTokens == SPLASH_ATTENTION_BLOCK_TOKENS) &&
               vision.tower == layout.visionTower && vision.outputHiddenSize == layout.hiddenSize &&
               capabilities.imagePatchPixels == vision.patchSize && capabilities.videoPool == vision.videoPool &&
               capabilities.imageRowBreaks == vision.rowBreaks &&
               layout.hiddenSize == draft.hiddenSize &&
               draft.targetLayerCount && draft.targetLayerCount <= ExecutionLimits::maximumDraftTargetLayers &&
               draft.targetLayers[draft.targetLayerCount - 1] < layout.draftReadableLayers() &&
               (!layout.draftChoosesMaskToken() ||
                (layout.maskToken >= layout.firstDraftMaskToken && layout.maskToken <= layout.lastDraftMaskToken)) &&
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
    // The target's loop steps run only this open-channel recurrence: no contrast, LoRA or draft bridges.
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
                     .streamedTable = layout.pleNgram > 0 || layout.streamsTokenTable,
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

// Validate declarations before binding the saved tensors to the actual graph.
// NSJSONSerialization does not preserve object order. Recover pattern keys
// from the already validated JSON, decoding strings with the same parser.
std::vector<std::string> orderedPatternKeys(std::string_view json, std::string_view field) {
  if (json.starts_with("\xef\xbb\xbf")) json.remove_prefix(3);
  // Foundation also accepts UTF-16/32, but this scanner reads UTF-8 bytes.
  if (json.find('\0') != std::string_view::npos)
    throw std::invalid_argument("LoRA adapter config must be UTF-8");
  size_t pos = 0;
  const auto whitespace = [&] { while (pos < json.size() && std::isspace((unsigned char)json[pos])) ++pos; };
  const auto string = [&]() -> std::string {
    size_t start = pos++;
    while (pos < json.size()) {
      if (json[pos++] == '\\') { ++pos; continue; }
      if (json[pos - 1] == '"') break;
    }
    std::string encoded = "[" + std::string(json.substr(start, pos - start)) + "]";
    NSData *data = [NSData dataWithBytes:encoded.data() length:encoded.size()];
    NSArray *parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![parsed isKindOfClass:[NSArray class]] || parsed.count != 1 || ![parsed[0] isKindOfClass:[NSString class]])
      throw std::invalid_argument("invalid string in LoRA adapter config");
    return std::string([(NSString *)parsed[0] UTF8String]);
  };
  std::function<void()> skip = [&] {
    whitespace();
    if (json[pos] == '"') { (void)string(); return; }
    if (json[pos] == '{' || json[pos] == '[') {
      const char end = json[pos++] == '{' ? '}' : ']';
      whitespace();
      while (json[pos] != end) {
        if (json[pos] == ',' || json[pos] == ':') ++pos;
        else skip();
        whitespace();
      }
      ++pos;
      return;
    }
    while (pos < json.size() && std::string_view(",}] \t\r\n").find(json[pos]) == std::string_view::npos) ++pos;
  };
  std::vector<std::string> result;
  whitespace(); ++pos;
  for (;;) {
    whitespace();
    if (json[pos] == '}') break;
    if (json[pos] == ',') { ++pos; whitespace(); }
    const auto key = string();
    whitespace(); ++pos; whitespace();
    if (key != field || json[pos] != '{') { skip(); continue; }
    // JSON duplicate keys retain their first position and last value, as in Python.
    result.clear(); ++pos; whitespace();
    while (json[pos] != '}') {
      if (json[pos] == ',') { ++pos; whitespace(); }
      auto name = string();
      if (std::find(result.begin(), result.end(), name) == result.end()) result.push_back(std::move(name));
      whitespace(); ++pos; skip(); whitespace();
    }
    ++pos;
  }
  return result;
}

LoraAdapterLayout describeLoraAdapter(NSDictionary *config, std::string_view json) {
  const std::string label = "LoRA adapter config";
  if (requireString(config, @"peft_type", label + " peft_type") != "LORA")
    throw std::invalid_argument("the LoRA adapter is not a PEFT LoRA (peft_type)");
  // Initializers that change the base weight would leave the saved update without its base.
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
    // An empty variant configuration can still enable its defaults.
    if ([key isEqualToString:@"kasa_config"] || [key isEqualToString:@"astra_config"]) return true;
    if ([value isKindOfClass:[NSNumber class]]) return static_cast<bool>([value boolValue]);
    if ([value isKindOfClass:[NSString class]]) return ![value isEqualToString:@"none"];
    if ([value respondsToSelector:@selector(count)]) return [value count] != 0;
    return true;
  };
  // Name unsupported inference features together.
  std::string variants;
  for (NSString *key in @[@"fan_in_fan_out",
                         @"use_qalora", @"layer_replication", @"arrow_config",
                         @"use_bdlora", @"megatron_config", @"kasa_config", @"astra_config"])
    if (set(key))
      variants += (variants.empty() ? "" : ", ") + std::string(key.UTF8String);
  if (!variants.empty())
    throw std::invalid_argument("the LoRA adapter sets " + variants + ", which Splash does not apply");
  const double rank = requireNumber(config[@"r"], label + " r").doubleValue;
  const double alpha = requireNumber(config[@"lora_alpha"], label + " lora_alpha").doubleValue;
  if (rank < 1 || rank > LoraAdapterLayout::kMaximumRank || rank != std::floor(rank) || !std::isfinite(alpha) ||
      alpha <= 0)
    throw std::invalid_argument("the LoRA adapter's rank is not in [1, " +
                                std::to_string(LoraAdapterLayout::kMaximumRank) + "] or its alpha is not positive");
  const bool useRslora = stated(config, @"use_rslora") && requireBoolean(config, @"use_rslora", label + " use_rslora");
  const double scale = alpha / (useRslora ? std::sqrt(rank) : rank);
  const float scaleFloat = static_cast<float>(scale);
  if (!std::isfinite(scaleFloat) || scaleFloat <= 0.0f)
    throw std::invalid_argument("the LoRA adapter's scale is not a positive finite float");
  LoraAdapterLayout layout;
  layout.rank = static_cast<uint32_t>(rank);
  layout.scale = scaleFloat;
  layout.alpha = alpha;
  layout.rsLora = useRslora;
  if (stated(config, @"bias")) {
    const auto bias = requireString(config, @"bias", "LoRA bias");
    if (bias == "all") layout.baseBias = LoraAdapterLayout::BaseBias::All;
    else if (bias == "lora_only") layout.baseBias = LoraAdapterLayout::BaseBias::LoraOnly;
    else if (bias != "none") throw std::invalid_argument("LoRA bias must be none, all or lora_only");
  }
  if (id tokens = stated(config, @"trainable_token_indices")) {
    if ([tokens isKindOfClass:[NSDictionary class]]) {
      NSDictionary *byModule = (NSDictionary *)tokens;
      NSString *name = byModule.allKeys.firstObject;
      if (byModule.count != 1 || !([name isEqualToString:@"embed_tokens"] ||
                                   [name isEqualToString:@"model.embed_tokens"] ||
                                   [name isEqualToString:@"model.language_model.embed_tokens"]))
        throw std::invalid_argument("LoRA trainable_token_indices must identify the target token embedding");
      tokens = byModule[name];
    }
    if (![tokens isKindOfClass:[NSArray class]] || ![(NSArray *)tokens count])
      throw std::invalid_argument("LoRA trainable_token_indices must be a nonempty list of token IDs");
    for (id token in (NSArray *)tokens)
      layout.trainableTokens.push_back(requireWhole(token, "LoRA trainable_token_indices"));
  }
  layout.useDora = stated(config, @"use_dora") && requireBoolean(config, @"use_dora", label + " use_dora");
  layout.loraBias = stated(config, @"lora_bias") && requireBoolean(config, @"lora_bias", label + " lora_bias");
  if (layout.useDora && layout.loraBias)
    throw std::invalid_argument("DoRA with a trained LoRA B bias is not supported");
  const auto readNames = [&](NSString *key, auto &destination) {
    id value = stated(config, key);
    if (!value) return;
    const std::string field(key.UTF8String);
    if (![value isKindOfClass:[NSArray class]])
      throw std::invalid_argument("LoRA " + field + " must be an array");
    for (id name in (NSArray *)value) {
      if (![name isKindOfClass:[NSString class]] || [(NSString *)name length] == 0)
        throw std::invalid_argument("LoRA " + field + " must contain non-empty names");
      destination.emplace_back([(NSString *)name UTF8String]);
    }
  };
  layout.targetModulesKind = LoraAdapterLayout::TargetModules::None;
  if (id targets = stated(config, @"target_modules")) {
    if ([targets isKindOfClass:[NSArray class]]) {
      readNames(@"target_modules", layout.targetModules);
      layout.targetModulesKind = LoraAdapterLayout::TargetModules::List;
    } else if ([targets isKindOfClass:[NSString class]]) {
      NSString *pattern = (NSString *)targets;
      if ([[pattern lowercaseString] isEqualToString:@"all-linear"]) {
        layout.targetModulesKind = LoraAdapterLayout::TargetModules::AllLinear;
      } else {
        layout.targetModulesKind = LoraAdapterLayout::TargetModules::Regex;
        layout.targetModulesRegex = pattern.UTF8String;
        // ECMAScript treats unknown alphabetic escapes as literals, whereas
        // Python's re gives some of them different meanings. Refuse those
        // rather than silently matching a different set of modules.
        for (size_t i = 0; i + 1 < layout.targetModulesRegex.size(); ++i) {
          if (layout.targetModulesRegex[i] != '\\') continue;
          const unsigned char escaped = layout.targetModulesRegex[++i];
          if (std::isalpha(escaped) && std::string_view("dDsSwWbBfnrtv").find(char(escaped)) == std::string_view::npos)
            throw std::invalid_argument("unsupported escape in LoRA target_modules regex: \\" + std::string(1, char(escaped)));
        }
        try {
          layout.compiledTargetModules = std::make_shared<const std::regex>(layout.targetModulesRegex,
                                                                            std::regex::ECMAScript);
        } catch (const std::regex_error &error) {
          throw std::invalid_argument("unsupported LoRA target_modules regex '" + layout.targetModulesRegex +
                                      "': " + error.what());
        }
      }
    } else {
      throw std::invalid_argument("LoRA target_modules must be an array or a regex string");
    }
  }
  if (id layers = stated(config, @"layers_to_transform")) {
    if ([layers isKindOfClass:[NSArray class]]) {
      for (id layer in (NSArray *)layers)
        layout.layersToTransform.push_back(requireWhole(layer, "LoRA layers_to_transform"));
    } else {
      layout.layersToTransform.push_back(requireWhole(layers, "LoRA layers_to_transform"));
    }
  }
  if (id pattern = stated(config, @"layers_pattern")) {
    if ([pattern isKindOfClass:[NSString class]]) {
      layout.layersPattern.emplace_back([(NSString *)pattern UTF8String]);
    } else if ([pattern isKindOfClass:[NSArray class]]) {
      readNames(@"layers_pattern", layout.layersPattern);
    } else {
      throw std::invalid_argument("LoRA layers_pattern must be a string or an array of names");
    }
    if (!layout.layersPattern.empty() && !stated(config, @"layers_to_transform"))
      throw std::invalid_argument("LoRA layers_pattern requires layers_to_transform");
    for (const auto &name : layout.layersPattern) {
      if (name.empty() || !std::all_of(name.begin(), name.end(), [](unsigned char c) {
            return std::isalnum(c) || c == '_';
          }))
        throw std::invalid_argument("unsupported LoRA layers_pattern: " + name);
    }
  }
  if (stated(config, @"layers_to_transform") && [stated(config, @"target_modules") isKindOfClass:[NSString class]])
    throw std::invalid_argument("LoRA layers_to_transform conflicts with string target_modules");
  if (id exclusions = stated(config, @"exclude_modules")) {
    if ([exclusions isKindOfClass:[NSArray class]]) {
      layout.excludeModulesKind = LoraAdapterLayout::ExcludeModules::List;
      readNames(@"exclude_modules", layout.excludeModules);
    } else if ([exclusions isKindOfClass:[NSString class]]) {
      layout.excludeModulesKind = LoraAdapterLayout::ExcludeModules::Regex;
      layout.excludeModulesRegex = [(NSString *)exclusions UTF8String];
      for (size_t i = 0; i + 1 < layout.excludeModulesRegex.size(); ++i) {
        if (layout.excludeModulesRegex[i] != '\\') continue;
        const unsigned char escaped = layout.excludeModulesRegex[++i];
        if (std::isalpha(escaped) && std::string_view("dDsSwWbBfnrtv").find(char(escaped)) == std::string_view::npos)
          throw std::invalid_argument("unsupported escape in LoRA exclude_modules regex");
      }
      try {
        layout.compiledExcludeModules = std::make_shared<const std::regex>(layout.excludeModulesRegex, std::regex::ECMAScript);
      } catch (const std::regex_error &error) {
        throw std::invalid_argument("unsupported LoRA exclude_modules regex: " + std::string(error.what()));
      }
    } else throw std::invalid_argument("LoRA exclude_modules must be an array or a regex string");
  }
  readNames(@"target_parameters", layout.targetParameters);
  readNames(@"modules_to_save", layout.modulesToSave);
  if (id tokens = stated(config, @"alora_invocation_tokens")) {
    if (![tokens isKindOfClass:[NSArray class]] || [(NSArray *)tokens count] == 0)
      throw std::invalid_argument("aLoRA alora_invocation_tokens must be a non-empty array");
    for (id token in (NSArray *)tokens) {
      const double tokenId = requireNumber(token, "aLoRA invocation token").doubleValue;
      if (!(tokenId >= 0 && tokenId <= UINT32_MAX && std::floor(tokenId) == tokenId))
        throw std::invalid_argument("aLoRA invocation token must be an unsigned integer");
      layout.invocationTokens.push_back(static_cast<uint32_t>(tokenId));
    }
  }
  const auto pattern = [&](NSString *key, auto &order, auto &compiled, const auto &take) {
    id value = config[key];
    if (!value || value == [NSNull null]) return;
    if (![value isKindOfClass:[NSDictionary class]])
      throw std::invalid_argument("the LoRA adapter's " + std::string(key.UTF8String) + " is not an object");
    order = orderedPatternKeys(json, key.UTF8String);
    for (const std::string &text : order) {
      for (size_t i = 0; i + 1 < text.size(); ++i) {
        if (text[i] != '\\') continue;
        const unsigned char escaped = text[++i];
        if (std::isalpha(escaped) && std::string_view("dDsSwWbBfnrtv").find(char(escaped)) == std::string_view::npos)
          throw std::invalid_argument("unsupported escape in LoRA pattern regex: " + text);
      }
      try {
        compiled.push_back(std::make_shared<const std::regex>("(.*\\.)?(" + text + ")$", std::regex::ECMAScript));
      } catch (const std::regex_error &error) {
        throw std::invalid_argument("unsupported LoRA pattern regex '" + text + "': " + error.what());
      }
      NSString *name = [NSString stringWithUTF8String:text.c_str()];
      take(text, requireNumber(((NSDictionary *)value)[name], label + " " + key.UTF8String + " " + text).doubleValue);
    }
  };
  pattern(@"rank_pattern", layout.rankPatternOrder, layout.compiledRankPattern, [&](const std::string &name, double value) {
    if (value < 1 || value > LoraAdapterLayout::kMaximumRank || value != std::floor(value))
      throw std::invalid_argument("the LoRA adapter's rank_pattern rank of " + name + " is not in [1, " +
                                  std::to_string(LoraAdapterLayout::kMaximumRank) + "]");
    layout.rankPattern[name] = static_cast<uint32_t>(value);
  });
  pattern(@"alpha_pattern", layout.alphaPatternOrder, layout.compiledAlphaPattern, [&](const std::string &name, double value) {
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
    if ([record[@"files"] isKindOfClass:[NSDictionary class]]) {
      NSMutableDictionary *baseFiles = [record[@"files"] mutableCopy];
      for (NSString *key in [baseFiles allKeys])
        if ([key hasPrefix:@"lora/"]) [baseFiles removeObjectForKey:key];
      // Stock assemblies predate the separate base record. Keep their own
      // cache namespace, never substituting it for an explicit base binding.
      if (![baseFiles isEqual:record[@"files"]] &&
          (std::filesystem::exists(root / "base-model.json") ||
           std::filesystem::exists(root / "lora" / "splash_base_binding.json"))) {
        std::string baseIdentity;
        NSDictionary *base = readObject(root / "base-model.json", "resolved base model", &baseIdentity);
        NSMutableDictionary *expected = [record mutableCopy];
        expected[@"files"] = baseFiles;
        if (![base isEqual:expected])
          throw std::invalid_argument("resolved base model differs from the target assembly");
        sourceIdentity = std::move(baseIdentity);
      }
    }
    requireNumbers(record, "assembly", "model record", {{"version", 1}});
    std::string name = requireString(record, @"model", "model name");
    const std::string targetFormat = requireString(record, @"target_format", "target format");
    const std::string visionFormat = requireString(record, @"vision_format", "vision format");
    NSDictionary *config = readObject(root / "config.json", "upstream model config");
    if (!std::filesystem::exists(root / "draft"))
      throw std::invalid_argument("the model's root holds no draft/ for its DFlash2 draft");
    NSDictionary *draft = readObject(root / "draft" / "config.json", "draft config");
    ModelDescriptor result = describeSourceModel(std::move(name), targetFormat, visionFormat, config, draft);
    result.sourceIdentity = std::move(sourceIdentity);
    result.tokenizerDirectory = root / "tokenizer";
    if (NSDictionary *sources = [record[@"sources"] isKindOfClass:[NSDictionary class]] ? record[@"sources"] : nil) {
      if (NSDictionary *target = [sources[@"target"] isKindOfClass:[NSDictionary class]] ? sources[@"target"] : nil) {
        if (stated(target, @"repo"))
          result.targetRepository = requireString(target, @"repo", "target source repo");
        if (stated(target, @"revision"))
          result.targetRevision = requireString(target, @"revision", "target source revision");
      }
    }
    if (!result.valid()) throw std::invalid_argument("incompatible target and draft model");
    if (std::filesystem::exists(root / "lora")) {
      if (!std::visit([](const auto &layout) { return layout.loraAdapters; }, result.target))
        throw std::invalid_argument("Splash applies no LoRA adapter to " + std::string(result.family()));
      result.lora = checkRequestAdapter(result, root / "lora", {}, true);
    }
    return result;
  }
}

LoraAdapterLayout loraAdapterLayout(const std::filesystem::path &directory) {
  @autoreleasepool {
    std::string json;
    NSDictionary *config = readObject(directory / "adapter_config.json", "LoRA adapter config", nullptr, &json);
    return describeLoraAdapter(config, json);
  }
}

namespace {

bool sameTokenizerJson(id a, id b) {
  if (!a || !b) return a == b;
  if ([a isKindOfClass:[NSNumber class]] && [b isKindOfClass:[NSNumber class]]) {
    bool aBool = CFGetTypeID((__bridge CFTypeRef)a) == CFBooleanGetTypeID();
    bool bBool = CFGetTypeID((__bridge CFTypeRef)b) == CFBooleanGetTypeID();
    return aBool == bBool && [a isEqual:b];
  }
  if ([a isKindOfClass:[NSDictionary class]] && [b isKindOfClass:[NSDictionary class]]) {
    if ([a count] != [b count]) return false;
    for (NSString *key in a)
      if (!sameTokenizerJson(a[key], b[key])) return false;
    return true;
  }
  if ([a isKindOfClass:[NSArray class]] && [b isKindOfClass:[NSArray class]]) {
    if ([a count] != [b count]) return false;
    for (NSUInteger i = 0; i < [a count]; ++i)
      if (!sameTokenizerJson(a[i], b[i])) return false;
    return true;
  }
  return [a isEqual:b];
}

bool sameTokenizerFile(const std::filesystem::path &a, const std::filesystem::path &b) {
  if (!std::filesystem::is_regular_file(a) || !std::filesystem::is_regular_file(b)) return false;
  NSData *actual = readTokenizerFile(a, "LoRA tokenizer sidecar");
  NSData *expected = readTokenizerFile(b, "installed tokenizer");
  if ([actual isEqualToData:expected]) return true;
  if (a.extension() != ".json") return false;
  id x = [NSJSONSerialization JSONObjectWithData:actual options:NSJSONReadingFragmentsAllowed error:nil];
  id y = [NSJSONSerialization JSONObjectWithData:expected options:NSJSONReadingFragmentsAllowed error:nil];
  return x && y && sameTokenizerJson(x, y);
}

NSDictionary *tokenizerObject(const std::filesystem::path &path) {
  NSData *data = readTokenizerFile(path, "tokenizer");
  id value = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
  if (![value isKindOfClass:[NSDictionary class]])
    throw std::invalid_argument("invalid LoRA tokenizer sidecar JSON");
  return value;
}

void ordinaryToken(NSDictionary *entry, bool decoder = false) {
  for (NSString *key in entry) {
    if (decoder && [key isEqual:@"id"])
      throw std::invalid_argument("unsupported LoRA added token property");
    if (decoder && [key isEqual:@"__type"] && [entry[key] isEqual:@"AddedToken"]) continue;
    if (![key isEqual:@"id"] && ![key isEqual:@"content"] &&
        ![key isEqual:@"single_word"] && ![key isEqual:@"lstrip"] &&
        ![key isEqual:@"rstrip"] && ![key isEqual:@"normalized"] &&
        ![key isEqual:@"special"])
      throw std::invalid_argument("unsupported LoRA added token property");
  }
  for (NSString *key in @[@"single_word", @"lstrip", @"rstrip", @"normalized", @"special"]) {
    id value = entry[key];
    if (value && (CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID() ||
                  [value boolValue] != [key isEqual:@"normalized"]))
      throw std::invalid_argument("unsupported LoRA added token flags");
  }
}

std::vector<std::string> tokenizerExtension(const ModelDescriptor &model, const std::filesystem::path &directory,
                                            uint32_t &first) {
  const auto installed = model.tokenizerDirectory;
  const auto basePath = installed / "tokenizer.json";
  if (installed.empty() || !std::filesystem::is_regular_file(basePath))
    throw std::invalid_argument("unsupported LoRA tokenizer sidecar: missing installed tokenizer.json");
  NSDictionary *base = tokenizerObject(basePath);
  const auto tokenizerPath = directory / "tokenizer.json";
  if (std::filesystem::exists(tokenizerPath) && !sameTokenizerFile(tokenizerPath, basePath)) {
    NSMutableDictionary *a = [tokenizerObject(tokenizerPath) mutableCopy], *b = [base mutableCopy];
    [a removeObjectForKey:@"added_tokens"];
    [b removeObjectForKey:@"added_tokens"];
    if (!sameTokenizerJson(a, b))
      throw std::invalid_argument("LoRA tokenizer sidecar differs from prepared target");
  }
  NSDictionary *baseModel = requireObject(base, @"model", "installed tokenizer model");
  NSDictionary *vocab = requireObject(baseModel, @"vocab", "installed tokenizer vocabulary");
  std::map<uint32_t, std::string> ids;
  std::map<std::string, uint32_t> texts;
  auto record = [&](NSString *text, uint32_t id) {
    const char *utf8 = [text isKindOfClass:[NSString class]] ? text.UTF8String : nullptr;
    if (!utf8 || !*utf8 || std::string_view(utf8).size() != [text lengthOfBytesUsingEncoding:NSUTF8StringEncoding])
      throw std::invalid_argument("invalid LoRA tokenizer token text");
    std::string s(utf8);
    auto [i, insertedId] = ids.emplace(id, s);
    auto [t, insertedText] = texts.emplace(s, id);
    if ((!insertedId && i->second != s) || (!insertedText && t->second != id))
      throw std::invalid_argument("inconsistent installed tokenizer vocabulary");
  };
  for (NSString *text in vocab)
    record(text, requireWhole(vocab[text], "installed tokenizer vocabulary ID"));
  id baseAdded = base[@"added_tokens"];
  if (baseAdded && ![baseAdded isKindOfClass:[NSArray class]])
    throw std::invalid_argument("invalid installed tokenizer added tokens");
  for (id item in (NSArray *)(baseAdded ?: @[])) {
    if (![item isKindOfClass:[NSDictionary class]])
      throw std::invalid_argument("invalid installed tokenizer added token");
    record(item[@"content"], requireWhole(item[@"id"], "installed tokenizer added token ID"));
  }
  if (ids.empty() || ids.rbegin()->first == UINT32_MAX || ids.size() != size_t(ids.rbegin()->first) + 1)
    throw std::invalid_argument("installed tokenizer IDs are not contiguous");
  first = static_cast<uint32_t>(ids.size());
  uint32_t capacity = std::visit([](const auto &layout) -> uint32_t {
    if constexpr (requires { layout.vocabularySize; }) return layout.vocabularySize;
    else return 0;
  }, model.target);
  std::map<uint32_t, std::string> extension;
  std::set<std::string> candidateTexts;
  auto add = [&](NSString *text, uint32_t id, std::map<uint32_t, std::string> &candidate) {
    const char *utf8 = [text isKindOfClass:[NSString class]] ? text.UTF8String : nullptr;
    if (!utf8 || !*utf8 || std::string_view(utf8).size() != [text lengthOfBytesUsingEncoding:NSUTF8StringEncoding])
      throw std::invalid_argument("invalid LoRA added token text");
    std::string s(utf8);
    if (id < first || id >= capacity || texts.contains(s) || !candidateTexts.insert(s).second ||
        !candidate.emplace(id, s).second)
      throw std::invalid_argument("invalid LoRA added token ID or duplicate text");
  };
  bool hasCandidate = false;
  auto merge = [&](const std::map<uint32_t, std::string> &candidate) {
    if (hasCandidate && extension != candidate)
      throw std::invalid_argument("inconsistent LoRA tokenizer additions");
    extension = candidate;
    candidateTexts.clear();
    hasCandidate = true;
  };
  if (std::filesystem::exists(tokenizerPath) && !sameTokenizerFile(tokenizerPath, basePath)) {
    NSDictionary *actual = tokenizerObject(tokenizerPath);
    NSMutableDictionary *a = [actual mutableCopy], *b = [base mutableCopy];
    [a removeObjectForKey:@"added_tokens"];
    [b removeObjectForKey:@"added_tokens"];
    if (!sameTokenizerJson(a, b))
      throw std::invalid_argument("LoRA tokenizer sidecar differs from prepared target");
    id entries = actual[@"added_tokens"];
    if (![entries isKindOfClass:[NSArray class]] || [entries count] < [baseAdded count])
      throw std::invalid_argument("invalid LoRA tokenizer added tokens");
    for (NSUInteger i = 0; i < [baseAdded count]; ++i)
      if (!sameTokenizerJson(entries[i], baseAdded[i]))
        throw std::invalid_argument("LoRA tokenizer changes existing tokens");
    std::map<uint32_t, std::string> candidate;
    for (NSUInteger i = [baseAdded count]; i < [entries count]; ++i) {
      id entry = entries[i];
      if (![entry isKindOfClass:[NSDictionary class]])
        throw std::invalid_argument("invalid LoRA added token");
      ordinaryToken(entry);
      add(entry[@"content"], requireWhole(entry[@"id"], "LoRA added token ID"), candidate);
    }
    merge(candidate);
  }
  const auto mappingPath = directory / "added_tokens.json";
  if (std::filesystem::exists(mappingPath) &&
      (!std::filesystem::exists(installed / "added_tokens.json") ||
       !sameTokenizerFile(mappingPath, installed / "added_tokens.json"))) {
    NSDictionary *mapping = tokenizerObject(mappingPath);
    if (std::filesystem::exists(installed / "added_tokens.json")) {
      NSDictionary *old = tokenizerObject(installed / "added_tokens.json");
      for (NSString *key in old)
        if (!sameTokenizerJson(mapping[key], old[key]))
          throw std::invalid_argument("LoRA tokenizer changes existing tokens");
    }
    std::map<uint32_t, std::string> candidate;
    for (NSString *text in mapping) {
      uint32_t id = requireWhole(mapping[text], "LoRA added token ID");
      const char *utf8 = text.UTF8String;
      auto existing = utf8 ? texts.find(utf8) : texts.end();
      if (existing != texts.end()) {
        if (existing->second != id) throw std::invalid_argument("LoRA tokenizer changes existing tokens");
      } else add(text, id, candidate);
    }
    merge(candidate);
  }
  const auto configPath = directory / "tokenizer_config.json";
  if (std::filesystem::exists(configPath) &&
      (!std::filesystem::exists(installed / "tokenizer_config.json") ||
       !sameTokenizerFile(configPath, installed / "tokenizer_config.json"))) {
    if (!std::filesystem::exists(installed / "tokenizer_config.json"))
      throw std::invalid_argument("unsupported LoRA tokenizer sidecar: tokenizer_config.json");
    NSDictionary *actual = tokenizerObject(configPath);
    NSDictionary *expected = tokenizerObject(installed / "tokenizer_config.json");
    NSMutableDictionary *a = [actual mutableCopy], *b = [expected mutableCopy];
    [a removeObjectForKey:@"added_tokens_decoder"];
    [b removeObjectForKey:@"added_tokens_decoder"];
    if (!sameTokenizerJson(a, b)) throw std::invalid_argument("LoRA tokenizer sidecar differs from prepared target");
    id decoder = actual[@"added_tokens_decoder"], old = expected[@"added_tokens_decoder"];
    if (![decoder isKindOfClass:[NSDictionary class]] ||
        (old && ![old isKindOfClass:[NSDictionary class]]))
      throw std::invalid_argument("invalid LoRA tokenizer added_tokens_decoder");
    for (NSString *key in (NSDictionary *)(old ?: @{}))
      if (!sameTokenizerJson(decoder[key], old[key]))
        throw std::invalid_argument("LoRA tokenizer changes existing tokens");
    std::map<uint32_t, std::string> candidate;
    for (NSString *key in decoder) {
      if (old[key]) continue;
      const char *s = key.UTF8String;
      uint32_t tokenId = 0;
      auto end = s + std::strlen(s);
      auto parsed = std::from_chars(s, end, tokenId);
      if (parsed.ec != std::errc{} || parsed.ptr != end || std::to_string(tokenId) != s)
        throw std::invalid_argument("invalid LoRA tokenizer decoder ID");
      id entry = decoder[key];
      if (![entry isKindOfClass:[NSDictionary class]])
        throw std::invalid_argument("invalid LoRA tokenizer decoder entry");
      ordinaryToken(entry, true);
      add(entry[@"content"], tokenId, candidate);
    }
    merge(candidate);
  }
  std::vector<std::string> result;
  for (const auto &[id, text] : extension) {
    if (id != first + result.size()) throw std::invalid_argument("LoRA added token IDs have holes");
    result.push_back(text);
  }
  if (result.empty())
    throw std::invalid_argument("unsupported LoRA tokenizer sidecar: no ordinary token additions");
  return result;
}

} // namespace

LoraAdapterLayout checkRequestAdapter(const ModelDescriptor &model, const std::filesystem::path &directory,
                                      std::string_view targetBaseFingerprint, bool deferBinding) {
  @autoreleasepool {
    std::string json;
    NSDictionary *config = readObject(directory / "adapter_config.json", "LoRA adapter config", nullptr, &json);
    std::string revision;
    if (stated(config, @"revision"))
      revision = requireString(config, @"revision", "LoRA revision");
    const auto bindingPath = directory / "splash_base_binding.json";
    const bool bound = std::filesystem::exists(bindingPath);
    if (bound) {
      NSDictionary *binding = readObject(bindingPath, "LoRA base binding");
      const std::string digest = requireString(binding, @"target_model_sha256", "LoRA base binding target_model_sha256");
      if (digest.size() != 64 || !std::ranges::all_of(digest, [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
          }))
        throw std::invalid_argument("LoRA base binding target_model_sha256 must be a lowercase SHA-256 digest");
      if (!deferBinding && targetBaseFingerprint.empty())
        throw std::invalid_argument("LoRA base binding requires the loaded target's pre-adapter manifest fingerprint");
      if (!targetBaseFingerprint.empty() && digest != targetBaseFingerprint)
        throw std::invalid_argument("LoRA base binding target_model_sha256 does not match the prepared target manifest");
    }
    if (!bound) {
      if (!stated(config, @"base_model_name_or_path"))
        throw std::invalid_argument("LoRA adapter has no base provenance; provide base_model_name_or_path "
                                    "or a verified splash_base_binding.json");
      const std::string base = requireString(config, @"base_model_name_or_path", "LoRA base model");
      const std::string family(model.family());
      if (base != model.name &&
          (model.targetRepository.empty() || base != model.targetRepository))
        throw std::invalid_argument("LoRA base model " + base + " does not match prepared target " + family +
                                    "; use an adapter with verifiable base provenance");
      // A branch or tag cannot establish which weights were used for training.
      const auto commit = [](std::string_view value) {
        return value.size() == 40 && std::ranges::all_of(value, [](char c) {
          return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        });
      };
      if (!revision.empty() &&
          (!commit(revision) || !commit(model.targetRevision) || revision != model.targetRevision))
        throw std::invalid_argument("LoRA revision does not match an immutable prepared target revision; "
                                    "provide a verified splash_base_binding.json");
    }
    // These files can alter model execution or generation but are not loaded
    // for a request adapter.
    for (const char *name : {"config.json", "generation_config.json", "preprocessor_config.json",
                             "processor_config.json", "modeling.py", "configuration.py"})
      if (std::filesystem::exists(directory / name))
        throw std::invalid_argument("unsupported LoRA sidecar: " + std::string(name));
    for (const auto &entry : std::filesystem::directory_iterator(directory))
      if (entry.path().extension() == ".py")
        throw std::invalid_argument("unsupported LoRA graph sidecar: " + entry.path().filename().string());
    for (const char *name : {"special_tokens_map.json", "vocab.json", "merges.txt", "tokenizer.model",
                             "chat_template.jinja"}) {
      const auto sidecar = directory / name;
      if (!std::filesystem::exists(sidecar)) continue;
      const auto installed = model.tokenizerDirectory / name;
      if (model.tokenizerDirectory.empty() || !std::filesystem::exists(installed))
        throw std::invalid_argument("unsupported LoRA tokenizer sidecar: " + std::string(name));
      if (!sameTokenizerFile(sidecar, installed))
        throw std::invalid_argument("LoRA tokenizer sidecar differs from prepared target: " + std::string(name));
    }
    const auto templates = directory / "chat_templates";
    if (std::filesystem::exists(templates)) {
      const auto installed = model.tokenizerDirectory / "chat_templates";
      if (!std::filesystem::is_directory(templates) || !std::filesystem::is_directory(installed))
        throw std::invalid_argument("unsupported LoRA tokenizer sidecar: chat_templates");
      for (const auto &entry : std::filesystem::recursive_directory_iterator(templates)) {
        const auto relative = entry.path().lexically_relative(templates);
        const auto other = installed / relative;
        if (entry.is_directory()) {
          if (!std::filesystem::is_directory(other))
            throw std::invalid_argument("LoRA tokenizer sidecar differs from prepared target: chat_templates");
        } else if (!sameTokenizerFile(entry.path(), other)) {
          throw std::invalid_argument("LoRA tokenizer sidecar differs from prepared target: chat_templates");
        }
      }
      for (const auto &entry : std::filesystem::recursive_directory_iterator(installed))
        if (!std::filesystem::exists(templates / entry.path().lexically_relative(installed)))
          throw std::invalid_argument("LoRA tokenizer sidecar differs from prepared target: chat_templates");
    }
    auto layout = describeLoraAdapter(config, json);
    bool changed = false;
    for (const char *name : {"tokenizer.json", "added_tokens.json", "tokenizer_config.json"}) {
      const auto sidecar = directory / name;
      if (std::filesystem::exists(sidecar) &&
          (model.tokenizerDirectory.empty() || !sameTokenizerFile(sidecar, model.tokenizerDirectory / name)))
        changed = true;
    }
    if (changed)
      layout.addedTokens = tokenizerExtension(model, directory, layout.firstAddedToken);
    return layout;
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
      // Planned as every start plans it, so that a checkpoint no start could load is refused here.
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
    if (!descriptor.hasVision())
      throw std::invalid_argument("a vision check needs a vision source");
    const VisionLoader tower(root / "vision", descriptor.visionSource, descriptor.vision, contents);
    if (contents == SourceContents::Files) tower.check();
  }
}

std::span<const std::string_view> visionTensorPrefixes() noexcept { return vision::kCheckpointPrefixes; }

} // namespace splash::model
