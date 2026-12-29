#include "model/CohereAsr.hpp"

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/CohereAsr.h"
#include "ops/AsrOps.hpp"
#include "ops/DenseAttention.hpp"
#include "ops/DenseLinear.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightSource.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// ---------------------------------------------------------------------------
// Configuration helpers

[[noreturn]] void configError(const std::string &message) {
  throw std::invalid_argument("Cohere Transcribe 2 config: " + message);
}

NSDictionary *requireDictionary(NSDictionary *parent, NSString *key,
                                const char *label) {
  id value = parent[key];
  if (![value isKindOfClass:[NSDictionary class]])
    configError(std::string(label) + " must be an object");
  return value;
}

NSString *requireString(NSDictionary *parent, NSString *key,
                        const char *label) {
  id value = parent[key];
  if (![value isKindOfClass:[NSString class]])
    configError(std::string(label) + " must be a string");
  return value;
}

double requireNumber(NSDictionary *parent, NSString *key, const char *label) {
  id value = parent[key];
  if (![value isKindOfClass:[NSNumber class]] ||
      CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
    configError(std::string(label) + " must be a number");
  const double number = [value doubleValue];
  if (!std::isfinite(number))
    configError(std::string(label) + " must be finite");
  return number;
}

uint32_t requireUInt(NSDictionary *parent, NSString *key, const char *label) {
  const double number = requireNumber(parent, key, label);
  if (number < 0.0 || number > 4294967295.0 || std::floor(number) != number)
    configError(std::string(label) + " must be a non-negative integer");
  return static_cast<uint32_t>(number);
}

bool requireBool(NSDictionary *parent, NSString *key, const char *label) {
  id value = parent[key];
  if (![value isKindOfClass:[NSNumber class]] ||
      CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID())
    configError(std::string(label) + " must be a boolean");
  return [value boolValue];
}

void requireAbsentOrBool(NSDictionary *parent, NSString *key, const char *label,
                         bool expected) {
  if (parent[key] && requireBool(parent, key, label) != expected)
    configError(std::string(label) + " must be " + (expected ? "true" : "false"));
}

void requireAbsentOrString(NSDictionary *parent, NSString *key,
                           const char *label, const char *expected) {
  if (parent[key] &&
      std::string([requireString(parent, key, label) UTF8String]) != expected)
    configError(std::string(label) + " must be \"" + expected + "\"");
}

double requireNumberEqual(NSDictionary *parent, NSString *key,
                          const char *label, double expected) {
  const double value = requireNumber(parent, key, label);
  if (std::fabs(value - expected) > 1e-12 * std::max(1.0, std::fabs(expected)))
    configError(std::string(label) + " is unsupported");
  return value;
}

void requireRope(NSDictionary *parent, double *theta) {
  NSDictionary *rope = requireDictionary(parent, @"rope_parameters",
                                         "rope_parameters");
  if (std::string([requireString(rope, @"rope_type", "rope_type") UTF8String]) !=
      "default")
    configError("rope_type must be \"default\"");
  const double value = requireNumber(rope, @"rope_theta", "rope_theta");
  if (value <= 0.0) configError("rope_theta must be positive");
  *theta = value;
}

NSDictionary *readJSONObject(const std::filesystem::path &path,
                             const std::string &what) {
  NSString *file = [NSString stringWithUTF8String:path.string().c_str()];
  NSData *data = [NSData dataWithContentsOfFile:file];
  if (!data) throw std::runtime_error("cannot read " + what + ": " + path.string());
  NSError *error = nil;
  id object = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
  if (![object isKindOfClass:[NSDictionary class]])
    throw std::runtime_error("invalid JSON in " + what + ": " + path.string());
  return object;
}

// ---------------------------------------------------------------------------
// Cohere Transcribe 2 configuration

bool supportedLanguage(const std::string &language) {
  static constexpr std::string_view kLanguages[] = {
      "ar", "de", "el", "en", "es", "fr", "it", "ja",
      "ko", "nl", "pl", "pt", "vi", "zh"};
  return std::find(std::begin(kLanguages), std::end(kLanguages), language) !=
         std::end(kLanguages);
}

void parseQuantization(NSDictionary *quantization, const char *label,
                       uint32_t *bits, uint32_t *group) {
  if (std::string([requireString(quantization, @"mode", label) UTF8String]) !=
      "affine")
    configError(std::string(label) + ".mode must be \"affine\"");
  const uint32_t valueBits = requireUInt(quantization, @"bits", label);
  const uint32_t valueGroup =
      requireUInt(quantization, @"group_size", label);
  if (valueBits != 4 && valueBits != 6 && valueBits != 8)
    configError(std::string(label) + ".bits must be 4, 6 or 8");
  if (valueGroup != 64)
    configError(std::string(label) + ".group_size must be 64");
  *bits = valueBits;
  *group = valueGroup;
}

// Reads and validates a config dictionary as the engine's model rules do.
// Values whose layout the kernels do not implement are refused by name.
CohereAsrConfig parseConfig(NSDictionary *config) {
  CohereAsrConfig out;
  if (std::string([requireString(config, @"model_type", "model_type") UTF8String]) !=
      "cohere_asr_v2")
    configError("model_type must be \"cohere_asr_v2\"");
  if (id architectures = config[@"architectures"]) {
    if (![architectures isKindOfClass:[NSArray class]] ||
        ![architectures containsObject:@"CohereAsrV2ForConditionalGeneration"])
      configError("architectures must name CohereAsrV2ForConditionalGeneration");
  }
  if (!requireBool(config, @"tie_word_embeddings", "tie_word_embeddings"))
    configError("tie_word_embeddings must be true");
  if (!requireBool(config, @"is_encoder_decoder", "is_encoder_decoder"))
    configError("is_encoder_decoder must be true");
  const uint32_t topVocab = requireUInt(config, @"vocab_size", "vocab_size");
  out.eosTokenId = requireUInt(config, @"eos_token_id", "eos_token_id");
  out.padTokenId = requireUInt(config, @"pad_token_id", "pad_token_id");
  (void)requireUInt(config, @"bos_token_id", "bos_token_id");
  out.decoderStartTokenId =
      requireUInt(config, @"decoder_start_token_id", "decoder_start_token_id");

  NSDictionary *enc = requireDictionary(config, @"encoder_config", "encoder_config");
  if (std::string([requireString(enc, @"model_type", "encoder_config.model_type")
                       UTF8String]) != "cohere_asr_v2_encoder")
    configError("encoder_config.model_type must be \"cohere_asr_v2_encoder\"");
  out.encoderHidden = requireUInt(enc, @"hidden_size", "encoder hidden_size");
  out.encoderLayers = requireUInt(enc, @"num_hidden_layers", "encoder num_hidden_layers");
  out.encoderHeads = requireUInt(enc, @"num_attention_heads", "encoder num_attention_heads");
  out.encoderIntermediate =
      requireUInt(enc, @"intermediate_size", "encoder intermediate_size");
  out.encoderRmsNormEps = static_cast<float>(
      requireNumber(enc, @"rms_norm_eps", "encoder rms_norm_eps"));
  requireRope(enc, &out.encoderRopeTheta);
  if (std::string([requireString(enc, @"hidden_act", "encoder hidden_act") UTF8String]) !=
      "silu")
    configError("encoder hidden_act must be \"silu\"");
  requireAbsentOrString(enc, @"subsampling_act", "encoder subsampling_act", "silu");
  requireAbsentOrBool(enc, @"attention_bias", "encoder attention_bias", false);
  requireAbsentOrBool(enc, @"mlp_bias", "encoder mlp_bias", true);
  requireAbsentOrBool(enc, @"convolution_bias", "encoder convolution_bias", true);
  requireAbsentOrBool(enc, @"qk_norm", "encoder qk_norm", true);
  requireAbsentOrBool(enc, @"attention_output_bias", "encoder attention_output_bias",
                      true);
  if (enc[@"feed_forward_residual_scale"] != nil)
    requireNumberEqual(enc, @"feed_forward_residual_scale",
                       "encoder feed_forward_residual_scale", 0.5);
  out.residualScale = 0.5F;
  out.convKernel = requireUInt(enc, @"conv_kernel_size", "encoder conv_kernel_size");
  out.subsamplingFactor =
      requireUInt(enc, @"subsampling_factor", "encoder subsampling_factor");
  out.subsamplingChannels = requireUInt(enc, @"subsampling_conv_channels",
                                       "encoder subsampling_conv_channels");
  out.subsamplingKernel = requireUInt(enc, @"subsampling_conv_kernel_size",
                                      "encoder subsampling_conv_kernel_size");
  out.subsamplingStride =
      requireUInt(enc, @"subsampling_conv_stride", "encoder subsampling_conv_stride");
  out.melBins = requireUInt(enc, @"num_mel_bins", "encoder num_mel_bins");
  if (out.encoderLayers == 0 || out.encoderLayers > 256)
    configError("encoder num_hidden_layers is unsupported");
  if (out.encoderHeads == 0 || out.encoderHidden == 0 ||
      out.encoderHidden % out.encoderHeads != 0)
    configError("encoder hidden_size must be a positive multiple of num_attention_heads");
  out.encoderHeadDim = out.encoderHidden / out.encoderHeads;
  if (enc[@"head_dim"] != nil &&
      requireUInt(enc, @"head_dim", "encoder head_dim") != out.encoderHeadDim)
    configError("encoder head_dim does not match hidden_size / num_attention_heads");
  if (out.encoderHeadDim != 96 && out.encoderHeadDim != 128 &&
      out.encoderHeadDim != 160)
    configError("encoder head_dim " + std::to_string(out.encoderHeadDim) +
                " is unsupported");
  if (out.encoderHidden % 128 != 0 || out.encoderIntermediate % 128 != 0)
    configError("encoder hidden and intermediate sizes must be multiples of 128");
  if (out.encoderHidden > 1280)
    configError("encoder hidden_size must be at most 1280");
  if (out.convKernel < 3 || out.convKernel % 2 == 0 || out.convKernel > 31)
    configError("encoder conv_kernel_size must be an odd number from 3 to 31");
  if (out.subsamplingFactor != 8 || out.subsamplingChannels != 256 ||
      out.subsamplingKernel != 3 || out.subsamplingStride != 2)
    configError("only the released 8x subsampler (3 conv layers of 256 channels) is supported");
  if (out.melBins != 128)
    configError("encoder num_mel_bins must be 128");
  if (!(out.encoderRmsNormEps > 0.0F))
    configError("encoder rms_norm_eps must be positive");

  NSDictionary *dec = requireDictionary(config, @"decoder_config", "decoder_config");
  if (std::string([requireString(dec, @"model_type", "decoder_config.model_type")
                       UTF8String]) != "cohere_asr_v2_decoder")
    configError("decoder_config.model_type must be \"cohere_asr_v2_decoder\"");
  out.decoderLayers = requireUInt(dec, @"num_hidden_layers", "decoder num_hidden_layers");
  out.decoderHidden = requireUInt(dec, @"hidden_size", "decoder hidden_size");
  out.decoderHeads = requireUInt(dec, @"num_attention_heads", "decoder num_attention_heads");
  out.decoderKvHeads =
      requireUInt(dec, @"num_key_value_heads", "decoder num_key_value_heads");
  out.decoderHeadDim = requireUInt(dec, @"head_dim", "decoder head_dim");
  out.decoderIntermediate =
      requireUInt(dec, @"intermediate_size", "decoder intermediate_size");
  out.decoderMaxPositions =
      requireUInt(dec, @"max_position_embeddings", "decoder max_position_embeddings");
  out.vocabSize = requireUInt(dec, @"vocab_size", "decoder vocab_size");
  out.decoderRmsNormEps = static_cast<float>(
      requireNumber(dec, @"rms_norm_eps", "decoder rms_norm_eps"));
  requireRope(dec, &out.decoderRopeTheta);
  if (std::string([requireString(dec, @"hidden_act", "decoder hidden_act") UTF8String]) !=
      "silu")
    configError("decoder hidden_act must be \"silu\"");
  requireAbsentOrBool(dec, @"attention_bias", "decoder attention_bias", false);
  requireAbsentOrBool(dec, @"mlp_bias", "decoder mlp_bias", false);
  if (requireUInt(dec, @"encoder_hidden_size", "decoder encoder_hidden_size") !=
      out.encoderHidden)
    configError("decoder encoder_hidden_size must equal the encoder hidden_size");
  if (out.decoderLayers == 0 || out.decoderLayers > 128)
    configError("decoder num_hidden_layers is unsupported");
  if (out.decoderHeads == 0 || out.decoderKvHeads == 0 ||
      out.decoderHeads % out.decoderKvHeads != 0)
    configError("decoder num_attention_heads must be a multiple of num_key_value_heads");
  if (out.decoderHeadDim != 128)
    configError("decoder head_dim must be 128");
  if (out.decoderHidden % 128 != 0 || out.decoderIntermediate % 128 != 0 ||
      out.vocabSize % 128 != 0 ||
      (out.decoderKvHeads * out.decoderHeadDim) % 128 != 0)
    configError("decoder dimensions must be multiples of 128");
  if (out.decoderHidden != out.decoderHeads * out.decoderHeadDim)
    configError("decoder hidden_size must equal num_attention_heads * head_dim");
  if (out.decoderMaxPositions < 512)
    configError("decoder max_position_embeddings must be at least 512");
  if (topVocab != out.vocabSize)
    configError("vocab_size does not match decoder vocab_size");
  if (!(out.decoderRmsNormEps > 0.0F))
    configError("decoder rms_norm_eps must be positive");
  if (dec[@"pad_token_id"] &&
      requireUInt(dec, @"pad_token_id", "decoder pad_token_id") != out.padTokenId)
    configError("decoder pad_token_id does not match pad_token_id");
  if (dec[@"eos_token_id"] &&
      requireUInt(dec, @"eos_token_id", "decoder eos_token_id") != out.eosTokenId)
    configError("decoder eos_token_id does not match eos_token_id");

  NSDictionary *align =
      requireDictionary(config, @"alignment_head_config", "alignment_head_config");
  if (std::string([requireString(align, @"model_type", "alignment_head_config.model_type")
                       UTF8String]) != "cohere_asr_v2_alignment_head")
    configError("alignment_head_config.model_type must be \"cohere_asr_v2_alignment_head\"");
  out.alignmentWordTimestampLayer =
      requireUInt(align, @"word_timestamp_layer", "alignment word_timestamp_layer");
  out.alignmentWordBoundaryLayer =
      requireUInt(align, @"word_boundary_layer", "alignment word_boundary_layer");
  out.alignmentVocabularySize =
      requireUInt(align, @"vocab_size", "alignment vocab_size");
  out.alignmentHidden = requireUInt(align, @"hidden_size", "alignment hidden_size");
  out.alignmentKernel = requireUInt(align, @"kernel_size", "alignment kernel_size");
  if (out.alignmentWordTimestampLayer >= out.encoderLayers ||
      out.alignmentWordBoundaryLayer >= out.encoderLayers)
    configError("alignment head reads an encoder layer the model does not have");
  if (out.alignmentKernel == 0 || out.alignmentKernel % 2 == 0)
    configError("alignment kernel_size must be odd");
  if (out.alignmentVocabularySize == 0 || out.alignmentHidden == 0)
    configError("alignment vocab_size and hidden_size must be positive");
  id dilations = align[@"word_boundary_dilations"];
  if (![dilations isKindOfClass:[NSArray class]] || [dilations count] == 0)
    configError("alignment word_boundary_dilations must be a non-empty array");
  for (id item in dilations) {
    if (![item isKindOfClass:[NSNumber class]] ||
        CFGetTypeID((__bridge CFTypeRef)item) == CFBooleanGetTypeID() ||
        [item doubleValue] <= 0 || std::floor([item doubleValue]) != [item doubleValue])
      configError("alignment word_boundary_dilations must hold positive integers");
    out.alignmentDilations.push_back(static_cast<uint32_t>([item doubleValue]));
  }

  id quantization = config[@"quantization"];
  id quantizationConfig = config[@"quantization_config"];
  if (quantization == [NSNull null]) quantization = nil;
  if (quantizationConfig == [NSNull null]) quantizationConfig = nil;
  if (quantization || quantizationConfig) {
    uint32_t bits = 0, group = 0;
    if (quantization) {
      if (![quantization isKindOfClass:[NSDictionary class]])
        configError("quantization must be an object");
      parseQuantization(quantization, "quantization", &bits, &group);
    }
    if (quantizationConfig) {
      if (![quantizationConfig isKindOfClass:[NSDictionary class]])
        configError("quantization_config must be an object");
      uint32_t configBits = 0, configGroup = 0;
      parseQuantization(quantizationConfig, "quantization_config", &configBits,
                        &configGroup);
      if (quantization && (bits != configBits || group != configGroup))
        configError("quantization does not match quantization_config");
      bits = configBits;
      group = configGroup;
    }
    out.mlxLayout = true;
    out.quantizationBits = bits;
    out.quantizationGroupSize = group;
    const uint64_t flatten =
        uint64_t(out.subsamplingChannels) * (out.melBins / out.subsamplingFactor);
    const uint64_t kv = uint64_t(out.decoderKvHeads) * out.decoderHeadDim;
    for (uint64_t columns :
         {uint64_t(out.encoderHidden), uint64_t(out.encoderIntermediate),
          uint64_t(out.decoderHidden), uint64_t(out.decoderIntermediate), kv,
          flatten}) {
      if (columns % group != 0)
        configError("quantized linear and embedding inputs must be multiples of "
                    "quantization group_size");
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Tensor list

// The MLX affine checkpoints third parties publish (mlx-audio's conversion):
// MLX's module names, Conv weights transposed to [out, kernel..., in], linear
// and embedding matrices as U32 packed codes with BF16 scales and biases per
// 64 inputs, and the alignment heads in F32.
std::vector<CohereAsrTensorSpec> mlxTensorSpecs(const CohereAsrConfig &c) {
  std::vector<CohereAsrTensorSpec> specs;
  auto add = [&](std::string name, const char *dtype, std::vector<uint64_t> shape) {
    specs.push_back({std::move(name), std::move(shape), dtype});
  };
  const uint64_t E = c.encoderHidden, I = c.encoderIntermediate;
  const uint64_t D = c.encoderHeadDim, C = c.subsamplingChannels, K = c.convKernel;
  const uint64_t flatten = C * (c.melBins / c.subsamplingFactor);
  const uint64_t Dh = c.decoderHidden, Di = c.decoderIntermediate;
  const uint64_t Hd = c.decoderHeadDim, V = c.vocabSize;
  const uint64_t Kv = uint64_t(c.decoderKvHeads) * Hd;
  const uint64_t bits = c.quantizationBits, group = c.quantizationGroupSize;
  const uint64_t H = c.alignmentHidden, Cv = c.alignmentVocabularySize;
  const uint64_t Ka = c.alignmentKernel, Sf = c.subsamplingFactor;
  auto quantized = [&](const std::string &module, uint64_t rows, uint64_t columns,
                       bool bias) {
    add(module + ".weight", "U32", {rows, columns * bits / 32});
    add(module + ".scales", "BF16", {rows, columns / group});
    add(module + ".biases", "BF16", {rows, columns / group});
    if (bias) add(module + ".bias", "BF16", {rows});
  };

  for (const char *index : {"0", "2", "5"}) {
    const std::string p =
        std::string("model.encoder.subsampler.layers.") + index;
    add(p + ".weight", "BF16", {C, 3, 3, 1});
    add(p + ".bias", "BF16", {C});
  }
  for (const char *index : {"3", "6"}) {
    const std::string p =
        std::string("model.encoder.subsampler.layers.") + index;
    add(p + ".weight", "BF16", {C, 1, 1, C});
    add(p + ".bias", "BF16", {C});
  }
  quantized("model.encoder.subsampler.linear", E, flatten, true);
  add("model.encoder.out_norm.weight", "BF16", {E});
  for (uint32_t l = 0; l < c.encoderLayers; ++l) {
    const std::string p =
        "model.encoder.layers." + std::to_string(l) + ".";
    for (const char *ff : {"feed_forward1.", "feed_forward2."}) {
      const std::string base = p + ff;
      quantized(base + "gate_proj", I, E, true);
      quantized(base + "up_proj", I, E, true);
      quantized(base + "down_proj", E, I, true);
    }
    const std::string attn = p + "self_attn.";
    quantized(attn + "q_proj", E, E, false);
    quantized(attn + "k_proj", E, E, false);
    quantized(attn + "v_proj", E, E, false);
    quantized(attn + "o_proj", E, E, true);
    add(attn + "q_norm.weight", "BF16", {D});
    add(attn + "k_norm.weight", "BF16", {D});
    const std::string conv = p + "conv.";
    add(conv + "pointwise_conv1.weight", "BF16", {2 * E, 1, E});
    add(conv + "pointwise_conv1.bias", "BF16", {2 * E});
    add(conv + "depthwise_conv.weight", "BF16", {E, K, 1});
    add(conv + "depthwise_conv.bias", "BF16", {E});
    add(conv + "norm.weight", "BF16", {E});
    add(conv + "norm.bias", "BF16", {E});
    add(conv + "norm.running_mean", "BF16", {E});
    add(conv + "norm.running_var", "BF16", {E});
    add(conv + "pointwise_conv2.weight", "BF16", {E, 1, E});
    add(conv + "pointwise_conv2.bias", "BF16", {E});
    add(p + "norm_feed_forward1.weight", "BF16", {E});
    add(p + "norm_self_att.weight", "BF16", {E});
    add(p + "norm_conv.weight", "BF16", {E});
    add(p + "norm_feed_forward2.weight", "BF16", {E});
  }

  quantized("model.decoder.embed_tokens", V, Dh, false);
  add("model.decoder.norm.weight", "BF16", {Dh});
  quantized("model.decoder.proj", Dh, E, false);
  for (uint32_t l = 0; l < c.decoderLayers; ++l) {
    const std::string p =
        "model.decoder.layers." + std::to_string(l) + ".";
    add(p + "input_layernorm.weight", "BF16", {Dh});
    add(p + "post_attention_layernorm.weight", "BF16", {Dh});
    add(p + "final_layernorm.weight", "BF16", {Dh});
    const std::string self = p + "self_attn.";
    quantized(self + "q_proj", Dh, Dh, false);
    quantized(self + "k_proj", Kv, Dh, false);
    quantized(self + "v_proj", Kv, Dh, false);
    quantized(self + "o_proj", Dh, Dh, false);
    add(self + "q_norm.weight", "BF16", {Hd});
    add(self + "k_norm.weight", "BF16", {Hd});
    const std::string cross = p + "encoder_attn.";
    quantized(cross + "q_proj", Dh, Dh, false);
    quantized(cross + "k_proj", Dh, Dh, false);
    quantized(cross + "v_proj", Dh, Dh, false);
    quantized(cross + "o_proj", Dh, Dh, false);
    add(cross + "q_norm.weight", "BF16", {Hd});
    add(cross + "k_norm.weight", "BF16", {Hd});
    const std::string ffn = p + "mlp.";
    quantized(ffn + "gate_proj", Di, Dh, false);
    quantized(ffn + "up_proj", Di, Dh, false);
    quantized(ffn + "down_proj", Dh, Di, false);
  }

  const std::string ctc =
      "word_timestamp_head." + std::to_string(c.alignmentWordTimestampLayer) + ".";
  add(ctc + "weight", "F32", {Cv, 1, E});
  add(ctc + "bias", "F32", {Cv});
  add("word_boundary_head.encoder_projection.weight", "F32", {H, E});
  add("word_boundary_head.encoder_projection.bias", "F32", {H});
  add("word_boundary_head.subframe_embeddings", "F32", {Sf, H});
  add("word_boundary_head.mel_projection.weight", "F32", {H, Ka, c.melBins});
  add("word_boundary_head.mel_projection.bias", "F32", {H});
  for (size_t i = 0; i < c.alignmentDilations.size(); ++i) {
    const std::string b =
        "word_boundary_head.blocks." + std::to_string(i) + ".";
    add(b + "norm.weight", "F32", {H});
    add(b + "norm.bias", "F32", {H});
    add(b + "conv.weight", "F32", {H, Ka, H});
    add(b + "conv.bias", "F32", {H});
    add(b + "pointwise_conv.weight", "F32", {H, 1, H});
    add(b + "pointwise_conv.bias", "F32", {H});
  }
  add("word_boundary_head.classifier.weight", "F32", {2, 1, H});
  add("word_boundary_head.classifier.bias", "F32", {2});
  return specs;
}

std::vector<CohereAsrTensorSpec> tensorSpecs(const CohereAsrConfig &c) {
  if (c.mlxLayout) return mlxTensorSpecs(c);
  std::vector<CohereAsrTensorSpec> specs;
  auto add = [&](std::string name, std::vector<uint64_t> shape) {
    specs.push_back({std::move(name), std::move(shape), "BF16"});
  };
  const uint64_t E = c.encoderHidden, I = c.encoderIntermediate;
  const uint64_t D = c.encoderHeadDim, C = c.subsamplingChannels;
  const uint64_t K = c.convKernel;
  const uint64_t outWidth = c.melBins / c.subsamplingFactor;
  const uint64_t flatten = C * outWidth;
  const uint64_t Dh = c.decoderHidden, Di = c.decoderIntermediate;
  const uint64_t Hd = c.decoderHeadDim, V = c.vocabSize;
  const uint64_t Kv = uint64_t(c.decoderKvHeads) * Hd;

  add("encoder.pre_encode.conv.0.weight", {C, 1, 3, 3});
  add("encoder.pre_encode.conv.0.bias", {C});
  add("encoder.pre_encode.conv.2.weight", {C, 1, 3, 3});
  add("encoder.pre_encode.conv.2.bias", {C});
  add("encoder.pre_encode.conv.3.weight", {C, C, 1, 1});
  add("encoder.pre_encode.conv.3.bias", {C});
  add("encoder.pre_encode.conv.5.weight", {C, 1, 3, 3});
  add("encoder.pre_encode.conv.5.bias", {C});
  add("encoder.pre_encode.conv.6.weight", {C, C, 1, 1});
  add("encoder.pre_encode.conv.6.bias", {C});
  add("encoder.pre_encode.out.weight", {E, flatten});
  add("encoder.pre_encode.out.bias", {E});
  add("encoder.final_norm.weight", {E});

  for (uint32_t l = 0; l < c.encoderLayers; ++l) {
    const std::string p = "encoder.layers." + std::to_string(l) + ".";
    for (const char *ff : {"feed_forward1.", "feed_forward2."}) {
      const std::string base = p + ff;
      add(base + "gate_proj.weight", {I, E});
      add(base + "gate_proj.bias", {I});
      add(base + "up_proj.weight", {I, E});
      add(base + "up_proj.bias", {I});
      add(base + "down_proj.weight", {E, I});
      add(base + "down_proj.bias", {E});
    }
    const std::string attn = p + "self_attn.";
    add(attn + "linear_q.weight", {E, E});
    add(attn + "linear_k.weight", {E, E});
    add(attn + "linear_v.weight", {E, E});
    add(attn + "linear_out.weight", {E, E});
    add(attn + "linear_out.bias", {E});
    add(attn + "q_norm.weight", {D});
    add(attn + "k_norm.weight", {D});
    const std::string conv = p + "conv.";
    add(conv + "pointwise_conv1.weight", {2 * E, E, 1});
    add(conv + "pointwise_conv1.bias", {2 * E});
    add(conv + "depthwise_conv.weight", {E, 1, K});
    add(conv + "depthwise_conv.bias", {E});
    add(conv + "batch_norm.weight", {E});
    add(conv + "batch_norm.bias", {E});
    add(conv + "batch_norm.running_mean", {E});
    add(conv + "batch_norm.running_var", {E});
    add(conv + "pointwise_conv2.weight", {E, E, 1});
    add(conv + "pointwise_conv2.bias", {E});
    add(p + "norm_feed_forward1.weight", {E});
    add(p + "norm_self_att.weight", {E});
    add(p + "norm_conv.weight", {E});
    add(p + "norm_feed_forward2.weight", {E});
  }

  add("transf_decoder._decoder.embedding.token_embedding.weight", {V, Dh});
  add("transf_decoder._decoder.encoder_bridge.weight", {Dh, E});
  add("transf_decoder._decoder.final_norm.weight", {Dh});
  for (uint32_t l = 0; l < c.decoderLayers; ++l) {
    const std::string p = "transf_decoder._decoder.layers." + std::to_string(l) + ".";
    add(p + "self_norm.weight", {Dh});
    add(p + "cross_norm.weight", {Dh});
    add(p + "ffn_norm.weight", {Dh});
    const std::string self = p + "self_attention.";
    add(self + "q_proj.weight", {Dh, Dh});
    add(self + "k_proj.weight", {Kv, Dh});
    add(self + "v_proj.weight", {Kv, Dh});
    add(self + "o_proj.weight", {Dh, Dh});
    add(self + "q_norm.weight", {Hd});
    add(self + "k_norm.weight", {Hd});
    const std::string cross = p + "cross_attention.";
    add(cross + "q_proj.weight", {Dh, Dh});
    add(cross + "k_proj.weight", {Dh, Dh});
    add(cross + "v_proj.weight", {Dh, Dh});
    add(cross + "o_proj.weight", {Dh, Dh});
    add(cross + "q_norm.weight", {Hd});
    add(cross + "k_norm.weight", {Hd});
    const std::string ffn = p + "ffn.";
    add(ffn + "gate_proj.weight", {Di, Dh});
    add(ffn + "up_proj.weight", {Di, Dh});
    add(ffn + "down_proj.weight", {Dh, Di});
  }

  // Alignment heads: the word timestamp CTC head on the given encoder layer,
  // and the projector, word boundary blocks and classifier.
  const uint64_t H = c.alignmentHidden, Cv = c.alignmentVocabularySize;
  const uint64_t Ka = c.alignmentKernel, Sf = c.subsamplingFactor;
  const std::string ctc =
      "aux_ctc.heads." + std::to_string(c.alignmentWordTimestampLayer) +
      ".net.1.";
  add(ctc + "weight", {Cv, E, 1});
  add(ctc + "bias", {Cv});
  add("aux_ctc.boundary_head.enc_proj.weight", {H, E});
  add("aux_ctc.boundary_head.enc_proj.bias", {H});
  add("aux_ctc.boundary_head.sub", {Sf, H});
  add("aux_ctc.boundary_head.mel_proj.weight", {H, c.melBins, Ka});
  add("aux_ctc.boundary_head.mel_proj.bias", {H});
  for (size_t i = 0; i < c.alignmentDilations.size(); ++i) {
    const std::string b =
        "aux_ctc.boundary_head.blocks." + std::to_string(i) + ".";
    add(b + "norm.weight", {H});
    add(b + "norm.bias", {H});
    add(b + "conv.weight", {H, H, Ka});
    add(b + "conv.bias", {H});
    add(b + "pw.weight", {H, H, 1});
    add(b + "pw.bias", {H});
  }
  add("aux_ctc.boundary_head.out.weight", {2, H, 1});
  add("aux_ctc.boundary_head.out.bias", {2});
  return specs;
}

// ---------------------------------------------------------------------------
// Audio feature extraction (the release's CohereAsrFeatureExtractor)

constexpr uint32_t kSamplingRate = 16000;
constexpr uint32_t kHopLength = 160;
constexpr uint32_t kWinLength = 400;
constexpr uint32_t kFftLength = 512;
constexpr uint32_t kMelBins = 128;
constexpr uint32_t kMaxChunkSamples = 35 * kSamplingRate;
constexpr uint32_t kMaxFrames = kMaxChunkSamples / kHopLength;

double hertzToMel(double frequency) {
  constexpr double kMinLogHz = 1000.0, kMinLogMel = 15.0;
  constexpr double kLogStep = 27.0 / 1.8562979903656263; // 27 / ln(6.4)
  if (frequency >= kMinLogHz)
    return kMinLogMel + std::log(frequency / kMinLogHz) * kLogStep;
  return 3.0 * frequency / 200.0;
}

double melToHertz(double mel) {
  constexpr double kMinLogHz = 1000.0, kMinLogMel = 15.0;
  constexpr double kLogStep = 1.8562979903656263 / 27.0; // ln(6.4) / 27
  if (mel >= kMinLogMel)
    return kMinLogHz * std::exp(kLogStep * (mel - kMinLogMel));
  return 200.0 * mel / 3.0;
}

uint16_t bfloatBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0)
    return static_cast<uint16_t>((bits >> 16) | 0x0040U);
  const uint32_t rounding = 0x7FFFU + ((bits >> 16) & 1U);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

float bfloatValue(uint16_t bits) {
  const uint32_t widened = uint32_t{bits} << 16;
  float value = 0.0F;
  std::memcpy(&value, &widened, sizeof(value));
  return value;
}

struct FftTables final {
  std::array<uint32_t, kFftLength> bitReverse{};
  std::array<float, kFftLength / 2> rootsReal{};
  std::array<float, kFftLength / 2> rootsImaginary{};
  std::array<float, kWinLength> window{};
  std::array<float, kMelBins * (kFftLength / 2 + 1)> melFilters{};

  FftTables() {
    uint32_t log2 = 0;
    while ((1U << log2) < kFftLength) ++log2;
    for (uint32_t i = 0; i < kFftLength; ++i) {
      uint32_t reversed = 0;
      for (uint32_t bit = 0; bit < log2; ++bit)
        reversed = (reversed << 1) | ((i >> bit) & 1U);
      bitReverse[i] = reversed;
    }
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    for (uint32_t k = 0; k < kFftLength / 2; ++k) {
      const double angle = -kTwoPi * k / kFftLength;
      rootsReal[k] = static_cast<float>(std::cos(angle));
      rootsImaginary[k] = static_cast<float>(std::sin(angle));
    }
    for (uint32_t n = 0; n < kWinLength; ++n) {
      window[n] = static_cast<float>(
          0.5 - 0.5 * std::cos(kTwoPi * n / double(kWinLength - 1)));
    }
    // Slaney mel filter bank over 257 bins.
    constexpr uint32_t kBins = kFftLength / 2 + 1;
    constexpr uint32_t kFilters = kMelBins;
    const double minMel = hertzToMel(0.0), maxMel = hertzToMel(kSamplingRate / 2.0);
    std::array<double, kFilters + 2> filterFrequencies{};
    for (uint32_t i = 0; i < kFilters + 2; ++i) {
      const double mel = minMel + (maxMel - minMel) * double(i) / double(kFilters + 1);
      filterFrequencies[i] = melToHertz(mel);
    }
    std::array<double, kBins> fftFrequencies{};
    for (uint32_t k = 0; k < kBins; ++k)
      fftFrequencies[k] = double(k) * (double(kSamplingRate / 2) / double(kBins - 1));
    for (uint32_t m = 0; m < kFilters; ++m) {
      const double lower = filterFrequencies[m];
      const double center = filterFrequencies[m + 1];
      const double upper = filterFrequencies[m + 2];
      const float enorm = static_cast<float>(2.0 / (upper - lower));
      for (uint32_t k = 0; k < kBins; ++k) {
        const double f = fftFrequencies[k];
        double value = 0.0;
        if (f >= lower && f <= center)
          value = (f - lower) / (center - lower);
        else if (f > center && f <= upper)
          value = (upper - f) / (upper - center);
        melFilters[m * kBins + k] = static_cast<float>(value) * enorm;
      }
    }
  }

  void fft(std::array<float, kFftLength> &real,
           std::array<float, kFftLength> &imaginary) const {
    for (uint32_t i = 0; i < kFftLength; ++i) {
      const uint32_t j = bitReverse[i];
      if (i < j) {
        std::swap(real[i], real[j]);
        std::swap(imaginary[i], imaginary[j]);
      }
    }
    for (uint32_t length = 2; length <= kFftLength; length <<= 1) {
      const uint32_t step = kFftLength / length;
      const uint32_t half = length / 2;
      for (uint32_t start = 0; start < kFftLength; start += length) {
        for (uint32_t j = 0; j < half; ++j) {
          const float wr = rootsReal[j * step];
          const float wi = rootsImaginary[j * step];
          const uint32_t a = start + j;
          const uint32_t b = a + half;
          const float tr = real[b] * wr - imaginary[b] * wi;
          const float ti = real[b] * wi + imaginary[b] * wr;
          real[b] = real[a] - tr;
          imaginary[b] = imaginary[a] - ti;
          real[a] += tr;
          imaginary[a] += ti;
        }
      }
    }
  }
};

const FftTables &fftTables() {
  static const FftTables tables;
  return tables;
}

// Extracts the log-mel features [frames][128] converted to bf16, and the
// number of frames floor(samples / hop). The caller has checked the chunk's
// length (at least one hop, at most 35 seconds).
std::vector<uint16_t> extractFeatures(std::span<const float> samples,
                                      uint32_t *frameCount) {
  if (samples.size() < kHopLength)
    throw std::invalid_argument("audio chunk is shorter than one spectrogram hop");
  if (samples.size() > kMaxChunkSamples)
    throw std::invalid_argument("audio chunk exceeds the model's 35 second limit");
  const uint32_t frames = static_cast<uint32_t>(samples.size()) / kHopLength;
  *frameCount = frames;
  const FftTables &tables = fftTables();
  constexpr uint32_t kBins = kFftLength / 2 + 1;
  std::vector<float> raw(size_t(frames) * kMelBins);
  std::array<float, kFftLength> real{}, imaginary{};
  const uint32_t left = (kFftLength - kWinLength) / 2;
  const uint32_t center = kFftLength / 2;
  for (uint32_t t = 0; t < frames; ++t) {
    real.fill(0.0F);
    imaginary.fill(0.0F);
    const int64_t origin = int64_t(t) * kHopLength - int64_t(center) + int64_t(left);
    for (uint32_t m = 0; m < kWinLength; ++m) {
      const int64_t index = origin + m;
      float value = 0.0F;
      if (index >= 0 && index < int64_t(samples.size())) {
        value = samples[size_t(index)];
        if (index > 0) value -= 0.97F * samples[size_t(index - 1)];
      }
      real[left + m] = value * tables.window[m];
    }
    float *re = real.data(), *im = imaginary.data();
    // FFT in place (the tables' method needs std::array references).
    for (uint32_t i = 0; i < kFftLength; ++i) {
      const uint32_t j = tables.bitReverse[i];
      if (i < j) {
        std::swap(re[i], re[j]);
        std::swap(im[i], im[j]);
      }
    }
    for (uint32_t length = 2; length <= kFftLength; length <<= 1) {
      const uint32_t step = kFftLength / length;
      const uint32_t half = length / 2;
      for (uint32_t start = 0; start < kFftLength; start += length) {
        for (uint32_t j = 0; j < half; ++j) {
          const float wr = tables.rootsReal[j * step];
          const float wi = tables.rootsImaginary[j * step];
          const uint32_t a = start + j, b = a + half;
          const float tr = re[b] * wr - im[b] * wi;
          const float ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr;
          im[b] = im[a] - ti;
          re[a] += tr;
          im[a] += ti;
        }
      }
    }
    std::array<float, kBins> power{};
    for (uint32_t k = 0; k < kBins; ++k)
      power[k] = real[k] * real[k] + imaginary[k] * imaginary[k];
    for (uint32_t m = 0; m < kMelBins; ++m) {
      const float *filter = &tables.melFilters[m * kBins];
      float sum = 0.0F;
      for (uint32_t k = 0; k < kBins; ++k) sum += filter[k] * power[k];
      raw[size_t(t) * kMelBins + m] = std::log(sum + 5.9604644775390625e-8F);
    }
  }
  // Per-mel normalization over the valid frames (unbiased variance).
  std::vector<uint16_t> output(size_t(frames) * kMelBins);
  const double denominator = frames > 1 ? double(frames - 1) : 1.0;
  for (uint32_t m = 0; m < kMelBins; ++m) {
    double sum = 0.0;
    for (uint32_t t = 0; t < frames; ++t) sum += raw[size_t(t) * kMelBins + m];
    const double mean = sum / double(frames);
    double squares = 0.0;
    for (uint32_t t = 0; t < frames; ++t) {
      const double diff = double(raw[size_t(t) * kMelBins + m]) - mean;
      squares += diff * diff;
    }
    const double stdDev = std::sqrt(squares / denominator);
    for (uint32_t t = 0; t < frames; ++t) {
      const double value =
          (double(raw[size_t(t) * kMelBins + m]) - mean) / (stdDev + 1e-5);
      output[size_t(t) * kMelBins + m] = bfloatBits(static_cast<float>(value));
    }
  }
  return output;
}

// ---------------------------------------------------------------------------
// Tokenizer (tokenizer.json: added tokens, SentencePiece Byte Fallback)

void replaceAll(std::string &text, std::string_view from, std::string_view to) {
  size_t position = 0;
  while ((position = text.find(from, position)) != std::string::npos) {
    text.replace(position, from.size(), to);
    position += to.size();
  }
}

bool byteToken(std::string_view token, uint8_t *value) {
  if (token.size() != 6 || token.substr(0, 3) != "<0x" || token[5] != '>')
    return false;
  auto hex = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  const int high = hex(token[3]), low = hex(token[4]);
  if (high < 0 || low < 0) return false;
  *value = static_cast<uint8_t>((high << 4) | low);
  return true;
}

struct TokenizerData final {
  std::vector<std::string> idToToken;
  std::unordered_map<std::string, uint32_t> tokenToId;
  std::unordered_set<uint32_t> special;
};

TokenizerData loadTokenizer(const std::filesystem::path &path,
                            uint32_t vocabSize) {
  @autoreleasepool {
    NSDictionary *root = readJSONObject(path, "tokenizer");
    NSDictionary *model = requireDictionary(root, @"model", "tokenizer model");
    NSDictionary *vocab = requireDictionary(model, @"vocab", "tokenizer vocab");
    TokenizerData data;
    data.idToToken.resize(vocabSize);
    for (id key in vocab) {
      if (![key isKindOfClass:[NSString class]]) continue;
      id value = vocab[key];
      if (![value isKindOfClass:[NSNumber class]]) continue;
      const double number = [value doubleValue];
      if (number < 0 || number >= double(vocabSize) || std::floor(number) != number)
        continue;
      const uint32_t tokenId = static_cast<uint32_t>(number);
      const std::string text = [key UTF8String];
      data.idToToken[tokenId] = text;
      data.tokenToId.emplace(text, tokenId);
    }
    id added = root[@"added_tokens"];
    if ([added isKindOfClass:[NSArray class]]) {
      for (id item in added) {
        if (![item isKindOfClass:[NSDictionary class]]) continue;
        id content = item[@"content"];
        id identifier = item[@"id"];
        if (![content isKindOfClass:[NSString class]] ||
            ![identifier isKindOfClass:[NSNumber class]])
          continue;
        const double number = [identifier doubleValue];
        if (number < 0 || number >= double(vocabSize) || std::floor(number) != number)
          continue;
        const uint32_t tokenId = static_cast<uint32_t>(number);
        const std::string text = [content UTF8String];
        data.idToToken[tokenId] = text;
        data.tokenToId[text] = tokenId;
        id specialValue = item[@"special"];
        if ([specialValue isKindOfClass:[NSNumber class]] &&
            CFGetTypeID((__bridge CFTypeRef)specialValue) == CFBooleanGetTypeID() &&
            [specialValue boolValue])
          data.special.insert(tokenId);
      }
    }
    return data;
  }
}

// ---------------------------------------------------------------------------
// Loaded model

struct Projection final {
  metal::MetalBuffer weight;
  metal::MetalBuffer bias;
};

struct EncoderLayer final {
  Projection ff1Gate, ff1Up, ff1Down;
  Projection ff2Gate, ff2Up, ff2Down;
  Projection q, k, v, o;
  Projection conv1, conv2;
  metal::MetalBuffer convDepthwise, convDepthwiseBias;
  metal::MetalBuffer bnWeight, bnBias, bnMean, bnVariance;
  metal::MetalBuffer qNorm, kNorm;
  metal::MetalBuffer normFF1, normSelf, normConv, normFF2;
};

struct DecoderLayer final {
  Projection selfQ, selfK, selfV, selfO;
  Projection crossQ, crossK, crossV, crossO;
  Projection ffnGate, ffnUp, ffnDown;
  metal::MetalBuffer selfQNorm, selfKNorm;
  metal::MetalBuffer crossQNorm, crossKNorm;
  metal::MetalBuffer selfNorm, crossNorm, ffnNorm;
};

struct AlignmentBlockWeights final {
  metal::MetalBuffer normWeight, normBias;
  metal::MetalBuffer convWeight, convBias;
  metal::MetalBuffer pwWeight, pwBias;
};

struct AlignmentWeights final {
  metal::MetalBuffer ctcWeight, ctcBias;
  metal::MetalBuffer encoderProjectionWeight, encoderProjectionBias;
  metal::MetalBuffer subframeEmbeddings;
  metal::MetalBuffer melProjectionWeight, melProjectionBias;
  std::vector<AlignmentBlockWeights> blocks;
  metal::MetalBuffer classifierWeight, classifierBias;
};

struct PreparedWeights final {
  metal::MetalBuffer zeroBias;
  // Encoder subsampler.
  metal::MetalBuffer conv0Weight, conv0Bias;
  metal::MetalBuffer conv2Weight, conv2Bias;
  metal::MetalBuffer conv3Weight, conv3Bias;
  metal::MetalBuffer conv5Weight, conv5Bias;
  metal::MetalBuffer conv6Weight, conv6Bias;
  Projection preOut;
  metal::MetalBuffer finalNorm;
  std::vector<EncoderLayer> encoderLayers;
  // Decoder.
  metal::MetalBuffer tokenEmbedding;
  Projection bridge;
  metal::MetalBuffer decoderFinalNorm;
  std::vector<DecoderLayer> decoderLayers;
  AlignmentWeights alignment;
};

// Buffers and views allocated once for the largest 35-second chunk.
struct Workspace final {
  metal::MetalBuffer mel;
  metal::MetalBuffer subA, subB, features;
  metal::MetalBuffer encX, encNormed, encDelta;
  metal::MetalBuffer encQ, encK, encV, encAttn;
  metal::MetalBuffer encFFGate, encFFUp, encFFAct;
  metal::MetalBuffer encConv1, encConvGlu, encConvDw;
  metal::MetalBuffer encFinal, projected;
  metal::MetalBuffer encFreq, decFreq;
  metal::MetalBuffer decX, decNormed, decQ, decAttn, decDelta;
  metal::MetalBuffer decGate, decUp, decAct, decFinal;
  metal::MetalBuffer logits;
  metal::MetalBuffer tokenIds;
  // Per-decoder-layer KV caches.
  std::vector<metal::MetalBuffer> crossKeys, crossValues;
  std::vector<metal::MetalBuffer> selfKeys, selfValues;
  // Alignment heads.
  metal::MetalBuffer encCtcSnapshot, encBoundarySnapshot;
  metal::MetalBuffer ctcLogProbs;
  metal::MetalBuffer boundaryEncoderProjection, boundaryMelProjection;
  metal::MetalBuffer boundaryInput, boundaryNormed, boundaryConv, boundaryPointwise;
  metal::MetalBuffer boundaryStats, boundaryLogits;
};

constexpr uint32_t kMaxEncoderRows = 512;
constexpr uint32_t kDecoderMaxTokens = 512;
constexpr uint32_t kDecoderBufferRows = 64;

} // namespace

struct CohereAsr::Impl final {
  metal::MetalBackend backend;
  CohereAsrConfig config;
  std::unique_ptr<SafetensorsCheckpoint> checkpoint;
  std::map<std::string, metal::MetalBuffer, std::less<>> weights;
  PreparedWeights prepared;
  Workspace workspace;
  TokenizerData tokenizer;
  uint32_t wordStartId = 0;
  uint32_t startOfContextId = 0;
  uint32_t startOfTranscriptId = 0;
  uint32_t pncId = 0;
  uint32_t verbatimId = 0;
  uint32_t cleanId = 0;
  uint32_t unknownLanguageId = 0;
  std::unordered_map<std::string, uint32_t> languageIds;

  Impl(const std::filesystem::path &modelRoot,
       const std::filesystem::path &metallibPath)
      : backend(metallibPath) {
    @autoreleasepool {
      NSDictionary *raw = readJSONObject(modelRoot / "config.json", "config");
      config = parseConfig(raw);
    }
    tokenizer = loadTokenizer(modelRoot / "tokenizer" / "tokenizer.json",
                              config.vocabSize);
    auto requireToken = [&](const char *token) -> uint32_t {
      auto found = tokenizer.tokenToId.find(token);
      if (found == tokenizer.tokenToId.end())
        throw std::runtime_error(std::string("tokenizer lacks token ") + token);
      return found->second;
    };
    wordStartId = requireToken("\xE2\x96\x81");
    if (wordStartId != config.decoderStartTokenId)
      throw std::runtime_error("tokenizer's word-start token does not match decoder_start_token_id");
    startOfContextId = requireToken("<|startofcontext|>");
    startOfTranscriptId = requireToken("<|startoftranscript|>");
    pncId = requireToken("<|pnc|>");
    verbatimId = requireToken("<|verbatim|>");
    cleanId = requireToken("<|clean|>");
    unknownLanguageId = requireToken("<|unklang|>");
    for (const char *language :
         {"ar", "de", "el", "en", "es", "fr", "it", "ja",
          "ko", "nl", "pl", "pt", "vi", "zh"}) {
      const std::string token = std::string("<|") + language + "|>";
      languageIds.emplace(language, requireToken(token.c_str()));
    }
    loadWeights(modelRoot);
    allocateWorkspace();
  }

  metal::MetalBuffer allocate(uint64_t bytes, std::string_view label,
                              bool zero = true) {
    metal::MetalBuffer buffer =
        backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    if (!buffer || !buffer.contents())
      throw std::runtime_error("cannot allocate " + std::string(label));
    if (zero) std::memset(buffer.contents(), 0, size_t(buffer.sizeBytes()));
    return buffer;
  }

  metal::MetalBuffer allocateElements(uint64_t elements, std::string_view label) {
    return allocate(elements * 2, label);
  }

  // Loads an MLX affine checkpoint into the release layout's buffers: its
  // linear and embedding modules dequantized to BF16, its unquantized tensors
  // converted to BF16 and transposed where MLX keeps them transposed.
  void loadMlxWeights() {
    const uint32_t bits = config.quantizationBits;
    const uint32_t group = config.quantizationGroupSize;
    const uint64_t E = config.encoderHidden, I = config.encoderIntermediate;
    const uint64_t D = config.encoderHeadDim, C = config.subsamplingChannels;
    const uint64_t K = config.convKernel;
    const uint64_t flatten =
        C * (config.melBins / config.subsamplingFactor);
    const uint64_t Dh = config.decoderHidden, Di = config.decoderIntermediate;
    const uint64_t Hd = config.decoderHeadDim, V = config.vocabSize;
    const uint64_t Kv = uint64_t(config.decoderKvHeads) * Hd;
    const uint64_t H = config.alignmentHidden, Cv = config.alignmentVocabularySize;
    const uint64_t Ka = config.alignmentKernel, Sf = config.subsamplingFactor;

    auto require = [&](const std::string &name, const char *dtype,
                       const std::vector<uint64_t> &shape) -> const SourceTensor * {
      const SourceTensor *tensor = checkpoint->find(name);
      if (!tensor)
        throw std::runtime_error(
            "safetensors weights this build cannot load: missing source tensor: " + name);
      if (tensor->dtype != dtype || tensor->shape != shape)
        throw std::runtime_error(
            "safetensors weights this build cannot load: source tensor type or shape "
            "does not match: " + name);
      return tensor;
    };
    auto store = [&](const std::string &name, const void *data, size_t bytes) {
      metal::MetalBuffer buffer = allocate(bytes, "asr " + name, false);
      std::memcpy(buffer.contents(), data, bytes);
      if (!weights.emplace(name, std::move(buffer)).second)
        throw std::logic_error("duplicate loaded weight: " + name);
    };
    auto readBf16 = [&](const std::string &name,
                        const std::vector<uint64_t> &shape) {
      const SourceTensor *tensor = require(name, "BF16", shape);
      std::vector<uint16_t> values(size_t(tensor->bytes / 2));
      tensor->read(0, {reinterpret_cast<uint8_t *>(values.data()),
                       size_t(tensor->bytes)});
      return values;
    };
    auto readF32 = [&](const std::string &name,
                       const std::vector<uint64_t> &shape) {
      const SourceTensor *tensor = require(name, "F32", shape);
      std::vector<float> values(size_t(tensor->bytes / 4));
      tensor->read(0, {reinterpret_cast<uint8_t *>(values.data()),
                       size_t(tensor->bytes)});
      return values;
    };
    auto readU32 = [&](const std::string &name,
                       const std::vector<uint64_t> &shape) {
      const SourceTensor *tensor = require(name, "U32", shape);
      std::vector<uint32_t> values(size_t(tensor->bytes / 4));
      tensor->read(0, {reinterpret_cast<uint8_t *>(values.data()),
                       size_t(tensor->bytes)});
      return values;
    };
    auto copyBf16 = [&](const std::string &internal, const std::string &source,
                        const std::vector<uint64_t> &shape) {
      std::vector<uint16_t> values = readBf16(source, shape);
      store(internal, values.data(), values.size() * sizeof(uint16_t));
    };
    auto convertF32 = [&](const std::string &internal, const std::string &source,
                          const std::vector<uint64_t> &shape) {
      std::vector<float> values = readF32(source, shape);
      std::vector<uint16_t> out(values.size());
      for (size_t i = 0; i < values.size(); ++i)
        out[i] = bfloatBits(values[i]);
      store(internal, out.data(), out.size() * sizeof(uint16_t));
    };
    // MLX Conv1d/Conv2d weights are [out][kernel...][in]; the release
    // kernels read [out][in][kernel...] for a 3-D convolutional weight whose
    // kernel and input dimensions are both past one.
    auto convertF32Transposed = [&](const std::string &internal,
                                    const std::string &source, uint64_t outSize,
                                    uint64_t kernelSize, uint64_t inSize) {
      std::vector<float> values =
          readF32(source, {outSize, kernelSize, inSize});
      std::vector<uint16_t> out(values.size());
      for (uint64_t o = 0; o < outSize; ++o)
        for (uint64_t k = 0; k < kernelSize; ++k)
          for (uint64_t i = 0; i < inSize; ++i)
            out[(o * inSize + i) * kernelSize + k] =
                bfloatBits(values[(o * kernelSize + k) * inSize + i]);
      store(internal, out.data(), out.size() * sizeof(uint16_t));
    };
    auto dequantize = [&](const std::string &internal,
                          const std::string &module, uint64_t rows,
                          uint64_t columns) {
      const std::vector<uint32_t> codes =
          readU32(module + ".weight", {rows, columns * bits / 32});
      const std::vector<uint16_t> scales =
          readBf16(module + ".scales", {rows, columns / group});
      const std::vector<uint16_t> biases =
          readBf16(module + ".biases", {rows, columns / group});
      const uint64_t groups = columns / group;
      const uint64_t rowBytes = columns * bits / 8;
      std::vector<uint16_t> out(rows * columns);
      for (uint64_t row = 0; row < rows; ++row) {
        const uint8_t *source =
            reinterpret_cast<const uint8_t *>(codes.data()) +
            row * (columns * bits / 32) * 4;
        const uint16_t *rowScales = scales.data() + row * groups;
        const uint16_t *rowBiases = biases.data() + row * groups;
        uint16_t *destination = out.data() + row * columns;
        if (bits == 8) {
          for (uint64_t g = 0; g < groups; ++g) {
            const float scale = bfloatValue(rowScales[g]);
            const float bias = bfloatValue(rowBiases[g]);
            const uint8_t *codesGroup = source + g * group;
            for (uint64_t j = 0; j < group; ++j)
              destination[g * group + j] =
                  bfloatBits(scale * float(codesGroup[j]) + bias);
          }
        } else if (bits == 4) {
          for (uint64_t g = 0; g < groups; ++g) {
            const float scale = bfloatValue(rowScales[g]);
            const float bias = bfloatValue(rowBiases[g]);
            const uint8_t *codesGroup = source + g * (group / 2);
            for (uint64_t j = 0; j < group / 2; ++j) {
              const uint8_t packed = codesGroup[j];
              destination[g * group + 2 * j] =
                  bfloatBits(scale * float(packed & 0x0FU) + bias);
              destination[g * group + 2 * j + 1] =
                  bfloatBits(scale * float(packed >> 4) + bias);
            }
          }
        } else {
          for (uint64_t g = 0; g < groups; ++g) {
            const float scale = bfloatValue(rowScales[g]);
            const float bias = bfloatValue(rowBiases[g]);
            const uint64_t groupBit = g * group * 6;
            for (uint64_t j = 0; j < group; ++j) {
              const uint64_t bit = groupBit + j * 6;
              const uint64_t byte = bit >> 3;
              const uint32_t word =
                  uint32_t(source[byte]) |
                  (byte + 1 < rowBytes ? uint32_t(source[byte + 1]) << 8 : 0U);
              const uint32_t code = (word >> (bit & 7)) & 0x3FU;
              destination[g * group + j] =
                  bfloatBits(scale * float(code) + bias);
            }
          }
        }
      }
      store(internal, out.data(), out.size() * sizeof(uint16_t));
    };

    // Encoder subsampler. Its convolution weights are layout-compatible as
    // stored: 3x3 kernels have one input channel and 1x1 kernels one tap.
    for (const char *index : {"0", "2", "5"}) {
      const std::string internal =
          std::string("encoder.pre_encode.conv.") + index;
      const std::string source =
          std::string("model.encoder.subsampler.layers.") + index;
      copyBf16(internal + ".weight", source + ".weight", {C, 3, 3, 1});
      copyBf16(internal + ".bias", source + ".bias", {C});
    }
    for (const char *index : {"3", "6"}) {
      const std::string internal =
          std::string("encoder.pre_encode.conv.") + index;
      const std::string source =
          std::string("model.encoder.subsampler.layers.") + index;
      copyBf16(internal + ".weight", source + ".weight", {C, 1, 1, C});
      copyBf16(internal + ".bias", source + ".bias", {C});
    }
    dequantize("encoder.pre_encode.out.weight",
               "model.encoder.subsampler.linear", E, flatten);
    copyBf16("encoder.pre_encode.out.bias",
             "model.encoder.subsampler.linear.bias", {E});
    copyBf16("encoder.final_norm.weight", "model.encoder.out_norm.weight",
             {E});

    for (uint32_t l = 0; l < config.encoderLayers; ++l) {
      const std::string ip = "encoder.layers." + std::to_string(l) + ".";
      const std::string mp =
          "model.encoder.layers." + std::to_string(l) + ".";
      for (const char *ff : {"feed_forward1.", "feed_forward2."}) {
        const std::string in = ip + ff, mn = mp + ff;
        dequantize(in + "gate_proj.weight", mn + "gate_proj", I, E);
        copyBf16(in + "gate_proj.bias", mn + "gate_proj.bias", {I});
        dequantize(in + "up_proj.weight", mn + "up_proj", I, E);
        copyBf16(in + "up_proj.bias", mn + "up_proj.bias", {I});
        dequantize(in + "down_proj.weight", mn + "down_proj", E, I);
        copyBf16(in + "down_proj.bias", mn + "down_proj.bias", {E});
      }
      dequantize(ip + "self_attn.linear_q.weight", mp + "self_attn.q_proj",
                 E, E);
      dequantize(ip + "self_attn.linear_k.weight", mp + "self_attn.k_proj",
                 E, E);
      dequantize(ip + "self_attn.linear_v.weight", mp + "self_attn.v_proj",
                 E, E);
      dequantize(ip + "self_attn.linear_out.weight", mp + "self_attn.o_proj",
                 E, E);
      copyBf16(ip + "self_attn.linear_out.bias",
               mp + "self_attn.o_proj.bias", {E});
      copyBf16(ip + "self_attn.q_norm.weight",
               mp + "self_attn.q_norm.weight", {D});
      copyBf16(ip + "self_attn.k_norm.weight",
               mp + "self_attn.k_norm.weight", {D});
      copyBf16(ip + "conv.pointwise_conv1.weight",
               mp + "conv.pointwise_conv1.weight", {2 * E, 1, E});
      copyBf16(ip + "conv.pointwise_conv1.bias",
               mp + "conv.pointwise_conv1.bias", {2 * E});
      copyBf16(ip + "conv.depthwise_conv.weight",
               mp + "conv.depthwise_conv.weight", {E, K, 1});
      copyBf16(ip + "conv.depthwise_conv.bias",
               mp + "conv.depthwise_conv.bias", {E});
      for (const char *norm : {"weight", "bias", "running_mean", "running_var"})
        copyBf16(ip + "conv.batch_norm." + norm,
                 mp + "conv.norm." + norm, {E});
      copyBf16(ip + "conv.pointwise_conv2.weight",
               mp + "conv.pointwise_conv2.weight", {E, 1, E});
      copyBf16(ip + "conv.pointwise_conv2.bias",
               mp + "conv.pointwise_conv2.bias", {E});
      for (const char *norm : {"norm_feed_forward1.weight", "norm_self_att.weight",
                               "norm_conv.weight", "norm_feed_forward2.weight"})
        copyBf16(ip + norm, mp + norm, {E});
    }

    dequantize("transf_decoder._decoder.embedding.token_embedding.weight",
               "model.decoder.embed_tokens", V, Dh);
    dequantize("transf_decoder._decoder.encoder_bridge.weight",
               "model.decoder.proj", Dh, E);
    copyBf16("transf_decoder._decoder.final_norm.weight",
             "model.decoder.norm.weight", {Dh});
    for (uint32_t l = 0; l < config.decoderLayers; ++l) {
      const std::string ip =
          "transf_decoder._decoder.layers." + std::to_string(l) + ".";
      const std::string mp = "model.decoder.layers." + std::to_string(l) + ".";
      copyBf16(ip + "self_norm.weight", mp + "input_layernorm.weight", {Dh});
      copyBf16(ip + "cross_norm.weight", mp + "post_attention_layernorm.weight",
               {Dh});
      copyBf16(ip + "ffn_norm.weight", mp + "final_layernorm.weight", {Dh});
      const std::string selfIn = ip + "self_attention.", selfM = mp + "self_attn.";
      dequantize(selfIn + "q_proj.weight", selfM + "q_proj", Dh, Dh);
      dequantize(selfIn + "k_proj.weight", selfM + "k_proj", Kv, Dh);
      dequantize(selfIn + "v_proj.weight", selfM + "v_proj", Kv, Dh);
      dequantize(selfIn + "o_proj.weight", selfM + "o_proj", Dh, Dh);
      copyBf16(selfIn + "q_norm.weight", selfM + "q_norm.weight", {Hd});
      copyBf16(selfIn + "k_norm.weight", selfM + "k_norm.weight", {Hd});
      const std::string crossIn = ip + "cross_attention.",
                        crossM = mp + "encoder_attn.";
      dequantize(crossIn + "q_proj.weight", crossM + "q_proj", Dh, Dh);
      dequantize(crossIn + "k_proj.weight", crossM + "k_proj", Dh, Dh);
      dequantize(crossIn + "v_proj.weight", crossM + "v_proj", Dh, Dh);
      dequantize(crossIn + "o_proj.weight", crossM + "o_proj", Dh, Dh);
      copyBf16(crossIn + "q_norm.weight", crossM + "q_norm.weight", {Hd});
      copyBf16(crossIn + "k_norm.weight", crossM + "k_norm.weight", {Hd});
      const std::string ffnIn = ip + "ffn.", ffnM = mp + "mlp.";
      dequantize(ffnIn + "gate_proj.weight", ffnM + "gate_proj", Di, Dh);
      dequantize(ffnIn + "up_proj.weight", ffnM + "up_proj", Di, Dh);
      dequantize(ffnIn + "down_proj.weight", ffnM + "down_proj", Dh, Di);
    }

    const std::string ctc =
        "aux_ctc.heads." + std::to_string(config.alignmentWordTimestampLayer) +
        ".net.1.";
    const std::string ctcSource =
        "word_timestamp_head." +
        std::to_string(config.alignmentWordTimestampLayer) + ".";
    convertF32(ctc + "weight", ctcSource + "weight", {Cv, 1, E});
    convertF32(ctc + "bias", ctcSource + "bias", {Cv});
    convertF32("aux_ctc.boundary_head.enc_proj.weight",
               "word_boundary_head.encoder_projection.weight", {H, E});
    convertF32("aux_ctc.boundary_head.enc_proj.bias",
               "word_boundary_head.encoder_projection.bias", {H});
    convertF32("aux_ctc.boundary_head.sub",
               "word_boundary_head.subframe_embeddings", {Sf, H});
    convertF32Transposed("aux_ctc.boundary_head.mel_proj.weight",
                         "word_boundary_head.mel_projection.weight", H, Ka,
                         config.melBins);
    convertF32("aux_ctc.boundary_head.mel_proj.bias",
               "word_boundary_head.mel_projection.bias", {H});
    for (size_t i = 0; i < config.alignmentDilations.size(); ++i) {
      const std::string ib =
          "aux_ctc.boundary_head.blocks." + std::to_string(i) + ".";
      const std::string mb =
          "word_boundary_head.blocks." + std::to_string(i) + ".";
      convertF32(ib + "norm.weight", mb + "norm.weight", {H});
      convertF32(ib + "norm.bias", mb + "norm.bias", {H});
      convertF32Transposed(ib + "conv.weight", mb + "conv.weight", H, Ka, H);
      convertF32(ib + "conv.bias", mb + "conv.bias", {H});
      convertF32(ib + "pw.weight", mb + "pointwise_conv.weight", {H, 1, H});
      convertF32(ib + "pw.bias", mb + "pointwise_conv.bias", {H});
    }
    convertF32("aux_ctc.boundary_head.out.weight",
               "word_boundary_head.classifier.weight", {2, 1, H});
    convertF32("aux_ctc.boundary_head.out.bias",
               "word_boundary_head.classifier.bias", {2});
  }

  void loadWeights(const std::filesystem::path &modelRoot) {
    checkpoint = std::make_unique<SafetensorsCheckpoint>(modelRoot / "target");
    const std::vector<CohereAsrTensorSpec> specs = tensorSpecs(config);
    for (const CohereAsrTensorSpec &spec : specs) {
      const SourceTensor *tensor = checkpoint->find(spec.name);
      if (!tensor)
        throw std::runtime_error("safetensors weights this build cannot load: "
                                 "missing source tensor: " + spec.name);
      if (spec.dtype && tensor->dtype != spec.dtype)
        throw std::runtime_error("safetensors weights this build cannot load: "
                                 "source tensor type or shape does not match: " +
                                 spec.name);
      if (tensor->shape != spec.shape)
        throw std::runtime_error("safetensors weights this build cannot load: "
                                 "source tensor type or shape does not match: " +
                                 spec.name);
      if (!config.mlxLayout) {
        metal::MetalBuffer buffer =
            allocate(tensor->bytes, "asr " + spec.name, false);
        tensor->read(0, {static_cast<uint8_t *>(buffer.contents()),
                         size_t(tensor->bytes)});
        weights.emplace(spec.name, std::move(buffer));
      }
    }
    if (config.mlxLayout) loadMlxWeights();
    checkpoint.reset();

    auto weight = [&](const std::string &name) -> metal::MetalBuffer {
      auto found = weights.find(name);
      if (found == weights.end())
        throw std::logic_error("missing loaded weight: " + name);
      return found->second;
    };
    prepared.zeroBias = allocateElements(config.vocabSize, "asr zero bias");
    auto projection = [&](const std::string &prefix, bool hasBias) {
      Projection p;
      p.weight = weight(prefix + ".weight");
      p.bias = hasBias ? weight(prefix + ".bias") : prepared.zeroBias;
      return p;
    };
    prepared.conv0Weight = weight("encoder.pre_encode.conv.0.weight");
    prepared.conv0Bias = weight("encoder.pre_encode.conv.0.bias");
    prepared.conv2Weight = weight("encoder.pre_encode.conv.2.weight");
    prepared.conv2Bias = weight("encoder.pre_encode.conv.2.bias");
    prepared.conv3Weight = weight("encoder.pre_encode.conv.3.weight");
    prepared.conv3Bias = weight("encoder.pre_encode.conv.3.bias");
    prepared.conv5Weight = weight("encoder.pre_encode.conv.5.weight");
    prepared.conv5Bias = weight("encoder.pre_encode.conv.5.bias");
    prepared.conv6Weight = weight("encoder.pre_encode.conv.6.weight");
    prepared.conv6Bias = weight("encoder.pre_encode.conv.6.bias");
    prepared.preOut = projection("encoder.pre_encode.out", true);
    prepared.finalNorm = weight("encoder.final_norm.weight");
    prepared.encoderLayers.resize(config.encoderLayers);
    for (uint32_t l = 0; l < config.encoderLayers; ++l) {
      const std::string p = "encoder.layers." + std::to_string(l) + ".";
      EncoderLayer &layer = prepared.encoderLayers[l];
      layer.ff1Gate = projection(p + "feed_forward1.gate_proj", true);
      layer.ff1Up = projection(p + "feed_forward1.up_proj", true);
      layer.ff1Down = projection(p + "feed_forward1.down_proj", true);
      layer.ff2Gate = projection(p + "feed_forward2.gate_proj", true);
      layer.ff2Up = projection(p + "feed_forward2.up_proj", true);
      layer.ff2Down = projection(p + "feed_forward2.down_proj", true);
      layer.q = projection(p + "self_attn.linear_q", false);
      layer.k = projection(p + "self_attn.linear_k", false);
      layer.v = projection(p + "self_attn.linear_v", false);
      layer.o = projection(p + "self_attn.linear_out", true);
      layer.qNorm = weight(p + "self_attn.q_norm.weight");
      layer.kNorm = weight(p + "self_attn.k_norm.weight");
      layer.conv1 = projection(p + "conv.pointwise_conv1", true);
      layer.conv2 = projection(p + "conv.pointwise_conv2", true);
      layer.convDepthwise = weight(p + "conv.depthwise_conv.weight");
      layer.convDepthwiseBias = weight(p + "conv.depthwise_conv.bias");
      layer.bnWeight = weight(p + "conv.batch_norm.weight");
      layer.bnBias = weight(p + "conv.batch_norm.bias");
      layer.bnMean = weight(p + "conv.batch_norm.running_mean");
      layer.bnVariance = weight(p + "conv.batch_norm.running_var");
      layer.normFF1 = weight(p + "norm_feed_forward1.weight");
      layer.normSelf = weight(p + "norm_self_att.weight");
      layer.normConv = weight(p + "norm_conv.weight");
      layer.normFF2 = weight(p + "norm_feed_forward2.weight");
    }
    prepared.tokenEmbedding =
        weight("transf_decoder._decoder.embedding.token_embedding.weight");
    prepared.bridge = projection("transf_decoder._decoder.encoder_bridge", false);
    prepared.decoderFinalNorm = weight("transf_decoder._decoder.final_norm.weight");
    prepared.decoderLayers.resize(config.decoderLayers);
    for (uint32_t l = 0; l < config.decoderLayers; ++l) {
      const std::string p = "transf_decoder._decoder.layers." + std::to_string(l) + ".";
      DecoderLayer &layer = prepared.decoderLayers[l];
      layer.selfNorm = weight(p + "self_norm.weight");
      layer.crossNorm = weight(p + "cross_norm.weight");
      layer.ffnNorm = weight(p + "ffn_norm.weight");
      layer.selfQ = projection(p + "self_attention.q_proj", false);
      layer.selfK = projection(p + "self_attention.k_proj", false);
      layer.selfV = projection(p + "self_attention.v_proj", false);
      layer.selfO = projection(p + "self_attention.o_proj", false);
      layer.selfQNorm = weight(p + "self_attention.q_norm.weight");
      layer.selfKNorm = weight(p + "self_attention.k_norm.weight");
      layer.crossQ = projection(p + "cross_attention.q_proj", false);
      layer.crossK = projection(p + "cross_attention.k_proj", false);
      layer.crossV = projection(p + "cross_attention.v_proj", false);
      layer.crossO = projection(p + "cross_attention.o_proj", false);
      layer.crossQNorm = weight(p + "cross_attention.q_norm.weight");
      layer.crossKNorm = weight(p + "cross_attention.k_norm.weight");
      layer.ffnGate = projection(p + "ffn.gate_proj", false);
      layer.ffnUp = projection(p + "ffn.up_proj", false);
      layer.ffnDown = projection(p + "ffn.down_proj", false);
    }
    const std::string ctc =
        "aux_ctc.heads." + std::to_string(config.alignmentWordTimestampLayer) +
        ".net.1.";
    prepared.alignment.ctcWeight = weight(ctc + "weight");
    prepared.alignment.ctcBias = weight(ctc + "bias");
    prepared.alignment.encoderProjectionWeight =
        weight("aux_ctc.boundary_head.enc_proj.weight");
    prepared.alignment.encoderProjectionBias =
        weight("aux_ctc.boundary_head.enc_proj.bias");
    prepared.alignment.subframeEmbeddings = weight("aux_ctc.boundary_head.sub");
    prepared.alignment.melProjectionWeight =
        weight("aux_ctc.boundary_head.mel_proj.weight");
    prepared.alignment.melProjectionBias =
        weight("aux_ctc.boundary_head.mel_proj.bias");
    prepared.alignment.blocks.resize(config.alignmentDilations.size());
    for (size_t i = 0; i < config.alignmentDilations.size(); ++i) {
      const std::string b =
          "aux_ctc.boundary_head.blocks." + std::to_string(i) + ".";
      AlignmentBlockWeights &block = prepared.alignment.blocks[i];
      block.normWeight = weight(b + "norm.weight");
      block.normBias = weight(b + "norm.bias");
      block.convWeight = weight(b + "conv.weight");
      block.convBias = weight(b + "conv.bias");
      block.pwWeight = weight(b + "pw.weight");
      block.pwBias = weight(b + "pw.bias");
    }
    prepared.alignment.classifierWeight = weight("aux_ctc.boundary_head.out.weight");
    prepared.alignment.classifierBias = weight("aux_ctc.boundary_head.out.bias");
    weights.clear();
  }

  std::vector<float> ropeFrequencies(uint32_t headDim, double theta) const {
    std::vector<float> frequencies(headDim / 2);
    for (uint32_t i = 0; i < headDim / 2; ++i) {
      const double exponent = double(2 * i) / double(headDim);
      frequencies[i] = static_cast<float>(1.0 / std::pow(theta, exponent));
    }
    return frequencies;
  }

  metal::MetalBuffer uploadFrequencies(const std::vector<float> &frequencies,
                                       std::string_view label) {
    metal::MetalBuffer buffer =
        allocate(frequencies.size() * sizeof(float), label, false);
    std::memcpy(buffer.contents(), frequencies.data(),
                frequencies.size() * sizeof(float));
    return buffer;
  }

  void allocateWorkspace() {
    const uint32_t E = config.encoderHidden, I = config.encoderIntermediate;
    const uint32_t Dh = config.decoderHidden, Di = config.decoderIntermediate;
    const uint32_t V = config.vocabSize;
    const uint32_t Kv = config.decoderKvHeads * config.decoderHeadDim;
    const uint64_t outWidth = config.melBins / config.subsamplingFactor;
    const uint64_t flatten = uint64_t(config.subsamplingChannels) * outWidth;
    const uint64_t h0 = (kMaxFrames + 1) / 2;
    const uint64_t w0 = config.melBins / 2;
    const uint64_t subElements =
        std::max(h0 * w0 * config.subsamplingChannels,
                 uint64_t(kMaxFrames) * config.melBins);
    Workspace &w = workspace;
    w.mel = allocateElements(uint64_t(kMaxFrames) * config.melBins, "asr mel");
    w.subA = allocateElements(subElements, "asr subsampler A");
    w.subB = allocateElements(subElements, "asr subsampler B");
    w.features = allocateElements(uint64_t(kMaxEncoderRows) * flatten, "asr features");
    w.encX = allocateElements(uint64_t(kMaxEncoderRows) * E, "asr encoder x");
    w.encNormed = allocateElements(uint64_t(kMaxEncoderRows) * E, "asr encoder normed");
    w.encDelta = allocateElements(uint64_t(kMaxEncoderRows) * E, "asr encoder delta");
    w.encQ = allocateElements(uint64_t(kMaxEncoderRows) * E, "asr encoder q");
    w.encK = allocateElements(uint64_t(kMaxEncoderRows) * E, "asr encoder k");
    w.encV = allocateElements(uint64_t(kMaxEncoderRows) * E, "asr encoder v");
    w.encAttn = allocateElements(uint64_t(kMaxEncoderRows) * E, "asr encoder attn");
    w.encFFGate = allocateElements(uint64_t(kMaxEncoderRows) * I, "asr encoder gate");
    w.encFFUp = allocateElements(uint64_t(kMaxEncoderRows) * I, "asr encoder up");
    w.encFFAct = allocateElements(uint64_t(kMaxEncoderRows) * I, "asr encoder act");
    w.encConv1 = allocateElements(uint64_t(kMaxEncoderRows) * 2 * E, "asr encoder conv1");
    w.encConvGlu = allocateElements(uint64_t(kMaxEncoderRows) * E, "asr encoder glu");
    w.encConvDw = allocateElements(uint64_t(kMaxEncoderRows) * E, "asr encoder conv dw");
    w.encFinal = allocateElements(uint64_t(kMaxEncoderRows) * E, "asr encoder final");
    w.projected = allocateElements(uint64_t(kMaxEncoderRows) * Dh, "asr projected");
    w.encFreq = uploadFrequencies(ropeFrequencies(config.encoderHeadDim, config.encoderRopeTheta),
                                  "asr encoder rope");
    w.decFreq = uploadFrequencies(ropeFrequencies(config.decoderHeadDim, config.decoderRopeTheta),
                                  "asr decoder rope");
    w.decX = allocateElements(uint64_t(kDecoderBufferRows) * Dh, "asr decoder x");
    w.decNormed = allocateElements(uint64_t(kDecoderBufferRows) * Dh, "asr decoder normed");
    w.decQ = allocateElements(uint64_t(kDecoderBufferRows) * Dh, "asr decoder q");
    w.decAttn = allocateElements(uint64_t(kDecoderBufferRows) * Dh, "asr decoder attn");
    w.decDelta = allocateElements(uint64_t(kDecoderBufferRows) * Dh, "asr decoder delta");
    w.decGate = allocateElements(uint64_t(kDecoderBufferRows) * Di, "asr decoder gate");
    w.decUp = allocateElements(uint64_t(kDecoderBufferRows) * Di, "asr decoder up");
    w.decAct = allocateElements(uint64_t(kDecoderBufferRows) * Di, "asr decoder act");
    w.decFinal = allocateElements(uint64_t(kDecoderBufferRows) * Dh, "asr decoder final");
    w.logits = allocateElements(uint64_t(kDecoderBufferRows) * V, "asr logits");
    w.tokenIds = allocate(uint64_t(kDecoderBufferRows) * sizeof(uint32_t), "asr tokens");
    w.crossKeys.resize(config.decoderLayers);
    w.crossValues.resize(config.decoderLayers);
    w.selfKeys.resize(config.decoderLayers);
    w.selfValues.resize(config.decoderLayers);
    for (uint32_t l = 0; l < config.decoderLayers; ++l) {
      w.crossKeys[l] =
          allocateElements(uint64_t(kMaxEncoderRows) * Dh, "asr cross keys");
      w.crossValues[l] =
          allocateElements(uint64_t(kMaxEncoderRows) * Dh, "asr cross values");
      w.selfKeys[l] =
          allocateElements(uint64_t(kDecoderMaxTokens) * Kv, "asr self keys");
      w.selfValues[l] =
          allocateElements(uint64_t(kDecoderMaxTokens) * Kv, "asr self values");
    }
    auto allocateFloats = [&](uint64_t elements, std::string_view label) {
      return allocate(elements * sizeof(float), label);
    };
    const uint64_t alignHidden = config.alignmentHidden;
    const uint64_t alignClasses = config.alignmentVocabularySize;
    const uint64_t maxFrames = kMaxFrames;
    w.encCtcSnapshot =
        allocateElements(uint64_t(kMaxEncoderRows) * E, "asr ctc hidden");
    w.encBoundarySnapshot =
        allocateElements(uint64_t(kMaxEncoderRows) * E, "asr boundary hidden");
    w.ctcLogProbs =
        allocateFloats(uint64_t(kMaxEncoderRows) * alignClasses, "asr ctc log probs");
    w.boundaryEncoderProjection =
        allocateFloats(uint64_t(kMaxEncoderRows) * alignHidden, "asr boundary encoder");
    w.boundaryMelProjection =
        allocateFloats(maxFrames * alignHidden, "asr boundary mel");
    w.boundaryInput = allocateFloats(maxFrames * alignHidden, "asr boundary input");
    w.boundaryNormed =
        allocateFloats(maxFrames * alignHidden, "asr boundary normed");
    w.boundaryConv = allocateFloats(maxFrames * alignHidden, "asr boundary conv");
    w.boundaryPointwise =
        allocateFloats(maxFrames * alignHidden, "asr boundary pointwise");
    w.boundaryStats = allocateFloats(2, "asr boundary stats");
    w.boundaryLogits = allocateFloats(maxFrames * 2, "asr boundary logits");
  }

  // Alignment heads: CTC head on the saved word-timestamp layer, and the
  // word boundary head's projector, dilated convolution blocks and classifier.
  void addAlignmentHeads(metal::CommandGraph &graph, uint32_t rows, uint32_t frames) {
    const uint32_t E = config.encoderHidden, H = config.alignmentHidden;
    const uint32_t classes = config.alignmentVocabularySize;
    const size_t count = size_t(frames) * H;
    AlignmentWeights &alignment = prepared.alignment;
    ops::asr::addLinearBf16ToF32(graph, workspace.encCtcSnapshot,
                                 alignment.ctcWeight, alignment.ctcBias,
                                 workspace.ctcLogProbs, rows, E, classes);
    ops::asr::addLogSoftmax(graph, workspace.ctcLogProbs, rows, classes);
    ops::asr::addLinearBf16ToF32(graph, workspace.encBoundarySnapshot,
                                 alignment.encoderProjectionWeight,
                                 alignment.encoderProjectionBias,
                                 workspace.boundaryEncoderProjection, rows, E, H);
    ops::asr::addMelProjection(graph, workspace.mel, alignment.melProjectionWeight,
                               alignment.melProjectionBias,
                               workspace.boundaryMelProjection, frames, config.melBins,
                               H, config.alignmentKernel);
    ops::asr::addBoundaryProject(graph, workspace.boundaryEncoderProjection,
                                 alignment.subframeEmbeddings,
                                 workspace.boundaryMelProjection,
                                 workspace.boundaryInput, frames, H,
                                 config.subsamplingFactor);
    for (size_t i = 0; i < alignment.blocks.size(); ++i) {
      const AlignmentBlockWeights &block = alignment.blocks[i];
      ops::asr::addGroupNormStats(graph, workspace.boundaryInput,
                                  workspace.boundaryStats, count, H, 1e-5F);
      ops::asr::addGroupNormApply(graph, workspace.boundaryInput, block.normWeight,
                                  block.normBias, workspace.boundaryStats,
                                  workspace.boundaryNormed, count, H, 1e-5F);
      ops::asr::addDilatedConv1d(graph, workspace.boundaryNormed, block.convWeight,
                                 block.convBias, workspace.boundaryConv, frames, H,
                                 config.alignmentKernel, config.alignmentDilations[i]);
      ops::asr::addGeluInplace(graph, workspace.boundaryConv, count);
      ops::asr::addPointwise(graph, workspace.boundaryConv, block.pwWeight,
                             block.pwBias, workspace.boundaryPointwise, frames, H, H);
      ops::asr::addAddF32Inplace(graph, workspace.boundaryInput,
                                 workspace.boundaryPointwise, count);
    }
    ops::asr::addPointwise(graph, workspace.boundaryInput,
                           alignment.classifierWeight, alignment.classifierBias,
                           workspace.boundaryLogits, frames, H, 2);
  }

  // ------------------------------------------------------------------
  // Graph helpers

  void run(metal::CommandGraph &graph) {
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  }

  void addDense(metal::CommandGraph &graph, const ops::DenseLinear &dense,
                const Projection &projection, uint32_t outputSize,
                uint32_t inputSize, const metal::MetalBuffer &input,
                const metal::MetalBuffer &output, uint32_t rows) {
    const ops::DenseWeights weights{projection.weight, projection.bias};
    dense.add(graph, weights, outputSize, inputSize, input, output, rows,
              ops::DenseEpilogue::None);
  }

  void addEncoderLayer(metal::CommandGraph &graph, const ops::DenseLinear &dense,
                       const EncoderLayer &layer, uint32_t rows) {
    const uint32_t E = config.encoderHidden, I = config.encoderIntermediate;
    const uint32_t D = config.encoderHeadDim, heads = config.encoderHeads;
    const float eps = config.encoderRmsNormEps;
    Workspace &w = workspace;
    auto &x = w.encX;
    auto &normed = w.encNormed;
    auto &delta = w.encDelta;
    const uint32_t count = rows * E;
    // Feed-forward 1 (macaron half-step).
    ops::asr::addRmsNorm(graph, x, layer.normFF1, normed, rows, E, eps);
    addDense(graph, dense, layer.ff1Gate, I, E, normed, w.encFFGate, rows);
    addDense(graph, dense, layer.ff1Up, I, E, normed, w.encFFUp, rows);
    ops::asr::addSwiglu(graph, w.encFFGate, w.encFFUp, w.encFFAct, rows * I);
    addDense(graph, dense, layer.ff1Down, E, I, w.encFFAct, delta, rows);
    ops::asr::addAddScaled(graph, x, delta, count, config.residualScale);
    // Self-attention (bidirectional, per-head QK RMSNorm before RoPE).
    ops::asr::addRmsNorm(graph, x, layer.normSelf, normed, rows, E, eps);
    addDense(graph, dense, layer.q, E, E, normed, w.encQ, rows);
    addDense(graph, dense, layer.k, E, E, normed, w.encK, rows);
    addDense(graph, dense, layer.v, E, E, normed, w.encV, rows);
    ops::asr::addHeadNorm(graph, w.encQ, layer.qNorm, rows, heads, D, 0, eps, &w.encFreq);
    ops::asr::addHeadNorm(graph, w.encK, layer.kNorm, rows, heads, D, 0, eps, &w.encFreq);
    const ops::DenseAttentionTensors attention{
        {w.encQ, D, E}, {w.encK, D, E}, {w.encV, D, E}, {w.encAttn, D, E}};
    ops::DenseAttention(backend.capabilities()).add(graph, attention, heads, D, rows,
                             1.0F / std::sqrt(float(D)));
    addDense(graph, dense, layer.o, E, E, w.encAttn, delta, rows);
    ops::asr::addAddScaled(graph, x, delta, count, 1.0F);
    // Convolution module: pointwise, GLU, depthwise + batch norm, pointwise.
    ops::asr::addRmsNorm(graph, x, layer.normConv, normed, rows, E, eps);
    addDense(graph, dense, layer.conv1, 2 * E, E, normed, w.encConv1, rows);
    ops::asr::addGlu(graph, w.encConv1, w.encConvGlu, rows, E);
    ops::asr::addDepthwiseConv(graph, w.encConvGlu, layer.convDepthwise,
                               layer.convDepthwiseBias, layer.bnWeight,
                               layer.bnBias, layer.bnMean, layer.bnVariance,
                               w.encConvDw, rows, E, config.convKernel, 1e-5F);
    addDense(graph, dense, layer.conv2, E, E, w.encConvDw, delta, rows);
    ops::asr::addAddScaled(graph, x, delta, count, 1.0F);
    // Feed-forward 2.
    ops::asr::addRmsNorm(graph, x, layer.normFF2, normed, rows, E, eps);
    addDense(graph, dense, layer.ff2Gate, I, E, normed, w.encFFGate, rows);
    addDense(graph, dense, layer.ff2Up, I, E, normed, w.encFFUp, rows);
    ops::asr::addSwiglu(graph, w.encFFGate, w.encFFUp, w.encFFAct, rows * I);
    addDense(graph, dense, layer.ff2Down, E, I, w.encFFAct, delta, rows);
    ops::asr::addAddScaled(graph, x, delta, count, config.residualScale);
  }

  void addCrossAttentionQuery(metal::CommandGraph &graph,
                              const metal::MetalBuffer &queries,
                              const metal::MetalBuffer &keys,
                              const metal::MetalBuffer &values,
                              uint32_t queryRows, uint32_t keyRows,
                              uint32_t queryRowStride, uint32_t keyRowStride,
                              uint32_t keyValueHeads, bool causal,
                              uint32_t queryStartPosition) {
    ops::asr::addAttention(graph, queries, keys, values, workspace.decAttn,
                           queryRows, keyRows, config.decoderHeads, keyValueHeads,
                           config.decoderHeadDim, queryRowStride,
                           config.decoderHeadDim, keyRowStride, keyRowStride,
                           queryRowStride, queryStartPosition, causal,
                           1.0F / std::sqrt(float(config.decoderHeadDim)));
  }

  void addCrossKeyValues(metal::CommandGraph &graph,
                         const ops::DenseLinear &dense, uint32_t rows) {
    const uint32_t Dh = config.decoderHidden;
    const uint32_t heads = config.decoderHeads;
    for (uint32_t l = 0; l < config.decoderLayers; ++l) {
      const DecoderLayer &layer = prepared.decoderLayers[l];
      addDense(graph, dense, layer.crossK, Dh, Dh, workspace.projected,
               workspace.crossKeys[l], rows);
      ops::asr::addHeadNorm(graph, workspace.crossKeys[l], layer.crossKNorm, rows, heads,
                  config.decoderHeadDim, 0, config.decoderRmsNormEps, nullptr);
      addDense(graph, dense, layer.crossV, Dh, Dh, workspace.projected,
               workspace.crossValues[l], rows);
    }
  }

  void addDecoderLayer(metal::CommandGraph &graph, const ops::DenseLinear &dense,
                       uint32_t layerIndex, uint32_t rows,
                       uint32_t positionStart, uint32_t encoderRows) {
    const DecoderLayer &layer = prepared.decoderLayers[layerIndex];
    const uint32_t Dh = config.decoderHidden, Di = config.decoderIntermediate;
    const uint32_t heads = config.decoderHeads, kvHeads = config.decoderKvHeads;
    const uint32_t Hd = config.decoderHeadDim;
    const uint32_t Kv = kvHeads * Hd;
    const float eps = config.decoderRmsNormEps;
    Workspace &w = workspace;
    auto &x = w.decX;
    const uint32_t count = rows * Dh;
    ops::asr::addRmsNorm(graph, x, layer.selfNorm, w.decNormed, rows, Dh, eps);
    addDense(graph, dense, layer.selfQ, Dh, Dh, w.decNormed, w.decQ, rows);
    const metal::MetalBuffer kView =
        backend.view(w.selfKeys[layerIndex], uint64_t(positionStart) * Kv * 2,
                     uint64_t(rows) * Kv * 2);
    const metal::MetalBuffer vView =
        backend.view(w.selfValues[layerIndex], uint64_t(positionStart) * Kv * 2,
                     uint64_t(rows) * Kv * 2);
    addDense(graph, dense, layer.selfK, Kv, Dh, w.decNormed, kView, rows);
    addDense(graph, dense, layer.selfV, Kv, Dh, w.decNormed, vView, rows);
    ops::asr::addHeadNorm(graph, w.decQ, layer.selfQNorm, rows, heads, Hd, positionStart,
                eps, &w.decFreq);
    ops::asr::addHeadNorm(graph, kView, layer.selfKNorm, rows, kvHeads, Hd, positionStart,
                eps, &w.decFreq);
    addCrossAttentionQuery(graph, w.decQ, w.selfKeys[layerIndex],
                           w.selfValues[layerIndex], rows, positionStart + rows,
                           Dh, Kv, kvHeads, true, positionStart);
    addDense(graph, dense, layer.selfO, Dh, Dh, w.decAttn, w.decDelta, rows);
    ops::asr::addAddScaled(graph, x, w.decDelta, count, 1.0F);
    // Cross-attention over the encoder's projected rows.
    ops::asr::addRmsNorm(graph, x, layer.crossNorm, w.decNormed, rows, Dh, eps);
    addDense(graph, dense, layer.crossQ, Dh, Dh, w.decNormed, w.decQ, rows);
    ops::asr::addHeadNorm(graph, w.decQ, layer.crossQNorm, rows, heads, Hd, 0, eps, nullptr);
    addCrossAttentionQuery(graph, w.decQ, w.crossKeys[layerIndex],
                           w.crossValues[layerIndex], rows, encoderRows, Dh, Dh,
                           heads, false, 0);
    addDense(graph, dense, layer.crossO, Dh, Dh, w.decAttn, w.decDelta, rows);
    ops::asr::addAddScaled(graph, x, w.decDelta, count, 1.0F);
    // Feed-forward.
    ops::asr::addRmsNorm(graph, x, layer.ffnNorm, w.decNormed, rows, Dh, eps);
    addDense(graph, dense, layer.ffnGate, Di, Dh, w.decNormed, w.decGate, rows);
    addDense(graph, dense, layer.ffnUp, Di, Dh, w.decNormed, w.decUp, rows);
    ops::asr::addSwiglu(graph, w.decGate, w.decUp, w.decAct, rows * Di);
    addDense(graph, dense, layer.ffnDown, Dh, Di, w.decAct, w.decDelta, rows);
    ops::asr::addAddScaled(graph, x, w.decDelta, count, 1.0F);
  }

  void addEmbeddingGather(metal::CommandGraph &graph, uint32_t rows) {
    ops::asr::addEmbed(graph, prepared.tokenEmbedding, workspace.tokenIds,
                       workspace.decX, rows, config.decoderHidden);
  }

  void addLogitsAndFinalNorm(metal::CommandGraph &graph,
                             const ops::DenseLinear &dense, uint32_t rows) {
    const uint32_t Dh = config.decoderHidden;
    ops::asr::addRmsNorm(graph, workspace.decX, prepared.decoderFinalNorm, workspace.decFinal,
           rows, Dh, config.decoderRmsNormEps);
    const Projection output{prepared.tokenEmbedding, prepared.zeroBias};
    addDense(graph, dense, output, config.vocabSize, Dh, workspace.decFinal,
             workspace.logits, rows);
  }

  uint32_t argmaxLastRow(uint32_t rows) const {
    const uint32_t V = config.vocabSize;
    const uint16_t *logits =
        static_cast<const uint16_t *>(workspace.logits.contents()) +
        size_t(rows - 1) * V;
    uint32_t best = 0;
    float bestValue = -INFINITY;
    for (uint32_t i = 0; i < V; ++i) {
      const float value = bfloatValue(logits[i]);
      if (value > bestValue) {
        bestValue = value;
        best = i;
      }
    }
    return best;
  }

  std::vector<uint32_t> promptTokens(const Options &options) const {
    if (options.transcriptMode != "verbatim" && options.transcriptMode != "clean")
      throw std::invalid_argument("transcript_mode must be verbatim or clean");
    uint32_t languageToken = unknownLanguageId;
    if (!options.language.empty()) {
      if (!supportedLanguage(options.language))
        throw std::invalid_argument("unsupported language: " + options.language);
      auto found = languageIds.find(options.language);
      if (found == languageIds.end())
        throw std::invalid_argument("tokenizer lacks language token: " + options.language);
      languageToken = found->second;
    }
    const uint32_t modeToken =
        options.transcriptMode == "clean" ? cleanId : verbatimId;
    return {wordStartId, startOfContextId, startOfTranscriptId, pncId,
            modeToken, languageToken};
  }

  std::string decodeTokens(const std::vector<uint32_t> &ids) const {
    std::string output;
    std::string pending;
    auto flush = [&] {
      output += pending;
      pending.clear();
    };
    for (uint32_t id : ids) {
      if (tokenizer.special.count(id)) continue;
      if (id >= tokenizer.idToToken.size()) continue;
      std::string token = tokenizer.idToToken[id];
      if (token.empty()) continue;
      uint8_t byte = 0;
      if (byteToken(token, &byte)) {
        pending.push_back(static_cast<char>(byte));
        continue;
      }
      flush();
      replaceAll(token, "\xE2\x96\x81", " ");
      output += token;
    }
    flush();
    size_t begin = 0, end = output.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(output[begin])))
      ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(output[end - 1])))
      --end;
    return output.substr(begin, end - begin);
  }

  CohereAsr::Result transcribe(std::span<const float> samples,
                               const Options &options) {
    if (options.maxNewTokens > kDecoderMaxTokens)
      throw std::invalid_argument("max new tokens exceeds the decoder's 512-position generation limit");
    if (!options.decode && !options.alignment)
      throw std::invalid_argument("decoding can be disabled only when alignment is requested");
    const std::vector<uint32_t> prompt = promptTokens(options);
    const uint32_t promptLength = static_cast<uint32_t>(prompt.size());
    if (promptLength > kDecoderBufferRows || promptLength >= kDecoderMaxTokens)
      throw std::logic_error("decoder prompt is too long");
    const uint32_t maxNew = options.maxNewTokens
                                ? std::min(options.maxNewTokens,
                                           kDecoderMaxTokens - promptLength)
                                : kDecoderMaxTokens - promptLength;

    // Feature extraction on the CPU into the mel buffer.
    uint32_t frames = 0;
    const std::vector<uint16_t> features = extractFeatures(samples, &frames);
    std::memcpy(workspace.mel.contents(), features.data(),
                features.size() * sizeof(uint16_t));
    const uint32_t h0 = (frames + 1) / 2, h1 = (h0 + 1) / 2, h2 = (h1 + 1) / 2;
    const uint32_t w0 = config.melBins / 2, w1 = w0 / 2, w2 = w1 / 2;
    const uint32_t rows = h2;

    ops::DenseLinear dense(backend.capabilities());
    // Encoder: subsampler, projection, conformer blocks, alignment heads when
    // requested, then for decoding the final norm, bridge and cross-attention
    // keys and values.
    {
      const uint32_t ctcLayer = config.alignmentWordTimestampLayer;
      const uint32_t boundaryLayer = config.alignmentWordBoundaryLayer;
      const uint32_t encoderLayers =
          options.decode ? config.encoderLayers
                         : std::min(config.encoderLayers,
                                    std::max(ctcLayer, boundaryLayer) + 1);
      metal::CommandGraph graph(size_t(64) + size_t(encoderLayers) * 24 +
                                size_t(config.decoderLayers) * 3 + 64);
      const uint32_t C = config.subsamplingChannels;
      ops::asr::addConv2d(graph, workspace.mel, prepared.conv0Weight, prepared.conv0Bias,
                workspace.subA, frames, config.melBins, h0, w0, 1, C, 3, 3, 2, 1,
                1, true);
      ops::asr::addConv2d(graph, workspace.subA, prepared.conv2Weight, prepared.conv2Bias,
                workspace.subB, h0, w0, h1, w1, C, C, 3, 3, 2, 1, C, false);
      ops::asr::addConv2d(graph, workspace.subB, prepared.conv3Weight, prepared.conv3Bias,
                workspace.subA, h1, w1, h1, w1, C, C, 1, 1, 1, 0, 1, true);
      ops::asr::addConv2d(graph, workspace.subA, prepared.conv5Weight, prepared.conv5Bias,
                workspace.subB, h1, w1, h2, w2, C, C, 3, 3, 2, 1, C, false);
      ops::asr::addConv2d(graph, workspace.subB, prepared.conv6Weight, prepared.conv6Bias,
                workspace.subA, h2, w2, h2, w2, C, C, 1, 1, 1, 0, 1, true);
      const uint32_t flatten = C * w2;
      ops::asr::addCollate(graph, workspace.subA, workspace.features, h2, w2, C);
      addDense(graph, dense, prepared.preOut, config.encoderHidden, flatten,
               workspace.features, workspace.encX, rows);
      for (uint32_t l = 0; l < encoderLayers; ++l) {
        addEncoderLayer(graph, dense, prepared.encoderLayers[l], rows);
        if (options.alignment && l == ctcLayer)
          ops::asr::addCopyBf16(graph, workspace.encX, workspace.encCtcSnapshot,
                                rows * config.encoderHidden);
        if (options.alignment && l == boundaryLayer)
          ops::asr::addCopyBf16(graph, workspace.encX,
                                workspace.encBoundarySnapshot,
                                rows * config.encoderHidden);
      }
      if (options.alignment) addAlignmentHeads(graph, rows, frames);
      if (options.decode) {
        ops::asr::addRmsNorm(graph, workspace.encX, prepared.finalNorm,
                             workspace.encFinal, rows, config.encoderHidden,
                             config.encoderRmsNormEps);
        addDense(graph, dense, prepared.bridge, config.decoderHidden,
                 config.encoderHidden, workspace.encFinal, workspace.projected,
                 rows);
        addCrossKeyValues(graph, dense, rows);
      }
      run(graph);
    }

    CohereAsr::Result result;
    if (options.alignment) {
      auto &alignment = result.alignment.emplace();
      alignment.frames = rows;
      alignment.classes = config.alignmentVocabularySize;
      alignment.boundaryFrames = frames;
      alignment.logProbs.resize(size_t(rows) * alignment.classes);
      std::memcpy(alignment.logProbs.data(), workspace.ctcLogProbs.contents(),
                  alignment.logProbs.size() * sizeof(float));
      alignment.boundaryLogits.resize(size_t(frames) * 2);
      std::memcpy(alignment.boundaryLogits.data(),
                  workspace.boundaryLogits.contents(),
                  alignment.boundaryLogits.size() * sizeof(float));
    }
    if (!options.decode) return result;

    // Decoder prefill over the prompt tokens.
    for (uint32_t i = 0; i < promptLength; ++i)
      static_cast<uint32_t *>(workspace.tokenIds.contents())[i] = prompt[i];
    {
      metal::CommandGraph graph(size_t(32) + size_t(config.decoderLayers) * 32);
      addEmbeddingGather(graph, promptLength);
      for (uint32_t l = 0; l < config.decoderLayers; ++l)
        addDecoderLayer(graph, dense, l, promptLength, 0, rows);
      addLogitsAndFinalNorm(graph, dense, promptLength);
      run(graph);
    }
    uint32_t next = argmaxLastRow(promptLength);
    std::vector<uint32_t> generated;
    generated.reserve(128);
    while (next != config.eosTokenId && generated.size() < maxNew) {
      generated.push_back(next);
      if (generated.size() >= maxNew) break;
      const uint32_t position = promptLength + uint32_t(generated.size()) - 1;
      if (position >= kDecoderMaxTokens) break;
      static_cast<uint32_t *>(workspace.tokenIds.contents())[0] = next;
      metal::CommandGraph graph(size_t(32) + size_t(config.decoderLayers) * 32);
      addEmbeddingGather(graph, 1);
      for (uint32_t l = 0; l < config.decoderLayers; ++l)
        addDecoderLayer(graph, dense, l, 1, position, rows);
      addLogitsAndFinalNorm(graph, dense, 1);
      run(graph);
      next = argmaxLastRow(1);
    }
    result.tokens = generated;
    result.text = decodeTokens(generated);
    return result;
  }
};

CohereAsrConfig cohereAsrConfigFromDictionary(NSDictionary *config) {
  return parseConfig(config);
}

std::vector<CohereAsrTensorSpec> cohereAsrTensorSpecs(const CohereAsrConfig &config) {
  return tensorSpecs(config);
}

CohereAsr::CohereAsr(const std::filesystem::path &modelRoot,
                     const std::filesystem::path &metallibPath)
    : impl_(std::make_unique<Impl>(modelRoot, metallibPath)) {}

CohereAsr::~CohereAsr() = default;

const CohereAsrConfig &CohereAsr::config() const noexcept { return impl_->config; }

CohereAsr::Result CohereAsr::transcribe(std::span<const float> samples,
                                        const Options &options) {
  return impl_->transcribe(samples, options);
}

} // namespace splash::model
