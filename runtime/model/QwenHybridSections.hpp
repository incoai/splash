#pragma once

// The images of the Qwen hybrids, Qwen4 and Flint as sections in order, shared by the GGUF and safetensors plans. A
// section states its GGUF tensor and its checkpoint module; the plans' Builders find what their container holds of it.

#include "model/QwenHybridLayout.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace splash::model::hybrid {

// All rows of a tensor or module, or those from `first` on of one of `allRows` rows that holds two sections.
struct Source final {
  Source(std::string source, uint64_t firstRow = 0, uint64_t rows = 0)
      : name(std::move(source)), first(firstRow), allRows(rows) {}
  // Of the whole tensor or module, for a section of `rows`.
  [[nodiscard]] uint64_t rowsOf(uint64_t rows) const noexcept { return allRows ? allRows : rows; }
  std::string name;
  uint64_t first = 0, allRows = 0;
};

// Names after `prefix`: a checkpoint's modules for a Builder with kModules, else a GGUF's tensors.
template <class Builder> auto names(const std::string &prefix) {
  return [prefix](std::string_view tensor, std::string_view module) {
    return prefix + std::string(Builder::kModules ? module : tensor);
  };
}

// A layer's GDN or attention mixer; a gated attention's queries hold the gates too.
template <class Builder>
void mixerSections(Builder &b, const QwenTargetDimensions &g, const std::string &prefix, bool full) {
  const auto n = names<Builder>(prefix);
  if (full) {
    const uint64_t kvRows = uint64_t{g.attentionKvHeads} * g.attentionHeadDimension;
    b.projection(n("attn_q.weight", "self_attn.q_proj"), (g.attentionGate ? 2ull : 1ull) * g.attentionWidth,
                 g.hiddenSize);
    b.projection(n("attn_k.weight", "self_attn.k_proj"), kvRows, g.hiddenSize);
    b.projection(n("attn_v.weight", "self_attn.v_proj"), kvRows, g.hiddenSize);
    b.floatNorm(n("attn_q_norm.weight", "self_attn.q_norm"), g.attentionHeadDimension);
    b.floatNorm(n("attn_k_norm.weight", "self_attn.k_norm"), g.attentionHeadDimension);
    b.projection(n("attn_output.weight", "self_attn.o_proj"), g.hiddenSize, g.attentionWidth);
    return;
  }
  const uint32_t valueRows = g.gdnValueHeads * g.gdnHeadDimension, keyRows = g.convolutionDimension - valueRows;
  // llama.cpp may fuse the pair (ATTN_QKV_GATE); no checkpoint does.
  const auto [qkv, gate] =
      b.sources(n("attn_qkv_gate.weight", ""), n("attn_qkv.weight", "linear_attn.in_proj_qkv"), g.convolutionDimension,
                n("attn_gate.weight", "linear_attn.in_proj_z"), valueRows);
  b.projection(qkv, g.convolutionDimension, g.hiddenSize, b.grouped(keyRows, g.gdnHeadDimension));
  b.projection(gate, valueRows, g.hiddenSize, b.grouped(0, g.gdnHeadDimension));
  b.alphaBeta(n("ssm_", "linear_attn."));
  b.convolution(n("ssm_conv1d.weight", "linear_attn.conv1d.weight"), keyRows);
  b.decay(n("ssm_a", "linear_attn.A_log"));
  b.timeBias(n("ssm_dt.bias", "linear_attn.dt_bias"));
  b.gatedNorm(n("ssm_norm.weight", "linear_attn.norm"), g.gdnHeadDimension);
  b.projection(n("ssm_out.weight", "linear_attn.out_proj"), g.hiddenSize, valueRows);
}

template <class Builder>
void ffnSections(Builder &b, const QwenTargetDimensions &g, const std::string &prefix, uint32_t index) {
  const auto n = names<Builder>(prefix);
  if (!g.isMoeLayer(index)) {
    b.projection(n("ffn_gate.weight", "mlp.gate_proj"), g.intermediateSize, g.hiddenSize);
    b.projection(n("ffn_up.weight", "mlp.up_proj"), g.intermediateSize, g.hiddenSize);
    b.projection(n("ffn_down.weight", "mlp.down_proj"), g.hiddenSize, g.intermediateSize);
    return;
  }
  b.router(n("ffn_gate_inp.weight", "mlp.gate"), g.experts, g.hiddenSize);
  b.routedExperts(n("", "mlp."), g.experts, g.expertIntermediateSize, g.hiddenSize);
  b.sharedExpert(n("", "mlp."), g.sharedExpertSlices, g.expertIntermediateSize, g.hiddenSize);
  if (g.sharedExpertGate) b.floatRows(n("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate"), 1, g.hiddenSize, true);
}

// One hyper-connection mix. Both containers may store its injection after the down projection's rows (llama.cpp's
// HC_ATTN_DOWN_INJECT, HC_FFN_DOWN_INJECT).
template <class Builder>
void hyperSections(Builder &b, const QwenTargetDimensions &g, const std::string &stem, bool inject) {
  const auto n = names<Builder>(stem);
  const uint64_t streams = g.streamWidth();
  const auto [down, injection] = b.sources(n("_down_inject.weight", ".input_mix_weight_down"),
                                           n("_down.weight", ".input_mix_weight_down"), g.hyperRank,
                                           n("_inject.weight", ".block_inject_weight"), g.hyperConnections);
  b.floatNorm(n("_norm.weight", ".hc_norm"), streams);
  b.projection(down, g.hyperRank, streams);
  b.projection(n("_up.weight", ".input_mix_weight_up"), streams, g.hyperRank);
  if (inject) b.floatRows(injection, g.hyperConnections, streams, false);
}

// A layer, with the parts its geometry says it has.
template <class Builder>
void layerSections(Builder &b, const QwenTargetDimensions &g, const std::string &prefix, uint32_t index) {
  const auto n = names<Builder>(prefix);
  const bool full = g.isFullAttentionLayer(index);
  if (g.hyperConnected()) hyperSections(b, g, n("hc_attn", "attn_hyper_connection"), true);
  else b.floatNorm(n("attn_norm.weight", "input_layernorm"), g.hiddenSize);
  mixerSections(b, g, prefix, full);
  if (g.attentionSinks) b.floatValues(n("attn_sinks.weight", "self_attn.softmax_offset"), g.attentionQueryHeads);
  if (full && g.hasIndexer()) {
    b.indexer(n("indexer.", "self_attn.indexer."), uint64_t{g.indexerHeads} * g.indexerHeadDimension,
              g.indexerHeadDimension, g.hiddenSize);
    b.floatNorm(n("indexer.q_norm.weight", "self_attn.indexer.q_layernorm"), g.indexerHeadDimension);
    b.floatNorm(n("indexer.k_norm.weight", "self_attn.indexer.k_layernorm"), g.indexerHeadDimension);
  }
  // Flint's GGUFs name this norm by the FFN, the hybrids' by the attention before it.
  if (g.hyperConnected()) hyperSections(b, g, n("hc_ffn", "mlp_hyper_connection"), true);
  else b.floatNorm(n(g.attentionSinks ? "ffn_norm.weight" : "post_attention_norm.weight", "post_attention_layernorm"),
                   g.hiddenSize);
  ffnSections(b, g, prefix, index);
  if (!g.pleWidth() || index != g.pleLayer) return;
  const uint64_t streams = g.streamWidth();
  b.projection(n("ple_key.weight", "ple.key_proj"), streams, g.pleWidth());
  b.projection(n("ple_value.weight", "ple.value_proj"), g.hiddenSize, g.pleWidth());
  b.floatNorm(n("ple_norm_key.weight", "ple.norm_key"), streams);
  b.floatNorm(n("ple_norm_query.weight", "ple.norm_query"), streams);
  b.floatNorm(n("ple_norm_conv.weight", "ple.norm_conv"), streams);
  b.depthwise(n("ple_conv1d.weight", "ple.conv1d.weight"), streams, g.pleConvolutionTaps);
}

// The head's image without the head itself.
template <class Builder> void headSections(Builder &b, const QwenTargetDimensions &g, const std::string &prefix) {
  const auto n = names<Builder>(prefix);
  if (g.hyperConnected()) hyperSections(b, g, n("output_hc", "hyper_connection_mixer"), false);
  else b.floatNorm(n("output_norm.weight", "norm"), g.hiddenSize);
}

} // namespace splash::model::hybrid
