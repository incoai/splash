// Gemma 4's family and GGUF plan on the CPU (no Metal device): the
// layout's values and checks (model/Gemma4.hpp, requireQwenLayout), every
// other family left on one attention geometry, a small gemma4 GGUF's images
// (each layer's sections in the order loadGemma4Weights reads them, the full
// layers without attn_v, the fused ffn_gate_up_exps split into gate and up
// rows, ffn_down_exps.scale as the down projection's expert scales, the head's
// output_norm, rope_freqs and tied token table) and the refusals of its
// metadata and tensors; and a small MLX checkpoint's images (the same
// sections from mlx-vlm's tensors, each module in its own affine width,
// router.per_expert_scale as the down projection's expert scales, no
// rope_freqs, its vision tower and MTP drafter unread). Given the QAT Q4_0 GGUF and the gguf-py row fixture
// (dev/tests/fixtures/gemma4/rows.txt, dev/tools/gemma4_row_fixture.py), also
// plans the real file from its header: every one of its tensors read once,
// their bytes, both layer geometries, and rows read through the plan
// (readRepackRows) and the CPU GGUF reference equal to gguf-py's
// dequantization bit for bit (Q4_0's nibble order, Q6_K's, the gate/up split).
//   gemma4-loader [GGUF ROWS]
#include "GgufFixtures.hpp"
#include "TestCheckpoint.hpp"
#include "model/Gemma4.hpp"
#include "model/GgufPreparation.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsTarget.hpp"

#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <type_traits>

using namespace gguf_fixtures;

namespace {

constexpr uint32_t kQ4_0 = ggmlType("Q4_0"), kF32 = model::ggml::kF32;

// The small gemma4 target's dimensions (TestCheckpoint.hpp smallGemma4).
model::QwenTargetDimensions smallGemma() { return splash::test::smallGemma4(); }

// Its metadata as llama.cpp's converter writes a gemma4 GGUF's.
std::vector<test_gguf::Key> gemmaKeys(const model::QwenTargetDimensions &g) {
  const std::string a = "gemma4.";
  const auto full = g.fullAttentionGeometry();
  std::vector<int32_t> kvHeads;
  std::vector<bool> sliding;
  for (uint32_t layer = 0; layer < g.layers; ++layer) {
    kvHeads.push_back(int32_t(g.attentionGeometry(layer).kvHeads));
    sliding.push_back(g.slidingLayers >> layer & 1);
  }
  return {test_gguf::stringKey("general.architecture", "gemma4"),
          test_gguf::uint32Key(a + "block_count", g.layers),
          test_gguf::uint32Key(a + "context_length", g.nativeContextTokens),
          test_gguf::uint32Key(a + "embedding_length", g.hiddenSize),
          test_gguf::uint32Key(a + "feed_forward_length", g.intermediateSize),
          test_gguf::uint32Key(a + "attention.head_count", g.attentionQueryHeads),
          test_gguf::int32ArrayKey(a + "attention.head_count_kv", kvHeads),
          test_gguf::float32Key(a + "rope.freq_base", full.rotaryTheta),
          test_gguf::float32Key(a + "rope.freq_base_swa", g.rotaryTheta),
          test_gguf::float32Key(a + "attention.layer_norm_rms_epsilon", 1e-6F),
          test_gguf::uint32Key(a + "expert_count", g.experts),
          test_gguf::uint32Key(a + "expert_used_count", g.expertsPerToken),
          test_gguf::uint32Key(a + "attention.key_length", full.headDimension),
          test_gguf::uint32Key(a + "attention.value_length", full.headDimension),
          test_gguf::float32Key(a + "final_logit_softcapping", g.logitSoftcap),
          test_gguf::uint32Key(a + "attention.sliding_window", g.slidingWindow),
          test_gguf::uint32Key(a + "attention.shared_kv_layers", 0),
          test_gguf::uint32Key(a + "embedding_length_per_layer_input", 0),
          test_gguf::boolArrayKey(a + "attention.sliding_window_pattern", sliding),
          test_gguf::uint32Key(a + "attention.key_length_swa", g.attentionHeadDimension),
          test_gguf::uint32Key(a + "attention.value_length_swa", g.attentionHeadDimension),
          test_gguf::uint32Key(a + "expert_feed_forward_length", g.expertIntermediateSize),
          test_gguf::uint32Key(a + "rope.dimension_count", 2 * full.rotaryPairs),
          test_gguf::uint32Key(a + "rope.dimension_count_swa", 2 * g.rotaryPairs)};
}

// Replaces the value of the key `name`.
void setKey(std::vector<test_gguf::Key> &keys, const test_gguf::Key &key) {
  for (test_gguf::Key &existing : keys)
    if (existing.name == key.name) existing = key;
}

// Its tensors in gemma4's names and shapes, the QAT GGUF's types (Q4_0
// projections and experts, F32 vectors and router, a Q6_K token table).
std::vector<Tensor> gemmaTensors(const model::QwenTargetDimensions &g) {
  std::vector<Tensor> tensors;
  uint32_t seed = 11;
  const auto q4 = [&](std::string name, std::vector<uint64_t> dims) {
    uint64_t rows = 1;
    for (size_t d = 1; d < dims.size(); ++d) rows *= dims[d];
    tensors.push_back({std::move(name), dims, kQ4_0, fixture(gguf_reference::Q40, uint32_t(rows), uint32_t(dims[0]), seed++)});
  };
  const auto f32 = [&](std::string name, std::vector<uint64_t> dims) {
    uint64_t count = 1;
    for (uint64_t d : dims) count *= d;
    tensors.push_back({std::move(name), dims, kF32, floatValues(count, seed++)});
  };
  const uint64_t h = g.hiddenSize;
  tensors.push_back({"token_embd.weight", {h, g.vocabularySize}, kQ6_K,
                     fixture(gguf_reference::Q6K, g.vocabularySize, g.hiddenSize, seed++)});
  f32("output_norm.weight", {h});
  {
    std::vector<float> factors(g.fullAttentionRotaryPairs, model::kGemma4UnrotatedFactor);
    std::fill_n(factors.begin(), g.fullAttentionRotatedPairs, 1.0F);
    const auto *bytes = reinterpret_cast<const uint8_t *>(factors.data());
    tensors.push_back({"rope_freqs.weight", {g.fullAttentionRotaryPairs}, kF32,
                       {bytes, bytes + factors.size() * sizeof(float)}});
  }
  for (uint32_t layer = 0; layer < g.layers; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const auto at = g.attentionGeometry(layer);
    f32(p + "attn_norm.weight", {h});
    q4(p + "attn_q.weight", {h, at.queryWidth()});
    q4(p + "attn_k.weight", {h, at.kvWidth()});
    if (!at.sharedKv) q4(p + "attn_v.weight", {h, at.kvWidth()});
    f32(p + "attn_q_norm.weight", {at.headDimension});
    f32(p + "attn_k_norm.weight", {at.headDimension});
    q4(p + "attn_output.weight", {at.queryWidth(), h});
    f32(p + "post_attention_norm.weight", {h});
    f32(p + "ffn_norm.weight", {h});
    q4(p + "ffn_gate.weight", {h, g.intermediateSize});
    q4(p + "ffn_up.weight", {h, g.intermediateSize});
    q4(p + "ffn_down.weight", {g.intermediateSize, h});
    f32(p + "post_ffw_norm_1.weight", {h});
    f32(p + "pre_ffw_norm_2.weight", {h});
    f32(p + "ffn_gate_inp.scale", {h});
    f32(p + "ffn_gate_inp.weight", {h, g.experts});
    q4(p + "ffn_gate_up_exps.weight", {h, 2ull * g.expertIntermediateSize, g.experts});
    q4(p + "ffn_down_exps.weight", {g.expertIntermediateSize, h, g.experts});
    f32(p + "ffn_down_exps.scale", {g.experts});
    f32(p + "post_ffw_norm_2.weight", {h});
    f32(p + "post_ffw_norm.weight", {h});
    f32(p + "layer_output_scale.weight", {1});
  }
  return tensors;
}

// A plan and the source its rows are read from, which it keeps open.
struct Plan {
  std::vector<model::gguf::Image> images;
  std::optional<std::string> error;
  std::shared_ptr<model::WeightSource> source;
};

Plan planFile(const std::filesystem::path &path, const model::QwenTargetDimensions &g,
              model::gguf::PlanOptions options = {}) {
  auto source = std::make_shared<model::WeightSource>(path);
  try {
    const model::GgufFile file(*source);
    return {model::gguf::planImages(file, "gemma4", g, options), std::nullopt, source};
  } catch (const model::GgufError &error) {
    return {{}, error.what(), source};
  }
}

Plan planWritten(const std::filesystem::path &directory, const std::string &name, const model::QwenTargetDimensions &g,
                 const std::vector<test_gguf::Key> &keys, const std::vector<Tensor> &tensors) {
  const std::filesystem::path path = directory / (name + ".gguf");
  splash::test::writeFile(path, test_gguf::file(keys, tensors));
  return planFile(path, g);
}

bool refuses(const Plan &plan, std::string_view part) {
  const bool found = plan.error && plan.error->find(part) != std::string::npos;
  if (!found) std::printf("  refusal: %s\n", plan.error ? plan.error->c_str() : "(planned)");
  return found;
}

// The names of an image's tensors in the order of their sections (a repack's
// plane0, a copy's destination), each once.
std::vector<std::string> sectionOrder(const model::gguf::Image &image) {
  std::vector<std::pair<uint64_t, std::string>> sections;
  for (const model::gguf::Repack &repack : image.repacks) sections.emplace_back(repack.plane0, repack.sources.front().name);
  for (const model::gguf::Copy &copy : image.copies) sections.emplace_back(copy.destination, copy.source.name);
  std::sort(sections.begin(), sections.end());
  std::vector<std::string> names;
  for (const auto &[offset, name] : sections)
    if (names.empty() || names.back() != name) names.push_back(name);
  return names;
}

// The repacks of an image whose first source is `name`, in section order.
std::vector<const model::gguf::Repack *> repacksOf(const model::gguf::Image &image, const std::string &name) {
  std::vector<const model::gguf::Repack *> result;
  const auto add = [&](const model::gguf::Repack &repack) {
    if (!repack.sources.empty() && repack.sources.front().name == name) result.push_back(&repack);
  };
  for (const model::gguf::Repack &repack : image.repacks) add(repack);
  if (image.experts)
    for (const model::gguf::Repack &repack : image.experts->projections) add(repack);
  return result;
}

// Every tensor name a plan reads.
std::set<std::string> namesRead(const std::vector<model::gguf::Image> &images) {
  std::set<std::string> names;
  for (const model::gguf::Image &image : images) {
    for (const model::gguf::Repack &repack : image.repacks)
      for (const auto &source : repack.sources) names.insert(source.name);
    if (image.experts)
      for (const model::gguf::Repack &repack : image.experts->projections)
        for (const auto &source : repack.sources) names.insert(source.name);
    for (const model::gguf::Copy &copy : image.copies) names.insert(copy.source.name);
  }
  return names;
}

// The fp32 values of image row `row` of a repack, read through the plan
// (readRepackRows) and decoded by the CPU GGUF reference.
std::vector<float> repackRowValues(const model::gguf::Repack &repack, uint64_t row) {
  const auto format = static_cast<gguf_reference::Fmt>(repack.format);
  std::vector<uint8_t> native(model::ggufRowBytes(kQuantFormats[repack.format], repack.columns));
  model::readRepackRows(repack, row, 1, native.data());
  std::vector<float> values(repack.columns);
  gguf_reference::rowValues(format, native.data(), uint32_t(repack.columns), values.data());
  return values;
}

void checkLayout() {
  const model::Gemma4Layout layout;
  bool loads = true;
  try {
    model::requireQwenLayout(layout);
  } catch (const std::exception &error) {
    loads = false;
    std::printf("  %s\n", error.what());
  }
  check(loads, "Gemma4Layout passes requireQwenLayout");
  const auto full = layout.attentionGeometry(5), sliding = layout.attentionGeometry(0);
  check(full == model::QwenTargetDimensions::AttentionGeometry{16, 2, 512, 256, 64, 1e6F, true} &&
            sliding == model::QwenTargetDimensions::AttentionGeometry{16, 8, 256, 128, 128, 1e4F, false},
        "full layers 16 q / 2 kv x 512, 64 of 256 pairs at 1e6, K = V; sliding 16 / 8 x 256 at 1e4");
  uint32_t fullLayers = 0;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) fullLayers += layout.attentionGeometry(layer).sharedKv;
  check(fullLayers == 5 && layout.attentionGeometry(11).sharedKv && layout.attentionGeometry(29).sharedKv &&
            !layout.attentionGeometry(28).sharedKv,
        "layers 5, 11, 17, 23 and 29 attend in full, the 25 others slide");
  check(sliding.projectedWidth() == layout.packedFullWidth && full.projectedWidth() == 9216,
        "packed q|k|v widths: sliding 8192, full q|k 9216");
  const splash::kv::Layout kv = layout.kvLayout();
  check(kv.valid() && kv.attentionLayers == 30 && kv.kvHeads == 8 && kv.headDimension == 256 &&
            kv.windowTokens == 1023 && kv.pageSlots() == 5 && kv.windowUnitPages() == 5,
        "KV pages: 8 x 256 slots, window 1023, 5 base slots (full layers) and 5 window pages");
  check(full.kvWidth() <= kv.kvHeads * kv.headDimension, "the full layers' 2 x 512 K/V fits a slot as a view");
  check(layout.stopTokens.tokens().size() == 3 && layout.stopTokens.contains(1) && layout.stopTokens.contains(106) &&
            layout.stopTokens.contains(50) && layout.vocabularySize == 262'144 && layout.logitSoftcap == 30.0F &&
            layout.embeddingScale == 53.0659981F && layout.attentionScale == 1.0F,
        "stop tokens {1, 106, 50}, vocabulary 262144, softcap 30, embedding x sqrt(2816) in f32, score scale 1");
  const splash::ops::MoeShape moe = layout.moeBlockShape();
  std::printf("  info: MoE shape softmax top %u of %u, width %u, shared slices %u: %s\n", moe.expertsPerToken,
              moe.experts, moe.expertIntermediateSize, moe.sharedSlices,
              moe.compiledRouting() ? "a routing is compiled" : "no routing compiled yet (GELU, no shared expert)");
  // A full geometry whose K/V does not fit a sliding slot is refused.
  model::Gemma4Layout wide;
  wide.fullAttentionKvHeads = 5;
  bool refused = false;
  try {
    model::requireQwenLayout(wide);
  } catch (const model::WeightStoreError &) {
    refused = true;
  }
  check(refused, "a second geometry wider than a KV slot is refused");
  // Every other served family keeps one geometry and the new fields' defaults.
  bool unchanged = true;
  model::forEachFamily([&](const auto &family) {
    if constexpr (std::is_same_v<std::decay_t<decltype(family)>, model::Gemma4Layout>) return;
    const model::QwenTargetDimensions &d = family;
    unchanged &= !d.twoAttentionGeometries() && d.fullAttentionGeometry() == model::QwenTargetDimensions::AttentionGeometry{} &&
                 !d.valueNorm && d.attentionScale == 0.0F && !d.sandwichNorms && !d.parallelDenseFfn && !d.geluFfn &&
                 !d.routerInputScale && !d.layerOutputScale && d.embeddingScale == 0.0F;
    for (uint32_t layer = 0; layer < d.attentionLayerCount(); ++layer) {
      const auto a = d.attentionGeometry(layer);
      unchanged &= a.queryHeads == d.attentionQueryHeads && a.kvHeads == d.attentionKvHeads &&
                   a.headDimension == d.attentionHeadDimension && a.rotaryPairs == d.rotaryPairs && !a.sharedKv;
    }
  });
  check(unchanged, "every other family of kFamilies keeps one attention geometry and the defaults");
}

void checkSmallPlan(const std::filesystem::path &directory) {
  const model::QwenTargetDimensions g = smallGemma();
  const std::vector<Tensor> tensors = gemmaTensors(g);
  const Plan plan = planWritten(directory, "small", g, gemmaKeys(g), tensors);
  check(!plan.error && plan.images.size() == g.layers + 2,
        "a small gemma4 GGUF plans 3 layer images, the head's and the embedding's" +
            (plan.error ? " (" + *plan.error + ")" : std::string()));
  if (plan.error) return;
  const std::vector<std::string> sliding = sectionOrder(plan.images[0]), full = sectionOrder(plan.images[2]);
  const auto expected = [](const std::string &p, bool v) {
    std::vector<std::string> names{p + "attn_norm.weight", p + "attn_q.weight", p + "attn_k.weight"};
    if (v) names.push_back(p + "attn_v.weight");
    for (const char *name : {"attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight",
                             "post_attention_norm.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight",
                             "ffn_down.weight", "post_ffw_norm_1.weight", "pre_ffw_norm_2.weight",
                             "ffn_gate_inp.scale", "ffn_gate_inp.weight", "ffn_gate_up_exps.weight",
                             "ffn_down_exps.weight", "ffn_down_exps.scale", "post_ffw_norm_2.weight",
                             "post_ffw_norm.weight", "layer_output_scale.weight"})
      names.push_back(p + name);
    return names;
  };
  check(sliding == expected("blk.0.", true), "a sliding layer's sections in loadGemma4Weights' order, attn_v among them");
  check(full == expected("blk.2.", false), "a full layer's sections in the same order, without attn_v (K = V)");
  const model::gguf::Repack *q = repackOf(plan.images[2], "blk.2.attn_q.weight"),
                            *k = repackOf(plan.images[2], "blk.2.attn_k.weight"),
                            *o = repackOf(plan.images[2], "blk.2.attn_output.weight");
  check(q && k && o && q->rows == 256 && k->rows == 128 && o->rows == 256 && o->columns == 256,
        "a full layer's q, k and output take its own geometry (2 x 128, 1 x 128)");
  const auto qNorm = copyOf(plan.images[2], "blk.2.attn_q_norm.weight"),
             qNormSliding = copyOf(plan.images[0], "blk.0.attn_q_norm.weight");
  check(qNorm && qNormSliding && qNorm->source.rows * qNorm->source.rowBytes == 128 * 4 &&
            qNormSliding->source.rows * qNormSliding->source.rowBytes == 64 * 4,
        "q norms of each geometry's head dimension, F32");
  // The fused gate/up: expert e's gate rows 2e x 64 on, its up rows the next 64.
  const std::string fused = "blk.1.ffn_gate_up_exps.weight";
  const auto parts = repacksOf(plan.images[1], fused);
  bool split = parts.size() == 2;
  for (uint32_t part = 0; split && part < 2; ++part) {
    split = parts[part]->rows == g.experts * 64 && parts[part]->sources.size() == g.experts;
    for (uint32_t e = 0; split && e < g.experts; ++e)
      split = parts[part]->sources[e].first == (2 * e + part) * 64 && parts[part]->sources[e].rows == 64;
  }
  check(split, "ffn_gate_up_exps splits into gate (rows 2e x 704 on) and up (the next), expert by expert");
  if (split) {
    const Tensor &tensor = *std::find_if(tensors.begin(), tensors.end(), [&](const Tensor &t) { return t.name == fused; });
    const uint64_t rowBytes = model::ggufRowBytes(kQuantFormats[GGUF_FMT_Q40], g.hiddenSize);
    std::vector<uint8_t> gate(rowBytes), up(rowBytes);
    model::readRepackRows(*parts[0], 2 * 64 + 5, 1, gate.data());
    model::readRepackRows(*parts[1], 2 * 64 + 5, 1, up.data());
    check(std::equal(gate.begin(), gate.end(), tensor.data.begin() + (4 * 64 + 5) * rowBytes) &&
              std::equal(up.begin(), up.end(), tensor.data.begin() + (5 * 64 + 5) * rowBytes),
          "expert 2's gate row 5 and up row 5 read the fused rows 4 x 64 + 5 and 5 x 64 + 5");
  }
  const auto *downScale = copyOf(plan.images[1], "blk.1.ffn_down_exps.scale");
  uint64_t unitScales = 0;
  for (const model::gguf::Fill &fill : plan.images[1].fills)
    if (fill.bytes.size() == g.experts * sizeof(float)) {
      bool ones = true;
      for (uint32_t e = 0; e < g.experts; ++e) {
        float value;
        std::memcpy(&value, fill.bytes.data() + 4 * e, 4);
        ones &= value == 1.0F;
      }
      unitScales += ones;
    }
  check(downScale && unitScales == 2,
        "expert scales: gate and up 1, down ffn_down_exps.scale (per_expert_scale) as stored");
  check(sectionOrder(plan.images[3]) ==
            std::vector<std::string>{"output_norm.weight", "rope_freqs.weight", "token_embd.weight"},
        "the head image: output_norm, rope_freqs, then the tied token table as the logits");
  check(repackOf(plan.images[3], "token_embd.weight") && copyOf(plan.images[4], "token_embd.weight"),
        "the token table is both the head's planes and the embedding's rows");

  // Refusals.
  {
    auto keys = gemmaKeys(g);
    setKey(keys, test_gguf::int32ArrayKey("gemma4.attention.head_count_kv", {1, 1, 2}));
    check(refuses(planWritten(directory, "kv", g, keys, tensors), "attention.head_count_kv"),
          "a GGUF whose per-layer KV heads differ is refused, naming the array");
  }
  {
    auto keys = gemmaKeys(g);
    setKey(keys, test_gguf::boolArrayKey("gemma4.attention.sliding_window_pattern", {true, false, false}));
    check(refuses(planWritten(directory, "pattern", g, keys, tensors), "attention.sliding_window_pattern"),
          "a GGUF whose sliding layers differ is refused");
  }
  {
    auto keys = gemmaKeys(g);
    setKey(keys, test_gguf::float32Key("gemma4.rope.freq_base_swa", 1e6F));
    setKey(keys, test_gguf::uint32Key("gemma4.attention.key_length", 256));
    const Plan refused = planWritten(directory, "rope", g, keys, tensors);
    check(refuses(refused, "rope.freq_base_swa") && refuses(refused, "attention.key_length 256"),
          "a GGUF of another sliding RoPE base or full head dimension is refused, naming both");
  }
  {
    auto keys = gemmaKeys(g);
    setKey(keys, test_gguf::uint32Key("gemma4.attention.shared_kv_layers", 2));
    check(refuses(planWritten(directory, "shared", g, keys, tensors), "attention.shared_kv_layers 2"),
          "a GGUF of shared-KV layers (E2B/E4B) is refused");
  }
  {
    std::vector<Tensor> extra = tensors;
    extra.push_back({"blk.2.attn_v.weight", {256, 128}, kQ4_0, fixture(gguf_reference::Q40, 128, 256, 99)});
    check(refuses(planWritten(directory, "v", g, gemmaKeys(g), extra), "attn_v.weight (unused) in 1 layer"),
          "a full layer's attn_v is refused as unused (its values are its keys)");
  }
  {
    std::vector<Tensor> missing = tensors;
    std::erase_if(missing, [](const Tensor &t) { return t.name == "blk.1.layer_output_scale.weight"; });
    check(refuses(planWritten(directory, "scale", g, gemmaKeys(g), missing), "layer_output_scale.weight (missing)"),
          "a layer without its layer_output_scale is refused");
  }
  // The runtime's full-layer RoPE is the layout's: a rope_freqs of other factors is refused.
  for (const uint32_t pair : {g.fullAttentionRotatedPairs - 1, g.fullAttentionRotatedPairs}) {
    std::vector<Tensor> other = tensors;
    for (Tensor &t : other)
      if (t.name == "rope_freqs.weight") {
        const float value = pair < g.fullAttentionRotatedPairs ? 2.0F : 1.0F;
        std::memcpy(t.data.data() + uint64_t{pair} * sizeof(float), &value, sizeof(float));
      }
    check(refuses(planWritten(directory, "rope-freqs-" + std::to_string(pair), g, gemmaKeys(g), other),
                  "rope_freqs.weight (pair " + std::to_string(pair) + " factor"),
          "a rope_freqs whose pair " + std::to_string(pair) + " is not the layout's is refused");
  }
}

// The bits of each module of the small MLX checkpoint, in groups of 64, as a
// mixed-precision conversion keeps them (Jundot/gemma-4-26B-A4B-it-oQ3e-mtp:
// 3-bit experts, a 4-bit token table, 6- or 8-bit attention and dense FFN): a
// full layer's q and k of two widths, and layer 1's dense gate and up.
std::pair<uint32_t, uint32_t> mixedBits(const std::string &module) {
  if (module.find(".experts.") != std::string::npos) return {3, 64};
  if (module.ends_with("embed_tokens")) return {4, 64};
  if (module.ends_with("layers.2.self_attn.k_proj") || module.ends_with("layers.1.mlp.gate_proj") ||
      module.ends_with("mlp.down_proj"))
    return {8, 64};
  return {6, 64};
}

// A small MLX checkpoint of the same target plans the GGUF plan's sections from mlx-vlm's tensors.
void checkSmallCheckpoint(const std::filesystem::path &directory) {
  const model::Gemma4Layout layout = splash::test::smallGemma4();
  const std::vector<splash::test::SyntheticTensor> tensors = splash::test::gemma4MlxTensors(layout, mixedBits);
  const auto planOf = [&](const std::string &name, const std::vector<splash::test::SyntheticTensor> &written)
      -> std::pair<std::vector<model::gguf::Image>, std::string> {
    splash::test::writeSyntheticShard(directory / name / "model.safetensors", written);
    // The plan's rows read the checkpoint, which the checks below outlive.
    static std::vector<std::unique_ptr<model::SafetensorsCheckpoint>> checkpoints;
    checkpoints.push_back(std::make_unique<model::SafetensorsCheckpoint>(directory / name));
    try {
      model::SafetensorsTargetPlan::Images planned = model::safetensorsTargetPlan(layout).images(*checkpoints.back(), {});
      return {planned.float32Norms ? std::move(planned.images) : std::vector<model::gguf::Image>{}, {}};
    } catch (const std::exception &error) {
      return {{}, error.what()};
    }
  };
  const auto [images, error] = planOf("mlx", tensors);
  check(error.empty() && images.size() == layout.layers + 2,
        "a small MLX Gemma 4 plans 3 layer images, the head's and the embedding's, its norms F32" +
            (error.empty() ? std::string() : " (" + error + ")"));
  if (images.size() != layout.layers + 2) return;
  const std::string model = "language_model.model.";
  const auto expected = [&](uint32_t layer, bool v) {
    const std::string p = model + "layers." + std::to_string(layer) + ".";
    std::vector<std::string> names{p + "input_layernorm.weight", p + "self_attn.q_proj", p + "self_attn.k_proj"};
    if (v) names.push_back(p + "self_attn.v_proj");
    for (const char *name :
         {"self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.o_proj", "post_attention_layernorm.weight",
          "pre_feedforward_layernorm.weight", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
          "post_feedforward_layernorm_1.weight", "pre_feedforward_layernorm_2.weight", "router.scale", "router.proj",
          "experts.switch_glu.gate_proj", "experts.switch_glu.up_proj", "experts.switch_glu.down_proj",
          "post_feedforward_layernorm_2.weight", "post_feedforward_layernorm.weight", "layer_scalar"})
      names.push_back(p + name);
    return names;
  };
  check(sectionOrder(images[0]) == expected(0, true),
        "a sliding layer's sections from mlx-vlm's tensors, in loadGemma4Weights' order");
  check(sectionOrder(images[2]) == expected(2, false), "a full layer's, without v_proj (K = V)");
  check(sectionOrder(images[3]) == std::vector<std::string>{model + "norm.weight", model + "embed_tokens"} &&
            repackOf(images[3], model + "embed_tokens") && copyOf(images[4], model + "embed_tokens") &&
            images[3].copies.size() == 1,
        "the head image: norm, then the tied embed_tokens as the logits (no rope_freqs); the embedding its rows");
  // Each module keeps the format of its own tensors.
  const auto format = [&](uint32_t image, const std::string &module) {
    const model::gguf::Repack *repack = repackOf(images[image], model + module);
    return repack ? repack->format : GGUF_FMT_COUNT;
  };
  check(format(2, "layers.2.self_attn.q_proj") == GGUF_FMT_AF6G64 &&
            format(2, "layers.2.self_attn.k_proj") == GGUF_FMT_AF8G64 &&
            format(1, "layers.1.mlp.gate_proj") == GGUF_FMT_AF8G64 &&
            format(1, "layers.1.mlp.up_proj") == GGUF_FMT_AF6G64 &&
            format(0, "layers.0.experts.switch_glu.gate_proj") == GGUF_FMT_AF3G64 &&
            format(0, "layers.0.experts.switch_glu.down_proj") == GGUF_FMT_AF3G64 &&
            format(3, "embed_tokens") == GGUF_FMT_AF4G64,
        "each module in its own affine width: 6- and 8-bit q|k and gate/up, 3-bit experts, a 4-bit head");
  const model::gguf::Repack *q = repackOf(images[2], model + "layers.2.self_attn.q_proj"),
                            *k = repackOf(images[2], model + "layers.2.self_attn.k_proj"),
                            *gate = repackOf(images[0], model + "layers.0.experts.switch_glu.gate_proj"),
                            *down = repackOf(images[0], model + "layers.0.experts.switch_glu.down_proj");
  check(q && k && gate && down && q->rows == 256 && k->rows == 128 && gate->rows == layout.experts * 64 &&
            gate->columns == 256 && down->rows == layout.experts * 256 && down->columns == 64,
        "a full layer's q and k of its own geometry; the experts' gate [4 x 64, 256] and down [4 x 256, 64]");
  // Expert scales: gate and up 1, down router.per_expert_scale.
  uint32_t unit = 0, perExpert = 0;
  for (const model::gguf::Fill &fill : images[1].fills) {
    if (fill.bytes.size() != layout.experts * sizeof(float)) continue;
    bool ones = true, scales = true;
    for (uint32_t e = 0; e < layout.experts; ++e) {
      float value;
      std::memcpy(&value, fill.bytes.data() + 4 * e, 4);
      ones &= value == 1.0F;
      scales &= value == splash::test::gemma4ExpertScale(e);
    }
    unit += ones;
    perExpert += scales;
  }
  check(unit == 2 && perExpert == 1, "expert scales: gate and up 1, down router.per_expert_scale's values");
  const model::gguf::Copy *scalar = copyOf(images[1], model + "layers.1.layer_scalar"),
                          *routerScale = copyOf(images[1], model + "layers.1.router.scale");
  check(scalar && scalar->conversion == model::gguf::Conversion::WidenToFloat32 &&
            scalar->source.rows * scalar->source.rowBytes == 2 && routerScale &&
            routerScale->conversion == model::gguf::Conversion::WidenToFloat32,
        "layer_scalar one value and router.scale, bf16 widened to F32 as stored");
  // Every text tensor is read, and none of the vision tower's, embed_vision's or the MTP drafter's.
  const std::set<std::string> read = namesRead(images);
  bool ignored = true, whole = true;
  for (const splash::test::SyntheticTensor &tensor : tensors) {
    const bool text = tensor.name.starts_with(model);
    const std::string module = tensor.name.substr(0, tensor.name.rfind('.'));
    const bool found = read.contains(tensor.name) || read.contains(module);
    // The expert scale is read into the plan's values.
    if (text && !tensor.name.ends_with("router.per_expert_scale")) whole &= found;
    if (!text) ignored &= !found;
  }
  check(whole && ignored, "every language_model.model tensor is read; vision_tower, embed_vision and mtp are not");
  // Refusals.
  const auto without = [&](std::string_view suffix) {
    std::vector<splash::test::SyntheticTensor> rest = tensors;
    std::erase_if(rest, [&](const splash::test::SyntheticTensor &t) { return t.name.ends_with(suffix); });
    return rest;
  };
  const auto refusal = [&](const std::string &name, std::string_view suffix, std::string_view part) {
    const std::string message = planOf(name, without(suffix)).second;
    if (message.find(part) == std::string::npos) std::printf("  refusal: %s\n", message.c_str());
    return message.find(part) != std::string::npos;
  };
  check(refusal("no-scalar", "layers.1.layer_scalar", "layers.1.layer_scalar"),
        "a checkpoint without a layer's layer_scalar is refused, naming it");
  check(refusal("no-expert-scale", "layers.0.router.per_expert_scale", "layers.0.router.per_expert_scale"),
        "one without a layer's router.per_expert_scale is refused, naming it");
  check(refusal("no-table", "embed_tokens.weight", "no Gemma 4 token table"),
        "one without mlx-vlm's token table is refused");
  // A text-only mlx-lm conversion (model.*) is refused, naming the layout.
  std::vector<splash::test::SyntheticTensor> textOnly = tensors;
  for (splash::test::SyntheticTensor &tensor : textOnly)
    if (tensor.name.starts_with(model)) tensor.name.erase(0, std::string_view("language_model.").size());
  check(planOf("mlx-lm", textOnly).second.find("text-only mlx-lm conversion") != std::string::npos,
        "a text-only mlx-lm conversion is refused, naming its layout");
  // The router of a stock `mlx_vlm.convert -q` is 8-bit affine: its native rows, which the fp32-input router kernel
  // (gguf_float_af8g64_f32_xf32) reads.
  std::vector<splash::test::SyntheticTensor> quantizedRouter = tensors;
  std::erase_if(quantizedRouter, [](const splash::test::SyntheticTensor &t) {
    return t.name.ends_with("layers.0.router.proj.weight");
  });
  const std::string router = model + "layers.0.router.proj";
  const uint64_t groups = layout.hiddenSize / 64;
  quantizedRouter.push_back({router + ".weight", "U32", {layout.experts, layout.hiddenSize / 4}});
  quantizedRouter.push_back({router + ".scales", "BF16", {layout.experts, groups}});
  quantizedRouter.push_back({router + ".biases", "BF16", {layout.experts, groups}});
  const auto [routerImages, routerError] = planOf("quantized-router", quantizedRouter);
  const model::gguf::Copy *routerRows = routerImages.empty() ? nullptr : copyOf(routerImages[0], router);
  check(routerError.empty() && routerRows && routerRows->source.type != model::ggml::kBF16 &&
            routerRows->source.type != kF32,
        "an 8-bit affine router.proj is planned as its native rows" + (routerError.empty() ? "" : " (" + routerError + ")"));
}

// Q4_0's nibble order in the CPU reference the fixture's rows are read
// through: element j of a block in the low nibble of byte 2 + j, element
// j + 16 in its high nibble, each d (nibble - 8).
void checkQ4_0Order() {
  std::vector<uint8_t> block(18);
  const uint16_t d = 0x3800; // 0.5
  std::memcpy(block.data(), &d, 2);
  for (uint32_t j = 0; j < 16; ++j) block[2 + j] = uint8_t(j | (15 - j) << 4);
  float values[32];
  gguf_reference::rowValues(gguf_reference::Q40, block.data(), 32, values);
  bool ordered = true;
  for (uint32_t j = 0; j < 16; ++j)
    ordered &= values[j] == 0.5F * (float(j) - 8) && values[j + 16] == 0.5F * (float(15 - j) - 8);
  check(ordered, "Q4_0: element j is the low nibble of byte j, j + 16 its high nibble");
}

// The QAT Q4_0 GGUF, from its header and the fixture's rows.
void checkRealGguf(const std::filesystem::path &path, const std::filesystem::path &rowsPath) {
  const model::Gemma4Layout layout;
  model::WeightSource source(path);
  const model::GgufFile file(source);
  std::vector<model::gguf::Image> images;
  try {
    images = model::gguf::planImages(file, "gemma4", layout);
  } catch (const model::GgufError &error) {
    check(false, std::string("the QAT Q4_0 GGUF plans: ") + error.what());
    return;
  }
  check(images.size() == 32, "the QAT Q4_0 GGUF plans 30 layer images, the head's and the embedding's");
  const std::set<std::string> read = namesRead(images);
  uint64_t fileBytes = 0, readBytes = 0;
  for (const model::GgufTensor &tensor : file.tensors()) fileBytes += tensor.bytes;
  for (const std::string &name : read) readBytes += file.require(name).bytes;
  std::printf("  tensors: %zu in the file, %zu read; bytes %llu in the file, %llu read\n", file.tensors().size(),
              read.size(), (unsigned long long)fileBytes, (unsigned long long)readBytes);
  check(file.tensors().size() == 658 && read.size() == 658 && fileBytes == 14'423'538'808ULL &&
            readBytes == fileBytes,
        "all 658 tensors read, 14,423,538,808 bytes, no unknown tensor");
  bool geometries = true;
  for (uint32_t layer = 0; layer < 30; ++layer) {
    const auto a = layout.attentionGeometry(layer);
    const std::string p = "blk." + std::to_string(layer) + ".";
    const auto *q = repackOf(images[layer], p + "attn_q.weight"), *k = repackOf(images[layer], p + "attn_k.weight"),
               *v = repackOf(images[layer], p + "attn_v.weight"), *o = repackOf(images[layer], p + "attn_output.weight");
    geometries &= q && k && o && q->rows == a.queryWidth() && k->rows == a.kvWidth() && o->columns == a.queryWidth() &&
                  (a.sharedKv ? !v : v && v->rows == a.kvWidth()) && q->format == GGUF_FMT_Q40;
  }
  check(geometries, "25 sliding layers q 4096 / k 2048 / v 2048, 5 full q 8192 / k 1024 / no v, all Q4_0");
  uint64_t imageBytes = 0, layerBytes = 0;
  for (const model::gguf::Image &image : images) {
    imageBytes += image.bytes;
    if (image.name.starts_with("layer-")) layerBytes += image.bytes;
  }
  std::printf("  info: images %llu bytes (layers %llu, head %llu, embedding %llu)\n", (unsigned long long)imageBytes,
              (unsigned long long)layerBytes, (unsigned long long)images[30].bytes, (unsigned long long)images[31].bytes);
  {
    model::gguf::PlanOptions streamed;
    streamed.streamExperts = true;
    bool streams = false;
    try {
      const auto plan = model::gguf::planImages(file, "gemma4", layout, streamed);
      streams = model::gguf::streamedExperts(std::span(plan).first(30)).size() == 30;
    } catch (const std::exception &error) {
      std::printf("  %s\n", error.what());
    }
    check(streams, "with streamed experts every layer's gate, up and down stream");
  }
  // rope_freqs: 64 pairs at 1, 192 at 1e30.
  {
    const model::gguf::Copy *copy = copyOf(images[30], "rope_freqs.weight");
    std::vector<float> factors(256);
    if (copy) copy->source.file->readData(copy->source.offset, {reinterpret_cast<uint8_t *>(factors.data()), 1024});
    bool proportional = copy != nullptr;
    for (uint32_t pair = 0; pair < 256; ++pair)
      proportional &= factors[pair] == (pair < layout.fullAttentionRotatedPairs ? 1.0F : model::kGemma4UnrotatedFactor);
    check(proportional, "rope_freqs: the first 64 of 256 pairs rotate (1), the rest 1e30 (frequency 0)");
  }
  {
    std::string scales;
    bool positive = true;
    for (uint32_t layer = 0; layer < 30; ++layer) {
      const auto *copy = copyOf(images[layer], "blk." + std::to_string(layer) + ".layer_output_scale.weight");
      float value = 0;
      if (copy) copy->source.file->readData(copy->source.offset, {reinterpret_cast<uint8_t *>(&value), 4});
      positive &= copy && value > 0.0F && value < 1.0F;
      char text[16];
      std::snprintf(text, sizeof text, " %.4g", value);
      scales += text;
    }
    std::printf("  info: layer_output_scale%s\n", scales.c_str());
    check(positive, "each layer's layer_output_scale is one F32 in (0, 1)");
  }
  // Rows through the plan against gguf-py's dequantization.
  std::ifstream rows(rowsPath);
  std::string line;
  uint32_t lines = 0, matched = 0;
  while (std::getline(rows, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream fields(line);
    std::string name, digest;
    int64_t expert = 0;
    uint64_t row = 0, count = 0;
    fields >> name >> expert >> row >> count >> digest;
    ++lines;
    const model::gguf::Repack *repack = nullptr;
    uint64_t imageRow = row;
    for (const model::gguf::Image &image : images) {
      const auto found = repacksOf(image, name);
      if (found.empty()) continue;
      if (expert < 0) {
        repack = found.front();
      } else if (found.size() == 2) { // a fused gate/up: gate then up
        const uint64_t width = found[0]->rows / layout.experts;
        repack = found[row < width ? 0 : 1];
        imageRow = uint64_t(expert) * width + row % width;
      } else {
        repack = found.front();
        imageRow = uint64_t(expert) * (repack->rows / layout.experts) + row;
      }
      break;
    }
    if (!repack) {
      std::printf("  no repack holds %s\n", name.c_str());
      continue;
    }
    const std::vector<float> values = repackRowValues(*repack, imageRow);
    const std::string actual =
        model::weightDigest({reinterpret_cast<const uint8_t *>(values.data()), values.size() * sizeof(float)});
    const bool same = values.size() == count && actual == digest;
    matched += same;
    if (!same)
      std::printf("  %s expert %lld row %llu: %s, gguf-py %s (first %g %g %g %g)\n", name.c_str(), (long long)expert,
                  (unsigned long long)row, actual.c_str(), digest.c_str(), values[0], values[1], values[2], values[3]);
  }
  check(lines == 15 && matched == lines,
        "15 rows (Q4_0 q/k/v/o/dense/experts incl. the gate/up split, Q6_K head) equal gguf-py's bit for bit (" +
            std::to_string(matched) + "/" + std::to_string(lines) + ")");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 1 && argc != 3) {
      std::fprintf(stderr, "usage: gemma4-loader [GGUF ROWS]\n");
      return 2;
    }
    guarded("Gemma4Layout", checkLayout);
    guarded("Q4_0 order", checkQ4_0Order);
    {
      const splash::test::TemporaryDirectory directory("splash-gemma4-loader");
      guarded("small gemma4 plan", [&] { checkSmallPlan(directory.path()); });
      guarded("small MLX checkpoint", [&] { checkSmallCheckpoint(directory.path()); });
    }
    if (argc == 3) guarded("QAT Q4_0 GGUF", [&] { checkRealGguf(argv[1], argv[2]); });
    else std::printf("(no GGUF given: the QAT Q4_0 file's checks are skipped)\n");
    std::printf("%s (%d failures)\n", failures ? "Gemma 4 loader tests FAILED" : "Gemma 4 loader tests passed",
                failures);
    return failures ? 1 : 0;
  }
}
