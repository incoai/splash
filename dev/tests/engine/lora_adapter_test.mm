// LoraAdapter::load tests: F16/BF16/F32 pairs, alpha scaling, fingerprints,
// skipped 1-D/3-D/bare tracking, and malformed-adapter refusals.
#include "LoraGguf.hpp"
#include "model/LoraAdapter.hpp"

#include <cmath>
#include <iostream>
#include <limits>

namespace {

using namespace splash;
namespace lora = splash::test::lora;
using test::require;

template <class F> void rejectsLora(F action, std::string_view expected, std::string_view what) {
  try {
    action();
  } catch (const model::LoraError &e) {
    if (std::string_view(e.what()).find(expected) != std::string_view::npos) return;
    throw std::runtime_error(std::string(what) + ": unexpected error \"" + e.what() + "\"");
  }
  throw std::runtime_error(std::string(what) + " was accepted");
}

} // namespace

int main() {
  try {
    const test::TemporaryDirectory dir("splash-lora-adapter");
    const std::vector<lora::Pair> pairs{
        lora::makePair("blk.0.attn_q.weight", 3, 8, 4, 1, model::ggml::kF16),
        lora::makePair("blk.0.attn_k.weight", 4, 8, 2, 2, model::ggml::kBF16),
        lora::makePair("blk.0.attn_v.weight", 4, 8, 2, 3, model::ggml::kF32),
    };
    lora::WriteOptions withSkipped;
    withSkipped.extra = {
        {"blk.0.attn_norm.weight", {8}, model::ggml::kF32, lora::Bytes(32, 0)},
        {"blk.0.ssm_a.lora_a", {8}, model::ggml::kF16, lora::Bytes(16, 0)},
        {"blk.0.ssm_a.lora_b", {8}, model::ggml::kF16, lora::Bytes(16, 0)},
        {"blk.0.ffn_gate_exps.weight.lora_a", {8, 2, 4}, model::ggml::kF16, lora::Bytes(128, 0)},
        {"blk.0.ffn_gate_exps.weight.lora_b", {2, 6, 4}, model::ggml::kF16, lora::Bytes(96, 0)},
    };
    const auto pathA = dir.path() / "a.gguf";
    lora::write(pathA, pairs, withSkipped);
    const model::LoraAdapter adapter = model::LoraAdapter::load(pathA);
    const auto *q = adapter.find("blk.0.attn_q.weight"), *k = adapter.find("blk.0.attn_k.weight"),
               *v = adapter.find("blk.0.attn_v.weight");
    require(adapter.size() == 3 && adapter.alpha() == 32.0F && q && q->rank == 4 && q->inputs == 8 &&
                q->outputs == 3 && std::abs(q->scale - 8.0F) < 1e-6F && k && k->rank == 2 &&
                std::abs(k->scale - 16.0F) < 1e-6F && v && v->rank == 2 && std::abs(v->scale - 16.0F) < 1e-6F &&
                model::roundBfloat16(pairs[0].a[1]) == q->a[1] && model::roundBfloat16(pairs[2].b[2]) == v->b[2] &&
                adapter.skipped().size() == 3,
            "F16/BF16/F32 pairs, scaling, BF16 rounding, and skipped count must match");
    for (const auto &[name, reason] :
         {std::pair{"blk.0.attn_norm.weight", "1-D tensor"}, std::pair{"blk.0.ssm_a", "1-D tensor"},
          std::pair{"blk.0.ffn_gate_exps.weight", "3-D routed-expert tensor"}})
      require(std::any_of(adapter.skipped().begin(), adapter.skipped().end(),
                          [&](const model::LoraSkipped &s) { return s.tensor == name && s.reason == reason; }),
              std::string("missing skipped entry: ") + name);

    const auto loadWith = [&](const char *file, const std::vector<lora::Pair> &ps, const lora::WriteOptions &o = {}) {
      const auto p = dir.path() / file;
      lora::write(p, ps, o);
      return model::LoraAdapter::load(p);
    };
    const model::LoraAdapter intAdapter = loadWith("int.gguf", pairs, {.alpha = std::nullopt, .alphaUint = 32u});
    std::vector<lora::Pair> tweaked = pairs;
    tweaked[0].a[0] += 0.5F;
    require(intAdapter.alpha() == 32.0F && intAdapter.fingerprint() == adapter.fingerprint() &&
                loadWith("b.gguf", tweaked).fingerprint() != adapter.fingerprint() &&
                loadWith("a16.gguf", pairs, {.alpha = 16.0F}).fingerprint() != adapter.fingerprint(),
            "integer alpha and fingerprint differentiation failed");

    lora::Pair infPair = lora::makePair("blk.0.attn_q.weight", 2, 4, 2, 0, model::ggml::kF32), hugePair = infPair;
    infPair.a[0] = std::numeric_limits<float>::infinity();
    hugePair.a[0] = std::numeric_limits<float>::max();
    struct BadCase {
      const char *name;
      std::vector<lora::Pair> pairs;
      lora::WriteOptions opts;
      const char *expected;
    };
    for (const BadCase &c : std::vector<BadCase>{
             {"bad-kind", pairs, {.kind = "not-lora"}, "not a LoRA"},
             {"no-alpha", pairs, {.alpha = std::nullopt}, "alpha"},
             {"nan-alpha", pairs, {.alpha = std::numeric_limits<float>::quiet_NaN()}, "alpha"},
             {"half-pair", pairs, {.halfPair = true}, "one half"},
             {"empty", {}, {}, "no LoRA pairs"},
             {"bad-rank", {}, {.extra = {{"blk.0.bad.weight.lora_a", {8, 4}, model::ggml::kF16, lora::Bytes(64, 0)},
                                         {"blk.0.bad.weight.lora_b", {2, 6}, model::ggml::kF16, lora::Bytes(24, 0)}}},
              "mismatched ranks"},
             {"bad-type", {}, {.extra = {{"blk.0.q8.weight.lora_a", {32, 2}, 8, lora::Bytes(68, 0)},
                                         {"blk.0.q8.weight.lora_b", {2, 32}, model::ggml::kF16, lora::Bytes(128, 0)}}},
              "F16, BF16 or F32"},
             {"nan-weight", {infPair}, {}, "non-finite"},
             {"overflow-bf16", {hugePair}, {}, "overflows BF16"},
             {"huge-alpha", pairs, {.alpha = std::nullopt, .alphaFloat64 = 1e39}, "alpha"},
             {"neg-int-alpha", pairs, {.alpha = std::nullopt, .alphaInt = -16}, "negative"},
             {"empty-base", {}, {.extra = {{".lora_a", {4, 2}, model::ggml::kF16, lora::Bytes(16, 0)},
                                           {".lora_b", {2, 4}, model::ggml::kF16, lora::Bytes(16, 0)}}},
              "no base tensor"},
         })
      rejectsLora([&] { static_cast<void>(loadWith(c.name, c.pairs, c.opts)); }, c.expected, c.name);

    const model::LoraAdapter onlySkipped =
        loadWith("skipped-only.gguf", {}, {.extra = {{"blk.0.ssm_a.lora_a", {8}, model::ggml::kF16, lora::Bytes(16, 0)},
                                                     {"blk.0.ssm_a.lora_b", {8}, model::ggml::kF16, lora::Bytes(16, 0)}}});
    require(onlySkipped.size() == 0 && onlySkipped.skipped().size() == 1 &&
                onlySkipped.skipped()[0].reason == "1-D tensor",
            "skipped-only adapter must load cleanly with zero 2-D pairs");
    std::cout << "lora-adapter: all checks passed\n";
  } catch (const std::exception &error) {
    std::cout << "FAIL " << error.what() << '\n';
    return 1;
  }
  return 0;
}
