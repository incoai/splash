// Muse Glimmer's target on a small seeded GGUF of the family, against the fp32 reference forward of the same file
// (dev/tools/muse_glimmer_reference.py).

#include "Bfloat16.hpp"
#include "MuseGlimmerFixtures.hpp"
#include "TargetHarness.hpp"
#include "TestCheckpoint.hpp"
#include "TestFiles.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "metal/BackendInstrumentation.hpp"
#include "ops/AneFfn.hpp"
#include "ops/Vision.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

// The reference's run read these seeds; the prompt's last row selects its token well ahead of the next (expected.json's
// first_token_margin).
constexpr uint32_t kSeed = 4127, kPromptSeed = 5004;
constexpr uint32_t kPromptRows = 3072;
constexpr uint32_t kCommandRows = model::ExecutionLimits::prefillTokenBudget;
// The draft reads every layer.
constexpr uint32_t kLayers = 8;
// Either side of a page, of a chunk's half and of the window's edge (row 2048 is the first that drops a key), and the
// last.
constexpr std::array<uint32_t, 12> kSampledRows{0, 1, 31, 32, 1023, 1024, 2046, 2047, 2048, 2049, 2080, 3071};
// Inside a page.
constexpr uint32_t kSplitRow = 1500;
// The lanes' prompts are prefixes of the prompt, whose logits the reference holds.
constexpr uint32_t kLanes = 4;
constexpr std::array<uint32_t, kLanes> kLaneRows{1, 2, 33, 1000};
// In the fixture's order; the last is the first token after the prompt.
constexpr std::array<uint32_t, kLanes + 3> kLogitRows{0, 1, 32, 999, kCommandRows - 1, kPromptRows - 1, kPromptRows};
static_assert(kLayers <= model::ExecutionLimits::maximumDraftTargetLayers && kSampledRows.back() == kPromptRows - 1 &&
              kPromptRows > kCommandRows && kPromptRows - kCommandRows <= kCommandRows && kSplitRow <= kCommandRows &&
              kPromptRows - kSplitRow <= kCommandRows && kSplitRow % kv::kPageTokens);

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

// Three sliding layers and a full one, twice, so that sliding layers read a full layer's rows.
model::MuseGlimmerLayout fixtureLayout(uint32_t hidden = 768) {
  model::MuseGlimmerLayout layout = gguf_fixtures::museGlimmerLayout(hidden, 1024, 1024);
  layout.layers = kLayers;
  layout.slidingLayers = 0b0111'0111;
  layout.unrotatedLayers = 0b1000'1000;
  return layout;
}

// Over random bytes a dmin of 7.5 d centres a Q4_K block on zero, and its root mean square is 258 d.
constexpr float kQ4KMin = 7.5F, kQ4KSize = 258.0F;

// Each block's root mean square is 0.75 to 1.25 of `size`.
void scaleBlocks(gguf_fixtures::Tensor &tensor, float size, std::mt19937 &rng) {
  const uint64_t blockBytes = kQuantFormats[gguf_reference::Q4K].block_bytes;
  for (uint64_t at = 0; at < tensor.data.size(); at += blockBytes) {
    const float d = (0.75F + 0.5F * float(rng() >> 8) * 0x1p-24F) * size / kQ4KSize;
    const std::array<uint16_t, 2> scales{gguf_reference::f2h(d), gguf_reference::f2h(kQ4KMin * d)};
    std::memcpy(tensor.data.data() + at, scales.data(), sizeof scales);
  }
}

// Relative to a checkpoint's sizes, each chosen so that a mechanism of the family weighs in the outputs compared.
constexpr float kTokenSize = 0.25F, kQueryKeySize = 1.0F / 128, kOutputSize = 1.0F / 16, kPostNormSize = 0.25F,
                kFinalNormSize = 40.0F;
float sizeOf(std::string_view name) {
  for (const auto &[tensor, size] :
       {std::pair{"token_embd.weight", kTokenSize}, std::pair{"attn_q.weight", kQueryKeySize},
        std::pair{"attn_k.weight", kQueryKeySize}, std::pair{"attn_v.weight", kOutputSize},
        std::pair{"attn_output.weight", kOutputSize}, std::pair{"ffn_up.weight", kOutputSize},
        std::pair{"ffn_down.weight", kOutputSize}, std::pair{"post_attention_norm.weight", kPostNormSize},
        std::pair{"post_ffw_norm.weight", kPostNormSize}, std::pair{"output_norm.weight", kFinalNormSize}})
    if (name.ends_with(tensor)) return size;
  return 1.0F;
}

// The converter's tensors, one seed each in file order from kSeed + 1, in the sizes above (sizeOf).
std::vector<gguf_fixtures::Tensor> seededTensors(const model::MuseGlimmerLayout &layout) {
  gguf_fixtures::TensorTypes types;
  for (const char *name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
                           "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "output.weight",
                           "token_embd.weight"})
    types[name] = gguf_fixtures::kQ4_K;
  std::vector<gguf_fixtures::Tensor> tensors = gguf_fixtures::museGlimmerTable(layout, types);
  uint32_t seed = kSeed;
  for (gguf_fixtures::Tensor &tensor : tensors) {
    const uint64_t inputs = tensor.dims[0], rows = tensor.dims.size() > 1 ? tensor.dims[1] : 1;
    const float size = sizeOf(tensor.name);
    std::mt19937 rng(++seed);
    if (tensor.type == gguf_fixtures::kQ4_K) {
      tensor.data = gguf_fixtures::fixture(gguf_reference::Q4K, uint32_t(rows), uint32_t(inputs), seed);
      scaleBlocks(tensor, size / std::sqrt(float(inputs)), rng);
      continue;
    }
    tensor.data = gguf_fixtures::floatValues(inputs, seed);
    const bool query = tensor.name.ends_with("attn_q_norm.weight"), key = tensor.name.ends_with("attn_k_norm.weight");
    for (uint64_t i = 0; i < inputs; ++i) {
      float value;
      std::memcpy(&value, tensor.data.data() + i * 4, 4);
      value = query ? model::MuseGlimmerLayout::queryScale : key ? 1.0F : value * size;
      std::memcpy(tensor.data.data() + i * 4, &value, 4);
    }
  }
  return tensors;
}

std::vector<uint32_t> prompt(uint32_t tokens) {
  std::mt19937 rng(kPromptSeed);
  std::vector<uint32_t> ids(kPromptRows);
  for (uint32_t &id : ids) id = rng() % tokens;
  return ids;
}

model::DFlashDraftLayout draftReading(const model::MuseGlimmerLayout &layout) {
  std::array<uint32_t, kLayers> ids;
  std::iota(ids.begin(), ids.end(), 0u);
  return model::draftLayout(layout.hiddenSize, layout.vocabularySize, 1, 256, layout.rotaryTheta, ids,
                            {.longestBlock = SPLASH_DRAFT_LONG_QUERY_ROWS}, layout.rmsEpsilon);
}

// The GGUF in target/ and the draft's zero weights in draft/.
struct Fixture final {
  std::filesystem::path root;
  model::MuseGlimmerLayout layout;

  [[nodiscard]] model::ModelDescriptor descriptor() const {
    return model::makeModelDescriptor("muse-glimmer-target-test", layout, draftReading(layout),
                                      ops::visionLayout(layout.visionTower, layout.hiddenSize),
                                      model::TargetSource::Gguf, model::VisionSource::None);
  }
};

Fixture writeFixture(const std::filesystem::path &root, uint32_t hidden = 768) {
  const Fixture fixture{root, fixtureLayout(hidden)};
  std::filesystem::create_directories(root / "target");
  gguf_fixtures::writeMuseGlimmerGguf(root / "target" / "muse-glimmer-fixture.gguf", seededTensors(fixture.layout),
                                      fixture.layout);
  test::writeSyntheticShard(root / "draft" / "model.safetensors", test::draftTensors(draftReading(fixture.layout)));
  return fixture;
}

// The captured rows from `first` on, the last row's logits and token, and the last decode cycle's logits where one ran.
struct Run final {
  uint32_t first = 0;
  std::vector<uint16_t> captured;
  std::vector<float> logits;
  uint32_t firstToken = 0;
  std::vector<float> decoded;
  // The tokens that cycle copied from the prompt.
  size_t copied = 0;
  // The cycles' choices; none under --verify-rows all.
  std::vector<model::RuntimeInstrumentation::StepChoice> choices;
};

class Harness final : test::TargetHarness {
public:
  Harness(metal::MetalBackend &backend, model::LoadedModel &model, kv::Format format = kv::Format::BFloat16,
          ops::Int8Activations int8 = ops::Int8Activations::Off)
      : TargetHarness(backend, model, kLanes, kPromptRows, format, int8),
        hidden_(std::visit([](const auto &layout) { return layout.hiddenSize; }, model.descriptor.target)) {}

  // The first of a start's prefill warmups, with a split given before it.
  void warm(ops::AneFfn &split) {
    model::RuntimeContext context = this->context();
    context.aneSplit = &split;
    static_cast<void>(model::Runtime(context).warmupPrefill(kCommandRows, model::PrefillWarmup::RunFirstLayers));
  }

  // `passes` a command (BatchPlan::passes); a stop token does not end the request, so every decode cycle runs.
  Run run(std::span<const uint32_t> ids, std::span<const uint32_t> commands, uint32_t passes, uint32_t cycles = 0,
          ops::AneFfn *split = nullptr, uint32_t maxNewTokens = 2,
          model::VerifyRows verifyRows = model::VerifyRows::Auto) {
    model::RuntimeContext context = this->context();
    context.verifyRows = verifyRows;
    context.aneSplit = split;
    model::Runtime executor(context);
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    EngineRequest request;
    request.id = ++id_;
    request.prompt.assign(ids.begin(), ids.end());
    request.maxNewTokens = maxNewTokens;
    request.flags = RequestIgnoreEndOfSequence;
    executor.beginColdRequest(request.modelView(), 0);
    const auto rows = static_cast<uint32_t>(ids.size());
    Run result;
    // A cold prompt's draft context is its last window's rows (planDraftContext).
    result.first = rows - std::min(rows, model::ExecutionLimits::draftContextTokens);
    std::optional<uint32_t> firstToken;
    uint32_t offset = 0;
    for (const uint32_t count : commands) {
      BatchPlan plan{.kind = WorkKind::Prefill, .items = {{request.id, count, offset}},
                     .decodeStage = DecodeStage::Regular, .passes = passes};
      ModelBatchItem item = windowed(ModelBatchItem{request.id, offset, count, pageTable_, 1});
      item.inputTokens = ids.subspan(offset, count);
      for (uint32_t pass = 0; pass < passes; ++pass) {
        const std::vector<ModelStepResult> results = executor.prefill(plan, std::span(&item, 1));
        require(results.size() == 1 && results[0].failure.empty(),
                "prefill failed: " + (results.empty() ? std::string("no result") : results[0].failure));
        firstToken = results[0].firstToken;
        if (pass + 1 < passes) plan = followingPass(plan, executor.commandLimits().layers);
      }
      const uint32_t begin = std::max(offset, result.first);
      offset += count;
      if (begin >= offset) continue;
      const std::span<const uint16_t> captured = model::RuntimeInstrumentation::lastCapturedRows(executor);
      const uint64_t values = uint64_t{offset - begin} * kLayers * hidden_;
      require(captured.size() >= values, "a command captured fewer rows than its draft's context holds of it");
      result.captured.insert(result.captured.end(), captured.begin(), captured.begin() + values);
    }
    require(offset == rows && firstToken, "the prompt's commands did not end it");
    const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, 0);
    result.logits.assign(logits.begin(), logits.begin() + vocabulary_);
    result.firstToken = *firstToken;
    for (uint32_t cycle = 0, position = rows; cycle < cycles; ++cycle) {
      BatchPlan decode{.kind = WorkKind::Decode, .items = {{request.id, 0}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem step = windowed(ModelBatchItem{request.id, position, 0, pageTable_, 1});
      const std::vector<ModelStepResult> decoded = executor.decode(decode, std::span(&step, 1));
      require(decoded.size() == 1 && decoded[0].failure.empty(),
              "a decode cycle failed: " + (decoded.empty() ? std::string("no result") : decoded[0].failure));
      position += static_cast<uint32_t>(decoded[0].outputTokens.size());
      const std::span<const float> stepLogits = model::RuntimeInstrumentation::lastLogits(executor, 0);
      result.decoded.assign(stepLogits.begin(), stepLogits.begin() + vocabulary_);
      result.copied = model::RuntimeInstrumentation::lookupChain(executor, request.id).size();
    }
    result.choices = model::RuntimeInstrumentation::takeStepChoices(executor);
    executor.end(request.id);
    return result;
  }

  std::vector<test::LaneLogits> runLanes(const std::vector<std::vector<uint32_t>> &prompts) {
    model::Runtime executor(context());
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    return TargetHarness::runLanes(executor, prompts, RequestIgnoreEndOfSequence);
  }

private:
  uint32_t hidden_;
};

struct Expected final {
  std::vector<float> outputs;
  std::vector<float> logitRows;
  uint32_t tokens = 0;

  [[nodiscard]] std::span<const float> logits(uint32_t row) const {
    const auto at = std::ranges::find(kLogitRows, row);
    require(at != kLogitRows.end(), "the fixture holds no logits of row " + std::to_string(row));
    return std::span(logitRows).subspan(uint64_t(at - kLogitRows.begin()) * tokens, tokens);
  }
};

Expected readExpected(const std::filesystem::path &directory, const model::MuseGlimmerLayout &layout) {
  std::ifstream file(directory / "expected.f32", std::ios::binary);
  Expected expected{std::vector<float>(uint64_t{kLayers} * kSampledRows.size() * layout.hiddenSize),
                    std::vector<float>(kLogitRows.size() * uint64_t{layout.vocabularySize}), layout.vocabularySize};
  for (std::vector<float> *values : {&expected.outputs, &expected.logitRows})
    file.read(reinterpret_cast<char *>(values->data()), static_cast<std::streamsize>(values->size() * 4));
  require(file && file.peek() == EOF, "expected.f32 is not the fixture's outputs (" + directory.string() + ")");
  return expected;
}

// Mean |engine - reference| over mean |reference| at the sampled rows: 1.5 times the most an M4, an M5 Max and an M6
// measured. A residual stream held in bf16 exceeds them.
constexpr std::array<double, kLayers> kOutputBounds{0.0034, 0.0045, 0.0055, 0.0058, 0.0064, 0.0072, 0.0079, 0.0082};
// Twice the most the three devices measured (KL); a residual stream held in bf16 exceeds it.
constexpr double kLogitsBound = 0.00035;

// The mean absolute difference over the mean absolute value at the sampled rows from `from` on, and those rows' count.
std::pair<double, uint32_t> relativeError(const Run &run, uint32_t layer, uint32_t from, const Expected &expected,
                                          uint32_t hidden) {
  const uint64_t end = run.first + run.captured.size() / (uint64_t{kLayers} * hidden);
  double difference = 0.0, magnitude = 0.0;
  uint32_t rows = 0;
  for (uint32_t sample = 0; sample < kSampledRows.size(); ++sample) {
    const uint32_t row = kSampledRows[sample];
    if (row < from || row >= end) continue;
    require(row >= run.first, "a run captured no row " + std::to_string(row));
    ++rows;
    const uint16_t *got = run.captured.data() + (uint64_t{row - run.first} * kLayers + layer) * hidden;
    const float *want = expected.outputs.data() + (uint64_t{layer} * kSampledRows.size() + sample) * hidden;
    for (uint32_t column = 0; column < hidden; ++column) {
      difference += std::abs(widenBfloat16(got[column]) - want[column]);
      magnitude += std::abs(want[column]);
    }
  }
  return {difference / magnitude, rows};
}

struct Loaded final {
  Loaded(const char *metallib, const std::filesystem::path &fixtureDirectory)
      : fixture(writeFixture(root.path())), expected(readExpected(fixtureDirectory, fixture.layout)),
        ids(prompt(fixture.layout.vocabularySize)), backend(metallib),
        model(model::loadModel(backend, root.path(), fixture.descriptor())) {}

  test::TemporaryDirectory root{"muse-glimmer-target-test"};
  Fixture fixture;
  Expected expected;
  std::vector<uint32_t> ids;
  metal::MetalBackend backend;
  model::LoadedModel model;
};

std::vector<std::vector<uint32_t>> lanePrompts(const std::vector<uint32_t> &ids) {
  std::vector<std::vector<uint32_t>> prompts;
  for (const uint32_t rows : kLaneRows) prompts.emplace_back(ids.begin(), ids.begin() + rows);
  return prompts;
}

// Which decode cycles run their draft, and which leave the next one's layers behind them, a tail.
int runDraftDecisions(Harness &harness, metal::MetalBackend &backend, std::span<const uint32_t> ids) {
  int failures = 0;
  const auto check = [&](bool holds, const char *what) {
    std::printf("%s%s\n", holds ? "" : "FAIL: ", what);
    failures += !holds;
  };
  const auto run = [&](std::span<const uint32_t> prompt, uint32_t cycles, uint32_t tokensLeft,
                       model::VerifyRows verifyRows = model::VerifyRows::Auto) {
    return harness.run(prompt, std::array{static_cast<uint32_t>(prompt.size())}, 1, cycles, nullptr, tokensLeft,
                       verifyRows);
  };
  // Rows, a token and the rows again, after which the target selects that token.
  const auto copyOf = [&](std::span<const uint32_t> rows) {
    std::vector<uint32_t> copy(rows.begin(), rows.end());
    copy.push_back(0);
    copy.insert(copy.end(), rows.begin(), rows.end());
    for (uint32_t tries = 0; tries < 8; ++tries) copy[rows.size()] = run(copy, 0, 2).firstToken;
    return copy;
  };
  // Its first token is sure, a block of its tokens is not.
  const std::vector<uint32_t> copy = copyOf(ids.first(40));
  const auto kernels = [&](uint32_t tokensLeft, model::VerifyRows verifyRows) {
    metal::BackendInstrumentation::captureCommands(backend, true);
    require(run(copy, 1, tokensLeft, verifyRows).copied, "a cycle copied nothing");
    metal::BackendInstrumentation::captureCommands(backend, false);
    std::vector<std::string> names;
    for (const metal::CapturedCommand &command : metal::BackendInstrumentation::takeCapturedCommands(backend))
      for (const metal::ComputeDispatch &dispatch : command.dispatches) names.push_back(dispatch.pipelineName);
    return names;
  };
  const auto drafts = [](const std::vector<std::string> &names) {
    return std::ranges::find(names, "draft_select_tree") != names.end();
  };
  const std::vector<std::string> two = kernels(2, model::VerifyRows::All);
  check(drafts(two) && two == kernels(64, model::VerifyRows::All),
        "a copy under --verify-rows all: the draft, and the same kernels with two tokens left as with 64");
  check(!drafts(kernels(2, model::VerifyRows::Auto)), "a cycle whose one copied token is sure: no draft");
  const auto continues = [&](std::span<const uint32_t> prompt) {
    return run(prompt, 2, 64).choices.at(1).continuesTail;
  };
  check(continues(ids.first(40)), "two cycles in a row: the second continues the tail of the first");
  // A block after a match of 63 tokens is not sure; after the longest, of 64, it is.
  check(!continues(copyOf(ids.first(62))), "a cycle whose next block is sure, though its own is not: no tail");
  return failures;
}

int runComparisons(Loaded &loaded) {
  const model::MuseGlimmerLayout &layout = loaded.fixture.layout;
  const Expected &expected = loaded.expected;
  const std::span<const uint32_t> ids = loaded.ids;
  int failures = 0;
  // The run's captured rows from `from` on, and its last row's logits against the reference's of `row`.
  const auto check = [&](const char *what, const Run &run, uint32_t from, uint32_t row) {
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      const auto [error, rows] = relativeError(run, layer, from, expected, layout.hiddenSize);
      const bool within = rows && error <= kOutputBounds[layer];
      std::printf("%s%s, layer %u's output at %u rows: mean|d|/mean|ref| %.5f (bound %.4f)\n", within ? "" : "FAIL: ",
                  what, layer, rows, error, kOutputBounds[layer]);
      failures += !within;
    }
    const double kl = test::klDivergence(expected.logits(row), run.logits);
    std::printf("%s%s, row %u's logits: KL %.3g (bound %.3g)\n", kl <= kLogitsBound ? "" : "FAIL: ", what, row, kl,
                kLogitsBound);
    failures += !(kl <= kLogitsBound);
  };
  Harness harness(loaded.backend, loaded.model);
  const std::array<uint32_t, 1> one{kCommandRows};
  check("the first 2048 rows in one command", harness.run(ids.first(kCommandRows), one, 1), 0, kCommandRows - 1);
  // The second command reads the K/V the first left.
  const std::array<uint32_t, 2> whole{kCommandRows, kPromptRows - kCommandRows};
  const Run run = harness.run(ids, whole, 1, 1);
  check("the prompt in commands of 2048 and 1024 rows", run, kCommandRows, kPromptRows - 1);
  const std::array<uint32_t, 2> split{kSplitRow, kPromptRows - kSplitRow};
  check("the prompt in commands of 1500 and 1572 rows", harness.run(ids, split, 1), kSplitRow, kPromptRows - 1);
  const std::span<const float> last = expected.logits(kPromptRows - 1);
  const auto selected = static_cast<uint32_t>(std::ranges::max_element(last) - last.begin());
  const double decodeKl = test::klDivergence(expected.logits(kPromptRows), run.decoded);
  const bool decoded = run.firstToken == selected && decodeKl <= kLogitsBound;
  std::printf("%sa decode step after the prompt: first token %u (the reference's %u), its row's logits KL %.3g "
              "(bound %.3g)\n",
              decoded ? "" : "FAIL: ", run.firstToken, selected, decodeKl, kLogitsBound);
  failures += !decoded;
  const std::vector<test::LaneLogits> lanes = harness.runLanes(lanePrompts(loaded.ids));
  bool finite = true;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const double kl = test::klDivergence(expected.logits(kLaneRows[lane] - 1), lanes[lane].prompt);
    std::printf("%slane %u of %u, a prompt of %u rows, its logits: KL %.3g (bound %.3g)\n",
                kl <= kLogitsBound ? "" : "FAIL: ", lane, kLanes, kLaneRows[lane], kl, kLogitsBound);
    failures += !(kl <= kLogitsBound);
    finite = finite && std::ranges::all_of(lanes[lane].step, [](float logit) { return std::isfinite(logit); });
  }
  std::printf("%sfour lanes: a decode step of the four ran\n", finite ? "" : "FAIL: ");
  failures += !finite;
  metal::BackendInstrumentation::captureCommands(loaded.backend, true);
  static_cast<void>(Harness(loaded.backend, loaded.model, kv::Format::Int8, ops::Int8Activations::On)
                        .run(ids, whole, 1, 1));
  bool bf16 = true;
  for (const metal::CapturedCommand &command : metal::BackendInstrumentation::takeCapturedCommands(loaded.backend))
    for (const metal::ComputeDispatch &dispatch : command.dispatches)
      bf16 = bf16 && !dispatch.pipelineName.starts_with("attention_q8q");
  std::printf("%sINT8 activations over INT8 K/V: bf16 queries\n", bf16 ? "" : "FAIL: ");
  failures += !bf16;
  metal::BackendInstrumentation::captureCommands(loaded.backend, false);
  return failures + runDraftDecisions(harness, loaded.backend, ids);
}

// On the kernels as serving compiles them.
int runBitwise(Loaded &loaded) {
  int failures = runComparisons(loaded);
  const std::span<const uint32_t> ids = loaded.ids;
  const uint32_t tokens = loaded.fixture.layout.vocabularySize;
  const auto check = [&](bool same, const std::string &what) {
    std::printf("%s%s\n", same ? "" : "FAIL: ", what.c_str());
    failures += !same;
  };
  // Stopped between every two layers, a command computes what it computes whole.
  Harness harness(loaded.backend, loaded.model);
  const std::array<uint32_t, 2> whole{kCommandRows, kPromptRows - kCommandRows};
  const Run run = harness.run(ids, whole, 1), cut = harness.run(ids, whole, kLayers);
  check(cut.captured == run.captured && cut.logits == run.logits,
        "the prompt's commands in passes of one layer each: the whole commands' bits");
  // So do commands of few rows: the norm a pass leaves its next is plain rows, whose Table16 the projection prepares
  // (Apple9).
  const std::array<uint32_t, 2> few{24, 16};
  const Run fewRun = harness.run(ids.first(40), few, 1), fewCut = harness.run(ids.first(40), few, kLayers);
  check(fewCut.captured == fewRun.captured && fewCut.logits == fewRun.logits,
        "a prompt in commands of 24 and 16 rows, in passes of one layer each: the whole commands' bits");
  // The Neural Engine splits rows of 1024 values, not 768. An evaluation that fails has the GPU alone run the command's
  // layers again, in its own chunks.
  const test::TemporaryDirectory root{"muse-glimmer-split-test"};
  const Fixture fixture = writeFixture(root.path(), 1024);
  model::LoadedModel model = model::loadModel(loaded.backend, root.path(), fixture.descriptor());
  Harness wide(loaded.backend, model);
  const ops::ExecutionPlans operators(loaded.backend.capabilities(), ops::Int8Activations::Off);
  const auto equal = [](const Run &a, const Run &b) {
    return a.captured == b.captured && a.logits == b.logits && a.decoded == b.decoded;
  };
  const Run alone = wide.run(ids, whole, 1, 1);
  const auto split = [&](uint64_t failing) {
    ane::ProgramInstrumentation::arm({.failingEvaluation = failing});
    ops::AneFfn ane(loaded.backend, operators.linear(), model::aneFfnLayers(model), {1, 1},
                    {ops::AneFfn::kMinimumRows, ops::AneFfn::kTwoStepRows}, nullptr, std::nullopt,
                    ops::AneFfn::End::PostNorm);
    if (!failing) wide.warm(ane);
    const Run run = wide.run(ids, whole, 1, 1, &ane);
    require(ane.retired() == (failing != 0), "the split stopped without a fault, or not at one");
    return run;
  };
  check(!equal(split(0), alone), "split commands: other bits than the GPU alone's");
  for (const uint64_t failing : {3u, 9u, 15u})
    check(equal(split(failing), alone),
          "split commands whose evaluation " + std::to_string(failing) + " failed: the GPU alone's bits");
  const std::vector<std::vector<uint32_t>> prompts = lanePrompts(loaded.ids);
  const std::vector<test::LaneLogits> lanes = harness.runLanes(prompts);
  // A lane reads its own pages and rows alone, so other prompts beside it change no bit.
  std::vector<std::vector<uint32_t>> others = prompts;
  for (uint32_t lane = 1; lane < kLanes; ++lane)
    for (uint32_t &id : others[lane]) id = (id + 101) % tokens;
  check(harness.runLanes(others)[0] == lanes[0], "lane 0 beside other prompts of the same lengths: the same bits");
  const std::vector<test::LaneLogits> same =
      harness.runLanes(std::vector<std::vector<uint32_t>>(kLanes, prompts[2]));
  bool alike = true;
  for (uint32_t lane = 1; lane < kLanes; ++lane) alike = alike && same[lane] == same[0];
  check(alike, "four lanes of one prompt: the same bits on every lane");
  return failures;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 4 && std::string_view(argv[2]) == "--write-fixture") {
        const std::filesystem::path directory(argv[3]);
        const Fixture fixture = writeFixture(directory);
        const std::vector<uint32_t> ids = prompt(fixture.layout.vocabularySize);
        std::ofstream file(directory / "prompt.u32", std::ios::binary);
        file.write(reinterpret_cast<const char *>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
        require(static_cast<bool>(file), "cannot write the prompt");
        std::printf("wrote %s/target/muse-glimmer-fixture.gguf and %s/prompt.u32\n", argv[3], argv[3]);
        return 0;
      }
      const bool bitwise = argc == 4 && std::string_view(argv[3]) == "bitwise";
      if (argc != 3 && !bitwise) {
        std::cerr << "usage: muse-glimmer-target METALLIB FIXTURE_DIR [bitwise] | METALLIB --write-fixture DIR\n";
        return 2;
      }
      // Shader validation compiles the kernels apart, which can move a value by its last bit.
      if (bitwise && splash::test::shaderValidation())
        throw std::runtime_error("bitwise runs without shader validation");
      Loaded loaded(argv[1], argv[2]);
      const int failures = bitwise ? runBitwise(loaded) : runComparisons(loaded);
      std::printf(failures ? "muse-glimmer-target: %d failures\n" : "muse-glimmer-target: passed\n", failures);
      return failures ? 1 : 0;
    } catch (const std::exception &error) {
      std::cerr << "muse-glimmer-target: " << error.what() << '\n';
      return 1;
    }
  }
}
