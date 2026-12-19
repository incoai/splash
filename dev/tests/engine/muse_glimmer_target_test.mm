// Muse Glimmer's target (model/MuseGlimmerTarget.cpp) on a small GGUF of the
// family (fixtureLayout: its attention's heads and window, which its kernels
// are compiled for, over eight layers of 768, two of its periods of three
// sliding layers and a full one, an FFN of 1024 and 1024 tokens), its values
// seeded (seededTensors), through its GGUF plan and its loader, with a
// DFlash2 draft of zero weights that reads every layer, against the fp32
// reference forward of the same file (dev/tools/muse_glimmer_reference.py),
// whose outputs the fixture directory holds. The draft's captures are the
// rows each layer writes, so a run checks every layer's output at the rows
// its draft's context holds, the last 2048 of its prompt.
//
// A prefill command of the family holds at most 2048 rows
// (model::commandLimits), the keys of its window, so no row of a prompt's
// first command drops a key: the prompt's 3072 ids take two commands, and the
// rows of the second read the K/V the first left, a sliding layer's the 2048
// keys that end at each row, the first 1 to 1024 of the prompt's dropped, and
// a full layer's every key. Within bounds, plain and under shader validation:
// - the prompt's first 2048 rows in one command: every layer's output at the
//   sampled rows and the logits of the last;
// - the prompt in two commands, 2048 rows and the rest: every layer's output
//   at the sampled rows of the second and the logits of its last row;
// - the prompt split inside a page, 1500 rows and the rest: the same;
// - a decode step after the prompt: the first token is the one the
//   reference's logits select, and the logits of the step's first row, that
//   token at position 3072, are the reference's of the prompt and the token;
// - four lanes, prefixes of the prompt in one prefill command: each lane's
//   logits, and a decode step of the four, which runs.
// What only an uninstrumented run holds (`bitwise`), as shader validation
// compiles the kernels apart (qwen4_kernels_test.mm), after the comparisons
// above, which it holds on the kernels as serving compiles them:
// - bit for bit: the prompt's two commands in passes of one layer each, a
//   command stopping between every two layers, as whole (its token rows pass
//   their norm once, before the first layer); a prompt in commands of 24 and
//   16 rows alike; a lane beside other prompts of the same lengths; four
//   lanes of one prompt alike.
//
//   muse-glimmer-target METALLIB FIXTURE_DIR [bitwise]
//   muse-glimmer-target METALLIB --write-fixture DIR
//
// FIXTURE_DIR holds expected.f32 and expected.json (the reference's run, the
// commands that regenerate it and the file's hash, dev/tools/
// muse_glimmer_target_fixture.py); --write-fixture writes the GGUF and the
// prompt's ids (prompt.u32) the reference reads, to DIR.

#include "Bfloat16.hpp"
#include "MuseGlimmerFixtures.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/Types.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "ops/PageStorage.hpp"
#include "ops/Vision.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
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

// The fixture's values and prompt, which the reference's run read: a seed,
// and 3072 ids drawn from another, 1024 past the 2048 keys a sliding row
// reads. The prompt's seed is one whose last row's logits select their token
// well ahead of the next (by 2.1, expected.json's first_token_margin), so
// that the first token is the reference's whatever the engine's rounding.
constexpr uint32_t kSeed = 4127, kPromptSeed = 5004;
constexpr uint32_t kPromptRows = 3072;
// The most rows of a prefill command of the family, the keys of its window
// (Harness::run holds the runtime to it).
constexpr uint32_t kCommandRows = model::ExecutionLimits::prefillTokenBudget;
// The fixture's layers, each of which its draft reads.
constexpr uint32_t kLayers = 8;
// The rows compared: the first, either side of a page, of a chunk's half and
// of the window's edge (row 2047 is the last that reads every key, row 2048
// the first that drops one), a page into the second command, and the last.
constexpr std::array<uint32_t, 12> kSampledRows{0, 1, 31, 32, 1023, 1024, 2046, 2047, 2048, 2049, 2080, 3071};
// Where the split run cuts the prompt: inside a page.
constexpr uint32_t kSplitRow = 1500;
// The lanes of the several-lane case and their prompts' rows, prefixes of the
// prompt, whose logits the reference's run of the prompt holds.
constexpr uint32_t kLanes = 4;
constexpr std::array<uint32_t, kLanes> kLaneRows{1, 2, 33, 1000};
// The rows whose logits the fixture holds, in its order: each lane's last,
// the first command's last, the prompt's last, and the row of the first
// token after the prompt.
constexpr std::array<uint32_t, kLanes + 3> kLogitRows{0, 1, 32, 999, kCommandRows - 1, kPromptRows - 1, kPromptRows};
static_assert(kLayers <= model::ExecutionLimits::maximumDraftTargetLayers && kSampledRows.back() == kPromptRows - 1 &&
              kPromptRows > kCommandRows && kPromptRows - kCommandRows <= kCommandRows && kSplitRow <= kCommandRows &&
              kPromptRows - kSplitRow <= kCommandRows && kSplitRow % kv::kPageTokens);

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

// The family's attention over eight layers, three sliding layers and then a
// full one without RoPE, twice, so that sliding layers read a full layer's
// rows and a block's window unit holds layers either side of one.
model::MuseGlimmerLayout fixtureLayout() {
  model::MuseGlimmerLayout layout = gguf_fixtures::museGlimmerLayout(768, 1024, 1024);
  layout.layers = kLayers;
  layout.slidingLayers = 0b0111'0111;
  layout.unrotatedLayers = 0b1000'1000;
  return layout;
}

// A Q4_K block's values are d x scale x code - dmin x min, of a 6-bit scale
// and min a group of 32 values and a 4-bit code a value. Over random bytes a
// dmin of 7.5 d, the codes' mean, centres the values on zero, and their root
// mean square is 258 d.
constexpr float kQ4KMin = 7.5F, kQ4KSize = 258.0F;

// The blocks of a Q4_K tensor of random bytes given their scales, so that its
// values are of root mean square `size`, each block's a little apart (0.75
// to 1.25 of it).
void scaleBlocks(gguf_fixtures::Tensor &tensor, float size, std::mt19937 &rng) {
  const uint64_t blockBytes = kQuantFormats[gguf_reference::Q4K].block_bytes;
  for (uint64_t at = 0; at < tensor.data.size(); at += blockBytes) {
    const float d = (0.75F + 0.5F * float(rng() >> 8) * 0x1p-24F) * size / kQ4KSize;
    const std::array<uint16_t, 2> scales{gguf_reference::f2h(d), gguf_reference::f2h(kQ4KMin * d)};
    std::memcpy(tensor.data.data() + at, scales.data(), sizeof scales);
  }
}

// The sizes of the fixture's weights beside a checkpoint's (a projection's
// about 1 / sqrt(inputs), as its training leaves them, and a norm's 0.5 to 1
// of either sign), each chosen so that a mechanism of the family weighs in
// the outputs compared:
// - the token table's a quarter: a token row's mean square is then about
//   eight times its norm's epsilon, which moves the row by a twentieth;
// - the query and key projections' a 128th: a head's queries and keys are
//   then of a mean square about six times their norms' epsilon, which
//   softens every score by an eighth;
// - the value and output projections' and the FFN's up and down projections'
//   a sixteenth: a sublayer's output is then of a mean square of one to six
//   millionths, which its post norm's epsilon (1e-8) leaves and a norm's own
//   would shrink;
// - the post norms' a quarter: each sublayer then moves its rows by a
//   quarter of a norm's weight, as a trained model's layers move them a
//   little, and rounding differences do not grow from one layer to the next;
// - the final norm's 40 times: its head's logits, times the family's
//   multiplier, then spread 6 to 7 either side of zero, so that its softcap
//   of 20 bends the largest.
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

// The fixture's tensors, as the family's converter writes them
// (gguf_fixtures::museGlimmerTable): its projections, head and token table
// Q4_K, as its release's, and its norms F32; each of seeded values, one seed
// each in file order from kSeed + 1, in its size (sizeOf); and the q and k
// norms the scale of the family's queries and 1 in every weight, as every
// GGUF of it holds them (a checkpoint's q and k norms have no weights, and
// its plan reorders the rows they scale).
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

// The fixture's draft, of one layer, reading every layer of the target; its
// norms of the family's epsilon, as its released draft's.
model::DFlashDraftLayout draftReading(const model::MuseGlimmerLayout &layout) {
  std::array<uint32_t, kLayers> ids;
  std::iota(ids.begin(), ids.end(), 0u);
  return model::draftLayout(layout.hiddenSize, layout.vocabularySize, 1, 256, layout.rotaryTheta, ids, {},
                            layout.rmsEpsilon);
}

// A model root of the fixture: its GGUF in target/ and its draft's weights,
// all zero, in draft/, as an installation holds them.
struct Fixture final {
  std::filesystem::path root;
  model::MuseGlimmerLayout layout = fixtureLayout();

  // Without vision.
  [[nodiscard]] model::ModelDescriptor descriptor() const {
    return model::makeModelDescriptor("muse-glimmer-target-test", layout, draftReading(layout),
                                      ops::visionLayout(layout.visionTower, layout.hiddenSize),
                                      model::TargetSource::Gguf, model::VisionSource::None);
  }
};

Fixture writeFixture(const std::filesystem::path &root) {
  Fixture fixture;
  fixture.root = root;
  std::filesystem::create_directories(root / "target");
  gguf_fixtures::writeMuseGlimmerGguf(root / "target" / "muse-glimmer-fixture.gguf", seededTensors(fixture.layout),
                                      fixture.layout);
  test::writeSyntheticShard(root / "draft" / "model.safetensors", test::draftTensors(draftReading(fixture.layout)));
  return fixture;
}

// What a prompt's run leaves: the rows its commands captured, the output of
// each layer (bf16, the layers' hidden values in their order) at each row of
// the prompt from `first` on, the rows its draft's context holds; its last
// row's logits and the token they selected; and, of a run that decoded, the
// logits of its decode step's first row, that token after the prompt.
struct Run final {
  uint32_t first = 0;
  std::vector<uint16_t> captured;
  std::vector<float> logits;
  uint32_t firstToken = 0;
  std::vector<float> decoded;
};

// A runtime over the loaded model, its KV and state for one request.
class Harness final {
public:
  Harness(metal::MetalBackend &backend, model::LoadedModel &model)
      : backend_(backend), model_(model), operators_(backend.capabilities(), ops::Int8Activations::Off),
        governor_(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1, queryHostMemory, 0),
        claim_(governor_, governor_.ledger().open({.cls = ClaimClass::Floor})),
        hidden_(std::visit([](const auto &layout) { return layout.hiddenSize; }, model.descriptor.target)),
        vocabulary_(std::visit([](const auto &layout) { return layout.vocabularySize; }, model.descriptor.target)) {
    const kv::Layout layout = model.targetKvLayout(kv::Format::BFloat16);
    const uint32_t extent = layout.maximumExtentPages();
    lanePages_ = (kPromptRows + 2 * kv::kPageTokens - 1) / kv::kPageTokens;
    // Each block's window unit lies past every lane's base pages: base page p's
    // j-th window page is p + (j + 1) x kLanes x lanePages_.
    const uint32_t stride = kLanes * lanePages_;
    const uint32_t pageCount = (stride * layout.blockPages() + extent - 1) / extent * extent;
    for (uint32_t table = 0; table + 1 < layout.blockPages(); ++table) windowOffsets_.push_back((table + 1) * stride);
    pages_ = std::make_unique<kv::PageStorage>(backend, governor_.allocationAdmission(), layout, pageCount, extent);
    for (uint32_t index = 0; index < pageCount / extent; ++index)
      require(static_cast<bool>(pages_->allocateExtent(index)), "could not allocate the KV extents");
    states_ = std::make_unique<model::QwenStateStorage>(backend, governor_.allocationAdmission(),
                                                        model.stateLayout(ops::GdnStateFormat::Float32), nullptr);
    pageTable_.resize(lanePages_);
    std::iota(pageTable_.begin(), pageTable_.end(), 0u);
  }

  // The prompt `ids` in commands of `commands` rows each (their sum the
  // prompt's), each in `passes` passes over the layers (BatchPlan::passes),
  // then, where `decodes`, a decode step. A stop token selected first does
  // not end the request, so the step runs whatever the seeded head selects.
  Run run(std::span<const uint32_t> ids, std::span<const uint32_t> commands, uint32_t passes, bool decodes = false) {
    model::RuntimeContext context{backend_, model_, *pages_, *states_, operators_};
    model::Runtime executor(context);
    require(executor.commandLimits().commandRows == kCommandRows,
            "a prefill command holds another count of rows than the prompt's commands are cut for");
    EngineRequest request;
    request.id = ++id_;
    request.prompt.assign(ids.begin(), ids.end());
    request.maxNewTokens = 2;
    request.flags = RequestIgnoreEndOfSequence;
    executor.beginColdRequest(request.modelView(), 0);
    const auto rows = static_cast<uint32_t>(ids.size());
    Run result;
    // A cold prompt's draft context is its last window's rows
    // (planDraftContext), which its commands capture in their order.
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
      const std::span<const uint16_t> captured = model::RuntimeInstrumentation::lastCapturedRows(executor, 0);
      const uint64_t values = uint64_t{offset - begin} * kLayers * hidden_;
      require(captured.size() >= values, "a command captured fewer rows than its draft's context holds of it");
      result.captured.insert(result.captured.end(), captured.begin(), captured.begin() + values);
    }
    require(offset == rows && firstToken, "the prompt's commands did not end it");
    const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, 0);
    result.logits.assign(logits.begin(), logits.begin() + vocabulary_);
    result.firstToken = *firstToken;
    if (decodes) {
      BatchPlan decode{.kind = WorkKind::Decode, .items = {{request.id, 0}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem step = windowed(ModelBatchItem{request.id, rows, 0, pageTable_, 1});
      const std::vector<ModelStepResult> decoded = executor.decode(decode, std::span(&step, 1));
      require(decoded.size() == 1 && decoded[0].failure.empty(),
              "the decode step failed: " + (decoded.empty() ? std::string("no result") : decoded[0].failure));
      const std::span<const float> stepLogits = model::RuntimeInstrumentation::lastLogits(executor, 0);
      result.decoded.assign(stepLogits.begin(), stepLogits.begin() + vocabulary_);
    }
    executor.end(request.id);
    return result;
  }

  // Each prompt on its own lane, their rows in one prefill command (a chunk of
  // several sequences), then one decode step of every lane: each lane's
  // logits after its prompt and of its decode step's first row, the token its
  // prompt selected.
  std::vector<std::array<std::vector<float>, 2>> runLanes(const std::vector<std::vector<uint32_t>> &prompts) {
    model::RuntimeContext context{backend_, model_, *pages_, *states_, operators_};
    model::Runtime executor(context);
    const auto lanes = static_cast<uint32_t>(prompts.size());
    std::vector<std::vector<uint32_t>> tables(lanes);
    BatchPlan prefill{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> items;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      EngineRequest request;
      request.id = ++id_;
      request.prompt = prompts[lane];
      request.maxNewTokens = 2;
      request.flags = RequestIgnoreEndOfSequence;
      executor.beginColdRequest(request.modelView(), lane);
      tables[lane].resize(lanePages_);
      std::iota(tables[lane].begin(), tables[lane].end(), lane * lanePages_);
      const auto rows = static_cast<uint32_t>(prompts[lane].size());
      prefill.items.push_back({request.id, rows, 0});
      ModelBatchItem &item = items.emplace_back(windowed(ModelBatchItem{request.id, 0, rows, tables[lane], 1}));
      item.inputTokens = prompts[lane];
    }
    std::vector<std::array<std::vector<float>, 2>> result(lanes);
    const std::vector<ModelStepResult> prefilled = executor.prefill(prefill, items);
    require(prefilled.size() == lanes, "a prefill of several sequences returned another count of results");
    BatchPlan decode{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> steps;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      require(prefilled[lane].failure.empty() && prefilled[lane].firstToken, "a lane's prefill failed");
      const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, lane);
      result[lane][0].assign(logits.begin(), logits.begin() + vocabulary_);
      decode.items.push_back({items[lane].requestId, 0});
      steps.push_back(windowed(ModelBatchItem{items[lane].requestId, prompts[lane].size(), 0, tables[lane], 1}));
    }
    const std::vector<ModelStepResult> decoded = executor.decode(decode, steps);
    require(decoded.size() == lanes, "a decode step of several lanes returned another count of results");
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      require(decoded[lane].failure.empty(), "a lane's decode step failed: " + decoded[lane].failure);
      const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, lane);
      result[lane][1].assign(logits.begin(), logits.begin() + vocabulary_);
      executor.end(items[lane].requestId);
    }
    return result;
  }

private:
  // The item with the window tables of its base pages (windowOffsets_).
  ModelBatchItem windowed(ModelBatchItem item) {
    std::vector<std::vector<uint32_t>> &tables = windowTables_.emplace_back();
    for (const uint32_t offset : windowOffsets_) {
      std::vector<uint32_t> &table = tables.emplace_back();
      for (const uint32_t page : item.pageTable) table.push_back(page + offset);
    }
    item.windowTables = tables;
    return item;
  }

  metal::MetalBackend &backend_;
  model::LoadedModel &model_;
  ops::ExecutionPlans operators_;
  MemoryGovernor governor_;
  MemoryGovernor::Scope claim_;
  std::unique_ptr<kv::PageStorage> pages_;
  // The distance from a block's base page to each page of its window unit.
  std::vector<uint32_t> windowOffsets_;
  // The window tables of the items windowed() gave them, kept while the
  // items name them.
  std::deque<std::vector<std::vector<uint32_t>>> windowTables_;
  std::unique_ptr<model::QwenStateStorage> states_;
  std::vector<uint32_t> pageTable_;
  uint32_t hidden_ = 0;
  uint32_t vocabulary_ = 0;
  uint32_t lanePages_ = 0;
  uint64_t id_ = 0;
};

// The reference's outputs: each layer's output at the sampled rows, and the
// logits of kLogitRows' rows.
struct Expected final {
  std::vector<float> outputs;
  std::vector<float> logitRows;
  uint32_t tokens = 0;

  // The logits of row `row`, one of kLogitRows.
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

// Each layer's output against the fp32 reference, the engine's most exact
// path (bf16 KV and activations): mean |engine - reference| over mean
// |reference| at the sampled rows a run compares, at most its bound, one and
// a half times the most an M4 (Apple9), an M5 Max (Apple10) and an M6
// (Apple11) measured of the three runs, plain and under shader validation,
// with the residual stream held in fp32 (2026-12-19: 0.0023 at layer 0 to
// 0.0055 at layer 7). Held in bf16, as before, it measured 0.0034 to 0.0094,
// past the bounds from layer 3 on. The reference's forward with its rows and
// its K/V rounded to bf16 lies 0.0027 to 0.0081 from it. In forwards of the
// same file a mechanism gotten wrong moves the rows a run compares by, from
// the first layer it reaches to layer 7:
//
//   a second command that read no K/V of the first    0.23 to 0.59
//   sliding layers that read every key                0.023 to 0.069
//   full layers rotated                               0.13 to 0.28
//   no layer rotated                                  0.16 to 0.49
//   the stored q and k rows' pairs taken half-split   0.17 to 0.57
//   no gate                                           0.08 to 0.23
//   token rows without their norm                     1.0 to 1.15
//   the token rows' norm of epsilon 1e-6              0.051 to 0.056
//   the q and k norms of epsilon 1e-6                 0.014 to 0.073
//   the post norms of epsilon 1e-6                    0.045 to 0.17
//
// The rows do not tell full layers that read their window's keys alone
// (0.0097 to 0.018), which the logits do. Nothing here tells a window a key
// longer or shorter (0.0003 to 0.0033, the engine's rounding's size), which
// attention-variants-kv2 holds key by key (attention_variants_metal_test.mm);
// the post norms' epsilon from none (0.0007 to 0.0032); or the epsilon of the
// norms that read a layer's rows and of the final norm, whose rows are of a
// size where it does not weigh.
constexpr std::array<double, kLayers> kOutputBounds{0.0034, 0.0045, 0.0055, 0.0058, 0.0064, 0.0072, 0.0079, 0.0082};
// A row's logits against the reference's (KL): twice the most the three
// devices measured of them, plain and under shader validation, with the
// residual stream in fp32 (0.00017; held in bf16 the M5 Pro measured 0.00060
// of the prompt's last row after two commands and the M6 0.00052 of the first
// command's last row, past the bound). The
// reference's forward with its rows and its K/V rounded to bf16 moves them by
// 0.00013 to 0.00034; no multiplier by 1.9 to 2.8, no softcap by 0.87 to 2.3,
// and, at the prompt's last row and the decode step's, full layers that read
// their window's keys alone by 0.008 and 0.016, sliding layers that read
// every key by 0.13 and 0.09, and a second command that read no K/V of the
// first by 0.29 and 0.30.
constexpr double kLogitsBound = 0.00035;

// A layer's captured rows of a run against the reference's at the sampled
// rows of the run's prompt from `from` on, each of which the run captured:
// the mean absolute difference over the mean absolute value, and those rows'
// count.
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

double klDivergence(std::span<const float> reference, std::span<const float> engine) {
  const auto logSoftmax = [](std::span<const float> logits) {
    const double top = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (const float logit : logits) sum += std::exp(logit - top);
    std::vector<double> result(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) result[i] = logits[i] - top - std::log(sum);
    return result;
  };
  const std::vector<double> p = logSoftmax(reference), q = logSoftmax(engine);
  double kl = 0.0;
  for (size_t i = 0; i < p.size(); ++i) kl += std::exp(p[i]) * (p[i] - q[i]);
  return kl;
}

// The fixture loaded, with its prompt and the reference's outputs.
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

// The lanes' prompts: the prompt's first kLaneRows rows each.
std::vector<std::vector<uint32_t>> lanePrompts(const std::vector<uint32_t> &ids) {
  std::vector<std::vector<uint32_t>> prompts;
  for (const uint32_t rows : kLaneRows) prompts.emplace_back(ids.begin(), ids.begin() + rows);
  return prompts;
}

// The comparisons within bounds.
int runComparisons(Loaded &loaded) {
  const model::MuseGlimmerLayout &layout = loaded.fixture.layout;
  const Expected &expected = loaded.expected;
  const std::span<const uint32_t> ids = loaded.ids;
  int failures = 0;
  // A run's captured rows from `from` on, the rows of its last command, each
  // layer's against the reference's, and its last row's logits against the
  // reference's of `row`.
  const auto check = [&](const char *what, const Run &run, uint32_t from, uint32_t row) {
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      const auto [error, rows] = relativeError(run, layer, from, expected, layout.hiddenSize);
      const bool within = rows && error <= kOutputBounds[layer];
      std::printf("%s%s, layer %u's output at %u rows: mean|d|/mean|ref| %.5f (bound %.4f)\n", within ? "" : "FAIL: ",
                  what, layer, rows, error, kOutputBounds[layer]);
      failures += !within;
    }
    const double kl = klDivergence(expected.logits(row), run.logits);
    std::printf("%s%s, row %u's logits: KL %.3g (bound %.3g)\n", kl <= kLogitsBound ? "" : "FAIL: ", what, row, kl,
                kLogitsBound);
    failures += !(kl <= kLogitsBound);
  };
  Harness harness(loaded.backend, loaded.model);
  const std::array<uint32_t, 1> one{kCommandRows};
  check("the first 2048 rows in one command", harness.run(ids.first(kCommandRows), one, 1), 0, kCommandRows - 1);
  // The prompt in two commands: the second's rows read the K/V the first
  // left, its sliding layers' rows their window's keys and its full layers'
  // every key; then a decode step, whose first row is the first token.
  const std::array<uint32_t, 2> whole{kCommandRows, kPromptRows - kCommandRows};
  const Run run = harness.run(ids, whole, 1, true);
  check("the prompt in commands of 2048 and 1024 rows", run, kCommandRows, kPromptRows - 1);
  const std::array<uint32_t, 2> split{kSplitRow, kPromptRows - kSplitRow};
  check("the prompt in commands of 1500 and 1572 rows", harness.run(ids, split, 1), kSplitRow, kPromptRows - 1);
  const std::span<const float> last = expected.logits(kPromptRows - 1);
  const auto selected = static_cast<uint32_t>(std::ranges::max_element(last) - last.begin());
  const double decodeKl = klDivergence(expected.logits(kPromptRows), run.decoded);
  const bool decoded = run.firstToken == selected && decodeKl <= kLogitsBound;
  std::printf("%sa decode step after the prompt: first token %u (the reference's %u), its row's logits KL %.3g "
              "(bound %.3g)\n",
              decoded ? "" : "FAIL: ", run.firstToken, selected, decodeKl, kLogitsBound);
  failures += !decoded;
  // Several lanes at once: a prefill command of four sequences, each lane's
  // logits against the reference's of its last row, then a decode step of
  // the four, which runs.
  const std::vector<std::array<std::vector<float>, 2>> lanes = harness.runLanes(lanePrompts(loaded.ids));
  bool finite = true;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const double kl = klDivergence(expected.logits(kLaneRows[lane] - 1), lanes[lane][0]);
    std::printf("%slane %u of %u, a prompt of %u rows, its logits: KL %.3g (bound %.3g)\n",
                kl <= kLogitsBound ? "" : "FAIL: ", lane, kLanes, kLaneRows[lane], kl, kLogitsBound);
    failures += !(kl <= kLogitsBound);
    finite = finite && std::ranges::all_of(lanes[lane][1], [](float logit) { return std::isfinite(logit); });
  }
  std::printf("%sfour lanes: a decode step of the four ran\n", finite ? "" : "FAIL: ");
  failures += !finite;
  return failures;
}

// What an uninstrumented run holds: the comparisons on the kernels as serving
// compiles them, and the runs that compute the same bits.
int runBitwise(Loaded &loaded) {
  int failures = runComparisons(loaded);
  const std::span<const uint32_t> ids = loaded.ids;
  const uint32_t tokens = loaded.fixture.layout.vocabularySize;
  const auto check = [&](bool same, const std::string &what) {
    std::printf("%s%s\n", same ? "" : "FAIL: ", what.c_str());
    failures += !same;
  };
  // Stopped between every two layers, a command computes what it computes
  // whole: the same rows through the same kernels, its token rows through
  // their norm before the first layer alone.
  Harness harness(loaded.backend, loaded.model);
  const std::array<uint32_t, 2> whole{kCommandRows, kPromptRows - kCommandRows};
  const Run run = harness.run(ids, whole, 1), cut = harness.run(ids, whole, kLayers);
  check(cut.captured == run.captured && cut.logits == run.logits,
        "the prompt's commands in passes of one layer each: the whole commands' bits");
  // So do commands of few rows, where the register tile's plans take its
  // Table16 of their rows (Apple9): the input norm a pass leaves its next
  // seeds that layer as plain rows, whose table its projection prepares.
  const std::array<uint32_t, 2> few{24, 16};
  const Run fewRun = harness.run(ids.first(40), few, 1), fewCut = harness.run(ids.first(40), few, kLayers);
  check(fewCut.captured == fewRun.captured && fewCut.logits == fewRun.logits,
        "a prompt in commands of 24 and 16 rows, in passes of one layer each: the whole commands' bits");
  const std::vector<std::vector<uint32_t>> prompts = lanePrompts(loaded.ids);
  const std::vector<std::array<std::vector<float>, 2>> lanes = harness.runLanes(prompts);
  // Other prompts of the same lengths beside lane 0's: a lane's rows read its
  // own pages and rows alone, and a command of the same rows runs the same
  // tiles, so lane 0's logits are the same bits whatever the lanes beside it
  // hold.
  std::vector<std::vector<uint32_t>> others = prompts;
  for (uint32_t lane = 1; lane < kLanes; ++lane)
    for (uint32_t &id : others[lane]) id = (id + 101) % tokens;
  check(harness.runLanes(others)[0] == lanes[0], "lane 0 beside other prompts of the same lengths: the same bits");
  // The same prompt on every lane: every lane computes the same logits.
  const std::vector<std::array<std::vector<float>, 2>> same =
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
      // Shader validation compiles the kernels apart, which can move a value
      // by its last bit (qwen4_kernels_test.mm).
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
