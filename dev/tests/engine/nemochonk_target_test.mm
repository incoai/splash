// NemoChonk's target on a small seeded GGUF of the family, against the fp32 reference forward of the same file
// (dev/tools/nemochonk_reference.py).

#include "Bfloat16.hpp"
#include "NemoChonkFixtures.hpp"
#include "TargetHarness.hpp"
#include "TestBuffers.hpp"
#include "TestCheckpoint.hpp"
#include "TestFiles.hpp"
#include "model/ModelSizing.hpp"
#include "model/NemoChonk.hpp"
#include "model/RuntimeArenas.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace splash;

namespace {

using test::require;

constexpr uint32_t kPromptSeed = 5004, kPromptRows = 300;
constexpr model::NemoChonkLayout kLayout{test::nemoChonkFixtureSizes()};
// The same at the family's context, which sizes a selection's scores.
constexpr model::NemoChonkLayout kServed{[] {
  model::NemoChonkSizes sizes = test::nemoChonkFixtureSizes();
  sizes.contextTokens = model::kNemoChonkNano.contextTokens;
  return sizes;
}()};
// The draft reads every block's mixer input and the head's rows.
constexpr uint32_t kCaptures = kLayout.layers + 1, kHidden = kLayout.hiddenSize, kTokens = kLayout.vocabularySize;
// The ends of the prompt, of the tokens a row selects among whole, and of a delta block.
constexpr std::array<uint32_t, 13> kSampledRows{0, 1, 4, 5, 15, 16, 62, 63, 64, 65, 255, 256, 299};
// Inside a page and a delta block.
constexpr uint32_t kSplitRow = 130;
constexpr uint32_t kTreeRows = model::ExecutionLimits::targetVerifyRows;
// Each row's parent in the block after the prompt: chains of the anchor's, and of other rows', of 1 to 9 rows.
constexpr std::array<uint16_t, kTreeRows> kParents{SPLASH_TREE_ROOT, 0, 1, 2, 3, 4, 5, 6, 7, 2, 9, 10, 0, 12, 0, 14};
// The path accepted of it, past a row that is not on it.
constexpr std::array<uint32_t, 6> kAccepted{0, 1, 2, 9, 10, 11};

struct Block final {
  std::vector<uint32_t> tokens;
  std::vector<uint16_t> parents;
};

std::vector<uint32_t> tokens(uint32_t count, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint32_t> ids(count);
  for (uint32_t &id : ids) id = rng() % kTokens;
  return ids;
}
Block tree() { return {tokens(kTreeRows, kPromptSeed + 1), {kParents.begin(), kParents.end()}}; }

model::DFlashDraftLayout draftReading() {
  std::array<uint32_t, kCaptures> ids;
  std::iota(ids.begin(), ids.end(), 0u);
  return model::draftLayout(kHidden, kTokens, 1, 256, 10'000.0F, ids, {.query = 16, .kv = 2, .causal = true},
                            SPLASH_RMS_EPSILON);
}

model::ModelDescriptor descriptor(const model::NemoChonkLayout &layout = kLayout) {
  return model::makeModelDescriptor("nemochonk-target-test", layout, draftReading(),
                                    ops::visionLayout(kLayout.visionTower, kHidden), model::TargetSource::Gguf,
                                    model::VisionSource::None);
}

// The GGUF in target/ and the draft's zero weights in draft/.
void writeFixture(const std::filesystem::path &root) {
  test::writeNemoChonkFixture(root / "target", test::NemoChonkFixtureNames::Gguf, true);
  test::writeSyntheticShard(root / "draft" / "model.safetensors", test::draftTensors(draftReading()));
}

template <class T> T *contents(const metal::MetalBuffer &buffer) {
  require(buffer.contents(), "a test buffer is not CPU-visible");
  return static_cast<T *>(buffer.contents());
}
template <class T> std::vector<T> copied(const metal::MetalBuffer &buffer, uint64_t count) {
  require(buffer.sizeBytes() >= count * sizeof(T), "a step wrote fewer values than its test reads");
  return {contents<T>(buffer), contents<T>(buffer) + count};
}

// A command's rows [rows][kCaptures][hidden] that drafts read, and a decode step's logits.
struct Rows final {
  std::vector<uint16_t> captured;
  std::vector<float> logits;
  [[nodiscard]] std::span<const uint16_t> of(uint32_t row, uint32_t capture) const {
    return std::span(captured).subspan((uint64_t{row} * kCaptures + capture) * kHidden, kHidden);
  }
  bool operator==(const Rows &) const = default;
};

// The target's commands on one lane, as the runtime encodes them.
class Stepper final : test::TargetHarness {
public:
  Stepper(metal::MetalBackend &backend, model::LoadedModel &model, kv::Format format, ops::Int8Activations int8)
      : TargetHarness(backend, model, 1, kPromptRows + 2 * kTreeRows, format, int8),
        geometry_(model::RuntimeGeometry::from(model, format,
                                               model.stateLayout(ops::GdnStateFormat::Float32, false).target,
                                               model::StreamedParts::loaded(model))),
        prefill_(backend, geometry_, operators_), decode_(backend, geometry_, operators_),
        target_(makeQwenTarget(std::get<model::NemoChonkWeights>(model.target), geometry_.target, backend, operators_,
                               geometry_.prefillChunks)) {
    const model::GdnStateLayout &state = geometry_.target.stateLayout;
    for (model::GdnParityBuffers &cell : cells_)
      cell = model::gdnCellBuffers(backend, test::sharedBuffer(backend, state.runningCellBytes()), state);
    std::memset(contents<uint8_t>(cells_[0].stateBase), 0, cells_[0].stateBase.sizeBytes());
    for (metal::MetalBuffer *table : {&pageTable_, &indexTable_})
      *table = test::sharedBuffer(backend, lanePages_ * sizeof(SplashKvPage));
    pages_->writeEntries(TargetHarness::pageTable_, 0, pageTable_);
    pages_->writeIndexEntries(TargetHarness::pageTable_, 0, indexTable_);
    paths_ = test::sharedBuffer(backend, sizeof(uint32_t));
    const model::QwenTargetScratchBytes planned = geometry_.targetScratch, held = target_->allocatedScratchBytes();
    require(planned.prefill == held.prefill && planned.decode == held.decode, "the target's scratch is not its plan's");
  }

  // Without `read` the draft captures none of the rows, and the last one's readout alone returns.
  Rows prefill(std::span<const uint32_t> ids, bool read = true) {
    using enum model::PrefillTensor;
    const auto rows = static_cast<uint32_t>(ids.size());
    std::ranges::copy(ids, contents<uint32_t>(prefill_.get(InputTokens, 0)));
    *contents<ops::LaneRows>(prefill_.get(LaneLayout, 0)) = {0, rows};
    const model::QwenTargetPrefillBuffers buffers = model::prefillBuffers(prefill_, 0);
    const model::GdnParityBuffers &from = cells_[parity_], &to = cells_[parity_ ^= 1];
    model::QwenTargetPrefillSequence sequence{.rows = rows,
                                              .chunk = chunkOf(rows),
                                              .pageTables = std::span(&pageTable_, 1),
                                              .indexTable = indexTable_,
                                              .convolutionIn = from.convolutionLayers,
                                              .convolutionOut = to.convolutionLayers,
                                              .recurrentIn = from.recurrentLayers,
                                              .recurrentOut = to.recurrentLayers};
    if (read) sequence.captures = {{0, 0, rows}};
    const model::QwenTargetPrefillChunk chunk{buffers, std::span(&sequence, 1), rows};
    metal::CommandGraph graph;
    target_->addEmbedding(graph, prefill_.get(InputTokens, 0), buffers.hidden[0], rows, ops::StepKind::Prefill);
    run(graph, chunk);
    position_ += rows;
    if (read) return {copied<uint16_t>(buffers.captured, uint64_t{rows} * kCaptures * kHidden), {}};
    const uint64_t rowBytes = kHidden * sizeof(uint16_t);
    return {copied<uint16_t>(backend_.view(buffers.hidden[1], (rows - 1) * rowBytes, rowBytes), kHidden), {}};
  }

  // A step of the block's rows, which folds the path accepted of the last.
  Rows verify(const Block &block) {
    using enum model::DecodeTensor;
    const auto rows = static_cast<uint32_t>(block.tokens.size());
    const auto d = [&](model::DecodeTensor tensor) { return decode_.batchSlice(tensor, 1); };
    std::ranges::copy(block.tokens, contents<uint32_t>(d(InputTokens)));
    *contents<ops::LaneRows>(d(LaneLayout)) = {0, rows};
    auto *tree = contents<ops::TreeRow>(d(TreeRows));
    for (uint32_t row = 0; row < rows; ++row) {
      const uint16_t parent = block.parents[row];
      tree[row] = row ? ops::TreeRow{tree[parent].ancestors | 1u << row, parent, uint16_t(tree[parent].depth + 1)}
                      : ops::TreeRow{1, SPLASH_TREE_ROOT, 0};
    }
    model::QwenTargetPrefillBuffers buffers = model::targetBuffers(decode_.target(), 0);
    buffers.linearScratch = decode_.linearScratch();
    buffers.denseGateScratch = decode_.gateScratch();
    buffers.laneRows = d(LaneLayout);
    const model::GdnParityBuffers &from = cells_[parity_], &to = cells_[parity_ ^= 1];
    const model::QwenTargetPrefillSequence sequence{
        .chunk = chunkOf(kTreeRows),
        .pageTables = std::span(&pageTable_, 1),
        .indexTable = indexTable_};
    model::QwenTargetDecodeBuffers decode;
    decode.step = step_ = {1, rows, kTreeRows};
    const auto one = [](const metal::MetalBuffer &buffer) { return std::span(&buffer, 1); };
    decode.gdnStates = ops::laneTable({one(from.stateBase), one(to.stateBase), one(from.tape), one(to.tape)});
    const uint32_t pending = std::exchange(accepted_, 0);
    decode.gdnPendingPaths = std::span(&pending, 1);
    decode.tree = d(TreeRows);
    decode.capturedTargetHidden = decode_.all(CapturedTargetHidden);
    decode.finalHidden = decode_.all(FinalHidden);
    decode.logits = decode_.all(Logits);
    const model::QwenTargetPrefillChunk chunk{buffers, std::span(&sequence, 1), rows, &decode};
    metal::CommandGraph graph;
    target_->addEmbedding(graph, d(InputTokens), buffers.hidden[0], rows, ops::StepKind::Decode);
    run(graph, chunk);
    return {copied<uint16_t>(decode.capturedTargetHidden, uint64_t{rows} * kCaptures * kHidden),
            copied<float>(decode.logits, uint64_t{rows} * kTokens)};
  }

  // Stages the rows' tokens as a command of the kind does, and returns whether the GPU stays awake for it.
  bool stage(uint32_t rows, ops::StepKind kind) {
    const metal::MetalBuffer ids = prefill_.get(model::PrefillTensor::InputTokens, 0);
    std::memset(contents<uint32_t>(ids), 0, rows * sizeof(uint32_t));
    metal::CommandGraph graph;
    target_->addEmbedding(graph, ids, model::prefillBuffers(prefill_, 0).hidden[0], rows, kind);
    const metal::EventStep &step = graph.command().events.front();
    step.work();
    return step.gpu == metal::HostStepGpu::Awake;
  }

  // Accepts a path of the last step's rows.
  void commit(std::span<const uint32_t> path) {
    for (const uint32_t row : path) accepted_ |= 1u << row;
    *contents<uint32_t>(paths_) = accepted_;
    const kv::Layout layout = pages_->layout();
    metal::CommandGraph graph;
    target_->addKvPathCommit(graph, layout, layout.usedSlots(0), pages_->layerExtentPages(),
                             ops::laneTable({std::span(&pageTable_, 1)}), std::span(&position_, 1), step_.laneCap,
                             paths_);
    target_->addStateCommit(graph,
                            {.retainedRows = paths_,
                             .laneRows = decode_.batchSlice(model::DecodeTensor::LaneLayout, 1),
                             .auxiliaryIn = std::vector<metal::MetalBuffer>(1),
                             .auxiliaryOut = std::vector<metal::MetalBuffer>(1),
                             .indexTables = {indexTable_},
                             .indexLayerBytes = pages_->indexLayerBytes(),
                             .positions = {position_}},
                            step_);
    submit(graph);
    position_ += static_cast<uint32_t>(path.size());
  }

  // The state after the accepted path: a cached cell's, here in its own format, and the one the next step leaves.
  std::vector<uint8_t> folded() {
    const uint64_t bytes = geometry_.target.stateLayout.cellBytes();
    const model::GdnParityBuffers &cell = cells_[parity_];
    const metal::MetalBuffer cached = test::sharedBuffer(backend_, bytes);
    metal::CommandGraph graph;
    target_->addStateFold(graph,
                          {.retainedRows = paths_,
                           .laneRows = decode_.batchSlice(model::DecodeTensor::LaneLayout, 1),
                           .state = cell.stateBase,
                           .gdnTape = cell.tape,
                           .position = position_,
                           .fold = cached},
                          static_cast<uint32_t>(std::popcount(accepted_)), step_);
    submit(graph);
    return copied<uint8_t>(cached, bytes);
  }
  std::vector<uint8_t> state() const {
    return copied<uint8_t>(cells_[parity_].stateBase, geometry_.target.stateLayout.cellBytes());
  }

private:
  [[nodiscard]] kv::ChunkedPrefillParams chunkOf(uint32_t rows) const {
    return ops::PagedAttention::chunkParams(position_, rows, lanePages_);
  }
  void submit(const metal::CommandGraph &graph) {
    static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
  }
  void run(metal::CommandGraph &graph, const model::QwenTargetPrefillChunk &chunk) {
    model::SpilledKvReads spilled;
    static_cast<void>(target_->addPrefill(graph, std::span(&chunk, 1), *pages_, spilled, {0, kLayout.layers}, nullptr));
    submit(graph);
  }

  model::RuntimeGeometry geometry_;
  model::PrefillArena prefill_;
  model::DecodeArena decode_;
  std::unique_ptr<model::QwenTarget> target_;
  std::array<model::GdnParityBuffers, 2> cells_;
  metal::MetalBuffer pageTable_, indexTable_, paths_;
  ops::StepRows step_{};
  uint32_t parity_ = 0, position_ = 0, accepted_ = 0;
};

// Runs of the runtime, whose commands may hold several chunks and lanes.
class Harness final : test::TargetHarness {
public:
  Harness(metal::MetalBackend &backend, model::LoadedModel &model, uint32_t lanes, uint32_t rows,
          ops::Int8Activations int8 = ops::Int8Activations::On)
      : TargetHarness(backend, model, lanes, rows, kv::Format::BFloat16, int8) {}

  std::vector<test::LaneLogits> runLanes(const std::vector<std::vector<uint32_t>> &prompts) {
    model::Runtime executor(context());
    // A start plans a chunk and a step of every lane at the end of the context.
    static_cast<void>(executor.warmupPrefill(kv::kPageTokens, model::PrefillWarmup::Run));
    static_cast<void>(executor.warmupDecodeBatch(static_cast<uint32_t>(prompts.size())));
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    return TargetHarness::runLanes(executor, prompts, RequestIgnoreEndOfSequence);
  }
  // A long prompt's last logits, in commands of the most rows.
  std::vector<float> lastLogits(std::span<const uint32_t> ids, bool joinsExperts) {
    model::RuntimeContext context = this->context();
    context.joinsExperts = joinsExperts;
    model::Runtime executor(context);
    require(model::RuntimeInstrumentation::joinsExperts(executor) == joinsExperts,
            "a group's chunks ran their experts otherwise than asked");
    engine::EngineRequest request;
    request.id = ++id_;
    request.prompt.assign(ids.begin(), ids.end());
    request.maxNewTokens = 2;
    executor.beginColdRequest(request.modelView(), 0);
    const auto rows = static_cast<uint32_t>(ids.size());
    for (uint32_t at = 0, count = 0; at < rows; at += count) {
      count = std::min(rows - at, executor.commandLimits().commandRows);
      const BatchPlan plan{.kind = WorkKind::Prefill, .items = {{request.id, count, at}},
                                   .decodeStage = DecodeStage::Regular};
      ModelBatchItem item{request.id, at, count, pageTable_, 1};
      item.inputTokens = ids.subspan(at, count);
      const std::vector<ModelStepResult> results = executor.prefill(plan, std::span(&item, 1));
      require(results.size() == 1 && results[0].failure.empty(), "a long prompt's command failed");
    }
    const std::span<const float> last = model::RuntimeInstrumentation::lastLogits(executor, 0);
    std::vector<float> result(last.begin(), last.begin() + vocabulary_);
    executor.end(request.id);
    return result;
  }
};

// [kCaptures][sampled rows][hidden], the sampled rows' logits, and [tree rows][hidden] of the rows the head reads.
struct Expected final {
  std::vector<float> captured, logits, tree;
};
Expected readExpected(const std::filesystem::path &directory) {
  std::ifstream file(directory / "expected.f32", std::ios::binary);
  Expected expected{std::vector<float>(uint64_t{kCaptures} * kSampledRows.size() * kHidden),
                    std::vector<float>(kSampledRows.size() * uint64_t{kTokens}),
                    std::vector<float>(uint64_t{kTreeRows} * kHidden)};
  for (std::vector<float> *values : {&expected.captured, &expected.logits, &expected.tree})
    file.read(reinterpret_cast<char *>(values->data()), static_cast<std::streamsize>(values->size() * 4));
  require(file && file.peek() == EOF, "expected.f32 is not the fixture's outputs (" + directory.string() + ")");
  return expected;
}

struct Loaded final {
  Loaded(const char *metallib, const std::filesystem::path &fixtureDirectory)
      : expected(readExpected(fixtureDirectory)), backend(metallib) {
    writeFixture(root.path());
    model = model::loadModel(backend, root.path(), descriptor());
    model.descriptor = descriptor(kServed);
    std::get<model::NemoChonkWeights>(model.target).layout = kServed;
  }
  // With its token table and its routed experts in the smallest stores.
  model::LoadedModel streamed() {
    const model::StreamableWeights weights =
        model::streamableWeights(root.path(), descriptor(), {.streamExperts = true, .streamTable = true});
    model::LoadedModel result =
        model::loadModel(backend, root.path(), descriptor(),
                         {.streamedTableBytes = weights.tableMinimumBytes,
                          .expertMemoryBytes = weights.expertMinimumBytes,
                          .readers = std::make_shared<model::SsdReaders>(model::kSsdReaders)});
    require(result.expertStore() && result.streamedTable(), "the fixture's experts or token table did not stream");
    return result;
  }

  test::TemporaryDirectory root{"nemochonk-target-test"};
  Expected expected;
  metal::MetalBackend backend;
  model::LoadedModel model;
};

// Mean |engine - reference| over mean |reference|.
class Error final {
public:
  void add(std::span<const uint16_t> got, const float *want) {
    for (size_t i = 0; i < got.size(); ++i) {
      difference_ += std::abs(widenBfloat16(got[i]) - want[i]);
      magnitude_ += std::abs(want[i]);
    }
  }
  [[nodiscard]] double value() const { return difference_ / magnitude_; }

private:
  double difference_ = 0.0, magnitude_ = 0.0;
};

// By capture: each block's roundings add to those before it, with int8 rows its inputs' too.
constexpr std::array<double, kCaptures> kRowsBounds{0.0021, 0.008, 0.0091, 0.018, 0.026, 0.03, 0.051},
    kInt8RowsBounds{0.0021, 0.019, 0.024, 0.036, 0.038, 0.04, 0.051};
constexpr double kLogitsBound = 0.0036;

int failures = 0;
void check(bool holds, const std::string &what) {
  std::printf("%s%s\n", holds ? "" : "FAIL: ", what.c_str());
  failures += !holds;
}
void within(double value, double bound, const std::string &what) {
  std::array<char, 64> numbers;
  std::snprintf(numbers.data(), numbers.size(), ": %.3g (bound %.3g)", value, bound);
  check(value <= bound, what + numbers.data());
}

void runComparisons(Loaded &loaded) {
  const Expected &expected = loaded.expected;
  const std::vector<uint32_t> ids = tokens(kPromptRows, kPromptSeed);
  const Block block = tree();
  constexpr auto kOff = ops::Int8Activations::Off;
  const bool judged = test::judges(test::validationKeeps(loaded.backend.capabilities().appleGpuFamily, GGUF_FMT_IQ3S,
                                                         GGUF_PREFILL_INT8_ROWS, true));
  const auto served = judged ? ops::Int8Activations::On : kOff;
  for (const kv::Format format : {kv::Format::BFloat16, kv::Format::Int8}) {
    const auto int8 = format == kv::Format::Int8 ? served : kOff;
    const bool rounds = int8 != kOff;
    const std::string pages = std::string(kv::formatName(format)) + " K/V" + (rounds ? " and rows: " : ": ");
    const auto &bounds = rounds ? kInt8RowsBounds : kRowsBounds;
    // The rows of the prompt from `first` on.
    const auto compare = [&](const Rows &rows, uint32_t first, const std::string &what) {
      for (uint32_t capture = 0; capture < kCaptures; ++capture) {
        Error error;
        for (size_t sample = 0; sample < kSampledRows.size(); ++sample)
          if (kSampledRows[sample] >= first)
            error.add(rows.of(kSampledRows[sample] - first, capture),
                      expected.captured.data() + (capture * kSampledRows.size() + sample) * kHidden);
        within(error.value(), bounds[capture], pages + what + ", rows at id " + std::to_string(capture));
      }
    };
    Stepper whole(loaded.backend, loaded.model, format, int8), split(loaded.backend, loaded.model, format, int8);
    compare(whole.prefill(ids), 0, "the prompt in one command");
    static_cast<void>(split.prefill(std::span(ids).first(kSplitRow)));
    compare(split.prefill(std::span(ids).subspan(kSplitRow)), kSplitRow, "the prompt's second command");
    const Rows rows = whole.verify(block);
    Error error;
    for (uint32_t row = 0; row < kTreeRows; ++row)
      error.add(rows.of(row, kLayout.layers), expected.tree.data() + uint64_t{row} * kHidden);
    within(error.value(), bounds.back(), pages + "a tree of 16 rows after the prompt, the head's rows");

    // The step after the accepted path against one after a prompt that ends in the path.
    whole.commit(kAccepted);
    const std::vector<uint8_t> folded = whole.folded();
    const Block next{tokens(3, kPromptSeed + 2), {SPLASH_TREE_ROOT, 0, 0}};
    const Rows after = whole.verify(next);
    check(folded == whole.state(), pages + "a cached state of the accepted path: the next step's bits");
    std::vector<uint32_t> through = ids;
    for (const uint32_t row : kAccepted) through.push_back(block.tokens[row]);
    Stepper prompt(loaded.backend, loaded.model, format, int8);
    static_cast<void>(prompt.prefill(through));
    const Rows same = prompt.verify(next);
    double kl = 0.0;
    for (uint32_t row = 0; row < next.tokens.size(); ++row)
      kl = std::max(kl, test::klDivergence(std::span(same.logits).subspan(uint64_t{row} * kTokens, kTokens),
                                           std::span(after.logits).subspan(uint64_t{row} * kTokens, kTokens)));
    within(kl, kLogitsBound, pages + "a step after the accepted path, its logits' KL from those after a prompt of it");
  }

  // The lanes' prompts are prefixes of the prompt, whose logits the reference holds.
  constexpr std::array<uint32_t, 4> samples{0, 5, 8, 11};
  std::vector<std::vector<uint32_t>> prompts;
  for (const uint32_t sample : samples) prompts.emplace_back(ids.begin(), ids.begin() + kSampledRows[sample] + 1);
  Harness harness(loaded.backend, loaded.model, samples.size(), kPromptRows, served);
  const std::vector<test::LaneLogits> lanes = harness.runLanes(prompts);
  for (size_t lane = 0; lane < lanes.size(); ++lane) {
    const std::span<const float> want = std::span(expected.logits).subspan(uint64_t{samples[lane]} * kTokens, kTokens);
    within(test::klDivergence(want, lanes[lane].prompt), kLogitsBound,
           "a prompt of " + std::to_string(prompts[lane].size()) + " rows beside others, its logits' KL");
    Stepper alone(loaded.backend, loaded.model, kv::Format::BFloat16, served);
    static_cast<void>(alone.prefill(prompts[lane]));
    within(test::klDivergence(alone.verify({{lanes[lane].firstToken}, {SPLASH_TREE_ROOT}}).logits, lanes[lane].step),
           kLogitsBound, "its decode step beside the others', its logits' KL from one alone");
  }
}

// A prompt's rows count as such however few they are. Nothing runs on the GPU.
void checkStages(Stepper &stepper, const model::LoadedModel &model) {
  const auto counted = [&](model::SparseRowUse use) {
    return model.streamedTable()->stats().uses[static_cast<uint32_t>(use)].requestedRows;
  };
  check(!stepper.stage(3, ops::StepKind::Prefill) && counted(model::SparseRowUse::Prefill) == 3 &&
            !counted(model::SparseRowUse::Decode),
        "a prompt of three rows stages them as a prompt's");
  check(stepper.stage(2, ops::StepKind::Decode) && counted(model::SparseRowUse::Prefill) == 3 &&
            counted(model::SparseRowUse::Decode) == 2,
        "a decode step of two rows stages them as a step's");
}

// On the kernels as serving compiles them: a prompt's inputs round where the GPU multiplies int8 faster, and experts and
// token rows read from their file change no bit, in a command of one chunk or of several.
void runBitwise(Loaded &loaded) {
  const auto keepsBf16 = [](const model::NemoChonkLayerWeights &layer) {
    const auto *delta = std::get_if<model::NemoChonkDeltaWeights>(&layer.mixer);
    return (!delta || (delta->inputProjection.bf16Inputs && delta->outputProjection.bf16Inputs)) &&
           (!layer.mixture || (layer.mixture->latentDown.bf16Inputs && layer.mixture->latentUp.bf16Inputs));
  };
  check(std::ranges::all_of(std::get<model::NemoChonkWeights>(loaded.model.target).layers, keepsBf16),
        "the delta products and the projections around the experts take bf16 rows, as Mistral's");
  const std::vector<uint32_t> ids = tokens(5000, kPromptSeed);
  model::LoadedModel streamedModel = loaded.streamed();
  constexpr auto kOn = ops::Int8Activations::On, kOff = ops::Int8Activations::Off;
  Stepper resident(loaded.backend, loaded.model, kv::Format::Int8, kOn),
      streamed(loaded.backend, streamedModel, kv::Format::Int8, kOn),
      exact(loaded.backend, loaded.model, kv::Format::Int8, kOff);
  checkStages(streamed, streamedModel);
  const std::span<const uint32_t> prompt = std::span(ids).first(kPromptRows);
  const Rows rounded = resident.prefill(prompt);
  check((exact.prefill(prompt) == rounded) == (loaded.backend.capabilities().gpuClass() == GpuClass::Apple9),
        "a prompt reads int8 rows but on Apple9");
  check(rounded == streamed.prefill(prompt), "a prompt over streamed weights: the resident ones' bits");
  const Rows step = resident.verify(tree());
  check(step == streamed.verify(tree()), "a tree over streamed weights: the resident ones' bits");
  Stepper unread(loaded.backend, loaded.model, kv::Format::Int8, kOn);
  std::vector<float> lastRow;
  std::ranges::transform(rounded.of(kPromptRows - 1, kLayout.layers), std::back_inserter(lastRow), widenBfloat16);
  Error error;
  error.add(unread.prefill(prompt, false).captured, lastRow.data());
  within(error.value(), 0.005, "a prompt whose rows no draft reads, its last row against that of one it reads");
  check(unread.verify(tree()) == step, "a tree after a prompt whose rows no draft reads: the same bits");
  const auto lastLogits = [&](model::LoadedModel &model, bool joinsExperts) {
    return Harness(loaded.backend, model, 1, static_cast<uint32_t>(ids.size())).lastLogits(ids, joinsExperts);
  };
  const std::vector<float> alone = lastLogits(loaded.model, false);
  for (const bool joinsExperts : {false, true})
    check(lastLogits(streamedModel, joinsExperts) == alone,
          std::string("a prompt of 5000 rows in groups of chunks over streamed experts") +
              (joinsExperts ? ", two chunks' experts at a time" : "") + ": the bits of a chunk a command");
  // A decode cycle's draft and the rows it has verified read their tokens so too. The cycle takes the rows its measured
  // costs choose, which can move a last bit.
  const std::vector<std::vector<uint32_t>> prompts{{ids.begin(), ids.begin() + 40},
                                                   {ids.begin() + 40, ids.begin() + 140}};
  const auto lanes = [&](model::LoadedModel &model) {
    return Harness(loaded.backend, model, prompts.size(), kPromptRows, kOn).runLanes(prompts);
  };
  const std::vector<test::LaneLogits> want = lanes(loaded.model), got = lanes(streamedModel);
  for (size_t lane = 0; lane < want.size(); ++lane) {
    check(want[lane].prompt == got[lane].prompt, "a lane's prompt over streamed weights: the resident ones' bits");
    within(test::klDivergence(want[lane].step, got[lane].step), kLogitsBound,
           "its decode cycle's logits' KL from those over resident ones");
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 4 && std::string_view(argv[2]) == "--write-fixture") {
        const std::filesystem::path directory(argv[3]);
        writeFixture(directory);
        const Block block = tree();
        std::vector<uint32_t> ids = tokens(kPromptRows, kPromptSeed), rows;
        for (uint32_t row = 0; row < kTreeRows; ++row)
          rows.insert(rows.end(), {block.tokens[row], row ? uint32_t{block.parents[row]} : ~0u});
        for (const auto &[name, values] : {std::pair{"prompt.u32", &ids}, std::pair{"tree.u32", &rows}}) {
          std::ofstream file(directory / name, std::ios::binary);
          file.write(reinterpret_cast<const char *>(values->data()), static_cast<std::streamsize>(values->size() * 4));
          require(static_cast<bool>(file), std::string("cannot write ") + name);
        }
        return 0;
      }
      const bool bitwise = argc == 4 && std::string_view(argv[3]) == "bitwise";
      if (argc != 3 && !bitwise) {
        std::cerr << "usage: nemochonk-target METALLIB FIXTURE_DIR [bitwise] | METALLIB --write-fixture DIR\n";
        return 2;
      }
      // Shader validation compiles the kernels apart, which can move a value by its last bit.
      if (bitwise && splash::test::shaderValidation())
        throw std::runtime_error("bitwise runs without shader validation");
      Loaded loaded(argv[1], argv[2]);
      bitwise ? runBitwise(loaded) : runComparisons(loaded);
      std::printf(failures ? "nemochonk-target: %d failures\n" : "nemochonk-target: passed\n", failures);
      return failures ? 1 : 0;
    } catch (const std::exception &error) {
      std::cerr << "nemochonk-target: " << error.what() << '\n';
      return 1;
    }
  }
}
