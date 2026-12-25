// Inkling-2-Mini's target on a small seeded GGUF in the engine's shapes, against the fp32 reference forward of the
// same file (dev/tools/inkling2_reference.py).

#include "Bfloat16.hpp"
#include "Inkling2Fixtures.hpp"
#include "NoiseReference.hpp"
#include "TargetHarness.hpp"
#include "TestCheckpoint.hpp"
#include "model/Inkling2LoopSteps.hpp"
#include "model/ModelSizing.hpp"
#include "model/SsdReaders.hpp"
#include "ops/Sampling.hpp"

#import <Foundation/Foundation.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

// The reference's run read this seed.
constexpr uint32_t kSeed = 2611;
constexpr uint32_t kPromptRows = 1100;
// Either side of a page and of the window's edge, and the last.
constexpr std::array<uint32_t, 10> kSampledRows{0, 1, 2, 3, 511, 512, 1022, 1023, 1024, 1099};
constexpr uint32_t kCaptured = model::ExecutionLimits::maximumDraftTargetLayers;
// Inside a page.
constexpr uint32_t kSplitRow = 600;
// A decode step of several lanes stages each lane's rows in whole KV blocks, which one lane never shows.
constexpr uint32_t kLanes = 4;

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

std::vector<uint32_t> prompt(uint32_t tokens) {
  std::vector<uint32_t> ids(kPromptRows);
  for (uint32_t i = 0; i < kPromptRows; ++i) ids[i] = (i * 37 + 11) % tokens;
  return ids;
}

model::DFlashDraftLayout draftReading(const model::Inkling2LoopLayout &layout, std::span<const uint32_t> ids) {
  return model::draftLayout(layout.hiddenSize, layout.vocabularySize, 1, 256, 10'000.0F, ids, {}, layout.rmsEpsilon);
}

std::vector<uint32_t> captureIds(uint32_t first) {
  std::vector<uint32_t> ids(kCaptured);
  std::iota(ids.begin(), ids.end(), first);
  return ids;
}

// The GGUF in target/ and the draft's zero weights in draft/.
struct Fixture final {
  std::filesystem::path root;
  model::Inkling2LoopLayout layout = gguf_fixtures::inkling2EngineLayout();

  // Without vision, its family's tower projecting into the target's width, as describeSourceModel states it.
  [[nodiscard]] model::ModelDescriptor descriptor(std::span<const uint32_t> ids) const {
    return model::makeModelDescriptor("inkling2-target-test", layout, draftReading(layout, ids),
                                      ops::visionLayout(layout.visionTower, layout.hiddenSize), model::TargetSource::Gguf,
                                      model::VisionSource::None);
  }
};

Fixture writeFixture(const std::filesystem::path &root) {
  Fixture fixture;
  fixture.root = root;
  std::filesystem::create_directories(root / "target");
  gguf_fixtures::writeInkling2Gguf(root / "target" / "inkling2-fixture.gguf", fixture.layout, kSeed);
  // Every run's draft reads kCaptured ids, whose weights are of one shape.
  test::writeSyntheticShard(root / "draft" / "model.safetensors",
                            test::draftTensors(draftReading(fixture.layout, captureIds(1))));
  return fixture;
}

// The draft's weights are zero but its final norm's, through which its head reads its tokens' table rows.
std::filesystem::path writePassThroughRoot(const Fixture &fixture, const std::filesystem::path &root,
                                           std::span<const uint16_t> finalNorm) {
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root / "target");
  std::filesystem::copy_file(fixture.root / "target" / "inkling2-fixture.gguf",
                             root / "target" / "inkling2-fixture.gguf");
  std::vector<test::SyntheticTensor> tensors = test::draftTensors(draftReading(fixture.layout, captureIds(1)));
  for (test::SyntheticTensor &tensor : tensors)
    if (tensor.name == "norm.weight") {
      tensor.data.resize(finalNorm.size_bytes());
      std::memcpy(tensor.data.data(), finalNorm.data(), finalNorm.size_bytes());
    }
  test::writeSyntheticShard(root / "draft" / "model.safetensors", tensors);
  return root;
}

// The rows of the applications the run captured, and its last row's logits.
struct Run final {
  std::vector<float> captured;
  std::vector<float> logits;
};

class Harness final : test::TargetHarness {
public:
  Harness(metal::MetalBackend &backend, model::LoadedModel &model)
      : TargetHarness(backend, model, kLanes, kPromptRows) {}

  // One prefill command and one decode step of every lane; `restoredScratch` gives the step scratch back and takes it
  // again, as an idle engine does.
  std::vector<test::LaneLogits> runLanes(const std::vector<std::vector<uint32_t>> &prompts, bool restoredScratch = false) {
    model::Runtime executor(context());
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    if (restoredScratch) {
      static_cast<void>(TargetHarness::runLanes(executor, prompts));
      model::WeightMemory *scratch = executor.stepScratch();
      require(scratch && !scratch->released(), "the runtime names no step scratch to give back");
      const uint64_t held = backend_.memoryStats().allocatedBytes;
      scratch->release();
      require(scratch->released() && backend_.memoryStats().allocatedBytes < held,
              "the step scratch's release freed no memory");
      require(scratch->restore(metal::admittedWithin) && !scratch->released(),
              "the step scratch did not come back in one part");
      require(backend_.memoryStats().allocatedBytes == held, "the step scratch came back at another size");
    }
    return TargetHarness::runLanes(executor, prompts);
  }

  // The draft's lattice of the first decode step after the prompt (RuntimeInstrumentation::lastDraftLattice).
  model::RuntimeInstrumentation::DraftLattice latticeAfter(std::span<const uint32_t> ids) {
    model::Runtime executor(context());
    EngineRequest request;
    request.id = ++id_;
    request.prompt.assign(ids.begin(), ids.end());
    request.maxNewTokens = 8;
    executor.beginColdRequest(request.modelView(), 0);
    const auto rows = static_cast<uint32_t>(ids.size());
    BatchPlan prefill{.kind = WorkKind::Prefill, .items = {{request.id, rows, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item = windowed(ModelBatchItem{request.id, 0, rows, pageTable_, 1});
    item.inputTokens = ids;
    const std::vector<ModelStepResult> prefilled = executor.prefill(prefill, std::span(&item, 1));
    require(prefilled.size() == 1 && prefilled[0].failure.empty() && prefilled[0].firstToken,
            "the prompt's prefill failed");
    BatchPlan decode{.kind = WorkKind::Decode, .items = {{request.id, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem step = windowed(ModelBatchItem{request.id, rows, 0, pageTable_, 1});
    const std::vector<ModelStepResult> decoded = executor.decode(decode, std::span(&step, 1));
    require(decoded.size() == 1 && decoded[0].failure.empty(), "the decode step failed");
    model::RuntimeInstrumentation::DraftLattice lattice = model::RuntimeInstrumentation::lastDraftLattice(executor, 0, 1);
    executor.end(request.id);
    return lattice;
  }

  // What a request decodes with `stepRows` rows a step, and its tokens that are not the likeliest over the noise of
  // their place.
  struct Decoded final {
    uint32_t tokens = 0;
    uint32_t cycles = 0;
    uint32_t strays = 0;
  };
  Decoded decodeTokens(std::span<const uint32_t> ids, uint64_t seed, uint32_t tokens, uint32_t stepRows) {
    constexpr float kTemperature = 0.8F;
    model::Runtime executor(context());
    model::RuntimeInstrumentation::forceStepRows(executor, stepRows);
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    EngineRequest request;
    request.id = ++id_;
    request.prompt.assign(ids.begin(), ids.end());
    request.maxNewTokens = tokens;
    request.flags = RequestIgnoreEndOfSequence;
    request.sampling = {.temperature = kTemperature, .seed = seed};
    executor.beginColdRequest(request.modelView(), 0);
    const auto rows = static_cast<uint32_t>(ids.size());
    BatchPlan prefill{.kind = WorkKind::Prefill, .items = {{request.id, rows, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item = windowed(ModelBatchItem{request.id, 0, rows, pageTable_, 1});
    item.inputTokens = ids;
    const std::vector<ModelStepResult> prefilled = executor.prefill(prefill, std::span(&item, 1));
    require(prefilled.size() == 1 && prefilled[0].failure.empty() && prefilled[0].firstToken,
            "the prompt's prefill failed");
    Decoded result;
    std::vector<float> selecting;
    for (bool finished = false; result.tokens < tokens && !finished; ++result.cycles) {
      BatchPlan decode{.kind = WorkKind::Decode, .items = {{request.id, 0}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem step = windowed(ModelBatchItem{request.id, rows + result.tokens, 0, pageTable_, 1});
      const std::vector<ModelStepResult> decoded = executor.decode(decode, std::span(&step, 1));
      require(decoded.size() == 1 && decoded[0].failure.empty(), "a decode cycle failed");
      finished = decoded[0].finished;
      const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, 0);
      const size_t vocabulary = logits.size() / model::RuntimeInstrumentation::lastVerifyRows(executor, 0);
      uint32_t retained = model::RuntimeInstrumentation::lastRetainedRows(executor, 0);
      // A retained row reads a token of the output and selects the next one.
      for (const uint32_t token : decoded[0].outputTokens) {
        const uint64_t noise = ops::samplingNoise(seed, rows + result.tokens++);
        const auto score = [&](uint32_t other) {
          return double(selecting[other]) / kTemperature - std::log(test::noiseExponential(noise, 0, other));
        };
        double best = -INFINITY;
        for (uint32_t other = 0; other < selecting.size(); ++other)
          if (std::isfinite(selecting[other])) best = std::max(best, score(other));
        result.strays += !selecting.empty() && !(score(token) >= best - 1e-4);
        const std::span<const float> row = logits.subspan(std::countr_zero(retained) * vocabulary, vocabulary);
        selecting.assign(row.begin(), row.end());
        retained &= retained - 1;
      }
    }
    executor.end(request.id);
    return result;
  }

  // A decode capture's fold (addStateFold) and the commit (addStateCommit) of the same rows, on two lanes whose
  // grammars force their chains.
  struct Folds final {
    std::array<std::vector<uint8_t>, 2> committed;
    std::array<std::vector<uint8_t>, 2> captured;
    std::array<uint32_t, 2> retained{};
  };
  Folds folds(const std::array<std::vector<uint32_t>, 2> &prompts, const std::array<std::vector<uint32_t>, 2> &runs,
              uint32_t taken, uint32_t end, std::array<bool, 2> whole) {
    model::Runtime executor(context());
    const auto rows = static_cast<uint32_t>(prompts[0].size()), boundary = rows + taken;
    require(prompts[1].size() == rows && boundary % kv::kPageTokens == 0 && taken < runs[0].size() &&
                runs[1].size() == runs[0].size(),
            "a fold's boundary is no page inside its lanes' chains");
    const uint32_t words = model::maskWordsPerToken(vocabulary_);
    const auto singletons = [&](std::span<const uint32_t> tokens) {
      std::vector<uint32_t> masks(tokens.size() * words, 0);
      for (size_t row = 0; row < tokens.size(); ++row) masks[row * words + tokens[row] / 32] |= 1u << (tokens[row] % 32);
      return masks;
    };
    const auto bytes = [](const metal::MetalBuffer &buffer) {
      const auto *data = static_cast<const uint8_t *>(buffer.contents());
      return std::vector<uint8_t>(data, data + buffer.sizeBytes());
    };
    std::array<uint64_t, 2> ids{};
    std::array<std::vector<uint32_t>, 2> tables;
    for (uint32_t lane = 0; lane < 2; ++lane) {
      const std::span<const uint32_t> prompt = prompts[lane], run = runs[lane];
      EngineRequest request;
      request.id = ids[lane] = ++id_;
      request.prompt.assign(prompt.begin(), prompt.end());
      request.maxNewTokens = 64;
      request.constraint = ConstraintMode::TokenMask;
      executor.beginColdRequest(request.modelView(), lane);
      tables[lane] = laneTable(lane);
      BatchPlan prefill{.kind = WorkKind::Prefill, .items = {{request.id, rows, 0}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem item = windowed(ModelBatchItem{request.id, 0, rows, tables[lane], 1});
      item.inputTokens = prompt;
      const std::vector<ModelStepResult> prefilled = executor.prefill(prefill, std::span(&item, 1));
      require(prefilled.size() == 1 && prefilled[0].failure.empty() &&
                  prefilled[0].nextDecodeStage == DecodeStage::ApplyInitialMask,
              "a constrained prompt's prefill failed or asked for no first mask");
      std::vector<uint32_t> forced;
      for (const uint32_t token : run) forced.insert(forced.end(), {0u, token});
      const std::optional<std::string> rejected = executor.provideMask(request.id, singletons(run.first(1)), forced);
      require(!rejected, "the runtime rejected a forced run: " + rejected.value_or(""));
      BatchPlan first{.kind = WorkKind::Decode, .items = {{request.id, 0}}, .decodeStage = DecodeStage::ApplyInitialMask};
      ModelBatchItem step = windowed(ModelBatchItem{request.id, rows, 0, tables[lane], 1});
      const std::vector<ModelStepResult> selected = executor.decode(first, std::span(&step, 1));
      require(selected.size() == 1 && selected[0].failure.empty(), "a constrained lane's first selection failed");
    }
    // The items go once the command is submitted, as the engine's do.
    model::RuntimeInstrumentation::forceStepRows(executor, 2 * model::ExecutionLimits::draftQueryRows);
    BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    std::unique_ptr<ModelBatchTicket> ticket;
    {
      std::vector<ModelBatchItem> items;
      for (uint32_t lane = 0; lane < 2; ++lane) {
        plan.items.push_back({ids[lane], 0});
        ModelBatchItem &item = items.emplace_back(windowed(ModelBatchItem{ids[lane], rows, 0, tables[lane], 1}));
        metal::AllocationFailure refusal;
        item.stateCaptures.push_back({boundary, executor.reserveState(ids[lane], boundary, refusal)});
        require(item.stateCaptures.back().reservation != nullptr, "the buffers of a decode capture were refused");
      }
      ticket = executor.submit(plan, items, [] {});
    }
    std::vector<ModelMaskRequest> requests;
    while (requests.empty()) {
      ticket->advance();
      requests = ticket->takeMaskRequests();
      require(!ticket->ready(), "a constrained cycle completed before its masks");
      if (requests.empty()) std::this_thread::yield();
    }
    require(requests.size() == 2, "a constrained lane asked for no mask");
    for (const ModelMaskRequest &request : requests) {
      const uint32_t lane = request.requestId == ids[0] ? 0 : 1;
      const std::span<const uint32_t> run = runs[lane];
      bool chain = std::ranges::equal(request.simulationTokens, run);
      for (uint32_t row = 1; chain && row < request.parents.size(); ++row) chain = request.parents[row] == row - 1;
      require(chain, "a forced run's cycle verified other rows than its chain");
      // The chain's next token along the walk, `end` past it.
      const auto walked = whole[lane] ? static_cast<uint32_t>(run.size()) : taken;
      std::vector<uint32_t> tokens(run.size() + 1, end);
      tokens[0] = run[0];
      for (uint32_t row = 0; row + 1 < walked; ++row) tokens[1 + row] = run[row + 1];
      const std::optional<std::string> refused = executor.provideMask(request.requestId, singletons(tokens), {});
      require(!refused, "the runtime rejected a walk's masks: " + refused.value_or(""));
    }
    while (!ticket->ready()) {
      ticket->advance();
      require(ticket->takeMaskRequests().empty(), "a constrained cycle asked for its masks twice");
      if (!ticket->ready()) std::this_thread::yield();
    }
    const std::vector<ModelStepResult> cycled = ticket->wait();
    ticket.reset();
    model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
    require(cycled.size() == 2, "a constrained cycle lost a lane");
    Folds result;
    std::array<std::shared_ptr<const CompositeState>, 2> captures;
    for (uint32_t lane = 0; lane < 2; ++lane) {
      require(cycled[lane].failure.empty() && cycled[lane].capturedStates.size() == 1,
              "a lane's cycle failed or sealed no capture at its page: " + cycled[lane].failure);
      captures[lane] = cycled[lane].capturedStates.front();
      result.committed[lane] = bytes(states_->current(lane).auxiliary);
      result.retained[lane] = static_cast<uint32_t>(states_->metadata(lane).lengths.targetTokens - rows);
      executor.end(ids[lane]);
    }
    // Each capture restored into lane 2, of a request a token past it.
    for (uint32_t lane = 0; lane < 2; ++lane) {
      std::vector<uint32_t> through = prompts[lane];
      through.insert(through.end(), runs[lane].begin(), runs[lane].begin() + taken + 1);
      EngineRequest request;
      request.id = ++id_;
      request.prompt = std::move(through);
      request.maxNewTokens = 1;
      executor.beginColdRequest(request.modelView(), 2);
      require(!executor.beginRestore(request.id, boundary, captures[lane], true, {}), "a RAM restore returned a read");
      result.captured[lane] = bytes(states_->current(2).auxiliary);
      executor.end(request.id);
    }
    return result;
  }

  // `passes` a command (BatchPlan::passes).
  Run run(std::span<const uint32_t> ids, std::span<const uint32_t> commands, uint32_t passes) {
    model::Runtime executor(context());
    EngineRequest request;
    request.id = ++id_;
    request.prompt.assign(ids.begin(), ids.end());
    request.maxNewTokens = 1;
    executor.beginColdRequest(request.modelView(), 0);
    uint32_t offset = 0;
    for (const uint32_t count : commands) {
      BatchPlan plan{.kind = WorkKind::Prefill, .items = {{request.id, count, offset}},
                            .decodeStage = DecodeStage::Regular, .passes = passes};
      ModelBatchItem item = windowed(ModelBatchItem{request.id, offset, count, pageTable_, 1});
      item.inputTokens = ids.subspan(offset, count);
      for (uint32_t pass = 0; pass < passes; ++pass) {
        const std::vector<ModelStepResult> results = executor.prefill(plan, std::span(&item, 1));
        if (results.size() != 1 || !results[0].failure.empty())
          throw std::runtime_error("prefill failed: " +
                                   (results.empty() ? std::string("no result") : results[0].failure));
        if (pass + 1 < passes) plan = followingPass(plan, executor.commandLimits().layers);
      }
      offset += count;
    }
    Run result;
    const std::span<const uint16_t> captured =
        model::RuntimeInstrumentation::lastCapturedRows(executor);
    result.captured.resize(captured.size());
    std::ranges::transform(captured, result.captured.begin(), widenBfloat16);
    const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, 0);
    result.logits.assign(logits.begin(), logits.end());
    executor.end(request.id);
    return result;
  }
};

// The final norm's rows are those the draft captures at the id past the applications.
struct Expected final {
  std::vector<float> outputs;
  std::vector<float> logits;
  std::vector<float> finalNorm;

  // An application's output rows, or the final norm's past the applications.
  [[nodiscard]] std::span<const float> rows(uint32_t application, uint32_t applications, uint32_t hidden) const {
    const uint64_t count = uint64_t{kSampledRows.size()} * hidden;
    return application == applications ? std::span<const float>(finalNorm)
                                       : std::span<const float>(outputs).subspan(application * count, count);
  }
};

Expected readExpected(const std::filesystem::path &directory, const model::Inkling2LoopLayout &layout) {
  std::ifstream file(directory / "expected.f32", std::ios::binary);
  const uint64_t rows = uint64_t{kSampledRows.size()} * layout.hiddenSize;
  Expected expected{std::vector<float>(layout.layers * rows), std::vector<float>(layout.tokens()),
                    std::vector<float>(rows)};
  for (std::vector<float> *values : {&expected.outputs, &expected.logits, &expected.finalNorm})
    file.read(reinterpret_cast<char *>(values->data()), static_cast<std::streamsize>(values->size() * 4));
  require(file && file.peek() == EOF, "expected.f32 is not the fixture's outputs (" + directory.string() + ")");
  return expected;
}

// Mean |engine - reference| over mean |reference| at the sampled rows: twice what an M5 Pro measured.
constexpr std::array<double, 24> kOutputBounds{
    0.0165, 0.0196, 0.0204, 0.0245, 0.0295, 0.0313, 0.0345, 0.0373, 0.0364, 0.0834, 0.0971, 0.0930,
    0.0829, 0.1003, 0.1090, 0.1796, 0.1894, 0.2083, 0.1905, 0.2032, 0.2463, 0.2558, 0.3018, 0.2978};
constexpr double kFinalNormBound = 0.2161;
// Twice the most four Macs measured (KL), against the reference and against the same rows in other commands.
constexpr double kLogitsBound = 0.025;
// A joint prefill takes other tiles than a lane's prompt alone, whose roundings this fixture carries through its 24
// applications: twice the most four Macs measured.
constexpr double kLanePrefillBound = 0.0244, kLaneDecodeBound = 0.0354;

// The mean absolute difference over the mean absolute value at the sampled rows.
double relativeError(const Run &run, uint32_t slot, std::span<const float> want, uint32_t hidden) {
  double difference = 0.0, magnitude = 0.0;
  for (uint32_t sample = 0; sample < kSampledRows.size(); ++sample)
    for (uint32_t column = 0; column < hidden; ++column) {
      const float got = run.captured[(uint64_t{kSampledRows[sample]} * kCaptured + slot) * hidden + column];
      difference += std::abs(got - want[uint64_t{sample} * hidden + column]);
      magnitude += std::abs(want[uint64_t{sample} * hidden + column]);
    }
  return difference / magnitude;
}

// `streamed` holds its routed experts in the smallest store.
struct Loaded final {
  Loaded(const char *metallib, const std::filesystem::path &fixtureDirectory)
      : root(std::filesystem::temp_directory_path() / ("inkling2-target-test-" + std::to_string(getpid()))),
        fixture(written(root)),
        expected(readExpected(fixtureDirectory, fixture.layout)), ids(prompt(fixture.layout.tokens())),
        backend(metallib), model(capturing(1)),
        streamed(model::loadModel(
            backend, root, fixture.descriptor(captureIds(1)),
            {.expertMemoryBytes = model::streamableWeights(root, fixture.descriptor(captureIds(1)),
                                                           {.streamExperts = true})
                                      .expertMinimumBytes,
             .readers = std::make_shared<model::SsdReaders>(model::kSsdReaders)})) {
    require(streamed.expertStore() != nullptr, "the fixture's routed experts did not stream");
  }
  ~Loaded() { std::filesystem::remove_all(root); }

  static Fixture written(const std::filesystem::path &root) {
    std::filesystem::remove_all(root);
    return writeFixture(root);
  }

  [[nodiscard]] model::LoadedModel capturing(uint32_t first) {
    return model::loadModel(backend, root, fixture.descriptor(captureIds(first)));
  }

  std::filesystem::path root;
  Fixture fixture;
  Expected expected;
  std::vector<uint32_t> ids;
  metal::MetalBackend backend;
  model::LoadedModel model;
  model::LoadedModel streamed;
};

// The application before it, or, where a loop pass restarts, the one before the loop.
uint32_t writer(const model::Inkling2LoopSchedule &schedule, uint32_t application) {
  uint32_t source = application - 1;
  while (schedule.output(source) != schedule.input(application)) --source;
  return source;
}

std::vector<std::vector<uint32_t>> lanePrompts(const std::vector<uint32_t> &ids) {
  return {{ids[0]}, {ids[1]}, {ids[2]}, std::vector<uint32_t>(ids.begin() + 3, ids.begin() + 1000)};
}

// Through writePassThroughRoot's draft, a proposal's candidates and scores follow from the mask token's row alone.
int runDraftRows(Loaded &loaded) {
  const model::Inkling2LoopLayout &layout = loaded.fixture.layout;
  const uint32_t hidden = layout.hiddenSize, tokens = layout.tokens(), candidates = SPLASH_DRAFT_CANDIDATES;
  const std::vector<gguf_fixtures::Tensor> tensors = gguf_fixtures::inkling2Tensors(layout, kSeed);
  const auto tensor = [&](std::string_view name) -> const gguf_fixtures::Tensor & {
    const auto found = std::ranges::find_if(tensors, [&](const gguf_fixtures::Tensor &t) { return t.name == name; });
    require(found != tensors.end(), "the fixture has no " + std::string(name));
    return *found;
  };
  const auto tableRow = [&](const gguf_fixtures::Tensor &table, uint32_t row) {
    std::vector<float> values(hidden);
    const uint32_t bytes = gguf_reference::rowBytes(gguf_reference::Q80, hidden);
    gguf_reference::rowValues(gguf_reference::Q80, table.data.data() + uint64_t{row} * bytes, hidden, values.data());
    return values;
  };
  const auto bf16 = [](float value) { return gguf_reference::bf2f(gguf_reference::f2bf(value)); };
  // An RMS norm in fp32 into bf16 rows, as the engine's.
  const auto normed = [&](std::vector<float> rows, const auto &weight) {
    double squares = 0.0;
    for (const float value : rows) squares += double(value) * value;
    const float scale = 1.0F / std::sqrt(float(squares / hidden) + SPLASH_RMS_EPSILON);
    for (uint32_t i = 0; i < hidden; ++i) rows[i] = bf16(rows[i] * scale * weight(i));
    return rows;
  };
  const gguf_fixtures::Tensor &norm = tensor("token_embd_norm.weight"), &head = tensor("output.weight");
  std::vector<float> row = tableRow(tensor("token_embd.weight"), layout.maskToken);
  for (float &value : row) value = bf16(value);
  row = normed(row, [&](uint32_t i) { return gguf_fixtures::loadFloat(norm.data, i); });
  // The row's values times the first padding row's, of a root mean square of 1, in bf16.
  const std::vector<float> padding = tableRow(head, tokens);
  std::vector<float> weights(hidden);
  double squares = 0.0;
  for (uint32_t i = 0; i < hidden; ++i) {
    weights[i] = row[i] * padding[i];
    squares += double(weights[i]) * weights[i];
  }
  std::vector<uint16_t> finalNorm(hidden);
  for (uint32_t i = 0; i < hidden; ++i) {
    finalNorm[i] = gguf_reference::f2bf(float(weights[i] / std::sqrt(squares / hidden)));
    weights[i] = gguf_reference::bf2f(finalNorm[i]);
  }
  row = normed(row, [&](uint32_t i) { return weights[i]; });
  // A draft reads the leading bits of a split head: each code at the middle of the eight that share them.
  const bool split = ops::KernelCalibration::of(loaded.backend.capabilities()).matmulLanes == ops::MatmulLanes::Quads;
  std::vector<float> logits(layout.vocabularySize);
  for (uint32_t token = 0; token < layout.vocabularySize; ++token) {
    std::vector<float> values = tableRow(head, token);
    for (uint32_t i = 0; split && i < hidden; ++i) {
      const uint8_t *block = head.data.data() + uint64_t{token} * gguf_reference::rowBytes(gguf_reference::Q80, hidden) + i / 32 * 34;
      values[i] += gguf_reference::h2f(uint16_t(block[0] | block[1] << 8)) * (3.5F - float(block[2 + i % 32] % 8));
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < hidden; ++i) sum += double(row[i]) * values[i];
    logits[token] = float(sum);
  }
  std::vector<uint32_t> order(tokens);
  std::iota(order.begin(), order.end(), 0u);
  std::ranges::sort(order, [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
  require(logits[tokens] > logits[order[0]], "the first padding row does not lead the pass-through draft's logits");
  const std::filesystem::path root = loaded.root.string() + "-pass-through";
  writePassThroughRoot(loaded.fixture, root, finalNorm);
  model::LoadedModel model = model::loadModel(loaded.backend, root, loaded.fixture.descriptor(captureIds(1)));
  Harness harness(loaded.backend, model);
  const model::RuntimeInstrumentation::DraftLattice lattice =
      harness.latticeAfter(std::span(loaded.ids).first(100));
  std::filesystem::remove_all(root);
  const uint32_t positions = SPLASH_DRAFT_PROPOSAL_TOKENS;
  require(lattice.candidates.size() == positions * candidates && std::ranges::max(lattice.first) > 0.0F,
          "the draft's lattice is not a cycle's");
  // A candidate past the 16th logit only within the rounding of the 16th.
  double unaryDifference = 0.0;
  bool sameCandidates = true, noPadding = true;
  for (uint32_t position = 0; position < positions; ++position)
    for (uint32_t i = 0; i < candidates; ++i) {
      const uint32_t token = lattice.candidates[position * candidates + i];
      noPadding = noPadding && token < tokens;
      if (token >= tokens) continue;
      sameCandidates = sameCandidates && logits[token] >= logits[order[candidates - 1]] - 1e-3F;
      unaryDifference = std::max(unaryDifference, double(std::abs(lattice.unary[position * candidates + i] - logits[token])));
    }
  const bool noEdges = std::ranges::all_of(lattice.edges, [](float edge) { return edge == 0.0F; });
  const auto softmax = [&](float softcap) {
    std::vector<double> p(candidates);
    double top = -INFINITY, sum = 0.0;
    for (uint32_t i = 0; i < candidates; ++i) {
      const double unary = lattice.unary[i];
      p[i] = softcap > 0.0F ? softcap * std::tanh(unary / softcap) : unary;
      top = std::max(top, p[i]);
    }
    for (double &value : p) sum += value = std::exp(value - top);
    for (double &value : p) value /= sum;
    return p;
  };
  const auto distance = [&](const std::vector<double> &p) {
    double most = 0.0;
    for (uint32_t i = 0; i < candidates; ++i)
      if (lattice.first[i] > 0.0F) most = std::max(most, std::abs(p[i] - lattice.first[i]));
    return most;
  };
  const double capped = distance(softmax(layout.logitSoftcap)), uncapped = distance(softmax(0.0F));
  const bool within = sameCandidates && noPadding && noEdges && unaryDifference <= 5e-3 && capped <= 1e-5;
  std::printf("%sa pass-through draft: candidates the mask row's 16 most logits %s, none past %u tokens %s, "
              "unary within %.2g of them, no edges %s, first position's probabilities %.2g from its softcapped "
              "scores (%.2g uncapped)\n",
              within ? "" : "FAIL: ", sameCandidates ? "yes" : "no", tokens, noPadding ? "yes" : "no", unaryDifference,
              noEdges ? "yes" : "no", capped, uncapped);
  return within ? 0 : 1;
}

// A seeded request draws each token by the noise of its place (SPLASH_NOISE_STRIDE), whatever its cycles verify.
int runSeededRows(Loaded &loaded) {
  const model::Inkling2LoopLayout &layout = loaded.fixture.layout;
  const std::filesystem::path root = loaded.root.string() + "-seeded-rows";
  writePassThroughRoot(loaded.fixture, root, std::vector<uint16_t>(layout.hiddenSize, *exactBfloat16(1.0F)));
  model::LoadedModel model = model::loadModel(loaded.backend, root, loaded.fixture.descriptor(captureIds(1)));
  Harness harness(loaded.backend, model);
  Harness::Decoded all;
  for (const uint64_t seed : {1U, 2U, 3U})
    for (const uint32_t rows : {1U, model::ExecutionLimits::draftQueryRows, model::ExecutionLimits::targetVerifyRows}) {
      const Harness::Decoded own = harness.decodeTokens(std::span(loaded.ids).first(100), seed, 48, rows);
      all = {all.tokens + own.tokens, all.cycles + own.cycles, all.strays + own.strays};
    }
  std::filesystem::remove_all(root);
  const bool within = !all.strays && all.cycles < all.tokens;
  std::printf("%sseeded requests: %u tokens in %u cycles, %u not drawn by the noise of their places\n",
              within ? "" : "FAIL: ", all.tokens, all.cycles, all.strays);
  return !within;
}

// Tensors live at once are disjoint, zeroed buffers stay zero, and gate and attention phases overlay each other.
int runScratchLayout(metal::MetalBackend &backend) {
  const model::Inkling2LoopLayout layout;
  const model::Inkling2LoopSchedule schedule = layout.schedule();
  struct Span final {
    const std::byte *begin;
    const std::byte *end;
  };
  const auto spanOf = [](const metal::MetalBuffer &buffer) -> Span {
    const auto *p = static_cast<const std::byte *>(buffer.contents());
    require(p && buffer.sizeBytes(), "scratch view is missing its allocation");
    return {p, p + buffer.sizeBytes()};
  };
  const auto overlaps = [](Span a, Span b) { return a.begin < b.end && b.begin < a.end; };
  const auto requireDisjoint = [&](std::span<const Span> spans, const char *what) {
    for (size_t i = 0; i < spans.size(); ++i)
      for (size_t j = i + 1; j < spans.size(); ++j)
        require(!overlaps(spans[i], spans[j]), std::string("overlapping Inkling-2-Mini scratch views: ") + what);
  };
  const auto requireAllZero = [](const metal::MetalBuffer &buffer, const char *what) {
    const auto *bytes = static_cast<const uint8_t *>(buffer.contents());
    require(bytes && buffer.sizeBytes(), std::string("missing zeroed scratch view: ") + what);
    for (uint64_t i = 0; i < buffer.sizeBytes(); ++i)
      require(bytes[i] == 0, std::string("nonzero byte in ") + what);
  };
  for (const uint32_t lanes : {4u, 8u})
    for (const uint32_t chunks : {1u, 4u}) {
      model::QwenTargetGeometry geometry(layout, {});
      geometry.lanes = lanes;
      geometry.kvLayout = layout.kvLayout();
      geometry.stateLayout = layout.gdnStateLayout();
      const model::QwenTargetScratchBytes planned = model::Inkling2LoopSteps::scratchBytes(geometry, schedule, chunks);
      model::Inkling2LoopSteps steps(geometry, schedule, backend, chunks);
      const model::QwenTargetScratchBytes allocated = steps.allocatedBytes();
      require(allocated.prefill == planned.prefill && allocated.decode == planned.decode,
              "Inkling-2-Mini step scratch planned bytes do not match allocated bytes");

      std::vector<Span> persistent;
      for (uint32_t c = 0; c < chunks; ++c) {
        const model::Inkling2LoopScratch s = steps.prefillScratch(c);
        persistent.push_back(spanOf(s.stack));
        persistent.push_back(spanOf(s.previous));
        persistent.push_back(spanOf(s.residual));
      }
      const model::Inkling2LoopScratch p = steps.prefillScratch(0);
      for (const metal::MetalBuffer &b :
           {p.gateRows, p.keyInput, p.valueInput, p.gateCounters, p.attentionCounters})
        persistent.push_back(spanOf(b));
      requireAllZero(p.gateCounters, "prefill gateCounters");
      requireAllZero(p.attentionCounters, "prefill attentionCounters");
      const std::array<Span, 4> prefillGate{spanOf(p.mixed), spanOf(p.gateSums), spanOf(p.gatedRows),
                                            spanOf(p.gateSquares)};
      const std::array<Span, 6> prefillAttention{spanOf(p.keys),      spanOf(p.values),        spanOf(p.keyTaps),
                                                 spanOf(p.valueTaps), spanOf(p.convolvedKeys), spanOf(p.convolvedValues)};
      const auto withPersistent = [&](std::span<const Span> phase) {
        std::vector<Span> all = persistent;
        all.insert(all.end(), phase.begin(), phase.end());
        return all;
      };
      requireDisjoint(withPersistent(prefillGate), "prefill persistent + gate");
      requireDisjoint(withPersistent(prefillAttention), "prefill persistent + attention");
      require(overlaps(spanOf(p.mixed), spanOf(p.keys)),
              "prefill attention scratch did not share bytes with gate scratch");
      uint64_t unaliasedPrefill = 0;
      for (const Span &s : persistent) unaliasedPrefill += alignUp(static_cast<uint64_t>(s.end - s.begin));
      for (const Span &s : prefillGate) unaliasedPrefill += alignUp(static_cast<uint64_t>(s.end - s.begin));
      for (const Span &s : prefillAttention) unaliasedPrefill += alignUp(static_cast<uint64_t>(s.end - s.begin));
      require(allocated.prefill < unaliasedPrefill, "prefill step scratch aliasing saved no memory");

      const model::Inkling2LoopScratch d = steps.verifyScratch();
      requireAllZero(d.gateCounters, "decode gateCounters");
      requireAllZero(d.attentionCounters, "decode attentionCounters");
      const std::array<Span, 10> decodePersistent{
          spanOf(d.stack),    spanOf(d.previous),   spanOf(d.residual),     spanOf(d.gateRows),
          spanOf(d.keyInput), spanOf(d.valueInput), spanOf(d.gateCounters), spanOf(d.tape),
          spanOf(d.attentionCounters), spanOf(d.biasTables)};
      const std::array<Span, 4> decodeGate{spanOf(d.mixed), spanOf(d.gateSums), spanOf(d.gatedRows),
                                           spanOf(d.gateSquares)};
      const std::array<Span, 6> decodeAttentionSplit{spanOf(d.keys),      spanOf(d.values),        spanOf(d.keyTaps),
                                                     spanOf(d.valueTaps), spanOf(d.convolvedKeys), spanOf(d.convolvedValues)};
      const std::array<Span, 5> decodeAttentionPaired{spanOf(d.keyValues), spanOf(d.keyTaps), spanOf(d.valueTaps),
                                                      spanOf(d.convolvedKeys), spanOf(d.convolvedValues)};
      const auto withDecodePersistent = [&](std::span<const Span> phase) {
        std::vector<Span> all(decodePersistent.begin(), decodePersistent.end());
        all.insert(all.end(), phase.begin(), phase.end());
        return all;
      };
      requireDisjoint(withDecodePersistent(decodeGate), "decode persistent + gate");
      requireDisjoint(withDecodePersistent(decodeAttentionSplit), "decode persistent + split attention");
      requireDisjoint(withDecodePersistent(decodeAttentionPaired), "decode persistent + paired attention");
      require(overlaps(spanOf(d.mixed), spanOf(d.keys)) && overlaps(spanOf(d.keys), spanOf(d.keyValues)),
              "decode attention scratch did not share bytes with gate scratch or paired keyValues");
      uint64_t unaliasedDecode = 0;
      for (const Span &s : decodePersistent) unaliasedDecode += alignUp(static_cast<uint64_t>(s.end - s.begin));
      for (const Span &s : decodeGate) unaliasedDecode += alignUp(static_cast<uint64_t>(s.end - s.begin));
      for (const Span &s : decodeAttentionSplit) unaliasedDecode += alignUp(static_cast<uint64_t>(s.end - s.begin));
      unaliasedDecode += alignUp(d.keyValues.sizeBytes());
      require(allocated.decode < unaliasedDecode, "decode step scratch aliasing saved no memory");
    }
  std::printf("step scratch layout: planned == allocated, persistent and intra-phase views disjoint, transient phases aliased\n");
  return 0;
}

int runComparisons(Loaded &loaded) {
  int failures = runScratchLayout(loaded.backend);
  const model::Inkling2LoopLayout &layout = loaded.fixture.layout;
  const std::vector<uint32_t> &ids = loaded.ids;
  const uint32_t hidden = layout.hiddenSize, applications = layout.layers, tokens = layout.tokens();
  const std::array<uint32_t, 1> whole{kPromptRows};
  const model::Inkling2LoopSchedule schedule = layout.schedule();
  std::optional<Run> wholeRun;
  // The rows passed into each application, and the final norm's.
  require(applications % kCaptured == 0, "the fixture's ids are not whole runs of a draft's");
  for (uint32_t first = 1; first + kCaptured - 1 <= applications; first += kCaptured) {
    model::LoadedModel model = loaded.capturing(first);
    Harness harness(loaded.backend, model);
    const Run run = harness.run(ids, whole, 1);
    for (uint32_t slot = 0; slot < kCaptured; ++slot) {
      const uint32_t id = first + slot, application = id == applications ? id : writer(schedule, id);
      const double error =
          relativeError(run, slot, loaded.expected.rows(application, applications, hidden), hidden);
      const double bound = id == applications ? kFinalNormBound : kOutputBounds[application];
      const bool within = error <= bound;
      if (id == applications)
        std::printf("%sid %2u, the final norm's rows: mean|d|/mean|ref| %.5f (bound %.4f)\n", within ? "" : "FAIL: ",
                    id, error, bound);
      else
        std::printf("%sid %2u, application %2u's output: mean|d|/mean|ref| %.5f (bound %.4f)\n",
                    within ? "" : "FAIL: ", id, application, error, bound);
      failures += !within;
    }
    if (first == 1) wholeRun = run;
  }
  const std::span<const float> wholeLogits = std::span(wholeRun->logits).first(tokens);
  const double kl = test::klDivergence(loaded.expected.logits, wholeLogits);
  std::printf("%slast row's logits: KL %.3g (bound %.3g)\n", kl <= kLogitsBound ? "" : "FAIL: ", kl, kLogitsBound);
  failures += kl > kLogitsBound;
  // The second command reads the convolutions' state and the K/V the first left.
  Harness harness(loaded.backend, loaded.model);
  const std::array<uint32_t, 2> split{kSplitRow, kPromptRows - kSplitRow};
  const Run two = harness.run(ids, split, 1);
  const double splitKl = test::klDivergence(wholeLogits, std::span(two.logits).first(tokens));
  std::printf("%stwo commands against one: KL %.3g (bound %.3g)\n", splitKl <= kLogitsBound ? "" : "FAIL: ", splitKl,
              kLogitsBound);
  failures += splitKl > kLogitsBound;
  // Under validation they only run; runBitwise compares them.
  const std::vector<test::LaneLogits> lanes = harness.runLanes(lanePrompts(ids));
  bool finite = true;
  for (const test::LaneLogits &lane : lanes)
    for (uint32_t token = 0; token < tokens; ++token)
      finite = finite && std::isfinite(lane.prompt[token]) && std::isfinite(lane.step[token]);
  std::printf("%sfour lanes: a prefill of four sequences and a decode step of the four ran\n", finite ? "" : "FAIL: ");
  failures += !finite;
  // The chunk reads every block's experts ahead of its next application's.
  Harness streamed(loaded.backend, loaded.streamed);
  const Run streamedRun = streamed.run(ids, whole, 1);
  const double streamedKl = test::klDivergence(loaded.expected.logits, std::span(streamedRun.logits).first(tokens));
  std::printf("%sstreamed experts, last row's logits: KL %.3g (bound %.3g)\n",
              streamedKl <= kLogitsBound ? "" : "FAIL: ", streamedKl, kLogitsBound);
  failures += streamedKl > kLogitsBound;
  finite = true;
  for (const test::LaneLogits &lane : streamed.runLanes(lanePrompts(ids)))
    for (uint32_t token = 0; token < tokens; ++token)
      finite = finite && std::isfinite(lane.prompt[token]) && std::isfinite(lane.step[token]);
  std::printf("%sstreamed experts, four lanes: a prefill of four sequences and a decode step of the four ran\n",
              finite ? "" : "FAIL: ");
  failures += !finite;
  return failures + runDraftRows(loaded) + runSeededRows(loaded);
}

// On the kernels as serving compiles them.
int runBitwise(Loaded &loaded) {
  const std::vector<uint32_t> &ids = loaded.ids;
  const uint32_t applications = loaded.fixture.layout.layers, tokens = loaded.fixture.layout.tokens();
  const std::array<uint32_t, 1> whole{kPromptRows};
  int failures = 0;
  const auto check = [&](bool same, const std::string &what) {
    std::printf("%s%s\n", same ? "" : "FAIL: ", what.c_str());
    failures += !same;
  };
  // Stopped between every two applications, a command computes what it computes whole.
  for (uint32_t first = 1; first + kCaptured - 1 <= applications; first += kCaptured) {
    model::LoadedModel model = loaded.capturing(first);
    Harness harness(loaded.backend, model);
    const Run run = harness.run(ids, whole, 1), cut = harness.run(ids, whole, applications);
    check(cut.captured == run.captured && cut.logits == run.logits,
          "the rows ids " + std::to_string(first) + "-" + std::to_string(first + kCaptured - 1) +
              " read and the logits in passes of one application: the whole command's bits");
  }
  Harness harness(loaded.backend, loaded.model);
  const std::vector<std::vector<uint32_t>> prompts = lanePrompts(ids);
  const std::vector<test::LaneLogits> lanes = harness.runLanes(prompts);
  // A lane reads its own state, pages and rows alone, so other prompts beside it change no bit.
  std::vector<std::vector<uint32_t>> others = prompts;
  for (uint32_t lane = 1; lane < kLanes; ++lane)
    for (uint32_t &id : others[lane]) id = (id + 101) % tokens;
  check(harness.runLanes(others)[0] == lanes[0], "lane 0 beside other prompts of the same lengths: the same bits");
  const std::vector<test::LaneLogits> same =
      harness.runLanes(std::vector<std::vector<uint32_t>>(kLanes, prompts[1]));
  bool alike = true;
  for (uint32_t lane = 1; lane < kLanes; ++lane) alike = alike && same[lane] == same[0];
  check(alike, "four lanes of one prompt: the same bits on every lane");
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    std::vector<uint32_t> extended = prompts[lane];
    const std::array<uint32_t, 1> alone{static_cast<uint32_t>(extended.size())};
    const Run single = harness.run(extended, alone, 1);
    extended.push_back(lanes[lane].firstToken);
    const std::array<uint32_t, 1> longer{static_cast<uint32_t>(extended.size())};
    const Run next = harness.run(extended, longer, 1);
    const double prefillKl =
        test::klDivergence(std::span(single.logits).first(tokens), std::span(lanes[lane].prompt).first(tokens));
    const double decodeKl =
        test::klDivergence(std::span(next.logits).first(tokens), std::span(lanes[lane].step).first(tokens));
    const bool within = prefillKl <= kLanePrefillBound && decodeKl <= kLaneDecodeBound;
    std::printf("%slane %u of %u against its own prompt alone: prefill KL %.3g (bound %.3g), decode step KL %.3g "
                "(bound %.3g)\n",
                within ? "" : "FAIL: ", lane, kLanes, prefillKl, kLanePrefillBound, decodeKl, kLaneDecodeBound);
    failures += !within;
  }
  // Streamed experts compute the resident ones' bits.
  Harness streamed(loaded.backend, loaded.streamed);
  check(streamed.run(ids, whole, 1).logits == harness.run(ids, whole, 1).logits,
        "streamed experts, the prompt: the resident experts' bits");
  check(streamed.runLanes(prompts) == lanes, "streamed experts, four lanes: the resident experts' bits");
  // A step scratch given back and taken again changes no bit.
  check(harness.runLanes(prompts, true) == lanes,
        "four lanes after the step scratch went and came back: the same bits");
  // The fold of a lane's first `taken` rows is what the commit writes where it retained exactly those; each lane has a
  // chain of its own.
  const ops::StopTokens &stops = loaded.fixture.layout.stopTokens;
  std::array<std::vector<uint32_t>, 2> runs;
  for (uint32_t lane = 0, at = 700; lane < 2; ++lane, at = 900)
    for (; runs[lane].size() < model::ExecutionLimits::draftQueryRows; ++at)
      if (!stops.contains(ids[at]) && std::ranges::find(runs[0], ids[at]) == runs[0].end() &&
          std::ranges::find(runs[1], ids[at]) == runs[1].end())
        runs[lane].push_back(ids[at]);
  uint32_t end = ids[800];
  while (stops.contains(end) || std::ranges::find(runs[0], end) != runs[0].end() ||
         std::ranges::find(runs[1], end) != runs[1].end())
    end = (end + 1) % tokens;
  for (const uint32_t taken : {1u, 2u, 5u, 7u}) {
    const uint32_t length = 4 * kv::kPageTokens - taken;
    const std::array<std::vector<uint32_t>, 2> lanePrompts{std::vector<uint32_t>(ids.begin(), ids.begin() + length),
                                                           std::vector<uint32_t>(ids.begin() + 100,
                                                                                 ids.begin() + 100 + length)};
    const Harness::Folds first = harness.folds(lanePrompts, runs, taken, end, {false, true});
    const Harness::Folds second = harness.folds(lanePrompts, runs, taken, end, {true, false});
    const uint32_t chain = model::ExecutionLimits::draftQueryRows;
    const bool retained = first.retained == std::array<uint32_t, 2>{taken, chain} &&
                          second.retained == std::array<uint32_t, 2>{chain, taken};
    check(retained && first.captured[0] == first.committed[0] && second.captured[1] == second.committed[1] &&
              first.committed[0] != second.committed[1],
          "a decode capture of all " + std::to_string(taken) + " rows its lane retained, on either lane: the " +
              "convolution state its commit writes, bit for bit");
    check(retained && first.captured[1] == second.committed[1] && second.captured[0] == first.committed[0],
          "a decode capture of the first " + std::to_string(taken) + " of " + std::to_string(chain) +
              " retained rows, on either lane: the convolution state its commit writes of exactly those, bit for " +
              "bit");
  }
  return failures;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 4 && std::string_view(argv[2]) == "--write-fixture") {
        const std::filesystem::path directory(argv[3]);
        const Fixture fixture = writeFixture(directory);
        const std::vector<uint32_t> ids = prompt(fixture.layout.tokens());
        std::ofstream file(directory / "prompt.u32", std::ios::binary);
        file.write(reinterpret_cast<const char *>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
        require(static_cast<bool>(file), "cannot write the prompt");
        std::printf("wrote %s/target/inkling2-fixture.gguf and %s/prompt.u32\n", argv[3], argv[3]);
        return 0;
      }
      const bool bitwise = argc == 4 && std::string_view(argv[3]) == "bitwise";
      if (argc != 3 && !bitwise) {
        std::cerr << "usage: inkling2-target METALLIB FIXTURE_DIR [bitwise] | METALLIB --write-fixture DIR\n";
        return 2;
      }
      // Shader validation compiles the kernels apart, which can move a value by its last bit.
      if (bitwise && splash::test::shaderValidation())
        throw std::runtime_error("bitwise runs without shader validation");
      Loaded loaded(argv[1], argv[2]);
      const int failures = bitwise ? runBitwise(loaded) : runComparisons(loaded);
      std::printf(failures ? "inkling2-target: %d failures\n" : "inkling2-target: passed\n", failures);
      return failures ? 1 : 0;
    } catch (const std::exception &error) {
      std::cerr << "inkling2-target: " << error.what() << '\n';
      return 1;
    }
  }
}
