// Two chunks of a MoE prompt that take turns at each layer beside the Neural Engine (QwenTarget::addOverlappedLayers),
// with the runtime that serves: on a small Qwen3.6 MoE and a small Qwen3.8-Flash-Next, or on the model of MODEL_ROOT.
#include "SyntheticModels.hpp"
#include "TargetHarness.hpp"
#include "TestFiles.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "ops/AneMixers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

namespace {

using namespace splash;
using test::LaneLogits;
using test::require;
using Faults = ane::ProgramInstrumentation::Faults;

std::vector<uint32_t> prompt(uint32_t rows, uint32_t seed, uint32_t vocabulary) {
  std::mt19937 random(seed);
  std::vector<uint32_t> tokens(rows);
  for (uint32_t &token : tokens) token = random() % vocabulary;
  return tokens;
}

class Overlap final : test::TargetHarness {
public:
  // Past `mostRows` rows a small model of random weights leaves the finite numbers on the GPU alone too.
  Overlap(metal::MetalBackend &backend, model::LoadedModel &model, std::string name, bool small, uint32_t mostRows,
          ops::AneMixers::Shares shares)
      : TargetHarness(backend, model, 4, ops::AneMixers::kMaximumRows), name_(std::move(name)), small_(small),
        mostRows_(mostRows), shares_(shares), split_(split()), executor_(contextWith(*split_)) {}

  // A prompt computes the same bits whatever prompt takes the other chunk's turns: of other rows, whose kernels lay
  // their scratch out in other ways, and of other tokens. So nothing a turn leaves to its next lies where the other
  // chunk writes.
  void companyChangesNothing() {
    // Of two, three and four chunks.
    for (const auto [first, chunks] : {std::pair{1344u, 2u}, {512u, 2u}, {1376u, 3u}, {2048u, 3u}, {2048u, 4u}}) {
      const std::vector<uint32_t> own = tokens(first, 1);
      std::vector<LaneLogits> alone, other;
      const uint32_t rest = (chunks - 1) * first;
      if (first + rest > mostRows_) continue;
      require(split_->chunksOf(first + rest) == chunks, name_ + ": a command has another number of chunks");
      // The first chunk ends with the first prompt for each of these, as a command is cut evenly in whole tiles.
      for (const uint32_t second : {rest - 7, rest, rest - 31 * (chunks - 1)}) {
        const std::vector<LaneLogits> both = run({own, tokens(second, second)});
        if (alone.empty()) alone = both;
        require(both[0].prompt == alone[0].prompt,
                name_ + ": " + std::to_string(first) + " rows change beside " + std::to_string(second) + " others, by " +
                    std::to_string(apart(both, alone)));
      }
      const std::vector<uint32_t> behind = tokens(rest - 7, 2);
      for (const uint32_t seed : {3u, 4u}) {
        const std::vector<LaneLogits> both = run({tokens(first, seed), behind});
        if (other.empty()) other = both;
        require(both[1].prompt == other[1].prompt,
                name_ + ": the second chunk's prompt changes with the first's, by " +
                    std::to_string(apart(both, other, 1)));
      }
    }
    require(split_->served().commands == commands_, name_ + ": a command ran without the split");
    std::cout << name_ << ": a prompt's bits do not depend on the prompt that takes turns with it\n";
  }

  // A prompt's second chunk scans and attends from what the first left at the same layer, so it computes what it does on
  // the GPU alone, up to a rounding. The GPU alone rounds a prompt in other ways too where another shares its chunk,
  // which tells how far the model's logits follow a rounding.
  void chunksFollowEachOther() {
    model::RuntimeContext alike = contextWith(*split_);
    alike.aneSplit = nullptr;
    model::Runtime gpu(alike);
    for (const uint32_t rows : {1024u, 1337u, 2048u, 3500u, 5000u, 8192u}) {
      if (rows > mostRows_) continue;
      std::vector<double> errors;
      for (uint32_t prompt = 0; prompt < (small_ ? 5u : 1u); ++prompt) {
        const std::vector<uint32_t> own = tokens(rows, rows + 10'000 * prompt);
        const std::vector<LaneLogits> got = run({own}), alone = runLanes(gpu, {own});
        require(got == run({own}), name_ + ": the same prompt computes other bits again");
        if (const uint32_t left = model::ExecutionLimits::prefillTokenBudget -
                                  std::min(rows, model::ExecutionLimits::prefillTokenBudget))
          rounding_ = std::max(rounding_, apart(runLanes(gpu, {own, tokens(left, 8)}), alone));
        errors.push_back(apart(got, alone));
      }
      std::ranges::sort(errors);
      const double error = errors[errors.size() / 2];
      // Where a rounding turns an expert's route, a small model's logits lie up to 0.7 apart, and another prompt's 1.4.
      require(error <= (small_ ? 0.5 : limit()), name_ + ": " + std::to_string(rows) + " rows lie " +
                                                     std::to_string(error) + " from the GPU alone's, whose own lie " +
                                                     std::to_string(rounding_) + " apart");
    }
    std::cout << name_ << ": a prompt across both chunks computes what it does on the GPU alone\n";
  }

  // Several prompts run past a chunk's end, each from a state of its own there.
  void severalPromptsStraddle() {
    // Small models of random weights follow a rounding too far to tell.
    if (small_) return;
    model::RuntimeContext alike = contextWith(*split_);
    alike.aneSplit = nullptr;
    model::Runtime gpu(alike);
    for (const std::vector<uint32_t> &rows :
         {std::vector<uint32_t>{1500, 1500, 1500, 1400}, {2128, 2128, 2128}, {900, 1300, 1100}}) {
      std::vector<std::vector<uint32_t>> prompts;
      for (uint32_t lane = 0; lane < rows.size(); ++lane) prompts.push_back(tokens(rows[lane], 20 + lane));
      const std::vector<LaneLogits> got = run(prompts), beside = runLanes(gpu, prompts);
      for (uint32_t lane = 0; lane < rows.size(); ++lane) {
        const std::vector<float> alone = runLanes(gpu, {prompts[lane]})[0].prompt;
        const double error = apart(got[lane].prompt, alone);
        // As far as the GPU alone's of the same command lies from it, or as a rounding may.
        require(error <= limit() + 2.0 * apart(beside[lane].prompt, alone),
                name_ + ": a prompt beside others that straddle chunks lies " + std::to_string(error) +
                    " from it alone");
      }
    }
    std::cout << name_ << ": prompts that each run past a chunk's end go on from states of their own\n";
  }

  // The cache keeps states from inside a command. Those of the first chunk's rows keep their bits whatever the second
  // holds; within a chunk the rows after a state share experts' tiles with those before it, so one of the second chunk's
  // is only as near the GPU alone's as a rounding leaves it.
  void aCapturedStateHoldsItsRows() {
    constexpr uint32_t rows = 2 * model::ExecutionLimits::prefillTokenBudget;
    const uint32_t chunk = split_->firstStepRows(rows);
    const uint32_t inside = chunk / 2 / kv::kPageTokens * kv::kPageTokens;
    const std::vector<uint32_t> boundaries{inside, chunk, chunk + inside};
    const std::vector<uint32_t> own = tokens(rows, 3);
    std::vector<uint32_t> other = tokens(rows, 4);
    std::ranges::copy(std::span(own).first(chunk), other.begin());
    const std::vector<std::vector<float>> states = capturedStates(executor_, own, boundaries),
                                          beside = capturedStates(executor_, other, boundaries);
    commands_ += 2;
    require(split_->served().commands == commands_, name_ + ": a command that keeps states ran without the split");
    require(states[0] == beside[0] && states[1] == beside[1],
            name_ + ": a state of the first chunk's rows follows the second chunk");
    model::RuntimeContext alike = contextWith(*split_);
    alike.aneSplit = nullptr;
    model::Runtime gpu(alike);
    const std::vector<std::vector<float>> alone = capturedStates(gpu, own, boundaries);
    for (size_t at = 0; at < boundaries.size(); ++at) {
      const double error = apart(states[at], alone[at]), step = apart(states[at], states[at ? at - 1 : 1]);
      require(error <= limit() && 2.0 * error < step, name_ + ": the state after " + std::to_string(boundaries[at]) +
                                                          " rows lies " + std::to_string(error) +
                                                          " from the GPU alone's, and " + std::to_string(step) +
                                                          " from another row's");
    }
    std::cout << name_ << ": a state cached inside the command holds the rows before it\n";
  }

  // Led layers leave their branches pending in scratch that chunks which take turns share, so such a command drops its
  // lead and computes the same bits.
  void aLeadChangesNothing() {
    const uint32_t table = executor_.commandLimits().tableLayer;
    if (!table) {
      std::cout << name_ << ": SKIP leads (no prompt leads: the model streams no table)\n";
      return;
    }
    const std::vector<uint32_t> own = tokens(2681, 7);
    const std::vector<LaneLogits> whole = run({own}), led = runLanes(executor_, {own}, 0, {1024, table + 4});
    ++commands_;
    require(led[0].prompt == whole[0].prompt,
            name_ + ": a lead moves the logits by " + std::to_string(apart(led, whole)));
    std::cout << name_ << ": a lead before two chunks that take turns changes nothing\n";
  }

  // A start sets shares until it finds the best: one set again, in programs and surfaces of a new build, computes the
  // bits of the first.
  void sharesSetAgainChangeNothing() {
    for (const uint32_t rows : {2048u, 4096u, 8192u}) {
      if (rows > mostRows_) continue;
      const std::vector<uint32_t> own = tokens(rows, 9);
      const std::vector<LaneLogits> first = run({own});
      split_->setShares({shares_.inputs == 0.5 ? 0.75 : 0.5, shares_.outputs == 0.5 ? 0.75 : 0.5}, {});
      const std::vector<LaneLogits> between = run({own});
      split_->setShares(shares_, {});
      for (uint32_t again = 0; again < 2; ++again) {
        const std::vector<LaneLogits> after = run({own});
        require(after[0].prompt == first[0].prompt,
                name_ + ": " + std::to_string(rows) + " rows change by " + std::to_string(apart(after, first)) +
                    " once their share is set again");
      }
      require(between[0].prompt != first[0].prompt, name_ + ": another share computes the same bits");
    }
    std::cout << name_ << ": a share set again computes the bits it did\n";
  }

  // The command runs again on the GPU, and those after it run there once.
  void aFaultRunsOnTheGpu() {
    // Chunks of 256 rows run on the first program, the one with the fault.
    const std::vector<uint32_t> first = tokens(256, 5), second = tokens(256, 6);
    model::Runtime gpu(context());
    const std::vector<LaneLogits> expected = runLanes(gpu, {first, second});
    ane::ProgramInstrumentation::arm({.failingEvaluation = 3});
    const std::unique_ptr<ops::AneMixers> failing = split();
    model::Runtime executor(contextWith(*failing));
    require(runLanes(executor, {first, second}) == expected, name_ + ": a rerun is not the GPU alone's");
    require(failing->retired() && executor.telemetry().aneFfnReruns == 1, name_ + ": the fault was not rerun once");
    require(executor.commandLimits().overlapRows == model::ExecutionLimits::prefillTokenBudget,
            name_ + ": a stopped split still overlaps chunks");
    require(runLanes(executor, {first, second}) == expected && executor.telemetry().aneFfnReruns == 1,
            name_ + ": a command after the fault ran twice");
    std::cout << name_ << ": a failed evaluation's command and those after it are the GPU alone's\n";
  }

private:
  // The recurrent states a request restored at each of the boundaries starts from, once one command ran the prompt.
  std::vector<std::vector<float>> capturedStates(model::Runtime &executor, const std::vector<uint32_t> &prompt,
                                                 const std::vector<uint32_t> &boundaries) {
    const auto begin = [&](uint32_t lane) {
      engine::EngineRequest request;
      request.id = ++id_;
      request.prompt = prompt;
      request.maxNewTokens = 1;
      executor.beginColdRequest(request.modelView(), lane);
      return request.id;
    };
    const auto rows = static_cast<uint32_t>(prompt.size());
    const std::vector<uint32_t> table = laneTable(0);
    const uint64_t id = begin(0);
    executor.setDraftContextPlan(id, planDraftContext(0, rows, boundaries));
    ModelBatchItem item = windowed({id, 0, rows, table, 1});
    item.inputTokens = prompt;
    for (const uint32_t boundary : boundaries) {
      metal::AllocationFailure refusal;
      item.stateCaptures.push_back({boundary, executor.reserveState(id, boundary, refusal)});
      require(item.stateCaptures.back().reservation != nullptr, name_ + ": no memory for a state");
    }
    const std::vector<ModelStepResult> results = executor.prefill(
        {.kind = WorkKind::Prefill, .items = {{id, rows, 0}}, .decodeStage = DecodeStage::Regular}, std::span(&item, 1));
    require(results[0].failure.empty() && results[0].capturedStates.size() == boundaries.size(),
            name_ + ": a command kept other states than it was asked for");
    executor.end(id);
    std::vector<std::vector<float>> states;
    for (size_t at = 0; at < boundaries.size(); ++at) {
      const uint64_t probe = begin(1);
      require(!executor.beginRestore(probe, boundaries[at], results[0].capturedStates[at], true, {}),
              name_ + ": a state in memory was read from the disk");
      std::vector<float> &values = states.emplace_back();
      for (const metal::MetalBuffer &layer : states_->current(1).recurrentLayers) {
        const auto *const first = static_cast<const float *>(layer.contents());
        values.insert(values.end(), first, first + layer.sizeBytes() / sizeof(float));
      }
      executor.end(probe);
    }
    return states;
  }
  // The RMS difference of the logits after the prompts, relative to `expected`'s. A decode step's bits may follow its
  // batch, so no check compares them beside other lanes.
  [[nodiscard]] static double apart(const std::vector<LaneLogits> &got, const std::vector<LaneLogits> &expected,
                                    size_t lane = 0) {
    return apart(got[lane].prompt, expected[lane].prompt);
  }
  [[nodiscard]] static double apart(const std::vector<float> &got, const std::vector<float> &expected) {
    // Weights or arithmetic that leave nothing to compare would pass every check.
    require(std::ranges::all_of(expected, [](float value) { return std::isfinite(value); }) &&
                std::ranges::any_of(expected, [](float value) { return value != 0.0f; }),
            "a reference holds no finite values");
    double difference = 0.0, whole = 0.0;
    for (size_t at = 0; at < expected.size(); ++at) {
      difference += std::pow(double(got[at]) - expected[at], 2.0);
      whole += std::pow(double(expected[at]), 2.0);
    }
    return std::sqrt(difference / whole);
  }
  // Small models of random weights lie up to 0.11 from the GPU alone, their states up to 0.24.
  [[nodiscard]] double limit() const { return 2.0 * rounding_ + (small_ ? 0.25 : 0.1); }
  [[nodiscard]] std::unique_ptr<ops::AneMixers> split() {
    auto split = std::make_unique<ops::AneMixers>(backend_, model::aneMixerInputs(model_), ops::AneMixers::kMinimumRows,
                                                  std::function<bool()>{}, model::aneMixerOutputs(model_), shares_);
    // Commands on either side of these rows run in other forms, so none of the prompts compared straddles them.
    split->setOutputRows(3072);
    return split;
  }
  [[nodiscard]] model::RuntimeContext contextWith(ops::AneMixers &split) {
    model::RuntimeContext result = context();
    result.aneSplit = &split;
    result.overlapsChunks = true;
    result.lanes = 4;
    return result;
  }
  [[nodiscard]] std::vector<uint32_t> tokens(uint32_t rows, uint32_t seed) const {
    return prompt(rows, seed, vocabulary_ - 16);
  }
  std::vector<LaneLogits> run(const std::vector<std::vector<uint32_t>> &prompts) {
    ++commands_;
    return runLanes(executor_, prompts);
  }

  std::string name_;
  bool small_;
  uint32_t mostRows_;
  ops::AneMixers::Shares shares_;
  std::unique_ptr<ops::AneMixers> split_;
  model::Runtime executor_;
  uint64_t commands_ = 0;
  // The most the GPU alone's logits of a prompt lie apart, as its chunk holds it alone or another too.
  double rounding_ = 0.0;
};

void check(const char *metallib, const std::filesystem::path &root, model::ModelDescriptor descriptor,
           const std::string &name, bool small = true, uint32_t mostRows = ops::AneMixers::kMaximumRows) {
  // The likeliest token after random ones may stop a request, whose decode step then never runs.
  std::visit([](auto &layout) { layout.stopTokens = {}; }, descriptor.target);
  metal::MetalBackend backend(metallib);
  // A table that some models have streams, as a server's may, so that a prompt can lead.
  model::LoadedModel model = model::loadModel(
      backend, root, descriptor,
      {.streamedTableBytes = 2ULL << 30, .readers = std::make_shared<model::SsdReaders>(model::kSsdReaders)});
  // The experts are in memory whole here, as a server's must be.
  if (const std::vector<const ops::Projection *> inputs = model::aneMixerInputs(model);
      inputs.empty() || ops::AneMixers::unsupported(inputs)) {
    std::cout << name << ": SKIP (the Neural Engine takes none of its mixers' inputs)\n";
    return;
  }
  // Each projection whole, and in parts that leave the GPU columns of the inputs, of the outputs and of both.
  for (const ops::AneMixers::Shares shares :
       {ops::AneMixers::Shares{1.0, 1.0}, {0.6, 0.45}, {0.3, 1.0}, {1.0, 0.8}}) {
    std::ostringstream label;
    label << name << " at " << shares.inputs << " and " << shares.outputs;
    Overlap overlap(backend, model, label.str(), small, mostRows, shares);
    overlap.companyChangesNothing();
    overlap.sharesSetAgainChangeNothing();
    overlap.chunksFollowEachOther();
    overlap.severalPromptsStraddle();
    overlap.aCapturedStateHoldsItsRows();
    overlap.aLeadChangesNothing();
    overlap.aFaultRunsOnTheGpu();
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2 && argc != 3) {
    std::cerr << "usage: overlap METALLIB [MODEL_ROOT]\n";
    return 2;
  }
  try {
    if (argc == 3) {
      const model::ModelDescriptor descriptor = model::inspectModelRoot(argv[2]);
      check(argv[1], argv[2], descriptor, descriptor.name, false);
    } else {
      const test::TemporaryDirectory moe("splash-overlap-moe"), flash("splash-overlap-flash");
      const engine::RuntimeResourcesConfig qwen =
          test::moeConfig(argv[1], moe.path(), test::SyntheticFill::Hashed);
      check(argv[1], qwen.modelRoot, qwen.model, "Qwen3.6 MoE");
      const engine::RuntimeResourcesConfig next =
          test::flashNextConfig(argv[1], flash.path(), gguf_fixtures::kPleTableRows, 2048, 8,
                                test::SyntheticFill::Hashed);
      check(argv[1], next.modelRoot, next.model, "Qwen3.8-Flash-Next", true, 4200);
    }
    std::cout << "overlap tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "overlap tests failed: " << error.what() << '\n';
    return 1;
  }
}
