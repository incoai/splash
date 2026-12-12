// A Gemma 4 loaded without a draft (ModelDescriptor::draftOptional) decodes
// in plain steps whose rows past a lane's anchor hold its lookup chain
// (Runtime::Impl::layOutPlainRows), on a small MLX checkpoint of the family
// (TestCheckpoint.hpp smallGemma4: two sliding layers and a full one) whose
// values are seeded, so that a token follows from its whole context: a row
// attended wrongly, or an accepted row's K/V left out of its slot, selects
// another token some cycles later.
// - A request's tokens are the plain decode's, token for token but at the
//   plain decode's own near ties (kNearTie), whatever rows its cycles take:
//   its anchors alone (forceStepRows of a row a lane, a plain one-token
//   decode), the rows its cycles choose, before any cost is measured and by
//   the costs a start measures, under --verify-rows all, and a forced
//   verify block a lane; for prompts that repeat themselves and prompts that
//   do not, before, across and past the sliding window, with and without stop
//   tokens, under a thinking budget whose end is a forced chain, and two
//   lanes in one step as each alone.
// - A prompt that repeats itself has its lookup proposals accepted: fewer
//   cycles than tokens.
// - A proposal head's chains (RuntimeInstrumentation::proposeHead, standing
//   in for Gemma 4's MTP head) are verified where no lookup chain matches:
//   right, partly wrong or all wrong, the tokens are the plain decode's, and
//   right ones are accepted.
// - A start measures the step costs of such a model as of any other
//   (Runtime::warmupDecodeBatch).
// - A reply captures its states in decode, and a follow-up that renders it
//   back resumes within a page of its end and decodes as a cold prompt does.
// - A constrained request (a parity grammar) takes only tokens its grammar
//   admits, whatever rows its cycles take, beside an unconstrained lane.
//
//   gemma4-decode METALLIB

#include "TestCheckpoint.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/Types.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "ops/PageStorage.hpp"

#import <Foundation/Foundation.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

// The lanes of the two-lane case, and the most tokens a lane holds: a prompt
// past the sliding layers' window (kWindow) and its answer.
constexpr uint32_t kLanes = 2;
constexpr uint32_t kWindow = 1024;
constexpr uint32_t kLaneTokens = kWindow + 512;
// A request's answer: enough cycles for a wrong row to show.
constexpr uint32_t kAnswer = 96;
// How far below the plain decode's selection, in its own logits, a token
// another step's rounding selects may lie. The seeded model's router takes
// its two experts of eight at margins a step's rounding crosses: a prefill
// of a decoded answer's first half and the one-row decode of it part by up to
// 2.21 (of a mean 4.3 between a row's best logit and its median one), and
// the steps of more rows from the one-row decode by up to 2.35 (M3 Pro).
constexpr float kNearTie = 3.0F;

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

// The checkpoint's tensors with seeded values in place of zeros: each
// quantized module's codes any bits, its weights so spread evenly over
// [-1/8, 1/8] (4-bit codes c: c / 60 - 1/8), the router's rows over
// [-1/2, 1/2], and every norm's and scale's multiplier 1.
std::vector<test::SyntheticTensor> seeded(std::vector<test::SyntheticTensor> tensors) {
  uint64_t state = 2612;
  const auto next = [&] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(state >> 33);
  };
  const auto bf16 = [](float value) { return static_cast<uint16_t>(std::bit_cast<uint32_t>(value) >> 16); };
  for (test::SyntheticTensor &tensor : tensors) {
    if (!tensor.data.empty() || !tensor.name.starts_with("language_model.model.")) continue;
    const uint64_t count =
        std::accumulate(tensor.shape.begin(), tensor.shape.end(), uint64_t{1}, std::multiplies<>());
    if (tensor.dtype == "U32") {
      tensor.data.resize(count * 4);
      for (uint8_t &byte : tensor.data) byte = static_cast<uint8_t>(next());
      continue;
    }
    const bool router = tensor.name.ends_with("router.proj.weight");
    const float fixed = tensor.name.ends_with(".scales") ? 1.0F / 60.0F : tensor.name.ends_with(".biases") ? -0.125F : 1.0F;
    for (uint64_t index = 0; index < count; ++index) {
      const uint16_t bits = bf16(router ? static_cast<float>(next() % 1024) / 1024.0F - 0.5F : fixed);
      tensor.data.insert(tensor.data.end(), {static_cast<uint8_t>(bits), static_cast<uint8_t>(bits >> 8)});
    }
  }
  return tensors;
}

// What a request's decode gave: its tokens, the cycles that made them, and
// the lookup proposals its cycles verified and accepted.
struct Decoded final {
  std::vector<uint32_t> tokens;
  uint32_t cycles = 0;
  uint32_t proposed = 0;
  uint32_t accepted = 0;
  uint32_t mostRows = 0;
  // Of a decode of the anchors alone: the logits that selected each token,
  // its prompt's last row's and then each cycle's one row's.
  std::vector<std::vector<float>> logits;
  // Of a decode that captures its reply's states: how many its cycles
  // sealed, and the last, at `capturedAt` tokens.
  uint32_t captures = 0;
  std::shared_ptr<const CompositeState> captured;
  uint32_t capturedAt = 0;
};

// How a run's cycles take their rows.
enum class Rows {
  // The anchors alone: a plain decode of a token a cycle.
  Anchors,
  // As the cycles choose them (--verify-rows auto).
  Chosen,
  // A verify block a lane, forced: each lane's lookup chain, then its anchor.
  Block,
};

struct Request final {
  std::vector<uint32_t> prompt;
  bool ignoreStops = false;
  std::optional<ThinkingBudget> thinking{};
  // Its cycles capture the state of each page their rows may reach, as the
  // engine reserves a reply's (Engine::reserveReplyCapture).
  bool captures = false;
  // It resumes from this state at `resumeAt` tokens of its prompt, whose
  // K/V up to there its lane's pages hold, and prefills the rest.
  std::shared_ptr<const CompositeState> resume{};
  uint32_t resumeAt = 0;
  // Constrained by a grammar of alternating parity (parityMasks): its first
  // token even, each one after a token of the other parity; or by one that
  // admits every token, whose masks change nothing.
  bool parity = false;
  bool admitsAll = false;
  [[nodiscard]] bool constrained() const noexcept { return parity || admitsAll; }
};

// The masks of a parity grammar's request (Request::parity) for a cycle's
// rows, as a server's grammar finds them along each row's path: one before
// the anchor, which admits it, then one after each row's token, which admits
// the tokens of the other parity. A token's parity is the whole state, so a
// row's parents do not matter. Initial: the first token's, the even ones.
// All: every mask admits every token (Request::admitsAll).
std::vector<uint32_t> parityMasks(std::span<const uint32_t> rows, uint32_t vocabulary, bool initial = false,
                                  bool all = false) {
  const uint32_t words = model::maskWordsPerToken(vocabulary);
  const auto admit = [&](std::vector<uint32_t> &masks, uint32_t parity) {
    const size_t base = masks.size();
    masks.resize(base + words, 0);
    for (uint32_t token = all ? 0 : parity; token < vocabulary; token += all ? 1 : 2)
      masks[base + token / 32] |= 1u << (token % 32);
  };
  std::vector<uint32_t> masks;
  if (initial) {
    admit(masks, 0);
    return masks;
  }
  admit(masks, rows[0] % 2);
  for (const uint32_t token : rows) admit(masks, 1 - token % 2);
  return masks;
}

// A draftless model root of the small Gemma 4, its runtime's KV and states.
class Harness final {
public:
  explicit Harness(const char *metallib)
      : root_(std::filesystem::temp_directory_path() / ("gemma4-decode-test-" + std::to_string(getpid()))),
        backend_(metallib), model_(load()), operators_(backend_.capabilities(), ops::Int8Activations::Off),
        governor_(backend_, backend_.capabilities().recommendedMaxWorkingSetBytes, 1, 1, queryHostMemory, 0),
        claim_(governor_, governor_.ledger().open({.cls = ClaimClass::Floor})) {
    const kv::Layout layout = model_.targetKvLayout(kv::Format::BFloat16);
    const uint32_t extent = layout.maximumExtentPages();
    lanePages_ = kLaneTokens / kv::kPageTokens;
    // Each block's window unit lies past every lane's base pages, and the
    // storage holds a start's runway, whose warmups lay their own pages.
    const uint32_t stride = kLanes * lanePages_;
    const uint32_t runway =
        model::ExecutionLimits::runwayPages(extent, model::ExecutionLimits::defaultLanes, layout.blockPages());
    const uint32_t pageCount = (std::max(stride * layout.blockPages(), runway) + extent - 1) / extent * extent;
    for (uint32_t table = 0; table + 1 < layout.blockPages(); ++table) windowOffsets_.push_back((table + 1) * stride);
    pages_ = std::make_unique<kv::PageStorage>(backend_, governor_.allocationAdmission(), layout, pageCount, extent);
    for (uint32_t index = 0; index < pageCount / extent; ++index)
      require(static_cast<bool>(pages_->allocateExtent(index)), "could not allocate the KV extents");
    states_ = std::make_unique<model::QwenStateStorage>(backend_, governor_.allocationAdmission(),
                                                        model_.stateLayout(ops::GdnStateFormat::Float32), nullptr);
  }
  ~Harness() { std::filesystem::remove_all(root_); }

  [[nodiscard]] uint32_t vocabulary() const { return layout_.vocabularySize; }

  // A runtime of its own, measured as a start measures it (`costs`) or not,
  // under --verify-rows auto or all.
  [[nodiscard]] std::unique_ptr<model::Runtime> runtime(model::VerifyRows verifyRows = model::VerifyRows::Auto,
                                                        const std::optional<std::string> &costs = {}) {
    model::RuntimeContext context{backend_, model_, *pages_, *states_, operators_};
    context.verifyRows = verifyRows;
    context.recallStepCosts = [costs](uint32_t lanes) { return lanes == 1 ? costs : std::nullopt; };
    return std::make_unique<model::Runtime>(context);
  }

  // The requests, a lane each, prefilled in a command of their own and then
  // decoded together, a cycle a step, to `answer` tokens or a stop token.
  std::vector<Decoded> decode(model::Runtime &executor, const std::vector<Request> &requests, Rows rows,
                              uint32_t answer = kAnswer) {
    const auto lanes = static_cast<uint32_t>(requests.size());
    const auto row = [&](uint32_t lane) {
      const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, lane);
      return std::vector<float>(logits.begin(), logits.begin() + layout_.vocabularySize);
    };
    model::RuntimeInstrumentation::forceStepRows(executor, rows == Rows::Anchors ? std::optional(lanes) : std::nullopt);
    if (rows == Rows::Block)
      model::RuntimeInstrumentation::skipDraft(executor, model::ExecutionLimits::targetVerifyRows);
    std::vector<Decoded> result(lanes);
    std::vector<uint64_t> ids(lanes), positions(lanes);
    std::vector<std::vector<uint32_t>> tables(lanes);
    std::vector<bool> open(lanes, true);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      EngineRequest request;
      request.id = ids[lane] = ++id_;
      request.prompt = requests[lane].prompt;
      request.maxNewTokens = answer;
      request.flags = requests[lane].ignoreStops ? RequestIgnoreEndOfSequence : 0;
      request.thinkingBudget = requests[lane].thinking;
      if (requests[lane].constrained()) request.constraint = ConstraintMode::TokenMask;
      executor.beginColdRequest(request.modelView(), lane);
      tables[lane].resize(lanePages_);
      std::iota(tables[lane].begin(), tables[lane].end(), lane * lanePages_);
      const auto count = static_cast<uint32_t>(request.prompt.size());
      const uint32_t from = requests[lane].resume ? requests[lane].resumeAt : 0;
      if (requests[lane].resume) {
        require(!executor.beginRestore(request.id, from, requests[lane].resume, true, {}),
                "a RAM state's restore returned a read");
        executor.setDraftContextPlan(request.id, planDraftContext(from, count, {}));
      }
      BatchPlan prefill{
          .kind = WorkKind::Prefill, .items = {{request.id, count - from, from}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem item = windowed(ModelBatchItem{request.id, from, count - from, tables[lane], 1});
      item.inputTokens = std::span(requests[lane].prompt).subspan(from);
      std::vector<ModelStepResult> prefilled = executor.prefill(prefill, std::span(&item, 1));
      require(prefilled.size() == 1 && prefilled[0].failure.empty(), "a prompt's prefill failed");
      if (requests[lane].constrained()) {
        require(prefilled[0].nextDecodeStage == DecodeStage::ApplyInitialMask,
                "a constrained prompt's prefill asked for no first mask");
        const std::optional<std::string> refused = executor.provideMask(
            request.id, parityMasks({}, layout_.vocabularySize, true, requests[lane].admitsAll), {});
        require(!refused, "a draftless model refused a constrained request's first mask: " + refused.value_or(""));
        BatchPlan first{.kind = WorkKind::Decode, .items = {{request.id, 0}}, .decodeStage = DecodeStage::ApplyInitialMask};
        ModelBatchItem selection = windowed(ModelBatchItem{request.id, count, 0, tables[lane], 1});
        prefilled = executor.decode(first, std::span(&selection, 1));
        require(prefilled.size() == 1 && prefilled[0].failure.empty(), "a constrained lane's first selection failed");
      }
      positions[lane] = count;
      if (rows == Rows::Anchors) result[lane].logits.push_back(row(0));
      // A prompt whose first selection ends it has no cycle to run.
      result[lane].tokens = prefilled[0].outputTokens;
      open[lane] = !prefilled[0].finished && result[lane].tokens.empty();
    }
    while (std::ranges::find(open, true) != open.end()) {
      BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
      std::vector<ModelBatchItem> items;
      std::vector<uint32_t> running;
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        if (!open[lane]) continue;
        plan.items.push_back({ids[lane], 0});
        ModelBatchItem &item = items.emplace_back(windowed(ModelBatchItem{ids[lane], positions[lane], 0, tables[lane], 1}));
        running.push_back(lane);
        // The next page, where the cycle's rows may reach it within the
        // lane's output left.
        const auto position = static_cast<uint32_t>(positions[lane]);
        const uint32_t page = (position / kv::kPageTokens + 1) * kv::kPageTokens;
        const auto left = static_cast<uint32_t>(answer - result[lane].tokens.size());
        if (requests[lane].captures &&
            page - position <= std::min(model::ExecutionLimits::targetVerifyRows, left)) {
          require(executor.capturesInDecode(), "a draftless model captures no state in decode");
          metal::AllocationFailure refusal;
          item.stateCaptures.push_back({page, executor.reserveState(ids[lane], page, refusal)});
          require(item.stateCaptures.back().reservation != nullptr, "a reply capture's buffers were refused");
        }
      }
      std::vector<ModelStepResult> decoded;
      if (std::ranges::none_of(running, [&](uint32_t lane) { return requests[lane].constrained(); })) {
        decoded = executor.decode(plan, items);
      } else {
        // A constrained cycle waits for its masks, which the parity grammar
        // gives along each row's path.
        std::unique_ptr<ModelBatchTicket> ticket = executor.submit(plan, items, [] {});
        while (!ticket->ready()) {
          ticket->advance();
          for (const ModelMaskRequest &asked : ticket->takeMaskRequests()) {
            const auto lane = static_cast<uint32_t>(std::ranges::find(ids, asked.requestId) - ids.begin());
            const std::optional<std::string> refused = executor.provideMask(
                asked.requestId,
                parityMasks(asked.simulationTokens, layout_.vocabularySize, false, requests.at(lane).admitsAll), {});
            require(!refused, "a constrained cycle's masks were refused: " + refused.value_or(""));
          }
          if (!ticket->ready()) std::this_thread::yield();
        }
        decoded = ticket->wait();
      }
      require(decoded.size() == running.size(), "a decode step lost a lane");
      for (uint32_t index = 0; index < running.size(); ++index) {
        const ModelStepResult &step = decoded[index];
        Decoded &lane = result[running[index]];
        require(step.failure.empty(), "a decode cycle failed: " + step.failure);
        if (!step.capturedStates.empty()) {
          ++lane.captures;
          lane.captured = step.capturedStates.back();
          lane.capturedAt = items[index].stateCaptures.back().tokens;
        }
        lane.tokens.insert(lane.tokens.end(), step.outputTokens.begin(), step.outputTokens.end());
        ++lane.cycles;
        lane.proposed += step.draftedTokens;
        lane.accepted += step.acceptedDraftTokens;
        lane.mostRows = std::max(lane.mostRows, model::RuntimeInstrumentation::lastVerifyRows(executor, index));
        if (rows == Rows::Anchors) lane.logits.push_back(row(index));
        positions[running[index]] += step.outputTokens.size() - step.outputTokensWithoutKv;
        open[running[index]] = !step.finished && lane.tokens.size() < answer;
      }
    }
    for (const uint64_t id : ids) executor.end(id);
    model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
    return result;
  }

  Decoded decode(model::Runtime &executor, const Request &request, Rows rows, uint32_t answer = kAnswer) {
    return decode(executor, std::vector<Request>{request}, rows, answer).front();
  }

private:
  model::LoadedModel load() {
    std::filesystem::remove_all(root_);
    const auto bits = [](const std::string &) { return std::pair<uint32_t, uint32_t>{4, 64}; };
    test::writeSyntheticShard(root_ / "target" / "model.safetensors", seeded(test::gemma4MlxTensors(layout_, bits)));
    // Its draft absent, as a root without draft/ describes it
    // (ModelDescriptor.mm absentDraftLayout).
    model::DFlashDraftLayout draft;
    draft.hiddenSize = layout_.hiddenSize;
    draft.vocabularySize = layout_.vocabularySize;
    draft.targetLayerCount = 1;
    const model::ModelDescriptor descriptor =
        model::makeModelDescriptor("gemma4-decode-test", layout_, draft,
                                   ops::visionLayout(layout_.visionTower, layout_.hiddenSize),
                                   model::TargetSource::Safetensors, model::VisionSource::None);
    require(descriptor.valid() && descriptor.draft.absent(), "the small Gemma 4 has no draftless descriptor");
    return model::loadModel(backend_, root_, descriptor);
  }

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

  // Gemma 4 26B-A4B's attention, the geometries its kernels are compiled for
  // (two sliding layers and a full one, the window 1,024 tokens), around a
  // width, a vocabulary, a dense FFN and a MoE small enough to write.
  static model::Gemma4Layout layout() {
    model::Gemma4Layout layout;
    layout.nativeContextTokens = 4096;
    layout.layers = 3;
    layout.slidingLayers = 0b011;
    layout.hiddenSize = 256;
    layout.embeddingScale = 16.0F;
    layout.vocabularySize = 256;
    layout.intermediateSize = 128;
    layout.experts = 8;
    layout.expertsPerToken = 2;
    layout.expertIntermediateSize = 64;
    return layout;
  }

  model::Gemma4Layout layout_ = layout();
  std::filesystem::path root_;
  metal::MetalBackend backend_;
  model::LoadedModel model_;
  ops::ExecutionPlans operators_;
  MemoryGovernor governor_;
  MemoryGovernor::Scope claim_;
  std::unique_ptr<kv::PageStorage> pages_;
  std::unique_ptr<model::QwenStateStorage> states_;
  // The distance from a block's base page to each page of its window unit,
  // and the window tables of the items windowed() gave them.
  std::vector<uint32_t> windowOffsets_;
  std::deque<std::vector<std::vector<uint32_t>>> windowTables_;
  uint32_t lanePages_ = 0;
  uint64_t id_ = 0;
};

// `count` tokens that repeat nothing: no three of them in a row occur twice.
std::vector<uint32_t> novel(uint32_t count, uint32_t vocabulary, uint32_t seed) {
  std::vector<uint32_t> ids(count);
  for (uint32_t index = 0; index < count; ++index)
    ids[index] = (index * index * 7 + index * (31 + 2 * seed) + 11 * seed + 3) % vocabulary;
  return ids;
}

// `count` tokens of a phrase of `period` said over and over.
std::vector<uint32_t> repeated(uint32_t count, uint32_t period, uint32_t vocabulary, uint32_t seed) {
  const std::vector<uint32_t> phrase = novel(period, vocabulary, seed);
  std::vector<uint32_t> ids(count);
  for (uint32_t index = 0; index < count; ++index) ids[index] = phrase[index % period];
  return ids;
}

void report(const char *name, const char *rows, const Decoded &decoded) {
  std::printf("%-22s %-8s tokens=%zu cycles=%u proposed=%u accepted=%u most_rows=%u\n", name, rows,
              decoded.tokens.size(), decoded.cycles, decoded.proposed, decoded.accepted, decoded.mostRows);
}

int run(const char *metallib) {
  Harness harness(metallib);
  const uint32_t vocabulary = harness.vocabulary();
  struct Case final {
    const char *name;
    Request request;
    // Whether its prompt repeats itself.
    bool repeats;
  };
  const std::vector<Case> cases{
      {"novel short", {novel(48, vocabulary, 1)}, false},
      {"novel across the window", {novel(kWindow - 40, vocabulary, 2), true}, false},
      {"novel past the window", {novel(kWindow + 70, vocabulary, 3), true}, false},
      {"repeated phrase", {repeated(240, 12, vocabulary, 4), true}, true},
      {"repeated across window", {repeated(kWindow - 30, 23, vocabulary, 5), true}, true},
      {"repeated, stops kept", {repeated(160, 9, vocabulary, 6)}, true},
      {"thinking budget", {repeated(120, 10, vocabulary, 7), true, ThinkingBudget{5, {17, 18, 19, 20, 21}, 21}}, true},
  };
  int failures = 0;
  uint32_t ties = 0;
  float largest = 0.0F;
  const std::unique_ptr<model::Runtime> plain = harness.runtime();
  // `decoded` is the plain decode of `request`, `expected`: the same tokens,
  // but where the plain decode's own logits hold another within kNearTie of
  // the one it selected, a near tie that a step of other rows, whose kernels
  // round otherwise, breaks the other way; from there on the plain decode of
  // the tokens so far, as a prompt.
  const auto same = [&](const char *name, const char *rows, Request request, Decoded expected,
                        const Decoded &decoded) {
    report(name, rows, decoded);
    for (size_t base = 0;;) {
      const std::span<const uint32_t> rest = std::span(decoded.tokens).subspan(base);
      const size_t at = static_cast<size_t>(std::ranges::mismatch(expected.tokens, rest).in1 - expected.tokens.begin());
      if (at == expected.tokens.size() && at == rest.size()) return;
      const float gap = at < std::min(expected.tokens.size(), rest.size())
                            ? expected.logits[at][expected.tokens[at]] - expected.logits[at][rest[at]]
                            : std::numeric_limits<float>::infinity();
      // A thinking budget counts a request's own tokens: none starts anew
      // inside it.
      const bool thinks = request.thinking && base + at < request.thinking->tokens + request.thinking->end.size();
      if (!(gap <= kNearTie) || thinks) {
        std::printf("FAILED: %s, rows %s: token %zu is not the plain decode's, %g below its best\n", name, rows,
                    base + at, gap);
        ++failures;
        return;
      }
      ++ties;
      largest = std::max(largest, gap);
      request.prompt.insert(request.prompt.end(), rest.begin(), rest.begin() + at + 1);
      request.thinking.reset();
      base += at + 1;
      if (base == decoded.tokens.size()) return;
      expected = harness.decode(*plain, request, Rows::Anchors, kAnswer - static_cast<uint32_t>(base));
    }
  };

  const std::unique_ptr<model::Runtime> all = harness.runtime(model::VerifyRows::All);
  std::vector<Decoded> anchors;
  uint32_t accepted = 0;
  for (const Case &each : cases) {
    const Decoded expected = harness.decode(*plain, each.request, Rows::Anchors);
    report(each.name, "anchors", expected);
    require(expected.cycles >= expected.tokens.size() - 1 && !expected.proposed,
            "a decode of the anchors alone proposed a token");
    const Decoded chosen = harness.decode(*plain, each.request, Rows::Chosen);
    same(each.name, "chosen", each.request, expected, chosen);
    same(each.name, "all", each.request, expected, harness.decode(*all, each.request, Rows::Chosen));
    same(each.name, "block", each.request, expected, harness.decode(*plain, each.request, Rows::Block));
    if (each.repeats && !(chosen.accepted && chosen.cycles < expected.cycles)) {
      std::printf("FAILED: %s: no lookup proposal was accepted (%u cycles for %zu tokens)\n", each.name, chosen.cycles,
                  chosen.tokens.size());
      ++failures;
    }
    accepted += chosen.accepted;
    anchors.push_back(expected);
  }
  // Two lanes of one step, each as alone.
  {
    const std::vector<Decoded> pair = harness.decode(*plain, {cases[3].request, cases[1].request}, Rows::Chosen);
    same("two lanes, repeated", "chosen", cases[3].request, anchors[3], pair[0]);
    same("two lanes, novel", "chosen", cases[1].request, anchors[1], pair[1]);
  }
  // A proposal head's chains (RuntimeInstrumentation::proposeHead) on prompts
  // that do not repeat, where few lookup chains match: whether a head
  // proposes the plain decode's next tokens, a wrong second one, or none of
  // them, the lanes decode the plain decode's tokens, and the right head's
  // are accepted, past what lookup chains alone get accepted.
  for (const size_t index : {size_t{0}, size_t{2}}) {
    const Case &each = cases[index];
    const Decoded &expected = anchors[index];
    const Decoded lookups = harness.decode(*plain, each.request, Rows::Chosen);
    // The plain decode's tokens after the anchor, while the lane's tokens are
    // the plain decode's so far, with token `wrong` of them (from 0) another.
    const auto head = [&](uint32_t wrong) {
      return [&, wrong](std::span<const uint32_t> tokens, uint32_t anchor) {
        const size_t at = tokens.size() - each.request.prompt.size();
        std::vector<uint32_t> chain;
        if (at >= expected.tokens.size() || expected.tokens[at] != anchor) return chain;
        for (size_t next = at + 1; next < expected.tokens.size() && chain.size() < 3; ++next)
          chain.push_back(chain.size() == wrong ? (expected.tokens[next] + 1) % vocabulary : expected.tokens[next]);
        return chain;
      };
    };
    const std::unique_ptr<model::Runtime> headed = harness.runtime();
    model::RuntimeInstrumentation::proposeHead(*headed, head(3));
    const Decoded right = harness.decode(*headed, each.request, Rows::Chosen);
    same(each.name, "head", each.request, expected, right);
    model::RuntimeInstrumentation::proposeHead(*headed, head(1));
    const Decoded second = harness.decode(*headed, each.request, Rows::Chosen);
    same(each.name, "head 2nd", each.request, expected, second);
    model::RuntimeInstrumentation::proposeHead(*headed, head(0));
    const Decoded wrong = harness.decode(*headed, each.request, Rows::Chosen);
    same(each.name, "head bad", each.request, expected, wrong);
    if (!(right.accepted > lookups.accepted && right.cycles < lookups.cycles)) {
      std::printf("FAILED: %s: no head proposal was accepted (%u cycles, %u accepted; lookups alone %u, %u)\n",
                  each.name, right.cycles, right.accepted, lookups.cycles, lookups.accepted);
      ++failures;
    }
  }
  // A start's warmups measure a draftless lane's step costs, and its cycles
  // then take the rows those costs choose.
  {
    const std::unique_ptr<model::Runtime> measured = harness.runtime();
    static_cast<void>(measured->warmupPrefill(1));
    static_cast<void>(measured->warmupDecodeBatch(1));
    const std::vector<model::StepCosts::Point> points = model::RuntimeInstrumentation::stepPoints(*measured, 1);
    std::printf("measured step costs:");
    for (const model::StepCosts::Point &point : points)
      std::printf(" %u:%u:%.2f", point.last, point.cap, point.milliseconds);
    std::printf("\n");
    if (points.size() < 2) {
      std::printf("FAILED: a draftless start measured no step costs\n");
      ++failures;
    }
    const Decoded chosen = harness.decode(*measured, cases[3].request, Rows::Chosen);
    same("repeated phrase", "measured", cases[3].request, anchors[3], chosen);
    if (!chosen.accepted) {
      std::printf("FAILED: measured costs left no lookup proposal accepted\n");
      ++failures;
    }
  }
  // A reply captures its states in decode as a drafted model's does
  // (Runtime::capturesInDecode), a page at a time, its state being its
  // lengths, and its last, within a page of the reply's end, is the point a
  // follow-up that renders the reply back resumes from: the follow-up decodes
  // the tokens a cold decode of its whole prompt does.
  for (const bool repeats : {false, true}) {
    Request first{repeats ? repeated(200, 11, vocabulary, 8) : novel(200, vocabulary, 9)};
    first.ignoreStops = true;
    first.captures = true;
    const Decoded reply = harness.decode(*plain, first, repeats ? Rows::Chosen : Rows::Anchors);
    const auto end = static_cast<uint32_t>(first.prompt.size() + reply.tokens.size() - 1);
    report(repeats ? "reply, repeated" : "reply, novel", "captures", reply);
    if (!reply.captured || reply.captures < 2 || reply.capturedAt <= first.prompt.size() ||
        reply.capturedAt > end || end - reply.capturedAt >= kv::kPageTokens) {
      std::printf("FAILED: a draftless reply of %zu tokens captured %u states, the last at %u of %u\n",
                  reply.tokens.size(), reply.captures, reply.capturedAt, end);
      ++failures;
      continue;
    }
    Request next{first.prompt};
    next.prompt.insert(next.prompt.end(), reply.tokens.begin(), reply.tokens.end());
    const std::vector<uint32_t> turn = novel(24, vocabulary, 10);
    next.prompt.insert(next.prompt.end(), turn.begin(), turn.end());
    next.ignoreStops = true;
    Request resumed = next;
    resumed.resume = reply.captured;
    resumed.resumeAt = reply.capturedAt;
    // In one-row steps: the K/V of the reply its decode wrote rounds
    // otherwise than a prefill's, and steps of more rows round otherwise
    // again; together they part from a cold decode by 3.36 at a token
    // (beyond kNearTie), each alone within it (M3 Pro).
    const Decoded followed = harness.decode(*plain, resumed, Rows::Anchors);
    same(repeats ? "follow-up, repeated" : "follow-up, novel", "resumed", next,
         harness.decode(*plain, next, Rows::Anchors), followed);
  }
  // A constrained request takes only the tokens its grammar admits (a
  // parity grammar, parityMasks), whatever rows its cycles take: its anchors
  // alone, the rows they choose, with lookup chains the masks walk along
  // their paths, and a forced verify block a lane; and beside it an
  // unconstrained lane decodes as alone.
  const auto alternates = [&](const char *name, const char *rows, const Decoded &decoded) {
    report(name, rows, decoded);
    bool valid = decoded.tokens.size() > 1 && decoded.tokens[0] % 2 == 0;
    for (size_t at = 1; valid && at < decoded.tokens.size(); ++at)
      valid = decoded.tokens[at] % 2 != decoded.tokens[at - 1] % 2;
    if (!valid) {
      std::printf("FAILED: %s, rows %s: a constrained request took a token its grammar refuses\n", name, rows);
      ++failures;
    }
  };
  for (const size_t index : {size_t{0}, size_t{3}}) {
    Request constrained = cases[index].request;
    constrained.parity = true;
    alternates(cases[index].name, "parity anchors", harness.decode(*plain, constrained, Rows::Anchors));
    alternates(cases[index].name, "parity chosen", harness.decode(*plain, constrained, Rows::Chosen));
    alternates(cases[index].name, "parity block", harness.decode(*plain, constrained, Rows::Block));
  }
  // A grammar that admits every token changes no token: its masks keep the
  // lookup chains' rows the plain decode's own selections take.
  for (const size_t index : {size_t{1}, size_t{3}}) {
    Request free = cases[index].request;
    free.admitsAll = true;
    const Decoded decoded = harness.decode(*plain, free, Rows::Chosen);
    accepted += decoded.accepted;
    same(cases[index].name, "masked chosen", cases[index].request, anchors[index], decoded);
    if (cases[index].repeats && !decoded.accepted) {
      std::printf("FAILED: %s: a masked lane accepted no lookup row\n", cases[index].name);
      ++failures;
    }
  }
  {
    Request constrained = cases[3].request;
    constrained.parity = true;
    const std::vector<Decoded> pair = harness.decode(*plain, {constrained, cases[1].request}, Rows::Chosen);
    alternates("two lanes, parity", "chosen", pair[0]);
    same("beside a constrained lane", "chosen", cases[1].request, anchors[1], pair[1]);
  }
  std::printf("gemma4-decode: %d failures, %u lookup tokens accepted, %u near ties (the largest %g)\n", failures,
              accepted, ties, largest);
  return failures ? 1 : 0;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 2) {
        std::cerr << "usage: gemma4-decode METALLIB\n";
        return 2;
      }
      return run(argv[1]);
    } catch (const std::exception &error) {
      std::cerr << "gemma4-decode: " << error.what() << '\n';
      return 1;
    }
  }
}
