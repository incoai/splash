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
//   back resumes within a page of its end and decodes as a cold prompt does;
//   so does one that renders back only its start, from an earlier state.
// - A constrained request (a parity grammar) takes only tokens its grammar
//   admits, whatever rows its cycles take, beside an unconstrained lane.
// - Under an output keep-list (--output-keep-list, runOutputKeep) the head
//   holds the listed tokens' rows alone: a list of the tokens a decode writes
//   decodes them, a token off it is never written and the decode goes on,
//   and a malformed list or one without a stop token is refused.
//   Neither list moves the persistent cache's namespace, and a restore point
//   written under the full head restores under the list, and the reverse.
// - A prompt's last row, which its chunk's last layer computes alone, has
//   the logits of the row computed with every row of its chunk, under the
//   vocabulary's head and under an output keep-list's (runLastRows).
// - Served routing (--experts-per-token, --expert-weight-scale, runExperts) on
//   a 32-expert, 8-a-token sibling: the model's own count decodes bit for bit
//   as its routing, 4 raw and 4 mass decode apart, 12 and 16 run, and each
//   prints the routed experts' share of a decode cycle's GPU time.
// - Organs (--organs, --organs-observe, runOrgans): the kernel against the reference math, and decodes with
//   observing organs bit for bit as without; token gates (E_vocab) fire at their token's rows alone.
//
// - ec_dump (runDump): a whole dump and a hidden-only dump of listed positions agree row for row and leave the
//   decode as it was; hidden-only rows take the final norm alone, whatever organs run.
//
//   gemma4-decode METALLIB [mtp|keep|rows|experts|organs|dump|digest]

#include "TestCheckpoint.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/RuntimeResources.hpp"
#include "engine/Types.hpp"
#include "metal/BackendInstrumentation.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/KvExtent.h"
#include "model/DFlashDraft.hpp"
#include "model/Gemma4Mtp.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "ops/AneFfn.hpp"
#include "ops/AneAttention.hpp"
#include "ops/CpuPrefill.hpp"
#include "ops/Organ.hpp"
#include "ops/PageStorage.hpp"
#include "ops/PagedAttention.hpp"

#import <Foundation/Foundation.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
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
// [-1/2, 1/2], and every norm's and scale's multiplier 1. A module of other
// bits (`bits` of its name) spans the same range: c / (4 (2^b - 1)) - 1/8.
using Bits = std::function<std::pair<uint32_t, uint32_t>(const std::string &)>;
std::pair<uint32_t, uint32_t> fourBits(const std::string &) { return {4, 64}; }
std::vector<test::SyntheticTensor> seeded(std::vector<test::SyntheticTensor> tensors, const Bits &bits = fourBits) {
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
    const std::string module = tensor.name.substr(0, tensor.name.rfind('.'));
    const float fixed = tensor.name.ends_with(".scales")
                            ? 0.25F / static_cast<float>((1U << bits(module).first) - 1U)
                            : tensor.name.ends_with(".biases") ? -0.125F : 1.0F;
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
  // Every state it sealed, by its tokens.
  std::vector<std::pair<uint32_t, std::shared_ptr<const CompositeState>>> states;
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
  // An ec_dump request's shard (RequestMtpDump) and its hidden-only positions.
  std::filesystem::path dump{};
  std::vector<uint32_t> dumpPositions{};
  SamplingParameters sampling{};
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
  // With a drafter's tensors (model-mtp.safetensors beside the target's),
  // loaded 4-bit or as stored.
  // Of `target`, served with `experts` routed experts a token and `mass`
  // (model::servedExperts, as serve-native's --experts-per-token and
  // --expert-weight-scale).
  explicit Harness(const char *metallib, std::vector<test::SyntheticTensor> drafter = {}, bool bfloat16 = false,
                   const std::string &name = "", std::filesystem::path keepList = {},
                   std::filesystem::path outputKeepList = {}, const model::Gemma4Layout &target = Harness::layout(),
                   uint32_t experts = 0, bool mass = false, Bits bits = fourBits,
                   std::vector<std::filesystem::path> organs = {}, std::vector<std::filesystem::path> observed = {},
                   kv::Format format = kv::Format::BFloat16, uint32_t laneTokens = kLaneTokens)
      : bits_(std::move(bits)), organs_(std::move(organs)), observed_(std::move(observed)), drafter_(std::move(drafter)), bfloat16_(bfloat16), keepList_(std::move(keepList)),
        outputKeepList_(std::move(outputKeepList)), experts_(experts), mass_(mass), layout_(target),
        root_(std::filesystem::temp_directory_path() /
              ("gemma4-decode-test-" + std::to_string(getpid()) + name)),
        backend_(metallib), model_(load()), operators_(backend_.capabilities(), ops::Int8Activations::Off),
        governor_(backend_, backend_.capabilities().recommendedMaxWorkingSetBytes, 1, 1, queryHostMemory, 0),
        claim_(governor_, governor_.ledger().open({.cls = ClaimClass::Floor})) {
    const kv::Layout layout = model_.targetKvLayout(format);
    const uint32_t extent = layout.maximumExtentPages();
    lanePages_ = laneTokens / kv::kPageTokens;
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
  [[nodiscard]] const model::Gemma4Layout &layoutOf() const { return layout_; }
  [[nodiscard]] const model::LoadedModel &model() const { return model_; }
  [[nodiscard]] metal::MetalBackend &backend() { return backend_; }
  [[nodiscard]] const ops::ExecutionPlans &operators() const { return operators_; }
  [[nodiscard]] const kv::PageStorage &pages() const { return *pages_; }
  [[nodiscard]] uint32_t lanePages() const { return lanePages_; }
  // Lane 0's block `block` as a tier slot holds it (kv::PageStorage::blockSpans): what a restore point keeps of it.
  [[nodiscard]] std::vector<std::span<std::byte>> blockBytes(uint32_t block) const {
    std::vector<uint32_t> pages{block};
    for (const uint32_t offset : windowOffsets_) pages.push_back(block + offset);
    return pages_->blockSpans(pages);
  }
  // The persistent cache's namespace of its model, as a start names it (RuntimeResources::create).
  [[nodiscard]] std::string cacheNamespace(kv::Format format = kv::Format::BFloat16) const {
    return engine::persistentCacheNamespace(
        engine::makeRuntimeCacheIdentity(model_.cacheFingerprintSha256, model_.targetManifestFingerprint(), "build",
                                         model_.targetKvLayout(format), model_.descriptor.ropeScaling),
        model_.stateLayout(ops::GdnStateFormat::Float32));
  }
  // The value of the target's token table at (token, column): its 4-bit code
  // times the seeded scale 1/60 plus the bias -1/8, each a bf16.
  [[nodiscard]] double embedding(uint32_t token, uint32_t column) const {
    const uint64_t word = (uint64_t{token} * layout_.hiddenSize + column) / 8;
    uint32_t bits = 0;
    std::memcpy(&bits, embeddingCodes_.data() + word * 4, 4);
    const auto bf16 = [](float value) {
      return static_cast<double>(std::bit_cast<float>(std::bit_cast<uint32_t>(value) & 0xffff0000U));
    };
    return static_cast<double>(bits >> (4 * (column % 8)) & 15U) * bf16(1.0F / 60.0F) + bf16(-0.125F);
  }
  // Lane 0's page of `layer` that holds position `position`: its base page,
  // or its window unit's page.
  [[nodiscard]] uint32_t lanePage(uint32_t layer, uint64_t position) const {
    const uint32_t base = static_cast<uint32_t>(position / kv::kPageTokens);
    const uint32_t block = pages_->layout().blockPage(layer);
    return block ? base + windowOffsets_.at(block - 1) : base;
  }

  // A runtime of its own, measured as a start measures it (`costs`) or not,
  // under --verify-rows auto or all.
  [[nodiscard]] std::unique_ptr<model::Runtime> runtime(model::VerifyRows verifyRows = model::VerifyRows::Auto,
                                                        const std::optional<std::string> &costs = {},
                                                        double cpuPrefillShare = 0.0, bool aneAttention = false) {
    model::RuntimeContext context{backend_, model_, *pages_, *states_, operators_};
    context.verifyRows = verifyRows;
    context.cpuPrefillShare = cpuPrefillShare;
    context.aneAttention = aneAttention;
    context.recallStepCosts = [costs](uint32_t lanes) { return lanes == 1 ? costs : std::nullopt; };
    return std::make_unique<model::Runtime>(context);
  }

  // The requests, a lane each, prefilled in a command of their own and then
  // decoded together, a cycle a step, to `answer` tokens or a stop token.
  // `atEnd` sees each lane's request, the K/V rows its pages hold and its
  // tokens before it ends.
  std::vector<Decoded> decode(model::Runtime &executor, const std::vector<Request> &requests, Rows rows,
                              uint32_t answer = kAnswer,
                              const std::function<void(uint64_t, uint64_t, const Decoded &)> &atEnd = {}) {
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
      request.sampling = requests[lane].sampling;
      if (requests[lane].constrained()) request.constraint = ConstraintMode::TokenMask;
      if (!requests[lane].dump.empty()) {
        request.flags |= RequestMtpDump;
        request.mtpDumpPath = requests[lane].dump;
        request.mtpDumpPositions = requests[lane].dumpPositions;
      }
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
          lane.states.emplace_back(lane.capturedAt, lane.captured);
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
    for (uint32_t lane = 0; atEnd && lane < lanes; ++lane) atEnd(ids[lane], positions[lane], result[lane]);
    for (const uint64_t id : ids) executor.end(id);
    model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
    return result;
  }

  Decoded decode(model::Runtime &executor, const Request &request, Rows rows, uint32_t answer = kAnswer) {
    return decode(executor, std::vector<Request>{request}, rows, answer).front();
  }

  // The logits of a cold prompt's last row, the prompt prefilled in one
  // command or, `split`, in two, the second its last token alone: a chunk of
  // a row a sequence, whose every row the last layer computes
  // (QwenTarget::planOutputRows).
  std::vector<float> promptLogits(model::Runtime &executor, const std::vector<uint32_t> &prompt, bool split) {
    EngineRequest request;
    request.id = ++id_;
    request.prompt = prompt;
    request.maxNewTokens = 1;
    request.flags = RequestIgnoreEndOfSequence;
    executor.beginColdRequest(request.modelView(), 0);
    std::vector<uint32_t> table(lanePages_);
    std::iota(table.begin(), table.end(), 0);
    const auto count = static_cast<uint32_t>(prompt.size());
    for (uint32_t from = 0, rows = split ? count - 1 : count; from < count; from += rows, rows = count - from) {
      BatchPlan prefill{
          .kind = WorkKind::Prefill, .items = {{request.id, rows, from}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem item = windowed(ModelBatchItem{request.id, from, rows, table, 1});
      item.inputTokens = std::span(prompt).subspan(from, rows);
      const std::vector<ModelStepResult> prefilled = executor.prefill(prefill, std::span(&item, 1));
      require(prefilled.size() == 1 && prefilled[0].failure.empty(), "a prompt's prefill failed");
    }
    const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, 0);
    std::vector<float> row(logits.begin(), logits.begin() + layout_.vocabularySize);
    executor.end(request.id);
    return row;
  }

  // The logits of the prompts' last rows, a lane each, prefilled in `commands`, each of the lanes' next rows it names,
  // from each prompt's start or, of lane 0, from `resume` at the tokens it holds, whose K/V its pages keep. With
  // `captured`, the state at the end of lane 0's first command.
  using Commands = std::vector<std::vector<std::pair<uint32_t, uint32_t>>>;
  struct Kept final {
    uint32_t tokens;
    std::shared_ptr<const CompositeState> state;
  };
  std::vector<std::vector<float>> commandLogits(model::Runtime &executor,
                                                const std::vector<std::vector<uint32_t>> &prompts,
                                                const Commands &commands, const Kept &resume = {},
                                                Kept *captured = nullptr) {
    std::vector<uint64_t> ids(prompts.size());
    std::vector<uint32_t> positions(prompts.size());
    std::vector<std::vector<uint32_t>> tables(prompts.size());
    std::vector<std::vector<float>> rows(prompts.size());
    for (uint32_t lane = 0; lane < prompts.size(); ++lane) {
      EngineRequest request;
      request.id = ids[lane] = ++id_;
      request.prompt = prompts[lane];
      request.maxNewTokens = 1;
      request.flags = RequestIgnoreEndOfSequence;
      executor.beginColdRequest(request.modelView(), lane);
      tables[lane].resize(lanePages_);
      std::iota(tables[lane].begin(), tables[lane].end(), lane * lanePages_);
      if (lane || !resume.state) continue;
      positions[0] = resume.tokens;
      require(!executor.beginRestore(ids[0], resume.tokens, resume.state, true, {}), "a RAM restore returned a read");
      executor.setDraftContextPlan(ids[0], planDraftContext(resume.tokens, uint32_t(prompts[0].size()), {}));
    }
    for (const auto &command : commands) {
      BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
      std::vector<ModelBatchItem> items;
      for (const auto &[lane, count] : command) {
        plan.items.push_back({ids[lane], count, positions[lane]});
        items.push_back(windowed(ModelBatchItem{ids[lane], positions[lane], count, tables[lane], 1}));
        items.back().inputTokens = std::span(prompts[lane]).subspan(positions[lane], count);
        positions[lane] += count;
      }
      const bool captures = captured && !captured->state && command.front().first == 0;
      if (captures) {
        metal::AllocationFailure refusal;
        items.front().stateCaptures.push_back({positions[0], executor.reserveState(ids[0], positions[0], refusal)});
        require(items.front().stateCaptures.back().reservation != nullptr, "a state's buffers were refused");
      }
      const std::vector<ModelStepResult> prefilled = executor.prefill(plan, items);
      for (uint32_t index = 0; index < command.size(); ++index) {
        require(prefilled.at(index).failure.empty(), "a chunk's prefill failed: " + prefilled[index].failure);
        const uint32_t lane = command[index].first;
        if (positions[lane] != prompts[lane].size()) continue;
        const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, index);
        rows[lane].assign(logits.begin(), logits.begin() + layout_.vocabularySize);
      }
      if (captures) *captured = {positions[0], prefilled.front().capturedStates.at(0)};
    }
    for (const uint64_t id : ids) executor.end(id);
    return rows;
  }

  // The logits of two cold prompts' last rows, a lane each, prefilled in one command of both.
  std::array<std::vector<float>, 2> pairLogits(model::Runtime &executor,
                                               const std::array<std::vector<uint32_t>, 2> &prompts) {
    BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
    std::array<std::vector<uint32_t>, 2> tables;
    std::vector<ModelBatchItem> items;
    for (uint32_t lane = 0; lane < 2; ++lane) {
      EngineRequest request;
      request.id = ++id_;
      request.prompt = prompts[lane];
      request.maxNewTokens = 1;
      request.flags = RequestIgnoreEndOfSequence;
      executor.beginColdRequest(request.modelView(), lane);
      tables[lane].resize(lanePages_);
      std::iota(tables[lane].begin(), tables[lane].end(), lane * lanePages_);
      const auto count = static_cast<uint32_t>(prompts[lane].size());
      plan.items.push_back({request.id, count, 0});
      items.push_back(windowed(ModelBatchItem{request.id, 0, count, tables[lane], 1}));
      items.back().inputTokens = prompts[lane];
    }
    const std::vector<ModelStepResult> prefilled = executor.prefill(plan, items);
    std::array<std::vector<float>, 2> rows;
    for (uint32_t lane = 0; lane < 2; ++lane) {
      require(prefilled.at(lane).failure.empty(), "a prompt's prefill beside another's failed");
      const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, lane);
      rows[lane].assign(logits.begin(), logits.begin() + layout_.vocabularySize);
      executor.end(items[lane].requestId);
    }
    return rows;
  }

private:
  model::LoadedModel load() {
    std::filesystem::remove_all(root_);
    std::vector<test::SyntheticTensor> tensors = seeded(test::gemma4MlxTensors(layout_, bits_), bits_);
    for (const test::SyntheticTensor &tensor : tensors)
      if (tensor.name == "language_model.model.embed_tokens.weight") embeddingCodes_ = tensor.data;
    // A drafter's shard holds the drafter's tensors in place of the target's unread ones.
    if (!drafter_.empty())
      std::erase_if(tensors, [](const test::SyntheticTensor &tensor) {
        return tensor.name.starts_with("language_model.mtp.");
      });
    test::writeSyntheticShard(root_ / "target" / "model.safetensors", tensors);
    if (!drafter_.empty()) test::writeSyntheticShard(root_ / "target" / "model-mtp.safetensors", drafter_);
    // Its draft absent, as a root without draft/ describes it
    // (ModelDescriptor.mm absentDraftLayout).
    model::DFlashDraftLayout draft;
    draft.hiddenSize = layout_.hiddenSize;
    draft.vocabularySize = layout_.vocabularySize;
    draft.targetLayerCount = 1;
    const model::ModelDescriptor descriptor = model::servedExperts(
        model::makeModelDescriptor("gemma4-decode-test", layout_, draft,
                                   ops::visionLayout(layout_.visionTower, layout_.hiddenSize),
                                   model::TargetSource::Safetensors, model::VisionSource::None),
        experts_, mass_);
    require(descriptor.valid() && descriptor.draft.absent(), "the small Gemma 4 has no draftless descriptor");
    return model::loadModel(backend_, root_, descriptor,
                            {.mtpBfloat16 = bfloat16_,
                             .mtpKeepList = keepList_,
                             .outputKeepList = outputKeepList_,
                             .organs = organs_,
                             .observedOrgans = observed_});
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

public:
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

private:
  // Declared first: load() reads it in the constructor's initializers.
  Bits bits_;
  std::vector<std::filesystem::path> organs_, observed_;
  std::vector<test::SyntheticTensor> drafter_;
  bool bfloat16_ = false;
  std::filesystem::path keepList_, outputKeepList_;
  uint32_t experts_ = 0;
  bool mass_ = false;
  // The target's token table's 4-bit codes (seeded), eight a U32.
  std::vector<uint8_t> embeddingCodes_;
  model::Gemma4Layout layout_;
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

// ---------------------------------------------------------------- MTP drafter
// A synthetic drafter of 64 wide with an FFN of 128 over the small Gemma's
// attention, its tensors BF16. Its projections' values lie on a 4-bit grid
// whose every group of 64 holds its ends (-1/8 + c/64, c 0 and 15 among
// them), which af4g64 holds exactly: its 4-bit load computes what the BF16
// one does.
constexpr uint32_t kDrafterHidden = 64, kDrafterIntermediate = 128;

struct DrafterTensor final {
  std::vector<uint64_t> shape;
  std::vector<double> values;
};
using Drafter = std::map<std::string, DrafterTensor>;

std::string drafterName(const std::string &name) { return "language_model.mtp." + name; }
std::string drafterLayer(uint32_t layer, const std::string &name) {
  return drafterName("model.layers." + std::to_string(layer) + "." + name);
}

// Its projections on the grid (`grid`) or as `value` gives each (row,
// column); its norms each `norm`, its layer scalars `scalar`.
Drafter drafter(const model::Gemma4Layout &target, uint32_t seed,
                const std::function<std::optional<double>(const std::string &, uint64_t, uint64_t)> &value,
                double scalar) {
  uint64_t state = seed;
  const auto next = [&] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(state >> 33);
  };
  Drafter result;
  const auto projection = [&](const std::string &name, uint64_t rows, uint64_t columns) {
    DrafterTensor &tensor = result[name + ".weight"];
    tensor.shape = {rows, columns};
    for (uint64_t row = 0; row < rows; ++row)
      for (uint64_t column = 0; column < columns; ++column) {
        const uint32_t code = column % 64 == 0 ? 0 : column % 64 == 1 ? 15 : next() % 16;
        tensor.values.push_back(value(name, row, column).value_or(-0.125 + code / 64.0));
      }
  };
  const auto norm = [&](const std::string &name, uint64_t width) {
    DrafterTensor &tensor = result[name];
    tensor.shape = {width};
    for (uint64_t index = 0; index < width; ++index)
      tensor.values.push_back(value(name, 0, index).value_or(0.5 + (next() % 16) / 16.0));
  };
  const uint32_t hidden = kDrafterHidden;
  projection(drafterName("pre_projection"), hidden, 2 * uint64_t{target.hiddenSize});
  for (uint32_t layer = 0; layer < model::kGemma4MtpLayers; ++layer) {
    const auto attention = target.attentionGeometry(model::gemma4MtpFullLayer(layer) ? target.layers - 1 : 0);
    norm(drafterLayer(layer, "input_layernorm.weight"), hidden);
    projection(drafterLayer(layer, "self_attn.q_proj"), attention.queryWidth(), hidden);
    norm(drafterLayer(layer, "self_attn.q_norm.weight"), attention.headDimension);
    projection(drafterLayer(layer, "self_attn.o_proj"), hidden, attention.queryWidth());
    norm(drafterLayer(layer, "post_attention_layernorm.weight"), hidden);
    norm(drafterLayer(layer, "pre_feedforward_layernorm.weight"), hidden);
    projection(drafterLayer(layer, "mlp.gate_proj"), kDrafterIntermediate, hidden);
    projection(drafterLayer(layer, "mlp.up_proj"), kDrafterIntermediate, hidden);
    projection(drafterLayer(layer, "mlp.down_proj"), hidden, kDrafterIntermediate);
    norm(drafterLayer(layer, "post_feedforward_layernorm.weight"), hidden);
    result[drafterLayer(layer, "layer_scalar")] = {{1}, {scalar}};
  }
  norm(drafterName("model.norm.weight"), hidden);
  projection(drafterName("model.embed_tokens"), target.vocabularySize, hidden);
  projection(drafterName("post_projection"), target.hiddenSize, hidden);
  return result;
}

uint16_t bf16Bits(double value) {
  return static_cast<uint16_t>(std::bit_cast<uint32_t>(static_cast<float>(value)) >> 16);
}
double bf16(double value) {
  return static_cast<double>(std::bit_cast<float>(uint32_t{bf16Bits(value)} << 16));
}

std::vector<test::SyntheticTensor> tensors(const Drafter &drafter) {
  std::vector<test::SyntheticTensor> result;
  for (const auto &[name, tensor] : drafter) {
    test::SyntheticTensor &out = result.emplace_back(test::SyntheticTensor{name, "BF16", tensor.shape});
    for (const double value : tensor.values) {
      if (bf16(value) != value) throw std::logic_error("a drafter value is no bf16: " + name);
      const uint16_t bits = bf16Bits(value);
      out.data.insert(out.data.end(), {static_cast<uint8_t>(bits), static_cast<uint8_t>(bits >> 8)});
    }
  }
  return result;
}

// The drafter's steps in fp64, each step's token the GPU's (`tokens`, from
// `token`): each step's logits. Not `exact`, it rounds to bf16 the rows the
// kernels store as bf16 between them.
std::vector<std::vector<double>> referenceChain(const Harness &harness, const Drafter &d, uint32_t token,
                                                std::vector<double> hidden, uint64_t position,
                                                std::span<const uint32_t> tokens, bool exact) {
  const model::Gemma4Layout &target = harness.layoutOf();
  const auto values = [&](const std::string &name) -> const std::vector<double> & { return d.at(name).values; };
  const auto multiply = [&](const std::string &name, const std::vector<double> &input) {
    const DrafterTensor &w = d.at(name + ".weight");
    std::vector<double> out(w.shape[0], 0.0);
    for (uint64_t row = 0; row < w.shape[0]; ++row)
      for (uint64_t column = 0; column < w.shape[1]; ++column) out[row] += w.values[row * w.shape[1] + column] * input[column];
    return out;
  };
  const auto rms = [](std::span<const double> x, std::span<const double> w) {
    double sum = 0.0;
    for (const double value : x) sum += value * value;
    const double inverse = 1.0 / std::sqrt(sum / x.size() + 1e-6);
    std::vector<double> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inverse * (w.empty() ? 1.0 : w[i]);
    return out;
  };
  const auto gelu = [](double x) { return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x))); };
  const auto stored = [exact](std::vector<double> x) {
    if (exact) return x;
    for (double &value : x) value = bf16(value);
    return x;
  };
  // The target's last layer of each type, whose K/V the drafter attends.
  const uint32_t fullLayer = target.layers - 1, slidingLayer = target.layers - 2;
  std::vector<std::vector<double>> logits;
  for (size_t step = 0; step < tokens.size(); ++step) {
    std::vector<double> input(2 * target.hiddenSize);
    for (uint32_t column = 0; column < target.hiddenSize; ++column) {
      input[column] = bf16(harness.embedding(token, column) * target.embeddingScale);
      input[target.hiddenSize + column] = hidden[column];
    }
    std::vector<double> x = stored(multiply(drafterName("pre_projection"), input));
    for (uint32_t index = 0; index < model::kGemma4MtpLayers; ++index) {
      const bool full = model::gemma4MtpFullLayer(index);
      const uint32_t layer = full ? fullLayer : slidingLayer;
      const auto g = target.attentionGeometry(layer);
      const std::vector<double> q = stored(multiply(drafterLayer(index, "self_attn.q_proj"),
                                                    stored(rms(x, values(drafterLayer(index, "input_layernorm.weight"))))));
      std::vector<double> attention(g.queryWidth(), 0.0);
      const uint64_t first = full ? 0 : position - std::min<uint64_t>(position, 1023);
      for (uint32_t head = 0; head < g.queryHeads; ++head) {
        std::vector<double> qh = rms(std::span(q).subspan(head * g.headDimension, g.headDimension),
                                     values(drafterLayer(index, "self_attn.q_norm.weight")));
        const uint32_t half = g.headDimension / 2;
        for (uint32_t pair = 0; pair < g.rotatedPairs; ++pair) {
          const double angle =
              position * static_cast<double>(std::pow(g.rotaryTheta, -static_cast<float>(pair) / g.rotaryPairs));
          const double a = qh[pair], b = qh[pair + half];
          qh[pair] = a * std::cos(angle) - b * std::sin(angle);
          qh[pair + half] = b * std::cos(angle) + a * std::sin(angle);
        }
        qh = stored(qh);
        const uint32_t kvHead = head / (g.queryHeads / g.kvHeads);
        std::vector<double> scores;
        std::vector<std::vector<double>> rows;
        for (uint64_t p = first; p <= position; ++p) {
          const auto spans = harness.pages().layerSpans(harness.lanePage(layer, p), layer);
          const auto *keys = reinterpret_cast<const uint16_t *>(spans[SPLASH_KV_KEYS].data());
          const auto *vals = reinterpret_cast<const uint16_t *>(spans[SPLASH_KV_VALUES].data());
          const uint32_t slot = static_cast<uint32_t>(p % kv::kPageTokens);
          // A packed full layer's heads follow its place's (kv::Layout::packedBase).
          const uint32_t viewHead = kvHead + harness.pages().layout().place(layer) * g.kvHeads;
          const uint64_t slab = full ? splash_kv_view_slab(0, target.attentionKvHeads, target.attentionHeadDimension,
                                                           viewHead, g.headDimension)
                                     : 0;
          const uint32_t pageHead = full ? 0 : kvHead;
          double score = 0.0;
          std::vector<double> v(g.headDimension);
          for (uint32_t dim = 0; dim < g.headDimension; ++dim) {
            const auto widen = [](uint16_t bits) { return static_cast<double>(std::bit_cast<float>(uint32_t{bits} << 16)); };
            score += qh[dim] * widen(keys[slab + splash_kv_key_element(pageHead, slot, dim, g.headDimension)]);
            v[dim] = widen(vals[slab + splash_kv_value_element(pageHead, slot, dim, g.headDimension)]);
          }
          scores.push_back(score);
          rows.push_back(std::move(v));
        }
        const double most = *std::ranges::max_element(scores);
        double total = 0.0;
        for (double &score : scores) total += (score = std::exp(score - most));
        for (size_t r = 0; r < rows.size(); ++r)
          for (uint32_t dim = 0; dim < g.headDimension; ++dim)
            attention[head * g.headDimension + dim] += scores[r] / total * rows[r][dim];
      }
      const std::vector<double> o = stored(multiply(drafterLayer(index, "self_attn.o_proj"), stored(attention)));
      const std::vector<double> normedO = rms(o, values(drafterLayer(index, "post_attention_layernorm.weight")));
      for (uint32_t i = 0; i < x.size(); ++i) x[i] += normedO[i];
      const std::vector<double> dense = stored(rms(x, values(drafterLayer(index, "pre_feedforward_layernorm.weight"))));
      x = stored(x);
      const std::vector<double> gate = stored(multiply(drafterLayer(index, "mlp.gate_proj"), dense));
      std::vector<double> up = stored(multiply(drafterLayer(index, "mlp.up_proj"), dense));
      for (size_t i = 0; i < up.size(); ++i) up[i] *= gelu(gate[i]);
      const std::vector<double> ffn = rms(stored(multiply(drafterLayer(index, "mlp.down_proj"), stored(up))),
                                          values(drafterLayer(index, "post_feedforward_layernorm.weight")));
      const double scalar = values(drafterLayer(index, "layer_scalar"))[0];
      for (uint32_t i = 0; i < x.size(); ++i) x[i] = (x[i] + ffn[i]) * scalar;
      x = stored(x);
    }
    const std::vector<double> normed = stored(rms(x, values(drafterName("model.norm.weight"))));
    logits.push_back(multiply(drafterName("model.embed_tokens"), normed));
    hidden = stored(multiply(drafterName("post_projection"), normed));
    token = tokens[step];
  }
  return logits;
}

int runMtp(const char *metallib) {
  int failures = 0;
  const auto fail = [&](const std::string &message) {
    std::printf("FAILED: MTP %s\n", message.c_str());
    ++failures;
  };
  Harness base(metallib, {}, false, "-base");
  const model::Gemma4Layout target = base.layoutOf();
  const uint32_t vocabulary = base.vocabulary();
  // Loader: the target's unread language_model.mtp.* tensors are no drafter.
  if (std::get<model::Gemma4Weights>(base.model().target).mtp || base.model().descriptor.targetDrafter)
    fail("drafter loaded from no drafter's tensors");

  // Numerics: the GPU chain of a seeded drafter at the end of a decode past
  // the window against referenceChain, each step's token the reference's best
  // or within its near ties, the last step's logits within a tolerance, in
  // both forms of its projections.
  // Its query norms small, so that its scores stay near those of a trained
  // model's (a few units), where a bf16 query moves no probability by much.
  const Drafter seededDrafter = drafter(
      target, 77,
      [](const std::string &name, uint64_t, uint64_t column) -> std::optional<double> {
        if (name.ends_with("q_norm.weight")) return 0.0625 + (column % 8) / 128.0;
        return std::nullopt;
      },
      0.5);
  std::vector<std::string> namespaces;
  for (const bool bfloat16 : {true, false}) {
    Harness harness(metallib, tensors(seededDrafter), bfloat16, bfloat16 ? "-mtp-bf16" : "-mtp-4bit");
    const auto &gemma = std::get<model::Gemma4Weights>(harness.model().target);
    if (!gemma.mtp || gemma.mtp->hiddenSize != kDrafterHidden || gemma.mtp->depth != 4 ||
        !harness.model().descriptor.targetDrafter || !harness.model().descriptor.draft.absent()) {
      fail("drafter not loaded");
      continue;
    }
    const std::unique_ptr<model::Runtime> runtime = harness.runtime();
    model::QwenTargetGeometry geometry = model::qwenTargetGeometry(gemma, {});
    geometry.kvLayout = harness.pages().layout();
    const model::Gemma4MtpChain chain(harness.backend(), *gemma.mtp, geometry, harness.operators());
    const auto check = [&](uint64_t id, uint64_t position, const Decoded &) {
      std::vector<uint16_t> hidden(target.hiddenSize);
      std::vector<double> hiddenValues(target.hiddenSize);
      for (uint32_t i = 0; i < target.hiddenSize; ++i) {
        hiddenValues[i] = bf16(std::sin(0.37 * i + 1.0) * 1.5);
        hidden[i] = bf16Bits(hiddenValues[i]);
      }
      const std::vector<metal::MetalBuffer> tables = model::RuntimeInstrumentation::lanePageTables(*runtime, id);
      const uint32_t token = 11;
      const auto draft = [&](const model::Gemma4MtpChain &chain) {
        metal::CommandGraph graph;
        chain.add(graph, gemma.tokenEmbedding, geometry.embeddingScale, harness.pages().layers(),
                  {.token = token,
                   .hidden = hidden,
                   .chunk = ops::PagedAttention::chunkParams(position - 1, 1, kv::kPageTokens, harness.lanePages()),
                   .pageTables = tables});
        static_cast<void>(harness.backend().submitCommandAsync(graph.command()).wait());
        return chain.tokens();
      };
      // The GPU time of a pass of these small dimensions, its dispatches and
      // attention without its projections' weights: 20 chains in a command,
      // the median of 5.
      {
        metal::CommandGraph graph;
        for (uint32_t copy = 0; copy < 20; ++copy)
          chain.add(graph, gemma.tokenEmbedding, geometry.embeddingScale, harness.pages().layers(),
                    {.token = token,
                     .hidden = hidden,
                     .chunk = ops::PagedAttention::chunkParams(position - 1, 1, kv::kPageTokens, harness.lanePages()),
                     .pageTables = tables});
        std::vector<double> packedTimes;
        for (uint32_t round = 0; round < 5; ++round)
          packedTimes.push_back(harness.backend().submitCommandAsync(graph.command()).wait().gpuSeconds);
        std::ranges::sort(packedTimes);
        std::printf("MTP 20 chains in one command: %.3f ms a pass (%zu dispatches a pass)\n",
                    packedTimes[2] * 1e3 / 20 / gemma.mtp->depth, graph.dispatches().size() / 20 / gemma.mtp->depth);
      }
      const std::vector<uint32_t> drafted = draft(chain);
      // As a cycle's draft part drafts it: a lane's slot of its own behind
      // another lane's chain, two steps into a buffer of the lane's.
      {
        metal::MetalBuffer own = harness.backend().allocateBuffer(16, metal::BufferStorage::Shared, "mtp test tokens");
        metal::CommandGraph graph;
        for (const uint32_t slot : {0U, 1U})
          chain.add(graph, gemma.tokenEmbedding, geometry.embeddingScale, harness.pages().layers(),
                    {.token = slot ? token : token + 1,
                     .hidden = hidden,
                     .chunk = ops::PagedAttention::chunkParams(position - 1, 1, kv::kPageTokens, harness.lanePages()),
                     .pageTables = tables,
                     .slot = slot,
                     .tokens = slot ? own : metal::MetalBuffer{},
                     .steps = slot ? 2U : 0U});
        static_cast<void>(harness.backend().submitCommandAsync(graph.command()).wait());
        const auto *written = static_cast<const uint32_t *>(own.contents());
        if (written[0] != drafted[0] || written[1] != drafted[1])
          fail("a lane's chain behind another's drafts other tokens");
      }
      // A chain whose first step a command of its own ran, as one that judges
      // a lookup chain does, goes on to the whole chain's tokens and logits.
      {
        static_cast<void>(draft(chain));
        const std::vector<float> whole(chain.logits().begin(), chain.logits().end());
        metal::MetalBuffer own = harness.backend().allocateBuffer(16, metal::BufferStorage::Shared, "mtp test tokens");
        for (const uint32_t ran : {0U, 1U}) {
          metal::CommandGraph graph;
          chain.add(graph, gemma.tokenEmbedding, geometry.embeddingScale, harness.pages().layers(),
                    {.token = token,
                     .hidden = hidden,
                     .chunk = ops::PagedAttention::chunkParams(position - 1, 1, kv::kPageTokens, harness.lanePages()),
                     .pageTables = tables,
                     .tokens = own,
                     .steps = ran ? 4U : 1U,
                     .ran = ran});
          static_cast<void>(harness.backend().submitCommandAsync(graph.command()).wait());
        }
        const auto *written = static_cast<const uint32_t *>(own.contents());
        const bool same = std::equal(drafted.begin(), drafted.end(), written) &&
                          std::memcmp(chain.logits().data(), whole.data(), whole.size() * sizeof(float)) == 0;
        if (!same) fail("a chain that goes on from its first step drafts other tokens or logits");
        std::printf("MTP chain in two commands at %llu: tokens and logits %s the whole one's\n",
                    static_cast<unsigned long long>(position), same ? "bit for bit" : "apart from");
      }
      const std::vector<std::vector<double>> reference =
          referenceChain(harness, seededDrafter, token, hiddenValues, position - 1, drafted, false);
      const std::vector<std::vector<double>> exact =
          referenceChain(harness, seededDrafter, token, hiddenValues, position - 1, drafted, true);
      std::printf("MTP %s at %llu:", bfloat16 ? "bf16" : "4-bit", static_cast<unsigned long long>(position));
      for (uint32_t step = 0; step < drafted.size(); ++step) {
        // A chain `step` + 1 deep: its last logits are this step's.
        model::Gemma4MtpWeights shorter = *gemma.mtp;
        shorter.depth = step + 1;
        const model::Gemma4MtpChain prefix(harness.backend(), shorter, geometry, harness.operators());
        if (draft(prefix) != std::vector(drafted.begin(), drafted.begin() + step + 1))
          fail("a shorter chain drafts other tokens");
        // Off the reference by no more than its bf16 rows move it (exact), a
        // chain's later steps the more.
        double worst = 0.0, rounding = 0.0, scale = 0.0;
        for (uint32_t t = 0; t < vocabulary; ++t) {
          worst = std::max(worst, std::abs(prefix.logits()[t] - reference[step][t]));
          rounding = std::max(rounding, std::abs(exact[step][t] - reference[step][t]));
          scale = std::max(scale, std::abs(reference[step][t]));
        }
        const double gap = *std::ranges::max_element(reference[step]) - reference[step][drafted[step]];
        const double tolerance = std::max(0.03 * scale, 3.0 * rounding);
        std::printf(" token %u (%.4f below the best, logits within %.4f, bf16 rows move them %.4f, of %.3f)",
                    drafted[step], gap, worst, rounding, scale);
        if (gap > tolerance) fail("step " + std::to_string(step) + " drafted a token the reference ranks far below");
        if (!(worst <= tolerance)) fail("step " + std::to_string(step) + "'s logits are off the reference");
      }
      std::printf("\n");
    };
    for (const auto &[name, prompt] :
         {std::pair{"short", novel(48, vocabulary, 11)}, std::pair{"past the window", novel(kWindow + 70, vocabulary, 12)}}) {
      static_cast<void>(name);
      static_cast<void>(harness.decode(*runtime, std::vector<Request>{{prompt}}, Rows::Anchors, 8, check));
    }
    namespaces.push_back(harness.cacheNamespace());
  }
  // The drafter writes no K/V (gguf::Image::cacheFree): its images in either
  // form, other weights' manifests, leave the cache namespace one.
  std::printf("MTP cache namespace bf16 %s, 4-bit %s\n", namespaces[0].c_str(), namespaces.back().c_str());
  if (namespaces.size() != 2 || namespaces[0] != namespaces[1]) fail("a drafter's precision moves the cache namespace");

  // Loader: a drafter of a tensor out of shape, or without one, is refused by
  // that tensor's name.
  for (const auto &[what, broken] : {std::pair{"shape", true}, std::pair{"missing", false}}) {
    Drafter bad = seededDrafter;
    const std::string name = drafterLayer(2, "mlp.up_proj.weight");
    if (broken) bad[name].shape = {kDrafterIntermediate / 2, 2 * kDrafterHidden};
    else bad.erase(name);
    try {
      Harness refused(metallib, tensors(bad), false, std::string("-mtp-") + what);
      fail(std::string("a drafter of a ") + what + " tensor was loaded");
    } catch (const std::exception &error) {
      if (std::string(error.what()).find(name) == std::string::npos) fail(std::string("refusal names no tensor: ") + error.what());
      else std::printf("MTP %s tensor refused: %s\n", what, error.what());
    }
    std::filesystem::remove_all(std::filesystem::temp_directory_path() /
                                ("gemma4-decode-test-" + std::to_string(getpid()) + "-mtp-" + what));
  }

  // End to end: a drafter that drafts by its token alone (pre_projection the
  // token embedding's first columns, its layers passing their input through:
  // post norms 0, scalars 1), its head row n the normalized inputs of the
  // tokens the plain decode follows with n, decodes the plain decode's
  // tokens and has its drafts accepted.
  const Request request{novel(48, vocabulary, 21)};
  const std::unique_ptr<model::Runtime> plain = base.runtime();
  const Decoded expected = base.decode(*plain, request, Rows::Anchors);
  // The bigrams of a drafted decode's own tokens, which part from the plain
  // decode's at near ties: a drafter of the last decode's, three times.
  std::vector<uint32_t> followed = expected.tokens;
  std::optional<Harness> drafted;
  std::unique_ptr<model::Runtime> runtime;
  Decoded decoded;
  Drafter bigram;
  const auto bigramOf = [&](const std::vector<uint32_t> &sequence) {
    std::vector<std::vector<double>> head(vocabulary, std::vector<double>(kDrafterHidden, 0.0));
    for (size_t index = 0; index + 1 < sequence.size(); ++index) {
      std::vector<double> input(kDrafterHidden);
      double squares = 0.0;
      for (uint32_t column = 0; column < kDrafterHidden; ++column) {
        input[column] = bf16(base.embedding(sequence[index], column) * target.embeddingScale);
        squares += input[column] * input[column];
      }
      for (uint32_t column = 0; column < kDrafterHidden; ++column)
        head[sequence[index + 1]][column] += input[column] / std::sqrt(squares / kDrafterHidden) / 16.0;
    }
    return drafter(
        target, 91,
        [&](const std::string &name, uint64_t row, uint64_t column) -> std::optional<double> {
          if (name == drafterName("pre_projection")) return row == column ? 1.0 : 0.0;
          if (name == drafterName("model.embed_tokens")) return bf16(head[row][column]);
          if (name.ends_with("post_attention_layernorm.weight") || name.ends_with("post_feedforward_layernorm.weight"))
            return 0.0;
          if (name == drafterName("model.norm.weight")) return 1.0;
          return std::nullopt;
        },
        1.0);
  };
  for (uint32_t round = 0; round < 3 && decoded.tokens != followed; ++round) {
    if (round) followed = decoded.tokens;
    std::vector<uint32_t> sequence = request.prompt;
    sequence.insert(sequence.end(), followed.begin(), followed.end());
    bigram = bigramOf(sequence);
    runtime.reset();
    drafted.reset();
    drafted.emplace(metallib, tensors(bigram), false, "-mtp-bigram");
    runtime = drafted->runtime();
    decoded = drafted->decode(*runtime, request, Rows::Chosen);
    report("MTP bigram drafter", "chosen", decoded);
  }
  const auto at = static_cast<size_t>(std::ranges::mismatch(expected.tokens, decoded.tokens).in1 - expected.tokens.begin());
  if (at < expected.tokens.size()) {
    const float gap = at < decoded.tokens.size()
                          ? expected.logits[at][expected.tokens[at]] - expected.logits[at][decoded.tokens[at]]
                          : std::numeric_limits<float>::infinity();
    if (!(gap <= kNearTie)) fail("token " + std::to_string(at) + " is not the plain decode's");
    else std::printf("MTP decode parts from the plain one at a near tie (token %zu, %g)\n", at, gap);
  }
  if (!decoded.accepted || decoded.cycles >= decoded.tokens.size())
    fail("no drafted token was accepted: " + std::to_string(decoded.accepted) + " of " + std::to_string(decoded.proposed));
  std::printf("MTP drafts: %u of %u accepted, %zu tokens in %u cycles\n", decoded.accepted, decoded.proposed,
              decoded.tokens.size(), decoded.cycles);
  // Its counts: each cycle drafted a chain in its command or names why
  // not, each chain was verified, the drafts accepted by depth are the
  // cycle's own, and the tokens are the cycles' and their accepted drafts',
  // and a terminal anchor's.
  const auto counted = [&](const model::HeadDraftCounts &counts, const Decoded &run, const std::string &what) {
    uint64_t skipped = 0, accepted = 0;
    for (const uint64_t count : counts.skipped) skipped += count;
    for (const uint64_t count : counts.accepted) accepted += count;
    const uint64_t rest = run.tokens.size() - run.cycles - run.accepted;
    std::printf("MTP counts %s:%s\n", what.c_str(), counts.describe(4).c_str());
    // The run's accepted drafts are the drafter's and those of the lookup
    // chains it drafted none beside. The run does not say whose each is, so
    // what the drafter's leave is those chains': at most a cycle's rows but
    // its anchor for each such cycle, and none without one.
    const uint64_t others = counts.skipped[model::HeadDraftCounts::Lookup];
    if (counts.requests != 1 || counts.drafted + skipped != run.cycles || counts.verified != counts.drafted ||
        accepted > run.accepted || run.accepted - accepted > others * (run.mostRows - 1) || rest > 1)
      fail(what + "'s counts do not add up to its cycles and tokens");
    for (size_t depth = 1; depth < counts.accepted.size(); ++depth)
      if (counts.accepted[depth] > counts.accepted[depth - 1]) fail(what + " accepted a draft past a rejected one");
  };
  const model::HeadDraftCounts fullCounts = model::RuntimeInstrumentation::headTotals(*runtime);
  counted(fullCounts, decoded, "the bigram decode");
  // The shortest match whose lookup chain takes a cycle (kHeadLookupMatch):
  // from every match (3) more cycles are a lookup chain's than by default,
  // and from none (a match longer than the text) the drafter drafts them all;
  // the tokens are the plain decode's whichever drafts, up to a near tie.
  {
    const auto from = [&](const char *length) {
      if (length) setenv("SPLASH_MTP_LOOKUP_FROM", length, 1);
      const std::unique_ptr<model::Runtime> own = drafted->runtime();
      unsetenv("SPLASH_MTP_LOOKUP_FROM");
      const Decoded run = drafted->decode(*own, request, Rows::Chosen);
      const model::HeadDraftCounts counts = model::RuntimeInstrumentation::headTotals(*own);
      counted(counts, run, std::string("lookups from ") + (length ? length : "the default"));
      const auto same = static_cast<size_t>(std::ranges::mismatch(expected.tokens, run.tokens).in1 - expected.tokens.begin());
      if (same < expected.tokens.size() &&
          !(same < run.tokens.size() && expected.logits[same][expected.tokens[same]] -
                                                expected.logits[same][run.tokens[same]] <= kNearTie))
        fail("lookups from another match moved the decoded tokens");
      return counts.skipped[model::HeadDraftCounts::Lookup];
    };
    const uint64_t every = from("3"), byDefault = from(nullptr), none = from("100000");
    std::printf("MTP lookup cycles from a match of 3: %llu, by default: %llu, from none: %llu\n",
                static_cast<unsigned long long>(every), static_cast<unsigned long long>(byDefault),
                static_cast<unsigned long long>(none));
    if (!every || byDefault > every || none) fail("the shortest lookup match does not choose who drafts a cycle");
  }
  // One step of the drafter judges a lookup chain (SPLASH_MTP_JUDGE).
  {
    struct Judged final {
      std::vector<Decoded> runs;
      model::HeadDraftCounts counts;
    };
    const auto decodeJudged = [&](Harness &harness, const std::vector<Request> &requests, const char *judge,
                                  const char *to = nullptr, uint32_t answer = kAnswer) {
      if (judge) setenv("SPLASH_MTP_JUDGE", judge, 1);
      else unsetenv("SPLASH_MTP_JUDGE");
      if (to) setenv("SPLASH_MTP_JUDGE_TO", to, 1);
      else unsetenv("SPLASH_MTP_JUDGE_TO");
      const std::unique_ptr<model::Runtime> own = harness.runtime();
      unsetenv("SPLASH_MTP_JUDGE");
      unsetenv("SPLASH_MTP_JUDGE_TO");
      Judged result;
      result.runs = harness.decode(*own, requests, Rows::Chosen, answer);
      result.counts = model::RuntimeInstrumentation::headTotals(*own);
      return result;
    };
    const auto plainTokens = [&](const Decoded &wanted, const Decoded &run, const std::string &what) {
      const auto same = static_cast<size_t>(std::ranges::mismatch(wanted.tokens, run.tokens).in1 - wanted.tokens.begin());
      if (same < wanted.tokens.size() &&
          !(same < run.tokens.size() &&
            wanted.logits[same][wanted.tokens[same]] - wanted.logits[same][run.tokens[same]] <= kNearTie))
        fail(what + ": token " + std::to_string(same) + " is not the plain decode's");
    };
    const auto sameRun = [](const Decoded &a, const Decoded &b) {
      return a.tokens == b.tokens && a.cycles == b.cycles && a.proposed == b.proposed && a.accepted == b.accepted;
    };
    const auto print = [](const char *what, const Judged &off, const Judged &on) {
      std::printf("MTP judge, %s: %llu judged, %llu overruled, %u cycles (%u without), %u of %u drafts accepted (%u of "
                  "%u without), tokens %s\n",
                  what, static_cast<unsigned long long>(on.counts.judged),
                  static_cast<unsigned long long>(on.counts.overruled), on.runs[0].cycles, off.runs[0].cycles,
                  on.runs[0].accepted, on.runs[0].proposed, off.runs[0].accepted, off.runs[0].proposed,
                  on.runs[0].tokens == off.runs[0].tokens ? "as without" : "parted from those without");
    };
    // The lookup chains of the bigram decode, whose text the drafter knows:
    // where the two agree the lookup chain takes the cycle.
    const Judged off = decodeJudged(*drafted, {request}, nullptr), zero = decodeJudged(*drafted, {request}, "0"),
                 below = decodeJudged(*drafted, {request}, "1", "3"), on = decodeJudged(*drafted, {request}, "1");
    print("the bigram decode", off, on);
    counted(on.counts, on.runs[0], "the judged decode");
    plainTokens(expected, on.runs[0], "the judged decode");
    if (off.counts.judged || zero.counts.judged || below.counts.judged || !sameRun(off.runs[0], zero.runs[0]) ||
        !sameRun(off.runs[0], below.runs[0]) || off.counts.describe(4).find("judged") != std::string::npos)
      fail("a lookup chain was judged without SPLASH_MTP_JUDGE=1, or past its longest match");
    if (!on.counts.judged || on.counts.overruled >= on.counts.judged ||
        on.counts.skipped[model::HeadDraftCounts::Lookup] < on.counts.judged - on.counts.overruled)
      fail("a lookup chain the drafter agrees with did not take its cycle");

    // A prompt whose lookup chain is wrong at the first cycle and a drafter
    // that is right: its last three tokens before every token of the
    // vocabulary, each time followed by one the plain decode does not take.
    const std::vector<uint32_t> tail = novel(48, vocabulary, 24);
    Request misled{{}, true};
    Decoded answer;
    for (uint32_t wrong = 1; wrong < 8 && (answer.tokens.empty() || answer.tokens[1] == wrong - 1); ++wrong) {
      misled.prompt.clear();
      for (uint32_t next = 0; next < vocabulary; ++next) {
        misled.prompt.insert(misled.prompt.end(), tail.end() - 3, tail.end());
        misled.prompt.insert(misled.prompt.end(), {next, wrong});
      }
      misled.prompt.insert(misled.prompt.end(), tail.begin(), tail.end());
      answer = base.decode(*plain, misled, Rows::Anchors);
    }
    // Its drafter knows the judged decode's own bigrams (as above), of an
    // answer short enough to repeat few of them.
    constexpr uint32_t kMisledAnswer = 24;
    std::vector<uint32_t> known(answer.tokens.begin(), answer.tokens.begin() + kMisledAnswer);
    Judged trusted, judged;
    for (uint32_t round = 0; round < 4 && (!round || judged.runs[0].tokens != known); ++round) {
      if (round) known = judged.runs[0].tokens;
      Harness right(metallib, tensors(bigramOf(known)), false, "-mtp-judge");
      trusted = decodeJudged(right, {misled}, nullptr, nullptr, kMisledAnswer);
      judged = decodeJudged(right, {misled}, "1", nullptr, kMisledAnswer);
    }
    print("a misled lookup", trusted, judged);
    counted(judged.counts, judged.runs[0], "the misled decode");
    plainTokens(answer, trusted.runs[0], "the misled decode without a judge");
    plainTokens(answer, judged.runs[0], "the misled decode");
    if (judged.runs[0].tokens != known) fail("the misled decode's drafter does not know its answer");
    if (!judged.counts.overruled || judged.runs[0].cycles > trusted.runs[0].cycles)
      fail("the drafter did not overrule a lookup chain it knows to be wrong, or lost by it");

    // Two lanes are not judged while both run; a constrained lane never is.
    const Judged pairOff = decodeJudged(*drafted, {request, request}, nullptr, nullptr, 24),
                 pair = decodeJudged(*drafted, {request, request}, "1", nullptr, 24);
    print("two lanes", pairOff, pair);
    for (const Decoded &run : pair.runs) plainTokens(expected, run, "a judged pair's lane");
    const auto [fewer, more] = std::minmax(pair.runs[0].cycles, pair.runs[1].cycles);
    if (pair.counts.judged > more - fewer) fail("a cycle of two lanes was judged");
    Request grammar = request;
    grammar.admitsAll = true;
    const Judged grammarOff = decodeJudged(*drafted, {grammar}, nullptr), grammarOn = decodeJudged(*drafted, {grammar}, "1");
    print("a constrained lane", grammarOff, grammarOn);
    if (!grammarOn.counts.skipped[model::HeadDraftCounts::Lookup])
      fail("a constrained decode had no lookup chain to judge");
    if (grammarOn.counts.judged || !sameRun(grammarOff.runs[0], grammarOn.runs[0]))
      fail("a constrained lane's lookup chain was judged");

    // A sampled lane is judged too. Its draws part where the steps' rounding
    // crosses one, as they do from a token a cycle without a judge.
    Request sampled = request;
    sampled.sampling = {.temperature = 0.2F, .seed = 7};
    const Judged sampledOff = decodeJudged(*drafted, {sampled}, nullptr), sampledOn = decodeJudged(*drafted, {sampled}, "1");
    print("a sampled lane", sampledOff, sampledOn);
    counted(sampledOn.counts, sampledOn.runs[0], "the sampled judged decode");
    if (!sampledOn.counts.judged) fail("a sampled lane's lookup chain was not judged");
    const std::unique_ptr<model::Runtime> anchors = drafted->runtime();
    const Decoded drawn = drafted->decode(*anchors, sampled, Rows::Anchors);
    const auto parts = [&](const Decoded &run) {
      return std::ranges::mismatch(drawn.tokens, run.tokens).in1 - drawn.tokens.begin();
    };
    std::printf("MTP judge, a sampled lane parts from a token a cycle at %td without a judge, at %td with one, of %zu\n",
                parts(sampledOff.runs[0]), parts(sampledOn.runs[0]), drawn.tokens.size());
  }
  // A constrained request takes only the tokens its parity grammar admits,
  // the plain decode's.
  Request parity{novel(40, vocabulary, 22)};
  parity.parity = true;
  const Decoded constrained = drafted->decode(*runtime, parity, Rows::Chosen, 32);
  const Decoded plainConstrained = base.decode(*plain, parity, Rows::Anchors, 32);
  for (size_t index = 0; index < constrained.tokens.size(); ++index)
    if (constrained.tokens[index] % 2 != index % 2) {
      fail("a constrained request took a token its grammar refuses");
      break;
    }
  const auto parted =
      static_cast<size_t>(std::ranges::mismatch(plainConstrained.tokens, constrained.tokens).in1 - plainConstrained.tokens.begin());
  if (parted < plainConstrained.tokens.size() &&
      !(parted < constrained.tokens.size() && plainConstrained.logits[parted][plainConstrained.tokens[parted]] -
                                                      plainConstrained.logits[parted][constrained.tokens[parted]] <=
                                                  kNearTie))
    fail("a constrained request's token " + std::to_string(parted) + " is not the plain decode's");
  std::printf("MTP constrained: %zu tokens, %u drafts accepted\n", constrained.tokens.size(), constrained.accepted);
  // Its first cycle has no hidden row of its prompt's: not drafted, by that cause.
  if (model::RuntimeInstrumentation::headTotals(*runtime).skipped[model::HeadDraftCounts::ConstrainedPrefill] != 1)
    fail("a constrained prompt's first cycle was not counted as one the drafter skipped");

  // Keep-lists. A file of `lines` after `header`, at a path of its own.
  const std::filesystem::path lists =
      std::filesystem::temp_directory_path() / ("gemma4-decode-test-" + std::to_string(getpid()) + "-keep-lists");
  std::filesystem::create_directories(lists);
  uint32_t written = 0;
  const auto keepList = [&](const std::vector<std::string> &lines, const std::string &header = "") {
    const std::filesystem::path path = lists / ("keep-" + std::to_string(written++) + ".txt");
    std::ofstream file(path);
    file << (header.empty() ? "# splash-keep-list v1 vocab=" + std::to_string(vocabulary) : header) << '\n';
    for (const std::string &line : lines) file << line << '\n';
    return path;
  };
  const auto ids = [](const std::vector<uint32_t> &tokens) {
    std::vector<std::string> lines;
    for (const uint32_t token : tokens) lines.push_back(std::to_string(token));
    return lines;
  };
  // A malformed file is refused, its cause and line named.
  for (const auto &[what, path, cause] : std::vector<std::tuple<std::string, std::filesystem::path, std::string>>{
           {"bad header", keepList({"1"}, "# keep-list vocab=256"), "line 1: the header is not"},
           {"wrong vocabulary", keepList({"1"}, "# splash-keep-list v1 vocab=262144"),
            "line 1: vocab=262144, but the model's vocabulary is 256"},
           {"descending id", keepList({"3", "7", "5"}), "line 4: token id 5 does not ascend past 7"},
           {"repeated id", keepList({"3", "3"}), "line 3: token id 3 does not ascend past 3"},
           {"out-of-range id", keepList({"3", "256"}), "line 3: token id 256 is past the vocabulary of 256"},
           {"not a number", keepList({"3", " 4"}), "line 3: \" 4\" is not a decimal token id"},
           {"empty list", keepList({}), "holds no token id"}}) {
    try {
      static_cast<void>(model::readGemma4MtpKeepList(path, vocabulary));
      fail("a keep-list with a " + what + " was read");
    } catch (const std::exception &error) {
      if (std::string(error.what()).find(cause) == std::string::npos)
        fail("the " + what + " refusal names another cause: " + error.what());
    }
  }
  // At load too.
  try {
    Harness refused(metallib, tensors(bigram), false, "-mtp-keep-refused", keepList({"9", "2"}));
    fail("a drafter loaded a descending keep-list");
  } catch (const std::exception &error) {
    if (std::string(error.what()).find("line 3: token id 2 does not ascend past 9") == std::string::npos)
      fail(std::string("the load's refusal names another cause: ") + error.what());
    else std::printf("MTP keep-list refused at load: %s\n", error.what());
  }
  std::filesystem::remove_all(std::filesystem::temp_directory_path() /
                              ("gemma4-decode-test-" + std::to_string(getpid()) + "-mtp-keep-refused"));

  // The bigram drafter's chain from each token of the vocabulary, whatever
  // the hidden row: its pre_projection reads the token alone. With no recent
  // tokens, a chain from a listed token drafts over the narrow head, which
  // `narrowed` counts.
  uint32_t narrowed = 0;
  const auto chainsOf = [&](Harness &harness) {
    const auto &gemma = std::get<model::Gemma4Weights>(harness.model().target);
    model::QwenTargetGeometry geometry = model::qwenTargetGeometry(gemma, {});
    geometry.kvLayout = harness.pages().layout();
    const model::Gemma4MtpChain chain(harness.backend(), *gemma.mtp, geometry, harness.operators());
    const std::unique_ptr<model::Runtime> own = harness.runtime();
    const std::vector<uint16_t> hidden(target.hiddenSize, 0);
    std::vector<std::vector<uint32_t>> chains;
    static_cast<void>(harness.decode(
        *own, std::vector<Request>{{request.prompt}}, Rows::Chosen, 4,
        [&](uint64_t id, uint64_t position, const Decoded &) {
          const std::vector<metal::MetalBuffer> tables = model::RuntimeInstrumentation::lanePageTables(*own, id);
          for (uint32_t token = 0; token < vocabulary; ++token) {
            metal::CommandGraph graph;
            narrowed += chain.add(graph, gemma.tokenEmbedding, geometry.embeddingScale, harness.pages().layers(),
                                  {.token = token,
                                   .hidden = hidden,
                                   .chunk = ops::PagedAttention::chunkParams(position - 1, 1, kv::kPageTokens,
                                                                             harness.lanePages()),
                                   .pageTables = tables});
            static_cast<void>(harness.backend().submitCommandAsync(graph.command()).wait());
            chains.push_back(chain.tokens());
          }
        }));
    return chains;
  };
  const std::vector<std::vector<uint32_t>> full = chainsOf(*drafted);
  if (narrowed) fail("a drafter without a keep-list drafted over a narrow head");
  std::vector<bool> needed(vocabulary, false);
  for (const std::vector<uint32_t> &chain : full)
    for (const uint32_t token : chain) needed[token] = true;
  // And the tokens of the decode's context, so that every cycle's lane holds only listed tokens.
  std::vector<bool> context = needed;
  for (const uint32_t token : request.prompt) context[token] = true;
  for (const uint32_t token : decoded.tokens) context[token] = true;
  std::vector<uint32_t> kept, missing;
  for (uint32_t token = 0; token < vocabulary; ++token) (context[token] ? kept : missing).push_back(token);
  if (missing.empty()) {
    fail("the decode's context and chains hold every token, which leaves none off a list");
    return failures;
  }
  // A list of the tokens its chains draft and its context: the same chains,
  // each from a listed token over the narrow head, the same decode, the same
  // drafts accepted, every chain over the narrow head.
  {
    Harness listed(metallib, tensors(bigram), false, "-mtp-keep", keepList(ids(kept)));
    const auto &gemma = std::get<model::Gemma4Weights>(listed.model().target);
    const auto &mtp = *gemma.mtp;
    std::printf("MTP keep-list of %zu tokens: a narrow head of %u rows beside the full head's %u\n", kept.size(),
                mtp.narrowRows, mtp.headRows);
    if (mtp.narrowRows % 64 || mtp.narrowRows < kept.size() || mtp.narrowRows >= kept.size() + 64 ||
        mtp.headRows != vocabulary || mtp.keepList != kept)
      fail("a keep-list's head holds " + std::to_string(mtp.narrowRows) + " rows for " + std::to_string(kept.size()));
    // Its head computes no K/V: the cache the full head's, though its weights' manifest is another.
    std::printf("MTP keep-list cache namespace %s, the full head's %s\n", listed.cacheNamespace().c_str(),
                drafted->cacheNamespace().c_str());
    if (listed.cacheNamespace() != drafted->cacheNamespace() ||
        listed.model().manifestFingerprintSha256 == drafted->model().manifestFingerprintSha256)
      fail("a keep-list's drafter keeps a cache of its own, or the full head's weights");
    narrowed = 0;
    const std::vector<std::vector<uint32_t>> chains = chainsOf(listed);
    if (chains != full) fail("a keep-list of the drafted tokens drafts other chains");
    if (narrowed != chains.size() / vocabulary * kept.size())
      fail(std::to_string(narrowed) + " of " + std::to_string(chains.size()) + " chains drafted over the narrow head, " +
           "not those from its " + std::to_string(kept.size()) + " listed tokens");
    // A lane's choice: the narrow head while its token and its last
    // kVocabularyWindow - 1 recent tokens are listed, else the full head.
    model::QwenTargetGeometry geometry = model::qwenTargetGeometry(gemma, {});
    geometry.kvLayout = listed.pages().layout();
    const model::Gemma4MtpChain chain(listed.backend(), mtp, geometry, listed.operators());
    constexpr size_t window = model::DFlashDraft::kVocabularyWindow - 1;
    std::vector<uint32_t> recent(window + 8, kept.front());
    const auto narrow = [&](uint32_t token) { return chain.narrow({.token = token, .recent = recent}); };
    const bool listedLane = narrow(kept.back()), offToken = narrow(missing.front());
    recent[recent.size() - window] = missing.front();
    const bool offInWindow = narrow(kept.back());
    recent[recent.size() - window] = kept.front();
    recent[recent.size() - window - 1] = missing.front();
    const bool offPastWindow = narrow(kept.back());
    std::printf("MTP keep-list choice: listed lane %d, off-list token %d, off-list recent token in the window %d, "
                "past it %d\n",
                listedLane, offToken, offInWindow, offPastWindow);
    if (!listedLane || offToken || offInWindow || !offPastWindow)
      fail("a lane's choice of the narrow head is not its window's tokens' all lying in the list");
    const std::unique_ptr<model::Runtime> own = listed.runtime();
    const Decoded same = listed.decode(*own, request, Rows::Chosen);
    const model::HeadDraftCounts counts = model::RuntimeInstrumentation::headTotals(*own);
    counted(counts, same, "the keep-list decode");
    if (same.tokens != decoded.tokens || same.cycles != decoded.cycles || same.accepted != decoded.accepted ||
        counts.accepted != fullCounts.accepted || counts.drafted != fullCounts.drafted || !counts.drafted ||
        counts.narrow != counts.drafted)
      fail("a keep-list of the drafted tokens decodes otherwise than the full head, or not over its narrow head");
    // And with the drafter as the judge of lookup chains: its step over the narrow head judges as over the full one.
    const auto judged = [&](Harness &harness) {
      setenv("SPLASH_MTP_JUDGE", "1", 1);
      const std::unique_ptr<model::Runtime> judging = harness.runtime();
      unsetenv("SPLASH_MTP_JUDGE");
      const Decoded run = harness.decode(*judging, request, Rows::Chosen);
      return std::pair{run, model::RuntimeInstrumentation::headTotals(*judging)};
    };
    const auto [wide, wideCounts] = judged(*drafted);
    const auto [slim, slimCounts] = judged(listed);
    counted(slimCounts, slim, "the judged keep-list decode");
    if (slim.tokens != wide.tokens || slim.cycles != wide.cycles || slim.accepted != wide.accepted ||
        slimCounts.judged != wideCounts.judged || slimCounts.overruled != wideCounts.overruled || !slimCounts.judged ||
        slimCounts.drafted != wideCounts.drafted || slimCounts.narrow != slimCounts.drafted)
      fail("a judge over a keep-list's narrow head decides otherwise than over the full head");
  }
  // A list of none of them: each lane's context leaves it, so its chains fall
  // back to the full head and decode as it does.
  {
    Harness listed(metallib, tensors(bigram), false, "-mtp-keep-missing", keepList(ids(missing)));
    const std::unique_ptr<model::Runtime> own = listed.runtime();
    const Decoded other = listed.decode(*own, request, Rows::Chosen);
    const model::HeadDraftCounts counts = model::RuntimeInstrumentation::headTotals(*own);
    counted(counts, other, "the missing keep-list decode");
    if (other.tokens != decoded.tokens || other.cycles != decoded.cycles || other.accepted != decoded.accepted ||
        counts.accepted != fullCounts.accepted || counts.drafted != fullCounts.drafted || counts.narrow)
      fail("a keep-list without the context's tokens decodes otherwise than the full head, or over its narrow head");
  }
  std::filesystem::remove_all(lists);
  return failures;
}

// --output-keep-list: the target's head holds the listed tokens' rows alone.
int runOutputKeep(const char *metallib) {
  int failures = 0;
  const auto fail = [&](const std::string &message) {
    std::printf("FAILED: output keep-list %s\n", message.c_str());
    ++failures;
  };
  const std::string temporary =
      (std::filesystem::temp_directory_path() / ("gemma4-decode-test-" + std::to_string(getpid()))).string();
  const std::filesystem::path lists = temporary + "-output-lists";
  std::filesystem::create_directories(lists);
  uint32_t written = 0;
  const auto keepList = [&](const std::set<uint32_t> &tokens, const std::vector<std::string> &more = {}) {
    const std::filesystem::path path = lists / ("keep-" + std::to_string(written++) + ".txt");
    std::ofstream file(path);
    file << "# splash-keep-list v1 vocab=256\n";
    for (const uint32_t token : tokens) file << token << '\n';
    for (const std::string &line : more) file << line << '\n';
    return path;
  };
  Harness full(metallib);
  const uint32_t vocabulary = full.vocabulary();
  const model::Gemma4Layout &layout = full.layoutOf();
  // The tokens every list holds: the stop tokens (the server requires its chat format's markers).
  std::set<uint32_t> required;
  for (const uint32_t token : layout.stopTokens.tokens()) required.insert(token);
  std::set<uint32_t> every;
  for (uint32_t token = 0; token < vocabulary; ++token) every.insert(token);

  // A malformed list is refused, and one without a token the engine needs, each by its cause.
  std::vector<std::tuple<std::string, std::filesystem::path, std::string>> refusals{
      {"descending id", keepList({3, 7}, {"5"}), "line 4: token id 5 does not ascend past 7"},
      {"repeated id", keepList({3}, {"3"}), "line 3: token id 3 does not ascend past 3"},
      {"out-of-range id", keepList({3}, {"256"}), "line 3: token id 256 is past the vocabulary of 256"},
      {"not a number", keepList({3}, {"x"}), "line 3: \"x\" is not a decimal token id"},
      {"empty list", keepList({}), "holds no token id"}};
  for (const uint32_t token : required) {
    std::set<uint32_t> without = every;
    without.erase(token);
    refusals.emplace_back("list without token " + std::to_string(token), keepList(without),
                          "lacks token " + std::to_string(token));
  }
  for (const auto &[what, path, cause] : refusals) {
    try {
      static_cast<void>(model::readGemma4OutputKeepList(path, layout));
      fail("a " + what + " was read");
    } catch (const std::exception &error) {
      if (std::string(error.what()).find(cause) == std::string::npos)
        fail("the " + what + " refusal names another cause: " + error.what());
    }
  }
  std::printf("output keep-list: %zu malformed or incomplete lists refused by cause\n", refusals.size());
  // At load too.
  for (const auto &[path, cause] :
       {std::pair{keepList({3, 9}, {"2"}), std::string("line 4: token id 2 does not ascend past 9")},
        std::pair{keepList({3, 9}), "lacks token " + std::to_string(*required.begin())}}) {
    try {
      Harness refused(metallib, {}, false, "-output-keep-refused", {}, path);
      fail("a target loaded a list its reader refuses");
    } catch (const std::exception &error) {
      if (std::string(error.what()).find(cause) == std::string::npos)
        fail(std::string("the load's refusal names another cause: ") + error.what());
      else std::printf("output keep-list refused at load: %s\n", error.what());
    }
    std::filesystem::remove_all(temporary + "-output-keep-refused");
  }

  // The full head's decodes: a token a cycle with its logits, the rows its
  // cycles choose over a prompt that repeats itself, and under a grammar.
  const Request plain{novel(48, vocabulary, 31), true};
  const Request repeating{repeated(240, 12, vocabulary, 32), true};
  Request parity{novel(40, vocabulary, 33), true};
  parity.parity = true;
  const auto decodes = [&](Harness &harness) {
    const std::unique_ptr<model::Runtime> own = harness.runtime();
    return std::array<Decoded, 3>{harness.decode(*own, plain, Rows::Anchors),
                                  harness.decode(*own, repeating, Rows::Chosen),
                                  harness.decode(*own, parity, Rows::Chosen)};
  };
  const std::array<Decoded, 3> expected = decodes(full);
  if (std::get<model::Gemma4Weights>(full.model().target).headTokenRows ||
      std::get<model::Gemma4Weights>(full.model().target).logitsProjection.outputSize != vocabulary)
    fail("a target loaded without a list holds another head than its vocabulary's");
  std::set<uint32_t> written_ = required;
  for (const Decoded &decoded : expected) written_.insert(decoded.tokens.begin(), decoded.tokens.end());
  const float infinity = std::numeric_limits<float>::infinity();

  // A list of the tokens those decodes write: the same tokens, their logits
  // the full head's, and no logit for a token off it. The prompts hold tokens
  // off the list.
  {
    Harness listed(metallib, {}, false, "-output-keep", {}, keepList(written_));
    const auto &gemma = std::get<model::Gemma4Weights>(listed.model().target);
    const uint32_t rows = gemma.logitsProjection.outputSize;
    std::printf("output keep-list of %zu tokens: a head of %u rows for a vocabulary of %u\n", written_.size(), rows,
                vocabulary);
    if (!gemma.headTokenRows || rows % 64 || rows < written_.size() || rows >= written_.size() + 64)
      fail("a list of " + std::to_string(written_.size()) + " tokens loads a head of " + std::to_string(rows) + " rows");
    uint32_t promptOff = 0;
    for (const uint32_t token : plain.prompt) promptOff += !written_.contains(token);
    const std::array<Decoded, 3> same = decodes(listed);
    const char *names[] = {"anchors", "chosen rows over a repeating prompt", "a parity grammar"};
    for (size_t index = 0; index < same.size(); ++index) {
      std::printf("output keep-list %-36s tokens=%zu cycles=%u accepted=%u identical=%d\n", names[index],
                  same[index].tokens.size(), same[index].cycles, same[index].accepted,
                  same[index].tokens == expected[index].tokens);
      if (same[index].tokens != expected[index].tokens)
        fail(std::string("a list of the written tokens decodes ") + names[index] + " otherwise than the full head");
    }
    float largest = 0.0F;
    uint32_t finiteOff = 0;
    for (size_t row = 0; row < same[0].logits.size() && row < expected[0].logits.size(); ++row)
      for (uint32_t token = 0; token < vocabulary; ++token)
        if (written_.contains(token))
          largest = std::max(largest, std::abs(same[0].logits[row][token] - expected[0].logits[row][token]));
        else finiteOff += same[0].logits[row][token] != -infinity;
    std::printf("output keep-list logits: %zu rows, kept tokens within %g of the full head's, %u finite off the list, "
                "%u of %zu prompt tokens off the list\n",
                same[0].logits.size(), largest, finiteOff, promptOff, plain.prompt.size());
    if (same[0].logits.size() != expected[0].logits.size() || largest > 1e-3F || finiteOff)
      fail("a list's logits are not the full head's on it and -infinity off it");
    if (!promptOff) fail("the prompt holds no token off the list");

    // Its head computes no K/V: the cache namespace the full head's, though
    // its weights' manifest is another. Controls: another KV format names
    // another, and so does a change to a layer's image, not one to the head's.
    const std::vector<model::WeightFileRecord> records(listed.model().targetFiles().begin(),
                                                       listed.model().targetFiles().end());
    const auto changed = [&](std::string_view path) {
      std::vector<model::WeightFileRecord> other = records;
      require(std::ranges::count(other, path, &model::WeightFileRecord::relativePath) == 1,
              "the target has no image " + std::string(path));
      for (model::WeightFileRecord &record : other)
        if (record.relativePath == path) record.formats += " changed";
      return model::cacheFingerprint(other);
    };
    const std::string &cache = listed.model().cacheFingerprintSha256;
    std::printf("output keep-list cache namespace %s, the full head's %s, int8 KV's %s\n",
                listed.cacheNamespace().c_str(), full.cacheNamespace().c_str(),
                full.cacheNamespace(kv::Format::Int8).c_str());
    if (listed.cacheNamespace() != full.cacheNamespace() ||
        listed.model().manifestFingerprintSha256 == full.model().manifestFingerprintSha256)
      fail("a list keeps a cache of its own, or loads the full head's weights");
    if (full.cacheNamespace(kv::Format::Int8) == full.cacheNamespace() ||
        model::cacheFingerprint(records) != cache ||
        changed("target/layer-0.bin") == cache || changed("target/head.bin") != cache)
      fail("the cache namespace does not follow what computes K/V alone");

    // A restore point holds its blocks' K/V and a state of no bytes: one the
    // full head wrote restores under the list, and the list's under the full
    // head. A reply both decode alike writes the same bytes; swapped, a
    // follow-up resumed from the reply's last state decodes as from its own.
    Request first = plain;
    first.captures = true;
    const std::unique_ptr<model::Runtime> fullRuntime = full.runtime(), listedRuntime = listed.runtime();
    const Decoded fullReply = full.decode(*fullRuntime, first, Rows::Anchors);
    const Decoded listedReply = listed.decode(*listedRuntime, first, Rows::Anchors);
    require(fullReply.captured && listedReply.captured && fullReply.capturedAt == listedReply.capturedAt &&
                fullReply.tokens == listedReply.tokens,
            "a reply under the list captured other states or tokens");
    const uint32_t blocks = fullReply.capturedAt / kv::kPageTokens;
    uint64_t bytes = 0, differing = 0;
    const auto blockPairs = [&](const std::function<void(std::span<std::byte>, std::span<std::byte>)> &each) {
      for (uint32_t block = 0; block < blocks; ++block) {
        const auto ours = full.blockBytes(block), theirs = listed.blockBytes(block);
        for (size_t part = 0; part < ours.size(); ++part) each(ours[part], theirs[part]);
      }
    };
    blockPairs([&](std::span<std::byte> ours, std::span<std::byte> theirs) {
      bytes += ours.size();
      for (size_t at = 0; at < ours.size(); ++at) differing += ours[at] != theirs[at];
    });
    const auto swap = [&] {
      blockPairs([](std::span<std::byte> ours, std::span<std::byte> theirs) {
        std::swap_ranges(ours.begin(), ours.end(), theirs.begin());
      });
    };
    Request next{first.prompt};
    next.prompt.insert(next.prompt.end(), fullReply.tokens.begin(), fullReply.tokens.end());
    const std::vector<uint32_t> turn = novel(24, vocabulary, 36);
    next.prompt.insert(next.prompt.end(), turn.begin(), turn.end());
    next.ignoreStops = true;
    const auto resumed = [&](Harness &harness, model::Runtime &runtime, const Decoded &reply) {
      Request request = next;
      request.resume = reply.captured;
      request.resumeAt = reply.capturedAt;
      return harness.decode(runtime, request, Rows::Anchors).tokens;
    };
    swap();
    const std::vector<uint32_t> fullSwapped = resumed(full, *fullRuntime, fullReply);
    const std::vector<uint32_t> listedSwapped = resumed(listed, *listedRuntime, listedReply);
    swap();
    const std::vector<uint32_t> fullOwn = resumed(full, *fullRuntime, fullReply);
    const std::vector<uint32_t> listedOwn = resumed(listed, *listedRuntime, listedReply);
    // A cold prefill's tokens up to where the resumed decode parts from them,
    // a near tie of its logits (kNearTie): the reply's K/V, which its decode
    // wrote, rounds otherwise than a prefill's (run's follow-ups).
    const auto parting = [&](Harness &harness, model::Runtime &runtime, const std::vector<uint32_t> &tokens) {
      const Decoded cold = harness.decode(runtime, next, Rows::Anchors);
      const auto at = static_cast<size_t>(std::ranges::mismatch(cold.tokens, tokens).in1 - cold.tokens.begin());
      if (at == cold.tokens.size() && at == tokens.size()) return std::pair<size_t, float>{at, 0.0F};
      if (at >= std::min(cold.tokens.size(), tokens.size()))
        return std::pair{at, std::numeric_limits<float>::infinity()};
      return std::pair{at, cold.logits[at][cold.tokens[at]] - cold.logits[at][tokens[at]]};
    };
    const auto [fullAt, fullGap] = parting(full, *fullRuntime, fullSwapped);
    const auto [listedAt, listedGap] = parting(listed, *listedRuntime, listedSwapped);
    std::printf("output keep-list restore point of %u blocks: %llu bytes, %llu differ between the heads; resumed "
                "from the other head's as from its own: full %d list %d; as a cold prefill up to token %zu/%zu, "
                "then %g/%g below its best\n",
                blocks, static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(differing),
                fullSwapped == fullOwn, listedSwapped == listedOwn, fullAt, listedAt, fullGap, listedGap);
    if (!blocks || differing || fullSwapped != fullOwn || listedSwapped != listedOwn)
      fail("a restore point written under one head decodes otherwise under the other");
    if (!(fullGap <= kNearTie) || !(listedGap <= kNearTie))
      fail("a follow-up resumed across heads parts from a cold prefill past a near tie");
  }

  // The list without a token the plain decode writes: never written, the
  // tokens before it the full head's, in its place the best listed token of
  // the full head's logits, and the decode goes on to its limit. Nor over a
  // prompt that repeats the token, whose lookup chains propose it.
  {
    // A token it first writes some tokens in.
    const std::vector<uint32_t> &tokens = expected[0].tokens;
    auto found = tokens.begin() + 8;
    while (found != tokens.end() && (required.contains(*found) || std::find(tokens.begin(), found, *found) != found))
      ++found;
    require(found != tokens.end(), "the plain decode writes no new token past its eighth");
    const uint32_t removed = *found;
    const auto first = static_cast<size_t>(found - expected[0].tokens.begin());
    std::set<uint32_t> kept = written_;
    kept.erase(removed);
    Harness listed(metallib, {}, false, "-output-keep-removed", {}, keepList(kept));
    const std::unique_ptr<model::Runtime> own = listed.runtime();
    const Decoded other = listed.decode(*own, plain, Rows::Anchors);
    const std::vector<float> &logits = expected[0].logits[first];
    uint32_t best = *kept.begin();
    for (const uint32_t token : kept)
      if (logits[token] > logits[best]) best = token;
    const bool prefix = other.tokens.size() > first &&
                        std::equal(other.tokens.begin(), other.tokens.begin() + first, expected[0].tokens.begin());
    std::printf("output keep-list without token %u (the full head's token %zu): tokens=%zu written=%td "
                "prefix=%d then %u, the full head's best listed %u\n",
                removed, first, other.tokens.size(), std::ranges::count(other.tokens, removed), prefix,
                prefix ? other.tokens[first] : ~0u, best);
    if (std::ranges::count(other.tokens, removed)) fail("a token off the list was written");
    if (other.tokens.size() != expected[0].tokens.size()) fail("the decode without a token stopped short");
    if (!prefix || (other.tokens[first] != best && logits[best] - logits[other.tokens[first]] > kNearTie))
      fail("the decode without a token does not go on with the best listed one");
    if (!prefix || other.logits[first][removed] != -infinity) fail("the removed token has a logit");
    std::vector<uint32_t> phrase = novel(12, vocabulary, 34);
    phrase[5] = removed;
    std::vector<uint32_t> prompt;
    for (uint32_t repeat = 0; repeat < 20; ++repeat) prompt.insert(prompt.end(), phrase.begin(), phrase.end());
    const Decoded looked = listed.decode(*own, Request{prompt, true}, Rows::Chosen);
    std::printf("output keep-list without token %u, a prompt repeating it: tokens=%zu cycles=%u proposed=%u "
                "accepted=%u written=%td off the list=%td\n",
                removed, looked.tokens.size(), looked.cycles, looked.proposed, looked.accepted,
                std::ranges::count(looked.tokens, removed),
                std::ranges::count_if(looked.tokens, [&](uint32_t token) { return !kept.contains(token); }));
    if (looked.tokens.size() != kAnswer ||
        std::ranges::any_of(looked.tokens, [&](uint32_t token) { return !kept.contains(token); }))
      fail("a prompt that repeats a token off the list has it or another off the list written");
  }
  std::filesystem::remove_all(lists);
  return failures;
}

// A prompt chunk's last layer computes its last row alone
// (QwenTarget::planOutputRows): the row's logits are those of the same row
// computed with every row of its chunk, a chunk of that row alone after a
// command of the rows before it, under the vocabulary's head and under an
// output keep-list's; a prompt before, across and past the sliding window.
// The one-row chunk's layers round otherwise than the prompt's (their plans
// are a row's): the two part by up to 0.21 of a logit (M3 Pro; a build that
// plans no output rows parts by the same), where another row's logits lie
// whole logits away. Each line holds the logits' hashes, which a build that
// plans no output rows prints the same.
constexpr float kSplitRounding = 1.0F;

int runLastRows(const char *metallib) {
  int failures = 0;
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / ("gemma4-decode-test-" + std::to_string(getpid()) + "-rows-list.txt");
  Harness full(metallib);
  const uint32_t vocabulary = full.vocabulary();
  // Three tokens of four, and the ones every list holds.
  std::set<uint32_t> kept(full.layoutOf().stopTokens.tokens().begin(), full.layoutOf().stopTokens.tokens().end());
  for (uint32_t token = 0; token < vocabulary; ++token)
    if (token % 4 != 3) kept.insert(token);
  {
    std::ofstream file(path);
    file << "# splash-keep-list v1 vocab=" << vocabulary << '\n';
    for (const uint32_t token : kept) file << token << '\n';
  }
  Harness listed(metallib, {}, false, "-rows-keep", {}, path);
  const auto hash = [](const std::vector<float> &row) {
    uint64_t value = 1469598103934665603ULL;
    for (const float logit : row)
      for (uint32_t bits = std::bit_cast<uint32_t>(logit), byte = 0; byte < 4; ++byte)
        value = (value ^ (bits >> (8 * byte) & 255U)) * 1099511628211ULL;
    return static_cast<unsigned long long>(value);
  };
  const float infinity = std::numeric_limits<float>::infinity();
  for (const uint32_t count : {48u, 300u, kWindow - 40, kWindow + 376}) {
    const std::vector<uint32_t> prompt = novel(count, vocabulary, 41 + count);
    std::vector<float> head;
    for (Harness *harness : {&full, &listed}) {
      const bool list = harness == &listed;
      const std::unique_ptr<model::Runtime> own = harness->runtime();
      const std::vector<float> whole = harness->promptLogits(*own, prompt, false);
      const std::vector<float> again = harness->promptLogits(*own, prompt, false);
      const std::vector<float> split = harness->promptLogits(*own, prompt, true);
      // The largest distance of the split's finite logits, the tokens off
      // the list that hold a logit, and how far the list's are from the
      // vocabulary head's.
      // and from the row before's, the logits of the prompt without its last
      // token.
      const std::vector<float> before =
          harness->promptLogits(*own, std::vector<uint32_t>(prompt.begin(), prompt.end() - 1), false);
      float apart = 0.0F, heads = 0.0F, other = 0.0F;
      uint32_t finiteOff = 0;
      for (uint32_t token = 0; token < vocabulary; ++token) {
        if (list && !kept.contains(token)) {
          finiteOff += whole[token] != -infinity || split[token] != -infinity;
          continue;
        }
        apart = std::max(apart, std::abs(whole[token] - split[token]));
        other = std::max(other, std::abs(whole[token] - before[token]));
        if (list) heads = std::max(heads, std::abs(whole[token] - head[token]));
      }
      const auto best = [](const std::vector<float> &row) { return std::ranges::max_element(row) - row.begin(); };
      std::printf("last rows %-10s prompt=%-4u whole=%016llx again=%016llx split=%016llx apart=%g token=%td/%td "
                  "the row before=%g off the list=%u from the full head=%g\n",
                  list ? "keep-list" : "full head", count, hash(whole), hash(again), hash(split), apart, best(whole),
                  best(split), other, finiteOff, heads);
      if (whole != again) {
        std::printf("FAILED: last rows: a prompt of %u tokens prefilled twice gives other logits\n", count);
        ++failures;
      }
      if (!(apart <= kSplitRounding && other > kSplitRounding)) {
        std::printf("FAILED: last rows: a prompt of %u tokens' last row computed alone is not the row computed with "
                    "every row of its chunk (%s)\n",
                    count, list ? "keep-list" : "full head");
        ++failures;
      }
      if (finiteOff || heads > 1e-3F) {
        std::printf("FAILED: last rows: a list's logits are not the full head's on it and -infinity off it\n");
        ++failures;
      }
      if (!list) head = whole;
    }
  }
  std::filesystem::remove(path);
  return failures;
}

// A decode of the anchors alone (a 300-token prompt's prefill, then 32
// one-row steps) on `harness`'s own runtime.
Decoded plainDecode(Harness &harness, uint32_t answer = 32, uint32_t promptTokens = 300) {
  const std::unique_ptr<model::Runtime> runtime = harness.runtime();
  Request request{novel(promptTokens, harness.vocabulary(), 5)};
  request.ignoreStops = true;
  return harness.decode(*runtime, request, Rows::Anchors, answer);
}

// FNV-1a of a plain decode's tokens and logits' bytes: `gemma4-decode
// METALLIB digest` prints the small Gemma 4's, its own routing's, so that a
// build compares bit for bit with another (the one before
// --experts-per-token's).
uint64_t decodeDigest(const Decoded &decoded) {
  uint64_t hash = 1469598103934665603ULL;
  const auto add = [&](const void *data, size_t bytes) {
    for (size_t at = 0; at < bytes; ++at) hash = (hash ^ static_cast<const uint8_t *>(data)[at]) * 1099511628211ULL;
  };
  add(decoded.tokens.data(), decoded.tokens.size() * sizeof(uint32_t));
  for (const std::vector<float> &row : decoded.logits) add(row.data(), row.size() * sizeof(float));
  return hash;
}

// GPU seconds of a plain decode's dispatches, each its own command
// (BackendInstrumentation's dispatch profiling): all, the routed experts'
// (moe_*: selection, grouping, gather, expert passes) and the selection's.
struct DecodeTime final {
  double total = 0.0, experts = 0.0, selection = 0.0;
};
DecodeTime profiledDecode(Harness &harness, uint32_t answer) {
  metal::BackendInstrumentation::setDispatchProfiling(harness.backend(), true);
  (void)plainDecode(harness, answer, 8);
  metal::BackendInstrumentation::setDispatchProfiling(harness.backend(), false);
  DecodeTime time;
  for (const metal::DispatchTiming &dispatch : metal::BackendInstrumentation::takeDispatchProfile(harness.backend())) {
    time.total += dispatch.gpuSeconds;
    if (dispatch.pipelineName.starts_with("moe_")) time.experts += dispatch.gpuSeconds;
    if (dispatch.pipelineName.starts_with("moe_route_select")) time.selection += dispatch.gpuSeconds;
  }
  return time;
}

// --experts-per-token and --expert-weight-scale (model::servedExperts) on a
// sibling of the small Gemma 4 of 32 experts, 8 a token, as the 26B-A4B's
// 128 and 8: the model's own count, raw or mass, decodes bit for bit as the
// model's routing and keeps its cache; 4 raw and 4 mass decode other logits
// than it and than each other, each with a cache of its own; 12 and 16 decode
// to their end, finite. Refusals: another target, a count past 16 or the
// experts. Each prints a decode cycle's GPU time and the routed experts'
// share of it, its 8-token prompt's prefill taken out.
int runExperts(const char *metallib) {
  int failures = 0;
  const auto fail = [&](const std::string &message) {
    std::printf("FAILED: experts %s\n", message.c_str());
    ++failures;
  };
  model::Gemma4Layout wide = Harness::layout();
  wide.experts = 32;
  wide.expertsPerToken = 8;
  struct Served final {
    const char *name;
    uint32_t experts;
    bool mass;
  };
  const std::vector<Served> runs{{"model's 8", 0, false}, {"8 raw", 8, false}, {"8 mass", 8, true},
                                 {"4 raw", 4, false},      {"4 mass", 4, true}, {"12 raw", 12, false},
                                 {"12 mass", 12, true},    {"16 raw", 16, false}, {"16 mass", 16, true}};
  std::map<std::string, Decoded> decoded;
  std::map<std::string, std::string> namespaces;
  for (const Served &served : runs) {
    Harness harness(metallib, {}, false, "-experts-" + std::to_string(served.experts) + (served.mass ? "m" : "r"), {},
                    {}, wide, served.experts, served.mass);
    if (served.experts == 0) {
      // Refusals, by the model's descriptor.
      const model::ModelDescriptor &descriptor = harness.model().descriptor;
      for (const auto &[experts, what] : std::vector<std::pair<uint32_t, std::string>>{{17, "17"}, {33, "33"}}) {
        bool refused = false;
        try {
          (void)model::servedExperts(descriptor, experts, false);
        } catch (const std::invalid_argument &) {
          refused = true;
        }
        if (!refused) fail(what + " experts a token of 32 were served");
      }
      bool otherRefused = false;
      try {
        (void)model::servedExperts(model::ModelDescriptor{}, 4, false);
      } catch (const std::invalid_argument &) {
        otherRefused = true;
      }
      if (!otherRefused) fail("another target than Gemma 4's took --experts-per-token");
      if (!(model::servedExperts(descriptor, 8, true).target == descriptor.target) ||
          !(model::servedExperts(descriptor, 0, true).target == descriptor.target))
        fail("the model's own count or mass alone changed its layout");
    }
    const ops::MoeShape shape = std::get<model::Gemma4Layout>(harness.model().descriptor.target).moeBlockShape();
    Decoded &own = decoded[served.name] = plainDecode(harness);
    namespaces[served.name] = harness.cacheNamespace();
    const bool finite = std::ranges::all_of(own.logits, [](const std::vector<float> &row) {
      return std::ranges::all_of(row, [](float value) { return std::isfinite(value); });
    });
    if (own.tokens.size() != 32 || !finite) fail(std::string(served.name) + " decoded no 32 tokens of finite logits");
    // A cycle's time: a decode of 33 tokens' less one of 1, over the 32 cycles between.
    (void)profiledDecode(harness, 1);
    const DecodeTime one = profiledDecode(harness, 1), more = profiledDecode(harness, 33);
    const double cycle = (more.total - one.total) / 32, experts = (more.experts - one.experts) / 32,
                 selection = (more.selection - one.selection) / 32;
    std::printf("experts %-9s served %2u a token, mass ranks %u: digest %016llx, cycle %.1f us, routed experts "
                "%.1f us (%.1f%%, selection %.1f us)\n",
                served.name, shape.expertsPerToken, shape.massRanks,
                static_cast<unsigned long long>(decodeDigest(own)), cycle * 1e6, experts * 1e6,
                cycle > 0 ? experts / cycle * 100 : 0.0, selection * 1e6);
  }
  const auto same = [&](const char *a, const char *b) {
    return decoded[a].tokens == decoded[b].tokens && decoded[a].logits == decoded[b].logits;
  };
  // Where logits part: the first row (the prompt's prefill) and the decode's.
  const auto parts = [&](const char *a, const char *b) {
    const auto &x = decoded[a].logits, &y = decoded[b].logits;
    return x.size() == y.size() && x.front() != y.front() &&
           std::ranges::any_of(std::views::iota(size_t{1}, x.size()), [&](size_t row) { return x[row] != y[row]; });
  };
  if (!same("model's 8", "8 raw") || !same("model's 8", "8 mass"))
    fail("the model's own count decodes other logits than its routing");
  if (namespaces["model's 8"] != namespaces["8 raw"] || namespaces["model's 8"] != namespaces["8 mass"])
    fail("the model's own count keeps a cache of its own");
  if (!parts("4 raw", "model's 8") || !parts("4 mass", "model's 8") || !parts("4 raw", "4 mass") ||
      !parts("16 raw", "16 mass"))
    fail("4 or 16 experts, raw or mass, decode the logits of another routing in prefill or decode");
  std::set<std::string> distinct;
  for (const auto &[name, space] : namespaces) distinct.insert(space);
  if (distinct.size() != runs.size() - 2) fail("a served routing shares another's cache");
  return failures;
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
    // A follow-up that renders back only the reply's first 40 tokens, which
    // end between its first two states, resumes at the first, the last page
    // it shares (Engine::publishStateBoundary keeps each state of no bytes),
    // and decodes as a cold decode of its prompt does. It reads the reply's
    // K/V below that state as the reply's decode wrote it, which the
    // follow-up above left alone and the cold decodes overwrite.
    const auto shared = static_cast<uint32_t>(first.prompt.size() + 40);
    Request partial{std::vector<uint32_t>(next.prompt.begin(), next.prompt.begin() + shared)};
    partial.prompt.insert(partial.prompt.end(), turn.begin(), turn.end());
    partial.ignoreStops = true;
    const bool between = reply.states.size() >= 2 && reply.states[0].first <= shared &&
                         reply.states[1].first > shared && shared - reply.states[0].first < kv::kPageTokens;
    Decoded partialFollowed;
    if (between) {
      Request resumedPartial = partial;
      resumedPartial.resume = reply.states[0].second;
      resumedPartial.resumeAt = reply.states[0].first;
      partialFollowed = harness.decode(*plain, resumedPartial, Rows::Anchors);
    }
    same(repeats ? "follow-up, repeated" : "follow-up, novel", "resumed", next,
         harness.decode(*plain, next, Rows::Anchors), followed);
    if (!between) {
      std::printf("FAILED: a reply's first two states do not hold %u between them\n", shared);
      ++failures;
      continue;
    }
    same(repeats ? "partial follow-up, repeated" : "partial follow-up, novel", "resumed", partial,
         harness.decode(*plain, partial, Rows::Anchors), partialFollowed);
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

// --ane-dense-ffn (ops::AneFfn::Shares::whole, runAneDense) on a sibling of Gemma 4 26B-A4B's dense FFN shapes,
// hidden 2816 and intermediate 2112 (padded to 2560 on the Neural Engine), gate and up af6g64 and down af8g64 as the
// live checkpoint's 6/8-bit planes, which the split stages as W8A8 or fp16 (--ane-dense-ffn-precision) at its
// start, each run in turn:
// - verify() passes: the Neural Engine's GELU-tanh dense FFN against Gemma4Ffn::addDense on the GPU within 10%
//   relative RMS for W8A8 (AneFfn's bound) and kAneFp16Error for fp16, the error and planned bytes printed;
// - a cold prompt, its dense FFN on the Neural Engine beside the experts on the GPU and joined before the layer's
//   output norms (Gemma4Target addPrefillLayer / addPrefillExperts), for chunks of 128 (the least), 300, 1100 and
//   1536 rows, each command split: layer 1's K/V, projections of layer 0's normed output, lies within kAneKvError
//   relative RMS of the GPU alone's and not at the GPU's bits; layer 2's K/V and the last row's logits, past
//   attention over perturbed rows, are finite, their distance printed, not bounded: the seeded model's attention
//   moves them by rounding alone (kNearTie);
// - below the least rows (setRows 512, a chunk of 300) and for a chunk of one row the GPU alone runs: bit for bit.
// Runs on the Neural Engine. No timing is taken.
constexpr double kAneKvError = 0.05;
// The oQ3e checkpoint's dense FFN planes: gate and up af6g64, down af8g64; the rest 4-bit.
std::pair<uint32_t, uint32_t> aneDenseBits(const std::string &module) {
  if (module.ends_with("mlp.down_proj")) return {8, 64};
  if (module.ends_with("mlp.gate_proj") || module.ends_with("mlp.up_proj")) return {6, 64};
  return {4, 64};
}
// The most --ane-dense-ffn-precision fp16's dense FFN may differ from the GPU's in verify(): int8 leaves 2.17% on
// these shapes, fp16's rounding alone far less.
constexpr double kAneFp16Error = 0.01;
int runAneDense(const char *metallib, bool fp16) {
  int failures = 0;
  const char *precision = fp16 ? "fp16" : "w8a8";
  const auto fail = [&](const std::string &message) {
    std::printf("FAILED: ane dense ffn %s %s\n", precision, message.c_str());
    ++failures;
  };
  model::Gemma4Layout shaped = Harness::layout();
  shaped.hiddenSize = 2816;
  shaped.intermediateSize = 2112;
  Harness harness(metallib, {}, false, "-ane-dense", {}, {}, shaped, 0, false, aneDenseBits);
  // As a start with the flag sets it up: the engine's model of the split, prepared and verified.
  const engine::AneFfnModel whole = engine::aneFfnModel(harness.backend(), harness.model(), harness.operators(),
                                                        kv::Format::BFloat16, "test", {}, true, fp16);
  if (!whole.unsupported.empty()) {
    fail("a whole split refuses the layers: " + whole.unsupported);
    return failures;
  }
  const ops::AneFfn::Shares shares{whole.units, 0, true, fp16};
  engine::AneFfnPrepared prepared = whole.prepare(shares, {ops::AneFfn::kLeastWholeRows, 0}, false);
  const std::unique_ptr<ops::AneFfn> split = std::move(prepared.split);
  const double bound = fp16 ? kAneFp16Error : 0.10;
  std::printf("gemma4-decode ane %s: verify %.3f%% relative RMS of the dense FFN against the GPU's (bound %.0f%%), "
              "%u units, %llu planned bytes\n",
              precision, 100.0 * prepared.error, 100.0 * bound, shares.oneStep,
              static_cast<unsigned long long>(whole.plannedBytes(whole.units)));
  if (!(prepared.error <= bound)) fail("verify " + std::to_string(prepared.error) + " past its bound");

  const std::unique_ptr<model::Runtime> gpu = harness.runtime(), ane = harness.runtime();
  ane->setAneFfn(split.get());
  // The relative RMS of `got` from `expected`, printed; a failure past `bound`, none checked at 0.
  const auto compare = [&](const std::string &what, const std::vector<float> &expected, const std::vector<float> &got,
                           double bound) {
    if (got.size() != expected.size()) {
      fail(what + ": sizes differ");
      return 1.0;
    }
    double difference = 0.0, magnitude = 0.0;
    bool finite = true;
    for (size_t i = 0; i < got.size(); ++i) {
      finite &= std::isfinite(got[i]);
      difference += (double(got[i]) - expected[i]) * (double(got[i]) - expected[i]);
      magnitude += double(expected[i]) * expected[i];
    }
    const double relative = std::sqrt(difference / magnitude);
    const bool argmax = std::ranges::max_element(got) - got.begin() == std::ranges::max_element(expected) - expected.begin();
    std::printf("gemma4-decode ane %s: %s %.3f%% relative RMS from the GPU alone's (bound %s), argmax %s\n",
                precision, what.c_str(), 100.0 * relative, bound ? (std::to_string(100.0 * bound) + "%").c_str() : "none",
                argmax ? "same" : "differs");
    if (!finite) fail(what + ": not finite");
    if (bound && !(relative <= bound)) fail(what + ": " + std::to_string(relative) + " from the GPU's");
    return relative;
  };
  // Lane 0's keys and values of layer `layer` over the prompt's last window (its sliding pages wrap), as bf16
  // values. Layer 1's are projections of layer 0's normed output, whose dense FFN ran on the Neural Engine, past its
  // output norms, with no attention over a perturbed row between; layer 2's come after layer 1's attention over them,
  // as the logits come after more.
  const auto kv = [&](uint32_t rows, uint32_t layer) {
    std::vector<float> values;
    for (uint32_t position = rows > kWindow ? rows - kWindow : 0; position < rows; position += kv::kPageTokens) {
      const auto spans = harness.pages().layerSpans(harness.lanePage(layer, position), layer);
      for (const std::span<std::byte> bytes : {spans[0], spans[1]})
        for (size_t i = 0; i + 1 < bytes.size(); i += 2)
          values.push_back(std::bit_cast<float>((uint32_t(bytes[i]) | uint32_t(bytes[i + 1]) << 8) << 16));
    }
    return values;
  };
  for (const uint32_t rows : {128U, 300U, 1100U, 1536U}) {
    const std::vector<uint32_t> prompt = novel(rows, harness.vocabulary(), rows);
    const uint64_t before = split->served().commands;
    const std::vector<float> gpuLogits = harness.promptLogits(*gpu, prompt, false), gpuKv1 = kv(rows, 1),
                             gpuKv2 = kv(rows, 2);
    const std::vector<float> aneLogits = harness.promptLogits(*ane, prompt, false), aneKv1 = kv(rows, 1),
                             aneKv2 = kv(rows, 2);
    const double kvError = compare(std::to_string(rows) + " rows layer 1 K/V", gpuKv1, aneKv1, kAneKvError);
    if (kvError == 0.0) fail(std::to_string(rows) + " rows: K/V the GPU alone's bits, so no dense FFN ran on the ANE");
    compare(std::to_string(rows) + " rows layer 2 K/V", gpuKv2, aneKv2, 0.0);
    compare(std::to_string(rows) + " rows logits", gpuLogits, aneLogits, 0.0);
    if (split->served().commands == before) fail(std::to_string(rows) + " rows: the Neural Engine ran no command");
    if (split->retired()) fail(std::to_string(rows) + " rows: the split stopped: " + split->reason());
  }
  // Below the least rows, and a one-row chunk: the GPU alone, bit for bit.
  split->setRows({512, 0});
  const uint64_t before = split->served().commands;
  const std::vector<uint32_t> prompt = novel(300, harness.vocabulary(), 7);
  for (const bool twoChunks : {false, true})
    if (harness.promptLogits(*gpu, prompt, twoChunks) != harness.promptLogits(*ane, prompt, twoChunks))
      fail(std::string("300 rows below the least 512") + (twoChunks ? ", in two chunks" : "") +
           ": not the GPU alone's bits");
  if (split->served().commands != before) fail("the Neural Engine ran a chunk below its least rows");
  std::printf("gemma4-decode ane %s: %llu commands, %llu evaluations on the Neural Engine\n", precision,
              static_cast<unsigned long long>(split->served().commands),
              static_cast<unsigned long long>(split->served().evaluations));
  return failures;
}

// --cpu-prefill (ops::CpuPrefill): the CPU takes the trailing columns of each layer's q | k | v beside the GPU, on the
// target of runAneDense:
// - each layer's projection alone, of random rows, 1,024, 1,391 and 2,048 of them, at the shares 0.05, 0.2 and 0.5: the
//   GPU's columns to the bit, the CPU's within kCpuKvError relative RMS;
// and in whole prefills, alone and beside the Neural Engine's dense FFN:
// - chunks of 1,024 (the least), 1,100, 1,391 and 1,536 rows: layer 0's K/V, projections of the same rows as the GPU
//   alone's, lies within kCpuKvError of it, one product a layer and none repeated; the last row's logits are finite,
//   their distance printed, not bounded (runAneDense);
// - two prompts of 700 rows in one command split; a chunk of 1,000 rows runs on the GPU alone, bit for bit;
// - a product that fails is computed again and lies within the same bound, and stops the split, after which every
//   chunk is the GPU alone's bits.
constexpr double kCpuKvError = 0.01;
int runCpuPrefill(const char *metallib) {
  int failures = 0;
  const auto fail = [&](const std::string &message) {
    std::printf("FAILED: cpu prefill %s\n", message.c_str());
    ++failures;
  };
  model::Gemma4Layout shaped = Harness::layout();
  shaped.hiddenSize = 2816;
  shaped.intermediateSize = 2112;
  Harness harness(metallib, {}, false, "-cpu-prefill", {}, {}, shaped, 0, false, aneDenseBits);
  const engine::AneFfnModel whole = engine::aneFfnModel(harness.backend(), harness.model(), harness.operators(),
                                                        kv::Format::BFloat16, "test", {}, true, false);
  const std::unique_ptr<ops::AneFfn> split =
      whole.prepare({whole.units, 0, true, false}, {ops::AneFfn::kLeastWholeRows, 0}, false).split;
  const auto distance = [&](const std::string &what, const std::vector<float> &expected, const std::vector<float> &got) {
    double difference = 0.0, magnitude = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      if (!std::isfinite(got[i])) {
        fail(what + ": not finite");
        return 1.0;
      }
      difference += (double(got[i]) - expected.at(i)) * (double(got[i]) - expected[i]);
      magnitude += double(expected[i]) * expected[i];
    }
    return std::sqrt(difference / magnitude);
  };
  // Lane 0's keys and values of layer 0 over the prompt's last window (runAneDense).
  const auto kv = [&](uint32_t rows) {
    std::vector<float> values;
    for (uint32_t position = rows > kWindow ? rows - kWindow : 0; position < rows; position += kv::kPageTokens) {
      const auto spans = harness.pages().layerSpans(harness.lanePage(0, position), 0);
      for (const std::span<std::byte> bytes : {spans[0], spans[1]})
        for (size_t i = 0; i + 1 < bytes.size(); i += 2)
          values.push_back(std::bit_cast<float>((uint32_t(bytes[i]) | uint32_t(bytes[i + 1]) << 8) << 16));
    }
    return values;
  };
  const uint32_t layers = harness.layoutOf().layers;
  // The projection itself, of rows of random values: the GPU's columns to the bit, the CPU's within kCpuKvError.
  {
    const auto &gemma = std::get<model::Gemma4Weights>(harness.model().target);
    const ops::Linear &linear = harness.operators().linear();
    std::vector<const ops::Projection *> projections;
    for (const model::Gemma4LayerWeights &layer : gemma.layers) projections.push_back(&layer.mixer.inputProjection);
    const auto buffer = [&](uint64_t bytes) {
      metal::MetalBuffer made =
          harness.backend().allocateBuffer(std::max<uint64_t>(bytes, 16), metal::BufferStorage::Shared, "cpu prefill test");
      std::memset(made.contents(), 0, made.sizeBytes());
      return made;
    };
    for (const double share : {0.05, 0.2, 0.5}) {
      ops::CpuPrefill own(harness.backend(), harness.operators().decodeLinear(), projections, share);
      for (uint32_t layer = 0; layer < layers; ++layer)
        for (const uint32_t rows : {1024U, 1391U, 2048U}) {
          const ops::Projection &projection = *projections[layer];
          const uint32_t width = projection.inputSize, columns = projection.outputSize;
          const uint64_t stored = ops::prefillStorageRows(rows);
          const metal::MetalBuffer input = buffer(stored * width * 2), whole = buffer(stored * columns * 2),
                                   split = buffer(stored * columns * 2);
          std::mt19937 random(rows + layer);
          std::normal_distribution<float> normal(0.0F, 4.0F);
          auto *const values = static_cast<uint16_t *>(input.contents());
          for (uint64_t i = 0; i < uint64_t{rows} * width; ++i)
            values[i] = uint16_t(std::bit_cast<uint32_t>(normal(random)) >> 16);
          const ops::LinearScratchSize size = linear.scratchSize(projection.shape(), rows);
          const ops::LinearScratch scratch{.input = buffer(size.input), .sums = buffer(size.sums),
                                           .partials = buffer(size.partials), .counters = buffer(size.counters)};
          metal::CommandGraph graph;
          linear.addProjection(graph, input, projection, whole, rows, scratch);
          own.add(graph, linear, layer, input, split, rows, scratch);
          static_cast<void>(harness.backend().submitCommandAsync(graph.command()).wait());
          const auto *const a = static_cast<const uint16_t *>(whole.contents());
          const auto *const b = static_cast<const uint16_t *>(split.contents());
          double difference = 0.0, magnitude = 0.0;
          uint32_t first = columns;
          for (uint32_t row = 0; row < rows; ++row)
            for (uint32_t column = 0; column < columns; ++column) {
              const uint64_t at = uint64_t{row} * columns + column;
              if (a[at] == b[at]) continue;
              first = std::min(first, column);
            }
          for (uint32_t row = 0; row < rows; ++row)
            for (uint32_t column = first; column < columns; ++column) {
              const uint64_t at = uint64_t{row} * columns + column;
              const double expected = std::bit_cast<float>(uint32_t{a[at]} << 16);
              const double got = std::bit_cast<float>(uint32_t{b[at]} << 16);
              difference += (got - expected) * (got - expected), magnitude += expected * expected;
            }
          const double error = std::sqrt(difference / magnitude);
          std::printf("gemma4-decode cpu projection %u x %u, share %.2f, %u rows: columns from %u differ, %.4f%% "
                      "relative RMS\n",
                      columns, width, share, rows, first, 100.0 * error);
          if (first < columns * (1.0 - share) - 64 || first > columns * (1.0 - share) + 64)
            fail("the columns that differ are not the CPU's");
          if (!(error <= kCpuKvError)) fail("a projection's columns are " + std::to_string(error) + " from the GPU's");
        }
      if (own.retired() || own.served().repeated) fail("a projection's product was repeated: " + own.reason());
      std::printf("gemma4-decode cpu projection, share %.2f: %llu products in %.1f ms\n", share,
                  static_cast<unsigned long long>(own.served().products), own.served().milliseconds);
    }
  }
  for (const bool ane : {false, true}) {
    const std::unique_ptr<model::Runtime> gpu = harness.runtime();
    if (ane) gpu->setAneFfn(split.get());
    for (const double share : {0.2, 0.5}) {
      const std::unique_ptr<model::Runtime> cpu = harness.runtime(model::VerifyRows::Auto, {}, share);
      if (ane) cpu->setAneFfn(split.get());
      ops::CpuPrefill &own = *model::RuntimeInstrumentation::cpuPrefill(*cpu);
      const std::string name = std::string(ane ? "beside the ANE" : "alone") + ", share " + std::to_string(share).substr(0, 3);
      std::printf("gemma4-decode cpu %s: %llu bytes\n", name.c_str(), static_cast<unsigned long long>(own.bytes()));
      const auto check = [&](uint32_t rows, bool splits, bool repeats) {
        const std::string what = name + ", " + std::to_string(rows) + " rows";
        const std::vector<uint32_t> prompt = novel(rows, harness.vocabulary(), rows);
        const ops::CpuPrefill::Served before = own.served();
        const std::vector<float> gpuLogits = harness.promptLogits(*gpu, prompt, false), gpuKv = kv(rows);
        const std::vector<float> cpuLogits = harness.promptLogits(*cpu, prompt, false), cpuKv = kv(rows);
        const ops::CpuPrefill::Served after = own.served();
        const double kvError = distance(what, gpuKv, cpuKv), logitError = distance(what, gpuLogits, cpuLogits);
        std::printf("gemma4-decode cpu %s: layer 0 K/V %.4f%%, logits %.3f%% relative RMS from the GPU alone's, %llu "
                    "products, %llu repeated\n",
                    what.c_str(), 100.0 * kvError, 100.0 * logitError,
                    static_cast<unsigned long long>(after.products - before.products),
                    static_cast<unsigned long long>(after.repeated - before.repeated));
        if (after.products - before.products != (splits ? layers : 0)) fail(what + ": not a product a layer it splits");
        if ((after.repeated != before.repeated) != repeats) fail(what + ": repeated products other than the failed one");
        if (!(kvError <= kCpuKvError)) fail(what + ": K/V " + std::to_string(kvError) + " from the GPU's");
        // The Neural Engine repeats its bits, so the runs without a share are one another's beside it too.
        if (!splits && (gpuLogits != cpuLogits || gpuKv != cpuKv)) fail(what + ": not the GPU alone's bits");
      };
      for (const uint32_t rows : {1024U, 1100U, 1391U, 1536U}) check(rows, true, false);
      check(1000, false, false);
      {
        const std::array<std::vector<uint32_t>, 2> prompts{novel(700, harness.vocabulary(), 41),
                                                           novel(700, harness.vocabulary(), 42)};
        const uint64_t before = own.served().products;
        const auto expected = harness.pairLogits(*gpu, prompts), got = harness.pairLogits(*cpu, prompts);
        std::printf("gemma4-decode cpu %s, two prompts of 700 rows: logits %.3f%% and %.3f%%\n", name.c_str(),
                    100.0 * distance(name, expected[0], got[0]), 100.0 * distance(name, expected[1], got[1]));
        if (own.served().products - before != layers) fail(name + ": two prompts in one command did not split");
      }
      if (own.retired()) fail(name + ": stopped: " + own.reason());
      own.failNext();
      // Its first layer's product fails, the split stops as the command is already encoded, and the command's others run.
      check(1024, true, true);
      if (!own.retired()) fail(name + ": a failed product did not stop the split");
      check(1100, false, false);
    }
  }
  return failures;
}

// --ane-attention (ops::AneAttention) in whole prefills over INT8 K/V, on a target of five layers whose second and
// fourth attend the whole history, alone and beside the Neural Engine's dense FFN:
// - prompts of 5,145 to 18,433 tokens in chunks on and off the edges of the pieces, a prompt resumed from a state and
//   two prompts whose chunks alternate: the K/V of the layer after the first shared attention lies within
//   kAttentionKvError of the GPU alone's, the logits are finite, their distance printed, not bounded (runAneDense);
// - two prompts in one command, and a chunk of fewer rows than the split takes, are the GPU alone's bits;
// - a failed evaluation runs its command again: the bits of the GPU alone (or beside the dense FFN), which every later
//   prompt keeps.
constexpr double kAttentionKvError = 0.05;
int runAneAttention(const char *metallib) {
  int failures = 0;
  const auto fail = [&](const std::string &message) {
    std::printf("FAILED: ane attention %s\n", message.c_str());
    ++failures;
  };
  model::Gemma4Layout shaped = Harness::layout();
  shaped.nativeContextTokens = 32768;
  shaped.layers = 5;
  shaped.slidingLayers = 0b10101;
  shaped.hiddenSize = 2816;
  shaped.intermediateSize = 2112;
  constexpr uint32_t kLane = 18 * 1024 + 512;
  Harness harness(metallib, {}, false, "-ane-attention", {}, {}, shaped, 0, false, aneDenseBits, {}, {},
                  kv::Format::Int8, kLane);
  const engine::AneFfnModel whole = engine::aneFfnModel(harness.backend(), harness.model(), harness.operators(),
                                                        kv::Format::Int8, "test", {}, true, false);
  const std::unique_ptr<ops::AneFfn> dense =
      whole.prepare({whole.units, 0, true, false}, {ops::AneFfn::kLeastWholeRows, 0}, false).split;
  const auto distance = [&](const std::string &what, const std::vector<float> &expected, const std::vector<float> &got) {
    double difference = 0.0, magnitude = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      if (!std::isfinite(got.at(i))) {
        fail(what + ": not finite");
        return 1.0;
      }
      difference += (double(got[i]) - expected[i]) * (double(got[i]) - expected[i]);
      magnitude += double(expected[i]) * expected[i];
    }
    return std::sqrt(difference / magnitude);
  };
  // Lane 0's keys of layer 2 over its last window, each code times its token's scale.
  const auto kv = [&](uint32_t tokens) {
    std::vector<float> values;
    for (uint32_t position = (tokens - kWindow / 2) / kv::kPageTokens * kv::kPageTokens; position < tokens;
         position += kv::kPageTokens) {
      const auto spans = harness.pages().layerSpans(harness.lanePage(2, position), 2);
      for (uint32_t row = 0; row < 8 * kv::kPageTokens; ++row) {
        if (position + row % kv::kPageTokens >= tokens) continue;
        float scale = 0.0F;
        std::memcpy(&scale, spans[SPLASH_KV_KEY_SCALES].data() + row * sizeof scale, sizeof scale);
        for (uint32_t d = 0; d < 256; ++d)
          values.push_back(scale * float(int8_t(spans[SPLASH_KV_KEYS][uint64_t{row} * 256 + d])));
      }
    }
    return values;
  };
  const auto chunks = [](uint32_t tokens, uint32_t first, uint32_t rows, uint32_t from = 0) {
    Harness::Commands commands;
    for (uint32_t at = from, count = first; at < tokens; at += count, count = rows)
      commands.push_back({{0U, count = std::min(count, tokens - at)}});
    return commands;
  };
  for (const bool beside : {false, true}) {
    const std::string name = beside ? "beside the dense FFN" : "alone";
    const std::unique_ptr<model::Runtime> gpu = harness.runtime(),
                                          ane = harness.runtime(model::VerifyRows::Auto, {}, 0.0, true);
    if (beside) gpu->setAneFfn(dense.get()), ane->setAneFfn(dense.get());
    ops::AneAttention *const own = model::RuntimeInstrumentation::aneAttention(*ane);
    if (!own || model::RuntimeInstrumentation::aneAttention(*gpu)) {
      fail(name + ": the runtime asked for the split alone has it");
      return failures;
    }
    // `pieces`: the evaluations the prompt's commands take; 0: the GPU's bits.
    const auto check = [&](const std::string &what, const std::vector<std::vector<uint32_t>> &prompts,
                           const Harness::Commands &commands, uint64_t pieces, const Harness::Kept &resume = {}) {
      const auto expected = harness.commandLogits(*gpu, prompts, commands, resume);
      const std::vector<float> gpuKv = kv(uint32_t(prompts[0].size()));
      const uint64_t before = own->served().pieces;
      const auto got = harness.commandLogits(*ane, prompts, commands, resume);
      const std::vector<float> aneKv = kv(uint32_t(prompts[0].size()));
      const uint64_t took = own->served().pieces - before;
      const double kvError = distance(what, gpuKv, aneKv);
      std::string logits;
      for (size_t lane = 0; lane < got.size(); ++lane)
        logits += (lane ? " and " : "") + std::to_string(100.0 * distance(what, expected[lane], got[lane])) + "%";
      std::printf("gemma4-decode ane attention %s, %s: %llu pieces, layer 2 K %.3f%%, logits %s relative RMS\n",
                  name.c_str(), what.c_str(), static_cast<unsigned long long>(took), 100.0 * kvError, logits.c_str());
      if (took != pieces) fail(name + ", " + what + ": not the pieces its histories hold");
      if (!pieces && (got != expected || gpuKv != aneKv)) fail(name + ", " + what + ": not the GPU's bits");
      if (!(kvError <= kAttentionKvError)) fail(name + ", " + what + ": K/V " + std::to_string(kvError));
    };
    const auto prompt = [&](uint32_t tokens, uint32_t seed) {
      return std::vector<std::vector<uint32_t>>{novel(tokens, harness.vocabulary(), seed)};
    };
    // The seeded model's own measure: the GPU alone's distance from itself with the chunks cut elsewhere, whose
    // attention parts by its rounding alone.
    for (const uint32_t tokens : {6144U, 18433U}) {
      const auto whole = harness.commandLogits(*gpu, prompt(tokens, 2), chunks(tokens, 2048, 2048));
      const std::vector<float> wholeKv = kv(tokens);
      const auto cut = harness.commandLogits(*gpu, prompt(tokens, 2), chunks(tokens, 1500, 2048));
      std::printf("gemma4-decode ane attention %s, control: the GPU alone in other chunks of %u tokens: layer 2 K "
                  "%.3f%%, logits %.3f%% relative RMS\n",
                  name.c_str(), tokens, 100.0 * distance("control", wholeKv, kv(tokens)),
                  100.0 * distance("control", whole[0], cut[0]));
    }
    own->force(4);
    // Two layers, a piece each for the chunk after 4,121 tokens.
    check("5145 tokens in chunks of 1024 after 25", prompt(5145, 1), chunks(5145, 25, 1024), 2);
    check("6144 tokens in chunks of 2048", prompt(6144, 2), chunks(6144, 2048, 2048), 2);
    check("18433 tokens in chunks of 2048", prompt(18433, 3), chunks(18433, 2048, 2048), 2 * (2 * (1 + 2 + 3) + 4));
    check("10000 tokens in chunks of 1391", prompt(10000, 4), chunks(10000, 1391, 1391), 2 * (1 + 1 + 1 + 2));
    {
      Harness::Kept kept{};
      const auto tokens = prompt(9000, 5);
      const std::vector<std::vector<uint32_t>> head{std::vector(tokens[0].begin(), tokens[0].begin() + 2048)};
      static_cast<void>(harness.commandLogits(*gpu, head, chunks(2048, 2048, 2048), {}, &kept));
      check("9000 tokens resumed at 2048", tokens, chunks(9000, 1100, 2048, 2048), 2 * (1 + 1), kept);
    }
    {
      std::vector<std::vector<uint32_t>> two{prompt(8192, 6)[0], prompt(7000, 7)[0]};
      check("two prompts whose chunks alternate", two,
            {{{0, 2048}}, {{1, 2048}}, {{0, 2048}}, {{1, 2048}}, {{0, 2048}}, {{1, 1500}}, {{0, 2048}}, {{1, 1404}}},
            2 * (2 + 2));
      check("two prompts in one command", {prompt(5120, 8)[0], prompt(5120, 9)[0]},
            {{{0, 1024}, {1, 1024}}, {{0, 1024}, {1, 1024}}, {{0, 1024}, {1, 1024}}, {{0, 1024}, {1, 1024}},
             {{0, 1024}, {1, 1024}}}, 0);
    }
    check("5000 tokens in chunks of 1000", prompt(5000, 10), chunks(5000, 1000, 1000), 0);
    // The pieces the rates give: any, the first one chosen before the GPU's rate is known.
    own->force({});
    const uint64_t before = own->served().pieces;
    static_cast<void>(harness.commandLogits(*ane, prompt(18433, 3), chunks(18433, 2048, 2048)));
    std::printf("gemma4-decode ane attention %s, by the rates: %llu pieces, %.1f ms a piece, %.2f us a token of 2048 "
                "rows on the GPU\n",
                name.c_str(), static_cast<unsigned long long>(own->served().pieces - before),
                own->pieceMilliseconds(2048), 2048e3 * own->tokenMilliseconds());
    own->force(4);
    if (own->retired()) fail(name + ": stopped: " + own->reason());
    own->failNext();
    check("a failed evaluation", prompt(8192, 11), chunks(8192, 2048, 2048), 0);
    if (!own->retired()) fail(name + ": a failed evaluation did not stop the split");
    if (dense->retired()) fail(name + ": a failed evaluation stopped the dense FFN's split");
    check("a stopped split", prompt(8192, 12), chunks(8192, 2048, 2048), 0);
  }
  return failures;
}

// --ane-dense-ffn's start on Gemma 4 26B-A4B's own geometry and quantization layout (seeded values): its 30
// layers (full attention every sixth from 5), hidden 2816, dense intermediate 2112, gate and up af6g64 and down
// af8g64 (the oQ3e checkpoint's config.json), through the engine's model of the split (engine::aneFfnModel) as a
// start with the flag builds it:
// - whole, W8A8 and fp16: supported, 5 units of 512 channels (2112 padded to 2560), 30 layers, no calibration, planned
//   bytes printed, fp16's more than W8A8's and less than twice;
// - not whole: refused with a reason, not thrown (a split's GPU part runs SiLU FFNs alone).
// No command runs on the GPU or the Neural Engine.
int runAneDenseStartup(const char *metallib) {
  int failures = 0;
  const auto fail = [&](const std::string &message) {
    std::printf("FAILED: ane dense ffn startup %s\n", message.c_str());
    ++failures;
  };
  model::Gemma4Layout real = Harness::layout();
  const model::Gemma4Layout gemma;
  real.layers = gemma.layers;
  real.slidingLayers = gemma.slidingLayers;
  real.hiddenSize = gemma.hiddenSize;
  real.intermediateSize = gemma.intermediateSize;
  Harness harness(metallib, {}, false, "-ane-dense-startup", {}, {}, real, 0, false, aneDenseBits);
  try {
    std::array<uint64_t, 2> planned{};
    for (const bool fp16 : {false, true}) {
      const char *precision = fp16 ? "fp16" : "w8a8";
      const engine::AneFfnModel whole = engine::aneFfnModel(harness.backend(), harness.model(), harness.operators(),
                                                            kv::Format::BFloat16, "test", {}, true, fp16);
      if (!whole.dense || !whole.unsupported.empty()) {
        fail(std::string(precision) + " whole: refused: " + whole.unsupported);
        continue;
      }
      planned[fp16] = whole.plannedBytes(whole.units);
      if (whole.units != 5 || whole.layers != 30 || !planned[fp16] || whole.recall || whole.remember ||
          !whole.prepare)
        fail(std::string(precision) + " whole: units " + std::to_string(whole.units) + ", layers " +
             std::to_string(whole.layers));
      std::printf("gemma4-decode ane startup %s: whole split of %u units over %u layers, %llu planned bytes\n",
                  precision, whole.units, whole.layers, static_cast<unsigned long long>(planned[fp16]));
    }
    // fp16 doubles the value surfaces; the scales and the partial output stay.
    if (!(planned[1] > planned[0] && planned[1] < 2 * planned[0]))
      fail("fp16's planned bytes " + std::to_string(planned[1]) + " against w8a8's " + std::to_string(planned[0]));
    const engine::AneFfnModel split = engine::aneFfnModel(harness.backend(), harness.model(), harness.operators(),
                                                          kv::Format::BFloat16, "test", {}, false);
    if (split.unsupported.empty()) fail("not whole: a split by units took the GELU dense FFN");
  } catch (const std::exception &error) {
    fail(std::string("threw: ") + error.what());
  }
  return failures;
}

// An organ's values (ops/Organ.hpp): A [width][rank], b [rank], B [rank][width], mu and sd [width] or none,
// E_vocab [vocab][rank] or none.
struct OrganValues final {
  uint32_t rank = 0;
  std::vector<float> a, b, bOut, mu, sd, eVocab;
};

float bf16Rounded(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  return std::bit_cast<float>((bits + 0x7fffU + (bits >> 16 & 1U)) & 0xffff0000U);
}

// Seeded values: A and B uniform in +-scale, b uniform in [low, high], mu and sd where `standardized`.
OrganValues seededOrgan(uint32_t width, uint32_t rank, float scale, float low, float high, bool standardized,
                        uint32_t seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F), bias(low, high), spread(0.5F, 2.0F);
  OrganValues organ{.rank = rank};
  for (uint64_t at = 0; at < uint64_t{width} * rank; ++at) organ.a.push_back(unit(random) * 3.0F / std::sqrt(float(width)));
  for (uint32_t at = 0; at < rank; ++at) organ.b.push_back(bias(random));
  for (uint64_t at = 0; at < uint64_t{width} * rank; ++at) organ.bOut.push_back(unit(random) * scale);
  if (standardized)
    for (uint32_t at = 0; at < width; ++at) {
      organ.mu.push_back(unit(random) * 0.1F);
      organ.sd.push_back(spread(random));
    }
  return organ;
}

// The organ as cortex-<run>/organ.safetensors under `directory`, its extra tensors `more` beside it.
std::filesystem::path writeOrgan(const std::filesystem::path &directory, const std::string &run,
                                 const OrganValues &organ, uint32_t width,
                                 std::vector<test::SyntheticTensor> more = {}) {
  const auto f32 = [](const std::string &name, std::vector<uint64_t> shape, const std::vector<float> &values) {
    std::vector<uint8_t> bytes(values.size() * sizeof(float));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return test::SyntheticTensor{name, "F32", std::move(shape), std::move(bytes)};
  };
  std::vector<test::SyntheticTensor> tensors{f32("A", {width, organ.rank}, organ.a), f32("b", {organ.rank}, organ.b),
                                             f32("B", {organ.rank, width}, organ.bOut)};
  if (!organ.mu.empty()) {
    tensors.push_back(f32("mu", {width}, organ.mu));
    tensors.push_back(f32("sd", {width}, organ.sd));
  }
  if (!organ.eVocab.empty())
    tensors.push_back(f32("E_vocab", {organ.eVocab.size() / organ.rank, organ.rank}, organ.eVocab));
  tensors.insert(tensors.end(), more.begin(), more.end());
  const std::filesystem::path path = directory / ("cortex-" + run) / "organ.safetensors";
  test::writeSyntheticShard(path, tensors);
  return path;
}

// The organs of docs/organs.md in double precision: each organ's fire scores of a row and the rows after them, the
// writes of the organs not `observe`d added to h, then rounded to bf16 as the engine stores them. A token-gated
// organ adds E_vocab's row of the row's input token in `tokens` to z (organ_z), none for a token past its rows.
std::vector<float> referenceOrgans(const std::vector<OrganValues> &organs, const std::vector<bool> &observe,
                                   const std::vector<float> &h, uint32_t width, std::vector<std::vector<double>> &z,
                                   const std::vector<uint32_t> &tokens = {}) {
  const size_t rows = h.size() / width;
  std::vector<float> result = h;
  z.assign(rows * organs.size(), {});
  for (size_t row = 0; row < rows; ++row) {
    const float *x = h.data() + row * width;
    double squares = 0.0;
    for (uint32_t c = 0; c < width; ++c) squares += double(x[c]) * x[c];
    const double inverseRms = 1.0 / std::sqrt(squares / width + 1e-6);
    std::vector<double> write(width, 0.0);
    bool writes = false;
    for (size_t o = 0; o < organs.size(); ++o) {
      const OrganValues &organ = organs[o];
      std::vector<double> &scores = z[row * organs.size() + o];
      for (uint32_t k = 0; k < organ.rank; ++k) {
        double sum = organ.b[k];
        for (uint32_t c = 0; c < width; ++c) {
          const double r = organ.mu.empty() ? x[c] * inverseRms : (x[c] - double(organ.mu[c])) / organ.sd[c];
          sum += r * organ.a[uint64_t{c} * organ.rank + k];
        }
        if (!organ.eVocab.empty() && tokens.at(row) < organ.eVocab.size() / organ.rank)
          sum += organ.eVocab[uint64_t{tokens[row]} * organ.rank + k];
        scores.push_back(sum);
        if (sum > 0.0 && !observe[o]) {
          writes = true;
          for (uint32_t c = 0; c < width; ++c) write[c] += sum * organ.bOut[uint64_t{k} * width + c];
        }
      }
    }
    if (writes)
      for (uint32_t c = 0; c < width; ++c) result[row * width + c] = bf16Rounded(float(x[c] + write[c]));
  }
  return result;
}

// The rows `h` (bf16 values) after the organs of `set` on the GPU, each row's input token in `tokens` (none: no
// token buffer), and the set's counts.
std::vector<float> gpuOrgans(metal::MetalBackend &backend, const ops::OrganSet &set, const std::vector<float> &h,
                             uint32_t width, const std::vector<uint32_t> &tokens = {}) {
  const auto rows = static_cast<uint32_t>(h.size() / width);
  const metal::MetalBuffer buffer =
      backend.allocateBuffer(h.size() * sizeof(uint16_t), metal::BufferStorage::Shared, "organ test rows");
  auto *values = static_cast<uint16_t *>(buffer.contents());
  for (size_t at = 0; at < h.size(); ++at) values[at] = static_cast<uint16_t>(std::bit_cast<uint32_t>(h[at]) >> 16);
  metal::MetalBuffer tokenBuffer;
  if (!tokens.empty()) {
    tokenBuffer = backend.allocateBuffer(tokens.size() * sizeof(uint32_t), metal::BufferStorage::Shared,
                                         "organ test tokens");
    std::memcpy(tokenBuffer.contents(), tokens.data(), tokens.size() * sizeof(uint32_t));
  }
  metal::CommandGraph graph;
  set.add(graph, buffer, rows, tokenBuffer);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  std::vector<float> result(h.size());
  for (size_t at = 0; at < h.size(); ++at) result[at] = std::bit_cast<float>(uint32_t{values[at]} << 16);
  return result;
}

// --organs and --organs-observe (runOrgans):
// - The organ kernel computes the threshold form (referenceOrgans): several organs, of the
//   rms and the standardized input, on random rows, within a bf16 rounding of the reference; a row no writing organ
//   fires in is its h bit for bit, and so is every row under organs with B = 0 or that only observe; the counts are
//   the reference's fires but where a score lies within rounding of 0.
// - With SPLASH_ORGAN_FILE=PATH, a trained organ file through the engine's loader, as trained and with b moved to
//   fire in about half the rows, against the reference.
// - The small Gemma 4 decodes with observing organs as without, tokens and logits bit for bit, and counts their fires;
//   so does a writing organ that never fires, and one that fires everywhere with B = 0 decodes the same tokens; one
//   that fires with a large B decodes others. A soft-gate file, a misshapen one and a missing one are refused.
// - Token gates (E_vocab): the kernel against the reference with each row's input token, a gate of one token firing
//   at its rows alone, a gate of zeros and an organ of none bit for bit the organs without; through the engine an
//   observing gate fires at the head rows of its token alone, and a writing one leaves the logits before them.
int runOrgans(const char *metallib) {
  int failures = 0;
  const auto fail = [&](const std::string &message) {
    std::printf("FAILED: organs %s\n", message.c_str());
    ++failures;
  };
  const std::filesystem::path directory =
      std::filesystem::temp_directory_path() / ("gemma4-decode-test-" + std::to_string(getpid()) + "-organs");
  std::filesystem::create_directories(directory);
  {
    metal::MetalBackend backend(metallib);
    constexpr uint32_t kWidth = 2816, kRows = 37;
    std::mt19937 random(7);
    std::normal_distribution<float> normal(0.0F, 2.0F);
    std::vector<float> h(uint64_t{kWidth} * kRows);
    for (float &value : h) value = bf16Rounded(normal(random));
    // Scores of a spread about 1.7 (rms input) and 3.5 (standardized): each organ fires in some rows, not all.
    const std::vector<OrganValues> organs{seededOrgan(kWidth, 4, 0.05F, -4.0F, -2.5F, false, 1),
                                          seededOrgan(kWidth, 3, 0.05F, -9.0F, -6.0F, true, 2),
                                          seededOrgan(kWidth, 2, 0.05F, -3.0F, -1.5F, false, 3)};
    const std::vector<bool> observe{false, false, true};
    std::vector<ops::OrganTensors> tensors;
    for (size_t o = 0; o < organs.size(); ++o)
      tensors.push_back({.path = "organ" + std::to_string(o), .run = "r", .rank = organs[o].rank,
                         .observe = observe[o], .a = organs[o].a, .b = organs[o].b, .bOut = organs[o].bOut,
                         .mu = organs[o].mu, .sd = organs[o].sd});
    const ops::OrganSet set(backend, tensors, kWidth);
    std::vector<std::vector<double>> z;
    const std::vector<float> expected = referenceOrgans(organs, observe, h, kWidth, z);
    const std::vector<float> got = gpuOrgans(backend, set, h, kWidth);
    const std::vector<uint64_t> counts = set.counts();
    uint32_t unwritten = 0, unchanged = 0, near = 0, written = 0;
    double largest = 0.0;
    std::vector<uint64_t> fired(organs.size());
    uint64_t anyFired = 0;
    for (uint32_t row = 0; row < kRows; ++row) {
      bool any = false, writes = false, close = false;
      for (size_t o = 0; o < organs.size(); ++o) {
        const std::vector<double> &scores = z[row * organs.size() + o];
        const bool fires = std::ranges::any_of(scores, [](double score) { return score > 0.0; });
        close = close || std::ranges::any_of(scores, [](double score) { return std::abs(score) < 1e-4; });
        fired[o] += fires;
        any = any || fires;
        writes = writes || (fires && !observe[o]);
      }
      anyFired += any;
      near += close;
      const size_t first = uint64_t{row} * kWidth;
      const bool same = std::memcmp(got.data() + first, h.data() + first, kWidth * sizeof(float)) == 0;
      if (!writes) {
        ++unwritten;
        unchanged += same;
      }
      for (uint32_t c = 0; c < kWidth; ++c) {
        written += got[first + c] != h[first + c];
        const double scale = std::max(1.0, std::abs(double(expected[first + c])));
        largest = std::max(largest, std::abs(double(got[first + c]) - expected[first + c]) / scale);
      }
    }
    std::printf("organs kernel: %u rows of %u, fired %llu/%llu/%llu (reference %llu/%llu/%llu), any %llu "
                "(reference %llu), %u rows unwritten (%u bit for bit), %u near 0, %u values changed, largest error "
                "%.3g\n",
                kRows, kWidth, static_cast<unsigned long long>(counts[2]), static_cast<unsigned long long>(counts[3]),
                static_cast<unsigned long long>(counts[4]), static_cast<unsigned long long>(fired[0]),
                static_cast<unsigned long long>(fired[1]), static_cast<unsigned long long>(fired[2]),
                static_cast<unsigned long long>(counts[1]), static_cast<unsigned long long>(anyFired), unwritten,
                unchanged, near, written, largest);
    if (counts[0] != kRows) fail("the kernel counts " + std::to_string(counts[0]) + " rows of " + std::to_string(kRows));
    if (!near && (counts[1] != anyFired || counts[2] != fired[0] || counts[3] != fired[1] || counts[4] != fired[2]))
      fail("the kernel's fires are not the reference's");
    if (unchanged != unwritten) fail("a row no writing organ fired in changed");
    if (largest > 1.0 / 128) fail("the kernel's rows lie past a bf16 rounding of the reference's");
    if (!fired[0] || fired[0] == kRows || !unwritten || unwritten == kRows || !written)
      fail("the seeded organs fire in every row or none: the test shows nothing");
    // B = 0 and observing alone: every row bit for bit, though they fire.
    for (const bool zeroB : {true, false}) {
      std::vector<ops::OrganTensors> silent = tensors;
      for (ops::OrganTensors &organ : silent) {
        if (zeroB) std::ranges::fill(organ.bOut, 0.0F);
        organ.observe = !zeroB;
      }
      const ops::OrganSet quiet(backend, silent, kWidth);
      const bool same = gpuOrgans(backend, quiet, h, kWidth) == h;
      std::printf("organs kernel %s: rows bit for bit=%d, fired %llu\n", zeroB ? "B = 0" : "observing",
                  same, static_cast<unsigned long long>(quiet.counts()[1]));
      if (!same || !quiet.counts()[1]) fail(std::string(zeroB ? "B = 0" : "observing") + " organs changed a row");
    }
    // Token gates (E_vocab, organ_z's E): each row's input token of 16 ids, one past them, which takes no bias.
    {
      constexpr uint32_t kVocab = 16, kToken = 5;
      std::mt19937 draw(9);
      std::vector<uint32_t> tokens(kRows);
      for (uint32_t &token : tokens) token = draw() % kVocab;
      tokens[0] = kToken;
      tokens[1] = kVocab + 3;
      const auto keyRows = static_cast<uint64_t>(std::ranges::count(tokens, kToken));
      const auto tensorsOf = [](const std::vector<OrganValues> &values, const std::vector<bool> &observing) {
        std::vector<ops::OrganTensors> result;
        for (size_t o = 0; o < values.size(); ++o)
          result.push_back({.path = "gated" + std::to_string(o), .run = "r", .rank = values[o].rank,
                            .observe = observing[o], .a = values[o].a, .b = values[o].b, .bOut = values[o].bOut,
                            .mu = values[o].mu, .sd = values[o].sd, .eVocab = values[o].eVocab});
        return result;
      };
      const auto worst = [&](const std::vector<float> &left, const std::vector<float> &right) {
        double largest = 0.0;
        for (size_t at = 0; at < left.size(); ++at)
          largest = std::max(largest, std::abs(double(left[at]) - right[at]) / std::max(1.0, std::abs(double(right[at]))));
        return largest;
      };
      // keyed: b about -60 never fires alone; E_vocab's row of kToken lifts every score by 100, the others lie in +-1.
      OrganValues keyed = seededOrgan(kWidth, 4, 0.05F, -61.0F, -59.0F, false, 21);
      std::uniform_real_distribution<float> small(-1.0F, 1.0F);
      for (uint32_t token = 0; token < kVocab; ++token)
        for (uint32_t k = 0; k < keyed.rank; ++k) keyed.eVocab.push_back(token == kToken ? 100.0F : small(draw));
      for (const bool observing : {false, true}) {
        const ops::OrganSet set(backend, tensorsOf({keyed}, {observing}), kWidth);
        std::vector<std::vector<double>> scores;
        const std::vector<float> want = referenceOrgans({keyed}, {observing}, h, kWidth, scores, tokens);
        const std::vector<float> engine = gpuOrgans(backend, set, h, kWidth, tokens);
        uint32_t exact = 0;
        for (uint32_t row = 0; row < kRows; ++row) {
          const bool changed =
              std::memcmp(engine.data() + uint64_t{row} * kWidth, h.data() + uint64_t{row} * kWidth, kWidth * 4) != 0;
          exact += changed == (!observing && tokens[row] == kToken);
        }
        const double error = worst(engine, want);
        std::printf("organs token gate %s: fired %llu of %u rows, rows of token %u %llu, rows written as the token "
                    "says %u of %u, largest error %.3g\n",
                    observing ? "observing" : "writing", static_cast<unsigned long long>(set.counts()[2]), kRows,
                    kToken, static_cast<unsigned long long>(keyRows), exact, kRows, error);
        if (set.counts()[2] != keyRows || exact != kRows || error > 1.0 / 128)
          fail(std::string("a token gate ") + (observing ? "observing" : "writing") +
               " fires elsewhere than at its token's rows");
      }
      // With an organ of no gate and a standardized one whose E_vocab spreads +-3, against the reference.
      OrganValues mixed = seededOrgan(kWidth, 3, 0.05F, -9.0F, -6.0F, true, 22);
      std::normal_distribution<float> spread(0.0F, 3.0F);
      for (uint32_t at = 0; at < kVocab * mixed.rank; ++at) mixed.eVocab.push_back(spread(draw));
      const std::vector<OrganValues> trio{keyed, mixed, organs[0]};
      const ops::OrganSet gated(backend, tensorsOf(trio, {false, false, false}), kWidth);
      std::vector<std::vector<double>> scores;
      const std::vector<float> want = referenceOrgans(trio, {false, false, false}, h, kWidth, scores, tokens);
      const std::vector<float> engine = gpuOrgans(backend, gated, h, kWidth, tokens);
      std::array<uint64_t, 3> reference{};
      bool close = false;
      for (uint32_t row = 0; row < kRows; ++row)
        for (size_t o = 0; o < trio.size(); ++o) {
          const std::vector<double> &rowScores = scores[row * trio.size() + o];
          reference[o] += std::ranges::any_of(rowScores, [](double score) { return score > 0.0; });
          close = close || std::ranges::any_of(rowScores, [](double score) { return std::abs(score) < 1e-4; });
        }
      const std::vector<uint64_t> fires = gated.counts();
      const double error = worst(engine, want);
      std::printf("organs token gates with one of none: fired %llu/%llu/%llu (reference %llu/%llu/%llu), largest "
                  "error %.3g\n",
                  static_cast<unsigned long long>(fires[2]), static_cast<unsigned long long>(fires[3]),
                  static_cast<unsigned long long>(fires[4]), static_cast<unsigned long long>(reference[0]),
                  static_cast<unsigned long long>(reference[1]), static_cast<unsigned long long>(reference[2]), error);
      if ((!close && (fires[2] != reference[0] || fires[3] != reference[1] || fires[4] != reference[2])) ||
          error > 1.0 / 128)
        fail("token-gated organs are not the reference's");
      if (!reference[1] || reference[1] == kRows) fail("the spread token gate fires in every row or none");
      // A gate of zeros is no gate, and an organ of none reads no token: both bit for bit the organs without.
      std::vector<OrganValues> zeroed = organs;
      for (OrganValues &organ : zeroed) organ.eVocab.assign(uint64_t{kVocab} * organ.rank, 0.0F);
      const ops::OrganSet zeroSet(backend, tensorsOf(zeroed, observe), kWidth);
      const bool zeroSame = gpuOrgans(backend, zeroSet, h, kWidth, tokens) == got && zeroSet.counts() == counts;
      const ops::OrganSet plainSet(backend, tensors, kWidth);
      const bool plainSame = gpuOrgans(backend, plainSet, h, kWidth, tokens) == got;
      std::printf("organs token gate of zeros: rows bit for bit=%d; no gate given tokens: rows bit for bit=%d\n",
                  zeroSame, plainSame);
      if (!zeroSame || !plainSame) fail("a gate of zeros or an organ of none changed a row");
      bool refused = false;
      try {
        static_cast<void>(gpuOrgans(backend, gated, h, kWidth));
      } catch (const std::logic_error &) {
        refused = true;
      }
      if (!refused) fail("a token-gated organ ran without input tokens");
    }
    // A trained organ file (SPLASH_ORGAN_FILE, dev/tools/organ_train.py's), read by the engine's loader: as it is,
    // and with its b moved so that about half the rows fire, against the reference on the same rows.
    if (const char *trained = std::getenv("SPLASH_ORGAN_FILE")) {
      const model::SafetensorsCheckpoint file(std::filesystem::path(trained).parent_path());
      const auto values = [&](const char *name) {
        const model::SourceTensor *tensor = file.find(name);
        std::vector<float> result(tensor ? tensor->bytes / 4 : 0);
        if (tensor) tensor->read(0, std::span(reinterpret_cast<uint8_t *>(result.data()), result.size() * 4));
        return result;
      };
      OrganValues organ{.a = values("A"), .b = values("b"), .bOut = values("B"), .mu = values("mu"), .sd = values("sd")};
      organ.rank = static_cast<uint32_t>(organ.b.size());
      std::vector<std::vector<double>> scores;
      static_cast<void>(referenceOrgans({organ}, {false}, h, kWidth, scores));
      std::vector<double> highest;
      for (const std::vector<double> &row : scores) highest.push_back(*std::ranges::max_element(row));
      std::ranges::sort(highest);
      OrganValues raised = organ;
      for (float &bias : raised.b) bias -= static_cast<float>(highest[highest.size() / 2]) - 0.05F;
      for (const auto &[name, weights, path] :
           {std::tuple{"as trained", organ, std::filesystem::path(trained)},
            std::tuple{"b moved to the median row", raised, writeOrgan(directory, "raised", raised, kWidth)}}) {
        const std::shared_ptr<const ops::OrganSet> set = model::loadOrgans(backend, {path}, {}, kWidth);
        const std::vector<float> want = referenceOrgans({weights}, {false}, h, kWidth, scores);
        const std::vector<float> engine = gpuOrgans(backend, *set, h, kWidth);
        uint64_t reference = 0;
        for (const std::vector<double> &row : scores) reference += *std::ranges::max_element(row) > 0.0;
        double worst = 0.0;
        for (size_t at = 0; at < h.size(); ++at)
          worst = std::max(worst, std::abs(double(engine[at]) - want[at]) / std::max(1.0, std::abs(double(want[at]))));
        std::printf("organs trained file %s: rank %u, fired %llu of %u rows (reference %llu), largest error %.3g\n",
                    name, weights.rank, static_cast<unsigned long long>(set->counts()[1]), kRows,
                    static_cast<unsigned long long>(reference), worst);
        if (set->counts()[1] != reference || worst > 1.0 / 128)
          fail(std::string("the trained file ") + name + " is not the reference's");
      }
    }
  }

  // Decodes of the small Gemma 4.
  Harness full(metallib);
  const uint32_t vocabulary = full.vocabulary(), width = full.layoutOf().hiddenSize;
  const Request plain{novel(48, vocabulary, 31), true};
  const Request repeating{repeated(240, 12, vocabulary, 32), true};
  const auto decodes = [&](Harness &harness, std::shared_ptr<const model::OrganTelemetry> *organs = nullptr) {
    const std::unique_ptr<model::Runtime> own = harness.runtime();
    std::array<Decoded, 2> result{harness.decode(*own, plain, Rows::Anchors),
                                  harness.decode(*own, repeating, Rows::Chosen)};
    if (organs) *organs = own->telemetry().organs;
    return result;
  };
  const std::array<Decoded, 2> expected = decodes(full);
  const auto bitwise = [](const Decoded &left, const Decoded &right) {
    if (left.tokens != right.tokens || left.logits.size() != right.logits.size()) return false;
    for (size_t row = 0; row < left.logits.size(); ++row)
      if (left.logits[row].size() != right.logits[row].size() ||
          std::memcmp(left.logits[row].data(), right.logits[row].data(), left.logits[row].size() * 4) != 0)
        return false;
    return true;
  };
  const auto largestLogit = [](const Decoded &left, const Decoded &right) {
    float largest = 0.0F;
    for (size_t row = 0; row < std::min(left.logits.size(), right.logits.size()); ++row)
      for (size_t token = 0; token < left.logits[row].size(); ++token)
        largest = std::max(largest, std::abs(left.logits[row][token] - right.logits[row][token]));
    return largest;
  };
  const std::filesystem::path always =
      writeOrgan(directory, "always", seededOrgan(width, 4, 0.5F, 5.0F, 6.0F, false, 11), width);
  const std::filesystem::path never =
      writeOrgan(directory, "never", seededOrgan(width, 4, 0.5F, -60.0F, -50.0F, true, 12), width);
  const std::filesystem::path zero =
      writeOrgan(directory, "zero", seededOrgan(width, 4, 0.0F, 5.0F, 6.0F, false, 13), width);
  const std::filesystem::path strong =
      writeOrgan(directory, "strong", seededOrgan(width, 4, 4.0F, 5.0F, 6.0F, false, 14), width);
  const auto run = [&](const std::string &name, std::vector<std::filesystem::path> applied,
                       std::vector<std::filesystem::path> observed,
                       std::shared_ptr<const model::OrganTelemetry> &organs) {
    Harness harness(metallib, {}, false, "-organs-" + name, {}, {}, Harness::layout(), 0, false, fourBits,
                    std::move(applied), std::move(observed));
    return decodes(harness, &organs);
  };
  {
    std::shared_ptr<const model::OrganTelemetry> organs;
    const std::array<Decoded, 2> observed = run("observe", {}, {always, never}, organs);
    const bool same = bitwise(observed[0], expected[0]) && observed[1].tokens == expected[1].tokens;
    std::printf("organs observing: tokens and logits bit for bit=%d; positions %llu, fired %llu (always %llu, never "
                "%llu), requests %llu with fire %llu\n",
                same, organs ? static_cast<unsigned long long>(organs->positionsSeen) : 0ULL,
                organs ? static_cast<unsigned long long>(organs->positionsFired) : 0ULL,
                organs ? static_cast<unsigned long long>(organs->organs.at(0).positionsFired) : 0ULL,
                organs ? static_cast<unsigned long long>(organs->organs.at(1).positionsFired) : 0ULL,
                organs ? static_cast<unsigned long long>(organs->requests) : 0ULL,
                organs ? static_cast<unsigned long long>(organs->requestsWithFire) : 0ULL);
    if (!same) fail("observing organs changed a decode");
    if (!organs || organs->organs.size() != 2 || !organs->organs[0].observe || organs->organs[0].run != "always" ||
        organs->organs[0].tokenGate || organs->organs[1].tokenGate ||
        !organs->positionsSeen || organs->organs[0].positionsFired != organs->positionsSeen ||
        organs->organs[1].positionsFired || organs->requests != 2 || organs->requestsWithFire != 2 ||
        organs->recent.size() != 2 || organs->requestPositions < expected[0].tokens.size() + expected[1].tokens.size())
      fail("observing organs' counts are not where they fired");
  }
  {
    std::shared_ptr<const model::OrganTelemetry> organs;
    const std::array<Decoded, 2> quiet = run("never", {never}, {}, organs);
    std::printf("organs writing, never firing: tokens and logits bit for bit=%d, largest logit change %g, fired %llu\n",
                bitwise(quiet[0], expected[0]) && quiet[1].tokens == expected[1].tokens,
                largestLogit(quiet[0], expected[0]), organs ? static_cast<unsigned long long>(organs->positionsFired) : 0ULL);
    if (quiet[0].tokens != expected[0].tokens || quiet[1].tokens != expected[1].tokens || !organs ||
        organs->positionsFired)
      fail("a writing organ that never fires changed the tokens");
  }
  {
    std::shared_ptr<const model::OrganTelemetry> organs;
    const std::array<Decoded, 2> zeroed = run("zero", {zero}, {}, organs);
    std::printf("organs writing B = 0, firing everywhere: tokens and logits bit for bit=%d, largest logit change %g\n",
                bitwise(zeroed[0], expected[0]) && zeroed[1].tokens == expected[1].tokens,
                largestLogit(zeroed[0], expected[0]));
    if (zeroed[0].tokens != expected[0].tokens || zeroed[1].tokens != expected[1].tokens || !organs ||
        organs->positionsFired != organs->positionsSeen)
      fail("a writing organ of B = 0 changed the tokens");
  }
  {
    std::shared_ptr<const model::OrganTelemetry> organs;
    const std::array<Decoded, 2> moved = run("strong", {strong}, {}, organs);
    size_t differ = 0;
    for (size_t at = 0; at < std::min(moved[0].tokens.size(), expected[0].tokens.size()); ++at)
      differ += moved[0].tokens[at] != expected[0].tokens[at];
    std::printf("organs writing a large B: %zu of %zu tokens differ\n", differ, expected[0].tokens.size());
    if (!differ) fail("a writing organ that fires everywhere with a large B changed no token");
  }
  // A token gate: E_vocab's row of one token lifts an organ that never fires alone. A plain decode's head rows take
  // as input token the prompt's last, then each token but the last. Observing, it fires at the rows of that token
  // alone, bit for bit the decode without; writing with a large B, the logits are the plain decode's bit for bit
  // up to its first such row, whose logits it changes.
  {
    std::vector<uint32_t> inputs{plain.prompt.back()};
    inputs.insert(inputs.end(), expected[0].tokens.begin(), expected[0].tokens.end() - 1);
    uint32_t key = inputs[1];
    for (size_t at = 1; at < inputs.size(); ++at)
      if (std::ranges::count(inputs, inputs[at]) > std::ranges::count(inputs, key)) key = inputs[at];
    const auto first = static_cast<size_t>(std::ranges::find(inputs, key) - inputs.begin());
    const auto keyRows = static_cast<uint64_t>(std::ranges::count(inputs, key));
    const auto gate = [&](const std::string &run, float scale, uint32_t seed) {
      OrganValues organ = seededOrgan(width, 4, scale, -61.0F, -59.0F, false, seed);
      organ.eVocab.assign(uint64_t{vocabulary} * organ.rank, 0.0F);
      std::fill_n(organ.eVocab.begin() + uint64_t{key} * organ.rank, organ.rank, 100.0F);
      return writeOrgan(directory, run, organ, width);
    };
    const auto gated = [&](const std::string &name, std::vector<std::filesystem::path> applied,
                           std::vector<std::filesystem::path> observed,
                           std::shared_ptr<const model::OrganTelemetry> &organs) {
      Harness harness(metallib, {}, false, "-organs-" + name, {}, {}, Harness::layout(), 0, false, fourBits,
                      std::move(applied), std::move(observed));
      const std::unique_ptr<model::Runtime> own = harness.runtime();
      const Decoded result = harness.decode(*own, plain, Rows::Anchors);
      organs = own->telemetry().organs;
      return result;
    };
    std::shared_ptr<const model::OrganTelemetry> organs;
    const Decoded observed = gated("gate-observe", {}, {gate("gate-observe", 0.5F, 17)}, organs);
    const model::OrganTelemetry::Request *request = organs && !organs->recent.empty() ? &organs->recent.back() : nullptr;
    std::printf("organs token gate observing: token %u, %zu head rows, %llu of its token (first %zu); request "
                "positions %llu, fired %llu; token_gate=%d; tokens and logits bit for bit=%d\n",
                key, inputs.size(), static_cast<unsigned long long>(keyRows), first,
                request ? static_cast<unsigned long long>(request->positions) : 0ULL,
                request ? static_cast<unsigned long long>(request->fired) : 0ULL,
                organs && !organs->organs.empty() && organs->organs[0].tokenGate, bitwise(observed, expected[0]));
    if (!request || request->positions != inputs.size() || request->fired != keyRows || !organs->organs[0].tokenGate ||
        !bitwise(observed, expected[0]))
      fail("an observing token gate fires elsewhere than at its token's head rows");
    if (keyRows == inputs.size()) fail("every head row takes the gate's token: the test shows nothing");
    const Decoded written = gated("gate-apply", {gate("gate-apply", 4.0F, 18)}, {}, organs);
    bool before = written.logits.size() > first;
    for (size_t row = 0; before && row < first; ++row)
      before = std::memcmp(written.logits[row].data(), expected[0].logits[row].data(),
                           expected[0].logits[row].size() * 4) == 0;
    const bool changed = written.logits.size() > first &&
                         std::memcmp(written.logits[first].data(), expected[0].logits[first].data(),
                                     expected[0].logits[first].size() * 4) != 0;
    std::printf("organs token gate writing: logits bit for bit before row %zu=%d, row %zu changed=%d, token_gate=%d\n",
                first, before, first, changed, organs && !organs->organs.empty() && organs->organs[0].tokenGate);
    if (!before || !changed) fail("a writing token gate changed other rows than its token's");
  }
  // With the MTP drafter, whose chains the target verifies in a step's rows and which reads the rows the organs
  // leave: observing organs and a writing one of B = 0 decode the same tokens from the same drafts.
  {
    const std::vector<test::SyntheticTensor> drafterTensors = tensors(drafter(
        Harness::layout(), 77, [](const std::string &, uint64_t, uint64_t) -> std::optional<double> { return std::nullopt; },
        0.5));
    const auto mtpDecode = [&](const std::string &name, std::vector<std::filesystem::path> applied,
                               std::vector<std::filesystem::path> observed) {
      Harness harness(metallib, drafterTensors, false, "-organs-mtp-" + name, {}, {}, Harness::layout(), 0, false,
                      fourBits, std::move(applied), std::move(observed));
      const std::unique_ptr<model::Runtime> own = harness.runtime();
      return harness.decode(*own, plain, Rows::Chosen);
    };
    const Decoded base = mtpDecode("base", {}, {});
    for (const auto &[name, applied, observed] :
         {std::tuple{"observing", std::vector<std::filesystem::path>{}, std::vector{always, never}},
          std::tuple{"B = 0", std::vector{zero}, std::vector<std::filesystem::path>{}}}) {
      const Decoded with = mtpDecode(name, applied, observed);
      std::printf("organs with MTP %s: tokens identical=%d, cycles %u/%u, proposed %u/%u, accepted %u/%u\n", name,
                  with.tokens == base.tokens, with.cycles, base.cycles, with.proposed, base.proposed, with.accepted,
                  base.accepted);
      if (with.tokens != base.tokens || with.proposed != base.proposed || with.accepted != base.accepted)
        fail(std::string("organs ") + name + " with the MTP drafter changed the decode");
    }
    if (!base.proposed) fail("the MTP decode proposed nothing: the test shows nothing");
  }
  // Refused files.
  for (const auto &[what, path, cause] : std::vector<std::tuple<std::string, std::filesystem::path, std::string>>{
           {"soft-gate", writeOrgan(directory, "soft", seededOrgan(width, 4, 0.1F, 0.0F, 0.0F, false, 15), width,
                                    {test::SyntheticTensor{"g", "F32", {width, 1}, {}}}),
            "soft-gate"},
           {"misshapen", writeOrgan(directory, "wide", seededOrgan(width * 2, 2, 0.1F, 0.0F, 0.0F, false, 16), width * 2),
            "are not"},
           {"misshapen token gate", writeOrgan(directory, "badgate", seededOrgan(width, 4, 0.1F, 0.0F, 0.0F, false, 19),
                                               width, {test::SyntheticTensor{"E_vocab", "F32", {8, 2}, std::vector<uint8_t>(64)}}),
            "E_vocab is not"},
           {"missing", directory / "cortex-none" / "organ.safetensors", "is not a .safetensors file"}}) {
    try {
      Harness refused(metallib, {}, false, "-organs-refused", {}, {}, Harness::layout(), 0, false, fourBits, {path});
      fail("a " + what + " organ loaded");
    } catch (const std::exception &error) {
      if (std::string(error.what()).find(cause) == std::string::npos) fail("the " + what + " refusal: " + error.what());
      else std::printf("organs refused %s: %s\n", what.c_str(), error.what());
    }
    std::filesystem::remove_all(std::filesystem::temp_directory_path() /
                                ("gemma4-decode-test-" + std::to_string(getpid()) + "-organs-refused"));
  }
  std::filesystem::remove_all(directory);
  return failures;
}

// An ec_dump shard read back (model/MtpDump.hpp): its version, records written, listed positions (version 2) and
// each record's hidden row (the record's first field).
struct DumpShard final {
  uint32_t version = 0;
  uint64_t written = 0;
  std::vector<uint32_t> at;
  std::vector<std::vector<uint16_t>> hidden;
};

DumpShard readDump(const std::filesystem::path &path, uint32_t width) {
  std::ifstream in(path, std::ios::binary);
  const std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  require(bytes.size() > 32 && std::string(bytes.data(), 8) == "ECMTPDMP", "an ec_dump shard starts with its magic");
  DumpShard shard;
  uint32_t headerBytes = 0;
  uint64_t data = 0;
  std::memcpy(&shard.version, bytes.data() + 8, 4);
  std::memcpy(&headerBytes, bytes.data() + 12, 4);
  std::memcpy(&data, bytes.data() + 16, 8);
  std::memcpy(&shard.written, bytes.data() + 24, 8);
  const std::string header(bytes.data() + 32, headerBytes);
  const auto number = [&](const std::string &key) {
    const size_t at = header.find("\"" + key + "\":");
    require(at != std::string::npos, "the shard's header names " + key);
    return std::stoull(header.substr(at + key.size() + 3));
  };
  const uint64_t records = number("positions"), recordBytes = number("record_bytes");
  if (const size_t list = header.find("\"at\":["); list != std::string::npos) {
    std::istringstream values(header.substr(list + 6, header.find(']', list) - list - 6));
    for (std::string value; std::getline(values, value, ',');) shard.at.push_back(std::stoul(value));
  }
  require(bytes.size() == data + records * recordBytes, "the shard holds its records");
  for (uint64_t record = 0; record < records; ++record) {
    std::vector<uint16_t> &row = shard.hidden.emplace_back(width);
    std::memcpy(row.data(), bytes.data() + data + record * recordBytes, uint64_t{width} * 2);
  }
  return shard;
}

// ec_dump on the small Gemma 4 with its MTP drafter (runDump):
// - A whole dump (version 1) and a hidden-only dump of listed positions (version 2, ModelRequest::mtpDumpPositions)
//   decode the tokens the plain decode does; the hidden-only shard holds the listed positions alone, in order, each
//   row bit for bit the whole shard's row of that position, over prompt batches past one storage buffer of rows.
// - Its rows take the final norm alone: under a writing organ that fires everywhere with a large B, and under an
//   observing one, they are the organ-free rows bit for bit, and an observing organ counts no dump row.
int runDump(const char *metallib) {
  int failures = 0;
  const auto fail = [&](const std::string &message) {
    std::printf("FAILED: dump %s\n", message.c_str());
    ++failures;
  };
  const std::filesystem::path directory =
      std::filesystem::temp_directory_path() / ("gemma4-decode-test-" + std::to_string(getpid()) + "-dump");
  std::filesystem::create_directories(directory);
  const std::vector<test::SyntheticTensor> drafterTensors = tensors(drafter(
      Harness::layout(), 77, [](const std::string &, uint64_t, uint64_t) -> std::optional<double> { return std::nullopt; },
      0.5));
  const uint32_t width = Harness::layout().hiddenSize;
  const std::filesystem::path always =
      writeOrgan(directory, "always", seededOrgan(width, 4, 0.5F, 5.0F, 6.0F, false, 11), width);
  const std::filesystem::path strong =
      writeOrgan(directory, "strong", seededOrgan(width, 4, 4.0F, 5.0F, 6.0F, false, 14), width);
  const auto decodeWith = [&](const std::string &name, std::vector<std::filesystem::path> applied,
                              std::vector<std::filesystem::path> observed, Request request,
                              std::shared_ptr<const model::OrganTelemetry> *organs = nullptr) {
    Harness harness(metallib, drafterTensors, false, "-dump-" + name, {}, {}, Harness::layout(), 0, false, fourBits,
                    std::move(applied), std::move(observed));
    const std::unique_ptr<model::Runtime> own = harness.runtime();
    Decoded decoded = harness.decode(*own, request, Rows::Chosen, 8);
    if (organs) *organs = own->telemetry().organs;
    return decoded;
  };
  Request plain{novel(300, Harness::layout().vocabularySize, 41), true};
  const std::vector<uint32_t> listed{0, 1, 31, 32, 63, 64, 65, 150, 299};
  Request whole = plain, hidden = plain;
  whole.dump = directory / "whole.mtpd";
  hidden.dump = directory / "hidden.mtpd";
  hidden.dumpPositions = listed;
  const Decoded base = decodeWith("plain", {}, {}, plain);
  const Decoded wholeDecode = decodeWith("whole", {}, {}, whole);
  const Decoded hiddenDecode = decodeWith("hidden", {}, {}, hidden);
  const DumpShard w = readDump(whole.dump, width), h = readDump(hidden.dump, width);
  uint32_t equal = 0;
  for (size_t i = 0; i < std::min(h.hidden.size(), listed.size()); ++i)
    equal += listed[i] < w.hidden.size() && h.hidden[i] == w.hidden[listed[i]];
  std::printf("dump whole: version %u, %llu of %zu positions; hidden-only: version %u, %llu records at %zu listed, "
              "%u rows bit for bit the whole shard's; tokens as plain: whole %d, hidden %d\n",
              w.version, static_cast<unsigned long long>(w.written), plain.prompt.size(), h.version,
              static_cast<unsigned long long>(h.written), listed.size(), equal, wholeDecode.tokens == base.tokens,
              hiddenDecode.tokens == base.tokens);
  if (w.version != 1 || w.written != plain.prompt.size()) fail("the whole shard is not every position's");
  if (h.version != 2 || h.written != listed.size() || h.at != listed || h.hidden.size() != listed.size())
    fail("the hidden-only shard does not hold the listed positions alone");
  if (equal != listed.size()) fail("a hidden-only row is not the whole shard's row of its position");
  if (wholeDecode.tokens != base.tokens || hiddenDecode.tokens != base.tokens) fail("a dump changed the decode");
  if (std::ranges::all_of(h.hidden, [&](const std::vector<uint16_t> &row) { return row == h.hidden[0]; }))
    fail("every listed row is the same: the test shows nothing");
  // Organs: the hidden-only rows are the organ-free ones; an observing organ counts no dump row.
  std::shared_ptr<const model::OrganTelemetry> plainSeen, dumpSeen;
  Request strongDump = hidden, observedDump = hidden;
  strongDump.dump = directory / "strong.mtpd";
  observedDump.dump = directory / "observed.mtpd";
  static_cast<void>(decodeWith("strong", {strong}, {}, strongDump));
  static_cast<void>(decodeWith("observe-plain", {}, {always}, plain, &plainSeen));
  static_cast<void>(decodeWith("observe-dump", {}, {always}, observedDump, &dumpSeen));
  const DumpShard s = readDump(strongDump.dump, width), o = readDump(observedDump.dump, width);
  const uint64_t seenPlain = plainSeen ? plainSeen->positionsSeen : 0, seenDump = dumpSeen ? dumpSeen->positionsSeen : 0;
  std::printf("dump under organs: writing rows bit for bit=%d, observing rows bit for bit=%d, observed positions %llu "
              "(plain %llu)\n",
              s.hidden == h.hidden, o.hidden == h.hidden, static_cast<unsigned long long>(seenDump),
              static_cast<unsigned long long>(seenPlain));
  if (s.hidden != h.hidden || o.hidden != h.hidden) fail("an organ changed a hidden-only row");
  if (!seenPlain || seenDump != seenPlain) fail("an observing organ counted dump rows");
  std::filesystem::remove_all(directory);
  return failures;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      const std::string_view only = argc == 3 ? argv[2] : "";
      if (argc != 2 && only != "mtp" && only != "keep" && only != "rows" && only != "experts" && only != "digest" &&
          only != "ane" && only != "ane-startup" && only != "ane-attention" && only != "cpu" && only != "organs" &&
          only != "dump") {
        std::cerr << "usage: gemma4-decode METALLIB "
                     "[mtp|keep|rows|experts|organs|dump|digest|ane|ane-startup|ane-attention|cpu]\n";
        return 2;
      }
      if (only == "ane-startup") {
        const int startup = runAneDenseStartup(argv[1]);
        std::printf("gemma4-decode ane dense FFN startup: %d failures\n", startup);
        return startup ? 1 : 0;
      }
      // The Neural Engine's dense FFN runs only when asked: the full run stays on the GPU.
      if (only == "ane") {
        const int ane = runAneDense(argv[1], false) + runAneDense(argv[1], true);
        std::printf("gemma4-decode ane dense FFN: %d failures\n", ane);
        return ane ? 1 : 0;
      }
      if (only == "ane-attention") {
        const int attention = runAneAttention(argv[1]);
        std::printf("gemma4-decode ane attention: %d failures\n", attention);
        return attention ? 1 : 0;
      }
      // The CPU's share of the prefill, beside the Neural Engine too.
      if (only == "cpu") {
        const int cpu = runCpuPrefill(argv[1]);
        std::printf("gemma4-decode CPU prefill: %d failures\n", cpu);
        return cpu ? 1 : 0;
      }
      if (only == "digest") {
        Harness harness(argv[1]);
        std::printf("gemma4-decode digest %016llx\n",
                    static_cast<unsigned long long>(decodeDigest(plainDecode(harness))));
        return 0;
      }
      const bool all = argc == 2;
      const int mtp = all || only == "mtp" ? runMtp(argv[1]) : 0;
      if (all || only == "mtp") std::printf("gemma4-decode MTP: %d failures\n", mtp);
      const int keep = all || only == "keep" ? runOutputKeep(argv[1]) : 0;
      if (all || only == "keep") std::printf("gemma4-decode output keep-list: %d failures\n", keep);
      const int rows = all || only == "rows" ? runLastRows(argv[1]) : 0;
      if (all || only == "rows") std::printf("gemma4-decode last rows: %d failures\n", rows);
      const int experts = all || only == "experts" ? runExperts(argv[1]) : 0;
      if (all || only == "experts") std::printf("gemma4-decode served experts: %d failures\n", experts);
      const int organs = all || only == "organs" ? runOrgans(argv[1]) : 0;
      if (all || only == "organs") std::printf("gemma4-decode organs: %d failures\n", organs);
      const int dump = all || only == "dump" ? runDump(argv[1]) : 0;
      if (all || only == "dump") std::printf("gemma4-decode ec_dump: %d failures\n", dump);
      // The split's start runs no command, so the full run takes it.
      const int startup = all ? runAneDenseStartup(argv[1]) : 0;
      if (all) std::printf("gemma4-decode ane dense FFN startup: %d failures\n", startup);
      return (all ? run(argv[1]) : 0) || mtp || keep || rows || experts || organs || dump || startup ? 1 : 0;
    } catch (const std::exception &error) {
      std::cerr << "gemma4-decode: " << error.what() << '\n';
      return 1;
    }
  }
}
