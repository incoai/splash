#include "AwakeClock.hpp"
#include "BatchedLanes.hpp"
#include "ChainRows.hpp"
#include "Checked.hpp"
#include "LinearNumerics.hpp"
#include "PenaltyReference.hpp"
#include "StateCodecReference.hpp"
#include "TestChecks.hpp"
#include "TestKvTier.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "engine/Bootstrap.hpp"
#include "engine/KvPool.hpp"
#include "engine/RuntimeResources.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/NativeArguments.hpp"
#include "engine/Types.hpp"
#include "metal/BackendInstrumentation.hpp"
#include "model/ExpertStore.hpp"
#include "model/KvBlockCache.hpp"
#include "model/KvCopyRead.hpp"
#include "model/KvHistoryStream.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/Qwen4Steps.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "model/QwenState.hpp"
#include "model/SparseRowStore.hpp"
#include "model/SpilledKvReads.hpp"
#include "model/SsdReaders.hpp"
#include "model/VerifyBudget.hpp"
#include "ops/KvSlotFormat.hpp"
#include "ops/PageStorage.hpp"
#include "ops/Sampling.hpp"
#include "ops/Vision.hpp"
#include "tools/LoadOptions.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

using namespace splash;
using namespace splash::engine;
using metal::BackendInstrumentation;

namespace {

// --cached-states exact: cached states keep the running format, not codes.
bool exactCachedStates = false;

[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error(message);
}

using splash::test::bfloatContents;
using splash::test::bytesOf;
using splash::test::checkedLanes;
using splash::test::checkedWidths;
using splash::test::CommittedState;
using splash::test::committedState;
using splash::test::pendingGdnRows;
using splash::test::rejects;
using splash::test::require;
using splash::test::requireBatchedLanesMatchReordered;
using splash::test::requireSameCommittedState;

// Checks each greedy decision of a penalized request against the logits of
// the forward that made it (RuntimeInstrumentation::captureTargetLogits):
// every logit of each row the request selected from, as the penalty kernel
// must rewrite it (PenaltyReference.hpp) from the prompt and the counts of
// the tokens selected before that row, a verify row's draft prefix included,
// and the selected token the best of them.
class PenaltyProbe final {
public:
  PenaltyProbe(model::Runtime &runtime, uint32_t vocabulary,
               std::span<const uint32_t> prompt, ops::SamplingPenalties penalties,
               bool enabled)
      : runtime_(runtime), vocabulary_(vocabulary), penalties_(penalties), enabled_(enabled) {
    if (!enabled_) return;
    prompt_.resize(vocabulary_);
    counts_.resize(vocabulary_);
    // Only repetition reads the prompt's tokens.
    if (penalties_.repetition != 1.0F)
      for (const uint32_t token : prompt) prompt_.at(token) = 1;
    model::RuntimeInstrumentation::captureTargetLogits(runtime_, true);
  }
  ~PenaltyProbe() {
    if (enabled_) model::RuntimeInstrumentation::captureTargetLogits(runtime_, false);
  }
  PenaltyProbe(const PenaltyProbe &) = delete;
  PenaltyProbe &operator=(const PenaltyProbe &) = delete;

  // After a prefill: checks the first token it selected, if it selected one.
  void initial(const ModelStepResult &result) {
    if (!enabled_ || !result.firstToken) return;
    require(take(), "penalty probe missed the first token's forward");
    std::fill(counts_.begin(), counts_.end(), 0);
    row(0, *result.firstToken);
    ++initials_;
  }

  // Before a decode command of request `requestId`: drops what earlier
  // commands copied, and notes the anchor the command emits first, which the
  // request's last selection left pending.
  void beforeDecode(uint64_t requestId) {
    if (!enabled_) return;
    static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(runtime_));
    const auto anchor = model::RuntimeInstrumentation::pendingToken(runtime_, requestId);
    require(anchor.has_value(), "penalized decode has no pending anchor to check");
    anchor_ = *anchor;
  }

  // After it: checks the tokens it selected, given those `emitted` before.
  void decoded(std::span<const uint32_t> emitted, const ModelStepResult &result) {
    if (!enabled_) return;
    require(!result.outputTokens.empty() && result.outputTokens.front() == anchor_,
            "penalty probe lost the already-selected anchor");
    if (!take()) {
      require(result.outputTokens.size() == 1 && result.outputTokensWithoutKv == 1,
              "penalty probe missed a target forward");
      return; // A previously selected terminal anchor needs no new forward.
    }
    std::fill(counts_.begin(), counts_.end(), 0);
    for (const uint32_t token : emitted) ++counts_.at(token);
    ++counts_.at(anchor_); // Selected before this command, not yet emitted.
    const auto next = model::RuntimeInstrumentation::pendingToken(runtime_, result.requestId);
    require(next.has_value(), "penalty probe has no selected continuation");
    const size_t retained = result.outputTokens.size() - result.outputTokensWithoutKv;
    // The retained rows are a path of the lane's tree, in depth order.
    const uint32_t path = model::RuntimeInstrumentation::lastRetainedRows(runtime_, 0);
    require(retained > 0 && std::popcount(path) == static_cast<int>(retained) && (path & 1),
            "penalty probe retention is not a path of the verified rows");
    size_t index = 0;
    for (uint32_t rows = path; rows; rows &= rows - 1, ++index) {
      const uint32_t selected = index + 1 < retained ? result.outputTokens[index + 1] : *next;
      row(std::countr_zero(rows), selected);
      ++counts_.at(selected); // Accepted path prefix for the next row.
    }
    if (result.outputTokensWithoutKv)
      require(result.outputTokens.back() == *next, "terminal penalty anchor changed");
  }

  void report() const {
    if (!enabled_) return;
    require(initials_ == 1 && rows_ > 1, "penalty probe did not cover initial and verify policies");
    std::cout << "penalty_same_forward=PASS rows=" << rows_ << '\n';
  }

private:
  // The rows the last capturing command since the last take copied, if one
  // ran.
  bool take() {
    std::vector<std::vector<float>> lanes = model::RuntimeInstrumentation::takeTargetLogits(runtime_);
    if (lanes.empty()) return false;
    require(lanes.size() == 1, "penalty probe expects a B1 command");
    raw_ = std::move(lanes.front());
    return true;
  }

  // Every logit of row `index` as the penalty kernel must rewrite it under
  // counts_, and `selected`, the token selected from it, the best of them.
  void row(size_t index, uint32_t selected) {
    const size_t offset = index * vocabulary_;
    require(offset + vocabulary_ <= raw_.size(), "penalty probe has no raw logit row");
    const auto raw = std::span(raw_).subspan(offset, vocabulary_);
    const auto actual =
        model::RuntimeInstrumentation::lastLogits(runtime_, 0).subspan(offset, vocabulary_);
    float best = -std::numeric_limits<float>::infinity();
    for (uint32_t token = 0; token < vocabulary_; ++token) {
      if (!test::penaltyMatches(actual[token], raw[token], counts_[token], prompt_[token] != 0,
                                penalties_))
        fail("penalized logits differ from the penalty reference at token " +
             std::to_string(token));
      if (!test::unselectableLogit(actual[token]))
        best = std::max(best, actual[token]);
    }
    require(selected < vocabulary_ && !test::unselectableLogit(actual[selected]) &&
                actual[selected] == best,
            "a greedy token is not the best of its penalized logits");
    ++rows_;
  }
  model::Runtime &runtime_;
  uint32_t vocabulary_;
  ops::SamplingPenalties penalties_;
  bool enabled_;
  std::vector<float> raw_;
  std::vector<uint8_t> prompt_;
  std::vector<uint32_t> counts_;
  uint32_t anchor_ = 0;
  uint64_t rows_ = 0, initials_ = 0;
};

std::string mebibytes(uint64_t bytes) {
  return std::to_string(bytes >> 20) + " MiB";
}

// The oracle loads and allocates without production's memory guard, and it
// injects every refusal its checks expect. When macOS cannot give it memory
// it needs, or it cannot tell, the run stops here, saying why: a check would
// otherwise fail for the wrong reason, or catch the refusal as its own.
[[noreturn]] void stopForHostMemory(const std::string &reason) {
  std::cerr << "model_runtime_oracle_test: FAIL: " << reason << '\n';
  std::exit(1);
}

// The last allocation of the oracle that was refused (governedFor): the
// bytes it asked for, and the governor's limit and what it charged then.
struct OracleRefusal final {
  uint64_t requestedBytes = 0, limitBytes = 0, chargedBytes = 0;
};
OracleRefusal lastRefusal;

// A refusal of `failure`'s cause, as a check it fails names it, with what
// the governor said to the last refused allocation.
std::string refused(metal::AllocationFailure failure) {
  return std::string(" (") + metal::allocationFailureName(failure) + ": " +
         std::to_string(lastRefusal.requestedBytes) + " bytes requested, the governor's limit " +
         std::to_string(lastRefusal.limitBytes) + " bytes, " + std::to_string(lastRefusal.chargedBytes) +
         " bytes charged)";
}

// The admission of what the oracle allocates for `need` through `governor`,
// inside the oracle's Floor claim, so that only its limit and macOS's
// critical pressure refuse it. It reads macOS's level before each allocation, as the
// engine's control pass reads it between commands, and stops the run at
// critical pressure or when it cannot read the level; any other refusal it
// keeps in lastRefusal.
metal::AllocationAdmission governedFor(MemoryGovernor &governor, std::string need) {
  return [admit = governor.allocationAdmission(), &governor, need = std::move(need)](
             uint64_t bytes, const std::function<void()> &allocate) {
    const std::optional<MemoryPressure> pressure = querySystemMemoryPressure();
    if (!pressure)
      stopForHostMemory("cannot read macOS's memory pressure to allocate " + mebibytes(bytes) + " for " + need);
    governor.setPressure(*pressure);
    const metal::AllocationResult result = admit(bytes, allocate);
    if (result.failure == metal::AllocationFailure::HostPressure)
      stopForHostMemory("the memory governor refused " + mebibytes(bytes) + " for " + need +
                        " under macOS's critical memory pressure; close other programs and retry");
    if (!result) {
      const MemoryGovernorSnapshot memory = governor.snapshot();
      lastRefusal = {bytes, memory.limitBytes, memory.chargedBytes};
    }
    return result;
  };
}

// The texts the checks run, in the target's tokenizer and chat format: the
// Qwen families' (one tokenizer), Flint's, Inkling 2's or Muse Glimmer's.
// Each family's chat prompts end where its assistant reasons, in an open
// think block (Flint's, Inkling 2's and Muse Glimmer's models open one
// themselves; the prompt opens it as Qwen's template does), and the
// vocabulary sizes the constraint masks.
struct OracleTokens final {
  uint32_t vocabulary = 0;
  // "List every prime number between 1 and 60, then check each one by trial
  // division before you answer." from the user, which both Qwen models and
  // Flint think through for well over the tokens the thinking tests decode.
  std::vector<uint32_t> thinkingPrompt;
  // The tokenizer's </think>, and the ends the thinking tests close thinking
  // with: the close alone, and "Considering the limited time, I have to give
  // the solution based on the thinking directly now.\n</think>".
  uint32_t thinkEnd = 0;
  std::array<std::vector<uint32_t>, 2> thinkingEnds;
  // A system prompt, "Reasoning effort is set to xhigh. Please think
  // carefully through the task, validate key assumptions, consider plausible
  // alternatives, and prioritize correctness, consistency, and clarity in the
  // final answer.", and "Hello" from the user.
  std::vector<uint32_t> samplingSeed;
  // "Count upward from 1, writing each number and its English name on a new
  // line. Continue until you reach 200." from the user, answered without
  // thinking: an empty think block.
  std::vector<uint32_t> productionSeed;

  [[nodiscard]] uint32_t maskWords() const noexcept { return (vocabulary + 31) / 32; }
};
const OracleTokens kQwenTokens{
    .vocabulary = 248320,
    // <|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>\n
    .thinkingPrompt = {248045, 846,  198,  826,  1396, 9944, 1324, 1881, 220,  16,     321,
                       220,    21,   15,   11,   1179, 1716, 1754, 799,  539,  8818,   12436,
                       1518,   488,  4087, 13,   248046, 198, 248045, 74455, 198, 248068, 198},
    .thinkEnd = 248069,
    .thinkingEnds = {std::vector<uint32_t>{248069},
                     std::vector<uint32_t>{79939, 279, 6973, 854, 11, 353, 599, 310, 2873, 279, 6093, 3018, 383, 279,
                                           7047, 5774, 1381, 13, 198, 248069}},
    // <|im_start|>system\n...<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n
    // <|im_start|>assistant\n<think>\n
    .samplingSeed = {248045, 8678,  198,   24342, 286,    4879,  369,   716,   310,   830,   11553,
                     13,     5044,  1683,  15060, 1472,   279,   3274,  11,    9307,  1328,  30800,
                     11,     2814,  47675, 25605, 11,     321,   60445, 55404, 11,    27224, 11,
                     321,    30246, 303,   279,   1534,   4087,  13,    248046, 198,  248045, 846,
                     198,    9419,  248046, 198,  248045, 74455, 198,   248068, 198},
    // ...<|im_start|>assistant\n<think>\n\n</think>\n\n
    .productionSeed = {248045, 846,   198,  2427,   38453, 494, 220, 16,   11,    4237, 1754,  1324, 321,  1141,
                       6163,   803,   383,  264,    491,   1500, 13, 14569, 2980, 488,  5372,  220,  17,   15,
                       15,     13,    248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271}};
const OracleTokens kFlintTokens{
    .vocabulary = 150144,
    // <|user|>...<|assistant|><think>
    .thinkingPrompt = {150003, 1203, 1201, 8622, 1067, 1270,  220, 16,   299,   220,   1114,  11,    977,
                       1855,   1218, 703,  491,  8263, 10866, 1483, 361, 3087, 13,    150004, 150006},
    .thinkEnd = 150007,
    .thinkingEnds = {std::vector<uint32_t>{150007},
                     std::vector<uint32_t>{53034, 269, 5414, 739, 11, 331, 521, 295, 2563, 269, 3119, 2163, 358, 269,
                                           5458, 4466, 1387, 501, 150007}},
    // <|system|>...<|user|>Hello<|assistant|><think>
    .samplingSeed = {150002, 31751, 281,   4048,  332,   798,   295,   782,   11480, 13,   7064,  1469,  10491, 1110,
                     269,    4284,  11,    12537, 1555,  18543, 11,    1846,  39595, 16599, 11,  299,   21498, 46930,
                     11,     18024, 11,    299,   16917, 293,   269,   2547,  3087,  13,    150003, 9479, 150004, 150006},
    // <|user|>...<|assistant|><think></think>
    .productionSeed = {150003, 3201, 29915, 497,  220,  16,   11,    3758, 1218, 1067,   299,    869,    5095,  1060, 358,
                       260,    618,  1507,  13,   27110, 2843, 361, 4495, 220,  905,    13,     150004, 150006, 150007}};
// Inkling 2's template opens no assistant message: its model opens its own,
// a thinking message <|message_model|><|content_thinking|> closed by
// <|end_message|>, after the effort the template tells it (0.9, its default).
const OracleTokens kInklingTokens{
    .vocabulary = 201024,
    // <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>
    // <|message_user|><|content_text|>...<|end_message|><|message_model|><|content_thinking|>
    .thinkingPrompt = {200002, 200004, 34182,  279,    154554, 150628, 25,     220,    15,     13,
                       24,     200010, 200000, 200004, 1738,   150710, 152200, 150107, 150134, 220,
                       16,     149880, 220,    68273,  11,     150126, 150918, 150154, 150011, 149910,
                       156703, 155775, 150463, 149941, 150893, 13,     200010, 200001, 200008},
    .thinkEnd = 200010,
    .thinkingEnds = {std::vector<uint32_t>{200010},
                     std::vector<uint32_t>{51187, 279, 149876, 153534, 150038, 11, 149904, 149952, 149882, 150865,
                                           149876, 150493, 150567, 149894, 149876, 154762, 152721, 150386, 13, 198,
                                           200010}},
    // <|message_system|><|content_text|>...<|end_message|>, the effort, and
    // <|message_user|><|content_text|>Hello<|end_message|><|message_model|><|content_thinking|>
    .samplingSeed = {200002, 200004, 34358,  279,    154554, 149884, 150076, 149882, 149924, 1327,   13,
                     155958, 150634, 164966, 150225, 149876, 152103, 11,     161158, 150452, 163684, 11,
                     150476, 189677, 174005, 11,     149880, 158321, 928,    150845, 1255,   11,     175568,
                     11,     149880, 185382, 149881, 149876, 150400, 150893, 13,     200010, 200002, 200004,
                     34182,  279,    154554, 150628, 25,     220,    15,     13,     24,     200010, 200000,
                     200004, 32269,  200010, 200001, 200008},
    // ...<|end_message|><|message_model|><|content_thinking|><|end_message|>
    // <|message_model|><|content_text|>
    .productionSeed = {200002, 200004, 34182,  279,    154554, 150628, 25,     220,    15,     13,     24,
                       200010, 200000, 200004, 2635,   187399, 149920, 220,    16,     11,     152979, 150154,
                       150107, 149880, 150114, 152692, 150231, 149894, 149878, 150046, 150264, 13,     188959,
                       151319, 149941, 155939, 220,    68058,  13,     200010, 200001, 200008, 200010, 200001,
                       200004}};
// Muse Glimmer's template writes every chat a system message: its identity,
// its knowledge cutoff, the reasoning strength of the request's effort (512,
// xhigh's, its default) and the recipients a message may have; no date here
// (current_date unset), so that the ids are any day's. Its model opens each of
// its messages after <|start|>assistant: one to self is its reasoning, which
// <|eom|> closes, and one to user its answer. The ids are those of the
// template's rendering (with its generation prompt, then the recipient each
// comment names) in its tokenizer, the one its installation derives from its
// GGUF and its release's tokenizer.json alike.
const OracleTokens kMuseGlimmerTokens{
    .vocabulary = 202048,
    // <|begin_of_text|><|start|>system<|message|>...<|eot|><|start|>user<|message|>...<|eot|>
    // <|start|>assistant to=self<|message|>
    .thinkingPrompt = {200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227,
                       101712, 17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 34956,
                       300, 9762, 38, 220, 14274, 1574, 7533, 290, 10116, 41712, 393, 1789, 3623, 4568, 25, 392, 2540,
                       1217, 1566, 35538, 341, 7935, 14479, 335, 25, 392, 13929, 811, 1217, 1941, 130639, 26001,
                       18870, 2467, 290, 43910, 917, 6639, 6050, 24, 4414, 12485, 4298, 328, 290, 1941, 3020, 537,
                       1867, 7935, 13915, 335, 25, 392, 1556, 1217, 12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486,
                       262, 13544, 3495, 537, 113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702, 1161,
                       393, 853, 55985, 18870, 537, 10453, 20276, 1574, 15, 14757, 73965, 38, 392, 2540, 706, 392,
                       13929, 811, 706, 392, 1556, 4205, 200008, 200022, 1556, 200023, 1084, 2725, 7186, 1416, 1867,
                       220, 29, 341, 220, 1642, 24, 1740, 2797, 1789, 1085, 618, 15004, 15423, 3020, 650, 3168, 26,
                       200008, 200022, 140680, 328, 19669, 200023},
    .thinkEnd = 200007,
    .thinkingEnds = {std::vector<uint32_t>{200007},
                     std::vector<uint32_t>{128799, 290, 11574, 1232, 24, 372, 847, 328, 5290, 290, 3498, 3481, 436,
                                           290, 15701, 8994, 2766, 335, 200007}},
    // The system prompt among the system message's parts, its "Reasoning
    // effort" a "Reasoning strength" as the template writes it, then
    // <|start|>user<|message|>Hello<|eot|><|start|>assistant to=self<|message|>
    .samplingSeed = {200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227,
                     101712, 17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 34956, 300,
                     9762, 373, 910, 328, 831, 19627, 26, 10180, 3865, 26618, 2185, 290, 5313, 24, 16449, 2160, 28867,
                     24, 2924, 89777, 37583, 24, 341, 85776, 86484, 24, 38182, 24, 341, 52738, 310, 290, 1926, 3168,
                     1574, 34956, 300, 9762, 38, 220, 14274, 1574, 7533, 290, 10116, 41712, 393, 1789, 3623, 4568, 25,
                     392, 2540, 1217, 1566, 35538, 341, 7935, 14479, 335, 25, 392, 13929, 811, 1217, 1941, 130639,
                     26001, 18870, 2467, 290, 43910, 917, 6639, 6050, 24, 4414, 12485, 4298, 328, 290, 1941, 3020,
                     537, 1867, 7935, 13915, 335, 25, 392, 1556, 1217, 12485, 511, 1352, 290, 43910, 4651, 24, 2203,
                     486, 262, 13544, 3495, 537, 113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702,
                     1161, 393, 853, 55985, 18870, 537, 10453, 20276, 1574, 15, 14757, 73965, 38, 392, 2540, 706, 392,
                     13929, 811, 706, 392, 1556, 4205, 200008, 200022, 1556, 200023, 19873, 200008, 200022, 140680,
                     328, 19669, 200023},
    // ...<|eot|><|start|>assistant to=user<|message|>: the answer of a turn
    // with no reasoning before it.
    .productionSeed = {200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227,
                       101712, 17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 34956,
                       300, 9762, 38, 220, 14274, 1574, 7533, 290, 10116, 41712, 393, 1789, 3623, 4568, 25, 392, 2540,
                       1217, 1566, 35538, 341, 7935, 14479, 335, 25, 392, 13929, 811, 1217, 1941, 130639, 26001,
                       18870, 2467, 290, 43910, 917, 6639, 6050, 24, 4414, 12485, 4298, 328, 290, 1941, 3020, 537,
                       1867, 7935, 13915, 335, 25, 392, 1556, 1217, 12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486,
                       262, 13544, 3495, 537, 113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702, 1161,
                       393, 853, 55985, 18870, 537, 10453, 20276, 1574, 15, 14757, 73965, 38, 392, 2540, 706, 392,
                       13929, 811, 706, 392, 1556, 4205, 200008, 200022, 1556, 200023, 3926, 39641, 610, 220, 29, 24,
                       10388, 1789, 1416, 341, 1492, 10404, 1327, 436, 262, 736, 1978, 26, 39151, 6031, 650, 8387,
                       220, 926, 26, 200008, 200022, 140680, 328, 76976, 200023}};
// The target's texts (oracleTokens), which main chooses before any check
// runs; the Qwen families' until then.
const OracleTokens *targetTokens = &kQwenTokens;
// The target head's rows past its tokens, which its logit finish sets to -inf
// (QwenTargetDimensions::tokens; Inkling 2's 966).
uint32_t targetPaddingRows = 0;
// The side of the pixel patches the model's tower counts an image in
// (ModelCapabilities::imagePatchPixels: Qwen's 16, Inkling 2's 20), which main
// sets with the target's texts: an image request's pixels are of that side.
uint32_t imagePatchPixels = splash::ops::kImagePatchPixels;
[[nodiscard]] const OracleTokens &oracleTokens(const model::ModelDescriptor &descriptor) {
  if (std::holds_alternative<model::Inkling2LoopLayout>(descriptor.target)) return kInklingTokens;
  if (std::holds_alternative<model::MuseGlimmerLayout>(descriptor.target)) return kMuseGlimmerTokens;
  return std::holds_alternative<model::FlintLayout>(descriptor.target) ? kFlintTokens : kQwenTokens;
}

struct Similarity final {
  double cosine = 0.0;
  double maximumAbsolute = 0.0;
  double leftNorm = 0.0;
  double rightNorm = 0.0;
};

class SimilarityAccumulator final {
public:
  void add(float left, float right) {
    const double a = left;
    const double b = right;
    dot_ += a * b;
    leftSquare_ += a * a;
    rightSquare_ += b * b;
    maximumAbsolute_ = std::max(maximumAbsolute_, std::abs(a - b));
  }

  [[nodiscard]] Similarity result() const {
    const double denominator = std::sqrt(leftSquare_ * rightSquare_);
    const double cosine = denominator > 0.0
                              ? dot_ / denominator
                              : (leftSquare_ == rightSquare_ ? 1.0 : 0.0);
    return {cosine, maximumAbsolute_, std::sqrt(leftSquare_),
            std::sqrt(rightSquare_)};
  }

private:
  double dot_ = 0.0;
  double leftSquare_ = 0.0;
  double rightSquare_ = 0.0;
  double maximumAbsolute_ = 0.0;
};

// Two buffers of nothing (a target without GDN layers' state halves) are
// alike.
Similarity compareBfloat(const metal::MetalBuffer &left,
                         const metal::MetalBuffer &right,
                         uint64_t maximumSamples = 262144) {
  require(left.sizeBytes() == right.sizeBytes(),
          "BF16 comparison shape mismatch");
  if (!left.sizeBytes()) return SimilarityAccumulator{}.result();
  const uint64_t elements = left.sizeBytes() / sizeof(uint16_t);
  const uint64_t stride = std::max<uint64_t>(1, elements / maximumSamples);
  const uint16_t *a = bfloatContents(left, "left BF16 buffer");
  const uint16_t *b = bfloatContents(right, "right BF16 buffer");
  SimilarityAccumulator accumulator;
  for (uint64_t index = 0; index < elements; index += stride) {
    accumulator.add(test::bf16ToFloat(a[index]), test::bf16ToFloat(b[index]));
  }
  return accumulator.result();
}

Similarity compareFloat(const metal::MetalBuffer &left,
                        const metal::MetalBuffer &right,
                        uint64_t maximumSamples = 262144) {
  require(left.sizeBytes() == right.sizeBytes(),
          "FP32 comparison shape mismatch");
  if (!left.sizeBytes()) return SimilarityAccumulator{}.result();
  require(left.contents() && right.contents() &&
              left.sizeBytes() % sizeof(float) == 0,
          "FP32 comparison buffer is not CPU-visible");
  const uint64_t elements = left.sizeBytes() / sizeof(float);
  const uint64_t stride = std::max<uint64_t>(1, elements / maximumSamples);
  const auto *a = static_cast<const float *>(left.contents());
  const auto *b = static_cast<const float *>(right.contents());
  SimilarityAccumulator accumulator;
  for (uint64_t index = 0; index < elements; index += stride) {
    accumulator.add(a[index], b[index]);
  }
  return accumulator.result();
}

// compareBfloat and compareFloat for copies of a buffer's bytes.
Similarity compareBfloatBytes(const std::vector<uint8_t> &left,
                              const std::vector<uint8_t> &right) {
  require(left.size() == right.size() && left.size() % sizeof(uint16_t) == 0,
          "BF16 comparison shape mismatch");
  SimilarityAccumulator accumulator;
  for (size_t index = 0; index < left.size(); index += sizeof(uint16_t)) {
    uint16_t a = 0, b = 0;
    std::memcpy(&a, left.data() + index, sizeof a);
    std::memcpy(&b, right.data() + index, sizeof b);
    accumulator.add(test::bf16ToFloat(a), test::bf16ToFloat(b));
  }
  return accumulator.result();
}

Similarity compareFloatBytes(const std::vector<uint8_t> &left,
                             const std::vector<uint8_t> &right) {
  require(left.size() == right.size() && left.size() % sizeof(float) == 0,
          "FP32 comparison shape mismatch");
  SimilarityAccumulator accumulator;
  for (size_t index = 0; index < left.size(); index += sizeof(float)) {
    float a = 0, b = 0;
    std::memcpy(&a, left.data() + index, sizeof a);
    std::memcpy(&b, right.data() + index, sizeof b);
    accumulator.add(a, b);
  }
  return accumulator.result();
}

// Budgeted greedy decoding and masked verification of the same prefix must
// commit identical state.
void requireCommittedStateIdentical(const model::QwenStateStorage &states,
                                    uint32_t budgetLane, uint32_t maskedLane,
                                    const std::string &label) {
  requireSameCommittedState(committedState(states, budgetLane),
                            committedState(states, maskedLane),
                            label + " between budget and mask commits");
}

EngineRequest makeRequest(uint64_t id, std::vector<uint32_t> prompt,
                          uint32_t maximumNewTokens) {
  EngineRequest result;
  result.id = id;
  result.prompt = std::move(prompt);
  result.maxNewTokens = maximumNewTokens;
  return result;
}

// The runtime's pool of this name (model::PoolState::name).
model::ElasticPool &poolNamed(model::Runtime &runtime, std::string_view name) {
  for (model::ElasticPool *pool : runtime.pools())
    if (pool->state().name == name)
      return *pool;
  throw std::runtime_error("the runtime has no pool " + std::string(name));
}

// Gives back what the requests left idle, as the engine's reclaim may: the
// pooled state buffers, then every unit of the pools that cost only their
// rebuild (model::PoolState::rebuildOnly). Returns the bytes.
uint64_t releaseIdle(model::Runtime &runtime) {
  uint64_t bytes = 0;
  while (const uint64_t buffer = runtime.releaseIdleBuffer(false))
    bytes += buffer;
  for (model::ElasticPool *pool : runtime.pools())
    if (pool->state().rebuildOnly)
      bytes += pool->release(UINT64_MAX);
  return bytes;
}

void beginCold(model::Runtime &runtime, const EngineRequest &request,
               uint32_t lane) {
  runtime.beginColdRequest(request.modelView(), lane);
}

// The oracle's blocks: base page p's window unit, of a windowed target, is
// the pages p + (j + 1) x stride for j below blockPages - 1, past every base
// page the checks address.
struct OracleBlocks final {
  uint32_t blockPages = 1;
  uint32_t stride = 0;
};
OracleBlocks oracleBlocks;

// The page that holds a layer of the block on base page `page`.
uint32_t pageOfLayer(const kv::Layout &layout, uint32_t page, uint32_t layer) {
  const uint32_t at = layout.blockPage(layer);
  return at ? page + at * oracleBlocks.stride : page;
}

// Poisoning a lane writes its window pages too.
void clearOracleBlocks(kv::PageStorage &pages, std::span<const uint32_t> bases) {
  std::vector<uint32_t> physical;
  for (uint32_t page : bases)
    for (uint32_t i = 0; i < oracleBlocks.blockPages; ++i)
      physical.push_back(page + i * oracleBlocks.stride);
  pages.clearPages(physical);
}

// Gives an item the revision of its page list the way the engine's cache
// does: a request's revision moves whenever its list differs from the last
// one it named, which it keeps below the first page that differs. Growing
// tables then take the runtime's incremental page-table writes. Its window
// tables follow its base pages (OracleBlocks).
ModelBatchItem withRevision(ModelBatchItem item) {
  struct Named final {
    uint64_t revision = 0;
    uint32_t firstChanged = 0;
    std::vector<uint32_t> pages;
    std::vector<std::vector<uint32_t>> windows;
  };
  static std::unordered_map<uint64_t, Named> named;
  Named &last = named[item.requestId];
  if (!last.revision || !std::ranges::equal(last.pages, item.pageTable)) {
    last.firstChanged = static_cast<uint32_t>(
        std::ranges::mismatch(last.pages, item.pageTable).in1 - last.pages.begin());
    ++last.revision;
    last.pages.assign(item.pageTable.begin(), item.pageTable.end());
    last.windows.assign(oracleBlocks.blockPages - 1, {});
    for (uint32_t table = 0; table < last.windows.size(); ++table)
      for (const uint32_t page : last.pages)
        last.windows[table].push_back(page + (table + 1) * oracleBlocks.stride);
  }
  item.windowTables = last.windows;
  item.pageTableRevision = last.revision;
  item.pageTableFirstChanged = last.firstChanged;
  return item;
}

void restoreActivePrefix(model::Runtime &executor, uint64_t requestId,
                         uint32_t promptTokens, uint32_t boundary,
                         const std::shared_ptr<const CompositeState> &state) {
  require(!executor.beginRestore(requestId, boundary, state, true, {}),
          "resident restore returned a read");
  executor.setDraftContextPlan(requestId, planDraftContext(boundary, promptTokens, {}));
}

// Passes a lane's GDN state through the codes a cached state stores it as
// (ops::StateCodec): what a lane that restores a state captured there holds.
// The lane keeps its draft rings, window and lengths, and the runtime is not
// told: a teacher that goes on from here computes what a restored lane does.
void decodeLane(model::QwenStateStorage &states, uint32_t lane) {
  metal::AllocationFailure refusal;
  const std::shared_ptr<model::QwenStateReservation> reservation = states.reserve(refusal);
  require(reservation != nullptr, "the buffers of a lane's cached form were refused");
  states.storeState(lane, *reservation);
  const auto state = states.seal(*reservation, states.metadata(lane).lengths);
  require(!states.beginRestore(lane, *state, true, {}, [] {}), "a resident restore returned a read");
}

// Whether a chunk encodes an image, counted on the backend that runs it.
struct ImageEncodes final {
  const metal::MetalBackend &backend;
  bool encodes = false;
};

// A chunk captures the request's states at `capturedAt`, inside it or at its end, in
// buffers reserved for them before it is submitted; a chunk that commits
// returns them in order. A chunk that encodes images runs their encodes as a
// command of its own ahead of the chunk's, whose time is reported apart and
// leaves the chunk's a sample of its rows.
ModelStepResult prefillChunk(model::Runtime &executor, uint64_t requestId,
                             uint32_t logicalPosition,
                             std::span<const uint32_t> inputTokens,
                             const std::vector<uint32_t> &pageTable,
                             std::optional<ImageEncodes> images = {},
                             std::span<const uint32_t> capturedAt = {}) {
  const uint32_t tokenCount = static_cast<uint32_t>(inputTokens.size());
  BatchPlan plan{.kind = WorkKind::Prefill,
                 .items = {{requestId, tokenCount}},
                 .decodeStage = DecodeStage::Regular};
  std::unique_ptr<ModelBatchTicket> ticket;
  const uint64_t commands = images ? BackendInstrumentation::submittedCommands(images->backend) : 0;
  {
    // The items go once the command is submitted, as the engine's do.
    ModelBatchItem item =
        withRevision({requestId, logicalPosition, tokenCount, pageTable});
    item.inputTokens = inputTokens;
    for (const uint32_t boundary : capturedAt) {
      metal::AllocationFailure refusal;
      std::shared_ptr<StateReservation> reservation =
          executor.reserveState(requestId, boundary, refusal);
      require(reservation != nullptr, "the buffers of a state to capture were refused");
      item.stateCaptures.push_back({boundary, std::move(reservation)});
    }
    ticket = executor.submit(plan, std::span<const ModelBatchItem>(&item, 1), {});
  }
  auto result = ticket->wait();
  if (images) {
    require(BackendInstrumentation::submittedCommands(images->backend) - commands == (images->encodes ? 2u : 1u) &&
                (ticket->sample().imageEncodeMilliseconds > 0.0) == images->encodes &&
                ticket->sample().representative,
            "a chunk's image encodes did not run as a command of their own ahead of it");
  }
  require(result.size() == 1 && result[0].consumedPromptTokens == tokenCount,
          "prefill result mismatch");
  const std::vector<std::shared_ptr<const CompositeState>> &captured = result[0].capturedStates;
  require(captured.size() == (result[0].failure.empty() ? capturedAt.size() : 0) &&
              std::ranges::all_of(captured, [](const auto &state) { return state != nullptr; }),
          "a prefill chunk did not return the states it captured, or a failed one returned some");
  return std::move(result[0]);
}

// Sections that compare decode cycles need requests whose prompt did not end
// the sequence already; the runtime emits a stop token from prefill itself.
void requireOpen(const ModelStepResult &prefilled, const char *section) {
  require(prefilled.outputTokens.empty(),
          (std::string(section) + ": prompt ended right after prefill").c_str());
}

// Request `requestId`'s lookup index holds `tokens` (model::LookupIndex).
void requireLookupIndex(const model::Runtime &executor, uint64_t requestId, std::span<const uint32_t> tokens,
                        const char *where) {
  require(std::ranges::equal(model::RuntimeInstrumentation::lookupTokens(executor, requestId), tokens),
          std::string(where) + ": the lookup index does not hold the request's tokens");
}

// `history` and the anchor request `requestId` holds pending, if any: what its
// lookup index holds once its prompt ended.
std::vector<uint32_t> withAnchor(const model::Runtime &executor, uint64_t requestId,
                                 std::span<const uint32_t> history) {
  std::vector<uint32_t> tokens(history.begin(), history.end());
  if (const auto anchor = model::RuntimeInstrumentation::pendingToken(executor, requestId))
    tokens.push_back(*anchor);
  return tokens;
}

void prefillToken(model::Runtime &executor, uint64_t requestId,
                  uint32_t logicalPosition, uint32_t token,
                  const std::vector<uint32_t> &pageTable) {
  const std::array<uint32_t, 1> input{token};
  requireOpen(
      prefillChunk(executor, requestId, logicalPosition, input, pageTable),
      "single-token prefill");
}

ModelStepResult decodeOne(model::Runtime &executor, uint64_t requestId,
                          uint64_t logicalPosition,
                          const std::vector<uint32_t> &pageTable,
                          DecodeStage decodeStage = DecodeStage::Regular) {
  BatchPlan plan{.kind = WorkKind::Decode,
                 .items = {{requestId, 0}},
                 .decodeStage = decodeStage};
  ModelBatchItem item = withRevision({requestId, logicalPosition, 0, pageTable});
  auto result =
      executor.decode(plan, std::span<const ModelBatchItem>(&item, 1));
  require(result.size() == 1 && result[0].requestId == requestId,
          "decode result mismatch");
  return std::move(result[0]);
}

// A stop token or a one-token budget is emitted by prefill itself; otherwise
// the first output tokens come from one decode cycle, which commits first the
// first token the prefill reported (the engine sends that one ahead).
ModelStepResult firstStep(model::Runtime &executor, ModelStepResult prefilled,
                          uint64_t requestId, uint64_t logicalPosition,
                          const std::vector<uint32_t> &pageTable) {
  if (!prefilled.outputTokens.empty())
    return prefilled;
  ModelStepResult decoded =
      decodeOne(executor, requestId, logicalPosition, pageTable);
  require(!prefilled.firstToken || (!decoded.outputTokens.empty() &&
                                    decoded.outputTokens.front() ==
                                        *prefilled.firstToken),
          "the first cycle did not commit the first token prefill reported");
  return decoded;
}

struct PendingMaskedDecode final {
  std::unique_ptr<ModelBatchTicket> ticket;
  std::vector<ModelMaskRequest> maskRequests;
};

PendingMaskedDecode
beginMaskedDecode(model::Runtime &executor, const BatchPlan &plan,
                  std::span<const ModelBatchItem> items) {
  PendingMaskedDecode pending;
  pending.ticket = executor.submit(plan, items, [] {});
  while (pending.maskRequests.empty()) {
    pending.ticket->advance();
    pending.maskRequests = pending.ticket->takeMaskRequests();
    require(!pending.ticket->ready(),
            "constrained decode completed before receiving its mask");
    if (pending.maskRequests.empty())
      std::this_thread::yield();
  }
  return pending;
}

std::vector<ModelStepResult>
finishMaskedDecode(PendingMaskedDecode pending) {
  while (!pending.ticket->ready()) {
    pending.ticket->advance();
    require(pending.ticket->takeMaskRequests().empty(),
            "constrained decode requested its mask twice");
    if (!pending.ticket->ready())
      std::this_thread::yield();
  }
  return pending.ticket->wait();
}

PendingMaskedDecode
beginMaskedDecodeOne(model::Runtime &executor, uint64_t requestId,
                     uint64_t logicalPosition,
                     const std::vector<uint32_t> &pageTable) {
  BatchPlan plan{.kind = WorkKind::Decode,
                 .items = {{requestId, 0}},
                 .decodeStage = DecodeStage::Regular};
  const std::array items{withRevision({requestId, logicalPosition, 0, pageTable})};
  return beginMaskedDecode(executor, plan, items);
}

std::vector<uint32_t> pageRange(uint32_t first, uint32_t count) {
  std::vector<uint32_t> result;
  result.reserve(count);
  for (uint32_t page = 0; page < count; ++page) {
    result.push_back(first + page);
  }
  return result;
}

// Warmup interleaves base and window pages. OracleBlocks separates them.
// When switching tables, a Q4 page can become BF16, whose unwritten values
// must be finite even at zero weight. The oracle bypasses Cache::ensureTokens,
// which clears every newly acquired page a command can leave partially written.
void clearWarmupRunway(kv::PageStorage &pages, uint32_t lanes) {
  if (!pages.layout().mixed()) return;
  const uint32_t runway = model::ExecutionLimits::runwayPages(pages.extentPages(), lanes, pages.layout().blockPages());
  pages.clearPages(pageRange(0, std::min(runway, pages.pageCount())));
}

// The pages of a request's `tokens`, its prompt and output budget, and of a
// verify block's rows past them, as the engine reserves a decode lane's
// (Engine::nextCommandPages). The checks whose prompts are the target's texts
// (OracleTokens) size their tables by them: Muse Glimmer's, which open with
// its template's system message, are several times the others'.
uint32_t requestPages(size_t tokens) {
  return static_cast<uint32_t>((tokens + model::ExecutionLimits::targetVerifyRows + kv::kPageTokens - 1) /
                               kv::kPageTokens);
}

// The page tables of `Lanes` requests decoded together, `pages` pages each,
// one after another from page `first`, all of them base pages (OracleBlocks).
template <size_t Lanes>
std::array<std::vector<uint32_t>, Lanes> laneTables(uint32_t first, uint32_t pages) {
  require(first + Lanes * pages <= oracleBlocks.stride, "the KV pool cannot hold the lanes' page tables");
  std::array<std::vector<uint32_t>, Lanes> tables;
  for (uint32_t lane = 0; lane < Lanes; ++lane)
    tables[lane] = pageRange(first + lane * pages, pages);
  return tables;
}

std::vector<uint32_t> singletonMasks(std::span<const uint32_t> tokens) {
  const uint32_t maskWords = targetTokens->maskWords();
  std::vector<uint32_t> result(uint64_t{tokens.size()} * maskWords, 0);
  for (uint32_t row = 0; row < tokens.size(); ++row) {
    require(tokens[row] < targetTokens->vocabulary, "singleton mask token is invalid");
    result[uint64_t{row} * maskWords + tokens[row] / 32] |=
        1U << (tokens[row] % 32);
  }
  return result;
}

// The depth of each row of a mask request's tree, its anchor's 0.
std::vector<uint32_t> maskDepths(const ModelMaskRequest &request) {
  std::vector<uint32_t> depths(request.simulationTokens.size(), 0);
  for (size_t row = 1; row < depths.size(); ++row) depths[row] = depths.at(request.parents.at(row)) + 1;
  return depths;
}

// The rows of a mask request's tree down `path`, its tokens from the
// anchor's on; the tree must hold the path.
std::vector<uint32_t> pathRows(const ModelMaskRequest &request, std::span<const uint32_t> path) {
  const std::vector<uint32_t> &tokens = request.simulationTokens;
  require(!path.empty() && !tokens.empty() && tokens.front() == path.front(),
          "a mask request's anchor is not its path's first token");
  std::vector<uint32_t> rows{0};
  for (uint32_t row = 1; row < tokens.size() && rows.size() < path.size(); ++row)
    if (request.parents.at(row) == rows.back() && tokens[row] == path[rows.size()]) rows.push_back(row);
  require(rows.size() == path.size(), "a mask request's tree does not hold the committed path");
  return rows;
}

// The least token from `from` on that no child of a tree's row is.
uint32_t unlikeChildren(const ModelMaskRequest &request, uint32_t row, uint32_t from) {
  for (uint32_t child = 1; child < request.simulationTokens.size(); ++child)
    if (request.parents.at(child) == row && request.simulationTokens[child] == from)
      return unlikeChildren(request, row, from + 1);
  return from;
}

// Singleton masks of a mask request's tree, one before its anchor and one
// after each of its rows, that walk it down `path`: before the anchor
// path[0], after the path's row of depth d path[d + 1], after its last row
// `after`, which no child of that row may be, so the walk ends there, and
// `other` after every row off the path.
std::vector<uint32_t> pathMasks(const ModelMaskRequest &request, std::span<const uint32_t> path, uint32_t after,
                                uint32_t other) {
  const std::vector<uint32_t> rows = pathRows(request, path);
  require(unlikeChildren(request, rows.back(), after) == after, "a path's last token is one of its row's children");
  std::vector<uint32_t> tokens(request.simulationTokens.size() + 1, other);
  tokens[0] = path[0];
  for (size_t depth = 0; depth + 1 < rows.size(); ++depth) tokens[1 + rows[depth]] = path[depth + 1];
  tokens[1 + rows.back()] = after;
  return singletonMasks(tokens);
}

// Gives the request a mask the runtime must take.
void provideMask(model::Runtime &executor, uint64_t requestId,
                 std::span<const uint32_t> words) {
  const std::optional<std::string> rejected =
      executor.provideMask(requestId, words, {});
  require(!rejected, "the runtime rejected a usable token mask: " +
                         rejected.value_or(""));
}

// The convolution and recurrent halves of a GDN cell, which hold BF16 values
// and the recurrent state's format (FP32 or BF16); of a target without GDN
// layers, nothing (an empty buffer).
metal::MetalBuffer convolutionHalf(const metal::MetalBackend &backend,
                                   const model::GdnParityBuffers &gdn,
                                   const model::GdnStateLayout &layout) {
  if (!layout.layers) return {};
  return backend.view(gdn.stateBase, 0, layout.convolutionBytes());
}

metal::MetalBuffer recurrentHalf(const metal::MetalBackend &backend,
                                 const model::GdnParityBuffers &gdn,
                                 const model::GdnStateLayout &layout) {
  if (!layout.layers) return {};
  return backend.view(gdn.stateBase, layout.convolutionBytes(),
                      layout.recurrentBytes());
}

using StateSamples = std::vector<std::pair<std::string, std::vector<float>>>;

// The ring rows of positions from `capturedFrom` on, which the chunks after a
// restore captured from their own rows, are sampled apart as captured_* rings:
// compareCommittedSamples holds them bit for bit.
StateSamples sampleCommittedState(const metal::MetalBackend &backend,
                                  const model::QwenStateStorage &states,
                                  uint32_t lane,
                                  uint64_t capturedFrom = std::numeric_limits<uint64_t>::max()) {
  StateSamples result;
  const auto add = [&](std::string name, const metal::MetalBuffer &buffer,
                       bool bfloat) {
    std::vector<float> values;
    const uint64_t count = buffer.sizeBytes() / (bfloat ? 2 : 4);
    const uint64_t stride = std::max<uint64_t>(1, count / 65536);
    for (uint64_t index = 0; index < count; index += stride) {
      values.push_back(bfloat ? test::bf16ToFloat(static_cast<const uint16_t *>(
                                                 buffer.contents())[index])
                             : static_cast<const float *>(buffer.contents())[index]);
    }
    result.emplace_back(std::move(name), std::move(values));
  };
  const auto &gdn = states.current(lane);
  const auto &target = states.layout().target;
  const bool bfloatState = target.format == ops::GdnStateFormat::BFloat16;
  if (target.layers) {
    add("convolution", convolutionHalf(backend, gdn, target), true);
    add("recurrent", recurrentHalf(backend, gdn, target), bfloatState);
    add("first_convolution", gdn.convolutionLayers.front(), true);
    add("first_recurrent", gdn.recurrentLayers.front(), bfloatState);
  }
  const auto &lengths = states.metadata(lane).lengths;
  const auto layout = states.layout().draft;
  constexpr uint32_t window = model::ExecutionLimits::draftContextTokens;
  const uint64_t elements = uint64_t{layout.kvHeads} * lengths.draftLength *
                            layout.headDimension;
  const uint64_t stride = std::max<uint64_t>(1, elements / 65536);
  const auto &ring = states.draft(lane);
  for (uint32_t layer = 0; layer < ring.size(); ++layer) {
    const auto *keys = bfloatContents(ring[layer].keys, "draft keys");
    const auto *values = bfloatContents(ring[layer].values, "draft values");
    std::vector<float> keySamples, valueSamples, capturedKeys, capturedValues;
    for (uint64_t index = 0; index < elements; index += stride) {
      const uint32_t dimension = index % layout.headDimension;
      const uint32_t position = (index / layout.headDimension) % lengths.draftLength;
      const uint32_t head = index / (uint64_t{layout.headDimension} * lengths.draftLength);
      const uint32_t ring = (lengths.draftBase + position) % window;
      const bool captured = lengths.draftBase + position >= capturedFrom;
      (captured ? capturedKeys : keySamples).push_back(test::bf16ToFloat(
          keys[(uint64_t{head} * window + ring) * layout.headDimension + dimension]));
      (captured ? capturedValues : valueSamples).push_back(test::bf16ToFloat(
          values[(uint64_t{head} * layout.headDimension + dimension) * window + ring]));
    }
    result.emplace_back("draft_key_" + std::to_string(layer), std::move(keySamples));
    result.emplace_back("draft_value_" + std::to_string(layer), std::move(valueSamples));
    if (!capturedKeys.empty()) {
      result.emplace_back("captured_key_" + std::to_string(layer), std::move(capturedKeys));
      result.emplace_back("captured_value_" + std::to_string(layer), std::move(capturedValues));
    }
  }
  // The context window's rows of the rings' positions, byte for byte: a
  // restore copies the window and computes the rings from it again.
  if (lengths.draftLength && lengths.hasCurrentContextWindow()) {
    const auto *bytes = static_cast<const uint8_t *>(states.window(lane).contents());
    const uint64_t codeBytes = layout.contextWidth / 2;
    const uint64_t groupBytes = uint64_t{layout.contextWidth} / SPLASH_DRAFT_CONTEXT_GROUP * 4;
    const uint64_t rowBytes = codeBytes + groupBytes;
    const uint64_t total = uint64_t{lengths.draftLength} * rowBytes;
    std::vector<float> samples;
    for (uint64_t index = 0; index < total; index += std::max<uint64_t>(1, total / 65536)) {
      const uint64_t slot = (lengths.draftBase + index / rowBytes) % window;
      const uint64_t offset = index % rowBytes;
      samples.push_back(bytes[offset < codeBytes
                                  ? slot * codeBytes + offset
                                  : draft_context_codes_bytes(layout.contextWidth) +
                                        slot * groupBytes + (offset - codeBytes)]);
    }
    result.emplace_back("context_window", std::move(samples));
  }
  return result;
}

// Compares every tensor bit for bit, but for `restoredRings` the draft rings,
// which a restore computed again from the 4-bit context window: they must stay
// close to the rings computed from the rows themselves.
void compareCommittedSamples(const StateSamples &before,
                              const StateSamples &after,
                              bool restoredRings = false) {
  require(before.size() == after.size(), "preemption state sample shape changed");
  for (const auto &[name, values] : before) {
    const auto other = std::ranges::find(after, name, &StateSamples::value_type::first);
    require(other != after.end(), "preemption state sample shape changed: " + name);
    const std::vector<float> &compared = other->second;
    require(values.size() == compared.size(), "preemption tensor sample shape changed");
    if (!restoredRings || !name.starts_with("draft_")) {
      require(values == compared,
              "regenerated state differs from independent teacher forcing: " + name);
      continue;
    }
    SimilarityAccumulator comparison;
    for (size_t index = 0; index < values.size(); ++index)
      comparison.add(values[index], compared[index]);
    const Similarity result = comparison.result();
    std::cout << "restored_ring " << name << " cosine=" << result.cosine
              << " maximum_absolute=" << result.maximumAbsolute << '\n';
    require(result.cosine >= 0.99, "rings computed again from the context window drifted: " + name);
  }
}

// What Metal allocates for a buffer of `bytes` in `storage`, rounded to that
// storage's granularity: an image's buffers of 20-pixel patches are no whole
// pages, and the runtime counts its rows as allocated.
uint64_t allocationBytes(metal::MetalBackend &backend, uint64_t bytes, metal::BufferStorage storage) {
  return backend.allocateBuffer(bytes, storage, "allocation probe").allocatedBytes();
}

// The bytes an image's embedding rows take, as the embedding cache counts
// them.
uint64_t embeddingAllocationBytes(metal::MetalBackend &backend, const model::LoadedModel &model,
                                  const ImageSpan &span) {
  return allocationBytes(backend,
                         uint64_t{span.grid().mergedTokens()} * model.vision.tensors.layout.outputHiddenSize *
                             sizeof(uint16_t),
                         metal::BufferStorage::Private);
}

// The bytes staging an image adds to the device's allocations: its pixels'
// and its embedding rows'.
uint64_t imageAllocationBytes(metal::MetalBackend &backend, const model::LoadedModel &model, const ImageSpan &span) {
  return allocationBytes(backend, span.pixelBytes(imagePatchPixels), metal::BufferStorage::Shared) +
         embeddingAllocationBytes(backend, model, span);
}

// The bytes a start claims for an image nothing holds yet, before it
// allocates them: its pixels' and its embedding rows', each in whole pages
// (16 KiB), so that a budget one byte under a start's claims refuses it.
uint64_t imageClaimBytes(const model::LoadedModel &model, const ImageSpan &span) {
  return alignUp(span.pixelBytes(imagePatchPixels)) +
         alignUp(uint64_t{span.grid().mergedTokens()} * model.vision.tensors.layout.outputHiddenSize *
                 sizeof(uint16_t));
}

struct AllocationFault final {
  int remaining = -1;
  bool throwAfterAllocation = false;
  uint64_t remainingBytes = std::numeric_limits<uint64_t>::max();
};

void requireAtomicImageAdmission(model::Runtime &executor,
                                 metal::MetalBackend &backend,
                                 const model::QwenStateStorage &states,
                                 const model::LoadedModel &model,
                                 AllocationFault &fault) {
  const uint64_t originalBytes = backend.memoryStats().allocatedBytes;
  const uint64_t originalSubmissions =
      BackendInstrumentation::submittedCommands(backend);
  EngineRequest image = makeRequest(93, {1, 2}, 1);
  image.images = {{0, 1, 2, 2, 139, 431}};
  image.imagePixels.resize(image.images.front().pixelBytes(imagePatchPixels));
  // At the budget the engine retries a denied start after each reclaim
  // step. A start is one admission, so a request whose lane does not fit is
  // refused before its encoder arena, sized for its image, or its image
  // buffers are built.
  {
    const ImageSpan &span = image.images.front();
    const uint64_t attemptBytes =
        ops::ImageEncoder::scratchBytes(model.vision.tensors.layout,
                                        span.gridHeight * span.gridWidth) +
        imageClaimBytes(model, span) + states.layout().laneBytes();
    fault.remainingBytes = attemptBytes - 1;
    const StateAdmission denied = executor.begin(image.modelView());
    const uint64_t unspent = fault.remainingBytes;
    fault = {};
    require(!denied.granted() &&
                denied.failure == StateFailure::MemoryPressure &&
                unspent == attemptBytes - 1 &&
                backend.memoryStats().allocatedBytes == originalBytes,
            "an image request whose lane did not fit built its encoder or "
            "image buffers");
  }
  for (bool resume : {false, true}) {
    EngineRequest text = image;
    text.images.clear();
    text.imagePixels.clear();
    if (resume) {
      require(executor.begin(text.modelView()).granted(),
              "full-lane resume setup failed");
      executor.suspend(text.id);
    }
    for (uint32_t lane = 0; lane < executor.commandLimits().lanes; ++lane) {
      text.id = 100 + lane;
      require(executor.begin(text.modelView()).granted(),
              "full-lane image setup failed");
    }
    const uint64_t before = backend.memoryStats().allocatedBytes;
    fault = {0};
    const StateAdmission denied = resume ? executor.resume(image.modelView())
                                        : executor.begin(image.modelView());
    require(!denied.granted() &&
                denied.failure == StateFailure::ConcurrencyLimit &&
                fault.remaining == 0 &&
                backend.memoryStats().allocatedBytes == before,
            "full execution lanes attempted image memory admission");
    fault = {};
    for (uint32_t lane = 0; lane < executor.commandLimits().lanes; ++lane)
      executor.end(100 + lane);
    require((resume ? executor.resume(image.modelView())
                    : executor.begin(image.modelView())).granted(),
            "image could not retry after an execution lane became free");
    executor.end(image.id);
    releaseIdle(executor);
    require(backend.memoryStats().allocatedBytes == originalBytes,
            "full-lane image test leaked resources");
  }
  for (bool resume : {false, true}) {
    if (resume) {
      EngineRequest text = image;
      text.images.clear();
      text.imagePixels.clear();
      require(executor.begin(text.modelView()).granted(),
              "image resume setup failed");
      executor.suspend(text.id);
      // The suspended lane's buffers go back: what a reclaim finds after a
      // failed start below is then that start's own.
      releaseIdle(executor);
    }
    for (bool sharedVision : {false, true}) {
      EngineRequest keeper = image;
      keeper.id = 94;
      if (sharedVision)
        require(executor.begin(keeper.modelView()).granted(),
                "shared vision setup failed");
      const uint64_t before = backend.memoryStats().allocatedBytes;
      // The start is one admission, of the encoder when none exists, the
      // image pixels and embeddings and the lane's cells and ring: it is
      // refused, or fails after it allocated them all.
      for (bool throwing : {false, true}) {
        fault = {0, throwing};
        bool threw = false;
        try {
          const StateAdmission admission = resume
              ? executor.resume(image.modelView())
              : executor.begin(image.modelView());
          require(!admission.granted() &&
                      admission.failure == StateFailure::MemoryPressure,
                  "image allocation denial was not retryable");
        } catch (const std::runtime_error &error) {
          require(std::string(error.what()) == "injected image allocation",
                  "unexpected image admission exception");
          threw = true;
        }
        fault = {};
        require(threw == throwing, "image admission exception was lost");
        require(backend.memoryStats().allocatedBytes == before,
                "failed image admission retained or removed shared buffers");
        require(releaseIdle(executor) == 0,
                "failed image admission created false reclamation progress");
      }
      if (sharedVision) {
        executor.end(keeper.id);
        releaseIdle(executor);
      }
    }
    // The same request can still be admitted after every failure mode.
    require((resume ? executor.resume(image.modelView())
                    : executor.begin(image.modelView())).granted(),
            "image request could not retry after allocation failure");
    executor.end(image.id);
    releaseIdle(executor);
    require(backend.memoryStats().allocatedBytes == originalBytes,
            "image admission test leaked resources");
  }
  require(BackendInstrumentation::submittedCommands(backend) ==
              originalSubmissions,
          "image allocation regression unexpectedly submitted GPU work");
  std::cout << "image_admission_atomic_rollback=PASS\n";
}

// An image whose rows straddle a chunk boundary is encoded by the first
// chunk; the reclaimer may drop the idle encoder before the second chunk
// injects the remaining rows from the retained embeddings. Rows served from
// the embedding cache stay held by their request when the cache is dropped.
void requireImageRowsAfterReclaim(model::Runtime &executor,
                                  metal::MetalBackend &backend,
                                  model::QwenStateStorage &states,
                                  const model::LoadedModel &model,
                                  AllocationFault &fault) {
  releaseIdle(executor);
  const uint64_t originalBytes = backend.memoryStats().allocatedBytes;
  const uint64_t encodesBefore = executor.telemetry().imageEncodes;
  const uint64_t reusesBefore = executor.telemetry().imageEmbeddingReuses;
  std::vector<uint32_t> prompt(128);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = 1 + index;
  EngineRequest request = makeRequest(95, prompt, 1);
  request.images = {{56, 16, 8, 8, 151, 433}};
  request.imagePixels.resize(request.images.front().pixelBytes(imagePatchPixels));
  for (size_t index = 0; index < request.imagePixels.size(); ++index)
    request.imagePixels[index] = static_cast<uint8_t>(index * 7 + 3);
  const std::vector<uint32_t> pages = pageRange(120, 4);
  const StateAdmission admission = executor.begin(request.modelView());
  require(admission.granted(), "straddling image request was not admitted");
  executor.setDraftContextPlan(
      request.id, planDraftContext(0, static_cast<uint32_t>(prompt.size()), {}));
  prefillChunk(executor, request.id, 0,
               std::span<const uint32_t>(prompt).first(64), pages, ImageEncodes{backend, true});
  const ImageSpan &span = request.images.front();
  const uint64_t encoderBytes = ops::ImageEncoder::scratchBytes(
      model.vision.tensors.layout, span.gridHeight * span.gridWidth);
  // The encoder, its only image encoded, is a unit of a pool that costs only
  // its rebuild, which a start may take (model::PoolState::rebuildOnly), as
  // the image cache is.
  const model::PoolState arena = poolNamed(executor, "vision_arena").state();
  require(arena.rebuildOnly && arena.releaseUnitBytes == encoderBytes &&
              poolNamed(executor, "embeddings").state().rebuildOnly,
          "an idle encoder's " + std::to_string(arena.releaseUnitBytes) +
              " bytes are not a unit that costs only its rebuild, or the image cache's are not");
  // Nothing else is idle, so the pass releases exactly the encoder arena.
  const uint64_t reclaimed = releaseIdle(executor);
  require(reclaimed == encoderBytes,
          "encoder whose only image is encoded survived reclaim");
  prefillChunk(executor, request.id, 64,
               std::span<const uint32_t>(prompt).subspan(64), pages, ImageEncodes{backend, false});
  require(executor.telemetry().imageEncodes == encodesBefore + 1,
          "straddling image was not encoded exactly once");
  executor.end(request.id);

  // Free only pooled state, keeping the image cache. A cache-only request
  // must fit a fresh lane's state without recreating the reclaimed encoder.
  while (states.releaseOneIdle(false)) {
  }
  const uint64_t stateBytes = states.layout().laneBytes();
  const uint64_t beforeReuse = backend.memoryStats().allocatedBytes;
  request.id = 96;
  fault.remainingBytes = stateBytes;
  const StateAdmission repeated = executor.begin(request.modelView());
  const uint64_t remainingBytes = fault.remainingBytes;
  fault = {};
  require(repeated.granted() && remainingBytes == 0 &&
              backend.memoryStats().allocatedBytes == beforeReuse + stateBytes &&
              executor.telemetry().imageEmbeddingReuses == reusesBefore + 1,
          "cached image required more than its fresh request state");

  // A mixed hit/miss must keep the cached rows while admitting new resources.
  // Fail the start's admission, by refusal and by an exception after it
  // allocated, and leave both the cache and live request intact. Only the
  // admitted attempt counts its cache hit as a reuse.
  EngineRequest mixed = request;
  mixed.id = 97;
  mixed.images.push_back({80, 16, 8, 8, 157, 439});
  mixed.imagePixels.resize(2 * request.imagePixels.size());
  const uint64_t beforeMixed = backend.memoryStats().allocatedBytes;
  const uint64_t reusedBeforeMixed = executor.telemetry().imageEmbeddingReuses;
  for (bool throwing : {false, true}) {
    fault = {0, throwing};
    bool threw = false;
    try {
      const StateAdmission denied = executor.begin(mixed.modelView());
      require(!denied.granted() && denied.failure == StateFailure::MemoryPressure,
              "mixed image allocation denial was not retryable");
    } catch (const std::runtime_error &error) {
      require(std::string(error.what()) == "injected image allocation",
              "unexpected mixed image admission exception");
      threw = true;
    }
    fault = {};
    require(threw == throwing &&
                backend.memoryStats().allocatedBytes == beforeMixed,
            "mixed image admission changed preexisting buffers on failure");
  }
  const uint64_t missingImageBytes = imageAllocationBytes(backend, model, mixed.images.back());
  const bool mixedGranted = executor.begin(mixed.modelView()).granted();
  const uint64_t mixedAllocated = backend.memoryStats().allocatedBytes - beforeMixed;
  require(mixedGranted && executor.telemetry().imageEmbeddingReuses == reusedBeforeMixed + 1 &&
              mixedAllocated == encoderBytes + missingImageBytes + stateBytes,
          "mixed image retry did not reuse the cache and allocate only its miss: allocated " +
              std::to_string(mixedAllocated) + " bytes for an encoder of " + std::to_string(encoderBytes) +
              ", the miss's " + std::to_string(missingImageBytes) + " and a state of " + std::to_string(stateBytes));
  executor.end(mixed.id);

  // The cache-only request still holds its rows: dropping their cache entry
  // frees nothing, so the reclaimer must not credit those bytes.
  const uint64_t heldBytes = backend.memoryStats().allocatedBytes;
  const uint64_t released = releaseIdle(executor);
  require(released == heldBytes - backend.memoryStats().allocatedBytes,
          "reclaim credited cached rows a live request still holds");
  executor.end(request.id);

  releaseIdle(executor);
  require(backend.memoryStats().allocatedBytes == originalBytes,
          "image requests leaked resources");
  std::cout << "image_rows_after_reclaim=PASS\n";
}

void requireRepeatedImagePlacements(model::Runtime &executor,
                                     metal::MetalBackend &backend,
                                     model::QwenStateStorage &states,
                                     AllocationFault &fault) {
  releaseIdle(executor);
  const uint64_t originalBytes = backend.memoryStats().allocatedBytes;
  std::vector<uint32_t> prompt(128);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = 1 + index;
  EngineRequest request = makeRequest(98, prompt, 1);
  request.images = {{16, 16, 8, 8, 163, 443}};
  request.imagePixels.resize(request.images.front().pixelBytes(imagePatchPixels));
  for (size_t index = 0; index < request.imagePixels.size(); ++index)
    request.imagePixels[index] = static_cast<uint8_t>(index * 11 + 5);
  require(executor.begin(request.modelView()).granted(),
          "single image allocation fixture was not admitted");
  const uint64_t singleImageBytes =
      backend.memoryStats().allocatedBytes - originalBytes;
  executor.end(request.id);
  releaseIdle(executor);
  require(backend.memoryStats().allocatedBytes == originalBytes,
          "single image allocation fixture retained memory");

  const auto pixels = request.imagePixels;
  for (uint32_t offset : {80U, 104U}) {
    ImageSpan repeated = request.images.front();
    repeated.offset = offset;
    request.images.push_back(repeated);
    request.imagePixels.insert(request.imagePixels.end(), pixels.begin(),
                               pixels.end());
  }
  fault.remainingBytes = singleImageBytes;
  const StateAdmission admitted = executor.begin(request.modelView());
  const uint64_t remaining = fault.remainingBytes;
  fault = {};
  require(admitted.granted() && remaining == 0 &&
              backend.memoryStats().allocatedBytes ==
                  originalBytes + singleImageBytes,
          "repeated placements allocated multiple image buffers");
  const uint32_t lane = *admitted.lane;
  const std::vector<uint32_t> pages = pageRange(120, 4);
  const std::array<uint32_t, 1> checkpoints{64};
  executor.setDraftContextPlan(request.id, planDraftContext(0, prompt.size(), checkpoints));
  const uint64_t encodes = executor.telemetry().imageEncodes;
  prefillChunk(executor, request.id, 0,
               std::span<const uint32_t>(prompt).first(64), pages, ImageEncodes{backend, true});
  auto checkpoint = executor.snapshot(request.id);
  require(checkpoint != nullptr, "image prefix checkpoint allocation failed");
  // The teacher goes on from the state the checkpoint holds.
  decodeLane(states, lane);
  prefillChunk(executor, request.id, 64,
               std::span<const uint32_t>(prompt).subspan(64), pages, ImageEncodes{backend, false});
  require(executor.telemetry().imageEncodes == encodes + 1,
          "repeated image placements encoded more than once");
  const auto expected = sampleCommittedState(backend, states, lane);
  executor.end(request.id);
  releaseIdle(executor);

  // The first placement is covered by the prefix, but its later duplicates
  // still need their shared image data after the embedding cache is reclaimed.
  request.id = 99;
  const StateAdmission restored = executor.begin(request.modelView());
  require(restored.granted(), "repeated image restore was not admitted");
  restoreActivePrefix(executor, request.id, prompt.size(), 64, checkpoint);
  prefillChunk(executor, request.id, 64,
               std::span<const uint32_t>(prompt).subspan(64), pages, ImageEncodes{backend, true});
  require(executor.telemetry().imageEncodes == encodes + 2,
          "prefix restore discarded data for a later image placement");
  // The checkpoint's rows come back into the rings from the context window.
  compareCommittedSamples(
      expected, sampleCommittedState(backend, states, *restored.lane), true);
  executor.end(request.id);
  checkpoint.reset();
  releaseIdle(executor);
  require(backend.memoryStats().allocatedBytes == originalBytes,
          "repeated image placements retained resources");
  std::cout << "repeated_image_placements=PASS\n";
}

// A restore at a full window: the chunk after it stores its rows into the
// window slots of the oldest restored positions and writes their ring slots,
// so the rings computed again from the window must come before them: a later
// rebuild would overwrite the chunk's captured rings, which match bit for bit.
// The restored lane matches the cold teacher-forced lane that made the
// checkpoint and went on from the state it holds.
void requireFullWindowRestore(model::Runtime &executor,
                              const metal::MetalBackend &backend,
                              model::QwenStateStorage &states) {
  constexpr uint32_t window = model::ExecutionLimits::draftContextTokens;
  constexpr uint32_t boundary = window + 64;
  std::vector<uint32_t> prompt(boundary + 64);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = 1 + index;
  const std::span<const uint32_t> tokens(prompt);
  const std::vector<uint32_t> pages = pageRange(0, prompt.size() / kv::kPageTokens);
  EngineRequest request = makeRequest(104, prompt, 1);
  beginCold(executor, request, 0);
  const std::array<uint32_t, 1> checkpoints{boundary};
  executor.setDraftContextPlan(request.id, planDraftContext(0, prompt.size(), checkpoints));
  prefillChunk(executor, request.id, 0, tokens.first(window), pages);
  prefillChunk(executor, request.id, window, tokens.subspan(window, boundary - window), pages);
  auto checkpoint = executor.snapshot(request.id);
  require(checkpoint != nullptr, "full-window checkpoint allocation failed");
  decodeLane(states, 0);
  prefillChunk(executor, request.id, boundary, tokens.subspan(boundary), pages);
  const auto expected = sampleCommittedState(backend, states, 0, boundary);
  executor.end(request.id);
  // With the idle rings reclaimed, the restored lane's rings hold none of the
  // teacher's rows: only the rebuild puts them back.
  releaseIdle(executor);

  request.id = 105;
  beginCold(executor, request, 0);
  restoreActivePrefix(executor, request.id, prompt.size(), boundary, checkpoint);
  prefillChunk(executor, request.id, boundary, tokens.subspan(boundary), pages);
  compareCommittedSamples(expected, sampleCommittedState(backend, states, 0, boundary), true);
  executor.end(request.id);
  std::cout << "full_window_restore=PASS\n";
}

// A cached state's GDN cell and context window, as a restore copies them
// into the lane of a probe request, which ends after. The restore takes the
// lengths of a state at `boundary` with its whole draft window.
struct StateBytes final {
  std::vector<uint8_t> cell;
  std::vector<uint8_t> window;
};

StateBytes restoredBytes(model::Runtime &executor, const model::QwenStateStorage &states,
                         uint64_t probe, uint32_t lane, std::span<const uint32_t> prompt,
                         uint32_t boundary, const std::shared_ptr<const CompositeState> &state) {
  beginCold(executor, makeRequest(probe, {prompt.begin(), prompt.end()}, 1), lane);
  require(!executor.beginRestore(probe, boundary, state, true, {}), "resident restore returned a read");
  const uint32_t window = std::min(boundary, model::ExecutionLimits::draftContextTokens);
  require(states.metadata(lane).lengths ==
              model::QwenLogicalLengths{boundary, boundary - window, window, boundary},
          "a captured state's lengths are not those of its boundary");
  StateBytes bytes{bytesOf(states.current(lane).stateBase), bytesOf(states.window(lane))};
  executor.end(probe);
  return bytes;
}

// The rows of the positions a context window holds at `boundary`, the last
// 2048 before it (slot position % 2048): each slot's codes, then its group
// parameters. The window's other slots hold nothing a restore reads.
std::vector<uint8_t> windowRows(const std::vector<uint8_t> &window, uint32_t width, uint64_t boundary) {
  constexpr uint64_t slots = model::ExecutionLimits::draftContextTokens;
  const uint64_t codeBytes = width / 2;
  const uint64_t groupBytes = uint64_t{width} / SPLASH_DRAFT_CONTEXT_GROUP * 4;
  const uint64_t parameters = draft_context_codes_bytes(width);
  std::vector<uint8_t> rows;
  for (uint64_t position = boundary - std::min(boundary, slots); position < boundary; ++position) {
    const auto codes = window.begin() + static_cast<std::ptrdiff_t>((position % slots) * codeBytes);
    const auto groups = window.begin() + static_cast<std::ptrdiff_t>(parameters + (position % slots) * groupBytes);
    rows.insert(rows.end(), codes, codes + static_cast<std::ptrdiff_t>(codeBytes));
    rows.insert(rows.end(), groups, groups + static_cast<std::ptrdiff_t>(groupBytes));
  }
  return rows;
}

// The context window of a state captured at `boundary` inside a command over
// [begin, end) holds, in the slot of each position of its window, the row
// the lane's window held as the command found it where the command's rows
// from end - 2048 on took that slot, and the row the command left in it
// otherwise. Returns how many positions came from the window as the command
// found it.
uint64_t requireCapturedWindow(const std::vector<uint8_t> &captured, const std::vector<uint8_t> &before,
                           const std::vector<uint8_t> &after, uint32_t width, uint64_t end,
                           uint64_t boundary, const std::string &label) {
  constexpr uint64_t window = model::ExecutionLimits::draftContextTokens;
  const uint64_t codeBytes = width / 2;
  const uint64_t groupBytes = uint64_t{width} / SPLASH_DRAFT_CONTEXT_GROUP * 4;
  // Every slot's codes come first, then every slot's group parameters.
  const uint64_t parameters = draft_context_codes_bytes(width);
  uint64_t found = 0;
  for (uint64_t position = boundary - std::min(boundary, window); position < boundary; ++position) {
    const uint64_t slot = position % window;
    const bool overwritten = position + window < end;
    const std::vector<uint8_t> &lane = overwritten ? before : after;
    found += overwritten;
    require(std::memcmp(captured.data() + slot * codeBytes, lane.data() + slot * codeBytes, codeBytes) == 0 &&
                std::memcmp(captured.data() + parameters + slot * groupBytes,
                            lane.data() + parameters + slot * groupBytes, groupBytes) == 0,
            label + ": the window's row of position " + std::to_string(position) + " is not the lane's " +
                (overwritten ? "before the command" : "after it"));
  }
  return found;
}

// A prefill command captures states at boundaries inside it and at its end
// (ModelBatchItem::stateCaptures). Two requests prefill one prompt in the same
// commands, the second capturing its states at 1024 and 2080 inside its second
// command, [480, 2112), and at its end. Both leave the same KV of the rows
// before the first of them; on a target without GDN layers, of every row, with
// the same logits and context window. A GDN scan in blocks starts its blocks
// again after a captured state, as the next command's scan does after one that
// ends there, and so rounds the rows after it otherwise than without one. Those
// rows compare with a third request's, whose second command captures its state
// at 1024 as well and ends at 2080: it leaves the same KV and the state that the
// other captured there, bit for bit, and a restore from either state, whose
// first command computes the rings again from the window and captures a state of
// its own, continues bit for bit alike.
//
// That command's rows are nearly as many as the capturing one's, 1,600 to its
// 1,632, since a command's rows pick some of its kernels and its attention's
// splits. One that ended at 1024 would hold 544, for which a GPU of 16 cores
// projects the keys of Qwen3.8-Flash-Next's block index on the ALUs, and from 705
// on the accelerators (ops::selectFloatPlan). The two add their products up in
// another order: with either scan, a few bytes of the pooled keys, which the
// rows past 2,048 tokens pick their blocks by, then differed, and nothing else.
//
// A captured state's window holds the rows of positions whose slots the
// command's later rows took as the lane's window held them before the command,
// before 2048 and once the ring wraps, and the others as the command left them;
// the state at the command's end is the lane's. Commands compare only where a
// Neural Engine split ran in both or in neither: an armed fault
// (--ane-ffn-fault) can stop it inside the command that captures the states.
// The command that ends at a captured boundary compares only where no split ran
// in either: a split cuts a command at half its rows, here at row 1,280 and at
// 1,296, and the rows between then attend in other splits. A target whose
// expert tiles follow their routes runs it with every expert tile staged
// (--siblings-only).
void requireStatesCapturedInsideCommands(model::Runtime &executor, const kv::PageStorage &pages,
                                         model::QwenStateStorage &states, const ops::AneFfn *aneFfn,
                                         std::span<const uint32_t> chat) {
  constexpr uint32_t split = 480, firstCaptured = 1024, secondCaptured = 2080, end = 2112, longer = 2144;
  require(pages.pageCount() > 120, "the KV pool cannot hold the captured-state fixture");
  std::vector<uint32_t> prompt(longer);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = chat[index % chat.size()];
  const std::span<const uint32_t> tokens(prompt);
  const std::span<const uint32_t> shorter = tokens.first(end);
  // Score requests read raw logits.
  const auto scoring = [](uint64_t id, std::span<const uint32_t> scored) {
    EngineRequest request = makeRequest(id, {scored.begin(), scored.end()}, 0);
    for (uint32_t option = 0; option < model::ExecutionLimits::maximumScoreOptions; ++option)
      request.scoreTokens.push_back(1000 + 37 * option);
    return request;
  };
  const auto table = [](std::initializer_list<std::vector<uint32_t>> parts) {
    std::vector<uint32_t> result;
    for (const std::vector<uint32_t> &part : parts)
      result.insert(result.end(), part.begin(), part.end());
    return result;
  };
  // The commands before `split` are the same in every request, so their pages
  // are shared.
  const std::vector<uint32_t> prefix = pageRange(0, split / kv::kPageTokens);
  const std::vector<uint32_t> plainPages = table({prefix, pageRange(15, 51)});
  const std::vector<uint32_t> capturingPages = table({prefix, pageRange(66, 51)});
  const std::array<uint32_t, 2> boundaries{firstCaptured, secondCaptured};
  const std::array<uint32_t, 3> capturedAt{firstCaptured, secondCaptured, end};
  const uint32_t width = states.layout().draft.contextWidth;
  const bool scans = states.layout().target.layers != 0;
  // A prefill of the fixture, which commits, and whether its FFN ran split:
  // the split serves each command it completes (ops::AneFfn::served), not one
  // the GPU ran again alone.
  const auto prefill = [&](uint64_t id, uint32_t position, std::span<const uint32_t> input,
                           const std::vector<uint32_t> &pageTable, std::span<const uint32_t> captureAt = {}) {
    const uint64_t served = aneFfn ? aneFfn->served().commands : 0;
    ModelStepResult result = prefillChunk(executor, id, position, input, pageTable, {}, captureAt);
    require(result.failure.empty(), "a captured-state fixture's prefill failed: " + result.failure);
    return std::pair{std::move(result), aneFfn && aneFfn->served().commands != served};
  };
  // The KV of the rows of [split, stop) is the capturing request's.
  const auto requireCapturingKv = [&](uint32_t stop, const std::string &failure) {
    for (uint32_t page = 0; page < (stop - split) / kv::kPageTokens; ++page) {
      const auto left = pages.spans(15 + page), right = pages.spans(66 + page);
      for (size_t tensor = 0; tensor < left.size(); ++tensor)
        require(std::ranges::equal(left[tensor], right[tensor]),
                failure + ": page " + std::to_string(page) + " tensor " + std::to_string(tensor));
    }
  };

  beginCold(executor, scoring(401, shorter), 0);
  executor.setDraftContextPlan(401, planDraftContext(0, end, boundaries));
  prefill(401, 0, shorter.first(split), plainPages);
  const auto [plain, plainSplit] = prefill(401, split, shorter.subspan(split), plainPages);
  // A score request, which no decode cycle reads a lookup index of, has
  // none.
  requireLookupIndex(executor, 401, {}, "a score request's prompt");
  beginCold(executor, scoring(402, shorter), 1);
  executor.setDraftContextPlan(402, planDraftContext(0, end, boundaries));
  prefill(402, 0, shorter.first(split), capturingPages);
  const std::vector<uint8_t> before = bytesOf(states.window(1));
  // A fault armed for an evaluation past these stops the split inside the
  // command that captures the states (--ane-ffn-fault).
  if (aneFfn)
    std::cout << "evaluations_before_capturing_command=" << aneFfn->served().evaluations << '\n';
  // A mixed window page can hold non-finite BF16 values left by its
  // previous use as packed codes. The first ANE step must ignore the
  // unwritten tail even when the second step fills the rest of the page.
  if (aneFfn && pages.layout().mixed()) {
    const uint32_t cut = split + aneFfn->firstStepRows(end - split);
    if (cut % kv::kPageTokens) {
      const uint32_t base = capturingPages.at(cut / kv::kPageTokens);
      for (uint32_t layer = 0; layer < pages.layout().attentionLayers; ++layer)
        if (pages.layout().windowed(layer)) {
          const auto page = pageOfLayer(pages.layout(), base, layer);
          std::ranges::fill(pages.layerSpans(page, layer)[SPLASH_KV_VALUES], std::byte{0xff});
        }
    }
  }
  const auto [capturing, capturingSplit] = prefill(402, split, shorter.subspan(split), capturingPages, capturedAt);
  const std::vector<uint8_t> after = bytesOf(states.window(1));
  require(states.metadata(0).lengths == states.metadata(1).lengths, "capturing states changed the lane's lengths");
  if (plainSplit == capturingSplit) {
    requireCapturingKv(scans ? firstCaptured : end, "capturing states changed the KV of rows before them");
    require(scans || (capturing.scoreLogits == plain.scoreLogits && bytesOf(states.window(0)) == after),
            "capturing states changed the command's logits or context window");
  }
  executor.end(401);
  std::vector<StateBytes> capturedBytes;
  for (size_t index = 0; index < capturedAt.size(); ++index)
    capturedBytes.push_back(restoredBytes(executor, states, 410, 3, tokens, capturedAt[index], capturing.capturedStates[index]));
  // Below 2048 the command's rows from 2048 on take the first slots; past it
  // the ring wraps.
  require(requireCapturedWindow(capturedBytes[0].window, before, after, width, end, firstCaptured, "captured at 1024") == 64 &&
              requireCapturedWindow(capturedBytes[1].window, before, after, width, end, secondCaptured, "captured at 2080") == 32 &&
              requireCapturedWindow(capturedBytes[2].window, before, after, width, end, end, "captured at 2112") == 0,
          "captured windows took the wrong positions from the lane's window before the command");
  require(std::memcmp(before.data(), after.data(), uint64_t{64} * width / 2) != 0,
          "the command left the slots it overwrote as they were");
  // The lane's state as its codes hold it.
  decodeLane(states, 1);
  require(capturedBytes[2].cell == bytesOf(states.current(1).stateBase) && capturedBytes[2].window == after,
          "the state captured at the command's end is not the lane's");

  // A restore from the state captured at 2080, whose command captures 2112 and
  // computes the rings from the window first.
  const std::vector<uint32_t> resumedPages = table({prefix, pageRange(66, 50), {117, 118}});
  beginCold(executor, scoring(403, tokens), 2);
  restoreActivePrefix(executor, 403, longer, secondCaptured, capturing.capturedStates[1]);
  const std::array<uint32_t, 1> resumedBoundary{end};
  executor.setDraftContextPlan(403, planDraftContext(secondCaptured, longer, resumedBoundary));
  const std::vector<uint8_t> resumedBefore = bytesOf(states.window(2));
  const ModelStepResult resumed =
      prefill(403, secondCaptured, tokens.subspan(secondCaptured), resumedPages, resumedBoundary).first;
  const StateBytes resumedCaptured =
      restoredBytes(executor, states, 410, 3, tokens, end, resumed.capturedStates.front());
  require(requireCapturedWindow(resumedCaptured.window, resumedBefore, bytesOf(states.window(2)), width, longer, end,
                            "captured after a restore") == 32,
          "the window captured after a restore took the wrong positions from the restored window");

  // The request whose second command ends at 2080, and the same restore from
  // its state.
  if (scans) {
    beginCold(executor, makeRequest(404, prompt, 1), 0);
    executor.setDraftContextPlan(404, planDraftContext(0, longer, boundaries));
    const std::vector<uint32_t> endedPages = table({prefix, pageRange(15, 50)});
    prefill(404, 0, tokens.first(split), endedPages);
    const bool endedSplit = prefill(404, split, tokens.subspan(split, secondCaptured - split), endedPages,
                                    std::span(boundaries).first(1)).second;
    const std::shared_ptr<const CompositeState> ended = executor.snapshot(404);
    require(ended != nullptr, "the snapshot of a command that ended at a captured boundary failed");
    executor.end(404);
    const bool alike = !endedSplit && !capturingSplit;
    if (alike) {
      requireCapturingKv(secondCaptured, "a command that went on past a captured state left other KV than one that "
                                         "ended there");
      const StateBytes endedBytes = restoredBytes(executor, states, 410, 3, tokens, secondCaptured, ended);
      require(capturedBytes[1].cell == endedBytes.cell && capturedBytes[1].window == endedBytes.window,
              "a state captured inside a command is not the state of a command that ended there");
      beginCold(executor, scoring(405, tokens), 0);
      restoreActivePrefix(executor, 405, longer, secondCaptured, ended);
      executor.setDraftContextPlan(405, planDraftContext(secondCaptured, longer, resumedBoundary));
      const ModelStepResult fromEnded =
          prefill(405, secondCaptured, tokens.subspan(secondCaptured), table({endedPages, {119, 120}}), resumedBoundary)
              .first;
      require(resumed.scoreLogits == fromEnded.scoreLogits &&
                  bytesOf(states.current(0).stateBase) == bytesOf(states.current(2).stateBase) &&
                  bytesOf(states.window(0)) == bytesOf(states.window(2)),
              "a restore from a captured state continues otherwise than one from a command that ended there");
      executor.end(405);
    }
    std::cout << "captured_state_ends_a_command="
              << (alike ? "PASS" : "SKIP (the Neural Engine split cut the commands at other rows)") << " split="
              << capturingSplit << '/' << plainSplit << '/' << endedSplit << '\n';
  }
  for (const uint64_t id : {402U, 403U})
    executor.end(id);
  // Later checks compare whole draft rings, which the pool would hand out
  // with what these long prompts left in them: they take fresh ones.
  while (executor.releaseIdleBuffer(false)) {
  }
  std::cout << "states_captured_inside_commands=PASS\n";
}

// The rows of the prefill group and prefill passes fixtures: two chunks and
// a part of a third, whose pages the oracle's KV pool holds where the
// target's experts stream.
constexpr uint32_t kGroupFixtureRows = 2 * model::ExecutionLimits::prefillTokenBudget + 512;

// A prefill group (a lane's command of more than a chunk's rows, which a
// target whose experts stream runs layer by layer) leaves what commands of
// its chunks leave, bit for bit: the same score logits, KV, GDN cell (with
// Qwen3.8-Flash-Next's PLE history), draft rings and window and lengths, and
// the same states captured inside a chunk, at a chunk's end and at the
// group's end. One prompt of three chunks (2048, 2048 and 512 rows; the
// middle one carries its state through the group's scratch cell) is
// prefilled in three commands, then on the same pages and lane in one, as
// text and, on a target that serves vision, with an image across the first
// chunk's end, which the group encodes in its first chunk and injects in
// both; then two lanes, the first of whose rows end in the group's first
// chunk off an attention tile, each against commands of the group's chunks.
void requirePrefillGroupMatchesItsChunks(model::Runtime &executor, const kv::PageStorage &pages,
                                         const model::QwenStateStorage &states, std::span<const uint32_t> chat,
                                         bool vision) {
  constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget;
  if (executor.commandLimits().commandRows <= chunk) {
    std::cout << "prefill_group=SKIP (the target runs no prefill groups)\n";
    return;
  }
  constexpr uint32_t rows = kGroupFixtureRows;
  const std::vector<uint32_t> pageTable = pageRange(0, rows / kv::kPageTokens);
  require(pages.pageCount() >= pageTable.size(), "the KV pool cannot hold the prefill group fixture");
  // The requests prefill `rows` of it; a restore probe needs a prompt past
  // the last captured state.
  std::vector<uint32_t> prompt(rows + kv::kPageTokens);
  for (uint32_t index = 0; index < prompt.size(); ++index) prompt[index] = chat[index % chat.size()];
  const std::span<const uint32_t> tokens(prompt);
  const auto scoring = [&](uint64_t id) {
    EngineRequest request = makeRequest(id, {prompt.begin(), prompt.begin() + rows}, 0);
    for (uint32_t option = 0; option < model::ExecutionLimits::maximumScoreOptions; ++option)
      request.scoreTokens.push_back(1000 + 37 * option);
    return request;
  };
  // The same pixels in every request, under a digest of its own, so that
  // each request encodes the image itself.
  const auto withImage = [&](EngineRequest request) {
    request.images = {{chunk - 16, 64, 16, 16, request.id, 0}};
    request.imagePixels.resize(request.images.front().pixelBytes(imagePatchPixels));
    for (size_t index = 0; index < request.imagePixels.size(); ++index)
      request.imagePixels[index] = static_cast<uint8_t>(index * 13 + 7);
    return request;
  };
  constexpr std::array<uint32_t, 4> capturedAt{1024, chunk, chunk + 1024, rows};
  const auto prefill = [&](uint64_t id, uint32_t begin, uint32_t end) {
    std::vector<uint32_t> captures;
    for (const uint32_t boundary : capturedAt)
      if (boundary > begin && boundary <= end) captures.push_back(boundary);
    ModelStepResult result =
        prefillChunk(executor, id, begin, tokens.subspan(begin, end - begin), pageTable, {}, captures);
    require(result.failure.empty(), "a prefill group fixture's prefill failed: " + result.failure);
    return result;
  };
  // What a prefill left on the pages and in the lane.
  const auto kvBytes = [&] {
    std::vector<std::vector<uint8_t>> bytes;
    for (const uint32_t page : pageTable)
      for (const auto &tensor : pages.spans(page)) {
        const auto *data = reinterpret_cast<const uint8_t *>(tensor.data());
        bytes.emplace_back(data, data + tensor.size());
      }
    return bytes;
  };
  // Every captured state holds a whole draft window (planDraftContext).
  const auto start = [&](uint64_t id, bool image) {
    beginCold(executor, image ? withImage(scoring(id)) : scoring(id), 0);
    executor.setDraftContextPlan(id, planDraftContext(0, rows, capturedAt));
  };
  const uint32_t width = states.layout().draft.contextWidth;
  const auto oneLane = [&](bool image) {
    const uint64_t chunks = image ? 503 : 501, grouped = chunks + 1;
    const std::string which = image ? "a prefill group with an image" : "a prefill group";
    start(chunks, image);
    std::vector<std::shared_ptr<const CompositeState>> chunked;
    ModelStepResult last;
    for (uint32_t begin = 0; begin < rows; begin += chunk) {
      last = prefill(chunks, begin, std::min(rows, begin + chunk));
      chunked.insert(chunked.end(), last.capturedStates.begin(), last.capturedStates.end());
    }
    const std::vector<std::vector<uint8_t>> chunkedKv = kvBytes();
    const model::QwenLogicalLengths chunkedLengths = states.metadata(0).lengths;
    const std::vector<uint8_t> chunkedCell = bytesOf(states.current(0).stateBase);
    const std::vector<std::vector<uint16_t>> chunkedRings = committedState(states, 0).rings;
    const std::vector<uint8_t> chunkedWindow = bytesOf(states.window(0));
    executor.end(chunks);
    start(grouped, image);
    const ModelStepResult group = prefill(grouped, 0, rows);
    require(group.scoreLogits == last.scoreLogits, which + ": its score logits differ from its chunks'");
    require(kvBytes() == chunkedKv, which + ": its KV differs from its chunks'");
    require(states.metadata(0).lengths == chunkedLengths && bytesOf(states.current(0).stateBase) == chunkedCell,
            which + ": its GDN cell, PLE history or lengths differ from its chunks'");
    require(committedState(states, 0).rings == chunkedRings && bytesOf(states.window(0)) == chunkedWindow,
            which + ": its draft rings or window differ from its chunks'");
    executor.end(grouped);
    require(chunked.size() == capturedAt.size() && group.capturedStates.size() == capturedAt.size(),
            which + " or its chunks did not capture every state");
    // A state's window holds the rows of the positions below its boundary; a
    // state captured before a whole window's rows keeps in its other slots
    // what its lane held, which differs between the requests.
    for (size_t index = 0; index < capturedAt.size(); ++index) {
      const StateBytes left = restoredBytes(executor, states, 510, 2, tokens, capturedAt[index], chunked[index]);
      const StateBytes right =
          restoredBytes(executor, states, 510, 2, tokens, capturedAt[index], group.capturedStates[index]);
      const std::string at = std::to_string(capturedAt[index]);
      require(left.cell == right.cell, "the GDN cell of the state " + which + " captured at " + at +
                                           " differs from its chunks'");
      require(windowRows(left.window, width, capturedAt[index]) == windowRows(right.window, width, capturedAt[index]),
              "the window of the state " + which + " captured at " + at + " differs from its chunks'");
    }
  };
  oneLane(false);
  if (vision)
    oneLane(true);

  // Two lanes in one group, the first lane's rows all in its first chunk:
  // each lane leaves what it leaves in commands of the group's chunks, the
  // first lane's command the first chunk's. The first lane's rows end off an
  // attention tile, so the chunk ends after the second lane's whole tiles in
  // it, 1024 rows, its last 4 rows empty (model::chunkPartRows).
  constexpr uint32_t firstRows = chunk / 2 - 4, secondRows = chunk + chunk / 2;
  constexpr uint32_t secondCut = (chunk - firstRows) / SPLASH_ATTENTION_TILE_ROWS * SPLASH_ATTENTION_TILE_ROWS;
  constexpr uint32_t firstPages = (firstRows + kv::kPageTokens - 1) / kv::kPageTokens;
  const std::array<std::vector<uint32_t>, 2> lanePages{pageRange(0, firstPages),
                                                       pageRange(firstPages, secondRows / kv::kPageTokens)};
  struct Part final {
    uint32_t lane;
    uint32_t begin;
    uint32_t end;
  };
  // One command of the parts of the requests `ids` (by lane): their score
  // results by lane.
  const auto command = [&](std::array<uint64_t, 2> ids, std::span<const Part> parts) {
    BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> items;
    for (const Part &part : parts) {
      plan.items.push_back({ids[part.lane], part.end - part.begin});
      ModelBatchItem item = withRevision({ids[part.lane], part.begin, part.end - part.begin, lanePages[part.lane]});
      item.inputTokens = tokens.subspan(part.begin, part.end - part.begin);
      items.push_back(std::move(item));
    }
    std::vector<ModelStepResult> results = executor.submit(plan, items, {})->wait();
    require(results.size() == parts.size() &&
                std::ranges::all_of(results, [](const ModelStepResult &result) { return result.failure.empty(); }),
            "a two-lane prefill group fixture's prefill failed");
    return results;
  };
  // A lane's window rows are those of its positions: a lane of fewer rows
  // than a window keeps in its other slots what it held before, which
  // differs between the requests.
  struct LaneState final {
    std::vector<float> scores;
    std::vector<std::vector<uint8_t>> kv;
    model::QwenLogicalLengths lengths;
    std::vector<uint8_t> cell;
    std::vector<std::vector<uint16_t>> rings;
    std::vector<uint8_t> windowRows;
  };
  const auto laneState = [&](uint32_t lane, std::vector<float> scores) {
    std::vector<std::vector<uint8_t>> bytes;
    for (const uint32_t page : lanePages[lane])
      for (const auto &tensor : pages.spans(page)) {
        const auto *data = reinterpret_cast<const uint8_t *>(tensor.data());
        bytes.emplace_back(data, data + tensor.size());
      }
    const model::QwenLogicalLengths lengths = states.metadata(lane).lengths;
    return LaneState{std::move(scores), std::move(bytes), lengths,
                     bytesOf(states.current(lane).stateBase), committedState(states, lane).rings,
                     windowRows(bytesOf(states.window(lane)), width, lengths.targetTokens)};
  };
  const auto startLanes = [&](std::array<uint64_t, 2> ids) {
    for (uint32_t lane = 0; lane < 2; ++lane) {
      const uint32_t laneRows = lane ? secondRows : firstRows;
      EngineRequest request = makeRequest(ids[lane], {prompt.begin(), prompt.begin() + laneRows}, 0);
      request.scoreTokens = scoring(ids[lane]).scoreTokens;
      beginCold(executor, request, lane);
      executor.setDraftContextPlan(ids[lane], planDraftContext(0, laneRows, {}));
    }
  };
  startLanes({511, 512});
  const std::array<Part, 2> firstChunk{{{0, 0, firstRows}, {1, 0, secondCut}}};
  const std::array<Part, 1> secondChunk{{{1, secondCut, secondRows}}};
  const std::vector<ModelStepResult> firstCommand = command({511, 512}, firstChunk);
  const std::vector<ModelStepResult> secondCommand = command({511, 512}, secondChunk);
  const std::array<LaneState, 2> chunkedLanes{laneState(0, firstCommand[0].scoreLogits),
                                              laneState(1, secondCommand[0].scoreLogits)};
  executor.end(511);
  executor.end(512);
  startLanes({521, 522});
  const std::array<Part, 2> together{{{0, 0, firstRows}, {1, 0, secondRows}}};
  const std::vector<ModelStepResult> grouped = command({521, 522}, together);
  for (uint32_t lane = 0; lane < 2; ++lane) {
    const LaneState state = laneState(lane, grouped[lane].scoreLogits);
    const LaneState &chunked = chunkedLanes[lane];
    const std::string which = "lane " + std::to_string(lane) + " of a two-lane prefill group";
    require(!state.scores.empty() && state.scores == chunked.scores,
            which + ": its score logits differ from its chunks'");
    require(state.kv == chunked.kv && state.lengths == chunked.lengths && state.cell == chunked.cell,
            which + ": its KV, GDN cell, PLE history or lengths differ from its chunks'");
    require(state.rings == chunked.rings && state.windowRows == chunked.windowRows,
            which + ": its draft rings or window rows differ from its chunks'");
  }
  executor.end(521);
  executor.end(522);
  while (executor.releaseIdleBuffer(false)) {
  }
  std::cout << "prefill_group_matches_its_chunks=PASS" << (vision ? " images=PASS" : " images=SKIP") << '\n';
}

// A prefill command run in passes over the target's layers
// (BatchPlan::passes), each its own command, leaves what it leaves run
// whole: its score logits, KV, GDN cell, PLE history, lengths, draft rings
// and window, and the states it captures, at three passes and at the most
// (CommandLimits::maximumPasses), and with an image its first pass
// encodes when the target serves vision; so does each lane of a command of
// two, each capturing a state inside its rows and one at their end. On a
// runtime whose commands hold a prefill group's chunks, the command spans
// three chunks, its image the first chunk's end, and the second lane's rows
// run past the first chunk; on one of one chunk, they keep to the chunk, the
// image past the states inside it. A
// pass before the last returns its requests' ids alone. A runtime whose
// commands run whole (the Neural Engine's FFN split) skips it.
void requirePrefillPassesMatchWhole(model::Runtime &executor, const kv::PageStorage &pages,
                                    const model::QwenStateStorage &states, std::span<const uint32_t> chat,
                                    bool vision) {
  const model::CommandLimits limits = executor.commandLimits();
  const uint32_t passes = limits.maximumPasses;
  if (passes <= 1) {
    std::cout << "prefill_passes=SKIP (the runtime runs its prefill commands whole)\n";
    return;
  }
  constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget;
  const bool grouped = limits.commandRows > chunk;
  const uint32_t rows = grouped ? kGroupFixtureRows : chunk;
  const std::vector<uint32_t> pageTable = pageRange(0, rows / kv::kPageTokens);
  require(pages.pageCount() >= pageTable.size(), "the KV pool cannot hold the prefill passes fixture");
  std::vector<uint32_t> prompt(rows + kv::kPageTokens);
  for (uint32_t index = 0; index < prompt.size(); ++index) prompt[index] = chat[index % chat.size()];
  const std::span<const uint32_t> tokens(prompt);
  const std::array<uint32_t, 3> capturedAt =
      grouped ? std::array<uint32_t, 3>{1024, chunk + 1024, rows} : std::array<uint32_t, 3>{512, 1024, rows};
  const uint32_t imageAt = (grouped ? chunk : 3 * chunk / 4) - 16;
  const uint32_t width = states.layout().draft.contextWidth;
  struct Run final {
    std::vector<float> scores;
    std::vector<std::vector<uint8_t>> kv;
    model::QwenLogicalLengths lengths;
    std::vector<uint8_t> cell;
    std::vector<std::vector<uint16_t>> rings;
    std::vector<uint8_t> window;
    std::vector<StateBytes> captured;
  };
  const auto run = [&](uint64_t id, uint32_t split, bool image) {
    EngineRequest request = makeRequest(id, {prompt.begin(), prompt.begin() + rows}, 0);
    for (uint32_t option = 0; option < model::ExecutionLimits::maximumScoreOptions; ++option)
      request.scoreTokens.push_back(1000 + 37 * option);
    // The same pixels in every request, under a digest of its own, so that
    // each request encodes the image itself.
    if (image) {
      request.images = {{imageAt, 64, 16, 16, id, 0}};
      request.imagePixels.resize(request.images.front().pixelBytes(imagePatchPixels));
      for (size_t index = 0; index < request.imagePixels.size(); ++index)
        request.imagePixels[index] = static_cast<uint8_t>(index * 13 + 7);
    }
    beginCold(executor, request, 0);
    executor.setDraftContextPlan(id, planDraftContext(0, rows, capturedAt));
    ModelStepResult last;
    {
      ModelBatchItem item = withRevision({id, 0, rows, pageTable});
      item.inputTokens = tokens.first(rows);
      for (const uint32_t boundary : capturedAt) {
        metal::AllocationFailure refusal;
        std::shared_ptr<StateReservation> reservation = executor.reserveState(id, boundary, refusal);
        require(reservation != nullptr, "the buffers of a state to capture were refused");
        item.stateCaptures.push_back({boundary, std::move(reservation)});
      }
      BatchPlan plan{
          .kind = WorkKind::Prefill, .items = {{id, rows}}, .decodeStage = DecodeStage::Regular, .passes = split};
      for (; plan.pass < split; plan = followingPass(plan, executor.commandLimits().layers)) {
        const uint32_t pass = plan.pass;
        std::vector<ModelStepResult> results = executor.submit(plan, std::span(&item, 1), {})->wait();
        require(results.size() == 1 && results[0].requestId == id && results[0].failure.empty(),
                "a prefill command's pass failed");
        if (pass + 1 < split)
          require(!results[0].consumedPromptTokens && results[0].capturedStates.empty() &&
                      results[0].scoreLogits.empty() && !results[0].finished,
                  "a pass before a command's last committed something");
        else
          last = std::move(results[0]);
      }
    }
    require(last.consumedPromptTokens == rows && last.capturedStates.size() == capturedAt.size(),
            "a command's last pass did not commit its rows and states");
    Run result{last.scoreLogits, {}, states.metadata(0).lengths, bytesOf(states.current(0).stateBase),
               committedState(states, 0).rings, bytesOf(states.window(0)), {}};
    for (const uint32_t page : pageTable)
      for (const auto &tensor : pages.spans(page)) {
        const auto *data = reinterpret_cast<const uint8_t *>(tensor.data());
        result.kv.emplace_back(data, data + tensor.size());
      }
    executor.end(id);
    for (size_t index = 0; index < capturedAt.size(); ++index) {
      StateBytes state = restoredBytes(executor, states, 540, 1, tokens, capturedAt[index], last.capturedStates[index]);
      state.window = windowRows(state.window, width, capturedAt[index]);
      result.captured.push_back(std::move(state));
    }
    return result;
  };
  for (const bool image : vision ? std::vector{false, true} : std::vector{false}) {
    const Run whole = run(image ? 631 : 531, 1, image);
    require(!whole.scores.empty(), "a prefill command run whole scored nothing");
    for (const uint32_t split : {3u, passes}) {
      const Run passed = run((image ? 631 : 531) + split, split, image);
      const std::string which =
          "a prefill command" + std::string(image ? " with an image" : "") + " in " + std::to_string(split) + " passes";
      require(passed.scores == whole.scores, which + ": its score logits differ from the command run whole");
      require(passed.kv == whole.kv, which + ": its KV differs from the command run whole");
      require(passed.lengths == whole.lengths && passed.cell == whole.cell,
              which + ": its GDN cell, PLE history or lengths differ from the command run whole");
      require(passed.rings == whole.rings && passed.window == whole.window,
              which + ": its draft rings or window differ from the command run whole");
      for (size_t index = 0; index < capturedAt.size(); ++index)
        require(passed.captured[index].cell == whole.captured[index].cell &&
                    passed.captured[index].window == whole.captured[index].window,
                which + ": the state it captured at " + std::to_string(capturedAt[index]) +
                    " differs from the command run whole");
    }
  }

  const uint32_t firstRows = grouped ? chunk / 2 : chunk / 4, secondRows = grouped ? chunk + chunk / 2 : chunk / 2;
  const std::array<std::vector<uint32_t>, 2> lanePages{pageRange(0, firstRows / kv::kPageTokens),
                                                       pageRange(firstRows / kv::kPageTokens,
                                                                 secondRows / kv::kPageTokens)};
  const std::array<std::array<uint32_t, 2>, 2> laneCaptures{
      {{firstRows / 2, firstRows}, {secondRows / 3 / kv::kPageTokens * kv::kPageTokens, secondRows}}};
  struct LaneRun final {
    std::vector<float> scores;
    std::vector<std::vector<uint8_t>> kv;
    model::QwenLogicalLengths lengths;
    std::vector<uint8_t> cell;
    std::vector<std::vector<uint16_t>> rings;
    std::vector<uint8_t> windowRows;
    std::vector<StateBytes> captured;
  };
  // The two lanes' command in `split` passes: what each lane leaves.
  const auto runLanes = [&](uint64_t first, uint32_t split) {
    const std::array<uint64_t, 2> ids{first, first + 1};
    BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular, .passes = split};
    std::vector<ModelBatchItem> items;
    for (uint32_t lane = 0; lane < 2; ++lane) {
      const uint32_t laneRows = lane ? secondRows : firstRows;
      EngineRequest request = makeRequest(ids[lane], {prompt.begin(), prompt.begin() + laneRows}, 0);
      for (uint32_t option = 0; option < model::ExecutionLimits::maximumScoreOptions; ++option)
        request.scoreTokens.push_back(1000 + 37 * option);
      beginCold(executor, request, lane);
      executor.setDraftContextPlan(ids[lane], planDraftContext(0, laneRows, laneCaptures[lane]));
      plan.items.push_back({ids[lane], laneRows});
      ModelBatchItem item = withRevision({ids[lane], 0, laneRows, lanePages[lane]});
      item.inputTokens = tokens.first(laneRows);
      for (const uint32_t boundary : laneCaptures[lane]) {
        metal::AllocationFailure refusal;
        std::shared_ptr<StateReservation> reservation = executor.reserveState(ids[lane], boundary, refusal);
        require(reservation != nullptr, "the buffers of a state to capture were refused");
        item.stateCaptures.push_back({boundary, std::move(reservation)});
      }
      items.push_back(std::move(item));
    }
    std::vector<ModelStepResult> last;
    for (; plan.pass < split; plan = followingPass(plan, executor.commandLimits().layers)) {
      const uint32_t pass = plan.pass;
      std::vector<ModelStepResult> results = executor.submit(plan, items, {})->wait();
      require(results.size() == 2 && results[0].requestId == ids[0] && results[1].requestId == ids[1] &&
                  results[0].failure.empty() && results[1].failure.empty(),
              "a two-lane prefill command's pass failed");
      if (pass + 1 < split)
        require(std::ranges::all_of(results,
                                    [](const ModelStepResult &result) {
                                      return !result.consumedPromptTokens && result.capturedStates.empty() &&
                                             result.scoreLogits.empty() && !result.finished;
                                    }),
                "a pass before a two-lane command's last committed something");
      else
        last = std::move(results);
    }
    items.clear();
    std::array<LaneRun, 2> runs;
    for (uint32_t lane = 0; lane < 2; ++lane) {
      require(last[lane].consumedPromptTokens == plan.items[lane].tokenCount &&
                  last[lane].capturedStates.size() == laneCaptures[lane].size(),
              "a two-lane command's last pass did not commit a lane's rows and states");
      LaneRun &run = runs[lane];
      run.scores = last[lane].scoreLogits;
      for (const uint32_t page : lanePages[lane])
        for (const auto &tensor : pages.spans(page)) {
          const auto *data = reinterpret_cast<const uint8_t *>(tensor.data());
          run.kv.emplace_back(data, data + tensor.size());
        }
      run.lengths = states.metadata(lane).lengths;
      run.cell = bytesOf(states.current(lane).stateBase);
      run.rings = committedState(states, lane).rings;
      run.windowRows = windowRows(bytesOf(states.window(lane)), width, run.lengths.targetTokens);
    }
    for (const uint64_t id : ids)
      executor.end(id);
    for (uint32_t lane = 0; lane < 2; ++lane)
      for (size_t index = 0; index < laneCaptures[lane].size(); ++index) {
        const uint32_t boundary = laneCaptures[lane][index];
        StateBytes state = restoredBytes(executor, states, 560, 0, tokens, boundary, last[lane].capturedStates[index]);
        state.window = windowRows(state.window, width, boundary);
        runs[lane].captured.push_back(std::move(state));
      }
    return runs;
  };
  const std::array<LaneRun, 2> whole = runLanes(551, 1);
  for (const uint32_t split : {3u, passes}) {
    const std::array<LaneRun, 2> passed = runLanes(551 + 2 * split, split);
    for (uint32_t lane = 0; lane < 2; ++lane) {
      const std::string which = "lane " + std::to_string(lane) + " of a two-lane prefill command in " +
                                std::to_string(split) + " passes";
      require(!passed[lane].scores.empty() && passed[lane].scores == whole[lane].scores,
              which + ": its score logits differ from the command run whole");
      require(passed[lane].kv == whole[lane].kv, which + ": its KV differs from the command run whole");
      require(passed[lane].lengths == whole[lane].lengths && passed[lane].cell == whole[lane].cell,
              which + ": its GDN cell, PLE history or lengths differ from the command run whole");
      require(passed[lane].rings == whole[lane].rings && passed[lane].windowRows == whole[lane].windowRows,
              which + ": its draft rings or window rows differ from the command run whole");
      for (size_t index = 0; index < laneCaptures[lane].size(); ++index)
        require(passed[lane].captured[index].cell == whole[lane].captured[index].cell &&
                    passed[lane].captured[index].window == whole[lane].captured[index].window,
                which + ": the state it captured at " + std::to_string(laneCaptures[lane][index]) +
                    " differs from the command run whole");
    }
  }
  while (executor.releaseIdleBuffer(false)) {
  }
  std::cout << "prefill_passes_match_whole=PASS passes=3," << passes << (vision ? " images=PASS" : " images=SKIP")
            << " lanes=2\n";
}

// A command's sample counts as weights read on demand the bytes the expert
// store read for it, and no row a streamed PLE table read (WorkCount), on a
// target whose experts and table both stream (--expert-memory,
// --ple-memory): the first decode of `prompt`, whose verify reads inside the
// command the rows of the answer it starts, n-grams no command before it
// took, after a warm-up of a chunk that read both. (runtime_resources_test's
// start that streams a table runs no command.)
void requireWeightReadsAreTheStoresAlone(model::Runtime &executor, const model::LoadedModel &model,
                                         const std::vector<uint32_t> &prompt) {
  const model::ExpertStore *store = model.expertStore();
  const model::SparseRowStore *table = model.streamedTable();
  if (!store || !table) {
    std::cout << "weight_reads=SKIP (the target does not stream both its experts and a PLE table)\n";
    return;
  }
  uint64_t storeBefore = store->readBytes(), tableBefore = table->stats().readBytes;
  (void)executor.warmupPrefill(model::ExecutionLimits::prefillTokenBudget);
  const uint64_t warmupStore = store->readBytes() - storeBefore, warmupTable = table->stats().readBytes - tableBefore;
  require(warmupTable, "the warm-up read no row of the streamed PLE table");
  require(warmupStore, "the warm-up read no expert");
  constexpr uint64_t id = 600;
  const std::vector<uint32_t> pages = pageRange(0, 8);
  beginCold(executor, makeRequest(id, prompt, 16), 0);
  requireOpen(prefillChunk(executor, id, 0, prompt, pages), "the weight reads' decode");
  const BatchPlan plan{.kind = WorkKind::Decode, .items = {{id, 0}}, .decodeStage = DecodeStage::Regular};
  const ModelBatchItem item = withRevision({id, prompt.size(), 0, pages});
  storeBefore = store->readBytes();
  tableBefore = table->stats().readBytes;
  const std::unique_ptr<ModelBatchTicket> ticket = executor.submit(plan, std::span(&item, 1), {});
  const std::vector<ModelStepResult> decoded = ticket->wait();
  require(decoded.size() == 1 && decoded[0].failure.empty(), "the weight reads' decode failed");
  const uint64_t decodeStore = store->readBytes() - storeBefore, decodeTable = table->stats().readBytes - tableBefore;
  require(decodeTable, "the decode read no row of the streamed PLE table");
  require(ticket->sample().work.weightReadBytes == decodeStore,
          "a decode's weight reads are not the bytes the expert store read for it alone");
  executor.end(id);
  while (executor.releaseIdleBuffer(false)) {
  }
  std::cout << "weight_reads=PASS warmup_experts=" << warmupStore << " warmup_table=" << warmupTable
            << " decode_experts=" << decodeStore << " decode_table=" << decodeTable << '\n';
}

// A command's ticket holds the buffers of the states it captures once the
// items it was submitted with are gone, as the engine's are once it has
// submitted them: they go back to the pool only with the states the command
// sealed into them, or unsealed once a ticket dropped unconsumed has waited
// for its command.
void requireCapturesOutliveTheirItems(model::Runtime &executor,
                                      const model::QwenStateStorage &states,
                                      std::span<const uint32_t> chat) {
  constexpr uint32_t tokens = 96;
  constexpr std::array<uint32_t, 2> boundaries{64, tokens};
  std::vector<uint32_t> prompt(tokens);
  for (uint32_t index = 0; index < tokens; ++index)
    prompt[index] = chat[index % chat.size()];
  const auto idle = [&] { return std::pair{states.idleCachedCells(), states.idleWindows()}; };
  // A state's cached cell goes back to the idle pool beside its window, but a
  // cell of no bytes (a target without GDN layers'), which the pool does not
  // count.
  const uint32_t cells = states.layout().target.cellBytes() ? 2 : 0;
  // The prompt's one command for request `id` over `pages`, which captures
  // its states at the boundaries; its items go before it is waited for.
  const std::vector<uint32_t> firstPages = pageRange(116, tokens / kv::kPageTokens);
  const std::vector<uint32_t> secondPages = pageRange(120, tokens / kv::kPageTokens);
  const auto submit = [&](uint64_t id, const std::vector<uint32_t> &pages) {
    beginCold(executor, makeRequest(id, prompt, 1), 0);
    executor.setDraftContextPlan(id, planDraftContext(0, tokens, std::span(boundaries).first(1)));
    ModelBatchItem item = withRevision({id, 0, tokens, pages});
    item.inputTokens = prompt;
    for (const uint32_t boundary : boundaries) {
      metal::AllocationFailure refusal;
      item.stateCaptures.push_back({boundary, executor.reserveState(id, boundary, refusal)});
      require(item.stateCaptures.back().reservation != nullptr,
              "the buffers of a state to capture were refused");
    }
    const BatchPlan plan{.kind = WorkKind::Prefill,
                         .items = {{id, tokens}},
                         .decodeStage = DecodeStage::Regular};
    std::unique_ptr<ModelBatchTicket> ticket =
        executor.submit(plan, std::span<const ModelBatchItem>(&item, 1), {});
    const auto reserved = idle();
    item = {};
    require(idle() == reserved, "a captured state's buffers went back while its command ran");
    return std::pair{std::move(ticket), reserved};
  };
  {
    auto [ticket, reserved] = submit(420, firstPages);
    std::vector<ModelStepResult> result = ticket->wait();
    require(result.size() == 1 && result[0].failure.empty() &&
                result[0].capturedStates.size() == boundaries.size() && idle() == reserved,
            "the command did not seal its states into the buffers reserved for them");
    result.clear();
    require(idle() == std::pair{reserved.first + cells, reserved.second + 2},
            "the captured states' buffers did not go back with the states");
  }
  executor.end(420);
  {
    auto [ticket, reserved] = submit(421, secondPages);
    ticket.reset();
    require(idle() == std::pair{reserved.first + cells, reserved.second + 2},
            "a ticket dropped unconsumed did not give back its states' buffers");
  }
  executor.end(421);
  while (executor.releaseIdleBuffer(false)) {
  }
  std::cout << "captures_outlive_their_items=PASS\n";
}

// A decode cycle's captured state (Runtime::encodeDecodeCaptures, whose fold
// stores the state's codes) holds the codes the codec makes of the state the
// lane itself holds at that page, bit for bit: a cycle that retains exactly
// the rows before its page captures it, and the lane's next cycle, which
// folds those rows as the capture did, leaves the lane's cell at that state.
// Restored, the capture gives that cell's convolution rows and its
// recurrent state through the codes (StateCodecReference.hpp), and the
// auxiliary state of a target whose fold writes it (Inkling-2-Mini's
// convolutions) as the capturing cycle's commit left it in the lane. Beside
// it, a prefill of the same tokens captured at the same page: its own
// arithmetic for the rows past the prompt leaves a state a little off the
// decode's, so its codes are compared for the record only.
void requireDecodeCaptureMatchesTheLane(model::Runtime &executor, model::QwenStateStorage &states,
                                        std::span<const uint32_t> chat) {
  if (!executor.capturesInDecode()) {
    std::cout << "decode_capture=SKIP (the target folds no state in decode)\n";
    return;
  }
  const std::vector<uint32_t> decodePages = pageRange(100, 5), prefillPages = pageRange(105, 5);
  const auto promptOf = [&](uint32_t length) {
    std::vector<uint32_t> tokens(length);
    for (uint32_t index = 0; index < length; ++index)
      tokens[index] = chat[index % chat.size()];
    return tokens;
  };
  // Request `id` on lane 0 from `length` prompt tokens to its first cycle,
  // which captures the page at `boundary` when given one; the rows it
  // retained. It never selects a stop token: a first cycle that keeps a
  // short reply and its end ends its request (the 35B's from 95 of these
  // tokens keeps three and a stop token), and the check runs a cycle after.
  const auto firstCycle = [&](uint64_t id, uint32_t length, std::optional<uint32_t> boundary,
                              std::vector<std::shared_ptr<const CompositeState>> &captured) {
    const std::vector<uint32_t> tokens = promptOf(length);
    EngineRequest request = makeRequest(id, tokens, 64);
    request.flags = RequestIgnoreEndOfSequence;
    beginCold(executor, request, 0);
    executor.setDraftContextPlan(id, planDraftContext(0, length, {}));
    const ModelStepResult prefilled = prefillChunk(executor, id, 0, tokens, decodePages);
    require(prefilled.failure.empty() && prefilled.outputTokens.empty(),
            "a decode capture's prompt ended right after prefill");
    const BatchPlan plan{.kind = WorkKind::Decode, .items = {{id, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item = withRevision({id, length, 0, decodePages});
    if (boundary) {
      metal::AllocationFailure refusal;
      item.stateCaptures.push_back({*boundary, executor.reserveState(id, *boundary, refusal)});
      require(item.stateCaptures.back().reservation != nullptr, "the buffers of a decode capture were refused");
    }
    std::vector<ModelStepResult> results = executor.decode(plan, std::span<const ModelBatchItem>(&item, 1));
    require(results.size() == 1 && results[0].failure.empty() && !results[0].finished,
            "a decode capture's cycle failed or ended its request");
    captured = std::move(results[0].capturedStates);
    return std::pair{static_cast<uint32_t>(states.metadata(0).lengths.targetTokens - length),
                     std::move(results[0].outputTokens)};
  };
  // A prompt whose first cycle retains exactly the rows before a page, the
  // most of them found, so that the fold takes several rows where it can.
  // The cycles take a forced step of a draft's block, the 8 rows the search
  // spans before each page: a forced step teaches neither the step's choice
  // nor the lookup's rates, so the capturing cycle repeats the one the
  // search found.
  uint32_t prompt = 0, boundary = 0;
  std::vector<std::shared_ptr<const CompositeState>> none;
  model::RuntimeInstrumentation::forceStepRows(executor, model::ExecutionLimits::draftQueryRows);
  for (const uint32_t page : {96U, 128U})
    for (uint32_t length = page - 8; length < page; ++length) {
      const uint32_t retained = firstCycle(440 + length, length, std::nullopt, none).first;
      executor.end(440 + length);
      if (length + retained == page && (!prompt || page - length > boundary - prompt)) {
        prompt = length;
        boundary = page;
      }
    }
  require(prompt != 0, "no prompt of 88 to 127 tokens had a first cycle that ended at a page");
  std::vector<std::shared_ptr<const CompositeState>> captured;
  const auto [retained, generated] = firstCycle(430, prompt, boundary, captured);
  require(prompt + retained == boundary && captured.size() == 1 && generated.size() >= retained,
          "the capturing cycle did not retain exactly the rows before its page, as the same cycle did before");
  // The auxiliary state the cycle's commit wrote of exactly those rows.
  const std::vector<uint8_t> auxiliary =
      states.layout().target.auxiliaryBytes ? bytesOf(states.current(0).auxiliary) : std::vector<uint8_t>{};
  // The lane's next cycle folds those rows: its cell is then the state at
  // the page.
  const ModelStepResult next = decodeOne(executor, 430, boundary, decodePages);
  model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
  require(next.failure.empty(), "the cycle after a decode capture failed");
  const model::GdnStateLayout layout = states.layout().target;
  const std::vector<uint8_t> lane = bytesOf(states.current(0).stateBase);
  executor.end(430);
  std::vector<uint32_t> through = promptOf(prompt);
  through.insert(through.end(), generated.begin(), generated.begin() + retained);
  // A restore leaves its request a token to prefill.
  std::vector<uint32_t> probe = through;
  probe.push_back(chat[boundary % chat.size()]);
  const StateBytes fromDecode = restoredBytes(executor, states, 432, 2, probe, boundary, captured.front());

  const bool bfloat = layout.format == ops::GdnStateFormat::BFloat16;
  const uint32_t rows = layout.recurrentGroups * layout.recurrentRows, columns = layout.recurrentColumns;
  const uint64_t carried = uint64_t{layout.convolutionHistory} * layout.convolutionChannels * 2;
  const auto values = [&](const std::vector<uint8_t> &cell, uint32_t layer) {
    const uint8_t *at = cell.data() + layout.convolutionBytes() + uint64_t{layer} * layout.recurrentLayerBytes();
    std::vector<float> result(uint64_t{rows} * columns);
    for (uint64_t index = 0; index < result.size(); ++index) {
      if (bfloat) {
        uint16_t narrow = 0;
        std::memcpy(&narrow, at + index * 2, 2);
        result[index] = test::bf16ToFloat(narrow);
      } else {
        std::memcpy(&result[index], at + index * 4, 4);
      }
    }
    return result;
  };
  uint64_t differing = 0;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const uint64_t rowsAt = uint64_t{layer} * layout.convolutionLayerBytes();
    require(std::memcmp(fromDecode.cell.data() + rowsAt, lane.data() + rowsAt, carried) == 0,
            "a decode capture's convolution rows are not the lane's at its page");
    // A cached state in the running format (--cached-states exact) restores
    // the lane's state bit for bit.
    if (!layout.cachedCodes) {
      const uint64_t stateAt = layout.convolutionBytes() + uint64_t{layer} * layout.recurrentLayerBytes();
      differing += std::memcmp(fromDecode.cell.data() + stateAt, lane.data() + stateAt,
                               uint64_t{rows} * columns * (bfloat ? 2 : 4)) != 0;
      continue;
    }
    // The lane's state through the codec, as a restore of its codes gives it.
    const std::vector<float> state = values(lane, layer), restored = values(fromDecode.cell, layer);
    const std::vector<uint8_t> codes = test::stateCodesReference(state.data(), rows, columns);
    for (uint64_t index = 0; index < state.size(); ++index) {
      uint16_t scale = 0;
      std::memcpy(&scale, codes.data() + state_codec_scales_offset(rows, columns) +
                              index / SPLASH_STATE_CODEC_BLOCK * 2, 2);
      float expected = static_cast<float>(static_cast<int8_t>(codes[index])) * test::bf16ToFloat(scale);
      if (bfloat)
        expected = test::bf16ToFloat(test::floatToBf16(expected));
      differing += expected != restored[index];
    }
  }
  require(differing == 0, "a decode capture restores " + std::to_string(differing) +
                              " recurrent values other than the codes of the lane's state at its page");
  const uint64_t auxiliaryAt = layout.convolutionBytes() + layout.recurrentBytes();
  require(std::equal(auxiliary.begin(), auxiliary.end(),
                     fromDecode.cell.begin() + static_cast<std::ptrdiff_t>(auxiliaryAt)),
          "a decode capture's auxiliary state is not the lane's at its page");

  // For the record: a prefill of the same tokens captured at the same page.
  beginCold(executor, makeRequest(431, through, 1), 1);
  executor.setDraftContextPlan(431, planDraftContext(0, boundary, {}));
  requireOpen(prefillChunk(executor, 431, 0, std::span(through).first(prompt), prefillPages), "decode capture");
  const std::array<uint32_t, 1> end{boundary};
  ModelStepResult rest =
      prefillChunk(executor, 431, prompt, std::span(through).subspan(prompt), prefillPages, {}, end);
  require(rest.failure.empty() && rest.capturedStates.size() == 1, "the prefill capture at the page failed");
  executor.end(431);
  const StateBytes fromPrefill = restoredBytes(executor, states, 433, 2, probe, boundary, rest.capturedStates.front());
  SimilarityAccumulator recurrent;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const std::vector<float> left = values(fromDecode.cell, layer), right = values(fromPrefill.cell, layer);
    for (uint64_t index = 0; index < left.size(); ++index)
      recurrent.add(left[index], right[index]);
  }
  const std::streamsize precision = std::cout.precision(9);
  std::cout << "decode_capture prompt=" << prompt << " rows=" << retained << " lane_codes_equal=1"
            << " auxiliary_bytes_equal=" << auxiliary.size() << " prefill_recurrent_cos=" << recurrent.result().cosine
            << '\n';
  std::cout.precision(precision);
  std::cout << "decode_capture=PASS\n";
}

// `length` tokens of `chat`, repeated as far as they need.
std::vector<uint32_t> repeatedChat(std::span<const uint32_t> chat, uint32_t length) {
  std::vector<uint32_t> tokens(length);
  for (uint32_t index = 0; index < length; ++index)
    tokens[index] = chat[index % chat.size()];
  return tokens;
}

// A request's first decode cycle (from a prompt prefilled in one chunk on
// lane 0): the rows it retained, its output, whether it ended the request and
// the state it captured at a page when given one. `limit` is its output
// limit; `ignoreEnd` lets it pass the target's stop tokens. The caller ends
// the request.
struct FirstCycle final {
  uint32_t retained = 0;
  std::vector<uint32_t> output;
  bool finished = false;
  std::vector<std::shared_ptr<const CompositeState>> captured;
};

FirstCycle runFirstCycle(model::Runtime &executor, const model::QwenStateStorage &states, uint64_t id,
                         std::span<const uint32_t> tokens, uint32_t limit, bool ignoreEnd,
                         std::optional<uint32_t> boundary, const std::vector<uint32_t> &pages) {
  const auto length = static_cast<uint32_t>(tokens.size());
  EngineRequest request = makeRequest(id, {tokens.begin(), tokens.end()}, limit);
  if (ignoreEnd)
    request.flags = RequestIgnoreEndOfSequence;
  beginCold(executor, request, 0);
  executor.setDraftContextPlan(id, planDraftContext(0, length, {}));
  const ModelStepResult prefilled = prefillChunk(executor, id, 0, tokens, pages);
  require(prefilled.failure.empty() && prefilled.outputTokens.empty(),
          "a first cycle's prompt ended right after prefill");
  const BatchPlan plan{.kind = WorkKind::Decode, .items = {{id, 0}}, .decodeStage = DecodeStage::Regular};
  ModelBatchItem item = withRevision({id, length, 0, pages});
  if (boundary) {
    metal::AllocationFailure refusal;
    item.stateCaptures.push_back({*boundary, executor.reserveState(id, *boundary, refusal)});
    require(item.stateCaptures.back().reservation != nullptr, "the buffers of a decode capture were refused");
  }
  std::vector<ModelStepResult> results = executor.decode(plan, std::span<const ModelBatchItem>(&item, 1));
  require(results.size() == 1 && results[0].failure.empty(), "a first cycle failed");
  return {static_cast<uint32_t>(states.metadata(0).lengths.targetTokens - length),
          std::move(results[0].outputTokens), results[0].finished, std::move(results[0].capturedStates)};
}

// The last page promptCrossingAPage tries for `chat`: two past the page the
// chat ends on, so that the prompts of the last two pages repeat a part of
// it, whose second pass a draft and the lookup chains continue far. Qwen's,
// Flint's and Inkling 2's chats of 42 to 60 tokens repeat within 96 and 128,
// Muse Glimmer's of 182 within 224 and 256.
uint32_t lastCrossedPage(std::span<const uint32_t> chat) {
  return static_cast<uint32_t>((chat.size() + kv::kPageTokens - 1) / kv::kPageTokens + 2) * kv::kPageTokens;
}

// A prompt of `chat`, repeated, whose first cycle, a draft's block of rows,
// retains a path that crosses the next page with at least two rows before it:
// the prompt's length and its page, the first page from 96 to the chat's last
// (lastCrossedPage) that a prompt ending 2 to 8 tokens before it crosses. The
// caller forces the cycles' rows.
std::pair<uint32_t, uint32_t> promptCrossingAPage(model::Runtime &executor, const model::QwenStateStorage &states,
                                                  std::span<const uint32_t> chat, uint64_t firstId,
                                                  const std::vector<uint32_t> &pages) {
  for (uint32_t page = 96; page <= lastCrossedPage(chat); page += kv::kPageTokens)
    for (uint32_t length = page - 2; length + 8 >= page; --length) {
      const FirstCycle cycle =
          runFirstCycle(executor, states, firstId + length, repeatedChat(chat, length), 64, true, std::nullopt, pages);
      executor.end(firstId + length);
      if (length + cycle.retained > page)
        return {length, page};
    }
  return {0, 0};
}

// A decode capture at a page strictly inside the path its cycle retained
// holds the bytes a capture at that page holds where the cycle retained
// exactly the rows before it (its codes, or with --cached-states exact the
// running format): the fold takes the path's first rows, whatever the path
// holds past them. That cycle is the same prompt's under an output limit
// that leaves it no more rows; requireDecodeCaptureMatchesTheLane holds such
// a capture to the lane's own state at its page.
void requireCaptureInsideItsPathMatchesExactRows(model::Runtime &executor, model::QwenStateStorage &states,
                                                 std::span<const uint32_t> chat) {
  if (!executor.capturesInDecode()) {
    std::cout << "decode_capture_inside_path=SKIP (the target folds no state in decode)\n";
    return;
  }
  // The first cycles' output limit is 64.
  const std::vector<uint32_t> pages = pageRange(100, requestPages(lastCrossedPage(chat) + 64));
  model::RuntimeInstrumentation::forceStepRows(executor, model::ExecutionLimits::draftQueryRows);
  const auto [length, page] = promptCrossingAPage(executor, states, chat, 2400, pages);
  require(length != 0, "no prompt of 88 to " + std::to_string(lastCrossedPage(chat) - 2) +
                           " tokens had a first cycle that crossed a page");
  const std::vector<uint32_t> tokens = repeatedChat(chat, length);
  const FirstCycle crossing = runFirstCycle(executor, states, 2500, tokens, 64, true, page, pages);
  executor.end(2500);
  require(length + crossing.retained > page && crossing.captured.size() == 1,
          "the cycle that crossed its page did so no longer, or sealed no capture");
  // The output limit counts the first token prefill selected.
  FirstCycle exact;
  for (const uint32_t limit : {page - length + 1, page - length}) {
    exact = runFirstCycle(executor, states, 2501, tokens, limit, true, page, pages);
    executor.end(2501);
    if (length + exact.retained == page)
      break;
  }
  model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
  require(length + exact.retained == page && exact.captured.size() == 1,
          "no output limit left the cycle exactly the rows before its page");
  require(std::ranges::equal(std::span(crossing.output).first(exact.retained),
                             std::span(exact.output).first(exact.retained)),
          "the limited cycle kept another path than the one that crossed its page");
  std::vector<uint32_t> probe = tokens;
  probe.insert(probe.end(), crossing.output.begin(), crossing.output.begin() + (page - length));
  probe.push_back(chat[page % chat.size()]);
  const StateBytes inside = restoredBytes(executor, states, 2502, 2, probe, page, crossing.captured.front());
  const StateBytes atEnd = restoredBytes(executor, states, 2503, 2, probe, page, exact.captured.front());
  const auto differing = [](const std::vector<uint8_t> &left, const std::vector<uint8_t> &right) {
    require(left.size() == right.size(), "two captures' restores differ in size");
    uint64_t count = 0;
    for (size_t index = 0; index < left.size(); ++index)
      count += left[index] != right[index];
    return count;
  };
  const uint64_t cell = differing(inside.cell, atEnd.cell), window = differing(inside.window, atEnd.window);
  std::cout << "decode_capture_inside_path prompt=" << length << " page=" << page << " rows=" << page - length
            << " retained=" << crossing.retained << " cell_bytes_differing=" << cell
            << " window_bytes_differing=" << window << '\n';
  require(cell == 0 && window == 0,
          "a capture inside its cycle's path differs from one whose cycle retained exactly the rows before its page");
  std::cout << "decode_capture_inside_path=PASS\n";
}

// KL divergence of two full softmax distributions, reference first.
double logitDivergence(std::span<const float> reference, std::span<const float> candidate) {
  require(reference.size() == candidate.size(), "logits of different widths");
  const auto logSoftmax = [](std::span<const float> logits) {
    const double most = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (const float logit : logits)
      sum += std::exp(logit - most);
    std::vector<double> result(logits.size());
    for (size_t index = 0; index < logits.size(); ++index)
      result[index] = logits[index] - most - std::log(sum);
    return result;
  };
  const std::vector<double> p = logSoftmax(reference), q = logSoftmax(candidate);
  // A token of no probability (a padded head's rows past its tokens, -inf)
  // adds nothing.
  double divergence = 0.0;
  for (size_t index = 0; index < p.size(); ++index)
    if (p[index] != -INFINITY) divergence += std::exp(p[index]) * (p[index] - q[index]);
  return divergence;
}

// A prompt of 961 tokens prefilled cold, and again from the state its
// prefill captured at 960, restored from RAM and read back from the disk
// tier: the last row's logits. A state read back from the disk restores what
// the RAM copy restores, logit for logit. With --cached-states exact a hit
// is the cold prefill's arithmetic, which splits there too, logit for logit;
// through the codes (the default) its next token is the cold one's and its
// distribution within `kBound` of the cold one's (KL divergence of the hit's
// softmax from the cold one's). The bound is the p99 KL of the release
// logits check's noise floor on Qwen3.8-27B GGUF (1.2e-3); measured on an M5
// Max, the codes' hit left 3.2e-5 on Qwen3.8-27B MLX and 1.8e-6 on
// Qwen3.6-35B-A3B GGUF, and a restore that left the lane's GDN state
// unrestored 0.14 and 0.15.
void requireCacheHitMatchesCold(model::Runtime &executor, std::span<const uint32_t> chat, uint32_t vocabulary,
                                bool exact) {
  // One token past the state, so that the next token's distribution rests on the state rather than on rows
  // prefilled after it.
  constexpr uint32_t kLength = 961, kBoundary = 960;
  constexpr double kBound = 1.2e-3;
  const std::vector<uint32_t> prompt = repeatedChat(chat, kLength);
  const std::span<const uint32_t> tokens(prompt);
  const std::vector<uint32_t> coldPages = pageRange(0, kLength / kv::kPageTokens + 1);
  const auto hitPages = [&](uint32_t first) {
    std::vector<uint32_t> result(coldPages.begin(), coldPages.begin() + kBoundary / kv::kPageTokens);
    for (uint32_t page = 0; page < 2; ++page)
      result.push_back(first + page);
    return result;
  };
  const auto lastLogits = [&] {
    const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, 0);
    require(logits.size() >= vocabulary, "the last row's logits are narrower than the vocabulary");
    return std::vector<float>(logits.begin(), logits.begin() + vocabulary);
  };
  beginCold(executor, makeRequest(2800, prompt, 1), 0);
  const std::array<uint32_t, 1> boundary{kBoundary};
  executor.setDraftContextPlan(2800, planDraftContext(0, kLength, boundary));
  ModelStepResult first = prefillChunk(executor, 2800, 0, tokens.first(kBoundary), coldPages, {}, boundary);
  require(first.failure.empty() && first.capturedStates.size() == 1, "the cold prefill captured no state");
  const std::shared_ptr<const CompositeState> state = first.capturedStates.front();
  prefillChunk(executor, 2800, kBoundary, tokens.subspan(kBoundary), coldPages);
  const std::vector<float> cold = lastLogits();
  executor.end(2800);

  beginCold(executor, makeRequest(2801, prompt, 1), 1);
  restoreActivePrefix(executor, 2801, kLength, kBoundary, state);
  prefillChunk(executor, 2801, kBoundary, tokens.subspan(kBoundary), hitPages(40));
  const std::vector<float> fromRam = lastLogits();
  executor.end(2801);

  std::unique_ptr<StateOffload> write = state->offload({});
  require(write != nullptr, "the disk tier admitted no state");
  while (!write->ready())
    std::this_thread::yield();
  require(write->finish(), "a state's write to the disk tier failed");
  const std::shared_ptr<const CompositeState> disk = write->state();
  write.reset();
  beginCold(executor, makeRequest(2802, prompt, 1), 2);
  std::unique_ptr<StateRestore> read = executor.beginRestore(2802, kBoundary, disk, true, {});
  require(read != nullptr, "a restore from the disk tier returned no read");
  while (!read->ready())
    std::this_thread::yield();
  require(read->finish(), "a restore from the disk tier failed");
  read.reset();
  executor.setDraftContextPlan(2802, planDraftContext(kBoundary, kLength, {}));
  prefillChunk(executor, 2802, kBoundary, tokens.subspan(kBoundary), hitPages(44));
  const std::vector<float> fromDisk = lastLogits();
  executor.end(2802);

  const auto top = [](const std::vector<float> &logits) {
    return static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  };
  const double divergence = logitDivergence(cold, fromRam);
  std::cout << "cache_hit_cold cached_states=" << (exact ? "exact" : "codes") << " cold_top=" << top(cold)
            << " hit_top=" << top(fromRam) << " kl=" << divergence
            << " disk_equal=" << (fromDisk == fromRam) << " exact_equal=" << (fromRam == cold) << '\n';
  require(top(fromRam) == top(cold) && divergence <= kBound,
          "a cache hit's next token or distribution left the cold prefill's bound");
  if (exact)
    require(fromRam == cold, "an exact cached state's hit gave other logits than the cold prefill");
  require(fromDisk == fromRam, "a state read back from the disk tier restored other logits than its RAM copy");
  std::cout << "cache_hit_cold=PASS\n";
}

// A windowed target's hit past its window, as a lane that resumes there reads
// it: the state at two and a half windows (requireCacheHitMatchesCold's is
// inside the first), its tail starting halfway through a window, and the
// window tables of the row after it holding the window units of the blocks
// that tail reaches alone, kv::kAbsentPage below them (Cache::cutPageTable),
// where the cold prefill's hold every block's. Its logits are those of the
// same hit given every block's window units, bit for bit (no kernel reads a
// unit its window has passed), and its next token is the cold one's, its
// distribution within requireCacheHitMatchesCold's bound of the cold one's.
// A layout without a window skips it; so does a pool whose base pages hold
// no restore past one window and the row after it.
void requireWindowedRestoreMatchesCold(model::Runtime &executor, const kv::Layout &layout,
                                       std::span<const uint32_t> chat, uint32_t vocabulary) {
  if (!layout.windowedLayers) {
    std::cout << "windowed_restore_cold=SKIP (the target has no sliding window)\n";
    return;
  }
  constexpr double kBound = 1.2e-3;
  const uint32_t window = layout.windowPages();
  // The state's page, and past it the pages of the row after it in the cold
  // prefill and in each hit.
  const uint32_t statePage = std::min(5 * window / 2, oracleBlocks.stride - 4);
  if (statePage <= window) {
    std::cout << "windowed_restore_cold=SKIP (" << oracleBlocks.stride << " base pages hold no restore past a window of "
              << window << ")\n";
    return;
  }
  const uint32_t boundary = statePage * kv::kPageTokens, length = boundary + 1;
  const std::vector<uint32_t> prompt = repeatedChat(chat, length);
  const std::span<const uint32_t> tokens(prompt);
  const std::vector<uint32_t> coldPages = pageRange(0, statePage + 1);
  const auto lastLogits = [&] {
    const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, 0);
    require(logits.size() >= vocabulary, "the last row's logits are narrower than the vocabulary");
    return std::vector<float>(logits.begin(), logits.begin() + vocabulary);
  };

  beginCold(executor, makeRequest(2810, prompt, 1), 0);
  const std::array<uint32_t, 1> captureAt{boundary};
  executor.setDraftContextPlan(2810, planDraftContext(0, length, captureAt));
  std::shared_ptr<const CompositeState> state;
  for (uint32_t begin = 0; begin < boundary; begin += model::ExecutionLimits::prefillTokenBudget) {
    const uint32_t end = std::min(boundary, begin + model::ExecutionLimits::prefillTokenBudget);
    ModelStepResult chunk = prefillChunk(executor, 2810, begin, tokens.subspan(begin, end - begin), coldPages, {},
                                         end == boundary ? std::span<const uint32_t>(captureAt) : std::span<const uint32_t>());
    require(chunk.failure.empty(), "the windowed restore's cold prefill failed");
    if (end == boundary) state = chunk.capturedStates.front();
  }
  prefillChunk(executor, 2810, boundary, tokens.subspan(boundary), coldPages);
  const std::vector<float> cold = lastLogits();
  executor.end(2810);

  // The row after the state on the restored prefix's pages and a page of its
  // own, its window tables absent below `firstUnit`.
  const auto hit = [&](uint64_t id, uint32_t lane, uint32_t firstUnit) {
    beginCold(executor, makeRequest(id, prompt, 1), lane);
    restoreActivePrefix(executor, id, length, boundary, state);
    std::vector<uint32_t> pages(coldPages.begin(), coldPages.begin() + statePage);
    pages.push_back(statePage + 1 + lane);
    const BatchPlan plan{.kind = WorkKind::Prefill, .items = {{id, 1}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item = withRevision({id, boundary, 1, pages});
    std::vector<std::vector<uint32_t>> windows(item.windowTables.begin(), item.windowTables.end());
    for (std::vector<uint32_t> &table : windows)
      std::fill(table.begin(), table.begin() + firstUnit, kv::kAbsentPage);
    item.windowTables = windows;
    item.inputTokens = tokens.subspan(boundary);
    const std::vector<ModelStepResult> result =
        executor.submit(plan, std::span<const ModelBatchItem>(&item, 1), {})->wait();
    require(result.size() == 1 && result[0].failure.empty() && result[0].consumedPromptTokens == 1,
            "a windowed restore's row after its state failed");
    std::vector<float> logits = lastLogits();
    executor.end(id);
    return logits;
  };
  const std::vector<float> whole = hit(2811, 1, 0), trimmed = hit(2812, 2, statePage - window);

  const auto order = [](const std::vector<float> &logits) {
    std::vector<uint32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0u);
    std::partial_sort(ids.begin(), ids.begin() + 2, ids.end(),
                      [&](uint32_t left, uint32_t right) { return logits[left] > logits[right]; });
    return std::pair{ids[0], ids[1]};
  };
  const double divergence = logitDivergence(cold, trimmed);
  const auto [coldTop, coldSecond] = order(cold);
  const auto [hitTop, hitSecond] = order(trimmed);
  std::cout << "windowed_restore_cold window_pages=" << window << " state_page=" << statePage
            << " first_unit=" << statePage - window << " cold_top=" << coldTop
            << " cold_margin=" << cold[coldTop] - cold[coldSecond] << " hit_top=" << hitTop
            << " hit_margin=" << trimmed[hitTop] - trimmed[hitSecond] << " kl=" << divergence
            << " trimmed_equal=" << (trimmed == whole) << '\n';
  require(trimmed == whole, "a restore past its window read a window unit its tail does not hold");
  require(hitTop == coldTop && divergence <= kBound,
          "a hit past the window left the cold prefill's next token or bound");
  std::cout << "windowed_restore_cold=PASS\n";
}

// A conversation's next turn whose prompt renders its reply back resumes
// from the reply's state at its last page, which the reply's decode captured
// (Engine::reserveReplyCapture reserves each page a cycle's retained rows may
// reach, Runtime::encodeDecodeCaptures folds it): the next turn's next token
// is a cold prefill's and its distribution within a bound of the cold one's
// that follows how the resumed state was produced. The reply decodes 100
// tokens past a chat prompt of 200 on lane 0, each cycle capturing the page
// its rows may reach as the engine reserves it; the next prompt is the
// prompt, the reply and 9 tokens of a next turn, prefilled whole (cold) and
// from the last page the reply's cycles captured, restored, its rows after
// prefilled (hit).
// The bound: a state a prefill captured holds the prefill's own arithmetic,
// and requireCacheHitMatchesCold bounds its hit by the release logits
// check's noise floor (kBound); so is a state whose decode leaves no
// recurrence in it held here, a target's without GDN layers: its rows are the
// decode steps' projections rather than a prefill's, but none carries an error
// into the next, as a recurrence would (Inkling-2-Mini's hits measure KL 1e-6
// to 7e-6 against the bound). A GDN
// target's decode runs the recurrence a row at a time over the reply's rows
// where a prefill scans them in chunks, which leaves the state it captured a
// little off a prefill's (requireDecodeCaptureMatchesTheLane), in its codes or
// in the running format alike, and no other check bounds a hit of such a
// state: kDecodedRecurrenceBound is twice the largest KL measured, on a
// 16-core M5 Pro (11-23): Qwen3.6-35B-A3B UD-Q4_K_M, an fp32 state through
// its codes 3.0e-3 (the 8-lane runtime's too), in the running format
// (--cached-states exact) 6.4e-3, a bf16 state through its codes 5.8e-5;
// Qwen3.8-27B UD-Q4_K_M through its codes 1.0e-5. The Qwen4 architecture's
// decode drifts further from its prefill: its state is the lane's bit for bit
// (requireDecodeCaptureMatchesTheLane checks its fold), and the next turn's
// KL, the same in repeated runs, is that of its decode against its prefill.
// kQwen4Bound is twice the largest KL measured on the architecture, on a
// 16-core M5 Pro (12-05): Qwen4-35B-A3B MLX 4-bit, an fp32 state through its
// codes 1.36e-2 (the 8-lane runtime's and the 32K spill run's too), in the
// running format 2.85e-2, a bf16 state through its codes 6.0e-3; UD-Q4_K_M
// 8.2e-3, 2.6e-3 and 1.5e-3; Qwen3.8-Flash-Next GSQ-RCO Q2_0 1.6e-3, 1.1e-3
// and 5.8e-4; and Q8_0 on an M3 Ultra, Qwen3.8-Flash-Next 1.08e-2 and
// Qwen4-35B-A3B 8.3e-3. Every other target keeps its bound.
void requireReplyStateMatchesCold(model::Runtime &executor, const model::QwenStateStorage &states,
                                  std::span<const uint32_t> chat, const model::ModelDescriptor &descriptor) {
  if (!executor.capturesInDecode()) {
    std::cout << "reply_state_cold=SKIP (the target folds no state in decode)\n";
    return;
  }
  constexpr uint32_t kPrompt = 200, kReply = 100, kNextTurn = 9;
  constexpr double kBound = 1.2e-3, kDecodedRecurrenceBound = 1.3e-2, kQwen4Bound = 5.7e-2;
  const bool qwen4 = std::holds_alternative<model::Qwen4ExpLayout>(descriptor.target);
  const double bound = !states.layout().target.layers ? kBound : qwen4 ? kQwen4Bound : kDecodedRecurrenceBound;
  const uint32_t vocabulary = descriptor.capabilities.vocabularySize;
  const std::vector<uint32_t> prompt = repeatedChat(chat, kPrompt);
  // A cycle verifies up to a block past the tokens it holds, and the output
  // limit leaves each cycle a block.
  constexpr uint32_t kBlock = model::ExecutionLimits::targetVerifyRows;
  const std::vector<uint32_t> replyPages = pageRange(0, (kPrompt + kReply + 2 * kBlock) / kv::kPageTokens + 1);
  EngineRequest request = makeRequest(2900, prompt, kReply + 2 * kBlock);
  request.flags = RequestIgnoreEndOfSequence;
  beginCold(executor, request, 0);
  executor.setDraftContextPlan(2900, planDraftContext(0, kPrompt, {}));
  requireOpen(prefillChunk(executor, 2900, 0, prompt, replyPages), "reply state");
  std::vector<uint32_t> reply;
  std::shared_ptr<const CompositeState> state;
  uint32_t page = 0, captures = 0;
  while (reply.size() < kReply) {
    const auto held = static_cast<uint32_t>(kPrompt + reply.size());
    const uint32_t next = (held / kv::kPageTokens + 1) * kv::kPageTokens;
    const BatchPlan plan{.kind = WorkKind::Decode, .items = {{2900, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item = withRevision({2900, held, 0, replyPages});
    if (next - held <= kBlock) {
      metal::AllocationFailure refusal;
      item.stateCaptures.push_back({next, executor.reserveState(2900, next, refusal)});
      require(item.stateCaptures.back().reservation != nullptr, "the buffers of a reply's state were refused");
    }
    std::vector<ModelStepResult> results = executor.decode(plan, std::span<const ModelBatchItem>(&item, 1));
    require(results.size() == 1 && results[0].failure.empty() && !results[0].finished &&
                !results[0].outputTokensWithoutKv,
            "a reply's cycle failed or ended it");
    reply.insert(reply.end(), results[0].outputTokens.begin(), results[0].outputTokens.end());
    require(states.metadata(0).lengths.targetTokens == kPrompt + reply.size(),
            "a reply's cycle holds other tokens than it emitted");
    if (!results[0].capturedStates.empty()) {
      state = results[0].capturedStates.front();
      page = next;
      ++captures;
    }
  }
  executor.end(2900);
  require(state != nullptr && page > kPrompt, "the reply's cycles captured no state past its prompt");
  std::vector<uint32_t> turn = prompt;
  turn.insert(turn.end(), reply.begin(), reply.end());
  turn.insert(turn.end(), chat.begin(), chat.begin() + kNextTurn);
  const auto length = static_cast<uint32_t>(turn.size());
  const auto lastLogits = [&] {
    const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, 0);
    require(logits.size() >= vocabulary, "the last row's logits are narrower than the vocabulary");
    return std::vector<float>(logits.begin(), logits.begin() + vocabulary);
  };
  // A one-token budget: each prefill selects its next token itself.
  beginCold(executor, makeRequest(2901, turn, 1), 1);
  executor.setDraftContextPlan(2901, planDraftContext(0, length, {}));
  require(prefillChunk(executor, 2901, 0, turn, pageRange(20, length / kv::kPageTokens + 1)).failure.empty(),
          "the next turn's cold prefill failed");
  const std::vector<float> cold = lastLogits();
  executor.end(2901);
  // The hit's pages below the reply's page hold the reply's K/V.
  std::vector<uint32_t> hitPages(replyPages.begin(), replyPages.begin() + page / kv::kPageTokens);
  for (uint32_t first = 40; hitPages.size() * kv::kPageTokens < length + kv::kPageTokens; ++first)
    hitPages.push_back(first);
  beginCold(executor, makeRequest(2902, turn, 1), 2);
  restoreActivePrefix(executor, 2902, length, page, state);
  require(prefillChunk(executor, 2902, page, std::span(turn).subspan(page), hitPages).failure.empty(),
          "the next turn's prefill from its reply's state failed");
  const std::vector<float> hit = lastLogits();
  executor.end(2902);
  const auto top = [](const std::vector<float> &logits) {
    return static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  };
  const double divergence = logitDivergence(cold, hit);
  std::cout << "reply_state_cold prompt=" << kPrompt << " reply=" << reply.size() << " captures=" << captures
            << " resumed_at=" << page << " next_prompt=" << length << " cold_top=" << top(cold)
            << " hit_top=" << top(hit) << " kl=" << divergence << " bound=" << bound << '\n';
  require(top(hit) == top(cold) && divergence <= bound,
          "a next turn resumed from its reply's state left the cold prefill's next token or bound");
  std::cout << "reply_state_cold=PASS\n";
}

// Fills every byte of a lane's GDN recurrent state, the half of the cell its
// next transition reads, with 0xFF: NaN in either format, which the
// recurrence carries into every row the lane computes. Non-finite KV would
// not do for a GDN target: the paged-attention tile of some GPU families
// gives non-finite keys and values zero weight. A target without GDN layers
// keeps no state but its K/V: the values of its pages `pageTable` in every
// layer (NaN as BF16 and as INT8 or Q4 scales), which every row after
// them attends, and whose product with a probability the tile of the GPUs
// this runs on carries, where its maximum of scores would pass over a NaN key.
void poisonLane(const metal::MetalBackend &backend, const model::QwenStateStorage &states, kv::PageStorage &pages,
                uint32_t lane, std::span<const uint32_t> pageTable) {
  if (!states.layout().target.layers) {
    for (const uint32_t page : pageTable)
      for (uint32_t layer = 0; layer < pages.layers().size(); ++layer) {
        const auto spans = pages.layerSpans(pageOfLayer(pages.layout(), page, layer), layer);
        for (const uint32_t tensor : {SPLASH_KV_VALUES, SPLASH_KV_VALUE_SCALES})
          std::ranges::fill(spans[tensor], std::byte{0xFF});
      }
    return;
  }
  const metal::MetalBuffer recurrent =
      recurrentHalf(backend, states.current(lane), states.layout().target);
  std::memset(recurrent.contents(), 0xFF, recurrent.sizeBytes());
}


// Whether a lane's draft rings hold a BF16 value that is not finite, or
// hold nothing but zero bytes.
bool ringsHoldNonFinite(const model::QwenStateStorage &states, uint32_t lane) {
  for (const model::DFlashDraftRingLayer &layer : states.draft(lane))
    for (const metal::MetalBuffer *tensor : {&layer.keys, &layer.values}) {
      const auto *bits = static_cast<const uint16_t *>(tensor->contents());
      for (uint64_t index = 0; index < tensor->sizeBytes() / sizeof(uint16_t); ++index)
        if ((bits[index] & 0x7F80) == 0x7F80)
          return true;
    }
  return false;
}

bool ringsAreClear(const model::QwenStateStorage &states, uint32_t lane) {
  for (const model::DFlashDraftRingLayer &layer : states.draft(lane))
    for (const metal::MetalBuffer *tensor : {&layer.keys, &layer.values}) {
      const auto *bytes = static_cast<const std::byte *>(tensor->contents());
      if (std::any_of(bytes, bytes + tensor->sizeBytes(),
                      [](std::byte value) { return value != std::byte{0}; }))
        return false;
    }
  return true;
}

// A request whose own state is non-finite fails its lane instead of throwing:
// in a decode beside a healthy lane, which commits and keeps decoding, it
// selects outside the vocabulary; in a prefill chunk, the end of its prompt
// or not, and a constrained prompt's last chunk among them, its last row is
// not finite. The failed lanes emit nothing and the backend stays healthy. The
// GDN cells they return to the pool are cleared or overwritten before a lane
// reads them again, and their draft rings, where the failed cycle left rows
// that are not finite, come back cleared.
void requireNonFiniteRowFailsOnlyItsLane(model::Runtime &executor,
                                         kv::PageStorage &pages,
                                         const model::QwenStateStorage &states,
                                         const metal::MetalBackend &backend,
                                         std::span<const uint32_t> chat,
                                         std::span<const uint32_t> prompt) {
  // The chat ends where the assistant starts reasoning, so a greedy lane does
  // not select a stop token there and both decode lanes stay open after
  // prefill. The prefill and constrained lanes fail whatever their tokens.
  const std::vector<uint32_t> prompt40(chat.end() - 40, chat.end());
  const std::vector<uint32_t> prompt80(prompt.begin(), prompt.begin() + 80);
  const std::vector<uint32_t> pagesA{36, 37};
  const std::vector<uint32_t> pagesB{38, 39};
  const std::vector<uint32_t> pagesC{124, 125, 126};
  const auto inVocabulary = [](const ModelStepResult &result) {
    return std::all_of(result.outputTokens.begin(), result.outputTokens.end(),
                       [](uint32_t token) { return token < targetTokens->vocabulary; });
  };

  beginCold(executor, makeRequest(201, prompt40, 16), 0);
  beginCold(executor, makeRequest(202, prompt40, 16), 1);
  requireOpen(prefillChunk(executor, 201, 0, prompt40, pagesA),
              "non-finite decode fixture");
  requireOpen(prefillChunk(executor, 202, 0, prompt40, pagesB),
              "non-finite decode fixture");
  poisonLane(backend, states, pages, 0, pagesA);
  const BatchPlan plan{.kind = WorkKind::Decode,
                       .items = {{201, 0}, {202, 0}},
                       .decodeStage = DecodeStage::Regular};
  const std::array items{
      withRevision({.requestId = 201, .logicalPosition = 40, .pageTable = pagesA}),
      withRevision({.requestId = 202, .logicalPosition = 40, .pageTable = pagesB})};
  const std::vector<ModelStepResult> decoded = executor.decode(plan, items);
  require(decoded.size() == 2 && !decoded[0].failure.empty() &&
              decoded[0].outputTokens.empty(),
          "a decode from a non-finite state did not fail its lane alone");
  // The poisoned state leaves every token's logit NaN, and a padded head's
  // rows past its tokens -inf, which the failure counts.
  const uint32_t padding = targetPaddingRows;
  require(decoded[0].failure == "target logits had no selectable token: " +
                                    std::to_string(targetTokens->vocabulary - padding) + " NaN, 0 +inf and " +
                                    std::to_string(padding) + " -inf of " +
                                    std::to_string(targetTokens->vocabulary),
          "the failed decode miscounted its logits: " + decoded[0].failure);
  require(decoded[1].failure.empty() && !decoded[1].outputTokens.empty() &&
              !decoded[1].finished && inVocabulary(decoded[1]),
          "a non-finite lane disturbed its healthy neighbour");
  require(ringsHoldNonFinite(states, 0),
          "the failed decode left no row that is not finite in its draft rings");
  executor.end(201);
  // The next start takes the rings the failed lane returned last.
  beginCold(executor, makeRequest(210, prompt40, 16), 0);
  require(ringsAreClear(states, 0),
          "the failed lane's draft rings came back with what it left in them");
  executor.end(210);
  const ModelStepResult continued =
      decodeOne(executor, 202, 40 + decoded[1].outputTokens.size(), pagesB);
  require(continued.failure.empty() && !continued.outputTokens.empty() &&
              inVocabulary(continued),
          "the healthy lane did not keep decoding after its neighbour failed");
  executor.end(202);
  clearOracleBlocks(pages, pagesA);

  beginCold(executor, makeRequest(203, prompt80, 16), 0);
  prefillChunk(executor, 203, 0, std::span(prompt80).first(64), pagesC);
  poisonLane(backend, states, pages, 0, pagesC);
  const ModelStepResult prefilled = prefillChunk(
      executor, 203, 64, std::span(prompt80).subspan(64), pagesC);
  require(!prefilled.failure.empty() && prefilled.outputTokens.empty(),
          "a prefill from a non-finite state did not fail its lane");
  executor.end(203);
  clearOracleBlocks(pages, pagesC);

  // A chunk inside the prompt computes no logits; its last row finds the
  // state that is not finite all the same.
  beginCold(executor, makeRequest(205, prompt80, 16), 0);
  prefillChunk(executor, 205, 0, std::span(prompt80).first(32), pagesC);
  poisonLane(backend, states, pages, 0, pagesC);
  require(!prefillChunk(executor, 205, 32, std::span(prompt80).subspan(32, 32), pagesC)
               .failure.empty(),
          "a prefill chunk inside the prompt from a non-finite state did not fail its lane");
  executor.end(205);
  clearOracleBlocks(pages, pagesC);

  EngineRequest constrained = makeRequest(204, prompt80, 16);
  constrained.constraint = ConstraintMode::TokenMask;
  beginCold(executor, constrained, 0);
  prefillChunk(executor, 204, 0, std::span(prompt80).first(64), pagesC);
  poisonLane(backend, states, pages, 0, pagesC);
  const ModelStepResult constrainedEnd =
      prefillChunk(executor, 204, 64, std::span(prompt80).subspan(64), pagesC);
  require(!constrainedEnd.failure.empty() &&
              constrainedEnd.nextDecodeStage != DecodeStage::ApplyInitialMask,
          "a constrained prompt's last chunk from a non-finite state asked for its first mask");
  executor.end(204);
  clearOracleBlocks(pages, pagesC);
  require(backend.healthy(), "a non-finite lane made the backend unhealthy");
  std::cout << "non_finite_rows=PASS\n";
}

// Decodes the requests together from their prompts' ends until each has
// generated `count` tokens or finished; each one's generated tokens, its
// first, the prefill's selection, included, the decode cycle that returned
// each, and each cycle's anchor, the first token it returned, by index, with
// its drafted tokens and the tokens of the lookup chain it proposed.
struct JointDecode final {
  std::vector<uint32_t> tokens;
  std::vector<uint32_t> cycles;
  std::vector<std::pair<size_t, uint32_t>> drafts;
  std::vector<uint32_t> lookups;
};
std::vector<JointDecode>
decodeTogether(model::Runtime &executor, std::span<const uint64_t> ids,
               uint32_t promptTokens,
               std::span<const std::vector<uint32_t>> pageTables, uint32_t count) {
  std::vector<JointDecode> generated(ids.size());
  std::vector<bool> finished(ids.size(), false);
  for (uint32_t cycle = 0;; ++cycle) {
    BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> items;
    std::vector<size_t> lanes;
    for (size_t index = 0; index < ids.size(); ++index) {
      if (finished[index] || generated[index].tokens.size() >= count)
        continue;
      plan.items.push_back({ids[index], 0});
      items.push_back(withRevision({.requestId = ids[index],
                                    .logicalPosition = promptTokens + generated[index].tokens.size(),
                                    .pageTable = pageTables[index]}));
      lanes.push_back(index);
    }
    if (items.empty())
      return generated;
    const std::vector<ModelStepResult> results = executor.decode(plan, items);
    require(results.size() == items.size(), "a joint decode lost a lane");
    for (size_t index = 0; index < results.size(); ++index) {
      require(results[index].failure.empty(), "a joint decode failed a lane");
      require(results[index].acceptedDraftTokens <= results[index].draftedTokens,
              "a joint decode accepted more draft tokens than it drafted");
      JointDecode &decoded = generated[lanes[index]];
      decoded.drafts.emplace_back(decoded.tokens.size(), results[index].draftedTokens);
      decoded.lookups.push_back(
          static_cast<uint32_t>(model::RuntimeInstrumentation::lookupChain(executor, ids[lanes[index]]).size()));
      decoded.tokens.insert(decoded.tokens.end(), results[index].outputTokens.begin(),
                            results[index].outputTokens.end());
      decoded.cycles.resize(decoded.tokens.size(), cycle);
      finished[lanes[index]] = results[index].finished;
    }
  }
}

// Correct and incorrect lookup buffers must preserve the same-shaped target
// computation and draft context. A sampled burst draws the full target
// distribution with its row's uniform, never the copied token by fiat.
void requireBurstLookupIsVerified(model::Runtime &executor, model::QwenStateStorage &states,
                                    const model::LoadedModel &model, std::span<const uint32_t> seed,
                                    bool crossScheduleBitEquality = false) {
  const uint32_t vocabulary = model.descriptor.capabilities.vocabularySize;
  const ops::StopTokens stops = std::visit([](const auto &weights) { return weights.layout.stopTokens; }, model.target);
  const std::vector<uint32_t> pages = pageRange(0, 8);
  std::vector<uint32_t> prompt(128);
  for (uint32_t at = 0; at < prompt.size(); ++at)
    prompt[at] = seed[at % seed.size()];
  const bool original = executor.telemetry().burstEdit;
  uint32_t sampledRows = 0;
  struct BurstCycleTrace final {
    size_t begin = 0, end = 0;
    std::string detail;
  };
  std::unordered_map<uint64_t, std::vector<BurstCycleTrace>> traces;
  struct BurstExactState final {
    CommittedState state;
    std::vector<uint8_t> window;
    std::vector<float> logits;
  };
  std::optional<BurstExactState> firstBurstState, finalBurstState;
  std::unordered_map<uint64_t, std::vector<float>> firstNormalLogits;
  const auto activeWindow = [&] {
    const auto bytes = bytesOf(states.window(0));
    // The window is packed 4-bit codes followed by group parameters, not
    // BF16 hidden rows. Reuse the oracle's production-layout row extractor.
    const auto &layout = states.layout().draft;
    const auto &lengths = states.metadata(0).lengths;
    require(layout.valid() && layout.contextWidth == model.draft.layout.hiddenSize &&
                bytes.size() >= layout.windowBytes() && lengths.windowEnd <= lengths.targetTokens,
            "Burst window geometry/bounds invalid width=" + std::to_string(layout.contextWidth) +
                " bytes=" + std::to_string(bytes.size()) + " required=" + std::to_string(layout.windowBytes()) +
                " window_end=" + std::to_string(lengths.windowEnd) +
                " target=" + std::to_string(lengths.targetTokens));
    return windowRows(bytes, layout.contextWidth, lengths.windowEnd);
  };
  const auto compareExact = [&](const BurstExactState &actual, const BurstExactState &expected,
                                 const std::string &label) {
    require(actual.logits.size() == expected.logits.size(), label + ": logits shapes differ");
    for (size_t at = 0; at < actual.logits.size(); ++at)
      if (std::bit_cast<uint32_t>(actual.logits[at]) != std::bit_cast<uint32_t>(expected.logits[at]))
        fail(label + ": logits differ row=" + std::to_string(at / vocabulary) + " token=" +
             std::to_string(at % vocabulary) + " actual=" + std::to_string(actual.logits[at]) +
             " expected=" + std::to_string(expected.logits[at]));
    requireSameCommittedState(actual.state, expected.state, label);
    require(actual.window.size() == expected.window.size(), label + ": active window shapes differ");
    const uint64_t width = states.layout().draft.contextWidth;
    const uint64_t codeBytes = width / 2, rowBytes = codeBytes + width / SPLASH_DRAFT_CONTEXT_GROUP * 4;
    const uint64_t end = actual.state.lengths.windowEnd;
    const uint64_t begin = end - std::min<uint64_t>(end, model::ExecutionLimits::draftContextTokens);
    for (size_t at = 0; at < actual.window.size(); ++at)
      if (actual.window[at] != expected.window[at])
        fail(label + ": packed draft context window differs logical_position=" + std::to_string(begin + at / rowBytes) +
             " row_byte=" + std::to_string(at % rowBytes) + " section=" +
             (at % rowBytes < codeBytes ? "codes" : "parameters") +
             " actual=" + std::to_string(actual.window[at]) + " expected=" + std::to_string(expected.window[at]));
  };
  const auto run = [&](uint64_t id, bool enabled, const std::vector<uint32_t> &chain, bool sampled,
                         std::optional<uint32_t> expectedAccepted, bool clearRope = false,
                         bool firstOnly = false, bool draftControl = false, bool exactState = false,
                         bool exerciseBackoff = false) {
    const uint32_t count = exerciseBackoff ? 80 : 48;
    model::RuntimeInstrumentation::setBurstEdit(executor, enabled);
    model::RuntimeInstrumentation::setBurstDraftControl(executor, draftControl);
    EngineRequest request = makeRequest(id, prompt, count);
    request.flags = RequestIgnoreEndOfSequence;
    if (sampled)
      request.sampling = {.temperature = 0.8F, .topP = 1.0F, .topK = 0, .seed = 473};
    beginCold(executor, request, 0);
    requireOpen(prefillChunk(executor, id, 0, prompt, pages), "burst fixture prefill");
    if (!chain.empty())
      model::RuntimeInstrumentation::replaceLookupChain(executor, id, chain);
    if (clearRope)
      model::RuntimeInstrumentation::clearDraftRope(executor);
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    const auto initial = executor.telemetry();
    std::vector<uint32_t> output;
    uint32_t lastWithoutKv = 0;
    unsigned cycle = 0;
    while (output.size() < count) {
      if (enabled && (sampled || (exerciseBackoff && cycle > 0 && cycle <= 4)) &&
          count - output.size() >= model::ExecutionLimits::targetVerifyRows)
        model::RuntimeInstrumentation::replaceLookupChain(executor, id, chain);
      const auto before = executor.telemetry();
      const ModelStepResult result = decodeOne(executor, id, prompt.size() + output.size(), pages);
      const auto after = executor.telemetry();
      require(result.failure.empty() && !result.outputTokens.empty(), "burst fixture decode failed");
      if (exerciseBackoff && cycle <= 4)
        require(after.burstCycles == initial.burstCycles + (cycle == 4 ? 2 : 1),
                "a complete rejection must yield three steps to the draft before retrying");
      ++cycle;
      if (output.empty()) {
        if (enabled && !chain.empty()) {
          require(after.burstCycles == initial.burstCycles + 1 &&
                      after.burstProposedTokens == initial.burstProposedTokens + 15 &&
                      after.burstAcceptedTokens == initial.burstAcceptedTokens + result.acceptedDraftTokens,
                  "burst did not report its measured copied-token acceptance");
          if (expectedAccepted)
            require(result.acceptedDraftTokens == *expectedAccepted &&
                        after.burstRejectedCycles == initial.burstRejectedCycles + (*expectedAccepted < 15),
                    "burst failed to accept the correct buffer or reject the wrong buffer");
        } else {
          require(after.burstCycles == initial.burstCycles, "disabled work ran a lookup-only burst");
        }
      }
      const auto captured = model::RuntimeInstrumentation::takeTargetLogits(executor);
      if (output.size() == 16 && captured.size() == 1)
        firstNormalLogits[id] = {captured[0].begin(), captured[0].begin() + vocabulary};
      if (output.empty() && exactState) {
        require(captured.size() == 1 && expectedAccepted.has_value(),
                "matched Burst fixture did not capture its verified target block");
        BurstExactState current{committedState(executor, states, 0), activeWindow(), captured[0]};
        require(!current.state.rings.empty(), "burst ring fixture has no draft context keys");
        if (!firstBurstState) firstBurstState = std::move(current);
        else compareExact(current, *firstBurstState, "same-16-row Burst first commit id=" + std::to_string(id));
      }
      {
        const auto &metadata = states.metadata(0);
        const uint32_t path = model::RuntimeInstrumentation::lastRetainedRows(executor, 0);
        const auto pending = model::RuntimeInstrumentation::pendingToken(executor, id);
        std::ostringstream detail;
        detail << "id=" << id << " output=[" << output.size() << ',' << output.size() + result.outputTokens.size()
               << ") burst=" << (after.burstCycles != before.burstCycles)
               << " drafted=" << result.draftedTokens << " accepted=" << result.acceptedDraftTokens
               << " retained_mask=0x" << std::hex << path << " pending_path=0x" << metadata.pendingPath << std::dec
               << " target=" << metadata.lengths.targetTokens << " draft_base=" << metadata.lengths.draftBase
               << " draft_end=" << metadata.lengths.draftEnd() << " pending="
               << (pending ? std::to_string(*pending) : "none") << " predictions={";
        if (captured.size() == 1) {
          uint32_t index = 0;
          for (uint32_t mask = path; mask; mask &= mask - 1, ++index) {
            const uint32_t row = std::countr_zero(mask);
            const auto logits = std::span(captured[0]).subspan(uint64_t{row} * vocabulary, vocabulary);
            uint32_t best = 0, second = 0;
            float bestValue = -std::numeric_limits<float>::infinity(), secondValue = bestValue;
            for (uint32_t token = 0; token < vocabulary; ++token) {
              if (std::ranges::find(stops.tokens(), token) != stops.tokens().end()) continue;
              if (logits[token] > bestValue) {
                second = best; secondValue = bestValue; best = token; bestValue = logits[token];
              } else if (logits[token] > secondValue) { second = token; secondValue = logits[token]; }
            }
            detail << " [at=" << output.size() + index + 1 << " row=" << row << " top=" << best << ':' << bestValue
                   << " second=" << second << ':' << secondValue << " gap=" << bestValue - secondValue << ']';
          }
        }
        detail << " }";
        traces[id].push_back({output.size(), output.size() + result.outputTokens.size(), detail.str()});
      }
      if (sampled) {
        if (after.burstCycles != before.burstCycles) {
          require(captured.size() == 1, "sampled burst did not expose its target forward");
          const auto uniforms = model::RuntimeInstrumentation::samplingUniforms(executor, id);
          const uint32_t retained = static_cast<uint32_t>(result.outputTokens.size()) - result.outputTokensWithoutKv;
          const uint32_t path = model::RuntimeInstrumentation::lastRetainedRows(executor, 0);
          const auto pending = model::RuntimeInstrumentation::pendingToken(executor, id);
          require(pending.has_value() && std::popcount(path) == static_cast<int>(retained),
                  "sampled burst did not retain a target path");
          uint32_t index = 0;
          for (uint32_t mask = path; mask; mask &= mask - 1, ++index) {
            const uint32_t row = std::countr_zero(mask);
            const uint32_t selected = index + 1 < retained ? result.outputTokens[index + 1] : *pending;
            const auto logits = std::span(captured[0]).subspan(uint64_t{row} * vocabulary, vocabulary);
            double maximum = -std::numeric_limits<double>::infinity();
            for (uint32_t token = 0; token < vocabulary; ++token)
              if (std::ranges::find(stops.tokens(), token) == stops.tokens().end())
                maximum = std::max(maximum, double(logits[token]));
            double total = 0.0, lower = 0.0, own = 0.0;
            for (uint32_t token = 0; token < vocabulary; ++token) {
              if (std::ranges::find(stops.tokens(), token) != stops.tokens().end())
                continue;
              const double weight = std::exp((double(logits[token]) - maximum) / request.sampling.temperature);
              total += weight;
              if (token < selected) lower += weight;
              if (token == selected) own = weight;
            }
            const double point = uniforms[row] * total;
            require(own > 0.0 && point >= lower - 1e-4 * total && point <= lower + own + 1e-4 * total,
                    "sampled burst selected outside the full target distribution's draw interval");
            ++sampledRows;
          }
        }
      }
      if (output.empty() && firstOnly)
        model::RuntimeInstrumentation::setBurstEdit(executor, false);
      output.insert(output.end(), result.outputTokens.begin(), result.outputTokens.end());
      lastWithoutKv = result.outputTokensWithoutKv;
      require(!result.finished, "ignore-EOS burst fixture stopped early");
    }
    const auto lengths = states.metadata(0).lengths;
    const uint64_t expected = prompt.size() + output.size() - lastWithoutKv;
    require(output.size() == count && lengths.targetTokens == expected &&
                lengths.hasCompleteDraftWindow(model::ExecutionLimits::draftContextTokens),
            "burst boundary id=" + std::to_string(id) + " enabled=" + std::to_string(enabled) +
                " sampled=" + std::to_string(sampled) + " output=" + std::to_string(output.size()) +
                " without_kv=" + std::to_string(lastWithoutKv) + " target=" + std::to_string(lengths.targetTokens) +
                " expected=" + std::to_string(expected) + " draft_base=" + std::to_string(lengths.draftBase) +
                " draft_length=" + std::to_string(lengths.draftLength) +
                " draft_end=" + std::to_string(lengths.draftEnd()));
    if (exactState) {
      BurstExactState current{committedState(executor, states, 0), activeWindow(), {}};
      if (!finalBurstState) finalBurstState = std::move(current);
      else compareExact(current, *finalBurstState, "same-schedule Burst-to-neural final commit id=" + std::to_string(id));
    }
    model::RuntimeInstrumentation::captureTargetLogits(executor, false);
    model::RuntimeInstrumentation::setBurstDraftControl(executor, false);
    executor.end(id);
    return output;
  };
  const std::vector<uint32_t> baseline = run(791, false, {}, false, std::nullopt);
  const std::vector<uint32_t> correct(baseline.begin() + 1, baseline.begin() + 16);
  const auto requireSameOutput = [&](const std::vector<uint32_t> &actual, const std::vector<uint32_t> &expected,
                                      uint64_t actualId, uint64_t expectedId, std::string_view label) {
    const auto difference = std::mismatch(actual.begin(), actual.end(), expected.begin(), expected.end());
    if (difference.first == actual.end() && difference.second == expected.end()) return;
    const size_t at = static_cast<size_t>(difference.first - actual.begin());
    std::ostringstream detail;
    detail << label << " first_difference=" << at << " logical_position=" << prompt.size() + at
           << " expected=" << (difference.second == expected.end() ? "end" : std::to_string(*difference.second))
           << " actual=" << (difference.first == actual.end() ? "end" : std::to_string(*difference.first));
    for (const uint64_t id : {expectedId, actualId})
      for (const auto &trace : traces.at(id))
        if (trace.begin <= at && trace.end >= at) detail << "\n" << trace.detail;
    fail(detail.str());
  };
  requireSameOutput(run(790, false, {}, false, std::nullopt), baseline, 790, 791,
                    "the unchanged neural-draft baseline did not repeat its own continuation");
  // These controls share the exact 16-row target arithmetic and every
  // later neural-draft schedule. They must match every state/logit bit,
  // regardless of rounding differences between an 8-row and 16-row target.
  const auto once = run(797, true, correct, false, 15, false, true, false, true);
  requireSameOutput(run(798, true, correct, false, 15, false, true, true, true), once, 798, 797,
                    "running the draft before the same-16-row target changed its continuation");
  requireSameOutput(run(796, true, correct, false, 15, true, true, false, true), once, 796, 797,
                    "cleared rotation tables changed the same-schedule Burst-to-neural continuation");
  std::cout << "burst_matched_shape=PASS logits_bits=equal GDN_bits=equal rings_bits=equal "
               "normal_draft_continuation=equal poisoned_rope=equal\n";
  // Report the first normal cycle after a single Burst against the normal
  // baseline. Different matrix shapes need not round identically; retain
  // cross-schedule bit equality as an explicitly requested diagnostic below.
  if (firstNormalLogits.contains(791) && firstNormalLogits.contains(797)) {
    const auto &left = firstNormalLogits.at(791), &right = firstNormalLogits.at(797);
    size_t differences = 0;
    double maximum = 0.0;
    const size_t compared = std::min(left.size(), right.size());
    for (size_t at = 0; at < compared; ++at) {
      differences += std::bit_cast<uint32_t>(left[at]) != std::bit_cast<uint32_t>(right[at]);
      maximum = std::max(maximum, std::abs(double(left[at]) - right[at]));
    }
    std::cout << "burst_first_normal_probe scope=root common_output_prefix=16 different_values=" << differences
              << " compared=" << compared << " max_abs_difference=" << maximum << '\n';
  }
  const auto automatic = run(792, true, correct, false, 15);
  std::vector<uint32_t> wrong = correct;
  wrong.front() = (wrong.front() + 1) % targetTokens->vocabulary;
  firstBurstState.reset();
  finalBurstState.reset();
  const auto rejectedOnce = run(801, true, wrong, false, 0, false, true, false, true);
  requireSameOutput(run(802, true, wrong, false, 0, false, true, true, true), rejectedOnce, 802, 801,
                    "running the draft before the same-16-row rejected target changed its continuation");
  std::cout << "burst_matched_rejection=PASS logits_bits=equal GDN_bits=equal rings_bits=equal continuation=equal\n";
  const auto rejected = run(793, true, wrong, false, 0);
  (void)run(803, true, wrong, false, 0, false, false, false, false, true);
  std::cout << "burst_backoff=PASS rejected=1 draft_steps=3 retried=1\n";
  const std::vector<uint32_t> sampled = run(794, true, wrong, true, std::nullopt);
  requireSameOutput(run(795, true, wrong, true, std::nullopt), sampled, 795, 794,
                    "sampled burst did not repeat its own seeded schedule");
  require(sampledRows > 1, "sampled burst checked no target draws");
  std::cout << "burst_verification_controls=PASS accepted=15 rejected=0 sampled_target_draws="
            << sampledRows << '\n';
  const bool equal = once == baseline && automatic == baseline && rejected == baseline;
  std::cout << "cross_schedule_bit_equality=" << (equal ? "equal" : "DIFFERENT")
            << " scope=8-vs-16-row-target diagnostic=" << (crossScheduleBitEquality ? "strict" : "reported") << '\n';
  // An explicit diagnostic retains the original strict assertions and traces.
  // Correctness above always requires bit equality for identical target shapes.
  if (crossScheduleBitEquality) {
    requireSameOutput(once, baseline, 797, 791,
                    "a single accepted Burst changed the subsequent normal-draft continuation");
    requireSameOutput(automatic, baseline, 792, 791,
                    "an accepted automatic lookup-only burst changed the target's continuation");
    requireSameOutput(rejected, baseline, 793, 791,
                    "a rejected lookup-only burst changed the target's continuation");
  }
  model::RuntimeInstrumentation::setBurstEdit(executor, original);
  std::cout << "burst_lookup=PASS accepted=15 rejected=0 sampled_target_draws=" << sampledRows << "\n";
}

// A thinking budget ends thinking with its end tokens whatever the model's
// logits: from the first generated token for a budget of 0, else from the
// one after that many thinking tokens, greedy and sampled, while the draft
// proposes beside it. Once no thinking token is left, the end's tokens
// replace the draft's proposals, so a decode cycle returns as many of them as
// it verifies, and those proposals are not counted as drafted. Lanes decoded
// together end at their own budgets, and one without a budget thinks on.
void requireThinkingBudgetClosesThinking(model::Runtime &executor) {
  const std::vector<uint32_t> &prompt = targetTokens->thinkingPrompt;
  constexpr uint32_t kOutput = 64;
  const auto pageTables = laneTables<3>(100, requestPages(prompt.size() + kOutput));
  const std::array<uint64_t, 3> ids{301, 302, 303};
  uint32_t mostEndCycles = 0;
  for (const std::vector<uint32_t> &end : targetTokens->thinkingEnds) {
    const uint32_t length = static_cast<uint32_t>(end.size());
    for (const float temperature : {0.0F, 0.7F}) {
      for (const uint32_t budget : {0U, 1U, 5U, 12U}) {
        const std::array<std::optional<uint32_t>, 3> budgets{budget, budget + 7,
                                                             std::nullopt};
        for (size_t lane = 0; lane < ids.size(); ++lane) {
          EngineRequest request = makeRequest(ids[lane], prompt, kOutput);
          request.sampling.temperature = temperature;
          request.sampling.seed = 0x5eed + budget;
          if (budgets[lane])
            request.thinkingBudget = ThinkingBudget{*budgets[lane], end, targetTokens->thinkEnd};
          beginCold(executor, request, static_cast<uint32_t>(lane));
          requireOpen(prefillChunk(executor, ids[lane], 0, prompt, pageTables[lane]),
                      "thinking budget fixture");
        }
        const auto generated = decodeTogether(executor, ids, static_cast<uint32_t>(prompt.size()),
                                              pageTables, budget + 7 + length + 4);
        for (size_t lane = 0; lane < ids.size(); ++lane) {
          const std::vector<uint32_t> &tokens = generated[lane].tokens;
          const auto close = std::find(tokens.begin(), tokens.end(), targetTokens->thinkEnd);
          if (!budgets[lane]) {
            require(close == tokens.end(), "a lane without a thinking budget closed its thinking");
            continue;
          }
          const uint32_t first = *budgets[lane];
          require(close != tokens.end() && close - tokens.begin() == first + length - 1 &&
                      std::equal(end.begin(), end.end(), tokens.begin() + first) &&
                      close + 1 != tokens.end(),
                  "a thinking budget of " + std::to_string(first) +
                      " did not end thinking with its end tokens, then go on");
          // A cycle that cuts past its row 0 may return the end's first
          // token alone; each cycle after it returns up to eight of them.
          constexpr uint32_t rows = model::ExecutionLimits::draftQueryRows;
          const std::vector<uint32_t> &cycles = generated[lane].cycles;
          const uint32_t endCycles = cycles[first + length - 1] - cycles[first] + 1;
          require(endCycles <= 1 + (length - 1 + rows - 1) / rows,
                  "a thinking budget's end took a decode cycle per token");
          mostEndCycles = std::max(mostEndCycles, endCycles);
          // A cycle that starts with no thinking token left, its anchor the
          // budget's last thinking token or an end token before the close,
          // proposes the end tokens left, a chain of its own, and none of the
          // draft's: the draft's proposals past them guess at its own thinking
          // path, not at the end, so its tree takes none. Every other cycle
          // proposes the draft's, before the end as many as the thinking
          // tokens left past its anchor, whose rows the end's cutoff leaves.
          for (const auto &[anchor, drafted] : generated[lane].drafts) {
            const uint32_t committed = static_cast<uint32_t>(anchor) + 1;
            const bool ends = committed >= first && committed < first + length;
            const uint32_t proposals = std::min(model::ExecutionLimits::draftProposalTokens,
                                                committed < first ? first - committed : ~0U);
            require(drafted == (ends ? 0 : proposals),
                    "a cycle counted the end tokens it proposed as the draft's, or proposed past the thinking "
                    "it had left: " + std::to_string(drafted) + " drafted at token " + std::to_string(committed));
          }
        }
        for (const uint64_t id : ids)
          executor.end(id);
      }
    }
  }
  std::cout << "thinking_budget=PASS most_end_cycles=" << mostEndCycles << "\n";
}

// A lane thinking under a budget proposes its lookup chain as a lane without
// one does, and grows its tree, no deeper than the thinking tokens it has
// left: the row at which the budget's end begins selects the end whatever a
// row below it proposed. The prompt is the thinking test's with the model's
// own first words of thinking twice over and begun a third time, which it
// goes on repeating however it words them; the lane without a budget shows
// that the prompt holds lookup chains. A lane of five thinking tokens left
// verifies no more than six rows of a step of sixteen.
void requireThinkingBudgetKeepsLookupChains(model::Runtime &executor) {
  const std::array<uint64_t, 2> ids{311, 312};
  constexpr uint32_t kBudget = 120, kWords = 24, kBegun = 8;
  std::vector<uint32_t> prompt = targetTokens->thinkingPrompt;
  // The lanes' tables, for the prompt the words extend below and the budget.
  const auto pageTables = laneTables<2>(100, requestPages(prompt.size() + 2 * kWords + kBegun + kBudget + 8));
  {
    const uint64_t id = 310;
    beginCold(executor, makeRequest(id, prompt, kWords + 8), 0);
    requireOpen(prefillChunk(executor, id, 0, prompt, pageTables[0]), "lookup chain fixture's words");
    std::vector<uint32_t> words = decodeTogether(executor, std::span(&id, 1), static_cast<uint32_t>(prompt.size()),
                                                 std::span(pageTables).first(1), kWords)[0].tokens;
    require(words.size() >= kWords, "the lookup chain fixture's prompt gave too few words");
    words.resize(kWords);
    for (const uint32_t count : {kWords, kWords, kBegun})
      prompt.insert(prompt.end(), words.begin(), words.begin() + count);
    executor.end(id);
  }
  for (size_t lane = 0; lane < ids.size(); ++lane) {
    EngineRequest request = makeRequest(ids[lane], prompt, kBudget + 8);
    if (!lane)
      request.thinkingBudget = ThinkingBudget{kBudget, targetTokens->thinkingEnds[0], targetTokens->thinkEnd};
    beginCold(executor, request, static_cast<uint32_t>(lane));
    requireOpen(prefillChunk(executor, ids[lane], 0, prompt, pageTables[lane]), "lookup chain fixture");
  }
  const auto generated = decodeTogether(executor, ids, static_cast<uint32_t>(prompt.size()), pageTables, kBudget);
  std::array<uint32_t, 2> chained{};
  for (size_t lane = 0; lane < ids.size(); ++lane)
    for (size_t cycle = 0; cycle < generated[lane].drafts.size(); ++cycle) {
      const size_t anchor = generated[lane].drafts[cycle].first;
      const uint32_t chain = generated[lane].lookups[cycle];
      chained[lane] += chain != 0;
      require(lane || anchor + chain < kBudget, "a lane thinking under a budget proposed a lookup chain past its end");
    }
  require(chained[1] != 0, "the lookup chain fixture's prompt gave a lane no lookup chain");
  require(chained[0] != 0, "a lane thinking under a budget proposed no lookup chain");
  for (const uint64_t id : ids)
    executor.end(id);
  EngineRequest request = makeRequest(313, prompt, 32);
  request.thinkingBudget = ThinkingBudget{6, targetTokens->thinkingEnds[0], targetTokens->thinkEnd};
  beginCold(executor, request, 0);
  requireOpen(prefillChunk(executor, request.id, 0, prompt, pageTables[0]), "thinking tree fixture");
  model::RuntimeInstrumentation::forceStepRows(executor, model::ExecutionLimits::targetVerifyRows);
  const ModelStepResult cycle =
      decodeOne(executor, request.id, static_cast<uint32_t>(prompt.size()), pageTables[0]);
  model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
  const uint32_t verified = model::RuntimeInstrumentation::lastVerifyRows(executor, 0);
  require(cycle.failure.empty() && verified > 1 && verified <= 6,
          "a lane of five thinking tokens left verified " + std::to_string(verified) + " rows");
  executor.end(request.id);
  std::cout << "thinking_budget_lookup=PASS cycles_with_chains=" << chained[0] << "/" << chained[1] << "\n";
}

// Decodes constrained requests together as decodeTogether does, from the
// selection of their first tokens on: lane l's mask at output position p,
// whose first token is position 0, is maskAt(l, p).
std::vector<JointDecode>
decodeConstrainedTogether(model::Runtime &executor, std::span<const uint64_t> ids, uint32_t promptTokens,
                          std::span<const std::vector<uint32_t>> pageTables, uint32_t count, const auto &maskAt) {
  BatchPlan first{.kind = WorkKind::Decode, .decodeStage = DecodeStage::ApplyInitialMask};
  std::vector<ModelBatchItem> firstItems;
  for (size_t index = 0; index < ids.size(); ++index) {
    provideMask(executor, ids[index], maskAt(index, 0));
    first.items.push_back({ids[index], 0});
    firstItems.push_back(
        withRevision({.requestId = ids[index], .logicalPosition = promptTokens, .pageTable = pageTables[index]}));
  }
  for (const ModelStepResult &result : executor.decode(first, firstItems))
    require(result.failure.empty() && result.outputTokens.empty() && result.nextDecodeStage == DecodeStage::Regular,
            "a constrained joint decode failed or emitted a first token");
  std::vector<JointDecode> generated(ids.size());
  std::vector<bool> finished(ids.size(), false);
  for (uint32_t cycle = 0;; ++cycle) {
    BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> items;
    std::vector<size_t> lanes;
    for (size_t index = 0; index < ids.size(); ++index) {
      if (finished[index] || generated[index].tokens.size() >= count)
        continue;
      plan.items.push_back({ids[index], 0});
      items.push_back(withRevision({.requestId = ids[index],
                                    .logicalPosition = promptTokens + generated[index].tokens.size(),
                                    .pageTable = pageTables[index]}));
      lanes.push_back(index);
    }
    if (items.empty())
      return generated;
    PendingMaskedDecode pending = beginMaskedDecode(executor, plan, items);
    require(pending.maskRequests.size() == lanes.size(), "a constrained joint decode lost a mask request");
    // The rows of a lane's mask: at its anchor's position, then after each
    // simulated token, at the position past its depth in the lane's tree.
    for (const ModelMaskRequest &request : pending.maskRequests) {
      const size_t index = std::ranges::find(ids, request.requestId) - ids.begin();
      const uint32_t anchor = static_cast<uint32_t>(generated[index].tokens.size());
      std::vector<uint32_t> depths(request.simulationTokens.size(), 0);
      for (size_t row = 1; row < depths.size(); ++row) depths[row] = depths.at(request.parents[row]) + 1;
      std::vector<uint32_t> words;
      std::ranges::copy(maskAt(index, anchor), std::back_inserter(words));
      for (const uint32_t depth : depths) std::ranges::copy(maskAt(index, anchor + depth + 1), std::back_inserter(words));
      provideMask(executor, request.requestId, words);
    }
    const std::vector<ModelStepResult> results = finishMaskedDecode(std::move(pending));
    require(results.size() == items.size(), "a constrained joint decode lost a lane");
    for (size_t index = 0; index < results.size(); ++index) {
      require(results[index].failure.empty(), "a constrained joint decode failed a lane");
      require(results[index].acceptedDraftTokens <= results[index].draftedTokens,
              "a constrained joint decode accepted more draft tokens than it drafted");
      JointDecode &decoded = generated[lanes[index]];
      decoded.drafts.emplace_back(decoded.tokens.size(), results[index].draftedTokens);
      decoded.tokens.insert(decoded.tokens.end(), results[index].outputTokens.begin(),
                            results[index].outputTokens.end());
      decoded.cycles.resize(decoded.tokens.size(), cycle);
      finished[lanes[index]] = results[index].finished;
    }
  }
}

// A constrained request's grammar admits the end of thinking only where the
// thinking text may end, between whole characters, so the end waits for a
// mask that admits it. Here the masks give the bytes of U+20000 as the Qwen
// tokenizer splits them, F0, A0 80 and 80, from the budget's last thinking
// token on (from the first token for a budget of 0) and admit every token
// elsewhere: each budgeted lane thinks past its budget until the character
// is complete and then ends thinking with its end tokens, greedy and sampled,
// lanes decoded together ending at their own budgets. Until its first token
// is selected, the end replaces no draft proposals, as only the verify reads
// the masks; its other tokens replace them as for any request.
void requireConstrainedThinkingEndWaitsForItsMask(model::Runtime &executor) {
  const std::vector<uint32_t> &prompt = targetTokens->thinkingPrompt;
  constexpr std::array<uint32_t, 3> kCharacter{172, 61084, 222};
  constexpr uint32_t kOutput = 64;
  const auto pageTables = laneTables<3>(100, requestPages(prompt.size() + kOutput));
  const std::array<uint64_t, 3> ids{311, 312, 313};
  constexpr uint32_t rows = model::ExecutionLimits::draftQueryRows;
  constexpr uint32_t proposals = model::ExecutionLimits::draftProposalTokens;
  for (const std::vector<uint32_t> &end : targetTokens->thinkingEnds) {
    const uint32_t length = static_cast<uint32_t>(end.size());
    for (const float temperature : {0.0F, 0.7F}) {
      for (const uint32_t budget : {0U, 1U, 5U, 12U}) {
        const std::array<std::optional<uint32_t>, 3> budgets{budget, budget + 7, std::nullopt};
        // Where a lane's character begins.
        const auto character = [&](size_t lane) { return *budgets[lane] ? *budgets[lane] - 1 : 0; };
        for (size_t lane = 0; lane < ids.size(); ++lane) {
          EngineRequest request = makeRequest(ids[lane], prompt, kOutput);
          request.constraint = ConstraintMode::TokenMask;
          request.sampling.temperature = temperature;
          request.sampling.seed = 0x5eed + budget;
          if (budgets[lane])
            request.thinkingBudget = ThinkingBudget{*budgets[lane], end, targetTokens->thinkEnd};
          beginCold(executor, request, static_cast<uint32_t>(lane));
          require(prefillChunk(executor, ids[lane], 0, prompt, pageTables[lane]).nextDecodeStage ==
                      DecodeStage::ApplyInitialMask,
                  "a constrained thinking budget fixture skipped its first mask");
        }
        const auto maskAt = [&](size_t lane, uint32_t position) {
          std::vector<uint32_t> words(targetTokens->maskWords(), ~0U);
          if (budgets[lane] && position >= character(lane) && position < character(lane) + kCharacter.size())
            words = singletonMasks(std::span(kCharacter).subspan(position - character(lane), 1));
          return words;
        };
        const auto generated = decodeConstrainedTogether(
            executor, ids, static_cast<uint32_t>(prompt.size()), pageTables, budget + 7 + length + 6, maskAt);
        for (size_t lane = 0; lane < ids.size(); ++lane) {
          const std::vector<uint32_t> &tokens = generated[lane].tokens;
          const auto close = std::find(tokens.begin(), tokens.end(), targetTokens->thinkEnd);
          if (!budgets[lane]) {
            require(close == tokens.end(), "a constrained lane without a thinking budget closed its thinking");
            continue;
          }
          // The end starts once the character is complete.
          const uint32_t start = character(lane) + static_cast<uint32_t>(kCharacter.size());
          require(tokens.size() > start + length &&
                      std::ranges::equal(kCharacter, std::span(tokens).subspan(character(lane), kCharacter.size())) &&
                      std::ranges::equal(end, std::span(tokens).subspan(start, length)) &&
                      close - tokens.begin() == start + length - 1,
                  "a constrained thinking budget of " + std::to_string(*budgets[lane]) +
                      " did not wait for its mask to end thinking, then go on");
          const std::vector<uint32_t> &cycles = generated[lane].cycles;
          require(cycles[start + length - 1] - cycles[start] + 1 <= 1 + (length - 1 + rows - 1) / rows,
                  "a constrained thinking budget's end took a decode cycle per token");
          // Only a cycle whose anchor is the end's first token or one after
          // it, before the close, proposes the end tokens left, and none of
          // the draft's, whose proposals past them guess at its own thinking
          // path, not at the end. Every other cycle proposes the draft's,
          // before the budget runs out as many as the thinking tokens left
          // past its anchor, whose rows the end's cutoff leaves.
          const uint32_t budgeted = *budgets[lane];
          for (const auto &[anchor, drafted] : generated[lane].drafts) {
            const uint32_t committed = static_cast<uint32_t>(anchor) + 1;
            const bool ends = committed > start && committed < start + length;
            const uint32_t own = std::min(proposals, committed < budgeted ? budgeted - committed : ~0U);
            require(drafted == (ends ? 0 : own),
                    "a constrained cycle counted the end tokens it proposed as the draft's, or proposed past "
                    "the thinking it had left: " + std::to_string(drafted) + " drafted at token " +
                        std::to_string(committed));
          }
        }
        for (const uint64_t id : ids)
          executor.end(id);
      }
    }
  }
  std::cout << "constrained_thinking_budget=PASS\n";
}

// A thinking budget whose model opens its thinking itself
// (ThinkingBudget::start) caps the block its output begins with, or that its
// prompt opened, and ends with it; where the model opens its thinking again
// after text (RequestThinkingReturns), it counts every block the output
// opens, wherever it opens one, from the token after the opening's last, and
// a block the model closes keeps the tokens it left for the next; once none
// is left, the block open takes the end, and the request never selects that
// token again. The model here opens no such block, so the checks name tokens
// of its greedy output g, or the prompt's last, as the opening's last: until
// a block opens, a request decodes as one without a budget, cycle for cycle.
// Inside a block its cycles take other rows, which round otherwise, so the
// block's own tokens are the request's, not g's.
// - The prompt's last token: 3 tokens, then the end.
// - g[0], without RequestThinkingReturns: the same, after g[0].
// - g[k], the first token past g[0] that g has not selected before: without
//   RequestThinkingReturns, g, whose start it is not; with it, the output is
//   g's through it, then the budget's tokens and its end.
// - A token that also ends thinking, under a budget of as many tokens as
//   its first two occurrences lie apart, which its first block does not
//   spend. Decoded one row a cycle, a request computes the rows of one
//   without a budget, so its output is that one's (h) until its budget
//   changes a selection: where h's blocks, by the rules of
//   model/Thinking.hpp, have spent the budget, in a block after the first,
//   it takes the end. The token is the first that h selects three times
//   whose blocks do. In cycles of its own rows the request's output is its
//   own: the end follows where its blocks spend the budget, and no block
//   opens after it.
// - With no token left from the start, a greedy, sampled or constrained
//   request never selects the token its output without a budget selects
//   first, its first token after the prompt, nor a greedy one g[k].
void requireSelfOpeningThinkingBudgetCapsEveryBlock(model::Runtime &executor) {
  const std::vector<uint32_t> &prompt = targetTokens->thinkingPrompt;
  const uint32_t promptTokens = static_cast<uint32_t>(prompt.size());
  constexpr uint32_t kTokens = 64;
  const auto pageTables = laneTables<1>(100, requestPages(promptTokens + kTokens));
  const std::array<uint64_t, 1> ids{331};
  const uint32_t close = targetTokens->thinkEnd;
  const auto decode = [&](std::optional<ThinkingBudget> budget, float temperature, bool constrained,
                           bool returns = true) {
    EngineRequest request = makeRequest(ids[0], prompt, kTokens);
    request.sampling.temperature = temperature;
    request.sampling.seed = 0x5eed;
    if (budget && returns)
      request.flags = RequestThinkingReturns;
    request.thinkingBudget = std::move(budget);
    if (constrained)
      request.constraint = ConstraintMode::TokenMask;
    beginCold(executor, request, 0);
    const ModelStepResult prefilled = prefillChunk(executor, ids[0], 0, prompt, pageTables[0]);
    std::vector<uint32_t> tokens;
    if (constrained) {
      require(prefilled.nextDecodeStage == DecodeStage::ApplyInitialMask,
              "a constrained self-opening thinking budget fixture skipped its first mask");
      const auto everyToken = [](size_t, uint32_t) { return std::vector<uint32_t>(targetTokens->maskWords(), ~0U); };
      tokens = decodeConstrainedTogether(executor, ids, promptTokens, pageTables, kTokens, everyToken)[0].tokens;
    } else {
      requireOpen(prefilled, "self-opening thinking budget");
      tokens = decodeTogether(executor, ids, promptTokens, pageTables, kTokens)[0].tokens;
    }
    executor.end(ids[0]);
    return tokens;
  };
  // Where the budget's end falls due as `tokens` follow the rules
  // (commitThinking, with RequestThinkingReturns): the position after the
  // token that spends a block's last thinking token, and that block, counted
  // from 1; none where no block of theirs does. A block is open from the
  // start where the prompt's last token is `opening`, opens at `opening` and
  // closes at the close or `alsoEnds`; every other token inside one spends a
  // thinking token.
  struct Due final {
    size_t at = 0;
    uint32_t block = 0;
  };
  const auto endDue = [&](std::span<const uint32_t> tokens, uint32_t opening, uint32_t alsoEnds,
                          uint32_t budget) -> std::optional<Due> {
    bool open = prompt.back() == opening;
    uint32_t blocks = open;
    for (size_t at = 0; at < tokens.size(); ++at) {
      if (open && !budget)
        return Due{at, blocks};
      if (!open) {
        open = tokens[at] == opening;
        blocks += open;
      } else if (tokens[at] == close || tokens[at] == alsoEnds) {
        open = false;
      } else {
        --budget;
      }
    }
    return std::nullopt;
  };
  // The block whose budget ran out as an output under the budget follows
  // it, 0 where none did: the end follows where it falls due, and no block
  // opens after it.
  const auto blockOfEnd = [&](const std::vector<uint32_t> &tokens, uint32_t opening, uint32_t alsoEnds,
                              uint32_t budget, const std::vector<uint32_t> &end) {
    const std::optional<Due> due = endDue(tokens, opening, alsoEnds, budget);
    if (!due)
      return 0U;
    const auto ended = tokens.begin() + static_cast<std::ptrdiff_t>(due->at);
    const auto length = static_cast<std::ptrdiff_t>(std::min(end.size(), tokens.size() - due->at));
    require(std::equal(end.begin(), end.begin() + length, ended),
            "a block whose thinking budget ran out did not take its end");
    require(std::find(ended + length, tokens.end(), opening) == tokens.end(),
            "a request whose thinking budget ran out opened another block");
    return due->block;
  };

  const std::vector<uint32_t> g = decode(std::nullopt, 0.0F, false);
  size_t k = 1;
  while (k < g.size() && (g[k] == close || std::find(g.begin(), g.begin() + k, g[k]) != g.begin() + k))
    ++k;
  require(k + 8 < g.size(), "the thinking prompt's greedy output repeats itself from its start");
  for (const std::vector<uint32_t> &end : targetTokens->thinkingEnds) {
    // The output is g's first `opened` tokens, then the block's 3, then
    // the end.
    const auto capped = [&](const std::vector<uint32_t> &tokens, size_t opened) {
      return tokens.size() >= opened + 3 + end.size() && std::equal(g.begin(), g.begin() + opened, tokens.begin()) &&
             std::equal(end.begin(), end.end(), tokens.begin() + opened + 3);
    };
    require(capped(decode(ThinkingBudget{3, end, close, {prompt.back()}}, 0.0F, false, false), 0),
            "a self-opening thinking budget did not cap the block its prompt opened");
    require(capped(decode(ThinkingBudget{3, end, close, {g[0]}}, 0.0F, false, false), 1),
            "a self-opening thinking budget did not cap the block its output began with");
    require(decode(ThinkingBudget{3, end, close, {g[k]}}, 0.0F, false, false) == g,
            "a thinking budget whose output began otherwise capped a block it opened later");
    const std::vector<uint32_t> tokens = decode(ThinkingBudget{3, end, close, {g[k]}}, 0.0F, false);
    require(tokens.size() > k && std::equal(g.begin(), g.begin() + k + 1, tokens.begin()) &&
                blockOfEnd(tokens, g[k], close, 3, end) == 1,
            "a self-opening thinking budget did not cap the block its output opened at token " + std::to_string(k));
  }

  // One row a cycle: h, and the first token it selects three times whose
  // blocks, under the budget its first two occurrences lie apart, spend the
  // budget in a block after the first, where h does not close itself.
  model::RuntimeInstrumentation::forceStepRows(executor, 1);
  const std::vector<uint32_t> h = decode(std::nullopt, 0.0F, false);
  uint32_t repeated = 0, shared = 0;
  std::optional<Due> due;
  for (size_t third = 0; third < h.size() && !due; ++third) {
    std::vector<size_t> occurrences;
    for (size_t index = 0; index <= third && h[third] != close; ++index)
      if (h[index] == h[third])
        occurrences.push_back(index);
    if (occurrences.size() != 3)
      continue;
    repeated = h[third];
    shared = static_cast<uint32_t>(occurrences[1] - occurrences[0]);
    due = endDue(h, repeated, repeated, shared);
    if (due && (due->block < 2 || h[due->at] == close))
      due.reset();
  }
  require(due.has_value(), "the thinking prompt's greedy output selects no token three times whose first block "
                           "leaves a later one the budget's last tokens");
  const ThinkingBudget kept{shared, {close}, repeated, {repeated}};
  const std::vector<uint32_t> reopened = decode(kept, 0.0F, false);
  model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
  require(reopened.size() > due->at &&
              std::equal(h.begin(), h.begin() + static_cast<std::ptrdiff_t>(due->at), reopened.begin()) &&
              blockOfEnd(reopened, repeated, repeated, shared, {close}) == due->block,
          "a self-opening thinking budget did not keep the tokens its first block left for a later one");
  const uint32_t ended = blockOfEnd(decode(kept, 0.0F, false), repeated, repeated, shared, {close});

  for (const bool constrained : {false, true}) {
    for (const float temperature : {0.0F, 0.7F}) {
      const std::vector<uint32_t> reference =
          constrained || temperature > 0.0F ? decode(std::nullopt, temperature, constrained) : g;
      require(!reference.empty() && reference[0] != close, "a self-opening thinking budget fixture closed at once");
      const std::vector<uint32_t> tokens =
          decode(ThinkingBudget{0, {close}, close, {reference[0]}}, temperature, constrained);
      require(!tokens.empty() && std::ranges::find(tokens, reference[0]) == tokens.end(),
              "a request with no thinking token left selected the token that opens a block");
    }
  }
  const std::vector<uint32_t> spent = decode(ThinkingBudget{0, {close}, close, {g[k]}}, 0.0F, false);
  require(spent.size() > k && std::equal(g.begin(), g.begin() + k, spent.begin()) &&
              std::ranges::find(spent, g[k]) == spent.end(),
          "a request with no thinking token left selected the token that opens a block, or another before it");
  std::cout << "self_opening_thinking_budget=PASS first_new_token=" << k << " shared_by=" << repeated
            << " budget=" << shared << " end_at=" << due->at << " block=" << due->block << " cycles_block=" << ended
            << "\n";
}

// A thinking budget whose opening is a message's header
// (RequestThinkingHeader), its recipient the token before its last, opens a
// block only where the request's tokens, its prompt's then its output's, come
// to end with the whole header, and once no thinking token is left, the
// request never selects the recipient right after the header's tokens before
// it, and selects it elsewhere. The model here writes no such header, so the
// checks take headers of three tokens from its greedy output g or the
// prompt's last token. A request with such a budget retains no row past the
// header's last token while no block is open, so its output is g's only
// through the first of them: past it a cycle's rows differ from g's, which
// may select otherwise, as an IQ1 model's do.
// - The prompt's last token, g[0], g[1]: a block opens after g[1], which the
//   prompt began, and holds 3 tokens, then the end.
// - Another token, g[1], g[2], whose last two g writes and whose first it
//   never does, with no thinking token left: no block opens, so the token
//   after the first g[2] is not the end's.
// - With no thinking token left from the start, the prompt's last token,
//   g[0], g[1]: the first token is not g[0], greedy, sampled or constrained
//   (each against its own output without a budget), and g[0] never follows
//   the prompt's last token; and g[j - 1], g[j], g[j + 1], where g[j] first
//   follows g[j - 1] at j, g selects g[j] before and g[j + 1] first at j + 1:
//   the output is g's to j, which holds g[j], and then not g[j], and g[j]
//   never follows g[j - 1], where the draft may propose it, as g writes it.
void requireHeaderThinkingBudget(model::Runtime &executor) {
  const std::vector<uint32_t> &prompt = targetTokens->thinkingPrompt;
  const uint32_t promptTokens = static_cast<uint32_t>(prompt.size());
  const std::array<uint64_t, 1> ids{335};
  const uint32_t close = targetTokens->thinkEnd;
  constexpr uint32_t kTokens = 64;
  const auto pageTables = laneTables<1>(100, requestPages(promptTokens + kTokens));
  const auto decode = [&](std::optional<ThinkingBudget> budget, float temperature, bool constrained) {
    EngineRequest request = makeRequest(ids[0], prompt, kTokens);
    request.sampling.temperature = temperature;
    request.sampling.seed = 0x5eed;
    if (budget)
      request.flags = RequestThinkingReturns | RequestThinkingHeader;
    request.thinkingBudget = std::move(budget);
    if (constrained)
      request.constraint = ConstraintMode::TokenMask;
    beginCold(executor, request, 0);
    const ModelStepResult prefilled = prefillChunk(executor, ids[0], 0, prompt, pageTables[0]);
    std::vector<uint32_t> tokens;
    if (constrained) {
      require(prefilled.nextDecodeStage == DecodeStage::ApplyInitialMask,
              "a constrained header thinking budget fixture skipped its first mask");
      const auto everyToken = [](size_t, uint32_t) { return std::vector<uint32_t>(targetTokens->maskWords(), ~0U); };
      tokens = decodeConstrainedTogether(executor, ids, promptTokens, pageTables, kTokens, everyToken)[0].tokens;
    } else {
      requireOpen(prefilled, "header thinking budget");
      tokens = decodeTogether(executor, ids, promptTokens, pageTables, kTokens)[0].tokens;
    }
    executor.end(ids[0]);
    return tokens;
  };
  // Whether `second` ever follows `first` in the prompt's last token and then
  // the output.
  const auto follows = [&](const std::vector<uint32_t> &tokens, uint32_t first, uint32_t second) {
    uint32_t previous = prompt.back();
    for (const uint32_t token : tokens) {
      if (previous == first && token == second)
        return true;
      previous = token;
    }
    return false;
  };

  const std::vector<uint32_t> g = decode(std::nullopt, 0.0F, false);
  require(g.size() > 16 && std::find(g.begin(), g.begin() + 5, close) == g.begin() + 5,
          "the thinking prompt's greedy output closes its thinking at once");
  for (const std::vector<uint32_t> &end : targetTokens->thinkingEnds) {
    const std::vector<uint32_t> tokens = decode(ThinkingBudget{3, end, close, {prompt.back(), g[0], g[1]}}, 0.0F, false);
    require(tokens.size() >= 5 + end.size() && std::equal(g.begin(), g.begin() + 2, tokens.begin()) &&
                std::equal(end.begin(), end.end(), tokens.begin() + 5),
            "a header thinking budget did not cap the block whose header its prompt began");
  }

  uint32_t other = 100;
  while (std::ranges::find(prompt, other) != prompt.end() || std::ranges::find(g, other) != g.end())
    ++other;
  const std::vector<uint32_t> &longest = *std::ranges::max_element(
      targetTokens->thinkingEnds, {}, [](const std::vector<uint32_t> &end) { return end.size(); });
  const auto cut = static_cast<size_t>(std::ranges::find(g, g[2]) - g.begin());
  const std::vector<uint32_t> spelled = decode(ThinkingBudget{0, longest, close, {other, g[1], g[2]}}, 0.0F, false);
  require(spelled.size() > cut + longest.size() &&
              std::equal(g.begin(), g.begin() + static_cast<std::ptrdiff_t>(cut) + 1, spelled.begin()) &&
              !std::equal(longest.begin(), longest.end(), spelled.begin() + static_cast<std::ptrdiff_t>(cut) + 1),
          "a header the output spells but for its first token opened a block");

  for (const bool constrained : {false, true}) {
    for (const float temperature : {0.0F, 0.7F}) {
      const std::vector<uint32_t> reference =
          constrained || temperature > 0.0F ? decode(std::nullopt, temperature, constrained) : g;
      require(reference.size() > 1, "a header thinking budget fixture ended at once");
      const std::vector<uint32_t> tokens =
          decode(ThinkingBudget{0, {close}, close, {prompt.back(), reference[0], reference[1]}}, temperature,
                 constrained);
      require(!tokens.empty() && tokens[0] != reference[0] && !follows(tokens, prompt.back(), reference[0]),
              "a request with no thinking token left selected a header's recipient after the prompt began it");
    }
  }
  // The first j whose pair with the token before it g has not written before,
  // and whose token it has, whose next token g writes first at j + 1.
  size_t j = 1;
  const auto before = [&](size_t at) { return at ? g[at - 1] : prompt.back(); };
  const auto pairedBefore = [&](size_t at) {
    for (size_t earlier = 0; earlier < at; ++earlier)
      if (before(earlier) == before(at) && g[earlier] == g[at])
        return true;
    return false;
  };
  const auto at = [&](size_t index) { return g.begin() + static_cast<std::ptrdiff_t>(index); };
  while (j + 1 < g.size() &&
         (pairedBefore(j) || std::find(g.begin(), at(j), g[j]) == at(j) ||
          std::find(g.begin(), at(j + 1), g[j + 1]) != at(j + 1)))
    ++j;
  require(j + 1 < g.size(), "the thinking prompt's greedy output selects no token again after another");
  const std::vector<uint32_t> spent = decode(ThinkingBudget{0, {close}, close, {g[j - 1], g[j], g[j + 1]}}, 0.0F, false);
  require(spent.size() > j && std::equal(g.begin(), g.begin() + static_cast<std::ptrdiff_t>(j), spent.begin()) &&
              spent[j] != g[j] && !follows(spent, g[j - 1], g[j]),
          "a request with no thinking token left selected a header's recipient after the header's start, or "
          "another token before it");
  std::cout << "header_thinking_budget=PASS recipient_at=" << j << "\n";
}

// Under --verify-rows all a cycle's rows do not follow its output left, as
// 1.6.2's did not: a lane of 2 to 9 tokens left (a block's rows and one)
// verifies the draft's block a lane of 64 left does, and emits the start of
// what that lane emits, so that an answer under a lower output limit starts
// one under a higher: as many of the tokens that lane's cycle retains as it
// has left, and, where they leave it one token, the anchor that lane goes on
// from, its last token, which needs no cycle of its own (emitTerminalAnchor).
// However many proposals the target accepts, one of the limits leaves that
// one token. It counts as drafted, as 1.6.2 did, the proposals it could
// retain, one fewer than its tokens left or a block's rows, the fewer.
void requireCyclesVerifyTheirOutputLeft(model::Runtime &executor) {
  const std::vector<uint32_t> &prompt = targetTokens->thinkingPrompt;
  // Its pages, for the most tokens left, 64.
  const std::vector<uint32_t> pages = pageRange(100, requestPages(prompt.size() + 64));
  constexpr uint32_t block = model::StepCosts::kNarrowCap;
  static_assert(block == 8, "the output limits run from 2 to a block's rows and one");
  // The tokens the cycle of 64 left emits, then the anchor it goes on from.
  std::vector<uint32_t> longer;
  std::string counts;
  for (const uint32_t left : {64U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U}) {
    EngineRequest request = makeRequest(340 + left, prompt, left);
    request.flags = RequestIgnoreEndOfSequence;
    beginCold(executor, request, 0);
    requireOpen(prefillChunk(executor, request.id, 0, prompt, pages), "an output limit's fixture");
    const ModelStepResult cycle = decodeOne(executor, request.id, prompt.size(), pages);
    const uint32_t rows = model::RuntimeInstrumentation::lastVerifyRows(executor, 0);
    if (longer.empty())
      longer = withAnchor(executor, request.id, cycle.outputTokens);
    executor.end(request.id);
    const size_t emitted = cycle.outputTokens.size();
    require(rows == block && cycle.draftedTokens == std::min(block, left) - 1,
            "a cycle of " + std::to_string(left) + " tokens left verified " + std::to_string(rows) +
                " rows and drafted " + std::to_string(cycle.draftedTokens));
    // All it has left where that is no more than the longer cycle's tokens
    // and next anchor; else the longer cycle's tokens.
    require(emitted == (left <= longer.size() ? left : longer.size() - 1) &&
                std::ranges::equal(cycle.outputTokens, std::span(longer).first(emitted)),
            "a cycle of " + std::to_string(left) + " tokens left emitted " + std::to_string(emitted) +
                " tokens, not the start of a cycle's with more left and its next anchor");
    counts += (counts.empty() ? "" : ",") + std::to_string(emitted);
  }
  std::cout << "output_left_rows=PASS emitted=" << counts << "\n";
}

// A constrained lane's first token at any batch lane: lanes of distinct
// prompts, greedy, whose masks admit every token and which ignore the end of
// sequence, so that no first token is a stop that ends its lane, select
// their first tokens in one plan of two or three lanes
// (DecodeStage::ApplyInitialMask), in either order, as each selects its own
// alone, each lane's selection reading its own row, row = lane, of the
// heads' final hidden (captureFinalHidden, submitInitialSelection).
void requireConstrainedFirstTokensKeepTheirLanes(model::Runtime &executor) {
  const std::vector<uint32_t> &base = targetTokens->thinkingPrompt;
  // The prompt, its reverse, and its second half before its first.
  std::array<std::vector<uint32_t>, 3> prompts{base, std::vector<uint32_t>(base.rbegin(), base.rend()), base};
  std::ranges::rotate(prompts[2], prompts[2].begin() + static_cast<std::ptrdiff_t>(base.size() / 2));
  constexpr uint32_t kOutput = 4;
  const auto pageTables = laneTables<3>(100, requestPages(base.size() + kOutput));
  const std::array<uint64_t, 3> ids{331, 332, 333};
  const auto admitting = [](size_t, uint32_t) { return std::vector<uint32_t>(targetTokens->maskWords(), ~0U); };
  const auto firstTokens = [&](std::span<const size_t> lanes) {
    std::vector<uint64_t> laneIds;
    std::vector<std::vector<uint32_t>> tables;
    for (size_t index = 0; index < lanes.size(); ++index) {
      EngineRequest request = makeRequest(ids[lanes[index]], prompts[lanes[index]], kOutput);
      request.constraint = ConstraintMode::TokenMask;
      request.flags = RequestIgnoreEndOfSequence;
      request.sampling.temperature = 0.0F;
      beginCold(executor, request, static_cast<uint32_t>(index));
      require(prefillChunk(executor, request.id, 0, request.prompt, pageTables[lanes[index]]).nextDecodeStage ==
                  DecodeStage::ApplyInitialMask,
              "a constrained first token's fixture skipped its first mask");
      laneIds.push_back(request.id);
      tables.push_back(pageTables[lanes[index]]);
    }
    const auto generated = decodeConstrainedTogether(executor, laneIds, static_cast<uint32_t>(base.size()), tables,
                                                     1, admitting);
    std::vector<uint32_t> tokens;
    for (size_t index = 0; index < lanes.size(); ++index) {
      require(!generated[index].tokens.empty(), "a constrained lane selected no first token");
      tokens.push_back(generated[index].tokens.front());
      executor.end(laneIds[index]);
    }
    return tokens;
  };
  std::array<uint32_t, 3> alone{};
  for (size_t lane = 0; lane < alone.size(); ++lane)
    alone[lane] = firstTokens(std::array{lane}).front();
  require(alone[0] != alone[1] || alone[1] != alone[2],
          "the constrained first tokens' prompts all select one token alone, which tells no lane from another");
  for (const std::vector<size_t> &lanes : {std::vector<size_t>{0, 1}, {1, 0}, {0, 1, 2}, {2, 0, 1}}) {
    const std::vector<uint32_t> together = firstTokens(lanes);
    for (size_t index = 0; index < lanes.size(); ++index)
      require(together[index] == alone[lanes[index]],
              "a constrained lane's first token at batch lane " + std::to_string(index) + " of " +
                  std::to_string(lanes.size()) + " is not the one it selects alone");
  }
  std::cout << "constrained_first_tokens_keep_their_lanes=PASS\n";
}

// A thinking budget of 0 ends thinking from the first token: the first cycle
// verifies the end's first token and every row after it, whose proposals the
// end's tokens replace. Qwen3.8-Flash-Next's GPU hashes the PLE rows of a
// verify's rows from their tokens and the ones before them, which must be the
// rows the CPU hashes for a prompt of the same tokens (model::qwen4PleRows).
void requireThinkingEndVerifiesItsTokens(model::Runtime &executor, const model::LoadedModel &model) {
  const std::vector<uint32_t> &prompt = targetTokens->thinkingPrompt;
  const std::vector<uint32_t> &end = targetTokens->thinkingEnds[1];
  constexpr uint32_t rows = model::ExecutionLimits::draftQueryRows;
  const uint32_t length = static_cast<uint32_t>(prompt.size());
  constexpr uint32_t kOutput = 64;
  const std::vector<uint32_t> pages = pageRange(100, requestPages(length + kOutput));
  EngineRequest request = makeRequest(321, prompt, kOutput);
  request.thinkingBudget = ThinkingBudget{0, end, targetTokens->thinkEnd};
  beginCold(executor, request, 0);
  requireOpen(prefillChunk(executor, 321, 0, prompt, pages), "thinking end fixture");
  const ModelStepResult cycle = decodeOne(executor, 321, length, pages);
  const std::vector<uint32_t> gathered = model::RuntimeInstrumentation::lastTableRows(executor, 0);
  executor.end(321);
  require(std::ranges::equal(cycle.outputTokens, std::span(end).first(rows)),
          "a thinking end did not verify its tokens in every row of a cycle");
  uint32_t heads = 0;
  if (const auto *weights = std::get_if<model::Qwen4ExpWeights>(&model.target)) {
    heads = weights->layout.pleHeads();
    std::vector<uint32_t> hashed(uint64_t{rows} * heads);
    model::qwen4PleRows(*weights, length, std::span(end).first(rows), prompt, hashed.data());
    require(gathered == hashed, "a thinking end's verify gathered other PLE rows than a prompt of its tokens");
  }
  std::cout << "thinking_end_rows=PASS ple_heads=" << heads << '\n';
}

// A 64-token request with one image of the given span, its pixels a pattern.
EngineRequest imageRequest(uint64_t id, ImageSpan span) {
  std::vector<uint32_t> prompt(64);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = 1 + index;
  EngineRequest request = makeRequest(id, prompt, 1);
  request.images = {span};
  request.imagePixels.resize(span.pixelBytes(imagePatchPixels));
  for (size_t index = 0; index < request.imagePixels.size(); ++index)
    request.imagePixels[index] = static_cast<uint8_t>(index * 13 + id);
  return request;
}

// Two requests with the same image share its rows from their start: both
// admitted before either prefills, one ragged command encodes the image
// once and both lanes inject it.
void requireConcurrentRequestsShareOneEncode(model::Runtime &executor,
                                             metal::MetalBackend &backend) {
  releaseIdle(executor);
  const uint64_t originalBytes = backend.memoryStats().allocatedBytes;
  const EngineRequest first = imageRequest(110, {16, 16, 8, 8, 167, 449});
  EngineRequest second = first;
  second.id = 111;
  const uint64_t reuses = executor.telemetry().imageEmbeddingReuses;
  const StateAdmission firstAdmission = executor.begin(first.modelView());
  const uint64_t oneImage = executor.telemetry().imageRowsBytes;
  const StateAdmission secondAdmission = executor.begin(second.modelView());
  require(firstAdmission.granted() && secondAdmission.granted() && oneImage &&
              executor.telemetry().imageRowsBytes == oneImage &&
              executor.telemetry().imageEmbeddingReuses == reuses + 1,
          "a second request with the same image did not share its rows");
  BatchPlan plan{.kind = WorkKind::Prefill,
                 .decodeStage = DecodeStage::Regular};
  std::array<ModelBatchItem, 2> items;
  const std::array<std::vector<uint32_t>, 2> pages{pageRange(116, 4), pageRange(120, 4)};
  for (uint32_t lane = 0; lane < 2; ++lane) {
    const EngineRequest &request = lane ? second : first;
    executor.setDraftContextPlan(
        request.id, planDraftContext(0, static_cast<uint32_t>(request.prompt.size()), {}));
    const auto tokens = static_cast<uint32_t>(request.prompt.size());
    plan.items.push_back({request.id, tokens});
    items[lane] =
        withRevision({.requestId = request.id, .tokenCount = tokens, .pageTable = pages[lane]});
    items[lane].inputTokens = request.prompt;
  }
  const uint64_t encodes = executor.telemetry().imageEncodes;
  static_cast<void>(executor.prefill(plan, items));
  require(executor.telemetry().imageEncodes == encodes + 1,
          "two requests with the same image encoded it twice");
  executor.end(first.id);
  executor.end(second.id);
  releaseIdle(executor);
  require(backend.memoryStats().allocatedBytes == originalBytes,
          "shared image rows leaked resources");
  std::cout << "concurrent_image_requests_share_one_encode=PASS\n";
}

// A lane whose chunk is not finite commits nothing of the images its
// command encoded for it: a request that shares the rows but was not in the
// command encodes the image again. Rows a finite lane of the same command
// injected stay encoded, and the next request with the image reuses them.
void requireNonFiniteChunkLeavesItsImageToEncode(model::Runtime &executor,
                                                 kv::PageStorage &pages,
                                                 const model::QwenStateStorage &states,
                                                 const metal::MetalBackend &backend) {
  // Each part has an image of its own: the first leaves its image cached.
  const ImageSpan span{16, 16, 8, 8, 167, 449};
  const ImageSpan other{16, 16, 8, 8, 173, 457};
  const std::vector<uint32_t> tableA = pageRange(116, 4);
  const std::vector<uint32_t> tableB = pageRange(120, 4);
  {
    const EngineRequest failing = imageRequest(130, span);
    EngineRequest sharing = failing;
    sharing.id = 131;
    const uint64_t encodes = executor.telemetry().imageEncodes;
    beginCold(executor, failing, 0);
    beginCold(executor, sharing, 1);
    prefillChunk(executor, 130, 0, std::span(failing.prompt).first(16), tableA);
    poisonLane(backend, states, pages, 0, tableA);
    require(!prefillChunk(executor, 130, 16, std::span(failing.prompt).subspan(16), tableA)
                 .failure.empty() &&
                executor.telemetry().imageEncodes == encodes + 1,
            "the chunk that encoded the image did not fail its lane");
    executor.end(130);
    clearOracleBlocks(pages, tableA);
    require(prefillChunk(executor, 131, 0, sharing.prompt, tableB).failure.empty() &&
                executor.telemetry().imageEncodes == encodes + 2,
            "a request sharing the image a failed chunk encoded did not encode it again");
    executor.end(131);
    clearOracleBlocks(pages, tableB);
  }
  {
    const EngineRequest failing = imageRequest(132, other);
    EngineRequest finite = failing;
    finite.id = 133;
    EngineRequest next = failing;
    next.id = 134;
    beginCold(executor, failing, 0);
    beginCold(executor, finite, 1);
    prefillChunk(executor, 132, 0, std::span(failing.prompt).first(16), tableA);
    prefillChunk(executor, 133, 0, std::span(finite.prompt).first(16), tableB);
    poisonLane(backend, states, pages, 0, tableA);
    BatchPlan plan{.kind = WorkKind::Prefill,
                   .items = {{132, 48}, {133, 48}},
                   .decodeStage = DecodeStage::Regular};
    std::array items{
        withRevision({.requestId = 132, .logicalPosition = 16, .tokenCount = 48,
                      .pageTable = tableA}),
        withRevision({.requestId = 133, .logicalPosition = 16, .tokenCount = 48,
                      .pageTable = tableB})};
    items[0].inputTokens = std::span(failing.prompt).subspan(16);
    items[1].inputTokens = std::span(finite.prompt).subspan(16);
    const uint64_t encodes = executor.telemetry().imageEncodes;
    const std::vector<ModelStepResult> results = executor.prefill(plan, items);
    require(results.size() == 2 && !results[0].failure.empty() && results[1].failure.empty() &&
                executor.telemetry().imageEncodes == encodes + 1,
            "one command did not encode the image once and fail the poisoned lane alone");
    executor.end(132);
    executor.end(133);
    clearOracleBlocks(pages, tableA);
    clearOracleBlocks(pages, tableB);
    beginCold(executor, next, 0);
    require(prefillChunk(executor, 134, 0, next.prompt, tableA).failure.empty() &&
                executor.telemetry().imageEncodes == encodes + 1,
            "the image a finite lane injected beside a failed one was encoded again");
    executor.end(134);
    clearOracleBlocks(pages, tableA);
  }
  std::cout << "non_finite_chunk_leaves_its_image_to_encode=PASS\n";
}

// A lane suspended inside its image keeps the encoded rows for its resume:
// the cache takes them, and the replay injects them without an encode.
void requireSuspendedLaneKeepsItsRows(model::Runtime &executor,
                                      metal::MetalBackend &backend) {
  releaseIdle(executor);
  const uint64_t originalBytes = backend.memoryStats().allocatedBytes;
  const EngineRequest request = imageRequest(112, {16, 32, 8, 16, 173, 457});
  const std::span<const uint32_t> prompt(request.prompt);
  const std::vector<uint32_t> pages = pageRange(120, 4);
  const StateAdmission admission = executor.begin(request.modelView());
  require(admission.granted(), "suspended image request was not admitted");
  executor.setDraftContextPlan(
      request.id, planDraftContext(0, static_cast<uint32_t>(prompt.size()), {}));
  const uint64_t encodes = executor.telemetry().imageEncodes;
  prefillChunk(executor, request.id, 0, prompt.first(32), pages, ImageEncodes{backend, true});
  executor.suspend(request.id);
  const StateAdmission resumed = executor.resume(request.modelView());
  require(resumed.granted(), "suspended image request did not resume");
  executor.setDraftContextPlan(
      request.id, planDraftContext(0, static_cast<uint32_t>(prompt.size()), {}));
  prefillChunk(executor, request.id, 0, prompt, pages, ImageEncodes{backend, false});
  require(executor.telemetry().imageEncodes == encodes + 1,
          "a resumed lane encoded its image again");
  executor.end(request.id);
  releaseIdle(executor);
  require(backend.memoryStats().allocatedBytes == originalBytes,
          "a suspended image request leaked resources");
  std::cout << "suspended_lane_keeps_its_rows=PASS\n";
}

// Once a request has injected its image's last row the cache owns the rows,
// so reclaim frees them, and the idle encoder, while the request still holds
// its lane.
void requireInjectedRowsBecomeReclaimable(model::Runtime &executor,
                                          metal::MetalBackend &backend) {
  releaseIdle(executor);
  const EngineRequest request = imageRequest(113, {16, 16, 8, 8, 179, 461});
  const StateAdmission admission = executor.begin(request.modelView());
  require(admission.granted(), "reclaimable image request was not admitted");
  executor.setDraftContextPlan(
      request.id, planDraftContext(0, static_cast<uint32_t>(request.prompt.size()), {}));
  prefillChunk(executor, request.id, 0, request.prompt, pageRange(120, 4),
               ImageEncodes{backend, true});
  const model::ModelTelemetry injected = executor.telemetry();
  require(injected.embeddingCacheBytes && injected.visionArenaBytes &&
              injected.imageRowsBytes == injected.embeddingCacheBytes,
          "injected rows did not pass to the embedding cache");
  const uint64_t before = backend.memoryStats().allocatedBytes;
  const uint64_t released = releaseIdle(executor);
  require(released == injected.embeddingCacheBytes + injected.visionArenaBytes &&
              before - backend.memoryStats().allocatedBytes == released &&
              executor.telemetry().imageRowsBytes == 0,
          "reclaim did not free the rows a running request has injected");
  executor.end(request.id);
  std::cout << "injected_rows_become_reclaimable=PASS\n";
}

// A start whose restored prefix covers its only image leaves the image out:
// no pixels, embeddings or encoder, only the lane. A restore that stops
// before that prefix would replay rows of an image never staged and is
// refused; one at it continues past the image without encoding it.
void requireCoveredImagesAreNotStaged(model::Runtime &executor,
                                      metal::MetalBackend &backend,
                                      const model::QwenStateStorage &states) {
  releaseIdle(executor);
  const uint64_t originalBytes = backend.memoryStats().allocatedBytes;
  std::vector<uint32_t> prompt(128);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = 1 + index;
  EngineRequest request = makeRequest(114, prompt, 1);
  request.images = {{40, 16, 8, 8, 181, 463}};
  request.imagePixels.resize(request.images.front().pixelBytes(imagePatchPixels));
  for (size_t index = 0; index < request.imagePixels.size(); ++index)
    request.imagePixels[index] = static_cast<uint8_t>(index * 5 + 1);
  const std::vector<uint32_t> pages = pageRange(120, 4);
  // An earlier turn leaves states before the image and past it.
  const StateAdmission producer = executor.begin(request.modelView());
  require(producer.granted(), "covered image producer was not admitted");
  const std::array<uint32_t, 2> checkpoints{32, 64};
  executor.setDraftContextPlan(request.id, planDraftContext(0, prompt.size(), checkpoints));
  prefillChunk(executor, request.id, 0, std::span<const uint32_t>(prompt).first(32), pages);
  std::shared_ptr<const CompositeState> beforeImage = executor.snapshot(request.id);
  prefillChunk(executor, request.id, 32,
               std::span<const uint32_t>(prompt).subspan(32, 32), pages, ImageEncodes{backend, true});
  std::shared_ptr<const CompositeState> pastImage = executor.snapshot(request.id);
  require(beforeImage && pastImage, "covered image states were not snapshotted");
  executor.end(request.id);
  releaseIdle(executor);

  const uint64_t encodes = executor.telemetry().imageEncodes;
  const uint64_t reuses = executor.telemetry().imageEmbeddingReuses;
  for (const uint64_t id : {115U, 116U}) {
    request.id = id;
    ModelRequest covered = request.modelView();
    covered.restoredTokens = 64;
    const uint64_t before = backend.memoryStats().allocatedBytes;
    const StateAdmission admission = executor.begin(covered);
    const model::ModelTelemetry started = executor.telemetry();
    require(admission.granted() && !started.imageRowsBytes && !started.visionArenaBytes &&
                started.imageEmbeddingReuses == reuses &&
                backend.memoryStats().allocatedBytes ==
                    before + states.layout().laneBytes(),
            "a start staged an image its restored prefix covers");
    if (id == 115) {
      rejects([&] { static_cast<void>(executor.beginRestore(id, 32, beforeImage, true, {})); },
              "restore stops before images its activation left out",
              "a restore before a left-out image was accepted");
    } else {
      restoreActivePrefix(executor, id, prompt.size(), 64, pastImage);
      prefillChunk(executor, id, 64,
                   std::span<const uint32_t>(prompt).subspan(64), pages, ImageEncodes{backend, false});
      require(executor.telemetry().imageEncodes == encodes,
              "a restore past an image encoded it");
    }
    executor.end(id);
    releaseIdle(executor);
  }
  beforeImage.reset();
  pastImage.reset();
  releaseIdle(executor);
  require(backend.memoryStats().allocatedBytes == originalBytes,
          "covered image starts leaked resources");
  std::cout << "covered_images_are_not_staged=PASS\n";
}

// A start refused memory holds what it matched while the engine reclaims
// before its retry: the encoder its new image would use, and cached rows it
// would share. Reclaim spares both, so the retry needs no more memory than
// the refused attempt did.
void requireRefusedStartKeepsItsRows(model::Runtime &executor,
                                     metal::MetalBackend &backend,
                                     const model::QwenStateStorage &states,
                                     const model::LoadedModel &model,
                                     AllocationFault &fault) {
  releaseIdle(executor);
  const uint64_t originalBytes = backend.memoryStats().allocatedBytes;
  const uint64_t laneBytes = states.layout().laneBytes();
  std::vector<uint32_t> prompt(128);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = 1 + index;
  // The image straddles the first chunk, which encodes it: the encoder is
  // idle and the rows stay with the request.
  EngineRequest cached = makeRequest(117, prompt, 1);
  cached.images = {{56, 16, 8, 8, 191, 467}};
  cached.imagePixels.resize(cached.images.front().pixelBytes(imagePatchPixels));
  for (size_t index = 0; index < cached.imagePixels.size(); ++index)
    cached.imagePixels[index] = static_cast<uint8_t>(index * 3 + 2);
  const std::vector<uint32_t> pages = pageRange(120, 4);
  const StateAdmission admitted = executor.begin(cached.modelView());
  require(admitted.granted(), "refused-start fixture was not admitted");
  executor.setDraftContextPlan(cached.id, planDraftContext(0, prompt.size(), {}));
  prefillChunk(executor, cached.id, 0,
               std::span<const uint32_t>(prompt).first(64), pages, ImageEncodes{backend, true});

  // A new image's start, refused one byte short: it holds the idle encoder.
  EngineRequest fresh = imageRequest(118, {16, 16, 8, 8, 193, 479});
  const uint64_t arenaBytes = executor.telemetry().visionArenaBytes;
  {
    fault.remainingBytes = laneBytes + imageClaimBytes(model, fresh.images.front()) - 1;
    const StateAdmission refused = executor.begin(fresh.modelView());
    fault = {};
    require(!refused.granted() && refused.held &&
                releaseIdle(executor) == 0 &&
                executor.telemetry().visionArenaBytes == arenaBytes,
            "reclaim took the encoder a refused start holds");
  }
  const uint64_t freshBytes = imageAllocationBytes(backend, model, fresh.images.front());
  const uint64_t beforeRetry = backend.memoryStats().allocatedBytes;
  require(executor.begin(fresh.modelView()).granted() &&
              backend.memoryStats().allocatedBytes == beforeRetry + laneBytes + freshBytes,
          "the retry of a refused start built another encoder");
  executor.end(fresh.id);
  while (executor.releaseIdleBuffer(false)) {
  }
  require(releaseIdle(executor) == arenaBytes,
          "the idle encoder was not the only cache left");
  prefillChunk(executor, cached.id, 64,
               std::span<const uint32_t>(prompt).subspan(64), pages, ImageEncodes{backend, false});
  executor.end(cached.id);
  while (executor.releaseIdleBuffer(false)) {
  }

  // The same image's start, refused one byte short of its lane: it holds the
  // cached rows, the only cache, and reclaim frees nothing of them.
  EngineRequest repeat = cached;
  repeat.id = 119;
  const uint64_t encodes = executor.telemetry().imageEncodes;
  {
    fault.remainingBytes = laneBytes - 1;
    const StateAdmission refused = executor.begin(repeat.modelView());
    fault = {};
    require(!refused.granted() && refused.held &&
                releaseIdle(executor) == 0 &&
                executor.telemetry().embeddingCacheBytes != 0,
            "reclaim took the cached rows a refused start holds");
  }
  const uint64_t beforeRepeat = backend.memoryStats().allocatedBytes;
  require(executor.begin(repeat.modelView()).granted() &&
              backend.memoryStats().allocatedBytes == beforeRepeat + laneBytes &&
              executor.telemetry().imageEncodes == encodes,
          "the retry of a refused start did not find its cached rows");
  executor.end(repeat.id);
  releaseIdle(executor);
  require(backend.memoryStats().allocatedBytes == originalBytes,
          "refused image starts leaked resources");
  std::cout << "refused_start_keeps_its_rows=PASS\n";
}

// A release of one unit frees one unit: with two cached images and an idle
// encoder, the vision arena gives back the encoder, which neither image
// needs again, and the image cache the older entry, then the newer, which
// the telemetry counts as evictions; a release of the idle buffers frees
// none of them.
void requirePoolReleaseTakesOneUnit(model::Runtime &executor,
                                    metal::MetalBackend &backend,
                                    const model::LoadedModel &model) {
  releaseIdle(executor);
  const uint64_t originalBytes = backend.memoryStats().allocatedBytes;
  const auto rowBytes = [&](const ImageSpan &span) { return embeddingAllocationBytes(backend, model, span); };
  std::vector<uint32_t> prompt(128);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = 1 + index;
  EngineRequest request = makeRequest(120, prompt, 1);
  request.images = {{8, 16, 8, 8, 197, 487}, {32, 64, 16, 16, 199, 491}};
  request.imagePixels.resize(request.images[0].pixelBytes(imagePatchPixels) +
                             request.images[1].pixelBytes(imagePatchPixels));
  for (size_t index = 0; index < request.imagePixels.size(); ++index)
    request.imagePixels[index] = static_cast<uint8_t>(index * 9 + 4);
  const StateAdmission admission = executor.begin(request.modelView());
  require(admission.granted(), "two-image request was not admitted");
  executor.setDraftContextPlan(request.id, planDraftContext(0, prompt.size(), {}));
  prefillChunk(executor, request.id, 0, prompt, pageRange(120, 4), ImageEncodes{backend, true});
  executor.end(request.id);
  while (executor.releaseIdleBuffer(false)) {
  }
  const model::ModelTelemetry cached = executor.telemetry();
  require(cached.embeddingCacheBytes ==
                  rowBytes(request.images[0]) + rowBytes(request.images[1]) &&
              cached.visionArenaBytes != 0,
          "a release of the idle buffers freed a cache");
  require(poolNamed(executor, "vision_arena").release(1) == cached.visionArenaBytes,
          "a release of one unit did not free the idle encoder");
  for (const uint64_t expected : {rowBytes(request.images[0]), rowBytes(request.images[1])})
    require(poolNamed(executor, "embeddings").release(1) == expected,
            "a release of one unit did not free the image cache's oldest entry");
  require(releaseIdle(executor) == 0 &&
              backend.memoryStats().allocatedBytes == originalBytes,
          "cache units leaked resources");
  require(executor.telemetry().imageEmbeddingEvictions == cached.imageEmbeddingEvictions + 2,
          "the embedding cache did not count the two entries it let go of");
  std::cout << "pool_release_takes_one_unit=PASS\n";
}

// A start's encoder covers the largest image it encodes, not the server's
// cap. A start whose image the live encoder covers builds none; one with a
// larger image builds a larger encoder, which replaces the smaller one and
// encodes the images still waiting on it. A refused start holds the live
// encoder only when it covers the start's image.
void requireEncoderFitsItsImages(model::Runtime &executor,
                                 metal::MetalBackend &backend,
                                 const model::LoadedModel &model,
                                 AllocationFault &fault) {
  releaseIdle(executor);
  const uint64_t originalBytes = backend.memoryStats().allocatedBytes;
  const auto scratchBytes = [&](const EngineRequest &request) {
    const ImageSpan &span = request.images.front();
    return ops::ImageEncoder::scratchBytes(model.vision.tensors.layout,
                                           span.gridHeight * span.gridWidth);
  };
  const EngineRequest small = imageRequest(123, {16, 16, 8, 8, 223, 503});
  const EngineRequest smaller = imageRequest(124, {16, 4, 4, 4, 227, 509});
  const EngineRequest large = imageRequest(125, {16, 32, 8, 16, 229, 521});
  require(executor.begin(small.modelView()).granted() &&
              executor.telemetry().visionArenaBytes == scratchBytes(small) &&
              executor.begin(smaller.modelView()).granted() &&
              executor.telemetry().visionArenaBytes == scratchBytes(small),
          "an encoder was not sized for the largest image its start encodes");
  require(executor.begin(large.modelView()).granted() &&
              executor.telemetry().visionArenaBytes == scratchBytes(large),
          "a larger image did not replace the smaller encoder");
  const uint64_t encodes = executor.telemetry().imageEncodes;
  for (const EngineRequest *request : {&small, &smaller, &large}) {
    executor.setDraftContextPlan(
        request->id, planDraftContext(0, static_cast<uint32_t>(request->prompt.size()), {}));
    prefillChunk(executor, request->id, 0, request->prompt, pageRange(120, 4));
    executor.end(request->id);
  }
  require(executor.telemetry().imageEncodes == encodes + 3,
          "the larger encoder did not encode the images waiting on the smaller");

  // The idle encoder does not cover a larger image, so that image's refused
  // start holds none of it and reclaim frees the arena before the retry.
  while (executor.releaseIdleBuffer(false)) {
  }
  const EngineRequest largest = imageRequest(126, {0, 64, 16, 16, 233, 523});
  fault.remainingBytes = 0;
  const StateAdmission refused = executor.begin(largest.modelView());
  fault = {};
  require(!refused.granted() && refused.held &&
              poolNamed(executor, "vision_arena").release(UINT64_MAX) == scratchBytes(large),
          "a refused start held an encoder too small for its image");
  require(executor.begin(largest.modelView()).granted() &&
              executor.telemetry().visionArenaBytes == scratchBytes(largest),
          "the retry did not build an encoder for its image");
  executor.end(largest.id);
  releaseIdle(executor);
  require(backend.memoryStats().allocatedBytes == originalBytes,
          "encoders sized for their images leaked resources");
  std::cout << "encoder_fits_its_images=PASS\n";
}

// A turn that ends in an image leaves its replay point inside it. The state
// in RAM holds the image's rows: reclaim spares them while the state lives,
// the next turn restores there and injects the last rows without the
// encoder, and the hold ends with the state, leaving the rows an ordinary
// cache entry.
void requireReplayPointKeepsItsImageRows(model::Runtime &executor,
                                         metal::MetalBackend &backend) {
  releaseIdle(executor);
  const uint64_t originalBytes = backend.memoryStats().allocatedBytes;
  std::vector<uint32_t> prompt(128);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = 1 + index;
  // The image ends 8 rows past the page boundary at 64.
  EngineRequest request = makeRequest(121, prompt, 1);
  request.images = {{56, 16, 8, 8, 211, 499}};
  request.imagePixels.resize(request.images.front().pixelBytes(imagePatchPixels));
  for (size_t index = 0; index < request.imagePixels.size(); ++index)
    request.imagePixels[index] = static_cast<uint8_t>(index * 17 + 6);
  const std::vector<uint32_t> pages = pageRange(120, 4);
  const StateAdmission first = executor.begin(request.modelView());
  require(first.granted(), "replay point image request was not admitted");
  const std::array<uint32_t, 1> boundary{64};
  executor.setDraftContextPlan(request.id, planDraftContext(0, prompt.size(), boundary));
  prefillChunk(executor, request.id, 0,
               std::span<const uint32_t>(prompt).first(64), pages, ImageEncodes{backend, true});
  std::shared_ptr<const CompositeState> replayPoint = executor.snapshot(request.id);
  require(replayPoint != nullptr, "replay point snapshot failed");
  executor.end(request.id);
  releaseIdle(executor);
  const model::ModelTelemetry held = executor.telemetry();
  require(held.stateHeldImageBytes && held.imageRowsBytes == held.stateHeldImageBytes &&
              !held.visionArenaBytes,
          "reclaim took the image rows a replay point in RAM holds");

  const uint64_t encodes = held.imageEncodes;
  request.id = 122;
  ModelRequest resumed = request.modelView();
  resumed.restoredTokens = 64;
  const StateAdmission next = executor.begin(resumed);
  require(next.granted(), "the next turn was not admitted");
  restoreActivePrefix(executor, request.id, prompt.size(), 64, replayPoint);
  prefillChunk(executor, request.id, 64,
               std::span<const uint32_t>(prompt).subspan(64), pages, ImageEncodes{backend, false});
  require(executor.telemetry().imageEncodes == encodes &&
              !executor.telemetry().visionArenaBytes,
          "resuming inside an image encoded it again");
  executor.end(request.id);
  replayPoint.reset();
  require(!executor.telemetry().stateHeldImageBytes,
          "the hold outlived the replay point");
  releaseIdle(executor);
  require(!executor.telemetry().imageRowsBytes &&
              backend.memoryStats().allocatedBytes == originalBytes,
          "the rows outlived the replay point that held them");
  std::cout << "replay_point_keeps_its_image_rows=PASS\n";
}

// A state captured inside a command, less than a page before the end of an
// image the same command finishes, holds the image's rows as a replay point
// at a command's end does: the command takes its states before it gives the
// rows of the images it finished to the cache. The next turn restores there
// and injects the last rows without the encoder.
void requireCapturedStateKeepsItsImageRows(model::Runtime &executor,
                                       metal::MetalBackend &backend) {
  releaseIdle(executor);
  const uint64_t originalBytes = backend.memoryStats().allocatedBytes;
  std::vector<uint32_t> prompt(128);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = 1 + index;
  // The image ends 8 rows past the page boundary at 64, inside the command.
  EngineRequest request = makeRequest(406, prompt, 1);
  request.images = {{56, 16, 8, 8, 241, 547}};
  request.imagePixels.resize(request.images.front().pixelBytes(imagePatchPixels));
  for (size_t index = 0; index < request.imagePixels.size(); ++index)
    request.imagePixels[index] = static_cast<uint8_t>(index * 13 + 7);
  const std::vector<uint32_t> pages = pageRange(120, 4);
  require(executor.begin(request.modelView()).granted(), "captured state image request was not admitted");
  const std::array<uint32_t, 1> boundary{64};
  executor.setDraftContextPlan(request.id, planDraftContext(0, prompt.size(), boundary));
  std::shared_ptr<const CompositeState> captured =
      prefillChunk(executor, request.id, 0, prompt, pages, ImageEncodes{backend, true}, boundary)
          .capturedStates.front();
  executor.end(request.id);
  releaseIdle(executor);
  const model::ModelTelemetry held = executor.telemetry();
  require(held.stateHeldImageBytes && held.imageRowsBytes == held.stateHeldImageBytes &&
              !held.visionArenaBytes,
          "a state captured inside a command did not hold the image rows the command finished");

  const uint64_t encodes = held.imageEncodes;
  request.id = 407;
  ModelRequest resumed = request.modelView();
  resumed.restoredTokens = 64;
  require(executor.begin(resumed).granted(), "the next turn was not admitted");
  restoreActivePrefix(executor, request.id, prompt.size(), 64, captured);
  prefillChunk(executor, request.id, 64, std::span<const uint32_t>(prompt).subspan(64), pages,
               ImageEncodes{backend, false});
  require(executor.telemetry().imageEncodes == encodes && !executor.telemetry().visionArenaBytes,
          "resuming from a captured state inside an image encoded it again");
  executor.end(request.id);
  captured.reset();
  require(!executor.telemetry().stateHeldImageBytes, "the hold outlived the captured state");
  releaseIdle(executor);
  require(!executor.telemetry().imageRowsBytes && backend.memoryStats().allocatedBytes == originalBytes,
          "the rows outlived the captured state that held them");
  std::cout << "captured_state_keeps_its_image_rows=PASS\n";
}

// The registry through which the placements of an image share its rows
// keeps no entry of rows nothing holds once the next start with images adds
// its own: starts of distinct images that end before their prefill, as
// cancelled requests do, leave it as large as the first did, however many
// come.
void requireImageRegistryKeepsOnlyHeldRows(model::Runtime &executor) {
  size_t entries = 0;
  for (uint64_t index = 0; index < 3; ++index) {
    const EngineRequest request = imageRequest(440 + index, {16, 16, 8, 8, 251 + index, 557 + index});
    require(executor.begin(request.modelView()).granted(), "an image registry request was not admitted");
    const size_t held = model::RuntimeInstrumentation::imageEntries(executor);
    require(!index || held == entries, "the image registry kept the entries of rows nothing holds");
    entries = held;
    executor.end(request.id);
  }
  releaseIdle(executor);
  std::cout << "image_registry_keeps_only_held_rows=PASS\n";
}

// Lanes whose prompts end in one prefill command, as a batch's do when it
// resumes from a cached prefix, share one LM head and one selection: each
// lane selects its first token, and a score lane reads its logits, from its
// own first row, which the head computes. Each checked width of two lanes or
// more ends one prompt in a command: every lane selects lane 0's first token,
// and every score lane reads lane 0's option logits, wherever it sits. Each
// width ends a prompt of its own, so that no lane finds the logits of its
// prompt left in a row by an earlier command. The prompt is 40 tokens, or as
// many as hold the command under the rows the Neural Engine FFN split may
// run in two steps (ops::AneFfn::kTwoStepRows, at most a chunk), 15 at 64
// lanes: a lane that a step's or a chunk's end cut would compute its prompt
// in two parts.
void requirePromptEndsShareOneHead(model::Runtime &executor, std::span<const uint32_t> seed) {
  constexpr uint32_t kPromptTokens = 40;
  const std::vector<uint32_t> options{11, 220, 1683};
  std::vector<std::vector<uint32_t>> pages;
  for (uint32_t lane = 0; lane < executor.commandLimits().lanes; ++lane) pages.push_back(pageRange(80 + 2 * lane, 2));
  uint64_t id = 780;
  for (const uint32_t width : checkedLanes(executor.commandLimits().lanes) | std::views::drop(1)) {
    const uint32_t tokens = std::min(kPromptTokens, (ops::AneFfn::kTwoStepRows - 1) / width);
    std::vector<uint32_t> prompt(tokens);
    for (uint32_t index = 0; index < tokens; ++index) prompt[index] = seed[(index + 13 * width) % seed.size()];
    for (const bool scoring : {false, true}) {
      BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
      std::vector<ModelBatchItem> items;
      for (uint32_t lane = 0; lane < width; ++lane, ++id) {
        EngineRequest request = makeRequest(id, prompt, scoring ? 0 : 1);
        if (scoring) request.scoreTokens = options;
        beginCold(executor, request, lane);
        plan.items.push_back({id, tokens});
        items.push_back(withRevision({.requestId = id, .tokenCount = tokens, .pageTable = pages[lane]}));
        items.back().inputTokens = prompt;
      }
      const std::vector<ModelStepResult> results = executor.prefill(plan, items);
      require(results.size() == width, "a prefill of lanes ending one prompt lost a lane");
      const ModelStepResult &first = results[0];
      for (uint32_t lane = 0; lane < width; ++lane) {
        const ModelStepResult &result = results[lane];
        const std::string which = "lane " + std::to_string(lane) + " of " + std::to_string(width) +
                                  " ending one prompt in one command";
        require(result.failure.empty(), which + " failed: " + result.failure);
        if (!scoring) {
          require(result.outputTokens.size() == 1 && result.outputTokens == first.outputTokens,
                  which + " selected another first token than lane 0");
          continue;
        }
        require(result.scoreLogits.size() == options.size(), which + " returned no score logits");
        for (size_t option = 0; option < options.size(); ++option)
          require(std::fabs(result.scoreLogits[option] - first.scoreLogits[option]) <=
                      1e-3F * std::max(1.0F, std::fabs(first.scoreLogits[option])),
                  which + " read other score logits than lane 0");
      }
      for (const ModelBatchItem &item : items) executor.end(item.requestId);
    }
  }
  std::cout << "prompt_ends_share_one_head=PASS widths=" << checkedWidths(executor.commandLimits().lanes) << '\n';
}

// The decoded index fixture (requireDecodedIndexMatchesPrefill): a prompt of
// two chunks and 17 rows, 40 tokens or more decoded past it, and the pages
// that hold them from page 0 on.
constexpr uint32_t kDecodedIndexPrompt = 2 * model::ExecutionLimits::prefillTokenBudget + 17;
constexpr uint32_t kDecodedIndexTokens = 40;
constexpr uint32_t kDecodedIndexPages = (kDecodedIndexPrompt + 2 * kDecodedIndexTokens) / kv::kPageTokens + 1;

// A block-sparse target's decode writes its block index
// (ops::BlockIndexer::addCommit): in every attention layer, the pooled key
// of each block its accepted paths complete, and the lane's pending keys of
// the block they leave open; a prefill of the same tokens pools them from its
// own rows. A greedy decode of 40 tokens or more past a prompt of two chunks
// and 17 rows (1,028 complete blocks, past Qwen3.8-Flash-Next's budget of
// 512, so that its rows select through the index it writes), over pages
// whose index holds poison, then a fresh prefill of its tokens up to the
// same length on the same pages and lane, its index poisoned again:
// - each wrote every block of every layer its tokens complete and no other;
// - the blocks both prefilled in the same chunks are the same bit for bit;
// - every layer's blocks after them are the prefill's to within the decode's
//   arithmetic, which differs from the prefill's, and so are the lane's PLE
//   history and pending keys after them (a row of 128 values each): their
//   mean cosine at least 0.99 and each one's at least 0.5. A sparse
//   selection or an expert that one rounding chooses and the other does not
//   moves a row's later layers: on Qwen3.8-Flash-Next Q2_0 (the 48G, 11-15)
//   every decoded block kept a cosine above 0.995 but one of the first
//   cycle's, 0.940 at the least in layers 6 to 11; the 168 blocks after the
//   two chunks, the prompt's last among them, kept a mean of 0.997 and the
//   auxiliary rows 0.9997 at the least, where another layer's block of the
//   same tokens reaches 0.29.
void requireDecodedIndexMatchesPrefill(model::Runtime &executor, const kv::PageStorage &pages,
                                       const model::QwenStateStorage &states, std::span<const uint32_t> seed) {
  const kv::Layout layout = pages.layout();
  if (!layout.indexDimension) {
    std::cout << "decoded_index=SKIP (the target keeps no block index)\n";
    return;
  }
  constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget, blockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  constexpr uint16_t kPoison = 0x7FC1;
  const std::vector<uint32_t> pageTable = pageRange(0, kDecodedIndexPages);
  require(pages.pageCount() >= pageTable.size(), "the KV pool cannot hold the decoded index fixture");
  std::vector<uint32_t> prompt(kDecodedIndexPrompt);
  for (uint32_t index = 0; index < prompt.size(); ++index) prompt[index] = seed[index % seed.size()];
  // A request's prefill of `tokens` in chunks from row 0.
  const auto prefill = [&](uint64_t id, std::span<const uint32_t> tokens) {
    ModelStepResult last;
    for (uint32_t begin = 0; begin < tokens.size(); begin += chunk)
      last = prefillChunk(executor, id, begin, tokens.subspan(begin, std::min<size_t>(chunk, tokens.size() - begin)),
                          pageTable);
    return last;
  };
  // Every layer's index of the fixture's pages: poisoned, or its bytes, page
  // by page.
  const auto poison = [&] {
    for (const uint32_t page : pageTable)
      for (const std::span<std::byte> layer : pages.indexSpans(page))
        for (size_t at = 0; at < layer.size(); at += sizeof kPoison)
          std::memcpy(layer.data() + at, &kPoison, sizeof kPoison);
  };
  const auto indexBytes = [&] {
    std::vector<std::vector<uint8_t>> result(layout.attentionLayers);
    for (const uint32_t page : pageTable) {
      const std::vector<std::span<std::byte>> spans = pages.indexSpans(page);
      for (uint32_t layer = 0; layer < spans.size(); ++layer) {
        const auto *data = reinterpret_cast<const uint8_t *>(spans[layer].data());
        result[layer].insert(result[layer].end(), data, data + spans[layer].size());
      }
    }
    return result;
  };
  poison();
  EngineRequest decoding = makeRequest(601, prompt, 2 * kDecodedIndexTokens);
  decoding.flags = RequestIgnoreEndOfSequence;
  beginCold(executor, decoding, 0);
  requireOpen(prefill(601, prompt), "decoded index");
  std::vector<uint32_t> tokens = prompt;
  uint64_t position = prompt.size();
  while (position < prompt.size() + kDecodedIndexTokens) {
    const ModelStepResult result = decodeOne(executor, 601, position, pageTable);
    require(result.failure.empty() && !result.finished && !result.outputTokens.empty(),
            "decoded index: a decode cycle failed or finished");
    tokens.insert(tokens.end(), result.outputTokens.begin(), result.outputTokens.end());
    position += result.outputTokens.size() - result.outputTokensWithoutKv;
  }
  require(states.metadata(0).lengths.targetTokens == position, "decoded index: the lane's length is not its rows'");
  const std::vector<std::vector<uint8_t>> decoded = indexBytes();
  const std::vector<uint8_t> decodedAuxiliary = bytesOf(states.current(0).auxiliary);
  executor.end(601);
  const std::vector<uint32_t> history(tokens.begin(), tokens.begin() + static_cast<ptrdiff_t>(position));
  poison();
  beginCold(executor, makeRequest(602, history, 1), 0);
  prefill(602, history);
  const std::vector<std::vector<uint8_t>> prefilled = indexBytes();
  const std::vector<uint8_t> prefilledAuxiliary = bytesOf(states.current(0).auxiliary);
  executor.end(602);

  const uint64_t keyBytes = uint64_t{layout.indexDimension} * sizeof(uint16_t);
  // The blocks the tokens complete, and of them those the two prefills'
  // first two chunks complete.
  const uint64_t blocks = position / blockTokens, sameBlocks = 2 * chunk / blockTokens;
  const auto key = [&](const std::vector<uint8_t> &bytes, uint64_t block) {
    return std::vector<uint8_t>(bytes.begin() + static_cast<ptrdiff_t>(block * keyBytes),
                                bytes.begin() + static_cast<ptrdiff_t>((block + 1) * keyBytes));
  };
  const auto poisoned = [&](const std::vector<uint8_t> &bytes, uint64_t block) {
    const std::vector<uint8_t> values = key(bytes, block);
    for (size_t at = 0; at < values.size(); at += sizeof kPoison)
      if (std::memcmp(values.data() + at, &kPoison, sizeof kPoison) != 0) return false;
    return true;
  };
  bool written = true, same = true;
  // The mean cosine and the least of rows of 128 values.
  struct Cosines final {
    double sum = 0.0, least = 1.0;
    uint64_t count = 0;
    void add(double cosine) {
      sum += cosine;
      least = std::min(least, cosine);
      ++count;
    }
    [[nodiscard]] double mean() const { return count ? sum / static_cast<double>(count) : 0.0; }
  };
  Cosines blockCosines, auxiliaryCosines;
  for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer) {
    for (uint64_t block = 0; block * keyBytes < decoded[layer].size(); ++block)
      written = written && poisoned(decoded[layer], block) == (block >= blocks) &&
                poisoned(prefilled[layer], block) == (block >= blocks);
    same = same && std::equal(decoded[layer].begin(),
                              decoded[layer].begin() + static_cast<ptrdiff_t>(sameBlocks * keyBytes),
                              prefilled[layer].begin());
    for (uint64_t block = sameBlocks; block < blocks; ++block)
      blockCosines.add(compareBfloatBytes(key(decoded[layer], block), key(prefilled[layer], block)).cosine);
  }
  for (uint64_t row = 0; row + keyBytes <= decodedAuxiliary.size(); row += keyBytes) {
    const auto rowOf = [&](const std::vector<uint8_t> &bytes) {
      return std::vector<uint8_t>(bytes.begin() + static_cast<ptrdiff_t>(row),
                                  bytes.begin() + static_cast<ptrdiff_t>(row + keyBytes));
    };
    auxiliaryCosines.add(compareBfloatBytes(rowOf(decodedAuxiliary), rowOf(prefilledAuxiliary)).cosine);
  }
  require(written, "decoded index: a decode or prefill left a block its tokens complete unwritten, or wrote another");
  require(same, "decoded index: the blocks both prefills' same chunks complete differ");
  require(blockCosines.count && blockCosines.mean() >= 0.99 && blockCosines.least >= 0.5,
          "decoded index: the blocks after the prompt's first two chunks are not the prefill's");
  require(auxiliaryCosines.count && auxiliaryCosines.mean() >= 0.99 && auxiliaryCosines.least >= 0.5,
          "decoded index: the PLE history or pending keys after the decode are not the prefill's");
  std::cout << "decoded_index=PASS tokens=" << position << " blocks=" << blockCosines.count
            << " least_cosine=" << blockCosines.least << " mean_cosine=" << blockCosines.mean()
            << " least_auxiliary_cosine=" << auxiliaryCosines.least << '\n';
}

// A constrained lane decodes in one command beside an unconstrained one,
// which asks for no mask: the command waits for the constrained lane's masks
// alone, and its selection reads them for that lane's rows alone. Under masks
// that admit every token but the stop tokens, both lanes decode the tokens and
// commit the states, bit for bit, of twins decoded together unconstrained and
// ignoring end-of-sequence, the constrained lane's first token forced to its
// twin's: the greedy lane selects alike, and the sampled one makes the same
// draws. A cycle whose masks then force the constrained lane's first verify
// row to another token moves that lane alone: it retains its anchor and its
// next cycle starts from the forced token, while the sampled lane's cycle
// still matches its twin's, as no mask changes a row of the command's forward.
void requireConstrainedLaneSharesDecode(model::Runtime &executor, const model::QwenStateStorage &states,
                                        const model::ModelDescriptor &descriptor, std::span<const uint32_t> seed) {
  constexpr uint32_t kPromptTokens = 160;
  constexpr uint32_t kRows = model::ExecutionLimits::draftQueryRows;
  // Cycles whose masks admit every token, then the forced cycle and the one
  // after it.
  constexpr uint32_t kAdmitting = 3, kCycles = kAdmitting + 2;
  const ops::StopTokens stops =
      std::visit([](const auto &layout) { return layout.stopTokens; }, descriptor.target);
  std::vector<uint32_t> admitting(uint64_t{kRows + 1} * targetTokens->maskWords(), ~0U);
  for (uint32_t row = 0; row <= kRows; ++row)
    for (const uint32_t stop : stops.tokens())
      admitting[uint64_t{row} * targetTokens->maskWords() + stop / 32] &= ~(1U << (stop % 32));
  const std::array pages{pageRange(40, 8), pageRange(48, 8)};
  // Request `id` in batch and state lane `slot`: slot 0 decodes greedily,
  // slot 1 samples.
  const auto begin = [&](uint64_t id, uint32_t slot, bool constrained) {
    std::vector<uint32_t> prompt(kPromptTokens);
    for (uint32_t index = 0; index < kPromptTokens; ++index)
      prompt[index] = seed[(index + 13 * slot) % seed.size()];
    EngineRequest request = makeRequest(id, std::move(prompt), 64);
    if (constrained)
      request.constraint = ConstraintMode::TokenMask;
    else
      request.flags = RequestIgnoreEndOfSequence;
    if (slot)
      request.sampling = {.temperature = 0.8F, .topP = 0.95F, .topK = 20, .seed = 977};
    beginCold(executor, request, slot);
    return prefillChunk(executor, id, 0, request.prompt, pages[slot]);
  };
  const auto items = [&](const std::array<uint64_t, 2> &ids, const std::array<uint64_t, 2> &positions) {
    return std::array{withRevision({ids[0], positions[0], 0, pages[0]}),
                      withRevision({ids[1], positions[1], 0, pages[1]})};
  };
  const auto plan = [](const std::array<uint64_t, 2> &ids) {
    return BatchPlan{.kind = WorkKind::Decode, .items = {{ids[0], 0}, {ids[1], 0}},
                     .decodeStage = DecodeStage::Regular};
  };
  const auto advance = [](std::array<uint64_t, 2> &positions, std::span<const ModelStepResult> results) {
    for (uint32_t slot = 0; slot < 2; ++slot) {
      require(results[slot].failure.empty() && !results[slot].finished,
              "a lane beside a constrained one failed or finished");
      positions[slot] += results[slot].outputTokens.size() - results[slot].outputTokensWithoutKv;
    }
  };

  // The twins: both unconstrained, in one command each cycle.
  constexpr std::array<uint64_t, 2> twins{920, 921};
  std::array<std::vector<ModelStepResult>, 2> reference;
  std::array<CommittedState, 2> admitted;
  CommittedState forcedSampled;
  const ModelStepResult greedyPrompt = begin(twins[0], 0, false);
  require(greedyPrompt.firstToken.has_value(), "the greedy twin's prompt left no first token");
  static_cast<void>(begin(twins[1], 1, false));
  std::array<uint64_t, 2> positions{kPromptTokens, kPromptTokens};
  for (uint32_t cycle = 0; cycle < kCycles; ++cycle) {
    const std::vector<ModelStepResult> results = executor.decode(plan(twins), items(twins, positions));
    advance(positions, results);
    for (uint32_t slot = 0; slot < 2; ++slot)
      reference[slot].push_back(results[slot]);
    if (cycle + 1 == kAdmitting)
      admitted = {committedState(states, 0), committedState(states, 1)};
    if (cycle == kAdmitting)
      forcedSampled = committedState(states, 1);
  }
  for (const uint64_t id : twins)
    executor.end(id);

  // The greedy lane constrained, its first token its twin's.
  constexpr std::array<uint64_t, 2> mixed{930, 931};
  require(begin(mixed[0], 0, true).nextDecodeStage == DecodeStage::ApplyInitialMask,
          "the constrained lane's prompt did not ask for its first mask");
  static_cast<void>(begin(mixed[1], 1, false));
  provideMask(executor, mixed[0], singletonMasks(std::array{*greedyPrompt.firstToken}));
  static_cast<void>(decodeOne(executor, mixed[0], kPromptTokens, pages[0], DecodeStage::ApplyInitialMask));
  positions = {kPromptTokens, kPromptTokens};
  uint32_t forced = 0;
  for (uint32_t cycle = 0; cycle < kCycles; ++cycle) {
    const std::string label = "cycle " + std::to_string(cycle) + " beside a constrained lane";
    PendingMaskedDecode pending = beginMaskedDecode(executor, plan(mixed), items(mixed, positions));
    require(pending.maskRequests.size() == 1 && pending.maskRequests[0].requestId == mixed[0] &&
                pending.ticket->ownsMaskWait(mixed[0]) && !pending.ticket->ownsMaskWait(mixed[1]),
            label + ": the command did not wait for the constrained lane's mask alone");
    const std::vector<uint32_t> &simulated = pending.maskRequests[0].simulationTokens;
    if (cycle == kAdmitting) {
      // Another token than the proposal and the twin's selection at the
      // first verify row: its cycle's second token, or else its next anchor.
      const std::vector<uint32_t> &twin = reference[0][cycle].outputTokens;
      const uint32_t selected = twin.size() > 1 ? twin[1] : reference[0][cycle + 1].outputTokens.front();
      for (forced = 100; forced == selected || forced == simulated[1];)
        ++forced;
      std::array<uint32_t, kRows + 1> rows;
      rows.fill(forced);
      rows[0] = simulated[0];
      provideMask(executor, mixed[0], singletonMasks(rows));
    } else {
      provideMask(executor, mixed[0], admitting);
    }
    const std::vector<ModelStepResult> results = finishMaskedDecode(std::move(pending));
    advance(positions, results);
    const ModelStepResult &greedy = results[0], &sampled = results[1];
    const ModelStepResult &twin = reference[0][cycle], &sampledTwin = reference[1][cycle];
    if (cycle < kAdmitting) {
      require(greedy.outputTokens == twin.outputTokens && greedy.draftedTokens == twin.draftedTokens &&
                  greedy.acceptedDraftTokens == twin.acceptedDraftTokens,
              label + ": the constrained lane decoded other tokens than its unconstrained twin");
    } else if (cycle == kAdmitting) {
      require(greedy.outputTokens == std::vector<uint32_t>{twin.outputTokens.front()} &&
                  greedy.acceptedDraftTokens == 0,
              label + ": the constrained lane did not select the token its mask forced");
    } else {
      require(greedy.outputTokens.front() == forced,
              label + ": the constrained lane's next cycle did not start from the forced token");
    }
    require(cycle > kAdmitting || (sampled.outputTokens == sampledTwin.outputTokens &&
                                   sampled.draftedTokens == sampledTwin.draftedTokens &&
                                   sampled.acceptedDraftTokens == sampledTwin.acceptedDraftTokens),
            label + ": the unconstrained lane decoded other tokens than beside an unconstrained lane");
    if (cycle + 1 == kAdmitting)
      for (uint32_t slot = 0; slot < 2; ++slot)
        requireSameCommittedState(committedState(states, slot), admitted[slot],
                                  label + ": lane " + std::to_string(slot));
    if (cycle == kAdmitting)
      requireSameCommittedState(committedState(states, 1), forcedSampled,
                                label + ": the unconstrained lane");
  }
  for (const uint64_t id : mixed)
    executor.end(id);
  std::cout << "constrained_lane_shares_decode=PASS\n";
}

// A constrained lane's mask request simulates its rows' tokens alone, fewer
// than a verify block's: the runtime takes the masks the server answers it
// with, one at its anchor and one after each simulated token, and the lane
// decodes to its budget. Under --verify-rows all its rows do not follow its
// output left (requireCyclesVerifyTheirOutputLeft): a lane whose output
// budget leaves it fewer tokens than a draft block's rows still verifies a
// draft's block. Its masks admit every token but the stop tokens.
void requireConstrainedLaneTakesTheMasksItAskedFor(model::Runtime &executor,
                                                   const model::ModelDescriptor &descriptor,
                                                   std::span<const uint32_t> seed) {
  constexpr uint32_t kRows = model::ExecutionLimits::targetVerifyRows;
  constexpr uint32_t kPromptTokens = 64, kBudget = 5;
  const uint32_t maskWords = targetTokens->maskWords();
  const ops::StopTokens stops =
      std::visit([](const auto &layout) { return layout.stopTokens; }, descriptor.target);
  const auto admitting = [&](size_t rows) {
    std::vector<uint32_t> words(rows * maskWords, ~0U);
    for (size_t row = 0; row < rows; ++row)
      for (const uint32_t stop : stops.tokens())
        words[row * maskWords + stop / 32] &= ~(1U << (stop % 32));
    return words;
  };
  std::vector<uint32_t> prompt(kPromptTokens);
  for (uint32_t index = 0; index < kPromptTokens; ++index)
    prompt[index] = seed[(index + 29) % seed.size()];
  EngineRequest request = makeRequest(940, prompt, kBudget);
  request.constraint = ConstraintMode::TokenMask;
  const std::vector<uint32_t> pages = pageRange(40, requestPages(kPromptTokens + kBudget));
  beginCold(executor, request, 0);
  require(prefillChunk(executor, request.id, 0, prompt, pages).nextDecodeStage == DecodeStage::ApplyInitialMask,
          "a constrained lane's prompt did not ask for its first mask");
  provideMask(executor, request.id, admitting(1));
  static_cast<void>(decodeOne(executor, request.id, kPromptTokens, pages, DecodeStage::ApplyInitialMask));
  std::vector<uint32_t> tokens;
  uint32_t fewest = kRows;
  for (bool finished = false; !finished && tokens.size() < kBudget;) {
    PendingMaskedDecode pending = beginMaskedDecodeOne(executor, request.id, kPromptTokens + tokens.size(), pages);
    require(pending.maskRequests.size() == 1, "a constrained cycle did not ask for its lane's mask");
    // Its rows, its anchor's among them, are a draft's block, whatever its
    // output budget leaves.
    const ModelMaskRequest &asked = pending.maskRequests[0];
    const size_t simulated = asked.simulationTokens.size();
    require(simulated == model::StepCosts::kNarrowCap,
            "a constrained cycle simulated " + std::to_string(simulated) + " rows, not a draft's block");
    fewest = std::min(fewest, static_cast<uint32_t>(simulated));
    provideMask(executor, request.id, admitting(simulated + 1));
    const std::vector<ModelStepResult> results = finishMaskedDecode(std::move(pending));
    require(results.size() == 1 && results[0].failure.empty(), "a constrained cycle near its budget failed");
    tokens.insert(tokens.end(), results[0].outputTokens.begin(), results[0].outputTokens.end());
    finished = results[0].finished;
  }
  require(fewest < kRows && tokens.size() == kBudget,
          "the constrained lane did not decode to its budget on fewer rows than a block's");
  executor.end(request.id);
  std::cout << "constrained_lane_masks_asked_for=PASS fewest_rows=" << fewest << "\n";
}

// A constrained lane's grammar run, the tokens its grammar forced after the
// path the lane retained (model::forcedAfter), is its next cycle's proposals
// alone, as a thinking end is: beside a forced token the draft's rows are
// dead, so the lane grows no tree beside the run, and in a step of a verify
// block's rows it verifies its anchor and the run, which its mask request
// simulates as a chain.
void requireForcedChainGrowsNoTree(model::Runtime &executor, const model::ModelDescriptor &descriptor,
                                   std::span<const uint32_t> seed, std::optional<float> stopTemperature = {}) {
  constexpr uint32_t kPromptTokens = 64, kBudget = 16;
  const uint32_t maskWords = targetTokens->maskWords();
  const ops::StopTokens stops =
      std::visit([](const auto &layout) { return layout.stopTokens; }, descriptor.target);
  const auto admitting = [&](size_t rows) {
    std::vector<uint32_t> words(rows * maskWords, ~0U);
    for (size_t row = 0; row < rows; ++row)
      for (const uint32_t stop : stops.tokens())
        words[row * maskWords + stop / 32] &= ~(1U << (stop % 32));
    return words;
  };
  std::vector<uint32_t> prompt(kPromptTokens), run;
  for (uint32_t index = 0; index < kPromptTokens; ++index)
    prompt[index] = seed[(index + 31) % seed.size()];
  for (const uint32_t token : seed)
    if (run.size() < 4 && !stops.contains(token))
      run.push_back(token);
  EngineRequest request = makeRequest(941, prompt, kBudget);
  request.constraint = ConstraintMode::TokenMask;
  if (stopTemperature) {
    if (stops.tokens().empty()) return;
    run.back() = stops.tokens().front();
    request.sampling = {.temperature = *stopTemperature, .topP = 0.95F, .topK = 20, .seed = 211};
  }
  const std::vector<uint32_t> pages = pageRange(40, requestPages(kPromptTokens + kBudget));
  beginCold(executor, request, 0);
  require(prefillChunk(executor, request.id, 0, prompt, pages).nextDecodeStage == DecodeStage::ApplyInitialMask,
          "a forced run's prompt did not ask for its first mask");
  provideMask(executor, request.id, admitting(1));
  static_cast<void>(decodeOne(executor, request.id, kPromptTokens, pages, DecodeStage::ApplyInitialMask));
  // A cycle of the anchor alone, after which the grammar forces the run: its
  // selection the run's first token, the run past it the next cycle's chain.
  model::RuntimeInstrumentation::forceStepRows(executor, 1);
  PendingMaskedDecode first = beginMaskedDecodeOne(executor, request.id, kPromptTokens, pages);
  require(first.maskRequests.size() == 1 && first.maskRequests[0].simulationTokens.size() == 1,
          "a one-row step's mask request simulated other than its anchor");
  std::vector<uint32_t> words = admitting(2), forced;
  std::fill_n(words.begin() + maskWords, maskWords, 0U);
  words[maskWords + run[0] / 32] = 1U << (run[0] % 32);
  for (const uint32_t token : run) {
    forced.push_back(1);
    forced.push_back(token);
  }
  const std::optional<std::string> rejected = executor.provideMask(request.id, words, forced);
  require(!rejected, "the runtime rejected a grammar's forced run: " + rejected.value_or(""));
  const std::vector<ModelStepResult> taken = finishMaskedDecode(std::move(first));
  require(taken.size() == 1 && taken[0].failure.empty() && !taken[0].finished, "a forced run's first cycle failed");
  model::RuntimeInstrumentation::forceStepRows(executor, model::ExecutionLimits::targetVerifyRows);
  PendingMaskedDecode next = beginMaskedDecodeOne(executor, request.id, kPromptTokens + 1, pages);
  const ModelMaskRequest asked = next.maskRequests.at(0);
  // As in a tree that the draft grows, a greedy lane has no stop row.
  const bool omitsStop = stopTemperature && *stopTemperature == 0;
  bool chain = std::ranges::equal(asked.simulationTokens, std::span(run).first(run.size() - omitsStop));
  for (size_t row = 1; row < asked.parents.size(); ++row) chain = chain && asked.parents[row] == row - 1;
  require(chain, "a lane's forced run grew a tree beside it: its mask request simulated " +
                     std::to_string(asked.simulationTokens.size()) + " rows");
  // Its masks admit the run alone, as its grammar's do, and after it every
  // token but the stop tokens.
  std::vector<uint32_t> runWords = admitting(asked.simulationTokens.size() + 1);
  for (size_t at = 1; at < run.size(); ++at) {
    std::fill_n(runWords.begin() + static_cast<std::ptrdiff_t>(at * maskWords), maskWords, 0U);
    runWords[at * maskWords + run[at] / 32] = 1U << (run[at] % 32);
  }
  provideMask(executor, request.id, runWords);
  const std::vector<ModelStepResult> done = finishMaskedDecode(std::move(next));
  model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
  require(done.size() == 1 && done[0].failure.empty() && done[0].outputTokens == run &&
              done[0].finished == stopTemperature.has_value(),
          "a lane did not retain its forced run");
  executor.end(request.id);
  std::cout << "forced_chain_grows_no_tree=PASS rows=" << asked.simulationTokens.size() << "\n";
}

// The tokens a grammar forces, which the server sends with a mask as pairs of
// a mask row and a token (Runtime::provideMask), are a constrained lane's next
// host chain where the selection after that row's path begins them: its next
// cycle's mask request starts with them, a chain from its anchor (parents 0,
// 1, ...), and the cycle retains them where its masks select them. The lane's
// first mask, of one row, admits a alone and forces a, then f1 to f3; its
// first cycle walks a to f3, selects b after f3, and its masks force b, then
// g1 and g2, after the path's last row (its mask row 4, the row after the
// deepest retained row); the next cycle starts with b, g1 and g2 and retains
// them. The tokens occur nowhere in the prompt, which no lookup chain could
// then propose.
void requireGrammarChainsAreVerified(model::Runtime &executor, const model::ModelDescriptor &descriptor,
                                     std::span<const uint32_t> seed) {
  constexpr uint32_t kPromptTokens = 64, kBudget = 16;
  const ops::StopTokens stops =
      std::visit([](const auto &layout) { return layout.stopTokens; }, descriptor.target);
  std::vector<uint32_t> prompt(kPromptTokens);
  for (uint32_t index = 0; index < kPromptTokens; ++index) prompt[index] = seed[(index + 31) % seed.size()];
  // Tokens a, f1 to f3, b, g1, g2, a cycle's last selection and the
  // selection after every row off a walked path.
  std::vector<uint32_t> fresh;
  for (uint32_t token = 1000; fresh.size() < 9; ++token)
    if (!stops.contains(token) && std::ranges::find(prompt, token) == prompt.end()) fresh.push_back(token);
  const uint32_t a = fresh[0], b = fresh[4], last = fresh[7], other = fresh[8];
  const std::vector<uint32_t> first{a, fresh[1], fresh[2], fresh[3]}, second{b, fresh[5], fresh[6]};
  // Pairs of mask row `row` and each of `tokens`.
  const auto forcedAt = [](uint32_t row, std::span<const uint32_t> tokens) {
    std::vector<uint32_t> pairs;
    for (const uint32_t token : tokens) pairs.insert(pairs.end(), {row, token});
    return pairs;
  };
  const auto answer = [&](uint64_t id, std::span<const uint32_t> words, std::span<const uint32_t> forced) {
    const std::optional<std::string> rejected = executor.provideMask(id, words, forced);
    require(!rejected, "grammar chains: the runtime rejected a mask and its forced tokens: " + rejected.value_or(""));
  };
  EngineRequest request = makeRequest(945, prompt, kBudget);
  request.constraint = ConstraintMode::TokenMask;
  const std::vector<uint32_t> pages = pageRange(40, requestPages(kPromptTokens + kBudget));
  beginCold(executor, request, 0);
  require(prefillChunk(executor, request.id, 0, prompt, pages).nextDecodeStage == DecodeStage::ApplyInitialMask,
          "grammar chains: a constrained lane's prompt did not ask for its first mask");
  answer(request.id, singletonMasks(std::array{a}), forcedAt(0, first));
  static_cast<void>(decodeOne(executor, request.id, kPromptTokens, pages, DecodeStage::ApplyInitialMask));
  require(model::RuntimeInstrumentation::pendingToken(executor, request.id) == a,
          "grammar chains: the first token is not the one its mask admits");
  // A cycle whose request must start with `chain`, its masks walking it and
  // selecting `after` past it, with `forced` after its last row; it commits
  // the chain.
  uint64_t position = kPromptTokens;
  const auto cycle = [&](std::span<const uint32_t> chain, uint32_t after, std::span<const uint32_t> forced,
                         const std::string &label) {
    PendingMaskedDecode pending = beginMaskedDecodeOne(executor, request.id, position, pages);
    require(pending.maskRequests.size() == 1, label + ": the constrained cycle did not ask for its lane's mask");
    const ModelMaskRequest &asked = pending.maskRequests[0];
    bool starts = asked.simulationTokens.size() >= chain.size();
    for (uint32_t row = 0; row < chain.size() && starts; ++row)
      starts = asked.simulationTokens[row] == chain[row] && (!row || asked.parents.at(row) == row - 1);
    require(starts, label + ": the mask request does not start with the grammar's forced tokens as a chain");
    // Singleton masks that walk the chain: before the anchor its token,
    // after each chain row the next one's, after the last `after`, which
    // none of that row's children is, so the walk ends there, and `other`
    // after every row off the chain.
    const auto lastRow = static_cast<uint32_t>(chain.size() - 1);
    for (uint32_t row = 1; row < asked.simulationTokens.size(); ++row)
      require(asked.parents.at(row) != lastRow || asked.simulationTokens[row] != after,
              label + ": a child of the chain's last row is the token selected after it");
    std::vector<uint32_t> selected(asked.simulationTokens.size() + 1, other);
    std::ranges::copy(chain, selected.begin());
    selected[chain.size()] = after;
    answer(request.id, singletonMasks(selected), forcedAt(lastRow + 1, forced));
    const std::vector<ModelStepResult> results = finishMaskedDecode(std::move(pending));
    require(results.size() == 1 && results[0].failure.empty() && !results[0].finished &&
                std::ranges::equal(results[0].outputTokens, chain),
            label + ": the cycle did not retain the forced chain");
    position += chain.size();
  };
  // b begins the tokens forced after the first cycle's path, g1 and g2 the
  // next cycle's chain.
  cycle(first, b, second, "grammar chains, the first mask's");
  cycle(second, last, {}, "grammar chains, a verify mask's");
  executor.end(request.id);
  std::cout << "grammar_chains_verified=PASS\n";
}

// Every attention layer's K/V in the slot of `position` of a lane's pages, as
// stored: of each KV head its keys, values, and their scales where its format
// has them, layer by layer.
std::vector<uint8_t> slotBytes(const kv::PageStorage &pages, std::span<const uint32_t> pageTable, uint64_t position) {
  const kv::Layout layout = pages.layout();
  require(position / kv::kPageTokens < pageTable.size(), "a K/V slot past its lane's pages");
  const auto token = static_cast<uint32_t>(position % kv::kPageTokens);
  std::vector<uint8_t> bytes;
  for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer) {
    const kv::Layout storage = layout.forLayer(layer);
    const uint32_t row = storage.dataBytesPerTokenHead(), scaleRow = storage.scaleBytesPerTokenHead();
    // Dimension-major values have one column per dimension, or per pair for packed Q4.
    const uint32_t columns = std::min(row, storage.headDimension), element = row / columns;
    const std::array<std::span<std::byte>, 4> spans =
        pages.layerSpans(pageOfLayer(layout, pageTable[position / kv::kPageTokens], layer), layer);
    const auto append = [&](uint32_t tensor, uint64_t at, uint64_t count) {
      const auto *data = reinterpret_cast<const uint8_t *>(spans[tensor].data()) + at;
      bytes.insert(bytes.end(), data, data + count);
    };
    for (uint32_t head = 0; head < layout.kvHeads; ++head) {
      const uint64_t place = uint64_t{head} * kv::kPageTokens + token;
      append(SPLASH_KV_KEYS, place * row, row);
      if (storage.valuesTokenMajor)
        append(SPLASH_KV_VALUES, place * row, row);
      else
        for (uint32_t at = 0; at < columns; ++at)
          append(SPLASH_KV_VALUES, splash_kv_value_element(head, token, at, columns) * element, element);
      if (scaleRow)
        for (const uint32_t scales : {SPLASH_KV_KEY_SCALES, SPLASH_KV_VALUE_SCALES})
          append(scales, place * scaleRow, scaleRow);
    }
  }
  return bytes;
}

// Two paths of a step select from a row within the target's rounding of one
// another: a greedy lane's rows and the one-row decode's, a branched lane's
// and its chain's (requireNearTies). How far two computations of a row lie
// apart (apart) is the most they move the difference of two logits among the
// two best tokens of one and the best of the other, of the tokens a lane
// that ignores end-of-sequence admits: where they select different tokens,
// at least the gap of each selection below the other row's best
// (gapBelowBest), summed. A path's row that selects another token than its
// reference's lies at most kNearTieGap from it. A target that routes experts
// carries a step's rounding to its logits through its routes, which change
// at near ties of its router's scores: its bound is the larger of
// kNearTieGap and kRoundingFactor times its own rounding (roundingBound),
// which the greedy chains measure in the run on their own rows, between
// computations that no lane, tree or branch reaches (requireArgmaxChain,
// roundingOf).
// That bound cannot see a fault that moves a routed target's row no further
// than its own rounding does. What holds a routed target's lanes exactly:
// the K/V a branched path commits and the first layer after its fold, bit
// for bit (requireBranchedPathsMatchChains); a mixed step's rows in the step
// of its lanes reversed (requireMixedStepMatchesLanesAlone); a path's rows
// whatever its tree's other rows hold, on staged expert tiles
// (requirePathsIgnoreTheirSiblings); gguf-moe's lanes, each lane's row of
// the expert block; and the dense targets, whose steps the routed ones share
// but for their experts, at kNearTieGap. A dense target takes no measured
// bound: a fault that every step of more than one row shares would raise
// the measure with the rows it judges.
// Measured (make test-real's first run, 11-17), the chains' largest gaps were
// 0.0015 on Qwen3.8-27B MLX 4-bit and 0.040 on its UD-Q4_K_M (36 GB M5 Max),
// 0.20 on Flint mixed-3-4bit and 0.35-0.56 on Flint UD-Q4_K_XL (64 GB M5 Pro),
// whose gaps reached 0.80 in other runs, and the mixed-3-4bit's 1.50 with
// bf16 K/V: its routed experts' tiles and its attention carry a step's
// rounding further than the Qwen models'. Errors lie far past it: a step's
// K/V committed along no accepted path put a token 9.2 below the best on
// Qwen3.8-27B MLX 4-bit and 29.5 on Flint UD-Q4_K_XL, a lane's tokens emitted
// out of order 17.5 and 28.8 (10.8 and 11.0 on Qwen3.6-35B-A3B). It does not
// guard precision (dev/benchmarks/logit_compare.py does).
constexpr float kNearTieGap = 2.0F;
constexpr float kRoundingFactor = 2.0F;
[[nodiscard]] constexpr float roundingBound(bool routed, float rounding) noexcept {
  return routed ? std::max(kNearTieGap, kRoundingFactor * rounding) : kNearTieGap;
}

// The best of `logits` among the tokens a lane that ignores end-of-sequence
// admits (no stop token, no unselectable logit), and how far `token` lies
// below it.
uint32_t bestAdmitted(std::span<const float> logits, const ops::StopTokens &stops) {
  uint32_t best = 0;
  float most = -std::numeric_limits<float>::infinity();
  for (uint32_t id = 0; id < logits.size(); ++id)
    if (!stops.contains(id) && !test::unselectableLogit(logits[id]) && logits[id] > most) {
      most = logits[id];
      best = id;
    }
  return best;
}
float gapBelowBest(std::span<const float> logits, uint32_t token, const ops::StopTokens &stops) {
  return logits[bestAdmitted(logits, stops)] - logits[token];
}

// A row's leading logits: its kTokens best tokens among those a lane that
// ignores end-of-sequence admits, best first, each with its logit. What a
// check keeps of a row to compare another computation of it with.
struct LeadingLogits final {
  static constexpr size_t kTokens = 64;
  std::vector<std::pair<uint32_t, float>> best;

  LeadingLogits(std::span<const float> logits, const ops::StopTokens &stops) {
    // A heap of the best so far, the least of them first.
    const auto above = [](const auto &left, const auto &right) { return left.second > right.second; };
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if ((best.size() == kTokens && logits[id] <= best.front().second) || stops.contains(id) ||
          test::unselectableLogit(logits[id]))
        continue;
      if (best.size() == kTokens) {
        std::ranges::pop_heap(best, above);
        best.pop_back();
      }
      best.emplace_back(id, logits[id]);
      std::ranges::push_heap(best, above);
    }
    std::ranges::sort(best, above);
    require(best.size() >= 2, "a row of logits admits fewer than two tokens");
  }
  // `token`'s logit; none where it is not among them.
  [[nodiscard]] std::optional<float> of(uint32_t token) const {
    const auto found = std::ranges::find(best, token, &std::pair<uint32_t, float>::first);
    return found == best.end() ? std::nullopt : std::optional(found->second);
  }
};

// How far two computations of a row lie apart, `row` and the one whose
// leading logits `kept` holds: the most they move the difference of two
// logits among `kept`'s two best tokens and `row`'s best. No bound holds
// (infinity) where `kept` does not hold `row`'s best among its leading
// logits, or `row` cannot select one of `kept`'s two best.
float apart(const LeadingLogits &kept, std::span<const float> row, const ops::StopTokens &stops) {
  float least = std::numeric_limits<float>::infinity(), most = -least;
  const auto moved = [&](std::optional<float> logit, uint32_t token) {
    const float difference =
        logit && !test::unselectableLogit(row[token]) ? *logit - row[token] : std::numeric_limits<float>::quiet_NaN();
    least = std::min(least, difference);
    most = std::max(most, difference);
    return !std::isnan(difference);
  };
  const uint32_t other = bestAdmitted(row, stops);
  const bool held = moved(kept.best[0].second, kept.best[0].first) && moved(kept.best[1].second, kept.best[1].first) &&
                    moved(kept.of(other), other);
  return held ? most - least : std::numeric_limits<float>::infinity();
}

// A target's rounding of a row, between two of its computations that no
// lane, tree or branch reaches: how far they lie apart where they contest
// its selection, by selecting different tokens or by `kept`'s two best lying
// within kNearTieGap of one another; none elsewhere, where a token that
// leads its row moves the rest without a selection to change.
float roundingOf(const LeadingLogits &kept, std::span<const float> row, const ops::StopTokens &stops) {
  const bool contested = kept.best[0].second - kept.best[1].second <= kNearTieGap ||
                         bestAdmitted(row, stops) != kept.best[0].first;
  return contested ? apart(kept, row, stops) : 0.0F;
}

// The furthest of the rows a check compared: how far its two computations
// lay apart, and the row's name with their logits (apartText).
struct Furthest final {
  float apart = 0.0F;
  std::string row;
};

// The logits `apart` compares, for a line of a log: `kept`'s best three
// tokens and `row`'s, each token with its logit, and `row`'s logits of
// `kept`'s two best.
std::string apartText(const LeadingLogits &kept, std::span<const float> row, const ops::StopTokens &stops) {
  const LeadingLogits other(row, stops);
  std::ostringstream text;
  const auto best = [&](const LeadingLogits &leading) {
    for (size_t at = 0; at < std::min<size_t>(leading.best.size(), 3); ++at)
      text << (at ? " " : "") << leading.best[at].first << ':' << leading.best[at].second;
  };
  best(kept);
  text << " against ";
  best(other);
  text << ", which holds " << kept.best[0].first << ':' << row[kept.best[0].first] << ' ' << kept.best[1].first << ':'
       << row[kept.best[1].first];
  return text.str();
}

// The constrained greedy lanes of the branched checks
// (requireBranchedPathsMatchChains, requirePathsIgnoreTheirSiblings): each
// lane's prompt is the seed's tokens from an offset of its own, ending two
// tokens before the page boundary `boundary`, where a lane's cycle captures
// its state where the target captures in decode (Runtime::capturesInDecode).
class BranchedLanes final {
public:
  struct Lane final {
    uint64_t id = 0;
    uint32_t index = 0;
    std::vector<uint32_t> pages;
    uint64_t position = 0;
    std::vector<uint32_t> tokens;
    std::shared_ptr<const CompositeState> capture;
  };
  // A path of a lane's tree that branches and the masks that force the
  // lane's selections down it (branch); its rows also as a row mask
  // (metal/abi/VerifyTree.h).
  struct Path final {
    std::vector<uint32_t> rows;
    std::vector<uint32_t> masks;
    uint32_t mask = 0;
  };

  BranchedLanes(model::Runtime &executor, const model::ModelDescriptor &descriptor, std::span<const uint32_t> seed,
                uint32_t boundary, std::string name)
      : executor_(executor), seed_(seed), boundary_(boundary), name_(std::move(name)),
        maskWords_(targetTokens->maskWords()), captures_(executor.capturesInDecode()),
        stops_(std::visit([](const auto &layout) { return layout.stopTokens; }, descriptor.target)) {}

  [[nodiscard]] uint32_t boundary() const noexcept { return boundary_; }
  [[nodiscard]] uint32_t promptTokens() const noexcept { return boundary_ - 2; }
  [[nodiscard]] bool captures() const noexcept { return captures_; }
  [[nodiscard]] const ops::StopTokens &stops() const noexcept { return stops_; }

  // The most lanes of a branched check, whose steps force a verify block a
  // lane: the runtime's, up to the 32 whose blocks fill a step's most rows
  // (ExecutionLimits::maximumStepRows); a step of more lanes holds fewer rows
  // a lane (ExecutionLimits::stepRows), and forceStepRows refuses more.
  [[nodiscard]] static uint32_t blockLanes(const model::Runtime &executor) noexcept {
    return std::min(executor.commandLimits().lanes,
                    model::ExecutionLimits::maximumStepRows / model::ExecutionLimits::targetVerifyRows);
  }

  // Rows' masks admitting every token but the stop tokens; row `row`'s
  // admitting `token` alone (force) or every token it admitted but `token`
  // (exclude).
  [[nodiscard]] std::vector<uint32_t> admitting(size_t rows) const {
    std::vector<uint32_t> words(rows * maskWords_, ~0U);
    for (size_t row = 0; row < rows; ++row)
      for (const uint32_t stop : stops_.tokens())
        exclude(words, row, stop);
    return words;
  }
  void force(std::vector<uint32_t> &words, size_t row, uint32_t token) const {
    std::fill_n(words.begin() + static_cast<std::ptrdiff_t>(row * maskWords_), maskWords_, 0U);
    words[row * maskWords_ + token / 32] = 1U << (token % 32);
  }
  void exclude(std::vector<uint32_t> &words, size_t row, uint32_t token) const {
    words[row * maskWords_ + token / 32] &= ~(1U << (token % 32));
  }
  // A lane's prompt: the seed's tokens from an offset of its own, the last
  // page's 30; a prompt longer than a page leads with tokens of the seed in
  // an order of the lane's own, which repeats nothing a draft could follow
  // with certainty, so that the last 30 tokens decide its tree as on a page.
  [[nodiscard]] std::vector<uint32_t> prompt(uint32_t lane) const {
    constexpr uint32_t kTail = kv::kPageTokens - 2;
    const uint32_t lead = promptTokens() - kTail;
    std::vector<uint32_t> tokens(promptTokens());
    std::mt19937 order(lane);
    for (uint32_t index = 0; index < lead; ++index) tokens[index] = seed_[order() % seed_.size()];
    for (uint32_t index = 0; index < kTail; ++index) tokens[lead + index] = seed_[(index + 13 * lane) % seed_.size()];
    return tokens;
  }

  // A lane of prompt `index` in state lane `stateLane` to its first token,
  // admitted, its prompt prefilled in chunks of the prefill budget; with
  // `replay`, restored from `capture` at the boundary and its replayed rows
  // prefilled after it; with `run`, its first token run's first, the grammar
  // forcing the rest after it: the lane's next cycle's rows, a chain.
  Lane start(uint64_t id, uint32_t index, uint32_t stateLane, std::vector<uint32_t> pages,
             std::span<const uint32_t> replay = {}, std::shared_ptr<const CompositeState> capture = {},
             std::span<const uint32_t> run = {}) {
    Lane lane;
    lane.id = id;
    lane.index = index;
    lane.pages = std::move(pages);
    std::vector<uint32_t> tokens = prompt(index);
    tokens.insert(tokens.end(), replay.begin(), replay.end());
    EngineRequest request = makeRequest(id, tokens, kBudget);
    request.constraint = ConstraintMode::TokenMask;
    beginCold(executor_, request, stateLane);
    const uint32_t first = capture ? boundary_ : 0;
    if (capture) restoreActivePrefix(executor_, id, static_cast<uint32_t>(tokens.size()), boundary_, capture);
    constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget;
    DecodeStage stage = DecodeStage::Regular;
    for (uint32_t from = first; from < tokens.size(); from += chunk)
      stage = prefillChunk(executor_, id, from, std::span(tokens).subspan(from, std::min<size_t>(chunk, tokens.size() - from)),
                           lane.pages)
                  .nextDecodeStage;
    require(stage == DecodeStage::ApplyInitialMask, name_ + ": a constrained lane's prompt did not ask for its first mask");
    if (run.empty()) {
      provideMask(executor_, id, admitting(1));
    } else {
      std::vector<uint32_t> forced;
      for (const uint32_t token : run) forced.insert(forced.end(), {0U, token});
      const std::optional<std::string> rejected = executor_.provideMask(id, singletonMasks(run.first(1)), forced);
      require(!rejected, name_ + ": the runtime rejected a twin's forced run: " + rejected.value_or(""));
    }
    static_cast<void>(decodeOne(executor_, id, tokens.size(), lane.pages, DecodeStage::ApplyInitialMask));
    lane.position = tokens.size();
    return lane;
  }

  // A cycle of the lanes, each item capturing at the boundary while its lane
  // has not where `capture`; `masks` answers each lane's mask request.
  void cycle(std::vector<Lane> &lanes, bool capture,
             const std::function<std::vector<uint32_t>(const Lane &, const ModelMaskRequest &)> &masks) {
    BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> items;
    for (const Lane &lane : lanes) {
      plan.items.push_back({lane.id, 0});
      ModelBatchItem item = withRevision({lane.id, lane.position, 0, lane.pages});
      if (capture && captures_ && !lane.capture) {
        metal::AllocationFailure refusal;
        item.stateCaptures.push_back({boundary_, executor_.reserveState(lane.id, boundary_, refusal)});
        require(item.stateCaptures.back().reservation != nullptr, name_ + ": a capture's buffers were refused");
      }
      items.push_back(std::move(item));
    }
    PendingMaskedDecode pending = beginMaskedDecode(executor_, plan, items);
    items.clear();
    require(pending.maskRequests.size() == lanes.size(), name_ + ": a lane asked for no mask");
    for (const ModelMaskRequest &request : pending.maskRequests)
      provideMask(executor_, request.requestId,
                  masks(*std::ranges::find(lanes, request.requestId, &Lane::id), request));
    const std::vector<ModelStepResult> results = finishMaskedDecode(std::move(pending));
    require(results.size() == lanes.size(), name_ + ": a cycle lost a lane");
    for (uint32_t index = 0; index < lanes.size(); ++index) {
      Lane &lane = lanes[index];
      const ModelStepResult &result = results[index];
      require(result.failure.empty() && !result.finished,
              name_ + ": a cycle failed or ended a lane: " + result.failure +
                  (result.finished ? " (finished at " + std::to_string(lane.tokens.size()) + " tokens)" : ""));
      lane.tokens.insert(lane.tokens.end(), result.outputTokens.begin(), result.outputTokens.end());
      lane.position += result.outputTokens.size() - result.outputTokensWithoutKv;
      if (!result.capturedStates.empty()) lane.capture = result.capturedStates.front();
    }
  }

  // Each lane's raw logits of its anchor's row, in a cycle of a row a lane
  // that admits every token.
  std::vector<std::vector<float>> nextLogits(std::vector<Lane> &lanes) {
    model::RuntimeInstrumentation::forceStepRows(executor_, static_cast<uint32_t>(lanes.size()));
    model::RuntimeInstrumentation::captureTargetLogits(executor_, true);
    static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor_));
    cycle(lanes, false, [&](const Lane &, const ModelMaskRequest &request) {
      return admitting(request.simulationTokens.size() + 1);
    });
    model::RuntimeInstrumentation::captureTargetLogits(executor_, false);
    model::RuntimeInstrumentation::forceStepRows(executor_, std::nullopt);
    return model::RuntimeInstrumentation::takeTargetLogits(executor_);
  }

  // The logits of a request's first selection after a restore from a lane's
  // capture, which replays the lane's token at the boundary.
  std::vector<float> restoredLogits(const Lane &lane, uint64_t id) {
    model::RuntimeInstrumentation::captureTargetLogits(executor_, true);
    static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor_));
    const Lane restored = start(id, lane.index, 0, lane.pages,
                                std::span(lane.tokens).first(boundary_ + 1 - promptTokens()), lane.capture);
    model::RuntimeInstrumentation::captureTargetLogits(executor_, false);
    executor_.end(restored.id);
    std::vector<std::vector<float>> logits = model::RuntimeInstrumentation::takeTargetLogits(executor_);
    require(logits.size() == 1, name_ + ": a restored request's selection copied no logits");
    return std::move(logits.front());
  }

  // The path of the tree of `request` that branches: its rows from the
  // anchor's to the first branch with a later child of no stop token, then
  // that child's descendants down their first children, short of a stop
  // token, since a path forced through a stop token would end its lane. Its
  // masks make each path row select the next one's token and the last none
  // of its children's, so that the path ends where it was forced (on
  // Qwen3.6-35B-A3B a row whose first child is a stop token selected its
  // later child's).
  [[nodiscard]] Path branch(const ModelMaskRequest &request, const std::string &label) const {
    const std::vector<uint32_t> &parents = request.parents;
    const auto rows = static_cast<uint32_t>(request.simulationTokens.size());
    std::vector<std::vector<uint32_t>> children(rows);
    for (uint32_t row = 1; row < rows; ++row) children.at(parents[row]).push_back(row);
    const auto stop = [&](uint32_t row) { return row && stops_.contains(request.simulationTokens[row]); };
    Path path;
    for (uint32_t branch = 0; branch < rows && path.rows.empty(); ++branch) {
      std::vector<uint32_t> up;
      for (uint32_t row = branch;; row = parents[row]) {
        up.insert(up.begin(), row);
        if (!row) break;
      }
      if (std::ranges::any_of(up, stop))
        continue;
      for (size_t child = 1; child < children[branch].size() && path.rows.empty(); ++child) {
        if (stop(children[branch][child]))
          continue;
        path.rows = up;
        for (uint32_t row = children[branch][child];; row = children[row].front()) {
          path.rows.push_back(row);
          if (children[row].empty() || stop(children[row].front())) break;
        }
      }
    }
    require(!path.rows.empty(),
            label + ": a lane's tree of " + std::to_string(rows) + " rows does not branch short of a stop token");
    path.masks = admitting(rows + 1);
    for (size_t at = 0; at + 1 < path.rows.size(); ++at)
      force(path.masks, 1 + path.rows[at], request.simulationTokens[path.rows[at + 1]]);
    for (const uint32_t child : children[path.rows.back()])
      exclude(path.masks, 1 + path.rows.back(), request.simulationTokens[child]);
    for (const uint32_t row : path.rows) path.mask |= 1U << row;
    return path;
  }

private:
  static constexpr uint32_t kBudget = 32;
  model::Runtime &executor_;
  std::span<const uint32_t> seed_;
  uint32_t boundary_;
  std::string name_;
  uint32_t maskWords_;
  bool captures_;
  ops::StopTokens stops_;
};

// A lane whose retained path branches commits what its step stored for the
// path's rows and what decoding its tokens one row a cycle, a chain, commits.
// From two up to the runtime's lanes, at most the 32 whose step holds sixteen
// rows each (BranchedLanes::blockLanes), constrained greedy lanes end their
// prompts two tokens before a page boundary and decode a step of sixteen rows
// a lane: each lane's masks force its selections down its tree's path through
// a row's second child, as deep as the tree goes, so the path branches and
// the path commit moves its rows' K/V across the boundary; each lane captures
// its state at the boundary where the target captures in decode
// (Runtime::capturesInDecode).
// The K/V, bit for bit: the path commit copies a path's rows with their int8
// scales as stored, so the slot of each depth of the path holds what the
// step's verify stored for the path's row there. A reference step before
// each, the same lanes from the same cold starts, retains each lane's anchor
// alone, which leaves every row the verify stored in its own slot; the two
// steps' trees must be one tree. A commit skipped, one that moves the wrong
// rows or a row's codes without its scales differs there by a whole row, which
// a bound on logits cannot see: a skipped commit put Qwen3.8-27B MLX 4-bit's
// next logits at 2.72 times a branch-free twin's distance from the chain's,
// inside the 0.22 to 2.78 times of legitimate runs (11-17), and moves no
// row's best token there.
// The fold of the path, bit for bit, for what the pages do not hold: after
// the branched step, the same lanes from the same cold starts decode each
// lane's tokens again in a step of the same rows, a twin a lane: its path's
// tokens a chain from its anchor, which the grammar forces after its first
// token (filled to the lane's rows), and the token its path selected after
// them; a twin's commit moves nothing. The first layer the target computes
// reads its rows' tokens alone, before any attention across the step's rows,
// tree transform or expert route can round the two steps apart, so after
// their next steps fold their paths the branched lane and its twin hold it
// bit for bit: a target with GDN layers (its first layer is one) in the
// lane's cell, convolution rows and recurrent state, and in the capture each
// makes at the boundary; a target without, its first attention layer's K/V
// in the path's slots. A GDN decode that folds and convolves a branched
// path's rows as the chain of its depth fails it: its first layer folds
// other tokens.
// The selections: each lane's tokens are decoded again alone, one row a
// cycle, each selection forced to the same token, capturing at the boundary
// too. A cycle of a row a lane more, and the first selection of a request
// restored from each capture, select the chain's token or from a row within
// the target's rounding of the chain's (roundingBound): a tree row that
// attends off its path, or a fold or capture wrong past the first layer,
// selects from another context. A dense target's rows are bounded here; a
// routed target's furthest row is returned for the run's greedy chains,
// which measure its rounding, to bound (requireNearTies). How far a twin's
// row, the same row in a step of the same lanes that no branch reaches, lies
// from its chain's is printed with it: a lane's few rows measure no bound.
// The logits' cosines to the chain's, the branched lanes' and the twins',
// are printed, not bounded: a step's rows and a chain's one row round apart
// (their tiles sum in different orders, which int8 K/V at one scale a row
// and head carries to every code near a half step), and where the chain's
// row puts all its mass on one token, or a routed target's expert routes
// flip at near ties, no twin bounds how far. Qwen3.8-27B UD-IQ3_XXS's lane 0,
// restored at its boundary, puts 1 - 1e-9 on a stop token there, and the
// chain's own row moved 1-cos 8.1e-2 between int8 and bf16 K/V at KL 6e-8; a
// lane of Flint UD-Q4_K_XL, restored, sat 3.5e-3 from its chain at KL 1.9
// with the same best token, where its twin sat at 4e-4 (a 12-core M6 and a
// 64 GB M5 Pro, 11-20).
// On Qwen4-35B-A3B UD-Q4_K_M, the computations of lane 0's next row, the
// same tokens at every width, select tokens that a prefill's row puts 6.66
// apart: its chain's best lay 6.54 below its twin's best at B2, and its
// branched lane's 2.62 below the chain's; with a bf16 GDN state the chain
// selected the prefill's token, and its B2 twin and B3 branched lane the
// token the chain had selected before, 4.77 below it, where B3's twin lay
// within the gap of the chain's best (0.98); on the MLX 4-bit, B3 lane 0's
// branched lane and twin selected a token 4.31 below its chain's best.
// Qwen4-35B-A3B's other lanes selected at most 0.17 below their chains' best
// (a 48 GB M5 Pro, 12-04). A twin's selection lay at most 0.12 below its
// chain's best on Qwen3.6-35B-A3B MLX 4-bit, 0 on Qwen3.8-Flash-Next Q2_0
// and 1.35 on Qwen4-35B-A3B MLX 4-bit with a bf16 GDN state.
Furthest requireBranchedPathsMatchChains(model::Runtime &executor, const kv::PageStorage &pages,
                                         const model::ModelDescriptor &descriptor, std::span<const uint32_t> seed,
                                         const model::QwenStateStorage &states, bool routed) {
  constexpr uint32_t kBoundary = kv::kPageTokens, kPrompt = kBoundary - 2;
  BranchedLanes paths(executor, descriptor, seed, kBoundary, "branched paths");
  using Lane = BranchedLanes::Lane;
  const bool captures = paths.captures();
  const ops::StopTokens &stops = paths.stops();
  const auto cosine = [](std::span<const float> left, std::span<const float> right) {
    require(left.size() == right.size() && !left.empty(), "branched paths: logits of two shapes");
    SimilarityAccumulator accumulator;
    for (size_t index = 0; index < left.size(); ++index) accumulator.add(left[index], right[index]);
    return accumulator.result().cosine;
  };
  // The first layer the target computes, as a lane holds it after its next
  // step folds its path of `depth` rows: a target with GDN layers, its first
  // one's convolution rows and recurrent state in the lane's cell `cell`; a
  // target without, its first attention layer's K/V in the path's slots of
  // `lanePages`.
  const model::GdnStateLayout gdn = states.layout().target;
  const auto firstLayer = [&](const std::vector<uint8_t> &cell, std::span<const uint32_t> lanePages, uint32_t depth) {
    std::vector<uint8_t> bytes;
    if (gdn.layers) {
      const auto carried = static_cast<std::ptrdiff_t>(uint64_t{gdn.convolutionHistory} * gdn.convolutionChannels * 2);
      const auto recurrent = static_cast<std::ptrdiff_t>(uint64_t{gdn.recurrentGroups} * gdn.recurrentRows *
                                                         gdn.recurrentColumns * ops::elementBytes(gdn.format));
      const auto state = cell.begin() + static_cast<std::ptrdiff_t>(gdn.convolutionBytes());
      bytes.assign(cell.begin(), cell.begin() + carried);
      bytes.insert(bytes.end(), state, state + recurrent);
      return bytes;
    }
    for (uint32_t at = 0; at < depth; ++at) {
      const std::vector<uint8_t> slot = slotBytes(pages, lanePages, kPrompt + at);
      bytes.insert(bytes.end(), slot.begin(),
                   slot.begin() + static_cast<std::ptrdiff_t>(slot.size() / pages.layout().attentionLayers));
    }
    return bytes;
  };
  // A lane's row `branchedRow` after its branched path: where it selects
  // another token than the chain's row `chainRow`, how far from it it lies,
  // the furthest of them kept; and, printed, the furthest a twin's row
  // (`twinRow`) lies from its chain's (roundingOf).
  Furthest furthest;
  float twinsFurthest = 0.0F;
  const auto selects = [&](std::span<const float> branchedRow, std::span<const float> chainRow,
                           std::span<const float> twinRow, const std::string &row) {
    const LeadingLogits branched(branchedRow, stops);
    twinsFurthest = std::max(twinsFurthest, roundingOf(LeadingLogits(twinRow, stops), chainRow, stops));
    if (branched.best.front().first == bestAdmitted(chainRow, stops))
      return;
    if (const float distance = apart(branched, chainRow, stops); distance > furthest.apart)
      furthest = {distance, row + ": " + apartText(branched, chainRow, stops)};
  };
  double nextLeast = 1.0, nextTwinLeast = 1.0, restoredLeast = 1.0, restoredTwinLeast = 1.0;
  uint64_t comparedRows = 0, movedRows = 0;
  for (const uint32_t width : checkedLanes(BranchedLanes::blockLanes(executor)) | std::views::drop(1)) {
    const std::string label = "branched paths B" + std::to_string(width);
    // Each lane's tree as its mask request gave it: its rows' tokens and
    // parents.
    using Tree = std::pair<std::vector<uint32_t>, std::vector<uint32_t>>;
    std::vector<Tree> trees(width), referenceTrees(width);
    // The reference step: the same lanes from the same cold starts in the same
    // step, each lane's row 0 selecting none of its children's tokens, so that
    // its path is its anchor alone, the commit moves nothing and slot kPrompt
    // + r keeps the K/V the verify stored for row r. A verify's rows depend on
    // the lane's state and tree alone; masks act on the selection after it.
    std::vector<std::vector<std::vector<uint8_t>>> stored(width);
    {
      std::vector<Lane> reference;
      for (uint32_t index = 0; index < width; ++index)
        reference.push_back(paths.start(1000 + index, index, index, pageRange(100 + 4 * index, 2)));
      model::RuntimeInstrumentation::forceStepRows(executor, width * model::ExecutionLimits::targetVerifyRows);
      paths.cycle(reference, false, [&](const Lane &lane, const ModelMaskRequest &request) {
        referenceTrees[lane.index] = {request.simulationTokens, request.parents};
        std::vector<uint32_t> words = paths.admitting(request.simulationTokens.size() + 1);
        for (uint32_t row = 1; row < request.parents.size(); ++row)
          if (request.parents[row] == 0) paths.exclude(words, 1, request.simulationTokens[row]);
        return words;
      });
      model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
      for (uint32_t lane = 0; lane < width; ++lane) {
        require(model::RuntimeInstrumentation::lastRetainedRows(executor, lane) == 1,
                label + ": lane " + std::to_string(lane) + " of the reference step retained more than its anchor");
        for (uint32_t row = 0; row < referenceTrees[lane].first.size(); ++row)
          stored[lane].push_back(slotBytes(pages, reference[lane].pages, kPrompt + row));
        executor.end(reference[lane].id);
      }
    }
    std::vector<Lane> branched;
    for (uint32_t index = 0; index < width; ++index)
      branched.push_back(paths.start(1000 + index, index, index, pageRange(100 + 4 * index, 2)));
    std::vector<uint32_t> forcedPaths(width);
    model::RuntimeInstrumentation::forceStepRows(executor, width * model::ExecutionLimits::targetVerifyRows);
    paths.cycle(branched, true, [&](const Lane &lane, const ModelMaskRequest &request) {
      trees[lane.index] = {request.simulationTokens, request.parents};
      BranchedLanes::Path path = paths.branch(request, label);
      forcedPaths[lane.index] = path.mask;
      return std::move(path.masks);
    });
    model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
    for (uint32_t lane = 0; lane < width; ++lane) {
      const uint32_t retained = model::RuntimeInstrumentation::lastRetainedRows(executor, lane);
      require(retained == forcedPaths[lane] && retained != test::chainPath(std::popcount(retained)),
              label + ": lane " + std::to_string(lane) + " retained rows " + std::to_string(retained) +
                  ", not its forced path's " + std::to_string(forcedPaths[lane]));
      require(branched[lane].position >= kBoundary && (branched[lane].capture || !captures),
              label + ": lane " + std::to_string(lane) + " ended at " + std::to_string(branched[lane].position) +
                  (branched[lane].capture ? "" : " without a capture") + ", short of the boundary at " +
                  std::to_string(kBoundary) + " or of its capture there");
      // The commit copies stored rows as they are: the slot of each depth of
      // the path holds the K/V the verify stored for the path's row there,
      // byte for byte, codes and scales of every layer and KV head.
      require(trees[lane] == referenceTrees[lane],
              label + ": lane " + std::to_string(lane) + "'s tree is not the reference step's: not the same step");
      uint32_t depth = 0;
      for (uint32_t path = forcedPaths[lane]; path; path &= path - 1, ++depth) {
        const auto row = static_cast<uint32_t>(std::countr_zero(path));
        require(slotBytes(pages, branched[lane].pages, kPrompt + depth) == stored[lane].at(row),
                label + ": lane " + std::to_string(lane) + "'s K/V at depth " + std::to_string(depth) +
                    " is not its path's row " + std::to_string(row) + " as the step stored it");
        ++comparedRows;
        movedRows += row != depth;
      }
    }
    const std::vector<std::vector<float>> branchedNext = paths.nextLogits(branched);
    std::vector<std::vector<uint8_t>> branchedFirst(width);
    for (const Lane &lane : branched)
      branchedFirst[lane.index] = firstLayer(bytesOf(states.current(lane.index).stateBase), lane.pages,
                                             static_cast<uint32_t>(std::popcount(forcedPaths[lane.index])));
    for (const Lane &lane : branched) executor.end(lane.id);
    // The twins, on pages of their own: each lane's tokens again in a step of
    // the same lanes and rows, its path's tokens a chain from its anchor,
    // which the grammar forces after its first token, filled to its rows with
    // a token other than the one its path selected after it, which the twin
    // selects too.
    std::vector<Lane> twins;
    for (const Lane &original : branched) {
      const auto depth = static_cast<uint32_t>(std::popcount(forcedPaths[original.index]));
      const uint32_t after = original.tokens.at(depth);
      std::vector<uint32_t> run(original.tokens.begin(), original.tokens.begin() + depth);
      run.resize(model::ExecutionLimits::targetVerifyRows,
                 *std::ranges::find_if(seed, [&](uint32_t token) { return token != after && !stops.contains(token); }));
      twins.push_back(paths.start(1030 + original.index, original.index, original.index,
                            pageRange(102 + 4 * original.index, 2), {}, {}, run));
    }
    model::RuntimeInstrumentation::forceStepRows(executor, width * model::ExecutionLimits::targetVerifyRows);
    paths.cycle(twins, true, [&](const Lane &lane, const ModelMaskRequest &request) {
      const auto depth = static_cast<uint32_t>(std::popcount(forcedPaths[lane.index]));
      std::vector<uint32_t> words = paths.admitting(request.simulationTokens.size() + 1);
      for (uint32_t row = 0; row < depth; ++row) paths.force(words, 1 + row, branched[lane.index].tokens.at(row + 1));
      return words;
    });
    model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
    for (uint32_t lane = 0; lane < width; ++lane) {
      const auto depth = static_cast<uint32_t>(std::popcount(forcedPaths[lane]));
      require(model::RuntimeInstrumentation::lastRetainedRows(executor, lane) == test::chainPath(depth) &&
                  std::ranges::equal(twins[lane].tokens, std::span(branched[lane].tokens).first(depth)) &&
                  (twins[lane].capture || !captures),
              label + ": lane " + std::to_string(lane) + "'s twin did not retain its path's tokens as a chain" +
                  (twins[lane].capture || !captures ? "" : " or did not capture at the boundary"));
    }
    const std::vector<std::vector<float>> twinNext = paths.nextLogits(twins);
    // The fold: each lane's first layer after its next step is its twin's, bit
    // for bit, and so is its capture's at the boundary.
    for (const Lane &lane : twins)
      require(firstLayer(bytesOf(states.current(lane.index).stateBase), lane.pages,
                         static_cast<uint32_t>(std::popcount(forcedPaths[lane.index]))) == branchedFirst[lane.index],
              label + ": lane " + std::to_string(lane.index) + "'s first layer after its path is not its twin's");
    for (const Lane &lane : twins) executor.end(lane.id);
    if (captures && gdn.layers)
      for (uint32_t lane = 0; lane < width; ++lane) {
        std::vector<uint32_t> through = paths.prompt(lane);
        through.insert(through.end(), branched[lane].tokens.begin(),
                       branched[lane].tokens.begin() + (kBoundary + 1 - kPrompt));
        const StateBytes own = restoredBytes(executor, states, 1023, 0, through, kBoundary, branched[lane].capture),
                         twin = restoredBytes(executor, states, 1024, 0, through, kBoundary, twins[lane].capture);
        require(firstLayer(own.cell, {}, 0) == firstLayer(twin.cell, {}, 0),
                label + ": lane " + std::to_string(lane) + "'s capture at the boundary is not its twin's in its first layer");
      }
    // Each lane's tokens again as a chain, alone, a row a cycle, each
    // selection forced to the branched lane's next token, on pages past every
    // lane's, whose K/V the restores read.
    for (const Lane &original : branched) {
      std::vector<Lane> chained{paths.start(1010 + original.index, original.index, 0,
                                            pageRange(100 + 4 * executor.commandLimits().lanes, 2))};
      model::RuntimeInstrumentation::forceStepRows(executor, 1);
      while (chained.front().position + 1 < original.position)
        paths.cycle(chained, true, [&](const Lane &lane, const ModelMaskRequest &request) {
          std::vector<uint32_t> words = paths.admitting(request.simulationTokens.size() + 1);
          paths.force(words, 1, original.tokens.at(lane.tokens.size() + 1));
          return words;
        });
      model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
      const Lane &chain = chained.front();
      require(chain.tokens == std::vector<uint32_t>(original.tokens.begin(),
                                                    original.tokens.begin() +
                                                        static_cast<std::ptrdiff_t>(chain.tokens.size())) &&
                  chain.position + 1 == original.position && (chain.capture || !captures),
              label + ": the chain did not decode the branched lane's tokens");
      // The chain's anchor is the branched lane's last token: one cycle more
      // reaches the branched lane's next row.
      const std::vector<std::vector<float>> chainNext = paths.nextLogits(chained);
      executor.end(chain.id);
      const std::string who = label + ": lane " + std::to_string(original.index);
      selects(branchedNext.at(original.index), chainNext.at(0), twinNext.at(original.index), who + "'s next row");
      nextLeast = std::min(nextLeast, cosine(branchedNext.at(original.index), chainNext.at(0)));
      nextTwinLeast = std::min(nextTwinLeast, cosine(twinNext.at(original.index), chainNext.at(0)));
      if (captures) {
        const std::vector<float> chainRestored = paths.restoredLogits(chain, 1021);
        const std::vector<float> branchedRestored = paths.restoredLogits(original, 1020);
        const std::vector<float> twinRestored = paths.restoredLogits(twins.at(original.index), 1022);
        selects(branchedRestored, chainRestored, twinRestored, who + "'s restored row");
        restoredLeast = std::min(restoredLeast, cosine(branchedRestored, chainRestored));
        restoredTwinLeast = std::min(restoredTwinLeast, cosine(twinRestored, chainRestored));
      }
    }
  }
  // A dense target's rows are bounded here, a routed target's by its
  // rounding once its greedy chains measured it (requireNearTies).
  require(routed || furthest.apart <= kNearTieGap,
          furthest.row + " selects another token than its chain's, " + std::to_string(furthest.apart) +
              " from it, past " + std::to_string(kNearTieGap));
  std::cout << "branched_paths_match_chains=PASS widths=" << checkedWidths(BranchedLanes::blockLanes(executor))
            << (captures ? "" : " (no decode captures)")
            << " kv_rows=" << comparedRows << " kv_moved=" << movedRows << " first_layer=" << (gdn.layers ? "gdn" : "attention")
            << " furthest=" << furthest.apart << " twins_furthest=" << twinsFurthest;
  std::cout << " next_least_cosine=" << nextLeast << '/' << nextTwinLeast;
  if (captures) std::cout << " restored_least_cosine=" << restoredLeast << '/' << restoredTwinLeast;
  std::cout << '\n';
  return furthest;
}


// The prompts on which a target with a block index runs its sibling check
// again (requirePathsIgnoreTheirSiblings): 2078 tokens (BranchedLanes::prompt),
// past Qwen3.8-Flash-Next's budget of 512 blocks of 4, each lane on pages of
// its own from page 0, within the decoded index fixture's (kDecodedIndexPages).
constexpr uint32_t kSiblingSparseBoundary = 65 * kv::kPageTokens;

// A path's rows compute what they compute whatever the other rows of their
// lane's tree hold. The same lanes from the same cold starts decode a step
// of the branched-paths check (requireBranchedPathsMatchChains) twice, each
// lane's selections forced down a path through a row's second child: the
// second time every row of each lane's tree off its path holds another token,
// none of the tree's or of the lane's selections
// (RuntimeInstrumentation::replaceTreeTokens). The two agree bit for bit at
// every layer: each path row's logits in the step, the path's slots' K/V of
// every attention layer and KV head, its GDN tape rows of every layer
// (test::pendingGdnRows), the lane's cell and draft window once its
// next cycle folds its path and that cycle's logits, and the capture
// at the boundary, its cell and the logits of a request restored from
// it. A row computes from its path alone: attention masks a row's block off
// its path to exact zeros, a sibling that moves a tile's running maximum
// leaves the row's own rescale at 1.0, GDN and PLE rows read their path's
// rows, and every projection, norm and the LM head computes a row from its
// own inputs at the plans the step's rows fix. On a routed target the expert
// passes run every tile on the staged tile (the oracle's --siblings-only,
// metal/BackendInstrumentation.hpp: stageExpertTiles), where a row's output
// depends on its own row alone; on the column tile it depends on how many
// rows its step routes to its expert. A tree row that attends off its path
// (a mask, the anchor or the trees flag wrong), a GDN or PLE row that
// convolves its packed predecessors, or a QSA row that pools or selects
// blocks off its path reads its siblings' tokens and fails it. A target
// with a block index attends through sparse_attention.metal at every history,
// whose tree mask the page prompts hold, its lists every block. Past the
// index's budget (kSiblingSparseBoundary) two lanes select their blocks
// along their paths (ops::BlockIndexer::addTreeSelect) and attend through
// lists of them, a part's list the union of its rows' blocks: a sibling's
// selection moves a path row's blocks to other steps and splits of the list,
// whose fp32 sums then run in another order (q8_flash_attention_metal_test's
// treeAgainstChains reads the same at 4094 tokens). There the two steps agree
// bit for bit on what precedes the first sparse attention: each path row's
// selection in the first indexer layer, its bitmap of blocks and its row mask
// (metal/BackendInstrumentation.hpp: snapshotAfter, of
// block_indexer_select_tree), a row mask of the row's own path rows alone, and
// the path's slots' K/V of the first attention layer. The logits past them,
// each path row's and the next cycle's, are printed and not bounded: later
// layers' expert routes and block selections flip at near ties on sums in
// another order, and the next cycle's row selected a token 8.51 logits
// below the first step's best on Qwen3.8-Flash-Next Q2_0 (48 GB M5 Pro), so
// the largest gap of a row's best below the other step's best and the least
// cosine are printed. A select that masks a row by another row's path fails
// it there.
void requirePathsIgnoreTheirSiblings(model::Runtime &executor, metal::MetalBackend &backend,
                                     const kv::PageStorage &pages, const model::ModelDescriptor &descriptor,
                                     std::span<const uint32_t> seed, const model::QwenStateStorage &states) {
  const bool sparse = pages.layout().indexDimension != 0;
  const uint32_t width = states.layout().draft.contextWidth;
  uint64_t pathRows = 0, replacedRows = 0, selectedRows = 0;
  float largestGap = 0.0F;
  double rowsLeast = 1.0, nextLeast = 1.0;
  // What a step of the lanes leaves, lane by lane: with `selections`, each
  // path row's bitmap words and row mask of the first indexer layer.
  struct Seen final {
    std::vector<std::vector<uint32_t>> tokens, parents, outputs, selections;
    std::vector<std::vector<float>> rows, next, restored;
    std::vector<std::vector<uint8_t>> kv, gdn, cell, window, captured;
  };
  for (const uint32_t boundary : sparse ? std::vector<uint32_t>{kv::kPageTokens, kSiblingSparseBoundary}
                                        : std::vector<uint32_t>{kv::kPageTokens}) {
    BranchedLanes lanes(executor, descriptor, seed, boundary, "sibling paths");
    const bool selects = boundary != kv::kPageTokens;
    const uint32_t lanePages = (boundary + model::ExecutionLimits::targetVerifyRows) / kv::kPageTokens + 1;
    const uint32_t firstPage = boundary == kv::kPageTokens ? 100 : 0;
    const uint32_t mostLanes = boundary == kv::kPageTokens ? BranchedLanes::blockLanes(executor) : 2;
    for (const uint32_t lanesWide : checkedLanes(mostLanes) | std::views::drop(1)) {
      const std::string label = "sibling paths B" + std::to_string(lanesWide) +
                                (boundary == kv::kPageTokens ? "" : " at " + std::to_string(lanes.promptTokens()) + " tokens");
      require(firstPage + lanePages * lanesWide <= pages.pageCount(), label + ": the KV pool cannot hold the lanes");
      std::vector<BranchedLanes::Path> paths(lanesWide);
      std::vector<std::vector<std::pair<uint32_t, uint32_t>>> replaced(lanesWide);
      // One step of the lanes, their trees' other rows replaced where
      // `replace`, and what it leaves.
      const auto step = [&](bool replace) {
        Seen seen;
        std::vector<BranchedLanes::Lane> run;
        for (uint32_t index = 0; index < lanesWide; ++index) {
          run.push_back(lanes.start(1100 + index, index, index, pageRange(firstPage + lanePages * index, lanePages)));
          if (replace) model::RuntimeInstrumentation::replaceTreeTokens(executor, run.back().id, replaced[index]);
        }
        seen.tokens.resize(lanesWide);
        seen.parents.resize(lanesWide);
        model::RuntimeInstrumentation::captureTargetLogits(executor, true);
        static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
        model::RuntimeInstrumentation::forceStepRows(executor, lanesWide * model::ExecutionLimits::targetVerifyRows);
        if (selects) BackendInstrumentation::snapshotAfter(backend, "block_indexer_select_tree", {3, 4});
        lanes.cycle(run, true, [&](const BranchedLanes::Lane &lane, const ModelMaskRequest &request) {
          seen.tokens[lane.index] = request.simulationTokens;
          seen.parents[lane.index] = request.parents;
          if (!replace) paths[lane.index] = lanes.branch(request, label);
          return paths[lane.index].masks;
        });
        model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
        model::RuntimeInstrumentation::captureTargetLogits(executor, false);
        const std::vector<std::vector<float>> logits = model::RuntimeInstrumentation::takeTargetLogits(executor);
        require(logits.size() == lanesWide, label + ": the step copied no logits of a lane");
        if (selects) {
          // The first indexer layer's bitmaps and row masks of the step's
          // packed rows, the lanes' rows in lane order.
          const std::vector<std::vector<uint8_t>> snapshot = BackendInstrumentation::takeSnapshot(backend);
          require(snapshot.size() == 2, label + ": the step selected no blocks: its lanes did not attend sparsely");
          const auto *bitmaps = reinterpret_cast<const uint32_t *>(snapshot[0].data());
          const auto *rowMasks = reinterpret_cast<const uint32_t *>(snapshot[1].data());
          const uint64_t stepRows = snapshot[1].size() / sizeof(uint32_t), words = snapshot[0].size() / 4 / stepRows;
          uint64_t first = 0;
          for (uint32_t lane = 0; lane < lanesWide; ++lane) {
            const BranchedLanes::Path &path = paths[lane];
            std::vector<uint32_t> selected;
            for (uint32_t depth = 0; depth < path.rows.size(); ++depth) {
              const uint64_t row = first + path.rows[depth];
              require(row < stepRows, label + ": a path row past the step's selections");
              // A row mask names rows of the row's own path, its rows up to
              // its depth.
              require((rowMasks[row] & ~(path.mask & ((2U << path.rows[depth]) - 1U))) == 0,
                      label + ": lane " + std::to_string(lane) + "'s path row " + std::to_string(path.rows[depth]) +
                          " attends rows off its path: row mask " + std::to_string(rowMasks[row]));
              selected.insert(selected.end(), bitmaps + row * words, bitmaps + (row + 1) * words);
              selected.push_back(rowMasks[row]);
            }
            seen.selections.push_back(std::move(selected));
            first += seen.tokens[lane].size();
          }
        }
        for (const BranchedLanes::Lane &lane : run) {
          const BranchedLanes::Path &path = paths[lane.index];
          const uint32_t retained = model::RuntimeInstrumentation::lastRetainedRows(executor, lane.index);
          require(retained == path.mask && retained != test::chainPath(std::popcount(retained)),
                  label + ": lane " + std::to_string(lane.index) + " retained rows " + std::to_string(retained) +
                      ", not its forced path's " + std::to_string(path.mask));
          require(lane.position >= boundary && (lane.capture || !lanes.captures()),
                  label + ": lane " + std::to_string(lane.index) + " ended at " + std::to_string(lane.position) +
                      " short of the boundary at " + std::to_string(boundary) + " or of its capture there");
          const uint64_t vocabulary = logits[lane.index].size() / seen.tokens[lane.index].size();
          std::vector<float> rows;
          std::vector<uint8_t> kv;
          for (uint32_t depth = 0; depth < path.rows.size(); ++depth) {
            const auto row = logits[lane.index].begin() + static_cast<std::ptrdiff_t>(path.rows[depth] * vocabulary);
            rows.insert(rows.end(), row, row + static_cast<std::ptrdiff_t>(vocabulary));
            const std::vector<uint8_t> slot = slotBytes(pages, lane.pages, lanes.promptTokens() + depth);
            kv.insert(kv.end(), slot.begin(), slot.end());
          }
          seen.rows.push_back(std::move(rows));
          seen.kv.push_back(std::move(kv));
          seen.gdn.push_back(pendingGdnRows(states, lane.index));
          seen.outputs.push_back(lane.tokens);
        }
        seen.next = lanes.nextLogits(run);
        for (const BranchedLanes::Lane &lane : run) {
          seen.cell.push_back(bytesOf(states.current(lane.index).stateBase));
          seen.window.push_back(windowRows(bytesOf(states.window(lane.index)), width, lane.position));
          executor.end(lane.id);
        }
        if (lanes.captures())
          for (const BranchedLanes::Lane &lane : run) {
            seen.restored.push_back(lanes.restoredLogits(lane, 1120 + lane.index));
            if (!states.layout().target.layers) continue;
            std::vector<uint32_t> through = lanes.prompt(lane.index);
            through.insert(through.end(), lane.tokens.begin(),
                           lane.tokens.begin() + (boundary + 1 - lanes.promptTokens()));
            seen.captured.push_back(
                restoredBytes(executor, states, 1130 + lane.index, 0, through, boundary, lane.capture).cell);
          }
        return seen;
      };
      const Seen original = step(false);
      // Every row off a lane's path takes a token of the seed that is no
      // stop token and none of the lane's tree or selections, each its own.
      for (uint32_t lane = 0; lane < lanesWide; ++lane) {
        std::vector<uint32_t> taken = original.tokens[lane];
        taken.insert(taken.end(), original.outputs[lane].begin(), original.outputs[lane].end());
        auto candidate = seed.begin();
        for (uint32_t row = 1; row < original.tokens[lane].size(); ++row) {
          if ((paths[lane].mask >> row) & 1U) continue;
          candidate = std::find_if(candidate, seed.end(), [&](uint32_t token) {
            return !lanes.stops().contains(token) && std::ranges::find(taken, token) == taken.end();
          });
          require(candidate != seed.end(), label + ": the seed holds too few tokens to replace a tree's other rows");
          replaced[lane].push_back({row, *candidate});
          taken.push_back(*candidate);
        }
        pathRows += paths[lane].rows.size();
        replacedRows += replaced[lane].size();
      }
      const Seen siblings = step(true);
      for (uint32_t lane = 0; lane < lanesWide; ++lane) {
        const std::string who = label + ": lane " + std::to_string(lane);
        std::vector<uint32_t> tree = original.tokens[lane];
        for (const auto &[row, token] : replaced[lane]) tree[row] = token;
        require(siblings.tokens[lane] == tree && siblings.parents[lane] == original.parents[lane],
                who + "'s tree with its other rows replaced is not the first step's with them replaced");
        const auto same = [&](const auto &seenOf, const char *what) {
          require(seenOf(siblings) == seenOf(original),
                  who + "'s " + what + " differ with the other rows of its tree replaced: its path reads its siblings");
        };
        if (selects) {
          same([&](const Seen &seen) { return seen.selections[lane]; }, "path rows' first block selections");
          // The first attention layer's K/V of each path slot.
          same([&](const Seen &seen) {
            const size_t slot = seen.kv[lane].size() / paths[lane].rows.size();
            const size_t layer = slot / pages.layout().attentionLayers;
            std::vector<uint8_t> first;
            for (size_t at = 0; at < seen.kv[lane].size(); at += slot)
              first.insert(first.end(), seen.kv[lane].begin() + static_cast<std::ptrdiff_t>(at),
                           seen.kv[lane].begin() + static_cast<std::ptrdiff_t>(at + layer));
            return first;
          }, "path slots' K/V of the first attention layer");
          // The largest gap of each of `rows` logits rows' best below the
          // first step's best, and the rows' cosine to the first step's.
          const auto rounding = [&](std::span<const float> got, std::span<const float> want, size_t rows,
                                    const std::string &what) {
            require(got.size() == want.size() && rows && want.size() % rows == 0, who + "'s " + what + " of two shapes");
            const size_t vocabulary = want.size() / rows;
            for (size_t at = 0; at < want.size(); at += vocabulary)
              largestGap = std::max(largestGap, gapBelowBest(want.subspan(at, vocabulary),
                                                             bestAdmitted(got.subspan(at, vocabulary), lanes.stops()),
                                                             lanes.stops()));
            SimilarityAccumulator accumulator;
            for (size_t index = 0; index < want.size(); ++index) accumulator.add(got[index], want[index]);
            return accumulator.result().cosine;
          };
          rowsLeast = std::min(rowsLeast, rounding(siblings.rows[lane], original.rows[lane], paths[lane].rows.size(),
                                                   "path rows' logits"));
          if (siblings.outputs[lane] == original.outputs[lane])
            nextLeast = std::min(nextLeast, rounding(siblings.next[lane], original.next[lane], 1, "next cycle's logits"));
          else
            require(std::equal(original.outputs[lane].begin(), original.outputs[lane].end() - 1,
                               siblings.outputs[lane].begin()),
                    who + " selected other tokens on its forced path with its other rows replaced");
          selectedRows += paths[lane].rows.size();
          continue;
        }
        same([&](const Seen &seen) { return seen.rows[lane]; }, "path rows' logits in the step");
        same([&](const Seen &seen) { return seen.kv[lane]; }, "path slots' K/V");
        same([&](const Seen &seen) { return seen.gdn[lane]; }, "path's GDN tape rows");
        same([&](const Seen &seen) { return seen.outputs[lane]; }, "selections");
        same([&](const Seen &seen) { return seen.next[lane]; }, "next cycle's logits");
        same([&](const Seen &seen) { return seen.cell[lane]; }, "state cell after its next cycle");
        same([&](const Seen &seen) { return seen.window[lane]; }, "draft window after its next cycle");
        if (lanes.captures()) {
          same([&](const Seen &seen) { return seen.restored[lane]; }, "restored request's logits");
          if (!original.captured.empty()) same([&](const Seen &seen) { return seen.captured[lane]; }, "capture's cell");
        }
      }
    }
  }
  std::cout << "paths_ignore_siblings=PASS widths=" << checkedWidths(BranchedLanes::blockLanes(executor))
            << (executor.capturesInDecode() ? "" : " (no decode captures)") << " path_rows=" << pathRows
            << " replaced_rows=" << replacedRows;
  if (sparse)
    std::cout << " sparse_widths=2 selected_rows=" << selectedRows << " largest_gap=" << largestGap
              << " rows_least_cosine=" << rowsLeast << " next_least_cosine=" << nextLeast;
  std::cout << '\n';
}

// A step whose lanes take different rows at the lane cap of 16 computes each
// lane's rows as the same step of its lanes in the reverse order does, and
// as a step of that lane alone does. Four greedy lanes of their own prompts
// are teacher-forced: a thinking budget of no tokens whose end is the lane's
// continuation, as many words of the model's thinking end as its output
// budget, makes each row select the next forced token and replaces the
// draft's proposals with them, so a lane's rows are its forced chain, and it
// retains every one. With budgets of 16, 5, 9 and 12 tokens a step of their
// 42 rows, at the cap of 16, gives each lane its budget's rows; then the
// lanes run again in the reverse order, each at another place among the
// step's rows and in another state lane, and each alone in a step of its
// rows. Each row's raw logits in the reversed step are the step's in order
// (a cosine of 1 within 1e-6: the same rows, routed alike); alone, within
// `aloneBound` (cosine), which takes the rounding of a step of other rows,
// of its projections' tiles. A routed (sparse MoE) target has no such bound:
// a lane alone fills its experts' tiles with its rows alone, whose tile kinds
// sum a row in other orders (moe_expert_slab.h), and expert routes at near
// ties multiply that rounding, so its lanes alone sit 0.953 to 0.998 from
// their rows in the step (least cosine of 8 prompts a cell, 48 GB M5 Pro,
// 11-19: Qwen3.8-Flash-Next MLX 4-bit 0.9533-0.9916, Q2_0 GGUF 0.9788-0.9966,
// Qwen3.6-35B-A3B MLX 0.9951-0.9983), by the prompt; the first layer's values
// differ by 1.2e-3 to 3.2e-3 relative, rounding alone. The check prints
// them, and the largest gap of a lane alone's best token below the step's
// best, in logits. A routed target's lanes are held apart exactly elsewhere:
// by the reversed step here, by gguf-moe's lanes (each lane's row of the MoE
// block bitwise the all-rows step's where its routes run the same tile
// kinds) and by the dense targets' lanes alone, which share every other
// operator and the lanes' wiring. Nothing holds a dependence of a lane's rows
// on the set of the other lanes' rows that is symmetric (the reversed step
// leaves it alike), lies outside the MoE block and arises on routed targets
// alone. The step is one command in two
// parts, its draft's and its target's (Runtime::decodeAsync), which gives
// every row the bits the command built whole and then submitted gives, in
// one command buffer more.
void requireMixedStepMatchesLanesAlone(model::Runtime &executor, metal::MetalBackend &backend,
                                       std::span<const uint32_t> seed, uint32_t vocabulary,
                                       std::optional<double> aloneBound, bool mixedKv) {
  constexpr std::array<uint32_t, 4> kRows{16, 5, 9, 12}, kFirstForced{0, 3, 4, 1};
  constexpr uint32_t kStepRows = 16 + 5 + 9 + 12;
  // The thinking end's words, before the token that closes thinking. A
  // lane's own end is the words of its rows, the last of which ends its
  // thinking and so appears in it once: the third lane's words start at the
  // fifth, as from the sixth its ninth word would repeat its fifth.
  const std::vector<uint32_t> &words = targetTokens->thinkingEnds[1];
  struct Lane final {
    EngineRequest request;
    std::vector<uint32_t> forced;
    std::vector<uint32_t> pages;
  };
  std::array<Lane, kRows.size()> lanes;
  for (uint32_t index = 0; index < lanes.size(); ++index) {
    Lane &lane = lanes[index];
    std::vector<uint32_t> prompt(40 + 9 * index);
    for (uint32_t at = 0; at < prompt.size(); ++at) prompt[at] = seed[(at + 7 * index) % seed.size()];
    require(kFirstForced[index] + kRows[index] < words.size(), "mixed step: the thinking end is too short");
    lane.forced.assign(words.begin() + kFirstForced[index], words.begin() + kFirstForced[index] + kRows[index]);
    lane.request = makeRequest(0, std::move(prompt), kRows[index]);
    lane.request.thinkingBudget = ThinkingBudget{0, lane.forced, targetTokens->thinkEnd};
    require(!lane.request.thinkingBudget->unusable(), "mixed step: a lane's thinking end ends it before its last word");
    lane.pages = pageRange(100 + 4 * index, 4);
  }
  // `order`'s lanes in one step of `rows` rows, each request an id of its
  // own from `firstId`: their raw logits by lane, each its rows' in order,
  // and the command buffers the step's command took.
  uint64_t commandBuffers = 0;
  const auto decode = [&](std::span<const uint32_t> order, uint64_t firstId, uint32_t rows) {
    BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> items;
    for (uint32_t index = 0; index < order.size(); ++index) {
      Lane &lane = lanes[order[index]];
      lane.request.id = firstId + index;
      beginCold(executor, lane.request, index);
      requireOpen(prefillChunk(executor, lane.request.id, 0, lane.request.prompt, lane.pages), "mixed step");
      plan.items.push_back({lane.request.id, 0});
      items.push_back(withRevision({lane.request.id, lane.request.prompt.size(), 0, lane.pages}));
    }
    model::RuntimeInstrumentation::forceStepRows(executor, rows);
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
    const std::vector<ModelStepResult> results = executor.decode(plan, items);
    commandBuffers = BackendInstrumentation::lastCommandBuffers(backend);
    model::RuntimeInstrumentation::captureTargetLogits(executor, false);
    model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
    require(results.size() == order.size(), "mixed step: a step lost a lane");
    for (uint32_t index = 0; index < order.size(); ++index) {
      const Lane &lane = lanes[order[index]];
      const uint32_t verified = model::RuntimeInstrumentation::lastVerifyRows(executor, index);
      require(results[index].failure.empty() && results[index].outputTokens == lane.forced &&
                  verified == lane.forced.size(),
              "mixed step: lane " + std::to_string(index) + " of a step of " + std::to_string(rows) +
                  " rows verified " + std::to_string(verified) + " rows and retained " +
                  std::to_string(results[index].outputTokens.size()) + " tokens, not its " +
                  std::to_string(lane.forced.size()) + " forced ones");
      executor.end(lane.request.id);
    }
    std::vector<std::vector<float>> logits = model::RuntimeInstrumentation::takeTargetLogits(executor);
    require(logits.size() == order.size(), "mixed step: a step copied no logits");
    std::vector<std::vector<float>> byLane(lanes.size());
    for (uint32_t index = 0; index < order.size(); ++index) {
      require(logits[index].size() == uint64_t{kRows[order[index]]} * vocabulary,
              "mixed step: a lane's logits are not its rows'");
      byLane[order[index]] = std::move(logits[index]);
    }
    return byLane;
  };
  constexpr std::array<uint32_t, 4> kInOrder{0, 1, 2, 3}, kReversed{3, 2, 1, 0};
  const std::vector<std::vector<float>> mixed = decode(kInOrder, 1100, kStepRows);
  const uint64_t partsBuffers = commandBuffers;
  BackendInstrumentation::submitPartsWhole(backend, true);
  const std::vector<std::vector<float>> whole = decode(kInOrder, 1130, kStepRows);
  BackendInstrumentation::submitPartsWhole(backend, false);
  require(whole == mixed && partsBuffers == commandBuffers + 1,
          "mixed step: the step in two parts, of " + std::to_string(partsBuffers) +
              " command buffers, does not give the bits of its command submitted whole, of " +
              std::to_string(commandBuffers));
  const std::vector<std::vector<float>> reversed = decode(kReversed, 1110, kStepRows);
  // Keep the projection tiles fixed while changing every other lane's prompt.
  // Mixed-format pages must leave the untouched lane identical, bit for bit.
  if (mixedKv) {
    const auto sameBits = [](const std::vector<float> &a, const std::vector<float> &b) {
      return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    for (uint32_t fixed : kInOrder) {
      require(sameBits(mixed[fixed], reversed[fixed]), "mixed step: reordering changed a lane's logits");
      const auto changeOthers = [&] {
        for (uint32_t index : kInOrder)
          if (index != fixed) std::ranges::reverse(lanes[index].request.prompt);
      };
      changeOthers();
      const auto changed = decode(kInOrder, 1140 + 4 * fixed, kStepRows);
      changeOthers();
      for (uint32_t index : kInOrder)
        require(sameBits(mixed[index], changed[index]) == (index == fixed),
                "mixed step: changing other prompts did not isolate lane " + std::to_string(fixed));
    }
  }
  double reversedLeast = 1.0, aloneLeast = 1.0, largestKl = 0.0;
  uint32_t below = 0;
  float gap = 0.0F;
  std::string byLane;
  for (uint32_t index = 0; index < lanes.size(); ++index) {
    const std::array<uint32_t, 1> alone{index};
    const std::vector<float> aloneLogits = decode(alone, 1120 + index, kRows[index])[index];
    double least = 1.0;
    for (uint64_t row = 0; row < kRows[index]; ++row) {
      const auto stepRow = std::span(mixed[index]).subspan(row * vocabulary, vocabulary);
      const auto reversedRow = std::span(reversed[index]).subspan(row * vocabulary, vocabulary);
      const auto aloneRow = std::span(aloneLogits).subspan(row * vocabulary, vocabulary);
      SimilarityAccumulator reordered, isolated;
      for (uint32_t at = 0; at < vocabulary; ++at) {
        reordered.add(stepRow[at], reversedRow[at]);
        isolated.add(stepRow[at], aloneRow[at]);
      }
      const double cosine = isolated.result().cosine;
      reversedLeast = std::min(reversedLeast, reordered.result().cosine);
      least = std::min(least, cosine);
      // How far the row alone's best token lies below the step's best.
      const auto best = std::ranges::max_element(stepRow), aloneBest = std::ranges::max_element(aloneRow);
      gap = std::max(gap, *best - stepRow[static_cast<size_t>(aloneBest - aloneRow.begin())]);
      if (mixedKv) {
        gap = std::max(gap, *aloneBest - aloneRow[static_cast<size_t>(best - stepRow.begin())]);
        const double kl = logitDivergence(aloneRow, stepRow);
        require(std::isfinite(kl) && std::isfinite(cosine), "mixed step: nonfinite logits");
        largestKl = std::max(largestKl, kl);
        below += cosine < 0.999;
      }
    }
    aloneLeast = std::min(aloneLeast, least);
    byLane += (index ? "," : "") + std::to_string(least);
  }
  std::cout << "mixed_step rows=16,5,9,12 command_buffers=" << partsBuffers << " reversed_least_cosine="
            << reversedLeast << " alone_least_cosine=" << byLane << " alone_largest_gap=" << gap
            << " alone_bound=" << (aloneBound ? std::to_string(*aloneBound) : "none (routed)") << '\n';
  require(reversedLeast > 1.0 - 1e-6,
          "mixed step: a lane's logits are at cosine " + std::to_string(reversedLeast) +
              " of its in the step of its lanes reversed");
  if (mixedKv) {
    // Different projection tiles can round across a Q4 code midpoint. M5 Pro
    // reached 0.99835 cosine and 0.019 KL, reproduced bit for bit with Q4
    // round trips in BF16 pages. Allow about twice each drift and a switch
    // only at odds within exp(0.25) of the winner in either direction.
    std::cout << "mixed_step isolated_lanes=4 rows_below_0.999=" << below << " largest_kl=" << largestKl << '\n';
    require(largestKl <= 0.04 && gap <= 0.25F, "mixed step: a lane left its standalone distribution");
  }
  require(!aloneBound || aloneLeast > *aloneBound,
          "mixed step: a lane's logits are at cosine " + std::to_string(aloneLeast) + " of its alone");
  std::cout << "mixed_step_matches_lanes_alone=PASS\n";
}

// A step whose lanes' trees hold fewer rows than it leaves its rows past
// theirs to no lane, which no kernel reads: three sampled lanes at a low
// temperature, whose draft rows each draw one child (the others' weights
// underflow), and output budgets of 6 tokens, which hold a tree to 6 rows
// under --verify-rows auto (under all a tree is a draft's block whatever the
// output left), in a forced step of 8 rows a lane; and steps at a floor
// (VerifyRowsParams), whose lanes hold their trees' rows estimated at least
// the floor and leave the others to no lane: of greedy lanes with output
// budgets of 12 tokens, whose trees fill a draft's block with rows of four
// children each (children's estimates sum to at most their parent's, so no
// floor passes a whole tree), at floors of 0.1, 0.25, 0.5 and 0.75, one at
// least of which leaves out some of the trees' rows past their anchors and
// not all, and at a floor over every estimate, which leaves each lane its
// anchor alone.
// No kernel reads the rows of no lane, bit for bit: each step runs twice from
// the same states, once after a step of every lane's whole tree from the
// lanes' prompts and once after one from other prompts, which leave other
// contents in the step's packed rows past the lanes' and in the lanes' K/V
// slots past their rows; each lane holds the same rows and its rows' raw
// logits are the same both times. The two steps before differ in every row
// they hold, or the second run would prove nothing. A step of exactly the
// lanes' rows rounds differently, as its projections' tiles hold other rows
// (Qwen3.8-27B MLX 4-bit's logits at a cosine of 0.998346 on the 20-core M5
// Pro), so its logits are not compared; it checks the rows alone: each lane
// holds the rows its tree grew, as a step of exactly the lanes' rows lays
// them out from the same states, and commits a well formed cycle.
void requireRowsOfNoLane(model::Runtime &executor, std::span<const uint32_t> seed) {
  constexpr uint32_t kLanes = 3, kOutput = 6, kGreedyOutput = 12, kStepRows = 8 * kLanes;
  struct Lane final {
    EngineRequest request;
    // The lane's prompt, and the other prompt of the step before a run.
    std::array<std::vector<uint32_t>, 2> prompts;
    std::vector<uint32_t> pages;
  };
  std::array<Lane, kLanes> lanes;
  for (uint32_t index = 0; index < kLanes; ++index) {
    Lane &lane = lanes[index];
    for (uint32_t set = 0; set < 2; ++set) {
      lane.prompts[set].resize(36 + 11 * index);
      for (uint32_t at = 0; at < lane.prompts[set].size(); ++at)
        lane.prompts[set][at] = seed[(at + 5 * index + 17 * set) % seed.size()];
    }
    lane.request = makeRequest(0, lane.prompts[0], kOutput);
    lane.request.flags = RequestIgnoreEndOfSequence;
    lane.request.sampling = {.temperature = 0.05F, .topP = 1.0F, .topK = 0, .seed = 5303 + index};
    lane.pages = pageRange(100 + 4 * index, 4);
  }
  // The lanes in one forced step of `rows` rows at `floor`, each request an
  // id of its own from `firstId`, sampled as above or `greedy` with the
  // longer budget, from prompts `set`: each lane's rows and their raw logits.
  struct Step final {
    std::array<uint32_t, kLanes> rows{};
    std::vector<std::vector<float>> logits;
  };
  const auto decode = [&](uint64_t firstId, uint32_t rows, float floor = 0.0F, bool greedy = false,
                          uint32_t set = 0) {
    BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> items;
    const uint32_t budget = greedy ? kGreedyOutput : kOutput;
    for (uint32_t index = 0; index < kLanes; ++index) {
      Lane &lane = lanes[index];
      lane.request.id = firstId + index;
      lane.request.prompt = lane.prompts[set];
      lane.request.maxNewTokens = budget;
      lane.request.sampling.temperature = greedy ? 0.0F : 0.05F;
      beginCold(executor, lane.request, index);
      requireOpen(prefillChunk(executor, lane.request.id, 0, lane.request.prompt, lane.pages), "rows of no lane");
      plan.items.push_back({lane.request.id, 0});
      items.push_back(withRevision({lane.request.id, lane.request.prompt.size(), 0, lane.pages}));
    }
    model::RuntimeInstrumentation::forceStepRows(executor, rows, floor);
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
    const std::vector<ModelStepResult> results = executor.decode(plan, items);
    model::RuntimeInstrumentation::captureTargetLogits(executor, false);
    model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
    require(results.size() == kLanes, "rows of no lane: a step lost a lane");
    // The most rows a lane's tree holds: its output budget's where that
    // sizes it, else a draft's block.
    const uint32_t most = executor.telemetry().verifyBudget ? budget : model::StepCosts::kNarrowCap;
    Step step;
    for (uint32_t index = 0; index < kLanes; ++index) {
      const ModelStepResult &result = results[index];
      step.rows[index] = model::RuntimeInstrumentation::lastVerifyRows(executor, index);
      require(result.failure.empty() && !result.outputTokens.empty() && result.outputTokens.size() <= budget &&
                  step.rows[index] <= most,
              "rows of no lane: lane " + std::to_string(index) + " of a step of " + std::to_string(rows) +
                  " rows held " + std::to_string(step.rows[index]) + " and committed " +
                  std::to_string(result.outputTokens.size()) + " tokens");
      executor.end(lanes[index].request.id);
    }
    step.logits = model::RuntimeInstrumentation::takeTargetLogits(executor);
    require(step.logits.size() == kLanes, "rows of no lane: a step copied no logits");
    return step;
  };
  // The steps before a run: every lane's whole tree, from either set of
  // prompts; they differ in every row they hold.
  const auto before = [&](uint32_t set) { return decode(1290, kStepRows, 0.0F, true, set); };
  {
    const Step first = before(0), second = before(1);
    for (uint32_t index = 0; index < kLanes; ++index)
      for (uint32_t row = 0; row < std::min(first.rows[index], second.rows[index]); ++row)
        require(!std::equal(first.logits[index].begin() + uint64_t{row} * (first.logits[index].size() / first.rows[index]),
                            first.logits[index].begin() + uint64_t{row + 1} * (first.logits[index].size() / first.rows[index]),
                            second.logits[index].begin() + uint64_t{row} * (second.logits[index].size() / second.rows[index])),
                "rows of no lane: the steps before the runs left lane " + std::to_string(index) + "'s row " +
                    std::to_string(row) + " alike, so the runs would see the same rows of no lane");
  }
  // A step run after either step before: the same rows and logits both times.
  const auto twice = [&](uint64_t firstId, uint32_t rows, float floor, bool greedy, const std::string &label) {
    static_cast<void>(before(0));
    const Step first = decode(firstId, rows, floor, greedy);
    static_cast<void>(before(1));
    const Step second = decode(firstId, rows, floor, greedy);
    require(first.rows == second.rows, "rows of no lane: " + label + ": a lane held other rows after other contents "
                                       "of the rows of no lane");
    for (uint32_t index = 0; index < kLanes; ++index)
      require(first.logits[index] == second.logits[index],
              "rows of no lane: " + label + ": lane " + std::to_string(index) +
                  "'s logits changed with the contents of the rows of no lane");
    return first;
  };
  // Each lane holds in `step` the rows it holds in a step of exactly them.
  const auto sameRows = [&](const Step &step, const Step &exact, const std::string &label) {
    require(exact.rows == step.rows, "rows of no lane: " + label + ": a lane held other rows in a step of its rows");
  };
  const Step wide = twice(1200, kStepRows, 0.0F, false, "the sampled step");
  const uint32_t held = std::accumulate(wide.rows.begin(), wide.rows.end(), 0U);
  sameRows(wide, decode(1210, held), "the sampled step");
  std::cout << "rows_of_no_lane held=" << held << " of " << kStepRows << " logits_equal=1\n";
  const Step full = decode(1220, kStepRows, 0.0F, true);
  const uint32_t filled = std::accumulate(full.rows.begin(), full.rows.end(), 0U);
  std::string floors;
  bool some = false;
  uint64_t firstId = 1230;
  for (const float floor : {0.1F, 0.25F, 0.5F, 0.75F, 1.5F}) {
    const std::string label = "at a floor of " + std::to_string(floor);
    const Step floored = twice(firstId, kStepRows, floor, true, label);
    const uint32_t taken = std::accumulate(floored.rows.begin(), floored.rows.end(), 0U);
    for (uint32_t index = 0; index < kLanes; ++index)
      require(floored.rows[index] <= full.rows[index], "rows of no lane: a floor gave a lane rows");
    sameRows(floored, decode(firstId + 10, taken, 0.0F, true), label);
    floors += (floors.empty() ? "" : ",") + std::to_string(taken);
    some = some || (taken > kLanes && taken < filled);
    require(floor < 1.0F || taken == kLanes, "rows of no lane: a floor over every estimate left the lanes " +
                                                 std::to_string(taken) + " rows, not their anchors alone");
    firstId += 20;
  }
  std::cout << "rows_of_no_lane floors=0.1,0.25,0.5,0.75,1.5 held=" << floors << " of " << filled
            << " logits_equal=1\n";
  require(some, "rows of no lane: no floor of 0.1 to 0.75 left out some of the trees' " + std::to_string(filled) +
                    " rows past their anchors and not all (the lanes held " + floors + ")");
  std::cout << "rows_of_no_lane=PASS\n";
}

// What requireArgmaxChain compared: the tokens, those the one-row decode
// ranked first, the furthest the lanes' row of another lay from the one-row
// row (`lanes`), and the target's rounding of the same rows (`rounding`,
// roundingOf): the furthest the tokens decoded 4, 8 and 16 rows a cycle lay
// from the one-row rows.
struct ArgmaxChain final {
  uint32_t tokens = 0;
  uint32_t first = 0;
  Furthest lanes;
  Furthest rounding;
};

// A greedy lane's `tokens`, which it emitted after `request`'s prompt, are
// the target's argmax chain within the rounding of its paths. Each is the
// first of the lanes' row that selected it, whose leading logits `own` holds
// by the token's index. The request again, in state lane `stateLane` on
// `pages`, decodes one row a cycle (a forced step of one row: the target's
// own decode, which verifies its anchor alone and so takes none of the
// draft's trees, the step costs' rows and lane caps, the layout's packing or
// the acceptance's walk), teacher-forced along the tokens by a thinking
// budget of no tokens whose end they are (an end's rows select it whatever
// their logits); where the raw logits of the row that selects the token
// there (RuntimeInstrumentation::captureTargetLogits) rank another first,
// how far the lanes' row lies from them (apart) is the chain's, which the
// caller bounds (requireNearTies). The end closes with a token the lane did
// not emit, the only one that ends its thinking (ThinkingBudget::unusable),
// so that the tokens may hold </think> anywhere; the decode ends before the
// close. A routed target (`routed`) then decodes the tokens three times
// more, 4, 8 and 16 rows a cycle, forced steps teacher-forced as the one-row
// decode is, each cycle verifying and retaining its rows whole: how far each
// of their rows lies from the one-row row is its rounding of the chain's
// rows.
ArgmaxChain requireArgmaxChain(model::Runtime &executor, const ops::StopTokens &stops, EngineRequest request,
                               uint32_t stateLane, const std::vector<uint32_t> &pages,
                               std::span<const uint32_t> checked, std::span<const LeadingLogits> own, bool routed) {
  require(!checked.empty() && own.size() >= checked.size(),
          "a greedy lane emitted no token to check, or the rows that selected its tokens were not all kept");
  uint32_t close = 0;
  while (std::ranges::find(checked, close) != checked.end() || stops.contains(close)) ++close;
  std::vector<uint32_t> end(checked.begin(), checked.end());
  end.push_back(close);
  request.thinkingBudget = ThinkingBudget{0, end, close};
  ArgmaxChain chain;
  // The one-row rows' leading logits, by the index of the token each selects.
  std::vector<LeadingLogits> oneRow;
  // Row `at`'s logits, which selected checked[at].
  const auto check = [&](uint32_t at, std::optional<uint32_t> selected) {
    const std::vector<std::vector<float>> rows = model::RuntimeInstrumentation::takeTargetLogits(executor);
    require(rows.size() == 1 && !rows.front().empty() && selected == checked[at],
            "the target's direct decode did not select the greedy lane's token " + std::to_string(at) +
                " as its thinking end forced it");
    const std::span<const float> logits(rows.front());
    const uint32_t token = checked[at];
    const std::string name = "lane " + std::to_string(stateLane) + "'s token " + std::to_string(at) + " (" +
                             std::to_string(token) + ")";
    require(!stops.contains(token) && !test::unselectableLogit(logits[token]),
            "a greedy " + name + " is a stop token or one no lane may select");
    require(own[at].of(token) == own[at].best.front().second,
            "a greedy " + name + " is not the first of the lanes' row that selected it: " +
                apartText(own[at], logits, stops));
    ++chain.tokens;
    const bool first = gapBelowBest(logits, token, stops) <= 0.0F;
    chain.first += first;
    if (const float distance = first ? 0.0F : apart(own[at], logits, stops); distance > chain.lanes.apart)
      chain.lanes = {distance, name + ": " + apartText(own[at], logits, stops)};
    if (routed)
      oneRow.emplace_back(logits, stops);
  };
  model::RuntimeInstrumentation::captureTargetLogits(executor, true);
  model::RuntimeInstrumentation::forceStepRows(executor, 1);
  beginCold(executor, request, stateLane);
  const ModelStepResult prefilled = prefillChunk(executor, request.id, 0, request.prompt, pages);
  require(prefilled.failure.empty() && prefilled.outputTokens.empty(),
          "the target's direct decode of a greedy lane's prompt failed or emitted its first token");
  check(0, prefilled.firstToken);
  for (uint32_t at = 1; at < checked.size(); ++at) {
    const ModelStepResult decoded = decodeOne(executor, request.id, request.prompt.size() + at - 1, pages);
    require(decoded.failure.empty() && decoded.outputTokens == std::vector<uint32_t>{checked[at - 1]},
            "the target's direct decode did not emit the greedy lane's token " + std::to_string(at - 1));
    check(at, model::RuntimeInstrumentation::pendingToken(executor, request.id));
  }
  executor.end(request.id);
  // The tokens again `rows` rows a cycle: a cycle's row r selects the token
  // r + 1 past the cycle's first.
  constexpr std::array<uint32_t, 3> kCycleRows{4, 8, 16};
  for (const uint32_t rows : std::span(kCycleRows).first(routed ? kCycleRows.size() : 0)) {
    model::RuntimeInstrumentation::forceStepRows(executor, rows);
    beginCold(executor, request, stateLane);
    const ModelStepResult cold = prefillChunk(executor, request.id, 0, request.prompt, pages);
    static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
    require(cold.failure.empty() && cold.outputTokens.empty(),
            "a prefill of a greedy lane's prompt failed or emitted its first token");
    for (size_t emitted = 0; emitted + 1 < checked.size();) {
      const ModelStepResult decoded = decodeOne(executor, request.id, request.prompt.size() + emitted, pages);
      const std::vector<std::vector<float>> logits = model::RuntimeInstrumentation::takeTargetLogits(executor);
      const size_t verified = model::RuntimeInstrumentation::lastVerifyRows(executor, 0);
      // The cycle's rows that select the lane's tokens, and its tokens that
      // are the lane's.
      const size_t selecting = std::min(verified, checked.size() - 1 - emitted);
      const size_t forced = std::min(decoded.outputTokens.size(), checked.size() - emitted);
      require(decoded.failure.empty() && logits.size() == 1 && verified != 0 &&
                  (selecting < verified || (verified == rows && decoded.outputTokens.size() == rows)) &&
                  forced != 0 &&
                  std::ranges::equal(std::span(decoded.outputTokens).first(forced), checked.subspan(emitted, forced)),
              "a decode of a greedy lane's tokens " + std::to_string(rows) +
                  " rows a cycle did not verify and retain them as its thinking end forced it");
      const std::span<const float> step(logits.front());
      const size_t vocabulary = step.size() / verified;
      for (size_t row = 0; row < selecting; ++row) {
        const LeadingLogits &kept = oneRow[emitted + row + 1];
        const std::span<const float> again = step.subspan(row * vocabulary, vocabulary);
        const float distance = roundingOf(kept, again, stops);
        const std::string name = "lane " + std::to_string(stateLane) + "'s token " + std::to_string(emitted + row + 1) +
                                 ", one row a cycle and " + std::to_string(rows);
        // A measure of no bound would bound nothing.
        require(std::isfinite(distance), "the target's decodes of " + name +
                                             " lie apart past the row's leading logits: " +
                                             apartText(kept, again, stops));
        if (distance > chain.rounding.apart)
          chain.rounding = {distance, name + ": " + apartText(kept, again, stops)};
      }
      emitted += decoded.outputTokens.size();
    }
    executor.end(request.id);
  }
  model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
  model::RuntimeInstrumentation::captureTargetLogits(executor, false);
  return chain;
}

// A greedy chain's tokens are the one-row path's within the target's
// rounding: where the one-row row ranks another token first, the lanes' row
// that selected the lane's lies no further from it than roundingBound, which
// for a routed target follows how far its own decodes of the tokens, 4, 8
// and 16 rows a cycle, lie from the one-row rows (ArgmaxChain). The same
// bound holds a routed target's branched lanes' furthest row to its chain's
// (`branched`, requireBranchedPathsMatchChains). A routed target's paths
// agree to rounding until the experts' router takes another of its top 8 at
// a margin of 1e-5 to 4e-4, where its scores' rounding reaches 0.003-0.018,
// and the change carries on through the later layers: Qwen4-35B-A3B's routes
// change about twice as often as Qwen3.6-35B-A3B's and move a row about five
// times as far (a 36 GB M5 Max, 12-05). On Qwen4-35B-A3B MLX 4-bit, the
// lanes' verify row selected lane 0's token 41 (318, the row at position
// 104) 5.17 below the best of the one-row row (18, at 19.69); a prefill of
// the 105 tokens put it 3.39 below its best (220), and the tokens decoded 4,
// 8 and 16 rows a cycle 2.09 below 220, 1.09 below 1076 and at their best.
// A fault in the lanes' path alone (a tree row that attends off its path, a
// step's K/V committed along no accepted path, a lane's tokens emitted out
// of order) moves the lanes' rows and none of the target's own decodes, or
// emits a token that is not the first of its row. Not caught: on a routed
// target, a fault that moves a row no further than the bound, or one that
// every decode of more than one row shares, which moves the rounding with
// the lanes' rows (the dense targets hold those to kNearTieGap); one that
// the one-row decode and the lanes' path share, which no distance shows; or
// one in every path (the prompt's prefill).
void requireNearTies(const ArgmaxChain &chains, const Furthest &branched, bool routed) {
  require(chains.tokens != 0, "the greedy chains checked no token");
  const float bound = roundingBound(routed, chains.rounding.apart);
  const auto within = [&](const Furthest &furthest, const char *path, const char *reference) {
    require(furthest.apart <= bound,
            std::string(path) + " selects another token than " + reference + ", " + std::to_string(furthest.apart) +
                " from it, past " + std::to_string(bound) + ": " + furthest.row +
                (routed ? "; the target's rounding, " + std::to_string(chains.rounding.apart) + ": " +
                              chains.rounding.row
                        : ""));
    if (furthest.apart > kNearTieGap)
      std::cout << "near_tie " << furthest.row << '\n';
  };
  within(chains.lanes, "a greedy lane's row", "the one-row row");
  if (routed)
    within(branched, "a branched lane's row", "its chain's");
  if (bound > kNearTieGap)
    std::cout << "target_rounding " << chains.rounding.row << '\n';
  std::cout << "budgeted_greedy_chain=PASS tokens=" << chains.tokens << " target_first=" << chains.first
            << " furthest=" << chains.lanes.apart << " bound=" << bound;
  if (routed)
    std::cout << " rounding=" << chains.rounding.apart << " branched_furthest=" << branched.apart;
  std::cout << '\n';
}

// Under --verify-rows auto a decode cycle's rows follow the step costs the
// start measured on this machine and the acceptance the verify budget
// learns from the cycles before them, so that runs need not repeat one
// another, nor two machines' runs verify alike. Each cycle of lanes decoded
// together must be well formed all the same: no lane fails; each verifies
// its anchor and at most a verify block's rows; drafts the proposals past
// its anchor that it verified, accepts no more of them, and commits the rows
// it retained, no more than it verified and its output budget leaves. After
// the start's decode warmups, which measure each warmed width's step costs
// on this machine (Runtime::warmupDecodeBatch: the first cycle of four lanes
// weighs a measured cost), greedy and sampled lanes decode for more cycles
// than the budget's refit period, one of them ending at its output budget
// within its first cycles, the greedy ones' first 256 tokens the target's
// argmax chain within its rounding (`routed`: requireArgmaxChain), which
// bounds a routed target's branched lanes' furthest row too (`branched`,
// requireNearTies); one lane takes steps of every row count to a
// verify block's, forced, past eight rows a lane too; a dip does not stick:
// after a step of one row, and after a cycle whose rows were a thinking
// end's (none the draft's), a lane's next step has chances to size it by
// (its tree grows past its step's rows, and a tree of no draft row leaves its
// chances as they were), whatever step its measured costs then choose;
// then constrained lanes, which take the same costs. A target whose experts
// stream takes each cycle's rows at its cost line's floor instead, the floor
// of a line of the cycles that ran before it, its constrained cycles a line
// of their own (model::CostLine), and some cycle's lanes take fewer rows than
// its step.
void requireBudgetedCyclesAreWellFormed(model::Runtime &executor, kv::PageStorage &pages,
                                        const model::QwenStateStorage &states,
                                        const model::ModelDescriptor &descriptor, std::span<const uint32_t> seed,
                                        bool streamed, bool routed, const Furthest &branched) {
  constexpr uint32_t kRows = model::ExecutionLimits::targetVerifyRows;
  constexpr uint32_t kCycles = model::VerifyBudget::kRefitCycles + 1;
  // A warmup forces a draft's block a lane, which may pass a streamed expert
  // store's round: it verifies no more than any step --verify-rows auto
  // chooses.
  const uint32_t mostRows = model::RuntimeInstrumentation::mostStepRows(executor);
  const auto warmupsStarted = std::chrono::steady_clock::now();
  for (const uint32_t width : model::ExecutionLimits::measuredLanes(executor.commandLimits().lanes)) {
    static_cast<void>(executor.warmupDecodeBatch(width));
    uint32_t verified = 0;
    for (uint32_t lane = 0; lane < width; ++lane)
      verified += model::RuntimeInstrumentation::lastVerifyRows(executor, lane);
    require(verified <= mostRows,
            "a decode warmup of " + std::to_string(width) + " lanes verified " + std::to_string(verified) +
                " rows, past a step's most, " + std::to_string(mostRows));
  }
  const double warmupSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - warmupsStarted).count();
  clearWarmupRunway(pages, executor.commandLimits().lanes);
  struct Lane final {
    EngineRequest request;
    uint32_t stateLane = 0;
    std::vector<uint32_t> pages;
    std::vector<uint32_t> tokens;
    bool finished = false;
    // Its thinking end, under a budget of no thinking tokens: the proposals
    // of a cycle whose anchor is one of its tokens are the end's after it,
    // which are no draft's (ModelStepResult::draftedTokens).
    std::vector<uint32_t> end;
    // While the lanes' rows are kept (`keeping`), a greedy lane's: the
    // leading logits of the row that selected each of its first kChecked
    // tokens, by the token's index, as the lanes' commands computed it
    // (RuntimeInstrumentation::captureTargetLogits).
    std::vector<LeadingLogits> selecting;
  };
  constexpr size_t kChecked = 256;
  const ops::StopTokens stops = std::visit([](const auto &layout) { return layout.stopTokens; }, descriptor.target);
  bool keeping = false;
  // Keeps, of the rows the last command copied for its batch lane `index`,
  // greedy lane `lane`'s rows `path` (a bit a row of the lane's), which
  // select its tokens from index `first` on.
  const auto keep = [&](Lane &lane, uint32_t index, uint32_t rows, uint32_t path, size_t first,
                        const std::vector<std::vector<float>> &copied) {
    if (lane.request.sampling.temperature != 0.0F)
      return;
    require(index < copied.size() && rows != 0 && !copied[index].empty() && copied[index].size() % rows == 0 &&
                lane.selecting.size() == std::min(first, kChecked),
            "a command of the greedy lanes copied no logits of a lane, or its rows were kept out of order");
    const std::span<const float> step(copied[index]);
    const size_t vocabulary = step.size() / rows;
    for (; path && lane.selecting.size() < kChecked; path &= path - 1)
      lane.selecting.emplace_back(step.subspan(static_cast<size_t>(std::countr_zero(path)) * vocabulary, vocabulary),
                                  stops);
  };
  uint64_t laneCycles = 0, verifiedRows = 0, wideLanes = 0;
  const auto decode = [&](std::vector<Lane> &lanes, uint32_t cycles) {
    for (uint32_t cycle = 0; cycle < cycles; ++cycle) {
      const bool constrained = lanes.front().request.constraint == ConstraintMode::TokenMask;
      BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
      std::vector<ModelBatchItem> items;
      std::vector<Lane *> active;
      for (Lane &lane : lanes) {
        if (lane.finished || lane.tokens.size() == lane.request.maxNewTokens)
          continue;
        plan.items.push_back({lane.request.id, 0});
        items.push_back(withRevision({.requestId = lane.request.id,
                                      .logicalPosition = lane.request.prompt.size() + lane.tokens.size(),
                                      .pageTable = lane.pages}));
        active.push_back(&lane);
      }
      if (active.empty())
        return;
      std::vector<ModelStepResult> results;
      if (constrained) {
        PendingMaskedDecode pending = beginMaskedDecode(executor, plan, items);
        for (const ModelMaskRequest &request : pending.maskRequests)
          provideMask(executor, request.requestId,
                      std::vector<uint32_t>((request.simulationTokens.size() + 1) * targetTokens->maskWords(), ~0U));
        results = finishMaskedDecode(std::move(pending));
      } else {
        results = executor.decode(plan, items);
      }
      require(results.size() == active.size(), "a budgeted cycle lost a lane");
      const std::vector<std::vector<float>> copied =
          keeping ? model::RuntimeInstrumentation::takeTargetLogits(executor) : std::vector<std::vector<float>>{};
      for (uint32_t index = 0; index < active.size(); ++index) {
        Lane &lane = *active[index];
        const ModelStepResult &result = results[index];
        const uint32_t remaining = lane.request.maxNewTokens - static_cast<uint32_t>(lane.tokens.size());
        const uint32_t rows = model::RuntimeInstrumentation::lastVerifyRows(executor, index);
        const size_t retained = result.outputTokens.size() - result.outputTokensWithoutKv;
        require(result.failure.empty(), "a budgeted cycle failed a lane: " + result.failure);
        // The rows a lane retained select its tokens past its anchor, the
        // last of them its next anchor.
        if (keeping)
          keep(lane, index, rows, model::RuntimeInstrumentation::lastRetainedRows(executor, index),
               lane.tokens.size() + 1, copied);
        require(rows >= 1 && rows <= kRows, "a budgeted cycle verified more rows than a verify block's");
        const bool ending = lane.tokens.size() < lane.end.size() &&
                            std::equal(lane.tokens.begin(), lane.tokens.end(), lane.end.begin());
        const auto endDrafts = static_cast<uint32_t>(
            ending ? std::min<size_t>(lane.end.size() - lane.tokens.size() - 1, SPLASH_TREE_CHAIN_TOKENS) : 0);
        require(result.draftedTokens == rows - 1 - std::min(rows - 1, endDrafts) &&
                    result.acceptedDraftTokens <= result.draftedTokens &&
                    retained >= 1 && retained <= std::min(rows, remaining) &&
                    result.outputTokens.size() <= remaining &&
                    states.metadata(lane.stateLane).lengths.targetTokens == items[index].logicalPosition + retained,
                "a budgeted cycle's counts do not follow the rows it verified");
        lane.tokens.insert(lane.tokens.end(), result.outputTokens.begin(), result.outputTokens.end());
        lane.finished = result.finished;
        ++laneCycles;
        verifiedRows += rows;
        wideLanes += rows > model::ExecutionLimits::draftQueryRows;
      }
    }
  };
  const auto begin = [&](Lane &lane) {
    beginCold(executor, lane.request, lane.stateLane);
    const ModelStepResult prefilled = prefillChunk(executor, lane.request.id, 0, lane.request.prompt, lane.pages);
    // The prompt's last row selects the lane's first token.
    if (keeping)
      keep(lane, 0, 1, 1, 0, model::RuntimeInstrumentation::takeTargetLogits(executor));
    require(prefilled.outputTokens.empty() &&
                prefilled.nextDecodeStage == (lane.request.constraint == ConstraintMode::TokenMask
                                                  ? DecodeStage::ApplyInitialMask
                                                  : DecodeStage::Regular),
            "a budgeted lane's prompt did not leave it a first cycle");
  };

  // Lanes 0-2 outlast the cycles whatever they accept; lane 3 ends at its
  // budget of 12 tokens. Each lane's pages follow the one's before it. The
  // greedy lanes' rows are kept while the four decode.
  std::vector<Lane> lanes(4);
  keeping = true;
  model::RuntimeInstrumentation::captureTargetLogits(executor, true);
  static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
  for (uint32_t index = 0, firstPage = 0; index < lanes.size(); ++index) {
    Lane &lane = lanes[index];
    const uint32_t budget = index < 3 ? kCycles * kRows + 1 : 12;
    std::vector<uint32_t> prompt(64);
    for (uint32_t token = 0; token < prompt.size(); ++token)
      prompt[token] = seed[(token + 11 * index) % seed.size()];
    lane.request = makeRequest(800 + index, std::move(prompt), budget);
    lane.request.flags = RequestIgnoreEndOfSequence;
    lane.request.sampling = {.temperature = index % 2 ? 0.8F : 0.0F, .topP = 0.95F, .topK = 20, .seed = 911 + index};
    lane.stateLane = index;
    lane.pages = pageRange(firstPage, requestPages(64 + budget));
    firstPage += static_cast<uint32_t>(lane.pages.size());
    begin(lane);
  }
  // The choices of the cycles since the last take, `constrained` or not. A
  // target whose experts stream measures no table: each of its cycles' steps
  // lies within a draft's block a lane at the narrow cap, weighs no cost, and
  // takes its rows at the floor of a cost line fed, as `line` is here, every
  // cycle before it that committed: the rows its lanes verified, the tokens
  // they retained and the time the runtime's line took it at, constrained
  // cycles a line of their own (model::CostLine). Another target's cycles
  // have no floor.
  const std::array<uint32_t, 1> anyClasses{1};
  model::CostLine line(executor.commandLimits().lanes, anyClasses);
  uint32_t floored = 0, short_ = 0;
  const auto choicesOf = [&](bool constrained) {
    std::vector<model::RuntimeInstrumentation::StepChoice> choices =
        model::RuntimeInstrumentation::takeStepChoices(executor);
    for (const model::RuntimeInstrumentation::StepChoice &choice : choices) {
      if (!streamed) {
        require(choice.floor == 0.0 && choice.sampleMilliseconds == 0.0,
                "a target whose experts do not stream took a cycle's rows at a floor");
        continue;
      }
      require(choice.laneCap == model::StepCosts::kNarrowCap && choice.rows >= choice.lanes &&
                  choice.rows <= choice.lanes * model::StepCosts::kNarrowCap && choice.cost == 0.0 &&
                  choice.verified <= choice.rows,
              "a streamed-expert target's step left a draft's block a lane at the narrow cap, or weighed a cost");
      require(choice.floor == static_cast<float>(line.floor(choice.lanes, constrained)),
              "a streamed-expert target's cycle took its rows at a floor of " + std::to_string(choice.floor) +
                  ", not the " + std::to_string(line.floor(choice.lanes, constrained)) +
                  " of a line of the cycles that ran before it");
      floored += choice.floor > 0.0;
      short_ += choice.verified < choice.rows;
      if (choice.sampleMilliseconds > 0.0)
        line.observe(choice.lanes, constrained, choice.verified, choice.retained, choice.sampleMilliseconds);
    }
    return choices;
  };
  static_cast<void>(choicesOf(false));
  decode(lanes, 1);
  const std::vector<model::RuntimeInstrumentation::StepChoice> firstCycle = choicesOf(false);
  // A streamed-expert target's line has no sample before its first cycle,
  // which takes its rows at the seed's floor (the decode warmups teach it
  // nothing) within the step of the lanes' first chances, every row's 1: a
  // draft's block a lane.
  require(firstCycle.size() == 1 && firstCycle[0].lanes == 4 &&
              (streamed ? firstCycle[0].floor > 0.0 && firstCycle[0].sampleMilliseconds > 0.0 &&
                              firstCycle[0].rows == 4 * model::StepCosts::kNarrowCap
                        : firstCycle[0].cost > 0.0),
          streamed ? "a streamed-expert target's first cycle, before its line's samples, had no floor, was not "
                     "planned a draft's block a lane, or gave its line no sample"
                   : "the first budgeted cycle after the decode warmups weighed no measured cost: the warmups "
                     "measured no step of four lanes");
  decode(lanes, kCycles - 1);
  keeping = false;
  model::RuntimeInstrumentation::captureTargetLogits(executor, false);
  static_cast<void>(choicesOf(false));
  require(lanes[3].tokens.size() == 12, "the budgeted lanes did not reach the cycles the check needs");
  for (const Lane &lane : lanes)
    executor.end(lane.request.id);
  // The greedy lanes' first kChecked tokens, over their wide and narrow
  // cycles, are the target's argmax chain.
  ArgmaxChain chains;
  for (const uint32_t index : {0U, 2U}) {
    const Lane &lane = lanes[index];
    EngineRequest direct = lane.request;
    direct.id = 820 + index;
    const std::span<const uint32_t> checked = std::span(lane.tokens).first(std::min(lane.tokens.size(), kChecked));
    ArgmaxChain chain =
        requireArgmaxChain(executor, stops, direct, lane.stateLane, lane.pages, checked, lane.selecting, routed);
    chains.tokens += chain.tokens;
    chains.first += chain.first;
    if (chain.rounding.apart > chains.rounding.apart)
      chains.rounding = std::move(chain.rounding);
    if (chain.lanes.apart > chains.lanes.apart)
      chains.lanes = std::move(chain.lanes);
  }
  requireNearTies(chains, branched, routed);

  // One lane's steps of every row count from 1 to a verify block's, those
  // of 9 to 15 rows at the cap of 16.
  std::vector<Lane> alone(1, lanes.front());
  alone.front().tokens.clear();
  alone.front().finished = false;
  begin(alone.front());
  for (uint32_t rows = 1; rows <= kRows; ++rows) {
    model::RuntimeInstrumentation::forceStepRows(executor, rows);
    decode(alone, 1);
  }
  model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
  // A lane's free cycle after its `dip`, the step it sizes.
  const auto afterDip = [&](std::vector<Lane> &dipping, const auto &dip, const std::string &what) {
    dip();
    static_cast<void>(choicesOf(false));
    decode(dipping, 1);
    const std::vector<model::RuntimeInstrumentation::StepChoice> next = choicesOf(false);
    require(next.size() == 1 && next[0].chances > 0,
            "after " + what + " a lane's next step had no chances to size it by");
  };
  afterDip(
      alone,
      [&] {
        model::RuntimeInstrumentation::forceStepRows(executor, 1);
        decode(alone, 1);
        model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
      },
      "a step of one row");
  executor.end(alone.front().request.id);
  // A lane whose thinking budget of no tokens ends its thinking at its first
  // row: its first cycle retains the end whole, a chain each of whose rows
  // the target selects, which a step of the end's rows pays for at any
  // measured costs, where a cycle has a cost of its own (a step fit whose
  // constant fell below zero took one row of Qwen3.8-Flash-Next's end a
  // cycle); its next cycle follows.
  std::vector<Lane> thinking(1, lanes.front());
  Lane &thinker = thinking.front();
  thinker.tokens.clear();
  thinker.finished = false;
  thinker.request.id = 805;
  thinker.end.assign(targetTokens->thinkingEnds[1].begin(), targetTokens->thinkingEnds[1].begin() + 4);
  thinker.end.push_back(targetTokens->thinkEnd);
  thinker.request.thinkingBudget = ThinkingBudget{0, thinker.end, targetTokens->thinkEnd};
  begin(thinker);
  afterDip(
      thinking,
      [&] {
        decode(thinking, 1);
        std::string step;
        for (const model::RuntimeInstrumentation::StepChoice &choice : choicesOf(false)) {
          step += " step of " + std::to_string(choice.rows) + " rows at a floor of " + std::to_string(choice.floor) +
                  ", verified " + std::to_string(choice.verified);
        }
        require(thinker.tokens == thinker.end, "a thinking end's cycle retained " +
                                                   std::to_string(thinker.tokens.size()) + " of its " +
                                                   std::to_string(thinker.end.size()) + " tokens:" + step);
      },
      "a thinking end's cycle");
  executor.end(thinker.request.id);

  // Constrained lanes through a prompt they think on past their budgets, each
  // mask admitting every token.
  std::vector<Lane> constrained(2);
  for (uint32_t index = 0; index < constrained.size(); ++index) {
    Lane &lane = constrained[index];
    lane.request = makeRequest(810 + index, targetTokens->thinkingPrompt, 24);
    lane.request.constraint = ConstraintMode::TokenMask;
    lane.request.sampling = {.temperature = index ? 0.7F : 0.0F, .topP = 0.95F, .topK = 20, .seed = 919 + index};
    lane.stateLane = index;
    const uint32_t pages = requestPages(lane.request.prompt.size() + lane.request.maxNewTokens);
    lane.pages = pageRange(80 + pages * index, pages);
    begin(lane);
    provideMask(executor, lane.request.id, std::vector<uint32_t>(targetTokens->maskWords(), ~0U));
  }
  BatchPlan first{.kind = WorkKind::Decode, .decodeStage = DecodeStage::ApplyInitialMask};
  std::vector<ModelBatchItem> firstItems;
  for (const Lane &lane : constrained) {
    first.items.push_back({lane.request.id, 0});
    firstItems.push_back(withRevision({.requestId = lane.request.id,
                                       .logicalPosition = lane.request.prompt.size(),
                                       .pageTable = lane.pages}));
  }
  for (const ModelStepResult &result : executor.decode(first, firstItems))
    require(result.failure.empty() && result.outputTokens.empty(),
            "a budgeted constrained lane's first token failed or was emitted");
  decode(constrained, 24);
  static_cast<void>(choicesOf(true));
  for (const Lane &lane : constrained) {
    require(lane.finished || lane.tokens.size() == lane.request.maxNewTokens,
            "a budgeted constrained lane did not finish");
    executor.end(lane.request.id);
  }
  // A streamed-expert target's cycles took their rows at floors, and the
  // lanes of some took fewer rows than their step: rows of no lane, through
  // the routes, the attention, the selection and the commit of serving.
  require(!streamed || (floored > 0 && short_ > 0),
          "a streamed-expert target's cycles had a floor in " + std::to_string(floored) +
              " cycles and fewer rows than their step in " + std::to_string(short_));
  std::cout << "budgeted_cycles=PASS decode_warmups_seconds=" << warmupSeconds << " lane_cycles=" << laneCycles
            << " mean_verify_rows=" << double(verifiedRows) / double(laneCycles) << " wide_lanes=" << wideLanes
            << " floored_cycles=" << floored << " short_cycles=" << short_ << '\n';
}

// The cost of passes over history (model::StepCosts' k) follows the cycles a
// runtime serves, on a runtime whose step costs are measured and whose k is
// none. Two lanes, at histories of half the seed's tokens and of all of
// them, take their first cycle, whose results are taken late: by the
// runtime's clock, a cycle's plan to its results, a stall, which counts at
// twice its price, so that where the lanes' rows filled the step k is that
// price over the lanes' passes over their own histories, and where they did
// not the cycle is no sample. A forced cycle of the lanes and a constrained
// lane's cycle, which that k prices too, leave it as it was: the lanes' next
// cycle weighs it still.
void requireServedCyclesTeachHistoryCost(model::Runtime &executor, std::span<const uint32_t> seed) {
  constexpr uint32_t kRows = model::ExecutionLimits::targetVerifyRows;
  struct Lane final {
    EngineRequest request;
    std::vector<uint32_t> pages;
    uint64_t position = 0;
  };
  // The two lanes, which ignore the stop tokens, and the constrained one,
  // whose output budgets outlast their cycles; a lane's pages are those of
  // its prompt and budget and of a verify block's rows past them.
  constexpr uint32_t kBudget = 4 * kRows;
  std::vector<Lane> lanes(3);
  for (uint32_t index = 0, firstPage = 0; index < lanes.size(); ++index) {
    Lane &lane = lanes[index];
    const std::span<const uint32_t> prompt = seed.first(index ? seed.size() : seed.size() / 2);
    lane.request = makeRequest(820 + index, std::vector<uint32_t>(prompt.begin(), prompt.end()), kBudget);
    if (index == 2)
      lane.request.constraint = ConstraintMode::TokenMask;
    else
      lane.request.flags = RequestIgnoreEndOfSequence;
    lane.position = prompt.size();
    lane.pages = pageRange(firstPage, requestPages(prompt.size() + kBudget));
    firstPage += static_cast<uint32_t>(lane.pages.size());
    beginCold(executor, lane.request, index);
    const ModelStepResult prefilled = prefillChunk(executor, lane.request.id, 0, lane.request.prompt, lane.pages);
    require(prefilled.outputTokens.empty() &&
                prefilled.nextDecodeStage == (index == 2 ? DecodeStage::ApplyInitialMask : DecodeStage::Regular),
            "a history-cost lane's prompt did not leave it a first cycle");
  }
  // The constrained lane's first token, one its mask names, which is no stop
  // token.
  Lane &masked = lanes[2];
  provideMask(executor, masked.request.id, singletonMasks(std::array<uint32_t, 1>{100}));
  const ModelStepResult selected =
      decodeOne(executor, masked.request.id, masked.position, masked.pages, DecodeStage::ApplyInitialMask);
  require(selected.failure.empty() && selected.outputTokens.empty(),
          "a history-cost constrained lane's first token failed or was emitted");
  // A cycle of the two lanes, its results taken `late` after its submission.
  const auto cycle = [&](std::chrono::duration<double, std::milli> late) {
    BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> items;
    for (const Lane &lane : std::span(lanes).first(2)) {
      plan.items.push_back({lane.request.id, 0});
      items.push_back(withRevision(
          {.requestId = lane.request.id, .logicalPosition = lane.position, .pageTable = lane.pages}));
    }
    const std::unique_ptr<ModelBatchTicket> ticket = executor.submit(plan, items, [] {});
    std::this_thread::sleep_for(late);
    const std::vector<ModelStepResult> results = ticket->wait();
    require(results.size() == 2 && results[0].failure.empty() && results[1].failure.empty(),
            "a history-cost cycle lost or failed a lane");
    for (uint32_t index = 0; index < 2; ++index)
      lanes[index].position += results[index].outputTokens.size() - results[index].outputTokensWithoutKv;
  };
  // Later than twice any step of two lanes costs: a step's price is at most
  // its class's point and what the wide cap adds, each at most the dearest.
  double dearest = 0.0;
  for (const model::StepCosts::Point &point : model::RuntimeInstrumentation::stepPoints(executor, 2))
    dearest = std::max(dearest, point.milliseconds);
  const std::chrono::duration<double, std::milli> stall(5.0 * dearest);
  const std::array<uint64_t, 2> histories{lanes[0].position, lanes[1].position};
  static_cast<void>(model::RuntimeInstrumentation::takeStepChoices(executor));
  cycle(stall);
  const std::vector<model::RuntimeInstrumentation::StepChoice> first =
      model::RuntimeInstrumentation::takeStepChoices(executor);
  require(first.size() == 1 && first[0].lanes == 2 && first[0].cost > 0.0 && first[0].contextCost == 0.0 &&
              stall.count() > 2.0 * first[0].cost,
          "a runtime's first served cycle weighed no measured cost, weighed a cost of history no cycle taught, or "
          "was no stall");
  double passes = 0.0;
  for (uint32_t index = 0; index < 2; ++index)
    passes += (model::RuntimeInstrumentation::lastVerifyRows(executor, index) + model::StepCosts::kNarrowCap - 1) /
              model::StepCosts::kNarrowCap * (double(histories[index]) / 1000.0);
  const double k = first[0].verified == first[0].rows ? first[0].cost / passes : 0.0;
  model::RuntimeInstrumentation::forceStepRows(executor, 2);
  cycle({});
  model::RuntimeInstrumentation::forceStepRows(executor, std::nullopt);
  PendingMaskedDecode pending = beginMaskedDecodeOne(executor, masked.request.id, masked.position, masked.pages);
  for (const ModelMaskRequest &request : pending.maskRequests)
    provideMask(executor, request.requestId,
                std::vector<uint32_t>((request.simulationTokens.size() + 1) * targetTokens->maskWords(), ~0U));
  const std::vector<ModelStepResult> maskedResults = finishMaskedDecode(std::move(pending));
  require(maskedResults.size() == 1 && maskedResults[0].failure.empty(), "a history-cost constrained cycle failed");
  cycle({});
  // The constrained cycle's choice and the lanes' next one: the forced cycle
  // made none.
  const std::vector<model::RuntimeInstrumentation::StepChoice> later =
      model::RuntimeInstrumentation::takeStepChoices(executor);
  const auto weighed = [&](size_t choice) {
    return choice < later.size() && std::fabs(later[choice].contextCost - k) <= 1e-9 * k;
  };
  require(later.size() == 2 && weighed(0) && weighed(1),
          "a stalled cycle of " + std::to_string(first[0].verified) + " of its step's " +
              std::to_string(first[0].rows) + " rows, priced " + std::to_string(first[0].cost) + " ms over " +
              std::to_string(passes) + " passes over history, should leave a cost of history of " +
              std::to_string(k) + "; after a forced cycle a constrained cycle weighed " +
              (later.empty() ? std::string("nothing") : std::to_string(later.front().contextCost)) + " and the lanes' next " +
              (later.size() < 2 ? std::string("nothing") : std::to_string(later[1].contextCost)));
  for (const Lane &lane : lanes)
    executor.end(lane.request.id);
  std::cout << "history_cost=PASS k=" << k << " passes=" << passes << " step_rows=" << first[0].rows
            << " verified=" << first[0].verified << '\n';
}

// The K/V of a block-sparse target whose committed pages hold only their
// index (kv::PageForm::Index), their K/V in SSD cache tier copies, reaches
// the attention through the command's reads of spilled K/V
// (model::SpilledKvReads): a prefill's history streamed into staging
// (model::KvHistoryStream), a decode's selected blocks through the hot block
// cache (model::KvBlockCache). A spill run's options: each prompt's tokens
// (by default those requireSpilledKvMatchesResident describes), the newest
// full pages a request keeps whole (the cache's window,
// engine::CacheSpillPolicy; by default 1, its minimum) and the history's
// staging buffers.
struct SpillOptions final {
  std::optional<uint32_t> tokens;
  uint32_t windowPages = 1;
  uint32_t buffers = 1;
};

// The pages a request of a block-sparse target keeps whole before those it
// may spill: its dense history (engine::CacheSpillPolicy::densePages).
uint32_t densePagesOf(const model::SparseKvShape &shape) {
  return (shape.denseHistoryTokens + kv::kPageTokens - 1) / kv::kPageTokens;
}

// FNV-1a of the values' bytes: logits compared bit for bit.
uint64_t digestOf(std::span<const float> values) {
  uint64_t hash = 14695981039346656037ULL;
  for (const std::byte byte : std::as_bytes(values))
    hash = (hash ^ std::to_integer<uint64_t>(byte)) * 1099511628211ULL;
  return hash;
}

// A request of a spill run: its prompt and lane, its pages, where each
// reads its K/V and the copy of each it spilled (whose reads a check may
// fail), and the tokens it committed.
struct SpillRequest final {
  uint64_t id = 0;
  uint32_t stateLane = 0;
  bool spills = false;
  std::vector<uint32_t> prompt;
  std::vector<uint32_t> pages;
  std::vector<model::KvPageSource> sources;
  std::vector<std::shared_ptr<test::TestKvCopy>> copies;
  uint32_t committed = 0;

  [[nodiscard]] bool holdsIndexPages() const {
    return std::ranges::any_of(sources, [](const model::KvPageSource &source) { return source.indexed(); });
  }
};

// What a command gave one lane, as a spill run compares it: its tokens and
// the digest of the logits it computed (none for a prefill command inside
// the prompt).
struct SpillStep final {
  std::vector<uint32_t> outputTokens;
  std::optional<uint32_t> firstToken;
  std::optional<uint64_t> logits;

  bool operator==(const SpillStep &) const = default;
};

// A runtime whose reads of spilled K/V are built, over a pool of its own:
// requests' pages from the pool (engine::KvPool), each new one zeroed, as
// engine::Cache::ensureTokens gives them, and a spilling request's committed
// pages past the dense history and the window moved to the index form once
// a command committed them, as engine::Cache::spillWritten moves them: each
// page's bytes copied to a tier copy in memory first (kv::SlotFormat::
// transferSpans), its K/V overwritten once it moved, so that only its copy
// holds them.
class SpillRuntime final {
public:
  SpillRuntime(metal::MetalBackend &backend, const model::LoadedModel &model, const ops::ExecutionPlans &operators,
               const metal::AllocationAdmission &admission, kv::Format format, ops::GdnStateFormat stateFormat,
               const SpillOptions &options, uint32_t lanePages)
      : backend_(backend), layout_(model.targetKvLayout(format)), shape_(*model.descriptor.capabilities.sparseKv),
        vocabulary_(model.descriptor.capabilities.vocabularySize), format_(layout_),
        windowPages_(options.windowPages), densePages_(densePagesOf(shape_)),
        extentPages_(layout_.minimumExtentPages()),
        kv_(backend, admission, layout_, poolPages(lanePages, extentPages_), extentPages_), pool_(kv_, extentPages_),
        states_(backend, admission, model.stateLayout(stateFormat, !exactCachedStates), nullptr),
        readers_(std::make_shared<model::SsdReaders>(model::kSsdReaders)),
        cache_(backend, admission, layout_, extentPages_,
               {.shape = shape_, .targetBytes = 0, .readers = readers_,
                .format = format_}),
        stream_(backend, admission, layout_, extentPages_, readers_, format_, options.buffers),
        tables_{backend.allocateBuffer(lanePages * sizeof(SplashKvPage), metal::BufferStorage::Shared,
                                       "oracle-spill-pages"),
                backend.allocateBuffer(lanePages * sizeof(SplashKvPage), metal::BufferStorage::Shared,
                                       "oracle-spill-index")} {
    const model::ModelMemoryPlan plan = model::plannedRuntimeMemory(model, operators, format, stateFormat,
                                                                    model::StreamedParts::loaded(model, true));
    const uint64_t arenaBytes = plan.sharedPrefillPlannedAllocatedBytes + plan.sharedDecodePlannedAllocatedBytes;
    // Every row verified: the two runs of one schedule that
    // requireSpilledKvMatchesResident compares must verify the same rows.
    const metal::AllocationResult arenas = admission(arenaBytes, [&] {
      runtime_.emplace(model::RuntimeContext{backend, model, kv_, states_, operators, nullptr, &cache_, &stream_,
                                             model::VerifyRows::All});
    });
    require(static_cast<bool>(arenas),
            "the spill runtime's arenas exceed the oracle Metal budget" + refused(arenas.failure));
  }

  [[nodiscard]] model::Runtime &runtime() { return *runtime_; }
  [[nodiscard]] const model::QwenStateStorage &states() const { return states_; }
  [[nodiscard]] const model::KvBlockCache &blockCache() const { return cache_; }
  [[nodiscard]] const model::KvHistoryStream &historyStream() const { return stream_; }
  [[nodiscard]] uint32_t densePages() const noexcept { return densePages_; }

  // The most four requests of `tokens`-token prompts that decode
  // `decodeTokens` more, two of them spilling, allocate beside what the
  // runtime holds now: the lanes' states; the Full extents of the four
  // lanes' pages past those the pool holds, which it keeps from run to run;
  // the Index extents of the spilling lanes' pages; a prompt's history
  // staging; and the hot block cache's floor for the two spilling lanes,
  // required(2) slots in whole extents, which it keeps beside the next
  // run's staging.
  [[nodiscard]] uint64_t peakBytes(uint32_t tokens, uint32_t decodeTokens) const {
    const uint64_t lanePages = pagesFor(uint64_t{tokens} + decodeTokens);
    const auto extents = [&](uint64_t pages) { return (pages + extentPages_ - 1) / extentPages_; };
    const uint64_t extentSlots = uint64_t{extentPages_} << SPLASH_ATTENTION_LOCATION_BLOCK_BITS;
    return 4 * states_.layout().laneBytes() +
           (extents(4 * lanePages) - pool_.allocatedExtents(kv::PageForm::Full)) * kv_.extentBytes() +
           extents(2 * lanePages) * kv_.extentBytes(kv::PageForm::Index) + stream_.shortfallBytes(pagesFor(tokens)) +
           (shape_.requiredSlots(2) + extentSlots - 1) / extentSlots * cache_.extentBytes();
  }

  void begin(SpillRequest &request) {
    EngineRequest engineRequest = makeRequest(request.id, request.prompt, 4096);
    engineRequest.flags = RequestIgnoreEndOfSequence;
    beginCold(*runtime_, engineRequest, request.stateLane);
  }

  // The request's prompt from what it committed to token `end`, one
  // command, in `passes` passes over the target's layers (BatchPlan::passes),
  // each its own command; `afterPass`, if any, runs after each pass but the
  // last.
  SpillStep prefill(SpillRequest &request, uint32_t end, uint32_t passes = 1,
                    const std::function<void()> &afterPass = {}) {
    const uint32_t position = request.committed;
    ensure(request, end);
    if (request.holdsIndexPages()) {
      const model::ModelMemoryAdmission staging =
          runtime_->reserveSpilledReads(request.id, {.kind = WorkKind::Prefill, .pages = pagesFor(end)});
      require(staging.granted(),
              "the staging of a spilled history was refused" + refused(staging.allocationFailure));
    }
    const std::span<const uint32_t> input = std::span(request.prompt).subspan(position, end - position);
    const std::array items{item(request, position, end - position, input)};
    std::vector<ModelStepResult> results;
    BatchPlan plan{.kind = WorkKind::Prefill,
                   .items = {{request.id, end - position}},
                   .decodeStage = DecodeStage::Regular,
                   .passes = passes};
    for (; plan.pass < passes; plan = followingPass(plan, runtime_->commandLimits().layers)) {
      const uint32_t pass = plan.pass;
      results = runtime_->submit(plan, items, {})->wait();
      if (pass + 1 == passes) break;
      require(results.size() == 1 && !results[0].consumedPromptTokens && results[0].unreadableKvBlocks.empty(),
              "a pass before a spill run's last committed rows or failed them");
      if (afterPass) afterPass();
    }
    require(results.size() == 1 && results[0].consumedPromptTokens == end - position,
            "a spill run's prefill result mismatch");
    lastResults_ = results;
    if (!results[0].unreadableKvBlocks.empty()) return {};
    require(results[0].failure.empty(), "a spill run's prefill failed: " + results[0].failure);
    request.committed = end;
    requireTablesWritten(request);
    spill(request);
    return {results[0].outputTokens, results[0].firstToken,
            end == request.prompt.size()
                ? std::optional(digestOf(model::RuntimeInstrumentation::lastLogits(*runtime_, 0).first(vocabulary_)))
                : std::nullopt};
  }

  // A decode cycle of the requests together, in lanes in their order;
  // `during`, if any, runs while its command is in flight. The hot block
  // cache's host steps work during it once a lane holds Index pages and
  // not otherwise, and its sample carries the bytes its misses read.
  std::vector<SpillStep> decode(std::span<SpillRequest *const> requests, const std::function<void()> &during = {}) {
    BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> items;
    bool indexed = false;
    for (SpillRequest *request : requests) {
      ensure(*request, request->committed + model::ExecutionLimits::targetVerifyRows);
      if (request->holdsIndexPages()) {
        const model::ModelMemoryAdmission floor =
            runtime_->reserveSpilledReads(request->id, {.kind = WorkKind::Decode});
        require(floor.granted(),
                "a lane's floor of the hot block cache was refused" + refused(floor.allocationFailure));
      }
      indexed = indexed || request->holdsIndexPages();
      plan.items.push_back({request->id, 0});
      items.push_back(item(*request, request->committed, 0, {}));
    }
    const double resolving = cache_.stats().work.totalMilliseconds;
    const uint64_t reading = cache_.stats().reads.readBytes;
    const std::unique_ptr<ModelBatchTicket> ticket = runtime_->submit(plan, items, {});
    if (during) during();
    std::vector<ModelStepResult> results = ticket->wait();
    const uint64_t read = cache_.stats().reads.readBytes - reading;
    require(ticket->sample().work.spilledKvReadBytes == read,
            "a decode's sample carried " + std::to_string(ticket->sample().work.spilledKvReadBytes) +
                " bytes of spilled K/V, not the " + std::to_string(read) + " its misses read");
    const double resolved = cache_.stats().work.totalMilliseconds - resolving;
    require((resolved > 0.0) == indexed, "a decode's hot-block resolves worked " + std::to_string(resolved) +
                                             " ms " + (indexed ? "over Index pages" : "over none"));
    require(results.size() == requests.size(), "a spill run's decode lost a lane");
    lastResults_ = results;
    std::vector<SpillStep> steps;
    for (size_t lane = 0; lane < requests.size(); ++lane) {
      const ModelStepResult &result = results[lane];
      SpillRequest &request = *requests[lane];
      if (!result.unreadableKvBlocks.empty()) {
        steps.emplace_back();
        continue;
      }
      require(result.failure.empty() && !result.outputTokens.empty(), "a spill run's decode failed a lane");
      request.committed += static_cast<uint32_t>(result.outputTokens.size() - result.outputTokensWithoutKv);
      requireTablesWritten(request);
      steps.push_back({result.outputTokens, std::nullopt,
                       digestOf(model::RuntimeInstrumentation::lastLogits(*runtime_, static_cast<uint32_t>(lane)))});
    }
    for (SpillRequest *request : requests) spill(*request);
    return steps;
  }

  // The results of the last command, which a check that fails reads may read.
  [[nodiscard]] const std::vector<ModelStepResult> &lastResults() const noexcept { return lastResults_; }

  // The Neural Engine's rerun of a prefill command (Runtime::prefillAsync)
  // ends the command's reads of spilled K/V and encodes the command again
  // through them: the request's history up to token `end` streamed twice by
  // one model::SpilledKvReads, each attention layer staged with the
  // command's pages and handed off, the copy of its last spilled page
  // unreadable in the first run alone. The reads stream it again once they
  // ended, and keep what the first run could not read.
  void requireReadsRunAgain(SpillRequest &request, uint32_t end) {
    ensure(request, end);
    const model::ModelMemoryAdmission staging =
        runtime_->reserveSpilledReads(request.id, {.kind = WorkKind::Prefill, .pages = pagesFor(end)});
    require(staging.granted(), "the staging of a spilled history was refused" + refused(staging.allocationFailure));
    size_t unreadable = request.pages.size() - 1;
    while (!request.copies[unreadable]) --unreadable;
    const uint32_t firstPage = request.committed / kv::kPageTokens, endPage = pagesFor(end);
    kv_.writeEntries(request.pages, 0, tables_[0]);
    model::SpilledKvReads reads(stream_, 0, pageSources(request), endPage, tables_[0], kv_.layers(),
                                {0, layout_.attentionLayers});
    const uint64_t commands = stream_.stats().commands;
    request.copies[unreadable]->failAll = true;
    for (uint32_t run = 0; run < 2; ++run) {
      metal::CommandGraph graph;
      for (uint32_t layer = 0; layer < layout_.attentionLayers; ++layer) {
        static_cast<void>(
            reads.prefill(graph, layer, 0, firstPage, endPage - firstPage, {tables_[0], kv_.layers()[layer]}, {}, 0));
        reads.layerEnd(graph, layer);
      }
      static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
      reads.end();
      request.copies[unreadable]->failAll = false;
      require(reads.failures().size() == 1 && reads.failures().front().lane == 0 &&
                  reads.failures().front().block == request.sources[unreadable].block,
              "a prefill's reads streamed again did not keep what they could not read");
    }
    require(stream_.stats().commands == commands + 2, "a prefill's reads did not stream its history again");
  }

  // Moves the request's pages [first, last) that still hold their K/V to the
  // index form.
  void spillPages(SpillRequest &request, uint32_t first, uint32_t last) {
    std::vector<uint32_t> places, moving;
    std::vector<std::shared_ptr<test::TestKvCopy>> copies;
    for (uint32_t place = first; place < last; ++place) {
      if (request.sources[place].indexed()) continue;
      std::vector<std::byte> bytes;
      // A spilling layout has no window: the block is its one page.
      for (const auto &span : format_.transferSpans(kv_, std::array<uint32_t, 1>{request.pages[place]}))
        bytes.insert(bytes.end(), span.begin(), span.end());
      places.push_back(place);
      moving.push_back(request.pages[place]);
      copies.push_back(std::make_shared<test::TestKvCopy>(std::move(bytes)));
    }
    if (moving.empty()) return;
    const engine::KvPageMoveResult moved = pool_.movePages(moving, kv::PageForm::Index);
    require(moved.granted(), "a spill run's pages did not move to the index form" + refused(moved.failure));
    for (size_t index = 0; index < places.size(); ++index) {
      for (uint32_t layer = 0; layer < layout_.attentionLayers; ++layer)
        for (const std::span<std::byte> tensor : kv_.layerSpans(moving[index], layer))
          std::ranges::fill(tensor, std::byte{0x7f});
      request.pages[places[index]] = moved.moves.follow(moving[index]);
      request.sources[places[index]] = {++blocks_, copies[index]};
      request.copies[places[index]] = copies[index];
    }
  }

  // A Resident turn that holds the request's spilled pages alone: moves each
  // back to a Full page and restores it whole from its copy, as the cache
  // and its tier do (engine::Cache::restoreRequest, KvPageTier's whole
  // restore), the K/V the move left overwritten first; the request spills no
  // more.
  void unspill(SpillRequest &request) {
    request.spills = false;
    std::vector<uint32_t> places, moving;
    for (uint32_t place = 0; place < request.sources.size(); ++place)
      if (request.sources[place].indexed()) {
        places.push_back(place);
        moving.push_back(request.pages[place]);
      }
    if (moving.empty()) return;
    const engine::KvPageMoveResult moved = pool_.movePages(moving, kv::PageForm::Full);
    require(moved.granted(), "a spill run's pages did not move back to the full form" + refused(moved.failure));
    model::KvReadBuffer buffer;
    for (size_t index = 0; index < places.size(); ++index) {
      const uint32_t page = moved.moves.follow(moving[index]);
      for (uint32_t layer = 0; layer < layout_.attentionLayers; ++layer)
        for (const std::span<std::byte> tensor : kv_.layerSpans(page, layer))
          std::ranges::fill(tensor, std::byte{0x7f});
      const std::optional<std::span<const std::byte>> bytes =
          model::readKvCopy(*request.copies[places[index]], {0, format_.payloadBytes()}, buffer);
      require(bytes.has_value(), "a spilled page's copy could not be read whole");
      format_.scatterPage(*bytes, kv_, std::array<uint32_t, 1>{page});
      request.pages[places[index]] = page;
      request.sources[places[index]] = {};
      request.copies[places[index]].reset();
    }
    unspilledPages_ += places.size();
  }
  [[nodiscard]] uint64_t unspilledPages() const noexcept { return unspilledPages_; }

  void end(SpillRequest &request) {
    runtime_->end(request.id);
    for (const uint32_t page : request.pages) pool_.releasePage(page, false);
    request.pages.clear();
    request.sources.clear();
    request.copies.clear();
  }

private:
  // Pool pages for four lanes of `lanePages` Full pages and two of Index
  // pages, the runway and an extent of each form's slack.
  static uint32_t poolPages(uint32_t lanePages, uint32_t extentPages) {
    const auto extents = [&](uint32_t pages) { return (pages + extentPages - 1) / extentPages + 1; };
    return (extents(4 * lanePages) + extents(2 * lanePages) + 1) * extentPages;
  }

  [[nodiscard]] static uint32_t pagesFor(uint64_t tokens) {
    return static_cast<uint32_t>((tokens + kv::kPageTokens - 1) / kv::kPageTokens);
  }

  void ensure(SpillRequest &request, uint64_t tokens) {
    const uint32_t needed = pagesFor(tokens);
    if (needed <= request.pages.size()) return;
    const engine::KvPageAcquisition acquired =
        pool_.acquirePages(needed - static_cast<uint32_t>(request.pages.size()));
    require(acquired.granted(), "a spill run's pages were refused" + refused(acquired.failure));
    for (const uint32_t page : acquired.pages) {
      pool_.clearPage(page);
      request.pages.push_back(page);
      request.sources.emplace_back();
      request.copies.emplace_back();
    }
  }

  // The request's item.
  ModelBatchItem item(const SpillRequest &request, uint64_t position, uint32_t tokens,
                      std::span<const uint32_t> input) const {
    ModelBatchItem result = withRevision({request.id, position, tokens, request.pages});
    result.inputTokens = input;
    result.pageSources = pageSources(request);
    return result;
  }

  // Where the request's pages read their K/V, cut as the cache cuts them
  // (KvPageSources' chunks); none while no page holds only its index.
  static std::shared_ptr<const model::KvPageSources> pageSources(const SpillRequest &request) {
    if (!request.holdsIndexPages()) return nullptr;
    constexpr uint32_t chunkPages = model::KvPageSources::kChunkPages;
    std::vector<std::shared_ptr<const model::KvPageSources::Chunk>> chunks;
    for (size_t first = 0; first < request.sources.size(); first += chunkPages) {
      auto chunk = std::make_shared<model::KvPageSources::Chunk>();
      for (size_t page = first; page < std::min<size_t>(first + chunkPages, request.sources.size()); ++page) {
        chunk->pages[page - first] = request.sources[page];
        chunk->indexPages += request.sources[page].indexed();
      }
      chunks.push_back(std::move(chunk));
    }
    return std::make_shared<const model::KvPageSources>(std::move(chunks),
                                                        static_cast<uint32_t>(request.sources.size()));
  }

  // A spilling request's committed pages past the dense history and the
  // window.
  void spill(SpillRequest &request) {
    const uint32_t full = request.committed / kv::kPageTokens;
    if (request.spills && full > densePages_ + windowPages_)
      spillPages(request, densePages_, full - windowPages_);
  }

  // The lane's GPU tables after its command: what its pages' entries are
  // written as, every page's (kv::PageStorage::writeEntries,
  // writeIndexEntries), from the runtime's rewrites since its last full one;
  // a page's index entry names the same page as its K/V entry, unless the
  // page holds only its index, whose K/V entry is absent.
  void requireTablesWritten(const SpillRequest &request) {
    const model::RuntimeInstrumentation::LaneTables lane =
        model::RuntimeInstrumentation::laneTables(*runtime_, request.id);
    const size_t count = request.pages.size();
    kv_.writeEntries(request.pages, 0, tables_[0]);
    kv_.writeIndexEntries(request.pages, 0, tables_[1]);
    const std::span<const SplashKvPage> pages(static_cast<const SplashKvPage *>(tables_[0].contents()), count);
    const std::span<const SplashKvPage> index(static_cast<const SplashKvPage *>(tables_[1].contents()), count);
    require(std::ranges::equal(lane.pages.first(count), pages) && std::ranges::equal(lane.index.first(count), index),
            "a lane's page or index table is not what its pages' entries are");
    for (size_t page = 0; page < count; ++page)
      require(request.sources[page].indexed()
                  ? pages[page] == SPLASH_KV_PAGE_ABSENT
                  : (pages[page] & SPLASH_KV_PAGE_INDEX_MASK) == (index[page] & SPLASH_KV_PAGE_INDEX_MASK),
              "a lane's index entry names another page than its page entry");
  }

  metal::MetalBackend &backend_;
  const kv::Layout layout_;
  const model::SparseKvShape shape_;
  const uint32_t vocabulary_;
  const kv::SlotFormat format_;
  const uint32_t windowPages_;
  const uint32_t densePages_;
  const uint32_t extentPages_;
  kv::PageStorage kv_;
  engine::KvPool pool_;
  model::QwenStateStorage states_;
  std::shared_ptr<model::SsdReaders> readers_;
  model::KvBlockCache cache_;
  model::KvHistoryStream stream_;
  const std::array<metal::MetalBuffer, 2> tables_;
  std::optional<model::Runtime> runtime_;
  std::vector<ModelStepResult> lastResults_;
  uint64_t blocks_ = 0;
  uint64_t unspilledPages_ = 0;
};

// What a spill run's requests gave, each command's step per request, in
// the order the run issued them, and the command buffers each command took
// (BackendInstrumentation::lastCommandBuffers).
struct SpillRecord final {
  std::vector<std::vector<SpillStep>> steps;
  std::vector<uint64_t> commandBuffers;
};

// A block-sparse target's outputs are bitwise the same whether its K/V
// spills or stays, for the same schedule: four requests, each
// prefilled in commands of the runtime's prefill group, the first of which
// ends past the dense history and a fourth of a chunk, then decoded one
// alone, four together and two in ragged steps of 16-row lanes, one again,
// and the one last once more as a
// Resident turn that holds the pages it spilled alone, which it moves back
// to Full pages and restores whole from their copies (an un-spill); first
// with every page Full, then with the first and the third spilling between
// commands, the others not,
// so that their later commands stream their history and every decode but
// the first mixes lanes that resolve blocks with lanes that read their page
// table. The first two requests' first command ends kIntoPage tokens into a
// page and the last two's on a page boundary, so that a streamed command
// starts inside a page that holds history as well as on a boundary; by
// default each prompt ends kLastChunkRows tokens past the first chunk of
// its second command, which streams in two chunks, the first request's
// second ending in the page its first ends in, whose staging the second
// still attends after the first. The tables the lanes read are what their
// pages' entries are; the reads read history and blocks, hit and miss, and
// add at most two command buffers an attention layer to a command, whatever
// its history (of the queue's 512, which the backend checks for every
// command); the first decoding lane's floor of the hot block cache takes
// the place of the staging the last prompt left; and an idle reclaim gives
// their memory back one unit at a time, each extent of the hot block cache
// above its lanes' floors. Then a
// command's reads streamed again, as a Neural Engine rerun streams them,
// keep what they could not read; a copy that cannot be read fails the
// prefill command that streams it, which commits nothing and gives the same
// step on a retry, while the staging stays the prompt's until it ends; a
// decode lane that resolves blocks of copies that cannot be read fails
// alone, its tokens and target state kept, and its request run again gives
// the same steps; a request that ends with its streamed prompt, or is
// suspended once its next command reserved the staging, gives the staging
// back, and one that leaves while another lane's command runs gives it back
// before the next command; a command in passes keeps its staging until its
// last pass, whatever another prompt reserved between them; and a verify
// over Index pages without block lists, of rows that read their page table,
// is refused.
void requireSpilledKvMatchesResident(metal::MetalBackend &backend, const model::LoadedModel &model,
                                      const std::filesystem::path &modelRoot, const ops::ExecutionPlans &operators,
                                      const metal::AllocationAdmission &admission, const MemoryGovernor &governor,
                                      kv::Format format, ops::GdnStateFormat stateFormat, const SpillOptions &options) {
  constexpr uint32_t kCycles = 4;
  constexpr uint32_t kDecodeTokens = (1 + 4 * kCycles) * model::ExecutionLimits::targetVerifyRows;
  constexpr uint32_t kIntoPage = 13, kLastChunkRows = 10;
  static_assert(kIntoPage + kLastChunkRows < kv::kPageTokens);
  const uint32_t denseTokens = densePagesOf(*model.descriptor.capabilities.sparseKv) * kv::kPageTokens;
  const uint32_t firstEnd = denseTokens + model::ExecutionLimits::prefillTokenBudget / 2;
  const uint32_t tokens =
      options.tokens.value_or(firstEnd + kIntoPage + model::ExecutionLimits::prefillTokenBudget + kLastChunkRows);
  const uint32_t lanePages = (tokens + kDecodeTokens) / kv::kPageTokens + 2;
  SpillRuntime spill(backend, model, operators, admission, format, stateFormat, options, lanePages);
  model::Runtime &runtime = spill.runtime();
  // Each prompt's commands for prompts of `count` tokens: the first, then
  // the runtime's groups; and whether at least one of each prompt's is past
  // pages that spilled.
  const auto commandsOf = [&](uint32_t count) {
    std::array<std::vector<uint32_t>, 4> result;
    for (uint32_t index = 0; index < result.size(); ++index) {
      std::vector<uint32_t> &commands = result[index];
      commands = {std::min(count, firstEnd + (index < 2 ? kIntoPage : 0))};
      while (commands.back() < count)
        commands.push_back(std::min(count, commands.back() + runtime.commandLimits().commandRows));
    }
    return result;
  };
  const auto streams = [&](const std::array<std::vector<uint32_t>, 4> &lists) {
    return std::ranges::all_of(lists, [&](const std::vector<uint32_t> &commands) {
      return commands.size() > 1 &&
             commands[commands.size() - 2] / kv::kPageTokens > spill.densePages() + options.windowPages;
    });
  };
  const std::array<std::vector<uint32_t>, 4> ends = commandsOf(tokens);
  require(streams(ends), "--spill-tokens leaves no prefill command whose history spilled");
  // The check can neither wait for memory nor yield it, so it stops before
  // its first prompt where its peak exceeds the room the governor's limit
  // leaves, naming what fits: the routed experts' store smaller by what the
  // room lacks, in whole MiB, where that store still loads (no smaller than
  // the smallest store, model::StreamableWeights::expertMinimumBytes), or
  // the longest prompts of whole prefill chunks whose peak it holds and whose
  // commands still stream.
  const uint64_t room = governor.snapshot().headroomBytes;
  if (const uint64_t need = spill.peakBytes(tokens, kDecodeTokens); need > room) {
    std::string fits;
    if (const model::ExpertStore *store = model.expertStore()) {
      const uint64_t live = store->stats().liveBytes;
      const uint64_t size = live > need - room ? (live - (need - room)) >> 20 << 20 : 0;
      if (size >= model::streamableWeights(modelRoot, model.descriptor, {.streamExperts = true}).expertMinimumBytes)
        fits = "--expert-memory " + std::to_string(size >> 20) + "M";
    }
    constexpr uint32_t kChunk = model::ExecutionLimits::prefillTokenBudget;
    uint32_t fitting = tokens / kChunk * kChunk;
    while (fitting && spill.peakBytes(fitting, kDecodeTokens) > room) fitting -= kChunk;
    if (fitting && streams(commandsOf(fitting)))
      fits += (fits.empty() ? "--spill-tokens " : " or --spill-tokens ") + std::to_string(fitting);
    fail("the spill check needs " + mebibytes(need) + " beside what the oracle holds, and the memory plan's limit "
         "leaves " + mebibytes(room) + (fits.empty() ? std::string() : "; it fits with " + fits));
  }
  std::array<std::vector<uint32_t>, 4> prompts;
  for (uint32_t index = 0; index < prompts.size(); ++index) {
    std::mt19937 random(1000 + index);
    std::uniform_int_distribution<uint32_t> distribution(1000, 150000);
    prompts[index].resize(tokens);
    for (uint32_t &token : prompts[index]) token = distribution(random);
  }
  const auto run = [&](uint64_t firstId, std::array<bool, 4> spills, uint32_t passes) {
    std::array<SpillRequest, 4> requests;
    SpillRecord record;
    const auto took = [&] { record.commandBuffers.push_back(BackendInstrumentation::lastCommandBuffers(backend)); };
    for (uint32_t index = 0; index < requests.size(); ++index) {
      requests[index] = {.id = firstId + index, .stateLane = index, .spills = spills[index], .prompt = prompts[index]};
      spill.begin(requests[index]);
      std::vector<SpillStep> steps;
      for (const uint32_t end : ends[index]) {
        steps.push_back(spill.prefill(requests[index], end, passes));
        took();
      }
      record.steps.push_back(std::move(steps));
    }
    const auto cycles = [&](std::vector<SpillRequest *> lanes, uint32_t count) {
      for (uint32_t cycle = 0; cycle < count; ++cycle) {
        record.steps.push_back(spill.decode(lanes));
        took();
      }
    };
    const uint64_t staging = spill.historyStream().stats().stagingBytes;
    cycles({&requests[0]}, 1);
    require(!requests[0].holdsIndexPages() || (staging && !spill.historyStream().stats().stagingBytes),
            "a decoding lane's floor of the hot block cache did not take the place of the idle staging");
    // Steps of the wide lane cap, ragged: 42 rows over four lanes and 21 over
    // two, which their trees' estimates share out, more than 8 rows to some
    // lane, whose two 8-row tiles take two of the step's block lists.
    model::RuntimeInstrumentation::forceStepRows(runtime, 42);
    cycles({&requests[0], &requests[1], &requests[2], &requests[3]}, kCycles);
    spill.end(requests[1]);
    spill.end(requests[3]);
    model::RuntimeInstrumentation::forceStepRows(runtime, 21);
    cycles({&requests[0], &requests[2]}, kCycles);
    model::RuntimeInstrumentation::forceStepRows(runtime, std::nullopt);
    spill.end(requests[2]);
    cycles({&requests[0]}, kCycles);
    spill.unspill(requests[0]);
    cycles({&requests[0]}, kCycles);
    spill.end(requests[0]);
    return record;
  };
  const SpillRecord resident = run(4001, {false, false, false, false}, 1);
  const model::KvBlockCacheStats residentReads = spill.blockCache().stats();
  require(!residentReads.reads.resolves && !spill.historyStream().stats().commands,
          "a run whose pages all hold their K/V read spilled K/V");
  const SpillRecord spilled = run(4011, {true, false, true, false}, 1);
  require(spill.unspilledPages(), "the spilled run's last turn un-spilled nothing");
  for (size_t step = 0; step < resident.steps.size(); ++step)
    require(spilled.steps[step] == resident.steps[step], "a run whose K/V spilled gave other tokens or logits than one "
                                                         "whose K/V stayed, at step " + std::to_string(step));
  // Prompts whose commands run in passes over the target's layers, each pass
  // a command that streams the spilled history of its attention layers
  // (KvHistoryStream), give what they give whole: in three passes and in the
  // most (CommandLimits::maximumPasses).
  const uint64_t streamedCommands = spill.historyStream().stats().commands;
  const uint32_t mostPasses = runtime.commandLimits().maximumPasses;
  for (const uint32_t passes : {3u, mostPasses}) {
    const SpillRecord passed = run(passes == 3 ? 4031 : 4041, {true, false, true, false}, passes);
    for (size_t step = 0; step < resident.steps.size(); ++step)
      require(passed.steps[step] == resident.steps[step],
              "a run whose spilled prompts ran in " + std::to_string(passes) +
                  " passes gave other tokens or logits than one whose K/V stayed, at step " + std::to_string(step));
  }
  require(spill.historyStream().stats().commands > streamedCommands, "prompts in passes streamed no history");
  const model::KvBlockCacheStats reads = spill.blockCache().stats();
  const model::KvHistoryStreamStats history = spill.historyStream().stats();
  require(reads.reads.resolves && reads.reads.hits && reads.reads.misses && reads.reads.paged < reads.reads.entries &&
              history.commands && history.pages,
          "a run whose K/V spilled did not read it back");
  // A decode's reads add a resolve an attention layer, a prefill's a
  // stream's start and hand-off: steps of a command buffer, two when the
  // GPU stays awake.
  const uint64_t readBuffers = 2ull * model.targetKvLayout(format).attentionLayers;
  for (size_t command = 0; command < resident.commandBuffers.size(); ++command)
    require(spilled.commandBuffers[command] <= resident.commandBuffers[command] + readBuffers,
            "a command's reads of spilled K/V took more than two command buffers an attention layer");
  std::cout << "spilled_kv_matches_resident=PASS tokens=" << tokens << " window_pages=" << options.windowPages
            << " buffers=" << options.buffers << " streamed_commands=" << history.commands
            << " streamed_pages=" << history.pages << " resolves=" << reads.reads.resolves
            << " hits=" << reads.reads.hits << " misses=" << reads.reads.misses
            << " unspilled_pages=" << spill.unspilledPages()
            << " command_buffers=" << std::ranges::max(spilled.commandBuffers) << '\n';

  // With every request ended, the hot block cache gives back what is above
  // its floors, an extent at a time (the decoding lanes' floors took the
  // staging's place).
  require(!history.stagingBytes && reads.bytes > reads.floorBytes,
          "the staging stayed beside the decoding lanes' floors of the hot block cache");
  model::ElasticPool &hotBlocks = poolNamed(runtime, "hot_kv");
  const uint64_t extent = hotBlocks.release(1);
  uint64_t released = extent;
  while (const uint64_t bytes = hotBlocks.release(1)) {
    require(bytes == extent, "an idle reclaim gave back more than an extent of the hot block cache");
    released += bytes;
  }
  require(released == reads.bytes - reads.floorBytes,
          "an idle reclaim did not give back the hot block cache above its floors");

  // A copy that cannot be read fails the command that reads it, for its lane
  // alone and as no failure of the model, and the lane commits none of its
  // tokens or target state: a prefill command retried gives the step it gives
  // without the failure.
  SpillRequest streamed{.id = 4021, .stateLane = 0, .spills = true, .prompt = prompts[0]};
  SpillRequest healthy{.id = 4022, .stateLane = 1, .spills = false, .prompt = prompts[1]};
  spill.begin(streamed);
  spill.begin(healthy);
  require(spill.prefill(streamed, ends[0][0]) == resident.steps[0][0], "a spilled prompt's first command changed");
  for (size_t command = 1; command < ends[0].size(); ++command) {
    if (streamed.holdsIndexPages()) {
      spill.requireReadsRunAgain(streamed, ends[0][command]);
      // The history's last spilled page.
      size_t unreadable = streamed.pages.size() - 1;
      while (!streamed.copies[unreadable]) --unreadable;
      streamed.copies[unreadable]->failAll = true;
      static_cast<void>(spill.prefill(streamed, ends[0][command]));
      const ModelStepResult &failed = spill.lastResults().front();
      require(failed.failure.empty() && failed.outputTokens.empty() && !failed.firstToken &&
                  failed.unreadableKvBlocks == std::vector<uint64_t>{streamed.sources[unreadable].block} &&
                  streamed.committed == ends[0][command - 1],
              "a prefill command whose history could not be read did not fail its lane alone, committing nothing");
      streamed.copies[unreadable]->failAll = false;
      // A copy a pass before the last cannot read fails the command at its
      // last pass, which reads it, committing nothing.
      streamed.copies[unreadable]->failAll = true;
      static_cast<void>(spill.prefill(streamed, ends[0][command], 2,
                                      [&] { streamed.copies[unreadable]->failAll = false; }));
      const ModelStepResult &failedFirst = spill.lastResults().front();
      require(failedFirst.failure.empty() && failedFirst.outputTokens.empty() &&
                  failedFirst.unreadableKvBlocks == std::vector<uint64_t>{streamed.sources[unreadable].block} &&
                  streamed.committed == ends[0][command - 1],
              "a prefill command in passes whose history a pass before the last could not read did not fail its "
              "lane, committing nothing");
      // The staging is the prompt's while it goes on: an idle reclaim, as
      // one that funds the staging's growth, leaves it.
      const uint64_t staging = spill.historyStream().stats().stagingBytes;
      releaseIdle(runtime);
      require(staging && spill.historyStream().stats().stagingBytes == staging,
              "an idle reclaim took the staging of a prompt that streams");
    }
    require(spill.prefill(streamed, ends[0][command]) == resident.steps[0][command],
            "a prefill command retried after its history could not be read gave another step");
  }
  // Once the prompt ended, its staging is idle and goes whole.
  const uint64_t staging = spill.historyStream().stats().stagingBytes;
  require(staging && poolNamed(runtime, "kv_staging").release(1) == staging,
          "an idle reclaim kept the staging of a prompt that ended");
  for (const uint32_t end : ends[1]) static_cast<void>(spill.prefill(healthy, end));
  for (const auto &copy : streamed.copies)
    if (copy) copy->failAll = true;
  const model::QwenLaneMetadata before = spill.states().metadata(streamed.stateLane);
  const std::vector<SpillStep> mixed = spill.decode(std::array{&streamed, &healthy});
  const std::vector<ModelStepResult> &decoded = spill.lastResults();
  const model::QwenLaneMetadata &after = spill.states().metadata(streamed.stateLane);
  require(!decoded[0].unreadableKvBlocks.empty() && decoded[0].failure.empty() && decoded[0].outputTokens.empty() &&
              after.lengths == before.lengths && after.activeParity == before.activeParity &&
              decoded[1].unreadableKvBlocks.empty() && decoded[1].failure.empty() && !mixed[1].outputTokens.empty(),
          "a decode lane whose blocks could not be read did not fail alone, keeping its state");
  // The lane does not go on. Its cycle's command also committed the draft's
  // context: the rows the cycle retained went into the lane's draft rings,
  // and in rings its tokens outgrew, each after the first took the place of
  // a row that the window of the lane's next cycle reads. The engine ends
  // the request (engine::LaneOutcome::KvUnreadable), and the request run
  // again gives the steps it gives without the failure.
  spill.end(streamed);
  SpillRequest again{.id = 4020, .stateLane = 0, .spills = true, .prompt = prompts[0]};
  spill.begin(again);
  for (size_t command = 0; command < ends[0].size(); ++command)
    require(spill.prefill(again, ends[0][command]) == resident.steps[0][command],
            "a request run again after its decode's blocks could not be read gave another prompt step");
  require(spill.decode(std::array{&again}) == resident.steps[prompts.size()],
          "a request run again after its decode's blocks could not be read gave another step");
  spill.end(again);
  spill.end(healthy);
  require(backend.healthy(), "reads of spilled K/V that failed made the backend unhealthy");

  // The staging goes with the request it was reserved for when no decode
  // takes its place: one that ends as its streamed prompt does (scored, or
  // stopped at its first token), and one suspended once its next command
  // reserved it.
  for (const bool suspends : {false, true}) {
    SpillRequest leaving{.id = 4023u + suspends, .stateLane = 0, .spills = true, .prompt = prompts[0]};
    spill.begin(leaving);
    for (size_t command = 0; command < ends[0].size() - suspends; ++command)
      static_cast<void>(spill.prefill(leaving, ends[0][command]));
    if (suspends) {
      const model::ModelMemoryAdmission reserved = runtime.reserveSpilledReads(
          leaving.id, {.kind = WorkKind::Prefill, .pages = (tokens + kv::kPageTokens - 1) / kv::kPageTokens});
      require(reserved.granted(), "the staging of a spilled history was refused" + refused(reserved.allocationFailure));
    }
    require(leaving.holdsIndexPages() && spill.historyStream().stats().stagingBytes,
            "a prompt that streams its history held no staging");
    if (suspends) runtime.suspend(leaving.id);
    else spill.end(leaving);
    require(!spill.historyStream().stats().stagingBytes,
            suspends ? "a suspended prompt kept its staging" : "a request that ended with its prompt kept its staging");
    if (suspends) spill.end(leaving);
  }
  // A request that leaves while another lane's command runs keeps the
  // staging, as no extent goes while a command is in flight, and the next
  // command gives it back before it runs.
  SpillRequest leaving{.id = 4025, .stateLane = 0, .spills = true, .prompt = prompts[0]};
  SpillRequest beside{.id = 4026, .stateLane = 1, .spills = false,
                      .prompt = std::vector(prompts[1].begin(), prompts[1].begin() + denseTokens / 2)};
  spill.begin(leaving);
  spill.begin(beside);
  static_cast<void>(spill.prefill(beside, static_cast<uint32_t>(beside.prompt.size())));
  for (size_t command = 0; command + 1 < ends[0].size(); ++command)
    static_cast<void>(spill.prefill(leaving, ends[0][command]));
  const model::ModelMemoryAdmission reserved = runtime.reserveSpilledReads(
      leaving.id, {.kind = WorkKind::Prefill, .pages = (tokens + kv::kPageTokens - 1) / kv::kPageTokens});
  require(reserved.granted(), "the staging of a spilled history was refused" + refused(reserved.allocationFailure));
  const uint64_t leftStaging = spill.historyStream().stats().stagingBytes;
  static_cast<void>(spill.decode(std::array{&beside}, [&] { spill.end(leaving); }));
  require(leftStaging && spill.historyStream().stats().stagingBytes == leftStaging,
          "the staging of a request that left while a command ran went before the command ended");
  static_cast<void>(spill.decode(std::array{&beside}));
  require(!spill.historyStream().stats().stagingBytes,
          "the next command kept the staging of a request that left while a command ran");
  spill.end(beside);

  // A command in passes streams its history through the staging it reserved
  // before its first pass, whatever another prompt reserved between its
  // passes: one that reserved it and then was suspended, or ended, leaves
  // it, and the command gives what it gives in one pass. The staging goes
  // once both left.
  for (const bool suspends : {true, false}) {
    SpillRequest streaming{.id = 4027u + 2 * suspends, .stateLane = 0, .spills = true, .prompt = prompts[0]};
    SpillRequest other{.id = 4028u + 2 * suspends, .stateLane = 1, .spills = false, .prompt = prompts[1]};
    spill.begin(streaming);
    spill.begin(other);
    size_t command = 0;
    while (!streaming.holdsIndexPages()) static_cast<void>(spill.prefill(streaming, ends[0][command++]));
    const SpillStep step = spill.prefill(streaming, ends[0][command], 2, [&] {
      require(runtime.reserveSpilledReads(other.id, {.kind = WorkKind::Prefill, .pages = 1}).granted(),
              "a prompt's staging was refused");
      if (suspends) runtime.suspend(other.id);
      else spill.end(other);
    });
    require(step == resident.steps[0][command],
            std::string("a command in passes whose staging another prompt reserved between them and ") +
                (suspends ? "was suspended" : "ended") + " gave another step than one whose K/V stayed");
    spill.end(streaming);
    if (suspends) spill.end(other);
    require(!spill.historyStream().stats().stagingBytes,
            "the staging stayed once every request it was reserved for left");
  }

  // Rows that read their page table read only Full pages
  // (SparseKvShape::denseHistoryTokens), so a verify over Index pages
  // without block lists is a broken invariant.
  SpillRequest dense{.id = 4031, .stateLane = 0, .spills = false,
                     .prompt = std::vector(prompts[0].begin(), prompts[0].begin() + denseTokens / 2)};
  spill.begin(dense);
  static_cast<void>(spill.prefill(dense, static_cast<uint32_t>(dense.prompt.size())));
  spill.spillPages(dense, 1, 2);
  rejects([&] { static_cast<void>(spill.decode(std::array{&dense})); }, "attends without block lists",
          "a verify over Index pages attended without block lists");
  spill.end(dense);
  std::cout << "spilled_kv_failures=PASS\n";
}

void warmupEos(model::RuntimeContext context, model::LoadedModel &model) {
  uint32_t prefillStop = 0;
  uint32_t decodeStop = 0;
  {
    model::Runtime baseline(context);
    const auto prefill = baseline.warmupPrefill(1);
    const auto decoded = baseline.warmupDecodeBatch(1);
    require(prefill.lanes[0].pendingToken.has_value() &&
                decoded.lanes[0].pendingToken.has_value(),
            "warmup EOS fixture has no deterministic token");
    prefillStop = *prefill.lanes[0].pendingToken;
    // The target's selection at the cycle's first verify row: its second
    // token, or else its next anchor. A selection after accepted drafts can
    // be the anchor again, which the decode warmup skips as a stop.
    const std::vector<uint32_t> &output = decoded.lanes[0].step.outputTokens;
    decodeStop = output.size() > 1 ? output[1] : *decoded.lanes[0].pendingToken;
    require(decodeStop != output.front() && !decoded.lanes[0].step.finished,
            "warmup EOS fixture needs a non-terminal baseline continuation");
  }
  const auto originalTarget = model.descriptor.target;
  const auto setStops = [&](uint32_t stop) {
    std::visit([&](auto &weights) {
      weights.layout.stopTokens = {stop};
      model.descriptor.target = weights.layout;
    }, model.target);
  };
  setStops(prefillStop);
  {
    model::Runtime executor(context);
    const auto prefill = executor.warmupPrefill(1);
    require(prefill.lanes[0].step.finished &&
                prefill.lanes[0].step.outputTokensWithoutKv == 1,
            "EOS fixture did not terminate synthetic prefill");
    for (const uint32_t width : model::ExecutionLimits::measuredLanes(executor.commandLimits().lanes)) {
      const auto result = executor.warmupDecodeBatch(width);
      require(result.lanes.size() == width,
              "prefill EOS skipped the actual decode warmup");
    }
    require(executor.warmupCompositeStateRestore().wallSeconds > 0.0,
            "prefill EOS broke the restore warmup");
  }
  setStops(decodeStop);
  {
    model::Runtime executor(context);
    const auto result = executor.warmupDecodeBatch(1);
    const auto &lane = result.lanes[0];
    require(lane.step.finished &&
                lane.step.outputTokensWithoutKv == 1 &&
                lane.pendingToken == decodeStop && lane.committedTokens > 1 &&
                lane.committedTokens == lane.step.outputTokens.size(),
            "decode EOS was not distinguished from committed KV rows");
  }
  std::visit([&](auto &weights) {
    using Layout = std::decay_t<decltype(weights.layout)>;
    weights.layout = std::get<Layout>(originalTarget);
  }, model.target);
  model.descriptor.target = originalTarget;
  model::QwenStateStorage &states = context.stateStorage;
  for (uint32_t lane = 0; lane < 4; ++lane)
    require(!states.metadata(lane).assigned(),
            "EOS warmup left an active state lane");
  std::cout << "warmup_eos=PASS prefill_stop=" << prefillStop
            << " decode_stop=" << decodeStop << '\n';
}

// The runtime's step scratch given back and taken again while it holds no
// request, as an idle engine's goes with its weights (model::StepScratch),
// holds what a constructed one's does: a prompt's prefill and first decode
// cycle select from the same logits, bit for bit, and commit the same tokens.
void requireStepScratchComesBackWhole(model::Runtime &executor, const metal::MetalBackend &backend,
                                      std::span<const uint32_t> prompt, const std::vector<uint32_t> &pages) {
  struct Run final {
    std::vector<std::vector<float>> prefill, decode;
    std::vector<uint32_t> tokens;
    bool operator==(const Run &) const = default;
  };
  const auto run = [&] {
    Run result;
    beginCold(executor, makeRequest(1, std::vector<uint32_t>(prompt.begin(), prompt.end()), 16), 0);
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
    ModelStepResult prefilled = prefillChunk(executor, 1, 0, prompt, pages);
    result.prefill = model::RuntimeInstrumentation::takeTargetLogits(executor);
    result.tokens = firstStep(executor, std::move(prefilled), 1, prompt.size(), pages).outputTokens;
    result.decode = model::RuntimeInstrumentation::takeTargetLogits(executor);
    model::RuntimeInstrumentation::captureTargetLogits(executor, false);
    executor.end(1);
    return result;
  };
  const Run constructed = run();
  model::WeightMemory &scratch = *executor.stepScratch();
  const uint64_t held = backend.memoryStats().allocatedBytes;
  scratch.release();
  const uint64_t left = backend.memoryStats().allocatedBytes;
  require(scratch.released() && left < held, "the step scratch's release freed no memory");
  require(scratch.restore(metal::admittedWithin) && !scratch.released() &&
              backend.memoryStats().allocatedBytes == held,
          "the step scratch did not come back whole in one part");
  require(!constructed.prefill.empty() && run() == constructed,
          "a prompt after the step scratch went and came back computed other logits or tokens");
  std::cout << "step_scratch=PASS released_mib=" << ((held - left) >> 20) << '\n';
}

} // namespace

int main(int argc, char **argv) {
  try {
    bool imagesOnly = false, warmupEosOnly = false, prefillGroupsOnly = false, spillOnly = false, siblingsOnly = false,
         thinkingOnly = false, burstOnly = false, burstCrossScheduleBitEquality = false;
    SpillOptions spill;
    kv::Format format = kv::Format::Int8;
    ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
    std::optional<double> givenAneFfnShare;
    // --max-context TOKENS: the model served for that context, as splash
    // serve's option serves it: with YaRN past the native window
    // (model::servedFor).
    uint32_t maxContext = 0;
    // --lanes N: the runtime's lanes, as splash serve's
    // --max-concurrent-requests sets them, from four up to the ceiling
    // (ExecutionLimits::maximumBatchWidth): its lane checks run the checked
    // widths up to them (test::checkedLanes), those whose steps force a verify
    // block a lane up to 32 (BranchedLanes::blockLanes), and its other checks
    // place requests in four state lanes.
    uint32_t lanes = model::ExecutionLimits::defaultLanes;
    // The evaluation of the split's program that fails, counted from 1 as
    // ane::ProgramInstrumentation counts them; 0 for none.
    uint64_t aneFfnFault = 0;
    // --ple-memory SIZE and --expert-memory SIZE stream a Qwen3.8-Flash-Next
    // target's PLE table and a MoE target's routed experts
    // (tools/LoadOptions.hpp); a streamed table's TOKENS line equals the
    // resident table's, and where both stream a warm-up's and a decode's
    // weight reads are the store's alone (requireWeightReadsAreTheStoresAlone).
    // --prefill-groups-only: those, a prefill group
    // against its chunks' commands (requirePrefillGroupMatchesItsChunks),
    // and a command in passes against it whole
    // (requirePrefillPassesMatchWhole), then stop. A block-sparse target's K/V that spilled reads what its
    // pages held (requireSpilledKvMatchesResident), first, on a runtime of
    // its own: --spill-tokens N prompts (by default two commands, the
    // second of two chunks), --spill-window PAGES (1), --spill-buffers 1|2
    // (1); --spill-only stops after it. --siblings-only: a branched lane's
    // path against the same step with its tree's other rows replaced
    // (requirePathsIgnoreTheirSiblings), and on a target whose expert tiles
    // follow their routes the states captured inside commands
    // (requireStatesCapturedInsideCommands), every expert tile on the staged
    // tile (BackendInstrumentation::stageExpertTiles), then stop: production's
    // expert tiles stay every other check's. --thinking-only: the thinking
    // budget's checks on the runtime's own requests, then stop.
    model::ModelLoadOptions loadOptions;
    if (argc < 3)
      fail("usage: model-runtime-oracle METALLIB MODEL_ROOT [--kv-format int8|bf16|nvfp4|q4_gs32_zpf16] [--state-format fp32|bf16] "
           "[--cached-states int8|exact] "
           "[--ane-ffn-share SHARE] [--ane-ffn-fault EVALUATION] [--weights original|auto] [--ple-memory SIZE] "
           "[--expert-memory SIZE] [--max-context TOKENS] [--lanes N] [--spill-tokens N] [--spill-window PAGES] "
           "[--spill-buffers 1|2] [--images-only | --warmup-eos-only | --prefill-groups-only | --spill-only | "
           "--siblings-only | --thinking-only | --burst-only] [--burst-cross-schedule-bit-equality]");
    for (int i = 3; i < argc; ++i) {
      const std::string_view option(argv[i]);
      if (option == "--images-only") imagesOnly = true;
      else if (option == "--warmup-eos-only") warmupEosOnly = true;
      else if (option == "--prefill-groups-only") prefillGroupsOnly = true;
      else if (option == "--spill-only") spillOnly = true;
      else if (option == "--siblings-only") siblingsOnly = true;
      else if (option == "--thinking-only") thinkingOnly = true;
      else if (option == "--burst-only") burstOnly = true;
      else if (option == "--burst-cross-schedule-bit-equality") burstCrossScheduleBitEquality = true;
      else if ((option == "--spill-tokens" || option == "--spill-window" || option == "--spill-buffers") &&
               i + 1 < argc) {
        const char *value = argv[++i];
        char *end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        if (end == value || *end || !parsed || parsed > kv::kMaximumLogicalTokens ||
            (option == "--spill-buffers" && parsed > 2))
          fail("invalid " + std::string(option));
        if (option == "--spill-tokens") spill.tokens = static_cast<uint32_t>(parsed);
        else if (option == "--spill-window") spill.windowPages = static_cast<uint32_t>(parsed);
        else spill.buffers = static_cast<uint32_t>(parsed);
      }
      else if (option == "--kv-format" && i + 1 < argc) {
        const std::string_view value(argv[++i]);
        const std::optional<kv::Format> parsed = kv::parseFormat(value);
        if (!parsed) fail("invalid KV format");
        format = *parsed;
      } else if (option == "--state-format" && i + 1 < argc) {
        const std::string_view value(argv[++i]);
        if (value != "fp32" && value != "bf16") fail("invalid state format");
        stateFormat = value == "fp32" ? ops::GdnStateFormat::Float32 : ops::GdnStateFormat::BFloat16;
      } else if (option == "--cached-states" && i + 1 < argc) {
        const std::string_view value(argv[++i]);
        if (value != "int8" && value != "exact") fail("invalid cached states");
        exactCachedStates = value == "exact";
      } else if (option == "--ane-ffn-share" && i + 1 < argc) {
        const char *value = argv[++i];
        char *end = nullptr;
        givenAneFfnShare = std::strtod(value, &end);
        if (end == value || *end || !(*givenAneFfnShare >= 0.0 && *givenAneFfnShare < 1.0))
          fail("--ane-ffn-share takes a share in [0, 1)");
      } else if (option == "--ane-ffn-fault" && i + 1 < argc) {
        const char *value = argv[++i];
        char *end = nullptr;
        aneFfnFault = std::strtoull(value, &end, 10);
        if (end == value || *end || !aneFfnFault) fail("--ane-ffn-fault takes an evaluation from 1");
      } else if (i + 1 < argc && tools::takeLoadOption(option, argv[i + 1], loadOptions)) {
        ++i;
      } else if (option == "--max-context" && i + 1 < argc) {
        const char *value = argv[++i];
        char *end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        if (end == value || *end || !parsed || parsed > kv::kMaximumLogicalTokens)
          fail("--max-context takes a token count");
        maxContext = static_cast<uint32_t>(parsed);
      } else if (option == "--lanes" && i + 1 < argc) {
        const char *value = argv[++i];
        char *end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        if (end == value || *end || parsed < model::ExecutionLimits::defaultLanes ||
            parsed > model::ExecutionLimits::maximumBatchWidth)
          fail("--lanes takes " + std::to_string(model::ExecutionLimits::defaultLanes) + " to " +
               std::to_string(model::ExecutionLimits::maximumBatchWidth));
        lanes = static_cast<uint32_t>(parsed);
      } else fail("unknown model-runtime-oracle option");
    }
    metal::MetalBackend backend(argv[1]);
    if (siblingsOnly) BackendInstrumentation::stageExpertTiles(backend);
    const auto &device = backend.capabilities();
    if (const auto error = device.validationError())
      fail(*error);
    const uint64_t hostReserveBytes =
        EngineMemoryPolicy::hostAvailableReserveBytes(device.physicalMemoryBytes);
    const std::filesystem::path modelRoot(argv[2]);
    const auto descriptor = model::servedFor(model::inspectModelRoot(modelRoot), maxContext);
    if (const std::optional<std::string> refusal = model::kvFormatRefusal(descriptor, format)) fail(*refusal);
    targetTokens = &oracleTokens(descriptor);
    imagePatchPixels = descriptor.capabilities.imagePatchPixels;
    targetPaddingRows =
        std::visit([](const auto &layout) { return layout.vocabularySize - layout.tokens(); }, descriptor.target);
    // Production's weight byte count with a different bound. Production checks
    // it only against the Metal hard budget, then guards host headroom at every
    // Metal operation while loading. This oracle has no such guard, so the
    // weights must fit in reclaimable memory above the macOS reserve before
    // any is loaded; it can refuse a model production starts. As a start
    // retries a refusal of host memory, the oracle waits for that memory,
    // measuring every kStartupMemoryRecoveryPoll for up to
    // supervision::kStartRetryWindow: macOS can return the memory of a process
    // that has just exited a moment later, so a run that starts as a server
    // stops can find it still held.
    const uint64_t weightBytes = tools::weightBytes(modelRoot, descriptor, loadOptions);
    const auto memoryDeadline = AwakeClock::now() + supervision::kStartRetryWindow;
    bool reportedMemoryWait = false;
    while (true) {
      const std::optional<HostMemory> host = queryHostMemory();
      require(host.has_value(), "cannot measure available host memory before loading the oracle model");
      if (host->available > hostReserveBytes && weightBytes <= host->available - hostReserveBytes)
        break;
      if (AwakeClock::now() >= memoryDeadline)
        stopForHostMemory("the weights need " + mebibytes(weightBytes) + ", and macOS has " +
                          mebibytes(host->available) + " available and keeps " + mebibytes(hostReserveBytes) +
                          "; close other programs and retry");
      if (!reportedMemoryWait) {
        std::cerr << "model_runtime_oracle_test: waiting for the memory the weights need\n";
        reportedMemoryWait = true;
      }
      std::this_thread::sleep_for(kStartupMemoryRecoveryPoll);
    }
    // Streamed weights read on a pool of SSD readers, as the engine's do.
    loadOptions.readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
    model::LoadedModel model =
        model::loadModel(backend, modelRoot, descriptor, loadOptions);
    if (loadOptions.streamedTableBytes)
      std::cout << "ple_memory=" << (model.streamedTable() ? "streamed" : "ignored") << '\n';
    ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::On);
    model::ModelMemoryPlan executorPlan = model::plannedRuntimeMemory(model, operators, format, stateFormat,
                                                                      model::StreamedParts::loaded(model), lanes);
    // The memory plan with `aneFfnBytes` set aside for the prefill FFN's
    // Neural Engine split.
    const auto planMemory = [&](uint64_t aneFfnBytes) {
      ModelMemoryFootprint footprint{
          model.targetActualAllocatedBytes(),
          model.draft.actualAllocatedBytes,
          model.vision.actualAllocatedBytes,
          executorPlan, 0, aneFfnBytes,
          model.streamedTable() ? model.streamedTable()->committedBytes() : 0};
      ModelMemoryProfile profile{
          model.name(), model.maximumContextTokens(),
          model.targetKvLayout(format), footprint, stateFormat};
      return evaluateEngineMemoryPlan(backend.capabilities(), profile, 0);
    };

    // The plan's governor, as a start builds it before it sets up the split,
    // which only moves bytes from KV to fixed memory: the same with the split
    // or without. The checks can neither wait for memory nor yield it, so the
    // governor admits all the oracle allocates, its runtime's arenas and the
    // lanes, KV and cached states of the requests it runs together, under one
    // Floor claim, as a start's: only the plan's limit and macOS's critical
    // pressure refuse it. Production grants that only to its start; a request
    // in service passes the host's margins only once nothing in place meets
    // it, and a start beside a resident request, and the cache, are held to
    // them and to macOS's warning (MemoryGovernor::free).
    const EngineMemoryPlanResult gpuAlone = planMemory(0);
    require(gpuAlone.plan.has_value(), "the oracle model has no memory plan: " + gpuAlone.status.describe());
    MemoryGovernor governor(backend, gpuAlone.plan->breakdown(), queryHostMemory);
    const ClaimId oracleClaim = governor.ledger().open({.cls = ClaimClass::Floor});
    const MemoryGovernor::Scope oracleScope(governor, oracleClaim);
    const metal::AllocationAdmission governed = governedFor(governor, "an allocation");
    // A block-sparse target's spill check runs before the split is set up, on
    // a pool and a runtime of its own that the context the oracle asks the
    // split to leave does not count.
    if (model.descriptor.capabilities.sparseKv &&
        (spillOnly || !(imagesOnly || warmupEosOnly || prefillGroupsOnly || siblingsOnly || burstOnly)))
      requireSpilledKvMatchesResident(backend, model, modelRoot, operators, governed, governor, format, stateFormat,
                                      spill);
    if (spillOnly) {
      require(model.descriptor.capabilities.sparseKv.has_value(), "--spill-only needs a block-sparse target");
      std::cout << "PASS model-runtime-oracle scope=spill-only model=" << model.name()
                << " (K/V that spilled reads what its pages held)\n";
      return 0;
    }

    // A pool of 64 pages and 16 a lane, 128 at the default's four, or the
    // smallest extent if larger, and, where the
    // target's experts stream, the prefill group fixture's pages, and with a
    // block index the decoded index fixture's, in whole extents of the size
    // the memory plan would pick for it.
    const kv::Layout kvLayout = model.targetKvLayout(format);
    const uint32_t budgetPages = std::max({64 + 16 * lanes, kvLayout.minimumExtentPages(),
                                           model.expertStore() ? kGroupFixtureRows / kv::kPageTokens : 0U,
                                           kvLayout.indexDimension ? kDecodedIndexPages : 0U});
    // A windowed target's blocks take their window units' pages past those.
    oracleBlocks = {kvLayout.blockPages(), budgetPages};
    const uint32_t extentPages = kvLayout.extentPagesFor(budgetPages * kvLayout.blockPages());
    const uint32_t pageCount =
        (budgetPages * kvLayout.blockPages() + extentPages - 1) / extentPages * extentPages;
    // What the checks on this pool hold at once beside the plan's fixed
    // memory: its pages, every lane's state and six cached states, as the
    // captured-state check holds four lanes beside its five states and the
    // prompt snapshot main keeps. No check holds more GDN cells, draft rings
    // or context windows, the pool's idle ones included: the prefill-group
    // check's nine states beside one lane hold fewer cells and rings and as
    // many windows, and the image checks hold a few small images beside two
    // cached states at most. A plan holds these bytes where it holds the
    // context of one request whose lane's state and KV take them.
    constexpr uint64_t kMostCachedStates = 6;
    const model::CompositeStateLayout stateLayout = model.stateLayout(stateFormat, !exactCachedStates);
    const uint64_t pageBytes = kvLayout.bytesPerModelPage();
    const uint64_t checksBytes = uint64_t{lanes} * stateLayout.laneBytes() +
                                 kMostCachedStates * stateLayout.cachedBytes() + uint64_t{pageCount} * pageBytes;
    const auto checksContext = static_cast<uint32_t>(
        (checksBytes - stateLayout.laneBytes() + pageBytes - 1) / pageBytes * kv::kPageTokens);
    // A dense target's prefill FFN splits with the Neural Engine as a start
    // splits it (engine::startAneFfn, engine::finishAneFfn, once the runtime
    // has prefilled a full chunk on the GPU alone), calibrated by the build's
    // first run and remembered for the runs after it unless a share is given,
    // within a plan
    // that holds what the checks hold: the oracle asks the split to leave
    // their context, as a start asks it to leave --max-context, so that no
    // split takes memory a check needs. The split is allocated beside the
    // weights, outside the governor's admissions, and its own category of the
    // plan bounds it, as the memory audit requires. A split that fails fails
    // the oracle, and so does a given share the plan cannot hold beside the
    // checks; given share 0 runs the GPU alone, as does a start whose least
    // split the plan cannot hold beside them. A fault is armed for the first
    // program constructed, the split's with a share given, whose evaluations
    // count from verify's.
    const engine::AneFfnSetting aneFfnSetting = engine::AneFfnSetting::fromGiven(givenAneFfnShare, std::nullopt);
    if (aneFfnFault) {
      require(aneFfnSetting.given.has_value(), "--ane-ffn-fault takes a share given by --ane-ffn-share");
      ane::ProgramInstrumentation::arm({.failingEvaluation = aneFfnFault});
    }
    const engine::AneFfnModel aneFfnModel =
        engine::aneFfnModel(backend, model, operators, format, "model-runtime-oracle " SPLASH_BUILD_ID, {});
    engine::AneFfnStart aneFfnStart =
        engine::startAneFfn(aneFfnModel, aneFfnSetting, {.tokens = checksContext}, planMemory, {});
    std::cout << "ane_ffn_outcome=" << engine::aneFfnOutcomeName(aneFfnStart.outcome.kind) << ' '
              << aneFfnStart.outcome.reason << '\n';
    require(aneFfnStart.outcome.kind != engine::AneFfnOutcome::Kind::Unavailable,
            "the Neural Engine split is unavailable: " + aneFfnStart.outcome.reason);
    require(!aneFfnSetting.given || aneFfnStart.outcome.kind != engine::AneFfnOutcome::Kind::Refused,
            "the plan cannot hold the checks' context of " + std::to_string(checksContext) +
                " tokens beside the given share");
    // The automatic context is what the plan holds with the split the start
    // runs: a given share's, the largest split's where the start sets it up
    // after the runtime's prefill, and without the split otherwise; a refused
    // split names the most a split leaves instead (ane_ffn_startup_test).
    const auto contextOf = [&](uint64_t aneFfnBytes) {
      const EngineMemoryPlanResult result = planMemory(aneFfnBytes);
      return result.plan ? result.plan->maximumContextTokens() : 0u;
    };
    const auto mostShare = [](const ops::AneFfn &split) {
      return std::max(split.share(ops::AneFfn::Steps::One), split.share(ops::AneFfn::Steps::Two));
    };
    const bool pending = aneFfnStart.outcome.kind == engine::AneFfnOutcome::Kind::Pending;
    const uint32_t automaticContext =
        pending ? contextOf(aneFfnModel.plannedBytes(aneFfnStart.maxAneUnits))
        : aneFfnStart.split
            ? contextOf(aneFfnModel.plannedBytes(
                  static_cast<uint32_t>(std::lround(mostShare(*aneFfnStart.split) * aneFfnModel.units))))
            : contextOf(0);
    std::cout << "ane_ffn_context=" << aneFfnStart.outcome.context
              << " no_ane_context=" << aneFfnStart.outcome.contextWithout << " checks_context=" << checksContext
              << '\n';
    require((aneFfnStart.outcome.kind == engine::AneFfnOutcome::Kind::Refused ||
             aneFfnStart.outcome.context == automaticContext) &&
                aneFfnStart.outcome.contextWithout == contextOf(0),
            "the automatic context is not the plan's with the split the start runs");
    std::unique_ptr<ops::AneFfn> aneFfn = std::move(aneFfnStart.split);
    require(!aneFfn || aneFfn->allocatedBytes() <= aneFfnStart.plan->breakdown().aneFfnBytes,
            "the Neural Engine split allocated more than its plan");
    AllocationFault allocationFault;
    const metal::AllocationAdmission admission =
        [admit = governed, &allocationFault, &backend](
            uint64_t bytes, const std::function<void()> &allocate)
            -> metal::AllocationResult {
          if (bytes > allocationFault.remainingBytes)
            return metal::AllocationFailure::EngineBudget;
          if (allocationFault.remaining == 0) {
            if (allocationFault.throwAfterAllocation) {
              require(static_cast<bool>(admit(bytes, allocate)),
                      "test allocation unexpectedly exceeded real budget");
              throw std::runtime_error("injected image allocation");
            }
            return metal::AllocationFailure::EngineBudget;
          }
          if (allocationFault.remaining > 0)
            --allocationFault.remaining;
          // An admission spends what it allocates.
          const uint64_t before = backend.memoryStats().allocatedBytes;
          if (const metal::AllocationResult result = admit(bytes, allocate); !result)
            return result;
          allocationFault.remainingBytes -=
              backend.memoryStats().allocatedBytes - before;
          return {};
        };
    kv::PageStorage pages(backend, governed, kvLayout, pageCount, extentPages);
    // The oracle's requests address pages directly, without a pool, so every
    // extent is allocated up front.
    for (uint32_t extent = 0; extent < pageCount / extentPages; ++extent)
      require(static_cast<bool>(pages.allocateExtent(extent)),
              "oracle KV extent is unavailable");
    // A disk tier of two states' slots, which a state read back from the
    // disk restores through (requireCacheHitMatchesCold).
    const uint64_t stateSlotBytes = model::SlotFile::slotBytesFor(stateLayout.cachedBytes());
    model::QwenStateStorage states(
        backend, admission, model.stateLayout(stateFormat, !exactCachedStates),
        std::make_shared<model::SlotFile>(stateSlotBytes, std::make_shared<model::DiskBudget>(2 * stateSlotBytes)));
    model::RuntimeContext context{backend, model, pages, states, operators, aneFfn.get()};
    context.lanes = lanes;
    // The checks compare runs of one schedule bit for bit, which a draft's
    // block a lane (--verify-rows all) keeps comparable on a MoE target: the
    // rows --verify-rows auto chooses follow the costs the start measured and
    // the acceptance of the cycles before them, and a MoE row's result the
    // rows that share its expert tiles. Its cycles are checked on a runtime of
    // their own (requireBudgetedCyclesAreWellFormed).
    context.verifyRows = model::VerifyRows::All;
    require(executorPlan.sharedDecodePlannedAllocatedBytes <=
                std::numeric_limits<uint64_t>::max() -
                    executorPlan.sharedPrefillPlannedAllocatedBytes,
            "oracle runtime arena reservation overflows");
    const uint64_t arenaBytes = executorPlan.sharedPrefillPlannedAllocatedBytes +
                                executorPlan.sharedDecodePlannedAllocatedBytes;
    std::optional<model::Runtime> runtime;
    const metal::AllocationResult arenas =
        governedFor(governor, "the runtime arenas")(arenaBytes, [&] { runtime.emplace(context); });
    require(static_cast<bool>(arenas),
            "oracle runtime arenas exceed the oracle Metal budget");
    if (warmupEosOnly) {
      // The fixture builds its own runtimes one at a time in the admitted
      // runtime's place, outside the admission, so its failures are its own.
      runtime.reset();
      warmupEos(context, model);
      return 0;
    }
    // A pending split is set up as a start sets it up: once the runtime has
    // prefilled a full chunk on the GPU alone, whose GPU time gives the
    // mixer, on the runtime's own prefill buffers, which then takes it.
    if (pending) {
      const double before = runtime->telemetry().totalPrefillGpuSeconds;
      static_cast<void>(runtime->warmupPrefill(ops::AneFfn::kMaximumRows));
      const double prefillMilliseconds = 1000.0 * (runtime->telemetry().totalPrefillGpuSeconds - before);
      engine::AneFfnTiming timing;
      timing.buffers = [&](const engine::AneFfnTiming::Use &use) { runtime->withPrefillFfn(use); };
      engine::AneFfnFinished finished = engine::finishAneFfn(
          engine::aneFfnModel(backend, model, operators, format, "model-runtime-oracle " SPLASH_BUILD_ID, timing),
          aneFfnStart, prefillMilliseconds, {});
      std::cout << "ane_ffn_finished=" << engine::aneFfnOutcomeName(finished.outcome.kind) << ' '
                << finished.outcome.reason << '\n';
      require(finished.outcome.kind != engine::AneFfnOutcome::Kind::Unavailable,
              "the Neural Engine split is unavailable: " + finished.outcome.reason);
      require(finished.outcome.context == aneFfnStart.outcome.context,
              "setting the split up changed the context the start's plan holds");
      aneFfn = std::move(finished.split);
      require(!aneFfn || aneFfn->allocatedBytes() <= aneFfnStart.plan->breakdown().aneFfnBytes,
              "the Neural Engine split allocated more than its plan");
      runtime->setAneFfn(aneFfn.get());
      clearWarmupRunway(pages, lanes);
    }
    std::cout << "ane_ffn_share=" << (aneFfn ? mostShare(*aneFfn) : 0.0)
              << " ane_ffn_minimum_rows=" << (aneFfn ? aneFfn->minimumRows() : 0) << '\n';
    model::Runtime &executor = *runtime;
    // The scheduler plans no unit below the split's least chunk, where the GPU
    // alone runs the FFN (model::CommandLimits::minimumUnitRows).
    require(executor.commandLimits().minimumUnitRows == (aneFfn ? aneFfn->minimumRows() : 1u),
            "the runtime's least unit rows are not the Neural Engine split's least chunk");
    // Warmup runs on the KV runway and never allocates: without it, after
    // actual state activation, warmupPrefill fails and cleans up.
    pages.releaseExtent(0);
    {
      const uint64_t beforeWarmupRows = executor.telemetry().targetPrefillRows;
      const uint64_t beforeCommands =
          BackendInstrumentation::submittedCommands(backend);
      rejects([&] { static_cast<void>(executor.warmupPrefill(1)); },
              "is outside the startup runway", "real warmup ran without its KV runway");
      require(!states.metadata(0).assigned() &&
                  executor.telemetry().targetPrefillRows == beforeWarmupRows &&
                  BackendInstrumentation::submittedCommands(backend) ==
                      beforeCommands,
              "a refused warmup executed or leaked work");
    }
    require(static_cast<bool>(pages.allocateExtent(0)),
            "warmup runway fixture failed to recover its KV extent");
    while (states.releaseOneIdle(false)) {
    }
    // Where experts run the bf16 passes, an expert's only tile of at most GGUF_COLUMN_ROWS rows runs the column tile,
    // which sums in another order than the matrix and staged tiles (metal/abi/MoE.h, moe_column_tile): a row's expert
    // output follows how many rows of its command route there. Commands whose later rows differ, as a captured
    // state's command's do, so leave the rows before them alike only with every expert tile staged.
    const model::QwenTargetGeometry targetGeometry = model::RuntimeGeometry::from(model, format, stateFormat).target;
    const bool expertTilesFollowRoutes =
        targetGeometry.ffnKind == model::QwenFfnKind::SparseMoe && !targetGeometry.moeInt8Experts;
    if (siblingsOnly) {
      if (expertTilesFollowRoutes)
        requireStatesCapturedInsideCommands(executor, pages, states, aneFfn.get(), targetTokens->samplingSeed);
      requirePathsIgnoreTheirSiblings(executor, backend, pages, model.descriptor, targetTokens->samplingSeed, states);
      std::cout << "PASS model-runtime-oracle scope=siblings-only model=" << model.name()
                << " (a branched lane's path computes what it computes whatever its tree's other rows hold"
                << (expertTilesFollowRoutes ? ", and states captured inside commands leave the rows before them alike"
                                            : "")
                << ", every expert tile on the staged tile)\n";
      return 0;
    }
    if (burstOnly) {
      requireWeightReadsAreTheStoresAlone(executor, model, targetTokens->productionSeed);
      requireBurstLookupIsVerified(executor, states, model, targetTokens->samplingSeed, burstCrossScheduleBitEquality);
      std::cout << "PASS model-runtime-oracle scope=burst-only model=" << model.name() << '\n';
      return 0;
    }
    // The engine refuses image requests to a model without vision before they
    // reach the runtime, which treats one as a broken invariant.
    if (model.descriptor.hasVision()) {
      requireAtomicImageAdmission(executor, backend, states, model, allocationFault);
      requireImageRowsAfterReclaim(executor, backend, states, model, allocationFault);
      requireRepeatedImagePlacements(executor, backend, states, allocationFault);
      requireConcurrentRequestsShareOneEncode(executor, backend);
      requireNonFiniteChunkLeavesItsImageToEncode(executor, pages, states, backend);
      requireSuspendedLaneKeepsItsRows(executor, backend);
      requireInjectedRowsBecomeReclaimable(executor, backend);
      requireCoveredImagesAreNotStaged(executor, backend, states);
      requireRefusedStartKeepsItsRows(executor, backend, states, model, allocationFault);
      requirePoolReleaseTakesOneUnit(executor, backend, model);
      requireEncoderFitsItsImages(executor, backend, model, allocationFault);
      requireReplayPointKeepsItsImageRows(executor, backend);
      requireCapturedStateKeepsItsImageRows(executor, backend);
      requireImageRegistryKeepsOnlyHeldRows(executor);
    } else {
      require(!imagesOnly, "--images-only needs a model that serves vision");
      std::cout << "image scenarios: skipped, the model serves text only\n";
    }
    if (imagesOnly) {
      std::cout << "PASS model-runtime-oracle scope=images-only model=" << model.name()
                << " (admission rollback, chunk reclaim, cache-only budget, mixed/repeated images,"
                   " shared, suspended and injected rows, rows a failed chunk encoded,"
                   " covered images, refused starts,"
                   " one unit per pool release, replay point and captured state rows,"
                   " registry entries of rows nothing holds)\n";
      return 0;
    }

    requireWeightReadsAreTheStoresAlone(executor, model, targetTokens->productionSeed);
    const std::vector<uint32_t> &samplingSeedTokens = targetTokens->samplingSeed;
    if (prefillGroupsOnly) {
      requirePrefillGroupMatchesItsChunks(executor, pages, states, samplingSeedTokens,
                                          model.descriptor.hasVision());
      requirePrefillPassesMatchWhole(executor, pages, states, samplingSeedTokens, model.descriptor.hasVision());
      std::cout << "PASS model-runtime-oracle scope=prefill-groups-only model=" << model.name()
                << " (a prefill group leaves what its chunks' commands leave, and in passes what it leaves "
                   "whole)\n";
      return 0;
    }
    if (thinkingOnly) {
      requireThinkingBudgetClosesThinking(executor);
      requireThinkingBudgetKeepsLookupChains(executor);
      requireConstrainedThinkingEndWaitsForItsMask(executor);
      requireSelfOpeningThinkingBudgetCapsEveryBlock(executor);
      requireHeaderThinkingBudget(executor);
      requireThinkingEndVerifiesItsTokens(executor, model);
      std::cout << "PASS model-runtime-oracle scope=thinking-only model=" << model.name()
                << " (thinking budgets close, keep lookup chains, wait for a mask, cap blocks a model opens "
                   "itself or at a header, and verify their end)\n";
      return 0;
    }
    // A natural token pattern: a run of zero tokens can make the target select
    // a stop token right after prefill, which leaves no decode cycle to test.
    std::vector<uint32_t> prompt128(128);
    for (uint32_t index = 0; index < prompt128.size(); ++index)
      prompt128[index] = samplingSeedTokens[index % samplingSeedTokens.size()];
    std::vector<uint32_t> prompt129 = prompt128;
    prompt129.push_back(samplingSeedTokens[128 % samplingSeedTokens.size()]);
    const std::vector<uint32_t> pageTable = pageRange(0, 8);
    EngineRequest request = makeRequest(1, prompt128, 16);
    beginCold(executor, request, 0);
    prefillChunk(executor, 1, 0, prompt128, pageTable);
    require(states.metadata(0).lengths.targetTokens == 128 &&
                states.metadata(0).lengths.hasCompleteDraftWindow(
                    model::ExecutionLimits::draftContextTokens),
            "prefill state length mismatch");

    const uint64_t predictedPromptSnapshotBytes =
        states.layout().cachedBytes();
    std::shared_ptr<const CompositeState> promptSnapshot =
        executor.snapshot(1);
    require(promptSnapshot != nullptr,
            "prompt snapshot allocation failed");
    require(promptSnapshot->bytes() <= predictedPromptSnapshotBytes,
            "prompt snapshot exceeded preflight prediction");

    const uint64_t beforeFirstDecode =
        BackendInstrumentation::submittedCommands(backend);
    ModelStepResult decoded = decodeOne(executor, 1, 128, pageTable);
    require(BackendInstrumentation::submittedCommands(backend) ==
                beforeFirstDecode + 1,
            "speculative verify and commit were not one Metal command");
    require(!decoded.outputTokens.empty(), "decode produced no tokens");
    require(states.metadata(0).lengths.targetTokens ==
                    128 + decoded.outputTokens.size() &&
                states.metadata(0).lengths.hasCompleteDraftWindow(
                    model::ExecutionLimits::draftContextTokens),
            "decode committed length mismatch");

    std::cout << "TOKENS";
    for (uint32_t token : decoded.outputTokens) {
      std::cout << ' ' << token;
    }
    std::cout << "\naccepted=" << decoded.acceptedDraftTokens
              << " drafted=" << decoded.draftedTokens
              << " target_length=" << states.metadata(0).lengths.targetTokens
              << '\n';
    const model::ModelTelemetry telemetry = executor.telemetry();
    std::cout << "prefill_wall_seconds=" << telemetry.lastPrefillWallSeconds
              << " decode_cycle_wall_seconds="
              << telemetry.lastDecodeWallSeconds << '\n';

    // The runtime builds every policy kernel when it is constructed: after
    // a greedy first token and verify, a sampled, penalized request's
    // compile nothing more.
    {
      const size_t pipelines = BackendInstrumentation::cachedPipelines(backend);
      EngineRequest sampled = makeRequest(2, prompt128, 16);
      sampled.sampling = {
          .temperature = 1.0F, .topP = 0.95F, .topK = 0, .seed = 4242};
      sampled.sampling.minP = 0.05F;
      sampled.sampling.repetitionPenalty = 1.1F;
      sampled.sampling.presencePenalty = 0.5F;
      sampled.sampling.frequencyPenalty = 0.5F;
      beginCold(executor, sampled, 1);
      const std::vector<uint32_t> sampledPages = pageRange(8, 8);
      static_cast<void>(firstStep(
          executor, prefillChunk(executor, 2, 0, prompt128, sampledPages), 2,
          128, sampledPages));
      require(BackendInstrumentation::cachedPipelines(backend) == pipelines,
              "a sampled, penalized request compiled a pipeline the runtime "
              "had not built at construction");
      executor.end(2);
    }

    executor.end(1);
    EngineRequest reusedId = makeRequest(1, {1}, 1);
    beginCold(executor, reusedId, 0);
    executor.end(1);
    requireStepScratchComesBackWhole(executor, backend, prompt128, pageTable);

    // Direct score-only prefill: raw final-position logits, no sampling or
    // decode. The greedy first generated token must be the max among options.
    {
      const uint32_t greedy = decoded.outputTokens.front();
      const uint32_t otherA = greedy == 1 ? 2u : 1u;
      const uint32_t otherB = greedy == 7 ? 8u : 7u;
      EngineRequest scored = makeRequest(99, prompt128, 0);
      scored.scoreTokens = {greedy, otherA, otherB};
      beginCold(executor, scored, 0);
      ModelStepResult scoredResult =
          prefillChunk(executor, 99, 0, prompt128, pageTable);
      require(scoredResult.finished && scoredResult.outputTokens.empty() &&
                  scoredResult.scoreLogits.size() == 3,
              "score prefill did not return ordered logits without tokens");
      for (float logit : scoredResult.scoreLogits)
        require(std::isfinite(logit), "score logit is not finite");
      require(scoredResult.scoreLogits[0] >= scoredResult.scoreLogits[1] &&
                  scoredResult.scoreLogits[0] >= scoredResult.scoreLogits[2],
              "greedy decode token is not the maximum scored logit");
      rejects([&] { decodeOne(executor, 99, 128, pageTable); },
              "decode request has no current anchor", "score request allowed a decode step");
      executor.end(99);
    }
    requireBurstLookupIsVerified(executor, states, model, samplingSeedTokens, burstCrossScheduleBitEquality);
    requireNonFiniteRowFailsOnlyItsLane(executor, pages, states, backend,
                                        samplingSeedTokens, prompt128);
    requireConstrainedLaneTakesTheMasksItAskedFor(executor, model.descriptor, samplingSeedTokens);
    requireForcedChainGrowsNoTree(executor, model.descriptor, samplingSeedTokens);
    requireForcedChainGrowsNoTree(executor, model.descriptor, samplingSeedTokens, 0.0F);
    requireForcedChainGrowsNoTree(executor, model.descriptor, samplingSeedTokens, 0.7F);
    requireGrammarChainsAreVerified(executor, model.descriptor, samplingSeedTokens);
    requireThinkingBudgetClosesThinking(executor);
    requireThinkingBudgetKeepsLookupChains(executor);
    requireConstrainedThinkingEndWaitsForItsMask(executor);
    requireSelfOpeningThinkingBudgetCapsEveryBlock(executor);
    requireHeaderThinkingBudget(executor);
    requireCyclesVerifyTheirOutputLeft(executor);
    requireConstrainedFirstTokensKeepTheirLanes(executor);
    requireThinkingEndVerifiesItsTokens(executor, model);
    if (expertTilesFollowRoutes)
      std::cout << "states_captured_inside_commands=SKIP (the --siblings-only run checks them)\n";
    else
      requireStatesCapturedInsideCommands(executor, pages, states, aneFfn.get(), samplingSeedTokens);
    requireCapturesOutliveTheirItems(executor, states, samplingSeedTokens);
    requireDecodeCaptureMatchesTheLane(executor, states, samplingSeedTokens);
    requireCaptureInsideItsPathMatchesExactRows(executor, states, samplingSeedTokens);
    requireCacheHitMatchesCold(executor, samplingSeedTokens, model.descriptor.capabilities.vocabularySize,
                               exactCachedStates);
    requireWindowedRestoreMatchesCold(executor, kvLayout, samplingSeedTokens,
                                      model.descriptor.capabilities.vocabularySize);
    requireReplyStateMatchesCold(executor, states, samplingSeedTokens, model.descriptor);
    requirePrefillGroupMatchesItsChunks(executor, pages, states, samplingSeedTokens,
                                        model.descriptor.hasVision());
    requirePrefillPassesMatchWhole(executor, pages, states, samplingSeedTokens, model.descriptor.hasVision());
    requireBatchedLanesMatchReordered(executor, states, samplingSeedTokens, withRevision);
    requirePromptEndsShareOneHead(executor, samplingSeedTokens);
    requireConstrainedLaneSharesDecode(executor, states, model.descriptor, samplingSeedTokens);
    requireDecodedIndexMatchesPrefill(executor, pages, states, samplingSeedTokens);


    // Compare the active GDN state from one 16-row chunk and two M8 commits
    // within the numerical tolerance below. Their next-token decisions are
    // diagnostic because the command partitions round differently. A BF16
    // state is also rounded where the first commit stores it, which the rows
    // after it carry through the model, and a mixture of experts amplifies
    // (convolution cosine 0.998 on the 35B): its bound is looser, and the FP32
    // run holds the partition itself to the tight one. A sparse MoE target's
    // partitions take the looser bound too where their expert tiles summed the
    // rows in other orders (an expert's tile of few rows runs the column tile,
    // moe_column_tile), which leaves the KV the two wrote unlike: 0.998 again
    // on the 35B's UD-Q2_K_XL (12-core M6) and 0.9987 on its UD-Q4_K_M
    // (20-core M5 Pro) with an FP32 state.
    const std::vector<uint32_t> prompt16(samplingSeedTokens.begin(), samplingSeedTokens.begin() + 16);
    const std::vector<uint32_t> baselinePages{8};
    const std::vector<uint32_t> partitionedPages{9};
    EngineRequest chunkBaseline = makeRequest(50, prompt16, 2);
    EngineRequest partitioned = makeRequest(51, prompt16, 2);
    beginCold(executor, chunkBaseline, 2);
    ModelStepResult baselinePrefill =
        prefillChunk(executor, 50, 0, prompt16, baselinePages);
    beginCold(executor, partitioned, 3);
    prefillChunk(executor, 51, 0,
                 std::span<const uint32_t>(prompt16).first(8),
                 partitionedPages);
    ModelStepResult partitionedPrefill =
        prefillChunk(executor, 51, 8,
                     std::span<const uint32_t>(prompt16).subspan(8, 8),
                     partitionedPages);

    const model::QwenLaneMetadata &baselineMetadata = states.metadata(2);
    const model::QwenLaneMetadata &partitionedMetadata = states.metadata(3);
    bool partitionKvAlike = true;
    {
      const auto left = pages.spans(baselinePages[0]), right = pages.spans(partitionedPages[0]);
      for (size_t tensor = 0; tensor < left.size() && partitionKvAlike; ++tensor)
        partitionKvAlike = left[tensor].size() == right[tensor].size() &&
                           std::memcmp(left[tensor].data(), right[tensor].data(), left[tensor].size()) == 0;
    }
    const bool sparseMoe = std::visit(
        [](const auto &weights) { return weights.layout.ffnKind == model::QwenFfnKind::SparseMoe; }, model.target);
    require(baselineMetadata.lengths == partitionedMetadata.lengths &&
                baselineMetadata.lengths.targetTokens == prompt16.size(),
            "partitioned prefill logical state diverged");
    const model::GdnStateLayout &gdnLayout = states.layout().target;
    const bool bfloatState = gdnLayout.format == ops::GdnStateFormat::BFloat16;
    const Similarity convolution =
        compareBfloat(convolutionHalf(backend, states.current(2), gdnLayout),
                      convolutionHalf(backend, states.current(3), gdnLayout));
    const metal::MetalBuffer baselineRecurrent = recurrentHalf(backend, states.current(2), gdnLayout),
                             partitionedRecurrent = recurrentHalf(backend, states.current(3), gdnLayout);
    const Similarity recurrent = bfloatState ? compareBfloat(baselineRecurrent, partitionedRecurrent)
                                             : compareFloat(baselineRecurrent, partitionedRecurrent);
    std::cout
        << "partition_equivalence conv_cos=" << convolution.cosine
        << " parity=" << baselineMetadata.activeParity << '/'
        << partitionedMetadata.activeParity
        << " conv_norms=" << convolution.leftNorm << '/'
        << convolution.rightNorm << " partition_other_conv_norm="
        << compareBfloat(convolutionHalf(backend, states.current(2), gdnLayout),
                         convolutionHalf(backend, states.next(3), gdnLayout))
               .rightNorm
        << " recurrent_cos=" << recurrent.cosine
        << " recurrent_norms=" << recurrent.leftNorm << '/'
        << recurrent.rightNorm << " kv_alike=" << partitionKvAlike << '\n';
    const double bound = bfloatState || (sparseMoe && !partitionKvAlike) ? 0.99 : 0.999;
    require(convolution.cosine > bound && recurrent.cosine > bound,
            "partitioned prefill numerical state diverged");

    ModelStepResult baselinePending =
        firstStep(executor, std::move(baselinePrefill), 50,
                  prompt16.size(), baselinePages);
    ModelStepResult partitionedPending =
        firstStep(executor, std::move(partitionedPrefill), 51,
                  prompt16.size(), partitionedPages);
    std::cout << "partition_decisions tokens_equal="
              << (baselinePending.outputTokens == partitionedPending.outputTokens)
              << " baseline_rows=" << baselinePending.outputTokens.size()
              << " partitioned_rows=" << partitionedPending.outputTokens.size()
              << " accepted=" << baselinePending.acceptedDraftTokens << '/'
              << partitionedPending.acceptedDraftTokens << '\n';
    executor.end(50);
    executor.end(51);
    const Furthest branched =
        requireBranchedPathsMatchChains(executor, pages, model.descriptor, samplingSeedTokens, states, sparseMoe);
    // A routed target's lanes alone have no bound (requireMixedStepMatchesLanesAlone).
    const bool mixedKv = pages.layout().mixed();
    const double aloneBound = mixedKv ? 0.997 : bound;
    requireMixedStepMatchesLanesAlone(executor, backend, samplingSeedTokens,
                                      model.descriptor.capabilities.vocabularySize,
                                      sparseMoe ? std::nullopt : std::optional<double>(aloneBound), mixedKv);
    requireRowsOfNoLane(executor, samplingSeedTokens);

    // A reusable composite state contains no final hidden. A fresh
    // consumer must replay at least one complete input token; that replay
    // regenerates target hidden, performs the matching draft injection, and
    // selects the consumer's policy-specific anchor.
    std::vector<uint32_t> promptAligned(128);
    for (uint32_t index = 0; index < promptAligned.size(); ++index)
      promptAligned[index] = prompt16[index % prompt16.size()];
    std::vector<uint32_t> policyReplayPrompt = promptAligned;
    policyReplayPrompt.push_back(prompt16.front());
    const std::vector<uint32_t> policyPages = pageRange(10, 5);
    EngineRequest partitionedSampling = makeRequest(54, promptAligned, 1);
    partitionedSampling.sampling = {
        .temperature = 4.0F, .topP = 1.0F, .topK = 32, .seed = 8128};
    beginCold(executor, partitionedSampling, 0);
    prefillChunk(executor, 54, 0,
                 std::span<const uint32_t>(promptAligned).first(120),
                 policyPages);
    prefillChunk(executor, 54, 120,
                 std::span<const uint32_t>(promptAligned).subspan(120, 8),
                 policyPages);
    std::shared_ptr<const CompositeState> partitionedSamplingSnapshot =
        executor.snapshot(54);
    require(partitionedSamplingSnapshot != nullptr,
            "partitioned sampling snapshot allocation failed");
    executor.end(54);
    // A restore decodes the target state's codes, so after the replayed
    // token the restored lane and a cold lane whose state passed through the
    // same codes hold the same GDN cell and select the same anchor. Their
    // draft rings differ: a cached state keeps the 4-bit context window, from
    // which the restore computes them again, and a sampled cycle draws a
    // rejected proposal's correction from the target's distribution less the
    // draft's, so the cycle's later tokens may differ.
    EngineRequest restoredMicroSampling =
        makeRequest(55, policyReplayPrompt, 2);
    restoredMicroSampling.sampling = partitionedSampling.sampling;
    beginCold(executor, restoredMicroSampling, 0);
    restoreActivePrefix(executor, 55, policyReplayPrompt.size(),
                        promptAligned.size(), partitionedSamplingSnapshot);
    ModelStepResult restoredReplay = prefillChunk(
        executor, 55, promptAligned.size(),
        std::span<const uint32_t>(policyReplayPrompt).subspan(128, 1),
        policyPages);
    const std::vector<uint32_t> coldPolicyPages = pageRange(15, 5);
    EngineRequest coldMicroSampling = restoredMicroSampling;
    coldMicroSampling.id = 57;
    beginCold(executor, coldMicroSampling, 1);
    prefillChunk(executor, 57, 0,
                 std::span<const uint32_t>(policyReplayPrompt).first(120),
                 coldPolicyPages);
    prefillChunk(executor, 57, 120,
                 std::span<const uint32_t>(policyReplayPrompt).subspan(120, 8),
                 coldPolicyPages);
    decodeLane(states, 1);
    ModelStepResult coldReplay = prefillChunk(
        executor, 57, 128,
        std::span<const uint32_t>(policyReplayPrompt).subspan(128, 1),
        coldPolicyPages);
    require(bytesOf(states.current(0).stateBase) == bytesOf(states.current(1).stateBase),
            "one-token recurrent restore replay left another GDN state than "
            "cold prefill");
    const ModelStepResult restoredMicroSample = firstStep(
        executor, std::move(restoredReplay), 55, policyReplayPrompt.size(),
        policyPages);
    const ModelStepResult coldMicroSample = firstStep(
        executor, std::move(coldReplay), 57, policyReplayPrompt.size(),
        coldPolicyPages);
    require(!restoredMicroSample.outputTokens.empty() &&
                !coldMicroSample.outputTokens.empty() &&
                restoredMicroSample.outputTokens.front() ==
                    coldMicroSample.outputTokens.front(),
            "one-token recurrent restore replay selected another anchor than "
            "cold prefill");
    executor.end(55);
    executor.end(57);
    partitionedSamplingSnapshot.reset();

    const std::vector<uint32_t> prompt8(prompt16.begin(), prompt16.begin() + 8);
    const std::vector<uint32_t> constrainedPages{20};
    EngineRequest constrainedShort = makeRequest(56, prompt8, 1);
    constrainedShort.constraint = ConstraintMode::TokenMask;
    beginCold(executor, constrainedShort, 0);
    require(prefillChunk(executor, 56, 0, prompt8, constrainedPages)
                    .nextDecodeStage == DecodeStage::ApplyInitialMask,
            "constrained short prefill did not ask for its first mask");
    const std::array<uint32_t, 1> forcedMicroToken{106};
    provideMask(executor, 56, singletonMasks(forcedMicroToken));
    ModelStepResult forcedMicro =
        decodeOne(executor, 56, prompt8.size(), constrainedPages,
                  DecodeStage::ApplyInitialMask);
    require(forcedMicro.outputTokens ==
                std::vector<uint32_t>{forcedMicroToken.front()},
            "constrained short prefill final hidden is unusable");
    executor.end(56);

    // Every decode runs and verifies a draft block's eight rows a lane, its
    // anchor and the rows of its tree, and retains no more than its output
    // budget leaves. Compare each budgeted commit with a
    // constrained cycle that retains the same prefix, its masks walking its
    // tree down the committed path and rejecting every child of the path's
    // last row. The constrained request has the same budget, so it verifies
    // the same rows, which a MoE target's expert tiles group alike, and both
    // acceptance paths agree on the GDN cell, the retained rows and the exact
    // draft ring. Kernel tests cover the recurrence's FP64 accuracy; this
    // check does not mix prefill and decode summation orders, whose tiny
    // differences can amplify through the full model.
    std::string comparedCounts;
    for (uint32_t outputLimit = 2; outputLimit <= 8; ++outputLimit) {
      uint64_t id = 10 + outputLimit;
      EngineRequest variant = makeRequest(id, prompt129, outputLimit);
      beginCold(executor, variant, 0);
      restoreActivePrefix(executor, id, prompt129.size(), 128, promptSnapshot);
      ModelStepResult result = firstStep(
          executor,
          prefillChunk(executor, id, 128,
                       std::span<const uint32_t>(prompt129).subspan(128, 1),
                       pageTable),
          id, 129, pageTable);
      require(result.draftedTokens >= 1, "oracle prompt ended right after prefill");
      require(!result.outputTokens.empty() &&
                  result.outputTokens.size() <= outputLimit,
              "fixed DFlash-8 decode exceeded its output limit");
      require(result.acceptedDraftTokens <= result.draftedTokens,
              "fixed DFlash-8 acceptance accounting mismatch");
      const size_t stored =
          result.outputTokens.size() - result.outputTokensWithoutKv;
      require(stored >= 1 && states.metadata(0).lengths.targetTokens ==
                                 129 + stored,
              "fixed DFlash-8 state length mismatch");

      const uint64_t replayId = 100 + outputLimit;
      std::vector<uint32_t> replayPages = pageTable;
      // Composite snapshots exclude KV: share sealed history and give the
      // comparison its own writable page for the speculative suffix.
      replayPages[4] = 80;
      EngineRequest replayRequest = makeRequest(replayId, prompt129, outputLimit);
      replayRequest.constraint = ConstraintMode::TokenMask;
      beginCold(executor, replayRequest, 1);
      restoreActivePrefix(executor, replayId, prompt129.size(), 128,
                          promptSnapshot);
      require(prefillChunk(executor, replayId, 128,
                           std::span<const uint32_t>(prompt129).subspan(128, 1),
                           replayPages)
                      .nextDecodeStage == DecodeStage::ApplyInitialMask,
              "replay did not request its initial mask");
      const std::array<uint32_t, 1> firstAnchor{result.outputTokens.front()};
      provideMask(executor, replayId, singletonMasks(firstAnchor));
      static_cast<void>(decodeOne(executor, replayId, 129, replayPages,
                                  DecodeStage::ApplyInitialMask));
      auto pending =
          beginMaskedDecodeOne(executor, replayId, 129, replayPages);
      // Its mask request simulates the rows the replay verifies, the
      // budgeted cycle's: its anchor and its tree's rows, a draft's block.
      require(pending.maskRequests.size() == 1, "replay proposals were not exposed");
      const ModelMaskRequest &asked = pending.maskRequests[0];
      require(asked.simulationTokens.size() == model::StepCosts::kNarrowCap &&
                  result.draftedTokens + 1 == std::min<size_t>(asked.simulationTokens.size(), outputLimit),
              "the cycle verified other rows than a draft's block");
      const std::span<const uint32_t> path = std::span(result.outputTokens).first(stored);
      provideMask(executor, replayId,
                  pathMasks(asked, path, unlikeChildren(asked, pathRows(asked, path).back(), 101), 100));
      const auto replayed = finishMaskedDecode(std::move(pending));
      require(replayed.size() == 1 &&
                  replayed[0].acceptedDraftTokens == stored - 1 &&
                  replayed[0].outputTokens.size() -
                          replayed[0].outputTokensWithoutKv == stored &&
                  states.metadata(1).lengths.targetTokens == 129 + stored,
              "replay did not commit exactly the supplied prefix");
      requireCommittedStateIdentical(
          states, 0, 1, "fixed DFlash-8 retained=" + std::to_string(stored));
      comparedCounts += (comparedCounts.empty() ? "" : ",") + std::to_string(stored);
      executor.end(replayId);
      executor.end(id);
    }
    std::cout << "budget_mask_commits=PASS retained=" << comparedCounts << '\n';

    // The next cycle folds the rows a cycle retained into the cell it writes:
    // a budgeted lane and a masked lane that retain the same rows in two
    // cycles must then hold the same GDN cell, each folded from its own tape.
    {
      constexpr uint64_t id = 60, replayId = 160;
      EngineRequest budgeted = makeRequest(id, prompt129, 64);
      beginCold(executor, budgeted, 0);
      restoreActivePrefix(executor, id, prompt129.size(), 128, promptSnapshot);
      const ModelStepResult first = firstStep(
          executor,
          prefillChunk(executor, id, 128,
                       std::span<const uint32_t>(prompt129).subspan(128, 1),
                       pageTable),
          id, 129, pageTable);
      const uint64_t firstEnd = states.metadata(0).lengths.targetTokens;
      require(first.outputTokensWithoutKv == 0 &&
                  firstEnd == 129 + first.outputTokens.size(),
              "the budgeted lane's first cycle did not continue");
      const std::vector<uint8_t> beforeFold = bytesOf(states.current(0).stateBase);
      const ModelStepResult second =
          decodeOne(executor, id, firstEnd, pageTable);
      require(!second.outputTokens.empty() &&
                  second.outputTokensWithoutKv == 0,
              "the budgeted lane's second cycle did not continue");

      std::vector<uint32_t> replayPages = pageTable;
      replayPages[4] = 80;
      EngineRequest replayRequest = makeRequest(replayId, prompt129, 64);
      replayRequest.constraint = ConstraintMode::TokenMask;
      beginCold(executor, replayRequest, 1);
      restoreActivePrefix(executor, replayId, prompt129.size(), 128,
                          promptSnapshot);
      require(prefillChunk(executor, replayId, 128,
                           std::span<const uint32_t>(prompt129).subspan(128, 1),
                           replayPages)
                      .nextDecodeStage == DecodeStage::ApplyInitialMask,
              "continued replay did not request its initial mask");
      const std::array<uint32_t, 1> anchor{first.outputTokens.front()};
      provideMask(executor, replayId, singletonMasks(anchor));
      static_cast<void>(decodeOne(executor, replayId, 129, replayPages,
                                  DecodeStage::ApplyInitialMask));
      // A cycle's masks walk its tree down the budgeted lane's path, then
      // after the path's last row allow its next anchor, or else a token no
      // child of that row is, which ends the cycle's acceptance there.
      const auto replayCycle = [&](uint64_t start, const ModelStepResult &cycle,
                                   std::optional<uint32_t> next) {
        auto pending =
            beginMaskedDecodeOne(executor, replayId, start, replayPages);
        require(pending.maskRequests.size() == 1 &&
                    pending.maskRequests[0].simulationTokens.size() == 8,
                "continued replay proposals were not exposed");
        const ModelMaskRequest &asked = pending.maskRequests[0];
        const size_t rows = cycle.outputTokens.size();
        const uint32_t after = next ? *next : unlikeChildren(asked, pathRows(asked, cycle.outputTokens).back(), 101);
        provideMask(executor, replayId, pathMasks(asked, cycle.outputTokens, after, 100));
        const auto replayed = finishMaskedDecode(std::move(pending));
        require(replayed.size() == 1 && replayed[0].outputTokensWithoutKv == 0 &&
                    replayed[0].outputTokens == cycle.outputTokens &&
                    states.metadata(1).lengths.targetTokens == start + rows,
                "continued replay did not commit the budgeted lane's rows");
      };
      replayCycle(129, first, second.outputTokens.front());
      replayCycle(firstEnd, second, std::nullopt);
      requireCommittedStateIdentical(states, 0, 1, "continued second cycle");
      // A target without GDN layers keeps no rows to fold.
      const std::vector<uint8_t> folded = bytesOf(states.current(0).stateBase);
      require(folded.size() == beforeFold.size() && (beforeFold.empty() || folded != beforeFold),
              "the second cycle did not fold the first one's rows in");
      executor.end(replayId);
      executor.end(id);
    }

    // A Page32 composite state followed by one replayed token must equal a cold
    // run with the same 128+1 command partition, whose state passes through
    // the codes the composite state holds. The cold run goes first and leaves
    // the KV that both attend: the checks above have written the snapshot's own
    // pages again in longer commands, whose KV of the same tokens is only as
    // close as any two partitions' (Qwen4-35B-A3B's next tokens followed it).
    const std::vector<uint32_t> coldReplayPages = pageRange(21, 5);
    EngineRequest coldExtended = makeRequest(21, prompt129, 2);
    beginCold(executor, coldExtended, 0);
    prefillChunk(executor, 21, 0,
                 std::span<const uint32_t>(prompt129).first(128),
                 coldReplayPages);
    decodeLane(states, 0);
    ModelStepResult coldExtendedResult = firstStep(
        executor,
        prefillChunk(executor, 21, 128,
                     std::span<const uint32_t>(prompt129).subspan(128, 1),
                     coldReplayPages),
        21, 129, coldReplayPages);
    executor.end(21);

    EngineRequest extended = makeRequest(20, prompt129, 2);
    beginCold(executor, extended, 0);
    restoreActivePrefix(executor, 20, prompt129.size(), 128, promptSnapshot);
    ModelStepResult extendedResult = firstStep(
        executor,
        prefillChunk(executor, 20, 128,
                     std::span<const uint32_t>(prompt129).subspan(128, 1),
                     coldReplayPages),
        20, 129, coldReplayPages);
    require(!extendedResult.outputTokens.empty() &&
                states.metadata(0).lengths.targetTokens ==
                    129 + extendedResult.outputTokens.size() -
                        extendedResult.outputTokensWithoutKv,
            "one-token replay boundary failed");
    require(coldExtendedResult.outputTokens == extendedResult.outputTokens,
            "teacher-forced cached suffix diverged from cold prompt");
    executor.end(20);

    // Recurrent cache entries are policy-neutral. The consumer replays one
    // teacher-forced token, then selects from the regenerated final hidden
    // with its own sampling stream: its anchor is a cold run's whose state
    // passed through the entry's codes. The tokens
    // after the anchor come from draft rings the restore computed again from
    // the context window (compareCommittedSamples), so they are compared with
    // those of a second consumer, of a second producer's snapshot under
    // another policy, whose rings come from an equal context window.
    std::vector<uint32_t> samplingPrefix(128);
    for (uint32_t index = 0; index < samplingPrefix.size(); ++index) {
      samplingPrefix[index] =
          samplingSeedTokens[index % samplingSeedTokens.size()];
    }
    std::vector<uint32_t> samplingPrompt = samplingPrefix;
    samplingPrompt.push_back(samplingSeedTokens.front());
    const std::vector<uint32_t> samplingPages = pageRange(26, 5);
    EngineRequest samplingSource = makeRequest(30, samplingPrefix, 1);
    samplingSource.sampling = {
        .temperature = 4.0F, .topP = 1.0F, .topK = 32, .seed = 40106};
    beginCold(executor, samplingSource, 0);
    prefillChunk(executor, 30, 0,
                 std::span<const uint32_t>(samplingPrefix).first(120),
                 samplingPages);
    prefillChunk(executor, 30, 120,
                 std::span<const uint32_t>(samplingPrefix).subspan(120, 8),
                 samplingPages);
    std::shared_ptr<const CompositeState> samplingPromptSnapshot =
        executor.snapshot(30);
    require(samplingPromptSnapshot != nullptr,
            "sampling snapshot allocation failed");
    executor.end(30);

    EngineRequest replayedSampling = makeRequest(31, samplingPrompt, 2);
    replayedSampling.sampling = {
        .temperature = 4.0F, .topP = 1.0F, .topK = 32, .seed = 91199};
    beginCold(executor, replayedSampling, 0);
    restoreActivePrefix(executor, 31, samplingPrompt.size(), 128,
                        samplingPromptSnapshot);
    ModelStepResult replayedSample = firstStep(
        executor,
        prefillChunk(executor, 31, 128,
                     std::span<const uint32_t>(samplingPrompt).subspan(128, 1),
                     samplingPages),
        31, samplingPrompt.size(), samplingPages);
    require(!replayedSample.outputTokens.empty(),
            "replayed sampling hit did not emit an anchor");
    executor.end(31);

    const std::vector<uint32_t> coldSamplingPages = pageRange(31, 5);
    EngineRequest coldSampling = replayedSampling;
    coldSampling.id = 32;
    beginCold(executor, coldSampling, 0);
    prefillChunk(executor, 32, 0,
                 std::span<const uint32_t>(samplingPrompt).first(120),
                 coldSamplingPages);
    prefillChunk(executor, 32, 120,
                 std::span<const uint32_t>(samplingPrompt).subspan(120, 8),
                 coldSamplingPages);
    decodeLane(states, 0);
    ModelStepResult coldSample = firstStep(
        executor,
        prefillChunk(executor, 32, 128,
                     std::span<const uint32_t>(samplingPrompt).subspan(128, 1),
                     coldSamplingPages),
        32, samplingPrompt.size(), coldSamplingPages);
    require(!coldSample.outputTokens.empty() &&
                coldSample.outputTokens.front() == replayedSample.outputTokens.front(),
            "sampling restore replay did not select from the regenerated final hidden");
    executor.end(32);
    samplingPromptSnapshot.reset();

    EngineRequest otherSource = samplingSource;
    otherSource.id = 33;
    otherSource.sampling = {
        .temperature = 0.7F, .topP = 0.9F, .topK = 8, .seed = 27183};
    beginCold(executor, otherSource, 0);
    prefillChunk(executor, 33, 0,
                 std::span<const uint32_t>(samplingPrefix).first(120),
                 coldSamplingPages);
    prefillChunk(executor, 33, 120,
                 std::span<const uint32_t>(samplingPrefix).subspan(120, 8),
                 coldSamplingPages);
    std::shared_ptr<const CompositeState> otherSnapshot = executor.snapshot(33);
    require(otherSnapshot != nullptr, "sampling snapshot allocation failed");
    executor.end(33);
    EngineRequest otherReplay = replayedSampling;
    otherReplay.id = 34;
    beginCold(executor, otherReplay, 0);
    restoreActivePrefix(executor, 34, samplingPrompt.size(), 128, otherSnapshot);
    ModelStepResult otherSample = firstStep(
        executor,
        prefillChunk(executor, 34, 128,
                     std::span<const uint32_t>(samplingPrompt).subspan(128, 1),
                     coldSamplingPages),
        34, samplingPrompt.size(), coldSamplingPages);
    require(otherSample.outputTokens == replayedSample.outputTokens,
            "sampling restore replay reused producer policy state");
    executor.end(34);
    otherSnapshot.reset();

    const auto beforeConstrained = executor.telemetry();

    // The constraint handshake exposes the rows the cycle verifies: the
    // pending anchor and its tree's rows, a draft's block, whatever its
    // budget of two tokens leaves. The next mask therefore has a row before
    // the anchor and one after each of them.
    EngineRequest constrained = makeRequest(40, prompt129, 2);
    constrained.constraint = ConstraintMode::TokenMask;
    beginCold(executor, constrained, 0);
    restoreActivePrefix(executor, 40, prompt129.size(), 128, promptSnapshot);
    require(prefillChunk(executor, 40, 128,
                         std::span<const uint32_t>(prompt129).subspan(128, 1),
                         pageTable)
                    .nextDecodeStage == DecodeStage::ApplyInitialMask,
            "initial constrained anchor did not request empty simulation");
    const uint32_t anchorA = 100;
    std::array<uint32_t, 1> initialTokens{anchorA};
    std::vector<uint32_t> initialWords = singletonMasks(initialTokens);
    require(initialWords.size() == targetTokens->maskWords(),
            "empty simulation did not produce exactly one mask row");
    provideMask(executor, 40, initialWords);
    // The first token's selection drafts nothing and, with budget left,
    // emits nothing: the first cycle emits it.
    const ModelStepResult anchorSelection =
        decodeOne(executor, 40, 129, pageTable,
                  DecodeStage::ApplyInitialMask);
    require(anchorSelection.outputTokens.empty() &&
                anchorSelection.draftedTokens == 0 &&
                anchorSelection.nextDecodeStage == DecodeStage::Regular,
            "the first token's selection drafted or emitted a token");

    PendingMaskedDecode verify =
        beginMaskedDecodeOne(executor, 40, 129, pageTable);
    require(verify.maskRequests.size() == 1 &&
                verify.maskRequests[0].requestId == 40 &&
                verify.maskRequests[0].simulationTokens.size() == model::StepCosts::kNarrowCap &&
                verify.maskRequests[0].simulationTokens.front() == anchorA &&
                verify.ticket->ownsMaskWait(40),
            "constraint proposals were not exposed during target forward");
    const size_t verifySimulated = verify.maskRequests[0].simulationTokens.size();
    // A successor that no proposal is.
    const uint32_t nextB = unlikeChildren(verify.maskRequests[0], 0, 101);
    std::vector<uint32_t> verifyWords = pathMasks(verify.maskRequests[0], std::array{anchorA}, nextB, 103);
    require(verifyWords.size() == (verifySimulated + 1) * targetTokens->maskWords(),
            "the verify did not produce a mask row before its anchor and one after each row");
    provideMask(executor, 40, verifyWords);
    auto constrainedResults = finishMaskedDecode(std::move(verify));
    require(constrainedResults.size() == 1,
            "constrained overlap returned the wrong batch width");
    // The rejected proposals make the masked successor the next anchor; as
    // the last budgeted token it is emitted at once, without a KV row. The
    // cycle verified its anchor and its tree's rows.
    ModelStepResult constrainedFirst = std::move(constrainedResults[0]);
    require(constrainedFirst.nextDecodeStage == DecodeStage::Regular &&
                constrainedFirst.outputTokens ==
                    std::vector<uint32_t>{anchorA, nextB} &&
                constrainedFirst.outputTokensWithoutKv == 1 &&
                !constrainedFirst.finished &&
                constrainedFirst.draftedTokens == std::min<size_t>(verifySimulated, 2) - 1 &&
                constrainedFirst.acceptedDraftTokens == 0,
            "constrained verify mask offset is incorrect");
    executor.end(40);

    // Accept the proposals down a path of the tree the cycle grew and reject
    // the others. Whatever its budget of four tokens leaves, the cycle
    // verifies a draft's block, seven proposals, the draft's largest
    // estimates after an anchor the target did not choose, so the tree's
    // shape is the machine's. Where the tree holds a row two deep the path is
    // the first one's: the cycle accepts its two proposals, its masks reject
    // the third, and the successor they select, the budget's last token, is
    // emitted at once without a KV row. Else it is the anchor's first
    // child's, whose successor the next cycle would emit. The mask request
    // simulates the tree after its anchor; the verified rows are counted only
    // after target verification.
    EngineRequest perfectConstraint = makeRequest(44, prompt129, 4);
    perfectConstraint.constraint = ConstraintMode::TokenMask;
    beginCold(executor, perfectConstraint, 0);
    restoreActivePrefix(executor, 44, prompt129.size(), 128, promptSnapshot);
    require(prefillChunk(executor, 44, 128,
                         std::span<const uint32_t>(prompt129).subspan(128, 1),
                         pageTable)
                    .nextDecodeStage == DecodeStage::ApplyInitialMask,
            "perfect constrained accounting skipped its initial mask");
    const uint32_t perfectAnchor = 120;
    std::array<uint32_t, 1> perfectInitialTokens{perfectAnchor};
    provideMask(executor, 44, singletonMasks(perfectInitialTokens));
    static_cast<void>(decodeOne(executor, 44, 129, pageTable,
                                DecodeStage::ApplyInitialMask));
    PendingMaskedDecode perfectPending =
        beginMaskedDecodeOne(executor, 44, 129, pageTable);
    require(perfectPending.maskRequests.size() == 1,
            "perfect constraint did not overlap its mask request");
    const ModelMaskRequest &perfectAsked = perfectPending.maskRequests[0];
    const std::vector<uint32_t> perfectDepths = maskDepths(perfectAsked);
    const size_t perfectSimulated = perfectAsked.simulationTokens.size();
    require(perfectAsked.simulationTokens.front() == perfectAnchor &&
                perfectSimulated == model::StepCosts::kNarrowCap,
            "perfect constraint's cycle verifies other rows than a draft's block");
    // The tree's first row two deep, or without one its first proposal, and
    // the tokens down to it from the anchor's.
    const auto perfectLast = static_cast<uint32_t>(
        std::ranges::find(perfectDepths, std::min(std::ranges::max(perfectDepths), 2U)) - perfectDepths.begin());
    std::vector<uint32_t> perfectPath{perfectAsked.simulationTokens[perfectLast]};
    for (uint32_t row = perfectLast; row;) {
      row = perfectAsked.parents[row];
      perfectPath.insert(perfectPath.begin(), perfectAsked.simulationTokens[row]);
    }
    provideMask(executor, 44,
                pathMasks(perfectAsked, perfectPath,
                          unlikeChildren(perfectAsked, pathRows(perfectAsked, perfectPath).back(), 121), 123));
    auto perfectResults = finishMaskedDecode(std::move(perfectPending));
    require(perfectResults.size() == 1,
            "perfect constrained overlap returned the wrong width");
    ModelStepResult perfectResult = std::move(perfectResults[0]);
    // The cycle commits its path, and after two proposals the successor too.
    const size_t perfectAccepted = perfectPath.size() - 1;
    const size_t perfectEmitted = perfectAccepted == 2 ? 1 : 0;
    require(perfectResult.nextDecodeStage == DecodeStage::Regular &&
                perfectResult.outputTokens.size() == perfectPath.size() + perfectEmitted &&
                std::equal(perfectPath.begin(), perfectPath.end(), perfectResult.outputTokens.begin()) &&
                perfectResult.outputTokensWithoutKv == perfectEmitted &&
                perfectResult.draftedTokens == std::min<size_t>(perfectSimulated, 4) - 1 &&
                perfectResult.acceptedDraftTokens == perfectAccepted,
            "constrained acceptance did not report its path's " + std::to_string(perfectAccepted) + " of the " +
                std::to_string(perfectSimulated - 1) + " proposals it verified");
    std::cout << "constrained_path proposals=" << perfectSimulated - 1 << " accepted=" << perfectAccepted << '\n';
    executor.end(44);

    EngineRequest alternateConstraint = makeRequest(41, prompt129, 1);
    alternateConstraint.constraint = ConstraintMode::TokenMask;
    beginCold(executor, alternateConstraint, 0);
    restoreActivePrefix(executor, 41, prompt129.size(), 128, promptSnapshot);
    require(prefillChunk(executor, 41, 128,
                         std::span<const uint32_t>(prompt129).subspan(128, 1),
                         pageTable)
                    .nextDecodeStage == DecodeStage::ApplyInitialMask,
            "second exact constrained hit skipped initial mask");
    const uint32_t anchorC = 105;
    std::array<uint32_t, 1> alternateTokens{anchorC};
    provideMask(executor, 41, singletonMasks(alternateTokens));
    ModelStepResult alternateOutput =
        decodeOne(executor, 41, 129, pageTable,
                  DecodeStage::ApplyInitialMask);
    require(!alternateOutput.finished &&
                alternateOutput.outputTokensWithoutKv == 1 &&
                alternateOutput.outputTokens ==
                    std::vector<uint32_t>{anchorC} &&
                anchorC != anchorA,
            "exact prefix reused the producer constraint decision");
    executor.end(41);

    // A B2 constrained cycle keeps both lanes reserved while host grammar
    // work overlaps the target forward. No proposal/logit state is copied to
    // a different arena lane between draft and commit. One B2 plan selects
    // both lanes' first tokens under their masks; each lane's first cycle
    // runs alone and the B2 cycle continues both.
    EngineRequest crossLane0 = makeRequest(42, prompt129, 3);
    crossLane0.constraint = ConstraintMode::TokenMask;
    crossLane0.sampling = {
        .temperature = 4.0F, .topP = 1.0F, .topK = 32, .seed = 7001};
    EngineRequest crossLane1 = crossLane0;
    crossLane1.id = 43;
    crossLane1.sampling.seed = 7002;
    beginCold(executor, crossLane0, 0);
    restoreActivePrefix(executor, 42, prompt129.size(), 128, promptSnapshot);
    beginCold(executor, crossLane1, 1);
    restoreActivePrefix(executor, 43, prompt129.size(), 128, promptSnapshot);
    const std::vector<uint32_t> crossPages0{0, 1, 2, 3, 36};
    const std::vector<uint32_t> crossPages1{0, 1, 2, 3, 37};
    BatchPlan crossReplayPlan{.kind = WorkKind::Prefill,
                              .items = {{42, 1}, {43, 1}},
                              .decodeStage = DecodeStage::Regular};
    std::array<ModelBatchItem, 2> crossReplayItems{
        withRevision({.requestId = 42, .logicalPosition = 128, .tokenCount = 1,
                      .pageTable = crossPages0}),
        withRevision({.requestId = 43, .logicalPosition = 128, .tokenCount = 1,
                      .pageTable = crossPages1})};
    const auto crossReplayToken =
        std::span<const uint32_t>(prompt129).subspan(128, 1);
    crossReplayItems[0].inputTokens = crossReplayToken;
    crossReplayItems[1].inputTokens = crossReplayToken;
    auto crossReplay = executor.prefill(crossReplayPlan, crossReplayItems);
    require(crossReplay.size() == 2 &&
                crossReplay[0].consumedPromptTokens == 1 &&
                crossReplay[1].consumedPromptTokens == 1 &&
                crossReplay[0].nextDecodeStage ==
                    DecodeStage::ApplyInitialMask &&
                crossReplay[1].nextDecodeStage ==
                    DecodeStage::ApplyInitialMask,
            "B2 recurrent restore did not replay one complete token");
    const std::array<uint32_t, 2> crossAnchors{110, 111};
    provideMask(executor, 42, singletonMasks(std::span(crossAnchors).first(1)));
    provideMask(executor, 43, singletonMasks(std::span(crossAnchors).last(1)));
    const BatchPlan crossInitialPlan{.kind = WorkKind::Decode,
                                     .items = {{42, 0}, {43, 0}},
                                     .decodeStage = DecodeStage::ApplyInitialMask};
    const std::vector<ModelBatchItem> crossItems{
        withRevision({.requestId = 42, .logicalPosition = 129, .pageTable = crossPages0}),
        withRevision({.requestId = 43, .logicalPosition = 129, .pageTable = crossPages1})};
    const auto crossInitial = executor.decode(crossInitialPlan, crossItems);
    require(crossInitial.size() == 2 && crossInitial[0].outputTokens.empty() &&
                crossInitial[1].outputTokens.empty() &&
                crossInitial[0].nextDecodeStage == DecodeStage::Regular &&
                crossInitial[1].nextDecodeStage == DecodeStage::Regular,
            "a B2 plan did not select both lanes' first tokens");
    // Each lane's first cycle keeps its anchor; the masked successor, which
    // rejects every proposal after it, becomes its next anchor.
    std::array<uint32_t, 2> crossNext{};
    for (uint32_t lane = 0; lane < 2; ++lane) {
      const uint64_t id = 42 + lane;
      PendingMaskedDecode initial = beginMaskedDecodeOne(
          executor, id, 129, lane ? crossPages1 : crossPages0);
      // Its anchor and its tree's rows, a draft's block, whatever its budget
      // of three tokens leaves.
      require(initial.maskRequests.size() == 1 &&
                  initial.maskRequests[0].simulationTokens.size() == model::StepCosts::kNarrowCap &&
                  initial.maskRequests[0].simulationTokens.front() ==
                      crossAnchors[lane],
              "B1 initial constrained cycle did not draft from its anchor");
      crossNext[lane] = unlikeChildren(initial.maskRequests[0], 0, 112);
      provideMask(executor, id,
                  pathMasks(initial.maskRequests[0], std::array{crossAnchors[lane]}, crossNext[lane], 114));
      const auto initialResults = finishMaskedDecode(std::move(initial));
      require(initialResults.size() == 1 &&
                  initialResults[0].outputTokens ==
                      std::vector<uint32_t>{crossAnchors[lane]} &&
                  initialResults[0].outputTokensWithoutKv == 0,
              "B1 initial constrained cycle did not keep only its anchor");
    }
    BatchPlan crossPlan{.kind = WorkKind::Decode,
                        .items = {{42, 0}, {43, 0}},
                        .decodeStage = DecodeStage::Regular};
    const std::vector<ModelBatchItem> crossCycleItems{
        withRevision({.requestId = 42, .logicalPosition = 130, .pageTable = crossPages0}),
        withRevision({.requestId = 43, .logicalPosition = 130, .pageTable = crossPages1})};
    PendingMaskedDecode crossPending =
        beginMaskedDecode(executor, crossPlan, crossCycleItems);
    require(crossPending.maskRequests.size() == 2 &&
                crossPending.ticket->ownsMaskWait(42) &&
                crossPending.ticket->ownsMaskWait(43),
            "B2 target forward did not own both constraint masks");
    // Each lane's B2 cycle verifies its anchor and its tree's rows, a
    // draft's block whatever its budget leaves; a successor rejects them all.
    std::array<uint32_t, 2> crossRejected{};
    std::array<size_t, 2> crossSimulated{};
    for (uint32_t lane = 0; lane < 2; ++lane) {
      const ModelMaskRequest &asked = crossPending.maskRequests[lane];
      crossSimulated[lane] = asked.simulationTokens.size();
      require(crossSimulated[lane] == model::StepCosts::kNarrowCap,
              "a B2 constrained lane simulated other rows than a draft's block");
      crossRejected[lane] = unlikeChildren(asked, 0, 121);
      provideMask(executor, asked.requestId,
                  pathMasks(asked, std::array{crossNext[lane]}, crossRejected[lane], 123));
    }
    auto crossResults = finishMaskedDecode(std::move(crossPending));
    // Each lane verified its anchor and its tree's rows.
    require(crossResults.size() == 2 &&
                crossResults[0].outputTokens ==
                    std::vector<uint32_t>{crossNext[0], crossRejected[0]} &&
                crossResults[1].outputTokens ==
                    std::vector<uint32_t>{crossNext[1], crossRejected[1]} &&
                crossResults[0].outputTokensWithoutKv == 1 &&
                crossResults[1].outputTokensWithoutKv == 1 &&
                crossResults[0].draftedTokens == std::min<size_t>(crossSimulated[0], 2) - 1 &&
                crossResults[1].draftedTokens == std::min<size_t>(crossSimulated[1], 2) - 1 &&
                crossResults[0].acceptedDraftTokens == 0 &&
                crossResults[1].acceptedDraftTokens == 0,
            "B2 constrained overlap corrupted a lane");
    const model::ModelTelemetry constrainedTelemetry =
        executor.telemetry();
    require(constrainedTelemetry.constrainedMaskOverlapBatches -
                    beforeConstrained.constrainedMaskOverlapBatches == 5 &&
                constrainedTelemetry.constrainedMaskOverlapRequests -
                    beforeConstrained.constrainedMaskOverlapRequests == 6 &&
                constrainedTelemetry.totalConstrainedTargetForwardGpuSeconds >
                    beforeConstrained.totalConstrainedTargetForwardGpuSeconds,
            "constrained overlap telemetry does not match B1/B2 execution");
    executor.end(42);
    executor.end(43);

    // Width three is a real M24 graph, never a B2+B1 decomposition or a
    // rendezvous for a fourth request. State lanes are intentionally permuted
    // to prove that batch lanes belong to plan order.
    constexpr std::array<uint64_t, 3> b3Ids{60, 61, 62};
    constexpr std::array<uint32_t, 3> b3StateLanes{2, 0, 3};
    std::array<std::vector<uint32_t>, 3> b3Pages{std::vector<uint32_t>{40},
                                                 std::vector<uint32_t>{41},
                                                 std::vector<uint32_t>{42}};
    constexpr std::array<uint32_t, 3> b3Words{279, 314, 264};
    for (uint32_t lane = 0; lane < b3Ids.size(); ++lane) {
      beginCold(executor, makeRequest(b3Ids[lane], {b3Words[lane]}, 16),
                b3StateLanes[lane]);
      prefillToken(executor, b3Ids[lane], 0, b3Words[lane],
                   b3Pages[lane]);
    }
    BatchPlan b3Plan{.kind = WorkKind::Decode,
                     .items = {{b3Ids[0], 0}, {b3Ids[1], 0}, {b3Ids[2], 0}},
                     .decodeStage = DecodeStage::Regular};
    std::array<ModelBatchItem, 3> b3Items{
        withRevision({.requestId = b3Ids[0], .logicalPosition = 1, .pageTable = b3Pages[0]}),
        withRevision({.requestId = b3Ids[1], .logicalPosition = 1, .pageTable = b3Pages[1]}),
        withRevision({.requestId = b3Ids[2], .logicalPosition = 1, .pageTable = b3Pages[2]})};
    auto b3Decoded = executor.decode(b3Plan, b3Items);
    require(b3Decoded.size() == 3 && !b3Decoded[0].outputTokens.empty() &&
                !b3Decoded[1].outputTokens.empty() &&
                !b3Decoded[2].outputTokens.empty(),
            "B3 decode did not run one three-lane graph");
    for (uint64_t id : b3Ids)
      executor.end(id);

    // Identical inputs within one B4 graph must make identical decisions.
    // B1 uses a different numerical graph, so its decisions are diagnostic.
    constexpr std::array<uint64_t, 4> equivalentIds{64, 65, 66, 67};
    std::array<std::vector<uint32_t>, 4> equivalentPages{
        std::vector<uint32_t>{43}, std::vector<uint32_t>{44},
        std::vector<uint32_t>{45}, std::vector<uint32_t>{46}};
    for (uint32_t lane = 0; lane < equivalentIds.size(); ++lane) {
      beginCold(executor, makeRequest(equivalentIds[lane], {279}, 16), lane);
      prefillToken(executor, equivalentIds[lane], 0, 279,
                   equivalentPages[lane]);
    }
    BatchPlan equivalentPlan;
    equivalentPlan.kind = WorkKind::Decode;
    std::array<ModelBatchItem, 4> equivalentItems;
    for (uint32_t lane = 0; lane < equivalentIds.size(); ++lane) {
      equivalentPlan.items.push_back({equivalentIds[lane], 0});
      equivalentItems[lane] =
          withRevision({.requestId = equivalentIds[lane], .logicalPosition = 1,
                        .pageTable = equivalentPages[lane]});
    }
    auto equivalentB4 = executor.decode(equivalentPlan, equivalentItems);
    for (uint64_t id : equivalentIds)
      executor.end(id);
    beginCold(executor, makeRequest(68, {279}, 16), 0);
    prefillToken(executor, 68, 0, 279, {47});
    ModelStepResult equivalentB1 = decodeOne(executor, 68, 1, {47});
    require(equivalentB4.size() == 4, "B4 equivalence width mismatch");
    for (const ModelStepResult &lane : equivalentB4) {
      require(!lane.outputTokens.empty() && lane.outputTokens.size() <= 16 &&
                  lane.acceptedDraftTokens <= lane.draftedTokens &&
                  lane.outputTokensWithoutKv <= lane.outputTokens.size(),
              "B4 speculative output accounting is invalid");
      const auto &first = equivalentB4.front();
      require(lane.outputTokens == first.outputTokens &&
                  lane.acceptedDraftTokens == first.acceptedDraftTokens &&
                  lane.draftedTokens == first.draftedTokens &&
                  lane.outputTokensWithoutKv == first.outputTokensWithoutKv &&
                  lane.finished == first.finished &&
                  lane.nextDecodeStage == first.nextDecodeStage,
              "identical B4 lanes made different speculative decisions");
    }
    require(!equivalentB1.outputTokens.empty() &&
                equivalentB1.outputTokens.size() <= 16 &&
                equivalentB1.acceptedDraftTokens <= equivalentB1.draftedTokens &&
                equivalentB1.outputTokensWithoutKv <= equivalentB1.outputTokens.size(),
            "B1 speculative output accounting is invalid");
    std::cout << "batch_decisions b4_tokens_equal_b1="
              << (equivalentB4.front().outputTokens == equivalentB1.outputTokens)
              << " accepted=" << equivalentB4.front().acceptedDraftTokens << '/'
              << equivalentB1.acceptedDraftTokens
              << " rows=" << equivalentB4.front().outputTokens.size() << '/'
              << equivalentB1.outputTokens.size() << '\n';
    executor.end(68);

    const std::vector<uint32_t> &productionSeedTokens = targetTokens->productionSeed;
    std::vector<uint32_t> productionPrefix(128);
    for (uint32_t index = 0; index < productionPrefix.size(); ++index) {
      productionPrefix[index] =
          productionSeedTokens[index % productionSeedTokens.size()];
    }
    std::vector<uint32_t> productionPrompt = productionPrefix;
    productionPrompt.push_back(
        productionSeedTokens[productionPrefix.size() %
                             productionSeedTokens.size()]);
    beginCold(executor, makeRequest(70, productionPrefix, 16), 0);
    const std::vector<uint32_t> productionPages{48, 49, 50, 51};
    prefillChunk(executor, 70, 0, productionPrefix, productionPages);
    std::shared_ptr<const CompositeState> productionSnapshot =
        executor.snapshot(70);
    require(productionSnapshot != nullptr,
            "production snapshot allocation failed");
    executor.end(70);

    // One ragged command consumes exactly 2048 real, unequal rows. Repeating
    // its M32 decode with permuted lanes proves ragged addressing and state
    // isolation without requiring another batch width's numerical decisions.
    constexpr std::array<uint64_t, 4> raggedIds{100, 101, 102, 103};
    constexpr std::array<uint32_t, 4> raggedStateLanes{3, 1, 0, 2};
    constexpr std::array<uint32_t, 4> raggedRows{1, 31, 257, 1759};
    std::array<std::vector<uint32_t>, 4> raggedPrompts;
    for (uint32_t lane = 0; lane < raggedIds.size(); ++lane) {
      raggedPrompts[lane].reserve(raggedRows[lane]);
      for (uint32_t row = 0; row < raggedRows[lane]; ++row) {
        raggedPrompts[lane].push_back(
            productionSeedTokens[(row + lane) % productionSeedTokens.size()]);
      }
    }
    std::array<std::vector<uint32_t>, 4> raggedPages{
        pageRange(52, 1), pageRange(53, 2), pageRange(55, 9),
        pageRange(64, 56)};
    const auto raggedRequest = [&](uint64_t id, uint32_t lane) {
      const bool sampled = lane % 2;
      auto value = makeRequest(id, raggedPrompts[lane], 16);
      value.flags = RequestIgnoreEndOfSequence;
      value.sampling = {.temperature = sampled ? 0.8F : 0.0F,
                        .topP = 0.95F,
                        .topK = 20,
                        .seed = 731 + lane};
      return value;
    };
    BatchPlan raggedPrefillPlan;
    raggedPrefillPlan.kind = WorkKind::Prefill;
    std::array<ModelBatchItem, 4> raggedPrefillItems;
    for (uint32_t lane = 0; lane < raggedIds.size(); ++lane) {
      beginCold(executor,
          raggedRequest(raggedIds[lane], lane),
          raggedStateLanes[lane]);
      raggedPrefillPlan.items.push_back({raggedIds[lane], raggedRows[lane]});
      raggedPrefillItems[lane] = withRevision({.requestId = raggedIds[lane],
                                               .tokenCount = raggedRows[lane],
                                               .pageTable = raggedPages[lane]});
      raggedPrefillItems[lane].inputTokens = raggedPrompts[lane];
    }
    const uint64_t beforeRaggedPrefill =
        BackendInstrumentation::submittedCommands(backend);
    const uint64_t rerunsBeforeRaggedPrefill = executor.telemetry().aneFfnReruns;
    auto raggedPrefill =
        executor.prefill(raggedPrefillPlan, raggedPrefillItems);
    // The GPU runs a chunk again alone where the Neural Engine split stops.
    require(raggedPrefill.size() == raggedIds.size() &&
                BackendInstrumentation::submittedCommands(backend) ==
                    beforeRaggedPrefill + 1 + executor.telemetry().aneFfnReruns - rerunsBeforeRaggedPrefill,
            "ragged 2048-row prefill was not one Metal command");
    for (uint32_t lane = 0; lane < raggedIds.size(); ++lane) {
      require(raggedPrefill[lane].consumedPromptTokens == raggedRows[lane] &&
                  states.metadata(raggedStateLanes[lane]).lengths.targetTokens ==
                      raggedRows[lane],
              "ragged prefill consumed or addressed the wrong rows");
      requireOpen(raggedPrefill[lane], "ragged prefill");
    }

    BatchPlan raggedDecodePlan;
    raggedDecodePlan.kind = WorkKind::Decode;
    std::array<ModelBatchItem, 4> raggedDecodeItems;
    for (uint32_t lane = 0; lane < raggedIds.size(); ++lane) {
      raggedDecodePlan.items.push_back({raggedIds[lane], 0});
      raggedDecodeItems[lane] = withRevision({.requestId = raggedIds[lane],
                                              .logicalPosition = raggedRows[lane],
                                              .pageTable = raggedPages[lane]});
    }
    auto raggedDecoded = executor.decode(raggedDecodePlan, raggedDecodeItems);
    require(raggedDecoded.size() == raggedIds.size(),
            "permuted ragged B4 did not run one four-lane graph");
    for (uint64_t id : raggedIds)
      executor.end(id);

    // Re-run the same real M32 workload with request order and state lanes
    // permuted. This isolates cross-lane addressing without conflating M32
    // with the independently optimized M8 numerical path.
    constexpr std::array<uint32_t, 4> raggedPermutation{2, 0, 3, 1};
    constexpr std::array<uint32_t, 4> referenceStateLanes{1, 3, 0, 2};
    BatchPlan raggedReferencePrefillPlan;
    raggedReferencePrefillPlan.kind = WorkKind::Prefill;
    std::array<ModelBatchItem, 4> raggedReferencePrefillItems;
    for (uint32_t order = 0; order < raggedPermutation.size(); ++order) {
      const uint32_t lane = raggedPermutation[order];
      const uint64_t referenceId = 104 + lane;
      beginCold(executor,
          raggedRequest(referenceId, lane),
          referenceStateLanes[order]);
      raggedReferencePrefillPlan.items.push_back(
          {referenceId, raggedRows[lane]});
      raggedReferencePrefillItems[order] = withRevision(
          {.requestId = referenceId, .tokenCount = raggedRows[lane], .pageTable = raggedPages[lane]});
      raggedReferencePrefillItems[order].inputTokens = raggedPrompts[lane];
    }
    auto raggedReferencePrefill = executor.prefill(raggedReferencePrefillPlan,
                                                   raggedReferencePrefillItems);
    require(raggedReferencePrefill.size() == raggedPermutation.size(),
            "permuted ragged reference prefill width mismatch");

    BatchPlan raggedReferenceDecodePlan;
    raggedReferenceDecodePlan.kind = WorkKind::Decode;
    std::array<ModelBatchItem, 4> raggedReferenceDecodeItems;
    for (uint32_t order = 0; order < raggedPermutation.size(); ++order) {
      const uint32_t lane = raggedPermutation[order];
      const uint64_t referenceId = 104 + lane;
      raggedReferenceDecodePlan.items.push_back({referenceId, 0});
      raggedReferenceDecodeItems[order] = withRevision(
          {.requestId = referenceId, .logicalPosition = raggedRows[lane],
           .pageTable = raggedPages[lane]});
    }
    auto raggedReferenceDecoded =
        executor.decode(raggedReferenceDecodePlan, raggedReferenceDecodeItems);
    require(raggedReferenceDecoded.size() == raggedPermutation.size(),
            "permuted ragged reference was not one four-lane graph");
    for (uint32_t order = 0; order < raggedPermutation.size(); ++order) {
      const uint32_t lane = raggedPermutation[order];
      const ModelStepResult &reference = raggedReferenceDecoded[order];
      require(reference.outputTokens == raggedDecoded[lane].outputTokens &&
                  reference.acceptedDraftTokens ==
                      raggedDecoded[lane].acceptedDraftTokens,
              "ragged M32 lane changed after order/state-lane permutation");
      executor.end(104 + lane);
    }

    // Lanes that finish their prompts in one ragged prefill share one LM
    // head and one selection. Kernels choose their tiles by a command's
    // rows, so the reference for a lane is a command of the same rows, not
    // the lane alone. With the lanes in the reverse order, each finishing
    // lane must select what it selected and a score lane must read the same
    // logits, and a lane whose prompt the command does not finish must stay
    // out of the head and end its prompt as it did. With every other lane's
    // prompt changed, a score lane must still read the same logits where its
    // rows computed alike, which a dense target's always do: a MoE target's
    // expert tiles follow the routes the command makes to them (an expert's
    // tile of few rows sums in the column tile's order), which the other
    // prompts move, so where they leave its KV unlike, the lane must hold to
    // that rounding alone, which has no size of its own: three option logits
    // show it at one position, and an option near 0 moves most. Its GDN
    // state, which every row of its prompt writes in each GDN layer, must then
    // keep the cosine a partitioned prefill holds a sparse MoE's state to, and
    // its best option must hold unless its lead over the runner-up is within
    // the rounding the lane's options take alone in a command of their own:
    // their largest change from the shared command's, twice over, since the
    // lead moves with both options.
    {
      constexpr uint32_t kScoredRow = 0, kGreedy = 1, kOpen = 2, kSampled = 3;
      // The score lane's KV pages (pageRange(52, 2)) as a command left them.
      const auto scoredKv = [&storage = pages] {
        std::vector<std::byte> bytes;
        for (const uint32_t page : {52U, 53U})
          for (const std::span<std::byte> tensor : storage.spans(page))
            bytes.insert(bytes.end(), tensor.begin(), tensor.end());
        return bytes;
      };
      constexpr std::array<uint32_t, 4> rows{33, 40, 64, 72};
      constexpr uint32_t openPromptTokens = 200;
      // A lane's prompt, or another one of the same length.
      const auto prompt = [&](uint32_t lane, bool other) {
        std::vector<uint32_t> tokens(lane == kOpen ? openPromptTokens
                                                   : rows[lane]);
        for (uint32_t row = 0; row < tokens.size(); ++row)
          tokens[row] = productionSeedTokens[(row + 3 * lane + (other ? 17 : 0)) %
                                             productionSeedTokens.size()];
        return tokens;
      };
      const auto requestFor = [&](uint64_t id, uint32_t lane, bool other) {
        EngineRequest value = makeRequest(id, prompt(lane, other), 1);
        if (lane == kScoredRow) {
          value.maxNewTokens = 0;
          value.scoreTokens = {11, 220, 1683};
        } else if (lane == kSampled) {
          value.sampling = {
              .temperature = 0.8F, .topP = 0.95F, .topK = 20, .seed = 4099};
        }
        return value;
      };
      const model::GdnStateLayout &gdnLayout = states.layout().target;
      const std::array<std::vector<uint32_t>, 4> pages{
          pageRange(52, 2), pageRange(54, 2), pageRange(56, 7),
          pageRange(63, 3)};
      // One ragged prefill of the four lanes, each on its own state lane, in
      // `order`; `others` gives every lane but the score lane another
      // prompt. The open lane's prompt then ends in a command of its own.
      // The results are by lane.
      uint64_t nextId = 140;
      const auto prefillInOrder = [&](const std::array<uint32_t, 4> &order,
                                      bool others) {
        BatchPlan plan{.kind = WorkKind::Prefill,
                       .decodeStage = DecodeStage::Regular};
        std::array<EngineRequest, 4> requests;
        std::array<ModelBatchItem, 4> items;
        for (uint32_t position = 0; position < order.size(); ++position) {
          const uint32_t lane = order[position];
          requests[lane] =
              requestFor(nextId++, lane, others && lane != kScoredRow);
          beginCold(executor, requests[lane], lane);
          plan.items.push_back({requests[lane].id, rows[lane]});
          items[position] = withRevision({.requestId = requests[lane].id,
                                          .tokenCount = rows[lane],
                                          .pageTable = pages[lane]});
          items[position].inputTokens =
              std::span(requests[lane].prompt).first(rows[lane]);
        }
        std::vector<ModelStepResult> byPosition = executor.prefill(plan, items);
        require(byPosition.size() == items.size(), "ragged prefill width mismatch");
        std::array<ModelStepResult, 4> results;
        for (uint32_t position = 0; position < order.size(); ++position)
          results[order[position]] = std::move(byPosition[position]);
        require(results[kOpen].outputTokens.empty() && !results[kOpen].finished &&
                    states.metadata(kOpen).lengths.targetTokens == rows[kOpen],
                "a lane that did not finish its prompt took part in the head");
        const EngineRequest &open = requests[kOpen];
        results[kOpen] = prefillChunk(executor, open.id, rows[kOpen],
                                      std::span(open.prompt).subspan(rows[kOpen]),
                                      pages[kOpen]);
        // The score lane's GDN state halves, copied before its lane is reused.
        std::pair state{bytesOf(convolutionHalf(backend, states.current(kScoredRow), gdnLayout)),
                        bytesOf(recurrentHalf(backend, states.current(kScoredRow), gdnLayout))};
        for (const EngineRequest &request : requests)
          executor.end(request.id);
        return std::tuple{results, scoredKv(), std::move(state)};
      };
      // The score lane's prompt alone in a command of its own rows.
      const auto scoreAlone = [&] {
        const EngineRequest request = requestFor(nextId++, kScoredRow, false);
        beginCold(executor, request, kScoredRow);
        BatchPlan plan{.kind = WorkKind::Prefill,
                       .decodeStage = DecodeStage::Regular};
        plan.items.push_back({request.id, rows[kScoredRow]});
        ModelBatchItem item = withRevision({.requestId = request.id,
                                            .tokenCount = rows[kScoredRow],
                                            .pageTable = pages[kScoredRow]});
        item.inputTokens = std::span(request.prompt).first(rows[kScoredRow]);
        std::vector<ModelStepResult> results =
            executor.prefill(plan, std::span<const ModelBatchItem>(&item, 1));
        require(results.size() == 1, "a lone score lane's prefill width mismatch");
        executor.end(request.id);
        return std::move(results[0]);
      };
      // The largest difference of two score lanes' option logits, relative to
      // the larger of 1 and the logit.
      const auto scoreDifference = [](const ModelStepResult &left,
                                      const ModelStepResult &right) {
        require(left.scoreLogits.size() == 3 && right.scoreLogits.size() == 3,
                "the score lane of a shared head returned no logits");
        float difference = 0.0F;
        for (uint32_t option = 0; option < 3; ++option)
          difference = std::max(difference, std::fabs(left.scoreLogits[option] - right.scoreLogits[option]) /
                                                std::max(1.0F, std::fabs(right.scoreLogits[option])));
        return difference;
      };
      const auto sameScores = [&](const ModelStepResult &left,
                                  const ModelStepResult &right,
                                  const char *message) {
        require(scoreDifference(left, right) <= 1e-3F, message);
      };
      const auto [inOrder, inOrderKv, inOrderState] =
          prefillInOrder({kScoredRow, kGreedy, kOpen, kSampled}, false);
      const auto reversed =
          std::get<0>(prefillInOrder({kSampled, kOpen, kGreedy, kScoredRow}, false));
      for (const uint32_t lane : {kGreedy, kOpen, kSampled}) {
        require(reversed[lane].outputTokens == inOrder[lane].outputTokens &&
                    inOrder[lane].outputTokens.size() == 1,
                "a lane selected another first token beside the lanes in "
                "another order");
      }
      sameScores(reversed[kScoredRow], inOrder[kScoredRow],
                 "a score lane read other logits beside the lanes in another "
                 "order");
      const auto [others, othersKv, othersState] =
          prefillInOrder({kScoredRow, kGreedy, kOpen, kSampled}, true);
      const bool alike = othersKv == inOrderKv;
      require(alike || sparseMoe, "a dense target's score lane computed its rows otherwise beside other prompts");
      const float difference = scoreDifference(others[kScoredRow], inOrder[kScoredRow]);
      if (alike) {
        sameScores(others[kScoredRow], inOrder[kScoredRow],
                   "a score lane's logits changed with the other lanes' prompts");
        std::cout << "shared_head other_prompts_kv_alike=1 score_difference=" << difference << '\n';
      } else {
        const Similarity convolution = compareBfloatBytes(othersState.first, inOrderState.first);
        const Similarity recurrent = gdnLayout.format == ops::GdnStateFormat::BFloat16
                                         ? compareBfloatBytes(othersState.second, inOrderState.second)
                                         : compareFloatBytes(othersState.second, inOrderState.second);
        const std::vector<float> &shared = inOrder[kScoredRow].scoreLogits, &moved = others[kScoredRow].scoreLogits;
        const std::vector<float> alone = scoreAlone().scoreLogits;
        require(alone.size() == shared.size(), "a lone score lane returned no logits");
        float rounding = 0.0F;
        for (size_t option = 0; option < shared.size(); ++option)
          rounding = std::max(rounding, std::fabs(alone[option] - shared[option]));
        const auto best = std::max_element(shared.begin(), shared.end()) - shared.begin();
        float lead = std::numeric_limits<float>::infinity();
        for (ptrdiff_t option = 0; option < static_cast<ptrdiff_t>(shared.size()); ++option)
          if (option != best)
            lead = std::min(lead, shared[best] - shared[option]);
        const bool bestHeld = std::max_element(moved.begin(), moved.end()) - moved.begin() == best;
        std::cout << "shared_head other_prompts_kv_alike=0 score_difference=" << difference
                  << " conv_cos=" << convolution.cosine << " recurrent_cos=" << recurrent.cosine
                  << " best_held=" << bestHeld << " lead=" << lead << " alone_rounding=" << rounding << '\n';
        // A KV format of fewer than 8 bits a value (NVFP4) moves a value a
        // whole code, up to half its block's scale, where the expert tiles'
        // rounding takes it across a midpoint, and the states after carry
        // more of that rounding: Qwen4-35B-A3B's NVFP4 convolution states
        // kept 0.987 here where INT8's keep 0.992.
        const double bound = kv::formatFacts(format)->dataBits < 8 ? 0.98 : 0.99;
        require(convolution.cosine > bound && recurrent.cosine > bound,
                "a sparse MoE score lane's GDN state left the expert tiles' rounding beside the other lanes' prompts");
        require(bestHeld || lead <= 2.0F * rounding,
                "a sparse MoE score lane's best option changed beside the other lanes' prompts though its lead "
                "exceeded the expert tiles' rounding");
      }
    }

    constexpr std::array<uint64_t, 4> productionB4Ids{71, 72, 73, 74};
    std::array<std::vector<uint32_t>, 4> productionB4Pages{
        std::vector<uint32_t>{48, 49, 50, 51, 72},
        std::vector<uint32_t>{48, 49, 50, 51, 73},
        std::vector<uint32_t>{48, 49, 50, 51, 74},
        std::vector<uint32_t>{48, 49, 50, 51, 75}};
    for (uint32_t lane = 0; lane < productionB4Ids.size(); ++lane) {
      beginCold(executor,
          makeRequest(productionB4Ids[lane], productionPrompt, 16), lane);
      restoreActivePrefix(executor, productionB4Ids[lane],
                          productionPrompt.size(), productionPrefix.size(),
                          productionSnapshot);
    }
    BatchPlan productionB4ReplayPlan{.kind = WorkKind::Prefill,
                                     .items = {{productionB4Ids[0], 1},
                                               {productionB4Ids[1], 1},
                                               {productionB4Ids[2], 1},
                                               {productionB4Ids[3], 1}},
                                     .decodeStage = DecodeStage::Regular};
    std::array<ModelBatchItem, 4> productionB4ReplayItems;
    for (uint32_t lane = 0; lane < productionB4Ids.size(); ++lane) {
      productionB4ReplayItems[lane] = withRevision(
          {.requestId = productionB4Ids[lane], .logicalPosition = productionPrefix.size(),
           .tokenCount = 1, .pageTable = productionB4Pages[lane]});
      productionB4ReplayItems[lane].inputTokens =
          std::span<const uint32_t>(productionPrompt)
              .subspan(productionPrefix.size(), 1);
    }
    auto productionB4Replay =
        executor.prefill(productionB4ReplayPlan, productionB4ReplayItems);
    require(productionB4Replay.size() == 4,
            "B4 recurrent restore did not replay one input token");
    for (const ModelStepResult &replay : productionB4Replay)
      requireOpen(replay, "production B4 replay");
    std::array<std::vector<uint32_t>, 4> productionB4Tokens;
    std::array<std::vector<uint32_t>, 4> productionB4Accepted;
    std::array<uint64_t, 4> productionB4Lengths{
        productionPrompt.size(), productionPrompt.size(),
        productionPrompt.size(), productionPrompt.size()};
    bool productionFinished = false;
    for (uint32_t cycle = 0; cycle < 16 && !productionFinished; ++cycle) {
      BatchPlan cyclePlan;
      cyclePlan.kind = WorkKind::Decode;
      std::array<ModelBatchItem, 4> cycleItems;
      for (uint32_t lane = 0; lane < productionB4Ids.size(); ++lane) {
        cyclePlan.items.push_back({productionB4Ids[lane], 0});
        cycleItems[lane] = withRevision({.requestId = productionB4Ids[lane],
                                         .logicalPosition = productionB4Lengths[lane],
                                         .pageTable = productionB4Pages[lane]});
      }
      auto cycleResults = executor.decode(cyclePlan, cycleItems);
      require(cycleResults.size() == 4, "production B4 width mismatch");
      for (uint32_t lane = 0; lane < cycleResults.size(); ++lane) {
        const auto &result = cycleResults[lane];
        const auto &first = cycleResults.front();
        require(!result.outputTokens.empty() &&
                    result.outputTokens.size() <= 16 - productionB4Tokens[lane].size() &&
                    result.acceptedDraftTokens <= result.draftedTokens &&
                    result.outputTokensWithoutKv <= result.outputTokens.size(),
                "production B4 output accounting is invalid");
        require(result.outputTokens == first.outputTokens &&
                    result.acceptedDraftTokens == first.acceptedDraftTokens &&
                    result.draftedTokens == first.draftedTokens &&
                    result.outputTokensWithoutKv == first.outputTokensWithoutKv &&
                    result.finished == first.finished &&
                    result.nextDecodeStage == first.nextDecodeStage,
                "identical B4 lanes made different cycle decisions");
        productionB4Tokens[lane].insert(productionB4Tokens[lane].end(),
                                        cycleResults[lane].outputTokens.begin(),
                                        cycleResults[lane].outputTokens.end());
        productionB4Accepted[lane].push_back(
            cycleResults[lane].acceptedDraftTokens);
        productionB4Lengths[lane] += cycleResults[lane].outputTokens.size() -
                                     cycleResults[lane].outputTokensWithoutKv;
        require(states.metadata(lane).lengths.targetTokens == productionB4Lengths[lane],
                "production B4 committed length differs from its output accounting");
      }
      // Budget exhaustion is the engine's decision; the oracle mirrors it.
      productionFinished =
          cycleResults[0].finished || productionB4Tokens[0].size() >= 16;
    }
    require(productionFinished, "production B4 oracle did not terminate");
    for (uint64_t id : productionB4Ids)
      executor.end(id);

    constexpr std::array<uint64_t, 2> productionB2Ids{76, 77};
    constexpr std::array<uint32_t, 2> productionB2StateLanes{3, 1};
    std::array<std::vector<uint32_t>, 2> productionB2Pages{
        std::vector<uint32_t>{48, 49, 50, 51, 76},
        std::vector<uint32_t>{48, 49, 50, 51, 77}};
    for (uint32_t lane = 0; lane < productionB2Ids.size(); ++lane) {
      beginCold(executor,
          makeRequest(productionB2Ids[lane], productionPrompt, 16),
          productionB2StateLanes[lane]);
      restoreActivePrefix(executor, productionB2Ids[lane],
                          productionPrompt.size(), productionPrefix.size(),
                          productionSnapshot);
    }
    BatchPlan productionB2ReplayPlan{
        .kind = WorkKind::Prefill,
        .items = {{productionB2Ids[0], 1}, {productionB2Ids[1], 1}},
        .decodeStage = DecodeStage::Regular};
    std::array<ModelBatchItem, 2> productionB2ReplayItems;
    for (uint32_t lane = 0; lane < productionB2Ids.size(); ++lane) {
      productionB2ReplayItems[lane] = withRevision(
          {.requestId = productionB2Ids[lane], .logicalPosition = productionPrefix.size(),
           .tokenCount = 1, .pageTable = productionB2Pages[lane]});
      productionB2ReplayItems[lane].inputTokens =
          std::span<const uint32_t>(productionPrompt)
              .subspan(productionPrefix.size(), 1);
    }
    auto productionB2Replay =
        executor.prefill(productionB2ReplayPlan, productionB2ReplayItems);
    require(productionB2Replay.size() == 2,
            "B2 recurrent restore did not replay one input token");
    for (const ModelStepResult &replay : productionB2Replay)
      requireOpen(replay, "production B2 replay");
    std::array<std::vector<uint32_t>, 2> productionB2Tokens;
    std::array<std::vector<uint32_t>, 2> productionB2Accepted;
    std::array<uint64_t, 2> productionB2Lengths{productionPrompt.size(),
                                                productionPrompt.size()};
    bool productionB2Finished = false;
    for (uint32_t cycle = 0; cycle < 16 && !productionB2Finished; ++cycle) {
      BatchPlan cyclePlan;
      cyclePlan.kind = WorkKind::Decode;
      std::array<ModelBatchItem, 2> cycleItems;
      for (uint32_t lane = 0; lane < productionB2Ids.size(); ++lane) {
        cyclePlan.items.push_back({productionB2Ids[lane], 0});
        cycleItems[lane] = withRevision({.requestId = productionB2Ids[lane],
                                         .logicalPosition = productionB2Lengths[lane],
                                         .pageTable = productionB2Pages[lane]});
      }
      auto cycleResults = executor.decode(cyclePlan, cycleItems);
      require(cycleResults.size() == 2, "production B2 width mismatch");
      for (uint32_t lane = 0; lane < cycleResults.size(); ++lane) {
        const auto &result = cycleResults[lane];
        const auto &first = cycleResults.front();
        require(!result.outputTokens.empty() &&
                    result.outputTokens.size() <= 16 - productionB2Tokens[lane].size() &&
                    result.acceptedDraftTokens <= result.draftedTokens &&
                    result.outputTokensWithoutKv <= result.outputTokens.size(),
                "production B2 output accounting is invalid");
        require(result.outputTokens == first.outputTokens &&
                    result.acceptedDraftTokens == first.acceptedDraftTokens &&
                    result.draftedTokens == first.draftedTokens &&
                    result.outputTokensWithoutKv == first.outputTokensWithoutKv &&
                    result.finished == first.finished &&
                    result.nextDecodeStage == first.nextDecodeStage,
                "identical B2 lanes made different cycle decisions");
        productionB2Tokens[lane].insert(productionB2Tokens[lane].end(),
                                        cycleResults[lane].outputTokens.begin(),
                                        cycleResults[lane].outputTokens.end());
        productionB2Accepted[lane].push_back(
            cycleResults[lane].acceptedDraftTokens);
        productionB2Lengths[lane] += cycleResults[lane].outputTokens.size() -
                                     cycleResults[lane].outputTokensWithoutKv;
        require(states.metadata(productionB2StateLanes[lane]).lengths.targetTokens ==
                    productionB2Lengths[lane],
                "production B2 committed length differs from its output accounting");
      }
      productionB2Finished =
          cycleResults[0].finished || productionB2Tokens[0].size() >= 16;
    }
    require(productionB2Finished, "production B2 oracle did not terminate");
    for (uint64_t id : productionB2Ids)
      executor.end(id);

    beginCold(executor, makeRequest(75, productionPrompt, 16), 0);
    const std::vector<uint32_t> productionB1Pages{48, 49, 50, 51, 78};
    restoreActivePrefix(executor, 75, productionPrompt.size(),
                        productionPrefix.size(), productionSnapshot);
    requireOpen(prefillChunk(executor, 75, productionPrefix.size(),
                             std::span<const uint32_t>(productionPrompt)
                                 .subspan(productionPrefix.size(), 1),
                             productionB1Pages),
                "production B1 replay");
    std::vector<uint32_t> productionB1Tokens;
    std::vector<uint32_t> productionB1Accepted;
    uint64_t productionB1Length = productionPrompt.size();
    bool productionB1Finished = false;
    for (uint32_t cycle = 0; cycle < 16 && !productionB1Finished; ++cycle) {
      ModelStepResult result =
          decodeOne(executor, 75, productionB1Length, productionB1Pages);
      require(!result.outputTokens.empty() &&
                  result.outputTokens.size() <= 16 - productionB1Tokens.size() &&
                  result.acceptedDraftTokens <= result.draftedTokens &&
                  result.outputTokensWithoutKv <= result.outputTokens.size(),
              "production B1 output accounting is invalid");
      productionB1Tokens.insert(productionB1Tokens.end(),
                                result.outputTokens.begin(),
                                result.outputTokens.end());
      productionB1Accepted.push_back(result.acceptedDraftTokens);
      productionB1Length +=
          result.outputTokens.size() - result.outputTokensWithoutKv;
      require(states.metadata(0).lengths.targetTokens == productionB1Length,
              "production B1 committed length differs from its output accounting");
      productionB1Finished =
          result.finished || productionB1Tokens.size() >= 16;
    }
    require(productionB1Finished, "production B1 oracle did not terminate");
    // Per-cycle lane identity and commit accounting above are hard checks.
    // Batch-width rounding can change acceptance and later autoregressive
    // inputs; record those cross-path outcomes once per width.
    std::cout << "multi_cycle_decisions b4_tokens_equal_b1="
              << (productionB4Tokens.front() == productionB1Tokens)
              << " b4_acceptance_equal_b1="
              << (productionB4Accepted.front() == productionB1Accepted)
              << " b2_tokens_equal_b1="
              << (productionB2Tokens.front() == productionB1Tokens)
              << " b2_acceptance_equal_b1="
              << (productionB2Accepted.front() == productionB1Accepted)
              << " b1_rows=" << productionB1Tokens.size()
              << " b2_rows=" << productionB2Tokens.front().size()
              << " b4_rows=" << productionB4Tokens.front().size()
              << " b1_cycles=" << productionB1Accepted.size()
              << " b2_cycles=" << productionB2Accepted.front().size()
              << " b4_cycles=" << productionB4Accepted.front().size() << '\n';
    executor.end(75);
    productionSnapshot.reset();

    promptSnapshot.reset();

    // Recompute preemption keeps policy/grammar continuation on the host but
    // releases all request-owned state. Replay must not duplicate output,
    // sample another initial anchor, or repeat the initial mask handshake.
    struct PreemptionRun final {
      std::vector<uint32_t> transcript;
      uint32_t pendingAnchorIndex = 0;
    };
    enum class RequestKind : uint32_t { Greedy, Sampling, Constrained };
    // A sampling request keeps the tokens minP leaves it, the topK of those,
    // all of them for 0, then its topP nucleus.
    const auto runPreemption = [&](RequestKind kind, uint32_t preemptionMode,
                                   ops::SamplingPenalties penalties = {},
                                   uint32_t topK = 20, float topP = 0.95F,
                                   uint32_t flags = 0, float minP = 0.0F) {
      const bool preempt = preemptionMode != 0;
      const bool constrained = kind == RequestKind::Constrained;
      EngineRequest sequence = makeRequest(80, prompt129, 24);
      sequence.flags = flags;
      if (kind == RequestKind::Sampling) {
        sequence.sampling = {.temperature = 0.8F,
                             .topP = topP,
                             .topK = topK,
                             .minP = minP,
                             .seed = 91199};
      }
      if (constrained)
        sequence.constraint = ConstraintMode::TokenMask;
      sequence.sampling.presencePenalty = penalties.presence;
      sequence.sampling.frequencyPenalty = penalties.frequency;
      sequence.sampling.repetitionPenalty = penalties.repetition;
      PenaltyProbe penaltyProbe(executor, model.descriptor.capabilities.vocabularySize,
                                 prompt129, penalties,
                                 kind == RequestKind::Greedy && penalties.active());
      beginCold(executor, sequence, 0);
      // Its lookup index follows its tokens through every step: none before
      // its first chunk, a chunk's once it ran, its pending anchor from its
      // prompt's end, every selection, none once suspended, and all again
      // after a resume's replay.
      requireLookupIndex(executor, sequence.id, {}, "a request's start");
      uint32_t stateLane = 0;
      // A penalized request resumes in a state lane other than 0 and decodes
      // in batch lane 0: its penalty words follow the state lane, not the
      // batch lane.
      const auto resume = [&] {
        std::optional<EngineRequest> holder;
        if (penalties.active()) {
          holder = makeRequest(81, {1}, 1);
          beginCold(executor, *holder, 0);
        }
        StateAdmission admission = executor.resume(sequence.modelView());
        if (holder)
          executor.end(holder->id);
        require(admission.granted() && (!holder || *admission.lane != 0),
                "recompute admission failed");
        return *admission.lane;
      };
      const auto rebuild = [&](bool repeatDuringReplay,
                                bool deliverInitialMask = false) {
        executor.suspend(sequence.id);
        require(!states.metadata(stateLane).assigned(),
                "preempted request retained its GDN/draft buffers");
        requireLookupIndex(executor, sequence.id, {}, "a suspension");
        if (deliverInitialMask) {
          const std::array<uint32_t, 1> anchor{100};
          provideMask(executor, sequence.id, singletonMasks(anchor));
        }
        stateLane = resume();
        const uint32_t length = static_cast<uint32_t>(sequence.prompt.size());
        executor.setDraftContextPlan(sequence.id, planDraftContext(0, length, {}));
        if (repeatDuringReplay) {
          requireOpen(prefillChunk(executor, sequence.id, 0,
                                   std::span(sequence.prompt).first(32),
                                   pageTable),
                      "interrupted state replay");
          requireLookupIndex(executor, sequence.id, std::span(sequence.prompt).first(32), "an interrupted replay");
          executor.suspend(sequence.id);
          require(!states.metadata(stateLane).assigned(),
                  "repeated preemption retained its state buffers");
          requireLookupIndex(executor, sequence.id, {}, "a suspension during a replay");
          stateLane = resume();
          executor.setDraftContextPlan(sequence.id, planDraftContext(0, length, {}));
        }
        ModelStepResult replay = prefillChunk(
            executor, sequence.id, 0, sequence.prompt, pageTable);
        penaltyProbe.initial(replay);
        requireOpen(replay, "regeneration replay emitted historical tokens");
        requireLookupIndex(executor, sequence.id, withAnchor(executor, sequence.id, sequence.prompt), "a replay");
        if (repeatDuringReplay) {
          const StateSamples rebuilt = sampleCommittedState(backend, states, stateLane);
          // Decode and prefill use different floating-point graphs, so
          // recovery is compared to an independent cold teacher-forced
          // execution with the identical history and geometry.
          EngineRequest teacher = sequence;
          teacher.id = 82;
          const uint32_t teacherLane = stateLane == 0 ? 1 : 0;
          const auto teacherPages = pageRange(80, 8);
          beginCold(executor, teacher, teacherLane);
          static_cast<void>(prefillChunk(executor, teacher.id, 0,
                                        teacher.prompt, teacherPages));
          require(states.metadata(stateLane).lengths == states.metadata(teacherLane).lengths,
                  "recomputed logical lengths differ from teacher forcing");
          compareCommittedSamples(
              rebuilt, sampleCommittedState(backend, states, teacherLane));
          executor.end(teacher.id);
        }
        return replay.nextDecodeStage;
      };
      DecodeStage stage = DecodeStage::Regular;
      if (preempt) {
        requireOpen(prefillChunk(executor, sequence.id, 0,
                                 std::span(sequence.prompt).first(32),
                                 pageTable),
                    "unfinished prefill before preemption");
        requireLookupIndex(executor, sequence.id, std::span(sequence.prompt).first(32), "an unfinished prompt");
        stage = rebuild(false);
      } else {
        const ModelStepResult promptEnd = prefillChunk(
            executor, sequence.id, 0, sequence.prompt, pageTable);
        penaltyProbe.initial(promptEnd);
        requireOpen(promptEnd, "preemption prompt");
        requireLookupIndex(executor, sequence.id, withAnchor(executor, sequence.id, sequence.prompt),
                           "a prompt's end");
        stage = promptEnd.nextDecodeStage;
      }
      require(stage == (constrained ? DecodeStage::ApplyInitialMask
                                    : DecodeStage::Regular),
              "the prompt's end misreported its first mask");
      // Preempted at its prompt's end, a request replays without asking for
      // its first mask again; a constrained one is given it meanwhile.
      if (preempt)
        require(rebuild(false, constrained) == DecodeStage::Regular,
                "prompt-end preemption asked for the first mask again");
      if (constrained) {
        if (!preempt) {
          const std::array<uint32_t, 1> anchor{100};
          provideMask(executor, sequence.id, singletonMasks(anchor));
        }
        const ModelStepResult selected =
            decodeOne(executor, sequence.id, sequence.prompt.size(), pageTable,
                      DecodeStage::ApplyInitialMask);
        require(selected.outputTokens.empty(),
                "the first token's selection emitted a token with budget left");
        requireLookupIndex(executor, sequence.id, withAnchor(executor, sequence.id, sequence.prompt),
                           "a first mask's selection");
        stage = selected.nextDecodeStage;
      }
      PreemptionRun run;
      auto &transcript = run.transcript;
      bool generationPreempted = false;
      for (uint32_t cycle = 0; cycle < 24 && transcript.size() < 24; ++cycle) {
        penaltyProbe.beforeDecode(sequence.id);
        ModelStepResult result;
        if (constrained) {
          auto pending = beginMaskedDecodeOne(
              executor, sequence.id, sequence.prompt.size(), pageTable);
          // A mask at the anchor and one after each row the cycle simulates.
          // Each position's token forced, a row's mask by its depth in the
          // lane's tree: at the anchor's, then past each simulated token's.
          const ModelMaskRequest &asked = pending.maskRequests.front();
          const auto at = [&](size_t position) { return 100 + static_cast<uint32_t>(transcript.size() + position); };
          std::vector<uint32_t> depths(asked.simulationTokens.size(), 0), forced{at(0)};
          for (size_t row = 1; row < depths.size(); ++row) depths[row] = depths.at(asked.parents[row]) + 1;
          for (const uint32_t depth : depths) forced.push_back(at(depth + 1));
          provideMask(executor, sequence.id, singletonMasks(forced));
          result = finishMaskedDecode(std::move(pending)).front();
          for (size_t row = 0; row < result.outputTokens.size(); ++row)
            require(row < forced.size() && result.outputTokens[row] == at(row),
                    "preempted constrained decode violated its provided mask");
        } else {
          result = decodeOne(executor, sequence.id, sequence.prompt.size(),
                             pageTable, stage);
        }
        require(!result.outputTokens.empty(), "preempted decode made no progress");
        penaltyProbe.decoded(transcript, result);
        require(result.outputTokens.size() <= sequence.maxNewTokens - transcript.size() &&
                    result.acceptedDraftTokens <= result.draftedTokens &&
                    result.outputTokensWithoutKv <= result.outputTokens.size(),
                "preempted decode output accounting is invalid");
        if (kind == RequestKind::Sampling)
          std::cout << "preemption_sampling mode=" << preemptionMode
                    << " cycle=" << cycle << " rows=" << result.outputTokens.size()
                    << " accepted=" << result.acceptedDraftTokens << '\n';
        transcript.insert(transcript.end(), result.outputTokens.begin(),
                          result.outputTokens.end());
        stage = result.nextDecodeStage;
        if (result.finished || transcript.size() == sequence.maxNewTokens)
          break;
        require(result.outputTokensWithoutKv == 0,
                "nonterminal preemption history contains a token without KV");
        sequence.prompt.insert(sequence.prompt.end(), result.outputTokens.begin(),
                               result.outputTokens.end());
        requireLookupIndex(executor, sequence.id, withAnchor(executor, sequence.id, sequence.prompt),
                           "a decode cycle");
        if (preemptionMode == 2 && !generationPreempted) {
          run.pendingAnchorIndex = static_cast<uint32_t>(transcript.size());
          require(rebuild(true) == stage,
                  "generation replay reset the decode stage");
          generationPreempted = true;
        }
      }
      require(preemptionMode != 2 || generationPreempted,
              "preemption fixture stopped before its generation replay");
      executor.end(sequence.id);
      penaltyProbe.report();
      return run;
    };
    for (RequestKind kind : {RequestKind::Greedy, RequestKind::Sampling,
                             RequestKind::Constrained}) {
      const auto reference = runPreemption(kind, 0);
      const auto promptResumed = runPreemption(kind, 1);
      // The interrupted 32-row prefix is discarded. Both prompt-only paths
      // finish with the same full 129-row prefill and policy continuation.
      require(promptResumed.transcript == reference.transcript,
              "prompt recomputation changed the request policy/initial anchor");
      const auto resumed = runPreemption(kind, 2);
      require(resumed.transcript.size() > resumed.pendingAnchorIndex &&
                  reference.transcript.size() > resumed.pendingAnchorIndex &&
                  std::equal(resumed.transcript.begin(),
                             resumed.transcript.begin() + resumed.pendingAnchorIndex + 1,
                             reference.transcript.begin()),
              "preemption changed already-emitted history or its pending anchor");
      if (kind == RequestKind::Sampling) {
        const auto repeated = runPreemption(kind, 2);
        require(resumed.transcript == repeated.transcript,
                "fixed-seed recomputation is not deterministic for the same schedule");
      }
      // Generated history is rebuilt through ragged prefill, whose numerical
      // path differs from decode. Already-emitted tokens and the pending
      // anchor remain exact above; subsequent decisions are diagnostic.
      std::cout << "preemption_decisions kind=" << static_cast<uint32_t>(kind)
                << " transcript_equal=" << (resumed.transcript == reference.transcript)
                << " reference_rows=" << reference.transcript.size()
                << " resumed_rows=" << resumed.transcript.size()
                << " preserved_prefix_rows=" << resumed.pendingAnchorIndex + 1 << '\n';
    }

    // Penalized requests keep every preemption guarantee above, and
    // PenaltyProbe checks each greedy decision against the logits of the
    // forward that made it, not a cold prefill's: the prefill and verify
    // graphs can rank tokens the penalties leave near a tie differently, and
    // which tokens those are changes with how the kernels compile (#437, #526).
    // Negative presence and frequency favour the output's tokens by their
    // counts, so the decisions they change follow the counts, a verify row's
    // draft prefix included; presence 1.5 is Qwen's recommendation, and
    // repetition also reads the prompt's tokens. The prompt repeats a chat
    // template, which a model's greedy transcript may copy by margins the
    // milder settings leave alone (the 35B mxfp4's survive them all);
    // repetition 3 divides the copied tokens' logits, and repetition 100
    // leaves them a hundredth, which Flint's copy survives no more than the
    // Qwen models' do repetition 3, so that on every model one setting
    // changes the greedy transcript, and the preemption checks run on a
    // history the penalties chose.
    const PreemptionRun control = runPreemption(RequestKind::Greedy, 0);
    bool penaltiesDecided = false;
    for (const ops::SamplingPenalties penalties :
         {ops::SamplingPenalties{1.0F, -2.0F, -2.0F},
          ops::SamplingPenalties{1.0F, 1.5F, 0.0F},
          ops::SamplingPenalties{1.3F, 1.5F, 0.0F},
          ops::SamplingPenalties{3.0F, 0.0F, 0.0F},
          ops::SamplingPenalties{100.0F, 0.0F, 0.0F}}) {
      const auto reference = runPreemption(RequestKind::Greedy, 0, penalties);
      const auto promptResumed =
          runPreemption(RequestKind::Greedy, 1, penalties);
      require(promptResumed.transcript == reference.transcript,
              "prompt recomputation changed a penalized transcript");
      const auto resumed = runPreemption(RequestKind::Greedy, 2, penalties);
      require(resumed.transcript.size() > resumed.pendingAnchorIndex &&
                  reference.transcript.size() > resumed.pendingAnchorIndex &&
                  std::equal(resumed.transcript.begin(),
                             resumed.transcript.begin() +
                                 resumed.pendingAnchorIndex + 1,
                             reference.transcript.begin()),
              "preemption changed penalized history or its pending anchor");
      penaltiesDecided |= reference.transcript != control.transcript;
      std::cout << "penalty_probe presence=" << penalties.presence
                << " frequency=" << penalties.frequency
                << " repetition=" << penalties.repetition
                << " changed=" << (reference.transcript != control.transcript) << '\n';
    }
    require(penaltiesDecided, "no penalty setting changed the greedy transcript");
    // Sampled lanes with presence and frequency repeat under a fixed seed;
    // a constrained lane with repetition keeps its masked continuation.
    {
      const ops::SamplingPenalties sampled{1.0F, 1.5F, 0.5F};
      const auto reference = runPreemption(RequestKind::Sampling, 0, sampled);
      require(runPreemption(RequestKind::Sampling, 1, sampled).transcript ==
                  reference.transcript,
              "prompt recomputation changed a penalized sampled transcript");
      const auto resumed = runPreemption(RequestKind::Sampling, 2, sampled);
      require(std::equal(resumed.transcript.begin(),
                         resumed.transcript.begin() +
                             resumed.pendingAnchorIndex + 1,
                         reference.transcript.begin()) &&
                  runPreemption(RequestKind::Sampling, 2, sampled).transcript ==
                      resumed.transcript,
              "penalized sampled recomputation is not deterministic");
      const ops::SamplingPenalties repetition{1.3F, 0.0F, 0.0F};
      const auto masked =
          runPreemption(RequestKind::Constrained, 0, repetition);
      require(
          runPreemption(RequestKind::Constrained, 1, repetition).transcript ==
              masked.transcript,
          "prompt recomputation changed a penalized constrained transcript");
      const auto maskedResumed =
          runPreemption(RequestKind::Constrained, 2, repetition);
      require(std::equal(maskedResumed.transcript.begin(),
                         maskedResumed.transcript.begin() +
                             maskedResumed.pendingAnchorIndex + 1,
                         masked.transcript.begin()),
              "preemption changed penalized constrained history");
    }
    // Sampled requests whose top_k keeps every token keep the preemption
    // guarantees and repeat under a fixed seed, at top_p 0.95 and 1. They
    // ignore the stop tokens: a row that keeps every token can draw one, the
    // first row too (the 35B UD-Q4_K_M at top_p 1 does under this seed),
    // which would end the request at its prompt.
    for (const float topP : {0.95F, 1.0F}) {
      const auto run = [&](uint32_t preemptionMode) {
        return runPreemption(RequestKind::Sampling, preemptionMode, {}, 0, topP,
                             RequestIgnoreEndOfSequence);
      };
      const auto reference = run(0);
      require(run(1).transcript == reference.transcript,
              "prompt recomputation changed a top_k -1 transcript");
      const auto resumed = run(2);
      require(std::equal(resumed.transcript.begin(),
                         resumed.transcript.begin() +
                             resumed.pendingAnchorIndex + 1,
                         reference.transcript.begin()) &&
                  run(2).transcript == resumed.transcript,
              "top_k -1 recomputation is not deterministic");
      std::cout << "top_k -1 top_p=" << topP
                << " transcript_equal=" << (resumed.transcript == reference.transcript)
                << " rows=" << reference.transcript.size() << '\n';
    }
    // Sampled requests that min_p alone cuts (top_k and top_p keep every
    // token) keep the preemption guarantees and repeat under a fixed seed. At
    // min_p 1 each row keeps its most likely token only, so the request
    // decodes as a greedy one does (ops::SamplingPolicy::samples), draft
    // tokens and corrections included.
    {
      const auto run = [&](uint32_t preemptionMode, float minP) {
        return runPreemption(RequestKind::Sampling, preemptionMode, {}, 0, 1.0F,
                             RequestIgnoreEndOfSequence, minP);
      };
      const auto reference = run(0, 0.1F);
      require(run(1, 0.1F).transcript == reference.transcript,
              "prompt recomputation changed a min_p transcript");
      const auto resumed = run(2, 0.1F);
      require(std::equal(resumed.transcript.begin(),
                         resumed.transcript.begin() +
                             resumed.pendingAnchorIndex + 1,
                         reference.transcript.begin()) &&
                  run(2, 0.1F).transcript == resumed.transcript,
              "min_p recomputation is not deterministic");
      const auto greedy = runPreemption(RequestKind::Greedy, 0, {}, 20, 0.95F,
                                        RequestIgnoreEndOfSequence);
      const auto heaviest = run(0, 1.0F);
      require(heaviest.transcript == greedy.transcript,
              "min_p 1 did not select each row's most likely token");
      std::cout << "min_p 0.1 transcript_equal="
                << (resumed.transcript == reference.transcript)
                << " rows=" << reference.transcript.size()
                << " min_p 1 greedy_rows=" << greedy.transcript.size() << '\n';
    }

    // Prefill telemetry counts the captures each dispatch makes: a cold
    // prompt with a checkpoint, prefilled in budget-sized chunks, adds what
    // its plan's spans and boundaries hold, a skipped gap and two windows
    // included.
    {
      std::vector<uint32_t> prompt(3800);
      for (uint32_t index = 0; index < prompt.size(); ++index)
        prompt[index] = samplingSeedTokens[index % samplingSeedTokens.size()];
      const std::array<uint32_t, 1> checkpoints{1024};
      const DraftContextPlan plan = planDraftContext(
          0, static_cast<uint32_t>(prompt.size()), checkpoints);
      uint64_t capturedRows = 0;
      uint64_t resets = 0;
      for (const DraftCaptureSpan &span : plan.captureSpans) {
        capturedRows += span.end - span.begin;
        if (span.resetDraftState)
          ++resets;
      }
      uint64_t activeRows = 0;
      uint64_t materializationRows = 0;
      for (const DraftBoundaryPlan &boundary : plan.boundaries) {
        const uint64_t rows = boundary.boundary - boundary.captureBegin;
        if (boundary.purpose == DraftBoundaryPurpose::Active)
          activeRows += rows;
        else
          materializationRows += rows;
      }
      require(resets == 2 && capturedRows < prompt.size(),
              "draft telemetry fixture neither resets twice nor skips rows");
      const model::ModelTelemetry before = executor.telemetry();
      beginCold(executor, makeRequest(91, prompt, 1), 0);
      executor.setDraftContextPlan(91, plan);
      const std::vector<uint32_t> pages = pageRange(0, 119);
      for (uint32_t begin = 0; begin < prompt.size();) {
        const uint32_t rows =
            std::min<uint32_t>(model::ExecutionLimits::prefillTokenBudget,
                               static_cast<uint32_t>(prompt.size()) - begin);
        prefillChunk(executor, 91, begin,
                     std::span<const uint32_t>(prompt).subspan(begin, rows),
                     pages);
        begin += rows;
      }
      executor.end(91);
      const model::ModelTelemetry after = executor.telemetry();
      require(after.targetPrefillRows - before.targetPrefillRows ==
                      prompt.size() &&
                  after.draftContextRowsActive -
                          before.draftContextRowsActive ==
                      activeRows &&
                  after.draftContextRowsMaterialization -
                          before.draftContextRowsMaterialization ==
                      materializationRows &&
                  after.draftContextRowsAvoided -
                          before.draftContextRowsAvoided ==
                      prompt.size() - capturedRows &&
                  after.draftStateResets - before.draftStateResets == resets,
              "prefill draft telemetry does not follow the plan");
      std::cout << "draft_telemetry_follows_plan=PASS\n";
    }

    // A plan whose first capture continues a draft ring the restore skipped
    // fails the prefill that would continue the empty ring, rather than
    // building a shorter window that decode then finds incomplete.
    {
      const std::vector<uint32_t> pages = pageRange(0, 8);
      beginCold(executor, makeRequest(92, prompt128, 1), 0);
      prefillChunk(executor, 92, 0, prompt128, pages);
      std::shared_ptr<const CompositeState> state = executor.snapshot(92);
      require(state != nullptr, "discontinuity fixture snapshot allocation failed");
      executor.end(92);
      std::vector<uint32_t> extended = prompt128;
      extended.insert(extended.end(), prompt128.begin(), prompt128.begin() + 100);
      beginCold(executor, makeRequest(93, extended, 1), 0);
      require(!executor.beginRestore(93, 128, state, false, {}),
              "resident restore returned a read");
      executor.setDraftContextPlan(
          93, planDraftContext(128, static_cast<uint32_t>(extended.size()), {}));
      BatchPlan plan{.kind = WorkKind::Prefill,
                     .items = {{93, 100}},
                     .decodeStage = DecodeStage::Regular};
      ModelBatchItem item = withRevision({.requestId = 93,
                                          .logicalPosition = 128,
                                          .tokenCount = 100,
                                          .pageTable = pages});
      item.inputTokens = std::span<const uint32_t>(extended).subspan(128, 100);
      auto ticket =
          executor.submit(plan, std::span<const ModelBatchItem>(&item, 1), {});
      rejects([&] { static_cast<void>(ticket->wait()); },
              "draft capture does not continue the draft ring",
              "a capture continued a draft ring its restore skipped");
      executor.end(93);
      std::cout << "discontinuous_capture_fails=PASS\n";
    }
    requireFullWindowRestore(executor, backend, states);

    clearWarmupRunway(pages, lanes);
    const auto rowsBeforeInvalidWarmup = executor.telemetry().targetPrefillRows;
    for (uint32_t rows : {0U, model::ExecutionLimits::prefillTokenBudget + 1,
                          std::numeric_limits<uint32_t>::max()}) {
      rejects([&] { static_cast<void>(executor.warmupPrefill(rows)); },
              "invalid prefill warmup row count", "invalid warmup rows were accepted");
      require(executor.telemetry().targetPrefillRows == rowsBeforeInvalidWarmup,
              "invalid warmup rows reached the production prefill phase");
    }
    for (uint32_t rows : {32U, 128U, 512U}) {
      const auto smallerWarmup = executor.warmupPrefill(rows);
      require(smallerWarmup.wallSeconds >= executor.telemetry().lastPrefillWallSeconds &&
                  smallerWarmup.wallSeconds > 0 && smallerWarmup.lanes.size() == 1 &&
                  smallerWarmup.lanes[0].step.consumedPromptTokens == rows &&
                  smallerWarmup.lanes[0].committedTokens == rows,
              "parameterized warmup changed actual rows or omitted its measured result");
      if (rows == 32) {
        const auto repeatedWarmup = executor.warmupPrefill(rows);
        require(repeatedWarmup.lanes == smallerWarmup.lanes,
                "adjacent baseline prefill warmups changed their deterministic result");
      }
    }
    model::WarmupStepResult prefillWarmup =
        executor.warmupPrefill(model::ExecutionLimits::prefillTokenBudget);
    require(prefillWarmup.wallSeconds > 0.0,
            "real prefill warmup did not report timing");
    require(prefillWarmup.wallSeconds >= executor.telemetry().lastPrefillWallSeconds &&
                prefillWarmup.lanes.size() == 1 &&
                prefillWarmup.lanes[0].step.consumedPromptTokens ==
                    model::ExecutionLimits::prefillTokenBudget &&
                prefillWarmup.lanes[0].committedTokens ==
                    model::ExecutionLimits::prefillTokenBudget,
            "prefill warmup omitted production wall time or its deterministic result");
    const auto decodeWarmupsStarted = std::chrono::steady_clock::now();
    // A decode warmup of each width the runtime measures
    // (ExecutionLimits::measuredLanes), the widest's repeated.
    const std::vector<uint32_t> widths = model::ExecutionLimits::measuredLanes(lanes);
    std::vector<model::WarmupStepResult> batches;
    for (const uint32_t width : widths) batches.push_back(executor.warmupDecodeBatch(width));
    const double decodeWarmupSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - decodeWarmupsStarted).count();
    for (size_t i = 0; i < widths.size(); ++i) {
      const auto &batch = batches[i];
      require(widths[i] == 1 || batch.wallSeconds > 0.0,
              "real B" + std::to_string(widths[i]) + " decode warmup did not report timing");
      require(batch.lanes.size() == widths[i],
              "decode warmup omitted a batch-plan lane result");
      for (const auto &lane : batch.lanes)
        require(!lane.step.outputTokens.empty() && lane.committedTokens > 1,
                "decode warmup omitted its committed deterministic result");
    }
    const model::WarmupStepResult &widest = batches.back();
    const model::ModelTelemetry widestTelemetry =
        executor.telemetry();
    require(widest.wallSeconds >= widestTelemetry.lastDecodeWallSeconds,
            "decode warmup excluded production work from phase wall time");
    const auto repeatedWidest = executor.warmupDecodeBatch(lanes);
    require(repeatedWidest.lanes == widest.lanes,
            "repeated baseline B" + std::to_string(lanes) + " decode changed its deterministic result");
    std::cout << "prefill_2048_wall_seconds=" << prefillWarmup.wallSeconds;
    for (size_t i = 0; i < widths.size(); ++i)
      std::cout << " b" << widths[i] << "_cycle_wall_seconds=" << batches[i].wallSeconds;
    std::cout << " decode_warmups_seconds=" << decodeWarmupSeconds << '\n';
    model::WarmupStepResult historical =
        executor.warmupCompositeStateRestore();
    require(historical.wallSeconds > 0.0,
            "historical restore-continuation warmup did not complete");
    const model::ModelTelemetry historicalTelemetry =
        executor.telemetry();
    std::cout << "cache_restore_prefill_wall_seconds="
              << historicalTelemetry.lastPrefillWallSeconds
              << " cache_restore_b1_cycle_wall_seconds="
              << historicalTelemetry.lastDecodeWallSeconds << '\n';
    // An armed fault stops the split once, in the chunk whose evaluation
    // fails, which the GPU runs again alone, as every chunk after it.
    std::cout << "ane_ffn_reruns=" << historicalTelemetry.aneFfnReruns
              << (aneFfn && aneFfn->retired() ? " ane_ffn_stopped=" + aneFfn->reason() : std::string()) << '\n';
    require(!aneFfnFault || (aneFfn && aneFfn->retired() && historicalTelemetry.aneFfnReruns == 1),
            "an armed fault did not stop the split once");
    // --verify-rows auto's cycles, on a runtime of their own admitted in the
    // main one's place, whose decode warmups measure each warmed width's step
    // costs and remember each; then starts that recall them, which check
    // their level once and measure them all again only where that check
    // finds them stale (StepCosts::stale). The checks hold the rule, not a
    // timing: what a start measures follows the level the runtime reports.
    std::unordered_map<uint32_t, std::string> remembered;
    // The times each lane count was remembered since the last start.
    std::unordered_map<uint32_t, uint32_t> remembers;
    context.verifyRows = model::VerifyRows::Auto;
    context.recallStepCosts = [&](uint32_t lanes) -> std::optional<std::string> {
      const auto found = remembered.find(lanes);
      return found == remembered.end() ? std::nullopt : std::optional(found->second);
    };
    context.rememberStepCosts = [&](uint32_t lanes, std::string_view line) {
      remembered[lanes] = line;
      ++remembers[lanes];
    };
    context.forgetStepCosts = [&](uint32_t lanes) { remembered.erase(lanes); };
    // Whether the runtime holds a cost of every point of a lane count's
    // steps: measured, or recalled from a line of costs.
    const auto measured = [&](uint32_t lanes) {
      const std::vector<model::StepCosts::Point> points = model::RuntimeInstrumentation::stepPoints(*runtime, lanes);
      return !points.empty() &&
             std::ranges::all_of(points, [](const model::StepCosts::Point &p) { return p.milliseconds > 0.0; });
    };
    const auto budgeted = [&] {
      runtime.reset();
      const metal::AllocationResult budgetArenas =
          governedFor(governor, "the budgeted runtime's arenas")(arenaBytes, [&] { runtime.emplace(context); });
      require(static_cast<bool>(budgetArenas), "the budgeted runtime's arenas exceed the oracle Metal budget");
    };
    budgeted();
    const bool streamed = model.expertStore() != nullptr;
    requireBudgetedCyclesAreWellFormed(*runtime, pages, states, model.descriptor, samplingSeedTokens, streamed,
                                       sparseMoe, branched);
    requireRowsOfNoLane(*runtime, samplingSeedTokens);
    // A target whose experts stream measures no table: its cycles' cost line
    // prices its steps (model::CostLine).
    if (streamed) {
      require(remembered.empty() && model::RuntimeInstrumentation::stepPoints(*runtime, 1).empty(),
              "a target whose experts stream measured a step table");
      std::cout << "streamed_cost_line=PASS\n";
    }
    if (!streamed) {
      for (const uint32_t width : widths)
        require(measured(width) && remembers[width] == 1,
                "the decode warmups did not measure and remember " + std::to_string(width) + " lanes' step costs");
      const std::unordered_map<uint32_t, std::string> first = remembered;
      // A start that warms `warmed`: the widths it measures, or those but the
      // widest, as a start whose memory affords no more does.
      const auto warmups = [&](std::span<const uint32_t> warmed) {
        remembers.clear();
        budgeted();
        for (const uint32_t width : warmed) static_cast<void>(runtime->warmupDecodeBatch(width));
      };
      // A start that recalls every lane count checks their level once and
      // measures them all again exactly where the check found them stale
      // (its step more than kStale cheaper than the table), else none.
      const auto followsTheRule = [&](const std::unordered_map<uint32_t, std::string> &recalled,
                                      const std::string &what) {
        const std::optional<double> level = model::RuntimeInstrumentation::levelRatio(*runtime);
        require(level.has_value(), what + " did not check their level");
        const bool stale = model::StepCosts::stale(*level);
        for (const uint32_t width : widths)
          require(measured(width) && remembers[width] == (stale ? 1U : 0U) &&
                      (remembered.at(width) != recalled.at(width)) == stale,
                  what + (stale ? " found them stale and did not measure " : " found them level and measured ") +
                      std::to_string(width) + " lanes again");
        return *level;
      };
      clearWarmupRunway(pages, lanes);
      const auto recalledStarted = std::chrono::steady_clock::now();
      warmups(widths);
      const double recalledSeconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - recalledStarted).count();
      std::cout << "step_costs_level_ratio=" << followsTheRule(first, "a start that recalled its step costs") << '\n';
      // That start's runtime has served no cycle: its cost of history is none.
      clearWarmupRunway(pages, lanes);
      requireServedCyclesTeachHistoryCost(*runtime, samplingSeedTokens);
      clearWarmupRunway(pages, lanes);
      // Tables remembered at twice their cost, as a start on a busy Mac would
      // measure them: the next start finds them stale, as no Mac halves its
      // speed between two starts of one run, and measures them all again.
      for (auto &[lanes, line] : remembered) {
        std::istringstream text(first.at(lanes));
        std::ostringstream doubled;
        doubled << std::setprecision(9);
        for (std::string point; text >> point;) {
          const size_t colon = point.rfind(':');
          doubled << (doubled.tellp() > 0 ? " " : "") << point.substr(0, colon + 1) << 2.0 * std::stod(point.substr(colon + 1));
        }
        line = doubled.str();
      }
      const std::unordered_map<uint32_t, std::string> slowed = remembered;
      warmups(widths);
      const double slowedLevel = followsTheRule(slowed, "a start that recalled tables twice their cost");
      require(model::StepCosts::stale(slowedLevel), "a start that recalled tables twice their cost found them level");
      std::cout << "step_costs_slowed_ratio=" << slowedLevel << '\n';
      // The kept tables are one start's. A start that warms a width the kept
      // set has no table for measures every width it warms and replaces the
      // set; one that finds them stale replaces it too, so the tables of
      // widths it does not warm go.
      if (lanes > 1) {
        remembered.erase(lanes);
        warmups(widths);
        for (const uint32_t width : widths)
          require(measured(width) && remembers[width] == 1,
                  "a start that warmed past the kept tables did not measure and remember " + std::to_string(width) +
                      " lanes again");
        for (auto &[width, line] : remembered) line = slowed.at(width);
        warmups(std::span(widths).first(widths.size() - 1));
        const std::optional<double> level = model::RuntimeInstrumentation::levelRatio(*runtime);
        require(level && model::StepCosts::stale(*level) && !remembered.contains(lanes),
                "a start of fewer widths that recalled tables twice their cost kept the table of " +
                    std::to_string(lanes) + " lanes");
      }
      // A remembered line of points another build's classes made, beside the
      // first start's tables of the other lane counts: the lane count is not
      // recalled, so the start forgets the others and measures and remembers
      // them all. Its costs lie far below any step's, so that a line recalled
      // in error would pass its level check and keep every table. verify-budget
      // holds the refusal of a line of a point at no cost.
      remembered = first;
      const std::string foreign = "8:8:0.001 16:16:0.001";
      remembered[1] = foreign;
      warmups(widths);
      for (const uint32_t width : widths)
        require(measured(width) && remembers[width] == 1 && remembered[1] != foreign,
                "a start that recalled a line of another build's steps did not measure and remember " +
                    std::to_string(width) + " lanes again");
      std::cout << "recalled_step_costs=PASS decode_warmups_seconds=" << recalledSeconds << '\n';
    }
    std::cout << "model_runtime_oracle_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "model_runtime_oracle_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
