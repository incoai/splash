#pragma once

#include "metal/abi/KvExtent.h"
#include "model/Runtime.hpp"
#include "model/StepCosts.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace splash::model {
namespace spine_cpu { struct DraftInputs; }

// What tests impose on a Runtime beyond its serving API, defined only with
// SPLASH_RUNTIME_INSTRUMENTATION.
class RuntimeInstrumentation final {
public:
  // A single greedy cycle. Caller provides synchronized prefill/committed
  // taps and fresh KV/GDN snapshots. Read the new taps after ticket completion.
  static void stageSpine(Runtime &, uint64_t request, const spine_cpu::DraftInputs &,
                         std::span<const uint32_t> proposals);
  static spine_cpu::DraftInputs takeSpine(Runtime &, uint64_t request);
  static void enableSpine(Runtime &, uint64_t request);
  static void fixedTargetChain(Runtime &, uint64_t request, std::array<uint32_t,7> tokens,uint32_t depth=7);
  static std::vector<uint16_t> anchorTrace(Runtime &, uint64_t request);
  static std::array<uint32_t,7> proposeSpine(Runtime &, const ModelBatchItem &);
  static void loadSpine(Runtime &,
      const std::filesystem::path &draft, const std::vector<std::filesystem::path> &target);
  // The PLE rows the last decode step gathered for batch lane `lane`'s rows
  // of the step, each row's heads' in order (Qwen3.8-Flash-Next), until the
  // next decode step; none for a target without them.
  [[nodiscard]] static std::vector<uint32_t> lastTableRows(const Runtime &runtime, uint32_t lane);
  // fp32, the target's vocabulary per row; valid until the next command. A decode step's hold every logit only while
  // capturing (captureTargetLogits).
  [[nodiscard]] static std::span<const float> lastLogits(const Runtime &runtime, uint32_t lane);
  // Of the first chunk of the last prefill command: bf16 rows of each target layer the draft reads, hiddenSize values
  // each; valid until the next prefill.
  [[nodiscard]] static std::span<const uint16_t> lastCapturedRows(const Runtime &runtime);
  // Of the same chunk, three (t, h, w) per row.
  [[nodiscard]] static std::span<const uint32_t> lastTargetPositions(const Runtime &runtime);
  // Whether a command may lead: commandLimits() says no under VerifyRows::All.
  [[nodiscard]] static bool leads(const Runtime &runtime);
  // Whether a group's chunks run their experts in pairs.
  [[nodiscard]] static bool joinsExperts(const Runtime &runtime);
  // Later prefills' drafts read `rows` (capturedHiddenSize bf16 values each) for positions 0 on; no
  // rows restores the target's.
  static void replaceCapturedRows(Runtime &runtime, std::span<const uint16_t> rows);
  // Edges are [position][predecessor][candidate], the anchor predecessor 0; `unary` is without the
  // softcap, `first` the probabilities of the anchor's children its tree holds, 0 of others.
  struct DraftLattice final {
    std::vector<uint32_t> candidates;
    std::vector<float> unary;
    std::vector<float> edges;
    std::vector<float> first;
  };
  [[nodiscard]] static DraftLattice lastDraftLattice(const Runtime &runtime, uint32_t lane, uint32_t lanes);
  // Valid until the next command that selects.
  [[nodiscard]] static uint32_t lastVerifyRows(const Runtime &runtime, uint32_t lane);
  // A bit per row of the lane's rows from its first; valid until the next command that selects.
  [[nodiscard]] static uint32_t lastRetainedRows(const Runtime &runtime, uint32_t lane);
  // The most rows a decode step runs in one pass.
  [[nodiscard]] static uint32_t mostStepRows(const Runtime &runtime);
  // Every later decode step takes `rows` rows, verifying none estimated below `floor`; none gives
  // the choice back to the step costs.
  static void forceStepRows(Runtime &runtime, std::optional<uint32_t> rows, float floor = 0.0F);
  // The next decode cycle of a constrained request takes these {row, token} pairs in its tree.
  static void replaceTreeTokens(Runtime &runtime, uint64_t requestId,
                                std::vector<std::pair<uint32_t, uint32_t>> tokens);
  // A decode cycle's choice of its step (StepCosts::choose) and its outcome; `cost` is 0 before the
  // lane count is measured and where a floor sizes the cycle.
  struct StepChoice final {
    uint32_t lanes = 0;
    uint32_t rows = 0;
    uint32_t laneCap = 0;
    uint32_t chances = 0;
    double expected = 0.0;
    double cost = 0.0;
    uint32_t verified = 0;
    uint32_t retained = 0;
    double wallMilliseconds = 0.0;
    double gpuMilliseconds = 0.0;
    // Per thousand tokens of history (StepCosts::contextCost).
    double contextCost = 0.0;
    // The rows' floor, and the time a cost line observed, 0 without one (CostLine::observe).
    double floor = 0.0;
    double sampleMilliseconds = 0.0;
    // Whether the last cycle's tail ran its draft layers.
    bool continuesTail = false;
  };
  // The choices since the last take.
  [[nodiscard]] static std::vector<StepChoice> takeStepChoices(Runtime &runtime);
  // None without --verify-rows auto.
  [[nodiscard]] static std::vector<StepCosts::Point> stepPoints(const Runtime &runtime, uint32_t lanes);
  // The recalled tables' largest step over that step's median now.
  [[nodiscard]] static std::optional<double> levelRatio(const Runtime &runtime);
  // While capturing, heads give every logit, and a command that selects copies its lanes' before the policy rewrites
  // them in place; takeTargetLogits() reads and clears the last such command's.
  static void captureTargetLogits(Runtime &runtime, bool enabled);
  [[nodiscard]] static std::vector<std::vector<float>> takeTargetLogits(Runtime &runtime);
  // None until the request's first token is selected.
  [[nodiscard]] static std::optional<uint32_t> pendingToken(const Runtime &runtime, uint64_t requestId);
  // Valid until the request's next command or suspension.
  [[nodiscard]] static std::span<const uint32_t> lookupTokens(const Runtime &runtime, uint64_t requestId);
  // Valid until the request's next decode cycle.
  [[nodiscard]] static std::span<const uint32_t> lookupChain(const Runtime &runtime, uint64_t requestId);
  // As the last command left them; `index` is empty without a block index.
  struct LaneTables final {
    std::span<const SplashKvPage> pages;
    std::span<const SplashKvPage> index;
  };
  [[nodiscard]] static LaneTables laneTables(const Runtime &runtime, uint64_t requestId);
  // Counts images whose rows went since the last start with images too.
  [[nodiscard]] static size_t imageEntries(const Runtime &runtime);
};

} // namespace splash::model
