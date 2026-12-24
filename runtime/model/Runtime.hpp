#pragma once

#include "model/ModelFactory.hpp"
#include "model/VerifyBudget.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace splash::model {

class RuntimeInstrumentation;

// A proposal head's (Gemma 4's MTP drafter's) cycles, of one request or of the
// requests a runtime ended: the chains it drafted, of them those a cycle that
// committed verified; the cycles it drafted none, by cause (a constrained
// prompt's first selection, which leaves no hidden row; another cycle without
// one, such as a resumed request's first; a grammar's forced chain, a thinking
// end or K/V only on the SSD; a lookup chain's match; a step that laid the
// chain no row); and of the verified chains, those whose draft at each depth
// (from 1) the target accepted. Its chains' time is their cycles' (the step
// costs' and the decode timings').
struct HeadDraftCounts final {
  enum Skip : uint32_t { ConstrainedPrefill, FirstCycle, Other, Lookup, NoRows, kSkips };
  uint64_t requests = 0;
  // Its chains drafted, those of them over a keep-list's narrow head
  // (Gemma4MtpChain::narrow), and those verified.
  uint64_t drafted = 0, narrow = 0, verified = 0;
  std::array<uint64_t, kSkips> skipped{};
  std::array<uint64_t, 16> accepted{};
  // Lookup chains one step of the head judged (kHeadJudgeMatch), and those it
  // overruled, whose cycles its own chain took.
  uint64_t judged = 0, overruled = 0;

  void add(const HeadDraftCounts &other);
  // As a log line's parts: " · drafted 40 (narrow head 38, full 2) · verified 37 · ...", the accepted
  // ones of depths 1 to `depth`.
  [[nodiscard]] std::string describe(uint32_t depth) const;
};

class Runtime final : public RuntimeModel {
public:
  explicit Runtime(RuntimeContext context);
  ~Runtime() override;
  void checkHealth() override;
  [[nodiscard]] std::optional<uint32_t> statesToActivate() const noexcept override;
  [[nodiscard]] uint64_t idleBufferBytes(uint32_t evictedStates, bool afterStart,
                                         bool keepLane) const noexcept override;
  [[nodiscard]] uint64_t startStateBytes() const noexcept override;
  [[nodiscard]] uint64_t imageStartBytes(const ModelRequest &request) const override;
  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] CommandWork prefillWork(std::span<const PrefillLane> lanes, uint32_t first,
                                        uint32_t passesLeft) const override;
  [[nodiscard]] std::span<ElasticPool *const> pools() noexcept override;
  [[nodiscard]] WeightMemory *stepScratch() noexcept override;

  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;

  // Direct native-oracle entry point. Production admission uses
  // begin() and installs its cache-aware plan explicitly.
  void beginColdRequest(const ModelRequest &request, uint32_t stateLane);
  [[nodiscard]] StateAdmission
  begin(const ModelRequest &request) override;
  void suspend(uint64_t requestId) override;
  [[nodiscard]] StateAdmission
  resume(const ModelRequest &request) override;
  [[nodiscard]] std::unique_ptr<StateRestore> beginRestore(
      uint64_t requestId, uint32_t boundary,
      std::shared_ptr<const CompositeState> state, bool restoreDraft,
      std::function<void()> completion) override;
  void setDraftContextPlan(uint64_t requestId, DraftContextPlan plan) override;
  [[nodiscard]] std::vector<ModelStepResult>
  prefill(const BatchPlan &plan, std::span<const ModelBatchItem> items);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
              std::function<void()> completion) override;
  [[nodiscard]] std::vector<ModelStepResult>
  decode(const BatchPlan &plan, std::span<const ModelBatchItem> items);
  [[nodiscard]] std::shared_ptr<StateReservation>
  reserveState(uint64_t requestId, uint32_t tokens, metal::AllocationFailure &refusal) override;
  [[nodiscard]] bool capturesInDecode() const noexcept override;
  [[nodiscard]] std::shared_ptr<StateReservation> borrowReply(uint64_t requestId) override;
  [[nodiscard]] uint32_t stagedReply(uint64_t requestId) const noexcept override;
  [[nodiscard]] std::shared_ptr<const CompositeState>
  finishReply(uint64_t requestId, const std::function<void(uint64_t)> &fund) override;
  [[nodiscard]] std::shared_ptr<const CompositeState>
  snapshot(uint64_t requestId) override;
  [[nodiscard]] bool canSnapshotToDisk() const noexcept override;
  [[nodiscard]] std::unique_ptr<StateOffload>
  snapshotToDisk(uint64_t requestId, std::function<void()> completion) override;
  [[nodiscard]] uint64_t stagingShortfall(uint64_t requestId, uint32_t pages) const override;
  [[nodiscard]] uint64_t hotFloorBytes(uint32_t lanes) const override;
  [[nodiscard]] uint64_t hotFloorShortfall(std::span<const uint64_t> requestIds) const override;
  [[nodiscard]] ModelMemoryAdmission reserveSpilledReads(uint64_t requestId, SpilledReadNeed need) override;
  [[nodiscard]] uint64_t releaseIdleBuffer(bool keepLane) noexcept override;
  [[nodiscard]] std::optional<std::string>
  provideMask(uint64_t requestId, std::span<const uint32_t> words, std::span<const uint32_t> forced) override;
  void end(uint64_t requestId) override;

  [[nodiscard]] std::vector<uint32_t> prefillRowClasses() const override;
  [[nodiscard]] std::string activationsDescription(uint32_t contextTokens) const override;
  [[nodiscard]] WarmupStepResult warmupPrefill(uint32_t rows) override;
  [[nodiscard]] WarmupStepResult
  warmupDecodeBatch(uint32_t width) override;
  [[nodiscard]] WarmupStepResult prepareDecodeBatch(uint32_t width) override;
  [[nodiscard]] WarmupStepResult
  warmupCompositeStateRestore() override;
  [[nodiscard]] ModelMemoryActual
  actualRuntimeMemory() const override;

  [[nodiscard]] ModelTelemetry
  telemetry() const noexcept override;
  void setAneFfn(ops::AneFfn *split) override;
  void withPrefillFfn(const PrefillFfnUse &use) override;

private:
  // The state lane of a resident request; the storage checks that its
  // committed state can be cached.
  [[nodiscard]] uint32_t residentLane(uint64_t requestId) const;
  void finishRestore(uint64_t requestId, uint32_t boundary, bool restoreDraft);
  void prepareWarmupDecode(uint64_t requestId, uint32_t anchor);
  // A decode warmup's or a step measurement's lanes, cold, each one of
  // `items`, a prefill item of its request id and pages: lane k on state lane
  // lanes - 1 - k, its prompt the token k, its answer and flags `request`'s;
  // their prompts in one prefill command, then each anchor forced
  // (prepareWarmupDecode).
  void beginWarmupLanes(ModelRequest request, std::span<const ModelBatchItem> items);
  // The step costs of `width` lanes on this machine (StepCosts::measure),
  // from passes of a cycle of each of their points.
  void measureDecodeSteps(uint32_t width);
  [[nodiscard]] StateAdmission beginAt(const ModelRequest &request,
                                       uint32_t stateLane);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  prefillAsync(const BatchPlan &plan, std::span<const ModelBatchItem> items,
               std::function<void()> completion);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  decodeAsync(const BatchPlan &plan, std::span<const ModelBatchItem> items,
              std::function<void()> completion);

  friend class RuntimeInstrumentation;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model
