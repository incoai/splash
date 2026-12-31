#pragma once

#include "model/ModelFactory.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace splash::model {

class RuntimeInstrumentation;

class Runtime final : public RuntimeModel {
public:
  explicit Runtime(RuntimeContext context);
  ~Runtime() override;
  void checkHealth() override;
  [[nodiscard]] std::shared_ptr<const PreparedLoraAdapter>
  prepareRequestAdapter(const std::filesystem::path &path, const metal::AllocationAdmission &admit,
                        const AdapterReuse &reuse, bool baseResident, const AdapterOwner &owner) override;
  void releaseAdapterWorkspace() noexcept override;
  [[nodiscard]] std::optional<uint32_t> statesToActivate() const noexcept override;
  [[nodiscard]] uint64_t idleBufferBytes(uint32_t evictedStates, bool afterStart,
                                         bool keepLane) const noexcept override;
  [[nodiscard]] uint64_t startStateBytes() const noexcept override;
  [[nodiscard]] uint64_t imageStartBytes(const ModelRequest &request) const override;
  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] const void *routedPrefillAdapter(const RequestAdapter &adapter) const noexcept override;
  [[nodiscard]] bool readIdle() override;
  [[nodiscard]] CommandWork prefillWork(std::span<const PrefillLane> lanes) const override;
  [[nodiscard]] std::span<ElasticPool *const> pools() noexcept override;
  [[nodiscard]] WeightMemory *stepScratch() noexcept override;

  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;

  // For the native oracle: production calls begin() and installs its own cache-aware plan.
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
  [[nodiscard]] PromptReads *promptReads() const noexcept override;
  [[nodiscard]] std::vector<ModelStepResult>
  prefill(const BatchPlan &plan, std::span<const ModelBatchItem> items);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
              std::function<void()> completion) override;
  [[nodiscard]] bool awaitsImages(const BatchItem &item) const override;
  [[nodiscard]] bool encodesImage(uint64_t requestId) const override;
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  encodeImages(std::span<const BatchItem> items, double milliseconds, std::function<void()> completion) override;
  [[nodiscard]] std::vector<ModelStepResult>
  decode(const BatchPlan &plan, std::span<const ModelBatchItem> items);
  [[nodiscard]] std::shared_ptr<StateReservation>
  reserveState(uint64_t requestId, uint32_t tokens, metal::AllocationFailure &refusal) override;
  [[nodiscard]] bool capturesInDecode() const noexcept override;
  [[nodiscard]] std::shared_ptr<StateReservation> borrowReply(uint64_t requestId) override;
  [[nodiscard]] uint32_t stagedReply(uint64_t requestId) const noexcept override;
  [[nodiscard]] std::shared_ptr<const CompositeState>
  finishReply(uint64_t requestId) override;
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
  [[nodiscard]] WarmupStepResult warmupPrefill(uint32_t rows, PrefillWarmup warmup = PrefillWarmup::Run) override;
  [[nodiscard]] bool runsDecodeWarmup(uint32_t width) const override;
  [[nodiscard]] WarmupStepResult
  warmupDecodeBatch(uint32_t width) override;
  void prepareDecodeBatches(std::span<const uint32_t> widths,
                            const std::function<void(uint32_t width)> &prepared) override;
  [[nodiscard]] WarmupStepResult
  warmupCompositeStateRestore() override;
  [[nodiscard]] ModelMemoryActual
  actualRuntimeMemory() const override;

  [[nodiscard]] ModelTelemetry
  telemetry() const noexcept override;
  void setAneFfn(ops::AneFfn *split) override;
  void withPrefillFfn(const PrefillFfnUse &use) override;

private:
  // A resident request's state lane, once the storage checked that its committed state can be cached.
  [[nodiscard]] uint32_t residentLane(uint64_t requestId) const;
  void finishRestore(uint64_t requestId, uint32_t boundary, bool restoreDraft);
  void prepareWarmupDecode(uint64_t requestId, uint32_t anchor);
  // Cold lanes with their anchors forced (prepareWarmupDecode), for a warmup or a step measurement: lane k on state
  // lane lanes - 1 - k, its prompt the token k, one prefill command for all.
  void beginWarmupLanes(ModelRequest request, std::span<const ModelBatchItem> items);
  // From passes of a cycle of each point of the costs (StepCosts::measure).
  void measureDecodeSteps(uint32_t width);
  [[nodiscard]] StateAdmission beginAt(const ModelRequest &request,
                                       uint32_t stateLane);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  prefillAsync(const BatchPlan &plan, std::span<const ModelBatchItem> items,
               std::function<void()> completion);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  decodeAsync(const BatchPlan &plan, std::span<const ModelBatchItem> items,
              std::function<void()> completion);

  std::unique_ptr<AdapterOwner::Commit>
  reserveAdapterWorkspace(const PreparedLoraAdapter *version, uint32_t sharedWidth,
                          const metal::AllocationAdmission &admit);
  friend class RuntimeInstrumentation;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model
