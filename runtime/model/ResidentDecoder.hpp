#pragma once

#include "model/Model.hpp"
#include "model/NemoChonk.hpp"
#include "model/WeightMemory.hpp"

#include <algorithm>
#include <unordered_map>

namespace splash::model {

struct NemoVerification final {
  uint32_t proposals;
  bool gpuArgmax;
  bool gpuFilter;
};

// The bonus after all accepted proposals is sampled before the next step.
// Reserve one unforced position for it. At a forced close sample on the host.
inline NemoVerification planNemoVerification(uint32_t proposals, float temperature, bool gpuEligible,
                                              uint32_t generated, const ThinkingBudget *activeBudget) {
  if (activeBudget) {
    if (generated >= activeBudget->tokens) return {0, false, false};
    proposals = std::min(proposals, activeBudget->tokens - generated - 1);
  }
  if (temperature && !gpuEligible) proposals = 0;
  return {proposals, gpuEligible && !temperature, gpuEligible && temperature > 0.0f};
}

// A target with its own predictor has no external draft. Each lane owns its
// recurrent state. After preemption the engine replays the committed tokens,
// so no page alone is a reusable prompt.
class ResidentDecoder final : public Model, public kv::ExtentStorage {
public:
  static constexpr std::string_view family = NemoChonk::family;
  static constexpr uint32_t maximumContext = NemoChonk::maximumContext;
  static constexpr uint32_t vocabulary = NemoChonk::vocabulary;
  static constexpr uint32_t imagePatchPixels = NemoChonk::imagePatchPixels;
  using ExpertStreaming = NemoExpertStreaming;
  static bool trunkIsQ8(const std::filesystem::path &directory) { return NemoChonk::trunkIsQ8(directory); }
  static uint64_t minimumExpertMemoryBytes() noexcept { return NemoChonk::minimumExpertMemoryBytes(); }
  static uint64_t totalExpertMemoryBytes() noexcept { return NemoChonk::totalExpertMemoryBytes(); }
  static uint64_t nonExpertBytes(uint32_t context, uint32_t lanes = 1, bool quantizeTrunk = false) {
    return NemoChonk::nonExpertBytes(context, lanes, quantizeTrunk);
  }
  static uint64_t requiredBytes(uint32_t context, uint32_t lanes = 1, bool quantizeTrunk = false,
                                uint64_t expertMemoryBytes = 0);
  ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                  uint32_t imagePatches, uint32_t lanes = 1, bool quantizeTrunk = false,
                  NemoExpertStreaming expertStreaming = {});
  ~ResidentDecoder() override;
  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] StateAdmission begin(const ModelRequest &request) override;
  void suspend(uint64_t id) override;
  [[nodiscard]] StateAdmission resume(const ModelRequest &request) override;
  void end(uint64_t id) override;
  std::unique_ptr<StateRestore> beginRestore(uint64_t id, uint32_t boundary,
                                            std::shared_ptr<const CompositeState> state, bool restoreDraft,
                                            std::function<void()> completion) override;
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}
  std::shared_ptr<StateReservation> reserveState(uint64_t id, uint32_t tokens,
                                                 metal::AllocationFailure &refusal) override;
  std::shared_ptr<const CompositeState> snapshot(uint64_t id) override;
  uint64_t releaseIdleBuffer(bool) noexcept override { return 0; }
  [[nodiscard]] std::span<ElasticPool *const> pools() noexcept override { return model_.pools(); }
  [[nodiscard]] std::optional<ExpertStoreStats> expertStoreStats() const { return model_.expertStoreStats(); }
  [[nodiscard]] metal::AllocationResult growExpertChunk(const metal::AllocationAdmission &admit) {
    return model_.growExpertChunk(admit);
  }
  std::optional<std::string> provideMask(uint64_t id, std::span<const uint32_t> words,
                                         std::span<const uint32_t> forced) override;
  std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                            std::function<void()> completion) override;

  [[nodiscard]] ModelTelemetry telemetry() const noexcept { return telemetry_; }
  WeightMemory &weightMemory() noexcept { return model_.weightMemory(); }

  uint32_t pageCount() const noexcept override { return pages_; }
  uint32_t extentPages() const noexcept override { return pages_; }
  uint64_t bytesPerPage(kv::PageForm form) const noexcept override;
  metal::AllocationResult allocateExtent(uint32_t extent, kv::PageForm form) override;
  void releaseExtent(uint32_t extent) override;
  void copyPages(std::span<const kv::PageCopy> copies) override;
  void clearPages(std::span<const uint32_t> pages) override;

private:
  struct Sequence;
  ModelTelemetry telemetry_;
  uint32_t lanes_;
  uint32_t commandRows_;
  uint32_t pages_;
  uint32_t maxCachedStates_;
  std::shared_ptr<std::atomic<uint32_t>> liveStates_;
  bool allocated_ = false;
  NemoChonk model_;
  std::vector<std::optional<uint64_t>> laneOwner_;
  std::unordered_map<uint64_t, std::unique_ptr<Sequence>> sequences_;
};

} // namespace splash::model
