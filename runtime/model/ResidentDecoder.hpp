#pragma once

#include "model/Model.hpp"
#include "model/NemoChonk.hpp"
#include "model/RowCosts.hpp"
#include "model/StepCosts.hpp"
#include "model/WeightMemory.hpp"

#include <optional>
#include <unordered_map>

namespace splash::model {

// A target with its own predictor has no external draft. Each lane owns its
// recurrent state. After preemption the engine replays the committed tokens,
// so no page alone is a reusable prompt.
class ResidentDecoder final : public Model, public kv::ExtentStorage {
public:
  static constexpr std::string_view family = NemoChonk::family;
  static constexpr uint32_t maximumContext = NemoChonk::maximumContext;
  static constexpr uint32_t maximumLanes = NemoChonk::maximumLanes;
  static constexpr uint32_t vocabulary = NemoChonk::vocabulary;
  static constexpr bool imageRowSeparators = NemoChonk::imageRowSeparators;
  static constexpr uint32_t imagePatchPixels = NemoChonk::imagePatchPixels;
  using ExpertStreaming = NemoExpertStreaming;
  static NemoLayout weightLayout(const std::filesystem::path &directory) {
    return NemoChonk::weightLayout(directory);
  }
  static void validateFiles(const std::filesystem::path &directory,
                            const std::optional<std::filesystem::path> &draftDirectory, bool vision) {
    NemoChonk::validateFiles(directory, draftDirectory, vision);
  }
  static uint64_t packedExpertBytes(const std::filesystem::path &directory, bool externalDraft) {
    return NemoChonk::packedExpertBytes(directory, externalDraft);
  }
  static uint64_t minimumExpertMemoryBytes() noexcept { return NemoChonk::minimumExpertMemoryBytes(); }
  static uint64_t totalExpertMemoryBytes() noexcept { return NemoChonk::totalExpertMemoryBytes(); }
  static uint64_t nonExpertBytes(uint32_t context, uint32_t lanes = 1, NemoLayout layout = {},
                                 bool externalDraft = false, uint32_t imagePatches = 0,
                                 bool streamedExperts = false) {
    return NemoChonk::nonExpertBytes(context, lanes, layout, externalDraft, imagePatches, streamedExperts);
  }
  static uint64_t requiredBytes(uint32_t context, uint32_t lanes = 1, NemoLayout layout = {},
                                uint64_t expertMemoryBytes = 0, bool externalDraft = false, uint32_t imagePatches = 0);
  // Rows the model's workspace holds: a prefill chunk, or a decode step of
  // every lane with its most verification rows, whichever is more.
  static uint32_t workspaceRows(uint32_t context, uint32_t lanes, bool streamedExperts) noexcept;
  ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                  uint32_t imagePatches, uint32_t lanes = 1, bool quantizeTrunk = false,
                  NemoExpertStreaming expertStreaming = {},
                  std::optional<std::filesystem::path> draftDirectory = std::nullopt,
                  metal::AllocationAdmission admit = metal::admittedWithin, bool int8Activations = false);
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
  std::optional<std::string> provideMask(uint64_t id, std::span<const uint32_t> words,
                                         std::span<const uint32_t> forced) override;
  std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                            std::function<void()> completion) override;

  [[nodiscard]] ModelTelemetry telemetry() const noexcept { return telemetry_; }
  void preparePipelines() { model_.preparePipelines(); }
  WeightMemory &weightMemory() noexcept { return model_.weightMemory(); }
  void setKvMemory(WeightMemory *kv) noexcept { model_.setKvMemory(kv); }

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
  metal::AllocationAdmission admit_;
  NemoChonk model_;
  // The measured cost of a decode cycle's rows (CostLine), which sets each
  // lane's built-in predictor depth; none with an external draft.
  std::optional<CostLine> costLine_;
  // The measured cost of a cycle by its lanes and rows, which picks an
  // unconstrained cycle's depths; none with an external draft.
  std::optional<RowCosts<NemoChonk::predictionDepth>> rowCosts_;
  std::vector<std::optional<uint64_t>> laneOwner_;
  std::unordered_map<uint64_t, std::unique_ptr<Sequence>> sequences_;
};

} // namespace splash::model
