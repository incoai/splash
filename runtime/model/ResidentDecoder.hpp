#pragma once

#include "model/Model.hpp"
#include "model/NemoChonk.hpp"
#include "model/SlotFile.hpp"
#include "model/WeightMemory.hpp"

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
  static uint64_t minimumExpertMemoryBytes() noexcept { return NemoChonk::minimumExpertMemoryBytes(); }
  static uint64_t minimumExpertMemoryBytes(const std::filesystem::path &directory, bool externalDraft) {
    return NemoChonk::minimumExpertMemoryBytes(directory, externalDraft);
  }
  static uint64_t totalExpertMemoryBytes() noexcept { return NemoChonk::totalExpertMemoryBytes(); }
  static bool expertsNeedStore() noexcept { return NemoChonk::expertsNeedStore(); }
  static uint64_t nonExpertBytes(uint32_t context, uint32_t lanes = 1, NemoLayout layout = {},
                                 bool externalDraft = false, uint32_t imagePatches = 0,
                                 bool streamedExperts = false) {
    return NemoChonk::nonExpertBytes(context, lanes, layout, externalDraft, imagePatches, streamedExperts);
  }
  static uint64_t requiredBytes(uint32_t context, uint32_t lanes = 1, NemoLayout layout = {},
                                uint64_t expertMemoryBytes = 0, bool externalDraft = false, uint32_t imagePatches = 0);
  ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                  uint32_t imagePatches, uint32_t lanes = 1, bool quantizeTrunk = false,
                  NemoExpertStreaming expertStreaming = {},
                  std::optional<std::filesystem::path> draftDirectory = std::nullopt,
                  metal::AllocationAdmission admit = metal::admittedWithin,
                  const std::filesystem::path &outputKeepList = {},
                  const std::filesystem::path &mtpKeepList = {}, bool aneDelta = false,
                  uint32_t rowBits = 0, bool headScreen = false, bool int8Activations = false, NemoKv kv = {});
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
  // A reply's rows leave states the next turn resumes from; an external draft's window is not kept by row.
  [[nodiscard]] bool capturesInDecode() const noexcept override { return !model_.hasExternalDraft(); }
  std::shared_ptr<StateReservation> reserveState(uint64_t id, uint32_t tokens,
                                                 metal::AllocationFailure &refusal) override;
  std::shared_ptr<const CompositeState> snapshot(uint64_t id) override;
  [[nodiscard]] bool capsStates() const noexcept override { return true; }
  // The SSD copies of cached states: their file, whose slots hold a state's
  // stateBytes(), set before the first request, and a state an earlier
  // process left there.
  void keepStatesIn(std::shared_ptr<SlotFile> file) noexcept { stateFile_ = std::move(file); }
  [[nodiscard]] uint64_t stateBytes() const noexcept { return model_.snapshotBytes(); }
  [[nodiscard]] std::shared_ptr<const CompositeState> adoptState(const SlotRecord &record) const;
  [[nodiscard]] bool canSnapshotToDisk() const noexcept override { return stateFile_ && stateFile_->takesWrite(); }
  std::unique_ptr<StateOffload> snapshotToDisk(uint64_t id, std::function<void()> completion) override;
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
  [[nodiscard]] bool extentAllocated() const noexcept { return allocated_; }
  void copyPages(std::span<const kv::PageCopy> copies) override;
  void clearPages(std::span<const uint32_t> pages) override;
  [[nodiscard]] std::vector<std::span<std::byte>> pageSpans(uint32_t page) const { return model_.pageSpans(page); }
  void coarsenPage(uint32_t page) const { model_.coarsenPage(page); }
  [[nodiscard]] uint64_t pageSpanBytes() const noexcept { return model_.pageSpanBytes(); }

private:
  struct Sequence;
  // The lane the request holds; std::logic_error without one.
  [[nodiscard]] uint32_t laneOf(uint64_t id) const;
  ModelTelemetry telemetry_;
  uint32_t lanes_;
  uint32_t commandRows_;
  uint32_t pages_;
  uint32_t maxCachedStates_;
  std::shared_ptr<std::atomic<uint32_t>> liveStates_;
  std::shared_ptr<SlotFile> stateFile_;
  bool allocated_ = false;
  metal::AllocationAdmission admit_;
  NemoChonk model_;
  std::vector<std::optional<uint64_t>> laneOwner_;
  std::unordered_map<uint64_t, std::unique_ptr<Sequence>> sequences_;
};

} // namespace splash::model
