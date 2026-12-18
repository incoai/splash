#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/LatentExperts.h"
#include "model/ElasticPool.hpp"
#include "model/ExpertStoreStats.hpp"
#include "model/GgufImage.hpp"
#include "model/WeightSource.hpp"
#include "ops/PagedKv.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>

namespace splash {
struct ModelRequest;
}

namespace splash::model {

class WeightMemory;

struct NemoDraftOptions final {
  uint32_t allowMask = 0;
  float invTemperature = 0.0f;
  uint64_t seed = 0;
  float filterCutoffOffset = 0.0f;
  bool gpuFilterLogits = false;
};

struct NemoFilteredLogits final {
  float maxVal = 0.0f;
  bool nonfinite = false;
  bool overflow = false;
  double sumExp = 0.0;
  std::span<const TextCandidate> candidates;
};

struct NemoExpertStreaming final {
  // 0 disables streaming (all routed experts stay resident).
  uint64_t memoryBytes = 0;
  // Minimum floor retained under pressure (0 -> automatic 85% floorShare).
  uint64_t floorBytes = 0;
};

struct NemoLaneSubmit final {
  uint32_t lane = 0;
  std::span<const uint32_t> tokens;
  bool last = false;
  std::span<const uint32_t> pages;
  uint32_t proposals = 0;
  NemoDraftOptions options = {};
  uint32_t externalProposals = 0;
};

// Resident causal text model supporting up to ExecutionLimits::maximumBatchWidth
// concurrent lanes. Each lane owns its recurrent state and final logits.
class NemoChonk final {
public:
  static constexpr std::string_view family = "NemoChonk-Nano-95B-A7B";
  static constexpr uint32_t vocabulary = 262144;
  static constexpr uint32_t maximumContext = 1048576;
  static constexpr uint32_t predictionDepth = 3;
  static constexpr uint32_t maxExternalProposals = 7;
  static constexpr uint32_t imagePatchPixels = 14;
  static constexpr uint32_t expertLayers = 29;
  static bool isResidentRoot(const std::filesystem::path &root);
  static bool trunkIsQ8(const std::filesystem::path &directory);
  static void inspect(const std::filesystem::path &directory, bool vision);
  static void inspectGguf(const std::filesystem::path &targetHeaders, bool vision,
                          std::optional<gguf::WeightModes> *weights = nullptr);
  static void inspectVisionGguf(const std::filesystem::path &visionDirectory, SourceContents contents);
  static uint64_t minimumExpertMemoryBytes() noexcept;
  static uint64_t totalExpertMemoryBytes() noexcept;
  static uint64_t nonExpertBytes(uint32_t context, uint32_t lanes = 1, bool quantizeTrunk = false);
  static uint64_t requiredBytes(uint32_t context, uint32_t lanes = 1, bool quantizeTrunk = false,
                                uint64_t expertMemoryBytes = 0);
  NemoChonk(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context, uint32_t chunk,
            uint32_t imagePatches = 0, uint32_t lanes = 1, bool quantizeTrunk = false,
            NemoExpertStreaming expertStreaming = {});
  ~NemoChonk();
  WeightMemory &weightMemory() noexcept;
  [[nodiscard]] std::span<ElasticPool *const> pools() noexcept;
  [[nodiscard]] std::optional<ExpertStoreStats> expertStoreStats() const;
  [[nodiscard]] bool streamsExperts() const noexcept;
  [[nodiscard]] bool hasPredictor() const noexcept;
  [[nodiscard]] metal::AllocationResult growExpertChunk(const metal::AllocationAdmission &admit);
  uint64_t visionArenaBytes() const noexcept;
  [[nodiscard]] uint32_t lanes() const noexcept;
  [[nodiscard]] uint32_t context() const noexcept;
  [[nodiscard]] uint32_t poolPages() const noexcept;
  void reset(bool predict = false, uint32_t lane = 0);
  void prepareImages(const ModelRequest &request, uint32_t lane = 0);
  void dropImages(uint32_t lane = 0);
  using DraftOptions = NemoDraftOptions;
  using LaneSubmit = NemoLaneSubmit;
  [[nodiscard]] metal::CommandTicket submit(std::span<const uint32_t> tokens, bool last,
                                             std::span<const uint32_t> pages, metal::CommandCompletion completion,
                                             uint32_t proposals = 0, DraftOptions options = {});
  [[nodiscard]] metal::CommandTicket submitBatch(std::span<const LaneSubmit> batch,
                                                  metal::CommandCompletion completion);
  [[nodiscard]] uint32_t proposal(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] uint32_t verifiedArgmax(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] std::span<const float> verifiedLogits(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] std::span<const float> draftLogits(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] std::optional<NemoFilteredLogits> verifiedFiltered(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] std::optional<NemoFilteredLogits> draftFiltered(uint32_t index, uint32_t lane = 0) const;
  void commit(uint32_t acceptedProposals, uint32_t lane = 0, bool copyLogits = true);
  void finishStep(uint32_t lane = 0, bool copyLogits = true);
  [[nodiscard]] std::span<const float> logits(uint32_t lane = 0) const;
  static uint64_t pageBytes();
  static uint64_t stateSnapshotBytes();
  void captureState(uint32_t lane, std::span<uint8_t> dst) const;
  void restoreState(uint32_t lane, uint32_t boundary, std::span<const uint8_t> src, bool predict);
  static constexpr uint32_t pageCount(uint32_t context) {
    // The engine reserves a complete verify block at the last position,
    // even for a target that uses only its first row.
    return (context + SPLASH_SPECULATIVE_SCRATCH_TOKENS + kv::kPageTokens - 1) / kv::kPageTokens;
  }
  static constexpr uint32_t poolPageCount(uint32_t context, uint32_t lanes = 1) {
    const uint64_t maxPages = pageCount(maximumContext);
    const uint64_t scaled = uint64_t{lanes ? lanes : 1u} * pageCount(context);
    return static_cast<uint32_t>(scaled < maxPages ? scaled : maxPages);
  }
  void copyPage(uint32_t from, uint32_t to);
  void clearPage(uint32_t page);
  [[nodiscard]] std::span<const float> append(std::span<const uint32_t> tokens);
  [[nodiscard]] uint32_t length(uint32_t lane = 0) const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model
