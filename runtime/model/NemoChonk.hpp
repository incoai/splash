#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/LatentExperts.h"
#include "model/ElasticPool.hpp"
#include "model/ExpertStoreStats.hpp"
#include "model/GgufImage.hpp"
#include "model/WeightSource.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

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
  float minP = 0.0f;
};

struct NemoFilteredLogits final {
  float maxVal = 0.0f;
  bool nonfinite = false;
  bool overflow = false;
  double sumExp = 0.0;
  std::span<const TextCandidate> candidates;
};

struct NemoProposalDist final {
  uint32_t token = 0;
  std::span<const uint32_t> candidates;
  std::span<const float> probs;
};

struct NemoLayout final {
  bool q8Trunk = false;
  bool hasPredictor = true;
  bool int8Activations = false;
  bool mlxExperts = false;
};

struct NemoExpertStreaming final {
  // 0 disables streaming (all routed experts stay resident).
  uint64_t memoryBytes = 0;
  // Minimum floor retained under pressure (0 -> automatic 85% floorShare).
  uint64_t floorBytes = 0;
  // Retain demand decode reads in OS file cache outside memoryBytes (--expert-file-cache).
  bool fileCache = false;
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

// Resident causal text model supporting up to NemoChonk::maximumLanes
// concurrent lanes. Each lane owns its recurrent state and final logits.
class NemoChonk final {
public:
  static constexpr std::string_view family = "NemoChonk-Nano-95B-A7B";
  static constexpr uint32_t hiddenWidth = WIDE_WIDTH;
  static constexpr uint32_t vocabulary = 262144;
  static constexpr uint32_t maximumContext = 1048576;
  // The shared engine's batch width (ExecutionLimits::maximumBatchWidth).
  static constexpr uint32_t maximumLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  static constexpr uint32_t predictionDepth = 3;
  static constexpr uint32_t firstTextToken = 1000;
  static constexpr uint32_t maxExternalProposals = 7;
  // The most rows one lane's decode step runs: its token and its proposals.
  static constexpr uint32_t maxDecodeRowsPerLane =
      1u + std::max({predictionDepth, maxExternalProposals, SPLASH_DRAFT_PROPOSAL_TOKENS});
  static constexpr std::array<uint32_t, 5> draftTapLayers = {5u, 21u, 39u, 57u, 72u};
  static constexpr bool imageRowSeparators = true;
  static constexpr uint32_t imagePatchPixels = 14;
  static constexpr uint32_t expertLayers = 29;
  static constexpr uint32_t streamedPrefillGroupChunks = 4;
  static bool isResidentRoot(const std::filesystem::path &root);
  static NemoLayout weightLayout(const std::filesystem::path &directory);
  // Resident MLX banks, including the embedded predictor only when loaded.
  static uint64_t packedExpertBytes(const std::filesystem::path &directory, bool externalDraft);
  static void inspect(const std::filesystem::path &directory, bool vision);
  static void inspectGguf(const std::filesystem::path &targetHeaders, bool vision,
                          std::optional<gguf::WeightModes> *weights = nullptr);
  static void inspectVisionGguf(const std::filesystem::path &visionDirectory, SourceContents contents);
  static void inspectDraft(const std::filesystem::path &configPath);
  static void validateFiles(const std::filesystem::path &directory,
                            const std::optional<std::filesystem::path> &draftDirectory, bool vision);
  static uint64_t minimumExpertMemoryBytes() noexcept;
  static uint64_t totalExpertMemoryBytes() noexcept;
  static uint64_t nonExpertBytes(uint32_t context, uint32_t lanes = 1, NemoLayout layout = {},
                                 bool externalDraft = false, uint32_t imagePatches = 0,
                                 bool streamedExperts = false);
  static uint64_t requiredBytes(uint32_t context, uint32_t lanes = 1, NemoLayout layout = {},
                                uint64_t expertMemoryBytes = 0, bool externalDraft = false, uint32_t imagePatches = 0);
  static std::vector<uint32_t> dflashPrefillWarmupRows(const DeviceCapabilities &device, uint32_t maxRows);
  NemoChonk(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context, uint32_t chunk,
            uint32_t imagePatches = 0, uint32_t lanes = 1, bool quantizeTrunk = false,
            NemoExpertStreaming expertStreaming = {},
            std::optional<std::filesystem::path> draftDirectory = std::nullopt, uint32_t prefillChunks = 1,
            bool int8Activations = false);
  ~NemoChonk();
  void preparePipelines();
  WeightMemory &weightMemory() noexcept;
  void setKvMemory(WeightMemory *kv) noexcept;
  void releaseKvHistory();
  void restoreKvHistory(const metal::AllocationAdmission &admit);
  [[nodiscard]] bool kvHistoryReleased() const noexcept;
  [[nodiscard]] std::span<ElasticPool *const> pools() noexcept;
  [[nodiscard]] std::optional<ExpertStoreStats> expertStoreStats() const;
  [[nodiscard]] bool streamsExperts() const noexcept;
  [[nodiscard]] bool hasPredictor() const noexcept;
  [[nodiscard]] bool hasExternalDraft() const noexcept;
  [[nodiscard]] uint32_t maxProposals() const noexcept;
  uint64_t visionArenaBytes() const noexcept;
  [[nodiscard]] uint32_t lanes() const noexcept;
  [[nodiscard]] uint32_t context() const noexcept;
  [[nodiscard]] uint32_t poolPages() const noexcept;
  void reset(bool predict = false, uint32_t lane = 0);
  // Stages the images the lane's restored prefix does not cover: checks them
  // and takes their pixels and memory, but encodes none. A few dozen encodes
  // outlast the engine loop's stall budget, so each is a command of its own
  // (encodeImage) ahead of the prefill that reaches the image.
  void prepareImages(const ModelRequest &request, uint32_t lane = 0);
  // The staged images that begin before prompt position `end`.
  [[nodiscard]] uint32_t stagedImages(uint32_t lane, uint32_t end) const;
  // Encodes the lane's next staged image; finishImage follows its completion
  // and lets go of the pixels.
  [[nodiscard]] metal::CommandTicket encodeImage(uint32_t lane, metal::CommandCompletion completion = {});
  void finishImage(uint32_t lane);
  void dropImages(uint32_t lane = 0);
  using DraftOptions = NemoDraftOptions;
  using LaneSubmit = NemoLaneSubmit;
  enum class Phase { Prefill, Decode };
  [[nodiscard]] metal::CommandTicket submitBatch(std::span<const LaneSubmit> batch, metal::CommandCompletion completion,
                                                 Phase phase);
  [[nodiscard]] uint32_t proposal(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] uint32_t dflashProposalCount(uint32_t lane = 0) const;
  [[nodiscard]] NemoProposalDist proposalDist(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] uint32_t verifiedArgmax(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] std::span<const float> verifiedLogits(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] std::optional<NemoFilteredLogits> verifiedFiltered(uint32_t index, uint32_t lane = 0) const;
  void commit(uint32_t acceptedProposals, uint32_t lane = 0, bool copyLogits = true);
  void finishStep(uint32_t lane = 0, bool copyLogits = true);
  [[nodiscard]] std::span<const float> logits(uint32_t lane = 0) const;
  static uint64_t pageBytes(NemoLayout layout = {});
  [[nodiscard]] uint64_t kvPageBytes() const noexcept;
  static uint64_t stateSnapshotBytes(bool externalDraft = false);
  [[nodiscard]] uint64_t snapshotBytes() const noexcept;
  void captureState(uint32_t lane, std::span<uint8_t> dst) const;
  void restoreState(uint32_t lane, std::span<const uint32_t> prefix, std::span<const uint8_t> src, bool predict);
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

// Only tokens outside the shared base need packing. Dirty slots are the
// contiguous suffix behind the cursor, even after more than one full turn.
class NemoProxyRing final {
public:
  [[nodiscard]] uint32_t size() const noexcept { return size_; }

  void append(std::span<const uint32_t> tokens) {
    for (uint32_t token : tokens) {
      if (token < TEXT_PROXY_BASE_ROWS || token >= NemoChonk::vocabulary || present_[token]) continue;
      if (size_ == TEXT_PROXY_CTX_ROWS) present_.reset(tokens_[cursor_]);
      else ++size_;
      tokens_[cursor_] = token;
      present_.set(token);
      cursor_ = (cursor_ + 1u) % TEXT_PROXY_CTX_ROWS;
      if (dirty_ < TEXT_PROXY_CTX_ROWS) ++dirty_;
    }
  }

  uint32_t pack(uint32_t lane, uint32_t *pairs) {
    const uint32_t count = dirty_;
    while (dirty_) {
      const uint32_t slot = (cursor_ + TEXT_PROXY_CTX_ROWS - dirty_) % TEXT_PROXY_CTX_ROWS;
      *pairs++ = TEXT_PROXY_BASE_ROWS + lane * TEXT_PROXY_CTX_ROWS + slot;
      *pairs++ = tokens_[slot];
      --dirty_;
    }
    return count;
  }

private:
  std::bitset<NemoChonk::vocabulary> present_;
  std::array<uint32_t, TEXT_PROXY_CTX_ROWS> tokens_{};
  uint32_t cursor_ = 0, size_ = 0, dirty_ = 0;
};

} // namespace splash::model
