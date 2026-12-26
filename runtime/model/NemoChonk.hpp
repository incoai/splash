#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/LatentExperts.h"
#include "model/ElasticPool.hpp"
#include "model/ExpertStoreStats.hpp"
#include "model/GgufImage.hpp"
#include "model/WeightSource.hpp"
#include "ops/PagedKv.hpp"
#include "ops/SparseKv.hpp"

#include <array>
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

class SsdReaders;
class WeightMemory;

// `rows` x `cols` weights of a GGUF tensor of ggml type `type`, rounded to
// bf16. A trunk matrix without native rows reaches Q8_0 through it.
void convertRawToBf16(uint32_t type, const uint8_t *raw, uint16_t *dst, uint64_t rows, uint32_t cols);

// The head rows of --output-keep-list's file, in the order the head holds them:
// "# splash-keep-list v1 vocab=262144", then one decimal id a line, strictly
// ascending; the last repeated to a whole 64 rows. Refuses a list without all
// the 1000 special tokens, or of fewer rows than the draft head's base.
std::vector<uint32_t> readNemoKeepList(const std::filesystem::path &path);

// The draft head's base tokens from --mtp-keep-list's file: "# splash-draft-list
// v1 vocab=262144", then distinct decimal ids, the most frequent first, of
// which the first TEXT_PROXY_BASE_ROWS are the base. Refuses a shorter list and
// one whose base lacks a special token.
std::vector<uint32_t> readNemoDraftList(const std::filesystem::path &path);

// The (proxy row, head row) pairs packProxyRows takes for a draft list's
// tokens, into `pairs`, and their count. `tokenRows` maps a token to its row of
// a kept head (~0 without one, which leaves the token out); null for the whole
// head, whose rows are the ids.
inline uint32_t nemoDraftPairs(std::span<const uint32_t> list, const uint32_t *tokenRows, uint32_t *pairs) {
  uint32_t count = 0;
  for (const uint32_t token : list) {
    const uint32_t row = tokenRows ? tokenRows[token] : token;
    if (row == ~0u) continue;
    pairs[2 * count] = count;
    pairs[2 * count + 1] = row;
    ++count;
  }
  return count;
}

// The rows `keep` (ascending, but for repeats at the end) of a tensor of
// `rowBytes` a row, one after another into `dst`: a read(offset, span) a run of
// consecutive rows.
template <class Read>
void readKeptRows(std::span<const uint32_t> keep, uint64_t rowBytes, std::span<uint8_t> dst, Read read) {
  for (size_t at = 0; at < keep.size();) {
    size_t end = at + 1;
    while (end < keep.size() && keep[end] == keep[end - 1] + 1) ++end;
    read(keep[at] * rowBytes, dst.subspan(at * rowBytes, (end - at) * rowBytes));
    at = end;
  }
}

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

struct NemoProposalDist final {
  uint32_t token = 0;
  std::span<const uint32_t> candidates;
  std::span<const float> probs;
};

// --sparse-kv-format: the sparse layers' keys and values and the predictor's.
struct NemoKv final {
  ops::SparseKv target = ops::SparseKv::Fp8;
  ops::SparseKv predictor = ops::SparseKv::Fp8;
  // --sparse-kv-window: the newest tokens whose INT4 keys and values have four more bits each; 0 for none.
  uint32_t window = 0;
  // As many tokens behind the window keep theirs, in the pages attention chose keys of most often for their age.
  uint32_t kept = 0;
  static constexpr uint32_t maximumRefined = 65'536;
  bool operator==(const NemoKv &) const = default;
};

// The slot a new page takes of those whose `pages` were the `starts`-th to begin: a free one (~0), else the oldest of a
// page no running request reads (`read` by page), else the one behind the window whose page was `chosen` least for its
// age, or the oldest where none is behind it or nothing counts choices. The window ends at `commandStart`: nothing has
// chosen from the pages a command itself starts.
[[nodiscard]] uint32_t nemoFineSlot(std::span<const uint32_t> pages, std::span<const uint64_t> starts,
                                    std::span<const uint8_t> read, const uint32_t *chosen, uint64_t windowPages,
                                    uint64_t commandStart) noexcept;

struct NemoLayout final {
  bool q8Trunk = false;
  bool hasPredictor = true;
  bool int8Activations = false;
  NemoKv kv = {};
};

struct NemoExpertStreaming final {
  // 0 disables streaming (all routed experts stay resident).
  uint64_t memoryBytes = 0;
  // Minimum floor retained under pressure (0 -> automatic 85% floorShare).
  uint64_t floorBytes = 0;
  // Retain demand decode reads in OS file cache outside memoryBytes (--expert-file-cache).
  bool fileCache = false;
  // The threads that read the experts: the engine's, beside whose urgent
  // reads the SSD cache's writes hold back; the store's own without them.
  std::shared_ptr<SsdReaders> readers{};
  // The experts a token takes, streamed or not (--experts-per-token).
  uint32_t perToken = LATENT_ROUTES;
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
  static constexpr uint32_t maximumLanes = 8;
  static constexpr uint32_t predictionDepth = 3;
  static constexpr uint32_t firstTextToken = 1000;
  static constexpr uint32_t maxExternalProposals = 7;
  static constexpr std::array<uint32_t, 5> draftTapLayers = {5u, 21u, 39u, 57u, 72u};
  static constexpr bool imageRowSeparators = true;
  static constexpr uint32_t imagePatchPixels = 14;
  static constexpr uint32_t expertLayers = 29;
  // The routed experts the model takes a token, the most it is served with.
  static constexpr uint32_t expertsPerToken = LATENT_ROUTES;
  static constexpr uint32_t streamedPrefillGroupChunks = 4;
  static bool isResidentRoot(const std::filesystem::path &root);
  static NemoLayout weightLayout(const std::filesystem::path &directory);
  static void inspect(const std::filesystem::path &directory, bool vision);
  static void inspectGguf(const std::filesystem::path &targetHeaders, bool vision,
                          std::optional<gguf::WeightModes> *weights = nullptr);
  static void inspectVisionGguf(const std::filesystem::path &visionDirectory, SourceContents contents);
  static void inspectDraft(const std::filesystem::path &configPath);
  static uint64_t minimumExpertMemoryBytes() noexcept;
  // That of the target in `directory` and its predictor, if it drafts with it.
  // What all their experts take is known from here on (totalExpertMemoryBytes,
  // expertsNeedStore).
  static uint64_t minimumExpertMemoryBytes(const std::filesystem::path &directory, bool externalDraft);
  static uint64_t totalExpertMemoryBytes() noexcept;
  // Whether this pack's experts run from the expert store alone, even with all
  // of them in memory.
  static bool expertsNeedStore() noexcept;
  // Whether a store of this size reads experts while it serves: one that holds
  // them all needs no prompt chunks grouped over a read.
  static bool readsExperts(uint64_t expertMemoryBytes) noexcept;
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
            const std::filesystem::path &outputKeepList = {}, const std::filesystem::path &mtpKeepList = {},
            bool aneDelta = false, uint32_t rowBits = 0, bool headScreen = false, bool int8Activations = false,
            NemoKv kv = {});
  ~NemoChonk();
  // --row-bits 4: Q5_K blocks of 176 bytes as Q4_K blocks of 144 with scales fitted
  // anew, and the values of one block of either format.
  static void narrowQ5Blocks(std::span<const uint8_t> from, std::span<uint8_t> to);
  static void dequantBlock(uint32_t type, const uint8_t *block, float *out);
  // --ane-delta: the Neural Engine's evaluations in commands found sound, and
  // the test seam that fails the next one.
  [[nodiscard]] uint64_t aneDeltaEvaluations() const noexcept;
  void failNextAneDelta() noexcept;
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
  // The lane's request ended or gave the lane up: its images go, and its pages are the first to lose their fine bits.
  void leaveLane(uint32_t lane);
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
  // The version of what captureState and a page's spans hold, beside their
  // sizes: a change to their order or meaning raises it, and with it every
  // persistent cache starts anew.
  static constexpr uint32_t cacheFormat = 1;
  // A SHA-256 of the weights installed at `root`, by the content digests its
  // model.json records of them: the same for the same pack wherever its files
  // lie and whenever they were written. std::invalid_argument without them.
  static std::string packIdentity(const std::filesystem::path &root);
  static uint64_t stateSnapshotBytes(bool externalDraft = false);
  [[nodiscard]] uint64_t snapshotBytes() const noexcept;
  void captureState(uint32_t lane, std::span<uint8_t> dst) const;
  // The state of `tokens`, a position the lane's last decode step reached: what a reply's checkpoint holds. False
  // where the lane no longer holds it, and with an external draft.
  [[nodiscard]] bool captureReply(uint32_t lane, uint32_t tokens, std::span<uint8_t> dst) const;

private:
  void writeState(uint32_t lane, uint32_t back, std::span<uint8_t> dst) const;

public:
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
  // A page's K/V and index keys in every sparse layer, the predictor's last:
  // all a page holds, in one order for every page.
  [[nodiscard]] std::vector<std::span<std::byte>> pageSpans(uint32_t page) const;
  // Their bytes, also while the K/V history is released.
  [[nodiscard]] uint64_t pageSpanBytes() const noexcept;
  // Forgets the refining bits of a page whose spans were written from outside.
  void coarsenPage(uint32_t page) const;
  void copyPage(uint32_t from, uint32_t to);
  void clearPage(uint32_t page);
  [[nodiscard]] std::span<const float> append(std::span<const uint32_t> tokens);
  [[nodiscard]] uint32_t length(uint32_t lane = 0) const noexcept;

private:
  // Judges the split of the command committed last, once it completed, and
  // runs it again on the GPU if the split failed.
  void resolveAne();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model
