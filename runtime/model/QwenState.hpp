#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/DFlashDraft.hpp"
#include "model/Model.hpp"
#include "model/StateLayout.hpp"
#include "model/SlotFile.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace splash::model {

struct GdnParityBuffers final {
  metal::MetalBuffer stateBase;
  std::vector<metal::MetalBuffer> convolutionLayers;
  std::vector<metal::MetalBuffer> recurrentLayers;
  // Other state after the GDN layers'; empty when the layout has none.
  metal::MetalBuffer auxiliary;
  // The decode tape of a lane's cell; empty in other cells and without GDN layers.
  metal::MetalBuffer tape;
};

// A lane's cell in `base`: every convolution state, every recurrent state, the auxiliary, then the decode tape.
[[nodiscard]] GdnParityBuffers gdnCellBuffers(metal::MetalBackend &backend, metal::MetalBuffer base,
                                              const GdnStateLayout &layout);
// A prefill group's scratch cell in `base`: every convolution state, then the auxiliary; it has no recurrent states.
[[nodiscard]] GdnParityBuffers groupCellBuffers(metal::MetalBackend &backend, metal::MetalBuffer base,
                                                const GdnStateLayout &layout);
// A cached state's cell in `base`: every convolution state, every layer's recurrent codes and scales, the auxiliary.
[[nodiscard]] GdnParityBuffers cachedCellBuffers(metal::MetalBackend &backend, metal::MetalBuffer base,
                                                 const GdnStateLayout &layout);

// Running state, or a cached state's codes.
enum class GdnCellKind : uint8_t { Running, Cached };

// One buffer and its views; none of either when the layout's cells have no bytes.
class QwenGdnCell final {
public:
  [[nodiscard]] const GdnParityBuffers &buffers() const noexcept {
    return buffers_;
  }

private:
  QwenGdnCell(metal::MetalBackend &backend,
              std::shared_ptr<StateAllocationTracker> tracker,
              GdnStateLayout layout, GdnCellKind kind,
              std::string_view label);

  std::optional<StateAllocation> base_;
  GdnParityBuffers buffers_;

  friend class QwenStateStorage;
};

struct QwenLogicalLengths final {
  uint64_t targetTokens = 0;
  uint64_t draftBase = 0;
  uint32_t draftLength = 0;
  // Where the context window's rows end. It falls behind the rings when a decode captures no states.
  uint64_t windowEnd = 0;

  [[nodiscard]] uint64_t draftEnd() const noexcept {
    return draftBase + draftLength;
  }
  [[nodiscard]] bool
  hasCompleteDraftWindow(uint32_t draftCapacity) const noexcept {
    return draftCapacity && draftEnd() == targetTokens &&
           draftLength == std::min<uint64_t>(targetTokens, draftCapacity);
  }
  [[nodiscard]] bool hasCurrentContextWindow() const noexcept {
    return windowEnd == draftEnd();
  }

  bool operator==(const QwenLogicalLengths &) const = default;
};

struct QwenLaneMetadata final {
  uint64_t requestId = 0;
  uint32_t activeParity = 0;
  QwenLogicalLengths lengths;
  // A mask of the last decode step's accepted rows, which wait on the current cell's tape for the next decode step.
  uint32_t pendingPath = 0;

  [[nodiscard]] bool assigned() const noexcept { return requestId != 0; }
};

class QwenStateStorage;

// The buffers a cached state occupies; `window` holds the context rows its draft rings are computed from.
struct QwenCachedBuffers final {
  std::shared_ptr<QwenGdnCell> gdn;
  std::shared_ptr<StateAllocation> window;
};

// Free buffers for reuse. Lanes and cached states never swap cells, and the empty cell is never pooled.
struct QwenBufferPool final {
  std::vector<std::shared_ptr<QwenGdnCell>> cells;
  std::vector<std::shared_ptr<QwenGdnCell>> cachedCells;
  std::vector<std::shared_ptr<DFlashDraftRing>> rings;
  std::vector<std::shared_ptr<StateAllocation>> windows;
  // Cleared when the storage goes away; late returns then just free.
  bool open = true;

  static void giveCell(std::vector<std::shared_ptr<QwenGdnCell>> &into, std::shared_ptr<QwenGdnCell> cell) {
    if (cell->buffers().stateBase)
      into.push_back(std::move(cell));
  }
  void give(QwenCachedBuffers buffers) {
    if (!open)
      return;
    giveCell(cachedCells, std::move(buffers.gdn));
    windows.push_back(std::move(buffers.window));
  }
};

// A copy of one state on its way to disk, so that the state's own buffers are free at once.
struct StateStaging final {
  metal::MetalBuffer buffer;
  // Writes that still read the buffer. Engine thread only.
  uint32_t writes = 0;

  [[nodiscard]] bool held() const noexcept { return static_cast<bool>(buffer); }
  [[nodiscard]] std::span<std::byte> bytes() const {
    return {static_cast<std::byte *>(buffer.contents()), buffer.sizeBytes()};
  }
};

// Buffers taken before a command writes a cached state into them. Dropped unsealed, they return to the pool, so the
// command's ticket must hold them until the GPU is done.
class QwenStateReservation final : public StateReservation {
public:
  ~QwenStateReservation() override;
  QwenStateReservation(const QwenStateReservation &) = delete;
  QwenStateReservation &operator=(const QwenStateReservation &) = delete;

  // Empty once sealed.
  [[nodiscard]] const QwenCachedBuffers &buffers() const;

private:
  QwenStateReservation(std::shared_ptr<QwenBufferPool> pool, QwenCachedBuffers buffers);

  std::shared_ptr<QwenBufferPool> pool_;
  QwenCachedBuffers buffers_;

  friend class QwenStateStorage;
};

// A request's state at a page boundary, in RAM or in one slot of the state file. It cannot be rebuilt from KV pages.
class QwenCompositeState final : public CompositeState {
public:
  ~QwenCompositeState() override;
  QwenCompositeState(const QwenCompositeState &) = delete;
  QwenCompositeState &operator=(const QwenCompositeState &) = delete;

  [[nodiscard]] uint64_t bytes() const noexcept override {
    return layout_.cachedBytes();
  }
  [[nodiscard]] uint64_t residentBytes() const noexcept override {
    return disk_ ? 0 : bytes();
  }
  [[nodiscard]] bool writable() const noexcept override { return !disk_ && file_; }
  [[nodiscard]] bool canPersist() const noexcept override { return writable() && file_->takesWrite(); }
  [[nodiscard]] bool canOffload() const noexcept override { return canPersist() && staging_->held(); }
  [[nodiscard]] std::unique_ptr<StateOffload>
  offload(std::function<void()> completion) const override;
  [[nodiscard]] std::unique_ptr<StateOffload>
  persist(std::function<void()> completion) const override;
  void label(std::vector<std::byte> label) const override;

private:
  QwenCompositeState(std::shared_ptr<QwenBufferPool> pool,
                     QwenCachedBuffers buffers, CompositeStateLayout layout,
                     QwenLogicalLengths lengths,
                     std::shared_ptr<SlotFile> file,
                     std::shared_ptr<StateStaging> staging);
  QwenCompositeState(CompositeStateLayout layout, QwenLogicalLengths lengths,
                     std::shared_ptr<SlotFile> file,
                     std::shared_ptr<SlotFile::Slot> disk);
  // `stage` fills the staging copy, whose write then starts; null when the quota is full. Only one state write may run
  // at a time, so that the staging copy is free.
  [[nodiscard]] static std::unique_ptr<StateOffload>
  write(const std::shared_ptr<SlotFile> &file,
        const std::shared_ptr<StateStaging> &staging,
        const std::function<void(std::span<std::byte>)> &stage,
        CompositeStateLayout layout, QwenLogicalLengths lengths,
        std::function<void()> completion);

  std::shared_ptr<QwenBufferPool> pool_;
  QwenCachedBuffers buffers_;
  CompositeStateLayout layout_;
  QwenLogicalLengths lengths_;
  std::shared_ptr<SlotFile> file_;
  std::shared_ptr<StateStaging> staging_;
  std::shared_ptr<SlotFile::Slot> disk_;

  friend class QwenStateStorage;
};

// Only idle buffers may be reclaimed. Cells of no bytes are all one shared empty cell.
class QwenStateStorage final {
public:
  // `file` may be null; it shares the cache's disk budget.
  QwenStateStorage(metal::MetalBackend &backend,
                   metal::AllocationAdmission admitAllocation,
                   CompositeStateLayout layout,
                   std::shared_ptr<SlotFile> file);

  ~QwenStateStorage();
  QwenStateStorage(const QwenStateStorage &) = delete;
  QwenStateStorage &operator=(const QwenStateStorage &) = delete;

  [[nodiscard]] const QwenLaneMetadata &metadata(uint32_t lane) const;
  // The lane must be assigned. Its next transition reads current() and writes next().
  [[nodiscard]] const GdnParityBuffers &current(uint32_t lane) const;
  [[nodiscard]] const GdnParityBuffers &next(uint32_t lane) const;
  [[nodiscard]] const std::vector<DFlashDraftRingLayer> &draft(uint32_t lane) const;
  [[nodiscard]] const metal::MetalBuffer &window(uint32_t lane) const;

  // Allocates the lane's buffers and `extraBytes` in one admission, all or nothing. A lane that starts at length zero
  // must then call clearForColdStart.
  [[nodiscard]] metal::AllocationResult
  tryActivateLane(uint32_t lane, uint64_t requestId, uint64_t extraBytes = 0,
                  const std::function<void()> &allocateExtra = {});
  void releaseLane(uint32_t lane, uint64_t requestId);
  void clearForColdStart(uint32_t lane);
  // Needed after a row that is not finite: draft attention weighs unwritten ring positions by zero, and 0 x NaN would
  // reach the lane's next request.
  void clearDraftRings(uint32_t lane);

  // Frees one pooled buffer; zero bytes when none is left. keepLane keeps those the next lane starts from.
  [[nodiscard]] uint64_t releaseOneIdle(bool keepLane) noexcept;
  [[nodiscard]] uint32_t idleCells() const noexcept;
  [[nodiscard]] uint32_t idleCachedCells() const noexcept;
  [[nodiscard]] uint32_t idleRings() const noexcept;
  [[nodiscard]] uint32_t idleWindows() const noexcept;
  // How many cached states must go before a lane can start; no value if no number of them is enough.
  [[nodiscard]] std::optional<uint32_t> statesToActivate() const noexcept;
  // Bytes releaseOneIdle would free in all after `evictedStates` more evictions and, if `afterStart`, a lane's start.
  [[nodiscard]] uint64_t idleBytes(uint32_t evictedStates, bool afterStart, bool keepLane) const noexcept;
  // Bytes a lane's activation allocates because the idle pool lacks them.
  [[nodiscard]] uint64_t startBytes() const noexcept;

  // These copy no buffer. swapParity ends a prefill step. swapDecodeParity ends a decode step, whose accepted rows,
  // `path`, still wait on the tape.
  void updateLengths(uint32_t lane, QwenLogicalLengths lengths);
  void swapParity(uint32_t lane);
  void swapDecodeParity(uint32_t lane, uint32_t path);
  // Runs `encode` with the lane as swapDecodeParity(lane, 1) will leave it, and leaves the lane as it was: what encodes
  // the decode step after one whose command still runs, where that one can only accept its anchor's row
  // (Runtime::Impl::encodeOpeningAhead).
  void aheadOfSwap(uint32_t lane, const std::function<void()> &encode);

  // Null on capacity pressure, with nothing allocated. Throws for a lane with pending rows.
  [[nodiscard]] std::shared_ptr<const QwenCompositeState>
  snapshot(uint32_t lane);
  // The steps of a snapshot, for a state that a command captures. storeState() runs a command, so no other may be in
  // flight; copyBeside() copies all but the recurrent codes.
  [[nodiscard]] std::shared_ptr<QwenStateReservation> reserve(metal::AllocationFailure &refusal);
  // Saves a reply captured in prefill memory. Call it right after its lane returned its buffers, before any prefill.
  [[nodiscard]] std::shared_ptr<const QwenCompositeState>
  saveReply(const metal::MetalBuffer &cell, const metal::MetalBuffer &window, QwenLogicalLengths lengths);
  // Only names the codec's pipelines for their preparation; never run.
  void addCodecPreparation(metal::CommandGraph &graph, uint32_t lane) const;
  void storeState(uint32_t lane, QwenStateReservation &reservation);
  // Decodes the codes just stored back into the lane.
  void roundToCodes(const GdnParityBuffers &cell, const GdnParityBuffers &cached);
  void copyBeside(uint32_t lane, QwenStateReservation &reservation) const;
  void copyWindow(uint32_t lane, QwenStateReservation &reservation) const;
  [[nodiscard]] std::shared_ptr<const QwenCompositeState>
  seal(QwenStateReservation &reservation, QwenLogicalLengths lengths) const;
  // With cacheSnapshot they must also be page-aligned, with a whole draft window.
  void validateLengths(const QwenLogicalLengths &lengths,
                       bool cacheSnapshot) const;
  [[nodiscard]] bool canSnapshotToDisk() const noexcept {
    return file_ && file_->takesWrite() && staging_->held();
  }
  // Writes the state from the lane's own cells. Null when the tier or its quota cannot take it; the caller must ask the
  // write budget first.
  [[nodiscard]] std::unique_ptr<StateOffload>
  snapshotToDisk(uint32_t lane, std::function<void()> completion);
  // Null when a RAM state was restored at once; else the read of a disk state, whose finish() restores it. Both run
  // `committed`, and a command, so no other may be in flight.
  [[nodiscard]] std::unique_ptr<StateRestore> beginRestore(
      uint32_t lane, const CompositeState &state, bool restoreDraftState,
      std::function<void()> completion, std::function<void()> committed);
  // Takes back a disk copy from an earlier process.
  [[nodiscard]] std::shared_ptr<const CompositeState> adopt(const SlotRecord &record,
                                                            uint32_t tokens);

  [[nodiscard]] uint64_t actualAllocatedBytes() const noexcept {
    return allocations_->bytes.load(std::memory_order_relaxed);
  }
  // Zero without a tier, or while the buffer is released.
  [[nodiscard]] uint64_t stagingBytes() const noexcept {
    return staging_ ? staging_->buffer.sizeBytes() : 0;
  }
  // The staging buffer as an elastic pool. Engine thread, with no command in flight.
  [[nodiscard]] PoolState stagingState() const noexcept;
  [[nodiscard]] uint64_t releaseStaging() noexcept;
  [[nodiscard]] metal::AllocationResult growStaging(const metal::AllocationAdmission &admit);
  [[nodiscard]] const metal::AllocationAdmission &admission() const noexcept { return admitAllocation_; }
  [[nodiscard]] CompositeStateLayout layout() const noexcept { return layout_; }

private:
  struct Buffers final {
    std::array<std::shared_ptr<QwenGdnCell>,
               CompositeStateLayout::kLaneGdnCells>
        gdn;
    std::shared_ptr<QwenGdnCell> cached;
    std::shared_ptr<DFlashDraftRing> draft;
    std::shared_ptr<StateAllocation> window;
  };
  struct Lane final {
    QwenLaneMetadata metadata;
    Buffers cells;
  };
  struct BufferCounts final {
    uint32_t cells = 0, cachedCells = 0, rings = 0, windows = 0;
  };
  static constexpr BufferCounts kLaneBuffers{CompositeStateLayout::kLaneGdnCells, 0, 1, 1};
  static constexpr BufferCounts kStateBuffers{0, 1, 0, 1};

  [[nodiscard]] Lane &lane(uint32_t index);
  [[nodiscard]] const Lane &lane(uint32_t index) const;
  static void requireAssigned(const Lane &lane);
  // Also with no decoded rows pending: only then does the current cell hold the lane's state.
  static void requireCommitted(const Lane &lane);
  // From the pool, and in one admission what it lacks and the caller's extra. A refusal changes nothing.
  [[nodiscard]] metal::AllocationResult
  acquire(BufferCounts counts, std::string_view label, Buffers &buffers, uint64_t extraBytes = 0,
          const std::function<void()> &allocateExtra = {});
  [[nodiscard]] BufferCounts idle() const noexcept;
  // None beside a lane in service, whose buffers the next start takes; kept, they would hold memory that KV needs.
  [[nodiscard]] BufferCounts keptForStart(bool keepLane, bool afterStart) const noexcept;
  // The buffers of `count` beyond those of `taken`, each kind apart.
  [[nodiscard]] static BufferCounts beyond(BufferCounts count, BufferCounts taken) noexcept;
  [[nodiscard]] uint64_t bytes(BufferCounts buffers) const noexcept;
  void restore(uint32_t lane, const QwenCompositeState &state,
               bool restoreDraftState);
  void restoreLengths(uint32_t lane, QwenLogicalLengths lengths, bool restoreDraft);
  // Null on capacity pressure.
  [[nodiscard]] std::shared_ptr<const QwenCompositeState>
  keep(uint32_t lane, QwenLogicalLengths lengths, const std::function<void(QwenStateReservation &)> &store);
  // Where a disk state's read lands: the lane's other cell.
  [[nodiscard]] GdnParityBuffers landing(uint32_t lane) const;
  // A cached copy of the disk state just read into the lane, its codes as they came.
  [[nodiscard]] std::shared_ptr<const QwenCompositeState>
  promoteRead(uint32_t lane, QwenLogicalLengths lengths);
  void addCode(metal::CommandGraph &graph, bool quantize, const GdnParityBuffers &cell,
               const GdnParityBuffers &cached) const;
  // Runs one command: codes the lane's recurrent layers into `cached`, or decodes them back. The CPU copies the rest.
  void code(bool quantize, const GdnParityBuffers &cell, const GdnParityBuffers &cached);

  metal::MetalBackend &backend_;
  metal::AllocationAdmission admitAllocation_;
  CompositeStateLayout layout_;
  std::shared_ptr<StateAllocationTracker> allocations_;
  std::shared_ptr<QwenBufferPool> pool_;
  std::array<Lane, ExecutionLimits::maximumBatchWidth> lanes_;
  std::shared_ptr<SlotFile> file_;
  std::shared_ptr<StateStaging> staging_;
  // Null unless the layout's cells have no bytes.
  std::shared_ptr<QwenGdnCell> emptyCell_;
};

} // namespace splash::model
