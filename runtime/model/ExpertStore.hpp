#pragma once

// Routed experts that stay in their source files and are read into slots when a step routes them.
// The engine thread resizes the store, the host-step thread loads, the SSD readers read ahead.

#include "metal/MetalBackend.hpp"
#include "model/ExpertChunkLayout.hpp"
#include "model/ExpertStoreStats.hpp"
#include "model/GgufImage.hpp"
#include "model/SsdReaders.hpp"
#include "model/WeightMemory.hpp"
#include "ops/MoE.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace splash::model {

// Each block's experts out of its image, what keeps their sources open, and checks that throw once one was written.
struct StreamedBlocks final {
  std::vector<gguf::StreamedExperts> blocks;
  std::shared_ptr<const void> sources;
  std::vector<std::function<void()>> checks;
};

struct ExpertStoreOptions final {
  // Every byte planned for the store, staging and tables included.
  uint64_t memoryBytes = 0;
  // Beside them, what any request may take back (PoolState::lent).
  uint64_t lentBytes = 0;
  // Of the slots memoryBytes hold, those the store keeps however short memory is; at least what any load needs.
  double floorShare = 1.0;
  std::shared_ptr<SsdReaders> readers;
  // The most bytes of one chunk; zero for the device's maxBufferLength.
  uint64_t bufferBytes = 0;
  uint64_t elasticChunkBytes = kExpertElasticChunkBytes;
  // Beside both, memory planned for weights not loaded yet: in the floor until returnLoan(), and again from release().
  uint64_t loanBytes = 0;
  // Keep demand reads of small decode steps as reclaimable system file pages, outside memoryBytes.
  bool fileCache = false;
  // The sizes the streamed GGUF layouts share instead of a size each: zero for a size each, otherwise at most that
  // many, each of uniform slots as large as the largest of its experts. The memory plan takes them where the smallest
  // store of a size each would not fit: one shared size holds one block's experts instead of one of each layout
  // (minimumBytes), at the cost of the bytes the smaller experts leave of their slots, which more sizes save where
  // memoryBytes holds each its share (ExpertStore.cpp's geometryOf).
  uint32_t slotSizes = 0;
  // The prior a decode step's selection gives the experts a streamed block holds (--route-prior, --route-protect), and
  // its prediction of the next block's routes too: none by default, which keeps every selection exact. Only a biased
  // selection takes one.
  ops::MoeRoutePrior routePrior;
};

class ExpertStore final : public ops::MoeExpertStream, public WeightMemory {
public:
  // Starts at its floor; growTowardCap takes the elastic chunks. Throws where the blocks do not fit the options.
  ExpertStore(metal::MetalBackend &backend, StreamedBlocks blocks, ops::MoeShape shape, ExpertStoreOptions options);
  ~ExpertStore() override;
  ExpertStore(const ExpertStore &) = delete;
  ExpertStore &operator=(const ExpertStore &) = delete;

  // The most rows a decode step routes in one round of loads.
  [[nodiscard]] static uint32_t cycleRows() noexcept;
  // The most loads for a prompt's chunks in one command, whose event steps its queue bounds.
  [[nodiscard]] uint32_t commandLoads() const noexcept;

  // Points `weights` at the block's slots; its router, shared gate and selection bias, set before, predict routes.
  void bind(uint32_t block, ops::BlockMoeWeights &weights);
  void addLoad(metal::CommandGraph &graph, std::span<const ops::MoeLoadPart> parts, uint32_t block,
               std::span<const std::function<void()>> beside = {}) const override;
  [[nodiscard]] bool whole() const override;
  // Reads a few absent experts into free slots; false once neither is left, and for good once a read failed, which a
  // load that routes the expert repeats and reports.
  [[nodiscard]] bool fillFree();
  [[nodiscard]] ExpertStoreStats stats() const;
  // Source bytes read by loads, as the last round published them; any thread, never waits for a load.
  [[nodiscard]] uint64_t readBytes() const;
  // While no command is in flight; restore() leaves the elastic chunks to growTowardCap().
  [[nodiscard]] bool released() const noexcept override;
  void release() override;
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override;
  // The last chunk of the size furthest above its floor; zero for none or an unfinished load.
  [[nodiscard]] uint64_t releaseAboveFloor();
  // Ends the loan; false while a command or a load is under way, and throws once the store failed. Its chunks stay
  // where `admit` grants their bytes anew and one chunk's more.
  [[nodiscard]] bool returnLoan(const metal::AllocationAdmission &admit);
  // Takes back the next elastic chunk, its slots free, under `admit`; a refusal leaves it released.
  [[nodiscard]] metal::AllocationResult growTowardCap(const metal::AllocationAdmission &admit);
  // The bytes a store of these blocks allocates besides its chunks.
  [[nodiscard]] static uint64_t fixedBytes(const StreamedBlocks &blocks, ops::MoeShape shape);
  // The least memoryBytes the constructor accepts, and those that hold every expert.
  [[nodiscard]] static uint64_t minimumBytes(const StreamedBlocks &blocks, ops::MoeShape shape,
                                             uint32_t slotSizes = 0);
  [[nodiscard]] static uint64_t wholeBytes(const StreamedBlocks &blocks, ops::MoeShape shape);

private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

// The slot table of a block whose experts are all resident: expert e in slot e.
[[nodiscard]] metal::MetalBuffer residentExpertSlots(metal::MetalBackend &backend, uint32_t experts);
[[nodiscard]] constexpr uint64_t residentExpertSlotsBytes(uint32_t experts) noexcept {
  return uint64_t{experts} * sizeof(uint32_t);
}

} // namespace splash::model
