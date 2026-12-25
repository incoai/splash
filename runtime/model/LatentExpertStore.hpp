#pragma once

// Streamed MXFP4 routed expert cache for NemoChonk Nano (--expert-memory).
// Holds a bounded pool of GPU chunks managed by ARC (SlotRecycler) and reads
// missing experts directly from safetensors shards on SsdReaders via page-
// aligned F_NOCACHE pread during CommandGraph host steps overlapped with each
// layer's mixer and shared FFN.

#include "metal/MetalBackend.hpp"
#include "metal/abi/LatentExperts.h"
#include "model/ElasticPool.hpp"
#include "model/ExpertChunkLayout.hpp"
#include "model/ExpertStoreStats.hpp"
#include "model/SsdReaders.hpp"
#include "model/WeightMemory.hpp"
#include "model/WeightSource.hpp"
#include "ops/HybridText.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace splash::model {

// One routed expert's slice of a 3D GGML_TYPE_MXFP4 tensor ([in, out, 512]).
struct GgufExpertSlice final {
  const WeightSource *file = nullptr;
  uint64_t offset = 0; // byte offset inside file's tensor data section
  uint64_t bytes = 0;  // GGML MXFP4 bytes for one expert matrix (1,671,168 B)
};

// One routed expert's source weights: either four safetensors U8 tensors
// (w1/w2 codes and scales) or two GGUF GGML_TYPE_MXFP4 slices (ggufW1, ggufW2).
struct LatentExpertSource final {
  const SourceTensor *w1Codes = nullptr;
  const SourceTensor *w1Scales = nullptr;
  const SourceTensor *w2Codes = nullptr;
  const SourceTensor *w2Scales = nullptr;
  GgufExpertSlice ggufW1{};
  GgufExpertSlice ggufW2{};
};

// Unpack `blockCount` contiguous GGML block_mxfp4 blocks (17 B each: [e8m0,
// split-half qs[16]]) into Splash's split layout (adjacent-pair codes[16] and
// separate e8m0 scales[1]).
void unpackGgmlMxfp4Matrix(const uint8_t *src, uint8_t *dstCodes, uint8_t *dstScales, uint64_t blockCount) noexcept;

// Headroom demanded above the OS file-cache floor before opt-in decode reads
// use cached file handles: the distinct experts a decode round of `decodeRows`
// rows can read before the gate is sampled again.
[[nodiscard]] constexpr uint64_t decodeFileCacheHeadroomBytes(uint64_t slotStride, uint32_t decodeRows) noexcept {
  return std::min<uint64_t>(uint64_t{LATENT_ROUTES} * decodeRows, LATENT_EXPERTS) * slotStride;
}

struct LatentExpertStoreOptions final {
  // Total GPU memory cap for the expert cache (chunks + slot tables).
  uint64_t memoryBytes = 0;
  // Minimum floor bytes retained under pressure (0 -> floorShare of cap).
  uint64_t floorBytes = 0;
  double floorShare = 0.85;
  uint64_t elasticChunkBytes = kExpertElasticChunkBytes;
  uint64_t bufferBytes = 0;
  // Target MoE layers eligible for sequential prefill read-ahead (e.g. 28).
  uint32_t prefillLayers = 0;
  // Minimum prefill row count and distinct routed experts before reading all missing experts of layer + 1 ahead.
  uint32_t prefillAheadMinRows = 1024u;
  uint32_t prefillAheadMinDistinct = 416u;
  // Retain demand reads for small decode steps as reclaimable system file
  // pages outside memoryBytes. No speculative reads or prefill populate it.
  bool fileCache = false;
  // The most rows a decode round runs, all lanes together; sets fileCache's headroom.
  uint32_t decodeRows = 8u;
  std::shared_ptr<SsdReaders> readers;
  std::function<void()> checkSources;
};

class LatentExpertStore final : public ops::LatentExpertStream, public WeightMemory {
public:
  // Each entry in `layers` has LATENT_EXPERTS (512) expert sources.
  // `sourcesOwner` keeps the underlying checkpoint/files alive.
  LatentExpertStore(metal::MetalBackend &backend, std::vector<std::vector<LatentExpertSource>> layers,
                    std::shared_ptr<const void> sourcesOwner, LatentExpertStoreOptions options);
  ~LatentExpertStore() override;
  LatentExpertStore(const LatentExpertStore &) = delete;
  LatentExpertStore &operator=(const LatentExpertStore &) = delete;

  // Minimum bytes needed to hold one full layer (512 experts) plus slot tables.
  [[nodiscard]] static uint64_t minimumBytes(uint32_t numLayers) noexcept;
  // Total bytes to hold every routed expert across `numLayers` layers.
  [[nodiscard]] static uint64_t totalBytes(uint32_t numLayers) noexcept;

  // ops::LatentExpertStream
  void addLoad(metal::CommandGraph &graph, uint32_t layer, uint32_t rows, bool isPrefill,
               const metal::MetalBuffer &routes, const metal::MetalBuffer &tileDescs,
               const std::function<void()> &beside = {}, bool groupContinue = false,
               uint32_t groupRows = 0) const override;
  [[nodiscard]] metal::MetalBuffer slotTable(uint32_t layer) const override;
  [[nodiscard]] std::shared_ptr<const std::vector<metal::MetalBuffer>> liveChunks() const override;

  // WeightMemory
  [[nodiscard]] bool released() const noexcept override;
  void release() override;
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override;

  // Elastic memory management (between commands only)
  [[nodiscard]] uint64_t releaseAboveFloor();
  [[nodiscard]] uint64_t releaseToFloor();
  [[nodiscard]] metal::AllocationResult growTowardCap(const metal::AllocationAdmission &admit);

  [[nodiscard]] ExpertStoreStats stats() const;
  [[nodiscard]] uint64_t readBytes() const noexcept;
  [[nodiscard]] bool fileCacheEnabled() const noexcept;

private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

// ElasticPool adapter connecting LatentExpertStore to MemoryGovernor/MemoryLedger.
class LatentExpertStorePool final : public ElasticPool {
public:
  explicit LatentExpertStorePool(LatentExpertStore &store) noexcept : store_(store) {}

  [[nodiscard]] PoolState state() const override {
    const ExpertStoreStats s = store_.stats();
    return {.name = "experts",
            .floorBytes = s.liveBytes ? s.floorBytes : 0,
            .currentBytes = s.liveBytes,
            .capBytes = s.capBytes,
            .releaseUnitBytes = s.releaseUnits.empty() ? 0 : s.releaseUnits.front(),
            .releaseUnits = s.releaseUnits,
            .growUnitBytes = s.growUnitBytes};
  }
  uint64_t release(uint64_t bytes) override {
    const ExpertStoreStats s = store_.stats();
    if (s.liveBytes && bytes >= s.liveBytes - s.floorBytes) return store_.releaseToFloor();
    uint64_t freed = 0;
    while (freed < bytes) {
      const uint64_t unit = store_.releaseAboveFloor();
      if (!unit) break;
      freed += unit;
    }
    return freed;
  }
  metal::AllocationResult grow(const metal::AllocationAdmission &admit) override {
    return store_.growTowardCap(admit);
  }

private:
  LatentExpertStore &store_;
};

} // namespace splash::model
