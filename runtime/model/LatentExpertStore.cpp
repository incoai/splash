#include "model/LatentExpertStore.hpp"

#include "model/SlotRecycler.hpp"
#include "ops/PagedKv.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::model {
namespace {

bool isScan(bool isPrefill, uint32_t rows) {
  // A partial prompt page is reused like decode. Let its hits earn
  // residency without charging the work to decode.
  return isPrefill && rows >= kv::kPageTokens;
}

constexpr uint64_t kHostPageBytes = 16384;
constexpr uint32_t kInvalidSlot = UINT32_MAX;
constexpr uint64_t kGgufMxfp4BlockBytes = 17u;
constexpr uint64_t kGgufExpertBlocks = LATENT_W1_SCALES_BYTES; // 4096 * (768/32) = 768 * (4096/32) = 98,304
// Each decode miss loads both matrices. Keep the slices block aligned so
// independent readers unpack directly into disjoint code and scale spans.
constexpr uint32_t kPartsPerMatrix = 4u;
constexpr uint32_t kPartsPerExpert = 2u * kPartsPerMatrix;
constexpr uint64_t kPartBlocks = kGgufExpertBlocks / kPartsPerMatrix;
constexpr uint64_t kGgufExpertMatrixBytes = kGgufExpertBlocks * kGgufMxfp4BlockBytes;
constexpr uint64_t kPartBytes = kPartBlocks * kGgufMxfp4BlockBytes;
static_assert(kGgufExpertBlocks % kPartsPerMatrix == 0u &&
              LATENT_W1_SCALES_BYTES == LATENT_W2_SCALES_BYTES &&
              LATENT_W1_CODES_BYTES == kGgufExpertBlocks * 16u &&
              LATENT_W2_CODES_BYTES == kGgufExpertBlocks * 16u);
// Headroom demanded above the OS file-cache floor before opt-in decode reads
// use cached file handles (one worst-case 8-lane decode round).
constexpr uint64_t kDecodeFileCacheHeadroomBytes = uint64_t{LATENT_ROUTES} * 8u * LATENT_EXPERT_SLOT_STRIDE;

uint64_t slotTableBytesFor(uint32_t numLayers) noexcept {
  return uint64_t{numLayers} * LATENT_EXPERTS * sizeof(uint32_t);
}

uint64_t expertKey(uint32_t layer, uint32_t expert) noexcept {
  return (uint64_t{layer} << 16) | expert;
}

uint32_t encodeSlot(uint32_t chunk, uint32_t local) noexcept {
  return (chunk << 24) | (local & 0xFFFFFFu);
}

struct AlignedRead final {
  const WeightSource *file = nullptr;
  const WeightSource *cachedFile = nullptr;
  uint64_t alignedStart = 0;
  uint64_t inPage = 0;
  uint64_t readLen = 0;
};

AlignedRead planAlignedRead(const WeightSource &file, uint64_t dataOffset, uint64_t len) {
  const uint64_t fileOff = file.dataOffset() + dataOffset;
  const uint64_t alignedStart = fileOff & ~(kHostPageBytes - 1);
  const uint64_t inPage = fileOff - alignedStart;
  const uint64_t alignedEnd = (fileOff + len + kHostPageBytes - 1) & ~(kHostPageBytes - 1);
  const uint64_t readLen = std::min(alignedEnd, file.bytes()) - alignedStart;
  if (inPage + len > readLen) throw std::invalid_argument("streamed expert slice runs past file end");
  return {&file, nullptr, alignedStart, inPage, readLen};
}

struct PlannedSource final {
  LatentExpertSource raw;
  bool isGguf = false;
  bool contiguous = false;
  const WeightSource *cachedContiguousFile = nullptr;
  uint64_t fileOffset = 0;
  uint64_t alignedStart = 0;
  uint64_t inPage = 0;
  uint64_t readLen = 0;
  AlignedRead ggufW1{};
  AlignedRead ggufW2{};
  std::array<AlignedRead, kPartsPerExpert> ggufParts{};
};

PlannedSource planSource(const LatentExpertSource &src) {
  if (!src.w1Codes) {
    if (!src.ggufW1.file || !src.ggufW2.file || src.ggufW1.bytes != kGgufExpertMatrixBytes ||
        src.ggufW2.bytes != kGgufExpertMatrixBytes)
      throw std::invalid_argument("missing or invalid streamed GGUF latent expert source");
    PlannedSource p{src};
    p.isGguf = true;
    p.ggufW1 = planAlignedRead(*src.ggufW1.file, src.ggufW1.offset, kGgufExpertMatrixBytes);
    p.ggufW2 = planAlignedRead(*src.ggufW2.file, src.ggufW2.offset, kGgufExpertMatrixBytes);
    for (uint32_t i = 0; i < kPartsPerExpert; ++i) {
      const auto &matrix = i < kPartsPerMatrix ? src.ggufW1 : src.ggufW2;
      p.ggufParts[i] = planAlignedRead(*matrix.file, matrix.offset + (i % kPartsPerMatrix) * kPartBytes, kPartBytes);
    }
    return p;
  }
  if (!src.w1Scales || !src.w2Codes || !src.w2Scales)
    throw std::invalid_argument("missing streamed latent expert source tensor");
  if (src.w1Codes->bytes != LATENT_W1_CODES_BYTES || src.w1Scales->bytes != LATENT_W1_SCALES_BYTES ||
      src.w2Codes->bytes != LATENT_W2_CODES_BYTES || src.w2Scales->bytes != LATENT_W2_SCALES_BYTES)
    throw std::invalid_argument("unexpected streamed latent expert tensor size");
  PlannedSource p{src};
  if (src.w1Codes->file && src.w1Codes->file == src.w1Scales->file && src.w1Codes->file == src.w2Codes->file &&
      src.w1Codes->file == src.w2Scales->file && src.w1Scales->offset == src.w1Codes->offset + LATENT_W1_CODES_BYTES &&
      src.w2Codes->offset == src.w1Scales->offset + LATENT_W1_SCALES_BYTES &&
      src.w2Scales->offset == src.w2Codes->offset + LATENT_W2_CODES_BYTES) {
    const uint64_t fileOff = src.w1Codes->file->dataOffset() + src.w1Codes->offset;
    const uint64_t alignedStart = fileOff & ~(kHostPageBytes - 1);
    const uint64_t inPage = fileOff - alignedStart;
    const uint64_t alignedEnd = (fileOff + LATENT_EXPERT_SLOT_BYTES + kHostPageBytes - 1) & ~(kHostPageBytes - 1);
    const uint64_t readLen = std::min(alignedEnd, src.w1Codes->file->bytes()) - alignedStart;
    if (inPage + LATENT_EXPERT_SLOT_BYTES <= readLen && readLen <= LATENT_EXPERT_SLOT_STRIDE) {
      p.contiguous = true;
      p.fileOffset = fileOff;
      p.alignedStart = alignedStart;
      p.inPage = inPage;
      p.readLen = readLen;
    }
  }
  return p;
}

uint64_t readGgufPartIntoSlot(const PlannedSource &src, uint32_t part, uint8_t *slotPtr, bool useCache) {
  thread_local std::vector<uint8_t> raw(kPartBytes + 2 * kHostPageBytes);
  const AlignedRead &ar = src.ggufParts[part];
  const WeightSource *file = (useCache && ar.cachedFile) ? ar.cachedFile : ar.file;
  file->readFile(ar.alignedStart, {raw.data(), ar.readLen});
  const uint64_t block = (part % kPartsPerMatrix) * kPartBlocks;
  const uint64_t codesOff = (part < kPartsPerMatrix ? 0u : LATENT_W2_CODES_OFF) + block * 16u;
  const uint64_t scalesOff = (part < kPartsPerMatrix ? LATENT_W1_SCALES_OFF : LATENT_W2_SCALES_OFF) + block;
  unpackGgmlMxfp4Matrix(raw.data() + ar.inPage, slotPtr + codesOff, slotPtr + scalesOff, kPartBlocks);
  return ar.readLen;
}

uint64_t readExpertIntoSlot(const PlannedSource &src, uint8_t *slotPtr, bool useCache = false) {
  if (src.isGguf) {
    thread_local std::vector<uint8_t> raw(kGgufExpertMatrixBytes + 2 * kHostPageBytes);
    const WeightSource *f1 = (useCache && src.ggufW1.cachedFile) ? src.ggufW1.cachedFile : src.ggufW1.file;
    f1->readFile(src.ggufW1.alignedStart, {raw.data(), src.ggufW1.readLen});
    unpackGgmlMxfp4Matrix(raw.data() + src.ggufW1.inPage, slotPtr, slotPtr + LATENT_W1_SCALES_OFF, kGgufExpertBlocks);
    const WeightSource *f2 = (useCache && src.ggufW2.cachedFile) ? src.ggufW2.cachedFile : src.ggufW2.file;
    f2->readFile(src.ggufW2.alignedStart, {raw.data(), src.ggufW2.readLen});
    unpackGgmlMxfp4Matrix(raw.data() + src.ggufW2.inPage, slotPtr + LATENT_W2_CODES_OFF,
                          slotPtr + LATENT_W2_SCALES_OFF, kGgufExpertBlocks);
    return src.ggufW1.readLen + src.ggufW2.readLen;
  }
  if (src.contiguous) {
    const WeightSource *f = (useCache && src.cachedContiguousFile) ? src.cachedContiguousFile : src.raw.w1Codes->file;
    f->readFile(src.alignedStart, {slotPtr, src.readLen});
    if (src.inPage) std::memmove(slotPtr, slotPtr + src.inPage, LATENT_EXPERT_SLOT_BYTES);
    return src.readLen;
  }
  src.raw.w1Codes->read(0, {slotPtr, LATENT_W1_CODES_BYTES});
  src.raw.w1Scales->read(0, {slotPtr + LATENT_W1_SCALES_OFF, LATENT_W1_SCALES_BYTES});
  src.raw.w2Codes->read(0, {slotPtr + LATENT_W2_CODES_OFF, LATENT_W2_CODES_BYTES});
  src.raw.w2Scales->read(0, {slotPtr + LATENT_W2_SCALES_OFF, LATENT_W2_SCALES_BYTES});
  return LATENT_EXPERT_SLOT_BYTES;
}

struct ChunkPlan final {
  std::vector<uint32_t> slotsPerChunk;
  std::vector<uint32_t> firstSlot;
  uint32_t capSlots = 0;
  uint32_t floorSlots = 0;
  uint32_t floorChunks = 0;
};

ChunkPlan buildChunkPlan(uint32_t numLayers, const LatentExpertStoreOptions &opt, uint64_t maxBufferBytes) {
  const uint64_t tables = slotTableBytesFor(numLayers);
  const uint32_t totalExperts = numLayers * LATENT_EXPERTS;
  const uint64_t minBytes = LatentExpertStore::minimumBytes(numLayers);
  if (opt.memoryBytes < minBytes)
    throw std::invalid_argument("expert memory (" + std::to_string(opt.memoryBytes >> 20) +
                                " MiB) is below minimum (" + std::to_string(minBytes >> 20) + " MiB)");
  const uint32_t capSlots =
      std::min<uint32_t>(totalExperts, static_cast<uint32_t>((opt.memoryBytes - tables) / LATENT_EXPERT_SLOT_STRIDE));
  if (capSlots < LATENT_EXPERTS)
    throw std::invalid_argument("expert memory does not hold one full layer of routed experts");

  uint32_t floorSlots = 0;
  if (opt.floorBytes > 0) {
    if (opt.floorBytes < minBytes || opt.floorBytes > opt.memoryBytes)
      throw std::invalid_argument("expert floor bytes outside [minimumBytes, memoryBytes]");
    floorSlots = std::clamp<uint32_t>(static_cast<uint32_t>((opt.floorBytes - tables) / LATENT_EXPERT_SLOT_STRIDE),
                                      LATENT_EXPERTS, capSlots);
  } else {
    const double share = std::clamp(opt.floorShare, 0.0, 1.0);
    floorSlots = std::clamp<uint32_t>(static_cast<uint32_t>(double(capSlots) * share), LATENT_EXPERTS, capSlots);
  }

  const uint64_t largestBuf = opt.bufferBytes ? std::min(opt.bufferBytes, maxBufferBytes) : maxBufferBytes;
  const uint32_t maxChunkSlots = static_cast<uint32_t>(largestBuf / LATENT_EXPERT_SLOT_STRIDE);
  if (!maxChunkSlots) throw std::invalid_argument("device maxBufferLength cannot hold a single expert slot");

  ChunkPlan plan;
  plan.capSlots = capSlots;
  plan.floorSlots = floorSlots;

  uint32_t remFloor = floorSlots;
  while (remFloor > 0) {
    const uint32_t take = std::min(remFloor, maxChunkSlots);
    plan.slotsPerChunk.push_back(take);
    remFloor -= take;
  }
  plan.floorChunks = static_cast<uint32_t>(plan.slotsPerChunk.size());

  uint32_t remElastic = capSlots - floorSlots;
  if (remElastic > 0) {
    if (plan.floorChunks >= LATENT_EXPERT_MAX_CHUNKS)
      throw std::invalid_argument("expert floor already fills LATENT_EXPERT_MAX_CHUNKS");
    const uint32_t maxElasticChunks = LATENT_EXPERT_MAX_CHUNKS - plan.floorChunks;
    uint32_t elasticSlots =
        std::max<uint32_t>(1u, static_cast<uint32_t>(opt.elasticChunkBytes / LATENT_EXPERT_SLOT_STRIDE));
    const uint32_t minElasticSlots = (remElastic + maxElasticChunks - 1u) / maxElasticChunks;
    elasticSlots = std::clamp(std::max(elasticSlots, minElasticSlots), 1u, maxChunkSlots);
    while (remElastic > 0) {
      const uint32_t take = std::min(remElastic, elasticSlots);
      plan.slotsPerChunk.push_back(take);
      remElastic -= take;
    }
  }
  if (plan.slotsPerChunk.size() > LATENT_EXPERT_MAX_CHUNKS)
    throw std::invalid_argument("expert cache exceeds LATENT_EXPERT_MAX_CHUNKS");

  plan.firstSlot.reserve(plan.slotsPerChunk.size() + 1);
  uint32_t cursor = 0;
  for (uint32_t n : plan.slotsPerChunk) {
    plan.firstSlot.push_back(cursor);
    cursor += n;
  }
  plan.firstSlot.push_back(cursor);
  return plan;
}

} // namespace

struct LatentExpertStore::Impl final {
  struct SlotOwner final {
    uint32_t layer = UINT32_MAX;
    uint32_t expert = UINT32_MAX;
    [[nodiscard]] bool valid() const noexcept { return layer != UINT32_MAX; }
  };
  struct PendingRead final {
    uint32_t layer = 0;
    uint32_t expert = 0;
    uint32_t slot = 0;
  };
  struct AheadState final {
    uint32_t layer = UINT32_MAX;
    std::vector<PendingRead> items;
    std::shared_ptr<SsdReaders::Batch> batch;
    bool usePrefill = true;
  };

  metal::MetalBackend &backend;
  std::shared_ptr<const void> sourcesOwner;
  std::vector<std::shared_ptr<const WeightSource>> cachedSources;
  std::unique_ptr<CachedSpans> cachedSpans;
  std::shared_ptr<SsdReaders> readers;
  std::function<void()> checkSources;
  std::vector<std::vector<PlannedSource>> layers;
  uint32_t numLayers = 0;
  uint32_t prefillLayers = 0;
  uint32_t prefillAheadMinRows = 1024u;
  uint32_t prefillAheadMinDistinct = 416u;
  ChunkPlan plan;

  mutable std::mutex mutex;
  std::vector<metal::MetalBuffer> slotTables;
  std::vector<metal::MetalBuffer> chunks;
  uint32_t liveChunkCount = 0;
  std::shared_ptr<const std::vector<metal::MetalBuffer>> liveChunkList;

  SlotRecycler recycler;
  std::vector<SlotOwner> owners;
  uint64_t residentCount = 0;
  std::atomic<uint64_t> residentCountAtomic{0};
  uint64_t loadSeq = 0;
  bool released = false;
  bool failed = false;
  std::string failure;

  // Scratch vectors reused across load() calls under mutex.
  std::vector<uint32_t> scratchMissing;
  std::vector<PendingRead> scratchReads;

  // The previous large chunk predicts the next layer's routes. A cold
  // layer prefetches all experts. Unpredicted routes still load on demand.
  using ExpertMask = std::array<uint64_t, LATENT_EXPERTS / 64>;
  std::vector<ExpertMask> previousRoutes;

  bool scanned = false;

  void resetPredictions() {
    scanned = false;
    previousRoutes.resize(numLayers);
    for (auto &mask : previousRoutes) mask.fill(~uint64_t{0});
  }

  // Prepared by load() and launched on `then` once the next GPU buffer is committed.
  AheadState pendingAhead;
  AheadState activeAhead;

  mutable std::mutex statsMutex;
  ExpertStoreStats published;
  ExpertStoreStats::Use uses[2];
  struct StepTimes final {
    FineLatencyHistogram pickup, work, resume;
  };
  StepTimes stepTimes[2];
  std::atomic<uint64_t> aheadReadBytes[2]{{0}, {0}};
  std::atomic<uint64_t> totalReadBytes{0};
  uint64_t shrinks = 0;
  uint64_t regrows = 0;

  Impl(metal::MetalBackend &b, std::vector<std::vector<PlannedSource>> plannedLayers,
       std::shared_ptr<const void> owner, std::shared_ptr<SsdReaders> ssdReaders,
       std::function<void()> sourceCheck, uint32_t prefillLayerCount, uint32_t aheadMinRows,
       uint32_t aheadMinDistinct, bool fileCache, ChunkPlan p)
      : backend(b), sourcesOwner(std::move(owner)), readers(std::move(ssdReaders)),
        checkSources(std::move(sourceCheck)), layers(std::move(plannedLayers)),
        numLayers(static_cast<uint32_t>(layers.size())), prefillLayers(prefillLayerCount),
        prefillAheadMinRows(aheadMinRows), prefillAheadMinDistinct(aheadMinDistinct), plan(std::move(p)),
        recycler(plan.floorSlots), owners(plan.floorSlots) {
    resetPredictions();
    if (fileCache) {
      std::map<const WeightSource *, const WeightSource *> reopened;
      std::vector<CachedSpans::Span> spans;
      auto cachedFor = [&](const WeightSource *file) -> const WeightSource * {
        if (!file) return nullptr;
        const auto [it, inserted] = reopened.try_emplace(file, nullptr);
        if (inserted) {
          if (auto dup = reopenWeightSource(*file, WeightReads::Cached)) {
            const WeightSource *ptr = cachedSources.emplace_back(std::move(dup)).get();
            it->second = ptr;
            if (ptr->bytes() > ptr->dataOffset())
              spans.push_back({ptr, ptr->dataOffset(), ptr->bytes() - ptr->dataOffset()});
          }
        }
        return it->second;
      };
      for (auto &layer : layers) {
        for (auto &src : layer) {
          if (src.isGguf) {
            src.ggufW1.cachedFile = cachedFor(src.ggufW1.file);
            src.ggufW2.cachedFile = cachedFor(src.ggufW2.file);
            for (auto &part : src.ggufParts) part.cachedFile = cachedFor(part.file);
          } else if (src.contiguous) {
            src.cachedContiguousFile = cachedFor(src.raw.w1Codes->file);
          }
        }
      }
      if (!spans.empty())
        cachedSpans = std::make_unique<CachedSpans>(std::move(spans), TableFileCache::On,
                                                    expertCacheSampler(kDecodeFileCacheHeadroomBytes));
    }
    scratchMissing.reserve(LATENT_EXPERTS);
    scratchReads.reserve(LATENT_EXPERTS);
    slotTables.reserve(numLayers);
    for (uint32_t l = 0; l < numLayers; ++l) {
      auto buf = backend.allocateBuffer(LATENT_EXPERTS * sizeof(uint32_t), metal::BufferStorage::Shared,
                                        "latent expert slots");
      std::fill_n(static_cast<uint32_t *>(buf.contents()), LATENT_EXPERTS, kInvalidSlot);
      slotTables.push_back(std::move(buf));
    }
    chunks.resize(plan.slotsPerChunk.size());
    for (uint32_t c = 0; c < plan.floorChunks; ++c) {
      chunks[c] = backend.allocateBuffer(uint64_t{plan.slotsPerChunk[c]} * LATENT_EXPERT_SLOT_STRIDE,
                                         metal::BufferStorage::Shared, "latent expert floor");
    }
    liveChunkCount = plan.floorChunks;
    rebuildLiveChunksLocked();
    publishStatsLocked();
  }

  ~Impl() {
    const std::lock_guard lock(mutex);
    stopAheadLocked();
    pendingAhead = {};
  }

  uint32_t liveSlotsLocked() const noexcept { return plan.firstSlot[liveChunkCount]; }

  std::pair<uint32_t, uint32_t> locateSlotLocked(uint32_t slot) const noexcept {
    // Binary search over <= 64 chunks.
    auto it = std::upper_bound(plan.firstSlot.begin(), plan.firstSlot.begin() + liveChunkCount + 1, slot);
    const uint32_t chunk = static_cast<uint32_t>((it - plan.firstSlot.begin()) - 1);
    return {chunk, slot - plan.firstSlot[chunk]};
  }

  uint8_t *slotPointerLocked(uint32_t slot) const noexcept {
    const auto [c, local] = locateSlotLocked(slot);
    return static_cast<uint8_t *>(chunks[c].contents()) + uint64_t{local} * LATENT_EXPERT_SLOT_STRIDE;
  }

  uint32_t encodedSlotLocked(uint32_t slot) const noexcept {
    const auto [c, local] = locateSlotLocked(slot);
    return encodeSlot(c, local);
  }

  void writeSlotTableLocked(uint32_t layer, uint32_t expert, uint32_t encoded) noexcept {
    static_cast<uint32_t *>(slotTables[layer].contents())[expert] = encoded;
  }

  void rebuildLiveChunksLocked() {
    auto list = std::make_shared<std::vector<metal::MetalBuffer>>();
    list->reserve(liveChunkCount);
    for (uint32_t c = 0; c < liveChunkCount; ++c) list->push_back(chunks[c]);
    liveChunkList = std::move(list);
  }

  void setOwnerLocked(uint32_t slot, uint32_t layer, uint32_t expert) noexcept {
    if (!owners[slot].valid()) residentCountAtomic.store(++residentCount, std::memory_order_relaxed);
    owners[slot] = {layer, expert};
  }

  void clearOwnerOnlyLocked(uint32_t slot) noexcept {
    if (owners[slot].valid()) {
      owners[slot] = {};
      residentCountAtomic.store(--residentCount, std::memory_order_relaxed);
    }
  }

  void clearOwnerLocked(uint32_t slot) noexcept {
    if (owners[slot].valid()) {
      writeSlotTableLocked(owners[slot].layer, owners[slot].expert, kInvalidSlot);
      owners[slot] = {};
      residentCountAtomic.store(--residentCount, std::memory_order_relaxed);
    }
  }

  // A fully prefetched layer may perform zero demand reads. Validate either
  // source of new slots before publishing any addresses to the GPU.
  void validateBatchLocked(const std::vector<PendingRead> &items, std::exception_ptr err = {}) {
    try {
      if (err) std::rethrow_exception(err);
      if (checkSources) checkSources();
    } catch (...) {
      for (const auto &it : items) {
        clearOwnerOnlyLocked(it.slot);
        recycler.free(it.slot);
      }
      failed = true;
      try {
        throw;
      } catch (const std::exception &ex) {
        failure = ex.what();
      } catch (...) {
        failure = "unknown SSD expert read failure";
      }
      publishStatsLocked();
      throw;
    }
  }

  void retireAheadBatchLocked(bool finishAll) {
    if (!activeAhead.batch) return;
    auto batch = std::move(activeAhead.batch);
    const auto items = std::move(activeAhead.items);
    const size_t useIdx = activeAhead.usePrefill ? 0 : 1;
    activeAhead = {};
    if (finishAll) {
      readers->finish(*batch);
      validateBatchLocked(items);
    } else {
      // Cancelled batches have no consumer. Discard even completed slots
      // so cleanup never publishes unchecked weights or calls user code.
      readers->stop(*batch);
    }
    const size_t taken = batch->taken();
    uint64_t completed = 0;
    for (size_t i = 0; i < items.size(); ++i) {
      const PendingRead &it = items[i];
      if (finishAll && i < taken && batch->ended(i) && !batch->failed(i)) {
        writeSlotTableLocked(it.layer, it.expert, encodedSlotLocked(it.slot));
        ++completed;
      } else {
        if (owners[it.slot].layer == it.layer && owners[it.slot].expert == it.expert) clearOwnerOnlyLocked(it.slot);
        recycler.free(it.slot);
      }
    }
    const uint64_t movedAhead = aheadReadBytes[useIdx].exchange(0, std::memory_order_relaxed);
    const std::lock_guard sl(statsMutex);
    uses[useIdx].readAhead += completed;
    uses[useIdx].readBytes += movedAhead;
  }

  void stopAheadLocked() { retireAheadBatchLocked(false); }

  void publishStatsLocked() {
    ExpertStoreStats s;
    const uint64_t tables = slotTableBytesFor(numLayers);
    s.capBytes = tables + uint64_t{plan.capSlots} * LATENT_EXPERT_SLOT_STRIDE;
    s.floorBytes = tables + uint64_t{plan.floorSlots} * LATENT_EXPERT_SLOT_STRIDE;
    s.capChunks = plan.slotsPerChunk.size();
    s.experts = uint64_t{numLayers} * LATENT_EXPERTS;
    s.slotBytes = {LATENT_EXPERT_SLOT_STRIDE};
    s.shrinks = shrinks;
    s.regrows = regrows;
    s.failure = failure;
    if (!released) {
      const uint32_t liveSlots = liveSlotsLocked();
      s.chunks = liveChunkCount;
      s.arenaBytes = uint64_t{liveSlots} * LATENT_EXPERT_SLOT_STRIDE;
      s.liveBytes = tables + s.arenaBytes;
      s.slots = liveSlots;
      s.resident = residentCount;
      if (!failed) {
        if (liveChunkCount > plan.floorChunks) {
          s.releaseUnitBytes = uint64_t{plan.slotsPerChunk[liveChunkCount - 1]} * LATENT_EXPERT_SLOT_STRIDE;
          for (uint32_t c = liveChunkCount; c > plan.floorChunks; --c)
            s.releaseUnits.push_back(uint64_t{plan.slotsPerChunk[c - 1]} * LATENT_EXPERT_SLOT_STRIDE);
        }
        if (liveChunkCount < plan.slotsPerChunk.size()) {
          s.growUnitBytes = uint64_t{plan.slotsPerChunk[liveChunkCount]} * LATENT_EXPERT_SLOT_STRIDE;
        }
      }
    }
    const std::lock_guard sl(statsMutex);
    s.uses[0] = uses[0];
    s.uses[1] = uses[1];
    published = std::move(s);
  }

  // The first layer has no read-ahead. Leave room for it and the two
  // layers in flight, then spread the other slots across the remaining layers.
  void retainScanLocked(uint32_t layer, const std::array<uint32_t, LATENT_EXPERTS> &counts) {
    constexpr uint32_t reserve = 3u * LATENT_EXPERTS;
    const uint32_t slots = liveSlotsLocked();
    if (prefillLayers <= 3 || layer >= prefillLayers || slots <= reserve) return;
    const uint32_t limit = layer == 0 ? LATENT_EXPERTS : (slots - reserve) / (prefillLayers - 3);
    std::array<uint32_t, LATENT_EXPERTS> ids;
    uint32_t n = 0;
    for (uint32_t e = 0; e < LATENT_EXPERTS; ++e)
      if (counts[e]) ids[n++] = e;
    if (n > limit)
      std::nth_element(ids.begin(), ids.begin() + limit, ids.begin() + n,
                       [&](uint32_t a, uint32_t b) { return counts[a] > counts[b]; });
    for (uint32_t i = 0; i < std::min(n, limit); ++i)
      if (const auto slot = recycler.find(expertKey(layer, ids[i]))) recycler.keepScan(*slot);
    scanned = true;
  }

  // Decode visits early layers first. Reorder only scan entries so late
  // layers give up their slots first, without changing decode frequency.
  void finishScanLocked() {
    for (uint32_t layer = prefillLayers; layer-- > 0;) {
      const auto &mask = previousRoutes[layer];
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        if (!(mask[e >> 6] & (uint64_t{1} << (e & 63u)))) continue;
        if (const auto slot = recycler.find(expertKey(layer, e))) recycler.keepScan(*slot);
      }
    }
    scanned = false;
  }

  void load(uint32_t layer, uint32_t rows, bool isPrefill, const metal::MetalBuffer &routesBuf,
            const metal::MetalBuffer &tileDescsBuf, bool groupContinue = false, uint32_t groupRows = 0) {
    const std::lock_guard lock(mutex);
    if (failed) throw std::runtime_error("latent expert store failed: " + failure);
    if (released) throw std::logic_error("latent expert load while store is released");

    const size_t useIdx = isPrefill ? 0 : 1;
    // Drop any stale pending ahead that was never started.
    for (const auto &it : pendingAhead.items) {
      if (owners[it.slot].layer == it.layer && owners[it.slot].expert == it.expert) clearOwnerOnlyLocked(it.slot);
      recycler.free(it.slot);
    }
    pendingAhead = {};

    // Finish matching prefill prefetch or cleanly stop mismatched prefetch,
    // except on layer-major continuation chunks (groupContinue) where layer+1
    // read-ahead stays in flight while this layer's remaining chunks run.
    bool preserveAhead = groupContinue && isPrefill && activeAhead.batch && activeAhead.layer == layer + 1u;
    ExpertMask prefetchedMask{};
    if (!preserveAhead) {
      const bool matchingAhead = activeAhead.batch && activeAhead.layer == layer && isPrefill;
      if (matchingAhead) {
        for (const auto &it : activeAhead.items) prefetchedMask[it.expert >> 6] |= (uint64_t{1} << (it.expert & 63u));
      }
      retireAheadBatchLocked(matchingAhead);
    }

    const uint32_t effectiveRows = groupRows ? groupRows : rows;
    const bool large = isPrefill && effectiveRows >= prefillAheadMinRows;
    if (scanned && !large) finishScanLocked();
    const bool scan = isScan(isPrefill, effectiveRows);

    // Collect distinct routed experts for this layer.
    std::array<uint32_t, LATENT_EXPERTS> counts;
    const bool trackCounts = large && !groupContinue;
    if (trackCounts) counts.fill(0);
    ExpertMask needed{};
    if (rows == 1) {
      const auto *r = static_cast<const uint32_t *>(routesBuf.contents());
      for (uint32_t i = 0; i < LATENT_ROUTES; ++i) {
        const uint32_t e = r[i];
        if (e < LATENT_EXPERTS) needed[e >> 6] |= (uint64_t{1} << (e & 63u));
      }
    } else {
      const auto *descs = static_cast<const uint32_t *>(tileDescsBuf.contents());
      const uint32_t totalTiles = descs[1]; // tile_descs[0].y
      const uint32_t maxTiles = static_cast<uint32_t>(tileDescsBuf.sizeBytes() / 16u);
      const uint32_t capped = std::min(totalTiles, maxTiles > 2u ? maxTiles - 2u : 0u);
      for (uint32_t t = 0; t < capped; ++t) {
        const uint32_t *tile = descs + (2u + t) * 4u;
        const uint32_t e = tile[0];
        if (e >= LATENT_EXPERTS) continue;
        needed[e >> 6] |= (uint64_t{1} << (e & 63u));
        if (trackCounts) counts[e] += tile[2];
      }
    }

    ++loadSeq;
    const uint64_t thisLoad = loadSeq;
    uint32_t distinctCount = 0;
    uint32_t prefetchedHits = 0;
    auto &missingExperts = scratchMissing;
    missingExperts.clear();

    // Pass 1: pin all currently resident hits so evictions in Pass 2 never touch them.
    for (uint32_t word = 0; word < needed.size(); ++word) {
      uint64_t bits = needed[word];
      while (bits) {
        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
        bits &= (bits - 1);
        const uint32_t e = word * 64u + bit;
        ++distinctCount;
        const uint64_t key = expertKey(layer, e);
        if (const auto slot = recycler.find(key)) {
          recycler.touch(*slot, thisLoad, scan);
          writeSlotTableLocked(layer, e, encodedSlotLocked(*slot));
          if (prefetchedMask[word] & (uint64_t{1} << bit)) ++prefetchedHits;
        } else {
          missingExperts.push_back(e);
        }
      }
    }

    // Protect in-flight layer+1 read-ahead slots (and earlier chunks' resident
    // slots of this layer) before Pass 2 claims any slot for a rare miss.
    if (groupContinue && !missingExperts.empty()) {
      const uint32_t liveSlots = liveSlotsLocked();
      if (preserveAhead) {
        if (liveSlots >= distinctCount + activeAhead.items.size()) {
          for (const auto &it : activeAhead.items) recycler.touch(it.slot, thisLoad, true);
        } else {
          retireAheadBatchLocked(false);
          preserveAhead = false;
        }
      }
      const uint32_t aheadCount = preserveAhead ? static_cast<uint32_t>(activeAhead.items.size()) : 0u;
      if (liveSlots >= LATENT_EXPERTS + aheadCount) {
        const auto &prevMask = previousRoutes[layer];
        for (uint32_t word = 0; word < prevMask.size(); ++word) {
          uint64_t bits = prevMask[word] & ~needed[word];
          while (bits) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
            bits &= (bits - 1);
            const uint32_t e = word * 64u + bit;
            if (const auto slot = recycler.find(expertKey(layer, e))) recycler.touch(*slot, thisLoad, true);
          }
        }
      }
    }

    // Pass 2: claim slots for missing experts and read in parallel on SsdReaders.
    auto &reads = scratchReads;
    reads.clear();
    for (uint32_t e : missingExperts) {
      const uint64_t key = expertKey(layer, e);
      const uint32_t slot = recycler.claim(key, thisLoad, scan);
      clearOwnerLocked(slot);
      setOwnerLocked(slot, layer, e);
      reads.push_back({layer, e, slot});
    }

    if (!reads.empty()) {
      std::atomic<uint64_t> batchBytes{0};
      const bool useCache = !isPrefill && cachedSpans && cachedSpans->cached();
      // Small decode batches need parallelism within each expert. Prefill
      // already uses all readers with one task per expert.
      const bool splitGguf = layers[layer][0].isGguf && !isPrefill;
      const size_t tasksPerExpert = splitGguf ? kPartsPerExpert : 1u;
      auto batch = readers->runBatch(reads.size() * tasksPerExpert,
                                     [this, &reads, &batchBytes, useCache, splitGguf](size_t taskIdx) {
                                       if (splitGguf) {
                                         const PendingRead &req = reads[taskIdx / kPartsPerExpert];
                                         uint8_t *dst = slotPointerLocked(req.slot);
                                         batchBytes.fetch_add(
                                             readGgufPartIntoSlot(layers[req.layer][req.expert],
                                                                  static_cast<uint32_t>(taskIdx % kPartsPerExpert), dst, useCache),
                                             std::memory_order_relaxed);
                                       } else {
                                         const PendingRead &req = reads[taskIdx];
                                         uint8_t *dst = slotPointerLocked(req.slot);
                                         batchBytes.fetch_add(
                                             readExpertIntoSlot(layers[req.layer][req.expert], dst, useCache),
                                             std::memory_order_relaxed);
                                       }
                                     });
      const uint64_t moved = batchBytes.load(std::memory_order_relaxed);
      {
        const std::lock_guard sl(statsMutex);
        uses[useIdx].readBytes += moved;
      }
      totalReadBytes.fetch_add(moved, std::memory_order_relaxed);

      validateBatchLocked(reads, batch->failure());
      for (const PendingRead &req : reads) {
        writeSlotTableLocked(req.layer, req.expert, encodedSlotLocked(req.slot));
      }
    }

    {
      const std::lock_guard sl(statsMutex);
      uses[useIdx].loads += 1;
      uses[useIdx].routed += distinctCount;
      uses[useIdx].read += reads.size() + prefetchedHits;
      uses[useIdx].prefetched += prefetchedHits;
    }

    if (large) {
      if (groupContinue) {
        for (size_t word = 0; word < needed.size(); ++word) previousRoutes[layer][word] |= needed[word];
      } else {
        previousRoutes[layer] = needed;
        if (rows > 1) retainScanLocked(layer, counts);
      }
    }

    // Plan next-layer background prefetch during long diverse prefill chunks when enough unpinned slots exist.
    const uint32_t liveSlots = liveSlotsLocked();
    if (!groupContinue && large && distinctCount >= prefillAheadMinDistinct &&
        layer + 1u < prefillLayers && liveSlots >= distinctCount + LATENT_EXPERTS) {
      const uint32_t nextLayer = layer + 1u;
      std::vector<uint32_t> nextMissing;
      nextMissing.reserve(LATENT_EXPERTS);
      uint32_t nextResident = 0;
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        if (!(previousRoutes[nextLayer][e >> 6] & (uint64_t{1} << (e & 63u)))) continue;
        if (const auto slot = recycler.find(expertKey(nextLayer, e))) {
          recycler.touch(*slot, thisLoad, true);
          ++nextResident;
        } else {
          nextMissing.push_back(e);
        }
      }
      const uint32_t reserveCurrent = (groupRows > rows) ? LATENT_EXPERTS : distinctCount;
      const uint32_t room =
          liveSlots > reserveCurrent + nextResident ? liveSlots - reserveCurrent - nextResident : 0u;
      const size_t planCount = std::min<size_t>(nextMissing.size(), room);
      std::vector<PendingRead> nextReads;
      nextReads.reserve(planCount);
      for (size_t i = 0; i < planCount; ++i) {
        const uint32_t e = nextMissing[i];
        const uint32_t slot = recycler.claim(expertKey(nextLayer, e), thisLoad, true);
        clearOwnerLocked(slot);
        setOwnerLocked(slot, nextLayer, e);
        nextReads.push_back({nextLayer, e, slot});
      }
      if (!nextReads.empty()) {
        pendingAhead.layer = nextLayer;
        pendingAhead.items = std::move(nextReads);
        pendingAhead.usePrefill = isPrefill;
      }
    }
  }

  void startAhead() {
    const std::lock_guard lock(mutex);
    if (failed || released || pendingAhead.items.empty()) return;
    if (activeAhead.batch) stopAheadLocked();
    activeAhead.layer = pendingAhead.layer;
    activeAhead.items = std::move(pendingAhead.items);
    activeAhead.usePrefill = pendingAhead.usePrefill;
    pendingAhead = {};
    const size_t count = activeAhead.items.size();
    const size_t useIdx = activeAhead.usePrefill ? 0 : 1;
    // Snapshot raw pointers (chunks stay live throughout the command and
    // stopAheadLocked waits for readers before any chunk shrinks/releases).
    std::vector<std::pair<const PlannedSource *, uint8_t *>> targets;
    targets.reserve(count);
    for (const PendingRead &req : activeAhead.items)
      targets.emplace_back(&layers[req.layer][req.expert], slotPointerLocked(req.slot));
    activeAhead.batch = readers->start(
        count,
        [this, targets = std::move(targets), useIdx](size_t idx) {
          const uint64_t bytes = readExpertIntoSlot(*targets[idx].first, targets[idx].second);
          totalReadBytes.fetch_add(bytes, std::memory_order_relaxed);
          aheadReadBytes[useIdx].fetch_add(bytes, std::memory_order_relaxed);
        },
        readers->readers());
  }

  uint64_t shrinkToLocked(uint32_t targetChunks) {
    if (backend.commandInFlight()) return 0;
    stopAheadLocked();
    if (released || failed || targetChunks >= liveChunkCount || targetChunks < plan.floorChunks) return 0;
    const uint32_t newSlots = plan.firstSlot[targetChunks];
    const uint32_t oldSlots = liveSlotsLocked();
    recycler.compact(
        newSlots,
        [this](uint32_t slot) { clearOwnerLocked(slot); },
        [this](uint32_t from, uint32_t to) {
          std::memcpy(slotPointerLocked(to), slotPointerLocked(from), LATENT_EXPERT_SLOT_BYTES);
          const SlotOwner o = owners[from];
          owners[from] = {};
          owners[to] = o;
          if (o.valid()) writeSlotTableLocked(o.layer, o.expert, encodedSlotLocked(to));
        });
    owners.resize(newSlots);
    for (uint32_t c = targetChunks; c < liveChunkCount; ++c) chunks[c] = {};
    const uint32_t dropped = liveChunkCount - targetChunks;
    liveChunkCount = targetChunks;
    shrinks += dropped;
    rebuildLiveChunksLocked();
    publishStatsLocked();
    return uint64_t{oldSlots - newSlots} * LATENT_EXPERT_SLOT_STRIDE;
  }

  metal::AllocationResult growOneLocked(const metal::AllocationAdmission &admit) {
    if (backend.commandInFlight()) return {};
    stopAheadLocked();
    if (released || failed || liveChunkCount >= plan.slotsPerChunk.size()) return {};
    const uint32_t nextChunk = liveChunkCount;
    const uint64_t chunkBytes = uint64_t{plan.slotsPerChunk[nextChunk]} * LATENT_EXPERT_SLOT_STRIDE;
    metal::MetalBuffer buf;
    const auto res = admit(chunkBytes, [&] {
      buf = backend.allocateBuffer(chunkBytes, metal::BufferStorage::Shared, "latent expert elastic");
    });
    if (!res) return res;
    chunks[nextChunk] = std::move(buf);
    liveChunkCount = nextChunk + 1;
    const uint32_t newSlots = liveSlotsLocked();
    recycler.resize(newSlots);
    owners.resize(newSlots);
    ++regrows;
    rebuildLiveChunksLocked();
    publishStatsLocked();
    return res;
  }
};

void unpackGgmlMxfp4Matrix(const uint8_t *src, uint8_t *dstCodes, uint8_t *dstScales, uint64_t blockCount) noexcept {
  uint64_t b = 0;
#if defined(__aarch64__)
  for (; b + 4u <= blockCount; b += 4u) {
    const uint8_t *b0 = src + (b + 0u) * kGgufMxfp4BlockBytes;
    const uint8_t *b1 = src + (b + 1u) * kGgufMxfp4BlockBytes;
    const uint8_t *b2 = src + (b + 2u) * kGgufMxfp4BlockBytes;
    const uint8_t *b3 = src + (b + 3u) * kGgufMxfp4BlockBytes;
    dstScales[b + 0u] = b0[0];
    dstScales[b + 1u] = b1[0];
    dstScales[b + 2u] = b2[0];
    dstScales[b + 3u] = b3[0];
    const uint8x8x2_t p0 = vld2_u8(b0 + 1);
    const uint8x8x2_t p1 = vld2_u8(b1 + 1);
    const uint8x8x2_t p2 = vld2_u8(b2 + 1);
    const uint8x8x2_t p3 = vld2_u8(b3 + 1);
    vst1q_u8(dstCodes + (b + 0u) * 16u,
             vcombine_u8(vsli_n_u8(p0.val[0], p0.val[1], 4), vsri_n_u8(p0.val[1], p0.val[0], 4)));
    vst1q_u8(dstCodes + (b + 1u) * 16u,
             vcombine_u8(vsli_n_u8(p1.val[0], p1.val[1], 4), vsri_n_u8(p1.val[1], p1.val[0], 4)));
    vst1q_u8(dstCodes + (b + 2u) * 16u,
             vcombine_u8(vsli_n_u8(p2.val[0], p2.val[1], 4), vsri_n_u8(p2.val[1], p2.val[0], 4)));
    vst1q_u8(dstCodes + (b + 3u) * 16u,
             vcombine_u8(vsli_n_u8(p3.val[0], p3.val[1], 4), vsri_n_u8(p3.val[1], p3.val[0], 4)));
  }
#endif
  for (; b < blockCount; ++b) {
    const uint8_t *blk = src + b * kGgufMxfp4BlockBytes;
    dstScales[b] = blk[0];
    const uint8_t *qs = blk + 1;
    uint8_t *out = dstCodes + b * 16u;
    for (uint32_t k = 0; k < 8u; ++k) {
      const uint8_t a = qs[2u * k];
      const uint8_t c = qs[2u * k + 1u];
      out[k] = static_cast<uint8_t>((a & 0x0Fu) | ((c & 0x0Fu) << 4));
      out[8u + k] = static_cast<uint8_t>((a >> 4) | (c & 0xF0u));
    }
  }
}

uint64_t LatentExpertStore::minimumBytes(uint32_t numLayers) noexcept {
  return slotTableBytesFor(numLayers) + uint64_t{LATENT_EXPERTS} * LATENT_EXPERT_SLOT_STRIDE;
}

uint64_t LatentExpertStore::totalBytes(uint32_t numLayers) noexcept {
  return slotTableBytesFor(numLayers) + uint64_t{numLayers} * LATENT_EXPERTS * LATENT_EXPERT_SLOT_STRIDE;
}

LatentExpertStore::LatentExpertStore(metal::MetalBackend &backend,
                                     std::vector<std::vector<LatentExpertSource>> layers,
                                     std::shared_ptr<const void> sourcesOwner, LatentExpertStoreOptions options) {
  if (layers.empty()) throw std::invalid_argument("latent expert store requires at least one layer");
  std::vector<std::vector<PlannedSource>> planned;
  planned.reserve(layers.size());
  for (const auto &layer : layers) {
    if (layer.size() != LATENT_EXPERTS)
      throw std::invalid_argument("each latent expert layer must have LATENT_EXPERTS experts");
    std::vector<PlannedSource> row;
    row.reserve(LATENT_EXPERTS);
    for (const auto &src : layer) row.push_back(planSource(src));
    planned.push_back(std::move(row));
  }
  auto readers = options.readers ? std::move(options.readers) : std::make_shared<SsdReaders>(kSsdReaders);
  const uint32_t prefillLayers = options.prefillLayers ? std::min<uint32_t>(options.prefillLayers, planned.size())
                                                       : static_cast<uint32_t>(planned.size());
  const uint32_t aheadMinRows = options.prefillAheadMinRows ? options.prefillAheadMinRows : 1024u;
  const uint32_t aheadMinDistinct = options.prefillAheadMinDistinct ? options.prefillAheadMinDistinct : 416u;
  ChunkPlan plan =
      buildChunkPlan(static_cast<uint32_t>(planned.size()), options, backend.capabilities().maxBufferLengthBytes);
  impl_ = std::make_shared<Impl>(backend, std::move(planned), std::move(sourcesOwner), std::move(readers),
                                 std::move(options.checkSources), prefillLayers, aheadMinRows, aheadMinDistinct,
                                 options.fileCache, std::move(plan));
}

LatentExpertStore::~LatentExpertStore() = default;

void LatentExpertStore::addLoad(metal::CommandGraph &graph, uint32_t layer, uint32_t rows, bool isPrefill,
                                const metal::MetalBuffer &routes, const metal::MetalBuffer &tileDescs,
                                const std::function<void()> &beside, bool groupContinue, uint32_t groupRows) const {
  if (layer >= impl_->numLayers) throw std::out_of_range("latent expert store layer out of range");
  const size_t useIdx = isPrefill ? 0 : 1;
  const uint32_t effectiveRows = groupRows ? groupRows : rows;
  const metal::HostStepGpu gpu =
      (!groupContinue && isScan(isPrefill, effectiveRows)) ? metal::HostStepGpu::Idle : metal::HostStepGpu::Awake;
  auto timed = [impl = impl_, useIdx](const metal::HostStepTiming &t) {
    const auto ns = [](double s) { return uint64_t(s * 1e9); };
    const std::lock_guard sl(impl->statsMutex);
    impl->stepTimes[useIdx].pickup.add(ns(t.pickupSeconds));
    impl->stepTimes[useIdx].work.add(ns(t.workSeconds));
    impl->stepTimes[useIdx].resume.add(ns(t.resumeSeconds));
  };
  std::function<void()> then;
  if (!groupContinue) then = [impl = impl_] { impl->startAhead(); };
  std::vector<metal::MetalBuffer> writes;
  {
    const std::lock_guard lock(impl_->mutex);
    writes.reserve(1 + impl_->liveChunkCount);
    writes.push_back(impl_->slotTables[layer]);
    for (uint32_t c = 0; c < impl_->liveChunkCount; ++c) writes.push_back(impl_->chunks[c]);
  }
  graph.host(
      [impl = impl_, layer, rows, isPrefill, routes, tileDescs, groupContinue, groupRows] {
        impl->load(layer, rows, isPrefill, routes, tileDescs, groupContinue, groupRows);
      },
      std::move(timed), gpu, std::move(then), beside, std::move(writes));
}

metal::MetalBuffer LatentExpertStore::slotTable(uint32_t layer) const {
  if (layer >= impl_->numLayers) throw std::out_of_range("latent expert store layer out of range");
  return impl_->slotTables[layer];
}

std::shared_ptr<const std::vector<metal::MetalBuffer>> LatentExpertStore::liveChunks() const {
  const std::lock_guard lock(impl_->mutex);
  return impl_->liveChunkList;
}

bool LatentExpertStore::released() const noexcept {
  const std::lock_guard lock(impl_->mutex);
  return impl_->released;
}

void LatentExpertStore::release() {
  const std::lock_guard lock(impl_->mutex);
  impl_->stopAheadLocked();
  impl_->pendingAhead = {};
  if (impl_->released) return;
  for (auto &c : impl_->chunks) c = {};
  impl_->liveChunkCount = 0;
  impl_->liveChunkList = std::make_shared<std::vector<metal::MetalBuffer>>();
  impl_->recycler.reset();
  for (auto &o : impl_->owners) o = {};
  impl_->residentCount = 0;
  impl_->residentCountAtomic.store(0, std::memory_order_relaxed);
  for (auto &tbl : impl_->slotTables) impl_->backend.releaseMemory(tbl);
  impl_->released = true;
  impl_->publishStatsLocked();
}

bool LatentExpertStore::restore(const metal::AllocationAdmission &admit) {
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->released) return true;
  const uint64_t tablesBytes = slotTableBytesFor(impl_->numLayers);
  const uint64_t floorArena = uint64_t{impl_->plan.floorSlots} * LATENT_EXPERT_SLOT_STRIDE;
  std::vector<metal::MetalBuffer> restored(impl_->plan.floorChunks);
  size_t restoredTables = 0;
  const auto res = admit(tablesBytes + floorArena, [&] {
    try {
      for (; restoredTables < impl_->slotTables.size(); ++restoredTables)
        impl_->backend.restoreMemory(impl_->slotTables[restoredTables]);
      for (uint32_t c = 0; c < impl_->plan.floorChunks; ++c) {
        restored[c] = impl_->backend.allocateBuffer(uint64_t{impl_->plan.slotsPerChunk[c]} * LATENT_EXPERT_SLOT_STRIDE,
                                                    metal::BufferStorage::Shared, "latent expert floor");
      }
    } catch (...) {
      while (restoredTables) impl_->backend.releaseMemory(impl_->slotTables[--restoredTables]);
      throw;
    }
  });
  if (!res) throw metal::MetalAllocationError("latent expert floor restore", res.failure);
  for (uint32_t c = 0; c < impl_->plan.floorChunks; ++c) impl_->chunks[c] = std::move(restored[c]);
  impl_->liveChunkCount = impl_->plan.floorChunks;
  impl_->recycler.resize(impl_->plan.floorSlots);
  impl_->recycler.reset();
  impl_->owners.assign(impl_->plan.floorSlots, {});
  impl_->residentCount = 0;
  impl_->residentCountAtomic.store(0, std::memory_order_relaxed);
  for (auto &tbl : impl_->slotTables)
    std::fill_n(static_cast<uint32_t *>(tbl.contents()), LATENT_EXPERTS, kInvalidSlot);
  impl_->resetPredictions();
  impl_->released = false;
  impl_->rebuildLiveChunksLocked();
  impl_->publishStatsLocked();
  return true;
}

uint64_t LatentExpertStore::releaseAboveFloor() {
  const std::lock_guard lock(impl_->mutex);
  if (impl_->liveChunkCount <= impl_->plan.floorChunks) return 0;
  return impl_->shrinkToLocked(impl_->liveChunkCount - 1u);
}

uint64_t LatentExpertStore::releaseToFloor() {
  const std::lock_guard lock(impl_->mutex);
  return impl_->shrinkToLocked(impl_->plan.floorChunks);
}

metal::AllocationResult LatentExpertStore::growTowardCap(const metal::AllocationAdmission &admit) {
  const std::lock_guard lock(impl_->mutex);
  return impl_->growOneLocked(admit);
}

ExpertStoreStats LatentExpertStore::stats() const {
  const std::lock_guard sl(impl_->statsMutex);
  ExpertStoreStats s = impl_->published;
  s.resident = impl_->residentCountAtomic.load(std::memory_order_relaxed);
  for (size_t i = 0; i < 2; ++i) {
    s.uses[i] = impl_->uses[i];
    s.uses[i].readBytes += impl_->aheadReadBytes[i].load(std::memory_order_relaxed);
    s.uses[i].pickup = impl_->stepTimes[i].pickup.snapshot();
    s.uses[i].work = impl_->stepTimes[i].work.snapshot();
    s.uses[i].resume = impl_->stepTimes[i].resume.snapshot();
  }
  return s;
}

uint64_t LatentExpertStore::readBytes() const noexcept {
  return impl_->totalReadBytes.load(std::memory_order_relaxed);
}

bool LatentExpertStore::fileCacheEnabled() const noexcept { return impl_->cachedSpans != nullptr; }

} // namespace splash::model
