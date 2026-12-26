#include "model/LatentExpertStore.hpp"

#include "model/SlotRecycler.hpp"
#include "AwakeClock.hpp"
#include "ops/PagedKv.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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
constexpr uint32_t kInvalidSlot = LATENT_EXPERT_NO_SLOT;
constexpr uint64_t kGgufMxfp4BlockBytes = 17u;
constexpr uint64_t kExpertWeights = uint64_t{LATENT_WIDTH} * LATENT_HIDDEN;
// Each decode miss loads both matrices. Keep the slices block aligned so
// independent readers unpack directly into disjoint spans of the planes.
constexpr uint32_t kPartsPerMatrix = 4u;
constexpr uint32_t kPartsPerExpert = 2u * kPartsPerMatrix;
// Headroom demanded above the OS file-cache floor before opt-in decode reads
// use cached file handles (one worst-case 8-lane decode round).
constexpr uint64_t kDecodeFileCacheHeadroomBytes = uint64_t{LATENT_ROUTES} * 8u * LATENT_EXPERT_SLOT_STRIDE;

// One matrix of a layer's experts: its native blocks in the file and its
// planes in a slot.
struct MatrixLayout final {
  uint32_t format = GGUF_FMT_MXFP4;
  LatentSlotParams at{};
  uint64_t blocks = 0, blockBytes = 0;
  uint64_t end = 0; // of the planes in the slot
  [[nodiscard]] uint64_t bytes() const noexcept { return blocks * blockBytes; }
};

MatrixLayout matrixLayout(uint32_t format, uint64_t start) {
  if (format != GGUF_FMT_MXFP4 && !latentGridFormat(format))
    throw std::invalid_argument("unsupported streamed latent expert format");
  const QuantFormat &f = kQuantFormats[format];
  MatrixLayout m;
  m.format = format;
  m.blocks = kExpertWeights / f.block_elements;
  m.blockBytes = f.block_bytes;
  const uint64_t groups = kExpertWeights / 32u;
  const auto [plane0Bytes, plane1Bytes] = latentPlaneBytes(format);
  const uint64_t plane1 = start + groups * plane0Bytes;
  const uint64_t meta = plane1 + groups * plane1Bytes;
  m.at = {0u, static_cast<uint32_t>(start), static_cast<uint32_t>(plane1), static_cast<uint32_t>(meta)};
  m.end = meta + groups / f.meta_groups * f.meta_bytes;
  return m;
}

struct LayerLayout final {
  MatrixLayout w1, w2;
  [[nodiscard]] uint64_t bytes() const noexcept { return w2.end; }
};

LayerLayout layerLayout(uint32_t w1, uint32_t w2) {
  LayerLayout l;
  l.w1 = matrixLayout(w1, 0);
  l.w2 = matrixLayout(w2, (l.w1.end + 255u) & ~uint64_t{255});
  return l;
}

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

PlannedSource planSource(const LatentExpertSource &src, const LayerLayout &layout) {
  if (!src.w1Codes) {
    if (!src.ggufW1.file || !src.ggufW2.file || src.ggufW1.bytes != layout.w1.bytes() ||
        src.ggufW2.bytes != layout.w2.bytes())
      throw std::invalid_argument("missing or invalid streamed GGUF latent expert source");
    PlannedSource p{src};
    p.isGguf = true;
    p.ggufW1 = planAlignedRead(*src.ggufW1.file, src.ggufW1.offset, src.ggufW1.bytes);
    p.ggufW2 = planAlignedRead(*src.ggufW2.file, src.ggufW2.offset, src.ggufW2.bytes);
    for (uint32_t i = 0; i < kPartsPerExpert; ++i) {
      const auto &matrix = i < kPartsPerMatrix ? src.ggufW1 : src.ggufW2;
      const uint64_t partBytes = matrix.bytes / kPartsPerMatrix;
      p.ggufParts[i] = planAlignedRead(*matrix.file, matrix.offset + (i % kPartsPerMatrix) * partBytes, partBytes);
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

// Reads go through a buffer of the reader's own, as large as the largest
// matrix with the pages around it.
std::vector<uint8_t> &readBuffer(uint64_t bytes) {
  thread_local std::vector<uint8_t> raw;
  if (raw.size() < bytes) raw.resize(bytes);
  return raw;
}

uint64_t readBlocks(const AlignedRead &ar, const MatrixLayout &matrix, uint64_t first, uint64_t count,
                    uint8_t *slotPtr, bool useCache) {
  auto &raw = readBuffer(ar.readLen);
  const WeightSource *file = (useCache && ar.cachedFile) ? ar.cachedFile : ar.file;
  file->readFile(ar.alignedStart, {raw.data(), ar.readLen});
  unpackLatentBlocks(matrix.format, raw.data() + ar.inPage, slotPtr, matrix.at, first, count);
  return ar.readLen;
}

uint64_t readGgufPartIntoSlot(const PlannedSource &src, const LayerLayout &layout, uint32_t part, uint8_t *slotPtr,
                              bool useCache) {
  const MatrixLayout &matrix = part < kPartsPerMatrix ? layout.w1 : layout.w2;
  const uint64_t count = matrix.blocks / kPartsPerMatrix;
  return readBlocks(src.ggufParts[part], matrix, (part % kPartsPerMatrix) * count, count, slotPtr, useCache);
}

uint64_t readExpertIntoSlot(const PlannedSource &src, const LayerLayout &layout, uint8_t *slotPtr,
                            bool useCache = false) {
  if (src.isGguf)
    return readBlocks(src.ggufW1, layout.w1, 0, layout.w1.blocks, slotPtr, useCache) +
           readBlocks(src.ggufW2, layout.w2, 0, layout.w2.blocks, slotPtr, useCache);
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

ChunkPlan buildChunkPlan(uint32_t numLayers, const LatentExpertStoreOptions &opt, uint64_t stride,
                         uint64_t maxBufferBytes) {
  const uint64_t tables = slotTableBytesFor(numLayers);
  const uint32_t totalExperts = numLayers * LATENT_EXPERTS;
  const uint64_t minBytes = tables + uint64_t{LATENT_EXPERTS} * stride;
  if (opt.memoryBytes < minBytes)
    throw std::invalid_argument("expert memory (" + std::to_string(opt.memoryBytes >> 20) +
                                " MiB) is below minimum (" + std::to_string(minBytes >> 20) + " MiB)");
  const uint32_t capSlots =
      std::min<uint32_t>(totalExperts, static_cast<uint32_t>((opt.memoryBytes - tables) / stride));
  if (capSlots < LATENT_EXPERTS)
    throw std::invalid_argument("expert memory does not hold one full layer of routed experts");

  uint32_t floorSlots = 0;
  if (opt.floorBytes > 0) {
    if (opt.floorBytes < minBytes || opt.floorBytes > opt.memoryBytes)
      throw std::invalid_argument("expert floor bytes outside [minimumBytes, memoryBytes]");
    floorSlots = std::clamp<uint32_t>(static_cast<uint32_t>((opt.floorBytes - tables) / stride),
                                      LATENT_EXPERTS, capSlots);
  } else {
    const double share = std::clamp(opt.floorShare, 0.0, 1.0);
    floorSlots = std::clamp<uint32_t>(static_cast<uint32_t>(double(capSlots) * share), LATENT_EXPERTS, capSlots);
  }

  const uint64_t largestBuf = opt.bufferBytes ? std::min(opt.bufferBytes, maxBufferBytes) : maxBufferBytes;
  const uint32_t maxChunkSlots = static_cast<uint32_t>(largestBuf / stride);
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
        std::max<uint32_t>(1u, static_cast<uint32_t>(opt.elasticChunkBytes / stride));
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

// The layers whose experts share slots of one size, with those slots.
struct SlotClass final {
  uint64_t stride = 0;
  uint32_t layers = 0;
};

// Merges the layers' slot sizes into classes, each as large as its largest
// layer's: a size under `merge` of a class's starts the next one. Every class
// must hold a whole layer, so each one ties memory up. Sets each layer's class.
constexpr double kOwnClass = 1.0, kSharedClass = 0.93;
std::vector<SlotClass> slotClasses(const std::vector<LayerLayout> &layouts, uint64_t padding, double merge,
                                   std::vector<uint32_t> &classOf) {
  std::vector<uint64_t> sizes;
  for (const auto &l : layouts) sizes.push_back(l.bytes());
  std::sort(sizes.rbegin(), sizes.rend());
  std::vector<SlotClass> classes;
  std::vector<uint64_t> tops;
  for (uint64_t bytes : sizes)
    if (tops.empty() || double(bytes) < merge * double(tops.back())) {
      tops.push_back(bytes);
      classes.push_back({((bytes + 255u) & ~uint64_t{255}) + padding, 0u});
    }
  classOf.resize(layouts.size());
  for (size_t l = 0; l < layouts.size(); ++l) {
    uint32_t c = 0;
    while (c + 1u < tops.size() && tops[c + 1u] >= layouts[l].bytes()) ++c;
    classOf[l] = c;
    ++classes[c].layers;
  }
  return classes;
}

// Shares `bytes` among the classes: the same part of every layer's experts,
// and never less than a layer.
std::vector<uint64_t> shareSlots(const std::vector<SlotClass> &classes, uint64_t bytes) {
  auto slotsAt = [&](double part) {
    std::vector<uint64_t> slots;
    for (const auto &c : classes)
      slots.push_back(std::max<uint64_t>(LATENT_EXPERTS, static_cast<uint64_t>(part * c.layers * LATENT_EXPERTS)));
    return slots;
  };
  auto used = [&](const std::vector<uint64_t> &slots) {
    uint64_t sum = 0;
    for (size_t c = 0; c < classes.size(); ++c) sum += slots[c] * classes[c].stride;
    return sum;
  };
  if (used(slotsAt(0.0)) > bytes)
    throw std::invalid_argument("expert memory (" + std::to_string(bytes >> 20) + " MiB) is below minimum (" +
                                std::to_string((used(slotsAt(0.0)) >> 20) + 1u) + " MiB) for " +
                                std::to_string(classes.size()) + " sizes of experts");
  if (used(slotsAt(1.0)) <= bytes) return slotsAt(1.0);
  double lo = 0.0, hi = 1.0;
  for (int i = 0; i < 40; ++i) {
    const double mid = 0.5 * (lo + hi);
    (used(slotsAt(mid)) <= bytes ? lo : hi) = mid;
  }
  return slotsAt(lo);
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
  std::vector<LayerLayout> layouts;
  std::vector<ops::LatentExpertSlots> slotViews;
  uint32_t numLayers = 0;
  uint32_t prefillLayers = 0;
  uint32_t prefillAheadMinRows = 1024u;
  uint32_t prefillAheadMinDistinct = 416u;

  // The slots of one size, with their own recycling order. Its chunks are
  // chunks[firstChunk ...]. Only a store of one pool is elastic.
  struct Pool final {
    ChunkPlan plan;
    uint64_t stride;
    uint32_t firstChunk;
    uint32_t layers;
    SlotRecycler recycler;
    std::vector<SlotOwner> owners;
    uint32_t liveChunkCount = 0;
    Pool(ChunkPlan p, uint64_t slotStride, uint32_t chunk, uint32_t layerCount)
        : plan(std::move(p)), stride(slotStride), firstChunk(chunk), layers(layerCount), recycler(plan.floorSlots),
          owners(plan.floorSlots) {}
    [[nodiscard]] uint32_t liveSlots() const noexcept { return plan.firstSlot[liveChunkCount]; }
  };
  std::vector<Pool> pools;
  std::vector<uint32_t> poolOf;
  // LatentExpertStoreOptions::routes.
  uint32_t served = LATENT_ROUTES;
  [[nodiscard]] Pool &pool(uint32_t layer) noexcept { return pools[poolOf[layer]]; }
  [[nodiscard]] const Pool &pool(uint32_t layer) const noexcept { return pools[poolOf[layer]]; }

  mutable std::mutex mutex;
  std::vector<metal::MetalBuffer> slotTables;
  std::vector<metal::MetalBuffer> chunks;
  std::shared_ptr<const std::vector<metal::MetalBuffer>> liveChunkList;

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

  // A decode load under way between its two steps (addSplitLoad): the reads
  // of the experts its layer routes and lacked. The tables a layer's two
  // expert passes read, each expert in one of them at most, and the tiles of
  // the second.
  struct Split final {
    uint32_t layer = UINT32_MAX;
    std::vector<PendingRead> items;
    std::shared_ptr<SsdReaders::Batch> batch;
    std::shared_ptr<std::atomic<uint64_t>> bytes;
  };
  Split split;
  std::vector<metal::MetalBuffer> presentTables, lateTables, lateTiles;
  // A step's tiles at most: its rows' routes, after the two grids.
  static constexpr uint32_t kLateTiles = ops::HybridText::kForeseenRows * LATENT_ROUTES;
  // Every table a layer's passes read, which an idle release gives back.
  [[nodiscard]] std::vector<metal::MetalBuffer> allTables() const {
    std::vector<metal::MetalBuffer> all;
    for (const auto *tables : {&slotTables, &presentTables, &lateTables, &lateTiles})
      all.insert(all.end(), tables->begin(), tables->end());
    return all;
  }
  // The split passes find no expert to run.
  void emptyPassTables() {
    for (const auto *tables : {&presentTables, &lateTables})
      for (const auto &table : *tables) std::fill_n(static_cast<uint32_t *>(table.contents()), LATENT_EXPERTS, kInvalidSlot);
    for (const auto &tiles : lateTiles) std::fill_n(static_cast<uint32_t *>(tiles.contents()), 8, 0u);
  }

  // Prepared by load() and launched on `then` once the next GPU buffer is committed.
  AheadState pendingAhead;
  AheadState activeAhead;

  mutable std::mutex statsMutex;
  ExpertStoreStats published;
  ExpertStoreStats::Use uses[2];
  // The log's line of expert reads, at most one a minute: the counters as the
  // last one saw them, and the time loads stood waiting for the disk since.
  ExpertStoreStats::Use reported[2];
  double waitedSeconds[2] = {};
  AwakeClock::time_point reportedAt = AwakeClock::now();
  void reportReadsLocked() {
    const auto now = AwakeClock::now();
    const double seconds = std::chrono::duration<double>(now - reportedAt).count();
    if (seconds < 60.0) return;
    for (size_t use = 0; use < 2; ++use) {
      const uint64_t routed = uses[use].routed - reported[use].routed;
      if (!routed) continue;
      std::fprintf(stderr, "Experts: %s · %.0f s · loads %llu · routed %llu · read %llu · %.1f %% from memory · %.2f GiB · waited %.2f s\n",
                   use ? "decode" : "prefill", seconds, static_cast<unsigned long long>(uses[use].loads - reported[use].loads),
                   static_cast<unsigned long long>(routed),
                   static_cast<unsigned long long>(uses[use].read - reported[use].read),
                   100.0 * double(routed - (uses[use].read - reported[use].read)) / double(routed),
                   double(uses[use].readBytes - reported[use].readBytes) / double(1ull << 30), waitedSeconds[use]);
      reported[use] = uses[use];
      waitedSeconds[use] = 0;
    }
    reportedAt = now;
  }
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
       uint32_t aheadMinDistinct, bool fileCache, std::vector<LayerLayout> layerLayouts, std::vector<Pool> slotPools,
       std::vector<uint32_t> layerPools)
      : backend(b), sourcesOwner(std::move(owner)), readers(std::move(ssdReaders)),
        checkSources(std::move(sourceCheck)), layers(std::move(plannedLayers)), layouts(std::move(layerLayouts)),
        numLayers(static_cast<uint32_t>(layers.size())), prefillLayers(prefillLayerCount),
        prefillAheadMinRows(aheadMinRows), prefillAheadMinDistinct(aheadMinDistinct), pools(std::move(slotPools)),
        poolOf(std::move(layerPools)) {
    resetPredictions();
    slotViews.reserve(numLayers);
    for (uint32_t l = 0; l < numLayers; ++l) {
      auto view = [&](const MatrixLayout &m) {
        ops::LatentMatrixSlot slot{m.format == GGUF_FMT_MXFP4 ? "" : std::string("_") + kQuantFormats[m.format].name,
                                   m.at};
        slot.at.stride = static_cast<uint32_t>(pool(l).stride);
        return slot;
      };
      slotViews.push_back({view(layouts[l].w1), view(layouts[l].w2)});
    }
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
    for (uint32_t l = 0; l < numLayers; ++l)
      for (auto *tables : {&presentTables, &lateTables}) {
        tables->push_back(backend.allocateBuffer(LATENT_EXPERTS * sizeof(uint32_t), metal::BufferStorage::Shared,
                                                 "latent expert pass"));
        std::fill_n(static_cast<uint32_t *>(tables->back().contents()), LATENT_EXPERTS, kInvalidSlot);
      }
    for (uint32_t l = 0; l < numLayers; ++l)
      lateTiles.push_back(backend.allocateBuffer(uint64_t{2u + kLateTiles} * 16u, metal::BufferStorage::Shared, "latent late tiles"));
    chunks.resize(pools.back().firstChunk + pools.back().plan.slotsPerChunk.size());
    for (Pool &p : pools) {
      for (uint32_t c = 0; c < p.plan.floorChunks; ++c)
        chunks[p.firstChunk + c] = backend.allocateBuffer(uint64_t{p.plan.slotsPerChunk[c]} * p.stride,
                                                          metal::BufferStorage::Shared, "latent expert floor");
      p.liveChunkCount = p.plan.floorChunks;
    }
    rebuildLiveChunksLocked();
    publishStatsLocked();
  }

  ~Impl() {
    const std::lock_guard lock(mutex);
    dropSplitLocked();
    stopAheadLocked();
    pendingAhead = {};
  }

  std::pair<uint32_t, uint32_t> locateSlotLocked(const Pool &p, uint32_t slot) const noexcept {
    // Binary search over <= 64 chunks.
    const auto &first = p.plan.firstSlot;
    auto it = std::upper_bound(first.begin(), first.begin() + p.liveChunkCount + 1, slot);
    const uint32_t chunk = static_cast<uint32_t>((it - first.begin()) - 1);
    return {p.firstChunk + chunk, slot - first[chunk]};
  }

  uint8_t *slotPointerLocked(const Pool &p, uint32_t slot) const noexcept {
    const auto [c, local] = locateSlotLocked(p, slot);
    return static_cast<uint8_t *>(chunks[c].contents()) + uint64_t{local} * p.stride;
  }

  uint32_t encodedSlotLocked(const Pool &p, uint32_t slot) const noexcept {
    const auto [c, local] = locateSlotLocked(p, slot);
    return encodeSlot(c, local);
  }

  void writeSlotTableLocked(uint32_t layer, uint32_t expert, uint32_t encoded) noexcept {
    static_cast<uint32_t *>(slotTables[layer].contents())[expert] = encoded;
  }

  void rebuildLiveChunksLocked() {
    auto list = std::make_shared<std::vector<metal::MetalBuffer>>();
    list->reserve(chunks.size());
    for (const Pool &p : pools)
      for (uint32_t c = 0; c < p.liveChunkCount; ++c) list->push_back(chunks[p.firstChunk + c]);
    liveChunkList = std::move(list);
  }

  void setOwnerLocked(uint32_t slot, uint32_t layer, uint32_t expert) noexcept {
    SlotOwner &owner = pool(layer).owners[slot];
    if (!owner.valid()) residentCountAtomic.store(++residentCount, std::memory_order_relaxed);
    owner = {layer, expert};
  }

  void clearOwnerOnlyLocked(Pool &p, uint32_t slot) noexcept {
    if (p.owners[slot].valid()) {
      p.owners[slot] = {};
      residentCountAtomic.store(--residentCount, std::memory_order_relaxed);
    }
  }

  void clearOwnerLocked(Pool &p, uint32_t slot) noexcept {
    if (p.owners[slot].valid()) {
      writeSlotTableLocked(p.owners[slot].layer, p.owners[slot].expert, kInvalidSlot);
      clearOwnerOnlyLocked(p, slot);
    }
  }

  // Gives back a slot claimed for a read that never published it.
  void abandonLocked(const PendingRead &it) {
    Pool &p = pool(it.layer);
    if (p.owners[it.slot].layer == it.layer && p.owners[it.slot].expert == it.expert) clearOwnerOnlyLocked(p, it.slot);
    p.recycler.free(it.slot);
  }

  // A fully prefetched layer may perform zero demand reads. Validate either
  // source of new slots before publishing any addresses to the GPU.
  void validateBatchLocked(const std::vector<PendingRead> &items, std::exception_ptr err = {}) {
    try {
      if (err) std::rethrow_exception(err);
      if (checkSources) checkSources();
    } catch (...) {
      for (const auto &it : items) {
        clearOwnerOnlyLocked(pool(it.layer), it.slot);
        pool(it.layer).recycler.free(it.slot);
      }
      failed = true;
      try {
        throw;
      } catch (const std::exception &ex) {
        failure = ex.what();
      } catch (...) {
        failure = "unknown SSD expert read failure";
      }
      // The failed command's later passes still reach the GPU: they find no
      // expert to run rather than the last pass's.
      emptyPassTables();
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
        writeSlotTableLocked(it.layer, it.expert, encodedSlotLocked(pool(it.layer), it.slot));
        ++completed;
      } else {
        abandonLocked(it);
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
    s.capBytes = s.floorBytes = tables;
    s.experts = uint64_t{numLayers} * LATENT_EXPERTS;
    for (const Pool &p : pools) {
      s.capBytes += uint64_t{p.plan.capSlots} * p.stride;
      s.floorBytes += uint64_t{p.plan.floorSlots} * p.stride;
      s.capChunks += p.plan.slotsPerChunk.size();
      s.slotBytes.push_back(p.stride);
    }
    s.chargedBytes = s.capBytes;
    s.shrinks = shrinks;
    s.regrows = regrows;
    s.failure = failure;
    if (!released) {
      for (const Pool &p : pools) {
        s.chunks += p.liveChunkCount;
        s.arenaBytes += uint64_t{p.liveSlots()} * p.stride;
        s.slots += p.liveSlots();
      }
      s.liveBytes = tables + s.arenaBytes;
      s.resident = residentCount;
      if (const Pool &p = pools.front(); !failed && pools.size() == 1) {
        for (uint32_t c = p.liveChunkCount; c > p.plan.floorChunks; --c)
          s.releaseUnits.push_back(uint64_t{p.plan.slotsPerChunk[c - 1]} * p.stride);
        if (p.liveChunkCount < p.plan.slotsPerChunk.size())
          s.growUnitBytes = uint64_t{p.plan.slotsPerChunk[p.liveChunkCount]} * p.stride;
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
    // In a store of several pools at most two layers of one are in flight.
    Pool &p = pool(layer);
    const bool shared = pools.size() == 1;
    const uint32_t flying = shared ? 3u : 2u, sharing = shared ? prefillLayers : p.layers;
    const uint32_t reserve = flying * LATENT_EXPERTS;
    const uint32_t slots = p.liveSlots();
    if (sharing <= flying || layer >= prefillLayers || slots <= reserve) return;
    const uint32_t limit = layer == 0 ? LATENT_EXPERTS : (slots - reserve) / (sharing - flying);
    std::array<uint32_t, LATENT_EXPERTS> ids;
    uint32_t n = 0;
    for (uint32_t e = 0; e < LATENT_EXPERTS; ++e)
      if (counts[e]) ids[n++] = e;
    if (n > limit)
      std::nth_element(ids.begin(), ids.begin() + limit, ids.begin() + n,
                       [&](uint32_t a, uint32_t b) { return counts[a] > counts[b]; });
    for (uint32_t i = 0; i < std::min(n, limit); ++i)
      if (const auto slot = p.recycler.find(expertKey(layer, ids[i]))) p.recycler.keepScan(*slot);
    scanned = true;
  }

  // Decode visits early layers first. Reorder only scan entries so late
  // layers give up their slots first, without changing decode frequency.
  void finishScanLocked() {
    for (uint32_t layer = prefillLayers; layer-- > 0;) {
      const auto &mask = previousRoutes[layer];
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        if (!(mask[e >> 6] & (uint64_t{1} << (e & 63u)))) continue;
        if (const auto slot = pool(layer).recycler.find(expertKey(layer, e))) pool(layer).recycler.keepScan(*slot);
      }
    }
    scanned = false;
  }

  // A decode step's foreseen reads that ended by the time their layer loads
  // are its own; those no reader took yet are left out, and read on demand
  // if the layer routes them after all.
  void takeForeseenLocked(ExpertMask &mask) {
    auto batch = std::move(activeAhead.batch);
    const auto items = std::move(activeAhead.items);
    activeAhead = {};
    readers->stop(*batch);
    const size_t taken = batch->taken();
    std::vector<PendingRead> read, left;
    for (size_t i = 0; i < items.size(); ++i) {
      bool whole = true;
      for (size_t part = i * kPartsPerExpert; whole && part < (i + 1) * kPartsPerExpert; ++part)
        whole = part < taken && batch->ended(part) && !batch->failed(part);
      (whole ? read : left).push_back(items[i]);
    }
    for (const auto &it : left) abandonLocked(it);
    if (!read.empty()) validateBatchLocked(read);
    for (const auto &it : read) {
      writeSlotTableLocked(it.layer, it.expert, encodedSlotLocked(pool(it.layer), it.slot));
      mask[it.expert >> 6] |= uint64_t{1} << (it.expert & 63u);
    }
    const uint64_t moved = aheadReadBytes[1].exchange(0, std::memory_order_relaxed);
    const std::lock_guard sl(statsMutex);
    uses[1].readAhead += read.size();
    uses[1].readBytes += moved;
  }

  // Plans the reads of the experts the next layer is expected to route.
  void foreseeLocked(uint32_t nextLayer, uint32_t rows, const uint32_t *routes, uint64_t thisLoad) {
    Pool &there = pool(nextLayer);
    std::vector<PendingRead> plan;
    ExpertMask seen{};
    for (uint32_t j = 0; j < served; ++j)
      for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t e = routes[r * served + j];
        if (e >= LATENT_EXPERTS || seen[e >> 6] & (uint64_t{1} << (e & 63u))) continue;
        seen[e >> 6] |= uint64_t{1} << (e & 63u);
        if (const auto slot = there.recycler.find(expertKey(nextLayer, e))) there.recycler.touch(*slot, thisLoad, true);
        else plan.push_back({nextLayer, e, 0u});
      }
    for (auto &it : plan) {
      it.slot = there.recycler.claim(expertKey(nextLayer, it.expert), thisLoad, true);
      clearOwnerLocked(there, it.slot);
      setOwnerLocked(it.slot, nextLayer, it.expert);
    }
    if (plan.empty()) return;
    pendingAhead.layer = nextLayer;
    pendingAhead.items = std::move(plan);
    pendingAhead.usePrefill = false;
  }

  // A split load whose second step never ran: its command failed.
  void dropSplitLocked() {
    if (!split.batch) return;
    readers->stop(*split.batch);
    for (const auto &it : split.items) abandonLocked(it);
    split = {};
  }

  // The second step of a split load: the late experts are read, and in the
  // table of the pass that follows.
  void finishSplit(uint32_t layer, uint32_t rows, const metal::MetalBuffer &routesBuf,
                   const metal::MetalBuffer &tileDescsBuf) {
    const std::lock_guard lock(mutex);
    if (failed) throw std::runtime_error("latent expert store failed: " + failure);
    auto *table = static_cast<uint32_t *>(lateTables[layer].contents());
    auto *tiles = static_cast<uint32_t *>(lateTiles[layer].contents());
    std::fill_n(table, LATENT_EXPERTS, kInvalidSlot);
    std::fill_n(tiles, 8, 0u);
    if (!split.batch || split.layer != layer) return;
    const auto batch = std::move(split.batch);
    const auto items = std::move(split.items);
    const uint64_t moved = (readers->finish(*batch), split.bytes->load(std::memory_order_relaxed));
    split = {};
    validateBatchLocked(items, batch->failure());
    Pool &here = pool(layer);
    for (const auto &it : items) {
      const uint32_t encoded = encodedSlotLocked(here, it.slot);
      writeSlotTableLocked(layer, it.expert, encoded);
      table[it.expert] = encoded;
    }
    uint32_t count = 0;
    auto add = [&](uint32_t expert, uint32_t start, uint32_t n) {
      if (expert >= LATENT_EXPERTS || table[expert] == kInvalidSlot || count == kLateTiles) return;
      const uint32_t tile[4] = {expert, start, n, 0u};
      std::copy_n(tile, 4, tiles + (2u + count++) * 4u);
    };
    if (rows == 1) {
      const auto *routes = static_cast<const uint32_t *>(routesBuf.contents());
      for (uint32_t i = 0; i < served; ++i)add(routes[i], i, 1u);
    } else {
      const auto *all = static_cast<const uint32_t *>(tileDescsBuf.contents());
      for (uint32_t t = 0; t < all[1]; ++t) add(all[(2u + t) * 4u], all[(2u + t) * 4u + 1u], all[(2u + t) * 4u + 2u]);
    }
    const uint32_t expandColumns = slotViews[layer].expand.suffix.empty() ? 16u : 32u;
    const uint32_t grids[8] = {LATENT_HIDDEN / expandColumns, count, 1u, count, LATENT_WIDTH / 16u, count, 1u, count};
    std::copy_n(grids, 8, tiles);
    totalReadBytes.fetch_add(moved, std::memory_order_relaxed);
    const std::lock_guard sl(statsMutex);
    uses[1].readBytes += moved;
  }

  void load(uint32_t layer, uint32_t rows, bool isPrefill, const metal::MetalBuffer &routesBuf,
            const metal::MetalBuffer &tileDescsBuf, bool groupContinue = false, uint32_t groupRows = 0,
            const metal::MetalBuffer &nextRoutesBuf = {}, bool splits = false) {
    const std::lock_guard lock(mutex);
    dropSplitLocked();
    if (failed) throw std::runtime_error("latent expert store failed: " + failure);
    if (released) throw std::logic_error("latent expert load while store is released");

    const size_t useIdx = isPrefill ? 0 : 1;
    // Drop any stale pending ahead that was never started.
    for (const auto &it : pendingAhead.items) abandonLocked(it);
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
      if (activeAhead.batch && !activeAhead.usePrefill && !isPrefill && activeAhead.layer == layer)
        takeForeseenLocked(prefetchedMask);
      else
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
      for (uint32_t i = 0; i < served; ++i){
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
    Pool &here = pool(layer);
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
        if (const auto slot = here.recycler.find(key)) {
          here.recycler.touch(*slot, thisLoad, scan);
          writeSlotTableLocked(layer, e, encodedSlotLocked(here, *slot));
          if (prefetchedMask[word] & (uint64_t{1} << bit)) ++prefetchedHits;
        } else {
          missingExperts.push_back(e);
        }
      }
    }

    // Protect in-flight layer+1 read-ahead slots (and earlier chunks' resident
    // slots of this layer) before Pass 2 claims any slot for a rare miss.
    if (groupContinue && !missingExperts.empty()) {
      const uint32_t liveSlots = here.liveSlots();
      // The read-ahead takes this layer's room only where the two share slots.
      const bool shared = preserveAhead && poolOf[layer + 1u] == poolOf[layer];
      if (preserveAhead) {
        if (!shared || liveSlots >= distinctCount + activeAhead.items.size()) {
          for (const auto &it : activeAhead.items) pool(it.layer).recycler.touch(it.slot, thisLoad, true);
        } else {
          retireAheadBatchLocked(false);
          preserveAhead = false;
        }
      }
      const uint32_t aheadCount = shared && preserveAhead ? static_cast<uint32_t>(activeAhead.items.size()) : 0u;
      if (liveSlots >= LATENT_EXPERTS + aheadCount) {
        const auto &prevMask = previousRoutes[layer];
        for (uint32_t word = 0; word < prevMask.size(); ++word) {
          uint64_t bits = prevMask[word] & ~needed[word];
          while (bits) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
            bits &= (bits - 1);
            const uint32_t e = word * 64u + bit;
            if (const auto slot = here.recycler.find(expertKey(layer, e))) here.recycler.touch(*slot, thisLoad, true);
          }
        }
      }
    }

    // Pass 2: claim slots for missing experts and read in parallel on SsdReaders.
    auto &reads = scratchReads;
    reads.clear();
    for (uint32_t e : missingExperts) {
      const uint64_t key = expertKey(layer, e);
      const uint32_t slot = here.recycler.claim(key, thisLoad, scan);
      clearOwnerLocked(here, slot);
      setOwnerLocked(slot, layer, e);
      reads.push_back({layer, e, slot});
    }

    if (splits) {
      auto *present = static_cast<uint32_t *>(presentTables[layer].contents());
      std::fill_n(present, LATENT_EXPERTS, kInvalidSlot);
      const auto *slots = static_cast<const uint32_t *>(slotTables[layer].contents());
      for (uint32_t word = 0; word < needed.size(); ++word)
        for (uint64_t bits = needed[word]; bits; bits &= bits - 1) {
          const uint32_t e = word * 64u + static_cast<uint32_t>(__builtin_ctzll(bits));
          present[e] = slots[e];
        }
      // An expert to read has its slot's table entry only once it is read.
      for (const PendingRead &it : reads) present[it.expert] = kInvalidSlot;
      if (!reads.empty()) {
        struct Target final {
          const PlannedSource *source;
          uint8_t *slot;
        };
        std::vector<Target> targets;
        targets.reserve(reads.size());
        for (const PendingRead &it : reads)
          targets.push_back({&layers[layer][it.expert], slotPointerLocked(here, it.slot)});
        split.layer = layer;
        split.items = reads;
        split.bytes = std::make_shared<std::atomic<uint64_t>>(0);
        split.batch = readers->start(
            reads.size() * kPartsPerExpert,
            [targets = std::move(targets), layout = layouts[layer], bytes = split.bytes](size_t i) {
              const Target &t = targets[i / kPartsPerExpert];
              bytes->fetch_add(readGgufPartIntoSlot(*t.source, layout, static_cast<uint32_t>(i % kPartsPerExpert), t.slot,
                                                    false),
                               std::memory_order_relaxed);
            },
            readers->readers());
      }
    } else if (!reads.empty()) {
      std::atomic<uint64_t> batchBytes{0};
      const bool useCache = !isPrefill && cachedSpans && cachedSpans->cached();
      // Small decode batches need parallelism within each expert. Prefill
      // already uses all readers with one task per expert.
      const bool splitGguf = layers[layer][0].isGguf && !isPrefill;
      const size_t tasksPerExpert = splitGguf ? kPartsPerExpert : 1u;
      const auto waitedFrom = AwakeClock::now();
      auto batch = readers->runBatch(reads.size() * tasksPerExpert,
                                     [this, &reads, &batchBytes, useCache, splitGguf](size_t taskIdx) {
                                       if (splitGguf) {
                                         const PendingRead &req = reads[taskIdx / kPartsPerExpert];
                                         uint8_t *dst = slotPointerLocked(pool(req.layer), req.slot);
                                         batchBytes.fetch_add(
                                             readGgufPartIntoSlot(layers[req.layer][req.expert], layouts[req.layer],
                                                                  static_cast<uint32_t>(taskIdx % kPartsPerExpert), dst, useCache),
                                             std::memory_order_relaxed);
                                       } else {
                                         const PendingRead &req = reads[taskIdx];
                                         uint8_t *dst = slotPointerLocked(pool(req.layer), req.slot);
                                         batchBytes.fetch_add(
                                             readExpertIntoSlot(layers[req.layer][req.expert], layouts[req.layer], dst, useCache),
                                             std::memory_order_relaxed);
                                       }
                                     });
      const uint64_t moved = batchBytes.load(std::memory_order_relaxed);
      {
        const std::lock_guard sl(statsMutex);
        uses[useIdx].readBytes += moved;
        waitedSeconds[useIdx] += std::chrono::duration<double>(AwakeClock::now() - waitedFrom).count();
      }
      totalReadBytes.fetch_add(moved, std::memory_order_relaxed);

      validateBatchLocked(reads, batch->failure());
      for (const PendingRead &req : reads) {
        writeSlotTableLocked(req.layer, req.expert, encodedSlotLocked(pool(req.layer), req.slot));
      }
    }

    {
      const std::lock_guard sl(statsMutex);
      uses[useIdx].loads += 1;
      uses[useIdx].routed += distinctCount;
      uses[useIdx].read += reads.size() + prefetchedHits;
      uses[useIdx].prefetched += prefetchedHits;
      reportReadsLocked();
    }

    if (large) {
      if (groupContinue) {
        for (size_t word = 0; word < needed.size(); ++word) previousRoutes[layer][word] |= needed[word];
      } else {
        previousRoutes[layer] = needed;
        if (rows > 1) retainScanLocked(layer, counts);
      }
    }

    if (!isPrefill && nextRoutesBuf && layer + 1u < prefillLayers)
      foreseeLocked(layer + 1u, rows, static_cast<const uint32_t *>(nextRoutesBuf.contents()), thisLoad);

    // Plan next-layer background prefetch during long diverse prefill chunks when enough unpinned slots exist.
    const uint32_t nextLayer = layer + 1u;
    const bool ahead =
        !groupContinue && large && distinctCount >= prefillAheadMinDistinct && nextLayer < prefillLayers;
    // This layer's slots are out of reach only where the next one shares them.
    const uint32_t taken = ahead && poolOf[nextLayer] == poolOf[layer] ? distinctCount : 0u;
    const uint32_t liveSlots = ahead ? pool(nextLayer).liveSlots() : 0u;
    if (ahead && liveSlots >= taken + LATENT_EXPERTS) {
      Pool &there = pool(nextLayer);
      std::vector<uint32_t> nextMissing;
      nextMissing.reserve(LATENT_EXPERTS);
      uint32_t nextResident = 0;
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        if (!(previousRoutes[nextLayer][e >> 6] & (uint64_t{1} << (e & 63u)))) continue;
        if (const auto slot = there.recycler.find(expertKey(nextLayer, e))) {
          there.recycler.touch(*slot, thisLoad, true);
          ++nextResident;
        } else {
          nextMissing.push_back(e);
        }
      }
      // A layer-major group's later chunks may route any expert of this layer.
      const uint32_t reserveCurrent = taken && groupRows > rows ? LATENT_EXPERTS : taken;
      const uint32_t room =
          liveSlots > reserveCurrent + nextResident ? liveSlots - reserveCurrent - nextResident : 0u;
      const size_t planCount = std::min<size_t>(nextMissing.size(), room);
      std::vector<PendingRead> nextReads;
      nextReads.reserve(planCount);
      for (size_t i = 0; i < planCount; ++i) {
        const uint32_t e = nextMissing[i];
        const uint32_t slot = there.recycler.claim(expertKey(nextLayer, e), thisLoad, true);
        clearOwnerLocked(there, slot);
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
    struct Target final {
      const PlannedSource *source;
      const LayerLayout *layout;
      uint8_t *slot;
    };
    std::vector<Target> targets;
    targets.reserve(count);
    for (const PendingRead &req : activeAhead.items)
      targets.push_back({&layers[req.layer][req.expert], &layouts[req.layer],
                         slotPointerLocked(pool(req.layer), req.slot)});
    if (!activeAhead.usePrefill) {
      activeAhead.batch = readers->start(
          count * kPartsPerExpert,
          [this, targets = std::move(targets)](size_t idx) {
            const Target &t = targets[idx / kPartsPerExpert];
            const uint64_t bytes = readGgufPartIntoSlot(*t.source, *t.layout, static_cast<uint32_t>(idx % kPartsPerExpert),
                                                        t.slot, false);
            totalReadBytes.fetch_add(bytes, std::memory_order_relaxed);
            aheadReadBytes[1].fetch_add(bytes, std::memory_order_relaxed);
          },
          readers->readers());
      return;
    }
    activeAhead.batch = readers->start(
        count,
        [this, targets = std::move(targets), useIdx](size_t idx) {
          const uint64_t bytes = readExpertIntoSlot(*targets[idx].source, *targets[idx].layout, targets[idx].slot);
          totalReadBytes.fetch_add(bytes, std::memory_order_relaxed);
          aheadReadBytes[useIdx].fetch_add(bytes, std::memory_order_relaxed);
        },
        readers->readers());
  }

  uint64_t shrinkToLocked(uint32_t targetChunks) {
    if (pools.size() != 1) return 0;
    Pool &p = pools.front();
    if (backend.commandInFlight()) return 0;
    stopAheadLocked();
    if (released || failed || targetChunks >= p.liveChunkCount || targetChunks < p.plan.floorChunks) return 0;
    const uint32_t newSlots = p.plan.firstSlot[targetChunks];
    const uint32_t oldSlots = p.liveSlots();
    p.recycler.compact(
        newSlots,
        [this, &p](uint32_t slot) { clearOwnerLocked(p, slot); },
        [this, &p](uint32_t from, uint32_t to) {
          std::memcpy(slotPointerLocked(p, to), slotPointerLocked(p, from), p.stride);
          const SlotOwner o = p.owners[from];
          p.owners[from] = {};
          p.owners[to] = o;
          if (o.valid()) writeSlotTableLocked(o.layer, o.expert, encodedSlotLocked(p, to));
        });
    p.owners.resize(newSlots);
    for (uint32_t c = targetChunks; c < p.liveChunkCount; ++c) chunks[c] = {};
    const uint32_t dropped = p.liveChunkCount - targetChunks;
    p.liveChunkCount = targetChunks;
    shrinks += dropped;
    rebuildLiveChunksLocked();
    publishStatsLocked();
    return uint64_t{oldSlots - newSlots} * p.stride;
  }

  metal::AllocationResult growOneLocked(const metal::AllocationAdmission &admit) {
    if (pools.size() != 1) return {};
    Pool &p = pools.front();
    if (backend.commandInFlight()) return {};
    stopAheadLocked();
    if (released || failed || p.liveChunkCount >= p.plan.slotsPerChunk.size()) return {};
    const uint32_t nextChunk = p.liveChunkCount;
    const uint64_t chunkBytes = uint64_t{p.plan.slotsPerChunk[nextChunk]} * p.stride;
    metal::MetalBuffer buf;
    const auto res = admit(chunkBytes, [&] {
      buf = backend.allocateBuffer(chunkBytes, metal::BufferStorage::Shared, "latent expert elastic");
    });
    if (!res) return res;
    chunks[nextChunk] = std::move(buf);
    p.liveChunkCount = nextChunk + 1;
    const uint32_t newSlots = p.liveSlots();
    p.recycler.resize(newSlots);
    p.owners.resize(newSlots);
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

bool latentGridFormat(uint32_t format) noexcept {
  return format == GGUF_FMT_IQ2XXS || format == GGUF_FMT_IQ2XS || format == GGUF_FMT_IQ2S ||
         format == GGUF_FMT_IQ3XXS || format == GGUF_FMT_IQ1S || format == GGUF_FMT_IQ1M;
}

std::array<uint32_t, 2> latentPlaneBytes(uint32_t format) noexcept {
  if (format == GGUF_FMT_IQ3XXS) return {8u, 4u};
  return {kQuantFormats[format].plane0_bytes, kQuantFormats[format].plane1_bytes};
}

uint64_t latentExpertMatrixBytes(uint32_t format) noexcept {
  return kExpertWeights / kQuantFormats[format].block_elements * kQuantFormats[format].block_bytes;
}

void unpackLatentBlocks(uint32_t format, const uint8_t *src, uint8_t *slot, const LatentSlotParams &at,
                        uint64_t first, uint64_t count) noexcept {
  if (format == GGUF_FMT_MXFP4) {
    unpackGgmlMxfp4Matrix(src, slot + at.plane0 + first * 16u, slot + at.meta + first, count);
    return;
  }
  // A block of 256 weights: IQ1_M's plane0 and plane1 then its scales, and
  // the others' half d first. IQ2_XXS, IQ2_XS and IQ3_XXS hold each group's
  // plane0 whole (metal/abi/QuantFormat.h); IQ2_S stores its low indices,
  // signs, high indices and scales one after the other, interleaved here.
  const QuantFormat &f = kQuantFormats[format];
  const auto [plane0Bytes, plane1Bytes] = latentPlaneBytes(format);
  const uint64_t n0 = 8u * plane0Bytes, n1 = 8u * plane1Bytes, nm = f.meta_bytes;
  const uint64_t meta = format == GGUF_FMT_IQ1M ? n0 + n1 : 0u, planes = format == GGUF_FMT_IQ1M ? 0u : nm;
  uint8_t *p0 = slot + at.plane0 + first * n0, *p1 = slot + at.plane1 + first * n1, *m = slot + at.meta + first * nm;
  for (uint64_t b = 0; b < count; ++b, src += f.block_bytes, p0 += n0, p1 += n1, m += nm) {
    if (format == GGUF_FMT_IQ2S) {
      for (uint32_t g = 0; g < 8u; ++g) {
        std::memcpy(p0 + 8u * g, src + 2u + 4u * g, 4);
        std::memcpy(p0 + 8u * g + 4u, src + 34u + 4u * g, 4);
        p1[2u * g] = src[66u + g];
        p1[2u * g + 1u] = src[74u + g];
      }
      std::memcpy(m, src, nm);
      continue;
    }
    std::memcpy(p0, src + planes, n0);
    if (n1) std::memcpy(p1, src + planes + n0, n1);
    std::memcpy(m, src + meta, nm);
  }
}

uint64_t LatentExpertStore::minimumBytes(uint32_t numLayers) noexcept {
  return slotTableBytesFor(numLayers) + uint64_t{LATENT_EXPERTS} * LATENT_EXPERT_SLOT_STRIDE;
}

uint64_t LatentExpertStore::totalBytes(uint32_t numLayers) noexcept {
  return slotTableBytesFor(numLayers) + uint64_t{numLayers} * LATENT_EXPERTS * LATENT_EXPERT_SLOT_STRIDE;
}

LatentExpertStore::Range LatentExpertStore::rangeOf(std::span<const std::array<uint32_t, 2>> formats) {
  std::vector<LayerLayout> layouts;
  bool plain = true;
  for (const auto &[w1, w2] : formats) {
    layouts.push_back(layerLayout(w1, w2));
    plain = plain && w1 == GGUF_FMT_MXFP4 && w2 == GGUF_FMT_MXFP4;
  }
  std::vector<uint32_t> classOf;
  const uint64_t padding = plain ? kHostPageBytes : 0u;
  Range range{slotTableBytesFor(static_cast<uint32_t>(layouts.size())), 0};
  range.whole = range.minimum;
  for (const SlotClass &c : slotClasses(layouts, padding, kSharedClass, classOf))
    range.minimum += LATENT_EXPERTS * c.stride;
  for (const SlotClass &c : slotClasses(layouts, padding, kOwnClass, classOf))
    range.whole += uint64_t{c.layers} * LATENT_EXPERTS * c.stride;
  return range;
}

LatentExpertStore::LatentExpertStore(metal::MetalBackend &backend,
                                     std::vector<std::vector<LatentExpertSource>> layers,
                                     std::shared_ptr<const void> sourcesOwner, LatentExpertStoreOptions options) {
  if (layers.empty()) throw std::invalid_argument("latent expert store requires at least one layer");
  std::vector<std::vector<PlannedSource>> planned;
  std::vector<LayerLayout> layouts;
  planned.reserve(layers.size());
  // Safetensors slices land in their slot directly, a page around them.
  bool direct = false;
  for (const auto &layer : layers) {
    if (layer.size() != LATENT_EXPERTS)
      throw std::invalid_argument("each latent expert layer must have LATENT_EXPERTS experts");
    layouts.push_back(layerLayout(layer[0].w1Format, layer[0].w2Format));
    std::vector<PlannedSource> row;
    row.reserve(LATENT_EXPERTS);
    for (const auto &src : layer) {
      if (src.w1Format != layer[0].w1Format || src.w2Format != layer[0].w2Format)
        throw std::invalid_argument("the experts of a layer must share their formats");
      row.push_back(planSource(src, layouts.back()));
      direct = direct || !row.back().isGguf;
    }
    planned.push_back(std::move(row));
  }
  auto readers = options.readers ? std::move(options.readers) : std::make_shared<SsdReaders>(kSsdReaders);
  const uint32_t prefillLayers = options.prefillLayers ? std::min<uint32_t>(options.prefillLayers, planned.size())
                                                       : static_cast<uint32_t>(planned.size());
  const uint32_t aheadMinRows = options.prefillAheadMinRows ? options.prefillAheadMinRows : 1024u;
  const uint32_t aheadMinDistinct = options.prefillAheadMinDistinct ? options.prefillAheadMinDistinct : 416u;
  std::vector<uint32_t> poolOf;
  const bool plain = std::ranges::all_of(layouts, [](const LayerLayout &l) {
    return l.w1.format == GGUF_FMT_MXFP4 && l.w2.format == GGUF_FMT_MXFP4;
  });
  const uint64_t maxBuffer = backend.capabilities().maxBufferLengthBytes;
  const uint64_t padding = direct || plain ? kHostPageBytes : 0u;
  // Where every expert fits, slots of each layer's own size waste nothing;
  // otherwise few classes, at most 7% of a slot wasted, share the memory.
  auto classes = slotClasses(layouts, padding, kOwnClass, poolOf);
  uint64_t everyExpert = slotTableBytesFor(static_cast<uint32_t>(planned.size()));
  for (const auto &c : classes) everyExpert += uint64_t{c.layers} * LATENT_EXPERTS * c.stride;
  if (everyExpert > options.memoryBytes) classes = slotClasses(layouts, padding, kSharedClass, poolOf);
  std::vector<Impl::Pool> pools;
  if (classes.size() == 1) {
    pools.emplace_back(buildChunkPlan(static_cast<uint32_t>(planned.size()), options, classes[0].stride, maxBuffer),
                       classes[0].stride, 0u, classes[0].layers);
  } else {
    const uint64_t tables = slotTableBytesFor(static_cast<uint32_t>(planned.size()));
    const auto slots = shareSlots(classes, options.memoryBytes > tables ? options.memoryBytes - tables : 0u);
    uint32_t firstChunk = 0;
    for (size_t c = 0; c < classes.size(); ++c) {
      LatentExpertStoreOptions share = options;
      share.memoryBytes = share.floorBytes = slotTableBytesFor(classes[c].layers) + slots[c] * classes[c].stride;
      ChunkPlan plan = buildChunkPlan(classes[c].layers, share, classes[c].stride, maxBuffer);
      const uint32_t chunkCount = static_cast<uint32_t>(plan.slotsPerChunk.size());
      pools.emplace_back(std::move(plan), classes[c].stride, firstChunk, classes[c].layers);
      firstChunk += chunkCount;
    }
    if (firstChunk > LATENT_EXPERT_MAX_CHUNKS)
      throw std::invalid_argument("expert cache exceeds LATENT_EXPERT_MAX_CHUNKS");
  }
  impl_ = std::make_shared<Impl>(backend, std::move(planned), std::move(sourcesOwner), std::move(readers),
                                 std::move(options.checkSources), prefillLayers, aheadMinRows, aheadMinDistinct,
                                 options.fileCache, std::move(layouts), std::move(pools), std::move(poolOf));
  impl_->served = options.routes;
}

LatentExpertStore::~LatentExpertStore() = default;

void LatentExpertStore::addLoad(metal::CommandGraph &graph, uint32_t layer, uint32_t rows, bool isPrefill,
                                const metal::MetalBuffer &routes, const metal::MetalBuffer &tileDescs,
                                const std::function<void()> &beside, bool groupContinue, uint32_t groupRows,
                                const metal::MetalBuffer &nextRoutes) const {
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
    writes.reserve(1 + impl_->liveChunkList->size());
    writes.push_back(impl_->slotTables[layer]);
    writes.insert(writes.end(), impl_->liveChunkList->begin(), impl_->liveChunkList->end());
  }
  graph.host(
      [impl = impl_, layer, rows, isPrefill, routes, tileDescs, groupContinue, groupRows, nextRoutes] {
        impl->load(layer, rows, isPrefill, routes, tileDescs, groupContinue, groupRows, nextRoutes);
      },
      std::move(timed), gpu, std::move(then), beside, std::move(writes));
}

bool LatentExpertStore::addSplitLoad(metal::CommandGraph &graph, uint32_t layer, uint32_t rows,
                                     const metal::MetalBuffer &routes, const metal::MetalBuffer &tileDescs,
                                     const metal::MetalBuffer &nextRoutes, const std::function<void()> &mixer,
                                     const std::function<void()> &resident) const {
  if (layer >= impl_->numLayers) throw std::out_of_range("latent expert store layer out of range");
  if (!impl_->layers[layer][0].isGguf) return false;
  auto timed = [impl = impl_](const metal::HostStepTiming &t) {
    const auto ns = [](double s) { return uint64_t(s * 1e9); };
    const std::lock_guard sl(impl->statsMutex);
    impl->stepTimes[1].pickup.add(ns(t.pickupSeconds));
    impl->stepTimes[1].work.add(ns(t.workSeconds));
    impl->stepTimes[1].resume.add(ns(t.resumeSeconds));
  };
  graph.host(
      [impl = impl_, layer, rows, routes, tileDescs, nextRoutes] {
        impl->load(layer, rows, false, routes, tileDescs, false, 0, nextRoutes, true);
      },
      timed, metal::HostStepGpu::Awake, [impl = impl_] { impl->startAhead(); }, mixer,
      {impl_->slotTables[layer], impl_->presentTables[layer]});
  // The reads write slots no expert of `resident` lies in, whose lines the
  // GPU so leaves alone until the step returned: the chunks are not named.
  graph.host([impl = impl_, layer, rows, routes, tileDescs] { impl->finishSplit(layer, rows, routes, tileDescs); }, std::move(timed),
             metal::HostStepGpu::Awake, {}, resident, {impl_->lateTables[layer], impl_->lateTiles[layer]});
  return true;
}

metal::MetalBuffer LatentExpertStore::presentTable(uint32_t layer) const { return impl_->presentTables.at(layer); }
metal::MetalBuffer LatentExpertStore::lateTable(uint32_t layer) const { return impl_->lateTables.at(layer); }
metal::MetalBuffer LatentExpertStore::lateTiles(uint32_t layer) const { return impl_->lateTiles.at(layer); }

metal::MetalBuffer LatentExpertStore::slotTable(uint32_t layer) const {
  if (layer >= impl_->numLayers) throw std::out_of_range("latent expert store layer out of range");
  return impl_->slotTables[layer];
}

const ops::LatentExpertSlots &LatentExpertStore::expertSlots(uint32_t layer) const {
  return impl_->slotViews.at(layer);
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
  impl_->dropSplitLocked();
  impl_->stopAheadLocked();
  impl_->pendingAhead = {};
  if (impl_->released) return;
  for (auto &c : impl_->chunks) c = {};
  impl_->liveChunkList = std::make_shared<std::vector<metal::MetalBuffer>>();
  for (auto &p : impl_->pools) {
    p.liveChunkCount = 0;
    p.recycler.reset();
    for (auto &o : p.owners) o = {};
  }
  impl_->residentCount = 0;
  impl_->residentCountAtomic.store(0, std::memory_order_relaxed);
  for (const auto &table : impl_->allTables()) impl_->backend.releaseMemory(table);
  impl_->released = true;
  impl_->publishStatsLocked();
}

bool LatentExpertStore::restore(const metal::AllocationAdmission &admit) {
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->released) return true;
  const auto tables = impl_->allTables();
  uint64_t tablesBytes = 0, floorArena = 0;
  for (const auto &table : tables) tablesBytes += table.sizeBytes();
  for (const auto &p : impl_->pools) floorArena += uint64_t{p.plan.floorSlots} * p.stride;
  std::vector<metal::MetalBuffer> restored(impl_->chunks.size());
  size_t restoredTables = 0;
  const auto res = admit(tablesBytes + floorArena, [&] {
    try {
      for (; restoredTables < tables.size(); ++restoredTables) impl_->backend.restoreMemory(tables[restoredTables]);
      for (const auto &p : impl_->pools)
        for (uint32_t c = 0; c < p.plan.floorChunks; ++c)
          restored[p.firstChunk + c] = impl_->backend.allocateBuffer(uint64_t{p.plan.slotsPerChunk[c]} * p.stride,
                                                                     metal::BufferStorage::Shared, "latent expert floor");
    } catch (...) {
      while (restoredTables) impl_->backend.releaseMemory(tables[--restoredTables]);
      throw;
    }
  });
  if (!res) throw metal::MetalAllocationError("latent expert floor restore", res.failure);
  impl_->chunks = std::move(restored);
  for (auto &p : impl_->pools) {
    p.liveChunkCount = p.plan.floorChunks;
    p.recycler.resize(p.plan.floorSlots);
    p.recycler.reset();
    p.owners.assign(p.plan.floorSlots, {});
  }
  impl_->residentCount = 0;
  impl_->residentCountAtomic.store(0, std::memory_order_relaxed);
  for (auto &tbl : impl_->slotTables)
    std::fill_n(static_cast<uint32_t *>(tbl.contents()), LATENT_EXPERTS, kInvalidSlot);
  impl_->emptyPassTables();
  impl_->resetPredictions();
  impl_->released = false;
  impl_->rebuildLiveChunksLocked();
  impl_->publishStatsLocked();
  return true;
}

uint64_t LatentExpertStore::releaseAboveFloor() {
  const std::lock_guard lock(impl_->mutex);
  const auto &p = impl_->pools.front();
  if (p.liveChunkCount <= p.plan.floorChunks) return 0;
  return impl_->shrinkToLocked(p.liveChunkCount - 1u);
}

uint64_t LatentExpertStore::releaseToFloor() {
  const std::lock_guard lock(impl_->mutex);
  return impl_->shrinkToLocked(impl_->pools.front().plan.floorChunks);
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
