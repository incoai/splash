#pragma once

#include "engine/Cache.hpp"
#include "engine/KvPageTier.hpp"
#include "engine/KvPool.hpp"
#include "engine/RuntimeResources.hpp"
#include "model/ResidentDecoder.hpp"
#include "model/WeightMemory.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::engine {

// The resident target's pages as the KV tier reaches them: one part, all a
// page holds (model::ResidentDecoder::pageSpans), always in memory.
struct ResidentPages final {
  struct Layout final {
    uint64_t pageBytes = 0;
    [[nodiscard]] static constexpr kv::Components components() noexcept {
      return kv::componentBit(kv::Component::Base);
    }
    bool operator==(const Layout &) const = default;
  };
  explicit ResidentPages(const model::ResidentDecoder &decoder);
  [[nodiscard]] Layout layout() const noexcept { return held; }
  [[nodiscard]] static constexpr kv::PageForm form(uint32_t) noexcept { return kv::PageForm::Full; }
  [[nodiscard]] static std::vector<std::span<std::byte>> indexSpans(uint32_t) { return {}; }

  const model::ResidentDecoder &target;
  Layout held;
};

// A page in its slot: its spans in their order (kv::SlotFormat's version 0).
class ResidentPageFormat final {
public:
  explicit ResidentPageFormat(ResidentPages::Layout layout) noexcept : layout_(layout) {}
  [[nodiscard]] ResidentPages::Layout layout() const noexcept { return layout_; }
  [[nodiscard]] uint64_t payloadBytes(kv::Component) const noexcept { return layout_.pageBytes; }
  // No page holds its index alone (kv::PageForm::Index).
  [[nodiscard]] static kv::SlotRange indexRange() noexcept { return {}; }
  static void scatterIndex(std::span<const std::byte>, std::span<const std::span<std::byte>>) noexcept {}
  [[nodiscard]] std::vector<std::span<const std::byte>>
  transferSpans(const ResidentPages &pages, std::span<const uint32_t> block, kv::Component) const;
  void scatterPage(std::span<const std::byte> payload, const ResidentPages &pages, std::span<const uint32_t> block,
                   kv::Component) const;

private:
  ResidentPages::Layout layout_;
};

// The name of the directory a persistent tier of the resident target keeps
// its files in, as persistentCacheNamespace names the other targets': from
// the pack (model::NemoChonk::packIdentity), whether its trunk was quantized
// as it loaded, the format and sizes of what the copies hold, the experts a
// token takes where they are not the model's own count (0), and the format of
// the keys and values where it is not FP8.
[[nodiscard]] std::string residentCacheNamespace(std::string_view packIdentity, bool quantizedTrunk,
                                                 uint64_t stateBytes, uint64_t pageBytes,
                                                 uint32_t expertsPerToken = 0, model::NemoKv kv = {});

// The resident target's prefix cache: its pages and states in memory and,
// with a quota (RuntimeResourcesConfig::cacheDisk), their copies on the SSD
// tier every target uses, whose reads share `readers` with the target's
// streamed experts. A persistent tier (persistentCache) takes back what the
// last process left as the cache is made. The target outlives it, and gives
// its K/V memory back through it while idle (model::NemoChonk::setKvMemory).
class ResidentCache final {
public:
  ResidentCache(const RuntimeResourcesConfig &config, model::ResidentDecoder &target,
                std::shared_ptr<model::SsdReaders> readers);
  ~ResidentCache();
  ResidentCache(const ResidentCache &) = delete;
  ResidentCache &operator=(const ResidentCache &) = delete;

  [[nodiscard]] Cache &cache() noexcept { return cache_; }
  // The rest of an idle release, a step each control pass while the target's
  // weights stay released: what the SSD cache still had to write goes as its
  // writes land. The host's pass keeps the pool's last extent as its runway
  // (MemoryLedger's takeRights), and this target has no other. True while
  // it waits for a write.
  [[nodiscard]] bool drainReleased();
  // RuntimeResources's calls of these names.
  void beginServing() { persistent_.beginServing(); }
  [[nodiscard]] std::string repliesFile() const { return persistent_.repliesFile(); }
  [[nodiscard]] bool closePersistentCache() { return persistent_.close(cache_); }

private:
  using Tier = BasicKvPageTier<ResidentPages, ResidentPageFormat>;

  // The pool's one extent, which the target's K/V memory follows
  // (ResidentDecoder::releaseExtent). A release takes every page and state
  // out of memory that can go now and starts the SSD cache's writes of the
  // others (drainReleased).
  class KvMemory final : public model::WeightMemory {
  public:
    KvMemory(KvPool &pool, Cache &cache) noexcept : pool_(pool), cache_(cache) {}
    [[nodiscard]] bool released() const noexcept override { return !pool_.allocatedExtents(kv::PageForm::Full); }
    void release() override;
    [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override;

  private:
    KvPool &pool_;
    Cache &cache_;
  };

  model::ResidentDecoder &target_;
  ResidentPages pages_;
  DiskTier disk_;
  PersistentTier persistent_;
  std::unique_ptr<Tier> tier_;
  KvPool pool_;
  Cache cache_;
  KvMemory kvMemory_{pool_, cache_};
};

} // namespace splash::engine
