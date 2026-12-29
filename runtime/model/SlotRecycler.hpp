#pragma once

// ARC (Megiddo and Modha, FAST 2003) over a store's slots; a `chunk` load is a scan, which leaves no ghost.
// Not thread-safe: the store's mutex guards it.

#include "model/SlotIndex.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace splash::model {

class SlotRecycler final {
public:
  explicit SlotRecycler(uint32_t slots);

  [[nodiscard]] std::optional<uint32_t> find(uint64_t key) const noexcept;
  void touch(uint32_t slot, uint64_t load, bool chunk);
  // A load never recycles a slot it touched or claimed.
  [[nodiscard]] bool pinned(uint32_t slot, uint64_t load) const noexcept { return lastLoad_[slot] == load; }
  // The slot for missing key `key`, whose key, if any, the caller evicts.
  // Throws std::runtime_error when every slot is pinned.
  [[nodiscard]] uint32_t claim(uint64_t key, uint64_t load, bool chunk);
  // For a slot a failed load claimed.
  void free(uint32_t slot);
  void reset();
  // Slots past `slots` go with their keys; ghosts stay, at most `slots`.
  void resize(uint32_t slots);
  // As resize(), but keeps the keys that fit, moving them below `slots`
  // (`moved`, from and to). No load may be under way.
  void compact(uint32_t slots, const std::function<void(uint32_t)> &evicted,
               const std::function<void(uint32_t, uint32_t)> &moved);

  // Soft-pins non-scan slots touched within `window` loads before eviction; 0 disables.
  void setPinWindow(uint32_t window) noexcept { pinWindow_ = window; }
  [[nodiscard]] uint32_t pinWindow() const noexcept { return pinWindow_; }
  [[nodiscard]] uint32_t size() const noexcept { return static_cast<uint32_t>(list_.size()); }
  [[nodiscard]] uint32_t freeSlots() const noexcept { return static_cast<uint32_t>(free_.size()); }
  // Claims, but a scan's, of a key given up lately.
  [[nodiscard]] uint64_t ghostHits() const noexcept { return ghostHits_; }
  // |B1| + |B2|.
  [[nodiscard]] uint32_t ghosts() const noexcept { return recentGhosts_.count + frequentGhosts_.count; }

private:
  static constexpr uint8_t kMaxFrequency = 3;
  enum List : uint8_t { Free, Recent, Frequent };
  [[nodiscard]] SlotOrder &slots(List list) noexcept { return list == Recent ? recent_ : frequent_; }
  [[nodiscard]] SlotOrder &ghosts(List list) noexcept { return list == Recent ? recentGhosts_ : frequentGhosts_; }
  void unlink(uint32_t slot);
  void append(uint32_t slot, List list);
  void prepend(uint32_t slot, List list);
  [[nodiscard]] bool softPinned(uint32_t slot, uint64_t load) const noexcept;
  // Clock second-chance over T2; when `load` is absent (compaction), pins do not apply.
  [[nodiscard]] uint32_t selectFrequent(std::optional<uint64_t> load, bool allowSoft);
  // Not one the load uses; skips soft-pinned slots unless `allowSoft` is set.
  [[nodiscard]] uint32_t selectVictim(List list, uint64_t load, bool allowSoft);
  // ARC's REPLACE; `frequentGhost` when a key of B2 claims the slot.
  [[nodiscard]] uint32_t replace(uint64_t load, bool frequentGhost);
  void evict(uint32_t slot, bool ghost);
  void addGhost(uint64_t key, List list);
  void dropGhost(uint32_t ghost);
  void forgetGhosts();
  // Before the arrays shrink: keeps ARC's bounds, |T1| + |B1| and |B1| + |B2|
  // at most `slots`.
  void keepGhosts(uint32_t slots);

  std::vector<uint8_t> list_, scan_, frequency_;
  SlotLinks links_;
  std::vector<uint32_t> free_;
  std::vector<uint64_t> lastLoad_;
  SlotOrder recent_, frequent_;
  SlotIndex<uint64_t> slotOf_, ghostOf_;
  std::vector<uint8_t> ghostList_;
  SlotLinks ghostLinks_;
  std::vector<uint32_t> freeGhosts_;
  SlotOrder recentGhosts_, frequentGhosts_;
  // T1's target size.
  uint64_t target_ = 0;
  uint64_t ghostHits_ = 0;
  uint32_t pinWindow_ = 0;
};

} // namespace splash::model
