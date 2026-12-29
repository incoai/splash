#pragma once

// A store's slots by key and by use. Not thread-safe: the store's mutex guards them.

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace splash::model {

inline constexpr uint32_t kNoSlot = UINT32_MAX;

// Open addressing with linear probing at most half full, deletion by backward shift.
template <typename Key> class SlotIndex final {
public:
  explicit SlotIndex(uint32_t slots = 0) { resize(slots); }
  // The bytes of an index of `slots` slots.
  [[nodiscard]] static constexpr uint64_t bytesFor(uint64_t slots) noexcept {
    return slots * sizeof(Key) + bucketsFor(slots) * sizeof(uint32_t);
  }
  // No slot past `slots` may hold a key.
  void resize(uint32_t slots) {
    const std::vector<uint32_t> held =
        std::exchange(buckets_, std::vector<uint32_t>(bucketsFor(slots), kNoSlot));
    keys_.resize(slots);
    shift_ = 64 - static_cast<uint32_t>(std::countr_zero(buckets_.size()));
    for (const uint32_t slot : held)
      if (slot != kNoSlot) buckets_[bucketOf(keys_[slot])] = slot;
  }
  [[nodiscard]] Key key(uint32_t slot) const noexcept { return keys_[slot]; }
  [[nodiscard]] uint32_t find(Key key) const noexcept { return buckets_[bucketOf(key)]; }
  // Gives `key` to the free `slot` unless another slot holds it; returns the slot that holds it.
  uint32_t insert(Key key, uint32_t slot) noexcept {
    uint32_t &holder = buckets_[bucketOf(key)];
    if (holder != kNoSlot) return holder;
    keys_[slot] = key;
    return holder = slot;
  }
  // `slot` must hold a key.
  void erase(uint32_t slot) noexcept {
    size_t hole = bucketOf(keys_[slot]);
    // A key moves into the hole unless its home lies after the hole: probing from its home would not reach it.
    for (size_t bucket = next(hole); buckets_[bucket] != kNoSlot; bucket = next(bucket)) {
      const size_t home = homeOf(keys_[buckets_[bucket]]), mask = buckets_.size() - 1;
      if (((bucket - home) & mask) < ((bucket - hole) & mask)) continue;
      buckets_[hole] = buckets_[bucket];
      hole = bucket;
    }
    buckets_[hole] = kNoSlot;
  }
  // `by`, which holds no key, takes that of `slot`.
  void replace(uint32_t slot, uint32_t by) noexcept {
    buckets_[bucketOf(keys_[slot])] = by;
    keys_[by] = keys_[slot];
  }
  void clear() noexcept { std::ranges::fill(buckets_, kNoSlot); }

private:
  [[nodiscard]] static constexpr size_t bucketsFor(uint64_t slots) noexcept {
    return std::bit_ceil(std::max<uint64_t>(2 * slots, 2));
  }
  // Fibonacci hashing: the top bits of the product.
  [[nodiscard]] size_t homeOf(Key key) const noexcept {
    return static_cast<size_t>((uint64_t{key} * 0x9e3779b97f4a7c15ull) >> shift_);
  }
  [[nodiscard]] size_t next(size_t bucket) const noexcept { return (bucket + 1) & (buckets_.size() - 1); }
  // The key's bucket, else the empty one where it would go.
  [[nodiscard]] size_t bucketOf(Key key) const noexcept {
    size_t bucket = homeOf(key);
    while (buckets_[bucket] != kNoSlot && keys_[buckets_[bucket]] != key) bucket = next(bucket);
    return bucket;
  }

  std::vector<Key> keys_;
  std::vector<uint32_t> buckets_;
  uint32_t shift_ = 0;
};

// A list of slots, the least recently used at its head.
struct SlotOrder final {
  uint32_t head = kNoSlot, tail = kNoSlot, count = 0;
};

// The links of lists that share no slot.
class SlotLinks final {
public:
  [[nodiscard]] static constexpr uint64_t bytesFor(uint64_t slots) noexcept { return 2 * slots * sizeof(uint32_t); }
  void resize(uint32_t slots) {
    previous_.resize(slots);
    next_.resize(slots);
  }
  [[nodiscard]] uint32_t next(uint32_t slot) const noexcept { return next_[slot]; }
  void unlink(SlotOrder &order, uint32_t slot) noexcept {
    (previous_[slot] == kNoSlot ? order.head : next_[previous_[slot]]) = next_[slot];
    (next_[slot] == kNoSlot ? order.tail : previous_[next_[slot]]) = previous_[slot];
    --order.count;
  }
  void append(SlotOrder &order, uint32_t slot) noexcept {
    previous_[slot] = order.tail;
    next_[slot] = kNoSlot;
    (order.tail == kNoSlot ? order.head : next_[order.tail]) = slot;
    order.tail = slot;
    ++order.count;
  }
  void prepend(SlotOrder &order, uint32_t slot) noexcept {
    next_[slot] = order.head;
    previous_[slot] = kNoSlot;
    (order.head == kNoSlot ? order.tail : previous_[order.head]) = slot;
    order.head = slot;
    ++order.count;
  }
  // `by`, in no list, takes the place of `slot`.
  void replace(SlotOrder &order, uint32_t slot, uint32_t by) noexcept {
    previous_[by] = previous_[slot];
    next_[by] = next_[slot];
    (previous_[slot] == kNoSlot ? order.head : next_[previous_[slot]]) = by;
    (next_[slot] == kNoSlot ? order.tail : previous_[next_[slot]]) = by;
  }

private:
  std::vector<uint32_t> previous_, next_;
};

} // namespace splash::model
