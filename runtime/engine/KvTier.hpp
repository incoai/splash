#pragma once

#include "model/Model.hpp"
#include "model/SlotFile.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace splash::engine {

// A block's copy on the disk tier, a slot per component; releasing the last handle frees every slot.
class KvDiskSlot {
public:
  // Writing: the slot's write has not landed (not started, in flight or failed).
  enum class Presence : uint8_t { None, Writing, Landed };
  virtual ~KvDiskSlot() = default;
  // Bytes of the tier's quota.
  [[nodiscard]] virtual uint64_t bytes() const noexcept = 0;
  [[nodiscard]] virtual uint64_t bytes(kv::Component part) const noexcept = 0;
  [[nodiscard]] virtual Presence presence(kv::Component part) const noexcept = 0;
  [[nodiscard]] kv::Components parts() const noexcept {
    kv::Components held = 0;
    for (const kv::Component part : kv::kAllComponents)
      if (presence(part) != Presence::None) held |= kv::componentBit(part);
    return held;
  }
  [[nodiscard]] bool landed(kv::Components parts) const noexcept {
    for (const kv::Component part : kv::kAllComponents)
      if (parts & kv::componentBit(part) && presence(part) != Presence::Landed) return false;
    return true;
  }
};

// One KV page moving to or from disk in place; the page stays valid, so a failed demotion loses nothing.
class KvTransfer {
public:
  virtual ~KvTransfer() = default;
  [[nodiscard]] virtual bool ready() const noexcept = 0;
  [[nodiscard]] virtual bool finish() = 0;
};

// Each has its share of the writes in flight. Reclaim frees the page's RAM, Persist keeps it, Spill writes through.
enum class WriteClass : uint8_t { Reclaim, Persist, Spill };

// A transfer's pages must stay still until it is ready. std::logic_error for a part the copy lacks or already holds.
class KvTier {
public:
  virtual ~KvTier() = default;
  [[nodiscard]] virtual kv::Components components() const noexcept = 0;
  // The quota new slots for the parts would take.
  [[nodiscard]] virtual uint64_t slotBytes(kv::Components parts) const = 0;
  // False once a file stopped taking writes; existing copies stay readable.
  [[nodiscard]] virtual bool writable() const noexcept = 0;
  // The tier's copies outlive the process.
  [[nodiscard]] virtual bool persistent() const noexcept = 0;
  // Stores the label with each part's slot once its demotion has landed; persistent tiers only.
  virtual void label(const std::shared_ptr<KvDiskSlot> &copy, kv::Components parts,
                     std::vector<std::byte> label) = 0;
  // Engine thread only. Checks the class's share of writes in flight, not the write budget (Cache::takesCacheWrites).
  [[nodiscard]] virtual bool canDemote(WriteClass write) const noexcept = 0;
  // Engine thread only.
  [[nodiscard]] virtual bool canRestore() const noexcept = 0;
  // Slots for all the parts or none, in `into` or a new copy; null when the disk budget has no room.
  [[nodiscard]] virtual std::shared_ptr<KvDiskSlot> acquireSlot(kv::Components parts, model::DiskBudget::Draw draw,
                                                                std::shared_ptr<KvDiskSlot> into) = 0;
  // Base page first. Null when the tier takes no more writes of the class for now.
  [[nodiscard]] virtual std::unique_ptr<KvTransfer>
  demote(std::span<const uint32_t> pages, const std::shared_ptr<KvDiskSlot> &copy, kv::Components parts,
         WriteClass write, std::function<void()> completion) = 0;
  // Reads landed parts back into the block's pages. Null when the tier takes no more restores for now.
  [[nodiscard]] virtual std::unique_ptr<KvTransfer>
  restore(const std::shared_ptr<KvDiskSlot> &copy, kv::Components parts, std::span<const uint32_t> pages,
          std::function<void()> completion) = 0;
  // The slots' bytes return to the quota once no reader holds them.
  virtual void giveUp(const std::shared_ptr<KvDiskSlot> &copy, kv::Components parts) = 0;
  // Starts the queued restores in batches, each running one completion once all of it has landed.
  // A whole restore above the shared reader limit waits for the next submission, on the next poll.
  virtual void submitRestores() = 0;
  // The copy's base part, for reads on any thread while they hold it.
  [[nodiscard]] virtual std::shared_ptr<const model::KvCopy>
  copy(const std::shared_ptr<KvDiskSlot> &slot) const = 0;
  // Engine-thread bookkeeping after IO completes.
  virtual void poll() = 0;
};

} // namespace splash::engine
