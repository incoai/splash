#include "model/SlotRecycler.hpp"

#include <algorithm>
#include <stdexcept>

namespace splash::model {

SlotRecycler::SlotRecycler(uint32_t slots) { resize(slots); }

void SlotRecycler::unlink(uint32_t slot) {
  links_.unlink(slots(List(list_[slot])), slot);
  list_[slot] = Free;
}

void SlotRecycler::append(uint32_t slot, List list) {
  list_[slot] = list;
  links_.append(slots(list), slot);
}

void SlotRecycler::prepend(uint32_t slot, List list) {
  list_[slot] = list;
  links_.prepend(slots(list), slot);
}

bool SlotRecycler::softPinned(uint32_t slot, uint64_t load) const noexcept {
  // Scan slots stay immediately evictable so prefill never crowds out frequent slots.
  return pinWindow_ && !scan_[slot] && lastLoad_[slot] && load > lastLoad_[slot] &&
         load - lastLoad_[slot] <= pinWindow_;
}

uint32_t SlotRecycler::selectFrequent(std::optional<uint64_t> load, bool allowSoft) {
  const uint32_t count = frequent_.count;
  uint32_t slot = frequent_.head, fallback = kNoSlot;
  uint8_t fallbackFreq = UINT8_MAX;
  for (uint32_t step = 0; step < count && slot != kNoSlot; ++step) {
    const uint32_t next = links_.next(slot);
    if (!load || (lastLoad_[slot] != *load && (allowSoft || !softPinned(slot, *load)))) {
      if (frequency_[slot] == 0) return slot;
      --frequency_[slot];
      unlink(slot);
      append(slot, Frequent);
      if (frequency_[slot] < fallbackFreq) {
        fallback = slot;
        fallbackFreq = frequency_[slot];
      }
    }
    slot = next;
  }
  return fallback;
}

uint32_t SlotRecycler::selectVictim(List list, uint64_t load, bool allowSoft) {
  if (list == Frequent) return selectFrequent(load, allowSoft);
  for (uint32_t slot = recent_.head; slot != kNoSlot; slot = links_.next(slot))
    if (lastLoad_[slot] != load && (allowSoft || !softPinned(slot, load))) return slot;
  return kNoSlot;
}

void SlotRecycler::addGhost(uint64_t key, List list) {
  // ARC keeps |B1| + |B2| at most the slots.
  if (freeGhosts_.empty()) throw std::logic_error("a slot recycler holds more ghosts than slots");
  const uint32_t ghost = freeGhosts_.back();
  freeGhosts_.pop_back();
  ghostList_[ghost] = list;
  ghostLinks_.append(ghosts(list), ghost);
  ghostOf_.insert(key, ghost);
}

void SlotRecycler::dropGhost(uint32_t ghost) {
  ghostLinks_.unlink(ghosts(List(ghostList_[ghost])), ghost);
  ghostOf_.erase(ghost);
  freeGhosts_.push_back(ghost);
}

void SlotRecycler::keepGhosts(uint32_t slots) {
  while (recentGhosts_.count && recent_.count + recentGhosts_.count > slots) dropGhost(recentGhosts_.head);
  while (recentGhosts_.count + frequentGhosts_.count > slots)
    dropGhost(frequentGhosts_.count ? frequentGhosts_.head : recentGhosts_.head);
  std::erase_if(freeGhosts_, [slots](uint32_t ghost) { return ghost >= slots; });
  for (SlotOrder *order : {&recentGhosts_, &frequentGhosts_}) {
    for (uint32_t ghost = order->head; ghost != kNoSlot;) {
      const uint32_t next = ghostLinks_.next(ghost);
      if (ghost >= slots) {
        const uint32_t place = freeGhosts_.back();
        freeGhosts_.pop_back();
        ghostList_[place] = ghostList_[ghost];
        ghostLinks_.replace(*order, ghost, place);
        ghostOf_.replace(ghost, place);
      }
      ghost = next;
    }
  }
}

void SlotRecycler::forgetGhosts() {
  recentGhosts_ = frequentGhosts_ = {};
  ghostOf_.clear();
  freeGhosts_.clear();
  for (uint32_t ghost = size(); ghost-- > 0;) freeGhosts_.push_back(ghost);
}

void SlotRecycler::evict(uint32_t slot, bool ghost) {
  const List list = List(list_[slot]);
  unlink(slot);
  if (ghost && !scan_[slot]) addGhost(slotOf_.key(slot), list);
  slotOf_.erase(slot);
  scan_[slot] = 0;
  frequency_[slot] = 0;
}

uint32_t SlotRecycler::replace(uint64_t load, bool frequentGhost) {
  const bool fromRecent =
      recent_.count && (recent_.count > target_ || (frequentGhost && recent_.count == target_));
  const List first = fromRecent ? Recent : Frequent, second = fromRecent ? Frequent : Recent;
  uint32_t slot = selectVictim(first, load, false);
  if (slot == kNoSlot) slot = selectVictim(second, load, false);
  if (slot == kNoSlot && pinWindow_) {
    slot = selectVictim(first, load, true);
    if (slot == kNoSlot) slot = selectVictim(second, load, true);
  }
  if (slot == kNoSlot) throw std::runtime_error("a slot recycler holds fewer slots than one load's keys");
  evict(slot, true);
  return slot;
}

std::optional<uint32_t> SlotRecycler::find(uint64_t key) const noexcept {
  const uint32_t slot = slotOf_.find(key);
  if (slot == kNoSlot) return std::nullopt;
  return slot;
}

void SlotRecycler::touch(uint32_t slot, uint64_t load, bool chunk) {
  const bool sameLoad = lastLoad_[slot] == load;
  lastLoad_[slot] = load;
  // A scan moves nothing; another use makes a key of T1 frequent.
  if (chunk) return;
  if (!sameLoad && frequency_[slot] < kMaxFrequency) ++frequency_[slot];
  unlink(slot);
  scan_[slot] = 0;
  append(slot, Frequent);
}

uint32_t SlotRecycler::claim(uint64_t key, uint64_t load, bool chunk) {
  const uint64_t slots = size();
  const uint32_t ghost = ghostOf_.find(key);
  const List gaveUp = ghost == kNoSlot ? Free : List(ghostList_[ghost]);
  const auto take = [&](bool frequentGhost) {
    if (free_.empty()) return replace(load, frequentGhost);
    const uint32_t slot = free_.back();
    free_.pop_back();
    return slot;
  };
  uint32_t slot = kNoSlot;
  bool frequent = false;
  if (!chunk && gaveUp != Free) {
    // The list that gave the key up lately grows its share.
    const SlotOrder &mine = ghosts(gaveUp), &other = ghosts(gaveUp == Recent ? Frequent : Recent);
    const uint64_t step = std::max<uint64_t>(1, other.count / mine.count);
    target_ = gaveUp == Recent ? std::min<uint64_t>(slots, target_ + step) : target_ > step ? target_ - step : 0;
    ++ghostHits_;
    dropGhost(ghost);
    slot = take(gaveUp == Frequent);
    frequent = true;
  } else {
    if (gaveUp != Free) dropGhost(ghost);
    if (free_.empty()) {
      const uint64_t recent = recent_.count + recentGhosts_.count;
      const uint64_t all = recent + frequent_.count + frequentGhosts_.count;
      if (recent >= slots) {
        if (recent_.count < slots && recentGhosts_.count) {
          dropGhost(recentGhosts_.head);
          slot = replace(load, false);
        } else {
          // T1 holds every slot: its oldest goes without a ghost.
          slot = selectVictim(Recent, load, false);
          if (slot == kNoSlot && pinWindow_) slot = selectVictim(Recent, load, true);
          if (slot == kNoSlot) throw std::runtime_error("a slot recycler holds fewer slots than one load's keys");
          evict(slot, false);
        }
      } else {
        if (all >= 2 * slots && frequentGhosts_.count) dropGhost(frequentGhosts_.head);
        slot = replace(load, false);
      }
    } else {
      slot = take(false);
    }
  }
  lastLoad_[slot] = load;
  scan_[slot] = chunk;
  frequency_[slot] = frequent ? 1 : 0;
  slotOf_.insert(key, slot);
  if (frequent) append(slot, Frequent);
  else if (chunk) prepend(slot, Recent);
  else append(slot, Recent);
  return slot;
}

void SlotRecycler::free(uint32_t slot) {
  if (list_[slot] != Free) {
    unlink(slot);
    slotOf_.erase(slot);
    free_.push_back(slot);
  }
  scan_[slot] = 0;
  frequency_[slot] = 0;
  lastLoad_[slot] = 0;
}

void SlotRecycler::reset() {
  recent_ = frequent_ = {};
  slotOf_.clear();
  forgetGhosts();
  target_ = 0;
  free_.clear();
  for (uint32_t slot = size(); slot-- > 0;) free_.push_back(slot);
  std::ranges::fill(list_, uint8_t{Free});
  std::ranges::fill(scan_, uint8_t{0});
  std::ranges::fill(frequency_, uint8_t{0});
  std::ranges::fill(lastLoad_, 0);
}

void SlotRecycler::resize(uint32_t slots) {
  const uint32_t held = size();
  if (slots < held) {
    for (uint32_t slot = slots; slot < held; ++slot)
      if (list_[slot] != Free) evict(slot, false);
    std::erase_if(free_, [slots](uint32_t slot) { return slot >= slots; });
    target_ = std::min<uint64_t>(target_, slots);
    keepGhosts(slots);
  }
  list_.resize(slots, Free);
  scan_.resize(slots, 0);
  frequency_.resize(slots, 0);
  links_.resize(slots);
  lastLoad_.resize(slots, 0);
  for (uint32_t slot = slots; slot-- > held;) free_.push_back(slot);
  slotOf_.resize(slots);
  ghostList_.resize(slots);
  ghostLinks_.resize(slots);
  for (uint32_t ghost = slots; ghost-- > held;) freeGhosts_.push_back(ghost);
  ghostOf_.resize(slots);
}

void SlotRecycler::compact(uint32_t slots, const std::function<void(uint32_t)> &evicted,
                           const std::function<void(uint32_t, uint32_t)> &moved) {
  const uint32_t held = size();
  if (slots > held) throw std::invalid_argument("a slot recycler compacts to more slots than it holds");
  uint32_t past = 0;
  for (uint32_t slot = slots; slot < held; ++slot) past += list_[slot] != Free;
  std::erase_if(free_, [slots](uint32_t slot) { return slot >= slots; });
  // REPLACE's choice: T1's least recently used slot while T1 holds more than its target, else T2's.
  while (past > free_.size()) {
    const bool fromRecent = recent_.count > target_;
    uint32_t slot = fromRecent ? recent_.head : selectFrequent(std::nullopt, true);
    if (slot == kNoSlot) slot = fromRecent ? selectFrequent(std::nullopt, true) : recent_.head;
    evict(slot, false);
    lastLoad_[slot] = 0;
    if (slot < slots) free_.push_back(slot);
    else --past;
    evicted(slot);
  }
  // Descending, so that claims take the lowest free slot first.
  std::ranges::sort(free_, std::ranges::greater{});
  for (uint32_t from = slots; from < held; ++from) {
    if (list_[from] == Free) continue;
    const uint32_t to = free_.back();
    free_.pop_back();
    const List list = List(list_[from]);
    links_.replace(this->slots(list), from, to);
    list_[to] = list;
    list_[from] = Free;
    lastLoad_[to] = lastLoad_[from];
    scan_[to] = scan_[from];
    scan_[from] = 0;
    frequency_[to] = frequency_[from];
    frequency_[from] = 0;
    slotOf_.replace(from, to);
    moved(from, to);
  }
  resize(slots);
}

} // namespace splash::model
