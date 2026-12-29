// The order in which a store's slots are recycled (model::SlotRecycler, ARC).
#include "TestChecks.hpp"
#include "TestRegistry.hpp"
#include "model/SlotRecycler.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Every allocation of the test's thread, which a claim must not add to.
thread_local uint64_t allocations = 0;
void *operator new(size_t size) {
  ++allocations;
  if (void *memory = std::malloc(size ? size : 1)) return memory;
  throw std::bad_alloc();
}
void operator delete(void *memory) noexcept { std::free(memory); }

using splash::model::SlotRecycler;
using splash::test::rejects;
using splash::test::require;

namespace {

constexpr std::string_view testArea = "slot-recycler";

// The slots of a store's experts, as the store keeps them: a load routes
// experts, those resident are touched, the others claim slots.
struct Arena final {
  explicit Arena(uint32_t slots) : order(slots), owner(slots, kFree) {}
  static constexpr uint64_t kFree = UINT64_MAX;
  SlotRecycler order;
  std::map<uint64_t, uint32_t> slotOf;
  std::vector<uint64_t> owner;
  uint64_t load = 0;
  // How often compactions moved each key.
  std::map<uint64_t, uint32_t> moves;
  // Routes `experts` in one load; returns how many were resident.
  uint32_t route(const std::vector<uint64_t> &experts, bool chunk) {
    ++load;
    uint32_t hits = 0;
    std::vector<uint64_t> missing;
    for (const uint64_t expert : experts)
      if (const auto found = slotOf.find(expert); found != slotOf.end()) {
        order.touch(found->second, load, chunk);
        ++hits;
      } else {
        missing.push_back(expert);
      }
    for (const uint64_t expert : missing) {
      const uint32_t slot = order.claim(expert, load, chunk);
      if (owner[slot] != kFree) slotOf.erase(owner[slot]);
      owner[slot] = expert;
      slotOf[expert] = slot;
    }
    return hits;
  }
  // Compacts to `slots` slots, as the store follows the evictions and moves.
  void compact(uint32_t slots) {
    order.compact(
        slots,
        [&](uint32_t slot) {
          require(slot < owner.size() && owner[slot] != kFree, "a compaction evicted a free slot");
          slotOf.erase(owner[slot]);
          owner[slot] = kFree;
        },
        [&](uint32_t from, uint32_t to) {
          require(from >= slots && to < slots && owner[from] != kFree && owner[to] == kFree,
                  "a compaction moved a key from below the slots or into a held slot");
          ++moves[owner[from]];
          slotOf[owner[from]] = to;
          owner[to] = std::exchange(owner[from], kFree);
        });
    for (uint32_t slot = slots; slot < owner.size(); ++slot)
      require(owner[slot] == kFree, "a compaction left a key past the slots");
    owner.resize(slots);
    for (const auto &[key, slot] : slotOf) require(order.find(key) == slot, "a compacted key is not where it moved");
  }
};

TEST(NeverTakesTheLoadsOwn) {
  SlotRecycler slots(8);
  std::set<uint32_t> taken;
  for (uint64_t expert = 0; expert < 8; ++expert) taken.insert(slots.claim(expert, 1, false));
  require(taken.size() == 8, "one load took a slot twice");
  rejects([&] { static_cast<void>(slots.claim(8, 1, false)); }, "fewer slots", "a load took a slot of its own");
  // The next load takes a slot of an expert it does not route.
  for (uint32_t slot = 0; slot < 8; ++slot)
    if (slot % 2) slots.touch(slot, 2, false);
  for (uint32_t slot = 0; slot < 8; ++slot)
    require(slots.pinned(slot, 2) == (slot % 2 == 1), "a touch did not pin the slot to its load");
  for (uint64_t expert = 9; expert < 13; ++expert)
    require(slots.claim(expert, 2, false) % 2 == 0, "a load took a slot of an expert it routes");
  rejects([&] { static_cast<void>(slots.claim(13, 2, false)); }, "fewer slots", "a load took a slot of its own");
}

TEST(FreeSlotsFirst) {
  SlotRecycler slots(4);
  for (uint64_t load = 1; load <= 4; ++load) static_cast<void>(slots.claim(load, load, false));
  slots.free(2);
  require(slots.claim(5, 5, false) == 2, "a freed slot was not taken first");
  slots.reset();
  std::set<uint32_t> taken;
  for (uint64_t expert = 0; expert < 4; ++expert) taken.insert(slots.claim(expert, 6, false));
  require(taken.size() == 4, "a reset left a slot held");
}

TEST(FindsWhatItHolds) {
  SlotRecycler slots(2);
  const uint32_t first = slots.claim(10, 1, false);
  slots.touch(first, 2, false);
  const uint32_t second = slots.claim(11, 3, false);
  require(slots.find(10) == first && slots.find(11) == second && !slots.find(12), "a held key was not found");
  // T1's key goes for a third, as a ghost, whose claim grows T1 and takes
  // T2's slot.
  require(slots.claim(12, 4, false) == second && !slots.find(11) && slots.find(12) == second,
          "a recycled slot's key was still found");
  require(slots.claim(11, 5, false) == first && !slots.find(10) && slots.ghostHits() == 1,
          "a ghost's claim was not counted");
  slots.free(first);
  require(!slots.find(11), "a freed slot's key was still found");
  // A scan's claim of T2's ghost adapts nothing.
  static_cast<void>(slots.claim(10, 6, true));
  require(slots.ghostHits() == 1, "a scan's claim of a ghost counted as a ghost's");
}

// Ghosts stay within the slot count, a resize to fewer slots trims them, and scans and resets leave
// none.
TEST(CountsItsGhosts) {
  Arena arena(16);
  for (uint64_t load = 0; load < 50; ++load) {
    // Keys used again and again beside fresh ones, which T1 recycles.
    std::vector<uint64_t> keys{0, 1, 2, 3, 4, 5, 6, 7};
    for (uint64_t fresh = 0; fresh < 4; ++fresh) keys.push_back(100 + 4 * load + fresh);
    static_cast<void>(arena.route(keys, false));
    require(arena.order.ghosts() <= arena.order.size(), "a recycler kept more ghosts than its slots");
  }
  require(arena.order.ghosts() > 0, "keys T1 recycled left no ghost");
  arena.order.resize(4);
  require(arena.order.ghosts() <= 4, "a resize to fewer slots kept more ghosts than them");
  arena.order.reset();
  require(arena.order.ghosts() == 0, "a reset kept ghosts");
  SlotRecycler scans(4);
  for (uint64_t key = 0; key < 12; ++key) static_cast<void>(scans.claim(key, key + 1, true));
  require(scans.ghosts() == 0, "a scan's claims left ghosts");
}

TEST(Resizes) {
  SlotRecycler slots(4);
  for (uint64_t key = 0; key < 4; ++key) static_cast<void>(slots.claim(key, 1, false));
  // More slots: the load that holds every slot takes the new ones, and the
  // old keys stay.
  slots.resize(8);
  std::set<uint32_t> added;
  for (uint64_t key = 4; key < 8; ++key) added.insert(slots.claim(key, 1, false));
  require(added == std::set<uint32_t>{4, 5, 6, 7}, "a grown recycler did not take its new slots");
  for (uint64_t key = 0; key < 8; ++key) require(slots.find(key).has_value(), "growing lost a key");
  // Ghosts survive growth: with keys 0-3 frequent, 8 and 9 recycle 4 and 5,
  // and 4 comes back as a ghost.
  for (uint64_t key = 0; key < 4; ++key) slots.touch(*slots.find(key), 2, false);
  static_cast<void>(slots.claim(8, 3, false));
  static_cast<void>(slots.claim(9, 4, false));
  require(!slots.find(4) && !slots.find(5), "T1's oldest keys were not recycled");
  slots.resize(12);
  static_cast<void>(slots.claim(4, 5, false));
  require(slots.ghostHits() == 1, "growing forgot a ghost");
  // Fewer slots: the keys of the slots past them go, and the ghosts within
  // the slots stay: 5, which T1 gave up before.
  std::vector<uint64_t> kept, dropped;
  for (uint64_t key = 0; key < 10; ++key)
    if (const auto slot = slots.find(key)) (*slot < 5 ? kept : dropped).push_back(key);
  slots.resize(5);
  require(slots.size() == 5 && !dropped.empty(), "a shrunk recycler kept its slots");
  for (const uint64_t key : kept) require(slots.find(key).has_value(), "shrinking lost a key it kept");
  for (const uint64_t key : dropped) require(!slots.find(key), "shrinking kept a key past its slots");
  static_cast<void>(slots.claim(5, 6, false));
  require(slots.ghostHits() == 2, "shrinking forgot a ghost within the slots");
  for (uint64_t load = 7; load < 40; ++load)
    require(slots.claim(100 + load, load, false) < 5, "a shrunk recycler took a slot past its size");
}

// A compaction evicts T1's oldest keys past its target and moves keys past the slots into the
// lowest free slots, keeping T2's order.
TEST(CompactsInRecencyOrder) {
  Arena arena(8);
  std::vector<uint64_t> keys{0, 1, 2, 3, 4, 5, 6, 7};
  static_cast<void>(arena.route(keys, false));
  for (uint64_t key = 0; key < 8; ++key) require(arena.slotOf.at(key) == key, "a fresh recycler's claims moved");
  // T2 holds 7, 2, 5, 0 and 6 in that order, T1 1, 3 and 4.
  for (const uint64_t key : {7, 2, 5, 0, 6}) arena.order.touch(arena.slotOf.at(key), 2, false);
  std::vector<uint32_t> evicted;
  std::vector<std::pair<uint32_t, uint32_t>> moved;
  arena.order.compact(
      5, [&](uint32_t slot) { evicted.push_back(slot); },
      [&](uint32_t from, uint32_t to) { moved.emplace_back(from, to); });
  require(evicted == std::vector<uint32_t>{1, 3, 4}, "a compaction evicted other keys than T1's oldest");
  require(moved == std::vector<std::pair<uint32_t, uint32_t>>{{5, 1}, {6, 3}, {7, 4}},
          "a compaction moved the keys past the slots elsewhere than the lowest free slots");
  require(arena.order.size() == 5 && arena.order.find(0) == 0 && arena.order.find(2) == 2 &&
              arena.order.find(5) == 1 && arena.order.find(6) == 3 && arena.order.find(7) == 4 &&
              !arena.order.find(1) && !arena.order.find(3) && !arena.order.find(4),
          "a compacted key is not where it moved, or an evicted one is still found");
  // One load's claims recycle T2 in its order: 7, 2, 5, 0, 6.
  const std::vector<uint64_t> recycled{7, 2, 5, 0, 6};
  for (uint64_t claim = 0; claim < recycled.size(); ++claim) {
    static_cast<void>(arena.order.claim(100 + claim, 3, false));
    require(!arena.order.find(recycled[claim]), "a compaction changed T2's order: claim " + std::to_string(claim) +
                                                    " did not recycle key " + std::to_string(recycled[claim]));
  }
  for (uint64_t load = 4; load < 40; ++load)
    require(arena.order.claim(1000 + load, load, false) < 5, "a compacted recycler took a slot past its size");
}

// With T1 at its target, a compaction evicts T2's oldest keys, and a ghost
// T1 gave up stays one in the fewer slots.
TEST(CompactsAtTheTarget) {
  SlotRecycler slots(4);
  for (uint64_t key = 0; key < 4; ++key) require(slots.claim(key, 1, false) == key, "a fresh claim moved");
  slots.touch(0, 2, false);
  slots.touch(1, 2, false);
  // Key 4 recycles T1's 2, whose claim as a ghost grows T1's target to one
  // and recycles T1's 3 into a ghost: T1 holds 4, T2 0, 1 and 2.
  require(slots.claim(4, 3, false) == 2 && slots.claim(2, 4, false) == 3 && slots.ghostHits() == 1,
          "the claims before the compaction recycled other slots");
  std::vector<uint32_t> evicted;
  std::vector<std::pair<uint32_t, uint32_t>> moved;
  slots.compact(
      2, [&](uint32_t slot) { evicted.push_back(slot); },
      [&](uint32_t from, uint32_t to) { moved.emplace_back(from, to); });
  require(evicted == std::vector<uint32_t>{0, 1} &&
              moved == std::vector<std::pair<uint32_t, uint32_t>>{{2, 0}, {3, 1}},
          "a compaction with T1 at its target evicted other keys than T2's oldest");
  require(slots.find(4) == 0 && slots.find(2) == 1 && !slots.find(0) && !slots.find(1),
          "a compacted key is not where it moved");
  // 3 is claimed as the ghost T1 gave up, and the victims, which left none,
  // as new keys.
  static_cast<void>(slots.claim(3, 5, false));
  require(slots.ghostHits() == 2, "a compaction forgot a ghost within the slots");
  static_cast<void>(slots.claim(0, 6, false));
  static_cast<void>(slots.claim(1, 7, false));
  require(slots.ghostHits() == 2, "a compaction's victim left a ghost");
}

// Repeated compactions keep as many keys as fit, nothing past the slots and ghosts within ARC's
// bounds; a compaction to zero empties it.
TEST(CompactionsKeepTheBounds) {
  Arena arena(64);
  uint64_t fresh = 0;
  const auto loads = [&](uint32_t count) {
    for (uint32_t load = 0; load < count; ++load) {
      std::vector<uint64_t> keys;
      for (uint64_t key = 0; key < arena.order.size() / 2; ++key) keys.push_back(key);
      // More others in turn than the slots the keys used again leave.
      for (uint64_t other = 0; other < arena.order.size() / 4; ++other)
        keys.push_back(1000 + fresh++ % arena.order.size());
      static_cast<void>(arena.route(keys, load % 7 == 3));
      if (load % 11 == 5 && !arena.slotOf.empty()) {
        const auto [key, slot] = *arena.slotOf.begin();
        arena.order.free(slot);
        arena.slotOf.erase(key);
        arena.owner[slot] = Arena::kFree;
      }
    }
  };
  for (const uint32_t slots : {48u, 47u, 20u, 9u, 1u}) {
    loads(60);
    const size_t keys = arena.slotOf.size();
    const uint64_t hits = arena.order.ghostHits();
    arena.compact(slots);
    require(arena.order.size() == slots && arena.slotOf.size() == std::min<size_t>(keys, slots),
            "a compaction to " + std::to_string(slots) + " slots kept " + std::to_string(arena.slotOf.size()) +
                " of " + std::to_string(keys) + " keys");
    loads(40);
    require(slots == 1 || arena.order.ghostHits() > hits,
            "the loads after a compaction to " + std::to_string(slots) + " slots hit no ghost");
    for (const auto &[key, slot] : arena.slotOf)
      require(slot < slots, "a claim after a compaction took a slot past its size");
  }
  arena.compact(0);
  require(arena.order.size() == 0 && arena.slotOf.empty(), "a compaction to no slot kept a key");
  arena.order.resize(16);
  arena.owner.assign(16, Arena::kFree);
  loads(20);
  require(!arena.slotOf.empty(), "a recycler compacted to no slot did not grow again");
  rejects([&] { arena.order.compact(17, [](uint32_t) {}, [](uint32_t, uint32_t) {}); }, "more slots",
          "a compaction to more slots than the recycler holds was taken");
}

// A compaction straight to fewer slots keeps the keys chunk-at-a-time compactions keep, moving each
// key at most once.
TEST(CompactsToTheFloorOnce) {
  for (const uint64_t held : {64u, 48u}) {
    Arena once(64), steps(64);
    for (Arena *arena : {&once, &steps}) {
      for (uint64_t key = 0; key < held; ++key) static_cast<void>(arena->route({key}, false));
      // Every third key routed again, into T2.
      std::vector<uint64_t> again;
      for (uint64_t key = 0; key < held; key += 3) again.push_back(key);
      static_cast<void>(arena->route(again, false));
    }
    once.compact(16);
    for (const uint32_t slots : {52u, 40u, 28u, 16u}) steps.compact(slots);
    const auto keys = [](const Arena &arena) {
      std::set<uint64_t> result;
      for (const auto &[key, slot] : arena.slotOf) result.insert(key);
      return result;
    };
    uint64_t movedOnce = 0, movedSteps = 0;
    for (const auto &[key, count] : once.moves) {
      require(count == 1, "a compaction straight to fewer slots moved key " + std::to_string(key) + " twice");
      movedOnce += count;
    }
    for (const auto &[key, count] : steps.moves) movedSteps += count;
    require(keys(once) == keys(steps) && once.slotOf.size() == 16,
            "a compaction straight to fewer slots kept other keys than compactions a chunk at a time");
    require(movedOnce <= movedSteps, "a compaction straight to fewer slots moved " + std::to_string(movedOnce) +
                                         " keys, more than compactions a chunk at a time, " +
                                         std::to_string(movedSteps));
  }
}

TEST(AScanSparesTheFrequent) {
  Arena arena(6);
  const std::vector<uint64_t> frequent{0, 1, 2};
  static_cast<void>(arena.route(frequent, false));
  require(arena.route(frequent, false) == 3, "a decode step's experts were not resident for the next");
  // A prompt's chunks route forty experts, two a load.
  for (uint64_t expert = 100; expert < 140; expert += 2) static_cast<void>(arena.route({expert, expert + 1}, true));
  require(arena.route(frequent, false) == 3, "a long chunk's scan evicted experts decode steps route again");
}

TEST(ARoutedCoreOutlivesMoreLanes) {
  // Six layers' ten core experts every cycle beside two fresh ones, then eight, more than the arena holds.
  Arena arena(100);
  uint64_t fresh = 1000;
  double rate = 0;
  for (const uint32_t extra : {2u, 8u}) {
    uint64_t hits = 0, routes = 0;
    for (int cycle = 0; cycle < 30; ++cycle)
      for (uint64_t layer = 0; layer < 6; ++layer) {
        std::vector<uint64_t> experts;
        for (uint64_t core = 0; core < 10; ++core) experts.push_back(layer << 32 | core);
        for (uint32_t other = 0; other < extra; ++other) experts.push_back(layer << 32 | fresh++);
        const uint32_t resident = arena.route(experts, false);
        if (cycle >= 5) {
          hits += resident;
          routes += 10;
        }
      }
    rate = double(hits) / double(routes);
    require(rate > 0.95, "the experts every cycle routes stopped hitting: " + std::to_string(rate));
  }
}

TEST(ClaimsAllocateNothing) {
  // 32 keys used again and again and 16 of 56 others in turn, with scans and freed slots between.
  std::vector<std::vector<uint64_t>> loads(400);
  for (size_t load = 0; load < loads.size(); ++load) {
    for (uint64_t key = 0; key < 32; ++key) loads[load].push_back(key);
    for (uint64_t other = 0; other < 16; ++other) loads[load].push_back(1000 + (load * 16 + other) % 56);
  }
  SlotRecycler slots(64);
  uint64_t before = 0;
  for (uint64_t load = 1; load <= loads.size(); ++load) {
    if (load == 100) before = allocations;
    const std::vector<uint64_t> &keys = loads[load - 1];
    const bool chunk = load % 7 == 0;
    for (const uint64_t key : keys)
      if (const auto slot = slots.find(key)) slots.touch(*slot, load, chunk);
      else static_cast<void>(slots.claim(key, load, chunk));
    if (load % 50 == 0) slots.free(*slots.find(keys.front()));
  }
  require(allocations == before, "a claim allocated: " + std::to_string(allocations - before) + " allocations");
  require(slots.ghostHits() > 0, "the loads hit no ghost");
}

TEST(FrequencyProtectsHotFrequentSlots) {
  SlotRecycler slots(4);
  for (uint64_t key = 0; key < 4; ++key) static_cast<void>(slots.claim(key, 1, false));
  // Saturate key 0's frequency, then touch 1..3 once so key 0 sits oldest at T2's head.
  slots.touch(*slots.find(0), 2, false);
  slots.touch(*slots.find(0), 3, false);
  slots.touch(*slots.find(0), 4, false);
  slots.touch(*slots.find(1), 5, false);
  slots.touch(*slots.find(2), 6, false);
  slots.touch(*slots.find(3), 7, false);
  // Evicting from T2 spares hotter key 0 and evicts colder key 1 instead.
  static_cast<void>(slots.claim(10, 8, false));
  require(slots.find(0).has_value() && !slots.find(1), "frequency did not spare the hotter T2 head");
  // Touching the same slot repeatedly within one load must not raise its frequency more than once.
  SlotRecycler dedup(3);
  for (uint64_t key = 0; key < 3; ++key) static_cast<void>(dedup.claim(key, 1, false));
  for (int i = 0; i < 4; ++i) dedup.touch(*dedup.find(0), 2, false);
  dedup.touch(*dedup.find(1), 3, false);
  dedup.touch(*dedup.find(2), 4, false);
  // All three have frequency 1, so key 0 (oldest) is evicted first.
  static_cast<void>(dedup.claim(10, 5, false));
  require(!dedup.find(0), "repeated touches in one load inflated frequency");
  // Without reuse, a formerly hot key decays and is evicted once a new recurring working set takes over.
  uint64_t shiftLoad = 9;
  for (int cycle = 0; cycle < 8; ++cycle) {
    for (uint64_t key = 100; key < 104; ++key) {
      if (const auto found = slots.find(key)) slots.touch(*found, shiftLoad++, false);
      else static_cast<void>(slots.claim(key, shiftLoad++, false));
    }
  }
  require(!slots.find(0), "a stale hot key failed to decay after a workload shift");
}

TEST(SoftPinWindowSmallCacheNeverDeadlocks) {
  for (const uint32_t capacity : {1u, 2u, 4u, 8u, 16u}) {
    SlotRecycler slots(capacity);
    slots.setPinWindow(16);
    // Pure-T1 misses exercising the T1-full fallback with every slot inside the soft-pin window.
    for (uint64_t load = 1; load <= 100; ++load) {
      const uint32_t taken = slots.claim(load, load, false);
      require(taken < capacity, "soft-pin fallback returned a slot past capacity");
    }
    // Mixed T1 + T2 misses where every non-hard-pinned slot is inside the soft-pin window.
    uint64_t nextKey = 1000, load = 101;
    for (int step = 0; step < 100; ++step) {
      if (const auto hit = slots.find(nextKey - 1)) slots.touch(*hit, load, false);
      if (capacity == 1) ++load;
      const uint32_t taken = slots.claim(nextKey++, load++, false);
      require(taken < capacity, "mixed soft-pin fallback returned a slot past capacity");
    }
    // Hard pin (same load) must still throw when every slot is held by the active load.
    const uint64_t hardLoad = load + 10;
    for (uint32_t k = 0; k < capacity; ++k) static_cast<void>(slots.claim(5000 + k, hardLoad, false));
    rejects([&] { static_cast<void>(slots.claim(6000, hardLoad, false)); }, "fewer slots",
            "soft-pin fallback overrode hard pin");
  }
}

TEST(LoadZeroHasNoUnderflow) {
  SlotRecycler slots(2);
  slots.setPinWindow(16);
  const uint32_t first = slots.claim(10, 0, false);
  const uint32_t second = slots.claim(11, 0, false);
  require(first != second, "load 0 claims collided");
  rejects([&] { static_cast<void>(slots.claim(12, 0, false)); }, "fewer slots", "load 0 hard pin failed");
  slots.touch(first, 0, false);
  require(slots.claim(12, 1, false) == second, "load 1 after load 0 failed");
  slots.touch(first, 1, false);
  require(slots.claim(13, 2, false) == second && slots.find(10) == first, "load 2 after load 1 failed");
}

TEST(CompactionPreservesFrequency) {
  SlotRecycler slots(6);
  for (uint64_t key = 0; key < 6; ++key) require(slots.claim(key, 1, false) == key, "fresh claim moved");
  // Make key 5 (at slot 5 >= 4) hot, and keys 0..2 lukewarm so key 5 sits oldest in T2.
  slots.touch(5, 2, false);
  slots.touch(5, 3, false);
  slots.touch(5, 4, false);
  slots.touch(0, 5, false);
  slots.touch(1, 6, false);
  slots.touch(2, 7, false);
  // Compaction to 4 evicts T1 (slots 3 and 4) and relocates key 5 from slot 5 into slot 3.
  slots.compact(4, [](uint32_t) {}, [](uint32_t, uint32_t) {});
  require(slots.find(5) == 3, "compaction did not relocate hot key 5 into slot 3");
  // Next T2 eviction must spare relocated hot key 5 and evict lukewarm key 0.
  static_cast<void>(slots.claim(100, 8, false));
  require(slots.find(5).has_value() && !slots.find(0), "compaction lost moved slot's frequency");
  // Compaction itself spares hotter T2 keys over colder ones.
  SlotRecycler hot(4);
  for (uint64_t key = 0; key < 4; ++key) static_cast<void>(hot.claim(key, 1, false));
  hot.touch(*hot.find(0), 2, false);
  hot.touch(*hot.find(0), 3, false);
  hot.touch(*hot.find(0), 4, false);
  hot.touch(*hot.find(1), 5, false);
  hot.touch(*hot.find(2), 6, false);
  hot.touch(*hot.find(3), 7, false);
  hot.compact(2, [](uint32_t) {}, [](uint32_t, uint32_t) {});
  require(hot.find(0).has_value(), "compaction evicted the hottest T2 key");
}

TEST(DefaultPinWindowZeroAndResetPreservesWindow) {
  SlotRecycler slots(4);
  require(slots.pinWindow() == 0, "default pin window must be zero");
  for (uint64_t key = 0; key < 4; ++key) static_cast<void>(slots.claim(key, 1, false));
  for (uint64_t key = 0; key < 3; ++key) slots.touch(*slots.find(key), 2, false);
  // With pinWindow == 0, T1's key 3 from load 1 is immediately evicted at load 2.
  static_cast<void>(slots.claim(4, 2, false));
  require(!slots.find(3), "default zero pin window soft-pinned a T1 slot");
  slots.setPinWindow(16);
  slots.reset();
  slots.resize(8);
  require(slots.pinWindow() == 16, "reset or resize cleared pin window");
}

TEST(LoopPassPinLiftsTwoPassHitRate) {
  constexpr uint32_t kSlots = 480, kLoopLayers = 16, kExtraLayers = 2, kExperts = 128, kRoute = 16;
  // Deterministic heavy-tailed per-layer trace where Pass 2 repeats Pass 1's routes 16 loads later.
  const auto run = [](uint32_t pinWindow) {
    Arena arena(kSlots);
    arena.order.setPinWindow(pinWindow);
    uint64_t state = 0x9e3779b97f4a7c15ull;
    const auto next = [&] {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      return state;
    };
    const auto sampleLayer = [&](uint32_t layer) {
      std::vector<uint64_t> experts;
      while (experts.size() < kRoute) {
        // Quartic bias concentrates draws on low expert ids (heavy-tailed MoE routing).
        const double u = double(next() & 0xffffffu) / double(1u << 24);
        const uint64_t id = static_cast<uint64_t>(u * u * u * u * kExperts);
        const uint64_t key = uint64_t{layer} << 32 | std::min<uint64_t>(id, kExperts - 1);
        if (std::ranges::find(experts, key) == experts.end()) experts.push_back(key);
      }
      return experts;
    };
    uint64_t pass2Hits = 0, pass2Routes = 0, totalHits = 0, totalRoutes = 0;
    for (uint32_t cycle = 0; cycle < 40; ++cycle) {
      std::vector<std::vector<uint64_t>> pass1(kLoopLayers);
      for (uint32_t layer = 0; layer < kLoopLayers; ++layer) {
        pass1[layer] = sampleLayer(layer);
        const uint32_t h = arena.route(pass1[layer], false);
        if (cycle >= 10) {
          totalHits += h;
          totalRoutes += kRoute;
        }
      }
      for (uint32_t layer = 0; layer < kLoopLayers; ++layer) {
        // Pass 2 reuses 12 of Pass 1's 16 experts and swaps 4.
        std::vector<uint64_t> keys(pass1[layer].begin(), pass1[layer].begin() + 12);
        for (const uint64_t candidate : sampleLayer(layer))
          if (keys.size() < kRoute && std::ranges::find(keys, candidate) == keys.end()) keys.push_back(candidate);
        const uint32_t h = arena.route(keys, false);
        if (cycle >= 10) {
          pass2Hits += h;
          pass2Routes += keys.size();
          totalHits += h;
          totalRoutes += keys.size();
        }
      }
      for (uint32_t layer = kLoopLayers; layer < kLoopLayers + kExtraLayers; ++layer) {
        const uint32_t h = arena.route(sampleLayer(layer), false);
        if (cycle >= 10) {
          totalHits += h;
          totalRoutes += kRoute;
        }
      }
    }
    return std::pair{double(pass2Hits) / double(pass2Routes), double(totalHits) / double(totalRoutes)};
  };
  const auto [basePass2, baseTotal] = run(0);
  const auto [pinnedPass2, pinnedTotal] = run(kLoopLayers);
  require(pinnedPass2 > basePass2 + 0.04 && pinnedTotal > baseTotal + 0.02,
          "loop pass pin did not lift two-pass hit rate: basePass2=" + std::to_string(basePass2) +
              " pinnedPass2=" + std::to_string(pinnedPass2) + " baseTotal=" + std::to_string(baseTotal) +
              " pinnedTotal=" + std::to_string(pinnedTotal));
  // Scans with a nonzero pin window must still spare frequent slots.
  Arena scan(6);
  scan.order.setPinWindow(16);
  const std::vector<uint64_t> frequent{0, 1, 2};
  static_cast<void>(scan.route(frequent, false));
  require(scan.route(frequent, false) == 3, "frequent keys not resident before scan");
  for (uint64_t expert = 100; expert < 140; expert += 2) static_cast<void>(scan.route({expert, expert + 1}, true));
  require(scan.route(frequent, false) == 3, "a scan with pinWindow set evicted frequent keys");
  // Zero allocations on the hot path with pinWindow enabled.
  SlotRecycler hot(64);
  hot.setPinWindow(16);
  uint64_t before = 0;
  for (uint64_t load = 1; load <= 200; ++load) {
    if (load == 50) before = allocations;
    for (uint64_t k = 0; k < 8; ++k) {
      const uint64_t key = k < 4 ? k : 100 + (load * 4 + k) % 80;
      if (const auto slot = hot.find(key)) hot.touch(*slot, load, false);
      else static_cast<void>(hot.claim(key, load, false));
    }
  }
  require(allocations == before, "a pinned claim allocated: " + std::to_string(allocations - before));
}

} // namespace

int main(int argc, char **argv) { return splash::test::runTests("slot-recycler", argc, argv); }
