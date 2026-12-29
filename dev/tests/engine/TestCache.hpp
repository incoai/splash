#pragma once

#include "TestKvTier.hpp"
#include "engine/Cache.hpp"
#include "engine/MemoryLedger.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::test {

// `count` consecutive tokens from `first` on, and a prompt of `pages` pages of them and one token more.
inline std::vector<uint32_t> tokensFrom(uint32_t first, size_t count) {
  std::vector<uint32_t> tokens(count);
  std::iota(tokens.begin(), tokens.end(), first);
  return tokens;
}
inline std::vector<uint32_t> promptOf(uint32_t first, uint32_t pages) {
  return tokensFrom(first, pages * engine::KvCache::pageTokens + 1);
}

// Publishes the request's committed blocks and returns the deepest one, 0
// while no block is complete.
inline uint64_t publishBlocks(engine::Cache &cache, uint64_t requestId,
                              std::span<const uint32_t> tokens,
                              uint32_t committedTokens,
                              engine::PromptIdentity identity = {}) {
  cache.publishCommittedBlocks(requestId, tokens, committedTokens, identity);
  constexpr uint32_t pageTokens = engine::KvCache::pageTokens;
  return committedTokens < pageTokens
             ? 0
             : cache.blockAt(requestId, committedTokens / pageTokens * pageTokens);
}

// One spill round as the engine runs it between commands, with the tier's IO done at once:
// write through, land every write, spillWritten. Returns the writes it started.
inline uint32_t spillRound(engine::Cache &cache, TestKvTier &tier) {
  const uint32_t written = cache.writeThrough();
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  static_cast<void>(cache.spillWritten(engine::SpilledExtents::KeepRunway));
  return written;
}

// By page, the block whose copy the request's next command reads, 0 for a Full page.
inline std::vector<uint64_t> indexBlocks(engine::Cache &cache, uint64_t requestId) {
  const engine::PageTableView table = cache.cutPageTable(requestId);
  std::vector<uint64_t> blocks(table.pages.size());
  if (table.sources) {
    for (uint32_t page = 0; page < blocks.size(); ++page)
      blocks[page] = (*table.sources)[page].block;
  }
  return blocks;
}

// The query the ledger makes for a claim of `spec` that lacks `need`, with
// no lane in service (MemoryLedger::free).
inline engine::VictimQuery query(const engine::ClaimSpec &spec, const engine::Need &need, bool critical = false,
                                 const engine::RestoredChains *kept = nullptr) {
  return {.rights = engine::takeRights(spec, need,
                                       critical ? engine::MemoryPressure::Critical : engine::MemoryPressure::Normal,
                                       std::nullopt),
          .need = need,
          .kept = kept};
}

// The cache's first unit for a claim, taken; Short when it has none.
inline engine::FreeResult takeFirst(engine::Cache &cache, const engine::ClaimSpec &spec, const engine::Need &need) {
  const engine::VictimQuery query = test::query(spec, need);
  const std::optional<engine::Victim> unit = cache.peek(query, nullptr);
  return unit ? cache.take(query, *unit) : engine::FreeResult{};
}

// Every unit the cache offers the query, in order.
inline std::vector<engine::Victim> offered(const engine::Cache &cache, const engine::VictimQuery &query) {
  std::vector<engine::Victim> units;
  for (std::optional<engine::Victim> unit = cache.peek(query, nullptr); unit; unit = cache.peek(query, &*unit))
    units.push_back(*unit);
  return units;
}

// As the engine tells its ledger what the cache's transfers return.
inline void tellReturning(engine::MemoryLedger &ledger, engine::Cache &cache) {
  ledger.setReturning([&cache] { return cache.returning(); },
                      [&cache](std::span<const uint64_t> requestIds) { return cache.returningFor(requestIds); });
}

// What the ledger frees with the cache as its only source.
inline engine::FreeResult freeFromCache(engine::Cache &cache, const engine::ClaimSpec &spec,
                                        const engine::Need &need,
                                        engine::MemoryPressure pressure = engine::MemoryPressure::Normal) {
  engine::MemoryLedger ledger;
  ledger.addSource(cache);
  tellReturning(ledger, cache);
  const engine::ClaimId claim = ledger.open(spec);
  const engine::FreeResult result = ledger.free(claim, need, 0, pressure);
  ledger.close(claim);
  return result;
}

// The claim of in-service work that reaches what is in use, as a request's
// KV growth is.
inline constexpr engine::ClaimSpec kInServiceGrowth{.cls = engine::ClaimClass::InService,
                                                    .reach = engine::ReclaimClass::InUse};

// The cache's units in order until one gives something, without the ledger's stop at a pending unit.
inline engine::FreeResult takeStep(engine::Cache &cache, const engine::ClaimSpec &spec, const engine::Need &need) {
  const engine::VictimQuery query = test::query(spec, need);
  engine::FreeResult result;
  for (std::optional<engine::Victim> unit = cache.peek(query, nullptr); unit; unit = cache.peek(query, &*unit)) {
    if (!query.rights.waitsForWrites && unit->later)
      continue;
    const engine::FreeResult taken = cache.take(query, *unit);
    if (taken.gave())
      return taken;
    if (taken.outcome == engine::FreeOutcome::Pending)
      result.outcome = engine::FreeOutcome::Pending;
  }
  return result;
}
// In-service work's step for a page, for an extent's bytes or for one state's buffers.
inline engine::FreeResult evictStep(engine::Cache &cache, engine::ReclaimClass reach = engine::ReclaimClass::InUse) {
  return takeStep(cache, {.cls = engine::ClaimClass::InService, .reach = reach}, {.pages = 1});
}
inline engine::FreeResult releaseStep(engine::Cache &cache, engine::ReclaimClass reach = engine::ReclaimClass::InUse) {
  return takeStep(cache, {.cls = engine::ClaimClass::InService, .reach = reach}, {.bytes = 1});
}
inline engine::FreeResult stateStep(engine::Cache &cache, engine::ReclaimClass reach = engine::ReclaimClass::Ordinary) {
  return takeStep(cache, {.cls = engine::ClaimClass::InService, .reach = reach}, {.stateBuffers = 1});
}
// A state at a time until one gives nothing; returns how many.
inline uint32_t takeStates(engine::Cache &cache, const engine::ClaimSpec &spec) {
  uint32_t taken = 0;
  while (freeFromCache(cache, spec, {.stateBuffers = 1}).gave())
    if (++taken > cache.snapshot().stateCache.entries + 1000)
      throw std::logic_error("taking states did not end");
  return taken;
}

} // namespace splash::test
