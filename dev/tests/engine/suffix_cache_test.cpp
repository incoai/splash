// The suffix cache (model::SuffixCache). A proposal follows the tokens that
// most often followed a match of the context's latest tokens, each with the
// frequency a direct count of the kept documents gives; it stops where the
// product of the frequencies falls below the minimum, and proposes no more
// tokens than its match's length or the trie's depth leaves. Past its cap
// the oldest documents leave, and once every document has left every node
// is free. Documents added on its thread while proposals read it arrive
// whole.
#include "TestChecks.hpp"
#include "model/SuffixCache.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

using splash::model::SuffixCache;
using splash::test::require;

namespace {

using Tokens = std::vector<uint32_t>;

// How often `string` occurs in the documents, as the trie counts it: a
// string of at most kDepth tokens at each position it starts.
uint64_t occurrences(const std::vector<Tokens> &documents, const Tokens &string) {
  uint64_t count = 0;
  for (const Tokens &document : documents)
    for (size_t at = 0; at + string.size() <= document.size(); ++at)
      count += std::equal(string.begin(), string.end(), document.begin() + static_cast<std::ptrdiff_t>(at));
  return count;
}

void proposesWhatFollowed() {
  SuffixCache cache(1 << 20, false);
  cache.add({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  SuffixCache::Proposal proposal;
  require(cache.propose(Tokens{50, 51, 3, 4, 5, 6}, 16, proposal), "a match proposes");
  require(proposal.length == 4, "the longest match");
  require((proposal.tokens == Tokens{7, 8, 9, 10}), "at most the match's length of what followed");
  require(std::ranges::all_of(proposal.frequencies, [](float f) { return f == 1.0F; }), "one document");
  require(!cache.propose(Tokens{50, 51, 52, 4, 99}, 16, proposal) && proposal.tokens.empty(), "no match");
  require(!cache.propose(Tokens{4, 5}, 16, proposal), "too short a context");
  require(cache.propose(Tokens{3, 4, 5}, 2, proposal) && proposal.tokens.size() == 2, "at most count");
  cache.add({1, 2, 3});
  require(cache.stats().documents == 1, "a short document is left out");
}

void weighsByFrequency() {
  SuffixCache cache(1 << 20, false);
  cache.add({7, 8, 9, 1, 1, 1});
  cache.add({7, 8, 9, 2, 2, 2});
  cache.add({7, 8, 9, 2, 2, 2});
  SuffixCache::Proposal proposal;
  require(cache.propose(Tokens{7, 8, 9}, 8, proposal), "a match proposes");
  require(proposal.tokens.front() == 2, "the most frequent continuation");
  require(std::abs(proposal.frequencies.front() - 2.0F / 3.0F) < 1e-6F, "its frequency");
  // Ten different continuations: each followed a tenth of the time, under
  // the minimum.
  SuffixCache spread(1 << 20, false);
  for (uint32_t token = 0; token < 11; ++token)
    spread.add({4, 5, 6, 100 + token, 0});
  require(!spread.propose(Tokens{4, 5, 6}, 8, proposal), "no continuation is likely enough");
}

void evictsOldestAndFreesNodes() {
  // About 200 nodes of 28 bytes: a few documents of 40 distinct tokens.
  SuffixCache cache(40 * 24 * SuffixCache::kNodeBytes, false);
  for (uint32_t document = 0; document < 6; ++document) {
    Tokens tokens(40);
    for (uint32_t at = 0; at < tokens.size(); ++at)
      tokens[at] = document * 1000 + at;
    cache.add(tokens);
  }
  const SuffixCache::Stats stats = cache.stats();
  require(stats.bytes <= 40 * 24 * SuffixCache::kNodeBytes, "the cache fits its cap");
  require(stats.evicted >= 4 && stats.documents + stats.evicted == 6, "the oldest documents left");
  SuffixCache::Proposal proposal;
  require(!cache.propose(Tokens{0, 1, 2}, 8, proposal), "an evicted document proposes nothing");
  require(cache.propose(Tokens{5000, 5001, 5002}, 8, proposal), "the newest document stays");

  // Random documents over a small vocabulary share nodes; once a cap of
  // nothing evicts them all, only the root is left.
  std::mt19937 random(7);
  SuffixCache shared(400'000, false);
  std::vector<Tokens> added;
  for (uint32_t document = 0; document < 300; ++document) {
    Tokens tokens(20 + random() % 200);
    for (uint32_t &token : tokens)
      token = random() % 6;
    shared.add(tokens);
    added.push_back(tokens);
  }
  const SuffixCache::Stats kept = shared.stats();
  require(kept.evicted > 0 && kept.bytes <= 400'000, "random documents evicted to the cap");
  const std::vector<Tokens> retained(added.end() - static_cast<std::ptrdiff_t>(kept.documents), added.end());
  // Every proposal's first token is a most frequent continuation, with the
  // directly counted frequency.
  uint32_t checked = 0;
  for (uint32_t trial = 0; trial < 2000; ++trial) {
    Tokens context(3 + random() % 20);
    for (uint32_t &token : context)
      token = random() % 6;
    if (!shared.propose(context, 1, proposal))
      continue;
    const Tokens match(context.end() - proposal.length, context.end());
    const uint64_t base = occurrences(retained, match);
    uint64_t most = 0;
    for (uint32_t token = 0; token < 6; ++token) {
      Tokens longer = match;
      longer.push_back(token);
      most = std::max(most, occurrences(retained, longer));
    }
    Tokens chosen = match;
    chosen.push_back(proposal.tokens.front());
    require(occurrences(retained, chosen) == most, "the most frequent continuation");
    require(std::abs(proposal.frequencies.front() - static_cast<float>(most) / static_cast<float>(base)) < 1e-5F,
            "its counted frequency");
    ++checked;
  }
  require(checked > 100, "proposals were checked");

  SuffixCache empty(0, false);
  for (const Tokens &tokens : retained)
    empty.add(tokens);
  require(empty.stats().nodes == 1 && empty.stats().documents == 0, "every node is freed");
}

void addsOnItsThread() {
  SuffixCache cache(64 << 20);
  std::atomic<bool> done = false;
  std::thread reader([&] {
    SuffixCache::Proposal proposal;
    const Tokens context{1, 2, 3};
    while (!done.load())
      if (cache.propose(context, 8, proposal))
        require(proposal.tokens.front() == 4, "a document arrives whole");
  });
  for (uint32_t document = 0; document < 200; ++document) {
    Tokens tokens(500);
    for (uint32_t at = 0; at < tokens.size(); ++at)
      tokens[at] = at % 100 + 1;
    cache.add(tokens);
  }
  cache.flush();
  done = true;
  reader.join();
  require(cache.stats().documents == 200, "every document added");
}

} // namespace

int main() {
  proposesWhatFollowed();
  weighsByFrequency();
  evictsOldestAndFreesNodes();
  addsOnItsThread();
  std::cout << "suffix cache: ok\n";
  return 0;
}
