#pragma once

// Proposals every request's earlier outputs make (suffix decoding, after
// SuffixDecoding, Oliaro et al., NeurIPS 2025): agent traffic repeats itself
// across requests (tool calls, diffs, the files they rewrite), so where a
// lane's latest tokens occurred in an output another request made, the
// tokens that most often followed them there are a guess at what follows now.
// Beside a lane's own prompt lookup (LookupIndex), which finds only the
// latest occurrence in its own tokens, the cache holds the outputs of the
// requests that ended, shared by every lane, and weighs each continuation by
// how often it followed.
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <thread>
#include <vector>

namespace splash::model {

// A frequency-weighted suffix trie of bounded depth over recent documents (a
// request's output, after the last tokens of its prompt): every substring of
// at most kDepth tokens of a document is a path from the root, and each node
// counts the documents' positions its string starts at. Its memory is capped:
// past the cap, the oldest documents leave first, their counts subtracted and
// the nodes no string holds any more freed. Documents are added on a thread
// of its own, so that a request's end costs its lane nothing; a proposal
// takes the trie's shared lock without waiting, and proposes nothing while an
// addition holds it, which an addition gives up between short runs of
// suffixes.
class SuffixCache final {
public:
  // The trie's depth, the longest string it holds: a match and its proposal
  // together, as vLLM's suffix method bounds its trees (24 by default).
  static constexpr uint32_t kDepth = 24;
  // The fewest tokens a match takes: as the lane's own lookup
  // (LookupIndex::kMinimumMatch), a shorter one is a weak guess.
  static constexpr uint32_t kMinimumMatch = 3;
  // A proposal stops where the product of its tokens' frequencies falls
  // below this, SuffixDecoding's minimum token probability.
  static constexpr float kMinimumProbability = 0.1F;
  // A document's prompt tokens before its output, whose suffixes let a
  // request's first tokens match the start of another's output.
  static constexpr uint32_t kPromptContext = 16;
  // What one node of the trie costs: the node and two transition slots (the
  // table is at most half full).
  static constexpr uint64_t kNodeBytes = 28;

  struct Proposal final {
    // The match's length (kMinimumMatch to kDepth - 1 tokens); 0 without.
    uint32_t length = 0;
    // The tokens most often followed the match, and for each how often it
    // followed its path (its count over its parent's).
    std::vector<uint32_t> tokens;
    std::vector<float> frequencies;
  };

  struct Stats final {
    uint64_t documents = 0;
    uint64_t nodes = 0;
    uint64_t bytes = 0;
    uint64_t evicted = 0;
  };

  // A cache of at most `capacityBytes` (its nodes and its documents' tokens);
  // `background` adds documents on a thread of its own, else in add().
  explicit SuffixCache(uint64_t capacityBytes, bool background = true);
  ~SuffixCache();
  SuffixCache(const SuffixCache &) = delete;
  SuffixCache &operator=(const SuffixCache &) = delete;

  // Adds a document: a request's output, `context` prompt tokens before it.
  // Documents of fewer than kMinimumMatch + 1 tokens are left out.
  void add(std::vector<uint32_t> document);
  // Waits until every document added before it is in the trie.
  void flush();
  // The best proposal after `context` (a lane's latest tokens), at most
  // `count` tokens: of the matches of its suffixes, from kMinimumMatch to
  // kDepth - 1 tokens, the one whose proposal's expected accepted tokens (the
  // sum of its prefixes' frequency products) are the most, a longer match on
  // a tie. Its tokens follow the most frequent child of each node, while the
  // product stays at least kMinimumProbability, and at most as many as the
  // match's length (SuffixDecoding's adaptive length, factor 1). False, and
  // `out` empty, without one or while an addition holds the trie.
  bool propose(std::span<const uint32_t> context, uint32_t count, Proposal &out) const;
  [[nodiscard]] Stats stats() const;

private:
  static constexpr uint32_t kNone = UINT32_MAX;
  static constexpr uint32_t kRoot = 0;

  struct Node final {
    uint32_t token = 0;
    uint32_t count = 0;
    uint32_t parent = kNone;
    uint32_t child = kNone;
    uint32_t next = kNone;
    uint32_t previous = kNone;
  };

  void insert(std::span<const uint32_t> document);
  void remove(std::span<const uint32_t> document);
  void evict();
  void run();

  [[nodiscard]] uint32_t find(uint32_t parent, uint32_t token) const noexcept;
  uint32_t child(uint32_t parent, uint32_t token);
  void release(uint32_t node);
  void place(uint32_t node) noexcept;
  void unplace(uint32_t node) noexcept;
  [[nodiscard]] uint64_t bytes() const noexcept;

  const uint64_t capacity_;

  mutable std::shared_mutex trie_;
  std::vector<Node> nodes_;
  std::vector<uint32_t> free_;
  // An open-addressed table of the transitions by (parent, token): a node's
  // index plus one, 0 where empty; at most half full.
  std::vector<uint32_t> slots_;
  uint64_t live_ = 1;
  std::deque<std::vector<uint32_t>> documents_;
  uint64_t documentTokens_ = 0;
  uint64_t evicted_ = 0;

  std::mutex queueMutex_;
  std::condition_variable queued_;
  std::condition_variable drained_;
  std::deque<std::vector<uint32_t>> queue_;
  bool busy_ = false;
  bool stopping_ = false;
  std::thread worker_;
};

} // namespace splash::model
