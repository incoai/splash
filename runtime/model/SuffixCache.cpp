#include "model/SuffixCache.hpp"

#include <algorithm>
#include <array>

namespace splash::model {
namespace {

// The transition table's first size in slots (16 KB), doubled as it fills.
constexpr uint32_t kInitialSlots = 4096;
// The suffixes an addition inserts under one hold of the trie's lock: 64
// suffixes of 24 tokens took about 40 us on an M5, a short wait for no
// proposal at most.
constexpr uint32_t kSuffixesAHold = 64;
// The longest document it keeps: a longer output keeps its last tokens, so
// that one document overshoots the cap by at most 16K * 24 nodes.
constexpr uint32_t kLongestDocument = 16384;
// The children of a node a proposal compares, most recently created first:
// the deep nodes it reads have few.
constexpr uint32_t kChildrenCompared = 512;

uint64_t slotHash(uint32_t parent, uint32_t token) noexcept {
  uint64_t key = (uint64_t{parent} << 32) | token;
  key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
  key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
  return key ^ (key >> 31);
}

} // namespace

SuffixCache::SuffixCache(uint64_t capacityBytes, bool background)
    : capacity_(capacityBytes), nodes_(1), slots_(kInitialSlots, 0) {
  if (background)
    worker_ = std::thread([this] { run(); });
}

SuffixCache::~SuffixCache() {
  {
    std::lock_guard lock(queueMutex_);
    stopping_ = true;
  }
  queued_.notify_all();
  if (worker_.joinable())
    worker_.join();
}

void SuffixCache::add(std::vector<uint32_t> document) {
  if (document.size() <= kMinimumMatch)
    return;
  if (document.size() > kLongestDocument)
    document.erase(document.begin(), document.end() - kLongestDocument);
  if (!worker_.joinable()) {
    insert(document);
    return;
  }
  {
    std::lock_guard lock(queueMutex_);
    queue_.push_back(std::move(document));
  }
  queued_.notify_one();
}

void SuffixCache::flush() {
  std::unique_lock lock(queueMutex_);
  drained_.wait(lock, [&] { return queue_.empty() && !busy_; });
}

void SuffixCache::run() {
  std::unique_lock lock(queueMutex_);
  for (;;) {
    queued_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
    if (stopping_)
      return;
    std::vector<uint32_t> document = std::move(queue_.front());
    queue_.pop_front();
    busy_ = true;
    lock.unlock();
    insert(document);
    lock.lock();
    busy_ = false;
    if (queue_.empty())
      drained_.notify_all();
  }
}

uint64_t SuffixCache::bytes() const noexcept { return live_ * kNodeBytes + documentTokens_ * sizeof(uint32_t); }

SuffixCache::Stats SuffixCache::stats() const {
  std::shared_lock lock(trie_);
  return {documents_.size(), live_, bytes(), evicted_};
}

uint32_t SuffixCache::find(uint32_t parent, uint32_t token) const noexcept {
  const uint64_t mask = slots_.size() - 1;
  for (uint64_t slot = slotHash(parent, token) & mask;; slot = (slot + 1) & mask) {
    const uint32_t entry = slots_[slot];
    if (!entry)
      return kNone;
    const Node &node = nodes_[entry - 1];
    if (node.parent == parent && node.token == token)
      return entry - 1;
  }
}

void SuffixCache::place(uint32_t node) noexcept {
  const uint64_t mask = slots_.size() - 1;
  uint64_t slot = slotHash(nodes_[node].parent, nodes_[node].token) & mask;
  while (slots_[slot])
    slot = (slot + 1) & mask;
  slots_[slot] = node + 1;
}

// Linear probing's deletion by backward shift: each entry after the freed
// slot whose home is not between the slot and itself moves into the slot.
void SuffixCache::unplace(uint32_t node) noexcept {
  const uint64_t mask = slots_.size() - 1;
  uint64_t hole = slotHash(nodes_[node].parent, nodes_[node].token) & mask;
  while (slots_[hole] != node + 1)
    hole = (hole + 1) & mask;
  slots_[hole] = 0;
  for (uint64_t slot = (hole + 1) & mask; slots_[slot]; slot = (slot + 1) & mask) {
    const Node &moved = nodes_[slots_[slot] - 1];
    const uint64_t home = slotHash(moved.parent, moved.token) & mask;
    // The entry may move when its home is not cyclically in (hole, slot].
    const bool between = hole <= slot ? (home > hole && home <= slot) : (home > hole || home <= slot);
    if (!between) {
      slots_[hole] = slots_[slot];
      slots_[slot] = 0;
      hole = slot;
    }
  }
}

uint32_t SuffixCache::child(uint32_t parent, uint32_t token) {
  if (const uint32_t found = find(parent, token); found != kNone)
    return found;
  uint32_t node = 0;
  if (!free_.empty()) {
    node = free_.back();
    free_.pop_back();
  } else {
    node = static_cast<uint32_t>(nodes_.size());
    nodes_.emplace_back();
  }
  Node &created = nodes_[node];
  created = {token, 0, parent, kNone, nodes_[parent].child, kNone};
  if (created.next != kNone)
    nodes_[created.next].previous = node;
  nodes_[parent].child = node;
  ++live_;
  if (2 * live_ > slots_.size()) {
    slots_.assign(2 * slots_.size(), 0);
    for (uint32_t index = 1; index < nodes_.size(); ++index)
      if (nodes_[index].parent != kNone)
        place(index);
  } else {
    place(node);
  }
  return node;
}

void SuffixCache::release(uint32_t node) {
  unplace(node);
  Node &freed = nodes_[node];
  if (freed.previous != kNone)
    nodes_[freed.previous].next = freed.next;
  else
    nodes_[freed.parent].child = freed.next;
  if (freed.next != kNone)
    nodes_[freed.next].previous = freed.previous;
  freed = Node{};
  free_.push_back(node);
  --live_;
}

void SuffixCache::insert(std::span<const uint32_t> document) {
  const auto size = static_cast<uint32_t>(document.size());
  for (uint32_t first = 0; first < size; first += kSuffixesAHold) {
    std::unique_lock lock(trie_);
    for (uint32_t begin = first; begin < std::min(size, first + kSuffixesAHold); ++begin) {
      uint32_t node = kRoot;
      ++nodes_[kRoot].count;
      for (uint32_t at = begin; at < std::min(size, begin + kDepth); ++at) {
        node = child(node, document[at]);
        ++nodes_[node].count;
      }
    }
  }
  std::unique_lock lock(trie_);
  documents_.emplace_back(document.begin(), document.end());
  documentTokens_ += size;
  evict();
}

void SuffixCache::remove(std::span<const uint32_t> document) {
  const auto size = static_cast<uint32_t>(document.size());
  std::array<uint32_t, kDepth> path{};
  for (uint32_t begin = 0; begin < size; ++begin) {
    uint32_t node = kRoot, depth = 0;
    --nodes_[kRoot].count;
    for (uint32_t at = begin; at < std::min(size, begin + kDepth); ++at) {
      node = find(node, document[at]);
      --nodes_[node].count;
      path[depth++] = node;
    }
    // A child counts no more than its parent: the nodes this suffix alone
    // held free from the deepest up.
    while (depth && !nodes_[path[depth - 1]].count)
      release(path[--depth]);
  }
}

// The oldest documents leave until the cache fits its cap.
void SuffixCache::evict() {
  while (bytes() > capacity_ && !documents_.empty()) {
    remove(documents_.front());
    documentTokens_ -= documents_.front().size();
    documents_.pop_front();
    ++evicted_;
  }
}

bool SuffixCache::propose(std::span<const uint32_t> context, uint32_t count, Proposal &out) const {
  out.length = 0;
  out.tokens.clear();
  out.frequencies.clear();
  std::shared_lock lock(trie_, std::try_to_lock);
  if (!lock.owns_lock() || !count)
    return false;
  const auto size = static_cast<uint32_t>(context.size());
  float best = 0.0F;
  std::vector<uint32_t> tokens;
  std::vector<float> frequencies;
  for (uint32_t length = std::min(size, kDepth - 1); length >= kMinimumMatch; --length) {
    uint32_t node = kRoot;
    for (uint32_t at = size - length; at < size && node != kNone; ++at)
      node = find(node, context[at]);
    if (node == kNone)
      continue;
    tokens.clear();
    frequencies.clear();
    const uint32_t limit = std::min({count, length, kDepth - length});
    float product = 1.0F, score = 0.0F;
    while (tokens.size() < limit && nodes_[node].count) {
      uint32_t chosen = kNone, compared = 0;
      for (uint32_t c = nodes_[node].child; c != kNone && compared < kChildrenCompared; c = nodes_[c].next, ++compared)
        if (chosen == kNone || nodes_[c].count > nodes_[chosen].count)
          chosen = c;
      if (chosen == kNone)
        break;
      const float frequency = static_cast<float>(nodes_[chosen].count) / static_cast<float>(nodes_[node].count);
      if (product * frequency < kMinimumProbability)
        break;
      product *= frequency;
      score += product;
      tokens.push_back(nodes_[chosen].token);
      frequencies.push_back(frequency);
      node = chosen;
    }
    if (score > best) {
      best = score;
      out.length = length;
      out.tokens = tokens;
      out.frequencies = frequencies;
    }
  }
  return out.length != 0;
}

} // namespace splash::model
