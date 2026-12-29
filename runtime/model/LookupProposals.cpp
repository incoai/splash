#include "model/LookupProposals.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace splash::model {
namespace {

// Slots, 2 KB a request.
constexpr size_t kInitialSlots = 256;

} // namespace

LookupIndex::LookupIndex() : nodes_(1), table_(kInitialSlots) {}

// The root consumes the minimum match in one step. Verify every token
// of the key at the child's latest end, including on a hash collision.
size_t LookupIndex::locate(uint32_t parent, std::span<const uint32_t> prefix) const noexcept {
  const auto pos = prefix.size() - 1;
  static_assert(kMinimumMatch == 3);
  const auto depth = nodes_[parent].depth;
  const uint32_t token = prefix[pos - depth];
  uint64_t key = (uint64_t{parent} << 32) | token;
  if (!parent) {
    key ^= uint64_t{prefix[pos - 1]} * 0xbf58476d1ce4e5b9ULL;
    key ^= uint64_t{prefix[pos - 2]} * 0x94d049bb133111ebULL;
  }
  key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
  key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
  const size_t mask = table_.size() - 1;
  for (size_t at = (key ^ (key >> 31)) & mask;; at = (at + 1) & mask) {
    const Edge e = table_[at];
    if (!e.child)
      return at;
    if (e.parent != parent)
      continue;
    const uint32_t prev = latest(e.child);
    if (tokens_[prev - depth] == token &&
        (parent || (tokens_[prev - 1] == prefix[pos - 1] && tokens_[prev - 2] == prefix[pos - 2])))
      return at;
  }
}

void LookupIndex::grow() {
  std::vector<Edge> old(table_.size() * 2);
  table_.swap(old);
  for (auto e : old)
    if (e.child)
      table_[locate(e.parent, tokens().first(latest(e.child) + 1))] = e;
}

void LookupIndex::extend(uint32_t pos) {
  // A token adds at most one table entry.
  if ((occupied_ + 1) * 4 > table_.size() * 3)
    grow();
  match_ = {};
  uint32_t parent = 0;
  for (;;) {
    auto &node = nodes_[parent];
    const uint32_t token = tokens_[pos - node.depth];
    uint32_t *link = nullptr;
    if (parent && node.first.token == token)
      link = &node.first.child;
    else if (parent && node.second.token == token)
      link = &node.second.child;
    else {
      auto &edge = table_[locate(parent, tokens().first(pos + 1))];
      if (!edge.child) {
        edge = {parent, kLeaf | pos};
        ++occupied_;
        return;
      }
      link = &edge.child;
    }
    const uint32_t child = *link;
    const uint32_t old = latest(child);
    const uint32_t depth = child & kLeaf ? std::min(kLongestMatch, old + 1) : nodes_[child].depth;
    uint32_t common = parent ? node.depth + 1 : kMinimumMatch;
    while (common < depth && tokens_[pos - common] == tokens_[old - common])
      ++common;
    // The latest end under this edge wins a tie; descending can only improve the match.
    match_ = {common, old};
    if ((child & kLeaf) && common == depth) {
      // The newer leaf wins every match the old one could.
      *link = kLeaf | pos;
      return;
    }
    if (common < depth) {
      // Replace the link before push_back can invalidate it.
      *link = static_cast<uint32_t>(nodes_.size());
      nodes_.push_back({common, pos, {tokens_[old - common], child}, {tokens_[pos - common], kLeaf | pos}});
      return;
    }
    nodes_[child].end = pos;
    parent = child;
  }
}

void LookupIndex::append(std::span<const uint32_t> tokens) {
  if (tokens.size() > kLeaf - tokens_.size())
    throw std::length_error("a lookup index holds at most 2^31 tokens");
  const auto begin = static_cast<uint32_t>(tokens_.size());
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  for (uint32_t pos = std::max(begin, kMinimumMatch - 1); pos < tokens_.size(); ++pos)
    extend(pos);
}

std::span<const uint32_t> LookupIndex::proposals(uint32_t count) const noexcept {
  if (!match_.length)
    return {};
  const size_t begin = size_t{match_.end} + 1;
  return std::span(tokens_).subspan(begin, std::min<size_t>(count, tokens_.size() - begin));
}

LookupIndex::Proposal LookupIndex::propose(uint32_t count, const LookupIndex *shadow) const noexcept {
  const Proposal raw{proposals(count), match_.length, false};
  if (!shadow || !count || raw.length == kLongestMatch || tokens_.size() < kMinimumMatch)
    return raw;

  // Walk the shadow's reverse trie without inserting the request's suffix.
  // A compressed edge can end at the beginning of either token sequence.
  const uint32_t limit = static_cast<uint32_t>(std::min<size_t>(tokens_.size(), kLongestMatch));
  uint32_t parent = 0, length = 0, end = 0;
  while (length < limit) {
    const auto &node = shadow->nodes_[parent];
    const uint32_t token = tokens_[tokens_.size() - 1 - length];
    uint32_t child;
    if (parent && node.first.token == token)
      child = node.first.child;
    else if (parent && node.second.token == token)
      child = node.second.child;
    else
      child = shadow->table_[shadow->locate(parent, tokens())].child;
    if (!child) break;
    end = shadow->latest(child);
    const uint32_t depth = child & kLeaf ? end + 1 : shadow->nodes_[child].depth;
    length = parent ? length + 1 : kMinimumMatch;
    while (length < std::min(limit, depth) && tokens_[tokens_.size() - 1 - length] == shadow->tokens_[end - length])
      ++length;
    if ((child & kLeaf) || length < depth) break;
    parent = child;
  }
  if (length <= raw.length) return raw;
  const auto rest = shadow->tokens().subspan(end + 1);
  const auto tail = rest.first(std::min<size_t>(count, rest.size()));
  const auto chain = tail.first(std::ranges::find(tail, UINT32_MAX) - tail.begin());
  return chain.empty() ? raw : Proposal{chain, length, true};
}

uint32_t LookupAcceptance::lengthBucket(uint32_t length) {
  if (length < LookupIndex::kMinimumMatch)
    throw std::invalid_argument("invalid lookup match length");
  return std::min(static_cast<uint32_t>(std::bit_width(length)) - 2, kLengthBuckets - 1);
}

uint32_t LookupAcceptance::depthBucket(uint32_t depth) noexcept {
  return std::min(static_cast<uint32_t>(std::bit_width(depth)), kDepthBuckets - 1);
}

float LookupAcceptance::rate(bool samples, uint32_t length, uint32_t depth, LookupAgreement agreement) const {
  const uint32_t l = lengthBucket(length), d = depthBucket(depth);
  const auto a = static_cast<uint32_t>(agreement);
  const Count &count = counts_[samples][l][d][a];
  return static_cast<float>((count.accepted + kPriorLabels * kPrior[l][d][a]) / (count.labels + kPriorLabels));
}

std::vector<float> LookupAcceptance::chances(bool samples, uint32_t length, uint32_t tokens) const {
  std::vector<float> chances;
  float chance = 1.0F;
  for (uint32_t depth = 0; depth < tokens; ++depth)
    chances.push_back(chance *= rate(samples, length, depth, LookupAgreement::Unknown));
  return chances;
}

bool LookupAcceptance::needsDraft(std::span<const float> chances, uint32_t rows) {
  const uint32_t tokens = std::max(rows, 2U) - 1;
  return chances.size() < tokens || chances[tokens - 1] < kSure;
}

void LookupAcceptance::observe(bool samples, uint32_t length, std::span<const LookupAgreement> verified,
                               uint32_t accepted) {
  const uint32_t l = lengthBucket(length);
  if (accepted > verified.size())
    throw std::invalid_argument("invalid lookup outcome");
  const size_t labels = std::min<size_t>(accepted + 1, verified.size());
  const double decay = std::exp2(-static_cast<double>(labels) / kHalfLife);
  Counts &counts = counts_[samples];
  for (auto &depths : counts)
    for (auto &agreements : depths)
      for (Count &count : agreements) {
        count.accepted *= decay;
        count.labels *= decay;
      }
  for (uint32_t depth = 0; depth < labels; ++depth) {
    auto &cells = counts[l][depthBucket(depth)];
    const double label = depth < accepted ? 1.0 : 0.0;
    const auto add = [&](LookupAgreement agreement) {
      Count &count = cells[static_cast<uint32_t>(agreement)];
      count.accepted += label;
      count.labels += 1.0;
    };
    add(verified[depth]);
    if (verified[depth] != LookupAgreement::Unknown)
      add(LookupAgreement::Unknown);
  }
}

LookupAgreement lookupAgreement(uint32_t token, uint32_t depth, std::span<const uint32_t> candidates) {
  constexpr uint32_t kCandidates = SPLASH_DRAFT_CANDIDATES;
  if ((uint64_t{depth} + 1) * kCandidates > candidates.size())
    return LookupAgreement::Unknown;
  const std::span<const uint32_t> at = candidates.subspan(uint64_t{depth} * kCandidates, kCandidates);
  if (at.front() == token)
    return LookupAgreement::Top;
  return std::ranges::find(at, token) != at.end() ? LookupAgreement::Candidate : LookupAgreement::Absent;
}

LookupOutcome lookupOutcome(std::span<const uint32_t> chain, std::span<const uint32_t> treeTokens,
                            std::span<const ops::TreeRow> tree, uint32_t verifyRows, std::span<const uint32_t> retained,
                            std::span<const uint32_t> candidates) {
  if (verifyRows > treeTokens.size() || verifyRows > tree.size())
    throw std::invalid_argument("invalid lookup outcome tree");
  LookupOutcome outcome;
  uint32_t row = 0;
  for (uint32_t depth = 0; depth < chain.size() && depth < retained.size(); ++depth) {
    uint32_t child = 0;
    for (uint32_t at = row + 1; at < verifyRows && !child; ++at)
      child = tree[at].parent == row && treeTokens[at] == chain[depth] ? at : 0;
    if (!child)
      break;
    outcome.verified.push_back(lookupAgreement(chain[depth], depth, candidates));
    if (retained[depth] != chain[depth])
      break;
    ++outcome.accepted;
    row = child;
  }
  return outcome;
}

} // namespace splash::model
