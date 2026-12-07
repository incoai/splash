#pragma once

#include "engine/CacheRecency.hpp"

#include <cstdint>
#include <optional>
#include <set>
#include <utility>

namespace splash::engine {

// Members in last-used order. A member allocates its tree node once, when it
// is published, and keeps it while unlinked, so linking and unlinking under
// memory pressure never allocate. Unlinking an unlinked member does nothing.
class RecencyOrder final {
public:
  class Node final {
  public:
    // Whether the member owns its tree node yet: a block allocates the
    // nodes for the orders it actually enters (RecencyOrder::allocate),
    // never inside link(), which must not allocate under pressure. A linked
    // node's handle is empty (the tree holds it), so ownership is having
    // the handle or being linked; either alone would misreport the other
    // state and allocate over a live node.
    [[nodiscard]] bool allocated() const noexcept { return !handle_.empty() || linked(); }

  private:
    friend class RecencyOrder;
    [[nodiscard]] bool linked() const noexcept { return owner_ != nullptr; }

    std::set<std::pair<uint64_t, uint64_t>>::node_type handle_;
    std::pair<uint64_t, uint64_t> key_{};
    RecencyOrder *owner_ = nullptr;
  };

  // The only operation that allocates; link() sets the key.
  [[nodiscard]] static Node allocate() {
    std::set<std::pair<uint64_t, uint64_t>> scratch;
    Node node;
    node.handle_ = scratch.extract(scratch.emplace(0, 0).first);
    return node;
  }

  void link(Node &node, uint64_t lastUsed, uint64_t id) noexcept {
    if (node.linked() || node.handle_.empty())
      std::terminate();
    node.handle_.value() = {lastUsed, id};
    if (!order_.insert(std::move(node.handle_)).inserted)
      std::terminate();
    node.key_ = {lastUsed, id};
    node.owner_ = this;
  }

  static void unlink(Node &node) noexcept {
    if (!node.linked())
      return;
    node.handle_ = node.owner_->order_.extract(node.key_);
    if (node.handle_.empty())
      std::terminate();
    node.owner_ = nullptr;
  }

  [[nodiscard]] std::optional<CacheEvictionCandidate> oldest() const noexcept {
    if (order_.empty())
      return std::nullopt;
    return CacheEvictionCandidate{order_.begin()->second, order_.begin()->first};
  }

  // The member after `after` in the order, for a scan that skips members.
  [[nodiscard]] std::optional<CacheEvictionCandidate>
  next(const CacheEvictionCandidate &after) const noexcept {
    auto position = order_.upper_bound({after.lastUsed, after.id});
    if (position == order_.end())
      return std::nullopt;
    return CacheEvictionCandidate{position->second, position->first};
  }

  [[nodiscard]] std::optional<CacheEvictionCandidate> newest() const noexcept {
    if (order_.empty())
      return std::nullopt;
    return CacheEvictionCandidate{order_.rbegin()->second, order_.rbegin()->first};
  }

  // The member before `before` in the order, for a scan from the newest.
  [[nodiscard]] std::optional<CacheEvictionCandidate>
  previous(const CacheEvictionCandidate &before) const noexcept {
    auto position = order_.lower_bound({before.lastUsed, before.id});
    if (position == order_.begin())
      return std::nullopt;
    --position;
    return CacheEvictionCandidate{position->second, position->first};
  }

  [[nodiscard]] size_t size() const noexcept { return order_.size(); }

private:
  std::set<std::pair<uint64_t, uint64_t>> order_;
};

} // namespace splash::engine
