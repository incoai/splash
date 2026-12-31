#pragma once

#include "MetalBackend.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace splash::metal {

// In index order; inline up to the production maximum.
using BufferList = InlineVector<MetalBuffer, kInlineBufferBindings>;

struct PipelineName final {
  PipelineName(std::string name) : value(std::move(name)) {}
  PipelineName(std::string_view name) : value(name) {}
  PipelineName(const char *name) : value(name) {}

  std::string value;
};

// An ordered dispatch list for one command, with the event steps that order it against another agent or
// the CPU. Buffers bind from index 0, then the parameters, alsoBind()'s and the address table.
class CommandGraph final {
public:
  static constexpr uint32_t kDefaultThreads = 256;

  CommandGraph() = default;
  explicit CommandGraph(size_t expectedDispatches) { dispatches_.reserve(expectedDispatches); }
  // Dispatches point into payloadChunks_, whose addresses only a move keeps.
  CommandGraph(const CommandGraph &) = delete;
  CommandGraph &operator=(const CommandGraph &) = delete;
  CommandGraph(CommandGraph &&) noexcept = default;
  CommandGraph &operator=(CommandGraph &&) noexcept = default;

  void add(PipelineName pipeline, BufferList buffers, DispatchSize groups,
           DispatchSize threads = {kDefaultThreads, 1, 1}) {
    push(std::move(pipeline), std::move(buffers), groups, threads);
  }

  template <class Params>
  void add(PipelineName pipeline, BufferList buffers, const Params &params,
           DispatchSize groups, DispatchSize threads = {kDefaultThreads, 1, 1}) {
    push(std::move(pipeline), std::move(buffers), params, groups, threads);
  }

  // The grid is read from `grid`, which an earlier dispatch writes within `groups`.
  template <class Params>
  void add(PipelineName pipeline, BufferList buffers, const Params &params,
           DispatchSize groups, IndirectGrid grid, DispatchSize threads) {
    push(std::move(pipeline), std::move(buffers), params, groups, threads)
        .indirectThreadgroups = std::move(grid);
  }

  // Binds at the index after the last dispatch's bindings so far.
  void alsoBind(MetalBuffer buffer) {
    ComputeDispatch &dispatch = last();
    dispatch.buffers.push_back({nextIndex(dispatch), std::move(buffer)});
  }
  template <class Params>
    requires(!std::same_as<Params, MetalBuffer>)
  void alsoBind(const Params &params) {
    ComputeDispatch &dispatch = last();
    dispatch.bytes.push_back({nextIndex(dispatch), store(params), sizeof(Params)});
  }

  // The GPU addresses of `buffers` as a table at the index after the last dispatch's bindings.
  void addresses(std::shared_ptr<const std::vector<MetalBuffer>> buffers, bool writes = false) {
    if (dispatches_.empty()) throw std::logic_error("an address table needs a dispatch");
    if (!buffers || buffers->empty()) throw std::invalid_argument("an address table needs a buffer");
    ComputeDispatch &dispatch = dispatches_.back();
    dispatch.addresses = {nextIndex(dispatch), std::move(buffers), writes};
  }
  // A second independent address table, after the first.
  void alsoAddresses(std::shared_ptr<const std::vector<MetalBuffer>> buffers, bool writes = false) {
    if (dispatches_.empty()) throw std::logic_error("an address table needs a dispatch");
    if (!buffers || buffers->empty()) throw std::invalid_argument("an address table needs a buffer");
    ComputeDispatch &dispatch = dispatches_.back();
    if (!dispatch.addresses.buffers || dispatch.extraAddresses.buffers)
      throw std::logic_error("a second address table needs exactly one preceding table");
    dispatch.extraAddresses = {dispatch.addresses.index + 1, std::move(buffers), writes};
  }

  // Specializes the last dispatch's pipeline, further at each call; indices below the highest that are not named are 0.
  struct FunctionConstant {
    uint32_t index;
    uint32_t value;
  };
  void specialize(std::initializer_list<FunctionConstant> constants) {
    if (dispatches_.empty()) throw std::logic_error("function constants need a dispatch");
    std::vector<uint32_t> &values = dispatches_.back().constants;
    for (const FunctionConstant &constant : constants) {
      if (values.size() <= constant.index) values.resize(constant.index + 1, 0);
      values[constant.index] = constant.value;
    }
  }

  // For a graph encoded only to prepare pipelines, which never runs.
  void prepareAlternates() noexcept { preparesAlternates_ = true; }
  [[nodiscard]] bool preparesAlternates() const noexcept { return preparesAlternates_; }
  // If the graph prepares alternates, adds the last dispatch with another pipeline its op may pick.
  void alternate(PipelineName pipeline) {
    if (!preparesAlternates_) return;
    if (dispatches_.empty()) throw std::logic_error("an alternate needs a dispatch");
    ComputeDispatch copy = dispatches_.back();
    copy.pipelineName = std::move(pipeline.value);
    dispatches_.push_back(std::move(copy));
  }

  // Lets dispatches of the graph run beside each other. Its command then takes an encoder whose barriers cost a little
  // more, so only a graph with much to overlap asks for it.
  void overlap() noexcept { overlaps_ = true; }
  // The first step that `add` adds, its first dispatch and those beside it, needs nothing of the dispatches before it,
  // back to the last that waits.
  template <class Add> void beside(Add &&add) {
    const size_t first = dispatches_.size();
    add();
    if (overlaps_ && first && first < dispatches_.size()) dispatches_[first].beside = true;
  }
  // Two chains of dispatches of which neither uses what the other writes: the first step of one beside the first of
  // the other, then both second ones, and so on. Without overlap() one chain follows the other.
  void pair(const std::function<void()> &one, const std::function<void()> &other) {
    const size_t first = dispatches_.size(), events = events_.size();
    one();
    const size_t second = dispatches_.size();
    other();
    if (!overlaps_) return;
    if (events_.size() != events) throw std::logic_error("paired chains add dispatches only");
    interleave(first, second);
  }

  // Signals once all earlier work has completed.
  void signal(SharedEvent event, uint64_t value) {
    step(std::move(event), value, EventStep::Kind::Signal);
  }
  void wait(SharedEvent event, uint64_t value) {
    step(std::move(event), value, EventStep::Kind::Wait);
  }
  // Keeps the work after it from the GPU until CommandTicket::proceed().
  void hold(std::function<void(const HostStepTiming &)> timed = {}) {
    joinHost();
    events_.push_back({dispatches_.size(), {}, 0, EventStep::Kind::Hold, {}, std::move(timed)});
  }
  // Runs `work` on the CPU between the work before and after it, and `then` once the latter may go.
  // `beside` dispatches run meanwhile and use no 128-byte line of `writes`, the buffers `work` writes.
  void host(std::function<void()> work, std::function<void(const HostStepTiming &)> timed = {},
            HostStepGpu gpu = HostStepGpu::Idle, std::function<void()> then = {},
            const std::function<void()> &beside = {}, std::vector<MetalBuffer> writes = {}) {
    joinHost();
    const size_t step = events_.size(), before = dispatches_.size();
    events_.push_back({before, {}, 0, EventStep::Kind::Host, std::move(work), std::move(timed), gpu,
                       std::move(then), 0, std::move(writes)});
    if (!beside) return;
    beside();
    if (events_.size() != step + 1) throw std::logic_error("a host step's beside work adds dispatches only");
    events_[step].beside = dispatches_.size() - before;
  }
  // As host(), its beside dispatches those added up to joinHost() or the next event step.
  void hostBeside(std::function<void()> work, HostStepGpu gpu, std::vector<MetalBuffer> writes,
                  std::function<void()> then = {}) {
    host(std::move(work), {}, gpu, std::move(then), {}, std::move(writes));
    openHost_ = events_.size() - 1;
  }
  void joinHost() {
    if (!openHost_) return;
    events_[*openHost_].beside = dispatches_.size() - events_[*openHost_].before;
    openHost_.reset();
  }

  [[nodiscard]] bool empty() const noexcept { return dispatches_.empty(); }
  [[nodiscard]] std::span<const ComputeDispatch> dispatches() const noexcept {
    return dispatches_;
  }
  [[nodiscard]] Command command() const noexcept {
    return {dispatches_, events_};
  }

private:
  static constexpr size_t kPayloadChunkBytes = 16 * kBytesArgumentLimit;

  // By reference: moving an inline list moves each binding.
  ComputeDispatch &push(PipelineName &&pipeline, BufferList &&buffers,
                        DispatchSize groups, DispatchSize threads) {
    ComputeDispatch &dispatch = dispatches_.emplace_back();
    dispatch.pipelineName = std::move(pipeline.value);
    dispatch.threadgroups = groups;
    dispatch.threadsPerThreadgroup = threads;
    dispatch.buffers.reserve(buffers.size());
    for (uint32_t index = 0; index < buffers.size(); ++index) {
      dispatch.buffers.push_back({index, std::move(buffers[index])});
    }
    return dispatch;
  }

  // Merges the chains [first, second) and [second, end) step by step. The GPU starts a dispatch's threadgroups once
  // all of the one before it have started, so a step's largest goes first and the others fill the cores it leaves.
  void interleave(size_t first, size_t second) {
    std::vector<ComputeDispatch> chains(std::make_move_iterator(dispatches_.begin() + ptrdiff_t(first)),
                                        std::make_move_iterator(dispatches_.end()));
    dispatches_.resize(first);
    size_t one = 0, other = second - first;
    const size_t ends[] = {other, chains.size()};
    std::vector<ComputeDispatch *> step;
    const auto take = [&](size_t &at, size_t end) {
      if (at == end) return;
      do step.push_back(&chains[at++]);
      while (at < end && chains[at].beside);
    };
    const auto threads = [](const ComputeDispatch *dispatch) {
      const DispatchSize &groups = dispatch->threadgroups, &each = dispatch->threadsPerThreadgroup;
      return groups.x * groups.y * groups.z * each.x * each.y * each.z;
    };
    while (one < ends[0] || other < ends[1]) {
      step.clear();
      take(one, ends[0]);
      take(other, ends[1]);
      std::ranges::stable_sort(step, std::ranges::greater{}, threads);
      for (ComputeDispatch *dispatch : step)
        dispatches_.emplace_back(std::move(*dispatch)).beside = dispatch != step.front();
    }
  }

  template <class Params>
  ComputeDispatch &push(PipelineName &&pipeline, BufferList &&buffers, const Params &params,
                        DispatchSize groups, DispatchSize threads) {
    const void *payload = store(params);
    ComputeDispatch &dispatch = push(std::move(pipeline), std::move(buffers), groups, threads);
    dispatch.bytes.push_back({nextIndex(dispatch), payload, sizeof(Params)});
    return dispatch;
  }

  ComputeDispatch &last() {
    if (dispatches_.empty()) throw std::logic_error("another binding needs a dispatch");
    return dispatches_.back();
  }
  static uint32_t nextIndex(const ComputeDispatch &dispatch) noexcept {
    return static_cast<uint32_t>(dispatch.buffers.size() + dispatch.bytes.size() +
                                 bool(dispatch.addresses.buffers) + bool(dispatch.extraAddresses.buffers));
  }

  template <class Params> const void *store(const Params &params) {
    static_assert(std::is_trivially_copyable_v<Params>,
                  "dispatch parameters must be plain data");
    static_assert(alignof(Params) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                  "dispatch parameters exceed the payload chunk alignment");
    static_assert(sizeof(Params) <= kBytesArgumentLimit, "dispatch parameters exceed what setBytes passes");
    void *payload = storePayload(sizeof(Params), alignof(Params));
    std::memcpy(payload, &params, sizeof(Params));
    return payload;
  }

  // The bytes stay at one address for the graph's lifetime.
  void *storePayload(size_t size, size_t alignment) {
    size_t offset = (payloadUsed_ + alignment - 1) & ~(alignment - 1);
    if (payloadChunks_.empty() || offset + size > kPayloadChunkBytes) {
      payloadChunks_.push_back(std::make_unique_for_overwrite<std::byte[]>(kPayloadChunkBytes));
      offset = 0;
    }
    payloadUsed_ = offset + size;
    return payloadChunks_.back().get() + offset;
  }

  void step(SharedEvent event, uint64_t value, EventStep::Kind kind) {
    joinHost();
    events_.push_back({dispatches_.size(), std::move(event), value, kind});
  }

  std::vector<std::unique_ptr<std::byte[]>> payloadChunks_;
  size_t payloadUsed_ = 0;
  std::vector<ComputeDispatch> dispatches_;
  std::vector<EventStep> events_;
  // The host step whose beside dispatches are open (hostBeside).
  std::optional<size_t> openHost_;
  bool preparesAlternates_ = false;
  bool overlaps_ = false;
};

} // namespace splash::metal
