#pragma once

#include "MetalBackend.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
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

// The buffers one dispatch binds, in index order; inline up to the production
// maximum, so building one from a braced list allocates nothing.
using BufferList = InlineVector<MetalBuffer, kInlineBufferBindings>;

// A dispatch's pipeline name, which the dispatch owns: a std::string the
// caller built moves in, and a literal or view is copied once.
struct PipelineName final {
  PipelineName(std::string name) : value(std::move(name)) {}
  PipelineName(std::string_view name) : value(name) {}
  PipelineName(const char *name) : value(name) {}

  std::string value;
};

// Bindings a caller collected in a std::vector rather than a BufferList.
template <class Buffers>
concept BufferVector = std::same_as<std::remove_cvref_t<Buffers>, std::vector<MetalBuffer>>;

// An ordered dispatch list for one command, with the event steps that order
// it against another agent or the CPU (EventStep); MetalBackend splits a
// command into Metal command buffers at its event signals and host steps.
// Buffers bind at indices 0..n-1; an optional parameter struct binds at
// index n and is copied into graph-owned storage until submission, what
// alsoBind() adds at the index after it, and an optional address table
// (addresses()) at the index after them.
class CommandGraph final {
public:
  static constexpr uint32_t kDefaultThreads = 256;

  CommandGraph() = default;
  // Reserves room for expectedDispatches, so a graph of a shape seen before
  // never regrows its dispatch list: a regrowth moves every dispatch's inline
  // bindings one by one.
  explicit CommandGraph(size_t expectedDispatches) { dispatches_.reserve(expectedDispatches); }
  // Dispatches point into payloadChunks_; a copy would keep pointing at the
  // source. A move keeps every chunk, and so every payload address.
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

  // A dispatch of the grid in `grid`, which an earlier dispatch writes
  // within `groups` (ComputeDispatch::indirectThreadgroups).
  void add(PipelineName pipeline, BufferList buffers, DispatchSize groups, IndirectGrid grid,
           DispatchSize threads = {kDefaultThreads, 1, 1}) {
    push(std::move(pipeline), std::move(buffers), groups, threads).indirectThreadgroups = std::move(grid);
  }

  template <class Params>
  void add(PipelineName pipeline, BufferList buffers, const Params &params,
           DispatchSize groups, IndirectGrid grid, DispatchSize threads) {
    push(std::move(pipeline), std::move(buffers), params, groups, threads)
        .indirectThreadgroups = std::move(grid);
  }

  // The same dispatches with their bindings in a std::vector, moved or copied
  // into the inline list; a braced list never deduces these.
  template <BufferVector Buffers>
  void add(PipelineName pipeline, Buffers &&buffers, DispatchSize groups,
           DispatchSize threads = {kDefaultThreads, 1, 1}) {
    add(std::move(pipeline), bufferList(std::forward<Buffers>(buffers)), groups, threads);
  }

  template <BufferVector Buffers, class Params>
  void add(PipelineName pipeline, Buffers &&buffers, const Params &params,
           DispatchSize groups, DispatchSize threads = {kDefaultThreads, 1, 1}) {
    add(std::move(pipeline), bufferList(std::forward<Buffers>(buffers)), params, groups,
        threads);
  }

  template <BufferVector Buffers, class Params>
  void add(PipelineName pipeline, Buffers &&buffers, const Params &params,
           DispatchSize groups, IndirectGrid grid, DispatchSize threads) {
    add(std::move(pipeline), bufferList(std::forward<Buffers>(buffers)), params, groups,
        std::move(grid), threads);
  }

  // Binds `buffer`, or a copy of the parameter struct `params`, at the index
  // after the last dispatch's bindings so far: a struct its kernel reads beside
  // its parameters, which the host writes for one command and an earlier
  // dispatch for another (SplashAttentionSplits).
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

  // Gives the last dispatch the GPU addresses of `buffers` as a table at the
  // index after its other bindings (ComputeDispatch::addresses), which it
  // reads, or reads and writes when `writes`.
  void addresses(std::shared_ptr<const std::vector<MetalBuffer>> buffers, bool writes = false) {
    if (dispatches_.empty()) throw std::logic_error("an address table needs a dispatch");
    if (!buffers || buffers->empty()) throw std::invalid_argument("an address table needs a buffer");
    ComputeDispatch &dispatch = dispatches_.back();
    dispatch.addresses = {nextIndex(dispatch), std::move(buffers), writes};
  }

  // Specializes the last dispatch's pipeline with these uint function
  // constants, each at the index its kernels' ABI header names
  // (metal/abi/Gguf.h GGUF_CONSTANT_*, metal/abi/MoE.h MOE_CONSTANT_*), and 0
  // at every other index below the highest (ComputeDispatch::constants).
  struct FunctionConstant {
    uint32_t index;
    uint32_t value;
  };
  void specialize(std::initializer_list<FunctionConstant> constants) {
    if (dispatches_.empty()) throw std::logic_error("function constants need a dispatch");
    std::vector<uint32_t> &values = dispatches_.back().constants;
    values.clear();
    for (const FunctionConstant &constant : constants) {
      if (values.size() <= constant.index) values.resize(constant.index + 1, 0);
      values[constant.index] = constant.value;
    }
  }

  // Marks a graph that is encoded only for its pipelines
  // (MetalBackend::preparePipelines) and never runs, as a start's
  // preparations are. Its ops then add their plans' alternates too
  // (alternate()).
  void prepareAlternates() noexcept { preparesAlternates_ = true; }
  [[nodiscard]] bool preparesAlternates() const noexcept { return preparesAlternates_; }
  // In a graph that prepares alternates, adds a copy of the last dispatch
  // that names `pipeline`: a pipeline the dispatch's op picks for the same
  // step on other inputs, which a start creates too (a decode attention's
  // other form or query format, which a step's histories pick). In any other
  // graph it does nothing.
  void alternate(PipelineName pipeline) {
    if (!preparesAlternates_) return;
    if (dispatches_.empty()) throw std::logic_error("an alternate needs a dispatch");
    ComputeDispatch copy = dispatches_.back();
    copy.pipelineName = std::move(pipeline.value);
    dispatches_.push_back(std::move(copy));
  }

  // Event steps after the dispatches added so far (EventStep): signal once
  // all earlier work has completed, or hold all later work until the event
  // reaches value.
  void signal(SharedEvent event, uint64_t value) {
    step(std::move(event), value, EventStep::Kind::Signal);
  }
  void wait(SharedEvent event, uint64_t value) {
    step(std::move(event), value, EventStep::Kind::Wait);
  }
  // A host step after the dispatches added so far (EventStep::Kind::Host):
  // `work` runs on the CPU between the work before and the work after it,
  // `timed` gets its round trip once the command completed, `gpu` says
  // whether the GPU spins through it, and `then` runs once the work after it
  // may go. `beside` adds dispatches, and nothing else, that run while
  // `work` runs and use no 128-byte line of `writes`, the buffers `work`
  // writes (EventStep::beside).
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
  // A host step as host() adds one, whose beside dispatches are those added
  // after it up to joinHost() or the next event step, whoever encodes them:
  // stage PLE rows beside the target's work up to their gather, then start
  // the next command's reads (model/Qwen4Steps.cpp).
  void hostBeside(std::function<void()> work, HostStepGpu gpu, std::vector<MetalBuffer> writes,
                  std::function<void()> then = {}) {
    host(std::move(work), {}, gpu, std::move(then), {}, std::move(writes));
    openHost_ = events_.size() - 1;
  }
  // Ends the beside dispatches of the step hostBeside() added, if they are
  // still open, at the dispatches added so far: the work added after them
  // waits for the step.
  void joinHost() {
    if (!openHost_) return;
    events_[*openHost_].beside = dispatches_.size() - events_[*openHost_].before;
    openHost_.reset();
  }

  [[nodiscard]] bool empty() const noexcept { return dispatches_.empty(); }
  // The dispatches alone; command() has the event steps too.
  [[nodiscard]] std::span<const ComputeDispatch> dispatches() const noexcept {
    return dispatches_;
  }
  [[nodiscard]] Command command() const noexcept {
    return {dispatches_, events_};
  }

private:
  // One chunk holds the parameter payloads of a few hundred dispatches, and
  // sixteen of the largest setBytes passes.
  static constexpr size_t kPayloadChunkBytes = 16 * kBytesArgumentLimit;

  template <BufferVector Buffers>
  static BufferList bufferList(Buffers &&buffers) {
    BufferList list;
    list.reserve(buffers.size());
    for (auto &buffer : buffers) {
      if constexpr (std::is_lvalue_reference_v<Buffers>)
        list.push_back(buffer);
      else
        list.push_back(std::move(buffer));
    }
    return list;
  }

  // Takes the list by reference: passing an inline list by value moves each
  // binding.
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

  template <class Params>
  ComputeDispatch &push(PipelineName &&pipeline, BufferList &&buffers, const Params &params,
                        DispatchSize groups, DispatchSize threads) {
    const void *payload = store(params);
    ComputeDispatch &dispatch = push(std::move(pipeline), std::move(buffers), groups, threads);
    dispatch.bytes.push_back({nextIndex(dispatch), payload, sizeof(Params)});
    return dispatch;
  }

  // The last dispatch, which another binding joins, and the index after the
  // bindings a dispatch has.
  ComputeDispatch &last() {
    if (dispatches_.empty()) throw std::logic_error("another binding needs a dispatch");
    return dispatches_.back();
  }
  static uint32_t nextIndex(const ComputeDispatch &dispatch) noexcept {
    return static_cast<uint32_t>(dispatch.buffers.size() + dispatch.bytes.size());
  }

  // A copy of a parameter struct that keeps its address for the graph's
  // lifetime.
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

  // Returns size bytes, at most a chunk's, aligned to alignment that stay at
  // one address for the graph's lifetime: chunks are never resized or freed
  // before the graph.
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
};

} // namespace splash::metal
