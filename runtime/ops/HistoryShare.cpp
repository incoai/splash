#include "ops/HistoryShare.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

cpu::HistoryAttention::Shape shapeOf(uint32_t queryHeads, const kv::Layout &layout) noexcept {
  return {layout.kvHeads, layout.kvHeads ? queryHeads / layout.kvHeads : 0, HistoryShare::kMostPages,
          layout.format == kv::Format::BFloat16 ? cpu::HistoryAttention::Elements::Bf16
                                                : cpu::HistoryAttention::Elements::Int8};
}

} // namespace

bool HistoryShare::attends(uint32_t queryHeads, kv::Layout layout) noexcept {
  return cpu::HistoryAttention::supported() &&
         (layout.format == kv::Format::Int8 || layout.format == kv::Format::BFloat16) && layout.kvHeads &&
         queryHeads % layout.kvHeads == 0 && layout.headDimension == cpu::HistoryAttention::kDimensions &&
         kv::kPageTokens == cpu::HistoryAttention::kPageTokens;
}

uint64_t HistoryShare::plannedBytes(uint32_t queryHeads, kv::Layout layout) noexcept {
  return attends(queryHeads, layout) ? cpu::HistoryAttention::plannedBytes(shapeOf(queryHeads, layout)) : 0;
}

HistoryShare::HistoryShare(metal::MetalBackend &backend, double part, uint32_t queryHeads, kv::Layout layout,
                           std::chrono::nanoseconds bound)
    : part_(part), threads_((part > 0 && part < 1 && attends(queryHeads, layout))
                                ? shapeOf(queryHeads, layout)
                                : throw std::invalid_argument("the CPU does not attend this part of such a history")),
      handoff_(backend, bound) {}

uint32_t HistoryShare::pages(uint32_t committed, uint32_t end) const noexcept {
  const auto wanted = static_cast<uint32_t>(std::lround(part_ * (end / double(kv::kPageTokens))));
  const uint32_t pages = std::min({wanted, committed / kv::kPageTokens, kMostPages});
  return pages < kLeastPages ? 0 : pages;
}

void HistoryShare::begin() {
  jobs_.clear();
  unread_ = std::make_shared<std::atomic<bool>>(false);
  pending_.reset();
  history_.reset();
  layer_.reset();
}

void HistoryShare::add(metal::CommandGraph &graph, uint32_t layer, const AttentionPlan &plan,
                       const metal::MetalBuffer &queries, uint32_t stride, const metal::MetalBuffer &partials,
                       const metal::MetalBuffer &statistics,
                       const std::function<cpu::HistoryAttention::History()> &history) {
  if (pending_) throw std::logic_error("the CPU's part of a history is added before the last was awaited");
  const AttentionPlan::Sequence &sequence = plan.sequences().front();
  if (plan.sequences().size() != 1 || !sequence.sharedPages)
    throw std::logic_error("a plan leaves the CPU no part of its history");
  if (layer_ != layer) {
    history_ = std::make_shared<const cpu::HistoryAttention::History>(history());
    layer_ = layer;
  }
  if (history_->size() != sequence.sharedPages)
    throw std::logic_error("the steps of a command leave the CPU other pages of a layer's history");
  const uint32_t heads = plan.layout.kvHeads, group = plan.queryHeads / heads, partRows = PagedAttention::hostRows(plan),
                 tileParts = PagedAttention::hostParts(plan), parts = (sequence.rows * group + partRows - 1) / partRows;
  Job job{.ready = handoff_.next(), .queries = queries, .partials = partials, .statistics = statistics, .work = {}};
  cpu::HistoryAttention::Job &work = job.work;
  uint64_t last = 0;
  for (uint32_t head = 0; head < heads; ++head)
    for (uint32_t part = 0; part < parts; ++part) {
      work.slots.push_back(PagedAttention::hostSlot(plan, part / tileParts, head, part % tileParts));
      last = std::max(last, work.slots.back());
    }
  const uint64_t rowsHeld = (last + 1) * partRows, dimension = plan.layout.headDimension;
  if (queries.sizeBytes() < uint64_t{heads} * stride * group * dimension * sizeof(uint16_t) ||
      partials.sizeBytes() < rowsHeld * dimension * sizeof(float) || statistics.sizeBytes() < rowsHeld * 2 * sizeof(float))
    throw std::invalid_argument("the CPU's part of a history does not fit its buffers");
  work.history = history_;
  work.queries = static_cast<const uint16_t *>(queries.contents());
  work.stride = stride;
  work.rows = sequence.rows;
  work.partRows = partRows;
  work.partials = static_cast<float *>(partials.contents());
  work.statistics = static_cast<float *>(statistics.contents());
  if (!work.queries || !work.partials || !work.statistics)
    throw std::invalid_argument("the CPU's part of a history lies in buffers it does not reach");
  graph.signal(handoff_.ready(), job.ready);
  pending_ = std::move(job);
}

void HistoryShare::wait(metal::CommandGraph &graph) {
  if (!pending_) throw std::logic_error("the CPU's part of a history is awaited before it was added");
  pending_->done = handoff_.next();
  graph.wait(handoff_.done(), pending_->done);
  jobs_.push_back(*std::exchange(pending_, std::nullopt));
}

void HistoryShare::queue() {
  for (Job &job : std::exchange(jobs_, {}))
    handoff_.queue(job.ready, job.done,
                   [&](const metal::SharedEvent &ready, uint64_t wait, const metal::SharedEvent &done, uint64_t signal,
                       ane::Handoff::Report report) {
                     cpu::HistoryAttention::Job work = std::move(job.work);
                     work.ready = [ready, wait] { return ready.value() >= wait; };
                     work.unread = [unread = unread_] { return unread->load(std::memory_order_acquire); };
                     // Keep query, partial, and statistics buffers alive until the queued job finishes, even if the
                     // command ends first.
                     work.done = [done, signal, report = std::move(report), queries = job.queries,
                                  partials = job.partials, statistics = job.statistics] {
                       done.signal(signal);
                       report(true);
                     };
                     threads_.queue(std::move(work));
                   });
}

void HistoryShare::giveUp() {
  unread_->store(true, std::memory_order_release);
  handoff_.giveUp();
}

void HistoryShare::cancel(const std::string &reason) {
  begin();
  handoff_.cancel(reason);
}

} // namespace splash::ops
