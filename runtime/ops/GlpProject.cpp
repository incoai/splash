#include "ops/GlpProject.hpp"

#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

// The copy of the dispatch's parameters the kernel reads (glp_project).
struct GlpProjectParams final {
  uint32_t rows;
  uint32_t width;
  float alpha;
  uint32_t pad;
};

// The copy of the dispatch's parameters glp_combine reads.
struct GlpCombineParams final {
  uint32_t rows;
  uint32_t width;
  uint32_t hidden;
  uint32_t streams;
  float alpha;
  uint32_t pad;
};

// One threadgroup per row, one thread per value of the row's strided walk.
constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;

} // namespace

void GlpProject::add(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer direction,
                     float alpha, uint32_t rows, uint32_t width) {
  if (!rows || !width) throw std::invalid_argument("invalid GLP projection");
  requireBytes(streams, uint64_t{rows} * width * sizeof(float), "GLP projection streams");
  requireBytes(direction, uint64_t{width} * sizeof(float), "GLP projection direction");
  const GlpProjectParams params{rows, width, alpha, 0};
  graph.add("glp_project", {std::move(streams), std::move(direction)}, params, {rows, 1, 1},
            {kThreads, 1, 1});
}

void GlpProject::addWithCombine(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                                metal::MetalBuffer weights, metal::MetalBuffer direction, float alpha, uint32_t rows,
                                uint32_t streamsCount, uint32_t hidden) {
  if (!rows || !streamsCount || !hidden) throw std::invalid_argument("invalid GLP combine projection");
  // The projection's second walk reads the values the thread wrote in the first:
  // a stream's hidden values fall to the same thread only in whole threadgroups.
  if (hidden % kThreads) throw std::invalid_argument("a GLP combine takes whole threadgroups of hidden values");
  const uint32_t width = streamsCount * hidden;
  requireBytes(streams, uint64_t{rows} * width * sizeof(float), "GLP projection streams");
  requireBytes(branch, uint64_t{rows} * hidden * 2, "GLP projection branch");
  requireBytes(weights, uint64_t{rows} * streamsCount * sizeof(float), "GLP projection weights");
  requireBytes(direction, uint64_t{width} * sizeof(float), "GLP projection direction");
  const GlpCombineParams params{rows, width, hidden, streamsCount, alpha, 0};
  graph.add("glp_combine", {std::move(streams), std::move(direction), std::move(branch), std::move(weights)}, params,
            {rows, 1, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops
