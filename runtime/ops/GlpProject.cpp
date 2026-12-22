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

} // namespace splash::ops
