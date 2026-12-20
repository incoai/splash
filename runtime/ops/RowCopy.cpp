#include "ops/RowCopy.hpp"

#include "metal/abi/RowCopy.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;

// The bytes from a buffer's start to the end of `rows` rows of `width`
// values of `region`, which the copy reads or writes.
uint64_t regionBytes(RowRegion region, uint32_t rows, uint32_t width) {
  return rowBytes(uint64_t{region.row} + rows, region.stride, uint64_t{region.column} + width,
                  elementBytes(region.element));
}

// The kernel of a copy between `from`'s elements and `to`'s
// (kernels/shared/row_copy.metal).
const char *copyKernel(FloatOutput from, FloatOutput to) {
  constexpr FloatOutput bf16 = FloatOutput::BFloat16;
  if (from == to) return from == bf16 ? "copy_rows_bf16" : "copy_rows_f32";
  return from == bf16 ? "copy_rows_bf16_f32" : "copy_rows_f32_bf16";
}

} // namespace

void RowCopy::add(metal::CommandGraph &graph, metal::MetalBuffer source,
                  RowRegion from, metal::MetalBuffer destination, RowRegion to,
                  uint32_t rows, uint32_t width) {
  if (!rows || !width || from.column + uint64_t{width} > from.stride ||
      to.column + uint64_t{width} > to.stride)
    throw std::invalid_argument("invalid row copy");
  requireBytes(source, regionBytes(from, rows, width), "row copy source");
  requireBytes(destination, regionBytes(to, rows, width), "row copy destination");
  const RowCopyParams params{rows,        width,     from.row,
                             from.stride, from.column, to.row,
                             to.stride,   to.column};
  // Four values per thread on a 2D (column-quad, row) grid.
  const uint64_t quads = (uint64_t{width} + 3) / 4;
  const uint64_t threads = std::min<uint64_t>(kThreads, quads);
  graph.add(copyKernel(from.element, to.element), {std::move(source), std::move(destination)},
            params, {(quads + threads - 1) / threads, rows, 1},
            {static_cast<uint32_t>(threads), 1, 1});
}

} // namespace splash::ops
