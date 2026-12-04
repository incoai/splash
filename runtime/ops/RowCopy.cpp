#include "ops/RowCopy.hpp"

#include "metal/abi/RowCopy.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;

// The bytes from a buffer's start to the end of `rows` rows of `width`
// values of `region`, which the copy reads or writes.
uint64_t regionBytes(RowRegion region, uint32_t rows, uint32_t width) {
  return rowBytes(uint64_t{region.row} + rows, region.stride, uint64_t{region.column} + width, 2);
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
  // One thread per value.
  graph.add("copy_rows_bf16", {std::move(source), std::move(destination)},
            params, {(uint64_t{rows} * width + kThreads - 1) / kThreads, 1, 1},
            {kThreads, 1, 1});
}

// 功能：将分组主序 bf16 缓冲 [groups][groupRowStride][groupWidth] 的前 rows 行单次拼装至行主序输出；
//      当 groupWidth 为 8 的倍数时启用 16 字节合并读写向量核。
// 参数：graph 计算图；source 分组主序输入；destination 行主序输出；groups 分组数；
//      rows 有效行数；groupRowStride 每组行步长（>= rows）；groupWidth 单组列宽。
// 返回值：无。
void RowCopy::addJoinGroups(metal::CommandGraph &graph, metal::MetalBuffer source,
                            metal::MetalBuffer destination, uint32_t groups,
                            uint32_t rows, uint32_t groupRowStride,
                            uint32_t groupWidth) {
  if (!groups || !rows || !groupWidth || groupRowStride < rows)
    throw std::invalid_argument("invalid join groups");
  requireBytes(source, uint64_t{groups} * groupRowStride * groupWidth * 2,
               "join groups source");
  requireBytes(destination, uint64_t{rows} * groups * groupWidth * 2,
               "join groups destination");
  const JoinGroupsParams params{groups, rows, groupRowStride, groupWidth};
  if (groupWidth % 8 == 0) {
    const uint64_t vectors = uint64_t{rows} * groups * (groupWidth / 8);
    graph.add("join_groups_bf16_vec8", {std::move(source), std::move(destination)},
              params, {(vectors + kThreads - 1) / kThreads, 1, 1},
              {kThreads, 1, 1});
    return;
  }
  const uint64_t values = uint64_t{rows} * groups * groupWidth;
  graph.add("join_groups_bf16", {std::move(source), std::move(destination)},
            params, {(values + kThreads - 1) / kThreads, 1, 1},
            {kThreads, 1, 1});
}

} // namespace splash::ops
