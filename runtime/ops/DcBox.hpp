#pragma once

// Universal DC-Box sound per-page key bounding-box operator for dense GQA KV spilling.

#include "metal/CommandGraph.hpp"
#include "metal/abi/DcBox.h"
#include "ops/PagedKv.hpp"

#include <cstdint>

namespace splash::ops {

struct DcBox final {
  [[nodiscard]] static constexpr uint64_t boxBytes(uint32_t headDim) noexcept {
    return headDim == 128u ? sizeof(DcBox128) : headDim == 256u ? sizeof(DcBox256) : 0u;
  }

  static void addBuild(metal::CommandGraph &graph, metal::MetalBuffer pageTable, SplashKvLayer kvLayer,
                       const kv::Layout &layout, metal::MetalBuffer boxes, uint32_t firstPage, uint32_t pageCount);

  static void addScore(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer boxes,
                       metal::MetalBuffer ubScores, metal::MetalBuffer midScores, uint32_t kvHeads,
                       uint32_t queryGroup, uint32_t headDim, uint32_t rows, uint32_t pages, uint32_t scoreStride);

  static void addSelect(metal::CommandGraph &graph, metal::MetalBuffer ubScores, metal::MetalBuffer midScores,
                        metal::MetalBuffer mask, uint32_t rows, uint32_t pages, uint32_t scoreStride,
                        uint32_t maskWords, uint32_t topUbPages, uint32_t topMidPages,
                        uint32_t sinkPages = DC_BOX_SINK_PAGES, uint32_t localPages = DC_BOX_LOCAL_PAGES);
};

} // namespace splash::ops
