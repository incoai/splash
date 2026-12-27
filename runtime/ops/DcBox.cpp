#include "ops/DcBox.hpp"

#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace splash::ops {

void DcBox::addBuild(metal::CommandGraph &graph, metal::MetalBuffer pageTable, SplashKvLayer kvLayer,
                     const kv::Layout &layout, metal::MetalBuffer boxes, uint32_t firstPage, uint32_t pageCount) {
  if (!pageCount) return;
  const uint64_t bb = boxBytes(layout.headDimension);
  if (!bb || !layout.kvHeads) throw std::invalid_argument("unsupported DC-Box head dimension or KV heads");
  const uint64_t endPage = uint64_t{firstPage} + pageCount;
  requireBytes(pageTable, endPage * sizeof(SplashKvPage), "DC-Box page table");
  requireBytes(boxes, endPage * layout.kvHeads * bb, "DC-Box bounds");
  const char *kernel = nullptr;
  if (layout.format == kv::Format::Int8) {
    if (layout.headDimension == 128u) kernel = layout.inBlocks() ? "dc_box_build_q8_blocks_128" : "dc_box_build_q8_128";
    else kernel = layout.inBlocks() ? "dc_box_build_q8_blocks_256" : "dc_box_build_q8_256";
  } else if (layout.format == kv::Format::BFloat16) {
    kernel = layout.headDimension == 128u ? "dc_box_build_bf16_128" : "dc_box_build_bf16_256";
  } else if (layout.format == kv::Format::Nvfp4 && layout.headDimension == 256u) {
    kernel = "dc_box_build_nvfp4_256";
  } else {
    throw std::invalid_argument("unsupported DC-Box KV format");
  }
  const DcBoxBuildParams params{.kv = kvLayer,
                                .kv_heads = layout.kvHeads,
                                .head_dim = layout.headDimension,
                                .first_page = firstPage,
                                .page_count = pageCount,
                                .box_stride = layout.kvHeads};
  graph.add(kernel, {std::move(pageTable), std::move(boxes)}, params, {pageCount, layout.kvHeads, 1},
            {layout.headDimension, 1, 1});
}

void DcBox::addScore(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer boxes,
                     metal::MetalBuffer ubScores, metal::MetalBuffer midScores, uint32_t kvHeads,
                     uint32_t queryGroup, uint32_t headDim, uint32_t rows, uint32_t pages, uint32_t scoreStride) {
  if (!rows || !pages) return;
  const uint64_t bb = boxBytes(headDim);
  if (!bb || !kvHeads || !queryGroup || scoreStride < pages)
    throw std::invalid_argument("invalid DC-Box score parameters");
  requireBytes(queries, uint64_t{rows} * kvHeads * queryGroup * headDim * sizeof(uint16_t), "DC-Box queries");
  requireBytes(boxes, uint64_t{pages} * kvHeads * bb, "DC-Box bounds");
  requireBytes(ubScores, uint64_t{rows} * scoreStride * sizeof(float), "DC-Box UB scores");
  requireBytes(midScores, uint64_t{rows} * scoreStride * sizeof(float), "DC-Box midpoint scores");
  const DcBoxScoreParams params{.kv_heads = kvHeads,
                                .query_group = queryGroup,
                                .head_dim = headDim,
                                .rows = rows,
                                .pages = pages,
                                .score_stride = scoreStride,
                                .box_stride = kvHeads};
  const uint32_t groups = std::clamp((pages + 7u) / 8u, 1u, 128u);
  graph.add(headDim == 128u ? "dc_box_score_128" : "dc_box_score_256",
            {std::move(queries), std::move(boxes), std::move(ubScores), std::move(midScores)}, params,
            {groups, rows, 1}, {256u, 1, 1});
}

void DcBox::addSelect(metal::CommandGraph &graph, metal::MetalBuffer ubScores, metal::MetalBuffer midScores,
                      metal::MetalBuffer mask, uint32_t rows, uint32_t pages, uint32_t scoreStride,
                      uint32_t maskWords, uint32_t topUbPages, uint32_t topMidPages, uint32_t sinkPages,
                      uint32_t localPages) {
  if (!rows) return;
  if (!pages || scoreStride < pages || maskWords < (pages + 3u) / 4u)
    throw std::invalid_argument("invalid DC-Box select parameters");
  requireBytes(ubScores, uint64_t{rows} * scoreStride * sizeof(float), "DC-Box UB scores");
  requireBytes(midScores, uint64_t{rows} * scoreStride * sizeof(float), "DC-Box midpoint scores");
  requireBytes(mask, uint64_t{rows} * maskWords * sizeof(uint32_t), "DC-Box bitmap");
  const DcBoxSelectParams params{.rows = rows,
                                 .pages = pages,
                                 .score_stride = scoreStride,
                                 .mask_words = maskWords,
                                 .top_ub_pages = topUbPages,
                                 .top_mid_pages = topMidPages,
                                 .sink_pages = sinkPages,
                                 .local_pages = localPages};
  graph.add("dc_box_select", {std::move(ubScores), std::move(midScores), std::move(mask)}, params, {rows, 1, 1},
            {DC_BOX_SELECT_THREADS, 1, 1});
}

} // namespace splash::ops
