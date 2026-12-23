#include "diffusion/SparseAttention.hpp"

#include "metal/abi/Diffusion.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;

constexpr uint32_t kQueries = DIFFUSION_SPARSE_QUERIES, kKeys = DIFFUSION_SPARSE_KEYS;

// Where a sequence's blocks and their summaries lie.
struct Places final {
  Places(uint32_t rows, const VideoRows &video)
      : first(tiles(video.first, kQueries) * kQueries), blocks(rows > first ? (rows - first) / kQueries : 0),
        summary(tiles(rows, kKeys) * kKeys), summaries(tiles(2 * blocks, kKeys) * kKeys) {}
  // The blocks of keys that a block of queries takes.
  [[nodiscard]] uint32_t taken(float density) const {
    return std::clamp(static_cast<uint32_t>(std::lround(density * float(2 * blocks))), 1u, 2 * blocks);
  }
  uint32_t first, blocks, summary, summaries;
};

// The bytes of each tensor of the workspace.
struct Workspace final {
  Workspace(uint64_t heads, uint32_t rows, const VideoRows &video) {
    const uint64_t blocks = Places(rows, video).blocks;
    order = uint64_t{DIFFUSION_SPARSE_ORDERS} * SparseAttention::headRows(rows, video) * sizeof(uint32_t);
    orders = heads * sizeof(uint32_t);
    queries = DIFFUSION_SPARSE_ORDERS * heads * blocks * DIFFUSION_ATTENTION_HEAD * sizeof(uint16_t);
    anchors = heads * DIFFUSION_ATTENTION_HEAD * sizeof(float);
    masses = DIFFUSION_SPARSE_ORDERS * heads * 2 * blocks * sizeof(float);
    shares = DIFFUSION_SPARSE_ORDERS * heads * DIFFUSION_SPARSE_SAMPLES * sizeof(float);
    routes = heads * blocks * tiles(2 * blocks, 32) * sizeof(uint32_t);
  }
  uint64_t order, orders, queries, anchors, masses, shares, routes;
};

} // namespace

uint32_t SparseAttention::keys(uint32_t rows, const VideoRows &video, float density) noexcept {
  const Places p(rows, video);
  return rows - (2 * p.blocks - p.taken(density)) * kKeys + 2 * p.blocks;
}

bool SparseAttention::takes(uint32_t rows, const VideoRows &video, float density) noexcept {
  const uint32_t blocks = 2 * Places(rows, video).blocks;
  return density < 1.0f && blocks && blocks <= DIFFUSION_SPARSE_BLOCKS;
}

uint32_t SparseAttention::headRows(uint32_t rows, const VideoRows &video) noexcept {
  const Places p(rows, video);
  return ops::DenseAttention::paddedKeys(p.summary + DIFFUSION_SPARSE_ORDERS * p.summaries);
}

uint64_t SparseAttention::workspaceBytes(uint32_t heads, uint32_t rows, const VideoRows &video) noexcept {
  const Workspace w(heads, rows, video);
  return w.order + w.orders + w.queries + w.anchors + w.masses + w.shares + w.routes;
}

SparseAttention::SparseAttention(metal::MetalBackend &backend, uint32_t heads, uint32_t rows, const VideoRows &video)
    : backend_(&backend), heads_(heads), rows_(rows), headRows_(headRows(rows, video)), video_(video) {
  const Places p(rows, video);
  if (video.first + video.count() != rows || !p.blocks || 2 * p.blocks > DIFFUSION_SPARSE_BLOCKS)
    throw std::invalid_argument("a sparse attention takes sequences that end in a video of " +
                                std::to_string(kQueries) + " to " + std::to_string(DIFFUSION_SPARSE_BLOCKS * kKeys) +
                                " rows");
  const Workspace w(heads, rows, video);
  const auto allocate = [&](uint64_t bytes, const char *label,
                            metal::BufferStorage storage = metal::BufferStorage::Private) {
    return backend.allocateBuffer(bytes, storage, label);
  };
  order_ = allocate(w.order, "attention orders", metal::BufferStorage::Shared);
  orders_ = allocate(w.orders, "attention order of a head");
  queries_ = allocate(w.queries, "attention block queries");
  anchors_ = allocate(w.anchors, "attention anchors");
  masses_ = allocate(w.masses, "attention summary masses");
  shares_ = allocate(w.shares, "attention order shares");
  routes_ = allocate(w.routes, "attention routes");

  const std::span<uint32_t> table(static_cast<uint32_t *>(order_.contents()), DIFFUSION_SPARSE_ORDERS * headRows_);
  std::ranges::fill(table, DIFFUSION_NO_ROW);
  for (uint32_t order = 0; order < DIFFUSION_SPARSE_ORDERS; ++order) {
    const auto places = table.subspan(size_t{order} * headRows_, headRows_);
    std::iota(places.begin(), places.begin() + rows, 0u);
    // Those of the order come where the sequence ends.
    std::iota(places.begin() + p.summary, places.begin() + p.summary + 2 * p.blocks, p.summary + order * p.summaries);
  }
  // Through time: the rows of a place of the picture one after another, and those
  // of the place beside it backwards, down a column and up the next.
  uint32_t *next = &table[headRows_ + p.first];
  const uint32_t last = p.first + p.blocks * kQueries;
  for (uint32_t place = 0; place < video.width * video.height; ++place) {
    const uint32_t x = place / video.height, down = place % video.height, y = x % 2 ? video.height - 1 - down : down;
    for (uint32_t i = 0; i < video.frames; ++i) {
      const uint32_t frame = place % 2 ? video.frames - 1 - i : i,
                     row = video.first + (frame * video.height + y) * video.width + x;
      if (row >= p.first && row < last) *next++ = row;
    }
  }
}

void SparseAttention::add(metal::CommandGraph &graph, const SelfAttention &attention, const HeadTensors &heads,
                          const MetalBuffer &spare, const MetalBuffer &output, float density) const {
  const Places p(rows_, video_);
  const uint32_t blocks = 2 * p.blocks;
  const DiffusionSparseParams params{
      .rows = rows_,
      .heads = heads_,
      .head_rows = headRows_,
      .scale = scoreScale(DIFFUSION_ATTENTION_HEAD),
      .first = p.first,
      .blocks = p.blocks,
      .taken = p.taken(density),
      .summary = p.summary,
      // The keys that it takes may all push a sum one way.
      .greatest_share = greatestShare(keys(rows_, video_, density), 127.0f)};
  const metal::DispatchSize aThreadADimension{DIFFUSION_ATTENTION_HEAD, 1, 1};
  graph.add("diffusion_sparse_queries", {heads.queries, order_, queries_}, params,
            {p.blocks, heads_, DIFFUSION_SPARSE_ORDERS}, aThreadADimension);
  graph.add("diffusion_sparse_anchors", {queries_, anchors_}, params, {heads_, 1, 1}, aThreadADimension);
  graph.add("diffusion_sparse_summaries", {heads.keys, heads.values, order_, anchors_, masses_}, params,
            {blocks, heads_, DIFFUSION_SPARSE_ORDERS}, aThreadADimension);
  const auto route = [&](uint32_t asked, uint32_t sequences, bool sampling) {
    graph.add("diffusion_sparse_routes", {queries_, heads.keys, masses_, orders_, routes_, shares_}, params,
              {uint64_t{tiles(asked, DIFFUSION_SPARSE_ROUTED)} * sequences, 1, 1},
              {DIFFUSION_SPARSE_ROUTED * 32, 1, 1});
    graph.specialize({{DIFFUSION_SPARSE_CONSTANT_SAMPLING, sampling}});
  };
  route(DIFFUSION_SPARSE_SAMPLES, DIFFUSION_SPARSE_ORDERS * heads_, true);
  graph.add("diffusion_sparse_orders", {shares_, orders_}, params, {heads_, 1, 1}, {DIFFUSION_SPARSE_SAMPLES, 1, 1});
  route(p.blocks, heads_, false);

  // The rows at the places of the orders: as codes, or in bf16 themselves, each
  // tensor where the one before it was.
  const metal::DispatchSize blockGrid{uint64_t{p.blocks} * heads_, 1, 1},
      blockThreads{kQueries / DIFFUSION_ATTENTION_QUERIES * 32, 1, 1};
  HeadTensors placed = heads;
  if (attention.arithmetic() == Arithmetic::Int8) {
    attention.addCodes(graph, heads, rows_, {}, {order_, orders_, p.summary + DIFFUSION_SPARSE_ORDERS * p.summaries});
    metal::BufferList buffers = attention.codes(output);
    for (const MetalBuffer &buffer : {masses_, routes_, order_, orders_}) buffers.push_back(buffer);
    graph.add("diffusion_sparse_attention_int8", std::move(buffers), params, blockGrid, blockThreads);
  } else {
    ops::requireBytes(spare, heads.keys.sizeBytes(), "attention places");
    placed = {heads.values, spare, heads.keys, headRows_};
    const auto place = [&](const MetalBuffer &rows, const MetalBuffer &places) {
      graph.add("diffusion_sparse_places", {rows, order_, orders_, places}, params,
                {tiles(p.summary + p.summaries, kKeys), heads_, 1});
    };
    place(heads.keys, placed.keys);
    place(heads.values, placed.values);
    place(heads.queries, placed.queries);
    graph.add("diffusion_sparse_attention_bf16",
              {placed.queries, placed.keys, placed.values, masses_, routes_, order_, orders_, output}, params,
              blockGrid, blockThreads);
  }
  // The rows around the blocks.
  const uint32_t last = p.first + p.blocks * kQueries;
  const auto rest = [&](uint32_t first, uint32_t count) {
    if (!count) return;
    const uint64_t bytes = uint64_t{first} * heads_ * DIFFUSION_ATTENTION_HEAD * 2;
    attention.addAttended(graph, placed, first, count, backend_->view(output, bytes, output.sizeBytes() - bytes),
                          rows_);
  };
  rest(0, p.first);
  rest(last, rows_ - last);
}

} // namespace splash::diffusion
