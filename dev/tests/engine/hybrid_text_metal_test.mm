#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/abi/BlockIndexer.h"
#include "metal/abi/LatentExperts.h"
#include "model/Bfloat16.hpp"
#include "ops/SparseSelect.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>

namespace {

using namespace splash::test;
using namespace splash::metal;
using splash::model::roundBfloat16;
using splash::model::widenBfloat16;

MetalBuffer zeros(MetalBackend &backend, uint64_t bytes) {
  auto b = sharedBuffer(backend, bytes);
  std::fill_n(static_cast<uint8_t *>(b.contents()), bytes, 0);
  return b;
}

uint16_t *bits(MetalBuffer b) { return static_cast<uint16_t *>(b.contents()); }

// The last dense row and nine sparse rows span two pages. Only the newest
// key and token zero carry nonzero values. A future key must never win.
void pagedAttention(MetalBackend &backend) {
  constexpr uint32_t first = SPARSE_KEYS - 1, rows = 10, end = first + rows;
  constexpr uint32_t page = SPLASH_TARGET_KV_BLOCK_TOKENS;
  constexpr uint32_t count = (end + page - 1) / page;
  constexpr uint32_t width = SPARSE_MQA_WIDTH, query = SPARSE_QUERY_HEADS * width;
  constexpr uint32_t index = SPARSE_INDEX_WIDTH;
  const auto pages = sharedBuffer(backend, count * 4);
  auto *table = static_cast<uint32_t *>(pages.contents());
  for (uint32_t i = 0; i < count; ++i) table[i] = count - i - 1;
  const auto indexQ = zeros(backend, rows * SPARSE_INDEX_HEADS * index * 2);
  const auto heads = zeros(backend, rows * SPARSE_INDEX_HEADS * 2);
  const auto indexK = zeros(backend, count * page * index * 2);
  const auto keys = zeros(backend, count * page * width * 2);
  const auto values = zeros(backend, count * page * width * 2);
  const auto freshK = zeros(backend, rows * width * 2);
  const auto freshV = zeros(backend, rows * width * 2);
  const auto freshIndex = zeros(backend, rows * index * 2);
  const auto q = zeros(backend, rows * query * 2);
  const auto scores = sharedBuffer(backend, rows * end * 4);
  const auto positions = sharedBuffer(backend, rows * SPARSE_KEYS * 4);
  const auto out = sharedBuffer(backend, rows * query * 2);

  bits(indexK)[table[0] * page * index] = roundBfloat16(32);
  bits(values)[table[0] * page * width] = roundBfloat16(2048);
  for (uint32_t r = 0; r < rows; ++r) {
    bits(heads)[r * SPARSE_INDEX_HEADS] = roundBfloat16(1);
    bits(indexQ)[r * SPARSE_INDEX_HEADS * index] = roundBfloat16(1);
    bits(freshIndex)[r * index] = roundBfloat16(r + 1);
    bits(freshK)[r * width] = roundBfloat16(2 * (r + 1));
    bits(freshV)[r * width + 1] = roundBfloat16(r + 1);
    for (uint32_t h = 1; h < SPARSE_QUERY_HEADS; ++h)
      bits(q)[r * query + h * width] = roundBfloat16(128);
  }
  CommandGraph graph;
  auto store = [&](MetalBuffer x, MetalBuffer y, uint32_t dimension) {
    graph.add("sparse_round", {x, y, pages}, SparseRows{first, rows, dimension},
              {rows * dimension / 128, 1, 1}, {128, 1, 1});
  };
  store(freshK, keys, width);
  store(freshV, values, width);
  store(freshIndex, indexK, index);
  const SparseRows range{first, rows, end};
  graph.add("sparse_token_scores", {indexQ, indexK, heads, scores, pages}, range,
            {(end + BLOCK_INDEXER_SCORE_BLOCKS - 1) / BLOCK_INDEXER_SCORE_BLOCKS,
             (rows + BLOCK_INDEXER_SCORE_ROWS - 1) / BLOCK_INDEXER_SCORE_ROWS, 1},
            {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
  splash::ops::SparseSelect::add(graph, scores, positions, rows, {first, end, SPARSE_KEYS});
  graph.add("sparse_mqa", {q, keys, values, positions, out, pages}, range, {SPARSE_QUERY_HEADS, rows, 1}, {32, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  for (uint32_t r = 0; r < rows; ++r) {
    require(bits(out)[r * query] == roundBfloat16(1), "lost the first key through a page remap");
    for (uint32_t h = 1; h < SPARSE_QUERY_HEADS; ++h)
      require(bits(out)[r * query + h * width + 1] == roundBfloat16(r + 1), "wrong last causal key");
  }
}

// Compare the batched and one-row projections with different routes per
// token, partially filled tiles and repeated use of each expert.
void groupedExperts(MetalBackend &backend) {
  constexpr uint32_t rows = 131, routes = rows * LATENT_ROUTES, experts = 19;
  constexpr size_t elements = experts * LATENT_WIDTH * LATENT_HIDDEN;
  std::mt19937 rng(1701);
  const auto codes = sharedBuffer(backend, elements / 2);
  const auto scales = sharedBuffer(backend, elements / 32);
  const auto ids = sharedBuffer(backend, routes * 4);
  const auto grouped = sharedBuffer(backend, (1 + routes + LATENT_EXPERTS * 16) * 4);
  for (uint32_t i = 0; i < elements / 2; ++i) static_cast<uint8_t *>(codes.contents())[i] = rng();
  for (uint32_t i = 0; i < elements / 32; ++i) static_cast<uint8_t *>(scales.contents())[i] = 118 + rng() % 3;
  for (uint32_t i = 0; i < routes; ++i) static_cast<uint32_t *>(ids.contents())[i] = rng() % experts;
  for (const bool expand : {true, false}) {
    const uint32_t n = expand ? rows * LATENT_WIDTH : routes * LATENT_HIDDEN;
    const uint32_t width = expand ? LATENT_HIDDEN : LATENT_WIDTH;
    const auto x = sharedBuffer(backend, n * 2);
    const auto expected = sharedBuffer(backend, routes * width * 2);
    const auto actual = sharedBuffer(backend, routes * width * 2);
    for (uint32_t i = 0; i < n; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16);
    CommandGraph graph;
    graph.add("latent_group", {ids, grouped}, routes, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
    graph.add(expand ? "latent_expand" : "latent_contract", {x, codes, scales, ids, expected}, {width / 8, routes, 1});
    graph.add(expand ? "latent_expand_batch" : "latent_contract_batch", {x, codes, scales, ids, grouped, actual},
              {width / 64, routes / 16 + LATENT_EXPERTS, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *a = bits(actual), *b = bits(expected);
    for (uint32_t i = 0; i < routes * width; ++i)
      require(a[i] == b[i], "grouped expert differs from one-row projection");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: hybrid-text METALLIB");
    MetalBackend backend(argv[1]);
    pagedAttention(backend);
    groupedExperts(backend);
    std::cout << "paged attention and grouped experts passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
