#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "ops/SparseSelect.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::ops::SparseSelect;
using namespace splash::test;

void checkRows(MetalBackend &backend, uint32_t first, uint32_t rows, uint32_t count, bool tied, bool sharded = false) {
  const uint32_t stride = first + rows + 3;
  const auto scores = sharedBuffer(backend, uint64_t{rows} * stride * sizeof(float));
  const auto selected = sharedBuffer(backend, uint64_t{rows} * count * sizeof(uint32_t));
  const auto scratch = sharded ? sharedBuffer(backend, SparseSelect::scratchBytes(rows, count))
                               : splash::metal::MetalBuffer{};
  auto *values = static_cast<float *>(scores.contents());
  const auto *indices = static_cast<const uint32_t *>(selected.contents());
  std::mt19937 rng(481);
  for (uint32_t row = 0; row < rows; ++row) {
    auto *s = values + row * stride;
    const uint32_t end = first + row + 1;
    for (uint32_t i = 0; i < end; ++i)
      s[i] = tied ? (i % 2 ? 0.0F : -0.0F) : float(int(rng() % 8191) - 7000);
    if (!tied) {
      s[0] = 9000.0F;
      s[end - 1] = 8000.0F;
    }
    std::fill(s + end, s + stride, 10000.0F);
  }

  CommandGraph graph;
  SparseSelect::add(graph, scores, selected, rows, {first, stride, count, 1, 0}, scratch);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  for (uint32_t row = 0; row < rows; ++row) {
    const auto *s = values + row * stride;
    std::vector<uint32_t> expected(first + row + 1);
    std::iota(expected.begin(), expected.end(), 0u);
    std::partial_sort(expected.begin(), expected.begin() + count, expected.end(), [&](uint32_t a, uint32_t b) {
      return s[a] == s[b] ? a < b : s[a] > s[b];
    });
    expected.resize(count);
    std::sort(expected.begin(), expected.end());
    for (uint32_t i = 0; i < count; ++i) {
      const auto got = indices[row * count + i];
      if (expected[i] != got)
        throw std::runtime_error("row " + std::to_string(row) + " at position " + std::to_string(first + row) +
                                 " selected key " + std::to_string(got) + " at index " + std::to_string(i) +
                                 ", expected " + std::to_string(expected[i]));
    }
  }
}

void bounds(MetalBackend &backend) {
  const std::array extents{BufferExtent{0, (12 + 9) * sizeof(float), sizeof(float), "sparse scores"},
                           BufferExtent{1, 2 * 4 * sizeof(uint32_t), sizeof(uint32_t), "sparse positions"}};
  requireExtents(backend, extents, [](CommandGraph &graph, const auto &buffers) {
    SparseSelect::add(graph, buffers[0], buffers[1], 2, {7, 12, 4, 1, 0});
  });
  for (const auto p : {SparseSelectParams{7, 8, 4, 1, 0}, {7, 12, 9, 1, 0}, {7, 12, 0, 1, 0},
                       {UINT32_MAX, UINT32_MAX, 1, 1, 0}}) {
    CommandGraph refused;
    rejects([&] { SparseSelect::add(refused, {}, {}, 2, p); }, "invalid sparse selection range",
            "invalid selection encoded");
    require(refused.empty(), "invalid selection left a dispatch");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: sparse-select METALLIB");
    MetalBackend backend(argv[1]);
    bounds(backend);
    checkRows(backend, 0, 7, 1, false);
    checkRows(backend, 2047, 19, 2048, false);
    checkRows(backend, 8191, 3, 2048, true);
    checkRows(backend, 1048574, 2, 2048, false);
    checkRows(backend, 16384, 4, 2048, false, true);
    checkRows(backend, 16384, 3, 2048, true, true);
    checkRows(backend, 1048574, 2, 2048, false, true);
    std::cout << "sparse selection passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
