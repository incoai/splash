// diffusion::SparseAttention against its definition (diffusion/
// SparseAttention.hpp) in fp64, for every row of a sequence that ends in a
// video: over a share of its blocks of keys, of as many as fill words of their
// bits and of others, and over all of them, where it is plain attention, also of a
// video alone, whose first tile of keys is then one of summaries that all count for
// nothing. One
// head's rows attend those of a stretch of some frames' lines, the other's those
// of some places through time.
//
//   diffusion-sparse METALLIB
#include "DiffusionReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "diffusion/SparseAttention.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Diffusion.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace splash::diffusion;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::Matrix;
using splash::test::require;
using splash::test::sharedBuffer;

constexpr uint32_t kDimensions = DIFFUSION_ATTENTION_HEAD, kQueries = 64, kKeys = 32, kSamples = 32, kHeads = 2;

std::mt19937 random(11);

struct Case final {
  uint32_t others;  // rows before the video's
  uint32_t frames, height, width;
  float density;
  [[nodiscard]] uint32_t video() const { return frames * height * width; }
  [[nodiscard]] uint32_t rows() const { return others + video(); }
  // The rows of the blocks.
  [[nodiscard]] uint32_t first() const { return (others + kQueries - 1) / kQueries * kQueries; }
  [[nodiscard]] uint32_t last() const { return first() + (rows() - first()) / kQueries * kQueries; }
  // In the video's order, or through time.
  [[nodiscard]] std::vector<uint32_t> ordered(bool throughTime) const {
    std::vector<uint32_t> result;
    const auto add = [&](uint32_t row) {
      if (row >= first() && row < last()) result.push_back(row);
    };
    if (!throughTime)
      for (uint32_t row = 0; row < rows(); ++row) add(row);
    for (uint32_t x = 0, place = 0; throughTime && x < width; ++x)
      for (uint32_t j = 0; j < height; ++j, ++place)
        for (uint32_t i = 0; i < frames; ++i)
          add(others + ((place % 2 ? frames - 1 - i : i) * height + (x % 2 ? height - 1 - j : j)) * width + x);
    return result;
  }
};

// Rows near one of `centers` directions each, at random, `length` long.
Matrix grouped(const Matrix &centers, std::span<const uint32_t> groups, double length, double spread) {
  std::normal_distribution<double> normal;
  Matrix rows;
  for (const uint32_t group : groups)
    for (uint32_t i = 0; i < kDimensions; ++i)
      rows.push_back(float(__bf16(float(length / std::sqrt(kDimensions) *
                                        (centers[group * kDimensions + i] + spread * normal(random))))));
  return rows;
}

double dot(const double *a, const double *b) { return std::inner_product(a, a + kDimensions, b, 0.0); }

// One head's output [row][128] as the method is defined, of its queries, keys
// and values [row][128].
Matrix reference(const Case &c, const Matrix &q, const Matrix &k, const Matrix &v) {
  const uint32_t first = c.first(), last = c.last(), blocks = (last - first) / kQueries, keyBlocks = 2 * blocks,
                 taken = uint32_t(std::lround(c.density * float(keyBlocks)));
  const double scale = 1.0 / std::sqrt(double(kDimensions));
  Matrix anchor(kDimensions);
  for (size_t i = size_t{c.others} * kDimensions; i < q.size(); ++i) anchor[i % kDimensions] += q[i] / c.video();

  // Of an order: the rows of its blocks, the blocks' mean queries, summaries and
  // masses, and which blocks of keys each block of queries takes.
  struct Order final {
    std::vector<uint32_t> rows;
    Matrix queries, keys, values, masses;
    std::vector<std::vector<bool>> taken;
    double held = 0.0;
  } orders[2];
  for (Order &order : orders) {
    order.rows = c.ordered(&order == &orders[1]);
    order.queries.assign(blocks * kDimensions, 0.0);
    order.keys.assign(keyBlocks * kDimensions, 0.0);
    order.values = order.keys;
    for (uint32_t i = 0; i < order.rows.size(); ++i)
      for (uint32_t d = 0; d < kDimensions; ++d)
        order.queries[i / kQueries * kDimensions + d] += q[order.rows[i] * kDimensions + d] / kQueries;
    for (uint32_t block = 0; block < keyBlocks; ++block) {
      double total = 0.0, *const key = &order.keys[block * kDimensions];
      for (uint32_t i = 0; i < kKeys; ++i) {
        const size_t at = size_t{order.rows[block * kKeys + i]} * kDimensions;
        const double share = std::exp(dot(&k[at], anchor.data()) * scale);
        total += share;
        for (uint32_t d = 0; d < kDimensions; ++d) {
          key[d] += share * k[at + d];
          order.values[block * kDimensions + d] += share * v[at + d];
        }
      }
      for (uint32_t d = 0; d < kDimensions; ++d) key[d] /= total, order.values[block * kDimensions + d] /= total;
      order.masses.push_back(std::log(total) - dot(key, anchor.data()) * scale);
    }
    for (uint32_t block = 0; block < blocks; ++block) {
      std::vector<double> shares(keyBlocks);
      for (uint32_t key = 0; key < keyBlocks; ++key)
        shares[key] = std::exp(dot(&order.queries[block * kDimensions], &order.keys[key * kDimensions]) * scale +
                               order.masses[key]);
      std::vector<uint32_t> best(keyBlocks);
      std::iota(best.begin(), best.end(), 0u);
      std::ranges::stable_sort(best, std::greater{}, [&](uint32_t key) { return shares[key]; });
      std::vector<bool> takes(keyBlocks);
      double held = 0.0;
      for (uint32_t i = 0; i < taken; ++i) takes[best[i]] = true, held += shares[best[i]];
      order.taken.push_back(takes);
      for (uint32_t sample = 0; sample < kSamples; ++sample)
        if ((2 * sample + 1) * blocks / (2 * kSamples) == block)
          order.held += held / std::accumulate(shares.begin(), shares.end(), 0.0);
    }
  }
  const Order &order = orders[orders[1].held > orders[0].held];

  Matrix output(q.size());
  const auto attend = [&](uint32_t row, const std::vector<bool> *takes) {
    double *to = &output[size_t{row} * kDimensions], total = 0.0;
    const auto add = [&](const double *key, const double *value, double mass) {
      const double share = std::exp(dot(&q[size_t{row} * kDimensions], key) * scale + mass);
      total += share;
      for (uint32_t d = 0; d < kDimensions; ++d) to[d] += share * value[d];
    };
    const auto addRow = [&](uint32_t at) { add(&k[size_t{at} * kDimensions], &v[size_t{at} * kDimensions], 0.0); };
    for (uint32_t other = 0; other < c.rows(); ++other)
      if (!takes || other < first || other >= last) addRow(other);
    for (uint32_t block = 0; takes && block < keyBlocks; ++block) {
      if ((*takes)[block])
        for (uint32_t i = 0; i < kKeys; ++i) addRow(order.rows[block * kKeys + i]);
      else
        add(&order.keys[block * kDimensions], &order.values[block * kDimensions], order.masses[block]);
    }
    for (uint32_t d = 0; d < kDimensions; ++d) to[d] /= total;
  };
  for (uint32_t row = 0; row < c.rows(); ++row)
    if (row < first || row >= last) attend(row, nullptr);
  for (uint32_t i = 0; i < order.rows.size(); ++i) attend(order.rows[i], &order.taken[i / kQueries]);
  return output;
}

void check(MetalBackend &backend, const Case &c, Arithmetic arithmetic) {
  const VideoRows video{c.others, c.frames, c.height, c.width};
  const SparseAttention sparse(backend, kHeads, c.rows(), video);
  const uint32_t headRows = SparseAttention::headRows(c.rows(), video);
  const SelfAttention attention(backend, arithmetic, kHeads, headRows);
  const auto tensor = [&] { return sharedBuffer(backend, uint64_t{kHeads} * headRows * kDimensions * 2); };
  const MetalBuffer tensors[] = {tensor(), tensor(), tensor()};
  const MetalBuffer output = sharedBuffer(backend, uint64_t{kHeads} * c.rows() * kDimensions * 2);
  std::vector<Matrix> expected;
  for (uint32_t head = 0; head < kHeads; ++head) {
    // Rows of forty kinds, each with queries, keys and values of its own, by the
    // blocks of one order.
    constexpr uint32_t kinds = 40;
    std::vector<uint32_t> groups(c.rows());
    const std::vector<uint32_t> order = c.ordered(head);
    for (uint32_t i = 0; i < order.size(); ++i) groups[order[i]] = i / kQueries % kinds;
    const Matrix centers = splash::test::randomBf16(random, kinds * kDimensions, 1.0),
                 others = splash::test::randomBf16(random, kinds * kDimensions, 1.0);
    const Matrix of[] = {grouped(centers, groups, 11.0, 0.7), grouped(centers, groups, 11.0, 0.7),
                         grouped(others, groups, 11.0, 0.7)};
    for (size_t t = 0; t < 3; ++t)
      std::ranges::transform(of[t],
                             static_cast<__bf16 *>(tensors[t].contents()) + size_t{head} * headRows * kDimensions,
                             [](double value) { return __bf16(float(value)); });
    expected.push_back(reference(c, of[0], of[1], of[2]));
  }
  splash::metal::CommandGraph graph;
  sparse.add(graph, attention, {tensors[0], tensors[1], tensors[2], headRows}, tensor(), output, c.density);
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());

  double worst = 0.0;
  for (uint32_t head = 0; head < kHeads; ++head) {
    Matrix got(c.rows() * size_t{kDimensions});
    for (size_t row = 0; row < c.rows(); ++row)
      for (uint32_t d = 0; d < kDimensions; ++d)
        got[row * kDimensions + d] =
            float(static_cast<const __bf16 *>(output.contents())[(row * kHeads + head) * kDimensions + d]);
    const double error = splash::test::worstRow(got, expected[head], kDimensions).error;
    std::printf("  head %u: a row off by %.4f at most\n", head, error);
    if (!(error <= worst)) worst = error;
  }
  const bool int8 = arithmetic == Arithmetic::Int8;
  const std::string name = std::string(int8 ? "in int8" : "in bf16") + " of " + std::to_string(c.density) +
                           " of a video of " + std::to_string(c.frames) + " x " + std::to_string(c.height) + " x " +
                           std::to_string(c.width) + " after " + std::to_string(c.others) + " rows";
  const double allowed = int8 ? 0.015 : 0.005;
  std::printf("sparse attention %s: a row off by %.4f at most (allowed %.3f)\n", name.c_str(), worst, allowed);
  require(worst <= allowed, "sparse attention " + name + " differs from the reference's");
}

// More keys than a row's sums would hold in int8 at the greatest code, if all push
// them one way: those of the rows before the video and of 5 in 12 of its blocks, which
// are the ones that every row attends. All others point away, with values so that the
// mean of all is near zero.
void checkManyKeys(MetalBackend &backend, Arithmetic arithmetic) {
  const VideoRows video{20032, 240, 16, 32};
  const uint32_t rows = video.first + video.count(), headRows = SparseAttention::headRows(rows, video);
  constexpr float density = 5.0f / 12.0f;
  require(SparseAttention::takes(rows, video, density), "a video of many keys is not taken");
  const SelfAttention attention(backend, arithmetic, 1, headRows);
  const auto tensor = [&] { return sharedBuffer(backend, uint64_t{headRows} * kDimensions * 2); };
  const HeadTensors heads{tensor(), tensor(), tensor(), headRows};
  const Matrix direction = splash::test::randomBf16(random, kDimensions, 1.0);
  for (uint32_t row = 0; row < rows; ++row) {
    const float sign = row < video.first || (row - video.first) / kKeys % 12 < 5 ? 1.0f : -1.0f;
    for (uint32_t d = 0; d < kDimensions; ++d) {
      const size_t at = size_t{row} * kDimensions + d;
      static_cast<__bf16 *>(heads.queries.contents())[at] = __bf16(float(direction[d]));
      static_cast<__bf16 *>(heads.keys.contents())[at] = __bf16(sign * float(direction[d]));
      static_cast<__bf16 *>(heads.values.contents())[at] = __bf16(sign);
    }
  }
  const MetalBuffer output = sharedBuffer(backend, uint64_t{rows} * kDimensions * 2);
  splash::metal::CommandGraph graph;
  SparseAttention(backend, 1, rows, video).add(graph, attention, heads, tensor(), output, density);
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  double worst = 0.0;
  for (const __bf16 value : std::span(static_cast<const __bf16 *>(output.contents()), size_t{rows} * kDimensions))
    worst = std::max(worst, std::abs(double(float(value)) - 1.0));
  std::printf("sparse attention %s over %u keys that push one way: off by %.4f at most (allowed 0.015)\n",
              arithmetic == Arithmetic::Int8 ? "in int8" : "in bf16", video.first + video.count() / 12 * 5, worst);
  require(worst <= 0.015, "the sums of many keys are others");
}

// It takes a video of a block of queries or more, and of no more than it finds the
// greatest among.
void checkTaken() {
  const auto takes = [](uint32_t others, uint32_t frames, float density) {
    const VideoRows video{others, frames, 8, 8};
    return SparseAttention::takes(others + video.count(), video, density);
  };
  require(takes(64, 1, 0.2f) && !takes(63, 1, 0.2f), "a video of no whole block is taken, or one of a block is not");
  require(!takes(64, 1, 1.0f), "a video that attends all of itself is taken");
  require(takes(64, 2048, 0.2f) && !takes(64, 2049, 0.2f), "4,096 blocks of keys are not taken, or more are");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "usage: diffusion-sparse METALLIB");
      MetalBackend backend(argv[1]);
      requireTileLayout(backend);
      checkTaken();
      for (const Arithmetic arithmetic : {Arithmetic::Bf16, Arithmetic::Int8}) {
        if (arithmetic == Arithmetic::Int8 && !backend.capabilities().hasMatrixUnits()) continue;
        check(backend, {70, 4, 16, 32, 0.25f}, arithmetic);
        check(backend, {7, 5, 20, 29, 0.1f}, arithmetic);
        check(backend, {64, 7, 8, 16, 1.0f}, arithmetic);
        check(backend, {0, 4, 16, 32, 1.0f}, arithmetic);
        checkManyKeys(backend, arithmetic);
      }
      std::cout << "diffusion_sparse_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_sparse_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
