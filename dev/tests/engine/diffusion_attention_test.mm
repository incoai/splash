// The denoiser's attention in bf16 (attention_bf16.metal, or attention_alu.metal
// on a GPU without matrix units) against fp64: a few rows over the 37,000 keys of
// a long video, where a running sum has most to lose, in the cases that are hard
// for one. Past its keys a run holds what is not a number.
//
//   diffusion-attention METALLIB
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "diffusion/Attention.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Diffusion.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using splash::diffusion::Arithmetic;
using splash::diffusion::KeyCodes;
using splash::diffusion::SelfAttention;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::require;
using splash::test::sharedBuffer;

// Planes of all heads: two heads, or one of twice as many dimensions.
constexpr uint32_t kDimensions = DIFFUSION_ATTENTION_HEAD, kPlanes = 2;

std::mt19937 random(7);

struct Case final {
  std::string name;
  uint32_t rows, keys, before;
  // The score of key k of all, those before the rows' own first, which every row
  // gives it, about. Without it queries and keys are random.
  std::function<double(uint32_t)> score{};
  // Whether a row attends of the rows' own keys only those up to one of its own.
  bool ended = false;
  // The planes of a head.
  uint32_t planes = 1;
};

// [kPlanes][padded rows][kDimensions] in bf16.
struct Tensor final {
  Tensor(MetalBackend &backend, uint32_t count)
      : rows(std::max(count + 127, 128u) / 128 * 128),
        buffer(sharedBuffer(backend, uint64_t{kPlanes} * rows * kDimensions * 2)) {
    std::fill_n(static_cast<__bf16 *>(buffer.contents()), buffer.sizeBytes() / 2,
                __bf16(std::numeric_limits<float>::quiet_NaN()));
  }
  [[nodiscard]] __bf16 *row(uint32_t plane, uint32_t row) const {
    return static_cast<__bf16 *>(buffer.contents()) + (uint64_t{plane} * rows + row) * kDimensions;
  }
  uint32_t rows;
  MetalBuffer buffer;
};
struct Run final {
  Run(MetalBackend &backend, uint32_t count) : count(count), keys(backend, count), values(backend, count) {}
  [[nodiscard]] KeyCodes codes() const {
    KeyCodes codes;
    codes.rows = count, codes.headRows = keys.rows;
    codes.keys = keys.buffer, codes.values = values.buffer;
    return codes;
  }
  uint32_t count;
  Tensor keys, values;
};

void run(MetalBackend &backend, const Case &c) {
  std::normal_distribution<float> normal;
  const auto sign = [](uint32_t i) { return i % 2 ? 1.0f : -1.0f; };
  const Tensor queries(backend, c.keys);
  const Run before(backend, c.before), own(backend, c.keys);
  const MetalBuffer output = sharedBuffer(backend, uint64_t{c.rows} * kPlanes * kDimensions * 2),
                    ends = sharedBuffer(backend, c.keys * sizeof(uint32_t));
  for (uint32_t row = 0; row < c.rows; ++row)
    static_cast<uint32_t *>(ends.contents())[row] = c.ended ? c.keys - (c.rows - 1 - row) * 9 : c.keys;
  const double size = std::sqrt(double(kDimensions * c.planes));  // of a head's queries and keys
  for (uint32_t plane = 0; plane < kPlanes; ++plane) {
    for (uint32_t row = 0; row < c.rows; ++row)
      for (uint32_t i = 0; i < kDimensions; ++i)
        queries.row(plane, row)[i] =
            __bf16(c.score ? sign(i) * (1.0f + 0.1f * normal(random)) : 1.4f * normal(random));
    for (uint32_t k = 0; k < c.before + c.keys; ++k) {
      const Run &of = k < c.before ? before : own;
      const uint32_t row = k < c.before ? k : k - c.before;
      const float each = c.score ? float(c.score(k) / size) : 0.0f;
      for (uint32_t i = 0; i < kDimensions; ++i) {
        of.keys.row(plane, row)[i] = __bf16(c.score ? sign(i) * each : 1.4f * normal(random));
        of.values.row(plane, row)[i] = __bf16(normal(random));
      }
    }
  }

  const SelfAttention attention(backend, Arithmetic::Bf16, kPlanes / c.planes, queries.rows, c.planes);
  const KeyCodes prior = before.codes();
  splash::metal::CommandGraph graph;
  attention.addAttended(graph, {queries.buffer, own.keys.buffer, own.values.buffer, queries.rows}, 0, c.rows, output,
                        c.keys, c.ended ? ends : MetalBuffer{}, {.before = c.before ? &prior : nullptr});
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());

  double worst = 0.0;
  for (uint32_t row = 0; row < c.rows && !std::isnan(worst); ++row)
    for (uint32_t plane = 0; plane < kPlanes; ++plane) {
      const uint32_t count = c.before + static_cast<const uint32_t *>(ends.contents())[row];
      const auto rowOf = [&](Tensor Run::*tensor, uint32_t of, uint32_t k) {
        return k < c.before ? (before.*tensor).row(of, k) : (own.*tensor).row(of, k - c.before);
      };
      std::vector<double> scores(count), sums(kDimensions);
      // By all planes of the head.
      const uint32_t first = plane / c.planes * c.planes;
      for (uint32_t of = first; of < first + c.planes; ++of)
        for (uint32_t k = 0; k < count; ++k) {
          const __bf16 *query = queries.row(of, row), *key = rowOf(&Run::keys, of, k);
          for (uint32_t i = 0; i < kDimensions; ++i) scores[k] += double(float(query[i])) * float(key[i]);
        }
      const double greatest = std::ranges::max(scores);
      double total = 0.0;
      for (uint32_t k = 0; k < count; ++k) {
        const double share = std::exp((scores[k] - greatest) / size);
        const __bf16 *value = rowOf(&Run::values, plane, k);
        total += share;
        for (uint32_t i = 0; i < kDimensions; ++i) sums[i] += share * float(value[i]);
      }
      double error = 0.0, expected = 0.0;
      const __bf16 *got =
          static_cast<const __bf16 *>(output.contents()) + (uint64_t{row} * kPlanes + plane) * kDimensions;
      for (uint32_t i = 0; i < kDimensions; ++i) {
        error += std::pow(float(got[i]) - sums[i] / total, 2);
        expected += std::pow(sums[i] / total, 2);
      }
      if (const double relative = std::sqrt(error / expected); !(relative <= worst)) worst = relative;
    }
  // bf16 itself rounds a row by 0.0015 to 0.0025 of its size.
  constexpr double kAllowed = 0.004;
  std::printf("diffusion attention in bf16, %s: a row off by %.5f of its size at most (allowed %.3f)\n", c.name.c_str(),
              worst, kAllowed);
  require(worst <= kAllowed, "attention in bf16, " + c.name + ", differs from the reference");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "usage: diffusion-attention METALLIB");
      MetalBackend backend(argv[1]);
      constexpr uint32_t rows = 70, keys = 37'001;
      for (const uint32_t planes : {1u, 2u}) {
        const auto check = [&](Case c) {
          c.planes = planes;
          if (planes > 1) c.name += ", heads of 256";
          run(backend, c);
        };
        check({"random rows", rows, 4'099, 0});
        check({"random rows and keys before them", rows, 4'099, 300});
        check({"random rows up to ends of their own", rows, 4'099, 41, {}, true});
        check({"low scores up to ends of their own", rows, 4'099, 0, [](uint32_t k) { return -90.0 + 0.01 * k; }, true});
        check({"all keys alike", rows, keys, 0, [](uint32_t) { return 5.0; }});
        check({"nearly alike", rows, keys, 41, [](uint32_t k) { return 5.0 + 0.01 * (k * 7 % 11); }});
        // Shares of 2^-20 of the greatest, which together are 3% of a row.
        check({"one great key first and many small ones", rows, keys, 0,
                      [](uint32_t k) { return k ? 0.0 : 13.9; }});
        check({"many small keys and a great one last", rows, keys, 0,
                      [](uint32_t k) { return k == keys - 1 ? 9.0 : 0.0; }});
        check({"one key that takes nearly all", rows, keys, 0,
                      [](uint32_t k) { return k == 9'000 ? 30.0 : 0.0; }});
        check({"greater and greater scores", rows, keys, 0, [](uint32_t k) { return 60.0 * k / keys; }});
        check({"less and less", rows, keys, 0, [](uint32_t k) { return -60.0 * k / keys; }});
        // As far down as a row's power of two has to go.
        check({"scores far below 0", rows, 4'099, 41, [](uint32_t) { return -1e6; }});
        check({"some much farther than others", rows, 4'099, 0, [](uint32_t k) { return k % 3 ? -4e6 : -2e6; }});
        check({"keys before that count for nothing", rows, 4'099, 41,
                      [](uint32_t k) { return k < 41 ? -90.0 : 90.0; }});
        check({"keys before that count alone", rows, 4'099, 41,
                      [](uint32_t k) { return k < 41 ? 90.0 : -90.0; }});
      }
      std::cout << "diffusion_attention_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_attention_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
