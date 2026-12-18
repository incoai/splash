// Compare Nano's Q8 prefill policy with dequantizing inside every 64-row
// tile. Counts include the predictor cache and sparse index projections.
// make benchmark-nano-q8 NANO_Q8_ARGS="8192 8"  (rows, timed rounds)
#include "metal/abi/LatentExperts.h"
#include "model/Bfloat16.hpp"
#include "ops/HybridText.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace splash::metal;
using splash::model::roundBfloat16;

struct Shape {
  uint32_t inputs, outputs, calls;
};
constexpr Shape shapes[] = {
    {3072, 18560, 32}, {1536, 3072, 32}, {3072, 4096, 36}, {4096, 3072, 36},
    {3072, 768, 28},   {768, 3072, 28},  {3072, 12288, 4}, {12288, 3072, 4},
    {3072, 256, 18},   {3072, 512, 8},   {3072, 128, 9},   {6144, 3072, 1},
};

uint32_t number(std::string_view s, uint32_t limit) {
  uint32_t n = 0;
  auto end = s.data() + s.size();
  auto parsed = std::from_chars(s.data(), end, n);
  if (parsed.ec != std::errc{} || parsed.ptr != end || !n || n > limit)
    throw std::invalid_argument("invalid row or round count");
  return n;
}

double median(std::vector<double> &values) {
  std::sort(values.begin(), values.end());
  return (values[(values.size() - 1) / 2] + values[values.size() / 2]) * 0.5;
}
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 2 || argc > 4)
        throw std::invalid_argument("usage: nano-q8 METALLIB [rows 32..8192] [even rounds 2..100]");
      const auto rows = argc > 2 ? number(argv[2], 8192) : 8192u;
      const auto rounds = argc > 3 ? number(argv[3], 100) : 8u;
      if (rows < 32 || rounds % 2) throw std::invalid_argument("need at least 32 rows and even rounds");
      MetalBackend backend(argv[1]);
      splash::ops::HybridText text(backend, 8192, 131072);
      const auto padded = splash::ops::DenseLinear::paddedRows(rows);
      auto buffer = [&](uint64_t size) { return backend.allocateBuffer(size, BufferStorage::Shared, "Q8 benchmark"); };
      std::mt19937 rng(1312);
      std::array<double, 2> totals{};
      std::printf("%u rows, %u rounds, median GPU microseconds per projection\n", rows, rounds);
      std::printf("inputs outputs calls     tiled    policy\n");
      for (auto [k, n, calls] : shapes) {
        const auto x = buffer(padded * k * 2), codes = buffer(n * k), scales = buffer(n * k / 16);
        const auto ref = buffer(rows * n * 2), out = buffer(rows * n * 2);
        auto *input = static_cast<uint16_t *>(x.contents());
        auto *weights = static_cast<int8_t *>(codes.contents());
        auto *scale = static_cast<uint16_t *>(scales.contents());
        for (uint32_t i = 0; i < padded * k; ++i)
          input[i] = roundBfloat16(float(int(rng() % 4096) - 2048) / 1024);
        for (uint32_t i = 0; i < n * k; ++i) weights[i] = int(rng() % 255) - 127;
        for (uint32_t i = 0; i < n * k / 32; ++i) scale[i] = roundBfloat16(float(rng() % 1000) / 65536);

        CommandGraph tiled, policy;
        tiled.add("text_project_q8_m64", {x, codes, scales, ref}, TextProjectionParams{k, n, rows},
                  {n / 64, padded / 64, 1}, {128, 1, 1});
        text.project(policy, {codes, n, k, scales}, x, out, rows);
        auto time = [&](unsigned i) {
          return backend.submitCommandAsync((i ? policy : tiled).dispatches()).wait().gpuSeconds * 1e6;
        };
        time(0);
        time(1);
        std::array<std::vector<double>, 2> samples;
        for (uint32_t r = 0; r < rounds; ++r)
          for (auto i : {r % 2, 1 - r % 2}) samples[i].push_back(time(i));
        const auto *expected = static_cast<const uint16_t *>(ref.contents());
        if (!std::equal(expected, expected + rows * n, static_cast<const uint16_t *>(out.contents())))
          throw std::runtime_error("Q8 output differs from tiled projection");
        std::printf("%6u %7u %5u", k, n, calls);
        for (unsigned i = 0; i < 2; ++i) {
          const auto us = median(samples[i]);
          std::printf(" %9.1f", us);
          totals[i] += us * calls;
        }
        std::printf("\n");
      }
      std::printf("Weighted GPU ms: tiled %.2f, policy %.2f (%+.2f%%)\n", totals[0] / 1000,
                  totals[1] / 1000, 100 * (totals[1] / totals[0] - 1));
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "nano-q8: " << error.what() << '\n';
      return 1;
    }
  }
}
