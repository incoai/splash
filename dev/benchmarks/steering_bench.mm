// Paired measurements of the production Splash steering paths. No model or server.
// Arguments: METALLIB EVEN_PAIRS BLOCK [WIDTH]. One timed command = 36 ordered stacks.
#import <Foundation/Foundation.h>
#include "metal/abi/Steering.h"
#include "ops/Steering.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace splash;
using Clock = std::chrono::steady_clock;
using ops::Steering;
constexpr uint32_t kStacks = 36;
struct Shape {
  bool fp32;
  uint32_t rows, count;
  std::string_view mix;
};

int number(std::string_view text, int low, int high) {
  int result = 0;
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), result);
  if (ec != std::errc{} || end != text.data() + text.size() || result < low || result > high)
    throw std::invalid_argument("argument outside range");
  return result;
}

double us(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

void run(metal::MetalBackend &backend, Shape s, int block, int pairs, uint32_t width) {
  const size_t elements = s.rows * width;
  const size_t bytes = elements * (s.fp32 ? 4 : 2);
  auto allocate = [&](size_t n) {
    return backend.allocateBuffer(n, metal::BufferStorage::Shared, "steer-bench");
  };
  auto x = allocate(bytes);
  std::vector<uint32_t> seed(bytes / 4), reference(bytes / 4);
  std::mt19937 rng(1701);
  // Binary fractions exactly representable in both storage types.
  for (size_t j = 0; j < elements; ++j) {
    const float value = (int(rng() % 255) - 127) / 128.f;
    if (s.fp32) seed[j] = std::bit_cast<uint32_t>(value);
    else seed[j / 2] |= (std::bit_cast<uint32_t>(value) >> 16) << (16 * (j % 2));
  }
  std::vector<Steering::Direction> directions;
  for (unsigned i = 0; i < s.count; ++i) {
    auto d = allocate(2 * width);
    auto *data = static_cast<uint16_t *>(d.contents());
    for (unsigned j = 0; j < width; ++j)
      data[j] = std::bit_cast<uint32_t>((rng() & 1 ? 1.f : -1.f) / std::sqrt(float(width))) >> 16;
    const bool proj = s.mix == "project" || (s.mix == "mixed" && i % 2 == 0);
    directions.push_back({std::move(d), proj ? .25f : 0.f, proj ? 0.f : .125f});
  }
  metal::CommandGraph empty;
  Steering::add(empty, x, directions.front().buffer, s.rows, width, 0, 0, s.fp32);
  if (!empty.dispatches().empty()) throw std::runtime_error("zero control dispatched");
  for (int pair = -4; pair < pairs; ++pair) {
    const bool first = (pair + block) % 2 != 0;
    for (int position = 0; position < 2; ++position) @autoreleasepool {
      const bool fused = first != bool(position);
      const uint32_t stacks = pair == -4 ? 1 : kStacks;
      const uint32_t commands = stacks * (fused ? 1 : s.count);
      std::memcpy(x.contents(), seed.data(), bytes);
      const auto begin = Clock::now();
      metal::CommandGraph graph(commands);
      for (unsigned j = 0; j < stacks; ++j) {
        if (fused) Steering::addSequence(graph, x, directions, s.rows, width, s.fp32);
        else for (const auto &op : directions)
          Steering::add(graph, x, op.buffer, s.rows, width, op.proj, op.add, s.fp32);
      }
      const auto built = Clock::now();
      if (graph.dispatches().size() != commands) throw std::runtime_error("bad dispatch count");
      auto ticket = backend.submitCommandAsync(graph.dispatches());
      const auto submitted = Clock::now();
      auto timing = ticket.wait();
      const auto done = Clock::now();
      // Pin the first validated full stack. Rechecking just the two arms
      // against each other would miss a common drift after warm-up.
      if (pair <= -3 && !position) std::memcpy(reference.data(), x.contents(), bytes);
      else if (std::memcmp(reference.data(), x.contents(), bytes))
        throw std::runtime_error("bitwise disagreement with reference stack");
      if (pair < 0) {
        if (!std::memcmp(seed.data(), x.contents(), bytes)) throw std::runtime_error("no effect");
        for (auto v : reference) {
          if ((v & 0x7f800000u) == 0x7f800000u || (!s.fp32 && (v & 0x7f80u) == 0x7f80u))
            throw std::runtime_error("nonfinite activation");
        }
        continue;
      }
      if (!(timing.gpuSeconds > 0) || !std::isfinite(timing.gpuSeconds))
        throw std::runtime_error("GPU timestamps unavailable");
      std::printf("%d,%d,%d,%s,%u,%s,%u,%s,%u,%u,%.6f,%.6f,%.6f,%.6f,%llu,%ld,%u\n",
                  block, pair, position, s.fp32 ? "fp32" : "bf16", s.rows, s.mix.data(), s.count,
                  fused ? "batch" : "seq", stacks, commands, us(begin, built), us(built, submitted),
                  timing.gpuSeconds * 1e6, us(begin, done),
                  static_cast<unsigned long long>(backend.memoryStats().allocatedBytes),
                  static_cast<long>(NSProcessInfo.processInfo.thermalState), width);
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 4 && argc != 5)
        throw std::invalid_argument("usage: steering-bench METALLIB EVEN_PAIRS BLOCK [WIDTH]");
      const uint32_t width = argc == 5 ? number(argv[4], 2, kSteeringColumns) : 2048;
      if (width % 2) throw std::invalid_argument("WIDTH must be even for packed BF16 inputs");
      const int pairs = number(argv[2], 2, 1000), block = number(argv[3], 0, 999);
      if (pairs % 2) throw std::invalid_argument("pairs must be even");
      metal::MetalBackend backend(argv[1]);
      std::fprintf(stderr, "%s, %u GPU cores\n", backend.capabilities().deviceName.c_str(),
                   backend.capabilities().gpuCoreCount);
      std::vector<Shape> cases;
      for (bool fp32 : {false, true}) for (unsigned rows : {1u, 16u, 64u, 65u, 512u}) {
        cases.push_back({fp32, rows, 1, "add"}); // A/A: same kernel via two APIs.
        for (unsigned n = 2; n <= kSteeringDirections; ++n)
          for (auto mix : {"add", "mixed", "project"})
            cases.push_back({fp32, rows, n, mix});
      }
      std::shuffle(cases.begin(), cases.end(), std::mt19937(9001 + block));
      std::puts("block,pair,pos,dtype,rows,mix,n,arm,stacks,dispatches,build_us,submit_us,gpu_us,wall_us,buffer_bytes,thermal,width");
      for (auto s : cases) run(backend, s, block, pairs, width);
      return std::fflush(stdout) || std::ferror(stdout) ? 1 : 0;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 1;
    }
  }
}
