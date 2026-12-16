// A step's GLP strengths per row (ops::Steering's row scales,
// kernels/shared/steer_project.metal): for each projection (fp32 rows, bf16
// writer rows, an hc fold's streams) a row's bits follow its own share and not
// its neighbours', a row of share 0 is left as it was; and a decode step's row
// shares come from its lanes' as the device lays the rows out.
//
//   steering METALLIB

#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/VerifyTree.h"
#include "ops/Steering.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <span>
#include <vector>

namespace {

using namespace splash;
using test::require;

constexpr uint32_t kHidden = 2048, kStreams = 4, kRows = 3;
constexpr float kAlpha = 1.25F;

template <class T> metal::MetalBuffer upload(metal::MetalBackend &backend, std::span<const T> values) {
  const metal::MetalBuffer buffer = test::sharedBuffer(backend, values.size_bytes());
  std::memcpy(buffer.contents(), values.data(), values.size_bytes());
  return buffer;
}

std::vector<float> randomValues(size_t count, uint32_t seed, float spread) {
  std::mt19937 generator(seed);
  std::normal_distribution<float> normal(0.0F, spread);
  std::vector<float> values(count);
  for (float &value : values) value = normal(generator);
  return values;
}

std::vector<float> unitDirection(uint32_t width, uint32_t seed) {
  std::vector<float> direction = randomValues(width, seed, 1.0F);
  double squares = 0.0;
  for (const float value : direction) squares += double{value} * value;
  for (float &value : direction) value = float(value / std::sqrt(squares));
  return direction;
}

// The bytes `apply` leaves in a copy of `initial`.
std::vector<uint8_t> run(metal::MetalBackend &backend, std::span<const uint8_t> initial,
                         const std::function<void(metal::CommandGraph &, metal::MetalBuffer)> &apply) {
  const metal::MetalBuffer buffer = upload<uint8_t>(backend, initial);
  metal::CommandGraph graph;
  apply(graph, buffer);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *bytes = static_cast<const uint8_t *>(buffer.contents());
  return {bytes, bytes + initial.size()};
}

// One projection kind: `rowBytes` a row, applied by `add` with each row's
// share. A row's bits depend on its own share alone: the same row is the same
// beside neighbours of other shares; a row of share 0 is left as it was; and a
// share does something.
void checkShares(metal::MetalBackend &backend, const char *name, std::span<const uint8_t> initial, uint64_t rowBytes,
                 const std::function<void(metal::CommandGraph &, metal::MetalBuffer, float,
                                          std::optional<metal::MetalBuffer>)> &add) {
  const auto with = [&](std::vector<float> shares) {
    const metal::MetalBuffer scales = upload<float>(backend, shares);
    return run(backend, initial, [&](metal::CommandGraph &graph, metal::MetalBuffer rows) {
      add(graph, rows, kAlpha, scales);
    });
  };
  const auto mixed = with({1.0F, 0.5F, 0.0F});
  const auto ones = with({1.0F, 1.0F, 1.0F});
  const auto halves = with({0.5F, 0.5F, 0.5F});
  require(std::memcmp(mixed.data(), ones.data(), rowBytes) == 0,
          std::string(name) + ": a row of share 1 depends on its neighbours' shares");
  require(std::memcmp(mixed.data() + rowBytes, halves.data() + rowBytes, rowBytes) == 0,
          std::string(name) + ": a row of share 0.5 depends on its neighbours' shares");
  require(std::memcmp(mixed.data() + 2 * rowBytes, initial.data() + 2 * rowBytes, rowBytes) == 0,
          std::string(name) + ": a row of share 0 changed");
  require(std::memcmp(mixed.data(), initial.data(), rowBytes) != 0 &&
              std::memcmp(mixed.data() + rowBytes, mixed.data(), rowBytes) != 0,
          std::string(name) + ": a share did nothing");
  std::cout << "steering " << name << ": a row's bits follow its own share PASS\n";
}

void checkProjections(metal::MetalBackend &backend) {
  // A Qwen4 residual row: all four streams, stream-major.
  const std::vector<float> rows = randomValues(uint64_t{kRows} * kStreams * kHidden, 1, 3.0F);
  const metal::MetalBuffer wide = upload<float>(backend, unitDirection(kStreams * kHidden, 2));
  const metal::MetalBuffer narrow = upload<float>(backend, unitDirection(kHidden, 3));
  const std::span<const uint8_t> f32Bytes(reinterpret_cast<const uint8_t *>(rows.data()), rows.size() * 4);
  checkShares(backend, "post-layer rows", f32Bytes, uint64_t{kStreams} * kHidden * 4,
              [&](metal::CommandGraph &graph, metal::MetalBuffer buffer, float alpha,
                  std::optional<metal::MetalBuffer> scales) {
                ops::Steering::addProject(graph, buffer, wide, alpha, kRows, kStreams * kHidden, scales);
              });
  checkShares(backend, "hc fold", f32Bytes, uint64_t{kStreams} * kHidden * 4,
              [&](metal::CommandGraph &graph, metal::MetalBuffer buffer, float alpha,
                  std::optional<metal::MetalBuffer> scales) {
                ops::Steering::addProjectFold(graph, buffer, narrow, alpha, kRows, kStreams, kHidden, scales);
              });
  std::vector<uint16_t> bf16(uint64_t{kRows} * kHidden);
  for (size_t index = 0; index < bf16.size(); ++index) {
    uint32_t bits = 0;
    std::memcpy(&bits, &rows[index], 4);
    bf16[index] = static_cast<uint16_t>(bits >> 16);
  }
  checkShares(backend, "bf16 writer rows",
              std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(bf16.data()), bf16.size() * 2),
              uint64_t{kHidden} * 2,
              [&](metal::CommandGraph &graph, metal::MetalBuffer buffer, float alpha,
                  std::optional<metal::MetalBuffer> scales) {
                ops::Steering::addProjectBf16(graph, buffer, narrow, alpha, kRows, kHidden, scales);
              });
}

// Three lanes laid out over seven rows, one row of no lane: each row takes
// its lane's share.
void checkLaneScales(metal::MetalBackend &backend) {
  const std::vector<SplashLaneRows> layout{{0, 2}, {2, 3}, {6, 1}};
  const std::vector<float> lanes{0.0F, 1.0F, 0.5F};
  const metal::MetalBuffer scales = test::sharedBuffer(backend, 7 * sizeof(float));
  std::memset(scales.contents(), 0x7f, 7 * sizeof(float));
  metal::CommandGraph graph;
  ops::Steering::addLaneScales(graph, upload<SplashLaneRows>(backend, layout), upload<float>(backend, lanes), scales, 3,
                               7);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *got = static_cast<const float *>(scales.contents());
  const std::vector<float> want{0.0F, 0.0F, 1.0F, 1.0F, 1.0F, 0.0F, 0.5F};
  for (uint32_t row = 0; row < 7; ++row) require(got[row] == want[row], "a row took another lane's share");
  std::cout << "steering lane shares PASS\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: steering METALLIB");
    metal::MetalBackend backend(argv[1]);
    checkProjections(backend);
    checkLaneScales(backend);
    std::cout << "steering: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "steering: " << error.what() << '\n';
    return 1;
  }
}
