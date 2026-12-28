// The Pixtral tower's kernels against CPU references in double: pixtral-vision-metal METALLIB.
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Vision.h"
#include "ops/Vision.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace splash;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using test::bf16ToFloat;
using test::floatToBf16;
using test::require;

constexpr ops::VisionLayout kLayout = ops::kPixtralVisionLayout;
constexpr uint32_t kHidden = kLayout.hiddenSize, kHeadDim = kLayout.headDimension, kPairs = kHeadDim / 2;
constexpr uint32_t kPatch = kLayout.patchSize, kPatchDim = kLayout.paddedPatchDimension;
constexpr uint16_t kBf16Nan = 0x7FC0;
// Of one merged token, one row, one column, and the largest image's side.
constexpr ops::ImageGrid kGrids[] = {{2, 2}, {2, 110}, {110, 2}, {6, 10}};

MetalBuffer bf16Buffer(MetalBackend &backend, uint64_t elements) {
  MetalBuffer buffer = test::sharedBuffer(backend, elements * 2);
  std::fill_n(static_cast<uint16_t *>(buffer.contents()), elements, kBf16Nan);
  return buffer;
}
MetalBuffer floatBuffer(MetalBackend &backend, uint64_t elements) {
  MetalBuffer buffer = test::sharedBuffer(backend, elements * 4);
  std::fill_n(static_cast<float *>(buffer.contents()), elements, NAN);
  return buffer;
}
uint16_t *words(const MetalBuffer &buffer) { return static_cast<uint16_t *>(buffer.contents()); }
float *floats(const MetalBuffer &buffer) { return static_cast<float *>(buffer.contents()); }

void run(MetalBackend &backend, CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}
void randomize(const MetalBuffer &buffer, uint64_t elements, std::mt19937 &random) {
  std::normal_distribution<float> normal;
  for (uint64_t index = 0; index < elements; ++index) words(buffer)[index] = floatToBf16(normal(random));
}

// Written apart from the kernels': the 2 x 2 units row-major, each one's patches row-major; (row, column) per token.
std::vector<std::pair<uint32_t, uint32_t>> unitOrder(ops::ImageGrid grid) {
  std::vector<std::pair<uint32_t, uint32_t>> order;
  for (uint32_t top = 0; top < grid.height; top += 2)
    for (uint32_t left = 0; left < grid.width; left += 2)
      for (uint32_t s = 0; s < 4; ++s) order.emplace_back(top + s / 2, left + s % 2);
  return order;
}

// [channel, row, column] of CLIP's normalization, zeros to the padded width; the residual rows start at zero.
void checkPatchify(MetalBackend &backend, ops::ImageGrid grid, const std::string &name) {
  constexpr double mean[] = SPLASH_PIXTRAL_VISION_MEAN, deviation[] = SPLASH_PIXTRAL_VISION_DEVIATION;
  const auto order = unitOrder(grid);
  const auto tokens = static_cast<uint32_t>(order.size());
  const MetalBuffer pixels = test::sharedBuffer(backend, grid.pixelBytes(kPatch));
  auto *pixel = static_cast<uint8_t *>(pixels.contents());
  std::mt19937 random(tokens);
  for (uint64_t index = 0; index < pixels.sizeBytes(); ++index) pixel[index] = static_cast<uint8_t>(random());
  const MetalBuffer patches = bf16Buffer(backend, uint64_t{tokens + 1} * kPatchDim);
  const MetalBuffer hidden = floatBuffer(backend, uint64_t{tokens + 1} * kHidden);
  CommandGraph graph;
  graph.add("pixtral_vision_patchify", {pixels, patches, hidden}, VisionGridParams{grid.height, grid.width},
            {tokens, 1, 1});
  run(backend, graph);
  for (uint32_t token = 0; token < tokens; ++token)
    for (uint32_t feature = 0; feature < kPatchDim; ++feature) {
      double expected = 0.0;
      if (feature < kLayout.patchDimension) {
        const uint32_t channel = feature / (kPatch * kPatch), within = feature % (kPatch * kPatch);
        const uint32_t y = order[token].first * kPatch + within / kPatch;
        const uint32_t x = order[token].second * kPatch + within % kPatch;
        expected = pixel[(uint64_t{y} * grid.width * kPatch + x) * 3 + channel] / 255.0;
        expected = (expected - mean[channel]) / deviation[channel];
      }
      const double actual = bf16ToFloat(words(patches)[uint64_t{token} * kPatchDim + feature]);
      require(std::fabs(actual - expected) <= 0x1p-8 * std::fabs(expected) + 1e-6,
              "patchify " + name + " token " + std::to_string(token) + " feature " + std::to_string(feature));
    }
  require(std::all_of(floats(hidden), floats(hidden) + uint64_t{tokens} * kHidden, [](float x) { return x == 0.0F; }),
          "patchify " + name + ": a residual row does not start at zero");
  require(words(patches)[uint64_t{tokens} * kPatchDim] == kBf16Nan && std::isnan(floats(hidden)[uint64_t{tokens} * kHidden]),
          "patchify wrote past its rows");
}

// q and k turn in adjacent pairs, a head's first 32 by the row at theta^(-4i / 128), its last by the column at
// theta^(-(4i + 2) / 128), positions from 0; v stays.
void checkRope(MetalBackend &backend, ops::ImageGrid grid, const std::string &name) {
  const auto order = unitOrder(grid);
  const auto tokens = static_cast<uint32_t>(order.size());
  const uint32_t positions = std::max(grid.height, grid.width), width = 3 * kHidden;
  std::mt19937 random(tokens);
  const MetalBuffer qkv = bf16Buffer(backend, uint64_t{tokens + 1} * width);
  randomize(qkv, uint64_t{tokens} * width, random);
  const std::vector<uint16_t> before(words(qkv), words(qkv) + uint64_t{tokens} * width);
  const MetalBuffer table = floatBuffer(backend, uint64_t{positions + 1} * kHeadDim);
  CommandGraph graph;
  graph.add("pixtral_vision_rope_table", {table}, {positions, 1, 1});
  graph.add("pixtral_vision_rope", {qkv, table}, VisionGridParams{grid.height, grid.width}, {tokens, 1, 1});
  run(backend, graph);
  for (uint32_t token = 0; token < tokens; ++token)
    for (uint32_t index = 0; index < width; index += 2) {
      const uint64_t at = uint64_t{token} * width + index;
      const uint32_t pair = index % kHeadDim / 2, axis = pair < kPairs / 2 ? order[token].first : order[token].second;
      const double exponent = pair < kPairs / 2 ? 4.0 * pair : 4.0 * (pair - kPairs / 2) + 2.0;
      const double angle = index < 2 * kHidden ? axis * std::pow(10000.0, -exponent / kHeadDim) : 0.0;
      const double x = bf16ToFloat(before[at]), y = bf16ToFloat(before[at + 1]);
      const double expected[] = {x * std::cos(angle) - y * std::sin(angle), y * std::cos(angle) + x * std::sin(angle)};
      for (uint32_t part = 0; part < 2; ++part)
        require(std::fabs(bf16ToFloat(words(qkv)[at + part]) - expected[part]) <=
                    0x1p-8 * std::fabs(expected[part]) + 1e-5,
                "rope " + name + " token " + std::to_string(token) + " value " + std::to_string(index + part));
    }
  require(words(qkv)[uint64_t{tokens} * width] == kBf16Nan && std::isnan(floats(table)[uint64_t{positions} * kHeadDim]),
          "rope wrote past its rows");
}

// Channel c of a unit's patch s lies at c * 4 + s.
void checkMerge(MetalBackend &backend, uint32_t units) {
  std::mt19937 random(units);
  const MetalBuffer rows = bf16Buffer(backend, uint64_t{units} * 4 * kHidden);
  randomize(rows, uint64_t{units} * 4 * kHidden, random);
  const MetalBuffer merged = bf16Buffer(backend, uint64_t{units + 1} * 4 * kHidden);
  CommandGraph graph;
  graph.add("pixtral_vision_merge", {rows, merged}, {units, 1, 1});
  run(backend, graph);
  for (uint32_t unit = 0; unit < units; ++unit)
    for (uint32_t s = 0; s < 4; ++s)
      for (uint32_t c = 0; c < kHidden; ++c)
        require(words(merged)[(uint64_t{unit} * kHidden + c) * 4 + s] == words(rows)[(uint64_t{unit} * 4 + s) * kHidden + c],
                "merge unit " + std::to_string(unit) + " patch " + std::to_string(s) + " channel " + std::to_string(c));
  require(words(merged)[uint64_t{units} * 4 * kHidden] == kBf16Nan, "merge wrote past its rows");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: pixtral-vision-metal METALLIB\n";
    return 2;
  }
  @autoreleasepool {
    try {
      MetalBackend backend(argv[1]);
      for (const ops::ImageGrid grid : kGrids) {
        const std::string name = std::to_string(grid.height) + "x" + std::to_string(grid.width);
        checkPatchify(backend, grid, name);
        checkRope(backend, grid, name);
        checkMerge(backend, grid.mergedTokens());
        std::printf("pixtral vision %s: passed\n", name.c_str());
      }
      std::printf("pixtral vision PASS\n");
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
