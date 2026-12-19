// Muse Glimmer 1.5's vision kernels (kernels/shared/muse_glimmer_vision.metal)
// against CPU references in double: patchify, the position rows and their
// rotary tables, the rotation of q and k in place and the merger's rows, on
// grids of one window, of whole and cut windows, and narrower and taller than
// the position table, where its transposed sampling would differ; patchify
// and the merge also on a video's groups of two frames, pooled 2x2. Every
// output is allocated NaN past what the kernel writes and checked to hold it.
// The shared operators its encoder runs, the dense GGUF tile of Q4_1 and Q8_0
// planes, the LayerNorms and the attention of heads of 96 on strided rows,
// are dense_linear_metal_test's and dense_attention_metal_test's.
//
// With a directory holding a muse-glimmer-1.5 mmproj.gguf and parity
// fixtures of it (pixels.bin, grid.txt, expected_fp32.bin: the projector's
// rows before the text model's norm, `python dev/tools/vision_reference.py`
// of an installation, or of a random projector for a Mac without one; a
// video group's grid.txt states its two frames after its sides), the whole
// tower, written into its image by the production writer and read back,
// against the fp32 reference: as vision_encoder_test's parity.
//
//   muse-glimmer-vision-metal METALLIB [MMPROJ_DIR FIXTURE_DIR...]
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Vision.h"
#include "model/VisionLoader.hpp"
#include "model/WeightImages.hpp"
#include "ops/MuseGlimmerVision.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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

constexpr ops::VisionLayout kLayout = ops::visionLayout(ops::VisionTower::MuseGlimmer, 6656);
constexpr uint32_t kHidden = kLayout.hiddenSize;
constexpr uint32_t kHeadDim = kLayout.headDimension;
constexpr uint32_t kPatch = kLayout.patchSize;
constexpr uint32_t kPatchDim = kLayout.paddedPatchDimension;
constexpr uint32_t kSide = kLayout.positionGridSide;
constexpr uint16_t kBf16Nan = 0x7FC0;
// Grids in patches: one window; whole and cut windows both ways; narrower
// and taller than the table, past its side; and video groups of two frames,
// pooled 2x2, of one unit, of whole and cut windows, and past the table.
constexpr ops::ImageGrid kGrids[] = {{2, 2}, {36, 40}, {4, 34}, {34, 4}, {64, 66}};
constexpr uint32_t kPool = kLayout.videoPool;
constexpr ops::ImageGrid kVideoGrids[] = {
    {4, 4, 0, 0, 2, kPool}, {36, 4, 0, 0, 2, kPool}, {36, 40, 0, 0, 2, kPool}, {64, 68, 0, 0, 2, kPool}};

MetalBuffer bf16Buffer(MetalBackend &backend, uint64_t elements, uint16_t fill = kBf16Nan) {
  MetalBuffer buffer = test::sharedBuffer(backend, elements * 2);
  std::fill_n(static_cast<uint16_t *>(buffer.contents()), elements, fill);
  return buffer;
}

MetalBuffer floatBuffer(MetalBackend &backend, uint64_t elements, float fill = NAN) {
  MetalBuffer buffer = test::sharedBuffer(backend, elements * 4);
  std::fill_n(static_cast<float *>(buffer.contents()), elements, fill);
  return buffer;
}

uint16_t *words(const MetalBuffer &buffer) { return static_cast<uint16_t *>(buffer.contents()); }
float *floats(const MetalBuffer &buffer) { return static_cast<float *>(buffer.contents()); }

void run(MetalBackend &backend, CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

void randomize(const MetalBuffer &buffer, uint64_t elements, std::mt19937 &random, float scale) {
  std::normal_distribution<float> normal(0.0F, scale);
  for (uint64_t index = 0; index < elements; ++index) words(buffer)[index] = floatToBf16(normal(random));
}

std::string name(ops::ImageGrid grid) {
  return std::to_string(grid.height) + "x" + std::to_string(grid.width) + (grid.frames > 1 ? " of two frames" : "");
}

// The window order, written apart from the kernels': the windows of kSide
// patches a side row-major, each one's patches row-major; (row, column) per
// token.
std::vector<std::pair<uint32_t, uint32_t>> windowOrder(ops::ImageGrid grid) {
  std::vector<std::pair<uint32_t, uint32_t>> order;
  for (uint32_t top = 0; top < grid.height; top += kSide)
    for (uint32_t left = 0; left < grid.width; left += kSide)
      for (uint32_t row = top; row < std::min(top + kSide, grid.height); ++row)
        for (uint32_t column = left; column < std::min(left + kSide, grid.width); ++column)
          order.emplace_back(row, column);
  return order;
}

// Each patch's 1176 values [channel, frame, row, column] x / 127.5 - 1 of
// the one frame in both frames, or of a group's two frames, one each, zero to
// 1280, a row per patch in window order.
void checkPatchify(MetalBackend &backend, ops::ImageGrid grid) {
  const auto order = windowOrder(grid);
  const auto tokens = static_cast<uint32_t>(order.size());
  const uint32_t width = grid.width * kPatch;
  const MetalBuffer pixels = test::sharedBuffer(backend, grid.pixelBytes(kPatch));
  std::mt19937 random(tokens);
  for (uint64_t index = 0; index < pixels.sizeBytes(); ++index)
    static_cast<uint8_t *>(pixels.contents())[index] = static_cast<uint8_t>(random());
  const MetalBuffer patchRows = bf16Buffer(backend, uint64_t{tokens + 1} * kPatchDim);
  CommandGraph graph;
  graph.add("muse_glimmer_vision_patchify", {pixels, patchRows},
            MuseGlimmerGridParams{grid.height, grid.width, grid.frames, grid.pool}, {tokens, 1, 1});
  run(backend, graph);
  const auto *pixel = static_cast<const uint8_t *>(pixels.contents());
  const uint64_t frameBytes = ops::imagePixelBytes(grid.height, grid.width, kPatch);
  for (uint32_t token = 0; token < tokens; ++token) {
    const auto [row, column] = order[token];
    for (uint32_t feature = 0; feature < kPatchDim; ++feature) {
      float expected = 0.0F;
      if (feature < 3 * 2 * kPatch * kPatch) {
        const uint32_t channel = feature / (2 * kPatch * kPatch), within = feature % (kPatch * kPatch);
        const uint32_t frame = grid.frames > 1 ? feature / (kPatch * kPatch) % 2 : 0;
        const uint32_t y = row * kPatch + within / kPatch, x = column * kPatch + within % kPatch;
        expected = float(pixel[frame * frameBytes + (uint64_t{y} * width + x) * 3 + channel]) / 127.5F - 1.0F;
      }
      const float actual = bf16ToFloat(words(patchRows)[uint64_t{token} * kPatchDim + feature]);
      require(std::fabs(actual - expected) <= 0x1p-8F * std::fabs(expected),
              "patchify " + name(grid) + " token " + std::to_string(token) + " feature " + std::to_string(feature));
    }
  }
  require(words(patchRows)[uint64_t{tokens} * kPatchDim] == kBf16Nan, "patchify wrote past its rows");
  std::printf("muse_glimmer_vision_patchify %s: passed\n", name(grid).c_str());
}

// The positions resampled from the 32x32 table at each patch's (row,
// column), half-pixel bilinear, a tap past the table weighing nothing; and
// the rotary tables: pair i of a head's first 48 values by the 1-based
// column, of its last 48 by the row, at 10000^(-2i / 48).
void checkPositions(MetalBackend &backend, ops::ImageGrid grid) {
  const auto order = windowOrder(grid);
  const auto tokens = static_cast<uint32_t>(order.size());
  std::mt19937 random(tokens * 3);
  const MetalBuffer table = bf16Buffer(backend, uint64_t{kSide} * kSide * kHidden);
  randomize(table, uint64_t{kSide} * kSide * kHidden, random, 0.5F);
  const MetalBuffer hidden = floatBuffer(backend, uint64_t{tokens + 1} * kHidden);
  const MetalBuffer cosines = floatBuffer(backend, uint64_t{tokens + 1} * kHeadDim);
  const MetalBuffer sines = floatBuffer(backend, uint64_t{tokens + 1} * kHeadDim);
  CommandGraph graph;
  graph.add("muse_glimmer_vision_prepare_positions", {table, hidden, cosines, sines},
            VisionGridParams{grid.height, grid.width}, {tokens, 1, 1});
  run(backend, graph);

  // The taps' positions in fp32, as the reference computes them: past 32
  // patches a side a position's last bit is 2^-19 of a cell, which the
  // kernel's division may round to another, moving a value by that times its
  // taps' spread (the table's values here are within 3): within 1e-5.
  const auto taps = [](uint32_t index, uint32_t size, int64_t *tap, double *weight) {
    const float source = (float(index) + 0.5F) * (float(kSide) / float(size)) - 0.5F;
    const float lower = std::floor(source);
    for (uint32_t offset = 0; offset < 2; ++offset) {
      tap[offset] = int64_t(lower) + offset;
      weight[offset] = tap[offset] < 0 || tap[offset] >= kSide ? 0.0 : 1.0 - std::fabs(double(source) - lower - offset);
    }
  };
  for (uint32_t token = 0; token < tokens; ++token) {
    const auto [r, c] = order[token];
    int64_t rowTaps[2], columnTaps[2];
    double rowWeights[2], columnWeights[2];
    taps(r, grid.height, rowTaps, rowWeights);
    taps(c, grid.width, columnTaps, columnWeights);
    const float *row = floats(hidden) + uint64_t{token} * kHidden;
    for (uint32_t dim = 0; dim < kHidden; ++dim) {
      double expected = 0.0, magnitude = 0.0;
      for (uint32_t h = 0; h < 2; ++h)
        for (uint32_t w = 0; w < 2; ++w) {
          if (!rowWeights[h] || !columnWeights[w]) continue;
          const double term = rowWeights[h] * columnWeights[w] *
                              bf16ToFloat(words(table)[(uint64_t(rowTaps[h]) * kSide + uint64_t(columnTaps[w])) * kHidden + dim]);
          expected += term, magnitude += std::fabs(term);
        }
      require(std::fabs(row[dim] - expected) <= 2e-5 * magnitude + 1e-5,
              "positions " + name(grid) + " token " + std::to_string(token) + " dim " + std::to_string(dim) + ": " +
                  std::to_string(row[dim]) + " vs " + std::to_string(expected));
    }
    for (uint32_t dim = 0; dim < kHeadDim; ++dim) {
      const uint32_t pair = dim % 48 / 2, axis = (dim < 48 ? c : r) + 1;
      const double angle = axis * std::pow(10000.0, -2.0 * pair / 48.0);
      const uint64_t at = uint64_t{token} * kHeadDim + dim;
      require(std::fabs(floats(cosines)[at] - std::cos(angle)) <= 1e-5 &&
                  std::fabs(floats(sines)[at] - std::sin(angle)) <= 1e-5,
              "rotary table " + name(grid) + " token " + std::to_string(token) + " dim " + std::to_string(dim));
    }
  }
  require(std::isnan(floats(hidden)[uint64_t{tokens} * kHidden]), "positions wrote past their rows");
  require(std::isnan(floats(cosines)[uint64_t{tokens} * kHeadDim]), "rotary tables written past their rows");
  std::printf("muse_glimmer_vision_prepare_positions %s: passed\n", name(grid).c_str());
}

// q and k rotated in place in adjacent pairs at their pair's angle, the rows
// past `tokens` untouched.
void checkRope(MetalBackend &backend, uint32_t tokens) {
  std::mt19937 random(tokens);
  const uint64_t width = 2 * kHidden;
  const MetalBuffer qk = bf16Buffer(backend, uint64_t{tokens + 1} * width);
  randomize(qk, uint64_t{tokens} * width, random, 2.0F);
  const std::vector<uint16_t> before(words(qk), words(qk) + uint64_t{tokens} * width);
  const MetalBuffer cosines = floatBuffer(backend, uint64_t{tokens} * kHeadDim);
  const MetalBuffer sines = floatBuffer(backend, uint64_t{tokens} * kHeadDim);
  std::uniform_real_distribution<float> angle(-3.2F, 3.2F);
  for (uint64_t index = 0; index < uint64_t{tokens} * kHeadDim; index += 2) {
    const float a = angle(random);
    floats(cosines)[index] = floats(cosines)[index + 1] = std::cos(a);
    floats(sines)[index] = floats(sines)[index + 1] = std::sin(a);
  }
  CommandGraph graph;
  graph.add("muse_glimmer_vision_rope", {qk, cosines, sines}, {tokens, 1, 1});
  run(backend, graph);
  for (uint32_t token = 0; token < tokens; ++token)
    for (uint32_t index = 0; index < width; ++index) {
      const uint64_t at = uint64_t{token} * width + index, pair = at & ~uint64_t{1};
      const double c = floats(cosines)[uint64_t{token} * kHeadDim + index % kHeadDim];
      const double s = floats(sines)[uint64_t{token} * kHeadDim + index % kHeadDim];
      const double x0 = bf16ToFloat(before[pair]), x1 = bf16ToFloat(before[pair + 1]);
      const double expected = index & 1 ? x1 * c + x0 * s : x0 * c - x1 * s;
      require(std::fabs(bf16ToFloat(words(qk)[at]) - expected) <= 0x1p-8 * std::fabs(expected) + 1e-6,
              "rope token " + std::to_string(token) + " index " + std::to_string(index));
    }
  require(words(qk)[uint64_t{tokens} * width] == kBf16Nan, "rope wrote past its rows");
  std::printf("muse_glimmer_vision_rope %u tokens: passed\n", tokens);
}

// Merged token (i, j), raster over the merged grid, of its cells s = 0..3
// row-major, channel c at c * 4 + s, from the rows in window order: a cell
// one patch, or a video group's pool x pool patches' mean in fp32, in bf16.
void checkMerge(MetalBackend &backend, ops::ImageGrid grid) {
  const auto order = windowOrder(grid);
  const auto tokens = static_cast<uint32_t>(order.size());
  const uint32_t merged = grid.mergedTokens();
  std::vector<uint32_t> tokenOf(tokens);
  for (uint32_t token = 0; token < tokens; ++token)
    tokenOf[uint64_t{order[token].first} * grid.width + order[token].second] = token;
  std::mt19937 random(tokens * 7);
  const MetalBuffer normalized = bf16Buffer(backend, uint64_t{tokens} * kHidden);
  randomize(normalized, uint64_t{tokens} * kHidden, random, 1.0F);
  const MetalBuffer rows = bf16Buffer(backend, uint64_t{merged + 1} * 4 * kHidden);
  CommandGraph graph;
  graph.add("muse_glimmer_vision_merge", {normalized, rows},
            MuseGlimmerGridParams{grid.height, grid.width, grid.frames, grid.pool}, {merged, 1, 1});
  run(backend, graph);
  const uint32_t pool = grid.pool;
  for (uint32_t unit = 0; unit < merged; ++unit) {
    const uint32_t top = unit / (grid.width / (2 * pool)) * 2, left = unit % (grid.width / (2 * pool)) * 2;
    for (uint32_t s = 0; s < 4; ++s) {
      const uint32_t cellRow = (top + s / 2) * pool, cellColumn = (left + s % 2) * pool;
      for (uint32_t channel = 0; channel < kHidden; ++channel) {
        double sum = 0.0;
        for (uint32_t dy = 0; dy < pool; ++dy)
          for (uint32_t dx = 0; dx < pool; ++dx)
            sum += bf16ToFloat(
                words(normalized)[uint64_t{tokenOf[uint64_t{cellRow + dy} * grid.width + cellColumn + dx]} * kHidden +
                                  channel]);
        const float actual = bf16ToFloat(words(rows)[(uint64_t{unit} * kHidden + channel) * 4 + s]);
        const double expected = sum / (pool * pool);
        // One patch's value exactly; a mean within its bf16 rounding.
        require(pool == 1 ? actual == float(expected) : std::fabs(actual - expected) <= 0x1p-8 * std::fabs(expected),
                "merge " + name(grid) + " unit " + std::to_string(unit) + " cell " + std::to_string(s));
      }
    }
  }
  require(words(rows)[uint64_t{merged} * 4 * kHidden] == kBf16Nan, "merge wrote past its rows");
  std::printf("muse_glimmer_vision_merge %s: passed\n", name(grid).c_str());
}

// The bounds of a fixture's errors (as vision_encoder_test bounds them):
// 3% and 0.15, as the other towers', or 1.25 times the errors of its
// reference's own bf16 run where the fixture states them (bf16_floor.txt)
// and they are higher, since this tower amplifies bf16 rounding
// (vision_reference.py, encode_muse_glimmer).
std::pair<double, double> bounds(const std::string &fixture) {
  double relative = 0.0, worst = 0.0;
  std::ifstream(fixture + "/bf16_floor.txt") >> relative >> worst;
  std::printf("bf16 floor: relative_error %.4f worst_row_error %.4f\n", relative, worst);
  return {std::max(0.03, 1.25 * relative), std::max(0.15, 1.25 * worst)};
}

std::vector<float> readFloats(const std::string &path) {
  const auto bytes = test::readFile(path);
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
  return values;
}

// The tower of an mmproj, written and read back by the production image's
// writer and reader, against its fp32 reference's fixture: the relative
// error over all values and the worst row's error over the mean row norm,
// within the fixture's bounds; then the same image again through the
// encoder's arena after the largest grid, bit for bit.
bool checkTower(MetalBackend &backend, const std::string &mmproj, const std::string &fixture) {
  uint32_t height = 0, width = 0, frames = 1;
  std::ifstream grids(fixture + "/grid.txt");
  grids >> height >> width;
  if (!(grids >> frames)) frames = 1;
  const ops::ImageGrid grid{height, width, 0, 0, frames, frames > 1 ? kPool : 1};
  require(grid.valid(), "fixture grid is invalid");
  const auto pixelBytes = test::readFile(fixture + "/pixels.bin");
  require(pixelBytes.size() == grid.pixelBytes(kPatch), "fixture pixels do not match the grid");
  const std::vector<float> expected = readFloats(fixture + "/expected_fp32.bin");
  const uint32_t output = static_cast<uint32_t>(expected.size() / grid.mergedTokens());
  require(expected.size() == uint64_t{grid.mergedTokens()} * output, "fixture rows do not match the grid");

  const ops::VisionLayout layout = ops::visionLayout(ops::VisionTower::MuseGlimmer, output);
  const model::VisionLoader loader(mmproj, model::VisionSource::Gguf, layout);
  model::WeightImages images(backend, "muse-glimmer-vision-metal");
  const model::VisionTowerWeights weights = model::loadVisionTowerWeights(backend, images, loader);
  const auto encoder = ops::ImageEncoder::make(backend, weights.tensors, ops::kMaximumImagePatches);
  const MetalBuffer pixels = test::sharedBuffer(backend, pixelBytes.size());
  std::memcpy(pixels.contents(), pixelBytes.data(), pixelBytes.size());
  const auto encode = [&](ops::ImageGrid at, const MetalBuffer &from) {
    const MetalBuffer embeddings = bf16Buffer(backend, uint64_t{at.mergedTokens()} * output);
    CommandGraph graph;
    encoder->encode(graph, at, from, embeddings);
    const auto timing = backend.submitCommandAsync(graph.dispatches()).wait();
    std::vector<float> values(uint64_t{at.mergedTokens()} * output);
    for (uint64_t index = 0; index < values.size(); ++index) values[index] = bf16ToFloat(words(embeddings)[index]);
    std::printf("tower %s: gpu %.2f ms\n", name(at).c_str(), timing.gpuSeconds * 1e3);
    return values;
  };
  const std::vector<float> first = encode(grid, pixels);
  double sumError = 0.0, sumAbs = 0.0, sumNorm = 0.0, worst = 0.0;
  for (uint32_t row = 0; row < grid.mergedTokens(); ++row) {
    double error = 0.0, norm = 0.0;
    for (uint32_t column = 0; column < output; ++column) {
      const uint64_t at = uint64_t{row} * output + column;
      require(std::isfinite(first[at]), "non-finite embedding");
      const double difference = double(first[at]) - expected[at];
      sumError += std::fabs(difference), sumAbs += std::fabs(expected[at]);
      error += difference * difference, norm += double(expected[at]) * expected[at];
    }
    sumNorm += std::sqrt(norm), worst = std::max(worst, std::sqrt(error));
  }
  const double relative = sumError / sumAbs, worstRow = worst / (sumNorm / grid.mergedTokens());
  const auto [relativeBound, worstBound] = bounds(fixture);
  std::printf("tower %s against its reference: relative_error %.4f worst_row_error %.4f (bounds %.4f, %.4f)\n",
              name(grid).c_str(), relative, worstRow, relativeBound, worstBound);
  bool pass = relative < relativeBound && worstRow < worstBound;

  // The largest grid, then the fixture again: the same bits.
  const ops::ImageGrid largest{128, 128};
  const MetalBuffer large = test::sharedBuffer(backend, largest.pixelBytes(kPatch));
  std::mt19937 random(5);
  for (uint64_t index = 0; index < large.sizeBytes(); ++index)
    static_cast<uint8_t *>(large.contents())[index] = static_cast<uint8_t>(random());
  const std::vector<float> largeRows = encode(largest, large);
  if (!std::all_of(largeRows.begin(), largeRows.end(), [](float value) { return std::isfinite(value); })) {
    std::printf("FAIL: the largest grid's embeddings are not finite\n");
    pass = false;
  }
  if (encode(grid, pixels) != first) {
    std::printf("FAIL: the fixture's embeddings changed after the largest grid\n");
    pass = false;
  }
  return pass;
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 3) {
    std::cerr << "usage: muse-glimmer-vision-metal METALLIB [MMPROJ_DIR FIXTURE_DIR...]\n";
    return 2;
  }
  @autoreleasepool {
    try {
      MetalBackend backend(argv[1]);
      for (const ops::ImageGrid grid : kGrids) {
        checkPatchify(backend, grid);
        checkPositions(backend, grid);
        checkMerge(backend, grid);
      }
      for (const ops::ImageGrid grid : kVideoGrids) {
        checkPatchify(backend, grid);
        checkMerge(backend, grid);
      }
      for (const uint32_t tokens : {4U, 1440U}) checkRope(backend, tokens);
      bool pass = true;
      for (int fixture = 3; fixture < argc; ++fixture) pass = checkTower(backend, argv[2], argv[fixture]) && pass;
      std::printf("muse glimmer vision %s\n", pass ? "PASS" : "FAIL");
      return pass ? 0 : 1;
    } catch (const std::exception &error) {
      std::cerr << "FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
