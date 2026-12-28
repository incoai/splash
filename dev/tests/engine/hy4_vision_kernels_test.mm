// Hy4-flash's vision kernels (kernels/shared/vision.metal) against CPU
// references, on ragged grids, at the extents the encoder binds them
// (ops/Vision.cpp), each output followed by a guard of NaN a write past it
// would change:
// - hy4_vision_patchify: the 768 features of a patch in (channel, row, col)
//   order, block-major tokens, bit-exact;
// - hy4_vision_prepare_positions: the bilinear resample of the 128 x 128
//   position table llama.cpp's hunyuanvl computes (scale (side + 0.1) / 128,
//   half-pixel centres, clamped), on grids below, at and past 128 a side, one
//   row per token (no tile padding), and identity rope tables;
// - hy4_vision_newlines: each row of merged tokens, then the newline row;
// - hy4_vision_rms_norm (Hy4's merger norm, epsilon 1e-5) and norm_layer's
//   LayerNorm at Hy4's epsilon, over ragged widths and row counts.
//
//   hy4-vision-kernels METALLIB
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Normalization.h"
#include "metal/abi/Vision.h"
#include "ops/Vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::bf16ToFloat;
using splash::test::floatToBf16;
using splash::test::require;

constexpr splash::ops::VisionLayout kTower = splash::ops::kHy4VisionLayout;
constexpr uint32_t kPatch = 16, kHidden = kTower.hiddenSize, kSide = kTower.positionGridSide;
constexpr uint32_t kGuard = 4096;
constexpr uint16_t kNanBits = 0x7FC0;

// `bytes` of a shared allocation followed by kGuard bytes of NaN.
struct Guarded final {
  uint64_t bytes;
  MetalBuffer allocation, view;
  Guarded(MetalBackend &backend, uint64_t size)
      : bytes(size), allocation(splash::test::sharedBuffer(backend, size + kGuard)),
        view(backend.view(allocation, 0, size)) {
    auto *words = static_cast<uint16_t *>(allocation.contents());
    std::fill(words, words + (size + kGuard) / 2, kNanBits);
  }
  template <class T> T *data() const { return static_cast<T *>(allocation.contents()); }
  void requireGuard(const std::string &what) const {
    const auto *tail = reinterpret_cast<const uint16_t *>(data<uint8_t>() + bytes);
    require(std::all_of(tail, tail + kGuard / 2, [](uint16_t word) { return word == kNanBits; }),
            what + " wrote past its extent");
  }
};

void run(MetalBackend &backend, CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
}

// The (row, col) of a block-major token (vision_patch_position).
std::pair<uint32_t, uint32_t> patchPosition(uint32_t token, uint32_t width) {
  const uint32_t block = token / 4, inner = token % 4, blocks = width / 2;
  return {(block / blocks) * 2 + inner / 2, (block % blocks) * 2 + inner % 2};
}

void checkPatchify(MetalBackend &backend, std::mt19937 &random) {
  for (const auto [height, width] : {std::pair{2u, 2u}, {4u, 6u}, {10u, 2u}, {2u, 14u}, {18u, 26u}}) {
    const splash::ops::ImageGrid grid{height, width};
    const uint32_t tokens = height * width, features = kTower.patchDimension;
    Guarded pixels(backend, grid.pixelBytes(kTower.patchSize)), patches(backend, uint64_t{tokens} * features * 2);
    std::uniform_int_distribution<int> byte(0, 255);
    for (uint64_t i = 0; i < pixels.bytes; ++i) pixels.data<uint8_t>()[i] = static_cast<uint8_t>(byte(random));
    CommandGraph graph;
    graph.add("hy4_vision_patchify", {pixels.view, patches.view}, VisionGridParams{height, width}, {tokens, 1, 1});
    run(backend, graph);
    patches.requireGuard("hy4_vision_patchify");
    const uint32_t imageWidth = width * kPatch;
    for (uint32_t token = 0; token < tokens; ++token) {
      const auto [row, col] = patchPosition(token, width);
      for (uint32_t feature = 0; feature < features; ++feature) {
        const uint32_t channel = feature / (kPatch * kPatch), within = feature % (kPatch * kPatch);
        const uint64_t pixel =
            (uint64_t{row * kPatch + within / kPatch} * imageWidth + col * kPatch + within % kPatch) * 3 + channel;
        const float expected = float(pixels.data<uint8_t>()[pixel]) * (1.0f / 127.5f) - 1.0f;
        const uint16_t actual = patches.data<uint16_t>()[uint64_t{token} * features + feature];
        require(actual == floatToBf16(expected), "hy4_vision_patchify differs at grid " + std::to_string(height) +
                                                     "x" + std::to_string(width) + " token " +
                                                     std::to_string(token) + " feature " + std::to_string(feature));
      }
    }
  }
  std::cout << "hy4_vision_patchify: exact on 5 grids\n";
}

// llama.cpp's hunyuanvl taps (dev/tools/vision_reference.py hy4_positions).
void taps(uint32_t index, uint32_t size, uint32_t tap[2], double weight[2]) {
  const float scale = (float(size) + 0.1f) / float(kSide);
  const float source = (float(index) + 0.5f) / scale - 0.5f;
  const int lower = int(std::floor(source));
  tap[0] = uint32_t(std::clamp(lower, 0, int(kSide) - 1));
  tap[1] = uint32_t(std::clamp(lower + 1, 0, int(kSide) - 1));
  // In float, as the kernel weighs them.
  const float upper = std::clamp(source - float(tap[0]), 0.0f, 1.0f);
  weight[1] = upper;
  weight[0] = 1.0f - upper;
}

void checkPositions(MetalBackend &backend, std::mt19937 &random) {
  Guarded table(backend, uint64_t{kSide} * kSide * kHidden * 2);
  std::normal_distribution<float> normal(0.0f, 0.05f);
  for (uint64_t i = 0; i < table.bytes / 2; ++i) table.data<uint16_t>()[i] = floatToBf16(normal(random));
  double worst = 0;
  for (const auto [height, width] : {std::pair{2u, 2u}, {6u, 10u}, {128u, 2u}, {2u, 130u}, {64u, 96u}, {126u, 130u}}) {
    const uint32_t tokens = height * width, rows = tokens;
    Guarded hidden(backend, uint64_t{rows} * kHidden * 4), cosine(backend, uint64_t{rows} * kTower.headDimension * 4),
        sine(backend, uint64_t{rows} * kTower.headDimension * 4);
    CommandGraph graph;
    graph.add("hy4_vision_prepare_positions", {table.view, hidden.view, cosine.view, sine.view},
              VisionGridParams{height, width}, {rows, 1, 1});
    run(backend, graph);
    for (const auto *buffer : {&hidden, &cosine, &sine}) buffer->requireGuard("hy4_vision_prepare_positions");
    const auto *out = hidden.data<float>();
    for (uint32_t token = 0; token < rows; ++token) {
      const float *row = out + uint64_t{token} * kHidden;
      for (uint32_t d = 0; d < kTower.headDimension; ++d)
        require(cosine.data<float>()[uint64_t{token} * kTower.headDimension + d] == 1.0f &&
                    sine.data<float>()[uint64_t{token} * kTower.headDimension + d] == 0.0f,
                "hy4_vision_prepare_positions rope tables are not the identity");
      const auto [y, x] = patchPosition(token, width);
      uint32_t ys[2], xs[2];
      double wy[2], wx[2];
      taps(y, height, ys, wy);
      taps(x, width, xs, wx);
      for (uint32_t d = 0; d < kHidden; ++d) {
        double expected = 0;
        for (int a = 0; a < 2; ++a)
          for (int b = 0; b < 2; ++b)
            expected += wy[a] * wx[b] * bf16ToFloat(table.data<uint16_t>()[(uint64_t{ys[a]} * kSide + xs[b]) * kHidden + d]);
        worst = std::max(worst, std::abs(double(row[d]) - expected));
      }
    }
  }
  // fp32 accumulation of four taps of values near 0.05.
  require(worst < 1e-5, "hy4_vision_prepare_positions differs from the resample by " + std::to_string(worst));
  std::cout << "hy4_vision_prepare_positions: max abs error " << worst << " on 6 grids\n";
}

void checkNewlines(MetalBackend &backend, std::mt19937 &random) {
  const uint32_t width = kTower.outputHiddenSize;
  for (const auto [height, gridWidth] : {std::pair{2u, 2u}, {4u, 6u}, {10u, 2u}, {2u, 14u}, {22u, 30u}}) {
    const splash::ops::ImageGrid grid{height, gridWidth};
    const uint32_t merged = grid.mergedTokens(), rows = grid.promptTokens(false, true), mergedWidth = gridWidth / 2;
    require(rows == splash::ops::ImageEncoder::embeddingRows(kTower, grid), "Hy4 image token count");
    Guarded input(backend, uint64_t{merged} * width * 2), newline(backend, uint64_t{width} * 2),
        output(backend, uint64_t{rows} * width * 2);
    std::uniform_int_distribution<int> bits(0, 0x7F7F);
    for (uint64_t i = 0; i < input.bytes / 2; ++i) input.data<uint16_t>()[i] = static_cast<uint16_t>(bits(random));
    for (uint32_t i = 0; i < width; ++i) newline.data<uint16_t>()[i] = static_cast<uint16_t>(bits(random));
    CommandGraph graph;
    graph.add("hy4_vision_newlines", {input.view, newline.view, output.view}, VisionNewlineParams{mergedWidth, width},
              {rows, 1, 1});
    run(backend, graph);
    output.requireGuard("hy4_vision_newlines");
    for (uint32_t row = 0; row < rows; ++row) {
      const uint32_t y = row / (mergedWidth + 1), x = row % (mergedWidth + 1);
      const uint16_t *expected = x == mergedWidth ? newline.data<uint16_t>()
                                                  : input.data<uint16_t>() + uint64_t{y * mergedWidth + x} * width;
      require(std::memcmp(output.data<uint16_t>() + uint64_t{row} * width, expected, width * 2) == 0,
              "hy4_vision_newlines row " + std::to_string(row) + " of grid " + std::to_string(height) + "x" +
                  std::to_string(gridWidth));
    }
  }
  std::cout << "hy4_vision_newlines: exact on 5 grids\n";
}

void checkNorm(MetalBackend &backend, std::mt19937 &random) {
  std::normal_distribution<float> normal(0.3f, 2.0f);
  double worst = 0;
  for (const bool rms : {true, false})
    for (const auto [rows, width] : {std::pair{1u, kHidden}, {5u, kHidden}, {67u, kHidden}, {3u, 77u}, {9u, 1000u}}) {
      Guarded input(backend, uint64_t{rows} * width * 4), weight(backend, uint64_t{width} * 2),
          bias(backend, uint64_t{width} * 2), output(backend, uint64_t{rows} * width * 2);
      for (uint64_t i = 0; i < uint64_t{rows} * width; ++i) input.data<float>()[i] = normal(random);
      for (uint32_t i = 0; i < width; ++i) {
        weight.data<uint16_t>()[i] = floatToBf16(1.0f + 0.1f * normal(random));
        // RMS mode reads no bias: a NaN one shows it is ignored.
        bias.data<uint16_t>()[i] = rms ? kNanBits : floatToBf16(0.1f * normal(random));
      }
      CommandGraph graph;
      // Hy4's merger RMSNorm, or the shared LayerNorm at its epsilon.
      const LayerNormParams params{width, static_cast<float>(SPLASH_HY4_VISION_NORM_EPSILON)};
      if (rms)
        graph.add("hy4_vision_rms_norm", {input.view, weight.view, output.view}, params, {rows, 1, 1});
      else
        graph.add("norm_layer", {input.view, weight.view, bias.view, output.view}, params, {rows, 1, 1});
      run(backend, graph);
      output.requireGuard(rms ? "hy4_vision_rms_norm" : "norm_layer");
      for (uint32_t r = 0; r < rows; ++r) {
        const float *x = input.data<float>() + uint64_t{r} * width;
        double mean = 0, squares = 0;
        if (!rms) {
          for (uint32_t i = 0; i < width; ++i) mean += x[i];
          mean /= width;
        }
        for (uint32_t i = 0; i < width; ++i) squares += (x[i] - mean) * (x[i] - mean);
        const double inverse = 1.0 / std::sqrt(squares / width + SPLASH_HY4_VISION_NORM_EPSILON);
        for (uint32_t i = 0; i < width; ++i) {
          const double expected = (x[i] - mean) * inverse * bf16ToFloat(weight.data<uint16_t>()[i]) +
                                  (rms ? 0.0 : bf16ToFloat(bias.data<uint16_t>()[i]));
          const double actual = bf16ToFloat(output.data<uint16_t>()[uint64_t{r} * width + i]);
          // One bf16 rounding of the result, relative to its magnitude.
          const double error = std::abs(actual - expected) / std::max(std::abs(expected), 1e-3);
          require(std::isfinite(actual), "the vision norm produced a non-finite value");
          worst = std::max(worst, error);
        }
      }
    }
  require(worst <= 1.0 / 128, "the vision norms differ by more than a bf16 rounding: " + std::to_string(worst));
  std::cout << "hy4_vision_rms_norm and norm_layer at eps 1e-5: max relative error " << worst << "\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hy4-vision-kernels METALLIB");
    MetalBackend backend(argv[1]);
    std::mt19937 random(4);
    checkPatchify(backend, random);
    checkPositions(backend, random);
    checkNewlines(backend, random);
    checkNorm(backend, random);
    std::cout << "hy4_vision_kernels_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "hy4_vision_kernels_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
