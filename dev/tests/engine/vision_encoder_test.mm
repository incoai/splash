// The production encoder on a fixture's pinned pixels (dev/tools/vision_reference.py) against the fp32 reference.
//   vision-encoder METALLIB MODEL_ROOT FIXTURE_DIR

#include "LinearNumerics.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/VisionLoader.hpp"
#include "model/WeightImages.hpp"
#include "ops/Vision.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::ops::ImageEncoder;
using splash::ops::ImageGrid;
using splash::test::rejects;

std::vector<uint8_t> readFile(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw std::runtime_error("cannot open " + path);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(file), {});
}

MetalBuffer upload(MetalBackend &backend, const std::vector<uint8_t> &bytes,
                   const char *label) {
  MetalBuffer buffer =
      backend.allocateBuffer(bytes.size(), BufferStorage::Shared, label);
  std::memcpy(buffer.contents(), bytes.data(), bytes.size());
  return buffer;
}

std::vector<float> encodeOnce(MetalBackend &backend,
                              const ImageEncoder &encoder,
                              const splash::ops::VisionLayout &layout,
                              ImageGrid grid, const MetalBuffer &pixels,
                              double *gpuSeconds, uint32_t blocksACommand = UINT32_MAX) {
  const uint32_t hiddenSize = layout.outputHiddenSize;
  const uint64_t rows = ImageEncoder::embeddingRows(layout, grid);
  MetalBuffer embeddings = backend.allocateBuffer(
      rows * hiddenSize * sizeof(uint16_t), BufferStorage::Shared,
      "embeddings");
  std::memset(embeddings.contents(), 0, embeddings.sizeBytes());
  double seconds = 0.0;
  for (uint32_t first = 0, end = 0; first < layout.depth; first = end) {
    end = first + std::min(blocksACommand, layout.depth - first);
    CommandGraph graph;
    encoder.encode(graph, grid, pixels, embeddings, {first, end});
    seconds += backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds;
  }
  if (gpuSeconds)
    *gpuSeconds = seconds;
  const auto *words = static_cast<const uint16_t *>(embeddings.contents());
  std::vector<float> result(rows * hiddenSize);
  for (uint64_t index = 0; index < result.size(); ++index)
    result[index] = splash::test::bf16ToFloat(words[index]);
  return result;
}

struct Parity {
  double relativeError = 0.0;
  // Over the mean row norm, one scale for every row, as a small row carries the tower's noise at its own.
  double worstRowError = 0.0;
  double maxAbsolute = 0.0;
};

Parity compare(const std::vector<float> &actual,
               const std::vector<float> &expected, uint32_t hiddenSize) {
  if (!hiddenSize || expected.empty() || expected.size() % hiddenSize ||
      actual.size() != expected.size())
    throw std::runtime_error("embedding size mismatch");
  Parity result;
  const uint64_t rows = expected.size() / hiddenSize;
  double sumAbsError = 0.0, sumAbs = 0.0, sumNorm = 0.0, worstError = 0.0;
  for (uint64_t row = 0; row < rows; ++row) {
    double error = 0.0, norm = 0.0;
    for (uint64_t i = 0; i < hiddenSize; ++i) {
      const uint64_t index = row * hiddenSize + i;
      if (!std::isfinite(actual[index]) || !std::isfinite(expected[index]))
        throw std::runtime_error("non-finite parity embedding");
      const double difference = double(actual[index]) - double(expected[index]);
      sumAbsError += std::abs(difference);
      sumAbs += std::abs(double(expected[index]));
      result.maxAbsolute = std::max(result.maxAbsolute, std::abs(difference));
      error += difference * difference;
      norm += double(expected[index]) * double(expected[index]);
    }
    if (!norm)
      throw std::runtime_error("zero-norm parity embedding");
    sumNorm += std::sqrt(norm);
    worstError = std::max(worstError, std::sqrt(error));
  }
  result.relativeError = sumAbsError / sumAbs;
  result.worstRowError = worstError / (sumNorm / double(rows));
  return result;
}

void verifyComparison() {
  for (const uint32_t width : {2048U, 5120U}) {
    const std::vector<float> reference(uint64_t{3} * width, 1.0f);
    auto actual = reference;
    std::fill(actual.end() - width, actual.end(), -1.0f);
    if (compare(actual, reference, width).worstRowError < 1.99)
      throw std::runtime_error("parity comparison skipped the final row");
    actual.back() = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { static_cast<void>(compare(actual, reference, width)); },
            "non-finite parity embedding", "parity comparison accepted NaN");
  }
}

std::string embeddingDigest(const std::vector<float> &embeddings) {
  return splash::model::weightDigest(
      {reinterpret_cast<const uint8_t *>(embeddings.data()), embeddings.size() * sizeof(float)});
}

std::map<std::string, std::string> pinnedDigests(const std::string &fixture, uint32_t appleGpuFamily) {
  std::map<std::string, std::string> pinned;
  std::ifstream file(fixture + (appleGpuFamily == 9 ? "/embedding_digests.apple9.txt" : "/embedding_digests.txt"));
  std::string grid, digest;
  while (file >> grid >> digest) pinned[grid] = digest;
  return pinned;
}

// Under shader validation, which compiles the tower to other bits, none is compared.
bool digestsMatch(const std::map<std::string, std::string> &digests,
                  const std::map<std::string, std::string> &pinned, bool validation) {
  return pinned.empty() || validation || std::ranges::all_of(digests, [&](const auto &entry) {
           const auto found = pinned.find(entry.first);
           return found != pinned.end() && found->second == entry.second;
         });
}

std::vector<uint8_t> syntheticPixels(ImageGrid grid, uint32_t patch) {
  const uint32_t height = grid.height * patch, width = grid.width * patch;
  std::vector<uint8_t> pixels(uint64_t{height} * width * 3);
  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      uint8_t *pixel = pixels.data() + (uint64_t{y} * width + x) * 3;
      pixel[0] = static_cast<uint8_t>((x * 7 + y * 3) & 255);
      pixel[1] = static_cast<uint8_t>(((x / patch + y / patch) & 1) * 255);
      pixel[2] = static_cast<uint8_t>((y * 5) & 255);
    }
  }
  return pixels;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 4 && argc != 5) {
    std::cerr << "usage: vision-encoder METALLIB MODEL_ROOT FIXTURE_DIR [OUTPUT]\n";
    return 2;
  }
  @autoreleasepool {
    try {
      verifyComparison();
      const auto descriptor = splash::model::inspectModelRoot(argv[2]);
      if (descriptor.visionSource == splash::model::VisionSource::None)
        throw std::runtime_error("the model has no vision role");
      MetalBackend backend(argv[1]);
      splash::model::WeightImages images(backend, descriptor.sourceIdentity);
      const auto loader = splash::model::planVisionLoader(argv[2], descriptor);
      const splash::model::VisionTowerWeights model =
          splash::model::loadVisionWeights(backend, images, loader.get());
      const std::string fixture = argv[3];

      // In patches, an image's own height and width in pixels, and a video group's frames last.
      std::vector<uint32_t> sides;
      std::ifstream gridFile(fixture + "/grid.txt");
      for (uint32_t side = 0; gridFile >> side;) sides.push_back(side);
      if (sides.size() < 2 || sides.size() > 5)
        throw std::runtime_error("fixture grid is invalid");
      ImageGrid grid{sides[0], sides[1]};
      if (sides.size() >= 4) {
        grid.contentHeight = sides[2];
        grid.contentWidth = sides[3];
      }
      if (sides.size() % 2) {
        grid.frames = sides.back();
        grid.pool = grid.frames > 1 ? descriptor.vision.videoPool : 1;
      }
      if (!grid.valid())
        throw std::runtime_error("fixture grid is invalid");
      const std::vector<uint8_t> pixelBytes = readFile(fixture + "/pixels.bin");
      if (pixelBytes.size() != grid.pixelBytes(descriptor.vision.patchSize))
        throw std::runtime_error("fixture pixels do not match the grid");
      const std::vector<uint8_t> expectedBytes =
          readFile(fixture + "/expected_fp32.bin");
      if (expectedBytes.size() != uint64_t{ImageEncoder::embeddingRows(descriptor.vision, grid)} *
                                      descriptor.vision.outputHiddenSize *
                                      sizeof(float))
        throw std::runtime_error("fixture projection does not match the model");
      std::vector<float> expected(expectedBytes.size() / sizeof(float));
      std::memcpy(expected.data(), expectedBytes.data(), expectedBytes.size());

      // Larger than the fixture, so that padded rows and tokens run.
      constexpr uint32_t maximumPatches = splash::ops::kMaximumImagePatches;
      const auto encoder = ImageEncoder::make(backend, model.tensors, maximumPatches);
      const splash::ops::VisionLayout &layout = model.tensors.layout;
      MetalBuffer pixels = upload(backend, pixelBytes, "fixture pixels");

      double gpuSeconds = 0.0;
      const std::vector<float> first =
          encodeOnce(backend, *encoder, layout, grid, pixels, &gpuSeconds);
      std::map<std::string, std::string> digests{{"fixture", embeddingDigest(first)}};
      for (const ImageGrid synthetic : {ImageGrid{6, 8}, ImageGrid{16, 24}, ImageGrid{32, 32}, ImageGrid{64, 64}}) {
        MetalBuffer syntheticBuffer =
            upload(backend, syntheticPixels(synthetic, layout.patchSize), "synthetic pixels");
        digests[std::to_string(synthetic.height) + "x" + std::to_string(synthetic.width)] =
            embeddingDigest(encodeOnce(backend, *encoder, layout, synthetic, syntheticBuffer, nullptr));
      }
      if (argc == 5) {
        std::ofstream output(argv[4], std::ios::binary);
        output.write(reinterpret_cast<const char *>(first.data()), std::streamsize(first.size() * sizeof(float)));
        if (!output) throw std::runtime_error("cannot write the embeddings");
      }
      const Parity parity =
          compare(first, expected, descriptor.vision.outputHiddenSize);
      // How far bf16 activations drift from fp32. A tower that amplifies it states its own errors (engine_errors.txt),
      // as this test prints them without shader validation; the factor is room for other GPUs and compilers.
      const double measuredFactor = splash::test::shaderValidation() ? 2.0 : 1.5;
      double measuredRelative = 0.0, measuredWorst = 0.0;
      if (std::ifstream measured(fixture + "/engine_errors.txt");
          measured && !(measured >> measuredRelative >> measuredWorst))
        throw std::runtime_error("fixture engine_errors.txt is invalid");
      const double relativeBar = std::max(0.03, measuredFactor * measuredRelative);
      const double worstBar = std::max(0.15, measuredFactor * measuredWorst);
      std::printf("grid %ux%u of %u frame(s): relative_error %.4f max_abs %.4f "
                  "worst_row_error %.4f (bars %.4f, %.4f) gpu %.2f ms\n",
                  grid.height, grid.width, grid.frames, parity.relativeError, parity.maxAbsolute,
                  parity.worstRowError, relativeBar, worstBar, gpuSeconds * 1e3);
      bool pass = parity.relativeError < relativeBar && parity.worstRowError < worstBar;
      const std::map<std::string, std::string> pinned = pinnedDigests(fixture, backend.capabilities().appleGpuFamily);
      const bool validation = splash::test::shaderValidation();
      if (validation && !pinned.empty())
        std::printf("embedding digests: not compared with the pins under MTL_SHADER_VALIDATION\n");
      for (const auto &[name, digest] : digests) {
        const auto found = pinned.find(name);
        std::printf("embedding digest %s %s%s\n", name.c_str(), digest.c_str(),
                    pinned.empty()                                     ? " (none pinned)"
                    : validation                                       ? ""
                    : found != pinned.end() && found->second == digest ? " (pinned)"
                                                                       : " (DIFFERS from the pinned)");
      }
      if (!digestsMatch(digests, pinned, validation)) pass = false;

      // As an image unit runs it, a few blocks a command.
      const std::vector<float> second =
          encodeOnce(backend, *encoder, layout, grid, pixels, nullptr, 7);
      if (first != second) {
        std::printf("FAIL: encoding again in several commands changed it\n");
        pass = false;
      }

      // The time of a 64x64 image, whose rows must be finite.
      ImageGrid large{64, 64};
      MetalBuffer largePixels =
          upload(backend, syntheticPixels(large, layout.patchSize), "large pixels");
      std::vector<double> samples;
      for (int i = 0; i < 5; ++i) {
        double seconds = 0.0;
        std::vector<float> output =
            encodeOnce(backend, *encoder, layout, large, largePixels, &seconds);
        samples.push_back(seconds);
        if (!std::all_of(output.begin(), output.end(),
                         [](float value) { return std::isfinite(value); })) {
          std::printf("FAIL: 64x64 encode produced non-finite values\n");
          pass = false;
        }
      }
      std::sort(samples.begin(), samples.end());
      std::printf("grid 64x64 (4096 patches -> %u tokens): median gpu %.2f "
                  "ms\n", ImageEncoder::embeddingRows(model.tensors.layout, large),
                  samples[samples.size() / 2] * 1e3);

      // The largest image, then the small fixture again: no stale padding or grid may remain.
      const ImageGrid maximum{128, 128};
      if (maximum.patches() != maximumPatches)
        throw std::logic_error("maximum-grid fixture does not cover serving limit");
      MetalBuffer maximumPixels =
          upload(backend, syntheticPixels(maximum, layout.patchSize), "maximum pixels");
      const auto maximumFirst = encodeOnce(
          backend, *encoder, layout, maximum, maximumPixels, nullptr);
      const auto maximumSecond = encodeOnce(
          backend, *encoder, layout, maximum, maximumPixels, nullptr);
      const bool maximumPass =
          maximumFirst == maximumSecond &&
          std::all_of(maximumFirst.begin(), maximumFirst.end(),
                      [](float value) { return std::isfinite(value); });
      if (!maximumPass) {
        std::printf("FAIL: maximum-grid encode is not finite and deterministic\n");
        pass = false;
      }
      std::printf("maximum grid 128x128 (16384 patches -> %u tokens): %s\n",
                  ImageEncoder::embeddingRows(model.tensors.layout, maximum), maximumPass ? "passed" : "failed");

      const std::vector<float> third =
          encodeOnce(backend, *encoder, layout, grid, pixels, nullptr);
      if (third != first) {
        std::printf("FAIL: fixture encode changed after a larger image\n");
        pass = false;
      }

      ImageGrid small{4, 6};
      MetalBuffer smallPixels =
          upload(backend, syntheticPixels(small, layout.patchSize), "small pixels");
      const std::vector<float> smallOutput =
          encodeOnce(backend, *encoder, layout, small, smallPixels, nullptr);
      if (!std::all_of(smallOutput.begin(), smallOutput.end(),
                       [](float value) { return std::isfinite(value); })) {
        std::printf("FAIL: 4x6 encode produced non-finite values\n");
        pass = false;
      }

      std::printf("vision encoder parity %s\n", pass ? "PASS" : "FAIL");
      return pass ? 0 : 1;
    } catch (const std::exception &error) {
      std::cerr << "FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
