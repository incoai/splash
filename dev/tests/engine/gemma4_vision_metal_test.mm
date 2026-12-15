// Gemma 4's vision tower on Metal (ops/Gemma4Vision.cpp and
// kernels/shared/gemma4_vision.metal) end to end against the fp32 reference
// (dev/tools/vision_reference.py encode_gemma4): a checkpoint of the tower's
// full width and few blocks, written by dev/tools/gemma4_vision_gpu_window.py
// with its image's pixels and the reference's embeddings, is bound and
// prepared as a start prepares it (VisionLoader, writeVision,
// readGemma4Vision), encoded, and its embeddings compared with the
// reference's: each token's cosine and the relative RMS of the whole. The
// fixture's control embeddings (the reference with its position tables'
// axes swapped) must not match.
//
//   gemma4-vision-metal METALLIB FIXTURE
//
// FIXTURE holds the checkpoint (model.safetensors), fixture.json (depth,
// text width, grid, bounds), pixels.bin (uint8 RGB), expected.bin and
// control.bin (fp32 [tokens][text width]).
#include "LinearNumerics.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/Gemma4Vision.hpp"
#include "model/VisionLoader.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightStore.hpp"
#include "ops/Gemma4Vision.hpp"

#import <Foundation/Foundation.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace splash;
using metal::MetalBackend;
using metal::MetalBuffer;
using test::require;

struct Agreement {
  double minimumCosine = 1.0, relativeRms = 0.0;
};

// Each token's cosine and the whole's relative RMS of actual against expected.
Agreement agreement(const std::vector<float> &actual, const std::vector<float> &expected, uint32_t width) {
  Agreement result;
  double error = 0.0, norm = 0.0;
  for (size_t row = 0; row < expected.size() / width; ++row) {
    double dot = 0.0, a = 0.0, e = 0.0;
    for (uint32_t column = 0; column < width; ++column) {
      const double x = actual[row * width + column], y = expected[row * width + column];
      dot += x * y, a += x * x, e += y * y;
      error += (x - y) * (x - y), norm += y * y;
    }
    result.minimumCosine = std::min(result.minimumCosine, dot / std::sqrt(a * e));
  }
  result.relativeRms = std::sqrt(error / norm);
  return result;
}

std::vector<float> floatsOf(const std::filesystem::path &path) {
  const std::vector<uint8_t> bytes = test::readFile(path);
  std::vector<float> values(bytes.size() / 4);
  std::memcpy(values.data(), bytes.data(), values.size() * 4);
  return values;
}

uint32_t number(NSDictionary *fixture, NSString *key) { return [fixture[key] unsignedIntValue]; }

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 3, "usage: gemma4-vision-metal METALLIB FIXTURE");
      const std::filesystem::path directory = argv[2];
      NSData *json = [NSData dataWithContentsOfFile:@((directory / "fixture.json").c_str())];
      require(json != nil, "no fixture.json");
      NSDictionary *fixture = [NSJSONSerialization JSONObjectWithData:json options:0 error:nil];
      ops::VisionLayout layout = ops::visionLayout(ops::VisionTower::Gemma4, number(fixture, @"text_hidden"));
      layout.depth = number(fixture, @"depth");
      const ops::ImageGrid grid{number(fixture, @"grid_height"), number(fixture, @"grid_width")};
      const double minimumCosine = [fixture[@"min_cosine"] doubleValue];
      const double maximumRms = [fixture[@"max_relative_rms"] doubleValue];

      MetalBackend backend(argv[1]);
      const model::VisionLoader loader(directory, model::VisionSource::Safetensors, layout);
      const model::ImagePlan plan = loader.image();
      MetalBuffer image = backend.allocateBuffer(plan.bytes, metal::BufferStorage::Shared, "vision image");
      plan.write({static_cast<uint8_t *>(image.contents()), plan.bytes}, image);
      model::WeightFile file(backend, image, "vision/model.bin", model::kVisionMagic, layout.depth, 0, plan.bytes,
                             "test");
      const ops::VisionWeights weights = model::readGemma4Vision(file, layout);
      file.finish();

      const auto patches = static_cast<uint32_t>(grid.patches());
      ops::Gemma4Vision encoder(backend, weights, patches);
      const std::vector<uint8_t> pixelBytes = test::readFile(directory / "pixels.bin");
      require(pixelBytes.size() == grid.pixelBytes(layout.patchSize), "pixels.bin is not the grid's");
      MetalBuffer pixels = backend.allocateBuffer(pixelBytes.size(), metal::BufferStorage::Shared, "pixels");
      std::memcpy(pixels.contents(), pixelBytes.data(), pixelBytes.size());
      const uint32_t tokens = grid.mergedTokens(layout.spatialMerge);
      MetalBuffer embeddings =
          backend.allocateBuffer(uint64_t{tokens} * layout.outputHiddenSize * 2, metal::BufferStorage::Shared, "out");
      metal::CommandGraph graph;
      encoder.encode(graph, grid, pixels, embeddings);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

      std::vector<float> actual(uint64_t{tokens} * layout.outputHiddenSize);
      const auto *bf16 = static_cast<const uint16_t *>(embeddings.contents());
      for (size_t index = 0; index < actual.size(); ++index) actual[index] = test::bf16ToFloat(bf16[index]);
      const Agreement result = agreement(actual, floatsOf(directory / "expected.bin"), layout.outputHiddenSize);
      const Agreement control = agreement(actual, floatsOf(directory / "control.bin"), layout.outputHiddenSize);
      std::cout << "gemma4_vision_metal_test: tokens=" << tokens << " min_cos=" << result.minimumCosine
                << " rel_rms=" << result.relativeRms << " control_min_cos=" << control.minimumCosine
                << " control_rel_rms=" << control.relativeRms << '\n';
      require(result.minimumCosine >= minimumCosine && result.relativeRms <= maximumRms,
              "the encoder's embeddings are not the reference's");
      require(control.minimumCosine < minimumCosine || control.relativeRms > maximumRms,
              "the control matched: the comparison cannot tell a wrong tower");
      std::cout << "gemma4_vision_metal_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "gemma4_vision_metal_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
