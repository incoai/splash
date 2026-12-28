// vision-preparation [qwen-|inkling-|muse-|pixtral-|hy4-](safetensors|gguf) DIRECTORY EXPECTED: prepares
// run_vision_preparation.py's source and compares the image. vision-preparation padding DIRECTORY: checkPadding and
// checkKernelBatches.

#include "TestFiles.hpp"
#include "model/VisionLoader.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace splash;

namespace {

// The second section's rows are staged after the first's, and its padding must still be zero.
void checkPadding(const std::filesystem::path &directory) {
  std::vector<uint16_t> values(14);
  for (size_t i = 0; i < values.size(); ++i) values[i] = uint16_t(0x3F80 + i); // 1 + i/128
  test::writeFile(directory / "source.bin",
                  {reinterpret_cast<const uint8_t *>(values.data()), values.size() * sizeof(uint16_t)});
  const model::WeightSource source(directory / "source.bin");
  const model::SourceTensor first{&source, "BF16", {1, 8}, 0, 16}, padded{&source, "BF16", {2, 3}, 16, 12};
  model::vision::Plan plan{.patchSize = 2, .bytes = 3 * model::kWeightFileAlignment};
  plan.sections.push_back({.rows = 1, .columns = 8, .storedRows = 1, .storedColumns = 8,
                           .offset = model::kWeightFileAlignment, .inputs = {{"first", first}}});
  plan.sections.push_back({.rows = 2, .columns = 3, .storedRows = 2, .storedColumns = 4,
                           .offset = 2 * model::kWeightFileAlignment, .inputs = {{"padded", padded}}});
  // Written over nonzero memory, as an image's buffer may hold.
  std::vector<uint8_t> bytes(plan.bytes, 0xFF);
  model::vision::writeVision(bytes, plan);
  std::vector<uint16_t> section(8);
  std::memcpy(section.data(), bytes.data() + plan.sections[1].offset, section.size() * sizeof(uint16_t));
  const std::vector<uint16_t> expected{values[8], values[9], values[10], 0, values[11], values[12], values[13], 0};
  if (section != expected) throw std::runtime_error("a padded section's padding columns are not zero");
  if (std::any_of(bytes.begin() + 16, bytes.begin() + plan.sections[0].offset, [](uint8_t b) { return b; }))
    throw std::runtime_error("the bytes between the header and the first section are not zero");
}

// A merger convolution of several staged batches reorders every row in place.
void checkKernelBatches(const std::filesystem::path &directory) {
  constexpr uint32_t rows = 2048, channels = 256, columns = 4 * channels;
  static_assert(uint64_t{rows} * columns * 2 * sizeof(uint16_t) > model::kLoadStepBytes);
  const auto value = [](uint32_t row, uint32_t channel, uint32_t pixel) {
    return uint16_t(0x3F80 + (row * 31 + channel * 5 + pixel) % 97);
  };
  std::vector<uint16_t> stored, expected;
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t c = 0; c < columns; ++c) stored.push_back(value(row, c / 4, c % 4));
    for (uint32_t c = 0; c < columns; ++c) expected.push_back(value(row, c % channels, c / channels));
  }
  const uint64_t bytes = stored.size() * sizeof(uint16_t);
  test::writeFile(directory / "kernel.bin", {reinterpret_cast<const uint8_t *>(stored.data()), bytes});
  const model::WeightSource source(directory / "kernel.bin");
  model::vision::Plan plan{.patchSize = 2, .bytes = model::kWeightFileAlignment + bytes};
  plan.sections.push_back({.rows = rows, .columns = columns, .storedRows = rows, .storedColumns = columns,
                           .offset = model::kWeightFileAlignment,
                           .inputs = {{"kernel", {&source, "BF16", {rows, columns}, 0, bytes}}}, .kernel = 2});
  std::vector<uint8_t> image(plan.bytes);
  model::vision::writeVision(image, plan);
  if (std::memcmp(image.data() + plan.sections[0].offset, expected.data(), bytes))
    throw std::runtime_error("a merger convolution's rows are not in the merged patches' order");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "padding") {
      checkPadding(argv[2]);
      checkKernelBatches(argv[2]);
      std::cout << "padding zero, merger batches in order\n";
      return 0;
    }
    if (argc != 4)
      throw std::runtime_error(
          "usage: vision-preparation [qwen-|inkling-|muse-|pixtral-|hy4-](safetensors|gguf) DIRECTORY EXPECTED | "
          "padding DIRECTORY");
    std::string_view format = argv[1];
    const auto taken = [&](std::string_view prefix) {
      const bool begins = format.starts_with(prefix);
      if (begins) format.remove_prefix(prefix.size());
      return begins;
    };
    const bool qwen = taken("qwen-"), inkling = taken("inkling-"), muse = taken("muse-"), pixtral = taken("pixtral-"),
               hy4 = taken("hy4-");
    if (format != "safetensors" && format != "gguf")
      throw std::runtime_error("invalid vision-preparation arguments");
    const auto source = format == "safetensors" ? model::VisionSource::Safetensors
                                        : model::VisionSource::Gguf;
    ops::VisionLayout layout;
    layout.depth = 2;
    layout.hiddenSize = 8;
    layout.patchSize = 2;
    layout.patchDimension = 24;
    layout.paddedPatchDimension = 24;
    layout.intermediateSize = 10;
    layout.paddedIntermediateSize = 16;
    layout.mergedHiddenSize = 32;
    layout.outputHiddenSize = 8;
    layout.heads = 2;
    layout.headDimension = 4;
    layout.positionGridSide = 2;
    // One frame of 2x2 patches.
    if (hy4) {
      layout.tower = ops::VisionTower::Hy4;
      layout.patchDimension = layout.paddedPatchDimension = 12;
    }
    // Width 32, so that the matrices' rows are whole Q8_0 blocks: one frame of 2x2 patches.
    if (inkling)
      layout = {.tower = ops::VisionTower::Inkling,
                .depth = 2,
                .hiddenSize = 32,
                .patchDimension = 12,
                .paddedPatchDimension = 16,
                .intermediateSize = 64,
                .paddedIntermediateSize = 64,
                .mergedHiddenSize = 128,
                .outputHiddenSize = 32,
                .heads = 2,
                .headDimension = 16,
                .positionGridSide = 2,
                .patchSize = 2,
                .spatialMerge = 2};
    // 64 wide, so that the matrices but the MLP down are whole plane tiles, the MLP up once padded.
    if (qwen) {
      layout.hiddenSize = layout.outputHiddenSize = 64;
      layout.intermediateSize = 100;
      layout.paddedIntermediateSize = 128;
      layout.mergedHiddenSize = 256;
      layout.headDimension = 32;
    }
    // 64 wide, so that q, k and MLP rows are whole plane tiles.
    if (muse)
      layout = {.tower = ops::VisionTower::MuseGlimmer,
                .depth = 2,
                .hiddenSize = 64,
                .patchDimension = 24,
                .paddedPatchDimension = 32,
                .intermediateSize = 128,
                .paddedIntermediateSize = 128,
                .mergedHiddenSize = 256,
                .outputHiddenSize = 64,
                .heads = 2,
                .headDimension = 32,
                .positionGridSide = 2,
                .patchSize = 2,
                .spatialMerge = 2,
                .projectorHiddenSize = 64};
    if (pixtral)
      layout = {.tower = ops::VisionTower::Pixtral,
                .depth = 2,
                .hiddenSize = 64,
                .patchDimension = 12,
                .paddedPatchDimension = 32,
                .intermediateSize = 128,
                .paddedIntermediateSize = 128,
                .mergedHiddenSize = 256,
                .outputHiddenSize = 64,
                .heads = 2,
                .headDimension = 32,
                .positionGridSide = 0,
                .patchSize = 2,
                .spatialMerge = 2,
                .projectorHiddenSize = 64,
                .rowBreaks = true};
    // The installer's check before any download refuses what a start refuses, in the same words.
    const model::VisionLoader headers(argv[2], source, layout, model::SourceContents::Headers);
    const model::VisionLoader loader(argv[2], source, layout);
    if (headers.image().bytes != loader.image().bytes || headers.image().formats != loader.image().formats)
      throw std::runtime_error("the tower bound to its headers plans another image");
    std::string refused;
    try {
      loader.check();
    } catch (const std::exception &e) {
      refused = e.what();
    }
    const model::ImagePlan image = loader.image();
    std::vector<uint8_t> bytes(image.bytes);
    try {
      image.write(bytes, {});
    } catch (const std::exception &e) {
      if (refused != e.what()) throw std::runtime_error("the check's refusal is not the writer's");
      throw;
    }
    if (!refused.empty()) throw std::runtime_error("the check refused a source its writer wrote: " + refused);
    const auto expected = test::readFile(argv[3]);
    const auto differs = std::mismatch(bytes.begin(), bytes.end(), expected.begin(), expected.end());
    if (differs.first != bytes.end() || differs.second != expected.end())
      throw std::runtime_error(
          "the image differs from the oracle from byte " +
          std::to_string(differs.first - bytes.begin()) + " (" +
          std::to_string(bytes.size()) + " written, " +
          std::to_string(expected.size()) + " expected)");
    std::cout << model::weightDigest(bytes) << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
