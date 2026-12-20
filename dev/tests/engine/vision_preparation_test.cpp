// Writes the tiny vision source run_vision_preparation.py writes (depth 2,
// width 8, 2x2 patches; Inkling's of width 32, Muse Glimmer's of width 64)
// and prints its image's SHA-256.
//
//   vision-preparation [inkling-|muse-](safetensors|gguf) DIRECTORY EXPECTED
//   vision-preparation padding DIRECTORY
//
// EXPECTED is an independently serialized file the image must equal; the
// installer's check of the source's headers (SourceContents::Headers) binds
// it as a start does, and its check of the source
// (VisionLoader::check) refuses what the image's writer refuses, and nothing
// else. padding writes a padded section after an unpadded one and checks its
// padding is zero.

#include "TestFiles.hpp"
#include "model/VisionLoader.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightLayout.hpp"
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

// A 1x8 section, then a 2x3 section stored as 2x4, written from one BF16
// source: the second section's rows are staged after the first's, and its
// padding column must still be zero.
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

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "padding") {
      checkPadding(argv[2]);
      std::cout << "padding zero\n";
      return 0;
    }
    if (argc != 4)
      throw std::runtime_error(
          "usage: vision-preparation [inkling-|muse-](safetensors|gguf)|gemma4-safetensors DIRECTORY EXPECTED | "
          "padding DIRECTORY");
    std::string_view format = argv[1];
    const bool inkling = format.starts_with("inkling-"), muse = format.starts_with("muse-");
    if (inkling) format.remove_prefix(std::string_view("inkling-").size());
    if (muse) format.remove_prefix(std::string_view("muse-").size());
    const bool gemma4 = format.starts_with("gemma4-");
    if (gemma4) format.remove_prefix(std::string_view("gemma4-").size());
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
    // Inkling's tower of width 32, so its matrices' rows are whole Q8_0
    // blocks: one frame of 2x2 patches (12 values, stored 16 wide).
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
    // Gemma 4's tower of width 64, so its projector's rows are whole MLX
    // groups of 64: 2x2 patches of 12 values, pooled 3x3 into one row of 64,
    // projected into 16.
    if (gemma4)
      layout = {.tower = ops::VisionTower::Gemma4,
                .depth = 2,
                .hiddenSize = 64,
                .patchDimension = 12,
                .paddedPatchDimension = 12,
                .intermediateSize = 96,
                .paddedIntermediateSize = 128,
                .mergedHiddenSize = 64,
                .outputHiddenSize = 16,
                .heads = 2,
                .headDimension = 32,
                .positionGridSide = 4,
                .patchSize = 2,
                .spatialMerge = 3};
    // Muse Glimmer's tower of width 64, so its q, k and MLP rows are whole
    // 64-row plane tiles: two frames of 2x2 patches (24 values, stored 32
    // wide), and a projector of 64 between its three matrices.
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
    // The installer's check of the tower's headers, before any download,
    // binds it as a start does: it refuses the same names, types and shapes,
    // in the same words, and plans the same image of what only its values
    // refuse.
    const model::VisionLoader headers(argv[2], source, layout, model::SourceContents::Headers);
    const model::VisionLoader loader(argv[2], source, layout);
    if (headers.image().bytes != loader.image().bytes || headers.image().formats != loader.image().formats)
      throw std::runtime_error("the tower bound to its headers plans another image");
    // The installer's check (VisionLoader::check) prepares the image as a
    // start does: it refuses what the writer refuses, in the writer's words,
    // and nothing the writer writes.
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
