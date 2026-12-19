#include "model/MuseGlimmerVision.hpp"

#include "Checked.hpp"
#include "metal/abi/Vision.h"
#include "model/WeightLayout.hpp"

#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using vision::Plan;
using vision::Section;

// The projector type of the tower's mmproj.
constexpr std::string_view kProjectorType = "muse-glimmer-1.5";

// A section of the image and the mmproj tensors it is written from: none for
// a zero bias, q's and k's stacked, the patch embedding's two frames.
struct Planned {
  Section section;
  std::vector<std::string> tensors;
};

// The image's sections in file order, each 16 KiB aligned after the header
// block.
std::vector<Planned> sections(const ops::VisionLayout &l) {
  std::vector<Planned> result;
  const auto add = [&](std::vector<std::string> tensors, std::string label, uint32_t rows, uint32_t columns = 1,
                       bool projection = false) {
    const bool stacked = tensors.size() > 1;
    result.push_back({{.mlx = {},
                       .gguf = std::move(label),
                       .rows = rows,
                       .columns = columns,
                       .storedRows = rows,
                       .storedColumns = columns,
                       .stacked = stacked,
                       .projection = projection},
                      std::move(tensors)});
  };
  // A block's or the projector's matrix, which may be stored as Q4_1 or
  // Q8_0 planes (vision::placeQuantizedMatrices), and its bias, the mmproj's or
  // zeros.
  const auto affine = [&](std::vector<std::string> weights, std::vector<std::string> biases, const std::string &label,
                          uint32_t rows, uint32_t columns) {
    add(std::move(weights), label + ".weight", rows, columns, true);
    add(std::move(biases), label + ".bias", rows);
  };
  const auto norm = [&](const std::string &name) {
    add({name + ".weight"}, name + ".weight", l.hiddenSize);
    add({name + ".bias"}, name + ".bias", l.hiddenSize);
  };
  // The patch embedding's two frames, one tensor each, which the writer
  // interleaves per channel (Section::patch): not stacked rows.
  result.push_back({{.mlx = {},
                     .gguf = "v.patch_embd.weight",
                     .rows = l.hiddenSize,
                     .columns = l.patchDimension,
                     .storedRows = l.hiddenSize,
                     .storedColumns = l.paddedPatchDimension,
                     .patch = true},
                    {"v.patch_embd.weight", "v.patch_embd.weight.1"}});
  add({}, "patch embedding bias", l.hiddenSize);
  add({"v.position_embd.weight"}, "v.position_embd.weight", l.positionGridSide * l.positionGridSide, l.hiddenSize);
  norm("v.pre_ln");
  for (uint32_t i = 0; i < l.depth; ++i) {
    const std::string block = "v.blk." + std::to_string(i) + ".";
    norm(block + "ln1");
    affine({block + "attn_q.weight", block + "attn_k.weight"}, {block + "attn_q.bias", block + "attn_k.bias"},
           block + "attn_qk", 2 * l.hiddenSize, l.hiddenSize);
    affine({block + "attn_v.weight"}, {block + "attn_v.bias"}, block + "attn_v", l.hiddenSize, l.hiddenSize);
    affine({block + "attn_out.weight"}, {block + "attn_out.bias"}, block + "attn_out", l.hiddenSize, l.hiddenSize);
    norm(block + "ln2");
    affine({block + "ffn_up.weight"}, {block + "ffn_up.bias"}, block + "ffn_up", l.intermediateSize, l.hiddenSize);
    affine({block + "ffn_down.weight"}, {block + "ffn_down.bias"}, block + "ffn_down", l.hiddenSize,
           l.intermediateSize);
  }
  norm("v.post_ln");
  affine({"mm.0.weight"}, {}, "mm.0", l.projectorHiddenSize, l.mergedHiddenSize);
  affine({"mm.1.weight"}, {}, "mm.1", l.projectorHiddenSize, l.projectorHiddenSize);
  affine({"mm.2.weight"}, {}, "mm.2", l.outputHiddenSize, l.projectorHiddenSize);
  return result;
}

// The metadata of a clip muse-glimmer-1.5 mmproj of this layout, the image
// size its position grid covers at a merged token a cell (its converter's
// nominal size), and its GELU.
void requireMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  vision::requireClipMetadata(gguf, "clip.vision.projector_type", kProjectorType, layout,
                              SPLASH_MUSE_GLIMMER_VISION_NORM_EPSILON);
  if (gguf.metadata().unsignedValue("clip.vision.image_size") !=
      uint64_t{layout.positionGridSide} * layout.patchSize * layout.spatialMerge)
    throw WeightStoreError("vision metadata mismatch: clip.vision.image_size");
  // Its projector type fixes its activation, GELU; a converter that states
  // it states that (some leave clip.use_gelu out).
  if (const auto gelu = gguf.metadata().unsignedValue("clip.use_gelu"); gelu && *gelu != 1)
    throw WeightStoreError("vision metadata mismatch: clip.use_gelu");
}

// The shape a tensor of the section has in GGUF order (row length first): a
// patch embedding frame's [patch-col, patch-row, channel, output], a stacked
// part's rows of the section's, a vector's.
std::vector<uint64_t> tensorShape(const Section &s, uint32_t parts, uint32_t patchSize) {
  if (s.patch) return {patchSize, patchSize, 3, s.rows};
  const uint64_t rows = s.rows / parts;
  if (s.columns == 1) return {rows};
  return {s.columns, rows};
}

} // namespace

Plan museGlimmerVisionPlan(const ops::VisionLayout &layout) {
  Plan result{layout.depth, layout.patchSize, 0, {}};
  for (auto &[section, tensors] : sections(layout)) result.sections.push_back(std::move(section));
  vision::placeSections(result);
  return result;
}

void bindMuseGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMetadata(gguf, layout);
  const std::vector<Planned> planned = sections(layout);
  if (planned.size() != plan.sections.size()) throw std::logic_error("Muse Glimmer vision plan mismatch");
  std::set<std::string, std::less<>> used;
  for (size_t index = 0; index < planned.size(); ++index) {
    Section &s = plan.sections[index];
    const std::vector<std::string> &tensors = planned[index].tensors;
    const auto parts = static_cast<uint32_t>(s.stacked ? tensors.size() : 1);
    const auto shape = tensorShape(s, parts, layout.patchSize);
    for (const std::string &name : tensors) {
      const GgufTensor &t = gguf.require(name);
      if (t.dims != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      const std::string dtype = ggmlTypeName(t.type);
      const auto refusal = [&](const std::string &reads) {
        return WeightStoreError("vision tensor " + name + " in " + gguf.source().path().string() + " is " + dtype +
                                "; preparation reads " + reads);
      };
      if (dtype != "BF16" && dtype != "F16" && dtype != "F32" && dtype != "Q8_0" && dtype != "Q4_1")
        throw refusal("BF16, F16, F32, Q8_0 or Q4_1");
      // A Q8_0 or Q4_1 block holds 32 values of a row and the writer
      // converts whole blocks, so a row is whole blocks: not a vector's.
      if ((dtype == "Q8_0" || dtype == "Q4_1") && (!s.projection || s.columns % 32))
        throw refusal(dtype + " only in a matrix's rows of whole blocks of 32 values");
      used.insert(name);
      s.inputs.push_back({name, {&gguf.source(), dtype, t.dims, t.offset, t.bytes}});
    }
  }
  std::string unused;
  for (const auto &t : gguf.tensors())
    if (!used.contains(t.name)) unused += (unused.empty() ? "" : ", ") + t.name;
  if (!unused.empty())
    throw WeightStoreError("mmproj tensors the vision tower does not use: " + unused + " (" +
                           gguf.source().path().string() + ")");
  vision::placeQuantizedMatrices(plan);
}

ops::VisionWeights readMuseGlimmerVision(WeightFile &file, const ops::VisionLayout &layout, const Plan &plan) {
  const auto bytes = [](uint64_t rows, uint64_t columns) {
    return checkedMultiply<WeightStoreError>(checkedMultiply<WeightStoreError>(rows, columns, "vision weight elements"),
                                             kBFloat16Bytes, "vision weight bytes");
  };
  // The plan's projections stored as planes, and the format of each, by
  // their section's name.
  std::map<std::string, uint32_t, std::less<>> planes;
  for (const Section &s : plan.sections)
    if (s.quantizedPlanes) planes.emplace(s.gguf, s.planeFormat);
  const auto affine = [&](uint32_t output, uint32_t input, std::string_view label,
                          std::string_view section = {}) -> ops::DenseWeights {
    ops::DenseWeights weights;
    if (const auto found = planes.find(section); found != planes.end()) {
      weights.quantized = readQuantizedSegment(file, label);
      if (weights.quantized.formatId != found->second || weights.quantized.outputSize != output ||
          weights.quantized.inputSize != input)
        throw WeightStoreError("vision quantized matrix does not match the layout: " + std::string(label));
    } else {
      weights.weight = file.section(bytes(output, input), label);
    }
    weights.bias = file.section(bytes(output, 1), label);
    return weights;
  };
  const auto norm = [&](std::string_view label) -> ops::LayerNormWeights {
    return {file.section(bytes(layout.hiddenSize, 1), label), file.section(bytes(layout.hiddenSize, 1), label)};
  };
  ops::VisionWeights result;
  result.layout = layout;
  result.patchEmbedding = affine(layout.hiddenSize, layout.paddedPatchDimension, "patch-embed");
  result.positionTable =
      file.section(bytes(uint64_t{layout.positionGridSide} * layout.positionGridSide, layout.hiddenSize),
                   "position-table");
  result.inputNorm = norm("input-norm");
  result.blocks.reserve(layout.depth);
  for (uint32_t index = 0; index < layout.depth; ++index) {
    const std::string name = "v.blk." + std::to_string(index) + ".";
    ops::VisionBlock block;
    block.norm1 = norm("norm1");
    block.qkv = affine(2 * layout.hiddenSize, layout.hiddenSize, "qk", name + "attn_qk.weight");
    block.values = affine(layout.hiddenSize, layout.hiddenSize, "v", name + "attn_v.weight");
    block.projection = affine(layout.hiddenSize, layout.hiddenSize, "proj", name + "attn_out.weight");
    block.norm2 = norm("norm2");
    block.upProjection = affine(layout.intermediateSize, layout.hiddenSize, "fc1", name + "ffn_up.weight");
    block.downProjection = affine(layout.hiddenSize, layout.intermediateSize, "fc2", name + "ffn_down.weight");
    result.blocks.push_back(std::move(block));
  }
  result.mergerNorm = norm("output-norm");
  const uint32_t projector = layout.projectorHiddenSize;
  result.mergerUpProjection = affine(projector, layout.mergedHiddenSize, "projector-fc1", "mm.0.weight");
  result.mergerHiddenProjection = affine(projector, projector, "projector-fc2", "mm.1.weight");
  result.mergerDownProjection = affine(layout.outputHiddenSize, projector, "projection", "mm.2.weight");
  return result;
}

} // namespace splash::model
