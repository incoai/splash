#include "model/GlimmerVision.hpp"

#include "Checked.hpp"
#include "metal/abi/Vision.h"
#include "model/WeightLayout.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using vision::Plan;
using vision::Section;

// A section of the image and the mmproj tensors it is written from: none for
// a zero bias, two summed for the patch embedding's frames, several stacked
// for q, k and v.
struct Planned {
  Section section;
  std::vector<std::string> tensors;
};

// The projector's first matrix's column order: image column 1536 j + k (patch
// j of a 2x2 unit, value k) is the mmproj's column 4k + j.
std::vector<uint32_t> mergedColumnOrder(const ops::VisionLayout &l) {
  const uint32_t units = l.spatialMerge * l.spatialMerge;
  std::vector<uint32_t> order(l.mergedHiddenSize);
  for (uint32_t j = 0; j < units; ++j)
    for (uint32_t k = 0; k < l.hiddenSize; ++k) order[j * l.hiddenSize + k] = k * units + j;
  return order;
}

std::vector<Planned> sections(const ops::VisionLayout &l) {
  std::vector<Planned> result;
  const auto add = [&](std::vector<std::string> tensors, std::string label, uint32_t rows, uint32_t columns = 1,
                       uint32_t storedColumns = 0) {
    const bool stacked = tensors.size() > 1 && label != "v.patch_embd.weight";
    result.push_back({{.mlx = {},
                       .gguf = std::move(label),
                       .rows = rows,
                       .columns = columns,
                       .storedRows = rows,
                       .storedColumns = storedColumns ? storedColumns : columns,
                       .patch = false,
                       .stacked = stacked,
                       .rounded = true},
                      std::move(tensors)});
  };
  const auto norm = [&](const std::string &name) {
    add({name + ".weight"}, name + ".weight", l.hiddenSize);
    add({name + ".bias"}, name + ".bias", l.hiddenSize);
  };
  add({"v.patch_embd.weight", "v.patch_embd.weight.1"}, "v.patch_embd.weight", l.hiddenSize, l.patchDimension,
      l.paddedPatchDimension);
  result.back().section.patch = true;
  add({}, "patch embedding bias", l.hiddenSize);
  add({"v.position_embd.weight"}, "v.position_embd.weight", l.positionGridSide * l.positionGridSide, l.hiddenSize);
  norm("v.pre_ln");
  for (uint32_t i = 0; i < l.depth; ++i) {
    const std::string block = "v.blk." + std::to_string(i) + ".";
    norm(block + "ln1");
    add({block + "attn_q.weight", block + "attn_k.weight", block + "attn_v.weight"}, block + "attn_qkv.weight",
        3 * l.hiddenSize, l.hiddenSize);
    add({block + "attn_q.bias", block + "attn_k.bias", block + "attn_v.bias"}, block + "attn_qkv.bias",
        3 * l.hiddenSize);
    add({block + "attn_out.weight"}, block + "attn_out.weight", l.hiddenSize, l.hiddenSize);
    add({block + "attn_out.bias"}, block + "attn_out.bias", l.hiddenSize);
    norm(block + "ln2");
    add({block + "ffn_up.weight"}, block + "ffn_up.weight", l.intermediateSize, l.hiddenSize);
    add({block + "ffn_up.bias"}, block + "ffn_up.bias", l.intermediateSize);
    add({block + "ffn_down.weight"}, block + "ffn_down.weight", l.hiddenSize, l.intermediateSize);
    add({block + "ffn_down.bias"}, block + "ffn_down.bias", l.hiddenSize);
  }
  norm("v.post_ln");
  add({"mm.0.weight"}, "mm.0.weight", l.projectorHiddenSize, l.mergedHiddenSize);
  result.back().section.columnOrder = mergedColumnOrder(l);
  add({}, "mm.0.bias", l.projectorHiddenSize);
  add({"mm.1.weight"}, "mm.1.weight", l.projectorHiddenSize, l.projectorHiddenSize);
  add({}, "mm.1.bias", l.projectorHiddenSize);
  add({"mm.2.weight"}, "mm.2.weight", l.outputHiddenSize, l.projectorHiddenSize);
  add({}, "mm.2.bias", l.outputHiddenSize);
  return result;
}

// The metadata of a clip muse-glimmer-1.5 mmproj of this layout: its sizes,
// LayerNorm epsilon and normalization (mean and deviation 0.5).
void requireMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  const GgufMetadata &metadata = gguf.metadata();
  if (metadata.architecture() != "clip" || metadata.stringValue("clip.vision.projector_type") != "muse-glimmer-1.5")
    throw WeightStoreError("unsupported vision GGUF architecture");
  for (const auto &[key, expected] : std::initializer_list<std::pair<const char *, uint64_t>>{
           {"clip.vision.projection_dim", layout.outputHiddenSize},
           {"clip.vision.patch_size", layout.patchSize},
           {"clip.vision.embedding_length", layout.hiddenSize},
           {"clip.vision.feed_forward_length", layout.intermediateSize},
           {"clip.vision.block_count", layout.depth},
           {"clip.vision.attention.head_count", layout.heads},
           {"clip.vision.spatial_merge_size", layout.spatialMerge},
           {"clip.use_gelu", 1}})
    if (metadata.unsignedValue(key) != expected) throw WeightStoreError(std::string("vision metadata mismatch: ") + key);
  // GGUF states the epsilon as an F32.
  const auto epsilon = metadata.floatValue("clip.vision.attention.layer_norm_epsilon");
  if (!epsilon || !std::isfinite(*epsilon) ||
      static_cast<float>(*epsilon) != static_cast<float>(SPLASH_GLIMMER_VISION_NORM_EPSILON))
    throw WeightStoreError("vision LayerNorm epsilon mismatch");
  for (const char *key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
    const auto values = gguf.numericArray(key);
    if (!values || values->size() != 3 ||
        !std::all_of(values->begin(), values->end(), [](double x) { return x == 0.5; }))
      throw WeightStoreError("vision image normalization mismatch");
  }
}

// The shape a tensor of the section has in GGUF order (row length first):
// a patch frame's [patch-col, patch-row, channel, output], a stacked part's
// rows of the section's, a vector's.
std::vector<uint64_t> tensorShape(const Section &s, uint32_t parts, uint32_t patchSize) {
  if (s.patch) return {patchSize, patchSize, 3, s.rows};
  const uint64_t rows = s.rows / parts;
  if (s.columns == 1) return {rows};
  return {s.columns, rows};
}

} // namespace

Plan glimmerVisionPlan(const ops::VisionLayout &layout) {
  Plan result{layout.depth, layout.patchSize, 0, {}};
  for (auto &[section, tensors] : sections(layout)) result.sections.push_back(std::move(section));
  vision::placeSections(result);
  return result;
}

void bindGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMetadata(gguf, layout);
  const std::vector<Planned> planned = sections(layout);
  if (planned.size() != plan.sections.size()) throw std::logic_error("Glimmer vision plan mismatch");
  std::set<std::string, std::less<>> used;
  for (size_t index = 0; index < planned.size(); ++index) {
    Section &s = plan.sections[index];
    const std::vector<std::string> &tensors = planned[index].tensors;
    const uint32_t parts = s.stacked ? static_cast<uint32_t>(tensors.size()) : 1;
    const auto shape = tensorShape(s, parts, layout.patchSize);
    for (const std::string &name : tensors) {
      const GgufTensor &t = gguf.require(name);
      if (t.dims != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      const std::string dtype = ggmlTypeName(t.type);
      const bool blocks = dtype == "Q8_0" || dtype == "Q4_1";
      if (!blocks && dtype != "BF16" && dtype != "F16" && dtype != "F32")
        throw WeightStoreError("vision tensor " + name + " in " + gguf.source().path().string() + " is " + dtype +
                               "; preparation reads BF16, F16, F32, Q8_0 or Q4_1");
      // A block holds 32 values of a row and the writer widens whole blocks.
      if (blocks && s.columns % 32)
        throw WeightStoreError("vision tensor " + name + " is " + dtype + " in rows not of whole 32-value blocks");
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
  vision::placeSections(plan);
}

ops::VisionWeights readGlimmerVision(WeightFile &file, const ops::VisionLayout &layout, float textEpsilon) {
  const auto bytes = [](uint64_t rows, uint64_t columns) {
    return checkedMultiply<WeightStoreError>(checkedMultiply<WeightStoreError>(rows, columns, "vision weight elements"),
                                             kBFloat16Bytes, "vision weight bytes");
  };
  const auto affine = [&](uint32_t output, uint32_t input, std::string_view label) -> ops::DenseWeights {
    ops::DenseWeights weights;
    weights.weight = file.section(bytes(output, input), label);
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
    ops::VisionBlock block;
    block.norm1 = norm("norm1");
    block.qkv = affine(3 * layout.hiddenSize, layout.hiddenSize, "qkv");
    block.projection = affine(layout.hiddenSize, layout.hiddenSize, "proj");
    block.norm2 = norm("norm2");
    block.upProjection = affine(layout.intermediateSize, layout.hiddenSize, "fc1");
    block.downProjection = affine(layout.hiddenSize, layout.intermediateSize, "fc2");
    result.blocks.push_back(std::move(block));
  }
  result.mergerNorm = norm("output-norm");
  result.mergerUpProjection = affine(layout.projectorHiddenSize, layout.mergedHiddenSize, "projector-fc1");
  result.mergerDownProjection = affine(layout.projectorHiddenSize, layout.projectorHiddenSize, "projector-fc2");
  result.mergerOutputProjection = affine(layout.outputHiddenSize, layout.projectorHiddenSize, "projector-out");
  result.outputNormEpsilon = textEpsilon;
  return result;
}

} // namespace splash::model
