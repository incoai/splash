#include "model/InklingVision.hpp"

#include "metal/abi/Vision.h"
#include "model/SafetensorsCheckpoint.hpp"

#include <algorithm>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using vision::Plan;
using vision::Section;

// The sections in file order.
vision::PlannedSections sections(const ops::VisionLayout &l) {
  vision::PlannedSections result;
  result.add({"v.patch_embd.weight"}, "v.patch_embd.weight", l.hiddenSize, l.patchDimension, l.paddedPatchDimension);
  result.add({}, "patch embedding bias", l.hiddenSize);
  result.add({"v.position_embd.weight"}, "v.position_embd.weight", l.positionGridSide * l.positionGridSide,
             l.hiddenSize);
  result.add({"v.class_embd", "v.class_position_embd.weight"}, "class token", 2, l.hiddenSize);
  result.norm("v.pre_ln", l.hiddenSize);
  for (uint32_t i = 0; i < l.depth; ++i) {
    const std::string block = "v.blk." + std::to_string(i) + ".";
    result.norm(block + "ln1", l.hiddenSize);
    result.affine({block + "attn_q.weight", block + "attn_k.weight", block + "attn_v.weight"},
                  {block + "attn_q.bias", block + "attn_k.bias", block + "attn_v.bias"}, block + "attn_qkv",
                  3 * l.hiddenSize, l.hiddenSize);
    result.affine({block + "attn_out.weight"}, {block + "attn_out.bias"}, block + "attn_out", l.hiddenSize,
                  l.hiddenSize);
    result.add({block + "ls1.weight"}, block + "ls1.weight", l.hiddenSize);
    result.norm(block + "ln2", l.hiddenSize);
    result.affine({block + "ffn_up.weight"}, {block + "ffn_up.bias"}, block + "ffn_up", l.intermediateSize,
                  l.hiddenSize);
    result.affine({block + "ffn_down.weight"}, {block + "ffn_down.bias"}, block + "ffn_down", l.hiddenSize,
                  l.intermediateSize);
    result.add({block + "ls2.weight"}, block + "ls2.weight", l.hiddenSize);
  }
  result.affine({"mm.1.weight"}, {}, "mm.1", l.mergedHiddenSize, l.mergedHiddenSize);
  result.affine({"mm.2.weight"}, {}, "mm.2", l.outputHiddenSize, l.mergedHiddenSize);
  return result;
}

// The image size of the metadata is the one the position grid covers.
void requireMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  vision::requireClipMetadata(gguf, "clip.vision.projector_type", "inkling2v", layout,
                              SPLASH_INKLING_VISION_NORM_EPSILON);
  if (gguf.metadata().unsignedValue("clip.vision.image_size") != uint64_t{layout.positionGridSide} * layout.patchSize)
    throw WeightStoreError("vision metadata mismatch: clip.vision.image_size");
}

// How checkpoints name the tower's tensors: transformers' names, the release's own, and conversions that rename the
// prefix of either.
struct CheckpointNames {
  std::string_view tower;     // the backbone's prefix
  std::string_view projector; // proj_in's and proj_out's, or empty for the merger's
  bool release;               // the release's block names (ln_1, ls_1.gamma, mlp.c_fc)
  bool positionWeight;        // position_embedding.weight, not position_embedding
  std::string_view owner;     // the prefix of all of the tower's tensors
};
constexpr CheckpointNames kCheckpointNames[] = {
    {"model.vision_tower.", "", false, true, "model.vision_tower."},
    {"model.visual.backbone.", "model.visual.", true, false, "model.visual."},
    {"vision_tower.backbone.", "vision_tower.", true, false, "vision_tower."},
    {"vision_tower.", "vision_tower.", false, false, "vision_tower."},
};
// The installer keeps these prefixes out of the target's shards.
static_assert(std::ranges::all_of(kCheckpointNames, [](const CheckpointNames &names) {
  return std::ranges::find(vision::kCheckpointPrefixes, names.owner) != std::ranges::end(vision::kCheckpointPrefixes);
}));

// Told by the patch embedding; without one transformers' names, which the refusal then names.
const CheckpointNames &checkpointNames(const SafetensorsCheckpoint &checkpoint) {
  for (const CheckpointNames &names : kCheckpointNames)
    if (checkpoint.find(std::string(names.tower) + "embeddings.patch_embedding.weight")) return names;
  return kCheckpointNames[0];
}

// The checkpoint's name for the tensor that an mmproj calls `gguf`.
std::string checkpointName(const std::string &gguf, const CheckpointNames &names) {
  const bool release = names.release;
  const std::string tower(names.tower), projector(names.projector);
  const std::string embeddings = tower + "embeddings.";
  if (gguf == "v.patch_embd.weight") return embeddings + "patch_embedding.weight";
  if (gguf == "v.position_embd.weight")
    return embeddings + (names.positionWeight ? "position_embedding.weight" : "position_embedding");
  if (gguf == "v.class_embd") return embeddings + "class_embedding";
  if (gguf == "v.class_position_embd.weight") return embeddings + "cls_position_embedding";
  if (gguf == "mm.1.weight") return projector.empty() ? tower + "merger.linear_1.weight" : projector + "proj_in.weight";
  if (gguf == "mm.2.weight") return projector.empty() ? tower + "merger.linear_2.weight" : projector + "proj_out.weight";
  const auto suffix = gguf.substr(gguf.rfind('.'));  // .weight or .bias
  const auto stem = gguf.substr(0, gguf.size() - suffix.size());
  if (stem == "v.pre_ln") return tower + (release ? "ln_pre" : "pre_layernorm") + suffix;
  const std::string blockPrefix = "v.blk.";
  if (stem.rfind(blockPrefix, 0) != 0) throw std::logic_error("unknown Inkling vision tensor " + gguf);
  const auto dot = stem.find('.', blockPrefix.size());
  const std::string layer = tower + "layers." + stem.substr(blockPrefix.size(), dot - blockPrefix.size()) + ".";
  const std::string part = stem.substr(dot + 1);
  if (part == "ln1") return layer + (release ? "ln_1" : "layernorm_before") + suffix;
  if (part == "ln2") return layer + (release ? "ln_2" : "layernorm_after") + suffix;
  if (part == "attn_q" || part == "attn_k" || part == "attn_v")
    return layer + "self_attn." + part.substr(5) + "_proj" + suffix;
  if (part == "attn_out") return layer + "self_attn.out_proj" + suffix;
  if (part == "ffn_up") return layer + (release ? "mlp.c_fc" : "mlp.fc1") + suffix;
  if (part == "ffn_down") return layer + (release ? "mlp.c_proj" : "mlp.fc2") + suffix;
  // A LayerScale is a vector of its own.
  if (part == "ls1") return layer + (release ? "ls_1.gamma" : "lambda_1");
  if (part == "ls2") return layer + (release ? "ls_2.gamma" : "lambda_2");
  throw std::logic_error("unknown Inkling vision tensor " + gguf);
}

// Row-major, for one of the `parts` tensors stacked in the section.
std::vector<uint64_t> checkpointShape(const Section &s, uint32_t parts) {
  const uint64_t rows = s.rows / parts;
  if (s.columns == 1) return {rows};
  if (rows == 1) return {s.columns};
  return {rows, s.columns};
}

} // namespace

Plan inklingVisionPlan(const ops::VisionLayout &layout) {
  return sections(layout).plan(layout.depth, layout.patchSize);
}

void bindInklingMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMetadata(gguf, layout);
  vision::bindPlannedSections(gguf, kInklingVisionFormats, plan);
}

void bindInklingCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &, Plan &plan) {
  const CheckpointNames &names = checkpointNames(checkpoint);
  vision::CheckpointTensors source(checkpoint);
  for (Section &s : plan.sections) {
    const auto shape = checkpointShape(s, static_cast<uint32_t>(std::max<size_t>(s.tensors.size(), 1)));
    for (const std::string &gguf : s.tensors) s.inputs.push_back(source.input(checkpointName(gguf, names), {shape}));
    // The checkpoint orders a patch's values [patch-row, patch-col, channel]; the writer reorders them.
    if (s.gguf == "v.patch_embd.weight") s.patch = true;
  }
  source.requireAllRead(std::span(&names.owner, 1));
  vision::placeQuantizedMatrices(plan);
}

ops::VisionWeights readInklingVision(WeightFile &file, const ops::VisionLayout &layout, const Plan &plan) {
  vision::ImageReader read(file, plan, layout.hiddenSize);
  ops::VisionWeights result;
  result.layout = layout;
  result.patchEmbedding = read.affine(layout.hiddenSize, layout.paddedPatchDimension, "patch-embed");
  result.positionTable =
      read.values(uint64_t{layout.positionGridSide} * layout.positionGridSide, layout.hiddenSize, "position-table");
  result.classToken = read.values(2, layout.hiddenSize, "class-token");
  result.inputNorm = read.norm("input-norm");
  result.blocks.reserve(layout.depth);
  for (uint32_t index = 0; index < layout.depth; ++index) {
    const std::string name = "v.blk." + std::to_string(index) + ".";
    ops::VisionBlock block;
    block.norm1 = read.norm("norm1");
    block.qkv = read.affine(3 * layout.hiddenSize, layout.hiddenSize, "qkv", name + "attn_qkv.weight");
    // The order of the file: each output projection's LayerScale follows its bias.
    block.projection = read.affine(layout.hiddenSize, layout.hiddenSize, "proj", name + "attn_out.weight");
    block.projection.scale = read.values(layout.hiddenSize, 1, "ls1");
    block.norm2 = read.norm("norm2");
    block.upProjection = read.affine(layout.intermediateSize, layout.hiddenSize, "fc1", name + "ffn_up.weight");
    block.downProjection = read.affine(layout.hiddenSize, layout.intermediateSize, "fc2", name + "ffn_down.weight");
    block.downProjection.scale = read.values(layout.hiddenSize, 1, "ls2");
    result.blocks.push_back(std::move(block));
  }
  result.mergerUpProjection =
      read.affine(layout.mergedHiddenSize, layout.mergedHiddenSize, "merger-fc1", "mm.1.weight");
  result.mergerDownProjection =
      read.affine(layout.outputHiddenSize, layout.mergedHiddenSize, "merger-fc2", "mm.2.weight");
  return result;
}

} // namespace splash::model
