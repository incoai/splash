#include "model/MuseGlimmerVision.hpp"

#include "metal/abi/Vision.h"
#include "model/SafetensorsCheckpoint.hpp"

#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using vision::Plan;

// The projector type of the tower's mmproj.
constexpr std::string_view kProjectorType = "muse-glimmer-1.5";

// The image's sections in file order, each 16 KiB aligned after the header
// block, and the mmproj tensors each is written from: q's and k's stacked,
// the patch embedding's two frames.
vision::PlannedSections sections(const ops::VisionLayout &l) {
  vision::PlannedSections result;
  // The patch embedding's two frames, one tensor each, which the writer
  // interleaves per channel (Section::patch): not stacked rows.
  result.sections.push_back({{.mlx = {},
                              .gguf = "v.patch_embd.weight",
                              .rows = l.hiddenSize,
                              .columns = l.patchDimension,
                              .storedRows = l.hiddenSize,
                              .storedColumns = l.paddedPatchDimension,
                              .patch = true},
                             {"v.patch_embd.weight", "v.patch_embd.weight.1"}});
  result.add({}, "patch embedding bias", l.hiddenSize);
  result.add({"v.position_embd.weight"}, "v.position_embd.weight", l.positionGridSide * l.positionGridSide,
             l.hiddenSize);
  result.norm("v.pre_ln", l.hiddenSize);
  for (uint32_t i = 0; i < l.depth; ++i) {
    const std::string block = "v.blk." + std::to_string(i) + ".";
    result.norm(block + "ln1", l.hiddenSize);
    result.affine({block + "attn_q.weight", block + "attn_k.weight"}, {block + "attn_q.bias", block + "attn_k.bias"},
                  block + "attn_qk", 2 * l.hiddenSize, l.hiddenSize);
    result.affine({block + "attn_v.weight"}, {block + "attn_v.bias"}, block + "attn_v", l.hiddenSize, l.hiddenSize);
    result.affine({block + "attn_out.weight"}, {block + "attn_out.bias"}, block + "attn_out", l.hiddenSize,
                  l.hiddenSize);
    result.norm(block + "ln2", l.hiddenSize);
    result.affine({block + "ffn_up.weight"}, {block + "ffn_up.bias"}, block + "ffn_up", l.intermediateSize,
                  l.hiddenSize);
    result.affine({block + "ffn_down.weight"}, {block + "ffn_down.bias"}, block + "ffn_down", l.hiddenSize,
                  l.intermediateSize);
  }
  result.norm("v.post_ln", l.hiddenSize);
  result.affine({"mm.0.weight"}, {}, "mm.0", l.projectorHiddenSize, l.mergedHiddenSize);
  result.affine({"mm.1.weight"}, {}, "mm.1", l.projectorHiddenSize, l.projectorHiddenSize);
  result.affine({"mm.2.weight"}, {}, "mm.2", l.outputHiddenSize, l.projectorHiddenSize);
  return result;
}

// Checkpoint modules by their mmproj names. Only the block matrices
// use packed weights, in two distinct group formats.
enum class Storage { Float, Int4, Int8 };

struct Module {
  std::string name;
  Storage storage = Storage::Float;
};

std::map<std::string, Module> checkpointModules(const std::string &prefix, uint32_t depth) {
  const std::string tower = prefix + "vision_tower.";
  std::map<std::string, Module> modules{
      {"v.patch_embd", {tower + "patch_embedder.patch_embedding"}},
      {"v.position_embd", {tower + "patch_embedder.position_embedding_table"}},
      {"v.pre_ln", {tower + "ln_pre"}},
      {"v.post_ln", {tower + "ln_post"}},
      {"mm.0", {prefix + "vision_adapter.fc1"}},
      {"mm.1", {prefix + "vision_adapter.fc2"}},
      {"mm.2", {prefix + "vision_projection"}}};
  for (uint32_t i = 0; i < depth; ++i) {
    const std::string g = "v.blk." + std::to_string(i) + ".";
    const std::string c = tower + "layers." + std::to_string(i) + ".";
    modules[g + "ln1"] = {c + "norm1"};
    modules[g + "attn_q"] = {c + "attn.q_proj", Storage::Int4};
    modules[g + "attn_k"] = {c + "attn.k_proj", Storage::Int4};
    modules[g + "attn_v"] = {c + "attn.v_proj", Storage::Int8};
    modules[g + "attn_out"] = {c + "attn.proj", Storage::Int4};
    modules[g + "ln2"] = {c + "norm2"};
    modules[g + "ffn_up"] = {c + "mlp.fc1", Storage::Int4};
    modules[g + "ffn_down"] = {c + "mlp.fc2", Storage::Int8};
  }
  return modules;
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

} // namespace

Plan museGlimmerVisionPlan(const ops::VisionLayout &layout) {
  return sections(layout).plan(layout.depth, layout.patchSize);
}

// The checkpoint stores one flat two-frame patch per row, and split
// rotation pairs within each Q/K head (including the bias). The image
// uses the same ordering as the mmproj for both.
void bindMuseGlimmerCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout,
                               Plan &plan) {
  const std::string prefix =
      checkpoint.find("model.vision_tower.patch_embedder.patch_embedding.weight") ? "model." : "";
  const auto modules = checkpointModules(prefix, layout.depth);
  const bool packed = checkpoint.find(prefix + "vision_tower.layers.0.attn.q_proj.weight_packed");
  const auto planned = sections(layout);
  if (planned.sections.size() != plan.sections.size() || !layout.headDimension ||
      layout.headDimension % 2 || layout.hiddenSize % layout.headDimension)
    throw std::logic_error("Muse Glimmer vision plan mismatch");
  std::set<std::string, std::less<>> used;
  const auto require = [&](const std::string &name, std::vector<uint64_t> shape, std::string_view type = "") {
    const auto &tensor = checkpoint.require(name);
    if (tensor.shape != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
    if (type.empty() ? tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32"
                     : tensor.dtype != type)
      throw WeightStoreError("unsupported vision tensor type: " + name + " is " + tensor.dtype);
    used.insert(name);
    return tensor;
  };

  for (size_t index = 0; index < plan.sections.size(); ++index) {
    auto &s = plan.sections[index];
    const auto &names = planned.sections[index].tensors;
    const uint32_t rows = s.stacked ? s.rows / names.size() : s.rows;
    const uint32_t cols = s.columns;
    if (s.stacked) s.splitHead = layout.headDimension;
    if (s.patch) s.frameChannelPatch = true;
    for (const auto &gguf : names) {
      if (gguf == "v.patch_embd.weight.1") continue; // both frames in a single matrix
      const auto dot = gguf.rfind('.');
      const auto &module = modules.at(gguf.substr(0, dot));
      const std::string name = module.name + gguf.substr(dot);
      if (!packed || !s.projection || module.storage == Storage::Float) {
        std::vector<uint64_t> shape{rows};
        if (cols > 1) shape.push_back(cols);
        s.inputs.push_back({name, require(name, shape)});
      } else {
        // Preserve each group's F16 scale and (for INT4) minimum.
        const bool four = module.storage == Storage::Int4;
        const std::string weight = four ? name + "_packed" : name;
        vision::Input in{weight, require(weight, {rows, four ? cols / 2 : cols}, four ? "U8" : "I8"),
                         require(name + "_scale", {rows, cols / 32}, "F16")};
        if (four) in.minimum = require(name + "_min", {rows, cols / 32}, "F16");
        s.inputs.push_back(std::move(in));
      }
    }
  }
  for (const auto p : vision::kCheckpointPrefixes)
    for (const auto &name : checkpoint.names(p))
      if (!used.contains(name)) throw WeightStoreError("unused vision tensor: " + name);
  vision::placeQuantizedMatrices(plan, kMuseGlimmerVisionFormats);
}

void bindMuseGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMetadata(gguf, layout);
  vision::bindPlannedSections(gguf, sections(layout), kMuseGlimmerVisionFormats, layout.patchSize, plan);
}

ops::VisionWeights readMuseGlimmerVision(WeightFile &file, const ops::VisionLayout &layout, const Plan &plan) {
  vision::ImageReader read(file, plan, layout.hiddenSize);
  ops::VisionWeights result;
  result.layout = layout;
  result.patchEmbedding = read.affine(layout.hiddenSize, layout.paddedPatchDimension, "patch-embed");
  result.positionTable =
      read.values(uint64_t{layout.positionGridSide} * layout.positionGridSide, layout.hiddenSize, "position-table");
  result.inputNorm = read.norm("input-norm");
  result.blocks.reserve(layout.depth);
  for (uint32_t index = 0; index < layout.depth; ++index) {
    const std::string name = "v.blk." + std::to_string(index) + ".";
    ops::VisionBlock block;
    block.norm1 = read.norm("norm1");
    block.qkv = read.affine(2 * layout.hiddenSize, layout.hiddenSize, "qk", name + "attn_qk.weight");
    block.values = read.affine(layout.hiddenSize, layout.hiddenSize, "v", name + "attn_v.weight");
    block.projection = read.affine(layout.hiddenSize, layout.hiddenSize, "proj", name + "attn_out.weight");
    block.norm2 = read.norm("norm2");
    block.upProjection = read.affine(layout.intermediateSize, layout.hiddenSize, "fc1", name + "ffn_up.weight");
    block.downProjection = read.affine(layout.hiddenSize, layout.intermediateSize, "fc2", name + "ffn_down.weight");
    result.blocks.push_back(std::move(block));
  }
  result.mergerNorm = read.norm("output-norm");
  const uint32_t projector = layout.projectorHiddenSize;
  result.mergerUpProjection = read.affine(projector, layout.mergedHiddenSize, "projector-fc1", "mm.0.weight");
  result.mergerHiddenProjection = read.affine(projector, projector, "projector-fc2", "mm.1.weight");
  result.mergerDownProjection = read.affine(layout.outputHiddenSize, projector, "projection", "mm.2.weight");
  return result;
}

} // namespace splash::model
