#include "model/MuseGlimmerVision.hpp"

#include "metal/abi/Vision.h"
#include "model/SafetensorsCheckpoint.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using vision::Plan;

constexpr std::string_view kProjectorType = "muse-glimmer-1.5";

// The sections in file order.
vision::PlannedSections sections(const ops::VisionLayout &l) {
  vision::PlannedSections result;
  // Two tensors, one a frame, which the writer interleaves per channel; they are not stacked rows.
  result.sections.push_back({.mlx = {},
                             .gguf = "v.patch_embd.weight",
                             .rows = l.hiddenSize,
                             .columns = l.patchDimension,
                             .storedRows = l.hiddenSize,
                             .storedColumns = l.paddedPatchDimension,
                             .patch = true,
                             .tensors = {"v.patch_embd.weight", "v.patch_embd.weight.1"}});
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

std::map<std::string, std::string> checkpointModules(const std::string &prefix, uint32_t depth) {
  const std::string tower = prefix + "vision_tower.";
  std::map<std::string, std::string> modules{
      {"v.patch_embd", tower + "patch_embedder.patch_embedding"},
      {"v.position_embd", tower + "patch_embedder.position_embedding_table"},
      {"v.pre_ln", tower + "ln_pre"},
      {"v.post_ln", tower + "ln_post"},
      {"mm.0", prefix + "vision_adapter.fc1"},
      {"mm.1", prefix + "vision_adapter.fc2"},
      {"mm.2", prefix + "vision_projection"}};
  for (uint32_t i = 0; i < depth; ++i) {
    const std::string g = "v.blk." + std::to_string(i) + ".";
    const std::string c = tower + "layers." + std::to_string(i) + ".";
    modules[g + "ln1"] = c + "norm1";
    modules[g + "attn_q"] = c + "attn.q_proj";
    modules[g + "attn_k"] = c + "attn.k_proj";
    modules[g + "attn_v"] = c + "attn.v_proj";
    modules[g + "attn_out"] = c + "attn.proj";
    modules[g + "ln2"] = c + "norm2";
    modules[g + "ffn_up"] = c + "mlp.fc1";
    modules[g + "ffn_down"] = c + "mlp.fc2";
  }
  return modules;
}

// The image size of the metadata is the one the position grid covers at one merged token a cell.
void requireMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  vision::requireClipMetadata(gguf, "clip.vision.projector_type", kProjectorType, layout,
                              SPLASH_MUSE_GLIMMER_VISION_NORM_EPSILON);
  if (gguf.metadata().unsignedValue("clip.vision.image_size") !=
      uint64_t{layout.positionGridSide} * layout.patchSize * layout.spatialMerge)
    throw WeightStoreError("vision metadata mismatch: clip.vision.image_size");
  // Some converters leave clip.use_gelu out, as the projector type implies it.
  if (const auto gelu = gguf.metadata().unsignedValue("clip.use_gelu"); gelu && *gelu != 1)
    throw WeightStoreError("vision metadata mismatch: clip.use_gelu");
}

} // namespace

Plan museGlimmerVisionPlan(const ops::VisionLayout &layout) {
  return sections(layout).plan(layout.depth, layout.patchSize);
}

// The checkpoint holds a patch's two frames in one row and splits each head's rotation pairs; the image does neither.
void bindMuseGlimmerCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout,
                               Plan &plan) {
  const std::string prefix =
      checkpoint.find("model.vision_tower.patch_embedder.patch_embedding.weight") ? "model." : "";
  const auto modules = checkpointModules(prefix, layout.depth);
  vision::CheckpointTensors source(checkpoint);
  for (auto &s : plan.sections) {
    const uint32_t rows = s.stacked ? s.rows / s.tensors.size() : s.rows;
    const uint32_t cols = s.columns;
    if (s.stacked) s.splitHead = layout.headDimension;
    if (s.patch) s.frameChannelPatch = true;
    for (const auto &gguf : s.tensors) {
      if (gguf == "v.patch_embd.weight.1") continue; // both frames are in the first tensor
      const auto dot = gguf.rfind('.');
      const std::string name = modules.at(gguf.substr(0, dot)) + gguf.substr(dot);
      if (!checkpoint.find(name + "_scale")) {
        std::vector<uint64_t> shape{rows};
        if (cols > 1) shape.push_back(cols);
        s.inputs.push_back(source.input(name, {shape}));
        continue;
      }
      // Meta's INT4 checkpoint packs the block matrices, some as INT8. Keep each group's F16 scale and, for INT4, its
      // minimum.
      const bool four = checkpoint.find(name + "_packed") != nullptr;
      const std::string weight = four ? name + "_packed" : name;
      vision::Input in{weight, source.require(weight, {rows, four ? cols / 2 : cols}, four ? "U8" : "I8"),
                       four ? GGUF_FMT_Q41 : GGUF_FMT_Q80, source.require(name + "_scale", {rows, cols / 32}, "F16")};
      if (four) in.minimum = source.require(name + "_min", {rows, cols / 32}, "F16");
      s.inputs.push_back(std::move(in));
    }
  }
  source.requireAllRead(vision::kCheckpointPrefixes);
  vision::placeQuantizedMatrices(plan);
}

void bindMuseGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMetadata(gguf, layout);
  vision::bindPlannedSections(gguf, kMuseGlimmerVisionFormats, plan);
}

namespace {

ops::VisionBlock readBlock(vision::ImageReader &read, const ops::VisionLayout &layout, uint32_t index) {
    const std::string name = "v.blk." + std::to_string(index) + ".";
    ops::VisionBlock block;
    block.norm1 = read.norm("norm1");
    block.qkv = read.affine(2 * layout.hiddenSize, layout.hiddenSize, "qk", name + "attn_qk.weight");
    block.values = read.affine(layout.hiddenSize, layout.hiddenSize, "v", name + "attn_v.weight");
    block.projection = read.affine(layout.hiddenSize, layout.hiddenSize, "proj", name + "attn_out.weight");
    block.norm2 = read.norm("norm2");
    block.upProjection = read.affine(layout.intermediateSize, layout.hiddenSize, "fc1", name + "ffn_up.weight");
    block.downProjection = read.affine(layout.hiddenSize, layout.intermediateSize, "fc2", name + "ffn_down.weight");
  return block;
  }

void readBegin(vision::ImageReader &read, const ops::VisionLayout &layout, ops::VisionWeights &result) {
  result.patchEmbedding = read.affine(layout.hiddenSize, layout.paddedPatchDimension, "patch-embed");
  result.positionTable =
      read.values(uint64_t{layout.positionGridSide} * layout.positionGridSide, layout.hiddenSize, "position-table");
  result.inputNorm = read.norm("input-norm");
}

void readEnd(vision::ImageReader &read, const ops::VisionLayout &layout, ops::VisionWeights &result) {
  result.mergerNorm = read.norm("output-norm");
  const uint32_t projector = layout.projectorHiddenSize;
  result.mergerUpProjection = read.affine(projector, layout.mergedHiddenSize, "projector-fc1", "mm.0.weight");
  result.mergerHiddenProjection = read.affine(projector, projector, "projector-fc2", "mm.1.weight");
  result.mergerDownProjection = read.affine(layout.outputHiddenSize, projector, "projection", "mm.2.weight");
}

} // namespace

ops::VisionWeights readMuseGlimmerVision(WeightFile &file, const ops::VisionLayout &layout, const Plan &plan) {
  vision::ImageReader read(file, plan, layout.hiddenSize);
  ops::VisionWeights result;
  result.layout = layout;
  readBegin(read, layout, result);
  result.blocks.reserve(layout.depth);
  for (uint32_t index = 0; index < layout.depth; ++index) result.blocks.push_back(readBlock(read, layout, index));
  readEnd(read, layout, result);
  return result;
}

std::optional<MuseGlimmerVisionParts> splitMuseGlimmerVision(const Plan &plan) {
  MuseGlimmerVisionParts parts;
  parts.ends = {plan.depth, plan.patchSize, 0, {}};
  parts.blocks.assign(plan.depth, {plan.depth, plan.patchSize, 0, {}});
  for (const vision::Section &section : plan.sections) {
    constexpr std::string_view kBlock = "v.blk.";
    if (!section.gguf.starts_with(kBlock)) {
      parts.ends.sections.push_back(section);
      continue;
    }
    parts.blocks.at(std::stoul(section.gguf.substr(kBlock.size()))).sections.push_back(section);
  }
  vision::placeSections(parts.ends);
  for (Plan &block : parts.blocks) vision::placeSections(block);
  // Every block uses the same section views, so another block's image can supply its weights.
  const std::vector<vision::Section> &first = parts.blocks.front().sections;
  for (const Plan &block : parts.blocks)
    if (first.empty() ||
        !std::ranges::equal(first, block.sections, [](const vision::Section &a, const vision::Section &b) {
          return a.offset == b.offset && a.storedRows == b.storedRows && a.storedColumns == b.storedColumns &&
                 a.planeFormat == b.planeFormat;
        }))
      return std::nullopt;
  return parts;
}

void readMuseGlimmerEnds(WeightFile &file, const ops::VisionLayout &layout, const Plan &ends,
                         ops::VisionWeights &result) {
  vision::ImageReader read(file, ends, layout.hiddenSize);
  readBegin(read, layout, result);
  readEnd(read, layout, result);
}

ops::VisionBlock readMuseGlimmerBlock(WeightFile &file, const ops::VisionLayout &layout, const Plan &block,
                                      uint32_t index) {
  vision::ImageReader read(file, block, layout.hiddenSize);
  return readBlock(read, layout, index);
}

} // namespace splash::model
