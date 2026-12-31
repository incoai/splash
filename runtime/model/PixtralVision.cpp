#include "model/PixtralVision.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Vision.h"
#include "model/SafetensorsCheckpoint.hpp"

#include <array>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using vision::Plan;

// The text model's row for a row break, which its token table holds too.
constexpr std::string_view kBreakRow = "v.token_embd.img_break";

// The sections in file order.
vision::PlannedSections sections(const ops::VisionLayout &l) {
  vision::PlannedSections result;
  const auto rms = [&](const std::string &name) { result.add({name + ".weight"}, name + ".weight", l.hiddenSize); };
  result.add({"v.patch_embd.weight"}, "v.patch_embd.weight", l.hiddenSize, l.patchDimension, l.paddedPatchDimension);
  result.add({}, "patch embedding bias", l.hiddenSize);
  rms("v.pre_ln");
  for (uint32_t i = 0; i < l.depth; ++i) {
    const std::string block = "v.blk." + std::to_string(i) + ".";
    const auto affine = [&](const std::string &name, uint32_t rows, uint32_t columns) {
      result.affine({block + name + ".weight"}, {}, block + name, rows, columns);
    };
    rms(block + "ln1");
    result.affine({block + "attn_q.weight", block + "attn_k.weight", block + "attn_v.weight"}, {}, block + "attn_qkv",
                  3 * l.hiddenSize, l.hiddenSize);
    affine("attn_out", l.hiddenSize, l.hiddenSize);
    rms(block + "ln2");
    affine("ffn_gate", l.intermediateSize, l.hiddenSize);
    affine("ffn_up", l.intermediateSize, l.hiddenSize);
    affine("ffn_down", l.hiddenSize, l.intermediateSize);
  }
  rms("mm.input_norm");
  result.affine({"mm.patch_merger.weight"}, {}, "mm.patch_merger", l.projectorHiddenSize, l.mergedHiddenSize);
  result.affine({"mm.1.weight"}, {}, "mm.1", l.outputHiddenSize, l.projectorHiddenSize);
  result.affine({"mm.2.weight"}, {}, "mm.2", l.outputHiddenSize, l.outputHiddenSize);
  return result;
}

// The checkpoint's name for each tensor that an mmproj calls NAME.weight.
std::map<std::string, std::string> checkpointModules(const std::string &prefix, uint32_t depth) {
  const std::string tower = prefix + "vision_tower.", projector = prefix + "multi_modal_projector.";
  std::map<std::string, std::string> modules{{"v.patch_embd", tower + "patch_conv"},
                                             {"v.pre_ln", tower + "ln_pre"},
                                             {"mm.input_norm", projector + "norm"},
                                             {"mm.patch_merger", projector + "patch_merger.merging_layer"},
                                             {"mm.1", projector + "linear_1"},
                                             {"mm.2", projector + "linear_2"}};
  for (uint32_t i = 0; i < depth; ++i) {
    const std::string g = "v.blk." + std::to_string(i) + ".";
    const std::string c = tower + "transformer.layers." + std::to_string(i) + ".";
    for (const auto &[gguf, module] : std::initializer_list<std::pair<const char *, const char *>>{
             {"ln1", "attention_norm"},
             {"attn_q", "attention.q_proj"},
             {"attn_k", "attention.k_proj"},
             {"attn_v", "attention.v_proj"},
             {"attn_out", "attention.o_proj"},
             {"ln2", "ffn_norm"},
             {"ffn_gate", "feed_forward.gate_proj"},
             {"ffn_up", "feed_forward.up_proj"},
             {"ffn_down", "feed_forward.down_proj"}})
      modules[g + gguf] = c + module;
  }
  return modules;
}

void requireMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  vision::requireClipMetadata(gguf, "clip.projector_type", "pixtral", layout, SPLASH_RMS_EPSILON_E5,
                              SPLASH_PIXTRAL_VISION_MEAN, SPLASH_PIXTRAL_VISION_DEVIATION);
  if (gguf.metadata().unsignedValue("clip.use_silu") != 1)
    throw WeightStoreError("vision metadata mismatch: clip.use_silu");
  // Files leave the tower's own base out.
  if (const auto base = gguf.metadata().floatValue("clip.rope.freq_base");
      base && *base != SPLASH_PIXTRAL_VISION_ROPE_THETA)
    throw WeightStoreError("vision metadata mismatch: clip.rope.freq_base");
}

} // namespace

Plan pixtralVisionPlan(const ops::VisionLayout &layout) {
  return sections(layout).plan(layout.depth, layout.patchSize);
}

// Transformers' layout splits each q and k head's rotation pairs; the image does not.
void bindPixtralCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout, Plan &plan) {
  const std::string prefix = checkpoint.find("model.vision_tower.patch_conv.weight") ? "model." : "";
  const auto modules = checkpointModules(prefix, layout.depth);
  vision::CheckpointTensors source(checkpoint);
  for (vision::Section &s : plan.sections)
    for (const std::string &gguf : s.tensors) {
      const std::string module = gguf.substr(0, gguf.rfind('.')), name = modules.at(module) + ".weight";
      if (module == "v.patch_embd") {
        const uint64_t p = layout.patchSize;
        const std::vector<uint64_t> mlxPatch{s.rows, p, p, 3}, imagePatch{s.rows, 3, p, p};
        s.inputs.push_back(source.input(name, {mlxPatch, imagePatch}));
        // Only MLX's order needs reordering.
        s.patch = s.inputs.back().tensor.shape == mlxPatch;
        continue;
      }
      const uint64_t rows = s.rows / s.tensors.size();
      s.inputs.push_back(
          source.input(name, {s.columns == 1 ? std::vector<uint64_t>{rows} : std::vector<uint64_t>{rows, s.columns}}));
      if (module.ends_with(".attn_q") || module.ends_with(".attn_k")) s.inputs.back().splitHead = layout.headDimension;
    }
  source.requireAllRead(vision::kCheckpointPrefixes);
  vision::placeQuantizedMatrices(plan);
}

void bindPixtralMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMetadata(gguf, layout);
  vision::bindPlannedSections(gguf, kPixtralVisionFormats, plan, kBreakRow);
}

ops::VisionWeights readPixtralVision(WeightFile &file, const ops::VisionLayout &layout, const Plan &plan) {
  vision::ImageReader read(file, plan, layout.hiddenSize);
  const uint32_t hidden = layout.hiddenSize, wide = layout.intermediateSize, projector = layout.projectorHiddenSize;
  const auto rms = [&](std::string_view label) { return ops::LayerNormWeights{read.values(hidden, 1, label), {}}; };
  ops::VisionWeights result;
  result.layout = layout;
  result.patchEmbedding = read.affine(hidden, layout.paddedPatchDimension, "patch-embed");
  result.inputNorm = rms("input-norm");
  result.blocks.reserve(layout.depth);
  for (uint32_t index = 0; index < layout.depth; ++index) {
    const std::string name = "v.blk." + std::to_string(index) + ".";
    ops::VisionBlock block;
    block.norm1 = rms("norm1");
    block.qkv = read.affine(3 * hidden, hidden, "qkv", name + "attn_qkv.weight");
    block.projection = read.affine(hidden, hidden, "proj", name + "attn_out.weight");
    block.norm2 = rms("norm2");
    block.gateProjection = read.affine(wide, hidden, "gate", name + "ffn_gate.weight");
    block.upProjection = read.affine(wide, hidden, "up", name + "ffn_up.weight");
    block.downProjection = read.affine(hidden, wide, "down", name + "ffn_down.weight");
    result.blocks.push_back(std::move(block));
  }
  result.mergerNorm = rms("merger-norm");
  result.mergerUpProjection = read.affine(projector, layout.mergedHiddenSize, "patch-merger", "mm.patch_merger.weight");
  result.mergerHiddenProjection = read.affine(layout.outputHiddenSize, projector, "projector-fc1", "mm.1.weight");
  result.mergerDownProjection =
      read.affine(layout.outputHiddenSize, layout.outputHiddenSize, "projector-fc2", "mm.2.weight");
  return result;
}

} // namespace splash::model
