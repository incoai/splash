#include "model/Hy4Vision.hpp"

#include "Checked.hpp"
#include "metal/abi/Vision.h"
#include "model/QwenVision.hpp"
#include "model/WeightLayout.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using vision::Plan;
using vision::Section;

// The metadata of a clip hy_v4_flash mmproj of this layout.
void requireMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  const GgufMetadata &metadata = gguf.metadata();
  if (metadata.architecture() != "clip" || metadata.stringValue("clip.projector_type") != "hy_v4_flash")
    throw WeightStoreError("unsupported vision GGUF architecture");
  for (const auto &[key, expected] : std::initializer_list<std::pair<const char *, uint64_t>>{
           {"clip.vision.projection_dim", layout.outputHiddenSize},
           {"clip.vision.patch_size", layout.patchSize},
           {"clip.vision.image_size", uint64_t{layout.positionGridSide} * layout.patchSize},
           {"clip.vision.embedding_length", layout.hiddenSize},
           {"clip.vision.feed_forward_length", layout.intermediateSize},
           {"clip.vision.block_count", layout.depth},
           {"clip.vision.attention.head_count", layout.heads},
           {"clip.vision.spatial_merge_size", layout.spatialMerge},
           {"clip.use_gelu", 1}})
    if (metadata.unsignedValue(key) != expected) throw WeightStoreError(std::string("vision metadata mismatch: ") + key);
  const auto epsilon = metadata.floatValue("clip.vision.attention.layer_norm_epsilon");
  if (!epsilon || !std::isfinite(*epsilon) || std::abs(*epsilon - SPLASH_HY4_VISION_NORM_EPSILON) > 1e-12)
    throw WeightStoreError("vision LayerNorm epsilon mismatch");
  for (const char *key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
    const auto values = gguf.numericArray(key);
    if (!values || values->size() != 3 ||
        !std::all_of(values->begin(), values->end(), [](double x) { return x == 0.5; }))
      throw WeightStoreError("vision image normalization mismatch");
  }
}

// The GGUF dims of a section's input: the patch embedding conv {col, row,
// channel, output}, the 2x2 conv {col, row, channel, output}, the 1x1 conv
// {1, 1, input, output}, a matrix {columns, rows} (q, k and v each a third of
// the rows), a vector {rows / inputs}.
std::vector<uint64_t> tensorShape(const Section &s, const ops::VisionLayout &layout) {
  const uint64_t rows = s.rows / std::max<uint64_t>(s.inputs.size(), 1);
  if (s.gguf == "v.patch_embd.weight") return {layout.patchSize, layout.patchSize, ops::kImageChannels, rows};
  if (s.merge2x2) return {2, 2, layout.hiddenSize, rows};
  if (s.gguf == "mm.2.weight") return {1, 1, s.columns, rows};
  return s.columns == 1 ? std::vector<uint64_t>{rows} : std::vector<uint64_t>{s.columns, rows};
}

} // namespace

Plan hy4VisionPlan(const ops::VisionLayout &l) {
  Plan result{l.depth, l.patchSize, 0, {}};
  const auto add = [&](std::vector<std::string> tensors, uint32_t rows, uint32_t columns = 1,
                       uint32_t storedRows = 0, uint32_t storedColumns = 0, bool merge2x2 = false) {
    Section s{.mlx = {},
              .gguf = tensors.empty() ? std::string() : tensors.front(),
              .rows = rows,
              .columns = columns,
              .storedRows = storedRows ? storedRows : rows,
              .storedColumns = storedColumns ? storedColumns : columns,
              .stacked = tensors.size() > 1,
              .merge2x2 = merge2x2};
    for (auto &name : tensors) s.inputs.push_back({std::move(name), {}});
    result.sections.push_back(std::move(s));
  };
  const auto affine = [&](const std::string &name, uint32_t rows, uint32_t columns, uint32_t storedRows = 0,
                          uint32_t storedColumns = 0, bool merge2x2 = false) {
    add({name + ".weight"}, rows, columns, storedRows, storedColumns, merge2x2);
    add({name + ".bias"}, rows, 1, storedRows);
  };
  const auto norm = [&](const std::string &name) {
    add({name + ".weight"}, l.hiddenSize);
    add({name + ".bias"}, l.hiddenSize);
  };
  affine("v.patch_embd", l.hiddenSize, l.patchDimension);
  add({"v.position_embd.weight"}, l.positionGridSide * l.positionGridSide, l.hiddenSize);
  for (uint32_t i = 0; i < l.depth; ++i) {
    const auto block = "v.blk." + std::to_string(i) + ".";
    norm(block + "ln1");
    add({block + "attn_q.weight", block + "attn_k.weight", block + "attn_v.weight"}, 3 * l.hiddenSize, l.hiddenSize);
    add({block + "attn_q.bias", block + "attn_k.bias", block + "attn_v.bias"}, 3 * l.hiddenSize);
    affine(block + "attn_out", l.hiddenSize, l.hiddenSize);
    norm(block + "ln2");
    affine(block + "ffn_up", l.intermediateSize, l.hiddenSize, l.paddedIntermediateSize);
    affine(block + "ffn_down", l.hiddenSize, l.intermediateSize, 0, l.paddedIntermediateSize);
  }
  add({"mm.pre_norm.weight"}, l.hiddenSize);
  add({}, l.hiddenSize);
  affine("mm.0", l.mergedHiddenSize, l.mergedHiddenSize, 0, 0, true);
  affine("mm.2", l.outputHiddenSize, l.mergedHiddenSize);
  add({"v.image_newline"}, l.outputHiddenSize);
  vision::placeSections(result);
  return result;
}

void bindHy4Mmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMetadata(gguf, layout);
  std::set<std::string, std::less<>> used;
  for (Section &s : plan.sections) {
    const auto shape = tensorShape(s, layout);
    for (vision::Input &in : s.inputs) {
      const GgufTensor &t = gguf.require(in.name);
      if (t.dims != shape) throw WeightStoreError("vision tensor shape mismatch: " + in.name);
      const std::string dtype = ggmlTypeName(t.type);
      if (dtype != "BF16" && dtype != "F16" && dtype != "F32")
        throw WeightStoreError("vision tensor " + in.name + " in " + gguf.source().path().string() + " is " + dtype +
                               "; preparation reads BF16, F16 or F32");
      used.insert(in.name);
      in.tensor = {&gguf.source(), dtype, t.dims, t.offset, t.bytes};
    }
  }
  std::string unused;
  for (const auto &t : gguf.tensors())
    if (!used.contains(t.name)) unused += (unused.empty() ? "" : ", ") + t.name;
  if (!unused.empty())
    throw WeightStoreError("mmproj tensors the vision tower does not use: " + unused + " (" +
                           gguf.source().path().string() + ")");
}

ops::VisionWeights readHy4Vision(WeightFile &file, const ops::VisionLayout &layout, const Plan &plan) {
  ops::VisionWeights result = readQwenVision(file, layout, plan);
  result.newline = file.section(
      checkedMultiply<WeightStoreError>(layout.outputHiddenSize, kBFloat16Bytes, "vision newline bytes"), "newline");
  return result;
}

} // namespace splash::model
