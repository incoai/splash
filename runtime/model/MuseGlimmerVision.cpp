#include "model/MuseGlimmerVision.hpp"

#include "Checked.hpp"
#include "metal/abi/GlimmerVision.h"
#include "model/GgufFile.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightLayout.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace vision {
namespace {

// The source tensors of one section: MLX's names (without the original
// checkpoint's "model." prefix) and the mmproj's, one each, or one per part
// of a stacked section, none for a zero bias; whether its rows are rotated
// heads (the q and k of a block), which a GGUF holds interleaved; and
// whether it is the mmproj's patch embedding, the two frames summed.
struct Parts {
  std::vector<std::string> mlx, gguf;
  bool rotary = false;
};

struct Planned {
  Plan plan;
  std::vector<Parts> parts;
};

// The tower's sections in file order (readMuseGlimmerVision reads them in
// the same order), each placed after the header block.
Planned planned(const ops::VisionLayout &l) {
  const uint32_t adapter = l.projectorHiddenSize;
  Planned result{{l.depth, l.patchSize, 0, {}}, {}};
  auto &sections = result.plan.sections;
  const auto add = [&](Parts parts, uint32_t rows, uint32_t columns = 1, uint32_t storedColumns = 0) {
    Section section{parts.mlx.empty() ? "" : parts.mlx.front(), parts.gguf.empty() ? "" : parts.gguf.front(), rows,
                    columns, rows, storedColumns ? storedColumns : columns};
    section.stacked = parts.mlx.size() > 1;
    sections.push_back(std::move(section));
    result.parts.push_back(std::move(parts));
  };
  const auto one = [](std::string mlx, std::string gguf) { return Parts{{std::move(mlx)}, {std::move(gguf)}}; };
  const auto norm = [&](const std::string &mlx, const std::string &gguf) {
    add(one(mlx + ".weight", gguf + ".weight"), l.hiddenSize);
    add(one(mlx + ".bias", gguf + ".bias"), l.hiddenSize);
  };
  const auto affine = [&](const std::string &mlx, const std::string &gguf, uint32_t rows, uint32_t columns) {
    add(one(mlx + ".weight", gguf + ".weight"), rows, columns);
    sections.back().projection = true;
    add(one(mlx + ".bias", gguf + ".bias"), rows);
  };
  add(one("vision_tower.patch_embedder.patch_embedding.weight", "v.patch_embd.weight"), l.hiddenSize,
      l.patchDimension, l.paddedPatchDimension);
  add({}, l.hiddenSize);
  add(one("vision_tower.patch_embedder.position_embedding_table.weight", "v.position_embd.weight"),
      l.positionGridSide * l.positionGridSide, l.hiddenSize);
  norm("vision_tower.ln_pre", "v.pre_ln");
  for (uint32_t i = 0; i < l.depth; ++i) {
    const auto mlx = "vision_tower.layers." + std::to_string(i) + ".", gguf = "v.blk." + std::to_string(i) + ".";
    norm(mlx + "norm1", gguf + "ln1");
    for (const char *kind : {".weight", ".bias"}) {
      Parts qkv;
      for (const char *projection : {"q", "k", "v"}) {
        qkv.mlx.push_back(mlx + "attn." + projection + "_proj" + kind);
        qkv.gguf.push_back(gguf + "attn_" + projection + kind);
      }
      qkv.rotary = true;
      const bool weight = std::string(kind) == ".weight";
      add(std::move(qkv), 3 * l.hiddenSize, weight ? l.hiddenSize : 1);
      sections.back().projection = weight;
    }
    affine(mlx + "attn.proj", gguf + "attn_out", l.hiddenSize, l.hiddenSize);
    norm(mlx + "norm2", gguf + "ln2");
    affine(mlx + "mlp.fc1", gguf + "ffn_up", l.intermediateSize, l.hiddenSize);
    affine(mlx + "mlp.fc2", gguf + "ffn_down", l.hiddenSize, l.intermediateSize);
  }
  norm("vision_tower.ln_post", "v.post_ln");
  add(one("vision_adapter.fc1.weight", "mm.0.weight"), adapter, l.mergedHiddenSize);
  sections.back().mergeChannels = l.hiddenSize;
  add({}, adapter);
  add(one("vision_adapter.fc2.weight", "mm.1.weight"), adapter, adapter);
  sections.back().projection = true;
  add({}, adapter);
  add(one("vision_projection.weight", "mm.2.weight"), l.outputHiddenSize, adapter);
  add({}, l.outputHiddenSize);
  placeSections(result.plan);
  return result;
}

// GGML's quantized types an mmproj's matrices may be (its Q8_0 and
// K-quant projectors').
bool ggmlQuantized(const std::string &dtype) { return dtype == "Q8_0" || dtype == "Q4_K" || dtype == "Q6_K"; }

// A source tensor of a dtype preparation reads; GGML's Q8_0, Q4_K or Q6_K
// where `ggml` (an mmproj's matrices).
Input input(std::string name, SourceTensor tensor, bool ggml = false) {
  if (tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32" && !(ggml && ggmlQuantized(tensor.dtype)))
    throw WeightStoreError("vision tensor " + name + " in " + tensor.file->path().string() + " is " + tensor.dtype +
                           "; preparation reads BF16, F16 or F32" + (ggml ? ", Q8_0, Q4_K or Q6_K" : ""));
  return {std::move(name), std::move(tensor)};
}

} // namespace
} // namespace vision

using vision::Plan;
using vision::Section;

Plan museGlimmerVisionPlan(const ops::VisionLayout &layout) { return vision::planned(layout).plan; }

void bindMuseGlimmerCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout, Plan &plan) {
  const vision::Planned names = vision::planned(layout);
  // The original checkpoint names the tower model.vision_tower.*.
  const std::string prefix =
      checkpoint.find("model.vision_tower.patch_embedder.patch_embedding.weight") ? "model." : "";
  for (size_t index = 0; index < plan.sections.size(); ++index) {
    Section &s = plan.sections[index];
    const vision::Parts &parts = names.parts[index];
    const uint32_t partRows = parts.mlx.empty() ? s.rows : s.rows / uint32_t(parts.mlx.size());
    for (const std::string &part : parts.mlx) {
      const std::string name = prefix + part;
      const SourceTensor &tensor = vision::checkpointTensor(checkpoint, name);
      const std::vector<uint64_t> shape =
          s.columns == 1 ? std::vector<uint64_t>{partRows} : std::vector<uint64_t>{partRows, s.columns};
      if (tensor.shape != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      s.inputs.push_back(vision::input(name, tensor));
    }
  }
}

namespace {

// The metadata of a clip muse-glimmer mmproj of this layout. The projector
// type is versioned with the model: 1.0's mmprojs state it as
// clip.projector_type, 1.5's under clip.vision's key as muse-glimmer-1.5,
// as the installer's GLIMMER_PROJECTOR_TYPES reads either.
void requireMuseGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout) {
  const GgufMetadata &metadata = gguf.metadata();
  std::optional<std::string> projector = metadata.stringValue("clip.projector_type");
  if (!projector) projector = metadata.stringValue("clip.vision.projector_type");
  if (metadata.architecture() != "clip" || (projector != "muse-glimmer" && projector != "muse-glimmer-1.5"))
    throw WeightStoreError("unsupported vision GGUF architecture");
  for (const auto &[key, expected] : std::initializer_list<std::pair<const char *, uint64_t>>{
           {"clip.vision.projection_dim", layout.outputHiddenSize},
           {"clip.vision.patch_size", layout.patchSize},
           {"clip.vision.embedding_length", layout.hiddenSize},
           {"clip.vision.feed_forward_length", layout.intermediateSize},
           {"clip.vision.block_count", layout.depth},
           {"clip.vision.attention.head_count", layout.heads}})
    if (metadata.unsignedValue(key) != expected) throw WeightStoreError(std::string("vision metadata mismatch: ") + key);
  // A projector that states no merge merges 2x2.
  if (const auto merge = metadata.unsignedValue("clip.vision.spatial_merge_size"); merge && *merge != layout.spatialMerge)
    throw WeightStoreError("vision metadata mismatch: clip.vision.spatial_merge_size");
  const auto epsilon = metadata.floatValue("clip.vision.attention.layer_norm_epsilon");
  if (!epsilon || !std::isfinite(*epsilon) || std::abs(*epsilon - SPLASH_GLIMMER_VISION_NORM_EPSILON) > 1e-12)
    throw WeightStoreError("vision LayerNorm epsilon mismatch");
  for (const char *key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
    const auto values = gguf.numericArray(key);
    if (!values || values->size() != 3 ||
        !std::all_of(values->begin(), values->end(), [](double x) { return x == 0.5; }))
      throw WeightStoreError("vision image normalization mismatch");
  }
}

} // namespace

// A GGUF converter sums the patch embedding's two frames into one
// [channel, patch-row, patch-col] weight, which the image holds as the first
// frame's (the second's columns stay zero: patchify repeats the frame), and
// writes the q and k rows of each head interleaved. 1.5's mmprojs
// keep the frames apart instead, as a Qwen mmproj does (v.patch_embd.weight
// and .weight.1), which the image holds each as its own frame's.
void bindMuseGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMuseGlimmerMmproj(gguf, layout);
  vision::Planned names = vision::planned(layout);
  const uint64_t p = layout.patchSize;
  const bool frames = gguf.find("v.patch_embd.weight.1") != nullptr;
  if (frames) names.parts.front().gguf.push_back("v.patch_embd.weight.1");
  std::set<std::string, std::less<>> used;
  for (size_t index = 0; index < plan.sections.size(); ++index) {
    Section &s = plan.sections[index];
    const vision::Parts &parts = names.parts[index];
    const bool patch = index == 0;
    if (patch && !frames) {
      s.columns = layout.patchDimension / 2;
      s.rounds = true;
    }
    const uint32_t partRows =
        parts.gguf.empty() || patch ? s.rows : s.rows / uint32_t(parts.gguf.size());
    for (size_t part = 0; part < parts.gguf.size(); ++part) {
      const std::string &name = parts.gguf[part];
      const GgufTensor &t = gguf.require(name);
      const std::vector<uint64_t> shape = patch           ? std::vector<uint64_t>{p, p, 3, s.rows}
                                          : s.columns == 1 ? std::vector<uint64_t>{partRows}
                                                           : std::vector<uint64_t>{s.columns, partRows};
      if (t.dims != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      used.insert(name);
      // The patch embedding is not quantized.
      vision::Input in = vision::input(name, {&gguf.source(), ggmlTypeName(t.type), t.dims, t.offset, t.bytes}, !patch);
      // The v rows are not rotated.
      if (parts.rotary && part < 2) in.interleavedHead = layout.headDimension;
      s.inputs.push_back(std::move(in));
    }
  }
  std::string unused;
  for (const auto &t : gguf.tensors())
    if (!used.contains(t.name)) unused += (unused.empty() ? "" : ", ") + t.name;
  if (!unused.empty())
    throw WeightStoreError("mmproj tensors the vision tower does not use: " + unused + " (" +
                           gguf.source().path().string() + ")");
  // A block's Q8_0 matrix and the adapter's second stay Q8_0 planes, as an
  // Inkling mmproj's do: 34 bytes a block of 32 values against BF16's 64,
  // 1.6 GiB less over the 50 blocks. A K-quant matrix, the adapter's first,
  // whose columns are permuted, and the projection, whose fp32 rows no GGUF
  // tile writes, are dequantized and round.
  vision::placeQ8Planes(plan);
  for (Section &s : plan.sections)
    if (!s.q8Planes && std::any_of(s.inputs.begin(), s.inputs.end(),
                                   [](const vision::Input &in) { return vision::ggmlQuantized(in.tensor.dtype); }))
      s.rounds = true;
}

namespace {

// A matrix, BF16 or Q8_0 planes (`planes`), and its bias.
ops::DenseWeights readAffine(WeightFile &file, uint32_t outputSize, uint32_t inputSize, std::string_view label,
                             bool planes = false) {
  ops::DenseWeights weights;
  if (planes) {
    weights.quantized = readQuantizedSegment(file, label);
    if (weights.quantized.formatId != GGUF_FMT_Q80 || weights.quantized.outputSize != outputSize ||
        weights.quantized.inputSize != inputSize)
      throw WeightStoreError("vision Q8_0 matrix does not match the layout: " + std::string(label));
  } else {
    weights.weight = file.section(
        checkedMultiply<WeightStoreError>(
            checkedMultiply<WeightStoreError>(outputSize, inputSize, "vision weight elements"), kBFloat16Bytes,
            "vision weight bytes"),
        label);
  }
  weights.bias = file.section(checkedMultiply<WeightStoreError>(outputSize, kBFloat16Bytes, "vision bias bytes"), label);
  return weights;
}

ops::LayerNormWeights readNorm(WeightFile &file, uint32_t width, std::string_view label) {
  const uint64_t bytes = checkedMultiply<WeightStoreError>(width, kBFloat16Bytes, "vision norm bytes");
  return {file.section(bytes, label), file.section(bytes, label)};
}

} // namespace

ops::VisionWeights readMuseGlimmerVision(WeightFile &file, const ops::VisionLayout &layout, const Plan &plan) {
  const uint32_t adapter = layout.projectorHiddenSize;
  // The matrices stored as Q8_0 planes, by their section's mmproj name.
  std::set<std::string, std::less<>> q8;
  for (const Section &s : plan.sections)
    if (s.q8Planes) q8.insert(s.gguf);
  ops::VisionWeights w;
  w.layout = layout;
  w.blocks.reserve(layout.depth);
  w.patchEmbedding = readAffine(file, layout.hiddenSize, layout.paddedPatchDimension, "patch-embed");
  w.positionTable = file.section(uint64_t{layout.positionGridSide} * layout.positionGridSide * layout.hiddenSize *
                                     kBFloat16Bytes,
                                 "position-table");
  w.inputNorm = readNorm(file, layout.hiddenSize, "ln-pre");
  for (uint32_t blockIndex = 0; blockIndex < layout.depth; ++blockIndex) {
    ops::VisionBlock block;
    const std::string gguf = "v.blk." + std::to_string(blockIndex) + ".";
    block.norm1 = readNorm(file, layout.hiddenSize, "norm1");
    block.qkv = readAffine(file, 3 * layout.hiddenSize, layout.hiddenSize, "qkv", q8.contains(gguf + "attn_q.weight"));
    block.projection = readAffine(file, layout.hiddenSize, layout.hiddenSize, "proj", q8.contains(gguf + "attn_out.weight"));
    block.norm2 = readNorm(file, layout.hiddenSize, "norm2");
    block.upProjection = readAffine(file, layout.paddedIntermediateSize, layout.hiddenSize, "fc1", q8.contains(gguf + "ffn_up.weight"));
    block.downProjection = readAffine(file, layout.hiddenSize, layout.paddedIntermediateSize, "fc2", q8.contains(gguf + "ffn_down.weight"));
    w.blocks.push_back(std::move(block));
  }
  w.mergerNorm = readNorm(file, layout.hiddenSize, "ln-post");
  w.mergerUpProjection = readAffine(file, adapter, layout.mergedHiddenSize, "adapter-fc1");
  w.mergerDownProjection = readAffine(file, adapter, adapter, "adapter-fc2", q8.contains("mm.1.weight"));
  w.outputProjection = readAffine(file, layout.outputHiddenSize, adapter, "projection");
  return w;
}

} // namespace splash::model
