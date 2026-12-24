#include "model/Gemma4Vision.hpp"

#include "Checked.hpp"
#include "model/WeightLayout.hpp"

#include <set>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using vision::Plan;
using vision::Section;

constexpr std::string_view kTower = "vision_tower.";
constexpr std::string_view kProjector = "embed_vision.embedding_projection";

// A section of the image, the checkpoint tensors it is written from (none
// for a zero bias, several stacked for q, k and v) and each one's shape.
struct Planned {
  Section section;
  std::vector<std::string> tensors;
  std::vector<uint64_t> shape;
};

// The image's sections in file order (model/Gemma4Vision.hpp).
std::vector<Planned> sections(const ops::VisionLayout &l) {
  std::vector<Planned> result;
  const auto add = [&](std::vector<std::string> tensors, std::string label, std::vector<uint64_t> shape, uint32_t rows,
                       uint32_t columns = 1, uint32_t storedRows = 0, uint32_t storedColumns = 0) {
    const bool stacked = tensors.size() > 1;
    result.push_back({{.mlx = std::move(label),
                       .gguf = {},
                       .rows = rows,
                       .columns = columns,
                       .storedRows = storedRows ? storedRows : rows,
                       .storedColumns = storedColumns ? storedColumns : columns,
                       .stacked = stacked},
                      std::move(tensors),
                      std::move(shape)});
  };
  const auto vector = [&](const std::string &name, uint32_t width) { add({name}, name, {width}, width); };
  const auto zero = [&](std::string label, uint32_t rows) { add({}, std::move(label), {}, rows); };
  const auto matrix = [&](const std::string &name, uint32_t rows, uint32_t columns, uint32_t storedRows = 0,
                          uint32_t storedColumns = 0) {
    add({name}, name, {rows, columns}, rows, columns, storedRows, storedColumns);
    zero(name + " bias", storedRows ? storedRows : rows);
  };
  const std::string tower(kTower);
  const uint32_t hidden = l.hiddenSize;
  matrix(tower + "patch_embedder.input_proj.weight", hidden, l.patchDimension, 0, l.paddedPatchDimension);
  add({tower + "patch_embedder.position_embedding_table"}, tower + "patch_embedder.position_embedding_table",
      {2, l.positionGridSide, hidden}, 2 * l.positionGridSide, hidden);
  for (uint32_t i = 0; i < l.depth; ++i) {
    const std::string block = tower + "encoder.layers." + std::to_string(i) + ".";
    const std::string attention = block + "self_attn.";
    vector(block + "input_layernorm.weight", hidden);
    add({attention + "q_proj.linear.weight", attention + "k_proj.linear.weight", attention + "v_proj.linear.weight"},
        attention + "qkv", {hidden, hidden}, 3 * hidden, hidden);
    zero(attention + "qkv bias", 3 * hidden);
    vector(attention + "q_norm.weight", l.headDimension);
    vector(attention + "k_norm.weight", l.headDimension);
    matrix(attention + "o_proj.linear.weight", hidden, hidden);
    vector(block + "post_attention_layernorm.weight", hidden);
    vector(block + "pre_feedforward_layernorm.weight", hidden);
    matrix(block + "mlp.gate_proj.linear.weight", l.intermediateSize, hidden, l.paddedIntermediateSize);
    matrix(block + "mlp.up_proj.linear.weight", l.intermediateSize, hidden, l.paddedIntermediateSize);
    matrix(block + "mlp.down_proj.linear.weight", hidden, l.intermediateSize, 0, l.paddedIntermediateSize);
    vector(block + "post_feedforward_layernorm.weight", hidden);
  }
  vector(tower + "std_bias", hidden);
  vector(tower + "std_scale", hidden);
  matrix(std::string(kProjector) + ".weight", l.outputHiddenSize, hidden);
  return result;
}

// The projector's MLX affine codes, scales and biases (U32 codes of `bits`
// each, BF16 scales and biases per group of a row), its section's inputs in
// that order (Section::affineBits).
void bindAffineProjector(const SafetensorsCheckpoint &checkpoint, Section &s, std::set<std::string, std::less<>> &used) {
  const std::string module(kProjector);
  const SourceTensor &codes = checkpoint.require(module + ".weight");
  const SourceTensor &scales = checkpoint.require(module + ".scales");
  const SourceTensor &biases = checkpoint.require(module + ".biases");
  const bool shaped = codes.dtype == "U32" && codes.shape.size() == 2 && codes.shape[0] == s.rows &&
                      scales.dtype == "BF16" && biases.dtype == "BF16" && scales.shape.size() == 2 &&
                      scales.shape == biases.shape && scales.shape[0] == s.rows && scales.shape[1] &&
                      s.columns % scales.shape[1] == 0 && codes.shape[1] * 32 % s.columns == 0;
  const uint64_t bits = shaped ? codes.shape[1] * 32 / s.columns : 0;
  const uint64_t group = shaped ? s.columns / scales.shape[1] : 0;
  // A group's codes fill whole words, as MLX packs every width it takes.
  if (!shaped || !bits || bits > 8 || group * bits % 32)
    throw WeightStoreError("vision projector " + module + " in " + codes.file->path().string() +
                           " is not an MLX affine matrix of " + std::to_string(s.rows) + " x " +
                           std::to_string(s.columns));
  s.affineBits = static_cast<uint32_t>(bits);
  for (const auto &[suffix, tensor] : {std::pair{".weight", &codes}, {".scales", &scales}, {".biases", &biases}}) {
    used.insert(module + suffix);
    s.inputs.push_back({module + suffix, *tensor});
  }
}

} // namespace

Plan gemma4VisionPlan(const ops::VisionLayout &layout) {
  Plan result{layout.depth, layout.patchSize, 0, {}};
  for (auto &planned : sections(layout)) result.sections.push_back(std::move(planned.section));
  vision::placeSections(result);
  return result;
}

void bindGemma4Checkpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout, Plan &plan) {
  const std::vector<Planned> planned = sections(layout);
  if (planned.size() != plan.sections.size()) throw std::logic_error("Gemma 4 vision plan mismatch");
  std::set<std::string, std::less<>> used;
  const std::string projector = std::string(kProjector) + ".weight";
  for (size_t index = 0; index < planned.size(); ++index) {
    Section &s = plan.sections[index];
    for (const std::string &name : planned[index].tensors) {
      if (name == projector && checkpoint.find(std::string(kProjector) + ".scales")) {
        bindAffineProjector(checkpoint, s, used);
        continue;
      }
      const SourceTensor &tensor = vision::checkpointTensor(checkpoint, name);
      if (tensor.shape != planned[index].shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      if (tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32")
        throw WeightStoreError("vision tensor " + name + " in " + tensor.file->path().string() + " is " + tensor.dtype +
                               "; preparation reads BF16, F16 or F32");
      used.insert(name);
      s.inputs.push_back({name, tensor});
    }
  }
  // Every tensor of the tower's and its projector's is one it binds: a
  // clipping bound or a layer it does not take would change what it
  // computes.
  std::string unused;
  for (const std::string_view owner : {kTower, std::string_view("embed_vision.")})
    for (const std::string &name : checkpoint.names(owner))
      if (!used.contains(name)) unused += (unused.empty() ? "" : ", ") + name;
  if (!unused.empty()) throw WeightStoreError("checkpoint tensors the vision tower does not use: " + unused);
  vision::placeSections(plan);
}

ops::VisionWeights readGemma4Vision(WeightFile &file, const ops::VisionLayout &layout) {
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
  const auto vector = [&](uint32_t width, std::string_view label) { return file.section(bytes(width, 1), label); };
  const uint32_t hidden = layout.hiddenSize, ffn = layout.paddedIntermediateSize;
  ops::VisionWeights result;
  result.layout = layout;
  result.patchEmbedding = affine(hidden, layout.paddedPatchDimension, "patch-embed");
  result.positionTable = file.section(bytes(2 * uint64_t{layout.positionGridSide}, hidden), "position-tables");
  result.blocks.reserve(layout.depth);
  for (uint32_t index = 0; index < layout.depth; ++index) {
    ops::VisionBlock block;
    block.norm1.weight = vector(hidden, "input-norm");
    block.qkv = affine(3 * hidden, hidden, "qkv");
    block.queryNorm = vector(layout.headDimension, "q-norm");
    block.keyNorm = vector(layout.headDimension, "k-norm");
    block.projection = affine(hidden, hidden, "o-proj");
    block.postAttentionNorm = vector(hidden, "post-attention-norm");
    block.norm2.weight = vector(hidden, "pre-feed-forward-norm");
    block.gateProjection = affine(ffn, hidden, "gate");
    block.upProjection = affine(ffn, hidden, "up");
    block.downProjection = affine(hidden, ffn, "down");
    block.postFeedForwardNorm = vector(hidden, "post-feed-forward-norm");
    result.blocks.push_back(std::move(block));
  }
  result.standardBias = vector(hidden, "std-bias");
  result.standardScale = vector(hidden, "std-scale");
  result.mergerDownProjection = affine(layout.outputHiddenSize, hidden, "projector");
  return result;
}

} // namespace splash::model
