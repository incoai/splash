#include "model/DeepSeek41Vision.hpp"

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

struct PlannedSection {
  Section section;
  std::vector<std::string> tensors;
};

// 功能：构建 DeepSeek-V4.1 视觉塔的全部分段清单（严格对应 266 个 BF16 源张量及 2 个无偏置 MLP 的零偏置段）。
// 参数：l 视觉布局。
// 返回值：按镜像文件顺序排列的 PlannedSection 列表。
std::vector<PlannedSection> buildSections(const ops::VisionLayout &l) {
  std::vector<PlannedSection> result;
  const auto add = [&](std::vector<std::string> tensors, std::string label, uint32_t rows, uint32_t columns = 1,
                       uint32_t storedColumns = 0) {
    const bool stacked = tensors.size() > 1;
    result.push_back({{.mlx = {},
                       .gguf = std::move(label),
                       .rows = rows,
                       .columns = columns,
                       .storedRows = rows,
                       .storedColumns = storedColumns ? storedColumns : columns,
                       .patch = false,
                       .stacked = stacked,
                       .projection = false},
                      std::move(tensors)});
  };

  add({"vision.patch_embed.proj.weight"}, "vision.patch_embed.proj.weight", l.hiddenSize, l.patchDimension,
      l.paddedPatchDimension);
  add({"vision.patch_embed.proj.bias"}, "vision.patch_embed.proj.bias", l.hiddenSize);

  for (uint32_t i = 0; i < l.depth; ++i) {
    const std::string p = "vision.blocks." + std::to_string(i) + ".";
    add({p + "norm1.weight"}, p + "norm1.weight", l.hiddenSize);
    add({p + "attn.wqkv.weight"}, p + "attn.wqkv.weight", 3u * l.hiddenSize, l.hiddenSize);
    add({p + "attn.wqkv.bias"}, p + "attn.wqkv.bias", 3u * l.hiddenSize);
    add({p + "attn.wo.weight"}, p + "attn.wo.weight", l.hiddenSize, l.hiddenSize);
    add({p + "attn.wo.bias"}, p + "attn.wo.bias", l.hiddenSize);
    add({p + "norm2.weight"}, p + "norm2.weight", l.hiddenSize);
    add({p + "mlp.w1.weight"}, p + "mlp.w1.weight", 2u * l.intermediateSize, l.hiddenSize);
    add({}, p + "mlp.w1.bias", 2u * l.intermediateSize);
    add({p + "mlp.w2.weight"}, p + "mlp.w2.weight", l.hiddenSize, l.intermediateSize);
    add({}, p + "mlp.w2.bias", l.hiddenSize);
  }

  add({"vision.norm.weight"}, "vision.norm.weight", l.hiddenSize);
  add({"aligner.w1.weight"}, "aligner.w1.weight", l.outputHiddenSize, l.mergedHiddenSize);
  add({"aligner.w1.bias"}, "aligner.w1.bias", l.outputHiddenSize);
  add({"aligner.w2.weight"}, "aligner.w2.weight", l.outputHiddenSize, l.outputHiddenSize);
  add({"aligner.w2.bias"}, "aligner.w2.bias", l.outputHiddenSize);
  add({"image_start", "image_newline", "image_end"}, "image_delimiters", 3u, l.outputHiddenSize);
  return result;
}

// 功能：校验 deepseek4-vision GGUF 元数据与目标视觉布局一致。
// 参数：gguf 视觉 GGUF 文件；layout 视觉布局。
// 返回值：无；不匹配时抛出 WeightStoreError。
void requireMmprojMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  const GgufMetadata &metadata = gguf.metadata();
  const std::string arch = metadata.architecture();
  if (arch != "deepseek4-vision") throw WeightStoreError("unsupported DeepSeek-V4.1 vision GGUF architecture: " + arch);
  for (const auto &[key, expected] : std::initializer_list<std::pair<const char *, uint64_t>>{
           {"deepseek4-vision.block_count", layout.depth},
           {"deepseek4-vision.embedding_length", layout.hiddenSize},
           {"deepseek4-vision.feed_forward_length", layout.intermediateSize},
           {"deepseek4-vision.attention.head_count", layout.heads},
           {"deepseek4-vision.projection_length", layout.outputHiddenSize},
           {"deepseek4-vision.patch_size", layout.patchSize},
           {"deepseek4-vision.downsample_ratio", layout.spatialMerge},
           {"deepseek4-vision.image.max_tokens", ops::kDeepSeek41MaxImageTokens}}) {
    if (metadata.unsignedValue(key) != expected)
      throw WeightStoreError(std::string("DeepSeek-V4.1 vision metadata mismatch: ") + key);
  }
  const auto eps = metadata.floatValue("deepseek4-vision.attention.layer_norm_rms_epsilon");
  if (!eps || !std::isfinite(*eps) || std::abs(*eps - double(SPLASH_DEEPSEEK41_VISION_NORM_EPSILON)) > 1e-12)
    throw WeightStoreError("DeepSeek-V4.1 vision RMSNorm epsilon mismatch");
}

// 功能：在 safetensors 检查点中解析视觉张量名（兼容 .mlp. 与 .ffn. 两种层命名）。
// 参数：checkpoint safetensors 检查点；canonical 标准张量名。
// 返回值：实际存在于检查点中的张量名（缺失时返回标准名以便 require 报明确错误）。
std::string resolveCheckpointTensorName(const SafetensorsCheckpoint &checkpoint, const std::string &canonical) {
  if (checkpoint.find(canonical)) return canonical;
  const size_t pos = canonical.find(".mlp.");
  if (pos != std::string::npos) {
    std::string alt = canonical;
    alt.replace(pos, 5, ".ffn.");
    if (checkpoint.find(alt)) return alt;
  }
  return canonical;
}

} // namespace

Plan deepSeek41VisionPlan(const ops::VisionLayout &layout) {
  Plan result{layout.depth, layout.patchSize, 0, {}};
  for (auto &[section, tensors] : buildSections(layout)) result.sections.push_back(std::move(section));
  vision::placeSections(result);
  return result;
}

void bindDeepSeek41VisionMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMmprojMetadata(gguf, layout);
  const std::vector<PlannedSection> planned = buildSections(layout);
  if (planned.size() != plan.sections.size()) throw std::logic_error("DeepSeek-V4.1 vision plan mismatch");
  std::set<std::string, std::less<>> used;
  for (size_t index = 0; index < planned.size(); ++index) {
    Section &s = plan.sections[index];
    const std::vector<std::string> &tensors = planned[index].tensors;
    const uint32_t parts = static_cast<uint32_t>(std::max<size_t>(tensors.size(), 1));
    const uint64_t partRows = s.rows / parts;
    // GGUF 维度按列优先（内维在前）存储：1D 向量为 {dim}，2D 矩阵为 {cols, rows}。
    const std::vector<uint64_t> expectedDims = s.columns == 1 ? std::vector<uint64_t>{partRows}
                                             : partRows == 1  ? std::vector<uint64_t>{s.columns}
                                                              : std::vector<uint64_t>{s.columns, partRows};
    for (const std::string &name : tensors) {
      const GgufTensor &t = gguf.require(name);
      if (t.dims != expectedDims) throw WeightStoreError("DeepSeek-V4.1 vision tensor shape mismatch: " + name);
      const std::string dtype = ggmlTypeName(t.type);
      if (dtype != "BF16" && dtype != "F16" && dtype != "F32")
        throw WeightStoreError("DeepSeek-V4.1 vision tensor " + name + " is " + dtype +
                               "; preparation reads BF16, F16 or F32");
      used.insert(name);
      s.inputs.push_back({name, {&gguf.source(), dtype, t.dims, t.offset, t.bytes}});
    }
  }
  std::string unused;
  for (const auto &t : gguf.tensors())
    if (!used.contains(t.name)) unused += (unused.empty() ? "" : ", ") + t.name;
  if (!unused.empty())
    throw WeightStoreError("DeepSeek-V4.1 mmproj tensors not used by vision tower: " + unused + " (" +
                           gguf.source().path().string() + ")");
}

void bindDeepSeek41VisionCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout,
                                    Plan &plan) {
  const std::vector<PlannedSection> planned = buildSections(layout);
  if (planned.size() != plan.sections.size()) throw std::logic_error("DeepSeek-V4.1 vision plan mismatch");
  for (size_t index = 0; index < planned.size(); ++index) {
    Section &s = plan.sections[index];
    const std::vector<std::string> &tensors = planned[index].tensors;
    const uint32_t parts = static_cast<uint32_t>(std::max<size_t>(tensors.size(), 1));
    const uint64_t partRows = s.rows / parts;
    const std::vector<uint64_t> expectedShape = s.columns == 1 ? std::vector<uint64_t>{partRows}
                                              : partRows == 1  ? std::vector<uint64_t>{s.columns}
                                                               : std::vector<uint64_t>{partRows, s.columns};
    for (const std::string &canonical : tensors) {
      const std::string name = resolveCheckpointTensorName(checkpoint, canonical);
      if (const size_t dot = name.rfind('.'); dot != std::string::npos) {
        const std::string stem = name.substr(0, dot);
        for (const auto &scaleName : {stem + ".scale", stem + ".scales", stem + ".weight_scale"}) {
          if (const SourceTensor *q = checkpoint.find(scaleName))
            throw WeightStoreError("DeepSeek-V4.1 vision tower is quantized (" + scaleName + " in " +
                                   q->file->path().string() + "); preparation requires BF16, F16 or F32");
        }
      }
      const SourceTensor &tensor = checkpoint.require(name);
      if (tensor.shape != expectedShape)
        throw WeightStoreError("DeepSeek-V4.1 vision tensor shape mismatch: " + name);
      if (tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32")
        throw WeightStoreError("DeepSeek-V4.1 vision tensor " + name + " in " + tensor.file->path().string() + " is " +
                               tensor.dtype + "; preparation reads BF16, F16 or F32");
      s.inputs.push_back({name, tensor});
    }
  }
}

ops::VisionWeights readDeepSeek41Vision(WeightFile &file, const ops::VisionLayout &layout) {
  const auto bytes = [](uint64_t rows, uint64_t columns) {
    return checkedMultiply<WeightStoreError>(checkedMultiply<WeightStoreError>(rows, columns, "vision weight elements"),
                                             kBFloat16Bytes, "vision weight bytes");
  };
  const auto dense = [&](uint32_t output, uint32_t input, std::string_view label) -> ops::DenseWeights {
    ops::DenseWeights w;
    w.weight = file.section(bytes(output, input), std::string(label) + "-weight");
    w.bias = file.section(bytes(output, 1), std::string(label) + "-bias");
    return w;
  };
  const auto rmsNorm = [&](uint32_t width, std::string_view label) -> ops::LayerNormWeights {
    return {file.section(bytes(width, 1), std::string(label) + "-weight"), {}};
  };

  const uint32_t hidden = layout.hiddenSize;
  const uint32_t inter = layout.intermediateSize;
  const uint32_t merged = layout.mergedHiddenSize;
  const uint32_t out = layout.outputHiddenSize;

  ops::VisionWeights weights;
  weights.layout = layout;
  weights.patchEmbedding = dense(hidden, layout.paddedPatchDimension, "ds41-vision-patch");
  weights.blocks.reserve(layout.depth);
  for (uint32_t i = 0; i < layout.depth; ++i) {
    ops::VisionBlock block;
    block.norm1 = rmsNorm(hidden, "ds41-vision-norm1");
    block.qkv = dense(3u * hidden, hidden, "ds41-vision-qkv");
    block.projection = dense(hidden, hidden, "ds41-vision-wo");
    block.norm2 = rmsNorm(hidden, "ds41-vision-norm2");
    block.upProjection = dense(2u * inter, hidden, "ds41-vision-mlp-w1");
    block.downProjection = dense(hidden, inter, "ds41-vision-mlp-w2");
    weights.blocks.push_back(std::move(block));
  }
  weights.mergerNorm = rmsNorm(hidden, "ds41-vision-post-norm");
  weights.mergerUpProjection = dense(out, merged, "ds41-vision-aligner-w1");
  weights.mergerDownProjection = dense(out, out, "ds41-vision-aligner-w2");
  weights.imageDelimiters = file.section(bytes(3u, out), "ds41-vision-image-delimiters");
  return weights;
}

} // namespace splash::model
