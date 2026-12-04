#pragma once

// DeepSeek-V4.1 视觉编码器算子（ops::DeepSeek41Vision）：
// 32 层 RMSNorm + 2D RoPE 全双向注意力 + SwiGLU ViT，接 3x3 Aligner 2 层 GELU MLP 与图像起止/换行边界符拼装。

#include "ops/Vision.hpp"

namespace splash::ops {

class DeepSeek41Vision final : public ImageEncoder {
public:
  // 功能：计算指定最大补丁数下 DeepSeek-V4.1 视觉编码器暂存池总字节数（用于内存预算预留）。
  // 参数：layout 视觉布局；maximumPatches 单图最大补丁数。
  // 返回值：16 KiB/对齐后的暂存池字节总数。
  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);

  // 功能：构造 DeepSeek-V4.1 视觉编码器并分配可复用 GPU 暂存区。
  // 参数：backend Metal 后端；model 已加载的视觉权重；maximumPatches 单图最大补丁数。
  // 返回值：无；权重或布局不合法时抛出 std::invalid_argument。
  DeepSeek41Vision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches);
  DeepSeek41Vision(const DeepSeek41Vision &) = delete;
  DeepSeek41Vision &operator=(const DeepSeek41Vision &) = delete;

  [[nodiscard]] uint64_t arenaBytes() const noexcept override { return arena_.allocatedBytes(); }
  [[nodiscard]] uint32_t maximumPatches() const noexcept override { return maximumPatches_; }

  // 功能：将一张 uint8 RGB 图像编码为完整的 DeepSeek-V4.1 图像区 bf16 嵌入序列（含 start/newline/end 边界符）。
  // 参数：graph 计算图；grid 图像补丁网格；pixels 源像素缓冲；embeddings 目标语言嵌入缓冲。
  // 返回值：无。
  void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings) const override;

private:
  enum class Scratch : uint32_t {
    Patches,
    RopeCos,
    RopeSin,
    Hidden,
    Normalized,
    Qkv,
    GateUp,
    Intermediate,
    Queries,
    Keys,
    Values,
    Context,
    AlignerIn,
    AlignerMid,
    AlignerOut,
    Count,
  };

  [[nodiscard]] const metal::MetalBuffer &scratch(Scratch tensor) const noexcept {
    return scratch_[static_cast<uint32_t>(tensor)];
  }

  const VisionWeights &model_;
  uint32_t maximumPatches_ = 0;
  DenseLinear dense_;
  metal::MetalBuffer arena_;
  metal::MetalBuffer scratch_[static_cast<uint32_t>(Scratch::Count)];
};

} // namespace splash::ops
