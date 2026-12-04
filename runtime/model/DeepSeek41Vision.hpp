#pragma once

// DeepSeek-V4.1 视觉编码器镜像规划与权重读取（支持原生 BF16 safetensors 检查点与 deepseek4-vision GGUF）。
// 镜像顺序（vision/model.bin，全量 BF16）：
//  - patch_embed.proj.weight [1024][588 -> 640] 与 bias [1024]；
//  - 32 层 ViT：norm1 [1024]、attn.wqkv [3072][1024] + bias、attn.wo [1024][1024] + bias、
//              norm2 [1024]、mlp.w1 [5632][1024] + 零 bias、mlp.w2 [1024][2816] + 零 bias；
//  - vision.norm [1024]；
//  - aligner.w1 [5120][9216] + bias、aligner.w2 [5120][5120] + bias；
//  - imageDelimiters [3][5120]（依次堆叠 image_start、image_newline、image_end）。

#include "model/GgufFile.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

// 功能：生成 DeepSeek-V4.1 视觉镜像的段布局（尚未绑定具体源张量）。
// 参数：layout 视觉布局（须为 DeepSeek41）。
// 返回值：已计算 16 KiB 对齐偏移的 vision::Plan。
[[nodiscard]] vision::Plan deepSeek41VisionPlan(const ops::VisionLayout &layout);

// 功能：将 deepseek4-vision GGUF（如 DeepSeek-V4.1-Flash-1017-Vision-uncensored.gguf）绑定到视觉镜像计划。
// 参数：gguf 视觉 GGUF 文件；layout 视觉布局；plan 待绑定的镜像计划。
// 返回值：无；元数据或张量形状不匹配时抛出 WeightStoreError。
void bindDeepSeek41VisionMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, vision::Plan &plan);

// 功能：将原生 safetensors 检查点中的 266 个 BF16 视觉张量绑定到视觉镜像计划（兼容 .mlp. 与 .ffn. 命名）。
// 参数：checkpoint safetensors 检查点；layout 视觉布局；plan 待绑定的镜像计划。
// 返回值：无；张量缺失、被量化或形状不匹配时抛出 WeightStoreError。
void bindDeepSeek41VisionCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout,
                                    vision::Plan &plan);

// 功能：从已编译的 vision/model.bin 读取 DeepSeek-V4.1 视觉编码器的全部 Metal 权重视图。
// 参数：file 视觉权重镜像文件；layout 视觉布局。
// 返回值：填充完整的 ops::VisionWeights 结构。
[[nodiscard]] ops::VisionWeights readDeepSeek41Vision(WeightFile &file, const ops::VisionLayout &layout);

} // namespace splash::model
