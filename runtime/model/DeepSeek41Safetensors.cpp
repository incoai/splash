// DeepSeek-V4.1-Flash 原生 FP8+MXFP4 safetensors 检查点镜像规划与真 FP8 Engram 流式读取。
// 支持官方及 Infatoshi 无审查 48 分片检查点：
//  - 稠密投影（32x32 块 UE8M0 FP8）：无损展开为 Splash 原生 GGUF_FMT_MXFP8 平面，零 Q8_0 降级；
//  - 路由专家（1x32 UE8M0 FP4，逐专家 I8/U8 张量或 MLX 堆叠张量）：无损打包为 GGUF_FMT_MXFP4 平面；
//  - Engram 查表（F8_E4M3 [rows, 256] + F8_E8M0 [rows, 8]）：直读或经预交错 engram-fp8.bin 走 264 字节真 FP8 核函数；
//  - 视觉路由器偏置（ffn.gate.bias_vl）随层镜像载入，供图像预填充行切换偏置。

#include "model/DeepSeek41.hpp"
#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/WeightSource.hpp"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using gguf::Conversion;
using gguf::Image;
using gguf::ImageBuilder;
using gguf::PlanOptions;
using gguf::Repack;
using gguf::SafetensorsSource;
using gguf::TensorRows;

constexpr char kEngramHashMagic[8] = {'D', 'S', '4', '1', 'E', 'N', 'G', 'H'};
constexpr uint32_t kEngramHashVersion = 1u;

// 功能：检测 DeepSeek-V4.1 safetensors 检查点的语言模型张量名前缀（官方 "" 或带 "language_model." 前缀）。
// 参数：checkpoint 已索引的 safetensors 检查点。
// 返回值：检测到的前缀字符串；缺失关键层张量时抛出 WeightStoreError。
std::string detectPrefix(const SafetensorsCheckpoint &checkpoint) {
  if (checkpoint.find("layers.0.attn_norm.weight")) return "";
  if (checkpoint.find("language_model.layers.0.attn_norm.weight")) return "language_model.";
  throw WeightStoreError("checkpoint holds no DeepSeek-V4.1 layer 0 attention norm tensor");
}

// 功能：按预期数据类型与精确维度查找必需张量。
// 参数：checkpoint 检查点；name 张量名；dtypes 允许的数据类型集合；shape 预期维度。
// 返回值：匹配的 SourceTensor 常引用；不匹配或缺失时抛出 WeightStoreError。
const SourceTensor &requireTensor(const SafetensorsCheckpoint &checkpoint, const std::string &name,
                                  std::initializer_list<std::string_view> dtypes,
                                  const std::vector<uint64_t> &shape) {
  const SourceTensor &tensor = checkpoint.require(name);
  if (std::find(dtypes.begin(), dtypes.end(), tensor.dtype) == dtypes.end() || tensor.shape != shape)
    throw WeightStoreError("source tensor type or shape does not match: " + name);
  return tensor;
}

// 功能：从已校验的 SourceTensor 构造普通按行拷贝描述。
// 参数：name 标签名；tensor 源张量；type ggml 类型；rows 行数；rowBytes 每行字节数。
// 返回值：TensorRows 描述。
TensorRows storedRows(const std::string &name, const SourceTensor &tensor, uint32_t type, uint64_t rows,
                      uint64_t rowBytes) {
  return {name, type, tensor.offset, rows, rowBytes, {}, tensor.file};
}

// 功能：将一维或二维 BF16/F32 张量作为 F32 写入当前镜像（BF16 自动拓宽为 F32）。
// 参数：b 镜像构造器；checkpoint 检查点；name 张量名；shape 预期形状。
// 返回值：无。
void copyAsFloat32(ImageBuilder &b, const SafetensorsCheckpoint &checkpoint, const std::string &name,
                   const std::vector<uint64_t> &shape) {
  const SourceTensor &tensor = requireTensor(checkpoint, name, {"BF16", "F32"}, shape);
  const bool bfloat16 = tensor.dtype == "BF16";
  b.copy(storedRows(name, tensor, bfloat16 ? ggml::kBF16 : ggml::kF32, 1, tensor.bytes),
         bfloat16 ? Conversion::WidenToFloat32 : Conversion::None);
}

// 功能：规划 DeepSeek-V4.1 流形超连接混合块（fn/scale/base 三个 F32 张量）。
// 参数：b 镜像构造器；checkpoint 检查点；stem 混合块前缀；streams 4 流总宽度。
// 返回值：无。
void planMix(ImageBuilder &b, const SafetensorsCheckpoint &checkpoint, const std::string &stem, uint64_t streams) {
  copyAsFloat32(b, checkpoint, stem + "_fn", {MHC_MIXES, streams});
  copyAsFloat32(b, checkpoint, stem + "_scale", {3});
  copyAsFloat32(b, checkpoint, stem + "_base", {MHC_MIXES});
}

// 功能：将 DeepSeek-V4.1 稠密模块解析为无损原生行（32x32/1x32 UE8M0 FP8 -> MXFP8、MLX MXFP8 或 16 位浮点平面）。
// 参数：checkpoint 检查点；module 模块路径前缀；rows 输出行数；columns 输入列数；options 规划选项；routed 是否为路由专家。
// 返回值：对应原生块格式的 TensorRows 描述。
TensorRows denseRows(const SafetensorsCheckpoint &checkpoint, const std::string &module, uint64_t rows,
                     uint64_t columns, const PlanOptions &options, bool routed = false) {
  if (columns % 32 != 0) throw WeightStoreError("DeepSeek-V4.1 projection columns must be a multiple of 32: " + module);
  const uint64_t kGroups = columns / 32;
  // 官方 / Infatoshi 32x32 或 1x32 UE8M0 FP8：weight (F8_E4M3 [N, K]) + scale (F8_E8M0/U8 [N/32 或 N, K/32])。
  if (const SourceTensor *scale = checkpoint.find(module + ".scale")) {
    const SourceTensor &weight = requireTensor(checkpoint, module + ".weight", {"F8_E4M3"}, {rows, columns});
    if (scale->dtype != "F8_E8M0" && scale->dtype != "U8")
      throw WeightStoreError("unsupported FP8 scale dtype on " + module + ".scale: " + scale->dtype);
    uint32_t rowDiv = 1u;
    if (scale->shape == std::vector<uint64_t>{rows, kGroups}) {
      rowDiv = 1u;
    } else if (rows % 32 == 0 && scale->shape == std::vector<uint64_t>{rows / 32, kGroups}) {
      rowDiv = 32u;
    } else {
      throw WeightStoreError("unexpected FP8 scale shape on " + module + ".scale");
    }
    const uint64_t rowBytes = ggufRowBytes(kQuantFormats[GGUF_FMT_MXFP8], columns);
    return {module, QUANT_MXFP8_TYPE, 0, rows, rowBytes, {}, weight.file,
            SafetensorsSource{&weight, scale, nullptr, nullptr, rowDiv}};
  }
  // MLX MXFP8（oQ4e-mtp 等兼容）：weight (U32 [N, K/4]) + scales (U8 [N, K/32])。
  if (const SourceTensor *scales = checkpoint.find(module + ".scales")) {
    const SourceTensor &weight = requireTensor(checkpoint, module + ".weight", {"U32"}, {rows, columns / 4});
    if (scales->dtype != "U8" || scales->shape != std::vector<uint64_t>{rows, kGroups})
      throw WeightStoreError("unexpected MLX MXFP8 scales on " + module + ".scales");
    const uint64_t rowBytes = ggufRowBytes(kQuantFormats[GGUF_FMT_MXFP8], columns);
    return {module, QUANT_MXFP8_TYPE, 0, rows, rowBytes, {}, weight.file,
            SafetensorsSource{&weight, scales, nullptr, nullptr, 1u}};
  }
  // 未量化 BF16/F16（如 head.weight 或 MLX wo_a.weight）：遵从 --weights 策略（Published 保持无损 BF16）。
  const SourceTensor &weight = requireTensor(checkpoint, module + ".weight", {"BF16", "F16"}, {rows, columns});
  const uint32_t float16Type = weight.dtype == "BF16" ? ggml::kBF16 : ggml::kF16;
  return gguf::float16Planes(storedRows(module, weight, float16Type, rows, columns * 2), columns, routed, options);
}

// 功能：向镜像添加一个经重排平面的稠密线性投影。
// 参数：b 镜像构造器；checkpoint 检查点；module 模块前缀；rows 输出行数；columns 输入列数；options 规划选项。
// 返回值：无。
void planProjection(ImageBuilder &b, const SafetensorsCheckpoint &checkpoint, const std::string &module, uint64_t rows,
                    uint64_t columns, const PlanOptions &options) {
  TensorRows src = denseRows(checkpoint, module, rows, columns, options, false);
  const uint32_t fmt = gguf_format_of(src.type);
  if (fmt == GGUF_FMT_COUNT) throw WeightStoreError("unsupported projection format for " + module);
  Repack repack = b.planes(fmt, rows, columns, module);
  repack.sources.push_back(std::move(src));
  b.repack(std::move(repack));
}

// 功能：将分组输出投影（attn.wo_a [groups * rank, groupWidth]）按组切片规划为多个独立投影平面。
// 参数：b 镜像构造器；checkpoint 检查点；module 模块前缀；groups 分组数；rank 每组输出行数；groupWidth 每组输入列数；options 规划选项。
// 返回值：无。
void planGroupedProjection(ImageBuilder &b, const SafetensorsCheckpoint &checkpoint, const std::string &module,
                           uint64_t groups, uint64_t rank, uint64_t groupWidth, const PlanOptions &options) {
  const TensorRows full = denseRows(checkpoint, module, groups * rank, groupWidth, options, false);
  const uint32_t fmt = gguf_format_of(full.type);
  if (fmt == GGUF_FMT_COUNT) throw WeightStoreError("unsupported grouped projection format for " + module);
  for (uint64_t group = 0; group < groups; ++group) {
    TensorRows slice = full;
    slice.first = group * rank;
    slice.rows = rank;
    Repack repack = b.planes(fmt, rank, groupWidth, module + ".group" + std::to_string(group));
    repack.sources.push_back(std::move(slice));
    b.repack(std::move(repack));
  }
}

// 功能：规划以原生行供浮点投影核执行的张量（压缩器、索引器及 MoE 路由器：支持无损 MXFP8 原生行或 BF16/F32 原生行）。
// 参数：b 镜像构造器；checkpoint 检查点；module 模块前缀；rows 行数；columns 列数；options 规划选项。
// 返回值：无。
void planQsaSegment(ImageBuilder &b, const SafetensorsCheckpoint &checkpoint, const std::string &module, uint64_t rows,
                    uint64_t columns, const PlanOptions &options) {
  if (checkpoint.find(module + ".scale") || checkpoint.find(module + ".scales")) {
    TensorRows src = denseRows(checkpoint, module, rows, columns, options, false);
    b.descriptor(src.type, rows, columns, {}, {rows * src.rowBytes, 0, 0}, module);
    b.copy(std::move(src));
    return;
  }
  const SourceTensor &weight = requireTensor(checkpoint, module + ".weight", {"BF16", "F32"}, {rows, columns});
  const uint32_t stored = weight.dtype == "BF16" ? ggml::kBF16 : ggml::kF32;
  const uint32_t kernelType =
      gguf::floatKernelType(stored, options, *weight.file, weight.offset, weight.bytes / sizeof(float));
  const uint64_t dstRowBytes = columns * (kernelType == ggml::kF32 ? 4u : 2u);
  b.descriptor(kernelType, rows, columns, {}, {rows * dstRowBytes, 0, 0}, module);
  b.copy(storedRows(module, weight, stored, rows, weight.bytes / rows),
         kernelType != stored ? Conversion::NarrowToBfloat16 : Conversion::None);
}

// 功能：规划 MoE 层 384 路 MXFP4 路由专家（同时支持官方逐专家 I8/U8+F8_E8M0 布局与 MLX 堆叠 U32+U8 布局）。
// 参数：b 镜像构造器；checkpoint 检查点；p 层前缀；experts 专家总数；inter 专家中间维；hidden 隐藏维。
// 返回值：无。
void planRoutedExperts(ImageBuilder &b, const SafetensorsCheckpoint &checkpoint, const std::string &p, uint64_t experts,
                       uint64_t inter, uint64_t hidden) {
  struct PartSpec {
    const char *name;
    uint64_t rows;
    uint64_t cols;
  };
  const std::array<PartSpec, 3> parts{{{"w1", inter, hidden}, {"w3", inter, hidden}, {"w2", hidden, inter}}};
  const bool perExpert = checkpoint.find(p + "ffn.experts.0.w1.weight") != nullptr;
  for (const PartSpec &part : parts) {
    const uint64_t rowBytes = ggufRowBytes(kQuantFormats[GGUF_FMT_MXFP4], part.cols);
    Repack repack = b.expertPlanes(GGUF_FMT_MXFP4, experts * part.rows, part.cols, p + "ffn.experts." + part.name);
    if (perExpert) {
      repack.sources.reserve(experts);
      for (uint64_t e = 0; e < experts; ++e) {
        const std::string stem = p + "ffn.experts." + std::to_string(e) + "." + part.name;
        const SourceTensor &codes =
            requireTensor(checkpoint, stem + ".weight", {"I8", "U8"}, {part.rows, part.cols / 2});
        const SourceTensor &scales =
            requireTensor(checkpoint, stem + ".scale", {"F8_E8M0", "U8"}, {part.rows, part.cols / 32});
        repack.sources.push_back({stem, ggml::kMXFP4, 0, part.rows, rowBytes, {}, codes.file,
                                  SafetensorsSource{&codes, &scales, nullptr, nullptr, 1u}});
      }
    } else {
      const std::string stem = p + "ffn.experts." + part.name;
      const SourceTensor &codes =
          requireTensor(checkpoint, stem + ".weight", {"U32"}, {experts, part.rows, part.cols / 8});
      const SourceTensor &scales =
          requireTensor(checkpoint, stem + ".scales", {"U8"}, {experts, part.rows, part.cols / 32});
      repack.sources.push_back({stem, ggml::kMXFP4, 0, experts * part.rows, rowBytes, {}, codes.file,
                                SafetensorsSource{&codes, &scales, nullptr, nullptr, 1u}});
    }
    b.expertRepack(std::move(repack));
  }
  const std::vector<float> ones(experts, 1.0F);
  b.expertScales(experts, {ones, ones, ones});
}

// 功能：规划 DeepSeek-V4.1 单层权重镜像，段顺序与 DeepSeek41.cpp::readDeepSeek41Layer 逐项严格一致。
// 参数：checkpoint 检查点；layout 模型布局；prefix 前缀；index 层序号；options 规划选项。
// 返回值：单层 gguf::Image 描述。
Image planLayerImage(const SafetensorsCheckpoint &checkpoint, const DeepSeek41Layout &layout, const std::string &prefix,
                     uint32_t index, const PlanOptions &options) {
  const DeepSeek41Dimensions &d = layout.deepseek;
  const uint64_t hidden = layout.hiddenSize, latent = layout.attentionHeadDimension;
  const uint64_t streams = uint64_t{MHC_STREAMS} * hidden;
  const std::string p = prefix + "layers." + std::to_string(index) + ".";
  ImageBuilder b("layer-" + std::to_string(index) + ".bin", index, 1u, options.streamExperts);

  if (DeepSeek41Dimensions::has(d.engramLayers, index)) {
    planProjection(b, checkpoint, p + "engram.wkv", uint64_t{MHC_STREAMS + 1} * hidden, d.engramWidth(), options);
    const SourceTensor &q = requireTensor(checkpoint, p + "engram.q_weight", {"BF16", "F32"}, {MHC_STREAMS, hidden});
    const SourceTensor &k = requireTensor(checkpoint, p + "engram.k_weight", {"BF16", "F32"}, {MHC_STREAMS, hidden});
    if (q.dtype != k.dtype) throw WeightStoreError("mismatched engram q_weight/k_weight dtype at layer " + std::to_string(index));
    const uint32_t t = q.dtype == "BF16" ? ggml::kBF16 : ggml::kF32;
    const uint64_t rowBytes = hidden * (t == ggml::kBF16 ? 2u : 4u);
    b.copyProduct(storedRows(p + "engram.q_weight", q, t, MHC_STREAMS, rowBytes),
                  storedRows(p + "engram.k_weight", k, t, MHC_STREAMS, rowBytes));
  }
  planMix(b, checkpoint, p + "hc_attn", streams);
  copyAsFloat32(b, checkpoint, p + "attn_norm.weight", {hidden});
  planProjection(b, checkpoint, p + "attn.wq_a", d.queryRank, hidden, options);
  copyAsFloat32(b, checkpoint, p + "attn.q_norm.weight", {d.queryRank});
  planProjection(b, checkpoint, p + "attn.wq_b", layout.attentionWidth, d.queryRank, options);
  planProjection(b, checkpoint, p + "attn.wkv", latent, hidden, options);
  copyAsFloat32(b, checkpoint, p + "attn.kv_norm.weight", {latent});
  copyAsFloat32(b, checkpoint, p + "attn.attn_sink", {layout.attentionQueryHeads});
  if (DeepSeek41Dimensions::has(d.compressorLayers, index)) {
    planQsaSegment(b, checkpoint, p + "attn.compressor.wkv", latent, hidden, options);
    if (DeepSeek41Dimensions::has(d.pairedLayers, index))
      planQsaSegment(b, checkpoint, p + "attn.compressor.wgate", latent, hidden, options);
    copyAsFloat32(b, checkpoint, p + "attn.compressor.norm.weight", {latent});
    planQsaSegment(b, checkpoint, p + "attn.indexer.wk", d.indexerHeadDimension, latent, options);
    copyAsFloat32(b, checkpoint, p + "attn.indexer.k_norm.weight", {d.indexerHeadDimension});
  }
  if (DeepSeek41Dimensions::has(d.indexerLayers, index)) {
    planQsaSegment(b, checkpoint, p + "attn.indexer.wq_b", uint64_t{d.indexerHeads} * d.indexerHeadDimension,
                   d.queryRank, options);
    planQsaSegment(b, checkpoint, p + "attn.indexer.weights_proj", d.indexerHeads, hidden, options);
  }
  planGroupedProjection(b, checkpoint, p + "attn.wo_a", d.outputGroups, d.outputRank,
                        d.groupWidth(layout.attentionWidth), options);
  planProjection(b, checkpoint, p + "attn.wo_b", hidden, uint64_t{d.outputGroups} * d.outputRank, options);
  planMix(b, checkpoint, p + "hc_ffn", streams);
  copyAsFloat32(b, checkpoint, p + "ffn_norm.weight", {hidden});

  // MoE 段（与 readMoeBlock 顺序严格一致）：router -> selectionBias -> routedExperts -> expertScales -> sharedExperts -> visualSelectionBias。
  planQsaSegment(b, checkpoint, p + "ffn.gate", layout.experts, hidden, options);
  copyAsFloat32(b, checkpoint, p + "ffn.gate.bias", {layout.experts});
  planRoutedExperts(b, checkpoint, p, layout.experts, layout.expertIntermediateSize, hidden);
  planProjection(b, checkpoint, p + "ffn.shared_experts.w1", layout.expertIntermediateSize, hidden, options);
  planProjection(b, checkpoint, p + "ffn.shared_experts.w3", layout.expertIntermediateSize, hidden, options);
  planProjection(b, checkpoint, p + "ffn.shared_experts.w2", hidden, layout.expertIntermediateSize, options);
  const std::string biasVl = p + "ffn.gate.bias_vl";
  copyAsFloat32(b, checkpoint, checkpoint.find(biasVl) ? biasVl : p + "ffn.gate.bias", {layout.experts});
  return b.finish();
}

// 功能：从模型目录查找 engram_hash.bin 路径（优先 target/，其次模型根目录）。
// 参数：targetDir safetensors 所在目录。
// 返回值：存在的 engram_hash.bin 路径；未找到时抛出 WeightStoreError。
std::filesystem::path findEngramHashPath(const std::filesystem::path &targetDir) {
  for (const std::filesystem::path &candidate : {targetDir / "engram_hash.bin", targetDir.parent_path() / "engram_hash.bin"}) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
  }
  throw WeightStoreError("missing DeepSeek-V4.1 engram_hash.bin beside safetensors checkpoint in " +
                         targetDir.string());
}

// 功能：可选查找预交错单文件 engram-fp8.bin（264 B/行，实现单次 pread 随机查表）。
// 参数：targetDir safetensors 所在目录；expectedBytes 期望精确字节大小。
// 返回值：存在且字节数精确匹配时返回路径，否则返回空路径。
std::filesystem::path findPackedEngramPath(const std::filesystem::path &targetDir, uint64_t expectedBytes) {
  for (const std::filesystem::path &candidate : {targetDir / "engram-fp8.bin", targetDir.parent_path() / "engram-fp8.bin"}) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(candidate, ec) && std::filesystem::file_size(candidate, ec) == expectedBytes &&
        !ec)
      return candidate;
  }
  return {};
}

// 功能：解析 SPLASH_DS41_ENGRAM_RESIDENT_SCALES 环境变量（0=自动按预算开启，-1=显式关闭，1=显式开启）。
// 参数：无。
// 返回值：策略枚举整数（-1/0/1）。
int engramResidentScalesPolicy() noexcept {
  const char *env = std::getenv("SPLASH_DS41_ENGRAM_RESIDENT_SCALES");
  if (!env || !env[0]) return 0;
  const std::string_view v(env);
  if (v == "0" || v == "off" || v == "false" || v == "OFF" || v == "FALSE") return -1;
  return 1;
}

// 单个真 FP8 Engram 表在原始 safetensors 分片中的定位信息（每行 256B E4M3 + 8B E8M0）。
struct SafetensorsEngramSlice final {
  uint64_t firstRow = 0;
  uint64_t rows = 0;
  std::shared_ptr<WeightSource> weightFile;
  uint64_t weightOffset = 0;
  std::shared_ptr<WeightSource> scaleFile;
  uint64_t scaleOffset = 0;
  // 可选常驻主机内存的整表 E8M0 缩放字节（每行 dim/32 字节）；非空时随机查表免去第二次 pread，将 SSD IOPS 减半。
  std::vector<uint8_t> residentScales;
};

// 功能：直接从原始 safetensors 分片按行读取真 FP8 Engram（F8_E4M3 + F8_E8M0）并实时拼装为 264 字节行。
class DeepSeek41SafetensorsEngramReader final : public RowReader {
public:
  // 参数：slices 各 Engram 层的分片定位；dim 嵌入维度（256）；totalRows 总行数。
  DeepSeek41SafetensorsEngramReader(std::vector<SafetensorsEngramSlice> slices, uint32_t dim, uint64_t totalRows)
      : slices_(std::move(slices)), dim_(dim), scaleBytes_(dim / 32u), rowBytes_(dim + dim / 32u),
        totalBytes_(totalRows * rowBytes_) {
    for (const SafetensorsEngramSlice &slice : slices_) residentBytes_ += slice.residentScales.size();
  }

  // 功能：从逻辑字节偏移读取整行真 FP8 Engram 数据并按 [E4M3[dim] | E8M0[dim/32]] 交错输出。
  // 参数：offset 逻辑字节偏移（须为 rowBytes_ 整数倍）；bytes 输出缓冲（长度须为 rowBytes_ 整数倍）。
  // 返回值：无；越界或读取失败时抛出 SparseRowError。
  void read(uint64_t offset, std::span<uint8_t> bytes) override {
    if (offset % rowBytes_ != 0 || bytes.size() % rowBytes_ != 0 || offset > totalBytes_ ||
        bytes.size() > totalBytes_ - offset)
      throw SparseRowError("invalid safetensors Engram read range");
    uint64_t row = offset / rowBytes_;
    uint64_t remaining = bytes.size() / rowBytes_;
    uint8_t *dst = bytes.data();
    while (remaining > 0) {
      const SafetensorsEngramSlice *slice = nullptr;
      for (const SafetensorsEngramSlice &candidate : slices_) {
        if (row >= candidate.firstRow && row < candidate.firstRow + candidate.rows) {
          slice = &candidate;
          break;
        }
      }
      if (!slice) throw SparseRowError("Engram row out of slice bounds");
      const uint64_t localRow = row - slice->firstRow;
      const uint64_t count = std::min(remaining, slice->rows - localRow);
      const bool resident = !slice->residentScales.empty();
      if (count == 1) {
        slice->weightFile->readFile(slice->weightOffset + localRow * dim_, {dst, dim_});
        if (resident) {
          std::memcpy(dst + dim_, slice->residentScales.data() + localRow * scaleBytes_, scaleBytes_);
        } else {
          slice->scaleFile->readFile(slice->scaleOffset + localRow * scaleBytes_, {dst + dim_, scaleBytes_});
        }
        dst += rowBytes_;
      } else {
        std::vector<uint8_t> weights(count * dim_);
        slice->weightFile->readFile(slice->weightOffset + localRow * dim_, weights);
        if (resident) {
          const uint8_t *scalesPtr = slice->residentScales.data() + localRow * scaleBytes_;
          for (uint64_t i = 0; i < count; ++i) {
            std::memcpy(dst, weights.data() + i * dim_, dim_);
            std::memcpy(dst + dim_, scalesPtr + i * scaleBytes_, scaleBytes_);
            dst += rowBytes_;
          }
        } else {
          std::vector<uint8_t> scales(count * scaleBytes_);
          slice->scaleFile->readFile(slice->scaleOffset + localRow * scaleBytes_, scales);
          for (uint64_t i = 0; i < count; ++i) {
            std::memcpy(dst, weights.data() + i * dim_, dim_);
            std::memcpy(dst + dim_, scales.data() + i * scaleBytes_, scaleBytes_);
            dst += rowBytes_;
          }
        }
      }
      row += count;
      remaining -= count;
    }
  }

  // 功能：校验底层所有 Engram 分片文件自打开后未被修改。
  // 参数：无。
  // 返回值：无；文件发生变更时抛出 SparseRowError。
  void checkUnchanged() override {
    try {
      for (const SafetensorsEngramSlice &slice : slices_) {
        slice.weightFile->checkUnchanged();
        if (slice.scaleFile != slice.weightFile) slice.scaleFile->checkUnchanged();
      }
    } catch (const std::exception &error) {
      throw SparseRowError(error.what());
    }
  }

  // 功能：返回全部 Engram 表的虚拟交错总字节数。
  // 参数：无。
  // 返回值：总字节数。
  [[nodiscard]] uint64_t size() const override { return totalBytes_; }

  // 功能：返回常驻主机内存的 E8M0 缩放表总字节数，供 SparseRowStore 纳入 --ple-memory 预算核算。
  // 参数：无。
  // 返回值：常驻缩放表字节数。
  [[nodiscard]] uint64_t residentBytes() const noexcept override { return residentBytes_; }

private:
  std::vector<SafetensorsEngramSlice> slices_;
  uint32_t dim_ = 0;
  uint32_t scaleBytes_ = 0;
  uint32_t rowBytes_ = 0;
  uint64_t totalBytes_ = 0;
  uint64_t residentBytes_ = 0;
};

} // namespace

// 功能：生成 DeepSeek-V4.1 原生 safetensors 检查点的全部权重镜像规划（40 层 + 头 + 词表）。
// 参数：layout DeepSeek-V4.1 布局配置。
// 返回值：SafetensorsTargetPlan。
SafetensorsTargetPlan safetensorsTargetPlan(const DeepSeek41Layout &layout) {
  return {layout.layers, 0,
          [layout](const SafetensorsCheckpoint &checkpoint, PlanOptions options) {
            requireDeepSeek41Layout(layout);
            const std::string prefix = detectPrefix(checkpoint);
            std::vector<Image> images;
            images.reserve(layout.layers + 2);
            for (uint32_t index = 0; index < layout.layers; ++index)
              images.push_back(planLayerImage(checkpoint, layout, prefix, index, options));

            ImageBuilder head("head.bin", layout.layers, 2u, false);
            copyAsFloat32(head, checkpoint, prefix + "norm.weight", {layout.hiddenSize});
            planProjection(head, checkpoint, prefix + "head", layout.vocabularySize, layout.hiddenSize, options);
            images.push_back(head.finish());

            ImageBuilder embedding("embedding.bin", layout.vocabularySize, layout.hiddenSize, false);
            const SourceTensor &table =
                requireTensor(checkpoint, prefix + "embed.weight", {"BF16"}, {layout.vocabularySize, layout.hiddenSize});
            embedding.descriptor(ggml::kBF16, layout.vocabularySize, layout.hiddenSize, {}, {table.bytes, 0, 0},
                                 prefix + "embed");
            embedding.copy(storedRows(prefix + "embed.weight", table, ggml::kBF16, layout.vocabularySize,
                                      table.bytes / layout.vocabularySize));
            images.push_back(embedding.finish());
            return SafetensorsTargetPlan::Images{std::move(images), true};
          }};
}

// 功能：从 safetensors 检查点与 engram_hash.bin 载入 DeepSeek-V4.1 真 FP8 Engram 哈希表及流式行存储。
// 参数：backend Metal 后端；loader safetensors 加载器；weights 待填充权重结构。
// 返回值：无；格式、校验和或维度不匹配时抛出 WeightStoreError。
void loadDeepSeek41SafetensorsEngram(metal::MetalBackend &backend, const SafetensorsTargetLoader &loader,
                                     DeepSeek41Weights &weights) {
  const DeepSeek41Layout &layout = weights.layout;
  const DeepSeek41Dimensions &d = layout.deepseek;
  const SafetensorsCheckpoint &checkpoint = loader.checkpoint();
  const std::string prefix = detectPrefix(checkpoint);
  const uint32_t engrams = static_cast<uint32_t>(std::popcount(d.engramLayers));
  const uint64_t hashes = uint64_t{d.engramNgram - 1} * d.engramHeads;
  const uint32_t dim = d.engramHeadDimension;
  if (dim % 32u != 0u) throw WeightStoreError("Engram head dim must be a multiple of 32");
  const uint32_t rowBytes = dim + dim / 32u;

  // 1. 收集并校验所有 Engram 层的真 FP8 权重与缩放分片。
  std::vector<SafetensorsEngramSlice> slices;
  std::vector<uint64_t> layerRows;
  uint64_t totalRows = 0;
  weights.engramFirstRows.clear();
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    if (!DeepSeek41Dimensions::has(d.engramLayers, layer)) continue;
    const std::string stem = prefix + "layers." + std::to_string(layer) + ".engram.embed";
    const SourceTensor &w = checkpoint.require(stem + ".weight");
    const SourceTensor &s = checkpoint.require(stem + ".scale");
    if (w.dtype != "F8_E4M3" || w.shape.size() != 2 || w.shape[1] != dim)
      throw WeightStoreError("safetensors Engram weight must be F8_E4M3 [rows, " + std::to_string(dim) + "]: " + stem);
    if ((s.dtype != "F8_E8M0" && s.dtype != "U8") || s.shape != std::vector<uint64_t>{w.shape[0], dim / 32u})
      throw WeightStoreError("safetensors Engram scale must be F8_E8M0 [rows, " + std::to_string(dim / 32u) +
                             "]: " + stem);
    const uint64_t rows = w.shape[0];
    weights.engramFirstRows.push_back(static_cast<uint32_t>(totalRows));
    layerRows.push_back(rows);
    if (loader.tableOptions().cacheBytes) {
      auto wf = std::make_shared<WeightSource>(w.file->path());
      auto sf = (s.file->path() == w.file->path()) ? wf : std::make_shared<WeightSource>(s.file->path());
      slices.push_back({totalRows, rows, std::move(wf), w.file->dataOffset() + w.offset, std::move(sf),
                        s.file->dataOffset() + s.offset, {}});
    }
    totalRows += rows;
  }
  if (layerRows.size() != engrams) throw WeightStoreError("Engram layer count mismatch in safetensors checkpoint");

  // 2. 读取 engram_hash.bin（由 install/engram_hash.py 依据官方 engram.py 确定性生成）并严格校验边界。
  const std::filesystem::path hashPath = findEngramHashPath(checkpoint.directory());
  std::ifstream in(hashPath, std::ios::binary);
  if (!in) throw WeightStoreError("cannot open " + hashPath.string());
  struct Header {
    char magic[8];
    uint32_t version;
    uint32_t vocabSize;
    uint32_t layers;
    uint32_t ngram;
    uint32_t heads;
    uint32_t reserved;
  } header{};
  in.read(reinterpret_cast<char *>(&header), sizeof(header));
  if (!in || std::memcmp(header.magic, kEngramHashMagic, sizeof(kEngramHashMagic)) != 0 ||
      header.version != kEngramHashVersion || header.vocabSize != layout.vocabularySize ||
      header.layers != engrams || header.ngram != d.engramNgram || header.heads != d.engramHeads)
    throw WeightStoreError("invalid or mismatched engram_hash.bin header: " + hashPath.string());

  std::vector<int32_t> tokenMap(layout.vocabularySize);
  std::vector<int64_t> multipliers(uint64_t{engrams} * d.engramNgram);
  std::vector<int64_t> primes(uint64_t{engrams} * hashes);
  std::vector<int64_t> offsets(uint64_t{engrams} * hashes);
  in.read(reinterpret_cast<char *>(tokenMap.data()), static_cast<std::streamsize>(tokenMap.size() * sizeof(int32_t)));
  in.read(reinterpret_cast<char *>(multipliers.data()),
          static_cast<std::streamsize>(multipliers.size() * sizeof(int64_t)));
  in.read(reinterpret_cast<char *>(primes.data()), static_cast<std::streamsize>(primes.size() * sizeof(int64_t)));
  in.read(reinterpret_cast<char *>(offsets.data()), static_cast<std::streamsize>(offsets.size() * sizeof(int64_t)));
  if (!in || in.peek() != std::ifstream::traits_type::eof())
    throw WeightStoreError("truncated or trailing data in engram_hash.bin: " + hashPath.string());

  for (uint32_t t = 0; t < engrams; ++t) {
    uint64_t cursor = 0;
    for (uint64_t h = uint64_t{t} * hashes; h < uint64_t{t + 1} * hashes; ++h) {
      if (primes[h] <= 0 || offsets[h] < 0 || static_cast<uint64_t>(offsets[h]) != cursor ||
          static_cast<uint64_t>(primes[h]) > layerRows[t] - cursor)
        throw WeightStoreError("engram_hash.bin prime/offset table does not match safetensors Engram rows");
      cursor += static_cast<uint64_t>(primes[h]);
    }
    if (cursor != layerRows[t])
      throw WeightStoreError("engram_hash.bin prime sum does not equal safetensors Engram rows");
  }

  const auto upload = [&](const auto &vec, const char *label) {
    using T = typename std::decay_t<decltype(vec)>::value_type;
    const uint64_t bytes = std::max<uint64_t>(vec.size() * sizeof(T), 16);
    metal::MetalBuffer buffer = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    std::memcpy(buffer.contents(), vec.data(), vec.size() * sizeof(T));
    return buffer;
  };
  weights.engramTokenMap = upload(tokenMap, "deepseek41/engram-token-map");
  weights.engramMultipliers = upload(multipliers, "deepseek41/engram-multipliers");
  weights.engramPrimes = upload(primes, "deepseek41/engram-primes");
  weights.engramOffsets = upload(offsets, "deepseek41/engram-offsets");
  weights.engramFormat = 0;
  weights.engramE4m3 = true;

  // 3. 当启用流式表缓存时打开稀疏行存储（优先单文件预交错 engram-fp8.bin，否则直读双分片并按预算常驻 E8M0 缩放表）。
  if (const SparseRowStoreOptions &rowsOpt = loader.tableOptions(); rowsOpt.cacheBytes) {
    SparseRowTable table{.name = "engram", .rows = totalRows, .rowBytes = rowBytes, .offset = 0};
    table.validate();
    const std::filesystem::path packed = findPackedEngramPath(checkpoint.directory(), totalRows * rowBytes);
    std::unique_ptr<RowReader> reader;
    if (!packed.empty()) {
      reader = openRowReader(std::make_shared<WeightSource>(packed));
    } else {
      const uint32_t scaleBytes = dim / 32u;
      const uint64_t totalScaleBytes = totalRows * scaleBytes;
      const uint64_t working = SparseRowStore::workingBytes(rowBytes, rowsOpt.prefetchRows, rowsOpt.stageRows);
      const uint64_t minCache = SparseRowStore::cacheBytesFor(64u, rowBytes);
      const int policy = engramResidentScalesPolicy();
      const bool fitsBudget =
          totalScaleBytes > 0 && rowsOpt.cacheBytes > working + minCache &&
          totalScaleBytes <= rowsOpt.cacheBytes - working - minCache;
      const bool useResidentScales =
          fitsBudget && (policy > 0 || (policy == 0 && totalScaleBytes <= rowsOpt.cacheBytes / 4u));
      if (useResidentScales) {
        // 启动时按 16 MiB 顺序大块预载全部 E8M0 缩放字节（两层合计约 5.72 GiB），将每次 SSD 缺失从 2 次随机 pread 降至 1 次。
        constexpr uint64_t kScaleReadChunk = 16ull << 20;
        for (SafetensorsEngramSlice &slice : slices) {
          const uint64_t sliceBytes = slice.rows * scaleBytes;
          slice.residentScales.resize(static_cast<size_t>(sliceBytes));
          for (uint64_t off = 0; off < sliceBytes; off += kScaleReadChunk) {
            const uint64_t take = std::min(kScaleReadChunk, sliceBytes - off);
            slice.scaleFile->readFile(slice.scaleOffset + off, {slice.residentScales.data() + off, take});
          }
        }
      }
      reader = std::make_unique<DeepSeek41SafetensorsEngramReader>(std::move(slices), dim, totalRows);
    }
    weights.streamedTable = std::make_shared<SparseRowStore>(table, std::move(reader), rowsOpt);
  }
}

} // namespace splash::model
