#include "model/DeepSeek41Target.hpp"

#include "metal/abi/LatentAttention.h"
#include "metal/abi/LatentIndex.h"
#include "model/Bfloat16.hpp"
#include "model/DeepSeek41RemotePrefill.hpp"
#include "model/EngramHash.hpp"
#include "model/RuntimeArenas.hpp"
#include "ops/Embedding.hpp"
#include "ops/Engram.hpp"
#include "ops/LatentAttention.hpp"
#include "ops/LatentIndex.hpp"
#include "ops/LatentRotation.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace splash::model {
namespace {

// The most rows of a lane of a decode step, a verify block, and the lanes.
constexpr uint32_t kVerifyRows = ExecutionLimits::targetVerifyRows;
constexpr uint32_t kLanes = ExecutionLimits::maximumBatchWidth;
// 预填充单层注意力/Engram 瓦片行数：放大至 2048 行（与 kPrefillRows 对齐，每块仅 1 轮），
// 消除 outputA[0..7]/outputB/queryB 在 1024 行处的半块拆分与重复权重读取，单 8192 行命令再省 ~110 ms 且逐比特等价。
constexpr uint32_t kLayerTile = 2048;
static_assert(kPrefillRows % kLayerTile == 0, "a prefill chunk is whole tiles");
// 索引器层两次主机步之间的行数（2048 行，供非 NAX 回退路径使用）。
constexpr uint32_t kIndexerStepRows = kLayerTile;
static_assert(kPrefillRows % kIndexerStepRows == 0, "a prefill chunk is whole indexer steps");
constexpr uint32_t kLatent = LATENT_ATTENTION_DIM;

// DeepSeek-V4.1 CED（Causal Encoder-Decoder）解码层受限重放窗口大小与最短触发提示长度。
constexpr uint32_t kCedTail = 256;
constexpr uint32_t kCedMinPrompt = 512;

// 功能：检查是否启用 DeepSeek-V4.1 预填充 CED 解码层受限重放（默认开启，设 SPLASH_DS41_CED=0/off/false 可关闭用于精确对照）。
// 参数：无。
// 返回值：启用返回 true，关闭返回 false。
bool deepSeek41CedEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_CED");
  if (!env || !env[0]) return true;
  const std::string_view value(env);
  return value != "0" && value != "off" && value != "false" && value != "OFF" && value != "FALSE";
}

// 功能：检查是否启用 DeepSeek-V4.1 解码 Engram 双阶段异步重叠暂存（默认开启，设 SPLASH_DS41_ENGRAM_OVERLAP=0/off/false 可关闭对照）。
// 参数：无。
// 返回值：启用返回 true，关闭返回 false。
bool deepSeek41EngramOverlapEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_ENGRAM_OVERLAP");
  if (!env || !env[0]) return true;
  const std::string_view value(env);
  return value != "0" && value != "off" && value != "false" && value != "OFF" && value != "FALSE";
}

// 功能：检查是否在 Apple10+ NAX 索引器启用时跳过预填充逐分块空闲主机同步（默认开启，设 SPLASH_DS41_PREFILL_NO_HOST_SYNC=0/off/false 可关闭）。
// 参数：无。
// 返回值：启用返回 true，关闭返回 false。
bool deepSeek41PrefillNoHostSyncEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_PREFILL_NO_HOST_SYNC");
  if (!env || !env[0]) return true;
  const std::string_view value(env);
  return value != "0" && value != "off" && value != "false" && value != "OFF" && value != "FALSE";
}

// 功能：检查是否启用零拷贝分组主序输出旋转与单次向量化拼装路径（默认开启，设 SPLASH_DS41_ZERO_COPY_OUTA=0/off/false 可回退至 16 次 RowCopy）。
// 参数：无。
// 返回值：启用返回 true，关闭返回 false。
bool deepSeek41ZeroCopyOutAEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_ZERO_COPY_OUTA");
  if (!env || !env[0]) return true;
  const std::string_view value(env);
  return value != "0" && value != "off" && value != "false" && value != "OFF" && value != "FALSE";
}

// 功能：检查多序列/多道步是否外提索引器查询投影、旋转与权重投影为整批单次派发（默认开启，设 SPLASH_DS41_HOIST_INDEXER=0 可回退逐道派发）。
// 参数：无。
// 返回值：启用返回 true，关闭返回 false。
bool deepSeek41HoistIndexerEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_HOIST_INDEXER");
  if (!env || !env[0]) return true;
  const std::string_view value(env);
  return value != "0" && value != "off" && value != "false" && value != "OFF" && value != "FALSE";
}

// 功能：检查多道解码步是否合并隐注意力为单次 Metal 4 NAX 派发（默认开启，设 SPLASH_DS41_BATCH_DECODE_ATTN=0 可回退逐道派发）。
// 参数：无。
// 返回值：启用返回 true，关闭返回 false。
bool deepSeek41BatchDecodeAttnEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_BATCH_DECODE_ATTN");
  if (!env || !env[0]) return true;
  const std::string_view value(env);
  return value != "0" && value != "off" && value != "false" && value != "OFF" && value != "FALSE";
}

// 单分块的 CED 解码层执行裁剪计划（第 20..39 层）。
struct CedPlan final {
  bool skipDecoder = false;  // true 表示本分块在第 20 层完成全局压缩 KV 写入后完全跳过第 20..39 层
  uint32_t localStart = 0;   // 非 0 表示第 20..39 层仅重放分块尾部 [localStart, chunk.rows)
  uint32_t replayRows = 0;   // 重放行数（chunk.rows - localStart）
  uint32_t windowFloor = 0;  // 滑动窗口下界绝对位置（防止读入被跳过行的旧窗口环槽位）
};

// 功能：为单个预填充计算分块推导 CED 解码层裁剪计划，保证提示末尾、前缀缓存状态点与 DSpark 捕获均具备完整 128 槽窗口环。
// 参数：chunk 预填充计算分块；window 模型滑动窗口大小（128）。
// 返回值：该分块的 CedPlan（不满足条件时返回全量执行的默认计划）。
CedPlan planChunkCed(const QwenTargetPrefillChunk &chunk, uint32_t window) noexcept {
  CedPlan plan;
  if (!deepSeek41CedEnabled() || chunk.decode || chunk.sequences.size() != 1) return plan;
  const QwenTargetPrefillSequence &seq = chunk.sequences.front();
  if (seq.rowBegin != 0 || seq.rows != chunk.rows || !seq.rows) return plan;
  const uint64_t totalPrompt = seq.request.tokens.size();
  if (totalPrompt < kCedMinPrompt) return plan;
  const uint64_t seqStart = seq.chunk.committed_tokens;
  const uint64_t seqEnd = seqStart + seq.rows;
  const uint64_t promptFloor = totalPrompt - kCedTail;
  uint64_t earliestNeeded = UINT64_MAX;
  if (seqEnd > promptFloor) earliestNeeded = std::min(earliestNeeded, promptFloor);
  if (seq.hasEndStateCapture)
    earliestNeeded = std::min(earliestNeeded, seqEnd > kCedTail ? seqEnd - kCedTail : uint64_t{0});
  for (const QwenTargetStateCapture &capture : seq.stateCaptures) {
    const uint64_t pos = seqStart + capture.row;
    earliestNeeded = std::min(earliestNeeded, pos > kCedTail ? pos - kCedTail : uint64_t{0});
  }
  for (uint32_t i = 0; i < seq.captureCount; ++i)
    earliestNeeded = std::min(earliestNeeded, seqStart + seq.captures[i].sourceStart);
  if (earliestNeeded == UINT64_MAX) {
    plan.skipDecoder = true;
    return plan;
  }
  // 保证至少运行末尾 128 行，使本分块结束后的 stateOut 窗口环 100% 填满，后续分块可无缝衔接；
  // 并将 localStart 向下对齐到 GGUF_PREFILL_ROWS（128 行），确保 fromRow 截断后的缓冲余量始终满足
  // Linear/MoE 向上取整至 128 行预填充瓦片的字节校验（kPrefillRows=2048 为 128 的整数倍）。
  uint64_t replayPos = std::min(earliestNeeded, seqEnd > window ? seqEnd - window : uint64_t{0});
  replayPos = std::max(replayPos, seqStart);
  constexpr uint32_t kCedAlign = GGUF_PREFILL_ROWS;
  static_assert((kCedAlign & (kCedAlign - 1u)) == 0 && kPrefillRows % kCedAlign == 0,
                "CED 行对齐粒度必须为 2 的幂且整除 kPrefillRows");
  const uint32_t localStart = static_cast<uint32_t>(replayPos - seqStart) & ~(kCedAlign - 1u);
  plan.localStart = localStart;
  plan.replayRows = seq.rows - localStart;
  // 若本分块内部已裁去前缀，或重放需求完全始于本分块内（前序分块可能跳过了第 20..39 层），
  // 必须将滑动窗口下界锁定到 seqStart + localStart，杜绝读入前序未写的窗口环槽位。
  if (localStart > 0 || (earliestNeeded >= seqStart && seqStart > 0))
    plan.windowFloor = static_cast<uint32_t>(seqStart + localStart);
  return plan;
}

template <class T> T *contents(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

// 功能：执行浮点/半精度投影（F32/BF16/F16/量化行）至 FP32 输出，在 Apple10+ 且行数达标时自动选用 Metal 4 NAX 浮点瓦片。
// 参数：graph 计算图；input BF16 输入缓冲；projection 目标投影权重；output FP32 输出缓冲；rows 行数；linear 线性算子选择器。
// 返回值：无。
void addFloatProjection(metal::CommandGraph &graph, const metal::MetalBuffer &input, const ops::Projection &projection,
                        const metal::MetalBuffer &output, uint32_t rows, const ops::Linear &linear) {
  const ops::QuantizedSegment &segment = projection.blocks().segments.front();
  const ops::FloatTile tile = linear.ggufFloatTile(rows, projection.outputSize, segment.formatId);
  ops::addGgufFloat(graph, input, segment, output, rows, projection.outputSize, 0, ops::FloatOutput::Float32, tile);
}

} // namespace

// A step's rows of one sequence (a prefill's) or lane (a verify's): from row
// rowBegin of the step, positions committed on, its pages and its state
// before the step and, a prefill's, after its rows and at its captures.
struct DeepSeek41Target::Rows {
  uint32_t rowBegin = 0;
  uint32_t rows = 0;
  uint32_t committed = 0;
  uint32_t lane = 0;
  metal::MetalBuffer pageTable;
  metal::MetalBuffer stateIn;
  metal::MetalBuffer stateOut;
  std::span<const QwenTargetStateCapture> captures;
  // The positions of its groups from its first on (ratio * group), of a
  // paired source's and a single one's.
  std::array<metal::MetalBuffer, 2> groupPositions;
  // A decode step's row count of each lane (a uint32 per lane), past which
  // its rows attend nothing; none for a prefill's.
  metal::MetalBuffer verifyRows;
  // CED 解码层受限重放的滑动窗口位置下界（0 表示不截断）。
  uint32_t windowFloor = 0;
};

// A step's scratch: what lives across a chunk's layers, its own; a layer's
// work, which a prefill's chunks share; and a decode step's latents of every
// layer, its paired sources' projections of each lane and its lanes' prior
// tokens, which live until its commit, and its rows in its own layout: their
// tokens, each lane's row count and that layout (SplashLaneRows a lane).
struct DeepSeek41Target::Scratch {
  uint32_t rows = 0;
  metal::MetalBuffer streams, attentionMixes, ffnMixes, selected, kept, positions, groupPositions, ffnOut;
  metal::MetalBuffer engramIds, engramSlots, engramStaging;
  metal::MetalBuffer visualMask;
  metal::MetalBuffer mixChunks, branch, latentsRaw, latents, compressKv, compressGate, pooled, groupNormalized,
      compressed, indexKeysFloat, indexKeys;
  metal::MetalBuffer qa, qr, q, qRotated, indexQueries, indexRotated, indexWeights, indexScores, blockScores;
  metal::MetalBuffer keyIndices, keyCounts, scores, parts, out, rotatedBack, groupInput, groupOutput, joined;
  metal::MetalBuffer engramRows, engramKv;
  metal::MetalBuffer layerLatents, sourceKv, sourceGate, prior, tokens, laneCounts, laneLayout;
};

namespace {

// The buffers of a scratch of `rows` rows in tiles of `tile` (a decode
// step's one tile), through `allocate(bytes, label)`: with `own`, what lives
// across a chunk's layers; with `work`, a layer's work; with `verify`, what
// lives until a decode step's commit.
template <class Scratch, class Allocate>
void layoutScratch(const DeepSeek41Layout &layout, const ops::ManifoldHyperShape &mhc, uint64_t tableRowBytes,
                   Scratch &s, uint32_t rows, uint32_t tile, bool own, bool work, bool verify, Allocate allocate) {
  const DeepSeek41Dimensions &d = layout.deepseek;
  const uint64_t hidden = layout.hiddenSize, width = layout.attentionWidth, heads = layout.attentionQueryHeads;
  const uint64_t keyStride = layout.slidingWindow + d.indexerTopGroups;
  const uint64_t engramIds =
      uint64_t{static_cast<uint32_t>(std::popcount(d.engramLayers))} * rows * (d.engramNgram - 1) * d.engramHeads;
  s.rows = rows;
  if (own) {
    s.streams = allocate(rows * MHC_STREAMS * hidden * 4, "deepseek41/streams");
    s.attentionMixes = allocate(uint64_t{rows} * MHC_MIXES * 4, "deepseek41/mixes");
    s.ffnMixes = allocate(uint64_t{rows} * MHC_MIXES * 4, "deepseek41/mixes");
    s.selected = allocate(uint64_t{rows} * d.indexerTopGroups * 4, "deepseek41/selected");
    s.kept = allocate(uint64_t{rows} * d.candidateTopBlocks * 4, "deepseek41/kept");
    s.positions = allocate(uint64_t{rows} * 4, "deepseek41/positions");
    s.groupPositions = allocate(uint64_t{kLanes} * 2 * (rows + 1) * 4, "deepseek41/group-positions");
    s.ffnOut = allocate(rows * hidden * 2, "deepseek41/ffn-out");
    s.engramIds = allocate(engramIds * 4, "deepseek41/engram-ids");
    s.engramSlots = allocate(engramIds * 4, "deepseek41/engram-slots");
    s.engramStaging = allocate(engramIds * std::max<uint64_t>(tableRowBytes, 1), "deepseek41/engram-staging");
    s.visualMask = allocate(rows, "deepseek41/visual-mask");
  }
  if (work) {
    s.mixChunks = allocate(ops::ManifoldHyperConnection::mixScratchBytes(mhc, rows), "deepseek41/mix");
    s.branch = allocate(rows * hidden * 2, "deepseek41/branch");
    s.latentsRaw = allocate(uint64_t{rows} * kLatent * 2, "deepseek41/kv");
    s.latents = allocate(uint64_t{rows} * kLatent * 2, "deepseek41/latents");
    s.compressKv = allocate(uint64_t{rows + 1} * kLatent * 4, "deepseek41/compress-kv");
    s.compressGate = allocate(uint64_t{rows + 1} * kLatent * 4, "deepseek41/compress-gate");
    s.pooled = allocate(uint64_t{rows + 1} * kLatent * 4, "deepseek41/pooled");
    s.groupNormalized = allocate(uint64_t{rows + 1} * kLatent * 2, "deepseek41/group-normalized");
    s.compressed = allocate(uint64_t{rows + 1} * kLatent * 2, "deepseek41/compressed");
    s.indexKeysFloat = allocate(uint64_t{rows + 1} * LATENT_INDEX_DIM * 4, "deepseek41/index-keys");
    s.indexKeys = allocate(uint64_t{rows + 1} * LATENT_INDEX_DIM * 2, "deepseek41/index-keys");
    s.qa = allocate(uint64_t{tile} * d.queryRank * 2, "deepseek41/qa");
    s.qr = allocate(uint64_t{tile} * d.queryRank * 2, "deepseek41/qr");
    s.q = allocate(tile * width * 2, "deepseek41/q");
    s.qRotated = allocate(tile * width * 2, "deepseek41/q-rotated");
    const uint64_t indexWidth = uint64_t{d.indexerHeads} * d.indexerHeadDimension;
    s.indexQueries = allocate(tile * indexWidth * 4, "deepseek41/index-q");
    s.indexRotated = allocate(tile * indexWidth * 2, "deepseek41/index-q-rotated");
    s.indexWeights = allocate(uint64_t{tile} * d.indexerHeads * 4, "deepseek41/index-weights");
    // An indexer's scores and their blocks of a piece of a tile's rows at
    // once (ops::LatentIndex::pieceRows).
    s.indexScores = allocate(ops::LatentIndex::kScoreBytes, "deepseek41/index-scores");
    s.blockScores = allocate(ops::LatentIndex::blockBytes(d.candidateBlockGroups, tile), "deepseek41/block-scores");
    s.keyIndices = allocate(tile * keyStride * 4, "deepseek41/keys");
    s.keyCounts = allocate(uint64_t{tile} * 4, "deepseek41/key-counts");
    s.scores = allocate(tile * heads * keyStride * 4, "deepseek41/scores");
    // A values pass over few rows splits their keys into parts of all of them
    // (LatentAttention::splits / NAX Split-K: 64 行槽仅占 8 MiB，保证 M5 Ultra 低行解码 80 核满载).
    s.parts = allocate(uint64_t{std::max(LATENT_ATTENTION_MAX_SPLITS, LATENT_ATTENTION_NAX_PART_SLOTS)} * heads *
                           kLatent * 4,
                       "deepseek41/parts");
    s.out = allocate(tile * heads * kLatent * 4, "deepseek41/attention-out");
    s.rotatedBack = allocate(tile * width * 2, "deepseek41/rotated-back");
    s.groupInput = allocate(uint64_t{tile} * d.groupWidth(layout.attentionWidth) * 2, "deepseek41/group-input");
    s.groupOutput = allocate(uint64_t{tile} * d.outputGroups * d.outputRank * 2, "deepseek41/group-output");
    s.joined = allocate(uint64_t{tile} * d.outputGroups * d.outputRank * 2, "deepseek41/joined");
    s.engramRows = allocate(uint64_t{tile} * d.engramWidth() * 2, "deepseek41/engram-rows");
    s.engramKv = allocate(tile * (MHC_STREAMS + 1) * hidden * 2, "deepseek41/engram-kv");
  }
  if (verify) {
    const uint64_t paired = static_cast<uint64_t>(std::popcount(d.compressorLayers & d.pairedLayers));
    s.layerLatents = allocate(uint64_t{layout.layers} * rows * kLatent * 2, "deepseek41/layer-latents");
    s.sourceKv = allocate(paired * kLanes * (kVerifyRows + 1) * kLatent * 4, "deepseek41/source-kv");
    s.sourceGate = allocate(paired * kLanes * (kVerifyRows + 1) * kLatent * 4, "deepseek41/source-gate");
    s.prior = allocate(uint64_t{kLanes} * (d.engramNgram - 1) * 4, "deepseek41/prior");
    s.tokens = allocate(uint64_t{rows} * 4, "deepseek41/tokens");
    s.laneCounts = allocate(uint64_t{kLanes} * 4, "deepseek41/lane-counts");
    s.laneLayout = allocate(uint64_t{kLanes} * sizeof(SplashLaneRows), "deepseek41/lane-layout");
  }
}

// 功能：通过统一分配回调布局跨分块合并 MoE 所需的输入、输出、编码/解码视觉掩码及专家暂存区，保证预算统计与实际分配逐字节一致。
// 参数：layout 模型结构；prefillChunks 预填充最大分块数；groupedMoe 是否启用合并 MoE；includeInt8 是否包含 INT8 缓冲；
//      input/output/visualMask/scratch 目标缓冲句柄引用；allocate 统一字节分配回调。
// 返回值：无。
template <class Allocate>
void layoutGroupedMoe(const DeepSeek41Layout &layout, uint32_t prefillChunks, bool groupedMoe, bool includeInt8,
                      metal::MetalBuffer &input, metal::MetalBuffer &output,
                      std::array<metal::MetalBuffer, 2> &visualMask, ops::MoeScratch &scratch, Allocate allocate) {
  if (!groupedMoe || prefillChunks <= 1) return;
  const uint32_t groupedRows = prefillChunks * kPrefillRows;
  const uint64_t hiddenBytes = uint64_t{groupedRows} * layout.hiddenSize * 2;
  input = allocate(hiddenBytes, "deepseek41/grouped-moe-input");
  output = allocate(hiddenBytes, "deepseek41/grouped-moe-output");
  visualMask[0] = allocate(groupedRows, "deepseek41/grouped-moe-visual-mask-enc");
  visualMask[1] = allocate(groupedRows, "deepseek41/grouped-moe-visual-mask-dec");
  ops::MoeShape shape = layout.moeBlockShape();
  shape.int8Experts = includeInt8;
  const ops::MoeWorkspace w = ops::MoE::groupedWorkspace(shape, groupedRows, includeInt8);
  for (const ops::MoeScratchField &field : ops::kMoeScratchFields) {
    const uint64_t bytes = w.*field.bytes;
    if (bytes) scratch.*field.buffer = allocate(bytes, field.name);
  }
}

// 功能：计算固定常驻缓冲（RoPE 频率、首层混合权重与 MoE 零残差缓冲）的总字节数。
// 参数：layout 模型结构；prefillChunks 预填充最大分块数；groupedMoe 是否启用跨分块合并 MoE。
// 返回值：固定缓冲总字节数。
uint64_t fixedBytes(const DeepSeek41Layout &layout, uint32_t prefillChunks, bool groupedMoe) {
  const uint64_t zeroRows = groupedMoe && prefillChunks > 1 ? uint64_t{prefillChunks} * kPrefillRows : kPrefillRows;
  return 2 * uint64_t{layout.rotaryPairs} * 4 + uint64_t{kPrefillRows} * MHC_MIXES * 4 +
         zeroRows * layout.hiddenSize * 2;
}

} // namespace

// 功能：统计 DeepSeek-V4.1 目标模型预填充与解码自持暂存区的精确字节数（与构造函数实际分配逐字节一致）。
// 参数：layout 模型结构；mhc 流形超连接形状；prefillChunks 最大预填充分块数；tableRowBytes Engram 行字节数；
//      groupedMoe 是否启用跨分块合并 MoE；moeInt8Experts 是否启用 INT8 专家预填充通道。
// 返回值：预填充与解码各自所需暂存字节数。
QwenTargetScratchBytes DeepSeek41Target::scratchBytes(const DeepSeek41Layout &layout,
                                                      const ops::ManifoldHyperShape &mhc, uint32_t prefillChunks,
                                                      uint64_t tableRowBytes, bool groupedMoe, bool moeInt8Experts) {
  const uint32_t chunks = std::max<uint32_t>(prefillChunks, 1);
  QwenTargetScratchBytes bytes{.prefill = fixedBytes(layout, chunks, groupedMoe)};
  const auto counter = [](uint64_t &total) {
    return [&total](uint64_t size, const char *) {
      total += std::max<uint64_t>(size, 16);
      return metal::MetalBuffer{};
    };
  };
  for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
    Scratch s;
    layoutScratch(layout, mhc, tableRowBytes, s, kPrefillRows, kLayerTile, true, chunk == 0, false,
                  counter(bytes.prefill));
  }
  metal::MetalBuffer groupedIn, groupedOut;
  std::array<metal::MetalBuffer, 2> groupedVisualMask;
  ops::MoeScratch groupedScratch;
  layoutGroupedMoe(layout, chunks, groupedMoe, moeInt8Experts, groupedIn, groupedOut, groupedVisualMask, groupedScratch,
                   counter(bytes.prefill));
  Scratch s;
  layoutScratch(layout, mhc, tableRowBytes, s, kLanes * kVerifyRows, kLanes * kVerifyRows, true, true, true,
                counter(bytes.decode));
  return bytes;
}

DeepSeek41Target::DeepSeek41Target(const DeepSeek41Weights &weights, const QwenTargetGeometry &geometry,
                                   metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                   uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights), d_(weights.layout.deepseek),
      prefillChunks_(std::max<uint32_t>(prefillChunks, 1)) {
  const DeepSeek41Layout &layout = weights.layout;
  if (weights.layers.size() != layout.layers) throw std::invalid_argument("DeepSeek-V4.1 layers mismatch");
  // Its Engram tables only stream (their store's rows staged by each step),
  // which the memory plan always gives memory (StreamedPart::streamsOnly).
  if (!weights.streamedTable || weights.engramFirstRows.size() != static_cast<size_t>(std::popcount(d_.engramLayers)))
    throw std::invalid_argument("DeepSeek-V4.1 runs with its Engram tables streaming, which these weights do not");
  mhc_ = {layout.hiddenSize, d_.sinkhornIterations, d_.hcEpsilon, d_.normEpsilon};
  // 使用 geometry_.moeShape() 以继承 moeInt8Experts 标志，在 Apple10/M5 启用 MXFP4+Q8_0 INT8 专家预填充路径。
  moeShape_ = geometry_.moeShape();
  for (uint32_t layer = 0; layer < layout.layers; ++layer)
    if (DeepSeek41Dimensions::has(d_.compressorLayers, layer)) {
      pairedOf_.push_back(DeepSeek41Dimensions::has(d_.pairedLayers, layer)
                              ? static_cast<uint32_t>(std::popcount(d_.compressorLayers & d_.pairedLayers &
                                                                    ((uint64_t{1} << layer) - 1)))
                              : UINT32_MAX);
      sources_.push_back(layer);
    }
  if (sources_.size() != geometry_.kvLayout.attentionLayers)
    throw std::invalid_argument("DeepSeek-V4.1 KV sources do not match its pages");
  const auto allocate = [&](uint64_t &total) {
    return [&](uint64_t bytes, const char *label) {
      total += std::max<uint64_t>(bytes, 16);
      return backend_.allocateBuffer(std::max<uint64_t>(bytes, 16), metal::BufferStorage::Shared, label);
    };
  };
  const auto upload = [&](const auto &values, const char *label) {
    using T = typename std::decay_t<decltype(values)>::value_type;
    metal::MetalBuffer buffer = allocate(allocatedPrefill_)(values.size() * sizeof(T), label);
    std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
    return buffer;
  };
  frequencies_ = {upload(deepSeek41RopeFrequencies(layout, false), "deepseek41/rope"),
                  upload(deepSeek41RopeFrequencies(layout, true), "deepseek41/rope-yarn")};
  std::vector<float> first(uint64_t{kPrefillRows} * MHC_MIXES, 0.0F);
  for (uint32_t row = 0; row < kPrefillRows; ++row) first[uint64_t{row} * MHC_MIXES] = 1.0F;
  firstMixes_ = upload(first, "deepseek41/first-mixes");
  const uint64_t zeroRows =
      geometry_.groupedMoePrefill && prefillChunks_ > 1 ? uint64_t{prefillChunks_} * kPrefillRows : kPrefillRows;
  zeros_ = upload(std::vector<uint16_t>(zeroRows * layout.hiddenSize, 0), "deepseek41/zeros");
  for (const DeepSeek41LayerWeights &layer : weights.layers)
    if (layer.engram) engramGates_.push_back(layer.engram->gate);
  const uint64_t rowBytes = weights_.streamedTable->table().rowBytes;
  for (uint32_t chunk = 0; chunk < prefillChunks_; ++chunk) {
    Scratch &s = prefill_.emplace_back();
    if (chunk) s = prefill_.front();
    layoutScratch(layout, mhc_, rowBytes, s, kPrefillRows, kLayerTile, true, chunk == 0, false,
                  allocate(allocatedPrefill_));
  }
  chunkHasVisual_.assign(prefillChunks_, 0);
  layoutGroupedMoe(layout, prefillChunks_, geometry_.groupedMoePrefill, geometry_.moeInt8Experts, groupedMoeInput_,
                   groupedMoeOutput_, groupedMoeVisualMask_, groupedMoeScratch_, allocate(allocatedPrefill_));
  verify_ = std::make_unique<Scratch>();
  layoutScratch(layout, mhc_, rowBytes, *verify_, kLanes * kVerifyRows, kLanes * kVerifyRows, true, true, true,
                allocate(allocatedDecode_));
}

DeepSeek41Target::~DeepSeek41Target() = default;

QwenTargetScratchBytes DeepSeek41Target::allocatedScratchBytes() const noexcept {
  return {allocatedPrefill_, allocatedDecode_};
}

bool DeepSeek41Target::stageSplitNeedsSelected(uint32_t splitLayer) const noexcept {
  if (splitLayer == 0 || splitLayer >= weights_.layout.layers) return false;
  return DeepSeek41Dimensions::has(d_.compressedLayers, splitLayer) && !weights_.layers[splitLayer].indexer;
}

std::vector<uint32_t> DeepSeek41Target::kvSourcesBefore(uint32_t splitLayer) const {
  std::vector<uint32_t> result;
  for (uint32_t s = 0; s < sources_.size(); ++s) {
    if (sources_[s] < splitLayer) result.push_back(s);
  }
  return result;
}

std::vector<helper::WireArray> DeepSeek41Target::exportPrefillStage(std::span<const uint32_t> chunkRows,
                                                                    uint32_t splitLayer, bool bf16Streams) const {
  if (splitLayer == 0 || splitLayer >= weights_.layout.layers)
    throw std::invalid_argument("invalid DeepSeek-V4.1 prefill split layer");
  if (chunkRows.empty() || chunkRows.size() > prefill_.size())
    throw std::invalid_argument("invalid DeepSeek-V4.1 prefill split chunk count");

  const uint32_t hidden = weights_.layout.hiddenSize;
  const uint32_t topK = d_.indexerTopGroups;
  const bool needSelected = stageSplitNeedsSelected(splitLayer);
  std::vector<helper::WireArray> out;
  out.reserve(chunkRows.size() * (needSelected ? 3 : 2));

  for (uint32_t c = 0; c < chunkRows.size(); ++c) {
    const uint32_t rows = chunkRows[c];
    const Scratch &s = prefill_[c];
    if (!rows || rows > s.rows) throw std::invalid_argument("invalid DeepSeek-V4.1 prefill split chunk rows");
    const std::string prefix = "c" + std::to_string(c) + ".";

    // 1. 导出流形残差流 h：[rows, MHC_STREAMS, hidden]（支持 fp32 无损与 bf16 半带宽模式）。
    const uint64_t streamElems = uint64_t{rows} * MHC_STREAMS * hidden;
    const auto *streamsPtr = contents<const float>(s.streams);
    helper::WireArray hArr;
    hArr.spec.name = prefix + "h";
    hArr.spec.shape = {rows, MHC_STREAMS, hidden};
    if (bf16Streams) {
      hArr.spec.dtype = "bfloat16";
      hArr.spec.npDtype = "<u2";
      hArr.spec.byteSize = streamElems * sizeof(uint16_t);
      hArr.bytes.resize(static_cast<size_t>(hArr.spec.byteSize));
      auto *dst = reinterpret_cast<uint16_t *>(hArr.bytes.data());
      for (uint64_t i = 0; i < streamElems; ++i) dst[i] = roundBfloat16(streamsPtr[i]);
    } else {
      hArr.spec.dtype = "float32";
      hArr.spec.npDtype = "<f4";
      hArr.spec.byteSize = streamElems * sizeof(float);
      hArr.bytes.resize(static_cast<size_t>(hArr.spec.byteSize));
      std::memcpy(hArr.bytes.data(), streamsPtr, hArr.bytes.size());
    }
    out.push_back(std::move(hArr));

    // 2. 仅导出前 4 个 pre 权重：[rows, MHC_STREAMS]（与 oMLX pre 张量完全同构，每 2048 行仅 32 KiB）。
    const auto *mixPtr = contents<const float>(s.ffnMixes);
    helper::WireArray preArr;
    preArr.spec.name = prefix + "pre";
    preArr.spec.dtype = "float32";
    preArr.spec.npDtype = "<f4";
    preArr.spec.shape = {rows, MHC_STREAMS};
    preArr.spec.byteSize = uint64_t{rows} * MHC_STREAMS * sizeof(float);
    preArr.bytes.resize(static_cast<size_t>(preArr.spec.byteSize));
    auto *preDst = reinterpret_cast<float *>(preArr.bytes.data());
    for (uint32_t r = 0; r < rows; ++r) {
      std::memcpy(preDst + uint64_t{r} * MHC_STREAMS, mixPtr + uint64_t{r} * MHC_MIXES, MHC_STREAMS * sizeof(float));
    }
    out.push_back(std::move(preArr));

    // 3. 若切分层第 K 层不带独立 indexer，额外导出上一索引器选出的 top-K 压缩组编号。
    if (needSelected) {
      helper::WireArray selArr;
      selArr.spec.name = prefix + "selected";
      selArr.spec.dtype = "uint32";
      selArr.spec.npDtype = "<u4";
      selArr.spec.shape = {rows, topK};
      selArr.spec.byteSize = uint64_t{rows} * topK * sizeof(uint32_t);
      selArr.bytes.resize(static_cast<size_t>(selArr.spec.byteSize));
      std::memcpy(selArr.bytes.data(), contents<const uint32_t>(s.selected), selArr.bytes.size());
      out.push_back(std::move(selArr));
    }
  }
  return out;
}

void DeepSeek41Target::importPrefillStage(std::span<const uint32_t> chunkRows, uint32_t splitLayer,
                                          std::span<const helper::WireArray> arrays) {
  if (splitLayer == 0 || splitLayer >= weights_.layout.layers)
    throw std::invalid_argument("invalid DeepSeek-V4.1 prefill split layer");
  if (chunkRows.empty() || chunkRows.size() > prefill_.size())
    throw std::invalid_argument("invalid DeepSeek-V4.1 prefill split chunk count");

  const uint32_t hidden = weights_.layout.hiddenSize;
  const uint32_t topK = d_.indexerTopGroups;
  const bool needSelected = stageSplitNeedsSelected(splitLayer);
  const auto findArray = [&](const std::string &name) -> const helper::WireArray * {
    for (const helper::WireArray &a : arrays) {
      if (a.spec.name == name) return &a;
    }
    return nullptr;
  };
  const uint32_t nanBits = 0x7fc00000u;
  float nanVal = 0.0f;
  std::memcpy(&nanVal, &nanBits, sizeof(float));

  for (uint32_t c = 0; c < chunkRows.size(); ++c) {
    const uint32_t rows = chunkRows[c];
    const Scratch &s = prefill_[c];
    if (!rows || rows > s.rows) throw std::invalid_argument("invalid DeepSeek-V4.1 prefill split chunk rows");
    const std::string prefix = "c" + std::to_string(c) + ".";

    // 先将本块所有 GPU 计算态暂存区涂污为 NaN/0xFF，确保 Stage 2 绝不会隐式复用 Stage 1 的本地残值。
    const uint64_t streamElems = uint64_t{rows} * MHC_STREAMS * hidden;
    std::fill_n(contents<float>(s.streams), streamElems, nanVal);
    std::fill_n(contents<float>(s.ffnMixes), uint64_t{rows} * MHC_MIXES, nanVal);
    std::fill_n(contents<float>(s.attentionMixes), uint64_t{rows} * MHC_MIXES, nanVal);
    std::fill_n(contents<uint32_t>(s.selected), uint64_t{rows} * topK, 0xffffffffu);
    std::fill_n(contents<uint32_t>(s.kept), uint64_t{rows} * d_.candidateTopBlocks, 0xffffffffu);

    // 1. 恢复 h。
    const helper::WireArray *hArr = findArray(prefix + "h");
    if (!hArr) throw std::invalid_argument("missing stage boundary array: " + prefix + "h");
    auto *streamsDst = contents<float>(s.streams);
    if (hArr->spec.dtype == "bfloat16") {
      if (hArr->bytes.size() != streamElems * sizeof(uint16_t))
        throw std::invalid_argument("mismatched bf16 h byte size");
      const auto *src = reinterpret_cast<const uint16_t *>(hArr->bytes.data());
      for (uint64_t i = 0; i < streamElems; ++i) streamsDst[i] = widenBfloat16(src[i]);
    } else if (hArr->spec.dtype == "float32") {
      if (hArr->bytes.size() != streamElems * sizeof(float))
        throw std::invalid_argument("mismatched fp32 h byte size");
      std::memcpy(streamsDst, hArr->bytes.data(), hArr->bytes.size());
    } else {
      throw std::invalid_argument("unsupported h dtype: " + hArr->spec.dtype);
    }

    // 2. 仅恢复每行前 4 个 pre 权重（后 20 个 post/comb 保持 NaN，反向证明后半段绝不越界读取）。
    const helper::WireArray *preArr = findArray(prefix + "pre");
    if (!preArr || preArr->bytes.size() != uint64_t{rows} * MHC_STREAMS * sizeof(float))
      throw std::invalid_argument("missing or mismatched pre boundary array: " + prefix + "pre");
    const auto *preSrc = reinterpret_cast<const float *>(preArr->bytes.data());
    auto *mixDst = contents<float>(s.ffnMixes);
    for (uint32_t r = 0; r < rows; ++r) {
      std::memcpy(mixDst + uint64_t{r} * MHC_MIXES, preSrc + uint64_t{r} * MHC_STREAMS, MHC_STREAMS * sizeof(float));
    }

    // 3. 按需恢复 selected。
    if (needSelected) {
      const helper::WireArray *selArr = findArray(prefix + "selected");
      if (!selArr || selArr->bytes.size() != uint64_t{rows} * topK * sizeof(uint32_t))
        throw std::invalid_argument("missing or mismatched selected boundary array: " + prefix + "selected");
      std::memcpy(contents<uint32_t>(s.selected), selArr->bytes.data(), selArr->bytes.size());
    }
  }
}

namespace {

// 功能：构建 E4M3FN 单字节缩放码到 bfloat16 位模式的无损查表（E4M3 仅 3 位尾数，bf16 7 位尾数逐比特精确）。
// 返回值：256 项查表常量引用。
const std::array<uint16_t, 256> &e4m3ScaleToBf16Lut() noexcept {
  static const std::array<uint16_t, 256> lut = [] {
    std::array<uint16_t, 256> table{};
    for (uint32_t code = 0; code < 256; ++code) {
      const uint32_t exp = (code & 0x7Fu) >> 3;
      const uint32_t man = code & 0x7u;
      float val = (exp == 0u) ? (static_cast<float>(man) * (1.0f / 512.0f))
                              : std::ldexp(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
      if (code & 0x80u) val = -val;
      table[code] = roundBfloat16(val);
    }
    return table;
  }();
  return lut;
}

// 功能：将 E8M0 偏置指数（偏移 127）无损转换为 2 的幂 bfloat16 位模式。
// 参数：expByte 8 位无符号 E8M0 指数。
// 返回值：精确 bfloat16 位模式（0 或 0xFF 返回 0）。
inline uint16_t e8m0ScaleToBf16(uint8_t expByte) noexcept {
  if (expByte == 0u || expByte == 0xFFu) return 0u;
  return static_cast<uint16_t>(uint16_t{expByte} << 7);
}

// 功能：按名称在线性数组中查找远端 WireArray。
// 参数：arrays 远端张量列表；name 目标张量名。
// 返回值：找到返回指针，否则返回 nullptr。
const helper::WireArray *findWireArray(std::span<const helper::WireArray> arrays, std::string_view name) noexcept {
  for (const helper::WireArray &a : arrays) {
    if (a.spec.name == name) return &a;
  }
  return nullptr;
}

} // namespace

bool DeepSeek41Target::canApplyRemoteStage(std::span<const QwenTargetPrefillChunk> chunks,
                                           const RemotePrefillChunk &remote) const noexcept {
  if (chunks.empty() || chunks.size() > prefill_.size()) return false;
  if (remote.layersRan == 0 || remote.layersRan >= weights_.layout.layers || !remote.count) return false;
  if (geometry_.kvLayout.format != kv::Format::Fp4Packed) return false;

  uint32_t totalRows = 0;
  for (uint32_t c = 0; c < chunks.size(); ++c) {
    const QwenTargetPrefillChunk &chunk = chunks[c];
    if (chunk.decode || chunk.sequences.size() != 1 || !chunk.rows || chunk.rows > prefill_[c].rows) return false;
    const QwenTargetPrefillSequence &seq = chunk.sequences.front();
    if (seq.rowBegin != 0 || seq.rows != chunk.rows) return false;
    if (seq.chunk.committed_tokens != uint64_t{remote.offset} + totalRows) return false;
    totalRows += chunk.rows;
  }
  if (totalRows != remote.count) return false;

  const uint32_t hidden = weights_.layout.hiddenSize;
  const uint32_t window = weights_.layout.slidingWindow;
  const uint32_t cmdEnd = remote.offset + remote.count;

  const helper::WireArray *hArr = findWireArray(remote.arrays, "h");
  if (!hArr) return false;
  const uint64_t streamElems = uint64_t{remote.count} * MHC_STREAMS * hidden;
  if (hArr->spec.dtype == "bfloat16") {
    if (hArr->bytes.size() != streamElems * sizeof(uint16_t)) return false;
  } else if (hArr->spec.dtype == "float32") {
    if (hArr->bytes.size() != streamElems * sizeof(float)) return false;
  } else {
    return false;
  }

  const helper::WireArray *preArr = findWireArray(remote.arrays, "pre");
  if (!preArr || preArr->bytes.size() != uint64_t{remote.count} * MHC_STREAMS * sizeof(float)) return false;

  if (stageSplitNeedsSelected(remote.layersRan)) {
    const helper::WireArray *selArr = findWireArray(remote.arrays, "selected");
    if (!selArr || selArr->bytes.size() != uint64_t{remote.count} * d_.indexerTopGroups * sizeof(uint32_t))
      return false;
  }

  for (uint32_t source = 0; source < sources_.size(); ++source) {
    const uint32_t srcLayer = sources_[source];
    if (srcLayer >= remote.layersRan) continue;
    const uint32_t ratio = ratioOf(source);
    const uint32_t firstGroup = remote.offset / ratio;
    const uint32_t groups = cmdEnd / ratio - firstGroup;
    const std::string pfx = "s:" + std::to_string(srcLayer);
    const helper::WireArray *kvArr = findWireArray(remote.arrays, pfx + ".kv");
    const helper::WireArray *idxArr = findWireArray(remote.arrays, pfx + ".idxk");
    if (!kvArr || !idxArr) return false;
    if (kvArr->bytes.size() != uint64_t{groups} * 288u) return false;
    if (idxArr->bytes.size() != uint64_t{groups} * 68u) return false;
    if (ratio > 1 && (cmdEnd % ratio) == 1u) {
      const helper::WireArray *openArr = findWireArray(remote.arrays, pfx + ".open");
      if (!openArr || openArr->bytes.size() != uint64_t{2} * kLatent * sizeof(float)) return false;
    }
  }

  const uint32_t endWin = std::min(cmdEnd, window);
  for (uint32_t l = 0; l < remote.layersRan; ++l) {
    const helper::WireArray *rArr = findWireArray(remote.arrays, "s:" + std::to_string(l) + ".ring");
    if (!rArr || rArr->bytes.size() != uint64_t{endWin} * kLatent * sizeof(uint16_t)) return false;
  }

  // 检查所有块内状态捕获边界（严格早于 cmdEnd）是否均带有对应的 cap:{pos}.s:{l}.ring。
  const auto checkCapRings = [&](uint32_t capPos) -> bool {
    const uint32_t capWin = std::min(capPos, window);
    const std::string capPrefix = "cap:" + std::to_string(capPos) + ".s:";
    for (uint32_t l = 0; l < remote.layersRan; ++l) {
      const helper::WireArray *rArr = findWireArray(remote.arrays, capPrefix + std::to_string(l) + ".ring");
      if (!rArr || rArr->bytes.size() != uint64_t{capWin} * kLatent * sizeof(uint16_t)) return false;
    }
    return true;
  };
  for (uint32_t c = 0; c < chunks.size(); ++c) {
    const QwenTargetPrefillSequence &seq = chunks[c].sequences.front();
    const uint32_t seqStart = static_cast<uint32_t>(seq.chunk.committed_tokens);
    for (const QwenTargetStateCapture &cap : seq.stateCaptures) {
      if (!checkCapRings(seqStart + cap.row)) return false;
    }
    if (c + 1 < chunks.size() && seq.hasEndStateCapture) {
      if (!checkCapRings(seqStart + seq.rows)) return false;
    }
  }
  return true;
}

void DeepSeek41Target::applyRemoteStage(std::span<const QwenTargetPrefillChunk> chunks, const kv::PageStorage &kv,
                                        std::span<const uint32_t> pageTable, const RemotePrefillChunk &remote) {
  if (!canApplyRemoteStage(chunks, remote))
    throw std::invalid_argument("remote prefill chunk failed validation");

  const uint32_t hidden = weights_.layout.hiddenSize;
  const uint32_t window = weights_.layout.slidingWindow;
  const uint32_t topK = d_.indexerTopGroups;
  const uint32_t perToken = (d_.engramNgram - 1) * d_.engramHeads;
  const uint32_t engramLayers = static_cast<uint32_t>(std::popcount(d_.engramLayers));
  const uint32_t cmdEnd = remote.offset + remote.count;

  // 计算层号 >= remote.layersRan 的首个 Engram 表索引（K=8 时跳过表 0，仅暂存表 1 即第 14 层）。
  const uint32_t firstStage2Table =
      static_cast<uint32_t>(std::popcount(d_.engramLayers & ((uint64_t{1} << remote.layersRan) - 1)));
  const EngramHashTables hash = weights_.engramHash();
  const uint64_t rowBytes = weights_.streamedTable ? weights_.streamedTable->table().rowBytes : 0;
  std::vector<uint32_t> rowIds(uint64_t{hash.layers} * hash.rowsPerLayer());

  const helper::WireArray *hArr = findWireArray(remote.arrays, "h");
  const helper::WireArray *preArr = findWireArray(remote.arrays, "pre");
  const bool needSelected = stageSplitNeedsSelected(remote.layersRan);
  const helper::WireArray *selArr = needSelected ? findWireArray(remote.arrays, "selected") : nullptr;
  const bool hIsBf16 = hArr->spec.dtype == "bfloat16";

  // 1. 填充各子分块的位置、分组位置、Stage 2 Engram 暂存行以及跨界流形状态（h / pre / selected）。
  uint32_t rowCursor = 0;
  for (uint32_t c = 0; c < chunks.size(); ++c) {
    chunkHasVisual_[c] = 0;
    const QwenTargetPrefillChunk &chunk = chunks[c];
    const QwenTargetPrefillSequence &seq = chunk.sequences.front();
    const Scratch &s = prefill_[c];
    const uint32_t rows = chunk.rows;
    const uint32_t committed = static_cast<uint32_t>(seq.chunk.committed_tokens);

    auto *positions = contents<uint32_t>(s.positions);
    auto *ids = contents<uint32_t>(s.engramIds);
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t pos = committed + r;
      positions[r] = pos;
      if (firstStage2Table < engramLayers && weights_.streamedTable) {
        engramRows(hash, seq.request.tokens, pos, rowIds.data());
        for (uint32_t table = firstStage2Table; table < engramLayers; ++table) {
          uint32_t *dst = ids + (uint64_t{table} * rows + r) * perToken;
          const uint32_t *src = rowIds.data() + uint64_t{table} * perToken;
          const uint32_t firstRow = weights_.engramFirstRows[table];
          for (uint32_t j = 0; j < perToken; ++j) dst[j] = src[j] + firstRow;
        }
      }
    }
    for (uint32_t ratio = 1; ratio <= 2; ++ratio) {
      const metal::MetalBuffer grpBuf =
          rowsOf<uint32_t>(s.groupPositions, (ratio == 2 ? 0u : 1u) * (s.rows + 1), s.rows + 1, 1);
      auto *groups = contents<uint32_t>(grpBuf);
      const uint32_t firstGroup = committed / ratio;
      for (uint32_t g = 0; g <= rows; ++g) groups[g] = (firstGroup + g) * ratio;
    }
    if (firstStage2Table < engramLayers && weights_.streamedTable) {
      const uint64_t baseOffset = uint64_t{firstStage2Table} * rows * perToken;
      const uint64_t stageCount = uint64_t{engramLayers - firstStage2Table} * rows * perToken;
      weights_.streamedTable->stage({ids + baseOffset, stageCount},
                                    {contents<uint8_t>(s.engramStaging), stageCount * rowBytes},
                                    {contents<uint32_t>(s.engramSlots) + baseOffset, stageCount}, SparseRowUse::Prefill,
                                    true);
    }

    // 写入 h -> s.streams。
    const uint64_t rowStrideElems = uint64_t{MHC_STREAMS} * hidden;
    auto *streamsDst = contents<float>(s.streams);
    if (hIsBf16) {
      const auto *src = reinterpret_cast<const uint16_t *>(hArr->bytes.data()) + uint64_t{rowCursor} * rowStrideElems;
      const uint64_t countElems = uint64_t{rows} * rowStrideElems;
      for (uint64_t i = 0; i < countElems; ++i) streamsDst[i] = widenBfloat16(src[i]);
    } else {
      const auto *src = reinterpret_cast<const float *>(hArr->bytes.data()) + uint64_t{rowCursor} * rowStrideElems;
      std::memcpy(streamsDst, src, uint64_t{rows} * rowStrideElems * sizeof(float));
    }

    // 写入 pre -> s.ffnMixes 每行前 4 个槽位。
    const auto *preSrc = reinterpret_cast<const float *>(preArr->bytes.data()) + uint64_t{rowCursor} * MHC_STREAMS;
    auto *mixDst = contents<float>(s.ffnMixes);
    for (uint32_t r = 0; r < rows; ++r) {
      std::memcpy(mixDst + uint64_t{r} * MHC_MIXES, preSrc + uint64_t{r} * MHC_STREAMS, MHC_STREAMS * sizeof(float));
    }

    // 按需写入 selected -> s.selected。
    if (needSelected && selArr) {
      const auto *selSrc = reinterpret_cast<const uint32_t *>(selArr->bytes.data()) + uint64_t{rowCursor} * topK;
      std::memcpy(contents<uint32_t>(s.selected), selSrc, uint64_t{rows} * topK * sizeof(uint32_t));
    }
    rowCursor += rows;
  }

  // 2. 将 GX10 产出的前 K 层压缩源 KV 增量无损散写到 Splash 64 KiB FP4 KV 页。
  const auto &e4m3Lut = e4m3ScaleToBf16Lut();
  for (uint32_t source = 0; source < sources_.size(); ++source) {
    const uint32_t srcLayer = sources_[source];
    if (srcLayer >= remote.layersRan) continue;
    const uint32_t ratio = ratioOf(source);
    const uint32_t firstGroup = remote.offset / ratio;
    const uint32_t groups = cmdEnd / ratio - firstGroup;
    const std::string pfx = "s:" + std::to_string(srcLayer);
    const helper::WireArray *kvArr = findWireArray(remote.arrays, pfx + ".kv");
    const helper::WireArray *idxArr = findWireArray(remote.arrays, pfx + ".idxk");

    for (uint32_t g = 0; g < groups; ++g) {
      const uint32_t pos = (firstGroup + g + 1u) * ratio - 1u;
      const uint32_t pageIdx = pos / kv::kPageTokens;
      const uint32_t tok = pos % kv::kPageTokens;
      if (pageIdx >= pageTable.size()) throw std::out_of_range("remote KV group exceeds sequence page table");
      const auto spans = kv.layerSpans(pageTable[pageIdx], source);
      constexpr uint32_t kTokenBytes = 256u;
      auto *kDst = reinterpret_cast<uint8_t *>(spans[SPLASH_KV_KEYS].data()) + uint64_t{tok} * kTokenBytes;
      auto *vDst = reinterpret_cast<uint8_t *>(spans[SPLASH_KV_VALUES].data()) + uint64_t{tok} * kTokenBytes;

      const uint8_t *kvRow = kvArr->bytes.data() + uint64_t{g} * 288u;
      const uint8_t *idxRow = idxArr->bytes.data() + uint64_t{g} * 68u;
      // K-slab [0..255]: 512 维隐向量 FP4 E2M1 半字节（偶低奇高，与 GX10 quant.pack 完全一致）。
      std::memcpy(kDst, kvRow, 256u);
      // V-slab [0..63]: 32 个 bfloat16 隐向量块缩放因子。
      auto *latScales = reinterpret_cast<uint16_t *>(vDst);
      for (uint32_t b = 0; b < 32u; ++b) latScales[b] = e4m3Lut[kvRow[256u + b]];
      // V-slab [64..127]: 128 维索引键 FP4 E2M1 半字节。
      std::memcpy(vDst + 64u, idxRow, 64u);
      // V-slab [128..135]: 4 个 bfloat16 索引键 2 的幂缩放因子。
      auto *idxScales = reinterpret_cast<uint16_t *>(vDst + 128u);
      for (uint32_t b = 0; b < 4u; ++b) idxScales[b] = e8m0ScaleToBf16(idxRow[64u + b]);
      // V-slab [136..255]: 保留零填充。
      std::memset(vDst + 136u, 0, 120u);
    }

    // 奇数尾部未闭合分组写回末块状态（供下一命令或解码步拼接）。
    if (ratio > 1 && (cmdEnd % ratio) == 1u) {
      const helper::WireArray *openArr = findWireArray(remote.arrays, pfx + ".open");
      const metal::MetalBuffer openBuf = openGroup(chunks.back().sequences.front().auxiliaryOut, pairedOf_[source]);
      std::memcpy(contents<uint8_t>(openBuf), openArr->bytes.data(), openArr->bytes.size());
    }
  }

  // 3. 将前 K 层的滑动窗口环散写到末块主输出状态及全部块内捕获状态（槽位按 pos % 128 对齐）。
  const auto scatterRings = [&](const metal::MetalBuffer &auxBuf, uint32_t endPos, const std::string &prefix) {
    const uint32_t countWin = std::min(endPos, window);
    for (uint32_t l = 0; l < remote.layersRan; ++l) {
      const helper::WireArray *rArr = findWireArray(remote.arrays, prefix + std::to_string(l) + ".ring");
      const auto *src = reinterpret_cast<const uint16_t *>(rArr->bytes.data());
      auto *dst = contents<uint16_t>(ring(auxBuf, l));
      for (uint32_t i = 0; i < countWin; ++i) {
        const uint32_t pos = endPos - countWin + i;
        const uint32_t slot = pos % window;
        std::memcpy(dst + uint64_t{slot} * kLatent, src + uint64_t{i} * kLatent, kLatent * sizeof(uint16_t));
      }
    }
  };

  scatterRings(chunks.back().sequences.front().auxiliaryOut, cmdEnd, "s:");
  for (uint32_t c = 0; c < chunks.size(); ++c) {
    const QwenTargetPrefillSequence &seq = chunks[c].sequences.front();
    const uint32_t seqStart = static_cast<uint32_t>(seq.chunk.committed_tokens);
    for (const QwenTargetStateCapture &cap : seq.stateCaptures) {
      const uint32_t capPos = seqStart + cap.row;
      scatterRings(cap.auxiliary, capPos, "cap:" + std::to_string(capPos) + ".s:");
    }
    if (c + 1 < chunks.size() && seq.hasEndStateCapture) {
      const uint32_t capPos = seqStart + seq.rows;
      scatterRings(seq.auxiliaryOut, capPos, "cap:" + std::to_string(capPos) + ".s:");
    }
  }

  // 4. 维持下一预填充命令的 Engram SSD 预读流水线。
  readAhead(chunks);
}

uint32_t DeepSeek41Target::sourceOf(uint32_t index) const {
  uint32_t source = 0;
  for (uint32_t s = 0; s < sources_.size(); ++s)
    if (sources_[s] <= index) source = s;
  return source;
}

uint32_t DeepSeek41Target::ratioOf(uint32_t source) const {
  return DeepSeek41Dimensions::has(d_.pairedLayers, sources_[source]) ? 2 : 1;
}

metal::MetalBuffer DeepSeek41Target::ring(const metal::MetalBuffer &state, uint32_t layer) const {
  const uint64_t bytes = uint64_t{weights_.layout.slidingWindow} * kLatent * 2;
  return backend_.view(state, layer * bytes, bytes);
}

metal::MetalBuffer DeepSeek41Target::openGroup(const metal::MetalBuffer &state, uint32_t paired) const {
  const uint64_t bytes = uint64_t{2} * kLatent * sizeof(float);
  return backend_.view(state, weights_.layout.deepseekWindowBytes() + paired * bytes, bytes);
}

metal::MetalBuffer DeepSeek41Target::fromRow(const metal::MetalBuffer &buffer, uint32_t row, uint32_t width,
                                             uint32_t bytes) const {
  const uint64_t at = uint64_t{row} * width * bytes;
  return backend_.view(buffer, at, buffer.sizeBytes() - at);
}

// 功能：按预填充或解码阶段选择线性投影器并执行投影派发，解码步统一走 decodeLinear() 以支持 5–8 路（最高 128 行）解码。
// 参数：graph 计算图；input 输入缓冲；projection 投影权重；output 输出缓冲；rows 行数；linear 线性暂存；decode 是否为解码步。
// 返回值：无。
void DeepSeek41Target::project(metal::CommandGraph &graph, metal::MetalBuffer input, const ops::Projection &projection,
                               metal::MetalBuffer output, uint32_t rows, const ops::LinearScratch &linear,
                               bool decode) const {
  (decode ? operators_.decodeLinear() : operators_.linear())
      .addProjection(graph, std::move(input), projection, std::move(output), rows, linear);
}

// Each tile of the step's rows: its Engram rows of the layer, gathered from
// the staging as a table of as many rows as the step staged
// (Qwen4ExpTarget::addPleGather), projected into a key per stream and a
// value, which the gate adds to the streams.
void DeepSeek41Target::addEngram(metal::CommandGraph &graph, const Scratch &s, const ops::LinearScratch &linear,
                                 bool decode, uint32_t index, uint32_t rows, uint32_t staged, bool hasVisual) const {
  const DeepSeek41LayerWeights &layer = weights_.layers[index];
  const uint32_t table = static_cast<uint32_t>(std::popcount(d_.engramLayers & ((uint64_t{1} << index) - 1)));
  const uint32_t hidden = weights_.layout.hiddenSize, perToken = (d_.engramNgram - 1) * d_.engramHeads;
  const ops::EmbeddingWeights stagedRows{staged, d_.engramHeadDimension,
                                         ops::StoredRows(s.engramStaging, weights_.engramFormat)};
  const uint32_t tile = decode ? rows : kLayerTile;
  for (uint32_t begin = 0; begin < rows; begin += tile) {
    const uint32_t n = std::min(tile, rows - begin);
    const metal::MetalBuffer slots = rowsOf<uint32_t>(s.engramSlots, table * rows + begin, n, perToken);
    if (weights_.engramE4m3) {
      ops::Engram::addGatherE4m3(graph, slots, s.engramStaging, s.engramRows, n * perToken, d_.engramHeadDimension,
                                 weights_.streamedTable->table().rowBytes);
    } else {
      ops::Embedding::add(graph, slots, stagedRows, s.engramRows, n * perToken);
    }
    project(graph, s.engramRows, layer.engram->kv, s.engramKv, n, linear, decode);
    const metal::MetalBuffer mask =
        hasVisual ? rowsOf<uint8_t>(s.visualMask, begin, n, 1) : metal::MetalBuffer{};
    ops::Engram::addGate(graph, rowsOf<float>(s.streams, begin, n, MHC_STREAMS * hidden), s.engramKv,
                         engramGates_[table], hidden, d_.normEpsilon, n, mask);
  }
}

// A KV source's groups its rows complete: their latents and index keys into
// the sequence's pages, of the projections of its rows and, of a paired
// source, of its open group's first token before them; and the group left
// open after its rows and at each capture. A decode step keeps a paired source's
// projections for its commit (addStateCommit), and writes no state.
void DeepSeek41Target::addSourceGroups(metal::CommandGraph &graph, const Scratch &s, uint32_t index,
                                       const Rows &sequence, const metal::MetalBuffer &normalized,
                                       std::span<const SplashKvLayer> kvLayers) const {
  const DeepSeek41CompressorWeights &compressor = *weights_.layers[index].compressor;
  const uint32_t source = sourceOf(index), ratio = ratioOf(source), pairs = weights_.layout.rotaryPairs;
  const uint32_t n = sequence.rows, committed = sequence.committed;
  const bool open = ratio > 1 && committed % ratio;
  const uint32_t first = committed / ratio, groups = (n + (open ? 1 : 0)) / ratio;
  const metal::MetalBuffer input = rowsOf<uint16_t>(normalized, sequence.rowBegin, n, weights_.layout.hiddenSize);
  const bool verify = &s == verify_.get();
  const uint32_t paired = pairedOf_[source];
  // The projections from row 1 on, the open group's first token's in row 0.
  metal::MetalBuffer kv = s.compressKv, gate = s.compressGate;
  if (verify && ratio > 1) {
    const uint64_t laneBytes = uint64_t{kVerifyRows + 1} * kLatent * sizeof(float);
    const uint64_t at = (uint64_t{paired} * kLanes + sequence.lane) * laneBytes;
    kv = backend_.view(s.sourceKv, at, laneBytes);
    gate = backend_.view(s.sourceGate, at, laneBytes);
  }
  addFloatProjection(graph, input, compressor.kv, rowsOf<float>(kv, 1, n, kLatent), n, operators_.linear());
  if (ratio > 1)
    addFloatProjection(graph, input, *compressor.gate, rowsOf<float>(gate, 1, n, kLatent), n, operators_.linear());
  // An fp32 row copies as a row of bf16 pairs.
  constexpr uint32_t row = 2 * kLatent;
  if (open) {
    const metal::MetalBuffer state = openGroup(sequence.stateIn, paired);
    ops::RowCopy::add(graph, state, {0, 2 * row, 0}, kv, {0, row, 0}, 1, row);
    ops::RowCopy::add(graph, state, {0, 2 * row, row}, gate, {0, row, 0}, 1, row);
  }
  const uint32_t start = open ? 0 : 1;
  if (groups) {
    const metal::MetalBuffer positions = sequence.groupPositions[ratio > 1 ? 0 : 1];
    metal::MetalBuffer pooled = s.pooled;
    if (ratio > 1)
      ops::LatentIndex::addCompress(graph, rowsOf<float>(kv, start, groups * ratio, kLatent),
                                    rowsOf<float>(gate, start, groups * ratio, kLatent), pooled, groups, kLatent, ratio,
                                    true);
    else
      pooled = rowsOf<float>(kv, start, groups, kLatent);
    const metal::MetalBuffer &freqs = frequencies_[1];
    ops::LatentRotation::add(graph, pooled, true, compressor.norm.buffer, freqs, positions, s.groupNormalized,
                             {1, kLatent, 0, false, ops::LatentRounding::None, true, d_.normEpsilon}, groups);
    ops::LatentRotation::add(graph, pooled, true, compressor.norm.buffer, freqs, positions, s.compressed,
                             {1, kLatent, pairs, false, ops::LatentRounding::Fp4E4m3Scale, true, d_.normEpsilon},
                             groups);
    addFloatProjection(graph, s.groupNormalized, compressor.indexKey, s.indexKeysFloat, groups, operators_.linear());
    ops::LatentRotation::add(graph, s.indexKeysFloat, true, compressor.indexKeyNorm.buffer, freqs, positions,
                             s.indexKeys,
                             {1, d_.indexerHeadDimension, pairs, false, ops::LatentRounding::Fp4Pow2Scale, true,
                              d_.normEpsilon},
                             groups);
    const bool packedFp4 = geometry_.kvLayout.format == kv::Format::Fp4Packed;
    ops::LatentIndex::addStore(graph, s.compressed, s.indexKeys, {sequence.pageTable, kvLayers[source], packedFp4},
                               first, groups, ratio);
  }
  if (ratio == 1 || verify) return;
  // The group open after `rows` of the rows: its first token's projections,
  // at an odd count with the open group's before them.
  const auto keepOpen = [&](uint32_t rows, const metal::MetalBuffer &state) {
    const uint32_t count = rows + (open ? 1 : 0);
    if (!(count % 2)) return;
    const metal::MetalBuffer target = openGroup(state, paired);
    const uint32_t last = start + count - 1;
    ops::RowCopy::add(graph, kv, {last, row, 0}, target, {0, 2 * row, 0}, 1, row);
    ops::RowCopy::add(graph, gate, {last, row, 0}, target, {0, 2 * row, row}, 1, row);
  };
  keepOpen(n, sequence.stateOut);
  for (const QwenTargetStateCapture &capture : sequence.captures) keepOpen(capture.row, capture.auxiliary);
}

// A sequence's rows [first, first + count) of the step (inside the tile from
// row `begin` on, whose query latents are in s.qr) through the indexer of
// layer `index`: each row's top groups of its KV source, among the
// candidate blocks after the candidate layer, into s.selected; in pieces of
// rows whose scores of every group fit the scratch.
// 功能：执行单层索引器打分、候选块筛选与 top-K 压缩组选择（支持 CED 子视图行缓冲、外提整批查询/权重投影，以及后续层候选块直算 NAX 快速路径）。
// 参数：graph 计算图；s 临时缓冲；index 层号；sequence 序列信息；begin/first/count 块与行范围；
//      normalized/positionsAll/selectedAll/keptAll 当前行段视图；kvLayers KV 页层信息；hoisted 是否已提前完成整批索引查询与权重投影。
// 返回值：无。
void DeepSeek41Target::addIndexer(metal::CommandGraph &graph, const Scratch &s, uint32_t index, const Rows &sequence,
                                  uint32_t begin, uint32_t first, uint32_t count,
                                  const metal::MetalBuffer &normalized, const metal::MetalBuffer &positionsAll,
                                  const metal::MetalBuffer &selectedAll, const metal::MetalBuffer &keptAll,
                                  std::span<const SplashKvLayer> kvLayers, bool hoisted) const {
  const DeepSeek41IndexerWeights &indexer = *weights_.layers[index].indexer;
  const uint32_t source = sourceOf(index), ratio = ratioOf(source), pairs = weights_.layout.rotaryPairs;
  const uint32_t groups = (sequence.committed + sequence.rows) / ratio;
  const uint32_t heads = d_.indexerHeads, dim = d_.indexerHeadDimension, topK = d_.indexerTopGroups;
  const uint32_t block = d_.candidateBlockGroups, keptStride = d_.candidateTopBlocks;
  const uint32_t blocks = (groups + block - 1) / block;
  const bool hasKept =
      index > d_.candidateLayer && (sequence.committed + sequence.rows) / ratioOf(sourceOf(d_.candidateLayer));
  const uint32_t keptGroups = keptStride * block;
  const bool useKept = hasKept && groups > keptGroups && operators_.calibration().floatTile.neuralAccelerator &&
                       heads == LATENT_INDEX_NAX_HEADS && ops::LatentIndex::keptNaxEnabled();
  const uint32_t scoreGroups = useKept ? keptGroups : groups;
  const uint32_t piece = ops::LatentIndex::pieceRows(scoreGroups, count);
  const float scale = 1.0F / std::sqrt(float(dim)) / std::sqrt(float(heads));
  const uint32_t indexWidth = heads * dim;
  for (uint32_t at = 0; at < count; at += piece) {
    const uint32_t m = std::min(piece, count - at), row = first + at;
    const metal::MetalBuffer positions = rowsOf<uint32_t>(positionsAll, row, m, 1);
    metal::MetalBuffer rotated = s.indexRotated;
    metal::MetalBuffer idxWeights = s.indexWeights;
    if (hoisted) {
      rotated = rowsOf<uint16_t>(s.indexRotated, row - begin, m, indexWidth);
      idxWeights = rowsOf<float>(s.indexWeights, row - begin, m, heads);
    } else {
      addFloatProjection(graph, rowsOf<uint16_t>(s.qr, row - begin, m, d_.queryRank), indexer.query, s.indexQueries, m,
                         operators_.linear());
      ops::LatentRotation::add(graph, s.indexQueries, true, weights_.layers[index].queryNorm.buffer, frequencies_[1],
                               positions, s.indexRotated,
                               {heads, dim, pairs, false, ops::LatentRounding::Fp4Pow2Scale, false, 0.0F}, m);
      // 索引器头权重投影：按行数与硬件能力自动在 NAX 浮点瓦片与 Simdgroup 间切换。
      const ops::QuantizedSegment &weightSeg = indexer.weights.blocks().segments.front();
      ops::addGgufFloat(graph, rowsOf<uint16_t>(normalized, row, m, weights_.layout.hiddenSize), weightSeg,
                        s.indexWeights, m, heads, 0, ops::FloatOutput::Float32,
                        operators_.linear().ggufFloatTile(m, heads, weightSeg.formatId));
    }
    const metal::MetalBuffer kept = rowsOf<uint32_t>(keptAll, row, m, keptStride);
    const metal::MetalBuffer selected = rowsOf<uint32_t>(selectedAll, row, m, topK);
    const bool packedFp4 = geometry_.kvLayout.format == kv::Format::Fp4Packed;
    if (useKept) {
      ops::LatentIndex::addScoresKept(graph, rotated, idxWeights, {sequence.pageTable, kvLayers[source], packedFp4},
                                      positions, kept, s.indexScores, heads, groups, keptStride, block, keptGroups,
                                      ratio, scale, m);
      ops::LatentIndex::addSelect(graph, s.indexScores, selected, keptGroups, topK, keptGroups, topK, m);
      ops::LatentIndex::addRemapKept(graph, selected, kept, topK, topK, keptStride, block, m);
      continue;
    }
    ops::LatentIndex::addScores(graph, rotated, idxWeights, {sequence.pageTable, kvLayers[source], packedFp4},
                                positions, s.indexScores, heads, groups, groups, ratio, scale, m,
                                operators_.calibration().floatTile.neuralAccelerator);
    if (index == d_.candidateLayer) {
      ops::LatentIndex::addBlocks(graph, s.indexScores, positions, s.blockScores, groups, groups, block, ratio, m);
      ops::LatentIndex::addSelect(graph, s.blockScores, kept, blocks, keptStride, blocks, keptStride, m);
    } else if (hasKept) {
      // A later layer keeps to the blocks the candidate layer chose, which a
      // sequence too short for its groups left it none of.
      ops::LatentIndex::addMask(graph, s.indexScores, kept, groups, groups, block, keptStride, m);
    }
    ops::LatentIndex::addSelect(graph, s.indexScores, selected, groups, topK, groups, topK, m);
  }
}

// 功能：执行单层隐注意力（支持 CED 解码层按 rowOffset 切片与跳过已提前执行的第 20 层压缩器）。
// 参数：graph 计算图；s 临时缓冲；linear 线性算子暂存；decode 是否解码步；index 层号；sequences 序列列表；
//      rows 当前活跃行数；normalized 归一化输入视图；previousMixes 前序混合权重；kvLayers KV 页信息；
//      rowOffset CED 在原分块内的起始行偏移；skipCompressor 是否跳过压缩器（第 20 层已提前全量写入时为 true）。
// 返回值：无。
void DeepSeek41Target::addAttention(metal::CommandGraph &graph, const Scratch &s, const ops::LinearScratch &linear,
                                    bool decode, uint32_t index, std::span<const Rows> sequences,
                                    uint32_t rows, const metal::MetalBuffer &normalized,
                                    const metal::MetalBuffer &previousMixes,
                                    std::span<const SplashKvLayer> kvLayers, uint32_t rowOffset,
                                    bool skipCompressor) const {
  const DeepSeek41Layout &layout = weights_.layout;
  const DeepSeek41LayerWeights &layer = weights_.layers[index];
  const bool compressed = DeepSeek41Dimensions::has(d_.compressedLayers, index);
  const metal::MetalBuffer &freqs = frequencies_[compressed ? 1 : 0];
  const uint32_t hidden = layout.hiddenSize, heads = layout.attentionQueryHeads, width = layout.attentionWidth;
  const uint32_t pairs = layout.rotaryPairs, window = layout.slidingWindow, topK = d_.indexerTopGroups;
  const uint32_t keyStride = window + topK, source = sourceOf(index);
  const uint32_t groupWidth = d_.groupWidth(width), rank = d_.outputRank, joinedWidth = d_.outputGroups * rank;
  const metal::MetalBuffer streamsView =
      rowOffset ? rowsOf<float>(s.streams, rowOffset, rows, MHC_STREAMS * hidden) : s.streams;
  const metal::MetalBuffer prevMixView =
      rowOffset ? rowsOf<float>(previousMixes, rowOffset, rows, MHC_MIXES) : previousMixes;
  const metal::MetalBuffer attnMixView =
      rowOffset ? rowsOf<float>(s.attentionMixes, rowOffset, rows, MHC_MIXES) : s.attentionMixes;
  const metal::MetalBuffer positionsAll = rowOffset ? rowsOf<uint32_t>(s.positions, rowOffset, rows, 1) : s.positions;
  const metal::MetalBuffer selectedAll = rowOffset ? rowsOf<uint32_t>(s.selected, rowOffset, rows, topK) : s.selected;
  const metal::MetalBuffer keptAll =
      rowOffset ? rowsOf<uint32_t>(s.kept, rowOffset, rows, d_.candidateTopBlocks) : s.kept;
  ops::ManifoldHyperConnection::addMix(graph, streamsView, layer.attentionMix.fn, layer.attentionMix.scale,
                                       layer.attentionMix.base, s.mixChunks, attnMixView, mhc_, rows);
  ops::ManifoldHyperConnection::addPreNorm(graph, streamsView, prevMixView, layer.attentionNorm.buffer, normalized,
                                           mhc_, rows);
  // The rows' latents, normed, rotated at their positions and rounded to
  // FP8; a decode step keeps every layer's for its commit.
  const metal::MetalBuffer latents =
      decode ? rowsOf<uint16_t>(s.layerLatents, index * s.rows, s.rows, kLatent) : s.latents;
  project(graph, normalized, layer.kv, s.latentsRaw, rows, linear, decode);
  ops::LatentRotation::add(graph, s.latentsRaw, false, layer.kvNorm.buffer, freqs, positionsAll, latents,
                           {1, kLatent, pairs, false, ops::LatentRounding::Fp8, true, d_.normEpsilon}, rows);
  if (layer.compressor && !skipCompressor)
    for (const Rows &sequence : sequences) addSourceGroups(graph, s, index, sequence, normalized, kvLayers);
  const uint32_t tile = decode ? rows : kLayerTile;
  const float scale = 1.0F / std::sqrt(float(kLatent));
  for (uint32_t begin = 0; begin < rows; begin += tile) {
    const uint32_t n = std::min(tile, rows - begin);
    const metal::MetalBuffer positions = rowsOf<uint32_t>(positionsAll, begin, n, 1);
    project(graph, decode ? normalized : fromRow(normalized, begin, hidden, 2), layer.queryA, s.qa, n, linear, decode);
    ops::LatentRotation::add(graph, s.qa, false, layer.queryNorm.buffer, freqs, positions, s.qr,
                             {1, d_.queryRank, 0, false, ops::LatentRounding::None, true, d_.normEpsilon}, n);
    project(graph, s.qr, layer.queryB, s.q, n, linear, decode);
    ops::LatentRotation::add(graph, s.q, false, layer.queryNorm.buffer, freqs, positions, s.qRotated,
                             {heads, kLatent, pairs, false, ops::LatentRounding::None, false, 0.0F}, n);
    // 多序列/多道步下，将与序列页表无关的索引器查询投影、旋转与权重投影外提为整批单次派发（8 道 64 行即可走 NAX，省 7 次权重重读）。
    bool hoistedIndexer = false;
    if (layer.indexer && sequences.size() > 1 && deepSeek41HoistIndexerEnabled()) {
      for (const Rows &sequence : sequences) {
        const uint32_t first = std::max(sequence.rowBegin, begin);
        const uint32_t end = std::min(sequence.rowBegin + sequence.rows, begin + n);
        if (first < end && compressed && (sequence.committed + sequence.rows) / ratioOf(source) > 0) {
          hoistedIndexer = true;
          break;
        }
      }
    }
    if (hoistedIndexer) {
      const DeepSeek41IndexerWeights &indexer = *layer.indexer;
      const uint32_t idxHeads = d_.indexerHeads, idxDim = d_.indexerHeadDimension;
      addFloatProjection(graph, s.qr, indexer.query, s.indexQueries, n, operators_.linear());
      ops::LatentRotation::add(graph, s.indexQueries, true, layer.queryNorm.buffer, frequencies_[1], positions,
                               s.indexRotated,
                               {idxHeads, idxDim, pairs, false, ops::LatentRounding::Fp4Pow2Scale, false, 0.0F}, n);
      const ops::QuantizedSegment &weightSeg = indexer.weights.blocks().segments.front();
      ops::addGgufFloat(graph, decode ? normalized : fromRow(normalized, begin, hidden, 2), weightSeg, s.indexWeights,
                        n, idxHeads, 0, ops::FloatOutput::Float32,
                        operators_.linear().ggufFloatTile(n, idxHeads, weightSeg.formatId));
    }
    // 多道解码步下若各道行步幅一致且支持 Metal 4 NAX，将 8 次串行隐注意力合并为单次全道 NAX 派发，消除 GPU 核闲置。
    bool batchDecodeAttn =
        decode && sequences.size() > 1 && sequences.size() <= kLanes && begin == 0 && n == rows &&
        operators_.calibration().floatTile.neuralAccelerator && heads == LATENT_ATTENTION_NAX_HEADS &&
        ops::LatentAttention::naxEnabled() && deepSeek41BatchDecodeAttnEnabled();
    const uint32_t laneStride = batchDecodeAttn ? sequences.front().rows : 0;
    if (batchDecodeAttn) {
      if (!laneStride || sequences.size() * laneStride != rows) batchDecodeAttn = false;
      for (uint32_t i = 0; batchDecodeAttn && i < sequences.size(); ++i)
        if (sequences[i].rowBegin != i * laneStride || sequences[i].rows != laneStride) batchDecodeAttn = false;
    }
    for (const Rows &sequence : sequences) {
      const uint32_t first = std::max(sequence.rowBegin, begin);
      const uint32_t end = std::min(sequence.rowBegin + sequence.rows, begin + n);
      if (first >= end) continue;
      const uint32_t count = end - first, at = first - begin;
      // A row reads the groups of its KV source its last indexer selected,
      // none before its source's first group.
      const uint32_t groups = compressed ? (sequence.committed + sequence.rows) / ratioOf(source) : 0;
      if (layer.indexer && groups)
        addIndexer(graph, s, index, sequence, begin, first, count, normalized, positionsAll, selectedAll, keptAll,
                   kvLayers, hoistedIndexer);
      const uint32_t selectedStride = groups ? topK : 0;
      const metal::MetalBuffer keyIndices = rowsOf<uint32_t>(s.keyIndices, at, count, keyStride);
      const metal::MetalBuffer keyCounts = rowsOf<uint32_t>(s.keyCounts, at, count, 1);
      const metal::MetalBuffer rowPositions = rowsOf<uint32_t>(positionsAll, first, count, 1);
      ops::LatentAttention::addKeys(
          graph, rowPositions, groups ? rowsOf<uint32_t>(selectedAll, first, count, topK) : rowPositions, keyIndices,
          keyCounts,
          {window, window, sequence.committed, groups ? ratioOf(source) : 0, sequence.verifyRows, sequence.lane,
           sequence.windowFloor},
          selectedStride, keyStride, count);
      if (!batchDecodeAttn) {
        const bool packedFp4 = geometry_.kvLayout.format == kv::Format::Fp4Packed;
        ops::LatentAttention::add(
            graph, rowsOf<uint16_t>(s.qRotated, at, count, width),
            {rowsOf<uint16_t>(latents, sequence.rowBegin, sequence.rows, kLatent), ring(sequence.stateIn, index),
             window},
            {{}, sequence.pageTable, kvLayers[source], packedFp4}, keyIndices, keyCounts, layer.sinks,
            rowsOf<float>(s.scores, at, count, heads * keyStride), s.parts,
            rowsOf<float>(s.out, at, count, heads * kLatent), heads, keyStride, scale, count,
            operators_.calibration().floatTile.neuralAccelerator);
      }
    }
    if (batchDecodeAttn) {
      std::array<metal::MetalBuffer, kLanes> laneRings;
      std::array<metal::MetalBuffer, kLanes> lanePages;
      const auto laneCount = static_cast<uint32_t>(sequences.size());
      for (uint32_t i = 0; i < laneCount; ++i) {
        laneRings[i] = ring(sequences[i].stateIn, index);
        lanePages[i] = sequences[i].pageTable;
      }
      const bool packedFp4 = geometry_.kvLayout.format == kv::Format::Fp4Packed;
      ops::LatentAttention::addBatched(
          graph, rowsOf<uint16_t>(s.qRotated, 0, rows, width),
          {.step = rowsOf<uint16_t>(latents, 0, rows, kLatent),
           .rings = std::span(laneRings).first(laneCount),
           .compressed = std::span(lanePages).first(laneCount),
           .ringSlots = window,
           .laneRows = laneStride,
           .paged = true,
           .packedFp4 = packedFp4,
           .kv = kvLayers[source]},
          rowsOf<uint32_t>(s.keyIndices, 0, rows, keyStride), rowsOf<uint32_t>(s.keyCounts, 0, rows, 1), layer.sinks,
          rowsOf<float>(s.scores, 0, rows, heads * keyStride), rowsOf<float>(s.out, 0, rows, heads * kLatent), heads,
          keyStride, scale, s.parts);
    }
    const uint32_t groupStride = decode ? s.rows : kLayerTile;
    const bool zeroCopyOutA =
        deepSeek41ZeroCopyOutAEnabled() && d_.outputGroups > 1 && heads % d_.outputGroups == 0;
    if (zeroCopyOutA) {
      // 零拷贝路径：逆旋转直接按 [outputGroups][groupStride][groupWidth] 分组主序写出；
      // 优先以单次分组投影核直写行主序 s.joined（消除 8 次小网格派发与后置 RowCopy::addJoinGroups），不满足时回退逐组派发。
      ops::LatentRotation::add(graph, s.out, true, layer.queryNorm.buffer, freqs, positions, s.rotatedBack,
                               {heads, kLatent, pairs, true, ops::LatentRounding::Fp8, false, 0.0F, d_.outputGroups,
                                groupStride},
                               n);
      const ops::Linear &linOp = decode ? operators_.decodeLinear() : operators_.linear();
      if (!linOp.addGroupedProjection(graph, s.rotatedBack, layer.outputA, s.joined, n, groupStride, linear)) {
        const uint64_t groupInBytes = uint64_t{groupStride} * groupWidth * sizeof(uint16_t);
        const uint64_t groupOutBytes = uint64_t{groupStride} * rank * sizeof(uint16_t);
        for (uint32_t group = 0; group < d_.outputGroups; ++group) {
          project(graph, backend_.view(s.rotatedBack, group * groupInBytes, groupInBytes), layer.outputA[group],
                  backend_.view(s.groupOutput, group * groupOutBytes, groupOutBytes), n, linear, decode);
        }
        ops::RowCopy::addJoinGroups(graph, s.groupOutput, s.joined, d_.outputGroups, n, groupStride, rank);
      }
    } else {
      ops::LatentRotation::add(graph, s.out, true, layer.queryNorm.buffer, freqs, positions, s.rotatedBack,
                               {heads, kLatent, pairs, true, ops::LatentRounding::Fp8, false, 0.0F}, n);
      for (uint32_t group = 0; group < d_.outputGroups; ++group) {
        ops::RowCopy::add(graph, s.rotatedBack, {0, width, group * groupWidth}, s.groupInput, {0, groupWidth, 0}, n,
                          groupWidth);
        project(graph, s.groupInput, layer.outputA[group], s.groupOutput, n, linear, decode);
        ops::RowCopy::add(graph, s.groupOutput, {0, rank, 0}, s.joined, {0, joinedWidth, group * rank}, n, rank);
      }
    }
    project(graph, s.joined, layer.outputB, decode ? s.branch : fromRow(s.branch, begin, hidden, 2), n, linear, decode);
    // 标量索引器下按 kIndexerStepRows 同步主机防止命令缓冲区过长；
    // Apple10+ NAX 索引器已提速 5.8x–18.6x，跳过逐分块空闲主机同步可消除预填充中的 GPU 管线排空。
    const bool skipPrefillHostSync =
        deepSeek41PrefillNoHostSyncEnabled() && operators_.calibration().floatTile.neuralAccelerator &&
        d_.indexerHeads == LATENT_INDEX_NAX_HEADS && ops::LatentIndex::naxEnabled();
    if (!decode && layer.indexer && (begin + n) % kIndexerStepRows == 0 && !skipPrefillHostSync) graph.host([] {});
  }
  if (!decode)
    for (const Rows &sequence : sequences) {
      const metal::MetalBuffer step = rowsOf<uint16_t>(latents, sequence.rowBegin, sequence.rows, kLatent);
      const metal::MetalBuffer before = ring(sequence.stateIn, index);
      ops::LatentAttention::addRingUpdate(graph, before, step, ring(sequence.stateOut, index), {}, sequence.committed,
                                          sequence.rows, window);
      for (const QwenTargetStateCapture &capture : sequence.captures)
        ops::LatentAttention::addRingUpdate(graph, before, step, ring(capture.auxiliary, index), {},
                                            sequence.committed, capture.row, window);
    }
  ops::ManifoldHyperConnection::addPost(graph, streamsView, s.branch, attnMixView, mhc_, rows);
}

void DeepSeek41Target::addStreamCapture(metal::CommandGraph &graph, const metal::MetalBuffer &streams, uint32_t slot,
                                        const metal::MetalBuffer &captured, uint32_t destinationRow,
                                        uint32_t rows) const {
  const uint32_t width = geometry_.capturedHiddenSize();
  if (slot >= geometry_.captureLayerCount)
    throw std::logic_error("DeepSeek-V4.1 capture slot past the captured hidden rows");
  ops::ManifoldHyperConnection::addStreamMean(graph, streams, rowsOf<uint16_t>(captured, destinationRow, rows, width),
                                              width, slot * weights_.layout.hiddenSize, mhc_, rows);
}

std::vector<metal::MetalBuffer> DeepSeek41Target::addPrefill(metal::CommandGraph &graph,
                                                             std::span<const QwenTargetPrefillChunk> chunks,
                                                             const kv::PageStorage &kv, SpilledKvReads &,
                                                             QwenPrefillLayers layers, ops::AneFfn *) {
  const DeepSeek41Layout &layout = weights_.layout;
  if (chunks.size() == 1 && chunks.front().decode) {
    if (layers.first || layers.end != layout.layers)
      throw std::invalid_argument("a DeepSeek-V4.1 decode step runs every layer");
    return addDecode(graph, chunks.front(), kv);
  }
  if (chunks.empty() || chunks.size() > prefill_.size() || kv.layers().size() != sources_.size() ||
      layers.first >= layers.end || layers.end > layout.layers)
    throw std::invalid_argument("invalid DeepSeek-V4.1 prefill");
  const std::span<const SplashKvLayer> kvLayers = kv.layers();
  const uint32_t perToken = (d_.engramNgram - 1) * d_.engramHeads;
  const uint32_t engramLayers = static_cast<uint32_t>(std::popcount(d_.engramLayers));
  const bool begins = !layers.first;
  std::vector<std::vector<Rows>> sequences(chunks.size());
  std::vector<ops::MoePlan> plans;
  std::vector<ops::MoeBuffers> ffn(chunks.size());
  for (uint32_t c = 0; c < chunks.size(); ++c) {
    const QwenTargetPrefillChunk &chunk = chunks[c];
    const Scratch &s = prefill_[c];
    if (chunk.decode || chunk.sequences.empty() || chunk.sequences.size() > kLanes || !chunk.rows ||
        chunk.rows > s.rows)
      throw std::invalid_argument("invalid DeepSeek-V4.1 prefill chunk");
    plans.push_back(operators_.moe(moeShape_, geometry_.moeRouterFormat, chunk.rows, ops::StepKind::Prefill));
    for (uint32_t index = 0; index < chunk.sequences.size(); ++index) {
      const QwenTargetPrefillSequence &sequence = chunk.sequences[index];
      if (!sequence.auxiliaryIn || !sequence.auxiliaryOut || sequence.lane >= kLanes ||
          sequence.rowBegin + sequence.rows > chunk.rows || sequence.pageTables.size() != 1)
        throw std::invalid_argument("invalid DeepSeek-V4.1 prefill sequence");
      Rows rows{.rowBegin = sequence.rowBegin,
                .rows = sequence.rows,
                .committed = static_cast<uint32_t>(sequence.chunk.committed_tokens),
                .lane = sequence.lane,
                .pageTable = sequence.pageTables.front(),
                .stateIn = sequence.auxiliaryIn,
                .stateOut = sequence.auxiliaryOut,
                .captures = sequence.stateCaptures};
      for (uint32_t ratio = 0; ratio < 2; ++ratio)
        rows.groupPositions[ratio] =
            rowsOf<uint32_t>(s.groupPositions, (index * 2 + ratio) * (s.rows + 1), s.rows + 1, 1);
      sequences[c].push_back(rows);
    }
    if (begins) {
      // The rows' positions, each sequence's groups' positions, visual row mask,
      // and its rows' Engram rows, staged from the tables' file; then the streams
      // of the embedded rows.
      auto *positions = contents<uint32_t>(s.positions);
      auto *ids = contents<uint32_t>(s.engramIds);
      auto *visualMask = contents<uint8_t>(s.visualMask);
      std::memset(visualMask, 0, chunk.rows);
      bool hasVisual = false;
      const EngramHashTables hash = weights_.engramHash();
      std::vector<uint32_t> rowIds(uint64_t{hash.layers} * hash.rowsPerLayer());
      for (uint32_t index = 0; index < chunk.sequences.size(); ++index) {
        const QwenTargetPrefillSequence &sequence = chunk.sequences[index];
        const Rows &rows = sequences[c][index];
        if (sequence.request.tokens.size() < uint64_t{rows.committed} + rows.rows)
          throw std::logic_error("a DeepSeek-V4.1 prefill sequence lacks its tokens");
        for (const QwenTargetImageRows &run : sequence.imageRows) {
          if (run.begin + run.rows > chunk.rows)
            throw std::invalid_argument("DeepSeek-V4.1 image rows exceed chunk");
          if (run.rows) {
            std::memset(visualMask + run.begin, 1, run.rows);
            hasVisual = true;
          }
        }
        for (uint32_t row = 0; row < rows.rows; ++row) {
          const uint32_t position = rows.committed + row;
          positions[rows.rowBegin + row] = position;
          engramRows(hash, sequence.request.tokens, position, rowIds.data());
          for (uint32_t table = 0; table < engramLayers; ++table)
            std::memcpy(ids + (uint64_t{table} * chunk.rows + rows.rowBegin + row) * perToken,
                        rowIds.data() + uint64_t{table} * perToken, perToken * sizeof(uint32_t));
        }
        for (uint32_t ratio = 1; ratio <= 2; ++ratio) {
          auto *groups = contents<uint32_t>(rows.groupPositions[ratio == 2 ? 0 : 1]);
          const uint32_t firstGroup = rows.committed / ratio;
          for (uint32_t g = 0; g <= rows.rows; ++g) groups[g] = (firstGroup + g) * ratio;
        }
      }
      chunkHasVisual_[c] = hasVisual ? 1 : 0;
      const uint64_t staged = uint64_t{engramLayers} * chunk.rows * perToken;
      for (uint32_t table = 0; table < engramLayers; ++table)
        for (uint64_t at = uint64_t{table} * chunk.rows * perToken; at < (table + 1ull) * chunk.rows * perToken; ++at)
          ids[at] += weights_.engramFirstRows[table];
      const uint64_t rowBytes = weights_.streamedTable->table().rowBytes;
      weights_.streamedTable->stage({ids, staged}, {contents<uint8_t>(s.engramStaging), staged * rowBytes},
                                    {contents<uint32_t>(s.engramSlots), staged}, SparseRowUse::Prefill, true);
      ops::ManifoldHyperConnection::addInit(graph, chunk.buffers.hidden[0], s.streams, mhc_, chunk.rows);
    }
    ffn[c] = {.input = chunk.buffers.normalized,
              .residual = zeros_,
              .output = s.ffnOut,
              .scratch = chunk.buffers.moe,
              .visualMask = chunkHasVisual_[c] ? s.visualMask : metal::MetalBuffer{}};
  }
  if (begins) readAhead(chunks);
  // 为各分块构造 CED 解码层（第 candidateLayer..layers-1 层）裁剪计划与子视图。
  const uint32_t hidden = layout.hiddenSize;
  const uint32_t decoderStart = d_.candidateLayer;
  std::vector<CedPlan> ced(chunks.size());
  std::vector<std::vector<Rows>> decoderSequences(chunks.size());
  std::vector<std::vector<QwenTargetStateCapture>> decoderCaptures(chunks.size());
  std::vector<ops::MoePlan> decoderPlans;
  decoderPlans.reserve(chunks.size());
  std::vector<ops::MoeBuffers> decoderFfn(chunks.size());
  for (uint32_t c = 0; c < chunks.size(); ++c) {
    ced[c] = planChunkCed(chunks[c], layout.slidingWindow);
    if (ced[c].localStart > 0) {
      const uint32_t off = ced[c].localStart, r = ced[c].replayRows;
      decoderPlans.push_back(operators_.moe(moeShape_, geometry_.moeRouterFormat, r, ops::StepKind::Prefill));
      decoderFfn[c] = {.input = fromRow(chunks[c].buffers.normalized, off, hidden, 2),
                       .residual = zeros_,
                       .output = fromRow(prefill_[c].ffnOut, off, hidden, 2),
                       .scratch = chunks[c].buffers.moe,
                       .visualMask = chunkHasVisual_[c] ? rowsOf<uint8_t>(prefill_[c].visualMask, off, r, 1)
                                                        : metal::MetalBuffer{}};
      Rows trimmed = sequences[c].front();
      for (const QwenTargetStateCapture &cap : trimmed.captures) {
        if (cap.row > off) {
          QwenTargetStateCapture shifted = cap;
          shifted.row -= off;
          decoderCaptures[c].push_back(std::move(shifted));
        }
      }
      trimmed.rowBegin = 0;
      trimmed.rows = r;
      trimmed.committed += off;
      trimmed.captures = decoderCaptures[c];
      trimmed.windowFloor = ced[c].windowFloor;
      decoderSequences[c].push_back(trimmed);
    } else {
      decoderPlans.push_back(plans[c]);
      decoderFfn[c] = ffn[c];
      decoderSequences[c] = sequences[c];
      if (ced[c].windowFloor > 0 && !decoderSequences[c].empty())
        decoderSequences[c].front().windowFloor = ced[c].windowFloor;
    }
  }
  std::vector<ops::MoeLoadPart> parts, decoderParts;
  for (uint32_t c = 0; c < chunks.size(); ++c) {
    parts.push_back({&ffn[c], &plans[c]});
    if (!ced[c].skipDecoder) decoderParts.push_back({&decoderFfn[c], &decoderPlans[c]});
  }
  bool anyCedCompress = false;
  for (uint32_t c = 0; c < chunks.size(); ++c)
    anyCedCompress |= ced[c].skipDecoder || ced[c].localStart > 0;
  // 若多块预填充中含视觉 token 且启用跨块合并 MoE，预先按编码器/解码器两阶段顺序打包合并视觉行掩码，
  // 使多图或图文长提示（> 2048 tokens）同样享有 4 块合并 MoE 吞吐并逐行精确切换 bias_vl。
  bool anyChunkVisual = false;
  for (uint32_t c = 0; c < chunks.size(); ++c) anyChunkVisual |= chunkHasVisual_[c] != 0;
  if (anyChunkVisual && geometry_.groupedMoePrefill && prefillChunks_ > 1) {
    for (uint32_t phase = 0; phase < 2u; ++phase) {
      auto *dst = contents<uint8_t>(groupedMoeVisualMask_[phase]);
      uint32_t cursor = 0;
      for (uint32_t c = 0; c < chunks.size(); ++c) {
        if (phase == 1u && ced[c].skipDecoder) continue;
        const uint32_t rowOff = phase == 1u ? ced[c].localStart : 0u;
        const uint32_t activeRows = rowOff ? ced[c].replayRows : chunks[c].rows;
        if (chunkHasVisual_[c]) {
          std::memcpy(dst + cursor, contents<const uint8_t>(prefill_[c].visualMask) + rowOff, activeRows);
        } else {
          std::memset(dst + cursor, 0, activeRows);
        }
        cursor += activeRows;
      }
    }
  }
  for (uint32_t index = layers.first; index < layers.end; ++index) {
    const DeepSeek41LayerWeights &layer = weights_.layers[index];
    const bool inDecoder = index >= decoderStart;
    // 在解码层起始处（第 20 层）：若任一分块触发 CED 跳过或尾部裁剪，按分块升序全量执行层 20 压缩器，
    // 确保多块链式 openGroup 状态传递严格有序，且全部 token 的全局压缩 KV 均在解码注意力前写入。
    if (index == decoderStart && layer.compressor && anyCedCompress) {
      for (uint32_t c = 0; c < chunks.size(); ++c) {
        const QwenTargetPrefillChunk &chunk = chunks[c];
        const Scratch &s = prefill_[c];
        ops::ManifoldHyperConnection::addPreNorm(graph, s.streams, index ? s.ffnMixes : firstMixes_,
                                                 layer.attentionNorm.buffer, chunk.buffers.normalized, mhc_,
                                                 chunk.rows);
        for (const Rows &sequence : sequences[c])
          addSourceGroups(graph, s, index, sequence, chunk.buffers.normalized, kvLayers);
      }
    }
    if (inDecoder && decoderParts.empty()) continue;
    const bool streams = layer.ffn.stream != nullptr;
    // 统计本层活跃分块及其行偏移，当满足常驻多块且总行数超过单块预算（2048）时合并为单次跨块 MoE 派发。
    uint32_t activeChunks = 0, totalActiveRows = 0;
    bool anyVisual = false;
    std::array<uint32_t, kPrefillGroupChunks> groupRowOffsets{};
    for (uint32_t c = 0; c < chunks.size(); ++c) {
      if (inDecoder && ced[c].skipDecoder) continue;
      const uint32_t rowOff = inDecoder ? ced[c].localStart : 0u;
      const uint32_t activeRows = rowOff ? ced[c].replayRows : chunks[c].rows;
      groupRowOffsets[c] = totalActiveRows;
      totalActiveRows += activeRows;
      anyVisual |= chunkHasVisual_[c] != 0;
      ++activeChunks;
    }
    const bool useGroupedMoe = !streams && geometry_.groupedMoePrefill && activeChunks > 1 &&
                               totalActiveRows > kPrefillRows && totalActiveRows <= prefillChunks_ * kPrefillRows;
    // 关闭 CED 执行全 40 层大批量预填充时，在第 20 层处保留单次保持唤醒的命令缓冲区切分（约 12 us），
    // 兼顾超长上下文下 Metal 单缓冲区时长安全与零空闲排空开销。
    if (index == decoderStart && totalActiveRows > kLayerTile && deepSeek41PrefillNoHostSyncEnabled() &&
        operators_.calibration().floatTile.neuralAccelerator && d_.indexerHeads == LATENT_INDEX_NAX_HEADS &&
        ops::LatentIndex::naxEnabled())
      graph.host([] {}, {}, metal::HostStepGpu::Awake);
    for (uint32_t c = 0; c < chunks.size(); ++c) {
      if (inDecoder && ced[c].skipDecoder) continue;
      const QwenTargetPrefillChunk &chunk = chunks[c];
      const Scratch &s = prefill_[c];
      const uint32_t rowOff = inDecoder ? ced[c].localStart : 0u;
      const uint32_t activeRows = rowOff ? ced[c].replayRows : chunk.rows;
      if (layer.engram)
        addEngram(graph, s, chunk.buffers.linearScratch, false, index, chunk.rows,
                  engramLayers * chunk.rows * perToken, chunkHasVisual_[c] != 0);
      if (const auto slot = geometry_.captureSlot(index))
        for (const QwenTargetPrefillSequence &sequence : chunk.sequences)
          for (uint32_t i = 0; i < sequence.captureCount; ++i) {
            const QwenTargetPrefillCapture &capture = sequence.captures[i];
            addStreamCapture(graph,
                             rowsOf<float>(s.streams, capture.sourceStart, capture.rows, MHC_STREAMS * hidden), *slot,
                             chunk.buffers.captured, capture.destinationStart, capture.rows);
          }
      const metal::MetalBuffer normView =
          rowOff ? fromRow(chunk.buffers.normalized, rowOff, hidden, 2) : chunk.buffers.normalized;
      const bool skipComp = index == decoderStart && anyCedCompress;
      addAttention(graph, s, chunk.buffers.linearScratch, false, index,
                   inDecoder ? decoderSequences[c] : sequences[c], activeRows, normView,
                   index ? s.ffnMixes : firstMixes_, kvLayers, rowOff, skipComp);
      const metal::MetalBuffer streamsView =
          rowOff ? rowsOf<float>(s.streams, rowOff, activeRows, MHC_STREAMS * hidden) : s.streams;
      const metal::MetalBuffer attnMixView =
          rowOff ? rowsOf<float>(s.attentionMixes, rowOff, activeRows, MHC_MIXES) : s.attentionMixes;
      const metal::MetalBuffer ffnMixView =
          rowOff ? rowsOf<float>(s.ffnMixes, rowOff, activeRows, MHC_MIXES) : s.ffnMixes;
      ops::ManifoldHyperConnection::addMix(graph, streamsView, layer.ffnMix.fn, layer.ffnMix.scale, layer.ffnMix.base,
                                           s.mixChunks, ffnMixView, mhc_, activeRows);
      ops::ManifoldHyperConnection::addPreNorm(graph, streamsView, attnMixView, layer.ffnNorm.buffer, normView, mhc_,
                                               activeRows);
      if (useGroupedMoe) {
        ops::RowCopy::add(graph, normView, {0, hidden, 0}, groupedMoeInput_, {groupRowOffsets[c], hidden, 0},
                          activeRows, hidden);
      } else {
        ops::MoE::addRouting(graph, inDecoder ? decoderFfn[c] : ffn[c], layer.ffn,
                             inDecoder ? decoderPlans[c] : plans[c]);
      }
    }
    if (useGroupedMoe) {
      // 跨分块合并 MoE 路径：单次路由与专家前向处理全部活跃行（最高 8192 行），含逐行 visualMask 支持并零拷贝回写流形残差。
      const ops::MoePlan groupedPlan = operators_.groupedMoe(moeShape_, geometry_.moeRouterFormat, totalActiveRows);
      const ops::MoeBuffers groupedFfn{
          .input = groupedMoeInput_,
          .residual = zeros_,
          .output = groupedMoeOutput_,
          .scratch = groupedMoeScratch_,
          .visualMask = anyVisual ? rowsOf<uint8_t>(groupedMoeVisualMask_[inDecoder ? 1u : 0u], 0, totalActiveRows, 1)
                                  : metal::MetalBuffer{}};
      ops::MoE::addRouting(graph, groupedFfn, layer.ffn, groupedPlan);
      ops::MoE::addRouted(graph, groupedFfn, layer.ffn, groupedPlan);
      for (uint32_t c = 0; c < chunks.size(); ++c) {
        if (inDecoder && ced[c].skipDecoder) continue;
        const Scratch &s = prefill_[c];
        const uint32_t rowOff = inDecoder ? ced[c].localStart : 0u;
        const uint32_t activeRows = rowOff ? ced[c].replayRows : chunks[c].rows;
        const metal::MetalBuffer streamsView =
            rowOff ? rowsOf<float>(s.streams, rowOff, activeRows, MHC_STREAMS * hidden) : s.streams;
        const metal::MetalBuffer ffnOutView =
            rowsOf<uint16_t>(groupedMoeOutput_, groupRowOffsets[c], activeRows, hidden);
        const metal::MetalBuffer ffnMixView =
            rowOff ? rowsOf<float>(s.ffnMixes, rowOff, activeRows, MHC_MIXES) : s.ffnMixes;
        ops::ManifoldHyperConnection::addPost(graph, streamsView, ffnOutView, ffnMixView, mhc_, activeRows);
      }
      continue;
    }
    // A streamed block's load of the union of the chunks' experts, the first
    // chunk's passes over those resident before it running beside it, each
    // later chunk's after the chunk before it's (QwenTarget::addPrefillLayers).
    uint32_t firstActive = UINT32_MAX;
    for (uint32_t c = 0; c < chunks.size(); ++c)
      if (!inDecoder || !ced[c].skipDecoder) {
        firstActive = c;
        break;
      }
    if (streams && firstActive != UINT32_MAX)
      layer.ffn.stream->addLoad(graph, inDecoder ? decoderParts : parts, layer.ffn.streamBlock, [&] {
        ops::MoE::addResident(graph, inDecoder ? decoderFfn[firstActive] : ffn[firstActive], layer.ffn,
                              inDecoder ? decoderPlans[firstActive] : plans[firstActive]);
      });
    for (uint32_t c = 0; c < chunks.size(); ++c) {
      if (inDecoder && ced[c].skipDecoder) continue;
      const Scratch &s = prefill_[c];
      const uint32_t rowOff = inDecoder ? ced[c].localStart : 0u;
      const uint32_t activeRows = rowOff ? ced[c].replayRows : chunks[c].rows;
      if (streams && c != firstActive)
        ops::MoE::addResident(graph, inDecoder ? decoderFfn[c] : ffn[c], layer.ffn,
                              inDecoder ? decoderPlans[c] : plans[c]);
      ops::MoE::addRouted(graph, inDecoder ? decoderFfn[c] : ffn[c], layer.ffn,
                          inDecoder ? decoderPlans[c] : plans[c]);
      const metal::MetalBuffer streamsView =
          rowOff ? rowsOf<float>(s.streams, rowOff, activeRows, MHC_STREAMS * hidden) : s.streams;
      const metal::MetalBuffer ffnOutView =
          rowOff ? fromRow(s.ffnOut, rowOff, hidden, 2) : s.ffnOut;
      const metal::MetalBuffer ffnMixView =
          rowOff ? rowsOf<float>(s.ffnMixes, rowOff, activeRows, MHC_MIXES) : s.ffnMixes;
      ops::ManifoldHyperConnection::addPost(graph, streamsView, ffnOutView, ffnMixView, mhc_, activeRows);
    }
  }
  std::vector<metal::MetalBuffer> outputs;
  if (layers.end != layout.layers) return outputs;
  for (uint32_t c = 0; c < chunks.size(); ++c) {
    // 若本分块经 CED 跳过解码层（第 20..39 层），仍对其末行执行单行 finalNorm 供 Runtime::finiteRow 校验编码器数值有限性。
    const uint32_t rowOff = ced[c].skipDecoder ? chunks[c].rows - 1 : ced[c].localStart;
    const uint32_t activeRows = ced[c].skipDecoder ? 1u : (rowOff ? ced[c].replayRows : chunks[c].rows);
    const metal::MetalBuffer streamsView =
        rowOff ? rowsOf<float>(prefill_[c].streams, rowOff, activeRows, MHC_STREAMS * hidden) : prefill_[c].streams;
    const metal::MetalBuffer ffnMixView =
        rowOff ? rowsOf<float>(prefill_[c].ffnMixes, rowOff, activeRows, MHC_MIXES) : prefill_[c].ffnMixes;
    const metal::MetalBuffer outView =
        rowOff ? rowsOf<uint16_t>(chunks[c].buffers.hidden[1], rowOff, activeRows, hidden)
               : chunks[c].buffers.hidden[1];
    ops::ManifoldHyperConnection::addPreNorm(graph, streamsView, ffnMixView, weights_.finalNorm.buffer, outView,
                                             mhc_, activeRows);
    outputs.push_back(chunks[c].buffers.hidden[1]);
  }
  return outputs;
}

void DeepSeek41Target::readAhead(std::span<const QwenTargetPrefillChunk> chunks) const {
  std::array<const QwenTargetPrefillSequence *, kLanes> last{};
  for (const QwenTargetPrefillChunk &chunk : chunks)
    for (const QwenTargetPrefillSequence &sequence : chunk.sequences) last[sequence.lane] = &sequence;
  const EngramHashTables hash = weights_.engramHash();
  const uint32_t perToken = hash.rowsPerLayer();
  std::vector<uint32_t> ahead, rowIds(uint64_t{hash.layers} * perToken);
  uint64_t budget = uint64_t{prefillChunks_} * kPrefillRows;
  for (const QwenTargetPrefillSequence *sequence : last) {
    if (!sequence) continue;
    const std::span<const uint32_t> prompt = sequence->request.tokens;
    const uint64_t from = sequence->chunk.committed_tokens + sequence->rows;
    const uint64_t end = std::min<uint64_t>(prompt.size(), from + budget);
    if (from >= end) continue;
    for (uint64_t position = from; position < end; ++position) {
      engramRows(hash, prompt, position, rowIds.data());
      for (uint32_t table = 0; table < hash.layers; ++table)
        for (uint32_t i = 0; i < perToken; ++i)
          ahead.push_back(rowIds[uint64_t{table} * perToken + i] + weights_.engramFirstRows[table]);
    }
    budget -= end - from;
    if (!budget) break;
  }
  if (!ahead.empty()) weights_.streamedTable->prefetch(ahead);
}

void DeepSeek41Target::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request) {
  if (lane >= kLanes) throw std::invalid_argument("invalid DeepSeek-V4.1 verify lane");
  if (request.tokens.size() < position) throw std::logic_error("DeepSeek-V4.1 verify history is shorter than its position");
  const uint32_t prior = d_.engramNgram - 1;
  auto *before = contents<uint32_t>(verify_->prior) + uint64_t{lane} * prior;
  bool blocked = false;
  for (uint32_t back = 1; back <= prior; ++back) {
    if (!blocked && position >= back) {
      const uint32_t raw = request.tokens[position - back];
      if (raw == DeepSeek41Layout::kImageTokenId) {
        blocked = true;
      } else {
        before[back - 1] = raw;
        continue;
      }
    } else {
      blocked = true;
    }
    before[back - 1] = d_.engramPadToken;
  }
  preparedPositions_[lane] = position;
}

// 功能：构造 DeepSeek-V4.1 解码校验步的道内行布局与全表 Engram 哈希行号（实际 SSD 暂存延后至 addDecode 与前序层计算异步重叠）。
// 参数：graph 计算图；input 校验步输入（token、树行与道布局）。
// 返回值：无。
void DeepSeek41Target::addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const {
  const ops::StepRows &step = input.step;
  ops::requireStepRows(step);
  const Scratch &s = *verify_;
  const uint32_t lanes = step.lanes, stride = deepSeek41LaneStride(step), rows = lanes * stride;
  // The step's rows in the target's layout, their positions, each lane's row
  // count and its groups' positions.
  std::array<uint32_t, kLanes> committed{};
  for (uint32_t lane = 0; lane < lanes; ++lane) committed[lane] = static_cast<uint32_t>(preparedPositions_[lane]);
  ops::LatentAttention::addLaneRows(graph, input.tokens, s.tokens,
                                    {.packed = input.laneRows,
                                     .counts = s.laneCounts,
                                     .strided = s.laneLayout,
                                     .positions = s.positions,
                                     .groups = s.groupPositions,
                                     .groupStride = s.rows + 1},
                                    std::span(committed).first(lanes), stride, 1, true);
  const uint32_t engramLayers = static_cast<uint32_t>(std::popcount(d_.engramLayers));
  EngramHashParams params{.rows = rows,
                          .lane_rows = stride,
                          .layers = engramLayers,
                          .ngram = d_.engramNgram,
                          .heads = d_.engramHeads,
                          .pad = d_.engramPadToken,
                          .first_rows = {}};
  for (uint32_t table = 0; table < engramLayers; ++table) params.first_rows[table] = weights_.engramFirstRows[table];
  ops::Engram::addHash(graph, s.tokens, s.prior, weights_.engramTokenMap, weights_.engramMultipliers,
                       weights_.engramPrimes, weights_.engramOffsets, s.engramIds, params);
}

// 功能：编码 DeepSeek-V4.1 解码步全层前向计算；在专家常驻且未关闭开关时，利用 CommandGraph::host 的 beside 通道将每张
//      Engram 表的 CPU/SSD 暂存与前序层 GPU 计算重叠（第 1 层表与 Embedding+mHC+第 0 层重叠，第 14 层表与第 1..13 层完全重叠）。
// 参数：graph 计算图；chunk 解码步分块描述；kv KV 页存储。
// 返回值：解码步末层归一化隐状态缓冲列表。
std::vector<metal::MetalBuffer> DeepSeek41Target::addDecode(metal::CommandGraph &graph,
                                                            const QwenTargetPrefillChunk &chunk,
                                                            const kv::PageStorage &kv) const {
  const DeepSeek41Layout &layout = weights_.layout;
  const QwenTargetDecodeBuffers &d = *chunk.decode;
  const ops::StepRows &step = d.step;
  ops::requireStepRows(step);
  if (chunk.sequences.size() != step.lanes || chunk.rows != step.rows || kv.layers().size() != sources_.size())
    throw std::invalid_argument("invalid DeepSeek-V4.1 decode step");
  const std::span<const SplashKvLayer> kvLayers = kv.layers();
  const Scratch &s = *verify_;
  const uint32_t lanes = step.lanes, stride = deepSeek41LaneStride(step), rows = lanes * stride;
  const uint32_t engramLayers = static_cast<uint32_t>(std::popcount(d_.engramLayers));
  const uint32_t perToken = (d_.engramNgram - 1) * d_.engramHeads;
  const uint64_t perTable = uint64_t{rows} * perToken;
  std::vector<Rows> sequences;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const QwenTargetPrefillSequence &sequence = chunk.sequences[lane];
    const uint32_t committed = static_cast<uint32_t>(sequence.chunk.committed_tokens);
    if (preparedPositions_[lane] != committed)
      throw std::logic_error("a DeepSeek-V4.1 decode lane's inputs were prepared for another position");
    if (!sequence.auxiliaryIn || sequence.pageTables.size() != 1)
      throw std::invalid_argument("DeepSeek-V4.1 decode lane without its state");
    Rows lane_{.rowBegin = lane * stride,
               .rows = stride,
               .committed = committed,
               .lane = lane,
               .pageTable = sequence.pageTables.front(),
               .stateIn = sequence.auxiliaryIn,
               .verifyRows = s.laneCounts};
    for (uint32_t kind = 0; kind < 2; ++kind)
      lane_.groupPositions[kind] = rowsOf<uint32_t>(s.groupPositions, (lane * 2 + kind) * (s.rows + 1), stride + 1, 1);
    sequences.push_back(lane_);
  }
  const ops::MoePlan plan = operators_.moe(moeShape_, geometry_.moeRouterFormat, rows, ops::StepKind::Decode);
  const ops::MoeBuffers ffn{.input = chunk.buffers.normalized,
                            .residual = zeros_,
                            .output = s.ffnOut,
                            .scratch = chunk.buffers.moe,
                            .lanes = lanes,
                            .laneRows = s.laneLayout};
  const ops::LinearScratch &linear = chunk.buffers.linearScratch;
  const metal::MetalBuffer hidden = chunk.buffers.hidden[1];
  const auto encodeLayerBody = [&](uint32_t index) {
    const DeepSeek41LayerWeights &layer = weights_.layers[index];
    if (const auto slot = geometry_.captureSlot(index))
      addStreamCapture(graph, s.streams, *slot, d.capturedTargetHidden, 0, rows);
    addAttention(graph, s, linear, true, index, sequences, rows, chunk.buffers.normalized,
                 index ? s.ffnMixes : firstMixes_, kvLayers);
    ops::ManifoldHyperConnection::addMix(graph, s.streams, layer.ffnMix.fn, layer.ffnMix.scale, layer.ffnMix.base,
                                         s.mixChunks, s.ffnMixes, mhc_, rows);
    ops::ManifoldHyperConnection::addPreNorm(graph, s.streams, s.attentionMixes, layer.ffnNorm.buffer,
                                             chunk.buffers.normalized, mhc_, rows);
    ops::MoE::addRouting(graph, ffn, layer.ffn, plan);
    if (layer.ffn.stream) {
      const ops::MoeLoadPart part{&ffn, &plan};
      layer.ffn.stream->addLoad(graph, std::span(&part, 1), layer.ffn.streamBlock,
                                [&] { ops::MoE::addResident(graph, ffn, layer.ffn, plan); });
    }
    ops::MoE::addRouted(graph, ffn, layer.ffn, plan);
    ops::ManifoldHyperConnection::addPost(graph, s.streams, s.ffnOut, s.ffnMixes, mhc_, rows);
  };
  std::vector<uint32_t> engramIndices;
  engramIndices.reserve(engramLayers);
  for (uint32_t index = 0; index < layout.layers; ++index)
    if (weights_.layers[index].engram) engramIndices.push_back(index);
  bool canOverlap = deepSeek41EngramOverlapEnabled() && !engramIndices.empty();
  if (canOverlap) {
    for (uint32_t index = 0; index < engramIndices.back(); ++index)
      if (weights_.layers[index].ffn.stream) {
        canOverlap = false;
        break;
      }
  }
  if (canOverlap) {
    const auto stageTableWork = [store = weights_.streamedTable, ids = s.engramIds, slots = s.engramSlots,
                                 staging = s.engramStaging, perTable](uint32_t table) {
      return [store, ids, slots, staging, perTable, table] {
        const uint64_t rowBytes = store->table().rowBytes;
        const uint64_t offset = uint64_t{table} * perTable;
        store->stage({contents<const uint32_t>(ids) + offset, perTable},
                     {contents<uint8_t>(staging), perTable * rowBytes},
                     {contents<uint32_t>(slots) + offset, perTable}, SparseRowUse::Decode, false);
      };
    };
    const std::vector<metal::MetalBuffer> stageWrites{s.engramSlots, s.engramStaging};
    graph.host(
        stageTableWork(0), {}, metal::HostStepGpu::Awake, {},
        [&] {
          addEmbedding(graph, s.tokens, hidden, rows);
          ops::ManifoldHyperConnection::addInit(graph, hidden, s.streams, mhc_, rows);
          for (uint32_t index = 0; index < engramIndices.front(); ++index) encodeLayerBody(index);
        },
        stageWrites);
    for (uint32_t table = 0; table < engramIndices.size(); ++table) {
      const uint32_t engramLayer = engramIndices[table];
      addEngram(graph, s, linear, true, engramLayer, rows, static_cast<uint32_t>(perTable));
      if (table + 1 < engramIndices.size()) {
        const uint32_t nextEngramLayer = engramIndices[table + 1];
        graph.host(
            stageTableWork(table + 1), {}, metal::HostStepGpu::Awake, {},
            [&] {
              for (uint32_t index = engramLayer; index < nextEngramLayer; ++index) encodeLayerBody(index);
            },
            stageWrites);
      } else {
        for (uint32_t index = engramLayer; index < layout.layers; ++index) encodeLayerBody(index);
      }
    }
  } else {
    if (!engramIndices.empty()) {
      const uint64_t count = uint64_t{engramLayers} * perTable;
      graph.host(
          [store = weights_.streamedTable, ids = s.engramIds, slots = s.engramSlots, staging = s.engramStaging, count] {
            const uint64_t rowBytes = store->table().rowBytes;
            store->stage({contents<const uint32_t>(ids), count}, {contents<uint8_t>(staging), count * rowBytes},
                         {contents<uint32_t>(slots), count}, SparseRowUse::Decode, false);
          },
          {}, metal::HostStepGpu::Awake);
    }
    addEmbedding(graph, s.tokens, hidden, rows);
    ops::ManifoldHyperConnection::addInit(graph, hidden, s.streams, mhc_, rows);
    for (uint32_t index = 0; index < layout.layers; ++index) {
      if (weights_.layers[index].engram)
        addEngram(graph, s, linear, true, index, rows, static_cast<uint32_t>(engramLayers * perTable));
      encodeLayerBody(index);
    }
  }
  ops::ManifoldHyperConnection::addPreNorm(graph, s.streams, s.ffnMixes, weights_.finalNorm.buffer, hidden, mhc_,
                                           rows);
  std::array<uint32_t, kLanes> committed{};
  ops::LatentAttention::addLaneRows(graph, hidden, d.finalHidden, {.packed = chunk.buffers.laneRows},
                                    std::span(committed).first(lanes), stride, layout.hiddenSize / 2, false);
  // The head computes each row as the plan of the lanes' rows does, as the
  // layers did, whatever rows the packed layout holds.
  operators_.decodeLinear().addProjection(graph, d.finalHidden, weights_.logitsProjection, d.logits, step.rows, linear,
                                          rows);
  return {d.finalHidden};
}

void DeepSeek41Target::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const {
  project(graph, std::move(hidden), vocabularyProjection(), std::move(logits), rows, scratch);
}

void DeepSeek41Target::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                      const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  const Scratch &s = *verify_;
  const uint32_t window = weights_.layout.slidingWindow, stride = deepSeek41LaneStride(step);
  // Each lane's retained rows are the path its acceptance wrote, a chain's
  // first rows (QwenTargetCommitBuffers::retainedRows).
  for (uint32_t lane = 0; lane < step.lanes; ++lane) {
    const uint32_t committed = static_cast<uint32_t>(preparedPositions_[lane]);
    for (uint32_t layer = 0; layer < weights_.layout.layers; ++layer)
      ops::LatentAttention::addRingUpdate(
          graph, ring(buffers.auxiliaryIn[lane], layer),
          rowsOf<uint16_t>(s.layerLatents, layer * s.rows + lane * stride, stride, kLatent),
          ring(buffers.auxiliaryOut[lane], layer), buffers.retainedRows, committed, stride, window, lane);
    for (uint32_t source = 0; source < sources_.size(); ++source) {
      if (ratioOf(source) == 1) continue;
      const uint32_t paired = pairedOf_[source];
      const uint64_t laneBytes = uint64_t{kVerifyRows + 1} * kLatent * sizeof(float);
      const uint64_t at = (uint64_t{paired} * kLanes + lane) * laneBytes;
      ops::LatentAttention::addOpenCommit(graph, backend_.view(s.sourceKv, at, laneBytes),
                                          backend_.view(s.sourceGate, at, laneBytes),
                                          openGroup(buffers.auxiliaryOut[lane], paired), buffers.retainedRows,
                                          committed, kLatent, lane);
    }
  }
}

QwenTargetGeometry qwenTargetGeometry(const DeepSeek41Weights &weights, std::span<const uint32_t> captureLayers) {
  QwenTargetGeometry geometry(weights.layout, captureLayers);
  geometry.kvLayout = weights.layout.kvLayout(deepSeek41PackedFp4KvEnabled());
  geometry.stateLayout = weights.layout.gdnStateLayout();
  std::vector<const ops::BlockMoeWeights *> moeBlocks;
  for (const DeepSeek41LayerWeights &layer : weights.layers) {
    for (const ops::Projection *projection : {&layer.queryA, &layer.queryB, &layer.kv, &layer.outputB})
      geometry.include(*projection);
    for (const ops::Projection &group : layer.outputA) geometry.include(group);
    if (layer.engram) geometry.include(layer.engram->kv);
    moeBlocks.push_back(&layer.ffn);
  }
  geometry.finish(moeBlocks, weights.logitsProjection);
  return geometry;
}

std::unique_ptr<QwenTarget> makeQwenTarget(const DeepSeek41Weights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<DeepSeek41Target>(weights, geometry, backend, operators, prefillChunks);
}

// 功能：汇总 DeepSeek-V4.1 目标模型预填充与解码自持暂存字节数（透传跨分块合并 MoE 与 INT8 专家标志）。
// 参数：layout 模型结构；geometry 目标几何配置；prefillChunks 预填充分块数；tableRowBytes Engram 单行字节数。
// 返回值：预填充与解码各自的暂存区字节数。
QwenTargetScratchBytes qwenTargetScratchBytes(const DeepSeek41Layout &layout, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t tableRowBytes) {
  const DeepSeek41Dimensions &d = layout.deepseek;
  return DeepSeek41Target::scratchBytes(layout, {layout.hiddenSize, d.sinkhornIterations, d.hcEpsilon, d.normEpsilon},
                                        prefillChunks, tableRowBytes, geometry.groupedMoePrefill,
                                        geometry.moeInt8Experts);
}

// A step stages the Engram rows of its rows, every Engram layer's at once
// (each Engram layer reads (n-gram - 1) * heads rows of a token), and the
// read-ahead of the next prefill command, a group's chunks at most, may have
// them queued or in flight beside a chunk's more.
SparseRowStoreOptions streamedTableRows(const DeepSeek41Layout &layout) {
  const DeepSeek41Dimensions &d = layout.deepseek;
  const uint32_t stageRows = ExecutionLimits::prefillTokenBudget * static_cast<uint32_t>(std::popcount(d.engramLayers)) *
                             (d.engramNgram - 1) * d.engramHeads;
  return {.prefetchRows = (kPrefillGroupChunks + 1) * stageRows, .stageRows = stageRows};
}

} // namespace splash::model
