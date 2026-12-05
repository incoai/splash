#include "ops/LatentAttention.hpp"

#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::ops {

namespace {

// 功能：检查是否强制回退到旧三遍 8x8 sgmatrix 隐注意力路径（默认关闭，设 SPLASH_DS41_LATENT_MMA=1 可用于 A/B 测速对照）。
// 参数：无。
// 返回值：强制回退返回 true，默认走 Metal 4 NAX 大瓦片核返回 false。
bool latentLegacyMmaEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_LATENT_MMA");
  if (!env || !env[0]) return false;
  const std::string_view value(env);
  return value == "1" || value == "true" || value == "on" || value == "TRUE" || value == "ON";
}

// 功能：检查是否启用 Metal 4 NAX 低行解码值加权 Split-K（默认开启，设 SPLASH_DS41_LATENT_VALUE_SPLIT=0 可关闭对照）。
// 参数：无。
// 返回值：启用返回 true，显式关闭返回 false。
bool latentNaxValueSplitEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_LATENT_VALUE_SPLIT");
  if (!env || !env[0]) return true;
  const std::string_view value(env);
  return value != "0" && value != "false" && value != "off" && value != "FALSE" && value != "OFF";
}

// 功能：根据当前行数、键步长及调用方提供的 parts 暂存字节数，计算 Metal 4 NAX 值加权的最优键维切分数（最高 20 份，避免 M5 Ultra 80 核低行闲置）。
// 参数：rows 行数；keyStride 单行最大键数；heads 注意力头数；valKeys 单块键宽（64 或 32）；partsBytes 可用部分和缓冲字节数。
// 返回值：键维切分数（1 表示不切分直接写 out）。
uint32_t naxValueSplits(uint32_t rows, uint32_t keyStride, uint32_t heads, uint32_t valKeys,
                        uint64_t partsBytes) noexcept {
  // M5 Ultra 80 核实测：R1/5/8/16 提速 4.15x/2.61x/1.69x/1.23x，R>=17 起网格已达 68..128 瓦片不再需要切分与额外 sum 派发。
  if (!latentNaxValueSplitEnabled() || !rows || rows > 16u || keyStride <= valKeys || !partsBytes) return 1u;
  const uint64_t rowBytes = uint64_t{heads} * LATENT_ATTENTION_DIM * sizeof(float);
  const uint32_t capSplits = static_cast<uint32_t>(partsBytes / (uint64_t{rows} * rowBytes));
  if (capSplits <= 1u) return 1u;
  const uint32_t maxBlocks = (keyStride + valKeys - 1u) / valKeys;
  if (maxBlocks <= 1u) return 1u;
  // 目标至少凑满 160–240 个线程组（每行 4 个输出维瓦片），按可用槽位与块数取整。
  const uint32_t desired = std::clamp<uint32_t>((64u + rows - 1u) / rows, 1u, 20u);
  return std::min({desired, capSplits, maxBlocks});
}

} // namespace

bool LatentAttention::valuesFp16Enabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_LATENT_VALUES_FP16");
  if (!env || !env[0]) return true;
  const std::string_view value(env);
  return value != "0" && value != "false" && value != "off" && value != "FALSE" && value != "OFF";
}

bool LatentAttention::naxEnabled() noexcept {
  return !latentLegacyMmaEnabled();
}

uint32_t LatentAttention::splits(uint32_t rows) noexcept {
  // A decode row's 8 head blocks in 16 parts take 128 threadgroups.
  return std::clamp<uint32_t>(LATENT_ATTENTION_MAX_SPLITS / std::max(rows, 1u), 1, LATENT_ATTENTION_MAX_SPLITS);
}

uint64_t LatentAttention::partBytes(uint32_t heads, uint32_t rows) noexcept {
  const uint32_t parts = splits(rows);
  return parts > 1 ? uint64_t{rows} * parts * heads * LATENT_ATTENTION_DIM * sizeof(float) : 0;
}

namespace {

void addKeyLists(metal::CommandGraph &graph, metal::MetalBuffer positions, metal::MetalBuffer selected,
                 metal::MetalBuffer indices, metal::MetalBuffer counts, LatentAttentionKeysParams params,
                 metal::MetalBuffer limits = {}) {
  const uint32_t rows = params.rows, window = params.window, selectedStride = params.selected,
                 keyStride = params.key_stride;
  if (!rows || !window || params.ring < window || keyStride < uint64_t{window} + selectedStride)
    throw std::invalid_argument("invalid latent attention key lists");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "latent attention key positions");
  requireBytes(selected, uint64_t{rows} * selectedStride * sizeof(uint32_t), "latent attention selected groups");
  requireBytes(indices, uint64_t{rows} * keyStride * sizeof(uint32_t), "latent attention key indices");
  requireBytes(counts, uint64_t{rows} * sizeof(uint32_t), "latent attention key counts");
  if (params.limited) requireBytes(limits, uint64_t{params.lane + 1} * sizeof(uint32_t), "latent attention row limits");
  // A selection of none, and no limits, bind the positions in their place,
  // unread.
  metal::MetalBuffer groups = selectedStride ? std::move(selected) : positions;
  if (!params.limited) limits = positions;
  graph.add("latent_attention_keys",
            {std::move(positions), std::move(groups), std::move(indices), std::move(counts), std::move(limits)},
            params, {rows, 1, 1}, {LATENT_ATTENTION_THREADS, 1, 1});
}

} // namespace

void LatentAttention::addKeys(metal::CommandGraph &graph, metal::MetalBuffer positions, metal::MetalBuffer selected,
                              metal::MetalBuffer indices, metal::MetalBuffer counts, uint32_t window, uint32_t ring,
                              uint32_t selectedStride, uint32_t keyStride, uint32_t rows) {
  addKeyLists(graph, std::move(positions), std::move(selected), std::move(indices), std::move(counts),
              {rows, window, ring, selectedStride, keyStride, 0, 0, 0, 0, 0, 0, 0});
}

void LatentAttention::addKeys(metal::CommandGraph &graph, metal::MetalBuffer positions, metal::MetalBuffer selected,
                              metal::MetalBuffer indices, metal::MetalBuffer counts, SplitKeys keys,
                              uint32_t selectedStride, uint32_t keyStride, uint32_t rows) {
  const bool limited = static_cast<bool>(keys.limits);
  addKeyLists(graph, std::move(positions), std::move(selected), std::move(indices), std::move(counts),
              {rows, keys.window, keys.ring, selectedStride, keyStride, keys.committed, 1, keys.ratio,
               limited ? 1u : 0u, keys.lane, keys.windowFloor, 0u},
              keys.limits);
}

void LatentAttention::add(metal::CommandGraph &graph, metal::MetalBuffer q, metal::MetalBuffer window,
                          metal::MetalBuffer compressed, metal::MetalBuffer indices, metal::MetalBuffer counts,
                          metal::MetalBuffer sinks, metal::MetalBuffer scores, metal::MetalBuffer parts,
                          metal::MetalBuffer out, uint32_t heads, uint32_t keyStride, float scale, uint32_t rows,
                          bool neuralAccelerator) {
  add(graph, std::move(q), WindowLatents{.step = std::move(window), .ring = {}, .ringSlots = 0},
      CompressedKeys{.pool = std::move(compressed), .pageTable = {}, .kv = {}}, std::move(indices), std::move(counts),
      std::move(sinks), std::move(scores), std::move(parts), std::move(out), heads, keyStride, scale, rows,
      neuralAccelerator);
}

void LatentAttention::add(metal::CommandGraph &graph, metal::MetalBuffer q, const WindowLatents &window,
                          const CompressedKeys &compressed, metal::MetalBuffer indices, metal::MetalBuffer counts,
                          metal::MetalBuffer sinks, metal::MetalBuffer scores, metal::MetalBuffer parts,
                          metal::MetalBuffer out, uint32_t heads, uint32_t keyStride, float scale, uint32_t rows,
                          bool neuralAccelerator) {
  if (!rows || !heads || heads > LATENT_ATTENTION_MAX_HEADS || !keyStride || !window.step ||
      (window.ringSlots && !window.ring) || !compressed.pool == !compressed.pageTable)
    throw std::invalid_argument("invalid latent attention shape");
  constexpr uint64_t dim = LATENT_ATTENTION_DIM;
  requireBytes(q, uint64_t{rows} * heads * dim * sizeof(uint16_t), "latent attention queries");
  requireBytes(indices, uint64_t{rows} * keyStride * sizeof(uint32_t), "latent attention key indices");
  requireBytes(counts, uint64_t{rows} * sizeof(uint32_t), "latent attention key counts");
  requireBytes(sinks, uint64_t{heads} * sizeof(float), "latent attention sinks");
  requireBytes(scores, uint64_t{rows} * heads * keyStride * sizeof(float), "latent attention scores");
  requireBytes(out, uint64_t{rows} * heads * dim * sizeof(float), "latent attention output");
  requireBytes(parts, partBytes(heads, rows), "latent attention parts");
  const uint32_t split = splits(rows);
  const bool paged = static_cast<bool>(compressed.pageTable);
  const bool fp4 = paged && compressed.packedFp4;
  const LatentAttentionParams params{rows, heads, keyStride, scale, split, window.ringSlots, compressed.kv};
  // Without a ring the step's latents stand in its binding, unread.
  const metal::MetalBuffer ring = window.ringSlots ? window.ring : window.step;
  const metal::MetalBuffer keys = paged ? compressed.pageTable : compressed.pool;
  // 在支持 Metal 4 NAX 的芯片（Apple10+ M5/M6）且头数为 64 时，全行数（含单路 1–16 行长上下文解码）统一走
  // Metal 4 NAX 大瓦片隐注意力（64x64x128 Q@K^T + softmax + 单遍 FP16 或双 BF16 残差 P@V）；
  // 在 Apple8/9、头数非 64 或显式设置 SPLASH_DS41_LATENT_MMA=1 时回退至原有 sgmatrix/标量路径。
  if (neuralAccelerator && heads == LATENT_ATTENTION_NAX_HEADS && !latentLegacyMmaEnabled()) {
    const bool useFp16Values = valuesFp16Enabled();
    const uint32_t valKeys = useFp16Values ? LATENT_ATTENTION_NAX_VALUE_F16_KEYS : LATENT_ATTENTION_NAX_VALUE_KEYS;
    const uint32_t valSplits = naxValueSplits(rows, keyStride, heads, valKeys, parts ? parts.sizeBytes() : 0u);
    const LatentAttentionParams naxParams{rows, heads, keyStride, scale, valSplits, window.ringSlots, compressed.kv};
    const char *scoresKernel =
        fp4 ? "latent_attention_scores_nax_paged_fp4"
            : (paged ? "latent_attention_scores_nax_paged" : "latent_attention_scores_nax");
    const char *batchedScoresKernel =
        fp4 ? "latent_attention_scores_nax_batched_paged_fp4"
            : (paged ? "latent_attention_scores_nax_batched_paged" : "latent_attention_scores_nax_batched");
    graph.add(scoresKernel, {std::move(q), window.step, keys, indices, counts, scores, ring}, naxParams,
              {rows, (keyStride + LATENT_ATTENTION_NAX_SCORE_KEYS - 1) / LATENT_ATTENTION_NAX_SCORE_KEYS, 1},
              {LATENT_ATTENTION_NAX_SCORE_THREADS, 1, 1});
    graph.alternate(batchedScoresKernel);
    graph.add(useFp16Values ? "latent_attention_softmax_f16_v4" : "latent_attention_softmax_v4",
              {scores, counts, std::move(sinks)}, naxParams, {rows, heads, 1}, {256, 1, 1});
    const char *valuesKernel =
        useFp16Values
            ? (fp4 ? "latent_attention_values_nax_f16_paged_fp4"
                   : (paged ? "latent_attention_values_nax_f16_paged" : "latent_attention_values_nax_f16"))
            : (fp4 ? "latent_attention_values_nax_paged_fp4"
                   : (paged ? "latent_attention_values_nax_paged" : "latent_attention_values_nax"));
    const char *batchedValuesKernel =
        useFp16Values
            ? (fp4 ? "latent_attention_values_nax_f16_batched_paged_fp4"
                   : (paged ? "latent_attention_values_nax_f16_batched_paged"
                            : "latent_attention_values_nax_f16_batched"))
            : (fp4 ? "latent_attention_values_nax_batched_paged_fp4"
                   : (paged ? "latent_attention_values_nax_batched_paged" : "latent_attention_values_nax_batched"));
    graph.add(valuesKernel,
              {std::move(scores), window.step, keys, std::move(indices), std::move(counts),
               valSplits > 1u ? parts : out, ring},
              naxParams, {rows, LATENT_ATTENTION_DIM / LATENT_ATTENTION_NAX_VALUE_DIM, valSplits},
              {LATENT_ATTENTION_NAX_VALUE_THREADS, 1, 1});
    graph.alternate(batchedValuesKernel);
    if (valSplits > 1u) {
      graph.add("latent_attention_sum", {std::move(parts), std::move(out)}, naxParams,
                {rows, (heads * dim / 4 + LATENT_ATTENTION_THREADS - 1) / LATENT_ATTENTION_THREADS, 1},
                {LATENT_ATTENTION_THREADS, 1, 1});
    } else {
      graph.alternate("latent_attention_sum");
    }
    return;
  }
  if (rows > LATENT_ATTENTION_MAX_SPLITS) {
    graph.add(fp4 ? "latent_attention_scores_mma_paged_fp4"
                  : (paged ? "latent_attention_scores_mma_paged" : "latent_attention_scores_mma"),
              {std::move(q), window.step, keys, indices, counts, scores, ring}, params,
              {rows, (keyStride + LATENT_ATTENTION_MMA_KEYS - 1) / LATENT_ATTENTION_MMA_KEYS, 1},
              {LATENT_ATTENTION_MMA_THREADS, 1, 1});
    graph.add("latent_attention_softmax", {scores, counts, std::move(sinks)}, params, {rows, heads, 1}, {32, 1, 1});
    graph.add(fp4 ? "latent_attention_values_mma_paged_fp4"
                  : (paged ? "latent_attention_values_mma_paged" : "latent_attention_values_mma"),
              {std::move(scores), window.step, keys, std::move(indices), std::move(counts), std::move(out), ring},
              params, {rows, LATENT_ATTENTION_DIM / LATENT_ATTENTION_MMA_VALUES, 1},
              {LATENT_ATTENTION_MMA_THREADS, 1, 1});
    return;
  }
  graph.add(fp4 ? "latent_attention_scores_paged_fp4"
                : (paged ? "latent_attention_scores_paged" : "latent_attention_scores"),
            {std::move(q), window.step, keys, indices, counts, scores, ring}, params,
            {rows, (keyStride + LATENT_ATTENTION_KEY_BLOCK - 1) / LATENT_ATTENTION_KEY_BLOCK, 1},
            {LATENT_ATTENTION_THREADS, 1, 1});
  graph.add("latent_attention_softmax", {scores, counts, std::move(sinks)}, params, {rows, heads, 1}, {32, 1, 1});
  graph.add(fp4 ? "latent_attention_values_paged_fp4"
                : (paged ? "latent_attention_values_paged" : "latent_attention_values"),
            {std::move(scores), window.step, keys, std::move(indices), std::move(counts), split > 1 ? parts : out,
             ring},
            params, {rows, (heads + LATENT_ATTENTION_HEAD_BLOCK - 1) / LATENT_ATTENTION_HEAD_BLOCK, split},
            {LATENT_ATTENTION_VALUE_THREADS, 1, 1});
  if (split > 1)
    graph.add("latent_attention_sum", {std::move(parts), std::move(out)}, params,
              {rows, (heads * dim / 4 + LATENT_ATTENTION_THREADS - 1) / LATENT_ATTENTION_THREADS, 1},
              {LATENT_ATTENTION_THREADS, 1, 1});
}

void LatentAttention::addBatched(metal::CommandGraph &graph, metal::MetalBuffer q, const BatchedLanes &lanes,
                                 metal::MetalBuffer indices, metal::MetalBuffer counts, metal::MetalBuffer sinks,
                                 metal::MetalBuffer scores, metal::MetalBuffer out, uint32_t heads, uint32_t keyStride,
                                 float scale, metal::MetalBuffer parts) {
  const auto laneCount = static_cast<uint32_t>(lanes.rings.size());
  if (!laneCount || laneCount > SPLASH_MAXIMUM_BATCH_WIDTH || lanes.compressed.size() != laneCount ||
      !lanes.laneRows || heads != LATENT_ATTENTION_NAX_HEADS || !keyStride || !lanes.step || !lanes.ringSlots)
    throw std::invalid_argument("invalid batched latent attention shape");
  const uint32_t rows = laneCount * lanes.laneRows;
  constexpr uint64_t dim = LATENT_ATTENTION_DIM;
  requireBytes(q, uint64_t{rows} * heads * dim * sizeof(uint16_t), "batched latent attention queries");
  requireBytes(lanes.step, uint64_t{rows} * dim * sizeof(uint16_t), "batched latent attention step latents");
  requireBytes(indices, uint64_t{rows} * keyStride * sizeof(uint32_t), "batched latent attention key indices");
  requireBytes(counts, uint64_t{rows} * sizeof(uint32_t), "batched latent attention key counts");
  requireBytes(sinks, uint64_t{heads} * sizeof(float), "batched latent attention sinks");
  requireBytes(scores, uint64_t{rows} * heads * keyStride * sizeof(float), "batched latent attention scores");
  requireBytes(out, uint64_t{rows} * heads * dim * sizeof(float), "batched latent attention output");
  auto laneAddresses = std::make_shared<std::vector<metal::MetalBuffer>>();
  laneAddresses->reserve(size_t(laneCount) * 2);
  for (uint32_t lane = 0; lane < laneCount; ++lane) {
    if (!lanes.rings[lane]) throw std::invalid_argument("batched latent attention ring is empty");
    laneAddresses->push_back(lanes.rings[lane]);
  }
  for (uint32_t lane = 0; lane < laneCount; ++lane) {
    if (!lanes.compressed[lane]) throw std::invalid_argument("batched latent attention compressed buffer is empty");
    laneAddresses->push_back(lanes.compressed[lane]);
  }
  const bool useFp16Values = valuesFp16Enabled();
  const uint32_t valKeys = useFp16Values ? LATENT_ATTENTION_NAX_VALUE_F16_KEYS : LATENT_ATTENTION_NAX_VALUE_KEYS;
  const uint32_t valSplits = naxValueSplits(rows, keyStride, heads, valKeys, parts ? parts.sizeBytes() : 0u);
  const LatentAttentionParams base{rows, heads, keyStride, scale, valSplits, lanes.ringSlots, lanes.kv};
  const LatentAttentionBatchedParams batched{base, lanes.laneRows, laneCount};
  const bool fp4 = lanes.paged && lanes.packedFp4;
  graph.add(fp4 ? "latent_attention_scores_nax_batched_paged_fp4"
                : (lanes.paged ? "latent_attention_scores_nax_batched_paged" : "latent_attention_scores_nax_batched"),
            {std::move(q), lanes.step, indices, counts, scores}, batched,
            {rows, (keyStride + LATENT_ATTENTION_NAX_SCORE_KEYS - 1) / LATENT_ATTENTION_NAX_SCORE_KEYS, 1},
            {LATENT_ATTENTION_NAX_SCORE_THREADS, 1, 1});
  graph.addresses(laneAddresses);
  graph.add(useFp16Values ? "latent_attention_softmax_f16_v4" : "latent_attention_softmax_v4",
            {scores, counts, std::move(sinks)}, base, {rows, heads, 1}, {256, 1, 1});
  const char *valuesKernel =
      useFp16Values
          ? (fp4 ? "latent_attention_values_nax_f16_batched_paged_fp4"
                 : (lanes.paged ? "latent_attention_values_nax_f16_batched_paged"
                                : "latent_attention_values_nax_f16_batched"))
          : (fp4 ? "latent_attention_values_nax_batched_paged_fp4"
                 : (lanes.paged ? "latent_attention_values_nax_batched_paged" : "latent_attention_values_nax_batched"));
  graph.add(valuesKernel,
            {std::move(scores), lanes.step, std::move(indices), std::move(counts), valSplits > 1u ? parts : out},
            batched, {rows, LATENT_ATTENTION_DIM / LATENT_ATTENTION_NAX_VALUE_DIM, valSplits},
            {LATENT_ATTENTION_NAX_VALUE_THREADS, 1, 1});
  graph.addresses(std::move(laneAddresses));
  if (valSplits > 1u) {
    graph.add("latent_attention_sum", {std::move(parts), std::move(out)}, base,
              {rows, (heads * dim / 4 + LATENT_ATTENTION_THREADS - 1) / LATENT_ATTENTION_THREADS, 1},
              {LATENT_ATTENTION_THREADS, 1, 1});
  }
}

void LatentAttention::addRingUpdate(metal::CommandGraph &graph, metal::MetalBuffer ringIn, metal::MetalBuffer step,
                                    metal::MetalBuffer ringOut, metal::MetalBuffer retained, uint32_t committed,
                                    uint32_t rows, uint32_t ring, uint32_t lane) {
  if (!rows || !ring) throw std::invalid_argument("invalid latent ring update");
  constexpr uint64_t row = LATENT_ATTENTION_DIM * sizeof(uint16_t);
  requireBytes(ringIn, ring * row, "latent ring");
  requireBytes(ringOut, ring * row, "latent ring");
  requireBytes(step, rows * row, "latent ring step");
  const bool counted = static_cast<bool>(retained);
  graph.add("latent_ring_update",
            {std::move(ringIn), step, std::move(ringOut), counted ? std::move(retained) : step},
            LatentRingParams{committed, rows, ring, counted, lane}, {ring, 1, 1}, {LATENT_ATTENTION_DIM / 4, 1, 1});
}

void LatentAttention::addOpenCommit(metal::CommandGraph &graph, metal::MetalBuffer kv, metal::MetalBuffer gate,
                                    metal::MetalBuffer open, metal::MetalBuffer retained, uint32_t committed,
                                    uint32_t width, uint32_t lane) {
  if (!width) throw std::invalid_argument("invalid latent open group");
  requireBytes(open, uint64_t{2} * width * sizeof(float), "latent open group");
  graph.add("latent_open_commit", {std::move(kv), std::move(gate), std::move(open), std::move(retained)},
            LatentOpenParams{committed, width, lane}, {(width + 63) / 64, 1, 1}, {64, 1, 1});
}

void LatentAttention::addLaneRows(metal::CommandGraph &graph, metal::MetalBuffer from, metal::MetalBuffer to,
                                  const LaneRows &layout, std::span<const uint32_t> committed, uint32_t stride,
                                  uint32_t words, bool gather) {
  const auto lanes = static_cast<uint32_t>(committed.size());
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !stride || stride > SPLASH_TARGET_VERIFY_ROWS || !words ||
      (gather && layout.groupStride < stride + 1))
    throw std::invalid_argument("invalid latent lane rows");
  const uint64_t rows = uint64_t{lanes} * stride, rowBytes = uint64_t{words} * sizeof(uint32_t);
  requireBytes(layout.packed, lanes * sizeof(SplashLaneRows), "latent lane rows layout");
  requireBytes(gather ? to : from, rows * rowBytes, "latent lane rows");
  LatentLaneRowsParams params{lanes, stride, words, gather ? 1u : 0u, layout.groupStride, {}};
  std::copy(committed.begin(), committed.end(), params.committed);
  std::vector<metal::MetalBuffer> bindings{std::move(from), std::move(to), layout.packed};
  if (gather) {
    requireBytes(layout.counts, lanes * sizeof(uint32_t), "latent lane row counts");
    requireBytes(layout.strided, lanes * sizeof(SplashLaneRows), "latent lane rows layout");
    requireBytes(layout.positions, rows * sizeof(uint32_t), "latent lane row positions");
    requireBytes(layout.groups, uint64_t{lanes} * 2 * layout.groupStride * sizeof(uint32_t),
                 "latent lane group positions");
    bindings.insert(bindings.end(), {layout.counts, layout.strided, layout.positions, layout.groups});
  } else {
    // A scatter writes the rows alone: the layout stands for the rest, unread.
    bindings.insert(bindings.end(), 4, layout.packed);
  }
  graph.add("latent_lane_rows", std::move(bindings), params,
            {static_cast<uint32_t>((words + 63) / 64), static_cast<uint32_t>(rows), 1}, {64, 1, 1});
}

} // namespace splash::ops
