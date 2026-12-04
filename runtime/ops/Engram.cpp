#include "ops/Engram.hpp"

#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {

void Engram::addHash(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer prior,
                     metal::MetalBuffer tokenMap, metal::MetalBuffer multipliers, metal::MetalBuffer primes,
                     metal::MetalBuffer offsets, metal::MetalBuffer rows, const EngramHashParams &params) {
  if (!params.rows || !params.lane_rows || !params.layers || params.layers > ENGRAM_MAX_LAYERS || params.ngram < 2 ||
      params.ngram > ENGRAM_MAX_NGRAM || !params.heads)
    throw std::invalid_argument("invalid Engram hash");
  const uint64_t per = uint64_t{params.ngram - 1} * params.heads;
  const uint32_t lanes = (params.rows + params.lane_rows - 1) / params.lane_rows;
  requireBytes(tokens, uint64_t{params.rows} * sizeof(uint32_t), "Engram hash tokens");
  requireBytes(prior, uint64_t{lanes} * (params.ngram - 1) * sizeof(uint32_t), "Engram hash prior tokens");
  requireBytes(multipliers, uint64_t{params.layers} * params.ngram * sizeof(int64_t), "Engram hash multipliers");
  requireBytes(primes, uint64_t{params.layers} * per * sizeof(int64_t), "Engram hash primes");
  requireBytes(offsets, uint64_t{params.layers} * per * sizeof(int64_t), "Engram hash offsets");
  requireBytes(rows, uint64_t{params.rows} * params.layers * per * sizeof(uint32_t), "Engram hash rows");
  graph.add("engram_hash",
            {std::move(tokens), std::move(prior), std::move(tokenMap), std::move(multipliers), std::move(primes),
             std::move(offsets), std::move(rows)},
            params, {params.rows, params.layers, 1}, {1, 1, 1});
}

// 功能：执行 Engram 门控计算；当 hidden 为 4 的倍数时启用 float4/bfloat4 向量核；传入 visualMask 时屏蔽图像行。
// 参数：graph 计算图；streams 流形状态；kv 键值缓冲；weights 门控权重；hidden 隐维；normEpsilon 归一化平滑项；
//      rows 行数；visualMask 可选视觉行掩码缓冲 [rows]（非零行跳过门控写入）。
// 返回值：无。
void Engram::addGate(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer kv,
                     metal::MetalBuffer weights, uint32_t hidden, float normEpsilon, uint32_t rows,
                     metal::MetalBuffer visualMask) {
  if (!rows || !hidden) throw std::invalid_argument("invalid Engram shape");
  requireBytes(streams, uint64_t{rows} * MHC_STREAMS * hidden * sizeof(float), "Engram streams");
  requireBytes(kv, uint64_t{rows} * (MHC_STREAMS + 1) * hidden * sizeof(uint16_t), "Engram keys and value");
  requireBytes(weights, uint64_t{MHC_STREAMS} * hidden * sizeof(float), "Engram weights");
  const bool vec4 = hidden % 4 == 0;
  if (visualMask) {
    requireBytes(visualMask, rows, "Engram visual mask");
    graph.add(vec4 ? "engram_gate_vec4_masked" : "engram_gate_masked",
              {std::move(streams), std::move(kv), std::move(weights), std::move(visualMask)},
              EngramParams{rows, hidden, normEpsilon, 1e-6f}, {rows, 1, 1}, {ENGRAM_THREADS, 1, 1});
    return;
  }
  // engram.py's floor of |dot| under the square root.
  graph.add(vec4 ? "engram_gate_vec4" : "engram_gate",
            {std::move(streams), std::move(kv), std::move(weights)},
            EngramParams{rows, hidden, normEpsilon, 1e-6f}, {rows, 1, 1}, {ENGRAM_THREADS, 1, 1});
}

// 功能：校验参数并将 ds4 E4M3+E8M0 Engram 查表核函数加入 Metal 计算图。
// 参数：graph 计算图；indices 槽位索引缓冲；table 原始字节暂存表；output bf16 输出缓冲；
//      count 行数；dim 每行元素数（须为 32 的倍数）；rowBytes 每行字节数（须等于 dim + dim / 32）。
// 返回值：无；参数非法时抛出 std::invalid_argument。
void Engram::addGatherE4m3(metal::CommandGraph &graph, metal::MetalBuffer indices, metal::MetalBuffer table,
                           metal::MetalBuffer output, uint32_t count, uint32_t dim, uint32_t rowBytes) {
  if (!count || !dim || (dim % 32u) != 0u || rowBytes != dim + dim / 32u)
    throw std::invalid_argument("invalid Engram E4M3 gather shape");
  requireBytes(indices, uint64_t{count} * sizeof(uint32_t), "Engram E4M3 gather indices");
  requireBytes(output, uint64_t{count} * dim * sizeof(uint16_t), "Engram E4M3 gather output");
  const uint32_t dim4 = dim / 4u;
  const uint32_t threadsX = std::min<uint32_t>(dim4, 64u);
  const uint32_t groupsX = (dim4 + threadsX - 1u) / threadsX;
  graph.add("engram_gather_e4m3_e8m0_vec4", {std::move(indices), std::move(table), std::move(output)},
            EngramGatherE4m3Params{count, dim, rowBytes, 0u}, {groupsX, count, 1}, {threadsX, 1, 1});
}

} // namespace splash::ops
