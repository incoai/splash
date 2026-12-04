#include "ops/ManifoldHyperConnection.hpp"

#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = MHC_THREADS;

void requireShape(ManifoldHyperShape shape, uint32_t rows) {
  if (!rows || !shape.hidden || shape.hidden > MHC_MAX_HIDDEN || !shape.iterations)
    throw std::invalid_argument("invalid manifold hyper-connection shape");
}

void requireStreams(const metal::MetalBuffer &streams, ManifoldHyperShape shape, uint32_t rows) {
  requireBytes(streams, uint64_t{rows} * shape.width() * sizeof(float), "manifold hyper-connection streams");
}

void requireMixes(const metal::MetalBuffer &mixes, uint32_t rows) {
  requireBytes(mixes, uint64_t{rows} * MHC_MIXES * sizeof(float), "manifold hyper-connection mixes");
}

ManifoldHyperParams params(ManifoldHyperShape shape, uint32_t rows) {
  return {rows, shape.hidden, shape.iterations, shape.hcEpsilon, shape.normEpsilon};
}

} // namespace

// 功能：将输入嵌入复制初始化为 4 路流形状态；当 hidden 为 4 的倍数时启用 float4 向量核。
// 参数：graph 计算图；embedding 嵌入缓冲；streams 目标流形状态；shape 形状参数；rows 行数。
// 返回值：无。
void ManifoldHyperConnection::addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding,
                                      metal::MetalBuffer streams, ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireBytes(embedding, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection embedding");
  requireStreams(streams, shape, rows);
  if (shape.hidden % 4 == 0) {
    const uint32_t hidden4 = shape.hidden / 4;
    graph.add("mhc_init_vec4", {std::move(embedding), std::move(streams)}, params(shape, rows),
              {rows, (hidden4 + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
    return;
  }
  graph.add("mhc_init", {std::move(embedding), std::move(streams)}, params(shape, rows),
            {rows, (shape.hidden + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
}

void ManifoldHyperConnection::addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                            metal::MetalBuffer out, uint32_t stride, uint32_t offset,
                                            ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  if (uint64_t{offset} + shape.hidden > stride) throw std::invalid_argument("invalid manifold hyper-connection mean");
  requireStreams(streams, shape, rows);
  requireBytes(out, (uint64_t{rows - 1} * stride + offset + shape.hidden) * sizeof(uint16_t),
               "manifold hyper-connection mean");
  graph.add("mhc_stream_mean", {std::move(streams), std::move(out)}, MhcMeanParams{rows, shape.hidden, stride, offset},
            {rows, (shape.hidden + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
}

uint64_t ManifoldHyperConnection::mixScratchBytes(ManifoldHyperShape shape, uint32_t rows) noexcept {
  const uint64_t chunks = (uint64_t{shape.width()} + MHC_MIX_CHUNK - 1) / MHC_MIX_CHUNK;
  return uint64_t{rows} * chunks * MHC_MIX_ROW_PARTIALS * sizeof(float);
}

// 功能：计算流形超连接混合权重（两阶段部分和与 Sinkhorn 平衡）。
// 参数：graph 计算图；streams 流形状态；fn/scale/base 混合投影与参数；chunks 部分和暂存；mixes 输出；shape 形状；rows 行数。
// 返回值：无。
void ManifoldHyperConnection::addMix(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer fn,
                                     metal::MetalBuffer scale, metal::MetalBuffer base, metal::MetalBuffer chunks,
                                     metal::MetalBuffer mixes, ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireStreams(streams, shape, rows);
  requireBytes(fn, uint64_t{MHC_MIXES} * shape.width() * sizeof(float), "manifold hyper-connection projection");
  requireBytes(scale, 3 * sizeof(float), "manifold hyper-connection scale");
  requireBytes(base, MHC_MIXES * sizeof(float), "manifold hyper-connection base");
  requireBytes(chunks, mixScratchBytes(shape, rows), "manifold hyper-connection partial sums");
  requireMixes(mixes, rows);
  const uint32_t count = (shape.width() + MHC_MIX_CHUNK - 1) / MHC_MIX_CHUNK;
  graph.add("mhc_mix_partial", {std::move(streams), std::move(fn), chunks}, params(shape, rows),
            {(rows + MHC_MIX_ROWS - 1) / MHC_MIX_ROWS, count, 1}, {kThreads, 1, 1});
  graph.add("mhc_mix_finish", {std::move(chunks), std::move(scale), std::move(base), std::move(mixes)},
            params(shape, rows), {rows, 1, 1}, {32, 1, 1});
}

// 功能：计算流形超连接前混合与 RMSNorm；当 hidden 为 4 的倍数时启用 float4/bfloat4 向量核。
// 参数：graph 计算图；streams 流形状态；mixes 混合权重；norm 归一化权重；output 输出缓冲；shape 形状参数；rows 行数。
// 返回值：无。
void ManifoldHyperConnection::addPreNorm(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                         metal::MetalBuffer mixes, metal::MetalBuffer norm,
                                         metal::MetalBuffer output, ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireStreams(streams, shape, rows);
  requireMixes(mixes, rows);
  requireBytes(norm, uint64_t{shape.hidden} * sizeof(float), "manifold hyper-connection norm");
  requireBytes(output, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection input");
  graph.add(shape.hidden % 4 == 0 ? "mhc_pre_norm_vec4" : "mhc_pre_norm",
            {std::move(streams), std::move(mixes), std::move(norm), std::move(output)}, params(shape, rows),
            {rows, 1, 1}, {kThreads, 1, 1});
}

// 功能：原地更新流形超连接子层后残差；hidden 为 4 的倍数时大批量（rows >= 128）启用单行 256 线程流式向量核，
//      小批量启用 128 线程列切分向量核（均逐比特等价标量核）。
// 参数：graph 计算图；streams 流形状态；branch 子层输出；mixes 混合权重；shape 形状参数；rows 行数。
// 返回值：无。
void ManifoldHyperConnection::addPost(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                      metal::MetalBuffer branch, metal::MetalBuffer mixes, ManifoldHyperShape shape,
                                      uint32_t rows) {
  requireShape(shape, rows);
  requireStreams(streams, shape, rows);
  requireBytes(branch, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection output");
  requireMixes(mixes, rows);
  if (shape.hidden % 4 == 0) {
    if (rows >= 128u) {
      graph.add("mhc_post_vec4_row", {std::move(streams), std::move(branch), std::move(mixes)}, params(shape, rows),
                {rows, 1, 1}, {kThreads, 1, 1});
      return;
    }
    constexpr uint32_t kPostThreads = 128;
    const uint32_t hidden4 = shape.hidden / 4;
    graph.add("mhc_post_vec4", {std::move(streams), std::move(branch), std::move(mixes)}, params(shape, rows),
              {rows, (hidden4 + kPostThreads - 1) / kPostThreads, 1}, {kPostThreads, 1, 1});
    return;
  }
  graph.add("mhc_post", {std::move(streams), std::move(branch), std::move(mixes)}, params(shape, rows),
            {rows, (shape.hidden + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops
