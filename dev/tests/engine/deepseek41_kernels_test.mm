// DeepSeek-V4.1's kernels (kernels/shared/manifold_hyper_connection.metal,
// latent_attention.metal, latent_rotation.metal, latent_index.metal, the
// sqrt-softplus router of kernels/shared/moe.metal) through
// ops::ManifoldHyperConnection, ops::LatentAttention, ops::LatentRotation,
// ops::LatentIndex and ops::MoE, against CPU references of the computation
// as dev/tools/deepseek41_reference.py carries it out:
// - the manifold-constrained hyper-connections at the model's shape, four
//   streams of 5120 values: a mix's pre and post weights and its comb matrix
//   after 20 Sinkhorn iterations (hc_mixes), a sublayer's input summed by
//   the pre weights and RMS normalized (hc_pre, then the norm), and the
//   streams after a sublayer (hc_post), for rows a mix's threadgroup weighs
//   alone and together, with the model's norm epsilon of 1e-20;
// - the MoE router at the model's 384 experts, top 6: each row's experts by
//   sqrt(softplus(score)) plus the selection bias, the lower id among equal
//   scores, weighted by their unbiased weights over the sum of theirs, times
//   1.5, and the ungated shared expert after them;
// - the latent attention at the model's 64 heads over latents of 512: each
//   row's keys from the window's pool and the compressed one in any order,
//   one to 640 of them, each head's softmax beside its sink;
// - the latent rotations of the window's latents, the compressed latents, the
//   indexer's keys and queries, the queries and the attention's output: the
//   RMS norm of epsilon 1e-20, the interleaved rotation of the last 32 pairs
//   by YaRN's frequencies (and back) to past a million positions, and the FP8
//   and FP4 grids of its fp8_round and fp4_round, and the query
//   latent's norm alone, in fp32 with the
//   reference's separate roundings: a few values may round the other way by
//   one step of their grid;
// - the compressor's groups of two rows weighted by the softmax of their gate
//   scores, and the indexer's score of every group a row reaches at
//   compression ratios 2 and 1, the groups it does not reach -inf;
// - the selection of each row's top groups (512 of up to 20,000 scores, many
//   of them equal, the lower group among equal scores, ascending, fewer where
//   fewer are above -inf) and the candidate blocks: each block's highest
//   score, the last reached block forced, the top blocks, and a later layer's
//   scores kept to them, also at the model's shape past 65,536 groups in the
//   block scratch of a piece of the indexer's rows;
// - DSpark's Markov step (kernels/decode/dspark.metal): each lane's token,
//   the argmax of its logits plus its Markov bias, the lower id among ties,
//   and its confidence; and its trees, each lane's chain of its proposals or
//   of a host chain, with their estimates;
// - a decode step's rows between its packed layout and DeepSeek-V4.1's lanes
//   (latent_lane_rows), with their positions and groups' positions;
// - the Engram: the host's hash of each token's table rows against the
//   reference's engram_hashes (products past int64 that wrap, negative ones
//   that Python's modulo takes), and the gate of the projected value into
//   each stream;
// - a sequence's pages and state (model/DeepSeek41Target.hpp): a KV source's
//   groups stored at the places of the positions that complete them, and
//   nothing elsewhere; the indexer's scores and the attention through the
//   page table bitwise those of pools of the same keys; a step's key lists
//   of its ring and its own latents; the ring after a step's rows, all of a
//   prefill's or a decode lane's retained ones, a chain's row mask; and a
//   paired source's open group after a decode step, where its retained rows
//   leave one.
// With `bench`, it times the kernels at the model's shapes instead: a decode
// row and a prefill chunk of 256 rows, the indexer and the selection at
// contexts of 8K to 128K tokens.
#include "HostKvExtents.hpp"

#include "../../../runtime/metal/CommandGraph.hpp"
#include "../../../runtime/metal/MetalBackend.hpp"
#include "../../../runtime/model/EngramHash.hpp"
#include "../../../runtime/ops/DSparkMarkov.hpp"
#include "../../../runtime/ops/Engram.hpp"
#include "../../../runtime/ops/LatentAttention.hpp"
#include "../../../runtime/ops/LatentIndex.hpp"
#include "../../../runtime/ops/LatentRotation.hpp"
#include "../../../runtime/ops/Linear.hpp"
#include "../../../runtime/ops/ManifoldHyperConnection.hpp"
#include "../../../runtime/ops/MoE.hpp"
#include "../../../runtime/ops/RowCopy.hpp"
#include "../../../runtime/ops/Weights.hpp"
#include "metal/abi/DSpark.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/LatentAttention.h"
#include "metal/abi/LatentIndex.h"
#include "metal/abi/LatentRotation.h"
#include "metal/abi/ManifoldHyperConnection.h"
#include "metal/abi/Sampling.h"
#include "metal/abi/VerifyTree.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
namespace kv = splash::kv;
namespace ops = splash::ops;
namespace test = splash::test;

int failures = 0;
void check(bool ok, const std::string &what) {
  std::cout << what << (ok ? " ok" : " FAIL") << '\n';
  if (!ok) ++failures;
}

uint16_t bf16(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  bits += 0x7FFF + ((bits >> 16) & 1);
  return uint16_t(bits >> 16);
}
float f32(uint16_t v) {
  const uint32_t bits = uint32_t(v) << 16;
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = backend.allocateBuffer(std::max<uint64_t>(values.size() * sizeof(T), 16), BufferStorage::Shared,
                                              "deepseek41-test");
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}
template <class T> std::vector<T> download(const MetalBuffer &buffer, size_t count) {
  std::vector<T> out(count);
  std::memcpy(out.data(), buffer.contents(), count * sizeof(T));
  return out;
}
std::vector<float> randoms(std::mt19937 &rng, size_t n, float scale) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (float &x : v) x = d(rng);
  return v;
}
MetalBuffer scratch(MetalBackend &backend, uint64_t bytes) {
  return backend.allocateBuffer(bytes, BufferStorage::Shared, "deepseek41-test");
}
void run(MetalBackend &backend, CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}
std::string scientific(double value) {
  std::ostringstream out;
  out << std::scientific << std::setprecision(1) << value;
  return out.str();
}
// |got - want| within a bf16 step of want plus a small absolute floor.
bool closeBf16(double got, double want, double floor = 1e-3) {
  return std::fabs(got - want) <= std::fabs(want) * (1.0 / 128) + floor;
}

// DeepSeek-V4.1-Flash's residual: four streams of 5120 values, mixes balanced
// by 20 Sinkhorn iterations, hc_eps 1e-6 and RMS norms of epsilon 1e-20.
constexpr uint32_t kHidden = 5120, kStreams = MHC_STREAMS, kMixes = MHC_MIXES, kWidth = kStreams * kHidden;
constexpr ops::ManifoldHyperShape kShape{kHidden, 20, 1e-6f, 1e-20f};

// A row's mix weights as hc_mixes computes them, in fp64: pre, post and the
// comb matrix (row i, column j at 2 * streams + i * streams + j).
std::array<double, kMixes> mixReference(const float *row, const std::vector<float> &fn,
                                        const std::vector<float> &scale, const std::vector<float> &base) {
  double squares = 0.0;
  std::array<double, kMixes> m{};
  for (uint32_t c = 0; c < kWidth; ++c) {
    squares += double(row[c]) * row[c];
    for (uint32_t k = 0; k < kMixes; ++k) m[k] += double(row[c]) * fn[size_t(k) * kWidth + c];
  }
  const double inverse = 1.0 / std::sqrt(squares / kWidth + kShape.normEpsilon);
  for (double &v : m) v *= inverse;
  const double eps = kShape.hcEpsilon;
  std::array<double, kMixes> out{};
  for (uint32_t s = 0; s < kStreams; ++s) {
    out[s] = sigmoid(m[s] * scale[0] + base[s]) + eps;
    out[kStreams + s] = 2.0 * sigmoid(m[kStreams + s] * scale[1] + base[kStreams + s]);
  }
  double comb[kStreams][kStreams];
  for (uint32_t i = 0; i < kStreams; ++i) {
    double peak = -INFINITY, sum = 0.0;
    for (uint32_t j = 0; j < kStreams; ++j) {
      const uint32_t k = 2 * kStreams + i * kStreams + j;
      comb[i][j] = m[k] * scale[2] + base[k];
      peak = std::max(peak, comb[i][j]);
    }
    for (uint32_t j = 0; j < kStreams; ++j) sum += comb[i][j] = std::exp(comb[i][j] - peak);
    for (uint32_t j = 0; j < kStreams; ++j) comb[i][j] = comb[i][j] / sum + eps;
  }
  const auto columns = [&] {
    for (uint32_t j = 0; j < kStreams; ++j) {
      double sum = 0.0;
      for (uint32_t i = 0; i < kStreams; ++i) sum += comb[i][j];
      for (uint32_t i = 0; i < kStreams; ++i) comb[i][j] /= sum + eps;
    }
  };
  columns();
  for (uint32_t iteration = 1; iteration < kShape.iterations; ++iteration) {
    for (uint32_t i = 0; i < kStreams; ++i) {
      double sum = 0.0;
      for (uint32_t j = 0; j < kStreams; ++j) sum += comb[i][j];
      for (uint32_t j = 0; j < kStreams; ++j) comb[i][j] /= sum + eps;
    }
    columns();
  }
  for (uint32_t i = 0; i < kStreams; ++i)
    for (uint32_t j = 0; j < kStreams; ++j) out[2 * kStreams + i * kStreams + j] = comb[i][j];
  return out;
}

void manifoldHyperTest(MetalBackend &backend, uint32_t rows) {
  std::mt19937 rng(41 + rows);
  // Each stream of its own magnitude: the norm is over all of them.
  std::vector<float> streams(size_t(rows) * kWidth);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t s = 0; s < kStreams; ++s) {
      const std::vector<float> values = randoms(rng, kHidden, 0.5f * float(1u << s));
      std::copy(values.begin(), values.end(), streams.begin() + size_t(r) * kWidth + size_t(s) * kHidden);
    }
  const std::vector<float> fn = randoms(rng, size_t(kMixes) * kWidth, 1.0f / std::sqrt(float(kWidth)));
  const std::vector<float> scale{0.8f, 1.3f, 0.6f};
  const std::vector<float> base = randoms(rng, kMixes, 0.5f);
  const std::vector<float> norm = randoms(rng, kHidden, 1.0f);
  std::vector<uint16_t> branch(size_t(rows) * kHidden);
  for (uint16_t &v : branch) v = bf16(std::normal_distribution<float>(0.0f, 2.0f)(rng));

  MetalBuffer streamBuffer = upload(backend, streams), fnBuffer = upload(backend, fn),
              scaleBuffer = upload(backend, scale), baseBuffer = upload(backend, base),
              normBuffer = upload(backend, norm), branchBuffer = upload(backend, branch);
  MetalBuffer mixes = scratch(backend, uint64_t{rows} * kMixes * sizeof(float));
  MetalBuffer chunks = scratch(backend, ops::ManifoldHyperConnection::mixScratchBytes(kShape, rows));
  MetalBuffer input = scratch(backend, uint64_t{rows} * kHidden * sizeof(uint16_t));
  CommandGraph graph;
  ops::ManifoldHyperConnection::addMix(graph, streamBuffer, fnBuffer, scaleBuffer, baseBuffer, chunks, mixes, kShape,
                                       rows);
  ops::ManifoldHyperConnection::addPreNorm(graph, streamBuffer, mixes, normBuffer, input, kShape, rows);
  ops::ManifoldHyperConnection::addPost(graph, streamBuffer, branchBuffer, mixes, kShape, rows);
  run(backend, graph);

  const std::vector<float> gotMixes = download<float>(mixes, size_t(rows) * kMixes);
  const std::vector<uint16_t> gotInput = download<uint16_t>(input, size_t(rows) * kHidden);
  const std::vector<float> gotStreams = download<float>(streamBuffer, size_t(rows) * kWidth);
  double mixError = 0.0, inputMisses = 0.0, streamError = 0.0;
  bool balanced = true;
  for (uint32_t r = 0; r < rows; ++r) {
    const float *row = streams.data() + size_t(r) * kWidth;
    const std::array<double, kMixes> want = mixReference(row, fn, scale, base);
    const float *got = gotMixes.data() + size_t(r) * kMixes;
    for (uint32_t k = 0; k < kMixes; ++k) mixError = std::max(mixError, std::fabs(got[k] - want[k]));
    // Sinkhorn leaves each column of the comb matrix summing to 1, less eps.
    for (uint32_t j = 0; j < kStreams; ++j) {
      double sum = 0.0;
      for (uint32_t i = 0; i < kStreams; ++i) sum += got[2 * kStreams + i * kStreams + j];
      balanced = balanced && std::fabs(sum - 1.0) < 1e-4;
    }
    // The input and the streams after, from the mix the GPU wrote.
    double squares = 0.0;
    std::vector<double> x(kHidden);
    for (uint32_t d = 0; d < kHidden; ++d) {
      for (uint32_t s = 0; s < kStreams; ++s) x[d] += double(got[s]) * row[s * kHidden + d];
      squares += x[d] * x[d];
    }
    const double inverse = 1.0 / std::sqrt(squares / kHidden + kShape.normEpsilon);
    for (uint32_t d = 0; d < kHidden; ++d)
      if (!closeBf16(f32(gotInput[size_t(r) * kHidden + d]), x[d] * inverse * norm[d])) ++inputMisses;
    for (uint32_t j = 0; j < kStreams; ++j)
      for (uint32_t d = 0; d < kHidden; ++d) {
        double v = double(got[kStreams + j]) * f32(branch[size_t(r) * kHidden + d]), magnitude = std::fabs(v);
        for (uint32_t i = 0; i < kStreams; ++i) {
          const double term = double(got[2 * kStreams + i * kStreams + j]) * row[i * kHidden + d];
          v += term;
          magnitude += std::fabs(term);
        }
        const double error = std::fabs(gotStreams[size_t(r) * kWidth + j * kHidden + d] - v) / (magnitude + 1e-30);
        streamError = std::max(streamError, error);
      }
  }
  const std::string at = "manifold hyper-connection, " + std::to_string(rows) + " rows: ";
  check(mixError < 2e-5, at + "pre, post and Sinkhorn comb within 2e-5 of fp64 (" + scientific(mixError) + ")");
  check(balanced, at + "every comb column sums to 1");
  check(inputMisses == 0, at + "pre sum, RMS norm and weights within a bf16 step");
  check(streamError < 1e-6,
        at + "streams after the sublayer within 1e-6 of their terms (" + scientific(streamError) + ")");
}

// DeepSeek-V4.1-Flash's router: 384 experts, the top 6 by sqrt(softplus)
// plus the selection bias, weights scaled by 1.5, and one ungated shared
// expert slice; a narrower input than the model's 5120 keeps the router's
// float projection short.
constexpr ops::MoeShape kRouterShape{.hiddenSize = 512,
                                     .experts = 384,
                                     .expertsPerToken = 6,
                                     .expertIntermediateSize = 2304,
                                     .router = ops::MoeRouter::SqrtSoftplusNormalized,
                                     .routeScale = 1.5f,
                                     .sharedSlices = 1,
                                     .sharedGate = false};

double softplus(double x) { return std::max(x, 0.0) + std::log1p(std::exp(-std::fabs(x))); }

void routerTest(MetalBackend &backend, uint32_t rows) {
  const ops::MoeShape shape = kRouterShape;
  check(shape.valid(), "router shape compiles");
  const uint32_t hidden = shape.hiddenSize, experts = shape.experts, topK = shape.expertsPerToken;
  const uint32_t routes = shape.routesPerToken();
  std::mt19937 rng(7 + rows);
  std::vector<uint16_t> input(size_t(rows) * hidden);
  for (uint16_t &v : input) v = bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng));
  const std::vector<float> router = randoms(rng, size_t(experts) * hidden, 0.05f);
  const std::vector<float> bias = randoms(rng, experts, 0.2f);
  MetalBuffer inputBuffer = upload(backend, input), routerBuffer = upload(backend, router),
              biasBuffer = upload(backend, bias);
  MetalBuffer scores = scratch(backend, uint64_t{rows} * shape.routerWidth() * sizeof(float));
  MetalBuffer selected = scratch(backend, uint64_t{rows} * routes * sizeof(uint32_t));
  MetalBuffer weights = scratch(backend, uint64_t{rows} * routes * sizeof(float));
  CommandGraph graph;
  ops::MoE::addRoutes(graph, inputBuffer, ops::QuantizedSegment::floats(experts, hidden, routerBuffer), {}, biasBuffer,
                      scores, selected, weights, rows, shape, ops::FloatTile::Simdgroup);
  run(backend, graph);
  const std::vector<uint32_t> gotSelected = download<uint32_t>(selected, size_t(rows) * routes);
  const std::vector<float> gotWeights = download<float>(weights, size_t(rows) * routes);
  uint32_t mismatches = 0, nearTies = 0;
  double weightError = 0.0;
  for (uint32_t r = 0; r < rows; ++r) {
    std::vector<double> weight(experts), key(experts);
    for (uint32_t e = 0; e < experts; ++e) {
      double score = 0.0;
      for (uint32_t d = 0; d < hidden; ++d)
        score += double(f32(input[size_t(r) * hidden + d])) * router[size_t(e) * hidden + d];
      weight[e] = std::sqrt(softplus(score));
      key[e] = weight[e] + bias[e];
    }
    std::vector<uint32_t> order(experts);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return key[a] > key[b]; });
    // fp32 scores may order a near tie at the cut otherwise.
    if (key[order[topK - 1]] - key[order[topK]] < 1e-5) {
      ++nearTies;
      continue;
    }
    double sum = 0.0;
    for (uint32_t k = 0; k < topK; ++k) sum += weight[order[k]];
    const uint32_t *got = gotSelected.data() + size_t(r) * routes;
    const float *gotWeight = gotWeights.data() + size_t(r) * routes;
    for (uint32_t k = 0; k < topK; ++k) {
      mismatches += got[k] != order[k];
      const double want = weight[order[k]] / (sum + 1e-20) * shape.routeScale;
      weightError = std::max(weightError, std::fabs(gotWeight[k] - want) / want);
    }
    mismatches += got[topK] != experts || gotWeight[topK] != 1.0f;
  }
  const std::string at = "sqrt-softplus router, " + std::to_string(rows) + " rows: ";
  check(mismatches == 0, at + "the top 6 by biased weight, in order, then the shared expert (" +
                             std::to_string(nearTies) + " near ties skipped)");
  check(weightError < 1e-5, at + "normalized weights times 1.5 within 1e-5 (" + scientific(weightError) + ")");
}

// DeepSeek-V4.1-Flash's attention: 64 heads over latents of 512 values, a
// window of 128 latents and up to 512 compressed ones per row.
constexpr uint32_t kHeads = 64, kLatent = LATENT_ATTENTION_DIM, kWindow = 128, kSelected = 512;
constexpr uint32_t kKeyStride = kWindow + kSelected, kCompressedPool = 2000;

// 功能：测试隐注意力核在不同键数下的输出精度（支持同时校验 sgmatrix 路径与 Metal 4 NAX 大瓦片路径）。
// 参数：backend Metal 后端；keyCounts 每行键数列表；neuralAccelerator 是否启用 Metal 4 NAX 大瓦片路径。
// 返回值：无（误差超限记入全局 failures）。
void latentAttentionTest(MetalBackend &backend, const std::vector<uint32_t> &keyCounts,
                         bool neuralAccelerator = false) {
  const uint32_t rows = uint32_t(keyCounts.size());
  std::mt19937 rng(17 + rows);
  const auto bf16Randoms = [&](size_t n, float scale) {
    std::vector<uint16_t> out(n);
    for (uint16_t &v : out) v = bf16(std::normal_distribution<float>(0.0f, scale)(rng));
    return out;
  };
  // Heads of four magnitudes: flat softmaxes and peaked ones.
  std::vector<uint16_t> q(size_t(rows) * kHeads * kLatent);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t h = 0; h < kHeads; ++h)
      for (uint32_t d = 0; d < kLatent; ++d)
        q[(size_t(r) * kHeads + h) * kLatent + d] =
            bf16(std::normal_distribution<float>(0.0f, 0.5f * float(1u << (h % 4)))(rng));
  const std::vector<uint16_t> window = bf16Randoms(size_t(kWindow) * kLatent, 1.0f),
                              compressed = bf16Randoms(size_t(kCompressedPool) * kLatent, 1.0f);
  const std::vector<float> sinks = randoms(rng, kHeads, 2.0f);
  // Each row's keys: window latents from a ring position on, then distinct
  // compressed ones, shuffled together.
  std::vector<uint32_t> indices(size_t(rows) * kKeyStride, 0xFFFFFFFFu), counts(rows);
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t count = keyCounts[r], windowKeys = std::min(count, kWindow);
    std::vector<uint32_t> keys;
    const uint32_t start = rng() % kWindow;
    for (uint32_t i = 0; i < windowKeys; ++i) keys.push_back(((start + i) % kWindow) | LATENT_ATTENTION_WINDOW_KEY);
    std::vector<uint32_t> pool(kCompressedPool);
    std::iota(pool.begin(), pool.end(), 0u);
    std::shuffle(pool.begin(), pool.end(), rng);
    keys.insert(keys.end(), pool.begin(), pool.begin() + (count - windowKeys));
    std::shuffle(keys.begin(), keys.end(), rng);
    std::copy(keys.begin(), keys.end(), indices.begin() + size_t(r) * kKeyStride);
    counts[r] = count;
  }
  const float scale = 1.0f / std::sqrt(float(kLatent));
  MetalBuffer qBuffer = upload(backend, q), windowBuffer = upload(backend, window),
              compressedBuffer = upload(backend, compressed), indexBuffer = upload(backend, indices),
              countBuffer = upload(backend, counts), sinkBuffer = upload(backend, sinks);
  MetalBuffer scores = scratch(backend, uint64_t{rows} * kHeads * kKeyStride * sizeof(float));
  MetalBuffer out = scratch(backend, uint64_t{rows} * kHeads * kLatent * sizeof(float));
  const uint64_t partBytes = ops::LatentAttention::partBytes(kHeads, rows);
  MetalBuffer parts = partBytes ? scratch(backend, partBytes) : MetalBuffer{};
  CommandGraph graph;
  ops::LatentAttention::add(graph, qBuffer, windowBuffer, compressedBuffer, indexBuffer, countBuffer, sinkBuffer,
                            scores, parts, out, kHeads, kKeyStride, scale, rows, neuralAccelerator);
  run(backend, graph);
  const std::vector<float> got = download<float>(out, size_t(rows) * kHeads * kLatent);
  double worst = 0.0;
  for (uint32_t r = 0; r < rows; ++r) {
    std::vector<const uint16_t *> keys;
    for (uint32_t k = 0; k < counts[r]; ++k) {
      const uint32_t index = indices[size_t(r) * kKeyStride + k];
      keys.push_back(index & LATENT_ATTENTION_WINDOW_KEY
                         ? window.data() + size_t(index & ~LATENT_ATTENTION_WINDOW_KEY) * kLatent
                         : compressed.data() + size_t(index) * kLatent);
    }
    for (uint32_t h = 0; h < kHeads; ++h) {
      const uint16_t *head = q.data() + (size_t(r) * kHeads + h) * kLatent;
      std::vector<double> s(keys.size());
      double peak = sinks[h];
      for (size_t k = 0; k < keys.size(); ++k) {
        for (uint32_t d = 0; d < kLatent; ++d) s[k] += double(f32(head[d])) * f32(keys[k][d]);
        s[k] *= scale;
        peak = std::max(peak, s[k]);
      }
      double sum = std::exp(sinks[h] - peak);
      for (double &v : s) sum += v = std::exp(v - peak);
      for (uint32_t d = 0; d < kLatent; ++d) {
        double want = 0.0, magnitude = 0.0;
        for (size_t k = 0; k < keys.size(); ++k) {
          want += s[k] / sum * f32(keys[k][d]);
          magnitude += s[k] / sum * std::fabs(f32(keys[k][d]));
        }
        const double error = std::fabs(got[(size_t(r) * kHeads + h) * kLatent + d] - want) / (magnitude + 1e-30);
        worst = std::max(worst, error);
      }
    }
  }
  std::string shape;
  for (uint32_t count : keyCounts) shape += (shape.empty() ? "" : ", ") + std::to_string(count);
  const double limit = (neuralAccelerator && ops::LatentAttention::valuesFp16Enabled()) ? 6e-4 : 1e-4;
  check(worst < limit, "latent attention, keys per row " + shape + ": each head within " + scientific(limit) +
                           " of fp64 (" + scientific(worst) + ")");
}

// 功能：校验多道合并 Metal 4 NAX 隐注意力（含非零偏移 ring 视图与零键填充行）与逐道串行调用的逐比特一致性。
// 参数：backend Metal 后端。
// 返回值：无（若存在差异记入全局 failures）。
void batchedLatentAttentionTest(MetalBackend &backend) {
  if (backend.capabilities().appleGpuFamily < 10) return;
  constexpr uint32_t kLanes = 8, kLaneRows = 8, kRows = kLanes * kLaneRows;
  std::mt19937 rng(20261204);
  const auto bf16Vec = [&](size_t n, float scale) {
    std::vector<uint16_t> out(n);
    for (uint16_t &v : out) v = bf16(std::normal_distribution<float>(0.0f, scale)(rng));
    return out;
  };
  const std::vector<uint16_t> q = bf16Vec(size_t(kRows) * kHeads * kLatent, 0.5f);
  const std::vector<uint16_t> step = bf16Vec(size_t(kRows) * kLatent, 1.0f);
  const std::vector<uint16_t> ringsAll = bf16Vec(size_t(kLanes) * kWindow * kLatent, 1.0f);
  const std::vector<float> sinks = randoms(rng, kHeads, 1.5f);
  std::vector<MetalBuffer> pools;
  std::vector<MetalBuffer> rings;
  MetalBuffer ringsBuf = upload(backend, ringsAll);
  for (uint32_t l = 0; l < kLanes; ++l) {
    rings.push_back(backend.view(ringsBuf, uint64_t{l} * kWindow * kLatent * 2, uint64_t{kWindow} * kLatent * 2));
    pools.push_back(upload(backend, bf16Vec(size_t(kCompressedPool) * kLatent, 1.0f)));
  }
  std::vector<uint32_t> indices(size_t(kRows) * kKeyStride, 0xFFFFFFFFu), counts(kRows, 0);
  for (uint32_t l = 0; l < kLanes; ++l) {
    for (uint32_t r = 0; r < kLaneRows; ++r) {
      const uint32_t row = l * kLaneRows + r;
      const uint32_t count = (r == kLaneRows - 1 && (l & 1)) ? 0u : (r == 0 ? 1u : (l * 73u + r * 57u) % kKeyStride + 1u);
      counts[row] = count;
      for (uint32_t k = 0; k < count; ++k) {
        if (k < kWindow) {
          const uint32_t slot = (k < kWindow - 4) ? k : (kWindow + (k % kLaneRows));
          indices[size_t(row) * kKeyStride + k] = slot | LATENT_ATTENTION_WINDOW_KEY;
        } else {
          indices[size_t(row) * kKeyStride + k] = (l * 197u + k * 3u) % kCompressedPool;
        }
      }
    }
  }
  const float scale = 1.0f / std::sqrt(float(kLatent));
  MetalBuffer qBuf = upload(backend, q), stepBuf = upload(backend, step), idxBuf = upload(backend, indices),
              cntBuf = upload(backend, counts), sinkBuf = upload(backend, sinks);
  MetalBuffer scoresSerial = scratch(backend, uint64_t{kRows} * kHeads * kKeyStride * 4),
              scoresBatch = scratch(backend, uint64_t{kRows} * kHeads * kKeyStride * 4);
  MetalBuffer outSerial = scratch(backend, uint64_t{kRows} * kHeads * kLatent * 4),
              outBatch = scratch(backend, uint64_t{kRows} * kHeads * kLatent * 4);
  MetalBuffer parts = scratch(backend, ops::LatentAttention::partBytes(kHeads, kLaneRows));
  for (int fp16Mode : {0, 1}) {
    setenv("SPLASH_DS41_LATENT_VALUES_FP16", fp16Mode ? "1" : "0", 1);
    // 串行 8 行走 Split-K 而合并 64 行不切分，先关闭 Split-K 校验串行与合并零比特差，再单独校验 Split-K 精度。
    setenv("SPLASH_DS41_LATENT_VALUE_SPLIT", "0", 1);
    CommandGraph gSerial;
    for (uint32_t l = 0; l < kLanes; ++l) {
      const uint64_t rowOff = uint64_t{l} * kLaneRows;
      ops::LatentAttention::add(
          gSerial, backend.view(qBuf, rowOff * kHeads * kLatent * 2, uint64_t{kLaneRows} * kHeads * kLatent * 2),
          {backend.view(stepBuf, rowOff * kLatent * 2, uint64_t{kLaneRows} * kLatent * 2), rings[l], kWindow},
          {pools[l], {}, {}},
          backend.view(idxBuf, rowOff * kKeyStride * 4, uint64_t{kLaneRows} * kKeyStride * 4),
          backend.view(cntBuf, rowOff * 4, uint64_t{kLaneRows} * 4), sinkBuf,
          backend.view(scoresSerial, rowOff * kHeads * kKeyStride * 4, uint64_t{kLaneRows} * kHeads * kKeyStride * 4),
          parts, backend.view(outSerial, rowOff * kHeads * kLatent * 4, uint64_t{kLaneRows} * kHeads * kLatent * 4),
          kHeads, kKeyStride, scale, kLaneRows, true);
    }
    run(backend, gSerial);
    CommandGraph gBatch;
    ops::LatentAttention::addBatched(
        gBatch, qBuf,
        {.step = stepBuf,
         .rings = rings,
         .compressed = pools,
         .ringSlots = kWindow,
         .laneRows = kLaneRows,
         .paged = false,
         .kv = {}},
        idxBuf, cntBuf, sinkBuf, scoresBatch, outBatch, kHeads, kKeyStride, scale);
    run(backend, gBatch);
    const std::vector<float> a = download<float>(outSerial, size_t(kRows) * kHeads * kLatent);
    const std::vector<float> b = download<float>(outBatch, size_t(kRows) * kHeads * kLatent);
    uint64_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i)
      if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++diffs;
    check(diffs == 0, std::string("batched 8-lane NAX latent attention (fp16=") + (fp16Mode ? "1" : "0") +
                          "): bit-exact against 8 serial calls (" + std::to_string(diffs) + " diffs)");
    // 开启 Split-K 验证低行（8 行）串行切分与未切分结果误差 < 1e-5。
    setenv("SPLASH_DS41_LATENT_VALUE_SPLIT", "1", 1);
    CommandGraph gSplit;
    for (uint32_t l = 0; l < kLanes; ++l) {
      const uint64_t rowOff = uint64_t{l} * kLaneRows;
      ops::LatentAttention::add(
          gSplit, backend.view(qBuf, rowOff * kHeads * kLatent * 2, uint64_t{kLaneRows} * kHeads * kLatent * 2),
          {backend.view(stepBuf, rowOff * kLatent * 2, uint64_t{kLaneRows} * kLatent * 2), rings[l], kWindow},
          {pools[l], {}, {}},
          backend.view(idxBuf, rowOff * kKeyStride * 4, uint64_t{kLaneRows} * kKeyStride * 4),
          backend.view(cntBuf, rowOff * 4, uint64_t{kLaneRows} * 4), sinkBuf,
          backend.view(scoresSerial, rowOff * kHeads * kKeyStride * 4, uint64_t{kLaneRows} * kHeads * kKeyStride * 4),
          parts, backend.view(outSerial, rowOff * kHeads * kLatent * 4, uint64_t{kLaneRows} * kHeads * kLatent * 4),
          kHeads, kKeyStride, scale, kLaneRows, true);
    }
    run(backend, gSplit);
    const std::vector<float> c = download<float>(outSerial, size_t(kRows) * kHeads * kLatent);
    double maxSplitErr = 0.0;
    for (size_t i = 0; i < c.size(); ++i) maxSplitErr = std::max(maxSplitErr, std::fabs(double(c[i]) - double(b[i])));
    check(maxSplitErr < 1e-5, std::string("split-K NAX latent attention (fp16=") + (fp16Mode ? "1" : "0") +
                                  "): within 1e-5 of unsplit (" + scientific(maxSplitErr) + ")");
  }
  unsetenv("SPLASH_DS41_LATENT_VALUE_SPLIT");
  unsetenv("SPLASH_DS41_LATENT_VALUES_FP16");
}

// DeepSeek-V4.1-Flash's rotary frequencies of 32 pairs: those of theta 10000
// on the layers without compression, of theta 160000 with YaRN (factor 16
// over 65536 positions, beta 32 and 1) on the others, in fp32.
std::vector<float> ropeFrequencies(bool compressed) {
  constexpr uint32_t dim = 64;
  const float base = compressed ? 160000.0f : 10000.0f;
  std::vector<float> freqs(dim / 2);
  for (uint32_t i = 0; i < dim / 2; ++i) freqs[i] = 1.0f / std::pow(base, float(2 * i) / float(dim));
  if (!compressed) return freqs;
  const double original = 65536, factor = 16;
  const auto corrected = [&](double rotations) {
    return dim * std::log(original / (rotations * 2 * M_PI)) / (2 * std::log(double(base)));
  };
  const double low = std::max(std::floor(corrected(32)), 0.0);
  const double high = std::min(std::ceil(corrected(1)), double(dim - 1));
  for (uint32_t i = 0; i < dim / 2; ++i) {
    const float ramp = float(std::clamp((double(i) - low) / std::max(high - low, 1e-3), 0.0, 1.0));
    const float smooth = 1.0f - ramp;
    freqs[i] = freqs[i] / float(factor) * (1.0f - smooth) + freqs[i] * smooth;
  }
  return freqs;
}

// The reference's grids, in fp32 (dev/tools/deepseek41_reference.py).
float ceilPow2(float x) {
  int exponent;
  const float mantissa = std::frexp(x, &exponent);
  return std::ldexp(1.0f, mantissa == 0.5f ? exponent - 1 : exponent);
}
float roundE4m3(float x) {
  int exponent;
  std::frexp(std::max(std::fabs(x), 0.015625f), &exponent);
  const float step = std::ldexp(1.0f, exponent - 4);
  return std::copysign(std::rint(std::fabs(x) / step) * step, x);
}
float roundE2m1(float x) {
  const float magnitude = std::fabs(x);
  const float step = magnitude < 2.0f ? 0.5f : (magnitude < 4.0f ? 1.0f : 2.0f);
  return std::copysign(std::rint(magnitude / step) * step, x);
}

// A vector as the reference's rms_norm, rotate and fp8_round or fp4_round
// leave it, in fp32 with separate roundings.
std::vector<float> rotationReference(std::vector<float> v, const std::vector<float> &norm,
                                     const std::vector<float> &freqs, uint32_t position,
                                     const ops::LatentRotationShape &shape) {
#pragma clang fp contract(off)
  const uint32_t width = shape.width;
  if (shape.normalize) {
    float squares = 0.0f;
    for (float x : v) squares += x * x;
    const float inverse = 1.0f / std::sqrt(squares / float(width) + shape.normEpsilon);
    for (uint32_t i = 0; i < width; ++i) v[i] = v[i] * inverse * norm[i];
  }
  const uint32_t tail = width - 2 * shape.ropePairs;
  for (uint32_t j = 0; j < shape.ropePairs; ++j) {
    const float angle = float(position) * freqs[j];
    const float cosine = std::cos(angle), sine = shape.inverse ? -std::sin(angle) : std::sin(angle);
    const float even = v[tail + 2 * j], odd = v[tail + 2 * j + 1];
    v[tail + 2 * j] = even * cosine - odd * sine;
    v[tail + 2 * j + 1] = even * sine + odd * cosine;
  }
  if (shape.rounding == ops::LatentRounding::None) return v;
  const uint32_t block = shape.rounding == ops::LatentRounding::Fp4E4m3Scale ? 16 : 32;
  for (uint32_t at = 0; at < width; at += block) {
    float amax = 0.0f;
    for (uint32_t i = at; i < at + block; ++i) amax = std::max(amax, std::fabs(v[i]));
    if (shape.rounding == ops::LatentRounding::Fp8) {
      const float scale = ceilPow2(std::max(amax, 1e-4f) / 448.0f);
      for (uint32_t i = at; i < at + block; ++i) v[i] = roundE4m3(std::clamp(v[i] / scale, -448.0f, 448.0f)) * scale;
    } else {
      const bool e4m3 = shape.rounding == ops::LatentRounding::Fp4E4m3Scale;
      const float ratio = std::max(amax, e4m3 ? 6.0f * 0x1p-9f : 6.0f * 0x1p-126f) / 6.0f;
      const float scale = e4m3 ? roundE4m3(ratio) : ceilPow2(ratio);
      for (uint32_t i = at; i < at + block; ++i) v[i] = roundE2m1(std::clamp(v[i] / scale, -6.0f, 6.0f)) * scale;
    }
  }
  return v;
}

// The key lists of rows at several positions, some before the window fills
// and some whose window wraps the ring, each with a selection of its own
// length: each row's window slots in position order, then its selected
// groups up to the first LATENT_INDEX_NONE; without a selection the window
// alone.
void keyListTest(MetalBackend &backend) {
  constexpr uint32_t window = 128, ring = 128, stride = 16, keyStride = window + stride;
  const std::vector<uint32_t> positions{0, 5, 127, 128, 300, 1000};
  const uint32_t rows = uint32_t(positions.size());
  std::vector<uint32_t> selected(size_t(rows) * stride, LATENT_INDEX_NONE);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t i = 0; i < (r * 3) % (stride + 1); ++i) selected[size_t(r) * stride + i] = 7 * i + r;
  MetalBuffer positionBuffer = upload(backend, positions), selectedBuffer = upload(backend, selected);
  for (const uint32_t selections : {stride, 0u}) {
    MetalBuffer indices = scratch(backend, uint64_t{rows} * keyStride * 4), counts = scratch(backend, rows * 4);
    CommandGraph graph;
    ops::LatentAttention::addKeys(graph, positionBuffer, selectedBuffer, indices, counts, window, ring, selections,
                                  keyStride, rows);
    run(backend, graph);
    const std::vector<uint32_t> got = download<uint32_t>(indices, size_t(rows) * keyStride),
                                gotCounts = download<uint32_t>(counts, rows);
    bool same = true;
    for (uint32_t r = 0; r < rows; ++r) {
      std::vector<uint32_t> want;
      const uint32_t p = positions[r], keys = std::min(window, p + 1);
      for (uint32_t q = p + 1 - keys; q <= p; ++q) want.push_back((q % ring) | LATENT_ATTENTION_WINDOW_KEY);
      for (uint32_t i = 0; i < selections && selected[size_t(r) * stride + i] != LATENT_INDEX_NONE; ++i)
        want.push_back(selected[size_t(r) * stride + i]);
      same = same && gotCounts[r] == want.size() &&
             std::equal(want.begin(), want.end(), got.begin() + size_t(r) * keyStride);
    }
    check(same, std::string("key lists, ") + (selections ? "window and selection" : "window alone") +
                    ": each row's window slots in order, then its groups");
  }
  // 验证 CED 受限解码重放时的 windowFloor 截断逻辑：不读取早于 floor 的窗口槽位，
  // 且当 position - floor + 1 >= window 时恢复完整 128 槽窗口，同时保留选中压缩组。
  {
    constexpr uint32_t floor = 2048;
    const std::vector<uint32_t> cedPos{2048, 2049, 2100, 2175, 2176, 2300};
    const uint32_t cedRows = uint32_t(cedPos.size());
    std::vector<uint32_t> cedSelected(size_t(cedRows) * stride, LATENT_INDEX_NONE);
    for (uint32_t r = 0; r < cedRows; ++r)
      for (uint32_t i = 0; i < (r * 2 + 1) % (stride + 1); ++i) cedSelected[size_t(r) * stride + i] = 11 * i + r;
    MetalBuffer posBuf = upload(backend, cedPos), selBuf = upload(backend, cedSelected);
    MetalBuffer indices = scratch(backend, uint64_t{cedRows} * keyStride * 4), counts = scratch(backend, cedRows * 4);
    CommandGraph graph;
    ops::LatentAttention::addKeys(graph, posBuf, selBuf, indices, counts,
                                  {window, ring, floor, 1, {}, 0, floor}, stride, keyStride, cedRows);
    run(backend, graph);
    const std::vector<uint32_t> got = download<uint32_t>(indices, size_t(cedRows) * keyStride),
                                gotCounts = download<uint32_t>(counts, cedRows);
    bool same = true;
    for (uint32_t r = 0; r < cedRows; ++r) {
      std::vector<uint32_t> want;
      const uint32_t p = cedPos[r];
      const uint32_t avail = p >= floor ? (p - floor + 1u) : 0u;
      const uint32_t keys = std::min(window, avail);
      for (uint32_t q = p + 1 - keys; q <= p; ++q) {
        // q >= floor == committed，映射到当前步 step 槽位 ring + (q - floor)
        want.push_back((ring + q - floor) | LATENT_ATTENTION_WINDOW_KEY);
      }
      for (uint32_t i = 0; i < stride && cedSelected[size_t(r) * stride + i] != LATENT_INDEX_NONE; ++i)
        want.push_back(cedSelected[size_t(r) * stride + i]);
      same = same && gotCounts[r] == want.size() &&
             std::equal(want.begin(), want.end(), got.begin() + size_t(r) * keyStride);
    }
    check(same, "key lists, CED windowFloor clamp: no ring slots read below floor, full 128 window restored after");
  }
}

// The streams of each row, four copies of its embedding.
void streamInitTest(MetalBackend &backend) {
  constexpr uint32_t rows = 3;
  std::mt19937 rng(5);
  std::vector<uint16_t> embedding(size_t(rows) * kHidden);
  for (uint16_t &v : embedding) v = bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng));
  MetalBuffer embeddingBuffer = upload(backend, embedding), streams = scratch(backend, uint64_t{rows} * kWidth * 4);
  CommandGraph graph;
  ops::ManifoldHyperConnection::addInit(graph, embeddingBuffer, streams, kShape, rows);
  run(backend, graph);
  const std::vector<float> got = download<float>(streams, size_t(rows) * kWidth);
  bool same = true;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t s = 0; s < kStreams; ++s)
      for (uint32_t d = 0; d < kHidden; ++d)
        same = same && got[(size_t(r) * kStreams + s) * kHidden + d] == f32(embedding[size_t(r) * kHidden + d]);
  check(same, "manifold hyper-connection streams: four copies of each row's embedding");
}

// Each row's streams averaged into its slot of a DSpark draft's hidden view
// (ops::ManifoldHyperConnection::addStreamMean): three target layers' slots
// of rows three slots wide, the mean bf16's rounding of the fp32 mean, and
// the other slots untouched.
void streamMeanTest(MetalBackend &backend) {
  constexpr uint32_t rows = 5, slots = 3, stride = slots * kHidden;
  std::mt19937 rng(9);
  const std::vector<float> streams = randoms(rng, size_t(rows) * kWidth, 3.0f);
  MetalBuffer streamBuffer = upload(backend, streams);
  MetalBuffer out = upload(backend, std::vector<uint16_t>(size_t(rows) * stride, 0x7fc0));
  CommandGraph graph;
  ops::ManifoldHyperConnection::addStreamMean(graph, streamBuffer, out, stride, kHidden, kShape, rows);
  run(backend, graph);
  const std::vector<uint16_t> got = download<uint16_t>(out, size_t(rows) * stride);
  bool same = true;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t c = 0; c < stride; ++c) {
      const uint16_t value = got[size_t(r) * stride + c];
      if (c < kHidden || c >= 2 * kHidden) {
        same = same && value == 0x7fc0;
        continue;
      }
      float sum = 0.0f;
      for (uint32_t s = 0; s < kStreams; ++s) sum += streams[(size_t(r) * kStreams + s) * kHidden + c - kHidden];
      same = same && value == bf16(sum / float(kStreams));
    }
  check(same, "manifold hyper-connection stream mean: each row's streams averaged into its slot alone");
}

// Step `position` of DSpark's Markov chain (kernels/decode/dspark.metal) of
// three lanes over the model's vocabulary: each lane's token, the argmax of
// its row's logits plus its bias, the lower id of two tied tokens; its
// confidence, the sigmoid of the head's dot with the row's pre-sum of the
// streams rounded to bf16 and the Markov embedding, at its place `position`
// of the lane's proposals. Nothing else is written.
void markovStepTest(MetalBackend &backend, uint32_t position) {
  constexpr uint32_t lanes = 3, laneRows = 8, vocabulary = 129280, rank = 256, block = 5;
  constexpr uint32_t proposals = SPLASH_DRAFT_PROPOSAL_TOKENS;
  constexpr uint32_t rows = lanes * laneRows, sentinel = 0xAAAAAAAAu;
  std::mt19937 rng(41 + position);
  std::vector<float> logits = randoms(rng, size_t(rows) * vocabulary, 4.0f);
  std::vector<float> bias = randoms(rng, size_t(lanes) * vocabulary, 1.0f);
  // Lane 1's row ties two tokens at its largest value.
  for (const uint32_t token : {64000u, 1500u}) {
    logits[(size_t(laneRows) + position) * vocabulary + token] = 90.0f;
    bias[size_t(vocabulary) + token] = 10.0f;
  }
  const std::vector<float> streams = randoms(rng, size_t(rows) * kWidth, 1.0f);
  const std::vector<float> mixes = randoms(rng, size_t(rows) * kMixes, 1.0f);
  const std::vector<float> weights = randoms(rng, kHidden + rank, 0.01f);
  std::vector<uint16_t> markov(size_t(lanes) * rank);
  for (uint16_t &value : markov) value = bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng));
  MetalBuffer logitBuffer = upload(backend, logits), biasBuffer = upload(backend, bias);
  MetalBuffer streamBuffer = upload(backend, streams), mixBuffer = upload(backend, mixes);
  MetalBuffer markovBuffer = upload(backend, markov), weightBuffer = upload(backend, weights);
  MetalBuffer tokens = upload(backend, std::vector<uint32_t>(lanes * proposals, sentinel));
  MetalBuffer confidence = upload(backend, std::vector<float>(lanes * proposals, -1.0f));
  MetalBuffer previous = upload(backend, std::vector<uint32_t>(lanes, sentinel));
  const DSparkStepParams params{lanes, vocabulary, kHidden, rank, block, position, laneRows};
  CommandGraph graph;
  graph.add("dspark_markov_step",
            {logitBuffer, biasBuffer, streamBuffer, mixBuffer, markovBuffer, weightBuffer, tokens, confidence, previous},
            params, {lanes, 1, 1}, {DSPARK_STEP_THREADS, 1, 1});
  run(backend, graph);
  const std::vector<uint32_t> gotTokens = download<uint32_t>(tokens, lanes * proposals);
  const std::vector<float> gotConfidence = download<float>(confidence, lanes * proposals);
  const std::vector<uint32_t> gotPrevious = download<uint32_t>(previous, lanes);
  bool tokensOk = true, confidenceOk = true, untouched = true;
  double worst = 0.0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const size_t row = size_t(lane) * laneRows + position;
    uint32_t want = 0;
    float best = -INFINITY;
    for (uint32_t token = 0; token < vocabulary; ++token) {
      const float value = logits[row * vocabulary + token] + bias[size_t(lane) * vocabulary + token];
      if (value > best) best = value, want = token;
    }
    if (lane == 1) tokensOk = tokensOk && want == 1500;
    double score = 0.0;
    for (uint32_t c = 0; c < kHidden; ++c) {
      float value = 0.0f;
      for (uint32_t k = 0; k < kStreams; ++k)
        value = std::fma(mixes[row * kMixes + k], streams[(row * kStreams + k) * kHidden + c], value);
      score += double(weights[c]) * f32(bf16(value));
    }
    for (uint32_t c = 0; c < rank; ++c) score += double(weights[kHidden + c]) * f32(markov[size_t(lane) * rank + c]);
    const double sigmoidScore = 1.0 / (1.0 + std::exp(-score));
    tokensOk = tokensOk && gotPrevious[lane] == want;
    for (uint32_t at = 0; at < proposals; ++at) {
      const size_t index = size_t(lane) * proposals + at;
      if (at != position) {
        untouched = untouched && gotTokens[index] == sentinel && gotConfidence[index] == -1.0f;
        continue;
      }
      tokensOk = tokensOk && gotTokens[index] == want;
      worst = std::max(worst, std::fabs(gotConfidence[index] - sigmoidScore));
    }
  }
  confidenceOk = worst <= 1e-5;
  const std::string step = "DSpark Markov step " + std::to_string(position) + " of " + std::to_string(block);
  check(tokensOk, step + ": each lane's token the argmax of its logits plus its bias, the lower of tied ones");
  check(confidenceOk, step + ": the confidence head's sigmoid within 1e-5 (" + scientific(worst) + ")");
  check(untouched, step + ": no other proposal position written");
}

// DSpark's trees (dspark_tree) of three lanes: lane 0 the chain of its
// block's proposals, its draft probabilities their confidences and each
// row's estimate the product of the calibrated chances along its path; lane
// 1 the same, no deeper than its depth of 2; lane 2 a host chain of 4
// tokens, of no draft probability, estimated at its rates' products. Every
// row a chain's (each row's parent the row before it), drawing no children,
// its cap 1; nothing past a lane's rows is written.
void dsparkTreeTest(MetalBackend &backend) {
  constexpr uint32_t lanes = 3, block = 5, rows = SPLASH_TARGET_VERIFY_ROWS, proposals = SPLASH_DRAFT_PROPOSAL_TOKENS;
  constexpr uint32_t chainTokens = SPLASH_TREE_CHAIN_TOKENS, agreements = SPLASH_TREE_AGREEMENTS;
  constexpr uint32_t sentinel = 0xAAAAAAAAu;
  std::vector<uint32_t> tokens(lanes * proposals), chain(lanes * chainTokens, 0);
  std::vector<float> confidence(lanes * proposals), rates(lanes * chainTokens * agreements, 0.5f);
  for (uint32_t i = 0; i < tokens.size(); ++i) tokens[i] = 1000 + i, confidence[i] = 0.1f + 0.1f * float(i % proposals);
  for (uint32_t i = 0; i < chainTokens; ++i) {
    chain[2 * chainTokens + i] = 500 + i;
    rates[(2 * chainTokens + i) * agreements + agreements - 1] = 0.9f - 0.1f * float(i);
  }
  DSparkTreeParams params{.lanes = lanes, .block = block, .anchor = {7, 8, 9}, .depth = {15, 2, 15}, .chain = {0, 0, 4}};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    params.slope[lane] = 0.8f + 0.1f * float(lane);
    for (uint32_t p = 0; p < proposals; ++p) params.intercept[lane][p] = 0.1f * float(p) - 0.2f;
  }
  MetalBuffer tokenBuffer = upload(backend, tokens), confidenceBuffer = upload(backend, confidence);
  MetalBuffer chainBuffer = upload(backend, chain), rateBuffer = upload(backend, rates);
  MetalBuffer treeTokens = upload(backend, std::vector<uint32_t>(lanes * rows, sentinel));
  MetalBuffer trees = upload(backend, std::vector<uint32_t>(lanes * rows * 2, sentinel));
  MetalBuffer scores = upload(backend, std::vector<float>(lanes * rows * 2, -7.0f));
  MetalBuffer sizes = upload(backend, std::vector<uint32_t>(lanes, sentinel));
  MetalBuffer draws = upload(backend, std::vector<uint8_t>(lanes * rows * SPLASH_TREE_CHILDREN, 0x11));
  MetalBuffer caps = upload(backend, std::vector<float>(lanes * rows, -7.0f));
  CommandGraph graph;
  ops::DSparkMarkov::addTrees(graph,
                              {tokenBuffer, confidenceBuffer, chainBuffer, rateBuffer, treeTokens, trees, scores,
                               sizes, draws, caps},
                              params);
  run(backend, graph);
  const auto gotTokens = download<uint32_t>(treeTokens, lanes * rows);
  const auto gotTrees = download<uint32_t>(trees, lanes * rows * 2);
  const auto gotScores = download<float>(scores, lanes * rows * 2);
  const auto gotSizes = download<uint32_t>(sizes, lanes);
  const auto gotDraws = download<uint8_t>(draws, lanes * rows * SPLASH_TREE_CHILDREN);
  const auto gotCaps = download<float>(caps, lanes * rows);
  const std::array<uint32_t, lanes> want{1 + block, 1 + 2, 1 + 4};
  bool shape = gotSizes[0] == want[0] && gotSizes[1] == want[1] && gotSizes[2] == want[2], values = true;
  double worst = 0.0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    double estimate = 1.0;
    for (uint32_t row = 0; row < rows; ++row) {
      const size_t at = size_t(lane) * rows + row;
      if (row >= want[lane]) {
        shape = shape && gotTokens[at] == sentinel && gotCaps[at] == -7.0f;
        continue;
      }
      const SplashTreeRow tree = std::bit_cast<SplashTreeRow>(std::array{gotTrees[2 * at], gotTrees[2 * at + 1]});
      shape = shape && tree.ancestors == (2u << row) - 1 && tree.depth == row &&
              tree.parent == (row ? row - 1 : SPLASH_TREE_ROOT) && gotCaps[at] == 1.0f;
      for (uint32_t child = 0; child < SPLASH_TREE_CHILDREN; ++child)
        shape = shape && gotDraws[at * SPLASH_TREE_CHILDREN + child] == 0xff;
      uint32_t token = params.anchor[lane];
      double q = 1.0;
      if (row && lane == 2) {
        token = chain[2 * chainTokens + row - 1];
        q = -1.0;
        estimate *= rates[(2 * chainTokens + row - 1) * agreements + agreements - 1];
      } else if (row) {
        const size_t proposal = size_t(lane) * proposals + row - 1;
        token = tokens[proposal];
        q = confidence[proposal];
        estimate /= 1.0 + std::exp(-(params.slope[lane] * std::log(q / (1.0 - q)) + params.intercept[lane][row - 1]));
      }
      values = values && gotTokens[at] == token && gotScores[2 * at] == float(q);
      worst = std::max(worst, std::fabs(gotScores[2 * at + 1] - estimate));
    }
  }
  check(shape, "DSpark trees: each lane a chain of its rows, no deeper than its depth, drawing no children");
  check(values && worst <= 1e-5,
        "DSpark trees: the proposals' or the host chain's tokens, probabilities and estimates (" + scientific(worst) +
            ")");
}

// A decode step's rows between its packed layout and lanes of four rows
// (latent_lane_rows): two lanes of 3 and 1 rows packed, then a row of no
// lane; gathered, each lane's rows from its first, its first again past
// them, its row count, that layout, each row's position and each lane's
// groups' positions; scattered back, each lane's rows to their packed rows
// alone.
void laneRowsTest(MetalBackend &backend) {
  constexpr uint32_t lanes = 2, stride = 4, words = 3, groupStride = 9;
  const std::vector<SplashLaneRows> packed{{0, 3}, {3, 1}};
  std::vector<uint32_t> from(5 * words);
  for (uint32_t i = 0; i < from.size(); ++i) from[i] = 100 + i;
  const std::array<uint32_t, lanes> committed{10, 7};
  MetalBuffer layout = upload(backend, packed), source = upload(backend, from);
  MetalBuffer gathered = upload(backend, std::vector<uint32_t>(lanes * stride * words, 0));
  MetalBuffer counts = upload(backend, std::vector<uint32_t>(lanes, 0));
  MetalBuffer strided = upload(backend, std::vector<SplashLaneRows>(lanes));
  MetalBuffer positions = upload(backend, std::vector<uint32_t>(lanes * stride, 0));
  MetalBuffer groups = upload(backend, std::vector<uint32_t>(lanes * 2 * groupStride, 0));
  MetalBuffer back = upload(backend, std::vector<uint32_t>(5 * words, 0xEEu));
  CommandGraph graph;
  ops::LatentAttention::addLaneRows(graph, source, gathered,
                                    {.packed = layout,
                                     .counts = counts,
                                     .strided = strided,
                                     .positions = positions,
                                     .groups = groups,
                                     .groupStride = groupStride},
                                    committed, stride, words, true);
  ops::LatentAttention::addLaneRows(graph, gathered, back, {.packed = layout}, committed, stride, words, false);
  run(backend, graph);
  const auto got = download<uint32_t>(gathered, lanes * stride * words);
  const auto gotCounts = download<uint32_t>(counts, lanes);
  const auto gotLayout = download<SplashLaneRows>(strided, lanes);
  const auto gotPositions = download<uint32_t>(positions, lanes * stride);
  const auto gotGroups = download<uint32_t>(groups, lanes * 2 * groupStride);
  const auto gotBack = download<uint32_t>(back, 5 * words);
  bool rows = true, layoutOk = true, backOk = true;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    layoutOk = layoutOk && gotCounts[lane] == packed[lane].rows && gotLayout[lane].first == lane * stride &&
               gotLayout[lane].rows == packed[lane].rows;
    for (uint32_t i = 0; i < stride; ++i) {
      const uint32_t source = packed[lane].first + (i < packed[lane].rows ? i : 0);
      for (uint32_t w = 0; w < words; ++w)
        rows = rows && got[(lane * stride + i) * words + w] == from[source * words + w];
      layoutOk = layoutOk && gotPositions[lane * stride + i] == committed[lane] + i;
    }
    for (uint32_t kind = 0; kind < 2; ++kind) {
      const uint32_t ratio = 2 - kind;
      for (uint32_t g = 0; g <= stride; ++g)
        layoutOk = layoutOk && gotGroups[(lane * 2 + kind) * groupStride + g] == (committed[lane] / ratio + g) * ratio;
    }
  }
  for (uint32_t row = 0; row < 5; ++row)
    for (uint32_t w = 0; w < words; ++w)
      backOk = backOk && gotBack[row * words + w] == (row < 4 ? from[row * words + w] : 0xEEu);
  check(rows, "lane rows: each lane's packed rows gathered into its own, its first past them");
  check(layoutOk, "lane rows: each lane's row count, layout, positions and groups' positions");
  check(backOk, "lane rows: each lane's rows scattered back to their packed rows alone");
}

void latentRotationTest(MetalBackend &backend, const std::string &name, const ops::LatentRotationShape &shape,
                        bool floatInput, bool compressed, const std::vector<uint32_t> &positions) {
  const uint32_t rows = uint32_t(positions.size()), width = shape.width;
  const size_t values = size_t(rows) * shape.vectors * width;
  std::mt19937 rng(23 + width + shape.vectors);
  // Vectors of several magnitudes, the input as the GPU reads it.
  std::vector<float> input(values);
  for (size_t i = 0; i < values; ++i) {
    const float scale = std::ldexp(1.0f, int(i / width % 7) - 3);
    input[i] = std::normal_distribution<float>(0.0f, scale)(rng);
    if (!floatInput) input[i] = f32(bf16(input[i]));
  }
  const std::vector<float> norm = randoms(rng, width, 1.0f), freqs = ropeFrequencies(compressed);
  MetalBuffer inputBuffer = floatInput ? upload(backend, input) : upload(backend, [&] {
    std::vector<uint16_t> bits(values);
    for (size_t i = 0; i < values; ++i) bits[i] = bf16(input[i]);
    return bits;
  }());
  MetalBuffer normBuffer = upload(backend, norm), freqBuffer = upload(backend, freqs),
              positionBuffer = upload(backend, positions);
  MetalBuffer output = scratch(backend, values * sizeof(uint16_t));
  CommandGraph graph;
  ops::LatentRotation::add(graph, inputBuffer, floatInput, normBuffer, freqBuffer, positionBuffer, output, shape,
                           rows);
  run(backend, graph);
  const std::vector<uint16_t> got = download<uint16_t>(output, values);
  size_t exact = 0, beyondStep = 0;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t vector = 0; vector < shape.vectors; ++vector) {
      const size_t base = (size_t(r) * shape.vectors + vector) * width;
      const std::vector<float> want = rotationReference(
          std::vector<float>(input.begin() + base, input.begin() + base + width), norm, freqs, positions[r], shape);
      for (uint32_t i = 0; i < width; ++i) {
        const float g = f32(got[base + i]), w = shape.rounding == ops::LatentRounding::None ? f32(bf16(want[i]))
                                                                                            : want[i];
        exact += g == w;
        // One step of a grid of 3 mantissa bits (E4M3), or of E2M1 (a third of
        // 1.5), or a scale's doubling.
        beyondStep += std::fabs(g - w) > std::max(std::fabs(w), std::fabs(g)) * 0.5f + 1e-30f;
      }
    }
  const double share = double(exact) / double(values);
  check(share > 0.999 && beyondStep == 0, "latent rotation, " + name + ": " + scientific(1.0 - share) +
                                              " of the values round the other way, none by more than a step");
}

// 功能：验证分组主序逆旋转与单次向量化/标量分组拼装（RowCopy::addJoinGroups）与基线 16 次 RowCopy 逐比特一致。
// 参数：backend Metal 后端实例。
// 返回值：无。
void zeroCopyOutATest(MetalBackend &backend) {
  constexpr uint32_t kGroups = 8, kHeads = 64, kWidth = 512, kTotalWidth = kHeads * kWidth;
  constexpr uint32_t kGroupWidth = kTotalWidth / kGroups, kStride = 128;
  std::mt19937 rng(731);
  const std::vector<float> freqs = ropeFrequencies(true), norm = randoms(rng, kWidth, 1.0f);
  MetalBuffer normBuffer = upload(backend, norm), freqBuffer = upload(backend, freqs);
  for (uint32_t rows : {7u, 64u}) {
    std::vector<uint32_t> pos(rows);
    for (uint32_t r = 0; r < rows; ++r) pos[r] = 4096u + r * 3u;
    const size_t values = size_t(rows) * kTotalWidth;
    MetalBuffer input = upload(backend, randoms(rng, values, 1.0f));
    MetalBuffer positions = upload(backend, pos);
    MetalBuffer refRotated = scratch(backend, uint64_t{kStride} * kTotalWidth * 2);
    MetalBuffer gotRotated = scratch(backend, uint64_t{kStride} * kTotalWidth * 2);
    MetalBuffer refSlice = scratch(backend, uint64_t{rows} * kGroupWidth * 2);
    CommandGraph gRef, gGot;
    ops::LatentRotation::add(gRef, input, true, normBuffer, freqBuffer, positions, refRotated,
                             {kHeads, kWidth, 32, true, ops::LatentRounding::Fp8, false, 0.0f}, rows);
    ops::LatentRotation::add(gGot, input, true, normBuffer, freqBuffer, positions, gotRotated,
                             {kHeads, kWidth, 32, true, ops::LatentRounding::Fp8, false, 0.0f, kGroups, kStride}, rows);
    run(backend, gRef);
    run(backend, gGot);
    const auto gotAll = download<uint16_t>(gotRotated, size_t(kGroups) * kStride * kGroupWidth);
    size_t diffs = 0;
    for (uint32_t g = 0; g < kGroups; ++g) {
      CommandGraph gCopy;
      ops::RowCopy::add(gCopy, refRotated, {0, kTotalWidth, g * kGroupWidth}, refSlice, {0, kGroupWidth, 0}, rows,
                        kGroupWidth);
      run(backend, gCopy);
      const auto want = download<uint16_t>(refSlice, size_t(rows) * kGroupWidth);
      const size_t base = size_t(g) * kStride * kGroupWidth;
      for (size_t i = 0; i < want.size(); ++i) diffs += gotAll[base + i] != want[i];
    }
    check(diffs == 0, "zero-copy group-major output rotation (" + std::to_string(rows) + " rows): " +
                          std::to_string(diffs) + " bit diffs");

    for (uint32_t rank : {1024u, 13u}) {
      const size_t srcValues = size_t(kGroups) * kStride * rank;
      std::vector<uint16_t> src(srcValues);
      for (uint16_t &v : src) v = bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng));
      MetalBuffer srcBuf = upload(backend, src);
      MetalBuffer refJoined = scratch(backend, uint64_t{rows} * kGroups * rank * 2);
      MetalBuffer gotJoined = scratch(backend, uint64_t{rows} * kGroups * rank * 2);
      CommandGraph gRefJoin, gGotJoin;
      for (uint32_t g = 0; g < kGroups; ++g) {
        ops::RowCopy::add(gRefJoin,
                          backend.view(srcBuf, uint64_t{g} * kStride * rank * 2, uint64_t{kStride} * rank * 2),
                          {0, rank, 0}, refJoined, {0, kGroups * rank, g * rank}, rows, rank);
      }
      ops::RowCopy::addJoinGroups(gGotJoin, srcBuf, gotJoined, kGroups, rows, kStride, rank);
      run(backend, gRefJoin);
      run(backend, gGotJoin);
      const auto want = download<uint16_t>(refJoined, size_t(rows) * kGroups * rank);
      const auto got = download<uint16_t>(gotJoined, size_t(rows) * kGroups * rank);
      size_t joinDiffs = 0;
      for (size_t i = 0; i < want.size(); ++i) joinDiffs += got[i] != want[i];
      check(joinDiffs == 0, "join groups bf16 (" + std::to_string(rows) + " rows, width " + std::to_string(rank) +
                                "): " + std::to_string(joinDiffs) + " bit diffs");
    }
  }
}

void compressTest(MetalBackend &backend, uint32_t groups, uint32_t ratio, bool floatInput) {
  constexpr uint32_t width = 512;
  std::mt19937 rng(31 + groups);
  const size_t rows = size_t(groups) * ratio;
  // The projections as the GPU reads them: bf16, or fp32 of BF16 weights.
  std::vector<float> kv = randoms(rng, rows * width, 1.0f), gate = randoms(rng, rows * width, 3.0f);
  if (!floatInput)
    for (std::vector<float> *values : {&kv, &gate})
      for (float &v : *values) v = f32(bf16(v));
  const auto buffer = [&](const std::vector<float> &values) {
    if (floatInput) return upload(backend, values);
    std::vector<uint16_t> bits(values.size());
    std::transform(values.begin(), values.end(), bits.begin(), bf16);
    return upload(backend, bits);
  };
  MetalBuffer kvBuffer = buffer(kv), gateBuffer = buffer(gate);
  MetalBuffer out = scratch(backend, uint64_t{groups} * width * sizeof(float));
  CommandGraph graph;
  ops::LatentIndex::addCompress(graph, kvBuffer, gateBuffer, out, groups, width, ratio, floatInput);
  run(backend, graph);
  const std::vector<float> got = download<float>(out, size_t(groups) * width);
  double worst = 0.0;
  for (uint32_t g = 0; g < groups; ++g)
    for (uint32_t d = 0; d < width; ++d) {
      std::vector<double> w(ratio);
      double peak = -INFINITY, sum = 0.0, want = 0.0, magnitude = 0.0;
      for (uint32_t i = 0; i < ratio; ++i) peak = std::max(peak, double(gate[(size_t(g) * ratio + i) * width + d]));
      for (uint32_t i = 0; i < ratio; ++i) sum += w[i] = std::exp(gate[(size_t(g) * ratio + i) * width + d] - peak);
      for (uint32_t i = 0; i < ratio; ++i) {
        const double term = kv[(size_t(g) * ratio + i) * width + d] * w[i] / sum;
        want += term;
        magnitude += std::fabs(term);
      }
      worst = std::max(worst, std::fabs(got[size_t(g) * width + d] - want) / (magnitude + 1e-30));
    }
  check(worst < 1e-6, std::string("compressor, ") + (floatInput ? "fp32" : "bf16") + " projections, " +
                          std::to_string(groups) + " groups of " + std::to_string(ratio) +
                          " rows: the gate's softmax weights within 1e-6 (" + scientific(worst) + ")");
}

// 功能：验证索引器打分内核（标量 FP32 与 Metal 4 NAX 路径）相对 fp64 参考值的相对误差与因果 -inf 掩码。
// 参数：backend Metal 后端；ratio 压缩步长（1 或 2）；neuralAccelerator 是否走 Metal 4 NAX 内核。
// 返回值：无（不满足精度阈值时抛出检查失败）。
void indexScoresTest(MetalBackend &backend, uint32_t ratio, bool neuralAccelerator = false) {
  constexpr uint32_t heads = 32, dim = LATENT_INDEX_DIM, groups = 600, stride = 620;
  constexpr float weightScale = 1.0f / 64;   // 128^-0.5 * 32^-0.5
  const std::vector<uint32_t> positions{0, 1, 99, 1001, 1199, 2, 17, 130, 255, 256, 300, 411, 512, 600, 777, 888, 999, 1150, 1198};
  const uint32_t rows = uint32_t(positions.size());
  std::mt19937 rng(37 + ratio);
  std::vector<uint16_t> q(size_t(rows) * heads * dim), keys(size_t(groups) * dim);
  for (uint16_t &v : q) v = bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng));
  for (uint16_t &v : keys) v = bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng));
  const std::vector<float> weights = randoms(rng, size_t(rows) * heads, 1.0f);
  MetalBuffer qBuffer = upload(backend, q), weightBuffer = upload(backend, weights), keyBuffer = upload(backend, keys),
              positionBuffer = upload(backend, positions);
  MetalBuffer scores = scratch(backend, uint64_t{rows} * stride * sizeof(float));
  CommandGraph graph;
  ops::LatentIndex::addScores(graph, qBuffer, weightBuffer, keyBuffer, positionBuffer, scores, heads, groups, stride,
                              ratio, weightScale, rows, neuralAccelerator);
  run(backend, graph);
  const std::vector<float> got = download<float>(scores, size_t(rows) * stride);
  double worst = 0.0;
  bool masked = true;
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t reachable = std::min(groups, (positions[r] + 1) / ratio);
    for (uint32_t g = 0; g < stride; ++g) {
      const float value = got[size_t(r) * stride + g];
      if (g >= reachable) {
        masked = masked && value == -INFINITY;
        continue;
      }
      double want = 0.0, magnitude = 0.0;
      for (uint32_t h = 0; h < heads; ++h) {
        double dot = 0.0, dotMagnitude = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
          const double term = double(f32(q[(size_t(r) * heads + h) * dim + d])) * f32(keys[size_t(g) * dim + d]);
          dot += term;
          dotMagnitude += std::fabs(term);
        }
        const double w = double(weights[size_t(r) * heads + h]) * weightScale;
        want += std::max(dot, 0.0) * w;
        magnitude += dotMagnitude * std::fabs(w);
      }
      worst = std::max(worst, std::fabs(value - want) / (magnitude + 1e-30));
    }
  }
  const std::string at = std::string("indexer scores") + (neuralAccelerator ? " (NAX)" : "") + ", ratio " +
                         std::to_string(ratio) + ": ";
  check(worst < 1e-6, at + "each reached group within 1e-6 of its terms (" + scientific(worst) + ")");
  check(masked, at + "-inf past the groups each row reaches");
}

// A KV source's groups in a sequence's pages, as DeepSeek41Target keeps them:
// a step of `rows` rows after 301 tokens of a paired source (ratio 2), a
// verify's few rows or a prefill's many, whose attention multiplies in
// simdgroup matrices; its pages spread over extents in a pool of two layers,
// the second the source's.
void pagedLatentTest(MetalBackend &backend, uint32_t rows) {
  constexpr uint32_t committed = 301, ratio = 2;
  const uint32_t end = committed + rows, groups = end / ratio;
  constexpr uint32_t pageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
  const uint32_t pages = (end + pageTokens - 1) / pageTokens;
  constexpr uint32_t indexHeads = 32, indexDim = LATENT_INDEX_DIM, topK = 100, keyStride = kWindow + topK;
  const kv::Layout layout{.attentionLayers = 2, .kvHeads = 1, .headDimension = kLatent,
                          .format = kv::Format::BFloat16, .valuesTokenMajor = true};
  const auto spread = test::HostKvExtents::spread(pages);
  const test::HostKvExtents extents(backend, layout, spread.extentPages, spread.extents);
  const std::vector<uint32_t> ids = test::HostKvExtents::mixedPages(spread, pages, 3);
  MetalBuffer table = scratch(backend, uint64_t{pages} * sizeof(SplashKvPage));
  extents.writeTable(ids, table);
  const ops::LatentIndex::PagedKeys paged{table, extents.layer(1)};
  std::mt19937 rng(61);
  const auto bf16Randoms = [&](size_t n, float scale) {
    std::vector<uint16_t> out(n);
    for (uint16_t &v : out) v = bf16(std::normal_distribution<float>(0.0f, scale)(rng));
    return out;
  };
  const std::vector<uint16_t> latents = bf16Randoms(size_t(groups) * kLatent, 1.0f),
                              indexKeys = bf16Randoms(size_t(groups) * indexDim, 1.0f);
  MetalBuffer latentBuffer = upload(backend, latents), indexKeyBuffer = upload(backend, indexKeys);
  const std::string at = "paged, " + std::to_string(rows) + " rows: ";
  // The groups in two stores: those of the tokens before the step, then the
  // step's.
  {
    constexpr uint32_t before = committed / ratio;
    CommandGraph graph;
    ops::LatentIndex::addStore(graph, latentBuffer, indexKeyBuffer, paged, 0, before, ratio);
    ops::LatentIndex::addStore(graph, backend.view(latentBuffer, uint64_t{before} * kLatent * 2,
                                                   uint64_t{groups - before} * kLatent * 2),
                               backend.view(indexKeyBuffer, uint64_t{before} * indexDim * 2,
                                            uint64_t{groups - before} * indexDim * 2),
                               paged, before, groups - before, ratio);
    run(backend, graph);
  }
  bool stored = true;
  for (uint32_t position = 0; position < pages * pageTokens; ++position) {
    const uint32_t page = ids[position / pageTokens], token = position % pageTokens;
    const uint16_t *key = extents.slab<uint16_t>(1, SPLASH_KV_KEYS, page) + splash_kv_key_element(0, token, 0, kLatent);
    const uint16_t *value = extents.slab<uint16_t>(1, SPLASH_KV_VALUES, page) + extents.valueElement(0, token, 0);
    const bool completes = (position + 1) % ratio == 0 && (position + 1) / ratio <= groups;
    const uint32_t g = (position + 1) / ratio - 1;
    for (uint32_t d = 0; d < kLatent; ++d) {
      stored = stored && key[d] == (completes ? latents[size_t(g) * kLatent + d] : 0);
      stored = stored && value[d] == (completes && d < indexDim ? indexKeys[size_t(g) * indexDim + d] : 0);
    }
    // The first layer's region is no one's.
    for (uint32_t d = 0; d < kLatent; ++d)
      stored = stored && extents.slab<uint16_t>(0, SPLASH_KV_KEYS, page)[splash_kv_key_element(0, token, d, kLatent)] == 0;
  }
  check(stored, at + "each group's latent and index key at the place of the position that completes it, nothing "
                     "elsewhere");

  // The indexer's scores through the pages, bitwise a pool's of the keys.
  std::vector<uint32_t> positions(rows);
  std::iota(positions.begin(), positions.end(), committed);
  MetalBuffer positionBuffer = upload(backend, positions);
  {
    const std::vector<uint16_t> q = bf16Randoms(size_t(rows) * indexHeads * indexDim, 1.0f);
    const std::vector<float> weights = randoms(rng, size_t(rows) * indexHeads, 1.0f);
    MetalBuffer qBuffer = upload(backend, q), weightBuffer = upload(backend, weights);
    MetalBuffer fromPages = scratch(backend, uint64_t{rows} * groups * 4), fromPool = scratch(backend, uint64_t{rows} * groups * 4);
    CommandGraph graph;
    ops::LatentIndex::addScores(graph, qBuffer, weightBuffer, paged, positionBuffer, fromPages, indexHeads, groups,
                                groups, ratio, 1.0f / 64, rows, false);
    ops::LatentIndex::addScores(graph, qBuffer, weightBuffer, indexKeyBuffer, positionBuffer, fromPool, indexHeads,
                                groups, groups, ratio, 1.0f / 64, rows, false);
    run(backend, graph);
    check(std::memcmp(fromPages.contents(), fromPool.contents(), uint64_t{rows} * groups * 4) == 0,
          at + "indexer scores bitwise a pool's of the same keys");
    if (backend.capabilities().appleGpuFamily >= 10) {
      CommandGraph naxGraph;
      ops::LatentIndex::addScores(naxGraph, qBuffer, weightBuffer, paged, positionBuffer, fromPages, indexHeads, groups,
                                  groups, ratio, 1.0f / 64, rows, true);
      ops::LatentIndex::addScores(naxGraph, qBuffer, weightBuffer, indexKeyBuffer, positionBuffer, fromPool, indexHeads,
                                  groups, groups, ratio, 1.0f / 64, rows, true);
      run(backend, naxGraph);
      check(std::memcmp(fromPages.contents(), fromPool.contents(), uint64_t{rows} * groups * 4) == 0,
            at + "indexer scores (NAX) bitwise a pool's of the same keys");
    }
  }

  // The step's key lists: its window, of the ring before it and its own
  // latents, then its selected groups as the positions of their places.
  std::vector<uint32_t> selected(size_t(rows) * topK, LATENT_INDEX_NONE);
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t reachable = (committed + r + 1) / ratio, count = std::min(reachable, topK - (7 * r) % 64);
    std::vector<uint32_t> all(reachable);
    std::iota(all.begin(), all.end(), 0u);
    std::shuffle(all.begin(), all.end(), rng);
    std::sort(all.begin(), all.begin() + count);
    std::copy(all.begin(), all.begin() + count, selected.begin() + size_t(r) * topK);
  }
  MetalBuffer selectedBuffer = upload(backend, selected), indices = scratch(backend, uint64_t{rows} * keyStride * 4),
              counts = scratch(backend, rows * 4);
  {
    CommandGraph graph;
    ops::LatentAttention::addKeys(graph, positionBuffer, selectedBuffer, indices, counts,
                                  {kWindow, kWindow, committed, ratio}, topK, keyStride, rows);
    run(backend, graph);
  }
  const std::vector<uint32_t> gotIndices = download<uint32_t>(indices, size_t(rows) * keyStride),
                              gotCounts = download<uint32_t>(counts, rows);
  bool lists = true;
  for (uint32_t r = 0; r < rows; ++r) {
    std::vector<uint32_t> want;
    const uint32_t p = committed + r;
    for (uint32_t q = p + 1 - kWindow; q <= p; ++q)
      want.push_back((q < committed ? q % kWindow : kWindow + q - committed) | LATENT_ATTENTION_WINDOW_KEY);
    for (uint32_t i = 0; i < topK && selected[size_t(r) * topK + i] != LATENT_INDEX_NONE; ++i)
      want.push_back((selected[size_t(r) * topK + i] + 1) * ratio - 1);
    lists = lists && gotCounts[r] == want.size() &&
            std::equal(want.begin(), want.end(), gotIndices.begin() + size_t(r) * keyStride);
  }
  check(lists, at + "split key lists, the ring's slots before the step, its own latents after them, then the "
                    "places of its groups");
  // The same lists limited to lane 1's verify rows: those rows' lists as
  // before, the rows past them none.
  {
    const uint32_t verified = rows / 2 + 1;
    MetalBuffer limits = upload(backend, std::vector<uint32_t>{rows, verified, rows}),
                limitedCounts = upload(backend, std::vector<uint32_t>(rows, 0xAAAAAAAAu));
    CommandGraph graph;
    ops::LatentAttention::addKeys(graph, positionBuffer, selectedBuffer, indices, limitedCounts,
                                  {kWindow, kWindow, committed, ratio, limits, 1}, topK, keyStride, rows);
    run(backend, graph);
    const std::vector<uint32_t> limited = download<uint32_t>(limitedCounts, rows);
    bool same = true;
    for (uint32_t r = 0; r < rows; ++r) same = same && limited[r] == (r < verified ? gotCounts[r] : 0u);
    check(same, at + "key lists limited to a lane's verify rows: none past them");
  }

  // The attention over the ring, the step's latents and the pages, bitwise
  // the pooled attention's over the ring and the step's latents in one
  // window pool and the groups at their positions in a compressed one.
  const std::vector<uint16_t> ring = bf16Randoms(size_t(kWindow) * kLatent, 1.0f),
                              step = bf16Randoms(size_t(rows) * kLatent, 1.0f),
                              q = bf16Randoms(size_t(rows) * kHeads * kLatent, 1.0f);
  std::vector<uint16_t> window(ring), pool(size_t(end) * kLatent, 0);
  window.insert(window.end(), step.begin(), step.end());
  for (uint32_t g = 0; g < groups; ++g)
    std::copy_n(latents.begin() + size_t(g) * kLatent, kLatent, pool.begin() + size_t((g + 1) * ratio - 1) * kLatent);
  const std::vector<float> sinks = randoms(rng, kHeads, 2.0f);
  MetalBuffer ringBuffer = upload(backend, ring), stepBuffer = upload(backend, step), qBuffer = upload(backend, q),
              windowBuffer = upload(backend, window), poolBuffer = upload(backend, pool),
              sinkBuffer = upload(backend, sinks);
  const uint64_t outBytes = uint64_t{rows} * kHeads * kLatent * 4;
  MetalBuffer fromPages = scratch(backend, outBytes), fromPools = scratch(backend, outBytes);
  {
    const float scale = 1.0f / std::sqrt(float(kLatent));
    const uint64_t partBytes = ops::LatentAttention::partBytes(kHeads, rows);
    const auto parts = [&] { return partBytes ? scratch(backend, partBytes) : MetalBuffer{}; };
    CommandGraph graph;
    ops::LatentAttention::add(graph, qBuffer, {stepBuffer, ringBuffer, kWindow}, {{}, table, extents.layer(1)},
                              indices, counts, sinkBuffer, scratch(backend, uint64_t{rows} * kHeads * keyStride * 4),
                              parts(), fromPages, kHeads, keyStride, scale, rows, true);
    ops::LatentAttention::add(graph, qBuffer, windowBuffer, poolBuffer, indices, counts, sinkBuffer,
                              scratch(backend, uint64_t{rows} * kHeads * keyStride * 4), parts(), fromPools, kHeads,
                              keyStride, scale, rows, true);
    run(backend, graph);
  }
  check(std::memcmp(fromPages.contents(), fromPools.contents(), outBytes) == 0,
        at + "latent attention bitwise the pooled attention over the same keys");

  // The ring after the step: all its rows (a prefill's), a decode lane's
  // three retained ones (its chain's row mask), and a prefill's 300 rows from
  // the start.
  std::vector<uint32_t> retained{0, 0b111, 0, 0};
  MetalBuffer retainedBuffer = upload(backend, retained);
  const auto ringAfter = [&](const std::vector<uint16_t> &before, const std::vector<uint16_t> &latents,
                             uint32_t from, uint32_t kept) {
    std::vector<uint16_t> want(before);
    for (uint32_t p = from; p < from + kept; ++p)
      if (p + kWindow >= from + kept)
        std::copy_n(latents.begin() + size_t(p - from) * kLatent, kLatent, want.begin() + size_t(p % kWindow) * kLatent);
    return want;
  };
  const std::vector<uint16_t> longStep = bf16Randoms(size_t(300) * kLatent, 1.0f);
  MetalBuffer longStepBuffer = upload(backend, longStep);
  const uint64_t ringBytes = uint64_t{kWindow} * kLatent * 2;
  MetalBuffer whole = scratch(backend, ringBytes), lane = scratch(backend, ringBytes),
              fresh = scratch(backend, ringBytes);
  {
    CommandGraph graph;
    ops::LatentAttention::addRingUpdate(graph, ringBuffer, stepBuffer, whole, {}, committed, rows, kWindow);
    ops::LatentAttention::addRingUpdate(graph, ringBuffer, stepBuffer, lane, retainedBuffer, committed, rows, kWindow, 1);
    ops::LatentAttention::addRingUpdate(graph, ringBuffer, longStepBuffer, fresh, {}, 0, 300, kWindow);
    run(backend, graph);
  }
  check(download<uint16_t>(whole, size_t(kWindow) * kLatent) == ringAfter(ring, step, committed, rows) &&
            download<uint16_t>(lane, size_t(kWindow) * kLatent) == ringAfter(ring, step, committed, 3) &&
            download<uint16_t>(fresh, size_t(kWindow) * kLatent) == ringAfter(ring, longStep, 0, 300),
        at + "ring after a step, each slot's last latent of the retained rows, the ring's before them");

  // The open group after a verify: lane 1's two retained rows leave position
  // 302 open, the row of its projections after the open one before the
  // step; three retained rows leave none, and the group stays as it was.
  const std::vector<float> kv = randoms(rng, size_t(rows + 1) * kLatent, 1.0f),
                           gate = randoms(rng, size_t(rows + 1) * kLatent, 1.0f);
  MetalBuffer kvBuffer = upload(backend, kv), gateBuffer = upload(backend, gate);
  const std::vector<float> stale(size_t(2) * kLatent, 7.0f);
  MetalBuffer open = upload(backend, stale), closed = upload(backend, stale);
  retained = {0, 0b11, 0b111, 0};
  MetalBuffer commitRetained = upload(backend, retained);
  {
    CommandGraph graph;
    ops::LatentAttention::addOpenCommit(graph, kvBuffer, gateBuffer, open, commitRetained, committed, kLatent, 1);
    ops::LatentAttention::addOpenCommit(graph, kvBuffer, gateBuffer, closed, commitRetained, committed, kLatent, 2);
    run(backend, graph);
  }
  std::vector<float> wantOpen(kv.begin() + 2 * kLatent, kv.begin() + 3 * kLatent);
  wantOpen.insert(wantOpen.end(), gate.begin() + 2 * kLatent, gate.begin() + 3 * kLatent);
  check(download<float>(open, size_t(2) * kLatent) == wantOpen && download<float>(closed, size_t(2) * kLatent) == stale,
        at + "open group after a verify, the last retained row's projections where they leave a group open, else "
                 "as it was");
}

// 功能：端到端校验 DeepSeek-V4.1 无损压缩 FP4 KV 页（单页 4 倍缩小）在真实 LatentRotation(Fp4E4m3Scale/Fp4Pow2Scale) 输出
//      （含全零、亚正规底界 2^-9 / 2^-126 与多尺度正常块）上的写入、索引器打分（标量/NAX/候选块）与隐注意力（标量/MMA/NAX/FP16/多道合并）
//      与原 BF16 池化路径完全逐比特一致。
// 参数：backend 已初始化的 Metal 后端；rows 测试行数（5 覆写标量/解码路径，24 覆盖 MMA/预填充路径）。
// 返回值：无（误差或越界记入全局 failures）。
void pagedFp4LatentTest(MetalBackend &backend, uint32_t rows) {
  constexpr uint32_t committed = 301, ratio = 2;
  const uint32_t end = committed + rows, groups = end / ratio;
  constexpr uint32_t pageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
  const uint32_t pages = (end + pageTokens - 1) / pageTokens;
  constexpr uint32_t indexHeads = 32, indexDim = LATENT_INDEX_DIM, topK = 100, keyStride = kWindow + topK;
  const kv::Layout fp4Layout{.attentionLayers = 2,
                             .kvHeads = 1,
                             .headDimension = kLatent,
                             .format = kv::Format::Fp4Packed,
                             .valuesTokenMajor = true};
  const kv::Layout bf16Layout{.attentionLayers = 2,
                              .kvHeads = 1,
                              .headDimension = kLatent,
                              .format = kv::Format::BFloat16,
                              .valuesTokenMajor = true};
  check(fp4Layout.valid() && fp4Layout.bytesPerModelPage() * 4 == bf16Layout.bytesPerModelPage() &&
            fp4Layout.extentAlignmentPages() == 8,
        "fp4 packed layout: 4x smaller page (" + std::to_string(fp4Layout.bytesPerModelPage()) + "B) and 8-page alignment");
  const auto spread = test::HostKvExtents::spread(pages);
  const test::HostKvExtents extents(backend, fp4Layout, spread.extentPages, spread.extents);
  const std::vector<uint32_t> ids = test::HostKvExtents::mixedPages(spread, pages, 11);
  MetalBuffer table = scratch(backend, uint64_t{pages} * sizeof(SplashKvPage));
  extents.writeTable(ids, table);
  const ops::LatentIndex::PagedKeys paged{table, extents.layer(1), true};

  // 通过真实 LatentRotation 构造带 Fp4E4m3Scale / Fp4Pow2Scale 舍入的压缩隐向量与索引键，并注入边界应力组。
  std::mt19937 rng(91 + rows);
  std::vector<float> rawLatents(size_t(groups) * kLatent), rawIndexKeys(size_t(groups) * indexDim);
  for (uint32_t g = 0; g < groups; ++g) {
    float scale = 1.0f;
    if (g == 0) scale = 0.0f;                              // 全零块
    else if (g == 1) scale = 0.5f * 6.0f * 0x1p-9f;        // E4M3 亚正规底界内
    else if (g == 2) scale = 1.55f * 6.0f * 0x1p-9f;       // E4M3 亚正规 1->2 跳变（触发 q_max=4.0 校验）
    else if (g == 3) scale = 2.55f * 6.0f * 0x1p-9f;       // E4M3 亚正规 2->3 跳变
    else if (g == 4) scale = 1e-37f;                       // Pow2 极小底界
    else scale = std::ldexp(1.0f, int(g % 9) - 4);         // 多尺度正常块
    std::normal_distribution<float> dist(0.0f, scale);
    for (uint32_t d = 0; d < kLatent; ++d) rawLatents[size_t(g) * kLatent + d] = scale == 0.0f ? 0.0f : dist(rng);
    for (uint32_t d = 0; d < indexDim; ++d) rawIndexKeys[size_t(g) * indexDim + d] = scale == 0.0f ? 0.0f : dist(rng);
  }
  std::vector<uint32_t> groupPos(groups);
  for (uint32_t g = 0; g < groups; ++g) groupPos[g] = g * ratio;
  const std::vector<float> unitNorm512(kLatent, 1.0f), unitNorm128(indexDim, 1.0f), freqs = ropeFrequencies(true);
  MetalBuffer rawLatentBuf = upload(backend, rawLatents), rawIndexBuf = upload(backend, rawIndexKeys),
              norm512Buf = upload(backend, unitNorm512), norm128Buf = upload(backend, unitNorm128),
              freqBuf = upload(backend, freqs), groupPosBuf = upload(backend, groupPos);
  MetalBuffer latentBuffer = scratch(backend, uint64_t{groups} * kLatent * sizeof(uint16_t));
  MetalBuffer indexKeyBuffer = scratch(backend, uint64_t{groups} * indexDim * sizeof(uint16_t));
  {
    CommandGraph graph;
    ops::LatentRotation::add(graph, rawLatentBuf, true, norm512Buf, freqBuf, groupPosBuf, latentBuffer,
                             {1, kLatent, 32, false, ops::LatentRounding::Fp4E4m3Scale, false, 0.0f}, groups);
    ops::LatentRotation::add(graph, rawIndexBuf, true, norm128Buf, freqBuf, groupPosBuf, indexKeyBuffer,
                             {1, indexDim, 32, false, ops::LatentRounding::Fp4Pow2Scale, false, 0.0f}, groups);
    constexpr uint32_t before = committed / ratio;
    ops::LatentIndex::addStore(graph, latentBuffer, indexKeyBuffer, paged, 0, before, ratio);
    ops::LatentIndex::addStore(
        graph, backend.view(latentBuffer, uint64_t{before} * kLatent * 2, uint64_t{groups - before} * kLatent * 2),
        backend.view(indexKeyBuffer, uint64_t{before} * indexDim * 2, uint64_t{groups - before} * indexDim * 2), paged,
        before, groups - before, ratio);
    run(backend, graph);
  }
  // 校验第 0 层区域完全保持全零，未越界写入。
  bool layer0Clean = true;
  for (uint32_t p = 0; p < pages; ++p) {
    const uint8_t *k0 = extents.slab<uint8_t>(0, SPLASH_KV_KEYS, ids[p]);
    const uint8_t *v0 = extents.slab<uint8_t>(0, SPLASH_KV_VALUES, ids[p]);
    for (uint32_t b = 0; b < fp4Layout.dataBytesPerLayerPage(); ++b)
      layer0Clean = layer0Clean && k0[b] == 0 && v0[b] == 0;
  }
  const std::string at = "paged fp4, " + std::to_string(rows) + " rows: ";
  check(layer0Clean, at + "unused layer 0 stays all zero");

  const auto bf16Randoms = [&](size_t n, float scale) {
    std::vector<uint16_t> out(n);
    for (uint16_t &v : out) v = bf16(std::normal_distribution<float>(0.0f, scale)(rng));
    return out;
  };
  std::vector<uint32_t> positions(rows);
  std::iota(positions.begin(), positions.end(), committed);
  MetalBuffer positionBuffer = upload(backend, positions);
  {
    const std::vector<uint16_t> q = bf16Randoms(size_t(rows) * indexHeads * indexDim, 1.0f);
    const std::vector<float> weights = randoms(rng, size_t(rows) * indexHeads, 1.0f);
    MetalBuffer qBuffer = upload(backend, q), weightBuffer = upload(backend, weights);
    MetalBuffer fromPages = scratch(backend, uint64_t{rows} * groups * 4),
                fromPool = scratch(backend, uint64_t{rows} * groups * 4);
    CommandGraph graph;
    ops::LatentIndex::addScores(graph, qBuffer, weightBuffer, paged, positionBuffer, fromPages, indexHeads, groups,
                                groups, ratio, 1.0f / 64, rows, false);
    ops::LatentIndex::addScores(graph, qBuffer, weightBuffer, indexKeyBuffer, positionBuffer, fromPool, indexHeads,
                                groups, groups, ratio, 1.0f / 64, rows, false);
    run(backend, graph);
    check(std::memcmp(fromPages.contents(), fromPool.contents(), uint64_t{rows} * groups * 4) == 0,
          at + "scalar indexer scores bitwise identical to BF16 pool");
    if (backend.capabilities().appleGpuFamily >= 10) {
      CommandGraph naxGraph;
      ops::LatentIndex::addScores(naxGraph, qBuffer, weightBuffer, paged, positionBuffer, fromPages, indexHeads, groups,
                                  groups, ratio, 1.0f / 64, rows, true);
      ops::LatentIndex::addScores(naxGraph, qBuffer, weightBuffer, indexKeyBuffer, positionBuffer, fromPool, indexHeads,
                                  groups, groups, ratio, 1.0f / 64, rows, true);
      run(backend, naxGraph);
      check(std::memcmp(fromPages.contents(), fromPool.contents(), uint64_t{rows} * groups * 4) == 0,
            at + "NAX indexer scores bitwise identical to BF16 pool");

      constexpr uint32_t kBlock = 8, kKeptStride = 12, kScoreStride = kBlock * kKeptStride;
      std::vector<uint32_t> kept(size_t(rows) * kKeptStride, LATENT_INDEX_NONE);
      for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t maxBlk = (std::min(groups, (positions[r] + 1) / ratio) + kBlock - 1) / kBlock;
        for (uint32_t j = 0; j < std::min(kKeptStride, maxBlk); ++j) kept[size_t(r) * kKeptStride + j] = j;
      }
      MetalBuffer keptBuf = upload(backend, kept);
      MetalBuffer keptPages = scratch(backend, uint64_t{rows} * kScoreStride * 4),
                  keptPool = scratch(backend, uint64_t{rows} * kScoreStride * 4);
      CommandGraph keptGraph;
      ops::LatentIndex::addScoresKept(keptGraph, qBuffer, weightBuffer, paged, positionBuffer, keptBuf, keptPages,
                                      indexHeads, groups, kKeptStride, kBlock, kScoreStride, ratio, 1.0f / 64, rows);
      ops::LatentIndex::addScoresKept(keptGraph, qBuffer, weightBuffer, indexKeyBuffer, positionBuffer, keptBuf,
                                      keptPool, indexHeads, groups, kKeptStride, kBlock, kScoreStride, ratio, 1.0f / 64,
                                      rows);
      run(backend, keptGraph);
      check(std::memcmp(keptPages.contents(), keptPool.contents(), uint64_t{rows} * kScoreStride * 4) == 0,
            at + "NAX kept-block indexer scores bitwise identical to BF16 pool");
    }
  }

  // 隐注意力逐比特校验：覆盖标量/MMA、NAX 双 BF16、NAX 单遍 FP16 及多道合并路径。
  std::vector<uint32_t> selected(size_t(rows) * topK, LATENT_INDEX_NONE);
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t reachable = (committed + r + 1) / ratio, count = std::min(reachable, topK);
    for (uint32_t i = 0; i < count; ++i) selected[size_t(r) * topK + i] = i;
  }
  MetalBuffer selectedBuffer = upload(backend, selected), indices = scratch(backend, uint64_t{rows} * keyStride * 4),
              counts = scratch(backend, rows * 4);
  {
    CommandGraph graph;
    ops::LatentAttention::addKeys(graph, positionBuffer, selectedBuffer, indices, counts,
                                  {kWindow, kWindow, committed, ratio}, topK, keyStride, rows);
    run(backend, graph);
  }
  const std::vector<uint16_t> latents = download<uint16_t>(latentBuffer, size_t(groups) * kLatent);
  const std::vector<uint16_t> ring = bf16Randoms(size_t(kWindow) * kLatent, 1.0f),
                              step = bf16Randoms(size_t(rows) * kLatent, 1.0f),
                              q = bf16Randoms(size_t(rows) * kHeads * kLatent, 1.0f);
  std::vector<uint16_t> window(ring), pool(size_t(end) * kLatent, 0);
  window.insert(window.end(), step.begin(), step.end());
  for (uint32_t g = 0; g < groups; ++g)
    std::copy_n(latents.begin() + size_t(g) * kLatent, kLatent, pool.begin() + size_t((g + 1) * ratio - 1) * kLatent);
  const std::vector<float> sinks = randoms(rng, kHeads, 2.0f);
  MetalBuffer ringBuffer = upload(backend, ring), stepBuffer = upload(backend, step), qBuffer = upload(backend, q),
              windowBuffer = upload(backend, window), poolBuffer = upload(backend, pool),
              sinkBuffer = upload(backend, sinks);
  const uint64_t outBytes = uint64_t{rows} * kHeads * kLatent * 4;
  const float scale = 1.0f / std::sqrt(float(kLatent));
  const uint64_t partBytes = ops::LatentAttention::partBytes(kHeads, rows);
  const auto runAttnCompare = [&](bool nax, bool fp16, const std::string &label) {
    setenv("SPLASH_DS41_LATENT_VALUES_FP16", fp16 ? "1" : "0", 1);
    MetalBuffer fromPages = scratch(backend, outBytes), fromPools = scratch(backend, outBytes);
    CommandGraph graph;
    ops::LatentAttention::add(graph, qBuffer, {stepBuffer, ringBuffer, kWindow}, {{}, table, extents.layer(1), true},
                              indices, counts, sinkBuffer, scratch(backend, uint64_t{rows} * kHeads * keyStride * 4),
                              partBytes ? scratch(backend, partBytes) : MetalBuffer{}, fromPages, kHeads, keyStride,
                              scale, rows, nax);
    ops::LatentAttention::add(graph, qBuffer, windowBuffer, poolBuffer, indices, counts, sinkBuffer,
                              scratch(backend, uint64_t{rows} * kHeads * keyStride * 4),
                              partBytes ? scratch(backend, partBytes) : MetalBuffer{}, fromPools, kHeads, keyStride,
                              scale, rows, nax);
    run(backend, graph);
    unsetenv("SPLASH_DS41_LATENT_VALUES_FP16");
    check(std::memcmp(fromPages.contents(), fromPools.contents(), outBytes) == 0,
          at + label + " bitwise identical to BF16 pool");
  };
  runAttnCompare(false, false, "latent attention (scalar/mma)");
  if (backend.capabilities().appleGpuFamily >= 10) {
    runAttnCompare(true, false, "latent attention (NAX dual-bf16)");
    runAttnCompare(true, true, "latent attention (NAX fp16)");
    // 多道合并 FP4 分页 NAX 逐比特校验（2 道）。
    for (bool fp16 : {false, true}) {
      setenv("SPLASH_DS41_LATENT_VALUES_FP16", fp16 ? "1" : "0", 1);
      std::vector<uint16_t> q2(q);
      q2.insert(q2.end(), q.begin(), q.end());
      std::vector<uint16_t> step2(step);
      step2.insert(step2.end(), step.begin(), step.end());
      std::vector<uint32_t> idx2 = download<uint32_t>(indices, size_t(rows) * keyStride);
      idx2.insert(idx2.end(), idx2.begin(), idx2.end());
      std::vector<uint32_t> cnt2 = download<uint32_t>(counts, rows);
      cnt2.insert(cnt2.end(), cnt2.begin(), cnt2.end());
      MetalBuffer q2Buf = upload(backend, q2), step2Buf = upload(backend, step2), idx2Buf = upload(backend, idx2),
                  cnt2Buf = upload(backend, cnt2);
      MetalBuffer outBatched = scratch(backend, outBytes * 2), outRef = scratch(backend, outBytes * 2);
      MetalBuffer batchParts = scratch(backend, uint64_t{LATENT_ATTENTION_NAX_PART_SLOTS} * kHeads * kLatent * 4);
      std::array<MetalBuffer, 2> rings{ringBuffer, ringBuffer}, tables{table, table}, pools2{poolBuffer, poolBuffer};
      CommandGraph graph;
      ops::LatentAttention::addBatched(
          graph, q2Buf,
          {.step = step2Buf,
           .rings = rings,
           .compressed = tables,
           .ringSlots = kWindow,
           .laneRows = rows,
           .paged = true,
           .packedFp4 = true,
           .kv = extents.layer(1)},
          idx2Buf, cnt2Buf, sinkBuffer, scratch(backend, uint64_t{rows * 2} * kHeads * keyStride * 4), outBatched,
          kHeads, keyStride, scale, batchParts);
      ops::LatentAttention::addBatched(
          graph, q2Buf,
          {.step = step2Buf,
           .rings = rings,
           .compressed = pools2,
           .ringSlots = kWindow,
           .laneRows = rows,
           .paged = false,
           .packedFp4 = false,
           .kv = {}},
          idx2Buf, cnt2Buf, sinkBuffer, scratch(backend, uint64_t{rows * 2} * kHeads * keyStride * 4), outRef,
          kHeads, keyStride, scale, batchParts);
      run(backend, graph);
      unsetenv("SPLASH_DS41_LATENT_VALUES_FP16");
      const bool ok = std::memcmp(outBatched.contents(), outRef.contents(), outBytes * 2) == 0;
      check(ok, at + std::string("batched NAX ") + (fp16 ? "fp16" : "dual-bf16") + " bitwise identical to BF16 pool");
    }
  }
}

// Each row's top k of `scores` (rows of `stride`, the first `count` read) as
// the reference takes them: by descending score, the lower index first among
// equal ones (a stable argsort), above -inf, ascending, then the none mark.
std::vector<uint32_t> topReference(const std::vector<float> &scores, uint32_t stride, uint32_t count, uint32_t k,
                                   uint32_t row) {
  std::vector<uint32_t> order;
  for (uint32_t i = 0; i < count; ++i)
    if (scores[size_t(row) * stride + i] > -INFINITY) order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return scores[size_t(row) * stride + a] > scores[size_t(row) * stride + b];
  });
  if (order.size() > k) order.resize(k);
  std::sort(order.begin(), order.end());
  order.resize(k, LATENT_INDEX_NONE);
  return order;
}

void selectTest(MetalBackend &backend) {
  // Scores of few values, so the k-th often has equals; some rows mostly
  // -inf, one with fewer live scores than k; negative scores too.
  constexpr uint32_t count = 20000, stride = 20480, k = 512;
  const std::vector<uint32_t> live{count, 300, count, 7000};
  const uint32_t rows = uint32_t(live.size());
  std::mt19937 rng(43);
  std::vector<float> scores(size_t(rows) * stride, -INFINITY);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t i = 0; i < count; ++i)
      if (rng() % count < live[r]) scores[size_t(r) * stride + i] = float(int(rng() % 41) - 20) * 0.25f;
  MetalBuffer scoreBuffer = upload(backend, scores);
  MetalBuffer selected = scratch(backend, uint64_t{rows} * k * sizeof(uint32_t));
  CommandGraph graph;
  ops::LatentIndex::addSelect(graph, scoreBuffer, selected, count, k, stride, k, rows);
  run(backend, graph);
  const std::vector<uint32_t> got = download<uint32_t>(selected, size_t(rows) * k);
  bool same = true;
  for (uint32_t r = 0; r < rows; ++r) {
    const std::vector<uint32_t> want = topReference(scores, stride, count, k, r);
    same = same && std::equal(want.begin(), want.end(), got.begin() + size_t(r) * k);
  }
  check(same, "top-512 selection of 20000 scores with many equal ones: the reference's groups, ascending");
}

// The candidate blocks of rows at `positions` of `groups` groups of `ratio`
// tokens: each row's highest score of each block of `block` groups, its top
// `keep` blocks and its scores kept to them, the block scores in the scratch
// of pieces of up to `tile` rows (ops::LatentIndex::blockBytes).
void candidateTest(MetalBackend &backend, uint32_t groups, uint32_t stride, uint32_t block, uint32_t keep,
                   uint32_t ratio, const std::vector<uint32_t> &positions, uint32_t tile) {
  const uint32_t blocks = (groups + block - 1) / block;
  const uint32_t rows = uint32_t(positions.size());
  std::mt19937 rng(47);
  std::vector<float> scores(size_t(rows) * stride);
  for (float &s : scores) s = float(int(rng() % 200)) * 0.125f;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t g = std::min(groups, (positions[r] + 1) / ratio); g < stride; ++g)
      scores[size_t(r) * stride + g] = -INFINITY;
  MetalBuffer scoreBuffer = upload(backend, scores), positionBuffer = upload(backend, positions);
  MetalBuffer blockScores = scratch(backend, ops::LatentIndex::blockBytes(block, tile));
  MetalBuffer kept = scratch(backend, uint64_t{rows} * keep * sizeof(uint32_t));
  CommandGraph graph;
  ops::LatentIndex::addBlocks(graph, scoreBuffer, positionBuffer, blockScores, groups, stride, block, ratio, rows);
  ops::LatentIndex::addSelect(graph, blockScores, kept, blocks, keep, blocks, keep, rows);
  ops::LatentIndex::addMask(graph, scoreBuffer, kept, groups, stride, block, keep, rows);
  run(backend, graph);
  const std::vector<float> gotBlocks = download<float>(blockScores, size_t(rows) * blocks);
  const std::vector<uint32_t> gotKept = download<uint32_t>(kept, size_t(rows) * keep);
  const std::vector<float> gotScores = download<float>(scoreBuffer, size_t(rows) * stride);
  bool blocksRight = true, keptRight = true, maskRight = true;
  std::vector<float> wantBlocks(size_t(rows) * blocks, -INFINITY);
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t reachable = std::min(groups, (positions[r] + 1) / ratio);
    for (uint32_t g = 0; g < reachable; ++g)
      wantBlocks[size_t(r) * blocks + g / block] =
          std::max(wantBlocks[size_t(r) * blocks + g / block], scores[size_t(r) * stride + g]);
    if (reachable) wantBlocks[size_t(r) * blocks + (reachable - 1) / block] = INFINITY;
    for (uint32_t b = 0; b < blocks; ++b)
      blocksRight = blocksRight && gotBlocks[size_t(r) * blocks + b] == wantBlocks[size_t(r) * blocks + b];
    const std::vector<uint32_t> want = topReference(wantBlocks, blocks, blocks, keep, r);
    keptRight = keptRight && std::equal(want.begin(), want.end(), gotKept.begin() + size_t(r) * keep);
    std::vector<bool> inKept(blocks);
    for (const uint32_t b : want)
      if (b != LATENT_INDEX_NONE) inKept[b] = true;
    for (uint32_t g = 0; g < groups; ++g) {
      const float expected = inKept[g / block] ? scores[size_t(r) * stride + g] : -INFINITY;
      maskRight = maskRight && gotScores[size_t(r) * stride + g] == expected;
    }
  }
  const std::string at = "candidate blocks of " + std::to_string(groups) + " groups: ";
  check(blocksRight, at + "each block's highest score, the last reached block +inf");
  check(keptRight, at + "the top " + std::to_string(keep) + " blocks, the lower among equal scores");
  check(maskRight, at + "a later layer's scores kept to the kept blocks");
}

// The reference's engram_hashes of a sequence, with tables of DeepSeek's
// shape (2 layers of 4-grams, 8 heads) whose multipliers overflow int64
// (dev/tools/deepseek41_reference.py on random tables; the token map holds
// the sequence's ids alone).
constexpr std::array<int64_t, 8> kEngramMultipliers{
    1769655988976616416, 3516042887798735572, 3247077371564470436,
    937296870971958950, 2828805267852691130, 3872124906513254192,
    4596580183478664977, 3579363423271359924};
constexpr std::array<int64_t, 48> kEngramPrimes{
    384006161, 384005161, 384004161, 384003161, 384002161, 384001161,
    384000161, 383999161, 383998161, 383997161, 383996161, 383995161,
    383994161, 383993161, 383992161, 383991161, 383990161, 383989161,
    383988161, 383987161, 383986161, 383985161, 383984161, 383983161,
    384016663, 384015666, 384014669, 384013672, 384012675, 384011678,
    384010681, 384009684, 384008687, 384007690, 384006693, 384005696,
    384004699, 384003702, 384002705, 384001708, 384000711, 383999714,
    383998717, 383997720, 383996723, 383995726, 383994729, 383993732};
constexpr std::array<int64_t, 48> kEngramOffsets{
    0, 1000003, 2000006, 3000009, 4000012, 5000015,
    6000018, 7000021, 8000024, 9000027, 10000030, 11000033,
    12000036, 13000039, 14000042, 15000045, 16000048, 17000051,
    18000054, 19000057, 20000060, 21000063, 22000066, 23000069,
    0, 999983, 1999966, 2999949, 3999932, 4999915,
    5999898, 6999881, 7999864, 8999847, 9999830, 10999813,
    11999796, 12999779, 13999762, 14999745, 15999728, 16999711,
    17999694, 18999677, 19999660, 20999643, 21999626, 22999609};
constexpr std::array<uint32_t, 8> kEngramTokens{
    0, 2, 128799, 5, 129279, 77,
    77, 1};
constexpr std::array<int32_t, 8> kEngramMapped{
    66469, 2244, 37655, 51064, 89054, 14768,
    14768, 79769};
constexpr std::array<uint32_t, 384> kEngramRows{
    12791501, 305834875, 247652088, 222249301, 229626514, 269783727,
    342720940, 64438992, 217177000, 95052986, 323919133, 135782119,
    298633266, 44483252, 141319399, 205147546, 79354980, 139539822,
    163726664, 151915506, 104106348, 404284351, 284478193, 128674035,
    146828700, 34089793, 315507039, 223050103, 140734651, 68560683,
    6528199, 338646883, 369791549, 203260405, 71594351, 358799083,
    296862212, 269790431, 277583740, 320242139, 278377932, 75096893,
    326047239, 263230539, 270646507, 348295143, 112181718, 330296687,
    135461734, 203145159, 288624584, 7896848, 128969273, 267837698,
    40501962, 214963387, 183860228, 22080061, 226236055, 28334888,
    196367882, 346338876, 94255709, 208103703, 248930704, 291650352,
    311480000, 308419648, 282469296, 233628944, 161898592, 67278240,
    255515097, 12442451, 270633668, 262058413, 370732352, 212643807,
    171806450, 248220281, 19307690, 370790975, 33071730, 158173025,
    362087170, 260810463, 238348600, 294701581, 311312826, 179651907,
    104855880, 86924745, 125858502, 221657151, 374320692, 199855393,
    207170009, 140364927, 52529845, 327667924, 197771842, 46845760,
    258889839, 65902757, 74992642, 28651223, 304509965, 134575546,
    286839288, 377305030, 21980611, 372842514, 392788576, 93584326,
    121514237, 92588148, 390792220, 248153131, 48658042, 176290114,
    196900138, 148479261, 204607792, 365285731, 246500403, 232266477,
    322583953, 133443147, 153243297, 163492738, 105846479, 364310216,
    170871560, 293540906, 348312558, 335186516, 349113357, 165139962,
    320184632, 46248936, 111329311, 131427040, 106542123, 36674560,
    96211027, 38868027, 248175188, 340126349, 314721510, 171960671,
    295843993, 302369315, 264339253, 389386041, 248066668, 224379295,
    318323922, 145907388, 91124854, 153976320, 158572183, 233163374,
    341938565, 100910595, 278054786, 105397816, 350911007, 246625037,
    61651757, 31913367, 309410676, 126113349, 250049727, 297205141,
    267579591, 161173077, 349754094, 41487905, 17558319, 277962345,
    54687594, 115744461, 77127250, 322837669, 104236443, 130078993,
    129640623, 102921333, 49921123, 354635719, 249072672, 117228705,
    12934616, 218920258, 91303739, 14091220, 371284862, 10878182,
    84877663, 209281144, 382115037, 35606774, 73706672, 112416570,
    151736468, 191666366, 232206264, 273356162, 212371172, 173887060,
    140832948, 113208836, 91014724, 74250612, 62916500, 57012388,
    99356398, 1764927, 203315509, 319991481, 351792843, 298719595,
    160771737, 321958953, 115325877, 162765122, 274853835, 67586320,
    308974966, 231009378, 217695252, 269032588, 177645030, 226300406,
    314929500, 59534592, 228112119, 52667638, 301193598, 205699544,
    60785795, 32484862, 287740090, 58542157, 112898385, 66804613,
    304261002, 57266230, 68873125, 296027970, 166542654, 64415338,
    373640183, 326227867, 306173551, 313477235, 225661578, 285541680,
    42115621, 263360723, 181301664, 179926605, 259235546, 35245326,
    206667410, 321169251, 318240444, 197880989, 344103561, 372893491,
    284250779, 78175425, 219718613, 238727095, 172454191, 20899901,
    168068924, 229954567, 206556830, 97875713, 244034368, 243850783,
    201964682, 118376065, 377081655, 210087009, 385384576, 134983901,
    8279358, 366159968, 56658256, 231789705, 123546993, 115934281,
    208951569, 18599696, 339697641, 233735369, 76323097, 251455986,
    375136875, 63372603, 84150492, 53476381, 66925189, 219642236,
    73563122, 396665169, 36986894, 146489780, 341186666, 237094391,
    258269342, 251396935, 313161996, 59550853, 258591847, 142258631,
    94564877, 115510585, 251011600, 29662671, 151238053, 231729059,
    271135689, 269457943, 226695821, 142849323, 263303613, 169882673,
    338680888, 385697547, 310932650, 114386197, 180052917, 123936087,
    259973417, 17919215, 70679174, 34247133, 292625253, 77808212,
    157799332, 148596452, 339633148, 201862635, 99204122, 31657609,
    383217257, 385893744, 39690070, 112591557, 48780735, 28721364,
    338518154, 210193783, 27737412, 175134202, 268396992, 307525782,
    210060949, 9012763, 313605270, 355808135, 135624349, 37068581,
    60140831, 204841099, 363778366, 199135961, 314732489, 326559263,
    234616283, 38903549, 123423766, 104172235, 328849571, 277402003,
    289886063, 366301751, 122652344, 326932285, 211149125, 159299587};

void engramHashTest() {
  std::vector<int32_t> tokenMap(129280, 0);
  for (size_t i = 0; i < kEngramTokens.size(); ++i) tokenMap[kEngramTokens[i]] = kEngramMapped[i];
  const splash::model::EngramHashTables tables{tokenMap, kEngramMultipliers, kEngramPrimes, kEngramOffsets, 2, 4, 8,
                                               2};
  bool same = true;
  for (uint64_t position = 0; position < kEngramTokens.size(); ++position) {
    std::array<uint32_t, 48> rows{};
    splash::model::engramRows(tables, kEngramTokens, position, rows.data());
    same = same && std::equal(rows.begin(), rows.end(), kEngramRows.begin() + position * 48);
  }
  check(same, "Engram hash: each token's 48 rows the reference's, from the sequence's start on");
}

// 功能：校验候选块直算 NAX 索引器 + 紧凑选优 + 回映（addScoresKept + addSelect + addRemapKept）与全量 NAX 打分 +
//      addMask + addSelect 在含平局、因果截断及尾部 LATENT_INDEX_NONE 场景下的结果完全位级一致。
// 参数：backend 已初始化的 Metal 后端。
// 返回值：无（通过 check() 汇报结果）。
void keptIndexScoresTest(MetalBackend &backend) {
  constexpr uint32_t kRows = 6, kHeads = 32, kGroups = 2048, kBlock = 8, kKeptStride = 40, kTopK = 64, kRatio = 1;
  constexpr uint32_t kKeptGroups = kKeptStride * kBlock;
  std::mt19937 rng(707);
  std::vector<uint16_t> q(size_t(kRows) * kHeads * LATENT_INDEX_DIM);
  std::vector<float> weights(size_t(kRows) * kHeads);
  std::vector<uint16_t> keys(size_t(kGroups) * LATENT_INDEX_DIM);
  for (uint16_t &v : q) v = bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng));
  for (float &v : weights) v = std::uniform_real_distribution<float>(0.1f, 2.0f)(rng);
  for (uint16_t &v : keys) v = bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng));
  // 故意复制若干组键以构造精确平局，校验平局下标打破顺序一致。
  for (uint32_t d = 0; d < LATENT_INDEX_DIM; ++d) {
    keys[size_t(35) * LATENT_INDEX_DIM + d] = keys[size_t(34) * LATENT_INDEX_DIM + d];
    keys[size_t(120) * LATENT_INDEX_DIM + d] = keys[size_t(34) * LATENT_INDEX_DIM + d];
  }
  const std::vector<uint32_t> positions{0u, 15u, 130u, 900u, 1500u, 2047u};
  std::vector<uint32_t> kept(size_t(kRows) * kKeptStride, LATENT_INDEX_NONE);
  for (uint32_t r = 0; r < kRows; ++r) {
    const uint32_t maxBlocks = (std::min(kGroups, positions[r] + 1u) + kBlock - 1u) / kBlock;
    const uint32_t count = std::min(maxBlocks, r == 1 ? 2u : kKeptStride);
    std::vector<uint32_t> pool(maxBlocks);
    std::iota(pool.begin(), pool.end(), 0u);
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize(count);
    std::sort(pool.begin(), pool.end());
    for (uint32_t i = 0; i < count; ++i) kept[size_t(r) * kKeptStride + i] = pool[i];
  }
  const float scale = 1.0f / std::sqrt(float(LATENT_INDEX_DIM)) / std::sqrt(float(kHeads));
  MetalBuffer qBuf = upload(backend, q), wBuf = upload(backend, weights), kBuf = upload(backend, keys),
              posBuf = upload(backend, positions), keptBuf = upload(backend, kept);
  MetalBuffer refScores = scratch(backend, uint64_t{kRows} * kGroups * sizeof(float));
  MetalBuffer refSel = scratch(backend, uint64_t{kRows} * kTopK * sizeof(uint32_t));
  MetalBuffer keptScores = scratch(backend, uint64_t{kRows} * kKeptGroups * sizeof(float));
  MetalBuffer keptSel = scratch(backend, uint64_t{kRows} * kTopK * sizeof(uint32_t));
  CommandGraph refGraph;
  ops::LatentIndex::addScores(refGraph, qBuf, wBuf, kBuf, posBuf, refScores, kHeads, kGroups, kGroups, kRatio, scale,
                              kRows, true);
  ops::LatentIndex::addMask(refGraph, refScores, keptBuf, kGroups, kGroups, kBlock, kKeptStride, kRows);
  ops::LatentIndex::addSelect(refGraph, refScores, refSel, kGroups, kTopK, kGroups, kTopK, kRows);
  run(backend, refGraph);
  CommandGraph keptGraph;
  ops::LatentIndex::addScoresKept(keptGraph, qBuf, wBuf, kBuf, posBuf, keptBuf, keptScores, kHeads, kGroups,
                                  kKeptStride, kBlock, kKeptGroups, kRatio, scale, kRows);
  ops::LatentIndex::addSelect(keptGraph, keptScores, keptSel, kKeptGroups, kTopK, kKeptGroups, kTopK, kRows);
  ops::LatentIndex::addRemapKept(keptGraph, keptSel, keptBuf, kTopK, kTopK, kKeptStride, kBlock, kRows);
  run(backend, keptGraph);
  const auto gotRef = download<uint32_t>(refSel, size_t(kRows) * kTopK);
  const auto gotKept = download<uint32_t>(keptSel, size_t(kRows) * kTopK);
  check(gotRef == gotKept,
        "kept-block NAX indexer + select + remap: bitwise identical top-K groups to full NAX + mask + select");
}

// Two half-ULP head contributions round away separately, but change the selected key when added first.
void indexScoresHeadOrderTest(MetalBackend &backend) {
  constexpr uint32_t heads = LATENT_INDEX_NAX_HEADS, dim = LATENT_INDEX_DIM, groups = 2;
  std::vector<uint16_t> q(heads * dim), keys(groups * dim);
  q[0] = q[16 * dim + 1] = q[17 * dim + 1] = bf16(1.0f);
  keys[0] = keys[dim] = keys[dim + 1] = bf16(1.0f);
  std::vector<float> weights(heads);
  weights[0] = 1.0f;
  weights[16] = weights[17] = 0x1p-24f;
  const auto query = upload(backend, q), key = upload(backend, keys), weight = upload(backend, weights);
  const auto positions = upload(backend, std::vector<uint32_t>{groups - 1});
  const auto kept = upload(backend, std::vector<uint32_t>{0});
  const auto fullScores = scratch(backend, groups * sizeof(float));
  const auto keptScores = scratch(backend, groups * sizeof(float));
  const auto selection = scratch(backend, sizeof(uint32_t));
  CommandGraph graph;
  ops::LatentIndex::addScores(graph, query, weight, key, positions, fullScores, heads, groups, groups, 1, 1.0f, 1, true);
  ops::LatentIndex::addScoresKept(graph, query, weight, key, positions, kept, keptScores, heads, groups, 1, groups,
                                 groups, 1, 1.0f, 1);
  ops::LatentIndex::addSelect(graph, keptScores, selection, groups, 1, groups, 1, 1);
  run(backend, graph);
  const std::vector<float> expected{1.0f, 1.0f};
  check(download<float>(fullScores, groups) == expected, "full NAX indexer preserves sequential head rounding");
  check(download<float>(keptScores, groups) == expected, "kept NAX indexer preserves sequential head rounding");
  check(download<uint32_t>(selection, 1).front() == 0, "NAX indexer keeps the lower key when head rounding ties");
}

// 功能：穷举校验 ds4 E4M3+E8M0 264 字节 Engram 查表核函数的全部 256*256 (scale, code) 编码对，确认与 ds4_engram.c 位级一致。
// 参数：backend 已初始化的 Metal 后端。
// 返回值：无（通过 check() 汇报结果）。
void engramGatherE4m3Test(MetalBackend &backend) {
  constexpr uint32_t kDim = 256, kRowBytes = 264, kTableRows = 256;
  std::vector<uint8_t> table(kTableRows * kRowBytes, 0);
  for (uint32_t scale = 0; scale < kTableRows; ++scale) {
    uint8_t *row = table.data() + size_t(scale) * kRowBytes;
    for (uint32_t code = 0; code < kDim; ++code) row[code] = static_cast<uint8_t>(code);
    for (uint32_t g = 0; g < kDim / 32; ++g) row[kDim + g] = static_cast<uint8_t>(scale);
  }
  std::vector<uint32_t> indices(kTableRows);
  for (uint32_t i = 0; i < kTableRows; ++i) indices[i] = kTableRows - 1 - i;
  MetalBuffer indexBuf = upload(backend, indices);
  MetalBuffer tableBuf = upload(backend, table);
  MetalBuffer outBuf = scratch(backend, uint64_t{kTableRows} * kDim * sizeof(uint16_t));
  CommandGraph graph;
  ops::Engram::addGatherE4m3(graph, indexBuf, tableBuf, outBuf, kTableRows, kDim, kRowBytes);
  run(backend, graph);
  const auto *got = static_cast<const uint16_t *>(outBuf.contents());
  uint32_t mismatches = 0;
  for (uint32_t i = 0; i < kTableRows; ++i) {
    const uint32_t scale = indices[i];
    for (uint32_t code = 0; code < kDim; ++code) {
      uint16_t expected = 0;
      if ((code & 127u) != 127u && scale != 255u) {
        const uint32_t exp = (code >> 3) & 15u, mant = code & 7u;
        float val = exp ? std::ldexp(float(8u + mant), int(exp) - 10) : std::ldexp(float(mant), -9);
        if (code & 128u) val = -val;
        val = std::ldexp(val, int(scale) - 127);
        uint32_t bits = 0;
        std::memcpy(&bits, &val, sizeof(bits));
        bits = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
        if ((bits & 0x7F800000u) == 0x7F800000u) continue; // overflow to inf in bf16; skip non-finite
        expected = static_cast<uint16_t>(bits >> 16);
      }
      if (got[size_t(i) * kDim + code] != expected) ++mismatches;
    }
  }
  check(mismatches == 0, "Engram E4M3+E8M0 gather: all finite (scale, code) pairs bit-exact against ds4_engram.c");
}

// 功能：校验双阶段 CommandGraph::host(..., beside, writes) 异步重叠暂存两张 Engram 表（模拟第 1 层与第 14 层）
//      在 Metal 真实执行与 Awake 自旋调度下无缓存行冲突，且输出与同步单次暂存完全位级一致。
// 参数：backend 已初始化的 Metal 后端。
// 返回值：无（通过 check() 汇报结果）。
void engramOverlapTest(MetalBackend &backend) {
  constexpr uint32_t kDim = 256, kRowBytes = 264, kPerTable = 64, kTables = 2;
  constexpr uint32_t kTotalTableRows = 1024;
  std::mt19937 rng(20261204);
  std::vector<uint8_t> disk(size_t(kTotalTableRows) * kRowBytes);
  for (uint8_t &b : disk) b = static_cast<uint8_t>(rng() & 0x7Eu);
  std::vector<uint32_t> ids(size_t(kTables) * kPerTable);
  for (uint32_t i = 0; i < kPerTable; ++i) {
    ids[i] = (i * 7u) % 512u;
    ids[kPerTable + i] = 512u + ((i * 11u) % 512u);
  }
  const auto stageCpu = [&](std::span<const uint32_t> reqIds, uint8_t *staging, uint32_t *slots) {
    for (size_t i = 0; i < reqIds.size(); ++i) {
      std::memcpy(staging + i * kRowBytes, disk.data() + size_t(reqIds[i]) * kRowBytes, kRowBytes);
      slots[i] = static_cast<uint32_t>(i);
    }
  };
  MetalBuffer idsBuf = upload(backend, ids);
  MetalBuffer slotsSync = scratch(backend, ids.size() * sizeof(uint32_t));
  MetalBuffer stagingSync = scratch(backend, ids.size() * kRowBytes);
  MetalBuffer outSync0 = scratch(backend, uint64_t{kPerTable} * kDim * sizeof(uint16_t));
  MetalBuffer outSync1 = scratch(backend, uint64_t{kPerTable} * kDim * sizeof(uint16_t));
  {
    CommandGraph syncGraph;
    syncGraph.host(
        [&] {
          stageCpu({static_cast<const uint32_t *>(idsBuf.contents()), ids.size()},
                   static_cast<uint8_t *>(stagingSync.contents()), static_cast<uint32_t *>(slotsSync.contents()));
        },
        {}, splash::metal::HostStepGpu::Awake);
    ops::Engram::addGatherE4m3(syncGraph, backend.view(slotsSync, 0, kPerTable * sizeof(uint32_t)), stagingSync,
                               outSync0, kPerTable, kDim, kRowBytes);
    ops::Engram::addGatherE4m3(syncGraph, backend.view(slotsSync, kPerTable * sizeof(uint32_t), kPerTable * sizeof(uint32_t)),
                               stagingSync, outSync1, kPerTable, kDim, kRowBytes);
    run(backend, syncGraph);
  }
  MetalBuffer slotsOv = scratch(backend, ids.size() * sizeof(uint32_t));
  MetalBuffer stagingOv = scratch(backend, ids.size() * kRowBytes);
  MetalBuffer outOv0 = scratch(backend, uint64_t{kPerTable} * kDim * sizeof(uint16_t));
  MetalBuffer outOv1 = scratch(backend, uint64_t{kPerTable} * kDim * sizeof(uint16_t));
  std::vector<uint16_t> dummyHidden(kHidden, bf16(0.5f));
  MetalBuffer hiddenBuf = upload(backend, dummyHidden);
  MetalBuffer streamsBuf = scratch(backend, uint64_t{kWidth} * sizeof(float));
  {
    CommandGraph ovGraph;
    // 前置轻量派发模拟 addLaneRows + engram_hash，在 CB0 完成后触发主机步 0。
    ops::ManifoldHyperConnection::addInit(ovGraph, hiddenBuf, streamsBuf, kShape, 1);
    const std::vector<MetalBuffer> writes{slotsOv, stagingOv};
    ovGraph.host(
        [&] {
          stageCpu({static_cast<const uint32_t *>(idsBuf.contents()), kPerTable},
                   static_cast<uint8_t *>(stagingOv.contents()), static_cast<uint32_t *>(slotsOv.contents()));
        },
        {}, splash::metal::HostStepGpu::Awake, {},
        [&] { ops::ManifoldHyperConnection::addInit(ovGraph, hiddenBuf, streamsBuf, kShape, 1); }, writes);
    ops::Engram::addGatherE4m3(ovGraph, backend.view(slotsOv, 0, kPerTable * sizeof(uint32_t)), stagingOv, outOv0,
                               kPerTable, kDim, kRowBytes);
    ovGraph.host(
        [&] {
          stageCpu({static_cast<const uint32_t *>(idsBuf.contents()) + kPerTable, kPerTable},
                   static_cast<uint8_t *>(stagingOv.contents()),
                   static_cast<uint32_t *>(slotsOv.contents()) + kPerTable);
        },
        {}, splash::metal::HostStepGpu::Awake, {},
        [&] {
          for (uint32_t layer = 0; layer < 4; ++layer)
            ops::ManifoldHyperConnection::addInit(ovGraph, hiddenBuf, streamsBuf, kShape, 1);
        },
        writes);
    ops::Engram::addGatherE4m3(ovGraph,
                               backend.view(slotsOv, kPerTable * sizeof(uint32_t), kPerTable * sizeof(uint32_t)),
                               stagingOv, outOv1, kPerTable, kDim, kRowBytes);
    run(backend, ovGraph);
  }
  const auto sync0 = download<uint16_t>(outSync0, size_t(kPerTable) * kDim);
  const auto sync1 = download<uint16_t>(outSync1, size_t(kPerTable) * kDim);
  const auto ov0 = download<uint16_t>(outOv0, size_t(kPerTable) * kDim);
  const auto ov1 = download<uint16_t>(outOv1, size_t(kPerTable) * kDim);
  check(sync0 == ov0 && sync1 == ov1,
        "Engram two-stage overlapped host/beside staging: table 0 and table 1 gather bitwise identical to sync");
}

void engramGateTest(MetalBackend &backend, uint32_t rows) {
  std::mt19937 rng(53 + rows);
  std::vector<float> streams(size_t(rows) * kWidth);
  for (float &v : streams) v = std::normal_distribution<float>(0.0f, 1.5f)(rng);
  std::vector<uint16_t> kv(size_t(rows) * (kStreams + 1) * kHidden);
  for (uint16_t &v : kv) v = bf16(std::normal_distribution<float>(0.0f, 0.7f)(rng));
  std::vector<float> weights(size_t(kStreams) * kHidden);
  for (float &w : weights) w = f32(bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng))) *
                               f32(bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng)));
  MetalBuffer streamBuffer = upload(backend, streams), kvBuffer = upload(backend, kv),
              weightBuffer = upload(backend, weights);
  CommandGraph graph;
  ops::Engram::addGate(graph, streamBuffer, kvBuffer, weightBuffer, kHidden, kShape.normEpsilon, rows);
  run(backend, graph);
  const std::vector<float> got = download<float>(streamBuffer, size_t(rows) * kWidth);
  double worst = 0.0;
  for (uint32_t r = 0; r < rows; ++r) {
    const uint16_t *rowKv = kv.data() + size_t(r) * (kStreams + 1) * kHidden;
    for (uint32_t s = 0; s < kStreams; ++s) {
      const float *h = streams.data() + size_t(r) * kWidth + size_t(s) * kHidden;
      double hh = 0.0, kk = 0.0, dot = 0.0;
      for (uint32_t d = 0; d < kHidden; ++d) {
        const double key = f32(rowKv[size_t(s) * kHidden + d]);
        hh += double(h[d]) * h[d];
        kk += key * key;
        dot += double(h[d]) * weights[size_t(s) * kHidden + d] * key;
      }
      dot = dot / std::sqrt(hh / kHidden + kShape.normEpsilon) / std::sqrt(kk / kHidden + kShape.normEpsilon) /
            std::sqrt(double(kHidden));
      const double sign = (dot > 0) - (dot < 0);
      const double gate = sigmoid(sign * std::sqrt(std::max(std::fabs(dot), 1e-6)));
      for (uint32_t d = 0; d < kHidden; ++d) {
        const double value = f32(rowKv[size_t(kStreams) * kHidden + d]);
        const double want = h[d] + gate * value;
        const double error = std::fabs(got[size_t(r) * kWidth + size_t(s) * kHidden + d] - want) /
                             (std::fabs(h[d]) + std::fabs(gate * value) + 1e-30);
        worst = std::max(worst, error);
      }
    }
  }
  check(worst < 1e-5, "Engram gate, " + std::to_string(rows) + " rows: each stream plus its gated value within 1e-5 (" +
                          scientific(worst) + ")");
}

// The GPU time of one run of the dispatches `add` adds to a graph: the wall
// time of a command of `repeats` runs, less that of a command of one, over
// the runs between them.
template <class Add> double microseconds(MetalBackend &backend, Add add, uint32_t repeats = 21) {
  const auto time = [&](uint32_t runs) {
    CommandGraph graph;
    for (uint32_t i = 0; i < runs; ++i) add(graph);
    run(backend, graph);  // warm
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < 3; ++i) run(backend, graph);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / 3;
  };
  return (time(repeats) - time(1)) / (repeats - 1);
}

void bench(MetalBackend &backend) {
  std::mt19937 rng(1);
  const auto bf16Buffer = [&](size_t n) {
    std::vector<uint16_t> v(n);
    for (uint16_t &x : v) x = bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng));
    return upload(backend, v);
  };
  const auto floatBuffer = [&](size_t n, float scale) { return upload(backend, randoms(rng, n, scale)); };
  for (uint32_t rows : {1u, 6u, 8u, 16u, 64u, 256u, 1024u}) {
    const std::string at = std::to_string(rows) + (rows == 1 ? " row" : " rows");
    MetalBuffer streams = floatBuffer(size_t(rows) * kWidth, 1.0f), fn = floatBuffer(size_t(kMixes) * kWidth, 0.007f);
    MetalBuffer scale = upload(backend, std::vector<float>{0.8f, 1.3f, 0.6f}), base = floatBuffer(kMixes, 0.5f),
                norm = floatBuffer(kHidden, 1.0f), mixes = scratch(backend, uint64_t{rows} * kMixes * 4),
                input = scratch(backend, uint64_t{rows} * kHidden * 2), branch = bf16Buffer(size_t(rows) * kHidden),
                chunks = scratch(backend, ops::ManifoldHyperConnection::mixScratchBytes(kShape, rows));
    std::cout << "mhc mix, " << at << ": " << microseconds(backend, [&](CommandGraph &g) {
      ops::ManifoldHyperConnection::addMix(g, streams, fn, scale, base, chunks, mixes, kShape, rows);
    }) << " us\n";
    // The mix's passes alone.
    const ManifoldHyperParams mixParams{rows, kHidden, kShape.iterations, kShape.hcEpsilon, kShape.normEpsilon};
    std::cout << "  partial pass: " << microseconds(backend, [&](CommandGraph &g) {
      g.add("mhc_mix_partial", {streams, fn, chunks}, mixParams,
            {(rows + MHC_MIX_ROWS - 1) / MHC_MIX_ROWS, (kWidth + MHC_MIX_CHUNK - 1) / MHC_MIX_CHUNK, 1},
            {MHC_THREADS, 1, 1});
    }) << " us, finish pass: " << microseconds(backend, [&](CommandGraph &g) {
      g.add("mhc_mix_finish", {chunks, scale, base, mixes}, mixParams, {rows, 1, 1}, {32, 1, 1});
    }) << " us\n";
    std::cout << "mhc pre norm + post, " << at << ": " << microseconds(backend, [&](CommandGraph &g) {
      ops::ManifoldHyperConnection::addPreNorm(g, streams, mixes, norm, input, kShape, rows);
      ops::ManifoldHyperConnection::addPost(g, streams, branch, mixes, kShape, rows);
    }) << " us (pre: " << microseconds(backend, [&](CommandGraph &g) {
      ops::ManifoldHyperConnection::addPreNorm(g, streams, mixes, norm, input, kShape, rows);
    }) << " us, post: " << microseconds(backend, [&](CommandGraph &g) {
      ops::ManifoldHyperConnection::addPost(g, streams, branch, mixes, kShape, rows);
    }) << " us)\n";
    // Attention over a full window and selection.
    MetalBuffer q = bf16Buffer(size_t(rows) * kHeads * kLatent), window = bf16Buffer(size_t(kWindow) * kLatent),
                compressed = bf16Buffer(size_t(kCompressedPool) * kLatent), sinks = floatBuffer(kHeads, 1.0f);
    std::vector<uint32_t> indices(size_t(rows) * kKeyStride), counts(rows, kKeyStride);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t k = 0; k < kKeyStride; ++k)
        indices[size_t(r) * kKeyStride + k] = k < kWindow ? (k | LATENT_ATTENTION_WINDOW_KEY) : k * 3;
    MetalBuffer indexBuffer = upload(backend, indices), countBuffer = upload(backend, counts),
                scores = scratch(backend, uint64_t{rows} * kHeads * kKeyStride * 4),
                out = scratch(backend, uint64_t{rows} * kHeads * kLatent * 4);
    const uint32_t splits = ops::LatentAttention::splits(rows);
    MetalBuffer parts = splits > 1 ? scratch(backend, ops::LatentAttention::partBytes(kHeads, rows)) : out;
    std::cout << "latent attention over 640 keys, " << at << ": " << microseconds(backend, [&](CommandGraph &g) {
      ops::LatentAttention::add(g, q, window, compressed, indexBuffer, countBuffer, sinks, scores, parts, out, kHeads,
                                kKeyStride, 1.0f / std::sqrt(512.0f), rows,
                                backend.capabilities().appleGpuFamily >= 10);
    }) << " us\n";
    std::vector<uint32_t> positions(rows);
    for (uint32_t r = 0; r < rows; ++r) positions[r] = 70000 + r;
    MetalBuffer positionBuffer = upload(backend, positions), freqs = upload(backend, ropeFrequencies(true)),
                rotated = scratch(backend, uint64_t{rows} * kHeads * kLatent * 2);
    // The attention's passes alone.
    // Without a ring the window's latents stand in its binding, unread.
    const LatentAttentionParams params{rows, kHeads, kKeyStride, 1.0f / std::sqrt(512.0f), splits, 0, {}};
    std::cout << "  scores pass: " << microseconds(backend, [&](CommandGraph &g) {
      g.add("latent_attention_scores", {q, window, compressed, indexBuffer, countBuffer, scores, window}, params,
            {rows, (kKeyStride + LATENT_ATTENTION_KEY_BLOCK - 1) / LATENT_ATTENTION_KEY_BLOCK, 1},
            {LATENT_ATTENTION_THREADS, 1, 1});
    }) << " us, softmax pass: " << microseconds(backend, [&](CommandGraph &g) {
      g.add("latent_attention_softmax", {scores, countBuffer, sinks}, params, {rows, kHeads, 1}, {32, 1, 1});
    }) << " us, values pass: " << microseconds(backend, [&](CommandGraph &g) {
      g.add("latent_attention_values", {scores, window, compressed, indexBuffer, countBuffer, parts, window}, params,
            {rows, kHeads / LATENT_ATTENTION_HEAD_BLOCK, splits}, {LATENT_ATTENTION_VALUE_THREADS, 1, 1});
    }) << " us (" << splits << " parts)\n";
    std::cout << "query rotation (64 x 512), " << at << ": " << microseconds(backend, [&](CommandGraph &g) {
      ops::LatentRotation::add(g, q, false, norm, freqs, positionBuffer, rotated,
                               {64, 512, 32, false, ops::LatentRounding::None, false, 0.0f}, rows);
    }) << " us\n";
    std::cout << "output rotation back and FP8 (64 x 512), " << at << ": "
              << microseconds(backend, [&](CommandGraph &g) {
                   ops::LatentRotation::add(g, out, true, norm, freqs, positionBuffer, rotated,
                                            {64, 512, 32, true, ops::LatentRounding::Fp8, false, 0.0f}, rows);
                 })
              << " us\n";
    // 对比旧 16 次 RowCopy 路径与新零拷贝分组逆旋转 + 单次向量拼装路径开销。
    if (rows == 8u || rows == 64u || rows == 1024u) {
      constexpr uint32_t kGroups = 8, kTotalW = kHeads * kLatent, kGroupW = kTotalW / kGroups, kRank = 1024;
      MetalBuffer groupIn = scratch(backend, uint64_t{rows} * kGroupW * 2);
      MetalBuffer groupOut = scratch(backend, uint64_t{kGroups} * rows * kRank * 2);
      MetalBuffer joined = scratch(backend, uint64_t{rows} * kGroups * kRank * 2);
      const double oldUs = microseconds(backend, [&](CommandGraph &g) {
        ops::LatentRotation::add(g, out, true, norm, freqs, positionBuffer, rotated,
                                 {kHeads, kLatent, 32, true, ops::LatentRounding::Fp8, false, 0.0f}, rows);
        for (uint32_t grp = 0; grp < kGroups; ++grp) {
          ops::RowCopy::add(g, rotated, {0, kTotalW, grp * kGroupW}, groupIn, {0, kGroupW, 0}, rows, kGroupW);
          ops::RowCopy::add(g, backend.view(groupOut, uint64_t{grp} * rows * kRank * 2, uint64_t{rows} * kRank * 2),
                            {0, kRank, 0}, joined, {0, kGroups * kRank, grp * kRank}, rows, kRank);
        }
      });
      const double newUs = microseconds(backend, [&](CommandGraph &g) {
        ops::LatentRotation::add(g, out, true, norm, freqs, positionBuffer, rotated,
                                 {kHeads, kLatent, 32, true, ops::LatentRounding::Fp8, false, 0.0f, kGroups, rows},
                                 rows);
        ops::RowCopy::addJoinGroups(g, groupOut, joined, kGroups, rows, rows, kRank);
      });
      std::cout << "outputA layout overhead, " << at << ": old(rot+16 RowCopy)=" << oldUs
                << " us vs zero-copy(rot+1 join)=" << newUs << " us (" << (oldUs / newUs) << "x)\n";
    }
    MetalBuffer kv = bf16Buffer(size_t(rows) * 5 * kHidden), weights = floatBuffer(size_t(kStreams) * kHidden, 1.0f);
    std::cout << "Engram gate, " << at << ": " << microseconds(backend, [&](CommandGraph &g) {
      ops::Engram::addGate(g, streams, kv, weights, kHidden, 1e-20f, rows);
    }) << " us\n";
  }
  // The indexer and the selection of decode & prefill rows at long contexts (scalar vs Metal 4 NAX).
  const bool hasNax = backend.capabilities().appleGpuFamily >= 10;
  for (uint32_t context : {8192u, 32768u, 53248u, 131072u}) {
    for (uint32_t ratio : {2u, 1u}) {
      const uint32_t groups = context / ratio, stride = groups;
      for (uint32_t rows : {1u, 8u, 64u, 256u}) {
        if (uint64_t{rows} * stride * 4 > ops::LatentIndex::kScoreBytes) continue;
        MetalBuffer q = bf16Buffer(size_t(rows) * 32 * LATENT_INDEX_DIM), weights = floatBuffer(size_t(rows) * 32, 1.0f),
                    keys = bf16Buffer(size_t(groups) * LATENT_INDEX_DIM),
                    scores = scratch(backend, uint64_t{rows} * stride * 4);
        std::vector<uint32_t> pos(rows);
        for (uint32_t r = 0; r < rows; ++r) pos[r] = context - rows + r;
        MetalBuffer positions = upload(backend, pos);
        const double scalarUs = microseconds(backend, [&](CommandGraph &g) {
          ops::LatentIndex::addScores(g, q, weights, keys, positions, scores, 32, groups, stride, ratio, 1.0f / 64, rows,
                                      false);
        });
        const double naxUs = hasNax ? microseconds(backend, [&](CommandGraph &g) {
          ops::LatentIndex::addScores(g, q, weights, keys, positions, scores, 32, groups, stride, ratio, 1.0f / 64, rows,
                                      true);
        }) : 0.0;
        std::cout << "indexer " << (context / 1024) << "K r" << ratio << " rows=" << rows
                  << ": scalar=" << scalarUs << " us, nax=" << naxUs << " us"
                  << (naxUs > 0 ? " (" + std::to_string(scalarUs / naxUs) + "x)" : "") << "\n";
      }
    }
  }
  // 后续层（> candidateLayer）全量 NAX+Mask+Select 与候选块直算 NAX+Select+Remap 端到端对照微基准。
  if (hasNax) {
    constexpr uint32_t kBlock = 8, kKeptStride = 2048, kKeptGroups = kKeptStride * kBlock, kTopK = 512;
    for (uint32_t context : {32768u, 53248u, 131072u, 262144u}) {
      const uint32_t groups = context;
      for (uint32_t rows : {1u, 6u, 8u, 16u, 64u, 256u}) {
        if (uint64_t{rows} * groups * 4 > ops::LatentIndex::kScoreBytes) continue;
        MetalBuffer q = bf16Buffer(size_t(rows) * 32 * LATENT_INDEX_DIM), weights = floatBuffer(size_t(rows) * 32, 1.0f),
                    keys = bf16Buffer(size_t(groups) * LATENT_INDEX_DIM),
                    scores = scratch(backend, uint64_t{rows} * groups * 4),
                    keptScores = scratch(backend, uint64_t{rows} * kKeptGroups * 4),
                    selected = scratch(backend, uint64_t{rows} * kTopK * 4);
        std::vector<uint32_t> pos(rows);
        std::vector<uint32_t> kept(size_t(rows) * kKeptStride);
        const uint32_t blocks = groups / kBlock;
        for (uint32_t r = 0; r < rows; ++r) {
          pos[r] = context - rows + r;
          // 模拟相邻 token 间约 95% 候选块重叠：每行微移起点，覆盖真实序列局部性。
          const uint32_t strideStep = std::max(1u, blocks / kKeptStride);
          const uint32_t shift = (r / 4u) % strideStep;
          for (uint32_t b = 0; b < kKeptStride; ++b)
            kept[size_t(r) * kKeptStride + b] = std::min(blocks - 1u, b * strideStep + shift);
        }
        MetalBuffer positions = upload(backend, pos), keptBuf = upload(backend, kept);
        const double fullUs = microseconds(backend, [&](CommandGraph &g) {
          ops::LatentIndex::addScores(g, q, weights, keys, positions, scores, 32, groups, groups, 1, 1.0f / 64, rows,
                                      true);
          ops::LatentIndex::addMask(g, scores, keptBuf, groups, groups, kBlock, kKeptStride, rows);
          ops::LatentIndex::addSelect(g, scores, selected, groups, kTopK, groups, kTopK, rows);
        });
        const double keptUs = microseconds(backend, [&](CommandGraph &g) {
          ops::LatentIndex::addScoresKept(g, q, weights, keys, positions, keptBuf, keptScores, 32, groups, kKeptStride,
                                          kBlock, kKeptGroups, 1, 1.0f / 64, rows);
          ops::LatentIndex::addSelect(g, keptScores, selected, kKeptGroups, kTopK, kKeptGroups, kTopK, rows);
          ops::LatentIndex::addRemapKept(g, selected, keptBuf, kTopK, kTopK, kKeptStride, kBlock, rows);
        });
        std::cout << "later-layer indexer " << (context / 1024) << "K rows=" << rows
                  << ": full_nax+mask+sel=" << fullUs << " us, kept_nax+sel+remap=" << keptUs << " us ("
                  << (fullUs / keptUs) << "x)\n";
      }
    }
  }
  // 解码短行数（1/6/8/16 行）隐注意力 640 键：标量路径 vs NAX 直接路径对照。
  if (hasNax) {
    for (uint32_t rows : {1u, 6u, 8u, 16u}) {
      MetalBuffer q = bf16Buffer(size_t(rows) * kHeads * kLatent), window = bf16Buffer(size_t(kWindow) * kLatent),
                  compressed = bf16Buffer(size_t(kCompressedPool) * kLatent), sinks = floatBuffer(kHeads, 1.0f);
      std::vector<uint32_t> indices(size_t(rows) * kKeyStride), counts(rows, kKeyStride);
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t k = 0; k < kKeyStride; ++k)
          indices[size_t(r) * kKeyStride + k] = k < kWindow ? (k | LATENT_ATTENTION_WINDOW_KEY) : k * 3;
      MetalBuffer indexBuffer = upload(backend, indices), countBuffer = upload(backend, counts),
                  scores = scratch(backend, uint64_t{rows} * kHeads * kKeyStride * 4),
                  out = scratch(backend, uint64_t{rows} * kHeads * kLatent * 4);
      const uint32_t splits = ops::LatentAttention::splits(rows);
      MetalBuffer parts = splits > 1 ? scratch(backend, ops::LatentAttention::partBytes(kHeads, rows)) : out;
      const double scalarUs = microseconds(backend, [&](CommandGraph &g) {
        ops::LatentAttention::add(g, q, window, compressed, indexBuffer, countBuffer, sinks, scores, parts, out, kHeads,
                                  kKeyStride, 1.0f / std::sqrt(512.0f), rows, false);
      });
      const LatentAttentionParams params{rows, kHeads, kKeyStride, 1.0f / std::sqrt(512.0f), 1, 0, {}};
      const double naxUs = microseconds(backend, [&](CommandGraph &g) {
        g.add("latent_attention_scores_nax", {q, window, compressed, indexBuffer, countBuffer, scores, window}, params,
              {rows, (kKeyStride + LATENT_ATTENTION_NAX_SCORE_KEYS - 1) / LATENT_ATTENTION_NAX_SCORE_KEYS, 1},
              {LATENT_ATTENTION_NAX_SCORE_THREADS, 1, 1});
        g.add("latent_attention_softmax", {scores, countBuffer, sinks}, params, {rows, kHeads, 1}, {32, 1, 1});
        g.add("latent_attention_values_nax", {scores, window, compressed, indexBuffer, countBuffer, out, window}, params,
              {rows, LATENT_ATTENTION_DIM / LATENT_ATTENTION_NAX_VALUE_DIM, 1},
              {LATENT_ATTENTION_NAX_VALUE_THREADS, 1, 1});
      });
      std::cout << "decode latent_attention 640k rows=" << rows << ": scalar=" << scalarUs
                << " us, nax=" << naxUs << " us (" << (scalarUs / naxUs) << "x)\n";
    }
    // 单遍 FP16 值加权（K=32 与 K=64）vs 双 BF16 残差值加权及 8 道合并 vs 8×8 串行对照。
    for (uint32_t rows : {8u, 64u, 1024u, 2048u}) {
      MetalBuffer q = bf16Buffer(size_t(rows) * kHeads * kLatent), window = bf16Buffer(size_t(kWindow) * kLatent),
                  compressed = bf16Buffer(size_t(kCompressedPool) * kLatent), sinks = floatBuffer(kHeads, 1.0f);
      std::vector<uint32_t> indices(size_t(rows) * kKeyStride), counts(rows, kKeyStride);
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t k = 0; k < kKeyStride; ++k)
          indices[size_t(r) * kKeyStride + k] = k < kWindow ? (k | LATENT_ATTENTION_WINDOW_KEY) : (k * 3u) % kCompressedPool;
      MetalBuffer indexBuffer = upload(backend, indices), countBuffer = upload(backend, counts),
                  scores = scratch(backend, uint64_t{rows} * kHeads * kKeyStride * 4),
                  out = scratch(backend, uint64_t{rows} * kHeads * kLatent * 4);
      const LatentAttentionParams params{rows, kHeads, kKeyStride, 1.0f / std::sqrt(512.0f), 1, 0, {}};
      const double scoresUs = microseconds(backend, [&](CommandGraph &g) {
        g.add("latent_attention_scores_nax", {q, window, compressed, indexBuffer, countBuffer, scores, window}, params,
              {rows, (kKeyStride + LATENT_ATTENTION_NAX_SCORE_KEYS - 1) / LATENT_ATTENTION_NAX_SCORE_KEYS, 1},
              {LATENT_ATTENTION_NAX_SCORE_THREADS, 1, 1});
      });
      const double softmaxUs = microseconds(backend, [&](CommandGraph &g) {
        g.add("latent_attention_softmax", {scores, countBuffer, sinks}, params, {rows, kHeads, 1}, {32, 1, 1});
      });
      const double softmaxF16Us = microseconds(backend, [&](CommandGraph &g) {
        g.add("latent_attention_softmax_f16", {scores, countBuffer, sinks}, params, {rows, kHeads, 1}, {32, 1, 1});
      });
      const double valBf16Us = microseconds(backend, [&](CommandGraph &g) {
        g.add("latent_attention_values_nax", {scores, window, compressed, indexBuffer, countBuffer, out, window}, params,
              {rows, LATENT_ATTENTION_DIM / LATENT_ATTENTION_NAX_VALUE_DIM, 1},
              {LATENT_ATTENTION_NAX_VALUE_THREADS, 1, 1});
      });
      const double valF16K64Us = microseconds(backend, [&](CommandGraph &g) {
        g.add("latent_attention_values_nax_f16", {scores, window, compressed, indexBuffer, countBuffer, out, window},
              params, {rows, LATENT_ATTENTION_DIM / LATENT_ATTENTION_NAX_VALUE_DIM, 1},
              {LATENT_ATTENTION_NAX_VALUE_THREADS, 1, 1});
      });
      std::cout << "nax_breakdown 640k rows=" << rows << ": scores=" << scoresUs << " us, softmax_f32=" << softmaxUs
                << " us, softmax_f16=" << softmaxF16Us << " us, val_bf16=" << valBf16Us
                << " us, val_f16_k64=" << valF16K64Us << " us (" << (valBf16Us / valF16K64Us) << "x)\n";
    }
    // 8 道 × 8 行串行 vs 单次合并 64 行 NAX 对照（FP16 值加权）。
    {
      constexpr uint32_t kLanes = 8, kLaneRows = 8, kRows = kLanes * kLaneRows;
      MetalBuffer q = bf16Buffer(size_t(kRows) * kHeads * kLatent), step = bf16Buffer(size_t(kRows) * kLatent),
                  ringsAll = bf16Buffer(size_t(kLanes) * kWindow * kLatent), sinks = floatBuffer(kHeads, 1.0f);
      std::vector<MetalBuffer> rings, pools;
      for (uint32_t l = 0; l < kLanes; ++l) {
        rings.push_back(backend.view(ringsAll, uint64_t{l} * kWindow * kLatent * 2, uint64_t{kWindow} * kLatent * 2));
        pools.push_back(bf16Buffer(size_t(kCompressedPool) * kLatent));
      }
      std::vector<uint32_t> indices(size_t(kRows) * kKeyStride), counts(kRows, kKeyStride);
      for (uint32_t r = 0; r < kRows; ++r)
        for (uint32_t k = 0; k < kKeyStride; ++k)
          indices[size_t(r) * kKeyStride + k] = k < kWindow ? (k | LATENT_ATTENTION_WINDOW_KEY) : (k * 3u) % kCompressedPool;
      MetalBuffer idxBuf = upload(backend, indices), cntBuf = upload(backend, counts),
                  scores = scratch(backend, uint64_t{kRows} * kHeads * kKeyStride * 4),
                  out = scratch(backend, uint64_t{kRows} * kHeads * kLatent * 4),
                  parts = scratch(backend, ops::LatentAttention::partBytes(kHeads, kLaneRows));
      const float scale = 1.0f / std::sqrt(512.0f);
      const double serialUs = microseconds(backend, [&](CommandGraph &g) {
        for (uint32_t l = 0; l < kLanes; ++l) {
          const uint64_t off = uint64_t{l} * kLaneRows;
          ops::LatentAttention::add(
              g, backend.view(q, off * kHeads * kLatent * 2, uint64_t{kLaneRows} * kHeads * kLatent * 2),
              {backend.view(step, off * kLatent * 2, uint64_t{kLaneRows} * kLatent * 2), rings[l], kWindow},
              {pools[l], {}, {}}, backend.view(idxBuf, off * kKeyStride * 4, uint64_t{kLaneRows} * kKeyStride * 4),
              backend.view(cntBuf, off * 4, uint64_t{kLaneRows} * 4), sinks,
              backend.view(scores, off * kHeads * kKeyStride * 4, uint64_t{kLaneRows} * kHeads * kKeyStride * 4), parts,
              backend.view(out, off * kHeads * kLatent * 4, uint64_t{kLaneRows} * kHeads * kLatent * 4), kHeads,
              kKeyStride, scale, kLaneRows, true);
        }
      });
      const double batchedUs = microseconds(backend, [&](CommandGraph &g) {
        ops::LatentAttention::addBatched(
            g, q,
            {.step = step, .rings = rings, .compressed = pools, .ringSlots = kWindow, .laneRows = kLaneRows,
             .paged = false, .kv = {}},
            idxBuf, cntBuf, sinks, scores, out, kHeads, kKeyStride, scale);
      });
      std::cout << "decode 8x8 latent_attention 640k: 8x_serial=" << serialUs << " us, batched_64=" << batchedUs
                << " us (" << (serialUs / batchedUs) << "x, save=" << (serialUs - batchedUs) * 40.0 / 1000.0
                << " ms/40L)\n";
    }
  }
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    try {
      const bool timing = argc == 3 && std::string(argv[2]) == "bench";
      if (argc != 2 && !timing) throw std::runtime_error("usage: deepseek41-kernels METALLIB [bench]");
      MetalBackend backend(argv[1]);
      if (timing) {
        bench(backend);
        return 0;
      }
      // One row, a mix threadgroup's rows exactly and across groups.
      for (uint32_t rows : {1u, 3u, 4u, 5u, 9u}) manifoldHyperTest(backend, rows);
      for (uint32_t rows : {1u, 8u, 33u}) routerTest(backend, rows);
      // A decode row's full keys; a row of its own latent alone; a verify
      // step's and a prefill chunk's rows of every count.
      latentAttentionTest(backend, {kKeyStride});
      latentAttentionTest(backend, {1});
      latentAttentionTest(backend, {129, 300, kKeyStride, 37});
      // A prefill's rows, in both simdgroup matrices and Metal 4 NAX tiles, of key counts about the
      // blocks of their passes (64 keys scored, 32 summed, at a time).
      const std::vector<uint32_t> prefillCounts{1, 2, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 200, 255, 256,
                                                257, 300, 511, 512, 513, 600, kKeyStride};
      latentAttentionTest(backend, prefillCounts, false);
      setenv("SPLASH_DS41_LATENT_VALUES_FP16", "0", 1);
      latentAttentionTest(backend, prefillCounts, true);
      setenv("SPLASH_DS41_LATENT_VALUES_FP16", "1", 1);
      latentAttentionTest(backend, prefillCounts, true);
      unsetenv("SPLASH_DS41_LATENT_VALUES_FP16");
      batchedLatentAttentionTest(backend);
      keyListTest(backend);
      streamInitTest(backend);
      streamMeanTest(backend);
      // A step inside DSpark's block, and its last.
      markovStepTest(backend, 2);
      markovStepTest(backend, 4);
      dsparkTreeTest(backend);
      laneRowsTest(backend);
      compressTest(backend, 1, 2, false);
      compressTest(backend, 37, 2, false);
      compressTest(backend, 5, 1, false);
      compressTest(backend, 37, 2, true);
      indexScoresTest(backend, 2, false);
      indexScoresTest(backend, 1, false);
      if (backend.capabilities().appleGpuFamily >= 10) {
        indexScoresTest(backend, 2, true);
        indexScoresTest(backend, 1, true);
        keptIndexScoresTest(backend);
        indexScoresHeadOrderTest(backend);
      }
      // A verify step's rows, and a prefill's, whose attention multiplies in
      // simdgroup matrices.
      pagedLatentTest(backend, 5);
      pagedLatentTest(backend, 24);
      pagedFp4LatentTest(backend, 5);
      pagedFp4LatentTest(backend, 24);
      selectTest(backend);
      // Blocks of 8 groups; keep the top 16 blocks; rows reaching 0, 9, 1000
      // and every group.
      candidateTest(backend, 1500, 1536, 8, 16, 2, {0, 19, 2001, 2999}, 4);
      // DeepSeek-V4.1-Flash's candidate layer (blocks of 8 groups of a token,
      // the top 2048) at a fresh 65,793-token prompt's last chunk: the first
      // piece of its first tile of 256 rows, as many as the indexer's scores
      // fit, whose 8,225 blocks a row take more than an eighth of their bytes.
      std::vector<uint32_t> piece(ops::LatentIndex::pieceRows(65'793, 256));
      std::iota(piece.begin(), piece.end(), 65'536u);
      candidateTest(backend, 65'793, 65'793, 8, 2048, 1, piece, 256);
      engramHashTest();
      engramGatherE4m3Test(backend);
      engramOverlapTest(backend);
      for (uint32_t rows : {1u, 5u}) engramGateTest(backend, rows);
      // DeepSeek-V4.1-Flash's rotations, at positions up to past a million.
      const std::vector<uint32_t> positions{0, 1, 127, 65535, 65536, 1'048'575};
      latentRotationTest(backend, "window latents", {1, 512, 32, false, ops::LatentRounding::Fp8, true, 1e-20f},
                         false, true, positions);
      latentRotationTest(backend, "window latents, uncompressed layer",
                         {1, 512, 32, false, ops::LatentRounding::Fp8, true, 1e-20f}, false, false, positions);
      latentRotationTest(backend, "compressed latents",
                         {1, 512, 32, false, ops::LatentRounding::Fp4E4m3Scale, true, 1e-20f}, false, true,
                         {0, 2, 254, 65534, 1'048'574});
      latentRotationTest(backend, "indexer keys", {1, 128, 32, false, ops::LatentRounding::Fp4Pow2Scale, true, 1e-20f},
                         false, true, positions);
      latentRotationTest(backend, "indexer queries",
                         {32, 128, 32, false, ops::LatentRounding::Fp4Pow2Scale, false, 0.0f}, false, true, positions);
      latentRotationTest(backend, "queries", {64, 512, 32, false, ops::LatentRounding::None, false, 0.0f}, false, true,
                         positions);
      latentRotationTest(backend, "attention output, back", {64, 512, 32, true, ops::LatentRounding::Fp8, false, 0.0f},
                         true, true, positions);
      latentRotationTest(backend, "query latent, normalized alone",
                         {1, 1280, 0, false, ops::LatentRounding::None, true, 1e-20f}, false, true, positions);
      zeroCopyOutATest(backend);
    } catch (const std::exception &error) {
      std::cerr << "DeepSeek-V4.1 kernel test error: " << error.what() << '\n';
      return 1;
    }
  }
  if (failures) {
    std::cout << "DeepSeek-V4.1 kernel tests FAILED (" << failures << " failures)\n";
    return 1;
  }
  std::cout << "DeepSeek-V4.1 kernel tests PASS\n";
  return 0;
}
