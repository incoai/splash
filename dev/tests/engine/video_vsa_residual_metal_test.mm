// GPU verification of gate-free VSA routing (3D local neighborhood force-keep + skip softmax writeback) and
// Sol-Attn centroid residual LSE merge (dit_vsa_residual_merge) on Apple10 and newer GPUs:
//   1. Routing: every 3x3x3 local neighbor tile is retained in ascending order even under adversarial scores, and
//      skip-softmax (flags & 8) leaves the routing score matrix unmodified.
//   2. Identity oracle: when K and V are constant inside each video tile (including 3-axis partial boundary tiles
//      and a large non-zero per-head key mean), Sparse + Sol Centroid Residual matches Dense Attention up to int8/bf16
//      quantization noise while leaving dense prefix rows untouched.
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/video/VsaABI.h"
#include "video/metal/DeviceProfile.hpp"
#include "video/metal/Encoder.hpp"
#include "video/model/MemoryPlan.hpp"
#include "video/ops/Geometry.hpp"
#include "video/ops/VsaAttention.hpp"
#include "video/ops/VsaTable.hpp"
#include "video/ops/WindowAttention.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using splash::test::require;
using namespace splash;
using namespace splash::video;

uint16_t f32ToF16(float x) {
  __fp16 h = static_cast<__fp16>(x);
  uint16_t bits;
  std::memcpy(&bits, &h, 2);
  return bits;
}

float bf16ToF32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void checkLocalNeighborhoodRouting(metal::MetalBackend &backend) {
  // 4x4x4 tile grid (64 video tiles), sparsity 0.5 -> topk = 32 >= 27 (max 3x3x3 neighborhood)
  ops::SequenceLayout lay;
  lay.text = 16;
  lay.audio = 16;
  lay.frames = 16;
  lay.gridH = 16;
  lay.gridW = 16;
  lay.tokensPerFrame = 256;
  lay.tailPad = H3_VSA_TILE;

  ops::VsaSpec spec;
  spec.dense = true;
  spec.trainingFreeSparsity = 0.5;
  spec.localRadiusT = 1;
  spec.localRadiusHW = 1;

  ops::VsaTable table(lay, spec);
  table.upload(backend);
  model::MemoryPlan plan(backend, lay, 0, &table);

  ops::AttentionBuffers attn;
  attn.qHalf = plan.view(model::Tensor::QueryHalf);
  attn.kHalf = plan.view(model::Tensor::KeyHalf);
  attn.v = plan.view(model::Tensor::Value);
  attn.rows = lay.rows();
  attn.paddedRows = lay.paddedRows();

  ops::VsaBuffers vb;
  vb.pooledQ = plan.view(model::Tensor::PooledQ);
  vb.pooledK = plan.view(model::Tensor::PooledK);
  vb.pooledV = plan.view(model::Tensor::PooledV);
  vb.outC = plan.view(model::Tensor::OutC);
  vb.selected = plan.view(model::Tensor::Selected);
  vb.scores = plan.view(model::Tensor::VsaScores);

  // Fill Q/K with adversarial vectors: anti-parallel to self so raw dot products favor far tiles
  const int32_t Tp = table.paddedTiles(), V = table.videoTiles();
  auto *pq = static_cast<float *>(vb.pooledQ.contents());
  auto *pk = static_cast<float *>(vb.pooledK.contents());
  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (int32_t h = 0; h < H3_DIT_HEADS; ++h)
    for (int32_t j = 0; j < V; ++j)
      for (int32_t d = 0; d < H3_DIT_HEAD_DIM; ++d) {
        const float x = dist(rng);
        pq[(size_t(h) * Tp + j) * H3_DIT_HEAD_DIM + d] = x;
        pk[(size_t(h) * Tp + j) * H3_DIT_HEAD_DIM + d] = -x;
      }
  // Stamp sentinel in prefix score rows to verify skip-softmax (flags & 8) does not touch them
  auto *sc = static_cast<float *>(vb.scores.contents());
  const float sentinel = -1234.5f;
  for (int32_t j = 0; j < Tp; ++j) sc[size_t(V) * Tp + j] = sentinel;

  {
    Encoder e(backend);
    ops::vsaRoute(e, table, attn, vb, false);
    (void)run(backend, e);
  }

  for (int32_t j = 0; j < Tp; ++j)
    require(sc[size_t(V) * Tp + j] == sentinel, "skip-softmax routing must not overwrite prefix score rows");
  // Video rows [0, V) have anti-parallel Q/K on the diagonal, so raw score[qt][qt] < 0; softmax would overwrite >= 0.
  for (int32_t h : {0, H3_DIT_HEADS - 1})
    for (int32_t qt = 0; qt < V; ++qt) {
      const float diagScore = sc[(size_t(h) * Tp + qt) * Tp + qt];
      require(diagScore < 0.0f, "skip-softmax routing must not overwrite video score rows with softmax");
    }

  const auto *sel = static_cast<const int32_t *>(vb.selected.contents());
  const int32_t topk = table.topk(), tH = table.tilesH(), tW = table.tilesW(), plane = tH * tW;
  for (int32_t h : {0, 17, H3_DIT_HEADS - 1}) {
    for (int32_t qt = 0; qt < V; ++qt) {
      const int32_t *row = sel + (size_t(h) * V + qt) * topk;
      std::set<int32_t> picked;
      for (int32_t u = 0; u < topk; ++u) {
        require(row[u] >= 0 && row[u] < V, "selected tile out of range");
        if (u > 0) require(row[u] > row[u - 1], "selected tiles must be strictly ascending");
        picked.insert(row[u]);
      }
      const int32_t qtT = qt / plane, qtH = (qt % plane) / tW, qtW = qt % tW;
      for (int32_t dt = -1; dt <= 1; ++dt)
        for (int32_t dh = -1; dh <= 1; ++dh)
          for (int32_t dw = -1; dw <= 1; ++dw) {
            const int32_t nt = qtT + dt, nh = qtH + dh, nw = qtW + dw;
            if (nt < 0 || nt >= table.tilesT() || nh < 0 || nh >= tH || nw < 0 || nw >= tW) continue;
            const int32_t nb = (nt * tH + nh) * tW + nw;
            require(picked.count(nb) == 1, std::format("head {} tile {} missing 3D local neighbor {}", h, qt, nb));
          }
    }
  }
}

void checkSolResidualIdentity(metal::MetalBackend &backend, const device::Profile &prof) {
  // Partial boundary tiles on all 3 axes: F=10, GH=6, GW=6 -> 3x2x2 = 12 video tiles (sizes 64, 32, 16, 8)
  ops::SequenceLayout lay;
  lay.text = 20;
  lay.audio = 36;
  lay.frames = 10;
  lay.gridH = 6;
  lay.gridW = 6;
  lay.tokensPerFrame = 36;
  lay.tailPad = H3_VSA_TILE;

  ops::VsaSpec spec;
  spec.dense = true;
  spec.trainingFreeSparsity = 0.75;  // keep 3 of 12 video tiles
  spec.localRadiusT = 0;
  spec.localRadiusHW = 0;
  spec.solResidual = true;

  ops::VsaTable table(lay, spec);
  table.upload(backend);
  model::MemoryPlan plan(backend, lay, 0, &table);

  ops::AttentionBuffers attn;
  attn.qHalf = plan.view(model::Tensor::QueryHalf);
  attn.kHalf = plan.view(model::Tensor::KeyHalf);
  attn.v = plan.view(model::Tensor::Value);
  attn.qInt8 = plan.view(model::Tensor::QueryInt8);
  attn.kInt8 = plan.view(model::Tensor::KeyInt8);
  attn.qScale = plan.view(model::Tensor::QueryScale);
  attn.kScale = plan.view(model::Tensor::KeyScale);
  attn.keyMean = plan.view(model::Tensor::KeyMean);
  attn.keyMeanPartial = plan.view(model::Tensor::KeyMeanPartial);
  attn.rows = lay.rows();
  attn.paddedRows = lay.paddedRows();

  ops::VsaBuffers vb;
  vb.pooledQ = plan.view(model::Tensor::PooledQ);
  vb.pooledK = plan.view(model::Tensor::PooledK);
  vb.pooledV = plan.view(model::Tensor::PooledV);
  vb.pooledKHalf = plan.view(model::Tensor::PooledKHalf);
  vb.pooledVHalf = plan.view(model::Tensor::PooledVHalf);
  vb.outC = plan.view(model::Tensor::OutC);
  vb.selected = plan.view(model::Tensor::Selected);
  vb.scores = plan.view(model::Tensor::VsaScores);
  vb.lse = plan.view(model::Tensor::VsaLse);

  const int32_t M = lay.rows(), Spad = lay.paddedRows(), H = H3_DIT_HEADS, D = H3_DIT_HEAD_DIM;
  auto *qh = static_cast<uint16_t *>(attn.qHalf.contents());
  auto *kh = static_cast<uint16_t *>(attn.kHalf.contents());
  auto *vh = static_cast<uint16_t *>(attn.v.contents());

  std::mt19937 rng(12345);
  std::normal_distribution<float> dist(0.0f, 0.8f);
  std::normal_distribution<float> kBiasDist(0.0f, 1.5f);  // large per-head key mean to verify centering

  const auto &tw = table.tileWords();
  for (int32_t h = 0; h < H; ++h) {
    std::vector<float> kBias(D);
    for (int32_t d = 0; d < D; ++d) kBias[d] = kBiasDist(rng);
    for (int32_t j = 0; j < table.tiles(); ++j) {
      const int32_t r0 = tw[2 * j], nr = tw[2 * j + 1];
      std::vector<uint16_t> kt(D), vt(D);
      for (int32_t d = 0; d < D; ++d) {
        kt[d] = f32ToF16(dist(rng) + kBias[d]);
        vt[d] = f32ToF16(dist(rng));
      }
      for (int32_t r = r0; r < r0 + nr; ++r) {
        const size_t base = (size_t(h) * Spad + r) * D;
        for (int32_t d = 0; d < D; ++d) {
          qh[base + d] = f32ToF16(dist(rng));
          if (j < table.videoTiles()) {
            kh[base + d] = kt[d];
            vh[base + d] = vt[d];
          } else {
            kh[base + d] = f32ToF16(dist(rng) + kBias[d]);
            vh[base + d] = f32ToF16(dist(rng));
          }
        }
      }
    }
  }

  auto outDense = allocate(backend, uint64_t(M) * H3_DIT_INNER * 2, "out_dense");
  auto outNoRes = allocate(backend, uint64_t(M) * H3_DIT_INNER * 2, "out_nores");
  // Use the production AttentionOut slab (aliases Slab::RawK with VsaScores) to verify lifetime safety in situ.
  const BufferView outRes = plan.view(model::Tensor::AttentionOut);

  {
    Encoder e(backend);
    ops::quantize(e, attn);
    ops::vsaAttention(e, prof, table, attn, {}, {}, vb, outDense, true);
    (void)run(backend, e);
  }
  {
    Encoder e(backend);
    ops::vsaPool(e, table, attn, {}, {}, {}, vb);
    ops::vsaRoute(e, table, attn, vb, false);
    ops::vsaAttention(e, prof, table, attn, {}, {}, vb, outNoRes, false);
    (void)run(backend, e);
  }
  // Stamp VsaLse with sentinel to verify bit4 writes every video row and leaves prefix/padding untouched.
  auto *lsePtr = static_cast<float *>(vb.lse.contents());
  const float lseSentinel = -999.0f;
  for (size_t i = 0; i < size_t(H) * Spad * 2; ++i) lsePtr[i] = lseSentinel;
  {
    Encoder e(backend);
    ops::vsaPool(e, table, attn, {}, {}, {}, vb);
    ops::vsaRoute(e, table, attn, vb, false);
    ops::vsaAttention(e, prof, table, attn, {}, {}, vb, outRes, false);
    ops::vsaResidualMerge(e, prof, table, attn, vb, outRes);
    (void)run(backend, e);
  }

  for (int32_t h = 0; h < H; ++h) {
    for (int32_t r = 0; r < table.videoRows(); ++r) {
      const float mVal = lsePtr[(size_t(h) * Spad + r) * 2];
      const float lVal = lsePtr[(size_t(h) * Spad + r) * 2 + 1];
      require(std::isfinite(mVal) && std::isfinite(lVal) && lVal > 0.0f,
              std::format("LSE missing or invalid at head {} video row {}", h, r));
    }
    for (int32_t r = table.videoRows(); r < Spad; ++r) {
      const float mVal = lsePtr[(size_t(h) * Spad + r) * 2];
      const float lVal = lsePtr[(size_t(h) * Spad + r) * 2 + 1];
      require(mVal == lseSentinel && lVal == lseSentinel,
              std::format("LSE unexpectedly modified at head {} non-video row {}", h, r));
    }
  }

  auto relRmsRange = [&](const BufferView &buf, int32_t r0, int32_t r1) {
    const auto *ref = static_cast<const uint16_t *>(outDense.contents());
    const auto *got = static_cast<const uint16_t *>(buf.contents());
    double sumSqErr = 0.0, sumSqRef = 0.0;
    for (int32_t r = r0; r < r1; ++r)
      for (int32_t c = 0; c < H3_DIT_INNER; ++c) {
        const size_t i = size_t(r) * H3_DIT_INNER + c;
        const double a = bf16ToF32(ref[i]), b = bf16ToF32(got[i]);
        sumSqErr += (a - b) * (a - b);
        sumSqRef += a * a;
      }
    return std::sqrt(sumSqErr / sumSqRef);
  };

  const double errNoRes = relRmsRange(BufferView(outNoRes), 0, table.videoRows());
  const double errRes = relRmsRange(outRes, 0, table.videoRows());
  const double errPrefix = relRmsRange(outRes, table.videoRows(), M);
  require(errRes < 0.02 && errRes < errNoRes * 0.1,
          std::format("Sol residual relRMS {:.4f} did not match dense identity (noRes {:.4f})", errRes, errNoRes));
  require(errPrefix < 1e-6, std::format("prefix rows altered by residual merge (relRMS {:.6f})", errPrefix));
}

void checkDynamicThresholdRoutingAndResidual(metal::MetalBackend &backend, const device::Profile &prof) {
  // 4x4x4 tile grid (64 video tiles), dynamic threshold mean + 0.5 * std clamped to [minTopk=8, topk=32].
  // Exercises all 3 routing branches in one dispatch:
  //   - Head 0: 14 peaked tiles -> fast path (minTopk < 14 < topk) + -1 padding
  //   - Head 1: 3 spiked tiles  -> radix fallback to minTopk=8 + -1 padding
  //   - Head 2: 40 high tiles   -> radix fallback to topk=32 (no -1)
  // Plus full Sol residual identity over variable-length -1-terminated SEL rows.
  ops::SequenceLayout lay;
  lay.text = 16;
  lay.audio = 16;
  lay.frames = 16;
  lay.gridH = 16;
  lay.gridW = 16;
  lay.tokensPerFrame = 256;
  lay.tailPad = H3_VSA_TILE;

  ops::VsaSpec spec;
  spec.dense = true;
  spec.trainingFreeSparsity = 0.50;  // topk = 32
  spec.dynamicThreshold = true;
  spec.dynamicBeta = 0.5;
  spec.maxSparsity = 0.875;  // minTopk = 8
  spec.localRadiusT = -1;
  spec.localRadiusHW = -1;
  spec.solResidual = true;

  ops::VsaTable table(lay, spec);
  require(table.videoTiles() == 64 && table.topk() == 32 && table.minTopk() == 8,
          "dynamic test table must have V=64, topk=32, minTopk=8");
  table.upload(backend);
  model::MemoryPlan plan(backend, lay, 0, &table);

  ops::AttentionBuffers attn;
  attn.qHalf = plan.view(model::Tensor::QueryHalf);
  attn.kHalf = plan.view(model::Tensor::KeyHalf);
  attn.v = plan.view(model::Tensor::Value);
  attn.qInt8 = plan.view(model::Tensor::QueryInt8);
  attn.kInt8 = plan.view(model::Tensor::KeyInt8);
  attn.qScale = plan.view(model::Tensor::QueryScale);
  attn.kScale = plan.view(model::Tensor::KeyScale);
  attn.keyMean = plan.view(model::Tensor::KeyMean);
  attn.keyMeanPartial = plan.view(model::Tensor::KeyMeanPartial);
  attn.rows = lay.rows();
  attn.paddedRows = lay.paddedRows();

  ops::VsaBuffers vb;
  vb.pooledQ = plan.view(model::Tensor::PooledQ);
  vb.pooledK = plan.view(model::Tensor::PooledK);
  vb.pooledV = plan.view(model::Tensor::PooledV);
  vb.pooledKHalf = plan.view(model::Tensor::PooledKHalf);
  vb.pooledVHalf = plan.view(model::Tensor::PooledVHalf);
  vb.outC = plan.view(model::Tensor::OutC);
  vb.selected = plan.view(model::Tensor::Selected);
  vb.scores = plan.view(model::Tensor::VsaScores);
  vb.lse = plan.view(model::Tensor::VsaLse);

  const int32_t M = lay.rows(), Spad = lay.paddedRows(), H = H3_DIT_HEADS, D = H3_DIT_HEAD_DIM;
  auto *qh = static_cast<uint16_t *>(attn.qHalf.contents());
  auto *kh = static_cast<uint16_t *>(attn.kHalf.contents());
  auto *vh = static_cast<uint16_t *>(attn.v.contents());

  std::mt19937 rng(2026);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::normal_distribution<float> kBiasDist(0.0f, 1.0f);
  const auto &tw = table.tileWords();

  for (int32_t h = 0; h < H; ++h) {
    std::vector<float> kBias(D, 0.0f);
    if (h >= 4) {
      for (int32_t d = 0; d < D; ++d) kBias[d] = kBiasDist(rng);
    }
    for (int32_t j = 0; j < table.tiles(); ++j) {
      const int32_t r0 = tw[2 * j], nr = tw[2 * j + 1];
      std::vector<uint16_t> kt(D), vt(D);
      for (int32_t d = 0; d < D; ++d) {
        float kv = dist(rng) + kBias[d];
        if (h == 0 && j < table.videoTiles()) kv = (d == 0) ? (j < 14 ? 4.0f : 0.0f) : 0.0f;
        if (h == 1 && j < table.videoTiles()) kv = (d == 0) ? (j < 3 ? 10.0f : 0.0f) : 0.0f;
        if (h == 2 && j < table.videoTiles()) kv = (d == 0) ? (j < 40 ? 1.0f : -5.0f) : 0.0f;
        if (h == 3 && j < table.videoTiles()) kv = (d == 0) ? 1.5f : 0.0f;  // constant-score row
        kt[d] = f32ToF16(kv);
        vt[d] = f32ToF16(dist(rng));
      }
      for (int32_t r = r0; r < r0 + nr; ++r) {
        const size_t base = (size_t(h) * Spad + r) * D;
        for (int32_t d = 0; d < D; ++d) {
          float qv = dist(rng);
          if (h <= 3 && j < table.videoTiles()) qv = (d == 0) ? 2.0f : 0.0f;
          qh[base + d] = f32ToF16(qv);
          if (j < table.videoTiles()) {
            kh[base + d] = kt[d];
            vh[base + d] = vt[d];
          } else {
            kh[base + d] = f32ToF16(dist(rng) + kBias[d]);
            vh[base + d] = f32ToF16(dist(rng));
          }
        }
      }
    }
  }

  auto outDense = allocate(backend, uint64_t(M) * H3_DIT_INNER * 2, "dyn_out_dense");
  const BufferView outRes = plan.view(model::Tensor::AttentionOut);

  {
    Encoder e(backend);
    ops::quantize(e, attn);
    ops::vsaAttention(e, prof, table, attn, {}, {}, vb, outDense, true);
    (void)run(backend, e);
  }
  {
    Encoder e(backend);
    ops::vsaPool(e, table, attn, {}, {}, {}, vb);
    ops::vsaRoute(e, table, attn, vb, false);
    ops::vsaAttention(e, prof, table, attn, {}, {}, vb, outRes, false);
    ops::vsaResidualMerge(e, prof, table, attn, vb, outRes);
    (void)run(backend, e);
  }

  // Verify variable-length SEL rows, ascending order, and exact -1 padding for all 3 branches.
  const auto *sel = static_cast<const int32_t *>(vb.selected.contents());
  const int32_t V = table.videoTiles(), topk = table.topk(), minK = table.minTopk();
  auto checkRow = [&](int32_t h, int32_t qt) -> int32_t {
    const int32_t *row = sel + (size_t(h) * V + qt) * topk;
    int32_t cnt = 0;
    bool seenPad = false;
    for (int32_t u = 0; u < topk; ++u) {
      if (row[u] == -1) {
        seenPad = true;
      } else {
        require(!seenPad, std::format("non-contiguous -1 padding at head {} tile {} slot {}", h, qt, u));
        require(row[u] >= 0 && row[u] < V, "dynamic selected tile out of range");
        if (u > 0) require(row[u] > row[u - 1], "dynamic selected tiles must be strictly ascending");
        ++cnt;
      }
    }
    require(cnt >= minK && cnt <= topk, std::format("head {} tile {} count {} outside [{}, {}]", h, qt, cnt, minK, topk));
    return cnt;
  };
  for (int32_t qt = 0; qt < V; ++qt) {
    require(checkRow(0, qt) == 14, std::format("head 0 tile {} expected fast-path count 14", qt));
    require(checkRow(1, qt) == 8, std::format("head 1 tile {} expected minTopk fallback count 8", qt));
    require(checkRow(2, qt) == 32, std::format("head 2 tile {} expected topk fallback count 32", qt));
    require(checkRow(3, qt) == 32, std::format("head 3 tile {} constant row must pass all and clamp to 32", qt));
    // Verify exact tile indices (including radix tie-breaking to lowest indices).
    const int32_t *r0 = sel + (size_t(0) * V + qt) * topk;
    const int32_t *r1 = sel + (size_t(1) * V + qt) * topk;
    const int32_t *r2 = sel + (size_t(2) * V + qt) * topk;
    const int32_t *r3 = sel + (size_t(3) * V + qt) * topk;
    for (int32_t u = 0; u < 14; ++u) require(r0[u] == u, "head 0 must select exact tiles 0..13");
    for (int32_t u = 0; u < 8; ++u) require(r1[u] == u, "head 1 radix tie-break must select exact tiles 0..7");
    for (int32_t u = 0; u < 32; ++u) require(r2[u] == u, "head 2 radix tie-break must select exact tiles 0..31");
    for (int32_t u = 0; u < 32; ++u) require(r3[u] == u, "head 3 constant row must select exact tiles 0..31");
  }
  for (int32_t h = 4; h < H; ++h)
    for (int32_t qt = 0; qt < V; ++qt) (void)checkRow(h, qt);

  // Verify Sol residual identity matches dense attention across all variable-length rows.
  auto relRmsRange = [&](const BufferView &buf, int32_t r0, int32_t r1) {
    const auto *ref = static_cast<const uint16_t *>(outDense.contents());
    const auto *got = static_cast<const uint16_t *>(buf.contents());
    double sumSqErr = 0.0, sumSqRef = 0.0;
    for (int32_t r = r0; r < r1; ++r)
      for (int32_t c = 0; c < H3_DIT_INNER; ++c) {
        const size_t i = size_t(r) * H3_DIT_INNER + c;
        const double a = bf16ToF32(ref[i]), b = bf16ToF32(got[i]);
        sumSqErr += (a - b) * (a - b);
        sumSqRef += a * a;
      }
    return std::sqrt(sumSqErr / sumSqRef);
  };
  const double errRes = relRmsRange(outRes, 0, table.videoRows());
  const double errPrefix = relRmsRange(outRes, table.videoRows(), M);
  require(errRes < 0.02, std::format("dynamic-threshold Sol residual relRMS {:.4f} >= 0.02", errRes));
  require(errPrefix < 1e-6, std::format("dynamic-threshold prefix rows altered (relRMS {:.6f})", errPrefix));
}

void checkDynamicLocalLargeGridAndExtremeK(metal::MetalBackend &backend, const device::Profile &prof) {
  // Part A: V = 288 > 256 (6x6x8 grid), dynamicThreshold + 3x3x3 local + topk == V with actual count < V,
  // plus the constant-score rounding case (0.26516503f across V=288 -> must keep all V tiles).
  {
    ops::SequenceLayout lay;
    lay.text = 16;
    lay.audio = 16;
    lay.frames = 24;
    lay.gridH = 24;
    lay.gridW = 32;
    lay.tokensPerFrame = 24 * 32;
    lay.tailPad = H3_VSA_TILE;

    ops::VsaSpec spec;
    spec.dense = true;
    spec.trainingFreeSparsity = 0.001;  // ceil(0.999 * 288) = 288 == V
    spec.dynamicThreshold = true;
    spec.dynamicBeta = 0.0;
    spec.maxSparsity = 0.90;
    spec.localRadiusT = 1;
    spec.localRadiusHW = 1;

    ops::VsaTable table(lay, spec);
    const int32_t V = table.videoTiles(), topk = table.topk(), Tp = table.paddedTiles();
    require(V == 288 && topk == 288, "Part A must exercise V=288 > 256 with topk == V");
    table.upload(backend);
    model::MemoryPlan plan(backend, lay, 0, &table);

    ops::AttentionBuffers attn;
    attn.qHalf = plan.view(model::Tensor::QueryHalf);
    attn.kHalf = plan.view(model::Tensor::KeyHalf);
    attn.v = plan.view(model::Tensor::Value);
    attn.rows = lay.rows();
    attn.paddedRows = lay.paddedRows();

    ops::VsaBuffers vb;
    vb.pooledQ = plan.view(model::Tensor::PooledQ);
    vb.pooledK = plan.view(model::Tensor::PooledK);
    vb.pooledV = plan.view(model::Tensor::PooledV);
    vb.outC = plan.view(model::Tensor::OutC);
    vb.selected = plan.view(model::Tensor::Selected);
    vb.scores = plan.view(model::Tensor::VsaScores);

    auto *pq = static_cast<float *>(vb.pooledQ.contents());
    auto *pk = static_cast<float *>(vb.pooledK.contents());
    std::memset(pq, 0, size_t(H3_DIT_HEADS) * Tp * H3_DIT_HEAD_DIM * 4);
    std::memset(pk, 0, size_t(H3_DIT_HEADS) * Tp * H3_DIT_HEAD_DIM * 4);
    // Head 0: 10 spiked tiles (j = 270..279) so dynamic pass count < V even though topk == V.
    // Head 1: constant score 0.26516503f across all 288 tiles (sqrt(128) * 0.26516503f = 3.0f -> q0=3, k0=1).
    for (int32_t j = 0; j < V; ++j) {
      pq[(size_t(0) * Tp + j) * H3_DIT_HEAD_DIM + 0] = 1.0f;
      pk[(size_t(0) * Tp + j) * H3_DIT_HEAD_DIM + 0] = (j >= 270 && j < 280) ? 10.0f : 0.0f;
      pq[(size_t(1) * Tp + j) * H3_DIT_HEAD_DIM + 0] = 3.0f;
      pk[(size_t(1) * Tp + j) * H3_DIT_HEAD_DIM + 0] = 1.0f;
    }
    {
      Encoder e(backend);
      ops::vsaRoute(e, table, attn, vb, false);
      (void)run(backend, e);
    }

    const auto *sel = static_cast<const int32_t *>(vb.selected.contents());
    const int32_t tH = table.tilesH(), tW = table.tilesW(), plane = tH * tW;
    // Head 0, tile 0 (corner -> 2x2x2=8 local neighbors + 10 far spikes [270..279] = 18 < minTopk=29 -> radix fallback
    // to minTopk=29, still strictly < topk=288 and must include all 8 local neighbors and all 10 spikes).
    // Head 0, tile 75 (interior -> 27 local + 10 far spikes = 37 in [minTopk=29, topk=288] -> fast path count 37 < V).
    for (int32_t qt : {0, 75, V - 1}) {
      const int32_t *row = sel + (size_t(0) * V + qt) * topk;
      std::set<int32_t> picked;
      int32_t cnt = 0;
      bool seenPad = false;
      for (int32_t u = 0; u < topk; ++u) {
        if (row[u] == -1) {
          seenPad = true;
        } else {
          require(!seenPad, "Part A non-contiguous -1 padding");
          if (u > 0) require(row[u] > row[u - 1], "Part A not strictly ascending");
          picked.insert(row[u]);
          ++cnt;
        }
      }
      require(cnt < V, std::format("Part A head 0 tile {} must select < V even when topk==V (got {})", qt, cnt));
      for (int32_t j = 270; j < 280; ++j)
        require(picked.count(j) == 1, std::format("Part A head 0 tile {} missing high-score tile {}", qt, j));
      const int32_t qtT = qt / plane, qtH = (qt % plane) / tW, qtW = qt % tW;
      for (int32_t dt = -1; dt <= 1; ++dt)
        for (int32_t dh = -1; dh <= 1; ++dh)
          for (int32_t dw = -1; dw <= 1; ++dw) {
            const int32_t nt = qtT + dt, nh = qtH + dh, nw = qtW + dw;
            if (nt < 0 || nt >= table.tilesT() || nh < 0 || nh >= tH || nw < 0 || nw >= tW) continue;
            require(picked.count((nt * tH + nh) * tW + nw) == 1, "Part A missing 3x3x3 local neighbor");
          }
    }
    // Head 1: constant 0.26516503f row -> all 288 tiles must pass without ULP drop.
    for (int32_t qt : {0, 143, V - 1}) {
      const int32_t *row = sel + (size_t(1) * V + qt) * topk;
      for (int32_t u = 0; u < V; ++u)
        require(row[u] == u, std::format("Part A constant row tile {} slot {} expected {}, got {}", qt, u, u, row[u]));
    }
  }

  // Part B: Finite extreme-range K = [-65504, -65504, +65504] across 3 equal video tiles -> kmean = -21834.7,
  // centered PK - kmean = +87338.7 > FP16_MAX. Verifies 0.5x scaling in dit_vsa_residual_prep keeps output finite
  // and matches dense attention when the extreme +65504 tile is in the unselected residual.
  {
    ops::SequenceLayout lay;
    lay.text = 0;
    lay.audio = 0;
    lay.frames = 12;
    lay.gridH = 4;
    lay.gridW = 4;
    lay.tokensPerFrame = 16;
    lay.tailPad = H3_VSA_TILE;

    ops::VsaSpec spec;
    spec.dense = true;
    spec.trainingFreeSparsity = 0.67;  // keep 1 of 3 video tiles
    spec.localRadiusT = -1;
    spec.localRadiusHW = -1;
    spec.solResidual = true;

    ops::VsaTable table(lay, spec);
    require(table.videoTiles() == 3 && table.topk() == 1, "Part B must have V=3, topk=1");
    table.upload(backend);
    model::MemoryPlan plan(backend, lay, 0, &table);

    ops::AttentionBuffers attn;
    attn.qHalf = plan.view(model::Tensor::QueryHalf);
    attn.kHalf = plan.view(model::Tensor::KeyHalf);
    attn.v = plan.view(model::Tensor::Value);
    attn.qInt8 = plan.view(model::Tensor::QueryInt8);
    attn.kInt8 = plan.view(model::Tensor::KeyInt8);
    attn.qScale = plan.view(model::Tensor::QueryScale);
    attn.kScale = plan.view(model::Tensor::KeyScale);
    attn.keyMean = plan.view(model::Tensor::KeyMean);
    attn.keyMeanPartial = plan.view(model::Tensor::KeyMeanPartial);
    attn.rows = lay.rows();
    attn.paddedRows = lay.paddedRows();

    ops::VsaBuffers vb;
    vb.pooledQ = plan.view(model::Tensor::PooledQ);
    vb.pooledK = plan.view(model::Tensor::PooledK);
    vb.pooledV = plan.view(model::Tensor::PooledV);
    vb.pooledKHalf = plan.view(model::Tensor::PooledKHalf);
    vb.pooledVHalf = plan.view(model::Tensor::PooledVHalf);
    vb.outC = plan.view(model::Tensor::OutC);
    vb.selected = plan.view(model::Tensor::Selected);
    vb.scores = plan.view(model::Tensor::VsaScores);
    vb.lse = plan.view(model::Tensor::VsaLse);

    const int32_t M = lay.rows(), Spad = lay.paddedRows(), H = H3_DIT_HEADS, D = H3_DIT_HEAD_DIM;
    auto *qh = static_cast<uint16_t *>(attn.qHalf.contents());
    auto *kh = static_cast<uint16_t *>(attn.kHalf.contents());
    auto *vh = static_cast<uint16_t *>(attn.v.contents());
    std::memset(qh, 0, size_t(H) * Spad * D * 2);
    std::memset(kh, 0, size_t(H) * Spad * D * 2);
    std::memset(vh, 0, size_t(H) * Spad * D * 2);

    const float k0Vals[3] = {-65504.0f, -65504.0f, 65504.0f};
    const float vVals[3] = {-2.0f, -1.0f, 5.0f};
    const auto &tw = table.tileWords();
    for (int32_t h = 0; h < H; ++h) {
      for (int32_t j = 0; j < 3; ++j) {
        const int32_t r0 = tw[2 * j], nr = tw[2 * j + 1];
        for (int32_t r = r0; r < r0 + nr; ++r) {
          const size_t base = (size_t(h) * Spad + r) * D;
          // Small positive Q on dim 0 so Q * (PK[2] - kmean) ~ +11 > 0, making unselected tile 2 dominant!
          qh[base + 0] = f32ToF16(1.25e-4f);
          kh[base + 0] = f32ToF16(k0Vals[j]);
          for (int32_t d = 0; d < D; ++d) vh[base + d] = f32ToF16(vVals[j]);
        }
      }
    }

    auto outDense = allocate(backend, uint64_t(M) * H3_DIT_INNER * 2, "ext_out_dense");
    const BufferView outRes = plan.view(model::Tensor::AttentionOut);
    {
      Encoder e(backend);
      ops::quantize(e, attn);
      ops::vsaAttention(e, prof, table, attn, {}, {}, vb, outDense, true);
      (void)run(backend, e);
    }
    // Force SEL to pick tile 0 so extreme tile 2 (+65504, PK - kmean = +87338.7) is in the Sol residual.
    auto *sel = static_cast<int32_t *>(vb.selected.contents());
    for (size_t i = 0; i < size_t(H) * 3; ++i) sel[i] = 0;
    {
      Encoder e(backend);
      ops::vsaPool(e, table, attn, {}, {}, {}, vb);
      ops::vsaAttention(e, prof, table, attn, {}, {}, vb, outRes, false);
      ops::vsaResidualMerge(e, prof, table, attn, vb, outRes);
      (void)run(backend, e);
    }

    const auto *ref = static_cast<const uint16_t *>(outDense.contents());
    const auto *got = static_cast<const uint16_t *>(outRes.contents());
    double sumSqErr = 0.0, sumSqRef = 0.0;
    for (int32_t r = 0; r < M; ++r)
      for (int32_t c = 0; c < H3_DIT_INNER; ++c) {
        const size_t i = size_t(r) * H3_DIT_INNER + c;
        const float a = bf16ToF32(ref[i]), b = bf16ToF32(got[i]);
        require(std::isfinite(b), std::format("Part B extreme-K residual produced non-finite value at ({}, {})", r, c));
        sumSqErr += double(a - b) * double(a - b);
        sumSqRef += double(a) * double(a);
      }
    const double rel = std::sqrt(sumSqErr / sumSqRef);
    require(rel < 0.05, std::format("Part B extreme-K residual relRMS {:.4f} >= 0.05", rel));
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "usage: video-vsa-residual METALLIB");
      if (splash::metal::probeDeviceCapabilities().appleGpuFamily < 10) {
        std::cout << "video_vsa_residual_metal_test: SKIP (needs an Apple10+ GPU)\n";
        return 0;
      }
      metal::MetalBackend backend(argv[1]);
      ops::checkRegisterLayout(backend);
      const auto &prof = device::selectProfile(backend.capabilities());
      checkLocalNeighborhoodRouting(backend);
      checkSolResidualIdentity(backend, prof);
      checkDynamicThresholdRoutingAndResidual(backend, prof);
      checkDynamicLocalLargeGridAndExtremeK(backend, prof);
      std::cout << "video_vsa_residual_metal_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "video_vsa_residual_metal_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
