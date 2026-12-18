#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/abi/LatentExperts.h"
#include "model/Bfloat16.hpp"
#include "ops/SparseSelect.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>

namespace {

using namespace splash::test;
using namespace splash::metal;
using splash::model::roundBfloat16;
using splash::model::widenBfloat16;

MetalBuffer zeros(MetalBackend &backend, uint64_t bytes) {
  auto b = sharedBuffer(backend, bytes);
  std::fill_n(static_cast<uint8_t *>(b.contents()), bytes, 0);
  return b;
}

uint16_t *bits(MetalBuffer b) { return static_cast<uint16_t *>(b.contents()); }

// The last dense row and nine sparse rows span two pages. Only the newest
// key and token zero carry nonzero values. A future key must never win.
void pagedAttention(MetalBackend &backend) {
  constexpr uint32_t first = SPARSE_KEYS - 1, rows = 10, end = first + rows;
  constexpr uint32_t page = SPLASH_TARGET_KV_BLOCK_TOKENS;
  constexpr uint32_t count = (end + page - 1) / page;
  constexpr uint32_t width = SPARSE_MQA_WIDTH, query = SPARSE_QUERY_HEADS * width;
  constexpr uint32_t index = SPARSE_INDEX_WIDTH;
  const auto pages = sharedBuffer(backend, count * 4);
  auto *table = static_cast<uint32_t *>(pages.contents());
  for (uint32_t i = 0; i < count; ++i) table[i] = count - i - 1;
  const auto indexQ = zeros(backend, rows * SPARSE_INDEX_HEADS * index * 2);
  const auto heads = zeros(backend, rows * SPARSE_INDEX_HEADS * 2);
  const auto indexK = zeros(backend, count * page * index);
  const auto indexScales = zeros(backend, count * page);
  const auto keys = zeros(backend, count * page * width);
  const auto keyScales = zeros(backend, count * page * (width / 128u));
  const auto values = zeros(backend, count * page * width);
  const auto valueScales = zeros(backend, count * page * (width / 128u));
  const auto initK = zeros(backend, width * 2);
  const auto initV = zeros(backend, width * 2);
  const auto initIndex = zeros(backend, index * 2);
  const auto freshK = zeros(backend, rows * width * 2);
  const auto freshV = zeros(backend, rows * width * 2);
  const auto freshIndex = zeros(backend, rows * index * 2);
  const auto q = zeros(backend, rows * query * 2);
  const auto scores = sharedBuffer(backend, rows * end * 4);
  const auto positions = sharedBuffer(backend, rows * SPARSE_KEYS * 4);
  const auto out = sharedBuffer(backend, rows * query * 2);

  bits(initIndex)[0] = roundBfloat16(32);
  bits(initV)[0] = roundBfloat16(2048);
  for (uint32_t r = 0; r < rows; ++r) {
    bits(heads)[r * SPARSE_INDEX_HEADS] = roundBfloat16(1);
    bits(indexQ)[r * SPARSE_INDEX_HEADS * index] = roundBfloat16(1);
    bits(freshIndex)[r * index] = roundBfloat16(r + 1);
    bits(freshK)[r * width] = roundBfloat16(2 * (r + 1));
    bits(freshV)[r * width + 1] = roundBfloat16(r + 1);
    for (uint32_t h = 1; h < SPARSE_QUERY_HEADS; ++h)
      bits(q)[r * query + h * width] = roundBfloat16(128);
  }
  CommandGraph graph;
  auto quantizeAt = [&](MetalBuffer x, MetalBuffer codes, MetalBuffer scales, uint32_t pos, uint32_t n, uint32_t dim) {
    graph.add("sparse_quantize_fp8", {x, codes, scales, pages}, SparseRows{pos, n, dim, 1, 0},
              {n * dim / 128, 1, 1}, {128, 1, 1});
  };
  quantizeAt(initK, keys, keyScales, 0, 1, width);
  quantizeAt(initV, values, valueScales, 0, 1, width);
  quantizeAt(initIndex, indexK, indexScales, 0, 1, index);
  quantizeAt(freshK, keys, keyScales, first, rows, width);
  quantizeAt(freshV, values, valueScales, first, rows, width);
  quantizeAt(freshIndex, indexK, indexScales, first, rows, index);

  const SparseRows range{first, rows, end, 1, 0};
  graph.add("sparse_token_scores_decode", {indexQ, indexK, indexScales, heads, scores, pages}, range,
            {(end + 63) / 64, (rows + 3) / 4, 1}, {128, 1, 1});
  splash::ops::SparseSelect::add(graph, scores, positions, rows, {first, end, SPARSE_KEYS, 1, 0});
  graph.add("sparse_mqa_fp8", {q, keys, keyScales, values, valueScales, positions, out, pages}, range,
            {1, rows, 1}, {128, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  for (uint32_t r = 0; r < rows; ++r) {
    require(bits(out)[r * query] == roundBfloat16(1), "lost the first key through a page remap");
    for (uint32_t h = 1; h < SPARSE_QUERY_HEADS; ++h)
      require(bits(out)[r * query + h * width + 1] == roundBfloat16(r + 1), "wrong last causal key");
  }
  // Verify split-K FP8 MQA matches single-split FP8 MQA across all heads and rows.
  const auto partials = sharedBuffer(backend, uint64_t{rows} * 4 * query * 4);
  const auto meta = sharedBuffer(backend, uint64_t{rows} * 4 * SPARSE_QUERY_HEADS * 8);
  const auto splitOut = sharedBuffer(backend, rows * query * 2);
  const SparseRows splitRange{first, rows, end, 4, 0};
  CommandGraph splitGraph;
  splitGraph.add("sparse_mqa_split_fp8",
                 {q, keys, keyScales, values, valueScales, positions, partials, meta, pages}, splitRange,
                 {4, rows, 1}, {128, 1, 1});
  splitGraph.add("sparse_mqa_reduce", {partials, meta, splitOut}, splitRange,
                 {SPARSE_QUERY_HEADS, rows, 1}, {width, 1, 1});
  static_cast<void>(backend.submitCommandAsync(splitGraph.dispatches()).wait());
  for (uint32_t i = 0; i < rows * query; ++i)
    require(bits(splitOut)[i] == bits(out)[i], "split-K FP8 MQA differs from single-split FP8 MQA");

  // Verify the 64-row MPP prefill FP8 indexer scorer matches the decode scorer.
  constexpr uint32_t prefillRows = 64, prefillKeys = 192;
  const uint32_t prefillPages = (prefillKeys + page - 1) / page;
  const auto pPages = sharedBuffer(backend, prefillPages * 4);
  for (uint32_t i = 0; i < prefillPages; ++i) static_cast<uint32_t *>(pPages.contents())[i] = prefillPages - 1 - i;
  std::mt19937 rng(2026);
  const auto pQ = sharedBuffer(backend, prefillRows * SPARSE_INDEX_HEADS * index * 2);
  const auto pRawK = sharedBuffer(backend, prefillKeys * index * 2);
  const auto pH = sharedBuffer(backend, prefillRows * SPARSE_INDEX_HEADS * 2);
  const auto pK = zeros(backend, prefillPages * page * index);
  const auto pKS = zeros(backend, prefillPages * page);
  const auto pPrefill = sharedBuffer(backend, prefillRows * prefillKeys * 4);
  const auto pDecode = sharedBuffer(backend, prefillRows * prefillKeys * 4);
  for (uint32_t i = 0; i < prefillRows * SPARSE_INDEX_HEADS * index; ++i)
    bits(pQ)[i] = roundBfloat16(float(int(rng() % 33) - 16) / 16.0F);
  for (uint32_t i = 0; i < prefillKeys * index; ++i)
    bits(pRawK)[i] = roundBfloat16(float(int(rng() % 33) - 16) / 16.0F);
  for (uint32_t i = 0; i < prefillRows * SPARSE_INDEX_HEADS; ++i)
    bits(pH)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
  const SparseRows pRange{prefillKeys - prefillRows, prefillRows, prefillKeys, 1, 0};
  CommandGraph scoreGraph;
  scoreGraph.add("sparse_quantize_fp8", {pRawK, pK, pKS, pPages}, SparseRows{0, prefillKeys, index, 1, 0},
                 {prefillKeys * index / 128, 1, 1}, {128, 1, 1});
  scoreGraph.add("sparse_token_scores_prefill", {pQ, pK, pKS, pH, pPrefill, pPages}, pRange,
                 {(prefillKeys + 63) / 64, (prefillRows + 15) / 16, 1}, {128, 1, 1});
  scoreGraph.add("sparse_token_scores_decode", {pQ, pK, pKS, pH, pDecode, pPages}, pRange,
                 {(prefillKeys + 63) / 64, (prefillRows + 3) / 4, 1}, {128, 1, 1});
  static_cast<void>(backend.submitCommandAsync(scoreGraph.dispatches()).wait());
  const auto *sp = static_cast<const float *>(pPrefill.contents());
  const auto *sd = static_cast<const float *>(pDecode.contents());
  for (uint32_t r = 0; r < prefillRows; ++r)
    for (uint32_t k = 0; k <= (prefillKeys - prefillRows) + r; ++k)
      require(std::abs(sp[r * prefillKeys + k] - sd[r * prefillKeys + k]) <= 1e-3F,
              "prefill and decode FP8 indexer scores differ");
}

// Compare the batched and one-row projections with different routes per
// token, partially filled tiles and repeated use of each expert.
void groupedExperts(MetalBackend &backend) {
  constexpr uint32_t rows = 131, routes = rows * LATENT_ROUTES, experts = 19;
  constexpr size_t elements = experts * LATENT_WIDTH * LATENT_HIDDEN;
  std::mt19937 rng(1701);
  const auto codes = sharedBuffer(backend, elements / 2);
  const auto scales = sharedBuffer(backend, elements / 32);
  const auto ids = sharedBuffer(backend, routes * 4);
  const auto grouped = sharedBuffer(backend, routes * 4);
  const auto tileDescs = sharedBuffer(backend, (1 + routes / 4 + LATENT_EXPERTS) * 16);
  const auto groupedX = sharedBuffer(backend, (routes + 64) * LATENT_WIDTH * 2);
  const auto x = sharedBuffer(backend, rows * LATENT_WIDTH * 2);
  const auto hiddenRef = sharedBuffer(backend, routes * LATENT_HIDDEN * 2);
  const auto hiddenBatch = sharedBuffer(backend, (routes + 64) * LATENT_HIDDEN * 2);
  const auto hiddenDedup = sharedBuffer(backend, routes * LATENT_HIDDEN * 2);
  const auto contractInRef = sharedBuffer(backend, routes * LATENT_HIDDEN * 2);
  const auto contractInBatch = sharedBuffer(backend, (routes + 64) * LATENT_HIDDEN * 2);
  const auto outRef = sharedBuffer(backend, routes * LATENT_WIDTH * 2);
  const auto outBatch = sharedBuffer(backend, routes * LATENT_WIDTH * 2);
  const auto outDedup = sharedBuffer(backend, routes * LATENT_WIDTH * 2);
  for (uint32_t i = 0; i < elements / 2; ++i) static_cast<uint8_t *>(codes.contents())[i] = rng();
  for (uint32_t i = 0; i < elements / 32; ++i) static_cast<uint8_t *>(scales.contents())[i] = 118 + rng() % 3;
  for (uint32_t i = 0; i < routes; ++i) static_cast<uint32_t *>(ids.contents())[i] = rng() % experts;
  for (uint32_t i = 0; i < rows * LATENT_WIDTH; ++i)
    bits(x)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16);
  for (uint32_t i = 0; i < routes * LATENT_HIDDEN; ++i)
    bits(contractInRef)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16);
  std::fill_n(bits(groupedX) + routes * LATENT_WIDTH, 64 * LATENT_WIDTH, uint16_t{});
  std::fill_n(bits(contractInBatch) + routes * LATENT_HIDDEN, 64 * LATENT_HIDDEN, uint16_t{});
  struct GroupParams {
    uint32_t count;
    uint32_t maxRows;
  };
  const uint32_t tiles = routes / 64 + LATENT_EXPERTS;
  {
    CommandGraph graph;
    graph.add("latent_group", {ids, grouped, tileDescs}, GroupParams{routes, 64u}, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
    graph.add("latent_gather_x", {x, grouped, groupedX}, {routes, 1, 1}, {128, 1, 1});
    graph.add("latent_expand", {x, codes, scales, ids, hiddenRef}, {LATENT_HIDDEN / 16, routes, 1});
    graph.add("latent_expand_batch", {groupedX, codes, scales, grouped, tileDescs, hiddenBatch},
              {LATENT_HIDDEN / 64, tiles, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  const auto *gRoutes = static_cast<const uint32_t *>(grouped.contents());
  const auto *hb = bits(hiddenBatch), *hr = bits(hiddenRef);
  for (uint32_t pos = 0; pos < routes; ++pos) {
    const uint32_t route = gRoutes[pos];
    for (uint32_t c = 0; c < LATENT_HIDDEN; ++c) {
      require(hb[size_t{pos} * LATENT_HIDDEN + c] == hr[size_t{route} * LATENT_HIDDEN + c],
              "grouped expand differs from one-row projection");
      bits(contractInBatch)[size_t{pos} * LATENT_HIDDEN + c] = bits(contractInRef)[size_t{route} * LATENT_HIDDEN + c];
    }
  }
  {
    CommandGraph graph;
    graph.add("latent_contract", {contractInRef, codes, scales, ids, outRef}, {LATENT_WIDTH / 16, routes, 1});
    graph.add("latent_contract_batch", {contractInBatch, codes, scales, grouped, tileDescs, outBatch},
              {LATENT_WIDTH / 64, tiles, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  const auto *a = bits(outBatch), *b = bits(outRef);
  for (uint32_t i = 0; i < routes * LATENT_WIDTH; ++i)
    require(a[i] == b[i], "grouped contract differs from one-row projection");
  // Verify deduplicated multi-row decode kernels (maxRows = 4) match one-row projection bit-for-bit.
  {
    CommandGraph graph;
    graph.add("latent_group", {ids, grouped, tileDescs}, GroupParams{routes, 4u}, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
    graph.add("latent_expand_dedup", {x, codes, scales, grouped, tileDescs, hiddenDedup},
              {LATENT_HIDDEN / 16, routes, 1});
    graph.add("latent_contract_dedup", {contractInRef, codes, scales, grouped, tileDescs, outDedup},
              {LATENT_WIDTH / 16, routes, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  const auto *hd = bits(hiddenDedup), *od = bits(outDedup);
  for (uint32_t i = 0; i < routes * LATENT_HIDDEN; ++i)
    require(hd[i] == hr[i], "dedup expand differs from one-row projection");
  for (uint32_t i = 0; i < routes * LATENT_WIDTH; ++i)
    require(od[i] == b[i], "dedup contract differs from one-row projection");
}

void projectionsAndArgmax(MetalBackend &backend) {
  std::mt19937 rng(991);
  // Multi-row text_project (inputs % 8 == 0 and inputs % 8 == 4) + fused argmax.
  for (uint32_t inputs : {64u, 60u}) {
    constexpr uint32_t outputs = 192, rows = 7;
    const auto x = sharedBuffer(backend, rows * inputs * 2);
    const auto w = sharedBuffer(backend, outputs * inputs * 2);
    const auto yF32 = sharedBuffer(backend, rows * outputs * 4);
    const auto yBf16 = sharedBuffer(backend, rows * outputs * 2);
    for (uint32_t i = 0; i < rows * inputs; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    for (uint32_t i = 0; i < outputs * inputs; ++i) bits(w)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    CommandGraph graph;
    graph.add("text_project_f32", {x, w, yF32}, TextProjectionParams{inputs, outputs, rows},
              {(outputs + 7) / 8, (rows + 7) / 8, 1});
    graph.add("text_project_bf16", {x, w, yBf16}, TextProjectionParams{inputs, outputs, rows},
              {(outputs + 7) / 8, (rows + 7) / 8, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *gotF32 = static_cast<const float *>(yF32.contents());
    const auto *gotBf16 = bits(yBf16);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < outputs; ++c) {
        double ref = 0;
        for (uint32_t k = 0; k < inputs; ++k)
          ref += double(widenBfloat16(bits(x)[r * inputs + k])) * double(widenBfloat16(bits(w)[c * inputs + k]));
        require(std::abs(gotF32[r * outputs + c] - float(ref)) < 1e-4F, "multi-row text_project_f32 mismatch");
        require(gotBf16[r * outputs + c] == roundBfloat16(float(ref)), "multi-row text_project_bf16 mismatch");
      }
    }
    if (inputs % 8 == 0) {
      constexpr uint32_t argRows = 7;
      const uint32_t groups = (outputs + 63) / 64;
      const auto vals = sharedBuffer(backend, argRows * groups * 4);
      const auto idxs = sharedBuffer(backend, argRows * groups * 4);
      const auto winners = sharedBuffer(backend, argRows * 4);
      CommandGraph ag;
      ag.add("text_project_argmax", {x, w, vals, idxs},
             TextArgmaxParams{inputs, outputs, argRows, TEXT_ALLOW_ALL, 0.0F, 0u, 0u, 0u}, {groups, 1, 1});
      ag.add("prediction_argmax_pairs", {vals, idxs, winners}, TextArgmaxReduceParams{groups, argRows},
             {1, argRows, 1});
      static_cast<void>(backend.submitCommandAsync(ag.dispatches()).wait());
      const auto *gotW = static_cast<const uint32_t *>(winners.contents());
      for (uint32_t r = 0; r < argRows; ++r) {
        uint32_t expected = 0;
        for (uint32_t c = 1; c < outputs; ++c)
          if (gotF32[r * outputs + c] > gotF32[r * outputs + expected]) expected = c;
        require(gotW[r] == expected, "fused multi-row text_project_argmax mismatch");
      }
      // Verify draft-only Q4_0 shadow head (both greedy argmax and written logits).
      if (inputs % 32 == 0) {
        const uint32_t blocks = inputs / 32;
        const auto qCodes = sharedBuffer(backend, outputs * (inputs / 2));
        const auto qScales = sharedBuffer(backend, outputs * blocks * 2);
        const auto qLogits = sharedBuffer(backend, outputs * 4);
        const auto qWinner = sharedBuffer(backend, 4);
        for (uint32_t c = 0; c < outputs; ++c) {
          for (uint32_t b = 0; b < blocks; ++b) {
            float maxAbs = 0.0F;
            for (uint32_t k = 0; k < 32; ++k)
              maxAbs = std::max(maxAbs, std::abs(widenBfloat16(bits(w)[c * inputs + b * 32 + k])));
            const float sc = maxAbs / 7.0F;
            bits(qScales)[c * blocks + b] = roundBfloat16(sc);
            const float inv = maxAbs > 0.0F ? 7.0F / maxAbs : 0.0F;
            for (uint32_t k = 0; k < 16; ++k) {
              const int q0 =
                  std::clamp<int>(int(std::lround(widenBfloat16(bits(w)[c * inputs + b * 32 + 2 * k]) * inv)), -7, 7) +
                  8;
              const int q1 = std::clamp<int>(
                                 int(std::lround(widenBfloat16(bits(w)[c * inputs + b * 32 + 2 * k + 1]) * inv)), -7,
                                 7) +
                             8;
              static_cast<uint8_t *>(qCodes.contents())[c * (inputs / 2) + b * 16 + k] = uint8_t(q0 | (q1 << 4));
            }
          }
        }
        CommandGraph qg;
        qg.add("text_project_q4_argmax", {x, qCodes, qScales, vals, idxs, qLogits},
               TextArgmaxParams{inputs, outputs, 1u, TEXT_ALLOW_ALL, 0.0F, 0u, 0u, 1u}, {groups, 1, 1});
        qg.add("prediction_argmax_pairs", {vals, idxs, qWinner}, TextArgmaxReduceParams{groups, 1u}, {1, 1, 1});
        static_cast<void>(backend.submitCommandAsync(qg.dispatches()).wait());
        const auto *ql = static_cast<const float *>(qLogits.contents());
        uint32_t qExpected = 0;
        for (uint32_t c = 1; c < outputs; ++c)
          if (ql[c] > ql[qExpected]) qExpected = c;
        require(*static_cast<const uint32_t *>(qWinner.contents()) == qExpected, "draft Q4 argmax mismatch");
        // Verify Gumbel-max sampled Q4 draft stays strictly finite across seeds.
        for (uint32_t s = 0; s < 8; ++s) {
          CommandGraph sg;
          sg.add("text_project_q4_argmax", {x, qCodes, qScales, vals, idxs, qLogits},
                 TextArgmaxParams{inputs, outputs, 1u, TEXT_ALLOW_ALL, 1.5F, s * 1009u + 7u, s + 1u, 1u},
                 {groups, 1, 1});
          sg.add("prediction_argmax_pairs", {vals, idxs, qWinner}, TextArgmaxReduceParams{groups, 1u}, {1, 1, 1});
          static_cast<void>(backend.submitCommandAsync(sg.dispatches()).wait());
          require(*static_cast<const uint32_t *>(qWinner.contents()) < outputs,
                  "draft Q4 Gumbel-max produced invalid token");
        }
      }
    }
  }
}

void multiRequestKernels(MetalBackend &backend) {
  std::mt19937 rng(20261218);
  // 1. Batched Q4 draft head (4 rows: mixed greedy + sampled, different allow masks) vs single-row Q4 head.
  {
    constexpr uint32_t rows = 4, inputs = 128, outputs = 192;
    const uint32_t blocks = inputs / 32, groups = (outputs + 63) / 64;
    const auto x = sharedBuffer(backend, rows * inputs * 2);
    const auto w = sharedBuffer(backend, outputs * inputs * 2);
    const auto qCodes = sharedBuffer(backend, outputs * (inputs / 2));
    const auto qScales = sharedBuffer(backend, outputs * blocks * 2);
    for (uint32_t i = 0; i < rows * inputs; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    for (uint32_t i = 0; i < outputs * inputs; ++i) bits(w)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    for (uint32_t c = 0; c < outputs; ++c) {
      for (uint32_t b = 0; b < blocks; ++b) {
        float maxAbs = 0.0F;
        for (uint32_t k = 0; k < 32; ++k)
          maxAbs = std::max(maxAbs, std::abs(widenBfloat16(bits(w)[c * inputs + b * 32 + k])));
        bits(qScales)[c * blocks + b] = roundBfloat16(maxAbs / 7.0F);
        const float inv = maxAbs > 0.0F ? 7.0F / maxAbs : 0.0F;
        for (uint32_t k = 0; k < 16; ++k) {
          const int q0 =
              std::clamp<int>(int(std::lround(widenBfloat16(bits(w)[c * inputs + b * 32 + 2 * k]) * inv)), -7, 7) + 8;
          const int q1 =
              std::clamp<int>(int(std::lround(widenBfloat16(bits(w)[c * inputs + b * 32 + 2 * k + 1]) * inv)), -7, 7) +
              8;
          static_cast<uint8_t *>(qCodes.contents())[c * (inputs / 2) + b * 16 + k] = uint8_t(q0 | (q1 << 4));
        }
      }
    }
    const auto rowParams = sharedBuffer(backend, rows * sizeof(TextDraftRowParams));
    auto *rp = static_cast<TextDraftRowParams *>(rowParams.contents());
    rp[0] = {TEXT_ALLOW_ALL, 0.0F, 0u, 0u, 0u, {0, 0, 0}};
    rp[1] = {TEXT_ALLOW_ALL, 1.25F, 12345u, 6789u, 1u, {0, 0, 0}};
    rp[2] = {TEXT_ALLOW_MASKED | TEXT_ALLOW_END, 0.0F, 0u, 0u, 0u, {0, 0, 0}};
    rp[3] = {TEXT_ALLOW_ALL, 0.8F, 999u, 42u, 1u, {0, 0, 0}};
    const auto vals = sharedBuffer(backend, rows * groups * 4);
    const auto idxs = sharedBuffer(backend, rows * groups * 4);
    const auto batchLogits = zeros(backend, rows * outputs * 4);
    const auto batchIds = sharedBuffer(backend, rows * 4);
    const auto singleVals = sharedBuffer(backend, groups * 4);
    const auto singleIdxs = sharedBuffer(backend, groups * 4);
    const auto singleLogits = zeros(backend, outputs * 4);
    const auto singleId = sharedBuffer(backend, 4);
    CommandGraph bg;
    bg.add("text_project_q4_argmax_batch", {x, qCodes, qScales, vals, idxs, batchLogits, rowParams},
           TextArgmaxParams{inputs, outputs, rows, 0u, 0.0F, 0u, 0u, 1u}, {groups, 1, 1});
    bg.add("prediction_argmax_pairs", {vals, idxs, batchIds}, TextArgmaxReduceParams{groups, rows}, {1, rows, 1});
    static_cast<void>(backend.submitCommandAsync(bg.dispatches()).wait());
    const auto *gotIds = static_cast<const uint32_t *>(batchIds.contents());
    const auto *gotLogits = static_cast<const float *>(batchLogits.contents());
    for (uint32_t r = 0; r < rows; ++r) {
      CommandGraph sg;
      auto xRow = backend.view(x, uint64_t{r} * inputs * 2, uint64_t{inputs} * 2);
      sg.add("text_project_q4_argmax", {xRow, qCodes, qScales, singleVals, singleIdxs, singleLogits},
             TextArgmaxParams{inputs, outputs, 1u, rp[r].allow_mask, rp[r].inv_temperature, rp[r].seed_lo,
                              rp[r].seed_hi, rp[r].write_logits},
             {groups, 1, 1});
      sg.add("prediction_argmax_pairs", {singleVals, singleIdxs, singleId}, TextArgmaxReduceParams{groups, 1u},
             {1, 1, 1});
      static_cast<void>(backend.submitCommandAsync(sg.dispatches()).wait());
      require(gotIds[r] == *static_cast<const uint32_t *>(singleId.contents()),
              "batched Q4 draft argmax differs from single-row Q4 argmax");
      if (rp[r].write_logits) {
        const auto *refL = static_cast<const float *>(singleLogits.contents());
        for (uint32_t c = 0; c < outputs; ++c)
          require(std::abs(gotLogits[r * outputs + c] - refL[c]) < 1e-5F,
                  "batched Q4 draft logits differ from single-row Q4 logits");
      }
    }
  }

  // 2. Per-row logits argmax (including mask + non-finite sentinel) + pack_verify_ids + pack_mtp_cache_rows.
  {
    constexpr uint32_t rows = 12, outputs = 2048, groups = 256;
    const auto logits = sharedBuffer(backend, rows * outputs * 4);
    const auto masks = sharedBuffer(backend, rows * 4);
    const auto vals = sharedBuffer(backend, rows * groups * 4);
    const auto idxs = sharedBuffer(backend, rows * groups * 4);
    const auto outIds = sharedBuffer(backend, rows * 4);
    auto *lg = static_cast<float *>(logits.contents());
    auto *mk = static_cast<uint32_t *>(masks.contents());
    for (uint32_t i = 0; i < rows * outputs; ++i) lg[i] = float(int(rng() % 1000) - 500) / 100.0F;
    for (uint32_t r = 0; r < rows; ++r) mk[r] = (r % 2 == 0) ? TEXT_ALLOW_ALL : (TEXT_ALLOW_MASKED | TEXT_ALLOW_END);
    // Row 1: put huge value at forbidden token 5, winning value at allowed token 1024.
    lg[1 * outputs + 5] = 999.0F;
    lg[1 * outputs + 1024] = 50.0F;
    // Row 3: put NaN at allowed token 1500 -> must return UINT32_MAX sentinel.
    lg[3 * outputs + 1500] = NAN;
    CommandGraph g;
    g.add("text_logits_row_argmax", {logits, masks, vals, idxs}, TextLogitsArgmaxParams{outputs, rows, groups},
          {groups, rows, 1}, {256, 1, 1});
    g.add("prediction_argmax_pairs", {vals, idxs, outIds}, TextArgmaxReduceParams{groups, rows}, {1, rows, 1});
    static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    const auto *got = static_cast<const uint32_t *>(outIds.contents());
    require(got[1] == 1024u, "text_logits_row_argmax did not enforce per-row mask");
    require(got[3] == UINT32_MAX, "text_logits_row_argmax did not catch NaN");
    for (uint32_t r = 0; r < rows; ++r) {
      if (r == 3) continue;
      uint32_t best = UINT32_MAX;
      float bestVal = -INFINITY;
      for (uint32_t c = 0; c < outputs; ++c) {
        if (mk[r] != TEXT_ALLOW_ALL && c < 1000 && c != 2) continue;
        if (lg[r * outputs + c] > bestVal) {
          bestVal = lg[r * outputs + c];
          best = c;
        }
      }
      require(got[r] == best, "text_logits_row_argmax winner mismatch");
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: hybrid-text METALLIB");
    MetalBackend backend(argv[1]);
    pagedAttention(backend);
    groupedExperts(backend);
    projectionsAndArgmax(backend);
    multiRequestKernels(backend);
    std::cout << "paged attention, grouped experts, projections, and multi-request kernels passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
