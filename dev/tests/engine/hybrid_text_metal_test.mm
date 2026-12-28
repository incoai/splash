#include "Bfloat16.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "engine/Cache.hpp"
#include "engine/KvPool.hpp"
#include "engine/ResidentKvMemory.hpp"
#include "metal/Allocation.hpp"
#include "metal/abi/DeltaProduct.h"
#include "metal/abi/LatentExperts.h"
#include "metal/abi/QuantTables.h"
#include "model/DFlashDraft.hpp"
#include "model/GgufPreparation.hpp"
#include "model/LatentExpertStore.hpp"
#include "model/NemoChonk.hpp"
#include "model/NemoMlx.hpp"
#include "model/ResidentDecoder.hpp"
#include "model/StepScratch.hpp"
#include "model/WeightSource.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/HybridText.hpp"
#include "ops/Pixtral.hpp"
#include "ops/RowCopy.hpp"
#include "ops/SparseSelect.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <thread>
#include <unistd.h>

namespace {

using namespace splash::test;
using namespace splash::metal;
using splash::ops::SparseHistory;
using splash::roundBfloat16;
using splash::widenBfloat16;

MetalBuffer zeros(MetalBackend &backend, uint64_t bytes) {
  auto b = sharedBuffer(backend, bytes);
  std::fill_n(static_cast<uint8_t *>(b.contents()), bytes, 0);
  return b;
}

uint16_t *bits(MetalBuffer b) { return static_cast<uint16_t *>(b.contents()); }

MetalBuffer halfScales(MetalBackend &backend, const MetalBuffer &bf16) {
  auto result = sharedBuffer(backend, bf16.sizeBytes());
  std::transform(bits(bf16), bits(bf16) + bf16.sizeBytes() / 2, static_cast<_Float16 *>(result.contents()),
                 [](uint16_t scale) { return static_cast<_Float16>(widenBfloat16(scale)); });
  return result;
}

// Slice a projection across a 64-element boundary, including a product that
// rounds differently if the bias is added before the BF16 multiply rounds.
void nanoMlxDense() {
  using splash::model::SourceTensor;
  std::array<uint8_t, 128> codes{};
  for (size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<uint8_t>(i + 128);
  std::array<uint16_t, 2> scales = {roundBfloat16(0.0031F), roundBfloat16(0.0123F)};
  std::array<uint16_t, 2> biases = {roundBfloat16(-0.413F), roundBfloat16(-1.65F)};
  auto memory = [](const auto &values) {
    SourceTensor t;
    t.bytes = sizeof(values);
    t.unpack = [&values](uint64_t at, std::span<uint8_t> dst) {
      std::memcpy(dst.data(), reinterpret_cast<const uint8_t *>(values.data()) + at, dst.size());
    };
    return t;
  };
  std::array<uint16_t, 97> result;
  auto bytes = std::span<uint8_t>(reinterpret_cast<uint8_t *>(result.data()), sizeof(result));
  splash::model::NemoMlx::unpack8(memory(codes), memory(scales), memory(biases), 27, bytes);
  for (size_t i = 0; i < result.size(); ++i) {
    const auto source = i + 27;
    const auto group = source / 64;
    const auto product = roundBfloat16(widenBfloat16(scales[group]) * codes[source]);
    require(result[i] == roundBfloat16(widenBfloat16(product) + widenBfloat16(biases[group])),
            "MLX projection changed group alignment or BF16 rounding");
  }
  // Confirm QuantizedFloat16 repacking reads unpacked MLX views (used for DFlash2 output-draft.bin).
  {
    SourceTensor view;
    view.bytes = 128 * 2;
    view.unpack = [c = memory(codes), s = memory(scales), b = memory(biases)](uint64_t at, std::span<uint8_t> dst) {
      splash::model::NemoMlx::unpack8(c, s, b, at / 2, dst);
    };
    std::array<uint16_t, 128> plain{};
    view.read(0, {reinterpret_cast<uint8_t *>(plain.data()), sizeof(plain)});
    SourceTensor plainView;
    plainView.bytes = sizeof(plain);
    plainView.unpack = [&plain](uint64_t at, std::span<uint8_t> dst) {
      std::memcpy(dst.data(), reinterpret_cast<const uint8_t *>(plain.data()) + at, dst.size());
    };
    const auto &fmt = kQuantFormats[GGUF_FMT_AF4G64];
    const uint64_t rowBytes = splash::model::ggufRowBytes(fmt, 64);
    const auto makeRepack = [&](const SourceTensor &src) {
      splash::model::gguf::Repack r{.format = GGUF_FMT_AF4G64, .rows = 2, .columns = 64};
      r.sources.push_back({.name = "output",
                           .type = fmt.ggml_type,
                           .rows = 2,
                           .rowBytes = rowBytes,
                           .safetensors = {.codes = &src},
                           .origin = splash::model::gguf::RowOrigin::QuantizedFloat16,
                           .fileType = splash::model::ggml::kBF16,
                           .fileRowBytes = 64 * 2});
      return r;
    };
    std::vector<uint8_t> viaUnpack(2 * rowBytes), viaPlain(2 * rowBytes);
    splash::model::readRepackRows(makeRepack(view), 0, 2, viaUnpack.data());
    splash::model::readRepackRows(makeRepack(plainView), 0, 2, viaPlain.data());
    require(viaUnpack == viaPlain, "QuantizedFloat16 repack diverged on unpacked MLX view");
  }
}

// Check both shapes, repeated routes and multiple tokens. Scale and bias
// vary across group boundaries. Products are dyadic so reduction order cannot
// change the reference sum.
void affineExperts(MetalBackend &backend, bool expand) {
  // Five route counts reach all five tile sizes and a partial second tile.
  constexpr uint32_t rows = 16, count = rows * LATENT_ROUTES, experts = 5;
  constexpr uint32_t runs[experts] = {5, 12, 26, 42, 75};
  static_assert(std::accumulate(std::begin(runs), std::end(runs), 0u) == count);
  constexpr size_t perExpert = LATENT_WIDTH * LATENT_HIDDEN;
  constexpr size_t biasOffset = size_t{LATENT_EXPERTS} * perExpert / 64;
  const uint32_t inner = expand ? LATENT_WIDTH : LATENT_HIDDEN;
  const uint32_t outer = expand ? LATENT_HIDDEN : LATENT_WIDTH;
  const auto codes = sharedBuffer(backend, perExpert * experts / 4);
  const auto affine = sharedBuffer(backend, (biasOffset + experts * perExpert / 64) * 2);
  const auto ids = sharedBuffer(backend, count * 4);
  const auto x = sharedBuffer(backend, (expand ? rows : count) * inner * 2);
  const auto out = sharedBuffer(backend, (count * outer + 16) * 2);
  auto *packed = static_cast<uint8_t *>(codes.contents());
  auto *routes = static_cast<uint32_t *>(ids.contents());
  std::mt19937 rng(9216);
  for (size_t i = 0; i < perExpert * experts / 4; ++i) packed[i] = static_cast<uint8_t>(rng());
  for (size_t i = 0; i < perExpert * experts / 64; ++i) {
    bits(affine)[i] = roundBfloat16(float(1 + i % 4) / 32);
    bits(affine)[biasOffset + i] = roundBfloat16(-float(i % 7) / 32);
  }
  auto *next = routes;
  for (uint32_t i = 0; i < experts; ++i) next = std::fill_n(next, runs[i], i);
  std::shuffle(routes, routes + count, rng);
  for (uint32_t i = 0; i < (expand ? rows : count) * inner; ++i)
    bits(x)[i] = roundBfloat16(float(int(rng() % 15) - 7) / 16);
  std::fill_n(bits(out) + count * outer, 16, uint16_t{0xaaaa});
  CommandGraph graph;
  graph.add(expand ? "latent_expand_af2g64" : "latent_contract_af2g64", {x, codes, affine, ids, out},
            {outer / 16, count, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  for (uint32_t r = 0; r < count; ++r) {
    const auto base = (expand ? r / LATENT_ROUTES : r) * inner;
    for (uint32_t c : {0u, 1u, 15u, 16u, outer / 2, outer - 1}) {
      float expected = 0;
      for (uint32_t pos = 0; pos < inner; ++pos) {
        const size_t i = routes[r] * perExpert + c * inner + pos;
        const auto v = (packed[i / 4] >> (2 * (i % 4))) & 3;
        const float w = v * widenBfloat16(bits(affine)[i / 64]) + widenBfloat16(bits(affine)[biasOffset + i / 64]);
        expected += w * widenBfloat16(bits(x)[base + pos]);
      }
      if (expand) {
        const auto h = 16.0F * std::tanh(std::max(0.0F, widenBfloat16(roundBfloat16(expected))) / 16.0F);
        expected = h * h;
      }
      const auto actual = widenBfloat16(bits(out)[r * outer + c]);
      require(std::abs(actual - widenBfloat16(roundBfloat16(expected))) <= (expand ? 0.001F : 0.0F),
              "2-bit affine expert differs from scalar reference");
    }
  }
  require(
      std::all_of(bits(out) + count * outer, bits(out) + count * outer + 16, [](uint16_t n) { return n == 0xaaaa; }),
      "affine projection overwrote output");
  // The prefill variant reads rows in grouped order. Expansion writes in
  // that order; contraction must restore the original route order.
  constexpr uint32_t tileCount = count / 64 + LATENT_EXPERTS;
  const auto grouped = sharedBuffer(backend, count * 4);
  const auto desc = sharedBuffer(backend, (2 + tileCount) * 16);
  const auto sortedInput = zeros(backend, (count + 64) * inner * 2);
  const auto batch = sharedBuffer(backend, (count + 64) * outer * 2);
  struct GroupParams {
    uint32_t n, rows, x, y;
  };
  CommandGraph order;
  order.add("latent_group", {ids, grouped, desc},
            GroupParams{count, 64, LATENT_HIDDEN / LATENT_EXPAND_TILE, LATENT_WIDTH / LATENT_CONTRACT_TILE}, {1, 1, 1},
            {LATENT_EXPERTS, 1, 1});
  static_cast<void>(backend.submitCommandAsync(order.dispatches()).wait());
  const auto *permutation = static_cast<const uint32_t *>(grouped.contents());
  for (uint32_t i = 0; i < count; ++i) {
    const auto slot = expand ? permutation[i] / LATENT_ROUTES : permutation[i];
    std::copy_n(bits(x) + slot * inner, inner, bits(sortedInput) + i * inner);
  }
  constexpr uint32_t up = LATENT_EXPAND_TILE, down = LATENT_CONTRACT_TILE;
  const uint32_t tile = expand ? up : down;
  CommandGraph prefill;
  prefill.add(expand ? "latent_expand_batch_af2g64" : "latent_contract_batch_af2g64",
              {sortedInput, codes, affine, grouped, desc, batch}, {outer / tile, tileCount, 1},
              IndirectGrid{desc, expand ? 0u : 16u}, {tile, 1, 1});
  std::fill_n(bits(batch) + count * outer, 64 * outer, uint16_t{0xaaaa});
  static_cast<void>(backend.submitCommandAsync(prefill.dispatches()).wait());
  require(std::all_of(bits(batch) + count * outer, bits(batch) + (count + 64) * outer,
                      [](uint16_t n) { return n == 0xaaaa; }),
          "2-bit prefill wrote beyond the last route");
  for (uint32_t i = 0; i < count; ++i) {
    const auto *ref = bits(out) + (expand ? permutation[i] : i) * outer;
    require(std::equal(ref, ref + outer, bits(batch) + i * outer), "2-bit prefill routed a row incorrectly");
  }
}

// The last dense row and nine sparse rows span two pages. Only the newest
// key and token zero carry nonzero values. A future key must never win.
void pagedAttention(MetalBackend &backend, bool int8Index) {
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
  const auto indexScales = zeros(backend, count * page * SparseHistory::indexScaleBytes(int8Index));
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
    const bool i8 = int8Index && dim == index;
    graph.add(i8 ? "quantize_index_k" : "sparse_quantize_fp8", {x, codes, scales, pages},
              SparseRows{pos, n, dim, 1, 0}, {n * dim / 128, 1, 1}, {i8 ? 32u : 128u, 1, 1});
  };
  quantizeAt(initK, keys, keyScales, 0, 1, width);
  quantizeAt(initV, values, valueScales, 0, 1, width);
  quantizeAt(initIndex, indexK, indexScales, 0, 1, index);
  quantizeAt(freshK, keys, keyScales, first, rows, width);
  quantizeAt(freshV, values, valueScales, first, rows, width);
  quantizeAt(freshIndex, indexK, indexScales, first, rows, index);

  const SparseRows range{first, rows, end, 1, 0};
  graph.add(int8Index ? "sparse_token_scores_decode_i8" : "sparse_token_scores_decode",
            {indexQ, indexK, indexScales, heads, scores, pages}, range,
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
  for (uint32_t r = 0; r < prefillRows; ++r) {
    for (uint32_t k = 0; k <= (prefillKeys - prefillRows) + r; ++k)
      require(std::abs(sp[r * prefillKeys + k] - sd[r * prefillKeys + k]) <= 1e-3F,
              "prefill and decode FP8 indexer scores differ");
  }
  if (!int8Index) return;

  // A partial last tile, reversed pages and the MTP shift exercise both
  // page crossings in each 64-key tile. Include an all-zero key and head.
  constexpr uint32_t n = prefillRows - 3, length = prefillKeys - 1;
  std::fill_n(bits(pRawK), index, 0);
  std::fill_n(bits(pQ), index, 0);
  const auto ks = sharedBuffer(backend, prefillKeys * sizeof(_Float16));
  const auto q8 = sharedBuffer(backend, n * SPARSE_INDEX_HEADS * index);
  const auto qs = sharedBuffer(backend, n * SPARSE_INDEX_HEADS * sizeof(float));
  CommandGraph i8;
  i8.add("quantize_index_k", {pRawK, pK, ks, pPages}, SparseRows{0, length, index, 1, 1},
         {length, 1, 1}, {32, 1, 1});
  i8.add("quantize_index_q", {pQ, q8, qs}, {n * SPARSE_INDEX_HEADS, 1, 1}, {32, 1, 1});
  i8.add("score_i8_64", {q8, pK, ks, pH, pPrefill, pPages}, SparseRows{length - n, n, length, 1, 1},
         {(length + 63) / 64, (n + 15) / 16, 1}, {128, 1, 1});
  i8.alsoBind(qs);
  static_cast<void>(backend.submitCommandAsync(i8.dispatches()).wait());

  const auto *qc = static_cast<const int8_t *>(q8.contents());
  const auto *kc = static_cast<const int8_t *>(pK.contents());
  const auto *qScale = static_cast<const float *>(qs.contents());
  const auto *kScale = static_cast<const _Float16 *>(ks.contents());
  const auto slot = [&](uint32_t pos) { return (prefillPages - 1 - (pos + 1) / page) * page + (pos + 1) % page; };
  const auto checkVector = [&](const uint16_t *src, const int8_t *codes, float scale) {
    float peak = 0;
    for (uint32_t j = 0; j < index; ++j) peak = std::max(peak, std::abs(widenBfloat16(src[j])));
    require(std::abs(127 * scale - peak) <= peak * 0.0005F, "incorrect INT8 index scale");
    for (uint32_t j = 0; j < index; ++j)
      require(std::abs(codes[j] - (scale ? widenBfloat16(src[j]) / scale : 0.0F)) <= 0.5001F,
              "incorrect signed INT8 index code");
  };
  for (uint32_t h = 0; h < n * SPARSE_INDEX_HEADS; ++h)
    checkVector(bits(pQ) + h * index, qc + h * index, qScale[h]);
  for (uint32_t k = 0; k < length; ++k)
    checkVector(bits(pRawK) + k * index, kc + slot(k) * index, kScale[slot(k)]);
  for (uint32_t r = 0; r < n; ++r) {
    for (uint32_t k = 0; k <= length - n + r; ++k) {
      float expected = 0;
      for (uint32_t h = r * SPARSE_INDEX_HEADS; h < (r + 1) * SPARSE_INDEX_HEADS; ++h) {
        int dot = 0;
        for (uint32_t j = 0; j < index; ++j) dot += qc[h * index + j] * kc[slot(k) * index + j];
        expected += std::max(0, dot) * qScale[h] * widenBfloat16(bits(pH)[h]);
      }
      expected *= float(kScale[slot(k)]) / std::sqrt(float(SPARSE_INDEX_HEADS * index));
      require(std::abs(sp[r * length + k] - expected) < 1e-5F, "incorrect paged INT8 prefill score");
    }
  }

  // A tiny BF16 row must quantize to zero. A large key must keep a finite FP16 scale.
  std::fill_n(bits(pQ), index, roundBfloat16(0x1p-100f));
  std::fill_n(bits(pRawK), index, roundBfloat16(0x1p+24f));
  std::fill_n(bits(pRawK) + index, index, roundBfloat16(0x1p-100f));
  std::fill_n(bits(pQ) + index, LATENT_WIDTH, roundBfloat16(0x1p-124f));
  CommandGraph extremes;
  extremes.add("quantize_index_q", {pQ, q8, qs}, {1, 1, 1}, {32, 1, 1});
  extremes.add("quantize_index_k", {pRawK, pK, ks, pPages}, SparseRows{0, 2, index, 1, 1}, {2, 1, 1}, {32, 1, 1});
  extremes.add("latent_quantize_x", {backend.view(pQ, index * 2, LATENT_WIDTH * 2),
                                     backend.view(q8, index, LATENT_WIDTH), backend.view(qs, 4, 4)},
               {1, 1, 1}, {32, 1, 1});
  static_cast<void>(backend.submitCommandAsync(extremes.dispatches()).wait());
  require(qScale[0] == 0 && qScale[1] == 0 &&
              std::all_of(qc, qc + index + LATENT_WIDTH, [](auto code) { return code == 0; }),
          "tiny INT8 activation was not cleared");
  require(kScale[slot(0)] == 65504 && kc[slot(0) * index] == 127 && kScale[slot(1)] == 0 &&
              kc[slot(1) * index] == 0,
          "INT8 key scale exceeded the FP16 range");
}

// Compare the batched and one-row projections with different routes per
// token, partially filled tiles and repeated use of each expert.
void groupedExperts(MetalBackend &backend) {
  // Cover both sides of each row-tile boundary and scatter back to shuffled routes.
  constexpr uint32_t counts[] = {1, 8, 9, 16, 17, 32, 33, 48, 49, 63, 64, 65, 128, 127, 129, 130, 131, 130, 130};
  constexpr uint32_t experts = std::size(counts);
  constexpr uint32_t routes = std::accumulate(std::begin(counts), std::end(counts), 0u);
  static_assert(routes % LATENT_ROUTES == 0);
  constexpr uint32_t rows = routes / LATENT_ROUTES;
  constexpr size_t elements = experts * LATENT_WIDTH * LATENT_HIDDEN;
  std::mt19937 rng(1701);
  const auto codes = sharedBuffer(backend, elements / 2);
  const auto scales = sharedBuffer(backend, elements / 32);
  const auto ids = sharedBuffer(backend, routes * 4);
  const auto grouped = sharedBuffer(backend, routes * 4);
  const auto tileDescs = sharedBuffer(backend, (2 + routes / 4 + LATENT_EXPERTS) * 16);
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
  auto *routeIds = static_cast<uint32_t *>(ids.contents());
  auto *next = routeIds;
  for (uint32_t e = 0; e < experts; ++e) next = std::fill_n(next, counts[e], e);
  std::shuffle(routeIds, next, rng);
  for (uint32_t i = 0; i < rows * LATENT_WIDTH; ++i)
    bits(x)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16);
  for (uint32_t i = 0; i < routes * LATENT_HIDDEN; ++i)
    bits(contractInRef)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16);
  std::fill_n(bits(hiddenBatch) + routes * LATENT_HIDDEN, 64 * LATENT_HIDDEN, uint16_t{0xaaaa});
  std::fill_n(bits(groupedX) + routes * LATENT_WIDTH, 64 * LATENT_WIDTH, uint16_t{});
  std::fill_n(bits(contractInBatch) + routes * LATENT_HIDDEN, 64 * LATENT_HIDDEN, uint16_t{});
  struct GroupParams {
    uint32_t count;
    uint32_t maxRows;
    uint32_t expandGridX;
    uint32_t contractGridX;
  };
  const uint32_t tiles = routes / 64 + LATENT_EXPERTS;
  {
    CommandGraph graph;
    graph.add("latent_group", {ids, grouped, tileDescs},
              GroupParams{routes, 64u, LATENT_HIDDEN / LATENT_EXPAND_TILE, LATENT_WIDTH / LATENT_CONTRACT_TILE},
              {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
    graph.add("latent_gather_x", {x, grouped, groupedX}, {routes, 1, 1}, {128, 1, 1});
    graph.add("latent_expand", {x, codes, scales, ids, hiddenRef}, {LATENT_HIDDEN / 16, routes, 1});
    graph.add("latent_expand_batch", {groupedX, codes, scales, grouped, tileDescs, hiddenBatch},
              {LATENT_HIDDEN / LATENT_EXPAND_TILE, tiles, 1}, splash::metal::IndirectGrid{tileDescs, 0},
              {LATENT_EXPAND_TILE, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  const auto *gRoutes = static_cast<const uint32_t *>(grouped.contents());
  const auto *hb = bits(hiddenBatch), *hr = bits(hiddenRef);
  require(std::all_of(hb + routes * LATENT_HIDDEN, hb + (routes + 64) * LATENT_HIDDEN,
                      [](uint16_t value) { return value == 0xaaaa; }),
          "grouped expand overwrote its guard rows");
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
              {LATENT_WIDTH / LATENT_CONTRACT_TILE, tiles, 1}, splash::metal::IndirectGrid{tileDescs, 16},
              {LATENT_CONTRACT_TILE, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  const auto *a = bits(outBatch), *b = bits(outRef);
  for (uint32_t i = 0; i < routes * LATENT_WIDTH; ++i)
    require(a[i] == b[i], "grouped contract differs from one-row projection");
  // Verify deduplicated multi-row decode kernels (maxRows = 4) with indirect dispatch match bit-for-bit.
  {
    CommandGraph graph;
    graph.add("latent_group", {ids, grouped, tileDescs},
              GroupParams{routes, 4u, LATENT_HIDDEN / 16u, LATENT_WIDTH / 16u}, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
    graph.add("latent_expand_dedup", {x, codes, scales, grouped, tileDescs, hiddenDedup},
              {LATENT_HIDDEN / 16, routes, 1}, splash::metal::IndirectGrid{tileDescs, 0});
    graph.add("latent_contract_dedup", {contractInRef, codes, scales, grouped, tileDescs, outDedup},
              {LATENT_WIDTH / 16, routes, 1}, splash::metal::IndirectGrid{tileDescs, 16});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  const auto *hd = bits(hiddenDedup), *od = bits(outDedup);
  for (uint32_t i = 0; i < routes * LATENT_HIDDEN; ++i)
    require(hd[i] == hr[i], "dedup expand differs from one-row projection");
  for (uint32_t i = 0; i < routes * LATENT_WIDTH; ++i)
    require(od[i] == b[i], "dedup contract differs from one-row projection");

  // Verify fused wide residual kernels (readPair, writeRead, writeReadPair) match separate ops bit-exact.
  {
    constexpr uint32_t wRows = 5;
    splash::ops::HybridText refText(backend, wRows, 64);
    splash::ops::HybridText fusedText(backend, wRows, 64);
    auto fillF32 = [&](const MetalBuffer &buf) {
      auto *p = static_cast<float *>(buf.contents());
      for (size_t i = 0; i < buf.sizeBytes() / 4; ++i) p[i] = float(int(rng() % 31) - 15) / 8.0F;
    };
    auto fillBf = [&](const MetalBuffer &buf) {
      auto *p = bits(buf);
      for (size_t i = 0; i < buf.sizeBytes() / 2; ++i) p[i] = roundBfloat16(float(int(rng() % 31) - 15) / 8.0F);
    };
    fillF32(refText.streams);
    std::memcpy(fusedText.streams.contents(), refText.streams.contents(), refText.streams.sizeBytes());
    fillBf(refText.update);
    std::memcpy(fusedText.update.contents(), refText.update.contents(), refText.update.sizeBytes());
    splash::ops::WideWriter ww{sharedBuffer(backend, 6), sharedBuffer(backend, 6)};
    splash::ops::WideReader ra{sharedBuffer(backend, 6), sharedBuffer(backend, WIDE_WIDTH * 2)};
    splash::ops::WideReader rb{sharedBuffer(backend, 6), sharedBuffer(backend, WIDE_WIDTH * 2)};
    fillBf(ww.write); fillBf(ww.retention);
    fillBf(ra.read); fillBf(ra.norm);
    fillBf(rb.read); fillBf(rb.norm);
    auto outRefA = sharedBuffer(backend, wRows * WIDE_WIDTH * 2);
    auto outRefB = sharedBuffer(backend, wRows * WIDE_WIDTH * 2);
    auto outFusedA = sharedBuffer(backend, wRows * WIDE_WIDTH * 2);
    auto outFusedB = sharedBuffer(backend, wRows * WIDE_WIDTH * 2);
    {
      CommandGraph g;
      refText.read(g, ra, outRefA, wRows);
      refText.read(g, rb, outRefB, wRows);
      fusedText.readPair(g, ra, outFusedA, rb, outFusedB, wRows);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    }
    require(!std::memcmp(outRefA.contents(), outFusedA.contents(), outRefA.sizeBytes()), "wide_read_norm_pair A mismatch");
    require(!std::memcmp(outRefB.contents(), outFusedB.contents(), outRefB.sizeBytes()), "wide_read_norm_pair B mismatch");
    {
      CommandGraph g;
      refText.write(g, ww, wRows);
      refText.read(g, ra, outRefA, wRows);
      fusedText.writeRead(g, ww, ra, outFusedA, wRows);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    }
    require(!std::memcmp(refText.streams.contents(), fusedText.streams.contents(), refText.streams.sizeBytes()),
            "wide_write_read_norm streams mismatch");
    require(!std::memcmp(outRefA.contents(), outFusedA.contents(), outRefA.sizeBytes()),
            "wide_write_read_norm output mismatch");
    {
      CommandGraph g;
      refText.write(g, ww, wRows);
      refText.read(g, ra, outRefA, wRows);
      refText.read(g, rb, outRefB, wRows);
      fusedText.writeReadPair(g, ww, ra, outFusedA, rb, outFusedB, wRows);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    }
    require(!std::memcmp(refText.streams.contents(), fusedText.streams.contents(), refText.streams.sizeBytes()),
            "wide_write_read_norm_pair streams mismatch");
    require(!std::memcmp(outRefA.contents(), outFusedA.contents(), outRefA.sizeBytes()),
            "wide_write_read_norm_pair A mismatch");
    require(!std::memcmp(outRefB.contents(), outFusedB.contents(), outRefB.sizeBytes()),
            "wide_write_read_norm_pair B mismatch");
  }
}

void int8ExpertPrefill(MetalBackend &backend) {
  constexpr uint32_t rows = 64, first = 3, groupedRows = first + rows;
  constexpr auto pairs = [] {
    std::array<int8_t, 512> result{};
    for (size_t i = 0; i < 256; ++i) {
      result[2 * i] = kFP4Values[i & 15];
      result[2 * i + 1] = kFP4Values[i >> 4];
    }
    return result;
  }();
  const auto grouped = zeros(backend, groupedRows * 4);
  auto *routes = static_cast<uint32_t *>(grouped.contents());
  for (uint32_t r = 0; r < rows; ++r) routes[first + r] = ((17 * r + 3) % rows) * LATENT_ROUTES + r % LATENT_ROUTES;
  const auto tiles = zeros(backend, 3 * 16);
  auto *desc = static_cast<uint32_t *>(tiles.contents());
  desc[1] = 1;
  desc[9] = first;
  const auto hidden = zeros(backend, groupedRows * LATENT_HIDDEN * 2);
  const auto scales = zeros(backend, groupedRows * 4);
  auto *h = static_cast<int8_t *>(hidden.contents());
  auto *a = static_cast<float *>(scales.contents());
  const auto codes = zeros(backend, LATENT_W1_CODES_BYTES);
  const auto exps = zeros(backend, LATENT_W1_SCALES_BYTES);
  const auto bases = zeros(backend, LATENT_HIDDEN);
  auto *packed = static_cast<uint8_t *>(codes.contents());
  auto *exp = static_cast<uint8_t *>(exps.contents());
  std::fill_n(exp, LATENT_W1_SCALES_BYTES, 124);
  std::fill_n(static_cast<uint8_t *>(bases.contents()), LATENT_HIDDEN, 124);

  // Shuffled tokens and nonzero W1 weights in the first and last K stages.
  const auto tokens = zeros(backend, rows * LATENT_WIDTH);
  const auto xs = zeros(backend, rows * 4);
  auto *x = static_cast<int8_t *>(tokens.contents());
  for (uint32_t t = 0; t < rows; ++t) {
    x[t * LATENT_WIDTH] = int(t) - 32;
    x[(t + 1) * LATENT_WIDTH - 1] = 127;
    static_cast<float *>(xs.contents())[t] = t % 2 ? 0.125f : 0.0625f;
  }
  packed[LATENT_WIDTH / 2 - 1] = 0x70;
  exp[LATENT_WIDTH / 32 - 1] += 3;
  packed[LATENT_WIDTH / 2] = 1;
  const auto groupedX = zeros(backend, (groupedRows + 64) * LATENT_WIDTH);
  desc[10] = rows;
  CommandGraph expand;
  expand.add("latent_gather_int8", {tokens, grouped, groupedX}, {groupedRows, 1, 1}, {LATENT_WIDTH / 8, 1, 1});
  expand.add("latent_expand_int8", {groupedX, codes, exps, grouped, tiles, hidden, bases, xs},
             pairs, {LATENT_HIDDEN / LATENT_INT8_TILE, 1, 1}, {LATENT_INT8_TILE, 1, 1});
  static_cast<void>(backend.submitCommandAsync(expand.dispatches()).wait());
  for (uint32_t row = first; row < groupedRows; ++row) {
    const uint32_t t = routes[row] / LATENT_ROUTES;
    const float z = float(x[t * LATENT_WIDTH]) * static_cast<float *>(xs.contents())[t] / 16;
    const float v = 16 * std::tanh(std::max(0.0f, z) / 16);
    require(bits(hidden)[row * LATENT_HIDDEN + 1] == roundBfloat16(v * v), "W1 gathered the wrong token");
  }
  CommandGraph quantize;
  quantize.add("latent_quantize_hidden", {hidden, scales}, {groupedRows, 1, 1}, {32, 1, 1});
  static_cast<void>(backend.submitCommandAsync(quantize.dispatches()).wait());
  for (uint32_t row = first; row < groupedRows; ++row)
    require(h[row * LATENT_HIDDEN * 2] == 127 && a[row] > 0, "W1 lost the peak from the last K stage");

  // Dyadic activation scales and sparse weights keep every reference partial
  // exactly representable. Check both ends of the row and a channel without corrections.
  constexpr uint32_t channel = 346, blocks = LATENT_HIDDEN / 32;
  constexpr uint8_t tail[] = {0, 1, 2, 3, 5, 127};
  const auto exceptions = sharedBuffer(backend, sizeof(tail));
  std::memcpy(exceptions.contents(), tail, sizeof(tail));
  const auto jobs = sharedBuffer(backend, sizeof(LatentInt8Correction));
  *static_cast<LatentInt8Correction *>(jobs.contents()) = {channel, 0, std::size(tail)};
  const auto starts = zeros(backend, 2 * 4);
  auto *range = static_cast<uint32_t *>(starts.contents());
  range[0] = first;
  std::fill_n(packed, LATENT_W2_CODES_BYTES, 0);
  std::fill_n(exp, LATENT_W2_SCALES_BYTES, 124);
  for (uint32_t c : {channel, channel + 1}) {
    for (uint32_t b : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 68u, 126u, 127u}) {
      const uint32_t block = c * blocks + b;
      exp[block] += b % 4;
      packed[block * 16] = 0x7f;
      packed[block * 16 + 9] = 0x23;
      packed[block * 16 + 15] = 0xc5;
    }
  }
  for (uint32_t b : tail) exp[channel * blocks + b] = 123 - b % 2;
  for (uint32_t row = first; row < groupedRows; ++row) {
    a[row] = row % 2 ? 0.125f : 0.0625f;
    for (uint32_t k = 0; k < LATENT_HIDDEN; ++k)
      h[row * LATENT_HIDDEN * 2 + k] = (row * 13 + k * 29) % 128;
  }
  const auto out = zeros(backend, rows * LATENT_ROUTES * LATENT_WIDTH * 4);
  auto *actual = static_cast<float *>(out.contents());
  for (uint32_t live : {7u, 11u, 23u, 39u, 51u, rows}) {
    desc[10] = live;
    range[1] = first + live;
    CommandGraph contract;
    contract.add("latent_contract_int8", {hidden, codes, exps, grouped, tiles, out, bases, scales},
                 pairs, {LATENT_WIDTH / LATENT_INT8_TILE, 1, 1}, {LATENT_INT8_TILE, 1, 1});
    contract.add("latent_correct_int8", {hidden, codes, exps, grouped, starts, out, jobs, exceptions, scales},
                 pairs, {1, 1, 1}, {32, 1, 1});
    static_cast<void>(backend.submitCommandAsync(contract.dispatches()).wait());
    for (uint32_t r = first; r < first + live; ++r) {
      for (uint32_t c : {channel, channel + 1}) {
        float reference = 0;
        for (uint32_t k = 0; k < LATENT_HIDDEN; ++k) {
          const uint8_t pair = packed[(c * LATENT_HIDDEN + k) / 2];
          const int q = kFP4Values[(pair >> ((k % 2) * 4)) & 15];
          const float w = std::ldexp(float(q), int(exp[c * blocks + k / 32]) - 128);
          reference += w * h[r * LATENT_HIDDEN * 2 + k] * a[r];
        }
        require(actual[routes[r] * LATENT_WIDTH + c] == reference, "W2 or exceptional correction mismatch");
      }
    }
  }
}

void ffnPrefill(MetalBackend &backend) {
  constexpr uint32_t width = 256;
  const auto weights = sharedBuffer(backend, width * width * 2);
  const auto codes = sharedBuffer(backend, width * width);
  const auto scales = sharedBuffer(backend, width * width / 16);
  std::mt19937 rng(3184);
  for (uint32_t i = 0; i < width * width; ++i) {
    bits(weights)[i] = roundBfloat16(float(int(rng() % 1001) - 500) / 2048);
    static_cast<int8_t *>(codes.contents())[i] = int(rng() % 255) - 127;
    if (i % 32 == 0) bits(scales)[i / 32] = roundBfloat16(float(1 + rng() % 255) / 65536);
  }
  const splash::ops::TextMatrix bf16{weights, width, width}, q8{codes, width, width, scales};
  const splash::ops::TextMatrix q8Half{codes, width, width, halfScales(backend, scales), true};
  struct Case {
    uint32_t rows;
    bool int8;
  };
  for (const Case c : std::array<Case, 4>{{{15u, false}, {65u, false}, {129u, false}, {129u, true}}}) {
    const uint32_t rows = c.rows;
    const bool int8 = c.int8;
    if (int8 && backend.capabilities().gpuClass() < splash::GpuClass::Apple10) continue;
    splash::ops::HybridText text(backend, rows, 128, int8);
    const uint32_t bytes = rows * width * 2;
    const auto ref = sharedBuffer(backend, bytes);
    const auto addRef = sharedBuffer(backend, bytes);
    const auto add = sharedBuffer(backend, bytes);
    for (uint32_t i = 0; i < rows * width; ++i)
      bits(text.input)[i] = roundBfloat16(float(int(rng() % 4097) - 2048) / 1024);
    for (const auto &m : {bf16, q8, q8Half}) {
      for (uint32_t i = 0; i < rows * width; ++i)
        bits(addRef)[i] = bits(add)[i] = roundBfloat16(float(int(rng() % 257) - 128) / 64);
      CommandGraph graph;
      text.project(graph, m, text.input, ref, rows);
      graph.add("shared_routed_sum", {addRef, ref}, {rows, 1, 1});
      graph.add("clamped_squared_relu", {ref}, {rows, 1, 1});
      const auto before = graph.dispatches().size();
      text.dense(graph, m, bf16, rows);
      require(graph.dispatches().size() == before + (int8 && m.isQ8() ? 3 : 2), "unfused FFN prefill");
      const TextProjectionParams p{width, width, rows};
      if (!m.isQ8()) {
        graph.add("text_project_bf16_add_r64", {text.input, weights, add}, p,
                  {width / 128, (rows + 63) / 64, 1}, {128, 1, 1});
      } else if (int8) {
        const uint32_t storage = (rows + TEXT_INT8_ROWS - 1) / TEXT_INT8_ROWS * TEXT_INT8_ROWS;
        const auto x = sharedBuffer(backend, storage * width);
        const auto xs = sharedBuffer(backend, storage * width / 16);
        graph.add("text_quantize_x_per64", {text.input, x, xs}, TextInt8QuantParams{rows, width, storage, 0},
                  {width / 128, storage / 8, 1});
        graph.add(m.fp16Scales ? "text_project_q8_add_r128_int8_f16" : "text_project_q8_add_r128_int8",
                  {x, xs, codes, m.scales, add},
                  TextInt8GemmParams{rows, width, width, 2},
                  {width / TEXT_INT8_TILE_N * ((rows + TEXT_INT8_TILE_M - 1) / TEXT_INT8_TILE_M), 1, 1});
      } else {
        const uint32_t tile = rows < 128 ? 16 : 64;
        const char *kernel = m.fp16Scales ? (tile == 16 ? "text_project_q8_add_r16_f16" : "text_project_q8_add_r64_f16")
                                          : (tile == 16 ? "text_project_q8_add_r16" : "text_project_q8_add_r64");
        graph.add(kernel, {text.input, codes, m.scales, add}, p,
                  {width / 64, (rows + tile - 1) / tile, 1}, {128, 1, 1});
      }
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      require(!std::memcmp(ref.contents(), text.delta.packed.contents(), bytes), "FFN prefill ReLU2 rounding changed");
      require(!std::memcmp(addRef.contents(), add.contents(), bytes), "routed prefill add rounding changed");
    }
  }
}

// A long projection and two shorter ones must round the same non-power-of-two
// scales identically. The last row tile is partial and delta's output is live.
void q8Prefill(MetalBackend &backend, bool int8Activations) {
  constexpr uint32_t rows = 2079, inputs = GDP_OUTPUT, outputs = 384, split = 1024;
  const auto padded = splash::ops::DenseLinear::paddedRows(rows);
  const auto codes = sharedBuffer(backend, outputs * inputs);
  const auto scales = sharedBuffer(backend, outputs * inputs / 16);
  const auto expected = sharedBuffer(backend, rows * outputs * 2);
  const auto actual = sharedBuffer(backend, padded * outputs * 2);
  const splash::ops::TextMatrix weights{codes, outputs, inputs, scales};
  std::mt19937 rng(1312);
  for (uint32_t i = 0; i < outputs * inputs; ++i)
    static_cast<int8_t *>(codes.contents())[i] = int(rng() % 255) - 127;
  auto *scale = bits(scales);
  for (uint32_t i = 0; i < outputs * inputs / 32; ++i)
    scale[i] = roundBfloat16(float(rng() % 1000) / 65536);

  // At one row the padded delta projection can exceed the shared arena.
  {
    splash::ops::HybridText tiny(backend, 1, splash::model::NemoChonk::maximumContext);
    std::fill_n(bits(tiny.delta.output), inputs, 0);
    std::fill_n(bits(actual), outputs, 0xffff);
    CommandGraph graph;
    tiny.project(graph, weights, tiny.delta.output, actual, 1);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    require(std::all_of(bits(actual), bits(actual) + outputs, [](auto v) { return !v; }), "bad single-row projection");
  }

  // A larger context leaves the score tile using the expansion's scratch.
  for (uint32_t context : {8192u, 458752u}) {
    splash::ops::HybridText text(backend, rows, context, int8Activations);
    auto *x = bits(text.delta.output);
    for (uint32_t i = 0; i < padded * inputs; ++i)
      x[i] = roundBfloat16(float(int(rng() % 2048) - 1024) / 1024);
    auto *out = bits(actual);
    std::fill_n(out, padded * outputs, 0xffff);
    CommandGraph graph;
    text.project(graph, weights, text.delta.output, expected, split);
    text.project(graph, weights,
                 backend.view(text.delta.output, split * inputs * 2, (padded - split) * inputs * 2),
                 backend.view(expected, split * outputs * 2, (rows - split) * outputs * 2), rows - split);
    text.project(graph, weights, text.delta.output, actual, rows);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    require(std::equal(out, out + rows * outputs, bits(expected)), "Q8 prefill depends on chunk boundaries");
    require(std::all_of(out + rows * outputs, out + padded * outputs, [](auto v) { return v == 0xffff; }),
            "Q8 prefill wrote past the final row");
  }
}

void q8VerifyHead(MetalBackend &backend) {
  constexpr uint32_t rows = 128, inputs = 256, outputs = 128;
  splash::ops::HybridText ht(backend, rows, 64);
  const auto x = sharedBuffer(backend, rows * inputs * 2);
  const auto codes = sharedBuffer(backend, outputs * inputs);
  const auto scales = sharedBuffer(backend, outputs * inputs / 16);
  const auto logits = sharedBuffer(backend, rows * outputs * 4);
  const splash::ops::TextMatrix head{codes, outputs, inputs, scales};
  auto *input = bits(x), *scale = bits(scales);
  auto *q = static_cast<int8_t *>(codes.contents());
  auto *out = static_cast<float *>(logits.contents());
  std::mt19937 rng(196);
  for (uint32_t i = 0; i < rows * inputs; ++i) input[i] = roundBfloat16(float(int(rng() % 17) - 8) / 16);
  for (uint32_t i = 0; i < outputs * inputs; ++i) q[i] = int(rng() % 255) - 127;
  for (uint32_t i = 0; i < outputs * inputs / 32; ++i) scale[i] = roundBfloat16(float(1 + rng() % 7) / 256);
  // The tiles round weights, not logits, to BF16. These small dyadic
  // products sum exactly in FP32, independent of reduction order.
  std::vector<float> ref(rows * outputs);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t c = 0; c < outputs; ++c)
      for (uint32_t k = 0; k < inputs; ++k) {
        const uint32_t i = c * inputs + k;
        const float w = widenBfloat16(roundBfloat16(q[i] * widenBfloat16(scale[i / 32])));
        ref[r * outputs + c] += widenBfloat16(input[r * inputs + k]) * w;
      }
  const splash::ops::TextMatrix halfHead{codes, outputs, inputs, halfScales(backend, scales), true};
  for (const auto &matrix : {head, halfHead}) {
    for (uint32_t n : {9u, 16u, 17u, 21u, 24u, 28u, 32u, 64u, 128u}) {
      std::fill_n(out, rows * outputs, -INFINITY);
      CommandGraph graph;
      // The 9-row view fits exactly one m16 tile even when tuning the m64 threshold.
      ht.project(graph, matrix, n == 9 ? backend.view(x, 0, 16 * inputs * 2) : x, logits, n, true);
      const auto steps = graph.dispatches();
      const auto &name = steps.front().pipelineName;
      const char *m16 = matrix.fp16Scales ? "text_project_q8_m16_f32_f16" : "text_project_q8_m16_f32";
      const char *m64 = matrix.fp16Scales ? "text_project_q8_m64_f32_f16" : "text_project_q8_m64_f32";
      require(name == (n >= 128u ? m64 : m16), "verify head fell back to eight-row projection");
      static_cast<void>(backend.submitCommandAsync(steps).wait());
      require(std::equal(out, out + n * outputs, ref.begin()), "tiled verify logits differ from rounded Q8 weights");
      require(std::all_of(out + n * outputs, out + rows * outputs, [](float v) { return v == -INFINITY; }),
              "verify head wrote padded rows");
    }
  }
}

// Check all rows, including the second half of the batch, against separate
// one-row projections. Cross a SIMD stride and end on a lone output column.
void q8RowParity(MetalBackend &backend) {
  using splash::ops::TextEpilogue;
  splash::ops::HybridText text(backend, 8, 64);
  std::mt19937 rng(1312);
  for (const auto &[inputs, outputs] : {std::pair{1056u, 13u}, std::pair{3072u, 12288u}}) {
    const auto x = sharedBuffer(backend, 8u * inputs * 2u);
    const auto codes = sharedBuffer(backend, outputs * inputs);
    const auto scales = sharedBuffer(backend, outputs * (inputs / 32u) * 2u);
    for (uint32_t i = 0; i < 8u * inputs; ++i)
      bits(x)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16.0f);
    for (uint32_t i = 0; i < outputs * inputs; ++i)
      static_cast<int8_t *>(codes.contents())[i] = static_cast<int8_t>(int(rng() % 255) - 127);
    for (uint32_t i = 0; i < outputs * (inputs / 32u); ++i)
      bits(scales)[i] = roundBfloat16(float(1 + rng() % 8) / 128.0f);
    const splash::ops::TextMatrix matrices[2] = {
        {codes, outputs, inputs, scales, false},
        {codes, outputs, inputs, halfScales(backend, scales), true},
    };
    for (const auto &m : matrices) {
    for (auto ep : {TextEpilogue::None, TextEpilogue::Add, TextEpilogue::Relu2}) {
      for (const bool fp32 : {false, true}) {
        if (fp32 && ep != TextEpilogue::None) continue;
        const uint32_t stride = outputs * (fp32 ? 4u : 2u);
        const auto batched = sharedBuffer(backend, 8u * stride + 16u);
        std::vector<MetalBuffer> single;
        CommandGraph reference;
        for (uint32_t row = 0; row < 8; ++row) {
          single.push_back(sharedBuffer(backend, stride));
          std::memset(single.back().contents(), 0, stride);
          if (ep == TextEpilogue::Add)
            std::fill_n(bits(single.back()), outputs, roundBfloat16(float(row + 1)));
          text.project(reference, m, backend.view(x, row * inputs * 2u, inputs * 2u), single.back(), 1, fp32, ep);
        }
        static_cast<void>(backend.submitCommandAsync(reference.dispatches()).wait());
        auto *dst = static_cast<uint8_t *>(batched.contents());
        for (uint32_t rows : {2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
          std::memset(dst, 0xa5, 8u * stride + 16u);
          if (ep == TextEpilogue::Add)
            for (uint32_t row = 0; row < rows; ++row)
              std::fill_n(bits(batched) + row * outputs, outputs, roundBfloat16(float(row + 1)));
          CommandGraph graph;
          text.project(graph, m, x, batched, rows, fp32, ep);
          static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
          for (uint32_t row = 0; row < rows; ++row)
            require(!std::memcmp(dst + row * stride, single[row].contents(), stride), "Q8 batch changed a row");
          require(std::all_of(dst + rows * stride, dst + 8u * stride + 16u, [](uint8_t b) { return b == 0xa5; }),
                  "Q8 batch wrote past the last row");
          if (fp32 || ep != TextEpilogue::None) continue;
          // The last dispatch can be correct even if earlier ones lost sums.
          // Keep every output and compare all rows to a one-row run.
          CommandGraph repeats;
          std::vector<MetalBuffer> copies;
          for (int i = 0; i < 16; ++i) {
            copies.push_back(sharedBuffer(backend, rows * stride));
            text.project(repeats, m, x, copies.back(), rows);
          }
          static_cast<void>(backend.submitCommandAsync(repeats.dispatches()).wait());
          for (const auto &copy : copies)
            require(!std::memcmp(copy.contents(), dst, rows * stride), "Q8 projection changed on replay");

          const uint32_t n = outputs / 3u, tail = outputs - 2u * n;
          const auto left = sharedBuffer(backend, rows * n * 2u);
          const auto mid = sharedBuffer(backend, rows * n * 2u);
          const auto right = sharedBuffer(backend, rows * tail * 2u);
          CommandGraph split;
          text.projectSplit3(split, m, x, left, mid, right, n, n, tail, rows);
          static_cast<void>(backend.submitCommandAsync(split.dispatches()).wait());
          for (uint32_t row = 0; row < rows; ++row) {
            const auto *ref = bits(single[row]);
            require(!std::memcmp(bits(left) + row * n, ref, n * 2u) &&
                        !std::memcmp(bits(mid) + row * n, ref + n, n * 2u) &&
                        !std::memcmp(bits(right) + row * tail, ref + 2u * n, tail * 2u),
                    "Q8 split changed a row");
          }
        }
      }
    }
    }
  }
}

// A single dispatch can miss a rare fused Add error under shader validation.
// Compare every replay with the unfused projection plus the original residual.
void q8AddReplay(MetalBackend &backend) {
  constexpr uint32_t maxRows = 8, guard = 16;
  splash::ops::HybridText text(backend, maxRows, 64);
  std::mt19937 rng(171312);
  std::uniform_real_distribution<float> value(-1.0f, 1.0f), scale(0.001f, 0.1f);
  for (const auto &[inputs, outputs] :
       {std::pair{3072u, 18560u}, std::pair{12288u, 3072u}, std::pair{1056u, 13u}}) {
    const auto x = sharedBuffer(backend, maxRows * inputs * 2u);
    const auto codes = sharedBuffer(backend, outputs * inputs);
    const auto scales = sharedBuffer(backend, outputs * (inputs / 32u) * 2u);
    for (uint32_t i = 0; i < maxRows * inputs; ++i) bits(x)[i] = roundBfloat16(value(rng));
    for (uint32_t i = 0; i < outputs * inputs; ++i)
      static_cast<int8_t *>(codes.contents())[i] = static_cast<int8_t>(int(rng() % 256) - 128);
    for (uint32_t i = 0; i < outputs * (inputs / 32u); ++i) bits(scales)[i] = roundBfloat16(scale(rng));
    const splash::ops::TextMatrix matrices[2] = {
        {codes, outputs, inputs, scales, false},
        {codes, outputs, inputs, halfScales(backend, scales), true},
    };
    std::vector<uint16_t> residual(maxRows * outputs);
    for (auto &v : residual) v = roundBfloat16(value(rng));
    for (const auto &m : matrices) {
      const auto plain = sharedBuffer(backend, maxRows * outputs * 2u);
      CommandGraph reference;
      for (uint32_t row = 0; row < maxRows; ++row)
        text.project(reference, m, backend.view(x, row * inputs * 2u, inputs * 2u),
                     backend.view(plain, row * outputs * 2u, outputs * 2u), 1);
      static_cast<void>(backend.submitCommandAsync(reference.dispatches()).wait());
      const auto *projected = bits(plain);
      std::vector<uint16_t> expected(maxRows * outputs);
      for (uint32_t i = 0; i < expected.size(); ++i)
        expected[i] = roundBfloat16(widenBfloat16(projected[i]) + widenBfloat16(residual[i]));
      for (uint32_t rows : {4u, 5u, 6u, 7u, 8u}) {
        const uint32_t bytes = rows * outputs * 2u;
        // The eight-row case failed only once in some sets of 128 dispatches.
        const uint32_t repeats = rows == 8 ? 128 : 16;
        CommandGraph graph;
        std::vector<MetalBuffer> copies;
        for (uint32_t i = 0; i < repeats; ++i) {
          copies.push_back(sharedBuffer(backend, bytes + 2u * guard));
          auto *dst = static_cast<uint8_t *>(copies.back().contents());
          std::memset(dst, 0xa5, bytes + 2u * guard);
          std::memcpy(dst + guard, residual.data(), bytes);
          text.project(graph, m, x, backend.view(copies.back(), guard, bytes), rows, false,
                       splash::ops::TextEpilogue::Add);
        }
        static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
        for (const auto &copy : copies) {
          const auto *dst = static_cast<const uint8_t *>(copy.contents());
          require(!std::memcmp(dst + guard, expected.data(), bytes), "Q8 fused Add changed on replay");
          for (uint32_t i = 0; i < guard; ++i)
            require(dst[i] == 0xa5 && dst[guard + bytes + i] == 0xa5, "Q8 fused Add wrote outside the view");
        }
      }
    }
  }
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
             TextArgmaxParams{inputs, outputs, argRows, TEXT_ALLOW_ALL, 0.0F, 0u, 0u, 0u, {}}, {groups, 1, 1});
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
               TextArgmaxParams{inputs, outputs, 1u, TEXT_ALLOW_ALL, 0.0F, 0u, 0u, 1u, {}}, {groups, 1, 1});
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
                 TextArgmaxParams{inputs, outputs, 1u, TEXT_ALLOW_ALL, 1.5F, s * 1009u + 7u, s + 1u, 1u, {}},
                 {groups, 1, 1});
          sg.add("prediction_argmax_pairs", {vals, idxs, qWinner}, TextArgmaxReduceParams{groups, 1u}, {1, 1, 1});
          static_cast<void>(backend.submitCommandAsync(sg.dispatches()).wait());
          require(*static_cast<const uint32_t *>(qWinner.contents()) < outputs,
                  "draft Q4 Gumbel-max produced invalid token");
        }
      }
    }
  }
  // HybridText::project BF16 dispatch across Apple9 and Apple10+ row classes
  // (16-row 2-lane verify head, 37-row and 74-row multi-tile router prefill).
  {
    constexpr uint32_t inputs = 128, outputs = 192;
    splash::ops::HybridText text(backend, 128, 256);
    const auto w = sharedBuffer(backend, outputs * inputs * 2);
    for (uint32_t i = 0; i < outputs * inputs; ++i) bits(w)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    const splash::ops::TextMatrix mat{w, outputs, inputs};
    for (const uint32_t rows : {16u, 37u, 74u}) {
      const uint32_t padded = splash::ops::DenseLinear::paddedRows(rows);
      const auto x = sharedBuffer(backend, padded * inputs * 2);
      const auto yF32 = sharedBuffer(backend, rows * outputs * 4);
      const auto yBf16 = sharedBuffer(backend, rows * outputs * 2);
      for (uint32_t i = 0; i < rows * inputs; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
      CommandGraph graph;
      text.project(graph, mat, x, yF32, rows, true);
      text.project(graph, mat, x, yBf16, rows, false);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *gotF32 = static_cast<const float *>(yF32.contents());
      const auto *gotBf16 = bits(yBf16);
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < outputs; ++c) {
          double ref = 0;
          for (uint32_t k = 0; k < inputs; ++k)
            ref += double(widenBfloat16(bits(x)[r * inputs + k])) * double(widenBfloat16(bits(w)[c * inputs + k]));
          require(std::abs(gotF32[r * outputs + c] - float(ref)) < 1e-2F, "HybridText::project bf16->f32 mismatch");
          require(std::abs(widenBfloat16(gotBf16[r * outputs + c]) - float(ref)) < 0.05F,
                  "HybridText::project bf16->bf16 mismatch");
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
           TextArgmaxParams{inputs, outputs, rows, 0u, 0.0F, 0u, 0u, 1u, {}}, {groups, 1, 1});
    bg.add("prediction_argmax_pairs", {vals, idxs, batchIds}, TextArgmaxReduceParams{groups, rows}, {1, rows, 1});
    static_cast<void>(backend.submitCommandAsync(bg.dispatches()).wait());
    const auto *gotIds = static_cast<const uint32_t *>(batchIds.contents());
    const auto *gotLogits = static_cast<const float *>(batchLogits.contents());
    for (uint32_t r = 0; r < rows; ++r) {
      CommandGraph sg;
      auto xRow = backend.view(x, uint64_t{r} * inputs * 2, uint64_t{inputs} * 2);
      sg.add("text_project_q4_argmax", {xRow, qCodes, qScales, singleVals, singleIdxs, singleLogits},
             TextArgmaxParams{inputs, outputs, 1u, rp[r].allow_mask, rp[r].inv_temperature, rp[r].seed_lo,
                              rp[r].seed_hi, rp[r].write_logits, {}},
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

  // 3. Register BF16/FP32 GEMV for rows 1..8, mixed-mask text_project_argmax, and GPU logit filter.
  {
    constexpr uint32_t inputs = 128, outputs = 1088;
    const auto x = sharedBuffer(backend, 8 * inputs * 2);
    const auto w = sharedBuffer(backend, outputs * inputs * 2);
    for (uint32_t i = 0; i < 8 * inputs; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    for (uint32_t i = 0; i < outputs * inputs; ++i) bits(w)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    const auto yBf16 = sharedBuffer(backend, 8 * outputs * 2);
    const auto yF32 = sharedBuffer(backend, 8 * outputs * 4);
    static constexpr const char *kBf[8] = {"text_project_bf16_r1", "text_project_bf16_r2", "text_project_bf16_r3",
                                           "text_project_bf16_r4", "text_project_bf16_r5", "text_project_bf16_r6",
                                           "text_project_bf16_r7", "text_project_bf16_r8"};
    static constexpr const char *kF32[8] = {"text_project_f32_r1", "text_project_f32_r2", "text_project_f32_r3",
                                            "text_project_f32_r4", "text_project_f32_r5", "text_project_f32_r6",
                                            "text_project_f32_r7", "text_project_f32_r8"};
    for (uint32_t r = 1; r <= 8; ++r) {
      const uint32_t gx = r <= 4 ? (outputs + 7) / 8 : (outputs + 3) / 4;
      CommandGraph g;
      g.add(kBf[r - 1], {x, w, yBf16}, TextProjectionParams{inputs, outputs, r}, {gx, 1, 1}, {128, 1, 1});
      g.add(kF32[r - 1], {x, w, yF32}, TextProjectionParams{inputs, outputs, r}, {gx, 1, 1}, {128, 1, 1});
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      const auto *gf = static_cast<const float *>(yF32.contents());
      const auto *gb = bits(yBf16);
      for (uint32_t row = 0; row < r; ++row) {
        for (uint32_t c = 0; c < outputs; c += 17) {
          double ref = 0.0;
          for (uint32_t k = 0; k < inputs; ++k)
            ref += double(widenBfloat16(bits(x)[row * inputs + k])) * double(widenBfloat16(bits(w)[c * inputs + k]));
          require(std::abs(gf[row * outputs + c] - float(ref)) < 1e-4F, "r1..r8 f32 mismatch");
          require(gb[row * outputs + c] == roundBfloat16(float(ref)), "r1..r8 bf16 mismatch");
        }
      }
    }
    // Mixed per-row allow masks in text_project_argmax.
    constexpr uint32_t mRows = 4;
    const uint32_t groups = (outputs + 63) / 64;
    const auto vals = sharedBuffer(backend, mRows * groups * 4);
    const auto idxs = sharedBuffer(backend, mRows * groups * 4);
    const auto winners = sharedBuffer(backend, mRows * 4);
    TextArgmaxParams ap{inputs, outputs, mRows, 0u, 0.0F, 0u, 0u, 0u, {}};
    ap.row_masks[0] = TEXT_ALLOW_ALL;
    ap.row_masks[1] = TEXT_ALLOW_MASKED | TEXT_ALLOW_END;
    ap.row_masks[2] = TEXT_ALLOW_MASKED | TEXT_ALLOW_END_THINK;
    ap.row_masks[3] = TEXT_ALLOW_MASKED | TEXT_ALLOW_CALL | TEXT_ALLOW_ARGS;
    CommandGraph mg;
    mg.add("text_project_argmax", {x, w, vals, idxs}, ap, {groups, 1, 1});
    mg.add("prediction_argmax_pairs", {vals, idxs, winners}, TextArgmaxReduceParams{groups, mRows}, {1, mRows, 1});
    static_cast<void>(backend.submitCommandAsync(mg.dispatches()).wait());
    const auto *gf = static_cast<const float *>(yF32.contents());
    const auto *gw = static_cast<const uint32_t *>(winners.contents());
    for (uint32_t r = 0; r < mRows; ++r) {
      uint32_t expId = UINT32_MAX;
      float expVal = -INFINITY;
      for (uint32_t c = 0; c < outputs; ++c) {
        const uint32_t m = ap.row_masks[r];
        const bool ok = c >= 1000 || (m & TEXT_ALLOW_ALL) || (c == 2 && (m & TEXT_ALLOW_END)) ||
                        (c == 35 && (m & TEXT_ALLOW_END_THINK)) || (c == 9 && (m & TEXT_ALLOW_CALL)) ||
                        (c == 32 && (m & TEXT_ALLOW_ARGS));
        if (!ok) continue;
        if (gf[r * outputs + c] > expVal) {
          expVal = gf[r * outputs + c];
          expId = c;
        }
      }
      require(gw[r] == expId, "mixed-mask text_project_argmax winner mismatch");
    }
    // GPU logit filter (exact max, sum_exp, candidate list).
    const auto fRows = sharedBuffer(backend, 2 * sizeof(TextLogitsFilterRow));
    const auto fGroupMax = sharedBuffer(backend, 2 * TEXT_FILTER_GROUPS * 4);
    const auto fSums = sharedBuffer(backend, 2 * sizeof(TextLogitsSummary));
    const auto fTg = sharedBuffer(backend, 2 * TEXT_FILTER_GROUPS * 4);
    const auto fCands = sharedBuffer(backend, 2 * TEXT_MAX_CANDIDATES * sizeof(TextCandidate));
    auto *fr = static_cast<TextLogitsFilterRow *>(fRows.contents());
    fr[0] = {TEXT_ALLOW_MASKED | TEXT_ALLOW_END, 1.25F, -2.0F, 1u};
    fr[1] = {TEXT_ALLOW_ALL, 1.0F, -10.0F, 0u};
    const TextLogitsFilterParams fp{outputs, 2u, TEXT_FILTER_GROUPS, TEXT_MAX_CANDIDATES};
    CommandGraph fg;
    fg.add("text_logits_row_max", {yF32, fRows, fGroupMax}, fp, {TEXT_FILTER_GROUPS, 2, 1}, {256, 1, 1});
    fg.add("text_logits_max_reduce", {fGroupMax, fSums}, fp, {1, 2, 1}, {256, 1, 1});
    fg.add("text_logits_row_filter", {yF32, fRows, fSums, fTg, fCands}, fp, {TEXT_FILTER_GROUPS, 2, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(fg.dispatches()).wait());
    const auto *sums = static_cast<const TextLogitsSummary *>(fSums.contents());
    // pack_dflash_verify_ids: normal pack + clamp when treeSizes[lane] < 1 + proposals.
    {
      constexpr uint32_t stride = SPLASH_TARGET_VERIFY_ROWS;
      const auto treeTok = sharedBuffer(backend, 2 * stride * 4);
      const auto treeSz = sharedBuffer(backend, 2 * 4);
      const auto meta = sharedBuffer(backend, 2 * 16);
      const auto outIds = sharedBuffer(backend, 16 * 4);
      auto *tt = static_cast<uint32_t *>(treeTok.contents());
      auto *ts = static_cast<uint32_t *>(treeSz.contents());
      auto *mp = static_cast<uint32_t *>(meta.contents());
      auto *oi = static_cast<uint32_t *>(outIds.contents());
      std::memset(oi, 0x77, 16 * 4);
      // Lane 0: anchor=101, 4 proposals available, wants 4 -> [101, 201, 202, 203, 204] at dst 0.
      tt[0] = 101; tt[1] = 201; tt[2] = 202; tt[3] = 203; tt[4] = 204;
      ts[0] = 5;
      mp[0] = 0; mp[1] = 4; mp[2] = stride; mp[3] = 0;
      // Lane 1: anchor=301, only 2 tokens in tree (anchor + 1), wants 3 -> [301, 401, 301, 301] at dst 5.
      tt[stride + 0] = 301; tt[stride + 1] = 401; tt[stride + 2] = 999; tt[stride + 3] = 998;
      ts[1] = 2;
      mp[4] = 5; mp[5] = 3; mp[6] = stride; mp[7] = 0;
      splash::ops::HybridText ht(backend, 16, 256);
      CommandGraph pg;
      ht.packDFlashVerifyIds(pg, treeTok, treeSz, meta, outIds, 2u);
      static_cast<void>(backend.submitCommandAsync(pg.dispatches()).wait());
      const std::array<uint32_t, 9> expected{101, 201, 202, 203, 204, 301, 401, 301, 301};
      for (size_t i = 0; i < expected.size(); ++i)
        require(oi[i] == expected[i], "pack_dflash_verify_ids mismatch");
    }
    const auto *tg = static_cast<const float *>(fTg.contents());
    const auto *cands = static_cast<const TextCandidate *>(fCands.contents());
    for (uint32_t r = 0; r < 2; ++r) {
      float refMax = -INFINITY;
      for (uint32_t c = 0; c < outputs; ++c) {
        if (r == 0 && c < 1000 && c != 2) continue;
        refMax = std::max(refMax, gf[r * outputs + c]);
      }
      require(sums[r].max_val == refMax && sums[r].nonfinite == 0 && sums[r].overflow == 0,
              "text_logits_row_filter max mismatch");
      double refSum = 0.0;
      uint32_t refCount = 0;
      for (uint32_t c = 0; c < outputs; ++c) {
        if (r == 0 && c < 1000 && c != 2) continue;
        const float v = gf[r * outputs + c];
        if (v >= refMax + fr[r].cutoff_offset) {
          refSum += std::exp((v - refMax) * fr[r].inv_temperature);
          ++refCount;
        }
      }
      double gotSum = 0.0;
      for (uint32_t g = 0; g < TEXT_FILTER_GROUPS; ++g) gotSum += tg[r * TEXT_FILTER_GROUPS + g];
      require(std::abs(gotSum - refSum) / std::max(1.0, refSum) < 1e-5, "text_logits_row_filter sum_exp mismatch");
      if (r == 0) {
        require(sums[0].count == refCount, "text_logits_row_filter candidate count mismatch");
        for (uint32_t i = 0; i < sums[0].count; ++i)
          require(cands[i].score == gf[cands[i].id], "text_logits_row_filter candidate value mismatch");
      }
    }
  }
  // Verify fused epilogues (Relu2, Add) and split projections (split_f32_bf16, split2, split3)
  // across rows 1..8 match separate projections bit-exact.
  {
    splash::ops::HybridText ht(backend, 8, 64);
    constexpr uint32_t in = 64u, o0 = 40u, o1 = 36u, o2 = 20u;
    const auto x = sharedBuffer(backend, 8 * in * 2);
    const auto wAll = sharedBuffer(backend, (o0 + o1 + o2) * in * 2);
    for (uint32_t i = 0; i < 8 * in; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 8.0F);
    for (uint32_t i = 0; i < (o0 + o1 + o2) * in; ++i)
      bits(wAll)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16.0F);
    const splash::ops::TextMatrix m0{backend.view(wAll, 0, o0 * in * 2), o0, in};
    const splash::ops::TextMatrix m1{backend.view(wAll, o0 * in * 2, o1 * in * 2), o1, in};
    const splash::ops::TextMatrix m2{backend.view(wAll, (o0 + o1) * in * 2, o2 * in * 2), o2, in};
    const splash::ops::TextMatrix m01{backend.view(wAll, 0, (o0 + o1) * in * 2), o0 + o1, in};
    const splash::ops::TextMatrix m012{wAll, o0 + o1 + o2, in};

    const auto ref0Bf = sharedBuffer(backend, 8 * o0 * 2);
    const auto ref0F32 = sharedBuffer(backend, 8 * o0 * 4);
    const auto ref1Bf = sharedBuffer(backend, 8 * o1 * 2);
    const auto ref2Bf = sharedBuffer(backend, 8 * o2 * 2);
    const auto fused0Bf = sharedBuffer(backend, 8 * o0 * 2);
    const auto fused0F32 = sharedBuffer(backend, 8 * o0 * 4);
    const auto fused1Bf = sharedBuffer(backend, 8 * o1 * 2);
    const auto fused2Bf = sharedBuffer(backend, 8 * o2 * 2);
    const auto addRef = sharedBuffer(backend, 8 * o0 * 2);
    const auto addFused = sharedBuffer(backend, 8 * o0 * 2);

    for (uint32_t r : {1u, 3u, 4u, 5u, 8u}) {
      for (uint32_t i = 0; i < r * o0; ++i) {
        const uint16_t v = roundBfloat16(float(int(rng() % 21) - 10) / 8.0F);
        bits(addRef)[i] = v;
        bits(addFused)[i] = v;
      }
      CommandGraph g;
      ht.project(g, m0, x, ref0Bf, r);
      g.add("clamped_squared_relu", {ref0Bf}, {r * o0 / 8u, 1, 1}, {8, 1, 1});
      ht.project(g, m0, x, fused0Bf, r, false, splash::ops::TextEpilogue::Relu2);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      require(!std::memcmp(ref0Bf.contents(), fused0Bf.contents(), r * o0 * 2), "fused Relu2 mismatch");

      CommandGraph gAdd;
      ht.project(gAdd, m0, x, ref0Bf, r);
      gAdd.add("shared_routed_sum", {addRef, ref0Bf}, {r * o0 / 8u, 1, 1}, {8, 1, 1});
      ht.project(gAdd, m0, x, addFused, r, false, splash::ops::TextEpilogue::Add);
      static_cast<void>(backend.submitCommandAsync(gAdd.dispatches()).wait());
      require(!std::memcmp(addRef.contents(), addFused.contents(), r * o0 * 2), "fused Add mismatch");

      CommandGraph g2;
      ht.project(g2, m0, x, ref0F32, r, true);
      ht.project(g2, m1, x, ref1Bf, r);
      ht.projectSplitF32Bf16(g2, m01, x, fused0F32, fused1Bf, o0, o1, r);
      static_cast<void>(backend.submitCommandAsync(g2.dispatches()).wait());
      require(!std::memcmp(ref0F32.contents(), fused0F32.contents(), r * o0 * 4), "split_f32_bf16 f32 mismatch");
      require(!std::memcmp(ref1Bf.contents(), fused1Bf.contents(), r * o1 * 2), "split_f32_bf16 bf16 mismatch");

      CommandGraph g3;
      ht.project(g3, m0, x, ref0Bf, r);
      ht.project(g3, m1, x, ref1Bf, r);
      ht.project(g3, m2, x, ref2Bf, r);
      ht.projectSplit2(g3, m01, x, fused0Bf, fused1Bf, o0, o1, r);
      static_cast<void>(backend.submitCommandAsync(g3.dispatches()).wait());
      require(!std::memcmp(ref0Bf.contents(), fused0Bf.contents(), r * o0 * 2), "split2 out0 mismatch");
      require(!std::memcmp(ref1Bf.contents(), fused1Bf.contents(), r * o1 * 2), "split2 out1 mismatch");

      std::memset(fused0Bf.contents(), 0, r * o0 * 2);
      std::memset(fused1Bf.contents(), 0, r * o1 * 2);
      std::memset(fused2Bf.contents(), 0, r * o2 * 2);
      CommandGraph g4;
      ht.projectSplit3(g4, m012, x, fused0Bf, fused1Bf, fused2Bf, o0, o1, o2, r);
      static_cast<void>(backend.submitCommandAsync(g4.dispatches()).wait());
      require(!std::memcmp(ref0Bf.contents(), fused0Bf.contents(), r * o0 * 2), "split3 out0 mismatch");
      require(!std::memcmp(ref1Bf.contents(), fused1Bf.contents(), r * o1 * 2), "split3 out1 mismatch");
      require(!std::memcmp(ref2Bf.contents(), fused2Bf.contents(), r * o2 * 2), "split3 out2 mismatch");
    }
  }
  // Verify Q8_0 trunk projections (r1..r8, Relu2, Add, split3, m16, m64, generic)
  // against dequantized BF16 reference.
  {
    constexpr uint32_t maxRows = 128u, in = 128u, o0 = 64u, o1 = 64u, o2 = 64u, totalOut = o0 + o1 + o2;
    splash::ops::HybridText ht(backend, maxRows, 64);
    const auto x = sharedBuffer(backend, maxRows * in * 2);
    const auto codes = sharedBuffer(backend, totalOut * in);
    const auto scales = sharedBuffer(backend, totalOut * (in / 32u) * 2);
    const auto deqBf = sharedBuffer(backend, totalOut * in * 2);
    for (uint32_t i = 0; i < 64u * in; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16.0F);
    // Rows past 64, for the 128-row tiles, come from their own generator so
    // the cases below them keep the values their tolerances were set on.
    std::mt19937 tileRng(128);
    for (uint32_t i = 64u * in; i < maxRows * in; ++i)
      bits(x)[i] = roundBfloat16(float(int(tileRng() % 31) - 15) / 16.0F);
    auto *cPtr = static_cast<int8_t *>(codes.contents());
    auto *sPtr = bits(scales);
    auto *dPtr = bits(deqBf);
    for (uint32_t o = 0; o < totalOut; ++o) {
      for (uint32_t b = 0; b < in / 32u; ++b) {
        const float sc = float(1 + int(rng() % 8)) / 128.0F;
        const uint16_t bfSc = roundBfloat16(sc);
        sPtr[o * (in / 32u) + b] = bfSc;
        const float fsc = widenBfloat16(bfSc);
        for (uint32_t k = 0; k < 32u; ++k) {
          const int8_t q = static_cast<int8_t>(int(rng() % 255) - 127);
          cPtr[o * in + b * 32u + k] = q;
          dPtr[o * in + b * 32u + k] = roundBfloat16(float(q) * fsc);
        }
      }
    }
    const splash::ops::TextMatrix q8All{codes, totalOut, in, scales};
    const splash::ops::TextMatrix bfAll{deqBf, totalOut, in};
    const splash::ops::TextMatrix q8Part{backend.view(codes, 0, o0 * in), o0, in,
                                         backend.view(scales, 0, o0 * (in / 32u) * 2)};
    const splash::ops::TextMatrix bfPart{backend.view(deqBf, 0, o0 * in * 2), o0, in};
    const auto yRef = sharedBuffer(backend, maxRows * totalOut * 2);
    const auto yQ8 = sharedBuffer(backend, maxRows * totalOut * 2);
    auto checkExact = [&](const MetalBuffer &got, uint32_t rows, uint32_t outCols, uint32_t mode,
                          const MetalBuffer *addInit, const char *msg) {
      const auto *pg = bits(got);
      const auto *px = bits(x);
      const auto *pa = addInit ? bits(*addInit) : nullptr;
      for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t o = 0; o < outCols; ++o) {
          float acc = 0.0F;
          for (uint32_t b = 0; b < in / 32u; ++b) {
            const float fsc = widenBfloat16(sPtr[o * (in / 32u) + b]);
            float bdot = 0.0F;
            for (uint32_t k = 0; k < 32u; ++k)
              bdot += widenBfloat16(px[row * in + b * 32u + k]) * float(cPtr[o * in + b * 32u + k]);
            acc += bdot * fsc;
          }
          float expected = widenBfloat16(roundBfloat16(acc));
          if (mode == 1u) {
            const float v = 16.0F * std::tanh(std::max(0.0F, expected) / 16.0F);
            expected = widenBfloat16(roundBfloat16(v * v));
          } else if (mode == 2u) {
            expected = widenBfloat16(roundBfloat16(widenBfloat16(pa[row * outCols + o]) + expected));
          }
          const float actual = widenBfloat16(pg[row * outCols + o]);
          const float tol = (rows >= 9u ? 0.08F : 0.004F) + (rows >= 9u ? 0.015F : 0.008F) * std::abs(expected);
          if (std::abs(actual - expected) > tol) {
            std::cerr << msg << ": r=" << rows << " (" << row << "," << o << ") exp=" << expected
                      << " got=" << actual << " diff=" << std::abs(actual - expected) << "\n";
            require(false, msg);
          }
        }
      }
    };
    // Test r1, r4, r5, r8, m16 (13 and 37 rows)
    for (uint32_t r : {1u, 4u, 5u, 8u, 13u, 37u}) {
      CommandGraph g;
      ht.project(g, q8All, x, yQ8, r);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      checkExact(yQ8, r, totalOut, 0u, nullptr, "Q8 projection diverged from FP32 reference");
    }
    // The m16 (13 rows) and m64 (128 rows) tiles, with BF16 and with FP32
    // outputs (a verify's logits past 8 rows). They stage each weight as BF16
    // and sum in FP32, so the reference does too: from the unrounded weights a
    // sum that cancels (|terms| 221 against 1.2 at row 59) moves past any
    // tolerance tight enough to catch a wrong tile.
    {
      const auto yF32 = sharedBuffer(backend, maxRows * totalOut * 4);
      for (uint32_t r : {13u, 128u}) {
        CommandGraph g;
        ht.project(g, q8All, x, yQ8, r);
        ht.project(g, q8All, x, yF32, r, true);
        static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
        const auto *f32 = static_cast<const float *>(yF32.contents());
        for (uint32_t row = 0; row < r; ++row) {
          for (uint32_t o = 0; o < totalOut; ++o) {
            float staged = 0.0F, magnitude = 0.0F;
            for (uint32_t k = 0; k < in; ++k) {
              const float term = widenBfloat16(bits(x)[row * in + k]) * widenBfloat16(dPtr[o * in + k]);
              staged += term;
              magnitude += std::abs(term);
            }
            const float bf = widenBfloat16(bits(yQ8)[row * totalOut + o]), fp = f32[row * totalOut + o];
            if (std::abs(bf - staged) > 0x1p-8F * std::abs(staged) + 1e-4F * magnitude ||
                std::abs(fp - staged) > 1e-4F * magnitude) {
              std::cerr << "r=" << r << " (" << row << "," << o << ") staged=" << staged << " bf16=" << bf
                        << " f32=" << fp << "\n";
              require(false, "Q8 tile diverged from its BF16-staged reference");
            }
          }
        }
      }
    }
    // Test Q8 Relu2, Add, split3 on r3 and r7
    const auto aInit = sharedBuffer(backend, 8 * o0 * 2);
    const auto aQ8 = sharedBuffer(backend, 8 * o0 * 2);
    const auto s0 = sharedBuffer(backend, 8 * o0 * 2);
    const auto s1 = sharedBuffer(backend, 8 * o1 * 2);
    const auto s2 = sharedBuffer(backend, 8 * o2 * 2);
    for (uint32_t r : {3u, 7u}) {
      for (uint32_t i = 0; i < r * o0; ++i) {
        const uint16_t v = roundBfloat16(float(int(rng() % 21) - 10) / 8.0F);
        bits(aInit)[i] = v;
        bits(aQ8)[i] = v;
      }
      CommandGraph g;
      ht.project(g, q8Part, x, yQ8, r, false, splash::ops::TextEpilogue::Relu2);
      ht.project(g, q8Part, x, aQ8, r, false, splash::ops::TextEpilogue::Add);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      checkExact(yQ8, r, o0, 1u, nullptr, "Q8 Relu2 diverged");
      checkExact(aQ8, r, o0, 2u, &aInit, "Q8 Add diverged");

      CommandGraph gS;
      ht.project(gS, q8All, x, yRef, r);
      ht.projectSplit3(gS, q8All, x, s0, s1, s2, o0, o1, o2, r);
      static_cast<void>(backend.submitCommandAsync(gS.dispatches()).wait());
      for (uint32_t row = 0; row < r; ++row) {
        require(!std::memcmp(bits(yRef) + row * totalOut, bits(s0) + row * o0, o0 * 2), "Q8 split3 out0 mismatch");
        require(!std::memcmp(bits(yRef) + row * totalOut + o0, bits(s1) + row * o1, o1 * 2), "Q8 split3 out1 mismatch");
        require(!std::memcmp(bits(yRef) + row * totalOut + o0 + o1, bits(s2) + row * o2, o2 * 2),
                "Q8 split3 out2 mismatch");
      }
    }
    // Test unaligned Q8 generic fallback (outputs = 70, rows = 10, both bf16 and f32)
    {
      constexpr uint32_t unalignedOut = 70u, unalignedRows = 10u;
      const splash::ops::TextMatrix q8U{backend.view(codes, 0, unalignedOut * in), unalignedOut, in,
                                        backend.view(scales, 0, unalignedOut * (in / 32u) * 2)};
      const auto f32Q8 = sharedBuffer(backend, unalignedRows * unalignedOut * 4);
      CommandGraph gU;
      ht.project(gU, q8U, x, yQ8, unalignedRows);
      ht.project(gU, q8U, x, f32Q8, unalignedRows, true);
      static_cast<void>(backend.submitCommandAsync(gU.dispatches()).wait());
      checkExact(yQ8, unalignedRows, unalignedOut, 0u, nullptr, "Q8 generic bf16 diverged");
      const auto *fq = static_cast<const float *>(f32Q8.contents());
      const auto *px = bits(x);
      for (uint32_t row = 0; row < unalignedRows; ++row) {
        for (uint32_t o = 0; o < unalignedOut; ++o) {
          float acc = 0.0F;
          for (uint32_t b = 0; b < in / 32u; ++b) {
            const float fsc = widenBfloat16(sPtr[o * (in / 32u) + b]);
            float bdot = 0.0F;
            for (uint32_t k = 0; k < 32u; ++k)
              bdot += widenBfloat16(px[row * in + b * 32u + k]) * float(cPtr[o * in + b * 32u + k]);
            acc += bdot * fsc;
          }
          require(std::abs(fq[row * unalignedOut + o] - acc) <= 1e-4F * std::max(1.0F, std::abs(acc)),
                  "Q8 generic f32 diverged");
        }
      }
    }
    // Test Q8 rows 5..8 path (outputs >= 3072) for none, Relu2, and Add epilogues plus bit-exact row-0 parity
    {
      constexpr uint32_t m8Out = 3072u;
      const auto m8Codes = sharedBuffer(backend, m8Out * in);
      const auto m8Scales = sharedBuffer(backend, m8Out * (in / 32u) * 2);
      auto *mc = static_cast<int8_t *>(m8Codes.contents());
      auto *ms = bits(m8Scales);
      for (uint32_t o = 0; o < m8Out; ++o) {
        for (uint32_t b = 0; b < in / 32u; ++b) {
          ms[o * (in / 32u) + b] = roundBfloat16(0.015F + 0.002F * float((o + b) % 7u));
          for (uint32_t k = 0; k < 32u; ++k)
            mc[o * in + b * 32u + k] = static_cast<int8_t>(int((o * 13u + b * 7u + k * 5u) % 21u) - 10);
        }
      }
      const splash::ops::TextMatrix q8M8{m8Codes, m8Out, in, m8Scales};
      const auto yM8 = sharedBuffer(backend, 8u * m8Out * 2);
      const auto aM8 = sharedBuffer(backend, 8u * m8Out * 2);
      const auto *px = bits(x);
      for (uint32_t r : {6u, 8u}) {
        std::vector<uint16_t> aInit(r * m8Out);
        for (uint32_t i = 0; i < r * m8Out; ++i) {
          const uint16_t v = roundBfloat16(0.25F * float(int(i % 7u) - 3));
          aInit[i] = v;
          bits(aM8)[i] = v;
        }
        CommandGraph gM8;
        ht.project(gM8, q8M8, x, yM8, r);
        ht.project(gM8, q8M8, x, aM8, r, false, splash::ops::TextEpilogue::Add);
        static_cast<void>(backend.submitCommandAsync(gM8.dispatches()).wait());
        const auto *py = bits(yM8);
        const auto *pa = bits(aM8);
        for (uint32_t row = 0; row < r; ++row) {
          for (uint32_t o = 0; o < m8Out; o += 17u) {
            float acc = 0.0F;
            for (uint32_t b = 0; b < in / 32u; ++b) {
              const float fsc = widenBfloat16(ms[o * (in / 32u) + b]);
              float bdot = 0.0F;
              for (uint32_t k = 0; k < 32u; ++k)
                bdot += widenBfloat16(px[row * in + b * 32u + k]) * float(mc[o * in + b * 32u + k]);
              acc += bdot * fsc;
            }
            const float tolY = 0.015F * std::max(1.0F, std::abs(acc));
            require(std::abs(widenBfloat16(py[row * m8Out + o]) - acc) <= tolY, "Q8 m8 diverged");
            const float expAdd = widenBfloat16(aInit[row * m8Out + o]) + acc;
            const float tolA = 0.015F * std::max(1.0F, std::abs(expAdd));
            require(std::abs(widenBfloat16(pa[row * m8Out + o]) - expAdd) <= tolA, "Q8 m8 Add diverged");
          }
        }
        CommandGraph gR;
        ht.project(gR, q8M8, x, yM8, r, false, splash::ops::TextEpilogue::Relu2);
        static_cast<void>(backend.submitCommandAsync(gR.dispatches()).wait());
        for (uint32_t row = 0; row < r; ++row) {
          for (uint32_t o = 0; o < m8Out; o += 17u) {
            float acc = 0.0F;
            for (uint32_t b = 0; b < in / 32u; ++b) {
              const float fsc = widenBfloat16(ms[o * (in / 32u) + b]);
              float bdot = 0.0F;
              for (uint32_t k = 0; k < 32u; ++k)
                bdot += widenBfloat16(px[row * in + b * 32u + k]) * float(mc[o * in + b * 32u + k]);
              acc += bdot * fsc;
            }
            const float v = 16.0F * std::tanh(std::max(0.0F, widenBfloat16(roundBfloat16(acc))) / 16.0F);
            const float rel = widenBfloat16(roundBfloat16(v * v));
            const float tolR = 0.02F * std::max(1.0F, std::abs(rel));
            require(std::abs(widenBfloat16(py[row * m8Out + o]) - rel) <= tolR, "Q8 m8 Relu2 diverged");
          }
        }
      }
      // Verify bit-for-bit row-0 parity across rows = 1..8 (single-row decode,
      // 4-row MTP, and 5..8-row prompt lookup / DFlash2) for both Q8 and BF16.
      std::vector<uint16_t> q8RefNone(m8Out), q8RefAdd(m8Out), q8RefRelu2(m8Out), q8AddSeed(8u * m8Out);
      for (uint32_t i = 0; i < 8u * m8Out; ++i) q8AddSeed[i] = roundBfloat16(0.25F * float(int(i % 7u) - 3));
      for (uint32_t r : {1u, 4u, 5u, 6u, 7u, 8u}) {
        std::memcpy(bits(aM8), q8AddSeed.data(), r * m8Out * 2u);
        CommandGraph g1;
        ht.project(g1, q8M8, x, yM8, r);
        ht.project(g1, q8M8, x, aM8, r, false, splash::ops::TextEpilogue::Add);
        static_cast<void>(backend.submitCommandAsync(g1.dispatches()).wait());
        if (r == 1u) {
          std::memcpy(q8RefNone.data(), bits(yM8), m8Out * 2u);
          std::memcpy(q8RefAdd.data(), bits(aM8), m8Out * 2u);
        } else {
          require(std::memcmp(q8RefNone.data(), bits(yM8), m8Out * 2u) == 0, "Q8 row-0 parity broke across rows 1..8");
          require(std::memcmp(q8RefAdd.data(), bits(aM8), m8Out * 2u) == 0,
                  "Q8 Add row-0 parity broke across rows 1..8");
        }
        CommandGraph g2;
        ht.project(g2, q8M8, x, yM8, r, false, splash::ops::TextEpilogue::Relu2);
        static_cast<void>(backend.submitCommandAsync(g2.dispatches()).wait());
        if (r == 1u) {
          std::memcpy(q8RefRelu2.data(), bits(yM8), m8Out * 2u);
        } else {
          require(std::memcmp(q8RefRelu2.data(), bits(yM8), m8Out * 2u) == 0,
                  "Q8 Relu2 row-0 parity broke across rows 1..8");
        }
      }
      constexpr uint32_t bfIn = 256u, bfOut = 8192u;
      const auto bfX = sharedBuffer(backend, 8u * bfIn * 2u);
      const auto bfW = sharedBuffer(backend, bfOut * bfIn * 2u);
      const auto bfY = sharedBuffer(backend, 8u * bfOut * 2u);
      for (uint32_t i = 0; i < 8u * bfIn; ++i) bits(bfX)[i] = roundBfloat16(float(int((i * 19u) % 29u) - 14) / 11.0F);
      for (uint32_t i = 0; i < bfOut * bfIn; ++i)
        bits(bfW)[i] = roundBfloat16(float(int((i * 31u + (i / bfIn) * 7u) % 23u) - 11) / 37.0F);
      const splash::ops::TextMatrix bfMat{bfW, bfOut, bfIn};
      std::vector<uint16_t> bfRef(bfOut);
      for (uint32_t r : {1u, 4u, 7u, 8u}) {
        CommandGraph gb;
        ht.project(gb, bfMat, bfX, bfY, r);
        static_cast<void>(backend.submitCommandAsync(gb.dispatches()).wait());
        if (r == 1u) {
          std::memcpy(bfRef.data(), bits(bfY), bfOut * 2u);
        } else {
          require(std::memcmp(bfRef.data(), bits(bfY), bfOut * 2u) == 0,
                  "BF16 row-0 parity broke across rows 1..8");
        }
      }
    }
    // Verify Q8_0 FP32 projections (r1..r8) and Q8_0 argmax (uniform + mixed row masks + NaN).
    {
      constexpr uint32_t qIn = 128u, qOut = 1088u, qBlocks = qIn / 32u;
      const auto qX = sharedBuffer(backend, 8u * qIn * 2u);
      const auto qCodes = sharedBuffer(backend, qOut * qIn);
      const auto qScales = sharedBuffer(backend, qOut * qBlocks * 2u);
      for (uint32_t i = 0; i < 8u * qIn; ++i) bits(qX)[i] = roundBfloat16(float(int(rng() % 17u) - 8) / 8.0F);
      auto *qc = static_cast<int8_t *>(qCodes.contents());
      auto *qs = bits(qScales);
      for (uint32_t o = 0; o < qOut; ++o) {
        for (uint32_t b = 0; b < qBlocks; ++b) {
          qs[o * qBlocks + b] = roundBfloat16(0.02F + 0.003F * float((o + b) % 7u));
          for (uint32_t k = 0; k < 32u; ++k)
            qc[o * qIn + b * 32u + k] = static_cast<int8_t>(int((o * 11u + b * 7u + k * 3u) % 25u) - 12);
        }
      }
      const splash::ops::TextMatrix qMat{qCodes, qOut, qIn, qScales};
      const auto yF32 = sharedBuffer(backend, 8u * qOut * 4u);
      const auto argIds = sharedBuffer(backend, 8u * 4u);
      const auto *px = bits(qX);
      for (uint32_t r : {1u, 4u, 5u, 8u}) {
        CommandGraph g;
        ht.project(g, qMat, qX, yF32, r, true);
        static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
        const auto *got = static_cast<const float *>(yF32.contents());
        std::array<uint32_t, 8> masks{};
        for (uint32_t row = 0; row < r; ++row)
          masks[row] = (row % 2u == 0u) ? TEXT_ALLOW_ALL : (TEXT_ALLOW_MASKED | TEXT_ALLOW_END);
        // Check uniform mask and mixed per-row masks against the FP32 logits.
        for (bool mixed : {false, true}) {
          CommandGraph ga;
          if (mixed) ht.projectArgmax(ga, qMat, qX, argIds, r, 0u, std::span<const uint32_t>(masks.data(), r));
          else ht.projectArgmax(ga, qMat, qX, argIds, r, TEXT_ALLOW_ALL);
          static_cast<void>(backend.submitCommandAsync(ga.dispatches()).wait());
          const auto *idsOut = static_cast<const uint32_t *>(argIds.contents());
          for (uint32_t row = 0; row < r; ++row) {
            const uint32_t mask = mixed ? masks[row] : TEXT_ALLOW_ALL;
            float bestV = -INFINITY;
            uint32_t bestC = UINT32_MAX;
            for (uint32_t o = 0; o < qOut; ++o) {
              if (row == 0u && !mixed && (o % 37u == 0u)) {
                float ref = 0.0F;
                for (uint32_t b = 0; b < qBlocks; ++b) {
                  const float fsc = widenBfloat16(qs[o * qBlocks + b]);
                  float dot = 0.0F;
                  for (uint32_t k = 0; k < 32u; ++k)
                    dot += widenBfloat16(px[row * qIn + b * 32u + k]) * float(qc[o * qIn + b * 32u + k]);
                  ref += dot * fsc;
                }
                require(std::abs(got[row * qOut + o] - ref) <= 1e-3F * std::max(1.0F, std::abs(ref)),
                        "Q8 FP32 projection diverged");
              }
              if (mask != TEXT_ALLOW_ALL && o < 1000u && o != 2u) continue;
              const float v = got[row * qOut + o];
              if (v > bestV) {
                bestV = v;
                bestC = o;
              }
            }
            require(idsOut[row] == bestC, "Q8 argmax winner mismatch");
          }
        }
      }
      // Verify NaN detection in text_project_q8_argmax returns UINT32_MAX sentinel.
      bits(qX)[0] = 0x7FC0u;
      CommandGraph gNan;
      ht.projectArgmax(gNan, qMat, qX, argIds, 1u, TEXT_ALLOW_ALL);
      static_cast<void>(backend.submitCommandAsync(gNan.dispatches()).wait());
      require(*static_cast<const uint32_t *>(argIds.contents()) == UINT32_MAX, "Q8 argmax did not catch NaN");
    }
  }
}

// Verify HybridText::attention produces identical row-0 output across split
// boundaries whether run as 1-row decode, 4-row speculative verification, or
// ragged multi-lane batches (both FP8 Target and BF16 Prediction caches).
void attentionSplitBoundaryParity(MetalBackend &backend, bool int8Index) {
  constexpr uint32_t kLaneCtx = 16384u;
  constexpr uint32_t kTotalCtx = kLaneCtx * 2u;
  constexpr uint32_t kPage = SPLASH_TARGET_KV_BLOCK_TOKENS;
  constexpr uint32_t kLanePages = (kLaneCtx + kPage - 1u) / kPage;
  constexpr uint32_t kQuery = SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
  constexpr uint32_t kIndex = SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH;
  std::mt19937 rng(777);
  auto fillBf = [&](const MetalBuffer &b, float scale) {
    auto *p = bits(b);
    for (size_t i = 0; i < b.sizeBytes() / 2; ++i)
      p[i] = roundBfloat16(scale * float(int(rng() % 33u) - 16) / 16.0F);
  };
  auto mkMat = [&](uint32_t out, uint32_t in, float sc) -> splash::ops::TextMatrix {
    auto b = sharedBuffer(backend, uint64_t{out} * in * 2);
    fillBf(b, sc);
    return {b, out, in};
  };
  splash::ops::SparseWeights w{
      mkMat(kQuery, WIDE_WIDTH, 0.08F),
      mkMat(SPARSE_MQA_WIDTH, WIDE_WIDTH, 0.08F),
      mkMat(SPARSE_MQA_WIDTH, WIDE_WIDTH, 0.08F),
      mkMat(WIDE_WIDTH, kQuery, 0.08F),
      mkMat(kIndex, WIDE_WIDTH, 0.08F),
      mkMat(SPARSE_INDEX_WIDTH, WIDE_WIDTH, 0.08F),
      mkMat(SPARSE_INDEX_HEADS, WIDE_WIDTH, 0.08F),
      sharedBuffer(backend, WIDE_WIDTH * 2),
      sharedBuffer(backend, WIDE_WIDTH * 2),
      sharedBuffer(backend, SPARSE_INDEX_WIDTH * 2),
      sharedBuffer(backend, SPARSE_INDEX_WIDTH * 2),
  };
  fillBf(w.normQ, 1.0F);
  fillBf(w.biasQ, 0.1F);
  fillBf(w.normK, 1.0F);
  fillBf(w.biasK, 0.1F);
  {
    constexpr uint32_t kvikOut = SPARSE_MQA_WIDTH * 2u + SPARSE_INDEX_WIDTH;
    auto kvik = sharedBuffer(backend, uint64_t{kvikOut} * WIDE_WIDTH * 2);
    auto *dst = static_cast<uint8_t *>(kvik.contents());
    const size_t kB = uint64_t{SPARSE_MQA_WIDTH} * WIDE_WIDTH * 2;
    const size_t vB = uint64_t{SPARSE_MQA_WIDTH} * WIDE_WIDTH * 2;
    const size_t iB = uint64_t{SPARSE_INDEX_WIDTH} * WIDE_WIDTH * 2;
    std::memcpy(dst, w.k.values.contents(), kB);
    std::memcpy(dst + kB, w.v.values.contents(), vB);
    std::memcpy(dst + kB + vB, w.indexK.values.contents(), iB);
    w.kvIndexK = {kvik, kvikOut, WIDE_WIDTH};

    constexpr uint32_t qhOut = kQuery + SPARSE_INDEX_HEADS;
    auto qh = sharedBuffer(backend, uint64_t{qhOut} * WIDE_WIDTH * 2);
    auto *qdst = static_cast<uint8_t *>(qh.contents());
    const size_t qB = uint64_t{kQuery} * WIDE_WIDTH * 2;
    const size_t hB = uint64_t{SPARSE_INDEX_HEADS} * WIDE_WIDTH * 2;
    std::memcpy(qdst, w.q.values.contents(), qB);
    std::memcpy(qdst + qB, w.heads.values.contents(), hB);
    w.qHeads = {qh, qhOut, WIDE_WIDTH};
  }

  splash::ops::HybridText ht(backend, 64, kTotalCtx, int8Index);
  const auto pages0 = sharedBuffer(backend, kLanePages * 4);
  const auto pages1 = sharedBuffer(backend, kLanePages * 4);
  for (uint32_t i = 0; i < kLanePages; ++i) {
    static_cast<uint32_t *>(pages0.contents())[i] = i;
    static_cast<uint32_t *>(pages1.contents())[i] = kLanePages + i;
  }

  splash::ops::SparseHistory targetCache{
      sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH),
      sharedBuffer(backend, kTotalCtx * 2u),
      sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH),
      sharedBuffer(backend, kTotalCtx * 2u),
      sharedBuffer(backend, kTotalCtx * SPARSE_INDEX_WIDTH),
      sharedBuffer(backend, kTotalCtx * SparseHistory::indexScaleBytes(int8Index)),
  };
  splash::ops::SparseHistory predCache{
      sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH * 2u),
      {},
      sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH * 2u),
      {},
      sharedBuffer(backend, kTotalCtx * SPARSE_INDEX_WIDTH),
      sharedBuffer(backend, kTotalCtx * SparseHistory::indexScaleBytes(int8Index)),
  };
  {
    auto rawK = sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH * 2u);
    auto rawV = sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH * 2u);
    auto rawIK = sharedBuffer(backend, kTotalCtx * SPARSE_INDEX_WIDTH * 2u);
    fillBf(rawK, 1.5F);
    fillBf(rawV, 1.5F);
    fillBf(rawIK, 1.5F);
    std::memcpy(predCache.keys.contents(), rawK.contents(), rawK.sizeBytes());
    std::memcpy(predCache.values.contents(), rawV.contents(), rawV.sizeBytes());
    CommandGraph g;
    g.add("sparse_quantize_fp8", {rawK, targetCache.keys, targetCache.keyScales, ht.pages},
          SparseRows{0, kTotalCtx, SPARSE_MQA_WIDTH, 1, 0}, {kTotalCtx * SPARSE_MQA_WIDTH / 128u, 1, 1}, {128, 1, 1});
    g.add("sparse_quantize_fp8", {rawV, targetCache.values, targetCache.valueScales, ht.pages},
          SparseRows{0, kTotalCtx, SPARSE_MQA_WIDTH, 1, 0}, {kTotalCtx * SPARSE_MQA_WIDTH / 128u, 1, 1}, {128, 1, 1});
    for (const auto *cache : {&targetCache, &predCache})
      g.add(int8Index ? "quantize_index_k" : "sparse_quantize_fp8",
            {rawIK, cache->index, cache->indexScales, ht.pages}, SparseRows{0, kTotalCtx, SPARSE_INDEX_WIDTH, 1, 0},
            {kTotalCtx, 1, 1}, {int8Index ? 32u : 128u, 1, 1});
    static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
  }

  auto inRows = sharedBuffer(backend, 8u * WIDE_WIDTH * 2u);
  fillBf(inRows, 1.0F);
  std::vector<uint16_t> refRow(WIDE_WIDTH);

  // 1. Single-lane 1-row decode vs 4-row speculative verify across split boundaries.
  for (const auto pass : {splash::ops::SparsePass::Target, splash::ops::SparsePass::Prediction}) {
    const auto &cache = pass == splash::ops::SparsePass::Target ? targetCache : predCache;
    for (uint32_t pos : {63u, 124u, 125u, 126u, 127u, 128u, 188u, 190u, 252u, 254u, 255u, 510u, 1022u, 2046u,
                         2047u, 2048u, 2079u}) {
      std::memcpy(ht.input.contents(), inRows.contents(), WIDE_WIDTH * 2u);
      const splash::ops::AttentionLane single{0u, 1u, pos, pages0};
      {
        CommandGraph g1;
        ht.attention(g1, w, cache, {&single, 1}, pass);
        static_cast<void>(backend.submitCommandAsync(g1.dispatches()).wait());
      }
      std::memcpy(refRow.data(), ht.update.contents(), WIDE_WIDTH * 2u);

      std::memcpy(ht.input.contents(), inRows.contents(), 4u * WIDE_WIDTH * 2u);
      const splash::ops::AttentionLane verify{0u, 4u, pos, pages0};
      {
        CommandGraph g4;
        ht.attention(g4, w, cache, {&verify, 1}, pass);
        static_cast<void>(backend.submitCommandAsync(g4.dispatches()).wait());
      }
      require(!std::memcmp(refRow.data(), ht.update.contents(), WIDE_WIDTH * 2u),
              "speculative verification changed row-0 attention output across a split boundary");
    }
  }

  // 2. Multi-lane batched attention with ragged lengths and totalRows = 8 (previously halved mqaSplits).
  for (uint32_t pos0 : {126u, 255u, 2047u, 2048u, 2079u}) {
    std::memcpy(ht.input.contents(), inRows.contents(), WIDE_WIDTH * 2u);
    const splash::ops::AttentionLane solo{0u, 1u, pos0, pages0};
    {
      CommandGraph gSolo;
      ht.attention(gSolo, w, targetCache, {&solo, 1}, splash::ops::SparsePass::Target);
      static_cast<void>(backend.submitCommandAsync(gSolo.dispatches()).wait());
    }
    std::memcpy(refRow.data(), ht.update.contents(), WIDE_WIDTH * 2u);

    std::memcpy(ht.input.contents(), inRows.contents(), 8u * WIDE_WIDTH * 2u);
    const std::array<splash::ops::AttentionLane, 2> batch = {{
        {0u, 4u, pos0, pages0},
        {4u, 4u, 2047u, pages1},
    }};
    {
      CommandGraph gBatch;
      ht.attention(gBatch, w, targetCache, batch, splash::ops::SparsePass::Target);
      static_cast<void>(backend.submitCommandAsync(gBatch.dispatches()).wait());
    }
    require(!std::memcmp(refRow.data(), ht.update.contents(), WIDE_WIDTH * 2u),
            "batched multi-lane attention changed row-0 output across a split boundary");
  }

  // A dense prefix, partial four-row groups and a second batch after 31
  // rows. Exercise the actual score/select dispatches against read-only
  // pages so the lanes can share two fixtures without overwriting them.
  const std::array<splash::ops::AttentionLane, 6> lanes = {{
      {0, 8, 2046, pages0}, {8, 8, 2109, pages1}, {16, 8, 2048, pages0},
      {24, 7, 2047, pages1}, {31, 8, 2077, pages0}, {39, 9, 2111, pages1},
  }};
  CommandGraph graph;
  ht.attention(graph, w, predCache, lanes, splash::ops::SparsePass::Prediction);
  auto *codes = static_cast<uint8_t *>(predCache.index.contents());
  std::fill_n(codes, kTotalCtx * SPARSE_INDEX_WIDTH, 0);
  if (int8Index)
    std::fill_n(static_cast<_Float16 *>(predCache.indexScales.contents()), kTotalCtx, 1.0F);
  else
    std::fill_n(static_cast<uint8_t *>(predCache.indexScales.contents()), kTotalCtx, 127u);
  // On pages0 only, every sparse key outranks the tied prefix. On pages1
  // all keys tie. Predictor key k occupies physical slot k+1.
  for (uint32_t k = SPARSE_KEYS; k + 1 < kLaneCtx; ++k)
    codes[(k + 1) * SPARSE_INDEX_WIDTH] = int8Index ? 1u : 0x38u;
  const auto dispatches = graph.dispatches();
  uint32_t batches = 0, splits = 0;
  for (size_t i = 0; i < dispatches.size(); ++i) {
    const auto &score = dispatches[i];
    if (score.pipelineName == "sparse_mqa_split_bf16_batch") {
      require(score.threadgroups.x == 256u / score.threadgroups.y, "verify MQA did not reuse all split slots");
      ++splits;
    }
    if (score.pipelineName != (int8Index ? "sparse_token_scores_verify_i8" : "sparse_token_scores_verify")) continue;
    const auto &select = dispatches[i + 1];
    require(select.pipelineName == "sparse_select_tokens_batch", "verify scores lost their batched selection");
    const auto &params = *static_cast<const SparseBatchSelectParams *>(select.bytes[0].data);
    auto *queries = bits(score.buffers[0].buffer), *heads = bits(score.buffers[3].buffer);
    std::fill_n(queries, 48 * kIndex, 0);
    std::fill_n(heads, 48 * SPARSE_INDEX_HEADS, 0);
    for (uint32_t r = 0; r < 48; ++r) {
      queries[r * kIndex] = roundBfloat16(r + 1);
      heads[r * SPARSE_INDEX_HEADS] = roundBfloat16(1);
    }
    const auto *scores = static_cast<const float *>(score.buffers[4].buffer.contents());
    const auto *positions = static_cast<const uint32_t *>(select.buffers[1].buffer.contents());
    static_cast<void>(backend.submitCommandAsync(dispatches.subspan(i, 2)).wait());
    uint32_t s = 0, runs = 0;
    for (const auto &lane : lanes) {
      if ((lane.rowOffset < 31) != (batches == 0)) continue;
      const uint32_t dense = lane.position < SPARSE_KEYS ? SPARSE_KEYS - lane.position : 0;
      runs += (lane.rows - dense + 3) / 4;
      for (uint32_t r = dense; r < lane.rows; ++r, ++s) {
        const uint32_t row = lane.rowOffset + r, length = lane.position + r + 1;
        require(params.lengths[s] == length && params.dst_rows[s] == row, "wrong compact verify row");
        const auto *values = scores + s * params.score_stride;
        const bool positive = lane.pages.sameView(pages0);
        require(std::abs(values[length - 1] - (positive ? (row + 1) / std::sqrt(512.0F) : 0.0F)) < 1e-5F,
                "verify query used another row or page table");
        for (uint32_t k = length; k < params.score_stride; ++k)
          require(values[k] == -INFINITY, "future key escaped the verify mask");
        const uint32_t winners = positive ? length - SPARSE_KEYS : 0;
        for (uint32_t k = 0; k < SPARSE_KEYS; ++k)
          require(positions[row * SPARSE_KEYS + k] == (k < SPARSE_KEYS - winners ? k : k + winners),
                  "verify causal selection or tie ordering changed");
      }
    }
    require(score.threadgroups.y == runs && select.threadgroups.x == s, "wrong same-lane verification grouping");
    if (batches == 0) {
      // Poison key 2049. It is live for the second query in the shared
      // tile, but the first must still write the causal sentinel.
      constexpr uint32_t slot = SPARSE_KEYS + 2;
      if (int8Index)
        static_cast<_Float16 *>(predCache.indexScales.contents())[slot] = INFINITY;
      else
        static_cast<uint8_t *>(predCache.indexScales.contents())[slot] = 255u;
      static_cast<void>(backend.submitCommandAsync(dispatches.subspan(i, 1)).wait());
      require(scores[SPARSE_KEYS + 1] == -INFINITY, "non-finite future key leaked into a verify row");
      if (int8Index)
        static_cast<_Float16 *>(predCache.indexScales.contents())[slot] = 1.0F;
      else
        static_cast<uint8_t *>(predCache.indexScales.contents())[slot] = 127u;
    }
    ++batches;
  }
  require(batches == 2 && splits == 2, "verification fell back to serial per-lane attention");

  // At 32K, 31 verify rows fit a single MQA group but need two INT8
  // score tiles. The second tile starts inside the third lane.
  const std::array<splash::ops::AttentionLane, 4> longLanes = {{
      {0, 7, kTotalCtx - 7, ht.pages}, {7, 8, kTotalCtx - 8, ht.pages},
      {15, 8, kTotalCtx - 8, ht.pages}, {23, 8, kTotalCtx - 8, ht.pages},
  }};
  CommandGraph wide;
  ht.attention(wide, w, targetCache, longLanes, splash::ops::SparsePass::Target);
  uint32_t selected = 0, tiles = 0, mqa = 0;
  for (const auto &step : wide.dispatches()) {
    if (step.pipelineName == "sparse_mqa_split_fp8_batch") ++mqa;
    if (step.pipelineName != "sparse_select_hist_batch") continue;
    const auto &params = *static_cast<const SparseBatchSelectParams *>(step.bytes[0].data);
    for (uint32_t r = 0; r < step.threadgroups.y; ++r)
      require(params.dst_rows[r] == selected++, "a score tile lost or repeated a verify row");
    ++tiles;
  }
  require(mqa == 1 && selected == 31 && tiles == (int8Index ? 2u : 1u), "wrong long-context verify tiling");
}

// Queued expert work can follow a failed host step. Before the first
// load, every entry has exactly the unpublished state such work sees.
void unpublishedSlots(MetalBackend &backend, const splash::model::LatentExpertStore &store) {
  const auto slots = store.slotTable(0);
  const auto ids = zeros(backend, LATENT_ROUTES * sizeof(uint32_t));
  const auto desc = zeros(backend, 3 * 16);
  auto *words = static_cast<uint32_t *>(desc.contents());
  words[1] = 1;  // one tile
  words[10] = 1; // one row of expert 0
  constexpr size_t count = 64 * LATENT_HIDDEN;
  const auto x = zeros(backend, count * 2);
  const auto y = sharedBuffer(backend, count * 2);
  std::fill_n(bits(y), count, uint16_t{0xaaaa});
  CommandGraph graph;
  for (const bool up : {true, false}) {
    const uint32_t width = up ? LATENT_EXPAND_TILE : LATENT_CONTRACT_TILE;
    graph.add(up ? "latent_expand_streamed" : "latent_contract_streamed", {x, slots, ids, y}, {1, 1, 1});
    graph.addresses(store.liveChunks());
    graph.add(up ? "latent_expand_dedup_streamed" : "latent_contract_dedup_streamed",
              {x, slots, ids, desc, y}, {1, 1, 1});
    graph.addresses(store.liveChunks());
    graph.add(up ? "latent_expand_batch_streamed" : "latent_contract_batch_streamed",
              {x, slots, ids, desc, y}, {1, 1, 1}, {width, 1, 1});
    graph.addresses(store.liveChunks());
  }
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  require(std::all_of(bits(y), bits(y) + count, [](uint16_t v) { return v == 0xaaaa; }),
          "an unpublished expert wrote output");
}

void streamedExperts(MetalBackend &backend) {
  constexpr uint32_t kUnique = 4;
  constexpr uint32_t kLayers = 2;
  constexpr uint32_t kCapRows = 256;
  constexpr uint64_t kDataOffset = 10; // Deliberately non-16-byte-aligned like safetensors shards.
  constexpr uint64_t kGapBytes = 100;  // Non-contiguous gap for blob 3 fallback path.

  std::mt19937 rng(7391);
  struct Blob {
    std::vector<uint8_t> w1Codes, w1Scales, w2Codes, w2Scales;
  };
  std::vector<Blob> blobs(kUnique);
  for (uint32_t u = 0; u < kUnique; ++u) {
    blobs[u].w1Codes.resize(LATENT_W1_CODES_BYTES);
    blobs[u].w1Scales.resize(LATENT_W1_SCALES_BYTES);
    blobs[u].w2Codes.resize(LATENT_W2_CODES_BYTES);
    blobs[u].w2Scales.resize(LATENT_W2_SCALES_BYTES);
    for (auto &b : blobs[u].w1Codes) b = static_cast<uint8_t>(rng());
    for (auto &b : blobs[u].w1Scales) b = static_cast<uint8_t>(118 + rng() % 3);
    for (auto &b : blobs[u].w2Codes) b = static_cast<uint8_t>(rng());
    for (auto &b : blobs[u].w2Scales) b = static_cast<uint8_t>(118 + rng() % 3);
  }

  const auto tempPath =
      std::filesystem::temp_directory_path() / ("splash-latent-stream-test-" + std::to_string(::getpid()) + ".bin");
  struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  } guard{tempPath};

  struct TensorOwner {
    std::shared_ptr<splash::model::WeightSource> file;
    std::vector<splash::model::SourceTensor> tensors;
  };
  auto owner = std::make_shared<TensorOwner>();
  owner->tensors.reserve(kUnique * 4);
  std::array<uint64_t, kUnique * 4> offsets{};
  {
    std::ofstream out(tempPath, std::ios::binary | std::ios::trunc);
    require(out.good(), "unable to create temp expert stream test file");
    std::vector<char> header(kDataOffset, 0x5A);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    uint64_t off = 0;
    const std::vector<char> gap(kGapBytes, 0);
    for (uint32_t u = 0; u < kUnique; ++u) {
      offsets[u * 4 + 0] = off;
      out.write(reinterpret_cast<const char *>(blobs[u].w1Codes.data()), LATENT_W1_CODES_BYTES);
      off += LATENT_W1_CODES_BYTES;
      offsets[u * 4 + 1] = off;
      out.write(reinterpret_cast<const char *>(blobs[u].w1Scales.data()), LATENT_W1_SCALES_BYTES);
      off += LATENT_W1_SCALES_BYTES;
      if (u == kUnique - 1) {
        out.write(gap.data(), static_cast<std::streamsize>(gap.size()));
        off += kGapBytes;
      }
      offsets[u * 4 + 2] = off;
      out.write(reinterpret_cast<const char *>(blobs[u].w2Codes.data()), LATENT_W2_CODES_BYTES);
      off += LATENT_W2_CODES_BYTES;
      offsets[u * 4 + 3] = off;
      out.write(reinterpret_cast<const char *>(blobs[u].w2Scales.data()), LATENT_W2_SCALES_BYTES);
      off += LATENT_W2_SCALES_BYTES;
    }
    require(out.good(), "failed to write temp expert stream test file");
  }
  owner->file = std::make_shared<splash::model::WeightSource>(tempPath, splash::model::WeightReads::Uncached);
  owner->file->setDataOffset(kDataOffset);
  const std::array<uint64_t, 4> sizes = {LATENT_W1_CODES_BYTES, LATENT_W1_SCALES_BYTES, LATENT_W2_CODES_BYTES,
                                         LATENT_W2_SCALES_BYTES};
  for (uint32_t u = 0; u < kUnique; ++u) {
    for (uint32_t k = 0; k < 4; ++k) {
      owner->tensors.push_back({owner->file.get(), "U8", {sizes[k]}, offsets[u * 4 + k], sizes[k]});
    }
  }
  std::vector<std::vector<splash::model::LatentExpertSource>> layerSources(kLayers);
  for (uint32_t l = 0; l < kLayers; ++l) {
    layerSources[l].resize(LATENT_EXPERTS);
    for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
      const uint32_t u = (e + l) % kUnique;
      layerSources[l][e] = {&owner->tensors[u * 4 + 0], &owner->tensors[u * 4 + 1], &owner->tensors[u * 4 + 2],
                            &owner->tensors[u * 4 + 3]};
    }
  }

  auto fillBf = [&](const MetalBuffer &buf, float scale = 1.0F / 16.0F) {
    auto *p = bits(buf);
    for (size_t i = 0; i < buf.sizeBytes() / 2; ++i) p[i] = roundBfloat16(float(int(rng() % 31) - 15) * scale);
  };
  splash::ops::HybridText ht(backend, kCapRows, 64);
  const auto inShortcut = sharedBuffer(backend, kCapRows * WIDE_WIDTH * 2u);
  const auto inDense = sharedBuffer(backend, kCapRows * WIDE_WIDTH * 2u);
  fillBf(inShortcut);
  fillBf(inDense);

  splash::ops::TextMatrix denseUp{sharedBuffer(backend, 256u * WIDE_WIDTH * 2u), 256u, WIDE_WIDTH};
  splash::ops::TextMatrix denseDown{sharedBuffer(backend, WIDE_WIDTH * 256u * 2u), WIDE_WIDTH, 256u};
  fillBf(denseUp.values);
  fillBf(denseDown.values);

  splash::ops::LatentWeights wBase;
  wBase.gate = {sharedBuffer(backend, uint64_t{LATENT_EXPERTS} * WIDE_WIDTH * 2u), LATENT_EXPERTS, WIDE_WIDTH};
  wBase.down = {sharedBuffer(backend, uint64_t{LATENT_WIDTH} * WIDE_WIDTH * 2u), LATENT_WIDTH, WIDE_WIDTH};
  wBase.up = {sharedBuffer(backend, uint64_t{WIDE_WIDTH} * LATENT_WIDTH * 2u), WIDE_WIDTH, LATENT_WIDTH};
  wBase.norm = sharedBuffer(backend, LATENT_WIDTH * 2u);
  wBase.bias = sharedBuffer(backend, LATENT_EXPERTS * 4u);
  fillBf(wBase.gate.values);
  fillBf(wBase.down.values);
  fillBf(wBase.up.values);
  fillBf(wBase.norm, 1.0F / 8.0F);
  auto *biasRestricted = static_cast<float *>(wBase.bias.contents());
  for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) biasRestricted[e] = e < 16u ? (0.05F * float(e)) : -1e4F;
  const auto biasAll = sharedBuffer(backend, LATENT_EXPERTS * 4u);
  std::fill_n(static_cast<float *>(biasAll.contents()), LATENT_EXPERTS, 0.0F);
  const auto biasExtra = sharedBuffer(backend, LATENT_EXPERTS * 4u);
  auto *biasExtraPtr = static_cast<float *>(biasExtra.contents());
  for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) biasExtraPtr[e] = e < 17u ? (0.05F * float(e)) : -1e4F;

  std::vector<uint16_t> refL0R1(1u * WIDE_WIDTH);
  std::vector<uint16_t> refL0R4(4u * WIDE_WIDTH);
  std::vector<uint16_t> refL0R131(131u * WIDE_WIDTH);
  std::vector<uint16_t> refL0R131Extra(131u * WIDE_WIDTH);
  std::vector<uint16_t> refL1R4(4u * WIDE_WIDTH);
  std::vector<uint16_t> refL1R131All(131u * WIDE_WIDTH);
  std::vector<uint16_t> refL1R256(256u * WIDE_WIDTH);

  // Compute resident references first and release the 1.6 GiB resident expert buffers before creating the store.
  {
    constexpr uint64_t kAllCodes = uint64_t{LATENT_EXPERTS} * LATENT_W1_CODES_BYTES;
    constexpr uint64_t kAllScales = uint64_t{LATENT_EXPERTS} * LATENT_W1_SCALES_BYTES;
    splash::ops::LatentWeights wRes = wBase;
    wRes.expand = {sharedBuffer(backend, kAllCodes), sharedBuffer(backend, kAllScales)};
    wRes.contract = {sharedBuffer(backend, kAllCodes), sharedBuffer(backend, kAllScales)};
    auto populateLayer = [&](uint32_t layer) {
      auto *ec = static_cast<uint8_t *>(wRes.expand.codes.contents());
      auto *es = static_cast<uint8_t *>(wRes.expand.scales.contents());
      auto *cc = static_cast<uint8_t *>(wRes.contract.codes.contents());
      auto *cs = static_cast<uint8_t *>(wRes.contract.scales.contents());
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        const auto &b = blobs[(e + layer) % kUnique];
        std::memcpy(ec + uint64_t{e} * LATENT_W1_CODES_BYTES, b.w1Codes.data(), LATENT_W1_CODES_BYTES);
        std::memcpy(es + uint64_t{e} * LATENT_W1_SCALES_BYTES, b.w1Scales.data(), LATENT_W1_SCALES_BYTES);
        std::memcpy(cc + uint64_t{e} * LATENT_W2_CODES_BYTES, b.w2Codes.data(), LATENT_W2_CODES_BYTES);
        std::memcpy(cs + uint64_t{e} * LATENT_W2_SCALES_BYTES, b.w2Scales.data(), LATENT_W2_SCALES_BYTES);
      }
    };
    auto runResident = [&](uint32_t rows, const MetalBuffer &biasBuf, std::vector<uint16_t> &dst) {
      wRes.bias = biasBuf;
      std::memcpy(ht.shortcut.contents(), inShortcut.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
      std::memcpy(ht.input.contents(), inDense.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
      CommandGraph g;
      ht.dense(g, denseUp, denseDown, rows);
      ht.routed(g, wRes, rows);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      std::memcpy(dst.data(), ht.update.contents(), dst.size() * 2u);
    };
    populateLayer(0);
    runResident(1, wBase.bias, refL0R1);
    runResident(4, wBase.bias, refL0R4);
    runResident(131, wBase.bias, refL0R131);
    runResident(131, biasExtra, refL0R131Extra);
    populateLayer(1);
    runResident(4, wBase.bias, refL1R4);
    runResident(131, biasAll, refL1R131All);
    runResident(256, wBase.bias, refL1R256);
  }

  // Create store with 512-slot floor + 2 elastic chunks of 8 slots (528 slots total, ~1.65 GiB).
  const uint64_t floorBytes = splash::model::LatentExpertStore::minimumBytes(kLayers);
  splash::model::LatentExpertStoreOptions opts;
  opts.floorBytes = floorBytes;
  opts.memoryBytes = floorBytes + 16ull * LATENT_EXPERT_SLOT_STRIDE;
  opts.elasticChunkBytes = 8ull * LATENT_EXPERT_SLOT_STRIDE;
  opts.prefillLayers = kLayers;
  opts.prefillAheadMinRows = 256u;
  opts.prefillAheadMinDistinct = 1u;
  opts.checkSources = [owner] { owner->file->checkUnchanged(); };
  opts.readers = std::make_shared<splash::model::SsdReaders>(8);
  {
    auto cachedOpts = opts;
    cachedOpts.memoryBytes = floorBytes;
    cachedOpts.fileCache = true;
    splash::model::LatentExpertStore cachedStore(backend, layerSources, owner, std::move(cachedOpts));
    require(cachedStore.fileCacheEnabled(), "opt-in fileCache should enable decode file caching");
  }
  const uint64_t beforeStore = backend.memoryStats().allocatedBytes;
  splash::model::LatentExpertStore store(backend, std::move(layerSources), owner, std::move(opts));
  const uint64_t liveWithFloor = backend.memoryStats().allocatedBytes;
  require(liveWithFloor > beforeStore, "LatentExpertStore allocated no Metal memory");
  require(!store.fileCacheEnabled(), "LatentExpertStore fileCache must default to off");

  unpublishedSlots(backend, store);
  auto runStreamed = [&](uint32_t layer, uint32_t rows, bool isPrefill, const MetalBuffer &biasBuf,
                         const std::vector<uint16_t> &expected, const char *label) {
    splash::ops::LatentWeights wStream = wBase;
    wStream.bias = biasBuf;
    wStream.stream = &store;
    wStream.streamLayer = layer;
    std::memcpy(ht.shortcut.contents(), inShortcut.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
    std::memcpy(ht.input.contents(), inDense.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
    CommandGraph g;
    ht.routedPrepare(g, wStream, rows);
    store.addLoad(g, layer, rows, isPrefill, ht.routesBuffer(), ht.tileDescsBuffer(),
                  [&] { ht.dense(g, denseUp, denseDown, rows); });
    ht.routedExecute(g, wStream, rows);
    static_cast<void>(backend.submitCommandAsync(g.command()).wait());
    require(!std::memcmp(expected.data(), ht.update.contents(), expected.size() * 2u), label);
  };

  // A. Bit-exact parity across rows=1, rows=4 dedup, rows=131 batch with beside overlap.
  runStreamed(0, 1, false, wBase.bias, refL0R1, "streamed rows=1 differs from resident");
  runStreamed(0, 4, false, wBase.bias, refL0R4, "streamed rows=4 dedup differs from resident");
  runStreamed(0, 131, true, wBase.bias, refL0R131, "streamed rows=131 batch differs from resident");
  {
    const auto s = store.stats();
    require(s.uses[1].loads == 2 && s.uses[1].routed > 0 && s.uses[1].read <= s.uses[1].routed,
            "unexpected decode streaming stats");
    require(s.uses[0].loads == 1 && store.readBytes() > 0, "unexpected prefill streaming stats");
  }

  // B. Elastic growth to 528 slots + consecutive 2-layer prefill triggering startAhead prefetch.
  require(bool(store.growTowardCap(splash::metal::admittedWithin)), "first elastic grow failed");
  require(bool(store.growTowardCap(splash::metal::admittedWithin)), "second elastic grow failed");
  {
    const auto s = store.stats();
    require(s.chunks == 3 && s.slots == 528 && s.regrows == 2, "elastic grow stats mismatch");
  }
  auto runPrefetch = [&] {
    splash::ops::LatentWeights w0 = wBase, w1 = wBase;
    w0.stream = &store;
    w0.streamLayer = 0;
    w1.stream = &store;
    w1.streamLayer = 1;
    std::memcpy(ht.shortcut.contents(), inShortcut.contents(), uint64_t{256} * WIDE_WIDTH * 2u);
    std::memcpy(ht.input.contents(), inDense.contents(), uint64_t{256} * WIDE_WIDTH * 2u);
    CommandGraph g;
    ht.routedPrepare(g, w0, 256);
    store.addLoad(g, 0, 256, true, ht.routesBuffer(), ht.tileDescsBuffer(),
                  [&] { ht.dense(g, denseUp, denseDown, 256); });
    ht.routedExecute(g, w0, 256);
    ht.routedPrepare(g, w1, 256);
    store.addLoad(g, 1, 256, true, ht.routesBuffer(), ht.tileDescsBuffer(),
                  [&] { ht.dense(g, denseUp, denseDown, 256); });
    ht.routedExecute(g, w1, 256);
    static_cast<void>(backend.submitCommandAsync(g.command()).wait());
    require(!std::memcmp(refL1R256.data(), ht.update.contents(), refL1R256.size() * 2u),
            "prefetched layer-1 rows=256 output differs from resident");
  };
  runPrefetch();
  {
    const auto s = store.stats();
    require(s.uses[0].readAhead > 0 && s.uses[0].prefetched > 0 && s.uses[0].prefetched <= s.uses[0].read,
            "prefill next-layer read-ahead did not engage");
  }

  // C. Elastic shrink + SlotRecycler::compact parity.
  require(store.releaseAboveFloor() == 8ull * LATENT_EXPERT_SLOT_STRIDE, "releaseAboveFloor returned wrong bytes");
  require(store.releaseToFloor() == 8ull * LATENT_EXPERT_SLOT_STRIDE, "releaseToFloor returned wrong bytes");
  {
    const auto s = store.stats();
    require(s.chunks == 1 && s.slots == 512 && s.shrinks == 2, "elastic shrink stats mismatch");
  }
  runStreamed(0, 4, false, wBase.bias, refL0R4, "post-shrink layer-0 parity failed");
  runStreamed(1, 4, false, wBase.bias, refL1R4, "post-shrink layer-1 parity failed");

  // D. ARC eviction across 2 layers in 512 slots (biasAll routes hundreds of experts in layer 1).
  runStreamed(1, 131, true, biasAll, refL1R131All, "ARC eviction layer-1 parity failed");
  runStreamed(0, 4, false, wBase.bias, refL0R4, "post-eviction layer-0 reload parity failed");

  // E. WeightMemory release() / restore() lifecycle (including slotTables and refused restore).
  store.release();
  require(store.released() && store.stats().liveBytes == 0 && store.stats().chunks == 0 && store.liveChunks()->empty(),
          "store release did not clear live memory");
  require(backend.memoryStats().allocatedBytes == beforeStore,
          "store release left Metal buffers (such as slotTables) allocated");
  store.release();
  require(store.released() && backend.memoryStats().allocatedBytes == beforeStore,
          "idempotent second store release changed state or leaked memory");
  {
    const auto rejectBudget = [](uint64_t, const std::function<void()> &) -> AllocationResult {
      return AllocationFailure::EngineBudget;
    };
    bool refused = false;
    try {
      static_cast<void>(store.restore(rejectBudget));
    } catch (const MetalAllocationError &e) {
      refused = e.failure() == AllocationFailure::EngineBudget;
    }
    require(refused && store.released() && backend.memoryStats().allocatedBytes == beforeStore,
            "refused store restore leaked memory or cleared released state");
  }
  require(store.restore(splash::metal::admittedWithin), "store restore failed");
  require(!store.released() && store.stats().chunks == 1 && store.stats().slots == 512 && store.stats().resident == 0 &&
              backend.memoryStats().allocatedBytes == liveWithFloor,
          "store restore stats or memory mismatch");
  runStreamed(0, 4, false, wBase.bias, refL0R4, "post-restore layer-0 reload parity failed");

  // F. GGUF GGML_TYPE_MXFP4 packing + LatentExpertStore GGUF streaming parity.
  {
    auto packGgmlMxfp4 = [](const std::vector<uint8_t> &codes, const std::vector<uint8_t> &scales) {
      const uint64_t blocks = scales.size();
      std::vector<uint8_t> packed(blocks * 17u);
      for (uint64_t b = 0; b < blocks; ++b) {
        uint8_t *blk = packed.data() + b * 17u;
        blk[0] = scales[b];
        const uint8_t *in = codes.data() + b * 16u;
        uint8_t *qs = blk + 1;
        for (uint32_t k = 0; k < 8u; ++k) {
          qs[2u * k] = static_cast<uint8_t>((in[k] & 0x0Fu) | ((in[8u + k] & 0x0Fu) << 4));
          qs[2u * k + 1u] = static_cast<uint8_t>((in[k] >> 4) | (in[8u + k] & 0xF0u));
        }
      }
      return packed;
    };
    // Verify unpackGgmlMxfp4Matrix round-trips bit-exact before touching disk.
    {
      const auto p1 = packGgmlMxfp4(blobs[0].w1Codes, blobs[0].w1Scales);
      std::vector<uint8_t> outC(LATENT_W1_CODES_BYTES), outS(LATENT_W1_SCALES_BYTES);
      splash::model::unpackGgmlMxfp4Matrix(p1.data(), outC.data(), outS.data(), LATENT_W1_SCALES_BYTES);
      require(outC == blobs[0].w1Codes && outS == blobs[0].w1Scales, "GGML MXFP4 unpack round-trip mismatch");
    }
    const auto ggufPath =
        std::filesystem::temp_directory_path() / ("splash-gguf-stream-test-" + std::to_string(::getpid()) + ".bin");
    TempFileGuard ggufGuard{ggufPath};
    constexpr uint64_t kGgufDataOff = 96; // 32-byte GGUF alignment, deliberately non-page-aligned.
    constexpr uint64_t kMatBytes = uint64_t{LATENT_W1_SCALES_BYTES} * 17u;
    std::array<uint64_t, kUnique * 2> ggufOffs{};
    {
      std::ofstream out(ggufPath, std::ios::binary | std::ios::trunc);
      require(out.good(), "unable to create temp GGUF stream test file");
      std::vector<char> hdr(kGgufDataOff, 0x3C);
      out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
      uint64_t off = 0;
      for (uint32_t u = 0; u < kUnique; ++u) {
        const auto p1 = packGgmlMxfp4(blobs[u].w1Codes, blobs[u].w1Scales);
        const auto p2 = packGgmlMxfp4(blobs[u].w2Codes, blobs[u].w2Scales);
        ggufOffs[u * 2 + 0] = off;
        out.write(reinterpret_cast<const char *>(p1.data()), static_cast<std::streamsize>(p1.size()));
        off += kMatBytes;
        ggufOffs[u * 2 + 1] = off;
        out.write(reinterpret_cast<const char *>(p2.data()), static_cast<std::streamsize>(p2.size()));
        off += kMatBytes;
      }
      require(out.good(), "failed to write temp GGUF stream test file");
    }
    auto ggufFile = std::make_shared<splash::model::WeightSource>(ggufPath, splash::model::WeightReads::Uncached);
    ggufFile->setDataOffset(kGgufDataOff);
    std::vector<std::vector<splash::model::LatentExpertSource>> ggufSources(kLayers);
    for (uint32_t l = 0; l < kLayers; ++l) {
      ggufSources[l].resize(LATENT_EXPERTS);
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        const uint32_t u = (e + l) % kUnique;
        splash::model::LatentExpertSource entry{};
        entry.ggufW1 = {ggufFile.get(), ggufOffs[u * 2 + 0], kMatBytes};
        entry.ggufW2 = {ggufFile.get(), ggufOffs[u * 2 + 1], kMatBytes};
        ggufSources[l][e] = entry;
      }
    }
    splash::model::LatentExpertStoreOptions gOpts;
    gOpts.floorBytes = floorBytes;
    gOpts.memoryBytes = floorBytes;
    gOpts.prefillLayers = kLayers;
    gOpts.readers = std::make_shared<splash::model::SsdReaders>(4);
    splash::model::LatentExpertStore gStore(backend, std::move(ggufSources), ggufFile, std::move(gOpts));
    auto runGgufStreamed = [&](uint32_t layer, uint32_t rows, bool isPrefill, const MetalBuffer &biasBuf,
                               const std::vector<uint16_t> &expected, const char *label) {
      splash::ops::LatentWeights wStream = wBase;
      wStream.bias = biasBuf;
      wStream.stream = &gStore;
      wStream.streamLayer = layer;
      std::memcpy(ht.shortcut.contents(), inShortcut.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
      std::memcpy(ht.input.contents(), inDense.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
      CommandGraph g;
      ht.routedPrepare(g, wStream, rows);
      gStore.addLoad(g, layer, rows, isPrefill, ht.routesBuffer(), ht.tileDescsBuffer(),
                     [&] { ht.dense(g, denseUp, denseDown, rows); });
      ht.routedExecute(g, wStream, rows);
      static_cast<void>(backend.submitCommandAsync(g.command()).wait());
      require(!std::memcmp(expected.data(), ht.update.contents(), expected.size() * 2u), label);
    };
    runGgufStreamed(0, 1, false, wBase.bias, refL0R1, "GGUF streamed rows=1 differs from resident");
    runGgufStreamed(0, 4, false, wBase.bias, refL0R4, "GGUF streamed rows=4 differs from resident");
    runGgufStreamed(0, 131, true, wBase.bias, refL0R131, "GGUF streamed rows=131 differs from resident");
    runGgufStreamed(1, 4, false, wBase.bias, refL1R4, "GGUF streamed layer-1 differs from resident");
  }

  // G. Layer-major groupContinue: keep layer+1 read-ahead alive across a
  // continuation chunk even when that chunk triggers a demand miss, and keep
  // layer-0/layer-1 outputs bit-exact.
  auto regrow = [&] {
    require(bool(store.growTowardCap(splash::metal::admittedWithin)) &&
                bool(store.growTowardCap(splash::metal::admittedWithin)),
            "regrow after restore failed");
  };
  {
    store.release();
    require(store.restore(splash::metal::admittedWithin), "store restore for groupContinue failed");
    regrow();
    const auto beforeStats = store.stats();
    splash::ops::LatentWeights w0 = wBase, w0Extra = wBase, w1 = wBase;
    w0.stream = w0Extra.stream = w1.stream = &store;
    w0.streamLayer = w0Extra.streamLayer = 0;
    w1.streamLayer = 1;
    w0Extra.bias = biasExtra;
    const auto savedL0C1 = sharedBuffer(backend, 131u * WIDE_WIDTH * 2u);
    std::memcpy(ht.shortcut.contents(), inShortcut.contents(), uint64_t{256} * WIDE_WIDTH * 2u);
    std::memcpy(ht.input.contents(), inDense.contents(), uint64_t{256} * WIDE_WIDTH * 2u);
    CommandGraph g;
    // Layer 0 chunk 0 starts layer 1 read-ahead.
    ht.routedPrepare(g, w0, 256);
    store.addLoad(g, 0, 256, true, ht.routesBuffer(), ht.tileDescsBuffer(),
                  [&] { ht.dense(g, denseUp, denseDown, 256); }, false, 387u);
    ht.routedExecute(g, w0, 256);
    // Layer 0 chunk 1 (groupContinue=true) adds expert 16 (demand miss) while layer 1 read-ahead stays active.
    ht.routedPrepare(g, w0Extra, 131);
    store.addLoad(g, 0, 131, true, ht.routesBuffer(), ht.tileDescsBuffer(),
                  [&] { ht.dense(g, denseUp, denseDown, 131); }, true, 387u);
    ht.routedExecute(g, w0Extra, 131);
    splash::ops::RowCopy::add(g, ht.update, {0u, WIDE_WIDTH, 0u}, savedL0C1, {0u, WIDE_WIDTH, 0u}, 131u, WIDE_WIDTH);
    // Layer 1 chunk 0 consumes the preserved read-ahead; chunk 1 reuses resident slots.
    ht.routedPrepare(g, w1, 256);
    store.addLoad(g, 1, 256, true, ht.routesBuffer(), ht.tileDescsBuffer(),
                  [&] { ht.dense(g, denseUp, denseDown, 256); }, false, 260u);
    ht.routedExecute(g, w1, 256);
    ht.routedPrepare(g, w1, 4);
    store.addLoad(g, 1, 4, true, ht.routesBuffer(), ht.tileDescsBuffer(),
                  [&] { ht.dense(g, denseUp, denseDown, 4); }, true, 260u);
    ht.routedExecute(g, w1, 4);
    static_cast<void>(backend.submitCommandAsync(g.command()).wait());
    require(!std::memcmp(refL0R131Extra.data(), savedL0C1.contents(), refL0R131Extra.size() * 2u),
            "groupContinue layer-0 continuation chunk output differs from resident");
    require(!std::memcmp(refL1R4.data(), ht.update.contents(), refL1R4.size() * 2u),
            "groupContinue layer-1 continuation chunk output differs from resident");
    const auto afterStats = store.stats();
    require(afterStats.uses[0].readAhead > beforeStats.uses[0].readAhead &&
                afterStats.uses[0].prefetched > beforeStats.uses[0].prefetched,
            "layer+1 read-ahead did not survive groupContinue demand miss");
  }

  // H. Repeat a restricted layer with its 16 candidates already resident.
  // Read-ahead must avoid the other 496 even with room for all of them.
  runStreamed(1, 256, true, wBase.bias, refL1R256, "warm layer-1 reload failed");
  const auto ahead = store.stats().uses[0].readAhead;
  runPrefetch();
  require(store.stats().uses[0].readAhead == ahead, "read-ahead fetched unused experts for a repeated layer");

  // I. Layer 0 is warm. Layer 1 is served entirely by read-ahead, so
  // there is no demand batch to catch a changed backing file.
  store.release();
  require(store.restore(splash::metal::admittedWithin), "second store restore failed");
  regrow();
  runStreamed(0, 131, true, wBase.bias, refL0R131, "warm layer-0 reload failed");
  const auto stamp = std::filesystem::last_write_time(tempPath);
  std::filesystem::last_write_time(tempPath, stamp - std::chrono::seconds(60));
  rejects(runPrefetch, "weight source was written", "prefetch accepted a modified source");
  require(!store.stats().failure.empty(), "source validation failure was not latched");
}

// Exercise the resident prefill graph, including its indirect grids, aliased
// scratch and ordered route reduction.
void verifyInt8Prefill(MetalBackend &backend, const std::filesystem::path &directory) {
  using splash::model::NemoChonk;
  NemoChonk model(backend, directory, 256, 256, 0, 1, true, {}, std::nullopt, 1, true);
  model.preparePipelines();
  backend.beginServing();
  const auto before = backend.pipelinesCreatedWhileServing();
  std::array<uint32_t, 129> prompt;
  std::iota(prompt.begin(), prompt.end(), 1024u);
  model.reset();
  const auto first = model.append(prompt);
  const std::vector<float> expected(first.begin(), first.end());
  require(std::ranges::all_of(expected, [](float v) { return std::isfinite(v); }), "nonfinite INT8 prefill logits");
  model.reset();
  const auto next = model.append(prompt);
  require(std::ranges::equal(expected, next), "INT8 prefill logits changed on replay");
  require(backend.pipelinesCreatedWhileServing() == before, "INT8 prefill compiled a pipeline after warmup");
}

// A rejected batch must leave the prediction lane available for a retry.
// Its four verification rows share a gather with an unfinished prefill.
void verifyMixedBatch(MetalBackend &backend, const std::filesystem::path &directory, uint64_t expertBytes) {
  using splash::model::NemoChonk;
  constexpr uint32_t rows = 16;
  NemoChonk model(backend, directory, 256, rows, 0, 2, true, {expertBytes, expertBytes});
  model.preparePipelines();
  backend.beginServing();
  const auto warmPipelines = backend.pipelinesCreatedWhileServing();
  model.reset(true);
  model.reset(false, 1);
  const uint32_t token[] = {1024}, first[] = {0}, second[] = {1};
  static_cast<void>(model.append(token));
  if (expertBytes) {
    const auto prefill = model.expertStoreStats();
    require(prefill && prefill->uses[0].loads > 0 && prefill->uses[1].loads == 0,
            "one-token prompt was charged to decode");
  }
  std::array<uint32_t, rows> prompt{};
  prompt.fill(2048);
  NemoChonk::LaneSubmit batch[] = {{0, token, true, first, NemoChonk::predictionDepth}, {1, prompt, false, second}};
  rejects([&] { static_cast<void>(model.submitBatch(batch, {}, NemoChonk::Phase::Prefill).wait()); }, "workspace capacity",
          "oversized batch accepted");
  require(model.length() == 1 && model.length(1) == 0, "rejected batch advanced a lane");
  batch[1].tokens = std::span(prompt).first(2);
  static_cast<void>(model.submitBatch(batch, {}, NemoChonk::Phase::Prefill).wait());
  for (uint32_t i = 0; i <= NemoChonk::predictionDepth; ++i) {
    const auto logits = model.verifiedLogits(i);
    require(logits.size() == NemoChonk::vocabulary &&
                std::ranges::all_of(logits, [](float v) { return std::isfinite(v); }),
            "missing or nonfinite mixed-batch logits");
  }
  model.commit(0);
  model.finishStep(1);
  require(model.length() == 2 && model.length(1) == 2, "mixed batch advanced the wrong lane");

  // External (LookupIndex) proposals: reject simultaneous MTP+external, accept up to 7 external rows.
  std::array<uint32_t, 6> extTokens{1024u, 2048u, 2049u, 2050u, 2051u, 2052u};
  NemoChonk::LaneSubmit badExt = {0, extTokens, true, first, 1u, {}, 5u};
  rejects([&] { static_cast<void>(model.submitBatch({&badExt, 1}, {}, NemoChonk::Phase::Decode).wait()); }, "invalid prediction command",
          "simultaneous MTP and external proposals accepted");
  NemoChonk::LaneSubmit extSubmit = {0, extTokens, true, first, 0u, {}, 5u};
  static_cast<void>(model.submitBatch({&extSubmit, 1}, {}, NemoChonk::Phase::Decode).wait());
  for (uint32_t i = 0; i <= 5u; ++i) {
    const auto logits = model.verifiedLogits(i);
    require(logits.size() == NemoChonk::vocabulary &&
                std::ranges::all_of(logits, [](float v) { return std::isfinite(v); }),
            "missing or nonfinite external-proposal logits");
  }
  model.commit(3);
  require(model.length() == 6, "external-proposal commit advanced wrong count");

  if (expertBytes) {
    // A one-token decode can have exactly the same shape as the prompt.
    const auto before = model.expertStoreStats().value();
    const NemoChonk::LaneSubmit decode{1, token, true, second};
    static_cast<void>(model.submitBatch({&decode, 1}, {}, NemoChonk::Phase::Decode).wait());
    model.finishStep(1);
    const auto after = model.expertStoreStats().value();
    require(after.uses[0].loads == before.uses[0].loads && after.uses[1].loads > before.uses[1].loads,
            "one-token decode was charged to prefill");
  }

  // Proxy draft head must match the non-speculative target prefix on greedy
  // verification and emit a valid normalized sparse distribution when sampled.
  {
    model.reset(true);
    static_cast<void>(model.append(token));
    NemoChonk::DraftOptions options{};
    options.allowMask = TEXT_ALLOW_ALL;
    NemoChonk::LaneSubmit request{0, token, true, first, NemoChonk::predictionDepth, options};
    static_cast<void>(model.submitBatch({&request, 1}, {}, NemoChonk::Phase::Decode).wait());
    for (uint32_t j = 0; j < NemoChonk::predictionDepth; ++j)
      require(model.proposal(j) < NemoChonk::vocabulary, "greedy proxy proposal out of vocabulary");
    model.commit(0, 0, false);
    require(model.length() == 2, "draft rejection advanced too many tokens");
  }
  {
    model.reset(true);
    static_cast<void>(model.append(token));
    NemoChonk::DraftOptions options{};
    options.allowMask = TEXT_ALLOW_MASKED;
    options.invTemperature = 1.0f;
    options.seed = 42u;
    NemoChonk::LaneSubmit request{0, token, true, first, NemoChonk::predictionDepth, options};
    static_cast<void>(model.submitBatch({&request, 1}, {}, NemoChonk::Phase::Decode).wait());
    for (uint32_t j = 0; j < NemoChonk::predictionDepth; ++j) {
      require(model.verifiedLogits(j).size() == NemoChonk::vocabulary, "target vocabulary truncated");
      const auto dist = model.proposalDist(j);
      require(dist.token == model.proposal(j), "sampled proxy proposal disagrees with distribution token");
      require(!dist.candidates.empty() && dist.candidates.size() <= TEXT_PROXY_TOP_CANDS &&
                  dist.candidates.size() == dist.probs.size(),
              "invalid sampled proxy candidate count");
      double sum = 0.0;
      bool found = false;
      for (size_t i = 0; i < dist.candidates.size(); ++i) {
        const uint32_t id = dist.candidates[i];
        require(id >= NemoChonk::firstTextToken && id < NemoChonk::vocabulary,
                "sampled proxy candidate outside allowed vocabulary");
        require(std::isfinite(dist.probs[i]) && dist.probs[i] >= 0.0f, "invalid sampled proxy probability");
        sum += dist.probs[i];
        if (id == dist.token) found = true;
      }
      require(found && std::abs(sum - 1.0) < 1e-4, "sampled proxy distribution not normalized");
    }
    model.commit(0);
  }

  // Cached KV pages must survive idle weight release and restore intact so
  // prefix-cache hits produce identical next-token logits afterward.
  {
    const std::array<uint32_t, 5> prefix{1u, 3u, 2048u, 2049u, 2050u};
    const std::array<uint32_t, 1> cont{2051u};
    model.reset(true, 0);
    static_cast<void>(model.append(prefix));
    std::vector<uint8_t> snap(model.snapshotBytes());
    model.captureState(0, snap);
    const NemoChonk::LaneSubmit probe{0, cont, true, first};
    static_cast<void>(model.submitBatch({&probe, 1}, {}, NemoChonk::Phase::Decode).wait());
    model.finishStep(0, true);
    const std::vector<float> expected(model.logits(0).begin(), model.logits(0).end());

    model.weightMemory().release();
    require(model.weightMemory().released(), "weight memory did not release");
    model.copyPage(first[0], second[0]);
    while (!model.weightMemory().restore(splash::metal::admittedWithin)) {
      while (model.weightMemory().writing()) std::this_thread::yield();
    }
    require(!model.weightMemory().released(), "weight memory did not restore");

    model.reset(true, 1);
    model.restoreState(1, prefix, snap, true);
    const NemoChonk::LaneSubmit replay{1, cont, true, second};
    static_cast<void>(model.submitBatch({&replay, 1}, {}, NemoChonk::Phase::Decode).wait());
    model.finishStep(1, true);
    const auto actual = model.logits(1);
    for (size_t i = 0; i < expected.size(); ++i)
      require(actual[i] == expected[i], "prefix KV was corrupted across idle weight release");
  }

  require(backend.pipelinesCreatedWhileServing() == warmPipelines, "mixed decode compiled a pipeline after warmup");

  // Layer-major multi-chunk prefill (prefillChunks=3, capacity=16) must match
  // sequential single-chunk prefill bit-exact on logits, MTP continuation, and
  // multi-lane chunk splits.
  {
    NemoChonk grouped(backend, directory, 256, rows, 0, 2, true, {expertBytes, expertBytes}, std::nullopt, 3u);
    grouped.preparePipelines();
    const uint32_t pages0[] = {0, 1, 2};
    const uint32_t pages1[] = {3, 4, 5};
    std::vector<uint32_t> prompt40(40u);
    for (uint32_t i = 0; i < 40u; ++i) prompt40[i] = 1024u + (i * 17u) % 2000u;

    // 1. Reference: sequential single-chunk prefill (16 + 16 + 8) on lane 0.
    grouped.reset(true, 0);
    for (uint32_t off = 0; off < 40u; off += rows) {
      const uint32_t take = std::min(rows, 40u - off);
      const NemoChonk::LaneSubmit sub{0, std::span(prompt40).subspan(off, take), off + take == 40u, pages0};
      static_cast<void>(grouped.submitBatch({&sub, 1}, {}, NemoChonk::Phase::Prefill).wait());
      grouped.finishStep(0, off + take == 40u);
    }
    const std::vector<float> refPrefillLogits(grouped.logits(0).begin(), grouped.logits(0).end());
    NemoChonk::DraftOptions greedyOpts{};
    greedyOpts.allowMask = TEXT_ALLOW_ALL;
    const uint32_t contTok[] = {2048u};
    const NemoChonk::LaneSubmit refDec{0, contTok, true, pages0, NemoChonk::predictionDepth, greedyOpts};
    static_cast<void>(grouped.submitBatch({&refDec, 1}, {}, NemoChonk::Phase::Decode).wait());
    std::array<uint32_t, NemoChonk::predictionDepth> refProps{};
    for (uint32_t j = 0; j < NemoChonk::predictionDepth; ++j) refProps[j] = grouped.proposal(j, 0);
    const uint32_t refVerified0 = grouped.verifiedArgmax(0, 0);
    grouped.commit(0, 0, false);

    // 2. Single-lane 3-chunk layer-major prefill (40 tokens in 1 command) on lane 1.
    grouped.reset(true, 1);
    const NemoChonk::LaneSubmit grpSub{1, prompt40, true, pages1};
    static_cast<void>(grouped.submitBatch({&grpSub, 1}, {}, NemoChonk::Phase::Prefill).wait());
    grouped.finishStep(1, true);
    const auto grpLogits = grouped.logits(1);
    for (size_t i = 0; i < refPrefillLogits.size(); ++i)
      require(grpLogits[i] == refPrefillLogits[i], "layer-major multi-chunk prefill logits diverged from single-chunk");
    const NemoChonk::LaneSubmit grpDec{1, contTok, true, pages1, NemoChonk::predictionDepth, greedyOpts};
    static_cast<void>(grouped.submitBatch({&grpDec, 1}, {}, NemoChonk::Phase::Decode).wait());
    for (uint32_t j = 0; j < NemoChonk::predictionDepth; ++j)
      require(grouped.proposal(j, 1) == refProps[j], "layer-major multi-chunk MTP proposal diverged");
    require(grouped.verifiedArgmax(0, 1) == refVerified0, "layer-major multi-chunk decode verified token diverged");
    grouped.commit(0, 1, false);

    // 3. Multi-lane layer-major prefill (20 + 20 tokens across 2 lanes, splitting chunk 1).
    // Compare bit-exact against chunk-matched sequential multi-lane prefill (16, 4+12, 8)
    // and check argmax/numerical agreement against single-lane prefill (16+4).
    std::vector<uint32_t> prompt20(prompt40.begin(), prompt40.begin() + 20);
    grouped.reset(true, 0);
    for (uint32_t off = 0; off < 20u; off += rows) {
      const uint32_t take = std::min(rows, 20u - off);
      const NemoChonk::LaneSubmit sub{0, std::span(prompt20).subspan(off, take), off + take == 20u, pages0};
      static_cast<void>(grouped.submitBatch({&sub, 1}, {}, NemoChonk::Phase::Prefill).wait());
      grouped.finishStep(0, off + take == 20u);
    }
    const std::vector<float> refSingle20(grouped.logits(0).begin(), grouped.logits(0).end());
    const size_t refSingleArgmax = static_cast<size_t>(
        std::distance(refSingle20.begin(), std::ranges::max_element(refSingle20)));

    // Sequential multi-lane reference with identical chunk geometry (16, 4+12, 8).
    grouped.reset(true, 0);
    grouped.reset(true, 1);
    {
      const NemoChonk::LaneSubmit c0{0, std::span(prompt20).subspan(0, 16), false, pages0};
      static_cast<void>(grouped.submitBatch({&c0, 1}, {}, NemoChonk::Phase::Prefill).wait());
      grouped.finishStep(0, false);
      const std::array<NemoChonk::LaneSubmit, 2> c1{{
          {0, std::span(prompt20).subspan(16, 4), true, pages0},
          {1, std::span(prompt20).subspan(0, 12), false, pages1},
      }};
      static_cast<void>(grouped.submitBatch(c1, {}, NemoChonk::Phase::Prefill).wait());
      grouped.finishStep(0, true);
      grouped.finishStep(1, false);
      const NemoChonk::LaneSubmit c2{1, std::span(prompt20).subspan(12, 8), true, pages1};
      static_cast<void>(grouped.submitBatch({&c2, 1}, {}, NemoChonk::Phase::Prefill).wait());
      grouped.finishStep(1, true);
    }
    const std::vector<float> refSeq0(grouped.logits(0).begin(), grouped.logits(0).end());
    const std::vector<float> refSeq1(grouped.logits(1).begin(), grouped.logits(1).end());

    grouped.reset(true, 0);
    grouped.reset(true, 1);
    const std::array<NemoChonk::LaneSubmit, 2> twoLane{{
        {0, prompt20, true, pages0},
        {1, prompt20, true, pages1},
    }};
    static_cast<void>(grouped.submitBatch(twoLane, {}, NemoChonk::Phase::Prefill).wait());
    grouped.finishStep(0, true);
    grouped.finishStep(1, true);
    for (size_t i = 0; i < refSeq0.size(); ++i) {
      require(grouped.logits(0)[i] == refSeq0[i] && grouped.logits(1)[i] == refSeq1[i],
              "multi-lane layer-major prefill diverged from chunk-matched sequential prefill");
    }
    for (uint32_t lane : {0u, 1u}) {
      const auto got = grouped.logits(lane);
      const size_t gotArgmax = static_cast<size_t>(std::distance(got.begin(), std::ranges::max_element(got)));
      require(gotArgmax == refSingleArgmax, "multi-lane layer-major prefill argmax diverged from single-lane");
      float maxDiff = 0.0f;
      for (size_t i = 0; i < got.size(); ++i) maxDiff = std::max(maxDiff, std::abs(got[i] - refSingle20[i]));
      require(maxDiff < 0.5f, "multi-lane layer-major prefill logits drifted beyond BF16/m16 rounding tolerance");
    }
  }

  // Lane 0 fills chunk 0 and leaves chunk 1 to more one-row lanes than a
  // delta batch takes (GDP_MAX_BATCH_LANES). Each must match the same lanes
  // run as one ordinary batch, which takes the same row count's kernels.
  {
    constexpr uint32_t kShort = GDP_MAX_BATCH_LANES + 1u;
    NemoChonk wide(backend, directory, 256, rows, 0, kShort + 1u, true, {expertBytes, expertBytes}, std::nullopt, 3u);
    wide.preparePipelines();
    std::vector<uint32_t> fill(rows), pages(kShort + 1u), shortTokens(kShort);
    for (uint32_t i = 0; i < rows; ++i) fill[i] = 1024u + (i * 31u) % 2000u;
    std::iota(pages.begin(), pages.end(), 0u);
    for (uint32_t k = 0; k < kShort; ++k) shortTokens[k] = 1500u + k * 97u;
    std::vector<NemoChonk::LaneSubmit> batch{{0, fill, true, std::span(pages).subspan(0, 1)}};
    for (uint32_t k = 0; k < kShort; ++k)
      batch.push_back({k + 1u, std::span(shortTokens).subspan(k, 1), true, std::span(pages).subspan(k + 1u, 1)});

    for (uint32_t lane = 1; lane <= kShort; ++lane) wide.reset(true, lane);
    static_cast<void>(wide.submitBatch(std::span(batch).subspan(1), {}, NemoChonk::Phase::Prefill).wait());
    std::vector<std::vector<float>> batched;
    for (uint32_t k = 0; k < kShort; ++k) {
      wide.finishStep(k + 1u, true);
      batched.emplace_back(wide.logits(k + 1u).begin(), wide.logits(k + 1u).end());
    }
    for (uint32_t lane = 0; lane <= kShort; ++lane) wide.reset(true, lane);
    static_cast<void>(wide.submitBatch(batch, {}, NemoChonk::Phase::Prefill).wait());
    for (uint32_t lane = 0; lane <= kShort; ++lane) wide.finishStep(lane, true);
    for (uint32_t k = 0; k < kShort; ++k) {
      const auto got = wide.logits(k + 1u);
      require(std::ranges::max_element(got) - got.begin() ==
                  std::ranges::max_element(batched[k]) - batched[k].begin(),
              "a short lane past the first delta batch diverged from the same lanes batched");
      float maxDiff = 0.0f;
      for (size_t i = 0; i < got.size(); ++i) maxDiff = std::max(maxDiff, std::abs(got[i] - batched[k][i]));
      require(maxDiff < 0.5f, "a short lane past the first delta batch drifted beyond BF16 rounding tolerance");
    }
  }
}

// Lane 0 needs a two-token close while lane 1 can still draft.
void verifyThinkingBudget(MetalBackend &backend, const std::filesystem::path &directory) {
  using splash::model::ResidentDecoder;
  const auto floor =
      ResidentDecoder::packedExpertBytes(directory, false) ? 0 : ResidentDecoder::minimumExpertMemoryBytes();
  ResidentDecoder decoder(backend, directory, 256, 0, 2, true, {floor, floor});
  constexpr uint32_t think = 34, close = 35;
  const uint32_t prompt[] = {1, 3, 2048, 4, think};
  const uint32_t pages[] = {0, 1};
  const splash::ThinkingBudget budgets[] = {{0, {1024, close}, close}, {6, {close}, close}};
  std::array<splash::ModelBatchItem, 2> items{};
  for (uint32_t lane = 0; lane < items.size(); ++lane) {
    splash::ModelRequest request{};
    request.id = lane + 1;
    request.prompt = prompt;
    request.maxNewTokens = 24;
    request.flags = splash::RequestIgnoreEndOfSequence;
    request.sampling.temperature = 0.7f;
    request.sampling.topK = 1;
    request.thinkingBudget = &budgets[lane];
    require(decoder.begin(request).granted(), "budget lane not admitted");
    auto &item = items[lane];
    item.requestId = request.id;
    item.pageTable = {pages + lane, 1};
    item.tokenCount = std::size(prompt);
    item.inputTokens = prompt;
  }
  splash::BatchPlan plan{};
  plan.kind = splash::WorkKind::Prefill;
  static_cast<void>(decoder.submit(plan, items, {})->wait());
  for (auto &item : items) {
    item.logicalPosition = std::size(prompt);
    item.inputTokens = {};
    item.tokenCount = 1;
  }
  plan.kind = splash::WorkKind::Decode;
  std::vector<uint32_t> output;
  for (unsigned step = 0; step < 8; ++step) {
    const auto result = decoder.submit(plan, items, {})->wait();
    for (size_t lane = 0; lane < items.size(); ++lane) {
      require(result[lane].failure.empty() && !result[lane].outputTokens.empty(), "budget decode failed");
      items[lane].logicalPosition += result[lane].outputTokens.size();
    }
    if (step == 0) {
      require(result[0].outputTokens == std::vector<uint32_t>{1024}, "draft crossed forced close");
      require(result[1].draftedTokens > 0, "active budget disabled sampled drafting");
    }
    if (step == 1) {
      require(result[0].outputTokens.front() == close, "missing final closing token");
      require(result[0].draftedTokens > 0, "sampled drafting did not resume after close");
    }
    output.insert(output.end(), result[1].outputTokens.begin(), result[1].outputTokens.end());
    if (step && output.size() > budgets[1].tokens) break;
  }
  const auto end = std::ranges::find(output, close);
  require(end != output.end() && end - output.begin() <= budgets[1].tokens, "queued token exceeded thinking budget");
  for (const auto &item : items) decoder.end(item.requestId);

  // The prompt ends at a tool result. Force the two possible openings on
  // separate lanes, then exercise the mask transition and the budget. The
  // opening itself must not consume the one token of thinking text.
  {
    constexpr uint32_t call = 9, text = 2048;
    const uint32_t reply[] = {1, 5, 6, 3, text, 4, 7, text, 8};
    const splash::ThinkingBudget optional{1, {close}, close, {think}};
    for (auto &item : items) {
      splash::ModelRequest request{};
      request.id = item.requestId;
      request.prompt = reply;
      request.maxNewTokens = 12;
      request.constraint = splash::ConstraintMode::TokenMask;
      request.thinkingBudget = &optional;
      require(decoder.begin(request).granted(), "optional thinking lane not admitted");
      item.logicalPosition = 0;
      item.inputTokens = reply;
      item.tokenCount = std::size(reply);
    }
    plan.kind = splash::WorkKind::Prefill;
    static_cast<void>(decoder.submit(plan, items, {})->wait());
    for (auto &item : items) {
      item.logicalPosition = std::size(reply);
      item.inputTokens = {};
      item.tokenCount = 1;
    }
    plan.kind = splash::WorkKind::Decode;
    const auto select = [&](uint32_t first, uint32_t second) {
      const uint32_t wanted[] = {first, second};
      for (size_t i = 0; i < items.size(); ++i) {
        std::vector<uint32_t> mask(splash::model::NemoChonk::vocabulary / 32);
        mask[wanted[i] / 32] = 1u << (wanted[i] % 32);
        require(!decoder.provideMask(items[i].requestId, mask, {}), "optional thinking mask rejected");
      }
      const auto step = decoder.submit(plan, items, {})->wait();
      for (size_t i = 0; i < items.size(); ++i) {
        require(step[i].failure.empty() && step[i].outputTokens == std::vector<uint32_t>{wanted[i]},
                "optional thinking mask or budget mismatch");
        ++items[i].logicalPosition;
      }
    };
    select(think, call);
    select(text, text);
    select(close, 32);
    select(call, text);
    for (const auto &item : items) decoder.end(item.requestId);
  }

  // Mid-command stateCaptures must advance asynchronously via ticket->advance()
  // and produce a restorable prefix state matching direct prefill.
  {
    std::vector<uint32_t> prompt40(40u);
    for (uint32_t i = 0; i < 40u; ++i) prompt40[i] = 1024u + (i * 13u) % 2000u;
    const uint32_t p0[] = {0, 1};
    const uint32_t p1[] = {2, 3};
    const uint32_t scoreToks[] = {1024u, 2048u};
    splash::ModelRequest req{};
    req.id = 99;
    req.prompt = prompt40;
    req.maxNewTokens = 0;
    req.scoreTokens = scoreToks;
    require(decoder.begin(req).granted(), "async capture lane not admitted");
    splash::metal::AllocationFailure refusal = splash::metal::AllocationFailure::None;
    auto resv = decoder.reserveState(99, 32u, refusal);
    require(resv != nullptr, "async capture reserveState failed");
    splash::ModelBatchItem item{};
    item.requestId = 99;
    item.pageTable = p0;
    item.inputTokens = prompt40;
    item.tokenCount = 40u;
    item.stateCaptures.push_back({32u, resv});
    splash::BatchPlan capPlan{};
    capPlan.kind = splash::WorkKind::Prefill;
    std::atomic<uint32_t> wakes{0};
    auto ticket = decoder.submit(capPlan, {&item, 1}, [&] { wakes.fetch_add(1, std::memory_order_relaxed); });
    while (!ticket->ready()) {
      ticket->advance();
      std::this_thread::yield();
    }
    const auto capRes = ticket->wait();
    require(capRes.size() == 1 && capRes[0].capturedStates.size() == 1 && capRes[0].scoreLogits.size() == 2 &&
                wakes.load(std::memory_order_relaxed) >= 2u,
            "async mid-command state capture did not run both stages cleanly");
    const auto fullScores = capRes[0].scoreLogits;
    const auto savedState = capRes[0].capturedStates[0];
    decoder.end(99);

    splash::ModelRequest req2{};
    req2.id = 100;
    req2.prompt = prompt40;
    req2.maxNewTokens = 0;
    req2.scoreTokens = scoreToks;
    req2.restoredTokens = 32u;
    require(decoder.begin(req2).granted(), "async capture restore lane not admitted");
    static_cast<void>(decoder.allocateExtent(0, splash::kv::PageForm::Full));
    decoder.copyPages(std::array<splash::kv::PageCopy, 1>{{{p0[0], p1[0]}}});
    static_cast<void>(decoder.beginRestore(100, 32u, savedState, false, {}));
    splash::ModelBatchItem tail{};
    tail.requestId = 100;
    tail.logicalPosition = 32u;
    tail.pageTable = p1;
    tail.inputTokens = std::span(prompt40).subspan(32u);
    tail.tokenCount = 8u;
    const auto tailRes = decoder.submit(capPlan, {&tail, 1}, {})->wait();
    require(tailRes.size() == 1 && tailRes[0].scoreLogits == fullScores,
            "restored mid-command state capture logits diverged from full prefill");
    decoder.end(100);
    decoder.releaseExtent(0);
  }

  // Full ResidentDecoder + KvPool + Cache idle release must free 100% of
  // decoder Metal allocations and cleanly restore prefill/decode/MTP.
  {
    const uint64_t beforeFull = backend.memoryStats().allocatedBytes;
    ResidentDecoder fullDec(backend, directory, 256, 0, 1, true, {floor, floor});
    splash::engine::KvPool pool(fullDec, fullDec.pageCount());
    splash::engine::Cache cache(pool, nullptr, {});
    splash::engine::ResidentKvMemory kvMem(pool, cache);
    fullDec.setKvMemory(&kvMem);

    constexpr uint32_t kPrefixTokens = 64u;
    std::vector<uint32_t> promptA(kPrefixTokens + 5u);
    for (uint32_t i = 0; i < promptA.size(); ++i) promptA[i] = 1024u + (i * 19u) % 2000u;
    std::vector<uint32_t> promptB = promptA;
    for (uint32_t i = kPrefixTokens; i < promptB.size(); ++i) promptB[i] = 1024u + ((i * 37u) + 71u) % 2000u;

    struct TurnOutput {
      uint32_t reused = 0;
      std::vector<uint32_t> tokens;
    };
    auto runTurn = [&](uint64_t id, std::span<const uint32_t> prompt) -> TurnOutput {
      auto hit = cache.lookup(prompt, {});
      const uint32_t boundary = hit.resumeBoundary();
      require(boundary == 0 || (boundary == kPrefixTokens && hit.state.has_value()),
              "full idle-release test saw unexpected prefix boundary");
      cache.beginRequest(id);
      if (boundary > 0) {
        require(cache.restoreRequest(id, hit).granted(), "full idle-release restoreRequest failed");
      }
      require(cache.ensureTokens(id, prompt.size() + 4u).granted(), "full idle-release ensureTokens failed");
      const auto table = cache.cutPageTable(id);
      splash::ModelRequest req{};
      req.id = id;
      req.prompt = prompt;
      req.restoredTokens = boundary;
      req.maxNewTokens = 4;
      req.flags = splash::RequestIgnoreEndOfSequence;
      require(fullDec.begin(req).granted(), "full idle-release begin failed");
      if (boundary > 0) {
        static_cast<void>(fullDec.beginRestore(id, boundary, hit.state->state(), false, {}));
      }
      splash::ModelBatchItem item{};
      item.requestId = id;
      item.logicalPosition = boundary;
      item.pageTable = table.pages;
      item.inputTokens = prompt.subspan(boundary);
      item.tokenCount = static_cast<uint32_t>(prompt.size() - boundary);
      splash::BatchPlan p{};
      p.kind = splash::WorkKind::Prefill;
      if (boundary == 0) {
        splash::metal::AllocationFailure refusal = splash::metal::AllocationFailure::None;
        auto resv = fullDec.reserveState(id, kPrefixTokens, refusal);
        require(resv != nullptr, "full idle-release reserveState failed");
        item.stateCaptures.push_back({kPrefixTokens, resv});
        auto ticket = fullDec.submit(p, {&item, 1}, {});
        while (!ticket->ready()) {
          ticket->advance();
          std::this_thread::yield();
        }
        const auto preRes = ticket->wait();
        require(preRes.size() == 1 && preRes[0].failure.empty() && preRes[0].capturedStates.size() == 1,
                "full idle-release prefill state capture failed");
        static_cast<void>(cache.publishCommittedBlocks(id, prompt, kPrefixTokens, {}));
        cache.publishCompositeState(cache.blockAt(id, kPrefixTokens), preRes[0].capturedStates[0], false);
      } else {
        const auto preRes = fullDec.submit(p, {&item, 1}, {})->wait();
        require(preRes.size() == 1 && preRes[0].failure.empty(), "full idle-release cached tail prefill failed");
      }
      item.stateCaptures.clear();
      item.logicalPosition = static_cast<uint32_t>(prompt.size());
      item.inputTokens = {};
      item.tokenCount = 1;
      p.kind = splash::WorkKind::Decode;
      const auto decRes = fullDec.submit(p, {&item, 1}, {})->wait();
      require(decRes.size() == 1 && decRes[0].failure.empty() && !decRes[0].outputTokens.empty(),
              "full idle-release decode failed");
      fullDec.end(id);
      cache.endRequest(id);
      return {boundary, decRes[0].outputTokens};
    };

    const auto releaseAndRestore = [&] {
      fullDec.weightMemory().release();
      require(fullDec.weightMemory().released() && pool.allocatedExtents(splash::kv::PageForm::Full) == 0 &&
                  cache.snapshot().pool.pagesPrefix == 0 && cache.snapshot().stateCache.entries == 0,
              "full idle-release did not drain KV pool and cache");
      require(backend.memoryStats().allocatedBytes == beforeFull,
              "full ResidentDecoder idle release leaked Metal memory");
      while (!fullDec.weightMemory().restore(splash::metal::admittedWithin)) {
        while (fullDec.weightMemory().writing()) std::this_thread::yield();
      }
      require(!fullDec.weightMemory().released() && pool.allocatedExtents(splash::kv::PageForm::Full) == 1,
              "full ResidentDecoder restore did not recover KV extent");
    };

    const TurnOutput t1 = runTurn(201, promptA);
    require(cache.snapshot().pool.pagesPrefix > 0 && cache.snapshot().stateCache.entries > 0,
            "full idle-release test did not populate cache");
    const TurnOutput t2 = runTurn(202, promptA);
    require(t2.tokens == t1.tokens, "warm cached promptA decode diverged before release");

    releaseAndRestore();
    require(cache.lookup(promptA, {}).kvBoundary == 0, "stale prefix hit survived full idle release");

    const TurnOutput t3 = runTurn(203, promptA);
    const TurnOutput t4 = runTurn(204, promptA);
    const TurnOutput t5 = runTurn(205, promptB);
    require(t3.tokens == t1.tokens && t4.tokens == t1.tokens,
            "post-restore promptA greedy decode diverged after full idle release");

    const std::vector<uint32_t> reused = {t1.reused, t2.reused, t3.reused, t4.reused, t5.reused};
    require(reused == std::vector<uint32_t>({0u, kPrefixTokens, 0u, kPrefixTokens, kPrefixTokens}),
            "unexpected Metal ResidentDecoder prefix reuse across release/reload");

    // Verify turn 5's cached-prefix reply for promptB matches a cold post-release prefill of promptB.
    releaseAndRestore();
    const TurnOutput refB = runTurn(206, promptB);
    require(refB.reused == 0 && t5.tokens == refB.tokens,
            "cached-prefix follow-up promptB diverged from cold prefill");
    fullDec.setKvMemory(nullptr);
  }
}

// Verify external DFlash2 draft model wired into ResidentDecoder:
// exact greedy parity against direct 1-row NemoChonk decode, lossless sampled
// decode with DFlash2 proposals, and hybrid prefix-cache restore parity.
void verifyExternalDFlash(MetalBackend &backend, const std::filesystem::path &nanoDir,
                          const std::filesystem::path &draftDir) {
  using splash::model::NemoChonk;
  using splash::model::ResidentDecoder;
  const auto floor =
      ResidentDecoder::packedExpertBytes(nanoDir, true) ? 0 : ResidentDecoder::minimumExpertMemoryBytes();
  const std::vector<uint32_t> prompt = {1, 3, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055, 2056, 2057, 2058, 2059,
                                        2060, 2061, 2062, 2063, 2064, 2065, 2066, 2067, 2068, 2069, 2070, 2071, 2072,
                                        2073, 2074, 2075, 2076, 2077, 2078, 2079, 4, 34, 35};
  constexpr uint32_t kGen = 24;
  // 1. Ground-truth greedy sequence via direct 1-row ResidentDecoder (no external draft).
  std::vector<uint32_t> refTokens;
  {
    ResidentDecoder ref(backend, nanoDir, 256, 0, 1, true, {floor, floor});
    splash::ModelRequest req{};
    req.id = 1;
    req.prompt = prompt;
    req.maxNewTokens = kGen;
    req.flags = splash::RequestIgnoreEndOfSequence;
    require(ref.begin(req).granted(), "ref begin failed");
    const uint32_t pages[] = {0, 1, 2, 3};
    splash::ModelBatchItem item{};
    item.requestId = 1;
    item.pageTable = pages;
    item.inputTokens = prompt;
    item.tokenCount = static_cast<uint32_t>(prompt.size());
    splash::BatchPlan plan{};
    plan.kind = splash::WorkKind::Prefill;
    static_cast<void>(ref.submit(plan, {&item, 1}, {})->wait());
    item.logicalPosition = static_cast<uint32_t>(prompt.size());
    item.inputTokens = {};
    item.tokenCount = 1;
    plan.kind = splash::WorkKind::Decode;
    while (refTokens.size() < kGen) {
      const auto res = ref.submit(plan, {&item, 1}, {})->wait();
      require(res[0].failure.empty() && !res[0].outputTokens.empty(), "ref decode failed");
      refTokens.insert(refTokens.end(), res[0].outputTokens.begin(), res[0].outputTokens.end());
      item.logicalPosition += static_cast<uint32_t>(res[0].outputTokens.size());
    }
    ref.end(1);
  }
  // 2. External DFlash2 ResidentDecoder: greedy parity + prefix snapshot/restore + sampled.
  {
    ResidentDecoder dec(backend, nanoDir, 256, 0, 2, true, {floor, floor}, draftDir);
    const uint32_t pages0[] = {0, 1, 2, 3};
    const uint32_t pages1[] = {4, 5, 6, 7};
    // 2a. Greedy decode + snapshot at prompt boundary.
    splash::ModelRequest req{};
    req.id = 10;
    req.prompt = prompt;
    req.maxNewTokens = kGen;
    req.flags = splash::RequestIgnoreEndOfSequence;
    require(dec.begin(req).granted(), "dflash begin failed");
    splash::ModelBatchItem item{};
    item.requestId = 10;
    item.pageTable = pages0;
    item.inputTokens = prompt;
    item.tokenCount = static_cast<uint32_t>(prompt.size());
    splash::BatchPlan plan{};
    plan.kind = splash::WorkKind::Prefill;
    static_cast<void>(dec.submit(plan, {&item, 1}, {})->wait());
    const auto snap = dec.snapshot(10);
    require(snap != nullptr && snap->bytes() > NemoChonk::stateSnapshotBytes(false),
            "dflash snapshot missing context window");
    item.logicalPosition = static_cast<uint32_t>(prompt.size());
    item.inputTokens = {};
    item.tokenCount = 1;
    plan.kind = splash::WorkKind::Decode;
    std::vector<uint32_t> dflashTokens;
    uint32_t totalDrafted = 0;
    while (dflashTokens.size() < kGen) {
      const auto res = dec.submit(plan, {&item, 1}, {})->wait();
      require(res[0].failure.empty() && !res[0].outputTokens.empty(), "dflash greedy decode failed");
      totalDrafted += res[0].draftedTokens;
      dflashTokens.insert(dflashTokens.end(), res[0].outputTokens.begin(), res[0].outputTokens.end());
      item.logicalPosition += static_cast<uint32_t>(res[0].outputTokens.size());
    }
    require(totalDrafted > 0, "dflash did not draft tokens");
    require(dflashTokens == refTokens, "dflash greedy output diverged from target reference");

    // 2b. Prefix restore from snapshot into a new request and verify identical continuation.
    // Copy KV pages for the prefix boundary (first 32 tokens = page 0).
    dec.end(10);
    // Test sampled DFlash2 decode (temperature=0.8, topP=0.95).
    splash::ModelRequest sreq{};
    sreq.id = 11;
    sreq.prompt = prompt;
    sreq.maxNewTokens = 16;
    sreq.flags = splash::RequestIgnoreEndOfSequence;
    sreq.sampling.temperature = 0.8f;
    sreq.sampling.topP = 0.95f;
    sreq.sampling.seed = 42;
    require(dec.begin(sreq).granted(), "dflash sampled begin failed");
    splash::ModelBatchItem sitem{};
    sitem.requestId = 11;
    sitem.pageTable = pages1;
    sitem.inputTokens = prompt;
    sitem.tokenCount = static_cast<uint32_t>(prompt.size());
    plan.kind = splash::WorkKind::Prefill;
    static_cast<void>(dec.submit(plan, {&sitem, 1}, {})->wait());
    sitem.logicalPosition = static_cast<uint32_t>(prompt.size());
    sitem.inputTokens = {};
    sitem.tokenCount = 1;
    plan.kind = splash::WorkKind::Decode;
    uint32_t sampledCount = 0, sampledDrafted = 0;
    while (sampledCount < 16) {
      const auto res = dec.submit(plan, {&sitem, 1}, {})->wait();
      require(res[0].failure.empty() && !res[0].outputTokens.empty(), "dflash sampled decode failed");
      sampledDrafted += res[0].draftedTokens;
      sampledCount += static_cast<uint32_t>(res[0].outputTokens.size());
      sitem.logicalPosition += static_cast<uint32_t>(res[0].outputTokens.size());
    }
    require(sampledDrafted > 0, "dflash sampled decode did not draft tokens");
    dec.end(11);

    // 2c. Concurrent 2-lane greedy DFlash2 decode (exercises multi-lane head RowCopy path).
    splash::ModelRequest reqA{}, reqB{};
    reqA.id = 20;
    reqA.prompt = prompt;
    reqA.maxNewTokens = kGen;
    reqA.flags = splash::RequestIgnoreEndOfSequence;
    reqB = reqA;
    reqB.id = 21;
    require(dec.begin(reqA).granted() && dec.begin(reqB).granted(), "dflash 2-lane begin failed");
    std::array<splash::ModelBatchItem, 2> items2{};
    items2[0].requestId = 20;
    items2[0].pageTable = pages0;
    items2[0].inputTokens = prompt;
    items2[0].tokenCount = static_cast<uint32_t>(prompt.size());
    items2[1].requestId = 21;
    items2[1].pageTable = pages1;
    items2[1].inputTokens = prompt;
    items2[1].tokenCount = static_cast<uint32_t>(prompt.size());
    plan.kind = splash::WorkKind::Prefill;
    static_cast<void>(dec.submit(plan, items2, {})->wait());
    for (auto &it : items2) {
      it.logicalPosition = static_cast<uint32_t>(prompt.size());
      it.inputTokens = {};
      it.tokenCount = 1;
    }
    plan.kind = splash::WorkKind::Decode;
    std::array<std::vector<uint32_t>, 2> toks2{};
    uint32_t drafted2 = 0;
    while (toks2[0].size() < kGen || toks2[1].size() < kGen) {
      std::vector<splash::ModelBatchItem> active;
      std::vector<size_t> activeIdx;
      for (size_t i = 0; i < 2; ++i)
        if (toks2[i].size() < kGen) {
          active.push_back(items2[i]);
          activeIdx.push_back(i);
        }
      const auto res = dec.submit(plan, active, {})->wait();
      for (size_t k = 0; k < active.size(); ++k) {
        const size_t i = activeIdx[k];
        require(res[k].failure.empty() && !res[k].outputTokens.empty(), "dflash 2-lane decode failed");
        drafted2 += res[k].draftedTokens;
        toks2[i].insert(toks2[i].end(), res[k].outputTokens.begin(), res[k].outputTokens.end());
        items2[i].logicalPosition += static_cast<uint32_t>(res[k].outputTokens.size());
      }
    }
    require(drafted2 > 0, "dflash 2-lane decode did not draft tokens");
    require(toks2[0] == refTokens && toks2[1] == refTokens, "dflash 2-lane greedy output diverged from reference");
    dec.end(20);
    dec.end(21);
    std::cout << "external DFlash2 parity + sampled + 2-lane passed (drafted=" << totalDrafted << ", sampledDrafted="
              << sampledDrafted << ", twoLaneDrafted=" << drafted2 << ")\n";
  }

  // 3. Layer-major 3-chunk prefill with external DFlash2 must match sequential
  // single-chunk prefill bit-exact on target logits, DFlash2 proposals, and decode.
  {
    constexpr uint32_t kRows = 16;
    const uint32_t pages0[] = {0, 1, 2, 3};
    const uint32_t pages1[] = {4, 5, 6, 7};
    NemoChonk grouped(backend, nanoDir, 256, kRows, 0, 2, true, {floor, floor}, draftDir, 3u);
    grouped.preparePipelines();
    std::vector<uint32_t> prompt40(40u);
    for (uint32_t i = 0; i < 40u; ++i) prompt40[i] = prompt[i % prompt.size()];
    NemoChonk::DraftOptions greedyOpts{};
    greedyOpts.allowMask = TEXT_ALLOW_ALL;
    const uint32_t anchor[] = {2048u};

    grouped.reset(false, 0);
    for (uint32_t off = 0; off < 40u; off += kRows) {
      const uint32_t take = std::min(kRows, 40u - off);
      const NemoChonk::LaneSubmit sub{0, std::span(prompt40).subspan(off, take), off + take == 40u, pages0};
      static_cast<void>(grouped.submitBatch({&sub, 1}, {}, NemoChonk::Phase::Prefill).wait());
      grouped.finishStep(0, off + take == 40u);
    }
    const std::vector<float> refLogits(grouped.logits(0).begin(), grouped.logits(0).end());
    const NemoChonk::LaneSubmit refDec{0, anchor, true, pages0, 7u, greedyOpts};
    static_cast<void>(grouped.submitBatch({&refDec, 1}, {}, NemoChonk::Phase::Decode).wait());
    const uint32_t refPropCount = grouped.dflashProposalCount(0);
    require(refPropCount > 0, "dflash sequential reference produced no proposals");
    std::vector<uint32_t> refProps(refPropCount);
    for (uint32_t j = 0; j < refPropCount; ++j) refProps[j] = grouped.proposal(j, 0);
    const uint32_t refVer0 = grouped.verifiedArgmax(0, 0);
    grouped.commit(0, 0, false);

    grouped.reset(false, 1);
    const NemoChonk::LaneSubmit grpSub{1, prompt40, true, pages1};
    static_cast<void>(grouped.submitBatch({&grpSub, 1}, {}, NemoChonk::Phase::Prefill).wait());
    grouped.finishStep(1, true);
    const auto grpLogits = grouped.logits(1);
    for (size_t i = 0; i < refLogits.size(); ++i)
      require(grpLogits[i] == refLogits[i], "dflash layer-major prefill logits diverged from sequential");
    const NemoChonk::LaneSubmit grpDec{1, anchor, true, pages1, 7u, greedyOpts};
    static_cast<void>(grouped.submitBatch({&grpDec, 1}, {}, NemoChonk::Phase::Decode).wait());
    require(grouped.dflashProposalCount(1) == refPropCount, "dflash layer-major proposal count diverged");
    for (uint32_t j = 0; j < refPropCount; ++j)
      require(grouped.proposal(j, 1) == refProps[j], "dflash layer-major proposal token diverged");
    require(grouped.verifiedArgmax(0, 1) == refVer0, "dflash layer-major decode verified token diverged");
    grouped.commit(0, 1, false);
    std::cout << "external DFlash2 layer-major 3-chunk parity passed (proposals=" << refPropCount << ")\n";
  }
}

void proxyDraftHeadAndFusedRoutes(MetalBackend &backend) {
  std::mt19937 rng(0x50726f78u);

  // 1. Fused latent_routes_group parity vs unfused latent_routes + latent_group.
  {
    const auto bias = sharedBuffer(backend, LATENT_EXPERTS * 4u);
    auto *bPtr = static_cast<float *>(bias.contents());
    for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) bPtr[e] = float(int(rng() % 200) - 100) * 0.005f;
    struct GroupParams {
      uint32_t count, maxRows, expandGridX, contractGridX;
    };
    for (uint32_t rows : {2u, 4u, 8u, 16u}) {
      const uint32_t count = rows * LATENT_ROUTES;
      const auto logits = sharedBuffer(backend, uint64_t{rows} * LATENT_EXPERTS * 4u);
      auto *lPtr = static_cast<float *>(logits.contents());
      for (uint32_t i = 0; i < rows * LATENT_EXPERTS; ++i) lPtr[i] = float(int(rng() % 400) - 200) * 0.02f;

      const auto refExp = sharedBuffer(backend, count * 4u);
      const auto refW = sharedBuffer(backend, count * 4u);
      const auto refGrp = sharedBuffer(backend, count * 4u);
      const auto refDescs = sharedBuffer(backend, (2u + count / 4u + LATENT_EXPERTS) * 16u);

      const auto fusedExp = sharedBuffer(backend, count * 4u);
      const auto fusedW = sharedBuffer(backend, count * 4u);
      const auto fusedGrp = sharedBuffer(backend, count * 4u);
      const auto fusedDescs = sharedBuffer(backend, (2u + count / 4u + LATENT_EXPERTS) * 16u);

      CommandGraph g;
      g.add("latent_routes", {logits, bias, refExp, refW}, {rows, 1, 1}, {32, 1, 1});
      g.add("latent_group", {refExp, refGrp, refDescs},
            GroupParams{count, 4u, LATENT_HIDDEN / 16u, LATENT_WIDTH / 16u}, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
      g.add("latent_routes_group", {logits, bias, fusedExp, fusedW, fusedGrp, fusedDescs},
            GroupParams{rows, 4u, LATENT_HIDDEN / 16u, LATENT_WIDTH / 16u}, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());

      require(std::memcmp(refExp.contents(), fusedExp.contents(), count * 4u) == 0,
              "latent_routes_group experts differ from unfused");
      require(std::memcmp(refW.contents(), fusedW.contents(), count * 4u) == 0,
              "latent_routes_group weights differ from unfused");
      const auto *rd = static_cast<const uint32_t *>(refDescs.contents());
      const auto *fd = static_cast<const uint32_t *>(fusedDescs.contents());
      require(std::memcmp(rd, fd, 32u) == 0, "latent_routes_group indirect grid headers differ");
      const uint32_t tiles = rd[1];
      require(std::memcmp(rd + 8, fd + 8, uint64_t{tiles} * 16u) == 0,
              "latent_routes_group tile descriptors differ");
      const auto *rg = static_cast<const uint32_t *>(refGrp.contents());
      const auto *fg = static_cast<const uint32_t *>(fusedGrp.contents());
      std::array<std::vector<uint32_t>, LATENT_EXPERTS> refByExp, fusedByExp;
      for (uint32_t t = 0; t < tiles; ++t) {
        const uint32_t exp = rd[(2u + t) * 4u + 0u];
        const uint32_t start = rd[(2u + t) * 4u + 1u];
        const uint32_t n = rd[(2u + t) * 4u + 2u];
        refByExp[exp].insert(refByExp[exp].end(), rg + start, rg + start + n);
        fusedByExp[exp].insert(fusedByExp[exp].end(), fg + start, fg + start + n);
      }
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        std::ranges::sort(refByExp[e]);
        std::ranges::sort(fusedByExp[e]);
        require(refByExp[e] == fusedByExp[e], "latent_routes_group expert route membership differs");
      }
    }
  }

  // 2. ProxyDraftHead pack + score + top-64 rescore (BF16 and Q8_0, greedy,
  // allow_mask filtering, dynamic context arena, and sampled distribution).
  constexpr uint32_t kVocab = 4096u;
  constexpr uint32_t kBaseRows = 2048u;
  constexpr uint32_t kCapRows = TEXT_PROXY_BASE_ROWS + 2u * TEXT_PROXY_CTX_ROWS;
  constexpr uint32_t kTiles = kCapRows / TEXT_PROXY_TILE_ROWS;
  splash::ops::HybridText ht(backend, 8, 64);

  // Build 4 distinct unit-ish query vectors x[0..3] and orthogonal-ish base weights.
  const auto xBuf = sharedBuffer(backend, 4u * WIDE_WIDTH * 2u);
  auto *xBits = bits(xBuf);
  std::vector<std::vector<float>> xVec(4, std::vector<float>(WIDE_WIDTH, 0.0f));
  for (uint32_t r = 0; r < 4u; ++r) {
    for (uint32_t k = 0; k < WIDE_WIDTH; ++k) {
      const float v = (k / 768u == r) ? (((k + r) & 1u) ? 0.8f : -0.8f) : 0.0f;
      xVec[r][k] = v;
      xBits[r * WIDE_WIDTH + k] = roundBfloat16(v);
    }
  }

  auto bfHeadBuf = sharedBuffer(backend, uint64_t{kVocab} * WIDE_WIDTH * 2u);
  auto *wBits = bits(bfHeadBuf);
  for (uint32_t tok = 0; tok < kVocab; ++tok) {
    for (uint32_t k = 0; k < WIDE_WIDTH; ++k) {
      wBits[uint64_t{tok} * WIDE_WIDTH + k] = roundBfloat16(float(int(rng() % 11) - 5) * 0.01f);
    }
  }
  auto plantRow = [&](uint32_t tok, uint32_t queryRow, float amp) {
    for (uint32_t k = 0; k < WIDE_WIDTH; ++k)
      wBits[uint64_t{tok} * WIDE_WIDTH + k] = roundBfloat16(xVec[queryRow][k] * amp);
  };
  plantRow(2u, 0u, 0.25f);    // kEnd: highest for row 0 when TEXT_ALLOW_END is set
  plantRow(1500u, 0u, 0.18f); // highest allowed text token for row 0 when kEnd is masked
  plantRow(1800u, 1u, 0.22f); // winner for row 1 (in base)
  plantRow(3500u, 2u, 0.24f); // rare token >= kBaseRows for row 2 (dynamic arena)
  plantRow(1600u, 2u, 0.14f); // fallback base winner for row 2 before dynamic pack
  plantRow(1700u, 3u, 0.20f); // peak for sampled row 3
  plantRow(1701u, 3u, 0.19f); // close runner-up for sampled row 3

  // Also construct a split Q8_0 copy of the same head.
  const auto q8Codes = sharedBuffer(backend, uint64_t{kVocab} * WIDE_WIDTH);
  const auto q8Scales = sharedBuffer(backend, uint64_t{kVocab} * (WIDE_WIDTH / 32u) * 2u);
  auto *cDst = static_cast<int8_t *>(q8Codes.contents());
  auto *sDst = bits(q8Scales);
  for (uint32_t tok = 0; tok < kVocab; ++tok) {
    for (uint32_t b = 0; b < WIDE_WIDTH / 32u; ++b) {
      float maxAbs = 0.0f;
      float vals[32];
      for (uint32_t k = 0; k < 32u; ++k) {
        const uint32_t u = uint32_t{wBits[uint64_t{tok} * WIDE_WIDTH + b * 32u + k]} << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        vals[k] = f;
        maxAbs = std::max(maxAbs, std::fabs(f));
      }
      const uint16_t scBf = roundBfloat16(maxAbs / 127.0f);
      sDst[uint64_t{tok} * (WIDE_WIDTH / 32u) + b] = scBf;
      const uint32_t su = uint32_t{scBf} << 16;
      float scF = 0.0f;
      std::memcpy(&scF, &su, 4);
      const float inv = scF > 0.0f ? (1.0f / scF) : 0.0f;
      for (uint32_t k = 0; k < 32u; ++k)
        cDst[uint64_t{tok} * WIDE_WIDTH + b * 32u + k] =
            static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(vals[k] * inv)), -127, 127));
    }
  }

  const splash::ops::TextMatrix heads[] = {
      {bfHeadBuf, kVocab, WIDE_WIDTH},
      {q8Codes, kVocab, WIDE_WIDTH, q8Scales},
      {q8Codes, kVocab, WIDE_WIDTH, halfScales(backend, q8Scales), true},
  };
  for (const auto &head : heads) {
    splash::ops::ProxyDraftHead proxy{
        zeros(backend, uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 16u),
        zeros(backend, uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 4u),
        sharedBuffer(backend, uint64_t{kCapRows} * 4u),
        kCapRows,
        kBaseRows,
    };
    std::fill_n(static_cast<uint32_t *>(proxy.dv2v.contents()), kCapRows, UINT32_MAX);
    const auto pairs = sharedBuffer(backend, 64u * 8u);
    const auto rowParams = sharedBuffer(backend, 4u * sizeof(TextDraftRowParams));
    const auto idsOut = sharedBuffer(backend, 4u * 4u);
    const auto distOut = sharedBuffer(backend, 4u * sizeof(TextProxySampleDist));

    // Pack base rows 0..2047 sequentially.
    {
      CommandGraph g;
      ht.packProxyRows(g, head, proxy, pairs, kBaseRows, true, 0u);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      const auto *dv = static_cast<const uint32_t *>(proxy.dv2v.contents());
      require(dv[0] == 0u && dv[kBaseRows - 1] == kBaseRows - 1 && dv[kBaseRows] == UINT32_MAX,
              "proxy sequential base pack dv2v mismatch");
    }

    auto *rp = static_cast<TextDraftRowParams *>(rowParams.contents());
    rp[0] = TextDraftRowParams{TEXT_ALLOW_MASKED, 0.0f, 0u, 0u, 0u, {0u, 0u, 0.0f}};
    rp[1] = TextDraftRowParams{TEXT_ALLOW_MASKED, 0.0f, 0u, 0u, 0u, {0u, 0u, 0.0f}};
    rp[2] = TextDraftRowParams{TEXT_ALLOW_MASKED, 0.0f, 0u, 0u, 0u, {0u, 0u, 0.0f}};
    rp[3] = TextDraftRowParams{TEXT_ALLOW_MASKED, 1.0f, 12345u, 6789u, 0u, {0u, 0u, 0.0f}};
    {
      CommandGraph g;
      ht.proposeProxy(g, head, proxy, xBuf, rowParams, idsOut, distOut, 4u);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      const auto *ids = static_cast<const uint32_t *>(idsOut.contents());
      require(ids[0] == 1500u, "proxy masked row 0 failed to skip kEnd");
      require(ids[1] == 1800u, "proxy base row 1 missed winner");
      require(ids[2] == 1600u, "proxy row 2 failed before dynamic pack");
      const auto &d = static_cast<const TextProxySampleDist *>(distOut.contents())[3];
      require(d.token == ids[3] && d.count > 0u && d.count <= TEXT_PROXY_TOP_CANDS,
              "proxy sampled dist metadata invalid");
      double sum = 0.0;
      bool found = false;
      for (uint32_t i = 0; i < d.count; ++i) {
        require(d.ids[i] >= 1000u && d.ids[i] < kVocab && std::isfinite(d.probs[i]) && d.probs[i] >= 0.0f,
                "proxy sampled candidate invalid");
        sum += d.probs[i];
        if (d.ids[i] == d.token) found = true;
      }
      require(found && std::abs(sum - 1.0) < 1e-4, "proxy sampled distribution not normalized");
    }

    // Draft row 2 belongs to lane 1, independent of its place in this batch.
    auto *pairPtr = static_cast<uint32_t *>(pairs.contents());
    pairPtr[0] = TEXT_PROXY_BASE_ROWS + TEXT_PROXY_CTX_ROWS;
    pairPtr[1] = 3500u;
    proxy.activeRows = TEXT_PROXY_BASE_ROWS + 1u;
    rp[0].allow_mask = TEXT_ALLOW_MASKED | TEXT_ALLOW_END;
    rp[2].proxy = {1u, 1u, 0.0f};
    rp[3].proxy.min_p = 1.0f;
    {
      CommandGraph g;
      ht.packProxyRows(g, head, proxy, pairs, 1u, false, 0u);
      ht.proposeProxy(g, head, proxy, xBuf, rowParams, idsOut, distOut, 4u);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      const auto *ids = static_cast<const uint32_t *>(idsOut.contents());
      require(ids[0] == 2u, "proxy unmasked row 0 missed kEnd winner");
      require(ids[1] == 1800u, "proxy row 1 regressed after dynamic pack");
      require(ids[2] == 3500u, "proxy row 2 missed dynamically packed rare token");
      const auto &d = static_cast<const TextProxySampleDist *>(distOut.contents())[3];
      require(d.count == 1 && d.token == 1700u && d.ids[0] == d.token && d.probs[0] == 1.0f,
              "proxy min_p failed to retain only the peak");
      rp[2].proxy.lane_id = 0;
      CommandGraph other;
      ht.proposeProxy(other, head, proxy, xBuf, rowParams, idsOut, distOut, 4u);
      static_cast<void>(backend.submitCommandAsync(other.dispatches()).wait());
      require(ids[2] == 1600u, "proxy row read the other lane's context ring");
    }
  }
}

void sizingAndStepScratch(MetalBackend &backend) {
  using splash::model::NemoChonk;
  using splash::ops::Pixtral;
  constexpr splash::model::NemoLayout q8{.q8Trunk = true};
  for (bool int8 : {false, true}) {
    const uint64_t scoreBytes = splash::ops::HybridText::scoreBytes(4096, 1048576, int8);
    require(scoreBytes == ((int8 ? 64ULL : 256ULL) << 20), "incorrect long-context sparse score budget");
    const uint64_t layerPage = splash::kv::kPageTokens * (int8 ? 646u : 645u);
    require(NemoChonk::pageBytes({.hasPredictor = false, .int8Activations = int8}) == 8u * layerPage &&
                NemoChonk::pageBytes({.int8Activations = int8}) == 9u * layerPage,
            "incorrect index scale or predictor page size");
    for (bool external : {false, true}) {
      const splash::model::NemoLayout noMtp{.q8Trunk = true, .hasPredictor = external, .int8Activations = int8};
      const auto bytes = [&](uint32_t context) {
        return NemoChonk::nonExpertBytes(context, 1u, noMtp, external);
      };
      const uint32_t extraPages = NemoChonk::pageCount(8192u) - NemoChonk::pageCount(4096u);
      require(bytes(8192u) - bytes(4096u) == 8u * layerPage * extraPages,
              "predictorless KV budget includes MTP pages");
    }
  }
  // Vision sizing must account for both Pixtral weights (~3.2 GiB) and patch arena.
  const uint64_t noVision = NemoChonk::nonExpertBytes(400000u, 2u, q8, false, 0u);
  const uint64_t smallVision = NemoChonk::nonExpertBytes(400000u, 2u, q8, false, 4096u);
  const uint64_t fullVision = NemoChonk::nonExpertBytes(400000u, 2u, q8, false, 12100u);
  require(smallVision - noVision == (3200ULL << 20) + Pixtral::plannedArenaBytes(4096u),
          "nonExpertBytes small-vision delta mismatch");
  require(fullVision - noVision == (3200ULL << 20) + Pixtral::plannedArenaBytes(12100u),
          "nonExpertBytes full-vision delta mismatch");
  require(fullVision > smallVision && fullVision - noVision > (3700ULL << 20),
          "nonExpertBytes vision budget undercounts Pixtral weights or arena");
  // Resident requiredBytes must use the same nonExpertBytes formula (including long-context scratch).
  require(NemoChonk::requiredBytes(1048576u, 1u, {}, 0u, false, 12100u) ==
              NemoChonk::nonExpertBytes(1048576u, 1u, {}, false, 12100u) + NemoChonk::totalExpertMemoryBytes(),
          "resident requiredBytes diverged from nonExpertBytes + totalExpertMemoryBytes");
  // Streamed prefill groups reserve (groupChunks - 1) extra FP32 wide-stream chunks.
  constexpr uint64_t kStreamChunkBytes = 4096ULL * 3ULL * WIDE_WIDTH * 4ULL;
  require(NemoChonk::nonExpertBytes(4096u, 1u, q8, false, 0u, true) ==
              NemoChonk::nonExpertBytes(4096u, 1u, q8, false, 0u, false),
          "4K context should reserve no extra streamed prefill chunk");
  require(NemoChonk::nonExpertBytes(8192u, 1u, q8, false, 0u, true) -
                  NemoChonk::nonExpertBytes(8192u, 1u, q8, false, 0u, false) ==
              kStreamChunkBytes,
          "8K streamed context extra prefill chunk bytes mismatch");
  require(NemoChonk::nonExpertBytes(131072u, 1u, q8, false, 0u, true) -
                  NemoChonk::nonExpertBytes(131072u, 1u, q8, false, 0u, false) ==
              3ULL * kStreamChunkBytes,
          "128K streamed context extra prefill chunk bytes mismatch");
  require(NemoChonk::requiredBytes(131072u, 1u, q8, NemoChonk::minimumExpertMemoryBytes(), false, 0u) ==
              NemoChonk::nonExpertBytes(131072u, 1u, q8, false, 0u, true) + NemoChonk::minimumExpertMemoryBytes(),
          "streamed requiredBytes diverged from nonExpertBytes(..., streamedExperts=true)");
  // Resident MLX experts stay unstreamed and skip MXFP4 INT8 expert metadata.
  constexpr splash::model::NemoLayout mlxInt8{.q8Trunk = true, .int8Activations = true, .mlxExperts = true};
  constexpr splash::model::NemoLayout mxfp4Int8{.q8Trunk = true, .int8Activations = true, .mlxExperts = false};
  require(NemoChonk::nonExpertBytes(131072u, 1u, mlxInt8, false, 0u, false) <
              NemoChonk::nonExpertBytes(131072u, 1u, mxfp4Int8, false, 0u, false),
          "MLX nonExpertBytes should not reserve MXFP4 INT8 metadata");
  require(NemoChonk::requiredBytes(131072u, 1u, mlxInt8, 0u, false, 0u) <
              NemoChonk::requiredBytes(131072u, 1u, mxfp4Int8, 0u, false, 0u),
          "MLX requiredBytes should reflect 2-bit packed experts");
  // A decode step packs every lane, each with its verification rows, however short the context.
  for (const bool streamed : {false, true})
    require(splash::model::ResidentDecoder::workspaceRows(32u, NemoChonk::maximumLanes, streamed) >=
                NemoChonk::maximumLanes * (1u + NemoChonk::maxExternalProposals),
            "a short context's workspace cannot hold a full decode step");
  // The file cache's headroom holds the experts one decode round can route:
  // one lane's 8 rows at 10 routes each, and every expert at 64 lanes.
  constexpr uint64_t kSlot = LATENT_EXPERT_SLOT_STRIDE;
  require(splash::model::decodeFileCacheHeadroomBytes(kSlot, NemoChonk::maxDecodeRowsPerLane) == 80u * kSlot &&
              splash::model::decodeFileCacheHeadroomBytes(
                  kSlot, NemoChonk::maximumLanes * NemoChonk::maxDecodeRowsPerLane) == 512u * kSlot,
          "the expert file-cache headroom does not follow the decode round's rows");

  // HybridText scratch buffers must release cleanly via StepScratch and restore constants intact.
  const uint64_t before = backend.memoryStats().allocatedBytes;
  splash::ops::HybridText ht(backend, 64u, 4096u);
  const uint64_t withHt = backend.memoryStats().allocatedBytes;
  require(withHt > before, "HybridText allocated no scratch buffers");
  std::vector<MetalBuffer> scratch(ht.scratchBuffers().begin(), ht.scratchBuffers().end());
  uint64_t sumScratch = 0;
  for (const MetalBuffer &b : scratch) sumScratch += b.allocatedBytes();
  require(sumScratch == withHt - before, "HybridText::scratchBuffers missed an allocation");
  splash::model::StepScratch releasable(backend, std::move(scratch), [&] { ht.initializeConstants(); });
  releasable.release();
  require(releasable.released(), "StepScratch did not report released");
  require(backend.memoryStats().allocatedBytes == before, "StepScratch release did not free all HybridText scratch");
  require(releasable.restore(splash::metal::admittedWithin), "StepScratch restore returned false");
  require(!releasable.released() && backend.memoryStats().allocatedBytes == withHt,
          "StepScratch restore did not recover HybridText allocation size");
  const auto *pages = static_cast<const uint32_t *>(ht.pages.contents());
  for (uint32_t i = 0; i < 4096u / SPLASH_TARGET_KV_BLOCK_TOKENS; ++i)
    require(pages[i] == i, "HybridText pages identity table not restored");
  // Confirm a real projection executes cleanly after StepScratch restore.
  const auto wBuf = sharedBuffer(backend, uint64_t{64u} * 64u * 2u);
  std::fill_n(bits(wBuf), 64u * 64u, roundBfloat16(0.0f));
  for (uint32_t i = 0; i < 64u; ++i) bits(wBuf)[i * 64u + i] = roundBfloat16(1.0f);
  std::fill_n(bits(ht.input), 64u * 64u, roundBfloat16(0.0f));
  for (uint32_t i = 0; i < 64u; ++i) bits(ht.input)[i] = roundBfloat16(float(i + 1));
  CommandGraph g;
  ht.project(g, splash::ops::TextMatrix{wBuf, 64u, 64u}, ht.input, ht.update, 1u);
  static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
  for (uint32_t i = 0; i < 64u; ++i)
    require(bits(ht.update)[i] == roundBfloat16(float(i + 1)), "HybridText projection failed after StepScratch restore");

  // Outlier activations past ~700 must stay finite (256.0f) under clamped_square
  // rather than returning NaN from fast-math tanh overflow.
  constexpr float outliers[8] = {-1000.0f, 0.0f, 8.0f, 700.0f, 750.0f, 1000.0f, 10000.0f, 65000.0f};
  std::fill_n(bits(ht.input), 64u * 64u, roundBfloat16(0.0f));
  for (uint32_t i = 0; i < 64u; ++i) bits(ht.input)[i] = roundBfloat16(outliers[i % 8u]);
  CommandGraph gRelu;
  ht.project(gRelu, splash::ops::TextMatrix{wBuf, 64u, 64u}, ht.input, ht.update, 1u, false,
             splash::ops::TextEpilogue::Relu2);
  static_cast<void>(backend.submitCommandAsync(gRelu.dispatches()).wait());
  for (uint32_t i = 0; i < 64u; ++i) {
    const float got = widenBfloat16(bits(ht.update)[i]);
    const float x = widenBfloat16(roundBfloat16(outliers[i % 8u]));
    const float v = 16.0f * std::tanh(std::max(0.0f, x) / 16.0f);
    const float expected = widenBfloat16(roundBfloat16(v * v));
    require(std::isfinite(got) && std::abs(got - expected) <= 1.0f,
            "clamped_square returned non-finite or wrong value on large activation outlier");
  }

  // DFlash2 context prefill warmup must cover every Linear pipeline selected for
  // any row count 1..2048 across Apple9 (M4), Apple10 (M5), and Apple11 (M6),
  // including register-tile l4 (e.g. 29 uncached tail tokens -> gguf_decode_sg_af4g64_l4).
  {
    const auto dummy = sharedBuffer(backend, 96ULL << 20);
    const splash::ops::LinearScratch scratch{dummy, dummy, dummy, dummy};
    auto af4Projection = [&](uint32_t outSize, uint32_t inSize) {
      return splash::ops::Projection(
          outSize, inSize,
          splash::ops::BlockWeights{
              {splash::ops::QuantizedSegment::planes(GGUF_FMT_AF4G64, outSize, inSize, dummy, {}, dummy)}});
    };
    const std::array<splash::ops::Projection, 3> projections{
        af4Projection(4096u, 20480u), af4Projection(2048u, 4096u), af4Projection(1024u, 4096u)};
    auto dispatchKey = [](const ComputeDispatch &d) {
      std::string key = d.pipelineName;
      for (const uint32_t c : d.constants) key += " " + std::to_string(c);
      return key;
    };
    for (const auto &[family, cores] : std::array<std::pair<uint32_t, uint32_t>, 5>{
             {{9u, 10u}, {9u, 40u}, {10u, 16u}, {10u, 32u}, {11u, 12u}}}) {
      splash::DeviceCapabilities dev;
      dev.appleGpuFamily = family;
      dev.gpuCoreCount = cores;
      dev.memoryBytesPerSecond = splash::DeviceCapabilities::classMemoryBytesPerSecond(dev.gpuClass(), cores);
      const splash::ops::ExecutionPlans plans(dev, splash::ops::Int8Activations::Off);
      const uint32_t maxRows = splash::model::ExecutionLimits::draftContextTokens;
      std::set<std::string> warmed;
      for (const uint32_t rows : NemoChonk::dflashPrefillWarmupRows(dev, maxRows)) {
        CommandGraph g;
        g.prepareAlternates();
        for (const auto &p : projections) plans.draftLinear().addProjection(g, dummy, p, dummy, rows, scratch);
        for (const auto &d : g.dispatches()) warmed.insert(dispatchKey(d));
      }
      if (family == 9u && cores == 10u)
        require(warmed.contains("gguf_decode_sg_af4g64_l4 0 0 0 0 0"),
                "Apple9 M4 DFlash2 warmup missed gguf_decode_sg_af4g64_l4");
      for (uint32_t rows = 1u; rows <= maxRows; ++rows) {
        CommandGraph g;
        for (const auto &p : projections) plans.draftLinear().addProjection(g, dummy, p, dummy, rows, scratch);
        for (const auto &d : g.dispatches()) {
          const std::string key = dispatchKey(d);
          if (!warmed.contains(key))
            throw std::runtime_error("DFlash2 prefill warmup missed pipeline '" + key + "' at rows=" +
                                     std::to_string(rows) + " on Apple" + std::to_string(family) + " (" +
                                     std::to_string(cores) + " cores)");
        }
      }
    }
    const splash::ops::ExecutionPlans hostPlans(backend.capabilities(), splash::ops::Int8Activations::Off);
    CommandGraph hostWarm;
    hostWarm.prepareAlternates();
    for (const uint32_t rows : NemoChonk::dflashPrefillWarmupRows(backend.capabilities(), 2048u))
      for (const auto &p : projections) hostPlans.draftLinear().addProjection(hostWarm, dummy, p, dummy, rows, scratch);
    backend.preparePipelines(hostWarm.dispatches());
  }

  // DFlashDraftRing base buffer and DFlashContextWindow buffer must release
  // and restore cleanly through StepScratch while keeping ring layer views valid.
  {
    auto tracker = std::make_shared<splash::model::StateAllocationTracker>();
    const splash::model::DraftStateLayout layout{2u, 4u, 64u, 256u};
    const uint64_t beforeDraft = backend.memoryStats().allocatedBytes;
    splash::model::DFlashDraftRing ring(backend, tracker, layout, "test dflash ring");
    splash::model::StateAllocation window(backend, tracker, layout.windowBytes(), "test dflash window");
    const uint64_t withDraft = backend.memoryStats().allocatedBytes;
    require(withDraft > beforeDraft &&
                ring.base().allocatedBytes() + window.buffer().allocatedBytes() == withDraft - beforeDraft,
            "DFlashDraftRing/DFlashContextWindow base buffers missed an allocation");
    std::memset(ring.layers()[0].keys.contents(), 0x5A, ring.layers()[0].keys.sizeBytes());
    std::memset(window.buffer().contents(), 0xA5, window.buffer().sizeBytes());

    splash::model::StepScratch draftScratch(
        backend, {ring.base(), window.buffer()}, [&] {
          std::memset(ring.base().contents(), 0, ring.base().sizeBytes());
          std::memset(window.buffer().contents(), 0, window.buffer().sizeBytes());
        });
    draftScratch.release();
    require(draftScratch.released() && backend.memoryStats().allocatedBytes == beforeDraft &&
                ring.base().contents() == nullptr && ring.layers()[0].keys.contents() == nullptr &&
                window.buffer().contents() == nullptr,
            "StepScratch release did not free DFlash ring and context window");
    require(draftScratch.restore(splash::metal::admittedWithin), "DFlash StepScratch restore failed");
    require(!draftScratch.released() && backend.memoryStats().allocatedBytes == withDraft &&
                ring.layers()[0].keys.contents() != nullptr && ring.layers()[1].values.contents() != nullptr &&
                window.buffer().contents() != nullptr,
            "DFlash StepScratch restore did not recover ring views or context window");
    const auto *ringBytes = static_cast<const uint8_t *>(ring.layers()[0].keys.contents());
    const auto *winBytes = static_cast<const uint8_t *>(window.buffer().contents());
    require(ringBytes[0] == 0 && winBytes[0] == 0, "DFlash StepScratch restore did not re-zero buffers");
  }

  // Single-extent KvPool + Cache idle drain/restore lifecycle (matches ResidentKvMemory
  // in serveResident): drains wanted chains, branching KV blocks, CPU/Metal cached
  // states, and extent 0 to 0 Metal bytes; survives refused restore; restores cleanly.
  {
    class MetalSingleExtentStorage final : public splash::kv::ExtentStorage {
    public:
      MetalSingleExtentStorage(MetalBackend &b, uint32_t pages)
          : backend_(b), pages_(pages), admit_(splash::metal::admittedWithin) {
        const uint64_t positions = uint64_t{pages_} * splash::kv::kPageTokens;
        buffers_ = {
            sharedBuffer(backend_, positions * 128u), sharedBuffer(backend_, positions * 4u),
            sharedBuffer(backend_, positions * 128u), sharedBuffer(backend_, positions * 4u),
            sharedBuffer(backend_, positions * 64u),  sharedBuffer(backend_, positions),
        };
        uint64_t total = 0;
        for (const MetalBuffer &buf : buffers_) total += buf.allocatedBytes();
        bytesPerPage_ = total / pages_;
      }

      uint32_t pageCount() const noexcept override { return pages_; }
      uint64_t bytesPerPage(splash::kv::PageForm form) const noexcept override {
        return form == splash::kv::PageForm::Full ? bytesPerPage_ : 0;
      }
      uint32_t extentPages() const noexcept override { return pages_; }

      AllocationResult allocateExtent(uint32_t extent, splash::kv::PageForm form) override {
        if (extent || allocated_ || form != splash::kv::PageForm::Full)
          throw std::logic_error("invalid single extent");
        if (released_) {
          try {
            backend_.restoreMemory(buffers_, admit_, "test KV history");
          } catch (const MetalAllocationError &e) {
            return e.failure();
          }
          released_ = false;
        }
        allocated_ = true;
        return {};
      }

      void releaseExtent(uint32_t extent) override {
        if (extent || !allocated_) throw std::logic_error("invalid single extent release");
        for (const MetalBuffer &buf : buffers_) backend_.releaseMemory(buf);
        released_ = true;
        allocated_ = false;
      }

      void copyPages(std::span<const splash::kv::PageCopy>) override {
        if (released_) throw std::logic_error("copyPages on released KV history");
      }
      void clearPages(std::span<const uint32_t>) override {
        if (released_) throw std::logic_error("clearPages on released KV history");
      }

      [[nodiscard]] bool released() const noexcept { return released_; }
      void setAdmission(AllocationAdmission admit) { admit_ = std::move(admit); }

    private:
      MetalBackend &backend_;
      uint32_t pages_;
      uint64_t bytesPerPage_ = 0;
      bool allocated_ = false;
      bool released_ = false;
      AllocationAdmission admit_;
      std::vector<MetalBuffer> buffers_;
    };

    struct TestCachedState final : splash::CompositeState {
      uint64_t byteSize = 0;
      MetalBuffer gpuBuf;
      explicit TestCachedState(uint64_t size) : byteSize(size) {}
      explicit TestCachedState(MetalBuffer buf) : byteSize(buf.allocatedBytes()), gpuBuf(std::move(buf)) {}
      [[nodiscard]] uint64_t bytes() const noexcept override { return byteSize; }
    };

    const uint64_t beforeKv = backend.memoryStats().allocatedBytes;
    MetalSingleExtentStorage storage(backend, 16u);
    const uint64_t withKv = backend.memoryStats().allocatedBytes;
    require(withKv > beforeKv, "MetalSingleExtentStorage allocated no Metal buffers");
    splash::engine::KvPool pool(storage, storage.pageCount());
    splash::engine::Cache cache(pool, nullptr, {});

    auto drainKv = [&] {
      cache.setWantedChains({});
      const uint64_t targetBytes = pool.allocatedBytes();
      if (!targetBytes) return;
      splash::engine::VictimQuery query;
      query.need.bytes = targetBytes;
      query.lackingBytes = targetBytes;
      query.rights.units = true;
      query.rights.inUse = true;
      query.rights.certainReuse = splash::engine::TakeRights::CertainReuse::All;
      query.rights.reserves = splash::engine::TakeRights::Reserves::NextExtent;
      while (const auto victim = cache.peek(query, nullptr)) {
        if (!cache.take(query, *victim).gave()) break;
      }
      static_cast<void>(cache.releaseEmptyExtents(false));
    };

    // 1. Draining an already-empty single extent frees extent 0 immediately.
    drainKv();
    require(pool.allocatedExtents(splash::kv::PageForm::Full) == 0 && pool.allocatedBytes() == 0 &&
                storage.released() && backend.memoryStats().allocatedBytes == beforeKv,
            "empty single-extent idle drain did not release Metal KV buffers");
    drainKv();
    require(storage.released() && backend.memoryStats().allocatedBytes == beforeKv,
            "second empty single-extent drain was not idempotent");
    require(bool(pool.fillRunway(splash::kv::PageForm::Full)) &&
                pool.allocatedExtents(splash::kv::PageForm::Full) == 1 && !storage.released() &&
                backend.memoryStats().allocatedBytes == withKv,
            "single-extent fillRunway restore after empty drain failed");

    // 2. Populate branching prefix blocks, checkpoint + ordinary CPU/Metal states, and wanted chains.
    std::vector<uint32_t> promptA(65u), promptB(65u);
    for (uint32_t i = 0; i < 65u; ++i) {
      promptA[i] = 100u + i;
      promptB[i] = i < 32u ? (100u + i) : (500u + i);
    }
    cache.beginRequest(1);
    require(cache.ensureTokens(1, 65u).granted(), "cache ensureTokens req 1 failed");
    static_cast<void>(cache.publishCommittedBlocks(1, promptA, 64u, {}));
    const uint64_t a32 = cache.blockAt(1, 32u);
    const uint64_t a64 = cache.blockAt(1, 64u);
    cache.publishCompositeState(a32, std::make_shared<TestCachedState>(4096u), true);
    cache.publishCompositeState(a64, std::make_shared<TestCachedState>(sharedBuffer(backend, 65536u)), false);
    const auto chainA = cache.chainBlocks(a64);
    cache.setWantedChains({chainA});
    cache.endRequest(1);

    cache.beginRequest(2);
    require(cache.ensureTokens(2, 65u).granted(), "cache ensureTokens req 2 failed");
    static_cast<void>(cache.publishCommittedBlocks(2, promptB, 64u, {}));
    cache.publishCompositeState(cache.blockAt(2, 64u), std::make_shared<TestCachedState>(4096u), false);
    cache.endRequest(2);

    require(cache.snapshot().pool.pagesPrefix == 3u && cache.snapshot().stateCache.entries == 3u &&
                backend.memoryStats().allocatedBytes > withKv && cache.lookup(promptA, {}).kvBoundary == 64u,
            "single-extent cache setup did not retain prefix blocks and states");

    // Drain everything: wanted chains, branching KV blocks, CPU + Metal states, and extent 0.
    drainKv();
    require(pool.allocatedExtents(splash::kv::PageForm::Full) == 0 && pool.allocatedBytes() == 0 &&
                cache.snapshot().pool.pagesPrefix == 0 && cache.snapshot().stateCache.entries == 0 &&
                storage.released() && backend.memoryStats().allocatedBytes == beforeKv,
            "single-extent idle drain leaked KV blocks, cached states, or Metal memory");

    // 3. Refused restore leaves extent released and 0 bytes leaked; subsequent admitted restore succeeds.
    storage.setAdmission([](uint64_t, const std::function<void()> &) -> AllocationResult {
      return AllocationFailure::EngineBudget;
    });
    const AllocationResult refused = pool.fillRunway(splash::kv::PageForm::Full);
    require(!refused && refused.failure == AllocationFailure::EngineBudget &&
                pool.allocatedExtents(splash::kv::PageForm::Full) == 0 && storage.released() &&
                backend.memoryStats().allocatedBytes == beforeKv,
            "refused single-extent KV restore leaked memory or marked extent allocated");

    storage.setAdmission(splash::metal::admittedWithin);
    require(bool(pool.fillRunway(splash::kv::PageForm::Full)) &&
                pool.allocatedExtents(splash::kv::PageForm::Full) == 1 && !storage.released() &&
                backend.memoryStats().allocatedBytes == withKv,
            "admitted single-extent KV restore failed after refusal");
    require(cache.lookup(promptA, {}).kvBoundary == 0 && cache.lookup(promptB, {}).kvBoundary == 0,
            "stale prefix cache entry survived single-extent KV drain");

    // Confirm a new request runs cleanly on the restored extent.
    cache.beginRequest(3);
    require(cache.ensureTokens(3, 65u).granted(), "post-restore ensureTokens failed");
    static_cast<void>(cache.publishCommittedBlocks(3, promptA, 64u, {}));
    cache.endRequest(3);
    require(cache.lookup(promptA, {}).kvBoundary == 64u, "post-restore prefix caching failed");
  }
}

// Admission only stages a prompt's images. Each encodes in a command of its
// own ahead of the prefill that reaches it, so the engine loop keeps running.
void verifyStagedImages(MetalBackend &backend, const std::filesystem::path &directory) {
  using splash::model::ResidentDecoder;
  if (!std::filesystem::exists(directory.parent_path() / "vision")) return;
  const auto floor = ResidentDecoder::minimumExpertMemoryBytes();
  ResidentDecoder decoder(backend, directory, 256, 64, 1, true, {floor, floor});
  // Two images of 2x2 merged tokens, a separator after each row.
  const uint32_t prompt[] = {1, 3, 10, 10, 12, 10, 10, 13, 2048, 10, 10, 12, 10, 10, 13, 4};
  constexpr uint32_t split = 9, end = std::size(prompt);
  std::array<splash::ImageSpan, 2> images{};
  for (size_t i = 0; i < images.size(); ++i)
    images[i] = {.offset = i ? split : 2u, .tokens = 4, .gridHeight = 4, .gridWidth = 4, .rowSeparators = true};
  const uint64_t imageBytes = images[0].pixelBytes(ResidentDecoder::imagePatchPixels);
  const uint32_t pages[] = {0}, scored[] = {1024, 2048};

  const auto score = [&](uint8_t fill, uint32_t firstCommand) {
    std::vector<uint8_t> pixels(2 * imageBytes, 0);
    std::fill(pixels.begin() + static_cast<std::ptrdiff_t>(imageBytes), pixels.end(), fill);
    splash::ModelRequest request{};
    request.id = 7;
    request.prompt = prompt;
    request.images = images;
    request.imagePixels = pixels;
    request.scoreTokens = scored;
    const uint64_t before = decoder.telemetry().imageEncodes;
    const auto encoded = [&] { return decoder.telemetry().imageEncodes - before; };
    require(decoder.begin(request).granted(), "image lane not admitted");
    require(encoded() == 0, "admission encoded an image");

    splash::BatchPlan plan{};
    plan.kind = splash::WorkKind::Prefill;
    std::vector<float> logits;
    for (uint32_t from = 0; from < end;) {
      const uint32_t to = from ? end : firstCommand;
      splash::ModelBatchItem item{};
      item.requestId = request.id;
      item.logicalPosition = from;
      item.tokenCount = to - from;
      item.pageTable = pages;
      item.inputTokens = std::span(prompt).subspan(from, to - from);
      const auto ticket = decoder.submit(plan, {&item, 1}, {});
      while (!ticket->ready()) {
        ticket->advance();
        std::this_thread::yield();
      }
      logits = ticket->wait()[0].scoreLogits;
      require(ticket->sample().imageEncodeMilliseconds > 0, "image encode time was charged to the prompt's rows");
      require(encoded() == (to > split ? 2u : 1u), "a prefill encoded other images than those it reaches");
      from = to;
    }
    decoder.end(request.id);
    require(logits.size() == std::size(scored) && std::isfinite(logits[0]), "missing image score");
    return logits;
  };
  const auto whole = score(0, end);
  require(score(0, end) == whole, "staged images are not deterministic");
  static_cast<void>(score(0, split));
  require(score(63, end) != whole, "an image's pixels did not reach the prompt");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2 || argc > 5 || (argc == 4 && std::string_view(argv[3]) != "streamed") ||
        (argc == 5 && std::string_view(argv[3]) != "dflash"))
      throw std::invalid_argument("usage: hybrid-text METALLIB [NANO_DIRECTORY [streamed | dflash DRAFT_DIR]]");
    MetalBackend backend(argv[1]);
    // Delta, sparse attention and the two expert projections share
    // scratch. Even a full-length score tile should fit the same arena.
    {
      const auto before = backend.memoryStats().allocatedBytes;
      splash::ops::HybridText wide(backend, 8192, splash::model::NemoChonk::maximumContext);
      const auto used = backend.memoryStats().allocatedBytes - before;
      require(used <= (1536ULL << 20), "wide Nano scratch no longer fits 1.5 GiB");
      std::cout << "wide workspace " << (used >> 20) << " MiB\n";
    }
    nanoMlxDense();
    affineExperts(backend, true);
    affineExperts(backend, false);
    for (bool int8 : {false, true}) {
      if (int8 && backend.capabilities().gpuClass() < splash::GpuClass::Apple10) continue;
      pagedAttention(backend, int8);
      q8Prefill(backend, int8);
      attentionSplitBoundaryParity(backend, int8);
    }
    groupedExperts(backend);
    q8VerifyHead(backend);
    ffnPrefill(backend);
    if (backend.capabilities().gpuClass() >= splash::GpuClass::Apple10) int8ExpertPrefill(backend);
    q8RowParity(backend);
    q8AddReplay(backend);
    projectionsAndArgmax(backend);
    multiRequestKernels(backend);
    proxyDraftHeadAndFusedRoutes(backend);
    sizingAndStepScratch(backend);
    if (argc == 5) {
      verifyExternalDFlash(backend, argv[2], argv[4]);
    } else if (argc >= 3) {
      if (argc == 3 && backend.capabilities().gpuClass() >= splash::GpuClass::Apple10)
        verifyInt8Prefill(backend, argv[2]);
      verifyMixedBatch(backend, argv[2], argc == 4 ? splash::model::NemoChonk::minimumExpertMemoryBytes() : 0);
      verifyThinkingBudget(backend, argv[2]);
      verifyStagedImages(backend, argv[2]);
    }
    // The final source-change test intentionally fails a host step, which
    // marks that backend unhealthy. Keep it separate from other commands.
    MetalBackend streamedBackend(argv[1]);
    streamedExperts(streamedBackend);
    std::cout << "paged attention, grouped experts, projections, multi-request, and streamed experts passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
