#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "ops/SparseSelect.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::ops::SparseSelect;
using namespace splash::test;

void checkPositions(const float *scores, const uint32_t *indices, uint32_t length, uint32_t count, uint32_t row) {
  std::vector<uint32_t> expected(length);
  std::iota(expected.begin(), expected.end(), 0u);
  std::partial_sort(expected.begin(), expected.begin() + count, expected.end(), [&](uint32_t a, uint32_t b) {
    return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
  });
  expected.resize(count);
  std::sort(expected.begin(), expected.end());
  for (uint32_t i = 0; i < count; ++i) {
    if (expected[i] != indices[i])
      throw std::runtime_error("row " + std::to_string(row) + " at position " + std::to_string(length - 1) +
                               " selected key " + std::to_string(indices[i]) + " at index " + std::to_string(i) +
                               ", expected " + std::to_string(expected[i]));
  }
}

void checkRows(MetalBackend &backend, uint32_t first, uint32_t rows, uint32_t count, bool tied, bool sharded = false) {
  const uint32_t stride = first + rows + 3;
  const auto scores = sharedBuffer(backend, uint64_t{rows} * stride * sizeof(float));
  const auto selected = sharedBuffer(backend, uint64_t{rows} * count * sizeof(uint32_t));
  const auto scratch = sharded ? sharedBuffer(backend, SparseSelect::scratchBytes(rows, count))
                               : splash::metal::MetalBuffer{};
  auto *values = static_cast<float *>(scores.contents());
  const auto *indices = static_cast<const uint32_t *>(selected.contents());
  std::mt19937 rng(481);
  for (uint32_t row = 0; row < rows; ++row) {
    auto *s = values + row * stride;
    const uint32_t end = first + row + 1;
    for (uint32_t i = 0; i < end; ++i)
      s[i] = tied ? (i % 2 ? 0.0F : -0.0F) : float(int(rng() % 8191) - 7000);
    if (!tied) {
      s[0] = 9000.0F;
      s[end - 1] = 8000.0F;
    }
    std::fill(s + end, s + stride, 10000.0F);
  }

  CommandGraph graph;
  SparseSelect::add(graph, scores, selected, rows, {first, stride, count, 1, 0}, scratch);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  for (uint32_t row = 0; row < rows; ++row)
    checkPositions(values + row * stride, indices + row * count, first + row + 1, count, row);
}

void checkCutoffs(MetalBackend &backend, uint32_t count) {
  constexpr uint32_t rows = 4, stride = 1048576;
  const SparseBatchSelectParams p{stride, count, 1, 0, {stride, 32771, 49155, 16387}, {3, 0, 2, 1}};
  const auto scores = sharedBuffer(backend, rows * stride * sizeof(float));
  const auto selected = sharedBuffer(backend, rows * count * sizeof(uint32_t));
  const auto scratch = sharedBuffer(backend, SparseSelect::scratchBytes(rows, count));
  auto *values = static_cast<float *>(scores.contents());
  for (uint32_t row = 0; row < rows; ++row) {
    auto *s = values + row * stride;
    for (uint32_t i = 0; i < p.lengths[row]; ++i) {
      const float zero = i & 1 ? -0.0F : 0.0F;
      const float tiny = std::bit_cast<float>(1u + i % 511u);
      // Both sides of the zero/subnormal boundary, an oversized negative
      // bin split only by the low ten bits, and ties late in the final word.
      if (row == 0) s[i] = i % 1201 ? zero : tiny;
      if (row == 1) s[i] = i % 9 ? zero : tiny;
      if (row == 2) s[i] = std::bit_cast<float>(0xbf800000u + (i % 249 ? 525u : 11u));
      if (row == 3) s[i] = i < p.lengths[row] - 2049 ? -1.0F : zero;
    }
  }
  CommandGraph graph;
  SparseSelect::addBatch(graph, scores, selected, rows, p, scratch);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *indices = static_cast<const uint32_t *>(selected.contents());
  for (uint32_t row = 0; row < rows; ++row)
    checkPositions(values + row * stride, indices + p.dst_rows[row] * count, p.lengths[row], count, row);
}

void bounds(MetalBackend &backend) {
  const std::array extents{BufferExtent{0, (12 + 9) * sizeof(float), sizeof(float), "sparse scores"},
                           BufferExtent{1, 2 * 4 * sizeof(uint32_t), sizeof(uint32_t), "sparse positions"}};
  requireExtents(backend, extents, [](CommandGraph &graph, const auto &buffers) {
    SparseSelect::add(graph, buffers[0], buffers[1], 2, {7, 12, 4, 1, 0});
  });
  for (const auto p : {SparseSelectParams{7, 8, 4, 1, 0}, {7, 12, 9, 1, 0}, {7, 12, 0, 1, 0},
                       {UINT32_MAX, UINT32_MAX, 1, 1, 0}}) {
    CommandGraph refused;
    rejects([&] { SparseSelect::add(refused, {}, {}, 2, p); }, "invalid sparse selection range",
            "invalid selection encoded");
    require(refused.empty(), "invalid selection left a dispatch");
  }
}

uint16_t encodeBf16(float v) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  return static_cast<uint16_t>(bits >> 16);
}

enum class LitePattern {
  Random,
  NegativeWeightsAndSignedZeros,
  AllEqualTies,
  ClusteredPeaks,
};

// Verify 100.000% bit-identical Top-K output of fused LiteTopK vs baseline
// score_i8_64 + SparseSelect::add on identical quantized INT8 inputs.
void checkLiteTopK(MetalBackend &backend, uint32_t first, uint32_t rows, uint32_t topK, uint32_t fallbackCap,
                   uint32_t slotBias, bool permutePages, LitePattern pattern, uint32_t seed,
                   bool expectFallback = false) {
  const uint32_t stride = first + rows;
  constexpr uint32_t kPage = SPLASH_TARGET_KV_BLOCK_TOKENS;
  const uint32_t numPages = (stride + slotBias + kPage - 1u) / kPage;
  const uint32_t numSlots = numPages * kPage;
  constexpr uint32_t kQRowBytes = SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH;

  const auto qCodes = sharedBuffer(backend, uint64_t{rows} * kQRowBytes);
  const auto qScales = sharedBuffer(backend, uint64_t{rows} * SPARSE_INDEX_HEADS * sizeof(float));
  const auto weights = sharedBuffer(backend, uint64_t{rows} * SPARSE_INDEX_HEADS * sizeof(uint16_t));
  const auto keys = sharedBuffer(backend, uint64_t{numSlots} * SPARSE_INDEX_WIDTH);
  const auto keyScales = sharedBuffer(backend, uint64_t{numSlots} * sizeof(__fp16));
  const auto pages = sharedBuffer(backend, uint64_t{numPages} * sizeof(uint32_t));
  const auto litePos = sharedBuffer(backend, uint64_t{rows} * topK * sizeof(uint32_t));
  const auto refPos = sharedBuffer(backend, uint64_t{rows} * topK * sizeof(uint32_t));
  const auto fallbackScores = sharedBuffer(backend, uint64_t{fallbackCap} * stride * sizeof(float));
  const auto liteScratch = sharedBuffer(backend, SparseSelect::liteScratchBytes(rows, fallbackCap, topK));

  std::mt19937 rng(seed);
  auto *pagePtr = static_cast<uint32_t *>(pages.contents());
  std::iota(pagePtr, pagePtr + numPages, 0u);
  if (permutePages && numPages > 1u) std::shuffle(pagePtr, pagePtr + numPages, rng);

  auto *qPtr = static_cast<int8_t *>(qCodes.contents());
  auto *qsPtr = static_cast<float *>(qScales.contents());
  auto *wPtr = static_cast<uint16_t *>(weights.contents());
  auto *kPtr = static_cast<int8_t *>(keys.contents());
  auto *ksPtr = static_cast<__fp16 *>(keyScales.contents());

  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t h = 0; h < SPARSE_INDEX_HEADS; ++h) {
      const uint32_t qh = r * SPARSE_INDEX_HEADS + h;
      qsPtr[qh] = 0.25f + float(rng() % 17u) * 0.0625f;
      if (pattern == LitePattern::NegativeWeightsAndSignedZeros) {
        const float wv = (h & 1u) ? -1.5f : ((h == 2u) ? -0.5f : 0.75f);
        wPtr[qh] = encodeBf16(wv);
      } else if (pattern == LitePattern::AllEqualTies) {
        wPtr[qh] = encodeBf16((h & 1u) ? -1.0f : 1.0f);
      } else {
        const float wv = (int(rng() % 9u) - 3) * 0.5f;
        wPtr[qh] = encodeBf16(wv == 0.0f ? 0.5f : wv);
      }
      for (uint32_t c = 0; c < SPARSE_INDEX_WIDTH; ++c) {
        if (pattern == LitePattern::AllEqualTies) {
          qPtr[uint64_t{qh} * SPARSE_INDEX_WIDTH + c] = static_cast<int8_t>((c & 1u) ? 4 : -4);
        } else if (pattern == LitePattern::ClusteredPeaks) {
          qPtr[uint64_t{qh} * SPARSE_INDEX_WIDTH + c] = static_cast<int8_t>(c == 0u ? 127 : 0);
        } else {
          qPtr[uint64_t{qh} * SPARSE_INDEX_WIDTH + c] = static_cast<int8_t>(int(rng() % 255u) - 127);
        }
      }
    }
  }

  for (uint32_t pos = 0; pos < stride; ++pos) {
    const uint32_t logical = pos + slotBias;
    const uint32_t slot = pagePtr[logical / kPage] * kPage + (logical % kPage);
    int8_t *dst = kPtr + uint64_t{slot} * SPARSE_INDEX_WIDTH;
    if (pattern == LitePattern::AllEqualTies) {
      // Alternate +0.0f and -0.0f key scales so every score ties at signed zero.
      ksPtr[slot] = static_cast<__fp16>((pos & 1u) ? -0.0f : 0.0f);
      std::fill(dst, dst + SPARSE_INDEX_WIDTH, int8_t{1});
    } else if (pattern == LitePattern::ClusteredPeaks) {
      // Concentrate high scores into a narrow early cluster to stress stratification.
      ksPtr[slot] = static_cast<__fp16>(pos < topK ? 4.0f : 0.25f);
      std::fill(dst, dst + SPARSE_INDEX_WIDTH, int8_t{0});
      dst[0] = static_cast<int8_t>(pos < topK ? 120 : int(rng() % 30u));
    } else if (pattern == LitePattern::NegativeWeightsAndSignedZeros) {
      if (pos % 13u == 0u) {
        ksPtr[slot] = static_cast<__fp16>((pos & 1u) ? -0.0f : 0.0f);
      } else {
        ksPtr[slot] = static_cast<__fp16>(0.125f + float(rng() % 15u) * 0.125f);
      }
      for (uint32_t c = 0; c < SPARSE_INDEX_WIDTH; ++c) dst[c] = static_cast<int8_t>(int(rng() % 255u) - 127);
    } else {
      ksPtr[slot] = static_cast<__fp16>(0.125f + float(rng() % 31u) * 0.0625f);
      for (uint32_t c = 0; c < SPARSE_INDEX_WIDTH; ++c) dst[c] = static_cast<int8_t>(int(rng() % 255u) - 127);
    }
  }

  // Run fused LiteTopK.
  {
    CommandGraph graph;
    SparseSelect::addLiteTopK(backend, graph, qCodes, keys, keyScales, weights, qScales, pages, fallbackScores,
                              litePos, liteScratch, {first, rows, stride, topK, slotBias, fallbackCap});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }

  const auto fbCount = static_cast<const splash::ops::SparseLiteMetadata *>(liteScratch.contents())->fallbackCount;
  if (expectFallback) require(fbCount > 0u, "expected LiteTopK fallback to trigger on overflow/tie case");

  // Run baseline score_i8_64 + SparseSelect::add in 64-row chunks (exact reference).
  {
    constexpr uint32_t kRefChunk = 64u;
    const auto refScores = sharedBuffer(backend, uint64_t{std::min(rows, kRefChunk)} * stride * sizeof(float));
    const auto refScratch = sharedBuffer(backend, SparseSelect::scratchBytes(std::min(rows, kRefChunk), topK));
    CommandGraph graph;
    for (uint32_t r0 = 0; r0 < rows;) {
      uint32_t chunk = std::min(kRefChunk, rows - r0);
      // score_i8_64 requires >= 16 rows; keep last chunk >= 16 when rows >= 16.
      if (rows - r0 > kRefChunk && rows - (r0 + chunk) < 16u) chunk = rows - r0 - 16u;
      const uint32_t chunkStride = first + r0 + chunk;
      auto partQ = backend.view(qCodes, uint64_t{r0} * kQRowBytes, uint64_t{chunk} * kQRowBytes);
      auto partW = backend.view(weights, uint64_t{r0} * SPARSE_INDEX_HEADS * 2u, uint64_t{chunk} * SPARSE_INDEX_HEADS * 2u);
      auto partQS = backend.view(qScales, uint64_t{r0} * SPARSE_INDEX_HEADS * 4u, uint64_t{chunk} * SPARSE_INDEX_HEADS * 4u);
      auto partOut = backend.view(refPos, uint64_t{r0} * topK * 4u, uint64_t{chunk} * topK * 4u);
      graph.add("score_i8_64", {partQ, keys, keyScales, partW, refScores, pages},
                SparseRows{first + r0, chunk, chunkStride, 1u, slotBias},
                {(chunkStride + 63u) / 64u, (chunk + 15u) / 16u, 1u}, {128u, 1u, 1u});
      graph.alsoBind(partQS);
      SparseSelect::add(graph, refScores, partOut, chunk, {first + r0, chunkStride, topK, 1u, 0u}, refScratch);
      r0 += chunk;
    }
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }

  const auto *got = static_cast<const uint32_t *>(litePos.contents());
  const auto *exp = static_cast<const uint32_t *>(refPos.contents());
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t i = 0; i < topK; ++i) {
      const uint32_t g = got[uint64_t{r} * topK + i];
      const uint32_t e = exp[uint64_t{r} * topK + i];
      if (g != e)
        throw std::runtime_error("LiteTopK mismatch at first=" + std::to_string(first) + " rows=" +
                                 std::to_string(rows) + " row=" + std::to_string(r) + " idx=" + std::to_string(i) +
                                 " got=" + std::to_string(g) + " expected=" + std::to_string(e) +
                                 " fbCount=" + std::to_string(fbCount));
    }
  }
}

void liteBounds(MetalBackend &backend) {
  for (const auto p : {SparseLiteParams{16384u, 15u, 16400u, 2048u, 0u, 15u},
                       SparseLiteParams{16384u, 257u, 16641u, 2048u, 0u, 64u},
                       SparseLiteParams{16384u, 16u, 16399u, 2048u, 0u, 16u},
                       SparseLiteParams{2046u, 16u, 2062u, 2048u, 0u, 16u},
                       SparseLiteParams{16384u, 16u, 16400u, 0u, 0u, 16u},
                       SparseLiteParams{16384u, 16u, 16400u, 2048u, 0u, 0u}}) {
    CommandGraph refused;
    rejects([&] { SparseSelect::addLiteTopK(backend, refused, {}, {}, {}, {}, {}, {}, {}, {}, {}, p); },
            "invalid lite sparse selection range", "invalid lite selection encoded");
    require(refused.empty(), "invalid lite selection left a dispatch");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: sparse-select METALLIB");
    MetalBackend backend(argv[1]);
    bounds(backend);
    checkRows(backend, 0, 7, 1, false);
    checkRows(backend, 2047, 19, 2048, false);
    checkRows(backend, 8191, 3, 2048, true);
    checkRows(backend, 1048574, 2, 2048, false);
    checkRows(backend, 16384, 4, 2048, false, true);
    checkRows(backend, 16384, 3, 2048, true, true);
    checkRows(backend, 1048574, 2, 2048, false, true);
    checkRows(backend, 1048574, 2, 2048, true, true);
    checkRows(backend, 32766, 3, 997, false, true);
    for (uint32_t count : {1u, 997u, 2048u}) checkCutoffs(backend, count);
    liteBounds(backend);
    // 16K partial non-multiple-of-16 tile.
    checkLiteTopK(backend, 16384u, 19u, 2048u, 16u, 0u, false, LitePattern::Random, 101u);
    // Causal ramp straddling the 8192 sampling gate.
    checkLiteTopK(backend, 8180u, 48u, 2048u, 16u, 0u, true, LitePattern::Random, 202u);
    // 64K multi-subtile with permuted pages and slot_bias = 1.
    checkLiteTopK(backend, 65536u, 35u, 2048u, 16u, 1u, true, LitePattern::Random, 303u);
    // 64K negative weights and signed zeros (+0.0f / -0.0f ties).
    checkLiteTopK(backend, 65536u, 32u, 2048u, 16u, 0u, true, LitePattern::NegativeWeightsAndSignedZeros, 404u);
    // 64K clustered peaks stressing stratified sampling + potential underfill fallback.
    checkLiteTopK(backend, 65536u, 24u, 2048u, 16u, 0u, false, LitePattern::ClusteredPeaks, 505u);
    // 131K full 256-row 16x key-reuse batch (4 fallback waves).
    checkLiteTopK(backend, 131072u, 256u, 2048u, 64u, 0u, true, LitePattern::Random, 606u);
    // 16K all-equal ties triggering multi-wave overflow fallback (20 rows, 16-row fallback cap).
    checkLiteTopK(backend, 16384u, 20u, 2048u, 16u, 0u, true, LitePattern::AllEqualTies, 707u, true);
    // 1M-key all-equal ties triggering overflow fallback + bitmap exact selection.
    checkLiteTopK(backend, 1048560u, 16u, 2048u, 16u, 0u, false, LitePattern::AllEqualTies, 808u, true);
    std::cout << "sparse selection passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
