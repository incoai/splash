#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/DcBox.h"
#include "ops/DcBox.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace splash;
using splash::metal::BufferReach;
using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::require;

namespace {

uint16_t f32ToBf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float bf16ToF32(uint16_t b) {
  const uint32_t u = uint32_t{b} << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, 4);
  return x;
}

float nvfp4Dequant(uint8_t code, uint8_t scaleByte) {
  static constexpr std::array<float, 8> kMag{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const int exp = (scaleByte >> 3) & 0xF;
  const int man = scaleByte & 0x7;
  const float scale = exp == 0 ? std::ldexp(float(man), -9) : std::ldexp(1.0f + float(man) / 8.0f, exp - 7);
  const float mag = kMag[code & 7u] * scale;
  return (code & 8u) ? -mag : mag;
}

uint64_t align16k(uint64_t bytes) { return (bytes + 16383u) & ~uint64_t{16383u}; }

template <typename Box>
void verifyFormat(MetalBackend &backend, const char *name, kv::Format format, bool inBlocks, uint32_t kvHeads,
                  uint32_t queryGroup, uint32_t headDim, uint32_t pages, uint32_t rows) {
  const kv::Layout layout{.attentionLayers = 1,
                          .kvHeads = kvHeads,
                          .headDimension = headDim,
                          .format = format,
                          .valuesTokenMajor = inBlocks};
  require(layout.valid(), "DC-Box test layout is invalid");
  const uint32_t tokenData = layout.dataBytesPerTokenHead();
  const uint32_t tokenScale = layout.scaleBytesPerTokenHead();
  const uint32_t pageDataBytes = kvHeads * DC_BOX_PAGE_TOKENS * tokenData;
  const uint32_t pageScaleBytes = kvHeads * DC_BOX_PAGE_TOKENS * tokenScale;
  const uint64_t extentBytes = align16k(uint64_t{pages} * 2 * (pageDataBytes + pageScaleBytes));
  MetalBuffer extent = backend.allocateBuffer(extentBytes, BufferStorage::Shared, "dcbox-extent",
                                              BufferReach::Addressed);
  std::memset(extent.contents(), 0, extent.sizeBytes());
  const SplashKvLayer kvLayer = splash_kv_layer(pages, pageDataBytes, pageScaleBytes, 0);
  const uint64_t keyScaleOff = splash_kv_offset(pages, pageDataBytes, pageScaleBytes, 0, SPLASH_KV_KEY_SCALES, 0);
  auto *base = static_cast<uint8_t *>(extent.contents());

  std::mt19937 rng(100 + headDim + static_cast<uint32_t>(format));
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> refKeys(uint64_t{pages} * kvHeads * DC_BOX_PAGE_TOKENS * headDim);
  const auto keyAt = [&](uint32_t p, uint32_t h, uint32_t t, uint32_t d) -> float & {
    return refKeys[(((uint64_t{p} * kvHeads + h) * DC_BOX_PAGE_TOKENS + t) * headDim) + d];
  };

  for (uint32_t p = 0; p < pages; ++p) {
    const bool needle = (pages >= 256 && (p == 113 || p == 277 || p == 401));
    for (uint32_t h = 0; h < kvHeads; ++h) {
      for (uint32_t t = 0; t < DC_BOX_PAGE_TOKENS; ++t) {
        if (format == kv::Format::Int8) {
          const float scale = needle ? 0.05f : 0.02f;
          reinterpret_cast<float *>(base + keyScaleOff)[uint64_t{p} * kvHeads * DC_BOX_PAGE_TOKENS +
                                                        splash_kv_scale_element(h, t)] = scale;
          auto *dst = reinterpret_cast<int8_t *>(base) +
                      uint64_t{p} * kvHeads * DC_BOX_PAGE_TOKENS * headDim;
          for (uint32_t d = 0; d < headDim; ++d) {
            const int8_t q = needle ? int8_t{120} : static_cast<int8_t>(std::clamp(int(std::lrint(dist(rng) * 30.0f)), -120, 120));
            const uint64_t el = inBlocks ? splash_kv_block_element(h, t, d, headDim)
                                         : splash_kv_key_element(h, t, d, headDim);
            dst[el] = q;
            keyAt(p, h, t, d) = float(q) * scale;
          }
        } else if (format == kv::Format::BFloat16) {
          auto *dst = reinterpret_cast<uint16_t *>(base) +
                      uint64_t{p} * kvHeads * DC_BOX_PAGE_TOKENS * headDim;
          for (uint32_t d = 0; d < headDim; ++d) {
            const float val = needle ? 5.0f : dist(rng);
            const uint16_t b = f32ToBf16(val);
            dst[splash_kv_key_element(h, t, d, headDim)] = b;
            keyAt(p, h, t, d) = bf16ToF32(b);
          }
        } else if (format == kv::Format::Nvfp4) {
          auto *dst = base + uint64_t{p} * pageDataBytes + uint64_t{h} * DC_BOX_PAGE_TOKENS * tokenData;
          auto *sc = base + keyScaleOff + uint64_t{p} * pageScaleBytes +
                     uint64_t{h} * DC_BOX_PAGE_TOKENS * tokenScale;
          for (uint32_t blk = 0; blk < headDim / 16u; ++blk) {
            const uint8_t sByte = needle ? uint8_t{0x38u} : static_cast<uint8_t>(0x28u + (rng() % 8u)); // finite positive E4M3
            sc[uint64_t{t} * tokenScale + blk] = sByte;
            for (uint32_t b = 0; b < 8u; ++b) {
              const uint8_t c0 = needle ? uint8_t{7u} : static_cast<uint8_t>(rng() & 0xFu);
              const uint8_t c1 = needle ? uint8_t{7u} : static_cast<uint8_t>(rng() & 0xFu);
              dst[uint64_t{t} * tokenData + blk * 8u + b] = static_cast<uint8_t>(c0 | (c1 << 4));
              keyAt(p, h, t, blk * 16u + b * 2u) = nvfp4Dequant(c0, sByte);
              keyAt(p, h, t, blk * 16u + b * 2u + 1u) = nvfp4Dequant(c1, sByte);
            }
          }
        }
      }
    }
  }

  MetalBuffer table = backend.allocateBuffer(uint64_t{pages} * sizeof(SplashKvPage), BufferStorage::Shared,
                                             "dcbox-table");
  auto *entries = static_cast<SplashKvPage *>(table.contents());
  for (uint32_t p = 0; p < pages; ++p) entries[p] = extent.gpuAddress() | p;
  backend.setTableReach(table, std::span(&extent, 1));

  MetalBuffer boxes = backend.allocateBuffer(uint64_t{pages} * kvHeads * ops::DcBox::boxBytes(headDim),
                                             BufferStorage::Shared, "dcbox-bounds");
  const uint32_t totalQ = kvHeads * queryGroup;
  MetalBuffer queries = backend.allocateBuffer(uint64_t{rows} * totalQ * headDim * sizeof(uint16_t),
                                               BufferStorage::Shared, "dcbox-queries");
  std::vector<float> refQ(uint64_t{rows} * totalQ * headDim);
  auto *qDst = static_cast<uint16_t *>(queries.contents());
  for (size_t i = 0; i < refQ.size(); ++i) {
    const float v = pages >= 256 ? 0.5f : dist(rng);
    qDst[i] = f32ToBf16(v);
    refQ[i] = bf16ToF32(qDst[i]);
  }
  const uint32_t scoreStride = pages;
  const uint32_t maskWords = (pages + 3u) / 4u + 1u;
  MetalBuffer ub = backend.allocateBuffer(uint64_t{rows} * scoreStride * sizeof(float), BufferStorage::Shared,
                                          "dcbox-ub");
  MetalBuffer mid = backend.allocateBuffer(uint64_t{rows} * scoreStride * sizeof(float), BufferStorage::Shared,
                                           "dcbox-mid");
  MetalBuffer mask = backend.allocateBuffer(uint64_t{rows} * maskWords * sizeof(uint32_t), BufferStorage::Shared,
                                            "dcbox-mask");

  CommandGraph graph;
  ops::DcBox::addBuild(graph, table, kvLayer, layout, boxes, 0, pages);
  ops::DcBox::addScore(graph, queries, boxes, ub, mid, kvHeads, queryGroup, headDim, rows, pages, scoreStride);
  ops::DcBox::addSelect(graph, ub, mid, mask, rows, pages, scoreStride, maskWords,
                        pages >= 256 ? 8u : pages, pages >= 256 ? 8u : pages);
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());

  // 1. Soundness check: lo[d] * scale <= k[t][d] <= hi[d] * scale.
  const auto *boxData = static_cast<const Box *>(boxes.contents());
  for (uint32_t p = 0; p < pages; ++p)
    for (uint32_t h = 0; h < kvHeads; ++h) {
      const Box &b = boxData[uint64_t{p} * kvHeads + h];
      for (uint32_t t = 0; t < DC_BOX_PAGE_TOKENS; ++t)
        for (uint32_t d = 0; d < headDim; ++d) {
          const float k = keyAt(p, h, t, d);
          const float lo = float(b.lo[d]) * b.scale;
          const float hi = float(b.hi[d]) * b.scale;
          require(lo <= k && k <= hi, std::string(name) + ": DC-Box bound violated");
        }
    }

  // 2. Exact upper bound check: ub(q, page) >= max_{t, h, g} dot(q, k).
  const auto *ubPtr = static_cast<const float *>(ub.contents());
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t p = 0; p < pages; ++p) {
      float maxDot = -std::numeric_limits<float>::infinity();
      for (uint32_t h = 0; h < kvHeads; ++h)
        for (uint32_t g = 0; g < queryGroup; ++g)
          for (uint32_t t = 0; t < DC_BOX_PAGE_TOKENS; ++t) {
            float dot = 0.0f;
            for (uint32_t d = 0; d < headDim; ++d)
              dot += refQ[(uint64_t{r} * totalQ + h * queryGroup + g) * headDim + d] * keyAt(p, h, t, d);
            maxDot = std::max(maxDot, dot);
          }
      const float bound = ubPtr[uint64_t{r} * scoreStride + p];
      require(bound + 1e-5f >= maxDot, std::string(name) + ": DC-Box UB below exact dot product");
    }

  // 3. Active pruning + sink/local + needle check + PagedAttention::addBlockLists integration.
  const auto *maskPtr = static_cast<const uint32_t *>(mask.contents());
  for (uint32_t r = 0; r < rows; ++r) {
    const auto pageSelected = [&](uint32_t p) {
      return ((maskPtr[uint64_t{r} * maskWords + p / 4u] >> ((p % 4u) * 8u)) & 0xFFu) == 0xFFu;
    };
    for (uint32_t s = 0; s < std::min<uint32_t>(DC_BOX_SINK_PAGES, pages); ++s)
      require(pageSelected(s), std::string(name) + ": sink page missing");
    for (uint32_t l = pages > DC_BOX_LOCAL_PAGES ? pages - DC_BOX_LOCAL_PAGES : 0u; l < pages; ++l)
      require(pageSelected(l), std::string(name) + ": local page missing");
    if (pages >= 256)
      for (const uint32_t nb : {113u, 277u, 401u})
        require(pageSelected(nb), std::string(name) + ": needle page pruned");
  }

  if (pages >= 256) {
    constexpr uint32_t kLaneLists = SPLASH_SPARSE_PARTS;
    const uint32_t stride = pages * DC_BOX_BLOCKS_PER_PAGE + 4u;
    MetalBuffer lists = backend.allocateBuffer(uint64_t{kLaneLists} * stride * sizeof(uint32_t), BufferStorage::Shared,
                                               "dcbox-lists");
    MetalBuffer counts = backend.allocateBuffer(uint64_t{kLaneLists} * sizeof(uint32_t), BufferStorage::Shared,
                                                "dcbox-counts");
    MetalBuffer laneRows = backend.allocateBuffer(sizeof(SplashLaneRows), BufferStorage::Shared, "dcbox-lanerows");
    static_cast<SplashLaneRows *>(laneRows.contents())[0] = {0, rows};
    const std::array seqs{ops::BlockListRows{0, rows, pages * DC_BOX_PAGE_TOKENS, 0}};
    CommandGraph listGraph;
    ops::PagedAttention::addBlockLists(listGraph, mask, maskWords, seqs, {laneRows, rows}, {lists, counts, stride, 0});
    static_cast<void>(backend.submitCommandAsync(listGraph.command()).wait());
    const uint32_t count = static_cast<const uint32_t *>(counts.contents())[0];
    require(count > 0 && count < pages * DC_BOX_BLOCKS_PER_PAGE,
            std::string(name) + ": block list did not prune pages");
  }

  std::cout << "dc_box_test: " << name << " PASS\n";
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: dc_box_test METALLIB\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      verifyFormat<DcBox128>(backend, "int8 d=128 plain", kv::Format::Int8, false, 4, 8, 128, 32, 4);
      verifyFormat<DcBox256>(backend, "int8 d=256 plain", kv::Format::Int8, false, 2, 8, 256, 32, 4);
      verifyFormat<DcBox128>(backend, "int8 d=128 blocks", kv::Format::Int8, true, 4, 8, 128, 32, 4);
      verifyFormat<DcBox256>(backend, "int8 d=256 blocks", kv::Format::Int8, true, 2, 8, 256, 32, 4);
      verifyFormat<DcBox128>(backend, "bf16 d=128", kv::Format::BFloat16, false, 4, 8, 128, 32, 4);
      verifyFormat<DcBox256>(backend, "bf16 d=256", kv::Format::BFloat16, false, 2, 8, 256, 32, 4);
      verifyFormat<DcBox256>(backend, "nvfp4 d=256", kv::Format::Nvfp4, true, 2, 8, 256, 32, 4);
      verifyFormat<DcBox256>(backend, "int8 d=256 prune 512 pages", kv::Format::Int8, false, 2, 8, 256, 512, 4);
      verifyFormat<DcBox128>(backend, "bf16 d=128 prune 512 pages", kv::Format::BFloat16, false, 4, 8, 128, 512, 4);
      verifyFormat<DcBox256>(backend, "nvfp4 d=256 prune 512 pages", kv::Format::Nvfp4, true, 2, 8, 256, 512, 4);
      std::cout << "dc_box_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "dc_box_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
