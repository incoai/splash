// Unit parity tests for AgentionAI Gyro trellis formats (TQ2_T, TQK6, TQK7), block-128 Hadamard rotation,
// and Gyro MoE m8/m32 kernels (both resident and multi-chunk streamed layouts) against Strata's exact CPU reference.
// Usage: gyro-trellis <production-and-test.metallib>
#include "TestBuffers.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/GgufRepack.h"
#include "metal/abi/GyroMoe.h"
#include "metal/abi/GyroTqLut.h"
#include "metal/abi/MoE.h"
#include "metal/abi/QuantFormat.h"
#include "model/GgufImageLayout.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::model::GgufPlaneBytes;
using splash::model::ggufPlaneBytes;
using splash::model::ggufRowBytes;
using splash::test::sharedBuffer;

namespace {

struct GyroDequantTestParams {
  uint32_t rows;
  uint32_t cols;
};

float fp16ToFloat(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0x1fu) bits = sign | 0x7f800000u | (man << 13);
  else if (exp != 0) bits = sign | ((exp + 112u) << 23) | (man << 13);
  else if (man == 0) bits = sign;
  else {
    const float m = float(man) * (1.0f / 16777216.0f);
    return sign ? -m : m;
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

uint16_t floatToFp16(float f) {
  const __fp16 h = static_cast<__fp16>(f);
  uint16_t bits;
  std::memcpy(&bits, &h, 2);
  return bits;
}

float bf16ToFloat(uint16_t bits) {
  const uint32_t word = uint32_t{bits} << 16;
  float value;
  std::memcpy(&value, &word, 4);
  return value;
}

uint16_t floatToBf16(float value) {
  uint32_t word;
  std::memcpy(&word, &value, 4);
  return uint16_t((word + 0x7FFF + ((word >> 16) & 1)) >> 16);
}

// Exact Strata CPU reference (deq_tq / circular trellis state decoder).
void refDeqTq(int kb, const uint8_t *blk, float *y) {
  uint16_t d16;
  std::memcpy(&d16, blk, 2);
  const float d = fp16ToFloat(d16);
  const uint8_t *qs = blk + 2;
  uint32_t st[32];
  if (kb == 8) {
    st[0] = ((uint32_t(qs[31]) << 8) | qs[0]) & 0x7fffu;
    for (int t = 1; t < 32; ++t) st[t] = ((uint32_t(qs[t - 1]) << 8) | qs[t]) & 0x7fffu;
  } else {
    const int nb = 4 * kb;
    auto ld32 = [](const uint8_t *p) {
      uint32_t v;
      std::memcpy(&v, p, 4);
      return v;
    };
    const uint64_t wrap = uint64_t(ld32(qs + nb - 4)) | (uint64_t(ld32(qs)) << 32);
    for (int t = 0; t < 32; ++t) {
      const int off = (31 - t) * kb, b = off >> 3;
      const uint32_t v = b + 4 <= nb ? ld32(qs + b) >> (off & 7) : uint32_t(wrap >> (off - 8 * (nb - 4)));
      st[t] = v & 0x7fffu;
    }
  }
  for (int t = 0; t < 32; ++t) {
    const uint32_t x = st[t] * 0x9e3779b1u;
    const uint32_t pa = x >> 21, pb = (x >> 10) & 2047u;
    const uint32_t wa = kGyroTqLut[pa], wb = kGyroTqLut[pb];
    y[4 * t + 0] = fp16ToFloat(uint16_t(wa & 0xFFFFu)) * d;
    y[4 * t + 1] = fp16ToFloat(uint16_t(wa >> 16)) * d;
    y[4 * t + 2] = fp16ToFloat(uint16_t(wb & 0xFFFFu)) * d;
    y[4 * t + 3] = fp16ToFloat(uint16_t(wb >> 16)) * d;
  }
}

// Exact Strata CPU reference (normalized Sylvester Walsh-Hadamard block-128 rotation).
template <class Real>
void refHadamard128(Real *x, uint32_t width, const int8_t *signs) {
  if (signs)
    for (uint32_t i = 0; i < width; ++i) x[i] *= Real(signs[i]);
  const Real scale = Real(1.0) / std::sqrt(Real(128.0));
  for (uint32_t b0 = 0; b0 < width; b0 += 128) {
    Real *v = x + b0;
    for (uint32_t len = 1; len < 128; len <<= 1)
      for (uint32_t i = 0; i < 128; i += len << 1)
        for (uint32_t j = i; j < i + len; ++j) {
          const Real a = v[j], c = v[j + len];
          v[j] = a + c;
          v[j + len] = a - c;
        }
    for (uint32_t i = 0; i < 128; ++i) v[i] *= scale;
  }
}

float refClampedSquare(float v) {
  const float b = 16.0f * std::tanh(std::clamp(v, 0.0f, 160.0f) / 16.0f);
  return b * b;
}

template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = sharedBuffer(backend, values.size() * sizeof(T));
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}

std::vector<uint8_t> makeRandomNative(uint32_t fmt, uint32_t rows, uint32_t cols, std::mt19937 &rng) {
  const QuantFormat &f = kQuantFormats[fmt];
  const uint64_t rowBytes = ggufRowBytes(f, cols);
  std::vector<uint8_t> raw(rows * rowBytes);
  std::uniform_real_distribution<float> scaleDist(-0.15f, 0.15f);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < cols / 128u; ++b) {
      uint8_t *blk = raw.data() + r * rowBytes + b * f.block_bytes;
      const uint16_t d = floatToFp16(scaleDist(rng));
      std::memcpy(blk, &d, 2);
      for (uint32_t i = 2; i < f.block_bytes; ++i) blk[i] = uint8_t(rng() & 0xFFu);
    }
  }
  return raw;
}

struct RepackedPlanes {
  MetalBuffer plane0;
  MetalBuffer meta;
};

RepackedPlanes repackOnGpu(MetalBackend &backend, uint32_t fmt, uint32_t rows, uint32_t cols,
                           const std::vector<uint8_t> &raw) {
  const QuantFormat &f = kQuantFormats[fmt];
  const GgufPlaneBytes bytes = ggufPlaneBytes(f, rows, cols);
  MetalBuffer src = upload(backend, raw);
  MetalBuffer dst = sharedBuffer(backend, bytes.plane0 + bytes.meta);
  CommandGraph graph;
  const uint32_t total = rows * (cols / 32u);
  graph.add("gguf_repack", {src, dst},
            GgufRepackParams{.rows = rows,
                             .input_size = cols,
                             .fmt = fmt,
                             .src_row_bytes = static_cast<uint32_t>(ggufRowBytes(f, cols)),
                             .dst_plane1 = 0u,
                             .dst_meta = static_cast<uint32_t>(bytes.plane0)},
            {(total + 255u) / 256u, 1, 1}, {256u, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  return {backend.view(dst, 0, bytes.plane0), backend.view(dst, bytes.plane0, bytes.meta)};
}

int testDequant(MetalBackend &backend, uint32_t fmt, int kb, std::mt19937 &rng) {
  constexpr uint32_t rows = 128, cols = 512;
  const std::vector<uint8_t> raw = makeRandomNative(fmt, rows, cols, rng);
  const auto [plane0, meta] = repackOnGpu(backend, fmt, rows, cols, raw);
  MetalBuffer out = sharedBuffer(backend, rows * cols * sizeof(float));
  CommandGraph graph;
  graph.add(std::string("test_gyro_dequant_") + kQuantFormats[fmt].name, {plane0, meta, out},
            GyroDequantTestParams{rows, cols}, {cols / 128u, rows, 1}, {GYRO_ROTATE_THREADS, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  const float *got = static_cast<const float *>(out.contents());
  const QuantFormat &f = kQuantFormats[fmt];
  const uint64_t rowBytes = ggufRowBytes(f, cols);
  std::vector<float> ref(128);
  size_t bad = 0;
  float maxDiff = 0.0f;
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < cols / 128u; ++b) {
      refDeqTq(kb, raw.data() + r * rowBytes + b * f.block_bytes, ref.data());
      for (uint32_t i = 0; i < 128; ++i) {
        const float g = got[r * cols + b * 128 + i];
        const float diff = std::fabs(g - ref[i]);
        maxDiff = std::max(maxDiff, diff);
        if (diff > 0.0f) ++bad;
      }
    }
  }
  const bool ok = bad == 0;
  std::cout << "dequant " << kQuantFormats[fmt].name << ": " << bad << " / " << (rows * cols)
            << " mismatches (max_diff=" << maxDiff << ") " << (ok ? "ok" : "FAIL") << '\n';
  return ok ? 0 : 1;
}

int testHadamard128(MetalBackend &backend, std::mt19937 &rng) {
  constexpr uint32_t rows = 9, width = 768;
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> input(rows * width);
  std::vector<int8_t> signs(width);
  for (uint16_t &x : input) x = floatToBf16(normal(rng));
  for (int8_t &s : signs) s = (rng() & 1u) ? 1 : -1;

  std::vector<float> ref32(rows * width);
  std::vector<double> ref64(rows * width);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t c = 0; c < width; ++c) {
      ref32[r * width + c] = bf16ToFloat(input[r * width + c]);
      ref64[r * width + c] = ref32[r * width + c];
    }
    refHadamard128(ref32.data() + r * width, width, signs.data());
    refHadamard128(ref64.data() + r * width, width, signs.data());
  }

  MetalBuffer inBuf = upload(backend, input);
  MetalBuffer signBuf = upload(backend, signs);
  MetalBuffer outBuf = sharedBuffer(backend, input.size() * 2);
  CommandGraph graph;
  graph.add("gguf_rotate_b128", {inBuf, signBuf, outBuf}, MoeGyroRotateParams{width, rows, 1u},
            {width / 128u, rows, 1}, {GYRO_ROTATE_THREADS, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  const uint16_t *got = static_cast<const uint16_t *>(outBuf.contents());
  size_t differ = 0, far = 0;
  for (size_t i = 0; i < ref32.size(); ++i) {
    differ += got[i] != floatToBf16(ref32[i]);
    const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(ref64[i]), 1e-30)) - 7);
    far += std::fabs(double(bf16ToFloat(got[i])) - ref64[i]) > step;
  }
  const bool ok = differ == 0 && far == 0;
  std::cout << "gguf_rotate_b128: " << differ << " / " << ref32.size() << " differ from bf16(fp32), " << far
            << " beyond 1 bf16 ulp of fp64 " << (ok ? "ok" : "FAIL") << '\n';
  return ok ? 0 : 1;
}

int testGyroMoeEndToEnd(MetalBackend &backend, uint32_t upFmt, int upKb, uint32_t downFmt, int downKb,
                        splash::ops::MoeExpertTile tileKind, const std::vector<uint32_t> &tileRowCounts,
                        bool multiChunk, std::mt19937 &rng) {
  constexpr uint32_t K = 256, I = 512, E = 4, topK = 1;
  const uint32_t tileRows = static_cast<uint32_t>(tileKind);
  uint32_t totalRoutes = 0;
  for (uint32_t r : tileRowCounts) totalRoutes += r;
  const uint32_t rows = totalRoutes;

  // Build raw weights for E experts.
  const std::vector<uint8_t> upRaw = makeRandomNative(upFmt, E * I, K, rng);
  const std::vector<uint8_t> downRaw = makeRandomNative(downFmt, E * K, I, rng);
  const auto [upW0, upMeta] = repackOnGpu(backend, upFmt, E * I, K, upRaw);
  const auto [downW0, downMeta] = repackOnGpu(backend, downFmt, E * K, I, downRaw);

  std::vector<float> expertScales(3 * E, 1.0f);
  std::uniform_real_distribution<float> scDist(0.7f, 1.3f);
  for (float &s : expertScales) s = scDist(rng);

  std::vector<int8_t> upSigns(K), downSigns(I);
  for (int8_t &s : upSigns) s = (rng() & 1u) ? 1 : -1;
  for (int8_t &s : downSigns) s = (rng() & 1u) ? 1 : -1;

  std::normal_distribution<float> normal(0.0f, 0.8f);
  std::vector<uint16_t> input(rows * K);
  for (uint16_t &x : input) x = floatToBf16(normal(rng));

  // Build explicit tiles covering all requested tileRowCounts across experts 0..E-1.
  std::vector<MoeTileDescriptor> tiles;
  std::vector<uint32_t> groupedRoutes(totalRoutes);
  uint32_t cursor = 0;
  for (size_t ti = 0; ti < tileRowCounts.size(); ++ti) {
    const uint32_t e = uint32_t(ti % E);
    tiles.push_back({e, tileRowCounts[ti], cursor});
    for (uint32_t r = 0; r < tileRowCounts[ti]; ++r) groupedRoutes[cursor + r] = (cursor + r) * topK;
    cursor += tileRowCounts[ti];
  }
  const uint32_t numTiles = static_cast<uint32_t>(tiles.size());
  const uint32_t residentTiles = multiChunk ? numTiles / 2u : numTiles;

  const uint32_t upGroups = (I + GYRO_UP_COLUMNS - 1u) / GYRO_UP_COLUMNS;
  const uint32_t downGroups = (K + GYRO_DOWN_COLUMNS - 1u) / GYRO_DOWN_COLUMNS;

  MoeTileCount tc{};
  tc.tiles = numTiles;
  tc.resident = residentTiles;
  tc.gate_up_grid[0] = upGroups; tc.gate_up_grid[1] = numTiles; tc.gate_up_grid[2] = 1;
  tc.down_grid[0] = downGroups; tc.down_grid[1] = numTiles; tc.down_grid[2] = 1;
  tc.resident_gate_up_grid[0] = upGroups; tc.resident_gate_up_grid[1] = residentTiles; tc.resident_gate_up_grid[2] = 1;
  tc.resident_down_grid[0] = downGroups; tc.resident_down_grid[1] = residentTiles; tc.resident_down_grid[2] = 1;
  tc.loaded_gate_up_grid[0] = upGroups; tc.loaded_gate_up_grid[1] = numTiles - residentTiles; tc.loaded_gate_up_grid[2] = 1;
  tc.loaded_down_grid[0] = downGroups; tc.loaded_down_grid[1] = numTiles - residentTiles; tc.loaded_down_grid[2] = 1;

  // Build chunks (1 chunk for resident, or 2 chunks of 2 slots each to exercise ExpertChunks multi-chunk indexing!).
  std::vector<uint32_t> slotMap(E);
  for (uint32_t e = 0; e < E; ++e) slotMap[e] = e;
  uint32_t floorSlots = E, chunkSlots = E;
  std::vector<MetalBuffer> chunkPlanes;
  if (!multiChunk) {
    chunkPlanes = {upW0, upMeta, upMeta, upW0, upMeta, upMeta, downW0, downMeta, downMeta};
  } else {
    floorSlots = 2;
    chunkSlots = 2;
    const GgufPlaneBytes upChunk = ggufPlaneBytes(kQuantFormats[upFmt], 2 * I, K);
    const GgufPlaneBytes downChunk = ggufPlaneBytes(kQuantFormats[downFmt], 2 * K, I);
    MetalBuffer u0a = backend.view(upW0, 0, upChunk.plane0), uMa = backend.view(upMeta, 0, upChunk.meta);
    MetalBuffer u0b = backend.view(upW0, upChunk.plane0, upChunk.plane0), uMb = backend.view(upMeta, upChunk.meta, upChunk.meta);
    MetalBuffer d0a = backend.view(downW0, 0, downChunk.plane0), dMa = backend.view(downMeta, 0, downChunk.meta);
    MetalBuffer d0b = backend.view(downW0, downChunk.plane0, downChunk.plane0), dMb = backend.view(downMeta, downChunk.meta, downChunk.meta);
    chunkPlanes = {u0a, uMa, uMa, u0a, uMa, uMa, d0a, dMa, dMa,
                   u0b, uMb, uMb, u0b, uMb, uMb, d0b, dMb, dMb};
  }
  const auto planesPtr = std::make_shared<const std::vector<MetalBuffer>>(std::move(chunkPlanes));

  // Allocate padded buffers (extra tileRows - 1 rows at end, matching MoE workspace).
  const uint32_t paddedRoutes = totalRoutes + tileRows - 1;
  MetalBuffer inBuf = upload(backend, input);
  MetalBuffer routesBuf = upload(backend, groupedRoutes);
  MetalBuffer tilesBuf = upload(backend, tiles);
  MetalBuffer tcBuf = sharedBuffer(backend, sizeof(tc));
  std::memcpy(tcBuf.contents(), &tc, sizeof(tc));
  MetalBuffer slotsBuf = upload(backend, slotMap);
  MetalBuffer scalesBuf = upload(backend, expertScales);
  MetalBuffer upSignsBuf = upload(backend, upSigns);
  MetalBuffer downSignsBuf = upload(backend, downSigns);
  MetalBuffer groupedIn = sharedBuffer(backend, paddedRoutes * K * 2);
  MetalBuffer interBuf = sharedBuffer(backend, paddedRoutes * I * 2);
  MetalBuffer outBuf = sharedBuffer(backend, paddedRoutes * K * 2);
  std::memset(groupedIn.contents(), 0, paddedRoutes * K * 2);
  std::memset(interBuf.contents(), 0, paddedRoutes * I * 2);
  std::memset(outBuf.contents(), 0, paddedRoutes * K * 2);

  const std::string tileTag = tileRows <= 8 ? "m8" : "m32";
  const std::string upKernel = "moe_gyro_" + tileTag + "_up_" + kQuantFormats[upFmt].name;
  const std::string downKernel = "moe_gyro_" + tileTag + "_down_" + kQuantFormats[downFmt].name;

  CommandGraph graph;
  graph.add("moe_gyro_gather_rotate_b128", {inBuf, routesBuf, tilesBuf, tcBuf, upSignsBuf, groupedIn},
            MoeGyroRotateParams{K, topK, 1u}, {numTiles, K / 128u, 1}, {GYRO_ROTATE_THREADS, 1, 1});
  auto addRange = [&](uint32_t range, size_t upGridOff, size_t downGridOff) {
    graph.add(upKernel, {groupedIn, tilesBuf, tcBuf, interBuf, slotsBuf, scalesBuf, downSignsBuf},
              MoeGyroUpParams{K, I, E, upFmt, floorSlots, chunkSlots, range, 1u},
              {upGroups, numTiles, 1}, splash::metal::IndirectGrid{tcBuf, upGridOff}, {GYRO_THREADS, 1, 1});
    graph.addresses(planesPtr);
    graph.add(downKernel, {interBuf, tilesBuf, tcBuf, outBuf, slotsBuf, scalesBuf},
              MoeGyroDownParams{I, K, E, downFmt, floorSlots, chunkSlots, range},
              {downGroups, numTiles, 1}, splash::metal::IndirectGrid{tcBuf, downGridOff}, {GYRO_THREADS, 1, 1});
    graph.addresses(planesPtr);
  };
  if (multiChunk) {
    addRange(MOE_TILES_RESIDENT, offsetof(MoeTileCount, resident_gate_up_grid), offsetof(MoeTileCount, resident_down_grid));
    addRange(MOE_TILES_LOADED, offsetof(MoeTileCount, loaded_gate_up_grid), offsetof(MoeTileCount, loaded_down_grid));
  } else {
    addRange(MOE_TILES_ALL, offsetof(MoeTileCount, gate_up_grid), offsetof(MoeTileCount, down_grid));
  }
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  // Compute exact CPU fp64 reference using Strata's deq_tq + hadamard_rotate.
  std::vector<float> upW(E * I * K), downW(E * K * I);
  const uint64_t upRowBytes = ggufRowBytes(kQuantFormats[upFmt], K);
  const uint64_t downRowBytes = ggufRowBytes(kQuantFormats[downFmt], I);
  for (uint32_t r = 0; r < E * I; ++r)
    for (uint32_t b = 0; b < K / 128u; ++b)
      refDeqTq(upKb, upRaw.data() + r * upRowBytes + b * kQuantFormats[upFmt].block_bytes, upW.data() + r * K + b * 128);
  for (uint32_t r = 0; r < E * K; ++r)
    for (uint32_t b = 0; b < I / 128u; ++b)
      refDeqTq(downKb, downRaw.data() + r * downRowBytes + b * kQuantFormats[downFmt].block_bytes, downW.data() + r * I + b * 128);

  const uint16_t *gotOut = static_cast<const uint16_t *>(outBuf.contents());
  double maxAbsErr = 0.0, sumSqErr = 0.0, sumSqRef = 0.0;
  for (const MoeTileDescriptor &tile : tiles) {
    const float upScale = expertScales[1 * E + tile.expert];
    const float downScale = expertScales[2 * E + tile.expert];
    for (uint32_t r = 0; r < tile.rows; ++r) {
      const uint32_t gr = tile.first_row + r;
      const uint32_t sr = groupedRoutes[gr] / topK;
      std::vector<double> xRot(K);
      for (uint32_t c = 0; c < K; ++c) xRot[c] = bf16ToFloat(input[sr * K + c]);
      refHadamard128(xRot.data(), K, upSigns.data());
      for (double &v : xRot) v = bf16ToFloat(floatToBf16(float(v)));

      std::vector<double> h(I);
      for (uint32_t n = 0; n < I; ++n) {
        double acc = 0.0;
        const float *wrow = upW.data() + (tile.expert * I + n) * K;
        for (uint32_t c = 0; c < K; ++c) acc += xRot[c] * double(wrow[c]);
        h[n] = bf16ToFloat(floatToBf16(refClampedSquare(float(acc) * upScale)));
      }
      refHadamard128(h.data(), I, downSigns.data());
      for (double &v : h) v = bf16ToFloat(floatToBf16(float(v)));

      for (uint32_t n = 0; n < K; ++n) {
        double acc = 0.0;
        const float *wrow = downW.data() + (tile.expert * K + n) * I;
        for (uint32_t c = 0; c < I; ++c) acc += h[c] * double(wrow[c]);
        const double refVal = acc * double(downScale);
        const double gotVal = double(bf16ToFloat(gotOut[gr * K + n]));
        const double err = std::fabs(gotVal - refVal);
        maxAbsErr = std::max(maxAbsErr, err);
        sumSqErr += err * err;
        sumSqRef += refVal * refVal;
      }
    }
  }
  const double relRmse = std::sqrt(sumSqErr / std::max(sumSqRef, 1e-30));
  // bf16 outputs have ~0.4% rounding noise per element; staged matmul2d also rounds weights*d to fp16.
  const bool ok = relRmse < 0.015 && std::isfinite(maxAbsErr);
  std::cout << "moe " << tileTag << " " << kQuantFormats[upFmt].name << "/" << kQuantFormats[downFmt].name
            << (multiChunk ? " streamed-2chunk" : " resident") << " rel_rmse=" << relRmse
            << " max_abs=" << maxAbsErr << " " << (ok ? "ok" : "FAIL") << '\n';
  return ok ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: gyro-trellis <production-and-test.metallib>\n";
      return 2;
    }
    std::mt19937 rng(42);
    int failures = 0;
    try {
      MetalBackend backend(argv[1]);
      failures += testDequant(backend, GGUF_FMT_TQ2T, 8, rng);
      failures += testDequant(backend, GGUF_FMT_TQK6, 6, rng);
      failures += testDequant(backend, GGUF_FMT_TQK7, 7, rng);
      failures += testHadamard128(backend, rng);
      // m8: test rows 1, 2, 3, 4, 7, 8 (exercises R=1, 2, 4, 8 GEMV specializations).
      failures += testGyroMoeEndToEnd(backend, GGUF_FMT_TQ2T, 8, GGUF_FMT_TQ2T, 8, splash::ops::MoeExpertTile::M8,
                                      {1, 2, 3, 4, 7, 8}, false, rng);
      failures += testGyroMoeEndToEnd(backend, GGUF_FMT_TQ2T, 8, GGUF_FMT_TQ2T, 8, splash::ops::MoeExpertTile::M8,
                                      {1, 2, 5, 8}, true, rng);
      failures += testGyroMoeEndToEnd(backend, GGUF_FMT_TQK6, 6, GGUF_FMT_TQK7, 7, splash::ops::MoeExpertTile::M8,
                                      {1, 2, 4, 7}, false, rng);
      // m32: test rows 1, 2, 4, 8, 12, 16, 23, 32 (exercises GEMV + MPP matmul2d R=16 and R=32 paths!).
      failures += testGyroMoeEndToEnd(backend, GGUF_FMT_TQ2T, 8, GGUF_FMT_TQ2T, 8, splash::ops::MoeExpertTile::M32,
                                      {1, 4, 8, 12, 16, 23, 32}, false, rng);
      failures += testGyroMoeEndToEnd(backend, GGUF_FMT_TQ2T, 8, GGUF_FMT_TQ2T, 8, splash::ops::MoeExpertTile::M32,
                                      {2, 11, 16, 32}, true, rng);
      failures += testGyroMoeEndToEnd(backend, GGUF_FMT_TQK6, 6, GGUF_FMT_TQK7, 7, splash::ops::MoeExpertTile::M32,
                                      {3, 13, 25, 32}, false, rng);
    } catch (const std::exception &e) {
      std::cerr << "FAIL: " << e.what() << '\n';
      return 1;
    }
    if (failures) {
      std::cerr << failures << " Gyro trellis test(s) failed\n";
      return 1;
    }
    std::cout << "All Gyro trellis tests passed\n";
    return 0;
  }
}
