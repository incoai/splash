#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Fv51.h"
#include "model/Fv51File.hpp"
#include "model/Inkling2Loop.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/WeightStore.hpp"
#include "ops/Fv51.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash;

namespace {

constexpr float kNf4[16] = {
    -2.73242f, -2.06836f, -1.61816f, -1.25586f, -0.942382f, -0.656738f, -0.387939f, -0.128418f,
    0.128418f, 0.387939f, 0.656738f, 0.942382f, 1.25586f,   1.61816f,   2.06836f,   2.73242f,
};

constexpr float kNf5[32] = {
    -3.26172f, -2.69141f, -2.31836f, -2.02930f, -1.78809f, -1.57715f, -1.38770f, -1.21289f,
    -1.04980f, -0.895507f, -0.748046f, -0.605469f, -0.467285f, -0.331787f, -0.198364f, -0.065979f,
    0.065979f, 0.198364f, 0.331787f, 0.467285f, 0.605469f, 0.748046f, 0.895507f, 1.04980f,
    1.21289f,  1.38770f,  1.57715f,  1.78809f,  2.02930f,  2.31836f,  2.69141f,  3.26172f,
};

void fwht(std::vector<float> &v) {
  const size_t n = v.size();
  for (size_t s = 1; s < n; s <<= 1) {
    for (size_t i = 0; i < n; i += 2 * s) {
      for (size_t j = 0; j < s; ++j) {
        const float a = v[i + j];
        const float b = v[i + j + s];
        v[i + j] = a + b;
        v[i + j + s] = a - b;
      }
    }
  }
  const float inv = 1.0f / std::sqrt(static_cast<float>(n));
  for (float &x : v) x *= inv;
}

template <class T> metal::MetalBuffer upload(metal::MetalBackend &backend, const std::vector<T> &data, const char *name) {
  auto buf = backend.allocateBuffer(data.size() * sizeof(T), metal::BufferStorage::Shared, name);
  std::memcpy(buf.contents(), data.data(), data.size() * sizeof(T));
  return buf;
}

inline uint16_t floatToBfloat16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float bfloat16ToFloat(uint16_t h) {
  uint32_t u = uint32_t{h} << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

void runGraph(metal::MetalBackend &backend, const metal::CommandGraph &graph) {
  auto ticket = backend.submitCommandAsync(graph.command());
  static_cast<void>(ticket.wait());
}

void requireClose(const std::vector<float> &got, const std::vector<float> &ref, float tol, const char *label) {
  if (got.size() != ref.size()) throw std::runtime_error(std::string(label) + ": size mismatch");
  float maxErr = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    const float err = std::fabs(got[i] - ref[i]);
    if (err > maxErr) maxErr = err;
  }
  std::printf("  [PASS] %-30s max_err=%.6f (tol=%.4f)\n", label, maxErr, tol);
  if (maxErr > tol || !std::isfinite(maxErr)) {
    throw std::runtime_error(std::string(label) + ": max_err=" + std::to_string(maxErr) + " > " + std::to_string(tol));
  }
}

void testR51_2304(metal::MetalBackend &backend) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t rows = 5;
  std::vector<uint16_t> xBf(rows * 2304);
  std::vector<float> xF(rows * 2304), sg(2304), q9(81, 0.0f);
  for (size_t i = 0; i < xF.size(); ++i) {
    xBf[i] = floatToBfloat16(dist(rng));
    xF[i] = bfloat16ToFloat(xBf[i]);
  }
  for (size_t i = 0; i < 2304; ++i) sg[i] = (rng() & 1) ? 1.0f : -1.0f;
  for (size_t i = 0; i < 9; ++i) q9[i * 9 + ((i + 3) % 9)] = (i & 1) ? -1.0f : 1.0f;

  auto xBuf = upload(backend, xBf, "x");
  auto sgBuf = upload(backend, sg, "sg");
  auto qBuf = upload(backend, q9, "q9");
  auto outBuf = backend.allocateBuffer(rows * 2304 * sizeof(__fp16), metal::BufferStorage::Shared, "out");

  metal::CommandGraph graph;
  Fv51R51Params p{.rows = rows, .width = 2304, .has_eora = 0, .full_stride = 0};
  graph.add("fv51_r51_rotate_2304", {xBuf, sgBuf, qBuf, outBuf}, p, {9, rows, 1}, {256, 1, 1});
  runGraph(backend, graph);

  std::vector<float> ref(rows * 2304, 0.0f);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < 9; ++b) {
      std::vector<float> blk(256, 0.0f);
      for (uint32_t i = 0; i < 256; ++i) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < 9; ++j) acc += q9[b * 9 + j] * sg[j * 256 + i] * xF[r * 2304 + j * 256 + i];
        blk[i] = acc;
      }
      fwht(blk);
      for (uint32_t i = 0; i < 256; ++i) ref[r * 2304 + b * 256 + i] = blk[i];
    }
  }
  std::vector<float> got(rows * 2304);
  const auto *outPtr = static_cast<const __fp16 *>(outBuf.contents());
  for (size_t i = 0; i < got.size(); ++i) got[i] = static_cast<float>(outPtr[i]);
  requireClose(got, ref, 1e-2f, "fv51_r51_rotate_2304");
}

void testR51_3072(metal::MetalBackend &backend) {
  std::mt19937 rng(43);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t rows = 5;
  std::vector<uint16_t> xBf(rows * 3072);
  std::vector<float> xF(rows * 3072), sg(3072), q3(9, 0.0f);
  for (size_t i = 0; i < xF.size(); ++i) {
    xBf[i] = floatToBfloat16(dist(rng));
    xF[i] = bfloat16ToFloat(xBf[i]);
  }
  for (size_t i = 0; i < 3072; ++i) sg[i] = (rng() & 1) ? 1.0f : -1.0f;
  q3 = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0.0f};

  auto xBuf = upload(backend, xBf, "x3072");
  auto sgBuf = upload(backend, sg, "sg3072");
  auto qBuf = upload(backend, q3, "q3");
  auto outBuf = backend.allocateBuffer(rows * 3072 * sizeof(__fp16), metal::BufferStorage::Shared, "out3072");

  metal::CommandGraph graph;
  Fv51R51Params p{.rows = rows, .width = 3072, .has_eora = 0, .full_stride = 0};
  graph.add("fv51_r51_3072_fused", {xBuf, sgBuf, qBuf, outBuf, outBuf, outBuf}, p, {24, rows, 1}, {128, 1, 1});
  runGraph(backend, graph);

  std::vector<float> ref(rows * 3072, 0.0f);
  for (uint32_t r = 0; r < rows; ++r) {
    std::vector<float> tmp(3072, 0.0f);
    for (uint32_t i = 0; i < 3072; ++i) tmp[i] = xF[r * 3072 + i] * sg[i];
    for (uint32_t b = 0; b < 3; ++b) {
      for (uint32_t h = 0; h < 8; ++h) {
        std::vector<float> v(128);
        for (uint32_t j = 0; j < 128; ++j) v[j] = tmp[(b * 8 + h) * 128 + j];
        fwht(v);
        for (uint32_t j = 0; j < 128; ++j) tmp[(b * 8 + h) * 128 + j] = v[j];
      }
      for (uint32_t j = 0; j < 128; ++j) {
        std::vector<float> v(8);
        for (uint32_t h = 0; h < 8; ++h) v[h] = tmp[(b * 8 + h) * 128 + j];
        fwht(v);
        for (uint32_t h = 0; h < 8; ++h) tmp[(b * 8 + h) * 128 + j] = v[h];
      }
    }
    for (uint32_t b = 0; b < 3; ++b) {
      for (uint32_t i = 0; i < 1024; ++i) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < 3; ++k) acc += q3[b * 3 + k] * tmp[k * 1024 + i];
        ref[r * 3072 + b * 1024 + i] = acc;
      }
    }
  }
  std::vector<float> got(rows * 3072);
  const auto *outPtr = static_cast<const __fp16 *>(outBuf.contents());
  for (size_t i = 0; i < got.size(); ++i) got[i] = static_cast<float>(outPtr[i]);
  requireClose(got, ref, 1e-2f, "fv51_r51_3072_fused");
}

void testNf4AndNf5(metal::MetalBackend &backend) {
  std::mt19937 rng(100);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  const uint32_t rows = 5;

  // NF4-g128 o_proj (inCols=3072, outCols=64 -> 2 blocks x 24 groups)
  {
    const uint32_t inCols = 3072, outCols = 64, g4 = inCols / 128;
    std::vector<__fp16> xH(rows * inCols);
    for (auto &v : xH) v = static_cast<__fp16>(dist(rng));
    std::vector<uint8_t> pay4((outCols / 32) * g4 * 128 * 16);
    std::vector<__fp16> sc4((outCols / 32) * g4 * 32);
    for (auto &b : pay4) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto &s : sc4) s = static_cast<__fp16>(0.05f + 0.1f * std::fabs(dist(rng)));

    auto xBuf = upload(backend, xH, "x3072");
    auto p4Buf = upload(backend, pay4, "pay4");
    auto s4Buf = upload(backend, sc4, "sc4");
    auto o1Buf = backend.allocateBuffer(rows * outCols * sizeof(uint16_t), metal::BufferStorage::Shared, "o4_1");
    auto omBuf = backend.allocateBuffer(rows * outCols * sizeof(uint16_t), metal::BufferStorage::Shared, "o4_m");

    Fv51LinearParams lp{.rows = rows, .out_cols = outCols, .in_cols = inCols, .out_stride = outCols, .out_offset = 0, .has_eora = 0};
    metal::CommandGraph g;
    g.add("fv51_nf4_g128_o", {p4Buf, s4Buf, xBuf, o1Buf, o1Buf, o1Buf}, lp, {outCols / 32, rows, 1}, {256, 1, 1});
    g.add("fv51_nf4_g128_o_m", {p4Buf, s4Buf, xBuf, omBuf, omBuf, omBuf}, lp, {outCols / 32, (rows + 3) / 4, 1}, {256, 1, 1});
    runGraph(backend, g);

    std::vector<float> ref4(rows * outCols, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t rb = 0; rb < outCols / 32; ++rb) {
        for (uint32_t lane = 0; lane < 32; ++lane) {
          float acc = 0.0f;
          for (uint32_t grp = 0; grp < g4; ++grp) {
            const size_t ig = rb * g4 + grp;
            const float scale = static_cast<float>(sc4[ig * 32 + lane]);
            float gacc = 0.0f;
            for (uint32_t k = 0; k < 4; ++k) {
              const uint8_t *wp = pay4.data() + ((ig * 128 + k * 32 + lane) * 16);
              for (uint32_t b = 0; b < 16; ++b) {
                const uint32_t xi = grp * 128 + k * 32 + b * 2;
                gacc += kNf4[wp[b] & 15] * static_cast<float>(xH[r * inCols + xi]);
                gacc += kNf4[wp[b] >> 4] * static_cast<float>(xH[r * inCols + xi + 1]);
              }
            }
            acc += gacc * scale;
          }
          ref4[r * outCols + rb * 32 + lane] = acc;
        }
      }
    }
    std::vector<float> got1(rows * outCols), gotm(rows * outCols);
    const auto *p1 = static_cast<const uint16_t *>(o1Buf.contents());
    const auto *pm = static_cast<const uint16_t *>(omBuf.contents());
    for (size_t i = 0; i < got1.size(); ++i) {
      got1[i] = bfloat16ToFloat(p1[i]);
      gotm[i] = bfloat16ToFloat(pm[i]);
    }
    requireClose(got1, ref4, 0.06f, "fv51_nf4_g128_o");
    requireClose(gotm, ref4, 0.06f, "fv51_nf4_g128_o_m (r=5)");
  }

  // NF5-g64 K projection (inCols=2304, outCols=1024 -> 32 blocks x 36 groups)
  {
    const uint32_t inCols = 2304, outCols = 1024, g5 = inCols / 64;
    std::vector<__fp16> xH(rows * inCols);
    for (auto &v : xH) v = static_cast<__fp16>(dist(rng));
    std::vector<uint8_t> pay5((outCols / 32) * g5 * 1280);
    std::vector<__fp16> sc5((outCols / 32) * g5 * 32);
    for (auto &b : pay5) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto &s : sc5) s = static_cast<__fp16>(0.05f + 0.1f * std::fabs(dist(rng)));

    auto xBuf = upload(backend, xH, "x2304");
    auto p5Buf = upload(backend, pay5, "pay5");
    auto s5Buf = upload(backend, sc5, "sc5");
    auto k1Buf = backend.allocateBuffer(rows * outCols * sizeof(uint16_t), metal::BufferStorage::Shared, "k5_1");
    auto kmBuf = backend.allocateBuffer(rows * outCols * sizeof(uint16_t), metal::BufferStorage::Shared, "k5_m");

    Fv51AttnQkvParams qp{.rows = rows, .full_stride = 0, .has_eora = 0, .include_kv = 4u, .k_bits = 0u, .v_bits = 0u};
    metal::CommandGraph g;
    g.add("fv51_attn_kv_nf5", {p5Buf, s5Buf, p5Buf, s5Buf, xBuf, k1Buf, k1Buf}, qp, {32, rows, 1}, {192, 1, 1});
    g.add("fv51_attn_kv_nf5_m", {p5Buf, s5Buf, p5Buf, s5Buf, xBuf, kmBuf, kmBuf}, qp, {32, (rows + 3) / 4, 1}, {192, 1, 1});
    runGraph(backend, g);

    std::vector<float> ref5(rows * outCols, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t rb = 0; rb < outCols / 32; ++rb) {
        for (uint32_t lane = 0; lane < 32; ++lane) {
          float acc = 0.0f;
          for (uint32_t grp = 0; grp < g5; ++grp) {
            const size_t ig = rb * g5 + grp;
            const float scale = static_cast<float>(sc5[ig * 32 + lane]);
            const uint8_t *gp = pay5.data() + ig * 1280;
            uint32_t lo[8];
            std::memcpy(lo, gp + lane * 16, 16);
            std::memcpy(lo + 4, gp + 512 + lane * 16, 16);
            uint32_t hi[2];
            std::memcpy(hi, gp + 1024 + lane * 8, 8);
            float gacc = 0.0f;
            for (uint32_t k = 0; k < 8; ++k) {
              const uint32_t lw = lo[k];
              const uint32_t hw = hi[k >> 2] >> ((k & 3u) * 8u);
              for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t q = ((lw >> (j * 4)) & 15u) | (((hw >> j) & 1u) << 4);
                gacc += kNf5[q] * static_cast<float>(xH[r * inCols + grp * 64 + k * 8 + j]);
              }
            }
            acc += gacc * scale;
          }
          ref5[r * outCols + rb * 32 + lane] = acc;
        }
      }
    }
    std::vector<float> got1(rows * outCols), gotm(rows * outCols);
    const auto *p1 = static_cast<const uint16_t *>(k1Buf.contents());
    const auto *pm = static_cast<const uint16_t *>(kmBuf.contents());
    for (size_t i = 0; i < got1.size(); ++i) {
      got1[i] = bfloat16ToFloat(p1[i]);
      gotm[i] = bfloat16ToFloat(pm[i]);
    }
    requireClose(got1, ref5, 0.06f, "fv51_attn_kv_nf5");
    requireClose(gotm, ref5, 0.06f, "fv51_attn_kv_nf5_m (r=5)");
  }
}

void testMoeIndirectGrouping(metal::MetalBackend &backend) {
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  const uint32_t rows = 4;
  const uint32_t routesPerRow = 8;
  const uint32_t totalRoutes = rows * routesPerRow;
  const uint32_t experts = 128;

  // Synthetic 128K codebook (16384 * 4 halfs = 128 KB).
  std::vector<__fp16> cb(16384 * 4);
  for (auto &v : cb) v = static_cast<__fp16>(dist(rng));

  // Build synthetic experts covering all trellis rates r=4..8 with shared + singleton routes.
  std::vector<uint32_t> selected(totalRoutes);
  for (uint32_t i = 0; i < totalRoutes; ++i) selected[i] = (i % 5); // experts 0..4 (multi-route + odd counts)
  std::vector<uint32_t> routeRows(totalRoutes);
  for (uint32_t i = 0; i < totalRoutes; ++i) routeRows[i] = i;

  std::vector<uint32_t> meta(experts * 4, 0u);
  std::vector<uint8_t> guPay, dnPay;
  for (uint32_t e = 0; e < 5; ++e) {
    const uint32_t r = 4u + e; // rates 4, 5, 6, 7, 8
    const uint32_t guOff = static_cast<uint32_t>(guPay.size());
    const uint32_t dnOff = static_cast<uint32_t>(dnPay.size());
    meta[e * 4 + 0] = r;
    meta[e * 4 + 1] = r;
    meta[e * 4 + 2] = guOff;
    meta[e * 4 + 3] = dnOff;
    const size_t guBytes = 72ull * 4ull * r * 576ull;
    const size_t dnBytes = 72ull * 2ull * r * 576ull;
    guPay.resize(guOff + guBytes);
    dnPay.resize(dnOff + dnBytes);
    for (size_t i = guOff; i < guPay.size(); ++i) guPay[i] = static_cast<uint8_t>(rng() & 0xFF);
    for (size_t i = dnOff; i < dnPay.size(); ++i) dnPay[i] = static_cast<uint8_t>(rng() & 0xFF);
  }
  std::vector<__fp16> guAl(experts * 2304, static_cast<__fp16>(0.1f));
  std::vector<__fp16> dnAl(experts * 2304, static_cast<__fp16>(0.1f));
  std::vector<__fp16> xRot(rows * 2304), dnRot(totalRoutes * 1152);
  for (auto &v : xRot) v = static_cast<__fp16>(dist(rng));
  for (auto &v : dnRot) v = static_cast<__fp16>(dist(rng));

  auto cbBuf = upload(backend, cb, "cb");
  auto selBuf = upload(backend, selected, "sel");
  auto rrBuf = upload(backend, routeRows, "rr");
  auto metaBuf = upload(backend, meta, "meta");
  auto guPayBuf = upload(backend, guPay, "guPay");
  auto dnPayBuf = upload(backend, dnPay, "dnPay");
  auto guAlBuf = upload(backend, guAl, "guAl");
  auto dnAlBuf = upload(backend, dnAl, "dnAl");
  auto xRotBuf = upload(backend, xRot, "xRot");
  auto dnRotBuf = upload(backend, dnRot, "dnRot");

  auto tilesBuf = backend.allocateBuffer((2ull + totalRoutes * 2ull) * 4ull * sizeof(uint32_t),
                                         metal::BufferStorage::Shared, "moeTiles");
  auto guRefBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(float), metal::BufferStorage::Shared, "guRef");
  auto guGotBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(float), metal::BufferStorage::Shared, "guGot");
  auto dnRefBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(uint16_t), metal::BufferStorage::Shared, "dnRef");
  auto dnGotBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(uint16_t), metal::BufferStorage::Shared, "dnGot");

  Fv51MoeParams gp{.rows = rows, .routes_per_row = routesPerRow, .out_cols = 2304, .in_cols = 2304};
  Fv51MoeParams dp{.rows = rows, .routes_per_row = routesPerRow, .out_cols = 2304, .in_cols = 1152};
  const metal::IndirectGrid grid1{tilesBuf, 0};
  const metal::IndirectGrid grid2{tilesBuf, 16};

  metal::CommandGraph g;
  g.add("fv51_moe_gu", {guPayBuf, guAlBuf, metaBuf, selBuf, xRotBuf, cbBuf, guRefBuf}, gp, {72, totalRoutes, 1}, {128, 1, 1});
  g.add("fv51_moe_dn", {dnPayBuf, dnAlBuf, metaBuf, selBuf, rrBuf, dnRotBuf, cbBuf, dnRefBuf}, dp, {72, totalRoutes, 1}, {64, 1, 1});
  g.add("fv51_moe_group_tiles", {selBuf, tilesBuf}, gp, {1, 1, 1}, {128, 1, 1});
  g.add("fv51_moe_gu_1r", {guPayBuf, guAlBuf, metaBuf, tilesBuf, xRotBuf, cbBuf, guGotBuf}, gp, {72, totalRoutes, 1}, grid1, {128, 1, 1});
  g.add("fv51_moe_gu_2r", {guPayBuf, guAlBuf, metaBuf, tilesBuf, xRotBuf, cbBuf, guGotBuf}, gp, {72, totalRoutes / 2, 1}, grid2, {128, 1, 1});
  g.add("fv51_moe_dn_1r", {dnPayBuf, dnAlBuf, metaBuf, tilesBuf, rrBuf, dnRotBuf, cbBuf, dnGotBuf}, dp, {72, totalRoutes, 1}, grid1, {64, 1, 1});
  g.add("fv51_moe_dn_2r", {dnPayBuf, dnAlBuf, metaBuf, tilesBuf, rrBuf, dnRotBuf, cbBuf, dnGotBuf}, dp, {72, totalRoutes / 2, 1}, grid2, {64, 1, 1});
  runGraph(backend, g);

  const auto *guRef = static_cast<const float *>(guRefBuf.contents());
  const auto *guGot = static_cast<const float *>(guGotBuf.contents());
  requireClose(std::vector<float>(guGot, guGot + totalRoutes * 2304ull),
               std::vector<float>(guRef, guRef + totalRoutes * 2304ull), 1e-3f, "fv51_moe_gu indirect 1r+2r");

  const auto *dnRefP = static_cast<const uint16_t *>(dnRefBuf.contents());
  const auto *dnGotP = static_cast<const uint16_t *>(dnGotBuf.contents());
  std::vector<float> dnRef(totalRoutes * 2304ull), dnGot(totalRoutes * 2304ull);
  for (size_t i = 0; i < dnRef.size(); ++i) {
    dnRef[i] = bfloat16ToFloat(dnRefP[i]);
    dnGot[i] = bfloat16ToFloat(dnGotP[i]);
  }
  requireClose(dnGot, dnRef, 1e-2f, "fv51_moe_dn indirect 1r+2r");
}

void testLmHeadT0AndMask(metal::MetalBackend &backend) {
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  const uint32_t rows = 5;
  const uint32_t n0 = 16;
  const uint32_t nt = 64;
  const uint32_t vocabTokens = n0 + nt;
  const uint32_t vocabStride = 128;

  std::vector<__fp16> t0W(n0 * 2304);
  for (auto &v : t0W) v = static_cast<__fp16>(dist(rng));
  std::vector<uint16_t> xBf(rows * 2304);
  for (auto &v : xBf) v = floatToBfloat16(dist(rng));
  std::vector<uint32_t> perm(vocabTokens);
  for (uint32_t i = 0; i < vocabTokens; ++i) perm[i] = vocabTokens - 1 - i;

  auto wBuf = upload(backend, t0W, "t0W");
  auto xBuf = upload(backend, xBf, "x");
  auto pBuf = upload(backend, perm, "perm");
  auto l1Buf = backend.allocateBuffer(rows * vocabStride * sizeof(float), metal::BufferStorage::Shared, "l1");
  auto lmBuf = backend.allocateBuffer(rows * vocabStride * sizeof(float), metal::BufferStorage::Shared, "lm");
  std::fill_n(static_cast<float *>(l1Buf.contents()), rows * vocabStride, 42.0f);
  std::fill_n(static_cast<float *>(lmBuf.contents()), rows * vocabStride, 42.0f);

  Fv51LmHeadParams p0{.rows = rows, .tier_rows = n0, .perm_offset = nt, .vocab_stride = vocabStride, .vocab_tokens = vocabTokens, ._pad = 0};
  Fv51LmHeadParams p3{.rows = rows, .tier_rows = nt, .perm_offset = 0, .vocab_stride = vocabStride, .vocab_tokens = vocabTokens, ._pad = 0};

  metal::CommandGraph g;
  g.add("fv51_lmhead_t0", {wBuf, xBuf, pBuf, l1Buf}, p0, {n0, rows, 1}, {256, 1, 1});
  g.add("fv51_lmhead_t0_m", {wBuf, xBuf, pBuf, lmBuf}, p0, {n0, (rows + 3) / 4, 1}, {256, 1, 1});
  g.add("fv51_lmhead_t3_mask", {pBuf, lmBuf}, p3, {(nt + 255) / 256, 1, 1}, {256, 1, 1});
  runGraph(backend, g);

  const auto *l1 = static_cast<const float *>(l1Buf.contents());
  const auto *lm = static_cast<const float *>(lmBuf.contents());
  std::vector<float> refT0, gotT0;
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t i = 0; i < n0; ++i) {
      const uint32_t tok = perm[nt + i];
      refT0.push_back(l1[r * vocabStride + tok]);
      gotT0.push_back(lm[r * vocabStride + tok]);
    }
    for (uint32_t i = 0; i < nt; ++i) {
      const uint32_t tok = perm[i];
      if (lm[r * vocabStride + tok] != -INFINITY) {
        throw std::runtime_error("fv51_lmhead_t3_mask failed to mask tail token to -INFINITY");
      }
    }
    for (uint32_t c = vocabTokens; c < vocabStride; ++c) {
      if (lm[r * vocabStride + c] != 0.0f) {
        throw std::runtime_error("fv51_lmhead_t0_m failed to zero padding column");
      }
    }
  }
  requireClose(gotT0, refT0, 1e-3f, "fv51_lmhead_t0_m + t3_mask");
}

void testMalformedFv51Files(metal::MetalBackend &backend) {
  const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() / "splash_fv51_test_malformed";
  std::filesystem::remove_all(tmpDir);
  std::filesystem::create_directories(tmpDir);
  const model::Inkling2LoopLayout layout{};

  auto expectReject = [&](const char *label, const std::vector<uint8_t> &bytes) {
    const std::filesystem::path p = tmpDir / "bad.weights";
    {
      std::ofstream out(p, std::ios::binary);
      out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    bool threw = false;
    try {
      static_cast<void>(model::loadFv51Inkling2LoopWeights(backend, layout, tmpDir));
    } catch (const model::WeightStoreError &) {
      threw = true;
    }
    if (!threw) throw std::runtime_error(std::string("malformed FV51 file was not rejected: ") + label);
    std::printf("  [PASS] malformed FV51 rejected: %s\n", label);
  };

  expectReject("bad magic", {'B', 'A', 'D', '!', '0', '0', '0', '0', 1, 0, 0, 0, 0, 0, 0, 0, '{'});

  std::vector<uint8_t> overflowLen = {'F', 'V', '5', '1', 'M', 'A', 'C', '1',
                                      0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
  expectReject("overflow jsonLen", overflowLen);

  auto makeFv51 = [](const std::string &json) {
    std::vector<uint8_t> buf = {'F', 'V', '5', '1', 'M', 'A', 'C', '1'};
    const uint64_t len = json.size();
    buf.resize(16 + len);
    std::memcpy(buf.data() + 8, &len, sizeof(len));
    std::memcpy(buf.data() + 16, json.data(), len);
    return buf;
  };
  expectReject("negative offset",
               makeFv51(R"({"format":"fermion_v51_mac_v1","entries":[{"name":"x","offset":-1,"nbytes":4,"dtype":"<f4"}]})"));
  expectReject("oob entry",
               makeFv51(R"({"format":"fermion_v51_mac_v1","entries":[{"name":"x","offset":9999,"nbytes":4,"dtype":"<f4"}]})"));

  std::filesystem::remove_all(tmpDir);
}

void testModelDescriptorFv51() {
  const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() / "splash_fv51_test_config";
  std::filesystem::remove_all(tmpDir);
  std::filesystem::create_directories(tmpDir);

  auto writeConfig = [&](const std::string &json) {
    const std::filesystem::path p = tmpDir / "config.json";
    std::ofstream out(p);
    out << json;
    return p;
  };

  // Valid minimal flat neutrino2 config.
  {
    const auto cfg = writeConfig(
        R"({"model_type":"neutrino2","architectures":["Neutrino2"],"eos_token_id":200006,"vocab_size":200058,"max_position_embeddings":131072})");
    const std::string_view family =
        model::inspectSourceConfiguration("fv51", "none", cfg, std::nullopt, std::nullopt, nullptr);
    if (family != "Inkling-2-Mini") {
      throw std::runtime_error("expected Inkling-2-Mini for neutrino2 FV51 config, got " + std::string(family));
    }
    std::printf("  [PASS] ModelDescriptor fv51 valid neutrino2 -> Inkling-2-Mini\n");
  }

  auto expectBadConfig = [&](const char *label, const std::string &json) {
    const auto cfg = writeConfig(json);
    bool threw = false;
    try {
      static_cast<void>(model::inspectSourceConfiguration("fv51", "none", cfg, std::nullopt, std::nullopt, nullptr));
    } catch (const std::exception &) {
      threw = true;
    }
    if (!threw) throw std::runtime_error(std::string("invalid FV51 config was not rejected: ") + label);
    std::printf("  [PASS] ModelDescriptor fv51 rejected: %s\n", label);
  };

  expectBadConfig("wrong vocab_size", R"({"model_type":"neutrino2","vocab_size":12345,"eos_token_id":200006})");
  expectBadConfig("wrong eos_token_id", R"({"model_type":"neutrino2","vocab_size":200058,"eos_token_id":999})");
  expectBadConfig("oob max_position_embeddings",
                  R"({"model_type":"neutrino2","vocab_size":200058,"max_position_embeddings":9999999})");

  std::filesystem::remove_all(tmpDir);
}

} // namespace

int main(int argc, char **argv) {
  const std::filesystem::path metallib = argc >= 2 ? argv[1] : "build/splash.metallib";
  metal::MetalBackend backend(metallib);
  std::printf("Running weightless FV51 verification suite...\n");
  testR51_2304(backend);
  testR51_3072(backend);
  testNf4AndNf5(backend);
  testMoeIndirectGrouping(backend);
  testLmHeadT0AndMask(backend);
  testMalformedFv51Files(backend);
  testModelDescriptorFv51();
  std::printf("ALL FV51 TESTS PASSED!\n");
  return 0;
}
