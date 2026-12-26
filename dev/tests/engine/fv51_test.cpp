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
#include <limits>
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

constexpr float kEmbedNf4[16] = {
    -2.7325895f, -2.0690172f, -1.6180464f, -1.2562312f, -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
    0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,  1.2562312f,  1.6180464f,  2.0690172f,  2.7325895f,
};

constexpr float kEmbedNf3[8] = {
    -2.1519456f, -1.3439093f, -0.7560053f, -0.2450942f, 0.2450942f, 0.7560053f, 1.3439093f, 2.1519456f,
};

constexpr double kTrellisScale = 8.0 / 9.0;
constexpr double kEmbedTailScale = 1.0 / 36.0;

void fwht(std::vector<double> &v) {
  const size_t n = v.size();
  for (size_t s = 1; s < n; s <<= 1) {
    for (size_t i = 0; i < n; i += 2 * s) {
      for (size_t j = 0; j < s; ++j) {
        const double a = v[i + j];
        const double b = v[i + j + s];
        v[i + j] = a + b;
        v[i + j + s] = a - b;
      }
    }
  }
  const double inv = 1.0 / std::sqrt(static_cast<double>(n));
  for (double &x : v) x *= inv;
}

// Generates a dense orthogonal n x n matrix via modified Gram-Schmidt.
std::vector<float> makeOrthogonalMatrix(uint32_t n, std::mt19937 &rng) {
  std::normal_distribution<double> norm(0.0, 1.0);
  std::vector<std::vector<double>> rows(n, std::vector<double>(n));
  for (uint32_t i = 0; i < n; ++i) {
    for (uint32_t j = 0; j < n; ++j) rows[i][j] = norm(rng);
    for (uint32_t k = 0; k < i; ++k) {
      double dot = 0.0;
      for (uint32_t j = 0; j < n; ++j) dot += rows[i][j] * rows[k][j];
      for (uint32_t j = 0; j < n; ++j) rows[i][j] -= dot * rows[k][j];
    }
    double nrm = 0.0;
    for (uint32_t j = 0; j < n; ++j) nrm += rows[i][j] * rows[i][j];
    nrm = std::sqrt(nrm);
    for (uint32_t j = 0; j < n; ++j) rows[i][j] /= nrm;
  }
  std::vector<float> out(n * n);
  for (uint32_t i = 0; i < n; ++i) {
    for (uint32_t j = 0; j < n; ++j) out[i * n + j] = static_cast<float>(rows[i][j]);
  }
  return out;
}

template <class T> metal::MetalBuffer upload(metal::MetalBackend &backend, const std::vector<T> &data, const char *name) {
  auto buf = backend.allocateBuffer(data.size() * sizeof(T), metal::BufferStorage::Shared, name);
  std::memcpy(buf.contents(), data.data(), data.size() * sizeof(T));
  return buf;
}

inline uint16_t floatToBfloat16(float x) {
  if (std::isnan(x)) return 0x7FC0u;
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

inline uint32_t fshl32(uint32_t hi, uint32_t lo, uint32_t shift) {
  return (hi << shift) | (lo >> (32u - shift));
}

inline uint32_t loadU32(const uint8_t *p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

// Exact FP64 CPU reference for one rate-4 576-element trellis chunk (used by saturated moe_dn stress test).
double trellisChunkR4DotCpu(const uint8_t *chunk, uint32_t lane, const __fp16 *xChunk, const __fp16 *cb) {
  double acc = 0.0;
  auto emitWord = [&](uint32_t hi, uint32_t lo, uint32_t xBase) {
    const uint16_t s[8] = {
        static_cast<uint16_t>(fshl32(hi, lo, 4u)),  static_cast<uint16_t>(fshl32(hi, lo, 8u)),
        static_cast<uint16_t>(fshl32(hi, lo, 12u)), static_cast<uint16_t>(lo >> 16),
        static_cast<uint16_t>(lo >> 12),            static_cast<uint16_t>(lo >> 8),
        static_cast<uint16_t>(lo >> 4),             static_cast<uint16_t>(lo),
    };
    for (uint32_t i = 0; i < 8u; ++i) {
      uint16_t h = static_cast<uint16_t>((s[i] ^ (s[i] >> 8)) * 34997u);
      h = static_cast<uint16_t>((h ^ (h >> 7)) * 56109u);
      const uint16_t u = static_cast<uint16_t>(h ^ (h >> 9));
      const uint16_t idx = static_cast<uint16_t>((u & 0x0FFFu) | ((u >> 2) & 0x3000u));
      double w0 = static_cast<double>(cb[idx * 4u + 0u]), w1 = static_cast<double>(cb[idx * 4u + 1u]);
      double w2 = static_cast<double>(cb[idx * 4u + 2u]), w3 = static_cast<double>(cb[idx * 4u + 3u]);
      if (h & 0x1000u) w2 = -w2;
      if (h & 0x2000u) w3 = -w3;
      const __fp16 *xv = xChunk + (xBase + i) * 4u;
      acc += w0 * static_cast<double>(xv[0]) + w1 * static_cast<double>(xv[1]) +
             w2 * static_cast<double>(xv[2]) + w3 * static_cast<double>(xv[3]);
    }
  };
  uint32_t prev = loadU32(chunk + (256u + lane) * 8u + 4u);
  for (uint32_t g = 0; g < 9u; ++g) {
    const uint32_t a = loadU32(chunk + (g * 32u + lane) * 8u);
    const uint32_t b = loadU32(chunk + (g * 32u + lane) * 8u + 4u);
    emitWord(prev, a, g * 16u);
    emitWord(a, b, g * 16u + 8u);
    prev = b;
  }
  return acc;
}

void runGraph(metal::MetalBackend &backend, const metal::CommandGraph &graph) {
  auto ticket = backend.submitCommandAsync(graph.command());
  static_cast<void>(ticket.wait());
}

void requireClose(const std::vector<float> &got, const std::vector<float> &ref, float tol, const char *label) {
  if (got.size() != ref.size()) throw std::runtime_error(std::string(label) + ": size mismatch");
  float maxErr = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
      throw std::runtime_error(std::string(label) + ": non-finite value at index " + std::to_string(i));
    }
    const float err = std::fabs(got[i] - ref[i]);
    if (err > maxErr) maxErr = err;
  }
  std::printf("  [PASS] %-34s max_err=%.6f (tol=%.4f)\n", label, maxErr, tol);
  if (maxErr > tol) {
    throw std::runtime_error(std::string(label) + ": max_err=" + std::to_string(maxErr) + " > " + std::to_string(tol));
  }
}

void requireCloseRel(const std::vector<float> &got, const std::vector<float> &ref, float absTol, float relTol,
                     const char *label) {
  if (got.size() != ref.size()) throw std::runtime_error(std::string(label) + ": size mismatch");
  float maxRatio = 0.0f;
  float worstAbs = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
      throw std::runtime_error(std::string(label) + ": non-finite value at index " + std::to_string(i));
    }
    const float err = std::fabs(got[i] - ref[i]);
    const float ratio = err / (absTol + relTol * std::fabs(ref[i]));
    if (ratio > maxRatio) {
      maxRatio = ratio;
      worstAbs = err;
    }
  }
  std::printf("  [PASS] %-34s max_ratio=%.4f (worst_abs=%.6f)\n", label, maxRatio, worstAbs);
  if (maxRatio > 1.0f) {
    throw std::runtime_error(std::string(label) + ": exceeded rel/abs tolerance, max_ratio=" + std::to_string(maxRatio));
  }
}

void testR51_2304(metal::MetalBackend &backend) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t rows = 5;
  std::vector<uint16_t> xBf(rows * 2304);
  std::vector<float> xF(rows * 2304), sg(2304);
  for (size_t i = 0; i < xF.size(); ++i) {
    xBf[i] = floatToBfloat16(dist(rng));
    xF[i] = bfloat16ToFloat(xBf[i]);
  }
  for (size_t i = 0; i < 2304; ++i) sg[i] = (rng() & 1) ? 1.0f : -1.0f;
  const std::vector<float> q9 = makeOrthogonalMatrix(9, rng);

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
      std::vector<double> blk(256, 0.0);
      for (uint32_t i = 0; i < 256; ++i) {
        double acc = 0.0;
        for (uint32_t j = 0; j < 9; ++j) acc += static_cast<double>(q9[b * 9 + j]) * sg[j * 256 + i] * xF[r * 2304 + j * 256 + i];
        blk[i] = acc;
      }
      fwht(blk);
      for (uint32_t i = 0; i < 256; ++i) ref[r * 2304 + b * 256 + i] = static_cast<float>(blk[i]);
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
  std::vector<float> xF(rows * 3072), sg(3072);
  std::vector<__fp16> eoraB(32 * 3072);
  for (size_t i = 0; i < xF.size(); ++i) {
    xBf[i] = floatToBfloat16(dist(rng));
    xF[i] = bfloat16ToFloat(xBf[i]);
  }
  for (size_t i = 0; i < 3072; ++i) sg[i] = (rng() & 1) ? 1.0f : -1.0f;
  for (auto &v : eoraB) v = static_cast<__fp16>(dist(rng) * 0.25f);
  const std::vector<float> q3 = makeOrthogonalMatrix(3, rng);

  auto xBuf = upload(backend, xBf, "x3072");
  auto sgBuf = upload(backend, sg, "sg3072");
  auto qBuf = upload(backend, q3, "q3");
  auto outBuf = backend.allocateBuffer(rows * 3072 * sizeof(__fp16), metal::BufferStorage::Shared, "out3072");
  auto eoraBBuf = upload(backend, eoraB, "eoraB3072");
  auto eoraTBuf = backend.allocateBuffer(rows * 32 * sizeof(float), metal::BufferStorage::Shared, "eoraT3072");

  metal::CommandGraph graph;
  Fv51R51Params p{.rows = rows, .width = 3072, .has_eora = 1, .full_stride = 0};
  graph.add("fv51_r51_3072_fused", {xBuf, sgBuf, qBuf, outBuf, eoraBBuf, eoraTBuf}, p, {56, rows, 1}, {128, 1, 1});
  runGraph(backend, graph);

  std::vector<float> ref(rows * 3072, 0.0f), refT(rows * 32, 0.0f);
  for (uint32_t r = 0; r < rows; ++r) {
    std::vector<double> tmp(3072, 0.0);
    for (uint32_t i = 0; i < 3072; ++i) tmp[i] = static_cast<double>(xF[r * 3072 + i]) * sg[i];
    for (uint32_t b = 0; b < 3; ++b) {
      for (uint32_t h = 0; h < 8; ++h) {
        std::vector<double> v(128);
        for (uint32_t j = 0; j < 128; ++j) v[j] = tmp[(b * 8 + h) * 128 + j];
        fwht(v);
        for (uint32_t j = 0; j < 128; ++j) tmp[(b * 8 + h) * 128 + j] = v[j];
      }
      for (uint32_t j = 0; j < 128; ++j) {
        std::vector<double> v(8);
        for (uint32_t h = 0; h < 8; ++h) v[h] = tmp[(b * 8 + h) * 128 + j];
        fwht(v);
        for (uint32_t h = 0; h < 8; ++h) tmp[(b * 8 + h) * 128 + j] = v[h];
      }
    }
    for (uint32_t b = 0; b < 3; ++b) {
      for (uint32_t i = 0; i < 1024; ++i) {
        double acc = 0.0;
        for (uint32_t k = 0; k < 3; ++k) acc += static_cast<double>(q3[b * 3 + k]) * tmp[k * 1024 + i];
        ref[r * 3072 + b * 1024 + i] = static_cast<float>(acc);
      }
    }
    for (uint32_t rk = 0; rk < 32; ++rk) {
      double acc = 0.0;
      for (uint32_t i = 0; i < 3072; ++i) acc += static_cast<double>(eoraB[rk * 3072 + i]) * xF[r * 3072 + i];
      refT[r * 32 + rk] = static_cast<float>(acc);
    }
  }
  std::vector<float> got(rows * 3072);
  const auto *outPtr = static_cast<const __fp16 *>(outBuf.contents());
  for (size_t i = 0; i < got.size(); ++i) got[i] = static_cast<float>(outPtr[i]);
  requireClose(got, ref, 1e-2f, "fv51_r51_3072_fused");
  const auto *tPtr = static_cast<const float *>(eoraTBuf.contents());
  requireClose(std::vector<float>(tPtr, tPtr + rows * 32), refT, 1e-3f, "fv51_r51_3072_fused eora_b");
}

void testR51HalfClamp(metal::MetalBackend &backend) {
  std::mt19937 rng(45);
  std::vector<uint16_t> x2304(2304u), x3072(3072u);
  const float vals[6] = {1e5f, -1e5f, 1e6f, -1e6f, 0.0f, 1e-30f};
  for (uint32_t i = 0; i < 2304u; ++i) x2304[i] = floatToBfloat16(vals[i % 6u]);
  for (uint32_t i = 0; i < 3072u; ++i) x3072[i] = floatToBfloat16(vals[(i + 1u) % 6u]);
  std::vector<float> sg(3072u);
  for (uint32_t i = 0; i < 3072u; ++i) sg[i] = (rng() & 1u) ? 1.0f : -1.0f;
  const std::vector<float> q9 = makeOrthogonalMatrix(9, rng);
  const std::vector<float> q3 = makeOrthogonalMatrix(3, rng);

  auto x2Buf = upload(backend, x2304, "x2_big"), x3Buf = upload(backend, x3072, "x3_big");
  auto sgBuf = upload(backend, sg, "sg_big"), q9Buf = upload(backend, q9, "q9_big"), q3Buf = upload(backend, q3, "q3_big");
  auto out2Buf = backend.allocateBuffer(2304u * sizeof(__fp16), metal::BufferStorage::Shared, "o2_big");
  auto out3Buf = backend.allocateBuffer(3072u * sizeof(__fp16), metal::BufferStorage::Shared, "o3_big");
  auto dummyBuf = backend.allocateBuffer(32u * sizeof(float), metal::BufferStorage::Shared, "dummy_big");

  metal::CommandGraph g;
  g.add("fv51_r51_rotate_2304", {x2Buf, sgBuf, q9Buf, out2Buf}, Fv51R51Params{.rows = 1, .width = 2304}, {9, 1, 1}, {256, 1, 1});
  g.add("fv51_r51_3072_fused", {x3Buf, sgBuf, q3Buf, out3Buf, dummyBuf, dummyBuf}, Fv51R51Params{.rows = 1, .width = 3072}, {24, 1, 1}, {128, 1, 1});
  runGraph(backend, g);

  const auto *o2 = static_cast<const __fp16 *>(out2Buf.contents());
  const auto *o3 = static_cast<const __fp16 *>(out3Buf.contents());
  for (uint32_t i = 0; i < 2304u; ++i) {
    if (!std::isfinite(static_cast<float>(o2[i]))) throw std::runtime_error("fv51_r51_rotate_2304 emitted Inf/NaN");
  }
  for (uint32_t i = 0; i < 3072u; ++i) {
    if (!std::isfinite(static_cast<float>(o3[i]))) throw std::runtime_error("fv51_r51_3072_fused emitted Inf/NaN");
  }
  std::printf("  [PASS] fv51_r51 half clamp finite (dense Q + extreme)\n");
}

void testEmbedAllTiers(metal::MetalBackend &backend) {
  std::mt19937 rng(55);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t vocabSize = 8;
  // Tokens: 0=tier0(Q4), 1=tier1(Q3), 2=tier2(trellis), 3=tier3(FP32), 4=tier0(large scale), 999=OOB->tok 0.
  const std::vector<uint8_t> tierOfTok = {0, 1, 2, 3, 0, 1, 2, 3};
  const std::vector<uint32_t> rowOfTok = {0, 0, 0, 0, 1, 1, 1, 1};
  const std::vector<uint32_t> tokens = {0, 1, 2, 3, 4, 999};
  const uint32_t rows = static_cast<uint32_t>(tokens.size());

  std::vector<uint8_t> q4Q(2 * 1152), q3Q(2 * 864);
  std::vector<__fp16> q4Sc(2 * 18), q3Sc(2 * 18);
  std::vector<float> t0W(2 * 2304), embedSg(2304);
  std::vector<int8_t> vocabLut(1024 * 4);
  for (auto &b : q4Q) b = static_cast<uint8_t>(rng() & 0xFF);
  for (size_t i = 0; i < q4Sc.size(); ++i) q4Sc[i] = static_cast<__fp16>((i >= 18) ? 200.0f : (0.1f + std::fabs(dist(rng))));
  for (auto &b : q3Q) b = static_cast<uint8_t>(rng() & 0xFF);
  for (auto &s : q3Sc) s = static_cast<__fp16>(0.1f + std::fabs(dist(rng)));
  for (auto &w : t0W) w = dist(rng) * 10.0f;
  for (auto &lv : vocabLut) lv = static_cast<int8_t>((static_cast<int>(rng() % 255) - 127));
  for (size_t i = 0; i < 2304; ++i) embedSg[i] = (rng() & 1u) ? 1.0f : -1.0f;
  const std::vector<float> embedQ9 = makeOrthogonalMatrix(9, rng);

  auto tierBuf = upload(backend, tierOfTok, "emb_tier"), rowBuf = upload(backend, rowOfTok, "emb_row");
  auto q4QBuf = upload(backend, q4Q, "emb_q4q"), q4ScBuf = upload(backend, q4Sc, "emb_q4sc");
  auto q3QBuf = upload(backend, q3Q, "emb_q3q"), q3ScBuf = upload(backend, q3Sc, "emb_q3sc");
  auto t0WBuf = upload(backend, t0W, "emb_t0w"), sgBuf = upload(backend, embedSg, "emb_sg");
  auto q9Buf = upload(backend, embedQ9, "emb_q9"), lutBuf = upload(backend, vocabLut, "emb_lut");
  auto tokBuf = upload(backend, tokens, "emb_toks");
  auto outBuf = backend.allocateBuffer(rows * 2304 * sizeof(uint16_t), metal::BufferStorage::Shared, "emb_out");

  // Exercise tail_r = 2 (tightest sh_bits[4][152] bound, pad=8), 7 (Neutrino-2 default), and 8.
  for (const uint32_t tailR : {2u, 7u, 8u}) {
    std::vector<uint8_t> tailP(2 * 4 * 18 * tailR);
    std::vector<__fp16> tailAl = {static_cast<__fp16>(0.75f), static_cast<__fp16>(12.0f)};
    for (auto &b : tailP) b = static_cast<uint8_t>(rng() & 0xFF);
    auto tailPBuf = upload(backend, tailP, "emb_tailp"), tailAlBuf = upload(backend, tailAl, "emb_tailal");

    Fv51EmbedParams p{.rows = rows, .vocab_size = vocabSize, .tail_r = tailR, ._pad = 0};
    metal::CommandGraph g;
    g.add("fv51_embed",
          {tierBuf, rowBuf, q4QBuf, q4ScBuf, q3QBuf, q3ScBuf, tailPBuf, tailAlBuf, t0WBuf, sgBuf, q9Buf, lutBuf, tokBuf, outBuf},
          p, {rows, 1, 1}, {256, 1, 1});
    runGraph(backend, g);

    std::vector<float> ref(rows * 2304, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
      uint32_t tok = tokens[r];
      if (tok >= vocabSize) tok = 0u;
      const uint8_t tier = tierOfTok[tok];
      const uint32_t trow = rowOfTok[tok];
      if (tier == 3u) {
        for (uint32_t i = 0; i < 2304u; ++i) ref[r * 2304u + i] = t0W[trow * 2304u + i];
        continue;
      }
      std::vector<double> vals(2304, 0.0);
      if (tier == 0u) {
        for (uint32_t i = 0; i < 2304u; ++i) {
          const uint8_t byte = q4Q[trow * 1152u + (i >> 1)];
          const uint32_t q = ((i & 1u) == 0u) ? (byte & 0xFu) : (byte >> 4);
          vals[i] = static_cast<double>(kEmbedNf4[q]) * static_cast<double>(q4Sc[trow * 18u + (i >> 7)]);
        }
      } else if (tier == 1u) {
        for (uint32_t i = 0; i < 2304u; ++i) {
          const uint32_t grp = i >> 7, oct = (i >> 3) & 15u, bo = trow * 864u + grp * 48u + oct * 3u;
          const uint32_t word = uint32_t{q3Q[bo]} | (uint32_t{q3Q[bo + 1u]} << 8) | (uint32_t{q3Q[bo + 2u]} << 16);
          vals[i] = static_cast<double>(kEmbedNf3[(word >> ((i & 7u) * 3u)) & 7u]) * static_cast<double>(q3Sc[trow * 18u + grp]);
        }
      } else {
        const uint32_t pad = (tailR + 15u) / tailR;
        const uint64_t mask = (1ull << tailR) - 1ull;
        uint16_t bits[4][152] = {};
        for (uint32_t ch = 0; ch < 4u; ++ch) {
          for (uint32_t g18 = 0; g18 < 18u; ++g18) {
            const uint8_t *src = tailP.data() + ((trow * 4u + ch) * 18u + g18) * tailR;
            uint64_t acc = 0;
            for (uint32_t k = 0; k < tailR; ++k) acc = (acc << 8) | src[k];
            for (uint32_t k = 0; k < 8u; ++k) bits[ch][pad + g18 * 8u + k] = static_cast<uint16_t>((acc >> ((7u - k) * tailR)) & mask);
          }
          for (uint32_t k = 0; k < pad; ++k) bits[ch][k] = bits[ch][144u + k];
        }
        const double al = static_cast<double>(tailAl[trow]);
        for (uint32_t ch = 0; ch < 4u; ++ch) {
          for (uint32_t j = 0; j < 144u; ++j) {
            uint32_t state = 0;
            for (uint32_t k = 0; k < pad; ++k) state = (state << tailR) | bits[ch][j + k + 1u];
            uint32_t h = (state ^ ((state >> 8) & 0xFFu)) * 34997u;
            h = (h ^ ((h >> 7) & 0x1FFu)) * 56109u;
            const uint32_t idx = ((h >> 9) & 0x7Fu) ^ (h & 0x3FFu), signs = (h >> 10) & 0xFu, rot = (h >> 14) & 3u;
            for (uint32_t lane4 = 0; lane4 < 4u; ++lane4) {
              double fv = static_cast<double>(vocabLut[idx * 4u + ((lane4 + rot) & 3u)]) * kEmbedTailScale;
              if (signs & (1u << lane4)) fv = -fv;
              vals[ch * 576u + j * 4u + lane4] = fv * al;
            }
          }
        }
      }
      for (uint32_t b = 0; b < 9u; ++b) {
        std::vector<double> blk(256, 0.0);
        for (uint32_t t = 0; t < 256u; ++t) {
          for (uint32_t j = 0; j < 9u; ++j) blk[t] += static_cast<double>(embedQ9[j * 9u + b]) * vals[j * 256u + t];
        }
        fwht(blk);
        for (uint32_t t = 0; t < 256u; ++t) ref[r * 2304u + b * 256u + t] = static_cast<float>(blk[t] * embedSg[b * 256u + t]);
      }
    }
    const auto *gotP = static_cast<const uint16_t *>(outBuf.contents());
    std::vector<float> got(rows * 2304);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bfloat16ToFloat(gotP[i]);
    const std::string lbl = "fv51_embed all tiers (tail_r=" + std::to_string(tailR) + ")";
    requireCloseRel(got, ref, 1e-2f, 1e-2f, lbl.c_str());
  }
}

void testNf4AndNf5(metal::MetalBackend &backend) {
  std::mt19937 rng(100);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  const uint32_t rows = 5;

  // NF4-g128 o_proj (inCols=3072, outCols=64 -> 2 blocks x 24 groups) with EoRA enabled and large-scale row 4.
  {
    const uint32_t inCols = 3072, outCols = 64, g4 = inCols / 128;
    std::vector<__fp16> xH(rows * inCols);
    for (size_t i = 0; i < xH.size(); ++i) xH[i] = static_cast<__fp16>(dist(rng) * ((i / inCols == 4) ? 12.0f : 1.0f));
    std::vector<uint8_t> pay4((outCols / 32) * g4 * 128 * 16);
    std::vector<__fp16> sc4((outCols / 32) * g4 * 32), eoraA((outCols / 32) * 256 * 4);
    std::vector<float> eoraT(rows * 32);
    for (auto &b : pay4) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto &s : sc4) s = static_cast<__fp16>(0.05f + 0.1f * std::fabs(dist(rng)));
    for (auto &v : eoraA) v = static_cast<__fp16>(dist(rng) * 0.25f);
    for (auto &v : eoraT) v = dist(rng) * 2.0f;

    auto xBuf = upload(backend, xH, "x3072"), p4Buf = upload(backend, pay4, "pay4"), s4Buf = upload(backend, sc4, "sc4");
    auto eaBuf = upload(backend, eoraA, "o_ea"), etBuf = upload(backend, eoraT, "o_et");
    auto o1Buf = backend.allocateBuffer(rows * outCols * sizeof(uint16_t), metal::BufferStorage::Shared, "o4_1");
    auto omBuf = backend.allocateBuffer(rows * outCols * sizeof(uint16_t), metal::BufferStorage::Shared, "o4_m");

    Fv51LinearParams lp{.rows = rows, .out_cols = outCols, .in_cols = inCols, .out_stride = outCols, .out_offset = 0, .has_eora = 1};
    metal::CommandGraph g;
    g.add("fv51_nf4_g128_o", {p4Buf, s4Buf, xBuf, o1Buf, eaBuf, etBuf}, lp, {outCols / 32, rows, 1}, {256, 1, 1});
    g.add("fv51_nf4_g128_o_m", {p4Buf, s4Buf, xBuf, omBuf, eaBuf, etBuf}, lp, {outCols / 32, (rows + 3) / 4, 1}, {256, 1, 1});
    runGraph(backend, g);

    std::vector<float> ref4(rows * outCols, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t rb = 0; rb < outCols / 32; ++rb) {
        for (uint32_t lane = 0; lane < 32; ++lane) {
          double acc = 0.0;
          for (uint32_t grp = 0; grp < g4; ++grp) {
            const size_t ig = rb * g4 + grp;
            const double scale = static_cast<double>(sc4[ig * 32 + lane]);
            double gacc = 0.0;
            for (uint32_t k = 0; k < 4; ++k) {
              const uint8_t *wp = pay4.data() + ((ig * 128 + k * 32 + lane) * 16);
              for (uint32_t b = 0; b < 16; ++b) {
                const uint32_t xi = grp * 128 + k * 32 + b * 2;
                gacc += kNf4[wp[b] & 15] * static_cast<double>(xH[r * inCols + xi]);
                gacc += kNf4[wp[b] >> 4] * static_cast<double>(xH[r * inCols + xi + 1]);
              }
            }
            acc += gacc * scale;
          }
          for (uint32_t k = 0; k < 8; ++k) {
            for (uint32_t j = 0; j < 4; ++j) {
              acc += static_cast<double>(eoraA[(rb * 256 + k * 32 + lane) * 4 + j]) * eoraT[r * 32 + k * 4 + j];
            }
          }
          ref4[r * outCols + rb * 32 + lane] = static_cast<float>(acc);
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
    requireCloseRel(got1, ref4, 0.08f, 1.5e-2f, "fv51_nf4_g128_o + EoRA");
    requireCloseRel(gotm, ref4, 0.08f, 1.5e-2f, "fv51_nf4_g128_o_m + EoRA (r=5)");
  }

  // NF5-g64 K projection (inCols=2304, outCols=1024 -> 32 blocks x 36 groups, large-scale row 4)
  {
    const uint32_t inCols = 2304, outCols = 1024, g5 = inCols / 64;
    std::vector<__fp16> xH(rows * inCols);
    for (size_t i = 0; i < xH.size(); ++i) xH[i] = static_cast<__fp16>(dist(rng) * ((i / inCols == 4) ? 12.0f : 1.0f));
    std::vector<uint8_t> pay5((outCols / 32) * g5 * 1280);
    std::vector<__fp16> sc5((outCols / 32) * g5 * 32);
    for (auto &b : pay5) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto &s : sc5) s = static_cast<__fp16>(0.05f + 0.1f * std::fabs(dist(rng)));

    auto xBuf = upload(backend, xH, "x2304"), p5Buf = upload(backend, pay5, "pay5"), s5Buf = upload(backend, sc5, "sc5");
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
          double acc = 0.0;
          for (uint32_t grp = 0; grp < g5; ++grp) {
            const size_t ig = rb * g5 + grp;
            const double scale = static_cast<double>(sc5[ig * 32 + lane]);
            const uint8_t *gp = pay5.data() + ig * 1280;
            uint32_t lo[8], hi[2];
            std::memcpy(lo, gp + lane * 16, 16);
            std::memcpy(lo + 4, gp + 512 + lane * 16, 16);
            std::memcpy(hi, gp + 1024 + lane * 8, 8);
            double gacc = 0.0;
            for (uint32_t k = 0; k < 8; ++k) {
              const uint32_t lw = lo[k], hw = hi[k >> 2] >> ((k & 3u) * 8u);
              for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t q = ((lw >> (j * 4)) & 15u) | (((hw >> j) & 1u) << 4);
                gacc += kNf5[q] * static_cast<double>(xH[r * inCols + grp * 64 + k * 8 + j]);
              }
            }
            acc += gacc * scale;
          }
          ref5[r * outCols + rb * 32 + lane] = static_cast<float>(acc);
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
    requireCloseRel(got1, ref5, 0.08f, 1.5e-2f, "fv51_attn_kv_nf5");
    requireCloseRel(gotm, ref5, 0.08f, 1.5e-2f, "fv51_attn_kv_nf5_m (r=5)");
  }
}

void testMoeIndirectGrouping(metal::MetalBackend &backend) {
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  const uint32_t rows = 4, routesPerRow = 8, totalRoutes = rows * routesPerRow, experts = 128;

  std::vector<__fp16> cb(16384 * 4);
  for (auto &v : cb) v = static_cast<__fp16>(dist(rng));

  // Synthetic experts covering all trellis rates r=4..8 with shared + singleton routes.
  std::vector<uint32_t> selected(totalRoutes), routeRows(totalRoutes);
  for (uint32_t i = 0; i < totalRoutes; ++i) {
    selected[i] = i % 5;
    routeRows[i] = i;
  }

  std::vector<uint32_t> meta(experts * 4, 0u);
  std::vector<uint8_t> guPay, dnPay;
  for (uint32_t e = 0; e < 5; ++e) {
    const uint32_t r = 4u + e;
    const uint32_t guOff = static_cast<uint32_t>(guPay.size()), dnOff = static_cast<uint32_t>(dnPay.size());
    meta[e * 4 + 0] = r;
    meta[e * 4 + 1] = r;
    meta[e * 4 + 2] = guOff;
    meta[e * 4 + 3] = dnOff;
    guPay.resize(guOff + 72ull * 4ull * r * 576ull);
    dnPay.resize(dnOff + 72ull * 2ull * r * 576ull);
    for (size_t i = guOff; i < guPay.size(); ++i) guPay[i] = static_cast<uint8_t>(rng() & 0xFF);
    for (size_t i = dnOff; i < dnPay.size(); ++i) dnPay[i] = static_cast<uint8_t>(rng() & 0xFF);
  }
  std::vector<__fp16> guAl(experts * 2304, static_cast<__fp16>(0.1f)), dnAl(experts * 2304, static_cast<__fp16>(0.1f));
  std::vector<__fp16> xRot(rows * 2304), dnRot(totalRoutes * 1152);
  for (auto &v : xRot) v = static_cast<__fp16>(dist(rng));
  for (auto &v : dnRot) v = static_cast<__fp16>(dist(rng));

  auto cbBuf = upload(backend, cb, "cb"), selBuf = upload(backend, selected, "sel");
  auto rrBuf = upload(backend, routeRows, "rr"), metaBuf = upload(backend, meta, "meta");
  auto guPayBuf = upload(backend, guPay, "guPay"), dnPayBuf = upload(backend, dnPay, "dnPay");
  auto guAlBuf = upload(backend, guAl, "guAl"), dnAlBuf = upload(backend, dnAl, "dnAl");
  auto xRotBuf = upload(backend, xRot, "xRot"), dnRotBuf = upload(backend, dnRot, "dnRot");

  auto tilesBuf = backend.allocateBuffer((2ull + totalRoutes * 2ull) * 4ull * sizeof(uint32_t), metal::BufferStorage::Shared, "moeTiles");
  auto guRefBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(float), metal::BufferStorage::Shared, "guRef");
  auto guGotBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(float), metal::BufferStorage::Shared, "guGot");
  auto dnRefBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(uint16_t), metal::BufferStorage::Shared, "dnRef");
  auto dnGotBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(uint16_t), metal::BufferStorage::Shared, "dnGot");

  Fv51MoeParams gp{.rows = rows, .routes_per_row = routesPerRow, .out_cols = 2304, .in_cols = 2304};
  Fv51MoeParams dp{.rows = rows, .routes_per_row = routesPerRow, .out_cols = 2304, .in_cols = 1152};
  const metal::IndirectGrid grid1{tilesBuf, 0}, grid2{tilesBuf, 16};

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

void testMoeSwigluR51AndDownOverflow(metal::MetalBackend &backend) {
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
  const uint32_t rows = 1, routesPerRow = 4, totalRoutes = rows * routesPerRow;

  // Route 0: normal; Route 1: wide sweep (+-1e6, +-400, subnormals, 0) exercising fast-math tanh overflow;
  // Route 2: all +1e6; Route 3: all -1e6 (exercises sigmoid underflow to 0).
  std::vector<float> gu(totalRoutes * 2304u, 0.0f);
  const float extremes[9] = {-1e6f, -400.0f, -100.0f, -1e-30f, 0.0f, 1e-30f, 100.0f, 400.0f, 1e6f};
  for (uint32_t i = 0; i < 1152u; ++i) {
    gu[0u * 2304u + i] = dist(rng);
    gu[0u * 2304u + 1152u + i] = dist(rng);
    gu[1u * 2304u + i] = extremes[i % 9u];
    gu[1u * 2304u + 1152u + i] = extremes[(i * 4u + 1u) % 9u];
    gu[2u * 2304u + i] = 1e6f;
    gu[2u * 2304u + 1152u + i] = 1e6f;
    gu[3u * 2304u + i] = -1e6f;
    gu[3u * 2304u + 1152u + i] = -1e6f;
  }
  std::vector<float> sg(1152u);
  for (uint32_t i = 0; i < 1152u; ++i) sg[i] = (rng() & 1u) ? 1.0f : -1.0f;
  const std::vector<float> q9 = makeOrthogonalMatrix(9, rng);

  auto guBuf = upload(backend, gu, "swiglu_gu"), sgBuf = upload(backend, sg, "swiglu_sg"), qBuf = upload(backend, q9, "swiglu_q9");
  auto dnRotBuf = backend.allocateBuffer(totalRoutes * 1152u * sizeof(__fp16), metal::BufferStorage::Shared, "dn_rot");

  Fv51MoeParams p{.rows = rows, .routes_per_row = routesPerRow, .out_cols = 2304, .in_cols = 1152};
  {
    metal::CommandGraph g;
    g.add("fv51_moe_swiglu_r51", {guBuf, sgBuf, qBuf, dnRotBuf}, p, {9, totalRoutes, 1}, {128, 1, 1});
    runGraph(backend, g);
  }

  std::vector<float> ref(totalRoutes * 1152u, 0.0f);
  for (uint32_t rt = 0; rt < totalRoutes; ++rt) {
    std::vector<double> act(1152u);
    for (uint32_t i = 0; i < 1152u; ++i) {
      const double gv = gu[rt * 2304u + i], uv = gu[rt * 2304u + 1152u + i];
      const double sig = 1.0 / (1.0 + std::exp(-gv));
      act[i] = 4.0 * std::tanh(gv * 0.25) * sig * (25.0 * std::tanh(uv * 0.04));
    }
    for (uint32_t b = 0; b < 9u; ++b) {
      std::vector<double> blk(128u, 0.0);
      for (uint32_t t = 0; t < 128u; ++t) {
        for (uint32_t j = 0; j < 9u; ++j) blk[t] += static_cast<double>(q9[b * 9u + j]) * sg[j * 128u + t] * act[j * 128u + t];
      }
      fwht(blk);
      for (uint32_t t = 0; t < 128u; ++t) ref[rt * 1152u + b * 128u + t] = static_cast<float>(blk[t]);
    }
  }
  const auto *gotH = static_cast<const __fp16 *>(dnRotBuf.contents());
  std::vector<float> got(totalRoutes * 1152u);
  for (size_t i = 0; i < got.size(); ++i) got[i] = static_cast<float>(gotH[i]);
  requireCloseRel(got, ref, 0.5f, 2e-3f, "fv51_moe_swiglu_r51 extreme");

  // Overwrite route 2 with uniform +1200h and use 3.5h codebook (partial sums > 65504, overflows fp16 accumulators)
  // through fv51_moe_dn and fv51_moe_dn_1r/2r, verified against exact FP64 CPU trellis reference.
  std::vector<__fp16> dnRotHost(gotH, gotH + totalRoutes * 1152u);
  for (uint32_t i = 0; i < 1152u; ++i) dnRotHost[2u * 1152u + i] = static_cast<__fp16>(1200.0f);
  std::memcpy(dnRotBuf.contents(), dnRotHost.data(), dnRotHost.size() * sizeof(__fp16));

  std::vector<__fp16> cb(16384u * 4u, static_cast<__fp16>(3.5f)), dnAl(128u * 2304u, static_cast<__fp16>(0.05f));
  std::vector<uint32_t> selected(totalRoutes, 0u), routeRows(totalRoutes), meta(128u * 4u, 0u);
  for (uint32_t i = 0; i < totalRoutes; ++i) routeRows[i] = i;
  meta[0] = meta[1] = 4u;
  std::vector<uint8_t> dnPay(72ull * 2ull * 4ull * 576ull);
  for (auto &b : dnPay) b = static_cast<uint8_t>(rng() & 0xFF);

  auto cbBuf = upload(backend, cb, "cb_big"), selBuf = upload(backend, selected, "sel_big");
  auto rrBuf = upload(backend, routeRows, "rr_big"), metaBuf = upload(backend, meta, "meta_big");
  auto dnPayBuf = upload(backend, dnPay, "dnPay_big"), dnAlBuf = upload(backend, dnAl, "dnAl_big");
  auto tilesBuf = backend.allocateBuffer((2ull + totalRoutes * 2ull) * 4ull * sizeof(uint32_t), metal::BufferStorage::Shared, "tiles_big");
  auto out1Buf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(uint16_t), metal::BufferStorage::Shared, "dn1_big");
  auto out2Buf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(uint16_t), metal::BufferStorage::Shared, "dn2_big");
  const metal::IndirectGrid grid1{tilesBuf, 0}, grid2{tilesBuf, 16};

  metal::CommandGraph g;
  g.add("fv51_moe_dn", {dnPayBuf, dnAlBuf, metaBuf, selBuf, rrBuf, dnRotBuf, cbBuf, out1Buf}, p, {72, totalRoutes, 1}, {64, 1, 1});
  g.add("fv51_moe_group_tiles", {selBuf, tilesBuf}, p, {1, 1, 1}, {128, 1, 1});
  g.add("fv51_moe_dn_1r", {dnPayBuf, dnAlBuf, metaBuf, tilesBuf, rrBuf, dnRotBuf, cbBuf, out2Buf}, p, {72, totalRoutes, 1}, grid1, {64, 1, 1});
  g.add("fv51_moe_dn_2r", {dnPayBuf, dnAlBuf, metaBuf, tilesBuf, rrBuf, dnRotBuf, cbBuf, out2Buf}, p, {72, totalRoutes / 2, 1}, grid2, {64, 1, 1});
  runGraph(backend, g);

  const auto *o1 = static_cast<const uint16_t *>(out1Buf.contents()), *o2 = static_cast<const uint16_t *>(out2Buf.contents());
  std::vector<float> v1(totalRoutes * 2304ull), v2(totalRoutes * 2304ull);
  for (size_t i = 0; i < v1.size(); ++i) {
    v1[i] = bfloat16ToFloat(o1[i]);
    v2[i] = bfloat16ToFloat(o2[i]);
  }
  requireCloseRel(v2, v1, 1e-2f, 1e-2f, "fv51_moe_dn saturated 1r==2r");

  std::vector<float> cpuDn, gpuDn1, gpuDn2;
  for (uint32_t rt = 0; rt < totalRoutes; ++rt) {
    for (const uint32_t rb : {0u, 35u, 71u}) {
      for (uint32_t lane = 0; lane < 32u; ++lane) {
        const uint32_t col = rb * 32u + lane;
        double sum = 0.0;
        for (uint32_t sg = 0; sg < 2u; ++sg) {
          const uint8_t *chunk = dnPay.data() + (size_t{rb} * 2u + sg) * 4u * 576u;
          sum += trellisChunkR4DotCpu(chunk, lane, dnRotHost.data() + rt * 1152u + sg * 576u, cb.data());
        }
        cpuDn.push_back(static_cast<float>(sum * static_cast<double>(dnAl[col]) * kTrellisScale));
        gpuDn1.push_back(v1[rt * 2304u + col]);
        gpuDn2.push_back(v2[rt * 2304u + col]);
      }
    }
  }
  requireCloseRel(gpuDn1, cpuDn, 1e-1f, 1e-2f, "fv51_moe_dn saturated CPU ref");
  requireCloseRel(gpuDn2, cpuDn, 1e-1f, 1e-2f, "fv51_moe_dn_2r saturated CPU ref");
}

void testMoeTopkRouteEdgeCases(metal::MetalBackend &backend) {
  const uint32_t rows = 4;
  std::vector<float> scores(rows * 128u, 0.0f), bias(128u, 0.0f);
  for (uint32_t e = 0; e < 128u; ++e) {
    bias[e] = 0.001f * static_cast<float>(e);
    scores[0u * 128u + e] = -2.0f + 0.04f * static_cast<float>(e);
    scores[1u * 128u + e] = (e < 8u) ? 1e6f : -1e6f;
    scores[2u * 128u + e] = (e == 0u) ? std::numeric_limits<float>::quiet_NaN() : static_cast<float>(e) * 0.01f;
    scores[3u * 128u + e] = std::numeric_limits<float>::quiet_NaN();
  }
  auto scBuf = upload(backend, scores, "route_scores"), biasBuf = upload(backend, bias, "route_bias");
  auto selBuf = backend.allocateBuffer(rows * 8u * sizeof(uint32_t), metal::BufferStorage::Shared, "route_sel");
  auto wtBuf = backend.allocateBuffer(rows * 8u * sizeof(float), metal::BufferStorage::Shared, "route_wt");
  auto rrBuf = backend.allocateBuffer(rows * 8u * sizeof(uint32_t), metal::BufferStorage::Shared, "route_rr");

  Fv51MoeParams p{.rows = rows, .routes_per_row = 8u, .out_cols = 2304u, .in_cols = 2304u};
  metal::CommandGraph g;
  g.add("fv51_moe_topk_route", {scBuf, biasBuf, selBuf, wtBuf, rrBuf}, p, {rows, 1, 1}, {128, 1, 1});
  runGraph(backend, g);

  const auto *sel = static_cast<const uint32_t *>(selBuf.contents());
  const auto *wt = static_cast<const float *>(wtBuf.contents());
  double denom0 = 0.0, sig0[8];
  for (uint32_t k = 0; k < 8u; ++k) {
    sig0[k] = 1.0 / (1.0 + std::exp(-static_cast<double>(scores[127u - k])));
    denom0 += sig0[k];
  }
  for (uint32_t k = 0; k < 8u; ++k) {
    const float refW = static_cast<float>((sig0[k] / (denom0 + 1e-20)) * 8.0);
    if (sel[k] != 127u - k || std::fabs(wt[k] - refW) > 1e-4f) {
      throw std::runtime_error("fv51_moe_topk_route failed on normal row 0");
    }
    if (sel[1u * 8u + k] >= 8u || !std::isfinite(wt[1u * 8u + k]) || std::fabs(wt[1u * 8u + k] - 1.0f) > 1e-4f) {
      throw std::runtime_error("fv51_moe_topk_route failed on extreme +-1e6 logits");
    }
    if (sel[2u * 8u + k] != 127u - k || !std::isfinite(wt[2u * 8u + k])) {
      throw std::runtime_error("fv51_moe_topk_route failed when slot 0 is NaN");
    }
    if (sel[3u * 8u + k] >= 128u) {
      throw std::runtime_error("fv51_moe_topk_route produced out-of-bounds expert index on all-NaN row");
    }
  }
  std::printf("  [PASS] fv51_moe_topk_route normal+extreme+NaN\n");
}

void testLmHeadT0AndMask(metal::MetalBackend &backend) {
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  const uint32_t rows = 5, n0 = 16, nt = 64, vocabTokens = n0 + nt, vocabStride = 128;

  std::vector<__fp16> t0W(n0 * 2304);
  for (auto &v : t0W) v = static_cast<__fp16>(dist(rng));
  std::vector<uint16_t> xBf(rows * 2304);
  for (auto &v : xBf) v = floatToBfloat16(dist(rng));
  std::vector<uint32_t> perm(vocabTokens);
  for (uint32_t i = 0; i < vocabTokens; ++i) perm[i] = vocabTokens - 1 - i;

  auto wBuf = upload(backend, t0W, "t0W"), xBuf = upload(backend, xBf, "x"), pBuf = upload(backend, perm, "perm");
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

  const auto *l1 = static_cast<const float *>(l1Buf.contents()), *lm = static_cast<const float *>(lmBuf.contents());
  std::vector<float> refT0, gotT0;
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t i = 0; i < n0; ++i) {
      const uint32_t tok = perm[nt + i];
      refT0.push_back(l1[r * vocabStride + tok]);
      gotT0.push_back(lm[r * vocabStride + tok]);
    }
    for (uint32_t i = 0; i < nt; ++i) {
      if (lm[r * vocabStride + perm[i]] != -INFINITY) {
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
  expectReject("invalid embed tail_r=1",
               makeFv51(R"({"format":"fermion_v51_mac_v1","embed_meta":{"tail_r":1},"entries":[]})"));
  expectReject("invalid embed tail_r=9",
               makeFv51(R"({"format":"fermion_v51_mac_v1","embed_meta":{"tail_r":9},"entries":[]})"));
  expectReject("invalid attn_bits=6",
               makeFv51(R"({"format":"fermion_v51_mac_v1","embed_meta":{"tail_r":7},"attn_bits":{"L00.k":6},"entries":[]})"));
  expectReject("mismatched head_meta tier sum",
               makeFv51(R"({"format":"fermion_v51_mac_v1","embed_meta":{"tail_r":7},"head_meta":{"n4":32,"n3":32,"nt":32,"n0":1},"entries":[]})"));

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
  testR51HalfClamp(backend);
  testEmbedAllTiers(backend);
  testNf4AndNf5(backend);
  testMoeIndirectGrouping(backend);
  testMoeSwigluR51AndDownOverflow(backend);
  testMoeTopkRouteEdgeCases(backend);
  testLmHeadT0AndMask(backend);
  testMalformedFv51Files(backend);
  testModelDescriptorFv51();
  std::printf("ALL FV51 TESTS PASSED!\n");
  return 0;
}
