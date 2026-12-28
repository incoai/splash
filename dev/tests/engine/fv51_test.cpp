#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Fv51.h"
#include "metal/abi/MoE.h"
#include "metal/abi/ShortConvolution.h"
#include "metal/abi/VerifyTree.h"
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

  auto tilesBuf = backend.allocateBuffer((4ull + totalRoutes * 4ull) * 4ull * sizeof(uint32_t), metal::BufferStorage::Shared, "moeTiles");
  auto sortedBuf = backend.allocateBuffer(totalRoutes * sizeof(uint32_t), metal::BufferStorage::Shared, "sortedRoutes");
  auto sortedXBuf = backend.allocateBuffer((totalRoutes + 128ull) * 2304ull * sizeof(__fp16), metal::BufferStorage::Shared, "sortedXRot");
  auto dnRotPadBuf = backend.allocateBuffer((totalRoutes + 128ull) * 1152ull * sizeof(__fp16), metal::BufferStorage::Shared, "dnRotPad");
  auto guRefBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(float), metal::BufferStorage::Shared, "guRef");
  auto guGotBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(float), metal::BufferStorage::Shared, "guGot");
  auto dnRefBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(uint16_t), metal::BufferStorage::Shared, "dnRef");
  auto dnGotBuf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(uint16_t), metal::BufferStorage::Shared, "dnGot");

  Fv51MoeParams gp{.rows = rows, .routes_per_row = routesPerRow, .out_cols = 2304, .in_cols = 2304};
  Fv51MoeParams dp{.rows = rows, .routes_per_row = routesPerRow, .out_cols = 2304, .in_cols = 1152};
  const metal::IndirectGrid grid1{tilesBuf, 0}, grid2{tilesBuf, 16}, grid32{tilesBuf, 32};

  metal::CommandGraph g;
  g.add("fv51_moe_gu", {guPayBuf, guAlBuf, metaBuf, selBuf, xRotBuf, cbBuf, guRefBuf}, gp, {72, totalRoutes, 1}, {128, 1, 1});
  g.add("fv51_moe_dn", {dnPayBuf, dnAlBuf, metaBuf, selBuf, rrBuf, dnRotBuf, cbBuf, dnRefBuf}, dp, {72, totalRoutes, 1}, {64, 1, 1});
  g.add("fv51_moe_group_tiles_v4_m32", {selBuf, tilesBuf, sortedBuf}, gp, {1, 1, 1}, {128, 1, 1});
  g.add("fv51_moe_gather_sorted_x", {sortedBuf, xRotBuf, sortedXBuf, dnRotPadBuf}, gp, {totalRoutes + 128u, 1, 1}, {128, 1, 1});
  g.add("fv51_moe_gu_1r_v4", {guPayBuf, guAlBuf, metaBuf, tilesBuf, sortedXBuf, cbBuf, guGotBuf}, gp, {72, totalRoutes, 1}, grid1, {128, 1, 1});
  g.add("fv51_moe_gu_2r_v4", {guPayBuf, guAlBuf, metaBuf, tilesBuf, sortedXBuf, cbBuf, guGotBuf}, gp, {72, totalRoutes / 2, 1}, grid2, {128, 1, 1});
  g.add("fv51_moe_gu_mpp32_direct", {guPayBuf, guAlBuf, metaBuf, tilesBuf, sortedXBuf, cbBuf, guGotBuf}, gp, {18, totalRoutes / 4, 1}, grid32, {128, 1, 1});
  runGraph(backend, g);

  const auto *sP = static_cast<const uint32_t *>(sortedBuf.contents());
  const auto *guRef = static_cast<const float *>(guRefBuf.contents());
  const auto *guGot = static_cast<const float *>(guGotBuf.contents());
  std::vector<float> guMapped(totalRoutes * 2304ull);
  auto *dnPadP = static_cast<uint16_t *>(dnRotPadBuf.contents());
  const auto *dnSrcP = reinterpret_cast<const uint16_t *>(dnRot.data());
  for (uint32_t sidx = 0; sidx < totalRoutes; ++sidx) {
    const uint32_t rt = sP[sidx];
    std::memcpy(guMapped.data() + size_t{rt} * 2304u, guGot + size_t{sidx} * 2304u, 2304u * sizeof(float));
    std::memcpy(dnPadP + size_t{sidx} * 1152u, dnSrcP + size_t{rt} * 1152u, 1152u * sizeof(uint16_t));
  }
  requireClose(guMapped, std::vector<float>(guRef, guRef + totalRoutes * 2304ull), 2e-3f, "fv51_moe_gu indirect v4");

  metal::CommandGraph gd;
  gd.add("fv51_moe_dn_1r_v4", {dnPayBuf, dnAlBuf, metaBuf, tilesBuf, sortedBuf, rrBuf, dnRotPadBuf, cbBuf, dnGotBuf}, dp, {72, totalRoutes, 1}, grid1, {64, 1, 1});
  gd.add("fv51_moe_dn_2r_v4", {dnPayBuf, dnAlBuf, metaBuf, tilesBuf, sortedBuf, rrBuf, dnRotPadBuf, cbBuf, dnGotBuf}, dp, {72, totalRoutes / 2, 1}, grid2, {64, 1, 1});
  gd.add("fv51_moe_dn_mpp32_direct", {dnPayBuf, dnAlBuf, metaBuf, tilesBuf, sortedBuf, rrBuf, dnRotPadBuf, cbBuf, dnGotBuf}, dp, {18, totalRoutes / 4, 1}, grid32, {128, 1, 1});
  runGraph(backend, gd);

  const auto *dnRefP = static_cast<const uint16_t *>(dnRefBuf.contents());
  const auto *dnGotP = static_cast<const uint16_t *>(dnGotBuf.contents());
  std::vector<float> dnRef(totalRoutes * 2304ull), dnGot(totalRoutes * 2304ull);
  for (size_t i = 0; i < dnRef.size(); ++i) {
    dnRef[i] = bfloat16ToFloat(dnRefP[i]);
    dnGot[i] = bfloat16ToFloat(dnGotP[i]);
  }
  requireClose(dnGot, dnRef, 1e-2f, "fv51_moe_dn indirect v4");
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
  // through fv51_moe_dn and fv51_moe_dn_mpp32_direct (v4), verified against exact FP64 CPU trellis reference.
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
  auto tilesBuf = backend.allocateBuffer((4ull + totalRoutes * 4ull) * 4ull * sizeof(uint32_t), metal::BufferStorage::Shared, "tiles_big");
  auto sortedBuf = backend.allocateBuffer(totalRoutes * sizeof(uint32_t), metal::BufferStorage::Shared, "sorted_big");
  auto out1Buf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(uint16_t), metal::BufferStorage::Shared, "dn1_big");
  auto out2Buf = backend.allocateBuffer(totalRoutes * 2304ull * sizeof(uint16_t), metal::BufferStorage::Shared, "dn2_big");
  const metal::IndirectGrid grid1{tilesBuf, 0}, grid2{tilesBuf, 16}, grid32{tilesBuf, 32};

  metal::CommandGraph g;
  g.add("fv51_moe_dn", {dnPayBuf, dnAlBuf, metaBuf, selBuf, rrBuf, dnRotBuf, cbBuf, out1Buf}, p, {72, totalRoutes, 1}, {64, 1, 1});
  g.add("fv51_moe_group_tiles_v4_m32", {selBuf, tilesBuf, sortedBuf}, p, {1, 1, 1}, {128, 1, 1});
  g.add("fv51_moe_dn_1r_v4", {dnPayBuf, dnAlBuf, metaBuf, tilesBuf, sortedBuf, rrBuf, dnRotBuf, cbBuf, out2Buf}, p, {72, totalRoutes, 1}, grid1, {64, 1, 1});
  g.add("fv51_moe_dn_2r_v4", {dnPayBuf, dnAlBuf, metaBuf, tilesBuf, sortedBuf, rrBuf, dnRotBuf, cbBuf, out2Buf}, p, {72, totalRoutes / 2, 1}, grid2, {64, 1, 1});
  g.add("fv51_moe_dn_mpp32_direct", {dnPayBuf, dnAlBuf, metaBuf, tilesBuf, sortedBuf, rrBuf, dnRotBuf, cbBuf, out2Buf}, p, {18, totalRoutes / 4, 1}, grid32, {128, 1, 1});
  runGraph(backend, g);

  const auto *o1 = static_cast<const uint16_t *>(out1Buf.contents()), *o2 = static_cast<const uint16_t *>(out2Buf.contents());
  std::vector<float> v1(totalRoutes * 2304ull), v2(totalRoutes * 2304ull);
  for (size_t i = 0; i < v1.size(); ++i) {
    v1[i] = bfloat16ToFloat(o1[i]);
    v2[i] = bfloat16ToFloat(o2[i]);
  }
  requireCloseRel(v2, v1, 1e-2f, 1e-2f, "fv51_moe_dn saturated v4");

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
  requireCloseRel(gpuDn2, cpuDn, 1e-1f, 1e-2f, "fv51_moe_dn_mpp32_direct saturated CPU ref");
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

void testNf4AndNf5Mpp(metal::MetalBackend &backend) {
  std::mt19937 rng(301);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  const uint32_t rowCounts[] = {5u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u, 64u, 128u};
  const uint32_t maxRows = 128u;

  auto cpuNf4 = [&](const std::vector<uint8_t> &pay, const std::vector<__fp16> &sc, const std::vector<__fp16> &xH,
                    uint32_t row, uint32_t rb, uint32_t lane, uint32_t inCols, uint32_t xSlot, uint32_t xRows) {
    const uint32_t g4 = inCols / 128u;
    double acc = 0.0;
    for (uint32_t grp = 0; grp < g4; ++grp) {
      const size_t ig = size_t{rb} * g4 + grp;
      const double scale = static_cast<double>(sc[ig * 32u + lane]);
      double gacc = 0.0;
      for (uint32_t k = 0; k < 4u; ++k) {
        const uint8_t *wp = pay.data() + ((ig * 128u + k * 32u + lane) * 16u);
        for (uint32_t b = 0; b < 16u; ++b) {
          const uint32_t xi = grp * 128u + k * 32u + b * 2u;
          const size_t xOff = (size_t{xSlot} * xRows + row) * inCols + xi;
          gacc += kNf4[wp[b] & 15u] * static_cast<double>(xH[xOff]);
          gacc += kNf4[wp[b] >> 4] * static_cast<double>(xH[xOff + 1u]);
        }
      }
      acc += gacc * scale;
    }
    return acc;
  };

  auto cpuNf5 = [&](const std::vector<uint8_t> &pay, const std::vector<__fp16> &sc, const std::vector<__fp16> &xH,
                    uint32_t row, uint32_t rb, uint32_t lane, uint32_t xSlot, uint32_t xRows) {
    const uint32_t inCols = 2304u, g5 = inCols / 64u;
    double acc = 0.0;
    for (uint32_t grp = 0; grp < g5; ++grp) {
      const size_t ig = size_t{rb} * g5 + grp;
      const double scale = static_cast<double>(sc[ig * 32u + lane]);
      const uint8_t *gp = pay.data() + ig * 1280u;
      uint32_t lo[8], hi[2];
      std::memcpy(lo, gp + lane * 16u, 16u);
      std::memcpy(lo + 4, gp + 512u + lane * 16u, 16u);
      std::memcpy(hi, gp + 1024u + lane * 8u, 8u);
      double gacc = 0.0;
      for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t lw = lo[k], hw = hi[k >> 2] >> ((k & 3u) * 8u);
        for (uint32_t j = 0; j < 8u; ++j) {
          const uint32_t q = ((lw >> (j * 4u)) & 15u) | (((hw >> j) & 1u) << 4u);
          const size_t xOff = (size_t{xSlot} * xRows + row) * inCols + grp * 64u + k * 8u + j;
          gacc += kNf5[q] * static_cast<double>(xH[xOff]);
        }
      }
      acc += gacc * scale;
    }
    return acc;
  };

  auto fillNf4 = [&](uint32_t outCols, uint32_t inCols, std::vector<uint8_t> &pay, std::vector<__fp16> &sc) {
    const uint32_t g4 = inCols / 128u;
    pay.resize(size_t{outCols / 32u} * g4 * 128u * 16u);
    sc.resize(size_t{outCols / 32u} * g4 * 32u);
    for (auto &b : pay) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto &s : sc) s = static_cast<__fp16>(0.05f + 0.1f * std::fabs(dist(rng)));
  };

  auto fillNf5 = [&](uint32_t outCols, uint32_t inCols, std::vector<uint8_t> &pay, std::vector<__fp16> &sc) {
    const uint32_t g5 = inCols / 64u;
    pay.resize(size_t{outCols / 32u} * g5 * 1280u);
    sc.resize(size_t{outCols / 32u} * g5 * 32u);
    for (auto &b : pay) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto &s : sc) s = static_cast<__fp16>(0.05f + 0.1f * std::fabs(dist(rng)));
  };

  // Pre-build Q/OG/REL/K/V NF4 + Q-EoRA weights
  std::vector<uint8_t> qPay, ogPay, relPay, k4Pay, v4Pay, oPay, k5Pay, v5Pay;
  std::vector<__fp16> qSc, ogSc, relSc, k4Sc, v4Sc, oSc, k5Sc, v5Sc;
  fillNf4(3072u, 2304u, qPay, qSc);
  fillNf4(3072u, 2304u, ogPay, ogSc);
  fillNf4(384u, 2304u, relPay, relSc);
  fillNf4(1024u, 2304u, k4Pay, k4Sc);
  fillNf4(1024u, 2304u, v4Pay, v4Sc);
  fillNf4(2304u, 3072u, oPay, oSc);
  fillNf5(1024u, 2304u, k5Pay, k5Sc);
  fillNf5(1024u, 2304u, v5Pay, v5Sc);

  std::vector<__fp16> qEoraA(96u * 256u * 4u), oEoraA(72u * 256u * 4u);
  std::vector<float> eoraT(maxRows * 32u);
  for (auto &v : qEoraA) v = static_cast<__fp16>(dist(rng) * 0.2f);
  for (auto &v : oEoraA) v = static_cast<__fp16>(dist(rng) * 0.2f);
  for (auto &v : eoraT) v = dist(rng) * 2.0f;

  auto qPayB = upload(backend, qPay, "qPay"), qScB = upload(backend, qSc, "qSc");
  auto ogPayB = upload(backend, ogPay, "ogPay"), ogScB = upload(backend, ogSc, "ogSc");
  auto relPayB = upload(backend, relPay, "relPay"), relScB = upload(backend, relSc, "relSc");
  auto k4PayB = upload(backend, k4Pay, "k4Pay"), k4ScB = upload(backend, k4Sc, "k4Sc");
  auto v4PayB = upload(backend, v4Pay, "v4Pay"), v4ScB = upload(backend, v4Sc, "v4Sc");
  auto oPayB = upload(backend, oPay, "oPay"), oScB = upload(backend, oSc, "oSc");
  auto k5PayB = upload(backend, k5Pay, "k5Pay"), k5ScB = upload(backend, k5Sc, "k5Sc");
  auto v5PayB = upload(backend, v5Pay, "v5Pay"), v5ScB = upload(backend, v5Sc, "v5Sc");
  auto qEaB = upload(backend, qEoraA, "qEa"), oEaB = upload(backend, oEoraA, "oEa");

  for (uint32_t rows : rowCounts) {
    // Allocate exact-row buffers so MTL_SHADER_VALIDATION=1 catches any OOB read/write!
    std::vector<__fp16> x2304(size_t{3u} * rows * 2304u);
    std::vector<__fp16> x3072(size_t{rows} * 3072u);
    std::vector<float> et(size_t{rows} * 32u);
    for (size_t i = 0; i < x2304.size(); ++i) x2304[i] = static_cast<__fp16>(dist(rng) * ((i % 2304u == 0u) ? 4.0f : 1.0f));
    for (size_t i = 0; i < x3072.size(); ++i) x3072[i] = static_cast<__fp16>(dist(rng) * ((i % 3072u == 0u) ? 4.0f : 1.0f));
    std::copy_n(eoraT.data(), et.size(), et.data());

    auto x23B = upload(backend, x2304, "x23"), x30B = upload(backend, x3072, "x30"), etB = upload(backend, et, "et");
    constexpr uint32_t fullStride = 6592u;
    auto fullRef = backend.allocateBuffer(size_t{rows} * fullStride * sizeof(uint16_t), metal::BufferStorage::Shared, "fRef");
    auto fullGot = backend.allocateBuffer(size_t{rows} * fullStride * sizeof(uint16_t), metal::BufferStorage::Shared, "fGot");
    auto k4Ref = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "k4Ref");
    auto k4Got = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "k4Got");
    auto v4Ref = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "v4Ref");
    auto v4Got = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "v4Got");
    auto oRef = backend.allocateBuffer(size_t{rows} * 2304u * sizeof(uint16_t), metal::BufferStorage::Shared, "oRef");
    auto oGot = backend.allocateBuffer(size_t{rows} * 2304u * sizeof(uint16_t), metal::BufferStorage::Shared, "oGot");
    auto k5Ref = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "k5Ref");
    auto k5Got = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "k5Got");
    auto v5Ref = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "v5Ref");
    auto v5Got = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "v5Got");
    std::memset(fullRef.contents(), 0, fullRef.allocatedBytes());
    std::memset(fullGot.contents(), 0, fullGot.allocatedBytes());

    const uint32_t rowBatches = (rows + 3u) / 4u;
    const uint32_t rowTiles = (rows + 31u) / 32u;
    Fv51AttnQkvParams qp4{.rows = rows, .full_stride = fullStride, .has_eora = 1u, .include_kv = 3u, .k_bits = 1u, .v_bits = 2u};
    Fv51AttnQkvParams qp5{.rows = rows, .full_stride = fullStride, .has_eora = 0u, .include_kv = 12u, .k_bits = 1u, .v_bits = 2u};
    Fv51LinearParams lp{.rows = rows, .out_cols = 2304u, .in_cols = 3072u, .out_stride = 2304u, .out_offset = 0u, .has_eora = 1u};

    metal::CommandGraph g;
    g.add("fv51_attn_qkv_nf4_m",
          {qPayB, qScB, ogPayB, ogScB, relPayB, relScB, k4PayB, k4ScB, v4PayB, v4ScB, qEaB, etB, x23B, fullRef, k4Ref, v4Ref},
          qp4, {268u, rowBatches, 1}, {96, 1, 1});
    g.add("fv51_attn_qkv_nf4_mpp",
          {qPayB, qScB, ogPayB, ogScB, relPayB, relScB, k4PayB, k4ScB, v4PayB, v4ScB, qEaB, etB, x23B, fullGot, k4Got, v4Got},
          qp4, {67u, rowTiles, 1}, {128, 1, 1});
    g.add("fv51_nf4_g128_o_m", {oPayB, oScB, x30B, oRef, oEaB, etB}, lp, {72u, rowBatches, 1}, {256, 1, 1});
    g.add("fv51_nf4_g128_o_mpp", {oPayB, oScB, x30B, oGot, oEaB, etB}, lp, {18u, rowTiles, 1}, {128, 1, 1});
    g.add("fv51_attn_kv_nf5_m", {k5PayB, k5ScB, v5PayB, v5ScB, x23B, k5Ref, v5Ref}, qp5, {64u, rowBatches, 1}, {192, 1, 1});
    g.add("fv51_attn_kv_nf5_mpp", {k5PayB, k5ScB, v5PayB, v5ScB, x23B, k5Got, v5Got}, qp5, {16u, rowTiles, 1}, {128, 1, 1});
    runGraph(backend, g);

    auto compareBf16 = [&](const metal::MetalBuffer &gotB, const metal::MetalBuffer &refB, size_t count, const std::string &lbl) {
      const auto *gp = static_cast<const uint16_t *>(gotB.contents());
      const auto *rp = static_cast<const uint16_t *>(refB.contents());
      std::vector<float> got(count), ref(count);
      for (size_t i = 0; i < count; ++i) {
        got[i] = bfloat16ToFloat(gp[i]);
        ref[i] = bfloat16ToFloat(rp[i]);
      }
      requireCloseRel(got, ref, 0.08f, 1.5e-2f, lbl.c_str());
    };

    const std::string tag = " (r=" + std::to_string(rows) + ")";
    compareBf16(fullGot, fullRef, size_t{rows} * fullStride, "fv51_attn_qkv_nf4_mpp" + tag);
    compareBf16(k4Got, k4Ref, size_t{rows} * 1024u, "fv51_attn_k_nf4_mpp" + tag);
    compareBf16(v4Got, v4Ref, size_t{rows} * 1024u, "fv51_attn_v_nf4_mpp" + tag);
    compareBf16(oGot, oRef, size_t{rows} * 2304u, "fv51_nf4_g128_o_mpp" + tag);
    compareBf16(k5Got, k5Ref, size_t{rows} * 1024u, "fv51_attn_k_nf5_mpp" + tag);
    compareBf16(v5Got, v5Ref, size_t{rows} * 1024u, "fv51_attn_v_nf5_mpp" + tag);

    // Cross-check representative blocks against exact FP64 CPU reference for key tile boundaries.
    if (rows == 5u || rows == 16u || rows == 33u) {
      const auto *fp = static_cast<const uint16_t *>(fullGot.contents());
      const auto *op = static_cast<const uint16_t *>(oGot.contents());
      const auto *k5p = static_cast<const uint16_t *>(k5Got.contents());
      const auto *v5p = static_cast<const uint16_t *>(v5Got.contents());
      std::vector<float> cpuQ, gpuQ, cpuO, gpuO, cpuK5, gpuK5, cpuV5, gpuV5;
      for (const uint32_t r : {0u, rows / 2u, rows - 1u}) {
        for (uint32_t lane = 0; lane < 32u; ++lane) {
          double qv = cpuNf4(qPay, qSc, x2304, r, 0u, lane, 2304u, 0u, rows);
          for (uint32_t k = 0; k < 8u; ++k)
            for (uint32_t j = 0; j < 4u; ++j)
              qv += static_cast<double>(qEoraA[(0u * 256u + k * 32u + lane) * 4u + j]) * et[r * 32u + k * 4u + j];
          cpuQ.push_back(static_cast<float>(qv));
          gpuQ.push_back(bfloat16ToFloat(fp[size_t{r} * fullStride + lane]));

          double ov = cpuNf4(oPay, oSc, x3072, r, 35u, lane, 3072u, 0u, rows);
          for (uint32_t k = 0; k < 8u; ++k)
            for (uint32_t j = 0; j < 4u; ++j)
              ov += static_cast<double>(oEoraA[(35u * 256u + k * 32u + lane) * 4u + j]) * et[r * 32u + k * 4u + j];
          cpuO.push_back(static_cast<float>(ov));
          gpuO.push_back(bfloat16ToFloat(op[size_t{r} * 2304u + 35u * 32u + lane]));

          cpuK5.push_back(static_cast<float>(cpuNf5(k5Pay, k5Sc, x2304, r, 17u, lane, 1u, rows)));
          gpuK5.push_back(bfloat16ToFloat(k5p[size_t{r} * 1024u + 17u * 32u + lane]));
          cpuV5.push_back(static_cast<float>(cpuNf5(v5Pay, v5Sc, x2304, r, 31u, lane, 2u, rows)));
          gpuV5.push_back(bfloat16ToFloat(v5p[size_t{r} * 1024u + 31u * 32u + lane]));
        }
      }
      requireCloseRel(gpuQ, cpuQ, 0.08f, 1.5e-2f, ("qkv_nf4_mpp CPU ref" + tag).c_str());
      requireCloseRel(gpuO, cpuO, 0.08f, 1.5e-2f, ("o_nf4_mpp CPU ref" + tag).c_str());
      requireCloseRel(gpuK5, cpuK5, 0.08f, 1.5e-2f, ("k_nf5_mpp CPU ref" + tag).c_str());
      requireCloseRel(gpuV5, cpuV5, 0.08f, 1.5e-2f, ("v_nf5_mpp CPU ref" + tag).c_str());
    }
  }
}

void testR51AndSwigluV2(metal::MetalBackend &backend) {
  std::mt19937 rng(31415);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  const uint32_t maxRows = 65u;
  std::vector<float> sg23(2304u), sg30(3072u), sg11(1152u);
  for (auto &v : sg23) v = (rng() & 1u) ? 1.0f : -1.0f;
  for (auto &v : sg30) v = (rng() & 1u) ? 1.0f : -1.0f;
  for (auto &v : sg11) v = (rng() & 1u) ? 1.0f : -1.0f;
  const auto q9 = makeOrthogonalMatrix(9u, rng);
  const auto q9d = makeOrthogonalMatrix(9u, rng);
  const auto q3 = makeOrthogonalMatrix(3u, rng);
  std::vector<__fp16> eb23(32u * 2304u), eb30(32u * 3072u);
  std::vector<float> sinkW(24u * 2304u), routerW_f(128u * 2304u);
  std::vector<uint16_t> routerW(128u * 2304u);
  for (auto &v : eb23) v = static_cast<__fp16>(dist(rng) * 0.2f);
  for (auto &v : eb30) v = static_cast<__fp16>(dist(rng) * 0.2f);
  for (auto &v : sinkW) v = dist(rng) * 0.2f;
  for (size_t i = 0; i < routerW.size(); ++i) routerW[i] = floatToBfloat16(dist(rng) * 0.2f);

  auto sg23B = upload(backend, sg23, "v2_sg23"), sg30B = upload(backend, sg30, "v2_sg30"), sg11B = upload(backend, sg11, "v2_sg11");
  auto q9B = upload(backend, q9, "v2_q9"), q9dB = upload(backend, q9d, "v2_q9d"), q3B = upload(backend, q3, "v2_q3");
  auto eb23B = upload(backend, eb23, "v2_eb23"), eb30B = upload(backend, eb30, "v2_eb30");
  auto sinkB = upload(backend, sinkW, "v2_sink"), rtrB = upload(backend, routerW, "v2_rtr");
  (void)maxRows;

  for (const uint32_t rows : {1u, 4u, 32u, 65u}) {
    std::vector<uint16_t> x0(size_t{rows} * 2304u), x1(size_t{rows} * 2304u), x2(size_t{rows} * 2304u);
    std::vector<uint16_t> x30(size_t{rows} * 3072u);
    std::vector<float> gu(size_t{rows} * 8u * 2304u);
    for (auto &v : x0) v = floatToBfloat16(dist(rng));
    for (auto &v : x1) v = floatToBfloat16(dist(rng));
    for (auto &v : x2) v = floatToBfloat16(dist(rng));
    for (auto &v : x30) v = floatToBfloat16(dist(rng));
    for (auto &v : gu) v = dist(rng) * 3.0f;
    auto x0B = upload(backend, x0, "v2_x0"), x1B = upload(backend, x1, "v2_x1"), x2B = upload(backend, x2, "v2_x2");
    auto x30B = upload(backend, x30, "v2_x30"), guB = upload(backend, gu, "v2_gu");

    constexpr uint32_t fullStride = 6592u;
    auto xrR = backend.allocateBuffer(size_t{rows} * 3u * 2304u * sizeof(__fp16), metal::BufferStorage::Shared, "xrR");
    auto xrG = backend.allocateBuffer(size_t{rows} * 3u * 2304u * sizeof(__fp16), metal::BufferStorage::Shared, "xrG");
    auto etR = backend.allocateBuffer(size_t{rows} * 32u * sizeof(float), metal::BufferStorage::Shared, "etR");
    auto etG = backend.allocateBuffer(size_t{rows} * 32u * sizeof(float), metal::BufferStorage::Shared, "etG");
    auto fpR = backend.allocateBuffer(size_t{rows} * fullStride * sizeof(uint16_t), metal::BufferStorage::Shared, "fpR");
    auto fpG = backend.allocateBuffer(size_t{rows} * fullStride * sizeof(uint16_t), metal::BufferStorage::Shared, "fpG");
    auto x30R = backend.allocateBuffer(size_t{rows} * 3072u * sizeof(__fp16), metal::BufferStorage::Shared, "x30R");
    auto x30G = backend.allocateBuffer(size_t{rows} * 3072u * sizeof(__fp16), metal::BufferStorage::Shared, "x30G");
    auto et30R = backend.allocateBuffer(size_t{rows} * 32u * sizeof(float), metal::BufferStorage::Shared, "et30R");
    auto et30G = backend.allocateBuffer(size_t{rows} * 32u * sizeof(float), metal::BufferStorage::Shared, "et30G");
    auto scR = backend.allocateBuffer(size_t{rows} * 128u * sizeof(float), metal::BufferStorage::Shared, "scR");
    auto scG = backend.allocateBuffer(size_t{rows} * 128u * sizeof(float), metal::BufferStorage::Shared, "scG");
    auto mxR = backend.allocateBuffer(size_t{rows} * 2304u * sizeof(__fp16), metal::BufferStorage::Shared, "mxR");
    auto mxG = backend.allocateBuffer(size_t{rows} * 2304u * sizeof(__fp16), metal::BufferStorage::Shared, "mxG");
    auto swR = backend.allocateBuffer(size_t{rows} * 8u * 1152u * sizeof(__fp16), metal::BufferStorage::Shared, "swR");
    auto swG = backend.allocateBuffer(size_t{rows} * 8u * 1152u * sizeof(__fp16), metal::BufferStorage::Shared, "swG");

    Fv51R51Params rp3{.rows = rows, .width = 3u, .has_eora = 1u, .full_stride = fullStride};
    Fv51R51Params rp30{.rows = rows, .width = 3072u, .has_eora = 1u, .full_stride = 0u};
    Fv51R51Params rpm{.rows = rows, .width = 2304u, .has_eora = 0u, .full_stride = 0u};
    Fv51MoeParams sp{.rows = rows, .routes_per_row = 8u, .out_cols = 2304u, .in_cols = 1152u};

    metal::CommandGraph g;
    g.add("fv51_r51_qkv_2304", {x0B, x1B, x2B, sg23B, q9B, xrR, eb23B, etR, sinkB, fpR}, rp3, {27u + 32u + 24u, rows, 1}, {256, 1, 1});
    g.add("fv51_r51_qkv_2304_v2", {x0B, x1B, x2B, sg23B, q9B, xrG, eb23B, etG, sinkB, fpG}, rp3, {3u + 32u + 24u, rows, 1}, {256, 1, 1});
    g.add("fv51_r51_3072_fused", {x30B, sg30B, q3B, x30R, eb30B, et30R}, rp30, {24u + 32u, rows, 1}, {128, 1, 1});
    g.add("fv51_r51_3072_v2", {x30B, sg30B, q3B, x30G, eb30B, et30G}, rp30, {3u + 32u, rows, 1}, {128, 1, 1});
    g.add("fv51_moe_r51_and_router", {x0B, sg23B, q9B, mxR, rtrB, scR}, rpm, {25u, rows, 1}, {256, 1, 1});
    g.add("fv51_moe_r51_and_router_v2", {x0B, sg23B, q9B, mxG, rtrB, scG}, rpm, {17u, rows, 1}, {256, 1, 1});
    g.add("fv51_moe_swiglu_r51", {guB, sg11B, q9dB, swR}, sp, {9u, rows * 8u, 1}, {128, 1, 1});
    g.add("fv51_moe_swiglu_r51_v2", {guB, sg11B, q9dB, swG}, sp, {rows * 8u, 1, 1}, {128, 1, 1});
    runGraph(backend, g);

    auto cmpH = [&](const metal::MetalBuffer &a, const metal::MetalBuffer &b, size_t n, const std::string &lbl) {
      const auto *pa = static_cast<const __fp16 *>(a.contents()), *pb = static_cast<const __fp16 *>(b.contents());
      std::vector<float> va(n), vb(n);
      for (size_t i = 0; i < n; ++i) { va[i] = float(pa[i]); vb[i] = float(pb[i]); }
      requireClose(va, vb, 1e-2f, lbl.c_str());
    };
    auto cmpF = [&](const metal::MetalBuffer &a, const metal::MetalBuffer &b, size_t n, const std::string &lbl) {
      const auto *pa = static_cast<const float *>(a.contents()), *pb = static_cast<const float *>(b.contents());
      requireClose(std::vector<float>(pa, pa + n), std::vector<float>(pb, pb + n), 1e-4f, lbl.c_str());
    };
    const std::string tag = " (r=" + std::to_string(rows) + ")";
    cmpH(xrG, xrR, size_t{rows} * 3u * 2304u, "fv51_r51_qkv_2304_v2" + tag);
    cmpF(etG, etR, size_t{rows} * 32u, "fv51_r51_qkv_2304_v2 eora" + tag);
    cmpH(x30G, x30R, size_t{rows} * 3072u, "fv51_r51_3072_v2" + tag);
    cmpF(et30G, et30R, size_t{rows} * 32u, "fv51_r51_3072_v2 eora" + tag);
    cmpH(mxG, mxR, size_t{rows} * 2304u, "fv51_moe_r51_and_router_v2 x" + tag);
    cmpF(scG, scR, size_t{rows} * 128u, "fv51_moe_r51_and_router_v2 s" + tag);
    cmpH(swG, swR, size_t{rows} * 8u * 1152u, "fv51_moe_swiglu_r51_v2" + tag);
  }
}

void testMoeFusedM1(metal::MetalBackend &backend) {
  std::mt19937 rng(98765);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  // 1. fv51_moe_r51_router_topk_m1 across 5 consecutive invocations (verifies atomic counter self-reset).
  std::vector<uint16_t> x(2304u), routerW(128u * 2304u);
  std::vector<float> sg(2304u), bias(128u);
  for (auto &v : x) v = floatToBfloat16(dist(rng));
  for (auto &v : routerW) v = floatToBfloat16(dist(rng) * 0.25f);
  for (auto &v : sg) v = (rng() & 1u) ? 1.0f : -1.0f;
  for (auto &v : bias) v = dist(rng) * 0.1f;
  const auto q9 = makeOrthogonalMatrix(9u, rng);
  auto xB = upload(backend, x, "m1_x"), sgB = upload(backend, sg, "m1_sg"), q9B = upload(backend, q9, "m1_q9");
  auto rtrB = upload(backend, routerW, "m1_rtr"), biasB = upload(backend, bias, "m1_bias");
  auto cntB = backend.allocateBuffer(16ull, metal::BufferStorage::Shared, "m1_cnt");
  std::memset(cntB.contents(), 0, 16);
  auto xrR = backend.allocateBuffer(2304u * sizeof(__fp16), metal::BufferStorage::Shared, "m1_xrR");
  auto xrG = backend.allocateBuffer(2304u * sizeof(__fp16), metal::BufferStorage::Shared, "m1_xrG");
  auto scR = backend.allocateBuffer(128u * sizeof(float), metal::BufferStorage::Shared, "m1_scR");
  auto scG = backend.allocateBuffer(128u * sizeof(float), metal::BufferStorage::Shared, "m1_scG");
  auto selR = backend.allocateBuffer(8u * sizeof(uint32_t), metal::BufferStorage::Shared, "m1_selR");
  auto selG = backend.allocateBuffer(8u * sizeof(uint32_t), metal::BufferStorage::Shared, "m1_selG");
  auto wtR = backend.allocateBuffer(8u * sizeof(float), metal::BufferStorage::Shared, "m1_wtR");
  auto wtG = backend.allocateBuffer(8u * sizeof(float), metal::BufferStorage::Shared, "m1_wtG");
  auto rrR = backend.allocateBuffer(8u * sizeof(uint32_t), metal::BufferStorage::Shared, "m1_rrR");
  auto rrG = backend.allocateBuffer(8u * sizeof(uint32_t), metal::BufferStorage::Shared, "m1_rrG");
  Fv51R51Params rp{.rows = 1u, .width = 2304u, .has_eora = 0u, .full_stride = 0u};
  Fv51MoeParams mp{.rows = 1u, .routes_per_row = 8u, .out_cols = 2304u, .in_cols = 2304u};
  for (int iter = 0; iter < 5; ++iter) {
    metal::CommandGraph g;
    g.add("fv51_moe_r51_and_router", {xB, sgB, q9B, xrR, rtrB, scR}, rp, {25u, 1u, 1u}, {256, 1, 1});
    g.add("fv51_moe_topk_route", {scR, biasB, selR, wtR, rrR}, mp, {1u, 1u, 1u}, {128, 1, 1});
    g.add("fv51_moe_r51_router_topk_m1", {xB, sgB, q9B, xrG, rtrB, scG, biasB, selG, wtG, rrG, cntB}, rp, {25u, 1u, 1u}, {256, 1, 1});
    runGraph(backend, g);
    if (std::memcmp(selR.contents(), selG.contents(), 8u * sizeof(uint32_t)) != 0 ||
        std::memcmp(rrR.contents(), rrG.contents(), 8u * sizeof(uint32_t)) != 0 ||
        std::memcmp(wtR.contents(), wtG.contents(), 8u * sizeof(float)) != 0 ||
        std::memcmp(xrR.contents(), xrG.contents(), 2304u * sizeof(__fp16)) != 0) {
      throw std::runtime_error("fv51_moe_r51_router_topk_m1 mismatch at iter " + std::to_string(iter));
    }
    if (*static_cast<const uint32_t *>(cntB.contents()) != 0u) {
      throw std::runtime_error("fv51_moe_r51_router_topk_m1 failed to reset counter");
    }
  }
  std::printf("  [PASS] fv51_moe_r51_router_topk_m1      5/5 exact bit-for-bit + counter reset\n");

}

void testNf4AndNf5Mpp128(metal::MetalBackend &backend) {
  std::mt19937 rng(7319);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  constexpr uint32_t kMaxR = 256u, kFullStride = 6592u;
  std::vector<uint8_t> qPay(96u * 18u * 128u * 16u), ogPay(96u * 18u * 128u * 16u), relPay(12u * 18u * 128u * 16u);
  std::vector<uint8_t> k4Pay(32u * 18u * 128u * 16u), v4Pay(32u * 18u * 128u * 16u);
  std::vector<uint8_t> k5Pay(32u * 36u * 1280u), v5Pay(32u * 36u * 1280u), oPay(72u * 24u * 128u * 16u);
  std::vector<__fp16> qSc(96u * 18u * 32u), ogSc(96u * 18u * 32u), relSc(12u * 18u * 32u);
  std::vector<__fp16> k4Sc(32u * 18u * 32u), v4Sc(32u * 18u * 32u);
  std::vector<__fp16> k5Sc(32u * 36u * 32u), v5Sc(32u * 36u * 32u), oSc(72u * 24u * 32u);
  std::vector<__fp16> qEa(96u * 256u * 4u), oEa(72u * 256u * 4u);
  std::vector<__fp16> x23(3u * kMaxR * 2304u), x30(kMaxR * 3072u);
  std::vector<float> et(kMaxR * 32u);
  auto fillU = [&](auto &vec) { for (auto &v : vec) v = static_cast<uint8_t>(rng() & 0xFF); };
  auto fillS = [&](auto &vec) { for (auto &v : vec) v = static_cast<__fp16>(0.04f + 0.08f * std::fabs(dist(rng))); };
  fillU(qPay); fillU(ogPay); fillU(relPay); fillU(k4Pay); fillU(v4Pay); fillU(k5Pay); fillU(v5Pay); fillU(oPay);
  fillS(qSc); fillS(ogSc); fillS(relSc); fillS(k4Sc); fillS(v4Sc); fillS(k5Sc); fillS(v5Sc); fillS(oSc);
  for (auto &v : qEa) v = static_cast<__fp16>(dist(rng) * 0.1f);
  for (auto &v : oEa) v = static_cast<__fp16>(dist(rng) * 0.1f);
  for (auto &v : x23) v = static_cast<__fp16>(dist(rng));
  for (auto &v : x30) v = static_cast<__fp16>(dist(rng));
  for (auto &v : et) v = dist(rng);

  auto qPB = upload(backend, qPay, "m128_qP"), qSB = upload(backend, qSc, "m128_qS");
  auto ogPB = upload(backend, ogPay, "m128_ogP"), ogSB = upload(backend, ogSc, "m128_ogS");
  auto relPB = upload(backend, relPay, "m128_rP"), relSB = upload(backend, relSc, "m128_rS");
  auto k4PB = upload(backend, k4Pay, "m128_k4P"), k4SB = upload(backend, k4Sc, "m128_k4S");
  auto v4PB = upload(backend, v4Pay, "m128_v4P"), v4SB = upload(backend, v4Sc, "m128_v4S");
  auto k5PB = upload(backend, k5Pay, "m128_k5P"), k5SB = upload(backend, k5Sc, "m128_k5S");
  auto v5PB = upload(backend, v5Pay, "m128_v5P"), v5SB = upload(backend, v5Sc, "m128_v5S");
  auto oPB = upload(backend, oPay, "m128_oP"), oSB = upload(backend, oSc, "m128_oS");
  auto qEaB = upload(backend, qEa, "m128_qEa"), oEaB = upload(backend, oEa, "m128_oEa");
  auto x23B = upload(backend, x23, "m128_x23"), x30B = upload(backend, x30, "m128_x30"), etB = upload(backend, et, "m128_et");

  for (const uint32_t rows : {128u, 129u, 191u, 192u, 255u, 256u}) {
    auto fR = backend.allocateBuffer(size_t{rows} * kFullStride * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_fR");
    auto fG = backend.allocateBuffer(size_t{rows} * kFullStride * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_fG");
    auto k4R = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_k4R");
    auto k4G = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_k4G");
    auto v4R = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_v4R");
    auto v4G = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_v4G");
    auto k5R = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_k5R");
    auto k5G = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_k5G");
    auto v5R = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_v5R");
    auto v5G = backend.allocateBuffer(size_t{rows} * 1024u * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_v5G");
    auto oR = backend.allocateBuffer(size_t{rows} * 2304u * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_oR");
    auto oG = backend.allocateBuffer(size_t{rows} * 2304u * sizeof(uint16_t), metal::BufferStorage::Shared, "m128_oG");
    // Fill outputs with NaN sentinel so unwritten tail elements cannot hide.
    std::memset(fG.contents(), 0xFF, fG.sizeBytes());
    std::memset(k4G.contents(), 0xFF, k4G.sizeBytes());
    std::memset(v4G.contents(), 0xFF, v4G.sizeBytes());
    std::memset(k5G.contents(), 0xFF, k5G.sizeBytes());
    std::memset(v5G.contents(), 0xFF, v5G.sizeBytes());
    std::memset(oG.contents(), 0xFF, oG.sizeBytes());

    const uint32_t rt32 = (rows + 31u) / 32u, rt128 = (rows + 127u) / 128u;
    Fv51AttnQkvParams qp4{.rows = rows, .full_stride = kFullStride, .has_eora = 1u, .include_kv = 3u, .k_bits = 1u, .v_bits = 2u};
    Fv51AttnQkvParams qp5{.rows = rows, .full_stride = kFullStride, .has_eora = 0u, .include_kv = 12u, .k_bits = 1u, .v_bits = 2u};
    Fv51LinearParams lp{.rows = rows, .out_cols = 2304u, .in_cols = 3072u, .out_stride = 2304u, .out_offset = 0u, .has_eora = 1u};
    metal::CommandGraph g;
    g.add("fv51_attn_qkv_nf4_mpp", {qPB, qSB, ogPB, ogSB, relPB, relSB, k4PB, k4SB, v4PB, v4SB, qEaB, etB, x23B, fR, k4R, v4R},
          qp4, {268u / 4u, rt32, 1u}, {128, 1, 1});
    g.add("fv51_attn_qkv_nf4_mpp128", {qPB, qSB, ogPB, ogSB, relPB, relSB, k4PB, k4SB, v4PB, v4SB, qEaB, etB, x23B, fG, k4G, v4G},
          qp4, {268u / 2u, rt128, 1u}, {128, 1, 1});
    g.add("fv51_attn_kv_nf5_mpp", {k5PB, k5SB, v5PB, v5SB, x23B, k5R, v5R}, qp5, {64u / 4u, rt32, 1u}, {128, 1, 1});
    g.add("fv51_attn_kv_nf5_mpp128", {k5PB, k5SB, v5PB, v5SB, x23B, k5G, v5G}, qp5, {64u / 2u, rt128, 1u}, {128, 1, 1});
    g.add("fv51_nf4_g128_o_mpp", {oPB, oSB, x30B, oR, oEaB, etB}, lp, {18u, rt32, 1u}, {128, 1, 1});
    g.add("fv51_nf4_g128_o_mpp128", {oPB, oSB, x30B, oG, oEaB, etB}, lp, {36u, rt128, 1u}, {128, 1, 1});
    runGraph(backend, g);

    auto cmp = [&](const metal::MetalBuffer &gb, const metal::MetalBuffer &rb, size_t stride, size_t off, size_t w, const char *name) {
      const auto *gp = static_cast<const uint16_t *>(gb.contents()), *rp = static_cast<const uint16_t *>(rb.contents());
      std::vector<float> vg, vr; vg.reserve(rows * w); vr.reserve(rows * w);
      for (uint32_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < w; ++c) {
          vg.push_back(bfloat16ToFloat(gp[size_t{r} * stride + off + c]));
          vr.push_back(bfloat16ToFloat(rp[size_t{r} * stride + off + c]));
        }
      }
      requireClose(vg, vr, 0.0f, (std::string(name) + " (r=" + std::to_string(rows) + ")").c_str());
    };
    cmp(fG, fR, kFullStride, 0u, 3072u, "q_nf4_mpp128==mpp32");
    cmp(fG, fR, kFullStride, 3072u, 3072u, "og_nf4_mpp128==mpp32");
    cmp(fG, fR, kFullStride, 6144u, 384u, "rel_nf4_mpp128==mpp32");
    cmp(k4G, k4R, 1024u, 0u, 1024u, "k_nf4_mpp128==mpp32");
    cmp(v4G, v4R, 1024u, 0u, 1024u, "v_nf4_mpp128==mpp32");
    cmp(k5G, k5R, 1024u, 0u, 1024u, "k_nf5_mpp128==mpp32");
    cmp(v5G, v5R, 1024u, 0u, 1024u, "v_nf5_mpp128==mpp32");
    cmp(oG, oR, 2304u, 0u, 2304u, "o_nf4_mpp128==mpp32");
  }
}

void testMoeMppDirectM32AllRatesAndSizes(metal::MetalBackend &backend) {
  std::mt19937 rng(8842);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  const std::vector<uint32_t> counts = {0u, 1u, 2u, 3u, 4u, 7u, 8u, 16u, 31u, 32u, 33u, 34u, 35u, 48u, 65u, 3u};
  uint32_t totalRoutes = 0u;
  for (uint32_t c : counts) totalRoutes += c;
  // Pad to multiple of 8
  const uint32_t rem8 = totalRoutes % 8u;
  std::vector<uint32_t> adjCounts = counts;
  if (rem8 != 0u) { adjCounts.back() += (8u - rem8); totalRoutes += (8u - rem8); }
  const uint32_t rows = totalRoutes / 8u;

  std::vector<uint32_t> selected, routeRows(totalRoutes);
  for (uint32_t e = 0; e < adjCounts.size(); ++e)
    for (uint32_t k = 0; k < adjCounts[e]; ++k) selected.push_back(e);
  std::shuffle(selected.begin(), selected.end(), rng);
  for (uint32_t i = 0; i < totalRoutes; ++i) routeRows[i] = i;

  std::vector<__fp16> cb(16384u * 4u);
  for (auto &v : cb) v = static_cast<__fp16>(dist(rng) * 0.5f);
  std::vector<uint32_t> meta(128u * 4u, 0u);
  std::vector<uint8_t> guPay, dnPay;
  for (uint32_t e = 0; e < adjCounts.size(); ++e) {
    const uint32_t r = 4u + (e % 5u), rDn = 4u + ((e + 2u) % 5u);
    const uint32_t guOff = static_cast<uint32_t>(guPay.size()), dnOff = static_cast<uint32_t>(dnPay.size());
    meta[e * 4u + 0u] = r; meta[e * 4u + 1u] = rDn; meta[e * 4u + 2u] = guOff; meta[e * 4u + 3u] = dnOff;
    guPay.resize(guOff + size_t{72} * 4u * r * 576u);
    dnPay.resize(dnOff + size_t{72} * 2u * rDn * 576u);
    for (size_t i = guOff; i < guPay.size(); ++i) guPay[i] = static_cast<uint8_t>(rng() & 0xFF);
    for (size_t i = dnOff; i < dnPay.size(); ++i) dnPay[i] = static_cast<uint8_t>(rng() & 0xFF);
  }
  std::vector<__fp16> guAl(128u * 2304u, static_cast<__fp16>(0.05f)), dnAl(128u * 2304u, static_cast<__fp16>(0.05f));
  std::vector<__fp16> xRot(size_t{rows} * 2304u), dnRot(size_t{totalRoutes} * 1152u);
  for (auto &v : xRot) v = static_cast<__fp16>(dist(rng));
  for (auto &v : dnRot) v = static_cast<__fp16>(dist(rng));

  auto cbB = upload(backend, cb, "v4_cb"), selB = upload(backend, selected, "v4_sel"), rrB = upload(backend, routeRows, "v4_rr");
  auto metaB = upload(backend, meta, "v4_meta"), guPayB = upload(backend, guPay, "v4_guP"), dnPayB = upload(backend, dnPay, "v4_dnP");
  auto guAlB = upload(backend, guAl, "v4_guA"), dnAlB = upload(backend, dnAl, "v4_dnA");
  auto xRotB = upload(backend, xRot, "v4_xR"), dnRotB = upload(backend, dnRot, "v4_dnR");

  auto tilesB = backend.allocateBuffer((4ull + totalRoutes * 4ull) * 4ull * sizeof(uint32_t), metal::BufferStorage::Shared, "v4_tiles");
  auto sortedB = backend.allocateBuffer(totalRoutes * sizeof(uint32_t), metal::BufferStorage::Shared, "v4_sorted");
  auto guRef = backend.allocateBuffer(size_t{totalRoutes} * 2304u * sizeof(float), metal::BufferStorage::Shared, "v4_guR");
  auto dnRef = backend.allocateBuffer(size_t{totalRoutes} * 2304u * sizeof(uint16_t), metal::BufferStorage::Shared, "v4_dnR");
  auto guOut = backend.allocateBuffer(size_t{totalRoutes} * 2304u * sizeof(float), metal::BufferStorage::Shared, "v4_guO");
  auto dnOut = backend.allocateBuffer(size_t{totalRoutes} * 2304u * sizeof(uint16_t), metal::BufferStorage::Shared, "v4_dnO");
  auto sortedXRotB = backend.allocateBuffer((size_t{totalRoutes} + 128u) * 2304u * sizeof(uint16_t), metal::BufferStorage::Shared, "v4_sx");
  auto dnRotPadB = backend.allocateBuffer((size_t{totalRoutes} + 128u) * 1152u * sizeof(uint16_t), metal::BufferStorage::Shared, "v4_dnPad");

  Fv51MoeParams gp{.rows = rows, .routes_per_row = 8u, .out_cols = 2304u, .in_cols = 2304u};
  Fv51MoeParams dp{.rows = rows, .routes_per_row = 8u, .out_cols = 2304u, .in_cols = 1152u};
  {
    metal::CommandGraph g;
    g.add("fv51_moe_gu", {guPayB, guAlB, metaB, selB, xRotB, cbB, guRef}, gp, {72, totalRoutes, 1}, {128, 1, 1});
    g.add("fv51_moe_dn", {dnPayB, dnAlB, metaB, selB, rrB, dnRotB, cbB, dnRef}, dp, {72, totalRoutes, 1}, {64, 1, 1});
    g.add("fv51_moe_group_tiles_v4_m32", {selB, tilesB, sortedB}, gp, {1, 1, 1}, {128, 1, 1});
    g.add("fv51_moe_gather_sorted_x", {sortedB, xRotB, sortedXRotB, dnRotPadB}, gp, {totalRoutes + 128u, 1, 1}, {128, 1, 1});
    const metal::IndirectGrid g1{tilesB, 0}, g2{tilesB, 16}, g32{tilesB, 32};
    g.add("fv51_moe_gu_1r_v4", {guPayB, guAlB, metaB, tilesB, sortedXRotB, cbB, guOut}, gp, {72, totalRoutes, 1}, g1, {128, 1, 1});
    g.add("fv51_moe_gu_2r_v4", {guPayB, guAlB, metaB, tilesB, sortedXRotB, cbB, guOut}, gp, {72, totalRoutes / 2u, 1}, g2, {128, 1, 1});
    g.add("fv51_moe_gu_mpp32_direct", {guPayB, guAlB, metaB, tilesB, sortedXRotB, cbB, guOut}, gp, {18, totalRoutes / 4u, 1}, g32, {128, 1, 1});
    runGraph(backend, g);
  }

  const size_t n = size_t{totalRoutes} * 2304u;
  const auto *sP = static_cast<const uint32_t *>(sortedB.contents());
  const auto *guOP = static_cast<const float *>(guOut.contents());
  const auto *guRP = static_cast<const float *>(guRef.contents());
  std::vector<float> guMapped(n);
  auto *dnPadP = static_cast<uint16_t *>(dnRotPadB.contents());
  const auto *dnSrcP = reinterpret_cast<const uint16_t *>(dnRot.data());
  for (uint32_t sidx = 0; sidx < totalRoutes; ++sidx) {
    const uint32_t rt = sP[sidx];
    std::memcpy(guMapped.data() + size_t{rt} * 2304u, guOP + size_t{sidx} * 2304u, 2304u * sizeof(float));
    std::memcpy(dnPadP + size_t{sidx} * 1152u, dnSrcP + size_t{rt} * 1152u, 1152u * sizeof(uint16_t));
  }
  requireClose(guMapped, std::vector<float>(guRP, guRP + n), 2e-3f, "fv51_moe_gu_v4_m32 vs ref");

  {
    const metal::IndirectGrid g1{tilesB, 0}, g2{tilesB, 16}, g32{tilesB, 32};
    metal::CommandGraph gd;
    gd.add("fv51_moe_dn_1r_v4", {dnPayB, dnAlB, metaB, tilesB, sortedB, rrB, dnRotPadB, cbB, dnOut}, dp, {72, totalRoutes, 1}, g1, {64, 1, 1});
    gd.add("fv51_moe_dn_2r_v4", {dnPayB, dnAlB, metaB, tilesB, sortedB, rrB, dnRotPadB, cbB, dnOut}, dp, {72, totalRoutes / 2u, 1}, g2, {64, 1, 1});
    gd.add("fv51_moe_dn_mpp32_direct", {dnPayB, dnAlB, metaB, tilesB, sortedB, rrB, dnRotPadB, cbB, dnOut}, dp, {18, totalRoutes / 4u, 1}, g32, {128, 1, 1});
    runGraph(backend, gd);
  }
  const auto *dnOP = static_cast<const uint16_t *>(dnOut.contents());
  const auto *dnRP = static_cast<const uint16_t *>(dnRef.contents());
  std::vector<float> vd(n), vr(n);
  for (size_t i = 0; i < n; ++i) { vd[i] = bfloat16ToFloat(dnOP[i]); vr[i] = bfloat16ToFloat(dnRP[i]); }
  requireClose(vd, vr, 1e-2f, "fv51_moe_dn_v4_m32 vs ref");

  // Saturated overflow check on fv51_moe_dn_mpp32_direct vs FP64 CPU reference.
  {
    const uint32_t sRows = 7u, sRoutes = 56u; // counts: {16, 35, 5}
    std::vector<uint32_t> sSel, sRR(sRoutes);
    for (uint32_t k = 0; k < 16u; ++k) sSel.push_back(0u);
    for (uint32_t k = 0; k < 35u; ++k) sSel.push_back(1u);
    for (uint32_t k = 0; k < 5u; ++k) sSel.push_back(2u);
    for (uint32_t i = 0; i < sRoutes; ++i) sRR[i] = i;
    std::vector<__fp16> sCb(16384u * 4u, static_cast<__fp16>(3.5f));
    std::vector<__fp16> sAl(128u * 2304u, static_cast<__fp16>(0.05f));
    std::vector<__fp16> sRot((size_t{sRoutes} + 128u) * 1152u, static_cast<__fp16>(0.0f));
    for (size_t i = 0; i < size_t{sRoutes} * 1152u; ++i) sRot[i] = static_cast<__fp16>(1200.0f);
    std::vector<uint32_t> sMeta(128u * 4u, 0u);
    const size_t eBytes = size_t{72} * 2u * 4u * 576u;
    std::vector<uint8_t> sPay(3u * eBytes);
    for (uint32_t e = 0; e < 3u; ++e) { sMeta[e * 4u] = sMeta[e * 4u + 1u] = 4u; sMeta[e * 4u + 3u] = uint32_t(e * eBytes); }
    for (auto &b : sPay) b = static_cast<uint8_t>(rng() & 0xFF);
    auto sCbB = upload(backend, sCb, "sd_cb"), sSelB = upload(backend, sSel, "sd_sel"), sRRB = upload(backend, sRR, "sd_rr");
    auto sMetaB = upload(backend, sMeta, "sd_meta"), sPayB = upload(backend, sPay, "sd_pay"), sAlB = upload(backend, sAl, "sd_al");
    auto sRotB = upload(backend, sRot, "sd_rot");
    auto sTilesB = backend.allocateBuffer((4ull + sRoutes * 4ull) * 4ull * sizeof(uint32_t), metal::BufferStorage::Shared, "sd_t");
    auto sSortB = backend.allocateBuffer(sRoutes * sizeof(uint32_t), metal::BufferStorage::Shared, "sd_s");
    auto sOutB = backend.allocateBuffer(size_t{sRoutes} * 2304u * sizeof(uint16_t), metal::BufferStorage::Shared, "sd_o");
    Fv51MoeParams sdp{.rows = sRows, .routes_per_row = 8u, .out_cols = 2304u, .in_cols = 1152u};
    const metal::IndirectGrid g1{sTilesB, 0}, g2{sTilesB, 16}, g32{sTilesB, 32};
    metal::CommandGraph gs;
    gs.add("fv51_moe_group_tiles_v4_m32", {sSelB, sTilesB, sSortB}, sdp, {1, 1, 1}, {128, 1, 1});
    gs.add("fv51_moe_dn_1r_v4", {sPayB, sAlB, sMetaB, sTilesB, sSortB, sRRB, sRotB, sCbB, sOutB}, sdp, {72, sRoutes, 1}, g1, {64, 1, 1});
    gs.add("fv51_moe_dn_2r_v4", {sPayB, sAlB, sMetaB, sTilesB, sSortB, sRRB, sRotB, sCbB, sOutB}, sdp, {72, sRoutes / 2u, 1}, g2, {64, 1, 1});
    gs.add("fv51_moe_dn_mpp32_direct", {sPayB, sAlB, sMetaB, sTilesB, sSortB, sRRB, sRotB, sCbB, sOutB}, sdp, {18, sRoutes / 4u, 1}, g32, {128, 1, 1});
    runGraph(backend, gs);
    const auto *gotP = static_cast<const uint16_t *>(sOutB.contents());
    std::vector<float> cpuDn, gpuDn;
    for (const uint32_t rt : {0u, 15u, 16u, 47u, 48u, 50u, 51u, 55u}) {
      const uint32_t e = sSel[rt];
      const uint8_t *ePay = sPay.data() + sMeta[e * 4u + 3u];
      for (const uint32_t rb : {0u, 35u, 71u}) {
        for (uint32_t lane = 0; lane < 32u; ++lane) {
          const uint32_t col = rb * 32u + lane;
          double sum = 0.0;
          for (uint32_t sg = 0; sg < 2u; ++sg)
            sum += trellisChunkR4DotCpu(ePay + (size_t{rb} * 2u + sg) * 4u * 576u, lane, sRot.data() + size_t{rt} * 1152u + sg * 576u, sCb.data());
          cpuDn.push_back(static_cast<float>(sum * static_cast<double>(sAl[e * 2304u + col]) * kTrellisScale));
          gpuDn.push_back(bfloat16ToFloat(gotP[size_t{rt} * 2304u + col]));
        }
      }
    }
    requireCloseRel(gpuDn, cpuDn, 1e-1f, 1e-2f, "fv51_moe_dn_mpp32_direct saturated CPU ref");
  }
}

void testLmHeadT1T2M8(metal::MetalBackend &backend) {
  std::mt19937 rng(202801);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  // 2. fv51_lmhead_t1_nf4_m8 & fv51_lmhead_t2_nf3_m8 vs _m across rows {5,7,8,9}.
  {
    const uint32_t tierRows = 64u, stride = 128u;
    std::vector<uint8_t> t1Pay((tierRows / 32u) * 18u * 128u * 16u);
    std::vector<uint8_t> t2Pay((tierRows / 32u) * 18u * 1536u);
    std::vector<__fp16> t1Sc((tierRows / 32u) * 18u * 32u), t2Sc((tierRows / 32u) * 18u * 32u);
    std::vector<uint32_t> perm(tierRows);
    for (auto &b : t1Pay) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto &b : t2Pay) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto &s : t1Sc) s = static_cast<__fp16>(0.04f + 0.08f * std::fabs(dist(rng)));
    for (auto &s : t2Sc) s = static_cast<__fp16>(0.04f + 0.08f * std::fabs(dist(rng)));
    for (uint32_t i = 0; i < tierRows; ++i) perm[i] = i * 2u;
    auto t1PB = upload(backend, t1Pay, "w2_t1P"), t1SB = upload(backend, t1Sc, "w2_t1S");
    auto t2PB = upload(backend, t2Pay, "w2_t2P"), t2SB = upload(backend, t2Sc, "w2_t2S");
    auto permB = upload(backend, perm, "w2_perm");

    for (const uint32_t rows : {5u, 7u, 8u, 9u}) {
      std::vector<__fp16> xr(size_t{rows} * 2304u);
      for (auto &v : xr) v = static_cast<__fp16>(dist(rng) * 2.0f);
      auto xrB = upload(backend, xr, "w2_lxr");
      auto l1R = backend.allocateBuffer(size_t{rows} * stride * sizeof(float), metal::BufferStorage::Shared, "w2_l1R");
      auto l1G = backend.allocateBuffer(size_t{rows} * stride * sizeof(float), metal::BufferStorage::Shared, "w2_l1G");
      auto l2R = backend.allocateBuffer(size_t{rows} * stride * sizeof(float), metal::BufferStorage::Shared, "w2_l2R");
      auto l2G = backend.allocateBuffer(size_t{rows} * stride * sizeof(float), metal::BufferStorage::Shared, "w2_l2G");
      std::memset(l1R.contents(), 0, l1R.sizeBytes()); std::memset(l1G.contents(), 0, l1G.sizeBytes());
      std::memset(l2R.contents(), 0, l2R.sizeBytes()); std::memset(l2G.contents(), 0, l2G.sizeBytes());
      Fv51LmHeadParams hp{.rows = rows, .tier_rows = tierRows, .perm_offset = 0u, .vocab_stride = stride, .vocab_tokens = stride, ._pad = 0u};
      metal::CommandGraph gl;
      gl.add("fv51_lmhead_t1_nf4_m", {t1PB, t1SB, xrB, permB, l1R}, hp, {tierRows / 32u, (rows + 3u) / 4u, 1u}, {192, 1, 1});
      gl.add("fv51_lmhead_t1_nf4_m8", {t1PB, t1SB, xrB, permB, l1G}, hp, {tierRows / 32u, (rows + 7u) / 8u, 1u}, {192, 1, 1});
      gl.add("fv51_lmhead_t2_nf3_m", {t2PB, t2SB, xrB, permB, l2R}, hp, {tierRows / 32u, (rows + 3u) / 4u, 1u}, {192, 1, 1});
      gl.add("fv51_lmhead_t2_nf3_m8", {t2PB, t2SB, xrB, permB, l2G}, hp, {tierRows / 32u, (rows + 7u) / 8u, 1u}, {192, 1, 1});
      runGraph(backend, gl);
      const size_t nL = size_t{rows} * stride;
      const auto *r1 = static_cast<const float *>(l1R.contents()), *g1 = static_cast<const float *>(l1G.contents());
      const auto *r2 = static_cast<const float *>(l2R.contents()), *g2 = static_cast<const float *>(l2G.contents());
      requireClose(std::vector<float>(g1, g1 + nL), std::vector<float>(r1, r1 + nL), 0.0f,
                   ("fv51_lmhead_t1_nf4_m8 EXACT (r=" + std::to_string(rows) + ")").c_str());
      requireClose(std::vector<float>(g2, g2 + nL), std::vector<float>(r2, r2 + nL), 0.0f,
                   ("fv51_lmhead_t2_nf3_m8 EXACT (r=" + std::to_string(rows) + ")").c_str());
    }
  }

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

void testMoeV8Any(metal::MetalBackend &backend) {
  std::mt19937 rng(8088);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  constexpr uint32_t kRows = 8u, kRoutes = kRows * 8u;

  std::vector<float> scores(kRows * 128u, -5.0f), bias(128u, 0.0f);
  uint32_t nextUnique = 8u;
  for (uint32_t r = 0; r < kRows; ++r) {
    uint32_t placed = 0u;
    for (uint32_t e = 0; e < 8u; ++e) {
      if (r < (8u - e)) { scores[r * 128u + e] = 10.0f - 0.1f * e; ++placed; }
    }
    while (placed < 8u) { scores[r * 128u + nextUnique] = 5.0f - 0.05f * placed; ++nextUnique; ++placed; }
  }
  for (uint32_t e = 0; e < 128u; ++e) bias[e] = 0.001f * (e & 7u);

  std::vector<__fp16> cb(16384u * 4u);
  for (auto &v : cb) v = static_cast<__fp16>(dist(rng));
  std::vector<uint32_t> meta(128u * 4u, 0u);
  std::vector<uint8_t> guPay, dnPay;
  for (uint32_t e = 0; e < nextUnique; ++e) {
    const uint32_t rGu = 4u + (e % 5u), rDn = 4u + ((e + 2u) % 5u);
    const uint32_t guOff = static_cast<uint32_t>(guPay.size()), dnOff = static_cast<uint32_t>(dnPay.size());
    meta[e * 4u + 0u] = rGu; meta[e * 4u + 1u] = rDn; meta[e * 4u + 2u] = guOff; meta[e * 4u + 3u] = dnOff;
    guPay.resize(guOff + size_t{72} * 4u * rGu * 576u);
    dnPay.resize(dnOff + size_t{72} * 2u * rDn * 576u);
    for (size_t i = guOff; i < guPay.size(); ++i) guPay[i] = static_cast<uint8_t>(rng() & 0xFF);
    for (size_t i = dnOff; i < dnPay.size(); ++i) dnPay[i] = static_cast<uint8_t>(rng() & 0xFF);
  }
  std::vector<__fp16> guAl(128u * 2304u, static_cast<__fp16>(0.08f));
  std::vector<__fp16> dnAl(128u * 2304u, static_cast<__fp16>(0.08f));
  std::vector<__fp16> xRot(kRows * 2304u), dnRot(kRoutes * 1152u);
  for (auto &v : xRot) v = static_cast<__fp16>(dist(rng) * 2.0f);
  for (size_t i = 0; i < dnRot.size(); ++i) dnRot[i] = static_cast<__fp16>(dist(rng) * ((i % 13u == 0u) ? 40.0f : 3.0f));

  auto scoresB = upload(backend, scores, "v8_sc"), biasB = upload(backend, bias, "v8_bias");
  auto cbB = upload(backend, cb, "v8_cb"), metaB = upload(backend, meta, "v8_meta");
  auto guPayB = upload(backend, guPay, "v8_guP"), dnPayB = upload(backend, dnPay, "v8_dnP");
  auto guAlB = upload(backend, guAl, "v8_guA"), dnAlB = upload(backend, dnAl, "v8_dnA");
  auto xRotB = upload(backend, xRot, "v8_xR"), dnRotB = upload(backend, dnRot, "v8_dnR");

  auto selR = backend.allocateBuffer(kRoutes * 4u, metal::BufferStorage::Shared, "v8_selR");
  auto rwR = backend.allocateBuffer(kRoutes * 4u, metal::BufferStorage::Shared, "v8_rwR");
  auto rrR = backend.allocateBuffer(kRoutes * 4u, metal::BufferStorage::Shared, "v8_rrR");
  auto guR = backend.allocateBuffer(kRoutes * 2304u * 4u, metal::BufferStorage::Shared, "v8_guR");
  auto dnR = backend.allocateBuffer(kRoutes * 2304u * 2u, metal::BufferStorage::Shared, "v8_dnR");

  Fv51MoeParams gp{.rows = kRows, .routes_per_row = 8u, .out_cols = 2304u, .in_cols = 2304u};
  Fv51MoeParams dp{.rows = kRows, .routes_per_row = 8u, .out_cols = 2304u, .in_cols = 1152u};
  {
    metal::CommandGraph gr;
    gr.add("fv51_moe_topk_route", {scoresB, biasB, selR, rwR, rrR}, gp, {kRows, 1, 1}, {128, 1, 1});
    gr.add("fv51_moe_gu", {guPayB, guAlB, metaB, selR, xRotB, cbB, guR}, gp, {72, kRoutes, 1}, {128, 1, 1});
    gr.add("fv51_moe_dn", {dnPayB, dnAlB, metaB, selR, rrR, dnRotB, cbB, dnR}, dp, {72, kRoutes, 1}, {64, 1, 1});
    runGraph(backend, gr);
  }

  {
    auto selG = backend.allocateBuffer(kRoutes * 4u, metal::BufferStorage::Shared, "v8a_selG");
    auto rwG = backend.allocateBuffer(kRoutes * 4u, metal::BufferStorage::Shared, "v8a_rwG");
    auto rrG = backend.allocateBuffer(kRoutes * 4u, metal::BufferStorage::Shared, "v8a_rrG");
    auto tilesG = backend.allocateBuffer((4ull + kRoutes * 4ull) * 16ull, metal::BufferStorage::Shared, "v8a_tG");
    auto sortedG = backend.allocateBuffer(kRoutes * 4u, metal::BufferStorage::Shared, "v8a_srtG");
    auto guG = backend.allocateBuffer(kRoutes * 2304u * 4u, metal::BufferStorage::Shared, "v8a_guG");
    auto dnG = backend.allocateBuffer(kRoutes * 2304u * 2u, metal::BufferStorage::Shared, "v8a_dnG");
    std::memset(guG.contents(), 0x7F, guG.sizeBytes());
    std::memset(dnG.contents(), 0xFF, dnG.sizeBytes());

    metal::CommandGraph ga;
    const metal::IndirectGrid gAny{tilesG, 0};
    ga.add("fv51_moe_topk_group_v8_any", {scoresB, biasB, selG, rwG, rrG, tilesG, sortedG}, gp, {1, 1, 1}, {128, 1, 1});
    ga.add("fv51_moe_gu_any", {guPayB, guAlB, metaB, tilesG, sortedG, xRotB, cbB, guG}, gp, {72, kRoutes, 1}, gAny, {128, 1, 1});
    ga.add("fv51_moe_dn_any", {dnPayB, dnAlB, metaB, tilesG, sortedG, rrG, dnRotB, cbB, dnG}, dp, {72, kRoutes, 1}, gAny, {64, 1, 1});
    runGraph(backend, ga);

    if (std::memcmp(selG.contents(), selR.contents(), kRoutes * 4u) != 0)
      throw std::runtime_error("fv51_moe_topk_group_v8_any selected mismatch");
    if (std::memcmp(rrG.contents(), rrR.contents(), kRoutes * 4u) != 0)
      throw std::runtime_error("fv51_moe_topk_group_v8_any route_rows mismatch");
    const auto *tp = static_cast<const uint32_t *>(tilesG.contents());
    const uint32_t nTiles = tp[1];
    uint32_t prevBucket = 3u;
    for (uint32_t i = 0; i < nTiles; ++i) {
      const uint32_t lv = tp[(1u + i) * 4u + 2u];
      if (lv < 1u || lv > 4u) throw std::runtime_error("fv51_moe_topk_group_v8_any invalid tile live");
      const uint32_t bucket = (lv >= 3u) ? 3u : lv;
      if (bucket > prevBucket) throw std::runtime_error("fv51_moe_topk_group_v8_any violated LPT order");
      prevBucket = bucket;
    }
    const auto *wr = static_cast<const float *>(rwR.contents()), *wg = static_cast<const float *>(rwG.contents());
    requireClose(std::vector<float>(wg, wg + kRoutes), std::vector<float>(wr, wr + kRoutes), 1e-6f,
                 "fv51_moe_topk_group_v8_any weights");
    const size_t n = kRoutes * 2304u;
    const auto *pgr = static_cast<const float *>(guR.contents()), *pgg = static_cast<const float *>(guG.contents());
    requireClose(std::vector<float>(pgg, pgg + n), std::vector<float>(pgr, pgr + n), 2e-3f,
                 "fv51_moe_gu_any vs fv51_moe_gu");
    const auto *pdr = static_cast<const uint16_t *>(dnR.contents()), *pdg = static_cast<const uint16_t *>(dnG.contents());
    std::vector<float> vr(n), vg(n);
    for (size_t i = 0; i < n; ++i) { vr[i] = bfloat16ToFloat(pdr[i]); vg[i] = bfloat16ToFloat(pdg[i]); }
    requireCloseRel(vg, vr, 1e-2f, 1e-2f, "fv51_moe_dn_any vs fv51_moe_dn (saturated)");
  }

  // Explicit FP64-checked saturated overflow test on fv51_moe_dn_any (1200h x 3.5h, counts={4,3,2,1}).
  {
    const uint32_t sRows = 4u, sRoutes = 32u;
    std::vector<float> sScores(sRows * 128u, -5.0f), sBias(128u, 0.0f);
    uint32_t nu = 4u;
    for (uint32_t r = 0; r < sRows; ++r) {
      uint32_t pl = 0u;
      for (uint32_t e = 0; e < 4u; ++e) {
        if (r < (4u - e)) { sScores[r * 128u + e] = 10.0f - 0.1f * e; ++pl; }
      }
      while (pl < 8u) { sScores[r * 128u + nu] = 5.0f - 0.05f * pl; ++nu; ++pl; }
    }
    std::vector<__fp16> sCb(16384u * 4u, static_cast<__fp16>(3.5f));
    std::vector<__fp16> sAl(128u * 2304u, static_cast<__fp16>(0.05f));
    std::vector<__fp16> sRot(sRoutes * 1152u, static_cast<__fp16>(1200.0f));
    std::vector<uint32_t> sMeta(128u * 4u, 0u);
    const size_t eBytes = size_t{72} * 2u * 4u * 576u;
    std::vector<uint8_t> sPay(size_t{nu} * eBytes);
    for (uint32_t e = 0; e < nu; ++e) { sMeta[e * 4u] = sMeta[e * 4u + 1u] = 4u; sMeta[e * 4u + 3u] = uint32_t(e * eBytes); }
    for (auto &b : sPay) b = static_cast<uint8_t>(rng() & 0xFF);
    auto sScB = upload(backend, sScores, "sa_sc"), sBiB = upload(backend, sBias, "sa_bi");
    auto sCbB = upload(backend, sCb, "sa_cb"), sAlB = upload(backend, sAl, "sa_al"), sRotB = upload(backend, sRot, "sa_rot");
    auto sMetaB = upload(backend, sMeta, "sa_m"), sPayB = upload(backend, sPay, "sa_p");
    auto sSelB = backend.allocateBuffer(sRoutes * 4u, metal::BufferStorage::Shared, "sa_sel");
    auto sRwB = backend.allocateBuffer(sRoutes * 4u, metal::BufferStorage::Shared, "sa_rw");
    auto sRrB = backend.allocateBuffer(sRoutes * 4u, metal::BufferStorage::Shared, "sa_rr");
    auto sTilesB = backend.allocateBuffer((4ull + sRoutes * 4ull) * 16ull, metal::BufferStorage::Shared, "sa_t");
    auto sSortB = backend.allocateBuffer(sRoutes * 4u, metal::BufferStorage::Shared, "sa_s");
    auto sOutB = backend.allocateBuffer(size_t{sRoutes} * 2304u * 2u, metal::BufferStorage::Shared, "sa_o");
    Fv51MoeParams sdp{.rows = sRows, .routes_per_row = 8u, .out_cols = 2304u, .in_cols = 1152u};
    const metal::IndirectGrid gAny{sTilesB, 0};
    metal::CommandGraph gs;
    gs.add("fv51_moe_topk_group_v8_any", {sScB, sBiB, sSelB, sRwB, sRrB, sTilesB, sSortB}, sdp, {1, 1, 1}, {128, 1, 1});
    gs.add("fv51_moe_dn_any", {sPayB, sAlB, sMetaB, sTilesB, sSortB, sRrB, sRotB, sCbB, sOutB}, sdp, {72, sRoutes, 1}, gAny, {64, 1, 1});
    runGraph(backend, gs);
    const auto *selP = static_cast<const uint32_t *>(sSelB.contents());
    const auto *gotP = static_cast<const uint16_t *>(sOutB.contents());
    std::vector<float> cpuDn, gpuDn;
    for (uint32_t rt : {0u, 1u, 2u, 3u, 4u, 8u, 16u, 24u}) {
      const uint32_t e = selP[rt];
      const uint8_t *ePay = sPay.data() + sMeta[e * 4u + 3u];
      for (uint32_t rb : {0u, 35u, 71u}) {
        for (uint32_t lane = 0; lane < 32u; ++lane) {
          const uint32_t col = rb * 32u + lane;
          double sum = 0.0;
          for (uint32_t sg = 0; sg < 2u; ++sg)
            sum += trellisChunkR4DotCpu(ePay + (size_t{rb} * 2u + sg) * 4u * 576u, lane, sRot.data() + size_t{rt} * 1152u + sg * 576u, sCb.data());
          cpuDn.push_back(static_cast<float>(sum * static_cast<double>(sAl[e * 2304u + col]) * kTrellisScale));
          gpuDn.push_back(bfloat16ToFloat(gotP[size_t{rt} * 2304u + col]));
        }
      }
    }
    requireCloseRel(gpuDn, cpuDn, 1e-1f, 1e-2f, "fv51_moe_dn_any saturated CPU ref (live=1..4)");
  }
}

void testLmHeadT3M8(metal::MetalBackend &backend) {
  std::mt19937 rng(994422);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  const uint32_t tierRows = 64u, stride = 128u;
  std::vector<uint8_t> t3P((tierRows / 32u) * 4u * 4608u);
  std::vector<__fp16> t3A(tierRows, static_cast<__fp16>(0.05f));
  std::vector<__fp16> cb(16384u * 4u);
  std::vector<uint32_t> perm(tierRows);
  for (auto &b : t3P) b = static_cast<uint8_t>(rng() & 0xFF);
  for (auto &v : cb) v = static_cast<__fp16>(dist(rng));
  for (uint32_t i = 0; i < tierRows; ++i) perm[i] = i * 2u;
  auto t3PB = upload(backend, t3P, "t3m8_P"), t3AB = upload(backend, t3A, "t3m8_A");
  auto cbB = upload(backend, cb, "t3m8_cb"), permB = upload(backend, perm, "t3m8_perm");

  for (const uint32_t rows : {5u, 7u, 8u, 9u}) {
    std::vector<__fp16> xr(size_t{rows} * 2304u);
    for (auto &v : xr) v = static_cast<__fp16>(dist(rng) * 2.0f);
    auto xrB = upload(backend, xr, "t3m8_xr");
    auto l3R = backend.allocateBuffer(size_t{rows} * stride * 4u, metal::BufferStorage::Shared, "t3m8_R");
    auto l3G = backend.allocateBuffer(size_t{rows} * stride * 4u, metal::BufferStorage::Shared, "t3m8_G");
    std::memset(l3R.contents(), 0, l3R.sizeBytes());
    std::memset(l3G.contents(), 0, l3G.sizeBytes());
    Fv51LmHeadParams hp{.rows = rows, .tier_rows = tierRows, .perm_offset = 0u, .vocab_stride = stride, .vocab_tokens = stride, ._pad = 0u};
    metal::CommandGraph gl;
    gl.add("fv51_lmhead_t3_trellis_m", {t3PB, t3AB, xrB, cbB, permB, l3R}, hp, {tierRows / 32u, (rows + 3u) / 4u, 1u}, {128, 1, 1});
    gl.add("fv51_lmhead_t3_trellis_m8", {t3PB, t3AB, xrB, cbB, permB, l3G}, hp, {tierRows / 32u, (rows + 7u) / 8u, 1u}, {128, 1, 1});
    runGraph(backend, gl);
    const size_t nL = size_t{rows} * stride;
    const auto *pa = static_cast<const float *>(l3G.contents()), *pb = static_cast<const float *>(l3R.contents());
    requireClose(std::vector<float>(pa, pa + nL), std::vector<float>(pb, pb + nL), 1e-5f,
                 ("fv51_lmhead_t3_trellis_m8 (r=" + std::to_string(rows) + ")").c_str());
  }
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
  testNf4AndNf5Mpp(backend);
  testR51AndSwigluV2(backend);
  testMoeFusedM1(backend);
  testNf4AndNf5Mpp128(backend);
  testMoeMppDirectM32AllRatesAndSizes(backend);
  testLmHeadT1T2M8(backend);
  testMoeV8Any(backend);
  testLmHeadT3M8(backend);
  testModelDescriptorFv51();
  std::printf("ALL FV51 TESTS PASSED!\n");
  return 0;
}
