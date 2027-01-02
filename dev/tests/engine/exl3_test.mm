// GPU-validated parity tests for EXL3 trellis quantization:
// 1. Exhaustive 65,536-codeword fp16 parity for MUL1 and MCG.
// 2. 16x16 tile circular bit-stream unpacking across integer and fractional rates (n = 16..128).
// 3. Production exl3_embed & exl3_embed_f32 (ngram_codec 256-dim rotated rings, K = 2, 3, 4, 6, 8).
// 4. Production exl3_linear: decode (splits=1), split-K (splits=4) + finish, and sgmatrix prefill (rows=13, 32, 45),
//    covering None / Residual / Float32 epilogues and col_offset / out_stride slicing.
// 5. Production exl3_moe: fused gather+rotate, m8/m32 up (fused ClampedSquare + suh2 + H_128), and m8/m32 down
//    across both resident and 2-chunk streamed ExpertStore layouts.
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Exl3.h"
#include "metal/abi/MoE.h"
#include "model/Exl3Image.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "ops/Embedding.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::IndirectGrid;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;

void require(bool ok, const std::string &message) {
  if (!ok) throw std::runtime_error(message);
}

float fp16ToF32(uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, sizeof(h));
  return static_cast<float>(h);
}

uint16_t f32ToFp16(float v) {
  const auto h = static_cast<_Float16>(v);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

float bf16ToF32(uint16_t bits) {
  const uint32_t u = uint32_t{bits} << 16;
  float v = 0.0f;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

uint16_t f32ToBf16(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

uint16_t cpuDecodeMul1(uint16_t cw) {
  const uint32_t mixed = uint32_t{cw} * 0x83DCD12Du;
  const uint32_t bsum = (mixed & 0xFFu) + ((mixed >> 8) & 0xFFu) + ((mixed >> 16) & 0xFFu) + (mixed >> 24);
  const float h = fp16ToF32(static_cast<uint16_t>(0x6400u + bsum));
  const float inv = fp16ToF32(0x1EEEu);
  const float bias = fp16ToF32(0xC931u);
  return f32ToFp16(std::fma(h, inv, bias));
}

uint16_t cpuDecodeMcg(uint16_t cw) {
  const uint32_t mixed = uint32_t{cw} * 0xCBAC1FEDu;
  const uint32_t pair = 0x3B603B60u ^ (mixed & 0x8FFF8FFFu);
  const float lo = fp16ToF32(static_cast<uint16_t>(pair & 0xFFFFu));
  const float hi = fp16ToF32(static_cast<uint16_t>(pair >> 16));
  return f32ToFp16(lo + hi);
}

void cpuDecodeTile(const uint16_t *words16, uint32_t nHalfwords, uint32_t codebook, uint16_t out[256]) {
  const uint32_t nWords = nHalfwords / 2u;
  const uint32_t totalBits = nHalfwords * 16u;
  auto word32 = [&](uint32_t idx) -> uint32_t {
    return uint32_t{words16[idx * 2u]} | (uint32_t{words16[idx * 2u + 1u]} << 16);
  };
  uint16_t cws[256];
  for (uint32_t pair = 0; pair < 128; ++pair) {
    const uint32_t e0 = ((pair * 2u + 1u) * nHalfwords) >> 4u;
    const uint32_t e1 = ((pair * 2u + 2u) * nHalfwords) >> 4u;
    const uint32_t bit0 = e0 + totalBits - 16u;
    const uint32_t bit2 = e1 + totalBits;
    const uint32_t idx0 = bit0 / 32u;
    const uint32_t idx1 = (bit2 - 1u) / 32u;
    const uint32_t shift = (idx1 + 1u) * 32u - bit2;
    const uint64_t merged = (uint64_t{word32(idx0 % nWords)} << 32) | uint64_t{word32(idx1 % nWords)};
    const uint32_t funnel = static_cast<uint32_t>(merged >> shift);
    const uint32_t fresh = e1 - e0;
    cws[pair * 2u] = static_cast<uint16_t>((funnel >> fresh) & 0xFFFFu);
    cws[pair * 2u + 1u] = static_cast<uint16_t>(funnel & 0xFFFFu);
  }
  for (uint32_t thread = 0; thread < 32; ++thread) {
    const uint32_t row0 = (thread % 4u) * 2u;
    const uint32_t col0 = thread / 4u;
    const uint32_t base = thread * 8u;
    const uint32_t coords[8][2] = {
        {row0 + 0u, col0 + 0u}, {row0 + 1u, col0 + 0u}, {row0 + 8u, col0 + 0u}, {row0 + 9u, col0 + 0u},
        {row0 + 0u, col0 + 8u}, {row0 + 1u, col0 + 8u}, {row0 + 8u, col0 + 8u}, {row0 + 9u, col0 + 8u},
    };
    for (uint32_t j = 0; j < 8; ++j) {
      const uint16_t val = codebook == Exl3Mcg ? cpuDecodeMcg(cws[base + j]) : cpuDecodeMul1(cws[base + j]);
      out[coords[j][0] * 16u + coords[j][1]] = val;
    }
  }
}

void cpuHadamard(double *v, uint32_t n) {
  for (uint32_t h = 1; h < n; h <<= 1) {
    for (uint32_t i = 0; i < n; i += h * 2) {
      for (uint32_t j = i; j < i + h; ++j) {
        const double a = v[j], b = v[j + h];
        v[j] = a + b;
        v[j + h] = a - b;
      }
    }
  }
  const double scale = 1.0 / std::sqrt(static_cast<double>(n));
  for (uint32_t i = 0; i < n; ++i) v[i] *= scale;
}

// Reconstructs dense fp64 W[K, N] = diag(suh) * H_128 * W_inner * H_128 * diag(svh).
std::vector<double> cpuReconstructMatrix(const uint16_t *trellis, const uint16_t *suh, const uint16_t *svh,
                                         uint32_t K, uint32_t N, uint32_t nHalfwords, uint32_t codebook) {
  const uint32_t inTiles = K / 16u, outTiles = N / 16u;
  std::vector<double> w(uint64_t{K} * N, 0.0);
  for (uint32_t tk = 0; tk < inTiles; ++tk) {
    for (uint32_t tn = 0; tn < outTiles; ++tn) {
      uint16_t tile[256];
      cpuDecodeTile(trellis + (uint64_t{tk} * outTiles + tn) * nHalfwords, nHalfwords, codebook, tile);
      for (uint32_t r = 0; r < 16; ++r)
        for (uint32_t c = 0; c < 16; ++c) w[(tk * 16 + r) * N + tn * 16 + c] = fp16ToF32(tile[r * 16 + c]);
    }
  }
  std::vector<double> colBuf(128);
  for (uint32_t c = 0; c < N; ++c) {
    for (uint32_t kb = 0; kb < K; kb += 128) {
      for (uint32_t i = 0; i < 128; ++i) colBuf[i] = w[(kb + i) * N + c];
      cpuHadamard(colBuf.data(), 128);
      for (uint32_t i = 0; i < 128; ++i) w[(kb + i) * N + c] = colBuf[i] * fp16ToF32(suh[kb + i]);
    }
  }
  for (uint32_t r = 0; r < K; ++r) {
    for (uint32_t nb = 0; nb < N; nb += 128) cpuHadamard(w.data() + r * N + nb, 128);
    for (uint32_t c = 0; c < N; ++c) w[r * N + c] *= fp16ToF32(svh[c]);
  }
  return w;
}

template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &data) {
  MetalBuffer buf = backend.allocateBuffer(data.size() * sizeof(T), BufferStorage::Shared, "exl3-test");
  std::memcpy(buf.contents(), data.data(), data.size() * sizeof(T));
  return buf;
}

// Repacks K-major [E, K/16, N/16, n] into output-tile-major [E, N/16, K/16, n].
std::vector<uint16_t> toTileMajor(const std::vector<uint16_t> &src, uint32_t experts, uint32_t inTiles,
                                  uint32_t outTiles, uint32_t nHw) {
  std::vector<uint16_t> dst(src.size());
  const size_t expertHw = size_t{inTiles} * outTiles * nHw;
  for (uint32_t e = 0; e < experts; ++e)
    for (uint32_t tk = 0; tk < inTiles; ++tk)
      for (uint32_t tn = 0; tn < outTiles; ++tn)
        std::memcpy(dst.data() + e * expertHw + (size_t{tn} * inTiles + tk) * nHw,
                    src.data() + e * expertHw + (size_t{tk} * outTiles + tn) * nHw, nHw * sizeof(uint16_t));
  return dst;
}

void testCodebooks(MetalBackend &backend) {
  for (const uint32_t cb : {uint32_t{Exl3Mul1}, uint32_t{Exl3Mcg}}) {
    MetalBuffer out = backend.allocateBuffer(65536 * sizeof(uint16_t), BufferStorage::Shared, "exl3-cb");
    CommandGraph graph;
    graph.add("exl3_test_codebook", {out}, cb, {32768, 1, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *got = static_cast<const uint16_t *>(out.contents());
    uint32_t mismatches = 0;
    for (uint32_t cw = 0; cw < 65536; ++cw) {
      const uint16_t want = cb == Exl3Mcg ? cpuDecodeMcg(static_cast<uint16_t>(cw))
                                          : cpuDecodeMul1(static_cast<uint16_t>(cw));
      if (got[cw] != want) ++mismatches;
    }
    std::cout << "codebook " << (cb == Exl3Mcg ? "mcg" : "mul1") << ": " << mismatches << " / 65536 mismatches ok\n";
    require(mismatches == 0, "EXL3 codebook mismatch");
  }
}

void testDecodeTiles(MetalBackend &backend) {
  std::mt19937 rng(0xE3130001u);
  const std::vector<uint32_t> rates = {16, 24, 32, 40, 44, 48, 64, 96, 104, 128};
  constexpr uint32_t kTiles = 16;
  for (const uint32_t cb : {uint32_t{Exl3Mul1}, uint32_t{Exl3Mcg}}) {
    for (const uint32_t n : rates) {
      std::vector<uint16_t> packed(kTiles * n);
      for (uint16_t &w : packed) w = static_cast<uint16_t>(rng());
      MetalBuffer inBuf = upload(backend, packed);
      MetalBuffer outBuf = backend.allocateBuffer(kTiles * 256 * sizeof(uint16_t), BufferStorage::Shared, "exl3-tiles");
      struct Params {
        uint32_t tiles, n_halfwords, codebook;
      };
      CommandGraph graph;
      graph.add("exl3_test_decode_tiles", {inBuf, outBuf}, Params{kTiles, n, cb}, {kTiles, 1, 1}, {32, 1, 1});
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

      const auto *got = static_cast<const uint16_t *>(outBuf.contents());
      uint32_t mismatches = 0;
      for (uint32_t t = 0; t < kTiles; ++t) {
        uint16_t want[256];
        cpuDecodeTile(packed.data() + t * n, n, cb, want);
        for (uint32_t i = 0; i < 256; ++i)
          if (got[t * 256 + i] != want[i]) ++mismatches;
      }
      require(mismatches == 0, "EXL3 tile decode mismatch at n=" + std::to_string(n));
    }
    std::cout << "tile decode (" << (cb == Exl3Mcg ? "mcg" : "mul1") << ", 10 rates n=16..128): 0 mismatches ok\n";
  }
}

void testProductionEmbed(MetalBackend &backend) {
  std::mt19937 rng(0xE3130003u);
  constexpr uint32_t kVocab = 11, kRows = 5, kGroups = 12, kHidden = 3072;
  const std::vector<uint32_t> tokens = {7, 0, 10, 3, 7};
  for (const uint32_t kBits : {2u, 3u, 4u, 6u, 8u}) {
    const uint32_t groupWords = exl3_embed_group_halfwords(kBits);
    const uint32_t rowWords = kGroups * groupWords;
    std::vector<uint16_t> table(kVocab * rowWords);
    for (uint32_t v = 0; v < kVocab; ++v) {
      for (uint32_t g = 0; g < kGroups; ++g) {
        uint16_t *gw = table.data() + v * rowWords + g * groupWords;
        gw[0] = f32ToFp16(0.01f + 0.05f * static_cast<float>(rng() & 255u) / 255.0f);
        for (uint32_t i = 1; i < groupWords; ++i) gw[i] = static_cast<uint16_t>(rng());
      }
    }
    std::vector<uint16_t> signs(kGroups * 256);
    for (uint16_t &s : signs) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);

    MetalBuffer tokBuf = upload(backend, tokens);
    MetalBuffer tabBuf = upload(backend, table);
    MetalBuffer signsBuf = upload(backend, signs);
    MetalBuffer outBf = backend.allocateBuffer(kRows * kHidden * sizeof(uint16_t), BufferStorage::Shared, "exl3-emb");
    MetalBuffer outF32 = backend.allocateBuffer(kRows * kHidden * sizeof(float), BufferStorage::Shared, "exl3-emb-f32");
    const Exl3EmbedParams params{kRows, kHidden, kGroups, kBits, rowWords};
    CommandGraph graph;
    graph.add("exl3_embed", {tokBuf, tabBuf, signsBuf, outBf}, params, {kGroups, kRows, 1}, {256, 1, 1});
    graph.add("exl3_embed_f32", {tokBuf, tabBuf, signsBuf, outF32}, params, {kGroups, kRows, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

    const auto *gotBf = static_cast<const uint16_t *>(outBf.contents());
    const auto *gotF32 = static_cast<const float *>(outF32.contents());
    uint32_t beyond1Ulp = 0;
    double maxF32Err = 0.0;
    const uint32_t streamWords = 16u * kBits, mask = (1u << kBits) - 1u, numSyms = (15u + kBits) / kBits;
    for (uint32_t r = 0; r < kRows; ++r) {
      for (uint32_t g = 0; g < kGroups; ++g) {
        const uint16_t *gw = table.data() + tokens[r] * rowWords + g * groupWords;
        const double scale = fp16ToF32(gw[0]);
        const uint16_t *stream = gw + 1;
        uint32_t syms[256];
        for (uint32_t i = 0; i < 256; ++i) {
          const uint32_t bit = i * kBits, w = bit >> 4u, sh = bit & 15u;
          syms[i] = ((uint32_t{stream[w]} | (uint32_t{stream[(w + 1u) % streamWords]} << 16u)) >> sh) & mask;
        }
        double vals[256];
        for (uint32_t i = 0; i < 256; ++i) {
          uint32_t state = 0;
          for (uint32_t j = 0; j < numSyms; ++j) state |= syms[(i - j) & 255u] << (j * kBits);
          vals[i] = static_cast<double>(fp16ToF32(cpuDecodeMul1(static_cast<uint16_t>(state & 0xFFFFu)))) * scale;
        }
        cpuHadamard(vals, 256);
        for (uint32_t i = 0; i < 256; ++i) {
          const double ref = vals[i] * static_cast<double>(fp16ToF32(signs[g * 256 + i]));
          const uint16_t refBf = f32ToBf16(static_cast<float>(ref));
          const uint16_t actBf = gotBf[r * kHidden + g * 256 + i];
          if (std::abs(static_cast<int32_t>(actBf) - static_cast<int32_t>(refBf)) > 1) ++beyond1Ulp;
          maxF32Err = std::max(maxF32Err, std::fabs(static_cast<double>(gotF32[r * kHidden + g * 256 + i]) - ref));
        }
      }
    }
    std::cout << "exl3_embed[_f32] K=" << kBits << ": beyond_1_bf16_ulp=" << beyond1Ulp
              << " max_f32_err=" << maxF32Err << " ok\n";
    require(beyond1Ulp == 0 && maxF32Err < 1e-5, "EXL3 production embed mismatch");
  }
}

void testProductionLinear(MetalBackend &backend) {
  std::mt19937 rng(0xE3130004u);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  constexpr uint32_t kK = 384, kN = 256, kColOffset = 128, kOutStride = 512;
  const uint32_t inTiles = kK / 16u, outTiles = kN / 16u;

  struct Case {
    const char *label;
    uint32_t cb, n, rows, splits, epilogue;
    bool prefill;
  };
  const std::vector<Case> cases = {
      {"decode-mul1-n40-r1", Exl3Mul1, 40, 1, 1, Exl3EpilogueNone, false},
      {"decode-mul1-n64-r5-res", Exl3Mul1, 64, 5, 1, Exl3EpilogueResidual, false},
      {"decode-mul1-n96-r8-f32", Exl3Mul1, 96, 8, 1, Exl3EpilogueFloat32, false},
      {"decode-mcg-n40-r2", Exl3Mcg, 40, 2, 1, Exl3EpilogueNone, false},
      {"split4-mul1-n40-r1", Exl3Mul1, 40, 1, 4, Exl3EpilogueNone, false},
      {"split4-mul1-n64-r4-res", Exl3Mul1, 64, 4, 4, Exl3EpilogueResidual, false},
      {"split4-mcg-n96-r8-f32", Exl3Mcg, 96, 8, 4, Exl3EpilogueFloat32, false},
      {"prefill-mul1-n40-r13", Exl3Mul1, 40, 13, 1, Exl3EpilogueNone, true},
      {"prefill-mul1-n64-r32-res", Exl3Mul1, 64, 32, 1, Exl3EpilogueResidual, true},
      {"prefill-mul1-n96-r45-f32", Exl3Mul1, 96, 45, 1, Exl3EpilogueFloat32, true},
      {"prefill-mcg-n128-r19", Exl3Mcg, 128, 19, 1, Exl3EpilogueNone, true},
  };

  for (const Case &c : cases) {
    std::vector<uint16_t> trellis(inTiles * outTiles * c.n);
    for (uint16_t &w : trellis) w = static_cast<uint16_t>(rng());
    std::vector<uint16_t> suh(kK), svh(kN), input(c.rows * kK), residual(c.rows * kOutStride);
    for (uint16_t &s : suh) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);
    for (uint16_t &s : svh) s = f32ToFp16(((rng() & 1u) ? 1.0f : -1.0f) * (0.05f + 0.1f * std::fabs(dist(rng))));
    for (uint16_t &x : input) x = f32ToBf16(dist(rng));
    for (uint16_t &x : residual) x = f32ToBf16(dist(rng));

    const bool isF32 = c.epilogue == Exl3EpilogueFloat32;
    MetalBuffer inBuf = upload(backend, input);
    MetalBuffer suhBuf = upload(backend, suh);
    MetalBuffer svhBuf = upload(backend, svh);
    MetalBuffer trelBuf = upload(backend, toTileMajor(trellis, 1, inTiles, outTiles, c.n));
    MetalBuffer resBuf = upload(backend, residual);
    MetalBuffer rotBuf = backend.allocateBuffer(c.rows * kK * sizeof(uint16_t), BufferStorage::Shared, "exl3-rot");
    const uint64_t outBytes = uint64_t{c.rows} * kOutStride * (isF32 ? sizeof(float) : sizeof(uint16_t));
    MetalBuffer outBuf = backend.allocateBuffer(outBytes, BufferStorage::Shared, "exl3-out");
    std::memset(outBuf.contents(), 0, outBytes);

    const std::string cbName = c.cb == Exl3Mcg ? "mcg" : "mul1";
    const Exl3LinearParams lp{c.rows, kK, kN, kOutStride, kColOffset, c.n, c.splits, c.epilogue};
    CommandGraph graph;
    graph.add("exl3_rotate_in", {inBuf, suhBuf, rotBuf}, Exl3RotateParams{kK, c.rows}, {kK / 128u, c.rows, 1},
              {EXL3_HAD_THREADS, 1, 1});
    MetalBuffer partBuf =
        c.splits > 1
            ? backend.allocateBuffer(uint64_t{c.splits} * c.rows * kN * sizeof(float), BufferStorage::Shared, "exl3-part")
            : outBuf;
    MetalBuffer cntBuf =
        c.splits > 1
            ? backend.allocateBuffer(uint64_t{kN / EXL3_OUTPUT_BLOCK} * sizeof(uint32_t), BufferStorage::Shared, "exl3-cnt")
            : outBuf;
    if (c.splits > 1) std::memset(cntBuf.contents(), 0, cntBuf.sizeBytes());
    if (c.prefill) {
      graph.add("exl3_linear_prefill_" + cbName, {rotBuf, trelBuf, svhBuf, outBuf, resBuf}, lp,
                {kN / 128u, (c.rows + EXL3_PREFILL_ROWS - 1u) / EXL3_PREFILL_ROWS, 1}, {128, 1, 1});
      graph.specialize({{EXL3_CONSTANT_RATE, exl3_fixed_rate(c.n)}});
    } else {
      const std::string kname = (c.rows > 4u ? "exl3_linear_decode_smat_" : "exl3_linear_decode_") + cbName;
      graph.add(kname, {rotBuf, trelBuf, svhBuf, outBuf, resBuf, partBuf, cntBuf}, lp, {kN / 128u, c.splits, 1},
                {128, 1, 1});
      graph.specialize({{EXL3_CONSTANT_RATE, exl3_fixed_rate(c.n)}});
    }
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    if (c.splits > 1) {
      const auto *cnt = static_cast<const uint32_t *>(cntBuf.contents());
      for (uint32_t b = 0; b < kN / EXL3_OUTPUT_BLOCK; ++b)
        require(cnt[b] == 0u, std::string("EXL3 split counter not reset for ") + c.label);
    }

    const std::vector<double> w = cpuReconstructMatrix(trellis.data(), suh.data(), svh.data(), kK, kN, c.n, c.cb);
    double sumSqErr = 0.0, sumSqRef = 0.0, maxAbs = 0.0;
    for (uint32_t r = 0; r < c.rows; ++r) {
      for (uint32_t col = 0; col < kN; ++col) {
        double ref = 0.0;
        for (uint32_t k = 0; k < kK; ++k) ref += static_cast<double>(bf16ToF32(input[r * kK + k])) * w[k * kN + col];
        const uint64_t dst = uint64_t{r} * kOutStride + kColOffset + col;
        if (c.epilogue == Exl3EpilogueResidual) ref += bf16ToF32(residual[dst]);
        const double actual = isF32 ? static_cast<const float *>(outBuf.contents())[dst]
                                    : bf16ToF32(static_cast<const uint16_t *>(outBuf.contents())[dst]);
        const double diff = actual - ref;
        sumSqErr += diff * diff;
        sumSqRef += ref * ref;
        maxAbs = std::max(maxAbs, std::fabs(diff));
      }
    }
    const double relRmse = std::sqrt(sumSqErr / sumSqRef);
    std::cout << "exl3_linear " << c.label << ": rel_rmse=" << relRmse << " max_abs=" << maxAbs << " ok\n";
    require(relRmse < 0.005, std::string("EXL3 linear error too high for ") + c.label);
  }
}

void testProductionMoe(MetalBackend &backend, uint32_t tileRows, uint32_t cb, uint32_t nHw, bool multiChunk) {
  std::mt19937 rng(0xE3130010u + tileRows * 17u + cb * 31u + (multiChunk ? 7u : 0u));
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
  constexpr uint32_t E = 4, K = 256, I = 512, topK = 1;
  const uint32_t upTileHw = (K / 16u) * (I / 16u) * nHw;
  const uint32_t dnTileHw = (I / 16u) * (K / 16u) * nHw;

  std::vector<uint16_t> upTrel(E * upTileHw), dnTrel(E * dnTileHw);
  std::vector<uint16_t> upSuh(E * K), upSvh(E * I), dnSuh(E * I), dnSvh(E * K);
  for (uint16_t &w : upTrel) w = static_cast<uint16_t>(rng());
  for (uint16_t &w : dnTrel) w = static_cast<uint16_t>(rng());
  for (uint16_t &s : upSuh) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);
  for (uint16_t &s : dnSuh) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);
  for (uint16_t &s : upSvh) s = f32ToFp16(((rng() & 1u) ? 1.0f : -1.0f) * (0.08f + 0.08f * std::fabs(dist(rng))));
  for (uint16_t &s : dnSvh) s = f32ToFp16(((rng() & 1u) ? 1.0f : -1.0f) * (0.05f + 0.05f * std::fabs(dist(rng))));

  // Tile row counts exercise both small-tile GEMV (1..4) and sgmatrix (7, 13, 29) in m32.
  const std::vector<uint32_t> tileRowCounts = (tileRows <= 8) ? std::vector<uint32_t>{1, 2, 4, 7}
                                                              : std::vector<uint32_t>{1, 3, 7, 13, 29, 4};
  uint32_t totalRoutes = 0;
  for (uint32_t r : tileRowCounts) totalRoutes += r;
  std::vector<uint16_t> input(totalRoutes * K);
  for (uint16_t &x : input) x = f32ToBf16(dist(rng));

  std::vector<MoeTileDescriptor> tiles;
  std::vector<uint32_t> groupedRoutes(totalRoutes);
  uint32_t cursor = 0;
  for (uint32_t ti = 0; ti < tileRowCounts.size(); ++ti) {
    tiles.push_back(MoeTileDescriptor{.expert = ti % E, .rows = tileRowCounts[ti], .first_row = cursor});
    for (uint32_t r = 0; r < tileRowCounts[ti]; ++r) groupedRoutes[cursor + r] = (cursor + r) * topK;
    cursor += tileRowCounts[ti];
  }
  const uint32_t numTiles = static_cast<uint32_t>(tiles.size());
  const uint32_t residentTiles = multiChunk ? numTiles / 2u : numTiles;

  MoeTileCount tc{};
  tc.tiles = numTiles;
  tc.resident = residentTiles;
  tc.gate_up_grid[0] = I / EXL3_OUTPUT_BLOCK; tc.gate_up_grid[1] = numTiles; tc.gate_up_grid[2] = 1;
  tc.down_grid[0] = K / EXL3_OUTPUT_BLOCK; tc.down_grid[1] = numTiles; tc.down_grid[2] = 1;
  tc.resident_gate_up_grid[0] = I / EXL3_OUTPUT_BLOCK; tc.resident_gate_up_grid[1] = residentTiles; tc.resident_gate_up_grid[2] = 1;
  tc.resident_down_grid[0] = K / EXL3_OUTPUT_BLOCK; tc.resident_down_grid[1] = residentTiles; tc.resident_down_grid[2] = 1;
  tc.loaded_gate_up_grid[0] = I / EXL3_OUTPUT_BLOCK; tc.loaded_gate_up_grid[1] = numTiles - residentTiles; tc.loaded_gate_up_grid[2] = 1;
  tc.loaded_down_grid[0] = K / EXL3_OUTPUT_BLOCK; tc.loaded_down_grid[1] = numTiles - residentTiles; tc.loaded_down_grid[2] = 1;

  MetalBuffer upW0 = upload(backend, toTileMajor(upTrel, E, K / 16u, I / 16u, nHw)), upW1 = upload(backend, upSuh),
              upMeta = upload(backend, upSvh);
  MetalBuffer dnW0 = upload(backend, toTileMajor(dnTrel, E, I / 16u, K / 16u, nHw)), dnW1 = upload(backend, dnSuh),
              dnMeta = upload(backend, dnSvh);

  std::vector<uint32_t> slotMap(E);
  for (uint32_t e = 0; e < E; ++e) slotMap[e] = e;
  uint32_t floorSlots = E, chunkSlots = E;
  std::vector<MetalBuffer> chunkPlanes;
  if (!multiChunk) {
    chunkPlanes = {upW0, upW1, upMeta, upW0, upW1, upMeta, dnW0, dnW1, dnMeta};
  } else {
    floorSlots = 2;
    chunkSlots = 2;
    const uint64_t u0c = uint64_t{2} * upTileHw * 2, u1c = uint64_t{2} * K * 2, uMc = uint64_t{2} * I * 2;
    const uint64_t d0c = uint64_t{2} * dnTileHw * 2, d1c = uint64_t{2} * I * 2, dMc = uint64_t{2} * K * 2;
    chunkPlanes = {
        backend.view(upW0, 0, u0c), backend.view(upW1, 0, u1c), backend.view(upMeta, 0, uMc),
        backend.view(upW0, 0, u0c), backend.view(upW1, 0, u1c), backend.view(upMeta, 0, uMc),
        backend.view(dnW0, 0, d0c), backend.view(dnW1, 0, d1c), backend.view(dnMeta, 0, dMc),
        backend.view(upW0, u0c, u0c), backend.view(upW1, u1c, u1c), backend.view(upMeta, uMc, uMc),
        backend.view(upW0, u0c, u0c), backend.view(upW1, u1c, u1c), backend.view(upMeta, uMc, uMc),
        backend.view(dnW0, d0c, d0c), backend.view(dnW1, d1c, d1c), backend.view(dnMeta, dMc, dMc),
    };
  }
  const auto planesPtr = std::make_shared<const std::vector<MetalBuffer>>(std::move(chunkPlanes));

  const uint32_t paddedRoutes = totalRoutes + tileRows - 1;
  MetalBuffer inBuf = upload(backend, input);
  MetalBuffer routesBuf = upload(backend, groupedRoutes);
  MetalBuffer tilesBuf = upload(backend, tiles);
  MetalBuffer tcBuf = backend.allocateBuffer(sizeof(tc), BufferStorage::Shared, "exl3-tc");
  std::memcpy(tcBuf.contents(), &tc, sizeof(tc));
  MetalBuffer slotsBuf = upload(backend, slotMap);
  MetalBuffer groupedIn = backend.allocateBuffer(paddedRoutes * K * 2, BufferStorage::Shared, "exl3-gin");
  MetalBuffer interBuf = backend.allocateBuffer(paddedRoutes * I * 2, BufferStorage::Shared, "exl3-inter");
  MetalBuffer outBuf = backend.allocateBuffer(paddedRoutes * K * 2, BufferStorage::Shared, "exl3-mout");
  std::memset(groupedIn.contents(), 0, paddedRoutes * K * 2);
  std::memset(interBuf.contents(), 0, paddedRoutes * I * 2);
  std::memset(outBuf.contents(), 0, paddedRoutes * K * 2);

  const std::string tileTag = tileRows <= 8 ? "m8" : "m32";
  const std::string cbTag = cb == Exl3Mcg ? "mcg" : "mul1";
  const std::string upKernel = "moe_exl3_" + tileTag + "_up_" + cbTag;
  const std::string dnKernel = "moe_exl3_" + tileTag + "_down_" + cbTag;

  CommandGraph graph;
  auto addRange = [&](uint32_t range, uint32_t rangeTiles, size_t upGridOff, size_t dnGridOff) {
    graph.add("moe_exl3_gather_rotate_in", {inBuf, routesBuf, tilesBuf, tcBuf, slotsBuf, groupedIn},
              Exl3MoeRotateParams{K, topK, floorSlots, chunkSlots, range, 1u}, {rangeTiles, K / 128u, 1},
              {EXL3_HAD_THREADS, 1, 1});
    graph.addresses(planesPtr);
    graph.add(upKernel, {groupedIn, tilesBuf, tcBuf, interBuf, slotsBuf},
              Exl3MoePassParams{K, I, nHw, floorSlots, chunkSlots, range, 1u, totalRoutes},
              {I / EXL3_OUTPUT_BLOCK, rangeTiles, 1}, IndirectGrid{tcBuf, upGridOff}, {128, 1, 1});
    graph.specialize({{EXL3_CONSTANT_RATE, exl3_fixed_rate(nHw)}});
    graph.addresses(planesPtr);
    graph.add(dnKernel, {interBuf, tilesBuf, tcBuf, outBuf, slotsBuf},
              Exl3MoePassParams{I, K, nHw, floorSlots, chunkSlots, range, 1u, totalRoutes},
              {K / EXL3_OUTPUT_BLOCK, rangeTiles, 1}, IndirectGrid{tcBuf, dnGridOff}, {128, 1, 1});
    graph.specialize({{EXL3_CONSTANT_RATE, exl3_fixed_rate(nHw)}});
    graph.addresses(planesPtr);
  };
  if (multiChunk) {
    addRange(MOE_TILES_RESIDENT, residentTiles, offsetof(MoeTileCount, resident_gate_up_grid),
             offsetof(MoeTileCount, resident_down_grid));
    addRange(MOE_TILES_LOADED, numTiles - residentTiles, offsetof(MoeTileCount, loaded_gate_up_grid),
             offsetof(MoeTileCount, loaded_down_grid));
  } else {
    addRange(MOE_TILES_ALL, numTiles, offsetof(MoeTileCount, gate_up_grid), offsetof(MoeTileCount, down_grid));
  }
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  // Dense fp64 CPU reference: h = ClampedSquare(x @ W1), y = h @ W2.
  std::vector<std::vector<double>> w1(E), w2(E);
  for (uint32_t e = 0; e < E; ++e) {
    w1[e] = cpuReconstructMatrix(upTrel.data() + e * upTileHw, upSuh.data() + e * K, upSvh.data() + e * I, K, I, nHw,
                                 cb);
    w2[e] = cpuReconstructMatrix(dnTrel.data() + e * dnTileHw, dnSuh.data() + e * I, dnSvh.data() + e * K, I, K, nHw,
                                 cb);
  }
  const auto *got = static_cast<const uint16_t *>(outBuf.contents());
  double sumSqErr = 0.0, sumSqRef = 0.0, maxAbs = 0.0;
  for (const MoeTileDescriptor &t : tiles) {
    for (uint32_t r = 0; r < t.rows; ++r) {
      const uint32_t row = t.first_row + r;
      std::vector<double> h(I, 0.0);
      for (uint32_t i = 0; i < I; ++i) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(bf16ToF32(input[row * K + k])) * w1[t.expert][k * I + i];
        const double bounded = 16.0 * std::tanh(std::clamp(acc, 0.0, 160.0) / 16.0);
        h[i] = bounded * bounded;
      }
      for (uint32_t k = 0; k < K; ++k) {
        double ref = 0.0;
        for (uint32_t i = 0; i < I; ++i) ref += h[i] * w2[t.expert][i * K + k];
        const double actual = bf16ToF32(got[row * K + k]);
        const double diff = actual - ref;
        sumSqErr += diff * diff;
        sumSqRef += ref * ref;
        maxAbs = std::max(maxAbs, std::fabs(diff));
      }
    }
  }
  const double relRmse = std::sqrt(sumSqErr / sumSqRef);
  std::cout << "exl3_moe " << tileTag << " " << cbTag << " n=" << nHw << (multiChunk ? " streamed-2chunk" : " resident")
            << ": rel_rmse=" << relRmse << " max_abs=" << maxAbs << " ok\n";
  require(relRmse < 0.008, "EXL3 MoE error too high");
}

void testOpsIntegration(MetalBackend &backend) {
  namespace ops = splash::ops;
  const ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);
  const ops::Linear &decodeLinear = plans.decodeLinear();
  const ops::Linear &prefillLinear = plans.linear();

  // 1. ops::Embedding with StoredRows::exl3 + withRows staged-table roundtrip.
  {
    std::mt19937 rng(0xE3130101u);
    constexpr uint32_t V = 16, H = 512, G = H / EXL3_EMBED_GROUP, K = 6;
    const uint32_t groupWords = exl3_embed_group_halfwords(K), rowWords = G * groupWords;
    std::vector<uint16_t> rowsData(V * rowWords), signsData(G * EXL3_EMBED_GROUP);
    for (uint32_t v = 0; v < V; ++v)
      for (uint32_t g = 0; g < G; ++g) {
        uint16_t *gw = rowsData.data() + v * rowWords + g * groupWords;
        gw[0] = f32ToFp16(0.25f);
        for (uint32_t w = 1; w < groupWords; ++w) gw[w] = static_cast<uint16_t>(rng());
      }
    for (uint16_t &s : signsData) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);
    ops::EmbeddingWeights table(V, H, ops::StoredRows::exl3(upload(backend, rowsData), upload(backend, signsData), K, rowWords));
    const ops::EmbeddingWeights staged(2, H, table.rows().withRows(upload(backend, rowsData)));
    const std::vector<uint32_t> toks{3, 11};
    MetalBuffer tokBuf = upload(backend, toks);
    MetalBuffer out1 = backend.allocateBuffer(2 * H * 2, BufferStorage::Shared, "ops-emb1");
    MetalBuffer out2 = backend.allocateBuffer(2 * H * 2, BufferStorage::Shared, "ops-emb2");
    CommandGraph g;
    ops::Embedding::add(g, tokBuf, table, out1, 2, ops::FloatOutput::BFloat16);
    ops::Embedding::add(g, tokBuf, staged, out2, 2, ops::FloatOutput::BFloat16);
    static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    require(std::memcmp(out1.contents(), out2.contents(), 2 * H * 2) == 0, "ops::Embedding withRows mismatch");
    std::cout << "ops::Embedding exl3 + withRows ok\n";
  }

  // 2. ops::Linear: multi-segment (distinct suh & rates), ClampedSquare, in-place Residual, GateUp, Float32.
  {
    std::mt19937 rng(0xE3130202u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    auto makeSeg = [&](uint32_t n, uint32_t k, uint32_t rate, uint32_t cb, std::vector<double> &dense) {
      std::vector<uint16_t> trel((k / 16) * (n / 16) * rate), suh(k), svh(n);
      for (uint16_t &w : trel) w = static_cast<uint16_t>(rng());
      for (uint16_t &s : suh) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);
      for (uint16_t &s : svh) s = f32ToFp16(((rng() & 1u) ? 1.0f : -1.0f) * (0.08f + 0.08f * std::fabs(dist(rng))));
      dense = cpuReconstructMatrix(trel.data(), suh.data(), svh.data(), k, n, rate, cb);
      return ops::QuantizedSegment::exl3(cb, rate, n, k, upload(backend, toTileMajor(trel, 1, k / 16u, n / 16u, rate)),
                                         upload(backend, suh), upload(backend, svh));
    };
    constexpr uint32_t K = 256, N1 = 256, N2 = 128, N = N1 + N2;
    std::vector<double> w1, w2;
    ops::QuantizedSegment s1 = makeSeg(N1, K, 40, Exl3Mul1, w1);
    ops::QuantizedSegment s2 = makeSeg(N2, K, 96, Exl3Mcg, w2);
    s2.columnOffset = N1;
    ops::Projection multi(N, K, ops::BlockWeights{{s1, s2}});
    ops::Projection single(N1, K, ops::BlockWeights{{s1}});
    ops::Projection gateProj(N1, K, ops::BlockWeights{{makeSeg(N1, K, 64, Exl3Mul1, w2)}});
    const std::vector<double> wGate = w2;

    for (uint32_t rows : {3u, 7u, 17u}) {
      const ops::Linear &lin = rows <= 8 ? decodeLinear : prefillLinear;
      std::vector<uint16_t> inHost(rows * K);
      for (uint16_t &x : inHost) x = f32ToBf16(dist(rng));
      MetalBuffer inBuf = upload(backend, inHost);

      // Multi-segment projection (distinct suh per segment, mixed MUL1 n=40 & MCG n=96).
      const ops::LinearScratchSize ss = lin.scratchSize(multi.shape(), rows);
      ops::LinearScratch scratch{};
      if (ss.rotated) scratch.rotated = backend.allocateBuffer(ss.rotated, BufferStorage::Shared, "exl3-rot");
      if (ss.partials) scratch.partials = backend.allocateBuffer(ss.partials, BufferStorage::Shared, "exl3-part");
      if (ss.counters) {
        scratch.counters = backend.allocateBuffer(ss.counters, BufferStorage::Shared, "exl3-cnt");
        std::memset(scratch.counters.contents(), 0, ss.counters);
      }
      MetalBuffer outMulti = backend.allocateBuffer(rows * N * 2, BufferStorage::Shared, "ops-multi");
      CommandGraph g;
      lin.addProjection(g, inBuf, multi, outMulti, rows, scratch);

      // ClampedSquare epilogue (NemoChonk dense/shared FFN up).
      MetalBuffer outCs = backend.allocateBuffer(rows * N1 * 2, BufferStorage::Shared, "ops-cs");
      const ops::LinearPlan csPlan = lin.plan(single, rows, ops::LinearEpilogue::ClampedSquare);
      lin.add(g, {.input = inBuf, .output = outCs, .scratch = scratch}, single, csPlan);

      // In-place Residual (output == residual).
      std::vector<uint16_t> resHost(rows * N1);
      for (uint16_t &r : resHost) r = f32ToBf16(dist(rng));
      MetalBuffer inPlace = upload(backend, resHost);
      lin.addResidualProjection(g, inBuf, single, inPlace, inPlace, rows, scratch);

      // Two-pass SwiGLU (GateUp -> gate None + up UpWithGate).
      MetalBuffer gateScratch = backend.allocateBuffer(rows * N1 * 2, BufferStorage::Shared, "ops-gs");
      MetalBuffer outSwiglu = backend.allocateBuffer(rows * N1 * 2, BufferStorage::Shared, "ops-swiglu");
      lin.addGateUp(g, {&gateProj, &single, nullptr}, {inBuf, gateScratch, outSwiglu, scratch}, rows);

      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());

      const auto checkRel = [&](const MetalBuffer &buf, const std::vector<double> &ref, const char *label) {
        const auto *got = static_cast<const uint16_t *>(buf.contents());
        double err = 0.0, norm = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
          const double d = bf16ToF32(got[i]) - ref[i];
          err += d * d;
          norm += ref[i] * ref[i];
        }
        const double r = std::sqrt(err / norm);
        require(r < 0.008, std::string("ops::Linear ") + label + " error too high: " + std::to_string(r));
      };
      std::vector<double> refCs(rows * N1), refRes(rows * N1), refSwi(rows * N1);
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t col = 0; col < N1; ++col) {
          double upVal = 0.0, gateVal = 0.0;
          for (uint32_t k = 0; k < K; ++k) {
            const double x = bf16ToF32(inHost[r * K + k]);
            upVal += x * w1[k * N1 + col];
            gateVal += x * wGate[k * N1 + col];
          }
          const double b = 16.0 * std::tanh(std::clamp(upVal, 0.0, 160.0) / 16.0);
          refCs[r * N1 + col] = b * b;
          refRes[r * N1 + col] = upVal + bf16ToF32(resHost[r * N1 + col]);
          refSwi[r * N1 + col] = (gateVal / (1.0 + std::exp(-gateVal))) * upVal;
        }
      }
      checkRel(outCs, refCs, "ClampedSquare");
      checkRel(inPlace, refRes, "in-place Residual");
      checkRel(outSwiglu, refSwi, "SwiGLU GateUp");
      std::cout << "ops::Linear rows=" << rows << " (multi-seg, ClampedSquare, in-place Residual, SwiGLU) ok\n";
    }
  }

  // 3. ops::MoE end-to-end (addRouting + addExpertLoad via moe_exl3_load + addRouted) for ungated ClampedSquare MoE,
  // covering single-pass down (I=512, fast path n=40 & fallback n=36, odd/2-byte staging offsets) and split-K down (I=2048).
  struct MoeCase {
    uint32_t I, nHw, stageOff;
  };
  for (const MoeCase tc : std::initializer_list<MoeCase>{{512u, 40u, 3u}, {512u, 36u, 2u}, {2048u, 40u, 2u}}) {
    const uint32_t I = tc.I, nHw = tc.nHw;
    std::mt19937 rng(0xE3130303u + I + nHw);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    constexpr uint32_t E = 8, K = 256, topK = 2;
    const ops::MoeShape shape{.hiddenSize = K,
                              .experts = E,
                              .expertsPerToken = topK,
                              .expertIntermediateSize = I,
                              .router = ops::MoeRouter::SigmoidNormalized,
                              .sharedSlices = 0,
                              .sharedGate = false,
                              .selectionBias = true,
                              .routedScale = 1.0f,
                              .exl3Experts = true,
                              .activation = ops::ExpertActivation::ClampedSquare};
    const uint64_t upSlotTrel = uint64_t{K / 16} * (I / 16) * nHw * 2;
    const uint64_t dnSlotTrel = uint64_t{I / 16} * (K / 16) * nHw * 2;
    const uint64_t upSlotSuh = K * 2, upSlotSvh = I * 2;
    const uint64_t dnSlotSuh = I * 2, dnSlotSvh = K * 2;

    std::vector<uint16_t> upTrel(E * upSlotTrel / 2), dnTrel(E * dnSlotTrel / 2);
    std::vector<uint16_t> upSuh(E * K), upSvh(E * I), dnSuh(E * I), dnSvh(E * K);
    for (uint16_t &w : upTrel) w = static_cast<uint16_t>(rng());
    for (uint16_t &w : dnTrel) w = static_cast<uint16_t>(rng());
    for (uint16_t &s : upSuh) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);
    for (uint16_t &s : dnSuh) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);
    for (uint16_t &s : upSvh) s = f32ToFp16(((rng() & 1u) ? 1.0f : -1.0f) * (0.06f + 0.06f * std::fabs(dist(rng))));
    for (uint16_t &s : dnSvh) s = f32ToFp16(((rng() & 1u) ? 1.0f : -1.0f) * (0.06f + 0.06f * std::fabs(dist(rng))));

    // Stage all experts in one host buffer (with unaligned offset tc.stageOff to verify alignment safety) via moe_exl3_load!
    const uint64_t expertBytes = upSlotTrel + upSlotSuh + upSlotSvh + dnSlotTrel + dnSlotSuh + dnSlotSvh;
    MetalBuffer staging = backend.allocateBuffer(tc.stageOff + E * expertBytes, BufferStorage::Shared, "exl3-stage");
    auto *stagePtr = static_cast<uint8_t *>(staging.contents());
    std::vector<uint64_t> sources(E * 3 * 3, 0);
    std::vector<uint32_t> loadSlots(E);
    uint64_t off = tc.stageOff; // intentionally non-4-byte (and odd for tc.stageOff==3) aligned!
    for (uint32_t e = 0; e < E; ++e) {
      loadSlots[e] = e;
      const auto put = [&](const void *src, uint64_t bytes) {
        const uint64_t at = off;
        std::memcpy(stagePtr + off, src, bytes);
        off += bytes;
        return at;
      };
      sources[(3 * e + 1) * 3 + 0] = put(upTrel.data() + e * (upSlotTrel / 2), upSlotTrel);
      sources[(3 * e + 1) * 3 + 1] = put(upSuh.data() + e * K, upSlotSuh);
      sources[(3 * e + 1) * 3 + 2] = put(upSvh.data() + e * I, upSlotSvh);
      sources[(3 * e + 2) * 3 + 0] = put(dnTrel.data() + e * (dnSlotTrel / 2), dnSlotTrel);
      sources[(3 * e + 2) * 3 + 1] = put(dnSuh.data() + e * I, dnSlotSuh);
      sources[(3 * e + 2) * 3 + 2] = put(dnSvh.data() + e * K, dnSlotSvh);
    }

    MetalBuffer upW0 = backend.allocateBuffer(E * upSlotTrel, BufferStorage::Shared, "moe-up0");
    MetalBuffer upW1 = backend.allocateBuffer(E * upSlotSuh, BufferStorage::Shared, "moe-up1");
    MetalBuffer upMeta = backend.allocateBuffer(E * upSlotSvh, BufferStorage::Shared, "moe-upM");
    MetalBuffer dnW0 = backend.allocateBuffer(E * dnSlotTrel, BufferStorage::Shared, "moe-dn0");
    MetalBuffer dnW1 = backend.allocateBuffer(E * dnSlotSuh, BufferStorage::Shared, "moe-dn1");
    MetalBuffer dnMeta = backend.allocateBuffer(E * dnSlotSvh, BufferStorage::Shared, "moe-dnM");

    std::vector<float> routerW(E * K), bias(E), scales(3 * E, 1.0f);
    for (float &v : routerW) v = dist(rng);
    for (float &v : bias) v = dist(rng) * 0.2f;

    ops::BlockMoeWeights weights{};
    weights.router = ops::QuantizedSegment::floats(E, K, upload(backend, routerW));
    weights.up.routed = ops::QuantizedSegment{upW0, upW1, upMeta, E * I, K, 0, GGUF_FMT_COUNT,
                                              ops::QuantizedSegment::Layout::Exl3, nHw, EXL3_HAD_DIM, EXL3_HAD_DIM,
                                              Exl3Mul1};
    weights.down.routed = ops::QuantizedSegment{dnW0, dnW1, dnMeta, E * K, I, 0, GGUF_FMT_COUNT,
                                                ops::QuantizedSegment::Layout::Exl3, nHw, EXL3_HAD_DIM, EXL3_HAD_DIM,
                                                Exl3Mul1};
    weights.expertScales = upload(backend, scales);
    weights.slotTable = upload(backend, loadSlots);
    weights.slots = E;
    weights.selectionBias = upload(backend, bias);
    weights.chunks = ops::residentExpertChunks(weights);

    // Run moe_exl3_load via ops::MoE::addExpertLoad!
    MoeExpertLoadParams lp{};
    lp.source_planes = 3;
    lp.first_projection = 1;
    lp.projections[1] = {EXL3_MOE_LOAD_FORMAT, I, K, 0, {0, 0, 0}, nHw, {upSlotTrel, upSlotSuh, upSlotSvh}};
    lp.projections[2] = {EXL3_MOE_LOAD_FORMAT, K, I, 0, {0, 0, 0}, nHw, {dnSlotTrel, dnSlotSuh, dnSlotSvh}};
    const std::vector<uint32_t> loadGrid{ops::MoE::expertLoadGroups(lp), E, 2};
    MetalBuffer gridBuf = upload(backend, loadGrid);
    {
      CommandGraph lg;
      ops::MoE::addExpertLoad(lg, staging, weights.chunks, upload(backend, loadSlots), upload(backend, sources), lp, E,
                              IndirectGrid{gridBuf, 0});
      static_cast<void>(backend.submitCommandAsync(lg.dispatches()).wait());
      const std::vector<uint16_t> upExpected = toTileMajor(upTrel, E, K / 16u, I / 16u, nHw);
      const std::vector<uint16_t> dnExpected = toTileMajor(dnTrel, E, I / 16u, K / 16u, nHw);
      require(std::memcmp(upW0.contents(), upExpected.data(), E * upSlotTrel) == 0, "moe_exl3_load up trellis mismatch");
      require(std::memcmp(upW1.contents(), upSuh.data(), E * upSlotSuh) == 0, "moe_exl3_load up suh mismatch");
      require(std::memcmp(upMeta.contents(), upSvh.data(), E * upSlotSvh) == 0, "moe_exl3_load up svh mismatch");
      require(std::memcmp(dnW0.contents(), dnExpected.data(), E * dnSlotTrel) == 0, "moe_exl3_load down trellis mismatch");
      require(std::memcmp(dnW1.contents(), dnSuh.data(), E * dnSlotSuh) == 0, "moe_exl3_load down suh mismatch");
      require(std::memcmp(dnMeta.contents(), dnSvh.data(), E * dnSlotSvh) == 0, "moe_exl3_load down svh mismatch");
    }

    // Run full ops::MoE routing + routed + combine for both M8 (rows=2) and M32 (rows=10).
    for (uint32_t rows : {2u, 10u}) {
      const ops::MoePlan plan = plans.moe(shape, ops::QuantizedSegment::kFloat32, rows,
                                          rows <= 4 ? ops::StepKind::Decode : ops::StepKind::Prefill);
      const ops::MoeWorkspace &ws = plan.workspace();
      ops::MoeScratch scratch{};
      for (const ops::MoeScratchField &f : ops::kMoeScratchFields)
        if (ws.*f.bytes) scratch.*f.buffer = backend.allocateBuffer(ws.*f.bytes, BufferStorage::Shared, f.name);
      std::vector<uint16_t> inHost(rows * K);
      for (uint16_t &x : inHost) x = f32ToBf16(dist(rng));
      MetalBuffer inBuf = upload(backend, inHost);
      MetalBuffer outBuf = backend.allocateBuffer(rows * K * 2, BufferStorage::Shared, "ops-moe-out");
      ops::MoeBuffers bufs{.input = inBuf, .output = outBuf, .scratch = scratch};
      CommandGraph g;
      ops::MoE::addRouting(g, bufs, weights, plan);
      ops::MoE::addRouted(g, bufs, weights, plan);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());

      // Compare against dense fp64 CPU reference using the GPU's selected experts & routing weights.
      const auto *sel = static_cast<const uint32_t *>(scratch.selectedExperts.contents());
      const auto *rw = static_cast<const float *>(scratch.routingWeights.contents());
      const auto *got = static_cast<const uint16_t *>(outBuf.contents());
      std::vector<std::vector<double>> w1(E), w2(E);
      for (uint32_t e = 0; e < E; ++e) {
        w1[e] = cpuReconstructMatrix(upTrel.data() + e * (upSlotTrel / 2), upSuh.data() + e * K, upSvh.data() + e * I,
                                     K, I, nHw, Exl3Mul1);
        w2[e] = cpuReconstructMatrix(dnTrel.data() + e * (dnSlotTrel / 2), dnSuh.data() + e * I, dnSvh.data() + e * K,
                                     I, K, nHw, Exl3Mul1);
      }
      double sumErr = 0.0, sumRef = 0.0;
      for (uint32_t r = 0; r < rows; ++r) {
        std::vector<double> accOut(K, 0.0);
        for (uint32_t kSel = 0; kSel < topK; ++kSel) {
          const uint32_t e = sel[r * topK + kSel];
          const double weight = rw[r * topK + kSel];
          std::vector<double> h(I, 0.0);
          for (uint32_t i = 0; i < I; ++i) {
            double a = 0.0;
            for (uint32_t k = 0; k < K; ++k) a += bf16ToF32(inHost[r * K + k]) * w1[e][k * I + i];
            const double b = 16.0 * std::tanh(std::clamp(a, 0.0, 160.0) / 16.0);
            h[i] = b * b;
          }
          for (uint32_t k = 0; k < K; ++k) {
            double y = 0.0;
            for (uint32_t i = 0; i < I; ++i) y += h[i] * w2[e][i * K + k];
            accOut[k] += weight * y;
          }
        }
        for (uint32_t k = 0; k < K; ++k) {
          const double d = bf16ToF32(got[r * K + k]) - accOut[k];
          sumErr += d * d;
          sumRef += accOut[k] * accOut[k];
        }
      }
      const double rel = std::sqrt(sumErr / sumRef);
      std::cout << "ops::MoE exl3 I=" << I << " rows=" << rows << " tile=" << plan.tileRows()
                << ": rel_rmse=" << rel << " ok\n";
      require(rel < 0.008, "ops::MoE EXL3 error too high");
    }
  }
}

void testExl3SafetensorsLoader() {
  namespace fs = std::filesystem;
  namespace model = splash::model;
  const fs::path dir = fs::temp_directory_path() / ("splash_exl3_loader_test_" + std::to_string(getpid()));
  struct Cleanup {
    fs::path path;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(path, ec);
    }
  } cleanup{dir};
  fs::create_directories(dir);

  std::mt19937 rng(0xE3130404u);
  struct Entry {
    std::string name, dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
  };
  std::vector<Entry> entries;
  auto addU16 = [&](std::string name, std::string dtype, std::vector<uint64_t> shape, const std::vector<uint16_t> &v) {
    std::vector<uint8_t> raw(v.size() * sizeof(uint16_t));
    if (!raw.empty()) std::memcpy(raw.data(), v.data(), raw.size());
    entries.push_back({std::move(name), std::move(dtype), std::move(shape), std::move(raw)});
  };

  // 1. EXL3 ngram_codec embedding (V=16, H=512, K=6 -> 2 groups * 97 halfwords = 194).
  constexpr uint32_t kVocab = 16, kHidden = 512, kBits = 6, kGroups = 2, kRowWords = 194;
  std::vector<uint16_t> embTrel(kVocab * kRowWords), embSigns(kGroups * 256);
  for (uint16_t &w : embTrel) w = static_cast<uint16_t>(rng());
  for (uint16_t &s : embSigns) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);
  addU16("model.embed_tokens.trellis", "I16", {kVocab, kRowWords}, embTrel);
  addU16("model.embed_tokens.signs", "F16", {kGroups, 256}, embSigns);

  // 2. Dense EXL3 projection (MCG, n=64, K=128, N=256) with out_scales folding into svh.
  constexpr uint32_t dK = 128, dN = 256, dRate = 64;
  std::vector<uint16_t> dTrel((dK / 16u) * (dN / 16u) * dRate), dSuh(dK), dSvh(dN), dOutScales(dN);
  for (uint16_t &w : dTrel) w = static_cast<uint16_t>(rng());
  for (uint16_t &s : dSuh) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);
  for (uint32_t i = 0; i < dN; ++i) {
    dSvh[i] = f32ToFp16((i & 1u) ? 0.5f : -0.25f);
    dOutScales[i] = f32ToFp16(2.0f);
  }
  addU16("model.layers.0.proj.trellis", "I16", {dK / 16u, dN / 16u, dRate}, dTrel);
  addU16("model.layers.0.proj.suh", "F16", {dK}, dSuh);
  addU16("model.layers.0.proj.svh", "F16", {dN}, dSvh);
  addU16("model.layers.0.proj.out_scales", "F16", {dN}, dOutScales);
  addU16("model.layers.0.proj.mcg", "U16", {1}, {1});

  // 3. Unstacked EXL3 MoE experts (E=4, MUL1, n=40, K=128, N=256).
  constexpr uint32_t mE = 4, mK = 128, mN = 256, mRate = 40;
  const uint32_t mSlotHw = (mK / 16u) * (mN / 16u) * mRate;
  std::vector<uint16_t> mTrel(mE * mSlotHw), mSuh(mE * mK), mSvh(mE * mN);
  for (uint16_t &w : mTrel) w = static_cast<uint16_t>(rng());
  for (uint16_t &s : mSuh) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);
  for (uint16_t &s : mSvh) s = f32ToFp16(0.125f);
  for (uint32_t e = 0; e < mE; ++e) {
    const std::string p = "model.layers.0.experts." + std::to_string(e) + ".w1";
    addU16(p + ".trellis", "I16", {mK / 16u, mN / 16u, mRate},
           std::vector<uint16_t>(mTrel.begin() + e * mSlotHw, mTrel.begin() + (e + 1) * mSlotHw));
    addU16(p + ".suh", "F16", {mK}, std::vector<uint16_t>(mSuh.begin() + e * mK, mSuh.begin() + (e + 1) * mK));
    addU16(p + ".svh", "F16", {mN}, std::vector<uint16_t>(mSvh.begin() + e * mN, mSvh.begin() + (e + 1) * mN));
    addU16(p + ".mul1", "U16", {1}, {1});
  }

  // Serialize synthetic safetensors file.
  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0;
  for (size_t i = 0; i < entries.size(); ++i) {
    const Entry &e = entries[i];
    if (i) hdr << ",";
    hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[ ";
    for (size_t d = 0; d < e.shape.size(); ++d) hdr << (d ? "," : "") << e.shape[d];
    hdr << "],\"data_offsets\":[" << off << "," << (off + e.bytes.size()) << "]}";
    off += e.bytes.size();
  }
  hdr << "}";
  const std::string hdrStr = hdr.str();
  const uint64_t hdrLen = hdrStr.size();
  {
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    out.write(reinterpret_cast<const char *>(&hdrLen), sizeof(hdrLen));
    out.write(hdrStr.data(), static_cast<std::streamsize>(hdrStr.size()));
    for (const Entry &e : entries)
      if (!e.bytes.empty()) out.write(reinterpret_cast<const char *>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
    require(out.good(), "failed to write synthetic EXL3 safetensors");
  }

  model::SafetensorsCheckpoint ckpt(dir);
  const auto emb = model::findExl3Embedding(ckpt, "model.embed_tokens", kVocab, kHidden);
  require(emb && emb->kBits == kBits && emb->rowWords == kRowWords && emb->groups == kGroups, "EXL3 embed find mismatch");
  const auto embDesc = model::exl3EmbedDescriptor(kVocab, kHidden, emb->kBits, emb->rowWords);
  require(embDesc && embDesc->plane0Bytes == uint64_t{kVocab} * kRowWords * 2, "EXL3 embed descriptor mismatch");

  const auto dense = model::findExl3Projection(ckpt, "model.layers.0.proj", dN, dK);
  require(dense && dense->codebook == Exl3Mcg && dense->halfwords == dRate && dense->outScales.size() == 1,
          "EXL3 dense find mismatch");
  const auto denseDesc = model::exl3Descriptor(dense->codebook, dense->halfwords, dN, dK, 1);
  require(denseDesc.has_value(), "EXL3 dense descriptor failed");
  {
    std::vector<uint8_t> img(denseDesc->plane0Bytes + denseDesc->plane1Bytes + denseDesc->metaTotalBytes, 0);
    const model::Exl3Section sec{"proj", std::make_shared<model::Exl3Projection>(*dense), *denseDesc, 0,
                                 denseDesc->plane0Bytes, denseDesc->plane0Bytes + denseDesc->plane1Bytes};
    std::vector<std::function<void()>> tasks;
    model::addExl3Tasks(img.data(), sec, tasks);
    for (auto &t : tasks) t();
    const std::vector<uint16_t> wantTrel = toTileMajor(dTrel, 1, dK / 16u, dN / 16u, dRate);
    require(std::memcmp(img.data(), wantTrel.data(), denseDesc->plane0Bytes) == 0, "EXL3 dense repack mismatch");
    require(std::memcmp(img.data() + sec.suhOffset, dSuh.data(), denseDesc->plane1Bytes) == 0, "EXL3 dense suh mismatch");
    const auto *gotSvh = reinterpret_cast<const uint16_t *>(img.data() + sec.svhOffset);
    for (uint32_t i = 0; i < dN; ++i)
      require(std::fabs(fp16ToF32(gotSvh[i]) - fp16ToF32(dSvh[i]) * 2.0f) < 1e-4f, "EXL3 out_scales folding mismatch");
  }

  const auto moe = model::findExl3Experts(ckpt, "model.layers.0.experts.", "w1", mE, mN, mK);
  require(moe && moe->experts == mE && moe->codebook == Exl3Mul1 && moe->halfwords == mRate, "EXL3 MoE find mismatch");
  const auto moeDesc = model::exl3Descriptor(moe->codebook, moe->halfwords, mE * mN, mK, mE);
  require(moeDesc.has_value(), "EXL3 MoE descriptor failed");
  {
    std::vector<uint8_t> img(moeDesc->plane0Bytes + moeDesc->plane1Bytes + moeDesc->metaTotalBytes, 0);
    const model::Exl3Section sec{"moe", std::make_shared<model::Exl3Projection>(*moe), *moeDesc, 0,
                                 moeDesc->plane0Bytes, moeDesc->plane0Bytes + moeDesc->plane1Bytes};
    std::vector<std::function<void()>> tasks;
    model::addExl3Tasks(img.data(), sec, tasks);
    for (auto &t : tasks) t();
    const std::vector<uint16_t> wantTrel = toTileMajor(mTrel, mE, mK / 16u, mN / 16u, mRate);
    require(std::memcmp(img.data(), wantTrel.data(), moeDesc->plane0Bytes) == 0, "EXL3 MoE repack mismatch");
    require(std::memcmp(img.data() + sec.suhOffset, mSuh.data(), moeDesc->plane1Bytes) == 0, "EXL3 MoE suh mismatch");
    require(std::memcmp(img.data() + sec.svhOffset, mSvh.data(), moeDesc->metaTotalBytes) == 0, "EXL3 MoE svh mismatch");
  }
  std::cout << "Exl3Image safetensors loader (embed, dense+out_scales, unstacked MoE repack) ok\n";
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: exl3 <production-and-test.metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      testExl3SafetensorsLoader();
      testCodebooks(backend);
      testDecodeTiles(backend);
      testProductionEmbed(backend);
      testProductionLinear(backend);
      testProductionMoe(backend, 8, Exl3Mul1, 32, false);
      testProductionMoe(backend, 8, Exl3Mul1, 40, false);
      testProductionMoe(backend, 8, Exl3Mul1, 40, true);
      testProductionMoe(backend, 8, Exl3Mcg, 40, false);
      testProductionMoe(backend, 32, Exl3Mul1, 40, false);
      testProductionMoe(backend, 32, Exl3Mul1, 40, true);
      testProductionMoe(backend, 32, Exl3Mcg, 64, false);
      testOpsIntegration(backend);
      std::cout << "All EXL3 core + production kernel + ops + safetensors loader tests passed\n";
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "FAIL: " << e.what() << "\n";
      return 1;
    }
  }
}
