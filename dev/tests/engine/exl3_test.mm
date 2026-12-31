// Bit-exact GPU vs CPU reference parity tests for EXL3 trellis quantization:
// 1. Exhaustive 65,536-codeword fp16 parity for MUL1 and MCG.
// 2. 16x16 tile circular bit-stream unpacking across integer and fractional rates (n = 16..128, incl. 2.5/4.0/6.0 bpw).
// 3. Two-sided block-128 Hadamard linear pass (H_128(x * suh) @ W_inner -> H_128 * svh) vs dense fp64 W reconstruction.
// 4. EXL3 ngram_codec token embedding decode (256-dim rotated rings, K = 2, 3, 4, 6, 8) vs CPU reference.
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Exl3.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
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

// CPU reference MUL1 codebook (matches exllamav3 / sushi bit-for-bit in fp16).
uint16_t cpuDecodeMul1(uint16_t cw) {
  const uint32_t mixed = uint32_t{cw} * 0x83DCD12Du;
  const uint32_t bsum = (mixed & 0xFFu) + ((mixed >> 8) & 0xFFu) + ((mixed >> 16) & 0xFFu) + (mixed >> 24);
  const float h = fp16ToF32(static_cast<uint16_t>(0x6400u + bsum));
  const float inv = fp16ToF32(0x1EEEu);
  const float bias = fp16ToF32(0xC931u);
  return f32ToFp16(std::fma(h, inv, bias));
}

// CPU reference MCG codebook (matches exllamav3 / sushi bit-for-bit in fp16).
uint16_t cpuDecodeMcg(uint16_t cw) {
  const uint32_t mixed = uint32_t{cw} * 0xCBAC1FEDu;
  const uint32_t pair = 0x3B603B60u ^ (mixed & 0x8FFF8FFFu);
  const float lo = fp16ToF32(static_cast<uint16_t>(pair & 0xFFFFu));
  const float hi = fp16ToF32(static_cast<uint16_t>(pair >> 16));
  return f32ToFp16(lo + hi);
}

// CPU reference 16x16 EXL3 tile unpack + decode into row-major [16][16] fp16 bits.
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
  // Tensor-core permutation mapping t in 0..255 to (row, col) in 16x16.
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

template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &data) {
  MetalBuffer buf = backend.allocateBuffer(data.size() * sizeof(T), BufferStorage::Shared, "exl3-test");
  std::memcpy(buf.contents(), data.data(), data.size() * sizeof(T));
  return buf;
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

void testTwoSidedMatmul(MetalBackend &backend) {
  std::mt19937 rng(0xE3130002u);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  constexpr uint32_t kRows = 5, kK = 384, kN = 256;
  const uint32_t inTiles = kK / 16u, outTiles = kN / 16u;

  for (const auto &[cb, n] : std::vector<std::pair<uint32_t, uint32_t>>{
           {Exl3Mul1, 40}, {Exl3Mul1, 64}, {Exl3Mul1, 96}, {Exl3Mcg, 40}, {Exl3Mul1, 128}}) {
    std::vector<uint16_t> trellis(inTiles * outTiles * n);
    for (uint16_t &w : trellis) w = static_cast<uint16_t>(rng());
    std::vector<uint16_t> suh(kK), svh(kN), input(kRows * kK);
    for (uint16_t &s : suh) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);
    for (uint16_t &s : svh) s = f32ToFp16(((rng() & 1u) ? 1.0f : -1.0f) * (0.05f + 0.1f * std::fabs(dist(rng))));
    for (uint16_t &x : input) x = f32ToBf16(dist(rng));

    MetalBuffer inBuf = upload(backend, input);
    MetalBuffer suhBuf = upload(backend, suh);
    MetalBuffer svhBuf = upload(backend, svh);
    MetalBuffer trelBuf = upload(backend, trellis);
    MetalBuffer rotBuf = backend.allocateBuffer(kRows * kK * sizeof(uint16_t), BufferStorage::Shared, "exl3-rot");
    MetalBuffer outBuf = backend.allocateBuffer(kRows * kN * sizeof(uint16_t), BufferStorage::Shared, "exl3-out");

    struct GemvParams {
      uint32_t rows, K, N, n_halfwords, codebook;
    };
    CommandGraph graph;
    graph.add("exl3_test_rotate_in", {inBuf, suhBuf, rotBuf}, Exl3RotateParams{kK, kRows}, {kK / 128u, kRows, 1},
              {128, 1, 1});
    graph.add("exl3_test_matmul_out", {rotBuf, trelBuf, svhBuf, outBuf}, GemvParams{kRows, kK, kN, n, cb},
              {kN / 128u, kRows, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

    // Dense fp64 reference: reconstruct W = diag(suh) * H_128 * W_inner * H_128 * diag(svh), then y = x @ W.
    std::vector<double> w(kK * kN, 0.0);
    for (uint32_t tk = 0; tk < inTiles; ++tk) {
      for (uint32_t tn = 0; tn < outTiles; ++tn) {
        uint16_t tile[256];
        cpuDecodeTile(trellis.data() + (tk * outTiles + tn) * n, n, cb, tile);
        for (uint32_t r = 0; r < 16; ++r)
          for (uint32_t c = 0; c < 16; ++c) w[(tk * 16 + r) * kN + tn * 16 + c] = fp16ToF32(tile[r * 16 + c]);
      }
    }
    // H_128 along columns of W (input dimension), then scale by suh.
    std::vector<double> colBuf(128);
    for (uint32_t c = 0; c < kN; ++c) {
      for (uint32_t kb = 0; kb < kK; kb += 128) {
        for (uint32_t i = 0; i < 128; ++i) colBuf[i] = w[(kb + i) * kN + c];
        cpuHadamard(colBuf.data(), 128);
        for (uint32_t i = 0; i < 128; ++i) w[(kb + i) * kN + c] = colBuf[i] * fp16ToF32(suh[kb + i]);
      }
    }
    // H_128 along rows of W (output dimension), then scale by svh.
    for (uint32_t r = 0; r < kK; ++r) {
      for (uint32_t nb = 0; nb < kN; nb += 128) cpuHadamard(w.data() + r * kN + nb, 128);
      for (uint32_t c = 0; c < kN; ++c) w[r * kN + c] *= fp16ToF32(svh[c]);
    }

    const auto *got = static_cast<const uint16_t *>(outBuf.contents());
    double sumSqErr = 0.0, sumSqRef = 0.0, maxAbs = 0.0;
    for (uint32_t r = 0; r < kRows; ++r) {
      for (uint32_t c = 0; c < kN; ++c) {
        double ref = 0.0;
        for (uint32_t k = 0; k < kK; ++k) ref += static_cast<double>(bf16ToF32(input[r * kK + k])) * w[k * kN + c];
        const double actual = bf16ToF32(got[r * kN + c]);
        const double diff = actual - ref;
        sumSqErr += diff * diff;
        sumSqRef += ref * ref;
        maxAbs = std::max(maxAbs, std::fabs(diff));
      }
    }
    const double relRmse = std::sqrt(sumSqErr / sumSqRef);
    std::cout << "two-sided matmul (" << (cb == Exl3Mcg ? "mcg" : "mul1") << ", n=" << n
              << "): rel_rmse=" << relRmse << " max_abs=" << maxAbs << " ok\n";
    require(relRmse < 0.005, "EXL3 two-sided matmul error too high");
  }
}

void testEmbedDecode(MetalBackend &backend) {
  std::mt19937 rng(0xE3130003u);
  constexpr uint32_t kRows = 4, kGroups = 12, kHidden = 3072; // matches NemoChonk sc_2.60bpw
  for (const uint32_t kBits : {2u, 3u, 4u, 6u, 8u}) {
    const uint32_t groupWords = exl3_embed_group_halfwords(kBits);
    const uint32_t rowWords = kGroups * groupWords;
    std::vector<uint16_t> rowsTrellis(kRows * rowWords);
    for (uint32_t r = 0; r < kRows; ++r) {
      for (uint32_t g = 0; g < kGroups; ++g) {
        uint16_t *gw = rowsTrellis.data() + r * rowWords + g * groupWords;
        // Word 0: finite positive fp16 scale; words 1..16*K: random bitstream.
        gw[0] = f32ToFp16(0.01f + 0.05f * static_cast<float>(rng() & 255u) / 255.0f);
        for (uint32_t i = 1; i < groupWords; ++i) gw[i] = static_cast<uint16_t>(rng());
      }
    }
    std::vector<uint16_t> signs(kGroups * 256);
    for (uint16_t &s : signs) s = f32ToFp16((rng() & 1u) ? 1.0f : -1.0f);

    MetalBuffer trelBuf = upload(backend, rowsTrellis);
    MetalBuffer signsBuf = upload(backend, signs);
    MetalBuffer outBuf = backend.allocateBuffer(kRows * kHidden * sizeof(uint16_t), BufferStorage::Shared, "exl3-emb");
    CommandGraph graph;
    graph.add("exl3_test_embed", {trelBuf, signsBuf, outBuf}, Exl3EmbedParams{kRows, kHidden, kGroups, kBits, rowWords},
              {kGroups, kRows, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

    // Exact CPU reference matching exllamav3 ngram_codec.py::dequant_rows.
    const auto *got = static_cast<const uint16_t *>(outBuf.contents());
    uint32_t beyond1Ulp = 0;
    double maxDiff = 0.0;
    const uint32_t streamWords = 16u * kBits;
    const uint32_t mask = (1u << kBits) - 1u;
    const uint32_t numSyms = (15u + kBits) / kBits;
    for (uint32_t r = 0; r < kRows; ++r) {
      for (uint32_t g = 0; g < kGroups; ++g) {
        const uint16_t *gw = rowsTrellis.data() + r * rowWords + g * groupWords;
        const double scale = fp16ToF32(gw[0]);
        const uint16_t *stream = gw + 1;
        uint32_t syms[256];
        for (uint32_t i = 0; i < 256; ++i) {
          const uint32_t bit = i * kBits;
          const uint32_t w = bit >> 4u, sh = bit & 15u;
          const uint32_t w0 = stream[w], w1 = stream[(w + 1u) % streamWords];
          syms[i] = ((w0 | (w1 << 16u)) >> sh) & mask;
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
          const uint16_t actBf = got[r * kHidden + g * 256 + i];
          const int32_t ulp = std::abs(static_cast<int32_t>(actBf) - static_cast<int32_t>(refBf));
          if (ulp > 1) ++beyond1Ulp;
          maxDiff = std::max(maxDiff, std::fabs(bf16ToF32(actBf) - ref));
        }
      }
    }
    std::cout << "embed ngram_codec K=" << kBits << " (rows=" << kRows << ", dim=" << kHidden
              << "): beyond_1_bf16_ulp=" << beyond1Ulp << " max_abs=" << maxDiff << " ok\n";
    require(beyond1Ulp == 0, "EXL3 embed decode mismatch at K=" + std::to_string(kBits));
  }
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
      testCodebooks(backend);
      testDecodeTiles(backend);
      testTwoSidedMatmul(backend);
      testEmbedDecode(backend);
      std::cout << "All EXL3 core parity tests passed\n";
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "FAIL: " << e.what() << "\n";
      return 1;
    }
  }
}
