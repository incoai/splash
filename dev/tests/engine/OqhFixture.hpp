#pragma once

// The synthetic target takes the GGUF fixtures, which are Objective-C++. A C++ test includes the references and
// the one-projection checkpoint alone.
#ifdef __OBJC__
#include "GgufFixtures.hpp"
#endif
#include "TestCheckpoint.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <filesystem>
#include <functional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace splash::test {

// A reference of the two layouts an oQh v2 tensor passes through, FITQ's tile and oQh v2's tq_words, written out
// from their definitions. It shares no code with runtime/metal/kernels/common/trellis.h, whose decode
// (trellis_bytes) and word reorder (trellis_unpack_tile) the tests hold to it.
//
// FITQ 1.0 section 6.1's codes: the bits of a step's state in the tile's coarse ring, the fine bits of each value
// and the centre of the decoded values. A weight takes a quarter of a step's state and its fine bits, the number in
// the code's name. A 16 x 16 tile is 64 steps of four values, so its ring is two words a bit of state and its fine
// part eight words a fine bit; the ring comes first.
// Phase constants and code parameters from Morrowmake, Copyright 2026, CC BY 4.0:
// https://github.com/Morrowmake/fitq/blob/794c838a678cc720d5cd69ebc80cf7ae52c1b2d7/FORMAT.md
// https://creativecommons.org/licenses/by/4.0/
struct FitqCode final {
  const char *name; // as an oQh manifest spells it
  TrellisCode code;
  uint32_t stateBits, fineBits;
  float centre;
  [[nodiscard]] constexpr uint32_t ringWords() const { return 2 * stateBits; }
  [[nodiscard]] constexpr uint32_t fineWords() const { return 8 * fineBits; }
};
inline constexpr FitqCode kFitqCodes[] = {
    {"t2", TrellisT2, 8, 0, 32347.f / 256},  {"t2p5", TrellisT2p5, 10, 0, 32347.f / 256},
    {"t3", TrellisT3, 12, 0, 32347.f / 256}, {"t3p5", TrellisT3p5, 6, 2, 21.f},
    {"t4", TrellisT4, 8, 2, 28.5f},          {"t5", TrellisT5, 8, 3, 114.5f},
    {"t6", TrellisT6, 8, 4, 112.5f},
};
inline const FitqCode &fitqCode(uint32_t code) {
  for (const FitqCode &c : kFitqCodes)
    if (c.code == code) return c;
  throw std::invalid_argument("no FITQ code of " + std::to_string(code) + " words");
}

// The 256 values of one tile in FITQ word order, row by row (sections 6.1 to 6.3), a step's state one bit at a time
// and a value one byte at a time. Step 4 * row + quad holds columns 4 * quad to 4 * quad + 3. Its state is the 32
// bits of the circular ring that end at the step's last bit, the ring's bits counted from each word's top bit.
inline std::array<uint8_t, 256> fitqTile(const uint32_t *tile, uint32_t code) {
  static constexpr uint32_t syAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
  static constexpr uint32_t q0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  static constexpr uint32_t q1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  const FitqCode &c = fitqCode(code);
  const uint32_t ringBits = 32 * c.ringWords();
  const uint32_t *fine = tile + c.ringWords();
  std::array<uint8_t, 256> values;
  for (uint32_t step = 0; step < 64; ++step) {
    const uint32_t row = step / 4, quad = step % 4;
    uint32_t state = 0;
    for (uint32_t i = 0; i < 32; ++i) {
      const uint32_t bit = ((step + 1) * c.stateBits + ringBits - 32 + i) % ringBits;
      state = state << 1 | ((tile[bit / 32] >> (31 - bit % 32)) & 1u);
    }
    // T3.5's state is 24 bits.
    const uint32_t x = code == TrellisT3p5 ? state & 0x00ffffffu : state;
    const uint32_t plain = state * syAv[quad], first = x * q0[quad], second = x * q1[quad];
    for (uint32_t column = 0; column < 4; ++column) {
      const uint32_t lane = 8 * column;
      uint32_t value;
      if (!c.fineBits) {
        // Codes without fine bits: one 32-bit sum, its carries crossing the four values.
        value = (plain + 17u * (plain & 0x87878787u)) >> lane;
      } else {
        const uint32_t byte = (first >> lane) & 255u;
        uint32_t coarse = (byte & 15u) + (byte >> 4);
        if (code != TrellisT3p5) coarse += (second >> lane) & 15u;
        if (c.fineBits == 2) {
          // A word a row: the value's two bits at twice its quad in its byte.
          value = coarse + 4 * ((fine[row] >> (lane + 2 * quad)) & 3u);
        } else if (c.fineBits == 4) {
          // A word for two steps: the value's nibble of its byte.
          value = 4 * coarse + 3 * ((fine[step / 2] >> (lane + 4 * (step % 2))) & 15u);
        } else {
          // Three words for eight steps: the value's byte of each holds two steps' triples in its low six bits,
          // and the top two bits of the three bytes, in word order, hold the last two steps' triples.
          uint32_t triples = 0;
          for (uint32_t word = 0; word < 3; ++word) {
            const uint32_t part = (fine[3 * (step / 8) + word] >> lane) & 255u;
            triples |= (part & 63u) << (6 * word) | (part >> 6) << (18 + 2 * word);
          }
          value = 4 * coarse + 7 * ((triples >> (3 * (step % 8))) & 7u);
        }
      }
      values[16 * row + 4 * quad + column] = static_cast<uint8_t>(value);
    }
  }
  return values;
}

// The n x k weights of a tensor of FITQ tiles, n / 16 rows of k / 16 tiles: each value less its code's centre.
inline std::vector<float> fitqWeights(std::span<const uint32_t> words, uint32_t code, uint32_t n, uint32_t k) {
  const float centre = fitqCode(code).centre;
  std::vector<float> weights(size_t{n} * k);
  for (uint32_t i = 0; i < n; i += 16)
    for (uint32_t j = 0; j < k; j += 16) {
      const auto tile = fitqTile(words.data() + (size_t{i / 16} * (k / 16) + j / 16) * code, code);
      for (uint32_t v = 0; v < 256; ++v) weights[size_t{i + v / 16} * k + j + v % 16] = float(tile[v]) - centre;
    }
  return weights;
}

// A tensor's tq_words as oQh v2 stores them, from its tiles in FITQ word order (tile rows of k / 16 tiles):
// - A tile's 64 steps are four parts of 16. A part is its fine words followed by its coarse words: the quarter of
//   FITQ's fine words and the quarter of its ring that the part's steps own.
// - A tile is the first four words of each part, then the rest of each part, part after part, in blocks of four
//   words.
// - Up to 32 neighbouring tiles of a tile row make a stripe. A stripe holds the first block of each of its tiles,
//   then their second blocks, and so on; a tile row is its stripes in order.
inline std::vector<uint32_t> oqhWords(std::span<const uint32_t> fitq, uint32_t code, uint32_t k) {
  const FitqCode &c = fitqCode(code);
  const uint32_t tiles = k / 16, coarse = c.ringWords() / 4, fine = c.fineWords() / 4;
  const auto ordered = [&](const uint32_t *tile) {
    std::vector<uint32_t> heads, rest;
    for (uint32_t part = 0; part < 4; ++part) {
      const uint32_t *fines = tile + c.ringWords() + part * fine, *ring = tile + part * coarse;
      std::vector<uint32_t> words(fines, fines + fine);
      words.insert(words.end(), ring, ring + coarse);
      heads.insert(heads.end(), words.begin(), words.begin() + 4);
      rest.insert(rest.end(), words.begin() + 4, words.end());
    }
    heads.insert(heads.end(), rest.begin(), rest.end());
    return heads;
  };
  std::vector<uint32_t> words;
  words.reserve(fitq.size());
  for (size_t row = 0; row < fitq.size(); row += size_t{tiles} * code)
    for (uint32_t first = 0; first < tiles; first += 32) {
      std::vector<std::vector<uint32_t>> stripe;
      for (uint32_t tile = first; tile < std::min(tiles, first + 32); ++tile)
        stripe.push_back(ordered(fitq.data() + row + size_t{tile} * code));
      for (uint32_t block = 0; block < code; block += 4)
        for (const auto &tile : stripe) words.insert(words.end(), tile.begin() + block, tile.begin() + block + 4);
    }
  return words;
}

// FITQ tiles as an image or an expert slot holds them where K is a multiple of 64: corresponding words of four
// adjacent tiles together (trellis_tile_stride), group after group. A group never crosses a tile row.
inline std::vector<uint32_t> imageWords(std::span<const uint32_t> fitq, uint32_t code) {
  std::vector<uint32_t> words;
  words.reserve(fitq.size());
  for (size_t base = 0; base < fitq.size(); base += 4 * code)
    for (uint32_t word = 0; word < code; ++word)
      for (uint32_t tile = 0; tile < 4; ++tile) words.push_back(fitq[base + tile * code + word]);
  return words;
}

// A checkpoint in `root` of one dense oQh v2 projection `name` of n x k weights, as oMLX names and shapes its
// tensors: tq_words from the FITQ-order `words` (oqhWords), the input signs in blocks of the rotation (the largest
// power of two in k, at most 4,096), the output signs in blocks of 128 and the row scales. `signs` holds the k
// input bits, then the n output bits.
inline void writeOqhProjection(const std::filesystem::path &root, const std::string &name, uint32_t code, uint32_t n,
                               uint32_t k, std::span<const uint32_t> words, std::span<const uint32_t> signs,
                               std::span<const float> scales) {
  const auto bytes = [](const auto &values) {
    const auto *data = reinterpret_cast<const uint8_t *>(values.data());
    return std::vector<uint8_t>(data, data + values.size_bytes());
  };
  const uint64_t rotation = std::min(4096u, k & -k);
  const std::vector<uint32_t> stored = oqhWords(words, code, k);
  writeSyntheticShard(root / "model.safetensors",
                      {{name + ".tq_words", "U32", {n, uint64_t{k} * code / 256}, bytes(std::span(stored))},
                       {name + ".tq_isign", "U32", {k / rotation, rotation / 32}, bytes(signs.first(k / 32))},
                       {name + ".tq_osign", "U32", {n / 128, 4}, bytes(signs.subspan(k / 32, n / 32))},
                       {name + ".tq_rscale", "F32", {n}, bytes(scales)}});
}

#ifdef __OBJC__
// An ordinary MLX expert block followed by a trellis block. Ordinal
// words distinguish stripes, experts and slices of the fused projections.
inline auto oqhTarget(const std::filesystem::path &directory, uint32_t experts = 4, uint32_t variant = 0) {
  auto g = gguf_fixtures::smallTarget(true).geometry;
  g.layers = 2;
  g.experts = experts;
  g.packedGdnWidth = g.convolutionDimension + g.attentionWidth + 2 * g.gdnValueHeads;
  g.attentionNormMean = 1.5F;
  g.packedFullWidth = 2 * g.attentionWidth + 2 * g.attentionKvHeads * g.attentionHeadDimension;
  g.indexerHeads = 4;
  g.indexerHeadDimension = 128;
  auto shard = splash::test::mlxTargetTensors(g, [](const auto &) { return std::pair{4, 64}; });
  const std::string gdn = "language_model.model.layers.0.linear_attn.";
  const std::string layer = "language_model.model.layers.1.";
  const std::string mlp = layer + "mlp.", index = layer + "self_attn.indexer.";
  std::erase_if(shard, [&](const auto &t) {
    return t.name.starts_with(mlp + "switch_mlp.") || t.name.starts_with(mlp + "shared_expert.") ||
           t.name.starts_with(gdn + "in_proj_qkv.") || t.name.starts_with(gdn + "in_proj_z.");
  });
  model::OqhManifest manifest;
  const auto matrix = [&](const std::string &name, uint64_t count, uint64_t n, uint64_t k, TrellisCode code) {
    manifest.emplace(name, code);
    const auto part = [&](const std::string &suffix, std::vector<uint64_t> shape, bool shared = false) {
      if (count > 1 && !shared) shape.insert(shape.begin(), count);
      const uint64_t words = std::accumulate(shape.begin(), shape.end(), uint64_t{1}, std::multiplies<>{});
      const bool scales = suffix == "rscale";
      std::vector<uint8_t> data(words * 4);
      for (uint32_t word = 0; word < words; ++word) {
        const uint32_t value = scales ? std::bit_cast<uint32_t>(float(word + 1 + variant)) : word ^ variant;
        std::memcpy(data.data() + word * 4, &value, 4);
      }
      shard.push_back({name + ".tq_" + suffix, scales ? "F32" : "U32", std::move(shape), std::move(data)});
    };
    part("words", {n, k * code / 256});
    part("isign", {1, k / 32}, name.ends_with("gate_up_proj"));
    part("osign", {n / 128, 4});
    part("rscale", {n});
  };
  matrix(gdn + "in_proj_qkv", 1, 1024, 512, TrellisT6);
  matrix(gdn + "in_proj_z", 1, 512, 512, TrellisT6);
  matrix(mlp + "switch_mlp.gate_up_proj", experts, 512, 512, TrellisT3);
  matrix(mlp + "switch_mlp.down_proj", experts, 512, 256, TrellisT4);
  matrix(mlp + "shared_expert.gate_up_proj", 1, 512, 512, TrellisT6);
  matrix(mlp + "shared_expert.down_proj", 1, 512, 256, TrellisT6);
  matrix(index + "index_qk_proj", 1, 640, 512, TrellisT6);
  for (const char *norm : {"q_layernorm", "k_layernorm"})
    shard.push_back({index + norm + ".weight", "BF16", {128}});
  const auto root = directory / "oqh";
  splash::test::writeSyntheticShard(root / "model.safetensors", shard);
  return std::tuple{g, root, std::move(manifest)};
}
#endif

} // namespace splash::test
