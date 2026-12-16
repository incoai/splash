#pragma once

#include "metal/abi/Trellis.h"

#ifdef __METAL_VERSION__
#define TRELLIS_CONSTANT constant constexpr
#else
#include <array>
// The CPU references' tile: its words in FITQ order.
using TrellisTile = const uint32_t *;
using TrellisQuad = std::array<float, 4>;
#define TRELLIS_CONSTANT inline constexpr
#endif

// Independent implementation of FITQ 1.0 sections 6.1-6.3. Phase constants and
// code parameters from Morrowmake, Copyright 2026, CC BY 4.0:
// https://github.com/Morrowmake/fitq/blob/794c838a678cc720d5cd69ebc80cf7ae52c1b2d7/FORMAT.md
// https://creativecommons.org/licenses/by/4.0/
TRELLIS_CONSTANT uint32_t kTrellisSyAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
TRELLIS_CONSTANT uint32_t kTrellisQ0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
TRELLIS_CONSTANT uint32_t kTrellisQ1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
#undef TRELLIS_CONSTANT

// 64 steps, so the circular stream has two words per bit of step width.
inline constexpr uint32_t trellis_ring_words(uint32_t code) {
  return code <= TrellisT3 ? code : code == TrellisT3p5 ? 12u : 16u;
}

// Restore one oQh v2 tile to FITQ word order without expanding the weights.
// blocks points to this tile's first four words. Adjacent blocks of the same
// tile are blockStride words apart (four times the actual group width).
// tileStride interleaves corresponding words of adjacent tiles (TRELLIS_TILE_STRIDE).
template <class Output, class Input>
inline void trellis_unpack_tile(Output tile, Input blocks, uint32_t code, uint32_t blockStride,
                                uint32_t tileStride) {
  const uint32_t group = trellis_words(code) / 4;
  const uint32_t coarse = trellis_ring_words(code) / 4;
  const uint32_t fine = group - coarse;
  for (uint32_t part = 0; part < 4; ++part) {
    // Each 16-step part has fine then coarse words. Its first four words
    // precede all parts' tails. FITQ stores the complete coarse ring first.
    for (uint32_t i = 0; i < group; ++i) {
      const uint32_t index = i < 4 ? 4 * part + i : 16 + (group - 4) * part + (i - 4);
      const uint32_t dest = i < fine ? 4 * coarse + part * fine + i : part * coarse + (i - fine);
      tile[dest * tileStride] = blocks[(index / 4) * blockStride + index % 4];
    }
  }
}

// Align the step's last bit to the low bit. The preceding word wraps
// within the coarse ring, never into the fine bits of a split code.
template <class Tile>
inline auto trellis_state(Tile tile, uint32_t words, uint32_t step) {
  const uint32_t last = (step + 1) * (words / 2) - 1;
  const uint32_t word = last / 32;
  const uint32_t shift = 31 - (last % 32);
  const auto previous = tile[word ? word - 1 : words - 1];
  // Splitting the left shift avoids shifting by 32 when shift is zero.
  return (tile[word] >> shift) | ((previous << (31 - shift)) << 1);
}

// T5 packs eight triples per byte lane of three words. Six are contiguous,
// the final two occupy the top two bits of each byte in the three words.
template <class Tile>
inline auto trellis_fine3(Tile fine, uint32_t step) {
  const uint32_t slot = step % 8;
  const auto group = fine + 3 * (step / 8);
  if (slot < 6) return (group[slot / 2] >> (3 * (slot % 2))) & 0x07070707u;
  if (slot == 6) return ((group[0] >> 6) & 0x03030303u) | ((group[1] >> 4) & 0x04040404u);
  return ((group[1] >> 7) & 0x01010101u) | ((group[2] >> 5) & 0x06060606u);
}

// Four consecutive columns at (row, 4 * quad), for a validated code and
// a complete 16 x 16 FITQ tile. Scaling and rotations belong to the caller.
template <class Tile>
inline auto trellis_bytes(Tile tile, uint32_t code, uint32_t row, uint32_t quad) {
  const uint32_t step = 4 * row + quad;
  const uint32_t words = trellis_ring_words(code);
  auto state = trellis_state(tile, words, step);
  decltype(state) values;
  if (code <= TrellisT3) {
    const auto mix = state * kTrellisSyAv[quad];
    values = mix + (mix & 0x87878787u) * 17u;
  } else {
    const auto fine = tile + words;
    const auto x = code == TrellisT3p5 ? state & 0x00FFFFFFu : state;
    const auto mix = x * kTrellisQ0[quad];
    constexpr uint32_t mask = 0x0F0F0F0Fu;
    auto coarse = (mix & mask) + ((mix >> 4) & mask);
    if (code != TrellisT3p5) coarse += (x * kTrellisQ1[quad]) & mask;
    // The largest result is 229, so these sums never carry across bytes.
    if (code <= TrellisT4) {
      values = coarse + 4 * ((fine[row] >> (2 * quad)) & 0x03030303u);
    } else if (code == TrellisT5) {
      values = 4 * coarse + 7 * trellis_fine3(fine, step);
    } else {
      values = 4 * coarse + 3 * ((fine[step / 2] >> (4 * (step % 2))) & mask);
    }
  }
  return values;
}

inline constexpr float trellis_centre(uint32_t code) {
  return code <= TrellisT3 ? 32347.0f / 256.0f : code == TrellisT3p5 ? 21.0f : code == TrellisT4 ? 28.5f
                                              : code == TrellisT5 ? 114.5f : 112.5f;
}

#ifndef __METAL_VERSION__
// The centred values of four consecutive columns (CPU references).
inline TrellisQuad trellis_quad(TrellisTile tile, uint32_t code, uint32_t row, uint32_t quad) {
  const uint32_t values = trellis_bytes(tile, code, row, quad);
  const float centre = trellis_centre(code);
  return {float(values & 255u) - centre, float((values >> 8) & 255u) - centre,
          float((values >> 16) & 255u) - centre, float(values >> 24) - centre};
}
#endif

#ifdef __METAL_VERSION__
using namespace metal;

// Codes up to T3 centre at 32347/256, which half does not hold: the GGUF
// tiles stage q - 126 exactly and their epilogue adds the rest of the centre
// times the row's input sum. The other codes' centred values fit half.
constant constexpr float kTrellisCentreRest = 126.0f - 32347.0f / 256.0f;
inline half trellis_staged_centre(uint code) { return code <= TrellisT3 ? 126.0h : half(trellis_centre(code)); }

// Four codes of one quad as q - centre in half: at 512 the half spacing is
// 0.5, so 512 + q and 512 + centre are exact for half-integer centres too.
inline half4 trellis_half4(uint bytes, half centre) {
  const auto even = as_type<half2>(((bytes << 1) & 0x01fe01feu) | 0x60006000u);
  const auto odd = as_type<half2>(((bytes >> 7) & 0x01fe01feu) | 0x60006000u);
  return half4(even, odd).xzyw - (512.0h + centre);
}

#endif
