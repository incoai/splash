#pragma once

// Latent rotation (kernels/shared/latent_rotation.metal), DeepSeek-V4.1's:
// vectors RMS normalized or not, their last pairs rotated by their row's
// position, forward or back, and rounded to an FP8 or FP4 grid or not, as
// bf16. The model's window latents, compressed latents, indexer queries and
// keys and attention output each take a combination of them
// (metal/abi/LatentRotation.h).

#include "metal/CommandGraph.hpp"
#include "metal/abi/LatentNorms.h"
#include "metal/abi/LatentRotation.h"
#include "ops/LatentAttention.hpp"

#include <cstdint>

namespace splash::ops {

enum class LatentRounding : uint32_t {
  None = LATENT_ROUND_NONE,
  Fp8 = LATENT_ROUND_FP8,
  Fp4E4m3Scale = LATENT_ROUND_FP4_E4M3_SCALE,
  Fp4Pow2Scale = LATENT_ROUND_FP4_POW2_SCALE,
};

// `vectors` vectors of `width` values per row, the last ropePairs pairs of
// each rotated, back where inverse; each RMS normalized first where
// normalize, by weights of `width` values and normEpsilon.
struct LatentRotationShape final {
  uint32_t vectors = 0;
  uint32_t width = 0;
  uint32_t ropePairs = 0;
  bool inverse = false;
  LatentRounding rounding = LatentRounding::None;
  bool normalize = false;
  float normEpsilon = 0.0f;
};

struct LatentRotation final {
  // Rotate only the final pairs of each bf16 query vector in place.
  static void addQuery(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer frequencies,
                       metal::MetalBuffer positions, uint32_t vectors, uint32_t width, uint32_t pairs, uint32_t rows);

  // output = bf16 [rows][vectors][width] of input (bf16, or fp32 where
  // floatInput) of the same shape: normalized by `norm` (fp32 [width],
  // unread unless shape.normalize), rotated by positions[row] (uint32
  // [rows]) times frequencies[pair] (fp32 [ropePairs]), and rounded.
  // With normalized fp32 input, optionally save the bf16 values just
  // after normalization, before rotating or rounding.
  static void add(metal::CommandGraph &graph, metal::MetalBuffer input, bool floatInput, metal::MetalBuffer norm,
                  metal::MetalBuffer frequencies, metal::MetalBuffer positions, metal::MetalBuffer output,
                  LatentRotationShape shape, uint32_t rows, metal::MetalBuffer normalized = {});

  // add with a vector's loads in flight before its arithmetic
  // (kernels/shared/latent_norms.metal), the same bits, for the fp32 shapes
  // a DeepSeek-V4.1 decode step has: its attention's output rotated back,
  // its indexer's queries and keys and its compressed latents. For any other
  // it adds nothing and returns false.
  [[nodiscard]] static bool addAhead(metal::CommandGraph &graph, metal::MetalBuffer input, bool floatInput,
                                     metal::MetalBuffer norm, metal::MetalBuffer frequencies,
                                     metal::MetalBuffer positions, metal::MetalBuffer output,
                                     LatentRotationShape shape, uint32_t rows, metal::MetalBuffer normalized = {});
};

// A decode step's window latents, query latents and key lists, each row's
// loads in flight before its arithmetic (kernels/shared/latent_norms.metal):
// one dispatch with the bits of two LatentRotation::add and a
// LatentAttention::addKeys.
struct LatentNorms final {
  // latents = kv, both bf16 [rows][LATENT_ATTENTION_DIM], as LatentRotation
  // has them of {1, LATENT_ATTENTION_DIM, LATENT_NORMS_PAIRS, false, Fp8,
  // true, normEpsilon}, and normalizedQuery = query, both bf16
  // [rows][LATENT_NORMS_QUERY_WIDTH], as of {1, LATENT_NORMS_QUERY_WIDTH, 0,
  // false, None, true, normEpsilon}.
  struct Vectors final {
    metal::MetalBuffer kv, kvNorm, frequencies, positions, latents;
    metal::MetalBuffer query, queryNorm, normalizedQuery;
    float normEpsilon = 0.0F;
    uint32_t rows = 0;
  };
  // LatentAttention::addKeys' arguments, but that `selected` holds
  // LATENT_NORMS_SELECTED groups a row also with selectedStride 0, which
  // then uses none of them.
  struct KeyLists final {
    metal::MetalBuffer positions, selected, indices, counts;
    LatentAttention::SplitKeys keys;
    uint32_t selectedStride = 0;
    uint32_t keyStride = 0;
    uint32_t rows = 0;
  };
  // Whether the kernels, of fixed widths, take query latents of `queryWidth`
  // values, rotations of `ropePairs` pairs and selections of `groups`.
  [[nodiscard]] static constexpr bool fits(uint32_t queryWidth, uint32_t ropePairs, uint32_t groups) noexcept {
    return queryWidth == LATENT_NORMS_QUERY_WIDTH && ropePairs == LATENT_NORMS_PAIRS &&
           groups == LATENT_NORMS_SELECTED;
  }
  // The vectors, a sequence's key lists, or both in one dispatch, which
  // needs lists that no work between the two would have changed.
  static void add(metal::CommandGraph &graph, const Vectors *vectors, const KeyLists *lists);
};

} // namespace splash::ops
