#pragma once

#include "diffusion/Arithmetic.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Diffusion.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace splash::diffusion {

// A projection's weights [outputs][inputs]: int8 rows as Comfy-Org publishes
// them (int8_tensorwise, convrot in groups of 256), rotated
// (metal/abi/Diffusion.h) and with one scale an output, or bf16 rows.
struct ProjectionWeights final {
  uint32_t outputs = 0, inputs = 0;
  metal::MetalBuffer values;  // int8, or bf16 without scales
  metal::MetalBuffer scales;  // fp32 [outputs]
  metal::MetalBuffer bias;    // fp32 [outputs]; none without a bias
  metal::MetalBuffer aneScales{};  // int8 ones that the GPU writes: as the Neural Engine takes them (addWrittenRows)
  [[nodiscard]] bool quantized() const noexcept { return static_cast<bool>(scales); }
  [[nodiscard]] explicit operator bool() const noexcept { return outputs != 0; }
};

// The weights of one transformer block (diffusion/Block.hpp).
struct BlockWeights final {
  metal::MetalBuffer attentionNorm, feedForwardNorm;  // bf16 [hidden]
  metal::MetalBuffer queryNorm, keyNorm;              // bf16 [headSize]
  ProjectionWeights heads;        // hidden -> queries, then keys, then values
  ProjectionWeights attention;    // values -> hidden
  ProjectionWeights gate;         // hidden -> gates, then the values they gate
  ProjectionWeights feedForward;  // gated values -> hidden
  metal::MetalBuffer attentionUpdateNorm, feedForwardUpdateNorm;  // bf16 [hidden], of what each half adds; or none
  // Of a ControlNet's block (diffusion/ControlNet.hpp), hidden -> hidden: what its
  // rows go through on their way in, and to the denoiser's. Most have neither.
  ProjectionWeights before{}, after{};
  Arithmetic attentionArithmetic = Arithmetic::Bf16;  // of a denoiser's (diffusion/AttentionChoice.hpp)
  bool shared = false;  // whether the Neural Engine may take a share of its four projections (StoredProjection)
};

// The update of one projection by every adapter that adapts it at its strength,
// their ranks side by side: y += up (down x), each a projection of its own in
// the type of the rows it updates. For int8 ones both are int8, a scale an
// output: `down`, rotated as int8 weights are, and `up`, whose inputs are what
// `down` makes, not rotated. For the bf16 rows that int8 weights multiply, `down`
// is rotated too. Each part of the outputs (queries, keys, values; or gates,
// gated) reads a run of its own of what `down` makes: the ranks for which its rows
// of `up` are not zero.
struct ProjectionAdapter final {
  ProjectionWeights down;  // inputs -> values, a multiple of DIFFUSION_TILE_OUTPUTS
  ProjectionWeights up;    // a part's values, the most of any -> outputs
  std::array<DiffusionAdapterPart, 3> parts{};
  [[nodiscard]] explicit operator bool() const noexcept { return down.outputs != 0; }
};

struct BlockAdapters final {
  ProjectionAdapter heads, attention, gate, feedForward;
  // In place of the block's own, of those norms that adapters change.
  metal::MetalBuffer attentionNorm, feedForwardNorm, queryNorm, keyNorm;
  metal::MetalBuffer attentionUpdateNorm{}, feedForwardUpdateNorm{};
};

// Outputs [first, first + count) of the projection a checkpoint names
// `module`: rows of its .weight, and of its .weight_scale and .bias where it
// has them.
struct OutputRange final {
  std::string module;
  uint32_t first = 0, count = 0;
};
// A projection as the outputs that make it up, in order: a checkpoint's own,
// or those of several (a text encoder's separate queries, keys and values)
// or in another order (a pixel decoder's, which interleaves them by head).
using ProjectionSource = std::vector<OutputRange>;

struct BlockSource final {
  std::string attentionNorm, feedForwardNorm;  // tensors; none: ones
  std::string queryNorm, keyNorm;
  ProjectionSource heads, attention, gate, feedForward;
  std::string attentionUpdateNorm{}, feedForwardUpdateNorm{};  // none: what a half adds has no norm
  ProjectionSource before{}, after{};  // a ControlNet's; none: the block has none
  Arithmetic attentionArithmetic = Arithmetic::Bf16;  // of a denoiser's (diffusion/AttentionChoice.hpp)
  // What weights that its checkpoint has packed (StoredProjection) are written out as:
  // bf16 rows, or int8 ones as Comfy-Org publishes them, which rounds them once more.
  Arithmetic packedArithmetic = Arithmetic::Bf16;
};

// The projections of a block that its rows go through, in their order.
struct BlockProjection final {
  ProjectionSource BlockSource::*source;
  ProjectionWeights BlockWeights::*weights;
  ProjectionAdapter BlockAdapters::*adapter;
  uint32_t parts;  // the equal ones that its outputs lie in: queries, keys, values; or gates, gated
};
inline constexpr std::array<BlockProjection, 4> kBlockProjections{{
    {&BlockSource::heads, &BlockWeights::heads, &BlockAdapters::heads, 3},
    {&BlockSource::attention, &BlockWeights::attention, &BlockAdapters::attention, 1},
    {&BlockSource::gate, &BlockWeights::gate, &BlockAdapters::gate, 2},
    {&BlockSource::feedForward, &BlockWeights::feedForward, &BlockAdapters::feedForward, 1},
}};

} // namespace splash::diffusion
