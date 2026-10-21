#pragma once

// Hyper-connections (kernels/shared/hyper_connection.metal): a residual of
// several parallel fp32 streams per row, which a mix (norm, low, mix) joins
// into a block's input in place of a norm, and to which the block's output
// is added back, scaled by each stream's injection weight (combine).
// The Qwen4 architecture's target (model/Qwen4ExpTarget.cpp) composes them
// with the mixes' projections, which run through ops::Linear.

#include "metal/CommandGraph.hpp"
#include "metal/abi/HyperConnection.h"
#include "ops/Normalization.hpp"
#include "ops/RowCopy.hpp"

#include <cstdint>
#include <string>

namespace splash::ops {

// A control vector's change after a steered layer (addSteer): row `layer`
// of its table of directions, added `scale` times, or, with project, the
// streams' component along that unit direction taken off `scale` times.
struct HyperSteer final {
  uint32_t layer = 0;
  bool project = false;
  float scale = 1.0F;
};

// `streams` streams of `hidden` values per row, and a mix's low rank.
struct HyperShape final {
  uint32_t hidden = 0;
  uint32_t streams = 0;
  uint32_t rank = 0;
  [[nodiscard]] constexpr uint32_t width() const noexcept { return hidden * streams; }
};

// The mix norm kernel addNorm runs for `hidden` values per stream: the
// quarters kernel (an injecting mix of decode's few rows) or the loaded one.
[[nodiscard]] std::string hyperNormKernel(bool quarters, uint32_t hidden);

struct HyperConnection final {
  // streams[r] = rows of fp32 [streams][hidden], each a copy of embedding[r].
  static void addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer streams,
                      HyperShape shape, uint32_t rows);
  // The normalized streams (bf16) and, with inject, the injection weights
  // (fp32 [rows][streams]), of a shape its kernels are compiled for
  // (hyper_connection_norm_compiled). A register-tile projection reading the
  // output prepares its own table.
  static void addNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                      metal::MetalBuffer inject, metal::MetalBuffer normalized, metal::MetalBuffer weights,
                      HyperShape shape, uint32_t rows);
  // silu(low / streams) in place or, with a table layout, into the table
  // alone, leaving `low` as it was.
  static PreparedInput addLow(metal::CommandGraph &graph, metal::MetalBuffer low, HyperShape shape, uint32_t rows,
                              LinearScratch scratch = {}, LinearInput layout = LinearInput::Plain);
  // The block's input: the mean of the normalized streams gated by sigmoid of
  // the mix's up projection.
  static PreparedInput addMix(metal::CommandGraph &graph, metal::MetalBuffer normalized, metal::MetalBuffer gate,
                              metal::MetalBuffer mixed, HyperShape shape, uint32_t rows, LinearScratch scratch = {},
                              LinearInput layout = LinearInput::Plain);
  // Every stream plus the block's output scaled by the stream's injection
  // weight.
  static void addCombine(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                         metal::MetalBuffer weights, HyperShape shape, uint32_t rows);
  // The mean of each of `rows` rows' streams, as bf16 into `destination` at
  // `to`: Qwen3.8-Flash-Next's capture of a layer's output for its DFlash2
  // draft.
  // A control vector's change to every stream of `rows` rows after a
  // steered layer, from `directions`, fp32 rows of `hidden` values
  // (model/ControlVector.hpp).
  static void addSteer(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer directions,
                       HyperSteer steer, HyperShape shape, uint32_t rows);
  static void addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer destination,
                            RowRegion to, HyperShape shape, uint32_t rows);
};

} // namespace splash::ops
