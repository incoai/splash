#pragma once

// Hyper-connections (kernels/shared/hyper_connection.metal): a residual of
// several parallel fp32 streams per row, which a mix (norm, low, mix) joins
// into a block's input in place of a norm, and to which the block's output
// is added back, scaled by each stream's injection weight (combine, or the
// next mix's norm).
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

// The mix norm kernel addNorm runs for `hidden` values per stream: a
// threadgroup per stream of `groupRows` rows (1 or 2; a mix of decode's few
// rows) or, for 0, the loaded one of a threadgroup per row; of the kernels
// that first combine a block's output into the streams or the others.
[[nodiscard]] std::string hyperNormKernel(uint32_t groupRows, uint32_t hidden, bool combines = false);

// What the norm of an injecting mix of up to HYPER_CONNECTION_NORM_STREAM_ROWS
// rows binds beside its buffers (metal/abi/HyperConnection.h): each row's
// streams' parts of its injection dots and a counter for each group of rows,
// zero at allocation and after each norm. Reused serially within one command
// stream.
struct HyperNormScratch final {
  metal::MetalBuffer partials;
  metal::MetalBuffer counters;
  static constexpr uint64_t kPartialsBytes = uint64_t{HYPER_CONNECTION_NORM_STREAM_ROWS} *
                                             HYPER_CONNECTION_MAXIMUM_STREAMS * HYPER_CONNECTION_MAXIMUM_STREAMS *
                                             sizeof(float);
  static constexpr uint64_t kCountersBytes = uint64_t{HYPER_CONNECTION_NORM_STREAM_ROWS} * sizeof(uint32_t);
};

// A looped Qwen4's entry into a pass after the first
// (kernels/shared/loop_adapter.metal): `streams` the pass before's exit,
// which it keeps in `exits` for the pass's mixers, and then the entry; the
// streams that entered the loop's first pass; the projection of the exit's
// and the anchor's norms (fp32 rows of the streams' width); the exit's norm
// weights; and the pass's state and mix gates (fp32 [streams][hidden]).
struct HyperLoopEntry final {
  metal::MetalBuffer streams, exits, anchor, delta;
  NormWeights exitNorm;
  metal::MetalBuffer stateGate, mixGate;
};

struct HyperConnection final {
  // streams[r] = rows of fp32 [streams][hidden], each a copy of embedding[r].
  static void addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer streams,
                      HyperShape shape, uint32_t rows);
  // The normalized streams (bf16) and, with inject, the injection weights
  // (fp32 [rows][streams]), of a shape its kernels are compiled for
  // (hyper_connection_norm_compiled). With `branch`, the streams first take
  // the block output `branch` by the injection weights `weights` holds, as
  // addCombine adds it, in the same dispatch. A register-tile projection
  // reading the output prepares its own table. Up to
  // HYPER_CONNECTION_NORM_STREAM_ROWS rows run a threadgroup per stream of
  // `groupRows` rows (1 or 2, normGroupRows), an injecting mix's on
  // `scratch`; more a threadgroup per row, whose injection weights differ by
  // rounding.
  static void addNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                      metal::MetalBuffer inject, metal::MetalBuffer normalized, metal::MetalBuffer weights,
                      HyperShape shape, uint32_t rows, metal::MetalBuffer branch = {},
                      const HyperNormScratch &scratch = {}, uint32_t groupRows = 1);
  // The rows each threadgroup of the norm of a mix of `rows` rows takes on
  // `cores` GPU cores (addNorm's groupRows): one while the mix's threadgroups
  // of one row are no more than `rowThreadgroupsPerCore`
  // (KernelCalibration::hyperNorm) a core, else two, which read a stream's
  // norm and injection weights once for both; 0, a threadgroup a row, past
  // HYPER_CONNECTION_NORM_STREAM_ROWS rows.
  [[nodiscard]] static uint32_t normGroupRows(uint32_t rows, uint32_t cores,
                                              uint32_t rowThreadgroupsPerCore) noexcept;
  // silu(low / streams) in place or, with a table layout, into the table
  // alone, leaving `low` as it was: a mix's low step, where its down
  // projection does not apply it (LinearEpilogue::HyperLow).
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
  // A looped Qwen4's entry (HyperLoopEntry), and a mixer of the streams:
  // kappa streams + gamma delta, delta scaled to each stream's RMS, kappa and
  // gamma fp32 [streams][hidden]; of a shape the norm's kernels are compiled for.
  static void addLoopEntry(metal::CommandGraph &graph, const HyperLoopEntry &entry, HyperShape shape, uint32_t rows);
  static void addLoopMixer(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer delta,
                           metal::MetalBuffer kappa, metal::MetalBuffer gamma, HyperShape shape, uint32_t rows);
};

} // namespace splash::ops
