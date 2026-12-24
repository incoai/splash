#pragma once

// Hyper-connections: a residual of several parallel fp32 or bf16 streams per row. A mix joins them into a block's
// input, and the block's output is added back to each stream, scaled by its injection weight.

#include "metal/CommandGraph.hpp"
#include "metal/abi/HyperConnection.h"
#include "ops/Normalization.hpp"
#include "ops/RowCopy.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace splash::ops {

// `streams` streams of `hidden` values per row, and a mix's low rank.
struct HyperShape final {
  uint32_t hidden = 0;
  uint32_t streams = 0;
  uint32_t rank = 0;
  FloatOutput streamElement = FloatOutput::Float32;
  [[nodiscard]] constexpr uint32_t width() const noexcept { return hidden * streams; }
};

// A block's bf16 output rows and the fp32 [rows][streams] injection weights they are added with.
struct HyperBranch final {
  metal::MetalBuffer rows, weights;
};
// The block outputs that a norm first adds to the streams, which keep the sums where it `stores`. Only a norm of more
// than HYPER_CONNECTION_NORM_STREAM_ROWS rows adds two or stores nothing.
struct HyperBranches final {
  std::vector<HyperBranch> added;
  bool stores = true;
};

// `groupRows` is 1 or 2 rows per threadgroup of one stream, or 0 for a threadgroup per row, which alone writes `codes`.
[[nodiscard]] std::string hyperNormKernel(uint32_t groupRows, uint32_t hidden, size_t branches = 0, bool stores = true,
                                          bool codes = false);

// For the norm of an injecting mix of few rows. The counters must be zero before each norm, which leaves them so;
// reuse it only serially, within one command stream.
struct HyperNormScratch final {
  metal::MetalBuffer partials;
  metal::MetalBuffer counters;
  static constexpr uint64_t kPartialsBytes = uint64_t{HYPER_CONNECTION_NORM_STREAM_ROWS} *
                                             HYPER_CONNECTION_MAXIMUM_STREAMS * HYPER_CONNECTION_MAXIMUM_STREAMS *
                                             sizeof(float);
  static constexpr uint64_t kCountersBytes = uint64_t{HYPER_CONNECTION_NORM_STREAM_ROWS} * sizeof(uint32_t);
};

// A chunk's mix whose norm writes int8 rows for the down projection and whose up projection reads the streams.
struct HyperCodedMix final {
  metal::MetalBuffer streams;
  const NormWeights &norm;
  metal::MetalBuffer inject;
  const Projection &down, &up;
  metal::MetalBuffer codes, low, mixed, weights;
};

// A looped Qwen4's entry into a pass after the first. `streams` holds the pass before's exit, which is kept in `exits`,
// and then the entry; `anchor` holds the streams that entered the first pass. The gates are fp32 [streams][hidden].
struct HyperLoopEntry final {
  metal::MetalBuffer streams, exits, anchor, delta;
  NormWeights exitNorm;
  metal::MetalBuffer stateGate, mixGate;
};

struct HyperConnection final {
  // Every stream starts as a copy of the row's embedding.
  static void addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer streams,
                      HyperShape shape, uint32_t rows);
  // Adds `branches` in order, as addCombine does, then writes bf16 normalized streams and, with `inject`, injection
  // weights, which may go over a branch's. A groupRows of 0 gives values that differ by rounding.
  static void addNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                      metal::MetalBuffer inject, metal::MetalBuffer normalized, metal::MetalBuffer weights,
                      HyperShape shape, uint32_t rows, const HyperBranches &branches = {},
                      const HyperNormScratch &scratch = {}, uint32_t groupRows = 1, bool codes = false);
  // addNorm for a down projection that scales the streams (Linear::scalesHyperLow): the streams times their norm weights
  // alone, as bf16 rows and in the projection's Table16, and what it takes the scales and injection weights from in
  // `parts`. Of fp32 streams and at most one branch, which they keep.
  static PreparedInput addNormTable(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                                    metal::MetalBuffer inject, metal::MetalBuffer normalized, HyperShape shape,
                                    uint32_t rows, const HyperBranches &branches, const LinearScratch &scratch,
                                    const metal::MetalBuffer &parts);
  // addNorm's groupRows: 1 while that makes at most kHyperNormThreadgroupsPerCore, else 2; 0 past
  // HYPER_CONNECTION_NORM_STREAM_ROWS rows.
  [[nodiscard]] static uint32_t normGroupRows(uint32_t rows, uint32_t cores) noexcept;
  // silu(low / streams), in place or, with a table layout, into the table alone.
  static PreparedInput addLow(metal::CommandGraph &graph, metal::MetalBuffer low, HyperShape shape, uint32_t rows,
                              LinearScratch scratch = {}, LinearInput layout = LinearInput::Plain);
  // The mean of the normalized streams, each gated by the sigmoid of the mix's up projection.
  static PreparedInput addMix(metal::CommandGraph &graph, metal::MetalBuffer normalized, metal::MetalBuffer gate,
                              metal::MetalBuffer mixed, HyperShape shape, uint32_t rows, LinearScratch scratch = {},
                              LinearInput layout = LinearInput::Plain);
  [[nodiscard]] static bool takesCodes(const Linear &prefill, uint32_t rows) noexcept;
  [[nodiscard]] static bool takesCodes(const Linear &prefill, const Projection &down, const Projection &up,
                                       uint32_t rows) noexcept;
  static void addCodedMix(metal::CommandGraph &graph, const Linear &prefill, const HyperCodedMix &mix, HyperShape shape,
                          uint32_t rows, const HyperBranches &branches);
  // Adds the block's output to every stream, scaled by the stream's injection weight.
  static void addCombine(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                         metal::MetalBuffer weights, HyperShape shape, uint32_t rows);
  // Writes the mean of each row's streams, as bf16, to `to` in `destination`.
  static void addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer destination,
                            RowRegion to, HyperShape shape, uint32_t rows);
  // The mixer computes kappa streams + gamma delta, with delta scaled to each stream's RMS; kappa and gamma are fp32
  // [streams][hidden]. The norm's kernels must be compiled for the shape.
  static void addLoopEntry(metal::CommandGraph &graph, const HyperLoopEntry &entry, HyperShape shape, uint32_t rows);
  static void addLoopMixer(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer delta,
                           metal::MetalBuffer kappa, metal::MetalBuffer gamma, HyperShape shape, uint32_t rows);
};

} // namespace splash::ops
