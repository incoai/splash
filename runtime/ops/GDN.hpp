#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/GDN.h"
#include "ops/LaneRows.hpp"
#include "ops/LaneTable.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <limits>
#include <span>
#include <string_view>

namespace splash::ops {

// Tensor geometry mapped to a compiled Metal variant during graph construction.
struct GdnShape final {
  uint32_t keyHeads = 0;
  uint32_t valueHeads = 0;
  uint32_t headDimension = 0;
  uint32_t convolutionDimension = 0;
  uint32_t packedWidth = 0;
  // Gates the normalized output by sigmoid(z) (Qwen3.8-Flash-Next), not silu(z).
  bool sigmoidGate = false;

  [[nodiscard]] constexpr bool valid() const noexcept {
    return keyHeads && valueHeads && valueHeads % keyHeads == 0 &&
           headDimension && convolutionDimension && packedWidth &&
           convolutionDimension ==
               (uint64_t{2} * keyHeads + valueHeads) * headDimension &&
           packedWidth >= convolutionDimension +
                              uint64_t{valueHeads} * headDimension +
                              uint64_t{2} * valueHeads;
  }

  bool operator==(const GdnShape &) const = default;
};

// The value-head order of the GDN output, the out_proj input columns. Grouped
// keeps a key head's value heads adjacent; Tiled is llama.cpp's GGUF order,
// value head h at (h % heads per key) * key heads + h / heads per key.
enum class GdnHeadOrder : uint8_t { Grouped, Tiled };

// How the runs of a prompt's rows scan (GDN::addPrefill): by tokens, or from
// `blockRows` rows on in blocks of SPLASH_GDN_BLOCK_ROWS (metal/abi/GDN.h), on
// the neural accelerators of a GPU that has them or on its ALUs.
struct GdnPrefillPlan final {
  uint32_t blockRows = std::numeric_limits<uint32_t>::max();
  bool accelerators = false;

  // Whether a run of `rows` rows scans in blocks: where its own hidden rows
  // hold its blocks' solutions and, for the accelerators, a partial last
  // block's keys and queries.
  [[nodiscard]] bool inBlocks(const GdnShape &shape, uint32_t rows) const noexcept;

  bool operator==(const GdnPrefillPlan &) const = default;
};

// The recurrent state's storage, selected once for a runtime and every state
// it holds: fp32, or bf16 at half the bytes. The kernels compute in fp32 with
// either; they widen a bf16 state where they load it and round it to nearest
// even where they store it.
enum class GdnStateFormat : uint32_t { Float32 = 1, BFloat16 = 2 };

[[nodiscard]] constexpr bool validFormat(GdnStateFormat format) noexcept {
  return format == GdnStateFormat::Float32 || format == GdnStateFormat::BFloat16;
}

[[nodiscard]] constexpr std::string_view formatName(GdnStateFormat format) noexcept {
  switch (format) {
  case GdnStateFormat::Float32: return "fp32";
  case GdnStateFormat::BFloat16: return "bf16";
  }
  return "invalid";
}

[[nodiscard]] constexpr uint32_t elementBytes(GdnStateFormat format) noexcept {
  return format == GdnStateFormat::BFloat16 ? 2 : 4;
}

struct GdnStateStrides final {
  uint64_t convolutionLayerBytes = 0;
  uint64_t recurrentLayerBytes = 0;
  uint64_t convolutionStateBytes = 0;
  GdnStateFormat format{};

  [[nodiscard]] constexpr bool valid() const noexcept {
    return convolutionLayerBytes && recurrentLayerBytes &&
           convolutionStateBytes && validFormat(format);
  }
};

struct GdnPrefillBuffers final {
  metal::MetalBuffer packed;
  metal::MetalBuffer convolutionWeights;
  metal::MetalBuffer convolutionIn;
  metal::MetalBuffer convolutionOut;
  // The rows' keys and queries, a run of the rows at a time (addPrefill):
  // its keys' rows, then its queries', or for a scan in blocks on the
  // accelerators its blocks of both (metal/abi/GDN.h).
  metal::MetalBuffer keyRows;
  metal::MetalBuffer values;
  metal::MetalBuffer decayWeights;
  metal::MetalBuffer timeBias;
  metal::MetalBuffer decay;
  metal::MetalBuffer beta;
  metal::MetalBuffer recurrentIn;
  metal::MetalBuffer recurrentOut;
  metal::MetalBuffer recurrentRows;
  NormWeights mixerNorm;
  // The gate writes it last; until then a scan in blocks keeps its blocks'
  // solutions there, and a partial last block's keys and queries.
  metal::MetalBuffer hidden;
};

// A state a prefill caches after its first `tokens` rows: the codes of its
// recurrent state (ops::StateCodec) in `recurrent` and, for a state inside
// the rows, the convolution carry in `convolution`, which the prefill stores
// there as a prefill ending there would and continues from. A state at the
// rows' end takes its carry from the prefill's convolutionOut.
struct GdnPrefillCapture final {
  uint32_t tokens = 0;
  metal::MetalBuffer convolution;
  metal::MetalBuffer recurrent;
};

// One layer's decode tape (metal/abi/GDN.h): a step leaves its rows'
// convolution inputs, k, v and gates on the tape of the state cell it
// writes, and the lane's next step folds the path of rows it accepted into
// the state before its own, so the state cell a step writes holds the state
// before the step's rows. A cell's tape holds every layer's, this many
// bytes apart.
[[nodiscard]] uint64_t gdnTapeLayerBytes(const GdnShape &shape) noexcept;

struct GdnDecodeBuffers final {
  metal::MetalBuffer packed;
  metal::MetalBuffer convolutionWeights;
  // Each lane's state cells, a table of four sets (laneTable): the state of
  // the cell before the step, which it reads, and of the cell after it,
  // which it writes, then the tapes of those cells, every layer's: the
  // pending rows of the cell before, and the cell after's, where the step
  // leaves its rows.
  LaneTable states;
  // Each lane's path of the previous step's rows it accepted, which its
  // state does not hold yet: a row mask (metal/abi/VerifyTree.h, its
  // anchor's bit and the bits of its rows below it), 0 after a prefill or a
  // restore.
  std::span<const uint32_t> pendingPaths;
  // Each lane's block of the step's `rows` rows (SplashLaneRows: its first
  // row and rows, ascending, not overlapping), which the step's proposer
  // writes on the device: its rows of the packed, hidden, table and tree
  // rows, 1 to `laneCap` of them (verifyLaneCap). A row of no lane
  // (VerifyRowsParams) it leaves alone.
  metal::MetalBuffer laneRows;
  uint32_t rows = 0;
  uint32_t laneCap = 0;
  metal::MetalBuffer decayWeights;
  metal::MetalBuffer timeBias;
  NormWeights mixerNorm;
  metal::MetalBuffer hidden;
  // The step's rows' places in their blocks' trees (SplashTreeRow, a row of
  // the step's rows each): the rows of a chain of up to four advance the state
  // in turn, a longer one's and another tree's each read the state before the
  // block along their own path, and every row's convolution reads its path's
  // tokens.
  metal::MetalBuffer tree;
  LinearScratch linearScratch{};
};

// A lane's decode step to fold rows of alone (GDN::addFold): the state of
// the cell the step wrote, which holds the state before its rows, and that
// cell's tape, where its rows are; the path of them the lane retained, the
// row mask the step's acceptance wrote (metal/abi/VerifyTree.h); and the
// cached state's cell the fold writes: the convolution rows at the lane
// cell's offsets, then each layer's codes (ops::StateCodec).
struct GdnFoldBuffers final {
  metal::MetalBuffer state;
  metal::MetalBuffer tape;
  metal::MetalBuffer retainedRows;
  metal::MetalBuffer fold;
};

class GDN final {
public:
  // Each capture inside the rows, ascending, ends one run of the prepare and
  // scan dispatches; every run stores its state in recurrentOut, which the
  // next continues from in place, and the convolution carry of a capture in
  // its buffer; the gate then runs once over every row. A capture's codes
  // follow the run that ends at it, and a capture at the rows' end, after
  // every capture inside them, follows the last run. Without `codes` a capture
  // holds the state as it is; with them, the run after a capture continues from
  // its codes decoded, as a restore does. A run scans by tokens, which is
  // sequential: with an fp32 state and no codes such runs compute what one run
  // does, and a bf16 state is rounded at each capture as a prefill ending there
  // rounds it. A run that `plan` scans in blocks starts its blocks with its
  // first row: the runs then round otherwise than one run would, and as a
  // prefill ending at each capture does.
  static void addPrefill(metal::CommandGraph &graph, const metal::MetalBackend &backend,
                         GdnPrefillBuffers buffers, GdnShape shape, uint32_t tokens,
                         GdnStateFormat state, GdnHeadOrder order,
                         std::span<const GdnPrefillCapture> captures = {}, bool codes = true,
                         GdnPrefillPlan plan = {});
  // The step of buffers.pendingPaths' lanes, 1 to SPLASH_MAXIMUM_BATCH_WIDTH.
  // Also writes the out-projection's `input` table into
  // buffers.linearScratch when it is not Plain, the table rows of the step's
  // rows, and throws when the scratch cannot hold it.
  // Each threadgroup, a value head of a lane, runs `simdgroups` simdgroups:
  // SPLASH_GDN_DECODE_SIMDGROUPS, or 16 (decodeSimdgroups), the same bits.
  static PreparedInput addDecode(metal::CommandGraph &graph, GdnDecodeBuffers buffers,
                                 GdnShape shape, uint32_t layer,
                                 GdnStateStrides state,
                                 GdnHeadOrder order,
                                 LinearInput input, uint32_t simdgroups = SPLASH_GDN_DECODE_SIMDGROUPS);
  // The simdgroups of a decode step's threadgroups over `lanes` lanes on
  // `cores` GPU cores: `ownCoreSimdgroups` (KernelCalibration::gdn) where the
  // step's threadgroups are no more than the cores, else
  // SPLASH_GDN_DECODE_SIMDGROUPS.
  [[nodiscard]] static uint32_t decodeSimdgroups(const GdnShape &shape, uint32_t lanes, uint32_t cores,
                                                 uint32_t ownCoreSimdgroups) noexcept;
  // The state after the first `rows` rows of the path a lane retained of a
  // decode step's rows, in each of `layers` layers, as a cached state stores
  // it in buffers.fold: those rows folded into the state before them, the
  // convolution rows they leave as they are and the recurrent state as its
  // codes, each layer's codesLayerBytes after the last; bit for bit the rows
  // and the codes ops::StateCodec makes of the state the lane's next step
  // holds when the lane retained exactly those rows. A lane whose path holds
  // fewer leaves the fold as it was. Without `codes` the fold holds the
  // recurrent state as the lane's cell would, in its format.
  static void addFold(metal::CommandGraph &graph, GdnFoldBuffers buffers, GdnShape shape,
                      uint32_t layers, uint32_t rows, GdnStateStrides state, uint64_t codesLayerBytes,
                      bool codes = true);
};

} // namespace splash::ops
