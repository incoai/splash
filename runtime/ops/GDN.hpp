#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/GDN.h"
#include "ops/LaneRows.hpp"
#include "ops/LaneTable.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/RecurrentWorkspace.hpp"

#include <cstdint>
#include <limits>
#include <span>
#include <string_view>

namespace splash::ops {

// Tensor geometry, which selects a compiled Metal variant.
struct GdnShape final {
  uint32_t keyHeads = 0;
  uint32_t valueHeads = 0;
  uint32_t headDimension = 0;
  uint32_t convolutionDimension = 0;
  uint32_t packedWidth = 0;
  // Gates the normalized output by sigmoid(z), not silu(z).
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

// The value-head order of the output. Grouped keeps a key head's value heads adjacent. Tiled, GGUF's order, puts value
// head h at (h % heads per key) * key heads + h / heads per key.
enum class GdnHeadOrder : uint8_t { Grouped, Tiled };

// How a prompt's rows scan: by tokens, or from `blockRows` rows on in blocks, on the neural accelerators or the ALUs.
struct GdnPrefillPlan final {
  uint32_t blockRows = std::numeric_limits<uint32_t>::max();
  bool accelerators = false;
  // On the accelerators, whether two simdgroups halve the key columns of each group of state rows.
  bool halves = false;

  [[nodiscard]] constexpr bool inBlocks(uint32_t rows) const noexcept { return rows >= blockRows; }

  bool operator==(const GdnPrefillPlan &) const = default;
};

// Prefill scratch holds whole blocks.
[[nodiscard]] constexpr uint64_t gdnScratchRows(uint64_t rows) noexcept {
  return (rows + SPLASH_GDN_BLOCK_ROWS - 1) / SPLASH_GDN_BLOCK_ROWS * SPLASH_GDN_BLOCK_ROWS;
}

// The recurrent state's storage, one for a runtime and every state it holds. The kernels compute in fp32 and round a
// bf16 state to nearest even as they store it.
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
  // Scratch of gdnScratchRows rows, which a command's sequences use in turn.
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
  metal::MetalBuffer hidden;
};

// A state to cache after a prefill's first `tokens` rows. `convolution` is for one inside the rows: a state at their
// end takes its carry from the prefill's convolutionOut.
struct GdnPrefillCapture final {
  uint32_t tokens = 0;
  metal::MetalBuffer convolution;
  metal::MetalBuffer recurrent;
};

// The bytes of one layer's decode tape, on which a step leaves its rows; the lane's next step folds those it accepted
// into the state before its own. A cell's tape holds every layer's.
[[nodiscard]] uint64_t gdnTapeLayerBytes(const GdnShape &shape) noexcept;

struct GdnDecodeBuffers final {
  metal::MetalBuffer packed;
  metal::MetalBuffer convolutionWeights;
  // Each lane's state cells, a table of four sets: the cell before the step, which it reads, the cell after it, which
  // it writes, then the tapes of the two.
  LaneTable states;
  // Each lane's accepted rows of the previous step, which its state does not hold yet, as a row mask; 0 for none.
  std::span<const uint32_t> pendingPaths;
  // Each lane's 1 to `laneCap` rows of the step, ascending and not overlapping, written on the device by the proposer.
  metal::MetalBuffer laneRows;
  uint32_t rows = 0;
  uint32_t laneCap = 0;
  metal::MetalBuffer decayWeights;
  metal::MetalBuffer timeBias;
  NormWeights mixerNorm;
  metal::MetalBuffer hidden;
  // Each row's place in its block's tree. The rows of a short chain advance the state in turn; any other row reads the
  // state before the block along its own path.
  metal::MetalBuffer tree;
  LinearScratch linearScratch{};
};

// Folds the rows that one lane retained of its step into a cached state.
struct GdnFoldBuffers final {
  // The cell the step wrote, which holds the state before the step's rows, and its tape, which holds the rows.
  metal::MetalBuffer state;
  metal::MetalBuffer tape;
  // The row mask of the retained path.
  metal::MetalBuffer retainedRows;
  // The cached cell: convolution rows at the lane cell's offsets, then each layer's codes.
  metal::MetalBuffer fold;
};

// The int8 rows of a step's output projection, which the gate writes in place of the hidden ones; a sequence's begin at
// firstRow.
struct GdnOutputCodes final {
  LinearScratch scratch{};
  LinearInput layout = LinearInput::Plain;
  uint32_t storageRows = 0;
  uint32_t firstRow = 0;
};

// Simdgroups per threadgroup for narrow (_r8, <= SPLASH_GDN_NARROW_ROWS) and wide (_r16) GDN decode kernels.
struct GdnDecodeSimdgroups final {
  uint32_t narrow = SPLASH_GDN_DECODE_SIMDGROUPS;
  uint32_t wide = SPLASH_GDN_DECODE_SIMDGROUPS;

  constexpr GdnDecodeSimdgroups() noexcept = default;
  constexpr GdnDecodeSimdgroups(uint32_t both) noexcept : narrow(both), wide(both) {}
  constexpr GdnDecodeSimdgroups(uint32_t narrowSimdgroups, uint32_t wideSimdgroups) noexcept
      : narrow(narrowSimdgroups), wide(wideSimdgroups) {}

  [[nodiscard]] constexpr bool valid() const noexcept {
    const auto supported = [](uint32_t sg) noexcept { return sg == SPLASH_GDN_DECODE_SIMDGROUPS || sg == 16; };
    return supported(narrow) && supported(wide);
  }
  [[nodiscard]] constexpr uint32_t forMostRows(uint32_t mostRows) const noexcept {
    return mostRows > SPLASH_GDN_NARROW_ROWS ? wide : narrow;
  }
  bool operator==(const GdnDecodeSimdgroups &) const noexcept = default;
};

class GDN final {
public:
  [[nodiscard]] static constexpr RecurrentWorkspace workspace(const GdnShape &shape, uint64_t rows) noexcept {
    const uint64_t blockRows = gdnScratchRows(rows), values = uint64_t{shape.valueHeads} * shape.headDimension;
    return {.packed = rows * shape.packedWidth * 2,
            .keyBlocks = blockRows * 2 * shape.keyHeads * shape.headDimension * 2,
            .solutions = blockRows * values * 2,
            .decay = rows * gdn_gate_values(shape.keyHeads, shape.valueHeads) * 4,
            .beta = rows * shape.valueHeads * 2,
            .outputs = rows * values * 2,
            .hidden = rows * values * 2};
  }
  // Captures must ascend. Each ends a run of the scan, where a bf16 state or a scan in blocks rounds as a prefill that
  // ends there would. Without `codes` a capture holds the state as it is.
  static void addPrefill(metal::CommandGraph &graph, const metal::MetalBackend &backend,
                         GdnPrefillBuffers buffers, GdnShape shape, uint32_t tokens,
                         GdnStateFormat state, GdnHeadOrder order,
                         std::span<const GdnPrefillCapture> captures = {}, bool codes = true,
                         GdnPrefillPlan plan = {}, const GdnOutputCodes &output = {});
  // Most rows any lane's block or pending path holds in a decode step; picks narrow (_r8) vs wide (_r16).
  [[nodiscard]] static uint32_t decodeMostRows(uint32_t laneCap, std::span<const uint32_t> pendingPaths);
  // Also writes the out-projection's `input` table into buffers.linearScratch when it is not Plain, and throws when
  // that cannot hold it. `simdgroups`, SPLASH_GDN_DECODE_SIMDGROUPS or 16, does not change the result.
  static PreparedInput addDecode(metal::CommandGraph &graph, GdnDecodeBuffers buffers,
                                 GdnShape shape, uint32_t layer,
                                 GdnStateStrides state,
                                 GdnHeadOrder order,
                                 LinearInput input,
                                 GdnDecodeSimdgroups simdgroups = GdnDecodeSimdgroups{});
  // Writes the state after the retained path's first `rows` rows, bit for bit what the lane's next step would hold. A
  // path of fewer rows leaves the fold as it was; without `codes` the fold keeps the state's own format.
  static void addFold(metal::CommandGraph &graph, GdnFoldBuffers buffers, GdnShape shape,
                      uint32_t layers, uint32_t rows, GdnStateStrides state, uint64_t codesLayerBytes,
                      bool codes = true);
};

} // namespace splash::ops
