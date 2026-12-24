#pragma once

// The message gate (kernels/shared/message_gate.metal,
// message_gate_matrix.metal): a row x takes a message m, a mix of the pass
// before's two states, by gates of a low-rank projection of both: g =
// down(norm(x), norm(m)), the two RMS-normalized without weights side by side
// and rounded to bf16, its rank values rounded to bf16 too (a bf16 projection
// in the source); the gated row (1 - tanh(forget g)) x + tanh(gain g) m in
// fp32; then the weighted RMS norm of the projections that read it, into
// their bf16 input. A call runs up to kMaximumGates gates of the same rows in
// two dispatches, the down projection's and the rest's, from x's fp32 rows
// and the scalars the block residual mix that wrote them left beside them
// (ops::BlockResidualMix::addMix): the gates mix the messages themselves, so
// that nothing stores them.
//
// Its three projections are float segments, of F32 or BF16 rows, all of a
// call's of one format, a rank of MESSAGE_GATE_RANK and a hidden of whole runs
// of MESSAGE_GATE_ROW_COLUMNS, at most 2,304, and add refuses any other call
// (requireWeights says why). Inkling-2-Mini's gates are such rows whatever
// their checkpoint holds: its loaders keep F32 and BF16 tensors as stored, an
// F32 one of BF16's values as BF16 (the same values at half the bytes,
// gguf::PlanOptions::exactlyBfloat16), and decode a quantized or F16 one, as
// some GGUFs keep the gates, to F32 (FloatTensor sections,
// model/GgufImage.hpp), and its target checks a layer's at load. BF16 gates of
// four gated rows a core or more run on the neural accelerators where the GPU
// has them (MatmulLanes::Quads; MessageGateCalibration::matrixFromRows), all
// others on the simdgroup matrix kernels, which give BF16 rows the outputs of
// the same values in F32. The gates' reference path, a gate's normalization,
// its projections through the float tile and its norm, which rounds at the same
// points as these kernels and adds its sums in other orders, runs in the tests
// (dev/tests/engine/message_gate_reference.h).

#include "metal/CommandGraph.hpp"
#include "metal/abi/MessageGate.h"
#include "ops/KernelCalibration.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/Weights.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// A gate's projections: down [rank][2 hidden], forget and gain
// [hidden][rank], float segments.
struct MessageGateWeights final {
  QuantizedSegment down;
  QuantizedSegment forget;
  QuantizedSegment gain;
};

// One gate of a call: its projections, the norm after it (F32), the mixed
// input (a query of the mix's) and the message it reads, and its output, bf16
// [rows][hidden].
struct MessageGateInput final {
  MessageGateWeights weights;
  NormWeights norm;
  uint32_t input = 0;
  uint32_t message = 0;
  metal::MetalBuffer output;
};

// How a call runs (metal/abi/MessageGate.h): on the accelerators' kernels
// (`matrix`) or the simdgroup matrix ones; its down projection in tiles of 16
// rows whose inputs `splits` workers share, at least a part each; and the rest
// in tiles of 16 rows a threadgroup or, of the simdgroup matrix kernels, of 8
// whose columns `slices` threadgroups share (MessageGate::kSlicedTileRows),
// fewer where a row is too short to share evenly. A row's bits are the same
// whatever its tiles and slices, and differ between the two sets of kernels
// and, now and then, between splits, which add the parts' sums in other
// groups.
struct MessageGatePlan final {
  bool matrix = false;
  uint32_t splits = 1;
  uint32_t slices = 1;
  [[nodiscard]] bool operator==(const MessageGatePlan &) const = default;
};

// What a call's gates read and leave: x, fp32 rows of `inputs` mixed inputs
// of hidden values each (a mix's output); the pass before's two states, bf16
// planes of hidden rows planeRows rows apart; the rows' scalars
// (MessageGateRow), which the mixes of x and of the messages left; and the
// scratch of scratchBytes: the down projection's splits' sums, the slices'
// gated values and squares, and their counters, zero before and after.
struct MessageGateScratchBytes final {
  uint64_t sums = 0;
  uint64_t gated = 0;
  uint64_t squares = 0;
  uint64_t counters = 0;
};
struct MessageGateBuffers final {
  metal::MetalBuffer x;
  uint32_t inputs = 1;
  metal::MetalBuffer states;
  uint32_t planeRows = 0;
  metal::MetalBuffer rows;
  metal::MetalBuffer sums;
  metal::MetalBuffer gated;
  metal::MetalBuffer squares;
  metal::MetalBuffer counters;
};

struct MessageGate final {
  // The most gates a call takes: a layer's q, k and v inputs'.
  static constexpr uint32_t kMaximumGates = MESSAGE_GATE_MAXIMUM_GATES;
  // The rows of a tile.
  static constexpr uint32_t kTileRows = 16;
  // The rows of a tile whose columns slices share, and the most rows of a
  // call that runs such tiles, or whose down projection takes more than
  // kWideSplits splits, which bounds their scratch.
  static constexpr uint32_t kSlicedTileRows = 8;
  static constexpr uint32_t kSlicedRows = 512;
  static constexpr uint32_t kWideSplits = 8;
  // The plan of a call of `gates` gates of `rows` rows of weights of format
  // `formatId` on a GPU of `calibration`.
  [[nodiscard]] static MessageGatePlan plan(const KernelCalibration &calibration, uint32_t formatId, uint32_t gates,
                                            uint32_t rows) noexcept;
  // The scratch of any plan's calls of up to `gates` gates of up to `rows`
  // rows of `hidden` values.
  [[nodiscard]] static MessageGateScratchBytes scratchBytes(uint32_t gates, uint32_t hidden, uint32_t rows) noexcept;
  // The gated rows of `rows` rows of `hidden` values, each gate's through its
  // norm into its output. The projections reading the outputs prepare their
  // own tables, so the scratch describes nothing. Throws for a call the
  // kernels do not take.
  static PreparedInput add(metal::CommandGraph &graph, const MessageGateBuffers &buffers,
                           std::span<const MessageGateInput> gates, uint32_t hidden, uint32_t rows,
                           const MessageGatePlan &plan);
  // Throws, saying why, unless the kernels take a call of these gates'
  // weights of `hidden` values a row (a target checks its gates at load).
  static void requireWeights(std::span<const MessageGateWeights> gates, uint32_t hidden);
};

} // namespace splash::ops
