#pragma once

// The short convolution (kernels/shared/short_convolution.metal): a causal
// depthwise convolution of SHORT_CONVOLUTION_TAPS taps over a projection's
// output rows, in fp32, whose state is the input rows before a sequence's
// first (metal/abi/ShortConvolution.h). It runs over a command's sequences
// as the n-gram embedding's convolution does (ops/NgramEmbedding.hpp): a
// prompt chunk's rows in order, writing each sequence's state after them, or
// a decode step's rows along their paths of each lane's tree, whose commit
// writes the state after the path the lane accepts. A verify step's
// convolution of a MoE block's combined rows runs in the combine's dispatch
// (MoE::addCombineConvolution, of verifyParams' parameters), one whose
// output a block residual mix reads in the mix's (BlockResidualStates::
// convolution), and two convolutions of one shape in one dispatch
// (addConvolutionPair). A thread takes four channels: every shape, stride and
// column is of whole runs of them.

#include "metal/CommandGraph.hpp"
#include "metal/abi/ShortConvolution.h"
#include "ops/LaneRows.hpp"
#include "ops/LaneTable.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// A convolution of `channels` channels, its taps static, or with
// dynamicHeads heads the static taps plus each row's own taps of each head
// (channels / dynamicHeads channels each), which a projection of the row
// writes.
struct ShortConvShape final {
  uint32_t channels = 0;
  uint32_t dynamicHeads = 0;
  [[nodiscard]] constexpr bool dynamic() const noexcept { return dynamicHeads != 0; }
};

// What a convolution writes of bf16(y): bf16 rows of it (Plain); fp32 rows
// of a bf16 residual plus it, or of it alone without a residual (Sum: the
// residual inside a layer); bf16 rows of an fp32 residual plus it, rounded
// (RoundedSum: a layer's output, as the source rounds it). The kernels tell
// them apart by their names (Sum is short_convolution_sum's) and by
// ShortConvolutionParams::residual.
enum class ShortConvOutput : uint8_t { Plain, Sum, RoundedSum };

// A convolution's rows: its input, bf16 rows of inputStride values (0: the
// channels) as a projection writes them, the convolution's channels from
// column inputColumn of each (a projection's of several tensors side by side
// holds several convolutions' inputs); its static taps, F32 [channels][SHORT_CONVOLUTION_TAPS] as a
// GGUF stores them, a conv1d weight's order (column TAPS - 1 - k weighs the
// input k rows back, the last the row itself); a dynamic convolution's
// per-row taps by lag (tap k of a head the input k rows back), bf16
// rows of dynamicStride values (its projection's output, whole tiles wide)
// of which the first dynamicHeads x SHORT_CONVOLUTION_TAPS are used; a sum's
// residual [rows][channels], bf16 for Sum (which may have none) or fp32 for
// RoundedSum; and its output [rows][channels], fp32 for Sum, else bf16.
struct ShortConvBuffers final {
  metal::MetalBuffer input;
  metal::MetalBuffer taps;
  metal::MetalBuffer dynamicTaps;
  uint32_t dynamicStride = 0;
  metal::MetalBuffer residual;
  metal::MetalBuffer output;
  uint32_t inputStride = 0;
  uint32_t inputColumn = 0;
};

// A convolution's place in a lane's state matrix, SHORT_CONVOLUTION_STATE_ROWS
// bf16 rows of `stride` columns, oldest row first: its `channels` columns from
// `column`. A target lays all its convolutions side by side in one matrix,
// so that every convolution of a command reaches the lanes' matrices through
// one table and one commit writes them all; a decode step's tape has the
// matrix's columns.
struct ShortConvState final {
  uint32_t column = 0;
  uint32_t stride = 0;
};

// A state captured inside a prompt sequence (a cached state's boundary):
// the state after the first `row` rows of sequence `sequence` of the
// command's layout, into `state`, a state matrix as the sequence's own.
struct ShortConvCapture final {
  uint32_t sequence = 0;
  uint32_t row = 0;
  metal::MetalBuffer state;
};

// A verify step's convolution of static taps along the lanes' trees
// (`layout`, `rows`, `tree`; lane l's state matrix before its rows entry l of
// `matrices`, laneTable), each row's input into the tape at the state's
// columns, which another operator's kernel runs in its own dispatch
// (ShortConvolution::verifyParams): a block residual mix's of its current
// rows, Sum (BlockResidualStates::convolution), or a MoE combine's of the
// rows it combines, RoundedSum onto buffers.residual into buffers.output
// (MoE::addCombineConvolution).
struct ShortConvVerify final {
  ShortConvBuffers buffers;
  ShortConvShape shape;
  LaneTable matrices;
  ShortConvState state;
  metal::MetalBuffer layout;
  LayoutRows rows;
  metal::MetalBuffer tree;
  metal::MetalBuffer tape;
};

struct ShortConvolution final {
  // The bytes of a state matrix of `columns` columns.
  [[nodiscard]] static constexpr uint64_t stateBytes(uint32_t columns) noexcept {
    return uint64_t{SHORT_CONVOLUTION_STATE_ROWS} * columns * sizeof(uint16_t);
  }
  // The convolution of a command's sequences' rows as its layout holds them
  // (`layout`, a SplashLaneRows a sequence, of `rows`), in one dispatch
  // whose grid spans the sequences' bound, through `matrices`, a table
  // (laneTable) of each sequence's state matrix before its rows and, for a
  // prompt's, after them (another buffer): sequence s's taps before its first
  // row read the first, and a prompt sequence's state after its rows goes to
  // the second, each capture's state to its own buffer
  // (SHORT_CONVOLUTION_CAPTURES of them in the convolution's dispatch, the
  // rest in dispatches of their own). One table serves every convolution of
  // a command. With `tree`, the rows' places (a SplashTreeRow a row) of
  // verify blocks of at most 32 rows, whose taps follow each row's path, and
  // `tape`, rows of the state's stride for the command's rows, into which
  // each row's input goes at the state's columns; the commit then writes the
  // lanes' states (addCommit). No step runs this tree form, a verify step's
  // convolutions running fused (verifyParams) or paired (addConvolutionPair):
  // it stays as convolution-mix-kernels' bit-for-bit oracle of those, the same
  // arithmetic in a dispatch of its own.
  static void addConvolution(metal::CommandGraph &graph, const ShortConvBuffers &buffers, ShortConvShape shape,
                             ShortConvOutput output, const LaneTable &matrices, ShortConvState state,
                             metal::MetalBuffer layout, const LayoutRows &rows,
                             std::span<const ShortConvCapture> captures = {}, metal::MetalBuffer tree = {},
                             metal::MetalBuffer tape = {});
  // Two convolutions of one shape, each addConvolution's of its own buffers
  // and state's columns (`states`, of one stride), Plain, in one dispatch
  // (short_convolution_pair), the bits of its own dispatch: a layer's keys and
  // values, a prompt chunk's or, with `tree` and `tape`, a decode step's.
  // Their inputs' rows are of one stride; their dynamic taps', where dynamic,
  // too. Their state's columns, and so their columns of the tape, lie apart,
  // and their outputs are not one view: a pair of overlapping columns, or of
  // one output, throws.
  static void addConvolutionPair(metal::CommandGraph &graph, std::span<const ShortConvBuffers, 2> buffers,
                                 ShortConvShape shape, std::span<const ShortConvState, 2> states,
                                 const LaneTable &matrices, metal::MetalBuffer layout, const LayoutRows &rows,
                                 std::span<const ShortConvCapture> captures = {}, metal::MetalBuffer tree = {},
                                 metal::MetalBuffer tape = {});
  // The parameters of a verify step's convolution (addConvolution's with
  // `tree` and `tape`) of static taps that another operator's kernel runs in
  // its own dispatch: RoundedSum on the rows that kernel computes
  // (MoE::addCombineConvolution), its buffers checked as addConvolution
  // checks them but buffers.input, which that kernel does not read, a view
  // of wider input rows (inputStride, inputColumn) throwing; or Sum of
  // buffers.input's rows, checked as addConvolution checks them (a block
  // residual mix's current rows, BlockResidualStates::convolution).
  [[nodiscard]] static ShortConvolutionParams verifyParams(const ShortConvBuffers &buffers, ShortConvShape shape,
                                                           const LaneTable &matrices, ShortConvState state,
                                                           metal::MetalBuffer layout, const LayoutRows &rows,
                                                           metal::MetalBuffer tree, metal::MetalBuffer tape,
                                                           ShortConvOutput output = ShortConvOutput::RoundedSum);
  // The state after each lane's accepted path (`paths`, a row mask the GPU
  // wrote a lane, metal/abi/VerifyTree.h) of its verify block's rows in the
  // tape the step's convolutions wrote, as the step's layout holds them
  // (`layout`, a SplashLaneRows a lane, of `rows`, at most 32 rows a lane),
  // of every column of the lanes' state matrices of `columns` columns, in one
  // dispatch: lane l's state before it stateIn[l], after it stateOut[l].
  static void addCommit(metal::CommandGraph &graph, metal::MetalBuffer tape,
                        std::span<const metal::MetalBuffer> stateIn, std::span<const metal::MetalBuffer> stateOut,
                        metal::MetalBuffer paths, uint32_t columns, metal::MetalBuffer layout,
                        const LayoutRows &rows);
  // A decode capture's fold of one lane (`path`, its accepted path, and
  // `layout`, its SplashLaneRows of the step's `stepRows` rows in the tape):
  // the state after the path's first `pathRows` rows, from `stateIn`, the
  // state before the step, into `fold`, bit for bit the state addCommit
  // writes where the lane retained exactly those rows, by the same kernel.
  // A path of fewer rows leaves the fold as it was.
  static void addFold(metal::CommandGraph &graph, metal::MetalBuffer tape, metal::MetalBuffer stateIn,
                      metal::MetalBuffer fold, metal::MetalBuffer path, uint32_t columns, metal::MetalBuffer layout,
                      uint32_t stepRows, uint32_t pathRows);
};

} // namespace splash::ops
