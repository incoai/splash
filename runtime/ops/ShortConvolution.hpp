#pragma once

// The short convolution (metal/abi/ShortConvolution.h): causal, depthwise, in fp32, along a prompt chunk's rows or a
// decode step's tree. Every shape, stride and column is a multiple of four channels.

#include "metal/CommandGraph.hpp"
#include "metal/abi/ShortConvolution.h"
#include "ops/LaneRows.hpp"
#include "ops/LaneTable.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// dynamicHeads: each row adds its own taps, shared by the channels / dynamicHeads channels of a head.
struct ShortConvShape final {
  uint32_t channels = 0;
  uint32_t dynamicHeads = 0;
  [[nodiscard]] constexpr bool dynamic() const noexcept { return dynamicHeads != 0; }
};

// Plain: bf16(y). Sum: fp32, onto a bf16 residual or none. RoundedSum: bf16, onto an fp32 residual.
enum class ShortConvOutput : uint8_t { Plain, Sum, RoundedSum };

// Row-major; a stride of 0 means the channels. Static taps are F32 in a conv1d weight's order (the last weighs the row
// itself); dynamic taps are bf16 by lag (tap k reads k rows back).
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

// A convolution's columns of a lane's state matrix (SHORT_CONVOLUTION_STATE_ROWS bf16 rows, oldest first), which a
// target's convolutions share; a decode step's tape has the same columns.
struct ShortConvState final {
  uint32_t column = 0;
  uint32_t stride = 0;
};

// The state after the first `row` rows of a prompt sequence, captured into `state`.
struct ShortConvCapture final {
  uint32_t sequence = 0;
  uint32_t row = 0;
  metal::MetalBuffer state;
};

// A verify step's convolution that a block residual mix (Sum) or a MoE combine (RoundedSum) runs in its own dispatch.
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
  [[nodiscard]] static constexpr uint64_t stateBytes(uint32_t columns) noexcept {
    return uint64_t{SHORT_CONVOLUTION_STATE_ROWS} * columns * sizeof(uint16_t);
  }
  // `matrices` holds each sequence's state before its rows and, for a prompt, after them. With `tree` and `tape` the
  // taps follow each row's path and addCommit writes the states.
  static void addConvolution(metal::CommandGraph &graph, const ShortConvBuffers &buffers, ShortConvShape shape,
                             ShortConvOutput output, const LaneTable &matrices, ShortConvState state,
                             metal::MetalBuffer layout, const LayoutRows &rows,
                             std::span<const ShortConvCapture> captures = {}, metal::MetalBuffer tree = {},
                             metal::MetalBuffer tape = {});
  // Two Plain convolutions of one shape in one dispatch. Throws where their state columns or their outputs overlap.
  static void addConvolutionPair(metal::CommandGraph &graph, std::span<const ShortConvBuffers, 2> buffers,
                                 ShortConvShape shape, std::span<const ShortConvState, 2> states,
                                 const LaneTable &matrices, metal::MetalBuffer layout, const LayoutRows &rows,
                                 std::span<const ShortConvCapture> captures = {}, metal::MetalBuffer tree = {},
                                 metal::MetalBuffer tape = {});
  // For ShortConvVerify. With RoundedSum the kernel computes the input rows itself, so buffers.input is not checked.
  [[nodiscard]] static ShortConvolutionParams verifyParams(const ShortConvBuffers &buffers, ShortConvShape shape,
                                                           const LaneTable &matrices, ShortConvState state,
                                                           metal::MetalBuffer layout, const LayoutRows &rows,
                                                           metal::MetalBuffer tree, metal::MetalBuffer tape,
                                                           ShortConvOutput output = ShortConvOutput::RoundedSum);
  // The state after each lane's accepted path (`paths`, a row mask a lane), from the tape.
  static void addCommit(metal::CommandGraph &graph, metal::MetalBuffer tape,
                        std::span<const metal::MetalBuffer> stateIn, std::span<const metal::MetalBuffer> stateOut,
                        metal::MetalBuffer paths, uint32_t columns, metal::MetalBuffer layout,
                        const LayoutRows &rows);
  // The state after the first `pathRows` rows of one lane's path; a path of fewer rows leaves `fold` as it was.
  static void addFold(metal::CommandGraph &graph, metal::MetalBuffer tape, metal::MetalBuffer stateIn,
                      metal::MetalBuffer fold, metal::MetalBuffer path, uint32_t columns, metal::MetalBuffer layout,
                      uint32_t stepRows, uint32_t pathRows);
};

} // namespace splash::ops
