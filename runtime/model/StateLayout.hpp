#pragma once

#include "Checked.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/GDN.h"
#include "ops/GDN.hpp"
#include "ops/StateCodec.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace splash::model {

// A state cell keeps the inputs of all taps but the current token's.
inline constexpr uint32_t kGdnConvolutionTaps = SPLASH_GDN_CONVOLUTION_TAPS;

// A target's recurrent state geometry; without GDN layers a cell holds only the auxiliary state, if any.
struct GdnStateLayout final {
  static constexpr uint32_t bfloat16Bytes = 2;

  uint32_t layers = 0;
  uint32_t convolutionHistory = 0;
  uint32_t convolutionChannels = 0;
  uint32_t recurrentGroups = 0;
  uint32_t recurrentRows = 0;
  uint32_t recurrentColumns = 0;
  ops::GdnStateFormat format = ops::GdnStateFormat::Float32;
  // State a family keeps beside its GDN layers', after them in the cell.
  uint64_t auxiliaryBytes = 0;
  // Whether a cached state holds the recurrent layers as int8 codes (ops::StateCodec) rather than in `format`.
  bool cachedCodes = true;

  // Every GDN dimension is set with GDN layers and zero without.
  [[nodiscard]] constexpr bool valid() const noexcept {
    const std::array dimensions{convolutionHistory, convolutionChannels,
                                recurrentGroups, recurrentRows,
                                recurrentColumns};
    const auto set = [&](uint32_t dimension) { return !dimension == !layers; };
    return std::ranges::all_of(dimensions, set) && ops::validFormat(format) &&
           recurrentColumns % SPLASH_STATE_CODEC_BLOCK == 0;
  }
  [[nodiscard]] constexpr uint64_t convolutionLayerBytes() const noexcept {
    return alignUp(uint64_t{convolutionHistory} * convolutionChannels *
                   bfloat16Bytes);
  }
  [[nodiscard]] constexpr uint64_t convolutionBytes() const noexcept {
    return uint64_t{layers} * convolutionLayerBytes();
  }
  [[nodiscard]] constexpr uint64_t recurrentLayerBytes() const noexcept {
    return alignUp(uint64_t{recurrentGroups} * recurrentRows *
                   recurrentColumns * ops::elementBytes(format));
  }
  [[nodiscard]] constexpr uint64_t recurrentBytes() const noexcept {
    return uint64_t{layers} * recurrentLayerBytes();
  }
  // A prefill group's scratch cell: a cell without recurrent states.
  [[nodiscard]] constexpr uint64_t groupCellBytes() const noexcept {
    return convolutionBytes() + alignUp(auxiliaryBytes);
  }
  [[nodiscard]] constexpr uint64_t cellBytes() const noexcept { return groupCellBytes() + recurrentBytes(); }
  // k + v, where the convolution's channels are q + k + v and q is as wide as k (requireQwenLayout).
  [[nodiscard]] constexpr uint32_t tapeKvWidth() const noexcept {
    return (convolutionChannels + recurrentGroups * recurrentRows) / 2;
  }
  [[nodiscard]] constexpr uint64_t tapeLayerBytes() const noexcept {
    return gdn_tape_layer_bytes(convolutionChannels, tapeKvWidth(), recurrentGroups);
  }
  [[nodiscard]] constexpr uint64_t tapeBytes() const noexcept { return alignUp(uint64_t{layers} * tapeLayerBytes()); }
  // A lane's cell: the state, then the decode tape of the step that writes it, which the next step folds from.
  [[nodiscard]] constexpr uint64_t runningCellBytes() const noexcept { return cellBytes() + tapeBytes(); }
  [[nodiscard]] constexpr uint64_t cachedRecurrentLayerBytes() const noexcept {
    return cachedCodes ? alignUp(state_codec_layer_bytes(recurrentGroups * recurrentRows, recurrentColumns))
                       : recurrentLayerBytes();
  }
  [[nodiscard]] constexpr uint64_t cachedRecurrentBytes() const noexcept {
    return uint64_t{layers} * cachedRecurrentLayerBytes();
  }
  [[nodiscard]] constexpr uint64_t cachedCellBytes() const noexcept {
    return groupCellBytes() + cachedRecurrentBytes();
  }
  [[nodiscard]] constexpr ops::StateCodecShape codecShape() const noexcept {
    return {layers,
            recurrentGroups * recurrentRows,
            recurrentColumns,
            recurrentLayerBytes(),
            cachedRecurrentLayerBytes(),
            format};
  }
  // A cell holds every layer's convolution state, then every layer's recurrent state, then the auxiliary state.
  [[nodiscard]] constexpr ops::GdnStateStrides strides() const noexcept {
    return {convolutionLayerBytes(), recurrentLayerBytes(), convolutionBytes(),
            format};
  }

  bool operator==(const GdnStateLayout &) const = default;
};

// Per draft layer and KV head a ring of keys and one of values, SPLASH_DRAFT_SLIDING_WINDOW slots each, and the window
// of context rows they are computed from, in 4-bit codes (metal/abi/DraftAttention.h).
struct DraftStateLayout final {
  uint32_t layers = 0;
  uint32_t kvHeads = 0;
  uint32_t headDimension = 0;
  uint32_t contextWidth = 0;
  // DSpine2 borrows target KV/GDN. Its committed host taps are FP32:
  // final + five auxiliary rows + two three-row mixer boundaries.
  uint32_t spineTapRows = 0;

  [[nodiscard]] constexpr bool valid() const noexcept {
    if (spineTapRows) return spineTapRows==12 && contextWidth==2048 && !layers && !kvHeads && !headDimension;
    return layers && kvHeads && headDimension && contextWidth &&
           contextWidth % SPLASH_DRAFT_CONTEXT_GROUP == 0;
  }
  [[nodiscard]] constexpr uint64_t tensorBytes() const noexcept {
    return uint64_t{kvHeads} * SPLASH_DRAFT_SLIDING_WINDOW * headDimension * GdnStateLayout::bfloat16Bytes;
  }
  [[nodiscard]] constexpr uint64_t ringBytes() const noexcept {
    return uint64_t{layers} * 2 * tensorBytes();
  }
  [[nodiscard]] constexpr uint64_t windowBytes() const noexcept {
    if (spineTapRows) return uint64_t{spineTapRows}*contextWidth*sizeof(float);
    return draft_context_window_bytes(contextWidth);
  }

  bool operator==(const DraftStateLayout &) const = default;
};

// A lane holds two GDN cells, its draft rings and their context window; a cached state one cell and the window,
// from which a restore computes the rings again.
struct CompositeStateLayout final {
  static constexpr uint32_t kLaneGdnCells = 2;

  GdnStateLayout target;
  DraftStateLayout draft;

  [[nodiscard]] constexpr bool valid() const noexcept {
    return target.valid() && draft.valid();
  }
  [[nodiscard]] constexpr uint64_t laneBytes() const noexcept {
    return kLaneGdnCells * target.runningCellBytes() + draft.ringBytes() +
           draft.windowBytes();
  }
  [[nodiscard]] constexpr uint64_t cachedBytes() const noexcept {
    return target.cachedCellBytes() + draft.windowBytes();
  }

  bool operator==(const CompositeStateLayout &) const = default;
};

} // namespace splash::model
