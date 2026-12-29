#pragma once

// A linear attention whose state takes several updates a token: S = d S, then S += b_j (v_j - S k_j) k_j' for each
// update j, and the token reads S q after the last. To the block solve an update is a GDN step of decay 1.

#include "metal/CommandGraph.hpp"
#include "metal/abi/DeltaProduct.h"
#include "ops/GDN.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/LaneTable.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/RecurrentWorkspace.hpp"

#include <algorithm>
#include <cstdint>
#include <span>

namespace splash::ops {

struct DeltaProductShape final {
  // Function constants of the kernels; a packed row is whole 64-column tiles.
  uint32_t heads = 0;
  uint32_t packedWidth = 0;
  // Convolved: q [heads][128], then k [heads][updates][128], then v [heads][updates][64].
  [[nodiscard]] constexpr uint32_t channels() const noexcept {
    return delta_product_channels(heads);
  }
  [[nodiscard]] constexpr uint32_t outputWidth() const noexcept { return heads * DELTA_PRODUCT_VALUE; }
  // Then z [heads][64], beta [heads][updates] and alpha [heads].
  [[nodiscard]] constexpr uint32_t packedValues() const noexcept {
    return channels() + outputWidth() + heads * (DELTA_PRODUCT_UPDATES + 1);
  }
  [[nodiscard]] constexpr bool valid() const noexcept {
    return heads && packedWidth >= packedValues() && packedWidth % 64 == 0;
  }
  bool operator==(const DeltaProductShape &) const = default;
};

struct DeltaProductWeights final {
  metal::MetalBuffer convolution;  // bf16 [channels][4]
  metal::MetalBuffer decay;        // F32 [heads], -exp(A_log)
  metal::MetalBuffer timeBias;     // F32 [heads]
  NormWeights norm;                // F32 [heads * 64], epsilon 1e-5, over each head's 64 after the gate
};

struct DeltaProductPrefillBuffers final {
  metal::MetalBuffer packed;                         // bf16 [tokens][packedWidth]
  metal::MetalBuffer convolutionIn, convolutionOut;  // bf16 [3][channels]
  metal::MetalBuffer keyBlocks, outputs;             // workspace()'s
  metal::MetalBuffer recurrentIn, recurrentOut;      // [heads][64][128] in the state's format
  metal::MetalBuffer hidden;                         // bf16 [tokens - firstRead][heads * 64]
  uint32_t firstRead = 0;                            // the rows before it only advance the state
};

struct DeltaProductDecodeBuffers final {
  metal::MetalBuffer packed;
  // As GdnDecodeBuffers: the cell read, the cell written, then the tapes of the two.
  LaneTable states;
  std::span<const uint32_t> pendingPaths;
  metal::MetalBuffer laneRows;
  metal::MetalBuffer tree;
  uint32_t rows = 0;
  uint32_t laneCap = 0;
  metal::MetalBuffer hidden;
  LinearScratch linearScratch{};
};

struct DeltaProduct final {
  // The blocks, each with its solution, are those of two runs, which a command's sequences use in turn.
  [[nodiscard]] static constexpr RecurrentWorkspace workspace(DeltaProductShape shape, uint64_t rows) noexcept {
    const uint64_t tokens = std::min(rows, uint64_t{2 * DELTA_PRODUCT_RUN_TOKENS});
    const uint64_t blocks = (tokens + DELTA_PRODUCT_BLOCK_TOKENS - 1) / DELTA_PRODUCT_BLOCK_TOKENS * shape.heads;
    const uint64_t output = rows * shape.outputWidth() * 2;
    return {.packed = rows * shape.packedWidth * 2,
            .keyBlocks = blocks * DELTA_PRODUCT_BLOCK_BYTES,
            .outputs = output,
            .hidden = output};
  }
  [[nodiscard]] static constexpr uint64_t tapeLayerBytes(DeltaProductShape shape) noexcept {
    return delta_product_tape_layer_bytes(shape.heads);
  }
  // Captures as GDN::addPrefill's; a bf16 state rounds at the end of each run too.
  static void addPrefill(metal::CommandGraph &graph, const metal::MetalBackend &backend,
                         const DeltaProductPrefillBuffers &buffers, const DeltaProductWeights &weights,
                         DeltaProductShape shape, uint32_t tokens, GdnStateFormat state,
                         std::span<const GdnPrefillCapture> captures, bool codes, MatmulLanes lanes);
  static PreparedInput addDecode(metal::CommandGraph &graph, const DeltaProductDecodeBuffers &buffers,
                                 const DeltaProductWeights &weights, DeltaProductShape shape, uint32_t layer,
                                 GdnStateStrides state, LinearInput input);
  static void addFold(metal::CommandGraph &graph, const GdnFoldBuffers &buffers, DeltaProductShape shape,
                      uint32_t layers, uint32_t rows, GdnStateStrides state, uint64_t codesLayerBytes,
                      bool codes = true);
};

} // namespace splash::ops
