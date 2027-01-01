#pragma once

// Manifold-constrained hyper-connections
// (kernels/shared/manifold_hyper_connection.metal), DeepSeek-V4.1's residual:
// MHC_STREAMS parallel fp32 streams per row. Each sublayer's mix weighs all
// of them (addMix); a sublayer's input is the streams summed by a mix's pre
// weights and normalized (addPreNorm), and its output enters each stream by
// the mix's post weights while the comb matrix mixes the streams
// (addPost). The streams start as copies of the token's embedding
// (HyperConnection::addInit), and the model's head reads them as a
// sublayer does (addPreNorm with the output norm).

#include "metal/CommandGraph.hpp"
#include "metal/abi/ManifoldAhead.h"
#include "metal/abi/ManifoldHyperConnection.h"
#include "metal/abi/ManifoldStreamInput.h"

#include <cstdint>

namespace splash::ops {

struct MoeCombine;
class FixedShapes;

// MHC_STREAMS streams of `hidden` values per row, the Sinkhorn iterations of
// a mix's comb matrix, and the epsilons of its weights and of the RMS norms.
struct ManifoldHyperShape final {
  uint32_t hidden = 0;
  uint32_t iterations = 0;
  float hcEpsilon = 0.0f;
  float normEpsilon = 0.0f;
  [[nodiscard]] constexpr uint32_t width() const noexcept { return hidden * MHC_STREAMS; }
};

struct ManifoldHyperConnection final {
  // streams = fp32 [rows][MHC_STREAMS][hidden], each stream of a row a copy
  // of its embedding (bf16 [rows][hidden]).
  static void addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer streams,
                      ManifoldHyperShape shape, uint32_t rows);
  // mixes = rows of MHC_MIXES fp32 weights (metal/abi/ManifoldHyperConnection.h)
  // of `streams`, fp32 [rows][MHC_STREAMS][hidden], from the mix's
  // projection fn, fp32 [MHC_MIXES][MHC_STREAMS * hidden], its scale (3
  // values: pre, post, comb) and base (MHC_MIXES values). `chunks` holds
  // the partial sums between its passes (mixScratchBytes).
  static void addMix(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer fn,
                     metal::MetalBuffer scale, metal::MetalBuffer base, metal::MetalBuffer chunks,
                     metal::MetalBuffer mixes, ManifoldHyperShape shape, uint32_t rows);
  // The bytes of the partial sums a mix of `rows` rows takes.
  [[nodiscard]] static uint64_t mixScratchBytes(ManifoldHyperShape shape, uint32_t rows) noexcept;
  // output = bf16 [rows][hidden]: the streams summed by the pre weights of
  // `mixes`, RMS normalized and scaled by `norm` (fp32 [hidden]).
  static void addPreNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer mixes,
                         metal::MetalBuffer norm, metal::MetalBuffer output, ManifoldHyperShape shape,
                         uint32_t rows);
  // Whether the kernels that load ahead of their sums
  // (kernels/decode/manifold_ahead.metal) take streams of this shape.
  [[nodiscard]] static constexpr bool loadsAhead(ManifoldHyperShape shape) noexcept {
    return shape.hidden == MHC_AHEAD_HIDDEN;
  }
  // addMix and addPreNorm by those kernels, the same bits (a decode step's).
  static void addMixAndPreNormAhead(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer fn,
                                    metal::MetalBuffer scale, metal::MetalBuffer base, metal::MetalBuffer chunks,
                                    metal::MetalBuffer mixes, metal::MetalBuffer previous, metal::MetalBuffer norm,
                                    metal::MetalBuffer output, ManifoldHyperShape shape, uint32_t rows);
  static void addPreNormAhead(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer mixes,
                              metal::MetalBuffer norm, metal::MetalBuffer output, ManifoldHyperShape shape,
                              uint32_t rows);
  // The last dispatch of addMixAndPreNormAhead alone, where `chunks` already
  // holds the mix's partial sums of `streams`; then that of addMix, for a step
  // that runs it beside other work.
  static void addFinishAndPreNormAhead(metal::CommandGraph &graph, metal::MetalBuffer chunks,
                                       metal::MetalBuffer scale, metal::MetalBuffer base, metal::MetalBuffer mixes,
                                       metal::MetalBuffer streams, metal::MetalBuffer previous,
                                       metal::MetalBuffer norm, metal::MetalBuffer output, ManifoldHyperShape shape,
                                       uint32_t rows);
  // out = bf16 [rows][stride]: each row's streams averaged into its columns
  // from `offset` on, `hidden` of them: a DSpark draft's view of the
  // target's hidden rows at a layer's input (model/DSpark.hpp).
  static void addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer out,
                            uint32_t stride, uint32_t offset, ManifoldHyperShape shape, uint32_t rows);
  // The streams, in place, after a sublayer whose output `branch` (bf16
  // [rows][hidden]) they take by the post weights and comb matrix of
  // `mixes`.
  static void addPost(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                      metal::MetalBuffer mixes, ManifoldHyperShape shape, uint32_t rows);

  // A decode step's passes between two sublayers in one dispatch each (kernels/decode/manifold_hyper_streams.metal),
  // the bits of the passes they stand for: a sublayer's output into the streams, which come to lie in `next`, disjoint
  // from `streams`, and with them the next mix's partial sums in `chunks`, from its projection fn, for
  // addFinishAndPreNormAhead. They take the steps that fusesPasses() names.
  [[nodiscard]] static bool fusesPasses(ManifoldHyperShape shape, uint32_t rows, uint32_t routesPerRow) noexcept;
  // addInit into `next`, then the partial sums.
  static void addInitAndMix(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer fn,
                            metal::MetalBuffer next, metal::MetalBuffer chunks, ManifoldHyperShape shape,
                            uint32_t rows);
  // MoE::addCombine of the first `rows` rows of `combine`, whose output only the streams take, and addPost.
  static void addCombineAndPost(metal::CommandGraph &graph, metal::MetalBuffer streams, const MoeCombine &combine,
                                metal::MetalBuffer mixes, metal::MetalBuffer next, ManifoldHyperShape shape,
                                uint32_t rows);

  // The same two passes with addFinishAndPreNormAhead of what they leave, all
  // in one dispatch (kernels/decode/manifold_stream_input.metal,
  // with the same bits: the next sublayer's mix, by
  // its scale and base, into `mixes`, disjoint from the pass's own, and its
  // input, the new streams by the pass's own pre weights and its norm, into
  // `output`. `inputs` holds each row's input before the norm
  // (inputScratchBytes) and `counts` the dispatch's arrival counts
  // (kInputCountBytes), which are zero before and after it: the owner fills
  // them with zeros once. They take the steps that fusesPasses() names. With
  // `fixed`, one row runs by the kernels that have it in their code
  // (kernels/decode/manifold_stream_input_fixed.metal).
  struct NextSublayer final {
    metal::MetalBuffer scale, base, mixes, norm, output, inputs, counts;
  };
  static constexpr uint64_t kInputCountBytes = uint64_t{MHC_INPUT_COUNTS} * MHC_INPUT_COUNT_WORDS * sizeof(uint32_t);
  [[nodiscard]] static constexpr uint64_t inputScratchBytes(uint32_t rows) noexcept {
    return uint64_t{rows < MHC_INPUT_ROWS ? rows : MHC_INPUT_ROWS} * MHC_INPUT_ROW_VALUES * sizeof(float);
  }
  static void addPostMixAndInput(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                                 metal::MetalBuffer mixes, metal::MetalBuffer fn, metal::MetalBuffer next,
                                 metal::MetalBuffer chunks, const NextSublayer &after, ManifoldHyperShape shape,
                                 uint32_t rows, FixedShapes *fixed = nullptr);
  static void addCombinePostMixAndInput(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                        const MoeCombine &combine, metal::MetalBuffer mixes, metal::MetalBuffer fn,
                                        metal::MetalBuffer next, metal::MetalBuffer chunks, const NextSublayer &after,
                                        ManifoldHyperShape shape, uint32_t rows, FixedShapes *fixed = nullptr);
};

} // namespace splash::ops
