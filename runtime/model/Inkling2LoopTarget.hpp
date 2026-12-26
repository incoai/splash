#pragma once

// A step runs a weight layer per entry of its schedule. A lane's auxiliary state is its convolutions' state.

#include "model/Inkling2LoopSteps.hpp"
#include "model/QwenTarget.hpp"
#include "ops/Fv51.hpp"
#include "ops/RelativeAttention.hpp"
#include "ops/ShortConvolution.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

class Inkling2LoopTarget final : public QwenTarget {
public:
  Inkling2LoopTarget(const Inkling2LoopWeights &weights, const QwenTargetGeometry &geometry,
                     metal::MetalBackend &backend, const ops::ExecutionPlans &operators, uint32_t prefillChunks);

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] std::vector<metal::MetalBuffer> scratchBuffers() const override;
  void writeScratchConstants() override;
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  // The hidden rows already are the output norm of the final mix.
  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override;
  // The token table's rows into the residual stream.
  void addEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                    uint32_t rows) const override;
  // The token table's rows through its norm, in place.
  void addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                         uint32_t rows) const override;
  void addHead(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
               metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch, ops::PreparedInput prepared,
               const ops::HeadRanks &ranks = {}) const override;
  // Each lane's convolution state after its accepted path.
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;
  [[nodiscard]] bool foldsState() const noexcept override { return true; }
  // The state after the first `rows` rows of the accepted path, into the cached cell's auxiliary state.
  void addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                    const ops::StepRows &step) const override;
  void addKvPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                       const ops::LaneTable &pageTables, std::span<const uint32_t> committed, uint32_t laneRows,
                       const metal::MetalBuffer &paths) const override;

private:
  // QwenTarget::addPrefillLayers drives the members below; its "layer" is an application.
  friend class QwenTarget;

  struct PrefillStep : QwenTarget::PrefillStep {
    Inkling2LoopScratch scratch{};
    std::optional<ops::RelativeAttentionPlan> fullAttention{};
    std::optional<ops::RelativeAttentionPlan> slidingAttention{};
  };

  // Also runs the first application's input: the embedding through the table's norm.
  void addPrefillBegin(PrefillStep &step) const;
  void addPrefillLayer(PrefillStep &step, uint32_t application) const;
  // Every pass of a loop layer loads its block again.
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t application) const;
  // A decode step's MoE combine runs the FFN's convolution.
  void addPrefillExperts(PrefillStep &step, uint32_t application) const;
  void addPrefillLayerEnd(PrefillStep &step, uint32_t application) const;
  [[nodiscard]] ops::ShortConvBuffers ffnConvolution(const PrefillStep &step, uint32_t application) const;
  // The final mix and output norm; the draft captures its rows at id applications().
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const;

  [[nodiscard]] metal::MetalBuffer rows(const PrefillStep &step, Inkling2LoopRows where) const;
  // Before a pass restarts: moves the block states the pass before pushed into that pass's planes.
  void addRestart(const PrefillStep &step) const;
  void planRelativeAttention(PrefillStep &step) const;
  // Normalized q, k and v inputs; k and v are q's rows where the three are one row.
  [[nodiscard]] std::array<metal::MetalBuffer, 3> addMixerInputs(PrefillStep &step, uint32_t application,
                                                                metal::MetalBuffer input) const;
  void addAttention(PrefillStep &step, uint32_t application, const std::array<metal::MetalBuffer, 3> &inputs) const;
  // `message` 0 to 3 is q, k, v, FFN; reads the fp32 mix rows of query `input`.
  struct Gate final {
    uint32_t message = 0;
    uint32_t input = 0;
    ops::NormWeights norm;
    metal::MetalBuffer output;
  };
  void addGates(const PrefillStep &step, uint32_t application, uint32_t queries, std::span<const Gate> gates) const;
  [[nodiscard]] static std::vector<ops::ShortConvCapture> convolutionCaptures(const PrefillStep &step);
  [[nodiscard]] ops::ShortConvState convolutionState(uint32_t application, Inkling2LoopConvolution convolution) const;
  // What a decode step's mix or combine convolves in its own dispatch.
  [[nodiscard]] ops::ShortConvVerify stepConvolution(const PrefillStep &step, uint32_t application,
                                                     Inkling2LoopConvolution convolution,
                                                     const ops::ShortConvBuffers &buffers) const;
  // Prompt chunks only.
  void addPromptConvolution(const PrefillStep &step, uint32_t application, Inkling2LoopConvolution convolution,
                            const ops::ShortConvBuffers &buffers, ops::ShortConvOutput output) const;

  const Inkling2LoopWeights &weights_;
  Inkling2LoopSchedule schedule_;
  Inkling2LoopSteps steps_;
  // Key and value projections side by side, for decode steps where one row feeds both.
  std::vector<std::optional<ops::Projection>> keyValues_;
  // Scratch buffers for Fermion FV51 weights, allocated only when weights_.fv51 is set.
  ops::Fv51Scratch fv51Scratch_;
};

} // namespace splash::model
