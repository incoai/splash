#pragma once

// The Qwen4 architecture's target: every block reads a mix of the residual streams and adds its output to each of
// them, and full attention sees only the blocks that its indexer selects.

#include "model/Qwen4Steps.hpp"
#include "model/QwenTarget.hpp"
#include "ops/HyperConnection.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace splash::model {

struct Qwen4ExpWeights;
struct Qwen4ExpLayerWeights;
struct Qwen4HyperWeights;
struct Qwen4IndexerWeights;

class Qwen4ExpTarget final : public QwenTarget {
public:
  Qwen4ExpTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                 const ops::ExecutionPlans &operators, uint32_t prefillChunks);

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] std::vector<metal::MetalBuffer> scratchBuffers() const override;
  void writeScratchConstants() override;
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  void addInsideCapture(metal::CommandGraph &graph, metal::MetalBuffer auxiliaryIn,
                        metal::MetalBuffer captured) const override;
  void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                         std::span<const uint32_t> path) override;
  void startVerifyReads() override;
  [[nodiscard]] PromptReads *promptReads() noexcept override;
  // The hidden rows are the final mix, which the head reads without a norm.
  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch, const ops::HeadRanks &ranks = {},
                    std::span<const ops::LinearLoraRows> owners = {}, metal::MetalBuffer loraInput = {}) const override;
  // The GPU hashes the verify rows' n-grams, and a host step then stages the rows of a streamed table.
  void addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const override;
  // Also writes the blocks that the accepted path completes into the lane's index.
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;
  // Runs the commit's dispatches over the path's first rows alone; writes no index, which is the commit's work.
  [[nodiscard]] bool foldsState() const noexcept override { return true; }
  void addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                    const ops::StepRows &step) const override;

  // Each row's heads in order.
  [[nodiscard]] std::vector<uint32_t> verifyTableRows(const ops::LaneRows &rows) const override;

private:
  // Runs these layer functions from its shared loop.
  friend class QwenTarget;

  // The PLE rows of steps that one host step stages, and those it reads ahead then.
  struct PleStage final {
    std::vector<std::pair<Qwen4Scratch, uint32_t>> steps{};
    std::vector<uint32_t> ahead{};
    // Before its step's own gather, which reads them, else after it, beside its step's work.
    bool own = false;
  };
  // What a step of this architecture needs beside the shared state.
  struct PrefillStep : QwenTarget::PrefillStep {
    Qwen4Scratch scratch{};
    std::vector<Qwen4Blocks> blocks{};
    Qwen4LaneBlocks laneBlocks{};
    ops::LaneTable indexTables{};
    std::span<const uint32_t> indexOffsets{};
    uint32_t rangeFirst = 0;
    uint32_t rangeEnd = 0;
    PleStage stage{};
  };
  // A command's first chunk as the lead's rows and those behind it, over its own scratch; null without a lead.
  struct LeadParts;
  [[nodiscard]] std::unique_ptr<LeadParts> leadParts(const PrefillStep &step, const kv::PageStorage &kv,
                                                     QwenPrefillLayers layers) const;
  // The final mix goes to hidden[1], or to a decode step's final hidden rows.
  void addPrefillBegin(PrefillStep &step) const;
  void addPrefillLayer(PrefillStep &step, uint32_t index) const;
  // The PLE history after capture.row rows of a sequence that starts at `rowBegin` of the scratch.
  void addCaptureHistory(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t rowBegin,
                         metal::MetalBuffer auxiliaryIn, const QwenTargetStateCapture &capture) const;
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t index) const;
  void addPrefillExperts(PrefillStep &step, uint32_t index) const;
  void addPrefillLayerEnd(PrefillStep &step, uint32_t index) const;
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const;

  // Mixes the streams and `branches` into `output`, laid out as `next`; `weights` takes the next injection weights.
  ops::PreparedInput addMix(PrefillStep &step, const Qwen4HyperWeights &hyper, metal::MetalBuffer output,
                            const ops::HyperBranches &branches, metal::MetalBuffer weights,
                            ops::LinearInput next = ops::LinearInput::Plain) const;
  // Whether the FFN output can wait for the next mix to add it to the streams: not if something reads them first, nor
  // in a group of several chunks, whose shared branch the next chunk overwrites.
  [[nodiscard]] bool defersCombine(const PrefillStep &step, uint32_t index) const;
  // Whether the mixer's output waits with it, which saves a store of streams that outgrow the caches.
  [[nodiscard]] bool defersMixer(const PrefillStep &step, uint32_t index) const;
  // The outputs of the layer before `index` that the streams still lack.
  [[nodiscard]] ops::HyperBranches pendingBranches(const PrefillStep &step, uint32_t index) const;
  // The block lists that the next attention layer attends through; empty where the rows keep every block. A prefill
  // also writes the index; a verify leaves its block keys for the commit.
  [[nodiscard]] std::vector<ops::AttentionBlocks> addPrefillQsa(PrefillStep &step,
                                                                const Qwen4IndexerWeights &indexer) const;
  [[nodiscard]] std::vector<ops::AttentionBlocks> addDecodeQsa(PrefillStep &step,
                                                               const Qwen4IndexerWeights &indexer) const;
  // From the table, or from the staged rows where it streams.
  void addPleGather(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t count) const;
  // A looped layout's adapter steps before application `index`: the first application keeps the streams as the anchor;
  // later passes run the entry at their first layer and a mixer at each mixer layer.
  void addLoop(PrefillStep &step, uint32_t index) const;
  // Whether addLoop adds steps there, which read and write the streams.
  [[nodiscard]] bool loops(uint32_t index) const;
  // Writes `delta` (fp32 [streams][hidden]) from bf16 `input`, through the step's mix rows.
  void addLoopProjection(PrefillStep &step, metal::MetalBuffer input, const ops::Projection &down,
                         const ops::Projection &up) const;

  const Qwen4ExpWeights &weights_;
  // The weight layer of each layer application; a loop applies layers more than once.
  std::vector<const Qwen4ExpLayerWeights *> applications_;
  Qwen4Steps steps_;
};

} // namespace splash::model
