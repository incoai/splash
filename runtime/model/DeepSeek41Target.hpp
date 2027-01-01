#pragma once

// DeepSeek-V4.1-Flash's target (model/DeepSeek41.hpp): its layers over the
// QwenTarget interface, with steps of its own, as its attention reads its
// window and compressed groups and not the pages' K/V of the shared blocks.
// Each sublayer reads the mix of the four fp32 residual streams and adds its
// output back to each (ops::ManifoldHyperConnection); the Engram layers gate
// their table rows into the streams first; the head reads the last mix
// through the final norm.
//
// A sequence's state (QwenHybridLayout::gdnStateLayout's auxiliary bytes)
// holds each layer's ring of its window's last latents and each paired KV
// source's open group; its pages (kvLayout) hold each KV source's compressed
// groups, a group's latent as the key of the place of the position that
// completes it and its index key in the place's value. A step's rows attend
// their window, of the ring before the step and the step's own latents, and
// the groups their indexer selects, through the sequence's page table
// (ops::LatentAttention, ops::LatentIndex). A prefill writes each
// sequence's state after its rows, and each state it captures, as it goes; a
// decode step leaves it to its commit, which writes the state after each
// lane's retained rows from the step's latents and projections.
//
// A decode step runs through its own layer loop (addPrefill with a decode
// chunk), its lanes' rows a chain each (DSpark's proposals, or a host chain
// beside none: each row's path every earlier row of its lane, as the ring
// and the open groups assume), in a layout of its own: lane l's rows from
// row l * verifyStride(step), which addVerifyInput gathers from the
// packed layout the step's proposer wrote, with each row's position, each
// lane's row count, past which its rows attend nothing and route no expert,
// and its groups' positions. Its head reads the final norm's rows scattered
// back to the packed layout.
//
// A one-lane engine's cycles open (openVerify): without a neural draft the host
// knows the token of every row a cycle may verify before the cycle's command
// goes, so it hashes the rows' Engram rows itself, and no command waits for a
// host step in its middle. The layers before the first Engram layer run in the
// command's first part, and the host stages the rows from the tables' file
// meanwhile. Those layers may also run behind the cycle before, on the token
// that cycle left on the GPU (openVerifyAhead).
//
// Its step scratch beside the runtime's arenas: per prefill chunk what lives
// across its layers (its streams, mixes, the indexers' selections and the
// candidate layer's blocks, its staged Engram rows and its MoE output), the
// work of a layer shared by the chunks in tiles of rows, and a decode step's.

#include "model/DeepSeek41.hpp"
#include "ops/LatentIndexLists.hpp"
#include "ops/ManifoldHyperConnection.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

class DeepSeek41Target final : public QwenTarget {
public:
  // A target whose prefill commands run up to `prefillChunks` chunks.
  DeepSeek41Target(const DeepSeek41Weights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                   const ops::ExecutionPlans &operators, uint32_t prefillChunks);
  ~DeepSeek41Target() override;

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  // Each lane's prior tokens, which the GPU hashes its verify rows' Engram
  // rows of, and with `path` the tokens the host hashes them of where the
  // cycle opens (openVerify).
  void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                         std::span<const uint32_t> path) override;
  // The layers before the first Engram layer, whose step's Engram rows the
  // host hashes here, reads from startVerifyReads on and stages in
  // finishVerifyReads.
  [[nodiscard]] uint32_t openVerify(const ops::StepRows &step) override;
  [[nodiscard]] bool hasOneRowKernels() const noexcept override { return stepKernels_; }
  // The same of the cycle after this one: those layers read no Engram row.
  [[nodiscard]] uint32_t openVerifyAhead(const ops::StepRows &step, uint64_t position) override;
  void startVerifyReads() override;
  void finishVerifyReads() override;
  // The step's rows in the target's own layout, and, but for an opened cycle,
  // the Engram rows the GPU hashes of them, which a host step of the command
  // stages from the tables' file before the step gathers them.
  void addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const override;
  // The hidden rows are the final norm's of the last mix, which the head
  // reads as they are.
  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override;
  // Each lane's rings and open groups after its retained rows, from the
  // step's latents and projections.
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;

  // Nothing: its pages hold compressed groups that a prefill and a commit write themselves, no K/V of accepted paths.
  void addKvPathCommit(metal::CommandGraph &, kv::Layout, uint32_t, uint32_t, const ops::LaneTable &,
                       std::span<const uint32_t>, uint32_t, const metal::MetalBuffer &) const override {}

  [[nodiscard]] std::vector<metal::MetalBuffer> scratchBuffers() const override;
  void writeScratchConstants() override;

  // The step scratch a target of `layout` and `lanes` lanes keeps, whose prefill commands run
  // up to `prefillChunks` chunks and whose Engram rows stage rows of
  // `tableRowBytes` bytes.
  [[nodiscard]] static QwenTargetScratchBytes scratchBytes(const DeepSeek41Layout &layout,
                                                           const ops::ManifoldHyperShape &mhc, uint32_t lanes,
                                                           uint32_t prefillChunks, uint64_t tableRowBytes);

private:
  struct Scratch;
  struct Rows;

  // One lane with no layers captured for a drafter holds its live rows first,
  // so its step's storage and dispatches cover them alone, on the plan of the
  // lane's rows. Only a plan of 8 rows runs narrower than itself.
  [[nodiscard]] uint32_t verifyStride(const ops::StepRows &step) const noexcept {
    const uint32_t stride = deepSeek41LaneStride(step);
    if (stepKernels_ && geometry_.lanes == 1 && geometry_.captureLayers().empty() && step.lanes == 1 && stride == 8)
      return step.rows;
    return stride;
  }

  // A chunk's or a decode step's rows through a layer's Engram and attention
  // (the FFN's mix, routing and experts are addPrefill's and addDecode's).
  void addEngram(metal::CommandGraph &graph, const Scratch &s, const ops::LinearScratch &linear, bool decode,
                 uint32_t index, uint32_t rows, uint32_t staged, uint32_t planRows = 0) const;
  // A decode step's `arrivals` are its command's cleared counters
  // (ops::MatrixNorms).
  void addAttention(metal::CommandGraph &graph, const Scratch &s, const ops::LinearScratch &linear, bool decode,
                    uint32_t index, std::span<const Rows> sequences, uint32_t rows,
                    const metal::MetalBuffer &normalized, const metal::MetalBuffer &previousMixes,
                    std::span<const SplashKvLayer> kvLayers, uint32_t planRows = 0,
                    const metal::MetalBuffer &arrivals = {}) const;
  // Whether a decode step of `rows` rows runs the passes between its sublayers
  // fused (ops::ManifoldHyperConnection::fusesPasses): a layer's attention then
  // leaves the streams in otherStreams, the rows its scratch has no use for,
  // and its FFN back in Scratch::streams. Where the next mix is ahead, a pass also ends it and makes the next
  // sublayer's input. The attention's of an Engram layer waits for its gate, which
  // changes the streams: mixesAhead says which layers' do not.
  [[nodiscard]] bool fusesStreams(const Scratch &s, uint32_t rows) const noexcept;
  [[nodiscard]] bool mixesAhead(uint32_t index) const noexcept;
  [[nodiscard]] metal::MetalBuffer otherStreams(const Scratch &s, uint32_t rows) const;
  // The layers `layers` of a decode step's forward (addPrefill with a decode
  // chunk): with the first, from the embedding of its rows; with the last,
  // through the head.
  [[nodiscard]] std::vector<metal::MetalBuffer> addDecode(metal::CommandGraph &graph,
                                                          const QwenTargetPrefillChunk &chunk,
                                                          const kv::PageStorage &kv, QwenPrefillLayers layers) const;
  void addSourceGroups(metal::CommandGraph &graph, const Scratch &s, uint32_t index, const Rows &sequence,
                       const metal::MetalBuffer &normalized, std::span<const SplashKvLayer> kvLayers) const;
  // With `lists`, of a sequence and rows listsKeys admits, it also lists the
  // rows' keys, with `beside` in the dispatch of the layer's second query
  // matrix; `arrivals` are LinearScratch::counters.
  void addIndexer(metal::CommandGraph &graph, const Scratch &s, uint32_t index, const Rows &sequence, uint32_t begin,
                  uint32_t first, uint32_t count, const metal::MetalBuffer &normalized,
                  std::span<const SplashKvLayer> kvLayers, const ops::LatentNorms::KeyLists *lists = nullptr,
                  const ops::LatentIndexLists::Matrix *beside = nullptr,
                  const metal::MetalBuffer &arrivals = {}) const;
  // Whether a decode step's indexer of layer `index` lists the keys of `count`
  // rows of the sequence itself (ops::LatentIndexLists).
  [[nodiscard]] bool listsKeys(const Scratch &s, const ops::LinearScratch &linear, uint32_t index,
                               const Rows &sequence, uint32_t count) const;
  // The Engram rows of the next prefill command, read ahead from the tables'
  // file while this one runs (Qwen4Steps::readAhead): each lane's prompt
  // after its last sequence of `chunks`, a command's chunks of rows at most.
  void readAhead(std::span<const QwenTargetPrefillChunk> chunks) const;
  // The rows' projection through ops::Linear, on the plans of `rows` rows.
  void project(metal::CommandGraph &graph, metal::MetalBuffer input, const ops::Projection &projection,
               metal::MetalBuffer output, uint32_t rows, const ops::LinearScratch &linear,
               uint32_t planRows = 0) const;
  // The KV source of layer `index`: the last compressor layer at or before
  // it, by its index among them, and its ratio.
  [[nodiscard]] uint32_t sourceOf(uint32_t index) const;
  [[nodiscard]] uint32_t ratioOf(uint32_t source) const;
  // The mean of the four streams of `rows` rows (`streams`, from the first
  // row of the capture on), into capture slot `slot` of the captured hidden
  // rows from row `destinationRow`: what DSpark reads at the input of each
  // of its target layers.
  void addStreamCapture(metal::CommandGraph &graph, const metal::MetalBuffer &streams, uint32_t slot,
                        const metal::MetalBuffer &captured, uint32_t destinationRow, uint32_t rows) const;
  // A sequence's state: layer `layer`'s ring, and paired source `paired`'s
  // open group.
  [[nodiscard]] metal::MetalBuffer ring(const metal::MetalBuffer &state, uint32_t layer) const;
  [[nodiscard]] metal::MetalBuffer openGroup(const metal::MetalBuffer &state, uint32_t paired) const;
  // Buffer `buffer` from row `row` of `width` values of `bytes` each to its
  // end: what a prefill projection of a tile from that row reads or writes,
  // whole tiles past its rows.
  [[nodiscard]] metal::MetalBuffer fromRow(const metal::MetalBuffer &buffer, uint32_t row, uint32_t width,
                                           uint32_t bytes) const;

  const DeepSeek41Weights &weights_;
  const DeepSeek41Dimensions &d_;
  ops::ManifoldHyperShape mhc_{};
  ops::MoeShape moeShape_{};
  uint32_t prefillChunks_ = 0;
  // The RoPE inverse frequencies of the uncompressed layers and, YaRN's, of
  // the compressed ones; the first mix's weights of a step's rows (stream 0
  // alone); each Engram layer's gate weights (engram_gate, its weights'
  // buffer); zeros a MoE adds its routes to.
  std::array<metal::MetalBuffer, 2> frequencies_;
  metal::MetalBuffer firstMixes_, zeros_;
  std::vector<metal::MetalBuffer> engramGates_;
  // Each KV source's layer (the compressor layers, ascending).
  std::vector<uint32_t> sources_;
  std::vector<uint32_t> pairedOf_;
  // The scratch of each prefill chunk and of the decode step, and the lanes'
  // positions a decode step was prepared for.
  // Every buffer of the scratch, once.
  std::vector<metal::MetalBuffer> buffers_;
  std::vector<Scratch> prefill_;
  std::unique_ptr<Scratch> verify_;
  // The one rule of where a decode step runs kernels of its own, an opened cycle and a step ahead: on a GPU with the
  // matrix tile (M5 and M6), the kind they were measured on. Every other GPU runs the plain passes.
  bool stepKernels_ = false;
  std::array<uint64_t, ExecutionLimits::maximumBatchWidth> preparedPositions_{};
  // The layers a cycle of `step` opens with (openVerify): those before the
  // first Engram layer, or 0 where the target opens none.
  [[nodiscard]] uint32_t openingLayers(const ops::StepRows &step) const;

  // The one lane's tokens a cycle that opens hashes: the last ngram - 1 or
  // fewer before its position (knownPrior_), then its verify path as far as
  // the host knows it; empty where it knows none. The Engram rows of an opened
  // cycle's step ([Engram layers][rows][(ngram - 1) * heads], as the GPU
  // hashes them), and whether the cycle opened.
  std::vector<uint32_t> known_, openedRows_;
  uint32_t knownPrior_ = 0;
  bool opened_ = false;
  uint64_t allocatedPrefill_ = 0, allocatedDecode_ = 0;
};

} // namespace splash::model
