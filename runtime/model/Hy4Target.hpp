#pragma once

#include "model/Hy4.hpp"

namespace splash::model {

class Hy4Target final : public QwenTarget {
public:
  Hy4Target(const Hy4Weights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
            const ops::ExecutionPlans &operators, uint32_t prefillChunks = 1);
  ~Hy4Target() override;
  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] static QwenTargetScratchBytes scratchBytes(const Hy4Layout &layout, uint32_t chunks, uint64_t tableRowBytes,
                                                           uint32_t contextTokens);

  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &,
                                                         std::span<const QwenTargetPrefillChunk>,
                                                         const kv::PageStorage &, SpilledKvReads &,
                                                         QwenPrefillLayers, ops::AneFfn *) override;
  void addHeadBatch(metal::CommandGraph &, metal::MetalBuffer, metal::MetalBuffer, metal::MetalBuffer,
                    uint32_t, ops::LinearScratch) const override;

  // A sequence's chunk or one decode token. A sliding layer uses its ring;
  // a full layer uses the keys in its page-table region.
  struct LayerStep final {
    uint32_t position = 0;
    uint32_t rows = 0;
    uint32_t rowBegin = 0;
    metal::MetalBuffer ring;
    metal::MetalBuffer pageTable;
    SplashKvLayer kvRegion{};
    metal::MetalBuffer ringOut;
    std::span<const QwenTargetStateCapture> captures{};
    metal::MetalBuffer indexTable, pendingIn, pendingOut;
    uint32_t indexOffset = 0;
    // The format of the region's pages: bf16 keys, or latent rows
    // (kv::Layout::latentRows).
    kv::Format format = kv::Format::BFloat16;
  };
  void addAttentionHalf(metal::CommandGraph &graph, uint32_t layer, std::span<const LayerStep> steps,
                        uint32_t rows,
                        metal::MetalBuffer input, metal::MetalBuffer output, metal::MetalBuffer latents,
                        const ops::LinearScratch &linear);
  void addDenseFfnHalf(metal::CommandGraph &graph, uint32_t layer, uint32_t rows,
                       metal::MetalBuffer input, metal::MetalBuffer output, const ops::LinearScratch &linear);

  void addMoeFfnHalf(metal::CommandGraph &graph, uint32_t layer, uint32_t rows,
                     metal::MetalBuffer input, metal::MetalBuffer output, const ops::LinearScratch &linear,
                     const ops::MoeScratch &moe);

  // Processes one packed tile of (last target hidden, next token) rows.
  // Draft pages and pending keys belong to the supplied draft sequences.
  // The MTP block over `rows` (token, hidden row) pairs; a request's image
  // rows among the tokens' positions, from `first` on, take their
  // embeddings' place (addMtpInput).
  void addMtp(metal::CommandGraph &graph, std::span<const LayerStep> steps, uint32_t rows,
              metal::MetalBuffer tokens, metal::MetalBuffer hidden, metal::MetalBuffer draftHidden,
              const ops::LinearScratch &linear, const ops::MoeScratch &moe,
              const QwenTargetRequest *request = nullptr, uint64_t first = 0);

  [[nodiscard]] metal::MetalBuffer mtpHidden(const metal::MetalBuffer &state) const;
  [[nodiscard]] LayerStep mtpStep(std::span<const metal::MetalBuffer> pages, const metal::MetalBuffer &index,
                                 const kv::PageStorage &kv, uint32_t position, uint32_t rows, uint32_t row,
                                 const metal::MetalBuffer &in, const metal::MetalBuffer &out,
                                 uint32_t draftDepth = 0);
  void addMtpCommit(metal::CommandGraph &graph, const ops::StepRows &step,
                    const QwenTargetCommitBuffers &commit, std::span<const LayerStep> sequences,
                    metal::MetalBuffer tokens, metal::MetalBuffer hidden, const ops::LinearScratch &linear);

  // The DFly2 drafter (Hy4DflyLayout), when its weights loaded; the MTP
  // block, when the GGUF holds one (DFly2 drafts alone otherwise).
  [[nodiscard]] bool dfly() const noexcept { return weights_.dfly.has_value(); }
  [[nodiscard]] bool mtp() const noexcept { return weights_.mtp.has_value(); }
  // A lane of a DFly block: its anchor's position (the tokens its cache
  // holds), its state lane, whose kept indexer picks its layers read, and its
  // page table, every layer's (a keys-only layout's block is its base page
  // alone, kv::Layout::valid).
  struct DflyLane final {
    uint32_t position = 0;
    uint32_t stateLane = 0;
    metal::MetalBuffer pageTable;
  };
  // Each lane's block (its anchor of `anchors`, uint32 [lanes], and mask
  // tokens) through the drafter's layers to its final norm, from `hidden`
  // (bf16 [lanes][hiddenSize], the trunk's normed hidden of the lane's last
  // accepted token): dflyBlock() after it.
  void addDfly(metal::CommandGraph &graph, std::span<const DflyLane> lanes, const kv::PageStorage &kv,
               metal::MetalBuffer anchors, metal::MetalBuffer hidden, const ops::LinearScratch &linear);
  // Whether the drafter corrects its logits (DFly2.1) rather than its hidden
  // rows (DFly2), and whether its confidence reads the correction, which
  // follows each draft's token before it.
  [[nodiscard]] bool dflyCorrectsLogits() const noexcept { return weights_.dfly && weights_.dfly->correctionRank; }
  [[nodiscard]] bool dflyConfidenceFollowsDrafts() const noexcept {
    return weights_.dfly && weights_.dfly->confidenceWithCorrection;
  }
  // Draft `draft`'s (0 for the first) logits of every lane (fp32
  // [lanes][vocabulary]) into `logits`, from the token before it
  // (`previous`, uint32 [lanes]): DFly2's head over the block's slot's
  // corrected hidden row (into `corrected`, bf16 [lanes][hiddenSize]),
  // DFly2.1's head over its row with the logit correction added, whose rank
  // it keeps for the draft's confidence.
  // Under `headed` DFly2.1's head already ran over the draft's row
  // (addDflyHeads), so only the correction is added to `logits`.
  void addDflyLogits(metal::CommandGraph &graph, uint32_t lanes, uint32_t draft, metal::MetalBuffer previous,
                     metal::MetalBuffer corrected, metal::MetalBuffer logits, const ops::LinearScratch &linear,
                     bool headed = false);
  // DFly2.1's head reads each draft's block row, which no draft's token
  // moves, so the heads of drafts [first, first + count) of every lane run as
  // one pass over their rows, which reads the vocabulary's weights once
  // rather than once a draft: fp32 [count][lanes][vocabulary] into `logits`,
  // draft first + j's at dflyDraftLogits(logits, lanes, j). dflyHeadDrafts
  // gives the most drafts from `first`, up to `most`, whose pass `logits`
  // holds (its plan's storage rows), none for DFly2, whose head reads the
  // corrected row.
  [[nodiscard]] uint32_t dflyHeadDrafts(uint32_t lanes, uint32_t first, uint32_t most,
                                        const metal::MetalBuffer &logits) const;
  void addDflyHeads(metal::CommandGraph &graph, uint32_t lanes, uint32_t first, uint32_t count,
                    metal::MetalBuffer logits, const ops::LinearScratch &linear) const;
  [[nodiscard]] metal::MetalBuffer dflyDraftLogits(const metal::MetalBuffer &logits, uint32_t lanes,
                                                   uint32_t index) const;
  // The drafter's confidence that the target keeps block lane `lane`'s draft
  // `draft`, a logit: its head over the draft's block row (and its scaled
  // correction rank where it reads it), read on the host once the command
  // that ran addDfly (and that draft's addDflyLogits) has run.
  [[nodiscard]] float dflyConfidence(uint32_t lane, uint32_t draft) const;
  // DFly2.1's drafts kept for a later command (uint32 [drafts][lanes]),
  // which tokens a cycle's drafts copy from where its block's command drafted
  // them (model/Hy4Draft.cpp).
  [[nodiscard]] metal::MetalBuffer dflyDrafts() const noexcept { return dflyDrafts_; }
  // Keeps each lane's indexer picks at its last retained row of the verify
  // whose layers kept them, for its state lane.
  void addDflyKeep(metal::CommandGraph &graph, const QwenTargetCommitBuffers &commit, uint32_t lanes,
                   std::span<const uint32_t> stateLanes) const;

  void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                         std::span<const uint32_t> path) override;
  void addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const override;
  void stageEngram(uint32_t batch, std::span<const uint32_t> ids, SparseRowUse use);
  void addEngram(metal::CommandGraph &graph, uint32_t layer, uint32_t rows, metal::MetalBuffer streams,
                  const ops::LinearScratch &linear, uint32_t batch, metal::MetalBuffer gathered = {});
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;

private:
  struct Scratch;
  struct EngramBatch {
    metal::MetalBuffer rows, slots;
    uint32_t count = 0;
    // The runs [begin, end) of the batch's rows that are an image's, whose
    // Engram contribution is masked.
    std::vector<std::pair<uint32_t, uint32_t>> masked{};
  };
  void addVerifyEngramStage(metal::CommandGraph &graph, uint32_t batch) const;
  void stageEngramChunk(uint32_t batch, const QwenTargetPrefillChunk &chunk);
  void readAhead(std::span<const QwenTargetPrefillChunk> chunks) const;

  // The parts of an attention tile, in their order: the read of the streams
  // and its norm, the projections of the normalized rows (q_a, kv_a, gate),
  // the query rank's norm and the KV latents, q_b, the attention itself (k_b
  // to v_b, with the tile's cache and indexer state), the output projection
  // and the write into the streams. A chunk of several tiles runs each
  // projection once over all its rows (addAttentionHalf): the tiles run the
  // parts between them on their rows of the chunk's scratch, from row `first`.
  enum AttentionPart : uint32_t {
    kAttentionRead = 1, kAttentionProjectInput = 2, kAttentionQueryNorm = 4, kAttentionProjectQuery = 8,
    kAttentionCore = 16, kAttentionProjectOutput = 32, kAttentionWrite = 64, kAttentionAll = 127
  };
  struct AttentionTileParts final {
    constexpr AttentionTileParts() noexcept : first(0), parts(kAttentionAll) {}
    constexpr AttentionTileParts(uint32_t first, uint32_t parts) noexcept : first(first), parts(parts) {}
    uint32_t first;
    uint32_t parts;
  };
  void addAttentionTile(metal::CommandGraph &graph, uint32_t layer, std::span<const LayerStep> steps,
                        uint32_t rows, metal::MetalBuffer input, metal::MetalBuffer output,
                        metal::MetalBuffer latents, const ops::LinearScratch &linear, metal::MetalBuffer laneRows = {},
                        metal::MetalBuffer retained = {}, AttentionTileParts tile = AttentionTileParts());
  // The MTP block's projected input of `rows` tokens and the hidden rows
  // before them; a request's image rows among positions from `first` take
  // their embeddings' place.
  void addMtpInput(metal::CommandGraph &graph, uint32_t rows, metal::MetalBuffer tokens,
                   metal::MetalBuffer hidden, const ops::LinearScratch &linear,
                   const QwenTargetRequest *request = nullptr, uint64_t first = 0);
  void addHiddenPrefill(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk, metal::MetalBuffer hidden);
  void addMtpPrefill(metal::CommandGraph &graph, uint32_t batch, const QwenTargetPrefillChunk &chunk,
                     const kv::PageStorage &kv, metal::MetalBuffer hidden);
  void addHeadInput(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer hidden,
                     uint32_t rows) const;
  [[nodiscard]] metal::MetalBuffer ring(const metal::MetalBuffer &state, uint32_t layer) const;
  [[nodiscard]] metal::MetalBuffer pending(const metal::MetalBuffer &state, uint32_t layer) const;
  const Hy4Weights &weights_;
  std::unique_ptr<Scratch> scratch_;
  metal::MetalBuffer decodeLatents_, decodeIndexValues_, decodeIndexGates_;
  metal::MetalBuffer verifyPrior_, verifyEngram_;
  // Decode has its own streams and staged Engram rows when it can run between prefill passes.
  const uint32_t prefillChunks_;
  std::vector<metal::MetalBuffer> streams_, mtpPrefillTokens_;
  std::vector<EngramBatch> engramBatches_;
  std::array<std::vector<uint32_t>, ExecutionLimits::maximumBatchWidth> verifyEngramIds_;

  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> decodePositions_{};
  // DFly: a verify's key lists of the drafter's target layers ([layer]
  // [kDecodeStepRows][top-k] and counts), each state lane's kept ones, and the
  // block's tokens, positions and hidden rows.
  metal::MetalBuffer dflyKept_, dflyKeptCounts_, dflyLaneKeys_, dflyLaneCounts_;
  metal::MetalBuffer dflyTokens_, dflyPositions_, dflyHidden_;
  // DFly2.1: each draft's correction rank (bf16 [drafts][lanes][rank]) and
  // token (uint32 [drafts][lanes]).
  metal::MetalBuffer dflyLow_, dflyDrafts_;
  // Set while a verify's layers run, whose drafter target layers keep their lists.
  bool dflyCapture_ = false;
  // The layers being added run a prompt chunk's rows (addPrefill), whose
  // per-head projections take the prefill tile (ops::Hy4Latent::addPerHead).
  bool prefillRows_ = false;
  uint32_t dflyLanes_ = 0;
  QwenTargetScratchBytes allocated_{};
};

} // namespace splash::model
