#pragma once

// Gemma 4's MTP drafter (Gemma4MtpWeights): its loader and its chain of
// greedy drafts on the GPU, each step's attention through the target's paged
// attention over the K/V of the target's last layer of the step's type.

#include "model/Gemma4.hpp"
#include "model/QwenTarget.hpp"
#include "model/WeightImages.hpp"
#include "ops/ExecutionPlans.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

// How a start loads the drafter: the tokens a chain drafts (0 loads none) and
// whether its projections load as stored (BF16) instead of 4-bit.
struct Gemma4MtpOptions final {
  uint32_t depth = 4;
  bool bfloat16 = false;
  // A keep-list (readGemma4MtpKeepList) whose tokens alone its head holds;
  // empty for every token.
  std::filesystem::path keepList;
};

// The inverse frequencies a drafter's query rotates by in a layer of `g`, the
// target's own tables (RuntimeArenas::writeConstants), as its keys were: a
// full layer's proportional table, a sliding layer's rotaryInverseFrequencies.
[[nodiscard]] std::vector<float> gemma4MtpInverseFrequencies(const QwenTargetDimensions::AttentionGeometry &g,
                                                             bool full);

// The token ids of the keep-list file at `path` for a vocabulary of
// `vocabulary`: UTF-8 text, its first line "# splash-keep-list v1 vocab=N"
// with N `vocabulary`, then one decimal id below it a line, strictly
// ascending, at least one. Any other file is refused, the cause and its line
// named.
[[nodiscard]] std::vector<uint32_t> readGemma4MtpKeepList(const std::filesystem::path &path, uint32_t vocabulary);
// The rows of the target's head under the output keep-list at `path`
// (--output-keep-list), a file as readGemma4MtpKeepList reads: its tokens,
// the last repeated to a whole kGemma4OutputKeepUnit rows, of which the
// head's plans split as the whole vocabulary's do (to whole tiles where the
// vocabulary holds fewer): at 181,568 rows, whole tiles, an M3 Pro's plan of
// 8 rows is the staged tile's and no faster than the vocabulary's register
// tile, at 181,760 the register tile's in 0.67 of its time. Refused too, the
// token named, without one of the layout's stop tokens. The list is lossy: a
// token off it is never written. The server refuses one without its chat
// format's reasoning and tool-call tokens (constraints.check_output_keep_list).
inline constexpr uint64_t kGemma4OutputKeepUnit = 512;
[[nodiscard]] std::vector<uint32_t> readGemma4OutputKeepList(const std::filesystem::path &path,
                                                             const Gemma4Layout &layout);

// The source tensor whose presence makes a checkpoint hold a drafter.
inline constexpr std::string_view kGemma4MtpMarker = "language_model.mtp.pre_projection.weight";

// The drafter of the Gemma 4 checkpoint in `directory`, its images loaded
// into `images` and their records added to `records`; none where
// options.depth is 0 or the checkpoint holds no kGemma4MtpMarker. One that
// holds it must hold every tensor of the drafter, BF16 in the shapes of
// `target`'s drafter, or is refused, the tensor at fault named.
[[nodiscard]] std::optional<Gemma4MtpWeights> loadGemma4Mtp(metal::MetalBackend &backend, WeightImages &images,
                                                            const std::filesystem::path &directory,
                                                            const Gemma4Layout &target, Gemma4MtpOptions options,
                                                            std::vector<WeightFileRecord> &records);

// A target's chains of drafter steps (QwenHeadDraftLane), in buffers of its
// own, which no other command may use while one runs: a command may hold a
// chain of each of the target's lanes, whose inputs each lane's slot holds,
// one after another through the steps' buffers.
class Gemma4MtpChain final {
public:
  Gemma4MtpChain(metal::MetalBackend &backend, const Gemma4MtpWeights &weights, const QwenTargetGeometry &geometry,
                 const ops::ExecutionPlans &operators);

  // The chain's steps for `lane` into `graph`, its inputs written now into
  // its slot: each step's token from the target's `table` times
  // `embeddingScale`, its attention over `kv`'s layers. Whether it drafts
  // over the narrow head (narrow).
  bool add(metal::CommandGraph &graph, const ops::EmbeddingWeights &table, float embeddingScale,
           std::span<const SplashKvLayer> kv, const QwenHeadDraftLane &lane) const;
  // Whether a chain of `lane` drafts over the keep-list's narrow head: where
  // its token and its last DFlashDraft::kVocabularyWindow - 1 recent tokens
  // lie in the list, as a DFlash2 draft's step chooses its subset
  // (DFlashDraft::vocabulary), but a lane at a time, as each lane's chain is
  // its own; else over the whole head, whose drafts a list of text that
  // leaves it would lose.
  [[nodiscard]] bool narrow(const QwenHeadDraftLane &lane) const;
  // The tokens of the last chain that wrote none to its lane's own buffer,
  // once its command completed.
  [[nodiscard]] std::vector<uint32_t> tokens() const;
  // Its last step's logits, as tokens() reads them: one a row of the head it drafted over.
  [[nodiscard]] std::span<const float> logits() const {
    return {static_cast<const float *>(logits_.contents()), logitRows_};
  }

private:
  // A lane's inputs: its target hidden row, its first token and its query's
  // RoPE tables at its position.
  struct Slot final {
    metal::MetalBuffer hidden, token, slidingCos, slidingSin, fullCos, fullSin;
  };

  void addLayer(metal::CommandGraph &graph, const Gemma4MtpLayerWeights &layer, bool full,
                std::span<const SplashKvLayer> kv, const QwenHeadDraftLane &lane, const Slot &slot,
                const ops::AttentionPlan &plan) const;

  const metal::MetalBackend &backend_;
  const Gemma4MtpWeights &weights_;
  const QwenTargetGeometry &geometry_;
  const ops::Linear &linear_;
  const ops::ExecutionPlans &operators_;
  // The target's layers each of the drafter's types attends.
  uint32_t slidingLayer_ = 0, fullLayer_ = 0;
  // Its step's rows: the input (token embedding | hidden), the residual, a
  // norm's output, the packed queries, the attention's rows, the projections'
  // outputs, the FFN's rows, the logits and the next step's hidden.
  metal::MetalBuffer input_, residual_, normalized_, packed_, queries_, partials_, statistics_, attention_, output_,
      denseInput_, moeInput_, routerInput_, gate_, up_, intermediate_, dense_, logits_, hidden_, groupValues_,
      groupIndices_, laneRows_;
  std::vector<Slot> slots_;
  // The tokens a chain drafts where its lane names no buffer of its own.
  std::vector<metal::MetalBuffer> tokens_;
  ops::LinearScratch scratch_;
  mutable uint32_t logitRows_ = 0;
};

} // namespace splash::model
