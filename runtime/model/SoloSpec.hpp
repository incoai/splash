#pragma once

#include "metal/abi/VerifyTree.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace splash::model {

// SoloSpec drafts with the frozen target model itself. A low-rank adapter on
// selected output projections (here the attention and GDN output projections
// of Qwen3.8-27B) lets a draft pass propose a block of `depth` tokens with
// bidirectional attention among the block's rows. The adapter is switched off
// again for the causal verification pass. A learned LiteTree head scores the
// top-K candidates of every draft row under every parent slot and a best-first
// walk turns the scores into a tree the target verifies.
//
// This module owns the checkpoint format, the LiteTree head's host scorer and
// the best-first lattice tree. The native runtime supplies the draft pass,
// the k/v and recurrent scratch, and the verifier.

inline constexpr uint32_t kSoloSpecBlockRows = 32;
inline constexpr uint32_t kSoloSpecProposalRows = 31;
inline constexpr uint32_t kSoloSpecCandidates = 20;
inline constexpr uint32_t kSoloSpecSlots = 21;
inline constexpr uint32_t kSoloSpecTreeNodes = 32;
// A verify block holds one anchor and at most SPLASH_TARGET_VERIFY_ROWS - 1
// proposals. The 32-node LiteTree tree is parent-closed in best-first order,
// so its first rows form a valid, losslessly verifiable subtree: a path that
// reaches a truncated leaf takes the verifier's own next token.
inline constexpr uint32_t kSoloSpecVerifyRows = SPLASH_TARGET_VERIFY_ROWS;

// The dimensions of a LiteTree head, as litetree/config.json states them.
struct SoloSpecHeadConfig final {
  uint32_t candidates = kSoloSpecCandidates;
  uint32_t dEmbed = 5120;
  uint32_t dHidden = 5120;
  uint32_t depth = kSoloSpecProposalRows;
  float drop = 0.5F;
  float dropH = 0.1F;
  uint32_t hidden = 512;
  uint32_t mH = 32;
  uint32_t rank = 512;

  bool operator==(const SoloSpecHeadConfig &) const = default;
};

// The F32 tensors of litetree/head.safetensors, in the head's input order.
struct SoloSpecHeadWeights final {
  SoloSpecHeadConfig config;
  // Vocabulary projections' weights: Wv and Wu [r][dEmbed], w [1][dEmbed].
  std::vector<float> vocabularyWeight, childWeight, parentWeight;
  // Hidden features: Wh [r][dH], then the mixed projection [M.weight; Wm.weight] [r + mH][r].
  std::vector<float> hiddenWeight, mixWeight;
  // Row and slot input heads: W1_row [2K+1+depth+mH][hidden], W1_slot [K+1][hidden],
  // W1_pin [K+1][hidden], parent_log_p [hidden].
  std::vector<float> rowWeight, slotWeight, pinWeight, parentLogP;
  // Per row: position-specific constants.
  std::vector<float> g, gh, logA, eq, bn;
  // Lattice parameter T [depth][K+1][K].
  std::vector<float> lattice;
  // Rank of each candidate in the next and previous rows: [K+1] each.
  std::vector<float> nextRank, previousRank;
  // MLP: first [hidden][2K+1+depth+mH] in column order of the reference
  // (mlp.0.weight [hidden][cols]) with bias, second [K+2][hidden] with bias.
  std::vector<float> mlp0Weight, mlp0Bias, mlp2Weight, mlp2Bias;

  [[nodiscard]] uint64_t bytes() const noexcept;
};

// Reads and validates lora/litetree/head.safetensors against `config`.
[[nodiscard]] SoloSpecHeadWeights loadSoloSpecHead(const std::filesystem::path &file,
                                                   const SoloSpecHeadConfig &config);

// The LiteTree head's deterministic host scorer. Embeddings of the candidate
// tokens are projected once and cached; scores are produced for the School
// block's proposal rows. The arithmetic follows the released Triton
// implementation (litetree_head.py), with the exact Float32 bilinear, MLP and
// log-softmax stages.
class SoloSpecScorer final {
public:
  SoloSpecScorer(SoloSpecHeadConfig config, SoloSpecHeadWeights weights);

  // Projects the BF16 embedding rows of `ids` (rows of dEmbed raw values,
  // rounded from the target's token table) through the head's vocabulary
  // weights. Rows already cached are skipped.
  void projectEmbeddingRows(std::span<const uint32_t> ids, std::span<const float> rows);

  // Scores the top-K candidates `ids` [depth][K] with their log probabilities
  // `logProb` [depth][K], the root token `root` and the LM-head input `hidden`
  // [depth][dH] (BF16 bits, row-major), returning S [depth][K+1][K].
  [[nodiscard]] std::vector<float> scores(std::span<const uint32_t> ids, std::span<const float> logProb,
                                          uint32_t root, std::span<const uint16_t> hiddenBf16) const;

  // The number of projected vocabulary rows kept in the cache's map.
  [[nodiscard]] size_t cachedRows() const noexcept { return projected_.size(); }

private:
  struct Projected final {
    float unary = 0.0F;
    std::vector<float> child;
    std::vector<float> parent;
  };

  const Projected &row(uint32_t token) const;

  SoloSpecHeadConfig config_;
  // Weights whose reference linear layers run under BF16 autocast; values
  // are rounded to BF16 and widened back to F32 for the host GEMMs.
  std::vector<float> vocabularyWeightBf16_, childWeightBf16_, parentWeightBf16_, hiddenWeightBf16_;
  SoloSpecHeadWeights weights_;
  std::unordered_map<uint32_t, Projected> projected_;
};

// The best-first LiteTree walk over a score lattice. tokens[0] is the seed
// root; tokens[1..] are the tree's nodes in best-first order, so a parent's
// index is always smaller than its children's.
struct SoloSpecTree final {
  std::array<uint32_t, kSoloSpecTreeNodes> tokens{};
  std::array<uint16_t, kSoloSpecTreeNodes> parents{};
  std::array<uint16_t, kSoloSpecTreeNodes> depths{};
};

[[nodiscard]] SoloSpecTree buildSoloSpecTree(std::span<const float> scores, std::span<const uint32_t> ids,
                                             uint32_t seed);

// The tree's first `rows` nodes as Splash verify rows (metal/abi/VerifyTree.h),
// `rows` at most kSoloSpecVerifyRows.
[[nodiscard]] std::vector<SplashTreeRow> soloSpecVerifyRows(const SoloSpecTree &tree, uint32_t rows);

} // namespace splash::model
