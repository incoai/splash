#pragma once

// Prompt lookup: what followed an earlier occurrence of a request's latest tokens is proposed beside the draft's.
#include "ops/LaneRows.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::model {

// The latest earlier occurrence of the tokens' longest suffix, in a compressed trie of the reversed last tokens.
class LookupIndex final {
public:
  static constexpr uint32_t kMinimumMatch = 3;
  // Bounds the trie's depth even on a run of one token.
  static constexpr uint32_t kLongestMatch = 64;

  struct Match final {
    // 0 without a match.
    uint32_t length = 0;
    // The index of the earlier occurrence's last token.
    uint32_t end = 0;

    bool operator==(const Match &) const = default;
  };

  LookupIndex();

  void append(std::span<const uint32_t> tokens);
  [[nodiscard]] std::span<const uint32_t> tokens() const noexcept { return tokens_; }
  [[nodiscard]] Match match() const noexcept { return match_; }
  // Up to `count` tokens that followed the match's occurrence; empty without a match.
  [[nodiscard]] std::span<const uint32_t> proposals(uint32_t count) const noexcept;

private:
  // Bit 31 of a child marks a leaf, which is a token position; append refuses 2^31 tokens.
  static constexpr uint32_t kLeaf = uint32_t{1} << 31;
  struct Branch final {
    uint32_t token, child;
  };
  struct Node final {
    uint32_t depth, end;
    Branch first, second;
  };
  struct Edge final {
    uint32_t parent, child;
  };
  // Only a node's branches past its two and the root's 3-token keys go in the table.
  [[nodiscard]] uint32_t latest(uint32_t child) const noexcept {
    return child & kLeaf ? child ^ kLeaf : nodes_[child].end;
  }
  [[nodiscard]] size_t locate(uint32_t parent, uint32_t pos) const noexcept;
  void grow();
  void extend(uint32_t pos);

  std::vector<uint32_t> tokens_;
  std::vector<Node> nodes_;
  std::vector<Edge> table_;
  size_t occupied_ = 0;
  Match match_;
};

// History mode of DankAttn's Burst Edit, over the existing lookup index.
// A window can span multiple decode cycles. Keep offsets only: appending
// selections may move the index's underlying tokens between those cycles.
class BurstWindow final {
public:
  struct Plan final {
    uint32_t start = 0; // First proposal in the history, after this cycle's anchor.
    uint32_t rows = 0;  // Remaining window including that anchor.
    explicit operator bool() const noexcept { return rows != 0; }
  };

  [[nodiscard]] Plan plan(const LookupIndex &index, uint32_t remaining) const noexcept;
  void drafted(uint32_t start, uint32_t matched, uint32_t proposed) noexcept;
  void verified(Plan plan, uint32_t accepted, uint32_t rows, bool nextMatches) noexcept;
  [[nodiscard]] bool continuing() const noexcept { return left_ != 0; }
  [[nodiscard]] bool cooling() const noexcept { return wait_ != 0; }

private:
  uint32_t cursor_ = 0;
  uint16_t window_ = 32;
  uint16_t left_ = 0;
  uint16_t confirmed_ = 0;
  uint8_t good_ = 0;
  uint8_t clean_ = 0;
  uint8_t wait_ = 0;
  bool warm_ = false;
};

// How a lookup token compares with the draft's candidates at its depth.
enum class LookupAgreement : uint8_t {
  Top,
  Candidate,
  Absent,
  // The draft proposes no token at that depth, or did not run.
  Unknown,
};

// The probability that the target accepts a lookup token whose parent it accepted: a fitted table,
// then decayed counts of the engine's own cycles, greedy and sampled lanes' apart.
class LookupAcceptance final {
public:
  // Lengths 3, 4-7, 8-15, 16-31, 32-63 and 64; depths 0, 1, 2-3, 4-7, 8-15 and 16 or more.
  static constexpr uint32_t kLengthBuckets = 6;
  static constexpr uint32_t kDepthBuckets = 6;
  static constexpr uint32_t kAgreements = 4;
  using Table = std::array<std::array<std::array<float, kAgreements>, kDepthBuckets>, kLengthBuckets>;

  // [length][depth][agreement], fitted on greedy decode traces; known agreements past depth 6 are extrapolated.
  static constexpr Table kPrior{{
      {{{0.966F, 0.214F, 0.125F, 0.648F},
        {0.973F, 0.307F, 0.232F, 0.709F},
        {0.980F, 0.516F, 0.559F, 0.787F},
        {0.979F, 0.652F, 0.732F, 0.830F},
        {0.973F, 0.569F, 0.551F, 0.856F},
        {0.979F, 0.634F, 0.617F, 0.911F}}},
      {{{0.975F, 0.249F, 0.153F, 0.749F},
        {0.980F, 0.349F, 0.276F, 0.798F},
        {0.985F, 0.564F, 0.614F, 0.857F},
        {0.984F, 0.694F, 0.775F, 0.888F},
        {0.980F, 0.616F, 0.607F, 0.906F},
        {0.984F, 0.678F, 0.670F, 0.943F}}},
      {{{0.981F, 0.307F, 0.163F, 0.812F},
        {0.985F, 0.419F, 0.292F, 0.851F},
        {0.989F, 0.634F, 0.633F, 0.897F},
        {0.988F, 0.753F, 0.789F, 0.920F},
        {0.985F, 0.682F, 0.626F, 0.933F},
        {0.989F, 0.738F, 0.688F, 0.960F}}},
      {{{0.987F, 0.327F, 0.220F, 0.867F},
        {0.990F, 0.441F, 0.374F, 0.896F},
        {0.992F, 0.655F, 0.714F, 0.929F},
        {0.992F, 0.770F, 0.844F, 0.946F},
        {0.990F, 0.702F, 0.708F, 0.955F},
        {0.992F, 0.756F, 0.761F, 0.973F}}},
      {{{0.995F, 0.648F, 0.439F, 0.935F},
        {0.996F, 0.750F, 0.624F, 0.950F},
        {0.997F, 0.878F, 0.874F, 0.967F},
        {0.997F, 0.927F, 0.937F, 0.975F},
        {0.996F, 0.899F, 0.871F, 0.979F},
        {0.997F, 0.921F, 0.898F, 0.988F}}},
      {{{0.999F, 0.955F, 0.859F, 0.993F},
        {1.000F, 0.972F, 0.928F, 0.995F},
        {1.000F, 0.988F, 0.982F, 0.997F},
        {1.000F, 0.993F, 0.992F, 0.997F},
        {1.000F, 0.990F, 0.981F, 0.998F},
        {1.000F, 0.993F, 0.986F, 0.999F}}},
  }};
  // In labels: the table's weight per cell, and the age at which a label weighs half.
  static constexpr double kPriorLabels = 4.0;
  static constexpr double kHalfLife = 4096.0;
  // A copy that fills a cycle at this chance runs without the draft, whose step costs more than it adds.
  static constexpr float kSure = 0.9F;

  [[nodiscard]] static uint32_t lengthBucket(uint32_t length);
  [[nodiscard]] static uint32_t depthBucket(uint32_t depth) noexcept;

  // For a token `depth` past the anchor, copied from a match of `length` tokens.
  [[nodiscard]] float rate(bool samples, uint32_t length, uint32_t depth, LookupAgreement agreement) const;
  // That it accepts each of such a copy's first `tokens` tokens and those before it, before the draft ran.
  [[nodiscard]] std::vector<float> chances(bool samples, uint32_t length, uint32_t tokens) const;
  // Whether a lane that may retain `rows` rows needs the draft beside a chain of `chances`. Its anchor alone needs it
  // too, unless a sure token follows: the draft's chances size the next step.
  [[nodiscard]] static bool needsDraft(std::span<const float> chances, uint32_t rows);
  // `verified` in depth order; `accepted`: how many before the first rejection, past which tokens are no labels.
  void observe(bool samples, uint32_t length, std::span<const LookupAgreement> verified, uint32_t accepted);

private:
  struct Count final {
    double accepted = 0.0;
    double labels = 0.0;
  };
  using Counts = std::array<std::array<std::array<Count, kAgreements>, kDepthBuckets>, kLengthBuckets>;
  // The greedy lanes', then the sampled lanes'.
  std::array<Counts, 2> counts_{};
};

// `candidates` holds SPLASH_DRAFT_CANDIDATES per proposal position, most likely first.
[[nodiscard]] LookupAgreement lookupAgreement(uint32_t token, uint32_t depth, std::span<const uint32_t> candidates);

// The agreements of a chain's verified tokens, in depth order, and how many were accepted.
struct LookupOutcome final {
  std::vector<LookupAgreement> verified;
  uint32_t accepted = 0;
};

// The tree's first verifyRows rows were verified; `retained` holds the target's selections along its accepted path.
[[nodiscard]] LookupOutcome lookupOutcome(std::span<const uint32_t> chain, std::span<const uint32_t> treeTokens,
                                          std::span<const ops::TreeRow> tree, uint32_t verifyRows,
                                          std::span<const uint32_t> retained, std::span<const uint32_t> candidates);

} // namespace splash::model
