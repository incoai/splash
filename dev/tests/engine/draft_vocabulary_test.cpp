// The vocabulary a lane of a DFlash draft step proposes from
// (model::DFlashDraft::proposesFrom, ops::DraftVocabulary), on the CPU: a
// subset while the lane's last kVocabularyWindow tokens, its anchor the last,
// lie in it, its trailing tokens too, and not from a token outside it until
// that token has left the window; the whole vocabulary always. The draft's
// heads over its vocabularies hold each token once, in whole tiles of rows. A
// selector over an output keep-list's head names its columns' tokens.
#include "TestChecks.hpp"
#include "metal/abi/QuantFormat.h"
#include "model/DFlashDraft.hpp"
#include "model/QwenHybridLayout.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/Weights.hpp"

#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

using splash::model::DFlashDraft;
using splash::ops::DraftVocabulary;
using splash::ops::Projection;
using splash::test::rejects;
using splash::test::require;

void laneVocabulary() {
  constexpr DraftVocabulary subset{512, 960}, whole{};
  constexpr uint32_t window = DFlashDraft::kVocabularyWindow;
  const std::vector<uint32_t> inside(200, 7), trailing(200, 1000), none;
  std::vector<uint32_t> oldest = inside, past = inside;
  oldest[inside.size() - (window - 1)] = 600;  // the first token of the window before the anchor
  past[inside.size() - window] = 600;          // the token before that
  const auto from = DFlashDraft::proposesFrom;
  require(from(subset, inside, 7) && from(subset, trailing, 1000) && from(subset, past, 7),
          "a lane whose window lies in the subset does not propose from it");
  require(!from(subset, oldest, 7) && !from(subset, inside, 600),
          "a lane whose window holds a token outside the subset proposes from it");
  // The subset's edges: its last leading token and its first trailing one lie
  // in it, the tokens next to them between its parts do not.
  require(from(subset, inside, 511) && from(subset, inside, 960),
          "a lane whose anchor is an edge token of the subset does not propose from it");
  require(!from(subset, inside, 512) && !from(subset, inside, 959),
          "a lane whose anchor lies next to the subset's edge proposes from it");
  require(from(subset, none, 7), "a lane that read nothing but its anchor does not propose from the subset");
  require(from(whole, oldest, 600), "a lane does not propose from the whole vocabulary");
}

// The head's rows of a subset (DraftVocabulary::rows) and those a wider
// vocabulary adds to it (rowsPast), the views DFlashDraft runs
// (Projection::rows), are whole QUANT_TILE_ROWS tiles, which the view takes,
// and hold each token of the vocabulary once: the Qwen families' two subsets
// and the whole vocabulary, and subsets with and without either part.
void headRowsHoldEachToken() {
  const auto check = [](std::vector<DraftVocabulary> vocabularies, uint32_t vocabulary, const std::string &name) {
    std::vector<uint32_t> held(vocabulary);
    DraftVocabulary before{};
    for (size_t index = 0; index < vocabularies.size(); ++index) {
      const DraftVocabulary tokens = vocabularies[index];
      for (const Projection::RowRange range : index ? tokens.rowsPast(before) : tokens.rows(vocabulary)) {
        require(range.first % QUANT_TILE_ROWS == 0 && range.count % QUANT_TILE_ROWS == 0 &&
                    range.first + range.count <= vocabulary,
                name + "'s head rows are not whole tiles");
        for (uint32_t row = range.first; row < range.first + range.count; ++row) ++held[row];
      }
      for (uint32_t token = 0; token < vocabulary; ++token)
        require(held[token] == (tokens.holds(token) ? 1U : 0U),
                name + " " + std::to_string(index) + " holds token " + std::to_string(token) + " " +
                    std::to_string(held[token]) + " times");
      before = tokens;
    }
  };
  check({splash::model::kQwenNarrowDraftVocabulary, splash::model::kQwenDraftVocabulary, {}}, 248'320,
        "the Qwen families' vocabularies");
  check({{512, 960}, {}}, 1024, "a subset of both parts");
  check({{512, 1024}, {}}, 1024, "a leading part alone");
  check({{0, 384}, {}}, 1024, "a trailing part alone");
  check({{64, 960}, {128, 896}, {}}, 1024, "subsets that grow at both ends");
}

// A selector over an output keep-list's head columns (DraftColumnTokens)
// names their tokens and no more of them than its vocabulary holds.
void keptColumnsAreNamed() {
  rejects([] { splash::ops::DraftSelector(256, {}, {{}, 5}); }, "kept tokens are some of its vocabulary's",
          "a selector took kept columns without their tokens");
}

} // namespace

int main() {
  try {
    laneVocabulary();
    headRowsHoldEachToken();
    keptColumnsAreNamed();
    std::cout << "draft vocabulary: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft vocabulary: FAIL: " << error.what() << '\n';
    return 1;
  }
}
