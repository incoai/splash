// The vocabulary a lane proposes from (model::DFlashDraft::proposesFrom, ops::DraftVocabulary).
#include "TestChecks.hpp"
#include "metal/abi/QuantFormat.h"
#include "model/DFlashDraft.hpp"
#include "model/MuseGlimmer.hpp"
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
using splash::test::require;

void laneVocabulary() {
  constexpr DraftVocabulary subset{512, 960}, whole{};
  constexpr uint32_t window = DFlashDraft::kVocabularyWindow;
  const std::vector<uint32_t> inside(200, 7), trailing(200, 1000), none;
  std::vector<uint32_t> oldest = inside, past = inside;
  oldest[inside.size() - (window - 1)] = 600;  // the first token of the window before the anchor
  past[inside.size() - window] = 600;          // the token before that
  const auto from = [](DraftVocabulary vocabulary, const std::vector<uint32_t> &tokens, uint32_t anchor,
                       uint32_t misses = 0) { return DFlashDraft::proposesFrom(vocabulary, tokens, anchor, misses); };
  require(from(subset, inside, 7) && from(subset, trailing, 1000) && from(subset, past, 7),
          "a lane whose window lies in the subset does not propose from it");
  require(!from(subset, oldest, 7) && !from(subset, inside, 600),
          "a lane whose window holds a token outside the subset proposes from it");
  // The subset's edges are its last leading and its first trailing token.
  require(from(subset, inside, 511) && from(subset, inside, 960),
          "a lane whose anchor is an edge token of the subset does not propose from it");
  require(!from(subset, inside, 512) && !from(subset, inside, 959),
          "a lane whose anchor lies next to the subset's edge proposes from it");
  require(from(subset, none, 7), "a lane that read nothing but its anchor does not propose from the subset");
  require(from(whole, oldest, 600), "a lane does not propose from the whole vocabulary");
  // A family that allows misses counts them over the window, the anchor's
  // among them and none before it.
  std::vector<uint32_t> two = past;
  two[inside.size() - 1] = two[inside.size() - (window - 1)] = 600;
  require(from(subset, two, 7, 2) && from(subset, oldest, 600, 2), "a lane of as many misses as allowed is refused");
  require(!from(subset, two, 7, 1) && !from(subset, two, 600, 2), "a lane of more misses than allowed proposes");
  require(from(whole, two, 600, 0), "the whole vocabulary counts misses");
}

// The views DFlashDraft runs are whole QUANT_TILE_ROWS tiles that hold each token once.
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
  const splash::model::MuseGlimmerLayout muse;
  check({muse.draftVocabulary, {}}, muse.vocabularySize, "Muse Glimmer's vocabularies");
  require(2 * muse.draftVocabulary.columns(muse.vocabularySize) >= muse.vocabularySize,
          "Muse Glimmer's subset holds fewer rows than the whole vocabulary adds to it");
  check({{512, 960}, {}}, 1024, "a subset of both parts");
  check({{512, 1024}, {}}, 1024, "a leading part alone");
  check({{0, 384}, {}}, 1024, "a trailing part alone");
  check({{64, 960}, {128, 896}, {}}, 1024, "subsets that grow at both ends");
}

} // namespace

int main() {
  try {
    laneVocabulary();
    headRowsHoldEachToken();
    std::cout << "draft vocabulary: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft vocabulary: FAIL: " << error.what() << '\n';
    return 1;
  }
}
