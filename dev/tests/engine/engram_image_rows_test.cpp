// Hy4's Engram rows around images' rows (EngramHash.hpp, engramRows with
// `embedded`): an image's row has no token, so the n-gram ending at it and
// every later n-gram whose history reaches it read the pad token there, as
// llama.cpp's embedding cells do; text rows whose history holds no image row
// hash as before. Checked against the plain hash of the sequence with every
// image row's token replaced by the pad token, on prompts whose images start
// at the sequence's start, mid-sequence, back to back and at its end, with a
// pending decode token in place of the last row's (the verify lane's
// anchor), and with tokens past the table's token map.
#include "model/EngramHash.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using splash::model::EngramHashTables;
using splash::model::engramRows;

constexpr uint32_t kVocabulary = 64, kPad = 3, kLayers = 2, kNgram = 3, kHeads = 4;

void require(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}

} // namespace

int main() {
  try {
    std::mt19937_64 random(7);
    std::vector<int32_t> tokenMap(kVocabulary);
    for (auto &id : tokenMap) id = static_cast<int32_t>(random() % 40);
    std::vector<int64_t> multipliers(kLayers * kNgram), primes(kLayers * (kNgram - 1) * kHeads),
        offsets(primes.size());
    for (auto &m : multipliers) m = static_cast<int64_t>(random() | 1);
    for (size_t i = 0; i < primes.size(); ++i) {
      primes[i] = std::vector<int64_t>{1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049}[i % 8];
      offsets[i] = static_cast<int64_t>(i * 2000);
    }
    const EngramHashTables hash{tokenMap, multipliers, primes, offsets, kLayers, kNgram, kHeads, kPad, true};
    const uint32_t per = kLayers * hash.rowsPerLayer();

    // Image spans [first, end) over a 40-token prompt.
    const std::vector<std::vector<std::pair<uint64_t, uint64_t>>> layouts{
        {}, {{0, 6}}, {{5, 12}}, {{5, 12}, {12, 15}}, {{3, 4}, {20, 31}}, {{30, 40}}};
    uint32_t checked = 0;
    for (const auto &spans : layouts) {
      std::vector<uint32_t> tokens(40), padded;
      for (auto &token : tokens) token = static_cast<uint32_t>(random() % (kVocabulary + 8));
      const auto embedded = [&](uint64_t p) {
        for (const auto &[first, end] : spans)
          if (p >= first && p < end) return true;
        return false;
      };
      // The placeholder token an image row holds in the prompt: never read.
      for (uint64_t p = 0; p < tokens.size(); ++p)
        if (embedded(p)) tokens[p] = 120;
      padded = tokens;
      for (uint64_t p = 0; p < padded.size(); ++p)
        if (embedded(p)) padded[p] = kPad;
      std::vector<uint32_t> actual(per), expected(per);
      for (uint64_t p = 0; p < tokens.size(); ++p) {
        for (const std::optional<uint32_t> anchor : {std::optional<uint32_t>{}, std::optional<uint32_t>{11}}) {
          engramRows(hash, tokens, p, actual.data(), anchor, embedded);
          engramRows(hash, padded, p, expected.data(), anchor);
          require(actual == expected, "Engram rows at position " + std::to_string(p) + " differ from the pad hash");
          ++checked;
        }
        // Text rows no image reaches hash as the prompt's own tokens.
        bool reached = false;
        for (uint64_t back = 0; back < kNgram && back <= p; ++back) reached |= embedded(p - back);
        if (!reached) {
          engramRows(hash, tokens, p, expected.data());
          engramRows(hash, tokens, p, actual.data(), std::nullopt, embedded);
          require(actual == expected, "a text row's Engram rows changed at position " + std::to_string(p));
        }
      }
    }
    std::printf("engram_image_rows_test: PASS (%u positions)\n", checked);
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "engram_image_rows_test: FAIL: %s\n", error.what());
    return 1;
  }
}
