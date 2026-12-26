// SoloSpec's LiteTree head loader, scorer and best-first lattice tree, on the
// host: the checkpoint's tensor layout and transformations, a zero-weight
// score lattice whose log-softmax is known, and a chain tree of the official
// lattice shape.
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/SoloSpec.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <vector>

using namespace splash::model;
using splash::test::rejects;
using splash::test::require;

namespace {

struct Tensor final {
  std::string name;
  std::vector<uint64_t> shape;
  std::vector<float> values;
};

uint64_t count(const std::vector<uint64_t> &shape) {
  uint64_t result = 1;
  for (const uint64_t dimension : shape) result *= dimension;
  return result;
}

Tensor tensor(std::string name, std::vector<uint64_t> shape, float start = 0.0F) {
  Tensor result;
  result.name = std::move(name);
  result.shape = std::move(shape);
  result.values.resize(count(result.shape));
  for (size_t i = 0; i < result.values.size(); ++i) result.values[i] = start + static_cast<float>(i);
  return result;
}

void writeHead(const std::filesystem::path &path, const SoloSpecHeadConfig &c, std::vector<Tensor> tensors) {
  const uint64_t K = c.candidates, S = K + 1, D = c.depth, R = c.rank, M = c.mH, H = c.hidden, dE = c.dEmbed,
                 dH = c.dHidden;
  const uint64_t contextCols = 2 * K + 1 + D;
  const uint64_t mlpColumns = contextCols + S + 1 + S + M;
  if (tensors.empty()) {
    tensors = {tensor("M.weight", {R, R}), tensor("T", {D, S, K}), tensor("Wh.weight", {R, dH}),
               tensor("Wm.weight", {M, R}), tensor("Wu.weight", {R, dE}), tensor("Wv.weight", {R, dE}),
               tensor("bn", {D}), tensor("eq", {D}), tensor("g", {D, R}), tensor("gh", {D, R}),
               tensor("log_a", {D}), tensor("mlp.0.bias", {H}), tensor("mlp.0.weight", {H, mlpColumns}),
               tensor("mlp.2.bias", {K + 2}), tensor("mlp.2.weight", {K + 2, H}), tensor("q.weight", {1, 2 * S}),
               tensor("w.weight", {1, dE})};
  }
  std::string header = "{";
  uint64_t offset = 0;
  for (size_t index = 0; index < tensors.size(); ++index) {
    const Tensor &t = tensors[index];
    const uint64_t bytes = t.values.size() * sizeof(float);
    if (index) header += ",";
    header += "\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t d = 0; d < t.shape.size(); ++d) {
      if (d) header += ",";
      header += std::to_string(t.shape[d]);
    }
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
    offset += bytes;
  }
  header += "}";
  std::vector<uint8_t> file(sizeof(uint64_t) + header.size() + offset);
  const uint64_t length = header.size();
  std::memcpy(file.data(), &length, sizeof length);
  std::memcpy(file.data() + sizeof length, header.data(), header.size());
  uint64_t at = sizeof length + header.size();
  for (const Tensor &t : tensors) {
    std::memcpy(file.data() + at, t.values.data(), t.values.size() * sizeof(float));
    at += t.values.size() * sizeof(float);
  }
  splash::test::writeFile(path, file);
}

void testHeadLoader() {
  const SoloSpecHeadConfig c{.candidates = 2, .dEmbed = 8, .dHidden = 8, .depth = 2, .hidden = 4, .mH = 2, .rank = 2};
  const splash::test::TemporaryDirectory directory("splash-solospec-head");
  const auto path = directory.path() / "head.safetensors";
  std::vector<Tensor> tensors = {
      tensor("M.weight", {2, 2}, 1.0F), tensor("T", {2, 3, 2}, 10.0F), tensor("Wh.weight", {2, 8}, 20.0F),
      tensor("Wm.weight", {2, 2}, 30.0F), tensor("Wu.weight", {2, 8}, 40.0F), tensor("Wv.weight", {2, 8}, 50.0F),
      tensor("bn", {2}, 60.0F), tensor("eq", {2}, 70.0F), tensor("g", {2, 2}, 80.0F),
      tensor("gh", {2, 2}, 90.0F), tensor("log_a", {2}, 100.0F), tensor("mlp.0.bias", {4}, 110.0F),
      tensor("mlp.0.weight", {4, 7 + 3 + 1 + 3 + 2}, 120.0F), tensor("mlp.2.bias", {4}, 130.0F),
      tensor("mlp.2.weight", {4, 4}, 140.0F), tensor("q.weight", {1, 6}, 150.0F), tensor("w.weight", {1, 8}, 160.0F)};
  writeHead(path, c, tensors);
  const SoloSpecHeadWeights head = loadSoloSpecHead(path, c);
  require(head.config == c && head.mixWeight.size() == 8 && head.rowWeight.size() == 9 * 4,
          "SoloSpec head shapes differ");
  // mixWeight = cat(M.weight, Wm.weight).T: rows are the input dimensions.
  require(head.mixWeight[0] == 1.0F && head.mixWeight[1] == 3.0F && head.mixWeight[2] == 30.0F &&
              head.mixWeight[3] == 32.0F && head.mixWeight[4] == 2.0F,
          "SoloSpec mix projection was not transposed as trained");
  require(head.nextRank == std::vector<float>({150, 151, 152}) &&
              head.previousRank == std::vector<float>({153, 154, 155}),
          "SoloSpec candidate ranks differ");
  // mlp.0.weight [hidden][cols] with columns [context 7][slot 3][log_p 1][rank 3][hidden 2].
  for (uint32_t h = 0; h < 4; ++h) {
    require(head.parentLogP[h] == 130.0F + static_cast<float>(h * 16) &&
                head.rowWeight[(7 + 1) * 4 + h] == 135.0F + static_cast<float>(h * 16) &&
                head.slotWeight[2 * 4 + h] == 129.0F + static_cast<float>(h * 16) &&
                head.pinWeight[1 * 4 + h] == 132.0F + static_cast<float>(h * 16),
            "SoloSpec MLP input layout differs");
  }
  rejects([&] { (void)loadSoloSpecHead(path, SoloSpecHeadConfig{}); }, "unexpected shape",
          "a head of the wrong dimensions was accepted");
  tensors.pop_back();
  writeHead(path, c, tensors);
  rejects([&] { (void)loadSoloSpecHead(path, c); }, "unexpected tensors",
          "a head with a missing tensor was accepted");
}

SoloSpecHeadWeights testHead() {
  SoloSpecHeadConfig c{.candidates = 2, .dEmbed = 8, .dHidden = 8, .depth = 2, .hidden = 4, .mH = 2, .rank = 2};
  SoloSpecHeadWeights head;
  head.config = c;
  const uint64_t K = 2, S = 3, D = 2, R = 2, M = 2, H = 4, dE = 8, dH = 8;
  const uint64_t contextCols = 2 * K + 1 + D;
  auto zeros = [](size_t n) { return std::vector<float>(n, 0.0F); };
  head.vocabularyWeight = zeros(dE);
  head.childWeight = zeros(R * dE);
  head.parentWeight = zeros(R * dE);
  head.hiddenWeight = zeros(R * dH);
  head.mixWeight = zeros(R * (R + M));
  head.rowWeight = zeros((contextCols + M) * H);
  head.slotWeight = zeros(S * H);
  head.pinWeight = zeros(S * H);
  head.parentLogP = zeros(H);
  head.lattice = {0.0F, -1.0F, -2.0F, -3.0F, 1.0F, 0.0F, 0.5F, -0.5F, 0.0F, 0.0F, 0.0F, 0.0F};
  head.g = zeros(D * R);
  head.gh = zeros(D * R);
  head.logA = zeros(D);
  head.eq = zeros(D);
  head.bn = zeros(D);
  head.nextRank = zeros(S);
  head.previousRank = zeros(S);
  head.mlp0Weight = zeros(H * (contextCols + S + 1 + S + M));
  head.mlp0Bias = zeros(H);
  head.mlp2Weight = zeros((K + 2) * H);
  head.mlp2Bias = zeros(K + 2);
  return head;
}

void testZeroScoreLattice() {
  const auto head = testHead();
  const auto &c = head.config;
  const uint64_t K = c.candidates, S = K + 1, D = c.depth, dE = c.dEmbed, dH = c.dHidden;
  SoloSpecScorer scorer(c, head);
  std::vector<uint32_t> ids{4, 5, 6, 7};
  std::vector<float> embeddings(5 * dE, 0.0F);
  for (size_t i = 0; i < embeddings.size(); ++i) embeddings[i] = static_cast<float>(i + 1);
  scorer.projectEmbeddingRows(std::vector<uint32_t>{1, 4, 5, 6, 7}, embeddings);
  std::vector<float> logProb{std::log(0.25F), std::log(0.125F), std::log(0.5F), std::log(0.125F)};
  std::vector<uint16_t> hidden(D * dH, 0x3C00);
  const std::vector<float> scores = scorer.scores(ids, logProb, 1, hidden);
  require(scores.size() == D * S * K, "SoloSpec scores have the wrong size");
  const auto noneFor = [&](uint32_t row) {
    float maximum = -1e30F;
    for (uint32_t c = 0; c < K; ++c) maximum = std::max(maximum, logProb[row * K + c]);
    float sum = 0.0F;
    for (uint32_t c = 0; c < K; ++c) sum += std::exp(logProb[row * K + c] - maximum);
    const float mass = std::min(std::log(sum) + maximum, 0.0F);
    return std::log(std::max(-std::expm1(mass), 1e-6F));
  };
  for (uint32_t j = 0; j < D; ++j) {
    const float none = noneFor(j);
    for (uint32_t s = 0; s < S; ++s) {
      float z[2], maximum = none;
      for (uint32_t k = 0; k < K; ++k) {
        z[k] = logProb[j * K + k] + head.lattice[(j * S + s) * K + k];
        maximum = std::max(maximum, z[k]);
      }
      const float lse = maximum + std::log(std::exp(none - maximum) + std::exp(z[0] - maximum) +
                                           std::exp(z[1] - maximum));
      for (uint32_t k = 0; k < K; ++k) {
        const size_t at = (j * S + s) * K + k;
        require(std::abs(scores[at] - (z[k] - lse)) < 1e-5F,
                "SoloSpec score lattice differs from log-softmax");
      }
    }
  }
}

void testProjectionRollover() {
  auto head = testHead();
  head.vocabularyWeight[0] = 1.0F;
  const auto &c = head.config;
  const auto project = [&](SoloSpecScorer &scorer, const std::vector<uint32_t> &ids) {
    std::vector<float> rows(ids.size() * c.dEmbed, 1.0F);
    for (size_t i = 0; i < ids.size(); ++i) rows[i * c.dEmbed] = float(ids[i] % 5);
    scorer.projectEmbeddingRows(ids, rows);
  };
  const std::vector<uint32_t> candidates{2, 8192, 8192, 8193};
  const std::vector<float> logProb(candidates.size(), -2.0F);
  const std::vector<uint16_t> hidden(c.depth * c.dHidden, 0);
  const auto score = [&](SoloSpecScorer &scorer) {
    project(scorer, {1, 2, 8192, 8192, 8193});
    return scorer.scores(candidates, logProb, 1, hidden);
  };
  SoloSpecScorer cold(c, head), warm(c, head);
  const auto expected = score(cold);
  std::vector<uint32_t> ids(8191);
  for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = i + 1;
  project(warm, ids);
  require(score(warm) == expected, "SoloSpec rollover changed scores for cached and new tokens");
  require(warm.cachedRows() <= 8192, "SoloSpec projection cache exceeded its bound");
  ids.push_back(8192);
  project(warm, ids);
  project(warm, {1, 2, 2});
  require(warm.cachedRows() == 8192, "SoloSpec cache hits evicted rows at capacity");
  require(score(warm) == expected, "SoloSpec scores changed at full cache capacity");
  ids.push_back(8193);
  rejects([&] { project(warm, ids); }, "capacity", "SoloSpec accepted an oversized projection group");
  require(warm.scores(candidates, logProb, 1, hidden) == expected,
          "SoloSpec rejected projection invalidated the previous group");
}

void testTree() {
  constexpr uint32_t rows = kSoloSpecProposalRows, K = kSoloSpecCandidates, S = K + 1;
  std::vector<uint32_t> ids(rows * K);
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t c = 0; c < K; ++c) ids[row * K + c] = 1000 + row * K + c;
  std::vector<float> scores(rows * S * K, -1000.0F);
  // Root slot (the last of row 0) prefers candidate 0; candidate 0 at each
  // later row is again the best under the preceding candidate 0's slot.
  scores[(0 * S + (S - 1)) * K + 0] = 0.0F;
  scores[(0 * S + (S - 1)) * K + 1] = -1.0F;
  for (uint32_t row = 1; row < rows; ++row) scores[(row * S + 0) * K + 0] = 0.0F;
  const SoloSpecTree tree = buildSoloSpecTree(scores, ids, 42);
  require(tree.tokens[0] == 42 && tree.parents[0] == 0xffff && tree.depths[0] == 0,
          "SoloSpec tree root differs");
  for (uint32_t row = 1; row < 16; ++row) {
    require(tree.parents[row] == row - 1 && tree.depths[row] == row && tree.tokens[row] == 1000 + (row - 1) * K,
            "SoloSpec tree chain differs");
  }
  const std::vector<SplashTreeRow> verify = soloSpecVerifyRows(tree, kSoloSpecVerifyRows);
  require(verify.size() == kSoloSpecVerifyRows && verify[0].ancestors == 1 &&
              verify[0].parent == SPLASH_TREE_ROOT,
          "SoloSpec verify root differs");
  for (uint32_t row = 1; row < verify.size(); ++row)
    require(verify[row].ancestors == ((2u << row) - 1u) && verify[row].parent == row - 1 && verify[row].depth == row,
            "SoloSpec verify chain differs");
  rejects([&] {
    std::vector<float> bad(scores.begin(), scores.end() - 1);
    (void)buildSoloSpecTree(bad, ids, 0);
  }, "do not match", "a truncated lattice was accepted");
  rejects([&] { (void)soloSpecVerifyRows(tree, 0); }, "out of range", "empty verify rows were accepted");
}

} // namespace

int main() {
  try {
    testHeadLoader();
    testZeroScoreLattice();
    testProjectionRollover();
    testTree();
    std::cout << "solospec: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "solospec: FAIL: " << error.what() << '\n';
    return 1;
  }
}
