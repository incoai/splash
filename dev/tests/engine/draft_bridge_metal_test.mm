// A DSpine draft's code bridge (model::addDraftBridge, ops::DraftBridge)
// against a CPU port of the release's reference (dspine_mlx bridge.py), from
// a synthetic DSpine checkpoint of random bridge weights loaded as Splash
// loads a release: each layer's write of each block row's output, from its
// predecessor's code, and the messages the write projects. A reference that
// read another layer's read or write weights, or the code projection's
// three parts in another order, misses by far more than the tolerance.
//
// Then, on the same draft and a random bf16 head, its sender table
// (model::buildSenderTable) and the exact-sender edges of its proposals
// (ops::DraftSelector with ops::DraftSenderEdges) against a CPU port of the
// reference's sampled table (propose.py RefinementTail.sampled_table): the
// score of each candidate after the last write redone with each predecessor
// candidate, less its unary score.
//
//   draft-bridge METALLIB
#include "LinearNumerics.hpp"
#include "TestChecks.hpp"
#include "TestCheckpoint.hpp"
#include "TestFiles.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/DraftBridge.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/QuantFormat.h"
#include "metal/abi/Sampling.h"
#include "metal/abi/VerifyTree.h"
#include "model/DFlashDraft.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/Normalization.hpp"
#include "ops/Weights.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace model = splash::model;
namespace ops = splash::ops;
using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::bf16ToFloat;
using splash::test::floatToBf16;
using splash::test::require;

constexpr uint32_t kRows = SPLASH_DRAFT_QUERY_ROWS;
constexpr uint32_t kCode = SPLASH_DRAFT_BRIDGE_CODE;
constexpr uint32_t kRank = SPLASH_DRAFT_BRIDGE_RANK;
constexpr double kEpsilon = SPLASH_DRAFT_BRIDGE_EPSILON;

float roundBf16(double value) { return bf16ToFloat(floatToBf16(static_cast<float>(value))); }

// A DSpine draft of two layers of width 256 over 64 tokens.
model::DFlashDraftLayout layout() {
  constexpr std::array<uint32_t, 1> targetLayers{3};
  return model::draftLayout(256, 64, 2, 256, 1e7F, targetLayers, model::DraftKind::DSpine);
}

// Random bf16 values in [-scale, scale], as values (rounded) and as bytes.
struct Values final {
  std::vector<float> values;
  std::vector<uint8_t> bytes;
};
Values randomValues(std::mt19937 &random, uint64_t count, float scale) {
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
  Values result{std::vector<float>(count), std::vector<uint8_t>(count * 2)};
  for (uint64_t i = 0; i < count; ++i) {
    const uint16_t bits = floatToBf16(unit(random) * scale);
    result.values[i] = bf16ToFloat(bits);
    std::memcpy(result.bytes.data() + i * 2, &bits, 2);
  }
  return result;
}

// The bridge's weights as the checkpoint holds them.
struct BridgeWeights final {
  Values earlyRead, read, write, gate, predecessorGate, previous, gateBias, codebook;
  // Layer `layer`'s read weight [code][hidden] and write weight
  // [hidden][rank].
  [[nodiscard]] const float *readOf(uint32_t layer, uint32_t layers, uint32_t hidden) const {
    return layer + 1 == layers ? read.values.data() : earlyRead.values.data() + uint64_t{layer} * kCode * hidden;
  }
  [[nodiscard]] const float *writeOf(uint32_t layer, uint32_t hidden) const {
    return write.values.data() + uint64_t{layer} * hidden * kRank;
  }
};

// bf16(rows x weight^T) of `count` rows of `inputs`, the weight [outputs][inputs].
std::vector<float> project(std::span<const float> rows, const float *weight, uint32_t count, uint32_t inputs,
                           uint32_t outputs) {
  std::vector<float> result(uint64_t{count} * outputs);
  for (uint32_t r = 0; r < count; ++r)
    for (uint32_t o = 0; o < outputs; ++o) {
      double sum = 0.0;
      for (uint32_t i = 0; i < inputs; ++i) sum += double(rows[uint64_t{r} * inputs + i]) * weight[uint64_t{o} * inputs + i];
      result[uint64_t{r} * outputs + o] = roundBf16(sum);
    }
  return result;
}

// The reference's write after layer `layer` (bridge.py DSpineCodeBridge),
// its rounding points the reference's: the messages and the output rows.
struct Written final {
  std::vector<float> message, output;
};
Written reference(const BridgeWeights &w, const model::DFlashDraftLayout &l, uint32_t layer,
                  std::span<const float> raw, std::span<const uint32_t> anchors) {
  const uint32_t hidden = l.hiddenSize, rows = static_cast<uint32_t>(anchors.size()) * kRows;
  std::vector<float> normalized(uint64_t{rows} * hidden), rms(rows);
  for (uint32_t r = 0; r < rows; ++r) {
    double squares = 0.0;
    for (uint32_t i = 0; i < hidden; ++i) squares += double(raw[uint64_t{r} * hidden + i]) * raw[uint64_t{r} * hidden + i];
    rms[r] = static_cast<float>(std::sqrt(std::max(squares / hidden, 1.1754943508222875e-38)));
    for (uint32_t i = 0; i < hidden; ++i)
      normalized[uint64_t{r} * hidden + i] = roundBf16(raw[uint64_t{r} * hidden + i] / (double(rms[r]) + kEpsilon));
  }
  std::vector<float> codes = project(normalized, w.readOf(layer, l.layers, hidden), rows, hidden, kCode);
  const double root = std::sqrt(double(kCode));
  for (uint32_t r = 0; r < rows; ++r) {
    float *code = codes.data() + uint64_t{r} * kCode;
    if (r % kRows == 0) {
      const float *row = w.codebook.values.data() + uint64_t{anchors[r / kRows]} * kCode;
      for (uint32_t i = 0; i < kCode; ++i) code[i] = roundBf16(root * row[i]);
      continue;
    }
    double squares = 0.0;
    for (uint32_t i = 0; i < kCode; ++i) squares += double(code[i]) * code[i];
    const double norm = std::sqrt(squares);
    for (uint32_t i = 0; i < kCode; ++i) code[i] = roundBf16(root * code[i] / (norm + kEpsilon));
  }
  std::vector<float> packedWeight;
  for (const Values *part : {&w.gate, &w.predecessorGate, &w.previous})
    packedWeight.insert(packedWeight.end(), part->values.begin(), part->values.end());
  const std::vector<float> packed = project(codes, packedWeight.data(), rows, kCode, 3 * kRank);
  Written result{std::vector<float>(uint64_t{rows} * kRank, 0.0F), std::vector<float>(uint64_t{rows} * hidden)};
  for (uint32_t r = 0; r < rows; ++r) {
    if (r % kRows == 0) continue;
    const float *own = packed.data() + uint64_t{r} * 3 * kRank, *before = own - 3 * kRank;
    for (uint32_t i = 0; i < kRank; ++i) {
      const double gate = 1.0 / (1.0 + std::exp(-(double(own[i]) + before[kRank + i] + w.gateBias.values[i])));
      result.message[uint64_t{r} * kRank + i] = roundBf16(gate * before[2 * kRank + i]);
    }
  }
  const std::vector<float> delta = project(result.message, w.writeOf(layer, hidden), rows, kRank, hidden);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t i = 0; i < hidden; ++i) {
      const uint64_t at = uint64_t{r} * hidden + i;
      result.output[at] = r % kRows == 0 ? raw[at] : roundBf16(raw[at] + double(rms[r]) * delta[at]);
    }
  return result;
}

MetalBuffer upload(MetalBackend &backend, std::span<const float> values, const char *label) {
  MetalBuffer buffer = backend.allocateBuffer(values.size() * 2, BufferStorage::Shared, label);
  auto *bits = static_cast<uint16_t *>(buffer.contents());
  for (size_t i = 0; i < values.size(); ++i) bits[i] = floatToBf16(values[i]);
  return buffer;
}

MetalBuffer scratch(MetalBackend &backend, uint64_t bytes, const char *label) {
  return backend.allocateBuffer(std::max<uint64_t>(bytes, 16), BufferStorage::Shared, label);
}

// The largest difference of `actual` (bf16) from `expected`, relative to the
// RMS of expected's difference from `base` (none: from zero), so that an
// output is measured against what the bridge wrote into it.
double relativeError(const MetalBuffer &actual, std::span<const float> expected, std::span<const float> base = {}) {
  const auto *bits = static_cast<const uint16_t *>(actual.contents());
  double worst = 0.0, squares = 0.0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const double value = bf16ToFloat(bits[i]), change = expected[i] - (base.empty() ? 0.0F : base[i]);
    require(std::isfinite(value), "the bridge wrote a value that is not finite");
    worst = std::max(worst, std::fabs(value - expected[i]));
    squares += change * change;
  }
  return worst / std::sqrt(squares / double(expected.size()) + 1e-30);
}

std::vector<float> readBf16(const MetalBuffer &buffer, uint64_t count) {
  const auto *bits = static_cast<const uint16_t *>(buffer.contents());
  std::vector<float> result(count);
  for (uint64_t i = 0; i < count; ++i) result[i] = bf16ToFloat(bits[i]);
  return result;
}

// The final norm's bf16 rows of `rows` rows, as the draft's norm rounds them:
// each normalized value to bf16, then its product with the weight.
std::vector<float> finalNorm(std::span<const float> rows, std::span<const float> weight, uint32_t hidden) {
  std::vector<float> result(rows.size());
  for (uint64_t r = 0; r < rows.size() / hidden; ++r) {
    double squares = 0.0;
    for (uint32_t i = 0; i < hidden; ++i) squares += double(rows[r * hidden + i]) * rows[r * hidden + i];
    const double inverse = 1.0 / std::sqrt(squares / hidden + double(SPLASH_RMS_EPSILON));
    for (uint32_t i = 0; i < hidden; ++i)
      result[r * hidden + i] = roundBf16(double(roundBf16(rows[r * hidden + i] * inverse)) * weight[i]);
  }
  return result;
}

// The sender table, against each token's head row through the final norm's
// weight and the last write, and the exact-sender edges of each proposal row
// of a step of `anchors`, against the reference's scores of the candidates
// the selector kept.
void checkSenderEdges(MetalBackend &backend, const ops::ExecutionPlans &operators, model::DFlashDraftWeights weights,
                      const BridgeWeights &w, std::span<const float> norm, std::mt19937 &random) {
  const model::DFlashDraftLayout &l = weights.layout;
  const uint32_t hidden = l.hiddenSize, vocabulary = l.vocabularySize, last = l.layers - 1;
  const ops::Linear &linear = operators.draftLinear();
  const Values headValues = randomValues(random, uint64_t{vocabulary} * hidden, 0.2F);
  const ops::Projection head(vocabulary, hidden,
                             ops::BlockWeights{{ops::QuantizedSegment::rows(
                                 GGUF_FMT_BF16, vocabulary, hidden, upload(backend, headValues.values, "head"))}});
  weights.senderTable = scratch(backend, uint64_t{vocabulary} * kRank * 2, "sender table");
  model::DraftSenderTable senderTable(backend, operators, weights, head);
  const float *write = w.writeOf(last, hidden);
  std::vector<float> table(uint64_t{vocabulary} * kRank);
  for (uint32_t token = 0; token < vocabulary; ++token)
    for (uint32_t j = 0; j < kRank; ++j) {
      double sum = 0.0;
      for (uint32_t i = 0; i < hidden; ++i)
        sum += double(roundBf16(double(write[uint64_t{i} * kRank + j]) * norm[i])) *
               headValues.values[uint64_t{token} * hidden + i];
      table[uint64_t{token} * kRank + j] = roundBf16(sum);
    }
  const double tableError = relativeError(weights.senderTable, table);
  std::cout << "sender table: " << tableError << " of its RMS\n";
  require(tableError <= 0.02, "the sender table is not the head through the final norm and the last write");

  // Released while idle, the table gives its memory back; a restore whose
  // admission refuses leaves it released, and one admitted for the table and
  // its build's buffers builds it again.
  senderTable.release();
  require(senderTable.released() && !weights.senderTable.contents(), "a released sender table kept its memory");
  bool threw = false;
  try {
    static_cast<void>(senderTable.restore([](uint64_t, const std::function<void()> &) {
      return splash::metal::AllocationResult{splash::metal::AllocationFailure::EngineBudget};
    }));
  } catch (const splash::metal::MetalAllocationError &) {
    threw = true;
  }
  require(threw && senderTable.released(), "a sender table restored past a refused admission");
  uint64_t admitted = 0;
  require(senderTable.restore([&](uint64_t bytes, const std::function<void()> &operation) {
    admitted += bytes;
    operation();
    return splash::metal::AllocationResult{};
  }) && !senderTable.released(), "a sender table did not come back in one restore");
  require(admitted == weights.senderTable.sizeBytes() + model::senderTableBuildBytes(operators, weights, head),
          "a sender table's restore did not admit the table and its build's buffers");
  require(relativeError(weights.senderTable, table) == tableError, "a restored sender table is not the one built");

  const ops::DraftSelector selector(vocabulary);
  for (const std::vector<uint32_t> &anchors : {std::vector<uint32_t>{7}, std::vector<uint32_t>{0, 63, 21}}) {
    const uint32_t lanes = static_cast<uint32_t>(anchors.size()), rows = lanes * kRows;
    const uint32_t positions = lanes * SPLASH_DRAFT_PROPOSAL_TOKENS;
    const uint32_t senders = rows * SPLASH_DRAFT_CANDIDATES;
    const uint64_t storage = std::max<uint64_t>(64, rows);
    ops::LinearScratchSize size;
    for (const ops::ProjectionShape shape :
         {weights.layers[0].bridgeRead.shape(), weights.bridgeCode.shape(), weights.layers[0].bridgeWrite.shape()})
      size.include(linear.scratchSize(shape, rows));
    size.include(linear.scratchSize(weights.bridgeSender.shape(), senders));
    size.include(linear.scratchSize(weights.layers[last].bridgeWrite.shape(), senders));
    const ops::LinearScratch linearScratch{
        scratch(backend, size.input, "input"), scratch(backend, size.sums, "sums"),
        scratch(backend, size.partials, "partials"), scratch(backend, size.counters, "counters"),
        scratch(backend, size.rotated, "rotated")};
    std::memset(linearScratch.counters.contents(), 0, linearScratch.counters.sizeBytes());
    const Values raw = randomValues(random, uint64_t{rows} * hidden, 3.0F);
    const model::DFlashBridgeBuffers bridge{
        .raw = upload(backend, raw.values, "raw"),
        .output = scratch(backend, storage * hidden * 2, "output"),
        .normalized = scratch(backend, storage * hidden * 2, "normalized"),
        .rms = scratch(backend, storage * 4, "rms"),
        .codes = scratch(backend, storage * kCode * 2, "codes"),
        .packed = scratch(backend, storage * 3 * kRank * 2, "packed"),
        .message = scratch(backend, storage * kRank * 2, "message"),
        .written = scratch(backend, storage * hidden * 2, "written"),
        .scratch = linearScratch};
    {
      CommandGraph graph;
      model::addDraftBridge(graph, weights, last, linear, bridge, anchors);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    }
    // The unary scores: the head's logits of the bridge's outputs through
    // the final norm.
    const std::vector<float> normalized = finalNorm(readBf16(bridge.output, uint64_t{rows} * hidden), norm, hidden);
    std::vector<float> logits(uint64_t{rows} * vocabulary);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t token = 0; token < vocabulary; ++token) {
        double sum = 0.0;
        for (uint32_t i = 0; i < hidden; ++i)
          sum += double(normalized[uint64_t{r} * hidden + i]) * headValues.values[uint64_t{token} * hidden + i];
        logits[uint64_t{r} * vocabulary + token] = static_cast<float>(sum);
      }
    MetalBuffer logitsBuffer = scratch(backend, logits.size() * sizeof(float), "logits");
    std::memcpy(logitsBuffer.contents(), logits.data(), logits.size() * sizeof(float));
    const ops::DraftSelectorWorkspace workspace = ops::DraftSelector::workspace(positions);
    const uint64_t block = uint64_t{lanes} * SPLASH_TARGET_VERIFY_ROWS;
    const ops::DraftSelectorBuffers buffers{
        .logits = logitsBuffer,
        .partialIds = scratch(backend, workspace.partialIdsBytes, "partial ids"),
        .partialValues = scratch(backend, workspace.partialValuesBytes, "partial values"),
        .candidates = scratch(backend, workspace.candidatesBytes, "candidates"),
        .unary = scratch(backend, workspace.unaryBytes, "unary"),
        .selectorHidden = {},
        .chainTokens = scratch(backend, uint64_t{lanes} * SPLASH_TREE_CHAIN_TOKENS * 4, "chain tokens"),
        .chainRates = scratch(backend, uint64_t{lanes} * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * 4,
                              "chain rates"),
        .treeTokens = scratch(backend, block * 4, "tree tokens"),
        .trees = scratch(backend, block * sizeof(SplashTreeRow), "trees"),
        .treeScores = scratch(backend, block * 8, "tree scores"),
        .treeSizes = scratch(backend, uint64_t{lanes} * 4, "tree sizes"),
        .treeDraws = scratch(backend, block * SPLASH_TREE_CHILDREN, "tree draws"),
        .treeNext = scratch(backend, block * SPLASH_DRAFT_CANDIDATES * 4, "tree next"),
        .treeCaps = scratch(backend, block * 4, "tree caps")};
    const ops::DraftSenderEdges edges{
        .linear = &linear,
        .scratch = linearScratch,
        .sender = weights.bridgeSender,
        .write = weights.layers[last].bridgeWrite,
        .hidden = hidden,
        .raw = bridge.raw,
        .output = bridge.output,
        .rms = bridge.rms,
        .packed = bridge.packed,
        .message = bridge.message,
        .codebook = weights.bridgeCodebook,
        .gateBias = weights.bridgeGateBias,
        .senderTable = weights.senderTable,
        .senderCodes = scratch(backend, uint64_t{senders} * kCode * 2, "sender codes"),
        .senderValues = scratch(backend, uint64_t{senders} * 2 * kRank * 2, "sender values"),
        .senderMessages = scratch(backend, uint64_t{senders} * kRank * 2, "sender messages"),
        .senderWritten = scratch(backend, uint64_t{senders} * hidden * 2, "sender written")};
    std::vector<ops::DraftTreeLane> trees;
    for (const uint32_t anchor : anchors) trees.push_back({anchor, 3, 0, 1});
    {
      CommandGraph graph;
      selector.add(graph, buffers, edges, {}, vocabulary, trees, 2);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    }
    const auto *candidates = static_cast<const uint32_t *>(buffers.candidates.contents());
    const auto *unary = static_cast<const float *>(buffers.unary.contents());
    const float *edgeTable = static_cast<const float *>(buffers.partialValues.contents()) +
                             uint64_t{positions} * SPLASH_DRAFT_SAMPLING_MOST_SHARDS * SPLASH_DRAFT_CANDIDATES;
    const std::vector<float> packed = readBf16(bridge.packed, uint64_t{rows} * 3 * kRank);
    const double root = std::sqrt(double(kCode));
    double worst = 0.0, squares = 0.0;
    for (uint32_t row = 0; row < positions; ++row) {
      const uint32_t lane = row / SPLASH_DRAFT_PROPOSAL_TOKENS, position = row % SPLASH_DRAFT_PROPOSAL_TOKENS;
      const uint32_t blockRow = lane * kRows + position + 1;
      const float *own = raw.values.data() + uint64_t{blockRow} * hidden;
      double rawSquares = 0.0;
      for (uint32_t i = 0; i < hidden; ++i) rawSquares += double(own[i]) * own[i];
      const double rms = std::sqrt(std::max(rawSquares / hidden, 1.1754943508222875e-38));
      for (uint32_t sender = 0; sender < SPLASH_DRAFT_CANDIDATES; ++sender) {
        const uint32_t token = position == 0 ? anchors[lane]
                                             : candidates[(row - 1) * SPLASH_DRAFT_CANDIDATES + sender];
        const float *code = w.codebook.values.data() + uint64_t{token} * kCode;
        std::vector<double> message(kRank);
        for (uint32_t j = 0; j < kRank; ++j) {
          double p = 0.0, v = 0.0;
          for (uint32_t i = 0; i < kCode; ++i) {
            p += double(w.predecessorGate.values[uint64_t{j} * kCode + i]) * root * code[i];
            v += double(w.previous.values[uint64_t{j} * kCode + i]) * root * code[i];
          }
          const double q = packed[uint64_t{blockRow} * 3 * kRank + j];
          message[j] = v / (1.0 + std::exp(-(q + p + w.gateBias.values[j])));
        }
        std::vector<double> refined(hidden);
        double refinedSquares = 0.0;
        for (uint32_t i = 0; i < hidden; ++i) {
          double sum = 0.0;
          for (uint32_t j = 0; j < kRank; ++j) sum += double(write[uint64_t{i} * kRank + j]) * message[j];
          refined[i] = own[i] + rms * sum;
          refinedSquares += refined[i] * refined[i];
        }
        const double n = std::sqrt(refinedSquares / hidden + double(SPLASH_RMS_EPSILON));
        for (uint32_t c = 0; c < SPLASH_DRAFT_CANDIDATES; ++c) {
          const uint32_t candidate = candidates[row * SPLASH_DRAFT_CANDIDATES + c];
          require(candidate < vocabulary &&
                      unary[row * SPLASH_DRAFT_CANDIDATES + c] == logits[uint64_t{blockRow} * vocabulary + candidate],
                  "a DSpine candidate's unary score is not its logit");
          double score = 0.0;
          for (uint32_t i = 0; i < hidden; ++i)
            score += refined[i] / n * norm[i] * headValues.values[uint64_t{candidate} * hidden + i];
          const double expected = score - logits[uint64_t{blockRow} * vocabulary + candidate];
          const double actual = edgeTable[(uint64_t{row} * SPLASH_DRAFT_CANDIDATES + sender) * SPLASH_DRAFT_CANDIDATES + c];
          require(std::isfinite(actual), "a DSpine edge is not finite");
          worst = std::max(worst, std::fabs(actual - expected));
          squares += expected * expected;
        }
      }
    }
    const double error = worst / std::sqrt(squares / (double(positions) * 256) + 1e-30);
    std::cout << "lanes " << lanes << ": edges " << error << " of their RMS\n";
    require(error <= 0.1, "the DSpine edges are not the reference's sampled table less the unary scores");
  }
}

void checkBridge(MetalBackend &backend) {
  const model::DFlashDraftLayout l = layout();
  const uint32_t hidden = l.hiddenSize, layers = l.layers, vocabulary = l.vocabularySize;
  std::mt19937 random(0xd5a1e);
  BridgeWeights w;
  w.earlyRead = randomValues(random, uint64_t{layers - 1} * kCode * hidden, 0.12F);
  w.read = randomValues(random, uint64_t{kCode} * hidden, 0.12F);
  w.write = randomValues(random, uint64_t{layers} * hidden * kRank, 0.08F);
  w.gate = randomValues(random, uint64_t{kRank} * kCode, 0.06F);
  w.predecessorGate = randomValues(random, uint64_t{kRank} * kCode, 0.06F);
  w.previous = randomValues(random, uint64_t{kRank} * kCode, 0.06F);
  w.gateBias = randomValues(random, kRank, 0.5F);
  w.codebook = randomValues(random, uint64_t{vocabulary} * kCode, 1.0F);
  Values norm = randomValues(random, hidden, 0.5F);
  for (uint32_t i = 0; i < hidden; ++i) {
    const uint16_t bits = floatToBf16(1.0F + norm.values[i]);
    norm.values[i] = bf16ToFloat(bits);
    std::memcpy(norm.bytes.data() + uint64_t{i} * 2, &bits, 2);
  }
  std::vector<splash::test::SyntheticTensor> tensors = splash::test::draftTensors(l);
  const std::string bridge = "selected_prefix_bridge.";
  for (splash::test::SyntheticTensor &tensor : tensors) {
    const auto set = [&](const std::string &name, const Values &values) {
      if (tensor.name == bridge + name) tensor.data = values.bytes;
    };
    set("early_read_weights", w.earlyRead);
    set("read_weight", w.read);
    set("feature_write_weights", w.write);
    set("gate.weight", w.gate);
    set("predecessor_gate.weight", w.predecessorGate);
    set("prev.weight", w.previous);
    set("gate.bias", w.gateBias);
    set("codebook", w.codebook);
    if (tensor.name == "norm.weight") tensor.data = norm.bytes;
  }
  const splash::test::TemporaryDirectory directory("splash-draft-bridge");
  splash::test::writeSyntheticShard(directory.path() / "model.safetensors", tensors);
  model::WeightImages images(backend, "bridge");
  model::DraftCheckpointLoader loader(backend, images, directory.path(), l);
  const model::DFlashDraftWeights weights = model::loadDFlashDraftWeights(backend, loader, l);
  const ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::On);
  const ops::Linear &linear = operators.draftLinear();

  for (const std::vector<uint32_t> &anchors : {std::vector<uint32_t>{7}, std::vector<uint32_t>{0, 63, 21}}) {
    const uint32_t lanes = static_cast<uint32_t>(anchors.size()), rows = lanes * kRows;
    // Storage for the most rows any plan of these binds.
    const uint64_t storage = std::max<uint64_t>(64, rows);
    ops::LinearScratchSize size;
    for (const ops::ProjectionShape shape :
         {weights.layers[0].bridgeRead.shape(), weights.bridgeCode.shape(), weights.layers[0].bridgeWrite.shape()})
      size.include(linear.scratchSize(shape, rows));
    for (uint32_t layer = 0; layer < layers; ++layer) {
      const Values raw = randomValues(random, uint64_t{rows} * hidden, 3.0F);
      const model::DFlashBridgeBuffers buffers{
          .raw = upload(backend, raw.values, "raw"),
          .output = scratch(backend, storage * hidden * 2, "output"),
          .normalized = scratch(backend, storage * hidden * 2, "normalized"),
          .rms = scratch(backend, storage * 4, "rms"),
          .codes = scratch(backend, storage * kCode * 2, "codes"),
          .packed = scratch(backend, storage * 3 * kRank * 2, "packed"),
          .message = scratch(backend, storage * kRank * 2, "message"),
          .written = scratch(backend, storage * hidden * 2, "written"),
          .scratch = {scratch(backend, size.input, "input"), scratch(backend, size.sums, "sums"),
                      scratch(backend, size.partials, "partials"), scratch(backend, size.counters, "counters"),
                      scratch(backend, size.rotated, "rotated")}};
      std::memset(buffers.scratch.counters.contents(), 0, buffers.scratch.counters.sizeBytes());
      CommandGraph graph;
      model::addDraftBridge(graph, weights, layer, linear, buffers, anchors);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const Written expected = reference(w, l, layer, raw.values, anchors);
      const double message = relativeError(buffers.message, expected.message);
      const double output = relativeError(buffers.output, expected.output, raw.values);
      std::cout << "lanes " << lanes << " layer " << layer << ": message " << message << ", output " << output
                << " of the RMS of what the bridge wrote\n";
      require(message <= 0.05 && output <= 0.1, "the bridge's write is not the reference's");
      // An anchor row is left as it was.
      const auto *out = static_cast<const uint16_t *>(buffers.output.contents());
      for (uint32_t lane = 0; lane < lanes; ++lane)
        require(std::equal(raw.bytes.begin() + uint64_t{lane} * kRows * hidden * 2,
                           raw.bytes.begin() + (uint64_t{lane} * kRows * hidden + hidden) * 2,
                           reinterpret_cast<const uint8_t *>(out + uint64_t{lane} * kRows * hidden)),
                "the bridge changed an anchor row");
    }
  }
  checkSenderEdges(backend, operators, weights, w, norm.values, random);
}

} // namespace

// A DSpine draft's norms round each normalized value to bf16 before they
// weight it (ops::NormWeights::roundsNormalized), on each path of addRms: the
// staged rows, the streamed and chunked rows, and the rows that also write a
// table. With a weight of 1.0546875 every value is the rounded reference's,
// up to a tie the fp32 reduction breaks the other way (at most 1 in 1,000),
// while some differ from the unrounded one's.
void checkRoundedNorm(MetalBackend &backend) {
  std::mt19937 random(11);
  struct Case final {
    uint32_t rows, width;
    ops::LinearInput layout;
  };
  for (const Case c : {Case{8, 64, ops::LinearInput::Plain}, Case{128, 256, ops::LinearInput::Plain},
                       Case{8, 5120, ops::LinearInput::Plain}, Case{8, 5120, ops::LinearInput::Table16}}) {
    const uint64_t count = uint64_t{c.rows} * c.width;
    const Values input = randomValues(random, count, 2.0F);
    const std::vector<float> weight(c.width, 1.0546875F);
    ops::NormWeights norm{upload(backend, weight, "norm weight")};
    norm.roundsNormalized = true;
    const MetalBuffer rows = upload(backend, input.values, "norm input");
    const MetalBuffer output = scratch(backend, count * 2, "norm output");
    ops::LinearScratch tables{};
    if (c.layout != ops::LinearInput::Plain) {
      tables.input = scratch(backend, ops::tableBytes(c.width, uint64_t{ops::tableTiles(c.rows)} * GGUF_TABLE16_ROWS),
                             "norm table");
      tables.sums = scratch(backend, ops::tableSumsBytes(c.layout, c.width, c.rows), "norm table sums");
    }
    CommandGraph graph;
    static_cast<void>(ops::Normalization::addRms(graph, rows, norm, output, c.width, c.rows, tables, c.layout));
    require(graph.dispatches().back().pipelineName.ends_with("_rounded"), "a rounded norm ran an unrounded kernel");
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const std::vector<float> got = readBf16(output, count);
    uint64_t missed = 0, unrounded = 0;
    for (uint32_t r = 0; r < c.rows; ++r) {
      double squares = 0.0;
      for (uint32_t i = 0; i < c.width; ++i) squares += double(input.values[uint64_t{r} * c.width + i]) * input.values[uint64_t{r} * c.width + i];
      const double inverse = 1.0 / std::sqrt(squares / c.width + double(SPLASH_RMS_EPSILON));
      for (uint32_t i = 0; i < c.width; ++i) {
        const uint64_t at = uint64_t{r} * c.width + i;
        const double normalized = input.values[at] * inverse;
        missed += got[at] != roundBf16(double(roundBf16(normalized)) * weight[i]);
        unrounded += got[at] != roundBf16(normalized * weight[i]);
      }
    }
    std::cout << "rounded norm " << c.rows << " x " << c.width << ": " << missed << " off the rounded reference, "
              << unrounded << " off the unrounded one, of " << count << "\n";
    require(missed * 1000 <= count, "a rounded norm weighted its values before it rounded them");
    require(unrounded > missed, "a rounded norm's values are the unrounded norm's");
  }
}

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: draft-bridge METALLIB");
    MetalBackend backend(argv[1]);
    checkRoundedNorm(backend);
    checkBridge(backend);
    std::cout << "draft_bridge_metal_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft_bridge_metal_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
