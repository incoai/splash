// A DSpine draft's code bridge (model::addDraftBridge, ops::DraftBridge)
// against a CPU port of its release's reference, from a synthetic DSpine
// checkpoint of random bridge weights loaded as Splash loads a release: each
// layer's write of each block row's output, from its predecessor's code, and
// the messages the write projects. A reference that read another layer's
// read or write weights, or the code projection's three parts in another
// order, misses by far more than the tolerance.
//
// Then, on the same draft and a random Q8_0 head, a target's quantized head,
// its sender table (model::DraftSenderTable), released and restored as the
// engine does while idle, and the exact-sender edges of its proposals
// (ops::DraftSelector with ops::DraftSenderEdges) over the head's logits as
// a draft step computes them, against the reference's scores: each
// candidate's score after the last write redone with each predecessor
// candidate, in fp64, less its unary score. Two candidates closer than the
// head's bf16 activations rank as those activations do (checkCloseRanking),
// and the draft's norms round before they weight (checkRoundedNorm).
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

// The reference's write after layer `layer`, its rounding points the
// reference's: the messages and the output rows.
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

// A random Q8_0 head of `outputs` x `inputs`, a target's quantized head as
// its GGUF image stores it (an F16 scale of 2^-10 to 2^-9 and 32 int8 codes
// a block), and its values, each exact in fp32.
struct QuantizedHead final {
  ops::Projection projection;
  std::vector<float> values;
};
QuantizedHead quantizedHead(MetalBackend &backend, std::mt19937 &random, uint32_t outputs, uint32_t inputs) {
  const uint32_t groups = inputs / 32;
  MetalBuffer plane0 = scratch(backend, uint64_t{outputs} * inputs, "head codes");
  MetalBuffer meta = scratch(backend, uint64_t{outputs} * groups * 2, "head scales");
  std::uniform_int_distribution<int> code(-127, 127);
  std::uniform_real_distribution<float> exponent(-10.0F, -9.0F);
  std::vector<float> values(uint64_t{outputs} * inputs);
  for (uint32_t n = 0; n < outputs; ++n)
    for (uint32_t g = 0; g < groups; ++g) {
      const _Float16 d = static_cast<_Float16>(std::exp2(exponent(random)));
      const uint64_t record = quant_tile_index(n, g, groups);
      std::memcpy(static_cast<uint8_t *>(meta.contents()) + record * 2, &d, 2);
      for (uint32_t e = 0; e < 32; ++e) {
        const int q = code(random);
        static_cast<int8_t *>(plane0.contents())[record * 32 + quant_slot(e)] = static_cast<int8_t>(q);
        values[uint64_t{n} * inputs + g * 32 + e] = static_cast<float>(d) * static_cast<float>(q);
      }
    }
  ops::Projection projection(outputs, inputs,
                             ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_Q80, outputs, inputs, plane0,
                                                                              {}, meta)}});
  projection.destination = ops::FloatOutput::Float32;
  return {std::move(projection), std::move(values)};
}

// The head's fp32 logits of `rows` rows of `hidden` through the final norm,
// as a draft step computes them (DFlashDraft::addDecode): the norm on the
// draft's weights, then the head on the target's decode plans.
MetalBuffer headLogits(MetalBackend &backend, const ops::ExecutionPlans &operators, const ops::NormWeights &norm,
                       const ops::Projection &head, const MetalBuffer &hidden, uint32_t rows) {
  const ops::Linear &target = operators.decodeLinear();
  const ops::LinearPlan plan = target.plan(head, rows);
  const ops::LinearScratchSize size = target.scratchSize(head.shape(), rows);
  const ops::LinearScratch headScratch{scratch(backend, size.input, "head input"), scratch(backend, size.sums, "head sums"),
                                       scratch(backend, size.partials, "head partials"),
                                       scratch(backend, size.counters, "head counters"),
                                       scratch(backend, size.rotated, "head rotated")};
  std::memset(headScratch.counters.contents(), 0, headScratch.counters.sizeBytes());
  const uint64_t storage = std::max<uint64_t>(64, rows);
  const MetalBuffer normalized = scratch(backend, storage * head.inputSize * 2, "final hidden");
  const MetalBuffer logits = scratch(backend, storage * head.outputSize * 4, "logits");
  CommandGraph graph;
  const ops::PreparedInput prepared = ops::Normalization::addRms(graph, hidden, norm, normalized, head.inputSize, rows,
                                                                 headScratch, plan.input());
  static_cast<void>(target.add(
      graph, {.input = normalized, .output = logits, .scratch = headScratch, .prepared = prepared}, head, plan));
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  return logits;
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

// The sender table, against each token's head row through the final norm's
// weight and the last write, and the exact-sender edges of each proposal row
// of a step of `anchors`, against the reference's scores of the candidates
// the selector kept.
void checkSenderEdges(MetalBackend &backend, const ops::ExecutionPlans &operators, model::DFlashDraftWeights weights,
                      const BridgeWeights &w, std::span<const float> norm, std::mt19937 &random) {
  const model::DFlashDraftLayout &l = weights.layout;
  const uint32_t hidden = l.hiddenSize, vocabulary = l.vocabularySize, last = l.layers - 1;
  const ops::Linear &linear = operators.draftLinear();
  const QuantizedHead quantized = quantizedHead(backend, random, vocabulary, hidden);
  // A copy the sender table reads, which a check below breaks for a while.
  ops::Projection head = quantized.projection;
  const std::vector<float> &headValues = quantized.values;
  weights.senderTable = scratch(backend, uint64_t{vocabulary} * kRank * 2, "sender table");
  model::DraftSenderTable senderTable(backend, operators, weights, head);
  const float *write = w.writeOf(last, hidden);
  // Each entry is its fp64 sum rounded to bf16, within a step of bf16 of
  // its magnitude and what the Q8_0 head's half activations move it: each
  // term by at most 2^-11 of its magnitude.
  std::vector<double> table(uint64_t{vocabulary} * kRank), magnitudes(table.size());
  for (uint32_t token = 0; token < vocabulary; ++token)
    for (uint32_t j = 0; j < kRank; ++j) {
      double sum = 0.0, magnitude = 0.0;
      for (uint32_t i = 0; i < hidden; ++i) {
        const double term = double(roundBf16(double(write[uint64_t{i} * kRank + j]) * norm[i])) *
                            headValues[uint64_t{token} * hidden + i];
        sum += term;
        magnitude += std::fabs(term);
      }
      table[uint64_t{token} * kRank + j] = sum;
      magnitudes[uint64_t{token} * kRank + j] = magnitude;
    }
  const auto tableSteps = [&] {
    const std::vector<float> got = readBf16(weights.senderTable, table.size());
    double steps = 0.0;
    for (size_t i = 0; i < table.size(); ++i) {
      const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(table[i]), 1e-30)) - 7) +
                          std::ldexp(magnitudes[i], -11);
      steps = std::max(steps, std::fabs(got[i] - table[i]) / step);
    }
    return steps;
  };
  const double tableError = tableSteps();
  std::cout << "sender table: within " << tableError << " bf16 steps of fp64\n";
  require(tableError <= 1.0, "the sender table is not the head through the final norm and the last write");

  // Released while idle, the table gives its memory back with its build's
  // buffers; a restore whose admission refuses leaves it released, as does
  // one whose build fails after its memory came back, which gives that memory
  // back; and one admitted for exactly what the release gave builds it again.
  const uint64_t held = backend.memoryStats().allocatedBytes;
  senderTable.release();
  const uint64_t releasedBytes = backend.memoryStats().allocatedBytes;
  require(senderTable.released() && !weights.senderTable.contents() &&
              held - releasedBytes ==
                  weights.senderTable.sizeBytes() + model::senderTableBuildBytes(operators, weights.layout, head.shape()),
          "a released sender table kept its memory or its build's");
  bool threw = false;
  try {
    static_cast<void>(senderTable.restore([](uint64_t, const std::function<void()> &) {
      return splash::metal::AllocationResult{splash::metal::AllocationFailure::EngineBudget};
    }));
  } catch (const splash::metal::MetalAllocationError &) {
    threw = true;
  }
  require(threw && senderTable.released(), "a sender table restored past a refused admission");
  const auto admitAll = [](uint64_t, const std::function<void()> &operation) {
    operation();
    return splash::metal::AllocationResult{};
  };
  head.outputSize += 1;
  threw = false;
  try {
    static_cast<void>(senderTable.restore(admitAll));
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  head.outputSize -= 1;
  require(threw && senderTable.released() && backend.memoryStats().allocatedBytes == releasedBytes,
          "a sender table whose build failed kept the memory its restore took back");
  uint64_t admitted = 0;
  require(senderTable.restore([&](uint64_t bytes, const std::function<void()> &operation) {
    admitted += bytes;
    operation();
    return splash::metal::AllocationResult{};
  }) && !senderTable.released(), "a sender table did not come back in one restore");
  require(admitted == held - releasedBytes && backend.memoryStats().allocatedBytes == held,
          "a sender table's restore did not take back exactly what its release gave");
  require(tableSteps() == tableError, "a restored sender table is not the one built");

  const ops::DraftSelector selector(vocabulary);
  for (const std::vector<uint32_t> &anchors : {std::vector<uint32_t>{7}, std::vector<uint32_t>{0, 63, 21}}) {
    const uint32_t lanes = static_cast<uint32_t>(anchors.size()), rows = lanes * kRows;
    const uint32_t positions = lanes * SPLASH_DRAFT_PROPOSAL_TOKENS;
    // Each proposal row's senders, stored in the rows their plans store.
    const uint32_t senders = positions * SPLASH_DRAFT_CANDIDATES;
    const uint64_t senderStorage = std::max(linear.storageRows(senders, weights.bridgeSender.shape()),
                                            linear.storageRows(senders, weights.layers[last].bridgeWrite.shape()));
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
    // the final norm, as a draft step computes them.
    const MetalBuffer logitsBuffer = headLogits(backend, operators, weights.finalNorm, head, bridge.output, rows);
    const auto *logits = static_cast<const float *>(logitsBuffer.contents());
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
        .senderCodes = scratch(backend, senderStorage * kCode * 2, "sender codes"),
        .senderValues = scratch(backend, senderStorage * 2 * kRank * 2, "sender values"),
        .senderMessages = scratch(backend, senderStorage * kRank * 2, "sender messages"),
        .senderWritten = scratch(backend, senderStorage * hidden * 2, "sender written")};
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
    double worst = 0.0, squares = 0.0, widestFlip = 0.0;
    uint64_t pairs = 0, flips = 0;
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
        std::array<double, SPLASH_DRAFT_CANDIDATES> splashScores{}, referenceScores{};
        for (uint32_t c = 0; c < SPLASH_DRAFT_CANDIDATES; ++c) {
          const uint32_t candidate = candidates[row * SPLASH_DRAFT_CANDIDATES + c];
          require(candidate < vocabulary &&
                      unary[row * SPLASH_DRAFT_CANDIDATES + c] == logits[uint64_t{blockRow} * vocabulary + candidate],
                  "a DSpine candidate's unary score is not its logit");
          double score = 0.0;
          for (uint32_t i = 0; i < hidden; ++i)
            score += refined[i] / n * norm[i] * headValues[uint64_t{candidate} * hidden + i];
          const double expected = score - logits[uint64_t{blockRow} * vocabulary + candidate];
          const double actual = edgeTable[(uint64_t{row} * SPLASH_DRAFT_CANDIDATES + sender) * SPLASH_DRAFT_CANDIDATES + c];
          require(std::isfinite(actual), "a DSpine edge is not finite");
          worst = std::max(worst, std::fabs(actual - expected));
          squares += expected * expected;
          splashScores[c] = logits[uint64_t{blockRow} * vocabulary + candidate] + actual;
          referenceScores[c] = score;
        }
        // The pairs of candidates whose scores rank the other way than the
        // reference's, and the widest of their reference gaps.
        for (uint32_t a = 0; a < SPLASH_DRAFT_CANDIDATES; ++a)
          for (uint32_t b = a + 1; b < SPLASH_DRAFT_CANDIDATES; ++b) {
            ++pairs;
            const double gap = referenceScores[a] - referenceScores[b];
            if ((splashScores[a] - splashScores[b]) * gap >= 0.0) continue;
            ++flips;
            widestFlip = std::max(widestFlip, std::fabs(gap));
          }
      }
    }
    const double rms = std::sqrt(squares / (double(positions) * 256) + 1e-30), error = worst / rms;
    std::cout << "lanes " << lanes << ": edges " << error << " of their RMS; " << flips << " of " << pairs
              << " candidate pairs rank the other way, the widest " << widestFlip / rms << " of the edges' RMS apart\n";
    require(error <= 0.1, "the DSpine edges are not the reference's sampled table less the unary scores");
    require(flips * 100 <= pairs && widestFlip <= 0.2 * rms,
            "DSpine candidates ranked the other way than the reference's more often, or farther apart, than measured");
  }
}

// Two candidates closer than the head's bf16 activations can tell apart rank
// on the head's logits of the final norm's bf16 rows, as every draft score
// does, where the reference's sampled table scores the unrounded rows in
// fp32. With a zero write the edges are zero, so a score is its logit: rows
// of [1, 3] repeated normalize to 0.4472136 and 1.3416408, 0.447265625 and
// 1.34375 in bf16, and head rows [3, 0, 1/512, 0, ...] and [0, 1, 0, ...]
// score 1.342670 and 1.343750 here against the reference's 1.342514 and
// 1.341641, the other order.
void checkCloseRanking(MetalBackend &backend, const ops::ExecutionPlans &operators) {
  constexpr uint32_t width = 64, tokens = 64;
  std::vector<float> rows(width), weight(width, 1.0F), head(uint64_t{tokens} * width, 0.0F);
  for (uint32_t i = 0; i < width; ++i) rows[i] = i % 2 ? 3.0F : 1.0F;
  head[0] = 3.0F;
  head[2] = 1.0F / 512.0F;
  head[width + 1] = 1.0F;
  ops::NormWeights norm{upload(backend, weight, "norm weight")};
  norm.roundsNormalized = true;
  ops::Projection projection(
      tokens, width,
      ops::BlockWeights{{ops::QuantizedSegment::rows(GGUF_FMT_BF16, tokens, width, upload(backend, head, "head"))}});
  projection.destination = ops::FloatOutput::Float32;
  const MetalBuffer logits = headLogits(backend, operators, norm, projection, upload(backend, rows, "rows"), 1);
  const auto *scores = static_cast<const float *>(logits.contents());
  const double inverse = 1.0 / std::sqrt(5.0 + double(SPLASH_RMS_EPSILON));
  const double first = 3.0 * inverse + inverse / 512.0, second = 3.0 * inverse;
  std::cout << "close candidates: " << scores[0] << " < " << scores[1] << " here, " << first << " > " << second
            << " in the reference\n";
  require(std::fabs(scores[0] - 1.34267044) < 1e-6 && scores[1] == 1.34375F && first > second,
          "two close candidates did not score on the head's bf16 activations");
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
  checkCloseRanking(backend, operators);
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
