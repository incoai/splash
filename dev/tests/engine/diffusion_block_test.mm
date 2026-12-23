// diffusion::Block against an fp64 reference of its definition
// (diffusion/Block.hpp), in the shapes its models give it: a denoiser's,
// modulated by the class of each row, on int8 weights with dense attention and
// with SelfAttention in int8 and in bf16, plain, sparse and with an adapter whose
// parts of the outputs read columns of their own; one with LayerNorms and
// neighbours that rotate, whose first rows, a text's and a picture's, run by
// themselves and keep their keys for the others; a text encoder's, causal, with
// shared keys, every dimension of a head rotated and bf16 rows for its int8
// weights, narrow and wider than one simdgroup of the rows' kernel; and a pixel
// decoder's, of heads of 64 whose projections have biases and whose rows attend by
// a plan; and narrow ones of few rows, one among them. By every plan that a GPU may
// have for them (ProductPlan) projections have the same bits. The reference rotates int8
// weights back by the matrix they are stored under, so a transform or an order of
// outputs that differs shows as a wrong sum. Then diffusion::SelfAttention over the
// thousands of rows it is for, up to a request's most, where what a row should come
// out as is known without a sum over all pairs.
//
// With `ane`, the denoisers beside the Neural Engine (diffusion/AneBlock.hpp),
// which takes some of the rows or all, and one that refuses the widest heads, as
// an M3's does. Metal's validation layer wraps the event that orders the two in
// one that the Neural Engine cannot share, so that runs without it.
//
//   diffusion-block METALLIB [ane]
#include "DiffusionReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "diffusion/AneBlock.hpp"
#include "diffusion/Attention.hpp"
#include "diffusion/Block.hpp"
#include "metal/MetalBackend.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace splash::diffusion;
using splash::ane::ProgramInstrumentation;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::Int8Rows;
using splash::test::Matrix;
using splash::test::quantize;
using splash::test::quantizeRotated;
using splash::test::randomBf16;
using splash::test::require;
using splash::test::sharedBuffer;

std::mt19937 random(7);

template <class T, class Values> MetalBuffer upload(MetalBackend &backend, const Values &values) {
  MetalBuffer buffer = sharedBuffer(backend, values.size() * sizeof(T));
  auto *to = static_cast<T *>(buffer.contents());
  for (size_t i = 0; i < values.size(); ++i) to[i] = T(static_cast<float>(values[i]));
  return buffer;
}
ProjectionWeights upload(MetalBackend &backend, const Int8Rows &rows, uint32_t inputs) {
  return {static_cast<uint32_t>(rows.scales.size()), inputs, upload<int8_t>(backend, rows.codes),
          upload<float>(backend, rows.scales), {}};
}
ProjectionWeights upload(MetalBackend &backend, const Matrix &rows, uint32_t inputs) {
  return {static_cast<uint32_t>(rows.size() / inputs), inputs, upload<__bf16>(backend, rows), {}, {}};
}

// A projection as the engine and as the reference compute with it.
struct Projection final {
  ProjectionWeights weights;
  ProjectionAdapter adapter;
  splash::test::ReferenceProjection reference;
};

Projection projection(MetalBackend &backend, uint32_t outputs, uint32_t inputs, bool rotated, bool biased) {
  Projection p;
  Matrix &matrix = p.reference.matrix;
  matrix = randomBf16(random, uint64_t{outputs} * inputs, 1.0 / std::sqrt(double(inputs)));
  p.reference.bias = biased ? randomBf16(random, outputs, 0.1) : Matrix(outputs);
  p.weights = rotated ? upload(backend, quantizeRotated(matrix, inputs), inputs) : upload(backend, matrix, inputs);
  if (biased) p.weights.bias = upload<float>(backend, p.reference.bias);
  return p;
}

// An adapter of rank 64 in each of `parts` equal parts of the outputs, for rows
// of the weights' type or in bf16.
void adapt(MetalBackend &backend, Projection &p, uint32_t parts, bool bf16Rows = false) {
  constexpr uint32_t rank = 64;
  const uint32_t values = (rank * parts + DIFFUSION_TILE_OUTPUTS - 1) / DIFFUSION_TILE_OUTPUTS * DIFFUSION_TILE_OUTPUTS;
  const uint32_t inputs = p.weights.inputs;
  Matrix down = randomBf16(random, uint64_t{values} * inputs, 0.02),
         up = randomBf16(random, uint64_t{p.weights.outputs} * rank, 0.02);
  if (p.weights.quantized() && !bf16Rows) {
    p.adapter.down = upload(backend, quantizeRotated(down, inputs), inputs);
    p.adapter.up = upload(backend, quantize(up, rank), rank);
  } else {
    Matrix stored = down;
    if (p.weights.quantized()) splash::test::rotate(stored);
    p.adapter.down = upload(backend, stored, inputs);
    p.adapter.up = upload(backend, up, rank);
  }
  for (uint32_t part = 0; part < parts; ++part) p.adapter.parts[part] = {part * rank, rank};
  p.reference.adapt(up, down, parts);
}

struct Case final {
  std::string name;
  BlockShape shape;  // one of SelfAttention runs in each arithmetic
  uint32_t rows, classes;
  bool rotated, biased, adapted;
  // The most the updates of a row may differ from the reference's, over
  // their size.
  double tolerance;
  // Where the keys end that each row attends; none: they all attend all.
  std::vector<uint32_t> ends{};
  // The first rows that run by themselves and keep their keys for the others.
  uint32_t before = 0;
  // Which rows attend which, for heads of 64.
  std::vector<AttendingRows> attending{};
  // What the Neural Engine takes, if anything.
  AneShare ane{};
  // The size of the rows that the gates and what they multiply are made of, over
  // that of other cases'.
  double gatedRows = 1.0;
  // The last rows, if they attend sparsely: all of their keys, for which the
  // reference holds (diffusion_sparse_test.mm has the others).
  std::optional<VideoRows> video{};
};

// What SelfAttention computes in on this GPU.
std::vector<Arithmetic> arithmetics(const MetalBackend &backend) {
  if (backend.capabilities().hasMatrixUnits()) return {Arithmetic::Int8, Arithmetic::Bf16};
  return {Arithmetic::Bf16};
}

// The rows of `runs`, one by one.
std::vector<uint32_t> rowsOf(const std::vector<RowRun> &runs) {
  std::vector<uint32_t> rows;
  for (const RowRun &run : runs)
    for (const uint32_t row : splash::test::rowRange(run.row, run.row + run.rows)) rows.push_back(row);
  return rows;
}

// The ends of a text around a picture, rows [first, end) of `rows`, which
// attend each other, and all before them as the text's do.
std::vector<uint32_t> pictureEnds(uint32_t rows, uint32_t first, uint32_t end) {
  std::vector<uint32_t> ends = splash::test::rowRange(1, rows + 1);
  std::fill(ends.begin() + first, ends.begin() + end, end);
  return ends;
}
// The same of a text of 110 rows around a picture, and of rows after it that
// attend each other and all of it.
std::vector<uint32_t> followedEnds(uint32_t rows) {
  std::vector<uint32_t> ends = pictureEnds(rows, 37, 100);
  std::fill(ends.begin() + 110, ends.end(), rows);
  return ends;
}

// Metal gives a wait 5 s from its commit on, which the GPU's own rows may take
// longer than. So before each wait lies a host step, which commits what follows it
// (metal::EventStep), after the signal that begins the run it is for, or with
// nothing for the GPU beside it.
void requireShortWaits(const splash::metal::Command &command, const std::string &name) {
  using splash::metal::EventStep;
  using enum EventStep::Kind;
  size_t waits = 0;
  const EventStep *host = nullptr;
  std::map<std::pair<void *, uint64_t>, const EventStep *> begun;  // the last host step before a signal
  for (const EventStep &step : command.events) {
    if (step.kind == Host) host = &step;
    if (step.kind == Signal) begun[{step.event.nativeHandle(), step.value}] = host;
    if (step.kind != Wait) continue;
    ++waits;
    require(host && (!host->beside || host != begun.at({step.event.nativeHandle(), step.value - 1})),
            name + ": a wait is committed before its run has begun");
  }
  require(waits, name + ": the GPU waits for no run");
}

void run(MetalBackend &backend, const Case &c) {
  const BlockShape &s = c.shape;
  const uint32_t count = c.rows, attended = s.queryHeads * s.headSize;
  Projection heads = projection(backend, (s.queryHeads + 2 * s.keyHeads) * s.headSize, s.hidden, c.rotated, c.biased),
             attention = projection(backend, s.hidden, attended, c.rotated, c.biased),
             gate = projection(backend, 2 * s.feedForward, s.hidden, c.rotated, c.biased),
             feedForward = projection(backend, s.hidden, s.feedForward, c.rotated, c.biased);
  if (c.adapted) {
    adapt(backend, heads, 3, s.bf16Rows);
    adapt(backend, attention, 1, s.bf16Rows);
    adapt(backend, gate, 2, s.bf16Rows);
    adapt(backend, feedForward, 1, s.bf16Rows);
  }
  // Heads of 64 have no norm weights.
  const double normMean = s.headSize == 64 ? 1.0 : 1.5, normDeviation = s.headSize == 64 ? 0.0 : 0.1;
  const Matrix norm1 = randomBf16(random, s.hidden, 0.1, 1.0),
               norm2 = randomBf16(random, s.hidden, 0.1 * c.gatedRows, c.gatedRows),
               queryNorm = randomBf16(random, s.headSize, normDeviation, normMean),
               keyNorm = randomBf16(random, s.headSize, normDeviation, normMean);
  Matrix table = randomBf16(random, uint64_t{c.classes} * DIFFUSION_MODULATION_ROWS * s.hidden, 0.3, 0.2);
  // The feed-forward's shifts are of its rows' size too.
  for (size_t i = 0; i < table.size() && c.gatedRows != 1.0; ++i)
    if (i / s.hidden % DIFFUSION_MODULATION_ROWS == splash::diffusion::kHalfRows)
      table[i] = float(__bf16(float(table[i] * c.gatedRows)));
  const auto updateNorm = [&] { return s.updateNorms ? randomBf16(random, s.hidden, 0.1, 1.0) : Matrix{}; };
  const Matrix updateNorm1 = updateNorm(), updateNorm2 = updateNorm();
  const uint32_t angleWidth = std::max(s.rotary, 1u);
  Matrix residual(uint64_t{count} * s.hidden), angles(uint64_t{count} * angleWidth);
  std::vector<RowClass> classes(count);
  // A LayerNorm's rows have means of their own, which must not show.
  std::normal_distribution<float> normal(0.0f, 2.0f);
  for (uint64_t i = 0; i < residual.size(); ++i)
    residual[i] = normal(random) + (s.centered ? 5.0f * float(i / s.hidden % 3) : 0.0f);
  for (uint32_t r = 0; r < count; ++r) {
    classes[r] = static_cast<RowClass>(r * 7 % 5 % c.classes);
    for (uint32_t i = 0; i < s.rotary / 2; ++i) {
      const double angle = r * std::pow(100.0, -2.0 * i / s.rotary);
      angles[uint64_t{r} * s.rotary + i] = static_cast<float>(std::cos(angle));
      angles[uint64_t{r} * s.rotary + s.rotary / 2 + i] = static_cast<float>(std::sin(angle));
    }
  }

  BlockWeights weights{upload<__bf16>(backend, norm1), upload<__bf16>(backend, norm2),
                       upload<__bf16>(backend, queryNorm), upload<__bf16>(backend, keyNorm),
                       heads.weights, attention.weights, gate.weights, feedForward.weights,
                       s.updateNorms ? upload<__bf16>(backend, updateNorm1) : MetalBuffer{},
                       s.updateNorms ? upload<__bf16>(backend, updateNorm2) : MetalBuffer{}};
  weights.shared = c.ane.updates;
  const BlockAdapters adapters{heads.adapter, attention.adapter, gate.adapter, feedForward.adapter, {}, {}, {}, {}};
  const MetalBuffer modulation = upload<__bf16>(backend, table);
  // The updates of the rows by a block of `shape`.
  const auto updatesBy = [&](const BlockShape &shape) {
    const MetalBuffer updated = upload<float>(backend, residual);
    // A workspace for more than the case, whose rows must not show, but for a
    // video, which it is made for.
    std::optional<AneBlock> ane;
    if (c.ane.updates) {
      ane.emplace(backend, shape, c.adapted ? std::span(&adapters, 1) : std::span<const BlockAdapters>{}, c.ane);
      ane->shareOut(c.rows - c.before, c.rows);
      require(ane->share(c.rows - c.before, c.adapted ? &adapters : nullptr) == c.ane, c.name + ": the Neural Engine takes another share");
    }
    const Block block(backend, shape, c.video ? count : count + 40, c.adapted ? 256 : 0, 1, ane ? &*ane : nullptr,
                      c.video);
    splash::metal::CommandGraph graph;
    // Adds the block over rows [first, end).
    const auto add = [&](uint32_t first, uint32_t end, const KeyRuns &runs) {
      const uint32_t height = end - first;
      const uint64_t rowBytes = s.hidden * sizeof(float);
      const BlockRows rows{
          .rows = height,
          .residual = backend.view(updated, first * rowBytes, height * rowBytes),
          .classes = upload<RowClass>(backend, std::span(classes).subspan(first, height)),
          .angles = upload<float>(backend, std::span(angles).subspan(first * angleWidth, height * angleWidth)),
          .ends = c.ends.empty() || first ? MetalBuffer{} : upload<uint32_t>(backend, std::span(c.ends).first(end)),
          .plan = c.attending.empty() ? AttentionPlan{} : AttentionPlan(backend, c.attending),
          .density = c.video ? 0.9999f : 1.0f};
      block.add(graph, weights, modulation, rows, c.adapted ? &adapters : nullptr, runs);
    };
    if (c.before) {
      const KeyCodes kept(backend, weights.attentionArithmetic, s.keyHeads, c.before);
      add(0, c.before, {.kept = &kept});
      add(c.before, c.rows, {.before = &kept});
    } else {
      add(0, c.rows, {});
    }
    if (ane) requireShortWaits(graph.command(), c.name);
    const uint64_t evaluated = ProgramInstrumentation::evaluations();
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    if (ane) {
      require(ane->succeeded(), c.name + ": the Neural Engine failed");
      require(ProgramInstrumentation::evaluations() - evaluated ==
                  c.ane.heads + c.ane.updates * (c.ane.attention ? 2 : 1),
              c.name + ": the Neural Engine took another share");
    }
    Matrix updates(residual.size());
    const auto *residuals = static_cast<const float *>(updated.contents());
    for (size_t i = 0; i < residual.size(); ++i) updates[i] = residuals[i] - residual[i];
    return updates;
  };

  const splash::test::ReferenceBlock reference{
      norm1, norm2, queryNorm, keyNorm, heads.reference, attention.reference, gate.reference, feedForward.reference,
      updateNorm1, updateNorm2};
  splash::test::ReferenceRows expected{count, residual, classes, angles};
  for (const uint32_t end : c.ends) expected.attended.push_back(splash::test::rowRange(0, end));
  if (!c.attending.empty()) expected.attended.resize(count);
  for (const AttendingRows &group : c.attending)
    for (const uint32_t row : rowsOf(group.queries)) expected.attended[row] = rowsOf(group.keys);
  reference.run(s, table, expected);

  Matrix expectedUpdates(residual.size());
  for (size_t i = 0; i < residual.size(); ++i) expectedUpdates[i] = expected.residual[i] - residual[i];
  const auto check = [&](const std::string &name, const Matrix &updates) {
    const auto [row, error] = splash::test::worstRow(updates, expectedUpdates, s.hidden);
    std::printf("diffusion block %s: updates off by %.4f at most (row %zu, allowed %.3f)\n", name.c_str(), error, row,
                c.tolerance);
    require(error <= c.tolerance, name + ": a row's update differs from the reference's");
  };
  if (!s.selfAttention()) return check(c.name, updatesBy(s));
  for (const Arithmetic arithmetic : arithmetics(backend)) {
    const std::string name = c.name + (arithmetic == Arithmetic::Int8 ? ", int8 attention" : ", bf16 attention");
    weights.attentionArithmetic = arithmetic;
    BlockShape alone = s, mixed = s;
    alone.int8Attention = arithmetic == Arithmetic::Int8;
    alone.bf16Attention = !alone.int8Attention;
    mixed.int8Attention = mixed.bf16Attention = true;
    const Matrix updates = updatesBy(alone);
    check(name, updates);
    require(updatesBy(mixed) == updates, name + ": among blocks that attend in either, the updates are others");
  }
}

// Rows as the Neural Engine leaves them, small numbers and a scale: what the GPU
// adds to a residual, and what it takes for the heads' values.
void takesComputedRows(MetalBackend &backend) {
  constexpr uint32_t kCount = 3, kHeads = 2, kSize = 128, kOutputs = 3 * kHeads * kSize,
                     kStride = kOutputs + DIFFUSION_ANE_ROW_END;
  const auto filled = [&](size_t values, auto value) {
    const MetalBuffer buffer = sharedBuffer(backend, values * sizeof(value));
    std::ranges::fill(std::span(static_cast<decltype(value) *>(buffer.contents()), values), value);
    return buffer;
  };
  const ComputedRows rows{filled(kCount * kStride, __fp16(0)), filled(1, 0u), kOutputs, kCount};
  auto *computed = static_cast<__fp16 *>(rows.values.contents());
  const auto number = [](uint32_t row, uint32_t output) { return float((row + output) % 5) - 2.0f; };
  const auto scale = [](uint32_t row) { return float(row) + 0.5f; };
  for (uint32_t row = 0; row < kCount; ++row) {
    for (uint32_t output = 0; output < kOutputs; ++output) computed[row * kStride + output] = number(row, output);
    computed[row * kStride + kOutputs] = scale(row);
  }
  const MetalBuffer residual = filled(kCount * kOutputs, 1.0f);
  const Modulation modulation{filled(DIFFUSION_MODULATION_ROWS * kOutputs, __bf16(2.0f)), filled(kCount, RowClass{0}),
                              0};
  const Heads heads{.queries = kHeads, .keys = kHeads, .size = kSize, .epsilon = 1e-6f,
                    .queryNorm = filled(kSize, __bf16(1.0f)), .keyNorm = filled(kSize, __bf16(1.0f)),
                    .angles = filled(kSize, 0.0f)};
  const auto tensor = [&] { return filled(kHeads * kCount * kSize, __bf16(0.0f)); };
  const HeadTensors tensors{tensor(), tensor(), tensor(), kCount};
  const auto take = [&] {
    splash::metal::CommandGraph graph;
    addGatedResidual(graph, rows, modulation, residual);
    addHeads(graph, rows, heads, tensors);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    return *static_cast<const uint32_t *>(rows.spoiled.contents()) != 0;
  };
  require(!take(), "finite sums count as spoiled");
  for (uint32_t row = 0; row < kCount; ++row)
    for (uint32_t output = 0; output < kOutputs; ++output) {
      const float sum = number(row, output) * scale(row);
      require(static_cast<const float *>(residual.contents())[row * kOutputs + output] == 1.0f + 2.0f * sum,
              "a computed row's update is another");
      if (const uint32_t value = output - 2 * kHeads * kSize; output >= 2 * kHeads * kSize)
        require(float(static_cast<const __bf16 *>(
                    tensors.values.contents())[(value / kSize * kCount + row) * kSize + value % kSize]) == sum,
                "a computed row's value is another");
    }
  computed[kStride + 7] = std::numeric_limits<float>::infinity();
  require(take(), "a sum that is not finite counts as right");
}

// The most runs that a stage has, of a block whose projections all have updates: the
// Neural Engine takes them all at once, and they come out as the GPU's do.
void takesTheMostRuns(MetalBackend &backend, BlockShape s) {
  constexpr AneShare kMost{20, 20, true};
  constexpr uint32_t kCount = kMost.updates * AneBlock::kMostRows;
  s.rotary = 0;
  s.int8Attention = false, s.bf16Attention = true;  // as any GPU may attend
  const uint32_t attended = s.queryHeads * s.headSize;
  Projection heads = projection(backend, 3 * attended, s.hidden, true, false),
             attention = projection(backend, s.hidden, attended, true, false),
             gate = projection(backend, 2 * s.feedForward, s.hidden, true, false),
             feedForward = projection(backend, s.hidden, s.feedForward, true, false);
  adapt(backend, heads, 3);
  adapt(backend, attention, 1);
  adapt(backend, gate, 2);
  adapt(backend, feedForward, 1);
  const auto ones = [&](size_t count) { return upload<__bf16>(backend, Matrix(count, 1.0)); };
  BlockWeights weights{ones(s.hidden), ones(s.hidden), ones(s.headSize), ones(s.headSize),
                       heads.weights, attention.weights, gate.weights, feedForward.weights, {}, {}};
  weights.shared = true;
  const BlockAdapters adapters{heads.adapter, attention.adapter, gate.adapter, feedForward.adapter, {}, {}, {}, {}};
  const MetalBuffer modulation = splash::diffusion::plainModulation(backend, s.hidden),
                    classes = sharedBuffer(backend, kCount * sizeof(RowClass));
  const Matrix residual = randomBf16(random, size_t{kCount} * s.hidden, 1.0, 0.0);
  // Of the first `count` rows, as a block of their own.
  const auto updates = [&](AneBlock *ane, uint32_t count) {
    const MetalBuffer updated = upload<float>(backend, std::span(residual).first(size_t{count} * s.hidden));
    splash::metal::CommandGraph graph;
    Block(backend, s, count, 256, 1, ane).add(graph, weights, modulation, {count, updated, classes, {}}, &adapters);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    Matrix result(size_t{count} * s.hidden);
    const auto *values = static_cast<const float *>(updated.contents());
    for (size_t i = 0; i < result.size(); ++i) result[i] = values[i] - residual[i];
    return result;
  };
  AneBlock ane(backend, s, std::span(&adapters, 1), kMost);
  ane.shareOut(kCount, kCount);
  require(ane.share(kCount, &adapters) == kMost, "the Neural Engine takes fewer runs than it may");
  const Matrix beside = updates(&ane, kCount);
  require(ane.succeeded(), "the Neural Engine does not take as many runs as it may");
  const auto [row, error] = splash::test::worstRow(beside, updates(nullptr, kCount), s.hidden);
  std::printf("diffusion block of %u runs on the Neural Engine: updates off the GPU's by %.4f at most (row %zu)\n",
              kMost.updates, error, row);
  require(error <= 0.04, "as many runs as it may take come out as others than the GPU's");

  // Blocks of other rows have runs of their own, which one Neural Engine's block goes
  // between.
  static_assert(AneBlock::runRows(4096) == 1024 && AneBlock::runRows(3072) == 1024 && AneBlock::runRows(3071) == 512 &&
                AneBlock::runRows(1536) == 512 && AneBlock::runRows(1535) == 256 && AneBlock::runRows(1) == 256);
  AneBlock sizes(backend, s, std::span(&adapters, 1), AneShare{1, 1, true});
  for (const uint32_t count : {3072u, 1024u, 1536u, 1024u, 3072u}) {
    sizes.shareOut(count, count);
    require(sizes.share(count, &adapters) == AneShare{1, 1, true}, "no share of " + std::to_string(count) + " rows");
    const double off = splash::test::worstRow(updates(&sizes, count), updates(nullptr, count), s.hidden).error;
    require(sizes.succeeded() && off <= 0.04,
            std::to_string(count) + " rows come out otherwise beside the Neural Engine, by " + std::to_string(off));
  }
}

// A run that does not come out right leaves the blocks after it to the GPU.
void failsOnTheNeuralEngine(MetalBackend &backend, const BlockShape &s) {
  constexpr uint32_t kRows = 3 * AneBlock::kMostRows;
  AneBlock ane(backend, s, {}, AneShare{1, 1, true});
  ane.shareOut(kRows, kRows);
  require(ane.share(kRows).updates == 1, "the Neural Engine took no rows");
  const Projection gate = projection(backend, 2 * s.feedForward, s.hidden, true, false),
                   feedForward = projection(backend, s.hidden, s.feedForward, true, false);
  BlockWeights weights;
  weights.gate = gate.weights;
  weights.feedForward = feedForward.weights;
  constexpr auto kStage = AneBlock::Stage::FeedForward;
  const ProjectionRows rows = ane.rows(kStage, 0);
  std::memset(rows.values.contents(), 127, rows.values.sizeBytes());
  // Gated values of these rows overflow.
  std::ranges::fill(std::span(static_cast<__fp16 *>(rows.scales.contents()), AneBlock::kMostRows), __fp16(60000));
  const MetalBuffer residual = sharedBuffer(backend, uint64_t{AneBlock::kMostRows} * s.hidden * sizeof(float)),
                    classes = sharedBuffer(backend, AneBlock::kMostRows * sizeof(RowClass)),
                    modulation = sharedBuffer(backend, uint64_t{DIFFUSION_MODULATION_ROWS} * s.hidden * 2);
  splash::metal::CommandGraph graph;
  ane.start(graph, kStage, 0, weights, nullptr);
  addGatedResidual(graph, ane.finish(graph, kStage, 0, AneBlock::kMostRows), {modulation, classes, 0}, residual);
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  require(!ane.succeeded(), "a sum that is not finite went unseen");
  require(!ane.share(kRows).updates && ane.succeeded(),
          "a failure does not leave the blocks to the GPU");
}

// A Neural Engine that refuses the heads as too wide takes the rest of a block. It
// is asked for them again, as it may refuse them only now and then, until it has
// refused them twice in a row.
void takesNoRefusedHeads(MetalBackend &backend, BlockShape s) {
  s.queryHeads = s.keyHeads = 44;
  const splash::test::TemporaryDirectory cache("diffusion-block");
  ProgramInstrumentation::keepIn(cache.path());
  const auto takesHeads = [&](bool refused) {
    if (refused) ProgramInstrumentation::arm({.construction = true});
    AneBlock ane(backend, s, {}, AneShare{1, 1, true});
    ane.shareOut(AneBlock::kMostRows, AneBlock::kMostRows);
    return ane.share(AneBlock::kMostRows).heads == 1;
  };
  for (uint32_t time = 0; time < 2; ++time) {
    require(!takesHeads(true), "heads that were refused are taken");
    require(takesHeads(false), "heads that were not refused twice in a row are not asked for again");
  }
  require(!takesHeads(true) && !takesHeads(true), "heads that were refused twice in a row are taken");
  require(!takesHeads(false), "heads that were refused twice in a row are asked for again");
  run(backend, {.name = "denoiser whose heads the Neural Engine refuses", .shape = s, .rows = 150, .classes = 3,
                .rotated = true, .tolerance = 0.03, .ane = {0, 1, true}});
  ProgramInstrumentation::keepIn({});
}

// SelfAttention of one head, of one plane or two, whose rows, and the keys
// before them if any, are more than a sum over all pairs takes.
constexpr double kBf16Tolerance = 0.005;

struct Attended final {
  std::string name;
  uint32_t rows, before;
  double tolerance;  // in int8; kBf16Tolerance in bf16
  // The scores of the first key before the rows', of the others there, of the
  // rows' first key and of the others, the same for every row, so that all come
  // out as one mean of the values. Without them each row attends itself alone,
  // so that its output is its own value, which every other row that a share is
  // wrongly given to pulls away.
  struct Scores final {
    double firstBefore = 0.0, before = 0.0, first = 0.0, others = 0.0;
    // Whether every second key scores 40 less, and the values are 1 or, of
    // those keys, -1: no sums over as many keys are larger.
    bool halved = false;
  };
  std::optional<Scores> scores{};
  uint32_t planes = 1;
};

void attend(MetalBackend &backend, const Attended &c, Arithmetic arithmetic) {
  const uint32_t dimensions = 128 * c.planes;
  const auto padded = [](uint32_t rows) { return (rows + 127) / 128 * 128; };
  struct Tensors final {
    MetalBuffer queries, keys, values;
  };
  // Dimension i of a row of `rows`, whose planes lie one after another.
  const auto at = [&](const MetalBuffer &buffer, uint32_t rows, uint32_t row, uint32_t i) -> __bf16 & {
    return static_cast<__bf16 *>(buffer.contents())[(uint64_t{i / 128} * padded(rows) + row) * 128 + i % 128];
  };
  const Attended::Scores scores = c.scores.value_or(Attended::Scores{});
  std::normal_distribution<float> normal;
  // The mean of the values by their shares, where every row attends alike.
  std::vector<double> mean(dimensions);
  double total = 0.0;
  const auto fill = [&](uint32_t rows, double firstScore, double score) {
    const auto tensor = [&] { return sharedBuffer(backend, uint64_t{padded(rows)} * dimensions * 2); };
    const Tensors t{tensor(), tensor(), tensor()};
    for (uint32_t row = 0; row < rows; ++row) {
      const bool less = scores.halved && row % 2;
      const double alike = (row ? score : firstScore) - (less ? 40.0 : 0.0), share = std::exp(alike);
      total += share;
      for (uint32_t i = 0; i < dimensions; ++i) {
        const float sign = i % 2 ? 1.0f : -1.0f,
                    key = c.scores ? sign * float(alike / std::sqrt(dimensions)) : 2.0f * normal(random);
        at(t.queries, rows, row, i) = __bf16(c.scores ? sign : key);
        at(t.keys, rows, row, i) = __bf16(key);
        // Of a mean that shares which add up to more or less than one would move.
        at(t.values, rows, row, i) = __bf16(!scores.halved ? 1.0f + normal(random) : less ? -1.0f : 1.0f);
        mean[i] += static_cast<float>(at(t.values, rows, row, i)) * share;
      }
    }
    return t;
  };
  const SelfAttention attention(backend, arithmetic, 1, padded(c.rows), c.planes);
  // The first rows, which are enough to ask for what they attend.
  const uint32_t attending = std::min(c.rows, 8'056u);
  const MetalBuffer output = sharedBuffer(backend, uint64_t{attending} * dimensions * 2);
  splash::metal::CommandGraph graph;
  const auto add = [&](const Tensors &t, uint32_t rows, const KeyRuns &runs) {
    const HeadTensors heads{t.queries, t.keys, t.values, padded(rows)};
    attention.addCodes(graph, heads, rows, runs);
    attention.addAttended(graph, heads, 0, std::min(rows, attending), output, rows, {}, runs);
  };
  KeyCodes before;
  if (c.before) {
    before = KeyCodes(backend, arithmetic, c.planes, c.before);
    add(fill(c.before, scores.firstBefore, scores.before), c.before, {.kept = &before});
  }
  const Tensors t = fill(c.rows, scores.first, scores.others);
  add(t, c.rows, {.before = c.before ? &before : nullptr});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  const bool int8 = arithmetic == Arithmetic::Int8;
  // Over the size of a value.
  double worst = 0.0;
  for (uint32_t row = 0; row < attending && !std::isnan(worst); ++row) {
    double error = 0.0;
    for (uint32_t i = 0; i < dimensions; ++i) {
      const double expected =
          c.scores ? mean[i] / total : double(static_cast<float>(at(t.values, c.rows, row, i)));
      const auto *attended = static_cast<const __bf16 *>(output.contents()) + uint64_t{row} * dimensions;
      error += std::pow(static_cast<float>(attended[i]) - expected, 2);
    }
    if (const double relative = std::sqrt(error / dimensions); !(relative <= worst)) worst = relative;
  }
  const std::string name = std::to_string(c.rows) + " rows, " + (c.planes > 1 ? "heads of 256, " : "") +
                           (c.before ? std::to_string(c.before) + " keys before them, " : "") + c.name +
                           (int8 ? ", in int8" : ", in bf16");
  const double allowed = int8 ? c.tolerance : kBf16Tolerance;
  std::printf("diffusion attention of %s: off by %.4f at most (allowed %.4f)\n", name.c_str(), worst, allowed);
  require(worst <= allowed, "attention of " + name + " differs from what its rows attend");
}
void attend(MetalBackend &backend, const Attended &c) {
  for (const Arithmetic arithmetic : arithmetics(backend)) attend(backend, c, arithmetic);
}

// GPUs before the M6 make each projection in one dispatch, at once.
static_assert(productPlan(9, false) == ProductPlan{} && productPlan(9, true) == ProductPlan{} &&
              productPlan(10, false) == ProductPlan{} && productPlan(10, true) == ProductPlan{});

// A projection has the same bits by every plan: gated rows, and what a residual gets,
// of inputs that are no whole steps, with an adapter whose inputs are less than one.
void keepsItsBitsByEveryPlan(MetalBackend &backend) {
  constexpr uint32_t rows = 70, outputs = 512, inputs = 2 * DIFFUSION_STEP_INPUTS + 256;
  for (const auto &[name, int8Weights, int8Rows] :
       {std::tuple{"int8", true, true}, {"bf16 rows of int8 weights", true, false}, {"bf16", false, false}}) {
    Projection p = projection(backend, outputs, inputs, int8Weights, true);
    adapt(backend, p, 2, !int8Rows);
    Matrix values = randomBf16(random, uint64_t{paddedRows(rows)} * inputs, 1.0);
    ProjectionRows input{upload<__bf16>(backend, values), {}};
    if (int8Rows) {
      const Int8Rows quantized = quantizeRotated(values, inputs);
      input = {upload<int8_t>(backend, quantized.codes), upload<float>(backend, quantized.scales)};
    }
    const uint64_t made = uint64_t{paddedRows(rows)} * p.adapter.down.outputs;
    const AdapterRows adapterRows{sharedBuffer(backend, made * sizeof(float)),
                                  {sharedBuffer(backend, made * 2),
                                   int8Rows ? sharedBuffer(backend, paddedRows(rows) * sizeof(float)) : MetalBuffer{}}};
    const Modulation modulation{upload<__bf16>(backend, randomBf16(random, 6 * outputs, 1.0)),
                                sharedBuffer(backend, rows * sizeof(RowClass)), 0};
    std::fill_n(static_cast<RowClass *>(modulation.classes.contents()), rows, RowClass{0});
    const auto madeBy = [&](const ProductPlan &plan) {
      const MetalBuffer hidden = sharedBuffer(backend, uint64_t{rows} * outputs),
                        residual = sharedBuffer(backend, uint64_t{rows} * outputs * sizeof(float));
      std::fill_n(static_cast<float *>(residual.contents()), uint64_t{rows} * outputs, 1.0f);
      splash::metal::CommandGraph graph;
      const ProjectionCall call{p.weights, input, rows, &p.adapter, adapterRows, plan};
      addSwiGlu(graph, call, hidden);
      addGatedResidual(graph, call, modulation, residual);
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
      std::vector<std::byte> bytes;
      for (const MetalBuffer &buffer : {hidden, residual}) {
        const auto *from = static_cast<const std::byte *>(buffer.contents());
        bytes.insert(bytes.end(), from, from + buffer.sizeBytes());
      }
      return bytes;
    };
    const std::vector<std::byte> once = madeBy({});
    require(madeBy({.steps = true}) == once, std::string(name) + " in steps has other bits than at once");
    if (!int8Weights)
      require(madeBy({.steps = true, .gatesApart = true}) == once, "gates apart from their values have other bits");
  }
}

} // namespace

// Sequences whose rows fill the kernels' tiles, or go a row past them, or are
// one alone: of a denoiser with an adapter, by itself and after the keys of all
// rows but the last; of a text encoder; and of a pixel decoder, whose last row
// is the only one that all attend.
void runFewRows(MetalBackend &backend) {
  const BlockShape denoiser{.hidden = 256, .feedForward = 256, .queryHeads = 2, .keyHeads = 2, .headSize = 128,
                            .rotary = 96, .int8Attention = true},
      text{.hidden = 256, .feedForward = 256, .queryHeads = 4, .keyHeads = 2, .headSize = 128, .rotary = 128,
           .bf16Rows = true},
      pixels{256, 256, 4, 4, 64, 48};
  for (const uint32_t rows : {1, 16, 33, 64, 129}) {
    const std::string count = std::to_string(rows) + " rows of ";
    run(backend, {count + "a denoiser", denoiser, rows, 2, true, false, true, 0.045});
    if (rows > 1)
      run(backend, {count + "a denoiser, all but the last before it", denoiser, rows, 2, true, false, false, 0.045,
                    pictureEnds(rows, 0, rows - 1), rows - 1});
    run(backend, {count + "a text encoder", text, rows, 1, true, false, false, 0.01, pictureEnds(rows, 0, 0)});
    run(backend, {count + "a pixel decoder", pixels, rows, 1, false, true, false, 0.01, {}, 0,
                  {{{{0, rows}}, {{rows - 1, 1}}}}});
  }
}

void besideTheNeuralEngine(MetalBackend &backend) {
  const BlockShape denoiser{.hidden = 512, .feedForward = 2048, .queryHeads = 6, .keyHeads = 6, .headSize = 128,
                            .rotary = 96, .int8Attention = true};
  run(backend, {.name = "denoiser beside the Neural Engine", .shape = denoiser, .rows = 2600, .classes = 3,
                .rotated = true, .tolerance = 0.03, .ane = {2, 2, true}});
  run(backend, {.name = "denoiser with an adapter on the Neural Engine", .shape = denoiser, .rows = 1100, .classes = 3,
                .rotated = true, .adapted = true, .tolerance = 0.03, .ane = {2, 2, true}});
  BlockShape after = denoiser;
  after.neighbours = after.centered = true;
  run(backend, {.name = "text and picture, and rows after, on the Neural Engine", .shape = after, .rows = 1200,
                .classes = 3, .rotated = true, .tolerance = 0.03, .ends = followedEnds(1200), .before = 110,
                .ane = {1, 1, false}});
  BlockShape normed = denoiser;
  normed.updateNorms = true;
  run(backend, {.name = "denoiser with norms of its updates beside the Neural Engine", .shape = normed, .rows = 2100,
                .classes = 3, .rotated = true, .tolerance = 0.04, .ane = {1, 1, true}});
  BlockShape wideHeads = normed;
  wideHeads.queryHeads = wideHeads.keyHeads = 3;
  wideHeads.headSize = wideHeads.rotary = 256;
  run(backend, {.name = "denoiser of heads of 256 beside the Neural Engine", .shape = wideHeads, .rows = 2100,
                .classes = 3, .rotated = true, .tolerance = 0.04, .ane = {1, 1, true}});
  // Rows whose gated values peak at about 0.01, as Z-Image's smallest do, and which the
  // update's norm makes large again: small gates, and products that fp16 hardly holds.
  // Other weights leave the worst row of int8 attention 0.034 to 0.044 off.
  normed.epsilon = 1e-12f;
  run(backend, {.name = "denoiser of small gated values beside the Neural Engine", .shape = normed, .rows = 1100,
                .classes = 3, .rotated = true, .tolerance = 0.05, .ane = {1, 1, true}, .gatedRows = 0.03});
  takesTheMostRuns(backend, denoiser);
  failsOnTheNeuralEngine(backend, denoiser);
  takesNoRefusedHeads(backend, denoiser);
  run(backend, {.name = "denoiser of a video beside the Neural Engine", .shape = denoiser, .rows = 2100, .classes = 3,
                .rotated = true, .tolerance = 0.03, .ane = {1, 1, true}, .video = VideoRows{100, 5, 20, 20}});
  // Of weights that the GPU multiplies in bf16, a GGUF's.
  run(backend, {.name = "denoiser of bf16 weights beside the Neural Engine", .shape = denoiser, .rows = 2600,
                .classes = 3, .rotated = false, .tolerance = 0.03, .ane = {2, 2, true}});
  run(backend, {.name = "denoiser of bf16 weights with an adapter on the Neural Engine", .shape = denoiser,
                .rows = 1100, .classes = 3, .rotated = false, .adapted = true, .tolerance = 0.03, .ane = {2, 2, true}});
}

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      const bool ane = argc == 3 && std::string_view(argv[2]) == "ane";
      require(argc == 2 || ane, "usage: diffusion-block METALLIB [ane]");
      MetalBackend backend(argv[1]);
      if (ane) {
        const std::optional<std::string> reason = splash::ane::unavailable();
        if (!reason) besideTheNeuralEngine(backend);
        std::cout << "diffusion_block_test: " << (reason ? "no Neural Engine to test: " + *reason : "PASS") << '\n';
        return 0;
      }
      requireTileLayout(backend);
      const BlockShape refiner{512, 1024, 6, 6, 128, 0},
          text{.hidden = 512, .feedForward = 768, .queryHeads = 8, .keyHeads = 2, .headSize = 128, .rotary = 128,
               .epsilon = 1e-6f, .bf16Rows = true},
          wideText{.hidden = 1280, .feedForward = 8448, .queryHeads = 4, .keyHeads = 2, .headSize = 128, .rotary = 128,
                   .epsilon = 1e-6f, .bf16Rows = true},
          pixels{256, 512, 4, 4, 64, 48};
      BlockShape denoiser{512, 1024, 6, 6, 128, 96};
      run(backend, {"denoiser, dense attention", denoiser, 150, 3, true, false, false, 0.03});
      denoiser.int8Attention = true;
      run(backend, {"denoiser", denoiser, 150, 3, true, false, false, 0.03});
      run(backend, {"denoiser with an adapter", denoiser, 70, 3, true, false, true, 0.03});
      run(backend, {"denoiser with an adapter, bf16 weights", denoiser, 70, 3, false, false, true, 0.02});
      // Wider than one simdgroup of the rows' kernel, and than a part of a
      // residual's inputs.
      const BlockShape wide{.hidden = 1280, .feedForward = 8448, .queryHeads = 2, .keyHeads = 2, .headSize = 128,
                            .rotary = 96, .int8Attention = true};
      run(backend, {"wide denoiser", wide, 40, 3, true, true, false, 0.04});
      run(backend, {"wide denoiser, bf16 weights", wide, 40, 3, false, true, false, 0.02});
      // Norms of what the halves add, whose rows wait for them. They make the
      // attention's half as large as the other, and int8 rounds it by more: alone
      // it is off by 0.04 to 0.06 without a norm too. In bf16 the norms show.
      BlockShape normed = denoiser;
      normed.updateNorms = true;
      run(backend, {"denoiser with norms of its updates", normed, 150, 3, true, false, false, 0.04});
      run(backend, {"the same with an adapter", normed, 70, 3, true, false, true, 0.04});
      normed.int8Attention = false;
      run(backend, {"the same, bf16 weights and attention", normed, 150, 3, false, false, false, 0.01});
      normed = wide;
      normed.updateNorms = true;
      run(backend, {"wide denoiser with norms of its updates", normed, 40, 3, true, true, false, 0.05});
      normed.int8Attention = false;
      run(backend, {"the same, bf16 weights and attention", normed, 40, 3, false, true, false, 0.01});
      // Heads of 256 dimensions, which lie in two planes.
      const BlockShape wideHeads{.hidden = 512, .feedForward = 1024, .queryHeads = 3, .keyHeads = 3, .headSize = 256,
                                 .rotary = 256, .updateNorms = true, .int8Attention = true};
      run(backend, {"denoiser of heads of 256", wideHeads, 150, 3, true, false, false, 0.04});
      run(backend, {"the same with an adapter", wideHeads, 70, 3, true, false, true, 0.04});
      run(backend, {"the same, bf16 weights", wideHeads, 150, 3, false, false, false, 0.03, pictureEnds(150, 37, 100)});
      // LayerNorms and neighbours that rotate: a text around a picture, by
      // itself, and with rows after it that attend the keys it kept.
      BlockShape prefixed{.hidden = 1280, .feedForward = 1536, .queryHeads = 6, .keyHeads = 6, .headSize = 128,
                          .rotary = 128, .neighbours = true, .centered = true, .epsilon = 1e-6f};
      run(backend, {"text and picture, dense attention", prefixed, 150, 3, true, false, false, 0.03,
                    pictureEnds(150, 37, 100)});
      prefixed.int8Attention = true;
      run(backend, {"text and picture, and rows after", prefixed, 220, 3, true, false, false, 0.03,
                    followedEnds(220), 110});
      run(backend, {"the same with an adapter", prefixed, 220, 3, true, false, true, 0.03, followedEnds(220), 110});
      run(backend, {"refiner with an adapter", refiner, 70, 1, false, false, true, 0.01});
      run(backend, {"text encoder", text, 150, 1, true, false, false, 0.01, pictureEnds(150, 0, 0)});
      BlockShape unshared = text;  // whose queries, keys and values are the equal parts of an adapter
      unshared.keyHeads = text.queryHeads;
      run(backend, {"the same with an adapter", unshared, 150, 1, true, false, true, 0.01, pictureEnds(150, 0, 0)});
      run(backend, {"wide text encoder", wideText, 40, 1, true, false, false, 0.01, pictureEnds(40, 0, 0)});
      runFewRows(backend);
      keepsItsBitsByEveryPlan(backend);
      takesComputedRows(backend);
      // Runs that fill the kernel's tiles of queries and of keys, and that do
      // not: rows over all, over some, and over others than themselves.
      const RowRun five{0, 5}, first{5, 48}, second{53, 24}, third{77, 64}, last{141, 32};
      const std::vector<AttendingRows> attending{
          {{five}, {{0, 173}}}, {{second, first}, {five, first, second}}, {{third, last}, {last, five, second}}};
      run(backend, {"pixel decoder, bf16 weights", pixels, 173, 1, false, true, false, 0.01, {}, 0, attending});
      run(backend, {"pixel decoder, int8 weights", pixels, 173, 1, true, true, false, 0.03, {}, 0, attending});

      for (const uint32_t planes : {1u, 2u}) {
        const auto check = [&](Attended c) {
          c.planes = planes;
          attend(backend, c);
        };
        for (const uint32_t rows : {8'056u, 8'001u}) check({"each alone", rows, 0, 0.02});
        // The first at 7.5 and the others at 0: shares of less than a code each,
        // which together are most of the output.
        check({"widely", 8'056, 0, 0.04, Attended::Scores{.first = 7.5}});
        // The sums pass 2^31 before the values' zero is taken off them.
        check({"all alike", 70'000, 0, 0.01, Attended::Scores{}});
        // And after it, over as many rows as the longest request has.
        check({"every second one", 300'000, 0, 0.01, Attended::Scores{.halved = true}});
        check({"each alone", 8'056, 300, 0.02});
        // By the mean keys alone, which the codes leave out.
        check({"those by more", 8'056, 1'000, 0.01, Attended::Scores{2.0, 2.0, 0.0, 0.0}});
        // Nine tenths to one key: by its score as the greatest, 288 of the rows'
        // own would share a code.
        check({"one of them most", 8'056, 41, 0.01, Attended::Scores{11.2, 0.0, 0.0, 0.0}});
        // Scores so far apart that no float holds the ratio of what they count.
        check({"them alone", 8'056, 41, 0.01, Attended::Scores{200.0, 200.0, 0.0, 0.0}});
        check({"none of them", 8'056, 41, 0.01, Attended::Scores{0.0, 0.0, 200.0, 200.0}});
      }
      run(backend, {.name = "denoiser of a video", .shape = denoiser, .rows = 150, .classes = 3, .rotated = true,
                    .tolerance = 0.03, .video = VideoRows{20, 5, 2, 13}});
      std::cout << "diffusion_block_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_block_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
