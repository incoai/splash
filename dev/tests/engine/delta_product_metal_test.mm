// The delta product against its rule in fp64: prompts in blocks, decode along trees, captured and folded states.
#include "ChainRows.hpp"
#include "LinearInputReference.hpp"
#include "LinearNumerics.hpp"
#include "StateCodecReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/DeltaProduct.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace splash::ops;
using namespace splash::test;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;

constexpr uint32_t kKey = DELTA_PRODUCT_KEY, kValue = DELTA_PRODUCT_VALUE, kUpdates = DELTA_PRODUCT_UPDATES;
constexpr uint32_t kTaps = SPLASH_GDN_CONVOLUTION_TAPS, kCarried = kTaps - 1, kRows = SPLASH_TARGET_VERIFY_ROWS;
constexpr uint32_t kTokens = 333, kLayers = 2;
constexpr auto kAlus = MatmulLanes::Pairs, kAccelerators = MatmulLanes::Quads;
constexpr auto kWide = GdnStateFormat::Float32, kNarrow = GdnStateFormat::BFloat16;

template <class T> T *data(const MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }
double rounded(double value) { return bf16ToFloat(floatToBf16(static_cast<float>(value))); }
double silu(double value) { return value / (1.0 + std::exp(-value)); }
void run(MetalBackend &backend, const CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}
void requireSame(const MetalBuffer &got, const MetalBuffer &want, const std::string &message) {
  require(got.sizeBytes() == want.sizeBytes() && !std::memcmp(got.contents(), want.contents(), want.sizeBytes()),
          message);
}

// A layer's weights, kTokens packed rows and the state before them, which bf16 holds too. Heads by turns have ordinary
// gates; forget nothing and are written over; decay by exactly zero or hardly; write all of an update or nothing.
struct Fixture final {
  MetalBackend &backend;
  DeltaProductShape shape;
  DeltaProductWeights weights;
  MetalBuffer packed, convolution, recurrent;
  // Each token's keys and values as a decode step's tape holds them (keepTapeRows).
  std::vector<uint16_t> keysAndValues;
  std::mt19937 random{7};

  double normal(double scale = 1.0) { return std::normal_distribution<double>(0.0, scale)(random); }
  template <class T, class Fn> MetalBuffer filled(uint64_t count, Fn fn) {
    const MetalBuffer buffer = sharedBuffer(backend, count * sizeof(T));
    for (uint64_t i = 0; i < count; ++i) {
      if constexpr (sizeof(T) == 2) data<T>(buffer)[i] = floatToBf16(static_cast<float>(fn(i)));
      else data<T>(buffer)[i] = static_cast<T>(fn(i));
    }
    return buffer;
  }
  // Scratch of NaN, so that what a kernel reads too early or past its rows shows.
  MetalBuffer scratch(uint64_t bytes) const {
    const MetalBuffer buffer = sharedBuffer(backend, bytes);
    std::memset(buffer.contents(), 0xff, bytes);
    return buffer;
  }

  Fixture(MetalBackend &metal, uint32_t heads) : backend(metal), shape{heads, (heads * 772 + 63) / 64 * 64} {
    const uint32_t channels = shape.channels(), beta = channels + shape.outputWidth(), alpha = beta + heads * kUpdates;
    const auto turn = [&](uint32_t head) { return head % 4; };
    weights.convolution = filled<uint16_t>(uint64_t{channels} * kTaps, [&](uint64_t) { return normal(0.4); });
    weights.decay = filled<float>(heads, [&](uint64_t head) {
      return std::array{-0.05 - 2.0 * std::fabs(normal()), 0.0, -2550.0, -1.0}[turn(head)];
    });
    weights.timeBias = filled<float>(heads, [&](uint64_t) { return normal(); });
    weights.norm = {filled<float>(shape.outputWidth(), [&](uint64_t) { return 1.0 + normal(0.2); }), true,
                    SPLASH_RMS_EPSILON_E5};
    packed = filled<uint16_t>(uint64_t{kTokens} * shape.packedWidth, [&](uint64_t index) {
      const auto column = static_cast<uint32_t>(index % shape.packedWidth);
      if (column >= alpha && column < alpha + heads && turn(column - alpha) == 2) return random() % 3 ? -18.0 : 2.0;
      if (column >= beta && column < alpha)
        if (const uint32_t head = (column - beta) / kUpdates; turn(head) % 2)
          return turn(head) == 1 || random() % 2 ? 40.0 : -40.0;
      return normal();
    });
    convolution = filled<uint16_t>(uint64_t{kCarried} * channels, [&](uint64_t) { return normal(); });
    recurrent = filled<float>(uint64_t{shape.outputWidth()} * kKey, [&](uint64_t) { return rounded(normal(0.05)); });
  }

  const uint16_t *row(uint32_t token) const { return data<uint16_t>(packed) + uint64_t{token} * shape.packedWidth; }
  uint64_t recurrentBytes(GdnStateFormat format) const { return recurrent.sizeBytes() / 4 * elementBytes(format); }
  MetalBuffer start(GdnStateFormat format) const {
    if (format == kWide) return recurrent;
    const MetalBuffer narrow = sharedBuffer(backend, recurrentBytes(format));
    for (uint64_t i = 0; i < recurrent.sizeBytes() / 4; ++i)
      data<uint16_t>(narrow)[i] = floatToBf16(data<float>(recurrent)[i]);
    return narrow;
  }
};

// The rule a token at a time, in fp64 but for q, k and v, which the kernels keep in bf16: k and v are the tape's, each
// the rule's value rounded once.
struct Rule final {
  const Fixture *fixture;
  std::vector<double> history, state;

  explicit Rule(const Fixture &of) : fixture(&of) {
    const auto *carried = data<uint16_t>(of.convolution);
    for (uint64_t i = 0; i < of.convolution.sizeBytes() / 2; ++i) history.push_back(bf16ToFloat(carried[i]));
    state.assign(data<float>(of.recurrent), data<float>(of.recurrent) + of.recurrent.sizeBytes() / 4);
  }

  // The token's hidden row.
  std::vector<double> advance(uint32_t token) {
    const uint16_t *const row = fixture->row(token);
    const DeltaProductShape &shape = fixture->shape;
    const DeltaProductWeights &weights = fixture->weights;
    const uint32_t heads = shape.heads, channels = shape.channels(), beta = channels + shape.outputWidth();
    const uint16_t *const kept = &fixture->keysAndValues[token * uint64_t{channels - heads * kKey}];
    for (uint32_t channel = 0; channel < channels; ++channel) history.push_back(bf16ToFloat(row[channel]));
    const auto convolved = [&](uint32_t channel) {
      double sum = 0.0;
      for (uint32_t tap = 0; tap < kTaps; ++tap)
        sum += history[tap * channels + channel] *
               bf16ToFloat(data<uint16_t>(weights.convolution)[channel * kTaps + tap]);
      return silu(sum);
    };
    const auto unit = [&](uint32_t vector, double scale) {
      std::array<double, kKey> x;
      double squares = 1e-6;
      for (uint32_t i = 0; i < kKey; ++i) squares += std::pow(x[i] = rounded(convolved(vector * kKey + i)), 2);
      for (double &value : x) value *= scale / std::sqrt(squares);
      return x;
    };
    // A key's convolved value may lie on the other side of a rounding, up to two units of the key's.
    const auto taped = [&](uint32_t channel, double exact, double ulps) {
      const double value = bf16ToFloat(kept[channel - heads * kKey]);
      require(std::fabs(value - exact) <= ulps * ulpBf16(static_cast<float>(exact)) * (1.0 + 0x1p-8),
              "channel " + std::to_string(channel) + " of token " + std::to_string(token) + " is " +
                  std::to_string(value) + ", not " + std::to_string(exact));
      return value;
    };
    std::vector<double> hidden(shape.outputWidth());
    for (uint32_t head = 0; head < heads; ++head) {
      double *const memory = state.data() + uint64_t{head} * kValue * kKey;
      const double time = bf16ToFloat(row[beta + heads * kUpdates + head]) + data<float>(weights.timeBias)[head];
      const double decay = std::exp(data<float>(weights.decay)[head] * std::log1p(std::exp(time)));
      std::for_each(memory, memory + kValue * kKey, [&](double &value) { value *= decay; });
      for (uint32_t update = head * kUpdates; update < (head + 1) * kUpdates; ++update) {
        auto key = unit(heads + update, 1.0);
        for (uint32_t i = 0; i < kKey; ++i) key[i] = taped((heads + update) * kKey + i, key[i], 2.5);
        const double gate = 1.0 / (1.0 + std::exp(-bf16ToFloat(row[beta + update])));
        for (uint32_t v = 0; v < kValue; ++v) {
          double *const s = memory + v * kKey;
          const uint32_t channel = heads * (1 + kUpdates) * kKey + update * kValue + v;
          const double value = taped(channel, convolved(channel), 0.5);
          const double delta = gate * (value - std::inner_product(key.begin(), key.end(), s, 0.0));
          for (uint32_t i = 0; i < kKey; ++i) s[i] += delta * key[i];
        }
      }
      auto query = unit(head, 1.0 / std::sqrt(double(kKey)));
      for (double &value : query) value = rounded(value);
      double squares = 0.0;
      for (uint32_t v = 0; v < kValue; ++v) {
        double &value = hidden[head * kValue + v];
        value = std::inner_product(query.begin(), query.end(), memory + v * kKey, 0.0) *
                silu(bf16ToFloat(row[channels + head * kValue + v]));
        squares += value * value;
      }
      for (uint32_t v = head * kValue; v < (head + 1) * kValue; ++v)
        hidden[v] *= data<float>(weights.norm.buffer)[v] / std::sqrt(squares / kValue + SPLASH_RMS_EPSILON_E5);
    }
    history.erase(history.begin(), history.begin() + channels);
    return hidden;
  }
};

// The worst errors met: of a row's value over its head's root mean square and itself, and of a head's state over its
// root mean square.
struct Errors final {
  double rows = 0.0, states = 0.0;
};
// A row's values round twice to bf16, and its query's now and then to the other side; a state's round to fp32.
constexpr double kRowError = 0x1p-7, kStateError = 0x1p-18;

void requireRow(const uint16_t *got, const std::vector<double> &want, Errors &errors, const std::string &message) {
  for (size_t head = 0; head < want.size(); head += kValue) {
    double squares = 0.0;
    for (size_t i = head; i < head + kValue; ++i) squares += want[i] * want[i];
    const double size = std::sqrt(squares / kValue);
    for (size_t i = head; i < head + kValue; ++i) {
      const double error = std::fabs(bf16ToFloat(got[i]) - want[i]) / (size + std::fabs(want[i]));
      errors.rows = std::max(errors.rows, error);
      // A NaN compares false.
      require(error <= kRowError, message + ": value " + std::to_string(i) + " is " +
                                      std::to_string(bf16ToFloat(got[i])) + ", not " + std::to_string(want[i]));
    }
  }
}
void requireState(const MetalBuffer &got, const std::vector<double> &want, Errors &errors, const std::string &message) {
  for (size_t head = 0; head < want.size(); head += kValue * kKey) {
    double off = 0.0, squares = 0.0;
    for (size_t i = head; i < head + kValue * kKey; ++i) {
      off += std::pow(data<float>(got)[i] - want[i], 2);
      squares += want[i] * want[i];
    }
    const double error = std::sqrt(off / squares);
    errors.states = std::max(errors.states, error);
    require(error <= kStateError, message + ": the state of head " + std::to_string(head / (kValue * kKey)) +
                                      " is off by " + std::to_string(error));
  }
}

// What a prompt leaves.
struct Prompt final {
  MetalBuffer convolution, recurrent, hidden;
};
Prompt addPrompt(CommandGraph &graph, const Fixture &f, uint32_t first, uint32_t tokens, const Prompt &before,
                 GdnStateFormat format, MatmulLanes lanes, std::span<const GdnPrefillCapture> captures = {},
                 bool codes = true) {
  const RecurrentWorkspace bytes = DeltaProduct::workspace(f.shape, tokens);
  const Prompt after{f.scratch(f.convolution.sizeBytes()), f.scratch(f.recurrentBytes(format)),
                     f.scratch(bytes.hidden)};
  const uint64_t stride = uint64_t{f.shape.packedWidth} * 2;
  DeltaProduct::addPrefill(graph, f.backend,
                           {f.backend.view(f.packed, first * stride, tokens * stride), before.convolution,
                            after.convolution, f.scratch(bytes.keyBlocks), f.scratch(bytes.outputs), before.recurrent,
                            after.recurrent, after.hidden},
                           f.weights, f.shape, tokens, format, captures, codes, lanes);
  return after;
}
std::string named(const Fixture &f, MatmulLanes lanes, GdnStateFormat format) {
  return std::to_string(f.shape.heads) + " heads, " + (lanes == kAccelerators ? "accelerators" : "ALUs") + ", " +
         std::string(formatName(format)) + ": ";
}

// A prompt of every length of a last block, and longer ones, against the rule; a bf16 state is the fp32 one rounded, at
// the end of each run.
void prompts(const Fixture &f, MatmulLanes lanes, Errors &errors) {
  std::vector<uint32_t> lengths(DELTA_PRODUCT_BLOCK_TOKENS + 1);
  std::iota(lengths.begin(), lengths.end(), 1);
  lengths.insert(lengths.end(), {64, kTokens});
  Rule rule(f);
  std::vector<std::vector<double>> rows;
  for (const uint32_t tokens : lengths) {
    while (rows.size() < tokens) rows.push_back(rule.advance(static_cast<uint32_t>(rows.size())));
    CommandGraph graph;
    const Prompt wide = addPrompt(graph, f, 0, tokens, {f.convolution, f.recurrent, {}}, kWide, lanes),
                 narrow = addPrompt(graph, f, 0, tokens, {f.convolution, f.start(kNarrow), {}}, kNarrow, lanes);
    run(f.backend, graph);
    const std::string what = named(f, lanes, kWide) + std::to_string(tokens) + " tokens";
    for (uint32_t token = 0; token < tokens; ++token)
      requireRow(data<uint16_t>(wide.hidden) + uint64_t{token} * f.shape.outputWidth(), rows[token], errors,
                 what + ", row " + std::to_string(token));
    requireState(wide.recurrent, rule.state, errors, what);
    for (uint64_t i = 0; i < rule.history.size(); ++i)
      require(bf16ToFloat(data<uint16_t>(wide.convolution)[i]) == rule.history[i], what + ": wrong convolution rows");
    if (tokens > DELTA_PRODUCT_RUN_TOKENS) continue;
    requireSame(narrow.hidden, wide.hidden, what + ": a bf16 state changed the rows");
    for (uint64_t i = 0; i < rule.state.size(); ++i)
      require(data<uint16_t>(narrow.recurrent)[i] == floatToBf16(data<float>(wide.recurrent)[i]),
              what + ": a bf16 state is not the fp32 one rounded");
  }
}

// Captures inside a prompt, one of them after three runs, and one at its end hold what prompts that end there leave,
// and the rest goes on from there.
void captures(const Fixture &f, MatmulLanes lanes, GdnStateFormat format) {
  const std::string what = named(f, lanes, format);
  constexpr std::array ends{7u, 331u, 333u};
  const uint32_t rows = f.shape.outputWidth();
  for (const bool codes : {true, false}) {
    std::vector<GdnPrefillCapture> captured;
    for (const uint32_t end : ends)
      captured.push_back({end, f.scratch(f.convolution.sizeBytes()),
                          f.scratch(codes ? state_codec_layer_bytes(rows, kKey) : f.recurrentBytes(format))});
    CommandGraph graph;
    const Prompt start{f.convolution, f.start(format), {}},
                 whole = addPrompt(graph, f, 0, ends.back(), start, format, lanes, captured, codes);
    Prompt part = start;
    std::vector<Prompt> parts;
    for (uint32_t begin = 0; const uint32_t end : ends) {
      parts.push_back(part = addPrompt(graph, f, begin, end - begin, part, format, lanes));
      begin = end;
    }
    run(f.backend, graph);
    requireSame(whole.recurrent, part.recurrent, what + "captures changed the state");
    requireSame(whole.convolution, part.convolution, what + "captures changed the convolution rows");
    uint64_t at = 0;
    for (size_t index = 0; index < ends.size(); ++index) {
      const Prompt &want = parts[index];
      require(!std::memcmp(data<uint8_t>(whole.hidden) + at, want.hidden.contents(), want.hidden.sizeBytes()),
              what + "a capture changed the rows after it");
      at += want.hidden.sizeBytes();
      if (index + 1 < ends.size())
        requireSame(captured[index].convolution, want.convolution, what + "wrong captured convolution rows");
      if (!codes) {
        requireSame(captured[index].recurrent, want.recurrent, what + "wrong captured state");
        continue;
      }
      std::vector<float> values(uint64_t{rows} * kKey);
      for (uint64_t i = 0; i < values.size(); ++i)
        values[i] = format == kWide ? data<float>(want.recurrent)[i] : bf16ToFloat(data<uint16_t>(want.recurrent)[i]);
      require(!std::memcmp(captured[index].recurrent.contents(), stateCodesReference(values.data(), rows, kKey).data(),
                           captured[index].recurrent.sizeBytes()),
              what + "wrong captured codes");
    }
  }
}

// A lane's cell of kLayers layers, and its tape.
struct Cell final {
  MetalBuffer state, tape;
};
struct Cells final {
  const Fixture &f;
  GdnStateStrides strides;

  Cells(const Fixture &fixture, GdnStateFormat format)
      : f(fixture), strides{f.convolution.sizeBytes(), f.recurrentBytes(format), kLayers * f.convolution.sizeBytes(),
                            format} {}
  Cell empty() const {
    return {f.scratch(strides.convolutionStateBytes + kLayers * strides.recurrentLayerBytes),
            f.scratch(kLayers * DeltaProduct::tapeLayerBytes(f.shape))};
  }
  Cell start() const {
    const Cell cell = empty();
    const MetalBuffer recurrent = f.start(strides.format);
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      std::memcpy(convolution(cell, layer).contents(), f.convolution.contents(), f.convolution.sizeBytes());
      std::memcpy(this->recurrent(cell, layer).contents(), recurrent.contents(), recurrent.sizeBytes());
    }
    return cell;
  }
  MetalBuffer convolution(const Cell &cell, uint32_t layer) const {
    return f.backend.view(cell.state, layer * strides.convolutionLayerBytes, strides.convolutionLayerBytes);
  }
  MetalBuffer recurrent(const Cell &cell, uint32_t layer) const {
    return f.backend.view(cell.state, strides.convolutionStateBytes + layer * strides.recurrentLayerBytes,
                          strides.recurrentLayerBytes);
  }
};

// A lane's rows of a step: the token and the ancestors of each, and the rows of its last step it accepted.
struct Block final {
  std::vector<uint32_t> tokens, ancestors;
  uint32_t pending = 0;
};
Block chain(uint32_t token, uint32_t rows, uint32_t pending) {
  Block block{std::vector<uint32_t>(rows), {}, pending};
  std::iota(block.tokens.begin(), block.tokens.end(), token);
  for (uint32_t row = 0; row < rows; ++row) block.ancestors.push_back(chainPath(row + 1));
  return block;
}

// Runs a step in every layer, from each lane's `before` to its `after`, and returns its hidden rows. With `table`, for
// whole table tiles of rows, it also writes the projection's table, the one that the projection makes of them.
MetalBuffer decode(const Cells &cells, std::span<const Block> blocks, std::span<const Cell> before,
                   std::span<const Cell> after, bool table = false) {
  const Fixture &f = cells.f;
  const uint32_t width = f.shape.outputWidth(), lanes = static_cast<uint32_t>(blocks.size());
  std::vector<LaneRows> laneRows;
  std::vector<uint32_t> tokens, pending;
  std::vector<TreeRow> tree;
  std::array<std::vector<MetalBuffer>, 4> sets;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    laneRows.push_back({static_cast<uint32_t>(tokens.size()), static_cast<uint32_t>(blocks[lane].tokens.size())});
    tokens.insert(tokens.end(), blocks[lane].tokens.begin(), blocks[lane].tokens.end());
    for (const uint32_t ancestors : blocks[lane].ancestors) tree.push_back({ancestors, 0, 0});
    pending.push_back(blocks[lane].pending);
    for (const auto &[set, buffer] : {std::pair{0, before[lane].state}, {1, after[lane].state}, {2, before[lane].tape},
                                      {3, after[lane].tape}})
      sets[static_cast<size_t>(set)].push_back(buffer);
  }
  const auto rows = static_cast<uint32_t>(tokens.size());
  const auto stored = [&](const auto &values) {
    const MetalBuffer buffer = sharedBuffer(f.backend, values.size() * sizeof(values[0]));
    std::memcpy(buffer.contents(), values.data(), buffer.sizeBytes());
    return buffer;
  };
  const uint64_t stride = uint64_t{f.shape.packedWidth} * 2;
  const MetalBuffer packed = sharedBuffer(f.backend, rows * stride), hidden = f.scratch(uint64_t{rows} * width * 2);
  for (uint32_t row = 0; row < rows; ++row)
    std::memcpy(data<uint8_t>(packed) + row * stride, f.row(tokens[row]), stride);
  const LinearInput input = table ? LinearInput::Table16 : LinearInput::Plain;
  const auto scratch = [&] {
    return LinearScratch{.input = f.scratch(tableBytes(width, rows)), .sums = f.scratch(uint64_t{rows} * width * 4)};
  };
  const LinearScratch got = scratch(), want = scratch();
  const DeltaProductDecodeBuffers buffers{packed, laneTable({sets[0], sets[1], sets[2], sets[3]}), pending,
                                          stored(laneRows), stored(tree), rows, kRows, hidden, got};
  CommandGraph graph;
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    const PreparedInput prepared =
        DeltaProduct::addDecode(graph, buffers, f.weights, f.shape, layer, cells.strides, input);
    require(prepared.layout == input, "a step does not report the table it wrote");
  }
  if (table) addReferencePreparation(graph, input, hidden, want.input, want.sums, width, rows / GGUF_TABLE16_ROWS);
  run(f.backend, graph);
  requireSame(got.input, want.input, "a step's projection table is not its projection's");
  requireSame(got.sums, want.sums, "a step's projection sums are not its projection's");
  return hidden;
}

void keepTapeRows(Fixture &f) {
  const Cells cells(f, kWide);
  Cell before = cells.start();
  for (uint32_t token = 0, pending = 0; token < kTokens; token += kRows) {
    const Cell after = cells.empty();
    const uint32_t rows = std::min(kRows, kTokens - token);
    const Block block = chain(token, rows, chainPath(pending));
    decode(cells, {&block, 1}, {&before, 1}, {&after, 1});
    const auto *kept = data<uint16_t>(after.tape) + delta_product_tape_kv_offset(f.shape.heads) / 2;
    f.keysAndValues.insert(f.keysAndValues.end(), kept,
                           kept + uint64_t{rows} * (f.shape.channels() - f.shape.heads * kKey));
    before = after;
    pending = rows;
  }
}

// A chain in steps of 1 to 16 rows, some rejected, against the rule; a bf16 state, which rounds at each step, for its
// first alone. The state a step folds its predecessor's rows into is what a fold of them caches, bit for bit.
void chains(const Fixture &f, GdnStateFormat format, Errors &errors) {
  struct Step {
    uint32_t rows, accepted;
  };
  constexpr std::array steps{Step{16, 16}, Step{1, 1}, Step{7, 4}, Step{16, 9}, Step{2, 1}, Step{3, 3},
                             Step{8, 8},   Step{5, 2}, Step{9, 1}, Step{1, 1}};
  const Cells cells(f, format);
  const uint32_t values = f.shape.outputWidth();
  const uint64_t codesLayer = state_codec_layer_bytes(values, kKey);
  Rule rule(f);
  Cell before = cells.start();
  uint32_t token = 0, accepted = 0;
  Cell folded, codes;
  for (const Step &step : steps) {
    const std::string what = std::to_string(f.shape.heads) + " heads, " + std::string(formatName(format)) + ", " +
                             std::to_string(step.rows) + " rows from token " + std::to_string(token);
    const Cell after = cells.empty();
    const Block block = chain(token, step.rows, chainPath(accepted));
    const MetalBuffer hidden = decode(cells, {&block, 1}, {&before, 1}, {&after, 1});
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      if (format == kWide) requireState(cells.recurrent(after, layer), rule.state, errors, what);
      for (uint64_t i = 0; i < rule.history.size(); ++i)
        require(bf16ToFloat(data<uint16_t>(cells.convolution(after, layer))[i]) == rule.history[i],
                what + ": wrong convolution rows");
      if (!accepted) continue;
      std::vector<float> state(uint64_t{values} * kKey);
      const MetalBuffer recurrent = cells.recurrent(after, layer);
      for (uint64_t i = 0; i < state.size(); ++i)
        state[i] = format == kWide ? data<float>(recurrent)[i] : bf16ToFloat(data<uint16_t>(recurrent)[i]);
      require(!std::memcmp(data<uint8_t>(codes.state) + cells.strides.convolutionStateBytes + layer * codesLayer,
                           stateCodesReference(state.data(), values, kKey).data(), codesLayer),
              what + ": folded codes are not the next step's state");
    }
    if (accepted) requireSame(folded.state, after.state, what + ": a fold is not the next step's state");
    Rule rejected = rule;
    for (uint32_t row = 0; row < step.rows; ++row) {
      if (row == step.accepted) rejected = rule;
      const std::vector<double> want = (row < step.accepted ? rule : rejected).advance(token + row);
      if (format == kWide || !token)
        requireRow(data<uint16_t>(hidden) + uint64_t{row} * values, want, errors,
                   what + ", row " + std::to_string(row));
    }
    accepted = step.accepted;
    token += accepted;
    // The fold takes the first `accepted` rows of a longer path.
    const MetalBuffer path = sharedBuffer(f.backend, 4);
    *data<uint32_t>(path) = chainPath(step.rows);
    folded = cells.empty();
    codes = {f.scratch(cells.strides.convolutionStateBytes + kLayers * codesLayer), {}};
    CommandGraph graph;
    DeltaProduct::addFold(graph, {after.state, after.tape, path, folded.state}, f.shape, kLayers, accepted,
                          cells.strides, cells.strides.recurrentLayerBytes, false);
    DeltaProduct::addFold(graph, {after.state, after.tape, path, codes.state}, f.shape, kLayers, accepted,
                          cells.strides, codesLayer);
    run(f.backend, graph);
    before = after;
  }
}

// Lanes with trees of 1 to 16 rows in one step, then a chain after the path of each tree's last row: every row is bit
// for bit what its path gives as a chain in a lane of its own.
void trees(Fixture &f) {
  const Cells cells(f, kWide);
  const uint32_t width = f.shape.outputWidth(), lanes = kRows;
  std::vector<Block> first, second;
  std::vector<Cell> starts, middles, ends;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    Block tree;
    for (uint32_t row = 0; row <= lane; ++row) {
      tree.tokens.push_back(f.random() % kTokens);
      const uint32_t parent = row ? f.random() % std::min(row, 3u) + row - std::min(row, 3u) : 0;
      tree.ancestors.push_back((row ? tree.ancestors[parent] : 0) | 1u << row);
    }
    second.push_back(chain(40 + lane, 1 + lane % 5, tree.ancestors.back()));
    first.push_back(std::move(tree));
    starts.push_back(cells.start());
    middles.push_back(cells.empty());
    ends.push_back(cells.empty());
  }
  const MetalBuffer rows = decode(cells, first, starts, middles, true),
                    after = decode(cells, second, middles, ends);
  uint64_t at = 0, atAfter = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const Block &tree = first[lane];
    for (uint32_t row = 0; row <= lane; ++row) {
      Block path = chain(0, static_cast<uint32_t>(std::popcount(tree.ancestors[row])), 0);
      for (uint32_t depth = 0, mask = tree.ancestors[row]; mask; ++depth, mask &= mask - 1)
        path.tokens[depth] = tree.tokens[static_cast<uint32_t>(std::countr_zero(mask))];
      const Cell middle = cells.empty();
      const MetalBuffer alone = decode(cells, {&path, 1}, {&starts[lane], 1}, {&middle, 1});
      const std::string what = "row " + std::to_string(row) + " of a tree of " + std::to_string(lane + 1);
      require(!std::memcmp(data<uint16_t>(rows) + at++ * width,
                           data<uint16_t>(alone) + (path.tokens.size() - 1) * width, width * 2),
              what + " is not its path's alone");
      if (row < lane) continue;
      Block next = second[lane];
      next.pending = path.ancestors.back();
      const Cell end = cells.empty();
      const MetalBuffer following = decode(cells, {&next, 1}, {&middle, 1}, {&end, 1});
      require(!std::memcmp(data<uint16_t>(after) + atAfter * width, following.contents(), following.sizeBytes()),
              what + ": the step after its path is not the one alone");
      requireSame(ends[lane].state, end.state, what + ": its path's state is not the one alone");
      atAfter += next.tokens.size();
    }
  }
}

// Each buffer a prompt reaches is refused one element short.
void extents(const Fixture &f) {
  constexpr uint32_t tokens = 11;
  const DeltaProductShape &shape = f.shape;
  const RecurrentWorkspace bytes = DeltaProduct::workspace(shape, tokens);
  const uint64_t carried = f.convolution.sizeBytes(), state = f.recurrent.sizeBytes();
  const std::array extents{
      BufferExtent{0, (uint64_t{tokens - 1} * shape.packedWidth + shape.packedValues()) * 2, 2, "delta product packed"},
      BufferExtent{1, carried, 2, "delta product convolution state"},
      BufferExtent{2, carried, 2, "delta product next convolution state"},
      BufferExtent{3, bytes.keyBlocks, 2, "delta product key block"},
      BufferExtent{4, bytes.outputs, 2, "delta product output"},
      BufferExtent{5, state, 4, "delta product recurrent state"},
      BufferExtent{6, state, 4, "delta product next recurrent state"},
      BufferExtent{7, bytes.hidden, 2, "delta product hidden"}};
  requireExtents(f.backend, extents, [&](CommandGraph &graph, const std::vector<MetalBuffer> &b) {
    DeltaProduct::addPrefill(graph, f.backend, {b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]}, f.weights, shape,
                             tokens, kWide, {}, true, kAlus);
  });
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: delta-product METALLIB");
    MetalBackend backend(argv[1]);
    std::vector<MatmulLanes> paths{kAlus};
    // Apple9's kernels for accelerators compute nothing.
    if (backend.capabilities().gpuClass() != splash::GpuClass::Apple9)
      paths.push_back(kAccelerators);
    for (const uint32_t heads : {4u, 24u}) {
      Fixture fixture(backend, heads);
      keepTapeRows(fixture);
      for (const MatmulLanes lanes : paths) {
        Errors errors;
        prompts(fixture, lanes, errors);
        for (const GdnStateFormat format : {kWide, kNarrow}) captures(fixture, lanes, format);
        std::cout << named(fixture, lanes, kWide) << "rows within " << errors.rows * 0x1p8 << " of 2^-8, states within "
                  << errors.states * 0x1p24 << " of 2^-24\n";
      }
      Errors errors;
      for (const GdnStateFormat format : {kWide, kNarrow}) chains(fixture, format, errors);
      std::cout << heads << " heads, decode: rows within " << errors.rows * 0x1p8 << " of 2^-8, states within "
                << errors.states * 0x1p24 << " of 2^-24\n";
      trees(fixture);
      extents(fixture);
    }
    std::cout << "delta product passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
