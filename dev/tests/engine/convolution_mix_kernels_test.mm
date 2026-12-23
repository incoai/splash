// The short convolution, block residual mix, message gate and logit finish
// kernels (kernels/shared/short_convolution.metal, block_residual_mix.metal,
// message_gate.metal, message_gate_matrix.metal, logit_finish.metal)
// through their operators, against fp64 CPU references, in the
// production-and-test library, which holds the message gate's reference path
// (message_gate_test.metal):
// - the convolution, static and dynamic taps, each output, over a prompt
//   chunk's packed sequences from their states, the state after them, a chunk
//   split in two carrying the state (the same bits as one chunk), inside a
//   tile and between two, states captured inside the sequences by the
//   convolution's dispatches, inside a tile and at its last row;
// - a verify block's tree, whose rows tap their paths, the tape, and the
//   commit of accepted paths of two lanes, rejected rows and all, and a
//   decode capture's fold of a path's first rows, bit for bit the commit of
//   a lane that retained exactly those;
// - a prompt chunk's and a verify step's two convolutions in one dispatch
//   (ShortConvolution::addConvolutionPair), the keys and values of rows of
//   their own or of one projection's rows of both, bit for bit each one's own
//   dispatch (`bitwise`, uninstrumented), the tape too, and each of those
//   reading a view of the wider rows the bits of its own rows';
// - a verify step's convolution in its MoE combine's dispatch
//   (MoE::addCombineConvolution, kernels/shared/moe.metal), bit for bit as
//   moe_combine and then the convolution of its rows (`bitwise`,
//   uninstrumented), and against fp64;
// - the mix of 1 to 3 queries over 1 to 5 states (bf16 stack planes, bf16 or
//   fp32 current rows), through its norms and for the message gates, with the
//   scalars it leaves them and the messages it mixes beside it;
// - the mix of rows its sums find hard, each bf16 row within a twentieth of
//   the error of rounding the fp64 row to bf16, and a row's bits the same in a
//   call of any rows;
// - a verify step's mix that runs its mixer's output convolution
//   (BlockResidualStates::convolution), bit for bit as the convolution's own
//   dispatch and then the mix of its rows (`bitwise`, uninstrumented);
// - the message gates through their norms against fp64, by every form of their
//   kernels and of either format of weights, a row's bits the same whatever
//   the form and the call's rows, and against their reference path;
// - the logit finish's softcap and padding rows.
#include "ChainRows.hpp"
#include "TestChecks.hpp"
#include "message_gate_reference.h"
#include "../../../runtime/metal/CommandGraph.hpp"
#include "../../../runtime/metal/MetalBackend.hpp"
#include "../../../runtime/ops/BlockResidualMix.hpp"
#include "../../../runtime/ops/LogitFinish.hpp"
#include "../../../runtime/ops/MessageGate.hpp"
#include "../../../runtime/ops/MoE.hpp"
#include "../../../runtime/ops/Normalization.hpp"
#include "../../../runtime/ops/ShortConvolution.hpp"
#include "ops/LaneRows.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
namespace ops = splash::ops;

int failures = 0;
void check(bool ok, const std::string &what) {
  std::cout << what << (ok ? " ok" : " FAIL") << '\n';
  if (!ok) ++failures;
}

uint16_t bf16(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  bits += 0x7FFF + ((bits >> 16) & 1);
  return uint16_t(bits >> 16);
}
float f32(uint16_t v) {
  const uint32_t bits = uint32_t(v) << 16;
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}
double roundBf16(double v) { return f32(bf16(static_cast<float>(v))); }

template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = backend.allocateBuffer(std::max<uint64_t>(values.size() * sizeof(T), 16), BufferStorage::Shared,
                                              "convolution-mix-test");
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}
template <class T> std::vector<T> download(const MetalBuffer &buffer, size_t count) {
  std::vector<T> out(count);
  std::memcpy(out.data(), buffer.contents(), count * sizeof(T));
  return out;
}
MetalBuffer scratch(MetalBackend &backend, uint64_t bytes) {
  return backend.allocateBuffer(std::max<uint64_t>(bytes, 16), BufferStorage::Shared, "convolution-mix-test");
}
std::vector<float> randoms(std::mt19937 &rng, size_t n, float scale) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (float &x : v) x = d(rng);
  return v;
}
// Values a bf16 holds exactly, as a projection's rows and a GGUF's F32
// copies of bf16 weights are.
std::vector<float> bf16Values(std::vector<float> v) {
  for (float &x : v) x = f32(bf16(x));
  return v;
}
std::vector<uint16_t> bf16s(const std::vector<float> &v) {
  std::vector<uint16_t> out(v.size());
  std::transform(v.begin(), v.end(), out.begin(), bf16);
  return out;
}
// Within a bf16 step of want plus a small absolute floor: an fp32 result
// rounded to bf16 against the fp64 one.
bool closeBf16(double got, double want, double floor = 1e-3) {
  return std::fabs(got - want) <= std::fabs(want) * (1.0 / 128) + floor;
}
bool closeF32(double got, double want) { return std::fabs(got - want) <= 1e-5 * (1 + std::fabs(want)); }

void run(MetalBackend &backend, CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

MetalBuffer laneRowsOf(MetalBackend &backend, std::span<const ops::LaneRows> lanes) {
  return upload(backend, std::vector<ops::LaneRows>(lanes.begin(), lanes.end()));
}

constexpr uint32_t kTaps = SHORT_CONVOLUTION_TAPS, kStateRows = SHORT_CONVOLUTION_STATE_ROWS;
// The dynamic taps' rows, a projection's output of whole 64-column tiles, of
// which 8 heads x 4 taps are used.
constexpr uint32_t kDynamicStride = 64;

// A convolution's data: its inputs (bf16 values) of `rows` packed rows, its
// static taps, its rows' dynamic taps (bf16 values), and each sequence's
// state before (bf16 values), in a state matrix of `stride` columns whose
// columns from `column` are the convolution's.
struct ConvCase {
  ops::ShortConvShape shape;
  ops::ShortConvState state;
  uint32_t rows = 0;
  std::vector<float> input, taps, dynamic, residual;
  std::vector<std::vector<float>> states;  // a sequence's [kStateRows][stride]
};

ConvCase convCase(std::mt19937 &rng, ops::ShortConvShape shape, ops::ShortConvState state, uint32_t rows,
                  uint32_t sequences) {
  ConvCase c;
  c.shape = shape;
  c.state = state;
  c.rows = rows;
  c.input = bf16Values(randoms(rng, size_t{rows} * shape.channels, 1.0f));
  c.taps = randoms(rng, size_t{shape.channels} * kTaps, 0.4f);
  c.dynamic = bf16Values(randoms(rng, size_t{rows} * kDynamicStride, 0.3f));
  c.residual = randoms(rng, size_t{rows} * shape.channels, 1.0f);
  for (uint32_t s = 0; s < sequences; ++s)
    c.states.push_back(bf16Values(randoms(rng, size_t{kStateRows} * state.stride, 1.0f)));
  return c;
}

// The fp64 convolution of row `row` (packed) at channel ch: its own input
// and `back(k)`, the input k rows back (k = 1..3), before bf16 rounding.
template <class Back>
double convolve(const ConvCase &c, uint32_t row, uint32_t ch, Back back) {
  double sum = 0;
  const uint32_t heads = c.shape.dynamicHeads;
  for (uint32_t k = 0; k < kTaps; ++k) {
    // The static taps in a conv1d weight's order (the last weighs the row
    // itself), the dynamic ones by lag.
    double w = c.taps[size_t{ch} * kTaps + (kTaps - 1 - k)];
    if (heads) w += c.dynamic[size_t{row} * kDynamicStride + ch / (c.shape.channels / heads) * kTaps + k];
    sum += w * back(k);
  }
  const double own = c.input[size_t{row} * c.shape.channels + ch];
  return (sum + own) / std::sqrt(double((heads ? 2 : 1) * kTaps + 1));
}

struct ConvRun {
  std::vector<double> outputs;                 // as the output's type holds them
  std::vector<std::vector<uint16_t>> states;   // each sequence's state matrix after
  std::vector<std::vector<uint16_t>> captured; // each capture's
};

// A capture's sequence and row.
struct CaptureAt {
  uint32_t sequence = 0, row = 0;
};

// The prompt convolution of `lanes` (packed sequences) as one command,
// capturing the states `captures` name.
ConvRun runPrompt(MetalBackend &backend, const ConvCase &c, std::span<const ops::LaneRows> lanes,
                  ops::ShortConvOutput output, std::span<const CaptureAt> captures = {}) {
  const uint32_t channels = c.shape.channels, stride = c.state.stride;
  std::vector<MetalBuffer> in, out;
  for (size_t s = 0; s < lanes.size(); ++s) {
    in.push_back(upload(backend, bf16s(c.states[s])));
    out.push_back(upload(backend, bf16s(c.states[s])));  // columns past the convolution's stay
  }
  // Sum writes fp32 rows of a bf16 residual; RoundedSum bf16 rows of an
  // fp32 one.
  const bool sum = output == ops::ShortConvOutput::Sum;
  const MetalBuffer result = scratch(backend, size_t{c.rows} * channels * (sum ? 4 : 2));
  const MetalBuffer residual = output == ops::ShortConvOutput::Plain ? MetalBuffer{}
                               : sum                                 ? upload(backend, bf16s(c.residual))
                                                                     : upload(backend, c.residual);
  ops::ShortConvBuffers buffers{upload(backend, bf16s(c.input)), upload(backend, c.taps),
                                c.shape.dynamic() ? upload(backend, bf16s(c.dynamic)) : MetalBuffer{},
                                kDynamicStride, residual, result};
  std::vector<ops::ShortConvCapture> states;
  for (const CaptureAt &capture : captures)
    states.push_back({capture.sequence, capture.row, scratch(backend, ops::ShortConvolution::stateBytes(stride))});
  CommandGraph graph;
  ops::ShortConvolution::addConvolution(graph, buffers, c.shape, output, ops::laneTable({in, out}), c.state,
                                        laneRowsOf(backend, lanes),
                                        {static_cast<uint32_t>(lanes.size()), c.rows, splash::test::mostRows(lanes)},
                                        states);
  run(backend, graph);
  ConvRun r;
  if (sum) {
    for (float v : download<float>(result, size_t{c.rows} * channels)) r.outputs.push_back(v);
  } else {
    for (uint16_t v : download<uint16_t>(result, size_t{c.rows} * channels)) r.outputs.push_back(f32(v));
  }
  for (const MetalBuffer &s : out) r.states.push_back(download<uint16_t>(s, size_t{kStateRows} * stride));
  for (const ops::ShortConvCapture &s : states)
    r.captured.push_back(download<uint16_t>(s.state, size_t{kStateRows} * stride));
  return r;
}

// The chunk's convolution of each output against fp64 and each sequence's
// state after its rows, exactly.
void convPromptTest(MetalBackend &backend, ops::ShortConvShape shape) {
  std::mt19937 rng(7 + shape.dynamicHeads);
  const ops::ShortConvState state{256, shape.channels + 512};
  // Three sequences packed, of 41 rows (whole tiles and a part of one), of 2 (shorter than the state) and of 32
  // (whole tiles, as most of a prompt's chunks are).
  const std::array<ops::LaneRows, 3> lanes{{{0, 41}, {41, 2}, {43, 32}}};
  const ConvCase c = convCase(rng, shape, state, 75, 3);
  const std::string scope = std::string("short convolution (") + (shape.dynamic() ? "dynamic" : "static") + ")";
  const auto input = [&](uint32_t s, int t, uint32_t ch) -> double {
    return t >= 0 ? c.input[size_t{lanes[s].first + uint32_t(t)} * shape.channels + ch]
                  : c.states[s][size_t(int(kStateRows) + t) * state.stride + state.column + ch];
  };
  for (const ops::ShortConvOutput output :
       {ops::ShortConvOutput::Plain, ops::ShortConvOutput::Sum, ops::ShortConvOutput::RoundedSum}) {
    const ConvRun got = runPrompt(backend, c, lanes, output);
    bool ok = true;
    for (uint32_t s = 0; s < lanes.size(); ++s)
      for (uint32_t t = 0; t < lanes[s].rows; ++t)
        for (uint32_t ch = 0; ch < shape.channels; ++ch) {
          const uint32_t row = lanes[s].first + t;
          const double y = convolve(c, row, ch, [&](uint32_t k) { return input(s, int(t) - int(k), ch); });
          const double g = got.outputs[size_t{row} * shape.channels + ch];
          if (output == ops::ShortConvOutput::Plain) {
            ok &= closeBf16(g, y);
          } else {
            // bf16(y) on the residual (bf16 for Sum): one bf16 step of y,
            // then (RoundedSum) the sum's.
            const double r = c.residual[size_t{row} * shape.channels + ch];
            const double before = output == ops::ShortConvOutput::Sum ? roundBf16(r) : r, sum = before + y;
            ok &= std::fabs(g - sum) <= std::fabs(y) / 128 + std::fabs(sum) / 128 + 1e-3;
            // What a Sum adds is a bf16 value, but for the fp32 sum's rounding.
            if (output == ops::ShortConvOutput::Sum)
              ok &= std::fabs(g - before - roundBf16(g - before)) <= std::ldexp(std::max(std::fabs(g), std::fabs(before)), -22);
          }
        }
    const char *name = output == ops::ShortConvOutput::Plain ? "bf16 rows"
                       : output == ops::ShortConvOutput::Sum ? "fp32 of a bf16 residual plus the rows"
                                                             : "bf16 of an fp32 residual plus the rows";
    check(ok, scope + ": " + name + " of three packed sequences from their states");
    bool okState = true;
    for (uint32_t s = 0; s < lanes.size(); ++s)
      for (uint32_t j = 0; j < kStateRows; ++j)
        for (uint32_t col = 0; col < state.stride; ++col) {
          const bool own = col >= state.column && col < state.column + shape.channels;
          const double want = own ? input(s, int(lanes[s].rows) - int(kStateRows) + int(j), col - state.column)
                                  : c.states[s][size_t{j} * state.stride + col];
          okState &= f32(got.states[s][size_t{j} * state.stride + col]) == want;
        }
    check(okState, scope + ": each sequence's state after its rows, its columns alone");
  }
  // The rows of one sequence split into two chunks, carrying the state, give
  // the bits of one chunk of its 41 rows: split inside a tile (4 and 37 rows)
  // and between two (32 and 9).
  const std::array<ops::LaneRows, 1> whole{{{0, 41}}};
  ConvCase all = c;
  all.rows = 41;
  const ConvRun one = runPrompt(backend, all, whole, ops::ShortConvOutput::Plain);
  for (const uint32_t at : {4u, 32u}) {
    ConvCase first = c, second = c;
    first.rows = at;
    first.input.resize(size_t{at} * shape.channels);
    second.rows = 41 - at;
    second.input.assign(c.input.begin() + size_t{at} * shape.channels, c.input.begin() + size_t{41} * shape.channels);
    second.dynamic.assign(c.dynamic.begin() + size_t{at} * kDynamicStride, c.dynamic.end());
    const std::array<ops::LaneRows, 1> before{{{0, at}}}, after{{{0, 41 - at}}};
    const ConvRun a = runPrompt(backend, first, before, ops::ShortConvOutput::Plain);
    second.states = {std::vector<float>(a.states[0].size())};
    for (size_t i = 0; i < a.states[0].size(); ++i) second.states[0][i] = f32(a.states[0][i]);
    const ConvRun b = runPrompt(backend, second, after, ops::ShortConvOutput::Plain);
    std::vector<double> split = a.outputs;
    split.insert(split.end(), b.outputs.begin(), b.outputs.end());
    check(split == one.outputs && b.states[0] == one.states[0],
          scope + ": a chunk split in two after row " + std::to_string(at) +
              " carrying the state gives one chunk's bits and state");
  }
  // States captured inside the sequences by the convolution's dispatches: nine
  // (more than two dispatches write), in every sequence, one at a sequence's
  // last row and three at a tile's, one of rows of two tiles and one before
  // the state's rows.
  const std::array<CaptureAt, 9> captures{
      {{0, 1}, {0, 17}, {1, 1}, {0, 41}, {1, 2}, {0, 2}, {0, 32}, {2, 16}, {2, 32}}};
  const ConvRun got = runPrompt(backend, c, lanes, ops::ShortConvOutput::Plain, captures);
  bool okCaptures = true;
  for (size_t q = 0; q < captures.size(); ++q)
    for (uint32_t j = 0; j < kStateRows; ++j)
      for (uint32_t ch = 0; ch < shape.channels; ++ch)
        okCaptures &= f32(got.captured[q][size_t{j} * state.stride + state.column + ch]) ==
                      input(captures[q].sequence, int(captures[q].row) - int(kStateRows) + int(j), ch);
  check(okCaptures, scope + ": nine states captured inside three sequences by the convolution's dispatches");
}

// A prompt chunk's keys and values in one dispatch
// (ShortConvolution::addConvolutionPair) against each one's own: three packed
// sequences, of 41 rows, of 2 and of 32, their states' columns side by side in
// one matrix, and three states captured inside them. Uninstrumented (`exact`)
// each output bit for bit, under shader validation within a bf16 step; the
// states after the rows and the captured ones exactly, their other columns
// untouched.
void convPromptPairTest(MetalBackend &backend, ops::ShortConvShape shape, bool exact) {
  std::mt19937 rng(53 + shape.dynamicHeads);
  const std::array<ops::LaneRows, 3> lanes{{{0, 41}, {41, 2}, {43, 32}}};
  const uint32_t rows = 75, channels = shape.channels, stride = 2 * channels + 384;
  const std::array<ops::ShortConvState, 2> states{ops::ShortConvState{128, stride},
                                                  ops::ShortConvState{128 + channels, stride}};
  const std::array<ConvCase, 2> cases{convCase(rng, shape, states[0], rows, 3),
                                      convCase(rng, shape, states[1], rows, 3)};
  std::vector<MetalBuffer> in;
  for (const std::vector<float> &matrix : cases[0].states) in.push_back(upload(backend, bf16s(matrix)));
  const MetalBuffer layout = laneRowsOf(backend, lanes);
  struct Run {
    std::array<std::vector<uint16_t>, 2> outputs;
    std::vector<std::vector<uint16_t>> states;
  };
  const auto runBoth = [&](bool pair) {
    std::array<ops::ShortConvBuffers, 2> buffers;
    for (size_t i = 0; i < 2; ++i)
      buffers[i] = {upload(backend, bf16s(cases[i].input)), upload(backend, cases[i].taps),
                    shape.dynamic() ? upload(backend, bf16s(cases[i].dynamic)) : MetalBuffer{}, kDynamicStride,
                    {}, scratch(backend, size_t{rows} * channels * 2)};
    const std::vector<uint16_t> untouched(size_t{kStateRows} * stride, 0x7FC1);
    const auto matrix = [&] { return upload(backend, untouched); };
    const std::vector<MetalBuffer> out{matrix(), matrix(), matrix()};
    const std::array<ops::ShortConvCapture, 3> captures{{{0, 18, matrix()}, {0, 32, matrix()}, {2, 32, matrix()}}};
    const ops::LaneTable matrices = ops::laneTable({in, out});
    const ops::LayoutRows layoutRows{3, rows, 41};
    CommandGraph graph;
    if (pair)
      ops::ShortConvolution::addConvolutionPair(graph, buffers, shape, states, matrices, layout, layoutRows, captures);
    else
      for (size_t i = 0; i < 2; ++i)
        ops::ShortConvolution::addConvolution(graph, buffers[i], shape, ops::ShortConvOutput::Plain, matrices, states[i],
                                              layout, layoutRows, captures);
    run(backend, graph);
    Run r;
    for (size_t i = 0; i < 2; ++i) r.outputs[i] = download<uint16_t>(buffers[i].output, size_t{rows} * channels);
    for (const MetalBuffer &state : {out[0], out[1], out[2], captures[0].state, captures[1].state, captures[2].state})
      r.states.push_back(download<uint16_t>(state, untouched.size()));
    return r;
  };
  const Run alone = runBoth(false), pair = runBoth(true);
  bool same = true;
  for (size_t i = 0; i < 2; ++i)
    for (size_t v = 0; v < alone.outputs[i].size(); ++v)
      same &= pair.outputs[i][v] == alone.outputs[i][v] ||
              (!exact && closeBf16(f32(pair.outputs[i][v]), f32(alone.outputs[i][v])));
  check(same && pair.states == alone.states,
        std::string("short convolution pair of a prompt's rows (") + (shape.dynamic() ? "dynamic" : "static") +
            "): each output, its states after the rows and those captured inside them as its own dispatch's");
}

// Two lanes' verify blocks: lane 0 a tree (a chain of four, a branch off row
// 1 and one off the anchor), lane 1 a chain of three. Each row taps its path
// (then its lane's state), its input goes to the tape, and the commit of an
// accepted path per lane writes each lane's state after that path from the
// tape, every column of the matrix (the convolution's and the others').
void convTreeTest(MetalBackend &backend, ops::ShortConvShape shape) {
  std::mt19937 rng(23 + shape.dynamicHeads);
  const std::array<uint32_t, 8> parents{0, 0, 1, 2, 3, 1, 5, 0};
  const std::array<ops::LaneRows, 2> lanes{{{0, 8}, {8, 3}}};
  const uint32_t rows = 11;
  const ops::ShortConvState state{128, shape.channels + 384};
  const ConvCase c = convCase(rng, shape, state, rows, 2);
  std::vector<ops::TreeRow> tree(rows);
  for (uint32_t r = 0; r < 8; ++r)
    tree[r] = r ? ops::TreeRow{tree[parents[r]].ancestors | 1u << r, static_cast<uint16_t>(parents[r]),
                               static_cast<uint16_t>(tree[parents[r]].depth + 1)}
                : splash::test::chainRow(0);
  for (uint32_t r = 0; r < 3; ++r) tree[8 + r] = splash::test::chainRow(r);
  const std::string scope = std::string("short convolution tree (") + (shape.dynamic() ? "dynamic" : "static") + ")";
  // Input `depth` of packed row r's path in lane l, or its state's before
  // the anchor.
  const auto input = [&](uint32_t l, uint32_t r, int depth, uint32_t col) -> double {
    if (depth < 0) return c.states[l][size_t(int(kStateRows) + depth) * state.stride + col];
    uint32_t row = r - lanes[l].first;
    while (tree[lanes[l].first + row].depth > uint32_t(depth)) row = tree[lanes[l].first + row].parent;
    return col >= state.column && col < state.column + shape.channels
               ? c.input[size_t{lanes[l].first + row} * shape.channels + col - state.column]
               : 0.0;
  };
  std::vector<MetalBuffer> in;
  for (uint32_t l = 0; l < 2; ++l) in.push_back(upload(backend, bf16s(c.states[l])));
  const MetalBuffer output = scratch(backend, size_t{rows} * shape.channels * 2),
                    tape = upload(backend, std::vector<uint16_t>(size_t{rows} * state.stride, 0)),
                    layout = laneRowsOf(backend, lanes);
  ops::ShortConvBuffers buffers{upload(backend, bf16s(c.input)), upload(backend, c.taps),
                                shape.dynamic() ? upload(backend, bf16s(c.dynamic)) : MetalBuffer{}, kDynamicStride,
                                {}, output};
  CommandGraph graph;
  ops::ShortConvolution::addConvolution(graph, buffers, shape, ops::ShortConvOutput::Plain, ops::laneTable({in}), state,
                                        layout, {2, rows, 8}, {}, upload(backend, tree), tape);
  run(backend, graph);
  const auto got = download<uint16_t>(output, size_t{rows} * shape.channels);
  const auto gotTape = download<uint16_t>(tape, size_t{rows} * state.stride);
  bool ok = true, okTape = true, differs = false;
  for (uint32_t l = 0; l < 2; ++l)
    for (uint32_t r = lanes[l].first; r < lanes[l].first + lanes[l].rows; ++r)
      for (uint32_t ch = 0; ch < shape.channels; ++ch) {
        const uint32_t col = state.column + ch;
        const double y =
            convolve(c, r, ch, [&](uint32_t k) { return input(l, r, int(tree[r].depth) - int(k), col); });
        const double packed = convolve(c, r, ch, [&](uint32_t k) {
          const int t = int(r - lanes[l].first) - int(k);
          return t >= 0 ? c.input[size_t(lanes[l].first + t) * shape.channels + ch]
                        : c.states[l][size_t(int(kStateRows) + t) * state.stride + col];
        });
        ok &= closeBf16(f32(got[size_t{r} * shape.channels + ch]), y);
        differs |= std::fabs(packed - y) > 1e-2;
        okTape &= f32(gotTape[size_t{r} * state.stride + col]) == c.input[size_t{r} * shape.channels + ch];
      }
  check(differs, scope + ": a row's packed predecessors are not its path's");
  check(ok, scope + ": each row taps its path, then its lane's state");
  check(okTape, scope + ": each row's input in the tape at the convolution's columns");
  // The tape's other columns as a step's other convolutions would write them.
  std::vector<float> fullTape(size_t{rows} * state.stride);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t col = 0; col < state.stride; ++col)
      fullTape[size_t{r} * state.stride + col] = col >= state.column && col < state.column + shape.channels
                                                     ? c.input[size_t{r} * shape.channels + col - state.column]
                                                     : f32(bf16(float(r * 0.25 + col * 1e-3)));
  const MetalBuffer fullTapeBuffer = upload(backend, bf16s(fullTape));
  // Lane 0 accepts the path to row 6 (rows 0, 1, 5, 6: 2, 3, 4 and 7
  // rejected) or to row 1; lane 1 its whole chain or its anchor alone.
  for (const auto &[leaf, kept] : {std::pair<uint32_t, uint32_t>{6, 3}, std::pair<uint32_t, uint32_t>{1, 1}}) {
    std::vector<MetalBuffer> out{scratch(backend, ops::ShortConvolution::stateBytes(state.stride)),
                                 scratch(backend, ops::ShortConvolution::stateBytes(state.stride))};
    CommandGraph commit;
    ops::ShortConvolution::addCommit(commit, fullTapeBuffer, in, out,
                                     upload(backend, std::vector<uint32_t>{tree[leaf].ancestors,
                                                                           splash::test::chainPath(kept)}),
                                     state.stride, layout, {2, rows, 8});
    run(backend, commit);
    bool okCommit = true;
    for (uint32_t l = 0; l < 2; ++l) {
      const auto gotState = download<uint16_t>(out[l], size_t{kStateRows} * state.stride);
      const uint32_t last = l == 0 ? leaf : lanes[1].first + kept - 1;
      for (uint32_t j = 0; j < kStateRows; ++j)
        for (uint32_t col = 0; col < state.stride; ++col) {
          const int depth = int(tree[last].depth) + 1 - int(kStateRows) + int(j);
          double want;
          if (depth < 0) {
            want = c.states[l][size_t(int(kStateRows) + depth) * state.stride + col];
          } else {
            uint32_t row = last;
            while (tree[row].depth > uint32_t(depth)) row = lanes[l].first + tree[row].parent;
            want = fullTape[size_t{row} * state.stride + col];
          }
          okCommit &= f32(gotState[size_t{j} * state.stride + col]) == want;
        }
    }
    check(okCommit, scope + ": the commit of the paths to row " + std::to_string(leaf) + " and " +
                        std::to_string(kept) + " chain rows, every column");
  }
  // A decode capture's fold of a lane's path (lane 0's to row 6, lane 1's
  // whole chain) at each of its rows: the commit's bits where the lane
  // retained exactly the path's first `taken` rows, its other lane's
  // layout beside it; past the path's rows the fold leaves its state as it
  // was.
  const std::array<uint32_t, 2> paths{tree[6].ancestors, splash::test::chainPath(3)};
  const uint64_t stateBytes = ops::ShortConvolution::stateBytes(state.stride);
  const std::vector<uint16_t> untouched(stateBytes / 2, 0x7FC1);
  bool okFold = true, okPast = true;
  for (uint32_t l = 0; l < 2; ++l)
    for (uint32_t taken = 1; taken <= uint32_t(std::popcount(paths[l])) + 1; ++taken) {
      // The path's first `taken` rows, the commit's of a lane that retained
      // them; the other lane retains its whole path.
      uint32_t first = 0;
      for (uint32_t rest = paths[l], row = 0; row < taken && rest; ++row, rest &= rest - 1)
        first |= 1u << std::countr_zero(rest);
      std::array<uint32_t, 2> retained = paths;
      retained[l] = first;
      std::vector<MetalBuffer> out{scratch(backend, stateBytes), scratch(backend, stateBytes)};
      const MetalBuffer fold = upload(backend, untouched);
      CommandGraph graph;
      ops::ShortConvolution::addCommit(graph, fullTapeBuffer, in, out,
                                       upload(backend, std::vector<uint32_t>(retained.begin(), retained.end())),
                                       state.stride, layout, {2, rows, 8});
      ops::ShortConvolution::addFold(graph, fullTapeBuffer, in[l], fold, upload(backend, std::vector<uint32_t>{paths[l]}),
                                     state.stride, laneRowsOf(backend, std::span(&lanes[l], 1)), rows, taken);
      run(backend, graph);
      const auto folded = download<uint16_t>(fold, stateBytes / 2);
      if (taken > uint32_t(std::popcount(paths[l])))
        okPast &= folded == untouched;
      else
        okFold &= folded == download<uint16_t>(out[l], stateBytes / 2);
    }
  check(okFold, scope + ": a fold of each path's first rows, the commit of a lane that retained exactly those");
  check(okPast, scope + ": a fold past its path's rows leaves its state as it was");
}

// A verify step's keys and values in one dispatch
// (ShortConvolution::addConvolutionPair) against each one's own dispatch over
// the tree of convTreeTest, of their own inputs (`oneProjection` false) or of
// one projection's rows of both, keys then values (a view of the wider rows
// each, ShortConvBuffers::inputStride and inputColumn), their states'
// columns side by side in one matrix: uninstrumented (`exact`) each output
// bit for bit, under shader validation, which compiles the kernels apart,
// within a bf16 step; the tape exactly, its other columns untouched. Each
// convolution alone of a view of the wider rows writes the bits of its own
// rows'.
void convPairTest(MetalBackend &backend, ops::ShortConvShape shape, bool oneProjection, bool exact) {
  std::mt19937 rng(31 + shape.dynamicHeads + (oneProjection ? 1 : 0));
  const std::array<uint32_t, 8> parents{0, 0, 1, 2, 3, 1, 5, 0};
  const std::array<ops::LaneRows, 2> lanes{{{0, 8}, {8, 3}}};
  const uint32_t rows = 11, channels = shape.channels, stride = 2 * channels + 384;
  const std::array<ops::ShortConvState, 2> states{ops::ShortConvState{128, stride},
                                                  ops::ShortConvState{128 + channels, stride}};
  const ConvCase keys = convCase(rng, shape, states[0], rows, 2), values = convCase(rng, shape, states[1], rows, 2);
  std::vector<ops::TreeRow> tree(rows);
  for (uint32_t r = 0; r < 8; ++r)
    tree[r] = r ? ops::TreeRow{tree[parents[r]].ancestors | 1u << r, static_cast<uint16_t>(parents[r]),
                               static_cast<uint16_t>(tree[parents[r]].depth + 1)}
                : splash::test::chainRow(0);
  for (uint32_t r = 0; r < 3; ++r) tree[8 + r] = splash::test::chainRow(r);
  const std::string scope = std::string("short convolution pair (") + (shape.dynamic() ? "dynamic" : "static") +
                            (oneProjection ? ", one projection's rows" : ", rows of their own") + ")";
  // The lanes' state matrices: the keys' states at their columns, the values'
  // at theirs.
  std::vector<MetalBuffer> in;
  for (uint32_t l = 0; l < 2; ++l) {
    std::vector<float> matrix = keys.states[l];
    for (uint32_t j = 0; j < kStateRows; ++j)
      for (uint32_t ch = 0; ch < channels; ++ch) {
        const size_t at = size_t{j} * stride + states[1].column + ch;
        matrix[at] = values.states[l][at];
      }
    in.push_back(upload(backend, bf16s(matrix)));
  }
  // One projection's rows of both, keys then values.
  std::vector<float> both;
  for (uint32_t r = 0; r < rows; ++r)
    for (const ConvCase *c : {&keys, &values})
      both.insert(both.end(), c->input.begin() + size_t{r} * channels, c->input.begin() + size_t{r + 1} * channels);
  const MetalBuffer layout = laneRowsOf(backend, lanes), treeRows = upload(backend, tree),
                    wide = upload(backend, bf16s(both));
  const auto buffersOf = [&](const ConvCase &c, uint32_t column) {
    ops::ShortConvBuffers buffers{upload(backend, bf16s(c.input)), upload(backend, c.taps),
                                  shape.dynamic() ? upload(backend, bf16s(c.dynamic)) : MetalBuffer{}, kDynamicStride,
                                  {}, scratch(backend, size_t{rows} * channels * 2)};
    if (oneProjection) buffers.input = wide, buffers.inputStride = 2 * channels, buffers.inputColumn = column;
    return buffers;
  };
  // Each alone, of rows of its own, then both in one dispatch.
  const std::array<ops::ShortConvBuffers, 2> pair{buffersOf(keys, 0), buffersOf(values, channels)};
  std::array<ops::ShortConvBuffers, 2> alone = pair;
  for (size_t i = 0; i < alone.size(); ++i) {
    alone[i].input = upload(backend, bf16s(i ? values.input : keys.input));
    alone[i].inputStride = alone[i].inputColumn = 0;
    alone[i].output = scratch(backend, size_t{rows} * channels * 2);
  }
  const MetalBuffer aloneTape = upload(backend, std::vector<uint16_t>(size_t{rows} * stride, 0)),
                    pairTape = upload(backend, std::vector<uint16_t>(size_t{rows} * stride, 0));
  CommandGraph graph;
  for (size_t i = 0; i < alone.size(); ++i)
    ops::ShortConvolution::addConvolution(graph, alone[i], shape, ops::ShortConvOutput::Plain, ops::laneTable({in}),
                                          states[i], layout, {2, rows, 8}, {}, treeRows, aloneTape);
  ops::ShortConvolution::addConvolutionPair(graph, pair, shape, states, ops::laneTable({in}), layout, {2, rows, 8},
                                            {}, treeRows, pairTape);
  run(backend, graph);
  const size_t values16 = size_t{rows} * channels;
  bool same = true, close = true;
  for (size_t i = 0; i < pair.size(); ++i) {
    const auto want = download<uint16_t>(alone[i].output, values16), got = download<uint16_t>(pair[i].output, values16);
    same &= want == got;
    for (size_t v = 0; v < values16; ++v) close &= closeBf16(f32(got[v]), f32(want[v]), 0);
  }
  check(exact ? same : close, scope + (exact ? ": each output bit for bit its own dispatch's"
                                             : ": each output within a bf16 step of its own dispatch's"));
  check(download<uint16_t>(aloneTape, size_t{rows} * stride) == download<uint16_t>(pairTape, size_t{rows} * stride),
        scope + ": the tape its own dispatches', its other columns untouched");
  // A convolution of a view of the wider rows against one of its own rows.
  if (oneProjection) {
    const MetalBuffer viewTape = upload(backend, std::vector<uint16_t>(size_t{rows} * stride, 0));
    std::array<ops::ShortConvBuffers, 2> views = pair;
    CommandGraph viewGraph;
    for (size_t i = 0; i < views.size(); ++i) {
      views[i].output = scratch(backend, size_t{rows} * channels * 2);
      ops::ShortConvolution::addConvolution(viewGraph, views[i], shape, ops::ShortConvOutput::Plain,
                                            ops::laneTable({in}), states[i], layout, {2, rows, 8}, {}, treeRows,
                                            viewTape);
    }
    run(backend, viewGraph);
    bool viewSame = true;
    for (size_t i = 0; i < views.size(); ++i)
      viewSame &= download<uint16_t>(views[i].output, values16) == download<uint16_t>(alone[i].output, values16);
    check(viewSame && download<uint16_t>(viewTape, size_t{rows} * stride) ==
                          download<uint16_t>(aloneTape, size_t{rows} * stride),
          scope + ": a convolution of a view of the wider rows the bits of its own rows'");
  }
}

// Host side, nothing run: a pair's convolutions each write their state's
// columns of the tape and their output in one dispatch, so addConvolutionPair
// refuses two whose columns overlap, by a column or wholly, and two of one
// output; Inkling-2-Mini's keys and values, a convolution's channels apart
// (Inkling2LoopSchedule::convolutionColumn), are encoded either way round.
// And a combine's convolution (verifyParams), which convolves the rows the
// combine computes, refuses a view of wider input rows.
void convPairRefusals(MetalBackend &backend) {
  constexpr uint32_t rows = 3, channels = 1024, stride = 2 * channels;
  const ops::ShortConvShape shape{channels, 0};
  const std::array<ops::LaneRows, 1> lanes{{{0, rows}}};
  const MetalBuffer layout = laneRowsOf(backend, lanes), tree = scratch(backend, rows * sizeof(ops::TreeRow)),
                    tape = scratch(backend, uint64_t{rows} * stride * 2),
                    state = scratch(backend, ops::ShortConvolution::stateBytes(stride));
  const std::vector<MetalBuffer> in{state};
  const auto buffersOf = [&] {
    return ops::ShortConvBuffers{.input = scratch(backend, uint64_t{rows} * channels * 2),
                                 .taps = scratch(backend, uint64_t{channels} * kTaps * 4),
                                 .output = scratch(backend, uint64_t{rows} * channels * 2)};
  };
  const std::array<ops::ShortConvBuffers, 2> pair{buffersOf(), buffersOf()};
  std::array<ops::ShortConvBuffers, 2> oneOutput = pair;
  oneOutput[1].output = oneOutput[0].output;
  // Whether the pair encodes, at its convolutions' state columns `first` and `second`.
  const auto encodes = [&](const std::array<ops::ShortConvBuffers, 2> &buffers, uint32_t first, uint32_t second) {
    const std::array<ops::ShortConvState, 2> states{ops::ShortConvState{first, stride},
                                                    ops::ShortConvState{second, stride}};
    CommandGraph graph;
    try {
      ops::ShortConvolution::addConvolutionPair(graph, buffers, shape, states, ops::laneTable({in}), layout,
                                                {1, rows, rows}, {}, tree, tape);
    } catch (const std::invalid_argument &) {
      return false;
    }
    return graph.dispatches().size() == 1;
  };
  check(encodes(pair, 0, channels) && encodes(pair, channels, 0),
        "short convolution pair: state columns side by side encoded");
  check(!encodes(pair, 0, channels - 1) && !encodes(pair, channels - 1, 0) && !encodes(pair, channels, channels),
        "short convolution pair: overlapping state columns refused");
  check(!encodes(oneOutput, 0, channels), "short convolution pair: one output refused");
  // The combine's convolution: plain, then of a view.
  ops::ShortConvBuffers combined{.taps = pair[0].taps,
                                 .residual = scratch(backend, uint64_t{rows} * channels * 4),
                                 .output = pair[0].output};
  const auto verifies = [&](const ops::ShortConvBuffers &buffers) {
    try {
      static_cast<void>(ops::ShortConvolution::verifyParams(buffers, shape, ops::laneTable({in}), {0, stride},
                                                            layout, {1, rows, rows}, tree, tape));
    } catch (const std::invalid_argument &) {
      return false;
    }
    return true;
  };
  const bool plain = verifies(combined);
  combined.inputStride = stride;
  const bool strided = verifies(combined);
  combined.inputStride = 0;
  combined.inputColumn = channels;
  check(plain && !strided && !verifies(combined),
        "short convolution of a combine's rows: a view of wider input rows refused");
}

// A verify step's combine running its convolution
// (MoE::addCombineConvolution, moe_combine_convolution) against
// moe_combine into bf16 rows and then the RoundedSum convolution of them
// along the lanes' trees: two lanes, a tree of 8 rows (as convTreeTest's) and
// a chain of 3, beside a row of no lane (every route left out, as a verified
// grouping leaves them); a lane of a verify block's 32 rows, a tree; and a
// lane of one row. 8 routes a row, every seventh left out, on zero residual
// rows (Inkling-2-Mini's) or others. Uninstrumented (`exact`) the output and
// the tape bit for bit, under shader validation, which compiles the kernels
// apart, within a bf16 step; and each lane row's output and tape against the
// fp64 combine and its convolution along the row's path; a row of no lane
// written by neither.
void combineConvolutionTest(MetalBackend &backend, bool exact) {
  struct Case {
    std::string name;
    std::vector<ops::LaneRows> lanes;
    uint32_t rows;
    bool zeroResidual;
  };
  const std::vector<Case> cases{{"two lanes and a row of no lane", {{0, 8}, {8, 3}}, 12, true},
                                {"a lane of 32 rows", {{0, 32}}, 32, false},
                                {"a lane of one row", {{0, 1}}, 1, false}};
  constexpr uint32_t channels = 2304, routes = 8;
  constexpr uint16_t kSentinel = 0x7FC1;
  for (const Case &k : cases) {
    std::mt19937 rng(41 + k.rows);
    const uint32_t rows = k.rows, grouped = rows * routes, lanes = static_cast<uint32_t>(k.lanes.size());
    const ops::ShortConvShape shape{channels, 0};
    const ops::ShortConvState state{128, channels + 384};
    const ConvCase c = convCase(rng, shape, state, rows, lanes);
    // Lane 0 of the first case convTreeTest's tree, of the second a tree of
    // 32 rows, the others chains.
    std::vector<ops::TreeRow> tree(rows, splash::test::chainRow(0));
    for (uint32_t l = 0; l < lanes; ++l)
      for (uint32_t r = 0; r < k.lanes[l].rows; ++r) {
        uint32_t parent = r - 1;
        if (l == 0 && k.lanes[l].rows == 8) parent = std::array<uint32_t, 8>{0, 0, 1, 2, 3, 1, 5, 0}[r];
        if (l == 0 && k.lanes[l].rows == 32 && r > 1 && r % 4 == 0) parent = r - 2;
        const uint32_t first = k.lanes[l].first;
        tree[first + r] = r ? ops::TreeRow{tree[first + parent].ancestors | 1u << r, static_cast<uint16_t>(parent),
                                           static_cast<uint16_t>(tree[first + parent].depth + 1)}
                            : splash::test::chainRow(0);
      }
    std::vector<bool> inLane(rows, false);
    for (const ops::LaneRows &lane : k.lanes)
      for (uint32_t r = lane.first; r < lane.first + lane.rows; ++r) inLane[r] = true;
    // Each route's grouped row, a shuffle of them, ~0u where left out.
    std::vector<uint32_t> routeRows(grouped);
    std::iota(routeRows.begin(), routeRows.end(), 0u);
    std::shuffle(routeRows.begin(), routeRows.end(), rng);
    for (uint32_t i = 0; i < grouped; ++i)
      if (i % 7 == 3 || !inLane[i / routes]) routeRows[i] = ~0u;
    std::vector<float> weights(grouped);
    for (float &w : weights) w = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
    const std::vector<float> expert = bf16Values(randoms(rng, size_t{grouped} * channels, 1.0f));
    const std::vector<float> sumResidual =
        k.zeroResidual ? std::vector<float>(size_t{rows} * channels, 0.0f)
                       : bf16Values(randoms(rng, size_t{rows} * channels, 0.5f));
    std::vector<MetalBuffer> in;
    for (uint32_t l = 0; l < lanes; ++l) in.push_back(upload(backend, bf16s(c.states[l])));
    const MetalBuffer expertBuffer = upload(backend, bf16s(expert)), routeBuffer = upload(backend, routeRows),
                      weightBuffer = upload(backend, weights), sumBuffer = upload(backend, bf16s(sumResidual)),
                      taps = upload(backend, c.taps), residual = upload(backend, c.residual),
                      treeBuffer = upload(backend, tree), layout = laneRowsOf(backend, k.lanes);
    const MoeCombineParams params{rows, channels, routes};
    const ops::LayoutRows layoutRows{lanes, rows, splash::test::mostRows(k.lanes)};
    const auto sentinels = [&](size_t count) { return upload(backend, std::vector<uint16_t>(count, kSentinel)); };
    // moe_combine, then the convolution of its rows.
    const MetalBuffer combined = scratch(backend, size_t{rows} * channels * 2),
                      outputBefore = sentinels(size_t{rows} * channels),
                      tapeBefore = sentinels(size_t{rows} * state.stride);
    CommandGraph before;
    before.add("moe_combine", {expertBuffer, routeBuffer, weightBuffer, sumBuffer, combined}, params,
               {rows, channels / 256, 1});
    ops::ShortConvolution::addConvolution(before, {combined, taps, {}, 0, residual, outputBefore}, shape,
                                          ops::ShortConvOutput::RoundedSum, ops::laneTable({in}), state, layout,
                                          layoutRows, {}, treeBuffer, tapeBefore);
    run(backend, before);
    // The combine running the convolution.
    const MetalBuffer output = sentinels(size_t{rows} * channels), tape = sentinels(size_t{rows} * state.stride);
    CommandGraph fused;
    ops::MoE::addCombineConvolution(
        fused, {expertBuffer, routeBuffer, weightBuffer, sumBuffer, params},
        {{{}, taps, {}, 0, residual, output}, shape, ops::laneTable({in}), state, layout, layoutRows, treeBuffer,
         tape});
    run(backend, fused);
    const auto got = download<uint16_t>(output, size_t{rows} * channels),
               want = download<uint16_t>(outputBefore, size_t{rows} * channels),
               gotTape = download<uint16_t>(tape, size_t{rows} * state.stride),
               wantTape = download<uint16_t>(tapeBefore, size_t{rows} * state.stride);
    // The fp64 combine of row r at channel ch, rounded to the bf16 the
    // convolution reads.
    const auto sum = [&](uint32_t r, uint32_t ch) {
      double value = sumResidual[size_t{r} * channels + ch];
      for (uint32_t slot = 0; slot < routes; ++slot) {
        const uint32_t row = routeRows[r * routes + slot];
        if (row != ~0u) value += double(weights[r * routes + slot]) * expert[size_t{row} * channels + ch];
      }
      return roundBf16(value);
    };
    bool same = true, sameTape = true, ok = true, okTape = true, untouched = true;
    for (uint32_t l = 0; l < lanes; ++l)
      for (uint32_t r = k.lanes[l].first; r < k.lanes[l].first + k.lanes[l].rows; ++r)
        for (uint32_t ch = 0; ch < channels; ++ch) {
          const size_t i = size_t{r} * channels + ch, t = size_t{r} * state.stride + state.column + ch;
          same &= exact ? got[i] == want[i] : closeBf16(f32(got[i]), f32(want[i]));
          sameTape &= exact ? gotTape[t] == wantTape[t] : closeBf16(f32(gotTape[t]), f32(wantTape[t]));
          // Input `depth` along the row's path, or the lane's state's.
          const auto input = [&](int depth) -> double {
            if (depth < 0) return c.states[l][size_t(int(kStateRows) + depth) * state.stride + state.column + ch];
            uint32_t row = r;
            while (tree[row].depth > uint32_t(depth)) row = k.lanes[l].first + tree[row].parent;
            return sum(row, ch);
          };
          double weighted = 0;
          for (uint32_t tap = 0; tap < kTaps; ++tap)
            weighted += c.taps[size_t{ch} * kTaps + (kTaps - 1 - tap)] * input(int(tree[r].depth) - int(tap));
          const double y = (weighted + sum(r, ch)) / std::sqrt(double(kTaps + 1));
          // bf16(y) on the fp32 residual: one bf16 step of y, then the sum's
          // (as convPromptTest's RoundedSum).
          const double total = c.residual[i] + y;
          ok &= std::fabs(f32(got[i]) - total) <= std::fabs(y) / 128 + std::fabs(total) / 128 + 1e-3;
          okTape &= closeBf16(f32(gotTape[t]), sum(r, ch));
        }
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t col = 0; col < state.stride; ++col) {
        const bool convolved = inLane[r] && col >= state.column && col < state.column + channels;
        if (!convolved) untouched &= gotTape[size_t{r} * state.stride + col] == kSentinel;
        if (!inLane[r] && col < channels) untouched &= got[size_t{r} * channels + col] == kSentinel;
      }
    const std::string scope = "MoE combine convolution (" + k.name + ")";
    check(same, scope + (exact ? ": the output bit for bit as the combine's convolution's"
                               : ": the output within a bf16 step of the combine's convolution's"));
    check(sameTape, scope + (exact ? ": the tape bit for bit as the combine's convolution's"
                                   : ": the tape within a bf16 step of the combine's convolution's"));
    check(ok, scope + ": each row the fp64 combine's convolution along its path");
    check(okTape, scope + ": each row's combined input in the tape");
    check(untouched, scope + ": no row of no lane and no other column written");
  }
}

// The fp64 mix of row r: each query's output, and through its norm.
// The stack's planes hold planeRows rows each, more than the mix's.
struct MixCase {
  uint32_t hidden = 0, stack = 0, queries = 0, rows = 0, planeRows = 0;
  std::vector<float> stackRows, current, queryValues;
  std::vector<std::vector<float>> norms;
};

std::vector<double> mixReference(const MixCase &m, uint32_t row) {
  const uint32_t states = m.stack + 1, h = m.hidden;
  std::vector<std::vector<double>> normalized(states, std::vector<double>(h));
  for (uint32_t s = 0; s < states; ++s) {
    const float *x = s < m.stack ? &m.stackRows[(size_t{s} * m.planeRows + row) * h] : &m.current[size_t{row} * h];
    double squares = 0;
    for (uint32_t d = 0; d < h; ++d) squares += double(x[d]) * x[d];
    const double inverse = 1 / std::sqrt(squares / h + 1e-6);
    for (uint32_t d = 0; d < h; ++d) normalized[s][d] = x[d] * inverse;
  }
  std::vector<double> out(size_t{m.queries} * h);
  for (uint32_t q = 0; q < m.queries; ++q) {
    std::vector<double> scores(states);
    for (uint32_t s = 0; s < states; ++s) {
      double dot = 0;
      for (uint32_t d = 0; d < h; ++d) dot += m.queryValues[size_t{q} * h + d] * normalized[s][d];
      scores[s] = dot / std::sqrt(double(h));
    }
    const double maximum = *std::max_element(scores.begin(), scores.end());
    double total = 0;
    for (double &score : scores) total += (score = std::exp(score - maximum));
    for (uint32_t d = 0; d < h; ++d)
      for (uint32_t s = 0; s < states; ++s) out[size_t{q} * h + d] += scores[s] / total * normalized[s][d];
  }
  return out;
}

// The inverse RMS of `count` values, without weights.
template <class Value> double inverseRms(const Value *values, uint32_t count) {
  double squares = 0;
  for (uint32_t d = 0; d < count; ++d) squares += double(values[d]) * double(values[d]);
  return 1 / std::sqrt(squares / count + 1e-6);
}

// The mix over bf16 stack planes and bf16 current rows (a layer's input) or
// fp32 ones (the residual inside a layer): through each query's norm, and for
// the message gates, its fp32 outputs and the scalars it leaves them
// (MessageGateRow), with bf16 rows its layer's messages' too, four queries
// over two states of their own.
void mixTest(MetalBackend &backend, uint32_t stack, uint32_t queries, bool currentFloat, uint32_t rows) {
  std::mt19937 rng(stack * 10 + queries + (currentFloat ? 100 : 0) + rows * 1000);
  MixCase m;
  m.hidden = 2304;
  m.stack = stack;
  m.queries = queries;
  m.rows = rows;
  m.planeRows = rows + 3;
  // States of different scales, as a stack's blocks are, and queries large
  // enough that the softmax does not flatten.
  m.stackRows = randoms(rng, size_t{m.planeRows} * stack * m.hidden, 1.0f);
  for (size_t i = 0; i < m.stackRows.size(); ++i)
    m.stackRows[i] *= 1.0f + float(i / (size_t{m.planeRows} * m.hidden));
  m.stackRows = bf16Values(m.stackRows);
  m.current = randoms(rng, size_t{m.rows} * m.hidden, 3.0f);
  if (!currentFloat) m.current = bf16Values(m.current);
  m.queryValues = randoms(rng, size_t{queries} * m.hidden, 0.2f);
  const std::string scope = "block residual mix of " + std::to_string(queries) + " queries over " +
                            std::to_string(stack + 1) + " states, " + (currentFloat ? "fp32" : "bf16") +
                            " current rows, " + std::to_string(rows) + " rows";
  const ops::BlockResidualStates states{stack ? upload(backend, bf16s(m.stackRows)) : MetalBuffer{}, m.planeRows,
                                        currentFloat ? upload(backend, m.current) : upload(backend, bf16s(m.current)),
                                        currentFloat};
  const ops::BlockResidualShape shape{m.hidden, stack, queries};
  const MetalBuffer queryBuffer = upload(backend, m.queryValues),
                    output = scratch(backend, size_t{m.rows} * queries * m.hidden * 4);
  // The messages: a mix of four queries over two states, the second in the
  // reference's current rows' place.
  MixCase messages;
  messages.hidden = m.hidden;
  messages.stack = 1;
  messages.queries = MESSAGE_GATE_MESSAGES;
  messages.rows = rows;
  messages.planeRows = m.planeRows;
  messages.stackRows = bf16Values(randoms(rng, size_t{m.planeRows} * m.hidden, 2.0f));
  messages.current = bf16Values(randoms(rng, size_t{m.planeRows} * m.hidden, 0.5f));
  messages.queryValues = randoms(rng, size_t{MESSAGE_GATE_MESSAGES} * m.hidden, 0.2f);
  std::vector<float> previous = messages.stackRows;
  previous.insert(previous.end(), messages.current.begin(), messages.current.end());
  const ops::BlockResidualMessages sources{upload(backend, bf16s(previous)), m.planeRows,
                                           upload(backend, messages.queryValues)};
  // What the mix does not write of a row's scalars it leaves.
  constexpr float kSentinel = -7.0f;
  const MetalBuffer gates = upload(backend, std::vector<float>(size_t{rows} * sizeof(MessageGateRow) / 4, kSentinel));
  CommandGraph graph;
  ops::BlockResidualMix::addMix(graph, states, queryBuffer, output, gates, shape, rows,
                                currentFloat ? nullptr : &sources);
  check(graph.dispatches().size() == 1, scope + ": one dispatch");
  run(backend, graph);
  const auto got = download<float>(output, size_t{m.rows} * queries * m.hidden);
  const auto scalars = download<MessageGateRow>(gates, rows);
  const auto near = [](float value, double want) { return std::fabs(value - want) <= 2e-6 * std::fabs(want); };
  bool ok = true, okScalars = true;
  for (uint32_t r = 0; r < m.rows; ++r) {
    const auto want = mixReference(m, r);
    for (size_t i = 0; i < want.size(); ++i) ok &= closeF32(got[size_t{r} * queries * m.hidden + i], want[i]);
    for (uint32_t q = 0; q < MESSAGE_GATE_MESSAGES; ++q)
      okScalars &= q < queries ? near(scalars[r].input_inverse[q], inverseRms(&want[size_t{q} * m.hidden], m.hidden))
                               : scalars[r].input_inverse[q] == kSentinel;
    if (currentFloat) {
      for (uint32_t q = 0; q < MESSAGE_GATE_MESSAGES; ++q) okScalars &= scalars[r].message_inverse[q] == kSentinel;
      continue;
    }
    // A message from its states and the coefficients the mix left is the
    // reference's, and so is its inverse RMS.
    const auto wantMessages = mixReference(messages, r);
    for (uint32_t q = 0; q < MESSAGE_GATE_MESSAGES; ++q) {
      const double *message = &wantMessages[size_t{q} * m.hidden];
      okScalars &= near(scalars[r].message_inverse[q], inverseRms(message, m.hidden));
      for (uint32_t d = 0; d < m.hidden; ++d) {
        const size_t i = size_t{r} * m.hidden + d;
        okScalars &= closeF32(scalars[r].coefficients[q][0] * messages.stackRows[i] +
                                  scalars[r].coefficients[q][1] * messages.current[i],
                              message[d]);
      }
    }
  }
  check(ok, scope + ", into fp32 rows");
  check(okScalars, scope + (currentFloat ? ": each output's inverse RMS for its gate"
                                         : ": each output's inverse RMS for its gates, and the messages' "
                                           "coefficients and inverse RMS"));
  std::vector<ops::NormWeights> norms;
  std::vector<MetalBuffer> outputs;
  for (uint32_t q = 0; q < queries; ++q) {
    m.norms.push_back(randoms(rng, m.hidden, 0.5f));
    norms.push_back({upload(backend, m.norms.back()), true});
    outputs.push_back(scratch(backend, size_t{m.rows} * m.hidden * 2));
  }
  CommandGraph normed;
  ops::BlockResidualMix::addMixNorm(normed, states, queryBuffer, norms, outputs, shape, m.rows);
  run(backend, normed);
  bool okNorm = true;
  for (uint32_t q = 0; q < queries; ++q) {
    const auto gotRows = download<uint16_t>(outputs[q], size_t{m.rows} * m.hidden);
    for (uint32_t r = 0; r < m.rows; ++r) {
      const auto want = mixReference(m, r);
      const double inverse = inverseRms(&want[size_t{q} * m.hidden], m.hidden);
      for (uint32_t d = 0; d < m.hidden; ++d)
        okNorm &= closeBf16(f32(gotRows[size_t{r} * m.hidden + d]), want[size_t{q} * m.hidden + d] * inverse * m.norms[q][d]);
    }
  }
  check(okNorm, scope + ", each query through its own norm");
}

// The mix through its norms of hard rows, by row modulo 6: 0 states of a
// stack's scales, 1 states that nearly cancel, 2 a channel a thousand times
// the others, 3 and 4 rows a thousandth and a thousand times the size, 5 a
// state of zeros. Its three norms and one, bf16 and fp32 current rows, over
// five states: each output row's rms error against fp64 is that of rounding
// the fp64 row to bf16, within a twentieth, and of fp32 current rows each
// fp32 output row's, for a gate, within a hundred-thousandth of its states'
// share of it. Uninstrumented (`exact`) a row's bits are the same in a call
// of 1, 2, 7 and all the rows.
void mixNormHardRowsTest(MetalBackend &backend, bool exact) {
  constexpr uint32_t hidden = 2304, stack = 4, rows = 24;
  for (const uint32_t queries : {1u, 3u})
    for (const bool currentFloat : {false, true}) {
      std::mt19937 rng(211 + queries + (currentFloat ? 10 : 0));
      MixCase m;
      m.hidden = hidden, m.stack = stack, m.queries = queries, m.rows = rows, m.planeRows = rows;
      m.stackRows = randoms(rng, size_t{rows} * stack * hidden, 1.0f);
      m.current = randoms(rng, size_t{rows} * hidden, 5.0f);
      m.queryValues = randoms(rng, size_t{queries} * hidden, 0.2f);
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t d = 0; d < hidden; ++d) {
          const auto at = [&](uint32_t s) -> float & {
            return s < stack ? m.stackRows[(size_t{s} * rows + r) * hidden + d] : m.current[size_t{r} * hidden + d];
          };
          for (uint32_t s = 0; s <= stack; ++s) {
            float &v = at(s);
            switch (r % 6) {
            case 0: v *= float(1 + s); break;
            case 1: v = s ? (s % 2 ? -1.0f : 1.0f) * at(0) + 1e-2f * v : v; break;
            case 2: v = d == 100 + s ? 1000.0f : v; break;
            case 3: v *= 1e-3f; break;
            case 4: v *= 1e3f; break;
            case 5: v = s == 1 ? 0.0f : v; break;
            }
          }
        }
      m.stackRows = bf16Values(m.stackRows);
      if (!currentFloat) m.current = bf16Values(m.current);
      std::vector<ops::NormWeights> norms;
      for (uint32_t q = 0; q < queries; ++q) {
        m.norms.push_back(randoms(rng, hidden, 0.5f));
        norms.push_back({upload(backend, m.norms.back()), true});
      }
      const ops::BlockResidualStates states{upload(backend, bf16s(m.stackRows)), rows,
                                            currentFloat ? upload(backend, m.current) : upload(backend, bf16s(m.current)),
                                            currentFloat};
      const MetalBuffer queryBuffer = upload(backend, m.queryValues);
      const auto mixed = [&](uint32_t count) {
        std::vector<MetalBuffer> outputs;
        for (uint32_t q = 0; q < queries; ++q) outputs.push_back(scratch(backend, size_t{count} * hidden * 2));
        CommandGraph graph;
        ops::BlockResidualMix::addMixNorm(graph, states, queryBuffer, norms, outputs, {hidden, stack, queries}, count);
        run(backend, graph);
        std::vector<std::vector<uint16_t>> values;
        for (const MetalBuffer &output : outputs) values.push_back(download<uint16_t>(output, size_t{count} * hidden));
        return values;
      };
      const auto got = mixed(rows);
      double worst = 0;
      for (uint32_t r = 0; r < rows; ++r) {
        const auto want = mixReference(m, r);
        for (uint32_t q = 0; q < queries; ++q) {
          double squares = 0, error = 0, rounding = 0;
          for (uint32_t d = 0; d < hidden; ++d) squares += want[size_t{q} * hidden + d] * want[size_t{q} * hidden + d];
          const double inverse = 1 / std::sqrt(squares / hidden + 1e-6);
          for (uint32_t d = 0; d < hidden; ++d) {
            const double value = want[size_t{q} * hidden + d] * inverse * m.norms[q][d];
            error += std::pow(f32(got[q][size_t{r} * hidden + d]) - value, 2);
            rounding += std::pow(roundBf16(value) - value, 2);
          }
          const double ratio = std::sqrt(error / rounding);
          worst = std::max(worst, std::isnan(ratio) ? INFINITY : ratio);
        }
      }
      const std::string scope = "block residual mix of " + std::to_string(queries) + " queries through norms, " +
                                (currentFloat ? "fp32" : "bf16") + " current rows, hard rows";
      check(worst <= 1.05, scope + ": the worst row's error " + std::to_string(worst) + " times its rounding to bf16");
      if (currentFloat) {
        const MetalBuffer output = scratch(backend, size_t{rows} * queries * hidden * 4),
                          gates = scratch(backend, size_t{rows} * sizeof(MessageGateRow));
        CommandGraph graph;
        ops::BlockResidualMix::addMix(graph, states, queryBuffer, output, gates, {hidden, stack, queries}, rows);
        run(backend, graph);
        const auto wide = download<float>(output, size_t{rows} * queries * hidden);
        // A normalized state's rms is 1, and an output's terms at most that.
        double worstRow = 0;
        for (uint32_t r = 0; r < rows; ++r) {
          const auto want = mixReference(m, r);
          for (uint32_t q = 0; q < queries; ++q) {
            double error = 0;
            for (uint32_t d = 0; d < hidden; ++d)
              error += std::pow(wide[(size_t{r} * queries + q) * hidden + d] - want[size_t{q} * hidden + d], 2);
            worstRow = std::max(worstRow, std::sqrt(error / hidden));
          }
        }
        check(worstRow <= 1e-5, scope + ": into fp32 rows, the worst row's rms error " + std::to_string(worstRow * 1e6) +
                                    "e-6 of a state's");
      }
      if (!exact) continue;
      bool same = true;
      for (const uint32_t count : {1u, 2u, 7u}) {
        const auto few = mixed(count);
        for (uint32_t q = 0; q < queries; ++q) same &= std::equal(few[q].begin(), few[q].end(), got[q].begin());
      }
      check(same, scope + ": a row's bits the same in a call of 1, 2, 7 and " + std::to_string(rows) + " rows");
    }
}

// The test producer's parameters (rms_norm_epilogue_test.metal).
struct RmsNormEpilogueTestParams {
  RmsNormEpilogueParams norm;
  uint32_t simdgroup;
};
static_assert(sizeof(RmsNormEpilogueTestParams) == 20, "the test's parameters are 20 bytes on both sides");

// A producer's RMS norm epilogue (kernels/common/rms_norm_epilogue.h) in its
// test producer (rms_norm_epilogue_test): tiles of 32 columns, each storing
// bf16(a + b) of every row and its sums of squares, the last writing the
// rows' weighted RMS norm, against the fp64 norm of the stored rows and
// against norm_rms's of them (Normalization::addRms), each within a bf16
// step; the counter back at zero, so a second dispatch on the same scratch
// writes the same bits. A decode step's rows (1, 2, 3, 16, 128), the 35B's,
// Inkling's and the 27B's widths (2048, 2304, 5120), F32 and bf16 weights,
// and a threadgroup's tiles or a simdgroup's (to 16 rows).
void normEpilogueTest(MetalBackend &backend) {
  for (const uint32_t width : {2048u, 2304u, 5120u})
    for (const uint32_t rows : {1u, 2u, 3u, 16u, 128u})
      for (const bool floatWeights : {true, false})
        for (const bool simdgroup : {false, true}) {
          if (simdgroup && rows > 16) continue;
          std::mt19937 rng(width + rows * 7 + (floatWeights ? 1 : 0) + (simdgroup ? 2 : 0));
          const uint32_t tiles = width / 32;
          const size_t values = size_t{rows} * width;
          const std::vector<float> a = bf16Values(randoms(rng, values, 1.0f)), b = bf16Values(randoms(rng, values, 0.5f));
          std::vector<float> weights = randoms(rng, width, 0.5f);
          for (float &w : weights) w += 1.0f;
          if (!floatWeights) weights = bf16Values(weights);
          const MetalBuffer weightBuffer = floatWeights ? upload(backend, weights) : upload(backend, bf16s(weights));
          const ops::RmsNormEpilogue epilogue{{weightBuffer, floatWeights},
                                              scratch(backend, values * 2),
                                              scratch(backend, ops::RmsNormEpilogue::partialsBytes(tiles, rows)),
                                              upload(backend, std::vector<uint32_t>{0})};
          const RmsNormEpilogueTestParams params{epilogue.params(rows, width, tiles), simdgroup ? 1u : 0u};
          const MetalBuffer aBuffer = upload(backend, bf16s(a)), bBuffer = upload(backend, bf16s(b)),
                            stored = scratch(backend, values * 2), reference = scratch(backend, values * 2);
          const auto bound = epilogue.bindings();
          const auto produce = [&](CommandGraph &graph) {
            graph.add("rms_norm_epilogue_test", {aBuffer, bBuffer, stored, bound[0], bound[1], bound[2], bound[3]},
                      params, {tiles, 1, 1}, {256, 1, 1});
          };
          CommandGraph first;
          produce(first);
          ops::Normalization::addRms(first, stored, epilogue.weights, reference, width, rows);
          run(backend, first);
          const auto got = download<uint16_t>(epilogue.output, values), kernel = download<uint16_t>(reference, values),
                     rowValues = download<uint16_t>(stored, values);
          const bool zero = download<uint32_t>(epilogue.counter, 1)[0] == 0;
          CommandGraph second;
          produce(second);
          run(backend, second);
          const bool again = download<uint16_t>(epilogue.output, values) == got &&
                             download<uint32_t>(epilogue.counter, 1)[0] == 0;
          bool ok = true, okKernel = true;
          for (uint32_t r = 0; r < rows; ++r) {
            double squares = 0;
            for (uint32_t c = 0; c < width; ++c) {
              const double x = f32(rowValues[size_t{r} * width + c]);
              squares += x * x;
            }
            const double inverse = 1 / std::sqrt(squares / width + 1e-6);
            for (uint32_t c = 0; c < width; ++c) {
              const size_t i = size_t{r} * width + c;
              ok &= closeBf16(f32(got[i]), f32(rowValues[i]) * inverse * weights[c]);
              okKernel &= closeBf16(f32(got[i]), f32(kernel[i]));
            }
          }
          const std::string scope = "RMS norm epilogue of " + std::to_string(rows) + " rows of " +
                                    std::to_string(width) + ", " + (floatWeights ? "F32" : "bf16") + " weights, " +
                                    (simdgroup ? "a simdgroup's tiles" : "a threadgroup's tiles");
          check(ok && okKernel, scope + ": the stored rows' norm within a bf16 step of fp64's and of norm_rms's");
          check(zero && again, scope + ": the counter back at zero, and a second dispatch the same bits");
        }
}

// The mix and the convolution against fp64, as 1.7.4 took their sums
// (mix_conv_precision_test.metal) and as this tree's own kernels do: a mix of
// one query over five states, random and at magnitudes 1e-3 to 1e3, its states
// of scales 1 to 30 as a stack's blocks are, its query of sd 0.2, each output
// value's error in its row's root mean square (a value near zero counts by its
// row's size), max and mean; and a static convolution of 4 taps at the same
// magnitudes, Sum onto a bf16 residual, its outputs' error in units of their
// bf16 step. Printed, the tree's against 1.7.4's; it fails where the tree's
// error passes 1.7.4's by more than a tenth.
void mixConvPrecisionTest(MetalBackend &backend) {
  constexpr uint32_t hidden = 2304, rows = 32, stack = 4, channels = 2304;
  std::printf("op precision against fp64: magnitude, 1.7.4's and this tree's max / mean error\n");
  bool noWorse = true;
  for (const double magnitude : {1e-3, 1e-1, 1.0, 1e1, 1e3}) {
    std::mt19937 rng(static_cast<uint32_t>(1000 + std::log10(magnitude) * 10));
    MixCase m;
    m.hidden = hidden;
    m.stack = stack;
    m.queries = 1;
    m.rows = rows;
    m.planeRows = rows;
    m.stackRows = randoms(rng, size_t{rows} * stack * hidden, 1.0f);
    for (size_t i = 0; i < m.stackRows.size(); ++i)
      m.stackRows[i] *= float(magnitude * std::pow(3.0, double(i / (size_t{rows} * hidden))));
    m.stackRows = bf16Values(m.stackRows);
    m.current = randoms(rng, size_t{rows} * hidden, float(30 * magnitude));
    m.queryValues = randoms(rng, hidden, 0.2f);
    const MetalBuffer stackBuffer = upload(backend, bf16s(m.stackRows)), current = upload(backend, m.current),
                      query = upload(backend, m.queryValues);
    double maxError[2]{}, meanError[2]{};
    for (const bool tree : {false, true}) {
      const MetalBuffer output = scratch(backend, size_t{rows} * hidden * 4),
                        gates = scratch(backend, size_t{rows} * sizeof(MessageGateRow));
      CommandGraph graph;
      if (tree)
        ops::BlockResidualMix::addMix(graph, {stackBuffer, rows, current, true}, query, output, gates,
                                      {hidden, stack, 1}, rows);
      else
        graph.add("mix_precision_test", {stackBuffer, current, query, output},
                  BlockResidualMixParams{rows, hidden, stack, 1, rows * hidden, 0,
                                         static_cast<float>(1.0 / std::sqrt(double(hidden)))},
                  {rows, 1, 1}, {1024, 1, 1});
      run(backend, graph);
      const auto got = download<float>(output, size_t{rows} * hidden);
      for (uint32_t r = 0; r < rows; ++r) {
        const auto want = mixReference(m, r);
        double squares = 0;
        for (const double v : want) squares += v * v;
        const double rms = std::sqrt(squares / hidden);
        for (uint32_t d = 0; d < hidden; ++d) {
          const double error = std::fabs(got[size_t{r} * hidden + d] - want[d]) / std::max(std::fabs(want[d]), rms);
          maxError[tree] = std::max(maxError[tree], error);
          meanError[tree] += error / (double(rows) * hidden);
        }
      }
    }
    std::printf("  mix, magnitude %g: outputs %.3g / %.3g against %.3g / %.3g\n", magnitude, maxError[0], meanError[0],
                maxError[1], meanError[1]);
    noWorse &= maxError[1] <= 1.1 * maxError[0] + 1e-9 && meanError[1] <= 1.1 * meanError[0] + 1e-12;
    // The convolution of a chain of rows at the magnitude, from a state of zeros.
    const std::vector<float> input = bf16Values(randoms(rng, size_t{rows} * channels, float(magnitude)));
    const std::vector<float> taps = randoms(rng, size_t{channels} * kTaps, 0.4f);
    const std::vector<float> residual = bf16Values(randoms(rng, size_t{rows} * channels, float(magnitude)));
    const MetalBuffer inputBuffer = upload(backend, bf16s(input)), tapsBuffer = upload(backend, taps),
                      residualBuffer = upload(backend, bf16s(residual));
    double convMax[2]{}, convMean[2]{};
    for (const bool tree : {false, true}) {
      const MetalBuffer output = scratch(backend, size_t{rows} * channels * 4);
      CommandGraph graph;
      if (tree) {
        const std::vector<uint16_t> zeros(size_t{kStateRows} * channels);
        const std::vector<MetalBuffer> before{upload(backend, zeros)}, after{upload(backend, zeros)};
        const std::array<ops::LaneRows, 1> lane{{{0, rows}}};
        const ops::ShortConvBuffers buffers{inputBuffer, tapsBuffer, {}, 0, residualBuffer, output};
        ops::ShortConvolution::addConvolution(graph, buffers, {channels, 0}, ops::ShortConvOutput::Sum,
                                              ops::laneTable({before, after}), {0, channels}, laneRowsOf(backend, lane),
                                              {1, rows, rows});
      } else {
        graph.add("conv_precision_test", {inputBuffer, tapsBuffer, residualBuffer, output}, channels,
                  {rows, (channels + 255) / 256, 1}, {256, 1, 1});
      }
      run(backend, graph);
      const auto got = download<float>(output, size_t{rows} * channels);
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t ch = 0; ch < channels; ++ch) {
          double sum = 0;
          for (uint32_t k = 0; k < kTaps; ++k)
            sum += double(taps[size_t{ch} * kTaps + (kTaps - 1 - k)]) *
                   (r >= k ? double(input[size_t{r - k} * channels + ch]) : 0.0);
          const double y = (sum + input[size_t{r} * channels + ch]) / std::sqrt(double(kTaps + 1));
          // In bf16 steps of y, the rounding the kernel takes.
          const double step = std::max(std::fabs(y), 1e-30) / 128;
          const double error = std::fabs((got[size_t{r} * channels + ch] - residual[size_t{r} * channels + ch]) - y) / step;
          convMax[tree] = std::max(convMax[tree], error);
          convMean[tree] += error / (double(rows) * channels);
        }
    }
    std::printf("  convolution, magnitude %g: %.3g / %.3g bf16 steps against %.3g / %.3g\n", magnitude, convMax[0],
                convMean[0], convMax[1], convMean[1]);
    noWorse &= convMax[1] <= 1.1 * convMax[0] + 1e-9 && convMean[1] <= 1.1 * convMean[0] + 1e-12;
  }
  check(noWorse, "the mix and the convolution no less accurate against fp64 than 1.7.4's, at magnitudes 1e-3 to 1e3");
}

// A decode step's FFN mix running its mixer's output convolution
// (BlockResidualStates::convolution, the _convolved kernels) against that
// convolution's own dispatch (Sum along the lanes' trees) and then the mix of
// its rows: Inkling-2-Mini's FFN mix (one query over three states), for its
// gate or through its norm. Two lanes and a row of no lane (a tree of 8 rows,
// as convTreeTest's, and a chain of 3) on a residual; five lanes (those two,
// then chains of 1, 5 and 2) and two rows of no lane; a lane of 16 rows at a
// block boundary (no residual); a lane of one row; eight lanes of 9 rows.
// Uninstrumented (`exact`) the current rows and every output bit for bit,
// under shader validation, which compiles the kernels apart, within a bf16
// step; the tape, copies, bit for bit either way; in one dispatch; a row of no
// lane's current row and tape not written. The five lanes take 40 draws
// uninstrumented: where the compiler fused the mix's sums in one kernel and
// not in the other, an M6 rounded one in 240,000 of the gates' rows' values
// apart.
void convolvedMixTest(MetalBackend &backend, bool exact) {
  struct Case {
    std::string name;
    std::vector<ops::LaneRows> lanes;
    uint32_t rows;
    bool residual;
    uint32_t draws = 1;
  };
  std::vector<Case> cases{{"two lanes and a row of no lane", {{0, 8}, {8, 3}}, 12, true},
                          {"five lanes and two rows of no lane",
                           {{0, 8}, {8, 3}, {11, 1}, {12, 5}, {17, 2}},
                           21,
                           true,
                           exact ? 40u : 1u},
                          {"a lane of 16 rows at a block boundary", {{0, 16}}, 16, false},
                          {"a lane of one row", {{0, 1}}, 1, true}};
  Case wide{"eight lanes of 9 rows", {}, 72, true};
  for (uint32_t l = 0; l < 8; ++l) wide.lanes.push_back({l * 9, 9});
  cases.push_back(wide);
  constexpr uint32_t hidden = 2304, stack = 2;
  constexpr uint16_t kSentinel = 0x7FC1;
  for (const Case &k : cases) {
    std::mt19937 rng(97 + k.rows);
    // Over the draws, without and through a norm.
    std::array<bool, 2> alike{true, true}, kept{true, true};
    for (uint32_t draw = 0; draw < k.draws; ++draw) {
      const uint32_t rows = k.rows, lanes = static_cast<uint32_t>(k.lanes.size());
      const ops::ShortConvShape shape{hidden, 0};
      const ops::ShortConvState state{128, hidden + 384};
      const ConvCase c = convCase(rng, shape, state, rows, lanes);
      std::vector<ops::TreeRow> tree(rows, splash::test::chainRow(0));
      std::vector<bool> inLane(rows, false);
      for (uint32_t l = 0; l < lanes; ++l)
        for (uint32_t r = 0; r < k.lanes[l].rows; ++r) {
          const uint32_t first = k.lanes[l].first;
          const uint32_t parent =
              l == 0 && k.lanes[l].rows == 8 ? std::array<uint32_t, 8>{0, 0, 1, 2, 3, 1, 5, 0}[r] : r - 1;
          tree[first + r] = r ? ops::TreeRow{tree[first + parent].ancestors | 1u << r,
                                             static_cast<uint16_t>(parent),
                                             static_cast<uint16_t>(tree[first + parent].depth + 1)}
                              : splash::test::chainRow(0);
          inLane[first + r] = true;
        }
      std::vector<MetalBuffer> in;
      for (uint32_t l = 0; l < lanes; ++l) in.push_back(upload(backend, bf16s(c.states[l])));
      const MetalBuffer input = upload(backend, bf16s(c.input)), taps = upload(backend, c.taps),
                        residual = k.residual ? upload(backend, bf16s(c.residual)) : MetalBuffer{},
                        treeBuffer = upload(backend, tree), layout = laneRowsOf(backend, k.lanes);
      const ops::LayoutRows layoutRows{lanes, rows, splash::test::mostRows(k.lanes)};
      const uint32_t planeRows = rows + 3;
      const MetalBuffer stackRows = upload(backend, bf16s(randoms(rng, size_t{planeRows} * stack * hidden, 1.0f))),
                        queries = upload(backend, randoms(rng, hidden, 0.2f));
      const ops::NormWeights norm{upload(backend, randoms(rng, hidden, 0.5f)), true};
      // The current rows before: what a row of no lane mixes.
      const std::vector<float> current = randoms(rng, size_t{rows} * hidden, 3.0f);
      const ops::BlockResidualShape mixShape{hidden, stack, 1};
      for (const bool normed : {false, true}) {
        struct Run {
          MetalBuffer current, tape, output, normalized, gates;
          size_t dispatches = 0;
        };
        const auto runMix = [&](bool fused) {
          Run r{upload(backend, current),
                upload(backend, std::vector<uint16_t>(size_t{rows} * state.stride, kSentinel)),
                scratch(backend, size_t{rows} * hidden * 4),
                upload(backend, std::vector<uint16_t>(size_t{rows} * hidden, kSentinel)),
                scratch(backend, size_t{rows} * sizeof(MessageGateRow))};
          const ops::ShortConvBuffers buffers{input, taps, {}, 0, residual, r.current};
          const ops::ShortConvVerify convolution{
              buffers, shape, ops::laneTable({in}), state, layout, layoutRows, treeBuffer, r.tape};
          CommandGraph graph;
          if (!fused)
            ops::ShortConvolution::addConvolution(graph, buffers, shape, ops::ShortConvOutput::Sum, convolution.matrices,
                                                  state, layout, layoutRows, {}, treeBuffer, r.tape);
          const ops::BlockResidualStates states{stackRows, planeRows, r.current, true, fused ? &convolution : nullptr};
          if (normed) {
            ops::BlockResidualMix::addMixNorm(graph, states, queries, std::span(&norm, 1), std::span(&r.normalized, 1),
                                              mixShape, rows);
          } else {
            ops::BlockResidualMix::addMix(graph, states, queries, r.output, r.gates, mixShape, rows);
          }
          r.dispatches = graph.dispatches().size();
          run(backend, graph);
          return r;
        };
        const std::string scope = std::string("block residual mix running its convolution (") + k.name +
                                  (normed ? ", through its norm)" : ", for its gate)");
        const Run before = runMix(false);
        const Run fused = runMix(true);
        const auto values = size_t{rows} * hidden, tapeValues = size_t{rows} * state.stride;
        const auto gotCurrent = download<float>(fused.current, values),
                   wantCurrent = download<float>(before.current, values);
        const auto gotTape = download<uint16_t>(fused.tape, tapeValues),
                   wantTape = download<uint16_t>(before.tape, tapeValues);
        const auto gotOutput = download<float>(fused.output, values),
                   wantOutput = download<float>(before.output, values);
        const auto gotNormalized = download<uint16_t>(fused.normalized, values),
                   wantNormalized = download<uint16_t>(before.normalized, values);
        const auto gotGates = download<MessageGateRow>(fused.gates, rows),
                   wantGates = download<MessageGateRow>(before.gates, rows);
        // The tape holds copies of the inputs, and its columns past the
        // convolution's their sentinels: bit for bit either way.
        bool &same = alike[normed], &untouched = kept[normed];
        same &= gotTape == wantTape && fused.dispatches == 1 && before.dispatches == 2;
        for (size_t i = 0; i < values; ++i) {
          same &= gotCurrent[i] == wantCurrent[i] ||
                  (!exact && (closeF32(gotCurrent[i], wantCurrent[i]) || closeBf16(gotCurrent[i], wantCurrent[i])));
          same &= gotNormalized[i] == wantNormalized[i] ||
                  (!exact && closeBf16(f32(gotNormalized[i]), f32(wantNormalized[i])));
          if (!normed) same &= gotOutput[i] == wantOutput[i] || (!exact && closeBf16(gotOutput[i], wantOutput[i]));
        }
        for (uint32_t r = 0; !normed && r < rows; ++r) {
          const float one = gotGates[r].input_inverse[0], other = wantGates[r].input_inverse[0];
          same &= one == other || (!exact && std::fabs(one - other) <= 1e-5f * other);
        }
        for (uint32_t r = 0; r < rows; ++r) {
          if (inLane[r]) continue;
          for (uint32_t col = 0; col < state.stride; ++col)
            untouched &= gotTape[size_t{r} * state.stride + col] == kSentinel;
          for (uint32_t d = 0; d < hidden; ++d)
            untouched &= gotCurrent[size_t{r} * hidden + d] == current[size_t{r} * hidden + d];
        }
        if (draw + 1 < k.draws) continue;
        check(same,
              scope + (exact ? ": the current rows, the tape and the outputs bit for bit as the convolution's and "
                               "the mix's dispatches', in one"
                             : ": the current rows, the tape and the outputs within a bf16 step of the convolution's "
                               "and the mix's dispatches', in one"));
        check(untouched, scope + ": no row of no lane convolved");
      }
    }
  }
}

// A call's gates on the same rows (MessageGateInput): x rows of a mix of
// three queries, and four messages of a row, each a mix of the pass before's
// two states by its coefficients (MessageGateRow, its scalars and the x's
// computed here in fp64); gate g's x query `column(g)` (a full layer's q, k
// and v each its own; a sliding layer's all query 0) and its message g, each
// of its own weights (of bf16 values, as the bf16 checkpoint's are, stored as
// a GGUF keeps them: F32 or BF16 rows), norm and output; `hidden` values a
// row, Inkling-2-Mini's by default.
struct GateCase {
  static constexpr uint32_t kHidden = 2304, kRank = MESSAGE_GATE_RANK;
  uint32_t rows = 0, gates = 0;
  bool sharedX = false;
  uint32_t hidden = kHidden, planeRows = 0;
  std::vector<float> x, states;
  std::vector<MessageGateRow> scalars;
  std::vector<std::vector<float>> down, forget, gain, norm;

  GateCase(std::mt19937 &rng, uint32_t rows_, uint32_t gates_, bool sharedX_, uint32_t hidden_ = kHidden)
      : rows(rows_), gates(gates_), sharedX(sharedX_), hidden(hidden_), planeRows(rows_ + 5), scalars(rows_) {
    x = randoms(rng, size_t{rows} * 3 * hidden, 1.5f);
    states = bf16Values(randoms(rng, size_t{MESSAGE_GATE_MESSAGE_STATES} * planeRows * hidden, 3.0f));
    std::uniform_real_distribution<float> coefficient(0.05f, 0.3f);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t m = 0; m < MESSAGE_GATE_MESSAGES; ++m) {
        for (float &value : scalars[r].coefficients[m]) value = coefficient(rng);
        scalars[r].message_inverse[m] = static_cast<float>(inverseRms(message(m, r).data(), hidden));
        scalars[r].input_inverse[m] =
            m < 3 ? static_cast<float>(inverseRms(&x[(size_t{r} * 3 + m) * hidden], hidden)) : NAN;
      }
    }
    for (uint32_t g = 0; g < gates; ++g) {
      down.push_back(bf16Values(randoms(rng, size_t{kRank} * 2 * hidden, 0.02f)));
      forget.push_back(bf16Values(randoms(rng, size_t{hidden} * kRank, 0.1f)));
      gain.push_back(bf16Values(randoms(rng, size_t{hidden} * kRank, 0.1f)));
      norm.push_back(randoms(rng, hidden, 0.5f));
    }
  }
  [[nodiscard]] uint32_t column(uint32_t g) const { return sharedX ? 0 : g; }
  // Row r's message m, its two states by its coefficients.
  [[nodiscard]] std::vector<double> message(uint32_t m, uint32_t r) const {
    std::vector<double> out(hidden);
    for (uint32_t s = 0; s < MESSAGE_GATE_MESSAGE_STATES; ++s)
      for (uint32_t d = 0; d < hidden; ++d)
        out[d] += double(scalars[r].coefficients[m][s]) * states[(size_t{s} * planeRows + r) * hidden + d];
    return out;
  }
  [[nodiscard]] ops::MessageGateWeights weights(MetalBackend &backend, uint32_t g, bool bfloat16) const {
    const auto rows = [&](const std::vector<float> &values, uint32_t outputs, uint32_t inputs) {
      return bfloat16 ? ops::QuantizedSegment::rows(GGUF_FMT_BF16, outputs, inputs, upload(backend, bf16s(values)))
                      : ops::QuantizedSegment::floats(outputs, inputs, upload(backend, values));
    };
    return {rows(down[g], kRank, 2 * hidden), rows(forget[g], hidden, kRank), rows(gain[g], hidden, kRank)};
  }
  // Gate g's row r against fp64, with the source's bf16 roundings of the
  // down projection's input and output, before the norm's weights' rounding.
  [[nodiscard]] std::vector<double> reference(uint32_t g, uint32_t r) const {
    const float *xr = &x[(size_t{r} * 3 + column(g)) * hidden];
    const std::vector<double> mr = message(g, r);
    const double xs = inverseRms(xr, hidden), ms = inverseRms(mr.data(), hidden);
    std::vector<double> concat(2 * hidden), low(kRank);
    for (uint32_t d = 0; d < hidden; ++d) {
      concat[d] = roundBf16(xr[d] * xs);
      concat[hidden + d] = roundBf16(mr[d] * ms);
    }
    for (uint32_t k = 0; k < kRank; ++k) {
      double dot = 0;
      for (uint32_t i = 0; i < 2 * hidden; ++i) dot += down[g][size_t{k} * 2 * hidden + i] * concat[i];
      low[k] = roundBf16(dot);
    }
    std::vector<double> v(hidden);
    for (uint32_t d = 0; d < hidden; ++d) {
      double f = 0, e = 0;
      for (uint32_t k = 0; k < kRank; ++k) {
        f += forget[g][size_t{d} * kRank + k] * low[k];
        e += gain[g][size_t{d} * kRank + k] * low[k];
      }
      v[d] = (1 - std::tanh(f)) * xr[d] + std::tanh(e) * mr[d];
    }
    const double inverse = inverseRms(v.data(), hidden);
    for (uint32_t d = 0; d < hidden; ++d) v[d] *= inverse * norm[g][d];
    return v;
  }
};

// A case in buffers, and the scratch of its gates' calls, the counters zero.
struct GateRun {
  const GateCase &c;
  MetalBuffer x, states, scalars, sums, gated, squares, counters;
  std::vector<MetalBuffer> norms;
  GateRun(MetalBackend &backend, const GateCase &of) : c(of) {
    x = upload(backend, c.x);
    states = upload(backend, bf16s(c.states));
    scalars = upload(backend, c.scalars);
    for (const auto &norm : c.norm) norms.push_back(upload(backend, norm));
    const ops::MessageGateScratchBytes bytes = ops::MessageGate::scratchBytes(c.gates, c.hidden, c.rows);
    sums = scratch(backend, bytes.sums);
    gated = scratch(backend, bytes.gated);
    squares = scratch(backend, bytes.squares);
    counters = upload(backend, std::vector<uint32_t>(bytes.counters / sizeof(uint32_t), 0));
  }
  // The call's gates of `weights` over its first `rows` rows by `plan`: each
  // gate's bf16 rows, gate after gate.
  std::vector<std::vector<uint16_t>> operator()(MetalBackend &backend, std::span<const ops::MessageGateWeights> weights,
                                                uint32_t rows, const ops::MessageGatePlan &plan) const {
    std::vector<ops::MessageGateInput> gates;
    for (uint32_t g = 0; g < c.gates; ++g)
      gates.push_back({weights[g], {norms[g], true}, c.column(g), g, scratch(backend, size_t{rows} * c.hidden * 2)});
    CommandGraph graph;
    ops::MessageGate::add(graph, {x, 3, states, c.planeRows, scalars, sums, gated, squares, counters}, gates, c.hidden,
                          rows, plan);
    run(backend, graph);
    std::vector<std::vector<uint16_t>> out;
    for (const ops::MessageGateInput &gate : gates) out.push_back(download<uint16_t>(gate.output, size_t{rows} * c.hidden));
    return out;
  }
  [[nodiscard]] bool countersAtZero() const {
    const auto values = download<uint32_t>(counters, counters.sizeBytes() / sizeof(uint32_t));
    return std::all_of(values.begin(), values.end(), [](uint32_t value) { return value == 0; });
  }
};

std::string gatePlanName(const ops::MessageGatePlan &plan) {
  return std::string(plan.matrix ? "accelerators" : "simdgroups") + ", " + std::to_string(plan.splits) + " splits, " +
         std::to_string(plan.slices) + " slices";
}
// Every form of the gates' kernels the device runs, of weights of either
// format: the simdgroups' tiles, and of BF16 the accelerators', whose operand
// layout is Apple10's and Apple11's; whole and shared among threadgroups, the
// down projection's 36 parts in even shares and in uneven ones (7 and 17
// splits), as plans share them. Those of one set of kernels and one number of
// splits stand together.
std::vector<ops::MessageGatePlan> gatePlans(MetalBackend &backend, bool bfloat16) {
  std::vector<ops::MessageGatePlan> plans{{false, 12, 1}, {false, 12, 3}, {false, 12, 18}, {false, 1, 1}, {false, 1, 4},
                                          {false, 36, 6}, {false, 7, 1},  {false, 17, 3}};
  if (bfloat16 && backend.capabilities().gpuClass() != splash::GpuClass::Apple9 &&
      backend.capabilities().gpuClass() != splash::GpuClass::Apple8)
    plans.insert(plans.end(), {{true, 1, 1}, {true, 18, 1}, {true, 7, 1}, {true, 17, 1}});
  return plans;
}

// Each gate of a call of one or three gates (a layer's FFN gate; its q, k and
// v gates of x queries of their own or of one) against fp64 with the source's
// bf16 roundings of the down projection's input and output, by every form of
// the kernels, of F32 weights and of BF16: the counters back at zero, and the
// forms of one set of kernels and one number of splits the same bits (`exact`:
// uninstrumented, which shader validation, compiling each kernel apart, does
// not keep), as the simdgroups' are of weights of either format, whose values
// and so every product are the same. Inkling-2-Mini's hidden, or fewer
// workers' columns.
void gateTest(MetalBackend &backend, uint32_t rows, uint32_t gates, bool sharedX, bool exact,
              uint32_t hidden = GateCase::kHidden) {
  std::mt19937 rng(31 + gates + (sharedX ? 7 : 0) + hidden);
  const GateCase c(rng, rows, gates, sharedX, hidden);
  const GateRun rowsOf(backend, c);
  std::vector<std::vector<double>> want;
  for (uint32_t g = 0; g < gates; ++g)
    for (uint32_t r = 0; r < rows; ++r) want.push_back(c.reference(g, r));
  const std::string kind = gates == 1 ? "" : sharedX ? " of one x" : " of three x";
  const std::string scope = "message gates, " + std::to_string(gates) + " a call" + kind + ", of " +
                            std::to_string(rows) + " rows" +
                            (hidden == GateCase::kHidden ? "" : " of " + std::to_string(hidden) + " values");
  std::map<std::pair<bool, uint32_t>, std::vector<std::vector<uint16_t>>> first;  // a set of kernels' by its splits
  bool same = true;
  for (const bool bfloat16 : {false, true}) {
    std::vector<ops::MessageGateWeights> weights;
    for (uint32_t g = 0; g < gates; ++g) weights.push_back(c.weights(backend, g, bfloat16));
    for (const ops::MessageGatePlan &plan : gatePlans(backend, bfloat16)) {
      const auto got = rowsOf(backend, weights, rows, plan);
      bool ok = rowsOf.countersAtZero();
      for (uint32_t g = 0; g < gates; ++g)
        for (uint32_t r = 0; r < rows; ++r)
          for (uint32_t d = 0; d < hidden; ++d)
            ok &= closeBf16(f32(got[g][size_t{r} * hidden + d]), want[size_t{g} * rows + r][d], 2e-3);
      check(ok, scope + ", through their norms, " + (bfloat16 ? "BF16" : "F32") + " weights (" + gatePlanName(plan) + ")");
      same &= first.try_emplace({plan.matrix, plan.splits}, got).first->second == got;
    }
  }
  if (exact) check(same, scope + ": the same bits by every form of one set of kernels and splits");
}

// A row's gated rows are the same bits whatever its call's rows, as a lane's
// rows are whatever lanes run beside it: calls of the first 1, 2, 3, 8, 13,
// 16, 17, 33 and 40 rows of the same 40, by every form. Uninstrumented alone.
void gateRowBitsTest(MetalBackend &backend) {
  std::mt19937 rng(43);
  constexpr uint32_t most = 40, gates = 3;
  const GateCase c(rng, most, gates, false);
  const GateRun rowsOf(backend, c);
  for (const bool bfloat16 : {false, true}) {
    std::vector<ops::MessageGateWeights> weights;
    for (uint32_t g = 0; g < gates; ++g) weights.push_back(c.weights(backend, g, bfloat16));
    bool same = true;
    for (const ops::MessageGatePlan &plan : gatePlans(backend, bfloat16)) {
      const auto all = rowsOf(backend, weights, most, plan);
      for (const uint32_t rows : {1u, 2u, 3u, 8u, 13u, 16u, 17u, 33u}) {
        const auto few = rowsOf(backend, weights, rows, plan);
        for (uint32_t g = 0; g < gates; ++g) same &= std::equal(few[g].begin(), few[g].end(), all[g].begin());
      }
    }
    check(same, std::string("message gates, 3 a call, ") + (bfloat16 ? "BF16" : "F32") +
                    " weights: a row's bits the same in a call of 1, 2, 3, 8, 13, 16, 17, 33 and 40 rows");
  }
}

// The gates of `rows` rows through the reference path, a gate at a time: its
// rows' and messages' norms and concatenation (message_gate_test_prepare)
// into bf16 rows [rows][2 hidden], its down projection into bf16 rank values
// and its forget and gain projections into fp32 rows on the simdgroup float
// tile (ops::addGgufFloat), and its gated rows' norm (message_gate_test_norm)
// into its output.
std::vector<std::vector<uint16_t>> referenceGates(MetalBackend &backend, const GateCase &c,
                                                  std::span<const ops::MessageGateWeights> weights) {
  const uint32_t rows = c.rows, hidden = c.hidden, rank = GateCase::kRank;
  std::vector<float> messages;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t m = 0; m < MESSAGE_GATE_MESSAGES; ++m)
      for (const double value : c.message(m, r)) messages.push_back(static_cast<float>(value));
  const MetalBuffer x = upload(backend, c.x), message = upload(backend, messages),
                    concat = scratch(backend, size_t{rows} * 2 * hidden * 2), low = scratch(backend, size_t{rows} * rank * 2),
                    forget = scratch(backend, size_t{rows} * hidden * 4), gain = scratch(backend, size_t{rows} * hidden * 4);
  const ops::FloatPlan plan;
  CommandGraph graph;
  std::vector<MetalBuffer> outputs;
  for (uint32_t g = 0; g < c.gates; ++g) {
    outputs.push_back(scratch(backend, size_t{rows} * hidden * 2));
    const MessageGateReferenceParams p{rows, hidden, 3 * hidden, c.column(g) * hidden, 4 * hidden, g * hidden, rank};
    graph.add("message_gate_test_prepare", {x, message, concat}, p, {rows, 1, 1}, {MESSAGE_GATE_REFERENCE_THREADS, 1, 1});
    ops::addGgufFloat(graph, concat, weights[g].down, low, rows, rank, 0, ops::FloatOutput::BFloat16, plan);
    const std::array projections{ops::FloatProjection{&weights[g].forget, forget, hidden, 0, plan},
                                 ops::FloatProjection{&weights[g].gain, gain, hidden, 0, plan}};
    ops::addGgufFloat(graph, low, projections, rows, ops::FloatOutput::Float32);
    graph.add("message_gate_test_norm", {x, message, forget, gain, upload(backend, c.norm[g]), outputs.back()}, p,
              {rows, 1, 1}, {MESSAGE_GATE_REFERENCE_THREADS, 1, 1});
  }
  run(backend, graph);
  std::vector<std::vector<uint16_t>> out;
  for (const MetalBuffer &output : outputs) out.push_back(download<uint16_t>(output, size_t{rows} * hidden));
  return out;
}

// The gates' kernels against the reference path, which rounds where they do
// (dev/tests/engine/message_gate_reference.h), on the same 200 rows of three
// gates: the accelerators' and the simdgroups', value by value. What moves is
// the order of the sums, and through it now and then the bf16 rounding of a
// normalized input or a rank value, which moves its row's every value by a
// little of the row's size: a difference counts in bf16 steps of the larger
// of the two values and their row's root mean square (a value near zero moves
// by its row's steps, not its own). A gate that read another row, message,
// column, rank value or gate's weights moves values by their row's size,
// hundreds of steps.
constexpr double kPathsSteps = 2, kPathsShare = 3.2e-3;
void gatePathsTest(MetalBackend &backend) {
  std::mt19937 rng(37);
  const uint32_t rows = 200, gates = 3, hidden = GateCase::kHidden;
  const GateCase c(rng, rows, gates, false);
  const GateRun rowsOf(backend, c);
  std::vector<ops::MessageGateWeights> weights;
  for (uint32_t g = 0; g < gates; ++g) weights.push_back(c.weights(backend, g, true));
  const auto reference = referenceGates(backend, c, weights);
  const auto compare = [&](const std::vector<std::vector<uint16_t>> &other, const std::string &name) {
    double steps = 0;
    size_t differ = 0, values = 0;
    for (uint32_t g = 0; g < gates; ++g) {
      const auto &a = reference[g], &b = other[g];
      values += a.size();
      for (uint32_t r = 0; r < rows; ++r) {
        double squares = 0;
        for (uint32_t d = 0; d < hidden; ++d) {
          const double value = f32(a[size_t{r} * hidden + d]);
          squares += value * value;
        }
        const double size = std::sqrt(squares / hidden);
        for (size_t i = size_t{r} * hidden; i < size_t{r + 1} * hidden; ++i) {
          if (a[i] == b[i]) continue;
          ++differ;
          const double larger = std::max({std::fabs(double(f32(a[i]))), std::fabs(double(f32(b[i]))), size});
          int exponent = 0;
          std::frexp(larger, &exponent);
          steps = std::max(steps, std::fabs(double(f32(a[i])) - f32(b[i])) / std::ldexp(1.0, exponent - 8));
        }
      }
    }
    const double share = double(differ) / values;
    check(steps <= kPathsSteps && share <= kPathsShare,
          "message gates, 3 a call, of " + std::to_string(rows) + " rows: the reference path's rows and the " + name +
              "': " + std::to_string(differ) + " of " + std::to_string(values) + " values differ, at most " +
              std::to_string(steps) + " bf16 steps (bounds " + std::to_string(kPathsShare) + " of them, " +
              std::to_string(kPathsSteps) + " steps)");
  };
  compare(rowsOf(backend, weights, rows, {.matrix = false}), "simdgroups");
  if (backend.capabilities().gpuClass() != splash::GpuClass::Apple9 &&
      backend.capabilities().gpuClass() != splash::GpuClass::Apple8)
    compare(rowsOf(backend, weights, rows, {.matrix = true}), "accelerators");
}

// MessageGate::add refuses, saying why, the calls the kernels do not take,
// which no Inkling-2-Mini checkpoint makes (its target checks a layer's gates
// at load): gates of F32 and BF16 rows in one call, another rank, and a
// hidden of no whole runs of MESSAGE_GATE_ROW_COLUMNS or of more workers than
// a tile holds.
void gateRefusalTest() {
  const auto refused = [&](uint32_t hidden, uint32_t rank, bool mixed, const std::string &why) {
    const auto rows = [&](uint32_t outputs, uint32_t inputs, bool bfloat16) {
      return bfloat16 ? ops::QuantizedSegment::rows(GGUF_FMT_BF16, outputs, inputs, {})
                      : ops::QuantizedSegment::floats(outputs, inputs, {});
    };
    std::vector<ops::MessageGateWeights> gates;
    for (uint32_t g = 0; g < 3; ++g) {
      const bool bfloat16 = mixed && g > 0;
      gates.push_back({rows(rank, 2 * hidden, bfloat16), rows(hidden, rank, bfloat16), rows(hidden, rank, bfloat16)});
    }
    try {
      ops::MessageGate::requireWeights(gates, hidden);
    } catch (const std::invalid_argument &error) {
      return std::string(error.what()).find(why) != std::string::npos;
    }
    return false;
  };
  check(refused(GateCase::kHidden, GateCase::kRank, true, "all of one format") &&
            refused(GateCase::kHidden, 32, false, "[64][2 hidden]") &&
            refused(256, GateCase::kRank, false, "whole runs of 384 values") &&
            refused(2688, GateCase::kRank, false, "at most 2304"),
        "message gates the kernels do not take refused, saying why: F32 and BF16 in one call, a rank of 32, a hidden "
        "of 256 and of 2688");
}

// The finish of rows of logits: the softcap below `tokens`, -inf past it.
void logitFinishTest(MetalBackend &backend) {
  std::mt19937 rng(3);
  const uint32_t vocabulary = 1000, tokens = 937, rows = 3;
  const float softcap = 30.0f;
  const auto logits = randoms(rng, size_t{rows} * vocabulary, 40.0f);
  const MetalBuffer buffer = upload(backend, logits);
  CommandGraph graph;
  ops::LogitFinish::add(graph, buffer, vocabulary, rows, {softcap, tokens});
  run(backend, graph);
  const auto got = download<float>(buffer, size_t{rows} * vocabulary);
  bool ok = true;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t t = 0; t < vocabulary; ++t) {
      const size_t i = size_t{r} * vocabulary + t;
      ok &= t < tokens ? closeF32(got[i], softcap * std::tanh(double(logits[i]) / softcap))
                       : got[i] == -std::numeric_limits<float>::infinity();
    }
  check(ok, "logit finish: 30 tanh(l / 30) for the tokens, -inf for the padding rows");
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    try {
      const bool bitwise = argc == 3 && std::string(argv[2]) == "bitwise";
      if (argc != 2 && !bitwise) throw std::runtime_error("usage: convolution-mix-kernels METALLIB [bitwise]");
      // Uninstrumented, what is to be the same bits is compared exactly: shader validation compiles the kernels
      // apart. The suite runs the tests both ways.
      const bool exact = !splash::test::shaderValidation();
      if (bitwise && !exact) throw std::runtime_error("bitwise runs without shader validation");
      MetalBackend backend(argv[1]);
      // A key or value projection's dynamic convolution (8 heads of 128) and
      // an output's static one.
      for (const ops::ShortConvShape shape : {ops::ShortConvShape{2304, 0}, ops::ShortConvShape{1024, 8}}) {
        convPromptTest(backend, shape);
        convTreeTest(backend, shape);
      }
      combineConvolutionTest(backend, exact);
      // A sliding layer's keys and values (static taps) and a full layer's
      // (dynamic).
      for (const ops::ShortConvShape shape : {ops::ShortConvShape{1024, 0}, ops::ShortConvShape{1024, 8}}) {
        for (const bool oneProjection : {false, true}) convPairTest(backend, shape, oneProjection, exact);
        convPromptPairTest(backend, shape, exact);
      }
      convPairRefusals(backend);
      for (const bool currentFloat : {false, true}) {
        for (const uint32_t queries : {1u, 2u, 3u})
          for (uint32_t stack = 0; stack <= 4; ++stack)
            for (const uint32_t rows : {1u, 37u}) mixTest(backend, stack, queries, currentFloat, rows);
      }
      mixNormHardRowsTest(backend, exact);
      convolvedMixTest(backend, exact);
      mixConvPrecisionTest(backend);
      normEpilogueTest(backend);
      // Rows short of a fragment, of whole fragments and tiles, and past them, and rows of fewer workers.
      for (const uint32_t rows : {1u, 8u, 13u, 16u, 47u}) {
        gateTest(backend, rows, 1, true, exact);
        gateTest(backend, rows, 3, false, exact);
      }
      gateTest(backend, 21, 3, true, exact);
      for (const uint32_t hidden : {384u, 768u}) gateTest(backend, 21, 3, false, exact, hidden);
      if (exact) gateRowBitsTest(backend);
      gatePathsTest(backend);
      gateRefusalTest();
      logitFinishTest(backend);
    } catch (const std::exception &error) {
      std::cerr << "convolution and mix kernel test error: " << error.what() << '\n';
      return 1;
    }
  }
  if (failures) {
    std::cout << "convolution and mix kernel tests FAILED (" << failures << " failures)\n";
    return 1;
  }
  std::cout << "convolution and mix kernel tests PASS\n";
  return 0;
}
