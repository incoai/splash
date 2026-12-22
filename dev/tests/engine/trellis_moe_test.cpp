#include "FitqFixture.hpp"
#include "LinearNumerics.hpp"
#include "MoeStep.hpp"
#include "OqhFixture.hpp"
#include "TestBuffers.hpp"
#include "TestFiles.hpp"
#include "model/FitqCheckpoint.hpp"
#include "model/GgufPreparation.hpp"
#include "metal/abi/TrellisMoe.h"
#include "ops/ExecutionPlans.hpp"
#include "ops/KernelSelection.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <iostream>
#include <random>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

// The oQh expert passes of a MoE block (ops/MoE.cpp addTrellisExperts) against a CPU reference of each grouped row,
// a stage at a time (the rows each rotation stored, each pass's outputs of those rows, the combine of the down
// outputs), on tiles of one to four 16-row fragments, in registers and staged (a device without the matrix tile), on
// the decode, verify and prefill plans selectMoe gives a trellis block; and a streamed expert's load of each code
// (moe_trellis_load) against the fixture's oQh v2 words. The reference decodes with OqhFixture.hpp's, apart from the
// kernels' trellis_bytes.
namespace {
using namespace splash;
using namespace splash::ops;
using test::require;

template <typename Params> Params paramsOf(const metal::ComputeDispatch &dispatch) {
  require(dispatch.bytes.size() == 1 && dispatch.bytes[0].index == dispatch.buffers.size() &&
              dispatch.bytes[0].sizeBytes == sizeof(Params),
          "wrong MoE parameter binding");
  Params params;
  std::memcpy(&params, dispatch.bytes[0].data, sizeof(params));
  return params;
}

void hadamard(std::vector<double> &v, uint32_t size) {
  for (uint32_t step = 1; step < size; step *= 2)
    for (size_t i = 0; i < v.size(); i += 2 * step)
      for (uint32_t j = 0; j < step; ++j) {
        const double a = v[i + j], b = v[i + j + step];
        v[i + j] = a + b;
        v[i + j + step] = a - b;
      }
  for (auto &x : v) x /= std::sqrt(double(size));
}

// Half a bf16 step at `value`, the most a rounding to bf16 moves it.
double halfStep(double value) { return 0.5 * test::ulpBf16(float(value)); }

constexpr double kEpsilon = std::numeric_limits<float>::epsilon();

// The n x K values of the tensors' slots by the reference's decode (test::fitqTile), each slot decoded once.
using Decoded = std::map<std::pair<const void *, uint32_t>, std::vector<uint8_t>>;

TrellisExpertSlot slotOf(const QuantizedSegment &weights, uint32_t slot, uint32_t rows) {
  if (weights.trellisCode)
    return {slot * (weights.inputSize / 16) * (rows / 16) * weights.trellisCode, weights.trellisCode};
  return static_cast<const TrellisExpertSlot *>(weights.plane0.contents())[slot];
}

// The values of slot `slot` of `w`, n rows: its tiles' words gathered out of the image's groups of four adjacent
// tiles (K a multiple of 64) into FITQ tiles.
const std::vector<uint8_t> &valuesOf(Decoded &decoded, const QuantizedSegment &w, uint32_t slot, uint32_t n) {
  const auto [at, added] = decoded.try_emplace({w.plane0.contents(), slot});
  if (!added) return at->second;
  const auto [offset, code] = slotOf(w, slot, n);
  const uint32_t k = w.inputSize;
  const auto *words = static_cast<const uint32_t *>(w.plane0.contents()) + offset;
  at->second.resize(size_t{n} * k);
  for (uint32_t i = 0; i < n; i += 16)
    for (uint32_t j = 0; j < k; j += 16) {
      uint32_t tile[TrellisT6];
      const auto *base = words + ((i / 16) * (k / 16) + j / 64 * 4) * code + j / 16 % 4;
      for (uint32_t t = 0; t < code; ++t) tile[t] = base[4 * t];
      const auto values = test::fitqTile(tile, code);
      for (uint32_t v = 0; v < 256; ++v) at->second[size_t{i + v / 16} * k + j + v % 16] = values[v];
    }
  return at->second;
}

// The signs of slot `slot` of `w`, n rows: its K input bits, then its n output bits.
const uint32_t *signsOf(const QuantizedSegment &w, uint32_t slot, uint32_t n) {
  return static_cast<const uint32_t *>(w.plane1.contents()) + slot * ((w.inputSize + n) / 32);
}
double signOf(const uint32_t *signs, uint32_t i) { return (signs[i / 32] >> (i % 32)) & 1u ? -1.0 : 1.0; }

// H (D x) / sqrt(block) of a row `x` in the first bits of `signs`, in double, and in `slack` the most the kernel's
// fp32 rotation may differ from it: log2(block) additions and the product by 1 / sqrt(block), each within half an ulp
// (the reciprocal root a few) of a value no larger than a block's sum of |x| / sqrt(block).
std::vector<double> rotate(std::vector<double> x, const uint32_t *signs, uint32_t block, double &slack) {
  slack = 0;
  for (size_t base = 0; base < x.size(); base += block) {
    double sum = 0;
    for (uint32_t j = 0; j < block; ++j) sum += std::abs(x[base + j]);
    slack = std::max(slack, sum * (std::countr_zero(block) + 8) * 0x1p-24 / std::sqrt(double(block)));
  }
  for (uint32_t i = 0; i < x.size(); ++i) x[i] *= signOf(signs, i);
  hadamard(x, block);
  return x;
}

// One tensor of an expert's slot (metal/abi/TrellisMoe.h) on the rotated row `x` its pass read: the dot with the
// reference's weights, the scales and the output transform, times `factor`, in double. `rss` is the root of each
// output's sum of squares of the products it adds (a 128th of its block's columns', through H128), which the rounding
// of their fp32 accumulation scales with.
std::vector<double> project(Decoded &decoded, const QuantizedSegment &w, uint32_t slot, uint32_t n,
                            const std::vector<double> &x, double factor, std::vector<double> &rss) {
  const uint32_t k = w.inputSize;
  const uint32_t *signs = signsOf(w, slot, n);
  const auto *scales = static_cast<const float *>(w.meta.contents()) + slot * n;
  const std::vector<uint8_t> &values = valuesOf(decoded, w, slot, n);
  const float centre = test::fitqCode(slotOf(w, slot, n).code).centre;
  std::vector<double> y(n), squares(n);
  for (uint32_t i = 0; i < n; ++i) {
    for (uint32_t j = 0; j < k; ++j) {
      const double term = x[j] * (float(values[size_t{i} * k + j]) - centre);
      y[i] += term;
      squares[i] += term * term;
    }
    y[i] *= scales[i];
    squares[i] *= double(scales[i]) * scales[i];
  }
  hadamard(y, TRELLIS_OUTPUT_BLOCK);
  rss.assign(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    double sum = 0;
    for (uint32_t j = 0; j < TRELLIS_OUTPUT_BLOCK; ++j) sum += squares[i - i % TRELLIS_OUTPUT_BLOCK + j];
    rss[i] = std::abs(factor) * std::sqrt(sum / TRELLIS_OUTPUT_BLOCK);
    y[i] *= signOf(signs, k + i) * factor;
  }
  return y;
}

// A bf16 row the kernel stored against the reference's `want`: each value within half a bf16 step of the
// reference's and of slack(i), the most the fp32 arithmetic before the rounding may differ by. Returns the largest
// error, less the half step, in its slack.
template <class Slack>
double compare(const uint16_t *got, const std::vector<double> &want, Slack slack, const std::string &what) {
  double worst = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double most = slack(i) + 1e-30, error = std::abs(test::bf16ToFloat(got[i]) - want[i]);
    const double step = halfStep(std::abs(want[i]) + most);
    require(error <= step + most, what + " differs from the reference at " + std::to_string(i) + " (" +
                                      std::to_string(test::bf16ToFloat(got[i])) + ", " + std::to_string(want[i]) + ")");
    worst = std::max(worst, (error - step) / most);
  }
  return worst;
}

// The values of `count` bf16 values as doubles.
std::vector<double> valuesAt(const uint16_t *row, uint32_t count) {
  std::vector<double> values(count);
  for (uint32_t i = 0; i < count; ++i) values[i] = test::bf16ToFloat(row[i]);
  return values;
}

// `worst` is the largest error of a pass's output on the block, less its bf16 half step, in its fp32 accumulation
// bound.
struct Block {
  MoeShape shape;
  BlockMoeWeights weights;
  mutable Decoded decoded{};
  mutable std::set<uint32_t> routedCodes{};
  mutable double worst = 0;
};

// A trellis block of `experts` experts, top `top` of them a row and a gated shared expert: hidden 1024 or 2048,
// experts of 512, gate/up rotated in blocks of the hidden size, down in 512, routed codes `routed` (gate and up) and
// `down`, the shared expert's T6 and T5. Each expert's slot holds signs of its own, the up's input signs the gate's.
Block makeBlock(metal::MetalBackend &backend, uint32_t hidden, uint32_t experts, uint32_t top, uint32_t routed,
                uint32_t down, uint32_t seed) {
  constexpr uint32_t width = 512;
  Block block{MoeShape{hidden, experts, top, width}, {}};
  block.shape.trellisExperts = true;
  const auto buffer = [&](uint64_t bytes) { return test::sharedBuffer(backend, bytes); };
  const auto segment = [&](uint32_t n, uint32_t k, uint32_t count, uint32_t code) {
    return QuantizedSegment::trellis(code, k, TRELLIS_OUTPUT_BLOCK, count * n, k,
                                     buffer(uint64_t{count} * (n / 16) * (k / 16) * trellis_words(code) * 4),
                                     buffer(uint64_t{count} * (n + k) / 8), buffer(uint64_t{count} * n * 4));
  };
  BlockMoeWeights &w = block.weights;
  w.slots = experts;
  w.router = QuantizedSegment::floats(experts, hidden, buffer(uint64_t{experts} * hidden * 4));
  w.sharedScalarGate = QuantizedSegment::floats(1, hidden, buffer(hidden * 4));
  w.slotTable = buffer(experts * 4);
  w.expertScales = buffer(3 * experts * 4);
  w.gate = {segment(width, hidden, experts, routed), segment(width, hidden, 1, TrellisT6)};
  w.up = {segment(width, hidden, experts, routed), segment(width, hidden, 1, TrellisT6)};
  w.down = {segment(hidden, width, experts, down), segment(hidden, width, 1, TrellisT5)};
  w.fusedTrellisGateUp = true;
  std::mt19937 random(seed);
  const auto number = [&] { return (int(random() % 201) - 100) * .005f; };
  const auto fill = [](const metal::MetalBuffer &buffer, auto value) {
    auto *p = static_cast<decltype(value()) *>(buffer.contents());
    for (uint64_t i = 0; i < buffer.sizeBytes() / sizeof(*p); ++i) p[i] = value();
  };
  fill(w.router.plane0, number);
  fill(w.sharedScalarGate.plane0, number);
  fill(w.expertScales, [&] { return 1.0f + number(); });
  auto *slots = static_cast<uint32_t *>(w.slotTable.contents());
  for (uint32_t i = 0; i < experts; ++i) slots[i] = experts - 1 - i;
  for (const auto *projection : {&w.gate, &w.up, &w.down})
    for (const auto *part : {&projection->routed, &projection->shared}) {
      fill(part->plane0, [&] { return uint32_t(random()); });
      fill(part->plane1, [&] { return uint32_t(random()); });
      fill(part->meta, [&] { return (1.0f + number()) * .001f; });
    }
  // oQh's gate_up_proj: the up's input signs are the gate's, in every slot.
  const auto copyInput = [](const QuantizedSegment &gate, const QuantizedSegment &up, uint32_t count) {
    const uint32_t input = gate.inputSize / 8, stride = input + gate.outputSize / count / 8;
    for (uint32_t i = 0; i < count; ++i)
      std::memcpy(static_cast<uint8_t *>(up.plane1.contents()) + i * stride,
                  static_cast<const uint8_t *>(gate.plane1.contents()) + i * stride, input);
  };
  copyInput(w.gate.routed, w.up.routed, experts);
  copyInput(w.gate.shared, w.up.shared, 1);
  w.chunks = residentExpertChunks(w);
  return block;
}

MoeBuffers buffersFor(metal::MetalBackend &backend, const MoePlan &plan, uint32_t lanes) {
  const auto buffer = [&](uint64_t bytes) { return test::sharedBuffer(backend, bytes); };
  const uint32_t hidden = plan.shape().hiddenSize, rows = plan.rows();
  MoeBuffers b;
  b.input = buffer(uint64_t{plan.inputRows()} * hidden * 2);
  b.residual = buffer(uint64_t{rows} * hidden * 2);
  b.output = buffer(uint64_t{rows} * hidden * 2);
  if (lanes) {
    b.lanes = lanes;
    b.laneRows = buffer(lanes * sizeof(SplashLaneRows));
    // Lanes of 14 rows, packed from row 0 as the selector lays them out, and after them two rows of no lane a lane.
    for (uint32_t lane = 0; lane < lanes; ++lane)
      static_cast<SplashLaneRows *>(b.laneRows.contents())[lane] = {lane * 14, 14};
  }
  for (const MoeScratchField &field : kMoeScratchFields)
    if (const auto bytes = plan.workspace().*field.bytes) b.scratch.*field.buffer = buffer(bytes);
  std::mt19937 random(rows);
  auto *x = static_cast<uint16_t *>(b.input.contents());
  for (uint64_t i = 0; i < uint64_t{plan.inputRows()} * hidden; ++i)
    x[i] = test::floatToBf16((int(random() % 201) - 100) * .005f);
  auto *r = static_cast<uint16_t *>(b.residual.contents());
  for (uint64_t i = 0; i < uint64_t{rows} * hidden; ++i) r[i] = test::floatToBf16((int(random() % 201) - 100) * .002f);
  return b;
}

// A step's stages against the reference, each from what the stage before it stored, so that a stage's bound is its
// own arithmetic's. For every grouped row, in its tile's expert's slot:
// - the gate/up rotation: the rotated row (`gathered`) is H (D x) / sqrt(K) of the route's row of the step within
//   half a bf16 step;
// - the gate and up: each output is the reference's of that stored row within half a bf16 step and the rounding of
//   its fp32 accumulation, eight standard deviations of K partial sums that each round by up to half an ulp (a
//   single chain, the longest order any tile takes): 8 eps sqrt(K / 24) of the root sum of squares of its terms;
// - the down rotation: the rotated row is that of bf16(silu(gate) * up) of the stored gate and up, within half a bf16
//   step and a step of each product that the kernel's exponential, taken to 14 bits, may round the other way;
// - the down: as the gate and up, of the stored down rotation.
// Then each row of the step is its residual plus its routes' stored down rows times their weights, within half a
// bf16 step and the rounding of that fp32 sum. A row of no lane, past the lanes' rows, routes its shared expert alone.
void checkStages(const Block &block, const MoeBuffers &b, const MoePlan &plan, const std::vector<uint16_t> &gathered,
                 const std::string &label) {
  const MoeShape shape = plan.shape();
  const BlockMoeWeights &w = block.weights;
  const uint32_t hidden = shape.hiddenSize, width = w.gate.shared.outputSize, routes = shape.routesPerToken();
  const auto *input = static_cast<const uint16_t *>(b.input.contents());
  const auto *residual = static_cast<const uint16_t *>(b.residual.contents());
  const auto *selected = static_cast<const uint32_t *>(b.scratch.selectedExperts.contents());
  const auto *weights = static_cast<const float *>(b.scratch.routingWeights.contents());
  const auto *groupedRoutes = static_cast<const uint32_t *>(b.scratch.groupedRoutes.contents());
  const auto *routeRows = static_cast<const uint32_t *>(b.scratch.routeRows.contents());
  const auto *slots = static_cast<const uint32_t *>(w.slotTable.contents());
  const auto *scales = static_cast<const float *>(w.expertScales.contents());
  const auto *count = static_cast<const uint32_t *>(b.scratch.tileCount.contents());
  const auto *tiles = static_cast<const MoeTileDescriptor *>(b.scratch.tileDescriptors.contents());
  const auto *gateUp = static_cast<const uint16_t *>(b.scratch.expertIntermediate.contents());
  const auto *rotatedDown = static_cast<const uint16_t *>(b.scratch.groupedInput.contents());
  const auto *down = static_cast<const uint16_t *>(b.scratch.expertOutput.contents());
  const auto accumulation = [](uint32_t k) { return 8 * kEpsilon * std::sqrt(k / 24.0); };
  std::vector<double> rss;
  uint32_t grouped = 0;
  for (uint32_t t = 0; t < count[0]; ++t) {
    const MoeTileDescriptor tile = tiles[t];
    const bool shared = tile.expert == shape.experts;
    require(shared || tile.expert < shape.experts, label + ": invalid expert of a tile");
    const uint32_t slot = shared ? 0 : slots[tile.expert];
    if (!shared) block.routedCodes.insert(slotOf(w.gate.routed, slot, width).code);
    const auto tensor = [&](const BlockExpertProjection &p) -> const QuantizedSegment & {
      return shared ? p.shared : p.routed;
    };
    const auto factor = [&](uint32_t part) {
      return shared ? 1.0 : double(scales[part * shape.experts + tile.expert]);
    };
    for (uint32_t g = tile.first_row; g < tile.first_row + tile.rows; ++g, ++grouped) {
      const uint32_t route = groupedRoutes[g];
      require(route < plan.rows() * routes && selected[route] == tile.expert && routeRows[route] == g,
              label + ": a grouped row is not its route's");
      const std::string row = label + ": grouped row " + std::to_string(g);
      double slack = 0;
      const auto x = rotate(valuesAt(input + size_t{route / routes} * hidden, hidden),
                            signsOf(tensor(w.gate), slot, width), w.gate.routed.rotIn, slack);
      static_cast<void>(compare(gathered.data() + size_t{g} * hidden, x, [&](size_t) { return slack; },
                                row + "'s gate/up rotation"));
      const std::vector<double> stored = valuesAt(gathered.data() + size_t{g} * hidden, hidden);
      for (uint32_t part = 0; part < 2; ++part) {
        const auto want = project(block.decoded, tensor(part ? w.up : w.gate), slot, width, stored, factor(part), rss);
        block.worst = std::max(
            block.worst, compare(gateUp + (size_t{g} * 2 + part) * width, want,
                                 [&](size_t i) { return accumulation(hidden) * rss[i] + kEpsilon * std::abs(want[i]); },
                                 row + (part ? "'s up" : "'s gate")));
      }
      // silu(gate) * up of the stored outputs, and what its bf16 rounding may differ by.
      std::vector<double> product(width);
      double either = 0;
      for (uint32_t i = 0; i < width; ++i) {
        const double gate = test::bf16ToFloat(gateUp[size_t{g} * 2 * width + i]);
        const double exact = gate / (1 + std::exp(-gate)) * test::bf16ToFloat(gateUp[(size_t{g} * 2 + 1) * width + i]);
        const uint16_t low = test::floatToBf16(float(exact - std::abs(exact) * 0x1p-14)),
                       high = test::floatToBf16(float(exact + std::abs(exact) * 0x1p-14));
        product[i] = test::bf16ToFloat(test::floatToBf16(float(exact)));
        if (low != high) either += test::ulpBf16(float(exact));
      }
      const uint32_t block512 = w.down.routed.rotIn;
      const auto rotated = rotate(product, signsOf(tensor(w.down), slot, hidden), block512, slack);
      slack += either / std::sqrt(double(block512));
      static_cast<void>(compare(rotatedDown + size_t{g} * width, rotated, [&](size_t) { return slack; },
                                row + "'s down rotation"));
      const auto want = project(block.decoded, tensor(w.down), slot, hidden,
                                valuesAt(rotatedDown + size_t{g} * width, width), factor(2), rss);
      block.worst = std::max(
          block.worst, compare(down + size_t{g} * hidden, want,
                               [&](size_t i) { return accumulation(width) * rss[i] + kEpsilon * std::abs(want[i]); },
                               row + "'s down"));
    }
  }
  uint32_t routed = 0;
  const auto *out = static_cast<const uint16_t *>(b.output.contents());
  std::vector<double> sum(hidden), magnitude(hidden);
  for (uint32_t r = 0; r < plan.rows(); ++r) {
    for (uint32_t j = 0; j < hidden; ++j) {
      sum[j] = test::bf16ToFloat(residual[size_t{r} * hidden + j]);
      magnitude[j] = std::abs(sum[j]);
    }
    for (uint32_t i = 0; i < routes; ++i) {
      const uint32_t at = r * routes + i, g = routeRows[at];
      const bool left = b.lanes && r >= b.lanes * 14 && i < shape.expertsPerToken;
      require(left ? g == ~0u : g < grouped && groupedRoutes[g] == at,
              label + ": the rows of no lane alone leave their routed experts out");
      if (left) continue;
      ++routed;
      for (uint32_t j = 0; j < hidden; ++j) {
        const double term = double(weights[at]) * test::bf16ToFloat(down[size_t{g} * hidden + j]);
        sum[j] += term;
        magnitude[j] += std::abs(term);
      }
    }
    static_cast<void>(compare(out + size_t{r} * hidden, sum,
                              [&](size_t j) { return (routes + 1) * kEpsilon * magnitude[j]; },
                              label + ": row " + std::to_string(r) + "'s combine"));
  }
  require(routed == grouped, label + ": every grouped row is a route of the step");
}

// The step of `rows` rows (verify lanes of 16 rows when `verified`) on the plan selectMoe gives, every tile on the
// staged instances when `staged` (MoeConfig::trellisStaged, the plan of a device without the matrix tile), and with an
// `expertTile` on it, its strips of 32 columns where `wide` (MoeConfig::trellisWide): its dispatches, and its stages
// against the reference (checkStages). Returns the step's expert tiles' live rows.
std::vector<uint32_t> check(metal::MetalBackend &backend, const Block &block, uint32_t rows, bool verified,
                            bool staged = false, std::optional<MoeExpertTile> expertTile = std::nullopt,
                            bool wide = false) {
  const auto calibration = KernelCalibration::of(backend.capabilities());
  const StepKind step = verified || rows <= kMaximumDecodeTileRows ? StepKind::Decode : StepKind::Prefill;
  MoeConfig config =
      selectMoe(calibration, Int8Activations::On, step, block.shape, block.weights.router.formatId, rows);
  require(config.trellisStaged == (calibration.matmulLanes == MatmulLanes::Pairs),
          "a trellis block stages its weights where the device has no matrix tile");
  if (staged) config.trellisStaged = true;
  if (staged) config.trellisWide = false;
  if (expertTile) config.expertTile = *expertTile, config.trellisWide = wide;
  const MoePlan plan = MoE::plan(block.shape, rows, config);
  require(plan.tileRows() >= 16 && !plan.narrow() && !config.int8Passes && !config.chainedPasses,
          "a trellis block's plan gathers onto 16-row tiles at least");
  MoeBuffers b = buffersFor(backend, plan, verified ? rows / 16 : 0);
  const std::string label =
      std::to_string(rows) + (verified ? " verified rows" : " rows") +
      (config.trellisStaged ? " staged" : config.trellisWide ? " on 32-column strips" : "");
  metal::CommandGraph graph;
  test::addMoeStep(graph, b, block.weights, plan);
  const auto steps = graph.dispatches();
  const auto named = [&](const std::string &name) {
    const auto at = std::find_if(steps.begin(), steps.end(), [&](const auto &d) { return d.pipelineName == name; });
    require(at != steps.end(), label + ": no " + name);
    return *at;
  };
  const std::string tile = std::string("_") + (config.trellisWide ? "w" : config.trellisStaged ? "sm" : "m") +
                           std::to_string(plan.tileRows());
  const auto gather = named("moe_trellis_rotate_b" + std::to_string(block.shape.hiddenSize));
  std::vector<metal::ComputeDispatch> passes;
  std::ranges::copy_if(steps, std::back_inserter(passes),
                       [&](const auto &d) { return d.pipelineName == "moe_trellis_pass" + tile; });
  require(passes.size() == 2, label + ": a gate/up pass and a down pass");
  const auto &gateUp = passes[0], &down = passes[1];
  const auto rotateDown = named("moe_trellis_rotate_b512");
  const auto g = paramsOf<MoeTrellisRotateParams>(gather), d = paramsOf<MoeTrellisRotateParams>(rotateDown);
  require(g.source == MOE_TRELLIS_GATHER && d.source == MOE_TRELLIS_SWIGLU && g.projection == 0 &&
              d.projection == 2 && g.width == block.shape.hiddenSize &&
              d.width == 512 && gather.buffers[6].buffer.sameView(b.scratch.groupedInput) &&
              rotateDown.buffers[0].buffer.sameView(b.scratch.expertIntermediate),
          label + ": wrong trellis rotations");
  const auto p = paramsOf<MoeTrellisPassParams>(gateUp), q = paramsOf<MoeTrellisPassParams>(down);
  require(p.projection == 0 &&
              q.projection == 2 &&
              p.routed_code == block.weights.gate.routed.trellisCode && p.shared_code == TrellisT6 &&
              q.routed_code == block.weights.down.routed.trellisCode && q.shared_code == TrellisT5 &&
              p.sums_offset == g.sums_offset && q.sums_offset == d.sums_offset &&
              gateUp.threadsPerThreadgroup.x == (config.trellisWide
                                                     ? MOE_TRELLIS_WIDE_THREADS
                                                     : moe_trellis_threads(plan.tileRows(), config.trellisStaged)) &&
              gateUp.threadgroups.x == 2 * 512 / TRELLIS_OUTPUT_BLOCK &&
              down.threadgroups.x == block.shape.hiddenSize / TRELLIS_OUTPUT_BLOCK &&
              gateUp.indirectThreadgroups.buffer.sameView(b.scratch.tileCount) &&
              gateUp.addresses.buffers == block.weights.chunks.planes() &&
              gateUp.buffers[11].buffer.sameView(b.scratch.expertIntermediate) &&
              down.buffers[11].buffer.sameView(b.scratch.expertOutput),
          label + ": wrong trellis passes");
  for (const MoeScratchField &field : kMoeScratchFields) {
    const auto &buffer = b.scratch.*field.buffer;
    if (buffer) std::memset(buffer.contents(), 0xff, buffer.sizeBytes());
  }
  std::memset(b.output.contents(), 0xff, b.output.sizeBytes());
  // The down rotation writes over the gate/up pass's rotated rows: keep them from a first command.
  const size_t first = std::find_if(steps.begin(), steps.end(), [](const auto &d) {
                         return d.pipelineName == "moe_trellis_rotate_b512";
                       }) - steps.begin();
  static_cast<void>(backend.submitCommandAsync(std::span(steps).first(first)).wait());
  const std::vector<uint16_t> gathered(static_cast<const uint16_t *>(b.scratch.groupedInput.contents()),
                                       static_cast<const uint16_t *>(b.scratch.groupedInput.contents()) +
                                           b.scratch.groupedInput.sizeBytes() / 2);
  static_cast<void>(backend.submitCommandAsync(std::span(steps).subspan(first)).wait());
  checkStages(block, b, plan, gathered, label);
  const auto *count = static_cast<const uint32_t *>(b.scratch.tileCount.contents());
  const auto *tiles = static_cast<const MoeTileDescriptor *>(b.scratch.tileDescriptors.contents());
  std::vector<uint32_t> live;
  for (uint32_t t = 0; t < count[0]; ++t) live.push_back(tiles[t].rows);
  return live;
}

// Every decode plan of up to eight verify lanes, the prefill plans and their arenas hold what their step's kernels
// write, counted from its routes and not from MoE::plan's sizes: a grouped row a route, which is a rotated row of the
// wider pass's inputs with a block sum, a gate and an up row, and a down row.
void checkArena(const metal::MetalBackend &backend) {
  const ExecutionPlans plans(backend.capabilities(), Int8Activations::On);
  constexpr uint32_t maximum = SPLASH_MAXIMUM_BATCH_WIDTH * SPLASH_TARGET_VERIFY_ROWS;
  constexpr auto router = QuantizedSegment::kFloat32;
  MoeShape shape{2048, 256, 8, 512};
  shape.trellisExperts = true;
  const auto holds = [&](const MoeWorkspace &workspace, uint32_t rows) {
    const uint64_t routes = uint64_t{rows} * shape.routesPerToken();
    const uint64_t widest = std::max(shape.hiddenSize, shape.expertIntermediateSize);
    return workspace.groupedRoutesBytes >= routes * sizeof(uint32_t) &&
           workspace.routeRowsBytes >= routes * sizeof(uint32_t) &&
           workspace.groupedInputBytes >= routes * (widest * 2 + sizeof(float)) &&
           workspace.expertIntermediateBytes >= routes * 2 * shape.expertIntermediateSize * 2 &&
           workspace.expertOutputBytes >= routes * shape.hiddenSize * 2;
  };
  for (uint32_t rows = 1; rows <= maximum; ++rows) {
    const auto plan = plans.moe(shape, router, rows, StepKind::Decode);
    require(plan.tileRows() >= 16 && holds(plan.workspace(), rows), "a trellis decode plan holds its routes' rows");
  }
  require(holds(plans.moeWorkspace(shape, router, maximum, StepKind::Decode), maximum),
          "the eight-lane arena holds its most routes' rows");
  for (uint32_t rows : {64u, 65u, 128u, 255u, 256u, 257u, 2048u})
    require(holds(plans.moe(shape, router, rows, StepKind::Prefill).workspace(), rows),
            "a trellis prefill plan holds its routes' rows");
  require(holds(plans.moeWorkspace(shape, router, SPLASH_PREFILL_TOKEN_BUDGET, StepKind::Prefill),
                SPLASH_PREFILL_TOKEN_BUDGET),
          "the prefill arena holds its most routes' rows");
}

// A streamed expert's load of each code (moe_trellis_load through MoE::addExpertLoad): two experts' gate, up and down
// tensors, staged as their checkpoint stores them (tq_words in oQh v2 order from FITQ tiles, test::oqhWords, at
// offsets that are no multiple of a word), reach their slots in the image's order at every word of every tile, with
// their signs and scales. Gate and up of 2,112 inputs hold four whole stripes and a fifth of four tiles a tile row,
// down of 2,048 four whole ones. Returns the words compared.
uint64_t checkLoad(metal::MetalBackend &backend) {
  constexpr uint32_t experts = 2, rows = 128, columns[3] = {2112, 2112, 2048};
  struct Planes {
    std::vector<uint32_t> words, signs;
    std::vector<float> scales;
  };
  const auto upload = [&](const auto &values) {
    const metal::MetalBuffer buffer = test::sharedBuffer(backend, values.size() * sizeof(values[0]));
    std::memcpy(buffer.contents(), values.data(), buffer.sizeBytes());
    return buffer;
  };
  uint64_t compared = 0;
  for (const test::FitqCode &c : test::kFitqCodes) {
    std::mt19937 random(c.code);
    std::vector<QuantizedSegment> routed;
    std::vector<metal::MetalBuffer> planes;
    MoeExpertLoadParams params{};
    params.source_planes = 3;
    for (uint32_t z = 0; z < 3; ++z) {
      const uint32_t k = columns[z];
      const uint64_t words = uint64_t{rows / 16} * (k / 16) * c.code * 4, signs = (rows + k) / 8, scales = rows * 4;
      routed.push_back(QuantizedSegment::trellis(c.code, k & -k, TRELLIS_OUTPUT_BLOCK, experts * rows, k,
                                                 test::sharedBuffer(backend, experts * words),
                                                 test::sharedBuffer(backend, experts * signs),
                                                 test::sharedBuffer(backend, experts * scales)));
      for (const auto *plane : {&routed[z].plane0, &routed[z].plane1, &routed[z].meta}) {
        std::memset(plane->contents(), 0xff, plane->sizeBytes());
        planes.push_back(*plane);
      }
      params.projections[z] = {.format = GGUF_FMT_COUNT, .rows = rows, .columns = k, .trellis_code = c.code,
                               .slot_bytes = {words, signs, scales}};
    }
    // Job j loads its expert into slot experts - 1 - j.
    std::vector<uint8_t> staged(1);
    std::vector<uint64_t> sources;
    std::vector<uint32_t> slots;
    std::array<std::array<Planes, experts>, 3> expected;
    const auto stage = [&](const auto &values) {
      const auto *bytes = reinterpret_cast<const uint8_t *>(values.data());
      sources.push_back(staged.size());
      staged.insert(staged.end(), bytes, bytes + values.size() * sizeof(values[0]));
    };
    for (uint32_t job = 0; job < experts; ++job) {
      slots.push_back(experts - 1 - job);
      for (uint32_t z = 0; z < 3; ++z) {
        const uint32_t k = columns[z];
        std::vector<uint32_t> fitq(rows / 16 * (k / 16) * c.code);
        Planes &e = expected[z][slots.back()];
        e.signs.resize((rows + k) / 32);
        e.scales.resize(rows);
        for (auto &word : fitq) word = uint32_t(random());
        for (auto &word : e.signs) word = uint32_t(random());
        for (auto &scale : e.scales) scale = (1 + random() % 255) / 4096.f;
        e.words = test::imageWords(fitq, c.code);
        stage(test::oqhWords(fitq, c.code, k));
        stage(e.signs);
        stage(e.scales);
      }
    }
    const ExpertChunks chunks =
        ExpertChunks::of(std::move(planes), experts, experts, experts, routed[0], routed[1], routed[2]);
    const std::array<uint32_t, 3> grid{MoE::expertLoadGroups(params), experts, 3};
    metal::CommandGraph graph;
    MoE::addExpertLoad(graph, upload(staged), chunks, upload(slots), upload(sources), params, experts,
                       {upload(grid), 0});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    for (uint32_t z = 0; z < 3; ++z)
      for (uint32_t slot = 0; slot < experts; ++slot) {
        const Planes &e = expected[z][slot];
        const std::string label =
            std::string(" of a ") + c.name + " expert tensor of " + std::to_string(columns[z]) + " inputs";
        const auto *words = static_cast<const uint32_t *>(routed[z].plane0.contents()) + slot * e.words.size();
        for (size_t i = 0; i < e.words.size(); ++i)
          require(words[i] == e.words[i], "the load's word " + std::to_string(i % (4 * c.code) / 4) + " of tile " +
                                              std::to_string(i / (4 * c.code) * 4 + i % 4) +
                                              " is not the FITQ tile's," + label);
        require(!std::memcmp(static_cast<const uint32_t *>(routed[z].plane1.contents()) + slot * e.signs.size(),
                             e.signs.data(), e.signs.size() * 4) &&
                    !std::memcmp(static_cast<const float *>(routed[z].meta.contents()) + slot * rows, e.scales.data(),
                                 rows * 4),
                "the load keeps the signs and scales" + label);
        compared += e.words.size();
      }
  }
  return compared;
}

// The published checkpoint's shared expert uses original-basis BF16 weights.
// Its outputs follow a scalar reference, while the routed outputs keep the
// same bits as the mixed-code block without the BF16 shared pass.
void checkFitqShared(metal::MetalBackend &backend, const Block &block) {
  const MoeShape shape = block.shape;
  const uint32_t hidden = shape.hiddenSize, width = shape.expertIntermediateSize;
  constexpr float coefficient = 1.0f / 32;
  const auto shared = [&](uint32_t n, uint32_t k) {
    const auto size = model::ggufPlaneBytes(kQuantFormats[GGUF_FMT_BF16], n, k);
    auto plane = test::sharedBuffer(backend, size.plane0);
    std::fill_n(static_cast<uint16_t *>(plane.contents()), size.plane0 / 2, test::floatToBf16(coefficient));
    auto meta = test::sharedBuffer(backend, size.meta);
    std::fill_n(static_cast<float *>(meta.contents()), size.meta / sizeof(float), 1.0f);
    return QuantizedSegment::planes(GGUF_FMT_BF16, n, k, std::move(plane), {}, std::move(meta));
  };
  BlockMoeWeights weights = block.weights;
  weights.gate.shared = shared(width, hidden);
  weights.up.shared = shared(width, hidden);
  weights.down.shared = shared(hidden, width);
  const auto calibration = KernelCalibration::of(backend.capabilities());
  for (const uint32_t rows : {1u, 65u}) {
    const StepKind step = rows > 1 ? StepKind::Prefill : StepKind::Decode;
    const auto config = selectMoe(calibration, Int8Activations::On, step, shape, weights.router.formatId, rows);
    const MoePlan plan = MoE::plan(shape, rows, config);
    const auto run = [&](const BlockMoeWeights &variant) {
      MoeBuffers buffers = buffersFor(backend, plan, 0);
      metal::CommandGraph graph;
      test::addMoeStep(graph, buffers, variant, plan);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      return buffers;
    };
    const auto baseline = run(block.weights), candidate = run(weights);
    const auto *routes = static_cast<const uint32_t *>(candidate.scratch.routeRows.contents());
    const auto *oldRoutes = static_cast<const uint32_t *>(baseline.scratch.routeRows.contents());
    const auto *old = static_cast<const uint16_t *>(baseline.scratch.expertOutput.contents());
    const auto *actual = static_cast<const uint16_t *>(candidate.scratch.expertOutput.contents());
    const auto *input = static_cast<const uint16_t *>(candidate.input.contents());
    const uint32_t stride = shape.routesPerToken();
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t expert = 0; expert < shape.expertsPerToken; ++expert) {
        const uint32_t route = row * stride + expert;
        require(std::ranges::equal(std::span(old + size_t{oldRoutes[route]} * hidden, hidden),
                                   std::span(actual + size_t{routes[route]} * hidden, hidden)),
                "the shared pass changed routed expert outputs");
      }
      float a = 0;
      for (const uint16_t value : std::span(input + size_t{row} * hidden, hidden))
        a += test::bf16ToFloat(value) * coefficient;
      a = test::bf16ToFloat(test::floatToBf16(a));
      const float activation = test::bf16ToFloat(test::floatToBf16(a / (1 + std::exp(-a)) * a));
      const float want = test::bf16ToFloat(test::floatToBf16(activation * float(width) * coefficient));
      for (const uint16_t value : std::span(actual + size_t{routes[row * stride + stride - 1]} * hidden, hidden))
        require(std::abs(test::bf16ToFloat(value) - want) <= test::ulpBf16(want),
                "BF16 shared expert differs from its scalar reference");
    }
  }
}

void checkFitqRows(const model::FitqCheckpoint &checkpoint, const test::FitqFixture &fixture) {
  const auto lookup = checkpoint.matrix("lookup");
  require(lookup.has_value(), "FITQ lookup table is missing");
  const uint64_t stride = model::fitqRowBytes(*lookup);
  const auto &format = kQuantFormats[GGUF_FMT_Q80];
  std::vector<uint8_t> values(2 * stride);
  model::readFitqRows(*lookup, 0, 2, 0, stride, values.data(), model::SourceRead::Blocks);
  for (uint32_t row = 0; row < 2; ++row)
    for (uint32_t col = 0; col < 128; ++col) {
      const uint8_t *block = values.data() + row * stride + (col / 32) * format.block_bytes;
      _Float16 scale;
      std::memcpy(&scale, block, sizeof(scale));
      const auto code = std::bit_cast<int8_t>(block[2 + col % 32]);
      require(scale == fixture.lookupScales[row] && code == int(fixture.lookup[row * 128 + col]) - 128,
              "FITQ lookup row differs from its unsigned codes and fp16 scale");
    }
  const auto plain = checkpoint.matrix("plain");
  require(plain.has_value(), "FITQ plain8 projection is missing");
  const uint32_t columns = fixture.columns;
  std::vector<std::vector<double>> reference(plain->rows, std::vector<double>(columns));
  for (uint32_t row = 0; row < plain->rows; ++row) {
    for (uint32_t col = 0; col < columns; ++col)
      reference[row][col] = (int(fixture.plain[row * columns + col]) - 128) * double(fixture.plainScales[row]);
    hadamard(reference[row], columns);
  }
  for (uint32_t col = 0; col < columns; ++col) {
    std::vector<double> output(plain->rows);
    for (uint32_t row = 0; row < plain->rows; ++row) output[row] = reference[row][col];
    hadamard(output, plain->rows);
    for (uint32_t row = 0; row < plain->rows; ++row)
      reference[row][col] = output[row] * signOf(fixture.inputSigns.data(), col) * signOf(&fixture.plainSigns, row);
  }
  constexpr uint32_t first = 3, count = 4, startColumn = 8, columnCount = 84;
  std::vector<uint16_t> restored(count * columnCount);
  model::readFitqRows(*plain, first, count, startColumn * 2, columnCount * 2,
                      reinterpret_cast<uint8_t *>(restored.data()), model::SourceRead::Plain);
  for (uint32_t row = 0; row < count; ++row)
    for (uint32_t col = 0; col < columnCount; ++col)
      require(restored[row * columnCount + col] == test::floatToBf16(float(reference[first + row][startColumn + col])),
              "FITQ plain8 inverse rotations differ from the scalar reference");
}

// Load two different codes from one FITQ checkpoint and send both slots through the regular MoE step.
void checkFitqExperts(metal::MetalBackend &backend) {
  test::TemporaryDirectory directory("fitq-experts");
  const auto path = directory.path() / "model.fitq";
  const test::FitqFixture fixture(path);
  const model::FitqCheckpoint checkpoint(path);
  checkpoint.verifyPayload();
  checkFitqRows(checkpoint, fixture);
  const std::array source{checkpoint.packed(fixture.names[0]), checkpoint.packed(fixture.names[1])};
  constexpr uint32_t experts = 8, top = 2;
  const uint32_t width = fixture.rows / 2, hidden = fixture.columns;
  std::vector<model::FitqMatrix> matrices;
  for (uint32_t slot = 0; slot < experts; ++slot) matrices.push_back(source[slot % source.size()]);
  Block block = makeBlock(backend, hidden, experts, top, TrellisT3, TrellisT4, 24);
  // Tied router scores visit the first two experts, which name slots of different codes.
  std::memset(block.weights.router.plane0.contents(), 0, block.weights.router.plane0.sizeBytes());
  const auto image = [&](uint32_t first) {
    model::gguf::ImageBuilder builder("fitq-layer.bin", 0, 0, false);
    builder.fitqExperts("routed-experts", matrices, first, width);
    const auto plan = builder.finish();
    auto buffer = test::sharedBuffer(backend, plan.bytes);
    model::writeGgufImage(backend, buffer, plan);
    model::WeightFile file(backend, std::move(buffer), plan.name, plan.magic, plan.layer, plan.type, plan.bytes, {});
    auto result = model::readQuantizedSegment(file, "routed-experts", experts);
    file.finish();
    for (uint32_t slot = 0; slot < experts; ++slot) {
      const auto [offset, code] = slotOf(result, slot, width);
      const size_t expert = slot % source.size();
      require(code == fixture.codes[expert], "wrong code in the FITQ expert slot");
      const uint64_t perRow = hidden / 256 * code;
      const auto sourceWords = std::span(fixture.streams[expert]).subspan(first * perRow, width * perRow);
      const auto packed = test::imageWords(sourceWords, code);
      const auto *tile = static_cast<const uint32_t *>(result.plane0.contents()) + offset;
      require(std::ranges::equal(packed, std::span(tile, packed.size())), "FITQ tiles changed during repack");
      const auto *sign = signsOf(result, slot, width);
      require(std::ranges::equal(fixture.inputSigns, std::span(sign, hidden / 32)) &&
                  std::ranges::equal(std::span(fixture.outputSigns[expert]).subspan(first / 32, width / 32),
                                     std::span(sign + hidden / 32, width / 32)),
              "FITQ expert signs changed during repack");
      const auto *scale = static_cast<const float *>(result.meta.contents()) + slot * width;
      for (uint32_t row = 0; row < width; ++row)
        require(scale[row] == float(fixture.rowScales[expert][first + row]) * fixture.units[expert],
                "FITQ code unit was not applied to its row scale");
    }
    return result;
  };
  block.weights.gate.routed = image(0);
  block.weights.up.routed = image(width);
  block.weights.chunks = residentExpertChunks(block.weights);
  for (const uint32_t rows : {1u, 65u}) static_cast<void>(check(backend, block, rows, false));
  static_cast<void>(check(backend, block, 17, false, true));
  if (KernelCalibration::of(backend.capabilities()).matmulLanes == MatmulLanes::Quads)
    static_cast<void>(check(backend, block, 129, false, false, MoeExpertTile::M32, true));

  require(block.routedCodes == std::set<uint32_t>(fixture.codes.begin(), fixture.codes.end()),
          "the Metal step did not route both FITQ codes");
  checkFitqShared(backend, block);

  // Change the input-sign bytes before reopening. The expert needs those bytes,
  // and the reader must reject them before a command can consume them.
  std::fstream changed(path, std::ios::in | std::ios::out | std::ios::binary);
  changed.seekg(fixture.firstPayloadByte);
  const auto byte = changed.get();
  require(byte != EOF, "read fixture payload byte");
  changed.seekp(fixture.firstPayloadByte);
  changed.put(static_cast<char>(byte ^ 1));
  changed.close();
  const model::FitqCheckpoint corrupted(path);
  test::rejects([&] { static_cast<void>(corrupted.packed(fixture.names[0])); }, "input digest",
                "FITQ accepted corrupted signs");
  std::cout << "fitq-experts: two codes through decode, prefill and staged passes PASS\n";
}

// What the passes refuse: a gate and up that are not one gate_up_proj, and routed and shared experts of other
// rotation blocks in a pass.
void checkRefusals(metal::MetalBackend &backend) {
  Block block = makeBlock(backend, 1024, 8, 2, TrellisT3, TrellisT4, 1);
  const auto calibration = KernelCalibration::of(backend.capabilities());
  const MoePlan plan = MoE::plan(
      block.shape, 1, selectMoe(calibration, Int8Activations::On, StepKind::Decode, block.shape, block.weights.router.formatId, 1));
  const MoeBuffers b = buffersFor(backend, plan, 0);
  const auto refuses = [&](BlockMoeWeights weights, const char *error, const std::string &what) {
    weights.chunks = residentExpertChunks(weights);
    metal::CommandGraph graph;
    test::rejects([&] { test::addMoeStep(graph, b, weights, plan); }, error, "accepted " + what);
    require(graph.empty(), "encoded a refused trellis block: " + what);
  };
  BlockMoeWeights apart = block.weights;
  apart.fusedTrellisGateUp = false;
  refuses(apart, "one input rotation and code", "trellis gate and up apart");
  BlockMoeWeights small = block.weights;
  small.down.shared.rotIn = 256;
  refuses(small, "one rotation block a pass", "routed and shared downs of other rotation blocks");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "--fitq-only"),
            "usage: trellis-moe METALLIB [--fitq-only]");
    metal::MetalBackend backend(argv[1]);
    checkFitqExperts(backend);
    if (argc == 3) return 0;
    checkArena(backend);
    checkRefusals(backend);
    const uint64_t loaded = checkLoad(backend);
    // Top 2 of 8 (the 35B's ratio, top 8 of 256, at a test's weights) on the plans the device selects, and where those
    // decode the weights in registers prompt chunks on 32-row tiles whatever its calibration picks: tiles of one and
    // two 16-row fragments.
    const Block small = makeBlock(backend, 1024, 8, 2, TrellisT3, TrellisT4, 7);
    const Block wide = makeBlock(backend, 2048, 16, 4, TrellisT3p5, TrellisT3, 11);
    const Block coarse = makeBlock(backend, 1024, 8, 2, TrellisT2, TrellisT2p5, 3);
    uint32_t fragments[3] = {};
    for (const auto &[block, rows, verified] :
         {std::tuple{&small, 1u, false}, std::tuple{&small, 2u, false}, std::tuple{&small, 3u, false},
          std::tuple{&small, 9u, false}, std::tuple{&small, 16u, true}, std::tuple{&small, 33u, false},
          std::tuple{&small, 64u, true}, std::tuple{&small, 80u, true}, std::tuple{&small, 129u, false},
          std::tuple{&small, 256u, false}, std::tuple{&small, 420u, false}, std::tuple{&wide, 1u, false}, std::tuple{&wide, 7u, false},
          std::tuple{&wide, 48u, true}, std::tuple{&wide, 200u, false}})
      for (const uint32_t rows : check(backend, *block, rows, verified)) ++fragments[(rows + 15) / 16];
    if (KernelCalibration::of(backend.capabilities()).matmulLanes == MatmulLanes::Quads) {
      for (const uint32_t rows : {129u, 420u})
        for (const uint32_t live : check(backend, small, rows, false, false, MoeExpertTile::M32))
          ++fragments[(live + 15) / 16];
      require(fragments[1] && fragments[2], "the steps ran tiles of one and two fragments");
      // 32-row tiles on strips of 32 columns in every code, whatever the calibration picks.
      for (const auto &[block, rows] : {std::pair{&small, 33u}, std::pair{&small, 129u}, std::pair{&small, 420u},
                                        std::pair{&wide, 48u}, std::pair{&wide, 200u}, std::pair{&coarse, 100u}})
        static_cast<void>(check(backend, *block, rows, false, false, MoeExpertTile::M32, true));
    }
    // Every tile on the staged instances, as a device without the matrix tile runs them, in every code: tiles of at most
    // GGUF_COLUMN_ROWS rows, on column sums, and of each 8 rows up to 32, whose fragments end in one of 8 or of 16.
    const Block fine = makeBlock(backend, 1024, 8, 2, TrellisT4, TrellisT6, 5);
    uint32_t staged[5] = {};
    for (const auto &[block, rows, verified] :
         {std::tuple{&small, 3u, false}, std::tuple{&small, 64u, true}, std::tuple{&small, 129u, false},
          std::tuple{&wide, 48u, true}, std::tuple{&fine, 1u, false}, std::tuple{&fine, 64u, true},
          std::tuple{&fine, 129u, false}, std::tuple{&coarse, 2u, false}, std::tuple{&coarse, 100u, false}})
      for (const uint32_t live : check(backend, *block, rows, verified, true))
        ++staged[live <= GGUF_COLUMN_ROWS ? 0 : (live + 7) / 8];
    require(std::ranges::all_of(staged, [](uint32_t tiles) { return tiles != 0; }),
            "the staged steps ran tiles on column sums and of each 8 rows up to 32");
    std::cout << "trellis-moe: " << loaded << " loaded words, " << fragments[1] << "/" << fragments[2]
              << " tiles of 1-2 fragments on the device's plans, " << staged[0]
              << "/" << staged[1] << "/" << staged[2] << "/" << staged[3] << "/" << staged[4]
              << " staged ones on column sums and of 8, 16, 24 and 32 rows PASS, the largest error "
              << std::setprecision(2) << std::max({small.worst, wide.worst, coarse.worst, fine.worst})
              << " of its fp32 accumulation bound\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "trellis-moe: FAIL: " << error.what() << '\n';
    return 1;
  }
}
