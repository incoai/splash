// GDN prefill against a CPU reference through the operator's own dispatch
// geometry: the convolution/normalisation prepare pass, the recurrent scan
// (output rows and the fp32 state it hands to decode), and the gated output
// norm, for every compiled head layout and ragged token counts that leave
// partial staged blocks and single-token chunks. The scan over a bf16 state is
// checked against the fp32 scan, and a prefill that caches states inside its
// rows and at their end against the same rows split there. The scans in blocks
// (GdnPrefillPlan), on the neural accelerators where the GPU has them and on
// the ALUs, which round otherwise than the scan by tokens, must be as near the
// recurrence in fp64 as that scan is, on the same rows.
#include "../../../runtime/metal/CommandGraph.hpp"
#include "../../../runtime/metal/MetalBackend.hpp"
#include "../../../runtime/ops/GDN.hpp"
#include "../../../runtime/ops/StateCodec.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/GDN.h"

#include "LinearNumerics.hpp"
#include "NormReference.hpp"
#include "StateCodecReference.hpp"
#include "TestFamilies.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::ops::GDN;
using splash::ops::GdnHeadOrder;
using splash::ops::GdnPrefillBuffers;
using splash::ops::GdnPrefillCapture;
using splash::ops::GdnPrefillPlan;
using splash::ops::GdnShape;
using splash::ops::GdnStateFormat;
using splash::ops::NormWeights;
using splash::ops::StateCodec;
using splash::ops::StateCodecShape;

constexpr uint32_t kHeadDim = 128;
// The convolution's taps; a state carries the inputs of all but the current
// token's.
constexpr uint32_t kTaps = SPLASH_GDN_CONVOLUTION_TAPS, kCarried = kTaps - 1;
// A run's scan by tokens, or in blocks wherever its own rows hold them.
constexpr GdnPrefillPlan kTokenScan{}, kAcceleratorBlocks{1, true}, kAluBlocks{1, false};
std::string planName(const GdnPrefillPlan &plan) {
  return plan == kTokenScan ? "" : plan.accelerators ? " accelerator blocks" : " ALU blocks";
}
constexpr double kQueryScale = 0.0078125;
constexpr double kKeyScale = 0.08838834765;

[[noreturn]] void fail(const std::string &message) {
  std::cerr << "FAIL: " << message << '\n';
  std::exit(1);
}

void require(bool condition, const std::string &message) {
  if (!condition)
    fail(message);
}

class Random final {
public:
  explicit Random(uint64_t seed) : state_(seed) {}
  uint32_t next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(state_ >> 33);
  }
  float unit() { return static_cast<float>(next() & 0xFFFFFF) / 8388608.0F - 1.0F; }
  float gauss() {
    float sum = 0.0F;
    for (int i = 0; i < 4; ++i)
      sum += unit();
    return sum * 0.8660254F;
  }

private:
  uint64_t state_;
};

uint16_t toBf16(double value) {
  return splash::test::floatToBf16(static_cast<float>(value));
}
double fromBf16(uint16_t value) { return splash::test::bf16ToFloat(value); }
double roundBf16(double value) { return fromBf16(toBf16(value)); }
double bf16Ulp(double value) {
  return std::max(std::fabs(value), 1e-30) * 0.0078125;
}
double silu(double value) { return value / (1.0 + std::exp(-value)); }
// The output gate of a GDN of `shape`: sigmoid(z) (Qwen3.8-Flash-Next) or
// silu(z).
double outputGate(const GdnShape &shape, double z) {
  return shape.sigmoidGate ? 1.0 / (1.0 + std::exp(-z)) : silu(z);
}

MetalBuffer shared(MetalBackend &backend, uint64_t bytes, const char *label) {
  MetalBuffer buffer = backend.allocateBuffer(bytes, BufferStorage::Shared, label);
  std::memset(buffer.contents(), 0, buffer.sizeBytes());
  return buffer;
}
template <class T> T *data(const MetalBuffer &buffer) {
  return static_cast<T *>(buffer.contents());
}

struct Worst final {
  double error = 0.0;
  double reference = 0.0;
  void add(double got, double ref) {
    // NaN compares false against every tolerance, so reject it here.
    require(std::isfinite(got), "GPU output is not finite");
    const double e = std::fabs(got - ref);
    if (e > error) {
      error = e;
      reference = ref;
    }
  }
};

// Per-token outputs of a prefill over `tokens` rows; the caller supplies the
// packed rows, the convolution carry and the recurrent state it starts from.
GdnPrefillBuffers prefillBuffers(MetalBackend &backend, const GdnShape &shape,
                                 uint32_t tokens, MetalBuffer packed,
                                 MetalBuffer convolutionIn,
                                 MetalBuffer recurrentIn,
                                 MetalBuffer convolutionWeights,
                                 MetalBuffer decayWeights,
                                 MetalBuffer timeBias, NormWeights mixerNorm) {
  const uint32_t convDim = shape.convolutionDimension;
  const uint32_t keyWidth = shape.keyHeads * kHeadDim;
  const uint32_t valueWidth = shape.valueHeads * kHeadDim;
  const uint64_t stateBytes =
      uint64_t{shape.valueHeads} * kHeadDim * kHeadDim * 4;
  return {std::move(packed),
          std::move(convolutionWeights),
          std::move(convolutionIn),
          shared(backend, uint64_t{kCarried} * convDim * 2, "conv out"),
          shared(backend, uint64_t{tokens} * 2 * keyWidth * 2, "key rows"),
          shared(backend, uint64_t{tokens} * valueWidth * 2, "values"),
          std::move(decayWeights),
          std::move(timeBias),
          shared(backend, uint64_t{tokens} * shape.valueHeads * 4, "decay"),
          shared(backend, uint64_t{tokens} * shape.valueHeads * 2, "beta"),
          std::move(recurrentIn),
          shared(backend, stateBytes, "state out"),
          shared(backend, uint64_t{tokens} * valueWidth * 2, "recurrent rows"),
          std::move(mixerNorm),
          shared(backend, uint64_t{tokens} * valueWidth * 2, "hidden")};
}

// How a prefill's heads forget and write: mostly gentle decays, with one head
// at the reference's strongest; each head at one rate of its own, from a
// memory of a token to one of many chunks, every other head hardly writing;
// the ends of what the gates and the values can hold (kExtremes); or heads that
// forget nothing and write over what they hold (kLoudest).
enum class Gates { Mixed, Steady, Extreme, Overwritten };
// The kinds of Gates::Extreme, head h of kind h % kExtremes: a decay of one,
// one that underflows to zero at most tokens, the two by turns, a write gate of
// one, one next to nothing, one of zero, the two by turns, and ordinary ones.
// Every head's value rows are of seven sizes, 1e-12 to 1e12. Those of kind 1
// end at 1e5, whose values reach some 5e5: such a head falls silent after its
// first block, and a block is off by 2^-39 of the largest residual it holds,
// which of values past 5.5e5 is more than kNothing (common/gdn_blocks.h).
constexpr uint32_t kExtremes = 8;
// Gates::Overwritten's heads keep one key through the chunk, which their queries
// read back, under a decay and a write gate of one, so that a token writes over
// what the ones before it left. Their values reach the loudest of 19 million
// value rows of the 27B and the 35B for kLoud tokens and are zero for kSilent,
// by turns, which end at another place of a block each time.
constexpr double kLoudest = 46.0;
constexpr uint32_t kLoud = 21, kSilent = 22;
const char *gatesName(Gates gates) {
  return gates == Gates::Mixed     ? " mixed gates"
         : gates == Gates::Steady  ? " steady gates"
         : gates == Gates::Extreme ? " extreme gates"
                                   : " values written over";
}
double valueSize(uint32_t head, uint32_t row) {
  const double size = std::array{1e-12, 1e-6, 1e-3, 1.0, 1e3, 1e6, 1e12}[row % 7];
  return head % kExtremes == 1 ? std::min(size, 1e5) : size;
}

// The mixer norm is F32, as every family's GGUFs store it, or bf16 (an MLX
// target's).
GdnPrefillBuffers randomPrefill(MetalBackend &backend, const GdnShape &shape,
                                uint32_t tokens, bool float32 = true, Gates gates = Gates::Mixed) {
  const uint32_t valueHeads = shape.valueHeads;
  const uint32_t convDim = shape.convolutionDimension;
  const uint32_t packedWidth = shape.packedWidth;
  const uint64_t stateElements = uint64_t{valueHeads} * kHeadDim * kHeadDim;
  GdnPrefillBuffers buffers = prefillBuffers(
      backend, shape, tokens,
      shared(backend, uint64_t{tokens} * packedWidth * 2, "packed"),
      shared(backend, uint64_t{kCarried} * convDim * 2, "conv in"),
      shared(backend, stateElements * 4, "state in"),
      shared(backend, uint64_t{convDim} * kTaps * 2, "conv weights"),
      shared(backend, valueHeads * 4, "a scale"),
      shared(backend, valueHeads * 2, "dt bias"), {});

  Random random(0x9E3779B97F4A7C15ULL ^ (uint64_t{valueHeads} << 32) ^ tokens);
  auto *packed = data<uint16_t>(buffers.packed);
  // Qwen3.8-Flash-Next's 16512-column rows hold the first 16512 values of the
  // 16640-column rows, so its _p16512 kernels see the same values, and the
  // same bounds hold for them.
  const uint32_t drawn = packedWidth == 16512 ? 16640 : packedWidth;
  for (uint64_t token = 0; token < tokens; ++token)
    for (uint32_t column = 0; column < drawn; ++column) {
      const uint16_t value = toBf16(random.gauss());
      if (column < packedWidth) packed[token * packedWidth + column] = value;
    }
  auto *convWeights = data<uint16_t>(buffers.convolutionWeights);
  for (uint64_t i = 0; i < uint64_t{convDim} * kTaps; ++i)
    convWeights[i] = toBf16(0.3 * random.gauss());
  auto *convIn = data<uint16_t>(buffers.convolutionIn);
  for (uint64_t i = 0; i < uint64_t{kCarried} * convDim; ++i)
    convIn[i] = toBf16(random.gauss());
  auto *aScale = data<float>(buffers.decayWeights);
  auto *dtBias = data<uint16_t>(buffers.timeBias);
  for (uint32_t head = 0; head < valueHeads; ++head) {
    // Mostly gentle decays with one head at the reference's strongest
    // a_scale, whose decay underflows to zero for most tokens.
    const float unit = 0.5F * (random.unit() + 1.0F);
    aScale[head] = head % 11 == 7 ? -105.0F : -(0.05F + 8.0F * unit * unit);
    dtBias[head] = toBf16(random.gauss());
  }
  auto *stateIn = data<float>(buffers.recurrentIn);
  for (uint64_t i = 0; i < stateElements; ++i)
    stateIn[i] = 0.05F * random.gauss();
  buffers.mixerNorm = splash::test::makeNormWeights(backend, kHeadDim, float32, [&](uint32_t) {
    return static_cast<float>(1.0 + 0.2 * random.gauss());
  });
  const uint32_t bOffset = convDim + valueHeads * kHeadDim;
  if (gates == Gates::Steady)
    for (uint32_t head = 0; head < valueHeads; ++head) {
      aScale[head] = static_cast<float>(-8.0 * std::pow(10.0, -8.0 * head / (valueHeads - 1)));
      for (uint32_t token = 0; token < tokens; ++token) {
        uint16_t *beta = packed + uint64_t{token} * packedWidth + bOffset + head;
        if (head % 2) *beta = toBf16(-4.6);
        beta[valueHeads] = packed[bOffset + valueHeads + head];
      }
    }
  if (gates == Gates::Extreme) {
    for (uint32_t head = 0; head < valueHeads; ++head) {
      const uint32_t kind = head % kExtremes;
      aScale[head] = kind == 0 ? 0.0F : kind == 1 ? -105.0F : -1.0F;
      for (uint32_t token = 0; token < tokens; ++token) {
        uint16_t *beta = packed + uint64_t{token} * packedWidth + bOffset + head, *alpha = beta + valueHeads;
        const bool turn = random.next() & 1;
        if (kind == 2) *alpha = toBf16(turn ? 60.0 : -60.0);
        if (kind >= 3 && kind <= 5) *beta = toBf16(kind == 3 ? 40.0 : kind == 4 ? -40.0 : -100.0);
        if (kind == 6) *beta = toBf16(turn ? 40.0 : -40.0);
      }
    }
    // A value row's sums are positive: SiLU would take a large row's negative
    // ones to next to nothing, less than a block sees beside the row's others
    // (common/gdn_blocks.h).
    const uint32_t values = 2 * shape.keyHeads * kHeadDim;
    const auto positive = [](uint16_t &value) { value &= 0x7fff; };
    for (uint64_t channel = values; channel < convDim; ++channel) {
      const auto head = static_cast<uint32_t>((channel - values) / kHeadDim);
      for (uint32_t tap = 0; tap < kTaps; ++tap) {
        uint16_t &weight = convWeights[channel * kTaps + tap];
        weight = toBf16(std::fabs(fromBf16(weight)) * valueSize(head, (channel - values) % kHeadDim));
      }
      for (uint64_t carried = 0; carried < kCarried; ++carried) positive(convIn[carried * convDim + channel]);
      // The heads that forget everything write nothing in the second block.
      const bool pauses = head % kExtremes == 1;
      for (uint64_t token = 0; token < tokens; ++token) {
        uint16_t &input = packed[token * packedWidth + channel];
        positive(input);
        if (pauses && token >= SPLASH_GDN_BLOCK_ROWS - kCarried && token < 2 * SPLASH_GDN_BLOCK_ROWS) input = 0;
      }
    }
    for (uint64_t i = 0; i < stateElements; ++i)
      stateIn[i] *= static_cast<float>(valueSize(i / (kHeadDim * kHeadDim), i / kHeadDim % kHeadDim));
  }
  if (gates == Gates::Overwritten) {
    const uint32_t keyWidth = shape.keyHeads * kHeadDim;
    std::fill(aScale, aScale + valueHeads, 0.0F);
    for (uint64_t channel = 0; channel < convDim; ++channel) {
      // A query channel takes its key's weights and inputs, the same at every
      // token; a value channel its token's input alone.
      const bool key = channel < 2 * keyWidth;
      const uint64_t from = channel < keyWidth ? channel + keyWidth : channel;
      for (uint32_t tap = 0; tap < kTaps; ++tap)
        convWeights[channel * kTaps + tap] = key ? convWeights[from * kTaps + tap] : toBf16(tap == kCarried);
      for (uint64_t carried = 0; key && carried < kCarried; ++carried) convIn[carried * convDim + channel] = packed[from];
      for (uint64_t token = 0; token < tokens; ++token)
        packed[token * packedWidth + channel] =
            key ? packed[from] : toBf16(token % (kLoud + kSilent) < kLoud ? kLoudest * std::fabs(random.unit()) : 0.0);
    }
    for (uint64_t token = 0; token < tokens; ++token)
      std::fill_n(packed + token * packedWidth + bOffset, valueHeads, toBf16(40.0));
  }
  return buffers;
}

// A run's keys, a row of every key head a token, then its queries, from its
// key rows as its scan takes them. The gate has overwritten a partial last
// block by the time a test reads it: those tokens' are the ones `expected`
// holds, which the rows before them have checked (runCase).
std::vector<uint16_t> keysOf(const GdnPrefillBuffers &buffers, const GdnShape &shape, uint32_t tokens,
                             GdnPrefillPlan plan, const std::vector<uint16_t> &expected = {}) {
  const uint64_t width = uint64_t{shape.keyHeads} * kHeadDim;
  const auto *rows = data<uint16_t>(buffers.keyRows);
  if (!plan.accelerators || !plan.inBlocks(shape, tokens)) return {rows, rows + 2 * tokens * width};
  std::vector<uint16_t> result(2 * tokens * width);
  const uint32_t whole = tokens / SPLASH_GDN_BLOCK_ROWS * SPLASH_GDN_BLOCK_ROWS;
  for (uint32_t token = 0; token < tokens; ++token)
    for (uint32_t head = 0; head < shape.keyHeads; ++head)
      for (uint32_t query = 0; query < 2; ++query) {
        const uint64_t to = query * tokens * width + token * width + head * kHeadDim;
        const uint64_t from = uint64_t{token / SPLASH_GDN_BLOCK_ROWS * shape.keyHeads + head} *
                                  (SPLASH_GDN_KEY_BLOCK_BYTES / 2) +
                              (query * SPLASH_GDN_BLOCK_ROWS + token % SPLASH_GDN_BLOCK_ROWS) * kHeadDim;
        const uint16_t *source = token < whole ? rows + from : expected.data() + to;
        if (token < whole || !expected.empty()) std::copy_n(source, kHeadDim, result.data() + to);
      }
  return result;
}

void submitPrefill(MetalBackend &backend, const GdnPrefillBuffers &buffers,
                   const GdnShape &shape, uint32_t tokens,
                   const std::string &label,
                   GdnHeadOrder order = GdnHeadOrder::Grouped,
                   GdnStateFormat state = GdnStateFormat::Float32, GdnPrefillPlan plan = kTokenScan) {
  CommandGraph graph;
  GDN::addPrefill(graph, backend, buffers, shape, tokens, state, order, {}, true, plan);
  const bool blocks = plan.inBlocks(shape, tokens);
  const std::string &scan = graph.dispatches()[blocks ? 2 : 1].pipelineName;
  require(graph.dispatches().size() == (blocks ? 4 : 3) && scan.starts_with("prefill_gdn_scan_blocks") == blocks &&
              scan.starts_with("prefill_gdn_scan_blocks_alu") == (blocks && !plan.accelerators),
          label + "the prefill's dispatches are not its scan's");
  (void)backend.submitCommandAsync(graph.dispatches()).wait();
}

void runCase(MetalBackend &backend, const GdnShape &shape, uint32_t tokens,
             bool float32, GdnPrefillPlan plan = kTokenScan) {
  const uint32_t keyHeads = shape.keyHeads, valueHeads = shape.valueHeads;
  const uint32_t convDim = shape.convolutionDimension;
  const uint32_t packedWidth = shape.packedWidth;
  const uint32_t keyWidth = keyHeads * kHeadDim;
  const uint32_t valueWidth = valueHeads * kHeadDim;
  const uint32_t headsPerKey = valueHeads / keyHeads;
  const uint32_t bOffset = convDim + valueWidth, aOffset = bOffset + valueHeads;
  const std::string label = "vh" + std::to_string(valueHeads) + " tokens=" +
                            std::to_string(tokens) +
                            planName(plan) + (float32 ? " f32 norm: " : ": ");

  GdnPrefillBuffers buffers = randomPrefill(backend, shape, tokens, float32);
  const auto *packed = data<uint16_t>(buffers.packed);
  const auto *convWeights = data<uint16_t>(buffers.convolutionWeights);
  const auto *convIn = data<uint16_t>(buffers.convolutionIn);
  const auto *aScale = data<float>(buffers.decayWeights);
  const auto *dtBias = data<uint16_t>(buffers.timeBias);
  const auto *stateIn = data<float>(buffers.recurrentIn);
  submitPrefill(backend, buffers, shape, tokens, label, GdnHeadOrder::Grouped, GdnStateFormat::Float32, plan);
  // The same rows' keys and queries as the token scan's prepare leaves them.
  std::vector<uint16_t> expected;
  if (plan != kTokenScan) {
    require(plan.inBlocks(shape, tokens), label + "the rows hold no blocks");
    GdnPrefillBuffers byToken = randomPrefill(backend, shape, tokens, float32);
    submitPrefill(backend, byToken, shape, tokens, label);
    expected = keysOf(byToken, shape, tokens, kTokenScan);
  }

  // Prepare pass: convolution + SiLU per channel, q/k RMS normalisation.
  auto convolved = [&](uint32_t token, uint32_t channel) {
    double value = 0.0;
    for (uint32_t tap = 0; tap < kTaps; ++tap) {
      const uint32_t position = token + tap;
      const double input =
          position < kCarried
              ? fromBf16(convIn[position * convDim + channel])
              : fromBf16(packed[uint64_t{position - kCarried} * packedWidth +
                                channel]);
      value += input * fromBf16(convWeights[channel * kTaps + tap]);
    }
    return roundBf16(silu(roundBf16(value)));
  };
  const std::vector<uint16_t> keyRows = keysOf(buffers, shape, tokens, plan, expected);
  require(expected.empty() || keyRows == expected, label + "the blocks' keys are not the token scan's");
  const uint16_t *keys = keyRows.data(), *queries = keys + uint64_t{tokens} * keyWidth;
  const auto *values = data<uint16_t>(buffers.values);
  Worst worstPrepare;
  double prepareUlps = 0.0;
  auto checkPrepare = [&](double got, double ref) {
    worstPrepare.add(got, ref);
    prepareUlps = std::max(prepareUlps, std::fabs(got - ref) / bf16Ulp(ref));
  };
  std::vector<double> row(kHeadDim);
  for (uint32_t token = 0; token < tokens; ++token) {
    for (uint32_t head = 0; head < keyHeads; ++head) {
      for (uint32_t which = 0; which < 2; ++which) {
        double squares = 0.0;
        for (uint32_t dim = 0; dim < kHeadDim; ++dim) {
          row[dim] = convolved(token, which * keyWidth + head * kHeadDim + dim);
          squares += row[dim] * row[dim];
        }
        const double inverse =
            1.0 / std::sqrt(squares / kHeadDim + SPLASH_RMS_EPSILON);
        const double scale = which == 0 ? kQueryScale : kKeyScale;
        const uint16_t *out = (which == 0 ? queries : keys) +
                              uint64_t{token} * keyWidth + head * kHeadDim;
        for (uint32_t dim = 0; dim < kHeadDim; ++dim)
          checkPrepare(fromBf16(out[dim]),
                       roundBf16(roundBf16(row[dim] * inverse) * scale));
      }
    }
    for (uint32_t channel = 0; channel < valueWidth; ++channel)
      checkPrepare(fromBf16(values[uint64_t{token} * valueWidth + channel]),
                   convolved(token, 2 * keyWidth + channel));
  }
  require(prepareUlps <= 2.0, label + "prepare output is off by " +
                                  std::to_string(prepareUlps) + " bf16 ulps");

  // Gates: beta = bf16(sigmoid(b)); decay = exp(a_scale * bf16(softplus(x)))
  // where the GPU's fp32 softplus may round to either bf16 neighbour.
  const auto *decay = data<float>(buffers.decay);
  const auto *beta = data<uint16_t>(buffers.beta);
  Worst worstBeta, worstDecay;
  for (uint32_t token = 0; token < tokens; ++token) {
    const uint16_t *packedRow = packed + uint64_t{token} * packedWidth;
    for (uint32_t head = 0; head < valueHeads; ++head) {
      const uint64_t gate = uint64_t{token} * valueHeads + head;
      const double b = fromBf16(packedRow[bOffset + head]);
      const double refBeta = roundBf16(1.0 / (1.0 + std::exp(-b)));
      worstBeta.add(fromBf16(beta[gate]), refBeta);
      require(std::fabs(fromBf16(beta[gate]) - refBeta) <= bf16Ulp(refBeta),
              label + "beta differs from the reference");
      const double x =
          roundBf16(fromBf16(packedRow[aOffset + head]) + fromBf16(dtBias[head]));
      const double softplus = std::log1p(std::exp(-std::fabs(x))) + std::max(x, 0.0);
      const uint16_t nearest = toBf16(softplus);
      const double low = std::exp(aScale[head] * fromBf16(nearest + 1));
      const double high = std::exp(aScale[head] * fromBf16(nearest - 1));
      const double got = decay[gate];
      worstDecay.add(got, std::exp(aScale[head] * fromBf16(nearest)));
      require(got >= low * (1.0 - 1e-5) - 1e-30 &&
                  got <= high * (1.0 + 1e-5) + 1e-30,
              label + "decay differs from the reference");
    }
  }

  // Carried convolution state: the last inputs seen, one per carried row.
  const auto *convOut = data<uint16_t>(buffers.convolutionOut);
  for (uint32_t carried = 0; carried < kCarried; ++carried) {
    for (uint32_t channel = 0; channel < convDim; ++channel) {
      const uint32_t source = tokens + carried;
      const uint16_t expected =
          source < kCarried
              ? convIn[source * convDim + channel]
              : packed[uint64_t{source - kCarried} * packedWidth + channel];
      require(convOut[carried * convDim + channel] == expected,
              label + "carried convolution state is wrong");
    }
  }

  // Recurrence in fp64 from the GPU's own q/k/v/gates. Every head for short
  // chunks, a spread of heads for the long ones.
  std::vector<uint32_t> heads;
  if (tokens <= 64) {
    for (uint32_t head = 0; head < valueHeads; ++head)
      heads.push_back(head);
  } else {
    heads = {0, valueHeads / 2, valueHeads - 1};
  }
  const auto *recurrent = data<uint16_t>(buffers.recurrentRows);
  const auto *stateOut = data<float>(buffers.recurrentOut);
  Worst worstRows, worstState;
  double rowUlps = 0.0;
  std::vector<double> state(uint64_t{kHeadDim} * kHeadDim);
  for (uint32_t head : heads) {
    const uint32_t keyHead = head / headsPerKey;
    for (uint64_t i = 0; i < state.size(); ++i)
      state[i] = stateIn[uint64_t{head} * kHeadDim * kHeadDim + i];
    for (uint32_t token = 0; token < tokens; ++token) {
      const uint64_t gate = uint64_t{token} * valueHeads + head;
      const double d = decay[gate], b = fromBf16(beta[gate]);
      const uint16_t *k = keys + (uint64_t{token} * keyHeads + keyHead) * kHeadDim;
      const uint16_t *q = queries + (uint64_t{token} * keyHeads + keyHead) * kHeadDim;
      const uint64_t rowBase = (uint64_t{token} * valueHeads + head) * kHeadDim;
      for (uint32_t r = 0; r < kHeadDim; ++r) {
        double *s = &state[uint64_t{r} * kHeadDim];
        double memory = 0.0;
        for (uint32_t c = 0; c < kHeadDim; ++c) {
          s[c] *= d;
          memory += s[c] * fromBf16(k[c]);
        }
        const double delta = (fromBf16(values[rowBase + r]) - memory) * b;
        double output = 0.0;
        for (uint32_t c = 0; c < kHeadDim; ++c) {
          s[c] += fromBf16(k[c]) * delta;
          output += s[c] * fromBf16(q[c]);
        }
        const double got = fromBf16(recurrent[rowBase + r]);
        worstRows.add(got, output);
        // Half a bf16 ulp of rounding plus the fp32 accumulation drift.
        rowUlps = std::max(rowUlps, std::fabs(got - output) /
                                        (bf16Ulp(output) + 1e-5));
      }
    }
    for (uint64_t i = 0; i < state.size(); ++i)
      worstState.add(stateOut[uint64_t{head} * kHeadDim * kHeadDim + i],
                     state[i]);
  }
  require(rowUlps <= 1.0, label + "recurrent rows are off by " +
                              std::to_string(rowUlps) + " bf16 ulps");
  require(worstState.error <= 1e-5,
          label + "recurrent state differs from the fp64 reference by " +
              std::to_string(worstState.error));

  // Gated output norm from the GPU's recurrent rows. Almost every output is
  // the reference's own double rounding; the rest are rounding ties the
  // kernel's fp32 math breaks the other way. Norm weights rounded to bf16
  // would move a large fraction of them.
  const auto *hidden = data<uint16_t>(buffers.hidden);
  double hiddenUlps = 0.0;
  uint64_t hiddenInexact = 0;
  for (uint32_t token = 0; token < tokens; ++token) {
    for (uint32_t head = 0; head < valueHeads; ++head) {
      const uint64_t base = (uint64_t{token} * valueHeads + head) * kHeadDim;
      const std::vector<double> normalized =
          splash::test::rmsNorm(recurrent + base, buffers.mixerNorm, kHeadDim);
      for (uint32_t dim = 0; dim < kHeadDim; ++dim) {
        const double z = fromBf16(packed[uint64_t{token} * packedWidth + convDim +
                                         head * kHeadDim + dim]);
        const double ref = roundBf16(roundBf16(normalized[dim]) * outputGate(shape, z));
        const double got = fromBf16(hidden[base + dim]);
        require(std::isfinite(got), label + "gated output is not finite");
        hiddenUlps = std::max(hiddenUlps, std::fabs(got - ref) / bf16Ulp(ref));
        hiddenInexact += got != ref;
      }
    }
  }
  require(hiddenUlps <= 2.0, label + "gated output is off by " +
                                 std::to_string(hiddenUlps) + " bf16 ulps");
  const double inexact =
      double(hiddenInexact) / (uint64_t{tokens} * valueWidth);
  require(inexact <= 0.01, label + "gated output differs from the reference in " +
                               std::to_string(inexact * 100) + "% of values");

  std::cout << label << "prepare " << prepareUlps << " ulps (max|err| "
            << worstPrepare.error << "), beta max|err| " << worstBeta.error
            << ", decay max|err| " << worstDecay.error << ", rows " << rowUlps
            << " ulps (max|err| " << worstRows.error << "), state max|err| "
            << worstState.error << ", hidden " << hiddenUlps << " ulps ("
            << inexact * 100 << "% inexact)\n";
}

// A scan's error against the recurrence in fp64: each value head's state's, over
// that state's root mean square; the share of the output values that are not the
// recurrence's rounded to bf16; and the worst of them, by what it is off beyond
// that rounding, over the most its state row can give, the query's length times
// the row's, the longest since a block before it.
struct ScanError final {
  struct Output {
    double error = 0.0;
    uint32_t head = 0, token = 0, row = 0;
  };
  std::vector<double> heads;
  double misrounded = 0.0;
  Output worst;

  [[nodiscard]] double state() const {
    double squares = 0.0;
    for (const double head : heads) squares += head * head;
    return std::sqrt(squares / heads.size());
  }
  [[nodiscard]] uint32_t worstHead() const {
    return static_cast<uint32_t>(std::max_element(heads.begin(), heads.end()) - heads.begin());
  }
};

// What a scan in blocks may err by on any rows. At heads that forget within a
// few tokens the scan by tokens is nearly exact: two or three fp32 roundings
// lie between its state and the recurrence's. A block has about ten: its
// solve's coefficients, its residual and its updates each lose up to a unit of
// fp32's last place as two half parts, and each product and sum rounds once
// more. One rounding is 0.3 to 0.7 of 2^-24 of a state's root mean square, so
// ten come to about two: both states are then as near as fp32 holds them, and
// the outputs, rounded to bf16 at 2^-9, see neither. Over 36 chunks of the
// 35B's and the 27B's real states, the 929 heads that the scan by tokens has
// within 5 came to 1.8 in blocks, 4.4 the worst. Everywhere else the scan by
// tokens' own error is the bar.
constexpr double kNearState = 2.5 * 0x1p-24, kNearHead = 5.0 * 0x1p-24, kNearRows = 3e-4;
// And what a head that forgets steadily may err by in blocks, however far the
// scan by tokens drifts there (to 513 over 2048 rows): its blocks' decays round
// the same way every block, which the scan carries instead
// (GDNBlockSolution::decay_rest). With the carry the worst heads came to 13.6
// to 15.2 over 2048 rows, an M6's; without it one passed 28 by 1001.
constexpr double kSteadyHead = 20.0 * 0x1p-24;
// And what any output of theirs may: the share of the misrounded ones alone
// would let a token's be wrong altogether. The worst came to 4.1, and to 28
// where a block writes over loud values, whose rounding it keeps
// (common/gdn_blocks.h), which no other bound here allows for.
constexpr double kOutput = 8.0 * 0x1p-24, kOverwritten = 64.0 * 0x1p-24;

void requireOutputs(const ScanError &blocks, double most, const std::string &label) {
  const ScanError::Output &worst = blocks.worst;
  require(worst.error <= most, label + "output " + std::to_string(worst.row) + " of head " +
                                   std::to_string(worst.head) + " at token " + std::to_string(worst.token) +
                                   " is off by " + std::to_string(worst.error * 0x1p24) +
                                   " of 2^-24 of what its state row can give");
}

void requireNoWorse(const ScanError &blocks, const ScanError &byToken, const std::string &label) {
  const auto hold = [&](double got, double bar, double near, double unit, const std::string &what) {
    require(got <= std::max(bar, near), label + "the scan in blocks is less exact than the scan by tokens: " + what +
                                            " " + std::to_string(got / unit) + " against " + std::to_string(bar / unit));
  };
  const uint32_t worst = blocks.worstHead();
  hold(blocks.state(), byToken.state(), kNearState, 0x1p-24, "its state, in 2^-24,");
  hold(blocks.heads[worst], byToken.heads[byToken.worstHead()], kNearHead, 0x1p-24,
       "its worst head (" + std::to_string(worst) + "), in 2^-24,");
  hold(blocks.misrounded, byToken.misrounded, kNearRows, 1e-2, "its outputs not rounded right, in percent,");
  requireOutputs(blocks, kOutput, label);
}

// The root mean square over a head under which the gate takes a token's outputs
// for nothing. It divides them by the root of their mean square plus an epsilon
// of 1e-6 (kRmsEpsilon), a thousandth where they are small, so such outputs
// leave it under a thousandth of an ordinary token's.
constexpr double kNothing = 1e-6;

// The errors of scans of the same rows, each a prefill's buffers. `prepared` is
// a prefill by tokens of those rows, whose keys, queries, values and gates
// every one of them read. A state row is an independent recurrence, so each
// counts in units of its values' size (valueSize). What has decayed to near
// fp32's smallest normal number, which loses its last bits there and fp64 does
// not, counts as nothing: 1e-16 of a state row's size, and outputs of 1e-30.
// Outputs the gate takes for nothing are not judged by their rounding but by
// their error, whose root mean square stays under kNothing too, and finite: a
// block's residuals reach down to 2^-39 of their state row's largest
// (common/gdn_blocks.h), and where a head forgets more than that within a block
// and its values are zero from there on, as at Gates::Extreme's kind 1, what is
// left of its outputs is not rounded right.
std::vector<ScanError> scanErrors(const GdnShape &shape, uint32_t tokens, Gates gates, const GdnPrefillBuffers &prepared,
                                  std::span<const GdnPrefillBuffers *const> scans, const std::string &label) {
  const uint32_t keyHeads = shape.keyHeads, valueHeads = shape.valueHeads;
  const uint16_t *keys = data<uint16_t>(prepared.keyRows), *queries = keys + uint64_t{tokens} * keyHeads * kHeadDim;
  const uint16_t *values = data<uint16_t>(prepared.values), *beta = data<uint16_t>(prepared.beta);
  const float *decay = data<float>(prepared.decay), *stateIn = data<float>(prepared.recurrentIn);
  struct Head {
    std::vector<double> state;
    std::vector<uint64_t> misrounded, vanished;
    std::vector<ScanError::Output> worst;
  };
  std::vector<Head> results(valueHeads);
  const auto check = [&](uint32_t head) {
    const uint32_t keyHead = head / (valueHeads / keyHeads);
    const uint64_t cell = uint64_t{head} * kHeadDim * kHeadDim;
    std::vector<double> state(stateIn + cell, stateIn + cell + kHeadDim * kHeadDim);
    Head &result = results[head];
    result.misrounded.resize(scans.size());
    result.vanished.resize(scans.size());
    result.worst.resize(scans.size());
    // The squared lengths of the state's rows after a token and the sixteen
    // before it, which hold its block's and the one the block starts from.
    constexpr uint32_t kLengths = SPLASH_GDN_BLOCK_ROWS + 1;
    std::vector<std::array<double, kLengths>> lengths(kHeadDim);
    for (uint32_t row = 0; row < kHeadDim; ++row) {
      const double *s = &state[uint64_t{row} * kHeadDim];
      lengths[row].fill(std::inner_product(s, s + kHeadDim, s, 0.0));
    }
    double k[kHeadDim], q[kHeadDim];
    for (uint32_t token = 0; token < tokens; ++token) {
      const uint64_t gate = uint64_t{token} * valueHeads + head, key = (uint64_t{token} * keyHeads + keyHead) * kHeadDim;
      const double d = decay[gate], b = fromBf16(beta[gate]);
      for (uint32_t c = 0; c < kHeadDim; ++c) {
        k[c] = fromBf16(keys[key + c]);
        q[c] = fromBf16(queries[key + c]);
      }
      const double query = std::inner_product(q, q + kHeadDim, q, 0.0);
      double outputs[kHeadDim], squares = 0.0;
      for (uint32_t row = 0; row < kHeadDim; ++row) {
        double *s = &state[uint64_t{row} * kHeadDim], memory = 0.0, output = 0.0, length = 0.0;
        for (uint32_t c = 0; c < kHeadDim; ++c) memory += (s[c] *= d) * k[c];
        const double delta = (fromBf16(values[gate * kHeadDim + row]) - memory) * b;
        for (uint32_t c = 0; c < kHeadDim; ++c) {
          output += (s[c] += k[c] * delta) * q[c];
          length += s[c] * s[c];
        }
        lengths[row][token % kLengths] = length;
        outputs[row] = output;
        squares += output * output;
      }
      const bool nothing = std::sqrt(squares / kHeadDim) < kNothing;
      for (size_t scan = 0; scan < scans.size(); ++scan) {
        const uint16_t *got = data<uint16_t>(scans[scan]->recurrentRows) + gate * kHeadDim;
        double errors = 0.0;
        for (uint32_t row = 0; row < kHeadDim; ++row) {
          const double value = fromBf16(got[row]), off = std::fabs(value - outputs[row]);
          const double rounding = bf16Ulp(outputs[row]) / 2;
          errors += off * off;
          result.misrounded[scan] += !nothing && std::fabs(outputs[row]) > 1e-30 && value != roundBf16(outputs[row]);
          if (off <= rounding) continue;
          const double error = (off - rounding) / std::sqrt(query * std::ranges::max(lengths[row]));
          // A NaN compares false, and nothing is worse.
          if (!(error <= result.worst[scan].error))
            result.worst[scan] = {std::isnan(error) ? INFINITY : error, head, token, row};
        }
        // A NaN compares false.
        result.vanished[scan] += nothing && !(std::sqrt(errors / kHeadDim) < kNothing);
      }
    }
    for (const GdnPrefillBuffers *scan : scans) {
      const float *got = data<float>(scan->recurrentOut) + cell;
      double errors = 0.0, squares = 0.0;
      for (uint32_t row = 0; row < kHeadDim; ++row) {
        const double unit = gates == Gates::Extreme ? valueSize(head, row) : 1.0;
        for (uint32_t c = 0; c < kHeadDim; ++c) {
          const uint64_t i = uint64_t{row} * kHeadDim + c;
          errors += (got[i] - state[i]) * (got[i] - state[i]) / (unit * unit);
          squares += std::max(state[i] * state[i] / (unit * unit), 1e-32);
        }
      }
      result.state.push_back(std::sqrt(errors / squares));
    }
  };
  std::atomic<uint32_t> next = 0;
  std::vector<std::thread> threads;
  for (uint32_t thread = 0; thread < std::max(1u, std::thread::hardware_concurrency()); ++thread)
    threads.emplace_back([&] {
      for (uint32_t head = next++; head < valueHeads; head = next++) check(head);
    });
  for (std::thread &thread : threads) thread.join();
  std::vector<ScanError> errors(scans.size());
  for (size_t scan = 0; scan < scans.size(); ++scan) {
    uint64_t misrounded = 0;
    for (const Head &head : results) {
      errors[scan].heads.push_back(head.state[scan]);
      misrounded += head.misrounded[scan];
      require(std::isfinite(head.state[scan]), label + "the state of head " + std::to_string(&head - results.data()) +
                                                   " of scan " + std::to_string(scan) + " is not finite");
      require(!head.vanished[scan], label + std::to_string(head.vanished[scan]) + " tokens of head " +
                                        std::to_string(&head - results.data()) + " of scan " + std::to_string(scan) +
                                        " whose outputs the gate takes for nothing have an error it does not");
      if (head.worst[scan].error > errors[scan].worst.error) errors[scan].worst = head.worst[scan];
    }
    errors[scan].misrounded = double(misrounded) / (double(valueHeads) * kHeadDim * tokens);
  }
  return errors;
}

// The scans in blocks of `tokens` rows, of each of `plans`, against the scan by
// tokens of the same: the rows each prepares are the same bytes, and the
// blocks' state and output rows are no further from the recurrence than the
// tokens' (requireNoWorse). The scratch holds NaN before each, so that a value
// read before it is written shows, and a row past the blocks' that a partial
// last one must not write. Returns the errors, a plan's each.
std::vector<ScanError> compareScans(MetalBackend &backend, const GdnShape &shape, uint32_t tokens, Gates gates,
                                    std::span<const GdnPrefillPlan> plans) {
  const std::string label = "vh" + std::to_string(shape.valueHeads) + " tokens=" + std::to_string(tokens) +
                            gatesName(gates) + ": ";
  const uint64_t rowBytes = uint64_t{shape.valueHeads} * kHeadDim * 2;
  std::vector<GdnPrefillBuffers> runs{randomPrefill(backend, shape, tokens, true, gates)};
  for (size_t index = 0; index < plans.size(); ++index) {
    const GdnPrefillBuffers &first = runs.front();
    runs.push_back(prefillBuffers(backend, shape, tokens, first.packed, first.convolutionIn, first.recurrentIn,
                                  first.convolutionWeights, first.decayWeights, first.timeBias, first.mixerNorm));
    runs.back().recurrentRows = shared(backend, (uint64_t{tokens} + 1) * rowBytes, "recurrent rows");
  }
  std::vector<const GdnPrefillBuffers *> scans;
  for (const GdnPrefillBuffers &run : runs) {
    for (const MetalBuffer *scratch : {&run.keyRows, &run.values, &run.decay, &run.beta, &run.recurrentRows,
                                       &run.recurrentOut, &run.hidden})
      std::memset(scratch->contents(), 0xff, scratch->sizeBytes());
    const GdnPrefillPlan plan = scans.empty() ? kTokenScan : plans[scans.size() - 1];
    submitPrefill(backend, run, shape, tokens, label, GdnHeadOrder::Grouped, GdnStateFormat::Float32, plan);
    scans.push_back(&run);
  }
  const GdnPrefillBuffers &byToken = runs.front();
  const std::vector<uint16_t> keys = keysOf(byToken, shape, tokens, kTokenScan);
  std::vector<ScanError> errors = scanErrors(shape, tokens, gates, byToken, scans, label);
  for (size_t index = 0; index < plans.size(); ++index) {
    const GdnPrefillBuffers &inBlocks = runs[index + 1];
    const std::string where = label.substr(0, label.size() - 2) + planName(plans[index]) + ": ";
    require(keysOf(inBlocks, shape, tokens, plans[index], keys) == keys, where + "its keys are not the tokens'");
    for (const auto member : {&GdnPrefillBuffers::values, &GdnPrefillBuffers::decay, &GdnPrefillBuffers::beta,
                              &GdnPrefillBuffers::convolutionOut})
      require(std::memcmp((inBlocks.*member).contents(), (byToken.*member).contents(), (byToken.*member).sizeBytes()) ==
                  0,
              where + "its prepared rows are not the tokens'");
    const auto *past = data<uint8_t>(inBlocks.recurrentRows) + tokens * rowBytes;
    require(std::all_of(past, past + rowBytes, [](uint8_t byte) { return byte == 0xff; }),
            where + "it writes past its rows");
    const ScanError &error = errors[index + 1];
    if (gates == Gates::Overwritten) requireOutputs(error, kOverwritten, where);
    else requireNoWorse(error, errors[0], where);
    const uint32_t worst = error.worstHead();
    require(gates != Gates::Steady || error.heads[worst] <= kSteadyHead,
            where + "head " + std::to_string(worst) + " drifts, " + std::to_string(error.heads[worst] * 0x1p24) +
                " of 2^-24");
  }
  errors.erase(errors.begin());
  return errors;
}

// compareScans at every row count from a block's to past four whose rows hold
// their blocks, which have every length of a partial last one, and at longer
// ones to a chunk's most.
void runBlockScans(MetalBackend &backend, const GdnShape &shape, std::span<const GdnPrefillPlan> plans) {
  for (const Gates gates : {Gates::Mixed, Gates::Steady, Gates::Extreme, Gates::Overwritten}) {
    struct Most {
      double state = 0.0, head = 0.0, misrounded = 0.0, output = 0.0;
      uint32_t cases = 0;
    };
    std::vector<Most> most(plans.size());
    const auto compare = [&](uint32_t tokens) {
      std::vector<GdnPrefillPlan> fitting;
      for (const GdnPrefillPlan &plan : plans)
        if (plan.inBlocks(shape, tokens)) fitting.push_back(plan);
      if (fitting.empty()) return;
      const std::vector<ScanError> errors = compareScans(backend, shape, tokens, gates, fitting);
      for (size_t index = 0; index < fitting.size(); ++index) {
        Most &of = most[std::ranges::find(plans, fitting[index]) - plans.begin()];
        const ScanError &error = errors[index];
        of = {std::max(of.state, error.state()), std::max(of.head, error.heads[error.worstHead()]),
              std::max(of.misrounded, error.misrounded), std::max(of.output, error.worst.error), of.cases + 1};
      }
    };
    for (uint32_t tokens = SPLASH_GDN_BLOCK_ROWS; tokens <= 5 * SPLASH_GDN_BLOCK_ROWS; ++tokens) compare(tokens);
    for (const uint32_t tokens : {127u, 129u, 300u, 1001u, 2048u}) compare(tokens);
    for (size_t index = 0; index < plans.size(); ++index)
      std::cout << "vh" << shape.valueHeads << gatesName(gates) << planName(plans[index]) << ": " << most[index].cases
                << " row counts; the state at most " << most[index].state * 0x1p24 << " of 2^-24 from the recurrence, "
                << most[index].head * 0x1p24 << " a head, " << most[index].misrounded * 100
                << "% of the outputs not rounded right, the worst off by " << most[index].output * 0x1p24
                << " of 2^-24 of what its state row can give\n";
  }
}

void requireSameBytes(const MetalBuffer &got, const MetalBuffer &want,
                      uint64_t wantOffset, uint64_t bytes,
                      const std::string &message) {
  require(std::memcmp(got.contents(),
                      static_cast<const uint8_t *>(want.contents()) +
                          wantOffset,
                      bytes) == 0,
          message);
}

// The scan is exactly sequential, so a chunk split at any token, with the
// fp32 state and the convolution carry handed from the first part to the
// second, reproduces the single-pass outputs byte for byte. Decode continues
// a prefill state on that basis; a reassociated or deferred-decay scan would
// break it, so the invariant is checked rather than assumed. The split points
// are odd, so they fall inside a scan block.
void runSplitCase(MetalBackend &backend, const GdnShape &shape,
                  uint32_t tokens, uint32_t split) {
  const std::string label = "vh" + std::to_string(shape.valueHeads) +
                            " tokens=" + std::to_string(tokens) + " split=" +
                            std::to_string(split) + ": ";
  const uint64_t rowBytes = uint64_t{shape.packedWidth} * 2;
  const uint64_t keyBytes = uint64_t{shape.keyHeads} * kHeadDim * 2;
  const uint64_t valueBytes = uint64_t{shape.valueHeads} * kHeadDim * 2;
  const uint32_t rest = tokens - split;

  GdnPrefillBuffers whole = randomPrefill(backend, shape, tokens);
  submitPrefill(backend, whole, shape, tokens, label);
  GdnPrefillBuffers first = prefillBuffers(
      backend, shape, split, backend.view(whole.packed, 0, split * rowBytes),
      whole.convolutionIn, whole.recurrentIn, whole.convolutionWeights,
      whole.decayWeights, whole.timeBias, whole.mixerNorm);
  submitPrefill(backend, first, shape, split, label);
  GdnPrefillBuffers second = prefillBuffers(
      backend, shape, rest,
      backend.view(whole.packed, split * rowBytes, rest * rowBytes),
      first.convolutionOut, first.recurrentOut, whole.convolutionWeights,
      whole.decayWeights, whole.timeBias, whole.mixerNorm);
  submitPrefill(backend, second, shape, rest, label);

  const auto *got = data<uint8_t>(second.keyRows), *want = data<uint8_t>(whole.keyRows);
  for (uint64_t half = 0; half < 2; ++half)
    require(std::memcmp(got + half * rest * keyBytes, want + (half * tokens + split) * keyBytes, rest * keyBytes) == 0,
            label + (half ? "queries" : "keys") + " differ after the carry");
  requireSameBytes(second.values, whole.values, split * valueBytes,
                   rest * valueBytes, label + "values differ after the carry");
  requireSameBytes(second.convolutionOut, whole.convolutionOut, 0,
                   whole.convolutionOut.sizeBytes(),
                   label + "convolution carry differs");
  requireSameBytes(first.recurrentRows, whole.recurrentRows, 0,
                   split * valueBytes, label + "first-part rows differ");
  requireSameBytes(second.recurrentRows, whole.recurrentRows,
                   split * valueBytes, rest * valueBytes,
                   label + "second-part rows differ");
  requireSameBytes(second.recurrentOut, whole.recurrentOut, 0,
                   whole.recurrentOut.sizeBytes(),
                   label + "recurrent state differs");
  requireSameBytes(second.hidden, whole.hidden, split * valueBytes,
                   rest * valueBytes, label + "hidden rows differ");
  std::cout << label << "byte-identical to the single pass\n";
}

// A bf16 state's scan computes as the fp32 state's does: from the same state,
// whose values bf16 holds, its recurrent and hidden rows are the fp32 scan's
// byte for byte, and the state it stores is the fp32 scan's rounded to
// nearest even.
void runBfloatStateCase(MetalBackend &backend, const GdnShape &shape,
                        uint32_t tokens, GdnPrefillPlan plan) {
  const std::string label = "vh" + std::to_string(shape.valueHeads) +
                            " tokens=" + std::to_string(tokens) +
                            planName(plan) + " bf16 state: ";
  GdnPrefillBuffers wide = randomPrefill(backend, shape, tokens);
  const uint64_t elements = wide.recurrentIn.sizeBytes() / 4;
  MetalBuffer narrowIn = shared(backend, elements * 2, "bf16 state in");
  auto *wideState = data<float>(wide.recurrentIn);
  auto *narrowState = data<uint16_t>(narrowIn);
  for (uint64_t i = 0; i < elements; ++i) {
    narrowState[i] = toBf16(wideState[i]);
    wideState[i] = static_cast<float>(fromBf16(narrowState[i]));
  }
  GdnPrefillBuffers narrow = prefillBuffers(
      backend, shape, tokens, wide.packed, wide.convolutionIn, narrowIn,
      wide.convolutionWeights, wide.decayWeights, wide.timeBias,
      wide.mixerNorm);
  submitPrefill(backend, wide, shape, tokens, label, GdnHeadOrder::Grouped, GdnStateFormat::Float32, plan);
  submitPrefill(backend, narrow, shape, tokens, label, GdnHeadOrder::Grouped,
                GdnStateFormat::BFloat16, plan);
  requireSameBytes(narrow.recurrentRows, wide.recurrentRows, 0,
                   wide.recurrentRows.sizeBytes(),
                   label + "recurrent rows differ from the fp32 scan's");
  requireSameBytes(narrow.hidden, wide.hidden, 0, wide.hidden.sizeBytes(),
                   label + "hidden rows differ from the fp32 scan's");
  const auto *wideOut = data<float>(wide.recurrentOut);
  const auto *narrowOut = data<uint16_t>(narrow.recurrentOut);
  for (uint64_t i = 0; i < elements; ++i)
    require(narrowOut[i] == toBf16(wideOut[i]),
            label + "the state is not the fp32 scan's rounded to nearest even");
  std::cout << label << "the fp32 scan's rows and its state rounded\n";
}

// A lane of a ragged prefill command: its rows among the command's and the
// rows after which it caches its state, the last of which may be its rows'
// end.
struct RaggedLane final {
  uint32_t rowBegin = 0;
  uint32_t tokens = 0;
  std::vector<uint32_t> captures;
};

// One run of a ragged command: the command's row buffers and each lane's
// final state and, where the run caches them, the states inside its rows.
struct RaggedRun final {
  GdnPrefillBuffers rows;
  std::vector<MetalBuffer> convolution;
  std::vector<MetalBuffer> recurrent;
  std::vector<std::vector<GdnPrefillCapture>> captures;
};

// A prefill that caches states inside its rows runs the prepare and scan
// dispatches once per run between them, chaining the state through its own
// output, and the gate once, each cached state's codes following the run
// that ends at it and the state continuing from them decoded: ragged lanes
// in one command, each from the shared starting state, caching one to three
// states at rows off the scan block, with segments of one and two rows, one
// also at its rows' end. Each cached state is the state a prefill split there
// stores, convolution carry byte for byte and its recurrent state's codes as
// the CPU makes them of the split's state, and the whole command equals the
// split whose parts each start from the codes decoded, as a request restored
// from them does. Cached in the running format, the command equals the plain
// split; with an fp32 state, whose segments a scan by tokens does not show, it
// also equals the single pass. A scan in blocks starts its blocks again after
// each state, in runs of a row to several hundred, some of them by tokens, and
// stays, cached in the running format, no further from the recurrence than the
// scan by tokens of the whole rows.
void runCapturedStatesCase(MetalBackend &backend, const GdnShape &shape, GdnStateFormat format, GdnPrefillPlan plan) {
  const std::string label = "vh" + std::to_string(shape.valueHeads) + " " +
                            std::string(splash::ops::formatName(format)) +
                            planName(plan) + " captured states: ";
  const std::vector<RaggedLane> lanes{
      {0, 37, {17}}, {37, 1000, {1, 333, 998, 1000}}, {1037, 611, {300, 302}}, {1648, 400, {}}};
  const uint32_t tokens = 2048;
  GdnPrefillBuffers source = randomPrefill(backend, shape, tokens);
  const uint64_t elements = source.recurrentIn.sizeBytes() / 4;
  const uint64_t stateBytes = elements * splash::ops::elementBytes(format);
  const uint64_t carriedBytes = uint64_t{kCarried} * shape.convolutionDimension * 2;
  if (format == GdnStateFormat::BFloat16) {
    MetalBuffer narrow = shared(backend, stateBytes, "bf16 state in");
    for (uint64_t i = 0; i < elements; ++i)
      data<uint16_t>(narrow)[i] = toBf16(data<float>(source.recurrentIn)[i]);
    source.recurrentIn = narrow;
  }
  const uint32_t stateRows = shape.valueHeads * kHeadDim;
  const uint64_t codesBytes = state_codec_layer_bytes(stateRows, kHeadDim);
  const uint64_t keyBytes = uint64_t{shape.keyHeads} * kHeadDim * 2;
  const uint64_t valueBytes = uint64_t{shape.valueHeads} * kHeadDim * 2;
  const auto run = [&] {
    RaggedRun result{prefillBuffers(backend, shape, tokens, source.packed, source.convolutionIn,
                                    source.recurrentIn, source.convolutionWeights, source.decayWeights,
                                    source.timeBias, source.mixerNorm),
                     {}, {}, {}};
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
      result.convolution.push_back(shared(backend, carriedBytes, "lane conv out"));
      result.recurrent.push_back(shared(backend, stateBytes, "lane state out"));
    }
    return result;
  };
  // A run's rows [begin, begin + count) from the given states to the given
  // states.
  const auto rows = [&](const RaggedRun &target, uint32_t begin, uint32_t count, MetalBuffer convolutionIn,
                        MetalBuffer recurrentIn, MetalBuffer convolutionOut, MetalBuffer recurrentOut) {
    const auto view = [&](const MetalBuffer &buffer, uint64_t rowBytes) {
      return backend.view(buffer, begin * rowBytes, count * rowBytes);
    };
    const GdnPrefillBuffers &r = target.rows;
    return GdnPrefillBuffers{view(r.packed, uint64_t{shape.packedWidth} * 2), r.convolutionWeights,
                             std::move(convolutionIn), std::move(convolutionOut), view(r.keyRows, 2 * keyBytes),
                             view(r.values, valueBytes), r.decayWeights, r.timeBias,
                             view(r.decay, uint64_t{shape.valueHeads} * 4),
                             view(r.beta, uint64_t{shape.valueHeads} * 2), std::move(recurrentIn),
                             std::move(recurrentOut), view(r.recurrentRows, valueBytes), r.mixerNorm,
                             view(r.hidden, valueBytes)};
  };
  const auto submit = [&](const CommandGraph &graph) { (void)backend.submitCommandAsync(graph.dispatches()).wait(); };

  // A lane split at its cached states, each part a prefill of its own; with
  // `restore`, each part past a cached state starts from its codes decoded.
  // The lane's last state: with `restore` and a state cached at its end, its
  // codes decoded, as the command leaves it.
  const StateCodecShape codec{1, stateRows, kHeadDim, stateBytes, codesBytes, format};
  const auto addSplit = [&](CommandGraph &graph, RaggedRun &target, size_t lane, bool restore) {
    const RaggedLane &ragged = lanes[lane];
    const bool atEnd = !ragged.captures.empty() && ragged.captures.back() == ragged.tokens;
    MetalBuffer convolution = source.convolutionIn, recurrent = source.recurrentIn;
    uint32_t begin = 0;
    const size_t splitParts = ragged.captures.size() - (atEnd ? 1 : 0) + 1;
    for (size_t part = 0; part < splitParts; ++part) {
      const bool last = part + 1 == splitParts;
      const uint32_t end = last ? ragged.tokens : ragged.captures[part];
      const MetalBuffer convolutionOut = last ? target.convolution[lane] : target.captures[lane][part].convolution;
      const MetalBuffer recurrentOut = last ? target.recurrent[lane] : target.captures[lane][part].recurrent;
      GDN::addPrefill(graph, backend,
                      rows(target, ragged.rowBegin + begin, end - begin, convolution, recurrent, convolutionOut,
                           recurrentOut),
                      shape, end - begin, format, GdnHeadOrder::Grouped, {}, true, plan);
      convolution = convolutionOut;
      recurrent = recurrentOut;
      if (restore && (!last || atEnd)) {
        const MetalBuffer codes = shared(backend, codesBytes, "split codes");
        recurrent = shared(backend, stateBytes, "restored state");
        StateCodec::addQuantize(graph, recurrentOut, codes, codec);
        StateCodec::addDequantize(graph, codes, recurrent, codec);
      }
      begin = end;
    }
    return recurrent;
  };

  RaggedRun captured = run(), single = run(), split = run(), restored = run();
  captured.captures.resize(lanes.size());
  split.captures.resize(lanes.size());
  restored.captures.resize(lanes.size());
  CommandGraph capturing, whole, parts, restoring;
  std::vector<MetalBuffer> restoredEnds;
  uint64_t dispatches = 0;
  for (size_t lane = 0; lane < lanes.size(); ++lane) {
    const RaggedLane &ragged = lanes[lane];
    // The splits' states are the running ones, the command's their codes.
    for (uint32_t row : ragged.captures) {
      captured.captures[lane].push_back(
          {row, shared(backend, carriedBytes, "captured conv"), shared(backend, codesBytes, "captured codes")});
      split.captures[lane].push_back(
          {row, shared(backend, carriedBytes, "split conv"), shared(backend, stateBytes, "split state")});
      restored.captures[lane].push_back(
          {row, shared(backend, carriedBytes, "restored conv"), shared(backend, stateBytes, "restored split state")});
    }
    GDN::addPrefill(capturing, backend,
                    rows(captured, ragged.rowBegin, ragged.tokens, source.convolutionIn, source.recurrentIn,
                         captured.convolution[lane], captured.recurrent[lane]),
                    shape, ragged.tokens, format, GdnHeadOrder::Grouped, captured.captures[lane], true, plan);
    const bool atEnd = !ragged.captures.empty() && ragged.captures.back() == ragged.tokens;
    dispatches += 2 * (ragged.captures.size() - (atEnd ? 1 : 0) + 1) + 1 + 2 * ragged.captures.size();
    GDN::addPrefill(whole, backend,
                    rows(single, ragged.rowBegin, ragged.tokens, source.convolutionIn, source.recurrentIn,
                         single.convolution[lane], single.recurrent[lane]),
                    shape, ragged.tokens, format, GdnHeadOrder::Grouped, {}, true, plan);
    // Each run in blocks solves them in a dispatch of its own.
    uint32_t begin = 0;
    for (uint32_t row : ragged.captures) dispatches += plan.inBlocks(shape, row - std::exchange(begin, row));
    if (!atEnd) dispatches += plan.inBlocks(shape, ragged.tokens - begin);
    addSplit(parts, split, lane, false);
    restoredEnds.push_back(addSplit(restoring, restored, lane, true));
  }
  require(capturing.dispatches().size() == dispatches,
          label + "a cached state does not add one prepare and one scan inside the rows, one quantize and one "
                  "dequantize");
  submit(capturing);
  submit(whole);
  submit(parts);
  submit(restoring);

  const auto same = [&](const MetalBuffer &got, const MetalBuffer &want, const std::string &what) {
    requireSameBytes(got, want, 0, want.sizeBytes(), label + what);
  };
  const auto sameRows = [&](const RaggedRun &got, const RaggedRun &want, const std::string &against) {
    for (const auto &[member, what] :
         std::initializer_list<std::pair<MetalBuffer GdnPrefillBuffers::*, const char *>>{
             {&GdnPrefillBuffers::values, "values"}, {&GdnPrefillBuffers::decay, "decay"},
             {&GdnPrefillBuffers::beta, "beta"}, {&GdnPrefillBuffers::recurrentRows, "recurrent rows"},
             {&GdnPrefillBuffers::hidden, "hidden rows"}})
      same(got.rows.*member, want.rows.*member, std::string(what) + " differ from " + against);
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
      same(got.convolution[lane], want.convolution[lane], "convolution carry differs from " + against);
      same(got.recurrent[lane], want.recurrent[lane], "recurrent state differs from " + against);
    }
  };
  // The codes the CPU makes of a split's state, widened from bf16.
  const auto codesOf = [&](const MetalBuffer &state) {
    std::vector<float> values(elements);
    for (uint64_t i = 0; i < elements; ++i)
      values[i] = format == GdnStateFormat::Float32 ? data<float>(state)[i]
                                                    : static_cast<float>(fromBf16(data<uint16_t>(state)[i]));
    return splash::test::stateCodesReference(values.data(), stateRows, kHeadDim);
  };
  for (size_t lane = 0; lane < lanes.size(); ++lane)
    for (size_t index = 0; index < lanes[lane].captures.size(); ++index) {
      const uint32_t row = lanes[lane].captures[index];
      const std::string where = " of lane " + std::to_string(lane) + " at row " + std::to_string(row);
      const bool end = row == lanes[lane].tokens;
      if (!end)
        same(captured.captures[lane][index].convolution, restored.captures[lane][index].convolution,
             "cached convolution carry differs from the split's" + where);
      const std::vector<uint8_t> codes =
          codesOf(end ? restored.recurrent[lane] : restored.captures[lane][index].recurrent);
      require(std::memcmp(captured.captures[lane][index].recurrent.contents(), codes.data(), codes.size()) == 0,
              label + "cached codes differ from the CPU's of the split's state" + where);
    }
  // A cached state in the running format (--cached-states exact) captures
  // the split's state as it is, byte for byte.
  RaggedRun exact = run();
  exact.captures.resize(lanes.size());
  CommandGraph exactCapturing;
  for (size_t lane = 0; lane < lanes.size(); ++lane) {
    for (uint32_t row : lanes[lane].captures)
      exact.captures[lane].push_back(
          {row, shared(backend, carriedBytes, "exact conv"), shared(backend, stateBytes, "exact state")});
    GDN::addPrefill(exactCapturing, backend,
                    rows(exact, lanes[lane].rowBegin, lanes[lane].tokens, source.convolutionIn, source.recurrentIn,
                         exact.convolution[lane], exact.recurrent[lane]),
                    shape, lanes[lane].tokens, format, GdnHeadOrder::Grouped, exact.captures[lane], false, plan);
  }
  submit(exactCapturing);
  for (size_t lane = 0; lane < lanes.size(); ++lane)
    for (size_t index = 0; index < lanes[lane].captures.size(); ++index) {
      const bool end = lanes[lane].captures[index] == lanes[lane].tokens;
      same(exact.captures[lane][index].recurrent, end ? split.recurrent[lane] : split.captures[lane][index].recurrent,
           "an exact cached state differs from the split's state of lane " + std::to_string(lane) + " at row " +
               std::to_string(lanes[lane].captures[index]));
    }
  RaggedRun restoredLast = restored;
  restoredLast.recurrent = restoredEnds;
  sameRows(captured, restoredLast, "the split restored at each cached state");
  sameRows(exact, split, "the split");
  const bool invisible = format == GdnStateFormat::Float32 && plan == kTokenScan;
  if (invisible)
    sameRows(exact, single, "the single pass");
  if (format == GdnStateFormat::Float32 && plan != kTokenScan)
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
      const RaggedLane &ragged = lanes[lane];
      const RaggedRun tokenRun = run();
      const GdnPrefillBuffers byToken = rows(tokenRun, ragged.rowBegin, ragged.tokens, source.convolutionIn,
                                             source.recurrentIn, tokenRun.convolution[lane], tokenRun.recurrent[lane]),
                              inBlocks = rows(exact, ragged.rowBegin, ragged.tokens, source.convolutionIn,
                                              source.recurrentIn, exact.convolution[lane], exact.recurrent[lane]);
      submitPrefill(backend, byToken, shape, ragged.tokens, label);
      const GdnPrefillBuffers *const scans[] = {&byToken, &inBlocks};
      const std::vector<ScanError> errors = scanErrors(shape, ragged.tokens, Gates::Mixed, byToken, scans, label);
      requireNoWorse(errors[1], errors[0], label + "lane " + std::to_string(lane) + ", ");
    }
  std::cout << label << "each captured state is the split's, the command the split restored at each, and "
            << (invisible ? "cached exact the single pass\n" : "cached exact the split\n");
}

// The tiled head order only moves each value head's output block: over the
// same inputs, the tiled hidden rows are the grouped ones with head h at
// (h % heads per key) * key heads + h / heads per key, byte for byte, and the
// recurrent rows and state are unchanged. Tiled is a GGUF's order, so the
// norm is F32 as a GGUF stores it.
void runTiledCase(MetalBackend &backend, const GdnShape &shape,
                  uint32_t tokens) {
  const std::string label = "vh" + std::to_string(shape.valueHeads) +
                            " tokens=" + std::to_string(tokens) +
                            " tiled f32 norm: ";
  const uint32_t headsPerKey = shape.valueHeads / shape.keyHeads;
  const uint64_t headBytes = uint64_t{kHeadDim} * 2;
  GdnPrefillBuffers grouped = randomPrefill(backend, shape, tokens);
  submitPrefill(backend, grouped, shape, tokens, label);
  GdnPrefillBuffers tiled = prefillBuffers(
      backend, shape, tokens, grouped.packed, grouped.convolutionIn,
      grouped.recurrentIn, grouped.convolutionWeights, grouped.decayWeights,
      grouped.timeBias, grouped.mixerNorm);
  submitPrefill(backend, tiled, shape, tokens, label, GdnHeadOrder::Tiled);
  requireSameBytes(tiled.recurrentRows, grouped.recurrentRows, 0,
                   grouped.recurrentRows.sizeBytes(),
                   label + "recurrent rows differ");
  requireSameBytes(tiled.recurrentOut, grouped.recurrentOut, 0,
                   grouped.recurrentOut.sizeBytes(),
                   label + "recurrent state differs");
  const auto *got = data<const uint8_t>(tiled.hidden);
  const auto *want = data<const uint8_t>(grouped.hidden);
  for (uint64_t token = 0; token < tokens; ++token)
    for (uint32_t head = 0; head < shape.valueHeads; ++head) {
      const uint32_t position =
          (head % headsPerKey) * shape.keyHeads + head / headsPerKey;
      require(std::memcmp(got + (token * shape.valueHeads + position) * headBytes,
                          want + (token * shape.valueHeads + head) * headBytes,
                          headBytes) == 0,
              label + "hidden rows are not the grouped rows in tiled head order");
    }
  std::cout << label << "byte-identical to the grouped order\n";
}

// Each buffer the prefill reaches, at its extent and one element short: the
// packed rows up to the last row's alpha, the four taps of every channel's
// convolution weights and its three carried rows, the q/k/v and gate rows of
// every token, a value head's state in its format, and the mixer norm in
// its type. The prefill captures a state inside its rows, so each run of its
// dispatches reaches its views' extents, and the captured state's buffers have
// the state's. In blocks, whose solutions and padded last block lie in the
// rows' own hidden rows, the extents are the same.
void bufferExtents(MetalBackend &backend, const GdnShape &shape, bool float32,
                   GdnStateFormat format, GdnPrefillPlan plan) {
  const uint32_t tokens = plan == kTokenScan ? 37 : 117, captured = plan == kTokenScan ? 17 : 57;
  const GdnPrefillBuffers buffers = randomPrefill(backend, shape, tokens, float32);
  const uint64_t valueWidth = uint64_t{shape.valueHeads} * kHeadDim;
  const uint64_t keyRows = uint64_t{tokens} * shape.keyHeads * kHeadDim * 2;
  const uint64_t valueRows = tokens * valueWidth * 2;
  const uint64_t stateElement = splash::ops::elementBytes(format);
  const uint64_t state = valueWidth * kHeadDim * stateElement;
  const uint64_t codes = state_codec_layer_bytes(static_cast<uint32_t>(valueWidth), kHeadDim);
  const uint64_t carried = uint64_t{kCarried} * shape.convolutionDimension * 2;
  const GdnPrefillCapture capture{captured, shared(backend, carried, "captured conv"), shared(backend, codes, "captured codes")};
  const auto encode = [&](CommandGraph &graph, const GdnPrefillBuffers &changed,
                          const GdnPrefillCapture &capture) {
    GDN::addPrefill(graph, backend, changed, shape, tokens, format, GdnHeadOrder::Grouped, {&capture, 1}, true, plan);
  };
  for (const auto &[member, bytes, element, what] :
       std::initializer_list<std::tuple<MetalBuffer GdnPrefillBuffers::*, uint64_t, uint64_t, const char *>>{
           {&GdnPrefillBuffers::packed,
            (uint64_t{tokens - 1} * shape.packedWidth + shape.convolutionDimension + valueWidth +
             2 * shape.valueHeads) * 2,
            2, "GDN packed"},
           {&GdnPrefillBuffers::convolutionWeights, uint64_t{shape.convolutionDimension} * kTaps * 2, 2,
            "GDN convolution weight"},
           {&GdnPrefillBuffers::convolutionIn, uint64_t{kCarried} * shape.convolutionDimension * 2, 2,
            "GDN convolution state"},
           {&GdnPrefillBuffers::convolutionOut, uint64_t{kCarried} * shape.convolutionDimension * 2, 2,
            "GDN next convolution state"},
           {&GdnPrefillBuffers::keyRows, 2 * keyRows, 2, "GDN key"},
           {&GdnPrefillBuffers::values, valueRows, 2, "GDN value"},
           {&GdnPrefillBuffers::decayWeights, uint64_t{shape.valueHeads} * 4, 4, "GDN decay weight"},
           {&GdnPrefillBuffers::timeBias, uint64_t{shape.valueHeads} * 2, 2, "GDN time bias"},
           {&GdnPrefillBuffers::decay, uint64_t{tokens} * shape.valueHeads * 4, 4, "GDN decay"},
           {&GdnPrefillBuffers::beta, uint64_t{tokens} * shape.valueHeads * 2, 2, "GDN beta"},
           {&GdnPrefillBuffers::recurrentIn, state, stateElement, "GDN recurrent state"},
           {&GdnPrefillBuffers::recurrentOut, state, stateElement, "GDN next recurrent state"},
           {&GdnPrefillBuffers::recurrentRows, valueRows, 2, "GDN recurrent row"},
           {&GdnPrefillBuffers::hidden, valueRows, 2, "GDN hidden"}})
    splash::test::requireExtent(backend, buffers.*member, bytes, element, what,
                                [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                  GdnPrefillBuffers changed = buffers;
                                  changed.*member = buffer;
                                  encode(graph, changed, capture);
                                });
  const uint64_t normElement = float32 ? 4 : 2;
  splash::test::requireExtent(backend, buffers.mixerNorm.buffer, kHeadDim * normElement, normElement,
                              "norm weight", [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                GdnPrefillBuffers changed = buffers;
                                changed.mixerNorm.buffer = buffer;
                                encode(graph, changed, capture);
                              });
  for (const auto &[member, bytes, element, what] :
       std::initializer_list<std::tuple<MetalBuffer GdnPrefillCapture::*, uint64_t, uint64_t, const char *>>{
           {&GdnPrefillCapture::convolution, carried, 2, "GDN captured convolution state"},
           {&GdnPrefillCapture::recurrent, codes, 2, "GDN captured recurrent codes"}})
    splash::test::requireExtent(backend, capture.*member, bytes, element, what,
                                [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                  GdnPrefillCapture changed = capture;
                                  changed.*member = buffer;
                                  encode(graph, buffers, changed);
                                });
}

void run(const std::string &metallib) {
  MetalBackend backend(metallib);
  // Apple9 has no accelerators, whose kernels compute nothing there.
  std::vector<GdnPrefillPlan> blocks{kAluBlocks};
  if (backend.capabilities().gpuClass() != splash::GpuClass::Apple9) blocks.push_back(kAcceleratorBlocks);
  std::vector<GdnPrefillPlan> plans{kTokenScan};
  plans.insert(plans.end(), blocks.begin(), blocks.end());
  for (const GdnShape &shape : splash::test::familyGdnShapes()) {
    // The reference cases and the fp32 state's extents run norms of each
    // type the shape's families store; the other cases draw F32 ones.
    const std::vector<bool> norms = splash::test::familyNorms(shape);
    for (const GdnPrefillPlan &plan : plans) {
      for (bool float32 : norms)
        bufferExtents(backend, shape, float32, GdnStateFormat::Float32, plan);
      bufferExtents(backend, shape, true, GdnStateFormat::BFloat16, plan);
      for (GdnStateFormat format : {GdnStateFormat::Float32, GdnStateFormat::BFloat16})
        runCapturedStatesCase(backend, shape, format, plan);
    }
    for (bool float32 : norms)
      for (uint32_t tokens : {1u, 37u, 1001u, 2048u})
        runCase(backend, shape, tokens, float32);
    runSplitCase(backend, shape, 2048, 1001);
    runSplitCase(backend, shape, 37, 17);
    for (uint32_t tokens : {1u, 37u, 1001u}) {
      runTiledCase(backend, shape, tokens);
      runBfloatStateCase(backend, shape, tokens, kTokenScan);
    }
    for (const GdnPrefillPlan &plan : blocks)
      for (uint32_t tokens : {64u, 1001u}) {
        runCase(backend, shape, tokens, true, plan);
        runBfloatStateCase(backend, shape, tokens, plan);
      }
    runBlockScans(backend, shape, blocks);
  }
  std::cout << "gdn_metal_test passed\n";
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: gdn_metal_test <metallib>\n";
      return 2;
    }
    try {
      run(argv[1]);
    } catch (const std::exception &error) {
      std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}
