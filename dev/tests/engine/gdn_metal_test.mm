// GDN prefill against a CPU reference, for every compiled head layout and ragged token counts.
#include "../../../runtime/metal/CommandGraph.hpp"
#include "../../../runtime/metal/MetalBackend.hpp"
#include "../../../runtime/ops/GDN.hpp"
#include "../../../runtime/ops/StateCodec.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/GDN.h"
#include "metal/abi/Gguf.h"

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
using splash::ops::gdnScratchRows;
using splash::ops::LinearInput;
using splash::ops::LinearScratch;
using splash::ops::NormWeights;
using splash::ops::StateCodec;
using splash::ops::StateCodecShape;

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kTaps = SPLASH_GDN_CONVOLUTION_TAPS, kCarried = kTaps - 1;
// Each scan at any length.
constexpr GdnPrefillPlan kTokenScan{}, kAcceleratorBlocks{1, true}, kAcceleratorHalves{1, true, true},
    kAluBlocks{1, false};
std::string planName(const GdnPrefillPlan &plan) {
  return plan == kTokenScan  ? ""
         : plan.halves       ? " accelerator halves"
         : plan.accelerators ? " accelerator blocks"
                             : " ALU blocks";
}
constexpr double kQueryScale = 0.08838834765;
// Of the first key head's convolution weights: its queries' and keys' squares sum to about the epsilon of their norm.
constexpr double kQuiet = 0x1p-12;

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
    // NaN compares false against every tolerance.
    require(std::isfinite(got), "GPU output is not finite");
    const double e = std::fabs(got - ref);
    if (e > error) {
      error = e;
      reference = ref;
    }
  }
};

uint64_t gateValues(const GdnShape &shape) { return gdn_gate_values(shape.keyHeads, shape.valueHeads); }
// What a prepared token's held key, or query, leaves of its length.
double lengthOf(const GdnPrefillBuffers &prepared, const GdnShape &shape, uint64_t token, uint32_t keyHead,
                bool query) {
  return data<float>(prepared.decay)[token * gateValues(shape) + shape.valueHeads + query * shape.keyHeads + keyHead];
}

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
          shared(backend, gdnScratchRows(tokens) * 2 * keyWidth * 2, "key rows"),
          shared(backend, gdnScratchRows(tokens) * valueWidth * 2, "values"),
          std::move(decayWeights),
          std::move(timeBias),
          shared(backend, uint64_t{tokens} * gateValues(shape) * 4, "decay"),
          shared(backend, uint64_t{tokens} * shape.valueHeads * 2, "beta"),
          std::move(recurrentIn),
          shared(backend, stateBytes, "state out"),
          shared(backend, uint64_t{tokens} * valueWidth * 2, "recurrent rows"),
          std::move(mixerNorm),
          shared(backend, uint64_t{tokens} * valueWidth * 2, "hidden")};
}

// Mixed: gentle decays, one head at the strongest. Steady: each head at one rate of its own. Extreme: kExtremes.
// Overwritten: heads that forget nothing and write over what they hold.
enum class Gates { Mixed, Steady, Extreme, Overwritten };
// Head h % kExtremes: a decay of one, near zero, the two by turns; a write gate of one, near zero, zero, the two by
// turns; ordinary ones. Kind 1's values end at 1e5: past 5.5e5 a block errs by more than kNothing (gdn_blocks.h).
constexpr uint32_t kExtremes = 8;
// Overwritten heads keep one key, a decay and a write gate of one; their values are this loud for kLoud tokens, as a
// model's loudest are, then zero for kSilent.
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

// The mixer norm is F32 or bf16.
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
  // 16512-column rows take the first values of 16640-column ones, so that the same bounds hold.
  const uint32_t drawn = packedWidth == 16512 ? 16640 : packedWidth;
  for (uint64_t token = 0; token < tokens; ++token)
    for (uint32_t column = 0; column < drawn; ++column) {
      const uint16_t value = toBf16(random.gauss());
      if (column < packedWidth) packed[token * packedWidth + column] = value;
    }
  auto *convWeights = data<uint16_t>(buffers.convolutionWeights);
  const uint32_t keyWidth = shape.keyHeads * kHeadDim;
  for (uint64_t i = 0; i < uint64_t{convDim} * kTaps; ++i) {
    const uint64_t channel = i / kTaps;
    const bool quiet = gates == Gates::Mixed && channel < 2 * keyWidth && channel % keyWidth < kHeadDim;
    convWeights[i] = toBf16((quiet ? kQuiet : 1.0) * 0.3 * random.gauss());
  }
  auto *convIn = data<uint16_t>(buffers.convolutionIn);
  for (uint64_t i = 0; i < uint64_t{kCarried} * convDim; ++i)
    convIn[i] = toBf16(random.gauss());
  auto *aScale = data<float>(buffers.decayWeights);
  auto *dtBias = data<uint16_t>(buffers.timeBias);
  for (uint32_t head = 0; head < valueHeads; ++head) {
    // One head at the reference's strongest a_scale, whose decay underflows at most tokens.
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
    // Positive sums: SiLU would take a loud row's negative ones below what a block resolves (gdn_blocks.h).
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
    std::fill(aScale, aScale + valueHeads, 0.0F);
    for (uint64_t channel = 0; channel < convDim; ++channel) {
      // A query channel takes its key's weights and inputs, the same at every token.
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

// A run's keys, a row of every key head a token, then its queries.
std::vector<uint16_t> keysOf(const GdnPrefillBuffers &buffers, const GdnShape &shape, uint32_t tokens,
                             GdnPrefillPlan plan) {
  const uint64_t width = uint64_t{shape.keyHeads} * kHeadDim;
  const auto *rows = data<uint16_t>(buffers.keyRows);
  if (!plan.inBlocks(tokens)) return {rows, rows + 2 * tokens * width};
  std::vector<uint16_t> result(2 * tokens * width);
  for (uint32_t token = 0; token < tokens; ++token)
    for (uint32_t head = 0; head < shape.keyHeads; ++head)
      for (uint32_t query = 0; query < 2; ++query) {
        const uint64_t to = query * tokens * width + token * width + head * kHeadDim;
        const uint64_t from = uint64_t{token / SPLASH_GDN_BLOCK_ROWS * shape.keyHeads + head} *
                                  (SPLASH_GDN_KEY_BLOCK_BYTES / 2) +
                              (query * SPLASH_GDN_BLOCK_ROWS + token % SPLASH_GDN_BLOCK_ROWS) * kHeadDim;
        std::copy_n(rows + from, kHeadDim, result.data() + to);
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
  const bool blocks = plan.inBlocks(tokens);
  require(graph.dispatches().size() == 3, label + "a run is not a prepare, a scan and the gate");
  for (const auto &[index, pass] : {std::pair{0, "prefill_gdn_prepare_blocks"}, {1, "prefill_gdn_scan_blocks"}}) {
    const std::string &name = graph.dispatches()[index].pipelineName;
    require(name.starts_with(pass) == blocks &&
                name.starts_with(std::string(pass) + "_alu") == (blocks && !plan.accelerators),
            label + "the prefill's dispatches are not its scan's");
  }
  require(graph.dispatches()[1].pipelineName.starts_with("prefill_gdn_scan_blocks_halves") ==
              (blocks && plan.halves),
          label + "the scan's simdgroups do not halve the state rows as planned");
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
  // A scan in blocks stores no values and gates; the token scan's prepare gives them.
  GdnPrefillBuffers prepared = buffers;
  if (plan != kTokenScan) {
    require(plan.inBlocks(tokens), label + "the rows scan by tokens");
    prepared = randomPrefill(backend, shape, tokens, float32);
    submitPrefill(backend, prepared, shape, tokens, label);
  }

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
  const std::vector<uint16_t> keyRows = keysOf(buffers, shape, tokens, plan);
  require(keyRows == keysOf(prepared, shape, tokens, kTokenScan), label + "the blocks' keys are not the token scan's");
  const uint16_t *keys = keyRows.data(), *queries = keys + uint64_t{tokens} * keyWidth;
  const auto *values = data<uint16_t>(prepared.values);
  Worst worstPrepare;
  double prepareUlps = 0.0;
  auto checkPrepare = [&](double got, double ref) {
    worstPrepare.add(got, ref);
    prepareUlps = std::max(prepareUlps, std::fabs(got - ref) / bf16Ulp(ref));
  };
  std::vector<double> row(kHeadDim);
  double lengthError = 0.0;
  uint64_t misrounded = 0;
  for (uint32_t token = 0; token < tokens; ++token) {
    for (uint32_t head = 0; head < keyHeads; ++head) {
      for (uint32_t which = 0; which < 2; ++which) {
        double squares = 0.0;
        for (uint32_t dim = 0; dim < kHeadDim; ++dim) {
          row[dim] = convolved(token, which * keyWidth + head * kHeadDim + dim);
          squares += row[dim] * row[dim];
        }
        const double scale = which == 0 ? kQueryScale : 1.0;
        const auto factor = [&](double sum) { return scale / std::sqrt(sum + SPLASH_GDN_QK_EPSILON); };
        const uint16_t *out = (which == 0 ? queries : keys) +
                              uint64_t{token} * keyWidth + head * kHeadDim;
        // The row is held times a power of two, which leaves its bits, and the factor's rest is its length.
        const double length = lengthOf(prepared, shape, token, head, which == 0);
        require(length >= 1.0 && length < 2.0, label + "a length is not in [1, 2)");
        const double power = std::exp2(std::round(std::log2(factor(squares) / length)));
        squares = 0.0;
        for (uint32_t dim = 0; dim < kHeadDim; ++dim) {
          const double got = fromBf16(out[dim]) / power;
          checkPrepare(got, row[dim]);
          misrounded += got != row[dim];
          squares += got * got;
        }
        lengthError = std::max(lengthError, std::fabs(length * power / factor(squares) - 1.0));
      }
    }
    for (uint32_t channel = 0; channel < valueWidth; ++channel)
      checkPrepare(fromBf16(values[uint64_t{token} * valueWidth + channel]),
                   convolved(token, 2 * keyWidth + channel));
  }
  require(prepareUlps <= 2.0, label + "prepare output is off by " +
                                  std::to_string(prepareUlps) + " bf16 ulps");
  // A convolution next to a boundary may fall on its other side; what the norm leaves is off by its fp32 factor alone.
  require(misrounded * 500 <= uint64_t{tokens} * 2 * keyWidth,
          label + std::to_string(misrounded) + " values of the keys and queries are not the convolutions'");
  require(lengthError <= 8.0 * 0x1p-24, label + "keys and queries are off by " + std::to_string(lengthError * 0x1p24) +
                                            " of 2^-24");

  const auto *decay = data<float>(prepared.decay);
  const auto *beta = data<uint16_t>(prepared.beta);
  Worst worstBeta, worstDecay;
  for (uint32_t token = 0; token < tokens; ++token) {
    const uint16_t *packedRow = packed + uint64_t{token} * packedWidth;
    for (uint32_t head = 0; head < valueHeads; ++head) {
      const uint64_t gate = uint64_t{token} * valueHeads + head;
      const double got = decay[token * gateValues(shape) + head];
      const double b = fromBf16(packedRow[bOffset + head]);
      const double refBeta = roundBf16(1.0 / (1.0 + std::exp(-b)));
      worstBeta.add(fromBf16(beta[gate]), refBeta);
      require(std::fabs(fromBf16(beta[gate]) - refBeta) <= bf16Ulp(refBeta),
              label + "beta differs from the reference");
      const double x = fromBf16(packedRow[aOffset + head]) + fromBf16(dtBias[head]);
      const double exponent = aScale[head] * (std::log1p(std::exp(-std::fabs(x))) + std::max(x, 0.0));
      const double exact = std::exp(exponent);
      worstDecay.add(got, exact);
      require(std::fabs(got - exact) <= 0x1p-20 * (1.0 + std::fabs(exponent)) * exact + 1e-30,
              label + "decay differs from the reference");
    }
  }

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

  // From the GPU's own q, k, v and gates; long chunks check a spread of heads.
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
      const double d = decay[token * gateValues(shape) + head], b = fromBf16(beta[gate]);
      const double keyLength = lengthOf(prepared, shape, token, keyHead, false),
                   queryLength = lengthOf(prepared, shape, token, keyHead, true);
      const uint16_t *k = keys + (uint64_t{token} * keyHeads + keyHead) * kHeadDim;
      const uint16_t *q = queries + (uint64_t{token} * keyHeads + keyHead) * kHeadDim;
      const uint64_t rowBase = (uint64_t{token} * valueHeads + head) * kHeadDim;
      for (uint32_t r = 0; r < kHeadDim; ++r) {
        double *s = &state[uint64_t{r} * kHeadDim];
        double memory = 0.0;
        for (uint32_t c = 0; c < kHeadDim; ++c) {
          s[c] *= d;
          memory += s[c] * fromBf16(k[c]) * keyLength;
        }
        const double delta = (fromBf16(values[rowBase + r]) - memory) * b;
        double output = 0.0;
        for (uint32_t c = 0; c < kHeadDim; ++c) {
          s[c] += fromBf16(k[c]) * keyLength * delta;
          output += s[c] * fromBf16(q[c]) * queryLength;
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

  // From the GPU's recurrent rows; all but rounding ties are the reference's own double rounding.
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

// Of each value head's state over its root mean square; the share of misrounded outputs; and the worst output's error
// beyond rounding, over the query's length times its state row's.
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

// Near-exact token scans: a block has about ten fp32 roundings, some two units of 2^-24 of a state. Elsewhere the token
// scan's own error is the bar. The outputs of a head that forgets all but one token are one number's products with bf16
// values, which can lie at boundaries dozens at a time.
constexpr double kNearState = 2.5 * 0x1p-24, kNearHead = 5.0 * 0x1p-24, kNearRows = 4e-4;
// Of a head that forgets steadily: GDNBlockSolution::decay_rest carries what its decays round off.
constexpr double kSteadyHead = 20.0 * 0x1p-24;
// Of a single output, which the share of misrounded ones does not bound; more where a block writes over loud values.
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

// Under this root mean square the gate's epsilon (kRmsEpsilon) takes a token's outputs for nothing.
constexpr double kNothing = 1e-6;

// The errors of scans whose buffers share the rows `prepared` holds. States below 1e-16 of their row's size and outputs
// below 1e-30 count as nothing; an output the gate drops is judged by its size alone.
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
    // Of the token's block and of the state it starts from.
    constexpr uint32_t kLengths = SPLASH_GDN_BLOCK_ROWS + 1;
    std::vector<std::array<double, kLengths>> lengths(kHeadDim);
    for (uint32_t row = 0; row < kHeadDim; ++row) {
      const double *s = &state[uint64_t{row} * kHeadDim];
      lengths[row].fill(std::inner_product(s, s + kHeadDim, s, 0.0));
    }
    double k[kHeadDim], q[kHeadDim];
    for (uint32_t token = 0; token < tokens; ++token) {
      const uint64_t gate = uint64_t{token} * valueHeads + head, key = (uint64_t{token} * keyHeads + keyHead) * kHeadDim;
      const double d = decay[token * gateValues(shape) + head], b = fromBf16(beta[gate]);
      const double keyLength = lengthOf(prepared, shape, token, keyHead, false),
                   queryLength = lengthOf(prepared, shape, token, keyHead, true);
      for (uint32_t c = 0; c < kHeadDim; ++c) {
        k[c] = fromBf16(keys[key + c]) * keyLength;
        q[c] = fromBf16(queries[key + c]) * queryLength;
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
      // Keys of length one write over a loud value whole: fp32 leaves some 2^-24 of it, which requireOutputs bounds.
      require(gates == Gates::Overwritten || !head.vanished[scan],
              label + std::to_string(head.vanished[scan]) + " tokens of head " +
                  std::to_string(&head - results.data()) + " of scan " + std::to_string(scan) +
                  " whose outputs the gate takes for nothing have an error it does not");
      if (head.worst[scan].error > errors[scan].worst.error) errors[scan].worst = head.worst[scan];
    }
    errors[scan].misrounded = double(misrounded) / (double(valueHeads) * kHeadDim * tokens);
  }
  return errors;
}

// Scans in blocks against the token scan: the same keys, queries and carry, states and outputs no further from fp64.
// The scratch holds NaN, so that an early read or a row past the last block shows.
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
    require(keysOf(inBlocks, shape, tokens, plans[index]) == keys, where + "its keys are not the tokens'");
    require(std::memcmp(inBlocks.convolutionOut.contents(), byToken.convolutionOut.contents(),
                        byToken.convolutionOut.sizeBytes()) == 0,
            where + "its convolution carry is not the tokens'");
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

// Every row count from the least in blocks (ExecutionPlans::gdnPrefill) to five blocks', then longer ones.
void runBlockScans(MetalBackend &backend, const GdnShape &shape, std::span<const GdnPrefillPlan> plans) {
  for (const Gates gates : {Gates::Mixed, Gates::Steady, Gates::Extreme, Gates::Overwritten}) {
    struct Most {
      double state = 0.0, head = 0.0, misrounded = 0.0, output = 0.0;
      uint32_t cases = 0;
    };
    std::vector<Most> most(plans.size());
    const auto compare = [&](uint32_t tokens) {
      const std::vector<ScanError> errors = compareScans(backend, shape, tokens, gates, plans);
      for (size_t index = 0; index < plans.size(); ++index) {
        Most &of = most[index];
        const ScanError &error = errors[index];
        of = {std::max(of.state, error.state()), std::max(of.head, error.heads[error.worstHead()]),
              std::max(of.misrounded, error.misrounded), std::max(of.output, error.worst.error), of.cases + 1};
      }
    };
    for (uint32_t tokens = 2 * SPLASH_GDN_BLOCK_ROWS; tokens <= 5 * SPLASH_GDN_BLOCK_ROWS; ++tokens) compare(tokens);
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

// From a state bf16 holds, a bf16 scan gives the fp32 scan's rows byte for byte and stores its state rounded to even.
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

// A lane's rows among the command's, and the rows after which it caches its state.
struct RaggedLane final {
  uint32_t rowBegin = 0;
  uint32_t tokens = 0;
  std::vector<uint32_t> captures;
};

struct RaggedRun final {
  GdnPrefillBuffers rows;
  std::vector<MetalBuffer> convolution;
  std::vector<MetalBuffer> recurrent;
  std::vector<std::vector<GdnPrefillCapture>> captures;
};

// Ragged lanes that cache states inside their rows and at their end: each is the state a prefill split there stores, and
// the command equals the split whose parts start from the states' codes decoded, as a restored request does. Cached in
// the running format it equals the plain split and, by tokens in fp32, the single pass. Blocks stay as near fp64 as the
// token scan.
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
  const auto rows = [&](const RaggedRun &target, uint32_t begin, uint32_t count, MetalBuffer convolutionIn,
                        MetalBuffer recurrentIn, MetalBuffer convolutionOut, MetalBuffer recurrentOut) {
    const auto view = [&](const MetalBuffer &buffer, uint64_t rowBytes) {
      return backend.view(buffer, begin * rowBytes, count * rowBytes);
    };
    const GdnPrefillBuffers &r = target.rows;
    // The scratch's whole blocks reach past the rows, into ones written later.
    const auto blocks = [&](const MetalBuffer &buffer, uint64_t rowBytes) {
      return backend.view(buffer, begin * rowBytes, gdnScratchRows(count) * rowBytes);
    };
    return GdnPrefillBuffers{view(r.packed, uint64_t{shape.packedWidth} * 2), r.convolutionWeights,
                             std::move(convolutionIn), std::move(convolutionOut), blocks(r.keyRows, 2 * keyBytes),
                             blocks(r.values, valueBytes), r.decayWeights, r.timeBias,
                             view(r.decay, gateValues(shape) * 4),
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
    std::vector<std::pair<MetalBuffer GdnPrefillBuffers::*, const char *>> members{
        {&GdnPrefillBuffers::recurrentRows, "recurrent rows"}, {&GdnPrefillBuffers::hidden, "hidden rows"}};
    // The runs in blocks leave no rows of these.
    if (plan == kTokenScan)
      members.insert(members.end(), {{&GdnPrefillBuffers::values, "values"},
                                     {&GdnPrefillBuffers::decay, "decay"},
                                     {&GdnPrefillBuffers::beta, "beta"}});
    for (const auto &[member, what] : members)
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
  // --cached-states exact captures the split's state as it is.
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

// The tiled order moves value head h's block to (h % heads per key) * key heads + h / heads per key, and nothing else.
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

// Int8 rows from a row inside a row tile on are the quantizer's of the bf16 rows.
void runGateCodes(MetalBackend &backend, const GdnShape &shape, bool float32, uint32_t tokens) {
  constexpr uint32_t kFirst = 5;
  const uint32_t width = shape.valueHeads * kHeadDim, rows = kFirst + tokens,
                 storage = splash::ops::prefillStorageRows(rows);
  const GdnPrefillBuffers buffers = randomPrefill(backend, shape, tokens, float32);
  data<uint16_t>(buffers.packed)[shape.convolutionDimension] = 0x7fc0;
  submitPrefill(backend, buffers, shape, tokens, "gate codes: ", GdnHeadOrder::Tiled);
  const MetalBuffer hidden = shared(backend, uint64_t{rows} * width * 2, "hidden rows");
  std::memcpy(data<uint16_t>(hidden) + uint64_t{kFirst} * width, buffers.hidden.contents(), uint64_t{tokens} * width * 2);
  for (const LinearInput layout : {LinearInput::Int8Tiles, LinearInput::Int8Tiles64}) {
    const auto scratch = [&] {
      return LinearScratch{.input = shared(backend, gguf_prefill_int8_table_bytes(width, storage), "codes"),
                           .sums = shared(backend, gguf_int8_tiles_sums_bytes(width, storage), "scales")};
    };
    const LinearScratch got = scratch(), want = scratch();
    CommandGraph graph;
    splash::ops::addGgufPrefillInt8Quantize(graph, hidden, want.input, want.sums, width, rows, storage, layout);
    splash::ops::addGgufPrefillInt8Quantize(graph, hidden, got.input, got.sums, width, kFirst, storage, layout);
    GDN::addPrefill(graph, backend, buffers, shape, tokens, GdnStateFormat::Float32, GdnHeadOrder::Tiled, {}, true,
                    kTokenScan, {got, layout, storage, kFirst});
    (void)backend.submitCommandAsync(graph.dispatches()).wait();
    const std::string label = "vh" + std::to_string(shape.valueHeads) + " tokens=" + std::to_string(tokens) + " scale=" +
                              std::to_string(uint32_t(layout)) + " gate ";
    requireSameBytes(got.input, want.input, 0, want.input.sizeBytes(), label + "codes differ from the quantizer's");
    requireSameBytes(got.sums, want.sums, 0, want.sums.sizeBytes(), label + "scales differ from the quantizer's");
  }
}

// Each buffer a prefill that captures a state inside its rows reaches is refused one element short.
void bufferExtents(MetalBackend &backend, const GdnShape &shape, bool float32,
                   GdnStateFormat format, GdnPrefillPlan plan) {
  const uint32_t tokens = plan == kTokenScan ? 37 : 117, captured = plan == kTokenScan ? 17 : 57;
  const GdnPrefillBuffers buffers = randomPrefill(backend, shape, tokens, float32);
  const uint64_t valueWidth = uint64_t{shape.valueHeads} * kHeadDim;
  const uint64_t keyRows = gdnScratchRows(tokens) * shape.keyHeads * kHeadDim * 2;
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
           {&GdnPrefillBuffers::values, gdnScratchRows(tokens) * valueWidth * 2, 2, "GDN value"},
           {&GdnPrefillBuffers::decayWeights, uint64_t{shape.valueHeads} * 4, 4, "GDN decay weight"},
           {&GdnPrefillBuffers::timeBias, uint64_t{shape.valueHeads} * 2, 2, "GDN time bias"},
           {&GdnPrefillBuffers::decay, tokens * gateValues(shape) * 4, 4, "GDN decay"},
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
  // Apple9's kernels for accelerators compute nothing.
  std::vector<GdnPrefillPlan> blocks{kAluBlocks};
  if (backend.capabilities().gpuClass() != splash::GpuClass::Apple9)
    blocks.insert(blocks.end(), {kAcceleratorBlocks, kAcceleratorHalves});
  std::vector<GdnPrefillPlan> plans{kTokenScan};
  plans.insert(plans.end(), blocks.begin(), blocks.end());
  for (const GdnShape &shape : splash::test::familyGdnShapes()) {
    // Each norm type the shape's families store; the other cases draw F32 ones.
    const std::vector<bool> norms = splash::test::familyNorms(shape);
    for (const GdnPrefillPlan &plan : plans) {
      for (bool float32 : norms)
        bufferExtents(backend, shape, float32, GdnStateFormat::Float32, plan);
      bufferExtents(backend, shape, true, GdnStateFormat::BFloat16, plan);
      for (GdnStateFormat format : {GdnStateFormat::Float32, GdnStateFormat::BFloat16})
        runCapturedStatesCase(backend, shape, format, plan);
    }
    for (bool float32 : norms) {
      for (uint32_t tokens : {1u, 37u, 1001u, 2048u})
        runCase(backend, shape, tokens, float32);
      runGateCodes(backend, shape, float32, 1001);
    }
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
