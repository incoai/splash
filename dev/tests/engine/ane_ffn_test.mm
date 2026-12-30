// The prefill FFN's Neural Engine split (ops/AneFfn.cpp) against CPU references and the GPU alone.
#include "AneProgramFixture.hpp"
#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "GgufFormatReference.hpp"
#include "LinearNumerics.hpp"
#include "NormReference.hpp"
#include "TestBuffers.hpp"
#include "TestFiles.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "cpu/MatrixFfnInstrumentation.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/AneFfn.h"
#include "metal/abi/QuantFormat.h"
#include "ops/AneFfn.hpp"
#include "ops/AneFfnMeasurement.hpp"
#include "ops/AneLayerStepsInstrumentation.hpp"
#include "ops/AneLayers.hpp"
#include "ops/Linear.hpp"

#include <mach/mach.h>


#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <thread>
#include <tuple>
#include <vector>

// What the program checks send the private AppleNeuralEngine client beside ane::Program.
@protocol AneTestModel
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
@end
@protocol AneTestClient
+ (id)sharedConnection;
- (void)purgeCompiledModel:(id)model;
@end

using namespace splash;
using namespace splash::ops;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::bf16ToFloat;
using splash::test::floatToBf16;

namespace {

// A hidden size of two segments of the ANE programs (3328 channels each) in whole groups of ane_ffn_rotate (1024),
// and an intermediate size whose ANE share, kAneUnits of its 16 channel units, spans two segments of down's inputs
// (3584 each).
constexpr uint32_t kHidden = 5120, kSegment = 3328, kIntermediate = 8192, kLayers = 3, kAneUnits = 8;
// Muse Glimmer's: 13 simdgroups of ane_ffn_rotate, and a last segment of 1536 channels.
constexpr uint32_t kMuseHidden = 6656;
// The most the RMS difference from the GPU alone may be, relative to the GPU's: int8 leaves about 1%.
constexpr double kMaximumError = 0.05;
// The most one chunk's rows may lie from the same rows of another: about a bf16 rounding of every output.
constexpr double kChunkRounding = 0x1p-8;
// What a kernel must leave as it was.
constexpr uint8_t kUntouched = 0x5A;
constexpr uint16_t kHalfInfinity = 0x7c00, kHalfNaN = 0x7e00;
constexpr uint16_t kUntouchedHalf = 0x5A5A;

std::mt19937 rng(20261003);
int failures = 0;
int sectionFailures = 0;

void fail(const std::string &what) {
  constexpr int kShown = 8;
  if (sectionFailures++ < kShown) std::cout << "  FAIL " << what << '\n';
  ++failures;
}
void section(const std::string &what) {
  std::cout << what << (sectionFailures ? " FAIL (" + std::to_string(sectionFailures) + " failures)" : " ok") << '\n';
  sectionFailures = 0;
}

MetalBuffer filled(MetalBackend &backend, uint64_t bytes, uint8_t value) {
  MetalBuffer buffer = test::sharedBuffer(backend, bytes);
  std::memset(buffer.contents(), value, bytes);
  return buffer;
}
template <class T>
MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = test::sharedBuffer(backend, values.size() * sizeof(T));
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}
template <class T>
const T *contents(const MetalBuffer &buffer) {
  return static_cast<const T *>(buffer.contents());
}
void run(MetalBackend &backend, const CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
}

float toHalf(float value) { return float(_Float16(value)); }
float fromHalf(uint16_t bits) { return float(std::bit_cast<_Float16>(bits)); }
int8_t toInt8(float value) {
  return int8_t(std::clamp(std::rint(value), -ANE_FFN_INT8_PEAK, ANE_FFN_INT8_PEAK));
}
bool near(int8_t got, int8_t expected) { return std::abs(int(got) - int(expected)) <= 1; }
bool near(float got, float expected) { return std::fabs(got - expected) <= 0x1p-9f * std::fabs(expected); }
// Values within 1 of the reference's pass near(), as arithmetic in another order may round a value at the edge the
// other way. That is rare; a rounding of another kind, as towards zero, moves about half of them.
void requireRounded(const std::string &label, uint64_t others, uint64_t count) {
  if (others * 100 > count)
    fail(label + ": " + std::to_string(others) + " of " + std::to_string(count) + " values differ from the reference");
}

// v -> sign (H v) / sqrt(n) on each block of n values, as the kernels' fp32 butterflies order it.
void rotate(std::span<float> values, uint32_t n, const std::vector<float> &sign) {
  const float norm = 1.0f / std::sqrt(float(n));
  for (size_t begin = 0; begin < values.size(); begin += n) {
    float *v = values.data() + begin;
    for (uint32_t i = 0; i < n; ++i) v[i] *= sign[i] * norm;
    for (uint32_t span = 1; span < n; span <<= 1)
      for (uint32_t i = 0; i < n; ++i)
        if (!(i & span)) {
          const float a = v[i], b = v[i + span];
          v[i] = a + b;
          v[i + span] = a - b;
        }
  }
}
float peak(std::span<const float> values) {
  float result = 0.0f;
  for (const float value : values) result = std::max(result, std::fabs(value));
  return result;
}

// ---------------------------------------------------------------- inputs
// Rows of `hidden` normal values, one in 997 forty times larger, and a row of zeros, which takes the least scale and
// codes of 0, as the ANE's int8 input segments (kSegment channels each, the last the rest), each channel's rows at a
// stride past them: 5,120 values on ane_ffn_rotate's 8 simdgroups, as every size of whole 1,024s, and Muse
// Glimmer's 6,656 on 13 (AneFfn::rotateThreads).
// Where the CPU's panels hold a row's value: [row / 32][input / 4][row % 32][input % 4].
uint64_t panelOffset(uint32_t row, uint32_t input, uint32_t width) {
  return uint64_t{row / 32} * 32 * width + uint64_t{input / 4} * 128 + row % 32 * 4 + input % 4;
}
// Normal values with a few outliers, and a row of zeros, which takes the least scale and codes of 0.
void inputs(MetalBackend &backend, const MetalBuffer &signs, const std::vector<float> &sign, uint32_t hidden) {
  constexpr uint32_t kRows = 64, kStride = 96, kZeroRow = 7;
  std::normal_distribution<float> normal;
  std::vector<uint16_t> x(uint64_t{kRows} * hidden);
  for (uint64_t i = 0; i < x.size(); ++i)
    x[i] = i / hidden == kZeroRow ? 0 : floatToBf16(normal(rng) * (i % 997 ? 1.0f : 40.0f));
  const MetalBuffer rotated = test::sharedBuffer(backend, x.size());
  const MetalBuffer scales = filled(backend, kRows * sizeof(uint16_t), kUntouched);
  CommandGraph graph;
  graph.add("ane_ffn_rotate", {upload(backend, x), signs, rotated, scales}, AneFfnRotateParams{hidden},
            {kRows, 1, 1}, {AneFfn::rotateThreads(hidden), 1, 1});
  // The CPU's panels, of 41 of the rows: the others of the second panel stay untouched.
  constexpr uint32_t kPanelRows = 41;
  const MetalBuffer panels = filled(backend, uint64_t{kRows} * hidden, kUntouched);
  graph.add("ane_ffn_pack_panels", {rotated, panels}, AneFfnPanelParams{hidden, kPanelRows},
            {(kPanelRows + ANE_FFN_PANEL_GROUP_ROWS - 1) / ANE_FFN_PANEL_GROUP_ROWS, hidden / 128, 1},
            {ANE_FFN_PANEL_GROUP_ROWS * 32, 1, 1});
  std::vector<MetalBuffer> packed;
  for (uint32_t channel = 0; channel < hidden; channel += kSegment) {
    const uint32_t width = std::min(kSegment, hidden - channel);
    packed.push_back(filled(backend, uint64_t{width} * kStride, kUntouched));
    graph.add("ane_ffn_pack", {rotated, packed.back()}, AneFfnPackParams{hidden, channel, kStride},
              {kRows / ANE_FFN_TILE, width / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
  }
  run(backend, graph);

  uint64_t others = 0;
  for (uint32_t row = 0; row < kRows; ++row) {
    std::vector<float> v(hidden);
    for (uint32_t channel = 0; channel < hidden; ++channel)
      v[channel] = bf16ToFloat(x[uint64_t{row} * hidden + channel]);
    rotate(v, ANE_FFN_INPUT_BLOCK, sign);
    const float scale = std::max(peak(v), ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK, inverse = 1.0f / scale;
    if (!near(fromHalf(contents<uint16_t>(scales)[row]), toHalf(scale * ANE_FFN_INT8_UNIT)))
      fail("row " + std::to_string(row) + ": scale " + std::to_string(fromHalf(contents<uint16_t>(scales)[row])) +
           ", not " + std::to_string(toHalf(scale * ANE_FFN_INT8_UNIT)));
    for (uint32_t channel = 0; channel < hidden; ++channel) {
      const int8_t got = contents<int8_t>(packed[channel / kSegment])[uint64_t{channel % kSegment} * kStride + row];
      const int8_t expected = toInt8(toHalf(v[channel] * inverse));
      others += got != expected;
      if (!near(got, expected))
        fail("row " + std::to_string(row) + " channel " + std::to_string(channel) + ": " + std::to_string(got) +
             ", not " + std::to_string(expected));
      const uint8_t panel = contents<uint8_t>(panels)[panelOffset(row, channel, hidden)];
      if (panel != (row < kPanelRows ? uint8_t(got) : kUntouched))
        fail("row " + std::to_string(row) + " channel " + std::to_string(channel) + ": the CPU's panel holds " +
             std::to_string(int8_t(panel)));
    }
  }
  requireRounded("inputs", others, uint64_t{kRows} * hidden);
  for (uint32_t segment = 0; segment < packed.size(); ++segment)
    for (uint32_t channel = 0; channel < std::min(kSegment, hidden - segment * kSegment); ++channel)
      for (uint32_t byte = kRows; byte < kStride; ++byte)
        if (contents<uint8_t>(packed[segment])[uint64_t{channel} * kStride + byte] != kUntouched)
          fail("channel " + std::to_string(channel) + ": packed past the rows");
  if (!(fromHalf(contents<uint16_t>(scales)[kZeroRow]) >= 0x1p-14f))
    fail("a row of zeros took a scale that is not a normal half");
  section("inputs: 64 rows of " + std::to_string(hidden) + " bf16 values, one of zeros, on " +
          std::to_string(AneFfn::rotateThreads(hidden) / 32) + " simdgroups, as " + std::to_string(packed.size()) +
          " int8 segments and the rows' scales, and 41 of them as the CPU's panels");
}

// ---------------------------------------------------------------- the step between two products of constant weights
// Gate's and up's products of `units` rotation blocks of channels by `rows` rows, each channel's a stride apart and each
// with its own scale, through ane_ffn_turn and ane_ffn_turned_int8 as down's int8 input in segments of `width` channels,
// against doubles. One value in 997 is forty times larger; a row of zeros takes the least scale; and a row each holds a
// NaN and an infinity of gate's, one of up's, and finite values whose product no half holds: their scales alone are
// infinite.
void turn(MetalBackend &backend, const MetalBuffer &signs, const std::vector<float> &sign, uint32_t units, uint32_t rows,
          uint32_t width) {
  constexpr uint32_t block = ANE_FFN_INTERMEDIATE_BLOCK, kZeroRow = 7, kNaNRow = 21, kInfinityRow = 34, kUpRow = 47, kLargeRow = 58;
  const uint32_t channels = units * block, stride = rows + 64, outStride = rows + 32;
  const std::string label = "turn of " + std::to_string(units) + " blocks by " + std::to_string(rows) + " rows";
  std::normal_distribution<float> normal;
  std::uniform_real_distribution<float> near1(0.5f, 2.0f);
  const auto half = [](float value) { return std::bit_cast<uint16_t>(_Float16(value)); };
  // Gate's rows and up's after them, as the program's one output.
  std::vector<uint16_t> products(uint64_t{2} * channels * stride, half(-3.0f));
  std::vector<uint16_t> gateScale(channels), upScale(channels), tokenScale(rows);
  for (uint16_t &value : gateScale) value = half(near1(rng) * 0.02f);
  for (uint16_t &value : upScale) value = half(near1(rng) * 0.03f);
  for (uint16_t &value : tokenScale) value = half(near1(rng) * 2.0f);
  for (uint32_t channel = 0; channel < 2 * channels; ++channel)
    for (uint32_t row = 0; row < rows; ++row)
      products[uint64_t{channel} * stride + row] =
          row == kZeroRow ? 0 : half(normal(rng) * 30.0f * ((uint64_t{channel} * rows + row) % 997 ? 1.0f : 40.0f));
  const uint32_t odd = channels - 3;
  products[uint64_t{odd} * stride + kNaNRow] = kHalfNaN;
  products[uint64_t{odd} * stride + kInfinityRow] = kHalfInfinity;
  products[uint64_t{channels + odd} * stride + kUpRow] = kHalfInfinity;
  for (const uint32_t at : {odd, channels + odd}) products[uint64_t{at} * stride + kLargeRow] = half(60000.0f);
  const MetalBuffer values = upload(backend, products), peaks = filled(backend, uint64_t{units} * rows * sizeof(float), kUntouched);
  const MetalBuffer scales = filled(backend, (rows + 4) * sizeof(uint16_t), kUntouched);
  CommandGraph graph;
  graph.add("ane_ffn_turn",
            {values, backend.view(values, uint64_t{channels} * stride * sizeof(uint16_t), uint64_t{channels} * stride * sizeof(uint16_t)),
             upload(backend, gateScale), upload(backend, upScale), upload(backend, tokenScale), signs, peaks},
            AneFfnTurnParams{stride, rows}, {rows / ANE_FFN_TURN_ROWS, units, 1}, {ANE_FFN_TURN_THREADS, 1, 1});
  std::vector<MetalBuffer> packed;
  for (uint32_t channel = 0; channel < channels; channel += width) {
    const uint32_t count = std::min(width, channels - channel);
    packed.push_back(filled(backend, uint64_t{count} * outStride, kUntouched));
    graph.add("ane_ffn_turned_int8", {values, packed.back(), scales, peaks},
              AneFfnTurnedParams{channel, stride, outStride, units, rows},
              {rows / ANE_FFN_TURNED_ROWS, count / ANE_FFN_TURNED_CHANNELS, 1}, {ANE_FFN_TURNED_ROWS / 4, 16, 1});
  }
  run(backend, graph);

  uint64_t others = 0, compared = 0;
  std::vector<double> v(channels);
  for (uint32_t row = 0; row < rows; ++row) {
    const float scale = fromHalf(contents<uint16_t>(scales)[row]);
    if (row == kNaNRow || row == kInfinityRow || row == kUpRow || row == kLargeRow) {
      if (!std::isinf(scale)) fail(label + ": row " + std::to_string(row) + ", not finite, took a scale of " + std::to_string(scale));
      continue;
    }
    double most = ANE_FFN_INTERMEDIATE_FLOOR;
    for (uint32_t channel = 0; channel < channels; ++channel) {
      const double g = fromHalf(products[uint64_t{channel} * stride + row]), u = fromHalf(products[uint64_t{channels + channel} * stride + row]);
      const double x = g * fromHalf(gateScale[channel]) * fromHalf(tokenScale[row]);
      const double activated = x / (1.0 + std::exp(-x));
      v[channel] = activated * u * fromHalf(upScale[channel]);
    }
    for (uint32_t begin = 0; begin < channels; begin += block) {
      for (uint32_t i = 0; i < block; ++i) v[begin + i] *= sign[i] / std::sqrt(double(block));
      for (uint32_t span = 1; span < block; span <<= 1)
        for (uint32_t i = 0; i < block; ++i)
          if (!(i & span)) {
            const double a = v[begin + i], b = v[begin + i + span];
            v[begin + i] = a + b;
            v[begin + i + span] = a - b;
          }
      for (uint32_t i = 0; i < block; ++i) most = std::max(most, std::fabs(v[begin + i]));
    }
    const float expected = toHalf(float(most / ANE_FFN_INT8_PEAK * ANE_FFN_INT8_UNIT));
    if (!near(scale, expected)) fail(label + ": row " + std::to_string(row) + " scale " + std::to_string(scale) + ", not " + std::to_string(expected));
    for (uint32_t channel = 0; channel < channels; ++channel) {
      const int8_t got = contents<int8_t>(packed[channel / width])[uint64_t{channel % width} * outStride + row];
      const int8_t code = toInt8(float(v[channel] / most * ANE_FFN_INT8_PEAK));
      ++compared;
      others += got != code;
      if (!near(got, code))
        fail(label + ": row " + std::to_string(row) + " channel " + std::to_string(channel) + ": " + std::to_string(got) + ", not " + std::to_string(code));
    }
  }
  requireRounded(label, others, compared);
  for (uint32_t segment = 0; segment < packed.size(); ++segment)
    for (uint64_t at = 0; at < packed[segment].sizeBytes(); ++at)
      if (at % outStride >= rows && contents<uint8_t>(packed[segment])[at] != kUntouched) {
        fail(label + ": packed past the rows");
        break;
      }
  for (uint32_t row = rows; row < rows + 4; ++row)
    if (contents<uint16_t>(scales)[row] != uint16_t(kUntouched * 0x0101)) fail(label + ": a scale past the rows");
  for (uint32_t channel = 0; channel < 2 * channels; ++channel)
    for (uint32_t row = channel < channels ? rows : 0; row < stride; ++row)
      if (contents<uint16_t>(values)[uint64_t{channel} * stride + row] != products[uint64_t{channel} * stride + row]) {
        fail(label + ": wrote past gate's rows, at channel " + std::to_string(channel));
        break;
      }
  section(label + ", in " + std::to_string(packed.size()) + " int8 segments, " + std::to_string(others) + " of " +
          std::to_string(compared) + " codes one off, four rows not finite");
}

constexpr uint32_t kWeightRows = 1536, kWeightInputs = 2048;
struct Source {
  std::string name;
  std::array<MetalBuffer, 3> planes;
  uint32_t groups = 0, format = 0;
  std::vector<float> values;
};

// A row of zero weights takes the least scale and codes of 0.
constexpr uint32_t kZeroWeightRow = 700;

Source ggufSource(MetalBackend &backend, gguf_reference::Fmt format) {
  using namespace gguf_reference;
  std::vector<uint8_t> native = makeNative(format, kWeightRows, kWeightInputs, rng);
  const uint32_t nativeRow = rowBytes(format, kWeightInputs);
  std::fill_n(native.begin() + uint64_t{kZeroWeightRow} * nativeRow, nativeRow, uint8_t{0});
  const Packed packed = repack(format, native, kWeightRows, kWeightInputs, nullptr);
  const MetalBuffer meta = upload(backend, packed.meta);
  // A format without plane1 binds meta in its place (QuantizedSegment::plane1Slot).
  const MetalBuffer plane1 = kQuantFormats[format].plane1_bytes ? upload(backend, packed.w1) : meta;
  Source source{fmtName(format), {upload(backend, packed.w0), plane1, meta}, kWeightInputs / 32, uint32_t(format), {}};
  source.values.resize(uint64_t{kWeightRows} * kWeightInputs);
  for (uint32_t row = 0; row < kWeightRows; ++row)
    rowValues(format, native.data() + uint64_t{row} * rowBytes(format, kWeightInputs), kWeightInputs,
              source.values.data() + uint64_t{row} * kWeightInputs);
  return source;
}

// The ANE's channels lie in descending units of 512, the last first.
uint32_t descending(uint32_t index, uint32_t span) {
  constexpr uint32_t block = ANE_FFN_INTERMEDIATE_BLOCK;
  return span - (index / block + 1) * block + index % block;
}
void weights(MetalBackend &backend, const MetalBuffer &signs, const std::vector<float> &sign, const Source &source,
             uint32_t block, uint32_t row, uint32_t scaled, uint32_t input) {
  const uint32_t rows = kWeightRows - row, width = kWeightInputs - input, stride = width + 64, scaleStride = 3;
  const std::string variant = block == ANE_FFN_INPUT_BLOCK ? "_inputs" : "_intermediate";
  const MetalBuffer rowScales = test::sharedBuffer(backend, rows * sizeof(uint16_t));
  const MetalBuffer output = filled(backend, uint64_t{rows} * stride, kUntouched);
  const MetalBuffer scales = filled(backend, uint64_t{rows} * scaleStride * sizeof(uint16_t), kUntouched);
  const auto &[a, b, c] = source.planes;
  CommandGraph graph;
  graph.add("ane_ffn_row_scale_gguf" + variant, {a, b, c, rowScales, signs},
            AneFfnWeightParams{source.groups, row, scaled, kWeightInputs - scaled, 0, 0, rows},
            {rows / ANE_FFN_SCALE_ROWS, 1, 1}, {ANE_FFN_SCALE_THREADS, 1, 1});
  graph.specialize({{ANE_FFN_CONSTANT_FORMAT, source.format}});
  graph.add("ane_ffn_weights_gguf" + variant, {a, b, c, rowScales, output, scales, signs},
            AneFfnWeightParams{source.groups, row, input, width, stride, scaleStride, rows},
            {rows / ANE_FFN_WEIGHT_ROWS, width / block, 1}, {ANE_FFN_WEIGHT_THREADS(block), 1, 1});
  graph.specialize({{ANE_FFN_CONSTANT_FORMAT, source.format}});
  // The CPU's panels of the same rows, then a byte past them.
  const MetalBuffer panels = filled(backend, uint64_t{rows} * width + 64, kUntouched);
  const MetalBuffer panelScales = filled(backend, rows * sizeof(uint16_t), kUntouched);
  graph.add("ane_ffn_weights_gguf" + variant, {a, b, c, rowScales, panels, panelScales, signs},
            AneFfnWeightParams{source.groups, row, input, width, 0, 1, rows},
            {rows / ANE_FFN_WEIGHT_ROWS, width / block, 1}, {ANE_FFN_WEIGHT_THREADS(block), 1, 1});
  graph.specialize({{ANE_FFN_CONSTANT_FORMAT, source.format}});
  run(backend, graph);

  const std::string label = source.name + variant;
  const bool rowsDescend = block == ANE_FFN_INPUT_BLOCK;
  uint64_t others = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    const auto first = source.values.begin() + uint64_t{row + (rowsDescend ? descending(r, rows) : r)} * kWeightInputs;
    std::vector<float> v(first + scaled, first + kWeightInputs);
    rotate(v, block, sign);
    const uint16_t bits = contents<uint16_t>(rowScales)[r];
    const float rowScale = fromHalf(bits);
    const float expected = toHalf(std::max(peak(v), ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK * ANE_FFN_INT8_UNIT);
    if (peak(v) == 0.0f && (!(rowScale >= 0x1p-14f) ||
                            std::ranges::any_of(std::span(contents<int8_t>(output) + uint64_t{r} * stride, width),
                                                [](int8_t value) { return value != 0; })))
      fail(label + " row " + std::to_string(r) + ": a row of zeros took a scale that is not a normal half or codes "
                   "other than 0");
    if (!near(rowScale, expected))
      fail(label + " row " + std::to_string(r) + ": scale " + std::to_string(rowScale) + ", not " +
           std::to_string(expected));
    const uint16_t *copy = contents<uint16_t>(scales) + uint64_t{r} * scaleStride;
    if (copy[0] != bits || copy[1] != kUntouchedHalf || copy[2] != kUntouchedHalf)
      fail(label + " row " + std::to_string(r) + ": scale copy");
    const float inverse = ANE_FFN_INT8_UNIT / rowScale;
    const int8_t *values = contents<int8_t>(output) + uint64_t{r} * stride;
    for (uint32_t i = 0; i < width; ++i) {
      const int8_t value = toInt8(v[input - scaled + (rowsDescend ? i : descending(i, width))] * inverse);
      others += values[i] != value;
      if (!near(values[i], value))
        fail(label + " row " + std::to_string(r) + " input " + std::to_string(input + i) + ": " +
             std::to_string(values[i]) + ", not " + std::to_string(value));
    }
    for (uint32_t byte = width; byte < stride; ++byte)
      if (uint8_t(values[byte]) != kUntouched) fail(label + " row " + std::to_string(r) + ": written past its values");
    for (uint32_t i = 0; i < width; ++i)
      if (contents<int8_t>(panels)[panelOffset(r, i, width)] != values[i])
        fail(label + " row " + std::to_string(r) + " input " + std::to_string(input + i) + ": the CPU's panel differs");
    if (contents<uint16_t>(panelScales)[r] != bits) fail(label + " row " + std::to_string(r) + ": the CPU's scale copy");
  }
  requireRounded(label, others, uint64_t{rows} * width);
  for (uint32_t byte = 0; byte < 64; ++byte)
    if (contents<uint8_t>(panels)[uint64_t{rows} * width + byte] != kUntouched) fail(label + ": written past the panels");
}

void weights(MetalBackend &backend, const MetalBuffer &signs, const std::vector<float> &sign) {
  for (int format = 0; format < gguf_reference::FMT_COUNT; ++format) {
    const Source source = ggufSource(backend, gguf_reference::Fmt(format));
    weights(backend, signs, sign, source, ANE_FFN_INPUT_BLOCK, 512, 0, 640);
    weights(backend, signs, sign, source, ANE_FFN_INTERMEDIATE_BLOCK, 0, 512, 1024);
  }
  section("weights: " + std::to_string(gguf_reference::FMT_COUNT) +
          " image formats as int8 rows and scales, rotated in blocks of 128 and 512, the ANE's channels in descending "
          "units; a row of zeros as codes of 0; the same values as the CPU's panels");
}

// ---------------------------------------------------------------- constants, and rows turned over 4,096 values
// Rows of a projection as constants of a program (ane_ffn_constant_rows_gguf), rotated in blocks of 128, 512 and 4,096
// over all or a part of their inputs, a part of them written, against the same values rotated here; and rows of 4,096
// and 8,192 values turned in blocks of 4,096 (ane_ffn_rotate_wide), whose products with such weights are the products
// of what was not turned.
void constantRows(MetalBackend &backend) {
  constexpr uint32_t kBlock = ANE_FFN_WIDE_BLOCK, kRows = 128, kZeroRow = 11;
  static_assert(kRows % QUANT_TILE_ROWS == 0, "an image's planes hold whole tiles of rows");
  std::vector<float> sign(kBlock);
  for (float &value : sign) value = rng() & 1 ? -1.0f : 1.0f;
  const MetalBuffer signs = upload(backend, sign);
  using namespace gguf_reference;
  uint32_t formats = 0;
  for (int format = 0; format < FMT_COUNT; ++format) {
    constexpr uint32_t inputs = 2 * kBlock;
    std::vector<uint8_t> native = makeNative(Fmt(format), kRows, inputs, rng);
    const uint32_t nativeRow = rowBytes(Fmt(format), inputs);
    std::fill_n(native.begin() + uint64_t{kZeroRow} * nativeRow, nativeRow, uint8_t{0});
    const Packed packed = repack(Fmt(format), native, kRows, inputs, nullptr);
    const MetalBuffer meta = upload(backend, packed.meta), plane0 = upload(backend, packed.w0),
                      plane1 = kQuantFormats[format].plane1_bytes ? upload(backend, packed.w1) : meta;
    ++formats;
    struct Case final {
      uint32_t block, row, input, width, begin, count;
    };
    for (const Case &one : {Case{128, 0, 0, 1024, 0, 1024}, Case{512, 32, 1536, 1536, 512, 512}, Case{4096, 0, 0, 8192, 0, 8192},
                            Case{4096, 32, 4096, 4096, 1024, 2048}}) {
      const uint32_t rows = kRows - one.row, stride = one.count + 48;
      const std::string label = "constant rows of " + std::string(fmtName(Fmt(format))) + " in blocks of " + std::to_string(one.block);
      const MetalBuffer output = filled(backend, uint64_t{rows} * stride, kUntouched), scales = filled(backend, (rows + 1) * sizeof(uint16_t), kUntouched);
      CommandGraph graph;
      graph.add("ane_ffn_constant_rows_gguf", {plane0, plane1, meta, signs, output, scales},
                AneFfnConstantParams{inputs / 32, one.row, one.input, one.width, one.begin, one.count, stride, one.block},
                {rows, 1, 1}, {ANE_FFN_CONSTANT_THREADS, 1, 1});
      graph.specialize({{ANE_FFN_CONSTANT_FORMAT, uint32_t(format)}});
      run(backend, graph);
      uint64_t others = 0;
      std::vector<float> values(inputs);
      for (uint32_t r = 0; r < rows; ++r) {
        rowValues(Fmt(format), native.data() + uint64_t{one.row + r} * nativeRow, inputs, values.data());
        std::vector<float> v(values.begin() + one.input, values.begin() + one.input + one.width);
        rotate(v, one.block, sign);
        const float scale = fromHalf(contents<uint16_t>(scales)[r]);
        const float expected = toHalf(std::max(peak(v), ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK * ANE_FFN_INT8_UNIT);
        if (!near(scale, expected)) fail(label + ": row " + std::to_string(r) + " scale " + std::to_string(scale) + ", not " + std::to_string(expected));
        for (uint32_t i = 0; i < stride; ++i) {
          const int8_t got = contents<int8_t>(output)[uint64_t{r} * stride + i];
          if (i >= one.count) {
            if (uint8_t(got) != kUntouched) fail(label + ": written past a row's values");
            continue;
          }
          const int8_t code = toInt8(v[one.begin + i] * (ANE_FFN_INT8_UNIT / scale));
          others += got != code;
          if (!near(got, code)) fail(label + ": row " + std::to_string(r) + " input " + std::to_string(i) + ": " + std::to_string(got) + ", not " + std::to_string(code));
        }
      }
      requireRounded(label, others, uint64_t{rows} * one.count);
      if (contents<uint16_t>(scales)[rows] != uint16_t(kUntouched * 0x0101)) fail(label + ": a scale past the rows");
    }
  }
  for (const uint32_t width : {kBlock, 2 * kBlock}) {
    constexpr uint32_t rows = 40, kInfinityRow = 17, kNaNRow = 23;
    std::normal_distribution<float> normal;
    std::vector<uint16_t> x(uint64_t{rows} * width);
    // Heads of 128 values of very different sizes.
    for (uint64_t i = 0; i < x.size(); ++i)
      x[i] = i / width == kZeroRow ? 0 : floatToBf16(normal(rng) * float(1 << (i / 128 % 7)));
    x[uint64_t{kInfinityRow} * width + 4090] = 0x7f80;
    x[uint64_t{kNaNRow} * width + 5] = 0x7fc0; // which no maximum takes
    const MetalBuffer rotated = test::sharedBuffer(backend, x.size()), scales = filled(backend, rows * sizeof(uint16_t), kUntouched);
    CommandGraph graph;
    graph.add("ane_ffn_rotate_wide", {upload(backend, x), signs, rotated, scales}, AneFfnRotateParams{width}, {rows, 1, 1},
              {ANE_FFN_WIDE_THREADS, 1, 1});
    run(backend, graph);
    const std::string label = "rows of " + std::to_string(width) + " turned over 4,096";
    double worst = 0.0;
    for (uint32_t row = 0; row < rows; ++row) {
      const float scale = fromHalf(contents<uint16_t>(scales)[row]);
      if (row == kInfinityRow || row == kNaNRow) {
        if (!std::isinf(scale)) fail(label + ": a row that is not finite took a scale of " + std::to_string(scale));
        continue;
      }
      std::vector<float> v(width);
      for (uint32_t i = 0; i < width; ++i) v[i] = bf16ToFloat(x[uint64_t{row} * width + i]);
      rotate(v, kBlock, sign);
      const float own = std::max(peak(v), ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK;
      if (!near(scale, toHalf(own * ANE_FFN_INT8_UNIT))) fail(label + ": row " + std::to_string(row) + " scale " + std::to_string(scale) + ", not " + std::to_string(own * ANE_FFN_INT8_UNIT));
      for (uint32_t i = 0; i < width; ++i)
        worst = std::max(worst, std::fabs(double(contents<int8_t>(rotated)[uint64_t{row} * width + i]) - v[i] / own));
    }
    if (worst > 0.6) fail(label + ": a value " + std::to_string(worst) + " codes off");
    section(label + ", the worst " + std::to_string(worst) + " of a code off, an infinite one and a NaN's flagged");
  }
  section("constant rows: " + std::to_string(formats) + " formats in blocks of 128, 512 and 4,096, whole and in part, a row of zeros");
}

// ---------------------------------------------------------------- join

// The join of a product of constant weights (ane_ffn_join_product and its kin) against doubles: every output's own
// scale, each row's two scales, the CPU's share beside it, a stride of its own, rows past the chunk untouched, and
// one value of each input that is not finite, of the chunk's rows, which alone set the status word.
void joinProduct(MetalBackend &backend) {
  constexpr uint32_t kRows = 70, kTiles = (kRows + ANE_FFN_TILE - 1) / ANE_FFN_TILE, kStride = 128, kCpuStride = 96;
  std::normal_distribution<float> normal;
  std::uniform_real_distribution<float> scale(0.5f, 2.0f);
  const auto half = [](float value) { return std::bit_cast<uint16_t>(_Float16(value)); };
  struct Values final {
    std::vector<uint16_t> base, partial, rowScale, tokenScale, middle, cpu;
  } good;
  good.base.resize(uint64_t{kTiles} * ANE_FFN_TILE * kHidden);
  good.partial.resize(uint64_t{kHidden} * kStride);
  good.rowScale.resize(kHidden);
  good.tokenScale.resize(kStride);
  good.middle.resize(kStride);
  good.cpu.resize(uint64_t{kHidden + 1} * kCpuStride);
  for (uint16_t &value : good.base) value = floatToBf16(normal(rng) * 64.0f);
  for (uint16_t &value : good.partial) value = half(normal(rng) * 20.0f);
  for (uint16_t &value : good.rowScale) value = half(scale(rng) * 0.05f);
  for (uint16_t &value : good.tokenScale) value = half(scale(rng) * 4.0f);
  for (uint16_t &value : good.middle) value = half(scale(rng) * 8.0f);
  for (uint16_t &value : good.cpu) value = half(normal(rng));
  for (uint32_t row = 0; row < kCpuStride; ++row) good.cpu[uint64_t{kHidden} * kCpuStride + row] = half(scale(rng) * 8.0f);
  enum class Kind { Down, DownCpu, Projection };
  const auto run1 = [&](Kind kind, const Values &values, MetalBuffer &output) {
    const MetalBuffer status = filled(backend, sizeof(uint32_t), 0);
    output = filled(backend, values.base.size() * sizeof(uint16_t), kUntouched);
    metal::BufferList buffers{output, upload(backend, values.partial), upload(backend, values.rowScale),
                                     upload(backend, values.tokenScale)};
    if (kind != Kind::Projection) buffers.push_back(upload(backend, values.middle));
    buffers.push_back(status);
    if (kind != Kind::Projection) buffers.push_back(upload(backend, values.base));
    if (kind == Kind::DownCpu) buffers.push_back(upload(backend, values.cpu));
    CommandGraph graph;
    graph.add(kind == Kind::Down      ? "ane_ffn_join_product"
              : kind == Kind::DownCpu ? "ane_ffn_join_product_cpu"
                                      : "ane_ffn_join_projection",
              std::move(buffers), AneFfnProductParams{kHidden, kStride, kRows, kCpuStride},
              {kTiles, kHidden / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
    run(backend, graph);
    return *contents<uint32_t>(status);
  };
  for (const Kind kind : {Kind::Down, Kind::DownCpu, Kind::Projection}) {
    const std::string label = kind == Kind::Down ? "joined product" : kind == Kind::DownCpu ? "joined product and CPU share" : "joined projection";
    MetalBuffer output;
    if (run1(kind, good, output)) fail(label + ": finite values set the status word");
    uint64_t others = 0;
    for (uint32_t row = 0; row < kTiles * ANE_FFN_TILE; ++row)
      for (uint32_t channel = 0; channel < kHidden; ++channel) {
        const uint64_t index = uint64_t{row} * kHidden + channel;
        const uint16_t got = contents<uint16_t>(output)[index];
        if (row >= kRows) {
          if (got != uint16_t(kUntouched * 0x0101u)) fail(label + ": a row past the chunk, written");
          continue;
        }
        const double token = fromHalf(good.tokenScale[row]);
        double value = double(fromHalf(good.partial[uint64_t{channel} * kStride + row])) * fromHalf(good.rowScale[channel]) * token;
        if (kind != Kind::Projection) value = value * fromHalf(good.middle[row]) + bf16ToFloat(good.base[index]);
        if (kind == Kind::DownCpu)
          value += double(fromHalf(good.cpu[uint64_t{channel} * kCpuStride + row])) * fromHalf(good.cpu[uint64_t{kHidden} * kCpuStride + row]) * token;
        const uint16_t expected = floatToBf16(float(value));
        if (got == expected) continue;
        ++others;
        // A sum fp32 rounds to the other side of a bf16 halfway point; a sum near zero loses what it cancels.
        if (std::fabs(bf16ToFloat(got) - value) > std::fabs(value) * 0x1.02p-8 + 0x1p-14)
          fail(label + ": row " + std::to_string(row) + " channel " + std::to_string(channel) + ": " +
               std::to_string(bf16ToFloat(got)) + ", not " + std::to_string(value));
      }
    requireRounded(label, others, uint64_t{kRows} * kHidden);
    const auto poisoned = [&](std::vector<uint16_t> Values::*part, uint64_t index, uint16_t bits) {
      Values values = good;
      (values.*part)[index] = bits;
      MetalBuffer ignored;
      return run1(kind, values, ignored);
    };
    if (poisoned(&Values::partial, uint64_t{100} * kStride + kRows - 1, kHalfInfinity) != 1) fail(label + ": an infinite product went unseen");
    if (poisoned(&Values::rowScale, 77, kHalfNaN) != 1) fail(label + ": a NaN output scale went unseen");
    if (poisoned(&Values::tokenScale, 5, kHalfInfinity | 0x8000) != 1) fail(label + ": an infinite input scale went unseen");
    if (kind != Kind::Projection && poisoned(&Values::middle, 6, kHalfInfinity) != 1) fail(label + ": an infinite middle scale went unseen");
    if (kind == Kind::DownCpu && (poisoned(&Values::cpu, uint64_t{9} * kCpuStride + 3, kHalfNaN) != 1 ||
                                  poisoned(&Values::cpu, uint64_t{kHidden} * kCpuStride + 4, kHalfInfinity) != 1))
      fail(label + ": a value of the CPU's that is not finite went unseen");
    if (poisoned(&Values::partial, uint64_t{100} * kStride + kRows, kHalfInfinity) || poisoned(&Values::tokenScale, kRows, kHalfNaN))
      fail(label + ": a value past the chunk's rows set the status word");
  }
  section("joined products of constant weights: every output's scale, both rows' scales, the CPU's share, the rows past "
          "the chunk, and each value that is not finite");
}

// Returns the status word ane_ffn_join leaves; `partial`'s last row holds the tokens' intermediate scales.
uint32_t joined(MetalBackend &backend, const MetalBuffer &output, const std::vector<uint16_t> &partial,
                const std::vector<uint16_t> &tokenScale, uint32_t stride, uint32_t rows,
                const MetalBuffer *base = nullptr, const std::vector<uint16_t> *cpu = nullptr, uint32_t cpuStride = 0) {
  const MetalBuffer status = filled(backend, sizeof(uint32_t), 0);
  CommandGraph graph;
  metal::BufferList buffers{output, upload(backend, partial), upload(backend, tokenScale), status,
                                   base ? *base : output};
  if (cpu) buffers.push_back(upload(backend, *cpu));
  graph.add(cpu ? "ane_ffn_join_cpu" : "ane_ffn_join", std::move(buffers),
            AneFfnJoinParams{kHidden, stride, rows, cpuStride},
            {(rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE, kHidden / ANE_FFN_TILE, 1},
            {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
  run(backend, graph);
  return *contents<uint32_t>(status);
}

// A value that is not finite sets the status word within the chunk's rows, and not past them.
void join(MetalBackend &backend) {
  constexpr uint32_t kRows = 70, kTiles = (kRows + ANE_FFN_TILE - 1) / ANE_FFN_TILE, kStride = 128;
  std::normal_distribution<float> normal;
  std::uniform_real_distribution<float> scale(0.5f, 2.0f);
  std::vector<uint16_t> output(uint64_t{kTiles} * ANE_FFN_TILE * kHidden), partial(uint64_t{kHidden + 1} * kStride);
  std::vector<uint16_t> tokenScale(kStride);
  for (uint16_t &value : output) value = floatToBf16(normal(rng) * 64.0f);
  for (uint16_t &value : partial) value = std::bit_cast<uint16_t>(_Float16(normal(rng)));
  for (uint32_t row = 0; row < kStride; ++row) {
    partial[uint64_t{kHidden} * kStride + row] = std::bit_cast<uint16_t>(_Float16(scale(rng) * 1024.0f));
    tokenScale[row] = std::bit_cast<uint16_t>(_Float16(scale(rng) * 64.0f));
  }
  const MetalBuffer result = upload(backend, output);
  if (joined(backend, result, partial, tokenScale, kStride, kRows)) fail("finite values set the status word");
  for (uint32_t row = 0; row < kTiles * ANE_FFN_TILE; ++row)
    for (uint32_t channel = 0; channel < kHidden; ++channel) {
      const uint64_t index = uint64_t{row} * kHidden + channel;
      const float before = bf16ToFloat(output[index]), value = fromHalf(partial[uint64_t{channel} * kStride + row]),
                  scaled = fromHalf(partial[uint64_t{kHidden} * kStride + row]) * fromHalf(tokenScale[row]);
      // The kernel may fuse the multiply and the add.
      const uint16_t got = contents<uint16_t>(result)[index];
      const bool sum =
          got == floatToBf16(before + value * scaled) || got == floatToBf16(std::fma(value, scaled, before));
      if (row >= kRows ? got != output[index] : !sum)
        fail("row " + std::to_string(row) + " channel " + std::to_string(channel) +
             (row < kRows ? ": not the scaled sum" : ": past the chunk, changed"));
    }

  const auto poisoned = [&](uint64_t index, uint16_t bits, bool token) {
    std::vector<uint16_t> values = token ? tokenScale : partial;
    values[index] = bits;
    return joined(backend, upload(backend, output), token ? partial : values, token ? values : tokenScale, kStride,
                  kRows);
  };
  if (poisoned(uint64_t{100} * kStride + kRows - 1, kHalfInfinity, false) != 1)
    fail("an infinite partial value did not set the status word");
  if (poisoned(uint64_t{kHidden} * kStride + 3, kHalfNaN, false) != 1)
    fail("a NaN intermediate scale did not set the status word");
  if (poisoned(5, kHalfInfinity | 0x8000, true) != 1) fail("an infinite input scale did not set the status word");
  if (poisoned(uint64_t{100} * kStride + kRows, kHalfInfinity, false) ||
      poisoned(uint64_t{kHidden} * kStride + kRows, kHalfNaN, false) || poisoned(kRows, kHalfInfinity, true))
    fail("a value past the chunk's rows set the status word");
  // The CPU's partial rows beside the Neural Engine's, of a stride and intermediate scales of their own: both join
  // before the sum rounds to bf16, and a value of either that is not finite sets the status word.
  {
    constexpr uint32_t kCpuStride = 96;
    std::vector<uint16_t> cpu(uint64_t{kHidden + 1} * kCpuStride);
    for (uint16_t &value : cpu) value = std::bit_cast<uint16_t>(_Float16(normal(rng)));
    for (uint32_t row = 0; row < kCpuStride; ++row)
      cpu[uint64_t{kHidden} * kCpuStride + row] = std::bit_cast<uint16_t>(_Float16(scale(rng) * 1024.0f));
    const MetalBuffer base = upload(backend, output), both = filled(backend, base.sizeBytes(), kUntouched);
    if (joined(backend, both, partial, tokenScale, kStride, kRows, &base, &cpu, kCpuStride))
      fail("finite values of the CPU's set the status word");
    double worst = 0.0;
    for (uint32_t row = 0; row < kRows; ++row)
      for (uint32_t channel = 0; channel < kHidden; ++channel) {
        const uint64_t index = uint64_t{row} * kHidden + channel;
        const double token = fromHalf(tokenScale[row]),
                     sum = double(bf16ToFloat(output[index])) +
                           token * fromHalf(partial[uint64_t{channel} * kStride + row]) *
                               fromHalf(partial[uint64_t{kHidden} * kStride + row]) +
                           token * fromHalf(cpu[uint64_t{channel} * kCpuStride + row]) *
                               fromHalf(cpu[uint64_t{kHidden} * kCpuStride + row]);
        // Half a bf16 unit of the sum, and the fp32 terms' rounding.
        const double error = std::abs(bf16ToFloat(contents<uint16_t>(both)[index]) - sum),
                     bound = std::abs(sum) * 0x1p-8 + 1.0;
        worst = std::max(worst, error / bound);
      }
    if (!(worst <= 1.0)) fail("the CPU's partial rows: " + std::to_string(worst) + " times the rounding of the sum");
    for (uint32_t row = kRows; row < kTiles * ANE_FFN_TILE; ++row)
      if (contents<uint8_t>(both)[uint64_t{row} * kHidden * 2] != kUntouched) fail("the CPU's join wrote past the chunk");
    cpu[uint64_t{9} * kCpuStride + 2] = kHalfInfinity;
    if (joined(backend, both, partial, tokenScale, kStride, kRows, &base, &cpu, kCpuStride) != 1)
      fail("an infinite partial value of the CPU's did not set the status word");
  }
  section("join: the scaled partial rows of a 70-row chunk added to its output rows and to no others, the Neural "
          "Engine's alone and with the CPU's; a value that is not finite sets the status word");
}

struct Model {
  std::string name;
  std::vector<Projection> projections;
  std::vector<SwiGluProjections> layers;
  uint32_t hidden = kHidden, intermediate = kIntermediate;
  std::vector<NormWeights> postNorms{};
  [[nodiscard]] AneFfn::End end() const { return postNorms.empty() ? AneFfn::End::Residual : AneFfn::End::PostNorm; }
};
// The layers hold pointers to the model's projections.
Model withLayers(Model model) {
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    model.layers.push_back(
        {&model.projections[3 * layer], &model.projections[3 * layer + 1], &model.projections[3 * layer + 2]});
  return model;
}

// Weights of a model's magnitude: random GGUF sub-block scales spread a row further than any model's weights do.
Model blockModel(MetalBackend &backend, std::string name,
                 const std::array<std::array<gguf_reference::Fmt, 3>, kLayers> &formats, uint32_t hidden = kHidden,
                 uint32_t intermediate = kIntermediate) {
  using namespace gguf_reference;
  Model model{std::move(name), {}, {}, hidden, intermediate};
  const std::array<LinearMatrix, 3> matrices{
      {{model.intermediate, hidden}, {model.intermediate, hidden}, {hidden, model.intermediate}}};
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    for (uint32_t index = 0; index < 3; ++index) {
      const Fmt format = formats[layer][index];
      const auto [outputs, inputs] = matrices[index];
      std::uniform_real_distribution<float> range = scaleRange(format);
      const std::vector<uint8_t> native =
          affine(format) ? makeAffineNative(format, outputs, inputs, rng, [&] { return range(rng); })
                         : makeNative(format, outputs, inputs, rng, [&] { return f2h(range(rng) / 32); });
      const Packed packed = repack(format, native, outputs, inputs, nullptr);
      model.projections.emplace_back(
          outputs, inputs,
          BlockWeights{{QuantizedSegment::planes(
              format, outputs, inputs, upload(backend, packed.w0),
              kQuantFormats[format].plane1_bytes ? upload(backend, packed.w1) : MetalBuffer{},
              upload(backend, packed.meta))}});
    }
  return withLayers(std::move(model));
}
Model mlxModel(MetalBackend &backend) {
  using gguf_reference::Fmt;
  constexpr auto kAf4 = Fmt(GGUF_FMT_AF4G64);
  return blockModel(backend, "MLX af4g64", {{{kAf4, kAf4, kAf4}, {kAf4, kAf4, kAf4}, {kAf4, kAf4, kAf4}}});
}
Model ggufModel(MetalBackend &backend) {
  using namespace gguf_reference;
  return blockModel(backend, "GGUF", {{{Q4K, Q4K, Q5K}, {Q5K, Q5K, Q4K}, {Q4K, Q5K, Q80}}});
}

// Which layers and shares the split takes.
void takes(const Model &mlx, const Model &gguf) {
  if (AneFfn::unsupported(mlx.layers) || AneFfn::unsupported(gguf.layers))
    fail("the split does not take the models");
  if (!AneFfn::unsupported({})) fail("the split takes no layers");
  // Hidden sizes in whole runs of ane_ffn_rotate's simdgroups are taken, others and layers of two shapes are not.
  const auto projection = [](uint32_t outputs, uint32_t inputs) {
    return Projection(outputs, inputs,
                      BlockWeights{{QuantizedSegment::planes(GGUF_FMT_AF4G64, outputs, inputs, {}, {}, {})}});
  };
  const auto layer = [&](uint32_t hidden) {
    return std::pair{projection(kIntermediate, hidden), projection(hidden, kIntermediate)};
  };
  const auto [gate, down] = layer(4096);
  const std::vector<SwiGluProjections> narrow{{&gate, &gate, &down}}, mixed{mlx.layers[0], narrow[0]};
  // 4,608: 9 runs of 4 blocks; 4,736: no runs; 4,160: no whole blocks; 9,216: past the most.
  for (const auto &[hidden, takes] : {std::pair{4096u, true}, std::pair{4608u, true}, std::pair{kMuseHidden, true},
                                      std::pair{4736u, false}, std::pair{4160u, false}, std::pair{9216u, false}}) {
    const auto [g, d] = layer(hidden);
    const std::vector<SwiGluProjections> layers{{&g, &g, &d}};
    if ((AneFfn::unsupported(layers) == nullptr) != takes)
      fail("the split " + std::string(takes ? "refuses" : "takes") + " a hidden size of " + std::to_string(hidden));
  }
  for (uint32_t hidden = 1024; hidden <= 8192; hidden += 1024)
    if (AneFfn::rotateThreads(hidden) != ANE_FFN_ROTATE_THREADS)
      fail("ane_ffn_rotate runs another threadgroup over " + std::to_string(hidden) + " values than before");
  if (AneFfn::rotateThreads(kMuseHidden) != 13 * 32)
    fail("ane_ffn_rotate does not run 13 simdgroups over Muse Glimmer's 6,656 values");
  if (!AneFfn::unsupported(mixed)) fail("the split takes layers of two shapes");
  if (AneFfn::units(mlx.layers) != kIntermediate / 512) fail("the split moves other units than 512 channels");
  // A partial update and a uniform adapter both need the full GPU FFN.
  for (unsigned mask = 1; mask < 8; ++mask) {
    Projection g = gate, u = gate, d = down;
    if (mask & 1) g.lora.rank = 32;
    if (mask & 2) u.lora.rank = 32;
    if (mask & 4) d.lora.rank = 32;
    const SwiGluProjections updated{&g, &u, &d};
    const std::array layers{mask == 7 ? updated : narrow[0], updated};
    test::rejects([&] { static_cast<void>(AneFfn::plannedBytes(layers, {1, 1})); }, "FFN LoRA updates",
                  "the split planned an FFN with LoRA updates");
  }
  // Units that leave the ANE no channels, or are more than there are; every one of them plans.
  for (const uint32_t aneUnits : {0u, AneFfn::units(mlx.layers) + 1})
    test::rejects([&] { static_cast<void>(AneFfn::plannedBytes(mlx.layers, {aneUnits, aneUnits})); }, "no channels",
                  std::to_string(aneUnits) + " units leave the ANE no channels or are more than there are, yet plan");
  if (!AneFfn::plannedBytes(mlx.layers, {AneFfn::units(mlx.layers), AneFfn::units(mlx.layers)}))
    fail("the whole FFN on the Neural Engine plans no memory");
  section("takes: models of one splittable shape, and units that leave each part channels");
}

// Each setting and each model's layers have a calibration key of their own.
void keys(const DeviceCapabilities &device, const Model &mlx, const Model &gguf) {
  const Linear on(device, Int8Activations::On, StepKind::Prefill), off(device, Int8Activations::Off, StepKind::Prefill);
  const std::string mlxOn = AneFfn::calibrationKey(mlx.layers, on);
  if (mlxOn != AneFfn::calibrationKey(mlx.layers, Linear(device, Int8Activations::On, StepKind::Prefill)))
    fail("a calibration key does not repeat");
  if (mlxOn == AneFfn::calibrationKey(mlx.layers, off) ||
      AneFfn::calibrationKey(gguf.layers, on) == AneFfn::calibrationKey(gguf.layers, off))
    fail("int8 activations on and off share a calibration key");
  if (mlxOn == AneFfn::calibrationKey(gguf.layers, on)) fail("two models' layers share a calibration key");
  auto gate = QuantizedSegment::planes(GGUF_FMT_Q4K, kIntermediate, kHidden, {}, {}, {});
  const Projection ordinary(kIntermediate, kHidden, BlockWeights{{gate}});
  gate.codes = QuantizedSegment::Codes::Uniform;
  const Projection compact(kIntermediate, kHidden, BlockWeights{{gate}});
  const auto key = [&](const Projection &p) {
    return AneFfn::calibrationKey(std::array{SwiGluProjections{&p, &p, gguf.layers.front().down}}, on);
  };
  if (key(ordinary) == key(compact)) fail("ordinary and uniform Q4_K share a calibration key");
  test::rejects([&] { static_cast<void>(AneFfn::calibrationKey({}, on)); }, "ANE FFN split has no layers",
                "layers the split does not take have a calibration key");
  section("keys: a calibration's key holds its layers and the int8-activation setting");
}

// Hidden rows have room for fp32: a model whose layers end in a post norm keeps its residual stream in the first.
struct Chunk {
  PrefillFfnBuffers ffn;
  std::array<MetalBuffer, 2> hidden;
};
Chunk chunk(MetalBackend &backend, uint32_t rows, uint32_t hidden = kHidden, uint32_t intermediate = kIntermediate) {
  const auto bf16Rows = [&](uint32_t width) { return test::sharedBuffer(backend, uint64_t{rows} * width * 2); };
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  LinearScratchSize size = linear.scratchSize({intermediate, hidden}, SPLASH_PREFILL_TOKEN_BUDGET);
  size.include(linear.scratchSize({hidden, intermediate}, SPLASH_PREFILL_TOKEN_BUDGET));
  const auto bytes = [&](uint64_t count) { return count ? test::sharedBuffer(backend, count) : MetalBuffer{}; };
  return {{bf16Rows(hidden), bf16Rows(intermediate), bf16Rows(intermediate),
           {.input = bytes(size.input), .sums = bytes(size.sums), .partials = bytes(size.partials),
            .counters = bytes(size.counters)}},
          {bf16Rows(2 * hidden), bf16Rows(2 * hidden)}};
}
// Normal values scaled by row(r) into the leading rows of the chunk's normalized rows.
template <class Scale>
void fillRows(const Chunk &chunk, uint32_t rows, Scale row, uint32_t hidden = kHidden) {
  std::normal_distribution<float> normal;
  auto *values = static_cast<uint16_t *>(chunk.ffn.normalized.contents());
  for (uint64_t i = 0; i < uint64_t{rows} * hidden; ++i) values[i] = floatToBf16(normal(rng) * row(i / hidden));
}

// The chunk's rows from `first` on; the FFN's scratch is the chunk's.
Chunk rowsFrom(MetalBackend &backend, const Chunk &chunk, uint32_t first, uint32_t hidden = kHidden,
               bool floatStream = false) {
  const auto view = [&](const MetalBuffer &buffer, uint64_t elementBytes = 2) {
    const uint64_t offset = uint64_t{first} * hidden * elementBytes;
    return backend.view(buffer, offset, buffer.sizeBytes() - offset);
  };
  Chunk rows = chunk;
  rows.ffn.normalized = view(chunk.ffn.normalized);
  rows.hidden = {view(chunk.hidden[0], floatStream ? 4 : 2), view(chunk.hidden[1])};
  return rows;
}

// Every layer's FFN from a zero residual as QwenTarget encodes it, split where `split` takes the chunk.
struct Forward {
  std::vector<uint16_t> bits;
  bool float32 = false;
  bool usable = true;
  double milliseconds = 0.0;
  [[nodiscard]] uint64_t size() const { return float32 ? bits.size() / 2 : bits.size(); }
  [[nodiscard]] float operator[](uint64_t index) const {
    if (!float32) return bf16ToFloat(bits[index]);
    return std::bit_cast<float>(uint32_t{bits[2 * index]} | uint32_t{bits[2 * index + 1]} << 16);
  }
};
Forward forward(MetalBackend &backend, const Linear &linear, const Model &model, AneFfn *split, const Chunk &chunk,
                uint32_t rows) {
  const auto &[ffn, hidden] = chunk;
  std::memset(hidden[0].contents(), 0, hidden[0].sizeBytes());
  const bool splits = split && split->splits(rows);
  struct Step {
    uint32_t first, rows;
    PrefillFfnBuffers ffn;
    std::array<MetalBuffer, 2> hidden;
  };
  const uint32_t firstRows = splits ? split->firstStepRows(rows) : rows;
  const uint32_t secondAt = std::max(firstRows, AneFfn::kMaximumRows / 2);
  uint16_t *const normalized = static_cast<uint16_t *>(ffn.normalized.contents());
  const std::vector<uint16_t> given(normalized, normalized + ffn.normalized.sizeBytes() / 2);
  std::memmove(normalized + uint64_t{secondAt} * model.hidden, given.data() + uint64_t{firstRows} * model.hidden,
               uint64_t{rows - firstRows} * model.hidden * 2);
  std::vector<Step> steps;
  for (const auto &[first, count] : {std::pair{0u, firstRows}, std::pair{secondAt, rows - firstRows}}) {
    if (!count) continue;
    const Chunk at = rowsFrom(backend, chunk, first, model.hidden, !model.postNorms.empty());
    steps.push_back({first, count, at.ffn, at.hidden});
  }
  // A post norm adds each layer to the fp32 stream in hidden[0], from the FFN's output rows in hidden[1].
  const bool postNormed = !model.postNorms.empty();
  Forward result;
  CommandGraph graph;
  if (split) static_cast<void>(split->begin(split->steps(rows)));
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    for (uint32_t at = 0; at < steps.size(); ++at) {
      const Step &step = steps[at];
      const MetalBuffer &residual = step.hidden[postNormed ? 0 : layer & 1],
                        &output = step.hidden[postNormed ? 0 : (layer & 1) ^ 1];
      const std::optional<PostNorm> postNorm =
          postNormed ? std::optional<PostNorm>{{model.postNorms[layer], step.hidden[1]}} : std::nullopt;
      if (splits) {
        split->add(graph, layer, step.ffn, residual, output, step.rows, postNorm ? &*postNorm : nullptr);
      } else if (!postNorm) {
        linear.addSwiGlu(graph, model.layers[layer], step.ffn, residual, output, step.rows);
      } else {
        linear.addGateUp(graph, model.layers[layer], step.ffn, step.rows);
        linear.addProjection(graph, step.ffn.intermediate, *model.layers[layer].down, postNorm->rows, step.rows,
                             step.ffn.scratch);
        Normalization::addRmsResidual(graph, postNorm->rows, postNorm->weights, output, model.hidden, step.rows);
      }
    }
    if (splits && (steps.size() == 1 || layer + 1 == kLayers)) split->join(graph);
  }
  const auto start = AwakeClock::now();
  metal::CommandTiming timing;
  if (split)
    timing = split->commit(graph, {}).wait();
  else
    run(backend, graph);
  result.milliseconds = millisecondsSince(start);
  result.usable = !split || split->finish(timing);
  result.float32 = postNormed;
  const uint16_t *bits = contents<uint16_t>(hidden[postNormed ? 0 : kLayers & 1]);
  const uint64_t row = uint64_t{model.hidden} * (postNormed ? 2 : 1);
  result.bits.assign(bits, bits + firstRows * row);
  result.bits.insert(result.bits.end(), bits + secondAt * row, bits + (secondAt + rows - firstRows) * row);
  std::ranges::copy(given, normalized);
  return result;
}

// The RMS difference from the GPU alone over the elements `counts` takes, relative to the GPU's, and whether all are
// finite.
template <class Counts>
std::pair<double, bool> difference(const Forward &expected, const Forward &got, Counts counts) {
  double difference = 0.0, magnitude = 0.0;
  bool finite = true;
  for (uint64_t i = 0; i < got.size(); ++i) {
    if (!counts(i / kHidden, i % kHidden)) continue;
    finite &= std::isfinite(got[i]);
    const double delta = double(got[i]) - expected[i];
    difference += delta * delta;
    magnitude += double(expected[i]) * expected[i];
  }
  return {std::sqrt(difference / magnitude), finite};
}
std::pair<double, bool> difference(const Forward &expected, const Forward &got) {
  return difference(expected, got, [](uint64_t, uint64_t) { return true; });
}

// Built from copies of the projections that are gone before it runs.
constexpr AneFfn::Shares kShares{kAneUnits, kAneUnits};
constexpr AneFfn::Rows kBothRows{AneFfn::kMinimumRows, 2 * AneFfn::kMinimumRows};
constexpr AneFfn::Rows kOneStep{AneFfn::kMinimumRows, 0};
constexpr AneFfn::Rows kAnyStep = kOneStep;
std::unique_ptr<AneFfn> splitOf(MetalBackend &backend, const Model &model, AneFfn::Shares shares = kShares,
                                AneFfn::Rows rows = kBothRows, std::optional<bool> blocks = std::nullopt,
                                std::vector<metal::MetalBuffer> loan = {}) {
  const std::vector<Projection> copies = model.projections;
  std::vector<SwiGluProjections> layers;
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    layers.push_back({&copies[3 * layer], &copies[3 * layer + 1], &copies[3 * layer + 2]});
  return std::make_unique<AneFfn>(backend, Linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill),
                                  layers, shares, rows, nullptr, blocks, model.end(), std::move(loan));
}

void split(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk) {
  const std::unique_ptr<AneFfn> split = splitOf(backend, model);
  if (split->share(AneFfn::Steps::One) != 0.5 || split->share(AneFfn::Steps::Two) != 0.5)
    fail(model.name + ": runs share " + std::to_string(split->share(AneFfn::Steps::One)));
  if (split->splits(AneFfn::kMinimumRows - 1) || !split->splits(AneFfn::kMinimumRows) ||
      !split->splits(AneFfn::kMaximumRows) || split->splits(AneFfn::kMaximumRows + 1))
    fail(model.name + ": the split takes other commands than those of 512 to 2048 rows");
  // The plan takes whole pages of each buffer, of which Metal may report less.
  const uint64_t planned = AneFfn::plannedBytes(model.layers, kShares), allocated = split->allocatedBytes();
  if (allocated > planned || planned - allocated >= 4 * kHostPageBytes)
    fail(model.name + ": allocated " + std::to_string(allocated) + " bytes, planned " + std::to_string(planned));
  fillRows(chunk, AneFfn::kMaximumRows, [](uint64_t) { return 1.0f; });
  // The most rows first: later commands run on what earlier ones left in the split's surfaces.
  for (const uint32_t rows : {AneFfn::kMaximumRows, AneFfn::kMinimumRows, 700u}) {
    const Forward expected = forward(backend, linear, model, nullptr, chunk, rows);
    const Forward got = forward(backend, linear, model, split.get(), chunk, rows);
    const auto [error, finite] = difference(expected, got);
    std::cout << "  " << model.name << ", " << rows << " rows: " << 100.0 * error << "% RMS from the GPU alone, "
              << got.milliseconds << " ms\n";
    if (!got.usable || !finite || !(error <= kMaximumError))
      fail(model.name + ", " + std::to_string(rows) + " rows: " + std::to_string(100.0 * error) +
           "% RMS from the GPU alone" + (got.usable ? "" : ", unusable: " + split->reason()));
  }
  section("split: " + model.name + " layers at share 0.5 from layers gone before it runs, its planned memory, "
          "chunks of 2048, 512 and 700 rows");

  // The split leaves smaller commands to the GPU, and refuses least rows that no function holds.
  {
    const std::unique_ptr<AneFfn> oneStep = splitOf(backend, model, {kAneUnits, 0}, kOneStep);
    oneStep->setRows({640, 0});
    if (oneStep->minimumRows() != 640 || oneStep->splits(639) || !oneStep->splits(640) ||
        oneStep->firstStepRows(2048) != 2048)
      fail(model.name + ": least rows of 640 took other commands than those of 640 rows or more in one step");
    using Rows = AneFfn::Rows;
    for (const Rows rows :
         {Rows{AneFfn::kMinimumRows - 1, 0}, Rows{AneFfn::kMaximumRows + 1, 0}, Rows{0, 0}, Rows{256, 1024}})
      test::rejects([&] { oneStep->setRows(rows); }, "no function of",
                    model.name + ": rows " + std::to_string(rows.oneStep) + "/" + std::to_string(rows.twoSteps) +
                        " were taken");
    if (split->steps(1023) != AneFfn::Steps::One || split->steps(1024) != AneFfn::Steps::Two ||
        split->firstStepRows(1023) != 1023)
      fail(model.name + ": commands from 1,024 rows did not run in two steps, or those below in one");
    for (const AneFfn::Rows rows : {AneFfn::Rows{AneFfn::kMinimumRows, 1152}, AneFfn::Rows{AneFfn::kMinimumRows, 896},
                                    AneFfn::Rows{AneFfn::kMinimumRows, 511}, AneFfn::Rows{1024, 1024}})
      test::rejects([&] { split->setRows(rows); }, "no function of",
                    model.name + ": rows no function of its program holds were taken");
    split->setRows({640, AneFfn::kTwoStepRows});
    if (split->minimumRows() != 640 || split->splits(639) || split->steps(1023) != AneFfn::Steps::One)
      fail(model.name + ": least rows of 640 beside two steps took other commands than those of 640 rows or more");
    split->setRows({0, AneFfn::kTwoStepRows});
    if (split->minimumRows() != AneFfn::kTwoStepRows || split->splits(AneFfn::kTwoStepRows - 1) ||
        !split->splits(AneFfn::kTwoStepRows) || !split->splits(AneFfn::kMaximumRows) ||
        split->firstStepRows(AneFfn::kTwoStepRows) != AneFfn::kMinimumRows ||
        split->firstStepRows(AneFfn::kMaximumRows) != AneFfn::kMaximumRows / 2)
      fail(model.name + ": two steps alone took other commands than those of 1,024 rows or more in two steps");
    for (const uint32_t rows : {AneFfn::kTwoStepRows - 1, AneFfn::kTwoStepRows, AneFfn::kMaximumRows}) {
      const Forward expected = forward(backend, linear, model, nullptr, chunk, rows);
      const Forward got = forward(backend, linear, model, split.get(), chunk, rows);
      const auto [error, finite] = difference(expected, got);
      if (!got.usable || !finite || !(error <= kMaximumError) ||
          (rows < AneFfn::kTwoStepRows && got.bits != expected.bits))
        fail(model.name + ", " + std::to_string(rows) + " rows of two steps alone: " +
             std::to_string(100.0 * error) + "% RMS from the GPU alone" + (got.usable ? "" : ", unusable"));
    }
    split->setRows(kBothRows);
  }
  // Within rounding, not bit for bit: a projection's tile goes by its command's rows.
  const Forward full = forward(backend, linear, model, nullptr, chunk, AneFfn::kMaximumRows);
  for (const uint32_t rows : {AneFfn::kMinimumRows, 700u}) {
    const Forward fewer = forward(backend, linear, model, nullptr, chunk, rows);
    const auto [error, finite] = difference(full, fewer);
    std::cout << "  " << model.name << ", " << rows << " rows on the GPU alone: " << 100.0 * error
              << "% RMS from a full chunk's\n";
    if (!finite || !(error <= kChunkRounding))
      fail(model.name + ": the GPU computed the rows of a chunk of " + std::to_string(rows) + " rows " +
           std::to_string(100.0 * error) + "% RMS from a full chunk's");
  }
  const auto started = AwakeClock::now();
  const double error = split->verify(model.layers, chunk.ffn, chunk.hidden);
  std::cout << "  " << model.name << ": verified in " << millisecondsSince(started) << " ms, " << 100.0 * error
            << "% from the GPU alone on the Neural Engine's part\n";
  if (split->retired()) fail(model.name + ": verify stopped the split: " + split->reason());
  // Both forms of gate and up, the one this chip does not run too.
  for (const bool blocks : {false, true}) {
    const std::unique_ptr<AneFfn> form = splitOf(backend, model, kShares, kBothRows, blocks);
    const double formError = form->verify(model.layers, chunk.ffn, chunk.hidden);
    std::cout << "  " << model.name << ", gate and up " << (blocks ? "in blocks" : "whole") << ": " << 100.0 * formError
              << "% from the GPU alone on the Neural Engine's part\n";
  }
  section("split: " + model.name + " least chunk rows, a chunk's rows on the GPU alone as a full chunk's, and "
          "verify() of every function, gate and up whole and in blocks");
}

// Two steps compute, bit for bit, what each half computes as a command of one step; one step of all the rows may run
// another tile.
void pipelined(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk) {
  const std::unique_ptr<AneFfn> two = splitOf(backend, model), one = splitOf(backend, model, {kAneUnits, 0}, kOneStep);
  if (two->firstStepRows(AneFfn::kMaximumRows) != AneFfn::kMaximumRows / 2 || two->firstStepRows(1100) != 550 ||
      two->firstStepRows(1023) != 1023 || two->firstStepRows(1024) != 512)
    fail(model.name + ": the split's first steps are not the halves of commands of 1,024 rows or more");
  fillRows(chunk, AneFfn::kMaximumRows, [](uint64_t) { return 1.0f; });
  for (const uint32_t rows : {AneFfn::kMaximumRows, 1100u, 2 * AneFfn::kMinimumRows}) {
    const uint32_t first = two->firstStepRows(rows);
    const Forward twoSteps = forward(backend, linear, model, two.get(), chunk, rows);
    Forward halves = forward(backend, linear, model, one.get(), chunk, first);
    const Forward second = forward(backend, linear, model, one.get(), rowsFrom(backend, chunk, first), rows - first);
    halves.bits.insert(halves.bits.end(), second.bits.begin(), second.bits.end());
    halves.usable &= second.usable;
    const Forward oneStep = forward(backend, linear, model, one.get(), chunk, rows),
                  alone = forward(backend, linear, model, nullptr, chunk, rows);
    const auto [error, finite] = difference(alone, twoSteps);
    std::cout << "  " << model.name << ", " << rows << " rows in two steps: " << 100.0 * error
              << "% RMS from the GPU alone, " << 100.0 * difference(oneStep, twoSteps).first << "% from one step, "
              << twoSteps.milliseconds << " ms against " << oneStep.milliseconds << " ms\n";
    if (!halves.usable || !twoSteps.usable || !finite || !(error <= kMaximumError) || halves.bits != twoSteps.bits)
      fail(model.name + ", " + std::to_string(rows) + " rows: two steps computed other rows than their halves in " +
           "one step each, or " + std::to_string(100.0 * error) + "% RMS from the GPU alone");
  }
  // Shares that differ by the kind of command, against each share alone.
  constexpr uint32_t kSmall = 4;
  const std::unique_ptr<AneFfn> both = splitOf(backend, model, {kSmall, kAneUnits}, {AneFfn::kMinimumRows, 1024}),
                                small = splitOf(backend, model, {kSmall, 0}, kOneStep);
  for (const auto &[rows, alone] : {std::pair{700u, small.get()}, std::pair{1023u, small.get()},
                                    std::pair{AneFfn::kMaximumRows, two.get()}}) {
    const Forward expected = forward(backend, linear, model, alone, chunk, rows);
    const Forward got = forward(backend, linear, model, both.get(), chunk, rows);
    if (!expected.usable || !got.usable || expected.bits != got.bits)
      fail(model.name + ", " + std::to_string(rows) + " rows: a split of two shares computed other rows than its "
                                                     "share alone, " +
           std::to_string(100.0 * difference(expected, got).first) + "% RMS");
  }
  const auto &[ffn, hidden] = chunk;
  CommandGraph graph;
  static_cast<void>(two->begin(AneFfn::Steps::Two));
  for (int step = 0; step < 2; ++step) two->add(graph, 0, ffn, hidden[0], hidden[1], AneFfn::kMinimumRows);
  test::rejects([&] { two->add(graph, 0, ffn, hidden[0], hidden[1], AneFfn::kMinimumRows); }, "another step of a layer",
                model.name + ": a layer of two steps took a third");
  test::rejects([&] { static_cast<void>(two->commit(graph, {})); }, "did not join",
                model.name + ": a command whose step did not join was committed");
  static_cast<void>(one->begin(AneFfn::Steps::Two));
  test::rejects([&] { one->add(graph, 0, ffn, hidden[0], hidden[1], AneFfn::kMinimumRows); }, "no command of this kind",
                model.name + ": a split of one step took a command of two");
  static_cast<void>(two->begin(AneFfn::Steps::Two));
  section("pipelined: " + model.name + " commands of 2048, 1100 and 1024 rows in two steps compute what their halves "
          "do in one step each and within int8's error of the GPU alone, two shares in one program what each computes "
          "alone, and a step joins before its next and the commit");
}

// A function bound to a procedure of fewer rows leaves output rows unwritten, which verify() fails.
void misbound(MetalBackend &backend, const Model &model, const Chunk &chunk) {
  ane::ProgramInstrumentation::arm({.swappedBinding = {"ffn4096_640", "ffn4096_512"}});
  AneFfn split(backend, Linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill), model.layers,
               {kAneUnits, 0}, kOneStep, nullptr);
  test::rejects([&] { static_cast<void>(split.verify(model.layers, chunk.ffn, chunk.hidden)); },
                "split of 640 rows failed", "verify() passed a function bound to another's procedure");
  if (!split.retired() || split.splits(AneFfn::kMaximumRows)) fail("a split that failed verify() did not stop");
  section("verify: a function bound to the procedure of fewer rows fails it");
}

// Refused before anything is encoded.
void refusals(MetalBackend &backend, const Model &model, const Chunk &chunk) {
  AneFfn split(backend, Linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill), model.layers,
               {kAneUnits, 0}, kOneStep, nullptr);
  constexpr uint32_t kRows = AneFfn::kMinimumRows;
  const auto &[ffn, hidden] = chunk;
  CommandGraph graph;
  if (!split.begin(AneFfn::Steps::One)) fail("a new split does not begin a command");
  test::rejects([&] { split.add(graph, 1, ffn, hidden[0], hidden[1], kRows); }, "adds layer 1 after 0 layers",
                "the split added layer 1 first");
  split.add(graph, 0, ffn, hidden[0], hidden[1], kRows);
  split.join(graph);
  test::rejects([&] { split.add(graph, 2, ffn, hidden[1], hidden[0], kRows); }, "adds layer 2 after 1 layers",
                "the split skipped layer 1");
  const size_t encoded = graph.dispatches().size();
  const MetalBuffer shorter = backend.view(hidden[0], 0, uint64_t{kRows} * kHidden * 2 - 2);
  test::rejects([&] { split.add(graph, 1, ffn, hidden[1], shorter, kRows); }, "ANE FFN output buffer holds",
                "an output one element short was accepted");
  PrefillFfnBuffers narrow = ffn;
  narrow.normalized = backend.view(ffn.normalized, 0, uint64_t{kRows} * kHidden * 2 - 2);
  test::rejects([&] { split.add(graph, 1, narrow, hidden[1], hidden[0], kRows); }, "ANE FFN input buffer holds",
                "an input one element short was accepted");
  if (graph.dispatches().size() != encoded) fail("a refused layer encoded a dispatch");
  if (!split.begin(AneFfn::Steps::One)) fail("a split does not begin a command again");
  split.add(graph, 0, ffn, hidden[0], hidden[1], kRows);
  section("refusals: layers out of order and buffers short of the chunk's rows");
}

// Rows from loud to quiet: the ANE quantizes intermediate rows against their peak or kIntermediateFloor, whose inverse
// fp16 holds.
constexpr double kQuietRatio = 0x1p-5, kQuietError = 0x1p-8;
void quietRows(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk) {
  constexpr uint32_t kRows = AneFfn::kMaximumRows, kScales = 16;
  const std::unique_ptr<AneFfn> split = splitOf(backend, model);
  fillRows(chunk, kRows, [](uint64_t row) { return std::ldexp(1.0f, -int(row % kScales)); });
  const Forward expected = forward(backend, linear, model, nullptr, chunk, kRows);
  // The last layer's intermediate rows, which the GPU alone leaves.
  const auto *intermediate = contents<uint16_t>(chunk.ffn.intermediate);
  const auto *normalized = contents<uint16_t>(chunk.ffn.normalized);
  std::array<std::vector<double>, kScales> ratios;
  for (uint32_t row = 0; row < kRows; ++row) {
    float h = 0.0f, x = 0.0f;
    for (uint32_t c = 0; c < kIntermediate; ++c)
      h = std::max(h, std::fabs(bf16ToFloat(intermediate[uint64_t{row} * kIntermediate + c])));
    for (uint32_t c = 0; c < kHidden; ++c)
      x = std::max(x, std::fabs(bf16ToFloat(normalized[uint64_t{row} * kHidden + c])));
    ratios[row % kScales].push_back(h / x);
  }
  const Forward got = forward(backend, linear, model, split.get(), chunk, kRows);
  if (!got.usable) fail("quiet rows: unusable: " + split->reason());
  bool reached = false;
  for (uint32_t scale = 0; scale < kScales; ++scale) {
    std::ranges::nth_element(ratios[scale], ratios[scale].begin() + ratios[scale].size() / 2);
    const double ratio = ratios[scale][ratios[scale].size() / 2];
    const auto rows = [&](uint64_t row, uint64_t) { return row % kScales == scale; };
    const auto [error, finite] = difference(expected, got, rows);
    // Against the rows' inputs, which the residual stream holds at their scale.
    double difference = 0.0, input = 0.0;
    for (uint64_t i = 0; i < got.size(); ++i) {
      if (!rows(i / kHidden, 0)) continue;
      difference += (double(got[i]) - expected[i]) * (double(got[i]) - expected[i]);
      input += double(bf16ToFloat(normalized[i])) * bf16ToFloat(normalized[i]);
    }
    const double inputError = std::sqrt(difference / input);
    reached |= ratio >= 0x1p-13 && ratio <= 0x1p-11;
    std::cout << "  rows scaled by 2^-" << scale << ", intermediate peak 2^" << std::log2(ratio)
              << " of the input's: " << 100.0 * error << "% RMS from the GPU alone, 2^" << std::log2(inputError)
              << " of the input's RMS\n";
    if (!finite) fail("quiet rows: the split's output of rows scaled by 2^-" + std::to_string(scale) + " not finite");
    if (ratio >= kQuietRatio ? !(error <= kMaximumError) : !(inputError <= kQuietError))
      fail("quiet rows scaled by 2^-" + std::to_string(scale) + ": " + std::to_string(100.0 * error) +
           "% RMS from the GPU alone");
  }
  if (!reached) fail("quiet rows: no scale's intermediate peaks within 2^-13 to 2^-11 of its input's");
  section("quiet rows: all finite; intermediate rows down to 2^-5 of their input's peak within the bound, quieter "
          "ones within 2^-8 of their input");
}

// A channel of about 1e5 on every row, past fp16's range: the join applies the tokens' scales in fp32.
void massiveChannel(MetalBackend &backend, const Linear &linear, const Chunk &chunk) {
  constexpr uint32_t kRows = AneFfn::kMaximumRows, kChannel = 1234, kFirst = 4096, kCount = 4;
  static_assert(kFirst >= kIntermediate / 2 && kFirst % 64 + kCount <= 64,
                "the channels are the ANE's at share 0.5 and lie in one group of down's inputs");
  const Model model = mlxModel(backend);
  // Scales the bf16 scales and biases of `row`'s 64-input groups [first, last) of an af4g64 projection.
  const auto scale = [](const Projection &projection, uint32_t row, uint32_t first, uint32_t last, float factor) {
    auto *meta = static_cast<uint16_t *>(projection.blocks().segments.front().meta.contents());
    for (uint32_t group = first; group < last; ++group) {
      uint16_t *parameters = meta + 2 * quant_tile_index(row, group, projection.inputSize / 64);
      for (uint32_t i = 0; i < 2; ++i) parameters[i] = floatToBf16(bf16ToFloat(parameters[i]) * factor);
    }
  };
  const Projection &up = *model.layers.back().up, &down = *model.layers.back().down;
  for (uint32_t channel = kFirst; channel < kFirst + kCount; ++channel) scale(up, channel, 0, kHidden / 64, 1000.0f);
  fillRows(chunk, kRows, [](uint64_t) { return 1.0f; });
  const auto peak = [&](const Forward &forward) {
    float result = 0.0f;
    for (uint32_t row = 0; row < kRows; ++row)
      result = std::max(result, std::fabs(forward[uint64_t{row} * kHidden + kChannel]));
    return result;
  };
  // Twice, as the rest of the channel's sum takes a little of it.
  for (int pass = 0; pass < 2; ++pass)
    scale(down, kChannel, kFirst / 64, kFirst / 64 + 1,
          1e5f / peak(forward(backend, linear, model, nullptr, chunk, kRows)));
  const Forward expected = forward(backend, linear, model, nullptr, chunk, kRows);
  const std::unique_ptr<AneFfn> split = splitOf(backend, model);
  const Forward got = forward(backend, linear, model, split.get(), chunk, kRows);
  const auto [error, finite] = difference(expected, got);
  const auto [channelError, channelFinite] =
      difference(expected, got, [](uint64_t, uint64_t channel) { return channel == kChannel; });
  std::cout << "  a channel of " << peak(expected) << " at most: " << 100.0 * channelError << "% RMS from the GPU "
            << "alone, " << 100.0 * error << "% over every channel\n";
  if (!(peak(expected) >= 5e4f && peak(expected) <= 2e5f)) fail("massive channel: the channel does not reach 1e5");
  if (!got.usable || !finite || !channelFinite || !(error <= kMaximumError) || !(channelError <= kMaximumError))
    fail("massive channel: " + std::to_string(100.0 * channelError) + "% RMS from the GPU alone" +
         (got.usable ? "" : ", unusable: " + split->reason()));
  section("massive channel: a hidden channel of about 1e5 from the ANE's channels finite and within the bound");
}

// Muse Glimmer's FFNs end in a post norm: the split adds its GPU part to zeros and runs the norm after its join.
void postNormed(MetalBackend &backend, const Linear &linear) {
  using namespace gguf_reference;
  Model model = blockModel(backend, "Muse Glimmer's shape", {{{Q4K, Q4K, Q4K}, {Q4K, Q4K, Q4K}, {Q5K, Q5K, Q4K}}},
                           kMuseHidden);
  std::uniform_real_distribution<float> weight(0.5f, 1.5f);
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    model.postNorms.push_back(test::makeNormWeights(
        backend, kMuseHidden, true, [&](uint32_t) { return weight(rng); }, SPLASH_RMS_EPSILON_E8));
  if (const char *reason = AneFfn::unsupported(model.layers))
    fail(std::string("the split refuses the model: ") + reason);
  const Chunk buffers = chunk(backend, AneFfn::kMaximumRows, kMuseHidden);
  const std::unique_ptr<AneFfn> two = splitOf(backend, model), one = splitOf(backend, model, {kAneUnits, 0}, kAnyStep);
  const uint64_t planned = AneFfn::plannedBytes(model.layers, kShares, AneFfn::End::PostNorm),
                 zeros = uint64_t{AneFfn::kMaximumRows / 2} * kMuseHidden * sizeof(uint16_t),
                 allocated = two->allocatedBytes();
  if (allocated > planned || planned - allocated >= 4 * kHostPageBytes ||
      planned - AneFfn::plannedBytes(model.layers, kShares) < zeros)
    fail(model.name + ": allocated " + std::to_string(allocated) + " bytes, planned " + std::to_string(planned));
  fillRows(buffers, AneFfn::kMaximumRows, [](uint64_t) { return 1.0f; }, kMuseHidden);
  for (const uint32_t rows : {AneFfn::kMaximumRows, AneFfn::kMinimumRows, 600u, 1100u}) {
    const Forward expected = forward(backend, linear, model, nullptr, buffers, rows);
    const Forward got = forward(backend, linear, model, two.get(), buffers, rows);
    const auto [error, finite] = difference(expected, got);
    const char *steps = two->steps(rows) == AneFfn::Steps::Two ? " in two steps" : "";
    std::cout << "  " << model.name << ", " << rows << " rows" << steps << ": " << 100.0 * error
              << "% RMS from the GPU alone, " << got.milliseconds << " ms against " << expected.milliseconds << " ms\n";
    if (!got.usable || !finite || !(error <= kMaximumError))
      fail(model.name + ", " + std::to_string(rows) + " rows: " + std::to_string(100.0 * error) +
           "% RMS from the GPU alone" + (got.usable ? "" : ", unusable: " + two->reason()));
  }
  // Of a row count that no group of rows divides too: a step's tiles write whole groups, which must not reach the other's.
  for (const uint32_t kRows : {AneFfn::kMaximumRows, 1501u, 1100u, 1030u}) {
    const uint32_t first = two->firstStepRows(kRows);
    const Forward twoSteps = forward(backend, linear, model, two.get(), buffers, kRows);
    Forward halves = forward(backend, linear, model, one.get(), buffers, first);
    const Forward second =
        forward(backend, linear, model, one.get(), rowsFrom(backend, buffers, first, kMuseHidden, true), kRows - first);
    halves.bits.insert(halves.bits.end(), second.bits.begin(), second.bits.end());
    if (!twoSteps.usable || !halves.usable || !second.usable || halves.bits != twoSteps.bits)
      fail(model.name + ", " + std::to_string(kRows) + " rows: two steps computed other rows than their halves in one step each, " +
           std::to_string(100.0 * difference(halves, twoSteps).first) + "% RMS");
  }
  // Every channel on the ANE, whose part joins the rows of zeros.
  const std::unique_ptr<AneFfn> whole = splitOf(backend, model, {kIntermediate / 512, kIntermediate / 512});
  for (const uint32_t rows : {AneFfn::kMaximumRows, 600u}) {
    const Forward expected = forward(backend, linear, model, nullptr, buffers, rows);
    const Forward got = forward(backend, linear, model, whole.get(), buffers, rows);
    const auto [wholeError, finite] = difference(expected, got);
    std::cout << "  " << model.name << ", " << rows << " rows, the whole FFN: " << 100.0 * wholeError
              << "% RMS from the GPU alone, " << got.milliseconds << " ms\n";
    if (!got.usable || !finite || !(wholeError <= kMaximumError))
      fail(model.name + ", " + std::to_string(rows) + " rows of the whole FFN: " + std::to_string(100.0 * wholeError) +
           "% RMS from the GPU alone" + (got.usable ? "" : ", unusable: " + whole->reason()));
  }
  const double error = two->verify(model.layers, buffers.ffn, buffers.hidden);
  std::cout << "  " << model.name << ": verified, " << 100.0 * error
            << "% from the GPU alone on the Neural Engine's part\n";
  if (two->retired()) fail(model.name + ": verify stopped the split: " + two->reason());
  // An add of the other end is refused before it encodes anything.
  const auto &[ffn, hidden] = buffers;
  CommandGraph graph;
  static_cast<void>(one->begin(AneFfn::Steps::One));
  test::rejects([&] { one->add(graph, 0, ffn, hidden[0], hidden[1], AneFfn::kMinimumRows); }, "given none",
                model.name + ": a split of FFNs that end in a post norm added one without it");
  const Model plain = ggufModel(backend);
  const std::unique_ptr<AneFfn> residual = splitOf(backend, plain, {kAneUnits, 0}, kOneStep);
  static_cast<void>(residual->begin(AneFfn::Steps::One));
  const PostNorm post{model.postNorms[0], hidden[1]};
  test::rejects([&] { residual->add(graph, 0, ffn, hidden[0], hidden[0], AneFfn::kMinimumRows, &post); },
                "given a post norm", "a split of FFNs that end on their residual added one with a post norm");
  test::rejects([&] { one->add(graph, 0, ffn, hidden[0], hidden[1], AneFfn::kMinimumRows, &post); },
                "ANE FFN post norm of a residual into other rows",
                model.name + ": a split added a post norm onto other rows than its residual's");
  PostNorm table = post;
  table.next = ops::NextNorm{model.postNorms[1], ffn.normalized, {}, ops::LinearInput::Table16};
  test::rejects([&] { one->add(graph, 0, ffn, hidden[0], hidden[0], AneFfn::kMinimumRows, &table); },
                "next norm into a table", model.name + ": a split added a next norm into a table it does not write");
  if (!graph.empty()) fail("a refused add encoded a dispatch");
  section("post norms: " + model.name + " layers whose outputs pass a post norm, chunks of 2048, 512, 600 and 1100 "
          "rows within the bound, two steps bit for bit their halves, verify(), its planned memory, and adds of the "
          "other end refused");
}

// A release and a restore change no bit; a release while a command is encoded or in flight is refused.
void idle(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk) {
  constexpr uint32_t kRows = AneFfn::kMaximumRows;
  const std::unique_ptr<AneFfn> split = splitOf(backend, model, {kAneUnits, 0}, kOneStep);
  fillRows(chunk, kRows, [](uint64_t) { return 1.0f; });
  const Forward before = forward(backend, linear, model, split.get(), chunk, kRows);
  if (!split->release()) fail("idle: the program was not unloaded");
  const auto start = AwakeClock::now();
  split->restore();
  const double reload = millisecondsSince(start);
  const Forward after = forward(backend, linear, model, split.get(), chunk, kRows);
  std::cout << "  loaded again in " << reload << " ms\n";
  if (!before.usable || !after.usable || split->retired())
    fail("idle: unusable: " + split->reason());
  else if (after.bits != before.bits)
    fail("idle: the program loaded again computes other values");

  const auto &[ffn, hidden] = chunk;
  CommandGraph graph;
  if (!split->begin(AneFfn::Steps::One)) fail("idle: the split does not begin a command once loaded again");
  split->add(graph, 0, ffn, hidden[0], hidden[1], kRows);
  test::rejects([&] { static_cast<void>(split->release()); }, "unfinished", "a command encoded allowed a release");
  for (uint32_t layer = 1; layer < kLayers; ++layer) {
    split->join(graph);
    split->add(graph, layer, ffn, hidden[layer & 1], hidden[(layer & 1) ^ 1], kRows);
  }
  split->join(graph);
  metal::CommandTicket command = split->commit(graph, {});
  test::rejects([&] { static_cast<void>(split->release()); }, "unfinished", "a command in flight allowed a release");
  static_cast<void>(command.wait());
  test::rejects([&] { static_cast<void>(split->release()); }, "unfinished", "a command not finished allowed a release");
  if (!split->finish()) fail("idle: unusable: " + split->reason());
  if (!split->release()) fail("idle: the program was not unloaded once its command finished");
  split->restore();
  if (split->retired()) fail("idle: stopped: " + split->reason());
  section("idle: the program unloaded and loaded again computes the same values; a command encoded, in flight or "
          "not finished refuses a release");
}
// A fault stops the split within the handoff's bound without failing its command, and the GPU alone then computes what
// it does on its own.
void stops(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk,
           ane::ProgramInstrumentation::Faults faults, const std::string &what, uint32_t rows,
           std::string_view reason, std::optional<cpu::MatrixFfnInstrumentation::Faults> cpu = std::nullopt) {
  ane::ProgramInstrumentation::arm(faults);
  if (cpu) cpu::MatrixFfnInstrumentation::arm(*cpu);
  const auto split = std::make_unique<AneFfn>(
      backend, linear, model.layers, cpu ? AneFfn::Shares{kAneUnits, kAneUnits, 3} : kShares, kBothRows, nullptr);
  const Forward faulted = forward(backend, linear, model, split.get(), chunk, rows);
  const std::string label = what + ", " + std::to_string(rows) + " rows";
  if (faulted.usable) fail(label + ": the results were usable");
  if (!split->retired() || split->splits(rows)) fail(label + ": the split did not stop");
  if (split->reason().find(reason) == std::string::npos) fail(label + ": stopped for " + split->reason());
  if (!backend.healthy()) fail(label + ": the backend is unhealthy: " + backend.unhealthyReason());
  if (!(faulted.milliseconds < 4000.0))
    fail(label + ": the command took " + std::to_string(faulted.milliseconds) + " ms");
  const Forward alone = forward(backend, linear, model, nullptr, chunk, rows);
  const Forward after = forward(backend, linear, model, split.get(), chunk, rows);
  if (!after.usable || after.bits != alone.bits)
    fail(label + ": the GPU's forward after the split stopped differs from the GPU's alone");
}

// A lag at every evaluation makes the split lose on any GPU: it pauses at once and stops at the losing probe.
void loses(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk) {
  constexpr uint32_t kRows = AneFfn::kMaximumRows;
  ane_ffn::ChunkTimings timings;
  for (const uint32_t index : {0u, 1u}) {
    const uint32_t rows = index ? kRows : AneFfn::kMinimumRows;
    timings.gpu[index] = {rows, forward(backend, linear, model, nullptr, chunk, rows).milliseconds / kLayers};
  }
  double evaluation = 0.0;
  {
    AneFfn unlagged(backend, linear, model.layers, kShares, kBothRows, nullptr);
    if (!forward(backend, linear, model, &unlagged, chunk, kRows).usable) {
      fail("a slow Neural Engine: a split without the lag was unusable: " + unlagged.reason());
      return;
    }
    evaluation = unlagged.served().milliseconds / unlagged.served().evaluations;
  }
  const auto lag = std::chrono::ceil<std::chrono::milliseconds>(
      2.0 * std::chrono::duration<double, std::milli>(std::max(timings.gpu[1].milliseconds, evaluation)));
  ane::ProgramInstrumentation::arm({.lag = lag});
  const auto split = std::make_unique<AneFfn>(backend, linear, model.layers, kShares, kBothRows, nullptr);
  split->setBreaker(ane_ffn::Breaker(timings.gpu, 0.0), AwakeClock::duration::zero());
  const Forward alone = forward(backend, linear, model, nullptr, chunk, kRows);
  // The paused split, the GPU alone, the probe.
  for (uint32_t command = 1; command <= 3; ++command) {
    const bool splits = split->splits(kRows);
    const Forward got = forward(backend, linear, model, split.get(), chunk, kRows);
    const std::string label = "a slow Neural Engine, command " + std::to_string(command);
    if (!got.usable) fail(label + ": unusable: " + split->reason());
    if (splits != (command != 2) || (command == 2 && got.bits != alone.bits))
      fail(label + (splits ? ": split" : ": not split") + (got.bits == alone.bits ? "" : ", not the GPU alone's"));
    if (split->retired() != (command == 3))
      fail(label + (split->retired() ? ": the split stopped for " + split->reason() : ": the split did not stop"));
  }
  std::cout << "  a lag of " << lag.count() << " ms, the Neural Engine's own evaluation " << evaluation
            << " ms: stopped for " << split->reason() << '\n';
  if (!split->reason().starts_with("losing to the GPU alone ("))
    fail("a slow Neural Engine: stopped for " + split->reason());
  const AneFfn::Served served = split->served();
  // Each layer of a full chunk runs two evaluations.
  if (served.commands != 2 || served.evaluations != 2 * 2 * kLayers ||
      !(served.milliseconds >= 0.9 * 2 * kLayers * lag.count()))
    fail("a slow Neural Engine: served " + std::to_string(served.commands) + " commands, " +
         std::to_string(served.evaluations) + " evaluations in " + std::to_string(served.milliseconds) + " ms");
  const Forward after = forward(backend, linear, model, split.get(), chunk, kRows);
  if (!after.usable || after.bits != alone.bits)
    fail("a slow Neural Engine: the GPU's forward after the split stopped differs from the GPU's alone");
  if (split->served().commands != 2) fail("a slow Neural Engine: the stopped split counted a command");
  // The stopped split unloads its program while idle, once.
  if (!split->release()) fail("a slow Neural Engine: the stopped split did not unload its program while idle");
  split->restore();
  if (split->release()) fail("a slow Neural Engine: the stopped split loaded its program again");
}

// A command whose submission throws starts none of its evaluations, and stops the split for that alone.
void unsubmitted(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk) {
  constexpr uint32_t kRows = AneFfn::kMaximumRows;
  ane::ProgramInstrumentation::arm({.throwingEnqueue = 1});
  const std::unique_ptr<AneFfn> split = splitOf(backend, model, {kAneUnits, 0}, kOneStep);
  const auto &[ffn, hidden] = chunk;
  CommandGraph graph;
  if (!split->begin(AneFfn::Steps::One)) fail("unsubmitted: the split does not begin a command");
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    split->join(graph);
    split->add(graph, layer, ffn, hidden[layer & 1], hidden[(layer & 1) ^ 1], kRows);
  }
  split->join(graph);
  graph.add("ane_ffn_no_such_kernel", {hidden[0]}, {1, 1, 1});
  test::rejects([&] { static_cast<void>(split->commit(graph, {})); }, "ane_ffn_no_such_kernel",
                "a command of a kernel the library lacks was submitted");
  if (!split->retired() || !split->reason().starts_with("its Metal command was not submitted"))
    fail("unsubmitted: the split " + (split->retired() ? "stopped for " + split->reason() : "did not stop"));
  if (!backend.healthy()) fail("unsubmitted: the backend is unhealthy: " + backend.unhealthyReason());
  const Forward alone = forward(backend, linear, model, nullptr, chunk, kRows);
  const Forward after = forward(backend, linear, model, split.get(), chunk, kRows);
  if (!after.usable || after.bits != alone.bits)
    fail("unsubmitted: the GPU's forward after the split stopped differs from the GPU's alone");
}

// A program holds its shares' functions alone (AneFfn::programRows). A command queues every evaluation once it is
// submitted, and the ANE's client holds at most 127 (AneFfn::fits).
void programAndInFlight(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk) {
  using Steps = AneFfn::Steps;
  const auto every = [](uint32_t least, uint32_t most) {
    std::vector<uint32_t> rows;
    for (uint32_t row = least; row <= most; row += AneFfn::kProgramStep) rows.push_back(row);
    return rows;
  };
  const std::array<std::vector<uint32_t>, 2> one = AneFfn::programRows({kAneUnits, 0}),
                                             both = AneFfn::programRows({4, kAneUnits});
  if (one[0] != every(AneFfn::kMinimumRows, AneFfn::kMaximumRows) || !one[1].empty() ||
      both[0] != every(512, 1024) ||
      both[1] != every(512, 1024) ||
      AneFfn::programRows({0, kAneUnits})[0].size() || AneFfn::programRows({kAneUnits, kAneUnits}) != both)
    fail("a split's program holds other functions than those of its shares");
  if (!AneFfn::fits(64, Steps::Two) || AneFfn::fits(65, Steps::Two) || !AneFfn::fits(128, Steps::One) ||
      AneFfn::fits(129, Steps::One) || AneFfn::fits(0, Steps::One))
    fail("the evaluations in flight bound commands other than those of (layers - 1) * steps <= 127");
  const auto repeated = [&](uint32_t count) {
    std::vector<SwiGluProjections> layers;
    for (uint32_t layer = 0; layer < count; ++layer) layers.push_back(model.layers[layer % kLayers]);
    return layers;
  };
  if (!AneFfn::unsupported(repeated(129)) || AneFfn::unsupported(repeated(128)))
    fail("a split of 129 layers was taken, or one of 128 refused");
  test::rejects([&] { static_cast<void>(AneFfn(backend, linear, repeated(65), kShares, kBothRows, nullptr)); },
                "in two steps", "a split of 65 layers took commands of two steps");
  AneFfn split(backend, linear, repeated(128), {kAneUnits, 0}, kOneStep, nullptr);
  const auto &[ffn, hidden] = chunk;
  const auto command = [&](uint32_t layers) {
    CommandGraph graph;
    if (!split.begin(Steps::One)) fail("in flight: the split stopped: " + split.reason());
    for (uint32_t layer = 0; layer < layers; ++layer) {
      split.add(graph, layer, ffn, hidden[layer & 1], hidden[(layer & 1) ^ 1], AneFfn::kMinimumRows);
      split.join(graph);
    }
    static_cast<void>(split.commit(graph, {}).wait());
    return split.finish();
  };
  fillRows(chunk, AneFfn::kMinimumRows, [](uint64_t) { return 1.0f; });
  if (!command(127)) fail("in flight: a command of 127 evaluations did not complete: " + split.reason());
  test::rejects([&] { static_cast<void>(command(128)); }, "more than the Neural Engine holds in flight",
                "a command of 128 evaluations was queued");
  section("program and in flight: a split's functions are its shares' alone, two steps of 64 layers and one of 128 "
          "are the most the ANE holds in flight, and a command of 127 evaluations runs, one of 128 is refused");
}
// The CPU's share beside the Neural Engine's (Shares::cpu): the error against the GPU alone stays that of the Neural
// Engine taking the CPU's channels too, at one step and two, with a GPU part and without; two steps compute bit for bit
// what their halves do; verify() passes, which fills both outputs with NaN first; Metal allocates what is planned.
void cpuShare(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk) {
  const uint32_t units = model.intermediate / 512;
  constexpr uint32_t kCpuUnits = 3;
  if (!cpu::MatrixFfn::supported()) {
    test::rejects([&] { static_cast<void>(splitOf(backend, model, {kAneUnits, kAneUnits, kCpuUnits})); }, "no matrix units",
                  model.name + ": a CPU share was made on a Mac without matrix units");
    section("cpu: refused, no matrix units");
    return;
  }
  fillRows(chunk, AneFfn::kMaximumRows, [](uint64_t) { return 1.0f; }, model.hidden);
  const bool floatStream = !model.postNorms.empty();
  for (const uint32_t ane : {kAneUnits, units - kCpuUnits}) {
    const AneFfn::Shares shares{ane, ane, kCpuUnits};
    const std::string label = model.name + ", " + std::to_string(ane) + " units and the CPU's " +
                              std::to_string(kCpuUnits) + " of " + std::to_string(units);
    const std::unique_ptr<AneFfn> split = splitOf(backend, model, shares),
                                  one = splitOf(backend, model, {ane, 0, kCpuUnits}, kAnyStep),
                                  without = splitOf(backend, model, {ane + kCpuUnits, ane + kCpuUnits});
    const uint64_t planned = AneFfn::plannedBytes(model.layers, shares, model.end()), allocated = split->allocatedBytes();
    if (allocated > planned || planned - allocated >= 24 * kHostPageBytes)
      fail(label + ": allocated " + std::to_string(allocated) + " bytes, planned " + std::to_string(planned));
    for (const uint32_t rows : {AneFfn::kMaximumRows, AneFfn::kMinimumRows, 600u, 1100u}) {
      const Forward expected = forward(backend, linear, model, nullptr, chunk, rows);
      const Forward got = forward(backend, linear, model, split.get(), chunk, rows),
                    other = forward(backend, linear, model, without.get(), chunk, rows);
      const auto [error, finite] = difference(expected, got);
      const double otherError = difference(expected, other).first;
      std::cout << "  " << label << ", " << rows << " rows: " << 100.0 * error << "% RMS from the GPU alone, "
                << 100.0 * otherError << "% without the CPU, " << got.milliseconds << " ms against " << other.milliseconds
                << " ms\n";
      if (!got.usable || !finite || !(error <= kMaximumError) || !(error <= 1.02 * otherError))
        fail(label + ", " + std::to_string(rows) + " rows: " + std::to_string(100.0 * error) +
             "% RMS from the GPU alone against " + std::to_string(100.0 * otherError) + "% without the CPU" +
             (got.usable ? "" : ", unusable: " + split->reason()));
    }
    for (const uint32_t rows : {AneFfn::kMaximumRows, 1501u}) {
      const uint32_t first = split->firstStepRows(rows);
      const Forward twoSteps = forward(backend, linear, model, split.get(), chunk, rows);
      Forward halves = forward(backend, linear, model, one.get(), chunk, first);
      const Forward second = forward(backend, linear, model, one.get(),
                                     rowsFrom(backend, chunk, first, model.hidden, floatStream), rows - first);
      halves.bits.insert(halves.bits.end(), second.bits.begin(), second.bits.end());
      if (!twoSteps.usable || !halves.usable || !second.usable || halves.bits != twoSteps.bits)
        fail(label + ", " + std::to_string(rows) + " rows: two steps computed other rows than their halves in one step each");
    }
    const AneFfn::Served &served = split->served();
    if (!(served.cpuMilliseconds > 0.0) || served.commands != 6)
      fail(label + ": " + std::to_string(served.commands) + " commands served the CPU " +
           std::to_string(served.cpuMilliseconds) + " ms");
    static_cast<void>(split->verify(model.layers, chunk.ffn, chunk.hidden));
    if (split->retired()) fail(label + ": the split stopped: " + split->reason());
  }
  test::rejects([&] { static_cast<void>(splitOf(backend, model, {units - 1, units - 1, 2})); }, "more than there are",
                model.name + ": more units than the FFN has were shared out");
  section("cpu: " + model.name + " layers with 3 units on the CPU's matrix units, beside a GPU part and without one, in "
          "one step and two, and what it plans and serves");
}

// What this process adds to the memory in use, as macOS judges it.
uint64_t footprintBytes() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
    throw std::runtime_error("no task information");
  return info.phys_footprint;
}

// A job that outlasts the split's bound over lent memory, the CPU's or the Neural Engine's: the split stops, and does not
// park while the job runs, for its owner would write there under it; once parked nothing writes there any more.
void parksAfterLateJob(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk, AneFfn::Shares shares,
                       bool cpuJob) {
  const std::string label = std::string("park: a late job of ") + (cpuJob ? "the CPU's" : "the Neural Engine's") + " share";
  const uint64_t bytes = AneFfn::plannedBytes(model.layers, shares, model.end()) + (uint64_t{16} << 20);
  const std::vector<metal::MetalBuffer> loan{backend.allocateBuffer(
      (bytes + kHostPageBytes - 1) / kHostPageBytes * kHostPageBytes, metal::BufferStorage::Shared, "lent")};
  fillRows(chunk, AneFfn::kMaximumRows, [](uint64_t) { return 1.0f; }, model.hidden);
  // The command's last job, 1.5 s past the 2 s the command waits for it.
  constexpr auto kDelay = std::chrono::milliseconds(3500);
  constexpr uint64_t kLast = 2 * kLayers;
  if (cpuJob)
    cpu::MatrixFfnInstrumentation::arm({.delayedJob = kLast, .delay = kDelay});
  else
    ane::ProgramInstrumentation::arm({.delayedEvaluation = kLast, .delay = kDelay});
  const std::unique_ptr<AneFfn> split = splitOf(backend, model, shares, kBothRows, std::nullopt, loan);
  if (forward(backend, linear, model, split.get(), chunk, AneFfn::kMaximumRows).usable || !split->retired())
    fail(label + ": did not stop the split");
  const auto start = AwakeClock::now();
  if (split->park()) fail(label + ": the split parked under it");
  while (!split->parked() && !split->park() && millisecondsSince(start) < 6000.0)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const double waited = millisecondsSince(start);
  if (!split->parked()) fail(label + ": the split never parked");
  std::memset(loan.front().contents(), 0xa5, loan.front().sizeBytes());
  std::this_thread::sleep_for(kDelay);
  const auto *const written = static_cast<const uint8_t *>(loan.front().contents());
  if (!std::all_of(written, written + loan.front().sizeBytes(), [](uint8_t byte) { return byte == 0xa5; }))
    fail(label + ": wrote into its owner's memory");
  section(label + " keeps the lent memory until it ends (" + std::to_string(static_cast<int>(waited)) + " ms)");
}

// A split over memory lent to it, buffers of another part of the engine: it computes, bit for bit, what one over memory
// of its own does, Metal's count rises by what it keeps alone, and it writes nothing there once parked, also after the
// commands the GPU computes alone meanwhile. What its owner wrote there in between changes nothing it computes, nor
// does an owner's buffer that moved (MetalBackend::releaseMemory, restoreMemory).
void lends(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk, AneFfn::Shares shares) {
  const std::string label = "park: " + model.name + (shares.cpu ? " with a CPU share" : "") + " over lent memory";
  const std::vector<SwiGluProjections> &layers = model.layers;
  const uint64_t taken = AneFfn::plannedBytes(layers, shares, model.end()) - AneFfn::keptBytes(layers, shares);
  // Two buffers of odd pages between them, and one of too few.
  std::vector<metal::MetalBuffer> loan;
  std::vector<uint64_t> sizes;
  for (const uint64_t bytes : {taken * 5 / 8, uint64_t{3} * kHostPageBytes, taken / 2 + (uint64_t{16} << 20)}) {
    const uint64_t whole = (bytes + kHostPageBytes - 1) / kHostPageBytes * kHostPageBytes;
    loan.push_back(backend.allocateBuffer(whole, metal::BufferStorage::Shared, "lent"));
    sizes.push_back(whole);
  }
  const auto fill = [&](uint8_t value) {
    for (const metal::MetalBuffer &buffer : loan) std::memset(buffer.contents(), value, buffer.sizeBytes());
  };
  const auto filled = [&](uint8_t value) {
    return std::ranges::all_of(loan, [&](const metal::MetalBuffer &buffer) {
      const auto *const bytes = static_cast<const uint8_t *>(buffer.contents());
      return std::all_of(bytes, bytes + buffer.sizeBytes(), [&](uint8_t byte) { return byte == value; });
    });
  };
  if (!AneFfn::holds(sizes, layers, shares, model.end()) ||
      AneFfn::holds(std::span(sizes).first(2), layers, shares, model.end()))
    fail(label + ": which buffers hold the split is not told");
  // The start's timings over the loan, whose commands of the GPU's part alone join what no other unit computed: an
  // owner's bytes there, NaNs here, are no failure of the split.
  fill(0xff);
  try {
    const ane_ffn::Measurement measurement(backend, linear, layers, chunk.ffn, chunk.hidden, nullptr, shares.cpu, loan);
    static_cast<void>(ane_ffn::Measurement(measurement).time(shares.oneStep));
    fill(0xff);
    static_cast<void>(ane_ffn::Measurement(measurement).chunks({shares.oneStep, 0, shares.cpu}));
  } catch (const std::exception &error) {
    fail(label + ": its timings failed: " + error.what());
  }
  std::vector<Forward> own;
  const std::vector<uint32_t> rows{AneFfn::kMaximumRows, 1501, 600};
  fillRows(chunk, AneFfn::kMaximumRows, [](uint64_t) { return 1.0f; }, model.hidden);
  {
    const std::unique_ptr<AneFfn> split = splitOf(backend, model, shares);
    for (const uint32_t count : rows) own.push_back(forward(backend, linear, model, split.get(), chunk, count));
  }
  const Forward alone = forward(backend, linear, model, nullptr, chunk, AneFfn::kMaximumRows);
  if (alone.bits == own.front().bits) fail(label + ": the split took no part");
  fill(0xff);  // NaNs, if one is read
  const uint64_t empty = backend.memoryStats().allocatedBytes;
  const std::unique_ptr<AneFfn> split = splitOf(backend, model, shares, kBothRows, std::nullopt, loan);
  if (split->memoryBytes() || split->allocatedBytes() > AneFfn::keptBytes(layers, shares) ||
      backend.memoryStats().allocatedBytes - empty != split->allocatedBytes())
    fail(label + ": it allocated " + std::to_string(backend.memoryStats().allocatedBytes - empty) + " bytes");
  const auto computes = [&](const char *when) {
    for (size_t index = 0; index < rows.size(); ++index) {
      const Forward lent = forward(backend, linear, model, split.get(), chunk, rows[index]);
      if (!lent.usable || split->retired() || lent.bits != own[index].bits)
        fail(label + ", " + when + ", " + std::to_string(rows[index]) + " rows: other values than over its own memory: " +
             split->reason());
    }
  };
  computes("made");
  for (const bool moved : {false, true}) {
    if (!split->park()) fail(label + ": did not park");
    fill(0xa5);
    if (forward(backend, linear, model, split.get(), chunk, AneFfn::kMaximumRows).bits != alone.bits)
      fail(label + ": a parked split took part");
    if (!filled(0xa5)) fail(label + ": a parked split wrote into its owner's memory");
    if (moved)
      for (const metal::MetalBuffer &buffer : loan) {
        backend.releaseMemory(buffer);
        backend.restoreMemory(buffer);
      }
    if (!split->unpark()) fail(label + ": did not take its memory back: " + split->reason());
    computes(moved ? "with its owner's memory moved" : "back");
  }
  section(label + ": computes what it does over its own, and leaves it alone once parked");
}

// A split parked (park()) gives its surfaces and rows back, to Metal's accounting at once and to the process's
// footprint within seconds though its program ran over them (0.5 to 1.0 s on an M4 Pro, what an engine that takes other
// memory in its place has to wait out); it takes no command meanwhile, which the GPU then
// computes alone; and once unparked it computes, bit for bit, what it did before, also when the program was unloaded
// and loaded again between. A command encoded or in flight refuses a park.
void parks(MetalBackend &backend, const Linear &linear, const Model &model, const Chunk &chunk, AneFfn::Shares shares) {
  constexpr uint32_t kRows = AneFfn::kMaximumRows;
  const std::string label = "park: " + model.name + (shares.cpu ? " with a CPU share" : "");
  const uint64_t empty = backend.memoryStats().allocatedBytes;
  const std::unique_ptr<AneFfn> split = splitOf(backend, model, shares);
  if (const uint64_t made = backend.memoryStats().allocatedBytes - empty; made != split->allocatedBytes())
    fail(label + ": Metal holds " + std::to_string(made) + " bytes more, the split says " +
         std::to_string(split->allocatedBytes()));
  fillRows(chunk, kRows, [](uint64_t) { return 1.0f; }, model.hidden);
  const Forward alone = forward(backend, linear, model, nullptr, chunk, kRows),
                before = forward(backend, linear, model, split.get(), chunk, kRows);
  if (!before.usable || before.bits == alone.bits) fail(label + ": the split took no part before");
  for (const bool reloaded : {false, true}) {
    const uint64_t metal = backend.memoryStats().allocatedBytes, own = split->allocatedBytes(),
                   parked = split->memoryBytes(), footprint = footprintBytes();
    if (!split->park() || !split->parked()) fail(label + ": the split did not park");
    if (split->park()) fail(label + ": a parked split parked again");
    if (split->memoryBytes() != parked)
      fail(label + ": parked, it says it takes " + std::to_string(split->memoryBytes()) + " of its " +
           std::to_string(parked) + " bytes back");
    const uint64_t left = split->allocatedBytes();
    if (metal - backend.memoryStats().allocatedBytes + kHostPageBytes < parked || own - left != parked)
      fail(label + ": gave back " + std::to_string(metal - backend.memoryStats().allocatedBytes) + " of " +
           std::to_string(parked) + " bytes");
    // A plan that counts on turns holds what stays (AneFfn::keptBytes).
    if (const uint64_t kept = AneFfn::keptBytes(model.layers, shares); left > kept || kept > left + 8 * kHostPageBytes)
      fail(label + ": parked, it holds " + std::to_string(left) + " bytes, and plans " + std::to_string(kept));
    // The GPU goes on working meanwhile, as an engine's does.
    const auto start = AwakeClock::now();
    double gone = 0.0;
    while (gone < 3000.0 && footprintBytes() + parked / 10 * 9 > footprint) {
      static_cast<void>(forward(backend, linear, model, nullptr, chunk, AneFfn::kMinimumRows));
      gone = millisecondsSince(start);
    }
    std::cout << "  " << label << ": " << (parked >> 20) << " MiB left the footprint in " << gone << " ms, "
              << (static_cast<int64_t>(footprint) - static_cast<int64_t>(footprintBytes())) / (1 << 20) << " MiB\n";
    if (!(gone < 3000.0)) fail(label + ": the memory did not leave the footprint");
    if (split->splits(kRows) || split->begin(AneFfn::Steps::Two)) fail(label + ": a parked split takes commands");
    if (forward(backend, linear, model, split.get(), chunk, kRows).bits != alone.bits)
      fail(label + ": beside a parked split the GPU computes other values");
    if (reloaded) {
      if (!split->release()) fail(label + ": a parked split did not unload its program");
      split->restore();
    }
    const auto back = AwakeClock::now();
    if (!split->unpark()) fail(label + ": did not take its memory back: " + split->reason());
    const double taken = millisecondsSince(back);
    const Forward after = forward(backend, linear, model, split.get(), chunk, kRows);
    std::cout << "  " << label << ": back in " << taken << " ms, the first command " << after.milliseconds << " ms, "
              << before.milliseconds << " before\n";
    if (split->parked() || split->allocatedBytes() != own || split->memoryBytes() != parked)
      fail(label + ": took back other memory than it gave");
    if (!after.usable || split->retired() || after.bits != before.bits)
      fail(label + ": computes other values once back: " + split->reason());
  }
  const auto &[ffn, hidden] = chunk;
  if (model.postNorms.empty()) {
    CommandGraph graph;
    if (!split->begin(AneFfn::Steps::One)) fail(label + ": the split does not begin a command");
    split->add(graph, 0, ffn, hidden[0], hidden[1], AneFfn::kMinimumRows);
    test::rejects([&] { static_cast<void>(split->park()); }, "unfinished", label + ": a command encoded allowed a park");
    for (uint32_t layer = 1; layer < kLayers; ++layer) {
      split->join(graph);
      split->add(graph, layer, ffn, hidden[layer & 1], hidden[(layer & 1) ^ 1], AneFfn::kMinimumRows);
    }
    split->join(graph);
    metal::CommandTicket command = split->commit(graph, {});
    test::rejects([&] { static_cast<void>(split->park()); }, "unfinished", label + ": a command in flight allowed a park");
    static_cast<void>(command.wait());
    if (!split->finish()) fail(label + ": unusable: " + split->reason());
  }
  section(label + ": gives its memory back and takes it again, computing the same");
}
void parks(MetalBackend &backend) {
  using namespace gguf_reference;
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  {
    const Model mlx = mlxModel(backend);
    parks(backend, linear, mlx, chunk(backend, AneFfn::kMaximumRows), kShares);
  }
  // Muse Glimmer's FFN, whose surfaces are most of what a split of it takes.
  constexpr uint32_t kMuseIntermediate = 19968, kMuseUnits = kMuseIntermediate / 512;
  Model muse = blockModel(backend, "Muse Glimmer's FFN", {{{Q3K, IQ4NL, Q3K}, {IQ4NL, Q3K, IQ4NL}, {Q3K, Q3K, IQ4NL}}},
                          kMuseHidden, kMuseIntermediate);
  std::uniform_real_distribution<float> weight(0.5f, 1.5f);
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    muse.postNorms.push_back(test::makeNormWeights(
        backend, kMuseHidden, true, [&](uint32_t) { return weight(rng); }, SPLASH_RMS_EPSILON_E8));
  const Chunk buffers = chunk(backend, AneFfn::kMaximumRows, kMuseHidden, kMuseIntermediate);
  parks(backend, linear, muse, buffers, {kMuseUnits - 3, kMuseUnits - 3});
  if (cpu::MatrixFfn::supported()) parks(backend, linear, muse, buffers, {kMuseUnits - 8, kMuseUnits - 8, 8});
  lends(backend, linear, muse, buffers, {kMuseUnits - 3, kMuseUnits - 3});
  if (cpu::MatrixFfn::supported()) lends(backend, linear, muse, buffers, {kMuseUnits - 11, kMuseUnits - 11, 11});
  if (cpu::MatrixFfn::supported())
    for (const bool cpuJob : {true, false}) parksAfterLateJob(backend, linear, muse, buffers, {kMuseUnits - 11, kMuseUnits - 11, 11}, cpuJob);
}

// ---------------------------------------------------------------- gate
// A model's attention input projections beside its FFNs: queries, gates, keys and values, the first two of one tensor
// where they are of one format, as a GGUF's image holds them.
constexpr uint32_t kGateWidth = 1024, kGateValues = 128;
struct Mixers {
  std::vector<Projection> inputs;
  std::vector<AttentionGate> gates;
};
Mixers mixers(MetalBackend &backend, uint32_t hidden,
              const std::array<std::array<gguf_reference::Fmt, 4>, kLayers> &formats, uint32_t width = kGateWidth) {
  using namespace gguf_reference;
  Mixers result;
  for (const std::array<Fmt, 4> &layer : formats) {
    BlockWeights weights;
    uint32_t column = 0;
    const auto tensor = [&](Fmt format, uint32_t outputs) {
      std::uniform_real_distribution<float> range = scaleRange(format);
      const Packed packed = repack(format, makeNative(format, outputs, hidden, rng, [&] { return f2h(range(rng) / 32); }),
                                   outputs, hidden, nullptr);
      QuantizedSegment segment = QuantizedSegment::planes(
          format, outputs, hidden, upload(backend, packed.w0),
          kQuantFormats[format].plane1_bytes ? upload(backend, packed.w1) : MetalBuffer{}, upload(backend, packed.meta));
      segment.columnOffset = column;
      column += outputs;
      weights.segments.push_back(std::move(segment));
    };
    if (layer[0] == layer[1]) {
      tensor(layer[0], 2 * width);
    } else {
      tensor(layer[0], width);
      tensor(layer[1], width);
    }
    tensor(layer[2], kGateValues);
    tensor(layer[3], kGateValues);
    result.inputs.emplace_back(column, hidden, std::move(weights));
    result.gates.push_back(AttentionGate::of(backend, result.inputs.back(), {width, width}));
  }
  return result;
}

// A command of a chunk's two halves through every layer: its attention input projection over rows of the layer's and
// the step's own, whose packed rows are kept, the gates on the CPU where the split takes them, and its FFN, split. As
// QwenTarget::addPrefillMixer and addPrefillLayers encode them.
struct GateForward {
  std::vector<std::vector<float>> packed; // a layer's and step's, [rows][outputs]
  Forward ffn;
  std::string reason;
};
GateForward gateForward(MetalBackend &backend, const Linear &linear, const Model &model, const Mixers &attention,
                        AneFfn &split, const Chunk &chunk, std::span<const MetalBuffer> rowsOf, uint32_t rows) {
  const bool gates = split.takesGates();
  const uint32_t half = split.steps(rows) == AneFfn::Steps::Two ? split.firstStepRows(rows) : rows,
                 outputs = attention.inputs.front().outputSize;
  std::memset(chunk.hidden[0].contents(), 0, chunk.hidden[0].sizeBytes());
  std::vector<MetalBuffer> packed;
  CommandGraph graph;
  GateForward result;
  if (!split.begin(split.steps(rows))) fail("gate: the split does not begin: " + split.reason());
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    for (uint32_t first = 0; first < rows; first += half) {
      const uint32_t count = std::min(half, rows - first);
      const Chunk at = rowsFrom(backend, chunk, first, model.hidden, true);
      const MetalBuffer &normalized = rowsOf[packed.size()];
      const MetalBuffer &to = packed.emplace_back(test::sharedBuffer(backend, uint64_t{count + 64} * outputs * 2));
      // NaNs, for what nothing writes.
      std::fill_n(static_cast<uint16_t *>(to.contents()), to.sizeBytes() / 2, uint16_t{0x7fc0});
      const Projection &whole = attention.inputs[layer];
      const LinearPlan plan = linear.plan(whole, count);
      const Projection &own = gates ? split.addGate(graph, layer, normalized, count) : whole;
      linear.add(graph, {.input = normalized, .output = to, .scratch = chunk.ffn.scratch}, own, plan);
      if (gates) split.joinGate(graph, to);
      const PostNorm postNorm{model.postNorms[layer], at.hidden[1]};
      split.add(graph, layer, at.ffn, at.hidden[0], at.hidden[0], count, &postNorm);
    }
    if (half >= rows || layer + 1 == kLayers) split.join(graph);
  }
  const auto start = AwakeClock::now();
  const metal::CommandTiming timing = split.commit(graph, {}).wait();
  result.ffn.milliseconds = millisecondsSince(start);
  result.ffn.usable = split.finish(timing);
  result.ffn.float32 = true;
  result.reason = split.reason();
  const uint16_t *bits = contents<uint16_t>(chunk.hidden[0]);
  result.ffn.bits.assign(bits, bits + uint64_t{rows} * model.hidden * 2);
  for (size_t index = 0; index < packed.size(); ++index) {
    const uint32_t first = index % 2 && half < rows ? half : 0, count = std::min(half, rows - first);
    std::vector<float> &values = result.packed.emplace_back(uint64_t{count} * outputs);
    const uint16_t *from = contents<uint16_t>(packed[index]);
    for (uint64_t i = 0; i < values.size(); ++i) values[i] = bf16ToFloat(from[i]);
  }
  return result;
}

std::unique_ptr<AneFfn> gateSplit(MetalBackend &backend, const Model &model, const Mixers &attention,
                                  AneFfn::Shares shares, std::vector<metal::MetalBuffer> loan = {}) {
  return std::make_unique<AneFfn>(backend, Linear(backend.capabilities(), Int8Activations::Off, StepKind::Prefill),
                                  model.layers, shares, kBothRows, nullptr, std::nullopt, model.end(), std::move(loan),
                                  shares.gate ? std::span<const AttentionGate>(attention.gates)
                                              : std::span<const AttentionGate>{});
}

// The CPU's attention gates: of the right layer's weights and the right step's rows, in their columns alone, whose
// neighbours keep the GPU's bits; beside FFNs whose bits stay; over memory of the split's own or lent, parked between or
// not; and a stalled gate, a late one and rows that are not finite each stop the split.
void gates(MetalBackend &backend) {
  if (!cpu::MatrixFfn::supported()) {
    section("gate: refused, no matrix units");
    return;
  }
  using namespace gguf_reference;
  const Linear linear(backend.capabilities(), Int8Activations::Off, StepKind::Prefill);
  Model model = blockModel(backend, "Muse Glimmer's shape", {{{Q3K, IQ4NL, Q3K}, {IQ4NL, Q3K, IQ4NL}, {Q3K, Q3K, IQ4NL}}},
                           kMuseHidden);
  std::uniform_real_distribution<float> weight(0.5f, 1.5f);
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    model.postNorms.push_back(test::makeNormWeights(
        backend, kMuseHidden, true, [&](uint32_t) { return weight(rng); }, SPLASH_RMS_EPSILON_E8));
  // One tensor, two of two formats, and one of another format.
  const Mixers attention =
      mixers(backend, kMuseHidden, {{{Q3K, Q3K, Q4K, IQ4NL}, {IQ4NL, Q3K, Q3K, Q3K}, {IQ4NL, IQ4NL, Q3K, Q4K}}});
  const Chunk buffers = chunk(backend, AneFfn::kMaximumRows, kMuseHidden);
  fillRows(buffers, AneFfn::kMaximumRows, [](uint64_t) { return 1.0f; }, kMuseHidden);
  std::vector<MetalBuffer> rowsOf;
  std::normal_distribution<float> normal;
  for (uint32_t index = 0; index < 2 * kLayers; ++index) {
    const MetalBuffer &rows = rowsOf.emplace_back(test::sharedBuffer(backend, uint64_t{AneFfn::kMaximumRows} * kMuseHidden * 2));
    auto *values = static_cast<uint16_t *>(rows.contents());
    // Rows of their own loudness, as a gate's scales are a row's.
    for (uint64_t i = 0; i < uint64_t{AneFfn::kMaximumRows} * kMuseHidden; ++i)
      values[i] = floatToBf16(normal(rng) * (0.25f + float(i / kMuseHidden % 7)));
  }
  constexpr AneFfn::Shares kWithout{kAneUnits, kAneUnits, 3}, kWith{kAneUnits, kAneUnits, 3, kGateWidth};
  // The gate's columns against the GPU's, relative to them, and the most any value of the others lies off.
  const auto compare = [&](const GateForward &got, const GateForward &expected, const std::string &label,
                           uint32_t width = kGateWidth) {
    const uint32_t outputs = 2 * width + 2 * kGateValues;
    if (!got.ffn.usable) fail(label + ": unusable: " + got.reason);
    if (got.ffn.bits != expected.ffn.bits) fail(label + ": the FFNs beside the gates have other bits");
    for (size_t index = 0; index < got.packed.size(); ++index) {
      double error = 0, magnitude = 0;
      uint64_t others = 0;
      for (uint64_t i = 0; i < got.packed[index].size(); ++i) {
        const float a = got.packed[index][i], b = expected.packed[index][i];
        if (i % outputs / width == 1) {
          error += (double(a) - b) * (double(a) - b), magnitude += double(b) * b;
        } else {
          others += !(a == b);
        }
      }
      const double relative = std::sqrt(error / magnitude);
      const std::string where = label + ", layer " + std::to_string(index * kLayers / got.packed.size()) + ", part " +
                                std::to_string(index);
      if (!(relative > 0 && relative <= 0.02))
        fail(where + ": the CPU's gates lie " + std::to_string(100 * relative) + "% RMS from the GPU's");
      if (others) fail(where + ": " + std::to_string(others) + " values outside the gates are not the GPU's");
    }
  };
  std::vector<GateForward> expected;
  const std::vector<uint32_t> counts{AneFfn::kMaximumRows, 1501, 600, AneFfn::kMinimumRows};
  {
    const std::unique_ptr<AneFfn> without = gateSplit(backend, model, attention, kWithout);
    if (without->takesGates()) fail("gate: a split without gates takes some");
    for (const uint32_t rows : counts)
      expected.push_back(gateForward(backend, linear, model, attention, *without, buffers, rowsOf, rows));
    CommandGraph graph;
    static_cast<void>(without->begin(AneFfn::Steps::One));
    test::rejects([&] { static_cast<void>(without->addGate(graph, 0, rowsOf[0], 300)); }, "without attention gates",
                  "a split without gates was given one");
  }
  {
    const std::unique_ptr<AneFfn> split = gateSplit(backend, model, attention, kWith);
    const uint64_t planned = AneFfn::plannedBytes(model.layers, kWith, model.end()), allocated = split->allocatedBytes();
    if (allocated > planned || planned - allocated >= 32 * kHostPageBytes)
      fail("gate: allocated " + std::to_string(allocated) + " bytes, planned " + std::to_string(planned));
    for (const bool again : {false, true})
      for (size_t index = 0; index < counts.size(); ++index) {
        const GateForward got = gateForward(backend, linear, model, attention, *split, buffers, rowsOf, counts[index]);
        compare(got, expected[index], "gate, " + std::to_string(counts[index]) + " rows" + (again ? ", again" : ""));
        if (!again) std::cout << "  gate, " << counts[index] << " rows: " << got.ffn.milliseconds << " ms, "
                              << expected[index].ffn.milliseconds << " on the GPU\n";
      }
    if (!(split->served().gateMilliseconds > 0)) fail("gate: served no milliseconds of gates");
    // verify() writes rows of its own over the chunk's.
    const auto *const own = static_cast<const uint8_t *>(buffers.ffn.normalized.contents());
    const std::vector<uint8_t> kept(own, own + buffers.ffn.normalized.sizeBytes());
    const double error = split->verify(model.layers, buffers.ffn, buffers.hidden);
    std::ranges::copy(kept, static_cast<uint8_t *>(buffers.ffn.normalized.contents()));
    std::cout << "  gate: verify() found at most " << 100 * error << "%\n";
    if (!(error > 0) || split->retired()) fail("gate: verify() stopped the split: " + split->reason());
    compare(gateForward(backend, linear, model, attention, *split, buffers, rowsOf, counts[0]), expected[0], "gate, verified");
    CommandGraph graph;
    static_cast<void>(split->begin(AneFfn::Steps::One));
    static_cast<void>(split->addGate(graph, 0, rowsOf[0], 300));
    test::rejects([&] { static_cast<void>(split->addGate(graph, 0, rowsOf[0], 300)); }, "before it joined",
                  "two gates were added at once");
    test::rejects([&] { static_cast<void>(split->park()); }, "parked while", "a split was parked with a gate not joined");
    test::rejects([&] { static_cast<void>(split->commit(graph, {})); }, "did not join", "a gate not joined was committed");
  }
  section("gate: the CPU's gates beside the GPU's queries, keys and values, in one step and two, twice, and verify()");
  // One unit, an odd count of them, and Muse Glimmer's own eight, whose rows come in descending units. No gate is
  // Q4_K: random scales and minima give its rows peaks of 18 times their RMS, which their one int8 scale rounds by 4%.
  for (const uint32_t width : {512u, 1536u, 4096u}) {
    const Mixers wide = mixers(backend, kMuseHidden, {{{Q3K, Q3K, Q4K, IQ4NL}, {IQ4NL, IQ4NL, Q3K, Q3K}, {IQ4NL, Q3K, Q3K, Q4K}}},
                               width);
    const std::unique_ptr<AneFfn> without = gateSplit(backend, model, wide, kWithout),
                                  split = gateSplit(backend, model, wide, {kAneUnits, kAneUnits, 3, width});
    const GateForward reference = gateForward(backend, linear, model, wide, *without, buffers, rowsOf, AneFfn::kMaximumRows);
    compare(gateForward(backend, linear, model, wide, *split, buffers, rowsOf, AneFfn::kMaximumRows), reference,
            "gate of " + std::to_string(width), width);
  }
  section("gate: gates of 512, 1536 and 4096 outputs");
  // Over lent memory, parked and back.
  {
    const uint64_t bytes = AneFfn::plannedBytes(model.layers, kWith, model.end()) + (uint64_t{16} << 20);
    const std::vector<metal::MetalBuffer> loan{backend.allocateBuffer(
        (bytes + kHostPageBytes - 1) / kHostPageBytes * kHostPageBytes, metal::BufferStorage::Shared, "lent")};
    std::memset(loan.front().contents(), 0xff, loan.front().sizeBytes());
    const std::unique_ptr<AneFfn> split = gateSplit(backend, model, attention, kWith, loan);
    if (split->allocatedBytes() > AneFfn::keptBytes(model.layers, kWith))
      fail("gate: over lent memory it allocated " + std::to_string(split->allocatedBytes()) + " bytes");
    compare(gateForward(backend, linear, model, attention, *split, buffers, rowsOf, counts[0]), expected[0], "gate, lent");
    if (!split->park()) fail("gate: did not park");
    std::memset(loan.front().contents(), 0xa5, loan.front().sizeBytes());
    if (!split->unpark()) fail("gate: did not take its memory back: " + split->reason());
    compare(gateForward(backend, linear, model, attention, *split, buffers, rowsOf, counts[0]), expected[0], "gate, back");
    section("gate: over lent memory, and after its owner had it back");
    // A late gate keeps the lent memory until it ends. The command gives up on it after 2 s, and after 2 more on the
    // CPU's FFN job behind it: it ends 1.5 s past both.
    constexpr auto kDelay = std::chrono::milliseconds(5500);
    cpu::MatrixFfnInstrumentation::arm({.delayedProduct = 2 * kLayers, .delay = kDelay});
    const std::unique_ptr<AneFfn> late = gateSplit(backend, model, attention, kWith, loan);
    if (gateForward(backend, linear, model, attention, *late, buffers, rowsOf, counts[0]).ffn.usable || !late->retired())
      fail("gate: a late gate did not stop the split");
    const auto start = AwakeClock::now();
    if (late->park()) fail("gate: the split parked under a late gate");
    while (!late->parked() && !late->park() && millisecondsSince(start) < 6000.0)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (!late->parked()) fail("gate: the split of a late gate never parked");
    std::memset(loan.front().contents(), 0xa5, loan.front().sizeBytes());
    std::this_thread::sleep_for(kDelay);
    const auto *const written = static_cast<const uint8_t *>(loan.front().contents());
    if (!std::all_of(written, written + loan.front().sizeBytes(), [](uint8_t byte) { return byte == 0xa5; }))
      fail("gate: a late gate wrote into its owner's memory");
    section("gate: a late gate stops the split, and keeps the lent memory until it ends");
  }
  // Faults.
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    for (const uint32_t rows : {AneFfn::kMinimumRows, AneFfn::kMaximumRows}) {
      const uint64_t at = (rows >= 2 * AneFfn::kMinimumRows ? 2 : 1) * layer + 1;
      cpu::MatrixFfnInstrumentation::arm({.stalledProduct = at});
      const std::unique_ptr<AneFfn> split = gateSplit(backend, model, attention, kWith);
      const GateForward got = gateForward(backend, linear, model, attention, *split, buffers, rowsOf, rows);
      if (got.ffn.usable || !split->retired() || got.reason.find("the CPU's attention gate") == std::string::npos)
        fail("gate: a stalled gate at layer " + std::to_string(layer) + " of " + std::to_string(rows) +
             " rows: " + (got.ffn.usable ? "usable" : got.reason));
    }
  {
    cpu::MatrixFfnInstrumentation::arm({.stalledProduct = 1});
    const std::unique_ptr<AneFfn> split = gateSplit(backend, model, attention, kWith);
    test::rejects([&] { static_cast<void>(split->verify(model.layers, buffers.ffn, buffers.hidden)); }, "attention gate of layer 0",
                  "gate: verify() passed a split whose gate stalls");
    if (!split->retired()) fail("gate: verify() of a gate that stalls did not stop the split");
  }
  // An infinity, and NaNs of either sign, which no maximum shows.
  for (const uint16_t bits : {0x7f80, 0x7fc0, 0xffc0}) {
    const std::unique_ptr<AneFfn> split = gateSplit(backend, model, attention, kWith);
    auto *const value = static_cast<uint16_t *>(rowsOf[2].contents()) + uint64_t{17} * kMuseHidden + 5;
    const uint16_t kept = std::exchange(*value, bits);
    const GateForward got = gateForward(backend, linear, model, attention, *split, buffers, rowsOf, AneFfn::kMaximumRows);
    *value = kept;
    if (got.ffn.usable || got.reason.find("not finite") == std::string::npos)
      fail("gate: a row of " + std::to_string(bits) + ", not finite: " + (got.ffn.usable ? std::string("usable") : got.reason));
  }
  section("gate: a stalled gate at each layer, in one step and two and in verify(), and a row not finite stop the split");
  const auto refused = [&](AneFfn::Shares shares, std::span<const AttentionGate> of, const char *why, const char *what) {
    test::rejects([&] {
      AneFfn(backend, linear, model.layers, shares, kBothRows, nullptr, std::nullopt, model.end(), {}, of);
    }, why, what);
  };
  refused({kAneUnits, kAneUnits, 0, kGateWidth}, attention.gates, "beside a share", "gates without a CPU share were taken");
  refused({kAneUnits, kAneUnits, 3, kGateWidth}, std::span(attention.gates).first(2), "one a layer", "too few gates were taken");
  refused({kAneUnits, kAneUnits, 3, kGateWidth - 128}, attention.gates, "whole units", "gates of part of a unit were taken");
  refused({kAneUnits, kAneUnits, 3, kGateWidth / 2}, attention.gates, "does not take", "gates of other widths were taken");
  section("gate: refusals");
}

void split(MetalBackend &backend) {
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  const Model mlx = mlxModel(backend), gguf = ggufModel(backend);
  takes(mlx, gguf);
  keys(backend.capabilities(), mlx, gguf);
  const Chunk buffers = chunk(backend, AneFfn::kMaximumRows);
  split(backend, linear, mlx, buffers);
  split(backend, linear, gguf, buffers);
  pipelined(backend, linear, mlx, buffers);
  pipelined(backend, linear, gguf, buffers);
  programAndInFlight(backend, linear, mlx, buffers);
  misbound(backend, mlx, buffers);
  refusals(backend, mlx, buffers);
  quietRows(backend, linear, mlx, buffers);
  massiveChannel(backend, linear, buffers);
  postNormed(backend, linear);
  idle(backend, linear, mlx, buffers);
  fillRows(buffers, AneFfn::kMaximumRows, [](uint64_t) { return 1.0f; });
  stops(backend, linear, mlx, buffers, {.poisonedEvaluation = 3}, "an infinity in layer 1's output",
        AneFfn::kMaximumRows, "not finite");
  section("stops: an infinity in the ANE's output stops the split");
}

// The CPU's share on the MLX and the GGUF model, and on Muse Glimmer's shape with its post norms; and a stalled, a late
// and an infinite job of it, and the Neural Engine's faults beside one, which each stop the split (stops()).
void cpuShare(MetalBackend &backend) {
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  const Model model = mlxModel(backend);
  const Chunk buffers = chunk(backend, AneFfn::kMaximumRows);
  cpuShare(backend, linear, model, buffers);
  cpuShare(backend, linear, ggufModel(backend), buffers);
  {
    using namespace gguf_reference;
    Model muse = blockModel(backend, "Muse Glimmer's shape", {{{Q3K, IQ4NL, Q3K}, {IQ4NL, Q3K, IQ4NL}, {Q3K, Q3K, IQ4NL}}},
                            kMuseHidden);
    std::uniform_real_distribution<float> weight(0.5f, 1.5f);
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      muse.postNorms.push_back(test::makeNormWeights(
          backend, kMuseHidden, true, [&](uint32_t) { return weight(rng); }, SPLASH_RMS_EPSILON_E8));
    cpuShare(backend, linear, muse, chunk(backend, AneFfn::kMaximumRows, kMuseHidden));
  }
  fillRows(buffers, AneFfn::kMaximumRows, [](uint64_t) { return 1.0f; });
  // The same of a job of the CPU's share, and the Neural Engine's faults beside one.
  if (cpu::MatrixFfn::supported()) {
    using CpuFaults = cpu::MatrixFfnInstrumentation::Faults;
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (const uint32_t count : {AneFfn::kMinimumRows, AneFfn::kMaximumRows}) {
        const uint64_t at = (count >= 2 * AneFfn::kMinimumRows ? 2 : 1) * layer + 1;
        const std::string where = " at layer " + std::to_string(layer);
        stops(backend, linear, model, buffers, {}, "a stalled CPU job" + where, count, "the CPU's share: an evaluation did not",
              CpuFaults{.stalledJob = at});
        stops(backend, linear, model, buffers, {}, "a late CPU job" + where, count, "the CPU's share: an evaluation did not",
              CpuFaults{.delayedJob = at, .delay = std::chrono::milliseconds(3000)});
        stops(backend, linear, model, buffers, {}, "an infinite CPU output" + where, count, "not finite",
              CpuFaults{.poisonedJob = at});
        stops(backend, linear, model, buffers, {.failingEvaluation = at}, "a failed evaluation beside the CPU" + where,
              count, "an evaluation failed", CpuFaults{});
        stops(backend, linear, model, buffers, {.stalledEvaluation = at}, "a stalled evaluation beside the CPU" + where,
              count, "did not", CpuFaults{});
      }
    section("faults: a stalled, a late and an infinite job of the CPU's share, and a failed and a stalled evaluation "
            "beside it, at each layer of chunks of 256 and 1024 rows");
  }
}

// ---------------------------------------------------------------- steps
// Commands of more than two steps (Shares::steps), over 48 layers of Muse Glimmer's shape: 192 evaluations of four, more
// than the ANE's client holds. Each layer reads the norm of its step's fp32 stream, which the layer before added to, as
// the target's do, so that a step that joins after its next layer read its rows, or reads another layer's weights,
// computes other rows. Every step computes, bit for bit, what its rows do as a command of one step. The join of a
// layer writes the norm the next one reads (PostNorm::next); as passes of their own the two norms round some rows' last
// bit otherwise (normalization_metal_test.mm bounds each), which 48 layers carry on: kApart bounds that.
constexpr uint32_t kSteppedLayers = 48, kFourSteps = 4;
constexpr double kApart = 0.01;
struct Stepped {
  const Model model;
  const ops::NormWeights norm;
  const Chunk chunk;
  std::vector<uint32_t> given; // the fp32 stream each command starts from
  std::vector<SwiGluProjections> layers;
};
struct SteppedOutput {
  std::vector<uint32_t> bits;
  bool usable = false;
};
// The rows [first, first + rows) of the stream through every layer, `split`'s command, its steps' rows `at` 1,024 apart.
// `inJoins`: each layer's norm but the first's is written by the join of the layer before.
SteppedOutput stepped(MetalBackend &backend, const Stepped &of, AneFfn &split, uint32_t first, uint32_t rows,
                      bool inJoins, const std::function<void()> &inFlight = {},
                      bool followed = false) {
  CommandGraph graph;
  const uint32_t width = of.model.hidden, count = split.stepCount(rows), each = split.firstStepRows(rows);
  if (!split.splits(rows) || !split.begin(split.steps(rows), std::max(count, 2U), followed, rows)) return {};
  struct Step {
    uint32_t rows;
    Chunk at;
  };
  std::vector<Step> steps;
  auto *const stream = static_cast<uint32_t *>(of.chunk.hidden[0].contents());
  for (uint32_t step = 0; step < count; ++step) {
    const uint32_t begin = step * each, taken = std::min(each, rows - begin);
    std::copy_n(of.given.data() + uint64_t{first + begin} * width, uint64_t{taken} * width,
                stream + uint64_t{step} * AneFfn::kStepRows * width);
    steps.push_back({taken, rowsFrom(backend, of.chunk, step * AneFfn::kStepRows, width, true)});
  }
  const auto layers = static_cast<uint32_t>(of.layers.size());
  for (uint32_t layer = 0; layer < layers; ++layer) {
    for (const auto &[taken, at] : steps) {
      if (!layer || !inJoins)
        Normalization::addRms(graph, {at.hidden[0], ops::FloatOutput::Float32}, of.norm, at.ffn.normalized, width, taken);
      // One sublayer output for all of a command's steps, as a server's arena has (TargetRows::sharesOutputs): what a
      // step leaves there before its join is the next step's to write over.
      PostNorm postNorm{of.model.postNorms[layer % kLayers], steps.front().at.hidden[1]};
      if (inJoins && layer + 1 < layers) postNorm.next = ops::NextNorm{of.norm, at.ffn.normalized};
      split.add(graph, layer, at.ffn, at.hidden[0], at.hidden[0], taken, &postNorm);
      if (count == 1) split.join(graph);
    }
  }
  for (uint32_t left = count - 1; left; --left) split.join(graph);
  metal::CommandTicket ticket = split.commit(graph, {});
  if (inFlight) inFlight();
  const metal::CommandTiming timing = ticket.wait();
  SteppedOutput result{{}, split.finish(timing)};
  for (uint32_t step = 0; step < count; ++step) {
    const uint32_t *const out = stream + uint64_t{step} * AneFfn::kStepRows * width;
    result.bits.insert(result.bits.end(), out, out + uint64_t{steps[step].rows} * width);
  }
  return result;
}

// In one place for good: the layers point into the model's projections.
std::unique_ptr<const Stepped> steppedModel(MetalBackend &backend, uint32_t count = kSteppedLayers) {
  using namespace gguf_reference;
  Model muse = blockModel(backend, "Muse Glimmer's shape", {{{Q3K, IQ4NL, Q3K}, {IQ4NL, Q3K, IQ4NL}, {Q3K, Q3K, IQ4NL}}},
                          kMuseHidden);
  std::uniform_real_distribution<float> weight(0.5f, 1.5f);
  const auto norm = [&](double epsilon) {
    return test::makeNormWeights(backend, kMuseHidden, true, [&](uint32_t) { return weight(rng); }, epsilon);
  };
  for (uint32_t layer = 0; layer < kLayers; ++layer) muse.postNorms.push_back(norm(SPLASH_RMS_EPSILON_E8));
  constexpr uint32_t kRows = kFourSteps * AneFfn::kStepRows;
  std::vector<SwiGluProjections> layers;
  for (uint32_t layer = 0; layer < count; ++layer) layers.push_back(muse.layers[layer % kLayers]);
  std::vector<uint32_t> given(uint64_t{kRows} * kMuseHidden);
  std::normal_distribution<float> normal;
  for (uint32_t &value : given) value = std::bit_cast<uint32_t>(normal(rng));
  return std::unique_ptr<const Stepped>(new Stepped{std::move(muse), norm(SPLASH_RMS_EPSILON_E5),
                                                    chunk(backend, kRows, kMuseHidden), std::move(given),
                                                    std::move(layers)});
}

// The rows [first, first + rows) through every layer on the GPU alone, in steps of 1,024.
std::vector<uint32_t> steppedAlone(MetalBackend &backend, const Linear &linear, const Stepped &of, uint32_t rows) {
  std::vector<uint32_t> bits;
  const uint32_t width = of.model.hidden;
  auto *const stream = static_cast<uint32_t *>(of.chunk.hidden[0].contents());
  for (uint32_t first = 0; first < rows; first += AneFfn::kStepRows) {
    const uint32_t taken = std::min(AneFfn::kStepRows, rows - first);
    std::copy_n(of.given.data() + uint64_t{first} * width, uint64_t{taken} * width, stream);
    const Chunk at = rowsFrom(backend, of.chunk, 0, width, true);
    CommandGraph graph;
    for (uint32_t layer = 0; layer < of.layers.size(); ++layer) {
      Normalization::addRms(graph, {at.hidden[0], ops::FloatOutput::Float32}, of.norm, at.ffn.normalized, width, taken);
      linear.addGateUp(graph, of.layers[layer], at.ffn, taken);
      linear.addProjection(graph, at.ffn.intermediate, *of.layers[layer].down, at.hidden[1], taken, at.ffn.scratch);
      Normalization::addRmsResidual(graph, at.hidden[1], of.model.postNorms[layer % kLayers], at.hidden[0], width, taken);
    }
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    bits.insert(bits.end(), stream, stream + uint64_t{taken} * width);
  }
  return bits;
}

// How far the stream `got` lies from `expected`, RMS as a part of it; infinite for other sizes and values not finite.
double streamApart(std::span<const uint32_t> expected, std::span<const uint32_t> got) {
  if (expected.size() != got.size() || got.empty()) return INFINITY;
  double error = 0, square = 0;
  for (size_t index = 0; index < got.size(); ++index) {
    const double value = std::bit_cast<float>(expected[index]), off = std::bit_cast<float>(got[index]) - value;
    error += off * off, square += value * value;
  }
  const double by = std::sqrt(error / square);
  return std::isfinite(by) ? by : INFINITY;
}

// AneFfn::takeLayers: commands of two steps or more through a program a layer, whose weights are constants. They compute
// what the weights fed in do, as near to the GPU alone, whatever the shares; one step goes on being fed; a command given
// up, a parked, released or failed split and a layer that does not load leave the next command right. `staged`: of a
// split with short commands' shares alone, whose commands go through every, no, or some of the layers' programs.
void layerPrograms(MetalBackend &backend, bool staged) {
  using ops::AneLayers;
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  constexpr uint32_t kCount = 6, kRows = kFourSteps * AneFfn::kStepRows;
  const std::unique_ptr<const Stepped> model = steppedModel(backend, kCount);
  const Stepped &of = *model;
  const uint32_t some = cpu::MatrixFfn::supported() ? 3 : 0, units = AneFfn::units(of.layers);
  const test::TemporaryDirectory cache("splash-ane-ffn-layers");
  // The service keeps its compiled copies, 2.3 GB of these, after their files are gone.
  const struct Cleared final {
    const std::filesystem::path &path;
    ~Cleared() {
      try {
        static_cast<void>(AneLayers::clear(path, ane::Program::Limits{std::chrono::seconds(120), {}}));
      } catch (const std::exception &error) {
        std::cout << "  the test's compiled layers stay: " << error.what() << '\n';
      }
    }
  } cleared{cache.path()};
  const auto layersOf = [](std::span<const SwiGluProjections> given) {
    std::vector<AneLayers::Layer> layers;
    for (const SwiGluProjections &layer : given) layers.push_back({layer.gate, layer.up, layer.down, nullptr});
    return layers;
  };
  const auto programs = [&](uint32_t share) {
    auto made = std::make_unique<AneLayers>(backend, layersOf(of.layers), AneLayers::Options{share * 512}, "a model", cache.path(),
                                            ane::Program::Limits{std::chrono::seconds(120), {}});
    for (uint32_t layer = 0; layer < kCount; ++layer)
      if (!made->kept(layer)) made->build(layer);
    return made;
  };
  const auto make = [&](uint32_t share, uint32_t cpu) {
    return std::make_unique<AneFfn>(backend, linear, of.layers, AneFfn::Shares{.oneStep = share, .twoSteps = share, .cpu = cpu, .steps = kFourSteps},
                                    AneFfn::Rows{AneFfn::kShortStep, 2 * AneFfn::kShortStep + 1}, nullptr, std::nullopt,
                                    AneFfn::End::PostNorm);
  };
  if (staged) {
    const uint32_t most = units - some;
    AneFfn::Shares shares{.oneStep = most, .twoSteps = most, .cpu = some, .steps = kFourSteps};
    shares.stages = {{{AneFfn::kShortRows, most - 8, 3}, {3 * AneFfn::kStepRows, most - 5}}};
    AneFfn split(backend, linear, of.layers, shares, {AneFfn::kShortStep, AneFfn::kLeastStagedRows}, nullptr, std::nullopt,
                 AneFfn::End::PostNorm);
    std::map<uint32_t, std::vector<uint32_t>> alone;
    std::map<std::pair<bool, uint32_t>, std::vector<uint32_t>> kept;
    const auto run = [&](bool own, uint32_t count) {
      if (!alone.contains(count)) alone[count] = steppedAlone(backend, linear, of, count);
      static_cast<void>(ane::ProgramInstrumentation::takeQueued());
      const SteppedOutput ran = stepped(backend, of, split, 0, count, true);
      uint64_t products = 0;
      for (const auto &[function, times] : ane::ProgramInstrumentation::takeQueued())
        if (function.starts_with("gu")) products += times;
      const double by = streamApart(alone.at(count), ran.bits);
      const std::string what = "staged: " + std::to_string(count) + " rows" + (own ? " through the layers' programs" : "");
      const auto [first, isNew] = kept.try_emplace({own, count}, ran.bits);
      if (isNew) std::cout << "  " << what << ": " << 100 * by << "% RMS from the GPU alone\n";
      if (!ran.usable || !(by < .05))
        fail(what + ": " + std::to_string(100 * by) + "% RMS from the GPU alone" + (ran.usable ? "" : ", unusable: " + split.reason()));
      if (products != (own ? kCount * split.stepCount(count) : 0)) fail(what + ": ran " + std::to_string(products) + " products of the layers' programs");
      if (ran.bits != first->second) fail(what + ": other values than before");
    };
    constexpr std::array<uint32_t, 7> kSizes{AneFfn::kLeastStagedRows, 470, 551, 1032, 1532, 2049, 3072};
    for (const uint32_t count : kSizes) run(false, count);
    split.takeLayers(of.layers, programs(most), 2, 2);
    for (int time = 0; time < 2; ++time)
      for (const uint32_t count : kSizes) run(true, count);
    run(true, kRows);
    // Programs that leave the GPU a part need its rows of every step a command takes.
    AneFfn other(backend, linear, of.layers, shares, {AneFfn::kShortStep, AneFfn::kLeastStagedRows}, nullptr, std::nullopt,
                 AneFfn::End::PostNorm);
    test::rejects([&] { other.takeLayers(of.layers, programs(most - 1)); }, "holds no rows for",
                  "staged: programs with a GPU part were taken without its rows");
    AneFfn whole(backend, linear, of.layers, {.oneStep = most, .twoSteps = most, .cpu = some, .steps = kFourSteps},
                 {AneFfn::kShortStep, 2 * AneFfn::kShortStep}, nullptr, std::nullopt, AneFfn::End::PostNorm);
    test::rejects([&] { whole.takeLayers(of.layers, programs(most - 1)); }, "holds no rows for",
                  "staged: programs with a GPU part were taken by a split whose GPU has none");
    section("staged: short commands' shares, fed in and through the layers' programs, compute what the GPU alone does, "
            "again and again");
    return;
  }
  const auto apart = streamApart;
  const std::vector<uint32_t> all = steppedAlone(backend, linear, of, kRows);
  const auto alone = [&](uint32_t rows) { return std::vector<uint32_t>(all.begin(), all.begin() + uint64_t{rows} * kMuseHidden); };
  // A share that leaves the GPU a part; the whole of it, whose steps wait for the Neural Engine throughout; and that
  // without the CPU, whose down product reads its rows in two surfaces.
  for (const auto &[share, cpu] : {std::pair{kAneUnits, some}, std::pair{units - some, some}, std::pair{units, 0u}}) {
    const std::string label = "layers: " + std::to_string(share) + " units beside " + std::to_string(cpu);
    const std::unique_ptr<AneFfn> split = make(share, cpu);
    const SteppedOutput oneStep = stepped(backend, of, *split, 0, 400, true);
    std::vector<SteppedOutput> fed;
    const std::array<uint32_t, 7> sizes{kRows, 3100, 2049, 2048, 700, 1532, 1032};
    for (const uint32_t rows : sizes) {
      fed.push_back(stepped(backend, of, *split, 0, rows, true));
      if (const double by = apart(alone(rows), fed.back().bits); !fed.back().usable || !(by < .1))
        fail(label + ": " + std::to_string(rows) + " rows fed in are " + std::to_string(100 * by) + "% RMS from the GPU alone" + (fed.back().usable ? "" : ", unusable: " + split->reason()));
    }
    const uint64_t before = split->allocatedBytes(), planned = AneFfn::layersBytes(of.layers, programs(share)->source(), {.oneStep = share, .twoSteps = share, .cpu = cpu, .steps = kFourSteps});
    split->takeLayers(of.layers, programs(share), 2, 2);
    // Metal rounds a small buffer to less than a page.
    const uint64_t taken = split->allocatedBytes() - before;
    test::require(taken <= planned && planned - taken < 256 * 1024, label + ": the programs' buffers take " + std::to_string(split->allocatedBytes() - before) +
                                                           " bytes, not the " + std::to_string(planned) + " a memory plan counts");
    // Its steps lie in the staging sets, as far as those have room.
    const uint64_t apartFrom = AneFfn::layersBytes(of.layers, programs(share)->source(), {.cpu = cpu, .steps = kFourSteps});
    std::cout << "  " << label << ": the programs' buffers add " << taken / 1024 << " KB, " << apartFrom / 1024 << " KB in memory of their own\n";
    if (taken * 2 > apartFrom) fail(label + ": the programs' steps do not lie in the staging sets");
    const uint64_t held = split->allocatedBytes();
    std::vector<uint32_t> whole;
    for (int time = 0; time < 2; ++time)
      for (size_t index = 0; index < sizes.size(); ++index) {
        const uint32_t rows = sizes[index];
        static_cast<void>(ane::ProgramInstrumentation::takeQueued());
        const SteppedOutput got = stepped(backend, of, *split, 0, rows, true);
        // Each step on the least function that holds its rows, whose time it takes.
        {
          static const std::map<uint32_t, std::map<std::string, uint64_t>> kSteps{
              {4096, {{"", 4}}}, {3100, {{"", 3}, {"_256", 1}}}, {2049, {{"_768", 3}}}, {2048, {{"", 2}}}, {700, {{"_512", 1}, {"_256", 1}}}, {1532, {{"_768", 2}}}, {1032, {{"_768", 1}, {"_512", 1}}}};
          std::map<std::string, uint64_t> expected;
          for (const auto &[size, steps] : kSteps.at(rows))
            for (const char *const product : {"gu", "dn"}) expected[product + size] = steps * kCount;
          const std::map<std::string, uint64_t> queued = ane::ProgramInstrumentation::takeQueued();
          std::string text;
          for (const auto &[function, times] : queued) text += ' ' + function + " x" + std::to_string(times);
          if (queued != expected) fail(label + ": " + std::to_string(rows) + " rows ran" + text);
        }
        const double own = apart(alone(rows), got.bits), before = apart(alone(rows), fed[index].bits);
        if (!time) std::cout << "  " << label << ", " << rows << " rows: " << 100 * own << "% RMS from the GPU alone, " << 100 * before << "% fed in\n";
        if (!got.usable || !split->throughLayers() || !(own <= 1.25 * before) || got.bits == fed[index].bits)
          fail(label + ": " + std::to_string(rows) + " rows are " + std::to_string(100 * own) + "% RMS from the GPU alone, " +
               std::to_string(100 * before) + "% fed in" + (got.usable ? "" : ", unusable"));
        if (index) continue;
        if (time && got.bits != whole) fail(label + ": the same command computed other values");
        whole = got.bits;
      }
    if (stepped(backend, of, *split, 0, 400, true).bits != oneStep.bits || split->throughLayers())
      fail(label + ": a command of one step changed");
    const auto right = [&](const std::string &after) {
      const SteppedOutput got = stepped(backend, of, *split, 0, kRows, true);
      if (!got.usable || !split->throughLayers() || got.bits != whole) fail(label + ": other values after " + after);
    };
    const auto timed = [&](const std::function<void()> &meanwhile, SteppedOutput &got) {
      const auto start = AwakeClock::now();
      got = stepped(backend, of, *split, 0, kRows, true, meanwhile);
      return std::chrono::duration<double>(AwakeClock::now() - start).count();
    };
    SteppedOutput got;
    double whole_s = INFINITY;
    for (int time = 0; time < 3; ++time) whole_s = std::min(whole_s, timed({}, got));
    // The first layers' programs are loaded for a command that follows, and for none if none does.
    const auto loads = [&](uint32_t least, uint32_t most, const std::string &after) {
      for (int wait = 0; wait < 2000 && split->loadedLayers() != least; ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      if (const uint32_t now = split->loadedLayers(); now < least || now > most)
        fail(label + ": " + std::to_string(now) + " layers' programs are loaded after " + after);
    };
    loads(0, 0, "a prompt's last command");
    static_cast<void>(stepped(backend, of, *split, 0, kRows, true, {}, true));
    loads(2, 2, "a command that another follows");
    right("a command that announced it");
    for (const double part : {0.0, 0.3, 0.75}) {
      bool given = false;
      const double took = timed([&] {
        std::this_thread::sleep_for(std::chrono::duration<double>(part * whole_s));
        given = split->giveUp();
      }, got);
      std::cout << "  " << label << ", given up at " << part << ": " << 1000 * took << " ms of " << 1000 * whole_s << '\n';
      if (part == 0.0 && took > 0.7 * whole_s) fail(label + ": a command given up at once ran on");
      // Of its 24 steps the GPU holds a few ahead: none may be left to it near the end.
      if (!given && part < 0.5) fail(label + ": a command with steps left was not given up");
      if (!got.usable || split->gaveUp() != given) fail(label + ": a command given up stopped the split: " + split->reason());
      right("a command given up at " + std::to_string(part));
    }
    // Commands of fewer steps than they are to take go on being fed, between ones that go through them, and let go of
    // what a command before loaded for one that did not come.
    {
      const std::unique_ptr<AneFfn> mixed = make(share, cpu);
      mixed->takeLayers(of.layers, programs(share), 2, 4);
      const auto runs = [&](size_t index, bool through, bool followed, const std::string &when) {
        const SteppedOutput ran = stepped(backend, of, *mixed, 0, sizes[index], true, {}, followed);
        const std::vector<uint32_t> &expected = through ? whole : fed[index].bits;
        if (!ran.usable || mixed->throughLayers() != through || mixed->layersTake(sizes[index]) != through || ran.bits != expected)
          fail(label + ", four steps or more: " + std::to_string(sizes[index]) + " rows " + when + (mixed->throughLayers() ? " went through the layers" : " were fed") +
               (ran.bits == expected ? "" : ", other values"));
      };
      for (int time = 0; time < 2; ++time) {
        runs(4, false, false, "first");
        runs(0, true, true, "after a short one");
        runs(2, false, false, "after a long one that announced another");
        if (mixed->loadedLayers()) fail(label + ": a short command left " + std::to_string(mixed->loadedLayers()) + " layers loaded");
        runs(3, false, false, "after a short one");
        runs(0, true, false, "after two short ones");
      }
      if (mixed->layersTake(3072) || !mixed->layersTake(3073)) fail(label + ": four steps do not begin past 3,072 rows");
    }
    if (!split->park() || split->loadedLayers()) fail(label + ": did not park, or parked with programs loaded");
    if (!split->unpark()) fail(label + ": did not come back");
    if (split->allocatedBytes() != held) fail(label + ": holds other memory after a park");
    right("a park");
    if (!split->release()) fail(label + ": was not released");
    split->restore();
    right("a release");

    // Whatever fails of a layer's program ends that command and the programs' use, and the next is fed in.
    using Faults = ane::ProgramInstrumentation::Faults;
    const std::pair<const char *, Faults (*)(uint64_t)> kinds[] = {
        {"a throwing", [](uint64_t at) { return Faults{.throwingEnqueue = at}; }},
        {"a failed", [](uint64_t at) { return Faults{.failingEvaluation = at}; }},
        {"a stalled", [](uint64_t at) { return Faults{.stalledEvaluation = at}; }},
        {"a late", [](uint64_t at) { return Faults{.delayedEvaluation = at, .delay = std::chrono::seconds(7)}; }},
        {"a poisoned", [](uint64_t at) { return Faults{.poisonedEvaluation = at}; }}};
    // What the Neural Engine has not reported may still write where the weights are fed in: until it does, for good after
    // one that never will, the GPU runs alone and the split keeps its memory.
    const auto falls = [&](AneFfn &faulty, const std::string &what) {
      const auto start = AwakeClock::now();
      const SteppedOutput got = stepped(backend, of, faulty, 0, kRows, true);
      const double took = std::chrono::duration<double>(AwakeClock::now() - start).count();
      if (got.usable || took > 6.0) fail(label + ": " + what + " left a command " + (got.usable ? "usable" : "of " + std::to_string(took) + " s"));
      const bool stalled = what.starts_with("a stalled"), late = what.starts_with("a late");
      if (faulty.splits(kRows) == (stalled || late) || ((stalled || late) && faulty.park()))
        fail(label + ": after " + what + " the split " + (stalled || late ? "took a command or gave its memory back" : "takes no command"));
      if (stalled) {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        if (faulty.splits(kRows)) fail(label + ": after " + what + " the split took a command later");
        return;
      }
      for (int wait = 0; late && wait < 12000 && !faulty.splits(kRows); ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      const SteppedOutput after = stepped(backend, of, faulty, 0, kRows, true);
      if (!after.usable || faulty.throughLayers() || after.bits != fed[0].bits)
        fail(label + ": after " + what + " the weights were not fed in again: " + faulty.reason());
    };
    if (!cpu || share == kAneUnits) continue;
    for (const auto &[name, arm] : kinds)
      // Of a layer's first program, gate's and up's, or its second, each evaluated once a step.
      for (const auto &[layer, second, at] : {std::tuple{0u, 0u, uint64_t{1}}, std::tuple{0u, 1u, uint64_t{1}}, std::tuple{3u, 0u, uint64_t{3}}, std::tuple{5u, 1u, uint64_t{4}}}) {
        const std::unique_ptr<AneFfn> faulty = make(share, cpu);
        std::unique_ptr<AneLayers> own = programs(share);
        // The next program made takes the fault: the others are made before.
        for (uint32_t other = 0; other < kCount; ++other)
          if (other != layer) own->load(other), own->unload(other);
        Faults faults = arm(at);
        faults.after = second;
        ane::ProgramInstrumentation::arm(faults);
        faulty->takeLayers(of.layers, std::move(own), 2, 2);
        falls(*faulty, std::string(name) + " evaluation " + std::to_string(at) + " of layer " + std::to_string(layer) + "'s program " + std::to_string(second));
      }
    {
      const std::unique_ptr<AneFfn> faulty = make(share, cpu);
      faulty->takeLayers(of.layers, programs(share), 2, 2);
      programs(share)->forget(4);
      falls(*faulty, "a layer without its files");
    }
    test::rejects([&] { split->takeLayers(std::span(of.layers).first(5), programs(share)); }, "other layers", label + ": programs of other layers were taken");
    {
      const std::unique_ptr<AneFfn> failing = make(share, cpu);
      const SteppedOutput beforeFed = stepped(backend, of, *failing, 0, kRows, true);
      if (!beforeFed.usable || failing->throughLayers())
        fail(label + ": split did not run fed before failed takeLayers");
      const uint64_t heldBefore = failing->allocatedBytes();
      const uint64_t backendBefore = backend.memoryStats().allocatedBytes;
      AneLayerStepsInstrumentation::failNextTake();
      test::rejects([&] { failing->takeLayers(of.layers, programs(share), 2, 2); },
                    "injected layer step allocation failure",
                    label + ": injected take failure did not abort takeLayers");
      if (failing->throughLayers() || failing->layersTake(kRows) || failing->loadedLayers() ||
          failing->allocatedBytes() != heldBefore || backend.memoryStats().allocatedBytes != backendBefore ||
          failing->retired() || !failing->splits(kRows))
        fail(label + ": failed takeLayers published layer state or leaked memory");
      static_cast<void>(ane::ProgramInstrumentation::takeQueued());
      const SteppedOutput afterFail = stepped(backend, of, *failing, 0, kRows, true);
      uint64_t layerProducts = 0;
      for (const auto &[function, times] : ane::ProgramInstrumentation::takeQueued())
        if (function.starts_with("gu")) layerProducts += times;
      if (!afterFail.usable || failing->throughLayers() || layerProducts || afterFail.bits != fed[0].bits ||
          afterFail.bits != beforeFed.bits)
        fail(label + ": fed command after failed takeLayers did not match reference");
      if (!failing->park() || !failing->unpark() || failing->allocatedBytes() != heldBefore)
        fail(label + ": park/unpark after failed takeLayers changed memory accounting");
      const SteppedOutput afterPark = stepped(backend, of, *failing, 0, kRows, true);
      if (!afterPark.usable || failing->throughLayers() || afterPark.bits != beforeFed.bits)
        fail(label + ": fed command after park/unpark did not match reference");
      failing->takeLayers(of.layers, programs(share), 2, 2);
      const SteppedOutput afterRetry = stepped(backend, of, *failing, 0, kRows, true);
      if (!afterRetry.usable || !failing->throughLayers() || afterRetry.bits != whole)
        fail(label + ": retry takeLayers after injected failure did not produce prepared output");
    }
    {
      AneLayerSteps standalone(backend, programs(share), {kFourSteps, 2, 2}, std::chrono::seconds(2));
      const uint64_t before = standalone.allocatedBytes();
      const uint64_t backendBefore = backend.memoryStats().allocatedBytes;
      AneLayerStepsInstrumentation::failNextTake();
      test::rejects([&] { standalone.take({}); }, "injected layer step allocation failure",
                    label + ": injected failure did not abort AneLayerSteps::take");
      if (standalone.allocatedBytes() != before || backend.memoryStats().allocatedBytes != backendBefore)
        fail(label + ": failed AneLayerSteps::take mutated accounting or leaked memory");
      standalone.take({});
      if (standalone.allocatedBytes() <= before)
        fail(label + ": retry AneLayerSteps::take did not allocate step buffers");
      standalone.drop();
      if (standalone.allocatedBytes() != before)
        fail(label + ": AneLayerSteps::drop did not release step buffers");
    }
  }
  section("layers: commands of two to four steps through the layers' programs are as near to the GPU alone as with the "
          "weights fed in; given up, parked, released or failed, the next command is right");
}

// AneFfn::giveUp: a command of two or four steps nobody reads any more ends within a few of its steps wherever it is, the
// split runs on, and the next command computes what it does without one given up before it. One of a single step, or one
// that ended, is not given up; nor is one whose split a failure stopped run again.
void givesUp(MetalBackend &backend) {
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  const std::unique_ptr<const Stepped> model = steppedModel(backend);
  const Stepped &of = *model;
  constexpr uint32_t kRows = kFourSteps * AneFfn::kStepRows;
  const uint32_t cpu = cpu::MatrixFfn::supported() ? 3 : 0;
  const auto make = [&](AneFfn::Shares shares, AneFfn::Rows rows) {
    return std::make_unique<AneFfn>(backend, linear, of.layers, shares, rows, nullptr, std::nullopt, AneFfn::End::PostNorm);
  };
  const std::unique_ptr<AneFfn> split = make({.oneStep = kAneUnits, .twoSteps = kAneUnits, .cpu = cpu, .steps = kFourSteps},
                                             {AneFfn::kShortStep, 2 * AneFfn::kShortStep + 1});
  const auto seconds = [](AwakeClock::duration time) { return std::chrono::duration<double>(time).count(); };
  double longest = 0.0; // a command of kRows
  for (const uint32_t rows : {kRows, AneFfn::kMaximumRows}) {
    const SteppedOutput expected = stepped(backend, of, *split, 0, rows, true);
    AwakeClock::time_point from = AwakeClock::now();
    static_cast<void>(stepped(backend, of, *split, 0, rows, true, [&] { from = AwakeClock::now(); }));
    const double whole = seconds(AwakeClock::now() - from);
    longest = std::max(longest, whole);
    if (!expected.usable || split->giveUp() || split->gaveUp()) fail("giveup: a command that ended was given up");
    for (const double part : {0.0, 0.3, 0.75, 0.98}) {
      bool given = false;
      const uint64_t commands = split->served().commands;
      const SteppedOutput got = stepped(backend, of, *split, 0, rows, true, [&] {
        std::this_thread::sleep_for(std::chrono::duration<double>(part * whole));
        from = AwakeClock::now();
        given = split->giveUp();
        if (given && split->giveUp()) fail("giveup: a command was given up twice");
      });
      const double took = seconds(AwakeClock::now() - from);
      std::cout << "  giveup: " << rows << " rows at " << part << ": " << (given ? "given up" : "went on") << ", ended in "
                << 1000 * took << " ms of " << 1000 * whole << '\n';
      if (!got.usable || given != split->gaveUp()) fail("giveup: a command given up stopped the split: " + split->reason());
      if (part < 0.9 && !given) fail("giveup: a command with steps left was not given up");
      // Its time says nothing of the split's: it is neither counted nor judged.
      if (split->served().commands != commands + (given ? 0 : 1))
        fail(given ? "giveup: a command given up was counted among those served" : "giveup: a command that ended was not counted");
      // Four steps' work and the evaluations the client holds, 14 of the command's; the last is the split's own time.
      if (given && took > 18.0 / (kSteppedLayers * rows / AneFfn::kStepRows) * whole + 0.05)
        fail("giveup: a command given up ran on for " + std::to_string(took) + " s");
      const SteppedOutput after = stepped(backend, of, *split, 0, rows, true);
      if (!after.usable || after.bits != expected.bits || split->gaveUp())
        fail("giveup: the command after one given up computed other values");
    }
  }
  // Rows nobody reads may hold anything: an infinity in the first ones stops a split whose command ends, and none whose
  // command is given up past it.
  for (const bool give : {false, true}) {
    ane::ProgramInstrumentation::arm({.poisonedEvaluation = 2}); // the next program's, for its life
    const std::unique_ptr<AneFfn> poisoned =
        make({.oneStep = kAneUnits, .twoSteps = kAneUnits, .cpu = cpu, .steps = kFourSteps},
             {AneFfn::kShortStep, 2 * AneFfn::kShortStep + 1});
    ane::ProgramInstrumentation::arm({});
    bool given = false;
    const SteppedOutput got = stepped(backend, of, *poisoned, 0, kRows, true, [&] {
      if (give) std::this_thread::sleep_for(std::chrono::duration<double>(0.5 * longest));
      given = give && poisoned->giveUp();
    });
    if (!give && (got.usable || !poisoned->retired()))
      fail("giveup: an infinity in rows that are read did not stop the split, so that this shows nothing");
    if (give && (!given || !got.usable || poisoned->retired()))
      fail("giveup: an infinity in rows nobody reads stopped the split: " + poisoned->reason());
  }
  section("giveup: a command given up is not counted, and an infinity in its rows stops no split");
  // Over lent memory a command given up lets the evaluations the client holds run on whatever its owner left there: NaNs
  // and infinities in every scale and row stop no split, and the next command computes what it does over its own memory.
  {
    const AneFfn::Shares shares{.oneStep = kAneUnits, .twoSteps = kAneUnits, .cpu = cpu, .steps = kFourSteps};
    const uint64_t bytes = AneFfn::plannedBytes(of.layers, shares, AneFfn::End::PostNorm) + (uint64_t{16} << 20);
    const std::vector<metal::MetalBuffer> loan{backend.allocateBuffer(
        (bytes + kHostPageBytes - 1) / kHostPageBytes * kHostPageBytes, metal::BufferStorage::Shared, "lent")};
    const auto lent = std::make_unique<AneFfn>(backend, linear, of.layers, shares,
                                               AneFfn::Rows{AneFfn::kShortStep, 2 * AneFfn::kShortStep + 1}, nullptr,
                                               std::nullopt, AneFfn::End::PostNorm, loan);
    const SteppedOutput expected = stepped(backend, of, *split, 0, kRows, true);
    // FP16's NaN, its infinity, both at odds, and a draft's weights: any bits.
    constexpr std::array<uint16_t, 3> kPatterns{0x7e01, 0x7c00, 0xfc00};
    uint32_t gaveUp = 0;
    for (uint32_t round = 0; round < 8; ++round) {
      if (!lent->park()) fail("giveup: a split over lent memory did not park");
      auto *const words = static_cast<uint16_t *>(loan.front().contents());
      const uint64_t count = loan.front().sizeBytes() / sizeof(uint16_t);
      if (round % 4 < 3)
        std::fill_n(words, count, kPatterns[round % 4]);
      else
        for (uint64_t index = 0; index < count; ++index) words[index] = static_cast<uint16_t>(index * 40503u >> 3);
      if (!lent->unpark()) fail("giveup: a split did not take its lent memory back: " + lent->reason());
      const SteppedOutput got = stepped(backend, of, *lent, 0, kRows, true, [&] {
        if (round >= 4) std::this_thread::sleep_for(std::chrono::duration<double>(0.3 * longest));
        gaveUp += lent->giveUp();
      });
      if (!got.usable || lent->retired())
        fail("giveup: what the lent memory held stopped the split, round " + std::to_string(round) + ": " + lent->reason());
      const SteppedOutput after = stepped(backend, of, *lent, 0, kRows, true);
      if (!after.usable || after.bits != expected.bits)
        fail("giveup: after a command given up over lent memory the next computed other values, round " + std::to_string(round));
    }
    if (gaveUp != 8) fail("giveup: " + std::to_string(gaveUp) + " of 8 commands over lent memory were given up");
    section("giveup: NaNs, infinities and any bits in lent memory stop no split given up over them");
  }
  const SteppedOutput single = stepped(backend, of, *split, 0, AneFfn::kShortStep, true, [&] {
    if (split->giveUp()) fail("giveup: a command of one step was given up");
  });
  if (!single.usable || split->gaveUp()) fail("giveup: a command of one step was not usable");
  section("giveup: commands of 4096 and 2048 rows end within a few steps wherever they are given up, and the next compute "
          "the same bits");
}

// Shares by the rows of a command (Shares::stages): one at each side of a stage's end computes, bit for bit, what a
// split of that share alone does, in any order, so that no command reads another share's weights, scales, functions
// or GPU part; the long ones leave the GPU none.
void stages(MetalBackend &backend) {
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  const std::unique_ptr<const Stepped> model = steppedModel(backend);
  const Stepped &of = *model;
  constexpr uint32_t kRows = kFourSteps * AneFfn::kStepRows;
  const uint32_t cpu = cpu::MatrixFfn::supported() ? 3 : 0;
  const AneFfn::Rows fromTwo{0, AneFfn::kLeastStagedRows};
  const auto make = [&](AneFfn::Shares shares) {
    return std::make_unique<AneFfn>(backend, linear, of.layers, shares, fromTwo, nullptr, std::nullopt,
                                    AneFfn::End::PostNorm);
  };
  const uint32_t most = AneFfn::units(of.layers) - cpu;
  const AneFfn::Shares late{.twoSteps = most, .cpu = cpu, .steps = kFourSteps};
  constexpr uint32_t kShort = 768, kMiddle = 3 * AneFfn::kStepRows;
  constexpr std::array<uint32_t, 3> kFewer{0, 5, 8};
  AneFfn::Shares staged = late;
  staged.stages = {{{kShort, most - kFewer[2], 3}, {kMiddle, most - kFewer[1]}}};
  for (uint32_t rows = AneFfn::kLeastStagedRows; rows <= AneFfn::kMaximumRows; ++rows) {
    const uint32_t first = AneFfn::stepRows(rows, 2);
    if (first < AneFfn::kLeastStepRows || rows - first < AneFfn::kLeastStepRows || first % GGUF_FRAGMENT_ROWS)
      fail("stages: " + std::to_string(rows) + " rows go in steps of " + std::to_string(first) + " and " + std::to_string(rows - first));
  }
  if (AneFfn::stepRows(AneFfn::kLeastStagedRows - 1, 2) >= AneFfn::kLeastStepRows) fail("stages: fewer rows would do for two steps");
  const std::unique_ptr<AneFfn> split = make(staged);
  const uint64_t planned = AneFfn::plannedBytes(of.layers, staged, AneFfn::End::PostNorm), allocated = split->allocatedBytes();
  if (allocated > planned || planned - allocated >= 32 * kHostPageBytes)
    fail("stages: allocated " + std::to_string(allocated) + " bytes, planned " + std::to_string(planned));
  // Rows, of kFewer: two steps' functions hold 768 rows from 513 to 768, of which 576 are three quarters.
  // verify() runs every share, whatever the rows that choose it.
  static_cast<void>(ane::ProgramInstrumentation::takeQueued());
  static_cast<void>(split->verify(of.layers, of.chunk.ffn, of.chunk.hidden));
  const std::map<std::string, uint64_t> verified = ane::ProgramInstrumentation::takeQueued();
  for (const uint32_t fewer : kFewer)
    for (const uint32_t rows : {256, 512, 768, 1024})
      if (!verified.contains("ffn" + std::to_string((most - fewer) * 512) + "_" + std::to_string(rows)))
        fail("stages: verify() left out " + std::to_string(most - fewer) + " units of " + std::to_string(rows) + " rows");
  test::rejects([&] { split->setRows({0, AneFfn::kLeastStagedRows - 1}); }, "no function of", "stages: two steps of too few rows were taken");
  constexpr std::array<std::pair<uint32_t, size_t>, 11> kCommands{{{AneFfn::kLeastStagedRows, 1}, {450, 1}, {511, 1}, {512, 1},
                                                                   {520, 2}, {576, 2}, {577, 1}, {kShort, 1}, {kMiddle, 1},
                                                                   {kMiddle + 1, 0}, {kRows, 0}}};
  std::array<std::vector<uint32_t>, kCommands.size()> expected;
  for (size_t fewer = 0; fewer < kFewer.size(); ++fewer) {
    AneFfn::Shares own = late;
    own.twoSteps -= kFewer[fewer];
    const std::unique_ptr<AneFfn> fixed = make(own);
    for (size_t at = 0; at < kCommands.size(); ++at) {
      const auto [rows, taken] = kCommands[at];
      if (taken != fewer) continue;
      SteppedOutput got = stepped(backend, of, *fixed, 0, rows, true);
      // The GPU's part of a step must outlive the next step's layer: lost, the stream is 140% from the GPU alone; the
      // split's int8 rounding over the test's 48 layers comes to 10%.
      const double by = streamApart(steppedAlone(backend, linear, of, rows), got.bits);
      if (!got.usable || !(by < .15))
        fail("stages: " + std::to_string(rows) + " rows at " + std::to_string(own.twoSteps) + " units are " + std::to_string(100 * by) +
             "% RMS from the GPU alone" + (got.usable ? "" : ", not usable: " + fixed->reason()));
      expected[at] = std::move(got.bits);
    }
  }
  for (const size_t at : {0, 10, 2, 1, 9, 3, 0, 8, 4, 6, 5, 7, 0, 10}) {
    const auto [rows, fewer] = kCommands[at];
    const SteppedOutput got = stepped(backend, of, *split, 0, rows, true);
    if (!got.usable || got.bits != expected[at] || split->commandUnits() != most - kFewer[fewer])
      fail("stages: a command of " + std::to_string(rows) + " rows took " + std::to_string(split->commandUnits()) + " units" +
           (got.usable ? " and other values than that share alone" : ", not usable: " + split->reason()));
  }
  const AneFfn::Shares three{.twoSteps = 36, .cpu = 3, .steps = 6}, chosen = AneFfn::withStages(three, 39, AneFfn::End::PostNorm);
  if (chosen.stages[0].rows != 768 || chosen.stages[0].units != 28 || chosen.stages[0].quarters != 3 || chosen.stages[1].rows != 3072 || chosen.stages[1].units != 31)
    fail("stages: other shares than those timed for 39 units");
  const uint64_t stagedBytes = AneFfn::plannedBytes(of.layers, staged, AneFfn::End::PostNorm) -
                               AneFfn::keptBytes(of.layers, staged);
  const uint64_t unstagedBytes = AneFfn::plannedBytes(of.layers, late, AneFfn::End::PostNorm) -
                                 AneFfn::keptBytes(of.layers, late);
  const AneFfn::Shares oneStep{staged.twoSteps, 0, staged.cpu, staged.gate, staged.steps};
  const std::array<uint64_t, 1> exactLoan{stagedBytes}, shortLoan{stagedBytes - 1}, unstagedLoan{unstagedBytes};
  constexpr uint64_t kFragment = uint64_t{8} << 20;
  const std::vector<uint64_t> fragmented((stagedBytes + kFragment - 1) / kFragment + 1, kFragment);
  if (stagedBytes <= unstagedBytes || !AneFfn::holds(exactLoan, of.layers, staged, AneFfn::End::PostNorm) ||
      AneFfn::holds(shortLoan, of.layers, staged, AneFfn::End::PostNorm) ||
      !AneFfn::holds(unstagedLoan, of.layers, late, AneFfn::End::PostNorm) ||
      AneFfn::holds(unstagedLoan, of.layers, staged, AneFfn::End::PostNorm) ||
      AneFfn::holds(fragmented, of.layers, staged, AneFfn::End::PostNorm) ||
      !AneFfn::holds(exactLoan, of.layers, oneStep, AneFfn::End::PostNorm))
    fail("stages: loan sizing disagrees with staged, unstaged, fragmented, or one-step layouts");
  {
    const std::vector<metal::MetalBuffer> loan{
        backend.allocateBuffer(stagedBytes, metal::BufferStorage::Shared, "staged exact loan")};
    AneFfn lent(backend, linear, of.layers, staged, fromTwo, nullptr, std::nullopt, AneFfn::End::PostNorm, loan);
    const uint64_t held = lent.allocatedBytes();
    if (lent.memoryBytes() || held > AneFfn::keptBytes(of.layers, staged))
      fail("stages: exact staged loan spilled into owned memory");
    const SteppedOutput beforePark = stepped(backend, of, lent, 0, kRows, true);
    if (!beforePark.usable || beforePark.bits != expected[10] || !lent.park() || !lent.unpark() ||
        lent.allocatedBytes() != held)
      fail("stages: exact staged loan failed park/unpark cycle");
    const SteppedOutput afterPark = stepped(backend, of, lent, 0, kRows, true);
    if (!afterPark.usable || afterPark.bits != expected[10])
      fail("stages: exact staged loan changed output after park/unpark");
  }
  const auto unstaged = [](AneFfn::Shares shares, uint32_t units, AneFfn::End end) {
    return !AneFfn::withStages(shares, units, end).stages[0].units;
  };
  if (!unstaged(three, 40, AneFfn::End::PostNorm) || !unstaged(three, 39, AneFfn::End::Residual) ||
      !unstaged({.twoSteps = 36, .cpu = 3}, 39, AneFfn::End::PostNorm))
    fail("stages: stages for a split whose GPU has a part, whose FFNs end on the residual or of two steps");
  const auto refused = [&](AneFfn::Shares shares, const char *what) {
    test::rejects([&] { static_cast<void>(make(shares)); }, "ascending shares", what);
  };
  AneFfn::Shares wrong = staged;
  std::swap(wrong.stages[0], wrong.stages[1]);
  refused(wrong, "stages: stages that descend were taken");
  wrong.stages = {{{}, {kMiddle, most - 1}}};
  refused(wrong, "stages: a second stage without a first was taken");
  wrong.stages = {{{kShort, most - 1, 5}, {}}};
  refused(wrong, "stages: a stage of five quarters was taken");
  wrong.stages = {{{kShort, 0}, {}}};
  refused(wrong, "stages: a stage without units was taken");
  section("stages: commands of 401 to 4096 rows compute what the share of their rows does alone, in any order, and Metal "
          "allocates what is planned");
}

void steps(MetalBackend &backend) {
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  const std::unique_ptr<const Stepped> model = steppedModel(backend);
  const Stepped &of = *model;
  constexpr uint32_t kRows = kFourSteps * AneFfn::kStepRows;
  const uint32_t cpu = cpu::MatrixFfn::supported() ? 3 : 0;
  const auto make = [&](AneFfn::Shares shares, AneFfn::Rows rows) {
    return std::make_unique<AneFfn>(backend, linear, of.layers, shares, rows, nullptr, std::nullopt,
                                    AneFfn::End::PostNorm);
  };
  const AneFfn::Shares four{.twoSteps = kAneUnits, .cpu = cpu, .steps = kFourSteps};
  const AneFfn::Rows fromTwo{0, 2 * AneFfn::kShortStep};
  const std::unique_ptr<AneFfn> split = make(four, fromTwo),
                                one = make({.oneStep = kAneUnits, .cpu = cpu, .steps = kFourSteps},
                                           {AneFfn::kLeastCommandRows, 0});
  const uint64_t planned = AneFfn::plannedBytes(of.layers, four, AneFfn::End::PostNorm), allocated = split->allocatedBytes();
  if (allocated > planned || planned - allocated >= 32 * kHostPageBytes)
    fail("steps: allocated " + std::to_string(allocated) + " bytes, planned " + std::to_string(planned));
  if (split->mostCommandRows() != kRows || split->splits(kRows + 1) || !split->splits(kRows) ||
      split->stepCount(kRows) != 4 || split->firstStepRows(kRows) != 1024 || split->stepCount(2049) != 3 ||
      split->firstStepRows(2049) != 768 || split->stepCount(2048) != 2 || split->firstStepRows(2048) != 1024 ||
      one->splits(2049))
    fail("steps: commands of other steps than their rows at 1,024 each");
  const std::vector<uint32_t> functions = AneFfn::programRows(four)[1];
  const auto functionRows = [&](uint32_t stepRows) {
    const auto function = std::ranges::lower_bound(functions, stepRows);
    return function == functions.end() ? 0 : *function;
  };
  for (uint32_t rows = 2 * AneFfn::kShortStep; rows <= AneFfn::kMostSteps * AneFfn::kStepRows; ++rows) {
    const uint32_t count = rows <= AneFfn::kMaximumRows ? 2 : (rows + AneFfn::kStepRows - 1) / AneFfn::kStepRows,
                   each = AneFfn::stepRows(rows, count), last = rows - (count - 1) * each;
    if (each > AneFfn::kStepRows || each % 16 || last > each || last < AneFfn::kLeastCommandRows ||
        !functionRows(each) || !functionRows(last) ||
        AneFfn::heldRows(rows, count) != (count - 1) * functionRows(each) + functionRows(last))
      fail("steps: " + std::to_string(rows) + " rows in " + std::to_string(count) + " steps of " + std::to_string(each) +
           ", the last of " + std::to_string(last));
  }
  if (!AneFfn::fits(kSteppedLayers, AneFfn::Steps::Two) || kSteppedLayers * kFourSteps <= AneFfn::kMostInFlight)
    fail("steps: the test's commands do not pass the evaluations in flight");
  for (const uint32_t rows : {kRows, 3100u, 2049u, AneFfn::kMaximumRows, kRows}) {
    const SteppedOutput got = stepped(backend, of, *split, 0, rows, true);
    const uint32_t each = split->firstStepRows(rows);
    std::vector<uint32_t> expected;
    bool usable = got.usable;
    std::string unusablePasses;
    for (uint32_t first = 0; first < rows; first += each) {
      const uint32_t partRows = std::min(each, rows - first);
      const bool accepted = one->splits(partRows);
      const SteppedOutput part = stepped(backend, of, *one, first, partRows, true);
      expected.insert(expected.end(), part.bits.begin(), part.bits.end());
      usable &= part.usable;
      if (!part.usable) {
        if (!unusablePasses.empty()) unusablePasses += ", ";
        unusablePasses += std::to_string(partRows) + " rows (accepted: " + (accepted ? "yes" : "no") + ")";
      }
    }
    uint64_t other = 0;
    for (uint64_t index = 0; index < std::min(expected.size(), got.bits.size()); ++index)
      other += expected[index] != got.bits[index];
    if (!usable || other || expected.size() != got.bits.size() || got.bits.empty()) {
      std::string result;
      if (usable) {
        result = "computed " + std::to_string(other) + " other values than its steps alone";
      } else {
        result = "was not usable (stepped command: " + std::string(got.usable ? "yes" : "no") + ", unusable " +
                 unusablePasses + " one-step passes, split accepts it: " +
                 (split->splits(rows) ? "yes" : "no") + ", retired: " + (split->retired() ? "yes" : "no") +
                 ", split: " + split->reason() + ", one-step: " + one->reason() + ")";
      }
      fail("steps: a command of " + std::to_string(rows) + " rows " + result);
    }
  }
  {
    const SteppedOutput joined = stepped(backend, of, *split, 0, kRows, true),
                        apart = stepped(backend, of, *split, 0, kRows, false);
    double error = 0, square = 0;
    uint64_t other = 0;
    for (uint64_t index = 0; index < std::min(joined.bits.size(), apart.bits.size()); ++index) {
      const double value = std::bit_cast<float>(apart.bits[index]);
      const double off = std::bit_cast<float>(joined.bits[index]) - value;
      error += off * off, square += value * value, other += joined.bits[index] != apart.bits[index];
    }
    const double apartBy = std::sqrt(error / square);
    std::cout << "  steps: the norms in the joins against passes of their own: " << 100.0 * apartBy << "% RMS, " << other
              << " of " << joined.bits.size() << " values\n";
    if (!joined.usable || !apart.usable || !(apartBy <= kApart))
      fail("steps: the norms in the joins are " + std::to_string(100.0 * apartBy) + "% RMS from passes of their own");
  }
  // Nothing of the FFN left to the GPU, as a long prompt's commands run: the Neural Engine is behind it throughout, so
  // that a layer's last steps still read their weights, their rows and the queue when the GPU has done all it may before
  // their joins. What is written too early shows only so: beside a GPU with a part of its own every evaluation has
  // long ended.
  {
    const uint32_t all = AneFfn::units(of.layers) - cpu;
    AneFfn::Shares whole = four;
    whole.twoSteps = all;
    const std::unique_ptr<AneFfn> behind = make(whole, fromTwo), alone = make({all, 0, cpu}, kAnyStep);
    for (int time = 0; time < 2; ++time) {
      const SteppedOutput got = stepped(backend, of, *behind, 0, kRows, true);
      uint64_t other = 0;
      bool usable = got.usable;
      for (uint32_t first = 0; first < kRows; first += AneFfn::kStepRows) {
        const SteppedOutput part = stepped(backend, of, *alone, first, AneFfn::kStepRows, true);
        usable &= part.usable;
        for (uint64_t index = 0; usable && index < part.bits.size(); ++index)
          other += part.bits[index] != got.bits[uint64_t{first} * kMuseHidden + index];
      }
      if (!usable || other)
        fail("steps: a command whose FFN the GPU has no part of " +
             (usable ? "computed " + std::to_string(other) + " other values than its steps alone"
                     : "was not usable: " + behind->reason() + alone->reason()));
    }
  }
  section("steps: commands of 4096, 3100, 2049 and 2048 rows over 48 layers compute what each of their 2 to 4 steps "
          "does alone, 192 evaluations of one past the 127 the Neural Engine's client holds, and the same where the GPU has no part of the FFN, "
          "the next layer's norm in each join within rounding of a pass of its own");
  {
    CommandGraph graph;
    const Chunk at = rowsFrom(backend, of.chunk, 0, kMuseHidden, true);
    const PostNorm postNorm{of.model.postNorms[0], at.hidden[1]};
    const auto add = [&](uint32_t layer) {
      split->add(graph, layer, at.ffn, at.hidden[0], at.hidden[0], AneFfn::kShortStep, &postNorm);
    };
    static_cast<void>(split->begin(AneFfn::Steps::Two, kFourSteps));
    for (uint32_t step = 0; step < 3; ++step) add(0);
    test::rejects([&] { add(1); }, "before every step", "steps: a layer of three of four steps was followed by the next");
    add(0);
    test::rejects([&] { add(0); }, "another step of a layer", "steps: a layer of four steps took a fifth");
    test::rejects([&] { static_cast<void>(split->commit(graph, {})); }, "did not join", "steps: steps not joined were committed");
    test::rejects([&] { static_cast<void>(split->begin(AneFfn::Steps::Two, kFourSteps + 1)); }, "more steps than it holds",
                  "steps: a command of five steps was begun");
    test::rejects([&] { static_cast<void>(make({.twoSteps = kAneUnits, .steps = AneFfn::kMostSteps + 1}, fromTwo)); },
                  "steps it does not take", "steps: a split of nine steps was made");
  }
  section("steps: refusals");
  // Faults of an evaluation the client was given at once, and of one started by the reports of others: the command ends
  // within its bounds, the split stops, and none of the evaluations still waiting runs on.
  using Faults = ane::ProgramInstrumentation::Faults;
  const std::pair<const char *, Faults (*)(uint64_t)> kinds[] = {
      {"throwing", [](uint64_t at) { return Faults{.throwingEnqueue = at}; }},
      {"failed", [](uint64_t at) { return Faults{.failingEvaluation = at}; }},
      {"stalled", [](uint64_t at) { return Faults{.stalledEvaluation = at}; }},
      {"poisoned", [](uint64_t at) { return Faults{.poisonedEvaluation = at}; }}};
  for (const auto &[name, arm] : kinds)
    for (const uint64_t at : {uint64_t{5}, uint64_t{AneFfn::kFed}, uint64_t{AneFfn::kFed} + 1, uint64_t{150}, uint64_t{192}}) {
      ane::ProgramInstrumentation::arm(arm(at));
      const std::unique_ptr<AneFfn> faulty = make(four, fromTwo);
      const auto start = AwakeClock::now();
      const bool usable = stepped(backend, of, *faulty, 0, kRows, true).usable;
      const double waited = millisecondsSince(start);
      const std::string label = std::string("steps: a ") + name + " evaluation " + std::to_string(at) + " of 192";
      if (usable || !faulty->retired()) fail(label + " did not stop the split");
      if (waited > 20000.0) fail(label + " held the command " + std::to_string(waited / 1000.0) + " s");
      std::cout << "  " << label << ": " << waited << " ms, " << faulty->reason() << '\n';
    }
  ane::ProgramInstrumentation::arm({});
  const SteppedOutput again = stepped(backend, of, *split, 0, AneFfn::kMaximumRows, true);
  if (!again.usable) fail("steps: another split runs no command after the faulty ones: " + split->reason());
  section("steps: a throwing, a failed, a stalled and an infinite evaluation, before and past those the client is given "
          "at once, stop the split within its bounds");
}

// Each fault, at each layer, stops the split; an evaluation that signals its event below its value leaves it there.
void faults(MetalBackend &backend) {
  using Faults = ane::ProgramInstrumentation::Faults;
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  const Model model = mlxModel(backend);
  const Chunk buffers = chunk(backend, AneFfn::kMaximumRows);
  fillRows(buffers, AneFfn::kMaximumRows, [](uint64_t) { return 1.0f; });
  struct Fault {
    const char *name;
    Faults (*arm)(uint64_t evaluation);
    const char *reason;
  };
  const Fault kinds[] = {
      {"a throwing enqueue", [](uint64_t at) { return Faults{.throwingEnqueue = at}; }, "could not start"},
      {"a failed evaluation", [](uint64_t at) { return Faults{.failingEvaluation = at}; }, "an evaluation failed"},
      {"a stalled evaluation", [](uint64_t at) { return Faults{.stalledEvaluation = at}; }, "did not complete"},
      {"a late evaluation",
       [](uint64_t at) { return Faults{.delayedEvaluation = at, .delay = std::chrono::milliseconds(3000)}; },
       "did not complete"},
      {"an infinite output", [](uint64_t at) { return Faults{.poisonedEvaluation = at}; }, "not finite"},
  };
  for (const Fault &kind : kinds) {
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (const uint32_t count : {AneFfn::kMinimumRows, 600u, AneFfn::kMaximumRows}) {
        const uint32_t steps = count >= 2 * AneFfn::kMinimumRows ? 2 : 1;
        // An evaluation that never runs or runs seconds late, in two steps: the one handed over behind it runs and raises
        // done() past its value, which lets the GPU go on; the command's end finds that it has not reported, unless
        // its bound passed first.
        const bool passed = steps == 2 && (kind.arm(1).stalledEvaluation || kind.arm(1).delayedEvaluation);
        stops(backend, linear, model, buffers, kind.arm(steps * layer + 1),
              std::string(kind.name) + " at layer " + std::to_string(layer), count, passed ? "did not " : kind.reason);
      }
    section(std::string("faults: ") + kind.name + " at each layer of chunks of 512, 600 and 2048 rows");
  }

  // Calibration's timings on the hardware (ane_ffn::Measurement::time), whose half-chunk evaluation is the Neural
  // Engine's own milliseconds: some, and no longer than a full chunk's layer with that evaluation inside.
  const ane_ffn::Timings timings =
      ane_ffn::Measurement(backend, linear, model.layers, buffers.ffn, buffers.hidden, nullptr).timeWithin(AneFfn::units(model.layers) - 1);
  if (!(timings.highHalf > 0.0 && timings.highHalf < timings.high.split))
    fail("calibration read a half chunk's evaluation of " + std::to_string(timings.highHalf) +
         " ms in a full chunk's layer of " + std::to_string(timings.high.split));
  section("faults: calibration times a half chunk's evaluation within a full chunk's layer");

  // Calibration's timing of a split whose evaluation fails throws the Neural Engine's refusal, as verify() does.
  ane::ProgramInstrumentation::arm({.failingEvaluation = 1});
  const std::string timed = test::thrown<ane::Refused>([&] {
    static_cast<void>(ane_ffn::Measurement(backend, linear, model.layers, buffers.ffn, buffers.hidden, nullptr)
                          .chunks({kAneUnits, 0}));
  });
  if (timed != "ANE FFN split of 2048 rows failed (an evaluation failed)")
    fail("a failed evaluation in calibration's timing threw " + timed);
  section("faults: a failed evaluation in calibration's timing is the Neural Engine's refusal");

  // A program that does not load again after the idle release.
  ane::ProgramInstrumentation::arm({.failingLoad = true});
  const auto split =
      std::make_unique<AneFfn>(backend, Linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill),
                               model.layers, kShares, kBothRows, nullptr);
  if (!split->release()) fail("a failed reload: the program was not unloaded");
  split->restore();
  if (!split->retired() || split->splits(AneFfn::kMaximumRows)) fail("a failed reload: the split did not stop");
  if (split->reason().find("did not load again: ANE load failed") == std::string::npos)
    fail("a failed reload: stopped for " + split->reason());
  const Forward alone = forward(backend, linear, model, nullptr, buffers, AneFfn::kMaximumRows);
  const Forward after = forward(backend, linear, model, split.get(), buffers, AneFfn::kMaximumRows);
  if (!after.usable || after.bits != alone.bits)
    fail("a failed reload: the GPU's forward after the split stopped differs from the GPU's alone");
  // The stopped split unloads what a late load may have left loaded, once.
  if (!split->release()) fail("a failed reload: the stopped split did not unload its program while idle");
  split->restore();
  if (split->release()) fail("a failed reload: the stopped split loaded its program again");
  section("faults: a program that does not load again stops the split, and the GPU alone then computes what it "
          "computes on its own");

  // One the service lost while it was unloaded is compiled again.
  ane::ProgramInstrumentation::arm({.lostLoads = 2});
  const auto back =
      std::make_unique<AneFfn>(backend, Linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill),
                               model.layers, kShares, kBothRows, nullptr);
  const Forward before = forward(backend, linear, model, back.get(), buffers, AneFfn::kMaximumRows);
  if (!back->release()) fail("a lost reload: the program was not unloaded");
  back->restore();
  const Forward again = forward(backend, linear, model, back.get(), buffers, AneFfn::kMaximumRows);
  if (back->retired() || !before.usable || !again.usable || again.bits != before.bits)
    fail("a lost reload: the split stopped or computed other values: " + back->reason());
  section("faults: a program lost while it was unloaded is compiled again, and the split goes on");

  loses(backend, linear, model, buffers);
  section("faults: a Neural Engine slower than the GPU alone pauses the split at its first usable command, the GPU "
          "alone runs the next, and the probe after the pause stops the split");

  unsubmitted(backend, linear, model, buffers);
  section("faults: a command whose submission throws starts no evaluation and stops the split");

  // The CPU raises the event past an evaluation's signal before it runs.
  test::AneSum sum(backend);
  const test::TemporaryDirectory cache("splash-ane-faults");
  ane::Program program(sum.mil("below"), {}, {std::chrono::seconds(120), {}}, cache.path());
  const metal::SharedEvent event = backend.newSharedEvent();
  event.signal(100);
  struct Report final {
    std::mutex mutex;
    std::condition_variable changed;
    std::optional<bool> result;
  };
  const auto report = std::make_shared<Report>();
  sum.fill(rng);
  program.enqueue(sum.bind(program, "below"), event, 50, 60, [report](bool success) {
    std::lock_guard lock(report->mutex);
    report->result = success;
    report->changed.notify_all();
  });
  std::unique_lock lock(report->mutex);
  report->changed.wait_until(lock, AwakeClock::now() + std::chrono::seconds(10),
                             [&] { return report->result.has_value(); });
  const uint64_t value = [(__bridge id<MTLSharedEvent>)event.nativeHandle() signaledValue];
  if (report->result != true || !sum.summed()) fail("an evaluation waiting on a value passed did not run");
  if (value != 100) fail("an evaluation's signal of 60 moved the event from 100 to " + std::to_string(value));
  section("faults: an evaluation's signal below the event's value leaves it there");
}

using ane::Program;
using test::AneSum;
using test::thrown;

const Program::Limits kLimits{std::chrono::seconds(120), {}};
constexpr auto kEvaluationTimeout = std::chrono::seconds(10);

// Purges the service's compilation of a program, as the service may on its own; the directory's name is its key.
void purge(const std::filesystem::path &directory) {
  @autoreleasepool {
    id model = [(Class<AneTestModel>)NSClassFromString(@"_ANEModel")
        modelAtURL:[NSURL fileURLWithPath:@(directory.c_str()) isDirectory:YES]
               key:@(directory.filename().c_str())];
    [[(Class<AneTestClient>)NSClassFromString(@"_ANEClient") sharedConnection] purgeCompiledModel:model];
  }
}

void evaluates(AneSum &sum, Program &program, const Program::Binding &binding, const std::string &what) {
  sum.fill(rng);
  const std::optional<bool> result = sum.evaluate(program, binding, kEvaluationTimeout);
  if (result != true)
    fail(what + (result ? ": the evaluation failed" : ": the evaluation did not complete"));
  else if (!sum.summed())
    fail(what + ": the output is not the inputs' sum");
}

void programs(AneSum &sum, const std::filesystem::path &cache) {
  std::string message = thrown<std::runtime_error>([&] { Program broken("not a MIL program", {}, kLimits, cache); });
  if (message.find("ANE compilation failed") == std::string::npos) fail("an invalid MIL: " + message);
  Program program(sum.mil("sum"), {}, kLimits, cache);
  message = thrown<std::invalid_argument>([&] { static_cast<void>(program.procedure("none")); });
  if (message.find("no function none") == std::string::npos) fail("a function the program lacks: " + message);
  message = thrown<std::invalid_argument>(
      [&] { static_cast<void>(program.bind(program.procedure("sum"), sum.oneInput(), sum.output())); });
  if (message.find("input count") == std::string::npos) fail("a binding of one input short: " + message);
  const Program::Binding binding = sum.bind(program, "sum");
  evaluates(sum, program, binding, "an evaluation");
  section("program: an invalid MIL, a function it lacks and a binding of one input short throw; it evaluates");

  const std::vector<_Float16> loaded = sum.values();
  program.unload(kLimits);
  program.unload(kLimits);
  message = thrown<std::runtime_error>([&] { sum.enqueue(program, binding, [](bool) {}); });
  if (message.find("not loaded") == std::string::npos) fail("an evaluation of an unloaded program: " + message);
  program.load(kLimits);
  program.load(kLimits);
  const std::optional<bool> result = sum.evaluate(program, binding, kEvaluationTimeout);
  if (result != true)
    fail("an evaluation once loaded again did not succeed");
  else if (sum.values() != loaded)
    fail("an evaluation once loaded again computed other values");

  // A program whose compilation the service no longer holds.
  const test::TemporaryDirectory own("splash-ane-program");
  Program lost(sum.mil("sum_lost"), {}, kLimits, own.path());
  lost.unload(kLimits);
  purge(test::programDirectory(own.path()));
  message = thrown<std::runtime_error>([&] { lost.load(kLimits); });
  if (message.find("not compiled") == std::string::npos) fail("load() of a program not compiled: " + message);
  if (!lost.load(kLimits, true)) fail("load() of a program not compiled did not say that it compiled it");
  evaluates(sum, lost, sum.bind(lost, "sum_lost"), "a program compiled again as it was loaded");
  section("unload() and load(): twice each, the same values once loaded again; load() compiles where it may alone");

  // A compilation the service names, or has just made, and does not find as it loads it: made once more.
  for (const bool kept : {false, true}) {
    const std::string what = kept ? "a kept compilation" : "a compilation just made";
    ane::ProgramInstrumentation::arm({.lostLoads = 1});
    Program again(sum.mil(kept ? "sum_lost" : "sum_lost_at_once"), {}, kLimits, own.path());
    evaluates(sum, again, sum.bind(again, kept ? "sum_lost" : "sum_lost_at_once"), what + " lost as it was loaded");
  }
  ane::ProgramInstrumentation::arm({});
  section("a compilation lost as it is loaded, one just made or one kept, is made again");
}

// Limits that end the wait for the service.
void limits(AneSum &sum, const std::filesystem::path &cache) {
  std::string message = thrown<std::runtime_error>(
      [&] { Program late(sum.mil("sum_late"), {}, {std::chrono::nanoseconds(1), {}}, cache); });
  if (message.find("the Neural Engine did not answer within 1e-09 s") == std::string::npos)
    fail("a limit of 1 ns: " + message);
  // Queued behind the work the first stopped waiting for.
  Program next(sum.mil("sum_next"), {}, kLimits, cache);
  evaluates(sum, next, sum.bind(next, "sum_next"), "the program after a limit ran out");
  message = thrown<ane::Interrupted>([&] {
    Program interrupted(sum.mil("sum_interrupted"), {}, {std::chrono::seconds(120), [] { return true; }}, cache);
  });
  if (message.find("interrupted") == std::string::npos) fail("an interrupted wait: " + message);
  section("limits: 1 ns runs out, and a program comes up after it; an interrupted wait throws Interrupted");
}

// A cache file of other bytes is written again; one that cannot be written leaves no partial file.
void cacheFiles(AneSum &sum) {
  const test::TemporaryDirectory cache("splash-ane-program");
  const std::string mil = sum.mil("sum_cached");
  { Program first(mil, {}, kLimits, cache.path()); }
  const std::filesystem::path directory = test::programDirectory(cache.path()), source = directory / "model.mil";
  std::string other = mil;
  other[other.find("sum_cached")] = 'S';
  test::writeFile(source, other);
  {
    Program again(mil, {}, kLimits, cache.path());
    evaluates(sum, again, sum.bind(again, "sum_cached"), "a program whose cached source was written again");
  }
  const std::vector<uint8_t> written = test::readFile(source);
  if (std::string(written.begin(), written.end()) != mil) fail("a cached source of the same size kept other bytes");

  const auto partials = [&] {
    return std::ranges::count_if(std::filesystem::directory_iterator(directory),
                                 [](const auto &entry) { return entry.path().extension() == ".partial"; });
  };
  test::writeFile(source, other);
  std::filesystem::permissions(directory, std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec);
  std::string message = thrown<std::runtime_error>([&] { Program unwritable(mil, {}, kLimits, cache.path()); });
  std::filesystem::permissions(directory, std::filesystem::perms::owner_all);
  if (message.find("unable to write") == std::string::npos) fail("an unwritable cache directory: " + message);
  if (partials()) fail("an unwritable cache directory kept a partial file");
  // A source that cannot be replaced: a directory in its place.
  std::filesystem::remove(source);
  std::filesystem::create_directories(source / "entry");
  message = thrown<std::filesystem::filesystem_error>([&] { Program unreplaced(mil, {}, kLimits, cache.path()); });
  if (message.find("rename") == std::string::npos) fail("a source that cannot be replaced: " + message);
  if (partials()) fail("a source that cannot be replaced left a partial file");
  section("cache: a source of the same size and other bytes is written again; a failed write leaves no partial file");
}

void program(MetalBackend &backend) {
  AneSum sum(backend);
  const test::TemporaryDirectory cache("splash-ane-program");
  programs(sum, cache.path());
  limits(sum, cache.path());
  cacheFiles(sum);
}

} // namespace

int main(int argc, char **argv) {
  const std::string_view mode = argc == 3 ? argv[2] : "";
  if (mode != "kernels" && mode != "split" && mode != "cpu" && mode != "faults" && mode != "program" &&
      mode != "park" && mode != "gate" && mode != "steps" && mode != "stages" && mode != "giveup" && mode != "layers" &&
      mode != "staged") {
    std::cerr << "usage: ane-ffn METALLIB kernels|split|cpu|gate|steps|layers|staged|stages|giveup|park|faults|program\n";
    return 2;
  }
  try {
    MetalBackend backend(argv[1]);
    if (mode == "kernels") {
      std::vector<float> sign(ANE_FFN_INTERMEDIATE_BLOCK);
      for (float &value : sign) value = rng() & 1 ? -1.0f : 1.0f;
      const MetalBuffer signs = upload(backend, sign);
      for (const uint32_t hidden : {kHidden, kMuseHidden}) inputs(backend, signs, sign, hidden);
      turn(backend, signs, sign, 1, 128, 512);
      turn(backend, signs, sign, 3, 256, 512);
      turn(backend, signs, sign, 33, 1024, 5632);
      weights(backend, signs, sign);
      constantRows(backend);
      join(backend);
      joinProduct(backend);
    } else if (mode == "split") {
      split(backend);
    } else if (mode == "cpu") {
      cpuShare(backend);
    } else if (mode == "park") {
      parks(backend);
    } else if (mode == "gate") {
      gates(backend);
    } else if (mode == "giveup") {
      givesUp(backend);
    } else if (mode == "stages") {
      stages(backend);
    } else if (mode == "layers" || mode == "staged") {
      layerPrograms(backend, mode == "staged");
    } else if (mode == "steps") {
      steps(backend);
    } else if (mode == "faults") {
      faults(backend);
    } else {
      program(backend);
    }
  } catch (const std::exception &error) {
    std::cout << "FAIL " << error.what() << '\n';
    return 1;
  }
  if (failures) {
    std::cout << failures << " failures\n";
    return 1;
  }
  std::cout << "ane-ffn " << mode << ": all checks passed\n";
  return 0;
}
