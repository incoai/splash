// The mixers' Neural Engine split (ops/AneMixers.cpp) against CPU references and the GPU alone.
#include "AwakeClock.hpp"
#include "GgufFormatReference.hpp"
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/AneFfn.h"
#include "metal/abi/QuantFormat.h"
#include "model/ModelPools.hpp"
#include "ops/AneMixers.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace splash;
using namespace splash::ops;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::bf16ToFloat;
using splash::test::floatToBf16;
using Fmt = gguf_reference::Fmt;
using Faults = ane::ProgramInstrumentation::Faults;

namespace {

constexpr uint32_t kInputs = 1024, kLayers = 4, kChunkRows = SPLASH_PREFILL_TOKEN_BUDGET;
// The most the RMS difference from the GPU's projection may be, relative to it: both round to bf16.
constexpr double kMaximumError = 0.01;
constexpr uint8_t kUntouched = 0x5A;

std::mt19937 rng(20261226);
int failures = 0, sectionFailures = 0;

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
template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = test::sharedBuffer(backend, values.size() * sizeof(T));
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}
template <class T> const T *contents(const MetalBuffer &buffer) { return static_cast<const T *>(buffer.contents()); }

// A projection of segments of these formats and widths, each of a model's magnitude; F32 for a width without a format.
struct Part final {
  std::optional<Fmt> format;
  uint32_t outputs;
};
Projection projection(MetalBackend &backend, const std::vector<Part> &parts, uint32_t padding = 0) {
  BlockWeights weights;
  uint32_t outputs = 0;
  for (const auto &[format, count] : parts) {
    QuantizedSegment segment;
    if (format) {
      std::uniform_real_distribution<float> range = gguf_reference::scaleRange(*format);
      const std::vector<uint8_t> native = gguf_reference::makeNative(
          *format, count, kInputs, rng, [&] { return gguf_reference::f2h(range(rng) / 32); });
      const gguf_reference::Packed packed = gguf_reference::repack(*format, native, count, kInputs, nullptr);
      segment = QuantizedSegment::planes(*format, count, kInputs, upload(backend, packed.w0),
                                         kQuantFormats[*format].plane1_bytes ? upload(backend, packed.w1)
                                                                             : MetalBuffer{},
                                         upload(backend, packed.meta));
    } else {
      std::normal_distribution<float> normal(0.0f, 0.02f);
      std::vector<float> values(uint64_t{count} * kInputs);
      for (float &value : values) value = normal(rng);
      segment = QuantizedSegment::floats(count, kInputs, upload(backend, values));
    }
    segment.columnOffset = outputs;
    outputs += count;
    weights.segments.push_back(std::move(segment));
  }
  return Projection(outputs + padding, kInputs, std::move(weights));
}

// Layers of two widths, as a hybrid model's scan and attention mixers have, the wider padded.
struct Model final {
  std::vector<Projection> projections;
  [[nodiscard]] std::vector<const Projection *> layers() const {
    std::vector<const Projection *> result;
    for (const Projection &projection : projections) result.push_back(&projection);
    return result;
  }
};
Model hybrid(MetalBackend &backend) {
  using namespace gguf_reference;
  Model model;
  const std::array<std::vector<Part>, kLayers> layers{{{{Q80, 960}, {std::nullopt, 96}},
                                                       {{Q4K, 512}, {Q5K, 256}},
                                                       {{Q5K, 640}, {Q80, 320}, {std::nullopt, 96}},
                                                       {{Q80, 768}}}};
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    model.projections.push_back(projection(backend, layers[layer], layer % 2 ? 0 : 32));
  return model;
}

// Normalized rows: normal values with a few outliers, a quiet row and a row of zeros.
MetalBuffer normalizedRows(MetalBackend &backend, uint32_t rows) {
  std::normal_distribution<float> normal;
  std::vector<uint16_t> x(uint64_t{rows} * kInputs);
  for (uint64_t i = 0; i < x.size(); ++i) {
    const uint64_t row = i / kInputs;
    const float scale = row == 7 ? 0.0f : row == 11 ? 1e-4f : i % 997 ? 1.0f : 40.0f;
    x[i] = floatToBf16(normal(rng) * scale);
  }
  return upload(backend, x);
}

// The projections of each layer after the first of two chunks, taking turns as a target's layers do.
struct Forward final {
  bool usable = false;
  // By layer, chunk.
  std::vector<std::array<std::vector<uint16_t>, AneMixers::kChunks>> outputs;
  double milliseconds = 0.0;
};
Forward forward(MetalBackend &backend, const Linear &linear, const Model &model, AneMixers *split,
                const std::array<MetalBuffer, 2> &inputs, std::array<uint32_t, 2> rows) {
  const auto part = [&] { return test::sharedBuffer(backend, 1 << 20); };
  const LinearScratch scratch{.input = part(), .sums = part(), .partials = part(), .counters = part()};
  const uint32_t total = rows[0] + rows[1];
  const bool splits = split && split->splits(total);
  CommandGraph graph;
  std::vector<std::array<MetalBuffer, 2>> outputs(kLayers);
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    for (uint32_t chunk = 0; chunk < 2; ++chunk)
      outputs[layer][chunk] =
          filled(backend, uint64_t{(rows[chunk] + 31) / 32 * 32} * model.projections[layer].outputSize * sizeof(uint16_t),
                 kUntouched);
  if (split) static_cast<void>(split->begin(total));
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    for (uint32_t chunk = 0; chunk < 2; ++chunk) {
      if (splits && split->handed(chunk)) {
        if (const Projection *const rest = split->rest(chunk))
          linear.addProjection(graph, inputs[chunk], *rest, outputs[layer][chunk], rows[chunk], scratch);
        split->take(graph, chunk, outputs[layer][chunk]);
      } else
        linear.addProjection(graph, inputs[chunk], model.projections[layer], outputs[layer][chunk], rows[chunk], scratch);
      if (splits && layer + 1 < kLayers) split->hand(graph, layer + 1, chunk, inputs[chunk], rows[chunk]);
    }
  Forward result;
  const auto start = AwakeClock::now();
  if (split) {
    const metal::CommandTiming timing = split->commit(graph, {}).wait();
    result.usable = split->finish(timing);
  } else {
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    result.usable = true;
  }
  result.milliseconds = millisecondsSince(start);
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    auto &both = result.outputs.emplace_back();
    for (uint32_t chunk = 0; chunk < 2; ++chunk) {
      const uint16_t *values = contents<uint16_t>(outputs[layer][chunk]);
      both[chunk].assign(values, values + uint64_t{rows[chunk]} * model.projections[layer].outputSize);
    }
  }
  return result;
}
uint32_t filledColumns(const Projection &projection) {
  const QuantizedSegment &last = projection.blocks().segments.back();
  return last.columnOffset + last.outputSize;
}
// Of the columns from `first` on and before `columns`; 0 for none.
double difference(const Model &model, uint32_t layer, const std::vector<uint16_t> &expected,
                  const std::vector<uint16_t> &got, uint32_t columns, uint32_t first = 0) {
  const uint32_t stride = model.projections[layer].outputSize;
  double apart = 0.0, whole = 0.0;
  for (uint64_t at = 0; at < expected.size(); ++at) {
    if (at % stride < first || at % stride >= columns) continue;
    const double exact = bf16ToFloat(expected[at]), value = bf16ToFloat(got[at]);
    apart += (value - exact) * (value - exact);
    whole += exact * exact;
  }
  return whole ? std::sqrt(apart / whole) : 0.0;
}
// The GPU's part of each layer at `share`, by itself; a layer the engine takes whole stays whole.
Model restOf(MetalBackend &backend, const Model &model, double share) {
  Model rest;
  for (const Projection &projection : model.projections) {
    const uint32_t columns = AneMixers::columnsOf(projection, share);
    rest.projections.push_back(columns < filledColumns(projection) ? projection.columnsFrom(backend, columns)
                                                                   : projection);
  }
  return rest;
}

std::unique_ptr<AneMixers> splitOf(MetalBackend &backend, const Model &model,
                                   uint32_t minimumRows = AneMixers::kMinimumRows,
                                   const std::vector<const Projection *> &outputs = {}, double share = 1.0) {
  return std::make_unique<AneMixers>(backend, model.layers(), minimumRows, std::function<bool()>{}, outputs,
                                     AneMixers::Shares{share, share});
}
std::string percent(double share) { return std::to_string(std::lround(100.0 * share)) + "%"; }

// The hybrid's layers are cut inside each of their segments, of planes and of plain rows, and between every two.
constexpr std::array kShares{0.97, 0.91, 0.75, 0.67, 0.61, 0.4, 0.25};

// Each format's weights rounded to fp16, from the planes' own row and input on, and nothing past them.
void weights(MetalBackend &backend) {
  using namespace gguf_reference;
  constexpr uint32_t kRows = 64, kFirst = 5, kTaken = 19, kInput = 256, kWidth = 512, kStride = 544;
  for (const Fmt format : {Q80, Q4K, Q5K, Q6K}) {
    const std::vector<uint8_t> native = makeNative(format, kRows, kInputs, rng);
    const Packed packed = repack(format, native, kRows, kInputs, nullptr);
    const MetalBuffer meta = upload(backend, packed.meta),
                      plane1 = kQuantFormats[format].plane1_bytes ? upload(backend, packed.w1) : meta;
    const MetalBuffer output = filled(backend, uint64_t{kTaken + 1} * kStride * sizeof(_Float16), kUntouched);
    CommandGraph graph;
    graph.add("ane_mixer_weights_gguf", {upload(backend, packed.w0), plane1, meta, output},
              AneMixerWeightParams{kInputs / 32, kFirst, kInput, kWidth, kStride, kTaken, 4.0f},
              {(kTaken + ANE_FFN_WEIGHT_ROWS - 1) / ANE_FFN_WEIGHT_ROWS, kWidth / ANE_FFN_ROTATION_UNIT, 1},
              {ANE_FFN_WEIGHT_THREADS, 1, 1});
    graph.specialize({{ANE_FFN_CONSTANT_FORMAT, uint32_t(format)}});
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    std::vector<float> values(kInputs);
    const auto *got = contents<_Float16>(output);
    const auto *bytes = contents<uint8_t>(output);
    for (uint32_t row = 0; row <= kTaken; ++row) {
      rowValues(format, native.data() + uint64_t{std::min(row + kFirst, kRows - 1)} * rowBytes(format, kInputs), kInputs,
                values.data());
      for (uint32_t i = 0; i < kStride; ++i) {
        const uint64_t at = uint64_t{row} * kStride + i;
        if (row == kTaken || i >= kWidth) {
          if (bytes[2 * at] != kUntouched) fail(std::string(fmtName(format)) + ": wrote past its rows or inputs");
        } else if (const float exact = 4.0f * values[kInput + i];
                   std::fabs(float(got[at]) - exact) > 0x1p-10f * std::fabs(exact) + 0x1p-24f) {
          fail(std::string(fmtName(format)) + " row " + std::to_string(row) + " input " + std::to_string(i) + ": " +
               std::to_string(float(got[at])) + " for " + std::to_string(values[kInput + i]));
        }
      }
    }
  }
  section("weights: every format's values times a factor in fp16, from any row and input");
}

// A row of the split comes out as the GPU projects it, whatever its chunk's rows, its place and its company. The GPU's
// own columns take the tile that suits their number and the chunk's rows, so their bits are those of the same columns
// projected alone in as many rows.
void computes(MetalBackend &backend, const Linear &linear, const Model &model, double share) {
  const auto split = splitOf(backend, model, AneMixers::kMinimumRows, {}, share);
  const std::string of = "projections at " + percent(share) + ": ";
  const std::array<MetalBuffer, 2> inputs{normalizedRows(backend, kChunkRows), normalizedRows(backend, kChunkRows)};
  const Model rest = restOf(backend, model, share);
  std::array<std::vector<uint16_t>, kLayers> whole;
  for (const std::array<uint32_t, 2> rows :
       {std::array{2048u, 2048u}, {256u, 256u}, {1056u, 1024u}, {704u, 673u}, {2048u, 9u}}) {
    const std::string label = std::to_string(rows[0]) + " and " + std::to_string(rows[1]) + " rows";
    const Forward gpu = forward(backend, linear, model, nullptr, inputs, rows);
    const Forward own = forward(backend, linear, rest, nullptr, inputs, rows);
    const Forward got = forward(backend, linear, model, split.get(), inputs, rows);
    if (!got.usable) fail(label + ": unusable: " + split->reason());
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (uint32_t chunk = 0; chunk < 2; ++chunk) {
        const std::vector<uint16_t> &output = got.outputs[layer][chunk];
        const uint32_t stride = model.projections[layer].outputSize,
                       columns = AneMixers::columnsOf(model.projections[layer], share);
        for (const auto &[first, last] : {std::pair{0u, columns}, {columns, filledColumns(model.projections[layer])}})
          if (const double error = difference(model, layer, gpu.outputs[layer][chunk], output, last, first);
              !(error <= kMaximumError))
            fail(label + ", layer " + std::to_string(layer) + ": columns from " + std::to_string(first) + " are " +
                 std::to_string(100.0 * error) + "% from the GPU");
        // Those past the segments are nobody's. The first layer is the GPU's.
        if (!layer) continue;
        for (uint64_t at = 0; at < output.size(); ++at)
          if (at % stride >= columns && output[at] != own.outputs[layer][chunk][at]) {
            fail(label + ", layer " + std::to_string(layer) + ": column " + std::to_string(at % stride) + " of the GPU's " +
                 std::to_string(stride - columns) + " differs from the same columns projected alone");
            break;
          }
        if (chunk) continue;
        if (whole[layer].empty()) whole[layer] = output;
        for (uint64_t at = 0; at < output.size(); ++at)
          if (at % stride < columns && output[at] != whole[layer][at]) {
            fail(label + ", layer " + std::to_string(layer) + ": a row's bits follow its chunk's rows");
            break;
          }
      }
  }
  section(of + "within 1% of the GPU's in both chunks, the engine's the same bits in chunks of any rows");

  // The same rows as the other chunk, beside other rows.
  const Forward turned = forward(backend, linear, model, split.get(), {inputs[1], inputs[0]}, {2048, 2048});
  for (uint32_t layer = 1; layer < kLayers; ++layer)
    if (turned.outputs[layer][1] != whole[layer]) fail("layer " + std::to_string(layer) + " differs as the second chunk");
  section(of + "the same bits in either chunk");

  // The other side has surfaces, programs and lanes of its own but computes the same, in every chunk.
  const auto sides = splitOf(backend, model, AneMixers::kMinimumRows, model.layers(), share);
  const LinearScratch scratch{.input = test::sharedBuffer(backend, 1 << 20),
                              .sums = test::sharedBuffer(backend, 1 << 20)};
  static_cast<void>(sides->begin(4 * kChunkRows));
  CommandGraph graph;
  std::array<MetalBuffer, AneMixers::kChunks> plain, added;
  const uint32_t width = model.projections[1].outputSize, columns = filledColumns(model.projections[1]);
  const uint64_t bytes = uint64_t{kChunkRows} * width * sizeof(uint16_t);
  std::vector<uint16_t> residual(uint64_t{kChunkRows} * width);
  for (uint16_t &value : residual) value = floatToBf16(std::normal_distribution<float>()(rng));
  const MetalBuffer residuals = upload(backend, residual);
  using Side = AneMixers::Side;
  for (const bool adds : {false, true}) {
    for (uint32_t chunk = 0; chunk < AneMixers::kChunks; ++chunk) {
      const MetalBuffer to = (adds ? added : plain)[chunk] = test::sharedBuffer(backend, bytes);
      sides->hand(graph, 1, chunk, inputs[0], kChunkRows, Side::Output);
      const Projection *const rest = sides->rest(chunk, Side::Output);
      if (rest && adds)
        linear.addResidualProjection(graph, inputs[0], *rest, residuals, to, kChunkRows, scratch);
      else if (rest)
        linear.addProjection(graph, inputs[0], *rest, to, kChunkRows, scratch);
    }
    for (uint32_t chunk = 0; chunk < AneMixers::kChunks; ++chunk)
      sides->take(graph, chunk, (adds ? added : plain)[chunk], Side::Output, adds ? residuals : MetalBuffer{});
  }
  if (!sides->finish(sides->commit(graph, {}).wait())) fail("the outputs' side: unusable: " + sides->reason());
  for (uint32_t chunk = 0; chunk < AneMixers::kChunks; ++chunk) {
    const uint16_t *one = contents<uint16_t>(plain[chunk]), *sum = contents<uint16_t>(added[chunk]);
    for (uint64_t at = 0; at < residual.size(); ++at) {
      if (at % width >= columns) continue;
      if (one[at] != whole[1][at]) return fail("the outputs' side computes other bits than the inputs'");
      const float value = bf16ToFloat(one[at]), exact = bf16ToFloat(residual[at]) + value;
      if (std::fabs(bf16ToFloat(sum[at]) - exact) > 0x1p-7f * (std::fabs(exact) + std::fabs(value)))
        return fail("a residual was not added");
    }
  }
  section(of + "the same bits from the outputs' side in each of four chunks, added once to a residual where given");

  // A side built again after a command of four chunks, which stage weights apart, computes what the first build does.
  sides->setShares({share, share == 0.5 ? 1.0 : 0.5}, {});
  sides->setShares({share, share}, {});
  static_cast<void>(sides->begin(4 * kChunkRows));
  CommandGraph rebuilt;
  std::array<MetalBuffer, kLayers> after;
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    after[layer] = test::sharedBuffer(backend, uint64_t{kChunkRows} * model.projections[layer].outputSize * 2);
    sides->hand(rebuilt, layer, 0, inputs[0], kChunkRows, Side::Output);
    if (const Projection *const rest = sides->rest(0, Side::Output))
      linear.addProjection(rebuilt, inputs[0], *rest, after[layer], kChunkRows, scratch);
    sides->take(rebuilt, 0, after[layer], Side::Output);
  }
  if (!sides->finish(sides->commit(rebuilt, {}).wait())) fail("the outputs' side built again: " + sides->reason());
  for (uint32_t layer = 1; layer < kLayers; ++layer) {
    const uint32_t stride = model.projections[layer].outputSize, filled = filledColumns(model.projections[layer]);
    for (uint64_t at = 0; at < whole[layer].size(); ++at)
      if (at % stride < filled && contents<uint16_t>(after[layer])[at] != whole[layer][at]) {
        fail("layer " + std::to_string(layer) + " of a side built again computes other bits");
        break;
      }
  }
  section(of + "the same bits from a side built again after a command of four chunks");

  // Without its outputs the split holds no more than one made without them, and its inputs compute the same bits.
  sides->dropOutputs();
  sides->dropOutputs();
  if (sides->takesOutputs() || sides->mostRows() != AneMixers::kPairRows ||
      sides->allocatedBytes() > AneMixers::plannedBytes(model.layers(), {}, {share, share}))
    fail("without its outputs the split still holds " + std::to_string(sides->allocatedBytes()) + " bytes");
  static_cast<void>(sides->begin(2 * kChunkRows));
  CommandGraph alone;
  const MetalBuffer kept = test::sharedBuffer(backend, bytes);
  sides->hand(alone, 1, 0, inputs[0], kChunkRows);
  if (const Projection *const rest = sides->rest(0)) linear.addProjection(alone, inputs[0], *rest, kept, kChunkRows, scratch);
  sides->take(alone, 0, kept);
  if (!sides->finish(sides->commit(alone, {}).wait())) fail("the inputs without the outputs: " + sides->reason());
  for (uint64_t at = 0; at < whole[1].size(); ++at)
    if (at % width < columns && contents<uint16_t>(kept)[at] != whole[1][at]) {
      fail("the inputs compute other bits once the outputs are dropped");
      break;
    }
  section(of + "the outputs' memory back, and the same bits from the inputs alone");

  Model silent = model;
  BlockWeights zeros;
  zeros.segments.push_back(QuantizedSegment::floats(768, kInputs, filled(backend, 768 * kInputs * sizeof(float), 0)));
  silent.projections[kLayers - 1] = Projection(768, kInputs, std::move(zeros));
  const auto quiet = splitOf(backend, silent, AneMixers::kMinimumRows, {}, share);
  const Forward none = forward(backend, linear, silent, quiet.get(), inputs, {2048, 2048});
  for (const std::vector<uint16_t> &output : none.outputs[kLayers - 1])
    if (!none.usable || !std::ranges::all_of(output, [](uint16_t value) { return !(value & 0x7FFF); }))
      fail("a layer of zeros gave values");
  section(of + "zeros from a layer of zeros");

  if (!split->release()) fail("the idle split did not unload");
  split->restore();
  const Forward restored = forward(backend, linear, model, split.get(), inputs, {2048, 2048});
  for (uint32_t layer = 1; layer < kLayers; ++layer)
    if (!restored.usable || restored.outputs[layer][0] != whole[layer]) fail("another output after a release");
  section(of + "a release and a restore change no bit");

  // Other parts and back, as a start that looks for the best does.
  split->setShares({share == 0.5 ? 1.0 : 0.5, 1.0}, {});
  const Forward other = forward(backend, linear, model, split.get(), inputs, {2048, 2048});
  split->setShares({share, 1.0}, {});
  const Forward again = forward(backend, linear, model, split.get(), inputs, {2048, 2048});
  for (uint32_t layer = 1; layer < kLayers; ++layer)
    if (!other.usable || !again.usable || other.outputs[layer][0] == whole[layer] ||
        again.outputs[layer][0] != whole[layer])
      fail("a share set again computes other bits, or another share the same");
  section(of + "another share between two commands changes the bits, and the same one gives them back");

  // A trial of the first layers computes them as the build that serves does, from less, and the next build is whole.
  const uint64_t served = split->allocatedBytes();
  split->tryShares({share, 1.0}, 2, {});
  static_cast<void>(split->begin(2 * kChunkRows));
  CommandGraph trial;
  const MetalBuffer tried = test::sharedBuffer(backend, uint64_t{kChunkRows} * model.projections[1].outputSize * 2);
  const LinearScratch room{.input = test::sharedBuffer(backend, 1 << 20), .sums = test::sharedBuffer(backend, 1 << 20)};
  split->hand(trial, 1, 0, inputs[0], kChunkRows);
  if (const Projection *const rest = split->rest(0)) linear.addProjection(trial, inputs[0], *rest, tried, kChunkRows, room);
  split->take(trial, 0, tried);
  if (!split->finish(split->commit(trial, {}).wait())) fail("a trial: unusable: " + split->reason());
  for (uint64_t at = 0; at < whole[1].size(); ++at)
    if (at % model.projections[1].outputSize < filledColumns(model.projections[1]) &&
        contents<uint16_t>(tried)[at] != whole[1][at]) {
      fail("a trial computes other bits than the build that serves");
      break;
    }
  test::rejects([&] { split->tryShares({share, 1.0}, kLayers + 1, {}); }, "layers it does not have",
                "tried a share on layers it does not have");
  split->setShares({share, 1.0}, {});
  const Forward served2 = forward(backend, linear, model, split.get(), inputs, {2048, 2048});
  for (uint32_t layer = 1; layer < kLayers; ++layer)
    if (!served2.usable || served2.outputs[layer][0] != whole[layer]) fail("another output after a trial");
  if (split->allocatedBytes() != served) fail("a trial's memory stays");
  section(of + "a trial of two layers computes their bits, and the same share then serves every layer");

  // Between commands a request may take the split's memory, through the pool the ledger sees.
  const std::unique_ptr<AneSplit> held = splitOf(backend, model, AneMixers::kMinimumRows, model.layers(), share);
  bool idle = false;
  model::AneSplitPool pool(held, [&] { return idle; });
  AneMixers &elastic = *held->mixers();
  const auto allocated = [&] { return backend.refreshMemoryStats().allocatedBytes; };
  const uint64_t before = allocated(), unit = held->elasticBytes(), own = held->allocatedBytes();
  if (!unit || unit >= own) fail("the split counts none of its memory, or its status word too, as elastic");
  if (pool.state().currentBytes != unit || pool.state().releaseUnitBytes != unit || pool.state().growUnitBytes)
    fail("the pool does not hold the split's memory as one unit");
  if (pool.release(1) != unit || before - allocated() != unit || held->allocatedBytes() != own - unit)
    fail("the pool gave back other memory than it counts");
  if (held->splits(2 * kChunkRows)) fail("a split without memory takes a command");
  if (pool.state().currentBytes || pool.state().growUnitBytes != unit || pool.release(1))
    fail("an empty pool gives memory, or does not grow back");
  if (held->release()) fail("a split without memory unloaded its programs for idleness");
  idle = true;
  if (pool.state().growUnitBytes) fail("the split's memory comes back while the weights are released");
  idle = false;
  if (pool.grow([](uint64_t, const std::function<void()> &) { return metal::AllocationFailure::HostPressure; }) ||
      !held->gaveBack() || held->retired())
    fail("a refused growth changed the split");
  uint64_t asked = 0;
  if (!pool.grow([&](uint64_t wanted, const std::function<void()> &allocate) {
        asked = wanted;
        allocate();
        return metal::AllocationResult{};
      }) ||
      asked != unit || allocated() != before || !held->splits(2 * kChunkRows))
    fail("the split did not take its memory back");
  const Forward regrown = forward(backend, linear, model, &elastic, inputs, {2048, 2048});
  for (uint32_t layer = 1; layer < kLayers; ++layer)
    if (!regrown.usable || regrown.outputs[layer][0] != whole[layer]) fail("another output once its memory came back");
  section("projections: the split gives its memory back whole and takes it again, and no bit changes");

  const MetalBuffer normalized = normalizedRows(backend, kChunkRows),
                    projected = test::sharedBuffer(backend, uint64_t{kChunkRows} * 1088 * sizeof(uint16_t));
  if (const double error = split->verify(linear, normalized, projected, {}); !(error > 0.0 && error <= kMaximumError))
    fail("verify returned " + std::to_string(error));
  section("verify at " + percent(share) + ": every function and the GPU's columns against the GPU's projections");
}

// Which projections and commands it takes, and what it plans for them.
void takes(MetalBackend &backend) {
  const Model model = hybrid(backend);
  const auto refuses = [&](const std::vector<const Projection *> &layers, const char *what) {
    const char *reason = AneMixers::unsupported(layers);
    if (!reason) fail(std::string("takes ") + what);
    test::rejects([&] { static_cast<void>(AneMixers(backend, layers, AneMixers::kMinimumRows, {})); },
                  reason ? reason : "", std::string("was built of ") + what);
  };
  if (const char *reason = AneMixers::unsupported(model.layers())) fail(std::string("refused a hybrid: ") + reason);
  refuses({}, "no layers");
  Projection updated = model.projections[0];
  updated.lora.rank = 8;
  refuses({&updated, &model.projections[1]}, "a LoRA update");
  const Projection third = projection(backend, {{gguf_reference::Q80, 512}});
  refuses({&model.projections[0], &model.projections[1], &third}, "three widths");
  section("takes: layers of two widths, without LoRA updates");

  const auto split = splitOf(backend, model, 1024);
  if (split->allocatedBytes() > AneMixers::plannedBytes(model.layers()) || !split->allocatedBytes())
    fail("holds " + std::to_string(split->allocatedBytes()) + " bytes of " +
         std::to_string(AneMixers::plannedBytes(model.layers())) + " planned");
  if (split->splits(1023) || !split->splits(1024) || !split->splits(4096) || split->splits(4097))
    fail("takes other rows than 1,024 to 4,096");
  for (const auto [rows, first] : {std::pair{1024u, 512u}, {1025u, 544u}, {2049u, 1056u}, {4095u, 2048u}, {4096u, 2048u}})
    if (split->firstStepRows(rows) != first)
      fail(std::to_string(rows) + " rows start with a chunk of " + std::to_string(split->firstStepRows(rows)));
  if (split->firstStepRows(1000) != 1000 || split->firstStepRows(6000) != kChunkRows)
    fail("cuts a command it does not take");
  section("takes: commands of its least rows to two chunks, in halves of whole tiles");

  const auto longer = splitOf(backend, model, 1024, model.layers());
  if (longer->allocatedBytes() > AneMixers::plannedBytes(model.layers(), model.layers()))
    fail("the outputs take more than planned");
  longer->setOutputRows(4096);
  if (!longer->splits(AneMixers::kMaximumRows) || longer->splits(AneMixers::kMaximumRows + 1))
    fail("takes other rows with the outputs than up to four chunks");
  for (const auto [rows, chunks, first] :
       {std::tuple{4095u, 2u, 2048u}, {4096u, 3u, 1376u}, {6144u, 3u, 2048u}, {6145u, 4u, 1568u}, {8192u, 4u, 2048u}})
    if (longer->chunksOf(rows) != chunks || longer->firstStepRows(rows) != first)
      fail(std::to_string(rows) + " rows run in " + std::to_string(longer->chunksOf(rows)) + " chunks from " +
           std::to_string(longer->firstStepRows(rows)) + " rows");
  // Lanes that end a chunk short of its room may take one more; two chunks take none.
  if (!longer->takesChunks(6141, 4) || longer->takesChunks(6141, 5) || longer->takesChunks(6141, 2) ||
      longer->takesChunks(4095, 3))
    fail("takes other numbers of chunks than a command is cut into");
  // Whatever rows the outputs serve from, no chunk passes the rows an arena holds.
  for (const uint32_t least : {0u, 3072u, 4097u, 6000u, AneMixers::kMaximumRows, AneMixers::kMaximumRows + 1}) {
    longer->setOutputRows(least);
    for (uint32_t rows = longer->minimumRows(); longer->splits(rows); ++rows)
      if (longer->firstStepRows(rows) > kChunkRows)
        return fail("with the outputs from " + std::to_string(least) + " rows, " + std::to_string(rows) +
                    " rows start with a chunk of " + std::to_string(longer->firstStepRows(rows)));
  }
  const std::vector<const Projection *> many(AneMixers::kMostOutputLayers + 1, &model.projections[0]);
  if (AneMixers::unsupported(many)) fail("refused the inputs of many layers");
  if (!AneMixers::unsupported(many, AneMixers::Side::Output))
    fail("took more outputs than a command holds buffers for");
  longer->setOutputRows(AneMixers::kMaximumRows + 1);
  if (longer->splits(AneMixers::kPairRows + 1)) fail("takes more than two chunks without the outputs");
  section("takes: with the outputs three or four chunks from the rows it is told");

  // Each share's memory is what it plans, and less than a larger one's.
  uint64_t more = AneMixers::plannedBytes(model.layers(), model.layers()) + 1;
  for (const double share : {1.0, 0.75, 0.5, 0.25}) {
    const AneMixers::Shares shares{share, share};
    longer->setShares(shares, {});
    const uint64_t planned = AneMixers::plannedBytes(model.layers(), model.layers(), shares);
    if (longer->allocatedBytes() > planned || planned >= more || longer->shares() != shares)
      fail(percent(share) + " holds " + std::to_string(longer->allocatedBytes()) + " bytes of " +
           std::to_string(planned) + " planned, a larger share " + std::to_string(more));
    more = planned;
    for (const Projection &projection : model.projections)
      if (const uint32_t columns = AneMixers::columnsOf(projection, share);
          share < 1.0 && (columns % QUANT_TILE_ROWS || std::fabs(columns - share * filledColumns(projection)) > 32.0))
        fail(percent(share) + " takes " + std::to_string(columns) + " columns");
  }
  for (const double share : {0.0, 0.24, 1.01, std::nan("")})
    test::rejects([&] { longer->setShares({1.0, share}, {}); }, "from a quarter to all",
                  "took a share out of its range");
  if (longer->retired()) fail("a share out of its range stopped the split");
  section("takes: a share of the columns in whole tiles, with the memory that it plans");

  const std::vector<const Projection *> first{&model.projections[0]};
  const Linear on(backend.capabilities(), Int8Activations::On, StepKind::Prefill),
      off(backend.capabilities(), Int8Activations::Off, StepKind::Prefill);
  if (AneMixers::calibrationKey(model.layers(), on) == AneMixers::calibrationKey(first, on))
    fail("two models share a calibration");
  if (AneMixers::calibrationKey(model.layers(), on) == AneMixers::calibrationKey(model.layers(), off))
    fail("int8 activations on and off share a calibration key");
  CommandGraph graph;
  const MetalBuffer rows = normalizedRows(backend, 512);
  static_cast<void>(split->begin(1024));
  split->hand(graph, 1, 0, rows, 512);
  test::rejects([&] { split->hand(graph, 2, 0, rows, 512); }, "before it took", "handed a chunk over twice");
  test::rejects([&] { split->take(graph, 1, rows); }, "did not hand over", "took rows it never handed over");
  test::rejects([&] { static_cast<void>(split->rest(1)); }, "did not hand over",
                "has a rest of rows it was never handed");
  test::rejects([&] { split->setShares({0.5, 0.5}, {}); }, "unfinished", "changed its shares inside a command");
  test::rejects([&] { static_cast<void>(split->commit(graph, {})); }, "did not take", "committed rows not taken");
  section("takes: each chunk's rows handed over once and taken once");
}

// A fault stops the split within the hand-over's bound without failing its command. The next command runs without it.
void faults(MetalBackend &backend, const Linear &linear) {
  const Model model = hybrid(backend);
  const std::array<MetalBuffer, 2> inputs{normalizedRows(backend, kChunkRows), normalizedRows(backend, kChunkRows)};
  struct Fault final {
    const char *name;
    Faults (*arm)(uint64_t evaluation);
    const char *reason;
  };
  const Fault kinds[] = {
      {"a throwing enqueue", [](uint64_t at) { return Faults{.throwingEnqueue = at}; }, "could not start"},
      {"a failed evaluation", [](uint64_t at) { return Faults{.failingEvaluation = at}; }, "an evaluation failed"},
      {"a stalled evaluation", [](uint64_t at) { return Faults{.stalledEvaluation = at}; }, "did not complete"},
      {"an infinite output", [](uint64_t at) { return Faults{.poisonedEvaluation = at}; }, "not finite"},
  };
  const Forward alone = forward(backend, linear, model, nullptr, inputs, {256, 256});
  for (const Fault &kind : kinds) {
    // The first program has the functions of the fewest rows; its evaluations are two a layer after the first.
    for (const auto &[at, share] : {std::pair<uint64_t, double>{1, 1.0}, {2, 1.0}, {6, 1.0}, {1, 0.75}, {6, 0.4}}) {
      ane::ProgramInstrumentation::arm(kind.arm(at));
      const auto split = splitOf(backend, model, AneMixers::kMinimumRows, {}, share);
      const std::string label =
          std::string(kind.name) + " at evaluation " + std::to_string(at) + " with " + percent(share);
      const Forward faulted = forward(backend, linear, model, split.get(), inputs, {256, 256});
      if (faulted.usable) fail(label + ": the results were usable");
      if (!split->retired() || split->splits(1024)) fail(label + ": the split did not stop");
      if (split->reason().find(kind.reason) == std::string::npos) fail(label + ": stopped for " + split->reason());
      if (!backend.healthy()) fail(label + ": the backend is unhealthy: " + backend.unhealthyReason());
      if (!(faulted.milliseconds < 4000.0)) fail(label + ": took " + std::to_string(faulted.milliseconds) + " ms");
      const Forward after = forward(backend, linear, model, split.get(), inputs, {256, 256});
      if (!after.usable || after.outputs != alone.outputs)
        fail(label + ": the command after it is not the GPU alone's, or not usable");
    }
    section(std::string("faults: ") + kind.name + " stops the split, and the next command runs once on the GPU");
  }

  // A Neural Engine slower than the GPU alone's whole layers pauses the split, and a losing probe stops it.
  ane::ProgramInstrumentation::arm({.lag = std::chrono::milliseconds(40)});
  const auto slow = splitOf(backend, model);
  slow->setBreaker(ane_ffn::Breaker({{{512, 1.0}, {4096, 8.0}}}, 0.0), AwakeClock::duration::zero());
  for (uint32_t command = 1; command <= 3; ++command) {
    const bool splits = slow->splits(512);
    const Forward got = forward(backend, linear, model, slow.get(), inputs, {256, 256});
    if (!got.usable || splits != (command != 2))
      fail("a slow Neural Engine, command " + std::to_string(command) + (splits ? " split" : " did not split"));
  }
  if (!slow->retired() || slow->reason().find("losing to the GPU alone") == std::string::npos)
    fail("a slow Neural Engine: " + (slow->retired() ? "stopped for " + slow->reason() : std::string("did not stop")));
  section("faults: a Neural Engine slower than the GPU alone pauses the split, and stops it at the losing probe");

  const auto unsubmitted = splitOf(backend, model);
  CommandGraph graph;
  const MetalBuffer output = test::sharedBuffer(backend, uint64_t{512} * 1088 * sizeof(uint16_t));
  static_cast<void>(unsubmitted->begin(1024));
  unsubmitted->hand(graph, 1, 0, inputs[0], 512);
  unsubmitted->take(graph, 0, output);
  graph.add("ane_mixer_no_such_kernel", {output}, {1, 1, 1});
  test::rejects([&] { static_cast<void>(unsubmitted->commit(graph, {})); }, "ane_mixer_no_such_kernel",
                "a command of a kernel the library lacks was submitted");
  if (!unsubmitted->retired() || !unsubmitted->reason().starts_with("its Metal command was not submitted"))
    fail("a submission that throws did not stop the split");
  section("faults: a command whose submission throws starts no evaluation and stops the split");
}

} // namespace

int main(int argc, char **argv) {
  const std::string_view mode = argc == 3 ? argv[2] : "";
  if (mode != "kernels" && mode != "split" && mode != "faults") {
    std::cerr << "usage: ane-mixers METALLIB kernels|split|faults\n";
    return 2;
  }
  try {
    MetalBackend backend(argv[1]);
    const Linear linear(backend.capabilities(), Int8Activations::Off, StepKind::Prefill);
    if (mode == "kernels") {
      weights(backend);
    } else if (mode == "split") {
      takes(backend);
      const Model model = hybrid(backend);
      computes(backend, linear, model, 1.0);
      for (const double share : kShares) computes(backend, linear, model, share);
    } else {
      faults(backend, linear);
    }
  } catch (const std::exception &error) {
    std::cout << "FAIL " << error.what() << '\n';
    return 1;
  }
  if (failures) {
    std::cout << failures << " failures\n";
    return 1;
  }
  std::cout << "ane-mixers " << mode << ": all checks passed\n";
  return 0;
}
