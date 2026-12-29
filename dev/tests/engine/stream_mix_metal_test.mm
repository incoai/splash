#include "LinearInputReference.hpp"
#include "NormReference.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/StreamMix.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// Streams mixed by constants, against fp64: writes that wait for one pass give what a pass for each would, to a pass that
// does not store them too.

namespace {

using namespace splash;
using ops::FloatOutput;
using ops::LinearInput;
using test::require;

constexpr uint32_t kRows = 43, kTiles = (kRows + 7) / 8, kStorage = ops::prefillStorageRows(kRows);

struct Case final {
  uint32_t hidden, streams;
  size_t writes, reads;
  bool stores;
  LinearInput layout;
  FloatOutput element;
};

metal::MetalBuffer random(metal::MetalBackend &backend, uint64_t values, FloatOutput element, std::mt19937 &rng) {
  std::normal_distribution<float> normal;
  const bool wide = element == FloatOutput::Float32;
  const metal::MetalBuffer buffer = test::sharedBuffer(backend, values * (wide ? 4 : 2));
  for (uint64_t i = 0; i < values; ++i)
    if (wide) static_cast<float *>(buffer.contents())[i] = normal(rng);
    else static_cast<uint16_t *>(buffer.contents())[i] = test::floatToBf16(normal(rng));
  return buffer;
}

std::vector<double> valuesOf(const metal::MetalBuffer &buffer, uint64_t values, FloatOutput element) {
  std::vector<double> result(values);
  const void *from = buffer.contents();
  for (uint64_t i = 0; i < values; ++i)
    result[i] = element == FloatOutput::Float32 ? static_cast<const float *>(from)[i]
                                                : test::bf16ToFloat(static_cast<const uint16_t *>(from)[i]);
  return result;
}

// The codes and scales that the quantizer writes from the same rows, and the terms within an fp16 rounding of them.
void checkInt8Rows(metal::MetalBackend &backend, const ops::StreamOutput &to, uint32_t hidden,
                   const std::string &what) {
  const metal::MetalBuffer codes = test::sharedBuffer(backend, to.scratch.input.sizeBytes()),
                           sums = test::sharedBuffer(backend, to.scratch.sums.sizeBytes());
  metal::CommandGraph graph;
  ops::addGgufPrefillInt8Quantize(graph, to.rows, codes, sums, hidden, kRows, kStorage, to.layout);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto bytes = [](const metal::MetalBuffer &buffer) { return static_cast<const uint8_t *>(buffer.contents()); };
  for (uint32_t row = 0; row < kRows; ++row) {
    for (uint32_t k = 0; k < hidden; ++k) {
      const uint64_t at = gguf_int8_tiles_codes(hidden / 32, row, k);
      require(bytes(to.scratch.input)[at] == bytes(codes)[at], what + ": a code differs from the quantizer's");
    }
    const auto same = [&](uint64_t at) {
      return !std::memcmp(bytes(to.scratch.sums) + at * 4, bytes(sums) + at * 4, sizeof(float));
    };
    const uint64_t terms = gguf_prefill_int8_scale_bytes(hidden, kStorage) / 2,
                   units = gguf_int8_tiles_units_offset(hidden, kStorage) / 4;
    for (uint32_t group = 0; group < hidden / 32; ++group) {
      const uint64_t at = gguf_int8_tiles_scale(hidden / 32, row, group);
      require(same(at) && same(units + gguf_int8_tiles_scale(gguf_int8_tiles_units(hidden), row,
                                                             group / GGUF_PREFILL_INT8_TERMS)),
              what + ": a scale differs from the quantizer's");
      const auto term = [&](const metal::MetalBuffer &buffer) {
        return float(static_cast<const __fp16 *>(buffer.contents())[terms + at]);
      };
      require(std::fabs(term(to.scratch.sums) - term(sums)) <= 0x1p-10f * std::fabs(term(sums)),
              what + ": a term differs from the quantizer's");
    }
  }
}

// Rows of `sums` normed, one rounding from fp64, and their table or int8 rows the consumer's own.
void checkOutput(metal::MetalBackend &backend, const ops::StreamOutput &to, const std::vector<double> &sums,
                 uint32_t hidden, const std::string &what) {
  const auto *got = static_cast<const uint16_t *>(to.rows.contents());
  for (uint32_t row = 0; row < kRows; ++row) {
    const double *x = sums.data() + uint64_t{row} * hidden;
    double squares = 0;
    for (uint32_t c = 0; c < hidden; ++c) squares += x[c] * x[c];
    const double inverse = 1 / std::sqrt(squares / hidden + to.norm.epsilon);
    for (uint32_t c = 0; c < hidden; ++c) {
      const double exact = x[c] * inverse * test::normWeight(to.norm, c);
      // What cancels between the streams leaves fp32 noise of their size.
      require(std::fabs(test::bf16ToFloat(got[uint64_t{row} * hidden + c]) - exact) <=
                  0.5 * test::ulpBf16(float(exact)) * (1 + 1.0 / 256) + 0x1p-20,
              what + ": a value is not fp64's rounded once");
    }
  }
  if (to.layout == LinearInput::Plain) return;
  if (to.layout >= LinearInput::Int8Tiles) return checkInt8Rows(backend, to, hidden, what);
  const metal::MetalBuffer table = test::sharedBuffer(backend, to.scratch.input.sizeBytes()),
                           tableSums = test::sharedBuffer(backend, to.scratch.sums.sizeBytes());
  metal::CommandGraph graph;
  test::addReferencePreparation(graph, to.layout, to.rows, table, tableSums, hidden, kTiles);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *sumsGot = static_cast<const float *>(to.scratch.sums.contents()),
             *sumsWanted = static_cast<const float *>(tableSums.contents());
  require(!std::memcmp(to.scratch.input.contents(), table.contents(), table.sizeBytes()) &&
              std::equal(sumsGot, sumsGot + tableSums.sizeBytes() / 4, sumsWanted),
          what + ": the table differs from its rows' preparation");
}

void check(metal::MetalBackend &backend, const Case &c, std::mt19937 &rng) {
  const std::string what = std::to_string(c.writes) + " writes, " + std::to_string(c.reads) + " reads" +
                           (c.stores ? "" : ", not stored,") + " of " + std::to_string(c.streams) + " streams of " +
                           std::to_string(c.hidden) + (c.element == FloatOutput::Float32 ? " fp32" : " bf16") +
                           (c.layout == LinearInput::Plain     ? ""
                            : c.layout == LinearInput::Table16 ? ", with tables"
                                                               : ", with int8 rows");
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  const uint64_t values = uint64_t{kRows} * c.hidden;
  const auto factors = [&](float scale) {
    ops::StreamFactors result{};
    for (float &factor : result) factor = scale * unit(rng);
    return result;
  };
  const auto output = [&] {
    const metal::MetalBuffer rows = test::sharedBuffer(backend, uint64_t{kTiles} * 8 * c.hidden * 2);
    ops::StreamOutput to{test::makeNormWeights(backend, c.hidden, true, [&](uint32_t) { return 0.5f + unit(rng); },
                                               SPLASH_RMS_EPSILON_E5),
                         rows};
    std::memset(rows.contents(), 0, rows.sizeBytes());
    if (c.layout == LinearInput::Plain) return to;
    to.layout = c.layout;
    const bool table = c.layout == LinearInput::Table16;
    to.scratch.input = test::sharedBuffer(backend, table ? ops::tableBytes(c.hidden, uint64_t{kTiles} * 8)
                                                         : gguf_prefill_int8_table_bytes(c.hidden, kStorage));
    to.scratch.sums = test::sharedBuffer(backend, table ? ops::tableSumsBytes(to.layout, c.hidden, kRows)
                                                        : gguf_int8_tiles_sums_bytes(c.hidden, kStorage));
    std::memset(to.scratch.input.contents(), 0, to.scratch.input.sizeBytes());
    std::memset(to.scratch.sums.contents(), 0, to.scratch.sums.sizeBytes());
    return to;
  };
  const metal::MetalBuffer streams = random(backend, values * c.streams, c.element, rng);
  ops::StreamPass pass;
  const std::vector<double> held = valuesOf(streams, values * c.streams, c.element);
  std::vector<double> exact = held;
  const auto each = [&](auto fn) {
    for (uint32_t row = 0; row < kRows; ++row)
      for (uint32_t s = 0; s < c.streams; ++s)
        for (uint32_t k = 0; k < c.hidden; ++k)
          fn(exact[(uint64_t{row} * c.streams + s) * c.hidden + k], s, uint64_t{row} * c.hidden + k);
  };
  if (c.writes) {
    pass.keep = factors(1.0f);
    each([&](double &h, uint32_t s, uint64_t) { h *= pass.keep[s]; });
  }
  for (size_t i = 0; i < c.writes; ++i) {
    pass.writes.push_back({random(backend, values, FloatOutput::BFloat16, rng), factors(2.0f)});
    const std::vector<double> branch = valuesOf(pass.writes[i].rows, values, FloatOutput::BFloat16);
    each([&](double &h, uint32_t s, uint64_t at) { h += pass.writes[i].gain[s] * branch[at]; });
  }
  const auto weighted = [&](const ops::StreamFactors &weights) {
    std::vector<double> sums(values);
    each([&](const double &h, uint32_t s, uint64_t at) { sums[at] += weights[s] * h; });
    return sums;
  };
  for (size_t i = 0; i < c.reads; ++i) pass.reads.push_back({factors(1.0f), output()});
  pass.stores = c.stores;
  metal::CommandGraph graph;
  const ops::StreamShape shape{c.hidden, c.streams, c.element};
  const auto prepared = ops::StreamMix::add(graph, streams, pass, shape, kRows);
  require(graph.dispatches().size() == 1, what + ": a pass is not one dispatch");
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const std::vector<double> after = valuesOf(streams, values * c.streams, c.element);
  if (!c.stores) require(after == held, what + ": a stream was stored");
  for (uint64_t i = 0; c.stores && i < after.size(); ++i)
    require(std::fabs(after[i] - exact[i]) <=
                (c.element == FloatOutput::Float32 ? 0x1p-20 : 0.5 * test::ulpBf16(float(exact[i])) + 0x1p-20),
            what + ": a stream is not fp64's");
  for (size_t i = 0; i < c.reads; ++i) {
    require(prepared[i].layout == pass.reads[i].to.layout, what + ": a read did not say what its table holds");
    checkOutput(backend, pass.reads[i].to, weighted(pass.reads[i].weights), c.hidden,
                what + ", read " + std::to_string(i));
  }
  if (c.layout < LinearInput::Int8Tiles || c.stores) return;
  // Coded alone, a read leaves out its rows and codes them the same.
  ops::StreamOutput &to = pass.reads.front().to;
  const auto take = [](const metal::MetalBuffer &buffer) {
    std::string bytes(static_cast<const char *>(buffer.contents()), buffer.sizeBytes());
    std::memset(buffer.contents(), 0, buffer.sizeBytes());
    return bytes;
  };
  const std::string codes = take(to.scratch.input), scales = take(to.scratch.sums);
  static_cast<void>(take(to.rows));
  to.coded = true;
  metal::CommandGraph alone;
  static_cast<void>(ops::StreamMix::add(alone, streams, pass, shape, kRows));
  static_cast<void>(backend.submitCommandAsync(alone.dispatches()).wait());
  require(take(to.scratch.input) == codes && take(to.scratch.sums) == scales, what + ": coded alone, other codes");
  require(take(to.rows).find_first_not_of('\0') == std::string::npos, what + ": rows left out were stored");
}

// Two reads of a row reduce their sums side by side: on a grid that fills the GPU too, every run stores the same rows.
void checkRepeats(metal::MetalBackend &backend, std::mt19937 &rng) {
  constexpr uint32_t hidden = 3072, streams = 3, rows = 2048;
  const uint64_t values = uint64_t{rows} * hidden;
  const ops::NormWeights norm =
      test::makeNormWeights(backend, hidden, true, [](uint32_t) { return 1.0f; }, SPLASH_RMS_EPSILON_E5);
  ops::StreamPass pass;
  for (const float weight : {1.0f, 0.01f})
    pass.reads.push_back({{weight, weight, weight}, {norm, test::sharedBuffer(backend, values * 2)}});
  metal::CommandGraph graph;
  static_cast<void>(ops::StreamMix::add(graph, random(backend, values * streams, FloatOutput::Float32, rng), pass,
                                        {hidden, streams}, rows));
  std::array<std::vector<uint16_t>, 2> first;
  for (int run = 0; run < 64; ++run) {
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    for (size_t i = 0; i < first.size(); ++i) {
      const auto *got = static_cast<const uint16_t *>(pass.reads[i].to.rows.contents());
      if (!run) first[i].assign(got, got + values);
      require(std::equal(first[i].begin(), first[i].end(), got), "a pass of two reads stores other rows when repeated");
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: stream-mix METALLIB");
    metal::MetalBackend backend(argv[1]);
    std::mt19937 rng(311);
    for (const Case &c : {Case{3072, 3, 0, 1, true, LinearInput::Plain, FloatOutput::Float32},
                          Case{3072, 3, 1, 1, false, LinearInput::Plain, FloatOutput::Float32},
                          Case{3072, 3, 2, 2, true, LinearInput::Plain, FloatOutput::Float32},
                          Case{3072, 3, 2, 1, true, LinearInput::Plain, FloatOutput::BFloat16},
                          Case{3072, 3, 1, 0, true, LinearInput::Plain, FloatOutput::Float32},
                          // A row that ends within a thread's pairs.
                          Case{768, 3, 2, 2, true, LinearInput::Table16, FloatOutput::Float32},
                          Case{STREAM_MIX_MAXIMUM_HIDDEN, 4, 2, 2, true, LinearInput::Table16, FloatOutput::BFloat16},
                          Case{3072, 3, 2, 2, true, LinearInput::Int8Tiles, FloatOutput::BFloat16},
                          Case{768, 3, 1, 1, false, LinearInput::Int8Tiles64, FloatOutput::Float32},
                          Case{5120, 3, 1, 1, false, LinearInput::Int8Tiles, FloatOutput::BFloat16}})
      check(backend, c, rng);
    checkRepeats(backend, rng);
    std::cout << "stream-mix: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
