// FITQ 1.0 section 6.8 tile checks, the loader's reorder of oQh v2 words and dense oQh projections through
// ops::Linear, each against the reference of OqhFixture.hpp.
// The checksum pairs are from Morrowmake, Copyright 2026, CC BY 4.0.
// https://github.com/Morrowmake/fitq/blob/794c838a678cc720d5cd69ebc80cf7ae52c1b2d7/FORMAT.md
// https://creativecommons.org/licenses/by/4.0/
#include "LinearNumerics.hpp"
#include "OqhFixture.hpp"
#include "TestBuffers.hpp"
#include "TestFiles.hpp"
#include "metal/kernels/common/trellis.h"
#include "model/OqhImage.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

namespace {
using namespace splash;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using test::bf16ToFloat;
using test::floatToBf16;
using test::require;
using test::sharedBuffer;

struct Vector {
  TrellisCode code;
  uint32_t sum, check;
};

constexpr Vector kTiles[] = {
    {TrellisT2, 32953, 0x43d88e}, {TrellisT2p5, 31815, 0x3f11f1}, {TrellisT3, 33981, 0x40ff36},
    {TrellisT3p5, 5395, 0x0a6906}, {TrellisT4, 7444, 0x0e8e63},   {TrellisT5, 29464, 0x395cea},
    {TrellisT6, 29236, 0x38d490},
};

uint32_t next(uint32_t &state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = sharedBuffer(backend, values.size() * sizeof(T));
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}

// A tensor's image planes as the checkpoint's loader writes them.
struct Planes {
  std::vector<uint32_t> words, signs;
  std::vector<float> scales;
};

// One tensor through the checkpoint's loader: its FITQ tiles, written as the tq_words of an oQh v2 projection
// (test::writeOqhProjection), are read by SafetensorsCheckpoint under a manifest of the code's name and written as
// an image section by model::addOqhTasks, which restores every stripe to FITQ order (orderTiles).
Planes load(uint32_t code, uint32_t k, uint32_t n, uint32_t rotation, const std::vector<uint32_t> &words,
            const std::vector<uint32_t> &signs, const std::vector<float> &scales) {
  const test::TemporaryDirectory directory("splash-trellis");
  const std::string name = "projection";
  test::writeOqhProjection(directory.path(), name, code, n, k, words, signs, scales);
  const model::OqhManifest manifest{{name, model::oqhCode(test::fitqCode(code).name)}};
  const model::SafetensorsCheckpoint checkpoint(directory.path(), model::SourceContents::Files, &manifest);
  const model::OqhProjection *source = checkpoint.oqh(name);
  require(source && source->code == code && source->rows == n && source->columns == k && source->experts == 1 &&
              source->rotIn == rotation && source->rotOut == TRELLIS_OUTPUT_BLOCK,
          "the checkpoint reads an oQh projection's code and shape");
  const auto descriptor = model::oqhDescriptor(code, n, k, 1, source->rotIn, source->rotOut);
  require(descriptor.has_value(), "an oQh projection of whole 64-input units has an image descriptor");
  const uint64_t signsAt = descriptor->plane0Bytes, scalesAt = signsAt + descriptor->plane1Bytes;
  const model::OqhSection section{name, source, 0, n, *descriptor, 0, signsAt, scalesAt};
  std::vector<uint8_t> image(scalesAt + descriptor->metaTotalBytes);
  std::vector<std::function<void()>> tasks;
  model::addOqhTasks(image.data(), section, tasks);
  for (const auto &task : tasks) task();
  Planes planes{std::vector<uint32_t>(words.size()), std::vector<uint32_t>(signs.size()),
                std::vector<float>(scales.size())};
  require(signsAt == words.size() * sizeof(uint32_t) && scalesAt - signsAt == signs.size() * sizeof(uint32_t) &&
              image.size() - scalesAt == scales.size() * sizeof(float),
          "an oQh image section holds the tensor's words, signs and scales");
  std::memcpy(planes.words.data(), image.data(), signsAt);
  std::memcpy(planes.signs.data(), image.data() + signsAt, scalesAt - signsAt);
  std::memcpy(planes.scales.data(), image.data() + scalesAt, image.size() - scalesAt);
  return planes;
}

// Generate tensors directly in FITQ order. The first tile is the specification's. `values` are their weights by
// the reference's decode (test::fitqWeights). A `loaded` tensor's planes are the loader's (load), every word of
// every tile the FITQ tile's in the image's order.
struct Matrix {
  uint32_t code, k, n, rotation;
  std::vector<uint32_t> words, signs;
  std::vector<float> scales, values;
  MetalBuffer tiles, bits, rows;

  Matrix(MetalBackend &backend, uint32_t code, uint32_t k, uint32_t n, uint32_t rotation,
         uint32_t seed = 0x12345678, bool loaded = false)
      : code(code), k(k), n(n), rotation(rotation), words(n * k / 256 * code), signs((n + k) / 32), scales(n) {
    for (auto &word : words) word = next(seed);
    for (auto &word : signs) word = next(seed);
    for (auto &scale : scales) scale = (8 + next(seed) % 32) / 16384.f;
    values = test::fitqWeights(words, code, n, k);
    // Keep the CPU reference in FITQ order. Only the GPU view interleaves
    // corresponding words of four adjacent K tiles, never across rows.
    const std::vector<uint32_t> image = k % 64 == 0 ? test::imageWords(words, code) : words;
    if (loaded) {
      const Planes planes = load(code, k, n, rotation, words, signs, scales);
      for (size_t i = 0; i < image.size(); ++i)
        require(planes.words[i] == image[i],
                "the loader's word " + std::to_string(i % (4 * code) / 4) + " of tile " +
                    std::to_string(i / (4 * code) * 4 + i % 4) + " is not the FITQ tile's, for a " +
                    test::fitqCode(code).name + " tensor of " + std::to_string(k) + " inputs");
      require(planes.signs == signs && planes.scales == scales, "the loader keeps an oQh tensor's signs and scales");
      tiles = upload(backend, planes.words);
    } else {
      tiles = upload(backend, image);
    }
    bits = upload(backend, signs);
    rows = upload(backend, scales);
  }

  float sign(uint32_t i) const { return (signs[i / 32] >> (i % 32)) & 1u ? -1.f : 1.f; }
};

// Use the entries of the normalized Hadamard matrix directly, independently of the GPU butterflies.
double h(uint32_t i, uint32_t j, uint32_t width) {
  return (std::popcount(i & j) % 2 ? -1.0 : 1.0) / std::sqrt(width);
}

std::vector<float> project(const Matrix &w, const uint16_t *input, bool rounded, double *blockMagnitude = nullptr) {
  std::vector<double> x(w.k), y(w.n);
  for (uint32_t i = 0; i < w.k; ++i) {
    const uint32_t base = i - i % w.rotation;
    for (uint32_t j = 0; j < w.rotation; ++j)
      x[i] += h(i % w.rotation, j, w.rotation) * w.sign(base + j) * bf16ToFloat(input[base + j]);
  }
  // `rounded` rounds H(Dx) to BF16, as a bf16 destination's plan stores it:
  // after the entire normalized rotation, before the dot, not its products or
  // partial sums.
  if (rounded)
    for (auto &value : x) value = bf16ToFloat(floatToBf16(float(value)));
  for (uint32_t i = 0; i < w.n; ++i) {
    const float *row = w.values.data() + size_t{i} * w.k;
    for (uint32_t j = 0; j < w.k; ++j) y[i] += x[j] * row[j];
    y[i] *= w.scales[i];
  }
  // Every row of H128 has the same absolute coefficients. Bound the
  // final seven additions by their inputs, including when they cancel.
  if (blockMagnitude)
    for (uint32_t j = 0; j < w.n; ++j)
      blockMagnitude[j / 128] += std::abs(y[j]) / std::sqrt(128.0);
  std::vector<float> result(w.n);
  for (uint32_t i = 0; i < w.n; ++i) {
    double total = 0;
    for (uint32_t j = 0; j < 128; ++j) total += h(i % 128, j, 128) * y[i / 128 * 128 + j];
    result[i] = float(total) * w.sign(w.k + i);
  }
  return result;
}

// The kernels' decode on the CPU (trellis_quad over trellis_bytes, the template the tiles instantiate) gives the
// reference's value less its centre at every position of the specification's tile and of 63 tiles after it.
void decodes(const Vector &v) {
  uint32_t seed = 0x12345678;
  const float centre = test::fitqCode(v.code).centre;
  for (uint32_t tile = 0; tile < 64; ++tile) {
    uint32_t words[TrellisT6];
    for (uint32_t i = 0; i < v.code; ++i) words[i] = next(seed);
    const auto values = test::fitqTile(words, v.code);
    for (uint32_t i = 0; i < 256; ++i)
      require(trellis_quad(words, v.code, i / 16, i % 16 / 4)[i % 4] == float(values[i]) - centre,
              std::string("trellis_bytes differs from the FITQ reference for ") + test::fitqCode(v.code).name);
  }
}

// One oQh tensor of `n` columns through ops::Linear (the matrix tile, the prefill tile past a decode tile's rows) at
// `count` rows: fp32, bf16 and bf16 plus the residual against the reference, with no write past its rows. Its first
// tile is the specification's (the FITQ checksum of the reference's values). A `loaded` tensor's planes come through
// the checkpoint's loader (Matrix); returns the words of them that were compared.
template <uint32_t n, uint32_t k = 192, uint32_t rotation = 64>
uint64_t dense(MetalBackend &backend, const Vector &v, uint32_t count, bool loaded = false) {
  const ops::Linear linear(backend.capabilities(), ops::Int8Activations::On,
                           count > ops::kMaximumDecodeTileRows ? ops::StepKind::Prefill : ops::StepKind::Decode);
  constexpr uint32_t stride = n;
  const Matrix w(backend, v.code, k, n, rotation, 0x12345678, loaded);
  const auto first = test::fitqTile(w.words.data(), v.code);
  uint32_t sum = 0, check = 0;
  for (uint32_t i = 0; i < 256; ++i) {
    sum += first[i];
    check += (i + 1) * first[i];
  }
  require(sum == v.sum && check == v.check, "FITQ tile checksum mismatch");

  // Long batches expose each column of the first tile with rotated unit
  // vectors. In a short batch, one impulse per block makes the rotated row
  // constant, so omitting the T2 through T3 centre correction is visible.
  std::vector<uint16_t> x(count * k), residual(count * stride);
  const bool shortBatch = count <= 16;
  if (shortBatch) {
    for (uint32_t j = 0; j < k; j += rotation) x[j] = floatToBf16(w.sign(j));
  } else {
    for (uint32_t i = 0; i < 16; ++i)
      for (uint32_t j = 0; j < rotation; ++j)
        x[i * k + j] = floatToBf16(w.sign(j) * h(i, j, rotation));
  }
  for (uint32_t i = (shortBatch ? 1 : 16) * k; i < count * k; ++i)
    x[i] = floatToBf16((int(i * 3 % 127) - 63) / 64.f);
  // A rotation above the FP16 range with an inexact BF16 mantissa.
  // Powers of two make the input and its signed sums exact in FP32.
  if constexpr (k == 128 && rotation == 128) {
    auto *last = x.data() + (count - 1) * k;
    std::fill_n(last, k, uint16_t{0});
    last[0] = floatToBf16(0x1p20f);
    last[1] = floatToBf16(0x1p10f);
  }
  for (uint32_t i = 0; i < residual.size(); ++i) residual[i] = floatToBf16((int(i % 17) - 8) / 16.f);

  ops::Projection p(stride, k,
                    ops::BlockWeights{{ops::QuantizedSegment::trellis(w.code, rotation, 128, n, k, w.tiles, w.bits,
                                                                      w.rows)}});
  const uint32_t storage = linear.storageRows(count, p.shape());
  // The residual of the plan's storage rows, as the runtime's buffers hold them.
  std::vector<uint16_t> stored(residual);
  stored.resize(uint64_t{storage} * stride);
  const auto input = upload(backend, x), aux = upload(backend, stored);
  const uint64_t guarded = uint64_t{storage + 1} * stride;
  const auto out = sharedBuffer(backend, guarded * 4), bf = sharedBuffer(backend, guarded * 2),
             added = sharedBuffer(backend, guarded * 2);
  for (auto b : {out, bf, added}) std::memset(b.contents(), 0xda, b.sizeBytes());
  CommandGraph graph;
  const auto encode = [&](ops::FloatOutput destination, const MetalBuffer &output, bool residualAdded) {
    p.destination = destination;
    const ops::LinearScratchSize bytes = linear.scratchSize(p.shape(), count);
    ops::LinearScratch scratch;
    scratch.rotated = sharedBuffer(backend, bytes.rotated);
    if (bytes.partials) scratch.partials = sharedBuffer(backend, bytes.partials);
    if (bytes.counters) scratch.counters = sharedBuffer(backend, bytes.counters);
    const ops::LinearPlan plan =
        linear.plan(p, count, residualAdded ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None);
    require(plan.configuration().tile ==
                (count > ops::kMaximumDecodeTileRows ? ops::LinearTile::GgufPrefill : ops::LinearTile::GgufMatrix),
            "an oQh projection runs the matrix tile up to a decode tile's rows, the prefill tile past them");
    static_cast<void>(linear.add(graph, {.input = input, .output = output, .residual = aux, .scratch = scratch}, p, plan));
  };
  encode(ops::FloatOutput::Float32, out, false);
  encode(ops::FloatOutput::BFloat16, bf, false);
  encode(ops::FloatOutput::BFloat16, added, true);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *tail = static_cast<const float *>(out.contents()) + uint64_t{count} * stride;
  require(std::all_of(tail, tail + (guarded - uint64_t{count} * stride),
                      [](float v) { return std::bit_cast<uint32_t>(v) == 0xdadadada; }),
          "FP32 trellis projection wrote past the last row");
  for (auto buffer : {bf, added}) {
    const auto *data = static_cast<const uint16_t *>(buffer.contents());
    require(std::all_of(data + uint64_t{count} * stride, data + guarded, [](uint16_t v) { return v == 0xdada; }),
            "trellis wrote past the last live row");
  }
  for (uint32_t i = 0; i < count; ++i) {
    double magnitude[n / 128]{}, error2 = 0, norm2 = 0;
    // An fp32 destination's plan keeps a bf16 low part beside its rotated bf16 rows, a bf16 one's rounds them once.
    const auto expected = project(w, &x[i * k], false, magnitude), rounded = project(w, &x[i * k], true);
    for (uint32_t j = 0; j < stride; ++j) {
      const auto at = uint64_t{i} * stride + j;
      const auto f = static_cast<const float *>(out.contents())[at];
      const auto b = static_cast<const uint16_t *>(bf.contents())[at];
      const auto r = static_cast<const uint16_t *>(added.contents())[at];
      const float y = expected[j];
      const double error = double(f) - y;
      const double rounding = 7 * std::numeric_limits<float>::epsilon() * magnitude[j / 128] * std::sqrt(k);
      require(std::abs(error) <= 2e-6 * std::abs(y) + rounding, "trellis projection differs from reference");
      error2 += error * error;
      norm2 += double(y) * y;
      // BF16 output rounding plus the FP32 tile sum error.
      const float value = rounded[j], sum = value + bf16ToFloat(residual[at]);
      const auto close = [&](uint16_t actual, float target) {
        return std::abs(bf16ToFloat(actual) - target) <= std::abs(target) / 256 + 2e-5f * (1 + std::abs(value));
      };
      require(close(b, value) && close(r, sum), "trellis epilogue mismatch");
    }
    require(error2 <= 1e-10 * norm2 + 1e-30, "trellis row relative L2 error exceeds 1e-5");
  }
  return loaded ? w.words.size() : 0;
}

// An oQh tensor whose K is no whole number of the matrix tile's 64-input units, one for each of its simdgroups along
// K, is refused where its segment is made.
void refusesShapes(MetalBackend &backend) {
  for (const uint32_t k : {32u, 64u, 96u, 288u}) {
    const Matrix w(backend, TrellisT6, k, 128, k & -k);
    bool refused = false;
    try {
      static_cast<void>(ops::QuantizedSegment::trellis(w.code, w.rotation, 128, w.n, w.k, w.tiles, w.bits, w.rows));
    } catch (const std::invalid_argument &) {
      refused = true;
    }
    require(refused, "an oQh tensor of " + std::to_string(k) + " inputs is refused");
  }
}

// As in GDN, put two trellis projections and a short FP32 alpha/beta
// segment into one padded destination. Exercise the production planner.
void mixed(MetalBackend &backend) {
  constexpr uint32_t k = 128, n = 128, tail = 16, stride = 320, rows = 513;
  Matrix a(backend, TrellisT4, k, n, k), b(backend, TrellisT6, k, n, k, 0x78563412);
  // The segments of one projection take the same input signs.
  std::copy_n(a.signs.begin(), k / 32, b.signs.begin());
  b.bits = upload(backend, b.signs);
  const auto tensor = [](const Matrix &m) {
    return ops::QuantizedSegment::trellis(m.code, m.rotation, 128, m.n, m.k, m.tiles, m.bits, m.rows);
  };
  auto second = tensor(b);
  second.columnOffset = n;
  std::vector<float> identity(k * tail);
  for (uint32_t i = 0; i < tail; ++i) identity[i * k + i] = 1;
  auto ab = ops::QuantizedSegment::floats(tail, k, upload(backend, identity));
  ab.columnOffset = 2 * n;
  ops::Projection p(stride, k, ops::BlockWeights{{tensor(a), second, ab}});
  std::vector<uint16_t> x(rows * k);
  for (uint32_t i = 0; i < x.size(); ++i) x[i] = floatToBf16((int(i % 67) - 33) / 64.f);
  const auto input = upload(backend, x);
  for (const auto step : {ops::StepKind::Decode, ops::StepKind::Prefill}) {
    const ops::Linear linear(backend.capabilities(), ops::Int8Activations::On, step);
    const uint32_t count = step == ops::StepKind::Decode ? 1 : rows;
    for (const auto destination : {ops::FloatOutput::Float32, ops::FloatOutput::BFloat16}) {
      p.destination = destination;
      const bool fp32 = destination == ops::FloatOutput::Float32;
      const auto output =
          sharedBuffer(backend, linear.storageRows(count, p.shape()) * stride * ops::elementBytes(destination));
      const ops::LinearScratchSize bytes = linear.scratchSize(p.shape(), count);
      if (step == ops::StepKind::Prefill) {
        const auto full = linear.plan(p, SPLASH_PREFILL_TOKEN_BUDGET, ops::LinearEpilogue::None);
        require(full.storageRows() == SPLASH_PREFILL_TOKEN_BUDGET, "full prefill chunk plan");
      }
      CommandGraph graph;
      ops::LinearScratch scratch;
      scratch.rotated = sharedBuffer(backend, bytes.rotated);
      if (bytes.partials) scratch.partials = sharedBuffer(backend, bytes.partials);
      if (bytes.counters) scratch.counters = sharedBuffer(backend, bytes.counters);
      linear.addProjection(graph, input, p, output, count, scratch);
      // A bf16 destination's plan rounds the rotated rows to bf16, an fp32 one's keeps their low parts.
      const bool rounded = !fp32;
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      for (uint32_t r = 0; r < count; ++r) {
        const auto read = [&](uint32_t column) {
          const auto i = r * stride + column;
          return fp32 ? static_cast<const float *>(output.contents())[i]
                      : bf16ToFloat(static_cast<const uint16_t *>(output.contents())[i]);
        };
        const auto *in = x.data() + r * k;
        for (const auto *m : {&a, &b}) {
          const auto expected = project(*m, in, rounded);
          for (uint32_t j = 0; j < n; ++j) {
            const float bound = 1e-4f + (fp32 ? 0.f : std::abs(expected[j]) / 256);
            require(std::abs(read((m == &a ? 0 : n) + j) - expected[j]) < bound, "mixed trellis projection");
          }
        }
        for (uint32_t j = 0; j < tail; ++j) require(read(2 * n + j) == bf16ToFloat(in[j]), "mixed float projection");
      }
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: trellis <splash.metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      refusesShapes(backend);
      // Each code's tensors through the checkpoint's loader, every word of every tile: one stripe of 12 tiles a
      // tile row, four whole stripes (2,048 inputs), and four with a fifth of four tiles (2,112). Their 16 rotated
      // unit rows put every value of the first tile of each tile row in the outputs.
      uint64_t reordered = 0;
      for (const Vector &v : kTiles) {
        decodes(v);
        reordered += dense<128>(backend, v, 17, true);
        reordered += dense<256, 2048, 2048>(backend, v, 17, true);
        reordered += dense<128, 2112, 64>(backend, v, 17, true);
      }
      for (const Vector &v : kTiles) {
        for (uint32_t rows : {1u, 2u, 3u, 4u, 7u}) dense<6144>(backend, v, rows);
        for (uint32_t rows : {8u, 9u, 15u, 16u}) dense<2048>(backend, v, rows);
        dense<128, 128, 128>(backend, v, 8);
        dense<128, 192, 64>(backend, v, 9);
        for (uint32_t rows : {17u, 31u, 32u, 33u}) dense<256>(backend, v, rows);
        dense<256>(backend, v, 257);
        // A prompt chunk whose last tile ends with the first of its two 32-row fragments, or a row into the second.
        for (uint32_t rows : {96u, 97u}) dense<256>(backend, v, rows);
        dense<256, 320, 64>(backend, v, 129);
      }
      // A prompt chunk's last row group partial at either side of a fragment.
      for (uint32_t tail : {15u, 16u, 17u}) dense<256>(backend, kTiles[6], 256 + tail);
      dense<128, 2048, 2048>(backend, kTiles[6], 2);
      dense<128, 4096, 2048>(backend, kTiles[6], 3);
      dense<128, 4096, 4096>(backend, kTiles[6], 2);
      for (uint32_t rows : {24u, 25u, 49u, 64u, 65u, 127u, 128u, 129u}) dense<128>(backend, kTiles[6], rows);
      dense<128, 2048, 2048>(backend, kTiles[6], 17);
      dense<128, 2048, 2048>(backend, kTiles[6], 129);
      mixed(backend);
      std::cout << "trellis: seven codes, " << reordered << " words through the loader and dense epilogues PASS\n";
    } catch (const std::exception &e) {
      std::cerr << "trellis: FAIL: " << e.what() << '\n';
      return 1;
    }
  }
  return 0;
}
