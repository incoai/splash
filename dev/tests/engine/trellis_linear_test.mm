// oQh (FITQ trellis) projections through ops::Linear on the GGUF matrix tile: the input rotation
// (gguf_rotate_bits_b*), the trellis decode of each 64-input unit in the tile's registers, or in threadgroup memory
// where its strips stage their weights (Apple9, the last 8 rows in a fragment of their own and one or two on column
// sums), the K partitions and row groups of the GGUF plans, and the output transform of each 128-column block in the
// last arrival, against a double CPU reference of FITQ 1.0 sections 6 and 7, a stage at a time: the rotated rows the
// kernel stored against the reference's rotation, within their bf16
// rounding, then the outputs against the reference's of those stored rows, within the rounding of their fp32
// accumulation. The reference decodes with OqhFixture.hpp's, apart from the kernels' trellis_bytes.
#include "LinearNumerics.hpp"
#include "OqhFixture.hpp"
#include "TestBuffers.hpp"
#include "metal/abi/Trellis.h"
#include "ops/KernelSelection.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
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

// A tensor in FITQ order for the reference, interleaved for the GPU as the image stores it (trellis_tile_stride),
// and its weights by the reference's decode (test::fitqWeights).
// Signs: k input bits, then n output bits; `inputSigns` replaces the input bits (segments of one projection).
struct Matrix {
  uint32_t code, k, n, rotation;
  std::vector<uint32_t> words, signs;
  std::vector<float> scales, values;
  MetalBuffer tiles, bits, rows;

  Matrix(MetalBackend &backend, uint32_t code, uint32_t k, uint32_t n, uint32_t seed,
         const std::vector<uint32_t> *inputSigns = nullptr)
      : code(code), k(k), n(n), rotation(std::min(TRELLIS_ROTATION_MAX, k & -k)), words(n * k / 256 * code),
        signs((n + k) / 32), scales(n) {
    for (auto &word : words) word = next(seed);
    for (auto &word : signs) word = next(seed);
    if (inputSigns) std::copy(inputSigns->begin(), inputSigns->begin() + k / 32, signs.begin());
    for (auto &scale : scales) scale = (8 + next(seed) % 32) / 16384.f;
    values = test::fitqWeights(words, code, n, k);
    if (k % 64 == 0) {
      tiles = sharedBuffer(backend, words.size() * sizeof(uint32_t));
      auto *dst = static_cast<uint32_t *>(tiles.contents());
      for (size_t base = 0; base < words.size(); base += 4 * code)
        for (uint32_t word = 0; word < code; ++word)
          for (uint32_t tile = 0; tile < 4; ++tile) *dst++ = words[base + tile * code + word];
    } else {
      tiles = upload(backend, words);
    }
    bits = upload(backend, signs);
    rows = upload(backend, scales);
  }
  float sign(uint32_t i) const { return (signs[i / 32] >> (i % 32)) & 1u ? -1.f : 1.f; }
  ops::QuantizedSegment segment(uint32_t offset) const {
    auto s = ops::QuantizedSegment::trellis(code, rotation, TRELLIS_OUTPUT_BLOCK, n, k, tiles, bits, rows);
    s.columnOffset = offset;
    return s;
  }
};

double h(uint32_t i, uint32_t j, uint32_t width) { return (std::popcount(i & j) % 2 ? -1.0 : 1.0) / std::sqrt(width); }

// Half a bf16 step at `value`, the most a rounding to bf16 moves it.
double halfStep(double value) { return 0.5 * test::ulpBf16(float(value)); }

// H (D x) / sqrt(block) of one row from the Hadamard matrix's entries, in double, and in `slack` the most the
// kernel's fp32 rotation of each block may differ from it: log2(block) additions and the product by 1 / sqrt(block),
// each within half an ulp (the reciprocal root a few) of a value no larger than the block's sum of |x| / sqrt(block).
std::vector<double> rotate(const Matrix &w, const uint16_t *input, std::vector<double> &slack) {
  std::vector<double> x(w.k);
  slack.assign(w.k / w.rotation, 0);
  for (uint32_t i = 0; i < w.k; ++i) {
    const uint32_t base = i - i % w.rotation;
    for (uint32_t j = 0; j < w.rotation; ++j)
      x[i] += h(i % w.rotation, j, w.rotation) * w.sign(base + j) * bf16ToFloat(input[base + j]);
    slack[i / w.rotation] += std::abs(bf16ToFloat(input[i]));
  }
  for (double &sum : slack) sum *= (std::countr_zero(w.rotation) + 8) * 0x1p-24 / std::sqrt(double(w.rotation));
  return x;
}

// y = S_out H128 diag(scale) W~ x of one row's rotated inputs `x` per FITQ, in double; in `rss` the root of each
// output's sum of squares of the products it adds (a 128th of its block's columns', through H128), which the
// rounding of their fp32 accumulation scales with.
std::vector<double> project(const Matrix &w, const std::vector<double> &x, std::vector<double> &rss) {
  std::vector<double> y(w.n), squares(w.n), out(w.n);
  for (uint32_t i = 0; i < w.n; ++i) {
    const float *row = w.values.data() + size_t{i} * w.k;
    for (uint32_t j = 0; j < w.k; ++j) {
      const double term = x[j] * row[j];
      y[i] += term;
      squares[i] += term * term;
    }
    y[i] *= w.scales[i];
    squares[i] *= double(w.scales[i]) * w.scales[i];
  }
  rss.assign(w.n, 0);
  for (uint32_t i = 0; i < w.n; ++i) {
    double total = 0, sum = 0;
    for (uint32_t j = 0; j < 128; ++j) {
      total += h(i % 128, j, 128) * y[i / 128 * 128 + j];
      sum += squares[i / 128 * 128 + j];
    }
    out[i] = total * w.sign(w.k + i);
    rss[i] = std::sqrt(sum / 128);
  }
  return out;
}

struct Buffers {
  MetalBuffer input, output, residual, partials, counters, rotated;
};

// One projection of `parts`'s segments at `rows` rows on `config`, checked a stage at a time.
// The rotation: each stored value is the reference's within half a bf16 step, and an fp32 destination's low part
// the rest of it within half a bf16 step of that rest, so the two carry 16 bits.
// The tile: each output is the reference's of the stored rows within the rounding of its fp32 accumulation, eight
// standard deviations of K partial sums that each round by up to half an ulp, a single chain, the longest order any
// tile takes: 8 eps sqrt(K / 24) of the root sum of squares of its terms. A bf16 output, and one plus the residual,
// adds half a bf16 step. Returns the largest error of an output, less a bf16 output's half step, in that bound.
double check(MetalBackend &backend, const ops::Linear &linear, const std::vector<const Matrix *> &parts, uint32_t rows,
             const ops::LinearConfig *forced, ops::FloatOutput destination, bool residual, Buffers &b,
             const std::string &label) {
  const uint32_t k = parts.front()->k;
  uint32_t n = 0;
  ops::BlockWeights weights;
  for (const Matrix *m : parts) {
    weights.segments.push_back(m->segment(n));
    n += m->n;
  }
  ops::Projection p(n, k, std::move(weights));
  p.destination = destination;
  require(p.rotation && p.rotation.bits && p.rotation.block == parts.front()->rotation, "trellis rotation of " + label);
  const ops::LinearEpilogue epilogue = residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None;
  const ops::LinearPlan plan = forced ? ops::Linear::plan({{n, k}, rows, epilogue}, *forced, p)
                                      : linear.plan(p, rows, epilogue);
  if (!forced)
    require(plan.configuration().tile ==
                (rows > ops::kMaximumDecodeTileRows ? ops::LinearTile::GgufPrefill : ops::LinearTile::GgufMatrix),
            "the matrix tile up to a decode tile's rows, the prefill tile past them, for " + label);
  uint32_t seed = 0x9e3779b9u ^ rows ^ (n << 8);
  auto *x = static_cast<uint16_t *>(b.input.contents());
  for (uint32_t i = 0; i < rows * k; ++i) x[i] = floatToBf16(float(int32_t(next(seed) % 2001) - 1000) / 250.f);
  auto *r = static_cast<uint16_t *>(b.residual.contents());
  for (uint32_t i = 0; i < rows * n; ++i) r[i] = floatToBf16(float(int32_t(next(seed) % 201) - 100) / 64.f);
  std::memset(b.output.contents(), 0xda, b.output.sizeBytes());
  CommandGraph graph;
  ops::LinearScratch scratch;
  scratch.partials = b.partials;
  scratch.counters = b.counters;
  scratch.rotated = b.rotated;
  static_cast<void>(linear.add(graph, {.input = b.input, .output = b.output, .residual = b.residual, .scratch = scratch},
                               p, plan));
  const auto steps = graph.dispatches();
  // The rotation's rows in the scratch, and an fp32 destination's low parts low_offset bytes on.
  const bool fp32 = destination == ops::FloatOutput::Float32;
  const auto rotation = std::find_if(steps.begin(), steps.end(), [](const auto &step) {
    return step.pipelineName.starts_with("gguf_rotate_bits_");
  });
  require(rotation != steps.end() && rotation->bytes.size() == 1 &&
              rotation->bytes[0].sizeBytes == sizeof(TrellisRotationParams),
          label + " has no input rotation");
  TrellisRotationParams stored;
  std::memcpy(&stored, rotation->bytes[0].data, sizeof stored);
  require(stored.width == k && (stored.low_offset != 0) == fp32,
          label + ": an fp32 destination's rotation alone stores low parts");
  static_cast<void>(backend.submitCommandAsync(steps).wait());
  const auto *counters = static_cast<const uint32_t *>(b.counters.contents());
  require(std::all_of(counters, counters + b.counters.sizeBytes() / 4, [](uint32_t c) { return c == 0; }),
          "trellis counters returned to zero after " + label);
  const auto *high = static_cast<const uint16_t *>(b.rotated.contents());
  const auto *low =
      reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(b.rotated.contents()) + stored.low_offset);
  const double accumulation = 8 * std::numeric_limits<float>::epsilon() * std::sqrt(k / 24.0);
  double worst = 0;
  std::vector<double> slack, rss, rotated(k);
  for (uint32_t row = 0; row < rows; ++row) {
    const std::vector<double> exact = rotate(*parts.front(), x + row * k, slack);
    for (uint32_t j = 0; j < k; ++j) {
      const double most = slack[j / parts.front()->rotation];
      rotated[j] = bf16ToFloat(high[uint64_t{row} * k + j]);
      const double rest = exact[j] - rotated[j];
      require(std::abs(rest) <= halfStep(std::abs(exact[j]) + most) + most,
              label + " rotated row is not the reference's rounded to bf16");
      if (!fp32) continue;
      const double part = bf16ToFloat(low[uint64_t{row} * k + j]);
      require(std::abs(part - rest) <= halfStep(std::abs(rest) + most) + most,
              label + " low part is not the rest of the reference's row rounded to bf16");
      rotated[j] += part;
    }
    uint32_t offset = 0;
    for (const Matrix *m : parts) {
      const std::vector<double> expected = project(*m, rotated, rss);
      for (uint32_t i = 0; i < m->n; ++i) {
        const uint64_t at = uint64_t{row} * n + offset + i;
        if (fp32) {
          const double bound = accumulation * rss[i] + 1e-30;
          const double error = std::abs(static_cast<const float *>(b.output.contents())[at] - expected[i]);
          require(error <= bound, label + " fp32 output differs from the reference");
          worst = std::max(worst, error / bound);
        } else {
          // The sum with the residual rounds once more in fp32 before it rounds to bf16.
          const double want = expected[i] + (residual ? bf16ToFloat(r[at]) : 0.0);
          const double bound =
              accumulation * rss[i] + std::numeric_limits<float>::epsilon() * std::abs(want) + 1e-30;
          const double error = std::abs(bf16ToFloat(static_cast<const uint16_t *>(b.output.contents())[at]) - want);
          const double step = halfStep(std::abs(want) + bound);
          require(error <= step + bound, label + " bf16 output differs from the reference");
          worst = std::max(worst, (error - step) / bound);
        }
      }
      offset += m->n;
    }
  }
  // Nothing past the rows' outputs.
  const uint64_t written = uint64_t{rows} * n * (fp32 ? 4 : 2);
  const auto *bytes = static_cast<const uint8_t *>(b.output.contents());
  require(std::all_of(bytes + written, bytes + std::min<uint64_t>(written + 256, b.output.sizeBytes()),
                      [](uint8_t v) { return v == 0xda; }),
          label + " wrote past its rows");
  return worst;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: trellis-linear <metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      const ops::Linear linear(backend.capabilities(), ops::Int8Activations::On, ops::StepKind::Decode);
      constexpr uint32_t kMostRows = 320, kMostN = 1024, kMostK = 4096, kMostSplits = 8;
      Buffers b{sharedBuffer(backend, kMostRows * kMostK * 2), sharedBuffer(backend, kMostRows * kMostN * 4 + 256),
                sharedBuffer(backend, kMostRows * kMostN * 2),
                sharedBuffer(backend, uint64_t{kMostSplits} * kMostRows * kMostN * 4),
                sharedBuffer(backend, 4 * (kMostN / TRELLIS_OUTPUT_BLOCK) * 4),
                sharedBuffer(backend,
                             ops::trellisRotatedBytes(ops::trellisStorageRows(kMostRows, true), kMostK, 512, 4))};
      std::memset(b.counters.contents(), 0, b.counters.sizeBytes());
      uint32_t cases = 0;
      double worst = 0;
      const auto run = [&](const std::vector<const Matrix *> &parts, uint32_t rows, const ops::LinearConfig *forced,
                           ops::FloatOutput destination, bool residual, const std::string &label) {
        worst = std::max(worst, check(backend, linear, parts, rows, forced, destination, residual, b, label));
        ++cases;
      };
      const uint32_t codes[] = {TrellisT2, TrellisT2p5, TrellisT3, TrellisT3p5, TrellisT4, TrellisT5, TrellisT6};
      const struct { uint32_t k, n; } shapes[] = {{512, 256}, {2048, 384}, {4096, 256}};
      for (const uint32_t code : codes)
        for (const auto shape : shapes) {
          const Matrix m(backend, code, shape.k, shape.n, 0x1234567u + code * 31 + shape.k);
          const std::string name =
              "T" + std::to_string(code) + " " + std::to_string(shape.n) + "x" + std::to_string(shape.k);
          // The rows of every kernel on either tile (ops::trellisKernelRows), most of them not filling it.
          for (const uint32_t rows : {1u, 2u, 3u, 9u, 17u, 25u, 33u, 41u, 49u, 64u}) {
            run({&m}, rows, nullptr, ops::FloatOutput::Float32, false, name + " R" + std::to_string(rows));
            run({&m}, rows, nullptr, ops::FloatOutput::BFloat16, rows % 2 == 1,
                name + " bf16 R" + std::to_string(rows));
          }
          // Prompt chunks on the prefill tile (gguf_prefill_trellis_*), 64 rows in two 32-row fragments: a second tile
          // of one row (65) or of 36, four in its second fragment (100), a third tile of one row (129), five tiles, the
          // last of 44 rows (300); fp32 rows add their low parts.
          for (const uint32_t rows : {65u, 100u, 129u, 300u})
            run({&m}, rows, nullptr, ops::FloatOutput::BFloat16, rows % 2 == 1,
                name + " prefill R" + std::to_string(rows));
          for (const uint32_t rows : {65u, 300u})
            run({&m}, rows, nullptr, ops::FloatOutput::Float32, false, name + " prefill fp32 R" + std::to_string(rows));
          // The K partition counts that leave each of a partition's simdgroups along K a 64-input unit or more, an
          // oQh matrix plan's rule: the law may pick any of them.
          for (uint32_t splits = 1; splits <= kMostSplits; splits *= 2) {
            if (shape.k / 64 < splits * trellis_tile_parts(false)) continue;
            const ops::LinearConfig config{.tile = ops::LinearTile::GgufMatrix, .splits = splits};
            for (const uint32_t rows : {2u, 5u, 48u})
              run({&m}, rows, &config, ops::FloatOutput::Float32, false,
                  name + " S" + std::to_string(splits) + " R" + std::to_string(rows));
          }
        }
      // Segments of one input share its signs: q | k | v as the target fuses them.
      {
        const Matrix q(backend, TrellisT6, 2048, 512, 11);
        const Matrix key(backend, TrellisT4, 2048, 128, 12, &q.signs),
            value(backend, TrellisT3, 2048, 128, 13, &q.signs);
        for (const uint32_t rows : {1u, 8u, 40u, 65u, 200u})
          run({&q, &key, &value}, rows, nullptr, ops::FloatOutput::BFloat16, true,
              "fused q|k|v R" + std::to_string(rows));
        for (uint32_t splits = 2; splits <= kMostSplits; splits *= 2) {
          const ops::LinearConfig config{.tile = ops::LinearTile::GgufMatrix, .splits = splits};
          run({&q, &key, &value}, 5, &config, ops::FloatOutput::Float32, false,
              "fused q|k|v S" + std::to_string(splits) + " R5");
        }
        bool refused = false;
        try {
          const Matrix other(backend, TrellisT6, 2048, 128, 14);
          ops::BlockWeights weights{{q.segment(0), other.segment(512)}};
          ops::Projection p(640, 2048, std::move(weights));
        } catch (const std::invalid_argument &) {
          refused = true;
        }
        require(refused, "segments of other input signs make no projection");
      }
      // The matrix tile takes a decode tile's rows, the prefill tile no K partitions.
      for (const auto &[rows, config] :
           {std::pair{65u, ops::LinearConfig{.tile = ops::LinearTile::GgufMatrix, .splits = 1}},
            std::pair{200u, ops::LinearConfig{.tile = ops::LinearTile::GgufPrefill, .splits = 2}}}) {
        const Matrix m(backend, TrellisT3, 2048, 256, 21);
        ops::Projection p(256, 2048, ops::BlockWeights{{m.segment(0)}});
        bool refused = false;
        try {
          static_cast<void>(ops::Linear::plan({{256, 2048}, rows, ops::LinearEpilogue::None}, config, p));
        } catch (const std::invalid_argument &) {
          refused = true;
        }
        require(refused, "an oQh plan of the matrix tile past a decode tile's rows, or of a split prefill tile");
      }
      std::cout << "trellis-linear: " << cases
                << " projections on the matrix and prefill tiles PASS, the largest error " << std::setprecision(2)
                << worst << " of its fp32 accumulation bound\n";
    } catch (const std::exception &e) {
      std::cerr << "trellis-linear: FAIL: " << e.what() << '\n';
      return 1;
    }
  }
  return 0;
}
