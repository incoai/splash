// NemoChonk Nano's GGUF formats against the CPU reference
// (GgufFormatReference.hpp, whose values the goldens tie to GGML's):
//   nano-formats METALLIB
// For each grid format its routed experts are streamed in: the native blocks
// split into slot planes, and every expand and contract kernel over those
// slots against a CPU product. A flipped bit of a plane must show in each.
// For the trunk's K-quants and IQ4_XS the loader's reading of them, and the
// projections and the draft head over native Q4_K and Q5_K rows.
#include "GgufFormatReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "Bfloat16.hpp"
#include "metal/abi/LatentExperts.h"
#include "model/LatentExpertStore.hpp"
#include "model/NemoChonk.hpp"
#include "ops/HybridText.hpp"

#include <dispatch/dispatch.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace splash::test;
using namespace splash::metal;
using namespace gguf_reference;
using splash::roundBfloat16;
using splash::widenBfloat16;

template <class T> T *data(const MetalBuffer &b) { return static_cast<T *>(b.contents()); }

// Routes of each expert: every row tile of the batch kernels (8 to 64 rows in
// steps of 8) and every one of the dedup kernels (1 to 4 rows).
constexpr uint32_t kRoutesOf[] = {2, 8, 11, 17, 30, 33, 43, 49, 57};
constexpr uint32_t kExperts = std::size(kRoutesOf);
constexpr uint32_t kRoutes = std::accumulate(std::begin(kRoutesOf), std::end(kRoutesOf), 0u);
constexpr uint32_t kRows = kRoutes / LATENT_ROUTES;
static_assert(kRoutes % LATENT_ROUTES == 0);

enum Way { One, Dedup, HalfOne, HalfDedup, Batch, Ways };
constexpr const char *kWays[Ways] = {"_streamed_", "_dedup_streamed_", "_half_streamed_", "_half_dedup_streamed_",
                                     "_batch_streamed_"};
bool isHalf(int way) { return way == HalfOne || way == HalfDedup; }

double clampedSquare(double v) {
  const double t = 16.0 * std::tanh(std::max(0.0, v) / 16.0);
  return t * t;
}

// One matrix of every expert, `up` the expansion (768 inputs, 4096 outputs).
struct Matrix final {
  Fmt format;
  bool up;
  uint32_t inputs, outputs;
  LatentSlotParams at{};
  std::vector<uint8_t> native{}; // the experts' blocks one after the other
  std::vector<float> values{};   // GGML's
  std::shared_ptr<std::vector<MetalBuffer>> chunks = std::make_shared<std::vector<MetalBuffer>>();
  MetalBuffer table{};

  [[nodiscard]] uint8_t *slot(uint32_t e) const { return data<uint8_t>((*chunks)[e % 2]) + uint64_t{e / 2} * at.stride; }
};

template <class Rows> Matrix makeMatrix(MetalBackend &backend, Fmt f, bool up, Rows rows) {
  Matrix m{f, up, up ? LATENT_WIDTH : LATENT_HIDDEN, up ? LATENT_HIDDEN : LATENT_WIDTH};
  const std::string what = std::string(fmtName(f)) + (up ? " expand" : " contract");
  const QuantFormat &q = kQuantFormats[f];
  const uint64_t groups = uint64_t{LATENT_WIDTH} * LATENT_HIDDEN / 32u, blocks = groups / 8u;
  const uint64_t bytes = splash::model::latentExpertMatrixBytes(f);
  const auto [plane0Bytes, plane1Bytes] = splash::model::latentPlaneBytes(f);
  require(q.meta_groups == 8 && bytes == groups * (plane0Bytes + plane1Bytes) + blocks * q.meta_bytes,
          what + ": the planes are not the native bytes");
  // The matrix lies past the start of its slot, as a layer's second does.
  m.at.plane0 = 256;
  m.at.plane1 = static_cast<uint32_t>(m.at.plane0 + groups * plane0Bytes);
  m.at.meta = static_cast<uint32_t>(m.at.plane1 + groups * plane1Bytes);
  m.at.stride = static_cast<uint32_t>((m.at.meta + blocks * q.meta_bytes + 256u + 255u) & ~uint64_t{255});
  m.native = rows(m.outputs * kExperts, m.inputs);
  require(m.native.size() == bytes * kExperts, what + ": unexpected native bytes");
  m.values.resize(uint64_t{kExperts} * m.outputs * m.inputs);
  for (int c = 0; c < 2; ++c) {
    m.chunks->push_back(sharedBuffer(backend, uint64_t{(kExperts + 1) / 2} * m.at.stride));
    std::memset(m.chunks->back().contents(), 0xA5, m.chunks->back().sizeBytes());
  }
  m.table = sharedBuffer(backend, LATENT_EXPERTS * 4);
  std::fill_n(data<uint32_t>(m.table), LATENT_EXPERTS, LATENT_EXPERT_NO_SLOT);
  for (uint32_t e = 0; e < kExperts; ++e) {
    data<uint32_t>(m.table)[e] = (e % 2) << 24 | e / 2;
    // In four parts, out of order, as the store's readers split a matrix.
    const uint8_t *src = m.native.data() + e * bytes;
    const uint64_t part = blocks / 4u;
    for (uint64_t p : {2u, 0u, 3u, 1u})
      splash::model::unpackLatentBlocks(f, src + p * part * q.block_bytes, m.slot(e), m.at, p * part, part);
    const uint8_t *slot = m.slot(e);
    bool same = std::all_of(slot, slot + m.at.plane0, [](uint8_t b) { return b == 0xA5; }) &&
                std::all_of(slot + m.at.meta + blocks * q.meta_bytes, slot + m.at.stride, [](uint8_t b) { return b == 0xA5; });
    for (uint64_t g = 0; g < groups; ++g) {
      uint8_t p0[64], p1[8];
      groupPack(f, src, static_cast<uint32_t>(g), m.values.data() + (e * groups + g) * 32u, p0, p1);
      // groupPack gives the trunk's planes. An expert slot keeps IQ2_XXS's and IQ3_XXS's as the block stores them.
      if (f == IQ2XXS) std::memcpy(p0, src + g / 8u * q.block_bytes + 2u + g % 8u * 8u, 8);
      if (f == IQ3XXS) {
        std::memcpy(p0, src + g / 8u * q.block_bytes + 2u + g % 8u * 8u, 8);
        std::memcpy(p1, src + g / 8u * q.block_bytes + 66u + g % 8u * 4u, 4);
      }
      same &= !std::memcmp(slot + m.at.plane0 + g * plane0Bytes, p0, plane0Bytes) &&
              !std::memcmp(slot + m.at.plane1 + g * plane1Bytes, p1, plane1Bytes);
    }
    for (uint64_t b = 0; b < blocks; ++b) {
      uint8_t meta[32];
      metaPack(f, src, static_cast<uint32_t>(b), meta);
      same &= !std::memcmp(slot + m.at.meta + b * q.meta_bytes, meta, q.meta_bytes);
    }
    require(same, what + ": slot planes differ from the reference's");
  }
  return m;
}

struct Routing final {
  MetalBuffer ids, grouped[2], tiles[2]; // [1] the batch kernels', of up to 64 rows
};

Routing makeRouting(MetalBackend &backend, std::mt19937 &rng) {
  Routing r;
  r.ids = sharedBuffer(backend, kRoutes * 4);
  auto *next = data<uint32_t>(r.ids);
  for (uint32_t e = 0; e < kExperts; ++e) next = std::fill_n(next, kRoutesOf[e], e);
  std::shuffle(data<uint32_t>(r.ids), next, rng);
  struct {
    uint32_t count, maxRows, expandGridX, contractGridX;
  } params{kRoutes, 0, 0, 0};
  CommandGraph graph;
  for (int batch = 0; batch < 2; ++batch) {
    r.grouped[batch] = sharedBuffer(backend, kRoutes * 4);
    r.tiles[batch] = sharedBuffer(backend, (2 + kRoutes / 4 + LATENT_EXPERTS) * 16);
    params.maxRows = batch ? 64u : 4u;
    params.expandGridX = LATENT_HIDDEN / 32u;
    params.contractGridX = batch ? LATENT_WIDTH / LATENT_CONTRACT_TILE : LATENT_WIDTH / 16u;
    graph.add("latent_group", {r.ids, r.grouped[batch], r.tiles[batch]}, params, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
  }
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  return r;
}

// The inputs in each form the kernels read them: bf16 rows, halves of a
// sixteenth of them, and the batch kernels' grouped rows with their padding.
struct Inputs final {
  uint32_t rows;
  std::vector<float> values;
  MetalBuffer plain, halves, grouped;
};

template <class Draw> Inputs makeInputs(MetalBackend &backend, const Matrix &m, const Routing &routing, Draw draw) {
  Inputs x{m.up ? kRows : kRoutes, {}, {}, {}, {}};
  const uint64_t n = uint64_t{x.rows} * m.inputs;
  x.values.resize(n);
  x.plain = sharedBuffer(backend, n * 2);
  x.halves = sharedBuffer(backend, n * 2);
  x.grouped = sharedBuffer(backend, uint64_t{kRoutes + 64} * m.inputs * 2);
  std::memset(x.grouped.contents(), 0, x.grouped.sizeBytes());
  for (uint64_t i = 0; i < n; ++i) {
    // Halves hold the expansion's outputs, so a value of theirs is taken for both.
    const float v = m.up ? draw() : h2f(f2h(draw() / 16.0F)) * 16.0F;
    data<uint16_t>(x.plain)[i] = roundBfloat16(v);
    x.values[i] = widenBfloat16(data<uint16_t>(x.plain)[i]);
    data<uint16_t>(x.halves)[i] = f2h(x.values[i] / 16.0F);
  }
  for (uint32_t g = 0; g < kRoutes; ++g) {
    const uint32_t route = data<uint32_t>(routing.grouped[1])[g];
    std::memcpy(data<uint16_t>(x.grouped) + uint64_t{g} * m.inputs,
                data<uint16_t>(x.plain) + uint64_t{m.up ? route / LATENT_ROUTES : route} * m.inputs, m.inputs * 2);
  }
  return x;
}

// The products by route and column: with GGML's weights, and with those the
// batch kernels stage, rounded to bf16.
struct Products final {
  std::vector<double> exact, staged, magnitude;
};

Products multiply(const Matrix &m, const Routing &routing, const Inputs &x) {
  Products p;
  const size_t n = size_t{kRoutes} * m.outputs;
  p.exact.resize(n);
  p.staged.resize(n);
  p.magnitude.resize(n);
  Products *out = &p;
  const uint32_t *ids = data<uint32_t>(routing.ids);
  std::vector<float> rounded(m.values.size());
  for (size_t i = 0; i < rounded.size(); ++i) rounded[i] = widenBfloat16(roundBfloat16(m.values[i]));
  const float *staged = rounded.data();
  dispatch_apply(kRoutes, DISPATCH_APPLY_AUTO, ^(size_t route) {
    const float *row = x.values.data() + (m.up ? route / LATENT_ROUTES : route) * m.inputs;
    for (uint32_t c = 0; c < m.outputs; ++c) {
      const size_t first = (size_t{ids[route]} * m.outputs + c) * m.inputs;
      double exact = 0, rough = 0, magnitude = 0;
      for (uint32_t k = 0; k < m.inputs; ++k) {
        const double product = double(row[k]) * m.values[first + k];
        exact += product;
        magnitude += std::fabs(product);
        rough += double(row[k]) * staged[first + k];
      }
      const size_t i = route * m.outputs + c;
      out->exact[i] = exact, out->staged[i] = rough, out->magnitude[i] = magnitude;
    }
  });
  return p;
}

// The outputs of one kernel by route and column, as it wrote them.
std::vector<uint16_t> run(MetalBackend &backend, const Matrix &m, const Routing &r, const Inputs &x, int way,
                          uint32_t routes = LATENT_ROUTES) {
  const auto y = sharedBuffer(backend, uint64_t{kRoutes + 64} * m.outputs * 2);
  std::fill_n(data<uint16_t>(y), y.sizeBytes() / 2, uint16_t{0xAAAA});
  const std::string name = std::string("latent_") + (m.up ? "expand" : "contract") + kWays[way] + fmtName(m.format);
  const uint32_t columns = m.up ? 32u : 16u;
  const uint64_t grid = m.up ? 0u : 16u;
  const MetalBuffer &in = way == Batch ? x.grouped : isHalf(way) && !m.up ? x.halves : x.plain;
  CommandGraph graph;
  if (way == One || way == HalfOne) {
    graph.add(name, {in, m.table, r.ids, y}, m.at, {m.outputs / columns, kRoutes, 1});
  } else if (way == Batch) {
    const uint32_t tile = m.up ? LATENT_EXPAND_TILE : LATENT_CONTRACT_TILE;
    graph.add(name, {in, m.table, r.grouped[1], r.tiles[1], y}, m.at,
              {m.outputs / tile, kRoutes / 64 + LATENT_EXPERTS, 1}, IndirectGrid{r.tiles[1], grid}, {tile, 1, 1});
  } else {
    graph.add(name, {in, m.table, r.grouped[0], r.tiles[0], y}, m.at, {m.outputs / columns, kRoutes, 1},
              IndirectGrid{r.tiles[0], grid}, {256, 1, 1});
  }
  graph.specialize({{LATENT_CONSTANT_ROUTES, routes}});
  graph.addresses(m.chunks);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const uint16_t *out = data<uint16_t>(y);
  require(std::all_of(out + uint64_t{kRoutes} * m.outputs, out + uint64_t{kRoutes + 64} * m.outputs,
                      [](uint16_t v) { return v == 0xAAAA; }),
          name + ": wrote past its rows");
  std::vector<uint16_t> result(uint64_t{kRoutes} * m.outputs);
  // The batch expansion leaves its rows grouped.
  for (uint32_t i = 0; i < kRoutes; ++i)
    std::memcpy(result.data() + uint64_t{way == Batch && m.up ? data<uint32_t>(r.grouped[1])[i] : i} * m.outputs,
                out + uint64_t{i} * m.outputs, m.outputs * 2);
  return result;
}

// What a kernel stores for the product v.
uint16_t stored(const Matrix &m, int way, double v) {
  if (!m.up) return roundBfloat16(float(v));
  if (isHalf(way)) return f2h(float(clampedSquare(float(v)) / 16.0));
  return roundBfloat16(float(clampedSquare(widenBfloat16(roundBfloat16(float(v))))));
}

// Outputs off the CPU's on inputs whose every sum fp32 and half hold exactly.
// The contraction must agree to the bit; the expansion's tanh may round its
// result to the next value.
size_t wrong(const Matrix &m, const Products &p, const std::vector<uint16_t> &out, int way) {
  size_t count = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    const int want = stored(m, way, (way == Batch ? p.staged : p.exact)[i]);
    count += std::abs(int(out[i]) - want) > (m.up ? 1 : 0);
  }
  return count;
}

void gridFormat(MetalBackend &backend, Fmt f) {
  std::mt19937 rng(0x6E616E6F + f);
  for (const bool up : {true, false}) {
    const std::string what = std::string(fmtName(f)) + (up ? " expand" : " contract");
    const Routing routing = makeRouting(backend, rng);
    // Powers of two for scales and inputs of 1 to 3 sixteenths: a sum of eight
    // products has 11 bits at most and a whole one 24.
    const float d = f == IQ1S || f == IQ1M ? 0.125F : f == IQ3XXS ? 1.0F / 128 : 1.0F / 64;
    {
      const Matrix m = makeMatrix(backend, f, up, [&](uint32_t n, uint32_t k) {
        return makeNative(f, n, k, rng, [&] { return f2h(d); });
      });
      const Inputs x = makeInputs(backend, m, routing, [&] {
        const float v = float(1 + rng() % 3) / 16.0F;
        return rng() & 1 ? v : -v;
      });
      const Products p = multiply(m, routing, x);
      for (int way = 0; way < Ways; ++way) {
        const size_t off = wrong(m, p, run(backend, m, routing, x, way), way);
        require(!off, what + kWays[way] + ": " + std::to_string(off) + " outputs differ from the CPU product");
      }
      // The control: one bit of one plane of one expert.
      const QuantFormat &q = kQuantFormats[f];
      const uint64_t groups = uint64_t{LATENT_WIDTH} * LATENT_HIDDEN / 32u;
      const struct {
        const char *name;
        uint64_t start, bytes;
      } planes[] = {{"plane0", m.at.plane0, groups * splash::model::latentPlaneBytes(f)[0]},
                    {"plane1", m.at.plane1, groups * splash::model::latentPlaneBytes(f)[1]},
                    {"scales", m.at.meta, groups / 8u * q.meta_bytes}};
      for (const auto &plane : planes)
        for (int trial = 0; plane.bytes && trial < 4; ++trial) {
          const bool scales = &plane == &planes[2];
          // Bit 9 of a halfword: half of a scale d, or a scale of IQ1_M.
          const uint64_t at = scales ? rng() % (plane.bytes / q.meta_bytes) * q.meta_bytes + 1u : rng() % plane.bytes;
          const uint8_t bit = static_cast<uint8_t>(1u << (scales ? 1u : rng() % 8u));
          uint8_t &byte = m.slot(kExperts - 1)[plane.start + at];
          byte ^= bit;
          for (int way = 0; way < Ways; ++way)
            require(wrong(m, p, run(backend, m, routing, x, way), way) > 0,
                    what + kWays[way] + ": a wrong bit of " + plane.name + " went unseen");
          byte ^= bit;
        }
    }
    // Scales and inputs as a model has them. A half product of eight terms
    // rounds each by 2^-11, a weight staged in bf16 by 2^-9.
    const Matrix m = makeMatrix(backend, f, up, [&](uint32_t n, uint32_t k) { return makeNative(f, n, k, rng); });
    std::normal_distribution<float> normal(0.0F, 2.0F);
    const Inputs x = makeInputs(backend, m, routing, [&] { return normal(rng); });
    const Products p = multiply(m, routing, x);
    std::printf("%-15s exact inputs agree, a wrong bit is seen; real inputs, largest error over sum|xw|:", what.c_str());
    for (int way = 0; way < Ways; ++way) {
      const auto out = run(backend, m, routing, x, way);
      double worst = 0;
      for (size_t i = 0; i < out.size(); ++i) {
        const double v = p.exact[i], bound = std::ldexp(p.magnitude[i], -8);
        const double got = m.up && isHalf(way) ? double(h2f(out[i])) * 16.0 : double(widenBfloat16(out[i]));
        // Two roundings to 8 bits on the way to an output.
        const double low = v - bound, high = v + bound, slack = 1.0 + std::ldexp(1.0, -6);
        const bool inside = up ? got <= clampedSquare(high) * slack + 1e-6 && got >= clampedSquare(low) / slack - 1e-6
                               : std::fabs(got - v) <= bound + std::ldexp(std::fabs(v), -8);
        require(inside, what + kWays[way] + ": an output is outside its error bound");
        const double seen = up ? 16.0 * std::atanh(std::min(std::sqrt(got) / 16.0, 0.9999)) : got;
        if (!up || (v > 0 && v < 16)) worst = std::max(worst, std::fabs(seen - v) / p.magnitude[i]);
      }
      std::printf(" %.1e", worst);
      // With fewer routes a token the same routes come from more tokens: each
      // finds its own row, so rows repeated for them give the same outputs.
      if (!up || way == Batch) continue;
      for (const uint32_t routes : {5u, 2u, 1u}) {
        Inputs more{kRoutes / routes, {}, sharedBuffer(backend, uint64_t{kRoutes / routes} * m.inputs * 2), {}, {}};
        for (uint32_t row = 0; row < more.rows; ++row)
          std::memcpy(data<uint16_t>(more.plain) + uint64_t{row} * m.inputs,
                      data<uint16_t>(x.plain) + uint64_t{row * routes / LATENT_ROUTES} * m.inputs, m.inputs * 2);
        require(run(backend, m, routing, more, way, routes) == out,
                what + kWays[way] + ": " + std::to_string(routes) + " routes a token read other rows");
      }
    }
    std::printf("\n");
  }
}

std::vector<float> valuesOf(Fmt f, const std::vector<uint8_t> &native, uint32_t rows, uint32_t inputs) {
  std::vector<float> values(size_t{rows} * inputs);
  for (uint32_t r = 0; r < rows; ++r)
    rowValues(f, native.data() + size_t{r} * rowBytes(f, inputs), inputs, values.data() + size_t{r} * inputs);
  return values;
}

// The loader's reading of trunk rows it widens, and every bit of one block.
void trunkDecoding(Fmt f) {
  std::mt19937 rng(0x7472756E + f);
  const std::string what = std::string(fmtName(f)) + " trunk rows";
  const uint32_t type = kQuantFormats[f].ggml_type;
  auto same = [&](const std::vector<uint8_t> &native, const std::vector<float> &values, uint32_t rows, uint32_t inputs) {
    std::vector<uint16_t> got(values.size());
    splash::model::convertRawToBf16(type, native.data(), got.data(), rows, inputs);
    for (size_t i = 0; i < got.size(); ++i)
      if (widenBfloat16(got[i]) != widenBfloat16(roundBfloat16(values[i]))) return false;
    return true;
  };
  // 6144 blocks go to several threads, 7 rows to one.
  for (const uint32_t rows : {512u, 7u}) {
    const auto native = makeNative(f, rows, WIDE_WIDTH, rng);
    require(same(native, valuesOf(f, native, rows, WIDE_WIDTH), rows, WIDE_WIDTH), what + " differ from GGML's values");
  }
  const auto block = makeNative(f, 1, 256, rng);
  const auto clean = valuesOf(f, block, 1, 256);
  uint32_t bits = 0, seen = 0;
  for (size_t bit = 0; bit < block.size() * 8; ++bit) {
    auto flipped = block;
    flipped[bit / 8] ^= uint8_t(1u << (bit % 8));
    const auto values = valuesOf(f, flipped, 1, 256);
    if (!std::ranges::all_of(values, [](float v) { return std::isfinite(v); })) continue;
    require(same(flipped, values, 1, 256), what + ": bit " + std::to_string(bit) + " is read wrong");
    ++bits;
    seen += !same(flipped, clean, 1, 256);
  }
  // A scale of zero or a rounding to bf16 may hide a bit, but few.
  require(seen * 100 >= bits * 95, what + ": wrong bits go unseen");
  std::printf("%-15s loader's bf16 values equal GGML's, %u of %u wrong bits seen\n", what.c_str(), seen, bits);
}

// The kernels over native Q4_K and Q5_K rows, by HybridText's own choice of
// them, and the unpacked matrix it takes on other chips.
void trunkProjections(MetalBackend &backend, Fmt f) {
  using splash::ops::TextEpilogue;
  std::mt19937 rng(0x70726F6A + f);
  constexpr uint32_t kIn = WIDE_WIDTH, kMostRows = 64;
  splash::ops::HybridText text(backend, kMostRows, 64);
  const auto x = sharedBuffer(backend, uint64_t{kMostRows} * kIn * 2);
  std::vector<float> xs(size_t{kMostRows} * kIn);
  for (size_t i = 0; i < xs.size(); ++i) {
    xs[i] = float(int(rng() % 7) - 3) / 16.0F;
    data<uint16_t>(x)[i] = roundBfloat16(xs[i]);
  }
  for (const uint32_t outputs : {320u, 100u}) {
    const auto native = makeNative(f, outputs, kIn, rng, [] { return f2h(1.0F / 4096); });
    const auto values = valuesOf(f, native, outputs, kIn);
    splash::ops::TextMatrix m{sharedBuffer(backend, native.size()), outputs, kIn};
    m.trunkFormat = fmtName(f);
    std::memcpy(m.values.contents(), native.data(), native.size());
    if (outputs == 320) {
      const auto unpacked = sharedBuffer(backend, values.size() * 2);
      CommandGraph graph;
      graph.add(std::string("text_unpack_") + m.trunkFormat, {m.values, unpacked}, {values.size() / 1024, 1, 1}, {256, 1, 1});
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      for (size_t i = 0; i < values.size(); ++i)
        require(widenBfloat16(data<uint16_t>(unpacked)[i]) == widenBfloat16(roundBfloat16(values[i])),
                std::string("text_unpack_") + m.trunkFormat + " differs from GGML's values");
      // As a token table: its rows are the unpacked ones, to the bit, where they are embedded and where the
      // predictor pairs them with a hidden row.
      constexpr uint32_t kTokens = 5, kPairs = kTokens * 2 * kIn;
      const auto tokens = sharedBuffer(backend, kTokens * 4), rowsOut = sharedBuffer(backend, kTokens * kIn * 2);
      const auto streams = sharedBuffer(backend, uint64_t{kTokens} * 3 * kIn * 4);
      const auto pair = sharedBuffer(backend, kPairs * 2), pairWant = sharedBuffer(backend, kPairs * 2);
      const uint32_t picked[kTokens] = {0, 319, 7, 7, 200};
      std::memcpy(tokens.contents(), picked, sizeof(picked));
      const std::string name(m.trunkFormat);
      CommandGraph embed;
      embed.add("wide_embed_" + name, {tokens, m.values, streams}, {kIn / 256, kTokens, 1});
      embed.add("embed_rows_" + name, {tokens, m.values, rowsOut}, {kIn / 256, kTokens, 1});
      embed.add("prediction_pair_" + name, {tokens, m.values, x, x, x, pair}, {2, kTokens, 1});
      embed.add("prediction_pair", {tokens, unpacked, x, x, x, pairWant}, {2, kTokens, 1});
      static_cast<void>(backend.submitCommandAsync(embed.dispatches()).wait());
      for (uint32_t r = 0; r < kTokens; ++r)
        for (uint32_t c = 0; c < kIn; ++c) {
          const uint16_t want = data<uint16_t>(unpacked)[size_t{picked[r]} * kIn + c];
          bool equal = data<uint16_t>(rowsOut)[size_t{r} * kIn + c] == want;
          for (uint32_t j = 0; j < 3; ++j)
            equal &= data<float>(streams)[(size_t{r} * 3 + j) * kIn + c] == widenBfloat16(want);
          require(equal, name + " token table: an embedded row differs from its values");
        }
      require(!std::memcmp(pair.contents(), pairWant.contents(), kPairs * 2),
              name + " token table: the predictor's pair differs from the BF16 table's");
    }
    std::vector<double> exact(size_t{kMostRows} * outputs), staged(exact.size());
    for (uint32_t r = 0; r < kMostRows; ++r)
      for (uint32_t c = 0; c < outputs; ++c)
        for (uint32_t k = 0; k < kIn; ++k) {
          const float w = values[size_t{c} * kIn + k], v = xs[size_t{r} * kIn + k];
          exact[size_t{r} * outputs + c] += double(v) * w;
          staged[size_t{r} * outputs + c] += double(v) * widenBfloat16(roundBfloat16(w));
        }
    // Products off the CPU's, for a kernel's rows, output type and epilogue.
    auto off = [&](uint32_t rows, bool fp32, TextEpilogue epilogue) {
      const size_t n = size_t{rows} * outputs;
      const auto y = sharedBuffer(backend, n * 4);
      for (size_t i = 0; i < n; ++i) data<uint16_t>(y)[i] = roundBfloat16(0.5F);
      CommandGraph graph;
      text.project(graph, m, x, y, rows, fp32, epilogue);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const bool tiled = rows > 8 && !fp32 && outputs % 64 == 0;
      size_t count = 0;
      for (size_t i = 0; i < n; ++i) {
        const float v = float((tiled ? staged : exact)[i]), rounded = widenBfloat16(roundBfloat16(v));
        if (fp32) count += data<float>(y)[i] != v;
        else if (epilogue == TextEpilogue::Relu2)
          count += std::abs(int(data<uint16_t>(y)[i]) - int(roundBfloat16(float(clampedSquare(rounded))))) > 1;
        else
          count += widenBfloat16(data<uint16_t>(y)[i]) !=
                   (epilogue == TextEpilogue::Add ? widenBfloat16(roundBfloat16(0.5F + rounded)) : rounded);
      }
      return count;
    };
    auto each = [&](auto check) {
      for (const uint32_t rows : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 16u, 31u, 32u, 64u})
        for (const bool fp32 : {false, true}) check(rows, fp32, TextEpilogue::None);
      for (uint32_t rows = 1; rows <= 8; ++rows)
        for (const auto epilogue : {TextEpilogue::Relu2, TextEpilogue::Add}) check(rows, false, epilogue);
    };
    const std::string what = std::string(fmtName(f)) + " projection of " + std::to_string(outputs) + " outputs, rows ";
    each([&](uint32_t rows, bool fp32, TextEpilogue epilogue) {
      const size_t count = off(rows, fp32, epilogue);
      require(!count, what + std::to_string(rows) + ": " + std::to_string(count) + " outputs differ from the CPU product");
    });
    // Two parts of one result, each writing its own columns: the delta layers' input.
    splash::ops::TextMatrix whole{{}, 2 * outputs, kIn};
    for (const uint32_t first : {0u, outputs}) {
      splash::ops::TextMatrix part = m;
      part.first = first;
      part.stride = 2 * outputs;
      whole.parts.push_back(part);
    }
    for (const uint32_t rows : {1u, 3u, 4u, 8u, 9u, 16u, 32u, 64u}) {
      const auto y = sharedBuffer(backend, size_t{rows} * outputs * 4);
      std::memset(y.contents(), 0xFF, y.sizeBytes());
      CommandGraph graph;
      text.project(graph, whole, x, y, rows);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const bool tiled = rows > 8 && outputs % 64 == 0;
      size_t count = 0;
      for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < size_t{2} * outputs; ++c)
          count += widenBfloat16(data<uint16_t>(y)[r * 2 * outputs + c]) !=
                   widenBfloat16(roundBfloat16(float((tiled ? staged : exact)[r * outputs + c % outputs])));
      require(!count, what + std::to_string(rows) + " in two parts: " + std::to_string(count) + " outputs differ");
    }
    // The control: a wrong bit in the codes, then in the scales.
    for (const size_t at : {rowBytes(f, kIn) * 5u - 1u, rowBytes(f, kIn) * 5u + 5u}) {
      data<uint8_t>(m.values)[at] ^= 0x18;
      each([&](uint32_t rows, bool fp32, TextEpilogue epilogue) {
        if (epilogue == TextEpilogue::None && rows >= 4)
          require(off(rows, fp32, epilogue) > 0, what + std::to_string(rows) + ": a wrong bit went unseen");
      });
      data<uint8_t>(m.values)[at] ^= 0x18;
    }
  }
  std::printf("%-15s projections equal the CPU product, a wrong bit is seen\n", fmtName(f));
}

// The router's Q8_0 matrix with float logits, by the rows that choose its
// kernel: codes and scales whose products bf16 and the sums hold exactly.
void routerLogits(MetalBackend &backend) {
  std::mt19937 rng(0x726F7574);
  constexpr uint32_t kIn = WIDE_WIDTH, kOut = LATENT_EXPERTS, kMostRows = 128;
  splash::ops::HybridText text(backend, kMostRows, 64);
  splash::ops::TextMatrix m{sharedBuffer(backend, uint64_t{kIn} * kOut), kOut, kIn};
  m.scales = sharedBuffer(backend, uint64_t{kIn / 32} * kOut * 2);
  const auto x = sharedBuffer(backend, uint64_t{kMostRows} * kIn * 2);
  for (size_t i = 0; i < size_t{kIn} * kOut; ++i) data<int8_t>(m.values)[i] = int8_t(int(rng() % 255) - 127);
  for (size_t i = 0; i < size_t{kIn / 32} * kOut; ++i)
    data<uint16_t>(m.scales)[i] = roundBfloat16(1.0F / float(1024u << (rng() % 3)));
  for (size_t i = 0; i < size_t{kMostRows} * kIn; ++i)
    data<uint16_t>(x)[i] = roundBfloat16(float(int(rng() % 7) - 3) / 16.0F);
  auto off = [&](uint32_t rows, const std::vector<float> &want) {
    const auto y = sharedBuffer(backend, uint64_t{rows} * kOut * 4);
    CommandGraph graph;
    text.project(graph, m, x, y, rows, true);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    size_t count = 0;
    for (size_t i = 0; i < size_t{rows} * kOut; ++i) count += data<float>(y)[i] != want[i];
    return count;
  };
  std::vector<float> want(size_t{kMostRows} * kOut);
  for (uint32_t r = 0; r < kMostRows; ++r)
    for (uint32_t c = 0; c < kOut; ++c) {
      double sum = 0;
      for (uint32_t k = 0; k < kIn; ++k)
        sum += double(widenBfloat16(data<uint16_t>(x)[size_t{r} * kIn + k])) * data<int8_t>(m.values)[size_t{c} * kIn + k] *
               widenBfloat16(data<uint16_t>(m.scales)[size_t{c} * (kIn / 32) + k / 32]);
      want[size_t{r} * kOut + c] = float(sum);
    }
  for (const uint32_t rows : {1u, 4u, 8u, 9u, 31u, 32u, 33u, 64u, 100u, 128u}) {
    const std::string what = "router logits, rows " + std::to_string(rows);
    const size_t count = off(rows, want);
    require(!count, what + ": " + std::to_string(count) + " differ from the CPU product");
    // The same matrix as two parts of one result.
    splash::ops::TextMatrix whole{{}, 2 * kOut, kIn};
    for (const uint32_t first : {0u, kOut}) {
      splash::ops::TextMatrix part = m;
      part.first = first;
      part.stride = 2 * kOut;
      whole.parts.push_back(part);
    }
    const auto y = sharedBuffer(backend, uint64_t{rows} * kOut * 8);
    CommandGraph graph;
    text.project(graph, whole, x, y, rows, true);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    size_t apart = 0;
    for (size_t r = 0; r < rows; ++r)
      for (size_t c = 0; c < size_t{2} * kOut; ++c) apart += data<float>(y)[r * 2 * kOut + c] != want[r * kOut + c % kOut];
    require(!apart, what + " in two parts: " + std::to_string(apart) + " differ");
    if (rows < 4) continue;
    data<uint8_t>(m.values)[size_t{kIn} * 77 + 1234] ^= 0x18;
    require(off(rows, want) > 0, what + ": a wrong bit went unseen");
    data<uint8_t>(m.values)[size_t{kIn} * 77 + 1234] ^= 0x18;
  }
  std::puts("router logits equal the CPU product, a wrong bit is seen");
}

// The draft head over native Q4_K and Q5_K rows against the same weights in
// bf16, which hold them exactly: the packed proxy, the greedy tokens and the
// sampled distributions must be the same bits. The greedy tokens must also be
// the best of the whole head by the CPU's product.
void draftHead(MetalBackend &backend, Fmt f) {
  constexpr uint32_t kVocab = 2048 + 512, kBase = 2048, kCap = kBase + 32, kQueries = 4, kRare = 2300;
  constexpr uint32_t kTiles = kCap / TEXT_PROXY_TILE_ROWS;
  std::mt19937 rng(0x68656164 + f);
  const std::string what = std::string(fmtName(f)) + " draft head";
  const float unit = 1.0F / 4096;
  auto native = makeNative(f, kVocab, WIDE_WIDTH, rng, [&] { return f2h(unit); });
  // Scales of 1, 2 or 4 and any minimum: weights of 7 bits.
  for (size_t b = 0; b < native.size(); b += kQuantFormats[f].block_bytes)
    for (uint32_t j = 0; j < 4; ++j) {
      uint8_t *sc = native.data() + b + 4;
      const uint32_t low = 1u << (rng() % 3), high = 1u << (rng() % 3), least = rng() % 64, most = rng() % 64;
      sc[j] = uint8_t(low);
      sc[j + 4] = uint8_t(least | (most >> 4) << 6);
      sc[j + 8] = uint8_t(high | (most & 15u) << 4);
    }
  const auto values = valuesOf(f, native, kVocab, WIDE_WIDTH);
  splash::ops::TextMatrix heads[2] = {{sharedBuffer(backend, native.size()), kVocab, WIDE_WIDTH},
                                      {sharedBuffer(backend, values.size() * 2), kVocab, WIDE_WIDTH}};
  heads[0].trunkFormat = fmtName(f);
  std::memcpy(heads[0].values.contents(), native.data(), native.size());
  for (size_t i = 0; i < values.size(); ++i) {
    data<uint16_t>(heads[1].values)[i] = roundBfloat16(values[i]);
    require(widenBfloat16(roundBfloat16(values[i])) == values[i], what + ": the test's weights do not fit bf16");
  }
  // Each query leans to one token, the last to one outside the base rows.
  const uint32_t wanted[kQueries] = {1100, 1777, 2047, kRare};
  const auto x = sharedBuffer(backend, uint64_t{kQueries} * WIDE_WIDTH * 2);
  std::vector<uint32_t> best(kQueries);
  for (uint32_t q = 0; q < kQueries; ++q) {
    std::vector<double> row(WIDE_WIDTH);
    for (uint32_t k = 0; k < WIDE_WIDTH; ++k) {
      row[k] = std::clamp(std::round(values[size_t{wanted[q]} * WIDE_WIDTH + k] / unit / 24.0F), -3.0F, 3.0F) / 16.0;
      data<uint16_t>(x)[size_t{q} * WIDE_WIDTH + k] = roundBfloat16(float(row[k]));
    }
    double top = -1e30;
    for (uint32_t t = 1000; t < kVocab; ++t) {
      if (t >= kBase && t != kRare) continue; // no other token outside the base is packed
      double sum = 0;
      for (uint32_t k = 0; k < WIDE_WIDTH; ++k) sum += row[k] * values[size_t{t} * WIDE_WIDTH + k];
      if (sum > top) top = sum, best[q] = t;
    }
    require(best[q] == wanted[q], what + ": the test's query does not lean to its token");
  }
  const auto pairs = sharedBuffer(backend, 8), params = sharedBuffer(backend, kQueries * sizeof(TextDraftRowParams));
  data<uint32_t>(pairs)[0] = kBase;
  data<uint32_t>(pairs)[1] = kRare;
  splash::ops::HybridText text(backend, 8, 64);
  struct Result {
    std::vector<uint8_t> codes, scales, greedy, sampled, distributions;
    bool operator==(const Result &) const = default;
  };
  auto draft = [&](const splash::ops::TextMatrix &head) {
    auto zeroed = [&](uint64_t bytes) {
      auto b = sharedBuffer(backend, bytes);
      std::memset(b.contents(), 0, bytes);
      return b;
    };
    auto bytes = [](const MetalBuffer &b) { return std::vector<uint8_t>(data<uint8_t>(b), data<uint8_t>(b) + b.sizeBytes()); };
    splash::ops::ProxyDraftHead proxy{zeroed(uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 16),
                                      zeroed(uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 4),
                                      zeroed(uint64_t{kCap} * 4), kCap, kBase + 1};
    std::fill_n(data<uint32_t>(proxy.dv2v), kCap, UINT32_MAX);
    Result r;
    const auto ids = zeroed(kQueries * 4), dist = zeroed(kQueries * sizeof(TextProxySampleDist));
    for (const float temperature : {0.0F, 0.7F}) {
      for (uint32_t q = 0; q < kQueries; ++q)
        data<TextDraftRowParams>(params)[q] = {TEXT_ALLOW_MASKED, temperature, 11u + q, 5u, 0u, {}};
      CommandGraph graph;
      text.packProxyRows(graph, head, proxy, pairs, kBase, true, 0);
      text.packProxyRows(graph, head, proxy, pairs, 1, false, 0);
      text.proposeProxy(graph, head, proxy, x, params, ids, dist, kQueries);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      (temperature > 0 ? r.sampled : r.greedy) = bytes(ids);
    }
    r.codes = bytes(proxy.codes), r.scales = bytes(proxy.scales), r.distributions = bytes(dist);
    return r;
  };
  const Result rows = draft(heads[0]), wide = draft(heads[1]);
  require(rows.codes == wide.codes && rows.scales == wide.scales, what + ": the packed proxy differs from bf16's");
  require(!std::memcmp(rows.greedy.data(), best.data(), rows.greedy.size()), what + ": a greedy token is not the best");
  require(rows == wide, what + ": the drafted tokens or their probabilities differ from bf16's");
  // The control: a wrong bit in a packed row's codes, then in the rare token's.
  for (const uint32_t token : {1100u, kRare}) {
    uint8_t &byte = data<uint8_t>(heads[0].values)[uint64_t{token + 1u} * rowBytes(f, WIDE_WIDTH) - 1];
    byte ^= 0x88;
    require(!(draft(heads[0]) == wide), what + ": a wrong bit went unseen");
    byte ^= 0x88;
  }
  rejects([&] {
    CommandGraph graph;
    auto small = heads[0];
    small.values = backend.view(small.values, 0, native.size() - rowBytes(f, WIDE_WIDTH));
    splash::ops::ProxyDraftHead proxy{sharedBuffer(backend, uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 16),
                                      sharedBuffer(backend, uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 4),
                                      sharedBuffer(backend, uint64_t{kCap} * 4), kCap, kBase};
    text.packProxyRows(graph, small, proxy, pairs, kBase, true, 0);
  }, "proxy source weights", what + ": a head a row short was accepted");
  std::printf("%-15s proxy, tokens and probabilities equal bf16's, a wrong bit is seen\n", what.c_str());
}

// A head of a keep-list's rows alone (--output-keep-list): its logits spread
// over the vocabulary's against the CPU product, and the drafts it gives as
// token ids.
void keptHead(MetalBackend &backend, Fmt f) {
  constexpr uint32_t kVocab = 4096, kBase = 2048, kCap = kBase + 32, kQueries = 4, kIn = WIDE_WIDTH;
  constexpr uint32_t kTiles = kCap / TEXT_PROXY_TILE_ROWS;
  std::mt19937 rng(0x6B657074 + f);
  const std::string what = std::string(fmtName(f)) + " kept head";
  const auto native = makeNative(f, kVocab, kIn, rng, [] { return f2h(1.0F / 4096); });
  const auto values = valuesOf(f, native, kVocab, kIn);
  // Every token below 1000, then four of five: runs and gaps.
  std::vector<uint32_t> keep;
  for (uint32_t t = 0; t < kVocab; ++t)
    if (t < 1000 || t % 5 != 3) keep.push_back(t);
  keep.resize((keep.size() + 63) / 64 * 64, keep.back());
  const auto rows = static_cast<uint32_t>(keep.size());
  splash::ops::TextMatrix head{sharedBuffer(backend, rows * rowBytes(f, kIn)), rows, kIn};
  head.trunkFormat = fmtName(f);
  head.vocabulary = kVocab;
  head.tokenRows = sharedBuffer(backend, uint64_t{kVocab} * 4);
  head.rowTokens = sharedBuffer(backend, uint64_t{rows} * 4);
  head.kept = sharedBuffer(backend, uint64_t{kQueries} * rows * 4);
  splash::model::readKeptRows(keep, rowBytes(f, kIn), {data<uint8_t>(head.values), head.values.sizeBytes()},
                              [&](uint64_t at, std::span<uint8_t> to) {
                                std::memcpy(to.data(), native.data() + at, to.size());
                              });
  std::fill_n(data<uint32_t>(head.tokenRows), kVocab, ~0u);
  for (uint32_t row = rows; row-- > 0;) data<uint32_t>(head.tokenRows)[keep[row]] = row;
  std::memcpy(head.rowTokens.contents(), keep.data(), size_t{rows} * 4);
  // Queries lean to kept tokens, but the second to one off the list.
  const uint32_t wanted[kQueries] = {1100, 1778, 2047, 2300};
  const auto x = sharedBuffer(backend, uint64_t{kQueries} * kIn * 2);
  for (uint32_t q = 0; q < kQueries; ++q)
    for (uint32_t k = 0; k < kIn; ++k)
      data<uint16_t>(x)[size_t{q} * kIn + k] = roundBfloat16(
          std::clamp(std::round(values[size_t{wanted[q]} * kIn + k] * 512.0F), -3.0F, 3.0F) / 16.0F);
  auto product = [&](uint32_t q, uint32_t token) {
    double sum = 0;
    for (uint32_t k = 0; k < kIn; ++k)
      sum += double(widenBfloat16(data<uint16_t>(x)[size_t{q} * kIn + k])) * values[size_t{token} * kIn + k];
    return float(sum);
  };
  splash::ops::HybridText text(backend, 8, 64);
  const auto logits = sharedBuffer(backend, uint64_t{kQueries} * kVocab * 4);
  auto offProducts = [&] {
    std::memset(logits.contents(), 0, logits.sizeBytes());
    CommandGraph graph;
    text.project(graph, head, x, logits, kQueries, true);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    size_t count = 0;
    for (uint32_t q = 0; q < kQueries; ++q)
      for (uint32_t t = 0; t < kVocab; ++t)
        count += data<float>(logits)[size_t{q} * kVocab + t] !=
                 (t < 1000 || t % 5 != 3 ? product(q, t) : TEXT_LOGIT_OFF);
    return count;
  };
  require(!offProducts(), what + ": logits differ from the CPU product over the listed tokens");
  auto zeroed = [&](uint64_t bytes) {
    auto b = sharedBuffer(backend, bytes);
    std::memset(b.contents(), 0, bytes);
    return b;
  };
  const splash::ops::ProxyDraftHead proxy{zeroed(uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 16),
                                          zeroed(uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 4),
                                          zeroed(uint64_t{kCap} * 4), kCap, kBase};
  const auto pairs = zeroed(8), params = zeroed(kQueries * sizeof(TextDraftRowParams));
  const auto ids = zeroed(kQueries * 4), dist = zeroed(kQueries * sizeof(TextProxySampleDist));
  for (const float temperature : {0.7F, 0.0F}) {
    for (uint32_t q = 0; q < kQueries; ++q)
      data<TextDraftRowParams>(params)[q] = {TEXT_ALLOW_MASKED, temperature, 11u + q, 5u, 0u, {}};
    CommandGraph graph;
    text.packProxyRows(graph, head, proxy, pairs, kBase, true, 0);
    text.proposeProxy(graph, head, proxy, x, params, ids, dist, kQueries);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    for (uint32_t q = 0; q < kQueries; ++q) {
      const uint32_t token = data<uint32_t>(ids)[q];
      require(std::ranges::binary_search(keep, token), what + ": a draft is off the list");
      if (temperature > 0) {
        const auto &d = data<TextProxySampleDist>(dist)[q];
        require(d.token == token && d.count > 0, what + ": the distribution's token is not the draft");
        for (uint32_t i = 0; i < d.count; ++i)
          require(std::ranges::binary_search(keep, d.ids[i]), what + ": a candidate is off the list");
      } else if (q != 1) {
        // Another token may score above the one the query leans to (the query's values are clipped); a row mapped
        // back wrongly would score far below it.
        require(product(q, token) >= product(q, wanted[q]),
                what + ": a greedy draft, token " + std::to_string(token) + " at " + std::to_string(product(q, token)) +
                    ", scores below token " + std::to_string(wanted[q]) + " at " + std::to_string(product(q, wanted[q])));
      }
    }
  }
  // The control: a wrong bit in a kept row's scales must show.
  data<uint8_t>(head.values)[rowBytes(f, kIn) * 5u + 5u] ^= 0x18;
  require(offProducts() > 0, what + ": a wrong bit went unseen");

  const TemporaryDirectory directory("nano-keep");
  const auto path = directory.path() / "keep.txt";
  auto list = [&](uint32_t skip, uint32_t count) {
    std::string out = "# splash-keep-list v1 vocab=262144\n";
    for (uint32_t t = 0; t < count; ++t)
      if (t != skip) out += std::to_string(t) + "\n";
    writeFile(path, out);
    return splash::model::readNemoKeepList(path);
  };
  const auto read = list(~0u, 32769);
  require(read.size() == 32832 && read[32768] == 32768 && read.back() == 32768, what + ": the list is not padded");
  rejects([&] { list(9, 40000); }, "special", what + ": a list without the tool-call token was accepted");
  rejects([&] { list(~0u, 2000); }, "draft head's base", what + ": a short list was accepted");
  std::printf("%-15s kept logits equal the CPU product, drafts stay on the list\n", what.c_str());
}

// A draft head whose base is a list's tokens (--mtp-keep-list) instead of the
// head's first rows: it drafts a listed token past them, and none it lacks.
void draftList(MetalBackend &backend, Fmt f) {
  constexpr uint32_t kVocab = 4096, kBase = 2048, kCap = kBase + 32, kQueries = 4, kIn = WIDE_WIDTH;
  constexpr uint32_t kTiles = kCap / TEXT_PROXY_TILE_ROWS;
  std::mt19937 rng(0x6C697374 + f);
  const std::string what = std::string(fmtName(f)) + " draft list";
  const auto native = makeNative(f, kVocab, kIn, rng, [] { return f2h(1.0F / 4096); });
  const auto values = valuesOf(f, native, kVocab, kIn);
  splash::ops::TextMatrix head{sharedBuffer(backend, native.size()), kVocab, kIn};
  head.trunkFormat = fmtName(f);
  std::memcpy(head.values.contents(), native.data(), native.size());
  // The specials, then from the last token down, as a frequency order may run.
  std::vector<uint32_t> list(1000);
  std::iota(list.begin(), list.end(), 0u);
  for (uint32_t t = kVocab - 1; list.size() < kBase; --t) list.push_back(t);
  const std::vector<bool> listed = [&] {
    std::vector<bool> in(kVocab);
    for (const uint32_t t : list) in[t] = true;
    return in;
  }();
  const uint32_t wanted[kQueries] = {3100, 3500, 4095, 1100}; // the last off the list
  const auto x = sharedBuffer(backend, uint64_t{kQueries} * kIn * 2);
  for (uint32_t q = 0; q < kQueries; ++q)
    for (uint32_t k = 0; k < kIn; ++k)
      data<uint16_t>(x)[size_t{q} * kIn + k] = roundBfloat16(
          std::clamp(std::round(values[size_t{wanted[q]} * kIn + k] * 512.0F), -3.0F, 3.0F) / 16.0F);
  auto product = [&](uint32_t q, uint32_t token) {
    double sum = 0;
    for (uint32_t k = 0; k < kIn; ++k)
      sum += double(widenBfloat16(data<uint16_t>(x)[size_t{q} * kIn + k])) * values[size_t{token} * kIn + k];
    return float(sum);
  };
  splash::ops::HybridText text(backend, 8, 64);
  auto draft = [&](bool byList) {
    auto zeroed = [&](uint64_t bytes) {
      auto b = sharedBuffer(backend, bytes);
      std::memset(b.contents(), 0, bytes);
      return b;
    };
    const splash::ops::ProxyDraftHead proxy{zeroed(uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 16),
                                            zeroed(uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 4),
                                            zeroed(uint64_t{kCap} * 4), kCap, kBase};
    std::fill_n(data<uint32_t>(proxy.dv2v), kCap, UINT32_MAX);
    const auto pairs = zeroed(uint64_t{kBase} * 8), params = zeroed(kQueries * sizeof(TextDraftRowParams));
    const auto ids = zeroed(kQueries * 4), dist = zeroed(kQueries * sizeof(TextProxySampleDist));
    for (uint32_t q = 0; q < kQueries; ++q) data<TextDraftRowParams>(params)[q] = {TEXT_ALLOW_MASKED, 0, 0, 0, 0u, {}};
    CommandGraph graph;
    if (byList) {
      const uint32_t count = splash::model::nemoDraftPairs(list, nullptr, data<uint32_t>(pairs));
      text.packProxyRows(graph, head, proxy, pairs, count, false, 0);
    } else {
      text.packProxyRows(graph, head, proxy, pairs, kBase, true, 0);
    }
    text.proposeProxy(graph, head, proxy, x, params, ids, dist, kQueries);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    return std::vector<uint32_t>(data<uint32_t>(ids), data<uint32_t>(ids) + kQueries);
  };
  const auto byList = draft(true);
  for (uint32_t q = 0; q < kQueries; ++q) {
    require(byList[q] < kVocab && listed[byList[q]], what + ": a draft is off the list");
    if (listed[wanted[q]])
      require(product(q, byList[q]) >= product(q, wanted[q]), what + ": a listed token past the first rows was missed");
  }
  // The control: the first rows hold none of the three tokens.
  const auto first = draft(false);
  for (uint32_t q = 0; q < 3; ++q) require(first[q] < kBase, what + ": the plain base drafted past its rows");

  // A token a kept head holds no row of is left out, the rest packed together.
  const uint32_t three[] = {5, 6, 7};
  std::vector<uint32_t> tokenRows(8, ~0u);
  tokenRows[5] = 1, tokenRows[7] = 2;
  uint32_t pairs[6] = {};
  require(splash::model::nemoDraftPairs(three, tokenRows.data(), pairs) == 2 && pairs[0] == 0 && pairs[1] == 1 &&
              pairs[2] == 1 && pairs[3] == 2,
          what + ": a kept head's pairs are wrong");

  const TemporaryDirectory directory("nano-draft");
  const auto path = directory.path() / "draft.txt";
  // `count` ids from the last down, the specials after them, but `skip`.
  auto read = [&](uint32_t count, uint32_t skip, const std::string &tail = "") {
    std::string out = "# splash-draft-list v1 vocab=262144\n";
    for (uint32_t t = 0; t < count; ++t)
      if (const uint32_t id = count - 1 - t; id != skip) out += std::to_string(id) + "\n";
    writeFile(path, out + tail);
    return splash::model::readNemoDraftList(path);
  };
  const auto ordered = read(32768, ~0u, "40000\n");
  require(ordered.size() == 32768 && ordered.front() == 32767 && ordered.back() == 0,
          what + ": the base is not the first 32768 in their order");
  rejects([&] { read(32768, ~0u, "7\n"); }, "twice", what + ": a repeated id was accepted");
  rejects([&] { read(32768, 9, "40000\n"); }, "special", what + ": a base without the tool-call token was accepted");
  rejects([&] { read(2000, ~0u); }, "draft head's base", what + ": a short list was accepted");
  std::printf("%-15s a list's base drafts its tokens past the first rows\n", what.c_str());
}

// Fewer experts a token (--experts-per-token): the first of the model's ten,
// their weights over their own sum, and each kernel over routes at that count.
// The digest is of the ten's outputs, to compare two builds by.
void servedRoutes(MetalBackend &backend) {
  constexpr uint32_t kMost = 130;
  std::mt19937 rng(0x726F7574);
  auto random = [&](uint64_t floats, float scale) {
    const auto b = sharedBuffer(backend, floats * 4);
    for (uint64_t i = 0; i < floats; ++i) data<float>(b)[i] = float(int(rng() % 20001) - 10000) * 1e-4F * scale;
    return b;
  };
  auto halves = [&](uint64_t count) {
    const auto b = sharedBuffer(backend, count * 2);
    for (uint64_t i = 0; i < count; ++i) data<uint16_t>(b)[i] = roundBfloat16(float(int(rng() % 4001) - 2000) * 1e-3F);
    return b;
  };
  auto bytes = [](const MetalBuffer &b) { return std::vector<uint8_t>(data<uint8_t>(b), data<uint8_t>(b) + b.sizeBytes()); };
  uint64_t digest = 0xCBF29CE484222325;
  auto note = [&](const MetalBuffer &b) {
    for (const uint8_t byte : bytes(b)) digest = (digest ^ byte) * 0x100000001B3;
  };
  struct GroupParams {
    uint32_t count, maxRows, expandGridX, contractGridX;
  };
  const auto logits = random(uint64_t{kMost} * LATENT_EXPERTS, 4.0F), bias = random(LATENT_EXPERTS, 0.5F);
  const auto x = halves(uint64_t{kMost} * LATENT_WIDTH), norm = halves(LATENT_WIDTH);
  const auto values = halves(uint64_t{kMost} * LATENT_ROUTES * LATENT_WIDTH);
  constexpr uint32_t kFew = 4, kFewRoutes = 2 * LATENT_ROUTES;
  const auto codes = sharedBuffer(backend, uint64_t{kFew} * LATENT_W1_CODES_BYTES);
  const auto scales = sharedBuffer(backend, uint64_t{kFew} * LATENT_W1_SCALES_BYTES);
  for (uint64_t i = 0; i < codes.sizeBytes(); ++i) data<uint8_t>(codes)[i] = uint8_t(rng());
  for (uint64_t i = 0; i < scales.sizeBytes(); ++i) data<uint8_t>(scales)[i] = uint8_t(118 + rng() % 3);
  const auto few = sharedBuffer(backend, kFewRoutes * 4);
  for (uint32_t i = 0; i < kFewRoutes; ++i) data<uint32_t>(few)[i] = rng() % kFew;

  struct Routed {
    MetalBuffer ids, weights;
  };
  std::array<Routed, 2> ten;
  std::vector<uint16_t> expanded;
  for (uint32_t routes = LATENT_ROUTES; routes; --routes) {
    const std::string at = std::to_string(routes) + " routes a token: ";
    auto over = [&](CommandGraph &graph) { graph.specialize({{LATENT_CONSTANT_ROUTES, routes}}); };
    // One row and a prompt's rows alone, then a decode batch fused with its grouping.
    size_t batch = 0;
    for (const uint32_t rows : {kMost, 16u}) {
      const uint32_t count = rows * routes;
      const Routed got{sharedBuffer(backend, count * 4), sharedBuffer(backend, count * 4)};
      const Routed one{sharedBuffer(backend, routes * 4), sharedBuffer(backend, routes * 4)};
      const auto grouped = sharedBuffer(backend, count * 4);
      const auto tiles = sharedBuffer(backend, (2 + uint64_t{count} / 4 + LATENT_EXPERTS) * 16);
      const auto gathered = sharedBuffer(backend, uint64_t{count} * LATENT_WIDTH * 2);
      CommandGraph graph;
      if (rows <= 16) {
        graph.add("latent_routes_group", {logits, bias, got.ids, got.weights, grouped, tiles},
                  GroupParams{rows, 4u, 1u, 1u}, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
        over(graph);
      } else {
        graph.add("latent_routes", {logits, bias, got.ids, got.weights}, {rows, 1, 1}, {32, 1, 1});
        over(graph);
        graph.add("latent_group", {got.ids, grouped, tiles}, GroupParams{count, 64u, 1u, 1u}, {1, 1, 1},
                  {LATENT_EXPERTS, 1, 1});
      }
      graph.add("latent_routes", {logits, bias, one.ids, one.weights}, {1, 1, 1}, {32, 1, 1});
      over(graph);
      graph.add("latent_gather_x", {x, grouped, gathered}, {count, 1, 1}, {128, 1, 1});
      over(graph);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      if (routes == LATENT_ROUTES) {
        ten[batch] = got;
        note(got.ids), note(got.weights);
      }
      const auto *ids = data<uint32_t>(got.ids), *all = data<uint32_t>(ten[batch].ids);
      const float *weights = data<float>(got.weights);
      for (uint32_t row = 0; row < rows; ++row) {
        double sum = 0;
        auto sigmoid = [&](uint32_t j) {
          return 1.0 / (1.0 + std::exp(-double(data<float>(logits)[uint64_t{row} * LATENT_EXPERTS + ids[row * routes + j]])));
        };
        for (uint32_t j = 0; j < routes; ++j) {
          require(ids[row * routes + j] == all[row * LATENT_ROUTES + j], at + "not the first of the model's");
          sum += sigmoid(j);
        }
        for (uint32_t j = 0; j < routes; ++j)
          require(std::fabs(weights[row * routes + j] - 3.16 * sigmoid(j) / sum) < 1e-4, at + "wrong mixture weights");
      }
      require(!std::memcmp(one.ids.contents(), got.ids.contents(), routes * 4) &&
                  !std::memcmp(one.weights.contents(), got.weights.contents(), routes * 4),
              at + "one row routes otherwise than a batch");
      std::vector<uint32_t> seen(count);
      for (uint32_t g = 0; g < count; ++g) {
        const uint32_t route = data<uint32_t>(grouped)[g];
        require(route < count && !seen[route]++, at + "the groups do not hold each route once");
        require(!std::memcmp(data<uint16_t>(gathered) + uint64_t{g} * LATENT_WIDTH,
                             data<uint16_t>(x) + uint64_t{route / routes} * LATENT_WIDTH, LATENT_WIDTH * 2),
                at + "a route was gathered from another row");
      }
      ++batch;
    }
    // The mixture of the first is that of ten whose others weigh nothing.
    const auto kept = sharedBuffer(backend, uint64_t{kMost} * routes * LATENT_WIDTH * 2);
    const auto weights = random(uint64_t{kMost} * routes, 1.0F);
    const auto padded = sharedBuffer(backend, uint64_t{kMost} * LATENT_ROUTES * 4);
    std::memset(padded.contents(), 0, padded.sizeBytes());
    for (uint32_t row = 0; row < kMost; ++row) {
      std::memcpy(data<uint16_t>(kept) + uint64_t{row} * routes * LATENT_WIDTH,
                  data<uint16_t>(values) + uint64_t{row} * LATENT_ROUTES * LATENT_WIDTH, uint64_t{routes} * LATENT_WIDTH * 2);
      std::memcpy(data<float>(padded) + row * LATENT_ROUTES, data<float>(weights) + row * routes, routes * 4);
    }
    const auto mixed = sharedBuffer(backend, uint64_t{kMost} * LATENT_WIDTH * 2);
    const auto reference = sharedBuffer(backend, uint64_t{kMost} * LATENT_WIDTH * 2);
    // MXFP4 loaded whole: the routes of two tokens of ten, spread over more.
    const uint32_t fewRows = kFewRoutes / routes;
    const auto rowsOf = sharedBuffer(backend, uint64_t{fewRows} * LATENT_WIDTH * 2);
    for (uint32_t row = 0; row < fewRows; ++row)
      std::memcpy(data<uint16_t>(rowsOf) + uint64_t{row} * LATENT_WIDTH,
                  data<uint16_t>(x) + uint64_t{row * routes / LATENT_ROUTES} * LATENT_WIDTH, LATENT_WIDTH * 2);
    const auto grouped = sharedBuffer(backend, kFewRoutes * 4);
    const auto tiles = sharedBuffer(backend, (2 + kFewRoutes / 4 + LATENT_EXPERTS) * 16);
    const auto single = sharedBuffer(backend, uint64_t{kFewRoutes} * LATENT_HIDDEN * 2);
    const auto dedup = sharedBuffer(backend, uint64_t{kFewRoutes} * LATENT_HIDDEN * 2);
    const bool spreads = LATENT_ROUTES % routes == 0;
    CommandGraph graph;
    graph.add("latent_combine", {kept, weights, norm, mixed}, {kMost, 1, 1});
    over(graph);
    graph.add("latent_combine", {values, padded, norm, reference}, {kMost, 1, 1});
    graph.specialize({{LATENT_CONSTANT_ROUTES, LATENT_ROUTES}});
    if (spreads) {
      graph.add("latent_expand", {rowsOf, codes, scales, few, single}, {LATENT_HIDDEN / 16, kFewRoutes, 1});
      over(graph);
      graph.add("latent_group", {few, grouped, tiles}, GroupParams{kFewRoutes, 4u, LATENT_HIDDEN / 16u, LATENT_WIDTH / 16u},
                {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
      graph.add("latent_expand_dedup", {rowsOf, codes, scales, grouped, tiles, dedup},
                {LATENT_HIDDEN / 16, kFewRoutes, 1}, IndirectGrid{tiles, 0});
      over(graph);
    }
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    // As values: a lone product of -0 stays so, where a sum with the others' 0 is +0.
    require(std::equal(data<uint16_t>(mixed), data<uint16_t>(mixed) + uint64_t{kMost} * LATENT_WIDTH,
                       data<uint16_t>(reference),
                       [](uint16_t a, uint16_t b) { return widenBfloat16(a) == widenBfloat16(b); }),
            at + "the mixture is not the first's");
    if (spreads) {
      const std::vector<uint16_t> out(data<uint16_t>(single), data<uint16_t>(single) + single.sizeBytes() / 2);
      if (routes == LATENT_ROUTES) expanded = out;
      require(out == expanded && bytes(dedup) == bytes(single), at + "an MXFP4 expansion read another row");
    }
    if (routes == LATENT_ROUTES) {
      note(mixed), note(single);
      std::printf("ten routes a token, digest %016llx\n", static_cast<unsigned long long>(digest));
    }
  }
  std::puts("1 to 10 routes a token: the first of the model's, their mixture and their rows");
}

// The smallest store of unsloth's UD-IQ2_XXS pack, by its headers: a layer of
// each of three slot sizes, and of the predictor's MXFP4 where it drafts.
void storeSizes() {
  namespace gguf = splash::test::gguf;
  using splash::model::LatentExpertStore;
  using splash::model::NemoChonk;
  std::vector<std::array<uint32_t, 2>> formats;
  std::vector<gguf::Tensor> tensors;
  auto add = [&](std::vector<gguf::Tensor> &to, uint32_t block, Fmt up, Fmt down) {
    const std::string p = "blk." + std::to_string(block) + ".ffn_";
    to.push_back({p + "up_exps.weight", {LATENT_WIDTH, LATENT_HIDDEN, LATENT_EXPERTS}, kQuantFormats[up].ggml_type, {}});
    to.push_back({p + "down_exps.weight", {LATENT_HIDDEN, LATENT_WIDTH, LATENT_EXPERTS}, kQuantFormats[down].ggml_type, {}});
    formats.push_back({uint32_t(up), uint32_t(down)});
  };
  for (const uint32_t b : {4, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37}) add(tensors, b, IQ2XXS, IQ1S);
  for (const uint32_t b : {3, 7}) add(tensors, b, IQ2XS, IQ1S);
  for (const uint32_t b : {8, 9, 10, 12, 13}) add(tensors, b, IQ2XS, IQ2XXS);
  add(tensors, 14, IQ2XXS, IQ2XS);
  for (const uint32_t b : {15, 17, 18, 19, 20, 22, 23, 24}) add(tensors, b, IQ2XXS, IQ2S);
  add(tensors, 5, IQ2XS, IQ2S);
  uint64_t native = 0;
  for (const auto &[up, down] : formats)
    native += LATENT_EXPERTS * (splash::model::latentExpertMatrixBytes(up) + splash::model::latentExpertMatrixBytes(down));
  require(formats.size() == 28 && native == 23303553024, "the layers are not the pack's");
  const TemporaryDirectory root("nano-store");
  std::filesystem::create_directory(root.path() / "target");
  std::filesystem::create_directory(root.path() / "predictor");
  const std::vector<gguf::Key> keys{gguf::stringKey("general.architecture", "nemochonk")};
  writeFile(root.path() / "target/nano.gguf", gguf::file(keys, tensors));
  auto minimum = [&](bool externalDraft) {
    return NemoChonk::minimumExpertMemoryBytes(root.path() / "target", externalDraft);
  };
  constexpr uint64_t kTable = LATENT_EXPERTS * 4u, kPools = 1916928 + 1720320 + 1523712, kPredictor = 3342336;
  const auto alone = LatentExpertStore::rangeOf(formats);
  require(alone.minimum == 28 * kTable + LATENT_EXPERTS * kPools && minimum(false) == alone.minimum,
          "wrong smallest store without a predictor");
  require(alone.whole == 28 * kTable + native, "a store of every expert is larger than the experts");
  std::vector<gguf::Tensor> predictor;
  add(predictor, 40, MXFP4, MXFP4);
  writeFile(root.path() / "predictor/mtp.gguf", gguf::file(keys, predictor));
  const auto drafting = LatentExpertStore::rangeOf(formats);
  require(drafting.minimum == 29 * kTable + LATENT_EXPERTS * (kPools + kPredictor) && minimum(false) == drafting.minimum,
          "wrong smallest store with the predictor");
  require(NemoChonk::expertsNeedStore() && NemoChonk::totalExpertMemoryBytes() == drafting.whole &&
              !NemoChonk::readsExperts(drafting.whole) && NemoChonk::readsExperts(drafting.whole - 1),
          "a store of every expert leaves the predictor's out");
  require(minimum(true) == alone.minimum && NemoChonk::totalExpertMemoryBytes() == alone.whole,
          "an external draft leaves the predictor's experts out");
  const std::vector<std::array<uint32_t, 2>> plain(29, {MXFP4, MXFP4});
  require(LatentExpertStore::rangeOf(plain).minimum == LatentExpertStore::minimumBytes(29) &&
              LatentExpertStore::rangeOf(plain).whole == LatentExpertStore::totalBytes(29),
          "an MXFP4 pack's store changed size");
  const auto mib = [](uint64_t bytes) { return double(bytes) / (1 << 20); };
  std::printf("UD-IQ2_XXS store, MiB: %.1f to %.1f alone, %.1f to %.1f with its predictor\n", mib(alone.minimum),
              mib(alone.whole), mib(drafting.minimum), mib(drafting.whole));
}

// --row-bits 4: blocks narrowed from Q5_K read back close to what they held.
void narrowedRows() {
  using splash::model::NemoChonk;
  constexpr uint32_t blocks = 64, q4k = 12, q5k = 13;
  std::vector<uint8_t> wide(blocks * 176u), narrow(blocks * 144u);
  uint32_t state = 1;
  auto next = [&] { return state = state * 1664525u + 1013904223u; };
  for (auto &byte : wide) byte = uint8_t(next() >> 24);
  for (uint32_t b = 0; b < blocks; ++b) {
    const __fp16 d = __fp16(0.001f * float(1 + b % 7)), dmin = __fp16(0.01f * float(1 + b % 5));
    std::memcpy(wide.data() + b * 176u, &d, 2);
    std::memcpy(wide.data() + b * 176u + 2, &dmin, 2);
  }
  NemoChonk::narrowQ5Blocks(wide, narrow);
  double error = 0, norm = 0;
  float from[256], to[256];
  for (uint32_t b = 0; b < blocks; ++b) {
    NemoChonk::dequantBlock(q5k, wide.data() + b * 176u, from);
    NemoChonk::dequantBlock(q4k, narrow.data() + b * 144u, to);
    for (uint32_t i = 0; i < 256; ++i) {
      error += double(from[i] - to[i]) * double(from[i] - to[i]);
      norm += double(from[i]) * double(from[i]);
    }
  }
  std::printf("Q5_K rows narrowed to Q4_K, relative error %.4f\n", std::sqrt(error / norm));
  require(error < 0.12 * 0.12 * norm, "narrowed rows read back far from what they held");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: nano-formats METALLIB");
    storeSizes();
    narrowedRows();
    MetalBackend backend(argv[1]);
    servedRoutes(backend);
    routerLogits(backend);
    for (uint32_t f = 0; f < GGUF_FMT_COUNT; ++f)
      if (splash::model::latentGridFormat(f) && testedFormat(f))
        @autoreleasepool {
          gridFormat(backend, Fmt(f));
        }
    for (const Fmt f : {Q4K, Q5K, Q6K, IQ4XS, IQ2XXS})
      if (testedFormat(f)) trunkDecoding(f);
    for (const Fmt f : {Q4K, Q5K})
      if (testedFormat(f)) {
        trunkProjections(backend, f);
        draftHead(backend, f);
        keptHead(backend, f);
        draftList(backend, f);
      }
    std::puts("nano formats passed");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
