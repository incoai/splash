// NemoChonk Nano's GGUF formats against the CPU reference
// (GgufFormatReference.hpp, whose values the goldens tie to GGML's):
//   nano-formats METALLIB
// For each grid format its routed experts are streamed in: the native blocks
// split into slot planes, and every expand and contract kernel over those
// slots against a CPU product. A flipped bit of a plane must show in each.
#include "GgufFormatReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "Bfloat16.hpp"
#include "metal/abi/LatentExperts.h"
#include "model/LatentExpertStore.hpp"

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

// Routes of each expert: every row tile of the batch kernels (8, 16, 32, 48
// and 64 rows) and every one of the dedup kernels (1 to 4 rows).
constexpr uint32_t kRoutesOf[] = {2, 8, 11, 17, 33, 49};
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
  require(q.meta_groups == 8 && bytes == groups * (q.plane0_bytes + q.plane1_bytes) + blocks * q.meta_bytes,
          what + ": the planes are not the native bytes");
  // The matrix lies past the start of its slot, as a layer's second does.
  m.at.plane0 = 256;
  m.at.plane1 = static_cast<uint32_t>(m.at.plane0 + groups * q.plane0_bytes);
  m.at.meta = static_cast<uint32_t>(m.at.plane1 + groups * q.plane1_bytes);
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
      same &= !std::memcmp(slot + m.at.plane0 + g * q.plane0_bytes, p0, q.plane0_bytes) &&
              !std::memcmp(slot + m.at.plane1 + g * q.plane1_bytes, p1, q.plane1_bytes);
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
std::vector<uint16_t> run(MetalBackend &backend, const Matrix &m, const Routing &r, const Inputs &x, int way) {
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
      } planes[] = {{"plane0", m.at.plane0, groups * q.plane0_bytes},
                    {"plane1", m.at.plane1, groups * q.plane1_bytes},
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
    }
    std::printf("\n");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: nano-formats METALLIB");
    MetalBackend backend(argv[1]);
    for (uint32_t f = 0; f < GGUF_FMT_COUNT; ++f)
      if (splash::model::latentGridFormat(f) && testedFormat(f))
        @autoreleasepool {
          gridFormat(backend, Fmt(f));
        }
    std::puts("nano formats passed");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
