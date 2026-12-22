// GGUF projections through ops::Linear (runtime/ops/LinearGguf.cpp) in every format a tile takes (the register tile
// all but F16, quant_register_format), against fp64 references over GGML's dequantized weights
// (GgufFormatReference.hpp). Each check forces its tile with Linear::plan(workload, config), so every GPU runs both
// decode tiles:
// - decode: the Apple9 register tile and the staged tile at one to four lanes (three on the staged 32-row tile over
//   NaN padding rows), every K split, each epilogue, dense inputs and sparse ones past half's range; a lane's rows
//   equal a one-lane projection of them bitwise, as does one lane on the staged 16-row tile over a NaN padding lane
//   (LinearConfig::sixteenRows); the plain epilogue into fp32 (the logits) holds the values its bf16 output rounds,
//   bit for bit, each within fp64 before rounding;
// - fused: three segments of different formats in one projection equal the projections of each segment alone, on the
//   register tile at K 4096, so that formats of 256-input units split sixteen ways too, and one lane of them on the
//   16-row tile the 8-row tile's;
// - both on the staged tile's spread walk too (LinearConfig::spread) where the family walks it, over partitions from
//   72 steps down to 9, an odd count, whose tiles' walks wrap past the partition's end;
// - side by side: two tensors of one format as one projection (Projection::sideBySide) on the production plans of a
//   decode step's rows on Apple9's, Apple10's and Apple11's rows, each its tensors' own configuration and each
//   tensor's columns bit for bit its own projection's;
// - four segments: a projection of more segments than a fused dispatch runs, of three and four formats, on the
//   production plans of 1 to 512 rows and the staged tile, within fp64 and bit for bit the runs of its first three and
//   its last, and a gate beside an up of three or four segments refused;
// - gate/up: each format's gate with the next format the tile takes as up, and PQ2_0's, where the family plans it, in
//   one pass (LinearConfig::oneGateUpPass) bitwise the two passes at the same K split, one lane on the 16-row tile too;
// - prefill: the prefill tile with each epilogue within its bound and nothing past its storage rows, and
//   chunks of 8 to 168 rows on the staged tile, unsplit, equal to it bitwise; fused segments at their column offsets;
// - int8 decode: rotated PQ2_0 projections on the int8 decode tiles (LinearConfig::decodeInt8) within the fp32
//   rounding of the exact products of their int8 codes, at every lane count, split, walk and pass mode, the
//   production plans in int8 activations up to a decode step's most rows, and a non-finite input's row alone not
//   finite;
// - int8 activations: the quantizer's codes at their bytes and its scales bit for bit by the int8-activation rule;
// - int8 prefill (af4g64, af5g64 and Q8_0, where the family runs it): the products of the inputs rounded per row and
//   64-input group, also with an outlier input per row, within a bound of the bf16 tile's error, a chunk's last rows at
//   their own height, a view of leading inputs and fused segments of one format in one dispatch bitwise, a
//   non-finite input's row alone not finite, and a gate/up plan on the tile, which has no gate pass, refused where it
//   is planned (LinearPlan::requireConfiguration);
// - row views: the fp32 decode of a view of a tensor's leading and last rows (the draft's vocabulary head over its
//   subset), a dispatch per range, bitwise those columns of the whole tensor's, every format on both decode tiles
//   and rotated PQ2_0 in bf16 and int8 activations;
// - split visibility: two projections that share the split scratch, at every pair of K splits either tile's policy
//   picks for 8-80 cores (the register tile's for Flash-Next's hyper-connection pair too), independent of poisoned
//   partials;
// - narrow inputs: Q8_0, MXFP4, Q4_0 and zp4g32 at K 320 and 640, whole 64-input spans but no multiple of 256 (the
//   hyper-connection projections of Qwen3.8-Flash-Next take 320 inputs in Q8_0), decoded on both tiles and walks at
//   every K split each tile takes there, and prefilled; and Q8_0 decoded at K 192, three of the register tile's
//   64-input coefficient units, which two partitions split into one and two;
// - groups of 128: the MLX affine and zero-point groups of 128 and PQ2_0 at K 384, 640 and 896, an odd number of
//   128-input blocks (Qwen3.8-Flash-Next's MLX shared-expert down projection takes 640 in af8g128), and at 128, on
//   the staged tile, its spread walk, the column tile and the prefill tile, and Apple9's policy never registering
//   them.
// Every run leaves the padding columns past its segments, the guard bands past its buffers and its counters as they
// were. The token gather (ops::Embedding) of every format's rows as stored is checked here too.
#include "GgufFormatReference.hpp"
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "model/SparseRowStore.hpp"
#include "ops/Embedding.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/Linear.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <span>
#include <string>
#include <tuple>
#include <vector>

using namespace splash;
using namespace splash::ops;
using namespace gguf_reference;
using splash::metal::BytesBinding;
using splash::metal::CommandGraph;
using splash::metal::ComputeDispatch;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::bf16ToFloat;
using splash::test::floatToBf16;

namespace {

constexpr uint32_t kLaneRows = 8, kMaximumLanes = 4, kMaximumRows = kLaneRows * kMaximumLanes;
// The staged tile's lanes of 8 rows, to the decode tiles' 64 rows; the register tile, the one-pass pair and the int8
// tiles hold kMaximumLanes (kMaximumRegisterRows, kMaximumPairRows, kMaximumInt8Rows).
constexpr uint32_t kMaximumStagedLanes = kMaximumDecodeTileRows / kLaneRows;
static_assert(kMaximumRows == kMaximumRegisterRows && kMaximumRows == kMaximumPairRows &&
              kMaximumRows == kMaximumInt8Rows);
// Every K split a plan takes: the powers of two up to the largest.
constexpr uint32_t kSplits[] = {1, 2, 4, 8, 16};
static_assert(kSplits[std::size(kSplits) - 1] == LinearConfig::kMaximumSplits);
// Padding columns past a matrix's segments, which no kernel writes: four 64-column tiles.
constexpr uint32_t kPadding = 256;
// Sparse inputs: one entry per 256 inputs (the register tile's widest coefficient unit) of this magnitude, above
// half's largest finite value (65504), so a tile that converted its inputs to half would overflow.
constexpr float kSparseMagnitude = 1e5f;
constexpr uint16_t kNaN = 0x7FC0;         // bf16 quiet NaN: the input of padding rows
constexpr uint16_t kUnwritten = 0xFFFF;   // bf16 NaN no kernel writes: the output before a run
constexpr uint8_t kGuardByte = 0xA5;
constexpr uint64_t kGuardBytes = 256;
// Residuals of this magnitude exceed the projections' (tens), as a model's residual stream does, so an epilogue that
// mishandles them moves outputs by more than their bf16 rounding.
constexpr float kResidualMagnitude = 64;
// Split partials before a run: NaN, or a large finite value that stays finite in a sum and shows as a wrong value.
constexpr uint32_t kPoisonNaN = 0x7FC00000u, kPoisonFinite = 0x7E800000u;

std::mt19937 rng(42);
// The int8-glimmer section runs the int8 prefill cases again with Muse Glimmer 1.5's walks
// (Projection::enableGlimmerFormats) on every projection that has one.
bool glimmerWalks = false;
// The formats of Glimmer's K-quant walk (glimmerKQuantFormat): its Q4_K is of eight pairs a block, not uniform.
constexpr Fmt kKQuant[] = {Q4K, IQ3S, IQ3XXS, Q3K, Q2K, Q40, Q41, Q50, IQ2XXS};
// The int8-lossy section runs them again with Glimmer's lossy decode pass (enableGlimmerFormats with `lossy`) on its
// formats (glimmerLossyFormat) in place of the others.
bool lossyWalks = false;
constexpr Fmt kLossy[] = {Q6K, NVFP4, IQ2XS, IQ2S, IQ1M, Q5K, Q51, IQ4NL, IQ4XS, MXFP4, IQ1S};
int failures = 0;
int sectionFailures = 0;

// Names one failure; the first few of a section are printed.
void fail(const std::string &what) {
  constexpr int kShown = 8;
  if (sectionFailures++ < kShown) std::cout << "  FAIL " << what << '\n';
  ++failures;
}
void section(const std::string &what) {
  std::cout << what << (sectionFailures ? " FAIL (" + std::to_string(sectionFailures) + " failures)" : " ok") << '\n';
  sectionFailures = 0;
}

// Whether this device's family plans the matrix tile (MatmulLanes::Quads: Apple10's and Apple11's). A family whose
// plans never take it runs none of its cases: on an Apple9 GPU (M4) the kernel's outputs lie outside their fp64
// bounds (q4k, K 2048, one lane: -11.8125 where the bound is [12.0625, 12.5]), so it must have quads there only with
// these cases passing.
bool matrixRuns(const Linear &linear) { return linear.calibration().matmulLanes == MatmulLanes::Quads; }
// Whether this device's family walks the staged tile's K spread (ProjectionCalibration::spreadFromCores: Apple10's
// and Apple11's rows). A family whose plans never walk it runs none of the walk's decode, fused and one-pass cases:
// on an Apple9 GPU (10-core M4) under shader validation, zp4g32's 64-row residual tile summed one bf16 step off on
// the spread walk alone (K 320, 640 and 2304, seven lanes: -11.5 where the bound is [-11.4375, -11.4375]), its
// lockstep walk and every run without validation exact, so it must gain a spread law there only with these cases
// passing.
bool spreadRuns(const Linear &linear) { return linear.calibration().projection.spreadFromCores != kNever; }
// Whether this device's family runs a gate/up pair in one pass on the staged tile
// (ProjectionCalibration::onePassFromCores: Apple10's and Apple11's rows).
bool onePassRuns(const Linear &linear) { return linear.calibration().projection.onePassFromCores != kNever; }

// Whether a run under shader validation leaves the prefill tile of `format` and `epilogue` to one without it. On an
// Apple9 GPU (10-core M4, macOS 26.6.2) the validated gguf_prefill_af8g32_r sums 4 of every 32 columns of its groups
// of 32 rows wrong, by 0.03 on the mean and the same in every run, and the validator reports nothing; without
// validation the kernel lies within fp64 and kept its bits over 12,000 runs. test-engine-metal runs the format's
// prefill cases again without validation.
bool leftToPlainRun(const MetalBackend &backend, Fmt format, LinearEpilogue epilogue) {
  return splash::test::shaderValidation() && backend.capabilities().appleGpuFamily == 9 &&
         format == fmtNamed("af8g32") && epilogue == LinearEpilogue::Residual;
}

const char *tileName(LinearTile tile) {
  return tile == LinearTile::GgufRegister ? "register" : tile == LinearTile::GgufMatrix ? "matrix" : "staged";
}
const char *epilogueName(LinearEpilogue e) {
  switch (e) {
    case LinearEpilogue::None: return "plain";
    case LinearEpilogue::Residual: return "residual";
    case LinearEpilogue::GateUp: return "gate/up";
    case LinearEpilogue::UpWithGate: return "up-with-gate";
    case LinearEpilogue::HyperLow: return "hyper-low";
    case LinearEpilogue::HyperMix: return "hyper-mix";
  }
  return "?";
}

// ---------------------------------------------------------------- weights
// A GGUF tensor [N, K]: its native rows and the segment of its repacked planes.
struct Tensor {
  Fmt format;
  uint32_t N, K;
  std::vector<uint8_t> native;
  QuantizedSegment segment;
};

MetalBuffer upload(MetalBackend &backend, const std::vector<uint8_t> &bytes) {
  MetalBuffer buffer = test::sharedBuffer(backend, bytes.size());
  std::memcpy(buffer.contents(), bytes.data(), bytes.size());
  return buffer;
}

Tensor tensor(MetalBackend &backend, Fmt f, uint32_t N, uint32_t K, bool uniform = false) {
  Tensor t{f, N, K, makeNative(f, N, K, rng), {}};
  if (uniform && f == Q4K) uniformQ4K(t.native);
  const Packed planes = repack(f, t.native, N, K, nullptr);
  t.segment = QuantizedSegment::planes(f, N, K, upload(backend, planes.w0),
                                       kQuantFormats[f].plane1_bytes ? upload(backend, planes.w1) : MetalBuffer{},
                                       upload(backend, planes.meta));
  return t;
}

// A projection of `columns` destination columns whose leading columns are the parts' segments in order.
Projection projection(const std::vector<const Tensor *> &parts, uint32_t columns) {
  BlockWeights blocks;
  uint32_t offset = 0;
  for (const Tensor *t : parts) {
    blocks.segments.push_back(t->segment);
    blocks.segments.back().columnOffset = offset;
    offset += t->N;
  }
  return Projection(columns, parts.front()->K, std::move(blocks));
}
uint32_t segmentColumns(const std::vector<const Tensor *> &parts) {
  uint32_t columns = 0;
  for (const Tensor *t : parts) columns += t->N;
  return columns;
}

// ---------------------------------------------------------------- fp64 reference
// bf16 activations of `rows` rows: dense in [-1, 1], or sparse: +-kSparseMagnitude once per 256 inputs.
enum class Inputs { Dense, Sparse };
std::vector<float> activations(Inputs kind, uint32_t rows, uint32_t width) {
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  std::vector<float> x(uint64_t{rows} * width, 0.f);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t k = 0; k < width; ++k) {
      float &v = x[uint64_t{r} * width + k];
      if (kind == Inputs::Dense) v = unit(rng);
      else if (k % 256 == (r * 31 + k / 256 * 97) % 256) v = (r + k / 256) % 2 ? -kSparseMagnitude : kSparseMagnitude;
      v = bf16ToFloat(floatToBf16(v));
    }
  return x;
}
std::vector<float> residuals(uint32_t rows, uint32_t width) {
  std::vector<float> r = activations(Inputs::Dense, rows, width);
  for (float &v : r) v = bf16ToFloat(floatToBf16(v * kResidualMagnitude));
  return r;
}

// Muse Glimmer's lossy rule (kernels/common/glimmer_lossy.h) on a weight row `w` of K values, in place: each 64-input
// group as int8 codes rint(w * (127 / amax)), half to even, times its scale amax / 127, both divisions in fp32; a group
// of zeros codes as zeros at scale 0. Its codes and scales also into `codes` and `scales` where given.
void lossyRule(float *w, uint32_t K, int8_t *codes = nullptr, float *scales = nullptr) {
  for (uint32_t g = 0; g < K / 64; ++g) {
    float amax = 0;
    for (uint32_t j = 0; j < 64; ++j) amax = std::max(amax, std::fabs(w[64 * g + j]));
    const float scale = amax / 127.0f, inverse = amax > 0 ? 127.0f / amax : 0.0f;
    if (scales) scales[g] = scale;
    for (uint32_t j = 0; j < 64; ++j) {
      const float code = std::clamp(std::nearbyint(w[64 * g + j] * inverse), -127.0f, 127.0f);
      if (codes) codes[64 * g + j] = int8_t(code);
      w[64 * g + j] = code * scale;
    }
  }
}

// dots[r * columns + c]: the fp64 products of input row r with the weight row of destination column c (the
// parts' columns in order; the padding columns hold none), of the weights after Glimmer's lossy rule where `lossy`
// and their format takes it (glimmerLossyFormat).
std::vector<Dot> products(const std::vector<const Tensor *> &parts, uint32_t columns, const std::vector<float> &x,
                          uint32_t rows, bool lossy = false) {
  std::vector<Dot> dots(uint64_t{rows} * columns);
  Dot *out = dots.data();
  const float *input = x.data();
  uint32_t offset = 0;
  for (const Tensor *t : parts) {
    const Fmt f = t->format;
    const uint32_t K = t->K, at = offset;
    const uint8_t *native = t->native.data();
    const bool rounded = lossy && glimmerLossyFormat(f);
    dispatch_apply(t->N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
      std::vector<float> w(K);
      rowValues(f, native + n * rowBytes(f, K), K, w.data());
      if (rounded) lossyRule(w.data(), K);
      for (uint32_t r = 0; r < rows; ++r)
        out[uint64_t{r} * columns + at + n] = dot(input + uint64_t{r} * K, w.data(), K);
    });
    offset += t->N;
  }
  return dots;
}

// The values a bf16 output may take: [bf16(lo), bf16(hi)] of the fp32 value's interval.
struct Interval {
  double lo, hi;
};
float bf16(double v) { return bf16ToFloat(floatToBf16(float(v))); }
// Nine significant digits, which tell apart the values near zero that %f prints alike.
std::string digits(double v) {
  char text[32];
  std::snprintf(text, sizeof text, "%.9g", v);
  return text;
}
bool inside(uint16_t got, Interval i) {
  const float value = bf16ToFloat(got);
  return std::isfinite(value) && value >= bf16(i.lo) && value <= bf16(i.hi);
}
Interval projected(const Dot &d, bool staged) {
  const double e = projectionBound(d, staged);
  return {d.value - e, d.value + e};
}
// The interval of output i (row * columns + column) before rounding.
using Want = std::function<Interval(uint64_t)>;
// The products' intervals on the staged or the register tile.
Want within(const std::vector<Dot> &dots, bool staged) {
  return [&dots, staged](uint64_t i) { return projected(dots[i], staged); };
}
// fl(p + r): rounding is monotonic, so the sum's interval is the rounded sums of the ends.
Interval withResidual(Interval p, float residual) {
  return {float(float(p.lo) + residual), float(float(p.hi) + residual)};
}
// The relative error of the kernels' silu_gate(g) = g / (1 + fast::exp2(-log2(e) g)): fast::exp2(t) is within
// 3 + floor(2|t|) ulp (Metal Shading Language, fast-math accuracy); t = fl(fl(log2 e) g) is within 2u relative,
// which moves exp2 by 2 ln2 |t| u; 1 + e rounds once and the fast-math division is within 2.5 ulp. An ulp is at
// most 2u (u = 2^-24), and e / (1 + e) < 1 carries exp2's relative error to silu at most once.
double siluError(double gate) {
  const double t = std::fabs(gate) * 1.4426950408889634;
  return (2 * (3 + std::floor(2 * t)) + 2 * std::log(2.0) * t + 1 + 2 * 2.5) * 0x1p-24;
}
double silu(double g) { return g / (1 + std::exp(-g)); }
// fl(bf16(up) * silu_gate(gate)): the corners of bf16(up)'s interval times silu's. The fast-math division is only
// bounded for divisors up to 2^126, which 1 + exp2(t) exceeds from t = 126, and the kernels' fp32 flushes values below
// its normal range to zero: there either factor, and a product below that range, may be zero.
Interval withGate(Interval up, float gate) {
  constexpr double kSmallestNormal = 0x1p-126, kLargestDivisorExponent = 126;
  const double s = silu(gate), e = siluError(gate) * std::fabs(s);
  const bool silentGate = -gate * 1.4426950408889634 >= kLargestDivisorExponent || std::fabs(s) + e < kSmallestNormal;
  double lo = INFINITY, hi = -INFINITY;
  for (const double u : {double(bf16(up.lo)), double(bf16(up.hi))})
    for (const double g : {s - e, s + e, silentGate ? 0.0 : s}) {
      lo = std::min(lo, u * g);
      hi = std::max(hi, u * g);
    }
  if (std::min(std::fabs(lo), std::fabs(hi)) < kSmallestNormal) return {std::min(lo, 0.0), std::max(hi, 0.0)};
  return {lo, hi};
}
// fl(silu_gate(bf16(p) / streams)), a hyper-connection mix's low step (LinearEpilogue::HyperLow): the division by
// four is exact and rounding monotonic, so its argument lies between the ends' over four, where silu takes its
// extremes at the ends and at its minimum, each within silu's error; zero too where the fast-math division is
// unbounded or the value lies below fp32's normal range, as for withGate's gate.
Interval withLow(Interval p) {
  constexpr double kSmallestNormal = 0x1p-126, kLargestDivisorExponent = 126, kSiluMinimum = -1.2784645427610738;
  const double a = bf16(p.lo) / HYPER_CONNECTION_MAXIMUM_STREAMS, b = bf16(p.hi) / HYPER_CONNECTION_MAXIMUM_STREAMS;
  double lo = INFINITY, hi = -INFINITY;
  const auto take = [&](double x) {
    const double s = silu(x), e = siluError(x) * std::fabs(s);
    const bool zero = -x * 1.4426950408889634 >= kLargestDivisorExponent || std::fabs(s) + e < kSmallestNormal;
    lo = std::min({lo, s - e, zero ? 0.0 : s - e});
    hi = std::max({hi, s + e, zero ? 0.0 : s + e});
  };
  take(a);
  take(b);
  if (a < kSiluMinimum && kSiluMinimum < b) take(kSiluMinimum);
  return {lo, hi};
}

// ---------------------------------------------------------------- running a plan
// A buffer of `bytes` followed by a guard band that no dispatch may write.
struct Guarded {
  MetalBuffer backing, view;
  uint64_t bytes = 0;
  Guarded(MetalBackend &backend, uint64_t size, uint8_t fill) : bytes(size) {
    if (!size) return;
    backing = test::sharedBuffer(backend, size + kGuardBytes);
    std::memset(backing.contents(), fill, size);
    std::memset(static_cast<uint8_t *>(backing.contents()) + size, kGuardByte, kGuardBytes);
    view = backend.view(backing, 0, size);
  }
  [[nodiscard]] bool intact() const {
    const auto *guard = static_cast<const uint8_t *>(backing.contents()) + bytes;
    return !bytes || std::all_of(guard, guard + kGuardBytes, [](uint8_t b) { return b == kGuardByte; });
  }
  [[nodiscard]] std::vector<uint16_t> halves() const {
    const auto *v = static_cast<const uint16_t *>(view.contents());
    return bytes ? std::vector<uint16_t>(v, v + bytes / 2) : std::vector<uint16_t>{};
  }
};
Guarded bfloats(MetalBackend &backend, const std::vector<uint16_t> &values) {
  Guarded g(backend, values.size() * 2, 0);
  if (g.bytes) std::memcpy(g.view.contents(), values.data(), g.bytes);
  return g;
}

// The bf16 rows [0, storage) of an input: its rows below `active`, NaN past them.
std::vector<uint16_t> storageRows(const std::vector<float> &x, uint32_t width, uint32_t active, uint32_t storage) {
  std::vector<uint16_t> rows(uint64_t{storage} * width, kNaN);
  for (uint64_t i = 0; i < uint64_t{active} * width; ++i) rows[i] = floatToBf16(x[i]);
  return rows;
}

// A plan's split scratch, as LinearPlan::scratchSize sizes it (the largest of several plans that share it), and a
// rotated projection's rotated rows, which start NaN (bytes 0xFF: NaN bf16 values, int8 codes -1 and NaN scales),
// as the padding rows of a plan's storage that no rotation writes are read.
struct Scratch {
  Guarded table, sums, partials, counters, rotated;
  Scratch(MetalBackend &backend, LinearScratchSize size)
      : table(backend, size.input, 0), sums(backend, size.sums, 0), partials(backend, size.partials, 0),
        counters(backend, size.counters, 0), rotated(backend, size.rotated, 0xFF) {}
  [[nodiscard]] LinearScratch bindings() const {
    return {table.view, sums.view, partials.view, counters.view, rotated.view};
  }
  void poison(uint32_t bits) const {
    if (partials.bytes) std::fill_n(static_cast<uint32_t *>(partials.view.contents()), partials.bytes / 4, bits);
  }
  [[nodiscard]] bool intact() const {
    const auto *count = static_cast<const uint32_t *>(counters.view.contents());
    return table.intact() && sums.intact() && partials.intact() && counters.intact() && rotated.intact() &&
           std::all_of(count, count + counters.bytes / 4, [](uint32_t c) { return c == 0; });
  }
};
// The scratch of `plan` over `p`: the plan's, and a rotated projection's rotated rows of at least the decode
// tiles' rows and the plan's (Linear::scratchSize).
LinearScratchSize scratchSize(const Linear &linear, const LinearPlan &plan, const Projection &p) {
  LinearScratchSize size = plan.scratchSize();
  if (p.rotation)
    size.rotated = linear.scratchSize(p.shape(), std::max(kMaximumDecodeTileRows, plan.storageRows())).rotated;
  return size;
}
// One projection's buffers for a plan: its input and auxiliary rows (the residual, or the gate an up-with-gate
// prefill reads), and an output and gate scratch that start unwritten.
struct Operands {
  Guarded input, aux, output, gate;
  Operands(MetalBackend &backend, const LinearPlan &plan, const std::vector<uint16_t> &x,
           const std::vector<uint16_t> &auxiliary)
      : input(bfloats(backend, x)), aux(bfloats(backend, auxiliary)),
        output(backend, uint64_t{plan.storageRows()} * plan.workload().matrix.outputSize * 2, 0xFF),
        gate(backend, plan.gateScratchBytes(), 0xFF) {
    if (plan.workload().epilogue == LinearEpilogue::UpWithGate) gate = bfloats(backend, auxiliary);
  }
  [[nodiscard]] LinearBuffers bindings(const LinearPlan &plan, const Scratch &scratch) const {
    const bool residual = plan.workload().epilogue == LinearEpilogue::Residual;
    return {.input = input.view, .output = output.view, .residual = residual ? aux.view : MetalBuffer{},
            .gateScratch = gate.view, .scratch = scratch.bindings()};
  }
};

// What a GEMM dispatch of the int8 prefill tile runs: its pipeline, the columns of its segments and their format, its
// walk, the row tiles its threadgroups stack and their threads.
struct Int8Gemm {
  std::string pipeline;
  uint32_t columns, formatId, walk, stack;
  uint64_t threads;
};
// The output rows [0, storage) of a run, for gate/up the gate its up pass read, the pipelines it dispatched and its
// int8 prefill GEMMs.
struct Outcome {
  std::vector<uint16_t> output, gate;
  std::vector<std::string> pipelines;
  std::vector<Int8Gemm> int8Gemms;
};
std::vector<Int8Gemm> int8Gemms(const CommandGraph &graph) {
  std::vector<Int8Gemm> gemms;
  for (const ComputeDispatch &d : graph.dispatches())
    if (d.pipelineName.starts_with("gguf_prefill_int8_") && !d.pipelineName.starts_with("gguf_prefill_int8_quantize") &&
        !d.pipelineName.starts_with("gguf_prefill_int8_lossy_decode_")) {
      const auto *params = static_cast<const GgufPrefillInt8Params *>(d.bytes.front().data);
      const auto named = [&](uint32_t format) {
        return d.pipelineName.starts_with("gguf_prefill_int8_" + std::string(kQuantFormats[format].name) + "_");
      };
      // Compacted uniform Q4_K (q4ku) is Q4_K's; Glimmer's lossy tile stacks as af8g64 (int8PrefillStack).
      const bool compact = d.pipelineName.starts_with("gguf_prefill_int8_q4ku_"),
                 lossy = d.pipelineName.starts_with("gguf_prefill_int8_lossy_glimmer_");
      uint32_t format = compact ? GGUF_FMT_Q4K : lossy ? GGUF_FMT_AF8G64 : 0;
      while (!compact && !lossy && format < GGUF_FMT_COUNT && !named(format)) ++format;
      if (format == GGUF_FMT_COUNT) fail(d.pipelineName + ": no format of the int8 prefill tile");
      const auto &cols = params->segments.cols;
      gemms.push_back({d.pipelineName, cols[0] + cols[1] + cols[2], format, params->walk, params->stack,
                       d.threadsPerThreadgroup.x});
    }
  return gemms;
}

// Runs one projection with `plan` over `x` (and `aux`), its split partials first set to `poison`; checks that a spread
// plan's tiles bind the spread walk, and what every run must leave as it was: guards, counters and the padding columns
// past `covered`.
Outcome run(MetalBackend &backend, const Linear &linear, const LinearPlan &plan, const Projection &p,
            const Projection *gate, const std::vector<uint16_t> &x, const std::vector<uint16_t> &aux, uint32_t poison,
            uint32_t covered, const std::string &label) {
  const Scratch scratch(backend, scratchSize(linear, plan, p));
  const Operands o(backend, plan, x, aux);
  scratch.poison(poison);
  CommandGraph graph;
  static_cast<void>(linear.add(graph, o.bindings(plan, scratch), p, plan, gate));
  // A spread plan's dispatches past a rotated projection's rotation are staged decode tiles, each binding its
  // parameters with spread set.
  if (plan.configuration().spread)
    for (const ComputeDispatch &dispatch : graph.dispatches()) {
      if (dispatch.pipelineName.starts_with("gguf_rotate")) continue;
      const BytesBinding &params = dispatch.bytes.front();
      uint32_t spread = 0;
      if (params.sizeBytes == sizeof(GgufDecodeParams))
        spread = static_cast<const GgufDecodeParams *>(params.data)->spread;
      else if (params.sizeBytes == sizeof(GgufDecodeFusedParams))
        spread = static_cast<const GgufDecodeFusedParams *>(params.data)->spread;
      if (spread != 1) fail(label + ": " + dispatch.pipelineName + " walks K in lockstep");
    }
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  if (!scratch.intact() || !o.input.intact() || !o.aux.intact() || !o.output.intact() || !o.gate.intact())
    fail(label + ": a counter is not reset or a write past a buffer");
  Outcome out{o.output.halves(),
              plan.workload().epilogue == LinearEpilogue::GateUp ? o.gate.halves() : std::vector<uint16_t>{}, {},
              int8Gemms(graph)};
  for (const ComputeDispatch &dispatch : graph.dispatches()) out.pipelines.push_back(dispatch.pipelineName);
  const uint32_t columns = plan.workload().matrix.outputSize;
  for (const std::vector<uint16_t> *rows : {&out.output, &out.gate})
    for (uint64_t i = 0; i < rows->size(); ++i)
      if (i % columns >= covered && (*rows)[i] != kUnwritten) {
        fail(label + ": writes padding column " + std::to_string(i % columns));
        break;
      }
  return out;
}

// Every output of rows [0, rows) and the covered columns within its interval: the projection's (`want`), plus the
// residual, or times silu of the gate the up pass read (a gate/up plan's gate scratch, itself a projection: `gate`).
void checkValues(const Outcome &out, const Want &want, const Want &gate, const std::vector<uint16_t> &aux,
                 const LinearWorkload &w, uint32_t rows, uint32_t covered, const std::string &label) {
  const uint32_t columns = w.matrix.outputSize;
  uint64_t outside = 0;
  std::string first;
  const auto check = [&](const char *what, uint64_t i, uint16_t got, Interval want) {
    if (inside(got, want) || outside++) return;
    first = std::string(what) + " of row " + std::to_string(i / columns) + " column " + std::to_string(i % columns) +
            " is " + digits(bf16ToFloat(got)) + ", not in [" + digits(bf16(want.lo)) + ", " + digits(bf16(want.hi)) +
            "]";
  };
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t c = 0; c < covered; ++c) {
      const uint64_t i = uint64_t{r} * columns + c;
      const Interval p = want(i);
      switch (w.epilogue) {
        case LinearEpilogue::None: check("the output", i, out.output[i], p); break;
        case LinearEpilogue::Residual:
          check("the output", i, out.output[i], withResidual(p, bf16ToFloat(aux[i])));
          break;
        case LinearEpilogue::UpWithGate: check("the output", i, out.output[i], withGate(p, bf16ToFloat(aux[i]))); break;
        case LinearEpilogue::HyperLow: check("the output", i, out.output[i], withLow(p)); break;
        case LinearEpilogue::HyperMix: break;
        case LinearEpilogue::GateUp:
          check("the gate", i, out.gate[i], gate(i));
          check("the output", i, out.output[i], withGate(p, bf16ToFloat(out.gate[i])));
          break;
      }
    }
  if (outside) fail(label + ": " + std::to_string(outside) + " values outside the fp64 bound; " + first);
}

// The fp32 destination of `plan` (the logits) over the input rows `x` of `bf16`, the run of its bf16 plan: every
// value of the active rows and covered columns rounds to that run's output bit for bit and lies within its interval
// before the rounding; the padding columns, guards and counters stay as they were. Returns the rows' bits.
std::vector<uint32_t> floatOutput(MetalBackend &backend, const Linear &linear, const LinearPlan &plan,
                                  const Projection &p, const std::vector<uint16_t> &x, const Outcome &bf16,
                                  const Want &want, uint32_t covered, const std::string &label) {
  const uint32_t columns = plan.workload().matrix.outputSize;
  const Scratch scratch(backend, scratchSize(linear, plan, p));
  const Guarded input = bfloats(backend, x);
  const Guarded output(backend, uint64_t{plan.storageRows()} * columns * sizeof(float), 0xFF);
  scratch.poison(kPoisonNaN);
  CommandGraph graph;
  static_cast<void>(linear.add(graph, {.input = input.view, .output = output.view, .scratch = scratch.bindings()},
                               p, plan));
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  if (!scratch.intact() || !input.intact() || !output.intact())
    fail(label + " fp32: a counter is not reset or a write past a buffer");
  const auto *values = static_cast<const uint32_t *>(output.view.contents());
  // The active rows: a column tile plan's live rows, which it alone writes.
  const LinearWorkload w = plan.workload();
  const uint64_t active = uint64_t{w.rows} * columns;
  uint64_t wrong = 0;
  for (uint64_t i = 0; i < uint64_t{w.rows} * columns; ++i) {
    const float value = std::bit_cast<float>(values[i]);
    if (i % columns >= covered || i >= active) {
      wrong += values[i] != 0xFFFFFFFFu;
      continue;
    }
    const Interval bound = want(i);
    wrong += floatToBf16(value) != bf16.output[i] || !(value >= bound.lo && value <= bound.hi);
  }
  if (wrong) fail(label + " fp32: " + std::to_string(wrong) + " values differ from the bf16 run or their interval");
  return {values, values + uint64_t{w.rows} * columns};
}

bool sameRows(const std::vector<uint16_t> &a, uint64_t aRow, const std::vector<uint16_t> &b, uint64_t bRow,
              uint32_t rows, uint32_t columns) {
  return std::equal(a.begin() + aRow * columns, a.begin() + (aRow + rows) * columns, b.begin() + bRow * columns);
}

// The configuration of `tile` on `linear`'s device, whose staged tile holds the device's rows (whole 8 on Apple9,
// ProjectionCalibration::fineStagedRows) and walks K spread or in lockstep.
LinearConfig config(const Linear &linear, LinearTile tile, uint32_t splits, bool spread = false) {
  return {.tile = tile, .splits = splits, .spread = spread,
          .fineRows = tile == LinearTile::GgufStaged && linear.calibration().projection.fineStagedRows};
}
// The formats whose weights `tile` takes, in id order: the register tile takes those of quant_register_format, the
// int8 prefill tile those it decodes (quant_prefill_int8_format). A run covers those testedFormat names, each with the
// partners it takes in the whole list, so that a run of some formats runs the combinations a run of all does.
std::vector<Fmt> tileFormats(LinearTile tile) {
  std::vector<Fmt> formats;
  for (int f = 0; f < FMT_COUNT; ++f)
    if ((tile != LinearTile::GgufRegister || quant_register_format(uint32_t(f))) &&
        (tile != LinearTile::GgufPrefillInt8 || quant_prefill_int8_format(uint32_t(f))))
      formats.push_back(Fmt(f));
  return formats;
}
// How many of `formats` a run covers (formatCount).
std::string coveredCount(const std::vector<Fmt> &formats) {
  return formatCount(size_t(std::ranges::count_if(formats, [](Fmt f) { return testedFormat(f); })), formats.size());
}
// Whether `tile` splits K inputs in `format` `splits` ways: the register tile into whole coefficient units
// (quant_register_unit), the staged tile into whole pairs of 32-input groups (stagedTakesSplits).
bool takesSplits(LinearTile tile, Fmt format, uint32_t K, uint32_t splits) {
  if (tile == LinearTile::GgufMatrix) return K / 32 >= splits * GGUF_COLUMN_SPLITS;
  return tile == LinearTile::GgufRegister ? K / quant_register_unit(format) >= splits : stagedTakesSplits(K, splits);
}
// The tile and its walk in labels.
std::string walkName(LinearTile tile, bool spread) { return std::string(tileName(tile)) + (spread ? " spread" : ""); }
// K of the decode and fused sections: 2048, or for the spread walk 2304, whose 72 steps make partitions of 72, 36 and 18
// steps: tiles start inside them, on odd steps too, and wrap past their ends, so the stages alternate per step walked,
// not by the step's parity.
uint32_t decodeInputs(bool spread) { return spread ? 2304 : 2048; }
LinearWorkload decode(LinearMatrix matrix, uint32_t lanes, LinearEpilogue epilogue) {
  return {matrix, lanes * kLaneRows, epilogue};
}

// ---------------------------------------------------------------- decode
// One tile and walk on single tensors [512, K] in each of `formats` (gate in the format three further on of those):
// at every lane count the tile holds (the register tile's four, the staged tile's eight), K split the tile takes and
// epilogue (the matrix tile's hyper-connection low step too), on dense and sparse inputs, every output within fp64 and
// each lane's rows equal to a one-lane projection of them, on the staged tile's 16-row tile too.
void decodeTile(MetalBackend &backend, const Linear &linear, LinearTile tile, bool spread, uint32_t K,
                const std::vector<Fmt> &formats) {
  if (spread && !spreadRuns(linear)) {
    section(walkName(tile, spread) + " decode at K " + std::to_string(K) +
            ": skipped, the family never walks the staged tile spread");
    return;
  }
  constexpr uint32_t N = 512, columns = N + kPadding;
  // The staged and matrix tiles round their weights to half; the staged tile holds the decode tiles' 64 rows, the
  // matrix tile here a step of eight lanes of 16 in row groups of 32 (matrixWalks runs it past them).
  const bool staged = tile == LinearTile::GgufStaged, matrix = tile == LinearTile::GgufMatrix,
             halfWeights = staged || matrix;
  const uint32_t mostLanes = matrix ? kMaximumStagedRows / kLaneRows : staged ? kMaximumStagedLanes : kMaximumLanes,
                 mostRows = mostLanes * kLaneRows;
  uint32_t mostSplits = 1;
  for (size_t i = 0; i < formats.size(); ++i) {
    if (!testedFormat(formats[i])) continue;
    const Tensor w = tensor(backend, formats[i], N, K), g = tensor(backend, formats[(i + 3) % formats.size()], N, K);
    const Projection up = projection({&w}, columns), gate = projection({&g}, columns);
    for (const Inputs inputs : {Inputs::Dense, Inputs::Sparse}) {
      const std::vector<float> x = activations(inputs, mostRows, K);
      const std::vector<float> residual = residuals(mostRows, columns);
      const std::vector<Dot> dots = products({&w}, columns, x, mostRows);
      const std::vector<Dot> gateDots = products({&g}, columns, x, mostRows);
      for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp,
                                            LinearEpilogue::HyperLow})
        for (const uint32_t splits : kSplits) {
          if (epilogue == LinearEpilogue::HyperLow && !matrix) break;
          if (!takesSplits(tile, w.format, K, splits) || !takesSplits(tile, g.format, K, splits)) continue;
          mostSplits = std::max(mostSplits, splits);
          const std::string what = std::string(fmtName(w.format)) +
                                   (inputs == Inputs::Sparse ? " sparse " : " dense ") + epilogueName(epilogue) +
                                   " S=" + std::to_string(splits);
          const Projection *gated = epilogue == LinearEpilogue::GateUp ? &gate : nullptr;
          std::vector<Outcome> lanesAlone;
          for (uint32_t lane = 0; lane < mostLanes; ++lane) {
            const std::vector<float> rows(x.begin() + uint64_t{lane} * kLaneRows * K,
                                          x.begin() + uint64_t{lane + 1} * kLaneRows * K);
            const std::vector<float> aux(residual.begin() + uint64_t{lane} * kLaneRows * columns,
                                         residual.begin() + uint64_t{lane + 1} * kLaneRows * columns);
            const LinearWorkload one = decode({columns, K}, 1, epilogue);
            const LinearPlan plan = Linear::plan(one, config(linear, tile, splits, spread), FloatOutput::BFloat16);
            // A lane's storage rows: its 8, or the matrix tile's 16-row fragment over NaN padding rows.
            const uint32_t storage = plan.storageRows();
            lanesAlone.push_back(run(backend, linear, plan, up, gated, storageRows(rows, K, kLaneRows, storage),
                                     storageRows(aux, columns, kLaneRows, storage), kPoisonNaN, N,
                                     what + " lane " + std::to_string(lane) + " alone"));
          }
          // The first lane on the 16-row tile, over a padding lane of NaN rows: the 8-row tile's bits, and the fp32
          // plain outputs rounding to them.
          if (staged) {
            const LinearWorkload one = decode({columns, K}, 1, epilogue);
            LinearConfig sixteen = config(linear, tile, splits, spread);
            sixteen.sixteenRows = true;
            const std::string label = what + " lane 0 on the 16-row tile";
            const std::vector<uint16_t> rows = storageRows(x, K, kLaneRows, 2 * kLaneRows);
            const Outcome out = run(backend, linear, Linear::plan(one, sixteen, FloatOutput::BFloat16), up, gated, rows,
                                    storageRows(residual, columns, kLaneRows, 2 * kLaneRows), kPoisonFinite, N, label);
            if (!sameRows(out.output, 0, lanesAlone[0].output, 0, kLaneRows, columns))
              fail(label + ": differs from the 8-row tile");
            if (epilogue == LinearEpilogue::None)
              floatOutput(backend, linear, Linear::plan(one, sixteen, FloatOutput::Float32), up, rows, out,
                          within(dots, halfWeights), N, label);
          }
          for (uint32_t lanes = 1; lanes <= mostLanes; ++lanes) {
            // A gate/up plan holds one decode tile's rows (past them a pair runs a gate pass and an up-with-gate
            // pass, Linear::addSwiGlu).
            if (epilogue == LinearEpilogue::GateUp && lanes * kLaneRows > kMaximumDecodeTileRows) break;
            const LinearWorkload wl = decode({columns, K}, lanes, epilogue);
            const LinearPlan plan = Linear::plan(wl, config(linear, tile, splits, spread), FloatOutput::BFloat16);
            const uint32_t storage = plan.storageRows(), rows = wl.rows;
            const std::string label = what + " L=" + std::to_string(lanes);
            const std::vector<uint16_t> aux = storageRows(residual, columns, rows, storage);
            const Outcome out = run(backend, linear, plan, up, gated, storageRows(x, K, rows, storage), aux,
                                    kPoisonFinite, N, label);
            checkValues(out, within(dots, halfWeights), within(gateDots, halfWeights), aux, wl, rows, N, label);
            if (epilogue == LinearEpilogue::None)
              floatOutput(backend, linear, Linear::plan(wl, config(linear, tile, splits, spread), FloatOutput::Float32), up,
                          storageRows(x, K, rows, storage), out, within(dots, halfWeights), N, label);
            for (uint32_t lane = 0; lane < lanes; ++lane)
              if (!sameRows(out.output, lane * kLaneRows, lanesAlone[lane].output, 0, kLaneRows, columns))
                fail(label + ": lane " + std::to_string(lane) + " differs from its one-lane projection");
          }
        }
    }
  }
  section(walkName(tile, spread) + " decode: " + coveredCount(formats) + " formats, K " + std::to_string(K) +
          ", 1-" + std::to_string(mostLanes) + " lanes, S 1-" + std::to_string(mostSplits) +
          (matrix ? ", plain/residual/gate-up/hyper-low" : ", plain/residual/gate-up") +
          ", dense and sparse inputs within fp64, lanes equal to one-lane projections" +
          (staged ? " (one lane on the 16-row tile too)" : "") + ", fp32 plain outputs rounding to bf16's");
}

// The matrix tile's walked row groups at each of `counts` rows, over single tensors [N, K] and a fused projection, plain,
// residual and up-with-gate, unsplit and in four K partitions: every output within fp64 and every row the bits of its
// row in a 64-row plan, whatever the rows beside it. `linear`'s law walks these plans in blocks of `block` row groups
// (matrixWalkGroups; 0 all of them), which moves the threadgroups' order and no output.
void matrixWalk(MetalBackend &backend, const Linear &linear, uint32_t N, uint32_t K, const std::vector<uint32_t> &counts,
                uint32_t block) {
  constexpr uint32_t kPlanRows = kMaximumDecodeTileRows;
  const uint32_t most = (*std::ranges::max_element(counts) + kPlanRows - 1) / kPlanRows * kPlanRows;
  for (const uint32_t rows : counts)
    if (matrixWalkGroups(linear.calibration().projection.matrixSplits, rows, K, linear.calibration().cores) != block)
      fail("the law walks " + std::to_string(rows) + " rows of K " + std::to_string(K) + " in other blocks than " +
           std::to_string(block));
  const auto walked = [&](const std::vector<const Tensor *> &parts, LinearEpilogue epilogue, const std::string &what) {
    const uint32_t covered = segmentColumns(parts), columns = covered + kPadding;
    const Projection p = projection(parts, columns);
    const std::vector<float> x = activations(Inputs::Dense, most, K);
    const std::vector<float> auxiliary = epilogue == LinearEpilogue::UpWithGate
        ? activations(Inputs::Dense, most, columns) : residuals(most, columns);
    const std::vector<Dot> dots = products(parts, columns, x, most);
    for (const uint32_t splits : {1u, 4u}) {
      const LinearConfig tile = config(linear, LinearTile::GgufMatrix, splits);
      std::vector<uint16_t> plans;  // the rows of the 64-row plans
      for (uint32_t first = 0; first < most; first += kPlanRows) {
        const auto rows = [&](const std::vector<float> &values, uint32_t width) {
          return storageRows({values.begin() + uint64_t{first} * width,
                              values.begin() + uint64_t{first + kPlanRows} * width}, width, kPlanRows, kPlanRows);
        };
        const Outcome out = run(backend, linear,
                                Linear::plan({{columns, K}, kPlanRows, epilogue}, tile, FloatOutput::BFloat16), p,
                                nullptr, rows(x, K), rows(auxiliary, columns), kPoisonNaN, covered, what + " 64 rows");
        plans.insert(plans.end(), out.output.begin(), out.output.begin() + uint64_t{kPlanRows} * columns);
      }
      for (const uint32_t rows : counts) {
        const LinearWorkload w{{columns, K}, rows, epilogue};
        const LinearPlan plan = Linear::plan(w, tile, FloatOutput::BFloat16);
        const uint32_t storage = plan.storageRows();
        const std::vector<uint16_t> aux = storageRows(auxiliary, columns, rows, storage);
        const std::string label = what + " S=" + std::to_string(splits) + " " + std::to_string(rows) + " rows";
        const Outcome out = run(backend, linear, plan, p, nullptr, storageRows(x, K, rows, storage), aux, kPoisonFinite,
                                covered, label);
        checkValues(out, within(dots, true), {}, aux, w, rows, covered, label);
        if (!sameRows(out.output, 0, plans, 0, rows, columns)) fail(label + ": differs from its rows' 64-row plans");
      }
    }
  };
  for (const Fmt f : {fmtNamed("af4g64"), Q4K, Q80}) {
    const Tensor t = tensor(backend, f, N, K);
    for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
      walked({&t}, epilogue, std::string(fmtName(f)) + " K=" + std::to_string(K) + " " + epilogueName(epilogue));
  }
  const Tensor a = tensor(backend, Q4K, N, K), b = tensor(backend, fmtNamed("af4g64"), 64, K), c = tensor(backend, Q80, 64, K);
  walked({&a, &b, &c}, LinearEpilogue::None, "fused q4k|af4g64|q80 K=" + std::to_string(K));
  section("matrix row groups at K " + std::to_string(K) + ", " + std::to_string(counts.front()) + "-" +
          std::to_string(counts.back()) + " rows walked " + (block ? "in blocks of " + std::to_string(block) : "at once") +
          ", S 1 and 4, plain, residual, up-with-gate and fused, within fp64 and every row its 64-row plan's bits");
}
// The walks of the law, on this device: a 12-core Apple11's row groups all at once up to 192 rows, in pairs of them where a
// deep K's last group runs one fragment, and in blocks of four past them, the last block whole, of three groups, of one
// and of one fragment.
void matrixWalks(MetalBackend &backend) {
  DeviceCapabilities device;
  device.appleGpuFamily = 11;
  device.gpuCoreCount = 12;
  device.memoryBytesPerSecond = 162'000'000'000;
  const Linear m6(device, Int8Activations::On, StepKind::Decode);
  matrixWalk(backend, m6, 512, 2048, {40, 80, 112, 129, 144, 192}, 0);
  matrixWalk(backend, m6, 128, 8192, {80, 112, 144, 176}, 2);
  matrixWalk(backend, m6, 128, 8192, {200, 224, 256, 264, 400, 512}, 4);
}

// On a small grid, simulate two cores so the 48-row path and its grid cutoff both run.
void matrixWideQ4K(MetalBackend &backend) {
  DeviceCapabilities device = backend.capabilities();
  if (device.appleGpuFamily != 10) return;
  device.gpuCoreCount = 2;
  const Linear decode(device, Int8Activations::On, StepKind::Decode);
  constexpr uint32_t K = 4096;
  const Tensor q = tensor(backend, Q4K, 384, K), k = tensor(backend, Q4K, 64, K), v = tensor(backend, Q4K, 64, K);
  const auto x = activations(Inputs::Dense, 64, K);
  const auto check = [&](const std::vector<const Tensor *> &parts, const std::string &kernel, bool wide) {
    const uint32_t covered = segmentColumns(parts), columns = covered + kPadding;
    const Projection p = projection(parts, columns);
    const auto tile = config(decode, LinearTile::GgufMatrix, 1);
    const auto project = [&](uint32_t rows) {
      const LinearPlan plan = Linear::plan({{columns, K}, rows, LinearEpilogue::None}, tile, FloatOutput::BFloat16);
      return run(backend, decode, plan, p, nullptr, storageRows(x, K, rows, plan.storageRows()), {}, kPoisonFinite,
                 covered, kernel);
    };
    const auto reference = project(64);
    const auto dots = products(parts, columns, x, 49);
    for (uint32_t rows : {32u, 33u, 42u, 48u, 49u}) {
      const auto out = project(rows);
      const std::string label = kernel + " at " + std::to_string(rows) + " rows";
      const char *suffix = rows == 32 ? "_m32" : wide && rows <= 48 ? "_m48" : "_w32";
      if (out.pipelines != std::vector<std::string>{kernel + suffix})
        fail(label + ": unexpected row group");
      if (!sameRows(out.output, 0, reference.output, 0, rows, columns)) fail(label + ": differs from 64 rows");
      checkValues(out, within(dots, true), {}, {}, {{columns, K}, rows, LinearEpilogue::None}, rows, covered, label);
    }
  };
  check({&q}, "gguf_matrix_a", true);
  check({&q, &k, &v}, "gguf_matrix_fused", true);
  check({&k, &v}, "gguf_matrix_fused", false);
  const Tensor other = tensor(backend, Q80, 64, K);
  check({&q, &other, &v}, "gguf_matrix_fused", false);
  section("Q4_K matrix decode, plain and fused 33-48 rows equal to a 64-row plan and within fp64");
}

// A decode step of one or two live rows on the column tile, which the device's policy picks for it: single tensors
// [512, K] in every format, and a fused projection of three formats ([512 | 256 | 256, K], each format with the two
// after it), at K 2048 and 2304 (a split of K whose parts end inside a meta unit), plain, residual, one-pass gate/up
// (both tensors in one format), the hyper-connection low step and the fp32 plain destination, on dense and sparse
// inputs: every output within fp64 on the staged tiles' half weights, and the rows past the live ones neither read
// (they hold NaN) nor written. Each plan runs at the policy's K splits and at every split of whole groups per simdgroup
// (the counters reset, the partials' rows each within fp64), whatever the device's cores.
void columnTile(MetalBackend &backend, const Linear &linear, const std::vector<uint32_t> &inputs = {2048u, 2304u},
                const std::vector<Fmt> &formats = tileFormats(LinearTile::GgufStaged)) {
  constexpr uint32_t N = 512, columns = N + kPadding;
  const auto rowsUnwritten = [](const Outcome &out, uint32_t live, uint32_t width, const std::string &label) {
    for (uint64_t i = uint64_t{live} * width; i < out.output.size(); ++i)
      if (out.output[i] != kUnwritten) return fail(label + ": writes a row past the live ones");
  };
  for (const uint32_t K : inputs)
    for (size_t i = 0; i < formats.size(); ++i) {
      const Fmt f = formats[i];
      if (!testedFormat(f) || K % quant_column_unit(kQuantFormats[f].block_elements)) continue;
      const Tensor w = tensor(backend, f, N, K), g = tensor(backend, f, N, K);
      const Projection up = projection({&w}, columns), gate = projection({&g}, columns);
      for (const Inputs inputs : {Inputs::Dense, Inputs::Sparse}) {
        const std::vector<float> x = activations(inputs, GGUF_COLUMN_ROWS, K);
        const std::vector<float> residual = residuals(GGUF_COLUMN_ROWS, columns);
        const std::vector<Dot> dots = products({&w}, columns, x, GGUF_COLUMN_ROWS);
        const std::vector<Dot> gateDots = products({&g}, columns, x, GGUF_COLUMN_ROWS);
        for (uint32_t live = 1; live <= GGUF_COLUMN_ROWS; ++live)
          for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp,
                                                LinearEpilogue::HyperLow}) {
            const std::string label = std::string(fmtName(f)) + " K=" + std::to_string(K) +
                                      (inputs == Inputs::Sparse ? " sparse " : " dense ") + epilogueName(epilogue) +
                                      " live=" + std::to_string(live);
            const LinearWorkload wl{{columns, K}, live, epilogue};
            const Projection *gated = epilogue == LinearEpilogue::GateUp ? &gate : nullptr;
            const LinearPlan policy = linear.plan(wl, up, gated);
            if (policy.configuration().tile != LinearTile::GgufColumn) {
              fail(label + ": the policy does not run the column tile");
              continue;
            }
            const std::vector<uint16_t> rows = storageRows(x, K, live, kLaneRows);
            const std::vector<uint16_t> residualRows = storageRows(residual, columns, live, kLaneRows);
            // The policy's plan, then each other split of whole groups per simdgroup.
            std::vector<uint32_t> splits{policy.configuration().splits};
            for (uint32_t s = 1; K / 32 >= s * GGUF_COLUMN_SPLITS && s <= LinearConfig::kMaximumSplits; s *= 2)
              if (s != splits.front()) splits.push_back(s);
            for (const uint32_t s : splits) {
              LinearConfig config = policy.configuration();
              config.splits = s;
              const LinearPlan plan = Linear::plan(wl, config, FloatOutput::BFloat16);
              const std::string at = label + " S=" + std::to_string(s);
              std::vector<uint16_t> aux = residualRows;
              const Outcome out = run(backend, linear, plan, up, gated, rows, aux, kPoisonNaN, N, at);
              rowsUnwritten(out, live, columns, at);
              if (epilogue == LinearEpilogue::GateUp) {
                // A one-pass gate/up keeps its gate in registers, its sum the gate's plain projection's at the same
                // split bit for bit: the output is the up pass of that gate.
                LinearWorkload plain = wl;
                plain.epilogue = LinearEpilogue::None;
                LinearConfig gateConfig = config;
                gateConfig.oneGateUpPass = false;
                aux = run(backend, linear, Linear::plan(plain, gateConfig, FloatOutput::BFloat16), gate, nullptr, rows,
                          {}, kPoisonNaN, N, at + " gate").output;
                LinearWorkload upPass = decode({columns, K}, 1, LinearEpilogue::UpWithGate);
                checkValues(out, within(dots, true), within(gateDots, true), aux, upPass, live, N, at);
              } else {
                checkValues(out, within(dots, true), within(gateDots, true), aux, wl, live, N, at);
              }
              if (epilogue == LinearEpilogue::None) {
                Projection logits = up;
                logits.destination = FloatOutput::Float32;
                floatOutput(backend, linear, Linear::plan(wl, config, FloatOutput::Float32), logits, rows, out,
                            within(dots, true), N, at);
              }
            }
          }
      }
      // The fused projection of this format and the two after it, plain: within fp64, each segment's outputs those
      // of its projection alone, bit for bit.
      const Fmt f1 = formats[(i + 1) % formats.size()], f2 = formats[(i + 2) % formats.size()];
      if (K % quant_column_unit(kQuantFormats[f1].block_elements) || K % quant_column_unit(kQuantFormats[f2].block_elements))
        continue;
      const Tensor b = tensor(backend, f1, 256, K), c = tensor(backend, f2, 256, K);
      const std::vector<const Tensor *> parts{&w, &b, &c};
      const Projection fused = projection(parts, N + 512 + kPadding);
      const std::vector<float> x = activations(Inputs::Dense, GGUF_COLUMN_ROWS, K);
      const std::vector<Dot> dots = products(parts, fused.outputSize, x, GGUF_COLUMN_ROWS);
      for (uint32_t live = 1; live <= GGUF_COLUMN_ROWS; ++live)
        for (const uint32_t splits : {0u, 2u}) {
        // The policy's plan (0), and two K partitions where K holds a group per simdgroup of each.
        if (splits && K / 32 < splits * GGUF_COLUMN_SPLITS) continue;
        const LinearWorkload wl{{fused.outputSize, K}, live, LinearEpilogue::None};
        LinearConfig config = linear.plan(wl, fused).configuration();
        if (splits) config.splits = splits;
        const std::vector<uint16_t> rows = storageRows(x, K, live, kLaneRows);
        const std::string label = std::string(fmtName(f)) + "|" + fmtName(f1) + "|" + fmtName(f2) + " K=" +
                                  std::to_string(K) + " fused live=" + std::to_string(live) + " S=" +
                                  std::to_string(config.splits);
        const Outcome out = run(backend, linear, Linear::plan(wl, config, FloatOutput::BFloat16), fused, nullptr, rows,
                                {}, kPoisonNaN, N + 512, label);
        rowsUnwritten(out, live, fused.outputSize, label);
        checkValues(out, within(dots, true), within(dots, true), {}, wl, live, N + 512, label);
        uint32_t offset = 0;
        for (const Tensor *part : parts) {
          const Projection alone = projection({part}, part->N);
          const LinearWorkload one{{part->N, K}, live, LinearEpilogue::None};
          const Outcome single = run(backend, linear, Linear::plan(one, config, FloatOutput::BFloat16), alone, nullptr,
                                     rows, {}, kPoisonNaN, part->N, label);
          for (uint32_t r = 0; r < live; ++r)
            if (!std::equal(single.output.begin() + uint64_t{r} * part->N, single.output.begin() + (r + 1) * part->N,
                            out.output.begin() + uint64_t{r} * fused.outputSize + offset)) {
              fail(label + ": the " + fmtName(part->format) + " segment differs from its projection alone");
              break;
            }
          offset += part->N;
        }
      }
    }
  std::string widths;
  for (const uint32_t K : inputs) widths += (widths.empty() ? "" : ", ") + std::to_string(K);
  section("column decode: " + coveredCount(formats) + " formats and fused triples, K " + widths +
          ", one and two live rows at every K split, plain/residual/gate-up/hyper-low and fp32 plain within fp64, "
          "fused segments equal to each one's projection at its splits, rows past the live ones unread and "
          "unwritten");
}

// One fused projection of three segments of different formats ([512 | 256 | 256, K]) on one tile and walk, each format
// it takes with the formats three and five further on of those: at every lane count and K split the tile takes in
// all three, within fp64 and equal to the projections of each segment alone; one lane on the staged 16-row tile equal
// to the 8-row tile. The register tile's K holds a 256-input unit per partition at the most splits, so that every
// triple takes every split.
void fusedDecode(MetalBackend &backend, const Linear &linear, LinearTile tile, bool spread) {
  if (spread && !spreadRuns(linear)) {
    section(walkName(tile, spread) + " fused: skipped, the family never walks the staged tile spread");
    return;
  }
  const uint32_t K = tile == LinearTile::GgufRegister ? 256 * LinearConfig::kMaximumSplits : decodeInputs(spread);
  const std::vector<Fmt> formats = tileFormats(tile);
  uint32_t mostSplits = 1;
  for (size_t i = 0; i < formats.size(); ++i) {
    if (!testedFormat(formats[i])) continue;
    const Tensor a = tensor(backend, formats[i], 512, K),
                 b = tensor(backend, formats[(i + 3) % formats.size()], 256, K),
                 c = tensor(backend, formats[(i + 5) % formats.size()], 256, K);
    const std::vector<const Tensor *> parts{&a, &b, &c};
    const uint32_t covered = segmentColumns(parts), columns = covered + kPadding;
    const Projection fused = projection(parts, columns);
    const std::vector<float> x = activations(Inputs::Dense, kMaximumRows, K);
    const std::vector<Dot> dots = products(parts, columns, x, kMaximumRows);
    const std::string formats = std::string(fmtName(a.format)) + "|" + fmtName(b.format) + "|" + fmtName(c.format);
    for (const uint32_t splits : kSplits) {
      if (!std::all_of(parts.begin(), parts.end(),
                       [&](const Tensor *part) { return takesSplits(tile, part->format, K, splits); }))
        continue;
      mostSplits = std::max(mostSplits, splits);
      for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes) {
        const LinearWorkload wl = decode({columns, K}, lanes, LinearEpilogue::None);
        const LinearPlan plan = Linear::plan(wl, config(linear, tile, splits, spread), FloatOutput::BFloat16);
        const uint32_t storage = plan.storageRows(), rows = wl.rows;
        const std::string label = formats + " S=" + std::to_string(splits) + " L=" + std::to_string(lanes);
        const Outcome out = run(backend, linear, plan, fused, nullptr, storageRows(x, K, rows, storage), {},
                                kPoisonNaN, covered, label);
        checkValues(out, within(dots, tile != LinearTile::GgufRegister), {}, {}, wl, rows, covered, label);
        // One lane on the 16-row tile, over a padding lane of NaN rows: the 8-row tile's bits.
        if (lanes == 1 && tile == LinearTile::GgufStaged) {
          LinearConfig sixteen = config(linear, tile, splits, spread);
          sixteen.sixteenRows = true;
          const Outcome wide = run(backend, linear, Linear::plan(wl, sixteen, FloatOutput::BFloat16), fused, nullptr,
                                   storageRows(x, K, rows, 2 * kLaneRows), {}, kPoisonFinite, covered,
                                   label + " on the 16-row tile");
          if (!sameRows(wide.output, 0, out.output, 0, rows, columns))
            fail(label + ": the 16-row tile differs from the 8-row tile");
        }
        uint32_t offset = 0;
        for (const Tensor *part : parts) {
          const Projection alone = projection({part}, part->N);
          const LinearWorkload one = decode({part->N, K}, lanes, LinearEpilogue::None);
          const Outcome single =
              run(backend, linear, Linear::plan(one, config(linear, tile, splits, spread), FloatOutput::BFloat16), alone,
                  nullptr, storageRows(x, K, rows, storage), {}, kPoisonNaN, part->N, label + " alone");
          for (uint32_t r = 0; r < rows; ++r)
            if (!std::equal(single.output.begin() + uint64_t{r} * part->N, single.output.begin() + (r + 1) * part->N,
                            out.output.begin() + uint64_t{r} * columns + offset)) {
              fail(label + ": the " + fmtName(part->format) + " segment differs from its projection alone");
              break;
            }
          offset += part->N;
        }
      }
    }
  }
  section(walkName(tile, spread) + " fused: three segments in " + coveredCount(formats) +
          " format triples, K " + std::to_string(K) + ", 1-4 lanes, S 1-" + std::to_string(mostSplits) +
          " within fp64 and equal to each segment's projection" +
          (tile == LinearTile::GgufStaged ? ", one lane on the 16-row tile equal to the 8-row tile" : ""));
}

// A projection of four segments, more than a fused dispatch runs ([512 | 512 | 256 | 256, 2048], Muse Glimmer's
// attention input of queries, gates, keys and values in third-party quantizations' types: three formats, and four),
// on the production plans of a decode step's rows and of a prompt chunk's and, up to the decode tiles' rows, on the
// staged tile unsplit and in four K partitions: every output within fp64, and every row bit for bit the runs of its
// first three segments as a projection of their own and of its last alone at the plan's configuration, the
// dispatches Linear runs a projection of more segments in. A gate beside an up of its first three segments, on the
// prefill and matrix tiles, or of all four, on the staged tile, is refused before any dispatch: a gate/up pair takes
// single tensors (Linear::addPlan).
void fourSegments(MetalBackend &backend) {
  constexpr uint32_t K = 2048;
  const std::vector<std::array<Fmt, 4>> sets{{Q6K, Q4K, Q5K, Q6K}, {Q4K, IQ2XXS, Q4K, Q6K}, {IQ3S, IQ3XXS, Q5K, Q6K}};
  const Linear decode(backend.capabilities(), Int8Activations::On, StepKind::Decode),
      prompt(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  constexpr std::array<const char *, 6> kTiles{"staged", "prefill", "register", "int8 prefill", "column", "matrix"};
  std::set<std::string> tiles;
  for (const std::array<Fmt, 4> &set : sets) {
    const Tensor a = tensor(backend, set[0], 512, K), b = tensor(backend, set[1], 512, K),
                 c = tensor(backend, set[2], 256, K), d = tensor(backend, set[3], 256, K);
    const std::vector<const Tensor *> parts{&a, &b, &c, &d}, three{&a, &b, &c};
    const uint32_t covered = segmentColumns(parts), columns = covered + kPadding, leading = segmentColumns(three);
    const Projection four = projection(parts, columns), first = projection(three, leading),
                     last = projection({&d}, d.N);
    const std::string formats = std::string(fmtName(a.format)) + "|" + fmtName(b.format) + "|" + fmtName(c.format) +
                                "|" + fmtName(d.format);
    for (const uint32_t rows : {1u, 2u, 8u, 16u, 33u, 64u, 128u, 200u, 512u}) {
      const Linear &linear = rows <= kMaximumDecodeTileRows ? decode : prompt;
      const LinearWorkload wl{{columns, K}, rows, LinearEpilogue::None};
      std::vector<LinearPlan> plans{linear.plan(wl, four)};
      if (rows <= kMaximumDecodeTileRows)
        for (const uint32_t splits : {1u, 4u})
          plans.push_back(Linear::plan(wl, config(linear, LinearTile::GgufStaged, splits), FloatOutput::BFloat16));
      for (const LinearPlan &plan : plans) {
        const std::string tile = kTiles[size_t(plan.configuration().tile)];
        tiles.insert(tile);
        const std::string label = formats + " rows " + std::to_string(rows) + " " + tile + " S=" +
                                  std::to_string(plan.configuration().splits);
        const std::vector<float> x = activations(Inputs::Dense, plan.storageRows(), K);
        const std::vector<Dot> dots = products(parts, columns, x, rows);
        const Outcome out = run(backend, linear, plan, four, nullptr, storageRows(x, K, rows, plan.storageRows()),
                                {}, kPoisonNaN, covered, label);
        checkValues(out, within(dots, plan.configuration().tile != LinearTile::GgufRegister), {}, {}, wl, rows,
                    covered, label);
        const auto alone = [&](const Projection &p, uint32_t n) {
          const LinearPlan own = Linear::plan({{n, K}, rows, LinearEpilogue::None}, plan.configuration(),
                                              FloatOutput::BFloat16);
          return run(backend, linear, own, p, nullptr, storageRows(x, K, rows, own.storageRows()), {}, kPoisonNaN, n,
                     label + " part");
        };
        const Outcome head = alone(first, leading), tail = alone(last, d.N);
        for (uint32_t r = 0; r < rows; ++r)
          if (!std::equal(head.output.begin() + uint64_t{r} * leading, head.output.begin() + uint64_t{r + 1} * leading,
                          out.output.begin() + uint64_t{r} * columns) ||
              !std::equal(tail.output.begin() + uint64_t{r} * d.N, tail.output.begin() + uint64_t{r + 1} * d.N,
                          out.output.begin() + uint64_t{r} * columns + leading)) {
            fail(label + ": row " + std::to_string(r) + " differs from its first three segments' and its last's runs");
            break;
          }
      }
    }
    // A gate of one tensor beside an up of several segments, refused before any dispatch (Linear::add): the first
    // three segments on the prefill tile, which ran them as a gate pass and an up pass, and on the matrix tile, whose
    // up pass a segment at a time read gate scratch no gate pass wrote, and all four on the staged tile.
    const Tensor g = tensor(backend, set[3], leading, K);
    const Projection gate = projection({&g}, leading), wideGate = projection({&g}, columns);
    const auto refused = [&](const Projection &up, const Projection &beside, LinearConfig configuration,
                             const std::string &what) {
      const LinearPlan pair =
          Linear::plan({{up.outputSize, K}, kLaneRows, LinearEpilogue::GateUp}, configuration, FloatOutput::BFloat16);
      const Scratch scratch(backend, pair.scratchSize());
      const Operands o(backend, pair, std::vector<uint16_t>(uint64_t{pair.storageRows()} * K), {});
      CommandGraph graph;
      const std::string label = formats + ": a gate beside " + what;
      test::rejects([&] { static_cast<void>(decode.add(graph, o.bindings(pair, scratch), up, pair, &beside)); },
                    "a gate/up pair takes single tensors", label + " was not refused");
      if (!graph.empty()) fail(label + ": dispatches before the refusal");
    };
    refused(first, gate, {.tile = LinearTile::GgufPrefill}, "three segments on the prefill tile");
    refused(first, gate, config(decode, LinearTile::GgufMatrix, 1), "three segments on the matrix tile");
    refused(four, wideGate, config(decode, LinearTile::GgufStaged, 1), "four segments on the staged tile");
  }
  std::string ran;
  for (const std::string &tile : tiles) ran += (ran.empty() ? "" : ", ") + tile;
  section("four segments: three sets of three and four formats, 1-512 rows on the production plans and the staged "
          "tile (" + ran + "), within fp64 and every row its first three segments' run and its last's; a gate beside "
          "three segments (prefill, matrix) and four (staged) refused");
}

// Two tensors of one format, [1024, 2304] each (Inkling-2-Mini's keys and values), side by side as one projection
// (Projection::sideBySide) on the production plans of a decode step of 1, 2 and 8 to 192 rows on Apple9's row (10
// cores), Apple10's (the 16- and 20-core M5 Pro) and Apple11's (the 12-core M6): each plan the configuration of its
// tensors' own plans, and each tensor's columns bit for bit its own plan's output.
void sideBySidePlans(MetalBackend &backend) {
  constexpr uint32_t N = 1024, K = 2304;
  const std::vector<float> x = activations(Inputs::Dense, kMaximumFineStagedRows, K);
  std::set<std::string> tiles;
  for (const Fmt f : {Q80, Q4K}) {
    const Tensor a = tensor(backend, f, N, K), b = tensor(backend, f, N, K);
    const Projection keys = projection({&a}, N), values = projection({&b}, N);
    const std::array<const Projection *, 2> parts{&keys, &values};
    const std::optional<Projection> both = Projection::sideBySide(parts);
    if (!both || both->outputSize != 2 * N || both->planOutputs() != N || both->shape().planOutputs != N) {
      fail(std::string(fmtName(f)) + ": two tensors of one format are not one projection side by side");
      continue;
    }
    for (const auto &[family, cores] : {std::pair{9u, 10u}, std::pair{10u, 16u}, std::pair{10u, 20u},
                                        std::pair{11u, 12u}}) {
      DeviceCapabilities device;
      device.appleGpuFamily = family;
      device.gpuCoreCount = cores;
      const Linear linear(device, Int8Activations::On, StepKind::Decode);
      for (const uint32_t rows : {1u, 2u, 8u, 16u, 24u, 32u, 40u, 48u, 64u, 72u, 96u, 120u, 128u, 192u}) {
        const LinearPlan plan = linear.plan(*both, rows);
        const std::string label = std::string(fmtName(f)) + " side by side, family " + std::to_string(family) + ", " +
                                  std::to_string(cores) + " cores, " + std::to_string(rows) + " rows";
        const std::vector<uint16_t> input = storageRows(x, K, rows, plan.storageRows());
        const Outcome out = run(backend, linear, plan, *both, nullptr, input, {}, kPoisonNaN, 2 * N, label);
        tiles.insert(std::to_string(unsigned(plan.configuration().tile)) + "/" +
                     std::to_string(plan.configuration().splits));
        uint32_t offset = 0;
        for (const Projection *part : parts) {
          const LinearPlan own = linear.plan(*part, rows);
          if (own.configuration() != plan.configuration() || own.storageRows() != plan.storageRows()) {
            fail(label + ": not its tensors' own configuration");
            break;
          }
          const Outcome alone = run(backend, linear, own, *part, nullptr, input, {}, kPoisonNaN, N, label + " alone");
          for (uint32_t r = 0; r < rows; ++r)
            if (!std::equal(alone.output.begin() + uint64_t{r} * N, alone.output.begin() + uint64_t{r + 1} * N,
                            out.output.begin() + uint64_t{r} * 2 * N + offset)) {
              fail(label + ": a tensor's columns differ from its own projection's");
              break;
            }
          offset += N;
        }
      }
    }
  }
  section("side by side: Q8_0 and Q4_K [1024 | 1024, 2304] on the production decode plans of 1-192 rows, Apple9 (10 "
          "cores), Apple10 (16, 20) and Apple11 (12), " + std::to_string(tiles.size()) +
          " tile and split configurations, each its tensors' own and each tensor's columns bitwise its own plan's");
}

// Gate/up on one tile for the gate of each format it takes with the up of the next one ([256, 1024]), so that every
// such format runs as both, and four pairs at [1024, 1024], with the K splits by lanes a decode step of these widths
// takes on large GPUs.
void gateUpPairs(MetalBackend &backend, const Linear &linear, LinearTile tile) {
  constexpr uint32_t K = 1024;
  constexpr uint32_t kSplitsByLanes[kMaximumLanes] = {1, 2, 4, 4};
  const auto pair = [&](Fmt gf, Fmt uf, uint32_t N, uint32_t lanes) {
    const uint32_t columns = N + kPadding;
    const Tensor g = tensor(backend, gf, N, K), u = tensor(backend, uf, N, K);
    const Projection gate = projection({&g}, columns), up = projection({&u}, columns);
    const LinearWorkload wl = decode({columns, K}, lanes, LinearEpilogue::GateUp);
    const LinearPlan plan = Linear::plan(wl, config(linear, tile, kSplitsByLanes[lanes - 1]), FloatOutput::BFloat16);
    const std::vector<float> x = activations(Inputs::Dense, wl.rows, K);
    const std::string label = std::string(fmtName(gf)) + " gate " + fmtName(uf) + " up N=" + std::to_string(N) +
                              " L=" + std::to_string(lanes);
    const Outcome out = run(backend, linear, plan, up, &gate, storageRows(x, K, wl.rows, plan.storageRows()), {},
                            kPoisonNaN, N, label);
    const bool staged = tile == LinearTile::GgufStaged;
    checkValues(out, within(products({&u}, columns, x, wl.rows), staged),
                within(products({&g}, columns, x, wl.rows), staged), {}, wl, wl.rows, N, label);
  };
  const std::vector<Fmt> formats = tileFormats(tile);
  for (size_t i = 0; i < formats.size(); ++i)
    if (testedFormat(formats[i]))
      for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes)
        pair(formats[i], formats[(i + 1) % formats.size()], 256, lanes);
  const std::array<std::array<Fmt, 2>, kMaximumLanes> wide{{{IQ4XS, Q4K}, {Q5K, Q5K}, {Q4K, IQ4XS}, {Q3K, Q6K}}};
  for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes) pair(wide[lanes - 1][0], wide[lanes - 1][1], 1024, lanes);
  section(std::string(tileName(tile)) + " gate/up: " + coveredCount(formats) +
          " gate and up format pairs at N 256 and 4 at N 1024, 1-4 lanes, within fp64");
}

// Gate/up in one pass (LinearConfig::oneGateUpPass) on the staged tile, gate and up in PQ2_0, the one format it is
// compiled for (linear-plan holds the refusal of any other), at [768, K] and the 27B's [17408, 5120]: at every lane
// count, K split the tile takes and walk, and for one lane on the 16-row tile too, bitwise the output of the gate and up
// passes, whatever the partials held before.
void oneGateUpPass(MetalBackend &backend, const Linear &linear, bool spread) {
  if (!onePassRuns(linear) || (spread && !spreadRuns(linear))) {
    section(walkName(LinearTile::GgufStaged, spread) + " one-pass gate/up: skipped, the family never plans it");
    return;
  }
  uint32_t mostSplits = 1;
  const auto pairs = [&](uint32_t N, uint32_t K, uint32_t columns, std::span<const uint32_t> lanes) {
    constexpr Fmt f = Fmt(GGUF_FMT_PQ20);
    const Tensor g = tensor(backend, f, N, K), u = tensor(backend, f, N, K);
    const Projection gate = projection({&g}, columns), up = projection({&u}, columns);
    const std::vector<float> x = activations(Inputs::Dense, kMaximumRows, K);
    for (const uint32_t splits : kSplits) {
      if (!takesSplits(LinearTile::GgufStaged, f, K, splits)) continue;
      mostSplits = std::max(mostSplits, splits);
      for (const uint32_t l : lanes) {
        const LinearWorkload wl = decode({columns, K}, l, LinearEpilogue::GateUp);
        LinearConfig c = config(linear, LinearTile::GgufStaged, splits, spread);
        const LinearPlan twoPasses = Linear::plan(wl, c, FloatOutput::BFloat16);
        c.oneGateUpPass = true;
        const LinearPlan onePass = Linear::plan(wl, c, FloatOutput::BFloat16);
        const std::string label = std::string(fmtName(f)) + " " + std::to_string(N) + "x" + std::to_string(K) +
                                  " S=" + std::to_string(splits) + " L=" + std::to_string(l);
        const std::vector<uint16_t> rows = storageRows(x, K, wl.rows, onePass.storageRows());
        const Outcome two = run(backend, linear, twoPasses, up, &gate, rows, {}, kPoisonNaN, N, label + " two passes");
        const Outcome one = run(backend, linear, onePass, up, &gate, rows, {}, kPoisonFinite, N, label);
        if (!sameRows(one.output, 0, two.output, 0, wl.rows, columns)) fail(label + ": differs from the two passes");
        // One lane on the 16-row tile, over a padding lane of NaN rows.
        if (l > 1) continue;
        c.sixteenRows = true;
        const LinearPlan sixteen = Linear::plan(wl, c, FloatOutput::BFloat16);
        const Outcome wide = run(backend, linear, sixteen, up, &gate, storageRows(x, K, wl.rows, sixteen.storageRows()),
                                 {}, kPoisonFinite, N, label + " on the 16-row tile");
        if (!sameRows(wide.output, 0, two.output, 0, wl.rows, columns))
          fail(label + ": the 16-row tile differs from the two passes");
      }
    }
  };
  const uint32_t K = decodeInputs(spread);
  constexpr uint32_t kAllLanes[] = {1, 2, 3, 4}, kEndLanes[] = {1, kMaximumLanes};
  pairs(768, K, 768 + kPadding, kAllLanes);
  pairs(17408, 5120, 17408, kEndLanes);
  section(walkName(LinearTile::GgufStaged, spread) + " one-pass gate/up: PQ2_0 at 768x" + std::to_string(K) +
          ", 1-4 lanes, and at 17408x5120, 1 and 4 lanes, S 1-" + std::to_string(mostSplits) +
          ", one lane on the 16-row tile too, bitwise the two passes");
}

// ---------------------------------------------------------------- prefill
// 200-, 168- and 136-row chunks on the prefill tile, whose row groups (metal/abi/Gguf.h) are three whole ones and two,
// one and no short one, or short ones alone where those leave cores idle, and write no row past the plan's storage;
// chunks of one short group, one whole one and two short ones, and the first chunk as an 80-core GPU splits the rows of
// so few columns, in short groups alone: each row's bits are the same on all of them, and on the shared stage in a
// format of 8 bits or more. Chunks of up to 32 rows run the decode tiles, whose rows equal the prefill tile's bitwise
// without K splits and lie within fp64 with them; chunks of more rows run the staged tile's heights and row groups up to
// the device's most rows of them, alike, and also at eight partitions, which the split law takes for some shapes, where
// K takes them (stagedRowGroups: two groups of 48 or 64 rows up to 128, and on Apple9 two to four of 24 to 56 up to 192,
// most counts padding the last). Every chunk's last 1 and 4 rows, on its tile and splits at their own height, equal its
// rows bitwise. Each of `formats` ([1024, K]) at each epilogue, a gate/up pair of 40 and 57 rows among them, and a
// projection fused of it and the third and the fifth format after it, at its segments' column offsets, in one dispatch
// on the prefill tile where the family runs one: Q2_K's, with IQ2_XS and IQ1_S, is the set whose short row groups that
// dispatch summed wrong on an M4 under shader validation (ProjectionCalibration::prefillFused).
void prefill(MetalBackend &backend, const Linear &linear, uint32_t K, const std::vector<Fmt> &formats) {
  constexpr uint32_t kChunks[] = {200, 168, 136};
  // The split chunks' partitions: the most up to four that the staged tile takes.
  const uint32_t splitChunk = stagedTakesSplits(K, 4) ? 4 : stagedTakesSplits(K, 2) ? 2 : 1;
  constexpr LinearConfig kTiles{.tile = LinearTile::GgufPrefill};
  const auto chunks = [&](const Projection &p, const std::vector<const Tensor *> &parts, LinearEpilogue epilogue,
                          const std::string &what) {
    const uint32_t covered = segmentColumns(parts), columns = p.outputSize;
    const auto workload = [&](uint32_t rows) {
      return LinearWorkload{{columns, K}, rows, epilogue};
    };
    const uint32_t storage = Linear::plan(workload(kChunks[0]), kTiles, FloatOutput::BFloat16).storageRows();
    const std::vector<float> x = activations(Inputs::Dense, storage, K);
    // The residual, or the gate of the up-with-gate epilogue.
    const std::vector<float> auxiliary = epilogue == LinearEpilogue::Residual
        ? residuals(storage, columns) : activations(Inputs::Dense, storage, columns);
    const std::vector<uint16_t> aux = storageRows(auxiliary, columns, storage, storage);
    const std::vector<Dot> dots = products(parts, columns, x, kChunks[0]);
    const std::string label = what + " " + epilogueName(epilogue);
    // A chunk's last rows on its plan's tile and splits at their own rows'
    // height, as a prefill's last layer runs the rows something reads
    // (Linear::plan of a chunk's rows), write the chunk's bits.
    const auto lastRows = [&](const LinearPlan &plan, const Outcome &out, const std::string &name) {
      const uint32_t chunk = plan.workload().rows;
      for (const uint32_t rows : {1u, 4u}) {
        const LinearPlan part = Linear::plan(workload(rows), plan.configuration(), FloatOutput::BFloat16);
        const auto last = [&](const std::vector<float> &values, uint32_t width) {
          const auto end = values.begin() + uint64_t{chunk} * width;
          return storageRows(std::vector<float>(end - uint64_t{rows} * width, end), width, rows, part.storageRows());
        };
        const std::string own = name + ", its last " + std::to_string(rows);
        const Outcome alone =
            run(backend, linear, part, p, nullptr, last(x, K), last(auxiliary, columns), kPoisonNaN, covered, own);
        if (!sameRows(alone.output, 0, out.output, chunk - rows, rows, columns)) fail(own + ": differ from the chunk's");
      }
    };
    std::vector<uint16_t> tileOutput;  // the first chunk's output on the prefill tile
    for (const uint32_t chunk : kChunks) {
      const LinearWorkload w = workload(chunk);
      const std::string name = label + " " + std::to_string(chunk) + " rows";
      const LinearPlan tiles = Linear::plan(w, kTiles, FloatOutput::BFloat16);
      const Outcome whole =
          run(backend, linear, tiles, p, nullptr, storageRows(x, K, chunk, storage), aux, kPoisonNaN, covered, name);
      checkValues(whole, within(dots, true), {}, aux, w, chunk, covered, name);
      lastRows(tiles, whole, name);
      if (!std::all_of(whole.output.begin() + uint64_t{tiles.storageRows()} * columns, whole.output.end(),
                       [](uint16_t v) { return v == kUnwritten; }))
        fail(name + ": row groups write rows past the plan's storage");
      if (tileOutput.empty()) tileOutput = whole.output;
      if (!sameRows(whole.output, 0, tileOutput, 0, chunk, columns)) fail(name + ": a row changes with its chunk's row groups");
      // A plain chunk's fp32 instance writes the sums its bf16 instance rounds (the sums a LoRA update's tile adds
      // to, LinearPlan::sums).
      if (epilogue == LinearEpilogue::None)
        floatOutput(backend, linear, Linear::plan(w, kTiles, FloatOutput::Float32), p, storageRows(x, K, chunk, storage),
                    whole, within(dots, true), covered, name);
    }
    // One short row group, one whole one and two short ones, and the first chunk in short ones alone.
    DeviceCapabilities manyCores;
    manyCores.appleGpuFamily = 9;
    manyCores.gpuCoreCount = 80;
    const Linear shortGroups(manyCores, Int8Activations::Off, StepKind::Prefill);
    if (prefillWholeGroups(shortGroups.calibration(), kChunks[0], covered) != 0)
      fail(label + ": an 80-core Apple9 runs whole row groups over few columns");
    for (const auto &[groups, rows] : {std::pair{&linear, 8u}, {&linear, 40u}, {&linear, 57u}, {&shortGroups, kChunks[0]}}) {
      const LinearPlan plan = Linear::plan(workload(rows), kTiles, FloatOutput::BFloat16);
      const std::string name = label + " " + std::to_string(rows) + " rows" + (groups == &linear ? "" : " in short groups");
      const Outcome out = run(backend, *groups, plan, p, nullptr, storageRows(x, K, rows, plan.storageRows()),
                              std::vector<uint16_t>(aux.begin(), aux.begin() + uint64_t{plan.storageRows()} * columns),
                              kPoisonNaN, covered, name);
      if (!sameRows(out.output, 0, tileOutput, 0, rows, columns)) fail(name + ": a row changes with its chunk's row groups");
    }
    // Where a format stores 8 bits a weight or more, the chunks on the stage their simdgroups share, as a GPU runs them
    // whose memory the weights outrun.
    if (std::ranges::any_of(parts, [](const Tensor *t) { return quant_wide_format(t->segment.formatId); })) {
      DeviceCapabilities slowMemory;
      slowMemory.appleGpuFamily = 11;
      slowMemory.gpuCoreCount = 1;
      slowMemory.memoryBytesPerSecond = 1'000'000'000;
      const Linear shared(slowMemory, Int8Activations::Off, StepKind::Prefill);
      for (const uint32_t chunk : kChunks) {
        const LinearWorkload w = workload(chunk);
        const std::string name = label + " " + std::to_string(chunk) + " rows on the shared stage";
        const Outcome out = run(backend, shared, Linear::plan(w, kTiles, FloatOutput::BFloat16), p, nullptr,
                                storageRows(x, K, chunk, storage), aux, kPoisonNaN, covered, name);
        if (!std::ranges::any_of(out.pipelines, [](const std::string &s) { return s.starts_with("gguf_prefill_shared_"); }))
          fail(name + ": no dispatch runs there");
        if (!sameRows(out.output, 0, tileOutput, 0, chunk, columns)) fail(name + ": a row changes with its stage");
        if (epilogue == LinearEpilogue::None)
          floatOutput(backend, shared, Linear::plan(w, kTiles, FloatOutput::Float32), p, storageRows(x, K, chunk, storage), out,
                      within(dots, true), covered, name);
      }
    }
    const bool fine = linear.calibration().projection.fineStagedRows;
    for (const uint32_t rows : {8u, 16u, 24u, 32u, 33u, 40u, 48u, 56u, 57u, 64u, 65u, 72u, 80u, 96u, 97u, 112u, 120u,
                                128u, 129u, 144u, 160u, 168u, 192u})
      for (const uint32_t splits : {1u, splitChunk, 8u}) {
        if (splits == 8 && (rows <= 32 || !stagedTakesSplits(K, 8)))
          continue;
        if (rows > (fine ? kMaximumFineStagedRows : kMaximumStagedRows)) continue;
        const LinearWorkload chunk{{columns, K}, rows, epilogue};
        const LinearPlan plan =
            Linear::plan(chunk, config(linear, LinearTile::GgufStaged, splits), FloatOutput::BFloat16);
        const std::string name = label + " chunk of " + std::to_string(rows) + " rows S=" + std::to_string(splits);
        const std::vector<uint16_t> chunkAux(aux.begin(), aux.begin() + uint64_t{plan.storageRows()} * columns);
        const Outcome out = run(backend, linear, plan, p, nullptr, storageRows(x, K, rows, plan.storageRows()),
                                chunkAux, kPoisonNaN, covered, name);
        checkValues(out, within(dots, true), {}, chunkAux, chunk, rows, covered, name);
        lastRows(plan, out, name);
        if (splits == 1 && !sameRows(out.output, 0, tileOutput, 0, rows, columns))
          fail(name + ": differs from the prefill tile");
        // A fused chunk runs its segments in one dispatch up to one tile's rows and in one each on the row groups
        // past them, each segment's columns bitwise its own chunk's at the same split.
        if (parts.size() > 1) {
          const size_t dispatches = plan.rowGroups() == 1 ? 1 : parts.size();
          if (out.pipelines.size() != dispatches)
            fail(name + ": ran " + std::to_string(out.pipelines.size()) + " dispatches, not " +
                 std::to_string(dispatches));
          uint32_t offset = 0;
          for (const Tensor *t : parts) {
            const LinearWorkload alone{{t->N, K}, rows, epilogue};
            const LinearPlan own = Linear::plan(alone, config(linear, LinearTile::GgufStaged, splits),
                                                FloatOutput::BFloat16);
            const Outcome segment = run(backend, linear, own, projection({t}, t->N), nullptr,
                                        storageRows(x, K, rows, own.storageRows()), chunkAux, kPoisonNaN, t->N,
                                        name + " " + fmtName(t->format) + " alone");
            for (uint32_t r = 0; r < rows; ++r)
              if (!std::equal(segment.output.begin() + uint64_t{r} * t->N,
                              segment.output.begin() + uint64_t{r + 1} * t->N,
                              out.output.begin() + uint64_t{r} * columns + offset))
                fail(name + ": " + fmtName(t->format) + "'s columns differ from its own chunk's");
            offset += t->N;
          }
        }
      }
  };
  for (size_t i = 0; i < formats.size(); ++i) {
    if (!testedFormat(formats[i])) continue;
    const Tensor w = tensor(backend, formats[i], 1024, K);
    const Projection p = projection({&w}, w.N);
    for (const LinearEpilogue e : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate}) {
      if (leftToPlainRun(backend, w.format, e))
        std::cout << "  " << fmtName(w.format) << ' ' << epilogueName(e) << " left to the run without shader validation\n";
      else
        chunks(p, {&w}, e, fmtName(w.format));
    }
    // A gate/up pair of a decode tile's rows as one plan: a gate pass into the gate scratch, then the up pass over it.
    const Tensor g = tensor(backend, formats[(i + 3) % formats.size()], w.N, K);
    const Projection gate = projection({&g}, g.N);
    for (const uint32_t rows : {40u, 57u}) {
      const LinearWorkload pair{{w.N, K}, rows, LinearEpilogue::GateUp};
      const LinearPlan plan = Linear::plan(pair, kTiles, FloatOutput::BFloat16);
      const uint32_t storage = plan.storageRows();
      const std::vector<float> x = activations(Inputs::Dense, storage, K);
      const std::vector<uint16_t> aux = storageRows(residuals(storage, w.N), w.N, rows, storage);
      const std::string label = std::string(fmtName(w.format)) + " gate/up of " + std::to_string(rows) + " rows";
      const Outcome out =
          run(backend, linear, plan, p, &gate, storageRows(x, K, rows, storage), aux, kPoisonNaN, w.N, label);
      checkValues(out, within(products({&w}, w.N, x, rows), true), within(products({&g}, w.N, x, rows), true), aux,
                  pair, rows, w.N, label);
    }
    const Tensor b = tensor(backend, formats[(i + 3) % formats.size()], 256, K),
                 c = tensor(backend, formats[(i + 5) % formats.size()], 256, K);
    const std::vector<const Tensor *> parts{&w, &b, &c};
    chunks(projection(parts, segmentColumns(parts) + kPadding), parts, LinearEpilogue::None,
           std::string(fmtName(w.format)) + "|" + fmtName(b.format) + "|" + fmtName(c.format));
  }
  section("prefill: " + coveredCount(formats) + " formats, K " + std::to_string(K) +
          ", plain/residual/gate-up/up-with-gate and fused segments, the prefill tile over 200-, 168- and 136-row chunks and "
          "chunks of 8-" +
          std::to_string(linear.calibration().projection.fineStagedRows ? kMaximumFineStagedRows : kMaximumStagedRows) +
          " rows (S 1 and " + std::to_string(splitChunk) + (stagedTakesSplits(K, 8) ? ", and 8 past 32 rows" : "") +
          ") within fp64, equal to the prefill tile unsplit, whose rows no row group changes; a fused chunk in one "
          "dispatch up to one row group, bitwise its segments' own; a chunk's last rows alone bitwise the chunk's");
}

// ---------------------------------------------------------------- int8 decode
// Rotated PQ2_0 projections in int8 activations (LinearConfig::decodeInt8, which selection takes on plans of
// ProjectionCalibration::decodeInt8FromRows rows or more): gguf_rotate_int8 codes each rotation block of the rotated
// input by the int8-activation rule (kernels/common/int8_activations.h; LinearNumerics.hpp's int8Block), and the int8
// tiles (gguf_decode_int8_*) multiply the codes by the weights' codes exactly and fold each PQ2_0 block's int32 sum
// into fp32 as acc * d * s. Every output lies within the rounding of that fold's fp32 arithmetic of the exact sum
// (int8Products, int8Bound), through each epilogue, and the fp32 destination, which rounds to the bf16 run bit for
// bit, takes a code, a scale or a block that is another's, or rounded another way, past it. The inputs' rotation
// blocks take maxima of 2^-3 to 2^3 by row and block, a block of every third row codes two halves by rounding them to
// even (int8Inputs), and the rotated scratch starts NaN, as the padding rows the rotation leaves are then read.
// Single tensors at one to four lanes (one on the 16-row tile: the int8 tiles hold 16 or 32 rows), every K split that
// keeps whole PQ2_0 blocks, both walks; the first lane's rows equal a one-lane projection of them bitwise, and a
// gate/up pair in one pass the two passes; three fused segments; the production plans on [8192, 5120] and
// [5120, 17408] where they take int8 activations, up to a decode step's most rows, which they never take over
// unrotated weights. A NaN or an infinity in a later block of a row's inputs leaves that row's outputs alone not
// finite, on the int8 tiles as on the bf16 tiles. The int8 plans run where the device's row takes int8 activations.

// The bf16 rotated rows H (D x) / 32 the int8 rows quantize (gguf_rotate's, which gguf-rotation checks).
std::vector<float> rotatedRows(const std::vector<float> &x, uint32_t rows, uint32_t K,
                               const std::vector<int8_t> &signs) {
  std::vector<float> out(uint64_t{rows} * K);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t b = 0; b < K; b += GGUF_ROTATION_BLOCK) {
      float *v = out.data() + uint64_t{r} * K + b;
      for (uint32_t i = 0; i < GGUF_ROTATION_BLOCK; ++i) v[i] = x[uint64_t{r} * K + b + i] * float(signs[b + i]);
      rotationButterflies(v);
      for (uint32_t i = 0; i < GGUF_ROTATION_BLOCK; ++i) v[i] = bf16(v[i] * kRotationScale);
    }
  return out;
}
// bf16 inputs of `rows` rows of K inputs whose rotation block b of row r is dense at 2^((r + 3b) mod 7 - 3), so that
// a scale taken from another block shows, but for block (r / 3) mod (K / 1024) of every third row r, which rotates
// to 63.5 at one input and to 0.25 and -0.25 at two (the inputs D (H y) / 32 of that y are bf16 values and its
// butterflies exact): codes 127, 0 and 0, the halves rounded to even.
std::vector<float> int8Inputs(uint32_t rows, uint32_t K, const std::vector<int8_t> &signs) {
  std::vector<float> x = activations(Inputs::Dense, rows, K);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t k = 0; k < K; ++k)
      x[uint64_t{r} * K + k] = std::ldexp(x[uint64_t{r} * K + k], int((r + 3 * (k / GGUF_ROTATION_BLOCK)) % 7) - 3);
  std::vector<double> y(GGUF_ROTATION_BLOCK);
  for (uint32_t r = 0; r < rows; r += 3) {
    const uint32_t first = (r / 3) % (K / GGUF_ROTATION_BLOCK) * GGUF_ROTATION_BLOCK;
    std::fill(y.begin(), y.end(), 0.0);
    y[9] = 63.5, y[300] = 0.25, y[777] = -0.25;
    rotationButterflies(y.data());
    for (uint32_t i = 0; i < GGUF_ROTATION_BLOCK; ++i) {
      const double v = y[i] / 32 * signs[first + i];
      if (double(bf16(v)) != v) throw std::logic_error("an int8 tie input is no bf16 value");
      x[uint64_t{r} * K + first + i] = float(v);
    }
  }
  return x;
}
// The int8 tiles' outputs, exactly: the rotated rows' blocks coded by the int8-activation rule, as gguf_rotate_int8
// codes them, and output (r, c) the sum over the row's PQ2_0 blocks of acc * d * s (acc the block's sum of the codes
// times the weights' codes - 1, d its scale, s the row block's), in fp64, where each block's term is exact; and
// sum_b |acc d s|, the magnitude their fp32 arithmetic rounds within.
struct Int8Products {
  std::vector<double> value, magnitude;
};
Int8Products int8Products(const std::vector<const Tensor *> &parts, uint32_t columns, const std::vector<float> &x,
                          uint32_t rows, const std::vector<int8_t> &signs) {
  const uint32_t K = parts.front()->K, blocks = K / GGUF_ROTATION_BLOCK, unit = 32 * kQuantFormats[PQ20].meta_groups;
  const std::vector<float> rotated = rotatedRows(x, rows, K, signs);
  std::vector<float> codes(rotated.size()), scales(uint64_t{rows} * blocks);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t b = 0; b < blocks; ++b) {
      const float *v = rotated.data() + uint64_t{r} * K + b * GGUF_ROTATION_BLOCK;
      float largest = 0;
      for (uint32_t i = 0; i < GGUF_ROTATION_BLOCK; ++i) largest = std::max(largest, std::fabs(v[i]));
      const test::Int8Block block = test::int8Block(largest);
      scales[uint64_t{r} * blocks + b] = block.scale;
      for (uint32_t i = 0; i < GGUF_ROTATION_BLOCK; ++i)
        codes[uint64_t{r} * K + b * GGUF_ROTATION_BLOCK + i] = float(test::int8Code(v[i], block));
    }
  Int8Products out{std::vector<double>(uint64_t{rows} * columns), std::vector<double>(uint64_t{rows} * columns)};
  double *value = out.value.data(), *magnitude = out.magnitude.data();
  const float *code = codes.data(), *scale = scales.data();
  uint32_t offset = 0;
  for (const Tensor *t : parts) {
    const Fmt f = t->format;
    const uint8_t *native = t->native.data();
    const uint32_t at = offset;
    dispatch_apply(t->N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
      std::vector<float> w(K);
      rowValues(f, native + n * rowBytes(f, K), K, w.data());
      for (uint32_t r = 0; r < rows; ++r) {
        double sum = 0, size = 0;
        for (uint32_t k0 = 0; k0 < K; k0 += unit) {
          // d * acc, exactly: the weights are d (q - 1), the codes integers.
          double block = 0;
          for (uint32_t k = k0; k < k0 + unit; ++k) block += double(code[uint64_t{r} * K + k]) * w[k];
          const double term = block * scale[uint64_t{r} * blocks + k0 / GGUF_ROTATION_BLOCK];
          sum += term;
          size += std::fabs(term);
        }
        value[uint64_t{r} * columns + at + n] = sum;
        magnitude[uint64_t{r} * columns + at + n] = size;
      }
    });
    offset += t->N;
  }
  return out;
}
// The int8 tiles' interval of each output over K inputs in `splits` partitions: the exact sum within
// (K / 128 + splits + 2) roundings of u = 2^-24 of sum_b |acc d s|, which bounds every partial sum: d * s and each
// block's fma round once, and the partitions' partials add in fp32.
Want int8Bound(const Int8Products &p, uint32_t K, uint32_t splits) {
  const double n = K / (32.0 * kQuantFormats[PQ20].meta_groups) + splits + 2, e = n * 0x1p-24 / (1 - n * 0x1p-24);
  return [&p, e](uint64_t i) { return Interval{p.value[i] - e * p.magnitude[i], p.value[i] + e * p.magnitude[i]}; };
}

void decodeInt8(MetalBackend &backend, const Linear &linear) {
  const bool int8Tiles = linear.calibration().projection.decodeInt8FromRows != kNever;
  uint32_t ran = 0, production = 0;
  // A rotated projection of `parts` and its sign buffer.
  const auto rotatedProjection = [&](const std::vector<const Tensor *> &parts, uint32_t columns,
                                     const MetalBuffer &signs) {
    Projection p = projection(parts, columns);
    p.rotation.signs = signs;
    return p;
  };
  const auto signsOf = [&](uint32_t K, std::vector<int8_t> &signs) {
    signs.resize(K);
    for (int8_t &s : signs) s = rng() & 1 ? 1 : -1;
    MetalBuffer buffer = test::sharedBuffer(backend, K);
    std::memcpy(buffer.contents(), signs.data(), K);
    return buffer;
  };
  // run() of an int8 plan, which must dispatch an int8 tile.
  const auto runInt8 = [&](const LinearPlan &plan, const Projection &p, const Projection *gate,
                           const std::vector<uint16_t> &x, const std::vector<uint16_t> &aux, uint32_t poison,
                           uint32_t covered, const std::string &label) {
    const Outcome out = run(backend, linear, plan, p, gate, x, aux, poison, covered, label);
    if (std::none_of(out.pipelines.begin(), out.pipelines.end(),
                     [](const std::string &name) { return name.starts_with("gguf_decode_int8_"); }))
      fail(label + ": runs no int8 tile");
    ++ran;
    return out;
  };
  // Single tensors [512, 3072] (96 steps: partitions of 96 down to 12 steps, walks that wrap past their ends).
  if (int8Tiles) {
    constexpr uint32_t N = 512, K = 3072, columns = N + kPadding;
    std::vector<int8_t> signs;
    const MetalBuffer signBuffer = signsOf(K, signs);
    const Tensor up = tensor(backend, PQ20, N, K), gateTensor = tensor(backend, PQ20, N, K);
    const Projection p = rotatedProjection({&up}, columns, signBuffer),
                     gate = rotatedProjection({&gateTensor}, columns, signBuffer);
    const std::vector<float> x = int8Inputs(kMaximumRows, K, signs);
    const std::vector<float> residual = residuals(kMaximumRows, columns);
    const Int8Products d = int8Products({&up}, columns, x, kMaximumRows, signs),
                       g = int8Products({&gateTensor}, columns, x, kMaximumRows, signs);
    for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp}) {
      const Projection *gated = epilogue == LinearEpilogue::GateUp ? &gate : nullptr;
      for (const uint32_t splits : kSplits) {
        if (!decodeInt8TakesSplits(K, splits)) continue;
        for (const bool spread : {false, true}) {
          std::vector<uint16_t> oneLane;
          for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes) {
            const LinearWorkload w = decode({columns, K}, lanes, epilogue);
            // One lane on the 16-row tile: the int8 tiles hold 16 or 32 rows.
            LinearConfig c{.tile = LinearTile::GgufStaged, .splits = splits, .spread = spread,
                           .sixteenRows = lanes == 1, .decodeInt8 = true};
            const LinearPlan plan = Linear::plan(w, c, FloatOutput::BFloat16);
            const uint32_t storage = plan.storageRows();
            const std::vector<uint16_t> rows = storageRows(x, K, w.rows, storage),
                                        aux = storageRows(residual, columns, w.rows, storage);
            const std::string label = std::string("int8 pq2_0 ") + epilogueName(epilogue) + " lanes " +
                                      std::to_string(lanes) + " S" + std::to_string(splits) + (spread ? " spread" : "");
            const Outcome out = runInt8(plan, p, gated, rows, aux, kPoisonNaN, N, label);
            checkValues(out, int8Bound(d, K, splits), int8Bound(g, K, splits), aux, w, w.rows, N, label);
            if (lanes == 1) oneLane = out.output;
            if (!sameRows(out.output, 0, oneLane, 0, kLaneRows, columns))
              fail(label + ": the first lane differs from one lane alone");
            if (epilogue == LinearEpilogue::GateUp) {
              c.oneGateUpPass = true;
              const Outcome pair = runInt8(Linear::plan(w, c, FloatOutput::BFloat16), p, &gate, rows, aux,
                                           kPoisonFinite, N, label + " one pass");
              if (!sameRows(pair.output, 0, out.output, 0, w.rows, columns))
                fail(label + ": one pass differs from two");
            }
            if (epilogue == LinearEpilogue::None) {
              floatOutput(backend, linear, Linear::plan(w, c, FloatOutput::Float32), p, rows, out,
                          int8Bound(d, K, splits), N, label);
              ++ran;
            }
          }
        }
      }
    }
  }
  // Three fused segments [256 + 256 + 512, 3072], at every lane count, unsplit and in 8 spread partitions.
  if (int8Tiles) {
    constexpr uint32_t K = 3072;
    std::vector<int8_t> signs;
    const MetalBuffer signBuffer = signsOf(K, signs);
    const Tensor a = tensor(backend, PQ20, 256, K), b = tensor(backend, PQ20, 256, K),
                 c3 = tensor(backend, PQ20, 512, K);
    const std::vector<const Tensor *> parts{&a, &b, &c3};
    const uint32_t covered = segmentColumns(parts), columns = covered + kPadding;
    const Projection p = rotatedProjection(parts, columns, signBuffer);
    const std::vector<float> x = int8Inputs(kMaximumRows, K, signs);
    const Int8Products d = int8Products(parts, columns, x, kMaximumRows, signs);
    for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes)
      for (const auto [splits, spread] : {std::pair{1u, false}, std::pair{8u, true}}) {
        const LinearWorkload w = decode({columns, K}, lanes, LinearEpilogue::None);
        const LinearConfig c{.tile = LinearTile::GgufStaged, .splits = splits, .spread = spread,
                             .sixteenRows = lanes == 1, .decodeInt8 = true};
        const LinearPlan plan = Linear::plan(w, c, FloatOutput::BFloat16);
        const std::string label = "int8 fused lanes " + std::to_string(lanes) + " S" + std::to_string(splits);
        const Outcome out =
            runInt8(plan, p, nullptr, storageRows(x, K, w.rows, plan.storageRows()), {}, kPoisonNaN, covered, label);
        checkValues(out, int8Bound(d, K, splits), {}, {}, w, w.rows, covered, label);
      }
  }
  // The production plans: Bonsai's GDN input and down shapes, those of them in int8 activations.
  for (const auto [N, K, epilogue] : {std::tuple{8192u, 5120u, LinearEpilogue::None},
                                      std::tuple{5120u, 17408u, LinearEpilogue::Residual}}) {
    std::vector<int8_t> signs;
    const MetalBuffer signBuffer = signsOf(K, signs);
    const Tensor t = tensor(backend, PQ20, N, K);
    const Projection p = rotatedProjection({&t}, N, signBuffer), plain = projection({&t}, N);
    const std::vector<float> x = int8Inputs(SPLASH_MAXIMUM_STEP_ROWS, K, signs);
    const std::vector<float> residual = residuals(SPLASH_MAXIMUM_STEP_ROWS, N);
    const Int8Products d = int8Tiles ? int8Products({&t}, N, x, SPLASH_MAXIMUM_STEP_ROWS, signs) : Int8Products{};
    // A decode step's production plans of 8 to 128 rows, then of 136 and of a step's most, 512: in int8 activations
    // from the device's decodeInt8FromRows (16), past the int8 tiles' 32 rows in row groups of them (int8RowGroups),
    // past the staged tile's 128 on its configuration of 128 (five groups, the last part padding, and sixteen).
    const Linear steps(backend.capabilities(), Int8Activations::On, StepKind::Decode);
    std::vector<uint32_t> laneCounts(kMaximumStagedRows / kLaneRows);
    std::iota(laneCounts.begin(), laneCounts.end(), 1u);
    laneCounts.insert(laneCounts.end(), {kMaximumStagedRows / kLaneRows + 1, SPLASH_MAXIMUM_STEP_ROWS / kLaneRows});
    for (const uint32_t lanes : laneCounts) {
      const LinearWorkload w = decode({N, K}, lanes, epilogue);
      if (steps.plan(w, plain).configuration().decodeInt8)
        fail("an unrotated PQ2_0 projection takes int8 activations");
      const LinearPlan plan = steps.plan(w, p);
      const LinearConfig c = plan.configuration();
      if (int8Tiles && w.rows >= steps.calibration().projection.decodeInt8FromRows && !c.decodeInt8)
        fail("a rotated PQ2_0 production plan of " + std::to_string(w.rows) + " rows keeps bf16 activations");
      if (!c.decodeInt8) continue;
      const std::string label = "int8 production " + std::to_string(N) + "x" + std::to_string(K) + " lanes " +
                                std::to_string(lanes) + " S" + std::to_string(c.splits);
      if (!int8Tiles) {
        fail(label + ": a device row of no int8 activations took them");
        continue;
      }
      const uint32_t storage = plan.storageRows();
      const std::vector<uint16_t> aux = storageRows(residual, N, w.rows, storage);
      const Outcome out = runInt8(plan, p, nullptr, storageRows(x, K, w.rows, storage), aux, kPoisonNaN, N, label);
      checkValues(out, int8Bound(d, K, c.splits), {}, aux, w, w.rows, N, label);
      // A row group's rows are the bits of the same rows on one tile at the plan's splits: the last 16 rows alone.
      if (w.rows > kMaximumInt8Rows) {
        const LinearWorkload lastWorkload{w.matrix, 16, epilogue};
        const LinearPlan last = Linear::plan(lastWorkload, c, FloatOutput::BFloat16);
        const auto tail = [&](const std::vector<float> &values, uint32_t width) {
          const auto end = values.begin() + uint64_t{w.rows} * width;
          return storageRows(std::vector<float>(end - 16u * width, end), width, 16, last.storageRows());
        };
        const Outcome alone = runInt8(last, p, nullptr, tail(x, K), tail(residual, N), kPoisonNaN, N, label + " last 16");
        if (!sameRows(alone.output, 0, out.output, w.rows - 16, 16, N)) fail(label + ": its last 16 rows differ alone");
      }
      ++production;
    }
  }
  if (!int8Tiles) {
    section("int8 decode (PQ2_0): int8 plans not run (the device row takes none), none among the production plans");
    return;
  }
  // A NaN in one row's inputs and an infinity in another lane's, in blocks past the first, leave those rows' outputs
  // not finite, on the int8 tiles (kernels/common/int8_activations.h) as on the bf16 tiles, and every other row's as
  // they were.
  {
    constexpr uint32_t N = 512, K = 3072, kNaNRow = 3, kInfiniteRow = 18;
    std::vector<int8_t> signs;
    const MetalBuffer signBuffer = signsOf(K, signs);
    const Tensor t = tensor(backend, PQ20, N, K);
    const Projection p = rotatedProjection({&t}, N, signBuffer);
    const LinearWorkload w = decode({N, K}, kMaximumLanes, LinearEpilogue::Residual);
    const std::vector<float> x = activations(Inputs::Dense, w.rows, K), residual = residuals(w.rows, N);
    std::vector<float> poisoned = x;
    poisoned[uint64_t{kNaNRow} * K + 2 * GGUF_ROTATION_BLOCK + 5] = std::numeric_limits<float>::quiet_NaN();
    poisoned[uint64_t{kInfiniteRow} * K + GGUF_ROTATION_BLOCK + 700] = std::numeric_limits<float>::infinity();
    for (const bool int8 : {true, false}) {
      const LinearPlan plan =
          Linear::plan(w, {.tile = LinearTile::GgufStaged, .decodeInt8 = int8}, FloatOutput::BFloat16);
      const uint32_t storage = plan.storageRows();
      const std::vector<uint16_t> aux = storageRows(residual, N, w.rows, storage);
      const std::string label = std::string(int8 ? "int8" : "bf16") + " tiles, non-finite inputs";
      const Outcome clean =
          run(backend, linear, plan, p, nullptr, storageRows(x, K, w.rows, storage), aux, kPoisonNaN, N, label);
      const Outcome hit =
          run(backend, linear, plan, p, nullptr, storageRows(poisoned, K, w.rows, storage), aux, kPoisonNaN, N, label);
      for (uint32_t r = 0; r < w.rows; ++r) {
        const auto row = [&](const Outcome &o) { return std::span(o.output).subspan(uint64_t{r} * N, N); };
        const bool bad = r == kNaNRow || r == kInfiniteRow;
        if (bad ? !std::ranges::none_of(row(hit), [](uint16_t v) { return std::isfinite(bf16ToFloat(v)); })
                : !std::ranges::equal(row(hit), row(clean)))
          fail(label + ": row " + std::to_string(r) + (bad ? " has finite outputs" : " changed"));
      }
    }
  }
  section("int8 decode (PQ2_0): " + std::to_string(ran) +
          " plans (single, gate/up in one and two passes, residual, fp32, fused; 1-4 lanes, every split, both "
          "walks), "
          "every value within the fp32 rounding of the exact int8 products, lanes and pass modes bitwise, fp32 "
          "rounding to bf16's; " + std::to_string(production) + " production plans in int8 activations within it; a "
          "non-finite input leaves its row alone not finite");
}

// ---------------------------------------------------------------- int8 activations
// The int8 activations (LinearInput::Int8) as the quantizer writes them (Int8Rows): each input's code by the
// int8-activation rule (test::int8Block) at its byte (gguf_int8_rows_position), each 64-input group's scale and scale
// times its codes' sum, bit for bit, the NaN bits 0x7fc00000 for a group of a NaN or an infinity, and nothing past the
// chunk's rows: 5 rows of 19 groups (the quantizer's threadgroups take 16 and 3 of them over 4 rows and 1) in storage of
// 8, group g of row r drawn at 2^((r + 3g) mod 7 - 3), so that a code or scale of another group shows, beside a group of
// zeros, one below 2^-100 (zeros, scale 0), one whose halves round to even and one of an outlier.
void int8Activations(MetalBackend &backend) {
  constexpr uint32_t K = 1216, kRows = 5, kStorage = 8, kGroups = K / GGUF_PREFILL_INT8_GROUP;
  constexpr uint32_t kNaNBits = 0x7fc00000u;
  std::vector<float> x = activations(Inputs::Dense, kRows, K);
  for (uint32_t i = 0; i < x.size(); ++i)
    x[i] = bf16ToFloat(floatToBf16(std::ldexp(x[i], int((i / K + 3 * (i % K / 64)) % 7) - 3)));
  const auto group = [&](uint32_t r, uint32_t g) { return x.data() + r * K + g * GGUF_PREFILL_INT8_GROUP; };
  std::fill_n(group(0, 1), GGUF_PREFILL_INT8_GROUP, 0.0f);
  for (float *v = group(1, 2); v != group(1, 3); ++v) *v = bf16ToFloat(floatToBf16(std::ldexp(*v, -100)));
  std::copy_n(std::array{127.0f, 0.5f, 1.5f, -2.5f}.data(), 4, group(2, 3));
  group(2, 0)[7] = 1000.0f;
  group(3, 3)[5] = std::numeric_limits<float>::quiet_NaN();
  group(4, 8)[40] = std::numeric_limits<float>::infinity();
  const Guarded input = bfloats(backend, storageRows(x, K, kRows, kRows)),
                codes(backend, gguf_prefill_int8_table_bytes(K, kStorage), kGuardByte),
                scales(backend, gguf_prefill_int8_scale_bytes(K, kStorage), kGuardByte);
  CommandGraph graph;
  addGgufPrefillInt8Quantize(graph, input.view, codes.view, scales.view, K, kRows, kStorage);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *code = static_cast<const int8_t *>(codes.view.contents());
  const auto *scale = static_cast<const uint32_t *>(scales.view.contents());
  uint32_t wrong = 0;
  for (uint32_t r = 0; r < kRows; ++r)
    for (uint32_t g = 0; g < kGroups; ++g) {
      const float *in = group(r, g);
      const uint32_t *bits = scale + 2 * (g * kStorage + r);
      if (!std::all_of(in, in + GGUF_PREFILL_INT8_GROUP, [](float v) { return std::isfinite(v); })) {
        wrong += bits[0] != kNaNBits || bits[1] != kNaNBits;
        continue;
      }
      float largest = 0;
      for (uint32_t k = 0; k < GGUF_PREFILL_INT8_GROUP; ++k) largest = std::max(largest, std::fabs(in[k]));
      const test::Int8Block block = test::int8Block(largest);
      int sum = 0;
      for (uint32_t k = 0; k < GGUF_PREFILL_INT8_GROUP; ++k) {
        const int q = test::int8Code(in[k], block);
        sum += q;
        wrong += code[r * K + g * GGUF_PREFILL_INT8_GROUP + gguf_int8_rows_position(k)] != q;
      }
      wrong += bits[0] != std::bit_cast<uint32_t>(block.scale) ||
               bits[1] != std::bit_cast<uint32_t>(block.scale * float(sum));
    }
  const auto untouched = [](const void *from, uint64_t bytes) {
    const auto *at = static_cast<const uint8_t *>(from);
    return std::all_of(at, at + bytes, [](uint8_t b) { return b == kGuardByte; });
  };
  bool kept = codes.intact() && scales.intact() && untouched(code + kRows * K, (kStorage - kRows) * K);
  for (uint32_t g = 0; g < kGroups; ++g) kept &= untouched(scale + 2 * (g * kStorage + kRows), (kStorage - kRows) * 8);
  if (wrong) fail("int8 activations: " + std::to_string(wrong) + " codes or scales differ from the rule's");
  if (!kept) fail("int8 activations: written past the chunk's rows");
  if (glimmerWalks) {
    constexpr uint32_t storage = prefillStorageRows(kRows);
    const Guarded packed(backend, gguf_prefill_int8_table_bytes(K, storage), kGuardByte),
                  meta(backend, gguf_prefill_int8_scale_bytes(K, storage), kGuardByte);
    CommandGraph transpose;
    addGgufPrefillInt8Quantize(transpose, input.view, packed.view, meta.view, K, kRows, storage, Int8Order::Packed);
    static_cast<void>(backend.submitCommandAsync(transpose.dispatches()).wait());
    const auto *bytes = static_cast<const int8_t *>(packed.view.contents());
    const auto *fields = static_cast<const uint32_t *>(meta.view.contents());
    for (uint32_t r = 0; r < storage; ++r)
      for (uint32_t g = 0; g < kGroups; ++g) {
        const uint32_t row = 4 * (r % 8) + r / 8, index = g * 64 + row;
        const uint32_t bits = r < kRows ? scale[2 * (g * kStorage + r)] : 0;
        if (fields[index] != bits) fail("packed activation scale or NaN marker differs");
        if (bits == kNaNBits) continue;
        for (uint32_t k = 0; k < 64; ++k) {
          const int8_t q = r < kRows ? code[r * K + g * 64 + gguf_int8_rows_position(k)] : 0;
          if (bytes[4 * (512 * g + 32 * (k / 4) + row) + k % 4] != q) fail("packed activation code differs");
        }
      }
    if (!packed.intact() || !meta.intact()) fail("packed int8 quantizer wrote past storage");
    // The nibble order: word 8h + 4u + x of a group's tile the inputs 32h + {4x + 2u, 16 + 4x + 2u, 4x + 2u + 1,
    // 17 + 4x + 2u}, and the scale words' second half each row's two 32-input code sums as int16.
    const Guarded nibbles(backend, gguf_prefill_int8_table_bytes(K, storage), kGuardByte),
                  sums(backend, gguf_prefill_int8_scale_bytes(K, storage), kGuardByte);
    CommandGraph nibble;
    addGgufPrefillInt8Quantize(nibble, input.view, nibbles.view, sums.view, K, kRows, storage, Int8Order::Nibble);
    static_cast<void>(backend.submitCommandAsync(nibble.dispatches()).wait());
    const auto *nb = static_cast<const int8_t *>(nibbles.view.contents());
    const auto *ns = static_cast<const uint32_t *>(sums.view.contents());
    for (uint32_t r = 0; r < storage; ++r)
      for (uint32_t g = 0; g < kGroups; ++g) {
        const uint32_t row = 4 * (r % 8) + r / 8, index = g * 64 + row;
        const uint32_t bits = r < kRows ? scale[2 * (g * kStorage + r)] : 0;
        if (ns[index] != bits) fail("nibble activation scale or NaN marker differs");
        if (bits == kNaNBits) continue;
        const auto at = [&](uint32_t k) -> int { return r < kRows ? code[r * K + g * 64 + gguf_int8_rows_position(k)] : 0; };
        int sum[2] = {};
        for (uint32_t k = 0; k < 64; ++k) sum[k / 32] += at(k);
        if (ns[index + 32] != ((uint32_t(sum[0]) & 0xFFFFu) | (uint32_t(sum[1]) << 16)))
          fail("nibble activation code sums differ");
        for (uint32_t w = 0; w < 16; ++w) {
          const uint32_t h = w / 8, u = w / 4 % 2, x = w % 4, first = 32 * h + 4 * x + 2 * u;
          const uint32_t inputs[4] = {first, first + 16, first + 1, first + 17};
          for (uint32_t i = 0; i < 4; ++i)
            if (nb[4 * (512 * g + 32 * w + row) + i] != at(inputs[i])) fail("nibble activation code differs");
        }
      }
    if (!nibbles.intact() || !sums.intact()) fail("nibble int8 quantizer wrote past storage");
    // The sixteens: the packed codes and scales, then each row's four 16-input code sums a group as int16.
    const Guarded sixteenCodes(backend, gguf_prefill_int8_table_bytes(K, storage), kGuardByte),
                  sixteenSums(backend, 2 * gguf_prefill_int8_scale_bytes(K, storage), kGuardByte);
    CommandGraph sixteens;
    addGgufPrefillInt8Quantize(sixteens, input.view, sixteenCodes.view, sixteenSums.view, K, kRows, storage,
                               Int8Order::Sixteens);
    static_cast<void>(backend.submitCommandAsync(sixteens.dispatches()).wait());
    const auto *s16 = static_cast<const uint32_t *>(sixteenSums.view.contents());
    if (std::memcmp(sixteenCodes.view.contents(), packed.view.contents(), gguf_prefill_int8_table_bytes(K, storage)))
      fail("sixteens activation codes differ from the packed ones");
    for (uint32_t r = 0; r < storage; ++r)
      for (uint32_t g = 0; g < kGroups; ++g) {
        const uint32_t row = 4 * (r % 8) + r / 8, index = g * 64 + row;
        const uint32_t bits = r < kRows ? scale[2 * (g * kStorage + r)] : 0;
        if (s16[index] != bits) fail("sixteens activation scale or NaN marker differs");
        if (bits == kNaNBits) continue;
        int sum[4] = {};
        for (uint32_t k = 0; k < 64; ++k)
          sum[k / 16] += r < kRows ? code[r * K + g * 64 + gguf_int8_rows_position(k)] : 0;
        const uint32_t *at = s16 + uint64_t{storage / 32} * kGroups * 64 + (r / 32 * kGroups + g) * 64 + row % 32;
        if (at[0] != ((uint32_t(sum[0]) & 0xFFFFu) | (uint32_t(sum[1]) << 16)) ||
            at[32] != ((uint32_t(sum[2]) & 0xFFFFu) | (uint32_t(sum[3]) << 16)))
          fail("sixteens activation code sums differ");
      }
    if (!sixteenCodes.intact() || !sixteenSums.intact()) fail("sixteens int8 quantizer wrote past storage");
  }
  section("int8 activations: 5 rows of K 1216 in storage of 8, each code at its byte and each group's scales bit for "
          "bit by the int8-activation rule, NaN scales for a NaN or an infinity, nothing past the rows");
}

// ---------------------------------------------------------------- int8 prefill
// LinearTile::GgufPrefillInt8 over every format it decodes (af4g64, af5g64, af8g64 and Q8_0), where the device's
// family runs it. Its outputs are the
// products of the inputs rounded to int8 per row and 64-input group (scaled by the group's largest magnitude), within
// the error of the bf16 tile's on the exact inputs, on dense inputs and on dense inputs with one input of 1000 per row
// (a model's outlier channel), which a scale per row would let zero the rest of its row. On dense inputs the RMS error
// it adds over the bf16 tile's, relative to the outputs, stays within kBound. Outputs are finite and rows past the
// chunk unwritten, at each epilogue, chunks of 224, 168, 136 and 65 rows, the last three ending inside a row tile, one
// of 600 rows whose walk ends on a partial block of row tiles, also over 5 column tiles, whose GEMM grid, 16
// threadgroups wide, ends in one past its tiles, the full budget and fused segments, of one format and of two (af4g64
// with af5g64 and with af8g64, as a mixed MLX quantization fuses them, and with Q8_0, as a safetensors target's BF16
// projections load beside its MLX ones). Every chunk writes the same bits whatever its threadgroups hold: its row tiles
// stacked, as a GPU of one core runs them, and one row tile each, as one of 1024 would (int8PrefillStack). A chunk's
// last 1 and 4 rows at their own
// height, as a prefill's last layer runs the rows something reads (Linear::plan of a chunk's rows), write the chunk's
// bits. A fused projection quantizes its rows once and runs a GEMM dispatch per format over its segments, each
// segment's columns its own projection's bit for bit, and a SwiGLU's up takes its
// gate's codes (LinearInput::Int8), bit for bit, whatever the two formats: Q8_0's tile reads the codes in the
// affine tiles' order; the pair as one gate/up plan on this tile, which has no gate pass, is refused where it is
// planned. A view of leading inputs gives its inputs repacked bit for bit. A non-finite input leaves its row's outputs
// not finite, as the bf16 tile's, and no other row's changed. Unlike the int8 decode test's exact model,
// these bounds are RMS ones against the bf16 tile's own error: this tile's per-group affine folds lie outside
// projectionBound's model of exact products accumulated in fp32.
void prefillInt8(MetalBackend &backend, const Linear &linear) {
  if (!linear.calibration().projection.prefillInt8) {
    section("int8 prefill: skipped, the family does not run it");
    return;
  }
  constexpr LinearConfig kTile{.tile = LinearTile::GgufPrefill}, kInt8{.tile = LinearTile::GgufPrefillInt8};
  // The int8 plan of a projection: Glimmer's Q2_K's takes its 16-input code sums, its lossy formats' the decode
  // scratch.
  const auto int8For = [&](const Projection &p) {
    LinearConfig config = kInt8;
    config.int8Sixteens = p.glimmerKQuantSixteens();
    config.int8Lossy = p.glimmerLossySegments();
    return config;
  };
  const auto eligible = [&](const std::vector<const Tensor *> &parts, uint32_t columns, bool mixes = false) {
    const Projection stock = projection(parts, columns);
    Projection p = stock;
    p.enableQ4KPrefill();
    if (glimmerWalks) p.enableGlimmerFormats(lossyWalks, mixes);
    // A lossy chunk runs the tile from glimmerLossyFromRowTiles row tiles, else the stock plan.
    const bool fills =
        !p.glimmerLossySegments() || glimmerLossyFills(linear.calibration(), {{p.outputSize, p.inputSize}, 2048});
    if (p.glimmerFormats() && !p.q4kCandidate() &&
        ((linear.plan(p, 2048).configuration().tile == LinearTile::GgufPrefillInt8) != fills ||
         linear.plan(p, 1, LinearEpilogue::None, nullptr, 2048).configuration() !=
             linear.plan(p, 2048).configuration() ||
         (!fills && linear.plan(p, 2048).configuration() != linear.plan(stock, 2048).configuration())))
      fail("a Glimmer walk lost the int8 plan or its compact read");
    // Production runs the tile where the chunk fills enough of its grid (q4kInt8Fills), else the stock plan: uniform
    // Q4_K, and Glimmer's of eight pairs a block alike.
    if (p.q4kCandidate() && !p.q4kPrefill() && !p.glimmerKQuant(Q4K))
      fail("Q4_K took neither the uniform schedule nor Glimmer's walk");
    if (p.q4kCandidate())
      for (const uint32_t rows : {65u, 136u, 2048u}) {
        const bool fills = q4kInt8Fills(linear.calibration(), {{p.outputSize, p.inputSize}, rows});
        const auto selected = [&](const LinearPlan &plan) {
          return fills ? plan.configuration().tile == LinearTile::GgufPrefillInt8
                       : plan.configuration() == linear.plan(stock, rows).configuration();
        };
        if (!selected(linear.plan(p, rows)) ||
            !selected(linear.plan(p, 1, LinearEpilogue::None, nullptr, rows)))
          fail("Q4_K failed the production prefill selection or compact read");
      }
    return p;
  };
  constexpr double kBound = 1e-2;
  // Glimmer's lossy formats add their weights' rounding (0.3-0.7% relative RMS on these weights) to the inputs'.
  constexpr double kLossyBound = 2e-2;
  // The tile computes the products of the rounded inputs: its error from them stays within this multiple of the bf16
  // tile's error on the exact inputs (1.01x measured, 20-core M5 Pro; at most 1.024x with Q8_0's cases, 12-core M6).
  constexpr double kRoundedBound = 1.25;
  constexpr float kOutlier = 1000;
  double worst = 0, worstRounded = 0;
  // Runs `go` on a GPU whose threadgroups stack any chunk that a stack divides, of one core, and on one that stacks
  // only 4 row tiles, of 1024, and where Apple11's walk is 16 row tiles on both with it.
  struct Shape {
    uint32_t family, cores;
  };
  const auto onEachShape = [](uint32_t rows, uint32_t K, const auto &go) {
    for (const Shape shape : {Shape{10, 1}, {10, 1024}, {11, 1}, {11, 1024}}) {
      if (shape.family == 11 && (K < 12288 || rows <= 8 * GGUF_PREFILL_INT8_ROWS)) continue;
      DeviceCapabilities device;
      device.appleGpuFamily = shape.family;
      device.gpuCoreCount = shape.cores;
      go(Linear(device, Int8Activations::On, StepKind::Prefill),
         ", family " + std::to_string(shape.family) + " of " + std::to_string(shape.cores) + " cores");
    }
  };
  // Checks the walk and the stack each GEMM dispatch of a chunk binds, the GPU's (int8PrefillWalk, int8PrefillStack),
  // and the threads it runs.
  std::map<uint32_t, uint32_t> stacked, walked;
  const auto checkShapes = [&](const Outcome &o, const Linear &shaped, uint32_t rows, uint32_t K,
                               const std::string &name) {
    for (const Int8Gemm &gemm : o.int8Gemms) {
      // Glimmer's K-quant walk runs one row tile a threadgroup; its lossy tile stacks as af8g64 (Int8Gemm::formatId).
      const bool kquant = gemm.pipeline.find("_glimmer_") != std::string::npos &&
                          !gemm.pipeline.starts_with("gguf_prefill_int8_lossy_");
      const uint32_t stack = kquant ? 1 : int8PrefillStack(shaped.calibration(), rows, gemm.columns, K, gemm.formatId),
                     walk = std::max(int8PrefillWalk(shaped.calibration(), rows, K), stack);
      if (gemm.walk != walk || gemm.stack != stack ||
          gemm.threads != (stack == 1 ? GGUF_PREFILL_INT8_SIMDGROUPS : stack) * 32)
        fail(name + ": " + gemm.pipeline + " stacks " + std::to_string(gemm.stack) + " row tiles on " +
             std::to_string(gemm.threads) + " threads and walks " + std::to_string(gemm.walk) + ", not " +
             std::to_string(stack) + " and " + std::to_string(walk));
      ++stacked[gemm.stack];
      ++walked[gemm.walk];
    }
  };
  const auto chunk = [&](const Projection &p, const std::vector<const Tensor *> &parts, LinearEpilogue epilogue,
                         uint32_t rows, bool outliers, const std::string &what, float level = 0) {
    const uint32_t K = p.inputSize, columns = p.outputSize, covered = segmentColumns(parts);
    const LinearWorkload w{{columns, K}, rows, epilogue};
    const LinearConfig int8 = int8For(p);
    const LinearPlan plan = Linear::plan(w, int8, FloatOutput::BFloat16);
    const uint32_t storage = plan.storageRows();
    std::vector<float> x = activations(Inputs::Dense, storage, K);
    if (outliers)
      for (uint32_t r = 0; r < storage; ++r) x[uint64_t{r} * K + (r * 97 + 13) % K] = r % 2 ? -kOutlier : kOutlier;
    // Inputs of one sign about `level`, whose sums a block (a K-quant's mins take them) pass half's 65504.
    if (level > 0)
      for (float &v : x) v = bf16ToFloat(floatToBf16(level * (1 + std::fabs(v))));
    const std::vector<float> auxiliary = epilogue == LinearEpilogue::Residual
        ? residuals(storage, columns) : activations(Inputs::Dense, storage, columns);
    const std::vector<uint16_t> aux = storageRows(auxiliary, columns, storage, storage);
    const std::vector<Dot> dots = products(parts, columns, x, rows);
    // The inputs as the codes of the int8-activation rule (test::int8Block) stand for them.
    std::vector<float> rounded = x;
    for (uint64_t at = 0; at < uint64_t{rows} * K; at += GGUF_PREFILL_INT8_GROUP) {
      float most = 0;
      for (uint32_t k = 0; k < GGUF_PREFILL_INT8_GROUP; ++k) most = std::max(most, std::fabs(x[at + k]));
      const test::Int8Block block = test::int8Block(most);
      for (uint32_t k = 0; k < GGUF_PREFILL_INT8_GROUP; ++k)
        rounded[at + k] = float(test::int8Code(x[at + k], block)) * block.scale;
    }
    // Of the weights after Glimmer's lossy rule where its decode pass runs them.
    const std::vector<Dot> roundedDots = products(parts, columns, rounded, rows, lossyWalks);
    const std::string name = what + " " + epilogueName(epilogue) + " " + std::to_string(rows) + " rows K " +
                             std::to_string(K) + (outliers ? " outliers" : "");
    const Outcome out = run(backend, linear, plan, p, nullptr, storageRows(x, K, rows, storage), aux, kPoisonNaN,
                            covered, name);
    const Outcome base = run(backend, linear, Linear::plan(w, kTile, FloatOutput::BFloat16), p, nullptr,
                             storageRows(x, K, rows, storage), aux, kPoisonNaN, covered, name + " bf16 tile");
    // A plain chunk's fp32 instance writes the sums its bf16 instance rounds (LinearPlan::sums), whose error the
    // checks below bound.
    const auto sums = [&](const Linear &on, const std::string &label) {
      return floatOutput(backend, on, Linear::plan(w, int8, FloatOutput::Float32), p, storageRows(x, K, rows, storage),
                         out, [](uint64_t) { return Interval{-INFINITY, INFINITY}; }, covered, label);
    };
    const std::vector<uint32_t> fp32 = epilogue == LinearEpilogue::None ? sums(linear, name) : std::vector<uint32_t>{};
    // A Glimmer walk (packed Q8_0, vector af4g64) gives the stock kernels' bits, the unrounded sums too.
    if (p.glimmerFormats() && std::ranges::all_of(parts, [](const Tensor *t) {
          return quant_prefill_int8_format(t->format);
        })) {
      const Projection stock = projection(parts, columns);
      const auto input = storageRows(x, K, rows, storage);
      const Outcome control = run(backend, linear, plan, stock, nullptr, input, aux, kPoisonNaN, covered, name);
      if (control.output != out.output) fail(name + ": differs from stock int8");
      if (!fp32.empty() && fp32 != floatOutput(backend, linear, Linear::plan(w, kInt8, FloatOutput::Float32),
                                                stock, input, control, [](uint64_t) {
                                                  return Interval{-INFINITY, INFINITY};
                                                }, covered, name))
        fail(name + ": fp32 differs from stock int8");
    }
    // The chunk's row tiles stacked in their threadgroups and one a threadgroup, whatever this GPU's cores pick.
    onEachShape(rows, K, [&](const Linear &shaped, const std::string &gpu) {
      const std::string label = name + gpu;
      const Outcome got = run(backend, shaped, plan, p, nullptr, storageRows(x, K, rows, storage), aux, kPoisonNaN,
                              covered, label);
      checkShapes(got, shaped, rows, K, label);
      if (got.output != out.output) fail(label + ": its bits differ");
      if (epilogue == LinearEpilogue::None && sums(shaped, label) != fp32) fail(label + ": its fp32 bits differ");
    });
    // One quantization of the chunk's rows, then a GEMM dispatch per format over its segments, each segment's columns
    // bitwise its own projection's.
    const auto dispatches = [&](bool gemm) {
      return std::count_if(out.pipelines.begin(), out.pipelines.end(), [&](const std::string &pipeline) {
        return pipeline.starts_with("gguf_prefill_int8_") && !pipeline.starts_with("gguf_prefill_int8_lossy_decode_") &&
               (!pipeline.starts_with("gguf_prefill_int8_quantize")) == gemm;
      });
    };
    // A decode pass before each lossy format's GEMM dispatch, each into the scratch's partials.
    std::vector<std::string> decodes;
    for (const std::string &pipeline : out.pipelines)
      if (pipeline.starts_with("gguf_prefill_int8_lossy_decode_")) decodes.push_back(pipeline);
    std::set<std::string> lossyFormats;
    for (const Tensor *t : parts)
      if (p.glimmerLossy(t->format))
        lossyFormats.insert("gguf_prefill_int8_lossy_decode_" + std::string(fmtName(t->format)));
    if (decodes.size() != lossyFormats.size() || !std::ranges::all_of(decodes, [&](const std::string &d) {
          return lossyFormats.contains(d);
        }))
      fail(name + ": ran " + std::to_string(decodes.size()) + " lossy decode passes for " +
           std::to_string(lossyFormats.size()) + " lossy formats");
    std::set<Fmt> formats;
    // A quantization each time the code order of the next format's dispatch changes (Projection::int8Order).
    std::optional<Int8Order> order;
    long quantizations = 0;
    for (const Tensor *t : parts)
      if (formats.insert(t->format).second && order != p.int8Order(t->format)) {
        order = p.int8Order(t->format);
        ++quantizations;
      }
    if (dispatches(false) != quantizations || size_t(dispatches(true)) != formats.size())
      fail(name + ": ran " + std::to_string(dispatches(false)) + " quantizations and " +
           std::to_string(dispatches(true)) + " GEMM dispatches for " + std::to_string(formats.size()) + " formats");
    if (parts.size() > 1) {
      uint32_t offset = 0;
      for (const Tensor *t : parts) {
        const Projection alone = eligible({t}, t->N);
        const LinearPlan own = Linear::plan({{t->N, K}, rows, epilogue}, int8For(alone), FloatOutput::BFloat16);
        const Outcome segment = run(backend, linear, own, alone, nullptr,
                                    storageRows(x, K, rows, own.storageRows()), aux, kPoisonNaN, t->N,
                                    name + " " + fmtName(t->format) + " alone");
        for (uint32_t r = 0; r < rows; ++r)
          if (!std::equal(segment.output.begin() + uint64_t{r} * t->N, segment.output.begin() + uint64_t{r + 1} * t->N,
                          out.output.begin() + uint64_t{r} * columns + offset))
            fail(name + ": " + fmtName(t->format) + "'s columns differ from its own projection's");
        offset += t->N;
      }
    }
    // The output of products `d` through the epilogue.
    const auto output = [&](double d, double a) {
      if (epilogue == LinearEpilogue::Residual) return d + a;
      return epilogue == LinearEpilogue::UpWithGate ? d * silu(a) : d;
    };
    double err2 = 0, base2 = 0, ref2 = 0, rounded2 = 0;
    uint64_t nonfinite = 0;
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t c = 0; c < covered; ++c) {
        const uint64_t i = uint64_t{r} * columns + c;
        const double got = bf16ToFloat(out.output[i]), tile = bf16ToFloat(base.output[i]), a = bf16ToFloat(aux[i]),
                     want = output(dots[i].value, a),
                     scale = epilogue == LinearEpilogue::UpWithGate ? want : dots[i].value;
        if (!std::isfinite(got)) {
          ++nonfinite;
          continue;
        }
        err2 += (got - want) * (got - want);
        rounded2 += (got - output(roundedDots[i].value, a)) * (got - output(roundedDots[i].value, a));
        base2 += (tile - want) * (tile - want);
        ref2 += scale * scale;
      }
    const double added = std::sqrt(std::max(err2 - base2, 0.0) / std::max(ref2, 1e-30)),
                 fromRounded = std::sqrt(rounded2 / std::max(base2, 1e-30));
    if (!outliers) worst = std::max(worst, added);
    worstRounded = std::max(worstRounded, fromRounded);
    if (nonfinite) fail(name + ": " + std::to_string(nonfinite) + " non-finite outputs");
    if (!outliers && added > (lossyWalks ? kLossyBound : kBound))
      fail(name + ": adds relative RMS error " + std::to_string(added));
    if (fromRounded > kRoundedBound)
      fail(name + ": differs from the products of its inputs rounded per row and group by " +
           std::to_string(fromRounded) + "x the bf16 tile's error");
    if (!std::all_of(out.output.begin() + uint64_t{rows} * columns, out.output.end(),
                     [](uint16_t v) { return v == kUnwritten; }))
      fail(name + ": rows past the chunk written");
    for (const uint32_t last : {1u, 4u}) {
      const LinearPlan part =
          Linear::plan({w.matrix, last, epilogue}, int8, FloatOutput::BFloat16);
      const auto tail = [&](const std::vector<float> &values, uint32_t width) {
        const auto end = values.begin() + uint64_t{rows} * width;
        return storageRows(std::vector<float>(end - uint64_t{last} * width, end), width, last, part.storageRows());
      };
      const std::string own = name + ", its last " + std::to_string(last);
      const Outcome alone =
          run(backend, linear, part, p, nullptr, tail(x, K), tail(auxiliary, columns), kPoisonNaN, covered, own);
      if (!sameRows(alone.output, 0, out.output, rows - last, last, columns)) fail(own + ": differ from the chunk's");
    }
  };
  // With a lone +/-127 the activation scale is exactly one: every input position of K 512 on its own row, the
  // unrounded sums against the native decoder, apart from the RMS bounds above.
  const auto impulses = [&](Fmt f) {
    constexpr uint32_t N = 128, K = 512, rows = 256;
    const Tensor t = tensor(backend, f, N, K);
    const Projection p = eligible({&t}, N);
    std::vector<float> x(rows * K, 0), weights(N * K);
    for (uint32_t n = 0; n < N; ++n)
      rowValues(f, t.native.data() + n * rowBytes(f, K), K, weights.data() + n * K);
    for (uint32_t r = 0; r < rows; ++r) x[r * K + 256 + r] = r % 2 ? -127.f : 127.f;
    const auto input = storageRows(x, K, rows, rows);
    const LinearWorkload w{{N, K}, rows};
    const auto plan = Linear::plan(w, kInt8, FloatOutput::BFloat16);
    const std::string label = std::string(fmtName(f)) + " Glimmer impulses";
    const Outcome out = run(backend, linear, plan, p, nullptr, input, {}, kPoisonNaN, N, label);
    const auto want = [&](uint64_t i) {
      const uint32_t r = i / N, k = 256 + r;
      const double value = double(x[r * K + k]) * weights[(i % N) * K + k];
      // Native affine decoding can round a subtraction before scaling by 127: four fp32 ulps at unit magnitude.
      const double tol = 0x1p-21 * std::max(1.0, std::abs(value));
      return Interval{value - tol, value + tol};
    };
    floatOutput(backend, linear, plan.sums(), p, input, out, want, N, label);
  };
  // Glimmer's lossy decode pass on its own: each code and scale it writes into the partials (their layout:
  // glimmer_lossy.h) is the CPU reference decoder's values after lossyRule, bit for bit, and the fp32 sums of the
  // tile on them lie within 2^-18 of the sum of the products' magnitudes from the fp64 products of the rounded inputs
  // with the rule's weights.
  uint64_t ruleCodes = 0, ruleScales = 0;
  double worstTerms = 0;
  const auto lossyRuleCase = [&](Fmt f, uint32_t N, uint32_t K, uint32_t rows) {
    const Tensor t = tensor(backend, f, N, K);
    const Projection p = eligible({&t}, N);
    const std::string label = std::string(fmtName(f)) + " lossy rule " + std::to_string(N) + "x" + std::to_string(K);
    if (!p.glimmerLossy(f)) {
      fail(label + ": missed the decode pass");
      return;
    }
    const LinearPlan plan = Linear::plan({{N, K}, rows, LinearEpilogue::None}, int8For(p), FloatOutput::Float32);
    const uint32_t storage = plan.storageRows();
    const std::vector<float> x = activations(Inputs::Dense, storage, K);
    const Scratch scratch(backend, plan.scratchSize());
    const Guarded input = bfloats(backend, storageRows(x, K, rows, storage));
    const Guarded output(backend, uint64_t{storage} * N * sizeof(float), 0xFF);
    scratch.poison(kPoisonNaN);
    CommandGraph graph;
    static_cast<void>(linear.add(graph, {.input = input.view, .output = output.view, .scratch = scratch.bindings()},
                                 p, plan));
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    if (!scratch.intact() || !input.intact() || !output.intact()) fail(label + ": a write past a buffer");
    const auto *codes = static_cast<const int8_t *>(scratch.partials.view.contents());
    const auto *scales = reinterpret_cast<const uint32_t *>(codes + uint64_t{N} * K);
    const auto record = [](uint32_t n, uint32_t unit, uint32_t units) {
      return (uint64_t{n / QUANT_TILE_ROWS} * units + unit) * QUANT_TILE_ROWS + n % QUANT_TILE_ROWS;
    };
    std::vector<float> w(K), ruled(uint64_t{N} * K);
    std::vector<int8_t> code(K);
    std::vector<float> scale(K / 64);
    uint64_t wrongCodes = 0, wrongScales = 0;
    for (uint32_t n = 0; n < N; ++n) {
      rowValues(f, t.native.data() + uint64_t{n} * rowBytes(f, K), K, w.data());
      lossyRule(w.data(), K, code.data(), scale.data());
      std::copy(w.begin(), w.end(), ruled.begin() + uint64_t{n} * K);
      for (uint32_t g = 0; g < K / 64; ++g) {
        ++ruleScales;
        wrongScales += scales[record(n, g, K / 64)] != std::bit_cast<uint32_t>(scale[g]);
      }
      // Element e of a 32-input record: chunk c = (e % 16) / 4 at byte 8c, its low half e < 16, then 4 (e / 16).
      for (uint32_t k = 0; k < K; ++k) {
        const uint32_t e = k % 32, byte = 8 * ((e % 16) / 4) + 4 * (e / 16) + e % 4;
        ++ruleCodes;
        wrongCodes += codes[record(n, k / 32, K / 32) * 32 + byte] != code[k];
      }
    }
    if (wrongCodes || wrongScales)
      fail(label + ": " + std::to_string(wrongCodes) + " codes and " + std::to_string(wrongScales) +
           " scales differ from the rule on the reference decoder's values");
    // The tile: fp64 sums of the inputs' int8 codes times their scales with the rule's weights.
    const auto *sums = static_cast<const float *>(output.view.contents());
    uint64_t outside = 0;
    std::vector<double> xr(K);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < K / 64; ++g) {
        float most = 0;
        for (uint32_t j = 0; j < 64; ++j) most = std::max(most, std::fabs(x[uint64_t{r} * K + 64 * g + j]));
        const test::Int8Block block = test::int8Block(most);
        for (uint32_t j = 0; j < 64; ++j)
          xr[64 * g + j] = double(test::int8Code(x[uint64_t{r} * K + 64 * g + j], block)) * block.scale;
      }
      for (uint32_t n = 0; n < N; ++n) {
        double sum = 0, terms = 0;
        for (uint32_t k = 0; k < K; ++k) {
          const double term = xr[k] * ruled[uint64_t{n} * K + k];
          sum += term;
          terms += std::fabs(term);
        }
        const double error = std::fabs(double(sums[uint64_t{r} * N + n]) - sum);
        worstTerms = std::max(worstTerms, terms > 0 ? error / terms : error);
        outside += !(error <= 0x1p-18 * terms);
      }
    }
    if (outside) fail(label + ": " + std::to_string(outside) + " fp32 sums outside 2^-18 of their terms from fp64");
  };
  auto formats = tileFormats(LinearTile::GgufPrefillInt8);
  formats.push_back(Q4K);
  if (lossyWalks) formats.assign(std::begin(kLossy), std::end(kLossy));
  for (const Fmt f : formats) {
    if (!testedFormat(f)) continue;
    if (lossyWalks) {
      lossyRuleCase(f, 256, 1024, 136);
      lossyRuleCase(f, 128, 6656, 65);
      // Glimmer's projection inputs, as the K-quant walk's cases run them.
      for (const uint32_t K : {4096u, 6656u, 19968u}) {
        const Tensor deep = tensor(backend, f, 128, K);
        chunk(eligible({&deep}, deep.N), {&deep}, LinearEpilogue::Residual, 136, false, std::string("Glimmer ") +
              fmtName(f));
      }
    }
    if (f == Q4K) {
      const Tensor ordinary = tensor(backend, f, 128, 1024);
      Projection generic = projection({&ordinary}, ordinary.N);
      generic.enableQ4KPrefill();
      if (generic.q4kPrefill() || linear.plan(generic, 2048).configuration().tile == LinearTile::GgufPrefillInt8)
        fail("nonuniform Q4_K took the int8 prefill tile");
      for (uint32_t K : {4096u, 6656u, 19968u}) {
        const Tensor t = tensor(backend, f, 128, K, true);
        chunk(eligible({&t}, t.N), {&t}, LinearEpilogue::None, 65, false, "Glimmer Q4_K");
      }
      // The loader's compacted uniform Q4_K (GGUF_FMT_Q4K_UNIFORM): the same tile on its fp32 pairs, the bits of the
      // 16-byte headers, and never Glimmer's K-quant walk. Its draws leave the generator as they found it, so the
      // cases after it see the weights and inputs they always did.
      const std::mt19937 drawn = rng;
      for (uint32_t K : {1024u, 6656u}) {
        const Tensor t = tensor(backend, f, 256, K, true);
        Tensor small = t;
        small.segment.uniformQ4K = true;
        const MetalBuffer &headers = t.segment.meta;
        small.segment.meta = test::sharedBuffer(backend, headers.sizeBytes() / 2);
        const auto *bytes = static_cast<const uint8_t *>(headers.contents());
        auto *pairs = static_cast<float *>(small.segment.meta.contents());
        for (uint64_t i = 0; i < headers.sizeBytes(); i += 16) {
          uint16_t d[2];
          std::memcpy(d, bytes + i, sizeof(d));
          *pairs++ = h2f(d[0]) * (bytes[i + 4] & 63);
          *pairs++ = -h2f(d[1]) * (bytes[i + 8] & 63);
        }
        const Projection full = eligible({&t}, t.N), compact = eligible({&small}, small.N);
        if (!compact.q4kPrefill() || compact.glimmerKQuant(GGUF_FMT_Q4K_UNIFORM) ||
            compact.int8Order() != Int8Order::Stock)
          fail("compacted uniform Q4_K missed the int8 tile");
        for (const LinearEpilogue e : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
          for (const uint32_t rows : {65u, 224u}) {
            const LinearPlan plan = Linear::plan({{t.N, K}, rows, e}, kInt8, FloatOutput::BFloat16);
            const uint32_t storage = plan.storageRows();
            const auto x = storageRows(activations(Inputs::Dense, storage, K), K, rows, storage);
            const auto aux = storageRows(e == LinearEpilogue::Residual ? residuals(storage, t.N)
                                                                       : activations(Inputs::Dense, storage, t.N),
                                         t.N, storage, storage);
            const std::string label = std::string("compacted uniform Q4_K ") + epilogueName(e) + " " +
                                      std::to_string(rows) + " rows K " + std::to_string(K);
            const Outcome a = run(backend, linear, plan, full, nullptr, x, aux, kPoisonNaN, t.N, label);
            const Outcome b = run(backend, linear, plan, compact, nullptr, x, aux, kPoisonNaN, t.N, label);
            if (b.int8Gemms.empty() || !std::ranges::all_of(b.int8Gemms, [](const Int8Gemm &g) {
                  return g.pipeline.starts_with("gguf_prefill_int8_q4ku_");
                }))
              fail(label + ": did not run the q4ku int8 tile");
            if (a.output != b.output) fail(label + ": differs from the 16-byte headers' bits");
          }
        chunk(compact, {&t}, LinearEpilogue::Residual, 136, true, "compacted Glimmer Q4_K");
      }
      rng = drawn;
    }
    if (glimmerWalks && (f == Q80 || f == GGUF_FMT_AF4G64)) {
      impulses(f);
      for (uint32_t K : {4096u, 6656u, 19968u}) {
        const Tensor t = tensor(backend, f, 128, K);
        const Projection p = eligible({&t}, t.N);
        if (!p.glimmerFormats()) fail("a Glimmer tensor missed its walk");
        chunk(p, {&t}, LinearEpilogue::None, 65, false, std::string("Glimmer ") + fmtName(f));
      }
    }
    for (const uint32_t K : {1024u, 5120u}) {
      const Tensor t = tensor(backend, f, 1024, K, true);
      const Projection p = eligible({&t}, t.N);
      for (const LinearEpilogue e : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
        for (const uint32_t rows : {224u, 168u, 136u, 65u})
          for (const bool outliers : {false, true}) chunk(p, {&t}, e, rows, outliers, fmtName(f));
      // 600 rows: 19 row tiles, whose walks of 4 (K 1024) and 8 (K 5120) take whole blocks of them down each column,
      // then one of 3; 260 rows: 9 row tiles, whose last block is one; 128: 4, which 8-bit weights pair on any GPU.
      static_assert(GGUF_PREFILL_INT8_ROWS == 32, "600 rows end on a partial walk block");
      for (const uint32_t rows : {600u, 260u, 128u})
        chunk(p, {&t}, LinearEpilogue::Residual, rows, false, fmtName(f));
      // 5 column tiles by 19 row tiles: 95 tiles on a grid of 6 runs of 16.
      const Tensor narrow = tensor(backend, f, 5 * GGUF_TILE_COLUMNS, K, true);
      chunk(eligible({&narrow}, narrow.N), {&narrow}, LinearEpilogue::Residual, 600, false,
            std::string(fmtName(f)) + " 5 column tiles");
      chunk(p, {&t}, LinearEpilogue::None, SPLASH_PREFILL_TOKEN_BUDGET, false, fmtName(f));
      const Tensor b = tensor(backend, f, 256, K, true), c = tensor(backend, f, 512, K, true);
      const std::vector<const Tensor *> parts{&t, &b, &c};
      // 600 rows: each segment on its own walk, whole blocks of row tiles down its columns, then one of 3; 96, 160 and
      // 224 rows: whole chunks of 3, 5 and 7 row tiles, a stack a column of each segment in turn.
      for (const uint32_t rows : {96u, 160u, 168u, 224u, 600u})
        chunk(eligible(parts, segmentColumns(parts) + kPadding), parts, LinearEpilogue::None, rows, false,
              std::string(fmtName(f)) + " fused");
    }
    // A deep K, which Apple11 walks 16 row tiles at a time: 640 rows, 20 row tiles, a block of 16 and one of 4, which
    // af8g64 pairs.
    const Tensor deep = tensor(backend, f, 128, 12288, true);
    chunk(eligible({&deep}, deep.N), {&deep}, LinearEpilogue::Residual, 640, false, fmtName(f));
    // A view of 512 of 1024 inputs against those inputs repacked, over six plane tiles of columns, its row tiles
    // stacked and not.
    constexpr uint32_t N = 384, K = 1024, kLeading = 512;
    const Tensor whole = tensor(backend, f, N, K, true);
    std::vector<uint8_t> leading;
    for (uint32_t row = 0; row < N; ++row) {
      const auto begin = whole.native.begin() + uint64_t{row} * rowBytes(f, K);
      leading.insert(leading.end(), begin, begin + rowBytes(f, kLeading));
    }
    const Packed planes = repack(f, leading, N, kLeading, nullptr);
    Projection compact(
        N, kLeading,
        BlockWeights{{QuantizedSegment::planes(f, N, kLeading, upload(backend, planes.w0),
                                               kQuantFormats[f].plane1_bytes ? upload(backend, planes.w1)
                                                                             : MetalBuffer{},
                                               upload(backend, planes.meta))}});
    compact.enableQ4KPrefill();
    if (glimmerWalks) compact.enableGlimmerFormats(lossyWalks);
    const Projection view = eligible({&whole}, N).leadingInputs(kLeading);
    for (const uint32_t rows : {96u, 160u, 168u, 224u}) {
      const LinearPlan plan = Linear::plan({{N, kLeading}, rows, LinearEpilogue::Residual}, int8For(view),
                                           FloatOutput::BFloat16);
      const uint32_t storage = plan.storageRows();
      const std::vector<uint16_t> x = storageRows(activations(Inputs::Dense, storage, kLeading), kLeading, rows,
                                                  storage);
      const std::vector<uint16_t> aux = storageRows(residuals(storage, N), N, storage, storage);
      const std::string label = std::string(fmtName(f)) + " int8 leading inputs " + std::to_string(rows) + " rows";
      const Outcome repacked = run(backend, linear, plan, compact, nullptr, x, aux, kPoisonNaN, N, label);
      onEachShape(rows, kLeading, [&](const Linear &shaped, const std::string &gpu) {
        const Outcome got = run(backend, shaped, plan, view, nullptr, x, aux, kPoisonNaN, N, label + gpu);
        checkShapes(got, shaped, rows, kLeading, label + gpu);
        if (got.output != repacked.output) fail(label + ": differs from the repacked leading inputs");
      });
    }
  }
  // Muse Glimmer 1.5's K-quant walk (glimmer_int8.h) against the CPU reference decoder: each format at every
  // epilogue over 224-, 136- and 65-row chunks with and without outliers, Glimmer's inputs and three segments fused.
  if (glimmerWalks && !lossyWalks)
    for (const Fmt f : kKQuant) {
      if (!testedFormat(f)) continue;
      const std::string label = std::string("Glimmer K-quant ") + fmtName(f);
      const Tensor t = tensor(backend, f, 256, 1024);
      const Projection p = eligible({&t}, t.N);
      if (p.glimmerFormats() != GlimmerKQuant || !p.glimmerKQuant(f)) fail(label + " missed its walk");
      for (const LinearEpilogue e : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
        for (const uint32_t rows : {224u, 136u, 65u})
          for (const bool outliers : {false, true}) chunk(p, {&t}, e, rows, outliers, label);
      for (const float level : {1000.0f, 5000.0f, 1e6f})
        chunk(p, {&t}, LinearEpilogue::None, 65, false, label + " level " + std::to_string(int(level)), level);
      for (const uint32_t K : {4096u, 6656u, 19968u}) {
        const Tensor deep = tensor(backend, f, 128, K);
        chunk(eligible({&deep}, deep.N), {&deep}, LinearEpilogue::Residual, 136, false, label);
      }
      const Tensor b = tensor(backend, f, 128, 1024), c = tensor(backend, f, 192, 1024);
      const std::vector<const Tensor *> parts{&t, &b, &c};
      chunk(eligible(parts, segmentColumns(parts) + kPadding), parts, LinearEpilogue::None, 168, false,
            label + " fused");
    }
  // Q8_0 at K 320, five 64-input groups, no multiple of 256: Flash-Next's hyper-connection up projection takes 320
  // inputs in Q8_0.
  if (!lossyWalks) {
    const Tensor t = tensor(backend, Q80, 1024, 320);
    const Projection p = eligible({&t}, t.N);
    for (const LinearEpilogue e : {LinearEpilogue::None, LinearEpilogue::Residual})
      for (const bool outliers : {false, true}) chunk(p, {&t}, e, 168, outliers, "q80");
  }
  // af4g64 segments fused with af5g64 and with af8g64, as a mixed MLX quantization does (Qwen3.6-35B-A3B OptiQ's 4-
  // and 8-bit attention), and with Q8_0, as a safetensors target's BF16 projections load beside its MLX ones (one
  // quantization of the rows for both tiles' schedules).
  for (const uint32_t other : {GGUF_FMT_AF5G64, GGUF_FMT_AF8G64, GGUF_FMT_Q80})
    for (const uint32_t K : {1024u, 5120u}) {
      if (lossyWalks) break;
      const Tensor a = tensor(backend, Fmt(GGUF_FMT_AF4G64), 512, K), b = tensor(backend, Fmt(other), 384, K),
                   c = tensor(backend, Fmt(GGUF_FMT_AF4G64), 256, K);
      const std::vector<const Tensor *> parts{&a, &b, &c};
      for (const uint32_t rows : {96u, 168u})
        for (const bool outliers : {false, true})
          chunk(eligible(parts, segmentColumns(parts) + kPadding), parts, LinearEpilogue::None, rows, outliers,
                std::string("af4g64+") + fmtName(Fmt(other)) + " fused");
    }
  // Muse Glimmer 1.5's Q | attention gate | K | V widths in oQ4e's mixed affine formats: one quantization, a dispatch
  // a format, each segment's columns its own bits.
  const auto mixed = [&](Fmt q, Fmt gate, Fmt key, Fmt value) {
    constexpr uint32_t K = 6656;
    const Tensor a = tensor(backend, q, 4096, K), b = tensor(backend, gate, 4096, K),
                 c = tensor(backend, key, 256, K), d = tensor(backend, value, 256, K);
    const std::vector<const Tensor *> parts{&a, &b, &c, &d};
    const Projection p = eligible(parts, 8704);
    if (!p.glimmerFormats()) fail("mixed Glimmer QKV missed its walk");
    chunk(p, parts, LinearEpilogue::None, 65, false, "mixed Glimmer QKV");
  };
  // Qwen3.8-27B's GDN input projection: QKV | Z | alpha and beta, the last Q8_0 and narrow beside K-quants (the
  // walks' `mixed`), at its 5,120 inputs, on a whole and a partial row tile.
  const auto gdn = [&](Fmt qkv, Fmt z) {
    constexpr uint32_t K = 5120;
    const Tensor a = tensor(backend, qkv, 1024, K), b = tensor(backend, z, 512, K), c = tensor(backend, Q80, 128, K);
    const std::vector<const Tensor *> parts{&a, &b, &c};
    const Projection p = eligible(parts, segmentColumns(parts), true);
    if (!(p.glimmerFormats() & GlimmerQ80) || !(p.glimmerFormats() & (GlimmerKQuant | GlimmerLossy)))
      fail("a Qwen GDN input projection missed its walks");
    for (const uint32_t rows : {65u, 168u, 512u})
      for (const bool outliers : {false, true})
        chunk(p, parts, LinearEpilogue::None, rows, outliers,
              std::string("Qwen GDN ") + fmtName(qkv) + "+" + fmtName(z) + "+q80");
  };
  if (lossyWalks) {
    gdn(Q5K, Fmt(GGUF_FMT_IQ4XS));
    gdn(Q4K, Q5K);
    gdn(Q6K, Q6K);
  } else if (glimmerWalks) {
    gdn(Q4K, Q4K);
    gdn(IQ3S, Q4K);
  }
  if (lossyWalks) {
    // UD-Q6_K_XL's Q8_0 queries and gates beside Q6_K keys and values, UD-Q3_K_XL's Q4_K and IQ3_XXS beside Q6_K, and
    // two lossy formats in one projection, each its own decode pass into the same partials.
    mixed(Q80, Q80, Q6K, Q6K);
    mixed(Q6K, Q80, Q80, Q6K);
    mixed(Q4K, IQ3XXS, Q6K, Q6K);
    mixed(Q4K, IQ3XXS, Q5K, Q6K);
    mixed(NVFP4, Q80, IQ2S, Q4K);
  } else if (glimmerWalks) {
    mixed(Fmt(GGUF_FMT_AF5G64), Fmt(GGUF_FMT_AF4G64), Fmt(GGUF_FMT_AF5G64), Fmt(GGUF_FMT_AF5G64));
    mixed(Fmt(GGUF_FMT_AF4G64), Fmt(GGUF_FMT_AF4G64), Fmt(GGUF_FMT_AF5G64), Fmt(GGUF_FMT_AF4G64));
    // UD-Q2_K_XL's Q4_K queries, keys and values beside IQ3_XXS gates: a quantization in each code order.
    mixed(Q4K, IQ3XXS, Q4K, Q4K);
    mixed(IQ3S, Q4K, IQ3XXS, Q40);
  }
  // A SwiGLU's up after its gate over the same rows takes the codes and scales the gate's plan left in the scratch
  // (LinearInput::Int8): it quantizes nothing itself and writes the bits of its plan run alone, an affine gate's
  // up and a Q8_0 gate's alike. A Glimmer pair of packed and stock layouts quantizes once more.
  std::vector<std::pair<uint32_t, uint32_t>> pairs{
      {GGUF_FMT_AF4G64, GGUF_FMT_AF5G64}, {GGUF_FMT_Q80, GGUF_FMT_AF4G64}, {GGUF_FMT_AF4G64, GGUF_FMT_Q80},
      {GGUF_FMT_AF8G64, GGUF_FMT_AF4G64}, {GGUF_FMT_Q4K, GGUF_FMT_Q4K}};
  if (lossyWalks)
    pairs = {{GGUF_FMT_Q6K, GGUF_FMT_Q6K}, {GGUF_FMT_Q80, GGUF_FMT_Q6K}, {GGUF_FMT_Q6K, GGUF_FMT_IQ3XXS},
             {GGUF_FMT_NVFP4, GGUF_FMT_Q5K}, {GGUF_FMT_IQ2S, GGUF_FMT_Q4K}};
  else if (glimmerWalks)
    pairs.insert(pairs.end(), {{GGUF_FMT_Q80, GGUF_FMT_Q80}, {GGUF_FMT_IQ3S, GGUF_FMT_Q4K}, {GGUF_FMT_Q4K, GGUF_FMT_Q41},
                               {GGUF_FMT_IQ3XXS, GGUF_FMT_IQ2XXS}, {GGUF_FMT_Q80, GGUF_FMT_IQ3S}});
  for (const auto [gateFormat, upFormat] : pairs) {
    constexpr uint32_t N = 256, K = 1024, kRows = 168;
    // Glimmer's walks take Q4_K of eight pairs a block.
    const Tensor gateTensor = tensor(backend, Fmt(gateFormat), N, K, !glimmerWalks),
                 upTensor = tensor(backend, Fmt(upFormat), N, K, !glimmerWalks);
    const Projection gate = eligible({&gateTensor}, N), up = eligible({&upTensor}, N);
    const std::string pair = std::string("int8 SwiGLU ") + fmtName(Fmt(gateFormat)) + "/" + fmtName(Fmt(upFormat));
    const LinearPlan gatePlan =
        Linear::plan({{N, K}, kRows, LinearEpilogue::None}, int8For(gate), FloatOutput::BFloat16);
    const LinearPlan upPlan =
        Linear::plan({{N, K}, kRows, LinearEpilogue::UpWithGate}, int8For(up), FloatOutput::BFloat16);
    const uint32_t storage = gatePlan.storageRows();
    const std::vector<uint16_t> x = storageRows(activations(Inputs::Dense, storage, K), K, kRows, storage);
    LinearScratchSize size = gatePlan.scratchSize();
    size.include(upPlan.scratchSize());
    const Scratch scratch(backend, size);
    const Guarded input = bfloats(backend, x), gateOutput(backend, uint64_t{storage} * N * 2, 0xFF),
                  upOutput(backend, uint64_t{storage} * N * 2, 0xFF);
    CommandGraph graph;
    const PreparedInput codes =
        linear.add(graph, {.input = input.view, .output = gateOutput.view, .scratch = scratch.bindings()}, gate,
                   gatePlan);
    const size_t gateDispatches = graph.dispatches().size();
    static_cast<void>(linear.add(graph,
                                 {.input = input.view, .output = upOutput.view, .gateScratch = gateOutput.view,
                                  .scratch = scratch.bindings(), .prepared = codes},
                                 up, upPlan));
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto refreshed = std::count_if(graph.dispatches().begin() + gateDispatches, graph.dispatches().end(),
        [](const ComputeDispatch &d) { return d.pipelineName.starts_with("gguf_prefill_int8_quantize"); });
    if (codes.layout != LinearInput::Int8 || codes.int8 != gate.int8Order() ||
        refreshed != int(gate.int8Order() != up.int8Order()))
      fail(pair + ": wrong reuse of the gate's activation layout");
    const Outcome alone = run(backend, linear, upPlan, up, nullptr, x, gateOutput.halves(), kPoisonNaN, N,
                              pair + " up alone");
    if (!sameRows(upOutput.halves(), 0, alone.output, 0, kRows, N))
      fail(pair + ": the up projection on its gate's codes differs from its own");
  }
  // Such a pair as one gate/up plan on this tile, which has no gate pass, is refused where it is planned
  // (LinearPlan::requireConfiguration), so no plan reaches Linear::add.
  test::rejects(
      [&] {
        static_cast<void>(
            Linear::plan({{256, 1024}, kMaximumDecodeTileRows, LinearEpilogue::GateUp}, kInt8, FloatOutput::BFloat16));
      },
      "the int8 prefill tile runs no gate/up pair", "int8 prefill: a gate/up plan on the tile was not refused");
  // A NaN in one row's inputs and an infinity in another's leave those rows' outputs not finite, on this tile as on
  // the bf16 tile, and every other row's as they were.
  std::vector<std::pair<Fmt, bool>> nonFinite;
  for (const Fmt f : formats) nonFinite.emplace_back(f, true);
  if (glimmerWalks && !lossyWalks)
    for (const Fmt f : kKQuant) nonFinite.emplace_back(f, false);
  for (const auto [f, uniform] : nonFinite) {
    if (!testedFormat(f)) continue;
    constexpr uint32_t K = 1024, kRows = 136, kNaNRow = 3, kInfiniteRow = 70;
    const Tensor t = tensor(backend, f, 256, K, uniform);
    const Projection p = eligible({&t}, t.N);
    for (const LinearConfig config : {int8For(p), kTile}) {
      const LinearWorkload w{{t.N, K}, kRows, LinearEpilogue::Residual};
      const LinearPlan plan = Linear::plan(w, config, FloatOutput::BFloat16);
      const uint32_t storage = plan.storageRows();
      std::vector<float> x = activations(Inputs::Dense, storage, K);
      const std::vector<uint16_t> aux = storageRows(residuals(storage, t.N), t.N, storage, storage);
      const std::string label =
          std::string(fmtName(f)) + (config != kTile ? " int8" : " bf16 tile") + " non-finite inputs";
      const Outcome clean =
          run(backend, linear, plan, p, nullptr, storageRows(x, K, kRows, storage), aux, kPoisonNaN, t.N, label);
      x[uint64_t{kNaNRow} * K + 5] = std::numeric_limits<float>::quiet_NaN();
      x[uint64_t{kInfiniteRow} * K + 700] = std::numeric_limits<float>::infinity();
      const Outcome poisoned =
          run(backend, linear, plan, p, nullptr, storageRows(x, K, kRows, storage), aux, kPoisonNaN, t.N, label);
      for (uint32_t r = 0; r < kRows; ++r) {
        const auto row = [&](const Outcome &o) { return std::span(o.output).subspan(uint64_t{r} * t.N, t.N); };
        const bool hit = r == kNaNRow || r == kInfiniteRow;
        if (hit ? !std::ranges::none_of(row(poisoned), [](uint16_t v) { return std::isfinite(bf16ToFloat(v)); })
                : !std::ranges::equal(row(poisoned), row(clean)))
          fail(label + ": row " + std::to_string(r) + (hit ? " has finite outputs" : " changed"));
      }
    }
  }
  for (const uint32_t stack : {1u, 2u, 3u, 5u, 7u})
    if (!stacked[stack] && std::getenv("SPLASH_TEST_FORMATS") == nullptr)
      fail("int8 prefill: no chunk stacked " + std::to_string(stack) + " row tiles");
  for (const uint32_t walk : {4u, 8u, 16u})
    if (!walked[walk] && std::getenv("SPLASH_TEST_FORMATS") == nullptr)
      fail("int8 prefill: no chunk walked " + std::to_string(walk) + " row tiles");
  if (lossyWalks) {
    section("int8 prefill, Glimmer's lossy decode pass: q6k, nvfp4, iq2xs, iq2s, iq1m, q5k, q51, iq4nl, iq4xs, mxfp4 "
            "and iq1s: " + std::to_string(ruleCodes) + " codes and " + std::to_string(ruleScales) +
            " scales of the rule on the reference decoder's values bit for bit, fp32 sums within " +
            digits(worstTerms) + " of their terms from fp64; K 1024, 4096, 5120, 6656, 12288 and 19968, every "
            "epilogue over 224-, 168-, 136- and 65-row chunks with and without outliers, 600, 260 and 128 rows and "
            "the " + std::to_string(SPLASH_PREFILL_TOKEN_BUDGET) +
            "-row budget, fused, stacked and alone bitwise, last rows and "
            "leading inputs bitwise; mixed QKVs of q80+q6k, q4k+iq3xxs+q6k, q4k+iq3xxs+q5k+q6k and nvfp4+q80+iq2s+q4k, "
            "each segment its own bits; ups on their gates' codes; worst added relative RMS " + std::to_string(worst) +
            ", worst error from the rounded inputs and the rule's weights " + std::to_string(worstRounded) +
            "x the bf16 tile's; a non-finite input leaves its row alone not finite");
    return;
  }
  const char *walks = glimmerWalks ? "int8 prefill, Glimmer walks (packed q80, vector af4g64, K-quant)" : "int8 prefill";
  section(std::string(walks) +
          ": uniform Q4_K, af4g64, af5g64, af8g64, q80, af4g64 fused with af5g64, af8g64 and q80, K 1024 and 5120 (q80 "
          "320 too), "
          "plain/residual/up-with-gate over 224-, 168-, 136- and 65-row chunks with and without outliers, 600, 260 and "
          "128 rows, 640 at K 12288 and the " +
          std::to_string(SPLASH_PREFILL_TOKEN_BUDGET) + "-row budget: worst added relative RMS " +
          std::to_string(worst) + ", worst error from the inputs rounded per group " + std::to_string(worstRounded) +
          "x the bf16 tile's; row tiles stacked by 2, 3, 5 and 7 in their threadgroups, as their dispatches bind "
          "them, and alone, on walks of 4, 8 and 16, bitwise, in bf16 and fp32; a fused projection quantized once and "
          "a GEMM a format, each segment's columns "
          "bitwise "
          "its own; last rows, leading inputs and "
          "an up on its gate's codes (4- and 8-bit affine and q80 gates) bitwise, the pair as one gate/up plan "
          "refused; a non-finite input leaves its row "
          "alone not "
          "finite");
}

// Muse Glimmer 1.5's whole 2048-row grids on its walks, rows and columns sampled against the native CPU reference
// (the cases above check fp32 sums and compact reads).
void glimmerInt8Grids(MetalBackend &backend, const Linear &linear) {
  if (!linear.calibration().projection.prefillInt8) return;
  // Left to the run without shader validation, which test-engine-metal makes of int8-glimmer and int8-lossy: under it
  // (64-core M5 Ultra, macOS 27.2) the Q4_K walk's up-with-gate grid gave other bits in 10 of 10 reruns, and the
  // IQ2_XXS and Q4_K grids left their RMS bounds in 2 of about 10 runs; without it each grid kept its bits over 100
  // reruns (11,000 runs in all), within the bounds.
  if (splash::test::shaderValidation()) {
    std::cout << "  Glimmer 2048-row grids left to the run without shader validation\n";
    return;
  }
  constexpr uint32_t rows = 2048;
  const auto grid = [&](Fmt f, uint32_t n, uint32_t k, LinearEpilogue ep) {
    const Tensor t = tensor(backend, f, n, k);
    Projection p = projection({&t}, n);
    p.enableGlimmerFormats(lossyWalks);
    const LinearPlan plan = linear.plan(p, rows, ep);
    if (!p.glimmerFormats() || plan.configuration().tile != LinearTile::GgufPrefillInt8 ||
        plan.configuration().int8Lossy != lossyWalks)
      fail("Glimmer full grid missed int8");
    const std::string label = std::string(fmtName(f)) + " " + std::to_string(n) + "x" + std::to_string(k) +
                              " " + epilogueName(ep);
    const auto x = activations(Inputs::Dense, rows, k);
    const auto input = storageRows(x, k, rows, rows);
    std::vector<uint16_t> aux;
    if (ep == LinearEpilogue::UpWithGate) aux = storageRows(activations(Inputs::Dense, rows, n), n, rows, rows);
    const auto got = run(backend, linear, plan, p, nullptr, input, aux, kPoisonNaN, n, label);
    const auto base = run(backend, linear, Linear::plan(plan.workload(), {.tile = LinearTile::GgufPrefill},
                                                       FloatOutput::BFloat16),
                          p, nullptr, input, aux, kPoisonNaN, n, label + " bf16");
    if (got.int8Gemms.size() != 1) fail(label + ": missing GEMM");
    const auto &name = got.int8Gemms.front().pipeline;
    const std::string walk = lossyWalks             ? "lossy_glimmer_"
                             : f == Q80             ? "q80_packed_"
                             : f == GGUF_FMT_AF4G64 ? "af4g64_vector_"
                                                    : std::string(fmtName(f)) + "_glimmer_";
    if (!name.starts_with("gguf_prefill_int8_" + walk))
      fail(label + ": unexpected pipeline " + name);
    const std::string decodePass = "gguf_prefill_int8_lossy_decode_" + std::string(fmtName(f));
    if (lossyWalks && std::ranges::count(got.pipelines, decodePass) != 1)
      fail(label + ": not one decode pass");
    double error = 0, baseline = 0, energy = 0, rounded = 0;
    // The products of the rounded inputs with the weights the tile multiplies: the lossy rule's where it runs.
    std::vector<float> weights(k), ruled(k), coded(k);
    for (uint32_t r : {0u, 1u, 7u, 8u, 15u, 16u, 31u, 32u, 95u, 257u, 1023u, 1024u, 2046u, 2047u}) {
      const float *row = x.data() + uint64_t{r} * k;
      for (uint32_t g = 0; g < k; g += 64) {
        float peak = 0;
        for (uint32_t j = 0; j < 64; ++j) peak = std::max(peak, std::abs(row[g + j]));
        const auto block = test::int8Block(peak);
        for (uint32_t j = 0; j < 64; ++j) coded[g + j] = test::int8Code(row[g + j], block) * block.scale;
      }
      for (uint32_t j = 0; j < 128; ++j) {
        const uint32_t c = j < 64 ? j : n - 1 - (j - 64) * (n / 64);
        const uint64_t i = uint64_t{r} * n + c;
        rowValues(f, t.native.data() + uint64_t{c} * rowBytes(f, k), k, weights.data());
        ruled = weights;
        if (lossyWalks) lossyRule(ruled.data(), k);
        const double factor = aux.empty() ? 1.0 : silu(bf16ToFloat(aux[i]));
        const double exact = dot(row, weights.data(), k).value * factor;
        const double want = dot(coded.data(), ruled.data(), k).value * factor;
        const double value = bf16ToFloat(got.output[i]), control = bf16ToFloat(base.output[i]);
        error += (value - exact) * (value - exact);
        baseline += (control - exact) * (control - exact);
        energy += exact * exact;
        rounded += (value - want) * (value - want);
      }
    }
    // The lossy rule's weights add up to 2% relative RMS over the bf16 tile's, the exact walks' inputs 1%.
    if (!(error <= baseline + (lossyWalks ? 4e-4 : 1e-4) * energy && rounded <= 1.25 * 1.25 * baseline))
      fail(label + ": full grid exceeds the int8 RMS bounds: error " + std::to_string(error / energy) + ", bf16 tile's " +
           std::to_string(baseline / energy) + ", from the rounded inputs " + std::to_string(rounded / energy));
    section("Glimmer 2048 rows: " + label + " " + name + " within both RMS bounds");
  };
  std::vector<Fmt> walks{Q80, Fmt(GGUF_FMT_AF4G64)};
  walks.insert(walks.end(), std::begin(kKQuant), std::end(kKQuant));
  if (lossyWalks) walks.assign(std::begin(kLossy), std::end(kLossy));
  for (Fmt f : walks) {
    if (!testedFormat(f)) continue;
    grid(f, 8704, 6656, LinearEpilogue::None);
    grid(f, 6656, 4096, LinearEpilogue::None);
    grid(f, 19968, 6656, LinearEpilogue::None);
    grid(f, 19968, 6656, LinearEpilogue::UpWithGate);
    grid(f, 6656, 19968, LinearEpilogue::None);
  }
}

// The exact walks alone (enableGlimmerFormats without `lossy`): Glimmer's lossy formats, alone and beside Q8_0 or the
// K-quant walk's, keep the stock plans and their bits, and with `lossy` take the lossy plans; the exact walks'
// projections keep their plans and bits either way.
void glimmerLossyOptOut(MetalBackend &backend, const Linear &linear) {
  if (!linear.calibration().projection.prefillInt8) return;
  constexpr uint32_t K = 6656, kRows = 2048;
  uint32_t cases = 0;
  const auto check = [&](const std::vector<const Tensor *> &parts, bool lossyFormats, const std::string &label) {
    const uint32_t columns = segmentColumns(parts);
    const Projection stock = projection(parts, columns);
    Projection exact = stock, lossy = stock;
    exact.enableGlimmerFormats(false);
    lossy.enableGlimmerFormats(true);
    const LinearPlan plan = linear.plan(exact, kRows), stockPlan = linear.plan(stock, kRows),
                     lossyPlan = linear.plan(lossy, kRows);
    if (lossyFormats ? exact.glimmerFormats() || plan.configuration() != stockPlan.configuration() ||
                           !lossy.glimmerLossySegments() || !lossyPlan.configuration().int8Lossy
                     : lossy.glimmerFormats() != exact.glimmerFormats() ||
                           lossyPlan.configuration() != plan.configuration())
      fail(label + ": wrong plan with or without the lossy decode pass");
    const auto x = storageRows(activations(Inputs::Dense, plan.storageRows(), K), K, kRows, plan.storageRows());
    const Outcome a = run(backend, linear, plan, exact, nullptr, x, {}, kPoisonNaN, columns, label + " opt-out");
    const Outcome b = run(backend, linear, stockPlan, stock, nullptr, x, {}, kPoisonNaN, columns, label + " stock");
    const bool decodes = std::ranges::any_of(a.pipelines, [](const std::string &d) {
      return d.starts_with("gguf_prefill_int8_lossy_");
    });
    if (decodes || (lossyFormats && a.output != b.output))
      fail(label + ": the opt-out ran the lossy decode pass or left the stock bits");
    ++cases;
  };
  for (const Fmt f : kLossy) {
    if (!testedFormat(f)) continue;
    const Tensor t = tensor(backend, f, 256, K);
    check({&t}, true, std::string(fmtName(f)) + " opt-out");
  }
  const Tensor q80 = tensor(backend, Q80, 512, K), q6k = tensor(backend, Q6K, 256, K),
               q4k = tensor(backend, Q4K, 512, K), iq3 = tensor(backend, IQ3XXS, 256, K);
  check({&q80, &q6k}, true, "q80+q6k opt-out");
  check({&q4k, &iq3, &q6k}, true, "q4k+iq3xxs+q6k opt-out");
  check({&q80}, false, "q80 opt-out");
  check({&q4k, &iq3}, false, "q4k+iq3xxs opt-out");
  section("int8-lossy opt-out: " + std::to_string(cases) +
          " projections without the lossy decode pass keep the stock plans and bits, the exact walks theirs");
}

// ---------------------------------------------------------------- int8 prefill edges
// Q8_0 on the int8 prefill tile at the edges of the int8-activation rule and of Q8_0's blocks, each class of rows (or
// of weight columns) on its own against the fp64 products and the bf16 tile, by prefillInt8's two bounds: rows of
// zeros, of every third 64-input group zero, of one value repeated, of one input a group, of groups 10^-4..10^3 apart,
// of magnitudes 1e36, 1e20, 1e-20 and 1e-30 (above the rule's 2^-100), of rint ties and of +-m extremes; rows below
// 2^-100 (5e-31) and of zeros code as zeros, so their outputs are exactly 0. Weights whose d are subnormal halves (a
// block of largest magnitude under 127 * 2^-14 that quantize_row_q8_0_ref rounds) or zero, and blocks of the codes
// -128 and 127 under inputs of one value, at K 1024 and at K 25600 (Qwen3-32B's down projection), where each
// 32-group's int32 sum reaches 520192. The planner keeps a unit of Q8_0 beside Q4_K on the bf16 tile, and puts Q8_0
// alone or beside a float segment on the int8 tile past 64 rows.
void prefillInt8Edges(MetalBackend &backend, const Linear &linear) {
  if (!linear.calibration().projection.prefillInt8) {
    section("int8 prefill edges: skipped, the family does not run it");
    return;
  }
  constexpr LinearConfig kTile{.tile = LinearTile::GgufPrefill}, kInt8{.tile = LinearTile::GgufPrefillInt8};
  constexpr double kBound = 1e-2, kRoundedBound = 1.25;
  double worstAdded = 0, worstTotal = 0, worstRounded = 0;
  uint32_t silentOutputs = 0, classes = 0;
  // Q8_0 weights of random blocks, each block {fp16 d, 32 int8 codes} then rewritten by edit(row, block, bytes).
  const auto q80 = [&](uint32_t N, uint32_t K, const std::function<void(uint32_t, uint32_t, uint8_t *)> &edit) {
    Tensor t{Q80, N, K, makeNative(Q80, N, K, rng), {}};
    const uint32_t blocks = K / 32, bytes = kQuantFormats[Q80].block_bytes;
    for (uint32_t n = 0; n < N; ++n)
      for (uint32_t b = 0; b < blocks; ++b) edit(n, b, t.native.data() + (uint64_t{n} * blocks + b) * bytes);
    const Packed planes = repack(Q80, t.native, N, K, nullptr);
    t.segment = QuantizedSegment::planes(Q80, N, K, upload(backend, planes.w0), MetalBuffer{},
                                         upload(backend, planes.meta));
    return t;
  };
  // Runs `rows` rows of x (rows of K) through t on both tiles, plain, and checks each class of outputs (`kind` of a
  // row and column; -1: inputs that code as zeros, whose outputs must be exactly 0): its relative RMS error from the
  // exact products, and that over the bf16 tile's, within kBound (but class `rounding`, whose inputs the rule rounds
  // by half a code each by design), and its error from the products of the rounded inputs within kRoundedBound of the
  // bf16 tile's.
  const auto check = [&](const Tensor &t, std::vector<float> x, uint32_t rows, const std::string &what,
                         const std::function<int(uint32_t, uint32_t)> &kind, int kinds, int rounding) {
    const uint32_t N = t.N, K = t.K;
    Projection p = projection({&t}, N);
    if (glimmerWalks) p.enableGlimmerFormats();
    const LinearWorkload w{{N, K}, rows, LinearEpilogue::None};
    const LinearPlan plan = Linear::plan(w, kInt8, FloatOutput::BFloat16);
    const uint32_t storage = plan.storageRows();
    x.resize(uint64_t{storage} * K, 0.f);
    for (float &v : x) v = bf16ToFloat(floatToBf16(v));
    const std::vector<uint16_t> aux = storageRows(activations(Inputs::Dense, storage, N), N, storage, storage);
    std::vector<float> rounded = x;
    for (uint64_t at = 0; at < uint64_t{rows} * K; at += GGUF_PREFILL_INT8_GROUP) {
      float most = 0;
      for (uint32_t k = 0; k < GGUF_PREFILL_INT8_GROUP; ++k) most = std::max(most, std::fabs(x[at + k]));
      const test::Int8Block block = test::int8Block(most);
      for (uint32_t k = 0; k < GGUF_PREFILL_INT8_GROUP; ++k)
        rounded[at + k] = float(test::int8Code(x[at + k], block)) * block.scale;
    }
    const std::vector<Dot> dots = products({&t}, N, x, rows), roundedDots = products({&t}, N, rounded, rows);
    const Outcome out =
        run(backend, linear, plan, p, nullptr, storageRows(x, K, rows, storage), aux, kPoisonNaN, N, what);
    const Outcome base = run(backend, linear, Linear::plan(w, kTile, FloatOutput::BFloat16), p, nullptr,
                             storageRows(x, K, rows, storage), aux, kPoisonNaN, N, what + " bf16 tile");
    if (std::none_of(out.pipelines.begin(), out.pipelines.end(),
                     [](const std::string &s) { return s.starts_with("gguf_prefill_int8_q80_"); }))
      fail(what + ": did not run the Q8_0 int8 tile");
    std::vector<double> err2(kinds), base2(kinds), ref2(kinds), rounded2(kinds);
    std::vector<uint64_t> nonfinite(kinds);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t c = 0; c < N; ++c) {
        const uint64_t i = uint64_t{r} * N + c;
        const double got = bf16ToFloat(out.output[i]), tile = bf16ToFloat(base.output[i]), want = dots[i].value;
        const int k = kind(r, c);
        if (k < 0) {
          ++silentOutputs;
          if (got != 0 || std::fabs(tile) > 1e-25)
            fail(what + ": row " + std::to_string(r) + " column " + std::to_string(c) + " of inputs coded as zeros: " +
                 digits(got) + " (bf16 tile " + digits(tile) + ")");
          continue;
        }
        if (!std::isfinite(got)) {
          ++nonfinite[k];
          continue;
        }
        err2[k] += (got - want) * (got - want);
        rounded2[k] += (got - roundedDots[i].value) * (got - roundedDots[i].value);
        base2[k] += (tile - want) * (tile - want);
        ref2[k] += want * want;
      }
    for (int k = 0; k < kinds; ++k) {
      if (ref2[k] == 0 && err2[k] == 0 && !nonfinite[k]) continue;
      ++classes;
      const std::string label = what + " class " + std::to_string(k);
      const double total = std::sqrt(err2[k] / std::max(ref2[k], 1e-300)),
                   added = std::sqrt(std::max(err2[k] - base2[k], 0.0) / std::max(ref2[k], 1e-300)),
                   fromRounded = base2[k] > 0 ? std::sqrt(rounded2[k] / base2[k]) : (rounded2[k] > 0 ? INFINITY : 0);
      worstRounded = std::max(worstRounded, fromRounded);
      if (nonfinite[k]) fail(label + ": " + std::to_string(nonfinite[k]) + " non-finite outputs");
      if (k != rounding) {
        worstAdded = std::max(worstAdded, added);
        worstTotal = std::max(worstTotal, total);
        if (total > kBound) fail(label + ": relative RMS error " + digits(total) + " from the exact products");
        if (added > kBound) fail(label + ": adds relative RMS error " + digits(added));
      }
      if (fromRounded > kRoundedBound)
        fail(label + ": differs from the products of its inputs rounded per row and group by " + digits(fromRounded) +
             "x the bf16 tile's error");
    }
  };
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  // Rows of the int8 rule's edges over random Q8_0 weights, K 1024 (16 groups), 136 rows.
  {
    constexpr uint32_t N = 256, K = 1024, kRows = 136, kPatterns = 14;
    const Tensor t = q80(N, K, [](uint32_t, uint32_t, uint8_t *) {});
    const auto silentRow = [](uint32_t r) { return r % kPatterns == 0 || r % kPatterns == 9; };
    std::vector<float> x(uint64_t{kRows} * K, 0.f);
    const float ties[] = {0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 3.5f, -3.5f, 10.5f, -10.5f, 63.5f, -63.5f};
    for (uint32_t r = 0; r < kRows; ++r)
      for (uint32_t k = 0; k < K; ++k) {
        const uint32_t g = k / GGUF_PREFILL_INT8_GROUP, j = k % GGUF_PREFILL_INT8_GROUP;
        float &v = x[uint64_t{r} * K + k];
        switch (r % kPatterns) {
          case 0: v = 0; break;                                              // zeros
          case 1: v = g % 3 == 0 ? 0.f : unit(rng); break;                   // groups of zeros
          case 2: v = 0.37f; break;                                          // one value
          case 3: v = -2.5f; break;
          case 4: v = j == (r * 7 + g * 13) % 64 ? (g % 2 ? -1.5f : 1.5f) : 0.f; break;  // one input a group
          case 5: v = unit(rng) * std::pow(10.f, float(int(g % 8) - 4)); break;          // groups 1e-4..1e3
          case 6: v = unit(rng) * 1e36f; break;
          case 7: v = unit(rng) * 1e20f; break;
          case 8: v = unit(rng) * 1e-30f; break;                             // above 2^-100
          case 9: v = unit(rng) * 5e-31f; break;                             // below 2^-100: zeros
          case 10: v = j == 0 ? 127.f : ties[(j + r) % std::size(ties)]; break;          // codes at rint ties
          case 11: v = j == 5 ? 3.f : j == 40 ? -3.f : unit(rng) * 3.f; break;           // +-m: codes +-127
          case 12: v = j % 2 ? 1.f : -1.f; break;                            // alternating +-1
          case 13: v = unit(rng) * 1e-3f; break;
        }
      }
    check(t, x, kRows, "q80 int8 rule edges K 1024", [&](uint32_t r, uint32_t) {
      return silentRow(r) ? -1 : int(r % kPatterns);
    }, kPatterns, 10);
  }
  // Weights: subnormal d, zero d and saturated codes (all -128 or all 127 in a block), at K 1024 and 25600, under dense
  // rows and rows of one value (codes 127).
  for (const uint32_t K : {1024u, 25600u}) {
    constexpr uint32_t N = 256, kRows = 168;
    std::uniform_real_distribution<float> subnormal(1e-7f, 6e-5f);
    const Tensor t = q80(N, K, [&](uint32_t n, uint32_t b, uint8_t *block) {
      uint16_t d;
      std::memcpy(&d, block, 2);
      switch (n % 4) {
        case 1: d = f2h(subnormal(rng)); break;
        case 2: if (b % 3 == 0) d = 0; break;
        case 3: {
          d = f2h(0.004f);
          std::memset(block + 2, b % 2 ? 0x7F : 0x80, 32);
          break;
        }
        default: break;
      }
      std::memcpy(block, &d, 2);
    });
    std::vector<float> x(uint64_t{kRows} * K);
    for (uint32_t r = 0; r < kRows; ++r)
      for (uint32_t k = 0; k < K; ++k) x[uint64_t{r} * K + k] = r % 2 ? 1.f : unit(rng);
    check(t, x, kRows, "q80 weight edges K " + std::to_string(K),
          [](uint32_t r, uint32_t c) { return int(c % 4) * 2 + int(r % 2); }, 8, -1);
  }
  // The planner: Q8_0 beside Q4_K stays on the bf16 tile; Q8_0 alone, and beside F32 rows, takes the int8 tile past 64
  // rows (the staged tile at 64).
  {
    constexpr uint32_t K = 1024;
    const Tensor a = tensor(backend, Q80, 256, K), b = tensor(backend, Q4K, 256, K);
    std::vector<float> values(uint64_t{64} * K, 0.25f);
    std::vector<uint8_t> bytes(values.size() * 4);
    std::memcpy(bytes.data(), values.data(), bytes.size());
    QuantizedSegment floats = QuantizedSegment::floats(64, K, upload(backend, bytes));
    floats.columnOffset = 256;
    BlockWeights withFloats;
    withFloats.segments = {a.segment, floats};
    const Projection alone = projection({&a}, 256), mixed = projection({&a, &b}, 512),
                     besideFloats(320, K, std::move(withFloats));
    const auto tileOf = [&](const Projection &p, uint32_t rows) { return linear.plan(p, rows).configuration().tile; };
    if (tileOf(alone, 168) != LinearTile::GgufPrefillInt8 || tileOf(alone, 65) != LinearTile::GgufPrefillInt8)
      fail("planner: Q8_0 alone past 64 rows is not on the int8 tile");
    if (tileOf(alone, 64) == LinearTile::GgufPrefillInt8) fail("planner: Q8_0 at 64 rows is on the int8 tile");
    if (tileOf(mixed, 168) == LinearTile::GgufPrefillInt8) fail("planner: Q8_0 beside Q4_K is on the int8 tile");
    if (tileOf(besideFloats, 168) != LinearTile::GgufPrefillInt8)
      fail("planner: Q8_0 beside F32 rows is not on the int8 tile");
  }
  section("int8 prefill edges: q80 rows of zeros, zero groups, one value, one input a group, groups 1e-4..1e3, "
          "1e36, 1e20, 1e-20, 1e-30, 5e-31 (coded as zeros), rint ties, +-m and +-1; weights of subnormal and zero d "
          "and saturated codes at K 1024 and 25600: " + std::to_string(classes) + " classes, worst relative RMS " +
          digits(worstTotal) + " (added " + digits(worstAdded) + "), worst error from the rounded inputs " +
          digits(worstRounded) +
          "x the bf16 tile's, " + std::to_string(silentOutputs) + " outputs of inputs coded as zeros exactly 0; "
          "planner: q80+q4k bf16 tile, q80 and q80+f32 int8 tile");
}

// ---------------------------------------------------------------- leading inputs
// A view of the leading inputs of a projection's rows (Projection::leadingInputs), as the ANE FFN split runs down's GPU
// share: its residual prefill (gguf_prefill_<format>_r with the planes' own inputs) equals bit for bit the residual prefill of
// those inputs repacked on their own, in every format, over two plane tiles of rows.
void leadingInputs(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t N = 512, K = 1024, kLeading = 512, kChunk = 168;
  for (int fi = 0; fi < FMT_COUNT; ++fi) {
    if (!testedFormat(fi)) continue;
    const Fmt f = Fmt(fi);
    const Tensor whole = tensor(backend, f, N, K);
    std::vector<uint8_t> leading;
    for (uint32_t row = 0; row < N; ++row) {
      const auto begin = whole.native.begin() + uint64_t{row} * rowBytes(f, K);
      leading.insert(leading.end(), begin, begin + rowBytes(f, kLeading));
    }
    const Packed planes = repack(f, leading, N, kLeading, nullptr);
    const Projection compact(
        N, kLeading,
        BlockWeights{{QuantizedSegment::planes(f, N, kLeading, upload(backend, planes.w0),
                                               kQuantFormats[f].plane1_bytes ? upload(backend, planes.w1)
                                                                             : MetalBuffer{},
                                               upload(backend, planes.meta))}});
    const Projection view = Projection(N, K, BlockWeights{{whole.segment}}).leadingInputs(kLeading);
    const LinearWorkload w{{N, kLeading}, kChunk, LinearEpilogue::Residual};
    const LinearPlan plan = Linear::plan(w, {.tile = LinearTile::GgufPrefill}, FloatOutput::BFloat16);
    const uint32_t storage = plan.storageRows();
    const std::vector<uint16_t> x = storageRows(activations(Inputs::Dense, storage, kLeading), kLeading, kChunk,
                                                storage);
    const std::vector<uint16_t> aux = storageRows(residuals(storage, N), N, storage, storage);
    const std::string label = std::string(fmtName(fi)) + " leading inputs";
    const Outcome expected = run(backend, linear, plan, compact, nullptr, x, aux, kPoisonNaN, N, label);
    const Outcome got = run(backend, linear, plan, view, nullptr, x, aux, kPoisonNaN, N, label);
    if (got.output != expected.output) fail(label + ": differs from the repacked leading inputs");
  }
  section("leading inputs: " + formatCount() + " formats' residual prefill over a view of 512 of 1024 "
          "inputs equal to them repacked");
}

// ---------------------------------------------------------------- row views
// A view of rows of a projection's tensor (Projection::rows), as the draft's vocabulary head runs over a subset of its
// rows (DFlashDraft): its fp32 decode, a dispatch per range of rows, equals bit for bit the same columns of the whole
// tensor's on the same plan, in every format on the decode tiles and rotated PQ2_0 in bf16 and on the int8 tiles, at
// one and four lanes, K split in two where the tile takes it.
void rowViews(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t N = 512, K = 2048;
  // The leading 256 rows and the last 128, as the draft's subset takes the vocabulary's leading and last tokens.
  constexpr std::array<Projection::RowRange, 2> kRanges{{{0, 256}, {N - 128, 128}}};
  const std::vector<float> x = activations(Inputs::Dense, kMaximumRows, K);
  // The fp32 rows a plan of `p` writes from the input rows.
  const auto logits = [&](const LinearPlan &plan, const Projection &p, const std::string &label) {
    const uint32_t columns = plan.workload().matrix.outputSize;
    const Scratch scratch(backend, scratchSize(linear, plan, p));
    const Guarded input = bfloats(backend, storageRows(x, K, plan.workload().rows, plan.storageRows()));
    const Guarded output(backend, uint64_t{plan.storageRows()} * columns * sizeof(float), 0xFF);
    scratch.poison(kPoisonNaN);
    CommandGraph graph;
    static_cast<void>(
        linear.add(graph, {.input = input.view, .output = output.view, .scratch = scratch.bindings()}, p, plan));
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    if (!scratch.intact() || !input.intact() || !output.intact())
      fail(label + ": a counter is not reset or a write past a buffer");
    const auto *values = static_cast<const uint32_t *>(output.view.contents());
    return std::vector<uint32_t>(values, values + uint64_t{plan.workload().rows} * columns);
  };
  uint32_t cases = 0;
  const auto compare = [&](Projection whole, LinearConfig config, const std::string &name) {
    whole.destination = FloatOutput::Float32;
    const Projection view = whole.rows(backend, {kRanges[0], kRanges[1]});
    for (const uint32_t lanes : {1U, kMaximumLanes}) {
      const LinearWorkload all = decode({N, K}, lanes, LinearEpilogue::None),
                           part = decode({view.outputSize, K}, lanes, LinearEpilogue::None);
      // The int8 tiles hold 16 rows at the fewest.
      config.sixteenRows = config.decodeInt8 && lanes == 1;
      const std::string label = name + " row view L=" + std::to_string(lanes);
      const std::vector<uint32_t> expected = logits(Linear::plan(all, config, FloatOutput::Float32), whole, label),
                                  got = logits(Linear::plan(part, config, FloatOutput::Float32), view, label);
      uint32_t column = 0;
      for (const Projection::RowRange range : kRanges) {
        for (uint32_t r = 0; r < all.rows; ++r)
          if (!std::equal(got.begin() + uint64_t{r} * view.outputSize + column,
                          got.begin() + uint64_t{r} * view.outputSize + column + range.count,
                          expected.begin() + uint64_t{r} * N + range.first))
            fail(label + ": row " + std::to_string(r) + " of rows " + std::to_string(range.first) + "+" +
                 std::to_string(range.count) + " differs from the whole tensor's");
        column += range.count;
      }
      ++cases;
    }
  };
  for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufStaged, LinearTile::GgufMatrix})
    for (const Fmt f : tileFormats(tile)) {
      if (tile == LinearTile::GgufMatrix && !matrixRuns(linear)) break;
      if (!testedFormat(f)) continue;
      const Tensor t = tensor(backend, f, N, K);
      const uint32_t splits = takesSplits(tile, f, K, 2) ? 2 : 1;
      compare(projection({&t}, N), {.tile = tile, .splits = splits}, std::string(tileName(tile)) + " " + fmtName(f));
    }
  MetalBuffer signs = test::sharedBuffer(backend, K);
  for (uint32_t i = 0; i < K; ++i) static_cast<int8_t *>(signs.contents())[i] = rng() & 1 ? 1 : -1;
  const Tensor pq20 = tensor(backend, PQ20, N, K);
  Projection rotated = projection({&pq20}, N);
  rotated.rotation.signs = signs;
  for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufStaged, LinearTile::GgufMatrix})
    if (tile != LinearTile::GgufMatrix || matrixRuns(linear))
      compare(rotated, {.tile = tile, .splits = 2}, std::string("rotated ") + tileName(tile) + " pq2_0");
  if (linear.calibration().projection.decodeInt8FromRows != kNever)
    compare(rotated, {.tile = LinearTile::GgufStaged, .splits = 2, .decodeInt8 = true}, "rotated int8 pq2_0");
  section("row views: " + std::to_string(cases) + " fp32 decodes over the leading and last rows of a tensor (every "
          "format on the register, staged and matrix tiles, rotated PQ2_0 in bf16 and int8 activations, 1 and 4 "
          "lanes) bitwise the whole tensor's columns");
}

// ---------------------------------------------------------------- split visibility
// Two projections of a decode step run back to back and share one split scratch, as every GGUF projection of a step
// does, at each pair of K splits the tile's policy (Apple9: register, Apple10: matrix, on devices of 13.5 GB/s a core)
// picks for 8-80 cores where it plans the tile for both. The partials are
// overwritten before each projection, with a large finite value and in another run with NaN, so a
// partial read before its writer published it changes the output. Every output must lie within fp64, as the
// unsplit outputs must, and not depend on the poison or the run; every counter must return to zero.
struct SplitOperand {
  LinearMatrix matrix;
  LinearEpilogue epilogue;
  std::vector<Tensor> weights;  // the projection's, then a gate/up projection's gate
  std::vector<float> x, residual;
  std::vector<Dot> dots, gateDots;
};
SplitOperand splitOperand(MetalBackend &backend, Fmt f, LinearMatrix matrix, LinearEpilogue epilogue) {
  SplitOperand o{matrix, epilogue, {}, activations(Inputs::Dense, kMaximumRows, matrix.inputSize),
                 residuals(kMaximumRows, matrix.outputSize), {}, {}};
  for (uint32_t i = 0; i < (epilogue == LinearEpilogue::GateUp ? 2u : 1u); ++i)
    o.weights.push_back(tensor(backend, f, matrix.outputSize, matrix.inputSize));
  o.dots = products({&o.weights[0]}, matrix.outputSize, o.x, kMaximumRows);
  if (o.weights.size() > 1) o.gateDots = products({&o.weights[1]}, matrix.outputSize, o.x, kMaximumRows);
  return o;
}

// Apple9's policy (an Apple9 DeviceCapabilities, whatever this device's family) on a [2560, K] projection in each of
// `formats` at K of an odd number of 128-input blocks: never the register tile, which takes whole 256-input units of
// a format of four groups per meta unit (quant_register_tensor); every split of the staged tile it picks ends on whole
// groups.
void policyStagesGroups128(const std::vector<Fmt> &formats) {
  for (const uint32_t cores : {10u, 20u, 40u}) {
    DeviceCapabilities device;
    device.appleGpuFamily = 9;
    device.gpuCoreCount = cores;
    const Linear policy(device, Int8Activations::On, StepKind::Decode);
    for (const Fmt f : formats)
      for (const uint32_t K : {384u, 640u, 896u})
        for (const uint32_t rows : {8u, 16u, 32u}) {
          const Projection p(2560, K, BlockWeights{{QuantizedSegment::planes(f, 2560, K, {}, {}, {})}});
          const LinearConfig c = policy.plan({{2560, K}, rows, LinearEpilogue::None}, p).configuration();
          const std::string label = std::string("Apple9 ") + std::to_string(cores) + " cores " + fmtName(f) +
                                    " K=" + std::to_string(K) + " rows=" + std::to_string(rows);
          if (K % 256 && c.tile == LinearTile::GgufRegister) fail(label + ": the policy runs the register tile");
          if (c.tile == LinearTile::GgufStaged && !stagedTakesSplits(K, c.splits))
            fail(label + ": a partition starts on an odd step");
        }
  }
  section("Apple9 policy: groups of 128 at K 384, 640 and 896 never on the register tile");
}

void splitVisibility(MetalBackend &backend, const Linear &linear, LinearTile tile,
                     const std::array<const SplitOperand *, 2> &pair, uint32_t lanes) {
  const uint32_t family = tile == LinearTile::GgufRegister ? 9 : 10;
  std::array<std::vector<Projection>, 2> weights;  // each operand's projection and gate
  std::array<LinearWorkload, 2> workloads;
  for (uint32_t i = 0; i < 2; ++i) {
    for (const Tensor &t : pair[i]->weights) weights[i].push_back(projection({&t}, pair[i]->matrix.outputSize));
    workloads[i] = decode(pair[i]->matrix, lanes, pair[i]->epilogue);
  }
  const auto gateOf = [&](uint32_t i) { return weights[i].size() > 1 ? &weights[i][1] : nullptr; };
  std::set<std::array<uint32_t, 2>> splitPairs;
  for (uint32_t cores = 8; cores <= 80; ++cores) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = cores;
    // The matrix tile's law reads the device's rate: 13.5 GB/s a core, the 12-core M6's measured plain read.
    device.memoryBytesPerSecond = uint64_t{13'500'000'000} * cores;
    const Linear policy(device, Int8Activations::On, StepKind::Prefill);
    const LinearConfig a = policy.plan(workloads[0], weights[0][0]).configuration();
    const LinearConfig b = policy.plan(workloads[1], weights[1][0]).configuration();
    if (a.tile == tile && b.tile == tile && std::max(a.splits, b.splits) > 1) splitPairs.insert({a.splits, b.splits});
  }
  const auto matrix = [](LinearMatrix m) { return std::to_string(m.outputSize) + "x" + std::to_string(m.inputSize); };
  const std::string shape = std::string(tileName(tile)) + " " + std::to_string(lanes) + " lanes, " +
                            matrix(pair[0]->matrix) + " then " + matrix(pair[1]->matrix);
  if (splitPairs.empty()) fail(shape + ": the policy splits neither projection");
  std::string pairs;
  for (const auto &splits : splitPairs) pairs += " " + std::to_string(splits[0]) + "/" + std::to_string(splits[1]);
  std::cout << "  " << shape << ": splits" << pairs << '\n';
  const auto plan = [&](uint32_t i, uint32_t splits) {
    return Linear::plan(workloads[i], config(linear, tile, splits), FloatOutput::BFloat16);
  };
  LinearScratchSize size = plan(0, 1).scratchSize();
  size.include(plan(1, 1).scratchSize());
  for (const auto &splits : splitPairs)
    for (uint32_t i = 0; i < 2; ++i) size.include(plan(i, splits[i]).scratchSize());
  const Scratch scratch(backend, size);
  MetalBuffer poison = test::sharedBuffer(backend, size.partials);
  std::vector<Operands> operands;
  std::vector<std::vector<uint16_t>> auxiliary;
  for (uint32_t i = 0; i < 2; ++i) {
    // The plan's storage rows: the workload's, or the matrix tile's 16-row fragments of them.
    const uint32_t rows = workloads[i].rows, n = pair[i]->matrix.outputSize, storage = plan(i, 1).storageRows();
    auxiliary.push_back(storageRows(pair[i]->residual, n, rows, storage));
    operands.emplace_back(backend, plan(i, 1), storageRows(pair[i]->x, pair[i]->matrix.inputSize, rows, storage),
                          auxiliary.back());
  }
  const auto check = [&](const std::array<uint32_t, 2> &splits, const std::string &what) {
    for (uint32_t i = 0; i < 2; ++i) {
      const Outcome out{operands[i].output.halves(), operands[i].gate.halves(), {}, {}};
      const bool staged = tile == LinearTile::GgufStaged || tile == LinearTile::GgufMatrix;
      checkValues(out, within(pair[i]->dots, staged), within(pair[i]->gateDots, staged), auxiliary[i], workloads[i],
                  workloads[i].rows, pair[i]->matrix.outputSize,
                  what + " projection " + std::to_string(i) + " S=" + std::to_string(splits[i]));
    }
    if (!scratch.intact()) fail(what + ": a counter is not reset or a write past the scratch");
  };
  CommandGraph unsplit;
  for (uint32_t i = 0; i < 2; ++i)
    static_cast<void>(linear.add(unsplit, operands[i].bindings(plan(i, 1), scratch), weights[i][0], plan(i, 1),
                                 gateOf(i)));
  static_cast<void>(backend.submitCommandAsync(unsplit.dispatches()).wait());
  check({1, 1}, shape + " unsplit");
  for (const auto &splits : splitPairs) {
    const std::string what = shape + " splits " + std::to_string(splits[0]) + "/" + std::to_string(splits[1]);
    CommandGraph graph;
    for (uint32_t i = 0; i < 2; ++i) {
      // A test kernel's copy poisons the partials in dispatch order.
      graph.add("test_copy_u32", {poison, scratch.partials.view}, uint32_t(size.partials / 4),
                {(size.partials / 4 + 255) / 256, 1, 1}, {256, 1, 1});
      static_cast<void>(linear.add(graph, operands[i].bindings(plan(i, splits[i]), scratch), weights[i][0],
                                   plan(i, splits[i]), gateOf(i)));
    }
    std::array<std::vector<uint16_t>, 2> first;
    std::array<bool, 2> varies{};
    for (const uint32_t bits : {kPoisonFinite, kPoisonNaN, kPoisonFinite}) {
      std::fill_n(static_cast<uint32_t *>(poison.contents()), size.partials / 4, bits);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      for (uint32_t i = 0; i < 2; ++i) {
        const std::vector<uint16_t> output = operands[i].output.halves();
        if (first[i].empty()) first[i] = output;
        else varies[i] = varies[i] || output != first[i];
      }
    }
    for (uint32_t i = 0; i < 2; ++i)
      if (varies[i]) fail(what + ": projection " + std::to_string(i) + " depends on the poison or run");
    check(splits, what);
  }
}

} // namespace

// ---------------------------------------------------------------- token gather
// ops::Embedding over the native rows of every format (kernels/shared/embedding.metal): each gathered value
// is the bf16 rounding of GGML's fp32 value, for tokens in any order, repeated, and the vocabulary's first and last;
// and over BF16 and F16 rows of random bits with the top exponent bit clear (finite and below 2, subnormals
// included), each value the bf16 rounding of the stored one, also in rows of Flash-Next's 160 PLE values, which
// are no whole native block.
void tokenGather(MetalBackend &backend) {
  constexpr uint32_t kVocabulary = 64, kHidden = 1024;
  const std::vector<uint32_t> tokens{kVocabulary - 1, 0, 17, 17, 42, 3, kVocabulary - 1, 29, 8};
  for (int fi = 0; fi < FMT_COUNT; ++fi) {
    if (!testedFormat(fi)) continue;
    const Fmt f = Fmt(fi);
    const std::vector<uint8_t> native = makeNative(f, kVocabulary, kHidden, rng);
    const EmbeddingWeights table(kVocabulary, kHidden, StoredRows(upload(backend, native), f));
    const Guarded ids(backend, tokens.size() * sizeof(uint32_t), 0), output(backend, tokens.size() * kHidden * 2, 0xFF);
    std::memcpy(ids.view.contents(), tokens.data(), ids.bytes);
    CommandGraph graph;
    Embedding::add(graph, ids.view, table, output.view, uint32_t(tokens.size()));
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    if (!output.intact()) fail(std::string(fmtName(f)) + " gather writes past its output");
    const std::vector<uint16_t> got = output.halves();
    std::vector<float> values(kHidden);
    size_t differ = 0;
    for (size_t r = 0; r < tokens.size(); ++r) {
      rowValues(f, native.data() + size_t(tokens[r]) * rowBytes(f, kHidden), kHidden, values.data());
      for (uint32_t k = 0; k < kHidden; ++k) differ += got[r * kHidden + k] != floatToBf16(values[k]);
    }
    if (differ) fail(std::string(fmtName(f)) + " gather: " + std::to_string(differ) + " values differ from bf16(GGML)");
  }
  for (const auto &[format, hidden] : {std::pair{BF16, kHidden}, std::pair{BF16, 160u}, std::pair{F16, kHidden},
                                      std::pair{F16, 160u}}) {
    std::vector<uint8_t> rows(size_t{kVocabulary} * hidden * 2);
    for (auto &b : rows) b = uint8_t(rng());
    for (size_t i = 1; i < rows.size(); i += 2) rows[i] &= 0xBF;   // finite: the top exponent bit clear
    const EmbeddingWeights table(kVocabulary, hidden, StoredRows(upload(backend, rows), format));
    const std::string name = std::string(fmtName(format)) + " at " + std::to_string(hidden) + " values";
    const Guarded ids(backend, tokens.size() * sizeof(uint32_t), 0), output(backend, tokens.size() * hidden * 2, 0xFF);
    std::memcpy(ids.view.contents(), tokens.data(), ids.bytes);
    CommandGraph graph;
    Embedding::add(graph, ids.view, table, output.view, uint32_t(tokens.size()));
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    if (!output.intact()) fail(name + " gather writes past its output");
    const std::vector<uint16_t> got = output.halves();
    size_t differ = 0;
    for (size_t r = 0; r < tokens.size(); ++r)
      for (uint32_t k = 0; k < hidden; ++k) {
        uint16_t stored;
        std::memcpy(&stored, rows.data() + (size_t(tokens[r]) * hidden + k) * 2, 2);
        differ += got[r * hidden + k] != (format == BF16 ? stored : floatToBf16(h2f(stored)));
      }
    if (differ) fail(name + " gather: " + std::to_string(differ) + " values differ from bf16 of the table's");
  }
  section("token gather: " + formatCount() +
          " formats, each value bf16 of GGML's fp32 value, and bf16 and f16 rows of random bits at 1024 and 160 "
          "values, each value bf16 of the stored one");
}

// A streamed table's gather (Qwen4ExpTarget::addPleGather): a SparseRowStore
// stages each distinct row a step reads once, with each row id's slot, and the
// same gather over the staging as a table gives, byte for byte, what it gives
// over the whole table, for every format, ids repeated and in any
// order, the table's first and last rows, and rows read or cached; and so at
// Qwen3.8-Flash-Next's PLE rows of 160 values in the formats its GGUFs hold
// them in, IQ4_NL (90-byte rows), Q8_0 (170-byte rows), BF16 and F16 (320-byte
// rows).
void stagedGather(MetalBackend &backend) {
  constexpr uint32_t kRows = 4096, kCount = 640;
  // Rows read from memory, as from the table's file.
  class MemoryRows final : public model::RowReader {
  public:
    explicit MemoryRows(const std::vector<uint8_t> &bytes) : bytes_(bytes) {}
    model::WeightReads read(uint64_t offset, std::span<uint8_t> out) override {
      std::memcpy(out.data(), bytes_.data() + offset, out.size());
      return model::WeightReads::Uncached;
    }
    void checkUnchanged() override {}
    [[nodiscard]] uint64_t size() const override { return bytes_.size(); }

  private:
    const std::vector<uint8_t> &bytes_;
  };
  const auto check = [&](const Fmt f, const uint32_t hidden) {
    const std::string name = std::string(fmtName(f)) + " at " + std::to_string(hidden) + " values";
    const uint32_t bytesPerRow = uint32_t(rowBytes(f, hidden));
    const std::vector<uint8_t> native = makeNative(f, kRows, hidden, rng);
    model::SparseRowStore store({"table", kRows, bytesPerRow, 0}, std::make_unique<MemoryRows>(native),
                                {model::SparseRowStore::cacheBytesFor(kRows / 2, bytesPerRow) +
                                     model::SparseRowStore::workingBytes(bytesPerRow, 1024, 0),
                                 std::make_shared<model::SsdReaders>(2), 1024});
    const EmbeddingWeights table(kRows, hidden, StoredRows(upload(backend, native), f));
    for (int step = 0; step < 2; ++step) {
      std::vector<uint32_t> ids(kCount);
      for (uint32_t &id : ids) id = uint32_t(rng() % (step ? kRows : 64)); // the second step repeats rows
      ids[0] = 0;
      ids[1] = kRows - 1;
      ids[2] = ids[1];
      const Guarded indices(backend, kCount * 4, 0), slots(backend, kCount * 4, 0),
          staging(backend, uint64_t{kCount} * bytesPerRow, 0x5A),
          resident(backend, uint64_t{kCount} * hidden * 2, 0xFF), staged(backend, uint64_t{kCount} * hidden * 2, 0xFF);
      std::memcpy(indices.view.contents(), ids.data(), indices.bytes);
      store.stage(ids, {static_cast<uint8_t *>(staging.view.contents()), staging.bytes},
                  {static_cast<uint32_t *>(slots.view.contents()), kCount}, model::SparseRowUse::Prefill);
      CommandGraph graph;
      Embedding::add(graph, indices.view, table, resident.view, kCount);
      Embedding::add(graph, slots.view, EmbeddingWeights(kCount, hidden, StoredRows(staging.view, f)), staged.view,
                     kCount);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      if (!staged.intact() || !resident.intact()) fail(name + " staged gather writes past its output");
      if (resident.halves() != staged.halves()) fail(name + " staged gather differs from the table's");
    }
  };
  for (int fi = 0; fi < FMT_COUNT; ++fi)
    if (testedFormat(fi)) check(Fmt(fi), 512);
  for (const Fmt f : {IQ4NL, Q80, BF16, F16}) {
    if (rowBytes(f, 160) != (f == IQ4NL ? 90u : f == Q80 ? 170u : 320u))
      fail(std::string(fmtName(f)) + " PLE rows have another width");
    check(f, 160);
  }
  section("staged gather: " + formatCount() +
          " formats, and IQ4_NL, Q8_0, BF16 and F16 PLE rows of 160 values, byte-equal to the table's gather of "
          "the same rows");
}

// Each buffer the token gathers reach, at its extent and one element short:
// the rows' token ids and bf16 output rows, every token's native blocks (of
// Q8_0, PQ2_0, MLX's af4g64 and nvfp4, BF16 and F16), BF16 and F16 rows of
// Flash-Next's 160 PLE values, and the rotation signs of a rotated PQ2_0
// table.
void gatherExtents(MetalBackend &backend) {
  constexpr uint32_t kVocabulary = 64, kHidden = 1024, kRows = 9;
  const MetalBuffer tokens = test::sharedBuffer(backend, kRows * 4),
                    output = test::sharedBuffer(backend, uint64_t{kRows} * kHidden * 2);
  // A buffer of the table `with` returns with it.
  const auto requireTableExtent = [&](const MetalBuffer &buffer, uint64_t bytes, uint64_t element, const char *what,
                                      const auto &with) {
    test::requireExtent(backend, buffer, bytes, element, what, [&](CommandGraph &graph, const MetalBuffer &view) {
      Embedding::add(graph, tokens, with(view), output, kRows);
    });
  };
  std::vector<EmbeddingWeights> tables;
  for (const Fmt f : {Q80, PQ20, Fmt(GGUF_FMT_AF4G64), NVFP4, BF16, F16}) {
    const QuantFormat &format = kQuantFormats[f];
    const uint64_t rowBytes = uint64_t{kHidden} / format.block_elements * format.block_bytes;
    EmbeddingWeights table(kVocabulary, kHidden, StoredRows(test::sharedBuffer(backend, kVocabulary * rowBytes), f));
    if (f == PQ20) table.rotation.signs = test::sharedBuffer(backend, kHidden);
    requireTableExtent(table.rows().rows, kVocabulary * rowBytes, format.block_bytes, "token table",
                       [&](const MetalBuffer &rows) {
                         EmbeddingWeights changed(kVocabulary, kHidden, StoredRows(rows, f));
                         changed.rotation = table.rotation;
                         return changed;
                       });
    if (table.rotation)
      requireTableExtent(table.rotation.signs, kHidden, 1, "embedding rotation sign", [&](const MetalBuffer &signs) {
        EmbeddingWeights changed = table;
        changed.rotation.signs = signs;
        return changed;
      });
    tables.push_back(table);
  }
  for (const Fmt f : {BF16, F16})
    requireTableExtent(test::sharedBuffer(backend, kVocabulary * 320), kVocabulary * 320, 2, "token table",
                       [&](const MetalBuffer &rows) { return EmbeddingWeights(kVocabulary, 160, StoredRows(rows, f)); });
  for (const EmbeddingWeights &table : tables) {
    test::requireExtent(backend, tokens, kRows * 4, 4, "embedding token", [&](CommandGraph &graph, const MetalBuffer &view) {
      Embedding::add(graph, view, table, output, kRows);
    });
    test::requireExtent(backend, output, uint64_t{kRows} * kHidden * 2, 2, "embedding output",
                        [&](CommandGraph &graph, const MetalBuffer &view) { Embedding::add(graph, tokens, table, view, kRows); });
  }
  section("token gather extents: every buffer of native, 160-value BF16 and F16, and rotated tables at its "
          "extent and refused one element short");
}

// Q4_K with identical coefficients for all eight subgroups of each block.
// Compare the two layouts alone and beside a nonuniform segment. Raw and
// compact segments deliberately share the codes and the arithmetic plan.
void uniformQ4K(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t N = 128, K = 1024;
  Tensor raw = tensor(backend, Q4K, N, K);
  for (size_t offset = 0; offset < raw.native.size(); offset += 144) {
    uint8_t *scale = raw.native.data() + offset + 4;
    const uint32_t s = rng() % 64, m = rng() % 64;
    std::fill_n(scale, 4, s | ((s >> 4) << 6));
    std::fill_n(scale + 4, 4, m | ((m >> 4) << 6));
    std::fill_n(scale + 8, 4, (s & 15) | ((m & 15) << 4));
  }
  const auto metadata = repack(Q4K, raw.native, N, K, nullptr).meta;
  raw.segment.meta = upload(backend, metadata);
  Tensor small = raw;
  small.segment.uniformQ4K = true;
  small.segment.meta = test::sharedBuffer(backend, metadata.size() / 2);
  auto *pairs = static_cast<float *>(small.segment.meta.contents());
  for (size_t i = 0; i < metadata.size(); i += 16) {
    uint16_t d[2];
    std::memcpy(d, metadata.data() + i, sizeof(d));
    *pairs++ = h2f(d[0]) * (metadata[i + 4] & 63);
    *pairs++ = -h2f(d[1]) * (metadata[i + 8] & 63);
  }
  // The second tile begins halfway through the compact plane.
  const auto view = projection({&small}, N).rows(backend, {{N / 2, N / 2}});
  const auto &last = view.blocks().segments.front();
  const size_t half = metadata.size() / 4;
  if (last.kernelFormat() != GGUF_FMT_Q4K_UNIFORM || !last.meta.sameView(backend.view(small.segment.meta, half, half)))
    fail("uniform Q4_K row view lost the compact stride");
  const Tensor other = tensor(backend, Q4K, N, K);
  const auto x = activations(Inputs::Dense, 64, K);
  for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufStaged, LinearTile::GgufColumn,
                                LinearTile::GgufMatrix, LinearTile::GgufPrefill}) {
    if (tile == LinearTile::GgufMatrix && !matrixRuns(linear)) continue;
    const uint32_t rows = tile == LinearTile::GgufColumn ? 2 : tile == LinearTile::GgufPrefill ? 37 : 8;
    for (const bool mixed : {false, true}) {
      const uint32_t columns = mixed ? N * 2 : N;
      const LinearWorkload work{{columns, K}, rows, LinearEpilogue::None};
      const auto cfg = config(linear, tile, tile == LinearTile::GgufPrefill ? 1 : 2);
      const auto plan = Linear::plan(work, cfg, FloatOutput::BFloat16);
      const auto input = storageRows(x, K, rows, plan.storageRows());
      const std::string label = std::string("uniform Q4_K ") + tileName(tile) + (mixed ? " mixed" : "");
      const auto apply = [&](const Tensor &t) {
        std::vector<const Tensor *> parts{&t};
        if (mixed) parts.push_back(&other);
        Projection p = projection(parts, columns);
        const auto out = run(backend, linear, plan, p, nullptr, input, {}, kPoisonNaN, columns, label);
        p.destination = FloatOutput::Float32;
        const auto dots = products(parts, columns, x, rows);
        return floatOutput(backend, linear, Linear::plan(work, cfg, FloatOutput::Float32), p, input, out,
                           within(dots, tile != LinearTile::GgufRegister), columns, label);
      };
      if (apply(raw) != apply(small)) fail(label + ": compact coefficients changed a projection");
    }
  }
  // ANE split: the GPU reads the leading inputs of the down projection.
  const LinearWorkload work{{N, K / 2}, 37, LinearEpilogue::Residual};
  const auto plan = Linear::plan(work, {.tile = LinearTile::GgufPrefill}, FloatOutput::BFloat16);
  const auto input = storageRows(x, K / 2, work.rows, plan.storageRows());
  const auto aux = storageRows(residuals(work.rows, N), N, work.rows, plan.storageRows());
  const auto leading = [&](const Tensor &t) {
    const Projection p = projection({&t}, N).leadingInputs(K / 2);
    return run(backend, linear, plan, p, nullptr, input, aux, kPoisonNaN, N, "uniform Q4_K leading inputs").output;
  };
  if (leading(raw) != leading(small)) fail("uniform Q4_K changed the ANE split's GPU projection");
  section("uniform Q4_K projection bits, alone, fused and over leading inputs");
}

// GGUF_PROJECTION_ONLY=name[,name...] runs the sections of those names alone (register, staged, matrix, spread,
// column, side-by-side, four-segments, one-pass, prefill, int8, int8-glimmer, int8-lossy, leading, row-views,
// split-visibility, narrow, float16, groups128, gather, uniform): a long suite in calls of its own.
bool wants(const char *name) {
  const char *only = std::getenv("GGUF_PROJECTION_ONLY");
  if (!only) return true;
  std::stringstream list(only);
  for (std::string item; std::getline(list, item, ',');)
    if (item == name) return true;
  return false;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: gguf-projection <production-and-test.metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
      for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufStaged}) {
        if (!wants(tile == LinearTile::GgufRegister ? "register" : "staged")) continue;
        decodeTile(backend, linear, tile, false, decodeInputs(false), tileFormats(tile));
        fusedDecode(backend, linear, tile, false);
        gateUpPairs(backend, linear, tile);
      }
      if (wants("matrix")) {
        if (matrixRuns(linear)) {
          decodeTile(backend, linear, LinearTile::GgufMatrix, false, decodeInputs(false),
                     tileFormats(LinearTile::GgufMatrix));
          fusedDecode(backend, linear, LinearTile::GgufMatrix, false);
          matrixWalks(backend);
          matrixWideQ4K(backend);
        } else {
          section("matrix decode, fused and row groups: skipped, the family does not plan the matrix tile");
        }
      }
      if (wants("spread")) {
        decodeTile(backend, linear, LinearTile::GgufStaged, true, decodeInputs(true),
                   tileFormats(LinearTile::GgufStaged));
        fusedDecode(backend, linear, LinearTile::GgufStaged, true);
      }
      if (wants("column")) columnTile(backend, linear);
      if (wants("side-by-side")) sideBySidePlans(backend);
      if (wants("four-segments")) fourSegments(backend);
      if (wants("one-pass"))
        for (const bool spread : {false, true}) oneGateUpPass(backend, linear, spread);
      if (wants("prefill")) prefill(backend, linear, 1024, tileFormats(LinearTile::GgufStaged));
      if (wants("int8")) {
        int8Activations(backend);
        decodeInt8(backend, linear);
        prefillInt8(backend, linear);
        prefillInt8Edges(backend, linear);
      }
      if (wants("int8-glimmer")) {
        // On draws of their own: the sections after it take the same data as without it.
        const std::mt19937 kept = rng;
        glimmerWalks = true;
        int8Activations(backend);
        prefillInt8(backend, linear);
        prefillInt8Edges(backend, linear);
        glimmerInt8Grids(backend, linear);
        glimmerWalks = false;
        rng = kept;
      }
      if (wants("int8-lossy")) {
        // Glimmer's lossy decode pass, on draws of its own; the int8-glimmer section above runs the exact walks alone
        // (enableGlimmerFormats without `lossy`).
        const std::mt19937 kept = rng;
        glimmerWalks = lossyWalks = true;
        prefillInt8(backend, linear);
        glimmerInt8Grids(backend, linear);
        glimmerLossyOptOut(backend, linear);
        glimmerWalks = lossyWalks = false;
        rng = kept;
      }
      if (wants("leading")) leadingInputs(backend, linear);
      if (wants("row-views")) rowViews(backend, linear);
      if (wants("split-visibility")) {
        // The 27B out_proj then down, and gdn_in then gate/up: K 6144, 17408 and 5120.
        const SplitOperand out = splitOperand(backend, Q4K, {5120, 6144}, LinearEpilogue::Residual);
        const SplitOperand down = splitOperand(backend, Q6K, {5120, 17408}, LinearEpilogue::Residual);
        const SplitOperand gdn = splitOperand(backend, IQ4XS, {12288, 5120}, LinearEpilogue::None);
        const SplitOperand gateUp = splitOperand(backend, Q4K, {17408, 5120}, LinearEpilogue::GateUp);
        // Flash-Next's hyper-connection down then up projections, Q8_0: K 10240 (sixteen partitions from 14 cores on
        // the register tile) and 320.
        const SplitOperand hyperDown = splitOperand(backend, Q80, {320, 10240}, LinearEpilogue::None);
        const SplitOperand hyperUp = splitOperand(backend, Q80, {10240, 320}, LinearEpilogue::None);
        // Apple9's register tile at the 27B's pairs and Flash-Next's; the matrix tile, which splits only grids whose
        // bytes in flight fall short of the DRAM's latency (MatrixLaw), at Flash-Next's (its down projection's ten
        // threadgroups).
        for (const uint32_t lanes : {1u, kMaximumLanes}) {
          splitVisibility(backend, linear, LinearTile::GgufRegister, {&out, &down}, lanes);
          splitVisibility(backend, linear, LinearTile::GgufRegister, {&gdn, &gateUp}, lanes);
          splitVisibility(backend, linear, LinearTile::GgufRegister, {&hyperDown, &hyperUp}, lanes);
          if (matrixRuns(linear))
            splitVisibility(backend, linear, LinearTile::GgufMatrix, {&hyperDown, &hyperUp}, lanes);
        }
        section("split visibility: the register and matrix tiles, 1 and 4 lanes, every split pair the policy picks for "
                "8-80 cores, independent of poisoned partials and within fp64");
      }
      // Narrow inputs, in formats of 32-input blocks: K 320 and 640, and on the decode tiles 192.
      const std::vector<Fmt> narrow{Q80, MXFP4, Q40, fmtNamed("zp4g32")};
      // Rows of an odd number of 128-input blocks, no whole 256-input superblock, in formats of four groups per
      // meta unit: the MLX affine and zero-point groups of 128 and PQ2_0, K 384, 640 (Qwen3.8-Flash-Next's MLX
      // shared-expert down projection, af8g128, issue #872) and 896, and on the decode tiles 128, one meta unit, on
      // the staged tile, its spread walk, the column tile and the prefill tile. The register tile takes whole
      // 256-input units of such a format (quant_register_tensor), so Apple9's policy stages them, which
      // policyStagesGroups128 checks.
      const std::vector<Fmt> groups128{fmtNamed("af2g128"), fmtNamed("af3g128"), fmtNamed("af4g128"),
                                       fmtNamed("af5g128"), fmtNamed("af6g128"), fmtNamed("af8g128"),
                                       fmtNamed("zp4g128"), fmtNamed("zp8g128"), PQ20};
      if (wants("narrow")) {
        for (const uint32_t K : {320u, 640u}) {
          for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufStaged})
            decodeTile(backend, linear, tile, false, K, narrow);
          decodeTile(backend, linear, LinearTile::GgufStaged, true, K, narrow);
          prefill(backend, linear, K, narrow);
        }
        for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufStaged})
          decodeTile(backend, linear, tile, false, 192, {Q80});
        // Rows that are not whole 256-element blocks, in NVFP4's form of 64-element blocks: K 1152 (an expert down
        // projection's), on the staged tile, its spread walk and the prefill tile (the register tile takes whole
        // 256-input units of a format of several groups a meta unit).
        for (const bool spread : {false, true})
          decodeTile(backend, linear, LinearTile::GgufStaged, spread, 1152, {NVFP464});
        prefill(backend, linear, 1152, {NVFP464});
      }
      if (wants("float16")) {
        // Rows of 16-bit values that are not whole 256-value blocks, in BF16's and F16's forms of 64-element blocks,
        // the only widths the loaders give those forms (quant_float16_form): K 192 and 320 (Flash-Next's
        // hyper-connection up projection: five meta units, so K partitions split between them), 640 and 1152 (an
        // expert down projection's), on the staged tile, its spread walk, the column tile and, past 192, the
        // prefill tile (the register tile takes whole 256-input units of a format of several groups a meta unit,
        // quant_register_tensor).
        for (const uint32_t K : {192u, 320u, 640u, 1152u}) {
          for (const bool spread : {false, true})
            decodeTile(backend, linear, LinearTile::GgufStaged, spread, K, {BF1664, F1664});
          if (K > 192) prefill(backend, linear, K, {BF1664, F1664});
        }
        columnTile(backend, linear, {192u, 320u, 640u, 1152u}, {BF1664, F1664});
      }
      if (wants("groups128")) {
        for (const uint32_t K : {128u, 384u, 640u, 896u}) {
          for (const bool spread : {false, true})
            decodeTile(backend, linear, LinearTile::GgufStaged, spread, K, groups128);
          if (K > 128) prefill(backend, linear, K, groups128);
        }
        columnTile(backend, linear, {128u, 384u, 640u, 896u}, groups128);
        policyStagesGroups128(groups128);
      }
      // The matrix tile at the narrow and odd inputs its plans take (a group for each simdgroup: from 256 inputs):
      // the narrow formats at K 320 and 640, NVFP4's 64-element blocks at 1152, the 16-bit values' 64-element forms
      // at 320, 640 and 1152, and the 128-input groups at 384, 640 and 896.
      if (wants("matrix") && matrixRuns(linear)) {
        for (const uint32_t K : {320u, 640u}) decodeTile(backend, linear, LinearTile::GgufMatrix, false, K, narrow);
        decodeTile(backend, linear, LinearTile::GgufMatrix, false, 1152, {NVFP464});
        for (const uint32_t K : {320u, 640u, 1152u})
          decodeTile(backend, linear, LinearTile::GgufMatrix, false, K, {BF1664, F1664});
        for (const uint32_t K : {384u, 640u, 896u})
          decodeTile(backend, linear, LinearTile::GgufMatrix, false, K, groups128);
      }
      if (wants("uniform") && testedFormat(Q4K)) uniformQ4K(backend, linear);
      if (wants("gather")) {
        tokenGather(backend);
        stagedGather(backend);
        gatherExtents(backend);
      }
    } catch (const std::exception &e) {
      std::cerr << "gguf-projection: FAIL: " << e.what() << '\n';
      return 1;
    }
    std::cout << "gguf-projection: " << (failures ? "FAIL (" + std::to_string(failures) + " failures)" : "PASS")
              << '\n';
    return failures ? 1 : 0;
  }
}
