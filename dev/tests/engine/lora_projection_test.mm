// LoRA updates of projections (ops::ProjectionLora) through ops::Linear, and the adapter that attaches them
// (model/LoraAdapter.hpp).
// - update: every plan of an updated projection writes what the same plan writes without the update, plus B (A x):
//   each output within the two runs' bf16 rounding and the rounding of t = A x of the fp64 sum, and the outputs
//   together on a line of slope one through the fp64 corrections. Verify the standalone update after column,
//   staged, matrix, register and prefill plans, including split K, partial row groups and unadapted segments.
// - zero: an update whose B is zero leaves the plain projection unchanged, bit for bit.
// - rounding: the standalone kernel rounds the fp32 sums, update and residual once, preserving small corrections.
// - SwiGLU: correct the gate and up independently before the nonlinearity and the down before its residual.
// - the fp32 head: add the update to the logits in place.
// - repeats: the matrix plan and standalone correction reproduce the first run's outputs 1,000 times.
// - adapter: a PEFT checkpoint's modules become the projections' updates with the adapter's scale, each product
//   B A within bf16 rounding of the checkpoint's, in F32, F16 and BF16, at a rank padded to whole steps; the
//   weights' fingerprint and allocation count it; and a tensor that is no module's, a module without its B, of
//   another shape or rank, or of a layer that has no such projection is refused by name.
// Every run leaves the guard bands past its buffers as they were.
#include "GgufFormatReference.hpp"
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestCheckpoint.hpp"
#include "TestFiles.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/LoraPair.h"
#include "model/LoraAdapter.hpp"
#include "ops/Linear.hpp"
#include "ops/Embedding.hpp"
#include "ops/Lora.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

using namespace splash;
using namespace splash::ops;
using namespace gguf_reference;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::bf16ToFloat;
using splash::test::floatToBf16;
using splash::test::ulpBf16;

namespace {

constexpr uint16_t kNaN = 0x7FC0;       // bf16 quiet NaN: the input of padding rows
constexpr uint16_t kUnwritten = 0xFFFF; // bf16 NaN no kernel writes: the output before a run
constexpr uint8_t kGuardByte = 0xA5;
constexpr uint64_t kGuardBytes = 256;
// Residuals of the projections' own magnitude, so that a sum's rounding stays below its correction.
constexpr float kResidualMagnitude = 4;

std::mt19937 rng(7);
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

// ---------------------------------------------------------------- weights
MetalBuffer upload(MetalBackend &backend, const void *bytes, uint64_t size) {
  MetalBuffer buffer = test::sharedBuffer(backend, size);
  std::memcpy(buffer.contents(), bytes, size);
  return buffer;
}

QuantizedSegment tensor(MetalBackend &backend, Fmt f, uint32_t N, uint32_t K) {
  const std::vector<uint8_t> native = makeNative(f, N, K, rng);
  const Packed planes = repack(f, native, N, K, nullptr);
  return QuantizedSegment::planes(
      f, N, K, upload(backend, planes.w0.data(), planes.w0.size()),
      kQuantFormats[f].plane1_bytes ? upload(backend, planes.w1.data(), planes.w1.size()) : MetalBuffer{},
      upload(backend, planes.meta.data(), planes.meta.size()));
}

QuantizedSegment uniformQ4K(MetalBackend &backend, uint32_t N, uint32_t K) {
  std::vector<uint8_t> native = makeNative(Q4K, N, K, rng);
  for (size_t at = 0; at < native.size(); at += kQuantFormats[Q4K].block_bytes) {
    uint8_t *scale = native.data() + at + 4;
    const uint32_t m = rng() % 64;
    uint16_t d[2];
    std::memcpy(d, native.data() + at, sizeof(d));
    d[1] = f2h(h2f(d[0]) / 4);
    std::memcpy(native.data() + at, d, sizeof(d));
    std::fill_n(scale, 4, 1);
    std::fill_n(scale + 4, 4, m | ((m >> 4) << 6));
    std::fill_n(scale + 8, 4, 1 | ((m & 15) << 4));
  }
  Packed planes = repack(Q4K, native, N, K, nullptr);
  std::vector<uint8_t> pairs(planes.meta.size() / 4);
  for (size_t i = 0; i < planes.meta.size(); i += 16) {
    uint16_t d[2];
    std::memcpy(d, planes.meta.data() + i, sizeof(d));
    const uint16_t pair[] = {d[0], f2h(-h2f(d[1]) * (planes.meta[i + 8] & 63) / h2f(d[0]))};
    std::memcpy(pairs.data() + i / 4, pair, sizeof(pair));
  }
  auto segment = QuantizedSegment::planes(Q4K, N, K, upload(backend, planes.w0.data(), planes.w0.size()), {},
                                           upload(backend, pairs.data(), pairs.size()));
  segment.codes = QuantizedSegment::Codes::Uniform;
  return segment;
}

Projection projection(std::vector<QuantizedSegment> segments) {
  BlockWeights blocks;
  uint32_t offset = 0;
  for (QuantizedSegment &s : segments) {
    s.columnOffset = offset;
    offset += s.outputSize;
    blocks.segments.push_back(std::move(s));
  }
  const uint32_t inputSize = blocks.segments.front().inputSize;
  return Projection(offset, inputSize, std::move(blocks));
}

// An update's values beside it: a[slot][j][k] and b[segment][n][j], bf16 values.
struct Update final {
  uint32_t rank = 0;
  std::vector<std::vector<float>> a, b;
};

std::vector<float> bf16Values(uint64_t count, float magnitude) {
  std::uniform_real_distribution<float> unit(-magnitude, magnitude);
  std::vector<float> values(count);
  for (float &v : values) v = bf16ToFloat(floatToBf16(unit(rng)));
  return values;
}
MetalBuffer bf16Buffer(MetalBackend &backend, const std::vector<float> &values) {
  std::vector<uint16_t> bits(values.size());
  for (size_t i = 0; i < values.size(); ++i) bits[i] = floatToBf16(values[i]);
  return upload(backend, bits.data(), bits.size() * 2);
}

// Attaches an update of `rank` to `p`: a module on each segment `updated` names, of B scaled by `scale`; with `live`,
// a module of `live` ranks padded to `rank` with zeros, as the adapter pads its modules to whole steps.
Update attach(MetalBackend &backend, Projection &p, uint32_t rank, const std::vector<bool> &updated,
              float scale = 0.5f, uint32_t live = 0) {
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  Update update{rank, {}, {}};
  ProjectionLora lora;
  lora.rank = rank;
  lora.segments.resize(segments.size());
  std::vector<float> stacked;
  for (size_t index = 0; index < segments.size(); ++index) {
    update.b.emplace_back();
    if (!updated[index]) continue;
    // A of a magnitude that leaves t near one at dense inputs of a thousand values.
    update.a.push_back(bf16Values(uint64_t{rank} * p.inputSize, 0.1f));
    update.b.back() = bf16Values(uint64_t{segments[index].outputSize} * rank, scale);
    if (live) {
      std::fill(update.a.back().begin() + uint64_t{live} * p.inputSize, update.a.back().end(), 0.0f);
      for (uint32_t n = 0; n < segments[index].outputSize; ++n)
        std::fill_n(update.b.back().begin() + uint64_t{n} * rank + live, rank - live, 0.0f);
    }
    stacked.insert(stacked.end(), update.a.back().begin(), update.a.back().end());
    lora.segments[index] = {bf16Buffer(backend, update.b.back()), lora.slots++};
  }
  lora.a = QuantizedSegment::rows(GGUF_FMT_BF16, lora.slots * rank, p.inputSize, bf16Buffer(backend, stacked));
  p.lora = std::move(lora);
  return update;
}

// ---------------------------------------------------------------- reference
std::vector<float> activations(uint32_t rows, uint32_t width, float magnitude = 1.0f) {
  return bf16Values(uint64_t{rows} * width, magnitude);
}

// The fp64 correction B (A x) of each output and the bound of what the kernels' t, rounded to bf16 from an fp32 sum,
// moves it by.
struct Corrections final {
  std::vector<double> value, bound;
};
Corrections corrections(const Projection &p, const Update &update, const std::vector<float> &x, uint32_t rows) {
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  const uint32_t K = p.inputSize, columns = p.outputSize, rank = update.rank;
  Corrections result{std::vector<double>(uint64_t{rows} * columns, 0.0),
                     std::vector<double>(uint64_t{rows} * columns, 0.0)};
  if (!p.lora) return result;
  for (size_t index = 0; index < segments.size(); ++index) {
    if (update.b[index].empty()) continue;
    const std::vector<float> &a = update.a[p.lora.segments[index].slot], &b = update.b[index];
    for (uint32_t r = 0; r < rows; ++r) {
      std::vector<double> t(rank);
      for (uint32_t j = 0; j < rank; ++j) {
        double sum = 0;
        for (uint32_t k = 0; k < K; ++k) sum += double(a[uint64_t{j} * K + k]) * x[uint64_t{r} * K + k];
        t[j] = bf16ToFloat(floatToBf16(float(sum)));
      }
      for (uint32_t n = 0; n < segments[index].outputSize; ++n) {
        double sum = 0, bound = 0;
        for (uint32_t j = 0; j < rank; ++j) {
          const double weight = b[uint64_t{n} * rank + j];
          sum += weight * t[j];
          bound += std::fabs(weight) * (ulpBf16(float(t[j])) + 1e-3 * std::fabs(t[j]));
        }
        const uint64_t at = uint64_t{r} * columns + segments[index].columnOffset + n;
        result.value[at] = sum;
        result.bound[at] = bound;
      }
    }
  }
  return result;
}

// ---------------------------------------------------------------- running a plan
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
Guarded rowsOf(MetalBackend &backend, const std::vector<float> &x, uint32_t width, uint32_t active,
               uint32_t storage) {
  std::vector<uint16_t> rows(uint64_t{storage} * width, kNaN);
  for (uint64_t i = 0; i < uint64_t{active} * width; ++i) rows[i] = floatToBf16(x[i]);
  Guarded g(backend, rows.size() * 2, 0);
  std::memcpy(g.view.contents(), rows.data(), g.bytes);
  return g;
}

struct Scratch {
  Guarded table, sums, partials, counters, rotated, loraDown, loraRows;
  Scratch(MetalBackend &backend, LinearScratchSize size)
      : table(backend, size.input, 0), sums(backend, size.sums, 0), partials(backend, size.partials, 0),
        counters(backend, size.counters, 0), rotated(backend, size.rotated, 0xFF),
        loraDown(backend, size.loraDown, 0), loraRows(backend, size.loraRows, 0xFF) {}
  [[nodiscard]] LinearScratch bindings() const {
    return {table.view, sums.view, partials.view, counters.view, rotated.view, loraDown.view, loraRows.view};
  }
  [[nodiscard]] bool intact() const {
    return table.intact() && sums.intact() && partials.intact() && counters.intact() && rotated.intact() &&
           loraDown.intact() && loraRows.intact();
  }
};
// The scratch of `plan` over `p`: the plan's, and what the projection's shape adds for `rows` rows.
LinearScratchSize scratchSize(const Linear &linear, const LinearPlan &plan, const Projection &p, uint32_t rows) {
  LinearScratchSize size = plan.scratchSize();
  const LinearScratchSize shape = linear.scratchSize(p.shape(), rows);
  size.rotated = shape.rotated;
  size.loraDown = shape.loraDown;
  size.loraRows = shape.loraRows;
  return size;
}

// Check the dispatches as well as the values. Each projection here needs at most one correction dispatch.
void requireUpdates(const CommandGraph &graph, std::initializer_list<std::string_view> expected,
                    const std::string &label, bool finalProjectionUpdated = true) {
  auto next = expected.begin();
  const auto dispatches = graph.dispatches();
  for (const auto &dispatch : dispatches) {
    const std::string &name = dispatch.pipelineName;
    if (name.starts_with("lora_tile_") || name.starts_with("lora_short_")) {
      const std::string canonical = name.starts_with("lora_short_") ? "lora_tile_" + name.substr(11) : name;
      if (next == expected.end() || canonical != *next++) return fail(label + ": unexpected update " + name);
    } else if (name.find("_lora") != std::string::npos && !name.starts_with("gguf_float")) {
      fail(label + ": unexpected fused kernel " + name);
    }
  }
  if (next != expected.end()) return fail(label + ": missing standalone LoRA epilogue");
  if (expected.size()) {
    const std::string &last = dispatches.back().pipelineName;
    if ((last.starts_with("lora_tile_") || last.starts_with("lora_short_")) != finalProjectionUpdated)
      fail(label + ": unexpected final projection epilogue");
  }
}

// The rows [0, storage) `plan` writes of `x`, with `residual` under a residual plan.
std::vector<uint16_t> run(MetalBackend &backend, const Linear &linear, const LinearPlan &plan, const Projection &p,
                          const std::vector<float> &x, const std::vector<float> &residual,
                          const std::string &label) {
  const LinearWorkload w = plan.workload();
  const uint32_t storage = plan.storageRows();
  const Scratch scratch(backend, scratchSize(linear, plan, p, w.rows));
  const Guarded input = rowsOf(backend, x, p.inputSize, w.rows, storage);
  const Guarded aux = rowsOf(backend, residual, p.outputSize, residual.empty() ? 0 : w.rows,
                             residual.empty() ? 0 : storage);
  const Guarded output(backend, uint64_t{storage} * p.outputSize * 2, 0xFF);
  CommandGraph graph;
  static_cast<void>(linear.add(graph,
                               {.input = input.view, .output = output.view, .residual = aux.view,
                                .scratch = scratch.bindings()},
                               p, plan));
  if (p.lora)
    requireUpdates(graph, {w.epilogue == LinearEpilogue::Residual ? "lora_tile_r" : "lora_tile_a"}, label);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  if (!scratch.intact() || !input.intact() || !aux.intact() || !output.intact())
    fail(label + ": a write past a buffer");
  return output.halves();
}

// Each output of the updated run within its bound of the plain run's plus the correction, and all of them on a line
// of slope one through the corrections.
void checkUpdate(const std::vector<uint16_t> &plain, const std::vector<uint16_t> &updated, const Corrections &want,
                 const std::vector<float> &residual, uint32_t rows, uint32_t columns, const std::string &label) {
  double product = 0, square = 0;
  for (uint64_t i = 0; i < uint64_t{rows} * columns; ++i) {
    const float before = bf16ToFloat(plain[i]), after = bf16ToFloat(updated[i]);
    const double moved = double(after) - before;
    // The two runs' rounding, the sums' own before a residual joined them, and the rounding of t.
    const double bound = ulpBf16(before) + ulpBf16(after) +
                         (residual.empty() ? 0.0 : double(ulpBf16(std::fabs(before) + std::fabs(residual[i])))) +
                         want.bound[i];
    if (!(std::fabs(moved - want.value[i]) <= bound)) {
      fail(label + ": output " + std::to_string(i) + " moved by " + std::to_string(moved) + ", its correction is " +
           std::to_string(want.value[i]) + " within " + std::to_string(bound));
    }
    product += moved * want.value[i];
    square += want.value[i] * want.value[i];
  }
  const double slope = square ? product / square : 1.0;
  if (!(std::fabs(slope - 1.0) <= 0.01)) fail(label + ": the outputs follow the corrections at slope " + std::to_string(slope));
}

// A copy of `p` without its update.
Projection withoutUpdate(Projection p) {
  p.lora = {};
  return p;
}

// One plan of `p` against the same plan of it without its update.
void checkPlan(MetalBackend &backend, const Linear &linear, const LinearPlan &plan, const Projection &p,
               const Update &update, const std::string &label) {
  const LinearWorkload w = plan.workload();
  const std::vector<float> x = activations(w.rows, p.inputSize);
  std::vector<float> residual;
  if (w.epilogue == LinearEpilogue::Residual) residual = activations(w.rows, p.outputSize, kResidualMagnitude);
  const std::vector<uint16_t> plain = run(backend, linear, plan, withoutUpdate(p), x, residual, label);
  const std::vector<uint16_t> updated = run(backend, linear, plan, p, x, residual, label);
  checkUpdate(plain, updated, corrections(p, update, x, w.rows), residual, w.rows, p.outputSize, label);
  // The rows in reverse order take the same values: a row's result depends on no other row's place in the step.
  if (w.rows < 2) return;
  const auto reversed = [&](const std::vector<float> &v, uint32_t width) {
    std::vector<float> r(v.size());
    for (uint32_t row = 0; row < w.rows && !v.empty(); ++row)
      std::copy_n(v.begin() + uint64_t{row} * width, width, r.begin() + uint64_t{w.rows - 1 - row} * width);
    return r;
  };
  const std::vector<uint16_t> back =
      run(backend, linear, plan, p, reversed(x, p.inputSize), reversed(residual, p.outputSize), label);
  for (uint32_t row = 0; row < w.rows; ++row)
    if (!std::equal(updated.begin() + uint64_t{row} * p.outputSize, updated.begin() + uint64_t{row + 1} * p.outputSize,
                    back.begin() + uint64_t{w.rows - 1 - row} * p.outputSize))
      fail(label + ": row " + std::to_string(row) + " takes other values in row " + std::to_string(w.rows - 1 - row));
}

LinearConfig config(LinearTile tile, uint32_t splits) {
  LinearConfig c;
  c.tile = tile;
  c.splits = splits;
  return c;
}

void updates(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t K = 1024, N = 192;
  const Fmt affine = Fmt(GGUF_FMT_AF4G64);
  // The formats' updates differ in nothing but the plain plan's sums: a few of the GGUF, MLX and float families.
  for (const Fmt f : {Q4K, affine, IQ2XXS, Q80, MXFP4, NVFP4}) {
    Projection p = projection({tensor(backend, f, N, K)});
    const Update update = attach(backend, p, 32, {true});
    const bool every = f == Q4K || f == affine || f == IQ2XXS;
    for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual}) {
      const std::string kind = std::string(fmtName(f)) + (epilogue == LinearEpilogue::None ? " plain" : " residual");
      // A decode step's every row count of one lane's verify block, 1 to 16, and of several lanes' together.
      for (const uint32_t rows : {1u, 2u, 3u, 5u, 7u, 8u, 13u, 16u, 24u, 64u, 80u, 128u}) {
        if (!every && rows > 16 && rows != 64) continue;
        for (const uint32_t splits : {1u, 4u})
          checkPlan(backend, linear, Linear::plan({{N, K}, rows, epilogue}, config(LinearTile::GgufStaged, splits),
                                                  FloatOutput::BFloat16),
                    p, update, "staged " + kind + " rows " + std::to_string(rows) + " splits " + std::to_string(splits));
      }
      if (linear.calibration().matmulLanes == MatmulLanes::Quads)
        for (const uint32_t rows : {3u, 5u, 8u, 13u, 16u, 24u, 64u, 72u, 128u}) {
          if (!every && rows > 16 && rows != 64) continue;
          for (const uint32_t splits : {1u, 4u})
            checkPlan(backend, linear, Linear::plan({{N, K}, rows, epilogue}, config(LinearTile::GgufMatrix, splits),
                                                    FloatOutput::BFloat16),
                      p, update,
                      "matrix " + kind + " rows " + std::to_string(rows) + " splits " + std::to_string(splits));
        }
      if (!every) {
        for (const uint32_t rows : {1u, 16u, 200u})
          checkPlan(backend, linear, linear.plan(p, rows, epilogue), p, update,
                    "device plan " + kind + " rows " + std::to_string(rows));
        continue;
      }
      if (quant_register_tensor(f, K))
        checkPlan(backend, linear,
                  Linear::plan({{N, K}, 24, epilogue}, config(LinearTile::GgufRegister, 1), FloatOutput::BFloat16), p,
                  update, "register " + kind);
      // A chunk whose last tile of rows, of the prefill tiles and of the correction's, is not whole.
      checkPlan(backend, linear,
                Linear::plan({{N, K}, 200, epilogue}, config(LinearTile::GgufPrefill, 1), FloatOutput::BFloat16), p,
                update, "prefill " + kind);
      // The device's own plans: of a decode step's rows and of a chunk's, the int8 prefill tile where it runs it.
      for (const uint32_t rows : {1u, 5u, 16u, 200u})
        checkPlan(backend, linear, linear.plan(p, rows, epilogue), p, update,
                  "device plan " + kind + " rows " + std::to_string(rows));
    }
  }
  section("update: one tensor, Q4_K, af4g64 and IQ2_XXS, plain and residual, on the staged and matrix tiles at 1-128 "
          "rows in one and two row groups at 1 and 4 splits, the register tile, the prefill tile at 200 rows and the "
          "device's plans; Q8_0, MXFP4 and NVFP4 at 1-16 and 64 rows and the device's plans");

  // Three tensors of one input, the middle one without a module, at rank 64: a fused projection, which takes no
  // epilogue.
  {
    Projection p = projection({tensor(backend, Q4K, 128, K), tensor(backend, Q4K, 64, K), tensor(backend, Q4K, 64, K)});
    const Update update = attach(backend, p, 64, {true, false, true});
    for (const LinearTile tile : {LinearTile::GgufStaged, LinearTile::GgufRegister})
      checkPlan(backend, linear,
                Linear::plan({{p.outputSize, K}, 16, LinearEpilogue::None}, config(tile, 1), FloatOutput::BFloat16),
                p, update, std::string(tile == LinearTile::GgufStaged ? "staged" : "register") + " fused");
    if (linear.calibration().matmulLanes == MatmulLanes::Quads)
      for (const uint32_t splits : {1u, 4u})
        checkPlan(backend, linear,
                  Linear::plan({{p.outputSize, K}, 16, LinearEpilogue::None}, config(LinearTile::GgufMatrix, splits),
                               FloatOutput::BFloat16),
                  p, update, "matrix fused splits " + std::to_string(splits));
    checkPlan(backend, linear,
              Linear::plan({{p.outputSize, K}, 150, LinearEpilogue::None}, config(LinearTile::GgufPrefill, 1),
                           FloatOutput::BFloat16),
              p, update, "prefill fused");
  }
  section("update: three tensors fused, the middle one without a module, rank 64, on both decode tiles and the "
          "prefill tile");

  // A projection whose last segment is a float one of 40 columns without a module, as a GDN's b|a may be F32, before
  // 24 columns of padding. The standalone update must preserve every float column bit for bit, leave the
  // padding untouched and correct the quantized segment.
  {
    constexpr uint32_t kFloatColumns = 40, kOutputs = 192;
    const std::vector<float> weights = bf16Values(uint64_t{kFloatColumns} * K, 0.05f);
    QuantizedSegment quantized = tensor(backend, Q4K, 128, K),
                     floats = QuantizedSegment::floats(kFloatColumns, K,
                                                       upload(backend, weights.data(), weights.size() * 4));
    quantized.columnOffset = 0;
    floats.columnOffset = 128;
    Projection p(kOutputs, K, BlockWeights{{quantized, floats}});
    const Update update = attach(backend, p, 32, {true, false});
    std::vector<std::pair<std::string, LinearPlan>> plans;
    if (quant_register_tensor(Q4K, K))
      plans.emplace_back("register 24 rows", Linear::plan({{kOutputs, K}, 24, LinearEpilogue::None},
                                                          config(LinearTile::GgufRegister, 1), FloatOutput::BFloat16));
    plans.emplace_back("staged 16 rows", Linear::plan({{kOutputs, K}, 16, LinearEpilogue::None},
                                                      config(LinearTile::GgufStaged, 1), FloatOutput::BFloat16));
    plans.emplace_back("prefill 200 rows", Linear::plan({{kOutputs, K}, 200, LinearEpilogue::None},
                                                        config(LinearTile::GgufPrefill, 1), FloatOutput::BFloat16));
    for (const uint32_t rows : {1u, 16u, 200u})
      plans.emplace_back("device plan " + std::to_string(rows) + " rows", linear.plan(p, rows));
    for (const auto &[what, plan] : plans) {
      const std::string label = "float segment, " + what;
      const uint32_t rows = plan.workload().rows;
      const std::vector<float> x = activations(rows, K);
      const std::vector<uint16_t> plain = run(backend, linear, plan, withoutUpdate(p), x, {}, label),
                                  updated = run(backend, linear, plan, p, x, {}, label);
      const Corrections want = corrections(p, update, x, rows);
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < kOutputs; ++c) {
          const uint64_t i = uint64_t{r} * kOutputs + c;
          if (c >= 128 + kFloatColumns) {
            if (updated[i] != kUnwritten) fail(label + ": writes padding column " + std::to_string(c));
          } else if (c >= 128) {
            if (updated[i] != plain[i]) fail(label + ": float column " + std::to_string(c) + " is not the plain plan's");
          } else {
            const float before = bf16ToFloat(plain[i]), after = bf16ToFloat(updated[i]);
            if (!(std::fabs(double(after) - before - want.value[i]) <= ulpBf16(before) + ulpBf16(after) + want.bound[i]))
              fail(label + ": output " + std::to_string(i) + " does not follow its correction");
          }
        }
    }
  }
  section("update: a projection of a quantized segment with a module and a float one of 40 columns without, before "
          "padding, on the register, staged and prefill tiles and the device's plans");

  // A view of a tensor's leading rows keeps the update over them.
  {
    Projection p = projection({tensor(backend, affine, 256, K)});
    Update update = attach(backend, p, 32, {true});
    const Projection view = p.rows(backend, {{0, 128}});
    update.b.front().resize(uint64_t{128} * update.rank);
    for (const uint32_t rows : {16u, 200u})
      checkPlan(backend, linear, linear.plan(view, rows, LinearEpilogue::None), view, update,
                "leading rows, rows " + std::to_string(rows));
    if (p.leadingInputs(512).lora) fail("a view of leading inputs keeps an update of all the inputs");
  }
  section("update: a view of a tensor's leading rows keeps the update over them, a view of leading inputs none");
}

void zeroUpdate(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t K = 1024, N = 192;
  for (const Fmt f : {Q4K, IQ2XXS}) {
    Projection p = projection({tensor(backend, f, N, K)});
    static_cast<void>(attach(backend, p, 32, {true}, 0.0f));
    const std::string name = fmtName(f);
    for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual})
      for (const uint32_t rows : {24u, 72u, 96u})
        for (const uint32_t splits : {1u, 4u}) {
          const std::vector<float> x = activations(rows, K);
          std::vector<float> residual;
          if (epilogue == LinearEpilogue::Residual) residual = activations(rows, N, kResidualMagnitude);
          const auto check = [&](LinearTile tile, const char *kind) {
            const LinearPlan plan = Linear::plan({{N, K}, rows, epilogue}, config(tile, splits), FloatOutput::BFloat16);
            const std::string label = "zero " + name + " " + kind + (residual.empty() ? " plain" : " residual") +
                                      " rows " + std::to_string(rows) + " splits " + std::to_string(splits);
            const auto plain = run(backend, linear, plan, withoutUpdate(p), x, residual, label);
            const auto updated = run(backend, linear, plan, p, x, residual, label);
            // The base tile can store padding. The standalone epilogue writes only active rows.
            const auto end = updated.begin() + uint64_t{rows} * N;
            const auto mismatch = std::mismatch(updated.begin(), end, plain.begin()).first;
            if (mismatch != end) {
              const auto i = mismatch - updated.begin();
              fail(label + ": changed active row " + std::to_string(i / N) + " column " + std::to_string(i % N) +
                   " from bits " + std::to_string(plain[i]) + " to " + std::to_string(updated[i]));
            }
            const auto tail = std::find_if(end, updated.end(), [](uint16_t v) { return v != kUnwritten; });
            if (tail != updated.end())
              fail(label + ": standalone tile wrote padding row " + std::to_string((tail - updated.begin()) / N));
          };
          check(LinearTile::GgufStaged, "staged");
          if (linear.calibration().matmulLanes == MatmulLanes::Quads) check(LinearTile::GgufMatrix, "matrix");
        }
  }
  section("zero: an update whose B is zero changes no bit of the staged or matrix decode tile's Q4_K and IQ2_XXS rows, "
          "in one row group and two");
}

// The standalone update rounds each output once:
// bf16(S + B t), with the residual bf16(S + B t + r), S the plan's own fp32 sums (its fp32 plan without the update),
// within half a unit of the output past t's rounding, where a second rounding of bf16 sums moves it by up to a unit
// more; and an update below half a unit is kept in expectation (the outputs follow the corrections at slope one),
// where a second rounding loses it. On the register tile at 24 rows and the prefill tile at 200.
void rounding(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t K = 1024, N = 192;
  for (const Fmt f : {Q4K, Fmt(GGUF_FMT_AF4G64)})
    for (const float scale : {0.5f, 1e-3f}) {
      Projection p = projection({tensor(backend, f, N, K)});
      const Update update = attach(backend, p, 32, {true}, scale);
      const Projection plain = withoutUpdate(p);
      for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufPrefill})
        for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual}) {
          if (tile == LinearTile::GgufRegister && !quant_register_tensor(f, K)) continue;
          const uint32_t rows = tile == LinearTile::GgufRegister ? 24 : 200;
          const std::string label = std::string(fmtName(f)) +
                                    (tile == LinearTile::GgufRegister ? " register" : " prefill") +
                                    (epilogue == LinearEpilogue::None ? " plain" : " residual") +
                                    (scale < 0.01f ? ", corrections below half a unit" : "");
          try {
            const LinearPlan plan = Linear::plan({{N, K}, rows, epilogue}, config(tile, 1), FloatOutput::BFloat16);
            const LinearPlan sums = Linear::plan({{N, K}, rows, LinearEpilogue::None}, config(tile, 1),
                                                 FloatOutput::Float32);
            const std::vector<float> x = activations(rows, K);
            std::vector<float> residual;
            if (epilogue == LinearEpilogue::Residual) residual = activations(rows, N, kResidualMagnitude);
            const std::vector<uint16_t> y = run(backend, linear, plan, p, x, residual, label);
            // The plain projection's fp32 sums on the same tile.
            const Scratch scratch(backend, scratchSize(linear, sums, plain, rows));
            const Guarded input = rowsOf(backend, x, K, rows, sums.storageRows());
            const Guarded output(backend, uint64_t{sums.storageRows()} * N * sizeof(float), 0xFF);
            CommandGraph graph;
            static_cast<void>(linear.add(graph, {.input = input.view, .output = output.view,
                                                 .scratch = scratch.bindings()},
                                         plain, sums));
            static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
            const auto *s = static_cast<const float *>(output.view.contents());
            const Corrections want = corrections(p, update, x, rows);
            double product = 0, square = 0;
            for (uint64_t i = 0; i < uint64_t{rows} * N; ++i) {
              const double r = residual.empty() ? 0.0 : residual[i];
              const double exact = double(s[i]) + want.value[i] + r;
              const float got = bf16ToFloat(y[i]);
              // Half a unit of the output, t's rounding and the fp32 sums of the update and the residual.
              const double bound = 0.5 * ulpBf16(got) + want.bound[i] +
                                   std::ldexp(std::fabs(s[i]) + std::fabs(want.value[i]) + std::fabs(r), -22);
              if (!(std::fabs(got - exact) <= bound))
                fail(label + ": output " + std::to_string(i) + " is " + std::to_string(got) + ", one rounding of " +
                     std::to_string(exact) + " within " + std::to_string(bound));
              const double moved = got - double(bf16ToFloat(floatToBf16(float(double(s[i]) + r))));
              product += moved * want.value[i];
              square += want.value[i] * want.value[i];
            }
            if (!(std::fabs(product / square - 1.0) <= 0.15))
              fail(label + ": the outputs follow the corrections at slope " + std::to_string(product / square));
          } catch (const std::exception &e) {
            fail(label + ": " + e.what());
          }
        }
    }
  section("rounding: a plan whose tile leaves the update to a kernel rounds each output once, on the register and "
          "prefill tiles, plain and residual, corrections of about a unit and below half a unit");
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }

// Production plans for short decode steps, two row groups and prefill chunks.
enum class SwiGluUpdates { All, GateOnly, UpOnly };
void swiGlu(MetalBackend &backend, const Linear &linear, StepKind step, SwiGluUpdates updates = SwiGluUpdates::All) {
  constexpr uint32_t hidden = 1024, intermediate = 256;
  const Fmt affine = Fmt(GGUF_FMT_AF4G64);
  Projection gate = projection({tensor(backend, affine, intermediate, hidden)});
  Projection up = projection({tensor(backend, affine, intermediate, hidden)});
  Projection down = projection({tensor(backend, affine, hidden, intermediate)});
  // Updates small enough to leave the gate in the range where silu is far from its floor.
  Update gateUpdate, upUpdate, downUpdate;
  if (updates != SwiGluUpdates::UpOnly) gateUpdate = attach(backend, gate, 32, {true}, 0.25f);
  if (updates != SwiGluUpdates::GateOnly) upUpdate = attach(backend, up, 32, {true});
  if (updates == SwiGluUpdates::All) downUpdate = attach(backend, down, 32, {true});
  const Projection plainGate = withoutUpdate(gate), plainUp = withoutUpdate(up), plainDown = withoutUpdate(down);
  const bool decode = step == StepKind::Decode;
  const std::string which = updates == SwiGluUpdates::GateOnly ? "gate only" :
                            updates == SwiGluUpdates::UpOnly ? "up only" : "gate, up and down";
  std::vector<uint32_t> counts;
  if (updates == SwiGluUpdates::All)
    counts = decode ? std::vector<uint32_t>{1, 2, 80, 128, 200} : std::vector<uint32_t>{16, 200};
  else
    counts = decode ? std::vector<uint32_t>{1, 2, 17} : std::vector<uint32_t>{129};
  for (const uint32_t rows : counts) {
    const std::string label = "SwiGLU " + which + " rows " + std::to_string(rows);
    const std::vector<float> x = activations(rows, hidden), residual = activations(rows, hidden, kResidualMagnitude);
    LinearScratchSize size;
    uint32_t storage = 0;
    for (const Projection *p : {&gate, &up, &down}) {
      size.include(linear.scratchSize(p->shape(), rows));
      storage = std::max(storage, linear.storageRows(rows, p->shape()));
    }
    const Scratch scratch(backend, size);
    const Guarded normalized = rowsOf(backend, x, hidden, rows, storage);
    const Guarded residualRows = rowsOf(backend, residual, hidden, rows, storage);
    const uint64_t wide = uint64_t{storage} * intermediate * 2, narrow = uint64_t{storage} * hidden * 2;
    const Guarded gateScratch(backend, wide, 0xFF), intermediateRows(backend, wide, 0xFF), output(backend, narrow, 0xFF);
    const PrefillFfnBuffers buffers{normalized.view, gateScratch.view, intermediateRows.view, scratch.bindings()};
    CommandGraph graph;
    linear.addSwiGlu(graph, {&gate, &up, &down}, buffers, residualRows.view, output.view, rows);
    const bool paired = std::ranges::any_of(graph.dispatches(), [](const auto &d) {
      return d.pipelineName == "lora_pair_finish" || d.pipelineName == "lora_pair_tile";
    });
    if (paired)
      requireUpdates(graph, {"lora_tile_r"}, label);
    else if (updates == SwiGluUpdates::All)
      requireUpdates(graph, {"lora_tile_a", "lora_tile_g", "lora_tile_r"}, label);
    else
      requireUpdates(graph, {updates == SwiGluUpdates::GateOnly ? "lora_tile_a" : "lora_tile_g"}, label, false);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    if (!scratch.intact() || !normalized.intact() || !residualRows.intact() || !gateScratch.intact() ||
        !intermediateRows.intact() || !output.intact())
      fail(label + ": a write past a buffer");
    const std::vector<uint16_t> h = intermediateRows.halves(), y = output.halves();
    // The plain plans' sums of gate and up.
    const std::vector<uint16_t> g0 = run(backend, linear, linear.plan(plainGate, rows), plainGate, x, {}, label),
                                u0 = run(backend, linear, linear.plan(plainUp, rows), plainUp, x, {}, label);
    const Corrections dg = corrections(gate, gateUpdate, x, rows), du = corrections(up, upUpdate, x, rows);
    const auto g1 = gateScratch.halves();
    if (!paired) {
      if (gate.lora)
        checkUpdate(g0, g1, dg, {}, rows, intermediate, label + " gate");
      else if (!std::equal(g0.begin(), g0.begin() + uint64_t{rows} * intermediate, g1.begin()))
        fail(label + ": the unadapted gate changed");
    }
    std::vector<float> intermediateValues(uint64_t{rows} * intermediate);
    for (uint64_t i = 0; i < uint64_t{rows} * intermediate; ++i) {
      const double g = bf16ToFloat(g0[i]) + dg.value[i], u = bf16ToFloat(u0[i]) + du.value[i];
      // The sums' rounding and t's move gate and up; silu's slope is at most 1.1.
      const double gBound = ulpBf16(bf16ToFloat(g0[i])) + dg.bound[i], uBound = ulpBf16(bf16ToFloat(u0[i])) + du.bound[i];
      const double want = u * silu(g);
      const double bound = std::fabs(silu(g)) * uBound + 1.1 * (std::fabs(u) + uBound) * gBound +
                           ulpBf16(float(want)) + 1e-3 * std::fabs(want);
      const float got = bf16ToFloat(h[i]);
      if (!(std::fabs(got - want) <= bound))
        fail(label + ": intermediate " + std::to_string(i) + " is " + std::to_string(got) + ", not " +
             std::to_string(want) + " within " + std::to_string(bound));
      intermediateValues[i] = got;
    }
    // Down over the rows the pair wrote: the residual projection's without its update, plus the update.
    const std::vector<uint16_t> y0 =
        run(backend, linear, linear.plan(plainDown, rows, LinearEpilogue::Residual), plainDown, intermediateValues,
            residual, label);
    if (down.lora)
      checkUpdate(y0, y, corrections(down, downUpdate, intermediateValues, rows), residual, rows, hidden, label + " down");
    else if (!std::equal(y0.begin(), y0.begin() + uint64_t{rows} * hidden, y.begin()))
      fail(label + ": the unadapted residual projection changed");
    // The prefill tiles compute their last row group's padding rows into the storage rows, and no reader reads them
    // (the storage contract in ops/Linear.hpp; storing only the chunk's rows is a measured pessimization, see the dense
    // instances in gguf_linear.metal), so the unwritten check starts past the padding.
    const uint32_t padded = prefillStorageRows(rows);
    for (uint64_t i = uint64_t{padded} * intermediate; h.size() > i; ++i)
      if (h[i] != kUnwritten && step == StepKind::Prefill && rows > kMaximumDecodeTileRows) {
        fail(label + ": writes intermediate rows past the chunk's padding");
        break;
      }
  }
  section("SwiGLU: " + which + (decode ? " in decode" : linear.int8Activations() == Int8Activations::Off
                                                           ? " in bf16 prefill" : " in prefill"));
}
void float32Head(MetalBackend &backend) {
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  constexpr uint32_t rows = 2, N = 192, K = 1024;
  Projection p = projection({tensor(backend, Fmt(GGUF_FMT_AF4G64), N, K)});
  const Update update = attach(backend, p, 32, {true});
  p.destination = FloatOutput::Float32;
  const LinearPlan plan = linear.plan(p, rows);
  if (plan.destination() != FloatOutput::Float32) fail("fp32 head: its plan is not an fp32 plan");
  if (linear.scratchSize(p.shape(), rows).loraRows != 0)
    fail("fp32 head: the fp32 shape reserves loraRows scratch it never uses");
  const auto x = activations(rows, K);
  const Corrections want = corrections(p, update, x, rows);
  const auto plain = withoutUpdate(p);
  const auto runF32 = [&](const Projection &proj) {
    const Scratch scratch(backend, scratchSize(linear, plan, proj, rows));
    const Guarded input = rowsOf(backend, x, K, rows, plan.storageRows());
    const Guarded output(backend, uint64_t{plan.storageRows()} * N * sizeof(float), 0xFF);
    CommandGraph graph;
    (void)linear.add(graph, {.input = input.view, .output = output.view, .scratch = scratch.bindings()}, proj, plan);
    (void)backend.submitCommandAsync(graph.dispatches()).wait();
    if (!scratch.intact() || !input.intact() || !output.intact()) fail("fp32 head: a write past a buffer");
    const float *values = (const float *)output.view.contents();
    return std::vector(values, values + rows * N);
  };
  const auto plainRows = runF32(plain);
  const auto updatedRows = runF32(p);
  for (uint64_t i = 0; uint64_t{rows} * N > i; ++i) {
    const double value = double(plainRows[i]) + want.value[i];
    const double tol = want.bound[i] + ulpBf16(float(value)) + 1e-3 * std::fabs(value) + 1e-4;
    if (!std::isfinite(updatedRows[i]) || std::fabs(double(updatedRows[i]) - value) > tol)
      fail("fp32 head: output " + std::to_string(i) + " is not the plain rows plus the correction");
  }
  section("fp32 head: an fp32 destination's LoRA update adds to its fp32 rows in place, with no loraRows scratch");
}


// ---------------------------------------------------------------- forced decode plans
// The gate of an updated pair has its own plan and writes bf16 rows for UpWithGate.
std::vector<float> runValues(MetalBackend &backend, const Linear &linear, const LinearPlan &plan, const Projection &p,
                             const Projection *gate, const std::vector<float> &x, const std::vector<float> &residual,
                             const std::string &label) {
  const LinearWorkload w = plan.workload();
  const uint32_t storage = plan.storageRows();
  LinearScratchSize size = scratchSize(linear, plan, p, w.rows);
  const auto gatePlan = [&] {
    return Linear::plan({w.matrix, w.rows, LinearEpilogue::None},
                        config(LinearTile::GgufColumn, plan.configuration().splits), FloatOutput::BFloat16);
  };
  if (gate) size.include(scratchSize(linear, gatePlan(), *gate, w.rows));
  const Scratch scratch(backend, size);
  const Guarded input = rowsOf(backend, x, p.inputSize, w.rows, storage);
  const Guarded aux = rowsOf(backend, residual, p.outputSize, residual.empty() ? 0 : w.rows,
                             residual.empty() ? 0 : storage);
  const bool float32 = plan.destination() == FloatOutput::Float32;
  const Guarded output(backend, uint64_t{storage} * p.outputSize * (float32 ? 4 : 2), 0xFF);
  const Guarded gateScratch(backend, plan.gateScratchBytes(), 0xFF);
  CommandGraph graph;
  if (gate)
    static_cast<void>(linear.add(graph, {.input = input.view, .output = gateScratch.view, .scratch = scratch.bindings()},
                                 *gate, gatePlan()));
  static_cast<void>(linear.add(graph,
                               {.input = input.view, .output = output.view, .residual = aux.view,
                                .gateScratch = gateScratch.view, .scratch = scratch.bindings()},
                               p, plan));
  if (gate && gate->lora)
    requireUpdates(graph, {"lora_tile_a", "lora_tile_g"}, label);
  else if (p.lora)
    requireUpdates(graph, {gate ? "lora_tile_g" : float32 ? "lora_tile_a_f32"
                                 : w.epilogue == LinearEpilogue::Residual ? "lora_tile_r" : "lora_tile_a"}, label);
  else
    requireUpdates(graph, {}, label);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  if (!scratch.intact() || !input.intact() || !aux.intact() || !output.intact() || !gateScratch.intact())
    fail(label + ": a write past a buffer");
  const uint64_t count = uint64_t{w.rows} * p.outputSize;
  std::vector<float> values(count);
  for (uint64_t i = 0; i < count; ++i)
    values[i] = float32 ? static_cast<const float *>(output.view.contents())[i]
                        : bf16ToFloat(static_cast<const uint16_t *>(output.view.contents())[i]);
  return values;
}

// Each output of an fp32 plan within the rounding of t of the plain plan's plus the fp64 correction.
void checkFloat32(const std::vector<float> &plain, const std::vector<float> &updated, const Corrections &want,
                  const std::string &label) {
  for (size_t i = 0; i < plain.size(); ++i) {
    const double value = double(plain[i]) + want.value[i];
    const double tol = want.bound[i] + 1e-5 * (std::fabs(plain[i]) + std::fabs(want.value[i])) + 1e-5;
    if (!std::isfinite(updated[i]) || !(std::fabs(double(updated[i]) - value) <= tol))
      fail(label + ": output " + std::to_string(i) + " is " + std::to_string(updated[i]) + ", not " +
           std::to_string(value) + " within " + std::to_string(tol));
  }
}

// Column and matrix plans of `p` at `rank` (of `live` ranks): the outputs the plain plan's plus the correction, the
// update added after the plan, and with B zero every bit the plain plan's.
void tileCase(MetalBackend &backend, const Linear &linear, const LinearPlan &plan, const Projection &bare,
              const std::vector<bool> &updated, uint32_t rank, uint32_t live, const std::string &label) {
  const LinearWorkload w = plan.workload();
  Projection p = bare;
  // B of a few ranks scaled to a correction of many's size, which stands above the outputs' rounding.
  const Update update = attach(backend, p, rank, updated, live ? 0.5f * float(std::max(1u, 32u / live)) : 0.5f, live);
  Projection zero = bare;
  static_cast<void>(attach(backend, zero, rank, updated, 0.0f, live));
  const std::vector<float> x = activations(w.rows, p.inputSize);
  std::vector<float> residual;
  if (w.epilogue == LinearEpilogue::Residual) residual = activations(w.rows, p.outputSize, kResidualMagnitude);
  const auto plain = runValues(backend, linear, plan, bare, nullptr, x, residual, label);
  const auto ran = runValues(backend, linear, plan, p, nullptr, x, residual, label);
  const Corrections want = corrections(p, update, x, w.rows);
  if (plan.destination() == FloatOutput::Float32) {
    checkFloat32(plain, ran, want, label);
  } else {
    std::vector<uint16_t> before(plain.size()), after(ran.size());
    for (size_t i = 0; i < before.size(); ++i) {
      before[i] = floatToBf16(plain[i]);
      after[i] = floatToBf16(ran[i]);
    }
    checkUpdate(before, after, want, residual, w.rows, p.outputSize, label);
  }
  const auto zeros = runValues(backend, linear, plan, zero, nullptr, x, residual, label + " B zero");
  for (size_t i = 0; i < plain.size(); ++i)
    if (std::bit_cast<uint32_t>(zeros[i]) != std::bit_cast<uint32_t>(plain[i])) {
      fail(label + ": an update whose B is zero changes output " + std::to_string(i));
      break;
    }
}

// Force the column gate and a staged UpWithGate at matching K splits.
void gateUpCase(MetalBackend &backend, const Linear &linear, uint32_t rows, uint32_t splits, bool gateUpdated,
                const std::string &label) {
  constexpr uint32_t K = 2048, N = 192;
  const Fmt affine = Fmt(GGUF_FMT_AF4G64);
  const Projection bareGate = projection({tensor(backend, affine, N, K)}), bareUp = projection({tensor(backend, affine, N, K)});
  Projection gate = bareGate, up = bareUp, zeroGate = bareGate, zeroUp = bareUp;
  // A gate without a module holds no update.
  const Update gateUpdate = gateUpdated ? attach(backend, gate, 32, {true}, 0.25f) : Update{};
  const Update upUpdate = attach(backend, up, 32, {true});
  if (gateUpdated) static_cast<void>(attach(backend, zeroGate, 32, {true}, 0.0f));
  static_cast<void>(attach(backend, zeroUp, 32, {true}, 0.0f));
  const LinearPlan plan = Linear::plan({{N, K}, rows, LinearEpilogue::UpWithGate},
                                       config(LinearTile::GgufStaged, splits), FloatOutput::BFloat16);
  const std::vector<float> x = activations(rows, K);
  const auto plain = runValues(backend, linear, plan, bareUp, &bareGate, x, {}, label);
  const auto ran = runValues(backend, linear, plan, up, &gate, x, {}, label);
  const LinearPlan single = Linear::plan({{N, K}, rows, LinearEpilogue::None}, config(LinearTile::GgufColumn, splits),
                                         FloatOutput::BFloat16);
  const auto g0 = runValues(backend, linear, single, bareGate, nullptr, x, {}, label),
            u0 = runValues(backend, linear,
                           Linear::plan({{N, K}, rows, LinearEpilogue::None}, plan.configuration(), FloatOutput::BFloat16),
                           bareUp, nullptr, x, {}, label);
  const Corrections dg = gateUpdated ? corrections(gate, gateUpdate, x, rows)
                                     : Corrections{std::vector<double>(uint64_t{rows} * N), std::vector<double>(uint64_t{rows} * N)};
  const Corrections du = corrections(up, upUpdate, x, rows);
  for (uint64_t i = 0; i < uint64_t{rows} * N; ++i) {
    const double g = g0[i] + dg.value[i], u = u0[i] + du.value[i];
    const double gBound = ulpBf16(g0[i]) + dg.bound[i], uBound = ulpBf16(u0[i]) + du.bound[i];
    const double want = u * silu(g);
    const double bound = std::fabs(silu(g)) * uBound + 1.1 * (std::fabs(u) + uBound) * gBound + ulpBf16(float(want)) +
                         1e-3 * std::fabs(want);
    if (!(std::fabs(ran[i] - want) <= bound)) {
      fail(label + ": intermediate " + std::to_string(i) + " is " + std::to_string(ran[i]) + ", not " +
           std::to_string(want) + " within " + std::to_string(bound));
      break;
    }
  }
  const auto zeros = runValues(backend, linear, plan, zeroUp, &zeroGate, x, {}, label + " B zero");
  if (zeros != plain) fail(label + ": an update whose B is zero changes the pass's rows");
}

// Exercise the public gate/up entry point rather than a hand-built linear plan.
void pairedGateUp(MetalBackend &backend) {
  constexpr uint32_t K = 1024, N = 768;
  for (const uint32_t rows : {1u, 2u, 8u, 64u})
    for (const bool explicitOwners : {false, true}) {
      const bool wide = rows == 64, staged = rows == 8;
      auto device = backend.capabilities();
      if (staged || wide) device.appleGpuFamily = 10;
      const Linear linear(device, wide ? Int8Activations::EveryStep : Int8Activations::On, StepKind::Decode);
      const auto fmt = staged ? PQ20 : Q4K;
      Projection gate = projection({wide ? uniformQ4K(backend, N, K) : tensor(backend, fmt, N, K)}),
                 up = projection({wide ? uniformQ4K(backend, N, K) : tensor(backend, fmt, N, K)});
      if (staged) {
        const std::vector<int8_t> signs(K, 1);
        gate.rotation.signs = up.rotation.signs = upload(backend, signs.data(), K);
      }
      const Projection bareGate = gate, bareUp = up;
      if (wide) {
        const auto selected = linear.plan(bareUp, rows, LinearEpilogue::GateUp, &bareGate);
        if (selected.configuration().tile != LinearTile::GgufPrefillInt8)
          fail("wide uniform gate/up did not select the int8 prefill tile");
      }
      const Update dg = attach(backend, gate, 32, {true}, 0.25f);
      const Update du = attach(backend, up, 64, {true}, 0.25f);
      Projection zeroGate = bareGate, zeroUp = bareUp;
      static_cast<void>(attach(backend, zeroGate, 32, {true}, 0.0f));
      static_cast<void>(attach(backend, zeroUp, 64, {true}, 0.0f));
      const auto x = activations(rows, K);
      LinearScratchSize size = linear.scratchSize(gate.shape(), rows);
      size.include(linear.scratchSize(up.shape(), rows));
      const uint32_t storage = std::max(linear.storageRows(rows, gate.shape()), linear.storageRows(rows, up.shape()));
      const Guarded input = rowsOf(backend, x, K, rows, storage);
      if (wide) {
        const Linear normal(device, Int8Activations::On, StepKind::Decode);
        const auto normalScratch = normal.scratchSize(up.shape(), rows);
        if (normalScratch.loraRows != uint64_t{rows} * N * sizeof(float) ||
            normalScratch.loraDown != std::max(lora::rowsBytes(rows, up.lora.values()),
                                                2 * lora::rowsBytes(std::min(rows, kMaximumPairRows), up.lora.values())))
          fail("reserved wide-pair scratch without a wide-pair kernel");
        Projection shortK = projection({uniformQ4K(backend, N, 256)});
        static_cast<void>(attach(backend, shortK, 64, {true}));
        const auto shortScratch = linear.scratchSize(shortK.shape(), rows);
        const auto shortNormal = normal.scratchSize(shortK.shape(), rows);
        if (shortScratch.loraDown != shortNormal.loraDown || shortScratch.loraRows != shortNormal.loraRows)
          fail("ineligible K256 reserved wide-pair scratch");
        const auto partialScratch = linear.scratchSize(up.shape(), kMatrixGroupRows);
        if (partialScratch.loraDown < 2 * lora::rowsBytes(kMatrixGroupRows, up.lora.values()) ||
            partialScratch.loraRows < uint64_t{2} * kMatrixGroupRows * N * sizeof(float))
          fail("wide-pair partial chunk scratch is too small");
        const Linear prefill(device, Int8Activations::EveryStep, StepKind::Prefill);
        Projection mixed = projection({tensor(backend, Q4K, N, K)});
        static_cast<void>(attach(backend, mixed, 64, {true}));
        auto extent = size;
        extent.include(prefill.scratchSize(gate.shape(), rows));
        extent.include(prefill.scratchSize(up.shape(), rows));
        extent.include(linear.scratchSize(mixed.shape(), rows));
        const Scratch scratch(backend, extent);
        const Guarded gateScratch(backend, uint64_t{storage} * N * 2, 0xFF);
        const Guarded output(backend, uint64_t{storage} * N * 2, 0xFF);
        for (const auto &[engine, other] : {std::pair{&prefill, &up}, std::pair{&linear, &mixed}}) {
          CommandGraph graph;
          engine->addGateUp(graph, {&gate, other, nullptr},
                            {input.view, gateScratch.view, output.view, scratch.bindings()}, rows);
          if (std::ranges::any_of(graph.dispatches(),
                                  [](const auto &d) {
                                    return d.pipelineName == "lora_pair_finish" || d.pipelineName == "lora_pair_tile";
                                  }))
            fail("wide prefill or mixed-format update bypassed separate fallback");
        }
      }
      const auto runPair = [&](const Projection &g, const Projection &u, bool owners, bool expectPair) {
        auto extent = size;
        if (expectPair)
          extent.loraDown = uint64_t{(rows + 31) / 32 * 32} * (g.lora.values() + u.lora.values()) * 2;
        const Scratch scratch(backend, extent);
        const Guarded gateScratch(backend, uint64_t{storage} * N * 2, 0xFF);
        const Guarded output(backend, uint64_t{storage} * N * 2, 0xFF);
        const LinearLoraRows go{rows, &g.lora}, uo{rows, &u.lora};
        const SwiGluLoraRows groups{.gate = owners ? std::span(&go, 1) : std::span<const LinearLoraRows>{},
                                    .up = owners ? std::span(&uo, 1) : std::span<const LinearLoraRows>{}};
        const Projection plainG = withoutUpdate(g), plainU = withoutUpdate(u);
        CommandGraph graph;
        if (expectPair) {
          CommandGraph invalid;
          test::rejects([&] {
            linear.addGateUp(invalid, {&g, &u, nullptr},
                             {input.view, gateScratch.view, output.view.view(0, uint64_t{rows} * N * 2 - 2),
                              scratch.bindings()}, rows, 0, {});
          }, "paired LoRA output", "short output accepted");
          if (!invalid.dispatches().empty()) fail("short output recorded work");
          const auto selected = linear.plan(u, rows, LinearEpilogue::GateUp, &g);
          test::rejects([&] {
            linear.addGateUp(invalid, {&g, &u, nullptr},
                             {input.view.view(0, uint64_t{selected.storageRows()} * K * 2 - 2), gateScratch.view,
                              output.view, scratch.bindings()}, rows);
          }, "projection input", "short input accepted");
          if (!invalid.dispatches().empty()) fail("short input recorded work");
        }
        linear.addGateUp(graph, {owners ? &plainG : &g, owners ? &plainU : &u, nullptr},
                         {input.view, gateScratch.view, output.view, scratch.bindings()}, rows, 0, {}, groups);
        const auto count = [&](std::string_view name) {
          return std::ranges::count_if(graph.dispatches(), [&](const auto &d) { return d.pipelineName == name; });
        };
        const char *raw = wide ? "gguf_prefill_int8_q4ku_a_f32"
                               : staged ? "gguf_decode_int8_pq20_m16_gate_up_f32" : "gguf_column_gate_up_f32";
        if ((count(wide ? "lora_pair_tile" : "lora_pair_finish") == 1) != expectPair ||
            (expectPair && (count(raw) != 1 || count("gguf_float_few_bf16_bf16") != 1)))
          fail("paired gate/up dispatch selection");
        if (wide) {
          const char *name = expectPair ? raw : "gguf_prefill_int8_q4ku_a";
          if (expectPair || (!g.lora && !u.lora && !owners)) {
            const auto ds = graph.dispatches();
            const auto it = std::ranges::find_if(ds, [&](const auto &d) { return d.pipelineName == name; });
            if (it == ds.end() || it->constants.size() <= GGUF_CONSTANT_PREFILL_INT8_PAIR ||
                it->constants[GGUF_CONSTANT_PREFILL_INT8_PAIR] != 1)
              fail("wide gate/up did not dispatch the paired int8 tile");
          }
        }
        if ((staged || wide) && backend.capabilities().appleGpuFamily < 10) return std::vector<uint16_t>{};
        static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
        if (!scratch.intact() || !input.intact() || !gateScratch.intact() || !output.intact())
          fail("paired gate/up wrote past a buffer");
        return output.halves();
      };
      const auto plain = runPair(bareGate, bareUp, false, false);
      const auto zero = runPair(zeroGate, zeroUp, explicitOwners, true);
      const auto gateZero = runPair(zeroGate, bareUp, explicitOwners, true);
      const auto upZero = runPair(bareGate, zeroUp, explicitOwners, true);
      const auto actual = runPair(gate, up, explicitOwners, true);
      const auto gateOnly = runPair(gate, bareUp, explicitOwners, true);
      const auto upOnly = runPair(bareGate, up, explicitOwners, true);
      const auto gateWithInertUp = runPair(gate, zeroUp, explicitOwners, true);
      const auto upWithInertGate = runPair(zeroGate, up, explicitOwners, true);
      if ((staged || wide) && backend.capabilities().appleGpuFamily < 10) continue;
      for (const auto *v : {&zero, &gateZero, &upZero})
        if (!std::equal(plain.begin(), plain.begin() + uint64_t{rows} * N, v->begin()))
          fail("paired gate/up zero updates changed the base result");
      if (!std::equal(gateOnly.begin(), gateOnly.begin() + uint64_t{rows} * N, gateWithInertUp.begin()) ||
          !std::equal(upOnly.begin(), upOnly.begin() + uint64_t{rows} * N, upWithInertGate.begin()))
        fail("paired gate/up inert opposite update changed the result");
      const auto g0 = run(backend, linear, linear.plan(bareGate, rows), bareGate, x, {}, "paired gate base");
      const auto u0 = run(backend, linear, linear.plan(bareUp, rows), bareUp, x, {}, "paired up base");
      const auto gc = corrections(gate, dg, x, rows), uc = corrections(up, du, x, rows);
      for (uint64_t i = 0; i < uint64_t{rows} * N; ++i) {
        const double g = bf16ToFloat(g0[i]) + gc.value[i], u = bf16ToFloat(u0[i]) + uc.value[i];
        const double gb = ulpBf16(bf16ToFloat(g0[i])) + gc.bound[i];
        const double ub = ulpBf16(bf16ToFloat(u0[i])) + uc.bound[i];
        const double want = u * silu(g);
        const double bound = std::fabs(silu(g)) * ub + 1.1 * (std::fabs(u) + ub) * gb +
                             ulpBf16(float(want)) + 1e-3 * std::fabs(want);
        if (!(std::fabs(bf16ToFloat(actual[i]) - want) <= bound)) {
          fail("paired gate/up correction at " + std::to_string(i));
          break;
        }
      }
      if (!staged && !wide) {
        Projection pg(N, K, BlockWeights{{tensor(backend, Q4K, 512, K)}}),
                   pu(N, K, BlockWeights{{tensor(backend, Q4K, 512, K)}});
        static_cast<void>(attach(backend, pg, 32, {true}));
        static_cast<void>(attach(backend, pu, 64, {true}));
        const auto padded = runPair(pg, pu, explicitOwners, false);
        for (uint32_t r = 0; r < rows; ++r)
          if (!std::all_of(padded.begin() + r * N + 512, padded.begin() + (r + 1) * N,
                           [](uint16_t v) { return v == kUnwritten; })) fail("padding was overwritten");
      }
    }
  section("paired gate/up: column, staged and wide int8 selection, output bounds, compact rank scratch and padding");
}

// The short finish's eight lanes retain the unit term; serial accumulation loses it.
void pairedCancellation(MetalBackend &backend) {
  constexpr uint32_t K = 1024, N = 768, rank = 32;
  const auto uniform = [&](float scale) {
    std::vector<uint8_t> codes(uint64_t{N} * K / 2, 0x11);
    std::vector<_Float16> meta(uint64_t{N} * (K / 256) * 2);
    for (size_t i = 0; i < meta.size(); i += 2) meta[i] = scale;
    auto segment = QuantizedSegment::planes(Q4K, N, K, upload(backend, codes.data(), codes.size()), {},
                                            upload(backend, meta.data(), meta.size() * sizeof(meta[0])));
    segment.codes = QuantizedSegment::Codes::Uniform;
    return projection({std::move(segment)});
  };
  Projection gate = uniform(0), up = uniform(1);
  std::vector<float> a(rank * K), b(N * rank);
  for (uint32_t j = 0; j < rank; ++j) a[j * K] = 1;
  for (uint32_t c = 0; c < N; ++c) {
    b[c * rank] = 0x1p25f;
    b[c * rank + 1] = 1;
    b[c * rank + 2] = -0x1p25f;
  }
  ProjectionLora update;
  update.rank = rank;
  update.slots = 1;
  update.a = QuantizedSegment::rows(GGUF_FMT_BF16, rank, K, bf16Buffer(backend, a));
  update.segments = {{bf16Buffer(backend, b), 0}};
  gate.lora = update;
  static_cast<void>(attach(backend, up, rank, {true}, 0.0f));

  for (const uint32_t rows : {1u, 64u}) {
    const bool wide = rows > 16;
    auto device = backend.capabilities();
    if (wide) device.appleGpuFamily = 10;
    const Linear linear(device, wide ? Int8Activations::EveryStep : Int8Activations::On, StepKind::Decode);
    const uint32_t storage = std::max(linear.storageRows(rows, gate.shape()), linear.storageRows(rows, up.shape()));
    std::vector<float> x(uint64_t{rows} * K);
    for (uint32_t r = 0; r < rows; ++r) x[uint64_t{r} * K] = 1;
    const Guarded input = rowsOf(backend, x, K, rows, storage);
    auto size = linear.scratchSize(gate.shape(), rows);
    size.include(linear.scratchSize(up.shape(), rows));
    size.loraDown = std::max(size.loraDown, uint64_t{(rows + 31) / 32 * 32} * 2 * rank * 2);
    const auto execute = [&](const Projection &u, bool paired) {
      const Scratch scratch(backend, size);
      const Guarded gateRows(backend, uint64_t{storage} * N * 2, 0xFF);
      const Guarded output(backend, uint64_t{storage} * N * 2, 0xFF);
      CommandGraph graph;
      linear.addGateUp(graph, {&gate, &u, nullptr}, {input.view, gateRows.view, output.view, scratch.bindings()}, rows);
      const auto has = [&](std::string_view name) {
        return std::ranges::any_of(graph.dispatches(), [&](const auto &d) { return d.pipelineName == name; });
      };
      if (has(wide ? "lora_pair_tile" : "lora_pair_finish") != paired)
        fail("cancellation: paired dispatch selection");
      if (!paired && !has(wide ? "lora_tile_a" : "lora_short_a"))
        fail("cancellation: separate gate finish selection");
      if (wide && backend.capabilities().appleGpuFamily < 10) return std::vector<uint16_t>{};
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      if (!scratch.intact() || !input.intact() || !gateRows.intact() || !output.intact())
        fail("cancellation: a write past a buffer");
      return output.halves();
    };
    const auto actual = execute(up, true);
    const auto oneSided = execute(withoutUpdate(up), true);
    const auto independent = [&] {
      const Scratch scratch(backend, size);
      const Guarded gateRows(backend, uint64_t{storage} * N * 2, 0xFF);
      const Guarded output(backend, uint64_t{storage} * N * 2, 0xFF);
      const Projection bareUp = withoutUpdate(up);
      CommandGraph graph;
      linear.add(graph, {.input = input.view, .output = gateRows.view, .scratch = scratch.bindings()},
                 gate, linear.plan(gate, rows));
      linear.add(graph, {.input = input.view, .output = output.view, .gateScratch = gateRows.view,
                         .scratch = scratch.bindings()},
                 bareUp, linear.plan(bareUp, rows, LinearEpilogue::UpWithGate));
      if (std::ranges::count_if(graph.dispatches(), [&](const auto &d) {
            return d.pipelineName == (wide ? "lora_tile_a" : "lora_short_a");
          }) != 1)
        fail("cancellation: independent gate finisher selection");
      if (wide && backend.capabilities().appleGpuFamily < 10) return std::vector<uint16_t>{};
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      if (!scratch.intact() || !input.intact() || !gateRows.intact() || !output.intact())
        fail("cancellation: independent projections wrote past a buffer");
      return output.halves();
    }();
    if (wide && backend.capabilities().appleGpuFamily < 10) continue;
    if (!std::equal(actual.begin(), actual.begin() + uint64_t{rows} * N, oneSided.begin()))
      fail("cancellation: paired and one-sided output bits differ at " + std::to_string(rows) + " rows");
    if (!std::equal(actual.begin(), actual.begin() + uint64_t{rows} * N, independent.begin()))
      fail("cancellation: paired and independent output bits differ at " + std::to_string(rows) + " rows");
    if (!wide && !std::all_of(actual.begin(), actual.begin() + uint64_t{rows} * N,
                              [](uint16_t v) { return v == floatToBf16(float(silu(1.0))); }))
      fail("cancellation: expected nonzero SiLU(1) with a unit up projection");
  }
  section("gate/up cancellation: short and wide finish match separate updates");
}

// Exercise the paired short finisher independently of base-plan selection: a serial B sum loses the unit term.
void pairedFinishCancellation(MetalBackend &backend) {
  constexpr uint32_t N = 32, rank = 32;
  std::vector<float> sums(2 * N), t(rank, 1), gateB(N * rank), upB(N * rank);
  std::fill(sums.begin() + N, sums.end(), 1.0f);
  for (uint32_t c = 0; c < N; ++c) {
    gateB[c * rank] = 0x1p25f;
    gateB[c * rank + 1] = 1;
    gateB[c * rank + 2] = -0x1p25f;
  }
  const auto base = upload(backend, sums.data(), sums.size() * sizeof(float));
  const auto down = bf16Buffer(backend, t), gb = bf16Buffer(backend, gateB), ub = bf16Buffer(backend, upB);
  const Guarded output(backend, N * sizeof(uint16_t), 0xFF);
  CommandGraph graph;
  graph.add("lora_pair_finish", {base, down, gb, down, ub, output.view},
            LoraPairParams{1, N, rank, rank, 0, rank, rank, 0}, {1, 1, 1}, {256, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto actual = output.halves();
  const uint16_t expected = floatToBf16(float(silu(1.0)));
  if (!output.intact() || !std::all_of(actual.begin(), actual.end(),
                                       [expected](uint16_t v) { return v == expected; }))
    fail("paired short finish: B reduction lost the unit contribution");
  section("paired short finish cancellation: independent unit-sum oracle");
}

// The bare pair folds groups in order, unlike the standalone plan's two interleaved partitions.
void wideBaseCancellation(MetalBackend &backend) {
  constexpr uint32_t K = 16384, N = 1280, rows = 64, rank = 32;
  std::vector<uint8_t> codes(uint64_t{N} * K / 2, 0x11);
  std::vector<_Float16> meta(uint64_t{N} * (K / 256) * 2);
  for (size_t i = 0; i < meta.size(); i += 2) meta[i] = 1;
  auto segment = QuantizedSegment::planes(Q4K, N, K, upload(backend, codes.data(), codes.size()), {},
                                           upload(backend, meta.data(), meta.size() * sizeof(meta[0])));
  segment.codes = QuantizedSegment::Codes::Uniform;
  const Projection bareGate = projection({segment}), bareUp = projection({segment});
  std::vector<float> a(rank * K), b(N * rank), zeroB(N * rank);
  a[256] = 1;
  for (uint32_t c = 0; c < N; ++c) b[c * rank] = 1;
  ProjectionLora update;
  update.rank = rank;
  update.slots = 1;
  update.a = QuantizedSegment::rows(GGUF_FMT_BF16, rank, K, bf16Buffer(backend, a));
  update.segments = {{bf16Buffer(backend, b), 0}};
  Projection gate = bareGate, up = bareUp, zeroGate = bareGate, zeroUp = bareUp;
  gate.lora = up.lora = update;
  update.segments[0].b = bf16Buffer(backend, zeroB);
  zeroGate.lora = zeroUp.lora = update;
  auto device = backend.capabilities();
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 2;
  const Linear linear(device, Int8Activations::EveryStep, StepKind::Decode);
  const auto standalone = linear.plan(bareUp, rows, LinearEpilogue::UpWithGate);
  const auto paired = linear.plan(bareUp, rows, LinearEpilogue::GateUp, &bareGate);
  if (standalone.configuration().tile != LinearTile::GgufPrefillInt8 ||
      standalone.configuration().splits != 2 || paired.configuration().splits != 1)
    fail("wide base cancellation: expected two-way standalone and one-way paired sums");
  const uint32_t storage = linear.storageRows(rows, gate.shape());
  std::vector<float> x(uint64_t{rows} * K);
  for (uint32_t r = 0; r < rows; ++r) {
    x[uint64_t{r} * K] = 127.0f * 0x1p19f;
    x[uint64_t{r} * K + 64] = 1;
    x[uint64_t{r} * K + 128] = -127.0f * 0x1p19f;
    x[uint64_t{r} * K + 256] = 1;
  }
  // The large groups quantize with the exact scale 2^19; 127 * round_float(1/127) rounds to one.
  // The serial paired sum is one, while the standalone two-way sum is two.
  const Guarded input = rowsOf(backend, x, K, rows, storage);
  const auto execute = [&](const Projection &g, const Projection &u, bool owners, float want) {
    const Scratch scratch(backend, linear.scratchSize(gate.shape(), rows));
    const Guarded gateRows(backend, uint64_t{storage} * N * 2, 0xFF);
    const Guarded output(backend, uint64_t{storage} * N * 2, 0xFF);
    const LinearLoraRows go{rows, &g.lora}, uo{rows, &u.lora};
    const SwiGluLoraRows groups{.gate = owners ? std::span(&go, 1) : std::span<const LinearLoraRows>{},
                               .up = owners ? std::span(&uo, 1) : std::span<const LinearLoraRows>{}};
    const Projection plainG = withoutUpdate(g), plainU = withoutUpdate(u);
    CommandGraph graph;
    linear.addGateUp(graph, {owners ? &plainG : &g, owners ? &plainU : &u, nullptr},
                     {input.view, gateRows.view, output.view, scratch.bindings()}, rows, 0, {}, groups);
    const bool updated = bool(g.lora) || bool(u.lora);
    const auto ds = graph.dispatches();
    const auto raw = std::ranges::find_if(ds, [&](const auto &d) {
      return d.pipelineName == (updated ? "gguf_prefill_int8_q4ku_a_f32" : "gguf_prefill_int8_q4ku_a");
    });
    if (raw == ds.end() || raw->constants.size() <= GGUF_CONSTANT_PREFILL_INT8_PAIR ||
        raw->constants[GGUF_CONSTANT_PREFILL_INT8_PAIR] != 1 ||
        raw->constants[GGUF_CONSTANT_PREFILL_INT8_PARTS] != 1 ||
        std::ranges::count_if(ds, [](const auto &d) { return d.pipelineName == "lora_pair_tile"; }) != int(updated))
      fail("wide base cancellation: did not use the canonical paired base");
    if (backend.capabilities().appleGpuFamily < 10) return;
    static_cast<void>(backend.submitCommandAsync(ds).wait());
    if (!scratch.intact() || !input.intact() || !gateRows.intact() || !output.intact())
      fail("wide base cancellation: a write past a buffer");
    const auto actual = output.halves();
    const uint16_t expected = floatToBf16(want);
    if (!std::all_of(actual.begin(), actual.begin() + uint64_t{rows} * N,
                     [expected](uint16_t v) { return v == expected; }))
      fail("wide base cancellation: output differs from the serial-base oracle");
  };
  for (bool owners : {false, true}) {
    execute(bareGate, bareUp, owners, float(silu(1.0)));
    execute(zeroGate, bareUp, owners, float(silu(1.0)));
    execute(bareGate, zeroUp, owners, float(silu(1.0)));
    execute(zeroGate, zeroUp, owners, float(silu(1.0)));
    execute(gate, bareUp, owners, float(silu(2.0)));
    execute(gate, zeroUp, owners, float(silu(2.0)));
    execute(bareGate, up, owners, float(2.0 * silu(1.0)));
    execute(zeroGate, up, owners, float(2.0 * silu(1.0)));
    execute(gate, up, owners, float(2.0 * silu(2.0)));
  }
  section("wide base cancellation: bare, one-sided and paired updates retain the serial base");
}

// The finish is selected from each owner's live rows, not the enclosing batch.
void ownerFinishSelection(MetalBackend &backend) {
  constexpr uint32_t K = 1024, N = 768;
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  Projection p = projection({tensor(backend, Q4K, N, K)});
  static_cast<void>(attach(backend, p, 32, {true}));
  const Projection bare = withoutUpdate(p);
  for (const uint32_t rows : {16u, 17u, 33u}) {
    const auto plan = linear.plan(bare, rows);
    const uint32_t storage = plan.storageRows();
    const auto x = activations(rows, K);
    const Guarded input = rowsOf(backend, x, K, rows, storage);
    const Guarded output(backend, uint64_t{storage} * N * 2, 0xFF);
    const Guarded gathered(backend, uint64_t{rows} * K * 2, 0xFF);
    const Scratch scratch(backend, scratchSize(linear, plan, p, rows));
    const LinearLoraRows groups[] = {{16, &p.lora}, {rows == 33 ? 17u : 0u, &p.lora}};
    const LinearLoraRows single{rows, &p.lora};
    const auto owners = rows == 33 ? std::span<const LinearLoraRows>(groups) : std::span(&single, 1);
    CommandGraph graph;
    linear.add(graph, {.input = input.view, .output = output.view, .scratch = scratch.bindings(),
                       .loraInput = gathered.view}, bare, plan, nullptr, owners);
    const auto count = [&](std::string_view name) {
      return std::ranges::count_if(graph.dispatches(), [&](const auto &d) { return d.pipelineName == name; });
    };
    if (count("lora_short_a") != (rows == 17 ? 0 : 1) || count("lora_tile_a") != (rows == 16 ? 0 : 1))
      fail("owner finish selection at " + std::to_string(rows) + " rows");
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    if (!scratch.intact() || !input.intact() || !output.intact() || !gathered.intact())
      fail("owner finish selection: a write past a buffer");
  }
  section("owner finish selection: 16, 17 and mixed 16+17 live rows");
}

void standaloneUpdates(MetalBackend &backend) {
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  constexpr uint32_t K = 2048, N = 192;
  const Fmt affine = Fmt(GGUF_FMT_AF4G64);
  // The column tile at one and two rows, every K split, of formats of the GGUF and MLX families, at ranks of one
  // step and two, padded.
  for (const Fmt f : {Q4K, affine, IQ2XXS, Q80})
    for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual})
      for (const uint32_t rows : {1u, 2u})
        for (const uint32_t splits : {1u, 2u, 4u, 8u}) {
          const auto [rank, live] = splits == 1 ? std::pair{32u, 1u} : splits == 2 ? std::pair{32u, 16u}
                                    : splits == 4 ? std::pair{64u, 33u} : std::pair{64u, 64u};
          tileCase(backend, linear,
                   Linear::plan({{N, K}, rows, epilogue}, config(LinearTile::GgufColumn, splits), FloatOutput::BFloat16),
                   projection({tensor(backend, f, N, K)}), {true}, rank, live,
                   std::string("column ") + fmtName(f) + (epilogue == LinearEpilogue::None ? " plain" : " residual") +
                       " rows " + std::to_string(rows) + " splits " + std::to_string(splits) + " rank " +
                       std::to_string(live));
        }
  section("column: one tensor, Q4_K, af4g64, IQ2_XXS and Q8_0, plain and residual, at 1 and 2 rows and 1-8 splits, "
          "ranks 1, 16, 33 and 64: the standalone kernel adds B t, within t's rounding of the fp64 correction, a zero B no bit");

  // Fused projections of two and three tensors of two formats, some without a module.
  for (const uint32_t rows : {1u, 2u})
    for (const uint32_t splits : {1u, 4u}) {
      const std::string at = " rows " + std::to_string(rows) + " splits " + std::to_string(splits);
      const LinearPlan three = Linear::plan({{256, K}, rows, LinearEpilogue::None},
                                            config(LinearTile::GgufColumn, splits), FloatOutput::BFloat16);
      tileCase(backend, linear, three,
               projection({tensor(backend, Q4K, 128, K), tensor(backend, affine, 64, K), tensor(backend, Q4K, 64, K)}),
               {true, false, true}, 64, 0, "column fused three" + at);
      const LinearPlan two = Linear::plan({{192, K}, rows, LinearEpilogue::None},
                                          config(LinearTile::GgufColumn, splits), FloatOutput::BFloat16);
      tileCase(backend, linear, two, projection({tensor(backend, Q80, 128, K), tensor(backend, Q4K, 64, K)}),
               {false, true}, 32, 0, "column fused two" + at);
    }
  section("column: fused projections of two and three tensors in two formats, some without a module");

  for (const uint32_t rows : {1u, 2u})
    for (const uint32_t splits : {1u, 4u})
      for (const bool gateUpdated : {true, false})
        gateUpCase(backend, linear, rows, splits, gateUpdated,
                   std::string("column gate/up") + (gateUpdated ? "" : ", up alone,") + " rows " +
                       std::to_string(rows) + " splits " + std::to_string(splits));
  section("column gate and staged up, both updated and the up alone, at 1 and 2 rows and 1 and 4 splits");

  // The standalone fp32 update writes the vocabulary head's logits in place.
  for (const uint32_t rows : {1u, 2u})
    for (const uint32_t splits : {1u, 8u}) {
      Projection head = projection({tensor(backend, affine, N, K)});
      head.destination = FloatOutput::Float32;
      tileCase(backend, linear,
               Linear::plan({{N, K}, rows, LinearEpilogue::None}, config(LinearTile::GgufColumn, splits),
                            FloatOutput::Float32),
               head, {true}, 64, 33, "fp32 column rows " + std::to_string(rows) + " splits " + std::to_string(splits));
    }
  if (linear.calibration().matmulLanes == MatmulLanes::Quads)
    for (const uint32_t rows : {3u, 5u, 16u, 17u, 33u, 64u, 65u, 80u, 128u})
      for (const uint32_t splits : {1u, 4u}) {
        Projection head = projection({tensor(backend, Q4K, N, K)});
        head.destination = FloatOutput::Float32;
        tileCase(backend, linear,
                 Linear::plan({{N, K}, rows, LinearEpilogue::None}, config(LinearTile::GgufMatrix, splits),
                              FloatOutput::Float32),
                 head, {true}, 32, 16, "fp32 matrix rows " + std::to_string(rows) + " splits " + std::to_string(splits));
      }
  // The device's own plans of a decode step's head.
  for (const uint32_t rows : {1u, 2u, 16u}) {
    Projection head = projection({tensor(backend, affine, N, K)});
    head.destination = FloatOutput::Float32;
    const LinearPlan plan = linear.plan(head, rows);
    tileCase(backend, linear, plan, head, {true}, 32, 0, "fp32 device plan rows " + std::to_string(rows));
  }
  section("fp32 head: standalone correction after column, device and supported matrix plans");
}

// The matrix tile and standalone update run again and again on the same rows: each run writes every output the first did,
// bit for bit, as a tile whose sums meet in a fixed order and whose split partials add in split order must. On the
// shapes of a small FFN's gate (768 x 1024) and down (1024 x 768, its residual) in IQ2_XXS, at a decode step's 64
// rows and at 100 and 128 in two row groups, unsplit and in two K partitions. (Under shader validation on a 16-core
// M5 Pro, a tile that kept each fragment's sums until all had met, and corrected and stored them after, lost or
// changed some lanes' outputs in about one run of 2,000.)
void matrixRepeats(MetalBackend &backend) {
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  if (linear.calibration().matmulLanes != MatmulLanes::Quads) return;
  constexpr uint32_t kRuns = 1000;
  struct Shape {
    uint32_t N, K;
    LinearEpilogue epilogue;
  };
  for (const Shape shape : {Shape{768, 1024, LinearEpilogue::None}, Shape{1024, 768, LinearEpilogue::Residual}}) {
    Projection p = projection({tensor(backend, IQ2XXS, shape.N, shape.K)});
    static_cast<void>(attach(backend, p, 32, {true}));
    for (const uint32_t rows : {64u, 100u, 128u})
      for (const uint32_t splits : {1u, 2u}) {
        const std::string label = std::string("matrix repeats ") +
                                  (shape.epilogue == LinearEpilogue::None ? "plain" : "residual") + " rows " +
                                  std::to_string(rows) + " splits " + std::to_string(splits);
        const LinearPlan plan = Linear::plan({{shape.N, shape.K}, rows, shape.epilogue},
                                             config(LinearTile::GgufMatrix, splits), FloatOutput::BFloat16);
        const uint32_t storage = plan.storageRows();
        const std::vector<float> x = activations(rows, shape.K);
        const std::vector<float> residual = shape.epilogue == LinearEpilogue::Residual
                                                ? activations(rows, shape.N, kResidualMagnitude)
                                                : std::vector<float>{};
        const Scratch scratch(backend, scratchSize(linear, plan, p, rows));
        const Guarded input = rowsOf(backend, x, shape.K, rows, storage);
        const Guarded aux =
            rowsOf(backend, residual, shape.N, residual.empty() ? 0 : rows, residual.empty() ? 0 : storage);
        const Guarded output(backend, uint64_t{storage} * shape.N * 2, 0xFF);
        CommandGraph graph;
        static_cast<void>(linear.add(graph,
                                     {.input = input.view, .output = output.view, .residual = aux.view,
                                      .scratch = scratch.bindings()},
                                     p, plan));
        requireUpdates(graph, {shape.epilogue == LinearEpilogue::Residual ? "lora_tile_r" : "lora_tile_a"}, label);
        const uint64_t count = uint64_t{rows} * shape.N;
        std::vector<uint16_t> first;
        for (uint32_t run = 0; run < kRuns; ++run) {
          std::memset(output.view.contents(), 0xFF, output.bytes);
          static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
          const auto *got = static_cast<const uint16_t *>(output.view.contents());
          if (run == 0) {
            first.assign(got, got + count);
            if (std::find(first.begin(), first.end(), kUnwritten) != first.end()) {
              fail(label + ": the first run leaves an output unwritten");
              break;
            }
            continue;
          }
          uint64_t unwritten = 0, other = 0;
          for (uint64_t i = 0; i < count; ++i)
            if (got[i] != first[i]) ++(got[i] == kUnwritten ? unwritten : other);
          if (unwritten || other) {
            fail(label + ": run " + std::to_string(run + 1) + " of " + std::to_string(kRuns) + " leaves " +
                 std::to_string(unwritten) + " outputs unwritten and writes " + std::to_string(other) +
                 " others than the first run");
            break;
          }
        }
        if (!scratch.intact() || !input.intact() || !aux.intact() || !output.intact())
          fail(label + ": a write past a buffer");
      }
  }
  section("repeats: the matrix tile and standalone update, IQ2_XXS 768 x 1024 plain and 1024 x 768 residual at 64, 100 and "
          "128 rows, unsplit and in two K partitions, 1,000 runs each: every run writes the first run's outputs");
}

// ---------------------------------------------------------------- the adapter
std::vector<uint8_t> floats(const std::vector<float> &values, const std::string &dtype) {
  std::vector<uint8_t> bytes;
  for (const float value : values) {
    if (dtype == "F32") {
      const auto *raw = reinterpret_cast<const uint8_t *>(&value);
      bytes.insert(bytes.end(), raw, raw + 4);
    } else {
      const uint16_t bits = dtype == "F16" ? std::bit_cast<uint16_t>(static_cast<_Float16>(value)) : floatToBf16(value);
      const auto *raw = reinterpret_cast<const uint8_t *>(&bits);
      bytes.insert(bytes.end(), raw, raw + 2);
    }
  }
  return bytes;
}

// A projection of float tensors, which an adapter's modules update like any other.
Projection floatProjection(MetalBackend &backend, std::initializer_list<uint32_t> outputs, uint32_t inputSize) {
  std::vector<QuantizedSegment> segments;
  for (const uint32_t outputSize : outputs)
    segments.push_back(QuantizedSegment::floats(outputSize, inputSize,
                                                test::sharedBuffer(backend, uint64_t{outputSize} * inputSize * 4)));
  return projection(std::move(segments));
}

struct Module final {
  std::string name, dtype;
  uint32_t outputSize, inputSize;
  std::vector<float> a, b;
};
Module module(const std::string &name, const std::string &dtype, uint32_t outputSize, uint32_t inputSize,
              uint32_t rank) {
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  Module m{name, dtype, outputSize, inputSize, std::vector<float>(uint64_t{rank} * inputSize),
           std::vector<float>(uint64_t{outputSize} * rank)};
  for (float &v : m.a) v = unit(rng) * 0.05f;
  for (float &v : m.b) v = unit(rng) * 3.0f;
  return m;
}
std::vector<test::SyntheticTensor> tensors(const std::vector<Module> &modules, uint32_t rank) {
  std::vector<test::SyntheticTensor> result;
  for (const Module &m : modules) {
    const std::string stem = "base_model.model.model.language_model.layers." + m.name;
    result.push_back({stem + ".lora_A.weight", m.dtype, {rank, m.inputSize}, floats(m.a, m.dtype)});
    result.push_back({stem + ".lora_B.weight", m.dtype, {m.outputSize, rank}, floats(m.b, m.dtype)});
  }
  return result;
}

// B (A x) is one in even columns. In odd columns half would round B
// to zero or to 2^-24 before its product with 2^25, losing the update
// or raising it from 1.5 to 2.
void wideUpdate(MetalBackend &backend, const Linear &linear, float odd) {
  constexpr uint32_t K = 1024, N = 192, rank = 2;
  Module m{"0.self_attn.q_proj", "BF16", N, K, std::vector<float>(rank * K), std::vector<float>(N * rank)};
  m.a[0] = 2.0f;
  m.a[K] = 0x1p25f;
  for (uint32_t n = 0; n < N; ++n) m.b[n * rank + n % 2] = n % 2 ? odd : 0.5f;
  const test::TemporaryDirectory directory("splash-lora-range");
  test::writeSyntheticShard(directory.path() / "adapter_model.safetensors", tensors({m}, rank));
  auto base = tensor(backend, Q80, N, K);
  std::memset(base.plane0.contents(), 0, base.plane0.sizeBytes());
  Projection p = projection({base});
  model::LoraLayerTargets target;
  target.attentionInput = &p;
  model::QwenTargetWeightsBase weights;
  model::attachLoraAdapter(backend, std::span(&target, 1), directory.path(), {rank, 1.0f}, weights, false, {});
  for (const LinearPlan &plan : {Linear::plan({{N, K}, 64, LinearEpilogue::None}, config(LinearTile::GgufStaged, 1),
                                             FloatOutput::BFloat16),
                                 linear.plan(p, 200, LinearEpilogue::None)}) {
    const uint32_t rows = plan.workload().rows;
    const auto y = run(backend, linear, plan, p, std::vector<float>(rows * K, 1.0f), {}, "wide update");
    for (uint32_t i = 0; i < rows * N; ++i)
      if (y[i] != floatToBf16(i % 2 ? odd * 0x1p25f : 1.0f)) {
        fail("a small B changed its update at " + std::to_string(rows) + " rows");
        break;
      }
  }
}

// Two layers: an attention with a dense FFN, and a dense FFN whose mixer is no attention.
struct Layers final {
  Projection input, output, gate, up, down, gate1, up1, down1;
  explicit Layers(MetalBackend &backend)
      : input(floatProjection(backend, {128, 64, 64}, 256)), output(floatProjection(backend, {256}, 128)),
        gate(floatProjection(backend, {512}, 256)), up(floatProjection(backend, {512}, 256)),
        down(floatProjection(backend, {256}, 512)), gate1(floatProjection(backend, {512}, 256)),
        up1(floatProjection(backend, {512}, 256)), down1(floatProjection(backend, {256}, 512)) {}
  [[nodiscard]] std::vector<model::LoraLayerTargets> targets() {
    return {{&input, &output, &gate, &up, &down}, {nullptr, nullptr, &gate1, &up1, &down1}};
  }
};

void adapter(MetalBackend &backend) {
  constexpr uint32_t rank = 8;
  const model::LoraAdapterLayout layout{rank, 2.0f};
  const std::vector<Module> modules{module("0.self_attn.q_proj", "F32", 128, 256, rank),
                                    module("0.self_attn.v_proj", "F16", 64, 256, rank),
                                    module("0.self_attn.o_proj", "BF16", 256, 128, rank),
                                    module("0.mlp.down_proj", "F32", 256, 512, rank),
                                    module("1.mlp.gate_proj", "F32", 512, 256, rank)};
  const auto attached = [&](const std::vector<test::SyntheticTensor> &shard, Layers &layers,
                            model::QwenTargetWeightsBase &weights) {
    const test::TemporaryDirectory directory("splash-lora-adapter");
    test::writeSyntheticShard(directory.path() / "adapter_model.safetensors", shard);
    const std::vector<model::LoraLayerTargets> targets = layers.targets();
    model::attachLoraAdapter(backend, targets, directory.path(), layout, weights, true, {});
    return model::loraAdapterBytes(directory.path(), layout,
                                   model::loraTargetShapes(targets, weights.logitsProjection, true, {}));
  };
  Layers layers(backend);
  model::QwenTargetWeightsBase weights;
  weights.manifestFingerprintSha256 = "target";
  const uint64_t bytes = attached(tensors(modules, rank), layers, weights);
  test::require(weights.actualAllocatedBytes >= bytes && weights.actualAllocatedBytes < bytes + (1u << 16),
                "the weights do not count the adapter's allocation");
  test::require(weights.manifestFingerprintSha256 != "target", "the weights' fingerprint does not cover the adapter");
  // The modules' updates: at whole steps of rank, q and v in the packed input's slots, k without one.
  const ProjectionLora &input = layers.input.lora;
  if (input.rank != GGUF_STAGED_STEP || input.slots != 2 || input.segments.size() != 3 || !input.segments[0].b ||
      input.segments[1].b || !input.segments[2].b || input.segments[0].slot != 0 || input.segments[2].slot != 1 ||
      input.a.outputSize != 2 * GGUF_STAGED_STEP || input.a.inputSize != 256)
    fail("the packed input's update is not q's and v's in two slots");
  if (layers.up.lora || layers.gate.lora || layers.up1.lora || layers.down1.lora || !layers.gate1.lora)
    fail("a projection without a module has an update, or one with a module none");
  // Each product B A is the checkpoint's times the scale; B's largest value lies in [0.5, 1), and the rows and
  // columns past the adapter's rank are zero.
  const auto check = [&](const Module &m, const Projection &p, size_t segment) {
    const ProjectionLora &update = p.lora;
    if (!update || !update.segments[segment].b) return fail(m.name + ": has no update");
    const auto *a = static_cast<const uint16_t *>(update.a.plane0.contents()) +
                    uint64_t{update.segments[segment].slot} * update.rank * m.inputSize;
    const auto *b = static_cast<const uint16_t *>(update.segments[segment].b.contents());
    // The values the checkpoint holds, as its dtype rounds them.
    const auto stored = [&](float value) {
      return m.dtype == "F32" ? value
                              : m.dtype == "F16" ? float(static_cast<_Float16>(value)) : bf16ToFloat(floatToBf16(value));
    };
    float peak = 0;
    bool padded = true;
    for (uint32_t n = 0; n < m.outputSize; ++n)
      for (uint32_t j = 0; j < update.rank; ++j) {
        const float value = bf16ToFloat(b[uint64_t{n} * update.rank + j]);
        peak = std::max(peak, std::fabs(value));
        padded = padded && (j < rank || value == 0);
      }
    for (uint32_t j = rank; j < update.rank; ++j)
      for (uint32_t k = 0; k < m.inputSize; ++k) padded = padded && a[uint64_t{j} * m.inputSize + k] == 0;
    if (!(peak >= 0.5f && peak < 1.0f)) fail(m.name + ": B's largest value is " + std::to_string(peak));
    if (!padded) fail(m.name + ": the update past the adapter's rank is not zero");
    double worst = 0;
    for (uint32_t n = 0; n < m.outputSize; n += 37)
      for (uint32_t k = 0; k < m.inputSize; k += 11) {
        double got = 0, want = 0, magnitude = 0;
        for (uint32_t j = 0; j < rank; ++j) {
          got += double(bf16ToFloat(b[uint64_t{n} * update.rank + j])) * bf16ToFloat(a[uint64_t{j} * m.inputSize + k]);
          const double term = double(stored(m.b[uint64_t{n} * rank + j])) * stored(m.a[uint64_t{j} * m.inputSize + k]);
          want += layout.scale * term;
          magnitude += layout.scale * std::fabs(term);
        }
        // Each factor rounds to bf16's eight bits.
        worst = std::max(worst, std::fabs(got - want) / (magnitude + 1e-30));
      }
    if (!(worst <= 1.0 / 64)) fail(m.name + ": B A is off the checkpoint's by " + std::to_string(worst));
  };
  check(modules[0], layers.input, 0);
  check(modules[1], layers.input, 2);
  check(modules[2], layers.output, 0);
  check(modules[3], layers.down, 0);
  check(modules[4], layers.gate1, 0);
  // Another value is another fingerprint.
  {
    std::vector<Module> changed = modules;
    changed[0].b[5] += 1.0f;
    Layers other(backend);
    model::QwenTargetWeightsBase otherWeights;
    otherWeights.manifestFingerprintSha256 = "target";
    static_cast<void>(attached(tensors(changed, rank), other, otherWeights));
    test::require(otherWeights.manifestFingerprintSha256 != weights.manifestFingerprintSha256,
                  "adapters of other values share a fingerprint");
  }
  // The same values on another layer's module, or another module of the layer, are another adapter: its updates
  // go elsewhere, and a cache entry its fingerprint names holds another model's state.
  {
    const auto fingerprint = [&](const std::string &name) {
      Module moved = modules[4];
      moved.name = name;
      Layers other(backend);
      model::QwenTargetWeightsBase otherWeights;
      otherWeights.manifestFingerprintSha256 = "target";
      static_cast<void>(attached(tensors({moved}, rank), other, otherWeights));
      return otherWeights.manifestFingerprintSha256;
    };
    const std::string first = fingerprint("1.mlp.gate_proj");
    test::require(fingerprint("0.mlp.gate_proj") != first, "an adapter's module on another layer has its fingerprint");
    test::require(fingerprint("1.mlp.up_proj") != first, "an adapter's values on another module have its fingerprint");
  }
  // Swapping the ranks moves the boundary between two constant updates without changing a byte of the buffer.
  {
    const auto fingerprint = [&](uint32_t first, uint32_t second) {
      model::LoraAdapterLayout ranks(first, 1.0f);
      ranks.rankPattern["layers.1.mlp.gate_proj"] = second;
      ranks.alphaPattern["layers.1.mlp.gate_proj"] = second;
      std::vector<test::SyntheticTensor> shard;
      for (uint32_t layer : {0u, 1u}) {
        const uint32_t r = layer == 0 ? first : second;
        const Module gate{std::to_string(layer) + ".mlp.gate_proj", "F32", 512, 256,
                          std::vector<float>(r * 256, 0.5f), std::vector<float>(512 * r, 0.5f)};
        for (auto &tensor : tensors({gate}, r)) shard.push_back(std::move(tensor));
      }
      const test::TemporaryDirectory directory("splash-lora-ranks");
      test::writeSyntheticShard(directory.path() / "adapter_model.safetensors", shard);
      Layers other(backend);
      model::QwenTargetWeightsBase target;
      target.manifestFingerprintSha256 = "target";
      model::attachLoraAdapter(backend, other.targets(), directory.path(), ranks, target, true, {});
      return target.manifestFingerprintSha256;
    };
    test::require(fingerprint(32, 64) != fingerprint(64, 32), "adapters of different ranks share a fingerprint");
  }
  section("adapter: modules in F32, F16 and BF16 become their projections' updates at the adapter's scale");

  const auto refused = [&](std::vector<test::SyntheticTensor> shard, std::string_view error,
                           const std::string &message) {
    Layers fresh(backend);
    model::QwenTargetWeightsBase unused;
    test::rejects([&] { static_cast<void>(attached(shard, fresh, unused)); }, error, message);
  };
  const std::vector<test::SyntheticTensor> good = tensors(modules, rank);
  {
    std::vector<test::SyntheticTensor> shard = good;
    shard.push_back({"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_magnitude_vector", "F32",
                     {128}, {}});
    refused(shard, "no A or B of a module Splash applies", "a tensor that is no module's A or B was accepted");
    shard.back().name = "base_model.model.model.embed_tokens.lora_A.weight";
    refused(shard, "no A or B of a module Splash applies", "a module of no layer was accepted");
    shard.back().name = "base_model.model.model.language_model.layers.0.linear_attn.in_proj.lora_A.weight";
    refused(shard, "no A or B of a module Splash applies", "a module of another projection was accepted");
  }
  {
    std::vector<test::SyntheticTensor> shard = good;
    shard.pop_back();
    refused(shard, "has no B: layer 1 mlp.gate_proj", "a module without its B was accepted");
  }
  {
    test::SyntheticTensor head = good.front();
    head.name = "lm_head.lora_A.weight";
    refused({head}, "has no B: lm_head", "the head without its B was accepted");
    test::SyntheticTensor alias = head;
    alias.name = "base_model.model.lm_head.lora_A.weight";
    refused({head, alias}, "duplicate A tensor for lm_head", "two names for the head's A were accepted");
  }
  refused(tensors({module("1.self_attn.q_proj", "F32", 128, 256, rank)}, rank),
          "updates a projection the target does not have: layer 1 self_attn.q_proj",
          "an attention module of a layer without an attention was accepted");
  refused(tensors({module("2.mlp.up_proj", "F32", 512, 256, rank)}, rank),
          "updates a projection the target does not have: layer 2 mlp.up_proj",
          "a module of a layer the target does not have was accepted");
  refused(tensors({module("0.mlp.up_proj", "F32", 256, 256, rank)}, rank), "does not match its projection of 512 x 256",
          "a module of another shape was accepted");
  refused(tensors({module("0.mlp.up_proj", "F32", 512, 256, 16)}, 16), "not a float matrix of its module's rank 8",
          "a module of another rank than the adapter's was accepted");
  {
    std::vector<test::SyntheticTensor> shard = good;
    shard.front().shape = {shard.front().shape[0] * shard.front().shape[1]};
    refused(shard, "not a float matrix of its module's rank 8", "a module that is no matrix was accepted");
  }
  // Subnormal B with scale >= 2 must stay finite (never 0 * inf = NaN).
  {
    Module sub = module("0.mlp.down_proj", "F32", 256, 512, rank);
    std::fill(sub.b.begin(), sub.b.end(), 0.0f);
    sub.b[0] = 1e-40f;
    Layers fresh(backend);
    model::QwenTargetWeightsBase w;
    static_cast<void>(attached(tensors({sub}, rank), fresh, w));
    const auto *b = static_cast<const uint16_t *>(fresh.down.lora.segments[0].b.contents());
    for (uint64_t i = 0; i < uint64_t{256} * fresh.down.lora.rank; ++i)
      if (!std::isfinite(bf16ToFloat(b[i]))) {
        fail("subnormal LoRA B produced non-finite value");
        break;
      }
  }
  // Invalid layer boundaries and overflowing layer indices are rejected.
  {
    std::vector<test::SyntheticTensor> shard = tensors({module("0.mlp.down_proj", "F32", 256, 512, rank)}, rank);
    shard[0].name = "base_model.mylayers.0.mlp.down_proj.lora_A.weight";
    refused(shard, "no A or B of a module Splash applies", "non-boundary layers. prefix was accepted");
    shard[0].name = "base_model.layers.99999999999999999999.mlp.down_proj.lora_A.weight";
    refused(shard, "no A or B of a module Splash applies", "overflowing layer index was accepted");
    // lm_head alone or after a dot.
    shard[0].name = "base_model.model.not_lm_head.lora_A.weight";
    refused(shard, "no A or B of a module Splash applies", "a module whose name ends in lm_head was accepted");
    // The layers of another module than the decoder's: Qwen's MTP head, a vision tower.
    for (const char *name : {"base_model.model.mtp.layers.0.mlp.down_proj.lora_A.weight",
                             "base_model.model.model.visual.layers.0.mlp.down_proj.lora_A.weight"}) {
      shard[0].name = name;
      refused(shard, "no A or B of a module Splash applies", std::string("a module of ") + name + " was accepted");
    }
    // The decoder's layers as PEFT names them on a causal LM, on a VL model and on the bare model.
    for (const char *name : {"base_model.model.model.layers.0.mlp.down_proj", "base_model.model.model.language_model."
                             "layers.0.mlp.down_proj", "layers.0.mlp.down_proj"}) {
      std::vector<test::SyntheticTensor> named = tensors({module("0.mlp.down_proj", "F32", 256, 512, rank)}, rank);
      named[0].name = std::string(name) + ".lora_A.weight";
      named[1].name = std::string(name) + ".lora_B.weight";
      Layers fresh(backend);
      model::QwenTargetWeightsBase w;
      static_cast<void>(attached(named, fresh, w));
      if (!fresh.down.lora) fail(std::string("the decoder's layers named ") + name + " take no update");
    }
  }
  // A target that runs no shared expert outside its MoE passes refuses a shared expert's module before its weights
  // load (ModelSizing reads loraAdapterBytes), as the attach does.
  {
    const test::TemporaryDirectory directory("splash-lora-shared");
    test::writeSyntheticShard(directory.path() / "adapter_model.safetensors",
                              tensors({module("0.mlp.shared_expert.down_proj", "F32", 256, 512, rank)}, rank));
    model::LoraTargetShapes shapes;
    shapes.layers.resize(1);
    test::rejects([&] { static_cast<void>(model::loraAdapterBytes(directory.path(), layout, shapes)); },
                  "updates a shared expert the model takes no update of: layer 0 mlp.shared_expert.down_proj",
                  "a shared expert's module was sized for a target that runs none");
    shapes.layers[0].sharedDown = {256, 512};
    test::require(model::loraAdapterBytes(directory.path(), layout, shapes) > 0,
                  "a shared expert's module was refused for a Qwen4 target");
  }
  section("adapter: a tensor that is no module's, a module without its B, of another shape or rank, or of a layer "
          "without its projection is refused by name");

  // A GGUF's GDN writes out_proj's input in llama.cpp's tiled value-head order (ops::GdnHeadOrder): an adapter's A,
  // of the grouped order a checkpoint trains on, takes its columns there. Two key heads of two value heads each.
  {
    constexpr uint32_t keyHeads = 2, valueHeads = 4, dimension = 32, width = valueHeads * dimension;
    const Module m = module("0.linear_attn.out_proj", "F32", 256, width, rank);
    for (const ops::GdnHeadOrder order : {ops::GdnHeadOrder::Grouped, ops::GdnHeadOrder::Tiled}) {
      Projection output = floatProjection(backend, {256}, width);
      model::LoraLayerTargets target;
      target.gdnOutput = &output;
      target.gdnOutputOrder = order;
      const test::TemporaryDirectory directory("splash-lora-gdn");
      test::writeSyntheticShard(directory.path() / "adapter_model.safetensors", tensors({m}, rank));
      model::QwenTargetWeightsBase w;
      model::attachLoraAdapter(backend, std::span(&target, 1), directory.path(), layout, w, false,
                               {keyHeads, valueHeads, dimension});
      // A's rows are the checkpoint's times one power of two: each value at its place in the order.
      const auto *a = static_cast<const uint16_t *>(output.lora.a.plane0.contents());
      double ratio = 0;
      bool placed = true;
      for (uint32_t j = 0; j < rank; ++j)
        for (uint32_t h = 0; h < valueHeads; ++h) {
          const uint32_t to = order == ops::GdnHeadOrder::Tiled
                                  ? (h % (valueHeads / keyHeads)) * keyHeads + h / (valueHeads / keyHeads)
                                  : h;
          for (uint32_t d = 0; d < dimension; ++d) {
            const double want = bf16ToFloat(floatToBf16(m.a[uint64_t{j} * width + h * dimension + d]));
            const double got = bf16ToFloat(a[uint64_t{j} * width + to * dimension + d]);
            if (!ratio) ratio = got / want;
            placed = placed && got == want * ratio;
          }
        }
      if (!placed || !(ratio > 0))
        fail(std::string("out_proj's A is not in the ") + (order == ops::GdnHeadOrder::Tiled ? "tiled" : "grouped") +
             " value-head order");
    }
    // Heads that do not tile the projection's inputs are refused.
    Projection output = floatProjection(backend, {256}, width);
    model::LoraLayerTargets target;
    target.gdnOutput = &output;
    target.gdnOutputOrder = ops::GdnHeadOrder::Tiled;
    const test::TemporaryDirectory directory("splash-lora-gdn");
    test::writeSyntheticShard(directory.path() / "adapter_model.safetensors", tensors({m}, rank));
    model::QwenTargetWeightsBase w;
    test::rejects(
        [&] {
          model::attachLoraAdapter(backend, std::span(&target, 1), directory.path(), layout, w, false,
                                   {keyHeads, valueHeads, dimension / 2});
        },
        "GDN heads do not tile its projection's inputs", "GDN heads that do not tile out_proj's inputs were accepted");
  }
  section("adapter: a GGUF's GDN out_proj takes A's columns in the tiled value-head order, an MLX's as they are");
}

void savedProjectionRows(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t n = 64, k = 64, rows = 2;
  const std::vector<float> base(n * k, 0.03125f), saved(n * k, 0.0625f);
  const auto savedWeights = bf16Buffer(backend, saved);
  for (const int mode : {0, 1, 2}) {
    Projection p = projection({QuantizedSegment::floats(n, k, upload(backend, base.data(), base.size() * 4))});
    p.replacement.slices.push_back({0, mode == 2 ? n / 2 : n, k, savedWeights, {}, false});
    const auto plan = linear.plan(p, rows, LinearEpilogue::Residual);
    const auto storage = plan.storageRows();
    const Scratch scratch(backend, scratchSize(linear, plan, p, rows));
    const Guarded input = rowsOf(backend, std::vector<float>(rows * k, 0.5f), k, rows, storage);
    const Guarded residual = rowsOf(backend, std::vector<float>(rows * n, 0.25f), n, rows, storage);
    const Guarded output(backend, uint64_t{storage} * n * 2, 0xFF);
    const LinearLoraRows mixed[]{{1, nullptr, {}, 0, nullptr, &p.replacement}, {1}};
    CommandGraph graph;
    static_cast<void>(linear.add(
        graph, {.input = input.view, .output = output.view, .residual = residual.view, .scratch = scratch.bindings()},
        p, plan, nullptr, mode == 1 ? std::span<const LinearLoraRows>(mixed) : std::span<const LinearLoraRows>{}));
    uint32_t products = 0, replacements = 0;
    for (const auto &dispatch : graph.dispatches()) {
      products += dispatch.pipelineName.starts_with("gguf_float");
      replacements += dispatch.pipelineName.starts_with("lora_replace_");
    }
    if (products != (mode == 0 ? 0u : 1u) || replacements != 1)
      fail("saved projection graph mode " + std::to_string(mode));
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto actual = output.halves();
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t col = 0; col < n; ++col) {
        const bool replaced = (mode != 1 || row == 0) && (mode != 2 || col < n / 2);
        const float expected = (replaced ? 2.0f : 1.0f) + 0.25f;
        if (actual[row * n + col] != floatToBf16(expected))
          fail("saved projection output mode " + std::to_string(mode));
      }
    if (!scratch.intact() || !input.intact() || !residual.intact() || !output.intact())
      fail("saved projection guard");
  }
  section("saved projection full, mixed and partial replacements");
}

void savedEmbeddingRows(MetalBackend &backend) {
  constexpr uint32_t width = 4, vocab = 3, rows = 4;
  const std::vector<float> baseValues{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const std::vector<float> savedValues{11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22};
  const uint32_t tokens[]{2, 1, 0, 2};
  const uint32_t indices[]{3, 1, rows};
  const EmbeddingWeights base(vocab, width, StoredRows(bf16Buffer(backend, baseValues), GGUF_FMT_BF16));
  const EmbeddingWeights saved(vocab, width, StoredRows(bf16Buffer(backend, savedValues), GGUF_FMT_BF16));
  const auto tokenBuffer = upload(backend, tokens, sizeof(tokens));
  auto output = test::sharedBuffer(backend, rows * width * sizeof(uint16_t));
  CommandGraph graph;
  Embedding::add(graph, tokenBuffer, base, output, rows);
  Embedding::addOwned(graph, tokenBuffer, saved, output, rows, 3, 0, upload(backend, indices, sizeof(indices)), 0);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *actual = static_cast<const uint16_t *>(output.contents());
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t col = 0; col < width; ++col) {
      const auto &table = row == 1 || row == 3 ? savedValues : baseValues;
      if (actual[row * width + col] != floatToBf16(table[tokens[row] * width + col]))
        fail("saved embedding indexed owner");
    }
  CommandGraph contiguous;
  Embedding::add(contiguous, tokenBuffer, base, output, rows);
  Embedding::addOwned(contiguous, tokenBuffer, saved, output, rows, 2, 1, {}, 0);
  static_cast<void>(backend.submitCommandAsync(contiguous.dispatches()).wait());
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t col = 0; col < width; ++col) {
      const auto &table = row == 1 || row == 2 ? savedValues : baseValues;
      if (actual[row * width + col] != floatToBf16(table[tokens[row] * width + col]))
        fail("saved embedding contiguous owner");
    }
  section("saved embedding owner rows");
}

// Muse's uniform Q4_K stores an fp16 scale/offset pair, not a regular
// Q4_K header. An all-ones row of width 256 has norm 16.
void uniformDoraNorm(MetalBackend &backend) {
  constexpr uint32_t n = 64, k = 256;
  const std::vector<uint8_t> codes(n * k / 2, 0x11);
  std::vector<_Float16> meta(2 * n);
  const std::vector<float> magnitudes(n, 16);
  for (uint32_t i = 0; i < n; ++i) meta[2 * i] = 1;
  auto base = QuantizedSegment::planes(Q4K, n, k, upload(backend, codes.data(), codes.size()), {},
                                       upload(backend, meta.data(), meta.size() * sizeof(meta[0])));
  base.codes = QuantizedSegment::Codes::Uniform;
  auto ratios = test::sharedBuffer(backend, n * sizeof(float));
  CommandGraph graph;
  lora::addDoraRatios(graph, base, bf16Buffer(backend, std::vector<float>(k)),
                      bf16Buffer(backend, std::vector<float>(n)),
                      upload(backend, magnitudes.data(), n * sizeof(float)), ratios, 1, 0);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *actual = static_cast<const float *>(ratios.contents());
  for (uint32_t i = 0; i < n; ++i)
    if (actual[i] != 1.0f) fail("uniform Q4_K DoRA norm");
  section("uniform Q4_K DoRA norm");
}

void rotatedDoraNorm(MetalBackend &backend) {
  constexpr uint32_t n = 64, k = GGUF_ROTATION_BLOCK, rank = 3;
  const auto native = makeNative(Q4K, n, k, rng);
  std::vector<float> weights;
  const Packed packed = repack(Q4K, native, n, k, nullptr, &weights);
  const auto base = QuantizedSegment::planes(Q4K, n, k, upload(backend, packed.w0.data(), packed.w0.size()),
      upload(backend, packed.w1.data(), packed.w1.size()), upload(backend, packed.meta.data(), packed.meta.size()));
  const auto a = bf16Values(rank * k, 0.2f), b = bf16Values(n * rank, 0.4f);
  std::vector<int8_t> signs(k);
  for (uint32_t j = 0; j < k; ++j) signs[j] = (j % 7 < 3) ? -1 : 1;
  std::vector<float> magnitude(n, 2.0f);
  auto ratios = test::sharedBuffer(backend, n * sizeof(float));
  CommandGraph graph;
  lora::addDoraRatios(graph, base, bf16Buffer(backend, a), bf16Buffer(backend, b),
      upload(backend, magnitude.data(), n * sizeof(float)), ratios, rank, 0,
      InputRotation{upload(backend, signs.data(), signs.size())}, 0.75f);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *actual = static_cast<const float *>(ratios.contents());
  for (uint32_t row = 0; row < n; ++row) {
    std::vector<double> unrotated(k);
    for (uint32_t j = 0; j < k; ++j) unrotated[j] = weights[uint64_t{row} * k + j];
    for (uint32_t stride = 1; stride < k; stride *= 2)
      for (uint32_t block = 0; block < k; block += 2 * stride)
        for (uint32_t j = 0; j < stride; ++j) {
          const double x = unrotated[block + j], y = unrotated[block + stride + j];
          unrotated[block + j] = x + y;
          unrotated[block + stride + j] = x - y;
        }
    double norm = 0;
    for (uint32_t j = 0; j < k; ++j) {
      double w = 0.75 * signs[j] * unrotated[j] / 32.0;
      for (uint32_t r = 0; r < rank; ++r) w += double(b[row * rank + r]) * a[r * k + j];
      norm += w * w;
    }
    if (!std::isfinite(actual[row]) || std::fabs(actual[row] - magnitude[row] / std::sqrt(norm)) > 2e-4)
      fail("rotated DoRA norm");
  }
  section("rotated DoRA norm with physical signs");
}

void peftEpilogue(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t n = 64, k = 64, rank = 32;
  std::vector<float> weights(n * k, 0.03125f), magnitude(n, 2.0f), bias(n, 0.25f), x(k, 0.5f);
  Projection p = projection({QuantizedSegment::floats(n, k, upload(backend, weights.data(), weights.size() * 4))});
  const Update factors = attach(backend, p, rank, {true});
  auto &segment = p.lora.segments[0];
  MetalBuffer ratios = test::sharedBuffer(backend, n * sizeof(float));
  CommandGraph prepare;
  lora::addDoraRatios(prepare, p.blocks().segments[0], p.lora.a.plane0, segment.b,
                      upload(backend, magnitude.data(), n * 4), ratios, rank, segment.slot);
  static_cast<void>(backend.submitCommandAsync(prepare.dispatches()).wait());
  const auto *actualRatios = static_cast<const float *>(ratios.contents());
  std::vector<double> expectedRatio(n);
  for (uint32_t row = 0; row < n; ++row) {
    double norm = 0;
    for (uint32_t col = 0; col < k; ++col) {
      double w = weights[row * k + col];
      for (uint32_t r = 0; r < rank; ++r)
        w += double(factors.b[0][row * rank + r]) * factors.a[0][r * k + col];
      norm += w * w;
    }
    expectedRatio[row] = magnitude[row] / std::sqrt(norm);
    if (std::fabs(actualRatios[row] - expectedRatio[row]) > 1e-4) fail("DoRA norm");
  }
  const Corrections correction = corrections(p, factors, x, 1);
  segment.magnitudeRatio = ratios;
  const auto dora = run(backend, linear, linear.plan(p, 1), p, x, {}, "DoRA");
  segment.magnitudeRatio = {};
  segment.bias = upload(backend, bias.data(), n * 4);
  const auto biased = run(backend, linear, linear.plan(p, 1), p, x, {}, "B bias");
  for (uint32_t row = 0; row < n; ++row) {
    const double base = k * 0.03125 * 0.5;
    const double wantDora = (base + correction.value[row]) * expectedRatio[row];
    const double wantBias = base + correction.value[row] + bias[row];
    if (std::fabs(bf16ToFloat(dora[row]) - wantDora) > 0.03) fail("DoRA output");
    if (std::fabs(bf16ToFloat(biased[row]) - wantBias) > 0.03) fail("B bias output");
  }
  section("DoRA and B bias");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    const bool epilogue = argc == 3 && std::string_view(argv[2]) == "peft-epilogue";
    const bool pair = argc == 3 && std::string_view(argv[2]) == "paired-gate-up";
    const bool cancellation = argc == 3 && std::string_view(argv[2]) == "paired-cancellation";
    const bool owners = argc == 3 && std::string_view(argv[2]) == "owner-finish-selection";
    if (argc != 2 && !epilogue && !pair && !cancellation && !owners) {
      std::cerr << "usage: lora-projection <production-and-test.metallib> "
                   "[peft-epilogue|paired-gate-up|paired-cancellation|owner-finish-selection]\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      if (pair || cancellation || owners) {
        if (pair) pairedGateUp(backend);
        if (cancellation) {
          pairedCancellation(backend);
          pairedFinishCancellation(backend);
          wideBaseCancellation(backend);
        }
        if (owners) ownerFinishSelection(backend);
        return failures ? 1 : 0;
      }
      const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
      peftEpilogue(backend, linear);
      uniformDoraNorm(backend);
      rotatedDoraNorm(backend);
      savedEmbeddingRows(backend);
      savedProjectionRows(backend, linear);
      if (epilogue) return failures ? 1 : 0;
      updates(backend, linear);
      zeroUpdate(backend, linear);
      rounding(backend, linear);
      swiGlu(backend, linear, StepKind::Prefill);
      swiGlu(backend, Linear(backend.capabilities(), Int8Activations::Off, StepKind::Prefill), StepKind::Prefill);
      swiGlu(backend, Linear(backend.capabilities(), Int8Activations::On, StepKind::Decode), StepKind::Decode);
      float32Head(backend);
      standaloneUpdates(backend);
      pairedGateUp(backend);
      pairedCancellation(backend);
      pairedFinishCancellation(backend);
      wideBaseCancellation(backend);
      ownerFinishSelection(backend);
      matrixRepeats(backend);
      adapter(backend);
      for (const float odd : {0x1p-25f, 0x1.8p-25f}) wideUpdate(backend, linear, odd);
      section("update: small B times large t on a staged tile and in prefill");
      const Linear decode(backend.capabilities(), Int8Activations::On, StepKind::Decode);
      for (const auto side : {SwiGluUpdates::GateOnly, SwiGluUpdates::UpOnly}) {
        swiGlu(backend, decode, StepKind::Decode, side);
        swiGlu(backend, linear, StepKind::Prefill, side);
      }
    } catch (const std::exception &e) {
      std::cerr << "lora-projection: FAIL: " << e.what() << '\n';
      return 1;
    }
    std::cout << "lora-projection: " << (failures ? "FAIL (" + std::to_string(failures) + " failures)" : "PASS")
              << '\n';
    return failures ? 1 : 0;
  }
}
