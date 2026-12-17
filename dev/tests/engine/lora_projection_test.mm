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
#include "model/LoraAdapter.hpp"
#include "ops/Linear.hpp"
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

// Expected lora_tile kernel name for `rows` rows and suffix ("a", "a_f32", "r", "g").
std::string loraKernel(uint32_t rows, std::string_view suffix) {
  const uint32_t tileHeight = rows <= 8 ? 8u : rows <= 16 ? 16u : 32u;
  return "lora_tile_m" + std::to_string(tileHeight) + "_" + std::string(suffix);
}

// Check the dispatches as well as the values. Each projection here needs at most one correction dispatch.
void requireUpdates(const CommandGraph &graph, const std::vector<std::string> &expected,
                    const std::string &label, bool finalProjectionUpdated = true) {
  auto next = expected.begin();
  for (const auto &dispatch : graph.dispatches()) {
    const std::string &name = dispatch.pipelineName;
    if (name.starts_with("lora_tile_")) {
      if (next == expected.end() || name != *next++) return fail(label + ": unexpected update " + name);
    } else if (name.find("_lora") != std::string::npos && !name.starts_with("gguf_float")) {
      fail(label + ": unexpected fused kernel " + name);
    }
  }
  if (next != expected.end()) return fail(label + ": missing standalone LoRA epilogue");
  if (!expected.empty() && graph.dispatches().back().pipelineName.starts_with("lora_tile_") != finalProjectionUpdated)
    fail(label + ": unexpected final projection epilogue");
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
    requireUpdates(graph, {loraKernel(w.rows, w.epilogue == LinearEpilogue::Residual ? "r" : "a")}, label);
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
    if (updates == SwiGluUpdates::All)
      requireUpdates(graph, {loraKernel(rows, "a"), loraKernel(rows, "g"), loraKernel(rows, "r")}, label);
    else
      requireUpdates(graph, {loraKernel(rows, updates == SwiGluUpdates::GateOnly ? "a" : "g")}, label, false);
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
    if (gate.lora)
      checkUpdate(g0, g1, dg, {}, rows, intermediate, label + " gate");
    else if (!std::equal(g0.begin(), g0.begin() + uint64_t{rows} * intermediate, g1.begin()))
      fail(label + ": the unadapted gate changed");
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
    requireUpdates(graph, {loraKernel(w.rows, "a"), loraKernel(w.rows, "g")}, label);
  else if (p.lora)
    requireUpdates(graph,
                   {loraKernel(w.rows, gate ? "g" : float32 ? "a_f32" : w.epilogue == LinearEpilogue::Residual ? "r" : "a")},
                   label);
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
        requireUpdates(graph, {loraKernel(rows, shape.epilogue == LinearEpilogue::Residual ? "r" : "a")}, label);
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

// Fused multi-segment projections with LoRA keep one fused FP32 dispatch per decode tile
// instead of splitting into one dispatch per segment, and lora_tile picks its 8-, 16- or 32-row
// tile height cleanly across all boundary row counts and non-multiple N/K/rank shapes.
void fusedAndSmallRows(MetalBackend &backend) {
  const Linear decode(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  constexpr uint32_t K = 1024;
  const Fmt affine = Fmt(GGUF_FMT_AF4G64);
  Projection bare =
      projection({tensor(backend, Q4K, 128, K), tensor(backend, affine, 64, K), tensor(backend, Q80, 64, K)});
  Projection qkv = bare;
  const Update qkvUpdate = attach(backend, qkv, 64, {true, false, true}, 0.5f, 33);
  Projection qkvZero = bare;
  static_cast<void>(attach(backend, qkvZero, 64, {true, false, true}, 0.0f, 33));

  double maxAbsErr = 0.0, maxRelErr = 0.0;
  const auto verifyFused = [&](const LinearPlan &plan, std::string_view expectedBase, const std::string &label) {
    const LinearWorkload w = plan.workload();
    const uint32_t storage = plan.storageRows();
    const std::vector<float> x = activations(w.rows, K);
    const auto runAndCheckGraph = [&](const Projection &proj, bool checkFused) {
      const Scratch scratch(backend, scratchSize(decode, plan, proj, w.rows));
      const Guarded input = rowsOf(backend, x, K, w.rows, storage);
      const Guarded output(backend, uint64_t{storage} * proj.outputSize * 2, 0xFF);
      CommandGraph graph;
      static_cast<void>(
          decode.add(graph, {.input = input.view, .output = output.view, .scratch = scratch.bindings()}, proj, plan));
      if (checkFused) {
        size_t baseCount = 0;
        for (const auto &d : graph.dispatches())
          if (d.pipelineName == expectedBase) {
            if (!expectedBase.ends_with("_f32") &&
                (d.constants.size() <= GGUF_CONSTANT_DECODE_EPILOGUE ||
                 d.constants[GGUF_CONSTANT_DECODE_EPILOGUE] != GGUF_DECODE_FLOAT32))
              fail(label + ": " + std::string(expectedBase) + " did not specialize GGUF_DECODE_FLOAT32");
            ++baseCount;
          }
        if (baseCount != 1)
          fail(label + ": expected 1 dispatch of " + std::string(expectedBase) + ", got " + std::to_string(baseCount));
        requireUpdates(graph, {loraKernel(w.rows, "a")}, label);
      }
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      if (!scratch.intact() || !input.intact() || !output.intact()) fail(label + ": a write past a buffer");
      return output.halves();
    };
    const std::vector<uint16_t> plain = runAndCheckGraph(bare, false);
    const std::vector<uint16_t> updated = runAndCheckGraph(qkv, true);
    const std::vector<uint16_t> zeros = runAndCheckGraph(qkvZero, true);
    const Corrections want = corrections(qkv, qkvUpdate, x, w.rows);
    checkUpdate(plain, updated, want, {}, w.rows, qkv.outputSize, label);
    for (uint64_t i = 0; i < uint64_t{w.rows} * qkv.outputSize; ++i) {
      if (zeros[i] != plain[i]) {
        fail(label + ": zero-B fused update changed output " + std::to_string(i));
        break;
      }
      const double got = bf16ToFloat(updated[i]);
      const double ref = double(bf16ToFloat(plain[i])) + want.value[i];
      const double absErr = std::fabs(got - ref);
      maxAbsErr = std::max(maxAbsErr, absErr);
      if (std::fabs(ref) > 1e-2) maxRelErr = std::max(maxRelErr, absErr / std::fabs(ref));
    }
  };

  for (const uint32_t rows : {1u, 2u})
    for (const uint32_t splits : {1u, 4u})
      verifyFused(Linear::plan({{qkv.outputSize, K}, rows, LinearEpilogue::None},
                               config(LinearTile::GgufColumn, splits), FloatOutput::BFloat16),
                  "gguf_column_fused_f32",
                  "fused column rows " + std::to_string(rows) + " splits " + std::to_string(splits));

  if (decode.calibration().matmulLanes == MatmulLanes::Quads)
    for (const uint32_t rows : {3u, 7u, 8u, 9u, 15u, 16u, 17u, 32u, 64u, 72u})
      for (const uint32_t splits : {1u, 4u}) {
        const MatrixRowGroups g = matrixRowGroups(rows);
        const std::string base =
            std::string("gguf_matrix_fused_") + (g.groups > 1 ? "w" : "m") + std::to_string(g.rows) + "_f32";
        verifyFused(Linear::plan({{qkv.outputSize, K}, rows, LinearEpilogue::None},
                                 config(LinearTile::GgufMatrix, splits), FloatOutput::BFloat16),
                    base, "fused matrix rows " + std::to_string(rows) + " splits " + std::to_string(splits));
      }

  for (const uint32_t rows : {1u, 2u, 7u, 8u, 9u, 15u, 16u, 17u, 32u, 64u})
    for (const uint32_t splits : {1u, 4u}) {
      const std::string base = "gguf_decode_fused_m" + std::to_string(stagedGroupRows(rows));
      verifyFused(Linear::plan({{qkv.outputSize, K}, rows, LinearEpilogue::None},
                               config(LinearTile::GgufStaged, splits), FloatOutput::BFloat16),
                  base, "fused staged rows " + std::to_string(rows) + " splits " + std::to_string(splits));
    }

  for (const uint32_t rows : {1u, 8u, 9u, 16u, 17u, 32u})
    for (const uint32_t splits : {1u, 2u}) {
      const std::string base = "gguf_decode_sg_fused_l" + std::to_string(tableTiles(rows));
      verifyFused(Linear::plan({{qkv.outputSize, K}, rows, LinearEpilogue::None},
                               config(LinearTile::GgufRegister, splits), FloatOutput::BFloat16),
                  base, "fused register rows " + std::to_string(rows) + " splits " + std::to_string(splits));
    }

  // Homogeneous rotated PQ2_0 segments on the int8 staged decode tile (single and multi-row-group):
  // gguf_decode_int8_pq20_fused_m{16,32} specialized to GGUF_DECODE_FLOAT32.
  if (decode.calibration().projection.decodeInt8FromRows != kNever) {
    const Fmt pq20 = Fmt(GGUF_FMT_PQ20);
    MetalBuffer signs = test::sharedBuffer(backend, K);
    for (uint32_t i = 0; i < K; ++i) static_cast<int8_t *>(signs.contents())[i] = rng() & 1 ? 1 : -1;
    Projection pqBare = projection({tensor(backend, pq20, 128, K), tensor(backend, pq20, 64, K)});
    pqBare.rotation.signs = signs;
    Projection pqQkv = pqBare;
    const Update pqUpdate = attach(backend, pqQkv, 32, {true, true}, 0.5f, 17);
    Projection pqZero = pqBare;
    static_cast<void>(attach(backend, pqZero, 32, {true, true}, 0.0f, 17));
    for (const uint32_t rows : {8u, 16u, 32u, 48u, 64u})
      for (const uint32_t splits : {1u, 2u}) {
        LinearConfig cfg = config(LinearTile::GgufStaged, splits);
        cfg.decodeInt8 = true;
        const LinearPlan plan = Linear::plan({{pqQkv.outputSize, K}, rows, LinearEpilogue::None}, cfg,
                                             FloatOutput::BFloat16);
        const std::string base = std::string("gguf_decode_int8_pq20_fused_m") +
                                 (rows == 32u || rows == 64u ? "32" : "16");
        const std::string label = "fused pq20 decodeInt8 rows " + std::to_string(rows) + " splits " +
                                  std::to_string(splits);
        const uint32_t storage = plan.storageRows();
        const std::vector<float> x = activations(rows, K);
        const auto runPq = [&](const Projection &proj, bool checkFused) {
          const Scratch scratch(backend, scratchSize(decode, plan, proj, rows));
          const Guarded input = rowsOf(backend, x, K, rows, storage);
          const Guarded output(backend, uint64_t{storage} * proj.outputSize * 2, 0xFF);
          CommandGraph graph;
          static_cast<void>(
              decode.add(graph, {.input = input.view, .output = output.view, .scratch = scratch.bindings()},
                         proj, plan));
          if (checkFused) {
            size_t baseCount = 0;
            for (const auto &d : graph.dispatches())
              if (d.pipelineName == base) {
                if (d.constants.size() <= GGUF_CONSTANT_DECODE_EPILOGUE ||
                    d.constants[GGUF_CONSTANT_DECODE_EPILOGUE] != GGUF_DECODE_FLOAT32)
                  fail(label + ": " + base + " did not specialize GGUF_DECODE_FLOAT32");
                ++baseCount;
              }
            if (baseCount != 1)
              fail(label + ": expected 1 dispatch of " + base + ", got " + std::to_string(baseCount));
            requireUpdates(graph, {loraKernel(rows, "a")}, label);
          }
          static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
          if (!scratch.intact() || !input.intact() || !output.intact()) fail(label + ": a write past a buffer");
          return output.halves();
        };
        const std::vector<uint16_t> plain = runPq(pqBare, false);
        const std::vector<uint16_t> updated = runPq(pqQkv, true);
        const std::vector<uint16_t> zeros = runPq(pqZero, true);
        const Corrections want = corrections(pqQkv, pqUpdate, x, rows);
        checkUpdate(plain, updated, want, {}, rows, pqQkv.outputSize, label);
        for (uint64_t i = 0; i < uint64_t{rows} * pqQkv.outputSize; ++i)
          if (zeros[i] != plain[i]) {
            fail(label + ": zero-B fused update changed output " + std::to_string(i));
            break;
          }
      }
  }

  // Non-multiple K (640, not a multiple of 256), non-multiple live rank (7 of 32), and partial float N (40 + 24 pad)
  // across every boundary row count M = 1, 2, 7, 8, 9, 15, 16, 17, 32, 64.
  {
    constexpr uint32_t kNarrow = 640, kFloatCols = 40, kTotalCols = 192;
    const std::vector<float> fWeights = bf16Values(uint64_t{kFloatCols} * kNarrow, 0.05f);
    QuantizedSegment q0 = tensor(backend, Q80, 64, kNarrow), q1 = tensor(backend, Q80, 64, kNarrow);
    QuantizedSegment fSeg =
        QuantizedSegment::floats(kFloatCols, kNarrow, upload(backend, fWeights.data(), fWeights.size() * 4));
    q0.columnOffset = 0;
    q1.columnOffset = 64;
    fSeg.columnOffset = 128;
    Projection p(kTotalCols, kNarrow, BlockWeights{{q0, q1, fSeg}});
    const Update u = attach(backend, p, 32, {true, true, false}, 0.5f, 7);
    for (const uint32_t rows : {1u, 2u, 7u, 8u, 9u, 15u, 16u, 17u, 32u, 64u}) {
      const LinearPlan plan = decode.plan(p, rows);
      const std::string label = "non-multiple K=640 N=128+40 rank=7/32 rows " + std::to_string(rows);
      const std::vector<float> x = activations(rows, kNarrow);
      const std::vector<uint16_t> plain = run(backend, decode, plan, withoutUpdate(p), x, {}, label);
      const std::vector<uint16_t> updated = run(backend, decode, plan, p, x, {}, label);
      const Corrections want = corrections(p, u, x, rows);
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < kTotalCols; ++c) {
          const uint64_t i = uint64_t{r} * kTotalCols + c;
          if (c >= 128 + kFloatCols) {
            if (updated[i] != kUnwritten) fail(label + ": wrote padding column " + std::to_string(c));
          } else if (c >= 128) {
            if (updated[i] != plain[i]) fail(label + ": changed unadapted float column " + std::to_string(c));
          } else {
            const float before = bf16ToFloat(plain[i]), after = bf16ToFloat(updated[i]);
            const double err = std::fabs(double(after) - before - want.value[i]);
            if (!(err <= ulpBf16(before) + ulpBf16(after) + want.bound[i]))
              fail(label + ": output " + std::to_string(i) + " outside bound");
          }
        }
    }
  }
  std::cout << "  fused+small-M parity: max_abs=" << maxAbsErr << " max_rel=" << maxRelErr << '\n';
  section("fused+small-M: single fused fp32 dispatch across column/matrix/staged/register and boundary M=1..64, "
          "non-multiple N/K/rank");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: lora-projection <production-and-test.metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
      updates(backend, linear);
      zeroUpdate(backend, linear);
      rounding(backend, linear);
      swiGlu(backend, linear, StepKind::Prefill);
      swiGlu(backend, Linear(backend.capabilities(), Int8Activations::Off, StepKind::Prefill), StepKind::Prefill);
      swiGlu(backend, Linear(backend.capabilities(), Int8Activations::On, StepKind::Decode), StepKind::Decode);
      float32Head(backend);
      standaloneUpdates(backend);
      fusedAndSmallRows(backend);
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
