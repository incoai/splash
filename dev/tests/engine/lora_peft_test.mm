// LoRA adapters (model/LoraAdapter.hpp, ops/Lora.hpp) against PEFT's formula on the CPU: a checkpoint written as
// PEFT saves one (adapter_model.safetensors of lora_A [r][in] and lora_B [out][r] under PEFT's names, in F32, BF16
// or F16), attached by the loader to a layer's projections in each weight format, and run through the plans the
// device's policy picks for a decode step and a prefill chunk, against y = W x + s B (A x) in fp64 from the
// checkpoint's values, s = lora_alpha / r or, with use_rslora, lora_alpha / sqrt(r) (peft/tuners/lora/layer.py):
// - every format, on a layer of an attention's q|k|v (q without k's update) and o, a dense FFN's gate, up and down
//   (the SwiGLU with its residual; up of a rank_pattern rank padded to another step than gate's), a GDN's qkv|z|b|a
//   input and its output in a GGUF's tiled value-head order and in the grouped one (ops::GdnHeadOrder: the adapter's
//   A columns are the grouped order's), the vocabulary head into fp32, and Prism ML's rotated input (the update
//   reads x, not the rotated rows);
// - each output within the distance of the plan's own run without the update from its fp64 value, plus the update's
//   bf16 roundings (A, t = A x and B: 2^-7 of sum |s B| |A x|) and two bf16 units of the output: a missing,
//   transposed, misplaced or misscaled update lies far outside; the updates' rms within 3% of the fp64 updates past
//   the rounding of both runs;
// - rows 1 to 16 of a decode step, ragged steps past them (lanes of 1, 3, 16 and 5 rows and the like, to two row
//   groups), and prefill chunks to 300 rows and a chunk's tail, on the representative formats; fewer on the rest;
// - a zero adapter leaves no resident buffer or update. Its projections including the FFN run exactly the
//   original dispatches and match bit for bit, with a cache fingerprint that still identifies the adapter;
// - memory: loraAdapterBytes plans the packed buffer before the weights load. The plans write no
//   byte past the scratch Linear::scratchSize sizes for the shape with its update (guard bands) and allocate none;
//   a start of a small Qwen3.8 model, and of a small Muse Glimmer, with an adapter of every module it takes and
//   lm_head counts the adapter's bytes among the target's weights and its updates' scratch in the arenas, and its
//   backend holds at Ready no byte the plan leaves uncounted that the same start without the adapter does not;
// - a Qwen4 shared expert gets adapted dense projections without changing its original weight views;
//   and refusals by name of tensors and shapes no module of the target takes;
// - Muse Glimmer, whose attention's gates are a module of their own (self_attn.gate_proj): a small one loaded from
//   its GGUF through its plan and its loader, its queries and gates of one type (one segment of its fused row
//   [q | gate | k | v]) and of two (two segments, four in the row), with an adapter of every module of two layers
//   and lm_head attached as a start attaches one. Each projection as its target runs it, the fused input, the output
//   and the down projection plain, the gate/up pair alone and the head into fp32, at a decode step's rows and a
//   prompt chunk's, against fp64 from the GGUF's values in the checkpoint's row order: q's update lands on rows
//   [0, 4096), the gates' on [4096, 8192), k's and v's after them, an adapter of q alone, of the gates alone or of
//   k alone nowhere else, and the adapter takes the bytes its sizing planned, the same for one segment or two;
// - an adapter of some layers by PEFT's layers_to_transform and layers_pattern, its configuration through the check
//   every start runs.
// The section "negative" checks the checks, with references gone wrong that they must refuse.
//
//   lora-peft METALLIB [formats] [zero] [layers] [shared] [muse] [inkling2] [refusals] [plan] [negative] [NAME of a format...]
#include "GgufFormatReference.hpp"
#include "Inkling2Fixtures.hpp"
#include "LinearNumerics.hpp"
#include "SyntheticModels.hpp"
#include "TestBuffers.hpp"
#include "TestFiles.hpp"
#include "TestStderr.hpp"
#include "engine/Bootstrap.hpp"
#include "engine/MemoryAudit.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/RuntimeResources.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/LoraAdapter.hpp"
#include "model/ModelFactory.hpp"
#include "model/ModelSizing.hpp"
#include "model/MuseGlimmer.hpp"
#include "model/Qwen4Loop.hpp"
#include "model/QwenTarget.hpp"
#include "model/WeightStore.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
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

namespace fs = std::filesystem;

// The layer's shapes: hidden 1024 (a rotation block), an attention of q 512 (with its gate), k and v 128 and o
// 1024 x 512; an FFN of 768; a GDN of four key heads and 16 value heads of 16, qkv 512, z 256, and b|a: b's 16
// rows and a's 16 padded to a quantized tile's 64, as the loaders pad them (gguf::tiledRows).
constexpr uint32_t kHidden = 1024, kQuery = 512, kKv = 128, kFfn = 768, kGdnQkv = 512, kGdnZ = 256, kGdnBa = 64,
                   kVocabulary = 2048;
constexpr model::LoraGdnHeads kGdnHeads{4, 16, 16};
constexpr uint32_t kGdnValues = 16 * 16;
constexpr uint16_t kNaN = 0x7FC0;
constexpr uint8_t kGuard = 0xA5;
constexpr uint64_t kGuardBytes = 512;

std::mt19937 rng(20261210);
int failures = 0, sectionFailures = 0;
// The section "negative": a reference that reads the tiled out_proj's inputs in the grouped order and takes q's
// update 10% larger, which the checks must refuse.
bool negativeControl = false;
std::vector<std::string> sectionNotes;

void fail(const std::string &what) {
  if (sectionFailures++ < 10) std::cout << "  FAIL " << what << '\n';
  ++failures;
}
void note(const std::string &what) { sectionNotes.push_back(what); }
void section(const std::string &what) {
  std::cout << what << (sectionFailures ? " FAIL (" + std::to_string(sectionFailures) + " failures)" : " ok") << '\n';
  for (const std::string &n : sectionNotes) std::cout << "  " << n << '\n';
  sectionNotes.clear();
  sectionFailures = 0;
}
std::string fixed(double v, int digits = 4) {
  std::ostringstream s;
  s.precision(digits);
  s << v;
  return s.str();
}

// ---------------------------------------------------------------- a PEFT checkpoint
enum class Dtype { F32, BF16, F16 };
const char *dtypeName(Dtype d) { return d == Dtype::F32 ? "F32" : d == Dtype::BF16 ? "BF16" : "F16"; }
float rounded(Dtype d, float v) {
  if (d == Dtype::BF16) return bf16ToFloat(floatToBf16(v));
  if (d == Dtype::F16) return h2f(f2h(v));
  return v;
}
// One module as PEFT names and saves it: A [r][in], B [out][r], the values as the checkpoint's dtype holds them.
struct Module {
  std::string name;
  uint32_t in = 0, out = 0;
  std::vector<float> a, b;
  // Its own scale, which rank_pattern or alpha_pattern give it; 0: the adapter's.
  double scale = 0;
};
std::string pefted(const std::string &module) { return "base_model.model." + module; }

// adapter_config.json as PEFT 0.17 writes it, with `extra` fields after; `layers` and `layersPattern` its
// layers_to_transform and layers_pattern.
std::string adapterConfig(uint32_t r, double alpha, bool rslora, const std::string &extra = "",
                          const std::string &rankPattern = "{}", const std::string &alphaPattern = "{}",
                          const std::string &layers = "null", const std::string &layersPattern = "null") {
  std::ostringstream s;
  s << "{\"alpha_pattern\": " << alphaPattern << ", \"auto_mapping\": null, \"base_model_name_or_path\": \"synthetic\", \"bias\": \"none\", "
       "\"corda_config\": null, \"eva_config\": null, \"exclude_modules\": null, \"fan_in_fan_out\": false, "
       "\"inference_mode\": true, \"init_lora_weights\": true, \"layer_replication\": null, \"layers_pattern\": "
    << layersPattern << ", \"layers_to_transform\": " << layers << ", \"loftq_config\": {}, \"lora_alpha\": "
    << alpha << ", \"lora_bias\": false, \"lora_dropout\": 0.05, \"megatron_config\": null, \"megatron_core\": "
       "\"megatron.core\", \"modules_to_save\": null, \"peft_type\": \"LORA\", \"qalora_group_size\": 16, \"r\": "
    << r << ", \"rank_pattern\": " << rankPattern << ", \"revision\": null, \"target_modules\": [\"q_proj\"], \"target_parameters\": null, "
            "\"task_type\": \"CAUSAL_LM\", \"trainable_token_indices\": null, \"use_dora\": false, \"use_qalora\": false, "
            "\"use_rslora\": "
    << (rslora ? "true" : "false") << extra << "}";
  return s.str();
}

void appendValue(std::vector<uint8_t> &bytes, Dtype d, float v) {
  if (d == Dtype::F32) {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    for (int i = 0; i < 4; ++i) bytes.push_back(uint8_t(bits >> (8 * i)));
  } else {
    const uint16_t bits = d == Dtype::BF16 ? floatToBf16(v) : f2h(v);
    bytes.push_back(uint8_t(bits));
    bytes.push_back(uint8_t(bits >> 8));
  }
}
// adapter_model.safetensors: an 8-byte header length, the JSON header (padded with spaces to 8 bytes), the data.
// `raw` adds tensors of other dtypes or names as given: {name, dtype, shape, bytes}.
struct RawTensor {
  std::string name, dtype;
  std::vector<uint64_t> shape;
  std::vector<uint8_t> bytes;
};
void writeAdapter(const fs::path &dir, const std::vector<Module> &modules, Dtype d, const std::string &config,
                  const std::vector<RawTensor> &raw = {}) {
  fs::create_directories(dir);
  std::ofstream(dir / "adapter_config.json") << config;
  std::vector<RawTensor> tensors = raw;
  for (const Module &m : modules) {
    const uint32_t r = uint32_t(m.a.size() / m.in);
    RawTensor a{pefted(m.name) + ".lora_A.weight", dtypeName(d), {r, m.in}, {}},
        b{pefted(m.name) + ".lora_B.weight", dtypeName(d), {m.out, r}, {}};
    for (float v : m.a) appendValue(a.bytes, d, v);
    for (float v : m.b) appendValue(b.bytes, d, v);
    tensors.push_back(std::move(a));
    tensors.push_back(std::move(b));
  }
  std::ostringstream header;
  header << "{\"__metadata__\": {\"format\": \"pt\"}";
  uint64_t offset = 0;
  for (const RawTensor &t : tensors) {
    header << ", \"" << t.name << "\": {\"dtype\": \"" << t.dtype << "\", \"shape\": [";
    for (size_t i = 0; i < t.shape.size(); ++i) header << (i ? ", " : "") << t.shape[i];
    header << "], \"data_offsets\": [" << offset << ", " << offset + t.bytes.size() << "]}";
    offset += t.bytes.size();
  }
  header << "}";
  std::string text = header.str();
  while (text.size() % 8) text.push_back(' ');
  std::ofstream out(dir / "adapter_model.safetensors", std::ios::binary);
  const uint64_t length = text.size();
  out.write(reinterpret_cast<const char *>(&length), 8);
  out.write(text.data(), std::streamsize(text.size()));
  for (const RawTensor &t : tensors) out.write(reinterpret_cast<const char *>(t.bytes.data()), std::streamsize(t.bytes.size()));
}

// Random A and B of rank r; B drawn so that s B (A x) of inputs in [-1, 1] is about `target` in rms, as large as the
// projection's own outputs, so that an update gone wrong shows past every rounding of the output.
Module randomModule(const std::string &name, uint32_t in, uint32_t out, uint32_t r, double scale, double target,
                    Dtype d, double inputRms = 0.577) {
  Module m{name, in, out, std::vector<float>(uint64_t{r} * in), std::vector<float>(uint64_t{out} * r)};
  std::normal_distribution<float> unit(0.f, 1.f);
  const double aDeviation = 1.0 / std::sqrt(double(in));
  for (float &v : m.a) v = rounded(d, float(unit(rng) * aDeviation));
  // t_j = A x has rms aDeviation * sqrt(in) * inputRms = inputRms; s B t has rms s * bDeviation * sqrt(r) * inputRms.
  const double bDeviation = target / (scale * std::sqrt(double(r)) * inputRms);
  for (float &v : m.b) v = rounded(d, float(unit(rng) * bDeviation));
  return m;
}
Module zeroModule(const Module &m) {
  Module z = m;
  std::fill(z.b.begin(), z.b.end(), 0.f);
  return z;
}

// ---------------------------------------------------------------- weights
struct Tensor {
  uint32_t N = 0, K = 0;
  std::vector<float> W;  // [N][K] fp32 values as the kernels read them
  QuantizedSegment segment;
};
MetalBuffer upload(MetalBackend &backend, const void *data, uint64_t bytes) {
  MetalBuffer buffer = test::sharedBuffer(backend, std::max<uint64_t>(bytes, 16));
  std::memcpy(buffer.contents(), data, bytes);
  return buffer;
}
// A tensor of format f: planes of random native rows; or, f == FMT_COUNT, BF16 rows (QuantizedSegment::rows).
Tensor tensor(MetalBackend &backend, uint32_t f, uint32_t N, uint32_t K) {
  Tensor t{N, K, {}, {}};
  if (f == FMT_COUNT) {
    std::normal_distribution<float> unit(0.f, 0.03f);
    std::vector<uint16_t> rows(uint64_t{N} * K);
    t.W.resize(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      rows[i] = floatToBf16(unit(rng));
      t.W[i] = bf16ToFloat(rows[i]);
    }
    t.segment = QuantizedSegment::rows(GGUF_FMT_BF16, N, K, upload(backend, rows.data(), rows.size() * 2));
    return t;
  }
  const std::vector<uint8_t> native = makeNative(Fmt(f), N, K, rng);
  const Packed planes = repack(Fmt(f), native, N, K, &t.W);
  t.segment = QuantizedSegment::planes(
      f, N, K, upload(backend, planes.w0.data(), planes.w0.size()),
      kQuantFormats[f].plane1_bytes ? upload(backend, planes.w1.data(), planes.w1.size()) : MetalBuffer{},
      upload(backend, planes.meta.data(), planes.meta.size()));
  return t;
}
Projection projection(const std::vector<const Tensor *> &parts) {
  BlockWeights blocks;
  uint32_t offset = 0;
  for (const Tensor *t : parts) {
    blocks.segments.push_back(t->segment);
    blocks.segments.back().columnOffset = offset;
    offset += t->N;
  }
  return Projection(offset, parts.front()->K, std::move(blocks));
}
std::string formatName(uint32_t f) { return f == FMT_COUNT ? std::string("bf16-rows") : std::string(fmtName(f)); }

// ---------------------------------------------------------------- running a projection
// A buffer of `bytes` and a guard band past it that no dispatch may write.
struct Guarded {
  MetalBuffer backing, view;
  uint64_t bytes = 0;
  Guarded() = default;
  Guarded(MetalBackend &backend, uint64_t size, uint8_t fill) : bytes(size) {
    if (!size) return;
    backing = test::sharedBuffer(backend, size + kGuardBytes);
    std::memset(backing.contents(), fill, size);
    std::memset(static_cast<uint8_t *>(backing.contents()) + size, kGuard, kGuardBytes);
    view = backend.view(backing, 0, size);
  }
  [[nodiscard]] bool intact() const {
    if (!bytes) return true;
    const auto *g = static_cast<const uint8_t *>(backing.contents()) + bytes;
    return std::all_of(g, g + kGuardBytes, [](uint8_t b) { return b == kGuard; });
  }
};
// Scratch as the runtime's arenas size it for the shapes' plans of up to `rows` rows (Linear::scratchSize).
struct Scratch {
  Guarded input, sums, partials, counters, rotated, loraDown, loraRows;
  Scratch(MetalBackend &backend, const LinearScratchSize &s)
      : input(backend, s.input, 0), sums(backend, s.sums, 0), partials(backend, s.partials, 0xFF),
        counters(backend, s.counters, 0), rotated(backend, s.rotated, 0xFF), loraDown(backend, s.loraDown, 0xFF),
        loraRows(backend, s.loraRows, 0xFF) {}
  [[nodiscard]] LinearScratch bindings() const {
    return {input.view, sums.view, partials.view, counters.view, rotated.view, loraDown.view, loraRows.view};
  }
  [[nodiscard]] bool intact() const {
    return input.intact() && sums.intact() && partials.intact() && counters.intact() && rotated.intact() &&
           loraDown.intact() && loraRows.intact();
  }
};
LinearScratchSize scratchOf(const Linear &linear, std::initializer_list<const Projection *> ps, uint32_t rows) {
  LinearScratchSize size;
  for (const Projection *p : ps) size.include(linear.scratchSize(p->shape(), rows));
  return size;
}
uint32_t storageOf(const Linear &linear, std::initializer_list<const Projection *> ps, uint32_t rows) {
  uint32_t storage = rows;
  for (const Projection *p : ps) storage = std::max(storage, linear.storageRows(rows, p->shape()));
  return storage;
}
// bf16 rows [0, storage): x's `rows` rows, NaN past them.
Guarded inputRows(MetalBackend &backend, const std::vector<float> &x, uint32_t width, uint32_t rows,
                  uint32_t storage) {
  Guarded g(backend, uint64_t{storage} * width * 2, 0);
  auto *v = static_cast<uint16_t *>(g.view.contents());
  for (uint64_t i = 0; i < uint64_t{storage} * width; ++i) v[i] = i < uint64_t{rows} * width ? floatToBf16(x[i]) : kNaN;
  return g;
}
struct Run {
  std::vector<float> y;  // [rows][N]
  std::vector<std::string> pipelines;
  std::vector<std::array<uint64_t, 6>> grids;
  std::vector<std::vector<uint32_t>> constants;
  bool intact = true;
  uint64_t allocated = 0;  // bytes the backend allocated while the run encoded and ran
};
enum class Kind { Plain, Residual, Head, SwiGlu, GateUp };
// One run of the projection's production plan for `rows` rows (a chunk's tail of `chunkRows`): Plain into bf16,
// Residual with `residual`, Head into fp32, SwiGlu the FFN down(silu(gate x) * up x) + residual, GateUp the pair
// silu(gate x) * up x alone, `p` its up projection, as a target whose FFN ends in a post norm runs it before its
// plain down projection.
Run run(MetalBackend &backend, const Linear &linear, Kind kind, const Projection &p, const std::vector<float> &x,
        const std::vector<float> &residual, uint32_t rows, uint32_t chunkRows = 0, const Projection *gate = nullptr,
        const Projection *up = nullptr) {
  const uint32_t scratchRows = std::max(rows, chunkRows);
  const bool ffn = kind == Kind::SwiGlu, pair = kind == Kind::GateUp;
  if (pair) up = &p;
  // A run plans the FFN's three projections, the pair's two, or the one.
  const uint32_t storage = ffn    ? storageOf(linear, {gate, up, &p}, scratchRows)
                           : pair ? storageOf(linear, {gate, up}, scratchRows)
                                  : storageOf(linear, {&p}, scratchRows);
  const uint32_t inWidth = ffn || pair ? gate->inputSize : p.inputSize, outWidth = p.outputSize;
  const Scratch scratch(backend, ffn    ? scratchOf(linear, {gate, up, &p}, scratchRows)
                                 : pair ? scratchOf(linear, {gate, up}, scratchRows)
                                        : scratchOf(linear, {&p}, scratchRows));
  const Guarded input = inputRows(backend, x, inWidth, rows, storage);
  const uint64_t outBytes = uint64_t{storage} * outWidth * (kind == Kind::Head ? 4 : 2);
  const Guarded output(backend, outBytes, 0xFF);
  Guarded res;
  if (kind == Kind::Residual || ffn) res = inputRows(backend, residual, outWidth, rows, storage);
  Guarded gateScratch, intermediate;
  if (ffn || pair) gateScratch = Guarded(backend, uint64_t{storage} * gate->outputSize * 2, 0xFF);
  if (ffn) intermediate = Guarded(backend, uint64_t{storage} * up->outputSize * 2, 0xFF);
  const uint64_t before = backend.memoryStats().allocatedBytes;
  CommandGraph graph;
  switch (kind) {
    case Kind::Plain:
    case Kind::Head: linear.addProjection(graph, input.view, p, output.view, rows, scratch.bindings(), chunkRows); break;
    case Kind::Residual:
      linear.addResidualProjection(graph, input.view, p, res.view, output.view, rows, scratch.bindings(), chunkRows);
      break;
    case Kind::SwiGlu:
      linear.addSwiGlu(graph, {gate, up, &p}, {input.view, gateScratch.view, intermediate.view, scratch.bindings()},
                       res.view, output.view, rows, chunkRows);
      break;
    case Kind::GateUp:
      linear.addGateUp(graph, {gate, up, nullptr}, {input.view, gateScratch.view, output.view, scratch.bindings()},
                       rows, chunkRows);
      break;
  }
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  Run out;
  out.allocated = backend.memoryStats().allocatedBytes - before;
  out.intact = scratch.intact() && input.intact() && output.intact() && res.intact() && gateScratch.intact() &&
               intermediate.intact();
  for (const auto &d : graph.dispatches()) {
    out.pipelines.push_back(d.pipelineName);
    const auto g = d.threadgroups, t = d.threadsPerThreadgroup;
    out.grids.push_back({g.x, g.y, g.z, t.x, t.y, t.z});
    out.constants.push_back(d.constants);
  }
  if (p.lora) {
    const char *finish = kind == Kind::Head     ? "lora_tile_a_f32"
                         : kind == Kind::Plain  ? "lora_tile_a"
                         : kind == Kind::GateUp ? "lora_tile_g"
                                                : "lora_tile_r";
    if (out.pipelines.empty() || out.pipelines.back() != finish)
      fail(std::string("expected the projection to finish with ") + finish);
  }
  if (ffn || pair) {
    const auto has = [&](const char *name) {
      return std::find(out.pipelines.begin(), out.pipelines.end(), name) != out.pipelines.end();
    };
    if (has("lora_tile_a") != bool(gate->lora)) fail("gate epilogue does not match its adapter");
    if (has("lora_tile_g") != bool(up->lora)) fail("up epilogue does not match its adapter");
  }
  out.y.resize(uint64_t{rows} * outWidth);
  if (kind == Kind::Head) {
    std::memcpy(out.y.data(), output.view.contents(), out.y.size() * 4);
  } else {
    const auto *v = static_cast<const uint16_t *>(output.view.contents());
    for (size_t i = 0; i < out.y.size(); ++i) out.y[i] = bf16ToFloat(v[i]);
  }
  return out;
}

// ---------------------------------------------------------------- the fp64 reference
// out[r][c] = sum_k W[c][k] x[r][k] of a parts' tensors side by side; and |W||x| for its bound.
std::vector<double> matmul(const std::vector<const Tensor *> &parts, const std::vector<float> &x, uint32_t rows) {
  uint32_t columns = 0;
  for (const Tensor *t : parts) columns += t->N;
  std::vector<double> out(uint64_t{rows} * columns);
  double *o = out.data();
  const float *in = x.data();
  uint32_t offset = 0;
  for (const Tensor *t : parts) {
    const float *W = t->W.data();
    const uint32_t K = t->K, at = offset;
    dispatch_apply(t->N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
      for (uint32_t r = 0; r < rows; ++r) {
        double s = 0;
        for (uint32_t k = 0; k < K; ++k) s += double(W[n * K + k]) * in[uint64_t{r} * K + k];
        o[uint64_t{r} * columns + at + n] = s;
      }
    });
    offset += t->N;
  }
  return out;
}
// A module's update s B (A x) of each row, into `delta` at column `column` of `columns`, and sum |s B| |A x| into
// `magnitude`; `order` maps the module's input j (the grouped order its A was trained on) to x's column.
void update(const Module &m, double scale, const std::vector<float> &x, uint32_t rows, uint32_t width,
            const std::vector<uint32_t> &order, uint32_t column, uint32_t columns, std::vector<double> &delta,
            std::vector<double> &magnitude) {
  const uint32_t r = uint32_t(m.a.size() / m.in);
  std::vector<double> t(r), tAbs(r);
  for (uint32_t row = 0; row < rows; ++row) {
    const float *in = x.data() + uint64_t{row} * width;
    for (uint32_t j = 0; j < r; ++j) {
      double s = 0, a = 0;
      for (uint32_t k = 0; k < m.in; ++k) {
        const double v = double(m.a[uint64_t{j} * m.in + k]) * in[order.empty() ? k : order[k]];
        s += v;
        a += std::fabs(v);
      }
      t[j] = s;
      tAbs[j] = a;
    }
    for (uint32_t c = 0; c < m.out; ++c) {
      double s = 0, a = 0;
      for (uint32_t j = 0; j < r; ++j) {
        s += double(m.b[uint64_t{c} * r + j]) * t[j];
        a += std::fabs(double(m.b[uint64_t{c} * r + j])) * tAbs[j];
      }
      delta[uint64_t{row} * columns + column + c] += scale * s;
      magnitude[uint64_t{row} * columns + column + c] += scale * a;
    }
  }
}
// The grouped value-head order's input j at the tiled order's column (ops::GdnHeadOrder: value head h at
// (h % heads per key) * key heads + h / heads per key).
std::vector<uint32_t> tiledOrder() {
  const uint32_t perKey = kGdnHeads.valueHeads / kGdnHeads.keyHeads;
  std::vector<uint32_t> order(kGdnValues);
  for (uint32_t h = 0; h < kGdnHeads.valueHeads; ++h)
    for (uint32_t d = 0; d < kGdnHeads.headDimension; ++d)
      order[h * kGdnHeads.headDimension + d] =
          ((h % perKey) * kGdnHeads.keyHeads + h / perKey) * kGdnHeads.headDimension + d;
  return order;
}
// The bf16 rotated rows H (D x) / 32 a rotated projection's weights read (gguf_rotate).
std::vector<float> rotatedRows(const std::vector<float> &x, uint32_t rows, uint32_t K, const std::vector<int8_t> &signs) {
  std::vector<float> out(uint64_t{rows} * K);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t b = 0; b < K; b += GGUF_ROTATION_BLOCK) {
      float *v = out.data() + uint64_t{r} * K + b;
      for (uint32_t i = 0; i < GGUF_ROTATION_BLOCK; ++i) v[i] = x[uint64_t{r} * K + b + i] * float(signs[b + i]);
      rotationButterflies(v);
      for (uint32_t i = 0; i < GGUF_ROTATION_BLOCK; ++i) v[i] = bf16ToFloat(floatToBf16(v[i] * kRotationScale));
    }
  return out;
}
std::vector<float> randomRows(uint32_t rows, uint32_t width, float magnitude = 1.f) {
  std::uniform_real_distribution<float> unit(-magnitude, magnitude);
  std::vector<float> x(uint64_t{rows} * width);
  for (float &v : x) v = bf16ToFloat(floatToBf16(unit(rng)));
  return x;
}

// What a projection's runs with and without its update show against the fp64 values.
struct Tally {
  uint64_t values = 0, outside = 0;
  double worstExcess = 0, deltaError = 0, deltaRms = 0, noise = 0, loraError = 0, baseError = 0, reference = 0;
  std::string first;
  void add(const Tally &o) {
    values += o.values;
    outside += o.outside;
    worstExcess = std::max(worstExcess, o.worstExcess);
    deltaError += o.deltaError;
    deltaRms += o.deltaRms;
    noise += o.noise;
    loraError += o.loraError;
    baseError += o.baseError;
    reference += o.reference;
    if (first.empty()) first = o.first;
  }
  [[nodiscard]] double deltaRelative() const { return deltaRms ? std::sqrt(deltaError / deltaRms) : 0; }
  // The updates' error within 3% of their rms past the noise of rounding both runs' outputs (four times the
  // variance of one rounding each).
  [[nodiscard]] bool deltaWithin() const { return deltaError <= 9e-4 * deltaRms + noise; }
};
// Each output of `lora` within |base - ref base| + 2^-7 sum |s B||A x| + 2 bf16 units (fp32: 2^-20 |y|) of the fp64
// ref base + delta; the rms of lora - base against delta.
Tally compare(const Run &lora, const Run &base, const std::vector<double> &refBase, const std::vector<double> &delta,
              const std::vector<double> &magnitude, bool fp32, const std::string &label) {
  Tally t;
  for (size_t i = 0; i < lora.y.size(); ++i) {
    const double want = refBase[i] + delta[i], got = lora.y[i], plain = base.y[i];
    ++t.values;
    // An infinite logit would give itself an infinite tolerance and rounding noise.
    if (!std::isfinite(got) || !std::isfinite(plain) || !std::isfinite(want) || !std::isfinite(magnitude[i])) {
      if (!t.outside++) t.first = label + ": non-finite value at " + std::to_string(i);
      continue;
    }
    const double units = fp32 ? std::ldexp(std::max({std::fabs(got), std::fabs(plain), std::fabs(want)}), -20)
                              : 2.0 * ulpBf16(float(std::max({std::fabs(got), std::fabs(plain), std::fabs(want)})));
    const double allowed = std::fabs(plain - refBase[i]) + std::ldexp(magnitude[i], -7) + units;
    const double error = std::fabs(got - want);
    if (!(error <= allowed)) {
      if (!t.outside++)
        t.first = label + ": value " + std::to_string(i) + " is " + fixed(got, 7) + " where PEFT's is " +
                  fixed(want, 7) + " (base run " + fixed(plain, 7) + ", allowed " + fixed(allowed, 3) + ")";
      t.worstExcess = std::max(t.worstExcess, std::isfinite(error) ? error / allowed : 1e30);
    }
    const double d = (got - plain) - delta[i];
    t.deltaError += std::isfinite(d) ? d * d : 1e30;
    t.deltaRms += delta[i] * delta[i];
    const double ul = fp32 ? std::ldexp(std::fabs(got), -20) : ulpBf16(float(got)),
                 ub = fp32 ? std::ldexp(std::fabs(plain), -20) : ulpBf16(float(plain));
    t.noise += (ul * ul + ub * ub) / 3;
    t.loraError += (got - want) * (got - want);
    t.baseError += (plain - refBase[i]) * (plain - refBase[i]);
    t.reference += want * want;
  }
  return t;
}

// Neither run may supply a non-finite logit, even where the finite reference agrees with the other run.
void checkFiniteLogits() {
  Run good, bad;
  good.y = {1.f};
  for (const float value : {INFINITY, -INFINITY, NAN}) {
    bad.y = {value};
    if (!compare(bad, good, {1}, {0}, {0}, true, "head").outside ||
        !compare(good, bad, {1}, {0}, {0}, true, "head").outside)
      throw std::runtime_error("PEFT comparison accepted a non-finite logit");
  }
}

// ---------------------------------------------------------------- a layer in one format
struct Layer {
  uint32_t format = 0;
  bool rotated = false;
  std::vector<int8_t> signs;
  Tensor q, k, v, o, gate, up, down, qkv, z, ba, outTiled, outGrouped, head;
  Projection attention, output, gateP, upP, downP, gdnIn, gdnOutTiled, gdnOutGrouped;
  model::QwenTargetWeightsBase weights;  // its logitsProjection: the head
};
std::unique_ptr<Layer> makeLayer(MetalBackend &backend, uint32_t f, bool rotated) {
  auto l = std::make_unique<Layer>();
  l->format = f;
  l->rotated = rotated;
  l->q = tensor(backend, f, kQuery, kHidden);
  l->k = tensor(backend, f, kKv, kHidden);
  l->v = tensor(backend, f, kKv, kHidden);
  l->o = tensor(backend, f, kHidden, kQuery);
  l->gate = tensor(backend, f, kFfn, kHidden);
  l->up = tensor(backend, f, kFfn, kHidden);
  l->down = tensor(backend, f, kHidden, kFfn);
  l->qkv = tensor(backend, f, kGdnQkv, kHidden);
  l->z = tensor(backend, f, kGdnZ, kHidden);
  l->ba = tensor(backend, f, kGdnBa, kHidden);
  l->outTiled = tensor(backend, f, kHidden, kGdnValues);
  l->outGrouped = tensor(backend, f, kHidden, kGdnValues);
  l->head = tensor(backend, f, kVocabulary, kHidden);
  l->attention = projection({&l->q, &l->k, &l->v});
  l->output = projection({&l->o});
  l->gateP = projection({&l->gate});
  l->upP = projection({&l->up});
  l->downP = projection({&l->down});
  l->gdnIn = projection({&l->qkv, &l->z, &l->ba});
  l->gdnOutTiled = projection({&l->outTiled});
  l->gdnOutGrouped = projection({&l->outGrouped});
  l->weights.logitsProjection = projection({&l->head});
  l->weights.logitsProjection.destination = FloatOutput::Float32;
  if (rotated) {
    l->signs.resize(kHidden);
    for (int8_t &s : l->signs) s = rng() & 1 ? 1 : -1;
    const MetalBuffer signs = upload(backend, l->signs.data(), kHidden);
    for (Projection *p : {&l->attention, &l->gateP, &l->upP, &l->gdnIn, &l->weights.logitsProjection})
      p->rotation.signs = signs;
  }
  return l;
}
// The layer's three decoder layers as the loader sees them: 0 attention and FFN, 1 a GGUF's GDN (tiled output
// order), 2 a safetensors target's GDN (grouped).
std::vector<model::LoraLayerTargets> targets(Layer &l) {
  std::vector<model::LoraLayerTargets> t(3);
  t[0].attentionInput = &l.attention;
  t[0].attentionOutput = &l.output;
  t[0].gate = &l.gateP;
  t[0].up = &l.upP;
  t[0].down = &l.downP;
  t[1].gdnInput = &l.gdnIn;
  t[1].gdnOutput = &l.gdnOutTiled;
  t[1].gdnOutputOrder = GdnHeadOrder::Tiled;
  t[2].gdnInput = &l.gdnIn;  // layer 2 updates no input: its own tensors are layer 1's here, unused
  t[2].gdnOutput = &l.gdnOutGrouped;
  t[2].gdnOutputOrder = GdnHeadOrder::Grouped;
  return t;
}
// What targets() gives each module, as the shapes loraAdapterBytes checks an adapter against before the
// weights load.
model::LoraTargetShapes layerShapes() {
  model::LoraTargetShapes s;
  s.layers.resize(3);
  model::LoraTargetShapes::Layer &first = s.layers[0];
  first.query = {kQuery, kHidden};
  first.key = first.value = {kKv, kHidden};
  first.attentionOutput = {kHidden, kQuery};
  first.gate = first.up = {kFfn, kHidden};
  first.down = {kHidden, kFfn};
  for (const uint32_t layer : {1u, 2u}) {
    model::LoraTargetShapes::Layer &gdn = s.layers[layer];
    gdn.gdnQkv = {kGdnQkv, kHidden};
    gdn.gdnZ = {kGdnZ, kHidden};
    gdn.gdnBeta = gdn.gdnAlpha = {kGdnHeads.valueHeads, kHidden};
    gdn.gdnOutput = {kHidden, kGdnValues};
  }
  s.head = {kVocabulary, kHidden};
  return s;
}
// The adapter's modules over the layer: every module but layer 0's k_proj (a fused projection's segment without
// an update), and layer 2's out_proj alone.
struct Adapter {
  uint32_t rank = 0;
  double alpha = 0, scale = 0;
  bool rslora = false;
  Dtype dtype = Dtype::F32;
  Module q, v, o, gate, up, down, qkv, z, beta, gdnAlpha, outTiled, outGrouped, head;
  // rank_pattern gives v_proj (by its whole name), in_proj_b and up_proj (by their trailing parts) ranks of their
  // own, and alpha_pattern in_proj_b an alpha of its own: their projections run at their largest padded rank, the
  // rest of each module's rows zeros. The gate and up are separate projections with independent padding.
  uint32_t vRank = 0, betaRank = 0, upRank = 0;
  double betaAlpha = 0;
  [[nodiscard]] std::vector<Module> modules() const {
    return {q, v, o, gate, up, down, qkv, z, beta, gdnAlpha, outTiled, outGrouped, head};
  }
  [[nodiscard]] std::string rankPattern() const {
    return "{\"model.layers.0.self_attn.v_proj\": " + std::to_string(vRank) + ", \"linear_attn.in_proj_b\": " +
           std::to_string(betaRank) + ", \"mlp.up_proj\": " + std::to_string(upRank) + "}";
  }
  [[nodiscard]] std::string alphaPattern() const { return "{\"in_proj_b\": " + std::to_string(betaAlpha) + "}"; }
  [[nodiscard]] model::LoraAdapterLayout layout() const {
    model::LoraAdapterLayout result(rank, float(scale));
    result.alpha = alpha;
    result.rsLora = rslora;
    result.rankPattern = {{"model.layers.0.self_attn.v_proj", vRank}, {"linear_attn.in_proj_b", betaRank},
                          {"mlp.up_proj", upRank}};
    result.alphaPattern = {{"in_proj_b", betaAlpha}};
    return result;
  }
};
// The rms of W x over inputs of rms `inputRms`.
double outputRms(const Tensor &t, double inputRms) {
  double sum = 0;
  for (const float w : t.W) sum += double(w) * w;
  return std::sqrt(sum / t.N) * inputRms;
}
// An adapter whose updates are `fraction` of each projection's own outputs in rms.
Adapter randomAdapter(const Layer &l, uint32_t rank, double alpha, bool rslora, Dtype d, double fraction) {
  const auto scaleOf = [&](double moduleAlpha, uint32_t moduleRank) {
    return moduleAlpha / (rslora ? std::sqrt(double(moduleRank)) : double(moduleRank));
  };
  Adapter a;
  a.rank = rank;
  a.alpha = alpha;
  a.scale = scaleOf(alpha, rank);
  a.rslora = rslora;
  a.dtype = d;
  a.vRank = rank + 5;
  a.betaRank = rank > 2 ? rank / 2 : rank + 2;
  a.upRank = rank > 32 ? rank / 2 : rank + 32;
  a.betaAlpha = 2 * alpha;
  const double s = a.scale, x = 1 / std::sqrt(3.0);
  const auto target = [&](const Tensor &t, double inputRms = 1 / std::sqrt(3.0)) {
    return fraction * outputRms(t, inputRms);
  };
  // The FFN's intermediate silu(gate x) * up x, of a few rows.
  const std::vector<float> sample = randomRows(4, kHidden);
  const std::vector<double> g = matmul({&l.gate}, sample, 4), u = matmul({&l.up}, sample, 4);
  double h = 0;
  for (size_t i = 0; i < g.size(); ++i) h += std::pow(g[i] / (1 + std::exp(-g[i])) * u[i], 2);
  h = std::sqrt(h / g.size());
  a.q = randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, rank, s, target(l.q), d);
  const double vScale = scaleOf(alpha, a.vRank), betaScale = scaleOf(a.betaAlpha, a.betaRank);
  a.v = randomModule("model.layers.0.self_attn.v_proj", kHidden, kKv, a.vRank, vScale, target(l.v), d);
  a.v.scale = vScale;
  a.o = randomModule("model.layers.0.self_attn.o_proj", kQuery, kHidden, rank, s, target(l.o), d);
  a.gate = randomModule("model.layers.0.mlp.gate_proj", kHidden, kFfn, rank, s, target(l.gate), d);
  const double upScale = scaleOf(alpha, a.upRank);
  a.up = randomModule("model.layers.0.mlp.up_proj", kHidden, kFfn, a.upRank, upScale, target(l.up), d);
  a.up.scale = upScale;
  a.down = randomModule("model.layers.0.mlp.down_proj", kFfn, kHidden, rank, s, target(l.down, h), d, h);
  a.qkv = randomModule("model.layers.1.linear_attn.in_proj_qkv", kHidden, kGdnQkv, rank, s, target(l.qkv), d);
  a.z = randomModule("model.layers.1.linear_attn.in_proj_z", kHidden, kGdnZ, rank, s, target(l.z), d);
  // b and a: one slot of the b|a segment, of their ranks together.
  a.beta = randomModule("model.layers.1.linear_attn.in_proj_b", kHidden, kGdnHeads.valueHeads, a.betaRank, betaScale,
                        target(l.ba), d);
  a.beta.scale = betaScale;
  a.gdnAlpha =
      randomModule("model.layers.1.linear_attn.in_proj_a", kHidden, kGdnHeads.valueHeads, rank, s, target(l.ba), d);
  a.outTiled = randomModule("model.layers.1.linear_attn.out_proj", kGdnValues, kHidden, rank, s, target(l.outTiled), d);
  a.outGrouped =
      randomModule("model.layers.2.linear_attn.out_proj", kGdnValues, kHidden, rank, s, target(l.outGrouped), d);
  a.head = randomModule("lm_head", kHidden, kVocabulary, rank, s, target(l.head), d, x);
  return a;
}
Adapter zeroAdapter(const Adapter &a) {
  Adapter z = a;
  for (Module *m : {&z.q, &z.v, &z.o, &z.gate, &z.up, &z.down, &z.qkv, &z.z, &z.beta, &z.gdnAlpha, &z.outTiled,
                    &z.outGrouped, &z.head})
    *m = zeroModule(*m);
  return z;
}
// The layer's projections without their updates (as a target without an adapter holds them) and with them.
struct Updated {
  Projection attention, output, gate, up, down, gdnIn, outTiled, outGrouped, head;
};
Updated copies(const Layer &l) {
  return {l.attention, l.output, l.gateP, l.upP, l.downP, l.gdnIn, l.gdnOutTiled, l.gdnOutGrouped,
          l.weights.logitsProjection};
}
Updated withoutUpdates(const Layer &l) {
  Updated u = copies(l);
  for (Projection *p : {&u.attention, &u.output, &u.gate, &u.up, &u.down, &u.gdnIn, &u.outTiled, &u.outGrouped, &u.head})
    p->lora = {};
  return u;
}
// The buffer planned at load time stays resident only if the adapter has a live update.
Updated attach(MetalBackend &backend, Layer &l, const Adapter &a, const fs::path &dir, const std::string &label,
               bool zero = false) {
  writeAdapter(dir, a.modules(), a.dtype, adapterConfig(a.rank, a.alpha, a.rslora, "", a.rankPattern(), a.alphaPattern()));
  const model::LoraAdapterLayout layout = a.layout();
  const model::LoraTargetShapes shapes =
      model::loraTargetShapes(targets(l), l.weights.logitsProjection, false, kGdnHeads);
  if (!(shapes == layerShapes())) fail(label + ": the layer's projections give other shapes than layerShapes");
  const uint64_t planned = model::loraAdapterBytes(dir, layout, shapes);
  for (Projection *p : {&l.attention, &l.output, &l.gateP, &l.upP, &l.downP, &l.gdnIn, &l.gdnOutTiled,
                        &l.gdnOutGrouped, &l.weights.logitsProjection})
    p->lora = {};
  l.weights.actualAllocatedBytes = 0;
  l.weights.manifestFingerprintSha256 = "target";
  const std::vector<model::LoraLayerTargets> t = targets(l);
  const uint64_t before = backend.memoryStats().allocatedBytes;
  model::attachLoraAdapter(backend, t, dir, layout, l.weights, false, kGdnHeads);
  const uint64_t allocated = backend.memoryStats().allocatedBytes - before;
  if (l.weights.manifestFingerprintSha256 == "target") fail(label + ": missing adapter fingerprint");
  // MTLResource.allocatedSize rounds a buffer up to the device's pages.
  const bool resident = zero ? allocated == 0 : allocated >= planned && allocated <= planned + 16384;
  if (!planned || !resident || l.weights.actualAllocatedBytes != allocated)
    fail(label + ": the adapter allocates " + std::to_string(allocated) + " bytes (weights count " +
         std::to_string(l.weights.actualAllocatedBytes) + ") where loraAdapterBytes plans " + std::to_string(planned));
  for (const Projection *p : {&l.attention, &l.output, &l.gateP, &l.upP, &l.downP, &l.gdnIn, &l.gdnOutTiled,
                              &l.gdnOutGrouped, &l.weights.logitsProjection})
    if (bool(p->lora) == zero) fail(label + ": projection update does not match the adapter");
  if (zero) return copies(l);
  const auto checkRank = [&](const Projection &p, uint32_t rank, const char *name) {
    const uint32_t padded = (rank + GGUF_STAGED_STEP - 1) / GGUF_STAGED_STEP * GGUF_STAGED_STEP;
    if (p.lora.rank != padded || p.lora.a.outputSize != padded)
      fail(label + ": " + name + " rank " + std::to_string(rank) + " should pad to " + std::to_string(padded));
  };
  checkRank(l.gateP, a.rank, "gate_proj");
  checkRank(l.upP, a.upRank, "up_proj");
  return copies(l);
}

// The fp64 references of a run of `rows` rows of every projection of the layer, without and with the adapter.
struct References {
  std::vector<float> x, xGdnOut, xAttnOut, residual;
  std::vector<double> attention, output, gdnIn, outTiled, outGrouped, head;  // W x (+ residual)
  std::vector<double> dAttention, dOutput, dGdnIn, dOutTiled, dOutGrouped, dHead;
  std::vector<double> mAttention, mOutput, mGdnIn, mOutTiled, mOutGrouped, mHead;
  std::vector<double> ffnBase, ffnLora;  // residual + down(silu(gate) * up), fp64 throughout
};
double silu(double v) { return v / (1 + std::exp(-v)); }
References references(const Layer &l, const Adapter &a, uint32_t rows) {
  References r;
  r.x = randomRows(rows, kHidden);
  r.xAttnOut = randomRows(rows, kQuery);
  r.xGdnOut = randomRows(rows, kGdnValues);
  const std::vector<float> x = l.rotated ? rotatedRows(r.x, rows, kHidden, l.signs) : r.x;
  const auto zeros = [&](uint32_t columns) { return std::vector<double>(uint64_t{rows} * columns, 0.0); };
  const std::vector<uint32_t> none;
  r.attention = matmul({&l.q, &l.k, &l.v}, x, rows);
  r.dAttention = zeros(kQuery + 2 * kKv);
  r.mAttention = zeros(kQuery + 2 * kKv);
  update(a.q, negativeControl ? 1.1 * a.scale : a.scale, r.x, rows, kHidden, none, 0, kQuery + 2 * kKv, r.dAttention,
         r.mAttention);
  update(a.v, a.v.scale, r.x, rows, kHidden, none, kQuery + kKv, kQuery + 2 * kKv, r.dAttention, r.mAttention);
  r.output = matmul({&l.o}, r.xAttnOut, rows);
  r.dOutput = zeros(kHidden);
  r.mOutput = zeros(kHidden);
  update(a.o, a.scale, r.xAttnOut, rows, kQuery, none, 0, kHidden, r.dOutput, r.mOutput);
  const uint32_t gdnColumns = kGdnQkv + kGdnZ + kGdnBa;
  r.gdnIn = matmul({&l.qkv, &l.z, &l.ba}, x, rows);
  r.dGdnIn = zeros(gdnColumns);
  r.mGdnIn = zeros(gdnColumns);
  update(a.qkv, a.scale, r.x, rows, kHidden, none, 0, gdnColumns, r.dGdnIn, r.mGdnIn);
  update(a.z, a.scale, r.x, rows, kHidden, none, kGdnQkv, gdnColumns, r.dGdnIn, r.mGdnIn);
  update(a.beta, a.beta.scale, r.x, rows, kHidden, none, kGdnQkv + kGdnZ, gdnColumns, r.dGdnIn, r.mGdnIn);
  update(a.gdnAlpha, a.scale, r.x, rows, kHidden, none, kGdnQkv + kGdnZ + kGdnHeads.valueHeads, gdnColumns, r.dGdnIn,
         r.mGdnIn);
  r.outTiled = matmul({&l.outTiled}, r.xGdnOut, rows);
  r.outGrouped = matmul({&l.outGrouped}, r.xGdnOut, rows);
  r.dOutTiled = zeros(kHidden);
  r.mOutTiled = zeros(kHidden);
  r.dOutGrouped = zeros(kHidden);
  r.mOutGrouped = zeros(kHidden);
  update(a.outTiled, a.scale, r.xGdnOut, rows, kGdnValues, negativeControl ? none : tiledOrder(), 0, kHidden,
         r.dOutTiled, r.mOutTiled);
  update(a.outGrouped, a.scale, r.xGdnOut, rows, kGdnValues, none, 0, kHidden, r.dOutGrouped, r.mOutGrouped);
  r.head = matmul({&l.head}, x, rows);
  r.dHead = zeros(kVocabulary);
  r.mHead = zeros(kVocabulary);
  update(a.head, a.scale, r.x, rows, kHidden, none, 0, kVocabulary, r.dHead, r.mHead);
  // The FFN: h = silu(gate) * up, residual + down h, without and with every update.
  const std::vector<double> g = matmul({&l.gate}, x, rows), u = matmul({&l.up}, x, rows);
  std::vector<double> dg = zeros(kFfn), du = zeros(kFfn), m = zeros(kFfn);
  update(a.gate, a.scale, r.x, rows, kHidden, none, 0, kFfn, dg, m);
  update(a.up, a.up.scale, r.x, rows, kHidden, none, 0, kFfn, du, m);
  for (const bool lora : {false, true}) {
    std::vector<float> h(uint64_t{rows} * kFfn);
    for (size_t i = 0; i < h.size(); ++i)
      h[i] = float(silu(g[i] + (lora ? dg[i] : 0)) * (u[i] + (lora ? du[i] : 0)));
    std::vector<double> y = matmul({&l.down}, h, rows);
    if (lora) {
      std::vector<double> dd = zeros(kHidden), md = zeros(kHidden);
      update(a.down, a.scale, h, rows, kFfn, none, 0, kHidden, dd, md);
      for (size_t i = 0; i < y.size(); ++i) y[i] += dd[i];
    }
    (lora ? r.ffnLora : r.ffnBase) = std::move(y);
  }
  // The residual rows, of the magnitude of the smallest of the residual plans' sums, so that its rounding leaves
  // their updates in sight: a model's stream past them hides an update as it hides the sums.
  double smallest = 1e30;
  for (const std::vector<double> *sums : {&r.output, &r.outTiled, &r.outGrouped, &r.ffnBase}) {
    double sum = 0;
    for (const double v : *sums) sum += v * v;
    smallest = std::min(smallest, std::sqrt(sum / sums->size()));
  }
  r.residual = randomRows(rows, kHidden, float(smallest * std::sqrt(3.0)));
  for (std::vector<double> *sums : {&r.output, &r.outTiled, &r.outGrouped, &r.ffnBase, &r.ffnLora})
    for (size_t i = 0; i < sums->size(); ++i) (*sums)[i] += r.residual[i];
  return r;
}

// The FFN's error against fp64, as an rms fraction of its output past the residual.
double ffnError(const std::vector<float> &y, const std::vector<double> &want, const std::vector<float> &residual) {
  double e = 0, s = 0;
  for (size_t i = 0; i < y.size(); ++i) {
    e += (y[i] - want[i]) * (y[i] - want[i]);
    s += (want[i] - residual[i]) * (want[i] - residual[i]);
  }
  return std::sqrt(e / s);
}
bool takesLoraPipelines(const Run &r) {
  return std::any_of(r.pipelines.begin(), r.pipelines.end(),
                     [](const std::string &p) { return p.find("lora") != std::string::npos || p.find("float_few") != std::string::npos; });
}

// The test's unquantized rows cannot run a residual epilogue. The FFN
// also needs a full input tile before it can reach that check.
bool unsupportedBase(uint32_t format, Kind kind, std::string_view reason) {
  if (format != FMT_COUNT) return false;
  if (kind == Kind::SwiGlu && reason.starts_with("projection input buffer holds ")) return true;
  return (kind == Kind::Residual || kind == Kind::SwiGlu) && reason == "float segments take no epilogue";
}

// Every projection of the layer at `rows` rows (a chunk tail of `chunkRows`), with and without the adapter.
void checkRows(MetalBackend &backend, const Linear &linear, const Layer &l, const Updated &lora, const Updated &base,
               const Adapter &a, uint32_t rows, uint32_t chunkRows, const std::string &label,
               std::map<std::string, Tally> &total, std::vector<std::string> &paths) {
  const References r = references(l, a, rows);
  const std::string at = label + " rows " + std::to_string(rows) + (chunkRows ? " of " + std::to_string(chunkRows) : "");
  const auto both = [&](Kind kind, const Projection &withUpdate, const Projection &without, const std::vector<float> &x,
                        const std::vector<double> &refBase, const std::vector<double> &delta,
                        const std::vector<double> &magnitude, const char *what) {
    Run b, u;
    try {
      b = run(backend, linear, kind, without, x, r.residual, rows, chunkRows);
    } catch (const std::exception &e) {
      if (!unsupportedBase(l.format, kind, e.what())) throw;
      const std::string skipped = what + std::string(" at ") + std::to_string(rows) + " rows: no plan without the update either (" + e.what() + ")";
      if (std::find(paths.begin(), paths.end(), skipped) == paths.end()) paths.push_back(skipped);
      return;
    }
    try {
      u = run(backend, linear, kind, withUpdate, x, r.residual, rows, chunkRows);
    } catch (const std::exception &e) {
      fail(at + " " + what + ": the projection runs without its update but not with it: " + e.what());
      return;
    }
    if (!b.intact || !u.intact) fail(at + " " + what + ": a write past a buffer");
    if (u.allocated || b.allocated) fail(at + " " + what + ": a run allocated " + std::to_string(u.allocated) + " bytes");
    if (takesLoraPipelines(b)) fail(at + " " + what + ": the projection without an update ran a LoRA kernel");
    const Tally t = compare(u, b, refBase, delta, magnitude, kind == Kind::Head, at + " " + what);
    if (t.outside) fail(t.first + " (" + std::to_string(t.outside) + " of " + std::to_string(t.values) + " outside)");
    if (!t.deltaWithin())
      fail(at + " " + what + ": the update's rms error is " + fixed(100 * t.deltaRelative(), 3) +
           "% of its rms, past its rounding");
    total[what].add(t);
    std::string path = what + std::string(":");
    for (const std::string &p : u.pipelines) path += " " + p;
    if (std::find(paths.begin(), paths.end(), path) == paths.end()) paths.push_back(path);
  };
  both(Kind::Plain, lora.attention, base.attention, r.x, r.attention, r.dAttention, r.mAttention, "q|k|v");
  both(Kind::Residual, lora.output, base.output, r.xAttnOut, r.output, r.dOutput, r.mOutput, "o");
  both(Kind::Plain, lora.gdnIn, base.gdnIn, r.x, r.gdnIn, r.dGdnIn, r.mGdnIn, "qkv|z|ba");
  both(Kind::Residual, lora.outTiled, base.outTiled, r.xGdnOut, r.outTiled, r.dOutTiled, r.mOutTiled, "out tiled");
  both(Kind::Residual, lora.outGrouped, base.outGrouped, r.xGdnOut, r.outGrouped, r.dOutGrouped, r.mOutGrouped,
       "out grouped");
  both(Kind::Head, lora.head, base.head, r.x, r.head, r.dHead, r.mHead, "head");
  // The FFN: its error with the updates at most that of its run without them and 2^-8, its updates' within 4%.
  Run b, u;
  try {
    b = run(backend, linear, Kind::SwiGlu, base.down, r.x, r.residual, rows, chunkRows, &base.gate, &base.up);
  } catch (const std::exception &e) {
    if (!unsupportedBase(l.format, Kind::SwiGlu, e.what())) throw;
    const std::string skipped = "ffn at " + std::to_string(rows) + " rows: no plan without the updates either (" + e.what() + ")";
    if (std::find(paths.begin(), paths.end(), skipped) == paths.end()) paths.push_back(skipped);
    return;
  }
  try {
    u = run(backend, linear, Kind::SwiGlu, lora.down, r.x, r.residual, rows, chunkRows, &lora.gate, &lora.up);
  } catch (const std::exception &e) {
    fail(at + " ffn: the FFN runs without its updates but not with them: " + e.what());
    return;
  }
  if (!b.intact || !u.intact) fail(at + " ffn: a write past a buffer");
  if (takesLoraPipelines(b)) fail(at + " ffn: the FFN without updates ran a LoRA kernel");
  const double eBase = ffnError(b.y, r.ffnBase, r.residual), eLora = ffnError(u.y, r.ffnLora, r.residual);
  double dError = 0, dRms = 0, noise = 0;
  for (size_t i = 0; i < u.y.size(); ++i) {
    const double want = r.ffnLora[i] - r.ffnBase[i], got = double(u.y[i]) - b.y[i];
    dError += (got - want) * (got - want);
    dRms += want * want;
    const double sums = ulpBf16(float(std::fabs(r.ffnLora[i] - r.residual[i])));
    noise += (ulpBf16(u.y[i]) * ulpBf16(u.y[i]) + ulpBf16(b.y[i]) * ulpBf16(b.y[i]) + sums * sums) / 3;
  }
  if (!(eLora <= 1.5 * eBase + std::ldexp(1.0, -8)))
    fail(at + " ffn: rms error " + fixed(100 * eLora, 3) + "% with the updates, " + fixed(100 * eBase, 3) +
         "% without");
  if (!(dError <= 16e-4 * dRms + noise))
    fail(at + " ffn: the updates' rms error is " + fixed(100 * std::sqrt(dError / dRms), 3) + "% of their rms");
  Tally ffn;
  ffn.values = u.y.size();
  ffn.deltaError = dError;
  ffn.deltaRms = dRms;
  ffn.noise = noise;
  for (size_t i = 0; i < u.y.size(); ++i) {
    ffn.loraError += (u.y[i] - r.ffnLora[i]) * (u.y[i] - r.ffnLora[i]);
    ffn.baseError += (b.y[i] - r.ffnBase[i]) * (b.y[i] - r.ffnBase[i]);
    ffn.reference += (r.ffnLora[i] - r.residual[i]) * (r.ffnLora[i] - r.residual[i]);
  }
  total["ffn"].add(ffn);
  std::string path = "ffn:";
  for (const std::string &p : u.pipelines) path += " " + p;
  if (std::find(paths.begin(), paths.end(), path) == paths.end()) paths.push_back(path);
}

// ---------------------------------------------------------------- sections
// The formats every row count runs on: GGUF's K-quants, Q8_0 and an IQ codebook, MXFP4, NVFP4, BF16, and MLX's
// affine 4- and 8-bit formats of groups of 64.
std::vector<uint32_t> deepFormats() {
  std::vector<uint32_t> formats = {Q4K, Q6K, Q80, IQ2XXS, MXFP4, NVFP4, BF16};
  for (uint32_t f = 0; f < FMT_COUNT; ++f)
    if (std::string(fmtName(f)) == "af4g64" || std::string(fmtName(f)) == "af8g64") formats.push_back(f);
  return formats;
}
const std::vector<uint32_t> kDecodeRows = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                           20, 25, 33, 37, 48, 64, 65, 100, 128};
const std::vector<uint32_t> kPrefillRows = {1, 16, 33, 100, 128, 129, 200, 300};

void formats(MetalBackend &backend, const std::vector<uint32_t> &only) {
  const Linear decode(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  const Linear prefill(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  const test::TemporaryDirectory root("splash-lora-peft");
  const std::vector<uint32_t> deep = deepFormats();
  // Each format a rank, alpha, dtype and rsLoRA of its own: ranks below, at and past a staged step.
  const uint32_t ranks[] = {16, 1, 33, 8, 64, 32};
  const double alphas[] = {32, 1, 16, 7.5, 128, 64};
  const Dtype dtypes[] = {Dtype::F32, Dtype::BF16, Dtype::F16};
  uint32_t index = 0;
  for (uint32_t f = 0; f <= FMT_COUNT; ++f) {
    for (const bool rotated : {false, true}) {
      if (rotated && f != PQ20 && f != Q4K) continue;
      if (!only.empty() && std::find(only.begin(), only.end(), f) == only.end()) continue;
      const bool isDeep = std::find(deep.begin(), deep.end(), f) != deep.end() || rotated || f == FMT_COUNT;
      const std::string name = formatName(f) + (rotated ? " rotated" : "");
      try {
        auto layer = makeLayer(backend, f, rotated);
        const uint32_t i = index++;
        const Adapter a = randomAdapter(*layer, ranks[i % 6], alphas[i % 6], i % 4 == 3, dtypes[i % 3], 0.7);
        const Updated base = withoutUpdates(*layer);
        const Updated lora = attach(backend, *layer, a, root.path() / name, name);
        std::map<std::string, Tally> decodeTally, prefillTally;
        std::vector<std::string> paths;
        const std::vector<uint32_t> decodeRows = isDeep ? kDecodeRows : std::vector<uint32_t>{1, 4, 9, 16, 37};
        const std::vector<uint32_t> prefillRows = isDeep ? kPrefillRows : std::vector<uint32_t>{100};
        for (const uint32_t rows : decodeRows)
          checkRows(backend, decode, *layer, lora, base, a, rows, 0, name + " decode", decodeTally, paths);
        for (const uint32_t rows : prefillRows)
          checkRows(backend, prefill, *layer, lora, base, a, rows, 0, name + " prefill", prefillTally, paths);
        if (isDeep) checkRows(backend, prefill, *layer, lora, base, a, 37, 512, name + " prefill", prefillTally, paths);
        Tally all;
        std::string kinds;
        for (const auto *tallies : {&decodeTally, &prefillTally})
          for (const auto &[kind, t] : *tallies) {
            all.add(t);
            kinds += std::string(tallies == &decodeTally ? " decode " : " prefill ") + kind + " " +
                     fixed(100 * t.deltaRelative(), 2) + "%";
          }
        std::cout << "  " << name << " r " << a.rank << " alpha " << a.alpha << (a.rslora ? " rslora" : "") << " "
                  << dtypeName(a.dtype) << ": " << all.values << " values, " << all.outside
                  << " outside; update rms error " << fixed(100 * all.deltaRelative(), 3) << "% (" << kinds.substr(1)
                  << "), rms error " << fixed(100 * std::sqrt(all.loraError / all.reference), 3) << "% with and "
                  << fixed(100 * std::sqrt(all.baseError / all.reference), 3) << "% without the update\n";
        if (isDeep)
          for (const std::string &p : paths) note(name + " " + p);
      } catch (const std::exception &e) {
        fail(name + ": " + e.what());
      }
    }
  }
  section("PEFT's y = W x + s B (A x), every format, decode and prefill rows");
}

// A zero adapter must take the same plans as the original model, including the paired SwiGLU path.
void zero(MetalBackend &backend) {
  const Linear decode(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  const Linear prefill(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  const test::TemporaryDirectory root("splash-lora-zero");
  std::vector<uint32_t> formats = deepFormats();
  formats.push_back(FMT_COUNT);
  struct Count {
    uint64_t compared = 0, refused = 0, values = 0;
  };
  std::map<std::string, Count> counts;
  for (const uint32_t f : formats)
    for (const bool rotated : {false, true}) {
      if (rotated && f != Q4K) continue;
      const std::string name = formatName(f) + (rotated ? " rotated" : "");
      try {
        auto layer = makeLayer(backend, f, rotated);
        const Adapter a = zeroAdapter(randomAdapter(*layer, 16, 32, false, Dtype::BF16, 0.7));
        const Updated base = withoutUpdates(*layer);
        const Updated lora = attach(backend, *layer, a, root.path() / name, name, true);
        for (const bool isDecode : {true, false})
          for (const uint32_t rows : isDecode ? std::vector<uint32_t>{1, 3, 8, 16, 25, 64, 100}
                                              : std::vector<uint32_t>{16, 100, 300}) {
            const Linear &linear = isDecode ? decode : prefill;
            const References r = references(*layer, a, rows);
            const auto same = [&](Kind kind, const Projection &u, const Projection &b, const std::vector<float> &x,
                                  const char *what) {
              const std::string key = std::string(isDecode ? "decode " : "prefill ") + what;
              const std::string at = name + " B = 0 " + key + " rows " + std::to_string(rows);
              Count &c = counts[key];
              Run rb;
              try {
                rb = run(backend, linear, kind, b, x, r.residual, rows, 0, &base.gate, &base.up);
              } catch (const std::exception &e) {
                if (!unsupportedBase(f, kind, e.what())) throw;
                ++c.refused;
                return;
              }
              const Run ru = run(backend, linear, kind, u, x, r.residual, rows, 0, &lora.gate, &lora.up);
              if (!rb.intact || !ru.intact || rb.allocated || ru.allocated) fail(at + ": unexpected write or allocation");
              if (takesLoraPipelines(ru) || ru.pipelines != rb.pipelines || ru.grids != rb.grids ||
                  ru.constants != rb.constants)
                fail(at + ": the dispatches changed");
              ++c.compared;
              for (size_t i = 0; i < ru.y.size(); ++i) {
                if (!std::isfinite(ru.y[i]) || !std::isfinite(rb.y[i]) ||
                    std::bit_cast<uint32_t>(ru.y[i]) != std::bit_cast<uint32_t>(rb.y[i])) {
                  fail(at + ": non-finite or unequal bits at output " + std::to_string(i));
                  return;
                }
                ++c.values;
              }
            };
            same(Kind::Plain, lora.attention, base.attention, r.x, "q|k|v");
            same(Kind::Residual, lora.output, base.output, r.xAttnOut, "o (residual)");
            same(Kind::Plain, lora.gdnIn, base.gdnIn, r.x, "qkv|z|ba");
            same(Kind::Residual, lora.outTiled, base.outTiled, r.xGdnOut, "out tiled");
            same(Kind::Residual, lora.outGrouped, base.outGrouped, r.xGdnOut, "out grouped");
            same(Kind::Head, lora.head, base.head, r.x, "head fp32");
            same(Kind::SwiGlu, lora.down, base.down, r.x, "ffn");
          }
      } catch (const std::exception &e) {
        fail(name + ": " + e.what());
      }
    }
  for (const auto &[what, c] : counts) {
    if (c.refused)
      note(what + ": " + std::to_string(c.refused) + " of " + std::to_string(c.compared + c.refused) +
           " runs refused by the projection without updates");
    if (!c.values) fail("B = 0 compares no values of " + what);
    note(what + ": " + std::to_string(c.values) + " values bit for bit in " + std::to_string(c.compared) + " runs");
  }
  // GDN beta and alpha share a slot. A zero beta update cannot overflow in
  // packing (A = 0) or poison alpha through a non-finite intermediate (B = 0).
  for (bool zeroA : {false, true}) {
    auto layer = makeLayer(backend, Q4K, false);
    Adapter a = randomAdapter(*layer, 16, 32, false, Dtype::F32, 0.7);
    std::fill(a.beta.a.begin(), a.beta.a.end(), zeroA ? 0.f : 1e38f);
    std::fill(a.beta.b.begin(), a.beta.b.end(), zeroA ? 1e38f : 0.f);
    if (zeroA) a.betaAlpha = 1e38;
    const std::string name = zeroA ? "zero-beta-A" : "zero-beta-B";
    const Updated base = withoutUpdates(*layer);
    const Updated lora = attach(backend, *layer, a, root.path() / name, name);
    std::map<std::string, Tally> tallies;
    std::vector<std::string> paths;
    checkRows(backend, decode, *layer, lora, base, a, 4, 0, name, tallies, paths);
    checkRows(backend, prefill, *layer, lora, base, a, 37, 0, name, tallies, paths);
  }
  section("B = 0: identical dispatches and outputs for every projection and the FFN");
}

// PEFT's layers_to_transform with layers_pattern ("layers", the part of a module's name before its layer's number):
// an adapter of the layer's decoder layers 0 and 2, whose file holds their modules alone, as PEFT saves one. The
// check of its configuration every start runs (model::loraAdapterLayout) gives the layout of the same adapter without
// them; it applies whole, layers 0 and 2 against PEFT's formula, layer 1 and the head without an update.
void layers(MetalBackend &backend) {
  const Linear decode(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  const Linear prefill(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  const test::TemporaryDirectory root("splash-lora-layers");
  const std::pair<uint32_t, bool> cases[] = {{Q4K, false}, {MXFP4, false}, {FMT_COUNT, false}, {Q4K, true}};
  for (const auto &[f, mixed] : cases) {
    const std::string name = formatName(f) + (mixed ? " mixed" : "");
    try {
      auto layer = makeLayer(backend, f, false);
      Adapter a = randomAdapter(*layer, 16, 32, false, Dtype::BF16, 0.7);
      // An inactive first segment must not displace v's slot, nor an inactive gate suppress up or down.
      if (mixed) {
        a.q = zeroModule(a.q);
        std::fill(a.gate.a.begin(), a.gate.a.end(), 0.f);
      }
      // Layer 1's modules and the head, which PEFT trains none of: B = 0 in its model.
      for (Module *m : {&a.qkv, &a.z, &a.beta, &a.gdnAlpha, &a.outTiled, &a.head}) *m = zeroModule(*m);
      const fs::path dir = root.path() / name;
      writeAdapter(dir, {a.q, a.v, a.o, a.gate, a.up, a.down, a.outGrouped}, a.dtype,
                   adapterConfig(a.rank, a.alpha, a.rslora, "", a.rankPattern(), a.alphaPattern(), "[0, 2]",
                                 "\"layers\""));
      const model::LoraAdapterLayout layout = model::loraAdapterLayout(dir);
      if (!(layout == a.layout())) fail(name + ": layers_to_transform and layers_pattern gave the adapter another layout");
      const Updated base = withoutUpdates(*layer);
      const uint64_t planned = model::loraAdapterBytes(dir, layout, layerShapes());
      const std::vector<model::LoraLayerTargets> t = targets(*layer);
      const uint64_t before = backend.memoryStats().allocatedBytes;
      model::attachLoraAdapter(backend, t, dir, layout, layer->weights, false, kGdnHeads);
      const uint64_t allocated = backend.memoryStats().allocatedBytes - before;
      if (allocated < planned || allocated > planned + 16384 || layer->weights.actualAllocatedBytes != allocated)
        fail(name + ": the adapter allocates " + std::to_string(allocated) + " bytes where loraAdapterBytes plans " +
             std::to_string(planned));
      for (const Projection *p : {&layer->attention, &layer->output, &layer->upP, &layer->downP, &layer->gdnOutGrouped})
        if (!p->lora) fail(name + ": a projection of layer 0 or 2 holds no update");
      const auto &segments = layer->attention.lora.segments;
      if (bool(layer->gateP.lora) == mixed || segments.size() != 3 || bool(segments[0].b) == mixed ||
          segments[1].b || !segments[2].b)
        fail(name + ": expected active modules only on gate and q when nonzero, and always on v");
      for (const Projection *p : {&layer->gdnIn, &layer->gdnOutTiled, &layer->weights.logitsProjection})
        if (p->lora) fail(name + ": a projection of layer 1 or the head holds an update");
      const Updated lora = copies(*layer);
      std::map<std::string, Tally> tally;
      std::vector<std::string> paths;
      for (const uint32_t rows : {1u, 4u, 16u, 37u})
        checkRows(backend, decode, *layer, lora, base, a, rows, 0, name + " decode", tally, paths);
      checkRows(backend, prefill, *layer, lora, base, a, 100, 0, name + " prefill", tally, paths);
      Tally all;
      for (const auto &[kind, t] : tally) all.add(t);
      note(name + ": " + std::to_string(all.values) + " values, " + std::to_string(all.outside) +
           " outside; update rms error " + fixed(100 * all.deltaRelative(), 3) + "%");
    } catch (const std::exception &e) {
      fail(name + ": " + e.what());
    }
  }
  section("layers_to_transform with layers_pattern: an adapter of layers 0 and 2, whole, against PEFT's formula");
}

// Fails unless loraAdapterBytes refuses the adapter in `dir` over a target of `shapes`, naming `name`.
void rejects(const fs::path &dir, const model::LoraAdapterLayout &layout, const model::LoraTargetShapes &shapes,
             const std::string &name, const std::string &what) {
  try {
    static_cast<void>(model::loraAdapterBytes(dir, layout, shapes));
  } catch (const std::exception &e) {
    if (std::string(e.what()).find(name) == std::string::npos)
      fail(what + ": refused without naming " + name + ": " + e.what());
    return;
  }
  fail(what + ": accepted");
}

// Check the dense projections against PEFT and preserve the original
// shared segments, including a layer the adapter leaves untouched.
void shared(MetalBackend &backend) {
  const Linear decode(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  const test::TemporaryDirectory root("splash-lora-shared");
  for (const uint32_t f : {uint32_t(Q4K), uint32_t(Q80), uint32_t(MXFP4)}) {
    const std::string name = formatName(f);
    try {
      constexpr uint32_t kShared = 512;
      Tensor g = tensor(backend, f, kShared, kHidden), u = tensor(backend, f, kShared, kHidden),
             d = tensor(backend, f, kHidden, kShared);
      ops::BlockMoeWeights moe;
      moe.gate.shared = g.segment;
      moe.up.shared = u.segment;
      moe.down.shared = d.segment;
      ops::BlockMoeWeights left = moe;
      // Layer 1's shared expert takes the adapter, layer 0's it leaves.
      std::vector<model::LoraLayerTargets> t(2);
      t[0].moe = &left;
      t[1].moe = &moe;
      model::QwenTargetWeightsBase weights;
      weights.logitsProjection = projection({&g});
      weights.manifestFingerprintSha256 = "target";
      const double scale = 2.0;
      const double x = 1 / std::sqrt(3.0);
      const std::vector<Module> modules = {
          randomModule("model.layers.1.mlp.shared_expert.gate_proj", kHidden, kShared, 16, scale,
                       0.7 * outputRms(g, x), Dtype::BF16),
          randomModule("model.layers.1.mlp.shared_expert.up_proj", kHidden, kShared, 16, scale, 0.7 * outputRms(u, x),
                       Dtype::BF16),
          randomModule("model.layers.1.mlp.shared_expert.down_proj", kShared, kHidden, 16, scale,
                       0.7 * outputRms(d, x), Dtype::BF16)};
      const fs::path dir = root.path() / name;
      writeAdapter(dir, modules, Dtype::BF16, adapterConfig(16, 32, false));
      const model::LoraAdapterLayout layout{16, float(scale)};
      rejects(dir, layout, model::loraTargetShapes(t, weights.logitsProjection, false, {}), "shared_expert",
              "a shared expert of a target that takes no update of it");
      const model::LoraTargetShapes shapes = model::loraTargetShapes(t, weights.logitsProjection, true, {});
      if (!(shapes.layers.at(1).sharedGate == model::LoraSegment{kShared, kHidden} &&
            shapes.layers[1].sharedDown == model::LoraSegment{kHidden, kShared}))
        fail(name + ": the shared expert's projections give other shapes than its segments'");
      const uint64_t planned = model::loraAdapterBytes(dir, layout, shapes);
      const uint64_t before = backend.memoryStats().allocatedBytes;
      model::attachLoraAdapter(backend, t, dir, layout, weights, true, {});
      const uint64_t allocated = backend.memoryStats().allocatedBytes - before;
      if (allocated < planned || allocated > planned + 16384 || weights.actualAllocatedBytes != allocated)
        fail(name + ": the shared adapter allocates " + std::to_string(allocated) + " bytes, " +
             std::to_string(planned) + " planned");
      if (!moe.sharedLora || !moe.sharedGateProjection.lora || !moe.sharedUpProjection.lora ||
          !moe.sharedDownProjection.lora)
        fail(name + ": the shared expert's projections hold no updates");
      const auto kept = [](const QuantizedSegment &s, const Tensor &w) {
        return s.plane0.contents() == w.segment.plane0.contents() &&
               s.plane1.contents() == w.segment.plane1.contents() && s.meta.contents() == w.segment.meta.contents();
      };
      if (!kept(moe.gate.shared, g) || !kept(moe.up.shared, u) || !kept(moe.down.shared, d) ||
          !kept(moe.sharedGateProjection.blocks().segments.front(), g) ||
          !kept(moe.sharedDownProjection.blocks().segments.front(), d))
        fail(name + ": the updated shared expert's segments or its projections' are not the checkpoint's");
      if (left.sharedLora || left.sharedGateProjection.lora || left.sharedUpProjection.lora ||
          left.sharedDownProjection.lora || !kept(left.gate.shared, g) || !kept(left.up.shared, u) ||
          !kept(left.down.shared, d))
        fail(name + ": the shared expert of a layer the adapter leaves lost its segments or took an update");
      // A shared expert switches execution paths only for an active update. Both zero factors must
      // leave the original path intact, yet the cache must still distinguish the two checkpoints.
      const auto inactive = [&](bool zeroA) {
        auto zeros = modules;
        for (Module &m : zeros) {
          auto &factor = zeroA ? m.a : m.b;
          std::fill(factor.begin(), factor.end(), 0.f);
        }
        const fs::path path = root.path() / (name + (zeroA ? "-zero-A" : "-zero-B"));
        writeAdapter(path, zeros, Dtype::BF16, adapterConfig(16, 32, false));
        if (model::loraAdapterBytes(path, layout, shapes) != planned || !planned)
          fail(name + ": zero factors changed the preflight buffer size");
        ops::BlockMoeWeights untouched = left;
        auto targets = t;
        targets[1].moe = &untouched;
        model::QwenTargetWeightsBase w;
        w.logitsProjection = weights.logitsProjection;
        w.manifestFingerprintSha256 = "target";
        const uint64_t start = backend.memoryStats().allocatedBytes;
        model::attachLoraAdapter(backend, targets, path, layout, w, true, {});
        if (w.actualAllocatedBytes || backend.memoryStats().allocatedBytes != start)
          fail(name + ": a zero shared adapter retained its buffer");
        if (untouched.sharedLora || untouched.sharedGateProjection.lora || untouched.sharedUpProjection.lora ||
            untouched.sharedDownProjection.lora || !kept(untouched.gate.shared, g) || !kept(untouched.up.shared, u) ||
            !kept(untouched.down.shared, d))
          fail(name + ": a zero shared adapter changed the expert's path or weights");
        if (w.manifestFingerprintSha256 == "target" || w.manifestFingerprintSha256 == weights.manifestFingerprintSha256)
          fail(name + ": zero shared adapter shares a fingerprint with base or active weights");
        return w.manifestFingerprintSha256;
      };
      if (inactive(true) == inactive(false)) fail(name + ": zero A and zero B share a fingerprint");
      // The projections against PEFT's formula, decode rows.
      for (const uint32_t rows : {1u, 4u, 16u, 37u}) {
        const std::vector<float> x = randomRows(rows, kHidden), h = randomRows(rows, kShared), res = randomRows(rows, kHidden, 2.f);
        const auto check = [&](const Projection &p, const Tensor &w, const Module &m, Kind kind,
                               const std::vector<float> &in, uint32_t inWidth) {
          Projection without = p;
          without.lora = {};
          std::vector<double> ref = matmul({&w}, in, rows), delta(ref.size()), magnitude(ref.size());
          if (kind == Kind::Residual)
            for (size_t i = 0; i < ref.size(); ++i) ref[i] += res[i];
          update(m, scale, in, rows, inWidth, {}, 0, w.N, delta, magnitude);
          const Run b = run(backend, decode, kind, without, in, res, rows);
          const Run u = run(backend, decode, kind, p, in, res, rows);
          const Tally tally = compare(u, b, ref, delta, magnitude, false, name + " shared " + m.name);
          if (tally.outside || !tally.deltaWithin() || !u.intact)
            fail(tally.first.empty() ? name + " shared " + m.name + ": update rms error " +
                                           fixed(100 * tally.deltaRelative(), 3) + "%"
                                     : tally.first);
        };
        check(moe.sharedGateProjection, g, modules[0], Kind::Plain, x, kHidden);
        check(moe.sharedUpProjection, u, modules[1], Kind::Plain, x, kHidden);
        check(moe.sharedDownProjection, d, modules[2], Kind::Residual, h, kShared);
      }
    } catch (const std::exception &e) {
      fail(name + ": " + e.what());
    }
  }
  section("a Qwen4 shared expert: its segments' projections updated, the segments the MoE passes read kept; a layer "
          "the adapter leaves keeps its own");
}

// ---------------------------------------------------------------- Muse Glimmer
// A small Muse Glimmer (gguf_fixtures::museGlimmerLayout: its family's attention, 32 query heads of 128 over 2 KV
// heads, of the layer's hidden size, FFN and vocabulary) loaded from a GGUF of random bounded values through its plan
// and its loader, and the fp32 values of its projections' rows in the checkpoint's order, which an adapter's B
// follows: the GGUF's, the rows of q and k moved from each head's adjacent RoPE pairs, as its converter stores them
// (row 2j of a head the checkpoint's j, row 2j + 1 its 64 + j), back to the checkpoint's half-split ones.
struct MuseLayer {
  Tensor q, gate, k, v, o, ffnGate, ffnUp, ffnDown;
};
struct Muse {
  model::MuseGlimmerLayout layout;
  model::LoadedModel loaded;
  std::vector<MuseLayer> layers;
  Tensor head;
  [[nodiscard]] model::MuseGlimmerWeights &weights() { return std::get<model::MuseGlimmerWeights>(loaded.target); }
};
Tensor sourceTensor(const std::vector<gguf_fixtures::Tensor> &tensors, const std::string &name,
                    uint32_t pairedHead = 0) {
  const auto found = std::find_if(tensors.begin(), tensors.end(), [&](const auto &t) { return t.name == name; });
  if (found == tensors.end()) throw std::runtime_error("the fixture holds no " + name);
  Tensor t{uint32_t(found->dims[1]), uint32_t(found->dims[0]), {}, {}};
  static_cast<void>(repack(Fmt(gguf_format_of(found->type)), found->data, t.N, t.K, &t.W));
  if (!pairedHead) return t;
  std::vector<float> split(t.W.size());
  for (uint32_t row = 0; row < t.N; ++row) {
    const uint32_t pair = row % pairedHead / 2, to = row - row % pairedHead + (row % 2 ? pairedHead / 2 : 0) + pair;
    std::copy_n(t.W.begin() + uint64_t{row} * t.K, t.K, split.begin() + uint64_t{to} * t.K);
  }
  t.W = std::move(split);
  return t;
}
// `twoTypes` gives the gates another type than the queries', which makes them two segments of the image
// (MuseGlimmerGguf.cpp).
std::unique_ptr<Muse> makeMuse(MetalBackend &backend, const fs::path &root, bool twoTypes) {
  auto m = std::make_unique<Muse>();
  m->layout = gguf_fixtures::museGlimmerLayout(kHidden, kVocabulary, kFfn);
  gguf_fixtures::TensorTypes types = gguf_fixtures::museGlimmerTypes();
  if (twoTypes) types["attn_gate.weight"] = gguf_fixtures::kQ8_0;
  const std::vector<gguf_fixtures::Tensor> tensors =
      gguf_fixtures::museGlimmerRandomTensors(m->layout, types, twoTypes ? 7200 : 7100);
  fs::create_directories(root / "target");
  gguf_fixtures::writeMuseGlimmerGguf(root / "target" / "model.gguf", tensors, m->layout);
  constexpr std::array<uint32_t, 2> draftReads{1, 3};
  const model::DFlashDraftLayout draft =
      model::draftLayout(m->layout.hiddenSize, m->layout.vocabularySize, 1, 256, m->layout.rotaryTheta, draftReads, {},
                         m->layout.rmsEpsilon);
  test::writeSyntheticShard(root / "draft" / "model.safetensors", test::draftTensors(draft));
  model::ModelDescriptor descriptor = model::makeModelDescriptor(
      "muse-glimmer-lora", m->layout, draft, ops::visionLayout(m->layout.visionTower, m->layout.hiddenSize),
      model::TargetSource::Gguf, model::VisionSource::None);
  descriptor.sourceIdentity = "synthetic";
  m->loaded = model::loadModel(backend, root, descriptor);
  const uint32_t head = m->layout.attentionHeadDimension;
  for (uint32_t layer = 0; layer < m->layout.layers; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const auto source = [&](const char *name, uint32_t paired = 0) { return sourceTensor(tensors, p + name, paired); };
    m->layers.push_back({source("attn_q.weight", head), source("attn_gate.weight"), source("attn_k.weight", head),
                         source("attn_v.weight"), source("attn_output.weight"), source("ffn_gate.weight"),
                         source("ffn_up.weight"), source("ffn_down.weight")});
  }
  m->head = sourceTensor(tensors, "output.weight");
  return m;
}
// A module of a layer as the model's checkpoint names it, which PEFT saves under its own prefix (pefted).
std::string museModule(uint32_t layer, const std::string &module) {
  return "model.language_model.layers." + std::to_string(layer) + "." + module;
}
// An adapter of Muse Glimmer: its modules, each of the adapter's rank and scale or of its own (Module::scale), which
// rank_pattern gives the gates, by their whole name (a key of gate_proj alone names the FFN's too), and up_proj.
struct MuseAdapter {
  uint32_t rank = 0, gateRank = 0, upRank = 0;
  double alpha = 0;
  Dtype dtype = Dtype::F32;
  std::vector<Module> modules;
  [[nodiscard]] const Module *module(const std::string &name) const {
    const auto found = std::find_if(modules.begin(), modules.end(), [&](const Module &m) { return m.name == name; });
    return found == modules.end() ? nullptr : &*found;
  }
  [[nodiscard]] double scaleOf(const Module &m) const { return m.scale ? m.scale : alpha / rank; }
  [[nodiscard]] std::string rankPattern() const {
    return "{\"self_attn.gate_proj\": " + std::to_string(gateRank) + ", \"mlp.up_proj\": " + std::to_string(upRank) +
           "}";
  }
};
// Updates `fraction` of each projection's own outputs in rms, of the modules of `layers` whose names end one of
// `only` (all of them, and lm_head, for none).
MuseAdapter randomMuseAdapter(const Muse &m, std::initializer_list<uint32_t> layers, uint32_t rank, double alpha,
                              Dtype d, double fraction, std::initializer_list<const char *> only = {}) {
  MuseAdapter a;
  a.rank = rank;
  a.alpha = alpha;
  a.dtype = d;
  a.gateRank = rank + 8;
  a.upRank = rank + 32;
  const uint32_t hidden = m.layout.hiddenSize;
  const double x = 1 / std::sqrt(3.0);
  const auto add = [&](const std::string &name, const Tensor &t, uint32_t moduleRank) {
    if (only.size() && std::none_of(only.begin(), only.end(), [&](const char *end) { return name.ends_with(end); }))
      return;
    const double scale = alpha / moduleRank;
    a.modules.push_back(randomModule(name, t.K, t.N, moduleRank, scale, fraction * outputRms(t, x), d));
    if (moduleRank != rank) a.modules.back().scale = scale;
  };
  for (const uint32_t layer : layers) {
    const MuseLayer &l = m.layers[layer];
    add(museModule(layer, "self_attn.q_proj"), l.q, rank);
    add(museModule(layer, "self_attn.gate_proj"), l.gate, a.gateRank);
    add(museModule(layer, "self_attn.k_proj"), l.k, rank);
    add(museModule(layer, "self_attn.v_proj"), l.v, rank);
    add(museModule(layer, "self_attn.o_proj"), l.o, rank);
    add(museModule(layer, "mlp.gate_proj"), l.ffnGate, rank);
    add(museModule(layer, "mlp.up_proj"), l.ffnUp, a.upRank);
    add(museModule(layer, "mlp.down_proj"), l.ffnDown, rank);
  }
  if (!only.size())
    a.modules.push_back(randomModule("lm_head", hidden, m.layout.vocabularySize, rank, alpha / rank,
                                     fraction * outputRms(m.head, x), d, x));
  return a;
}
// A layer's projections and the head, as the target holds them or without their updates.
struct MuseProjections {
  Projection attention, output, gate, up, down, head;
};
MuseProjections museProjections(Muse &m, uint32_t layer, bool updates) {
  const model::MuseGlimmerLayerWeights &l = m.weights().layers[layer];
  MuseProjections p{l.mixer.inputProjection, l.mixer.outputProjection, l.gateProjection, l.upProjection,
                    l.downProjection, m.weights().logitsProjection};
  if (!updates)
    for (Projection *each : {&p.attention, &p.output, &p.gate, &p.up, &p.down, &p.head}) each->lora = {};
  return p;
}

// Every projection of `layer` as its target runs it (MuseGlimmerTarget::addPrefillLayer, QwenTarget::
// addPrefillPostNormedFfn), at `rows` rows (a chunk tail of `chunkRows`), with and without the adapter:
// the fused input and, unless `inputOnly`, the output and the down projection plain, the head into fp32 and the
// gate/up pair alone. Each run without the update must also lie within a tenth of its outputs' rms of the fp64
// reference, whose rows are the checkpoint's: an image of other rows, the stored pairs left adjacent or a head's
// gates among its queries, lies their whole size from it.
void checkMuseRows(MetalBackend &backend, const Linear &linear, const Muse &m, const MuseAdapter &a, uint32_t layer,
                   const MuseProjections &lora, const MuseProjections &base, uint32_t rows, uint32_t chunkRows,
                   const std::string &label, std::map<std::string, Tally> &total, std::vector<std::string> &paths,
                   bool inputOnly = false) {
  const MuseLayer &ref = m.layers[layer];
  const std::string at = label + " layer " + std::to_string(layer) + " rows " + std::to_string(rows) +
                         (chunkRows ? " of " + std::to_string(chunkRows) : "");
  const std::vector<uint32_t> none;
  const std::vector<float> noResidual;
  const auto path = [&](const char *what, const Run &u) {
    std::string text = what + std::string(":");
    for (const std::string &p : u.pipelines) text += " " + p;
    if (std::find(paths.begin(), paths.end(), text) == paths.end()) paths.push_back(text);
  };
  // W x of the tensors side by side and each module's update at its tensor's columns.
  const auto both = [&](Kind kind, const Projection &withUpdate, const Projection &without,
                        const std::vector<std::pair<const Tensor *, std::string>> &tensors, const std::vector<float> &x,
                        const char *what) {
    std::vector<const Tensor *> parts;
    uint32_t columns = 0;
    for (const auto &[tensor, module] : tensors) {
      parts.push_back(tensor);
      columns += tensor->N;
    }
    const std::vector<double> refBase = matmul(parts, x, rows);
    std::vector<double> delta(refBase.size(), 0.0), magnitude(refBase.size(), 0.0);
    uint32_t column = 0;
    for (const auto &[tensor, module] : tensors) {
      if (const Module *found = a.module(module))
        update(*found, a.scaleOf(*found), x, rows, tensor->K, none, column, columns, delta, magnitude);
      column += tensor->N;
    }
    const Run b = run(backend, linear, kind, without, x, noResidual, rows, chunkRows);
    const Run u = run(backend, linear, kind, withUpdate, x, noResidual, rows, chunkRows);
    if (!b.intact || !u.intact) fail(at + " " + what + ": a write past a buffer");
    if (u.allocated || b.allocated)
      fail(at + " " + what + ": a run allocated " + std::to_string(u.allocated) + " bytes");
    if (takesLoraPipelines(b)) fail(at + " " + what + ": the projection without an update ran a LoRA kernel");
    if (takesLoraPipelines(u) != bool(withUpdate.lora))
      fail(at + " " + what + ": the projection's LoRA kernels do not match its update");
    const Tally t = compare(u, b, refBase, delta, magnitude, kind == Kind::Head, at + " " + what);
    if (t.outside) fail(t.first + " (" + std::to_string(t.outside) + " of " + std::to_string(t.values) + " outside)");
    if (!t.deltaWithin())
      fail(at + " " + what + ": the update's rms error is " + fixed(100 * t.deltaRelative(), 3) +
           "% of its rms, past its rounding");
    if (!(t.baseError <= 1e-2 * t.reference))
      fail(at + " " + what + ": the run without the update lies " +
           fixed(100 * std::sqrt(t.baseError / t.reference), 3) + "% from the checkpoint's rows in fp64");
    total[what].add(t);
    path(what, u);
  };
  const uint32_t hidden = m.layout.hiddenSize;
  const std::vector<float> x = randomRows(rows, hidden);
  both(Kind::Plain, lora.attention, base.attention,
       {{&ref.q, museModule(layer, "self_attn.q_proj")},
        {&ref.gate, museModule(layer, "self_attn.gate_proj")},
        {&ref.k, museModule(layer, "self_attn.k_proj")},
        {&ref.v, museModule(layer, "self_attn.v_proj")}},
       x, "q|gate|k|v");
  if (inputOnly) return;
  both(Kind::Plain, lora.output, base.output, {{&ref.o, museModule(layer, "self_attn.o_proj")}},
       randomRows(rows, ref.o.K), "o");
  both(Kind::Plain, lora.down, base.down, {{&ref.ffnDown, museModule(layer, "mlp.down_proj")}},
       randomRows(rows, ref.ffnDown.K), "down");
  both(Kind::Head, lora.head, base.head, {{&m.head, "lm_head"}}, x, "head");
  // The pair: h = silu(gate x) * up x. Its error with the updates at most that of its run without them and 2^-8,
  // its updates' within 4%.
  const uint32_t ffn = ref.ffnGate.N;
  const std::vector<double> g = matmul({&ref.ffnGate}, x, rows), up = matmul({&ref.ffnUp}, x, rows);
  std::vector<double> dg(g.size(), 0.0), du(g.size(), 0.0), unused(g.size(), 0.0);
  if (const Module *found = a.module(museModule(layer, "mlp.gate_proj")))
    update(*found, a.scaleOf(*found), x, rows, hidden, none, 0, ffn, dg, unused);
  if (const Module *found = a.module(museModule(layer, "mlp.up_proj")))
    update(*found, a.scaleOf(*found), x, rows, hidden, none, 0, ffn, du, unused);
  std::vector<double> hBase(g.size()), hLora(g.size());
  for (size_t i = 0; i < g.size(); ++i) {
    hBase[i] = silu(g[i]) * up[i];
    hLora[i] = silu(g[i] + dg[i]) * (up[i] + du[i]);
  }
  const Run b = run(backend, linear, Kind::GateUp, base.up, x, noResidual, rows, chunkRows, &base.gate);
  const Run u = run(backend, linear, Kind::GateUp, lora.up, x, noResidual, rows, chunkRows, &lora.gate);
  if (!b.intact || !u.intact) fail(at + " gate/up: a write past a buffer");
  if (takesLoraPipelines(b)) fail(at + " gate/up: the pair without updates ran a LoRA kernel");
  const std::vector<float> zeros(u.y.size(), 0.f);
  const double eBase = ffnError(b.y, hBase, zeros), eLora = ffnError(u.y, hLora, zeros);
  Tally pair;
  pair.values = u.y.size();
  for (size_t i = 0; i < u.y.size(); ++i) {
    const double want = hLora[i] - hBase[i], got = double(u.y[i]) - b.y[i];
    pair.deltaError += (got - want) * (got - want);
    pair.deltaRms += want * want;
    pair.noise += (ulpBf16(u.y[i]) * ulpBf16(u.y[i]) + ulpBf16(b.y[i]) * ulpBf16(b.y[i])) / 3;
    pair.loraError += (u.y[i] - hLora[i]) * (u.y[i] - hLora[i]);
    pair.baseError += (b.y[i] - hBase[i]) * (b.y[i] - hBase[i]);
    pair.reference += hLora[i] * hLora[i];
  }
  if (!(eLora <= 1.5 * eBase + std::ldexp(1.0, -8)))
    fail(at + " gate/up: rms error " + fixed(100 * eLora, 3) + "% with the updates, " + fixed(100 * eBase, 3) +
         "% without");
  if (!(pair.deltaError <= 16e-4 * pair.deltaRms + pair.noise))
    fail(at + " gate/up: the updates' rms error is " + fixed(100 * pair.deltaRelative(), 3) + "% of their rms");
  if (!(eBase <= 0.1)) fail(at + " gate/up: the run without the updates lies " + fixed(100 * eBase, 3) + "% from fp64");
  total["gate/up"].add(pair);
  path("gate/up", u);
}

// The adapter in `dir` attached to the target as a start attaches one (model::attachLoraAdapter over its weights),
// after the sizing a start runs before its weights load (loraAdapterBytes over its layout's shapes); the bytes the
// sizing planned, which the attach must take.
uint64_t attachMuse(MetalBackend &backend, Muse &m, const MuseAdapter &a, const fs::path &dir,
                    const std::string &label) {
  writeAdapter(dir, a.modules, a.dtype, adapterConfig(a.rank, a.alpha, false, "", a.rankPattern()));
  const model::LoraAdapterLayout layout = model::loraAdapterLayout(dir);
  const uint64_t planned = model::loraAdapterBytes(dir, layout, model::loraTargetShapes(m.layout));
  model::MuseGlimmerWeights &weights = m.weights();
  const uint64_t counted = weights.actualAllocatedBytes, before = backend.memoryStats().allocatedBytes;
  model::attachLoraAdapter(backend, weights, dir, layout);
  const uint64_t allocated = backend.memoryStats().allocatedBytes - before;
  // MTLResource.allocatedSize rounds a buffer up to the device's pages.
  if (!planned || allocated < planned || allocated > planned + 16384 ||
      weights.actualAllocatedBytes - counted != allocated)
    fail(label + ": the adapter allocates " + std::to_string(allocated) + " bytes (weights count " +
         std::to_string(weights.actualAllocatedBytes - counted) + ") where loraAdapterBytes plans " +
         std::to_string(planned));
  return planned;
}

void muse(MetalBackend &backend) {
  const Linear decode(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  const Linear prefill(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  const test::TemporaryDirectory root("splash-lora-muse");
  // A sliding layer and the full one, each with every module, and lm_head.
  constexpr uint32_t kLayers[] = {0, 3};
  uint64_t plannedBytes = 0;
  for (const bool twoTypes : {false, true}) {
    const std::string name = twoTypes ? "q and gate of two types" : "q and gate of one type";
    try {
      const fs::path at = root.path() / (twoTypes ? "two" : "one");
      auto m = makeMuse(backend, at, twoTypes);
      const uint32_t width = m->layout.attentionWidth, kv = m->layers[0].k.N;
      const size_t segments = twoTypes ? 4 : 3;
      for (const model::MuseGlimmerLayerWeights &layer : m->weights().layers)
        if (layer.mixer.inputProjection.blocks().segments.size() != segments)
          fail(name + ": the fused input holds " +
               std::to_string(layer.mixer.inputProjection.blocks().segments.size()) + " segments");
      const MuseProjections base[] = {museProjections(*m, kLayers[0], false), museProjections(*m, kLayers[1], false)};
      const MuseAdapter a =
          randomMuseAdapter(*m, {kLayers[0], kLayers[1]}, 8, 16, twoTypes ? Dtype::BF16 : Dtype::F32, 0.7);
      const uint64_t planned = attachMuse(backend, *m, a, at / "lora", name);
      // The plan is of the image's rows, not of its segments: the same bytes for one segment of q and gate or two.
      if (plannedBytes && planned != plannedBytes)
        fail(name + ": the adapter plans " + std::to_string(planned) + " bytes, " + std::to_string(plannedBytes) +
             " where q and gate are one segment");
      plannedBytes = planned;
      // q and the gates share a slot of their ranks together, each segment of theirs its own rows of the slot's B on;
      // k and v a slot each. Every other projection holds its one update.
      const uint32_t rank = (a.rank + a.gateRank + GGUF_STAGED_STEP - 1) / GGUF_STAGED_STEP * GGUF_STAGED_STEP;
      for (const uint32_t layer : kLayers) {
        const model::MuseGlimmerLayerWeights &l = m->weights().layers[layer];
        const ProjectionLora &update = l.mixer.inputProjection.lora;
        const auto &s = update.segments;
        bool placed = update.rank == rank && update.slots == 3 && s.size() == segments;
        for (size_t i = 0; placed && i < segments; ++i) {
          const uint32_t slot = i + 2 >= segments ? uint32_t(i + 3 - segments) : 0;
          const uint64_t rowsLeft = slot ? kv : 2 * width - l.mixer.inputProjection.blocks().segments[i].columnOffset;
          placed = s[i].b && s[i].slot == slot && s[i].b.sizeBytes() == rowsLeft * rank * sizeof(uint16_t);
        }
        if (!placed)
          fail(name + ": layer " + std::to_string(layer) + "'s fused input does not hold the slots of q|gate, k and v");
        for (const Projection *p : {&l.mixer.outputProjection, &l.gateProjection, &l.upProjection, &l.downProjection})
          if (!p->lora || p->lora.slots != 1)
            fail(name + ": a projection of layer " + std::to_string(layer) + " holds no update");
      }
      for (const uint32_t layer : {1u, 2u})
        for (const Projection *p :
             {&m->weights().layers[layer].mixer.inputProjection, &m->weights().layers[layer].upProjection})
          if (p->lora) fail(name + ": a projection of layer " + std::to_string(layer) + " holds an update");
      if (!m->weights().logitsProjection.lora) fail(name + ": the head holds no update");
      std::map<std::string, Tally> decodeTally, prefillTally;
      std::vector<std::string> paths;
      for (size_t i = 0; i < 2; ++i) {
        const MuseProjections lora = museProjections(*m, kLayers[i], true);
        for (const uint32_t rows : {1u, 3u, 4u, 8u, 16u, 37u})
          checkMuseRows(backend, decode, *m, a, kLayers[i], lora, base[i], rows, 0, name + " decode", decodeTally,
                        paths);
        for (const uint32_t rows : {16u, 100u, 300u})
          checkMuseRows(backend, prefill, *m, a, kLayers[i], lora, base[i], rows, 0, name + " prefill", prefillTally,
                        paths);
        checkMuseRows(backend, prefill, *m, a, kLayers[i], lora, base[i], 37, 512, name + " prefill", prefillTally,
                      paths);
      }
      Tally all;
      std::string kinds;
      for (const auto *tallies : {&decodeTally, &prefillTally})
        for (const auto &[kind, t] : *tallies) {
          all.add(t);
          kinds += std::string(tallies == &decodeTally ? " decode " : " prefill ") + kind + " " +
                   fixed(100 * t.deltaRelative(), 2) + "%";
        }
      std::cout << "  " << name << " r " << a.rank << " (gates " << a.gateRank << ", up " << a.upRank << ") alpha "
                << a.alpha << " " << dtypeName(a.dtype) << ", " << planned << " bytes: " << all.values << " values, "
                << all.outside << " outside; update rms error " << fixed(100 * all.deltaRelative(), 3) << "% ("
                << kinds.substr(1) << "), rms error " << fixed(100 * std::sqrt(all.loraError / all.reference), 3)
                << "% with and " << fixed(100 * std::sqrt(all.baseError / all.reference), 3)
                << "% without the update\n";
      for (const std::string &p : paths) note(name + " " + p);
      // An adapter of one module of the fused input moves that module's rows alone: q's, the gates' and k's.
      for (const char *only : {"self_attn.q_proj", "self_attn.gate_proj", "self_attn.k_proj"}) {
        auto one = makeMuse(backend, at / only, twoTypes);
        const MuseProjections plain = museProjections(*one, 0, false);
        const MuseAdapter single = randomMuseAdapter(*one, {0}, 16, 32, Dtype::F16, 0.7, {only});
        static_cast<void>(attachMuse(backend, *one, single, at / only / "lora", name + " " + only));
        const MuseProjections updated = museProjections(*one, 0, true);
        // The segments its slot's rows begin in hold its update, the slot's B from their rows on, and no other.
        const std::string_view module(only);
        const auto &s = updated.attention.lora.segments;
        for (size_t i = 0; i < s.size(); ++i)
          if (bool(s[i].b) != (module.ends_with("k_proj") ? i + 2 == segments : i + 2 < segments))
            fail(name + ": an adapter of " + only + " alone " + (s[i].b ? "updates" : "leaves") + " segment " +
                 std::to_string(i));
        if (updated.output.lora || updated.gate.lora || updated.head.lora)
          fail(name + ": an adapter of " + only + " alone updates another projection");
        std::map<std::string, Tally> tally;
        std::vector<std::string> unused;
        for (const uint32_t rows : {1u, 16u})
          checkMuseRows(backend, decode, *one, single, 0, updated, plain, rows, 0, name + " " + only + " decode",
                        tally, unused, true);
        checkMuseRows(backend, prefill, *one, single, 0, updated, plain, 100, 0, name + " " + only + " prefill", tally,
                      unused, true);
        note(name + " " + only + " alone: " + std::to_string(tally["q|gate|k|v"].values) + " values, " +
             std::to_string(tally["q|gate|k|v"].outside) + " outside; update rms error " +
             fixed(100 * tally["q|gate|k|v"].deltaRelative(), 3) + "%");
      }
    } catch (const std::exception &e) {
      fail(name + ": " + e.what());
    }
  }
  section("Muse Glimmer: every module of a small one, its gates a module of their own, decode and prefill rows");
}

// Tensors and shapes no module of the target takes, each refused whole before the weights load
// (loraAdapterBytes over the target's shapes) and again at attach, naming what it refuses.
void refusals(MetalBackend &backend) {
  const test::TemporaryDirectory root("splash-lora-refusals");
  const model::LoraAdapterLayout layout{16, 2.0f};
  uint32_t case_ = 0;
  for (const std::string prefix : {"layers.", "model.layers.", "model.language_model.layers."}) {
    const fs::path dir = root.path() / std::to_string(case_++);
    writeAdapter(dir, {randomModule(prefix + "0.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32)},
                 Dtype::F32, adapterConfig(16, 32, false));
    if (!model::loraAdapterBytes(dir, layout, layerShapes())) fail("no weights for " + prefix);
  }
  const auto named = [&](const std::string &module, uint32_t in, uint32_t out, const std::string &name,
                         const std::string &what) {
    const fs::path dir = root.path() / std::to_string(case_++);
    writeAdapter(dir, {randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32),
                       randomModule(module, in, out, 16, 2, 0.5, Dtype::F32)},
                 Dtype::F32, adapterConfig(16, 32, false));
    rejects(dir, layout, layerShapes(), name, what);
  };
  named("model.vision_model.layers.0.self_attn.v_proj", kHidden, kKv, "vision_model", "a vision tower's layer");
  named("mtp.lm_head", kHidden, kVocabulary, "mtp.lm_head", "the MTP vocabulary head");
  named("model.layers.99.lm_head", kHidden, kVocabulary, "lm_head", "a layer's nested vocabulary head");
  named("model.embed_tokens", kHidden, kVocabulary, "embed_tokens", "the token embedding");
  named("model.layers.0.mlp.experts.3.gate_proj", kHidden, kFfn, "experts.3", "a routed expert");
  named("model.layers.0.mlp.gate", kHidden, 64, "mlp.gate", "a MoE router");
  named("model.layers.0.mlp.shared_expert_gate", kHidden, 1, "shared_expert_gate", "a shared expert's scalar gate");
  named("mtp.layers.0.self_attn.q_proj", kHidden, kQuery, "mtp.layers.0", "the MTP head's layer");
  named("model.visual.blocks.0.attn.qkv", kHidden, 3 * kHidden, "visual", "a vision tower's block");
  named("model.language_model.mtp.layers.0.mlp.gate_proj", kHidden, kFfn, "mtp.layers.0", "a VL model's MTP layer");
  named("model.layers.0.self_attn.q_proj.base_layer", kHidden, kQuery, "base_layer", "a module path past the module");
  named("model.language_model.layers.0.self_attn.q_proj.linear", kHidden, kQuery, "q_proj.linear",
        "Inkling .linear suffix on a Qwen target");
  named("model.llm.layers.0.attn.wq_du", kHidden, kQuery, "wq_du", "Inkling release naming on a Qwen target");
  named("model.llm.unembed", kHidden, kVocabulary, "unembed", "Inkling release unembed on a Qwen target");
  named("model.layers.x.self_attn.q_proj", kHidden, kQuery, "layers.x", "a layer that is not a number");
  // A DoRA magnitude, an embedding's lora_embedding_A and an I8 tensor beside a plain module.
  const auto raw = [&](RawTensor tensor, const std::string &name, const std::string &what) {
    const fs::path dir = root.path() / std::to_string(case_++);
    writeAdapter(dir, {randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32)},
                 Dtype::F32, adapterConfig(16, 32, false), {std::move(tensor)});
    rejects(dir, layout, layerShapes(), name, what);
  };
  raw({"base_model.model.model.layers.0.self_attn.q_proj.lora_magnitude_vector", "F32", {kQuery},
       std::vector<uint8_t>(kQuery * 4)},
      "lora_magnitude_vector", "DoRA's magnitude");
  raw({"base_model.model.model.embed_tokens.lora_embedding_A", "F32", {16, kVocabulary},
       std::vector<uint8_t>(16 * kVocabulary * 4)},
      "lora_embedding_A", "an embedding's update");
  raw({"base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight", "I8", {16, kHidden},
       std::vector<uint8_t>(16 * kHidden)},
      "v_proj", "an int8 A");
  raw({"base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight", "F32", {8, kHidden},
       std::vector<uint8_t>(8 * kHidden * 4)},
      "k_proj", "an A of another rank");
  {  // Tensors of no module: the refusal names each, a decoder layer's of one name once with its layers.
    const fs::path dir = root.path() / std::to_string(case_++);
    std::vector<Module> modules = {randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32),
                                   randomModule("model.layers.0.mlp.shared_expert_gate", kHidden, 32, 16, 2, 0.5, Dtype::F32)};
    for (const uint32_t layer : {0u, 1u, 2u, 5u})
      modules.push_back(randomModule("model.layers." + std::to_string(layer) + ".mlp.gate", kHidden, 64, 16, 2, 0.5,
                                     Dtype::F32));
    writeAdapter(dir, modules, Dtype::F32, adapterConfig(16, 32, false));
    for (const std::string name : {"10 tensors that are no A or B of a module Splash applies",
                                   "base_model.model.model.layers.N.mlp.gate.lora_A|B.weight (layers 0-2 5)",
                                   "base_model.model.model.layers.N.mlp.shared_expert_gate.lora_A|B.weight (layers 0)"})
      rejects(dir, layout, layerShapes(), name, "a router's and a shared expert gate's modules");
  }
  {  // An A without its B.
    const fs::path dir = root.path() / std::to_string(case_++);
    Module q = randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32);
    writeAdapter(dir, {}, Dtype::F32, adapterConfig(16, 32, false),
                 {{pefted(q.name) + ".lora_A.weight", "F32", {16, kHidden}, std::vector<uint8_t>(16 * kHidden * 4)}});
    rejects(dir, layout, layerShapes(), "q_proj", "an A without its B");
  }
  // Shapes, before the weights load and at attach: a module of a layer past the target's, of a projection a layer
  // does not have, of other inputs or outputs than its projection's; and a NaN, which only attach reads.
  const auto attached = [&](const Module &m, const std::string &name, const std::string &what, bool values = false,
                            const std::string &rankPattern = "{}", const model::LoraAdapterLayout &with = {}) {
    const fs::path dir = root.path() / std::to_string(case_++);
    auto layer = makeLayer(backend, Q80, false);
    writeAdapter(dir, {m}, Dtype::F32, adapterConfig(16, 32, false, "", rankPattern));
    const model::LoraAdapterLayout &layoutOf = with.rank ? with : layout;
    if (!values) rejects(dir, layoutOf, layerShapes(), name, what + " (before the weights load)");
    try {
      const std::vector<model::LoraLayerTargets> t = targets(*layer);
      model::attachLoraAdapter(backend, t, dir, layoutOf, layer->weights, false, kGdnHeads);
      fail(what + ": accepted");
    } catch (const std::exception &e) {
      if (std::string(e.what()).find(name) == std::string::npos)
        fail(what + ": refused without naming " + name + ": " + e.what());
    }
  };
  attached(randomModule("model.layers.7.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32), "layer 7",
           "a layer past the target's");
  attached(randomModule("model.layers.1.self_attn.k_proj", kHidden, kKv, 16, 2, 0.5, Dtype::F32), "k_proj",
           "an attention module of a GDN layer");
  attached(randomModule("model.layers.0.linear_attn.out_proj", kGdnValues, kHidden, 16, 2, 0.5, Dtype::F32), "out_proj",
           "a GDN module of an attention layer");
  attached(randomModule("model.layers.0.self_attn.q_proj", kQuery, kQuery, 16, 2, 0.5, Dtype::F32), "q_proj",
           "an A of other inputs");
  attached(randomModule("model.layers.0.mlp.down_proj", kFfn, kQuery, 16, 2, 0.5, Dtype::F32), "down_proj",
           "a B of other outputs");
  attached(randomModule("lm_head", kHidden, kVocabulary / 2, 16, 2, 0.5, Dtype::F32), "lm_head", "a head of other rows");
  {
    Module nan = randomModule("model.layers.0.self_attn.v_proj", kHidden, kKv, 16, 2, 0.5, Dtype::F32);
    std::fill(nan.a.begin(), nan.a.end(), 0.f);
    nan.b[5] = std::nanf("");
    attached(nan, "not finite", "a NaN in B", true);
  }
  // The attention's gates as a module of their own, of a target whose queries' module holds them.
  attached(randomModule("model.layers.0.self_attn.gate_proj", kHidden, kQuery / 2, 16, 2, 0.5, Dtype::F32),
           "projection the target does not have: layer 0 self_attn.gate_proj",
           "an attention's gate_proj where q_proj holds the gates");
  // Muse Glimmer's modules, by their whole names and its shapes: its gates are the attention's gate_proj, of a
  // row a query row, and the FFN's gate is another module of another shape.
  {
    const model::MuseGlimmerLayout muse = gguf_fixtures::museGlimmerLayout(kHidden, kVocabulary, kFfn);
    const model::LoraTargetShapes shapes = model::loraTargetShapes(muse);
    const uint32_t width = muse.attentionWidth;
    const auto refused = [&](const std::string &module, uint32_t out, const std::string &name,
                             const std::string &what) {
      const fs::path dir = root.path() / std::to_string(case_++);
      writeAdapter(dir, {randomModule(museModule(0, "self_attn.q_proj"), kHidden, width, 16, 2, 0.5, Dtype::F32),
                         randomModule(module, kHidden, out, 16, 2, 0.5, Dtype::F32)},
                   Dtype::F32, adapterConfig(16, 32, false));
      rejects(dir, layout, shapes, name, "Muse Glimmer: " + what);
    };
    refused(museModule(0, "self_attn.gate_proj"), kFfn,
            "does not match its projection of 4096 x 1024: layer 0 self_attn.gate_proj",
            "the FFN's gate under the attention's name");
    refused(museModule(0, "mlp.gate_proj"), width, "does not match its projection of 768 x 1024: layer 0 mlp.gate_proj",
            "the attention's gates under the FFN's name");
    refused(museModule(1, "self_attn.q_proj"), 2 * width,
            "does not match its projection of 4096 x 1024: layer 1 self_attn.q_proj", "queries that hold their gates");
    refused(museModule(0, "linear_attn.in_proj_qkv"), kGdnQkv,
            "projection the target does not have: layer 0 linear_attn.in_proj_qkv", "a GDN's module");
    refused(museModule(0, "mlp.shared_expert.up_proj"), kFfn,
            "shared expert the model takes no update of: layer 0 mlp.shared_expert.up_proj",
            "a shared expert's module");
    refused(museModule(muse.layers, "self_attn.gate_proj"), width,
            "projection the target does not have: layer 4 self_attn.gate_proj", "its gates of a layer past its last");
    refused("model.language_model.layers.0.gate_proj", width, "layers.N.gate_proj.lora_A|B.weight (layers 0)",
            "a gate_proj of neither path");
  }
  // A GDN's b and a: of an attention layer, and of the rows of both.
  attached(randomModule("model.layers.0.linear_attn.in_proj_b", kHidden, kGdnHeads.valueHeads, 16, 2, 0.5, Dtype::F32),
           "in_proj_b", "a GDN's b of an attention layer");
  attached(randomModule("model.layers.1.linear_attn.in_proj_a", kHidden, 2 * kGdnHeads.valueHeads, 16, 2, 0.5,
                        Dtype::F32),
           "in_proj_a", "a GDN's a of the rows of b and a");
  // rank_pattern: a module whose tensors are not of the rank its key gives, and two keys that match one module with
  // different ranks (PEFT takes the first in the file's order, which the config's dictionary does not keep).
  {
    model::LoraAdapterLayout eight(16, 2.0f);
    eight.rankPattern = {{"v_proj", 8}};
    attached(randomModule("model.layers.0.self_attn.v_proj", kHidden, kKv, 16, 2, 0.5, Dtype::F32), "rank 8",
             "a module not of its rank_pattern's rank", false, R"({"v_proj": 8})", eight);
    model::LoraAdapterLayout both(16, 2.0f);
    both.rankPattern = {{"v_proj", 16}, {"self_attn.v_proj", 8}};
    attached(randomModule("model.layers.0.self_attn.v_proj", kHidden, kKv, 16, 2, 0.5, Dtype::F32), "both match",
             "two rank_pattern keys of a module", false, R"({"v_proj": 16, "self_attn.v_proj": 8})", both);
  }
  // Both spellings map to the same projection, but only A matches the full-name pattern.
  for (const bool differentRank : {true, false}) {
    const fs::path dir = root.path() / std::to_string(case_++);
    model::LoraAdapterLayout mixed = layout;
    const std::string key = "model.layers.0.self_attn.q_proj";
    if (differentRank)
      mixed.rankPattern[key] = 8;
    else
      mixed.alphaPattern[key] = 8;
    const uint32_t rows = differentRank ? 8 : 16;
    const std::string pattern = R"({"model.layers.0.self_attn.q_proj": 8})";
    writeAdapter(dir, {}, Dtype::F32,
                 adapterConfig(16, 32, false, "", differentRank ? pattern : "{}", differentRank ? "{}" : pattern),
                 {{"base_model.model." + key + ".lora_A.weight", "F32", {rows, kHidden},
                   std::vector<uint8_t>(rows * kHidden * 4)},
                  {"layers.0.self_attn.q_proj.lora_B.weight", "F32", {kQuery, 16},
                   std::vector<uint8_t>(kQuery * 16 * 4)}});
    rejects(dir, mixed, layerShapes(), "q_proj",
            differentRank ? "A and B of different ranks" : "A and B of different scales");
  }
  {
    const fs::path dir = root.path() / std::to_string(case_++);
    writeAdapter(dir, {}, Dtype::F32, adapterConfig(16, 32, false),
                 {{"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", "F32", {16, kHidden},
                   std::vector<uint8_t>(16 * kHidden * 4)},
                  {"layers.0.self_attn.q_proj.lora_B.weight", "F32", {kQuery, 16},
                   std::vector<uint8_t>(kQuery * 16 * 4)}});
    rejects(dir, layout, layerShapes(), "q_proj", "same rank and scale but different A and B paths");
  }
  section("refusals by name and shape");
}

// Inkling-2-Mini attention and head LoRA: 4-segment packed inputProjection
// (q | gate | relative | 24-column BF16 float sinks, padded to 64-column tiles),
// separate key and value projections (sideBySide returns nullopt when updated),
// outputProjection and fp32 head. Checks both HF/transformers (.linear) and
// release/vLLM (model.llm.layers.N.attn.w* / model.llm.unembed) spellings
// against fp64, zero-adapter bit-exactness, and Inkling 2 refusals.
void inkling2(MetalBackend &backend) {
  constexpr uint32_t kInkQ = 512, kInkRel = 128, kInkSinks = 24, kInkKv = 256;
  constexpr uint32_t kInkLive = 2 * kInkQ + kInkRel + kInkSinks;
  constexpr uint32_t kInkPacked = (kInkLive + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
  static_assert(kInkLive == 1176 && kInkPacked == 1216, "padding past 24 float sinks matches Inkling-2-Mini's layout");

  struct InklingLayer {
    Tensor q, gate, rel, sinks, k, v, o, head;
    Projection input, key, value, output;
    model::QwenTargetWeightsBase weights;
  };
  const auto makeInkling = [&](uint32_t f) {
    auto l = std::make_unique<InklingLayer>();
    l->q = tensor(backend, f, kInkQ, kHidden);
    l->gate = tensor(backend, f, kInkQ, kHidden);
    l->rel = tensor(backend, f, kInkRel, kHidden);
    l->sinks = tensor(backend, FMT_COUNT, kInkSinks, kHidden);
    l->k = tensor(backend, f, kInkKv, kHidden);
    l->v = tensor(backend, f, kInkKv, kHidden);
    l->o = tensor(backend, f, kHidden, kInkQ);
    l->head = tensor(backend, f, kVocabulary, kHidden);
    BlockWeights packed;
    uint32_t offset = 0;
    for (const Tensor *part : {&l->q, &l->gate, &l->rel, &l->sinks}) {
      packed.segments.push_back(part->segment);
      packed.segments.back().columnOffset = offset;
      offset += part->N;
    }
    l->input = Projection(kInkPacked, kHidden, std::move(packed));
    l->key = projection({&l->k});
    l->value = projection({&l->v});
    l->output = projection({&l->o});
    l->weights.logitsProjection = projection({&l->head});
    l->weights.logitsProjection.destination = FloatOutput::Float32;
    return l;
  };
  const auto inklingTargets = [](InklingLayer &l) {
    std::vector<model::LoraLayerTargets> t(1);
    t[0].attentionInput = &l.input;
    t[0].attentionKey = &l.key;
    t[0].attentionValue = &l.value;
    t[0].attentionOutput = &l.output;
    return t;
  };
  const auto inklingShapes = [] {
    model::LoraTargetShapes s;
    s.separateAttentionKv = true;
    s.layers.resize(1);
    s.layers[0].query = {kInkQ, kHidden};
    s.layers[0].attentionGate = {kInkQ, kHidden};
    s.layers[0].attentionRelative = {kInkRel, kHidden};
    s.layers[0].key = s.layers[0].value = {kInkKv, kHidden};
    s.layers[0].attentionOutput = {kHidden, kInkQ};
    s.head = {kVocabulary, kHidden};
    return s;
  };

  const test::TemporaryDirectory root("splash-lora-inkling2");
  const Linear decode(backend.capabilities(), Int8Activations::Off, StepKind::Decode);
  const Linear prefill(backend.capabilities(), Int8Activations::Off, StepKind::Prefill);
  uint32_t case_ = 0;

  // Test both HF/transformers (.linear, all 6 attention modules + language_model.lm_head,
  // with rank_pattern) and release/vLLM (model.llm.layers.0.attn.w* + model.llm.unembed,
  // leaving gate/relative unadapted beside adapted q and float sinks).
  for (const uint32_t f : {uint32_t(Q4K), uint32_t(GGUF_FMT_AF4G64), uint32_t(MXFP8)}) {
    for (const bool releaseNames : {false, true}) {
      auto l = makeInkling(f);
      const std::array<const Projection *, 2> kvPair{&l->key, &l->value};
      if (!Projection::sideBySide(kvPair)) fail("unadapted Inkling 2 key/value did not fuse sideBySide");
      const Projection baseInput = l->input, baseKey = l->key, baseValue = l->value, baseOutput = l->output,
                       baseHead = l->weights.logitsProjection;

      const double scale = 2.0;
      const uint32_t rank = 32, kRank = releaseNames ? 32 : 16;
      const double kScale = 64.0 / kRank;
      const std::string p = releaseNames ? "model.llm.layers.0.attn." : "model.language_model.layers.0.self_attn.";
      const std::string suf = releaseNames ? "" : ".linear";
      Module q = randomModule(p + (releaseNames ? "wq_du" : "q_proj") + suf, kHidden, kInkQ, rank, scale, 0.5, Dtype::F32);
      Module k = randomModule(p + (releaseNames ? "wk_dv" : "k_proj") + suf, kHidden, kInkKv, kRank, kScale, 0.5, Dtype::F32);
      Module v = randomModule(p + (releaseNames ? "wv_dv" : "v_proj") + suf, kHidden, kInkKv, rank, scale, 0.5, Dtype::F32);
      Module o = randomModule(p + (releaseNames ? "wo_ud" : "o_proj") + suf, kInkQ, kHidden, rank, scale, 0.5, Dtype::F32);
      Module head = randomModule(releaseNames ? "model.llm.unembed" : "language_model.lm_head", kHidden, kVocabulary,
                                 rank, scale, 0.5, Dtype::F32);
      std::vector<Module> modules{q, k, v, o, head};
      std::optional<Module> gateM, relM;
      if (!releaseNames) {
        gateM = randomModule(p + "gate_proj" + suf, kHidden, kInkQ, rank, scale, 0.5, Dtype::F32);
        relM = randomModule(p + "r_proj" + suf, kHidden, kInkRel, rank, scale, 0.5, Dtype::F32);
        modules.push_back(*gateM);
        modules.push_back(*relM);
      }
      const fs::path dir = root.path() / std::to_string(case_++);
      const std::string rankPat = releaseNames ? "{}" : R"({"k_proj.linear": 16})";
      writeAdapter(dir, modules, Dtype::F32, adapterConfig(rank, 64, false, "", rankPat));
      model::LoraAdapterLayout layout(rank, float(scale));
      layout.alpha = 64.0;
      if (!releaseNames) layout.rankPattern = {{"k_proj.linear", kRank}};

      const uint64_t planned = model::loraAdapterBytes(dir, layout, inklingShapes());
      const uint64_t before = backend.memoryStats().allocatedBytes;
      const auto t = inklingTargets(*l);
      model::attachLoraAdapter(backend, t, dir, layout, l->weights, false, {});
      const uint64_t allocated = backend.memoryStats().allocatedBytes - before;
      if (!planned || allocated < planned || allocated > planned + 16384 || l->weights.actualAllocatedBytes != allocated)
        fail("Inkling 2 adapter bytes mismatch: planned " + std::to_string(planned) + " allocated " +
             std::to_string(allocated));
      // Adapted key/value must NOT silently drop LoRA in Projection::sideBySide.
      if (Projection::sideBySide(kvPair)) fail("Projection::sideBySide fused LoRA-adapted Inkling 2 key/value");

      const std::string tag = formatName(f) + (releaseNames ? " inkling2-vllm" : " inkling2-hf");
      Tally tally;
      for (const uint32_t rows : {1u, 8u, 16u, 25u, 200u}) {
        const Linear &lin = rows <= 64 ? decode : prefill;
        const std::vector<float> x = randomRows(rows, kHidden), xo = randomRows(rows, kInkQ);
        const std::vector<uint32_t> none;
        // 4-segment inputProjection: compare live columns [0, kInkLive) including untouched 24 float sinks.
        {
          const Run base = run(backend, lin, Kind::Plain, baseInput, x, {}, rows);
          const Run adapted = run(backend, lin, Kind::Plain, l->input, x, {}, rows);
          if (!base.intact || !adapted.intact || adapted.allocated) fail(tag + " inputProjection guard/alloc");
          const std::vector<double> ref = matmul({&l->q, &l->gate, &l->rel, &l->sinks}, x, rows);
          std::vector<double> delta(uint64_t{rows} * kInkLive, 0.0), mag(uint64_t{rows} * kInkLive, 0.0);
          update(q, scale, x, rows, kHidden, none, 0, kInkLive, delta, mag);
          if (gateM) update(*gateM, scale, x, rows, kHidden, none, kInkQ, kInkLive, delta, mag);
          if (relM) update(*relM, scale, x, rows, kHidden, none, 2 * kInkQ, kInkLive, delta, mag);
          Run baseLive = base, adaptedLive = adapted;
          baseLive.y.resize(uint64_t{rows} * kInkLive);
          adaptedLive.y.resize(uint64_t{rows} * kInkLive);
          for (uint32_t r = 0; r < rows; ++r) {
            std::copy_n(base.y.begin() + uint64_t{r} * kInkPacked, kInkLive, baseLive.y.begin() + uint64_t{r} * kInkLive);
            std::copy_n(adapted.y.begin() + uint64_t{r} * kInkPacked, kInkLive,
                        adaptedLive.y.begin() + uint64_t{r} * kInkLive);
          }
          tally.add(compare(adaptedLive, baseLive, ref, delta, mag, false,
                            tag + " input r" + std::to_string(rows)));
        }
        // Separate key, value, output, and fp32 head.
        const auto checkOne = [&](const char *name, Kind kind, const Projection &bp, const Projection &ap,
                                  const Tensor &wt, const Module &mod, double sc, const std::vector<float> &in) {
          const Run base = run(backend, lin, kind, bp, in, {}, rows);
          const Run adapted = run(backend, lin, kind, ap, in, {}, rows);
          if (!base.intact || !adapted.intact || adapted.allocated) fail(tag + " " + name + " guard/alloc");
          const std::vector<double> ref = matmul({&wt}, in, rows);
          std::vector<double> delta(uint64_t{rows} * wt.N, 0.0), mag(uint64_t{rows} * wt.N, 0.0);
          update(mod, sc, in, rows, wt.K, none, 0, wt.N, delta, mag);
          tally.add(compare(adapted, base, ref, delta, mag, kind == Kind::Head,
                            tag + " " + name + " r" + std::to_string(rows)));
        };
        checkOne("key", Kind::Plain, baseKey, l->key, l->k, k, kScale, x);
        checkOne("value", Kind::Plain, baseValue, l->value, l->v, v, scale, x);
        checkOne("output", Kind::Plain, baseOutput, l->output, l->o, o, scale, xo);
        if (rows <= 25) checkOne("head", Kind::Head, baseHead, l->weights.logitsProjection, l->head, head, scale, x);
      }
      if (tally.outside || !tally.deltaWithin())
        fail(tag + ": " + std::to_string(tally.outside) + "/" + std::to_string(tally.values) + " outside, delta rms " +
             fixed(tally.deltaRelative()) + " (" + tally.first + ")");
    }
  }

  // Zero-B Inkling 2 adapter: zero allocation, sideBySide stays fused, outputs bit-identical, fingerprint changes.
  {
    auto l = makeInkling(Q4K);
    const std::string baseFp = l->weights.manifestFingerprintSha256;
    const Projection baseInput = l->input, baseKey = l->key;
    const fs::path dir = root.path() / std::to_string(case_++);
    const Module zq = zeroModule(randomModule("model.language_model.layers.0.self_attn.q_proj.linear", kHidden, kInkQ,
                                              32, 2.0, 0.5, Dtype::F32));
    const Module zk = zeroModule(randomModule("model.language_model.layers.0.self_attn.k_proj.linear", kHidden, kInkKv,
                                              32, 2.0, 0.5, Dtype::F32));
    writeAdapter(dir, {zq, zk}, Dtype::F32, adapterConfig(32, 64, false));
    const model::LoraAdapterLayout layout(32, 2.0f);
    const uint64_t before = backend.memoryStats().allocatedBytes;
    const auto t = inklingTargets(*l);
    model::attachLoraAdapter(backend, t, dir, layout, l->weights, false, {});
    if (backend.memoryStats().allocatedBytes != before || l->input.lora || l->key.lora)
      fail("zero Inkling 2 adapter retained buffers or updates");
    if (!Projection::sideBySide(std::array<const Projection *, 2>{&l->key, &l->value}))
      fail("zero Inkling 2 adapter broke key/value sideBySide");
    if (l->weights.manifestFingerprintSha256 == baseFp) fail("zero Inkling 2 adapter did not change fingerprint");
    const std::vector<float> x = randomRows(8, kHidden);
    const Run base = run(backend, decode, Kind::Plain, baseInput, x, {}, 8);
    const Run zeroRun = run(backend, decode, Kind::Plain, l->input, x, {}, 8);
    if (base.y.size() != zeroRun.y.size() ||
        std::memcmp(base.y.data(), zeroRun.y.data(), base.y.size() * sizeof(float)) != 0 ||
        base.pipelines != zeroRun.pipelines)
      fail("zero Inkling 2 adapter differed from base");
  }

  // Additional Inkling 2 prefixes (language_model.model.layers.0.*, model.layers.0.attn.o_proj) accepted.
  {
    const fs::path dir = root.path() / std::to_string(case_++);
    writeAdapter(dir,
                 {randomModule("language_model.model.layers.0.self_attn.q_proj", kHidden, kInkQ, 16, 2.0, 0.5, Dtype::F32),
                  randomModule("model.layers.0.attn.o_proj", kInkQ, kHidden, 16, 2.0, 0.5, Dtype::F32),
                  randomModule("model.llm.layers.0.attn.gate_attn", kHidden, kInkQ, 16, 2.0, 0.5, Dtype::F32),
                  randomModule("model.llm.layers.0.attn.wr_du", kHidden, kInkRel, 16, 2.0, 0.5, Dtype::F32)},
                 Dtype::F32, adapterConfig(16, 32, false));
    if (!model::loraAdapterBytes(dir, {16, 2.0f}, inklingShapes()))
      fail("Inkling 2 mlx-lm / oMLX / gate_attn / wr_du names were not sized");
  }

  // Inkling 2 refusals: layer >= weightLayers, sinks, routed experts, Qwen-only modules, duplicate spellings.
  const model::LoraTargetShapes fullInkling = model::loraTargetShapes(model::Inkling2LoopLayout{});
  const model::LoraAdapterLayout layout32(32, 2.0f);
  const auto rejectInk = [&](std::vector<Module> mods, const std::string &expect, const std::string &what) {
    const fs::path dir = root.path() / std::to_string(case_++);
    writeAdapter(dir, std::move(mods), Dtype::F32, adapterConfig(32, 64, false));
    rejects(dir, layout32, fullInkling, expect, what);
  };
  rejectInk({randomModule("model.language_model.layers.24.self_attn.q_proj.linear", 2304, 3072, 32, 2.0, 0.5, Dtype::F32)},
            "layer 24", "Inkling 2 layer past its 24 weight layers");
  rejectInk({randomModule("model.language_model.layers.0.self_attn.sink_proj.linear", 2304, 24, 32, 2.0, 0.5, Dtype::F32)},
            "sink_proj", "Inkling 2 sink projection");
  rejectInk({randomModule("model.llm.layers.0.mlp.experts.w13", 2304, 2304, 32, 2.0, 0.5, Dtype::F32)},
            "model.llm.layers.N.mlp.experts.w13.lora_A|B.weight (layers 0)", "Inkling 2 routed experts");
  rejectInk({randomModule("model.layers.0.linear_attn.out_proj", 2304, 2304, 32, 2.0, 0.5, Dtype::F32)},
            "linear_attn.out_proj", "Qwen GDN module on Inkling 2");
  rejectInk({randomModule("model.layers.0.mlp.gate_proj", 2304, 2304, 32, 2.0, 0.5, Dtype::F32)},
            "mlp.gate_proj", "Qwen dense FFN module on Inkling 2");
  rejectInk({randomModule("model.language_model.layers.0.self_attn.q_proj.linear", 2304, 3072, 32, 2.0, 0.5, Dtype::F32),
             randomModule("model.llm.layers.0.attn.wq_du", 2304, 3072, 32, 2.0, 0.5, Dtype::F32)},
            "duplicate", "duplicate Inkling 2 q_proj under two spellings");
  section("Inkling-2-Mini attention and head updates, sideBySide fallback, zero adapter and refusals");
}

// The memory plan of a start with an adapter (model::loraAdapterBytes in ModelSizing, the updates' scratch in the
// arenas): test::loadableConfig's model and test::museGlimmerConfig's, each without and with an adapter of every
// module its layers take and lm_head, up_proj of a rank_pattern rank that pads to another step than gate_proj's.
void plan(const char *metallib) {
  struct Start {
    engine::EngineMemoryBreakdown budget;
    engine::MemoryAuditResult audit;
    uint64_t planned = 0;
  };
  // `muse`: test::museGlimmerConfig's Muse Glimmer, with an adapter of every module of its layers, its gates'
  // self_attn.gate_proj among them, and lm_head.
  const auto start = [&](bool muse, bool lora) {
    const test::TemporaryDirectory root(lora ? "splash-lora-plan" : "splash-plan");
    engine::RuntimeResourcesConfig config =
        muse ? test::museGlimmerConfig(metallib, root.path())
             : test::loadableConfig(metallib, root.path(), lora ? "lora-plan" : "plan");
    // The Neural Engine's split would plan Muse Glimmer's FFNs without the adapter and none of them with it, whose
    // FFN updates keep them on the GPU: off in both starts, as loadableConfig's is.
    config.aneFfn.enabled = false;
    Start result;
    if (lora) {
      std::vector<Module> modules;
      const auto add = [&](const std::string &name, uint32_t in, uint32_t out, uint32_t rank = 16) {
        modules.push_back(randomModule(name, in, out, rank, 32.0 / rank, 0.01, Dtype::BF16));
      };
      const auto ffn = [&](const std::string &at, const model::QwenTargetDimensions &t) {
        add(at + "mlp.gate_proj", t.hiddenSize, t.intermediateSize);
        add(at + "mlp.up_proj", t.hiddenSize, t.intermediateSize, 48);
        add(at + "mlp.down_proj", t.intermediateSize, t.hiddenSize);
      };
      if (muse) {
        const auto &t = std::get<model::MuseGlimmerLayout>(config.model.target);
        const uint32_t h = t.hiddenSize, kv = t.attentionKvHeads * t.attentionHeadDimension;
        for (uint32_t layer = 0; layer < t.layers; ++layer) {
          const std::string at = "model.language_model.layers." + std::to_string(layer) + ".";
          add(at + "self_attn.q_proj", h, t.attentionWidth);
          add(at + "self_attn.gate_proj", h, t.attentionWidth);
          add(at + "self_attn.k_proj", h, kv);
          add(at + "self_attn.v_proj", h, kv);
          add(at + "self_attn.o_proj", t.attentionWidth, h);
          ffn(at, t);
        }
        add("lm_head", h, t.vocabularySize);
      } else {
        const auto &t = std::get<model::Qwen3_8Layout>(config.model.target);
        const uint32_t h = t.hiddenSize, q = t.attentionWidth * (t.attentionGate ? 2 : 1),
                       kv = t.attentionKvHeads * t.attentionHeadDimension,
                       values = t.gdnValueHeads * t.gdnHeadDimension;
        for (uint32_t layer = 0; layer < t.layers; ++layer) {
          const std::string at = "model.layers." + std::to_string(layer) + ".";
          if (t.isFullAttentionLayer(layer)) {
            add(at + "self_attn.q_proj", h, q);
            add(at + "self_attn.k_proj", h, kv);
            add(at + "self_attn.v_proj", h, kv);
            add(at + "self_attn.o_proj", t.attentionWidth, h);
          } else {
            add(at + "linear_attn.in_proj_qkv", h, t.convolutionDimension);
            add(at + "linear_attn.in_proj_z", h, values);
            add(at + "linear_attn.in_proj_b", h, t.gdnValueHeads);
            add(at + "linear_attn.in_proj_a", h, t.gdnValueHeads);
            add(at + "linear_attn.out_proj", values, h);
          }
          ffn(at, t);
        }
        add("lm_head", h, t.vocabularySize);
      }
      writeAdapter(root.path() / "lora", modules, Dtype::BF16, adapterConfig(16, 32, false, "", R"({"up_proj": 48})"));
      config.model.lora = model::LoraAdapterLayout{16, 2.0f};
      config.model.lora->rankPattern = {{"up_proj", 48}};
      result.planned = model::loraAdapterBytes(
          root.path() / "lora", *config.model.lora,
          std::visit([](const auto &layout) { return model::loraTargetShapes(layout); }, config.model.target));
    }
    engine::RuntimeBootstrapConfig bootstrap;
    bootstrap.resources = config;
    std::unique_ptr<engine::ServingRuntime> runtime;
    static_cast<void>(test::capturedStderr([&] {
      runtime = engine::ServingRuntime::start(bootstrap, [](std::span<const uint8_t>) {}, [] { return 0.0; });
      runtime->announceReady();
    }));
    engine::RuntimeResources &resources = runtime->resources();
    result.budget = resources.memoryPlan().breakdown();
    result.audit = engine::auditActualMemory(
        resources.memoryPlan(), resources.actualMemoryReport(runtime->modelRuntime().actualRuntimeMemory()));
    return result;
  };
  for (const bool muse : {false, true}) {
    const std::string model = muse ? "Muse Glimmer " : "";
    try {
      const Start without = start(muse, false), with = start(muse, true);
      note(model + "without an adapter: target weights " + std::to_string(without.budget.targetWeightsBytes) +
           ", prefill " + std::to_string(without.budget.sharedPrefillBytes) + ", decode " +
           std::to_string(without.budget.sharedDecodeBytes) + ", unclassified " +
           std::to_string(without.audit.backendUnclassifiedBytes) + " bytes");
      note(model + "with one: target weights " + std::to_string(with.budget.targetWeightsBytes) + " (adapter " +
           std::to_string(with.planned) + "), prefill " + std::to_string(with.budget.sharedPrefillBytes) +
           ", decode " + std::to_string(with.budget.sharedDecodeBytes) + ", unclassified " +
           std::to_string(with.audit.backendUnclassifiedBytes) + " bytes; " + with.audit.describe());
      // The target's actual bytes: the adapter's buffer, whose MTLResource.allocatedSize rounds it up to the
      // device's pages (as attach checks it).
      if (with.budget.targetWeightsBytes < without.budget.targetWeightsBytes + with.planned ||
          with.budget.targetWeightsBytes > without.budget.targetWeightsBytes + with.planned + 16384)
        fail(model + "the plan counts " +
             std::to_string(with.budget.targetWeightsBytes - without.budget.targetWeightsBytes) +
             " target bytes more with the adapter, which allocates " + std::to_string(with.planned));
      if (with.budget.sharedPrefillBytes <= without.budget.sharedPrefillBytes ||
          with.budget.sharedDecodeBytes <= without.budget.sharedDecodeBytes)
        fail(model + "the arenas plan no scratch for the updates");
      if (!with.audit.valid || with.audit.backendUnclassifiedBytes != without.audit.backendUnclassifiedBytes)
        fail(model + "with the adapter the backend holds " + std::to_string(with.audit.backendUnclassifiedBytes) +
             " bytes the plan does not count, without it " + std::to_string(without.audit.backendUnclassifiedBytes));
    } catch (const std::exception &e) {
      fail(model + "a start with an adapter: " + e.what());
    }
  }
  // An adapter that does not fit the target is refused whole by the sizing a start runs before any weight loads
  // (model::streamableWeights), naming its module: of a layer past the target's, of a GDN projection in an
  // attention layer, and of other inputs than its projection's.
  {
    const test::TemporaryDirectory root("splash-lora-misfit");
    engine::RuntimeResourcesConfig config = test::loadableConfig(metallib, root.path(), "lora-misfit");
    const auto &t = std::get<model::Qwen3_8Layout>(config.model.target);
    uint32_t attention = 0;
    while (!t.isFullAttentionLayer(attention)) ++attention;
    const uint32_t h = t.hiddenSize, values = t.gdnValueHeads * t.gdnHeadDimension;
    config.model.lora = model::LoraAdapterLayout{16, 2.0f};
    for (const auto &[module, in, out, name] : std::initializer_list<std::tuple<std::string, uint32_t, uint32_t, std::string>>{
             {"model.layers." + std::to_string(t.layers) + ".mlp.gate_proj", h, t.intermediateSize,
              "layer " + std::to_string(t.layers)},
             {"model.layers." + std::to_string(attention) + ".linear_attn.in_proj_z", h, values, "in_proj_z"},
             {"model.layers.0.mlp.down_proj", t.intermediateSize + 32, h, "down_proj"}}) {
      fs::remove_all(root.path() / "lora");
      writeAdapter(root.path() / "lora",
                   {randomModule("model.layers.0.mlp.gate_proj", h, t.intermediateSize, 16, 2.0, 0.01, Dtype::BF16),
                    randomModule(module, in, out, 16, 2.0, 0.01, Dtype::BF16)},
                   Dtype::BF16, adapterConfig(16, 32, false));
      try {
        static_cast<void>(model::streamableWeights(root.path(), config.model, {}));
        fail("a start's sizing accepted an adapter of " + module);
      } catch (const std::exception &e) {
        if (std::string(e.what()).find(name) == std::string::npos)
          fail("a start's sizing refused an adapter of " + module + " without naming " + name + ": " + e.what());
      }
    }
  }
  // A looped Qwen4 (withLoopAdapter over test::flashNextConfig's Flash-Next of 8 weight layers, its loop layers 2
  // and 3 run twice: 10 layer applications), whose weight layers attach updates: the sizing refuses an adapter of a
  // layer past them, and takes one of theirs.
  {
    const test::TemporaryDirectory root("splash-lora-looped");
    const engine::RuntimeResourcesConfig config = test::flashNextConfig(metallib, root.path());
    const auto &t = std::get<model::Qwen4ExpLayout>(config.model.target);
    const uint64_t streams = t.hyperConnections, hidden = t.hiddenSize, width = t.streamWidth(), rank = 8;
    std::vector<test::SyntheticTensor> loop;
    for (const std::string name : {"workspace_entry.norm_s.weight", "workspace_entry.norm_a.weight",
                                   "mixer.3.norm.weight", "pass.1.workspace_entry.gs_tanh",
                                   "pass.1.workspace_entry.gm_tanh", "pass.1.mixer.3.one_plus_dkappa_tanh",
                                   "pass.1.mixer.3.gamma_tanh"})
      loop.push_back({name, "F32", {streams, hidden}});
    // Its projections as the release stores them, [inputs][outputs].
    for (const auto &[name, inputs, outputs] : std::initializer_list<std::tuple<std::string, uint64_t, uint64_t>>{
             {"workspace_entry.entry_a_t", 2 * width, rank},
             {"workspace_entry.entry_b_t", rank, width},
             {"mixer.3.mix_a_t", width, rank},
             {"mixer.3.mix_b_t", rank, width}})
      loop.push_back({name, "BF16", {inputs, outputs}});
    test::writeSyntheticShard(root.path() / "loop" / model::kLoopAdapterWeights, loop);
    test::writeFile(root.path() / "loop" / model::kLoopAdapterManifest,
                    R"({"format": "mlx_serve_looped_qwen4_exp_v1", "num_passes": 2, "core_start": 2, "core_end": 4,)"
                    R"( "hc_count": )" + std::to_string(streams) + R"(, "hidden_size": )" + std::to_string(hidden) +
                        R"(, "mixer_layers": [3], "mixer_source": "core_exit", "s_hat_mode": "rms_match",)"
                        R"( "delta_rms_match": true, "sushi_compat": false, "coda_lora_layers": 0,)"
                        R"( "loop_cd_omega": 0.0, "has_dflash_bridges": false})");
    try {
      model::ModelDescriptor looped = model::withLoopAdapter(config.model, root.path() / "loop");
      looped.lora = model::LoraAdapterLayout{16, 2.0f};
      const uint32_t weightLayers = std::get<model::Qwen4ExpLayout>(looped.target).weightLayers(),
                     values = t.gdnValueHeads * t.gdnHeadDimension;
      // GDN layers' out_proj: the last but one weight layer's, and the first application past the weight layers'.
      for (const uint32_t layer : {weightLayers - 2, weightLayers}) {
        const std::string module = "model.layers." + std::to_string(layer) + ".linear_attn.out_proj",
                          name = "layer " + std::to_string(layer);
        fs::remove_all(root.path() / "lora");
        writeAdapter(root.path() / "lora",
                     {randomModule("model.layers.0.linear_attn.out_proj", values, hidden, 16, 2.0, 0.01, Dtype::BF16),
                      randomModule(module, values, hidden, 16, 2.0, 0.01, Dtype::BF16)},
                     Dtype::BF16, adapterConfig(16, 32, false));
        try {
          static_cast<void>(model::streamableWeights(root.path(), looped, {}));
          if (layer >= weightLayers)
            fail("a looped Qwen4 start's sizing accepted an adapter of " + module + ", past its " +
                 std::to_string(weightLayers) + " weight layers");
        } catch (const std::exception &e) {
          if (layer < weightLayers || std::string(e.what()).find(name) == std::string::npos)
            fail("a looped Qwen4 start's sizing refused an adapter of " + module + ": " + e.what());
        }
      }
    } catch (const std::exception &e) {
      fail(std::string("a looped Qwen4 with an adapter: ") + e.what());
    }
  }
  // Inkling-2-Mini (gguf_fixtures::inkling2EngineLayout: 12 weight layers looped 3x = 24 applications):
  // full ServingRuntime start and memory audit with a pi-adapted-style .linear LoRA + lm_head, plus
  // refusal of a layer index at weightLayers (12) before loading weights.
  {
    const auto startInkling = [&](bool lora) {
      const test::TemporaryDirectory root(lora ? "splash-lora-inkling-plan" : "splash-inkling-plan");
      model::Inkling2LoopLayout t = gguf_fixtures::inkling2EngineLayout();
      t.stopTokens = {311, 312};
      fs::create_directories(root.path() / "target");
      gguf_fixtures::writeInkling2Gguf(root.path() / "target" / "inkling2-lora.gguf", t, 2611);
      const std::array<uint32_t, 2> capture{1, 2};
      const model::DFlashDraftLayout draft =
          model::draftLayout(t.hiddenSize, t.vocabularySize, 1, 256, 10'000.0F, capture, {}, t.rmsEpsilon);
      test::writeSyntheticShard(root.path() / "draft" / "model.safetensors", test::draftTensors(draft));
      engine::RuntimeResourcesConfig config;
      config.metallibPath = metallib;
      config.modelRoot = root.path();
      config.model = model::makeModelDescriptor(lora ? "inkling-lora-plan" : "inkling-plan", t, draft,
                                                ops::visionLayout(t.visionTower, t.hiddenSize),
                                                model::TargetSource::Gguf, model::VisionSource::None);
      config.model.sourceIdentity = "synthetic-inkling";
      config.buildId = config.model.name;
      config.hostMemory = [] {
        return std::optional<engine::HostMemory>(engine::HostMemory{64 * engine::kGiB, 64 * engine::kGiB});
      };
      Start result;
      if (lora) {
        const uint32_t h = t.hiddenSize, q = t.attentionWidth, kv = t.kvWidth();
        std::vector<Module> modules;
        const auto add = [&](const std::string &name, uint32_t in, uint32_t out) {
          modules.push_back(randomModule(name, in, out, 32, 2.0, 0.01, Dtype::F32));
        };
        for (uint32_t layer = 0; layer < t.weightLayers; ++layer) {
          const std::string at = "model.language_model.layers." + std::to_string(layer) + ".self_attn.";
          add(at + "q_proj.linear", h, q);
          add(at + "k_proj.linear", h, kv);
          add(at + "v_proj.linear", h, kv);
          add(at + "o_proj.linear", q, h);
        }
        add("lm_head", h, t.vocabularySize);
        writeAdapter(root.path() / "lora", modules, Dtype::F32, adapterConfig(32, 64, false));
        config.model.lora = model::LoraAdapterLayout{32, 2.0f};
        result.planned =
            model::loraAdapterBytes(root.path() / "lora", *config.model.lora, model::loraTargetShapes(t));
        // Sizing must refuse a module at weightLayers (12), even though applications == 24.
        const fs::path badRoot = root.path() / "bad-layer";
        fs::create_directories(badRoot);
        fs::create_directory_symlink(root.path() / "target", badRoot / "target");
        fs::create_directory_symlink(root.path() / "draft", badRoot / "draft");
        writeAdapter(badRoot / "lora",
                     {randomModule("model.language_model.layers." + std::to_string(t.weightLayers) +
                                       ".self_attn.q_proj.linear",
                                   h, q, 32, 2.0, 0.01, Dtype::F32)},
                     Dtype::F32, adapterConfig(32, 64, false));
        try {
          static_cast<void>(model::streamableWeights(badRoot, config.model, {}));
          fail("Inkling 2 sizing accepted a module at weightLayers");
        } catch (const std::exception &e) {
          if (std::string(e.what()).find("layer " + std::to_string(t.weightLayers)) == std::string::npos)
            fail(std::string("Inkling 2 sizing refused layer past weightLayers without naming it: ") + e.what());
        }
      }
      engine::RuntimeBootstrapConfig bootstrap;
      bootstrap.resources = config;
      std::unique_ptr<engine::ServingRuntime> runtime;
      static_cast<void>(test::capturedStderr([&] {
        runtime = engine::ServingRuntime::start(bootstrap, [](std::span<const uint8_t>) {}, [] { return 0.0; });
        runtime->announceReady();
      }));
      engine::RuntimeResources &resources = runtime->resources();
      result.budget = resources.memoryPlan().breakdown();
      result.audit = engine::auditActualMemory(
          resources.memoryPlan(), resources.actualMemoryReport(runtime->modelRuntime().actualRuntimeMemory()));
      return result;
    };
    try {
      const Start without = startInkling(false), with = startInkling(true);
      note("Inkling 2 without an adapter: target weights " + std::to_string(without.budget.targetWeightsBytes) +
           ", prefill " + std::to_string(without.budget.sharedPrefillBytes) + ", decode " +
           std::to_string(without.budget.sharedDecodeBytes) + ", unclassified " +
           std::to_string(without.audit.backendUnclassifiedBytes) + " bytes");
      note("Inkling 2 with one: target weights " + std::to_string(with.budget.targetWeightsBytes) + " (adapter " +
           std::to_string(with.planned) + "), prefill " + std::to_string(with.budget.sharedPrefillBytes) +
           ", decode " + std::to_string(with.budget.sharedDecodeBytes) + ", unclassified " +
           std::to_string(with.audit.backendUnclassifiedBytes) + " bytes; " + with.audit.describe());
      if (with.budget.targetWeightsBytes < without.budget.targetWeightsBytes + with.planned ||
          with.budget.targetWeightsBytes > without.budget.targetWeightsBytes + with.planned + 16384)
        fail("Inkling 2 plan target weights delta " +
             std::to_string(with.budget.targetWeightsBytes - without.budget.targetWeightsBytes) + " vs adapter " +
             std::to_string(with.planned));
      if (with.budget.sharedPrefillBytes <= without.budget.sharedPrefillBytes ||
          with.budget.sharedDecodeBytes <= without.budget.sharedDecodeBytes)
        fail("Inkling 2 arenas planned no scratch for the LoRA updates");
      if (!with.audit.valid || with.audit.backendUnclassifiedBytes != without.audit.backendUnclassifiedBytes)
        fail("Inkling 2 start with LoRA held unclassified bytes: " + with.audit.describe());
    } catch (const std::exception &e) {
      fail(std::string("Inkling 2 start with LoRA: ") + e.what());
    }
  }
  section("the memory plan counts the adapter and its scratch; a misfit refuses the start before the weights load");
}

}  // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2) {
      std::cerr << "usage: lora-peft METALLIB [formats] [zero] [layers] [shared] [muse] [inkling2] [refusals] [plan] "
                   "[NAME of a format...]\n";
      return 2;
    }
    std::vector<std::string> sections(argv + 2, argv + argc);
    const auto wants = [&](const std::string &s) {
      return sections.empty() || std::find(sections.begin(), sections.end(), s) != sections.end();
    };
    std::vector<uint32_t> only;
    for (const std::string &s : sections) {
      const size_t named = only.size();
      for (uint32_t f = 0; f <= FMT_COUNT; ++f)
        if (formatName(f) == s) only.push_back(f);
      if (only.size() == named && s != "formats" && s != "zero" && s != "layers" && s != "shared" && s != "muse" &&
          s != "inkling2" && s != "refusals" && s != "plan" && s != "negative") {
        std::cerr << "lora-peft: " << s << " is no section and no format\n";
        return 2;
      }
    }
    try {
      checkFiniteLogits();
      MetalBackend backend(argv[1]);
      std::cout << "device " << backend.capabilities().deviceName << "\n";
      if (std::find(sections.begin(), sections.end(), "negative") != sections.end()) {
        // Expected to fail: q|k|v and out tiled, at every row count.
        negativeControl = true;
        formats(backend, {Q4K});
        std::cout << "lora-peft negative control: " << failures << " failures (expected many)\n";
        return failures ? 0 : 1;
      }
      if (wants("formats") || !only.empty()) formats(backend, only);
      if (wants("zero")) zero(backend);
      if (wants("layers")) layers(backend);
      if (wants("shared")) shared(backend);
      if (wants("muse")) muse(backend);
      if (wants("inkling2")) inkling2(backend);
      if (wants("refusals")) refusals(backend);
      if (wants("plan")) plan(argv[1]);
    } catch (const std::exception &e) {
      std::cerr << "lora-peft: " << e.what() << '\n';
      return 1;
    }
    std::cout << (failures ? "lora-peft: FAIL (" + std::to_string(failures) + " failures)" : std::string("lora-peft: PASS"))
              << '\n';
    return failures ? 1 : 0;
  }
}
