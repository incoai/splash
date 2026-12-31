// LoRA adapters against PEFT's formula y = W x + s B (A x) in fp64: checkpoints as PEFT saves them, attached by the
// loader and run through the device's plans, for every weight format and module. "negative" checks the checks, with
// references gone wrong that they must refuse.
//
//   lora-peft METALLIB [formats] [zero] [layers] [shared] [muse] [refusals] [plan] [negative] [NAME of a format...]
#include "GgufFormatReference.hpp"
#include "LinearNumerics.hpp"
#include "ProtocolPeer.hpp"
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
#include "model/DecoderLoraModules.hpp"
#include "model/RoutedLoraAdapter.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/ModelSizing.hpp"
#include "model/MuseGlimmer.hpp"
#include "model/Qwen4Loop.hpp"
#include "model/QwenTarget.hpp"
#include "model/WeightStore.hpp"
#include "ops/Linear.hpp"
#include "ops/Lora.hpp"
#include "ops/MoE.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <thread>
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

// The layer's shapes: an attention, an FFN and a GDN over hidden 1024, whose b|a rows are padded to a quantized tile's
// 64 as the loaders pad them (gguf::tiledRows).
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
    << r << ", \"rank_pattern\": " << rankPattern << ", \"revision\": null, \"target_modules\": [\"q_proj\",\"k_proj\",\"v_proj\",\"o_proj\",\"gate_proj\",\"up_proj\",\"down_proj\",\"in_proj_qkv\",\"in_proj_z\",\"out_proj\",\"in_proj_b\",\"in_proj_a\",\"lm_head\"], \"target_parameters\": null, "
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
  bool judged = true;      // whether validation leaves the int8 tiles it ran their sums
  uint64_t allocated = 0;  // bytes the backend allocated while the run encoded and ran
};
enum class Kind { Plain, Residual, Head, SwiGlu, GateUp };
// One run of the production plan for `rows` rows, a chunk's tail of `chunkRows`. SwiGlu is the whole FFN with
// `residual`; GateUp the pair alone, as a target with a post norm runs it.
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
    for (uint32_t f = 0; f < FMT_COUNT; ++f)
      if (d.pipelineName.starts_with("gguf_prefill_int8_" + formatName(f) + "_"))
        out.judged &= test::judges(test::validationKeeps(backend.capabilities().appleGpuFamily, f, rows, true));
    // Validation loses whole tiles of this kernel at three row groups, without a LoRA too.
    if (d.pipelineName.starts_with("gguf_decode_int8_pq20_")) out.judged &= !test::shaderValidation();
  }
  const auto finishes = [](std::string_view name, std::string_view epilogue) {
    return (name.starts_with("lora_tile_") && name.substr(sizeof("lora_tile_") - 1) == epilogue) ||
           (name.starts_with("lora_short_") && name.substr(sizeof("lora_short_") - 1) == epilogue);
  };
  if (p.lora) {
    const std::string_view ep = kind == Kind::Head ? "a_f32" : kind == Kind::Plain ? "a" : pair ? "g" : "r";
    if (out.pipelines.empty() || !(finishes(out.pipelines.back(), ep) ||
                                   (pair && (out.pipelines.back() == "lora_pair_finish" ||
                                             out.pipelines.back() == "lora_pair_tile"))))
      fail("projection did not apply the expected adapter epilogue");
  }
  if (ffn || pair) {
    const bool paired = std::ranges::find(out.pipelines, "lora_pair_finish") != out.pipelines.end() ||
                        std::ranges::find(out.pipelines, "lora_pair_tile") != out.pipelines.end();
    const auto has = [&](std::string_view ep) {
      return std::ranges::any_of(out.pipelines, [&](const auto &name) { return finishes(name, ep); });
    };
    if ((paired || has("a")) != bool(gate->lora)) fail("gate epilogue does not match its adapter");
    if ((paired || has("g")) != bool(up->lora)) fail("up epilogue does not match its adapter");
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
  if (!lora.judged || !base.judged) return t;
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
  s.routed.resize(3);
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
  // rank_pattern and alpha_pattern give modules, by whole names or trailing parts, ranks and alphas of their own; a
  // projection runs at its largest padded rank, the others' rows zeros.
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
  if (!b.judged || !u.judged) return;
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
// Mixed ownership uses one physical Q8_0 projection, with independent whole-shape
// controls so the base tile and its rounding are the same for every row.
void owners(MetalBackend &backend) {
  // The last lane must not alias lane 31 when all 64 are occupied.
  {
    constexpr uint32_t width = SPLASH_MAXIMUM_BATCH_WIDTH;
    std::array<SplashLaneRows, width> lanes{};
    for (uint32_t i = 0; i < width; ++i) lanes[i] = {i, 1};
    const auto layout = upload(backend, lanes.data(), sizeof(lanes));
    const auto indices = backend.allocateBuffer(2 * sizeof(uint32_t), metal::BufferStorage::Shared, "owner rows");
    CommandGraph graph;
    const auto count = lora::addVerifyOwnerRows(graph, layout, {width, width, 1},
                                                (uint64_t{1} << (width - 1)) | 1, indices);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *rows = static_cast<const uint32_t *>(indices.contents());
    if (count != 2 || rows[0] != 0 || rows[1] != width - 1) fail("owners: first and last lane selection");
  }
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  const test::TemporaryDirectory root("splash-lora-owners");
  auto layer = makeLayer(backend, Q80, false);
  const Updated base = withoutUpdates(*layer);
  const Adapter a = randomAdapter(*layer, 16, 32, false, Dtype::BF16, 0.7);
  const Adapter b = randomAdapter(*layer, 33, 66, false, Dtype::BF16, 0.7);
  const Updated first = attach(backend, *layer, a, root.path() / "a", "owners A");
  const Updated second = attach(backend, *layer, b, root.path() / "b", "owners B");
  const auto t = targets(*layer);
  const auto &head = layer->weights.logitsProjection;
  const auto versionA = model::prepareLoraAdapter(backend, t, head, root.path() / "a", a.layout(), false, kGdnHeads);
  const auto versionB = model::prepareLoraAdapter(backend, t, head, root.path() / "b", b.layout(), false, kGdnHeads);
  const auto *updateA = versionA.find(0, model::LoraProjection::Gate);
  const auto *updateB = versionB.find(0, model::LoraProjection::Gate);
  if (!updateA || !updateB) throw std::runtime_error("missing prepared gate update");
  constexpr uint32_t rows = 11;
  const Projection &p = base.gate;
  const std::vector<float> x = randomRows(rows, p.inputSize);
  const std::vector<float> residual = randomRows(rows, p.outputSize);
  const uint32_t storage = storageOf(linear, {&p, &first.gate, &second.gate}, rows);
  ProjectionShape shape = p.shape();
  shape.loraValues = std::max(first.gate.shape().loraValues, second.gate.shape().loraValues);
  const Scratch scratch(backend, linear.scratchSize(shape, rows));
  const Guarded input = inputRows(backend, x, p.inputSize, rows, storage);
  const Guarded res = inputRows(backend, residual, p.outputSize, rows, storage);

  for (const Kind kind : {Kind::Plain, Kind::Residual}) {
    const Run controls[] = {run(backend, linear, kind, p, x, residual, rows),
                            run(backend, linear, kind, first.gate, x, residual, rows),
                            run(backend, linear, kind, second.gate, x, residual, rows)};
    if (!controls[0].intact || !controls[1].intact || !controls[2].intact)
      fail("owners: control guard band changed");
    if (controls[0].y == controls[1].y || controls[0].y == controls[2].y || controls[1].y == controls[2].y)
      fail("owners: control adapters are not distinct");

    for (const bool indexed : {false, true}) {
      CommandGraph graph;
      std::array<uint32_t, rows> owner{};
      std::array<LinearLoraRows, 4> groups;
      if (indexed) {
        // Packed verify lanes differ in length; one version owns disjoint
        // ranges. Allocate only capacity, and let the device write the maps.
        const std::array<SplashLaneRows, 5> lanes{{{0, 2}, {2, 1}, {3, 3}, {6, 2}, {8, 3}}};
        const StepRows step{5, rows, 4};
        const auto layout = upload(backend, lanes.data(), sizeof(lanes));
        const auto group = [&](uint32_t mask, uint32_t capacity, const ProjectionLora *update) {
          auto indices = backend.allocateBuffer(capacity * sizeof(uint32_t), metal::BufferStorage::Private,
                                                "owner rows");
          const uint32_t count = lora::addVerifyOwnerRows(graph, layout, step, mask, indices);
          return LinearLoraRows{count, update, std::move(indices)};
        };
        groups = {{{0, updateA, {}}, group(0b01001, 8, nullptr),
                   group(0b10010, 8, updateA), group(0b00100, 4, updateB)}};
        owner = {0, 0, 1, 2, 2, 2, 0, 0, 1, 1, 1};
      } else {
        groups = {{{0, updateA, {}}, {3, nullptr, {}}, {4, updateA, {}}, {4, updateB, {}}}};
        for (uint32_t r = 3; r < 7; ++r) owner[r] = 1;
        for (uint32_t r = 7; r < rows; ++r) owner[r] = 2;
      }
      const uint32_t maxGroup = indexed ? 8 : 4;
      const Guarded packed(backend, uint64_t{maxGroup} * p.inputSize * 2, 0xFF);
      const Guarded output(backend, uint64_t{storage} * p.outputSize * 2, 0xFF);
      LinearBuffers buffers{input.view, output.view, kind == Kind::Residual ? res.view : MetalBuffer{},
                            {}, scratch.bindings(), {}, packed.view};
      const LinearPlan plan = linear.plan(p, rows, kind == Kind::Residual ? LinearEpilogue::Residual : LinearEpilogue::None);
      linear.add(graph, buffers, p, plan, nullptr, std::span<const LinearLoraRows>{groups});
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      if (!scratch.intact() || !input.intact() || !res.intact() || !packed.intact() || !output.intact())
        fail("owners: mixed run changed a guard band");

      // The same float kernel can multiply base rows or LoRA A. Identify
      // the base projection by the weights it reads, not the pipeline name.
      const auto &basePlane = p.blocks().segments.front().plane0;
      const auto baseDispatches = [&](const CommandGraph &command) {
        return std::count_if(command.dispatches().begin(), command.dispatches().end(), [&](const auto &dispatch) {
          return std::any_of(dispatch.buffers.begin(), dispatch.buffers.end(),
                             [&](const auto &binding) { return binding.buffer.sameView(basePlane); });
        });
      };
      CommandGraph uniform;
      linear.add(uniform, buffers, first.gate, plan);
      const auto expected = baseDispatches(uniform);
      if (!expected || baseDispatches(graph) != expected) fail("owners: base projection was skipped or repeated");
      const auto *actual = static_cast<const uint16_t *>(output.view.contents());
      bool mismatch = false;
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < p.outputSize; ++c) {
          const size_t i = uint64_t{r} * p.outputSize + c;
          const float got = bf16ToFloat(actual[i]), expected = controls[owner[r]].y[i];
          if (!std::isfinite(got) || std::fabs(got - expected) > 2 * ulpBf16(expected)) {
            fail(std::string("owners: ") + (indexed ? "indexed" : "contiguous") +
                 (kind == Kind::Residual ? " residual" : " plain") + " row " + std::to_string(r) +
                 " column " + std::to_string(c));
            mismatch = true;
            break;
          }
        }
        if (mismatch) break;
      }
    }
  }
  {
    const auto path = root.path() / "saved-decoder";
    RawTensor weight{pefted("model.layers.0.linear_attn.out_proj") + ".modules_to_save.default.weight",
                     "F16", {2, 4}, {}};
    for (float v : {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f}) appendValue(weight.bytes, Dtype::F16, v);
    RawTensor bias{pefted("model.layers.0.linear_attn.out_proj") + ".modules_to_save.default.bias",
                   "BF16", {2}, {}};
    appendValue(bias.bytes, Dtype::BF16, 0.5f);
    appendValue(bias.bytes, Dtype::BF16, -1.f);
    writeAdapter(path, {}, Dtype::BF16, "{}", {weight, bias});
    model::SafetensorsCheckpoint checkpoint(path);
    const model::DecoderLoraResolver resolver = [](std::string_view name) -> std::optional<model::DecoderLoraTarget> {
      if (name == "model.layers.0.linear_attn.out_proj") return model::DecoderLoraTarget{0, 1, 7, 2, 4};
      return {};
    };
    const std::vector<std::string> selectors{"out_proj"};
    const auto plan = model::planDecoderLoraModules(checkpoint, selectors, resolver);
    if (!plan.claimedTensorNames().contains(weight.name) || !plan.claimedTensorNames().contains(bias.name))
      fail("saved decoder tensors were not claimed");
    uint32_t allocations = 0;
    uint64_t allocated = 0;
    const model::LoraPackingDevice device{[&](uint64_t bytes, const char *label) {
      ++allocations;
      allocated += bytes;
      return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    }, {}};
    const auto prepared = plan.prepare(device, [](const model::DecoderLoraTarget &) {
      return model::DecoderLoraInputOrder{2, 4, 1};
    });
    if (allocations != 1 || allocated != plan.bytes() || prepared.size() != 1 ||
        prepared.front().replacement.slices.size() != 1) {
      fail("saved decoder packing or accounting");
    } else {
      const auto &slice = prepared.front().replacement.slices.front();
      const auto *weights = static_cast<const float *>(slice.weight.contents());
      const auto *biases = static_cast<const float *>(slice.bias.contents());
      const std::array<float, 8> expected{1, 3, 2, 4, 5, 7, 6, 8};
      if (!slice.float32 || slice.column != 7 || !std::equal(expected.begin(), expected.end(), weights) ||
          biases[0] != 0.5f || biases[1] != -1.f)
        fail("saved decoder input head order or bias packing");
      const auto key = model::sliceDecoderLoraReplacement(prepared.front().replacement, 8, 3);
      const auto outside = model::sliceDecoderLoraReplacement(prepared.front().replacement, 0, 7);
      if (key.slices.size() != 1 || !outside.slices.empty()) {
        fail("saved decoder projection slice bounds");
      } else {
        const auto &part = key.slices.front();
        const auto *row = static_cast<const float *>(part.weight.contents());
        const auto *partBias = static_cast<const float *>(part.bias.contents());
        if (part.column != 0 || part.rows != 1 || row[0] != 5 || row[1] != 7 ||
            row[2] != 6 || row[3] != 8 || partBias[0] != -1)
          fail("saved decoder projection slice values");
      }
    }
    const model::DecoderLoraResolver wrong = [](std::string_view) -> std::optional<model::DecoderLoraTarget> {
      return model::DecoderLoraTarget{0, 1, 7, 2, 5};
    };
    bool rejected = false;
    try { (void)model::planDecoderLoraModules(checkpoint, selectors, wrong); }
    catch (const model::WeightStoreError &) { rejected = true; }
    if (!rejected) fail("saved decoder wrong shape was accepted");
  }
  // Saved full modules replace selected output columns, without changing the
  // remaining columns or rows owned by the base. Exercise both storage types.
  std::vector<float> w32(uint64_t{2} * p.inputSize, 0);
  std::vector<uint16_t> wb16(uint64_t{2} * p.inputSize, 0);
  w32[0] = 1; w32[1] = 2; w32[p.inputSize] = -1;
  wb16[0] = floatToBf16(2); wb16[1] = floatToBf16(-1);
  wb16[p.inputSize] = floatToBf16(1);
  const std::array<float, 2> biases{0.5f, -0.25f};
  ProjectionReplacement replacementA, replacementB;
  replacementA.slices.push_back({3, 2, p.inputSize, upload(backend, w32.data(), w32.size() * sizeof(float)),
                                 upload(backend, biases.data(), sizeof(biases)), true});
  replacementB.slices.push_back({5, 2, p.inputSize, upload(backend, wb16.data(), wb16.size() * sizeof(uint16_t)),
                                 {}, false});
  for (const Kind kind : {Kind::Plain, Kind::Residual}) {
    const Run control = run(backend, linear, kind, p, x, residual, rows);
    for (const bool indexed : {false, true}) {
      std::array<LinearLoraRows, 3> groups{};
      std::array<uint32_t, rows> owner{};
      if (indexed) {
        const std::array<uint32_t, 4> baseRows{0, 3, 7, rows};
        const std::array<uint32_t, 4> aRows{1, 4, 8, rows};
        const std::array<uint32_t, 5> bRows{2, 5, 6, 9, 10};
        groups = {{{4, nullptr, upload(backend, baseRows.data(), sizeof(baseRows))},
                   {4, nullptr, upload(backend, aRows.data(), sizeof(aRows)), 0, nullptr, &replacementA},
                   {5, nullptr, upload(backend, bRows.data(), sizeof(bRows)), 0, nullptr, &replacementB}}};
        owner = {0, 1, 2, 0, 1, 2, 2, 0, 1, 2, 2};
      } else {
        groups = {{{3}, {4, nullptr, {}, 0, nullptr, &replacementA},
                   {4, nullptr, {}, 0, nullptr, &replacementB}}};
        for (uint32_t r = 3; r < 7; ++r) owner[r] = 1;
        for (uint32_t r = 7; r < rows; ++r) owner[r] = 2;
      }
      const Guarded output(backend, uint64_t{storage} * p.outputSize * 2, 0xFF);
      LinearBuffers buffers{input.view, output.view, kind == Kind::Residual ? res.view : MetalBuffer{},
                            {}, scratch.bindings()};
      CommandGraph graph;
      linear.add(graph, buffers, p,
                 linear.plan(p, rows, kind == Kind::Residual ? LinearEpilogue::Residual : LinearEpilogue::None),
                 nullptr, groups);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *actual = static_cast<const uint16_t *>(output.view.contents());
      const auto *inputs = static_cast<const uint16_t *>(input.view.contents());
      const auto *residualRows = static_cast<const uint16_t *>(res.view.contents());
      for (uint32_t r = 0; r < rows; ++r) {
        const float x0 = bf16ToFloat(inputs[uint64_t{r} * p.inputSize]);
        const float x1 = bf16ToFloat(inputs[uint64_t{r} * p.inputSize + 1]);
        for (uint32_t c = 0; c < p.outputSize; ++c) {
          const size_t at = uint64_t{r} * p.outputSize + c;
          float expected = control.y[at];
          if (owner[r] == 1 && c >= 3 && c < 5)
            expected = (c == 3 ? x0 + 2 * x1 + biases[0] : -x0 + biases[1]) +
                       (kind == Kind::Residual ? bf16ToFloat(residualRows[at]) : 0);
          else if (owner[r] == 2 && c >= 5 && c < 7)
            expected = (c == 5 ? 2 * x0 - x1 : x0) +
                       (kind == Kind::Residual ? bf16ToFloat(residualRows[at]) : 0);
          const float got = bf16ToFloat(actual[at]);
          if (!std::isfinite(got) || std::fabs(got - expected) > 2 * ulpBf16(expected)) {
            fail(std::string("replacement owner mismatch: ") + (indexed ? "indexed" : "contiguous") +
                 " row " + std::to_string(r) + " column " + std::to_string(c));
            break;
          }
        }
      }
      if (!output.intact() || !scratch.intact()) fail("replacement owner changed guard band");
    }
  }
  section("mixed projection owners: contiguous and indexed rows");
}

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
              if (!ru.judged || !rb.judged) return;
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
// check of its configuration preserves those selectors; it applies whole, layers 0 and 2 against PEFT's formula,
// layer 1 and the head without an update.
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
      // Compare two PEFT configs: a.layout() is a hand-built layout without
      // the serialized target selectors or the ordered pattern keys.
      const auto unrestricted = root.path() / "unrestricted";
      fs::create_directories(unrestricted);
      test::writeFile(unrestricted / "adapter_config.json",
                      adapterConfig(a.rank, a.alpha, a.rslora, "", a.rankPattern(), a.alphaPattern()));
      if (layout == model::loraAdapterLayout(unrestricted) ||
          !layout.selectsModule("model.layers.0.self_attn.q_proj") ||
          !layout.selectsModule("model.layers.2.self_attn.q_proj") ||
          !layout.excludesModule("model.layers.1.mlp.experts.down_proj"))
        fail(name + ": layers_to_transform and layers_pattern were not preserved");
      const auto invalid = root.path() / (name + " excluded layer");
      writeAdapter(invalid, {a.qkv}, a.dtype,
                   adapterConfig(a.rank, a.alpha, a.rslora, "", a.rankPattern(), a.alphaPattern(), "[0, 2]",
                                 "\"layers\""));
      bool refused = false;
      try {
        static_cast<void>(model::loraAdapterBytes(invalid, model::loraAdapterLayout(invalid), layerShapes()));
      } catch (const std::exception &e) {
        refused = std::string(e.what()).find("not selected") != std::string::npos;
      }
      if (!refused) fail(name + ": a factor from excluded layer 1 was not rejected");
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
// A small Muse Glimmer loaded from a GGUF of random values, and its projections' rows in the checkpoint's order, which
// an adapter's B follows.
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
  MuseProjections p{l.mixer.inputProjection, l.mixer.outputProjection, l.ffn.gate, l.ffn.up, l.ffn.down,
                    m.weights().logitsProjection};
  if (!updates)
    for (Projection *each : {&p.attention, &p.output, &p.gate, &p.up, &p.down, &p.head}) each->lora = {};
  return p;
}

// Every projection as its target runs it, with and without the adapter; without it each must also lie within a tenth of
// its outputs' rms of fp64 over the checkpoint's rows, so that rows in another order show.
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
  if (!b.judged || !u.judged) return;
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

// The adapter attached as a start attaches one, after its sizing (loraAdapterBytes), whose bytes the attach must take.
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

// A head's input already includes Muse's output multiplier; its trained B
// bias does not. Exercise both request preparation and startup attachment,
// with a decoder bias alongside it to ensure that only the head is scaled.
void museHeadBias(MetalBackend &backend) {
  const test::TemporaryDirectory root("splash-lora-muse-head-bias");
  auto m = makeMuse(backend, root.path(), false);
  auto &weights = m->weights();
  const uint32_t qRows = m->layers[0].q.N, vocab = m->layout.vocabularySize;
  constexpr uint32_t rank = 16;
  Module q{museModule(0, "self_attn.q_proj"), kHidden, qRows,
           std::vector<float>(uint64_t{rank} * kHidden), std::vector<float>(uint64_t{qRows} * rank)};
  Module head{"lm_head", kHidden, vocab, std::vector<float>(uint64_t{rank} * kHidden),
              std::vector<float>(uint64_t{vocab} * rank)};
  RawTensor qb{pefted(q.name) + ".lora_B.bias", "F32", {qRows}, {}};
  RawTensor hb{pefted(head.name) + ".lora_B.bias", "F32", {vocab}, {}};
  for (uint32_t i = 0; i < qRows; ++i) appendValue(qb.bytes, Dtype::F32, 4.0f);
  for (uint32_t i = 0; i < vocab; ++i) appendValue(hb.bytes, Dtype::F32, 3.0f);
  const auto dir = root.path() / "adapter";
  std::string config = adapterConfig(rank, 32, false);
  config.replace(config.find("\"lora_bias\": false"), std::strlen("\"lora_bias\": false"),
                 "\"lora_bias\": true");
  writeAdapter(dir, {q, head}, Dtype::F32, config, {qb, hb});
  const auto layout = model::loraAdapterLayout(dir);
  const auto targets = model::loraLayerTargetsFor(weights);
  const float multiplier = model::loraHeadBiasScale(weights.layout);
  const model::LoraPackingDevice device{
      [&](uint64_t size, const char *label) { return backend.allocateBuffer(size, metal::BufferStorage::Shared, label); },
      [&](metal::CommandGraph graph) { static_cast<void>(backend.submitCommandAsync(graph.command()).wait()); }};
  const model::SafetensorsCheckpoint checkpoint(dir);
  const auto prepared = model::prepareLoraAdapter(device, targets, weights.logitsProjection, checkpoint, layout,
                                                   false, {}, {}, multiplier);
  const auto *headUpdate = prepared.find(0, model::LoraProjection::Head);
  const auto *queryUpdate = prepared.find(0, model::LoraProjection::AttentionInput);
  test::require(headUpdate && queryUpdate, "Muse head bias adapter did not prepare both projections");
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  const std::vector<float> x(kHidden, 0.0f);
  const auto check = [&](Projection headProjection, Projection queryProjection, const char *which) {
    headProjection.destination = queryProjection.destination = FloatOutput::Float32;
    const Run h = run(backend, linear, Kind::Head, headProjection, x, {}, 1);
    const Run qResult = run(backend, linear, Kind::Head, queryProjection, x, {}, 1);
    test::require(h.intact && qResult.intact, "Muse head bias overwrote a guard");
    for (float value : h.y)
      test::require(std::abs(value - 6.0f * multiplier) < 1e-5f, which);
    for (uint32_t i = 0; i < qResult.y.size(); ++i)
      test::require(std::abs(qResult.y[i] - (i < qRows ? 8.0f : 0.0f)) < 1e-5f,
                    "Muse head multiplier incorrectly scaled or misplaced decoder bias");
  };
  Projection dynamicHead = weights.logitsProjection;
  Projection dynamicQuery = weights.layers[0].mixer.inputProjection;
  dynamicHead.lora = *headUpdate;
  dynamicQuery.lora = *queryUpdate;
  check(dynamicHead, dynamicQuery, "request Muse head bias missed logit multiplier");
  model::attachLoraAdapter(backend, weights, dir, layout);
  check(weights.logitsProjection, weights.layers[0].mixer.inputProjection,
        "startup Muse head bias missed logit multiplier");
  section("Muse head and decoder LoRA biases");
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
        for (const Projection *p : {&l.mixer.outputProjection, &l.ffn.gate, &l.ffn.up, &l.ffn.down})
          if (!p->lora || p->lora.slots != 1)
            fail(name + ": a projection of layer " + std::to_string(layer) + " holds no update");
      }
      for (const uint32_t layer : {1u, 2u})
        for (const Projection *p :
             {&m->weights().layers[layer].mixer.inputProjection, &m->weights().layers[layer].ffn.up})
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
      // A request with both gates must bind the attention gate and the FFN gate independently.
      {
        const MuseAdapter dual = randomMuseAdapter(*m, {0}, 16, 32, Dtype::F16, 0.7,
            {"self_attn.q_proj", "self_attn.gate_proj", "mlp.gate_proj"});
        const fs::path dir = at / "request-dual-gate";
        writeAdapter(dir, dual.modules, dual.dtype, adapterConfig(dual.rank, dual.alpha, false, "", dual.rankPattern()));
        const auto bindings = model::loraLayerTargetsFor(m->weights());
        const auto request = model::prepareLoraAdapter(backend, bindings, m->weights().logitsProjection, dir,
                                                        model::loraAdapterLayout(dir), false, {});
        const auto *input = request.find(0, model::LoraProjection::AttentionInput);
        const auto *gate = request.find(0, model::LoraProjection::Gate);
        if (!input || !gate) throw std::runtime_error("Muse request lost an attention or FFN gate");
        MuseProjections dynamic = base[0];
        dynamic.attention.lora = *input;
        dynamic.gate.lora = *gate;
        std::map<std::string, Tally> tally;
        std::vector<std::string> paths;
        checkMuseRows(backend, decode, *m, dual, 0, dynamic, base[0], 3, 0, name + " dual-gate request", tally, paths);
      }
      // An adapter of one module of the fused input moves that module's rows alone: q's, the gates' and k's.
      for (const char *only : {"self_attn.q_proj", "self_attn.gate_proj", "self_attn.k_proj"}) {
        auto one = makeMuse(backend, at / only, twoTypes);
        const MuseProjections plain = museProjections(*one, 0, false);
        const MuseAdapter single = randomMuseAdapter(*one, {0}, 16, 32, Dtype::F16, 0.7, {only});
        static_cast<void>(attachMuse(backend, *one, single, at / only / "lora", name + " " + only));
        const MuseProjections updated = museProjections(*one, 0, true);
        // Request preparation uses the same target bindings as startup, but retains its own version.
        const auto bindings = model::loraLayerTargetsFor(one->weights());
        const auto request = model::prepareLoraAdapter(backend, bindings, one->weights().logitsProjection,
                                                        at / only / "lora", model::loraAdapterLayout(at / only / "lora"),
                                                        false, {});
        const auto *requestInput = request.find(0, model::LoraProjection::AttentionInput);
        if (!requestInput) throw std::runtime_error("Muse request lost its attention input update");
        MuseProjections requestProjection = plain;
        requestProjection.attention.lora = *requestInput;
        std::map<std::string, Tally> requestTally;
        std::vector<std::string> requestPaths;
        checkMuseRows(backend, decode, *one, single, 0, requestProjection, plain, 3, 0,
                      name + " request " + only, requestTally, requestPaths, true);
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
  {
    auto layer = makeLayer(backend, Q80, false);
    auto t = targets(*layer);
    auto doraConfig = adapterConfig(16, 16, false);
    doraConfig.replace(doraConfig.find("\"use_dora\": false"), std::strlen("\"use_dora\": false"), "\"use_dora\": true");
    auto biasConfig = adapterConfig(16, 16, false);
    biasConfig.replace(biasConfig.find("\"lora_bias\": false"), std::strlen("\"lora_bias\": false"), "\"lora_bias\": true");
    Module q = randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 1, 0.5, Dtype::F32);
    RawTensor magnitude{pefted(q.name) + ".lora_magnitude_vector", "F32", {kQuery}, {}};
    for (uint32_t row = 0; row < kQuery; ++row) appendValue(magnitude.bytes, Dtype::F32, 1.0f);
    const auto doraDir = root.path() / "identity-dora", biasDir = root.path() / "identity-bias";
    writeAdapter(doraDir, {q}, Dtype::F32, doraConfig, {magnitude});
    const auto dora = model::prepareLoraAdapter(backend, t, layer->weights.logitsProjection, doraDir,
                                                model::loraAdapterLayout(doraDir), false, kGdnHeads);
    const auto *doraUpdate = dora.find(0, model::LoraProjection::AttentionInput);
    if (!doraUpdate) throw std::runtime_error("missing DoRA query update");
    const auto &doraSlot = doraUpdate->segments[0];
    RawTensor bias{pefted(q.name) + ".lora_B.bias", "F32", {kQuery}, {}};
    const auto *ratios = static_cast<const float *>(doraSlot.magnitudeRatio.contents());
    for (uint32_t row = 0; row < kQuery; ++row) appendValue(bias.bytes, Dtype::F32, ratios[row]);
    writeAdapter(biasDir, {q}, Dtype::F32, biasConfig, {bias});
    const auto additive = model::prepareLoraAdapter(backend, t, layer->weights.logitsProjection, biasDir,
                                                    model::loraAdapterLayout(biasDir), false, kGdnHeads);
    const auto *biasUpdate = additive.find(0, model::LoraProjection::AttentionInput);
    if (!biasUpdate) throw std::runtime_error("missing bias query update");
    const auto &biasSlot = biasUpdate->segments[0];
    if (std::memcmp(doraUpdate->a.plane0.contents(), biasUpdate->a.plane0.contents(), doraUpdate->a.plane0.sizeBytes()) ||
        std::memcmp(doraSlot.b.contents(), biasSlot.b.contents(), doraSlot.b.sizeBytes()) ||
        std::memcmp(doraSlot.magnitudeRatio.contents(), biasSlot.bias.contents(), doraSlot.magnitudeRatio.sizeBytes()))
      fail("bias and DoRA identity fixture has unequal packed payloads");
    if (dora.fingerprint() == additive.fingerprint() || dora.cacheKey() == additive.cacheKey())
      fail("equal packed bias and DoRA payloads share an identity");

    // The physical b|a segment has 32 rows, while its packed slot is tiled to 64.
    auto blocks = layer->gdnIn.blocks();
    blocks.segments[2].outputSize = 2 * kGdnHeads.valueHeads;
    Projection unpadded(kGdnQkv + kGdnZ + 2 * kGdnHeads.valueHeads, kHidden, std::move(blocks));
    t[1].gdnInput = &unpadded;
    std::vector<Module> parts;
    std::vector<RawTensor> magnitudes;
    for (const char *suffix : {"in_proj_b", "in_proj_a"}) {
      parts.push_back(randomModule(std::string("model.layers.1.linear_attn.") + suffix, kHidden,
                                   kGdnHeads.valueHeads, 16, 1, 0.5, Dtype::F32));
      RawTensor vector{pefted(parts.back().name) + ".lora_magnitude_vector", "F32", {kGdnHeads.valueHeads}, {}};
      for (uint32_t row = 0; row < kGdnHeads.valueHeads; ++row) appendValue(vector.bytes, Dtype::F32, 1.0f);
      magnitudes.push_back(std::move(vector));
    }
    const auto paddedDir = root.path() / "padded-dora";
    writeAdapter(paddedDir, parts, Dtype::F32, doraConfig, magnitudes);
    const auto padded = model::prepareLoraAdapter(backend, t, layer->weights.logitsProjection, paddedDir,
                                                  model::loraAdapterLayout(paddedDir), false, kGdnHeads);
    const auto *gdn = padded.find(1, model::LoraProjection::GdnInput);
    if (!gdn || gdn->segments[2].magnitudeRatio.sizeBytes() != kGdnBa * sizeof(float))
      fail("DoRA did not retain the padded slot for the shorter physical segment");

    // A zero adapted base row is invalid even when only physical rows are checked.
    const auto &base = layer->attention.blocks();
    std::memset(base.segments[0].plane0.contents(), 0, base.segments[0].plane0.sizeBytes());
    std::fill(q.a.begin(), q.a.end(), 0.0f);
    std::fill(q.b.begin(), q.b.end(), 0.0f);
    const auto invalidDir = root.path() / "zero-norm-dora";
    writeAdapter(invalidDir, {q}, Dtype::F32, doraConfig, {magnitude});
    try {
      static_cast<void>(model::prepareLoraAdapter(backend, t, layer->weights.logitsProjection, invalidDir,
                                                  model::loraAdapterLayout(invalidDir), false, kGdnHeads));
      fail("DoRA accepted a zero adapted weight norm");
    } catch (const std::exception &e) {
      if (std::string(e.what()).find("zero or non-finite adapted weight norm") == std::string::npos)
        fail(std::string("zero DoRA norm rejected for the wrong reason: ") + e.what());
    }
  }
  for (const std::string prefix : {"layers.", "model.layers.", "model.language_model.layers."}) {
    const fs::path dir = root.path() / std::to_string(case_++);
    writeAdapter(dir, {randomModule(prefix + "0.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32)},
                 Dtype::F32, adapterConfig(16, 32, false));
    if (!model::loraAdapterBytes(dir, layout, layerShapes())) fail("no weights for " + prefix);
  }
  {
    const fs::path dir = root.path() / "selectors";
    auto config = adapterConfig(16, 32, false);
    const auto begin = config.find("\"target_modules\": [");
    const auto end = config.find(']', begin);
    config.replace(begin, end - begin + 1, "\"target_modules\": [\"q_proj\"]");
    writeAdapter(dir, {randomModule("lm_head", kHidden, kVocabulary, 16, 2, 0.5, Dtype::F32)},
                 Dtype::F32, config);
    auto selected = model::loraAdapterLayout(dir);
    rejects(dir, selected, layerShapes(), "target_modules", "an undeclared lm_head");
    selected.targetModules = {"lm_head", "q_proj"};
    if (!model::loraAdapterBytes(dir, selected, layerShapes())) fail("selected lm_head has no weights");
    const model::SafetensorsCheckpoint checkpoint(dir);
    const auto fingerprint = model::loraAdapterSourceFingerprint(checkpoint, selected);
    selected.targetModules = {"head"};
    rejects(dir, selected, layerShapes(), "target_modules", "a non-dotted suffix");
    if (fingerprint == model::loraAdapterSourceFingerprint(checkpoint, selected))
      fail("target_modules did not change adapter fingerprint");
    selected.targetModulesKind = model::LoraAdapterLayout::TargetModules::AllLinear;
    rejects(dir, selected, layerShapes(), "target_modules", "all-linear selecting the output head");
    writeAdapter(dir, {randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32)},
                 Dtype::F32, adapterConfig(16, 32, false));
    if (!model::loraAdapterBytes(dir, selected, layerShapes())) fail("all-linear omitted q_proj");
    selected.targetModulesKind = model::LoraAdapterLayout::TargetModules::List;
    selected.targetModules = {"self_attn.q_proj", "v_proj"};
    if (!model::loraAdapterBytes(dir, selected, layerShapes())) fail("dotted suffix selector omitted q_proj");
    config.replace(begin, std::string("\"target_modules\": [\"q_proj\"]").size(),
                   R"lora("target_modules": "(?!.*lm_head).*self_attn\\.(?:q_proj|v_proj)")lora");
    writeAdapter(dir, {randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32)},
                 Dtype::F32, config);
    selected = model::loraAdapterLayout(dir);
    if (!model::loraAdapterBytes(dir, selected, layerShapes())) fail("regex selector omitted q_proj");
    writeAdapter(dir, {randomModule("lm_head", kHidden, kVocabulary, 16, 2, 0.5, Dtype::F32)},
                 Dtype::F32, config);
    rejects(dir, selected, layerShapes(), "target_modules", "regex selector admitting lm_head");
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
      "missing lora_embedding_B", "an incomplete embedding update");
  raw({"base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight", "I8", {16, kHidden},
       std::vector<uint8_t>(16 * kHidden)},
      "v_proj", "an int8 A");
  raw({"base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight", "F32", {8, kHidden},
       std::vector<uint8_t>(8 * kHidden * 4)},
      "k_proj", "an A of another rank");
  {  // PEFT bias=all must include every trained recurrent offset, exactly once.
    auto shapes = layerShapes();
    shapes.layers[0].gdnAlpha = {16, kHidden};
    auto trained = layout;
    trained.baseBias = model::LoraAdapterLayout::BaseBias::All;
    const fs::path dir = root.path() / std::to_string(case_++);
    const auto q = randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32);
    writeAdapter(dir, {q}, Dtype::F32, adapterConfig(16, 32, false));
    rejects(dir, trained, shapes, "dt_bias", "an omitted trained recurrent bias");
    for (auto &layer : shapes.layers) layer.gdnAlpha = {};
    shapes.layers[0].gdnAlpha = {16, kHidden};
    const auto plainBytes = model::loraAdapterBytes(dir, layout, shapes);
    writeAdapter(dir, {q}, Dtype::F32, adapterConfig(16, 32, false),
                 {{"base_model.model.model.layers.0.linear_attn.dt_bias", "F32", {16}, std::vector<uint8_t>(64)}});
    test::require(model::loraAdapterBytes(dir, trained, shapes) == plainBytes + 64, "trained offset not admitted");
    rejects(dir, layout, shapes, "dt_bias", "a bias saved without bias=all");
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
  {
    Module nan = randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32);
    std::fill(nan.a.begin(), nan.a.end(), 0.f);
    nan.b.back() = std::nanf("");
    attached(nan, "not finite", "a NaN in a later B chunk with zero A", true);
    std::fill(nan.b.begin(), nan.b.end(), 0.f);
    nan.a.back() = std::nanf("");
    attached(nan, "not finite", "a NaN in a later A chunk with zero B", true);
  }
  // The valid query is packed before the later FFN's nonfinite factor is read.
  {
    auto layer = makeLayer(backend, Q80, false);
    const auto t = targets(*layer);
    const auto initial = root.path() / std::to_string(case_++);
    const auto invalid = root.path() / std::to_string(case_++);
    Module query = randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 2, 0.5, Dtype::F32);
    std::fill(query.a.begin(), query.a.end(), 0.0f);
    std::fill(query.b.begin(), query.b.end(), 0.0f);
    query.a[0] = 1.0f;
    query.b[0] = 4.0f;
    writeAdapter(initial, {query}, Dtype::F32, adapterConfig(16, 32, false));
    model::attachLoraAdapter(backend, t, initial, layout, layer->weights, false, kGdnHeads);
    const Linear decode(backend.capabilities(), Int8Activations::Off, StepKind::Decode);
    std::vector<float> input(kHidden);
    input[0] = 1.0f;
    const auto output = [&] { return run(backend, decode, Kind::Plain, layer->attention, input, {}, 1).y; };
    const auto before = output();
    const auto fingerprint = layer->weights.manifestFingerprintSha256;
    const auto accounted = layer->weights.actualAllocatedBytes;
    const auto allocated = backend.memoryStats().allocatedBytes;
    Module down = randomModule("model.layers.0.mlp.down_proj", kFfn, kHidden, 16, 2, 0.5, Dtype::F32);
    down.b[0] = std::nanf("");
    query.b[0] = -4.0f;
    writeAdapter(invalid, {query, down}, Dtype::F32, adapterConfig(16, 32, false));
    try {
      model::attachLoraAdapter(backend, t, invalid, layout, layer->weights, false, kGdnHeads);
      fail("an adapter with a nonfinite later projection was accepted");
    } catch (const std::exception &e) {
      if (std::string(e.what()).find("not finite") == std::string::npos)
        fail(std::string("the later projection was rejected for the wrong reason: ") + e.what());
      if (before != output() || fingerprint != layer->weights.manifestFingerprintSha256 ||
          accounted != layer->weights.actualAllocatedBytes || allocated != backend.memoryStats().allocatedBytes)
        fail("rejected preparation changed the previously attached adapter or retained its allocation");
    }
  }
  // A GDN's b and a: of an attention layer, and of the rows of both.
  attached(randomModule("model.layers.0.linear_attn.in_proj_b", kHidden, kGdnHeads.valueHeads, 16, 2, 0.5, Dtype::F32),
           "in_proj_b", "a GDN's b of an attention layer");
  attached(randomModule("model.layers.1.linear_attn.in_proj_a", kHidden, 2 * kGdnHeads.valueHeads, 16, 2, 0.5,
                        Dtype::F32),
           "in_proj_a", "a GDN's a of the rows of b and a");
  // rank_pattern: a module whose tensors are not of the rank its first matching key gives.
  {
    model::LoraAdapterLayout eight(16, 2.0f);
    eight.rankPattern = {{"v_proj", 8}};
    attached(randomModule("model.layers.0.self_attn.v_proj", kHidden, kKv, 16, 2, 0.5, Dtype::F32), "rank 8",
             "a module not of its rank_pattern's rank", false, R"({"v_proj": 8})", eight);
    model::LoraAdapterLayout both(16, 2.0f);
    both.rankPattern = {{"self_attn.v_proj", 8}, {"v_proj", 16}};
    attached(randomModule("model.layers.0.self_attn.v_proj", kHidden, kKv, 16, 2, 0.5, Dtype::F32), "rank 8",
             "first of two matching rank_pattern keys", false, R"({"self_attn.v_proj": 8, "v_proj": 16})", both);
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

// The memory plan of a start with an adapter of every module its layers take, against one without.
void plan(const char *metallib) {
  {
    MetalBackend backend(metallib);
    const test::TemporaryDirectory root("splash-routed-dora-geometry");
    const Module expert{"model.language_model.layers.0.mlp.experts.1.gate_proj", 2, 2, {2, 3}, {4, 5}};
    RawTensor magnitude{pefted(expert.name) + ".lora_magnitude_vector.weight", "F32", {2}, {}};
    appendValue(magnitude.bytes, Dtype::F32, 1);
    appendValue(magnitude.bytes, Dtype::F32, 2);
    writeAdapter(root.path(), {expert}, Dtype::F32, "{}", {magnitude});
    const model::SafetensorsCheckpoint checkpoint(root.path());
    model::LoraAdapterLayout layout(1, 2.0f);
    layout.useDora = true;
    const std::array<model::RoutedLoraShape, 1> shapes{{{3, 2, 2}}};
    const auto routed = model::planRoutedLora(checkpoint, layout, shapes, {});
    BlockMoeWeights moe;
    moe.slots = 3;
    moe.gate.routed.inputSize = 2;
    moe.gate.routed.outputSize = 6;
    const std::array<model::LoraLayerTargets, 1> targets{{{.moe = &moe}}};
    model::LoraPackingDevice device{
        [&](uint64_t size, const char *label) {
          return backend.allocateBuffer(size, metal::BufferStorage::Shared, label);
        },
        [&](metal::CommandGraph) { throw std::runtime_error("geometry submitted DoRA normalization"); },
        nullptr, true};
    const auto geometry = routed.pack(device, targets);
    if (geometry[0].projectionMask != 1 || geometry[0].maxRank != 1)
      fail("routed DoRA geometry lost its expert update");
    device.geometryOnly = false;
    bool rejected = false;
    try { static_cast<void>(routed.pack(device, targets)); }
    catch (const std::exception &) { rejected = true; }
    if (!rejected) fail("resident routed DoRA accepted inaccessible base scales");
  }
  {
    MetalBackend backend(metallib);
    const test::TemporaryDirectory root("splash-dense-dora-geometry");
    auto layer = makeLayer(backend, Q80, false);
    auto layerTargets = targets(*layer);
    const Module query = randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 1, 0.5, Dtype::F32);
    RawTensor magnitude{pefted(query.name) + ".lora_magnitude_vector", "F32", {kQuery}, {}};
    for (uint32_t i = 0; i < kQuery; ++i) appendValue(magnitude.bytes, Dtype::F32, 1);
    writeAdapter(root.path(), {query}, Dtype::F32, "{}", {magnitude});
    const model::SafetensorsCheckpoint checkpoint(root.path());
    model::LoraAdapterLayout layout(16, 1.0f);
    layout.useDora = true;
    uint32_t submissions = 0, allocations = 0;
    model::LoraPackingDevice device{
        [&](uint64_t size, const char *label) {
          ++allocations;
          return backend.allocateBuffer(size, metal::BufferStorage::Shared, label);
        },
        [&](metal::CommandGraph graph) {
          ++submissions;
          static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
        },
        nullptr, true};
    const auto geometry = model::prepareLoraAdapter(device, layerTargets, layer->weights.logitsProjection,
                                                     checkpoint, layout, false, kGdnHeads, {});
    if (submissions || allocations || !geometry.find(0, model::LoraProjection::AttentionInput) ||
        geometry.find(0, model::LoraProjection::AttentionInput)->values() != GGUF_STAGED_STEP ||
        geometry.bytes() != model::loraAdapterBytes(checkpoint, layout,
            model::loraTargetShapes(layerTargets, layer->weights.logitsProjection, false, kGdnHeads)))
      fail("dense DoRA geometry allocated, submitted work, or lost its update or byte accounting");
    device.geometryOnly = false;
    const auto resident = model::prepareLoraAdapter(device, layerTargets, layer->weights.logitsProjection,
                                                     checkpoint, layout, false, kGdnHeads, {});
    const auto *update = resident.find(0, model::LoraProjection::AttentionInput);
    if (submissions != 1 || !update ||
        !std::isfinite(static_cast<const float *>(update->segments[0].magnitudeRatio.contents())[0]))
      fail("resident dense DoRA did not normalize its weights");
  }
  {
    MetalBackend backend(metallib);
    const test::TemporaryDirectory root("splash-saved-geometry");
    auto layer = makeLayer(backend, Q80, false);
    auto layerTargets = targets(*layer);
    RawTensor head{"base_model.model.lm_head.modules_to_save.default.weight", "F32",
                   {kVocabulary, kHidden}, std::vector<uint8_t>(uint64_t{kVocabulary} * kHidden * 4)};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(head.bytes.data(), &nan, sizeof(nan));
    RawTensor query{pefted("model.layers.0.self_attn.q_proj") + ".modules_to_save.default.weight", "BF16",
                    {kQuery, kHidden}, std::vector<uint8_t>(uint64_t{kQuery} * kHidden * 2)};
    RawTensor embedding{"base_model.model.model.embed_tokens.modules_to_save.default.weight", "BF16",
                        {kVocabulary, kHidden}, std::vector<uint8_t>(uint64_t{kVocabulary} * kHidden * 2)};
    writeAdapter(root.path(), {}, Dtype::F32, "{}", {head, query, embedding});
    const model::SafetensorsCheckpoint checkpoint(root.path());
    model::LoraAdapterLayout layout(16, 1.0f);
    layout.modulesToSave = {"lm_head", "q_proj", "embed_tokens"};
    uint32_t allocations = 0;
    model::LoraPackingDevice device{
        [&](uint64_t size, const char *label) {
          ++allocations;
          return backend.allocateBuffer(size, metal::BufferStorage::Shared, label);
        }, {}, nullptr, true};
    const auto geometry = model::prepareLoraAdapter(device, layerTargets, layer->weights.logitsProjection,
                                                     checkpoint, layout, false, kGdnHeads, {});
    if (allocations || !geometry.savedHead() ||
        geometry.savedHead()->shape().outputSize != kVocabulary ||
        !geometry.findReplacement(0, model::LoraProjection::AttentionInput) ||
        geometry.bytes() != model::loraAdapterBytes(checkpoint, layout,
            model::loraTargetShapes(layerTargets, layer->weights.logitsProjection, false, kGdnHeads)))
      fail("saved module geometry allocated or lost projection geometry or byte accounting");
    device.geometryOnly = false;
    bool rejected = false;
    try {
      static_cast<void>(model::prepareLoraAdapter(device, layerTargets, layer->weights.logitsProjection,
                                                   checkpoint, layout, false, kGdnHeads, {}));
    } catch (const std::exception &error) {
      rejected = std::string_view(error.what()).find("non-finite") != std::string_view::npos;
    }
    if (!rejected || allocations != 2) fail("resident saved module did not validate its non-finite weight");
  }
  {
    MetalBackend backend(metallib);
    const test::TemporaryDirectory root("splash-zero-geometry");
    auto layer = makeLayer(backend, Q80, false);
    auto layerTargets = targets(*layer);
    for (int kind = 0; kind < 4; ++kind) {
      Module query = randomModule("model.layers.0.self_attn.q_proj", kHidden, kQuery, 16, 1, 0.5, Dtype::F32);
      if (kind == 0 || kind == 3) std::fill(query.b.begin(), query.b.end(), 0.f);
      if (kind == 1) std::fill(query.a.begin(), query.a.end(), 0.f);
      std::vector<RawTensor> raw;
      model::LoraAdapterLayout layout(16, 1.0f);
      if (kind == 3) {
        layout.loraBias = true;
        RawTensor bias{pefted(query.name) + ".lora_B.bias", "F32", {kQuery}, {}};
        for (uint32_t i = 0; i < kQuery; ++i) appendValue(bias.bytes, Dtype::F32, i == 0 ? 1.f : 0.f);
        raw.push_back(std::move(bias));
      }
      const auto path = root.path() / std::to_string(kind);
      writeAdapter(path, {query}, Dtype::F32, "{}", raw);
      const model::SafetensorsCheckpoint checkpoint(path);
      uint32_t allocations = 0;
      model::LoraPackingDevice device{
          [&](uint64_t size, const char *label) {
            ++allocations;
            return backend.allocateBuffer(size, metal::BufferStorage::Shared, label);
          }, {}, nullptr, true};
      const auto geometry = model::prepareLoraAdapter(device, layerTargets, layer->weights.logitsProjection,
                                                      checkpoint, layout, false, kGdnHeads, {});
      if (allocations || bool(geometry.find(0, model::LoraProjection::AttentionInput)) != (kind >= 2))
        fail("zero-factor geometry allocated or misclassified the query update");
      device.geometryOnly = false;
      const auto resident = model::prepareLoraAdapter(device, layerTargets, layer->weights.logitsProjection,
                                                      checkpoint, layout, false, kGdnHeads, {});
      if (bool(geometry.find(0, model::LoraProjection::AttentionInput)) !=
          bool(resident.find(0, model::LoraProjection::AttentionInput)))
        fail("zero-factor geometry disagrees with the resident query update");
    }
  }
  struct Start {
    engine::EngineMemoryBreakdown budget;
    engine::MemoryAuditResult audit;
    uint64_t planned = 0;
    std::vector<float> scores;
  };
  // Mode 0 is plain, 1 is LoRA, 2 and 3 exercise Qwen DoRA, 4 is a zero-B projection.
  const auto start = [&](bool muse, int mode, bool moe = false) {
    const bool lora = mode != 0;
    const test::TemporaryDirectory root(lora ? "splash-lora-plan" : "splash-plan");
    engine::RuntimeResourcesConfig config =
        moe ? test::moeConfig(metallib, root.path())
             : muse ? test::museGlimmerConfig(metallib, root.path())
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
      if (mode == 1 && muse) {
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
      } else if (mode == 1) {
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
      auto adapter = adapterConfig(16, 32, false, "", R"({"up_proj": 48})");
      adapter.replace(adapter.find("synthetic"), std::strlen("synthetic"), config.model.name);
      std::vector<RawTensor> raw;
      if (mode == 4 && moe) {
        const auto &t = std::get<model::Qwen3_6MoeLayout>(config.model.target);
        add("model.language_model.layers.0.mlp.experts.1.down_proj", t.expertIntermediateSize, t.hiddenSize);
        std::fill(modules.back().b.begin(), modules.back().b.end(), 0.f);
      } else if (mode == 4) {
        const auto &t = std::get<model::Qwen3_8Layout>(config.model.target);
        uint32_t layer = 0;
        while (layer < t.layers && !t.isFullAttentionLayer(layer)) ++layer;
        if (layer == t.layers) throw std::runtime_error("zero q_proj fixture needs a full attention layer");
        add("model.layers." + std::to_string(layer) + ".self_attn.q_proj", t.hiddenSize,
            t.attentionWidth * (t.attentionGate ? 2 : 1));
        std::fill(modules.back().b.begin(), modules.back().b.end(), 0.f);
      }
      if (mode == 2 || mode == 3) {
        const auto &t = std::get<model::Qwen3_8Layout>(config.model.target);
        const uint32_t h = t.hiddenSize, q = t.attentionWidth * (t.attentionGate ? 2 : 1);
        adapter.replace(adapter.find("\"use_dora\": false"), std::strlen("\"use_dora\": false"), "\"use_dora\": true");
        if (mode == 2) {
          uint32_t layer = 0;
          while (layer < t.layers && !t.isFullAttentionLayer(layer)) ++layer;
          if (layer == t.layers) throw std::runtime_error("DoRA plan fixture needs a full attention layer");
          add("model.layers." + std::to_string(layer) + ".self_attn.q_proj", h, q);
          RawTensor magnitude{pefted(modules.back().name) + ".lora_magnitude_vector", "F32", {q}, {}};
          for (uint32_t i = 0; i < q; ++i) appendValue(magnitude.bytes, Dtype::F32, 1.0f);
          raw.push_back(std::move(magnitude));
        } else {
          const std::string oldTargets = "\"target_modules\": [";
          adapter.insert(adapter.find(oldTargets) + oldTargets.size(), "\"embed_tokens\",");
          const std::string name = "base_model.model.model.embed_tokens";
          raw.push_back({name + ".lora_embedding_A", "F32", {16, t.vocabularySize}, {}});
          raw.push_back({name + ".lora_embedding_B", "F32", {h, 16}, {}});
          raw.push_back({name + ".lora_magnitude_vector", "F32", {h}, {}});
          for (uint32_t i = 0; i < 16 * t.vocabularySize; ++i) appendValue(raw[0].bytes, Dtype::F32, 0.01f);
          for (uint32_t i = 0; i < h * 16; ++i) appendValue(raw[1].bytes, Dtype::F32, 0.01f);
          for (uint32_t i = 0; i < h; ++i) appendValue(raw[2].bytes, Dtype::F32, 1.0f);
        }
      }
      writeAdapter(root.path() / "lora", modules, Dtype::BF16, adapter, raw);
      config.model.lora = model::checkRequestAdapter(config.model, root.path() / "lora");
      result.planned =
          model::loraAdapterBytes(root.path() / "lora", *config.model.lora, std::visit([](const auto &target) { return model::loraTargetShapes(target); }, config.model.target));
    }
    engine::RuntimeBootstrapConfig bootstrap;
    bootstrap.resources = config;
    std::vector<uint8_t> output;
    std::unique_ptr<engine::ServingRuntime> runtime;
    static_cast<void>(test::capturedStderr([&] {
      runtime = engine::ServingRuntime::start(bootstrap, [&](std::span<const uint8_t> bytes) {
        output.insert(output.end(), bytes.begin(), bytes.end());
      }, [] { return 0.0; });
      runtime->announceReady();
    }));
    if (!muse && (mode == 0 || mode == 4)) {
      protocol::RequestFrame request;
      request.requestId = 1;
      request.absoluteDeadlineUnixMicros = UINT64_MAX;
      request.remainingDeadlineMicros = 600'000'000;
      request.promptTokens.assign(32, 1);
      request.scoreTokens = {2, 3};
      auto &loop = runtime->nativeLoop();
      test::require(loop.receive(protocol::peer::serialize(request)), "zero startup request was refused");
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
      while (result.scores.empty()) {
        for (const auto &event : protocol::peer::decodeEvents(output)) {
          if (const auto *error = std::get_if<protocol::ErrorEvent>(&event))
            throw std::runtime_error("zero startup request failed: " + error->message);
          if (const auto *done = std::get_if<protocol::DoneEvent>(&event); done && done->requestId == 1) {
            test::require(done->optionLogits.size() == 2, "zero startup score response lost its logits");
            result.scores = done->optionLogits;
          }
        }
        if (!result.scores.empty()) break;
        test::require(std::chrono::steady_clock::now() < deadline, "zero startup request timed out");
        static_cast<void>(loop.tick());
        test::require(loop.engineHealthy(), loop.engineFailure());
        std::this_thread::yield();
      }
    }
    engine::RuntimeResources &resources = runtime->resources();
    result.budget = resources.memoryPlan().breakdown();
    result.audit = engine::auditActualMemory(
        resources.memoryPlan(), resources.actualMemoryReport(runtime->modelRuntime().actualRuntimeMemory()));
    return result;
  };
  for (const bool muse : {false, true}) {
    const std::string model = muse ? "Muse Glimmer " : "";
    try {
      const Start without = start(muse, 0), with = start(muse, 1);
      if (!muse) {
        const Start denseDora = start(false, 2), embeddingDora = start(false, 3), zeroQuery = start(false, 4);
        if (!denseDora.audit.valid || !embeddingDora.audit.valid || !denseDora.planned || !embeddingDora.planned)
          fail("DoRA starts did not plan and account for their adapter weights");
        if (!zeroQuery.audit.valid || without.scores.size() != 2 || zeroQuery.scores != without.scores)
          fail("zero q_proj startup did not match base scores or its memory audit");
        const Start baseMoe = start(false, 0, true), zeroExpert = start(false, 4, true);
        if (!zeroExpert.audit.valid || baseMoe.scores.size() != 2 || zeroExpert.scores != baseMoe.scores)
          fail("zero routed down_proj startup did not match base scores or its memory audit");
      }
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
  // An adapter that does not fit the target is refused whole by the start's sizing, naming its module: another layer,
  // another kind of layer, other inputs.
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
  // A looped Qwen4's weight layers attach updates, not its applications: a layer past them is refused.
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
  section("the memory plan counts the adapter and its scratch; a misfit refuses the start before the weights load");
}

// Drive the production native loop and Metal runtime, not a stand-in model.
// A nonzero embedding and norms make both head and internal FFN updates
// observable with otherwise zero base projections.
void live(const char *metallib) {
  const test::TemporaryDirectory root("splash-lora-live");
  auto config = test::loadableConfig(metallib, root.path(), "lora-live");
  const auto &layout = std::get<model::Qwen3_8Layout>(config.model.target);
  auto tensors = test::mlxTargetTensors(layout, [](const std::string &) { return std::pair{4u, 64u}; });
  for (auto &tensor : tensors) {
    if (tensor.name == "language_model.model.embed_tokens.biases" ||
        tensor.name == "language_model.model.norm.weight" ||
        tensor.name.ends_with(".post_attention_layernorm.weight")) {
      uint64_t count = 1;
      for (uint64_t dimension : tensor.shape) count *= dimension;
      tensor.data.resize(count * 2);
      for (uint64_t i = 0; i < count; ++i) {
        tensor.data[2 * i] = 0;
        tensor.data[2 * i + 1] = 0x3f; // BF16 0.5
      }
    }
  }
  test::writeSyntheticShard(root.path() / "target" / "model.safetensors", tensors);

  auto configJson = adapterConfig(16, 16, false);
  configJson.replace(configJson.find("\"synthetic\""), std::strlen("\"synthetic\""), "\"lora-live\"");
  const auto targets = configJson.find("\"q_proj\"");
  const auto project = [](std::string name, uint32_t in, uint32_t out, float coefficient) {
    Module module{std::move(name), in, out, std::vector<float>(16ull * in), std::vector<float>(16ull * out)};
    module.a[0] = 1;
    module.b[0] = coefficient;
    return module;
  };
  for (int version = 0; version < 2; ++version) {
    Module head{"lm_head", layout.hiddenSize, layout.vocabularySize,
                std::vector<float>(16ull * layout.hiddenSize),
                std::vector<float>(16ull * layout.vocabularySize)};
    head.a[0] = 1;
    head.b[(version ? 3 : 2) * 16] = 1;
    std::vector<Module> modules{std::move(head)};
    std::string versionConfig = configJson;
    if (version) {
      const std::string_view setting = "\"modules_to_save\": null";
      versionConfig.replace(versionConfig.find(setting), setting.size(), "\"modules_to_save\": [\"lm_head\"]");
      RawTensor saved{"base_model.model.lm_head.weight", "BF16", {layout.vocabularySize, layout.hiddenSize},
                      std::vector<uint8_t>(uint64_t{layout.vocabularySize} * layout.hiddenSize * 2)};
      saved.bytes[uint64_t{3} * layout.hiddenSize * 2 + 1] = 0x3f;
      saved.bytes[uint64_t{3} * layout.hiddenSize * 2] = 0x80; // BF16 1.0
      writeAdapter(root.path() / "v2", {}, Dtype::F32, versionConfig, {std::move(saved)});
    } else {
      versionConfig.replace(targets, std::strlen("\"q_proj\""), "\"lm_head\", \"gate_proj\", \"up_proj\", \"down_proj\"");
      const std::string layer = "model.language_model.layers.0.mlp.";
      modules.push_back(project(layer + "gate_proj", layout.hiddenSize, layout.intermediateSize, 1));
      modules.push_back(project(layer + "up_proj", layout.hiddenSize, layout.intermediateSize, 1));
      modules.push_back(project(layer + "down_proj", layout.intermediateSize, layout.hiddenSize, 8));
      writeAdapter(root.path() / "v1", modules, Dtype::F32, versionConfig);
      versionConfig.insert(versionConfig.size() - 1, ",\"alora_invocation_tokens\":[4,5]");
      writeAdapter(root.path() / "activated", modules, Dtype::F32, versionConfig);
    }
  }

  {
    std::string doraConfig = configJson;
    doraConfig.replace(targets, std::strlen("\"q_proj\""), "\"lm_head\"");
    doraConfig.replace(doraConfig.find("\"use_dora\": false"), std::strlen("\"use_dora\": false"), "\"use_dora\": true");
    Module head{"lm_head", layout.hiddenSize, layout.vocabularySize, std::vector<float>(16ull * layout.hiddenSize),
                std::vector<float>(16ull * layout.vocabularySize)};
    head.a[0] = 1;
    RawTensor magnitude{"base_model.model.lm_head.lora_magnitude_vector", "F32", {layout.vocabularySize}, {}};
    for (uint32_t row = 0; row < layout.vocabularySize; ++row) {
      head.b[16ull * row] = 1;
      appendValue(magnitude.bytes, Dtype::F32, row == 2 ? 3.0f : 1.0f);
    }
    writeAdapter(root.path() / "dora", {std::move(head)}, Dtype::F32, doraConfig, {std::move(magnitude)});
  }

  engine::RuntimeBootstrapConfig bootstrap;
  bootstrap.resources = config;
  // The documented benchmark mode verifies every draft row, without
  // measuring the adaptive verify budget.
  bootstrap.resources.verifyRows = model::VerifyRows::All;
  std::vector<uint8_t> output;
  auto runtime = engine::ServingRuntime::start(
      bootstrap, [&](std::span<const uint8_t> bytes) { output.insert(output.end(), bytes.begin(), bytes.end()); },
      [] { return 0.0; });
  runtime->announceReady();
  auto &loop = runtime->nativeLoop();
  const auto prefillBytes = [&] { return runtime->modelRuntime().actualRuntimeMemory().sharedPrefillActualAllocatedBytes; };
  const uint64_t basePrefill = prefillBytes();
  auto send = [&](const protocol::ClientMessage &message) {
    test::require(loop.receive(protocol::peer::serialize(message)), "live adapter frame closed the native loop");
  };
  auto command = [&](uint64_t id, protocol::AdapterCommandKind operation, const std::string &path = {},
                     uint64_t lease = 0, const std::string &name = "test") {
    const auto expiry = operation == protocol::AdapterCommandKind::Pin ? engine::systemUnixMicros() + 600'000'000 : 0;
    send(protocol::AdapterCommandFrame{id, operation, operation == protocol::AdapterCommandKind::Release ? "" : name,
                                       path, lease, expiry, engine::systemUnixMicros() + 15'000'000});
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    for (;;) {
      for (const auto &event : protocol::peer::decodeEvents(output))
        if (const auto *reply = std::get_if<protocol::StatusJsonEvent>(&event); reply && reply->correlationId == id) {
          test::require(reply->json.find("\"error\"") == std::string::npos, "adapter command failed: " + reply->json);
          return;
        }
      test::require(std::chrono::steady_clock::now() < deadline, "adapter command did not answer");
      static_cast<void>(loop.tick());
      test::require(loop.engineHealthy(), loop.engineFailure());
      std::this_thread::yield();
    }
  };
  auto submit = [&](uint64_t id, const std::string &adapter, uint64_t lease = 0, bool invoke = false) {
    protocol::RequestFrame request;
    request.requestId = id;
    request.absoluteDeadlineUnixMicros = UINT64_MAX;
    request.remainingDeadlineMicros = 600'000'000;
    request.promptTokens.assign(256, 1);
    if (invoke) {
      request.promptTokens[253] = 4;
      request.promptTokens[254] = 5;
    }
    request.scoreTokens = {2, 3};
    request.adapter = adapter;
    request.adapterLease = lease;
    send(request);
  };
  auto finish = [&](uint64_t id) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    for (;;) {
      for (const auto &event : protocol::peer::decodeEvents(output)) {
        if (const auto *error = std::get_if<protocol::ErrorEvent>(&event))
          throw std::runtime_error("live adapter request failed: " + error->message);
        if (const auto *done = std::get_if<protocol::DoneEvent>(&event); done && done->requestId == id) {
          test::require(done->optionLogits.size() == 2, "score response lost its logits");
          return done->optionLogits[0] - done->optionLogits[1];
        }
      }
      test::require(std::chrono::steady_clock::now() < deadline, "live adapter request timed out");
      static_cast<void>(loop.tick());
      test::require(loop.engineHealthy(), "live adapter engine became unhealthy: " + loop.engineFailure());
      std::this_thread::yield();
    }
  };

  command(90, protocol::AdapterCommandKind::Register, (root.path() / "v1").string());
  submit(80, "test");
  const float workspaceResidentScore = finish(80);
  {
    auto &target = runtime->modelRuntime();
    auto &backend = runtime->resources().backend();
    uint64_t now = 1;
    bool staged = false, cancelAfterPrepare = false;
    model::AdapterRegistry registry(
        [&](const auto &path, const auto &reuse, const model::AdapterOwner &owner) {
          auto tracked = owner;
          tracked.stage = [&](std::unique_ptr<model::AdapterOwner::Commit> commit) {
            staged = true;
            owner.stage(std::move(commit));
          };
          auto version = target.prepareRequestAdapter(path, metal::admittedWithin, reuse, true, tracked);
          if (cancelAfterPrepare) throw std::runtime_error("cancelled after workspace preparation");
          return version;
        },
        [&] { target.releaseAdapterWorkspace(); }, {}, [&] { return now; }, 4);
    const auto accept = [](const model::AdapterRegistry::Metadata &) {};
    const auto drive = [&](const model::AdapterRegistry::Accept &check) {
      bool failed = false;
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
      while (registry.preparing()) {
        try {
          static_cast<void>(registry.poll(true, check));
        } catch (const std::exception &) {
          failed = true;
        }
        test::require(std::chrono::steady_clock::now() < deadline, "workspace registration timed out");
        std::this_thread::yield();
      }
      return failed;
    };
    registry.start("resident", root.path() / "v1", 10, {});
    test::require(!drive(accept), "resident adapter registration failed");
    const auto resident = registry.select("resident", 0).adapter;
    const uint64_t committed = prefillBytes();
    for (int failure = 0; failure != 3; ++failure) {
      const uint64_t held = backend.memoryStats().allocatedBytes;
      now = 1;
      staged = false;
      cancelAfterPrepare = failure == 2;
      bool observedProvisional = false;
      registry.start("resident", root.path() / "v2", 10, {});
      const bool failed = drive([&](const model::AdapterRegistry::Metadata &) {
        observedProvisional = staged && prefillBytes() == committed && backend.memoryStats().allocatedBytes > held;
        if (failure == 0) throw std::runtime_error("metadata rejected");
        if (failure == 1) now = 10;
      });
      test::require(failed && staged && (failure == 2 || observedProvisional),
                    "replacement did not fail with provisional workspace");
      test::require(registry.select("resident", 0).adapter == resident,
                    "failed replacement changed the resident adapter");
      test::require(prefillBytes() == committed && backend.memoryStats().allocatedBytes == held,
                    "failed replacement retained provisional workspace");
      submit(81 + failure, "test");
      test::require(std::abs(finish(81 + failure) - workspaceResidentScore) < 0.01f,
                    "failed replacement made the resident adapter unusable");
    }
    now = 1;
    staged = false;
    cancelAfterPrepare = false;
    registry.start("resident", root.path() / "v2", 10, {});
    test::require(!drive(accept) && staged && prefillBytes() > committed &&
                      registry.select("resident", 0).adapter != resident,
                  "successful replacement did not commit its workspace");
    static_cast<void>(registry.unload("resident", 10));
  }
  command(91, protocol::AdapterCommandKind::Unload);
  for (uint32_t pass = 0; pass < 8 && prefillBytes() != basePrefill; ++pass) static_cast<void>(loop.tick());
  test::require(prefillBytes() == basePrefill, "workspace rollback test left adapter workspace");

  command(101, protocol::AdapterCommandKind::Register, (root.path() / "v1").string());
  constexpr uint64_t lease = 42;
  command(108, protocol::AdapterCommandKind::Pin, {}, lease);
  submit(1, "", lease);
  command(102, protocol::AdapterCommandKind::Register, (root.path() / "v2").string());
  const float oldPinned = finish(1);
  submit(2, "test");
  command(103, protocol::AdapterCommandKind::Unload);
  const float newPinned = finish(2);
  submit(9, "", lease);
  const float leasedAfterUnload = finish(9);
  command(109, protocol::AdapterCommandKind::Release, {}, lease);
  test::require(std::abs(oldPinned - leasedAfterUnload) < 0.01f,
                "a second score under the same lease did not keep the unloaded version");
  submit(3, "base");
  const float base = finish(3);
  command(104, protocol::AdapterCommandKind::Register, (root.path() / "v1").string());
  submit(4, "test");
  const float oldAgain = finish(4);
  command(105, protocol::AdapterCommandKind::Register, (root.path() / "v2").string());
  submit(5, "test");
  const float newAgain = finish(5);
  test::require(std::isfinite(base) && std::isfinite(oldPinned) && std::isfinite(newPinned) &&
                    oldPinned > base + 0.1f && newPinned < base - 0.1f,
                "base or pinned adapter versions produced indistinguishable scores");
  test::require(oldPinned + newPinned > 0.1f,
                "the internal FFN update did not amplify the otherwise symmetric head scores");
  test::require(std::abs(oldPinned - oldAgain) < 0.01f && std::abs(newPinned - newAgain) < 0.01f,
                "adapter replacement or cached prompt changed a version's score");
  std::map<uint64_t, uint32_t> matched, deduplicated;
  for (const auto &event : protocol::peer::decodeEvents(output)) {
    if (const auto *start = std::get_if<protocol::StartEvent>(&event))
      matched[start->requestId] = start->matchedPromptTokens;
    if (const auto *done = std::get_if<protocol::DoneEvent>(&event))
      deduplicated[done->requestId] = done->deduplicatedTokens;
  }
  test::require(matched.at(2) == 0 && deduplicated.at(2) == 0 &&
                    matched.at(3) == 0 && deduplicated.at(3) == 0,
                "a different adapter version or base reused another version's prompt");
  test::require(matched.at(4) > 0 || deduplicated.at(4) > 0,
                "an identical adapter version did not reuse its cached prompt");

  // All three requests enter before the loop ticks. Their fresh common
  // prompt makes their prefill work alike, while their adapter identities
  // keep the cached states separate. The two heads select different tokens;
  // the zero base head selects token 0 by the greedy tie order.
  const auto before = loop.statusSnapshot().scheduler.decodeBatchesByWidth;
  auto generate = [&](uint64_t id, const std::string &adapter) {
    protocol::RequestFrame request;
    request.requestId = id;
    request.absoluteDeadlineUnixMicros = UINT64_MAX;
    request.remainingDeadlineMicros = 600'000'000;
    request.logicalMaxOutputTokens = 8;
    request.promptTokens.assign(32, 1);
    request.cacheSalt = {0x51a7, 0};
    request.adapter = adapter;
    send(request);
  };
  command(106, protocol::AdapterCommandKind::Register, (root.path() / "v1").string());
  command(107, protocol::AdapterCommandKind::Register, (root.path() / "v2").string(), 0, "saved");
  generate(6, "test");
  generate(7, "saved");
  generate(8, "base");

  std::map<uint64_t, std::vector<uint32_t>> generated;
  std::map<uint64_t, uint32_t> lanes;
  std::map<uint64_t, bool> complete;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
  size_t scanned = 0;
  while (complete.size() < 3) {
    const auto events = protocol::peer::decodeEvents(output);
    for (; scanned < events.size(); ++scanned) {
      const auto &event = events[scanned];
      if (const auto *error = std::get_if<protocol::ErrorEvent>(&event))
        throw std::runtime_error("live adapter generation failed: " + error->message);
      if (const auto *start = std::get_if<protocol::StartEvent>(&event);
          start && start->requestId >= 6 && start->requestId <= 8)
        lanes[start->requestId] = start->lane;
      if (const auto *tokens = std::get_if<protocol::TokensEvent>(&event);
          tokens && tokens->requestId >= 6 && tokens->requestId <= 8) {
        auto &result = generated[tokens->requestId];
        test::require(tokens->sequenceOffset == result.size(), "generation token sequence has a gap");
        result.insert(result.end(), tokens->tokens.begin(), tokens->tokens.end());
      }
      if (const auto *done = std::get_if<protocol::DoneEvent>(&event);
          done && done->requestId >= 6 && done->requestId <= 8)
        complete[done->requestId] = true;
    }
    if (complete.size() == 3) break;
    test::require(std::chrono::steady_clock::now() < deadline, "live adapter generation timed out");
    static_cast<void>(loop.tick());
    test::require(loop.engineHealthy(), "live adapter engine became unhealthy: " + loop.engineFailure());
    std::this_thread::yield();
  }
  test::require(lanes.size() == 3 && lanes.at(6) != lanes.at(7) && lanes.at(6) != lanes.at(8) &&
                    lanes.at(7) != lanes.at(8),
                "generated requests did not occupy three distinct lanes");
  const auto after = loop.statusSnapshot().scheduler.decodeBatchesByWidth;
  test::require(after[2] > before[2], "the three generated requests did not share a decode batch");
  for (const auto &[id, expected] : {std::pair<uint64_t, uint32_t>{6, 2}, {7, 3}, {8, 0}}) {
    const auto &tokens = generated.at(id);
    test::require(tokens.size() == 8 && std::all_of(tokens.begin(), tokens.end(),
                                                   [&](uint32_t token) { return token == expected; }),
                  "generated tokens did not follow their lane's adapter");
  }
  command(110, protocol::AdapterCommandKind::Register, (root.path() / "activated").string());
  submit(10, "test");
  test::require(finish(10) == base, "aLoRA changed a request without the invocation");
  submit(11, "test", 0, true);
  test::require(finish(11) > base + 0.1f, "aLoRA did not activate for the prompt's final score");
  command(111, protocol::AdapterCommandKind::Register, (root.path() / "dora").string(), 0, "weighted");
  submit(12, "weighted");
  test::require(finish(12) > base + 0.1f, "DoRA registration did not apply the trained output magnitude");
  section("native request adapters retain their version through replacement, unload and cache reuse");
  const auto original = root.path() / "v1";
  const auto copy = root.path() / "copy";
  fs::copy(original, copy, fs::copy_options::recursive);
  auto &targetRuntime = runtime->modelRuntime();
  const model::AdapterOwner owner{.run = [](const auto &f, bool) { f(); },
                                  .stage = [](auto commit) { commit->apply(); }, .gpu = {}, .notify = {}};
  auto resident = targetRuntime.prepareRequestAdapter(original, metal::admittedWithin, {}, true, owner);
  const model::AdapterReuse reuse = [&](std::string_view source) {
    return source == resident->sourceFingerprint() ? resident : nullptr;
  };
  uint64_t refusedBytes = 0;
  const metal::AllocationAdmission refuse = [&](uint64_t bytes, const auto &) {
    refusedBytes = bytes;
    return metal::AllocationFailure::EngineBudget;
  };
  test::require(targetRuntime.prepareRequestAdapter(copy, refuse, reuse, true, owner) == resident,
                "a byte-identical adapter needed space for another copy");
  try {
    (void)targetRuntime.prepareRequestAdapter(root.path() / "activated", refuse, reuse, true, owner);
    throw std::runtime_error("different invocation settings reused the resident adapter");
  } catch (const metal::MetalAllocationError &error) {
    test::require(error.failure() == metal::AllocationFailure::EngineBudget, "unexpected admission failure");
    const std::string message = error.what();
    test::require(refusedBytes && message.find(std::to_string(refusedBytes) + " bytes") != std::string::npos &&
                      message.find("engine memory budget exceeded") != std::string::npos,
                  "adapter registration omitted the refused size or cause");
  }

  test::require(prefillBytes() > basePrefill, "the test did not allocate adapter workspace");
  command(112, protocol::AdapterCommandKind::Unload);
  command(113, protocol::AdapterCommandKind::Unload, {}, 0, "saved");
  command(114, protocol::AdapterCommandKind::Unload, {}, 0, "weighted");
  for (uint32_t pass = 0; pass < 8 && prefillBytes() != basePrefill; ++pass) static_cast<void>(loop.tick());
  test::require(prefillBytes() == basePrefill, "the last unload left dynamically allocated adapter workspace");

  resident.reset();
  runtime.reset();
  fs::copy(root.path() / "activated", root.path() / "lora", fs::copy_options::recursive);
  bootstrap.resources.model.lora = model::checkRequestAdapter(bootstrap.resources.model, root.path() / "lora");
  std::vector<uint8_t> startupOutput;
  auto startup = engine::ServingRuntime::start(
      bootstrap, [&](std::span<const uint8_t> bytes) { startupOutput.insert(startupOutput.end(), bytes.begin(), bytes.end()); },
      [] { return 0.0; });
  startup->announceReady();
  auto &startupLoop = startup->nativeLoop();
  for (uint64_t id = 20; id != 23; ++id) {
    protocol::RequestFrame request;
    request.requestId = id;
    request.absoluteDeadlineUnixMicros = UINT64_MAX;
    request.remainingDeadlineMicros = 600'000'000;
    request.promptTokens.assign(256, 1);
    if (id != 20) {
      request.promptTokens[253] = 4;
      request.promptTokens[254] = 5;
    }
    request.scoreTokens = {2, 3};
    if (id == 22) request.adapter = "base";
    test::require(startupLoop.receive(protocol::peer::serialize(request)), "startup adapter request was refused");
  }
  std::map<uint64_t, float> startupScores;
  const auto startupDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
  while (startupScores.size() != 3) {
    for (const auto &event : protocol::peer::decodeEvents(startupOutput)) {
      if (const auto *error = std::get_if<protocol::ErrorEvent>(&event))
        throw std::runtime_error("startup adapter request failed: " + error->message);
      if (const auto *done = std::get_if<protocol::DoneEvent>(&event); done && done->requestId >= 20 && done->requestId <= 22) {
        test::require(done->optionLogits.size() == 2, "startup adapter score lost its logits");
        startupScores[done->requestId] = done->optionLogits[0] - done->optionLogits[1];
      }
    }
    if (startupScores.size() == 3) break;
    test::require(std::chrono::steady_clock::now() < startupDeadline, "startup adapter requests timed out");
    static_cast<void>(startupLoop.tick());
    test::require(startupLoop.engineHealthy(), startupLoop.engineFailure());
    std::this_thread::yield();
  }
  test::require(std::abs(startupScores.at(20) - base) < 0.01f &&
                    std::abs(startupScores.at(22) - base) < 0.01f &&
                    startupScores.at(21) > base + 0.1f,
                "startup aLoRA activation or explicit base selection changed the wrong rows");

  // PEFT saves both matrices when resizing, even without modules_to_save.
  // The first request must have head workspace before any live registration.
  startup.reset();
  const auto directory = root.path() / "lora";
  fs::rename(directory, root.path() / "previous-startup");
  bootstrap.resources.model.tokenizerDirectory = root.path() / "tokenizer";
  fs::create_directories(root.path() / "tokenizer");
  test::writeFile(root.path() / "tokenizer/tokenizer.json",
                  R"({"model":{"vocab":{"a":0,"b":1,"c":2,"d":3}},"added_tokens":[]})");
  const auto matrix = [&](const std::string &name, uint32_t row) {
    RawTensor tensor{pefted(name) + ".weight", "BF16", {5, layout.hiddenSize},
                     std::vector<uint8_t>(10ull * layout.hiddenSize)};
    const size_t index = row * layout.hiddenSize * 2;
    tensor.bytes[index] = 0x80;
    tensor.bytes[index + 1] = 0x3f;
    return tensor;
  };
  writeAdapter(directory, {}, Dtype::BF16, configJson, {matrix("lm_head", 2), matrix("model.embed_tokens", 4)});
  test::writeFile(directory / "added_tokens.json", R"({"adapterword":4})");
  bootstrap.resources.model.lora = model::checkRequestAdapter(bootstrap.resources.model, directory);
  startupOutput.clear();
  startup = engine::ServingRuntime::start(
      bootstrap, [&](std::span<const uint8_t> bytes) { startupOutput.insert(startupOutput.end(), bytes.begin(), bytes.end()); },
      [] { return 0.0; });
  startup->announceReady();
  auto &extendedLoop = startup->nativeLoop();
  protocol::RequestFrame extended;
  extended.requestId = 23;
  extended.absoluteDeadlineUnixMicros = UINT64_MAX;
  extended.remainingDeadlineMicros = 600'000'000;
  extended.promptTokens = {4};
  extended.scoreTokens = {2, 3};
  test::require(extendedLoop.receive(protocol::peer::serialize(extended)), "extended startup request refused");
  for (;;) {
    static_cast<void>(extendedLoop.tick());
    test::require(extendedLoop.engineHealthy(), extendedLoop.engineFailure());
    for (const auto &event : protocol::peer::decodeEvents(startupOutput)) {
      if (const auto *error = std::get_if<protocol::ErrorEvent>(&event)) throw std::runtime_error(error->message);
      if (const auto *done = std::get_if<protocol::DoneEvent>(&event); done && done->requestId == 23) {
        test::require(done->optionLogits.size() == 2 && done->optionLogits[0] > done->optionLogits[1],
                      "new token did not use the implicitly saved embedding and head");
        return;
      }
    }
    test::require(std::chrono::steady_clock::now() < startupDeadline, "extended startup request timed out");
    std::this_thread::yield();
  }
}

// Inspect the importer's actual GPU-facing views without executing Metal.
void routedImport(MetalBackend &backend) {
  const test::TemporaryDirectory root("splash-routed-lora-import");
  const std::string p1 = "model.language_model.layers.1.mlp.experts";
  const std::string p2 = "model.language_model.layers.2.mlp.experts";
  const auto raw = [](const std::string &stem, const char *side, std::vector<uint64_t> shape,
                      std::initializer_list<float> data) {
    RawTensor tensor{pefted(stem) + side, "F32", std::move(shape), {}};
    for (float value : data) appendValue(tensor.bytes, Dtype::F32, value);
    return tensor;
  };
  const std::string aSide = ".lora_A.weight", bSide = ".lora_B.weight";
  const std::vector<RawTensor> packed{
      raw(p1, aSide.c_str(), {3, 2}, {1, 2, 0, 0, 5, 6}),
      raw(p1, bSide.c_str(), {2, 3}, {10, 20, 30, 40, 50, 60}),
      raw(p2, aSide.c_str(), {3, 2}, {1, 2, 3, 4, 5, 6}),
      raw(p2, bSide.c_str(), {4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})};
  const Module indexed{"model.language_model.layers.0.mlp.experts.1.gate_proj", 2, 2, {2, 3}, {4, 5}};
  const Module zero{"model.language_model.layers.3.mlp.experts.2.down_proj", 2, 2, {2, 3}, {0, 0}};
  const std::array<model::RoutedLoraShape, 5> shapes{{{3, 2, 2}, {3, 2, 2}, {3, 2, 2}, {3, 2, 2}, {}}};
  const std::vector<std::string> targets{p1 + ".down_proj", p2 + ".gate_up_proj"};
  const model::LoraAdapterLayout layout(1, 2.0f);
  writeAdapter(root.path() / "good", {indexed, zero}, Dtype::F32, "{}", packed);
  const model::SafetensorsCheckpoint checkpoint(root.path() / "good");
  const auto plan = model::planRoutedLora(checkpoint, layout, shapes, targets);
  test::require(plan.claimedTensorNames().size() == 8, "routed factors not all claimed");
  const auto geometry = plan.geometry();
  const auto layers = plan.pack(backend);
  for (size_t i = 0; i < layers.size(); ++i)
    test::require(!geometry[i].weights && !geometry[i].entries && geometry[i].maxRank == layers[i].maxRank &&
                      geometry[i].projectionMask == layers[i].projectionMask,
                  "routed preflight disagrees with the active projections after packing");
  test::require(layers.size() == 5 && !layers[4].weights && layers[3].projectionMask == 0 &&
                    layers[3].maxRank == 0, "routed zero projection or physical layer indexing changed");
  const auto entries = [](const RoutedLoraLayer &layer) {
    return static_cast<const RoutedLoraEntry *>(layer.entries.contents());
  };
  const auto value = [](const RoutedLoraLayer &layer, uint64_t offset, uint32_t i) {
    return reinterpret_cast<const float *>(static_cast<const uint8_t *>(layer.weights.contents()) + offset)[i];
  };
  const Module precise{"model.language_model.layers.0.mlp.experts.1.gate_proj", 2, 2,
                       {1.0f + 1.0f / 1024.0f, 1.0f}, {1024.0f, 0.0f}};
  for (const Dtype dtype : {Dtype::F16, Dtype::F32}) {
    const auto dir = root.path() / (dtype == Dtype::F16 ? "precise-f16" : "precise-f32");
    writeAdapter(dir, {precise}, dtype, "{}");
    const model::SafetensorsCheckpoint ckpt(dir);
    const auto preciseLayers = model::planRoutedLora(ckpt, model::LoraAdapterLayout(1, 1.0f), shapes, {}).pack(backend);
    const auto &entry = entries(preciseLayers[0])[1];
    test::require(entry.floatFactors == 3 &&
                      (value(preciseLayers[0], entry.aOffset, 0) - value(preciseLayers[0], entry.aOffset, 1)) *
                          value(preciseLayers[0], entry.bOffset, 0) == 1.0f,
                  "routed factor import lost the F16/F32 cancellation witness");
  }
  const Module tiny{"model.language_model.layers.0.mlp.experts.1.gate_proj", 2, 2,
                    {1.0e-39f, 0.0f}, {1.0f, 0.0f}};
  writeAdapter(root.path() / "tiny", {tiny}, Dtype::F32, "{}");
  const model::SafetensorsCheckpoint tinyCheckpoint(root.path() / "tiny");
  const auto tinyLayers = model::planRoutedLora(tinyCheckpoint, model::LoraAdapterLayout(1, 1.0f), shapes, {}).pack(backend);
  test::require(entries(tinyLayers[0])[1].rank == 1 && value(tinyLayers[0], entries(tinyLayers[0])[1].aOffset, 0) != 0.0f,
                "nonzero F32 routed factor was discarded by zero detection");

  writeAdapter(root.path() / "bf16-fast", {indexed}, Dtype::BF16, "{}");
  const model::SafetensorsCheckpoint bf16Checkpoint(root.path() / "bf16-fast");
  const auto bf16Layers = model::planRoutedLora(bf16Checkpoint, model::LoraAdapterLayout(1, 1.0f), shapes, {}).pack(backend);
  test::require(entries(bf16Layers[0])[1].floatFactors == 0, "BF16 factors lost their compact path");

  const auto *indexedEntries = entries(layers[0]);
  test::require(layers[0].projectionMask == 1 && !indexedEntries[0].rank && indexedEntries[1].rank == 1 &&
                    !indexedEntries[2].rank && value(layers[0], indexedEntries[1].aOffset, 1) == 3 &&
                    value(layers[0], indexedEntries[1].bOffset, 0) == 8,
                "indexed routed factors selected or scaled the wrong expert");
  const auto *flat = entries(layers[1]);
  test::require(layers[1].projectionMask == 4 && layers[1].maxRank == 1 && !flat[7].rank &&
                    flat[6].rank == 1 && flat[8].rank == 1,
                "flat PEFT factors or zero expert were not selected correctly");
  test::require(value(layers[1], flat[6].aOffset, 0) == 1 && value(layers[1], flat[8].aOffset, 0) == 5 &&
                    value(layers[1], flat[6].bOffset, 0) == 20 && value(layers[1], flat[6].bOffset, 1) == 80 &&
                    value(layers[1], flat[8].bOffset, 0) == 60 && value(layers[1], flat[8].bOffset, 1) == 120,
                "flat PEFT B was not repacked by logical expert");
  const auto *fused = entries(layers[2]);
  test::require(layers[2].projectionMask == 3 && fused[2].rank == 1 && fused[5].rank == 1 &&
                    fused[2].aOffset == fused[5].aOffset &&
                    value(layers[2], fused[2].bOffset, 0) == 6 &&
                    value(layers[2], fused[5].bOffset, 0) == 18,
                "packed gate/up did not share A or split B rows");
  auto alphaLayout = layout;
  alphaLayout.alphaPattern[p1] = 3;
  alphaLayout.alphaPattern[p1 + ".down_proj"] = 4;
  const auto alphaLayers = model::planRoutedLora(checkpoint, alphaLayout, shapes, targets).pack(backend);
  test::require(value(alphaLayers[1], entries(alphaLayers[1])[6].bOffset, 0) == 40,
                "parent-wrapped target alpha pattern was not selected");
  alphaLayout.alphaPattern.erase(p1 + ".down_proj");
  const auto parentLayers = model::planRoutedLora(checkpoint, alphaLayout, shapes, targets).pack(backend);
  test::require(value(parentLayers[1], entries(parentLayers[1])[6].bOffset, 0) == 30,
                "parent alpha pattern fallback was not selected");
  const std::vector<RawTensor> rankFactors{
      raw(p1, aSide.c_str(), {3, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}),
      raw(p1, bSide.c_str(), {3, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})};
  writeAdapter(root.path() / "rank", {}, Dtype::F32, "{}", rankFactors);
  const model::SafetensorsCheckpoint rankCheckpoint(root.path() / "rank");
  auto rankLayout = layout;
  rankLayout.rankPattern[p1 + ".down_proj"] = 2;
  const auto rankLayers = model::planRoutedLora(rankCheckpoint, rankLayout, shapes, {targets.data(), 1}).pack(backend);
  test::require(entries(rankLayers[1])[6].rank == 2 &&
                    value(rankLayers[1], entries(rankLayers[1])[6].bOffset, 1) == 2,
                "parent-wrapped target rank pattern was not selected");
  const std::vector<RawTensor> flatRankFactors{
      raw(p1, aSide.c_str(), {6, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}),
      raw(p1, bSide.c_str(), {2, 6}, {11, 12, 21, 22, 31, 32, 41, 42, 51, 52, 61, 62})};
  writeAdapter(root.path() / "flat-rank", {}, Dtype::F32, "{}", flatRankFactors);
  const model::SafetensorsCheckpoint flatRankCheckpoint(root.path() / "flat-rank");
  const auto flatRankLayers = model::planRoutedLora(flatRankCheckpoint, rankLayout, shapes, {targets.data(), 1}).pack(backend);
  const auto *flatRank = entries(flatRankLayers[1]);
  test::require(flatRank[6].rank == 2 && flatRank[7].rank == 2 && flatRank[8].rank == 2 &&
                    value(flatRankLayers[1], flatRank[7].aOffset, 0) == 5 &&
                    value(flatRankLayers[1], flatRank[7].aOffset, 2) == 7 &&
                    value(flatRankLayers[1], flatRank[7].bOffset, 0) == 21 &&
                    value(flatRankLayers[1], flatRank[7].bOffset, 1) == 22 &&
                    value(flatRankLayers[1], flatRank[7].bOffset, 2) == 51 &&
                    value(flatRankLayers[1], flatRank[8].bOffset, 1) == 32,
                "flat rank-two factors mixed expert and rank coordinates");
  const std::string indexedName = indexed.name;
  const std::vector<RawTensor> withBias{raw(indexedName, ".lora_B.bias", {2}, {1, -2})};
  writeAdapter(root.path() / "bias", {indexed}, Dtype::F32, "{}", withBias);
  const model::SafetensorsCheckpoint biasCheckpoint(root.path() / "bias");
  auto biasLayout = layout;
  biasLayout.loraBias = true;
  const auto biasLayers = model::planRoutedLora(biasCheckpoint, biasLayout, shapes, {}).pack(backend);
  const auto &biasEntry = entries(biasLayers[0])[1];
  const auto *biasValues = reinterpret_cast<const float *>(static_cast<const uint8_t *>(biasLayers[0].weights.contents()) + biasEntry.biasOffset);
  test::require(biasEntry.rank == 1 && biasEntry.biasOffset && biasValues[0] == 2 && biasValues[1] == -4,
                "indexed routed trained B bias was not selected or scaled");
  const std::vector<RawTensor> zeroBias{raw(zero.name, ".lora_B.bias", {2}, {1, 0})};
  writeAdapter(root.path() / "zero-bias", {zero}, Dtype::F32, "{}", zeroBias);
  const model::SafetensorsCheckpoint zeroBiasCheckpoint(root.path() / "zero-bias");
  const auto zeroBiasLayers = model::planRoutedLora(zeroBiasCheckpoint, biasLayout, shapes, {}).pack(backend);
  test::require(zeroBiasLayers[3].projectionMask == 4 && entries(zeroBiasLayers[3])[8].biasOffset,
                "zero routed B discarded its independently trained bias");
  const std::vector<RawTensor> magnitude{raw(indexedName, ".lora_magnitude_vector.weight", {2}, {1, 2})};
  writeAdapter(root.path() / "dora", {indexed}, Dtype::F32, "{}", magnitude);
  const model::SafetensorsCheckpoint doraCheckpoint(root.path() / "dora");
  auto doraLayout = layout;
  doraLayout.useDora = true;
  bool rejectedWithoutResidentBase = false;
  try {
    static_cast<void>(model::planRoutedLora(doraCheckpoint, doraLayout, shapes, {}).pack(backend));
  } catch (const std::exception &) { rejectedWithoutResidentBase = true; }
  test::require(rejectedWithoutResidentBase, "routed DoRA accepted without the resident base");
  auto distinctShapes = shapes;
  distinctShapes[1] = {3, 2, 3};
  const std::vector<RawTensor> distinct{
      raw(p1, aSide.c_str(), {3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9}),
      raw(p1, bSide.c_str(), {2, 3}, {1, 2, 3, 4, 5, 6})};
  writeAdapter(root.path() / "disambiguated", {}, Dtype::F32, "{}", distinct);
  const model::SafetensorsCheckpoint distinctCheckpoint(root.path() / "disambiguated");
  const std::vector<std::string> distinctTargets{p1 + ".down_proj", p1 + ".up_proj"};
  bool missingTargetRejected = false;
  try {
    static_cast<void>(model::planRoutedLora(distinctCheckpoint, layout, distinctShapes, distinctTargets));
  } catch (const std::exception &) { missingTargetRejected = true; }
  test::require(missingTargetRejected, "missing explicitly declared up projection was accepted");
  const std::vector<std::string> suffixTargets{"mlp.experts.down_proj", "mlp.experts.up_proj"};
  bool missingSuffixRejected = false;
  try {
    static_cast<void>(model::planRoutedLora(distinctCheckpoint, layout, distinctShapes, suffixTargets));
  } catch (const std::exception &) { missingSuffixRejected = true; }
  test::require(missingSuffixRejected, "missing suffix-selected routed projection was accepted");
  const std::vector<std::string> oneSuffix{"mlp.experts.down_proj"};
  const auto selectedLayer = model::planRoutedLora(distinctCheckpoint, layout, distinctShapes, oneSuffix).pack(backend);
  test::require(selectedLayer[1].projectionMask == 4 && !selectedLayer[0].weights && !selectedLayer[2].weights,
                "suffix-selected target incorrectly required unselected layers");
  const std::vector<RawTensor> complete{
      raw(p1 + ".down_proj", aSide.c_str(), {3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9}),
      raw(p1 + ".down_proj", bSide.c_str(), {2, 3}, {1, 2, 3, 4, 5, 6}),
      raw(p1 + ".up_proj", aSide.c_str(), {3, 2}, {1, 2, 3, 4, 5, 6}),
      raw(p1 + ".up_proj", bSide.c_str(), {3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9})};
  writeAdapter(root.path() / "complete-targets", {}, Dtype::F32, "{}", complete);
  const model::SafetensorsCheckpoint completeCheckpoint(root.path() / "complete-targets");
  const auto suffixLayers = model::planRoutedLora(completeCheckpoint, layout, distinctShapes, suffixTargets).pack(backend);
  test::require(suffixLayers[1].projectionMask == 6, "complete suffix-selected routed projections were not loaded");
  auto twoLayers = complete;
  twoLayers.push_back(raw(p2 + ".up_proj", aSide.c_str(), {3, 2}, {1, 2, 3, 4, 5, 6}));
  twoLayers.push_back(raw(p2 + ".up_proj", bSide.c_str(), {2, 3}, {1, 2, 3, 4, 5, 6}));
  writeAdapter(root.path() / "partial-layer", {}, Dtype::F32, "{}", twoLayers);
  const model::SafetensorsCheckpoint partialLayer(root.path() / "partial-layer");
  bool rejectedLayer = false;
  try {
    static_cast<void>(model::planRoutedLora(partialLayer, layout, distinctShapes, suffixTargets));
  } catch (const std::exception &error) {
    const std::string_view message = error.what();
    rejectedLayer = message.find("down_proj") != std::string_view::npos && message.find("layer 2") != std::string_view::npos;
  }
  test::require(rejectedLayer, "layer 1 down factors concealed missing layer 2 down factors");
  twoLayers.push_back(raw(p2 + ".down_proj", aSide.c_str(), {3, 2}, {1, 2, 3, 4, 5, 6}));
  twoLayers.push_back(raw(p2 + ".down_proj", bSide.c_str(), {2, 3}, {1, 2, 3, 4, 5, 6}));
  writeAdapter(root.path() / "both-layers", {}, Dtype::F32, "{}", twoLayers);
  const model::SafetensorsCheckpoint both(root.path() / "both-layers");
  const auto bothLayers = model::planRoutedLora(both, layout, distinctShapes, suffixTargets).pack(backend);
  test::require(bothLayers[1].projectionMask == 6 && bothLayers[2].projectionMask == 6,
                "complete packed layers lost a selected projection");
  auto excluded = layout;
  excluded.excludeModulesKind = model::LoraAdapterLayout::ExcludeModules::List;
  excluded.excludeModules = {p2 + ".down_proj"};
  std::vector<RawTensor> wrappedTwo{distinct[0], distinct[1], complete[2], complete[3], twoLayers[4], twoLayers[5]};
  writeAdapter(root.path() / "excluded-wrapped", {}, Dtype::F32, "{}", wrappedTwo);
  const model::SafetensorsCheckpoint excludedCheckpoint(root.path() / "excluded-wrapped");
  const auto excludedLayers = model::planRoutedLora(excludedCheckpoint, excluded, distinctShapes, suffixTargets).pack(backend);
  test::require(excludedLayers[1].projectionMask == 6 && excludedLayers[2].projectionMask == 2,
                "excluded packed down projection was required in the second layer");
  excluded.excludeModules = {p1 + ".down_proj"};
  bool excludedResolvedRejected = false;
  try { static_cast<void>(model::planRoutedLora(excludedCheckpoint, excluded, distinctShapes, suffixTargets)); }
  catch (const std::exception &) { excludedResolvedRejected = true; }
  test::require(excludedResolvedRejected, "excluded resolved packed parameter retained contradictory weights");
  excluded.excludeModules = {p1};
  const auto rejectsExcludedParent = [&](const model::SafetensorsCheckpoint &source,
                                         const std::vector<std::string> &selection) {
    try { static_cast<void>(model::planRoutedLora(source, excluded, distinctShapes, selection)); }
    catch (const std::exception &error) {
      return std::string_view(error.what()).find("not selected by target_parameters") != std::string_view::npos;
    }
    return false;
  };
  test::require(rejectsExcludedParent(distinctCheckpoint, oneSuffix),
                "excluded packed parent retained wrapped factors");
  test::require(rejectsExcludedParent(completeCheckpoint, suffixTargets),
                "excluded packed parent retained explicitly named factors");
  excluded.excludeModules = {p2};
  const std::vector<std::string> namedLayers{p1 + ".down_proj", p1 + ".up_proj", p2 + ".down_proj", p2 + ".up_proj"};
  const auto omitted = model::planRoutedLora(completeCheckpoint, excluded, distinctShapes, namedLayers).pack(backend);
  test::require(omitted[1].projectionMask == 6 && !omitted[2].weights,
                "a fully excluded packed layer required weights or removed another layer");
  test::require(rejectsExcludedParent(both, namedLayers), "explicit targets overrode a packed parent exclusion");
  const std::vector<std::string> shorthand{"layers.1.mlp.experts.down_proj", "layers.1.mlp.experts.up_proj",
                                           "layers.2.mlp.experts.down_proj"};
  const auto shortPlan = model::planRoutedLora(completeCheckpoint, excluded, distinctShapes, shorthand).geometry();
  test::require(shortPlan[1].projectionMask == 6 && !shortPlan[2].projectionMask,
                "a shorthand target required an excluded parent's weights");
  auto selected = layout;
  selected.layersToTransform = {1};
  selected.layersPattern = {"layers"};
  bool missingSelected = false;
  try {
    static_cast<void>(model::planRoutedLora(distinctCheckpoint, selected, distinctShapes, shorthand));
  } catch (const std::exception &error) {
    missingSelected = std::string_view(error.what()).find("layers.1.mlp.experts.up_proj") != std::string_view::npos;
  }
  test::require(missingSelected, "a shorthand layer selector concealed a missing selected up projection");
  const auto headOnlyPath = root.path() / "head-only";
  writeAdapter(headOnlyPath, {}, Dtype::F32, "{}", {raw("lm_head", ".weight", {2, 2}, {1, 2, 3, 4})});
  const model::SafetensorsCheckpoint headOnly(headOnlyPath);
  const std::vector<std::string> downOnly{shorthand.front()};
  const auto missingExpert = [&] {
    try { static_cast<void>(model::planRoutedLora(headOnly, selected, distinctShapes, downOnly)); }
    catch (const std::exception &error) {
      return std::string_view(error.what()).find(downOnly.front()) != std::string_view::npos;
    }
    return false;
  };
  test::require(missingExpert(), "a saved head concealed a missing selected expert");
  selected.excludeModulesKind = model::LoraAdapterLayout::ExcludeModules::Regex;
  selected.compiledExcludeModules = std::make_shared<const std::regex>("^layers[.].*");
  test::require(missingExpert(), "a regex matching only the shorthand concealed a missing expert");
  selected.compiledExcludeModules.reset();
  selected.excludeModulesKind = model::LoraAdapterLayout::ExcludeModules::List;
  selected.excludeModules = {p1};
  const std::vector<std::string> qualifiedDown{p1 + ".down_proj"};
  test::require(model::planRoutedLora(headOnly, selected, distinctShapes, qualifiedDown).bytes() == 0,
                "a saved head required a fully qualified excluded expert");
  test::require(missingExpert(), "an ambiguous shorthand inherited one possible namespace's exclusion");
  selected.excludeModules = {"layers.1.mlp.experts"};
  test::require(model::planRoutedLora(headOnly, selected, distinctShapes, downOnly).bytes() == 0,
                "a saved head required an expert excluded in every namespace");

  const auto distinctLayers = model::planRoutedLora(completeCheckpoint, layout, distinctShapes, distinctTargets).pack(backend);
  test::require(distinctLayers[1].projectionMask == 6 && entries(distinctLayers[1])[6].rank == 1 &&
                    entries(distinctLayers[1])[3].rank == 1,
                "complete explicitly declared routed projections were not loaded");
  const auto rejects = [&](const fs::path &dir, const std::vector<RawTensor> &tensors,
                           const std::vector<std::string> &declared, bool packValues) {
    writeAdapter(dir, {}, Dtype::F32, "{}", tensors);
    try {
      const model::SafetensorsCheckpoint ckpt(dir);
      const auto invalid = model::planRoutedLora(ckpt, layout, shapes, declared);
      if (packValues) static_cast<void>(invalid.pack(backend));
    } catch (const std::exception &) { return true; }
    return false;
  };
  test::require(rejects(root.path() / "missing", {packed[0]}, {targets[0]}, false),
                "missing routed B was accepted");
  test::require(rejects(root.path() / "ambiguous", {packed[0], packed[1]},
                        {targets[0], p1 + ".up_proj"}, false),
                "ambiguous parent parameter factors were accepted");
  auto nonfinite = packed[0];
  nonfinite.bytes.clear();
  for (float v : {1.f, 2.f, 0.f, 0.f, std::numeric_limits<float>::infinity(), 6.f})
    appendValue(nonfinite.bytes, Dtype::F32, v);
  test::require(rejects(root.path() / "nonfinite", {nonfinite, packed[1]}, {targets[0]}, true),
                "non-finite routed factor was accepted");
  auto nonfiniteB = packed[1];
  nonfiniteB.bytes.clear();
  for (float v : {10.f, std::numeric_limits<float>::infinity(), 30.f, 40.f, 50.f, 60.f})
    appendValue(nonfiniteB.bytes, Dtype::F32, v);
  test::require(rejects(root.path() / "nonfinite-b", {packed[0], nonfiniteB}, {targets[0]}, true),
                "non-finite routed B for a zero A expert was accepted");
  section("routed PEFT expert selection and factor packing");
}

void graphTargetAdmission() {
  const test::TemporaryDirectory root("splash-lora-graph-targets");
  model::LoraTargetShapes shapes;
  shapes.layers.resize(1);
  shapes.routed.resize(1);
  shapes.layers[0].router = {64, 128};
  shapes.layers[0].sharedScalarGate = {1, 128};
  shapes.layers[0].pleKey = {256, 128};
  shapes.layers[0].pleValue = {128, 128};
  shapes.layers[0].mixerHyperDown = {64, 256};
  shapes.layers[0].mixerHyperUp = {256, 64};
  shapes.layers[0].ffnHyperDown = {64, 256};
  shapes.layers[0].ffnHyperUp = {256, 64};
  shapes.head = {128, 128};
  const std::vector<Module> modules{
      randomModule("model.layers.0.mlp.gate", 128, 64, 16, 1, 1, Dtype::BF16),
      randomModule("model.layers.0.mlp.shared_expert_gate", 128, 1, 16, 1, 1, Dtype::BF16),
      randomModule("model.layers.0.ple.key_proj", 128, 256, 16, 1, 1, Dtype::BF16),
      randomModule("model.layers.0.ple.value_proj", 128, 128, 16, 1, 1, Dtype::BF16),
      randomModule("model.layers.0.attn_hyper_connection.input_mix_weight_down", 256, 64, 16, 1, 1, Dtype::BF16),
      randomModule("model.layers.0.attn_hyper_connection.input_mix_weight_up", 64, 256, 16, 1, 1, Dtype::BF16),
      randomModule("model.layers.0.mlp_hyper_connection.input_mix_weight_down", 256, 64, 16, 1, 1, Dtype::BF16),
      randomModule("model.layers.0.mlp_hyper_connection.input_mix_weight_up", 64, 256, 16, 1, 1, Dtype::BF16)};
  writeAdapter(root.path(), modules, Dtype::BF16, adapterConfig(16, 16, false));
  const model::LoraAdapterLayout layout{16, 1.0f};
  test::require(model::loraAdapterBytes(root.path(), layout, shapes) > 0, "graph targets refused");
  shapes.layers[0].sharedScalarGate.rows = 2;
  rejects(root.path(), layout, shapes, "shared_expert_gate", "scalar gate with wrong shape");
  shapes.layers[0].finalHyperDown = {64, 256};
  auto savedLayout = layout;
  savedLayout.modulesToSave = {"hyper_connection_mixer.input_mix_weight_down"};
  const auto savedPath = root.path() / "global";
  RawTensor savedHyper{"base_model.model.model.hyper_connection_mixer.input_mix_weight_down.weight", "BF16",
                       {64, 256}, std::vector<uint8_t>(64 * 256 * 2)};
  writeAdapter(savedPath, {}, Dtype::BF16, adapterConfig(16, 16, false), {savedHyper});
  test::require(model::loraAdapterBytes(savedPath, savedLayout, shapes) == 64 * 256 * 2,
                "global saved mixer must bind at the head");
  savedHyper.name.insert(savedHyper.name.find("hyper_connection_mixer"), "layers.0.");
  writeAdapter(savedPath, {}, Dtype::BF16, adapterConfig(16, 16, false), {savedHyper});
  rejects(savedPath, savedLayout, shapes, "hyper_connection_mixer", "layer-local final mixer");
  section("graph target admission and scalar gate shape");
}

void qsaProjection(MetalBackend &backend) {
  const test::TemporaryDirectory root("splash-lora-qsa");
  auto layer = makeLayer(backend, Q80, false);
  Projection query = projection({&layer->q}), key = projection({&layer->k});
  query.destination = key.destination = FloatOutput::Float32;
  const Projection baseQuery = query, baseKey = key;
  std::vector<model::LoraLayerTargets> bindings(1);
  bindings[0].indexerQuery = &query;
  bindings[0].indexerKey = &key;
  const uint32_t q = query.outputSize, k = key.outputSize;
  Module fused{"model.layers.0.self_attn.indexer.index_qk_proj", kHidden, q + k,
               std::vector<float>(16 * kHidden), std::vector<float>((q + k) * 16)};
  fused.a[0] = 1;
  for (uint32_t row = 0; row < q + k; ++row) fused.b[row * 16] = row < q ? 1 : 2;
  writeAdapter(root.path(), {fused}, Dtype::F32, adapterConfig(16, 16, false));
  const model::LoraAdapterLayout layout{16, 1.0f};
  auto shapes = model::loraTargetShapes(bindings, layer->weights.logitsProjection, false, {});
  test::require(model::loraAdapterBytes(root.path(), layout, shapes) > 0, "fused QSA projection refused");
  shapes.layers[0].indexerKey.rows++;
  rejects(root.path(), layout, shapes, "index_qk_proj", "fused QSA key shape");
  shapes.layers[0].indexerKey.rows--;
  RawTensor saved{pefted(fused.name) + ".modules_to_save.default.weight", "F32", {q + k, kHidden},
                  std::vector<uint8_t>(uint64_t{q + k} * kHidden * sizeof(float))};
  writeAdapter(root.path() / "saved", {}, Dtype::F32, adapterConfig(16, 16, false), {saved});
  auto savedLayout = layout;
  savedLayout.modulesToSave = {"index_qk_proj"};
  const auto version = model::prepareLoraAdapter(backend, bindings, layer->weights.logitsProjection,
                                                  root.path() / "saved", savedLayout, false, {});
  const auto *savedQ = version.findReplacement(0, model::LoraProjection::IndexerQuery);
  const auto *savedK = version.findReplacement(0, model::LoraProjection::IndexerKey);
  test::require(savedQ && savedK && savedQ->slices.at(0).rows == q && savedK->slices.at(0).rows == k &&
                savedK->slices.at(0).column == 0 && savedK->slices.at(0).weight.contents() ==
                    static_cast<const float *>(savedQ->slices.at(0).weight.contents()) + uint64_t{q} * kHidden,
                "saved QSA weight did not bind its two adjacent physical views");
  model::attachLoraAdapter(backend, bindings, root.path(), layout, layer->weights, false, {});
  test::require(query.lora && key.lora, "fused QSA did not bind both physical views");
  for (const StepKind kind : {StepKind::Prefill, StepKind::Decode}) {
    const Linear linear(backend.capabilities(), Int8Activations::On, kind);
    for (const uint32_t rows : {1u, 4u, 37u}) {
      std::vector<float> x(uint64_t{rows} * kHidden);
      for (uint32_t row = 0; row < rows; ++row) x[uint64_t{row} * kHidden] = 1;
      for (const auto &[base, adapted, delta] :
           {std::tuple{&baseQuery, &query, 1.f}, std::tuple{&baseKey, &key, 2.f}}) {
        const Run before = run(backend, linear, Kind::Head, *base, x, {}, rows);
        const Run after = run(backend, linear, Kind::Head, *adapted, x, {}, rows);
        test::require(before.intact && after.intact, "QSA projection overwrote a guard");
        for (size_t i = 0; i < before.y.size(); ++i)
          test::require(std::abs(after.y[i] - before.y[i] - delta) < 0.03f,
                        "fused QSA B rows applied to the wrong physical projection");
      }
    }
  }
  section("fused QSA query and key projections");
}

}  // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2) {
      std::cerr << "usage: lora-peft METALLIB [formats] [zero] [owners] [layers] [shared] [muse] "
                   "[muse-head-bias] [refusals] [plan] [live] [routed-import] [graph-targets] [qsa-projection] [negative] [NAME of a format...]\n";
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
          s != "refusals" && s != "plan" && s != "negative" && s != "owners" && s != "live" &&
          s != "routed-import" && s != "graph-targets" && s != "qsa-projection" && s != "muse-head-bias") {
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
      if (wants("owners")) owners(backend);
      if (wants("layers")) layers(backend);
      if (wants("shared")) shared(backend);
      if (wants("muse")) muse(backend);
      if (wants("muse-head-bias")) museHeadBias(backend);
      if (wants("routed-import")) routedImport(backend);
      if (wants("graph-targets")) graphTargetAdmission();
      if (wants("qsa-projection")) qsaProjection(backend);
      if (wants("refusals")) refusals(backend);
      if (wants("plan")) plan(argv[1]);
      if (wants("live")) live(argv[1]);
    } catch (const std::exception &e) {
      std::cerr << "lora-peft: " << e.what() << '\n';
      return 1;
    }
    std::cout << (failures ? "lora-peft: FAIL (" + std::to_string(failures) + " failures)" : std::string("lora-peft: PASS"))
              << '\n';
    return failures ? 1 : 0;
  }
}
