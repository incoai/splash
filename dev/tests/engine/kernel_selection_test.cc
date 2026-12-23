// The kernel selection golden: every plan the device policy picks for the
// projections, float tiles, MoE blocks, attention, hyper-connection mix norms
// and prefill GDN scans of the families Splash serves, on each device class and
// core count, over their formats and loads, with int8 activations on. Each
// (device, section, group) holds the FNV-1a-64 of its plan lines; the golden
// file holds one line per group. A bf16 prefill plan's line also names the
// formats whose dispatch runs on the shared stage (prefillSharesStage) or in
// short row groups alone (prefillWholeGroups), where any does, and an int8
// prefill plan's its walk (int8PrefillWalk) and the formats whose threadgroups
// stack row tiles (int8PrefillStack). A change of selection shows as the groups
// it changes, and --dump <dir> writes every plan line to diff them. With int8
// activations off every plan must be its golden plan in bf16 activations
// (int8ActivationsOff). It also checks
// that startup warmup's prefill chunks select every plan a prefill chunk
// selects, with int8 activations on and off (warmupCovers), that a decode
// step of any rows selects its class's plans (decodeClassesHold), that a
// MoE step reads its rows in place up to the device's narrow rows
// (narrowMoeSteps) and on the matrix tile (matrixMoeSteps), and that a
// rotated PQ2_0 unit's decode plans run int8 activations from 16 rows, at any
// rows a step holds, within the decode arena's bound
// (rotatedDecodePlansHold).
// With --library, every pipeline those plans name on each device, with int8
// activations on and off, must be a function of the metallib (Pipelines).
//
//   kernel-selection <golden>                      compare against the golden
//   kernel-selection --write <golden>              write it, then check as against it
//   kernel-selection --dump <dir> [...]            also write the plan lines
//   kernel-selection --library <metallib> [...]    also look up their pipelines
#include "AttentionSplitsReference.hpp"
#include "TestChecks.hpp"
#include "TestFamilies.hpp"
#include "TestLanes.hpp"
#include "metal/BackendInstrumentation.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/Model.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/StepCosts.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/DenseLinear.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/GDN.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/LaneRows.hpp"
#include "ops/MessageGate.hpp"
#include "ops/RelativeAttention.hpp"
#include "ops/RoPE.hpp"

#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace splash;
using namespace splash::ops;
using splash::test::checkedLanes;

// The devices: each class at the core counts the plans tell apart and the CI
// runners' Apple9 sizes. The laws by core count do not end at 40 cores, so the
// M3 Ultra's 60 and 80 and the M5 Ultra's 64 and 80 have plans of their own,
// which no release check runs on. Zero cores is a device that reports none,
// planned at kAssumedGpuCores (32) on every family, so Apple9's alone.
constexpr std::pair<uint32_t, uint32_t> kDevices[] = {
    {9, 0},   {9, 1},   {9, 10},  {9, 11},  {9, 14},  {9, 16},  {9, 20},  {9, 40},  {9, 60},  {9, 80},
    {10, 10}, {10, 16}, {10, 20}, {10, 32}, {10, 40}, {10, 64}, {10, 80}, {11, 12}, {11, 20}};

// Each at the memory rate the runtime plans it with, its class's constant
// (DeviceCapabilities::classMemoryBytesPerSecond; a start measures none), which
// the matrix tile's split laws read: what a GPU of that size runs.
DeviceCapabilities device(uint32_t family, uint32_t cores) {
  DeviceCapabilities result;
  result.appleGpuFamily = family;
  result.gpuCoreCount = cores;
  result.memoryBytesPerSecond = DeviceCapabilities::classMemoryBytesPerSecond(result.gpuClass(), cores);
  return result;
}

// One group's plan lines, hashed as they come.
class Group final {
public:
  void add(const std::string &line) {
    for (const char c : line) hash_ = (hash_ ^ uint8_t(c)) * 1099511628211ULL;
    hash_ = (hash_ ^ uint8_t('\n')) * 1099511628211ULL;
    if (dump_) lines_.push_back(line);
  }
  void keepLines() { dump_ = true; }
  [[nodiscard]] uint64_t hash() const noexcept { return hash_; }
  [[nodiscard]] const std::vector<std::string> &lines() const noexcept { return lines_; }

private:
  uint64_t hash_ = 14695981039346656037ULL;
  bool dump_ = false;
  std::vector<std::string> lines_;
};

// Every group of every device, keyed "<family>,<cores> <section> <group>".
class Golden final {
public:
  explicit Golden(bool dump) : dump_(dump) {}
  Group &group(const std::string &device, const std::string &section, const std::string &name) {
    const std::string key = device + " " + section + " " + name;
    auto [it, inserted] = groups_.try_emplace(key);
    if (inserted && dump_) it->second.keepLines();
    return it->second;
  }
  [[nodiscard]] const std::map<std::string, Group> &groups() const noexcept { return groups_; }

private:
  bool dump_;
  std::map<std::string, Group> groups_;
};

// The line of a call that may throw: its result, or what it threw.
template <class F> std::string attempt(F describe) {
  try {
    return describe();
  } catch (const std::exception &error) {
    return std::string("throws ") + error.what();
  }
}

std::string formatName(uint32_t format) {
  if (format == QuantizedSegment::kFloat32) return "f32";
  return format < GGUF_FMT_COUNT ? kQuantFormats[format].name : "none";
}

// ---- Pipelines -------------------------------------------------------------

// The pipelines the projection and attention plans name, each looked up in a
// metallib, with the q/k norm kernels of each family's attention shape for
// every norm type its loaders store. A pipeline is created when a command
// first names it, so a plan only some GPU generations select, or a shape
// with a norm type no source instantiates, fails only there, at startup.
// Each plan is encoded as its operator encodes it into a graph that is never
// submitted, over one buffer that holds every extent the operators check, so
// this runs on any Mac and needs no model. The MoE plans are not looked up:
// their kernels take the experts' formats as function constants.
class Pipelines final {
public:
  explicit Pipelines(const std::string &metallib)
      : backend_(metallib), buffer_(backend_.allocateBuffer(kBufferBytes, metal::BufferStorage::Shared, {})) {}

  // A projection's plan, encoded on a twin over the one buffer: a pipeline's
  // name follows its tile, formats, rows, epilogue and destination, and on
  // the bf16 prefill tile its grid (prefillSharesStage), so there the twin
  // keeps its columns, as many as the buffer holds, and takes one column tile
  // a segment elsewhere; and it keeps the inputs, which the plan's splits
  // divide. The plans span format mixes no checkpoint holds (formatSets),
  // some of which the encoder refuses before it names a pipeline, as a target
  // that held them would be refused at load: those are counted, not failed.
  void projection(const std::string &where, const Linear &linear, const LinearPlan &plan, const Projection &p,
                  const Projection *gate) {
    encode(where, false, [&](metal::CommandGraph &graph) { add(graph, linear, plan, p, gate); });
  }
  // The pipelines a projection's plan names, with their function constants;
  // in a graph that never runs, with `alternates`, those that its other rows
  // pick too (CommandGraph::prepareAlternates). No set for a mix the encoder
  // refuses.
  [[nodiscard]] std::optional<std::set<std::string>> projectionNames(const Linear &linear, const LinearPlan &plan,
                                                                     const Projection &p, const Projection *gate,
                                                                     bool alternates) const {
    metal::CommandGraph graph;
    if (alternates) graph.prepareAlternates();
    try {
      add(graph, linear, plan, p, gate);
    } catch (const std::exception &) {
      return std::nullopt;
    }
    std::set<std::string> names;
    for (const metal::ComputeDispatch &dispatch : graph.dispatches()) {
      std::string name = dispatch.pipelineName;
      for (const uint32_t constant : dispatch.constants) name += " " + std::to_string(constant);
      names.insert(std::move(name));
    }
    return names;
  }
  // A kernel a plan names alone, as a dense projection's (ops::DenseLinear).
  void kernel(const std::string &where, const std::string &name) { names_.try_emplace(name, where); }
  // An attention plan's split and reduce kernels; the reduce also writes the
  // out-projection's register-tile table wherever that plan reads one, but for a
  // chunk's in parts, of whose rows the projection prepares its own.
  void attention(const std::string &where, const AttentionPlan &plan) {
    for (const std::string &name : {plan.splitPipeline(), plan.splitPipeline(true), plan.reducePipeline()})
      if (!name.empty()) names_.try_emplace(name, where);
    if (!plan.chunk) names_.try_emplace(plan.reducePipeline() + tableSuffix(LinearInput::Table16), where);
    if (plan.stepSplits()) names_.try_emplace("attention_step_splits", where);
  }
  // A relative attention plan's (ops::RelativeAttention) kernel, and of a
  // layer's pages a prompt chunk's store and a decode step's path commit.
  void attention(const std::string &where, const RelativeAttentionPlan &plan) {
    names_.try_emplace(plan.pipeline(), where);
    if (!plan.alternate().empty()) names_.try_emplace(plan.alternate(), where);
  }
  void relativePages(const std::string &where, kv::Layout layout) {
    encode(where, true, [&](metal::CommandGraph &graph) {
      const metal::MetalBuffer &b = buffer_;
      const std::array sequences{PagedAttention::chunkParams(0, kv::kPageTokens, kv::kPageTokens, 1)};
      const LaneTable tables = laneTable({std::array{b}});
      const std::array<uint32_t, 1> committed{0};
      RelativeAttention::addStore(graph, {b, b, b}, SplashKvLayer{}, tables, sequences, {b, kv::kPageTokens}, layout);
      RelativeAttention::addPathCommit(graph, layout, layout.pageSlots(), 1, tables, committed, SPLASH_TARGET_VERIFY_ROWS, b);
    });
  }
  // A layer's q/k norms and RoPE (PagedAttention::addProjection) for norms
  // stored as F32 or as bf16, of the family's epsilon.
  void queryKeyNorms(const std::string &where, uint32_t queryHeads, kv::Layout layout, AttentionVariant variant,
                     bool float32, double epsilon) {
    encode(where, true, [&](metal::CommandGraph &graph) {
      const metal::MetalBuffer &b = buffer_;
      const ops::NormWeights norms{b, float32, epsilon};
      const std::array sequences{PagedAttention::chunkParams(0, kv::kPageTokens, kv::kPageTokens, 1)};
      const LaneTable tables = laneTable({std::array{b}});
      PagedAttention::addProjection(graph, b, norms, norms, variant.rotated ? b : metal::MetalBuffer{},
                                    variant.rotated ? b : metal::MetalBuffer{}, b, SplashKvLayer{}, tables, sequences,
                                    {b, kv::kPageTokens}, queryHeads, layout, variant);
      const std::array<uint32_t, 1> committed{0};
      PagedAttention::addPathCommit(graph, layout, layout.pageSlots(), 1, tables, committed, SPLASH_TARGET_VERIFY_ROWS, b);
    });
  }

  // The pipelines no function of the library makes, each with the first plan
  // that names it, and the q/k norms that could not be encoded.
  [[nodiscard]] std::vector<std::string> failures() const {
    std::vector<std::string> failures = refused_;
    for (const auto &[name, where] : names_)
      if (!metal::BackendInstrumentation::hasFunction(backend_, name))
        failures.push_back("missing " + name + " (" + where + ")");
    return failures;
  }
  [[nodiscard]] size_t count() const noexcept { return names_.size(); }
  [[nodiscard]] uint64_t encoded() const noexcept { return encoded_; }
  [[nodiscard]] uint64_t refusedMixes() const noexcept { return refusedMixes_; }

private:
  // Holds every extent these plans check; one short fails with the extent.
  static constexpr uint64_t kBufferBytes = uint64_t{256} << 20;

  template <class Encode> void encode(const std::string &where, bool required, Encode encode) {
    metal::CommandGraph graph;
    try {
      encode(graph);
    } catch (const std::exception &error) {
      if (required) refused_.push_back("not encoded: " + where + ": " + error.what());
      else ++refusedMixes_;
      return;
    }
    ++encoded_;
    for (const metal::ComputeDispatch &dispatch : graph.dispatches()) names_.try_emplace(dispatch.pipelineName, where);
  }
  void add(metal::CommandGraph &graph, const Linear &linear, const LinearPlan &plan, const Projection &p,
           const Projection *gate) const {
    const Projection twin = twinOf(p, plan);
    const std::optional<Projection> gateTwin = gate ? std::optional(twinOf(*gate, plan)) : std::nullopt;
    LinearWorkload workload = plan.workload();
    workload.matrix = {twin.outputSize, twin.inputSize};
    const metal::MetalBuffer &b = buffer_;
    linear.add(graph, {b, b, b, b, {b, b, b, b, b}}, twin,
               Linear::plan(workload, plan.configuration(), plan.destination()), gateTwin ? &*gateTwin : nullptr);
  }
  // `p` over the one buffer: a segment of one column tile, or on the bf16
  // prefill tile of its own whole column tiles, as many as its planes and the
  // plan's rows of fp32 output find room for.
  [[nodiscard]] Projection twinOf(const Projection &p, const LinearPlan &plan) const {
    const std::vector<QuantizedSegment> &segments = p.blocks().segments;
    BlockWeights weights;
    uint32_t offset = 0;
    for (const QuantizedSegment &s : segments) {
      uint32_t columns = GGUF_TILE_COLUMNS;
      if (plan.configuration().tile == LinearTile::GgufPrefill && !s.isFloat()) {
        const QuantFormat &f = kQuantFormats[s.formatId];
        const uint64_t planes = uint64_t{s.inputSize} / 32 * std::max({f.plane0_bytes, f.plane1_bytes, f.meta_bytes}),
                       outputs = uint64_t{plan.storageRows()} * 4 * segments.size(),
                       most = std::min<uint64_t>(s.outputSize, kBufferBytes / std::max(planes, outputs));
        columns = std::max(columns, static_cast<uint32_t>(most / QUANT_TILE_ROWS * QUANT_TILE_ROWS));
      }
      QuantizedSegment q = s.isFloat() ? QuantizedSegment::rows(s.formatId, columns, s.inputSize, buffer_)
                                       : QuantizedSegment::planes(s.formatId, columns, s.inputSize, buffer_, buffer_, buffer_);
      q.columnOffset = std::exchange(offset, offset + columns);
      weights.segments.push_back(std::move(q));
    }
    return Projection(offset, p.inputSize, std::move(weights));
  }

  metal::MetalBackend backend_;
  metal::MetalBuffer buffer_;
  std::map<std::string, std::string> names_;
  std::vector<std::string> refused_;
  uint64_t encoded_ = 0, refusedMixes_ = 0;
};

// ---- Projections ----------------------------------------------------------

struct ProjectionCase final {
  std::string name;
  uint32_t n, k, segments;
};

// The projections of the anchors in linear_plan_test.mm and of each family:
// its GDN and attention inputs (whole and as fused segments), their outputs,
// the dense FFN's and the shared expert's gate/up and down, the head and the
// hyper-connection mixes. A matrix the plans refuse is a case too.
std::vector<ProjectionCase> projectionCases() {
  std::vector<ProjectionCase> cases{
      {"27b-down", 5120, 17408, 1},          {"35b-output", 2048, 4096, 1},
      {"35b-shared-gate-up", 512, 2048, 1},  {"27b-gate-up", 17408, 5120, 1},
      {"fused-two", 4096, 5120, 2},          {"27b-gdn-input", 16640, 5120, 3},
      {"27b-head", 248320, 5120, 1},         {"narrow-1024x256", 1024, 256, 1},
      {"narrow-1024x3072", 1024, 3072, 1},   {"27b-out", 5120, 6144, 1},
      {"27b-attention-input", 14336, 5120, 3}, {"35b-gdn-input", 12288, 2048, 2},
      {"35b-shared-down", 2048, 512, 1},     {"35b-head", 248320, 2048, 1},
      {"narrow-1024x5120", 1024, 5120, 1},   {"narrow-512x5120", 512, 5120, 1},
      {"narrow-1024x1024", 1024, 1024, 1},   {"flash-next-hyper-down", 320, 10240, 1},
      {"inkling-key", 1024, 2304, 1},
  };
  model::forEachFamily([&](const auto &family) {
    const std::string f(family.family);
    const uint32_t h = family.hiddenSize;
    const auto add = [&](const char *name, uint32_t n, uint32_t k, uint32_t segments) {
      if (!n || !k) return;
      for (const ProjectionCase &c : cases)
        if (c.n == n && c.k == k && c.segments == segments) return;
      cases.push_back({f + "-" + name, n, k, segments});
    };
    if (family.gdnLayerCount()) {
      add("gdn-input", family.packedGdnWidth, h, 1);
      add("gdn-input-fused", family.packedGdnWidth, h, 3);
      add("gdn-output", h, family.gdnValueHeads * family.gdnHeadDimension, 1);
    }
    add("attention-input", family.packedFullWidth, h, 1);
    add("attention-input-fused", family.packedFullWidth, h, 3);
    add("attention-output", h, family.attentionWidth, 1);
    add("ffn-gate-up", family.intermediateSize, h, 1);
    add("ffn-down", h, family.intermediateSize, 1);
    add("shared-gate-up", family.sharedExpertSlices * family.expertIntermediateSize, h, 1);
    add("shared-down", h, family.sharedExpertSlices * family.expertIntermediateSize, 1);
    add("head", family.vocabularySize, h, 1);
    if (family.hyperConnected()) {
      add("hyper-down", family.hyperRank, family.streamWidth(), 1);
      add("hyper-up", family.streamWidth(), family.hyperRank, 1);
    }
  });
  return cases;
}

// The formats of a projection's segments, in turn: each GGUF format alone and
// mixed units as the matrix GGUFs hold them (a UD quant's grid-lookup pair, a
// K-quant pair, Q2_K beside IQ3_XXS, a quantized unit with float segments).
struct FormatSet final {
  std::string name;
  std::vector<uint32_t> formats;
};
std::vector<FormatSet> formatSets() {
  std::vector<FormatSet> sets;
  for (uint32_t format = 0; format < GGUF_FMT_COUNT; ++format) sets.push_back({formatName(format), {format}});
  sets.push_back({"iq2_xs+iq3_xxs", {GGUF_FMT_IQ2XS, GGUF_FMT_IQ3XXS}});
  sets.push_back({"q4_k+q6_k", {GGUF_FMT_Q4K, GGUF_FMT_Q6K}});
  sets.push_back({"q2_k+iq3_xxs", {GGUF_FMT_Q2K, GGUF_FMT_IQ3XXS}});
  sets.push_back({"q4_k+f32", {GGUF_FMT_Q4K, QuantizedSegment::kFloat32}});
  return sets;
}

QuantizedSegment segment(uint32_t format, uint32_t n, uint32_t k) {
  return format == QuantizedSegment::kFloat32 ? QuantizedSegment::floats(n, k, {})
                                              : QuantizedSegment::planes(format, n, k, {}, {}, {});
}

// A projection of `c.segments` equal segments in the set's formats from the
// `first`-th on; planning reads only their geometry and formats.
Projection projection(const ProjectionCase &c, const FormatSet &set, size_t first = 0) {
  BlockWeights weights;
  const uint32_t width = c.n / c.segments;
  for (uint32_t s = 0; s < c.segments; ++s) {
    const uint32_t columns = s + 1 == c.segments ? c.n - width * s : width;
    QuantizedSegment q = segment(set.formats[(first + s) % set.formats.size()], columns, c.k);
    q.columnOffset = width * s;
    weights.segments.push_back(q);
  }
  return Projection(c.n, c.k, std::move(weights));
}

// A fused projection that writes KV can keep its decode reduction
// across batches without changing prompt plans or ordinary projections.
void checkDecodeMatrix() {
  const ExecutionPlans plans(device(10, 20), Int8Activations::Off);
  const Projection ordinary = projection({"qkv", 8704, 6656, 2}, {"q4_k", {GGUF_FMT_Q4K}});
  Projection stable = ordinary;
  stable.keepDecodeMatrix = true;
  const auto &decode = plans.decodeLinear();
  test::require(decode.plan(ordinary, 42).configuration().tile == LinearTile::GgufPrefill,
                "the ordinary fused plan should exercise the prefill crossover");
  for (uint32_t rows : {5u, 16u, 32u, 42u, 64u, 128u, 256u, 512u}) {
    test::require(decode.plan(stable, rows).configuration().tile == LinearTile::GgufMatrix,
                  "a KV projection switched decode reductions");
    test::require(plans.linear().plan(stable, rows).configuration() ==
                      plans.linear().plan(ordinary, rows).configuration(),
                  "a decode preference changed prompt projection");
  }
}

// Whether the case in the set's formats stands for a rotated PQ2_0 unit,
// whose int8 decode tiles take it (UnitFormats::decodeInt8Takes, which only a
// rotation's sign buffer sets, so the CPU plans from its formats).
bool rotatedUnit(const ProjectionCase &c, const FormatSet &set) {
  return set.formats == std::vector<uint32_t>{GGUF_FMT_PQ20} && c.k % GGUF_ROTATION_BLOCK == 0;
}
UnitFormats int8Formats(std::span<const Projection *const> projections) {
  UnitFormats unit = unitFormats(projections);
  unit.decodeInt8Takes = true;
  return unit;
}

std::string describe(const LinearPlan &plan) {
  const LinearConfig c = plan.configuration();
  const LinearScratchSize s = plan.scratchSize();
  std::ostringstream line;
  line << "tile " << unsigned(c.tile) << " splits " << c.splits << " spread " << c.spread << " one-pass "
       << c.oneGateUpPass << " sixteen " << c.sixteenRows << " storage " << plan.storageRows() << " input "
       << unsigned(plan.input()) << " scratch " << s.input << "/" << s.sums << "/" << s.partials << "/"
       << s.counters << "/" << s.rotated << " gate " << plan.gateScratchBytes();
  return line.str();
}

// The formats of a bf16 prefill plan (Linear::addGgufPrefill: a dispatch per
// format over its quantized segments' columns) whose dispatch runs on the
// shared stage (prefillSharesStage), each as " shared <format>", or short row
// groups alone where its rows would take whole ones (prefillWholeGroups), each
// as " short <format>"; none, nothing.
std::string bf16Prefill(const KernelCalibration &calibration, const LinearPlan &plan, const Projection &p) {
  const uint32_t rows = plan.workload().rows;
  if (plan.configuration().tile != LinearTile::GgufPrefill) return {};
  std::map<uint32_t, uint32_t> columns;
  for (const QuantizedSegment &s : p.blocks().segments)
    if (!s.isFloat()) columns[s.formatId] += s.outputSize;
  std::string line;
  for (const auto &[format, n] : columns)
    if (prefillSharesStage(calibration, format, rows, n, plan.workload().matrix.inputSize))
      line += " shared " + formatName(format);
    else if (gguf_prefill_most_whole_groups(rows) && !prefillWholeGroups(calibration, rows, n))
      line += " short " + formatName(format);
  return line;
}

// An int8 prefill plan's walk (int8PrefillWalk), as " walk <row tiles>", and
// its formats (Linear::addGgufPrefillInt8: a dispatch per format over its
// segments' columns) whose threadgroups stack row tiles (int8PrefillStack),
// each as " stack <format> <row tiles>"; nothing for another tile's plan. The
// dispatches take both (linear_plan_test int8PrefillStacks).
std::string int8Prefill(const KernelCalibration &calibration, const LinearPlan &plan, const Projection &p) {
  if (plan.configuration().tile != LinearTile::GgufPrefillInt8) return {};
  std::map<uint32_t, uint32_t> columns;
  for (const QuantizedSegment &s : p.blocks().segments) columns[s.formatId] += s.outputSize;
  std::string line = " walk " + std::to_string(int8PrefillWalk(calibration, plan.workload().rows, p.inputSize));
  for (const auto &[format, n] : columns)
    if (const uint32_t stack = int8PrefillStack(calibration, plan.workload().rows, n, p.inputSize, format); stack > 1)
      line += " stack " + formatName(format) + " " + std::to_string(stack);
  return line;
}

std::string describe(const LinearScratchSize &s) {
  std::ostringstream line;
  line << s.input << "/" << s.sums << "/" << s.partials << "/" << s.counters << "/" << s.rotated;
  return line.str();
}

constexpr uint32_t kPrefillRows[] = {1, 8, 9, 16, 17, 24, 32, 33, 48, 64, 65, 128, 512, 2048};
constexpr uint32_t kWideDecodeRows[] = {40, 48, 56, 64};
static_assert(kWideDecodeRows[std::size(kWideDecodeRows) - 1] == kMaximumDecodeTileRows);
// A decode step's rows, of one to eight lanes, at which a hyper-connection
// mix's down projection is planned.
constexpr uint32_t kHyperLowRows[] = {1, 2, 3, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128};

void projections(Golden &golden, const std::string &name, const ExecutionPlans &plans, Pipelines *library) {
  const Linear &linear = plans.linear();
  const std::vector<FormatSet> sets = formatSets();
  for (const ProjectionCase &c : projectionCases()) {
    Group &decode = golden.group(name, "projection-decode", c.name);
    Group &prefill = golden.group(name, "projection-prefill", c.name);
    Group &shapes = golden.group(name, "projection-shape", c.name);
    for (const FormatSet &set : sets) {
      const std::optional<Projection> p = [&]() -> std::optional<Projection> {
        try {
          return projection(c, set);
        } catch (const std::exception &) {
          return std::nullopt;
        }
      }();
      if (!p) continue;
      const Projection gate = projection(c, set, 1);
      // The line of the plan of `rows` rows, its pipelines looked up in the
      // library if there is one; a gate/up plan also runs the gate.
      // On `planner`: a decode step's plans.decodeLinear(), a prefill chunk's plans.linear().
      const auto planned = [&](const std::string &rows, const LinearWorkload &w, const Linear &planner) {
        const std::string line = set.name + " " + rows + " e" + std::to_string(unsigned(w.epilogue));
        const Projection *pair = w.epilogue == LinearEpilogue::GateUp ? &gate : nullptr;
        return line + ": " + attempt([&] {
                 const LinearPlan plan = planner.plan(w, *p, pair);
                 if (library) library->projection(name + " " + c.name + " " + line, planner, plan, *p, pair);
                 return describe(plan) + bf16Prefill(plans.calibration(), plan, *p) +
                        int8Prefill(plans.calibration(), plan, *p);
               });
      };
      for (uint32_t lanes = 1; lanes <= SPLASH_DEFAULT_LANES; ++lanes)
        for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp})
          decode.add(planned("lanes " + std::to_string(lanes),
                             {{c.n, c.k}, lanes * SPLASH_DRAFT_QUERY_ROWS, epilogue}, plans.decodeLinear()));
      // A decode step of five lanes or more, a verify block a lane up to a
      // step's most rows, past the decode tiles' rows: its projections' plans
      // and a gate/up pair's two passes (Linear::addSwiGlu).
      Group &step = golden.group(name, "projection-decode-step", c.name);
      for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH) |
                                     std::views::filter([](uint32_t count) { return count > SPLASH_DEFAULT_LANES; }))
        for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
          step.add(planned("lanes " + std::to_string(lanes),
                           {{c.n, c.k}, model::ExecutionLimits::stepRows(lanes), epilogue}, plans.decodeLinear()));
      // The decode tiles' plans past a decode step of four lanes of 8, up to their 64 rows.
      for (const uint32_t rows : kWideDecodeRows)
        for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp})
          decode.add(planned("rows " + std::to_string(rows), {{c.n, c.k}, rows, epilogue}, plans.decodeLinear()));
      for (const uint32_t rows : kPrefillRows)
        for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
          prefill.add(planned("rows " + std::to_string(rows), {{c.n, c.k}, rows, epilogue}, linear));
      // A rotated PQ2_0 unit's decode plans and their int8 activations
      // (rotatedUnit).
      if (rotatedUnit(c, set)) {
        Group &int8 = golden.group(name, "projection-decode-int8", c.name);
        std::vector<uint32_t> lines;
        for (uint32_t lanes = 1; lanes <= SPLASH_DEFAULT_LANES; ++lanes) lines.push_back(lanes);
        lines.insert(lines.end(), std::begin(kWideDecodeRows), std::end(kWideDecodeRows));
        for (const uint32_t line : lines)
          for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp}) {
            // Lanes of 8 rows up to a decode step's four, then the decode tiles' plans of more rows.
            const bool lanes = line <= SPLASH_DEFAULT_LANES;
            const LinearWorkload w{{c.n, c.k}, lanes ? line * SPLASH_DRAFT_QUERY_ROWS : line, epilogue};
            const bool pair = epilogue == LinearEpilogue::GateUp;
            const std::array<const Projection *, 2> units{&*p, pair ? &gate : nullptr};
            const std::array<UnitFormats, 2> tensors{int8Formats(std::span(&units[0], 1)),
                                                     int8Formats(std::span(&units[1], 1))};
            int8.add((lanes ? "lanes " : "rows ") + std::to_string(line) + " e" + std::to_string(unsigned(epilogue)) +
                     ": " +
                     attempt([&] {
                       const LinearConfig config = selectProjection(
                           plans.calibration(), plans.linear().int8Activations(), StepKind::Decode, w,
                           int8Formats(units),
                           pair ? std::span<const UnitFormats>(tensors) : std::span<const UnitFormats>{});
                       return describe(Linear::plan(w, config, FloatOutput::BFloat16)) + " int8 " +
                              std::to_string(config.decodeInt8);
                     }));
          }
      }
      // A hyper-connection mix's down projection, which runs the mix's low
      // step as its epilogue where its plain decode plan takes it
      // (Qwen4ExpTarget::addMix): those plans, and the rows where the step
      // runs apart.
      if (c.name.ends_with("hyper-down")) {
        Group &low = golden.group(name, "projection-hyper-low", c.name);
        for (const uint32_t rows : kHyperLowRows) {
          const bool takes =
              Linear::takesHyperLow(plans.decodeLinear().plan({{c.n, c.k}, rows, LinearEpilogue::None}, *p), *p);
          low.add(takes ? planned("rows " + std::to_string(rows), {{c.n, c.k}, rows, LinearEpilogue::HyperLow},
                                  plans.decodeLinear())
                        : set.name + " rows " + std::to_string(rows) + ": apart");
        }
      }
      // The arena bounds, which read the shape alone, and its rotated twin.
      for (const bool rotated : {false, true}) {
        ProjectionShape shape = p->shape();
        shape.rotated = rotated;
        std::string line = set.name + (rotated ? " rotated" : "") + ":";
        for (uint32_t lanes = 1; lanes <= SPLASH_DEFAULT_LANES; ++lanes)
          line += " storage " + attempt([&] {
            return std::to_string(linear.storageRows(lanes * SPLASH_DRAFT_QUERY_ROWS, shape));
          });
        line += " decode " + attempt([&] { return describe(linear.scratchSize(shape, kMaximumDecodeTileRows)); });
        line += " prefill " + attempt([&] { return describe(linear.scratchSize(shape, SPLASH_PREFILL_TOKEN_BUDGET)); });
        line += " gate-up " + attempt([&] {
                  return std::to_string(plans.decodeLinear().gateUpWorkspace(shape, kMaximumDecodeTileRows));
                });
        shapes.add(line);
      }
    }
    // Plans of the matrix without its projections' formats.
    Group &matrix = golden.group(name, "projection-matrix", c.name);
    for (uint32_t lanes = 1; lanes <= SPLASH_DEFAULT_LANES; ++lanes)
      for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp})
        matrix.add("lanes " + std::to_string(lanes) + " e" + std::to_string(unsigned(epilogue)) + ": " +
                   attempt([&] {
                     return describe(linear.plan(
                         {{c.n, c.k}, lanes * SPLASH_DRAFT_QUERY_ROWS, epilogue}));
                   }));
    for (const uint32_t rows : kPrefillRows)
      for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
        matrix.add("rows " + std::to_string(rows) + " e" + std::to_string(unsigned(epilogue)) + ": " +
                   attempt([&] {
                     return describe(linear.plan({{c.n, c.k}, rows, epilogue}));
                   }));
  }
}

// The float formats and quantized rows, and the columns, of float tiles.
constexpr uint32_t kFloatFormats[] = {QuantizedSegment::kFloat32, GGUF_FMT_BF16, GGUF_FMT_Q4K, GGUF_FMT_Q80,
                                      GGUF_FMT_AF8G64, GGUF_FMT_AF4G64};
constexpr uint32_t kFloatColumns[] = {8, 64, 96, 128, 256, 320, 512, 1024, 2048, 4096};

// The tile Linear::floatPlan picks for `rows` rows of 4096 inputs into `columns` columns of rows in `format`.
FloatTile floatTile(const Linear &linear, uint32_t rows, uint32_t columns, uint32_t format) {
  return linear.floatPlan(rows, QuantizedSegment::rows(format, columns, 4096, {})).tile;
}

// The float tile of rows x columns of each float format and quantized rows.
void floatTiles(Golden &golden, const std::string &name, const Linear &linear) {
  for (const uint32_t format : kFloatFormats) {
    Group &group = golden.group(name, "float-tile", formatName(format));
    for (const uint32_t columns : kFloatColumns) {
      std::string line = "columns " + std::to_string(columns) + ":";
      for (uint32_t rows = 1; rows <= 2048; rows += rows < 64 ? 1 : 16)
        line += floatTile(linear, rows, columns, format) == FloatTile::NeuralAccelerator ? 'a' : 's';
      group.add(line);
    }
  }
}

// ---- GDN ----------------------------------------------------------------------

// The rows, as ranges, of the runs of a prefill chunk whose GDN scan runs in
// blocks (GdnPrefillPlan::inBlocks), in each family's layer shapes.
void gdnScans(Golden &golden, const std::string &name, const ExecutionPlans &plans) {
  const GdnPrefillPlan plan = plans.gdnPrefill();
  for (const GdnShape &shape : test::familyGdnShapes()) {
    std::string line = plan.accelerators ? "in blocks:" : "in blocks on the ALUs:";
    bool last = false;
    for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET + 1; ++rows) {
      const bool blocks = rows <= SPLASH_PREFILL_TOKEN_BUDGET && plan.inBlocks(shape, rows);
      if (blocks != last) line += blocks ? ' ' + std::to_string(rows) + '-' : std::to_string(rows - 1);
      last = blocks;
    }
    golden
        .group(name, "gdn-prefill",
               "kh" + std::to_string(shape.keyHeads) + "-vh" + std::to_string(shape.valueHeads) + "-p" +
                   std::to_string(shape.packedWidth))
        .add(line);
  }
}

// ---- Hyper-connection mix norms -----------------------------------------------

// The rows each threadgroup of a hyper-connected target's mix norm of 1 to 65
// rows takes (ExecutionPlans::hyperNormGroupRows): a stream of one or two
// rows, or past 64 rows the whole row (0); with a library, the kernels of
// those of each width the norms are compiled for, combining or not.
void hyperNorms(Golden &golden, const std::string &name, const ExecutionPlans &plans, Pipelines *library) {
  std::string line = "group rows:";
  std::set<uint32_t> groups;
  for (uint32_t rows = 1; rows <= HYPER_CONNECTION_NORM_STREAM_ROWS + 1; ++rows) {
    const uint32_t group = plans.hyperNormGroupRows(rows);
    line += std::to_string(group);
    groups.insert(group);
  }
  golden.group(name, "hyper-norm", "group-rows").add(line);
  if (!library) return;
#define SPLASH_TEST_NORM_WIDTH(width) width,
  for (const uint32_t width : {HYPER_CONNECTION_NORM_WIDTHS(SPLASH_TEST_NORM_WIDTH)})
#undef SPLASH_TEST_NORM_WIDTH
    for (const uint32_t group : groups)
      for (const bool combines : {false, true})
        library->kernel(name + " hyper norm", hyperNormKernel(group, width, combines));
}

// ---- Dense projections -------------------------------------------------------

// The kernel of each projection of Inkling 2's vision tower (ops::DenseLinear),
// of bf16 weights and of Q8_0 ones, at its encoder's rows: an image's tokens
// or merged tokens, from a 2x2 grid to the most patches.
void denseProjections(Golden &golden, const std::string &name, const DeviceCapabilities &d, Pipelines *library) {
  struct Shape final {
    uint32_t outputs, inputs;
    DenseEpilogue epilogue;
    const char *name;
  };
  constexpr Shape kShapes[] = {{1024, 1280, DenseEpilogue::Residual, "patch"},
                               {3072, 1024, DenseEpilogue::None, "qkv"},
                               {1024, 1024, DenseEpilogue::ScaledResidual, "out"},
                               {4096, 1024, DenseEpilogue::GeluErf, "up"},
                               {1024, 4096, DenseEpilogue::ScaledResidual, "down"},
                               {4096, 4096, DenseEpilogue::GeluErf, "merger-up"},
                               {2304, 4096, DenseEpilogue::None, "merger-down"},
                               {1024, 1024, DenseEpilogue::GeluTanh, "gelu-tanh"}};
  const DenseLinear dense(d);
  for (const uint32_t format : {QuantizedSegment::kFloat32, GGUF_FMT_Q80}) {
    const std::string group = format == GGUF_FMT_Q80 ? "q80" : "bf16";
    Group &lines = golden.group(name, "dense-projection", group);
    for (const Shape &shape : kShapes)
      for (const uint32_t rows : {1U, 5U, 17U, 64U, 65U, 101U, 257U, 1025U, 4097U, 16385U}) {
        const std::string kernel = dense.kernel(rows, shape.outputs, shape.inputs, shape.epilogue, format);
        const std::string line = std::string(shape.name) + " " + std::to_string(rows) + ": " + kernel;
        lines.add(line);
        if (library) library->kernel(name + " dense " + group + " " + line, kernel);
        // A quantized projection's rows past its whole 32 (ops::DenseLinear).
        if (library && format != QuantizedSegment::kFloat32)
          library->kernel(name + " dense " + group + " " + line + " bounded", kernel + "_bounded");
      }
  }
}

// ---- MoE ------------------------------------------------------------------

// The formats of a target's MoE blocks, whose plans follow the routers'
// (moeRouterFormat) and little of their experts' (int8ExpertRoutings,
// matrixMoeSteps): Q4_K experts under F32 routers, and routers in BF16, in
// quantized rows and of mixed formats.
struct BlockFormats final {
  uint32_t gate, up, down, shared, router;
};
struct MoeFormatSet final {
  std::string name;
  std::vector<BlockFormats> blocks;
  // The suffix of the golden groups that hold its plans apart from the other
  // sets'; none: their groups.
  std::string groups{};
};
std::vector<MoeFormatSet> moeFormatSets() {
  constexpr uint32_t f32 = QuantizedSegment::kFloat32;
  std::vector<MoeFormatSet> sets;
  sets.push_back({formatName(GGUF_FMT_Q4K), std::vector<BlockFormats>(4, {GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q4K,
                                                                          GGUF_FMT_Q4K, f32})});
  sets.push_back({"router-bf16", std::vector<BlockFormats>(4, {GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q4K,
                                                               GGUF_FMT_Q4K, GGUF_FMT_BF16})});
  sets.push_back({"router-q8_0", std::vector<BlockFormats>(4, {GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q4K,
                                                               GGUF_FMT_Q4K, GGUF_FMT_Q80})});
  sets.push_back({"router-mixed", {{GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q4K, f32},
                                   {GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_BF16},
                                   {GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_BF16}}});
  // Experts of MLX 4 and 5 bits take the int8 prefill passes where the
  // device's plans run int8 activations and the family's routing has them
  // (moeInt8Experts); MLX 3-bit ones (Flint's), Q8_0 ones (which the dense
  // projections' int8 tile takes) and 4-bit experts beside other shared
  // experts keep bf16 activations.
  for (const uint32_t format : {GGUF_FMT_AF3G64, GGUF_FMT_AF4G64, GGUF_FMT_AF5G64, GGUF_FMT_Q80})
    sets.push_back(
        {formatName(format), std::vector<BlockFormats>(4, {format, format, format, format, GGUF_FMT_AF8G64})});
  sets.push_back({"af4g64-shared-q8_0", std::vector<BlockFormats>(4, {GGUF_FMT_AF4G64, GGUF_FMT_AF4G64, GGUF_FMT_AF4G64,
                                                                      GGUF_FMT_Q80, GGUF_FMT_AF8G64})});
  // Experts that decode by grid lookups (moeGridLookupExperts), whose steps
  // stop chaining their passes at fewer rows: their groups are their own.
  sets.push_back({formatName(GGUF_FMT_IQ3XXS),
                  std::vector<BlockFormats>(4, {GGUF_FMT_IQ3XXS, GGUF_FMT_IQ3XXS, GGUF_FMT_IQ3XXS, GGUF_FMT_Q80, f32}),
                  "-" + formatName(GGUF_FMT_IQ3XXS)});
  return sets;
}

// A family's blocks in a set's formats; a block without a shared expert
// (sharedSlices 0, Inkling-2-Mini's) has no shared segments, as a loaded one.
std::vector<BlockMoeWeights> moeBlocks(const MoeShape &shape, const MoeFormatSet &set) {
  const uint32_t h = shape.hiddenSize, n = shape.expertIntermediateSize, slots = shape.experts;
  const uint32_t sharedN = n * shape.sharedSlices;
  std::vector<BlockMoeWeights> blocks;
  for (const BlockFormats &f : set.blocks) {
    BlockMoeWeights block;
    block.router = QuantizedSegment::rows(f.router, shape.experts, h, {});
    block.gate.routed = segment(f.gate, slots * n, h);
    block.up.routed = segment(f.up, slots * n, h);
    block.down.routed = segment(f.down, slots * h, n);
    if (shape.sharedSlices) {
      block.gate.shared = segment(f.shared, sharedN, h);
      block.up.shared = segment(f.shared, sharedN, h);
      block.down.shared = segment(f.shared, h, sharedN);
    }
    blocks.push_back(std::move(block));
  }
  return blocks;
}

// The router format of the target's MoE blocks, and `shape` with what their
// experts' formats decide, as its loaded weights give them
// (QwenTargetGeometry::finish).
uint32_t takeFormats(MoeShape &shape, const std::vector<BlockMoeWeights> &blocks) {
  std::vector<const BlockMoeWeights *> pointers;
  for (const BlockMoeWeights &block : blocks) pointers.push_back(&block);
  shape.int8Experts = moeInt8Experts(shape, pointers);
  shape.gridLookupExperts = moeGridLookupExperts(pointers);
  return moeRouterFormat(pointers);
}

// moeInt8Experts takes the routings the int8 passes compile alone: a block
// whose six expert tensors, its shared slots' too, are af4g64 takes them
// under every MoE family's routing but Inkling-2-Mini's (no shared expert, a
// softcapped SwiGLU), and a block of Q8_0 under none.
void int8ExpertRoutings() {
  model::forEachFamily([&](const auto &family) {
    if (family.ffnKind != model::QwenFfnKind::SparseMoe) return;
    const MoeShape shape = family.moeBlockShape();
    const std::string name(family.family);
    const uint32_t h = shape.hiddenSize, n = shape.expertIntermediateSize, slots = shape.experts;
    for (const uint32_t format : {GGUF_FMT_AF4G64, GGUF_FMT_Q80}) {
      BlockMoeWeights block;
      block.gate = {segment(format, slots * n, h), segment(format, n, h)};
      block.up = {segment(format, slots * n, h), segment(format, n, h)};
      block.down = {segment(format, slots * h, n), segment(format, h, n)};
      const BlockMoeWeights *blocks[] = {&block};
      const bool takes = format == GGUF_FMT_AF4G64 && name != "Inkling-2-Mini";
      test::require(moeInt8Experts(shape, blocks) == takes, name + "'s " + formatName(format) + " experts " +
                                                               (takes ? "miss" : "take") + " the int8 passes");
    }
  });
}

// On Apple9 a MoE step of at most MOE_NARROW_ROWS (8) rows reads them in place
// (MoePlan::narrow), and one of 9 to 16 rows, a verify block or a short prefill
// chunk, gathers them onto 8-row tiles, as its rows route at most once per
// expert.
void narrowMoeSteps() {
  for (const auto [family, cores] : kDevices) {
    if (family != 9) continue;
    const ExecutionPlans plans(device(family, cores), Int8Activations::On);
    model::forEachFamily([&](const auto &f) {
      if (f.ffnKind != model::QwenFfnKind::SparseMoe) return;
      const MoeShape shape = f.moeBlockShape();
      for (uint32_t rows = 1; rows <= SPLASH_TARGET_VERIFY_ROWS; ++rows)
        for (const StepKind step : {StepKind::Decode, StepKind::Prefill}) {
          const MoePlan plan = plans.moe(shape, QuantizedSegment::kFloat32, rows, step);
          test::require(plan.narrow() == (rows <= MOE_NARROW_ROWS) && plan.tileRows() == 8,
                        std::to_string(family) + "," + std::to_string(cores) + " " + std::string(f.family) + ": a " +
                            (step == StepKind::Decode ? "decode step" : "prefill chunk") + " of " +
                            std::to_string(rows) + " rows runs " + std::to_string(plan.tileRows()) + "-row tiles, " +
                            (plan.narrow() ? "in place" : "gathered"));
        }
    });
  }
}

// A MoE step runs its expert passes chained in one dispatch
// (MoeConfig::chainedPasses): on Apple9 a decode step of up to the decode
// tiles' 64 rows, on 32-row tiles and on 8-row ones up to 32 rows; on Apple10
// and Apple11 any step of up to MoeCalibration::matrixChainedRows rows, of grid
// lookup experts up to gridChainedRows. Other steps run them apart.
void chainedMoeSteps() {
  for (const auto [family, cores] : kDevices) {
    const ExecutionPlans plans(device(family, cores), Int8Activations::On);
    const MoeCalibration &moe = plans.calibration().moe;
    model::forEachFamily([&](const auto &f) {
      if (f.ffnKind != model::QwenFfnKind::SparseMoe) return;
      MoeShape shape = f.moeBlockShape();
      for (const bool grid : {false, true}) {
        shape.gridLookupExperts = grid;
        const uint32_t most = family < 10 ? kMaximumDecodeTileRows : grid ? moe.gridChainedRows : moe.matrixChainedRows;
        for (const StepKind step : {StepKind::Decode, StepKind::Prefill})
          for (uint32_t rows = 1; rows <= 2 * most; ++rows) {
            const MoeConfig c = plans.moe(shape, QuantizedSegment::kFloat32, rows, step).configuration();
            const bool chains =
                rows <= most && (family >= 10 || (step == StepKind::Decode &&
                                                  (c.expertTile == MoeExpertTile::M32 || rows <= 32)));
            test::require(c.chainedPasses == chains,
                          std::to_string(family) + "," + std::to_string(cores) + " " + std::string(f.family) + ": a " +
                              (step == StepKind::Decode ? "decode step" : "prefill chunk") + " of " +
                              std::to_string(rows) + " rows of " + (grid ? "grid lookup" : "other") + " experts on " +
                              std::to_string(unsigned(c.expertTile)) + "-row tiles runs its passes " +
                              (c.chainedPasses ? "chained" : "apart"));
          }
      }
    });
  }
}

// On Apple10 and Apple11 every MoE step runs the matrix tile on bf16 rows
// (MoeConfig::matrixTile), which it reads in place, a prefill chunk on a decode
// step's plan of its rows. Not on Apple9, nor in a target of oQh experts, whose
// passes rotate each expert's rows (of the one routing such experts have, a
// softmax router with one shared slice: ops/MoE.cpp, validate).
void matrixMoeSteps() {
  for (const auto [family, cores] : kDevices) {
    const ExecutionPlans plans(device(family, cores), Int8Activations::On);
    model::forEachFamily([&](const auto &f) {
      if (f.ffnKind != model::QwenFfnKind::SparseMoe) return;
      for (const bool oqh : {false, true}) {
        MoeShape shape = f.moeBlockShape();
        if (oqh && (shape.router != MoeRouter::Softmax || shape.sharedSlices != 1)) continue;
        shape.trellisExperts = oqh;
        const bool matrix = family >= 10 && !oqh;
        for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; rows += rows < 128 ? 1 : 64) {
          const MoePlan decode = plans.moe(shape, QuantizedSegment::kFloat32, rows, StepKind::Decode),
                        prefill = plans.moe(shape, QuantizedSegment::kFloat32, rows, StepKind::Prefill);
          for (const MoePlan &plan : {decode, prefill})
            test::require(plan.configuration().matrixTile == matrix && plan.readsInPlace() == (matrix || plan.narrow()),
                          std::to_string(family) + "," + std::to_string(cores) + " " + std::string(f.family) +
                              (oqh ? " of oQh experts" : "") + ": a step of " + std::to_string(rows) + " rows " +
                              (plan.configuration().matrixTile ? "runs" : "misses") + " the matrix tile");
          test::require(!matrix || decode.configuration() == prefill.configuration(),
                        std::to_string(family) + "," + std::to_string(cores) + " " + std::string(f.family) +
                            ": a prefill chunk of " + std::to_string(rows) + " rows leaves a decode step's plan");
        }
      }
    });
  }
}

// A MoE step's router lies its grid with the row tiles on x (FloatPlan::rowsFirst) from
// 2.5 MiB of rows on the Apple9 GPUs measured, of up to ten cores, whatever the
// router's format and the step: from 640 rows of 2048 inputs, 512 of 2560 and
// 427 of 3072. On no other GPU.
void routerGrids() {
  for (const auto [family, cores] : kDevices) {
    const ExecutionPlans plans(device(family, cores), Int8Activations::On);
    const bool measured = family == 9 && plans.calibration().cores <= kApple9SmallGpuCores;
    for (const auto &[inputs, first] : {std::pair{2048U, 640U}, {2560U, 512U}, {3072U, 427U}}) {
      const MoeShape shape{inputs, 256, 8, 512};
      for (const uint32_t format : {uint32_t{GGUF_FMT_BF16}, QuantizedSegment::kFloat32})
        for (const uint32_t rows : {1U, 64U, first - 1, first, 2048U})
          for (const StepKind step : {StepKind::Prefill, StepKind::Decode}) {
            if (step == StepKind::Decode && rows > SPLASH_MAXIMUM_STEP_ROWS) continue;
            test::require(plans.moe(shape, format, rows, step).configuration().router.rowsFirst ==
                              (measured && rows >= first),
                          std::to_string(family) + "," + std::to_string(cores) + ": the router's grid over " +
                              std::to_string(rows) + " rows of " + std::to_string(inputs) + " inputs lies the wrong way");
          }
    }
  }
}

std::string describe(const MoePlan &plan) {
  const MoeConfig c = plan.configuration();
  std::ostringstream line;
  line << "tile " << unsigned(c.expertTile) << " router " << unsigned(c.router.tile)
       << (c.router.rowsFirst ? " rows-first" : "") << " int8 " << c.int8Passes << " narrow " << plan.narrow()
       << " chained " << c.chainedPasses << (c.matrixTile ? " matrix" : "")
       << (c.downColumnTiles > 1 ? " down " + std::to_string(c.downColumnTiles) : "") << " tiles "
       << plan.maximumTiles() << " workspace";
  for (const auto field : kMoeWorkspaceFields) line << " " << plan.workspace().*field;
  return line.str();
}
std::string describe(const MoeWorkspace &workspace) {
  std::string line;
  for (const auto field : kMoeWorkspaceFields) line += " " + std::to_string(workspace.*field);
  return line;
}

void moePlans(Golden &golden, const std::string &name, const ExecutionPlans &plans) {
  const std::vector<MoeFormatSet> sets = moeFormatSets();
  model::forEachFamily([&](const auto &family) {
    if (family.ffnKind != model::QwenFfnKind::SparseMoe) return;
    for (const MoeFormatSet &set : sets) {
      const std::string f = std::string(family.family) + set.groups;
      MoeShape shape = family.moeBlockShape();
      const uint32_t routerFormat = takeFormats(shape, moeBlocks(shape, set));
      Group &decode = golden.group(name, "moe-decode", f);
      Group &prefill = golden.group(name, "moe-prefill", f);
      Group &workspace = golden.group(name, "moe-workspace", f);
      for (uint32_t lanes = 1; lanes <= SPLASH_DEFAULT_LANES; ++lanes)
        decode.add(set.name + " lanes " + std::to_string(lanes) + ": " +
                   attempt([&] { return describe(plans.moe(shape, routerFormat, lanes * 8, StepKind::Decode)); }));
      // A decode step of a verify block a lane, up to a step's most rows,
      // planned as a decode step: no int8 passes.
      Group &step = golden.group(name, "moe-decode-step", f);
      for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH))
        step.add(set.name + " lanes " + std::to_string(lanes) + ": " + attempt([&] {
                   return describe(
                       plans.moe(shape, routerFormat, model::ExecutionLimits::stepRows(lanes), StepKind::Decode));
                 }));
      for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; rows += rows < 128 ? 1 : 16)
        prefill.add(set.name + " rows " + std::to_string(rows) + ": " +
                    attempt([&] { return describe(plans.moe(shape, routerFormat, rows, StepKind::Prefill)); }));
      for (const uint32_t rows : {64U, 512U, uint32_t{SPLASH_PREFILL_TOKEN_BUDGET}})
        workspace.add(set.name + " up to " + std::to_string(rows) + " rows:" +
                      attempt([&] { return describe(plans.moeWorkspace(shape, routerFormat, rows, StepKind::Prefill)); }));
    }
  });
}

// ---- Attention ------------------------------------------------------------

std::string describe(const metal::DispatchSize &size) {
  return std::to_string(size.x) + "x" + std::to_string(size.y) + "x" + std::to_string(size.z);
}
std::string describe(const AttentionWorkspace &workspace) {
  return std::to_string(workspace.partialsBytes) + "/" + std::to_string(workspace.statisticsBytes);
}
std::string describe(const AttentionPlan &plan) {
  std::string line = plan.splitPipeline() + " " + plan.reducePipeline() + " splits ";
  for (const AttentionPlan::Sequence &sequence : plan.sequences())
    line += std::to_string(sequence.splits) + (&sequence == &plan.sequences().back() ? "" : ",");
  for (const AttentionPlan::Dispatch &dispatch : plan.dispatches()) {
    line += " [" + std::to_string(dispatch.sequences) + " tiles " + std::to_string(dispatch.tiles) + " groups " +
            describe(plan.splitGroups(dispatch));
    if (!plan.chunk) line += " " + describe(plan.reduceGroups(dispatch));
    // A chunk's reduces: one of each sequence of several splits.
    for (const AttentionPlan::Sequence &sequence :
         plan.sequences().subspan(dispatch.first, plan.chunk ? dispatch.sequences : 0))
      if (sequence.splits > 1) line += " " + describe(plan.chunkReduceGroups(sequence));
    line += "]";
  }
  if (plan.chunk) line += " last row splits " + std::to_string(plan.sequences().back().lastSplits);
  // What the device picks a decode step's splits by, and its picks of lanes
  // that hold every row of their cap, and of one that does beside others of a
  // row or two, as paged-attention-plan checks them against the device's.
  if (const auto &step = plan.stepSplits()) {
    line += " device " + std::to_string(step->tile.cores) + "/" + std::to_string(step->tile.resident) + " " +
            std::to_string(step->tile.split_ns) + "/" + std::to_string(step->tile.page_ns) + "/" +
            std::to_string(step->tile.core_page_ns) + "/" + std::to_string(step->tile.queue_pages) + " slots " +
            std::to_string(step->slots) + " parts " + std::to_string(step->parts);
    for (const bool full : {true, false}) {
      SplashAttentionStepParams held = *step;
      std::vector<SplashLaneRows> layout;
      for (uint32_t lane = 0; lane < step->lanes; ++lane) {
        const uint32_t rows = full || !lane ? step->lane_cap : std::min(1 + lane % 2, step->lane_cap);
        layout.push_back({held.rows, rows});
        held.rows += rows;
      }
      line += full ? " full " : " uneven ";
      for (const uint32_t splits : test::listedSplits(held, layout).splits) line += std::to_string(splits) + ",";
      line.pop_back();
    }
  }
  return line + " workspace " + describe(plan.workspace()) + " sparse " + std::to_string(plan.sparse) + " sinks " +
         std::to_string(plan.sinks);
}

std::string describe(const RelativeAttentionPlan &plan) {
  std::string line = plan.pipeline() + " splits ";
  for (const RelativeAttentionPlan::Sequence &sequence : plan.sequences())
    line += std::to_string(sequence.splits) + (sequence.passes > 1 ? "x" + std::to_string(sequence.passes) : "") +
            (&sequence == &plan.sequences().back() ? "" : ",");
  for (const RelativeAttentionPlan::Dispatch &dispatch : plan.dispatches())
    line += " [" + std::to_string(dispatch.sequences) + " slots " + std::to_string(dispatch.slots) + "]";
  return line + " workspace " + describe(plan.workspace());
}

// A sequence of `rows` rows after `history` tokens, staged in whole KV
// blocks.
kv::ChunkedPrefillParams sequenceOf(uint32_t history, uint32_t rows) {
  return PagedAttention::chunkParams(history, rows, (rows + kv::kPageTokens - 1) / kv::kPageTokens * kv::kPageTokens,
                                     (history + rows + kv::kPageTokens - 1) / kv::kPageTokens);
}
// The plan of a prompt chunk of one sequence, in a prompt chunk's workspace,
// and of a decode step's lanes of `laneCap` rows at most after each of
// `histories`, in theirs.
AttentionPlan chunkPlan(const ExecutionPlans &plans, uint32_t rows, uint32_t history, uint32_t heads,
                        const kv::Layout &layout, AttentionVariant v) {
  const std::array sequence{sequenceOf(history, rows)};
  return plans.attention(sequence, heads, layout, plans.sequenceAttentionWorkspace(heads, layout), StepKind::Prefill,
                         v);
}
AttentionPlan stepPlan(const ExecutionPlans &plans, std::span<const uint32_t> histories, uint32_t laneCap, uint32_t heads,
                       const kv::Layout &layout, AttentionVariant v) {
  std::vector<kv::ChunkedPrefillParams> lanes;
  for (const uint32_t history : histories) lanes.push_back(sequenceOf(history, laneCap));
  return plans.attention(lanes, heads, layout,
                         plans.stepAttentionWorkspace(heads, layout, static_cast<uint32_t>(lanes.size())),
                         StepKind::Decode, v);
}

// The rows and the tokens of history the attention plans are planned at.
constexpr uint32_t kAttentionRows[] = {1, 7, 8, 64, 255, 256, 300, 512, 1024, 2048};
constexpr uint32_t kAttentionHistories[] = {0, 1, 511, 2047, 4096, 32768, 65536, 131072, 262144};

// The relative attention (ops::RelativeAttention) plans of a layout it
// stores, as chunkPlan's and stepPlan's: a decode step's of lanes of
// `laneCap` rows.
RelativeAttentionPlan relativeChunkPlan(const ExecutionPlans &plans, uint32_t rows, uint32_t history,
                                        const kv::Layout &layout, RelativeAttentionVariant v) {
  const std::array sequence{sequenceOf(history, rows)};
  return RelativeAttention::plan(sequence, layout, plans.calibration().attention, plans.linear().int8Activations(),
                                 RelativeAttention::sequenceWorkspace(layout), v);
}
RelativeAttentionPlan relativeStepPlan(const ExecutionPlans &plans, std::span<const uint32_t> histories,
                                       uint32_t laneCap, const kv::Layout &layout, RelativeAttentionVariant v) {
  std::vector<kv::ChunkedPrefillParams> lanes;
  for (const uint32_t history : histories) lanes.push_back(sequenceOf(history, laneCap));
  return RelativeAttention::plan(lanes, layout, plans.calibration().attention, plans.linear().int8Activations(),
                                 RelativeAttention::stepWorkspace(layout, static_cast<uint32_t>(lanes.size())), v,
                                 StepKind::Decode);
}

// Whether a family's layers attend through relative attention, and the
// variants they attend in, as its layout states them
// (QwenHybridLayout::relativeAttention).
template <class Family> bool relativeAttention(const Family &family) {
  return !family.relativeAttention().empty() && RelativeAttention::stores(family.kvLayout());
}
template <class Family> std::vector<RelativeAttentionVariant> relativeVariants(const Family &family) {
  const auto variants = family.relativeAttention();
  return std::vector<RelativeAttentionVariant>(variants.begin(), variants.end());
}

// The variants a family's attention layers run (QwenTargetGeometry::attentionVariant):
// none for a family whose layers attend through relative attention.
template <class Family> std::vector<AttentionVariant> attentionVariants(const Family &family) {
  std::vector<AttentionVariant> variants;
  if (!family.relativeAttention().empty()) return variants;
  const kv::Layout base = family.kvLayout();
  for (uint32_t a = 0; a < base.attentionLayers; ++a) {
    const AttentionVariant v{.rotated = a >= 64 || !(family.unrotatedLayers >> a & 1),
                             .windowTokens = base.windowed(a) ? base.windowTokens : 0};
    if (std::find(variants.begin(), variants.end(), v) == variants.end()) variants.push_back(v);
  }
  return variants;
}

// A verify's lanes after `history` tokens: the first of several after half.
std::vector<uint32_t> verifyHistories(uint32_t lanes, uint32_t history) {
  std::vector<uint32_t> each(lanes, history);
  if (lanes > 1) each.front() = history / 2;
  return each;
}

void attentionPlans(Golden &golden, const std::string &name, const ExecutionPlans &plans, Pipelines *library) {
  model::forEachFamily([&](const auto &family) {
    if (!family.relativeAttention().empty()) return;
    const std::string f(family.family);
    const std::vector<AttentionVariant> variants = attentionVariants(family);
    const kv::Layout base = family.kvLayout();
    Group &sharedPrefill = golden.group(name, "attention-prefill", f);
    Group &sharedVerify = golden.group(name, "attention-verify", f);
    // A verify of five to eight lanes.
    Group &sharedVerifyWide = golden.group(name, "attention-verify-wide", f);
    Group &sharedWorkspace = golden.group(name, "attention-workspace", f);
    // A format beyond INT8 and BF16 (the family's own, kvFormats) has groups
    // of its own, named family-format; a format the family does not take
    // plans nothing.
    for (const kv::FormatFacts &facts : kv::kFormatFacts) {
      const kv::Format format = facts.format;
      kv::Layout layout = base;
      layout.format = format;
      const std::string fmt(facts.name);
      if (!(family.kvFormats & kv::formatBit(format))) {
        bool refused = false;
        try {
          (void)chunkPlan(plans, 64, 0, family.attentionQueryHeads, layout, variants.front());
        } catch (const std::invalid_argument &) {
          refused = true;
        }
        if (!refused) throw std::runtime_error(f + " planned an attention over " + fmt + " pages it does not take");
        continue;
      }
      const bool own = !(kv::kElementFormats & kv::formatBit(format));
      const std::string group = f + "-" + fmt;
      Group &prefill = own ? golden.group(name, "attention-prefill", group) : sharedPrefill;
      Group &verify = own ? golden.group(name, "attention-verify", group) : sharedVerify;
      Group &verifyWide = own ? golden.group(name, "attention-verify-wide", group) : sharedVerifyWide;
      Group &workspace = own ? golden.group(name, "attention-workspace", group) : sharedWorkspace;
      for (const AttentionVariant &v : variants) {
        const std::string variant =
            fmt + (v.rotated ? " rope" : " nope") + " window " + std::to_string(v.windowTokens);
        // The line of a plan, its pipelines looked up in the library if
        // there is one.
        const auto planned = [&](const std::string &line, const auto &plan) {
          return line + ": " + attempt([&] {
                   const AttentionPlan selected = plan();
                   if (library) library->attention(name + " " + f + " " + line, selected);
                   return describe(selected);
                 });
        };
        for (const uint32_t rows : kAttentionRows)
          for (const uint32_t history : kAttentionHistories)
            prefill.add(planned(variant + " rows " + std::to_string(rows) + " history " + std::to_string(history), [&] {
              return chunkPlan(plans, rows, history, family.attentionQueryHeads, layout, v);
            }));
        for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH))
          for (const uint32_t history : kAttentionHistories)
            for (const uint32_t laneCap : {uint32_t{SPLASH_DRAFT_QUERY_ROWS}, uint32_t{SPLASH_TARGET_VERIFY_ROWS}}) {
              const std::vector<uint32_t> each = verifyHistories(lanes, history);
              (lanes <= SPLASH_DEFAULT_LANES ? verify : verifyWide)
                  .add(planned(variant + " lanes " + std::to_string(lanes) + " of " + std::to_string(laneCap) +
                                   " rows history " + std::to_string(history),
                               [&] { return stepPlan(plans, each, laneCap, family.attentionQueryHeads, layout, v); }));
            }
        // The q/k norms of each type the family's loaders store (test::familyNorms).
        const auto ofFamily = [&](const auto &other) { return std::string_view(other.family) == f; };
        if (library)
          for (const bool float32 : test::normsOfFamilies(ofFamily))
            library->queryKeyNorms(name + " " + f + " " + variant + (float32 ? " f32" : " bf16") + " norms",
                                   family.attentionQueryHeads, layout, v, float32, family.rmsEpsilon);
      }
      workspace.add(fmt + " prefill chunk: " + attempt([&] {
                      return describe(plans.sequenceAttentionWorkspace(family.attentionQueryHeads, layout));
                    }));
      for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH))
        workspace.add(fmt + " decode step of " + std::to_string(lanes) + " lanes: " + attempt([&] {
                        return describe(plans.stepAttentionWorkspace(family.attentionQueryHeads, layout, lanes));
                      }));
    }
  });
}

// The relative attention (ops::RelativeAttention) of each family whose
// layers attend through it, in the groups attentionPlans fills for the shared
// attention's families, at the same rows, histories and lanes: a prompt
// chunk's plans and a decode step's, of lanes of the narrow cap and of a
// verify block's rows, in each variant its layers attend in (named by its
// window), in INT8 and BF16 pages, its workspaces, and with a library its
// pipelines, its pages' store and their path commit.
void relativeAttentionPlans(Golden &golden, const std::string &name, const ExecutionPlans &plans,
                            Pipelines *library) {
  model::forEachFamily([&](const auto &family) {
    if (!relativeAttention(family)) return;
    const std::string f(family.family);
    Group &prefill = golden.group(name, "attention-prefill", f);
    Group &verify = golden.group(name, "attention-verify", f);
    Group &verifyWide = golden.group(name, "attention-verify-wide", f);
    Group &workspace = golden.group(name, "attention-workspace", f);
    for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
      kv::Layout layout = family.kvLayout();
      layout.format = format;
      const std::string fmt = format == kv::Format::Int8 ? "int8" : "bf16";
      for (const RelativeAttentionVariant &v : relativeVariants(family)) {
        const uint32_t window = v.windowTokens;
        const std::string variant = fmt + " relative window " + std::to_string(window);
        const auto planned = [&](const std::string &line, const auto &plan) {
          return line + ": " + attempt([&] {
                   const RelativeAttentionPlan selected = plan();
                   if (library) library->attention(name + " " + f + " " + line, selected);
                   return describe(selected);
                 });
        };
        for (const uint32_t rows : kAttentionRows)
          for (const uint32_t history : kAttentionHistories)
            prefill.add(planned(variant + " rows " + std::to_string(rows) + " history " + std::to_string(history),
                                [&] { return relativeChunkPlan(plans, rows, history, layout, v); }));
        for (const uint32_t cap : {uint32_t{SPLASH_DRAFT_QUERY_ROWS}, uint32_t{SPLASH_TARGET_VERIFY_ROWS}})
          for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH))
            for (const uint32_t history : kAttentionHistories) {
              const std::vector<uint32_t> each = verifyHistories(lanes, history);
              (lanes <= SPLASH_DEFAULT_LANES ? verify : verifyWide)
                  .add(planned(variant + " rows " + std::to_string(cap) + " lanes " + std::to_string(lanes) +
                                   " history " + std::to_string(history),
                               [&] { return relativeStepPlan(plans, each, cap, layout, v); }));
            }
      }
      if (library) library->relativePages(name + " " + f + " " + fmt + " relative pages", layout);
      workspace.add(fmt + " prefill chunk: " +
                    attempt([&] { return describe(RelativeAttention::sequenceWorkspace(layout)); }));
      for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH))
        workspace.add(fmt + " decode step of " + std::to_string(lanes) + " lanes: " +
                      attempt([&] { return describe(RelativeAttention::stepWorkspace(layout, lanes)); }));
    }
  });
}

// ---- Int8 activations off -------------------------------------------------

// Whether `plan` is the configuration `int8` in bf16 activations: the int8
// prefill tile's chunk on the tile a decode step of its rows runs, the matrix
// or the prefill tile; a decode plan off the int8 decode tiles, but one of more
// rows than kMaximumStagedRows (a rotated PQ2_0 unit's, on the staged tile's
// configuration of 128 rows) on the prefill tile.
LinearConfig bf16(LinearConfig config) {
  config.decodeInt8 = false;
  return config;
}
bool bf16Twin(const LinearConfig &int8, const LinearConfig &plan, uint32_t rows) {
  const LinearConfig prefill{.tile = LinearTile::GgufPrefill};
  if (int8.tile == LinearTile::GgufPrefillInt8) return plan.tile == LinearTile::GgufMatrix || plan == prefill;
  return plan == bf16(int8) || (int8.decodeInt8 && rows > kMaximumStagedRows && plan == prefill);
}

// An attention plan's line with bf16 queries: its INT8-query entries (q8q) as
// the INT8 pages' bf16-query ones (q8).
std::string bf16Queries(std::string line) {
  for (size_t at = line.find("q8q_"); at != std::string::npos; at = line.find("q8q_", at)) line.replace(at, 4, "q8_");
  return line;
}

// A plan's configuration, or what planning it threw.
template <class F> std::variant<LinearConfig, std::string> configuration(F plan) {
  try {
    return plan().configuration();
  } catch (const std::exception &error) {
    return std::string(error.what());
  }
}

// The plans that run each int8-activation path with int8 activations on.
struct Int8Paths final {
  uint64_t prefillTile = 0, decode = 0, queries = 0;
};

// With int8 activations off every plan of the golden's cases is its plan with
// them on in bf16 activations, and nothing else of it moves: no chunk runs the
// int8 prefill tile, no decode plan the int8 decode tiles, no attention plan
// scores INT8 queries and no prefill bound holds int8 codes or scales. A MoE
// plan's int8 passes with them off are model_execution_plan_test's
// (checkMoeInt8Passes); float-tile selection reads no setting. Counts the
// plans with them on that run each path.
Int8Paths int8ActivationsOff(const std::string &name, const ExecutionPlans &on, const ExecutionPlans &off) {
  Int8Paths paths;
  const auto expect = [&](bool holds, const std::string &what) {
    if (!holds) throw std::runtime_error(name + ": with int8 activations off, " + what);
  };
  // Off's plan is on's in bf16 activations, or both refuse the workload.
  const auto compare = [&](const std::variant<LinearConfig, std::string> &withInt8,
                           const std::variant<LinearConfig, std::string> &without, uint32_t rows,
                           const std::string &what) {
    if (const auto *refused = std::get_if<std::string>(&withInt8)) {
      expect(without == withInt8, what + " does not refuse as with them on (" + *refused + ")");
      return;
    }
    const LinearConfig config = std::get<LinearConfig>(withInt8);
    paths.prefillTile += config.tile == LinearTile::GgufPrefillInt8;
    paths.decode += config.decodeInt8;
    const auto *bf16Plan = std::get_if<LinearConfig>(&without);
    expect(bf16Plan && bf16Twin(config, *bf16Plan, rows), what + " is not its plan with them on in bf16 activations");
  };
  const std::vector<FormatSet> sets = formatSets();
  for (const ProjectionCase &c : projectionCases()) {
    for (const FormatSet &set : sets) {
      const std::optional<Projection> p = [&]() -> std::optional<Projection> {
        try {
          return projection(c, set);
        } catch (const std::exception &) {
          return std::nullopt;
        }
      }();
      if (!p) continue;
      const Projection gate = projection(c, set, 1);
      const std::string label = c.name + " " + set.name;
      for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH))
        for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp}) {
          const LinearWorkload w{{c.n, c.k}, lanes * SPLASH_DRAFT_QUERY_ROWS, epilogue};
          const Projection *g = epilogue == LinearEpilogue::GateUp ? &gate : nullptr;
          compare(configuration([&] { return on.linear().plan(w, *p, g); }),
                  configuration([&] { return off.linear().plan(w, *p, g); }), w.rows, label + " decode");
          if (!rotatedUnit(c, set)) continue;
          const std::array<const Projection *, 2> units{&*p, g};
          const std::array<UnitFormats, 2> tensors{int8Formats(std::span(&units[0], 1)),
                                                   int8Formats(std::span(&units[1], 1))};
          const std::span<const UnitFormats> pair =
              g ? std::span<const UnitFormats>(tensors) : std::span<const UnitFormats>{};
          const auto rotated = [&](const ExecutionPlans &plans) {
            return configuration([&] {
              return Linear::plan(w,
                                  selectProjection(plans.calibration(), plans.linear().int8Activations(),
                                                   StepKind::Decode, w, int8Formats(units), pair),
                                  FloatOutput::BFloat16);
            });
          };
          compare(rotated(on), rotated(off), w.rows, label + " rotated decode");
        }
      for (const uint32_t rows : kPrefillRows)
        for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate}) {
          const LinearWorkload w{{c.n, c.k}, rows, epilogue};
          compare(configuration([&] { return on.linear().plan(w, *p); }),
                  configuration([&] { return off.linear().plan(w, *p); }), rows, label + " prefill");
        }
      // The bound holds the decode tiles' tables of its plans of up to 64
      // rows either way, and the int8 codes and scales with them on.
      const std::string bound =
          attempt([&] { return describe(off.linear().scratchSize(p->shape(), SPLASH_PREFILL_TOKEN_BUDGET)); });
      expect(bound == attempt([&] {
               LinearScratchSize bf16Bound = on.linear().scratchSize(p->shape(), SPLASH_PREFILL_TOKEN_BUDGET);
               const LinearScratchSize tables = on.linear().scratchSize(p->shape(), kMaximumDecodeTileRows);
               bf16Bound.input = tables.input;
               bf16Bound.sums = tables.sums;
               return describe(bf16Bound);
             }),
             label + "'s prefill bound " + bound + " is not its bound with them on less the int8 codes and scales");
    }
  }
  model::forEachFamily([&](const auto &family) {
    const std::string f(family.family);
    const uint32_t heads = family.attentionQueryHeads;
    // On's plan line, counting its INT8 queries, against off's.
    const auto compareLines = [&](const std::string &withInt8, const std::string &without) {
      paths.queries += withInt8.find("q8q_") != std::string::npos;
      expect(without == bf16Queries(withInt8), f + "'s attention plan " + without +
                                                    " is not its plan with them on with bf16 queries");
    };
    for (const kv::FormatFacts &facts : kv::kFormatFacts) {
      if (!(family.kvFormats & kv::formatBit(facts.format))) continue;
      kv::Layout layout = family.kvLayout();
      layout.format = facts.format;
      for (const AttentionVariant &v : attentionVariants(family)) {
        for (const uint32_t rows : kAttentionRows)
          for (const uint32_t history : kAttentionHistories)
            compareLines(attempt([&] { return describe(chunkPlan(on, rows, history, heads, layout, v)); }),
                         attempt([&] { return describe(chunkPlan(off, rows, history, heads, layout, v)); }));
        for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH))
          for (const uint32_t history : kAttentionHistories) {
            const std::vector<uint32_t> each = verifyHistories(lanes, history);
            compareLines(attempt([&] { return describe(stepPlan(on, each, SPLASH_DRAFT_QUERY_ROWS, heads, layout, v)); }),
                         attempt([&] { return describe(stepPlan(off, each, SPLASH_DRAFT_QUERY_ROWS, heads, layout, v)); }));
          }
      }
    }
  });
  return paths;
}

// Every device's plans with int8 activations off (int8ActivationsOff): with
// them on every Apple10 and Apple11 device runs all three int8-activation
// paths, and no Apple9 device any.
void int8ActivationsOff() {
  for (const auto [family, cores] : kDevices) {
    const std::string name = std::to_string(family) + "," + std::to_string(cores);
    const ExecutionPlans on(device(family, cores), Int8Activations::On),
        off(device(family, cores), Int8Activations::Off);
    const Int8Paths paths = int8ActivationsOff(name, on, off);
    const bool int8 = family >= 10;
    if ((paths.prefillTile > 0) != int8 || (paths.decode > 0) != int8 ||
        (paths.queries > 0) != int8)
      throw std::runtime_error(name + ": with int8 activations on, " + std::to_string(paths.prefillTile) +
                               " prefill, " + std::to_string(paths.decode) + " decode and " +
                               std::to_string(paths.queries) + " attention plans run int8 activations");
  }
}

// ---- Warmup ---------------------------------------------------------------

// The rows and history of the first prefill chunk, of 1 to 2048 rows after
// each of `histories`, whose `select(rows, history)` no warmup chunk's is (a
// chunk of each of `warm` rows, from no history and, of a target that serves
// `context` tokens, after the longest history before it); nothing when there
// is none.
template <class Select>
std::optional<std::pair<uint32_t, uint32_t>> unwarmed(std::span<const uint32_t> warm, uint32_t context,
                                                      std::span<const uint32_t> histories, const Select &select) {
  std::set<decltype(select(1U, 0U))> warmed;
  for (const uint32_t rows : warm) {
    warmed.insert(select(rows, 0U));
    if (context >= rows) warmed.insert(select(rows, context - rows));
  }
  for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; ++rows)
    for (const uint32_t history : histories)
      if (!warmed.contains(select(rows, history))) return std::pair{rows, history};
  return std::nullopt;
}

// Startup warmup runs a prefill chunk of the fewest rows of each class
// (ExecutionPlans::prefillRowClasses) and one of the most, from no history,
// and creates the kernels of each after the longest history the target
// serves before it (Runtime::warmupPrefill); a chunk whose plans none of them
// selects creates its kernels while its request waits: 19 s for the 27B's
// cold 17-row chunk on a 16-core Apple9 plan. So every plan a chunk of 1 to
// 2048 rows selects is a warmup chunk's: its projections' tile and staged
// height, whole and of its one read row (Linear::plan), which the Neural
// Engine split's shares run the kernels of too; its float tiles; its
// MoE blocks' expert passes (the staged tile's height, the matrix tile and the
// column tiles its down threadgroups run, the passes chained or apart, or the
// int8 passes) and
// router tile, of the classes of the target's shape, router format and
// experts' formats (each a kernel of its own, so each warmed by some chunk);
// and after each of kAttentionHistories,
// its attention's kernels (relative attention's of its own classes) and
// whether its block indexer selects its rows' blocks (BlockIndexer::sparse: Flash-Next's
// prompt past 2,048 tokens, whose kernels a verify does not run). No class's
// chunk repeats the most rows'. A hyper-connected target's warmup chunks,
// its own classes', select each kernel of its mix norms a chunk selects
// (ExecutionPlans::hyperNormGroupRows), and a target's GDN scans by tokens and
// in blocks. Adds each that is not to `misses`. It checks one matrix shape and
// the columns of kFloatColumns; the other kernels a chunk's rows pick, the
// staged norm (a single threshold today, whose sides the chunks of one row and
// of the most take) and those of the draft and vision, only the backend's
// count of pipelines created while serving checks.
void warmupCovers(const std::string &name, const ExecutionPlans &plans, std::vector<std::string> &misses) {
  // Warmup's chunks: each class's and the most rows', which no class's
  // repeats.
  const auto warmed = [&](std::vector<uint32_t> classes) {
    if (!classes.empty() && classes.back() >= SPLASH_PREFILL_TOKEN_BUDGET)
      misses.push_back(name + ": a prefill class's chunk repeats warmup's chunk of the most rows");
    classes.push_back(SPLASH_PREFILL_TOKEN_BUDGET);
    return classes;
  };
  const std::vector<uint32_t> warm = warmed(plans.prefillRowClasses(std::nullopt));
  constexpr uint32_t noHistory[] = {0};
  const auto check = [&](const std::string &what, std::span<const uint32_t> histories, const auto &select,
                         uint32_t context = 0, std::span<const uint32_t> chunks = {}) {
    if (const auto chunk = unwarmed(chunks.empty() ? std::span<const uint32_t>(warm) : chunks, context, histories,
                                    select))
      misses.push_back(name + " " + what + ": no warmup chunk selects the plan of " + std::to_string(chunk->first) +
                       " rows after " + std::to_string(chunk->second) + " tokens");
  };
  const Linear &linear = plans.linear();
  // A projection plan's tile, and a staged tile's height, a row group's, which names its kernels.
  const auto tile = [](const LinearPlan &plan) {
    const LinearTile t = plan.configuration().tile;
    return uint32_t(t) << 8 | (t == LinearTile::GgufStaged ? plan.storageRows() / plan.rowGroups() : 0);
  };
  // Of one matrix, whose shape the tile a chunk's rows pick does not follow,
  // in each set of formats the plans tell apart.
  std::vector<UnitFormats> units;
  for (const FormatSet &set : formatSets()) {
    std::optional<Projection> p;
    try {
      p.emplace(projection(projectionCases().front(), set));
    } catch (const std::exception &) {
      continue;
    }
    const Projection *unit = &*p;
    const UnitFormats formats = unitFormats(std::span(&unit, 1));
    if (std::ranges::find(units, formats) != units.end()) continue;
    units.push_back(formats);
    for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate}) {
      std::vector<uint32_t> whole(SPLASH_PREFILL_TOKEN_BUDGET + 1), read(SPLASH_PREFILL_TOKEN_BUDGET + 1);
      for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; ++rows) {
        whole[rows] = tile(linear.plan(*p, rows, epilogue));
        read[rows] = tile(linear.plan(*p, 1, epilogue, nullptr, rows));
      }
      const std::string what = "projection " + set.name + " e" + std::to_string(unsigned(epilogue));
      check(what, noHistory, [&](uint32_t rows, uint32_t) { return whole[rows]; });
      check(what + " read row", noHistory, [&](uint32_t rows, uint32_t) { return read[rows]; });
    }
  }
  for (const uint32_t format : kFloatFormats)
    for (const uint32_t columns : kFloatColumns)
      check("float tile " + formatName(format) + " columns " + std::to_string(columns), noHistory,
            [&](uint32_t rows, uint32_t) { return floatTile(linear, rows, columns, format); });
  for (const GdnShape &shape : test::familyGdnShapes())
    check("gdn vh" + std::to_string(shape.valueHeads), noHistory,
          [&](uint32_t rows, uint32_t) { return plans.gdnPrefill().inBlocks(shape, rows); });
  check("hyper norm", noHistory, [&](uint32_t rows, uint32_t) { return plans.hyperNormGroupRows(rows); }, 0,
        warmed(plans.prefillRowClasses(std::nullopt, true)));
  model::forEachFamily([&](const auto &family) {
    const std::string f(family.family);
    if (family.ffnKind == model::QwenFfnKind::SparseMoe) {
      for (const MoeFormatSet &set : moeFormatSets()) {
        MoeShape shape = family.moeBlockShape();
        const uint32_t routerFormat = takeFormats(shape, moeBlocks(shape, set));
        const std::vector<uint32_t> chunks =
            warmed(plans.prefillRowClasses(std::pair{shape, routerFormat}, family.hyperConnected()));
        const auto config = [&](uint32_t rows) { return plans.moe(shape, routerFormat, rows, StepKind::Prefill).configuration(); };
        check("moe experts " + f + " " + set.name, noHistory,
              [&](uint32_t rows, uint32_t) {
                const MoeConfig c = config(rows);
                // The int8 down pass runs one column tile or several in one pipeline.
                const uint8_t downTiles = c.int8Passes ? 1 : c.downColumnTiles;
                return std::tuple{c.expertTile, c.int8Passes, c.matrixTile, c.chainedPasses, downTiles};
              },
              0, chunks);
        check("moe router " + f + " " + set.name, noHistory,
              [&](uint32_t rows, uint32_t) { return config(rows).router.tile; }, 0, chunks);
        if (family.hyperConnected())
          check("hyper norm " + f + " " + set.name, noHistory,
                [&](uint32_t rows, uint32_t) { return plans.hyperNormGroupRows(rows); }, 0, chunks);
      }
      // A target of oQh experts, of the routing such experts have (matrixMoeSteps): its tiles and their strips.
      MoeShape oqh = family.moeBlockShape();
      if (oqh.router == MoeRouter::Softmax && oqh.sharedSlices == 1) {
        oqh.trellisExperts = true;
        check("oQh experts " + f, noHistory,
              [&](uint32_t rows, uint32_t) {
                const MoeConfig c = plans.moe(oqh, QuantizedSegment::kFloat32, rows, StepKind::Prefill).configuration();
                return std::pair{c.expertTile, c.trellisWide};
              },
              0,
              warmed(plans.prefillRowClasses(std::pair{oqh, uint32_t{QuantizedSegment::kFloat32}},
                                             family.hyperConnected())));
      }
    }
    for (const kv::FormatFacts &facts : kv::kFormatFacts) {
      if (!(family.kvFormats & kv::formatBit(facts.format))) continue;
      kv::Layout layout = family.kvLayout();
      layout.format = facts.format;
      for (const AttentionVariant &v : attentionVariants(family)) {
        const std::string what = "attention " + f + " " + std::string(facts.name) + " window " +
                                 std::to_string(v.windowTokens) + (v.rotated ? " rope" : " nope");
        const auto planned = [&](uint32_t rows, uint32_t history) {
          return chunkPlan(plans, rows, history, family.attentionQueryHeads, layout, v);
        };
        check(what, kAttentionHistories,
              [&](uint32_t rows, uint32_t history) { return planned(rows, history).splitPipeline(); });
        // A dense chunk in parts runs its reduce only where it takes several
        // splits of its history, as warmup's of one row does after the longest.
        check(
            what + " reduce", kAttentionHistories,
            [&](uint32_t rows, uint32_t history) {
              const AttentionPlan plan = planned(rows, history);
              return plan.chunk && plan.sequences()[0].splits == 1 ? std::string() : plan.reducePipeline();
            },
            family.nativeContextTokens);
      }
    }
    // Relative attention's kernel of its warmup's chunks, its own classes'
    // (fewer than a MoE target's, its experts' passes adding classes of their
    // own), run from no history and created after the longest history its
    // context holds.
    if (relativeAttention(family))
      for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
        kv::Layout layout = family.kvLayout();
        layout.format = format;
        const std::vector<RelativeAttentionVariant> variants = relativeVariants(family);
        const std::vector<uint32_t> chunks = warmed(plans.prefillRowClasses(std::nullopt));
        for (const RelativeAttentionVariant &variant : variants)
          check("relative attention " + f + (format == kv::Format::Int8 ? " int8" : " bf16") + " window " +
                    std::to_string(variant.windowTokens),
                kAttentionHistories,
                [&](uint32_t rows, uint32_t history) {
                  return relativeChunkPlan(plans, rows, history, layout, variant).pipeline();
                },
                family.nativeContextTokens, chunks);
      }
    if (const uint32_t top = family.indexerTopBlocks)
      check("block indexer " + f, kAttentionHistories,
            [&](uint32_t rows, uint32_t history) { return BlockIndexer::sparse(history, rows, top); },
            family.nativeContextTokens);
  });
}

// Every pipeline a prompt chunk's or a decode step's projection names is one
// the start creates: the chunks its warmup runs (warmupCovers) and the steps
// its classes end on (decodeClassesHold) name their own, and, as graphs that
// never run (CommandGraph::prepareAlternates), those that other rows of the
// same plan's tile pick: the bf16 prefill tile's own stages or the shared one,
// which follow a projection's rows, columns and inputs at once
// (prefillSharesStage): in BF16 the 35B's shared-expert gate on a 32-core M5
// Max keeps its own up to 1920 rows and shares one at the 2048 of the warmup.
// Over shapes on either side of those bounds, in every set of formats the
// plans tell apart and one of 8 and 16 bits: one tensor at every epilogue, a
// gate/up pair of a set's first two formats up to a decode tile's rows, past
// which each of them runs a plan of its own (Linear::addGateUp), and several
// segments, which only a layer's inputs have, at none. Adds each that is not to
// `misses`, and each mix that the encoder refuses at some rows alone: one it
// refuses at all, as a gate in F32, never loads. Adds the rows of an oQh
// projection's kernel that none of them runs (trellisKernelRows) too.
void startCreatesPipelines(const std::string &name, const ExecutionPlans &plans, const Pipelines &library,
                           std::vector<std::string> &misses) {
  std::vector<uint32_t> chunks = plans.prefillRowClasses(std::nullopt), steps;
  chunks.push_back(SPLASH_PREFILL_TOKEN_BUDGET);
  for (const uint32_t first : plans.decodeRowClasses(SPLASH_MAXIMUM_STEP_ROWS, std::nullopt))
    if (first > 1) steps.push_back(first - 1);
  steps.push_back(SPLASH_MAXIMUM_STEP_ROWS);
  std::vector<FormatSet> sets = formatSets();
  sets.push_back({"q8_0+bf16", {GGUF_FMT_Q80, GGUF_FMT_BF16}});
  for (const ProjectionCase &c : {ProjectionCase{"27b-down", 5120, 17408, 1}, {"27b-gate-up", 17408, 5120, 1},
                                  {"27b-gdn-input", 16640, 5120, 3}, {"35b-gdn-input", 12288, 2048, 2},
                                  {"35b-output", 2048, 4096, 1}, {"35b-shared-gate-up", 512, 2048, 1},
                                  {"flash-next-hyper-down", 320, 10240, 1}, {"narrow-1024x5120", 1024, 5120, 1}}) {
    std::vector<std::pair<UnitFormats, size_t>> units;
    for (const FormatSet &set : sets) {
      const Projection p = projection(c, set), gate = projection(c, set, 1);
      const std::array<const Projection *, 2> unit{&p, &gate};
      const std::pair key{unitFormats(unit), std::min<size_t>(set.formats.size(), c.segments)};
      if (std::ranges::find(units, key) != units.end()) continue;
      units.push_back(key);
      for (const auto &[linear, created, most, what] :
           {std::tuple{&plans.linear(), &chunks, SPLASH_PREFILL_TOKEN_BUDGET, "a prompt chunk"},
            {&plans.decodeLinear(), &steps, SPLASH_MAXIMUM_STEP_ROWS, "a decode step"}})
        for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate,
                                    LinearEpilogue::GateUp}) {
          if (c.segments > 1 && epilogue != LinearEpilogue::None) continue;
          const Projection *pair = epilogue == LinearEpilogue::GateUp ? &gate : nullptr;
          const uint32_t last = pair ? std::min<uint32_t>(most, kMaximumDecodeTileRows) : most;
          const auto named = [&](uint32_t rows, bool alternates) {
            return library.projectionNames(*linear, linear->plan(p, rows, epilogue, pair), p, pair, alternates);
          };
          const auto missed = [&](uint32_t rows, const std::string &how) {
            misses.push_back(name + " " + c.name + " " + set.name + " e" + std::to_string(unsigned(epilogue)) + ": " +
                             what + " of " + std::to_string(rows) + " rows " + how);
          };
          std::set<std::string> names;
          uint32_t encoded = 0, refused = 0;
          for (const uint32_t rows : *created) {
            if (rows > last) continue;
            std::optional<std::set<std::string>> each = named(rows, true);
            ++(each ? encoded : refused);
            if (each) names.merge(*each);
          }
          for (uint32_t rows = GGUF_FRAGMENT_ROWS; rows <= last; rows += rows < 512 ? GGUF_FRAGMENT_ROWS : 64) {
            const std::optional<std::set<std::string>> each = named(rows, false);
            if (each ? refused : encoded) missed(rows, each ? "is encoded, where the start was refused one"
                                                            : "is refused, where the start encoded one");
            if (!each) continue;
            for (const std::string &pipeline : *each)
              if (names.insert(pipeline).second) missed(rows, "creates " + pipeline + " while it waits");
          }
        }
    }
  }
  // An oQh projection's kernel, which its rows alone name.
  const bool stages = trellisStaged(plans.calibration());
  for (const auto &[created, what] : {std::pair{&chunks, "a prompt chunk"}, {&steps, "a decode step"}})
    for (uint32_t rows = 1; rows <= kMaximumDecodeTileRows; ++rows)
      if (std::ranges::none_of(*created, [&](uint32_t warmed) {
            return trellisKernelRows(warmed, stages) == trellisKernelRows(rows, stages);
          }))
        misses.push_back(name + ": " + what + " of " + std::to_string(rows) +
                         " rows creates an oQh projection's kernel while it waits");
}

// ---- Decode classes ---------------------------------------------------------

// The choice of a cycle's rows prices a class of decode steps by a step of its
// last rows, and the start creates that step's kernels alone
// (ExecutionPlans::decodeRowClasses, model::StepCosts): so a step of any rows,
// up to its width's most (ExecutionLimits::stepRows), selects what a
// step of its class's last rows does, of every kernel a step's rows
// pick: its projections' tile and staged height in each set of formats
// the plans tell apart, its float tiles, a MoE target's plan (MoeConfig)
// and whether it is narrow (MoePlan::narrow), and a target's message
// gates' kernels (MessageGate::plan), hyper-connection mix norms' kernel
// (ExecutionPlans::hyperNormGroupRows), a rotated PQ2_0 unit's plan up to a
// step's most rows where a target's projections take the int8 decode tiles,
// whose classes up to the decode tiles' rows are the others', and, of the
// family whose checkpoints may be oQh, an oQh projection's kernel rows
// (trellisKernelRows), each width's classes; and a MoE target's classes, its
// tables the most points, fit the startup runway its start measures them on.
// Adds each class that holds a change, and each start whose runway does not
// hold them, to `misses`.
void decodeClassesHold(const std::string &name, const ExecutionPlans &plans, std::vector<std::string> &misses) {
  static constexpr uint32_t most = SPLASH_MAXIMUM_STEP_ROWS;
  const auto check = [&](const std::string &what, std::span<const uint32_t> classes, const auto &select,
                         uint32_t mostRows = most) {
    for (size_t i = 0; i < classes.size(); ++i) {
      const uint32_t last = i + 1 < classes.size() ? classes[i + 1] - 1 : mostRows;
      for (uint32_t rows = classes[i]; rows < last; ++rows)
        if (select(rows) != select(last)) {
          misses.push_back(name + " " + what + ": a step of " + std::to_string(rows) +
                           " rows selects another plan than its class's last, " + std::to_string(last));
          return;
        }
    }
  };
  const std::vector<uint32_t> dense = plans.decodeRowClasses(most, std::nullopt),
                              staged = plans.decodeRowClasses(kMaximumStagedRows, std::nullopt);
  // Past 128 rows, up to a step's most, each 128 rows of the prefill tile
  // start a class, and on a device of the accelerator tile each 64-row tile a
  // float projection's grid fills; on Apple9, whose step of up to
  // kMaximumFineStagedRows runs the staged tile's row groups, each count of rows
  // those store (stagedRowGroups), and the prefill tile after them. The classes
  // up to them stay as they are.
  std::vector<uint32_t> wide = staged;
  const bool accelerator = plans.calibration().matmulLanes == MatmulLanes::Quads,
             fine = plans.calibration().projection.fineStagedRows;
  for (uint32_t rows = kMaximumStagedRows + 1; rows <= most; ++rows)
    if (rows % 128 == 1 || (accelerator && rows % 64 == 1) || (fine && rows == kMaximumFineStagedRows + 1) ||
        (fine && rows <= kMaximumFineStagedRows && stagedTileRows(rows, true) != stagedTileRows(rows - 1, true)))
      wide.push_back(rows);
  if (dense != wide)
    misses.push_back(name + ": a decode step's classes past the decode tiles' rows start elsewhere than at each 128 "
                            "rows, float tile and staged row groups");
  // A class whose cost is the line between those about it (betweenRowClasses)
  // is one of them, and it and both its neighbours run one tile of a dense
  // projection, one or several row groups of it alike.
  const std::vector<uint32_t> between = plans.betweenRowClasses();
  for (const uint32_t first : between) {
    const auto at = std::ranges::find(dense, first);
    const auto side = [&](uint32_t rows) {
      const LinearPlan plan = plans.decodeLinear().plan({{5120, 5120}, rows, LinearEpilogue::Residual});
      return std::pair{plan.configuration().tile, plan.rowGroups() > 1};
    };
    if (at == dense.end() || at == dense.begin() || at + 1 == dense.end() || side(*(at - 1)) != side(first) ||
        side(*(at + 1)) != side(first))
      misses.push_back(name + ": the class of " + std::to_string(first) + " rows lies between none of its own tile's");
  }
  if (between.empty() == fine) misses.push_back(name + ": a start measures another family's classes");
  // The classes that price a target of oQh projections (DecodeRowKernels::trellis): up to the staged tile's most rows
  // one holds one kernel of theirs and one count of the rows they store, each is one of those whose kernels the start
  // creates, and the line between the classes about it prices none past the decode tiles' rows, where those grow by the
  // half of a prefill tile.
  const bool stages = trellisStaged(plans.calibration());
  const std::vector<uint32_t> priced = plans.decodeRowClasses(most, std::nullopt, {.trellis = true});
  if (!std::ranges::includes(dense, priced))
    misses.push_back(name + ": an oQh target prices a step whose kernels the start does not create");
  check("trellis rows", priced, [&](uint32_t rows) {
    return rows <= kMaximumDecodeTileRows           ? trellisKernelRows(rows, stages)
           : fine && rows <= kMaximumFineStagedRows ? trellisStorageRows(rows, true)
                                                    : 0u;
  });
  const std::vector<uint32_t> trellisBetween = plans.betweenRowClasses(true);
  if (trellisBetween.empty() == fine ||
      std::ranges::any_of(trellisBetween, [](uint32_t first) { return first > kMaximumDecodeTileRows; }))
    misses.push_back(name + ": an oQh target's steps past the decode tiles' rows are priced on a line");
  const Linear &linear = plans.decodeLinear();
  // The matrix tile's kernels are named by its row groups' rows and whether a plan walks more than one
  // (matrixRowGroups), whose count alone grows with the plan's past them.
  const auto tile = [](const LinearPlan &plan) {
    const LinearTile t = plan.configuration().tile;
    const bool named = t == LinearTile::GgufStaged || t == LinearTile::GgufRegister;
    const MatrixRowGroups groups = matrixRowGroups(plan.workload().rows);
    return uint32_t(t) << 8 | (t == LinearTile::GgufMatrix ? groups.rows + (groups.groups > 1)
                               : named                      ? plan.storageRows()
                                                            : 0);
  };
  std::vector<UnitFormats> units;
  for (const FormatSet &set : formatSets()) {
    std::optional<Projection> p;
    try {
      p.emplace(projection(projectionCases().front(), set));
    } catch (const std::exception &) {
      continue;
    }
    const Projection *unit = &*p;
    const UnitFormats formats = unitFormats(std::span(&unit, 1));
    if (std::ranges::find(units, formats) != units.end()) continue;
    units.push_back(formats);
    for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
      check("projection " + set.name + " e" + std::to_string(unsigned(epilogue)), dense,
            [&](uint32_t rows) { return tile(linear.plan(*p, rows, epilogue)); });
    // Ones of few columns and of few inputs, whose tiles change at other rows (prefillTakes).
    for (const ProjectionCase &c : {ProjectionCase{"few columns", 320, 10240, 1}, {"few inputs", 10240, 320, 1},
                                    {"1024 inputs", 1024, 1024, 1}}) {
      const Projection few = projection(c, set);
      check(c.name + " " + set.name, dense, [&](uint32_t rows) { return tile(linear.plan(few, rows)); });
    }
  }
  for (const uint32_t format : kFloatFormats)
    for (const uint32_t columns : kFloatColumns)
      check("float tile " + formatName(format) + " columns " + std::to_string(columns), dense,
            [&](uint32_t rows) { return floatTile(linear, rows, columns, format); });
  // A target whose projections take the int8 decode tiles: past the decode
  // tiles' rows each of their row groups starts a class.
  const std::vector<uint32_t> int8 =
      plans.decodeRowClasses(SPLASH_MAXIMUM_STEP_ROWS, std::nullopt, {.decodeInt8 = true});
  if (!std::ranges::equal(staged, std::span(int8.begin(), std::ranges::upper_bound(int8, kMaximumStagedRows))))
    misses.push_back(name + ": the int8 decode tiles start a decode step's class within the decode tiles' rows");
  const FormatSet pq20{formatName(GGUF_FMT_PQ20), {GGUF_FMT_PQ20}};
  for (const ProjectionCase &c : projectionCases()) {
    if (!c.name.starts_with("27b-") || !rotatedUnit(c, pq20)) continue;
    const Projection p = projection(c, pq20);
    const Projection *unit = &p;
    for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
      check("rotated pq2_0 " + c.name + " e" + std::to_string(unsigned(epilogue)), int8, [&](uint32_t rows) {
        const LinearWorkload w{{c.n, c.k}, rows, epilogue};
        const LinearConfig config = selectProjection(plans.calibration(), linear.int8Activations(),
                                                     StepKind::Decode, w, int8Formats(std::span(&unit, 1)));
        return std::pair{tile(Linear::plan(w, config, FloatOutput::BFloat16)), config.decodeInt8};
      }, SPLASH_MAXIMUM_STEP_ROWS);
  }
  // The kernels of a layer's calls of message gates, its mixer's three and
  // its FFN's one, of weights of either format.
  const auto gateKernels = [&](uint32_t rows) {
    std::vector<std::pair<bool, bool>> kernels;
    for (const uint32_t format : {QuantizedSegment::kFloat32, uint32_t{GGUF_FMT_BF16}})
      for (const uint32_t gates : {3u, 1u}) {
        const MessageGatePlan plan = plans.messageGate(format, gates, rows);
        kernels.emplace_back(plan.matrix, plan.slices > 1);
      }
    return kernels;
  };
  check("message gates", plans.decodeRowClasses(most, std::nullopt, {.messageGates = true}), gateKernels);
  const auto normGroup = [&](uint32_t rows) { return plans.hyperNormGroupRows(rows); };
  check("hyper norms", plans.decodeRowClasses(most, std::nullopt, {.hyperNorms = true}), normGroup);
  model::forEachFamily([&](const auto &family) {
    if (family.ffnKind != model::QwenFfnKind::SparseMoe) return;
    const std::string f(family.family);
    for (const MoeFormatSet &set : moeFormatSets()) {
      MoeShape shape = family.moeBlockShape();
      const uint32_t routerFormat = takeFormats(shape, moeBlocks(shape, set));
      // Each width's classes up to its step's most rows, checked at the
      // checked widths.
      const auto classesOf = [&](bool trellis) {
        std::vector<std::vector<uint32_t>> widths;
        for (uint32_t lanes = 1; lanes <= SPLASH_MAXIMUM_BATCH_WIDTH; ++lanes)
          widths.push_back(plans.decodeRowClasses(
              model::ExecutionLimits::stepRows(lanes), std::pair{shape, routerFormat},
              {.messageGates = family.messageGates(), .hyperNorms = family.hyperConnected(), .trellis = trellis}));
        return widths;
      };
      const std::vector<std::vector<uint32_t>> widths = classesOf(false);
      for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH)) {
        const uint32_t stepRows = model::ExecutionLimits::stepRows(lanes);
        const std::vector<uint32_t> &classes = widths[lanes - 1];
        const std::string at = " " + f + " " + set.name + " B" + std::to_string(lanes);
        check("moe plan" + at, classes, [&](uint32_t rows) {
          const MoePlan plan = plans.moe(shape, routerFormat, rows, StepKind::Decode);
          return std::pair{plan.configuration(), plan.narrow()};
        }, stepRows);
        if (family.messageGates()) check("message gates" + at, classes, gateKernels, stepRows);
        if (family.hyperConnected()) check("hyper norms" + at, classes, normGroup, stepRows);
        // The family whose checkpoints may be oQh: a class holds one kernel of
        // an oQh projection, which its tile's rows name.
        if (f == "Qwen4-35B-A3B")
          check("trellis kernels" + at, classes,
                [&](uint32_t rows) { return trellisKernelRows(rows, trellisStaged(plans.calibration())); }, stepRows);
      }
      // A start of any lanes measures its measured widths' steps of these
      // classes on the least startup runway its extents give it, from its
      // decode warmup block (model::Runtime's measureDecodeSteps), which
      // refuses a table that runs past it (StepCosts::requireRunway): a start
      // of each lane count, over the classes of its step's most rows, which
      // are all taken above, and of an oQh checkpoint of the family that may
      // be one.
      const auto runwaysHold = [&](const std::string &what, const std::vector<std::vector<uint32_t>> &all,
                                   std::span<const uint32_t> derived) {
        for (uint32_t lanes = 1; lanes <= SPLASH_MAXIMUM_BATCH_WIDTH; ++lanes) {
          try {
            model::StepCosts(lanes, all[lanes - 1], most, true, derived)
                .requireRunway(model::ExecutionLimits::decodeWarmupBlock,
                               model::ExecutionLimits::runwayPages(1, lanes, 1));
          } catch (const std::logic_error &) {
            misses.push_back(name + " " + f + " " + set.name + what + ": a start of " + std::to_string(lanes) +
                             " lanes measures more steps than its startup runway holds");
          }
        }
      };
      runwaysHold("", widths, between);
      if (f == "Qwen4-35B-A3B" && fine) runwaysHold(" oQh", classesOf(true), trellisBetween);
    }
  });
}

// ---- The staged tile's partitions -------------------------------------------

// On Apple GPUs of 1 to 80 cores, not the sizes the golden holds alone, every projection's plans at the rows about each
// tile's limits, a decode step's and a prompt chunk's: those on the staged tile run K in partitions that start on an even
// step (stagedTakesSplits), which ops::LinearPlan refuses any other of. Counts the plans that split K there, and adds each
// that does not to `misses`.
uint64_t stagedPartitionsStartEven(std::vector<std::string> &misses) {
  constexpr uint32_t kMostCores = 80;
  constexpr uint32_t kRows[] = {1, 3, 8, 9, 17, 25, 32, 33, 40, 41, 48, 49, 56, 57, 64, 65, 72, 96, 120, 128, 129, 160, 192};
  std::vector<FormatSet> sets;
  for (const uint32_t format : {GGUF_FMT_Q4K, GGUF_FMT_AF4G64, GGUF_FMT_IQ2XS, GGUF_FMT_Q80, GGUF_FMT_PQ20})
    sets.push_back({formatName(format), {format}});
  uint64_t split = 0;
  for (const uint32_t family : {9u, 10u, 11u})
    for (uint32_t cores = 1; cores <= kMostCores; ++cores) {
      const ExecutionPlans plans(device(family, cores), Int8Activations::On);
      for (const ProjectionCase &c : projectionCases())
        for (const FormatSet &set : sets) {
          const std::optional<Projection> p = [&]() -> std::optional<Projection> {
            try {
              return projection(c, set);
            } catch (const std::exception &) {
              return std::nullopt;
            }
          }();
          if (!p) continue;
          for (const Linear *linear : {&plans.decodeLinear(), &plans.linear()})
            for (const uint32_t rows : kRows) {
              const auto miss = [&](const std::string &what) {
                misses.push_back(std::to_string(family) + "," + std::to_string(cores) + " " + c.name + " " + set.name +
                                 " rows " + std::to_string(rows) + ": " + what);
              };
              try {
                const LinearConfig config = linear->plan(*p, rows, LinearEpilogue::None).configuration();
                if (config.tile != LinearTile::GgufStaged || config.splits == 1) continue;
                ++split;
                if (!stagedTakesSplits(c.k, config.splits))
                  miss(std::to_string(config.splits) + " partitions start on odd steps");
              } catch (const std::exception &error) {
                miss(error.what());
              }
            }
        }
    }
  return split;
}

// ---- Decode plans past 128 rows ---------------------------------------------

// Whether `need` is past `bound` in any buffer a decode plan's tile writes.
bool exceeds(const LinearScratchSize &need, const LinearScratchSize &bound) {
  return need.input > bound.input || need.sums > bound.sums || need.partials > bound.partials ||
         need.counters > bound.counters;
}

// A decode step's plans of every row count past the decode tiles' 128 in each
// format set, over a deep projection of few and of many columns and a shallow
// one: each is of a tile the configurations its shape names hold
// (decodeConfigurations), and the decode arena's bound of the shape over a
// step of `stepRows` rows (Linear::scratchSize) holds the scratch of every
// plan of up to those rows, the split partials and counters of the matrix tile
// among them, which grow with the rows and end where the prefill tile takes the
// plan (prefillTakes). Adds each that does not to `misses`.
void wideDecodePlansHold(const std::string &name, const ExecutionPlans &plans, std::vector<std::string> &misses) {
  const Linear &linear = plans.decodeLinear();
  for (const ProjectionCase &c : {ProjectionCase{"down", 5120, 17408, 1}, {"output", 2048, 4096, 1},
                                  {"shared down", 2048, 512, 1}, {"mix up", 10240, 320, 1}})
    for (const FormatSet &set : formatSets()) {
      const Projection p = projection(c, set);
      const ProjectionShape shape = p.shape();
      const std::string at = name + " " + c.name + " " + set.name;
      LinearScratchSize need;
      for (uint32_t rows = 1; rows <= SPLASH_MAXIMUM_STEP_ROWS; ++rows) {
        for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual}) {
          const LinearPlan plan = linear.plan(p, rows, epilogue);
          need.include(plan.scratchSize());
          if (rows <= kMaximumStagedRows) continue;
          const std::vector<LinearConfig> named = decodeConfigurations(
              plans.calibration(), linear.int8Activations(), StepKind::Decode, plan.workload(), unitFormats(shape));
          if (std::ranges::none_of(named, [&](const LinearConfig &each) { return each.tile == plan.configuration().tile; }))
            misses.push_back(at + ": the plan of " + std::to_string(rows) + " rows runs a tile its shape does not name");
        }
        // The bounds at the steps about the tiles' limits; each holds the plans of any fewer rows.
        if (rows != 144 && rows != 192 && rows != 208 && rows != 448 && rows != SPLASH_MAXIMUM_STEP_ROWS) continue;
        const LinearScratchSize bound = linear.scratchSize(shape, rows);
        if (exceeds(need, bound))
          misses.push_back(at + ": the plans of up to " + std::to_string(rows) + " rows take scratch " + describe(need) +
                           " past the bound of a step of those, " + describe(bound));
      }
    }
}

// ---- Rotated PQ2_0 decode ---------------------------------------------------

// A rotated PQ2_0 unit's decode plans, Ternary-Bonsai's (the 27B's shapes, its
// head among them): with int8 activations on, every plan of 16 rows or more a
// decode step runs, up to its most, each epilogue, takes the int8 decode
// tiles on Apple10 and Apple11 (`int8Tiles`) and none on Apple9, each plan
// within the scratch of the configurations its shape names at its rows
// (decodeConfigurations); and the decode arena's bound of the unit's shape
// over a step of each lane count's rows (Linear::scratchSize on the decode
// plans) holds the scratch of every plan of up to those rows, the counters
// of its int8 row groups among them. Adds each that does not to `misses`.
void rotatedDecodePlansHold(const std::string &name, const ExecutionPlans &plans, bool int8Tiles,
                            std::vector<std::string> &misses) {
  const FormatSet pq20{formatName(GGUF_FMT_PQ20), {GGUF_FMT_PQ20}};
  for (const ProjectionCase &c : projectionCases()) {
    if (!c.name.starts_with("27b-") || !rotatedUnit(c, pq20)) continue;
    const Projection p = projection(c, pq20), gate = projection(c, pq20, 1);
    ProjectionShape shape = p.shape();
    shape.rotated = true;
    // The scratch of each rows' plans, every epilogue a decode step runs.
    std::vector<LinearScratchSize> needs(SPLASH_MAXIMUM_STEP_ROWS + 1);
    for (uint32_t rows = 1; rows <= SPLASH_MAXIMUM_STEP_ROWS; ++rows) {
      const LinearEpilogue pairs = rows <= kMaximumDecodeTileRows ? LinearEpilogue::GateUp : LinearEpilogue::UpWithGate;
      for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, pairs}) {
        const LinearWorkload w{{c.n, c.k}, rows, epilogue};
        const bool pair = epilogue == LinearEpilogue::GateUp;
        const std::array<const Projection *, 2> units{&p, pair ? &gate : nullptr};
        const std::array<UnitFormats, 2> tensors{int8Formats(std::span(&units[0], 1)),
                                                 int8Formats(std::span(&units[1], 1))};
        const LinearConfig config =
            selectProjection(plans.calibration(), Int8Activations::On, StepKind::Decode, w, int8Formats(units),
                             pair ? std::span<const UnitFormats>(tensors) : std::span<const UnitFormats>{});
        if (rows >= 16 && config.decodeInt8 != int8Tiles)
          misses.push_back(name + " " + c.name + " rows " + std::to_string(rows) + " e" +
                           std::to_string(unsigned(epilogue)) + ": a decode plan " +
                           (int8Tiles ? "keeps bf16 activations" : "runs int8 activations"));
        const LinearScratchSize need = Linear::plan(w, config, FloatOutput::BFloat16).scratchSize();
        LinearScratchSize named;
        for (const LinearConfig &each : decodeConfigurations(plans.calibration(), Int8Activations::On,
                                                             StepKind::Decode, w, unitFormats(shape)))
          named.include(Linear::plan(w, each, FloatOutput::BFloat16).scratchSize());
        if (exceeds(need, named))
          misses.push_back(name + " " + c.name + " rows " + std::to_string(rows) + " e" +
                           std::to_string(unsigned(epilogue)) + ": a decode plan takes scratch " + describe(need) +
                           " past its rows' configurations', " + describe(named));
        needs[rows].include(need);
      }
    }
    for (uint32_t stepRows = SPLASH_TARGET_VERIFY_ROWS; stepRows <= SPLASH_MAXIMUM_STEP_ROWS;
         stepRows += SPLASH_TARGET_VERIFY_ROWS) {
      const LinearScratchSize bound = plans.decodeLinear().scratchSize(shape, stepRows);
      for (uint32_t rows = 1; rows <= stepRows; ++rows) {
        const LinearScratchSize &need = needs[rows];
        if (exceeds(need, bound)) {
          misses.push_back(name + " " + c.name + ": a decode plan of " + std::to_string(rows) +
                           " rows takes scratch " + describe(need) + " past the bound of a step of " +
                           std::to_string(stepRows) + " rows, " + describe(bound));
          break;
        }
      }
    }
  }
}

// ---- Golden file ----------------------------------------------------------

void ropeSelections() {
  for (const auto [family, cores] : kDevices) {
    const ExecutionPlans plans(device(family, cores), Int8Activations::On);
    const bool precise = plans.calibration().preciseRope;
    const std::string suffix = family < 9 ? "_precise" : "";
    const auto check = [&](std::string_view selected, const char *upstream) {
      test::require(selected == upstream + suffix,
                    "Apple" + std::to_string(family) + " selected " + std::string(selected) + " for " + upstream);
    };
    check(RoPE::tablePipeline(SPLASH_TARGET_ROPE_PAIRS, false, precise), "rope_build_tables");
    check(RoPE::tablePipeline(64, false, precise), "rope_build_tables_p64");
    check(RoPE::tablePipeline(SPLASH_TARGET_ROPE_PAIRS, true, precise), "rope_build_tree_tables");
    check(RoPE::tablePipeline(64, true, precise), "rope_build_tree_tables_p64");
    check(RoPE::draftRangePipeline(precise), "rope_build_draft_range_tables");
  }
}

Golden selections(bool dump, Pipelines *library) {
  Golden golden(dump);
  for (const auto [family, cores] : kDevices) {
    const std::string name = std::to_string(family) + "," + std::to_string(cores);
    const ExecutionPlans plans(device(family, cores), Int8Activations::On);
    projections(golden, name, plans, library);
    floatTiles(golden, name, plans.linear());
    denseProjections(golden, name, device(family, cores), library);
    moePlans(golden, name, plans);
    attentionPlans(golden, name, plans, library);
    relativeAttentionPlans(golden, name, plans, library);
    hyperNorms(golden, name, plans, library);
    gdnScans(golden, name, plans);
    // The pipelines of the plans in bf16 activations, which the golden holds
    // as these plans (int8ActivationsOff).
    if (library) {
      Golden bf16(false);
      const ExecutionPlans off(device(family, cores), Int8Activations::Off);
      projections(bf16, name + " bf16", off, library);
      attentionPlans(bf16, name + " bf16", off, library);
    }
  }
  return golden;
}

std::string hex(uint64_t value) {
  char text[17];
  std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(value));
  return text;
}

std::map<std::string, std::string> read(const std::string &path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot read " + path);
  std::map<std::string, std::string> entries;
  for (std::string line; std::getline(file, line);) {
    if (line.empty() || line.front() == '#') continue;
    const size_t space = line.rfind(' ');
    entries[line.substr(0, space)] = line.substr(space + 1);
  }
  return entries;
}

// A file a device and section, whose groups follow one another in the golden's
// order: one open at a time, as all of them would pass a process's 256 files.
void dumpLines(const Golden &golden, const std::string &directory) {
  std::filesystem::create_directories(directory);
  std::string open;
  std::ofstream stream;
  for (const auto &[key, group] : golden.groups()) {
    std::istringstream parts(key);
    std::string device, section, name;
    parts >> device >> section >> name;
    std::string file = device + "_" + section + ".txt";
    std::replace(file.begin(), file.end(), ',', '_');
    if (file != open) stream = std::ofstream(std::filesystem::path(directory) / file);
    open = file;
    for (const std::string &line : group.lines()) stream << name << " | " << line << '\n';
    test::require(stream.flush().good(), "cannot write " + file + " in " + directory);
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    std::optional<std::string> dump, golden, write, metallib;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--dump" && i + 1 < argc) dump = argv[++i];
      else if (arg == "--library" && i + 1 < argc) metallib = argv[++i];
      else if (arg == "--write" && i + 1 < argc) write = argv[++i];
      else golden = arg;
    }
    test::require(golden.has_value() != write.has_value(), "usage: kernel-selection [--dump <dir>] "
                                                           "[--library <metallib>] (<golden> | --write <golden>)");
    std::optional<Pipelines> library;
    if (metallib) library.emplace(*metallib);
    const Golden computed = selections(dump.has_value(), library ? &*library : nullptr);
    if (library) {
      const std::vector<std::string> failures = library->failures();
      if (!failures.empty()) {
        for (size_t i = 0; i < failures.size() && i < 40; ++i) std::cerr << failures[i] << '\n';
        throw std::runtime_error(std::to_string(failures.size()) + " pipelines the plans name are not in " +
                                 *metallib);
      }
      std::cout << "PASS kernel selection: the " << library->count() << " pipelines that "
                << library->encoded() << " plans of " << std::size(kDevices)
                << " devices name, int8 activations on and off, are in " << *metallib << " ("
                << library->refusedMixes() << " plans of format mixes the encoder refuses)\n";
    }
    if (dump) dumpLines(computed, *dump);
    if (write) {
      std::ofstream file(*write);
      file << "# kernel_selection_test.cc: FNV-1a-64 of each group's plan lines\n";
      for (const auto &[key, group] : computed.groups()) file << key << ' ' << hex(group.hash()) << '\n';
      std::cout << "wrote " << computed.groups().size() << " groups to " << *write << '\n';
      golden = write;
    }
    const std::map<std::string, std::string> expected = read(*golden);
    std::vector<std::string> differ;
    for (const auto &[key, group] : computed.groups()) {
      const auto it = expected.find(key);
      if (it == expected.end()) differ.push_back("new " + key);
      else if (it->second != hex(group.hash())) differ.push_back("changed " + key);
    }
    for (const auto &[key, hash] : expected)
      if (!computed.groups().contains(key)) differ.push_back("gone " + key);
    if (!differ.empty()) {
      for (size_t i = 0; i < differ.size() && i < 40; ++i) std::cerr << differ[i] << '\n';
      throw std::runtime_error(std::to_string(differ.size()) + " of " + std::to_string(computed.groups().size()) +
                               " selection groups differ from the golden");
    }
    ropeSelections();
    std::cout << "PASS kernel selection: only Apple7/8 select the precise RoPE pipelines\n";
    int8ActivationsOff();
    std::cout << "PASS kernel selection: " << computed.groups().size() << " groups of " << std::size(kDevices)
              << " devices match the golden; with int8 activations off every plan is its plan in bf16 activations\n";
    int8ExpertRoutings();
    std::cout << "PASS kernel selection: the int8 expert passes take af4g64 experts under the routings they compile "
                 "alone, Q8_0 ones under none\n";
    narrowMoeSteps();
    routerGrids();
    std::cout << "PASS kernel selection: a MoE step's router lies with its row tiles on x from 2.5 MiB of rows on Apple9 "
                 "GPUs of up to ten cores alone\n";
    chainedMoeSteps();
    checkDecodeMatrix();
    matrixMoeSteps();
    std::cout << "PASS kernel selection: every MoE step runs the matrix tile on Apple10 and Apple11, its passes "
                 "chained up to the calibration's rows; on Apple9 one of up to 8 rows reads them in place and one of "
                 "9 to 16 gathers them onto 8-row tiles, a decode step's passes chained up to 64 rows, up to 32 on "
                 "8-row tiles, on "
              << std::size(kDevices) << " devices\n";
    std::vector<std::string> misses;
    for (const auto [family, cores] : kDevices)
      for (const Int8Activations int8 : {Int8Activations::On, Int8Activations::Off})
        warmupCovers(std::to_string(family) + "," + std::to_string(cores) +
                         (int8 == Int8Activations::On ? " int8" : " bf16"),
                     ExecutionPlans(device(family, cores), int8), misses);
    if (!misses.empty()) {
      for (size_t i = 0; i < misses.size() && i < 40; ++i) std::cerr << misses[i] << '\n';
      throw std::runtime_error(std::to_string(misses.size()) + " selections pick a plan no warmup chunk selects");
    }
    std::cout << "PASS kernel selection: warmup's prefill chunks select every plan of " << std::size(kDevices)
              << " devices, int8 activations on and off\n";
    if (library) {
      for (const auto [family, cores] : kDevices)
        for (const Int8Activations int8 : {Int8Activations::On, Int8Activations::Off})
          startCreatesPipelines(std::to_string(family) + "," + std::to_string(cores) +
                                    (int8 == Int8Activations::On ? " int8" : " bf16"),
                                ExecutionPlans(device(family, cores), int8), *library, misses);
      if (!misses.empty()) {
        for (size_t i = 0; i < misses.size() && i < 40; ++i) std::cerr << misses[i] << '\n';
        throw std::runtime_error(std::to_string(misses.size()) + " pipelines are created while a chunk or a step waits");
      }
      std::cout << "PASS kernel selection: the start creates every pipeline a chunk's or a step's projections name on "
                << std::size(kDevices) << " devices, int8 activations on and off\n";
    }
    for (const auto [family, cores] : kDevices)
      for (const Int8Activations int8 : {Int8Activations::On, Int8Activations::Off})
        decodeClassesHold(std::to_string(family) + "," + std::to_string(cores) +
                              (int8 == Int8Activations::On ? " int8" : " bf16"),
                          ExecutionPlans(device(family, cores), int8), misses);
    if (!misses.empty()) {
      for (size_t i = 0; i < misses.size() && i < 40; ++i) std::cerr << misses[i] << '\n';
      throw std::runtime_error(std::to_string(misses.size()) + " decode step classes hold a kernel change");
    }
    std::cout << "PASS kernel selection: every decode step selects its class's last step's plans on "
              << std::size(kDevices) << " devices, int8 activations on and off\n";
    const uint64_t staged = stagedPartitionsStartEven(misses);
    if (!misses.empty() || !staged) {
      for (size_t i = 0; i < misses.size() && i < 40; ++i) std::cerr << misses[i] << '\n';
      throw std::runtime_error(std::to_string(misses.size()) + " of " + std::to_string(staged) +
                               " split plans on the staged tile start a partition on an odd step");
    }
    std::cout << "PASS kernel selection: each of " << staged
              << " plans that split K on the staged tile, on 1 to 80 cores of every family, starts its partitions on even "
                 "steps\n";
    for (const auto [family, cores] : kDevices)
      rotatedDecodePlansHold(std::to_string(family) + "," + std::to_string(cores),
                             ExecutionPlans(device(family, cores), Int8Activations::On), family >= 10, misses);
    if (!misses.empty()) {
      for (size_t i = 0; i < misses.size() && i < 40; ++i) std::cerr << misses[i] << '\n';
      throw std::runtime_error(std::to_string(misses.size()) + " rotated PQ2_0 decode plans break the int8 rule or "
                                                                 "the decode arena's bound");
    }
    std::cout << "PASS kernel selection: a rotated PQ2_0 unit's decode plans of 16 rows or more run int8 activations "
                 "on Apple10 and Apple11 alone, within the decode arena's bound, on "
              << std::size(kDevices) << " devices\n";
    for (const auto [family, cores] : kDevices)
      for (const auto activations : {Int8Activations::On, Int8Activations::Off})
        wideDecodePlansHold(std::to_string(family) + "," + std::to_string(cores),
                            ExecutionPlans(device(family, cores), activations), misses);
    if (!misses.empty()) {
      for (size_t i = 0; i < misses.size() && i < 40; ++i) std::cerr << misses[i] << '\n';
      throw std::runtime_error(std::to_string(misses.size()) + " decode plans past 128 rows leave the decode arena's bound "
                                                                 "or their shape's configurations");
    }
    std::cout << "PASS kernel selection: every decode plan of 129 to " << SPLASH_MAXIMUM_STEP_ROWS
              << " rows is within its shape's configurations and the decode arena's bound in every format set on "
              << std::size(kDevices) << " devices, int8 activations on and off\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL kernel selection: " << error.what() << '\n';
    return 1;
  }
}
