#include "Linear.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/GgufQueryTurned.h"
#include "metal/abi/Trellis.h"
#include "metal/abi/HyperConnection.h"
#include "ops/BufferExtent.hpp"
#include "ops/FixedShapes.hpp"
#include "ops/KernelSelection.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

constexpr size_t kFusedSegments = std::extent_v<decltype(GgufDecodeFusedParams::cols)>;
static_assert(QUANT_TILE_ROWS % GGUF_TILE_COLUMNS == 0, "an int8 prefill column tile lies inside one plane tile");

std::string decodeKernel(bool int8, const std::string &format, const std::string &tile) {
  return (int8 ? "gguf_decode_int8_" : "gguf_decode_") + format + "_" + tile;
}
std::string prefillKernel(const std::string &format, char epilogue) {
  return std::string("gguf_prefill_") + format + "_" + epilogue;
}

// Columns past the last segment are padding no kernel writes.
void requireSegments(const Projection &p, LinearMatrix matrix, bool trellis = false) {
  if (p.outputSize != matrix.outputSize || p.inputSize != matrix.inputSize)
    throw std::invalid_argument("block projection does not match plan");
  for (const QuantizedSegment &s : p.blocks().segments) {
    if (s.outputSize % (s.isFloat() ? 8u : GGUF_TILE_COLUMNS))
      throw std::invalid_argument("block segments do not fill whole column tiles");
    if (s.isFloat()) continue;
    if (trellis != s.isTrellis()) throw std::invalid_argument("projection layout does not match plan");
    if (!trellis) requireSegmentPlanes(s, "projection", p.planeInputs());
  }
}

uint32_t segmentColumns(const Projection &p) {
  uint32_t columns = 0;
  for (const QuantizedSegment &s : p.blocks().segments) columns += s.outputSize;
  return columns;
}

// The kernel name suffix of an epilogue. 'r' and 'u' also read the residual, 'g' the gate scratch.
char epilogueSuffix(LinearEpilogue epilogue) noexcept {
  return epilogue == LinearEpilogue::None       ? 'a'
         : epilogue == LinearEpilogue::Residual ? 'r'
         : epilogue == LinearEpilogue::HyperLow ? 'l'
         : epilogue == LinearEpilogue::HyperMix ? 'u'
         : epilogue == LinearEpilogue::ClampedSquare ? 'c'
                                                     : 'g';
}
// Applies to the graph's last dispatch: tells its pipeline what to store of its sums.
void specializeEpilogue(metal::CommandGraph &graph, char suffix, FloatOutput destination) {
  graph.specialize({{GGUF_CONSTANT_DECODE_EPILOGUE, destination == FloatOutput::Float32 ? GGUF_DECODE_FLOAT32
                                                    : suffix == 'r'                     ? GGUF_DECODE_RESIDUAL
                                                    : suffix == 'g'                     ? GGUF_DECODE_UP_WITH_GATE
                                                    : suffix == 'c'                     ? GGUF_DECODE_CLAMPED_SQUARE
                                                                                        : GGUF_DECODE_PLAIN}});
}
const metal::MetalBuffer &epilogueInput(const LinearBuffers &b, LinearEpilogue epilogue) noexcept {
  if (epilogue == LinearEpilogue::Residual || epilogue == LinearEpilogue::HyperMix) return b.residual;
  return epilogue == LinearEpilogue::UpWithGate || epilogue == LinearEpilogue::GateUp ? b.gateScratch : b.output;
}

// In dispatch order.
using SegmentOrder = metal::InlineVector<const QuantizedSegment *, kFusedSegments>;
static_assert(3 * kFusedSegments + 5 <= metal::kInlineBufferBindings, "a fused dispatch's bindings stay inline");

// Slots past the last segment take no columns and bind its planes again.
template <class Params>
Params fusedSegments(Params params, const LinearPlan &plan, std::span<const QuantizedSegment *const> order,
                     metal::BufferList &bindings) {
  if (order.size() > kFusedSegments || plan.workload().epilogue != LinearEpilogue::None)
    throw std::invalid_argument("a fused block projection takes at most three segments and no epilogue");
  for (size_t i = 0; i < kFusedSegments; ++i) {
    const QuantizedSegment &s = *order[std::min(i, order.size() - 1)];
    if (i < order.size()) {
      params.cols[i] = s.outputSize;
      params.fmt[i] = s.kernelFormat();
      params.offset[i] = s.columnOffset;
    }
    bindings.insert(bindings.end(), {s.plane0, s.plane1Slot(), s.meta});
  }
  return params;
}
GgufDecodeFusedParams decodeFusedSegments(const LinearPlan &plan, std::span<const QuantizedSegment *const> order,
                                          metal::BufferList &bindings) {
  const LinearWorkload w = plan.workload();
  return fusedSegments(GgufDecodeFusedParams{w.matrix.inputSize, plan.configuration().splits, w.matrix.outputSize,
                                             {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
                       plan, order, bindings);
}

// Applies to the graph's last dispatch. Formats are sorted and deduplicated so that equal format sets share a pipeline.
void specializeFormats(metal::CommandGraph &graph, std::span<const uint32_t> ids) {
  if (ids.empty() || ids.size() > kFusedSegments)
    throw std::invalid_argument("a pipeline decodes one to three formats");
  std::array<uint32_t, kFusedSegments> formats{};
  const auto last = std::copy(ids.begin(), ids.end(), formats.begin());
  std::sort(formats.begin(), last);
  const auto distinct = std::unique(formats.begin(), last);
  std::fill(distinct, formats.end(), distinct[-1]);
  graph.specialize({{GGUF_CONSTANT_FORMAT0, formats[0]}, {GGUF_CONSTANT_FORMAT1, formats[1]},
                    {GGUF_CONSTANT_FORMAT2, formats[2]}});
}
void specializeFormats(metal::CommandGraph &graph, std::span<const QuantizedSegment *const> segments) {
  metal::InlineVector<uint32_t, kFusedSegments> formats;
  for (const QuantizedSegment *s : segments) formats.push_back(s->kernelFormat());
  specializeFormats(graph, formats);
}

// Most bytes per tile first, so that the slowest threadgroups do not form the tail.
SegmentOrder heaviestFirst(const std::vector<QuantizedSegment> &segments) {
  SegmentOrder order;
  for (const QuantizedSegment &s : segments) order.push_back(&s);
  const auto bitsPerWeight = [](const QuantizedSegment &s) {
    const QuantFormat &f = s.format();
    return (f.plane0_bytes + f.plane1_bytes) * 8.0 / 32.0 + f.meta_bytes * 8.0 / (32.0 * f.meta_groups);
  };
  std::stable_sort(order.begin(), order.end(), [&](const QuantizedSegment *a, const QuantizedSegment *c) {
    return bitsPerWeight(*a) > bitsPerWeight(*c);
  });
  return order;
}

// One prefill dispatch: all segments of one kernel format `takes` accepts, run as a single grid over their column tiles.
struct PrefillSegments {
  uint32_t kernelFormat;
  std::string format;
  GgufPrefillSegmentsParams params;
  metal::InlineVector<metal::MetalBuffer, 3 * kFusedSegments> planes;
  uint32_t columns;
};
template <class Takes>
metal::InlineVector<PrefillSegments, kFusedSegments> prefillSegments(const Projection &p, const LinearWorkload &w,
                                                                     const Takes &takes) {
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  metal::InlineVector<uint32_t, kFusedSegments> formats;
  for (const QuantizedSegment &s : segments)
    if (takes(s) && std::find(formats.begin(), formats.end(), s.kernelFormat()) == formats.end())
      formats.push_back(s.kernelFormat());
  metal::InlineVector<PrefillSegments, kFusedSegments> dispatches;
  for (const uint32_t format : formats) {
    SegmentOrder group;
    for (const QuantizedSegment &s : segments)
      if (s.kernelFormat() == format) group.push_back(&s);
    if (group.size() > kFusedSegments) throw std::invalid_argument("a block prefill takes at most three segments");
    dispatches.push_back({format, group.front()->name(),
                          {w.matrix.inputSize, w.rows, w.matrix.outputSize, {0, 0, 0}, {0, 0, 0}}, {}, 0});
    PrefillSegments &d = dispatches.back();
    for (size_t i = 0; i < kFusedSegments; ++i) {
      // Slots past the group's last segment bind its planes, which no tile reads.
      const QuantizedSegment &s = *group[std::min(i, group.size() - 1)];
      if (i < group.size()) {
        d.params.cols[i] = s.outputSize;
        d.params.offset[i] = s.columnOffset;
        d.columns += s.outputSize;
      }
      d.planes.insert(d.planes.end(), {s.plane0, s.plane1Slot(), s.meta});
    }
  }
  return dispatches;
}

LinearPlan passOf(const LinearPlan &pair, LinearEpilogue epilogue) {
  const LinearWorkload w = pair.workload();
  return Linear::plan({w.matrix, w.rows, epilogue}, pair.configuration(), pair.destination());
}
// The gate of a two-pass gate/up pair. A gate pass needs a quantized format: float rows have no such kernel.
const QuantizedSegment &gateTensor(const Projection &gate) {
  const QuantizedSegment &tensor = gate.blocks().segments.front();
  if (tensor.isFloat()) throw std::invalid_argument("float segments take no epilogue");
  return tensor;
}

// Calls `tensor(segment, epilogue suffix, output, epilogue input)` once per dispatch, a pair's gate first.
template <class Tensor>
void addDecodeTensor(const LinearBuffers &b, LinearEpilogue epilogue, const QuantizedSegment &segment,
                     const Projection *gate, const Tensor &tensor) {
  if (epilogue != LinearEpilogue::GateUp) {
    tensor(segment, epilogueSuffix(epilogue), b.output, epilogueInput(b, epilogue));
    return;
  }
  tensor(gateTensor(*gate), epilogueSuffix(LinearEpilogue::None), b.gateScratch, b.gateScratch);
  tensor(segment, epilogueSuffix(LinearEpilogue::UpWithGate), b.output, b.gateScratch);
}

// On another lane layout the kernels compute wrong sums and write outside their bounds.
void requireQuadLanes(const KernelCalibration &calibration) {
  if (calibration.matmulLanes != MatmulLanes::Quads)
    throw std::invalid_argument("the matrix and int8 prefill block tiles do not run on this GPU family's matmul lanes");
}

// One-pass kernels decode both tensors in the up's format, so the two must match.
std::pair<const QuantizedSegment &, const QuantizedSegment &> onePassTensors(const Projection &up,
                                                                             const Projection &gate) {
  const QuantizedSegment &g = gate.blocks().segments.front(), &u = up.blocks().segments.front();
  if (g.kernelFormat() != u.kernelFormat())
    throw std::invalid_argument("a one-pass block gate/up takes a gate and an up of one format");
  return {g, u};
}

} // namespace

void LinearPlan::requireConfiguration() const {
  const uint32_t k = workload_.matrix.inputSize;
  const LinearConfig &c = config_;
  if (workload_.epilogue == LinearEpilogue::HyperLow && c.tile != LinearTile::GgufColumn &&
      c.tile != LinearTile::GgufMatrix)
    throw std::invalid_argument("only the column and matrix block tiles run the hyper-connection low step");
  if (workload_.epilogue == LinearEpilogue::HyperMix &&
      ((c.tile != LinearTile::GgufColumn && c.tile != LinearTile::GgufMatrix && c.tile != LinearTile::GgufPrefill) ||
       c.splits != 1 || workload_.matrix.outputSize % (HYPER_CONNECTION_MAXIMUM_STREAMS * GGUF_TILE_COLUMNS)))
    throw std::invalid_argument(
        "only unsplit column, matrix and prefill block tiles of whole stream tiles run the hyper-connection mix");
  if (c.oneGateUpPass && ((c.tile != LinearTile::GgufColumn && !c.decodeInt8) || workload_.rows > kMaximumPairRows ||
                          workload_.epilogue != LinearEpilogue::GateUp))
    throw std::invalid_argument(
        "only a column or int8 staged block gate/up of up to 16 rows runs gate and up in one pass");
  if (c.decodeInt8 && (c.tile != LinearTile::GgufStaged || !decodeInt8TakesSplits(k, c.splits)))
    throw std::invalid_argument("only a staged block plan of whole PQ2_0 blocks per split runs int8 activations");
  if (trellis_) {
    // The matrix tile gives each simdgroup of a partition whole 64-input units; the prefill tile never splits.
    const bool matrix = c.tile == LinearTile::GgufMatrix;
    if ((!matrix && c.tile != LinearTile::GgufPrefill) || !c.validSplits() || k % 64 || c.oneGateUpPass ||
        (workload_.epilogue != LinearEpilogue::None && workload_.epilogue != LinearEpilogue::Residual) ||
        (matrix ? workload_.rows > kMaximumDecodeTileRows || k / 64 < c.splits * trellis_tile_parts(false)
                : c.splits != 1))
      throw std::invalid_argument("an oQh plan runs the matrix tile up to a decode tile's rows or the prefill tile "
                                  "unsplit, whole 64-input units and no epilogue but the residual");
    return;
  }
  if (c.tile == LinearTile::GgufColumn) {
    if (workload_.rows > GGUF_COLUMN_ROWS || !c.validSplits() ||
        (c.splits > 1 && k / 32 < c.splits * GGUF_COLUMN_SPLITS) ||
        workload_.epilogue == LinearEpilogue::UpWithGate ||
        c.oneGateUpPass != (workload_.epilogue == LinearEpilogue::GateUp))
      throw std::invalid_argument(
          "the column block tile takes up to GGUF_COLUMN_ROWS rows, a group per simdgroup, no up-with-gate");
    return;
  }
  if (c.tile == LinearTile::GgufMatrix) {
    if (!c.validSplits() || (c.splits > 1 && k / 32 < c.splits * GGUF_COLUMN_SPLITS) || c.oneGateUpPass)
      throw std::invalid_argument(
          "the matrix block tile takes a group per simdgroup of a split, a gate/up in two passes");
    return;
  }
  if (c.tile == LinearTile::GgufRegister) {
    // Split boundaries fall on coefficient units of at least 64 inputs; addGgufRegister checks each segment's own.
    if (workload_.rows > kMaximumRegisterRows || !c.validSplits() || k / 64 < c.splits)
      throw std::invalid_argument("the register block tile takes up to four table tiles' rows and a K unit per split");
    return;
  }
  if (workload_.epilogue == LinearEpilogue::GateUp && workload_.rows > kMaximumDecodeTileRows &&
      c.tile != LinearTile::GgufPrefillInt8)
    throw std::invalid_argument("a gate/up pair past the decode tiles' rows runs only on the int8 prefill tile");
  if (c.tile == LinearTile::GgufPrefill || c.tile == LinearTile::GgufPrefillInt8 ||
      c.tile == LinearTile::GgufMatrixInt8) {
    if (!c.validSplits() || c.splits > (c.tile == LinearTile::GgufPrefillInt8 ? GGUF_PREFILL_INT8_PARTS : 1) ||
        (c.tile == LinearTile::GgufMatrixInt8 && workload_.rows > kMatrixGroupRows))
      throw std::invalid_argument("invalid block prefill configuration");
    return;
  }
  if (!c.validSplits() || !stagedTakesSplits(k, c.splits))
    throw std::invalid_argument("staged block splits take whole pairs of 32-input steps");
  if (!c.decodeInt8 && workload_.rows > kMaximumStagedRows)
    throw std::invalid_argument("the staged block tile runs plans of up to 192 rows, the int8 tiles of any");
}

uint32_t LinearPlan::storageRows() const noexcept {
  if (trellis_) return trellisStorageRows(workload_.rows, config_.tile == LinearTile::GgufPrefill);
  if (config_.tile == LinearTile::GgufColumn) return workload_.rows;
  if (config_.tile == LinearTile::GgufMatrix || config_.tile == LinearTile::GgufMatrixInt8)
    return matrixStorageRows(workload_.rows);
  if (config_.tile == LinearTile::GgufRegister) return tableTiles(workload_.rows) * GGUF_TABLE16_ROWS;
  if (config_.tile == LinearTile::GgufPrefill || config_.tile == LinearTile::GgufPrefillInt8)
    return prefillStorageRows(workload_.rows);
  return config_.decodeInt8 ? int8StorageRows(workload_.rows) : stagedTileRows(workload_.rows);
}

uint32_t LinearPlan::rowGroups() const noexcept {
  if (config_.tile != LinearTile::GgufStaged) return 1;
  return config_.decodeInt8 ? int8RowGroups(storageRows()).groups : stagedRowGroups(workload_.rows).groups;
}

uint32_t LinearPlan::stagedColumns() const noexcept {
  return config_.decodeInt8 && !config_.oneGateUpPass ? GGUF_TILE_COLUMNS : GGUF_STAGED_COLUMNS;
}

LinearScratchSize LinearPlan::scratchSize() const noexcept {
  const auto [n, k] = workload_.matrix;
  if (trellis_) {
    const bool split = config_.splits > 1;
    return {.partials = split ? uint64_t{config_.splits} * workload_.rows * n * sizeof(float) : 0,
            .counters = split ? uint64_t{n / TRELLIS_OUTPUT_BLOCK} * sizeof(uint32_t) : 0,
            .rotated = trellisRotatedBytes(storageRows(), k, block_, elementBytes(destination_))};
  }
  // Split: [split][row][column] fp32 partials and one counter per 32 columns of each row group.
  if (config_.tile == LinearTile::GgufMatrix)
    return config_.splits > 1
               ? LinearScratchSize{0, 0, uint64_t{config_.splits} * workload_.rows * n * sizeof(float),
                                   uint64_t{matrixRowGroups(workload_.rows).groups} * (n / GGUF_COLUMN_COLUMNS) *
                                       sizeof(uint32_t)}
               : LinearScratchSize{};
  if (config_.tile == LinearTile::GgufColumn) {
    const uint64_t columns = config_.oneGateUpPass ? 2 * uint64_t{n} : n;
    return config_.splits > 1 ? LinearScratchSize{0, 0, uint64_t{config_.splits} * workload_.rows * columns * sizeof(float),
                                                  uint64_t{n / GGUF_COLUMN_COLUMNS} * sizeof(uint32_t)}
                              : LinearScratchSize{};
  }
  // The Table16 table and sums. Split: also partials, and one counter per 64-column tile for all lanes.
  if (config_.tile == LinearTile::GgufRegister) {
    const uint64_t rows = storageRows();
    return {tableBytes(k, rows), tableSumsBytes(LinearInput::Table16, k, rows),
            config_.splits > 1 ? config_.splits * rows * n * sizeof(float) : 0,
            config_.splits > 1 ? uint64_t{n / GGUF_TILE_COLUMNS} * sizeof(uint32_t) : 0};
  }
  if (config_.tile == LinearTile::GgufPrefillInt8 || config_.tile == LinearTile::GgufMatrixInt8)
    return {gguf_prefill_int8_table_bytes(k, storageRows()), gguf_int8_tiles_sums_bytes(k, storageRows()), 0, 0};
  // Split: [split][row][column] fp32 partials, one row group after another, and a counter per column tile of each.
  const uint64_t columns = config_.oneGateUpPass ? 2 * uint64_t{n} : n;
  return config_.splits > 1
      ? LinearScratchSize{0, 0, uint64_t{config_.splits} * storageRows() * columns * sizeof(float),
                          uint64_t{rowGroups()} * (n / stagedColumns()) * sizeof(uint32_t)}
      : LinearScratchSize{};
}

LinearScratchSize Linear::ggufDecodeScratchSize(LinearWorkload w, const UnitFormats &unit,
                                                uint32_t planOutputs) const {
  // A projection side by side takes the configurations of one of its tensors over all its columns.
  LinearWorkload selected = w;
  if (planOutputs) selected.matrix.outputSize = planOutputs;
  LinearScratchSize size;
  for (const LinearConfig &config : decodeConfigurations(calibration_, int8Activations_, step_, selected, unit))
    size.include(LinearPlan(w, config).scratchSize());
  return size;
}

PreparedInput Linear::addGguf(metal::CommandGraph &graph, const LinearBuffers &b, const Projection &p,
                              const LinearPlan &plan, const Projection *gate) const {
  const LinearWorkload w = plan.workload();
  const uint32_t k = w.matrix.inputSize;
  const bool trellis = p.isTrellis();
  if (trellis && !plan.trellis_) throw std::invalid_argument("an oQh projection runs an oQh plan");
  requireSegments(p, w.matrix, trellis);
  if (gate) requireSegments(*gate, w.matrix);
  if (plan.configuration().decodeInt8 &&
      !unitFormats(std::array<const Projection *, 2>{&p, gate}).decodeInt8Takes())
    throw std::invalid_argument("only a rotated PQ2_0 projection takes int8 activations");
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  if (std::ranges::any_of(segments, &QuantizedSegment::isFloat)) {
    // The quantized segments, which precede the float ones, run the plan's tiles, beside those: each segment writes
    // columns of its own.
    addGgufFloatSegments(graph, b, p, plan);
    const Projection quantized = p.segmentsThat(std::not_fn(&QuantizedSegment::isFloat));
    PreparedInput prepared = b.prepared;
    if (!quantized.blocks().segments.empty())
      graph.beside([&] { prepared = addGguf(graph, b, quantized, plan, gate); });
    return prepared;
  }
  if (trellis) {
    // Rotate each block into the scratch once, with each block's sum; the tiles read it as their input.
    const uint32_t block = p.rotation.block, storage = plan.storageRows();
    if (!p.rotation.bits || !trellis_rotation_block(block) || k % block)
      throw std::invalid_argument("an oQh projection takes its segments' rotation of 64 to 4096 inputs");
    requireBytes(p.rotation.signs, k / 8, "trellis input signs");
    // For an fp32 destination the rows also store their low parts, which the tile adds.
    const uint32_t bytes = elementBytes(plan.destination());
    requireBytes(b.scratch.rotated, trellisRotatedBytes(storage, k, block, bytes), "trellis rotated input");
    graph.add(std::string("gguf_rotate_bits_") + (bytes == 4 ? "f32_" : "") + "b" + std::to_string(block),
              {b.input, p.rotation.signs, b.scratch.rotated},
              TrellisRotationParams{k, static_cast<uint32_t>(trellisSumsOffset(storage, k, bytes)),
                                    static_cast<uint32_t>(trellisLowOffset(storage, k, bytes))},
              {k / block, w.rows, 1},
              {trellis_rotation_threads(block), 1, 1});
    LinearBuffers rotated = b;
    rotated.input = b.scratch.rotated;
    rotated.prepared = {};
    addTrellis(graph, rotated, p, plan);
    return {};
  }
  if (p.rotation) {
    // The segments, and a pair's gate, read the input rotated once into the scratch; the tiles discard padding rows.
    if (gate && !gate->rotation.signs.sameView(p.rotation.signs))
      throw std::invalid_argument("a rotated gate/up pair takes one rotation");
    if (k % GGUF_ROTATION_BLOCK)
      throw std::invalid_argument("a rotated projection takes whole rotation blocks");
    requireBytes(p.rotation.signs, k, "rotation sign");
    LinearBuffers rotated = b;
    rotated.input = b.scratch.rotated;
    rotated.prepared = {};
    Projection plain = p;
    plain.rotation = {};
    if (plan.configuration().decodeInt8) {
      // The rotation writes int8 rows and their scales, one row group's or all groups', as the tiles read them.
      const uint32_t rows = plan.storageRows();
      const Int8RowGroups groups = int8RowGroups(rows);
      requireBytes(b.scratch.rotated, gguf_rotation_int8_bytes(k, rows), "projection int8 rows");
      graph.add("gguf_rotate_int8", {b.input, p.rotation.signs, b.scratch.rotated}, GgufRotationInt8Params{k, groups.rows},
                {k / GGUF_ROTATION_BLOCK, std::min(w.rows, groups.rows), groups.groups}, {GGUF_ROTATION_THREADS, 1, 1});
      graph.specialize({{GGUF_CONSTANT_INT8_ROW_GROUPS, groups.groups}});
      addGgufStaged(graph, rotated, plain, plan, gate);
      return {};
    }
    graph.add("gguf_rotate", {b.input, p.rotation.signs, b.scratch.rotated}, GgufRotationParams{k},
              {k / GGUF_ROTATION_BLOCK, w.rows, 1}, {GGUF_ROTATION_THREADS, 1, 1});
    addGguf(graph, rotated, plain, plan, gate);
    return {};
  }
  if (segments.size() > kFusedSegments) {
    // Each part reads the scratch table the one before it left; those of plain rows run beside each other.
    LinearBuffers part = b;
    const auto add = [&](size_t first) {
      part.prepared = addGguf(graph, part, p.segmentView(first, kFusedSegments), plan, nullptr);
    };
    add(0);
    for (size_t first = kFusedSegments; first < segments.size(); first += kFusedSegments)
      if (plan.input() == LinearInput::Plain && !plan.scratchSize().input) graph.beside([&] { add(first); });
      else add(first);
    return part.prepared;
  }
  switch (plan.configuration().tile) {
  case LinearTile::GgufRegister: addGgufRegister(graph, b, p, plan, gate); break;
  case LinearTile::GgufStaged: addGgufStaged(graph, b, p, plan, gate); break;
  case LinearTile::GgufPrefill: addGgufPrefill(graph, b, p, plan, gate); break;
  case LinearTile::GgufMatrixInt8:
  case LinearTile::GgufPrefillInt8: return {b.input, addGgufInt8(graph, b, p, plan, gate)};
  case LinearTile::GgufColumn: addGgufColumn(graph, b, p, plan, gate); break;
  case LinearTile::GgufMatrix: addGgufMatrix(graph, b, p, plan, gate); break;
  }
  return plan.input() == LinearInput::Plain ? b.prepared : PreparedInput{b.input, plan.input()};
}

void Linear::addGgufStaged(metal::CommandGraph &graph, const LinearBuffers &b,
                             const Projection &p, const LinearPlan &plan,
                             const Projection *gate) const {
  const LinearWorkload w = plan.workload();
  const LinearConfig config = plan.configuration();
  const auto [n, k] = w.matrix;
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  const uint32_t rows = plan.storageRows(), splits = config.splits;
  const auto [partials, counters] = splitScratch(b, splits);
  const uint32_t groups = plan.rowGroups(), height = rows / groups,
                 simdgroups = config.decodeInt8 ? 1 : gguf_fragment_simdgroups(height);
  const std::string tile = config.decodeInt8 ? "m" + std::to_string(height) : "s" + std::to_string(simdgroups);
  const uint32_t tileColumns = plan.stagedColumns();
  const auto dispatch = [&](std::string kernel, metal::BufferList bindings, const auto &params, uint32_t columns) {
    graph.add(std::move(kernel), std::move(bindings), params, {columns / tileColumns, splits, groups},
              {simdgroups * tileColumns, 1, 1});
    graph.specialize({{GGUF_CONSTANT_STAGED_SPLIT, splits > 1}, {GGUF_CONSTANT_STAGED_ROWS, height}});
  };
  if (config.decodeInt8)
    for (const Projection *q : {&p, gate})
      if (q)
        for (const QuantizedSegment &s : q->blocks().segments)
          if (s.formatId != segments.front().formatId || (k / 32) % (splits * s.format().meta_groups))
            throw std::invalid_argument("the int8 tiles take segments of one format, whole blocks of it per split");
  const auto tensor = [&](const QuantizedSegment &s, char epilogue, const metal::MetalBuffer &output,
                          const metal::MetalBuffer &aux) {
    dispatch(decodeKernel(config.decodeInt8, s.name(), tile),
             {b.input, s.plane0, s.plane1Slot(), s.meta, output, partials, counters, aux},
             GgufDecodeParams{k, splits, n, s.columnOffset}, s.outputSize);
    specializeEpilogue(graph, epilogue, plan.destination());
  };
  const auto fused = [&] {
    const SegmentOrder order = heaviestFirst(segments);
    metal::BufferList bindings{b.input};
    const GgufDecodeFusedParams params = decodeFusedSegments(plan, order, bindings);
    bindings.insert(bindings.end(), {b.output, partials, counters});
    if (config.decodeInt8) {
      dispatch(decodeKernel(true, std::string(segments.front().name()) + "_fused", tile), std::move(bindings), params,
               segmentColumns(p));
      graph.specialize({{GGUF_CONSTANT_INT8_ROW_GROUPS, groups}});
      return;
    }
    dispatch(decodeKernel(false, "fused", tile), std::move(bindings), params, segmentColumns(p));
    specializeFormats(graph, order);
  };
  if (config.oneGateUpPass) {
    const auto [g, u] = onePassTensors(p, *gate);
    dispatch(decodeKernel(true, u.name(), tile + "_gate_up"),
             {b.input, g.plane0, g.plane1Slot(), g.meta, u.plane0, u.plane1Slot(), u.meta, b.output, partials, counters},
             GgufDecodeParams{k, splits, n, u.columnOffset}, u.outputSize);
    return;
  }
  if (segments.size() > 1 && w.epilogue == LinearEpilogue::None && plan.destination() == FloatOutput::BFloat16) {
    fused();
    return;
  }
  for (const QuantizedSegment &s : segments) addDecodeTensor(b, w.epilogue, s, gate, tensor);
}

// One dispatch per format, or one for all formats of a few plain bf16 rows.
void Linear::addGgufPrefill(metal::CommandGraph &graph, const LinearBuffers &b,
                            const Projection &p, const LinearPlan &plan, const Projection *gate) const {
  const LinearWorkload w = plan.workload();
  if (w.epilogue == LinearEpilogue::GateUp) {
    (void)gateTensor(*gate);
    addGgufPrefill(graph, {.input = b.input, .output = b.gateScratch}, *gate, passOf(plan, LinearEpilogue::None),
                   nullptr);
    addGgufPrefill(graph, b, p, passOf(plan, LinearEpilogue::UpWithGate), nullptr);
    return;
  }
  const auto [n, k] = w.matrix;
  const auto grid = [&](uint32_t columns, uint32_t wholeGroups) {
    return metal::DispatchSize{uint64_t{columns} / GGUF_TILE_COLUMNS * gguf_prefill_groups(w.rows, wholeGroups), 1, 1};
  };
  const auto walk = [&](uint32_t format, uint32_t wholeGroups) {
    return prefillWalk(calibration_, format, gguf_prefill_groups(w.rows, wholeGroups));
  };
  if (w.epilogue == LinearEpilogue::HyperMix) {
    const std::vector<QuantizedSegment> &segments = p.blocks().segments;
    if (segments.size() != 1 || p.planeInputs())
      throw std::invalid_argument("hyper-connection mix takes a single quantized segment of whole rows");
    const QuantizedSegment &s = segments.front();
    const uint32_t wholeGroups = prefillWholeGroups(calibration_, w.rows, n);
    graph.add(prefillKernel(s.name(), epilogueSuffix(w.epilogue)),
              {b.input, s.plane0, s.plane1Slot(), s.meta, b.output, b.residual},
              GgufPrefillMixParams{{w.rows, k, n, s.columnOffset, s.kernelFormat(), 1}, wholeGroups,
                                   walk(s.formatId, wholeGroups)},
              grid(n, wholeGroups), {GGUF_STAGED_THREADS, 1, 1});
    return;
  }
  const auto dispatches = prefillSegments(p, w, [](const QuantizedSegment &) { return true; });
  const auto shares = [&](const PrefillSegments &d) {
    return prefillSharesStage(calibration_, d.kernelFormat, w.rows, d.columns, k);
  };
  // A graph that only prepares pipelines names every kernel that fewer rows could choose.
  const bool several = calibration_.projection.prefillFused && dispatches.size() > 1 &&
                       w.epilogue == LinearEpilogue::None && plan.destination() == FloatOutput::BFloat16;
  const bool fused = several && w.rows <= kWholeProjectionRows &&
                     std::none_of(dispatches.begin(), dispatches.end(), shares);
  if (fused || (several && graph.preparesAlternates())) {
    // The first segment's weights ask the most of the memory, so its format chooses the walk.
    const SegmentOrder order = heaviestFirst(p.blocks().segments);
    const uint32_t columns = segmentColumns(p), wholeGroups = prefillWholeGroups(calibration_, w.rows, columns);
    metal::BufferList bindings{b.input};
    const GgufPrefillFusedParams params =
        fusedSegments(GgufPrefillFusedParams{k, w.rows, n, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, wholeGroups,
                                             walk(order.front()->formatId, wholeGroups)},
                      plan, order, bindings);
    bindings.push_back(b.output);
    graph.add("gguf_prefill_fused", std::move(bindings), params, grid(columns, wholeGroups), {GGUF_STAGED_THREADS, 1, 1});
    specializeFormats(graph, order);
  }
  if (fused) return;
  for (const PrefillSegments &d : dispatches) {
    metal::BufferList bindings{b.input};
    bindings.insert(bindings.end(), d.planes.begin(), d.planes.end());
    bindings.insert(bindings.end(), {b.output, epilogueInput(b, w.epilogue)});
    const uint32_t wholeGroups = prefillWholeGroups(calibration_, w.rows, d.columns);
    const GgufPrefillParams params{d.params, wholeGroups, walk(d.kernelFormat, wholeGroups),
                                   p.planeInputs() ? p.planeInputs() : k};
    const char epilogue = epilogueSuffix(w.epilogue);
    const std::string own = kernelInstance(prefillKernel(d.format, epilogue), plan.destination());
    if (!shares(d)) {
      graph.add(own, std::move(bindings), params, grid(d.columns, wholeGroups), {GGUF_STAGED_THREADS, 1, 1});
      continue;
    }
    graph.add(kernelInstance(prefillKernel("shared_" + d.format, epilogue), plan.destination()),
              std::move(bindings), params,
              {(w.rows + GGUF_PREFILL_SHARED_ROWS - 1) / GGUF_PREFILL_SHARED_ROWS, d.columns / GGUF_TILE_COLUMNS, 1},
              {GGUF_PREFILL_SHARED_THREADS, 1, 1});
    // Fewer rows run on stages of their own; a graph that never runs names that kernel too.
    graph.alternate(own);
  }
}

// Formats of one layout run one after another, so that the rows are quantized at most once for each.
LinearInput Linear::addGgufInt8(metal::CommandGraph &graph, const LinearBuffers &b, const Projection &p,
                                const LinearPlan &plan, const Projection *gate) const {
  requireQuadLanes(calibration_);
  const LinearWorkload w = plan.workload();
  const bool pair = w.epilogue == LinearEpilogue::GateUp && plan.configuration().tile == LinearTile::GgufPrefillInt8 &&
                    int8PairTakes(calibration_, w.rows, *gate, p);
  if (w.epilogue == LinearEpilogue::GateUp && !pair) {
    LinearBuffers pass{.input = b.input, .output = b.gateScratch, .scratch = b.scratch, .prepared = b.prepared};
    const LinearInput held = addGgufInt8(graph, pass, *gate, passOf(plan, LinearEpilogue::None), nullptr);
    pass = b;
    pass.prepared = {b.input, held};
    return addGgufInt8(graph, pass, p, passOf(plan, LinearEpilogue::UpWithGate), nullptr);
  }
  const uint32_t k = w.matrix.inputSize, storage = plan.storageRows(),
                 rowTiles = (w.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  const auto layoutOf = [](const PrefillSegments &d) { return int8PrefillInput(d.kernelFormat); };
  const auto addBf16 = [&](const Projection &segments) {
    addGgufPrefill(graph, b, segments, Linear::plan(w, {.tile = LinearTile::GgufPrefill}, plan.destination()), nullptr);
  };
  // By segment, those the tile does not take run in bf16.
  const auto takes = [&](const QuantizedSegment &s) { return !p.int8BySegment || int8PrefillTakes(calibration_, s); };
  const bool apart = !std::ranges::all_of(p.blocks().segments, takes);
  for (const QuantizedSegment &s : p.blocks().segments)
    if (takes(s) && !quant_prefill_int8_inputs(s.kernelFormat()))
      throw std::invalid_argument(std::string("the int8 prefill tile does not take ") + s.name() + " weights");
  const std::string epilogue(1, epilogueSuffix(pair ? LinearEpilogue::None : w.epilogue));
  // Fewer rows run the bf16 tile, whose kernels a graph that never runs names too.
  if (graph.preparesAlternates() && (apart || p.shape().formats.prefillLookups)) addBf16(p);
  if (apart) addBf16(p.segmentsThat(std::not_fn(takes)));
  LinearInput held = b.prepared.source.sameView(b.input) ? b.prepared.layout : LinearInput::Plain;
  metal::InlineVector<PrefillSegments, kFusedSegments> dispatches = prefillSegments(p, w, takes);
  std::ranges::stable_sort(dispatches, {}, layoutOf);
  for (const PrefillSegments &d : dispatches) {
    if (const LinearInput layout = layoutOf(d); layout != held) {
      addGgufPrefillInt8Quantize(graph, b.input, b.scratch.input, b.scratch.sums, k, w.rows, storage, layout);
      held = layout;
    }
    // A pair's gate stands in the second segment's place.
    metal::InlineVector<metal::MetalBuffer, 3 * kFusedSegments> planes = d.planes;
    if (pair) {
      const QuantizedSegment &s = gateTensor(*gate);
      planes[3] = s.plane0, planes[4] = s.plane1Slot(), planes[5] = s.meta;
    }
    metal::BufferList bindings{b.scratch.input};
    bindings.insert(bindings.end(), planes.begin(), planes.end());
    bindings.insert(bindings.end(), {b.output, pair ? b.output : epilogueInput(b, w.epilogue), b.scratch.sums});
    if (plan.configuration().tile == LinearTile::GgufMatrixInt8) {
      const uint32_t tileRows = std::min(storage, calibration_.projection.matrixInt8Rows);
      graph.add(kernelInstance("gguf_matrix_int8_" + d.format + "_" + epilogue, plan.destination()) + "_m" +
                    std::to_string(tileRows),
                std::move(bindings), GgufPrefillInt8Params{d.params, storage, k, 0, 0},
                {uint64_t{d.columns} / GGUF_COLUMN_COLUMNS * (storage / tileRows), 1, 1}, {GGUF_COLUMN_THREADS, 1, 1});
      continue;
    }
    // A simdgroup, or a team of them, for each row tile and 32 columns.
    const bool staged = quant_prefill_int8_stage_format(d.kernelFormat),
               teams = calibration_.projection.int8Teams && quant_prefill_int8_team_format(d.kernelFormat);
    const uint32_t splits = plan.configuration().splits, team = pair ? 2 : splits;
    const auto [stack, across] = int8PrefillThreadgroup(calibration_, w.rows, d.columns, k, d.kernelFormat, team);
    const uint32_t simdgroups = stack * across * team,
                   groups = d.columns / (GGUF_TILE_COLUMNS / GGUF_PREFILL_INT8_SIMDGROUPS * across) *
                            ((rowTiles + stack - 1) / stack),
                   width = staged || teams ? groups : GGUF_PREFILL_INT8_GRID;
    const std::string kernel = kernelInstance(
        std::string("gguf_prefill_int8_") + (staged ? "shared_" : "") + d.format + "_" + epilogue, plan.destination());
    graph.add(kernel, std::move(bindings),
              GgufPrefillInt8Params{d.params, storage, p.planeInputs() ? p.planeInputs() : k,
                                    std::max(int8PrefillWalk(calibration_, w.rows, k, d.kernelFormat), stack), stack},
              {width, (groups + width - 1) / width, 1}, {simdgroups * 32, 1, 1});
    if (staged) {
      graph.specialize({{GGUF_CONSTANT_PREFILL_INT8_AHEAD, calibration_.projection.int8ReadsAhead}});
      continue;
    }
    const auto share = [&](uint32_t parts, bool gated) {
      graph.specialize({{GGUF_CONSTANT_PREFILL_INT8_PARTS, parts},
                        {GGUF_CONSTANT_PREFILL_INT8_PAIR, gated},
                        {GGUF_CONSTANT_PREFILL_INT8_HALVES, teams}});
    };
    share(pair ? 1 : splits, pair);
    if (!teams || !graph.preparesAlternates()) continue;
    // Shorter chunks share their tiles.
    for (const auto &[parts, gated] : {std::pair{2u, false}, {GGUF_PREFILL_INT8_PARTS, false}, {1u, true}}) {
      if ((parts == splits && gated == pair) || (gated && w.epilogue != LinearEpilogue::None)) continue;
      graph.alternate(kernel);
      share(parts, gated);
    }
  }
  return held;
}

void Linear::addGgufRegister(metal::CommandGraph &graph, const LinearBuffers &b,
                             const Projection &p, const LinearPlan &plan,
                             const Projection *gate) const {
  const LinearWorkload w = plan.workload();
  const LinearConfig config = plan.configuration();
  const auto [n, k] = w.matrix;
  const uint32_t lanes = tableTiles(w.rows);
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  for (const Projection *q : {&p, gate})
    if (q)
      for (const QuantizedSegment &s : q->blocks().segments) {
        if (!quant_register_tensor(s.formatId, s.inputSize))
          throw std::invalid_argument(std::string("the register tile does not take ") + s.name() + " weights of " +
                                      std::to_string(s.inputSize) + " inputs");
        if (s.inputSize / quant_register_unit(s.formatId) < config.splits)
          throw std::invalid_argument(std::string("the register tile takes a coefficient unit per split: ") +
                                      std::to_string(config.splits) + " splits of " + s.name() + " weights of " +
                                      std::to_string(s.inputSize) + " inputs");
      }
  if (b.prepared.layout != LinearInput::Table16 || !b.prepared.source.sameView(b.input))
    graph.add("decode_linear_gguf_prepare", {b.input, b.scratch.input, b.scratch.sums}, k,
              {k / 32, lanes, 1}, {128, 1, 1});
  const std::string suffix = "_l" + std::to_string(lanes);
  const auto [partials, counters] = splitScratch(b, config.splits);
  // The fused kernel writes bf16, so fp32 rows take a dispatch per tensor.
  if (segments.size() > 1 && plan.destination() == FloatOutput::BFloat16) {
    SegmentOrder order;
    for (const QuantizedSegment &s : segments) order.push_back(&s);
    metal::BufferList bindings{b.scratch.input, b.scratch.sums};
    const GgufDecodeFusedParams params = decodeFusedSegments(plan, order, bindings);
    bindings.insert(bindings.end(), {b.output, partials, counters});
    graph.add("gguf_decode_sg_fused" + suffix, std::move(bindings), params,
              {segmentColumns(p) / GGUF_TILE_COLUMNS, config.splits, 1}, {GGUF_REGISTER_THREADS, 1, 1});
    specializeFormats(graph, order);
    return;
  }
  const auto tensor = [&](const QuantizedSegment &s, char epilogue, const metal::MetalBuffer &output,
                          const metal::MetalBuffer &aux) {
    graph.add(std::string("gguf_decode_sg_") + s.name() + suffix,
              {b.scratch.input, b.scratch.sums, s.plane0, s.plane1Slot(), s.meta, output, partials, counters, aux},
              GgufDecodeParams{k, config.splits, n, s.columnOffset},
              {s.outputSize / GGUF_TILE_COLUMNS, config.splits, 1}, {GGUF_REGISTER_THREADS, 1, 1});
    specializeEpilogue(graph, epilogue, plan.destination());
  };
  if (segments.size() == 1) {
    addDecodeTensor(b, w.epilogue, segments.front(), gate, tensor);
    return;
  }
  for (const QuantizedSegment &s : segments) tensor(s, epilogueSuffix(w.epilogue), b.output, b.output);
}

// Fused segments share one dispatch where they can: a narrow segment alone is too small a grid to fill the GPU.
void Linear::addGgufColumn(metal::CommandGraph &graph, const LinearBuffers &b, const Projection &p,
                           const LinearPlan &plan, const Projection *gate) const {
  const LinearWorkload w = plan.workload();
  const uint32_t splits = plan.configuration().splits;
  const auto [partials, counters] = splitScratch(b, splits);
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  const auto add = [&](std::string name, metal::BufferList bindings, const QuantizedSegment &s) {
    bindings.insert(bindings.end(), {partials, counters});
    graph.add(std::move(name), std::move(bindings),
              GgufColumnParams{w.rows, w.matrix.inputSize, w.matrix.outputSize, s.columnOffset, s.kernelFormat(), splits},
              {s.outputSize / GGUF_COLUMN_COLUMNS, splits, 1}, {GGUF_COLUMN_THREADS, 1, 1});
    specializeFormats(graph, std::array{&s});
  };
  if (gate) {
    const auto [g, u] = onePassTensors(p, *gate);
    add("gguf_column_gate_up", {b.input, g.plane0, g.plane1Slot(), g.meta, b.output, u.plane0, u.plane1Slot(), u.meta},
        u);
    return;
  }
  if (segments.size() > 1 && w.epilogue == LinearEpilogue::None && plan.destination() == FloatOutput::BFloat16) {
    const SegmentOrder order = heaviestFirst(segments);
    metal::BufferList bindings{b.input};
    const GgufColumnFusedParams params = fusedSegments(
        GgufColumnFusedParams{w.rows, w.matrix.inputSize, w.matrix.outputSize, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, splits},
        plan, order, bindings);
    bindings.insert(bindings.end(), {b.output, partials, counters});
    graph.add("gguf_column_fused", std::move(bindings), params, {segmentColumns(p) / GGUF_COLUMN_COLUMNS, splits, 1},
              {GGUF_COLUMN_THREADS, 1, 1});
    specializeFormats(graph, order);
    return;
  }
  if (w.epilogue == LinearEpilogue::HyperMix) {
    if (segments.size() != 1) throw std::invalid_argument("hyper-connection mix takes a single quantized segment");
    const QuantizedSegment &s = segments.front();
    const uint32_t hidden = w.matrix.outputSize / HYPER_CONNECTION_MAXIMUM_STREAMS;
    graph.add("gguf_column_u", {b.input, s.plane0, s.plane1Slot(), s.meta, b.output, b.residual},
              GgufColumnParams{w.rows, w.matrix.inputSize, w.matrix.outputSize, s.columnOffset, s.kernelFormat(), splits},
              {hidden / GGUF_COLUMN_COLUMNS, 1, 1}, {GGUF_COLUMN_THREADS, 1, 1});
    specializeFormats(graph, std::array{&s});
    return;
  }
  for (const QuantizedSegment &s : segments) {
    if (w.epilogue == LinearEpilogue::Residual) {
      add("gguf_column_r", {b.input, s.plane0, s.plane1Slot(), s.meta, b.output, b.residual}, s);
      continue;
    }
    add(kernelInstance(std::string("gguf_column_") + epilogueSuffix(w.epilogue), plan.destination()),
        {b.input, s.plane0, s.plane1Slot(), s.meta, b.output}, s);
  }
}

static_assert(TRELLIS_PREFILL_SIMDGROUPS * 32 == TRELLIS_OUTPUT_BLOCK, "the oQh prefill tile's simdgroups hold two strips");
void Linear::addTrellis(metal::CommandGraph &graph, const LinearBuffers &b, const Projection &p,
                        const LinearPlan &plan) const {
  const LinearWorkload w = plan.workload();
  const auto [n, k] = w.matrix;
  const bool prefill = plan.configuration().tile == LinearTile::GgufPrefill;
  const uint32_t splits = plan.configuration().splits, storage = plan.storageRows();
  const bool staged = trellisStaged(calibration_);
  const auto [partials, counters] = splitScratch(b, splits);
  const bool residual = w.epilogue == LinearEpilogue::Residual;
  const std::string epilogue = residual ? "r" : plan.destination() == FloatOutput::Float32 ? "a_f32" : "a";
  const std::string kernel = prefill ? "gguf_prefill_trellis_" + epilogue
                                     : std::string("gguf_matrix_trellis_") + (staged ? "s" : "") + epilogue + "_m" +
                                           std::to_string(trellisKernelRows(w.rows, staged));
  // The most words per tile first, so that they do not form the tail.
  SegmentOrder order;
  for (const QuantizedSegment &s : p.blocks().segments) order.push_back(&s);
  if (order.empty() || order.size() > kFusedSegments)
    throw std::invalid_argument("an oQh projection takes one to three segments");
  std::stable_sort(order.begin(), order.end(), [](const QuantizedSegment *a, const QuantizedSegment *c) {
    return a->trellisCode > c->trellisCode;
  });
  GgufTrellisParams params{w.rows, k, n, {}, {}, {}, splits, p.rotation.block,
                           static_cast<uint32_t>(trellisSumsOffset(storage, k, elementBytes(plan.destination()))),
                           static_cast<uint32_t>(trellisLowOffset(storage, k, elementBytes(plan.destination())))};
  metal::BufferList bindings{b.input};
  metal::InlineVector<uint32_t, kFusedSegments> codes;
  uint32_t columns = 0;
  for (size_t i = 0; i < kFusedSegments; ++i) {
    const QuantizedSegment &s = *order[std::min(i, order.size() - 1)];
    if (s.outputSize % TRELLIS_OUTPUT_BLOCK || s.columnOffset % TRELLIS_OUTPUT_BLOCK)
      throw std::invalid_argument("an oQh segment takes whole output blocks");
    if (i < order.size()) {
      params.cols[i] = s.outputSize;
      params.code[i] = s.trellisCode;
      params.offset[i] = s.columnOffset;
      columns += s.outputSize;
      codes.push_back(s.trellisCode);
    }
    bindings.insert(bindings.end(), {s.plane0, s.plane1, s.meta});
  }
  bindings.insert(bindings.end(), {b.output, residual ? b.residual : b.input});
  if (prefill)
    graph.add(kernel, std::move(bindings), params,
              {(w.rows + TRELLIS_PREFILL_ROWS - 1) / TRELLIS_PREFILL_ROWS, columns / TRELLIS_OUTPUT_BLOCK, 1},
              {TRELLIS_PREFILL_THREADS, 1, 1});
  else {
    bindings.insert(bindings.end(), {partials, counters});
    graph.add(kernel, std::move(bindings), params, {columns / TRELLIS_OUTPUT_BLOCK, splits, 1},
              {trellis_tile_threads(staged), 1, 1});
  }
  specializeFormats(graph, codes);
}

// Keep output A in the attention layout. Each group owns one independent projection and writes directly into its slice
// of the joined result.
bool Linear::addGroupedOutput(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                              std::span<const Projection> groups, const metal::MetalBuffer &output,
                              uint32_t rows, const LinearScratch &scratch, uint32_t planRows) const {
  const uint32_t width = planRows ? planRows : rows;
  if (groups.size() != 8 || !rows || rows > width || width != 8)
    return false;
  constexpr uint32_t kInputs = 4096, kRank = 1024, kJoined = 8 * kRank;
  if (input.sizeBytes() < 16 * 8 * kInputs * 2 || output.sizeBytes() < 16 * kJoined * 2) return false;
  uint32_t splits = 0;
  const QuantizedSegment *first = nullptr;
  metal::BufferList bindings{input, output, output, output};
  for (const auto &projection : groups) {
    if (projection.lora || projection.rotation || projection.inputSize != kInputs || projection.outputSize != kRank ||
        projection.planeInputs() || projection.destination != FloatOutput::BFloat16 ||
        projection.blocks().segments.size() != 1) return false;
    const auto &segment = projection.blocks().segments.front();
    if (segment.layout != QuantizedSegment::Layout::Planes || segment.outputSize != kRank || segment.columnOffset)
      return false;
    const auto selected = plan(projection, rows, LinearEpilogue::None, nullptr, width);
    if (selected.configuration().tile != LinearTile::GgufMatrix || selected.storageRows() != 16) return false;
    if (first && (splits != selected.configuration().splits || first->formatId != segment.formatId)) return false;
    requireSegmentPlanes(segment, "grouped output A");
    first = &segment;
    splits = selected.configuration().splits;
    bindings.insert(bindings.end(), {segment.plane0, segment.plane1Slot(), segment.meta});
  }
  if (splits > 1) {
    if (scratch.partials.sizeBytes() < uint64_t{rows} * kJoined * splits * 4 ||
        scratch.counters.sizeBytes() < kJoined / GGUF_COLUMN_COLUMNS * 4) return false;
    bindings[2] = scratch.partials;
    bindings[3] = scratch.counters;
  }
  graph.add("gguf_matrix_output8_m16", std::move(bindings),
            GgufColumnParams{rows, kInputs, kJoined, 0, first->formatId, splits},
            {kRank / GGUF_COLUMN_COLUMNS, splits, 8}, {GGUF_COLUMN_THREADS, 1, 1});
  specializeFormats(graph, std::array{first});
  return true;
}

// Each projection's plan is the one its own dispatch would take, K partitions included, so its threadgroups sum the
// same chains in the same order (gguf_matrix::project, gguf_matrix::project_whole). A threadgroup of a K partition
// walks the longer the fewer its projection has: that projection's come first, so that they do not form the tail.
bool Linear::addInputs(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                       std::array<const Projection *, GGUF_INPUTS> projections,
                       const std::array<metal::MetalBuffer, GGUF_INPUTS> &outputs, uint32_t rows,
                       uint32_t planRows) const {
  if (!rows || rows > GGUF_INPUTS_ROWS) return false;
  const uint32_t k = projections.front()->inputSize;
  if (input.sizeBytes() < uint64_t{GGUF_FRAGMENT_ROWS} * k * 2) return false;
  std::array<uint32_t, GGUF_INPUTS> splits{}, order{};
  for (uint32_t i = 0; i < GGUF_INPUTS; ++i) {
    const Projection &p = *projections[i];
    if (p.lora || p.rotation || p.planeInputs() || p.inputSize != k || p.destination != FloatOutput::BFloat16 ||
        p.blocks().segments.size() != 1)
      return false;
    const QuantizedSegment &segment = p.blocks().segments.front();
    if (segment.layout != QuantizedSegment::Layout::Planes || segment.outputSize != p.outputSize ||
        segment.columnOffset || p.outputSize % GGUF_COLUMN_COLUMNS)
      return false;
    const LinearPlan selected = plan(p, rows, LinearEpilogue::None, nullptr, planRows);
    if (selected.configuration().tile != LinearTile::GgufMatrix || selected.storageRows() != GGUF_FRAGMENT_ROWS ||
        outputs[i].sizeBytes() < uint64_t{rows} * p.outputSize * 2)
      return false;
    requireSegmentPlanes(segment, "projection of shared inputs");
    splits[i] = selected.configuration().splits;
    if (!splits[i] || splits[i] > GGUF_COLUMN_SPLITS) return false;
    order[i] = i;
  }
  std::ranges::stable_sort(order, {}, [&](uint32_t i) { return splits[i]; });
  GgufInputsParams params{.rows = rows, .input_size = k, .cols = {}, .fmt = {}, .splits = {}};
  std::array<const QuantizedSegment *, GGUF_INPUTS> segments{};
  metal::BufferList bindings{input};
  uint32_t threadgroups = 0;
  for (uint32_t at = 0; at < GGUF_INPUTS; ++at) {
    const uint32_t i = order[at], tiles = projections[i]->outputSize / GGUF_COLUMN_COLUMNS;
    const QuantizedSegment &segment = projections[i]->blocks().segments.front();
    segments[at] = &segment;
    params.cols[at] = projections[i]->outputSize;
    params.fmt[at] = segment.formatId;
    params.splits[at] = splits[i];
    threadgroups += tiles;
    bindings.insert(bindings.end(), {segment.plane0, segment.plane1Slot(), segment.meta, outputs[i]});
  }
  graph.add("gguf_matrix_inputs_whole_m16", std::move(bindings), params, {threadgroups, 1, 1},
            {GGUF_INPUTS_THREADS, 1, 1});
  specializeFormats(graph, segments);
  return true;
}

// The checks are addInputs', of one projection and one K partition.
std::optional<Linear::MatrixTile> Linear::matrixTile(const Projection &p, const metal::MetalBuffer &input,
                                                     const metal::MetalBuffer &output, uint32_t rows,
                                                     uint32_t planRows) const {
  if (!rows || rows > GGUF_FRAGMENT_ROWS || p.lora || p.rotation ||
      p.planeInputs() || p.destination != FloatOutput::BFloat16 || p.blocks().segments.size() != 1)
    return std::nullopt;
  const QuantizedSegment &segment = p.blocks().segments.front();
  if (segment.layout != QuantizedSegment::Layout::Planes || segment.outputSize != p.outputSize ||
      segment.columnOffset || p.outputSize % GGUF_COLUMN_COLUMNS)
    return std::nullopt;
  const LinearPlan selected = plan(p, rows, LinearEpilogue::None, nullptr, planRows);
  if (selected.configuration().tile != LinearTile::GgufMatrix || selected.storageRows() != GGUF_FRAGMENT_ROWS ||
      selected.configuration().splits != 1)
    return std::nullopt;
  requireSegmentPlanes(segment, "matrix beside other work");
  requireBytes(input, uint64_t{GGUF_FRAGMENT_ROWS} * p.inputSize * sizeof(uint16_t), "matrix input");
  requireBytes(output, uint64_t{rows} * p.outputSize * sizeof(uint16_t), "matrix output");
  return MatrixTile{segment.plane0, segment.plane1Slot(), segment.meta,
                    {rows, p.inputSize, p.outputSize, 0, segment.formatId, 1}};
}

void Linear::specializeMatrix(metal::CommandGraph &graph, const GgufColumnParams &params) {
  specializeFormats(graph, std::array{params.format});
}

bool Linear::addProjectionFixed(metal::CommandGraph &graph, const metal::MetalBuffer &input, const Projection &p,
                                const metal::MetalBuffer &output, uint32_t rows, uint32_t planRows) const {
  const char *kernel = p.inputSize == 8192 && p.outputSize == 5120    ? "gguf_matrix_a_fixed_8192_5120"
                       : p.inputSize == 6144 && p.outputSize == 25600 ? "gguf_matrix_a_fixed_6144_25600"
                                                                      : nullptr;
  if (rows != 1 || !kernel) return false;
  const std::optional<MatrixTile> tile = matrixTile(p, input, output, rows, planRows);
  if (!tile) return false;
  graph.add(kernel, {input, tile->plane0, tile->plane1, tile->meta, output},
            {p.outputSize / GGUF_COLUMN_COLUMNS, 1, 1}, {GGUF_COLUMN_THREADS, 1, 1});
  specializeMatrix(graph, tile->params);
  return true;
}

// The checks are addGroupedOutput's, and the kernels' own: their format, their K partitions, and rows that one
// threadgroup's simdgroups fold.
bool Linear::addGroupedOutputFold(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                  std::span<const Projection> groups, const metal::MetalBuffer &output, uint32_t rows,
                                  const LinearScratch &scratch, uint32_t planRows, bool fixed) const {
  const uint32_t width = planRows ? planRows : rows;
  if (groups.size() != 8 || !rows || rows > width || width != 8)
    return false;
  constexpr uint32_t kInputs = 4096, kRank = 1024, kJoined = 8 * kRank, kPartitions = 4,
                     kTiles = kJoined / GGUF_COLUMN_COLUMNS;
  if (input.sizeBytes() < 16 * 8 * kInputs * 2 || output.sizeBytes() < 16 * kJoined * 2 ||
      scratch.partials.sizeBytes() < uint64_t{rows} * kJoined * kPartitions * 4 ||
      scratch.counters.sizeBytes() < kTiles * 4)
    return false;
  metal::BufferList bindings{input, output};
  for (const Projection &projection : groups) {
    if (projection.lora || projection.rotation || projection.inputSize != kInputs || projection.outputSize != kRank ||
        projection.planeInputs() || projection.destination != FloatOutput::BFloat16 ||
        projection.blocks().segments.size() != 1)
      return false;
    const QuantizedSegment &segment = projection.blocks().segments.front();
    if (segment.layout != QuantizedSegment::Layout::Planes || segment.formatId != GGUF_FMT_Q5K ||
        segment.outputSize != kRank || segment.columnOffset)
      return false;
    const LinearPlan selected = plan(projection, rows, LinearEpilogue::None, nullptr, width);
    if (selected.configuration().tile != LinearTile::GgufMatrix || selected.storageRows() != 16 ||
        selected.configuration().splits != kPartitions)
      return false;
    requireSegmentPlanes(segment, "grouped output A");
    bindings.insert(bindings.end(), {segment.plane0, segment.plane1Slot(), segment.meta});
  }
  bindings.insert(bindings.end(), {scratch.partials, scratch.counters});
  // As many whole tiles as every core gets the same number of; the others are split, a threadgroup a K partition.
  const uint32_t cores = calibration_.cores, whole = cores ? kTiles / cores * cores : 0;
  const metal::DispatchSize grid{whole + kPartitions * (kTiles - whole), 1, 1};
  if (fixed && rows == 1) {
    // The kernel of a step of other rows comes with the graphs of such steps.
    graph.add("gguf_matrix_output8_fold_fixed", std::move(bindings), grid, {GGUF_COLUMN_THREADS, 1, 1});
    graph.specialize({{0, uint32_t(grid.x)}});
    return true;
  }
  graph.add("gguf_matrix_output8_fold_many", std::move(bindings),
            GgufColumnParams{rows, kInputs, kJoined, 0, GGUF_FMT_Q5K, kPartitions}, grid, {GGUF_COLUMN_THREADS, 1, 1});
  return true;
}

// The plan is addProjection's, K partitions included, so a threadgroup sums the same chains in the same order and
// rounds the same sums.
bool Linear::addProjectionTurned(metal::CommandGraph &graph, const metal::MetalBuffer &input, const Projection &p,
                                 const metal::MetalBuffer &output, const QueryTurn &turn, uint32_t rows,
                                 const LinearScratch &scratch, uint32_t planRows, FixedShapes *fixed) const {
  const uint32_t planned = planRows ? planRows : rows, turned = 2 * turn.pairs;
  if (!rows || rows > planned || planned > GGUF_FRAGMENT_ROWS) return false;
  if (p.lora || p.rotation || p.planeInputs() || p.destination != FloatOutput::BFloat16 ||
      p.blocks().segments.size() != 1)
    return false;
  if (!turn.width || turn.width % GGUF_COLUMN_COLUMNS || p.outputSize % turn.width || !turned || turned > turn.width ||
      turned % GGUF_COLUMN_COLUMNS)
    return false;
  const QuantizedSegment &segment = p.blocks().segments.front();
  if (segment.layout != QuantizedSegment::Layout::Planes || segment.outputSize != p.outputSize || segment.columnOffset)
    return false;
  const LinearPlan selected = plan(p, rows, LinearEpilogue::None, nullptr, planRows);
  if (selected.configuration().tile != LinearTile::GgufMatrix || selected.storageRows() != GGUF_FRAGMENT_ROWS)
    return false;
  const uint32_t splits = selected.configuration().splits, tiles = p.outputSize / GGUF_COLUMN_COLUMNS;
  if (input.sizeBytes() < uint64_t{GGUF_FRAGMENT_ROWS} * p.inputSize * 2 ||
      output.sizeBytes() < uint64_t{rows} * p.outputSize * 2 ||
      turn.positions.sizeBytes() < uint64_t{rows} * sizeof(uint32_t) ||
      turn.frequencies.sizeBytes() < uint64_t{turn.pairs} * sizeof(float))
    return false;
  const bool split = splits > 1;
  if (split && (scratch.partials.sizeBytes() < uint64_t{splits} * rows * p.outputSize * sizeof(float) ||
                scratch.counters.sizeBytes() < uint64_t{tiles} * sizeof(uint32_t)))
    return false;
  requireSegmentPlanes(segment, "turned query projection");
  // The sizes of gguf_matrix_query_turned_fixed, which takes its zero from a record of nothing else.
  const bool sized = rows == 1 && !split && p.inputSize == 1280 && p.outputSize == 64 * 512 && turn.width == 512 &&
                     turn.pairs == 32;
  if (const metal::MetalBuffer *zeros = fixed && sized ? fixed->find({}) : nullptr) {
    graph.add("gguf_matrix_query_turned_fixed",
              {input, segment.plane0, segment.plane1Slot(), segment.meta, output, turn.positions, turn.frequencies,
               *zeros},
              {tiles, 1, 1}, {GGUF_COLUMN_THREADS, 1, 1});
    specializeFormats(graph, std::array{&segment});
    return true;
  }
  graph.add("gguf_matrix_query_turned_m16",
            {input, segment.plane0, segment.plane1Slot(), segment.meta, output, split ? scratch.partials : output,
             split ? scratch.counters : output, turn.positions, turn.frequencies},
            GgufQueryTurnedParams{
                {rows, p.inputSize, p.outputSize, 0, segment.formatId, splits}, turn.width, turn.pairs, 0},
            {tiles, splits, 1}, {GGUF_COLUMN_THREADS, 1, 1});
  specializeFormats(graph, std::array{&segment});
  return true;
}

void Linear::addGgufMatrix(metal::CommandGraph &graph, const LinearBuffers &b, const Projection &p,
                           const LinearPlan &plan, const Projection *gate) const {
  requireQuadLanes(calibration_);
  const LinearWorkload w = plan.workload();
  const uint32_t splits = plan.configuration().splits;
  const auto [partials, counters] = splitScratch(b, splits);
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  const auto &policy = calibration_.projection;
  // A full group and a one-fragment tail share their weights, and keep the bits of two groups.
  constexpr uint32_t wideRows = 3 * GGUF_FRAGMENT_ROWS;
  const bool wide = step_ == StepKind::Decode && splits == 1 && matrixStorageRows(w.rows) == wideRows &&
                    w.epilogue == LinearEpilogue::None && plan.destination() == FloatOutput::BFloat16 &&
                    w.matrix.inputSize >= policy.matrixSplits.deepInputs &&
                    segmentColumns(p) / GGUF_COLUMN_COLUMNS / calibration_.cores >= policy.q4kWideFromTiles &&
                    std::ranges::all_of(segments, [](const auto &s) { return s.formatId == GGUF_FMT_Q4K; });
  const MatrixRowGroups groups = wide ? MatrixRowGroups{1, wideRows} : matrixRowGroups(w.rows);
  const uint32_t walk = matrixWalkGroups(policy.matrixSplits, w.rows, w.matrix.inputSize, calibration_.cores);
  const std::string rows = (groups.groups > 1 ? "_w" : "_m") + std::to_string(groups.rows);
  const auto tensor = [&](const QuantizedSegment &s, char epilogue, const metal::MetalBuffer &output,
                          const metal::MetalBuffer &aux) {
    metal::BufferList bindings{b.input, s.plane0, s.plane1Slot(), s.meta, output};
    if (epilogue == 'r' || epilogue == 'g') bindings.push_back(aux);
    bindings.insert(bindings.end(), {partials, counters});
    graph.add(kernelInstance(std::string("gguf_matrix_") + epilogue, plan.destination()) + rows,
              std::move(bindings),
              GgufMatrixParams{
                  {w.rows, w.matrix.inputSize, w.matrix.outputSize, s.columnOffset, s.kernelFormat(), splits}, walk},
              {uint64_t{s.outputSize} / GGUF_COLUMN_COLUMNS * groups.groups, splits, 1}, {GGUF_COLUMN_THREADS, 1, 1});
    specializeFormats(graph, std::array{&s});
  };
  if (w.epilogue == LinearEpilogue::HyperMix) {
    if (segments.size() != 1) throw std::invalid_argument("hyper-connection mix takes a single quantized segment");
    const QuantizedSegment &s = segments.front();
    const uint32_t hidden = w.matrix.outputSize / HYPER_CONNECTION_MAXIMUM_STREAMS;
    graph.add("gguf_matrix_u" + rows, {b.input, s.plane0, s.plane1Slot(), s.meta, b.output, b.residual},
              GgufMatrixParams{
                  {w.rows, w.matrix.inputSize, w.matrix.outputSize, s.columnOffset, s.kernelFormat(), splits}, walk},
              {uint64_t{hidden} / GGUF_COLUMN_COLUMNS * groups.groups, 1, 1}, {GGUF_COLUMN_THREADS, 1, 1});
    specializeFormats(graph, std::array{&s});
    return;
  }
  if (segments.size() == 1) {
    addDecodeTensor(b, w.epilogue, segments.front(), gate, tensor);
    return;
  }
  if (w.epilogue == LinearEpilogue::None && plan.destination() == FloatOutput::BFloat16) {
    const SegmentOrder order = heaviestFirst(segments);
    metal::BufferList bindings{b.input};
    const GgufColumnFusedParams params = fusedSegments(
        GgufColumnFusedParams{w.rows, w.matrix.inputSize, w.matrix.outputSize, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, splits},
        plan, order, bindings);
    bindings.insert(bindings.end(), {b.output, partials, counters});
    graph.add("gguf_matrix_fused" + rows, std::move(bindings), GgufMatrixFusedParams{params, walk},
              {uint64_t{segmentColumns(p)} / GGUF_COLUMN_COLUMNS * groups.groups, splits, 1},
              {GGUF_COLUMN_THREADS, 1, 1});
    specializeFormats(graph, order);
    return;
  }
  for (const QuantizedSegment &s : segments)
    tensor(s, epilogueSuffix(w.epilogue), b.output, epilogueInput(b, w.epilogue));
}

void Linear::addRankedHead(metal::CommandGraph &graph, const LinearBuffers &b, const Projection &head, uint32_t rows,
                           const HeadRanks &ranks) const {
  requireQuadLanes(calibration_);
  if (!head.ranks(rows) || !rows || !ranks.most || ranks.most > GGUF_RANKED_TOKENS || !ranks.tokens ||
      ranks.tokens > head.outputSize)
    throw std::invalid_argument("invalid ranked head");
  const QuantizedSegment &s = head.blocks().segments.front();
  const uint32_t n = head.outputSize, k = head.inputSize;
  const uint32_t storage = matrixStorageRows(rows);
  requireSegmentPlanes(s, "ranked head");
  requireBytes(s.norms, uint64_t{n} * sizeof(float), "ranked head norms");
  requireBytes(b.input, uint64_t{storage} * k * 2, "ranked head input");
  requireBytes(b.output, uint64_t{rows} * n * sizeof(float), "ranked head output");
  requireBytes(ranks.rows, uint64_t{rows} * sizeof(GgufRankedRow), "ranked rows");
  graph.add("gguf_rank_rows", {b.input, ranks.rows}, k, {rows, 1, 1}, {GGUF_COLUMN_THREADS, 1, 1});
  graph.add("gguf_matrix_ranked_m" + std::to_string(storage),
            {b.input, s.plane0, s.plane1, s.meta, s.norms, ranks.rows, b.output},
            GgufRankedParams{{rows, k, n, 0, s.kernelFormat(), 1}, ranks.most, ranks.tokens},
            {n / GGUF_COLUMN_COLUMNS, 1, 1}, {GGUF_COLUMN_THREADS, 1, 1});
  specializeFormats(graph, std::array{&s});
}

// Float segments run over the step's rows, whatever the rows of the plan's tiles.
void Linear::addGgufFloatSegments(metal::CommandGraph &graph, const LinearBuffers &b,
                                    const Projection &p, const LinearPlan &plan) const {
  const LinearWorkload w = plan.workload();
  if (w.epilogue != LinearEpilogue::None) throw std::invalid_argument("float segments take no epilogue");
  for (const QuantizedSegment &s : p.blocks().segments)
    if (s.isFloat())
      addGgufFloat(graph, b.input, s, b.output, w.rows, w.matrix.outputSize, s.columnOffset, plan.destination(),
                   floatPlan(w.rows, s));
}

bool Linear::takesHyperLow(const LinearPlan &plan, const Projection &p) noexcept {
  const LinearTile tile = plan.configuration().tile;
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  return (tile == LinearTile::GgufColumn || tile == LinearTile::GgufMatrix) &&
         plan.destination() == FloatOutput::BFloat16 &&
         std::none_of(segments.begin(), segments.end(), [](const QuantizedSegment &s) { return s.isFloat(); });
}

std::optional<LinearPlan> Linear::hyperMixPlan(const Projection &up, uint32_t rows) const {
  const LinearMatrix matrix{up.outputSize, up.inputSize};
  LinearPlan plain = plan(up, rows);
  // Past the decode tiles' rows Apple9 saves more by the mix in the projection's own dispatch than by its row groups.
  if (rows > kMaximumDecodeTileRows && plain.configuration().tile == LinearTile::GgufStaged)
    plain = plan({matrix, rows, LinearEpilogue::None}, {.tile = LinearTile::GgufPrefill}, up.destination);
  if (!takesHyperMix(plain, up)) return std::nullopt;
  return plan({matrix, rows, LinearEpilogue::HyperMix}, plain.configuration(), up.destination);
}

bool Linear::takesHyperMix(const LinearPlan &plan, const Projection &p) noexcept {
  const LinearConfig &config = plan.configuration();
  const LinearTile tile = config.tile;
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  return (tile == LinearTile::GgufColumn || tile == LinearTile::GgufMatrix || tile == LinearTile::GgufPrefill) &&
         config.splits == 1 && plan.input() == LinearInput::Plain && plan.destination() == FloatOutput::BFloat16 &&
         segments.size() == 1 && !segments.front().isFloat() && !p.planeInputs() &&
         p.outputSize % (HYPER_CONNECTION_MAXIMUM_STREAMS * GGUF_TILE_COLUMNS) == 0;
}

FloatPlan Linear::floatPlan(uint32_t rows, const QuantizedSegment &segment) const noexcept {
  return selectFloatPlan(calibration_, rows, segment.outputSize, segment.formatId, segment.inputSize);
}

LinearInput int8PrefillInput(uint32_t kernelFormat) {
  if (quant_prefill_int8_plane_format(kernelFormat)) return LinearInput::Int8;
  return quant_prefill_int8_inputs(kernelFormat) == GGUF_PREFILL_INT8_GROUP ? LinearInput::Int8Tiles64
                                                                            : LinearInput::Int8Tiles;
}

void addGgufPrefillInt8Quantize(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                const metal::MetalBuffer &codes, const metal::MetalBuffer &scales, uint32_t inputSize,
                                uint32_t rows, uint32_t storageRows, LinearInput layout) {
  // By row tiles a threadgroup holds one tile's rows of a simdgroup's 32 groups.
  const bool tiles = layout != LinearInput::Int8 && layout != LinearInput::Int8ByRow;
  const uint32_t inputs = tiles ? 32 * GGUF_PREFILL_INT8_TILES_GROUP
                                : 2 * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS * GGUF_PREFILL_INT8_GROUP,
                 height = tiles ? GGUF_PREFILL_INT8_ROWS : GGUF_PREFILL_INT8_QUANTIZE_ROWS;
  graph.add(tiles                              ? "gguf_prefill_int8_quantize_tiles"
            : layout == LinearInput::Int8ByRow ? "gguf_prefill_int8_quantize_by_row"
                                               : "gguf_prefill_int8_quantize",
            {input, codes, scales}, GgufPrefillInt8QuantizeParams{inputSize, rows, storageRows, uint32_t(layout)},
            {(inputSize + inputs - 1) / inputs, (rows + height - 1) / height, 1},
            {GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS * 32, 1, 1});
}

void addGgufFloat(metal::CommandGraph &graph, metal::MetalBuffer input, const QuantizedSegment &weights,
                  metal::MetalBuffer output, uint32_t rows, uint32_t outStride, uint32_t outOffset,
                  FloatOutput type, FloatPlan plan) {
  const FloatProjection projection{&weights, std::move(output), outStride, outOffset, plan};
  addGgufFloat(graph, std::move(input), {&projection, 1}, rows, type);
}

bool addGgufFloatPair(metal::CommandGraph &graph, const std::array<metal::MetalBuffer, GGUF_INPUTS> &inputs,
                      const std::array<FloatProjection, GGUF_INPUTS> &projections, uint32_t rows) {
  GgufFloatPairParams params{};
  metal::BufferList bindings;
  uint32_t tiles = 0;
  for (uint32_t i = 0; i < GGUF_INPUTS; ++i) {
    const FloatProjection &p = projections[i];
    const QuantizedSegment &w = *p.weights;
    const uint32_t k = w.inputSize, n = w.outputSize;
    if (!w.isFloat() || w.formatId != GGUF_FMT_BF16 || p.plan.tile == FloatTile::NeuralAccelerator) return false;
    if (!rows || !k || k % 8 || !n || n % 8 || p.outOffset + uint64_t{n} > p.outStride)
      throw std::invalid_argument("invalid float projection");
    requireBytes(w.plane0, uint64_t{n} * QuantizedSegment::rowBytes(w.formatId, k), "float projection weight");
    requireBytes(p.output, rowBytes(rows, p.outStride, uint64_t{p.outOffset} + n, sizeof(float)),
                 "float projection output");
    requireBytes(inputs[i], uint64_t{rows} * k * 2, "float projection input");
    params.each[i] = {rows, k, {n, 0}, {p.outStride, p.outStride}, {p.outOffset, p.outOffset}, 0};
    bindings.insert(bindings.end(), {inputs[i], w.plane0, p.output});
    tiles += n / 8;
  }
  graph.add("gguf_float_pair_bf16_f32", std::move(bindings), params, {tiles, (rows + 31) / 32, 1},
            {GGUF_FLOAT_THREADS, 1, 1});
  return true;
}

// Slots past a dispatch's last projection take no columns and bind its buffers again.
void addGgufFloat(metal::CommandGraph &graph, metal::MetalBuffer input, std::span<const FloatProjection> projections,
                  uint32_t rows, FloatOutput type) {
  const uint32_t k = projections.empty() ? 0 : projections.front().weights->inputSize;
  if (!rows || !k || k % 8) throw std::invalid_argument("invalid float projection");
  for (const FloatProjection &p : projections) {
    const QuantizedSegment &w = *p.weights;
    const uint32_t n = w.outputSize;
    if (!w.isFloat() || w.inputSize != k || !n || n % 8 || p.outOffset + uint64_t{n} > p.outStride ||
        (p.plan.tile == FloatTile::NeuralAccelerator && !floatAcceleratorRuns(rows, k)))
      throw std::invalid_argument("invalid float projection");
    // Rows of a quantized format write fp32: they are the MoE router's scores.
    if (w.quantizedRows() && type != FloatOutput::Float32)
      throw std::invalid_argument("a float projection of quantized rows writes fp32");
    requireBytes(w.plane0, uint64_t{n} * QuantizedSegment::rowBytes(w.formatId, k), "float projection weight");
    requireBytes(p.output, rowBytes(rows, p.outStride, uint64_t{p.outOffset} + n, elementBytes(type)),
                 "float projection output");
  }
  requireBytes(input, uint64_t{rows} * k * 2, "float projection input");
  for (size_t first = 0; first < projections.size();) {
    const FloatProjection &lead = projections[first];
    size_t count = 1;
    while (first + count < projections.size() && count < GGUF_FLOAT_PROJECTIONS &&
           projections[first + count].weights->formatId == lead.weights->formatId &&
           projections[first + count].plan == lead.plan)
      ++count;
    const bool accelerator = lead.plan.tile == FloatTile::NeuralAccelerator;
    const uint32_t columns = accelerator ? GGUF_FLOAT_NA_COLUMNS : GGUF_FLOAT_COLUMNS,
                   tileRows = accelerator ? GGUF_FLOAT_NA_ROWS : GGUF_FLOAT_ROWS;
    GgufFloatParams params{rows, k, {}, {}, {}, lead.plan.rowsFirst};
    metal::BufferList bindings{input};
    uint32_t tiles = 0;
    for (uint32_t slot = 0; slot < GGUF_FLOAT_PROJECTIONS; ++slot) {
      const FloatProjection &p = projections[first + std::min<size_t>(slot, count - 1)];
      bindings.insert(bindings.end(), {p.weights->plane0, p.output});
      if (slot >= count) continue;
      params.output_size[slot] = p.weights->outputSize;
      params.out_stride[slot] = p.outStride;
      params.out_offset[slot] = p.outOffset;
      tiles += (p.weights->outputSize + columns - 1) / columns;
    }
    const uint32_t rowTiles = (rows + tileRows - 1) / tileRows;
    graph.add(std::string(accelerator ? "gguf_float_na_" : "gguf_float_") + lead.weights->name() + "_" +
                  (type == FloatOutput::Float32 ? "f32" : "bf16"),
              std::move(bindings), params,
              lead.plan.rowsFirst ? metal::DispatchSize{rowTiles, tiles, 1} : metal::DispatchSize{tiles, rowTiles, 1},
              {!accelerator                              ? GGUF_FLOAT_THREADS
               : lead.weights->formatId == GGUF_FMT_BF16 ? GGUF_FLOAT_NA_BF16_THREADS
                                                         : GGUF_FLOAT_NA_THREADS,
               1, 1});
    first += count;
  }
}

void requireSegmentPlanes(const QuantizedSegment &segment, std::string_view what, uint32_t planeInputs) {
  // Each plane must reach the last group the segment reads in its last row; a tile's rows hold planeInputs inputs.
  if (segment.layout != QuantizedSegment::Layout::Planes)
    throw std::invalid_argument(std::string(what) + " takes planes");
  if (segment.codes == QuantizedSegment::Codes::Uniform && segment.formatId != GGUF_FMT_Q4K)
    throw std::invalid_argument("only Q4_K planes can use uniform coefficients");
  const QuantFormat &format = segment.format();
  const uint32_t groups = segment.inputSize / 32, units = groups / format.meta_groups;
  const uint32_t rowGroups = (planeInputs ? planeInputs : segment.inputSize) / 32,
                 rowUnits = rowGroups / format.meta_groups;
  const auto planeBytes = [&](uint32_t blocks, uint32_t rowBlocks, uint32_t unitBytes) {
    return (quant_tile_index(segment.outputSize - 1, blocks - 1, rowBlocks) + 1) * unitBytes;
  };
  const std::string name(what);
  requireBytes(segment.plane0, planeBytes(groups, rowGroups, format.plane0_bytes), name + " plane0");
  if (format.plane1_bytes)
    requireBytes(segment.plane1, planeBytes(groups, rowGroups, format.plane1_bytes), name + " plane1");
  requireBytes(segment.meta, planeBytes(units, rowUnits, format.meta_bytes), name + " meta");
}

QuantizedSegment QuantizedSegment::planes(uint32_t formatId, uint32_t outputSize, uint32_t inputSize,
                                          metal::MetalBuffer plane0, metal::MetalBuffer plane1,
                                          metal::MetalBuffer meta) {
  if (formatId >= GGUF_FMT_COUNT) throw std::invalid_argument("unknown GGUF segment format");
  return {std::move(plane0), std::move(plane1), std::move(meta), outputSize, inputSize, 0, formatId, Layout::Planes};
}
QuantizedSegment QuantizedSegment::rows(uint32_t formatId, uint32_t outputSize, uint32_t inputSize,
                                        metal::MetalBuffer rows) {
  if (!rowBytes(formatId, inputSize))
    throw std::invalid_argument("rows take F32 or BF16 values or whole native blocks of a quantized GGUF format");
  return {std::move(rows), {}, {}, outputSize, inputSize, 0, formatId, Layout::Rows};
}
// 0 for F16, which the float projection does not run.
uint64_t QuantizedSegment::rowBytes(uint32_t formatId, uint32_t inputSize) noexcept {
  if (formatId == kFloat32) return uint64_t{inputSize} * sizeof(float);
  return formatId == GGUF_FMT_F16 ? 0 : quant_stored_row_bytes(formatId, inputSize);
}
std::string QuantizedSegment::name() const {
  switch (codes) {
  case Codes::Uniform: return "q4ku";
  case Codes::Split: return std::string(kQuantFormats[formatId].name) + "_split";
  case Codes::Leading: return std::string(kQuantFormats[formatId].name) + "_leading";
  case Codes::Whole: break;
  }
  return formatId == kFloat32 ? "f32" : kQuantFormats[formatId].name;
}

} // namespace splash::ops
