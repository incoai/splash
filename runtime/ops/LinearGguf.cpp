// GGUF projections: plan validation and dispatch (kernels/shared/gguf_linear.metal,
// kernels/prefill/gguf_prefill_int8.metal, kernels/decode/linear_gguf_sgmatrix.metal,
// kernels/decode/linear_gguf_column.metal); KernelSelection.cpp picks the plans.
#include "Linear.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/Trellis.h"
#include "metal/abi/HyperConnection.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelSelection.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

// The segments one fused decode dispatch runs.
constexpr size_t kFusedSegments = std::extent_v<decltype(GgufDecodeFusedParams::cols)>;
static_assert(QUANT_TILE_ROWS % GGUF_TILE_COLUMNS == 0, "an int8 prefill column tile lies inside one plane tile");

// A staged decode kernel of a format at `rows` rows: gguf_decode_<format>_m<rows>, or in int8 activations
// (LinearConfig::decodeInt8) gguf_decode_int8_<format>_m<rows>, whose pipeline's constant picks its epilogue
// (specializeEpilogue), and its one-pass gate/up _gate_up.
std::string decodeKernel(bool int8, const char *format, uint32_t rows, std::string_view suffix = {}) {
  std::string name = std::string(int8 ? "gguf_decode_int8_" : "gguf_decode_") + format + "_m" + std::to_string(rows);
  return suffix.empty() ? name : name + "_" + std::string(suffix);
}
std::string prefillKernel(const std::string &format, char epilogue) {
  return std::string("gguf_prefill_") + format + "_" + epilogue;
}

// The projection is the plan's matrix, and each of its segments (which tile
// its leading columns) fills whole column tiles of its kernels: 64 columns
// for a quantized segment, whose planes hold its tiles, 8 for a float one
// (addGgufFloat; F32 alpha/beta are 96 columns on the 27B); the columns past
// the last segment are padding no kernel writes. A fused projection keeps the
// layout's sizes: the 35B GGUF's packed GDN row is the layout's 12544
// columns, its qkv|z|alpha-beta segments 12352.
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

// Columns of the segments, which the fused kernels' grids cover.
uint32_t segmentColumns(const Projection &p) {
  uint32_t columns = 0;
  for (const QuantizedSegment &s : p.blocks().segments) columns += s.outputSize;
  return columns;
}

// The kernel name suffix of an epilogue and the buffer it reads besides the
// input (the output for a plain projection, which reads none): 'r' adds the
// residual, 'g' multiplies silu(gate) from the gate scratch, 'l' (the
// hyper-connection low step) reads none either.
char epilogueSuffix(LinearEpilogue epilogue) noexcept {
  return epilogue == LinearEpilogue::None       ? 'a'
         : epilogue == LinearEpilogue::Residual ? 'r'
         : epilogue == LinearEpilogue::HyperLow ? 'l'
         : epilogue == LinearEpilogue::HyperMix ? 'u'
                                                : 'g';
}
// Specializes the last dispatch's pipeline, a staged, int8 or register decode tile of one tensor, to what it stores of
// its sums (GGUF_CONSTANT_DECODE_EPILOGUE) for the epilogue of that suffix.
void specializeEpilogue(metal::CommandGraph &graph, char suffix, FloatOutput destination) {
  graph.specialize({{GGUF_CONSTANT_DECODE_EPILOGUE, destination == FloatOutput::Float32 ? GGUF_DECODE_FLOAT32
                                                    : suffix == 'r'                     ? GGUF_DECODE_RESIDUAL
                                                    : suffix == 'g'                     ? GGUF_DECODE_UP_WITH_GATE
                                                                                        : GGUF_DECODE_PLAIN}});
}
const metal::MetalBuffer &epilogueInput(const LinearBuffers &b, LinearEpilogue epilogue) noexcept {
  if (epilogue == LinearEpilogue::Residual || epilogue == LinearEpilogue::HyperMix) return b.residual;
  return epilogue == LinearEpilogue::None || epilogue == LinearEpilogue::HyperLow ? b.output : b.gateScratch;
}

// The segments one fused dispatch runs, in dispatch order or the projection's.
// Its bindings stay inline too: the widest, the register and oQh matrix tiles',
// bind three planes a segment slot and five other buffers.
using SegmentOrder = metal::InlineVector<const QuantizedSegment *, kFusedSegments>;
static_assert(3 * kFusedSegments + 5 <= metal::kInlineBufferBindings, "a fused dispatch's bindings stay inline");

// The segment slots of a fused dispatch's parameters (GgufDecodeFusedParams,
// GgufColumnFusedParams), which run every segment of a fused projection
// (qkv|z|ab, q|k|v) in one dispatch, over `order`, the segments in dispatch
// order, and their planes' bindings. Slots past the last segment take no
// columns and bind its planes again.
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
// A fused decode dispatch's parameters on the staged or register tile.
GgufDecodeFusedParams decodeFusedSegments(const LinearPlan &plan, std::span<const QuantizedSegment *const> order,
                                          metal::BufferList &bindings) {
  const LinearWorkload w = plan.workload();
  const LinearConfig config = plan.configuration();
  return fusedSegments(GgufDecodeFusedParams{w.matrix.inputSize, config.splits, w.matrix.outputSize,
                                             {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, config.spread},
                       plan, order, bindings);
}

// Specializes the last dispatch's pipeline to the formats of its segments, or
// an oQh pipeline to their codes (function constants GGUF_CONSTANT_FORMAT0-2,
// kernels/common/gguf_segments.h fused_formats, trellis_codes): each once,
// ascending, the last repeated to three, so the dispatches of one format set
// share a pipeline, which builds and holds registers for those alone.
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

// A fused projection's segments in tile order: those with the most bytes per
// tile first, so their threadgroups do not form the tail.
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

// A projection's segments as the prefill tiles take them: a dispatch per
// format, in the order the formats first appear, over the column tiles of
// that format's segments (GgufPrefillSegmentsParams), so the segments of a
// fused projection run as one grid rather than small grids of their own, with
// the segments' planes to bind.
struct PrefillSegments {
  uint32_t formatId;
  const char *format;
  GgufPrefillSegmentsParams params;
  metal::InlineVector<metal::MetalBuffer, 3 * kFusedSegments> planes;
  uint32_t columns;
  uint32_t kernelFormat = 0; // QuantizedSegment::kernelFormat: GGUF_FMT_Q4K_UNIFORM for compacted Q4_K
};
metal::InlineVector<PrefillSegments, kFusedSegments> prefillSegments(const Projection &p, const LinearWorkload &w) {
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  metal::InlineVector<uint32_t, kFusedSegments> formats;
  for (const QuantizedSegment &s : segments)
    if (std::find(formats.begin(), formats.end(), s.kernelFormat()) == formats.end()) formats.push_back(s.kernelFormat());
  metal::InlineVector<PrefillSegments, kFusedSegments> dispatches;
  for (const uint32_t format : formats) {
    SegmentOrder group;
    for (const QuantizedSegment &s : segments)
      if (s.kernelFormat() == format) group.push_back(&s);
    if (group.size() > kFusedSegments) throw std::invalid_argument("a block prefill takes at most three segments");
    dispatches.push_back({group.front()->formatId, group.front()->name(),
                          {w.matrix.inputSize, w.rows, w.matrix.outputSize, {0, 0, 0}, {0, 0, 0}}, {}, 0});
    PrefillSegments &d = dispatches.back();
    d.kernelFormat = format;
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

// The gate tensor of a gate/up pair that runs as two passes, its one segment
// (Linear::addPlan), whose gate pass runs its tile's kernel of the gate's
// format: F32 or BF16 rows have none (no source instantiates
// gguf_decode_f32_m8).
const QuantizedSegment &gateTensor(const Projection &gate) {
  const QuantizedSegment &tensor = gate.blocks().segments.front();
  if (tensor.isFloat()) throw std::invalid_argument("float segments take no epilogue");
  return tensor;
}

// A single tensor's decode dispatches through `tensor(segment, epilogue
// suffix, output, epilogue input)`: gate/up as a gate pass into the gate
// scratch and an up pass whose epilogue applies silu(gate) to the bf16 up
// value, any other epilogue in one dispatch.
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

// The gate and up tensors of a one-pass gate/up, each its projection's one
// segment (Linear::addPlan), of one format: its kernels decode both in the up's.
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
  if (c.spread && c.tile != LinearTile::GgufStaged)
    throw std::invalid_argument("only the staged block tile spreads its walks");
  if (c.fineRows && (c.tile != LinearTile::GgufStaged || c.decodeInt8 || c.oneGateUpPass))
    throw std::invalid_argument(
        "only a staged block plan in bf16 activations, a gate/up pair's in two passes, holds whole 8 rows");
  if (workload_.epilogue == LinearEpilogue::HyperLow && c.tile != LinearTile::GgufColumn &&
      c.tile != LinearTile::GgufMatrix)
    throw std::invalid_argument("only the column and matrix block tiles run the hyper-connection low step");
  if (workload_.epilogue == LinearEpilogue::HyperMix &&
      ((c.tile != LinearTile::GgufColumn && c.tile != LinearTile::GgufMatrix && c.tile != LinearTile::GgufPrefill) ||
       c.splits != 1 || workload_.matrix.outputSize % (HYPER_CONNECTION_MAXIMUM_STREAMS * GGUF_TILE_COLUMNS)))
    throw std::invalid_argument(
        "only unsplit column, matrix and prefill block tiles of whole stream tiles run the hyper-connection mix");
  if (c.oneGateUpPass && ((c.tile != LinearTile::GgufStaged && c.tile != LinearTile::GgufColumn) ||
                          workload_.rows > kMaximumPairRows || workload_.epilogue != LinearEpilogue::GateUp))
    throw std::invalid_argument("only a staged or column block gate/up of up to 32 rows runs gate and up in one pass");
  if (c.sixteenRows && (c.tile != LinearTile::GgufStaged || workload_.rows > 8))
    throw std::invalid_argument("only a staged block plan of at most 8 rows runs the 16-row tile");
  if (c.int8Sixteens && c.tile != LinearTile::GgufPrefillInt8)
    throw std::invalid_argument("only the int8 prefill tile takes 16-input code sums");
  if (c.int8Lossy && c.tile != LinearTile::GgufPrefillInt8)
    throw std::invalid_argument("only the int8 prefill tile takes the lossy decode scratch");
  if (c.decodeInt8 && (c.tile != LinearTile::GgufStaged || !decodeInt8TakesSplits(k, c.splits)))
    throw std::invalid_argument("only a staged block plan of whole PQ2_0 blocks per split runs int8 activations");
  if (trellis_) {
    // An oQh plan: the matrix tile (gguf_matrix_trellis_*) up to a decode tile's rows, whole 64-input units in each
    // of its partitions' simdgroups along K, or the prefill tile (gguf_prefill_trellis_*) unsplit; no epilogue but
    // the residual.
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
    // The column tile reads its rows alone, a gate/up pair's both tensors in
    // one pass, and splits K among its simdgroups and, split, its partitions,
    // each simdgroup of a partition at least one group.
    if (workload_.rows > GGUF_COLUMN_ROWS || !c.validSplits() ||
        (c.splits > 1 && k / 32 < c.splits * GGUF_COLUMN_SPLITS) ||
        workload_.epilogue == LinearEpilogue::UpWithGate ||
        c.oneGateUpPass != (workload_.epilogue == LinearEpilogue::GateUp))
      throw std::invalid_argument(
          "the column block tile takes up to GGUF_COLUMN_ROWS rows, a group per simdgroup, no up-with-gate");
    return;
  }
  if (c.tile == LinearTile::GgufMatrix) {
    // The matrix tile splits K among its simdgroups and, split, its
    // partitions, each simdgroup of a partition at least one group; a gate/up
    // runs as a gate pass and an up pass.
    if (!c.validSplits() || k / 32 < c.splits * GGUF_COLUMN_SPLITS || c.oneGateUpPass)
      throw std::invalid_argument(
          "the matrix block tile takes a group per simdgroup, a gate/up in two passes");
    return;
  }
  if (c.tile == LinearTile::GgufRegister) {
    // Split boundaries fall on coefficient units, of 64 inputs at the fewest
    // (quant_register_unit); addGgufRegister checks each segment's.
    if (workload_.rows > kMaximumRegisterRows || !c.validSplits() || k / 64 < c.splits)
      throw std::invalid_argument("the register block tile takes up to four table tiles' rows and a K unit per split");
    return;
  }
  if (c.tile == LinearTile::GgufPrefill || c.tile == LinearTile::GgufPrefillInt8) {
    if (c.splits != 1) throw std::invalid_argument("invalid block prefill configuration");
    // The int8 prefill tile has no gate pass (addGgufPrefillInt8): a SwiGLU's gate and up run plans of their own on
    // it, the up's on its gate's codes. Selection plans no pair there: a pair's rows are the decode tiles' (validate),
    // and the tile runs only past them (selectProjection, decodeTileRows).
    if (c.tile == LinearTile::GgufPrefillInt8 && workload_.epilogue == LinearEpilogue::GateUp)
      throw std::invalid_argument("the int8 prefill tile runs no gate/up pair: it has no gate pass");
    return;
  }
  if (!c.validSplits() || !stagedTakesSplits(k, c.splits))
    throw std::invalid_argument("staged block splits take whole pairs of 32-input steps");
  if (!c.decodeInt8 && workload_.rows > (c.fineRows ? kMaximumFineStagedRows : kMaximumStagedRows))
    throw std::invalid_argument(
        "the staged block tile runs plans of up to 128 rows, in whole 8 of up to 192, the int8 tiles of any");
}

uint32_t LinearPlan::storageRows() const noexcept {
  if (trellis_) return trellisStorageRows(workload_.rows, config_.tile == LinearTile::GgufPrefill);
  if (config_.tile == LinearTile::GgufColumn) return workload_.rows;
  if (config_.tile == LinearTile::GgufMatrix) return matrixStorageRows(workload_.rows);
  if (config_.tile == LinearTile::GgufRegister) return tableTiles(workload_.rows) * GGUF_TABLE16_ROWS;
  if (config_.tile == LinearTile::GgufPrefill || config_.tile == LinearTile::GgufPrefillInt8)
    return prefillStorageRows(workload_.rows);
  return stagedStorageRows(workload_.rows, config_.sixteenRows, config_.decodeInt8, config_.fineRows);
}

uint32_t LinearPlan::rowGroups() const noexcept {
  if (config_.tile != LinearTile::GgufStaged) return 1;
  return config_.decodeInt8 ? int8RowGroups(storageRows()).groups
                            : stagedRowGroups(workload_.rows, config_.fineRows).groups;
}

LinearScratchSize LinearPlan::scratchSize() const noexcept {
  const auto [n, k] = workload_.matrix;
  // An oQh plan: the rotated rows with their block sums (trellisRotatedBytes)
  // and, split on the matrix tile, partials and a counter per output block.
  if (trellis_) {
    const bool split = config_.splits > 1;
    return {.partials = split ? uint64_t{config_.splits} * workload_.rows * n * sizeof(float) : 0,
            .counters = split ? uint64_t{n / TRELLIS_OUTPUT_BLOCK} * sizeof(uint32_t) : 0,
            .rotated = trellisRotatedBytes(storageRows(), k, block_, elementBytes(destination_))};
  }
  // Column tile: split, [split][row][column] fp32 partials of its rows, a
  // one-pass gate/up's of both tensors, and one counter per column tile.
  // Matrix tile: split, [split][row][column] fp32 partials of its rows and
  // one counter per 32 columns of each row group.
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
  // Register tile: the Table16 table and sums, and split, [lane][split][row]
  // [column] partials and one counter per 64-column tile, which covers every
  // lane.
  if (config_.tile == LinearTile::GgufRegister) {
    const uint64_t rows = storageRows();
    return {tableBytes(k, rows), tableSumsBytes(LinearInput::Table16, k, rows),
            config_.splits > 1 ? config_.splits * rows * n * sizeof(float) : 0,
            config_.splits > 1 ? uint64_t{n / GGUF_TILE_COLUMNS} * sizeof(uint32_t) : 0};
  }
  // Int8 prefill: the codes and scales of the stored rows, and their 16-input code sums where it takes them.
  if (config_.tile == LinearTile::GgufPrefillInt8)
    return {gguf_prefill_int8_table_bytes(k, storageRows()),
            (config_.int8Sixteens ? 2 : 1) * gguf_prefill_int8_scale_bytes(k, storageRows()),
            config_.int8Lossy ? glimmerLossyBytes(n, k) : 0, 0};
  // Staged split-K: [split][row][column] fp32 partials over the tile's rows,
  // a one-pass gate/up's of both tensors, and one counter per column tile of
  // each row group (a tile covers every row of its group): 64 columns, 32 in
  // one pass. Two row groups keep the first's partials, then the second's. The
  // prefill tile never splits.
  const uint64_t columns = config_.oneGateUpPass ? 2 * uint64_t{n} : n;
  const uint32_t tile = config_.oneGateUpPass ? GGUF_STAGED_COLUMNS : GGUF_TILE_COLUMNS;
  return config_.splits > 1
      ? LinearScratchSize{0, 0, uint64_t{config_.splits} * storageRows() * columns * sizeof(float),
                          uint64_t{rowGroups()} * (n / tile) * sizeof(uint32_t)}
      : LinearScratchSize{};
}

LinearScratchSize Linear::ggufDecodeScratchSize(LinearWorkload w, const UnitFormats &unit,
                                                uint32_t planOutputs) const {
  // Every format the register tile takes K inputs in has one register plan,
  // whose partitions keep whole coefficient units of each (kRegisterTiers);
  // a projection of segments the tile does not take has none. One lane on the
  // 16-row tile runs unsplit, without partials. An int8 form counts its row
  // groups' counters (int8RowGroups). A projection side by side takes the
  // configurations of one of its tensors over all its columns.
  LinearWorkload selected = w;
  if (planOutputs) selected.matrix.outputSize = planOutputs;
  LinearScratchSize size;
  for (const LinearConfig &config : decodeConfigurations(calibration_, int8Activations_, step_, selected, unit))
    size.include(LinearPlan(w, config).scratchSize());
  return size;
}

void Linear::addGguf(metal::CommandGraph &graph, const LinearBuffers &b,
                       const Projection &p, const LinearPlan &plan,
                       const Projection *gate) const {
  const LinearWorkload w = plan.workload();
  const uint32_t k = w.matrix.inputSize;
  const bool trellis = p.isTrellis();
  if (trellis && !plan.trellis_) throw std::invalid_argument("an oQh projection runs an oQh plan");
  requireSegments(p, w.matrix, trellis);
  if (gate) requireSegments(*gate, w.matrix);
  if (plan.configuration().decodeInt8 &&
      !unitFormats(std::array<const Projection *, 2>{&p, gate}).decodeInt8Takes)
    throw std::invalid_argument("only a rotated PQ2_0 projection takes int8 activations");
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  if (std::any_of(segments.begin(), segments.end(), [](const QuantizedSegment &s) { return s.isFloat(); })) {
    // The quantized segments, which precede the float ones, run the plan's tiles.
    addGgufFloatSegments(graph, b, p, plan);
    BlockWeights weights{segments};
    std::erase_if(weights.segments, [](const QuantizedSegment &s) { return s.isFloat(); });
    if (!weights.segments.empty()) {
      Projection quantized(p.outputSize, p.inputSize, std::move(weights));
      quantized.rotation = p.rotation;
      quantized.takeInt8Walks(p);
      addGguf(graph, b, quantized, plan, gate);
    }
    return;
  }
  if (trellis) {
    // An oQh projection on the matrix or prefill tile: H (D x) of each rotation block into
    // the scratch, rounded once to bf16 with each block's sum (the centre
    // correction of the codes up to T3), which the tiles read as their input.
    const uint32_t block = p.rotation.block, storage = plan.storageRows();
    if (!p.rotation.bits || !trellis_rotation_block(block) || k % block)
      throw std::invalid_argument("an oQh projection takes its segments' rotation of 64 to 4096 inputs");
    requireBytes(p.rotation.signs, k / 8, "trellis input signs");
    // An fp32 destination's (the indexer's) rows also store their low parts (trellisLowOffset), which its tile adds.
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
    return;
  }
  if (p.rotation) {
    // Weights stored for rotated inputs (InputRotation): the quantized
    // segments, and a gate/up pair's gate too, read H (D x) from the scratch,
    // rotated once. Rows past the workload's are padding the tiles discard.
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
      // In int8 activations the rotation writes int8 rows and their scales for the plan's storage rows
      // (gguf_rotate_int8), which the staged plan's int8 tiles read, in their row groups: one group's rows of the
      // workload, or every group's rows, as the tiles compute them.
      const uint32_t rows = plan.storageRows();
      const Int8RowGroups groups = int8RowGroups(rows);
      requireBytes(b.scratch.rotated, gguf_rotation_int8_bytes(k, rows), "projection int8 rows");
      graph.add("gguf_rotate_int8", {b.input, p.rotation.signs, b.scratch.rotated}, GgufRotationInt8Params{k, groups.rows},
                {k / GGUF_ROTATION_BLOCK, std::min(w.rows, groups.rows), groups.groups}, {GGUF_ROTATION_THREADS, 1, 1});
      graph.specialize({{GGUF_CONSTANT_INT8_ROW_GROUPS, groups.groups}});
      addGgufStaged(graph, rotated, plain, plan, gate);
      return;
    }
    graph.add("gguf_rotate", {b.input, p.rotation.signs, b.scratch.rotated}, GgufRotationParams{k},
              {k / GGUF_ROTATION_BLOCK, w.rows, 1}, {GGUF_ROTATION_THREADS, 1, 1});
    addGguf(graph, rotated, plain, plan, gate);
    return;
  }
  // A mixed four-part Glimmer QKV (affine: Projection::enableGlimmerFormats) fits in one pass over prefillSegments:
  // each distinct format binds at most three segments.
  if (segments.size() == 4 && p.glimmerFormats() && plan.configuration().tile == LinearTile::GgufPrefillInt8 &&
      std::ranges::any_of(segments, [&](const auto &s) { return s.kernelFormat() != segments.front().kernelFormat(); })) {
    addGgufPrefillInt8(graph, b, p, plan);
    return;
  }
  if (segments.size() > kFusedSegments) {
    // A fused dispatch runs up to three segments (GgufDecodeFusedParams): a projection of more (Muse Glimmer's
    // attention input of queries, gates, keys and values of four types) runs its segments three at a time, each view
    // (Projection::segmentView) its tile's dispatches over its own columns at the plan, the rest reading the input
    // the first one prepares, the register tile's table or the int8 prefill tile's codes. A gate/up pair takes single
    // tensors (Linear::addPlan), so the parts take no gate.
    const LinearTile tile = plan.configuration().tile;
    LinearBuffers part = b;
    for (size_t first = 0; first < segments.size(); first += kFusedSegments) {
      addGguf(graph, part, p.segmentView(first, kFusedSegments), plan, nullptr);
      if (tile == LinearTile::GgufRegister) part.prepared = {b.input, LinearInput::Table16};
      if (tile == LinearTile::GgufPrefillInt8)
        part.prepared = {b.input, LinearInput::Int8, p.segmentView(first, kFusedSegments).int8Order()};
    }
    return;
  }
  switch (plan.configuration().tile) {
  case LinearTile::GgufRegister: addGgufRegister(graph, b, p, plan, gate); break;
  case LinearTile::GgufStaged: addGgufStaged(graph, b, p, plan, gate); break;
  case LinearTile::GgufPrefill: addGgufPrefill(graph, b, p, plan, gate); break;
  case LinearTile::GgufPrefillInt8: addGgufPrefillInt8(graph, b, p, plan); break;
  case LinearTile::GgufColumn: addGgufColumn(graph, b, p, plan, gate); break;
  case LinearTile::GgufMatrix: addGgufMatrix(graph, b, p, plan, gate); break;
  }
}

// The staged tiles, for plans of up to kMaximumStagedRows rows, in whole 8 of
// up to kMaximumFineStagedRows: every row of the plan's storage in each
// threadgroup's tile, grid (64-column tiles, K splits), or past one tile's
// rows its row groups, grid (64-column tiles, K splits, row groups). A gate/up
// runs as two passes, or, a rotated PQ2_0 one where selectProjection sets
// LinearConfig::oneGateUpPass, as one pass over 32-column threadgroups of one
// simdgroup each. In int8 activations
// (LinearConfig::decodeInt8) the same dispatches run the int8 tiles of the
// segments' one format over the int8 rows of b.input, each K split holding
// whole blocks of it, at any rows in their row groups (int8RowGroups).
void Linear::addGgufStaged(metal::CommandGraph &graph, const LinearBuffers &b,
                             const Projection &p, const LinearPlan &plan,
                             const Projection *gate) const {
  const LinearWorkload w = plan.workload();
  const LinearConfig config = plan.configuration();
  const auto [n, k] = w.matrix;
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  const uint32_t rows = plan.storageRows(), splits = config.splits;
  const auto [partials, counters] = splitScratch(b, splits);
  // The grid over `columns` columns, its row groups in z, and the height its
  // kernels are named by, a row group's.
  const uint32_t groups = plan.rowGroups(), height = rows / groups;
  const auto tileGrid = [&](uint32_t columns) {
    return metal::DispatchSize{columns / GGUF_TILE_COLUMNS, splits, groups};
  };
  if (config.decodeInt8)
    for (const Projection *q : {&p, gate})
      if (q)
        for (const QuantizedSegment &s : q->blocks().segments)
          if (s.formatId != segments.front().formatId || (k / 32) % (splits * s.format().meta_groups))
            throw std::invalid_argument("the int8 tiles take segments of one format, whole blocks of it per split");
  const auto tensor = [&](const QuantizedSegment &s, char epilogue, const metal::MetalBuffer &output,
                          const metal::MetalBuffer &aux) {
    graph.add(decodeKernel(config.decodeInt8, s.name(), height),
              {b.input, s.plane0, s.plane1Slot(), s.meta, output, partials, counters, aux},
              GgufDecodeParams{k, splits, n, s.columnOffset, config.spread},
              tileGrid(s.outputSize), {GGUF_STAGED_THREADS, 1, 1});
    specializeEpilogue(graph, epilogue, plan.destination());
  };
  // A fused projection's segments in one dispatch (gguf_decode_fused_m*),
  // in tile order (heaviestFirst).
  const auto fused = [&] {
    const SegmentOrder order = heaviestFirst(segments);
    metal::BufferList bindings{b.input};
    const GgufDecodeFusedParams params = decodeFusedSegments(plan, order, bindings);
    bindings.insert(bindings.end(), {b.output, partials, counters});
    if (config.decodeInt8) {
      // The int8 tiles take segments of one format, each format a kernel of its own, specialized to the dispatch's
      // row groups.
      graph.add(std::string("gguf_decode_int8_") + segments.front().name() + "_fused_m" + std::to_string(height),
                std::move(bindings), params, tileGrid(segmentColumns(p)), {GGUF_STAGED_THREADS, 1, 1});
      graph.specialize({{GGUF_CONSTANT_INT8_ROW_GROUPS, groups}});
      return;
    }
    graph.add("gguf_decode_fused_m" + std::to_string(height), std::move(bindings), params, tileGrid(segmentColumns(p)),
              {GGUF_STAGED_THREADS, 1, 1});
    specializeFormats(graph, order);
  };
  if (config.oneGateUpPass) {
    const auto [g, u] = onePassTensors(p, *gate);
    if (!quant_decode_int8_format(u.formatId))
      throw std::invalid_argument("the staged block tile runs gate and up in one pass in PQ2_0 alone");
    graph.add(decodeKernel(config.decodeInt8, u.name(), rows, "gate_up"),
              {b.input, g.plane0, g.plane1Slot(), g.meta, u.plane0, u.plane1Slot(), u.meta, b.output, partials,
               counters},
              GgufDecodeParams{k, splits, n, u.columnOffset, config.spread},
              {u.outputSize / GGUF_STAGED_COLUMNS, splits, 1}, {GGUF_GATE_UP_THREADS, 1, 1});
    return;
  }
  // A fused projection's segments run in one dispatch where they take no
  // epilogue: a dispatch costs about 0.045 ms however narrow, and at 8 to 32
  // rows the 27B's and 35B's fused inputs take 16-56% less time in one
  // dispatch than in one per segment (32-core M5 Max). Each segment with an
  // epilogue runs its own, and so does each of fp32 rows (the draft's
  // vocabulary head over a subset of its rows, DFlashDraft): the fused
  // kernels write bf16. The bf16 fused kernel runs one row group: past one
  // tile's rows the segments run their own dispatches on the row groups (an
  // input offset per group in the fused kernel computed wrong rows for one
  // format set on an M4 under shader validation).
  if (segments.size() > 1 && w.epilogue == LinearEpilogue::None && plan.destination() == FloatOutput::BFloat16 &&
      (groups == 1 || config.decodeInt8)) {
    fused();
    return;
  }
  for (const QuantizedSegment &s : segments) addDecodeTensor(b, w.epilogue, s, gate, tensor);
}

// The prefill tile, which runs plans of more rows than the decode tiles hold
// (KernelSelection.cpp) in row groups beside its column tiles
// (prefillWholeGroups): a dispatch per format over its segments' columns
// (prefillSegments) at every epilogue, or one for several formats whose plain
// rows are bf16 (gguf_prefill_fused, ProjectionCalibration::prefillFused), a
// gate/up pair as a gate pass into the gate scratch and an up pass, weights
// that outrun the device's memory on the shared stage (prefillSharesStage), a
// hyper-connection mix's up projection with the mix (HyperMix) over tiles of
// every stream's columns.
void Linear::addGgufPrefill(metal::CommandGraph &graph, const LinearBuffers &b,
                            const Projection &p, const LinearPlan &plan, const Projection *gate) const {
  const LinearWorkload w = plan.workload();
  if (w.epilogue == LinearEpilogue::GateUp) {
    (void)gateTensor(*gate);
    const auto pass = [&](LinearEpilogue epilogue) {
      return Linear::plan({w.matrix, w.rows, epilogue}, plan.configuration(), plan.destination());
    };
    addGgufPrefill(graph, {.input = b.input, .output = b.gateScratch}, *gate, pass(LinearEpilogue::None), nullptr);
    addGgufPrefill(graph, b, p, pass(LinearEpilogue::UpWithGate), nullptr);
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
    graph.add("gguf_prefill_u", {b.input, s.plane0, s.plane1Slot(), s.meta, b.output, b.residual},
              GgufPrefillMixParams{{w.rows, k, n, s.columnOffset, s.kernelFormat(), 1}, wholeGroups,
                                   walk(s.formatId, wholeGroups)},
              grid(n, wholeGroups),
              {GGUF_STAGED_THREADS, 1, 1});
    specializeFormats(graph, std::array{&s});
    return;
  }
  const auto dispatches = prefillSegments(p, w);
  const auto shares = [&](const PrefillSegments &d) {
    return prefillSharesStage(calibration_, d.formatId, w.rows, d.columns, k);
  };
  // Several formats whose plain rows are bf16 run as one dispatch unless one of them shares its stage. At fewer rows it
  // does not, so a graph that never runs names the one dispatch there too.
  const bool several = calibration_.projection.prefillFused && dispatches.size() > 1 &&
                       w.epilogue == LinearEpilogue::None && plan.destination() == FloatOutput::BFloat16;
  const bool fused = several && std::none_of(dispatches.begin(), dispatches.end(), shares);
  if (fused || (several && graph.preparesAlternates())) {
    // In tile order (heaviestFirst), whose first segment's weights ask the most of the memory.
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
    const GgufPrefillParams params{d.params, wholeGroups, walk(d.formatId, wholeGroups),
                                   p.planeInputs() ? p.planeInputs() : k};
    const char epilogue = epilogueSuffix(w.epilogue);
    const std::string own = kernelInstance(prefillKernel(d.format, epilogue), plan.destination());
    if (!shares(d)) {
      graph.add(own, std::move(bindings), params, grid(d.columns, wholeGroups), {GGUF_STAGED_THREADS, 1, 1});
      continue;
    }
    graph.add(kernelInstance(prefillKernel(std::string("shared_") + d.format, epilogue), plan.destination()),
              std::move(bindings), params,
              {(w.rows + GGUF_PREFILL_SHARED_ROWS - 1) / GGUF_PREFILL_SHARED_ROWS, d.columns / GGUF_TILE_COLUMNS, 1},
              {GGUF_PREFILL_SHARED_THREADS, 1, 1});
    // Fewer rows run on stages of their own, a kernel that a graph that never runs names too.
    graph.alternate(own);
  }
}

// The int8 prefill tile: the chunk's rows quantized into the scratch's codes
// and scales, unless it holds them from the plan before over the same rows
// (b.prepared: a SwiGLU's gate for its up), then a GEMM dispatch per format
// over its segments' columns (prefillSegments) and the chunk's row tiles,
// stacked in its threadgroups (int8PrefillStack), on a grid
// GGUF_PREFILL_INT8_GRID threadgroups wide
// (kernels/prefill/gguf_prefill_int8.metal). It runs a plain, residual or
// up-with-gate epilogue (its _a, _r and _g kernels); LinearPlan refuses it a
// gate/up pair, which it has no gate pass for, and the hyper-connection low
// step and mix. A view of leading inputs reads its planes' rows at their own
// stride.
void Linear::addGgufPrefillInt8(metal::CommandGraph &graph, const LinearBuffers &b, const Projection &p,
                                const LinearPlan &plan) const {
  const LinearWorkload w = plan.workload();
  const uint32_t k = w.matrix.inputSize, storage = plan.storageRows(),
                 rowTiles = (w.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  for (const QuantizedSegment &s : p.blocks().segments)
    if (!quant_prefill_int8_format(s.formatId) && !p.q4kPrefill() && !p.glimmerKQuant(s.kernelFormat()) &&
        !p.glimmerLossy(s.kernelFormat()))
      throw std::invalid_argument(std::string("the int8 prefill tile does not take ") + s.name() + " weights");
  // The codes in the scratch: the plan's before over the same rows (b.prepared), else none. A dispatch whose walk
  // reads them in another order quantizes the rows again (a mixed Glimmer QKV of Q4_K and IQ3_XXS).
  std::optional<Int8Order> held;
  if (b.prepared.layout == LinearInput::Int8 && b.prepared.source.sameView(b.input)) held = b.prepared.int8;
  const std::string epilogue(1, epilogueSuffix(w.epilogue));
  for (const PrefillSegments &d : prefillSegments(p, w)) {
    const Int8Order order = p.int8Order(d.kernelFormat);
    if (order == Int8Order::Sixteens && !plan.configuration().int8Sixteens)
      throw std::invalid_argument("Glimmer's Q2_K takes a plan with 16-input code sums (LinearConfig::int8Sixteens)");
    if (held != order)
      addGgufPrefillInt8Quantize(graph, b.input, b.scratch.input, b.scratch.sums, k, w.rows, storage, order);
    held = order;
    // Glimmer's lossy formats decode into the scratch's partials first, which their tile reads in their planes' place
    // (kernels/common/glimmer_lossy.h): a thread a column's 64-input group.
    const bool lossy = p.glimmerLossy(d.kernelFormat);
    if (lossy) {
      if (!plan.configuration().int8Lossy)
        throw std::invalid_argument("Glimmer's lossy formats take a plan with the decode scratch (int8Lossy)");
      requireBytes(b.scratch.partials, glimmerLossyBytes(d.columns, k), "lossy int8 decode scratch");
      metal::BufferList decode{b.scratch.partials};
      decode.insert(decode.end(), d.planes.begin(), d.planes.end());
      graph.add(std::string("gguf_prefill_int8_lossy_decode_") + d.format, std::move(decode),
                GgufPrefillInt8Params{d.params, storage, p.planeInputs() ? p.planeInputs() : k, 1, 1},
                {d.columns / 64, k / GGUF_PREFILL_INT8_GROUP, 1}, {64, 1, 1});
    }
    metal::BufferList bindings{b.scratch.input};
    if (lossy)
      for (size_t i = 0; i < d.planes.size(); ++i) bindings.push_back(b.scratch.partials);
    else
      bindings.insert(bindings.end(), d.planes.begin(), d.planes.end());
    bindings.insert(bindings.end(), {b.output, epilogueInput(b, w.epilogue), b.scratch.sums});
    // Glimmer's K-quant walk runs one row tile a threadgroup, its stage sized for that alone. The lossy tile reads
    // its codes as packed Q8_0's and stacks its row tiles as an 8-bit byte format's (af8g64) does.
    const bool kquant = p.glimmerKQuant(d.kernelFormat);
    // A simdgroup a tile: `stack` row tiles down one column, or one row tile of a column tile's.
    const uint32_t stack = kquant  ? 1
                           : lossy ? int8PrefillStack(calibration_, w.rows, d.columns, k, GGUF_FMT_AF8G64)
                                   : int8PrefillStack(calibration_, w.rows, d.columns, k, d.formatId),
                   simdgroups = stack == 1 ? GGUF_PREFILL_INT8_SIMDGROUPS : stack,
                   groups = d.columns / GGUF_TILE_COLUMNS * GGUF_PREFILL_INT8_SIMDGROUPS * rowTiles / simdgroups;
    // Muse Glimmer 1.5's Q8_0, af4g64 and K-quant walks (gguf_prefill_int8.metal); Q4_K simdgroups each stage their
    // coefficients in a slice of their own.
    const bool packed = d.formatId == GGUF_FMT_Q80 && p.packedInt8(),
               vector = d.formatId == GGUF_FMT_AF4G64 && (p.glimmerFormats() & GlimmerAffine);
    if ((d.formatId == GGUF_FMT_Q4K || packed || lossy) && simdgroups > GGUF_PREFILL_INT8_MOST_SIMDGROUPS)
      throw std::logic_error("an int8 prefill threadgroup holds at most GGUF_PREFILL_INT8_MOST_SIMDGROUPS simdgroups");
    const char *variant = kquant || lossy ? "_glimmer" : packed ? "_packed" : vector ? "_vector" : "";
    graph.add(kernelInstance(std::string("gguf_prefill_int8_") + (lossy ? "lossy" : d.format) + variant + "_" +
                                 epilogue,
                             plan.destination()),
              std::move(bindings),
              GgufPrefillInt8Params{d.params, storage, p.planeInputs() ? p.planeInputs() : k,
                                    std::max(int8PrefillWalk(calibration_, w.rows, k), stack), stack},
              {GGUF_PREFILL_INT8_GRID, (groups + GGUF_PREFILL_INT8_GRID - 1) / GGUF_PREFILL_INT8_GRID, 1},
              {simdgroups * 32, 1, 1});
  }
}

// Every table tile of the plan's rows in each threadgroup: single tensors and
// gate/up through addDecodeTensor, fused projections through fusedSegments,
// but into fp32 a dispatch per segment.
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
        // Each K partition takes whole coefficient units of the segment's format.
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
  // The fused kernel writes bf16, as the staged tile's: fp32 rows of several
  // tensors run each tensor's own fp32 dispatch.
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
              GgufDecodeParams{k, config.splits, n, s.columnOffset, 0},
              {s.outputSize / GGUF_TILE_COLUMNS, config.splits, 1}, {GGUF_REGISTER_THREADS, 1, 1});
    specializeEpilogue(graph, epilogue, plan.destination());
  };
  if (segments.size() == 1) {
    addDecodeTensor(b, w.epilogue, segments.front(), gate, tensor);
    return;
  }
  for (const QuantizedSegment &s : segments) tensor(s, epilogueSuffix(w.epilogue), b.output, b.output);
}

// One dispatch per tensor, a gate/up pair's both in one (onePassTensors), each
// threadgroup GGUF_COLUMN_COLUMNS of the tensor's columns over the plan's
// rows; a fused projection's segments in one dispatch (gguf_column_fused), in
// tile order (heaviestFirst), where they take no epilogue and write bf16, as
// the staged tile runs them: a narrow segment alone runs a grid too small to
// fill the GPU (Inkling-2-Mini's [384 x 2304] relative scores, 12
// threadgroups, at half its queries' rate on a 16-core M5 Pro).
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
    graph.add("gguf_column_u", {b.input, s.plane0, s.plane1Slot(), s.meta, b.output, b.residual, partials, counters},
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
    add(w.epilogue == LinearEpilogue::HyperLow ? "gguf_column_l" : kernelInstance("gguf_column_a", plan.destination()),
        {b.input, s.plane0, s.plane1Slot(), s.meta, b.output}, s);
  }
}

// An oQh projection over the rotated rows: one dispatch of its segments, as a fused GGUF projection's (fusedSegments),
// the most words per tile first so they do not form the tail, each threadgroup one output block of TRELLIS_OUTPUT_BLOCK
// columns, the codes function constants (specializeFormats). On the matrix tile (gguf_matrix_trellis_*,
// linear_gguf_matrix.metal, named by trellisKernelRows) a threadgroup takes the plan's rows of one K partition, which,
// split, meet in the partials and a counter per output block; on the prefill tile (gguf_prefill_trellis_*,
// gguf_prefill_trellis.metal) a tile of TRELLIS_PREFILL_ROWS rows.
static_assert(TRELLIS_PREFILL_SIMDGROUPS * 32 == TRELLIS_OUTPUT_BLOCK, "the oQh prefill tile's simdgroups hold two strips");
void Linear::addTrellis(metal::CommandGraph &graph, const LinearBuffers &b, const Projection &p,
                        const LinearPlan &plan) const {
  const LinearWorkload w = plan.workload();
  const auto [n, k] = w.matrix;
  const bool prefill = plan.configuration().tile == LinearTile::GgufPrefill;
  const uint32_t splits = plan.configuration().splits, storage = plan.storageRows();
  const bool staged = trellisStaged(calibration_);
  const auto [partials, counters] = splitScratch(b, splits);
  if (splits > 1) {
    requireBytes(partials, uint64_t{splits} * w.rows * n * sizeof(float), "trellis partials");
    requireBytes(counters, uint64_t{n / TRELLIS_OUTPUT_BLOCK} * sizeof(uint32_t), "trellis counters");
  }
  const bool residual = w.epilogue == LinearEpilogue::Residual;
  const std::string epilogue = residual ? "r" : plan.destination() == FloatOutput::Float32 ? "a_f32" : "a";
  const std::string kernel = prefill ? "gguf_prefill_trellis_" + epilogue
                                     : std::string("gguf_matrix_trellis_") + (staged ? "s" : "") + epilogue + "_m" +
                                           std::to_string(trellisKernelRows(w.rows, staged));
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

// One dispatch per tensor, each threadgroup GGUF_COLUMN_COLUMNS of the
// tensor's columns over one of the plan's row groups, a column tile's groups
// side by side in grid.x (matrixRowGroups), a gate/up as a gate pass and an
// up pass (addDecodeTensor); a fused projection's segments in one dispatch
// (gguf_matrix_fused_*), in tile order (heaviestFirst), as the column tile
// runs them. A hyper-connection mix's up projection (gguf_matrix_u_*) runs the
// same row groups over its output's hidden columns.
void Linear::addGgufMatrix(metal::CommandGraph &graph, const LinearBuffers &b, const Projection &p,
                           const LinearPlan &plan, const Projection *gate) const {
  // The matrix tile is written for the quads layout (MatmulLanes). Its kernels write values outside their bounds on
  // Apple9 (gguf-projection on a 10-core M4), so a family of other lanes runs no plan of it, whether its selection
  // made the plan (it never does) or a caller handed it one.
  if (calibration_.matmulLanes != MatmulLanes::Quads)
    throw std::invalid_argument("the matrix block tile is not this GPU family's: its calibration plans none");
  const LinearWorkload w = plan.workload();
  const uint32_t splits = plan.configuration().splits;
  const auto [partials, counters] = splitScratch(b, splits);
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  const auto &policy = calibration_.projection;
  // A full group and a one-fragment tail share their weights. Keep the same padded input and K reduction.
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
    if (epilogue != 'a' && epilogue != 'l') bindings.push_back(aux);
    bindings.insert(bindings.end(), {partials, counters});
    graph.add((epilogue == 'a' ? kernelInstance("gguf_matrix_a", plan.destination())
                               : std::string("gguf_matrix_") + epilogue) +
                  rows,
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
    graph.add("gguf_matrix_u" + rows,
              {b.input, s.plane0, s.plane1Slot(), s.meta, b.output, b.residual, partials, counters},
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

// Float segments of a projection (QuantizedSegment::isFloat): a float projection
// over the step's rows, whatever the rows of the plan's tiles.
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
  if (rows > kMostStagedMixRows && plain.configuration().tile == LinearTile::GgufStaged)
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

// GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS pairs of groups of 64 inputs of
// GGUF_PREFILL_INT8_QUANTIZE_ROWS rows a threadgroup, a simdgroup a pair.
void addGgufPrefillInt8Quantize(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                const metal::MetalBuffer &codes, const metal::MetalBuffer &scales, uint32_t inputSize,
                                uint32_t rows, uint32_t scaleStride, Int8Order order) {
  constexpr uint32_t kGroups = 2 * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS, kRows = GGUF_PREFILL_INT8_QUANTIZE_ROWS;
  const uint32_t groups = inputSize / GGUF_PREFILL_INT8_GROUP;
  const bool packed = order != Int8Order::Stock;
  if (packed && (scaleStride != prefillStorageRows(rows) || inputSize % GGUF_PREFILL_INT8_GROUP))
    throw std::invalid_argument("packed int8 rows require whole row tiles and activation groups");
  graph.add(order == Int8Order::Nibble     ? "gguf_prefill_int8_quantize_nibble"
            : order == Int8Order::Sixteens ? "gguf_prefill_int8_quantize_sixteens"
            : packed                       ? "gguf_prefill_int8_quantize_packed"
                                           : "gguf_prefill_int8_quantize",
            {input, codes, scales},
            GgufPrefillInt8QuantizeParams{inputSize, rows, scaleStride},
            {(groups + kGroups - 1) / kGroups, ((packed ? scaleStride : rows) + kRows - 1) / kRows, 1},
            {GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS * 32, 1, 1});
}

void addGgufFloat(metal::CommandGraph &graph, metal::MetalBuffer input, const QuantizedSegment &weights,
                  metal::MetalBuffer output, uint32_t rows, uint32_t outStride, uint32_t outOffset,
                  FloatOutput type, FloatPlan plan) {
  const FloatProjection projection{&weights, std::move(output), outStride, outOffset, plan};
  addGgufFloat(graph, std::move(input), {&projection, 1}, rows, type);
}

// A threadgroup of either tile runs its columns and rows of metal/abi/Gguf.h
// (GGUF_FLOAT_*, GGUF_FLOAT_NA_*), the accelerator's where
// floatAcceleratorRuns. Every projection is checked before any dispatch is
// added; a dispatch's slots past its last projection bind that one's buffers
// again and take no columns.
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
    // The rows of a quantized format write fp32, the MoE router's scores.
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
              {accelerator ? GGUF_FLOAT_NA_THREADS : GGUF_FLOAT_THREADS, 1, 1});
    first += count;
  }
}

void requireSegmentPlanes(const QuantizedSegment &segment, std::string_view what, uint32_t planeInputs) {
  // Each plane ends at its unit of the last row's last group the segment
  // reads, or meta unit: tile row (rows - 1) % T of that group of its tile,
  // whose rows hold the groups of planeInputs inputs.
  if (segment.layout != QuantizedSegment::Layout::Planes)
    throw std::invalid_argument(std::string(what) + " takes planes");
  if (segment.uniformQ4K && segment.formatId != GGUF_FMT_Q4K)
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
  requireBytes(segment.meta, planeBytes(units, rowUnits, segment.metaBytes()), name + " meta");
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
// F32 values each their own, any other format's rows as stored; none of
// F16, which the float projection does not run.
uint64_t QuantizedSegment::rowBytes(uint32_t formatId, uint32_t inputSize) noexcept {
  if (formatId == kFloat32) return uint64_t{inputSize} * sizeof(float);
  return formatId == GGUF_FMT_F16 ? 0 : quant_stored_row_bytes(formatId, inputSize);
}
const char *QuantizedSegment::name() const noexcept {
  return formatId == kFloat32 ? "f32" : uniformQ4K ? "q4ku" : format().name;
}

} // namespace splash::ops
