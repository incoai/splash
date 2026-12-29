#include "Linear.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/Lora.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

// The kernels take whole 64-column tiles of whole 64-input spans.
void validate(LinearWorkload w) {
  if (!w.matrix.outputSize || w.matrix.outputSize % 64 || !w.matrix.inputSize || w.matrix.inputSize % 64)
    throw std::invalid_argument("invalid linear matrix");
  if (!w.rows || w.rows > SPLASH_PREFILL_TOKEN_BUDGET) throw std::invalid_argument("invalid linear workload");
}

// In bf16, which is also enough for the int8 rows with their fp32 scale per rotation block.
constexpr uint64_t rotatedBytes(uint32_t width, uint64_t rows) noexcept { return uint64_t{width} * rows * 2; }

// Leading-input views require unrotated quantized plain or residual prefill tiles.
void requireLeadingInputs(const LinearPlan &plan, const Projection &p) {
  if (!p.planeInputs()) return;
  const LinearWorkload w = plan.workload();
  const LinearTile tile = plan.configuration().tile;
  if ((w.epilogue != LinearEpilogue::Residual && w.epilogue != LinearEpilogue::None) ||
      (tile != LinearTile::GgufPrefill && tile != LinearTile::GgufPrefillInt8) || p.rotation)
    throw std::invalid_argument("a view of leading inputs runs only the quantized plain and residual prefill tiles");
}

void requirePlaneViews(const Projection &p) {
  if (p.takesPlaneViews()) return;
  throw std::invalid_argument("a view of leading inputs takes one unrotated quantized tensor, not a view");
}

LinearInput int8TileInput(const Projection &p) {
  LinearInput layout = LinearInput::Plain;
  for (const QuantizedSegment &s : p.blocks().segments) {
    const LinearInput own = s.isFloat() ? LinearInput::Plain : int8PrefillInput(s.kernelFormat());
    if (own < LinearInput::Int8Tiles || (layout != LinearInput::Plain && own != layout)) return LinearInput::Plain;
    layout = own;
  }
  return layout;
}

// For projections side by side a plan is selected as for a single one of them.
LinearWorkload selectedWorkload(LinearWorkload w, uint32_t planOutputs) noexcept {
  if (planOutputs) w.matrix.outputSize = planOutputs;
  return w;
}

} // namespace

std::optional<Projection> Projection::sideBySide(std::span<const Projection *const> projections) {
  // As many segments as a fused dispatch takes.
  constexpr size_t kMostTensors = std::extent_v<decltype(GgufDecodeFusedParams::cols)>;
  if (projections.size() < 2 || projections.size() > kMostTensors)
    throw std::invalid_argument("projections side by side are two or three");
  if (std::any_of(projections.begin(), projections.end(),
                  [](const Projection *p) { return p->blocks().segments.size() != 1; }))
    return std::nullopt;
  const Projection &first = *projections.front();
  const QuantizedSegment &lead = first.blocks().segments.front();
  BlockWeights weights;
  uint32_t columns = 0;
  for (const Projection *p : projections) {
    const QuantizedSegment &tensor = p->blocks().segments.front();
    if (p->outputSize != first.outputSize || p->inputSize != first.inputSize || tensor.outputSize != p->outputSize ||
        tensor.kernelFormat() != lead.kernelFormat() || tensor.layout != lead.layout || p->destination != first.destination ||
        p->rotation || p->planeInputs_ || p->planOutputs_)
      return std::nullopt;
    QuantizedSegment segment = tensor;
    segment.columnOffset = columns;
    columns += segment.outputSize;
    weights.segments.push_back(std::move(segment));
  }
  Projection result(columns, first.inputSize, std::move(weights));
  result.destination = first.destination;
  result.planOutputs_ = first.outputSize;
  return result;
}

Projection Projection::segmentView(size_t first, size_t count) const {
  const std::vector<QuantizedSegment> &segments = weights_.segments;
  if (first >= segments.size() || !count || planeInputs_)
    throw std::invalid_argument("a view of segments takes some of a projection's own");
  Projection result = *this;
  result.weights_.segments.assign(segments.begin() + first,
                                  segments.begin() + std::min(segments.size(), first + count));
  result.lora = {};
  return result;
}

bool Projection::takesPlaneViews() const noexcept {
  const std::vector<QuantizedSegment> &segments = weights_.segments;
  return !planeInputs_ && segments.size() == 1 && segments.front().layout == QuantizedSegment::Layout::Planes && !rotation;
}

namespace {
// Row views must cover whole `QUANT_TILE_ROWS` tiles; each plane stores tile rows contiguously.
QuantizedSegment rowsOf(const metal::MetalBackend &backend, const QuantizedSegment &tensor, Projection::RowRange range) {
  if (range.first % QUANT_TILE_ROWS || range.count % QUANT_TILE_ROWS ||
      uint64_t{range.first} + range.count > tensor.outputSize)
    throw std::invalid_argument("a view of rows takes whole QUANT_TILE_ROWS tiles of the tensor's rows");
  // A plane row occupies `rowBytes` bytes.
  const auto view = [&](const metal::MetalBuffer &plane, uint64_t rowBytes) {
    return rowBytes ? backend.view(plane, range.first * rowBytes, range.count * rowBytes) : metal::MetalBuffer{};
  };
  if (tensor.isFloat())
    return QuantizedSegment::rows(tensor.formatId, range.count, tensor.inputSize,
                                  view(tensor.plane0, QuantizedSegment::rowBytes(tensor.formatId, tensor.inputSize)));
  const QuantFormat &format = tensor.format();
  const uint64_t groups = tensor.inputSize / 32;
  QuantizedSegment segment = QuantizedSegment::planes(
      tensor.formatId, range.count, tensor.inputSize, view(tensor.plane0, groups * format.plane0_bytes),
      view(tensor.plane1, groups * format.plane1_bytes), view(tensor.meta, groups / format.meta_groups * format.meta_bytes));
  segment.codes = tensor.codes;
  segment.norms = view(tensor.norms, tensor.norms ? sizeof(float) : 0);
  return segment;
}
} // namespace

// Every plane holds its rows in tiles of QUANT_TILE_ROWS in order, so the rows of whole tiles are one range of each.
Projection Projection::rows(const metal::MetalBackend &backend, std::initializer_list<RowRange> ranges) const {
  if (weights_.segments.size() != 1 || planeInputs_)
    throw std::invalid_argument("a view of rows takes a projection of one tensor, not a view of its inputs");
  const QuantizedSegment &tensor = weights_.segments.front();
  if (tensor.isTrellis()) throw std::invalid_argument("trellis rotations require complete projections");
  // The rows `range` of a plane of `rowBytes` bytes a row.
  const auto view = [&](const metal::MetalBuffer &plane, uint64_t rowBytes, RowRange range) {
    return rowBytes ? backend.view(plane, range.first * rowBytes, range.count * rowBytes) : metal::MetalBuffer{};
  };
  BlockWeights weights;
  // The LoRA update covers the same rows of B and shares A.
  ProjectionLora update = lora;
  update.segments.clear();
  uint32_t columns = 0;
  for (const RowRange range : ranges) {
    if (!range.count) continue;
    QuantizedSegment segment = rowsOf(backend, tensor, range);
    segment.columnOffset = columns;
    columns += range.count;
    weights.segments.push_back(std::move(segment));
    if (lora)
      update.segments.push_back({lora.segments.front().b
                                     ? view(lora.segments.front().b, uint64_t{lora.rank} * sizeof(uint16_t), range)
                                     : metal::MetalBuffer{},
                                 lora.segments.front().slot});
  }
  Projection result(columns, inputSize, std::move(weights));
  result.destination = destination;
  result.rotation = rotation;
  result.lora = std::move(update);
  return result;
}

Projection Projection::leadingBits() const {
  Projection result = *this;
  for (QuantizedSegment &s : result.weights_.segments)
    if (s.codes == QuantizedSegment::Codes::Split) s.codes = QuantizedSegment::Codes::Leading, s.plane1 = {};
  return result;
}

bool Projection::ranks(uint32_t rows) const noexcept {
  return rows <= kMatrixGroupRows && !lora && weights_.segments.size() == 1 &&
         weights_.segments.front().codes == QuantizedSegment::Codes::Split;
}

Projection Projection::outputView(const metal::MetalBackend &backend, std::initializer_list<RowRange> ranges) const {
  if (planeInputs_ || rotation || isTrellis())
    throw std::invalid_argument("a view of outputs takes an unrotated projection, not a view of its inputs");
  Projection result = *this;
  result.weights_.segments.clear();
  uint32_t reached = 0;
  for (const RowRange range : ranges) {
    if (range.first < reached || uint64_t{range.first} + range.count > outputSize)
      throw std::invalid_argument("a view of outputs takes ascending ranges of the projection's");
    reached = range.first + range.count;
    uint32_t covered = range.first;
    for (const QuantizedSegment &segment : weights_.segments) {
      const uint32_t first = std::max(covered, segment.columnOffset),
                     end = std::min(reached, segment.columnOffset + segment.outputSize);
      if (first != covered || first >= end) continue;
      QuantizedSegment part = rowsOf(backend, segment, {first - segment.columnOffset, end - first});
      part.columnOffset = first;
      result.weights_.segments.push_back(std::move(part));
      covered = end;
    }
    if (covered != reached) throw std::invalid_argument("a view of outputs takes some that no segment holds");
  }
  if (result.weights_.segments.empty()) throw std::invalid_argument("a view of outputs takes at least a tile");
  result.lora = {};
  return result;
}

Projection Projection::leadingInputs(uint32_t inputs) const {
  requirePlaneViews(*this);
  const QuantizedSegment &segment = weights_.segments.front();
  if (!inputs || inputs > inputSize || inputs % (32 * segment.format().meta_groups))
    throw std::invalid_argument("a view of leading inputs takes whole quant groups and meta units of the projection's");
  QuantizedSegment view = segment;
  view.inputSize = inputs;
  Projection result(outputSize, inputs, BlockWeights{{std::move(view)}});
  result.planeInputs_ = inputSize;
  return result;
}

// Input views must align to whole quant groups and meta units; each plane stores each group's rows contiguously.
Projection Projection::inputs(const metal::MetalBackend &backend, uint32_t first, uint32_t count) const {
  requirePlaneViews(*this);
  if (lora) throw std::invalid_argument("a view of inputs would lose the projection's update of all of them");
  const QuantizedSegment &segment = weights_.segments.front();
  const QuantFormat &format = segment.format();
  const uint32_t unit = 32 * format.meta_groups;
  if (!count || first % unit || count % unit || uint64_t{first} + count > inputSize)
    throw std::invalid_argument("a view of inputs takes whole quant groups and meta units of the projection's");
  const auto from = [&](const metal::MetalBuffer &plane, uint32_t blocks, uint32_t unitBytes) {
    const uint64_t skipped = uint64_t{blocks} * QUANT_TILE_ROWS * unitBytes;
    return backend.view(plane, skipped, plane.sizeBytes() - skipped);
  };
  QuantizedSegment view = segment;
  view.inputSize = count;
  view.plane0 = from(segment.plane0, first / 32, format.plane0_bytes);
  if (format.plane1_bytes) view.plane1 = from(segment.plane1, first / 32, format.plane1_bytes);
  view.meta = from(segment.meta, first / unit, format.meta_bytes);
  Projection result(outputSize, count, BlockWeights{{std::move(view)}});
  result.planeInputs_ = inputSize;
  return result;
}

// Only Table16 has sums, one set per table tile.
uint64_t tableSumsBytes(LinearInput layout, uint32_t width, uint64_t rows) noexcept {
  return layout == LinearInput::Table16 ? tableTiles(static_cast<uint32_t>(rows)) * table16_sums_per_tile(width) *
                                              sizeof(float)
                                        : 0;
}

void requireTableScratch(const LinearScratch &scratch, LinearInput layout, uint32_t width, uint32_t rows) {
  if (layout == LinearInput::Plain || !rows || width % 64)
    throw std::invalid_argument("invalid linear table geometry");
  requireBytes(scratch.input, tableBytes(width, uint64_t{tableTiles(rows)} * GGUF_TABLE16_ROWS), "linear table");
  requireBytes(scratch.sums, tableSumsBytes(layout, width, rows), "linear table sums");
}

const char *tableSuffix(LinearInput layout) noexcept {
  return layout == LinearInput::Table16 ? "_table16" : "";
}

LinearInput LinearPlan::input() const noexcept {
  if (rotated_) return LinearInput::Plain;
  return config_.tile == LinearTile::GgufRegister ? LinearInput::Table16 : LinearInput::Plain;
}
uint64_t LinearPlan::gateScratchBytes() const noexcept {
  // Without oneGateUpPass the pair runs as two passes, and the first writes the gate here.
  const bool needed = workload_.epilogue == LinearEpilogue::UpWithGate ||
                      (workload_.epilogue == LinearEpilogue::GateUp && !config_.oneGateUpPass);
  return needed ? uint64_t{storageRows()} * workload_.matrix.outputSize * 2 : 0;
}

LinearPlan::LinearPlan(LinearWorkload w, LinearConfig config, FloatOutput destination, uint32_t block)
    : workload_(w), config_(config), destination_(destination), rotated_(block != 0), trellis_(block != 0),
      block_(block) {
  validate(w);
  // The fp32 kernels exist only for plain projections.
  if (destination == FloatOutput::Float32 && w.epilogue != LinearEpilogue::None)
    throw std::invalid_argument("an fp32 destination takes a plain projection");
  requireConfiguration();
}

LinearPlan LinearPlan::sums() const {
  const LinearWorkload w{workload_.matrix, workload_.rows, LinearEpilogue::None};
  LinearPlan plan(w, config_, FloatOutput::Float32);
  plan.rotated_ = rotated_;
  return plan;
}

Linear::Linear(const DeviceCapabilities &device, Int8Activations int8Activations, StepKind step,
               std::shared_ptr<Int8PathsTaken> taken) noexcept
    : calibration_(KernelCalibration::of(device)), int8Activations_(int8Activations), step_(step),
      taken_(std::move(taken)) {}

uint32_t Linear::storageRows(uint32_t rows, ProjectionShape shape) const {
  if (shape.trellis)
    return trellisStorageRows(rows, trellisProjection(calibration_, {{shape.outputSize, shape.inputSize}, rows,
                                                                      LinearEpilogue::None},
                                                      shape.formats.weightBits16)
                                            .tile == LinearTile::GgufPrefill);
  // A gate/up pair may run as one plan or as two, on other tiles.
  UnitFormats unit = unitFormats(shape);
  // Past the matrix tile's first row group, another format of this shape may run on the prefill tile.
  uint32_t storage =
      calibration_.matmulLanes == MatmulLanes::Quads && rows > kMatrixGroupRows ? prefillStorageRows(rows) : 0;
  for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::GateUp, LinearEpilogue::UpWithGate}) {
    if ((epilogue == LinearEpilogue::GateUp && rows > kMaximumDecodeTileRows) ||
        (epilogue == LinearEpilogue::UpWithGate && !shape.loraValues))
      continue;
    const LinearWorkload w{{shape.outputSize, shape.inputSize}, rows, epilogue};
    validate(w);
    unit.oneFormat = epilogue == LinearEpilogue::GateUp;
    const LinearWorkload selected = selectedWorkload(w, shape.planOutputs);
    storage = std::max(
        storage, LinearPlan(w, selectProjection(calibration_, int8Activations_, step_, selected, unit)).storageRows());
  }
  return storage;
}

LinearPlan Linear::plan(LinearWorkload workload) const {
  validate(workload);
  return LinearPlan(workload, selectProjection(calibration_, int8Activations_, step_, workload, {}));
}
LinearPlan Linear::plan(LinearWorkload workload, LinearConfig config, FloatOutput destination) {
  return LinearPlan(workload, config, destination);
}
LinearPlan Linear::plan(LinearWorkload workload, LinearConfig config, const Projection &p) {
  return LinearPlan(workload, config, p.destination, p.isTrellis() ? p.rotation.block : 0);
}
LinearPlan Linear::plan(LinearWorkload w, const Projection &p, const Projection *gate) const {
  validate(w);
  if (p.isTrellis())
    return LinearPlan(w, trellisProjection(calibration_, w, p.shape().formats.weightBits16), p.destination,
                      p.rotation.block);
  const LinearWorkload selected = selectedWorkload(w, p.planOutputs());
  validate(selected);
  const std::array<const Projection *, 2> projections{&p, gate};
  LinearConfig selection = selectProjection(calibration_, int8Activations_, step_, selected, unitFormats(projections));
  // Only the prefill tiles can run a view of leading inputs.
  if (p.planeInputs() && selection.tile != LinearTile::GgufPrefillInt8) selection = {.tile = LinearTile::GgufPrefill};
  LinearPlan plan(w, selection, p.destination);
  plan.rotated_ = static_cast<bool>(p.rotation);
  if (selection.tile == LinearTile::GgufPrefillInt8 && !p.rotation && !p.lora) plan.int8Input_ = int8TileInput(p);
  if (const LinearConfig &config = plan.configuration(); taken_ && config.tile == LinearTile::GgufMatrixInt8)
    Int8PathsTaken::mark(taken_->everyStep);
  else if (taken_ && config.tile == LinearTile::GgufPrefillInt8)
    Int8PathsTaken::mark(taken_->prefillTile);
  else if (taken_ && config.decodeInt8)
    Int8PathsTaken::mark(step_ == StepKind::Decode ? taken_->decodeTiles : taken_->prefillDecodeTiles);
  return plan;
}

LinearPlan Linear::plan(const Projection &p, uint32_t rows, LinearEpilogue epilogue, const Projection *gate,
                        uint32_t chunkRows) const {
  const LinearWorkload w{{p.outputSize, p.inputSize}, rows, epilogue};
  if (!chunkRows || chunkRows == rows) return plan(w, p, gate);
  if (rows > chunkRows) throw std::invalid_argument("a plan of a chunk's rows takes rows of its chunk");
  const LinearPlan chunk = plan({w.matrix, chunkRows, epilogue}, p, gate);
  LinearPlan part(w, chunk.configuration(), chunk.destination(), chunk.block_);
  part.rotated_ = chunk.rotated_;
  part.int8Input_ = chunk.int8Input_;
  return part;
}

LinearScratchSize Linear::scratchSize(ProjectionShape shape, uint32_t rows) const {
  if (!rows || rows > SPLASH_PREFILL_TOKEN_BUDGET) throw std::invalid_argument("invalid linear scratch rows");
  if (shape.trellis) {
    // The matrix tile's splits vary with the row count, so include every count; rotated rows only grow.
    const FloatOutput destination = shape.float32Output ? FloatOutput::Float32 : FloatOutput::BFloat16;
    const LinearMatrix matrix{shape.outputSize, shape.inputSize};
    LinearScratchSize bound;
    bound.rotated =
        trellisRotatedBytes(storageRows(rows, shape), shape.inputSize, shape.rotationBlock, elementBytes(destination));
    for (uint32_t count = 1; count <= std::min(rows, kMaximumDecodeTileRows); ++count)
      for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual}) {
        if (epilogue == LinearEpilogue::Residual && shape.float32Output) continue;
        const LinearWorkload w{matrix, count, epilogue};
        bound.include(
            LinearPlan(w, trellisProjection(calibration_, w, shape.formats.weightBits16), destination,
                       shape.rotationBlock)
                .scratchSize());
      }
    return bound;
  }
  LinearScratchSize bound;
  // The matrix tile's splits change with its row groups, so include the most rows of each count of groups.
  const LinearMatrix matrix{shape.outputSize, shape.inputSize};
  const auto decodePlans = [&](uint32_t count) {
    for (const auto epilogue :
         {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp, LinearEpilogue::UpWithGate})
      if ((epilogue != LinearEpilogue::GateUp || count <= kMaximumDecodeTileRows) &&
          (epilogue != LinearEpilogue::UpWithGate || shape.loraValues))
        bound.include(ggufDecodeScratchSize({matrix, count, epilogue}, unitFormats(shape), shape.planOutputs));
  };
  for (uint32_t count = 1; count <= std::min(rows, kMaximumStagedRows); ++count) decodePlans(count);
  if (calibration_.matmulLanes == MatmulLanes::Quads)
    for (uint32_t count = kMaximumStagedRows + kMatrixGroupRows; count < rows; count += kMatrixGroupRows)
      decodePlans(count);
  if (rows > kMaximumStagedRows) decodePlans(rows);
  static_assert(mostStorageRows(SPLASH_PREFILL_TOKEN_BUDGET) == SPLASH_PREFILL_TOKEN_BUDGET,
                "the prefill tiles cover the budget exactly");
  const uint32_t storage = mostStorageRows(rows);
  if (shape.rotated) bound.rotated = rotatedBytes(shape.inputSize, storage);
  // Gate and up use this scratch in turn. An fp32 output holds the base projection's sums itself.
  if (shape.loraValues) {
    bound.loraDown = lora::rowsBytes(storage, shape.loraValues);
    if (!shape.float32Output) bound.loraRows = uint64_t{storage} * shape.outputSize * sizeof(float);
  }
  // Covers the int8 prefill tile's codes and scales.
  if (rows > kMaximumDecodeTileRows) {
    const LinearWorkload most{matrix, rows, LinearEpilogue::None};
    bound.include(LinearPlan(most, selectProjection(calibration_, int8Activations_, step_,
                                                    selectedWorkload(most, shape.planOutputs), unitFormats(shape)))
                      .scratchSize());
  }
  return bound;
}

std::array<metal::MetalBuffer, 2> Linear::splitScratch(const LinearBuffers &buffers, uint32_t splits) {
  if (splits > 1) return {buffers.scratch.partials, buffers.scratch.counters};
  return {buffers.output, buffers.output};
}

PreparedInput Linear::addPlan(metal::CommandGraph &graph, LinearBuffers b, const Projection &p,
                              const LinearPlan &selected, const Projection *gate) const {
  const LinearWorkload w = selected.workload();
  const auto [n, k] = w.matrix;
  // The gate scratch is written by a gate pass of one segment, so a pair with more would read rows no pass wrote.
  if ((w.epilogue == LinearEpilogue::GateUp) != (gate != nullptr))
    throw std::invalid_argument("a gate/up plan takes a gate projection and no other plan does");
  if (gate && (p.blocks().segments.size() != 1 || gate->blocks().segments.size() != 1))
    throw std::invalid_argument("a gate/up pair takes single tensors, a gate and an up of one segment each");
  requireLeadingInputs(selected, p);
  if (gate) requireLeadingInputs(selected, *gate);
  const uint64_t rows = selected.storageRows();
  // A trellis plan reads only its live rows; its rotation writes the padded rows into the scratch.
  requireBytes(b.input, (selected.trellis_ ? w.rows : rows) * k * 2, "projection input");
  if (w.epilogue == LinearEpilogue::HyperMix) {
    requireBytes(b.output, uint64_t{w.rows} * (n / HYPER_CONNECTION_MAXIMUM_STREAMS) * 2, "projection output");
    requireBytes(b.residual, uint64_t{w.rows} * n * 2, "projection normalized");
  } else {
    requireBytes(b.output, rows * n * elementBytes(selected.destination()), "projection output");
    if (w.epilogue == LinearEpilogue::Residual) requireBytes(b.residual, rows * n * 2, "projection residual");
  }
  requireBytes(b.gateScratch, selected.gateScratchBytes(), "projection gate scratch");
  const LinearScratchSize scratch = selected.scratchSize();
  requireBytes(b.scratch.input, scratch.input, "projection scratch table");
  requireBytes(b.scratch.sums, scratch.sums, "projection scratch sums");
  requireBytes(b.scratch.partials, scratch.partials, "projection partials");
  requireBytes(b.scratch.counters, scratch.counters, "projection counters");
  // A trellis plan's rotated rows have another size, which is checked where they are written.
  if (p.rotation && !selected.trellis_) requireBytes(b.scratch.rotated, rotatedBytes(k, rows), "projection rotated input");
  return addGguf(graph, b, p, selected, gate);
}

PreparedInput Linear::add(metal::CommandGraph &graph, LinearBuffers b, const Projection &p,
                          const LinearPlan &selected, const Projection *gate) const {
  if (!p.lora && !(gate && gate->lora)) return addPlan(graph, std::move(b), p, selected, gate);
  if (gate) throw std::logic_error("updated gate and up projections require separate plans");
  // The plan's sums stay in fp32 until the update and the epilogue are applied, so that they are rounded once.
  const metal::MetalBuffer sums = selected.destination() == FloatOutput::Float32 ? b.output : b.scratch.loraRows;
  LinearBuffers plain = b;
  plain.output = sums;
  plain.residual = {};
  const PreparedInput prepared = addPlan(graph, std::move(plain), p, selected.sums(), nullptr);
  lora::addUpdate(graph, *this, b, p, selected, sums, step_ == StepKind::Decode);
  return prepared;
}

void Linear::addProjection(metal::CommandGraph &graph, metal::MetalBuffer input, const Projection &p,
                           metal::MetalBuffer output, uint32_t rows, LinearScratch scratch, uint32_t chunkRows) const {
  add(graph, {.input = input, .output = output, .scratch = scratch}, p,
      plan(p, rows, LinearEpilogue::None, nullptr, chunkRows));
}
void Linear::addResidualProjection(metal::CommandGraph &graph, metal::MetalBuffer input, const Projection &p,
                                   metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t rows,
                                   LinearScratch scratch, uint32_t chunkRows) const {
  add(graph, {.input = input, .output = output, .residual = residual, .scratch = scratch}, p,
      plan(p, rows, LinearEpilogue::Residual, nullptr, chunkRows));
}
// The chunk's rows decide, so that a plan of some of them computes the same values as the chunk's.
bool Linear::pairs(const SwiGluProjections &ffn, uint32_t rows, uint32_t chunkRows) const {
  if (ffn.gate->lora || ffn.up->lora) return false;
  if (chunkRows) rows = chunkRows;
  return rows <= kMaximumDecodeTileRows ||
         (int8PairTakes(calibration_, rows, *ffn.gate, *ffn.up) &&
          plan(*ffn.up, rows, LinearEpilogue::UpWithGate).configuration().tile == LinearTile::GgufPrefillInt8);
}

LinearInput Linear::swiGluInput(const SwiGluProjections &ffn, uint32_t rows, uint32_t chunkRows) const {
  if (pairs(ffn, rows, chunkRows)) return plan(*ffn.up, rows, LinearEpilogue::GateUp, ffn.gate, chunkRows).input();
  return plan(*ffn.gate, rows, LinearEpilogue::None, nullptr, chunkRows).input();
}

// The tile depends on the tensors' formats, which the shape does not name: take the rows of every tile that may run.
uint64_t Linear::gateUpWorkspace(ProjectionShape shape, uint32_t maximumRows) const {
  uint32_t storage = 0;
  // Past this many rows a plan may run on the prefill tile.
  const uint32_t decodeTiles = calibration_.matmulLanes == MatmulLanes::Quads ? kMatrixGroupRows : kMaximumStagedRows;
  for (uint32_t rows = 1; rows <= maximumRows; ++rows) {
    const LinearEpilogue epilogue = rows <= kMaximumDecodeTileRows ? LinearEpilogue::GateUp : LinearEpilogue::UpWithGate;
    storage = std::max({storage, rows > decodeTiles ? prefillStorageRows(rows) : int8StorageRows(rows),
                        plan({{shape.outputSize, shape.inputSize}, rows, epilogue}).storageRows()});
  }
  return uint64_t{storage} * shape.outputSize * 2;
}

void Linear::addGateUp(metal::CommandGraph &graph, const SwiGluProjections &ffn, const PrefillFfnBuffers &b,
                       uint32_t rows, uint32_t chunkRows, PreparedInput normalized) const {
  if (pairs(ffn, rows, chunkRows)) {
    add(graph,
        {.input = b.normalized, .output = b.intermediate, .gateScratch = b.gateScratch, .scratch = b.scratch,
         .prepared = normalized},
        *ffn.up, plan(*ffn.up, rows, LinearEpilogue::GateUp, ffn.gate, chunkRows), ffn.gate);
  } else {
    normalized = add(graph,
                     {.input = b.normalized, .output = b.gateScratch, .scratch = b.scratch, .prepared = normalized},
                     *ffn.gate, plan(*ffn.gate, rows, LinearEpilogue::None, nullptr, chunkRows));
    add(graph,
        {.input = b.normalized, .output = b.intermediate, .gateScratch = b.gateScratch, .scratch = b.scratch,
         .prepared = normalized},
        *ffn.up, plan(*ffn.up, rows, LinearEpilogue::UpWithGate, nullptr, chunkRows));
  }
}

void Linear::addSwiGlu(metal::CommandGraph &graph, const SwiGluProjections &ffn, const PrefillFfnBuffers &b,
                       metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t rows, uint32_t chunkRows,
                       PreparedInput normalized) const {
  addGateUp(graph, ffn, b, rows, chunkRows, normalized);
  addResidualProjection(graph, b.intermediate, *ffn.down, residual, output, rows, b.scratch, chunkRows);
}

} // namespace splash::ops
