#include "Linear.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "metal/abi/LoraPair.h"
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

// Only the unrotated prefill residual tiles can read the leading inputs of wider weight rows.
void requireLeadingInputs(const LinearPlan &plan, const Projection &p) {
  if (!p.planeInputs()) return;
  const LinearWorkload w = plan.workload();
  const LinearTile tile = plan.configuration().tile;
  if (w.epilogue != LinearEpilogue::Residual || (tile != LinearTile::GgufPrefill && tile != LinearTile::GgufPrefillInt8) ||
      p.rotation)
    throw std::invalid_argument("a view of leading inputs runs only the quantized prefill residual tiles");
}

void requirePlaneViews(const Projection &p) {
  if (p.takesPlaneViews()) return;
  throw std::invalid_argument("a view of leading inputs takes one unrotated quantized tensor, not a view");
}

LinearInput int8TileInput(const KernelCalibration &calibration, const Projection &p) {
  LinearInput layout = LinearInput::Plain;
  for (const QuantizedSegment &s : p.blocks().segments) {
    const LinearInput own =
        int8PrefillTakes(calibration, s) ? int8PrefillInput(s.kernelFormat()) : LinearInput::Plain;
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
        p->rotation || p->planeInputs_ || p->planOutputs_ || p->lora || p->replacement)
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
  result.replacement = {};
  return result;
}

bool Projection::takesPlaneViews() const noexcept {
  const std::vector<QuantizedSegment> &segments = weights_.segments;
  return !planeInputs_ && segments.size() == 1 && segments.front().layout == QuantizedSegment::Layout::Planes && !rotation;
}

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
  ProjectionReplacement replacements;
  uint32_t columns = 0;
  for (const RowRange range : ranges) {
    if (range.first % QUANT_TILE_ROWS || range.count % QUANT_TILE_ROWS ||
        uint64_t{range.first} + range.count > tensor.outputSize)
      throw std::invalid_argument("a view of rows takes whole QUANT_TILE_ROWS tiles of the tensor's rows");
    if (!range.count) continue;
    QuantizedSegment segment;
    if (tensor.isFloat()) {
      segment = QuantizedSegment::rows(tensor.formatId, range.count, inputSize,
                                       view(tensor.plane0, QuantizedSegment::rowBytes(tensor.formatId, inputSize),
                                            range));
    } else {
      const QuantFormat &format = tensor.format();
      const uint64_t groups = inputSize / 32;
      segment = QuantizedSegment::planes(tensor.formatId, range.count, inputSize,
                                         view(tensor.plane0, groups * format.plane0_bytes, range),
                                         view(tensor.plane1, groups * format.plane1_bytes, range),
                                         view(tensor.meta, groups / format.meta_groups * format.meta_bytes, range));
      segment.codes = tensor.codes;
      segment.norms = view(tensor.norms, tensor.norms ? sizeof(float) : 0, range);
    }
    segment.columnOffset = columns;
    for (const auto &slice : replacement.slices) {
      const uint32_t first = std::max(range.first, slice.column);
      const uint32_t end = std::min(uint64_t{range.first} + range.count, uint64_t{slice.column} + slice.rows);
      if (first >= end) continue;
      const RowRange part{first - slice.column, end - first};
      replacements.slices.push_back({columns + first - range.first, part.count, slice.inputs,
                                    view(slice.weight, uint64_t{slice.inputs} * (slice.float32 ? 4 : 2), part),
                                    view(slice.bias, slice.bias ? sizeof(float) : 0, part), slice.float32});
    }
    columns += range.count;
    weights.segments.push_back(std::move(segment));
    if (lora)
      update.segments.push_back({lora.segments.front().b
                                     ? view(lora.segments.front().b, uint64_t{lora.rank} * sizeof(uint16_t), range)
                                     : metal::MetalBuffer{},
                                 lora.segments.front().slot,
                                 view(lora.segments.front().bias, lora.segments.front().bias ? sizeof(float) : 0, range),
                                 view(lora.segments.front().magnitudeRatio,
                                      lora.segments.front().magnitudeRatio ? sizeof(float) : 0, range)});
  }
  Projection result(columns, inputSize, std::move(weights));
  result.destination = destination;
  result.rotation = rotation;
  result.lora = std::move(update);
  result.replacement = std::move(replacements);
  return result;
}

Projection Projection::leadingBits() const {
  Projection result = *this;
  for (QuantizedSegment &s : result.weights_.segments)
    if (s.codes == QuantizedSegment::Codes::Split) s.codes = QuantizedSegment::Codes::Leading, s.plane1 = {};
  return result;
}

bool Projection::ranks(uint32_t rows) const noexcept {
  return rows <= kMatrixGroupRows && !lora && !replacement && weights_.segments.size() == 1 &&
         weights_.segments.front().codes == QuantizedSegment::Codes::Split;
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
  if (trellis_) return LinearPlan(w, config_, FloatOutput::Float32, block_);
  LinearPlan plan(w, config_, FloatOutput::Float32);
  plan.loraSums_ = true;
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
        (epilogue == LinearEpilogue::UpWithGate && !shape.loraValues && !shape.replacement))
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

uint32_t Linear::headStorageRows(uint32_t rows, ProjectionShape shape) const {
  return storageRows(rows, shape);
}

LinearInput Linear::headInput(const Projection &head, uint32_t rows) const {
  return plan(head, rows).input();
}

PreparedInput Linear::addHead(metal::CommandGraph &graph, const metal::MetalBackend &backend, LinearBuffers buffers,
                              const Projection &head, uint32_t rows, std::span<const LinearLoraRows> owners,
                              LogitFinishValues finish) const {
  if (std::ranges::any_of(owners, [](const auto &owner) { return owner.count && owner.savedHead; })) {
    lora::addOwnedHead(graph, backend, *this, head, buffers, rows, owners, finish);
    return {};
  }
  return add(graph, std::move(buffers), head, plan(head, rows), nullptr, owners);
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
  LinearConfig selection = selectProjection(calibration_, p.bf16Inputs ? Int8Activations::Off : int8Activations_, step_,
                                            selected, unitFormats(projections));
  // Only the prefill tiles can run a view of leading inputs.
  if (p.planeInputs() && selection.tile != LinearTile::GgufPrefillInt8) selection = {.tile = LinearTile::GgufPrefill};
  LinearPlan plan(w, selection, p.destination);
  plan.rotated_ = static_cast<bool>(p.rotation);
  if (selection.tile == LinearTile::GgufPrefillInt8 && !p.rotation && !p.lora && !p.replacement)
    plan.int8Input_ = int8TileInput(calibration_, p);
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
    const uint32_t storage = storageRows(rows, shape);
    bound.rotated = trellisRotatedBytes(storage, shape.inputSize, shape.rotationBlock,
                                        elementBytes(shape.loraValues || shape.replacement ? FloatOutput::Float32 : destination));
    if (shape.loraValues || shape.replacement) {
      bound.loraDown = lora::rowsBytes(storage, shape.loraValues);
      if (!shape.float32Output) bound.loraRows = uint64_t{storage} * shape.outputSize * sizeof(float);
    }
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
          (epilogue != LinearEpilogue::UpWithGate || shape.loraValues || shape.replacement))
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
  if (shape.loraValues || shape.replacement) {
    bound.loraDown = lora::rowsBytes(storage, shape.loraValues);
    if (!shape.float32Output) bound.loraRows = uint64_t{storage} * shape.outputSize * sizeof(float);
    if (step_ == StepKind::Decode && shape.loraValues && !shape.float32Output) {
      const bool staged = int8Activations_ != Int8Activations::Off && calibration_.projection.decodeInt8 &&
                          shape.rotated && shape.formats.decodeInt8Takes;
      const uint32_t pairRows = staged ? int8StorageRows(std::min(rows, kMaximumPairRows))
                                       : std::min(rows, uint32_t{GGUF_COLUMN_ROWS});
      const uint32_t limit = std::min(rows, kMaximumInt8PairRows);
      // A partial chunk can inherit a wide tile even when its own row count would select a decode tile.
      const bool wide = int8Activations_ == Int8Activations::EveryStep && !shape.rotated &&
                        calibration_.projection.int8Teams && shape.formats.int8Teams &&
                        shape.formats.matrixInt8Takes &&
                        std::min(shape.outputSize, shape.inputSize) >= kPrefillInt8Side &&
                        shape.formats.prefillInt8Inputs >= calibration_.projection.prefillInt8Inputs;
      const uint32_t wideRows = wide ? limit : 0;
      bound.loraDown = std::max(bound.loraDown,
                                2 * lora::rowsBytes(std::max(std::min(rows, kMaximumPairRows), wideRows),
                                                    shape.loraValues));
      bound.loraRows = std::max(bound.loraRows, 2 * uint64_t{std::max(pairRows, prefillStorageRows(wideRows))} *
                                                  shape.outputSize * sizeof(float));
    }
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
    const uint64_t outputs = gate && selected.destination() == FloatOutput::Float32 ? 2 * rows * n : rows * n;
    requireBytes(b.output, outputs * elementBytes(selected.destination()), "projection output");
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
                          const LinearPlan &selected, const Projection *gate,
                          std::span<const LinearLoraRows> owners) const {
  const bool updated = owners.empty() ? bool(p.lora) || bool(p.replacement)
                                      : std::ranges::any_of(owners, [](const auto &owner) {
                                          return owner.count && ((owner.update && bool(*owner.update)) ||
                                                                 (owner.replacement && bool(*owner.replacement)));
                                        });
  if (!updated && !(gate && (gate->lora || gate->replacement)))
    return addPlan(graph, std::move(b), p, selected, gate);
  if (gate) throw std::logic_error("updated gate and up projections require separate plans");
  // The plan's sums stay in fp32 until the update and the epilogue are applied, so that they are rounded once.
  const metal::MetalBuffer sums = selected.destination() == FloatOutput::Float32 ? b.output : b.scratch.loraRows;
  const LinearLoraRows uniform{selected.workload().rows, &p.lora, {}, 0, nullptr, &p.replacement};
  const auto rows = owners.empty() ? std::span(&uniform, 1) : owners;
  // Only contiguous owners prove coverage on the CPU. Indexed owners can
  // include padding, so their row count alone cannot establish coverage.
  uint32_t coveredRows = 0;
  const auto fullyReplaced = [&](const LinearLoraRows &owner) {
    if (!owner.count) return true;
    if (owner.indices || !owner.replacement || !*owner.replacement ||
        owner.count > selected.workload().rows - coveredRows)
      return false;
    coveredRows += owner.count;
    uint64_t column = 0;
    while (column < p.outputSize) {
      uint64_t end = column;
      for (const auto &slice : owner.replacement->slices)
        if (slice.column <= column)
          end = std::max(end, uint64_t{slice.column} + slice.rows);
      if (end == column) return false;
      column = end;
    }
    return true;
  };
  const bool skipBase = std::ranges::all_of(rows, fullyReplaced) && coveredRows == selected.workload().rows;
  PreparedInput prepared = b.prepared;
  if (!skipBase) {
    LinearBuffers plain = b;
    plain.output = sums;
    plain.residual = {};
    prepared = addPlan(graph, std::move(plain), p, selected.sums(), nullptr);
  }
  lora::addUpdates(graph, *this, b, p, selected, sums, step_ == StepKind::Decode, rows);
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
  if (ffn.gate->lora || ffn.up->lora || ffn.gate->replacement || ffn.up->replacement) return false;
  if (chunkRows) rows = chunkRows;
  return rows <= kMaximumDecodeTileRows ||
         (int8PairTakes(calibration_, rows, *ffn.gate, *ffn.up) &&
          plan(*ffn.up, rows, LinearEpilogue::UpWithGate).configuration().tile == LinearTile::GgufPrefillInt8);
}

bool SwiGluLoraRows::separatesGate() const noexcept {
  const auto updated = [](const LinearLoraRows &owner) {
    return owner.count && ((owner.update && bool(*owner.update)) || (owner.replacement && bool(*owner.replacement)));
  };
  return std::ranges::any_of(gate, updated) || std::ranges::any_of(up, updated);
}

LinearInput Linear::swiGluInput(const SwiGluProjections &ffn, uint32_t rows, uint32_t chunkRows,
                                bool separateGate) const {
  if (!separateGate && pairs(ffn, rows, chunkRows))
    return plan(*ffn.up, rows, LinearEpilogue::GateUp, ffn.gate, chunkRows).input();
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
                       uint32_t rows, uint32_t chunkRows, PreparedInput normalized,
                       const SwiGluLoraRows &owners) const {
  const ProjectionLora empty;
  const auto uniform = [rows, &empty](std::span<const LinearLoraRows> group, const Projection &p) -> const ProjectionLora * {
    if (group.empty()) return p.replacement ? nullptr : &p.lora;
    if (group.size() != 1 || group[0].count != rows || group[0].indices ||
        (group[0].replacement && *group[0].replacement))
      return nullptr;
    return group[0].update ? group[0].update : &empty;
  };
  const ProjectionLora *g = uniform(owners.gate, *ffn.gate), *u = uniform(owners.up, *ffn.up);
  const auto ordinary = [](const ProjectionLora *v, const Projection &p) {
    return v && (!*v || (v->segments.size() == 1 && v->a.inputSize == p.inputSize &&
           v->a.formatId == GGUF_FMT_BF16 && v->segments[0].b && !v->segments[0].bias &&
           !v->segments[0].magnitudeRatio && v->segments[0].slot < v->slots &&
           v->rank % GGUF_STAGED_STEP == 0));
  };
  const auto full = [](const Projection &p) {
    return !p.isTrellis() && !p.planeInputs() && p.blocks().segments.size() == 1 &&
           p.blocks().segments[0].columnOffset == 0 && p.blocks().segments[0].outputSize == p.outputSize;
  };
  const auto &gr = ffn.gate->rotation, &ur = ffn.up->rotation;
  const bool candidates = step_ == StepKind::Decode && rows && rows <= kMaximumInt8PairRows &&
      (!chunkRows || (rows <= chunkRows && chunkRows <= kMaximumInt8PairRows)) &&
      ordinary(g, *ffn.gate) && ordinary(u, *ffn.up) && (bool(*g) || bool(*u)) &&
      ((!gr && !ur) || (gr && ur && !gr.bits && !ur.bits && gr.block == ur.block && gr.signs.sameView(ur.signs))) &&
      ffn.gate->inputSize == ffn.up->inputSize && ffn.gate->outputSize == ffn.up->outputSize &&
      !ffn.gate->replacement && !ffn.up->replacement &&
      full(*ffn.gate) && full(*ffn.up) && !ffn.gate->blocks().segments[0].isFloat() &&
      !ffn.up->blocks().segments[0].isFloat() &&
      ffn.gate->blocks().segments[0].kernelFormat() == ffn.up->blocks().segments[0].kernelFormat() &&
      ffn.gate->destination == FloatOutput::BFloat16 && ffn.up->destination == FloatOutput::BFloat16;
  if (candidates &&
      ((chunkRows ? chunkRows : rows) <= kMaximumDecodeTileRows ||
       plan(*ffn.up, rows, LinearEpilogue::UpWithGate, nullptr, chunkRows).configuration().tile ==
           LinearTile::GgufPrefillInt8)) {
    const LinearPlan selected = plan(*ffn.up, rows, LinearEpilogue::GateUp, ffn.gate, chunkRows);
    if (selected.configuration().oneGateUpPass ||
        (selected.configuration().tile == LinearTile::GgufPrefillInt8 &&
         int8PairTakes(calibration_, rows, *ffn.gate, *ffn.up))) {
      const uint32_t n = ffn.up->outputSize, k = ffn.up->inputSize;
      const bool hasGate = bool(*g), hasUp = bool(*u);
      const uint32_t gv = hasGate ? g->values() : 0, uv = hasUp ? u->values() : 0;
      const uint64_t gtBytes = lora::rowsBytes(rows, gv), utBytes = lora::rowsBytes(rows, uv);
      requireBytes(b.intermediate, uint64_t{rows} * n * sizeof(uint16_t), "paired LoRA output");
      requireBytes(b.scratch.loraDown, gtBytes + utBytes, "paired LoRA down");
      requireBytes(b.scratch.loraRows, uint64_t{selected.storageRows()} * 2 * n * sizeof(float), "paired LoRA sums");
      if (hasGate) {
        requireBytes(g->a.plane0, uint64_t{gv} * k * 2, "gate LoRA A");
        requireBytes(g->segments[0].b, uint64_t{n} * g->rank * 2, "gate LoRA B");
      }
      if (hasUp) {
        requireBytes(u->a.plane0, uint64_t{uv} * k * 2, "up LoRA A");
        requireBytes(u->segments[0].b, uint64_t{n} * u->rank * 2, "up LoRA B");
      }
      const auto gt = hasGate ? b.scratch.loraDown.view(0, gtBytes) : b.scratch.loraDown;
      const auto ut = hasUp ? b.scratch.loraDown.view(gtBytes, utBytes) : b.scratch.loraDown;
      LinearPlan sums = selected;
      sums.destination_ = FloatOutput::Float32;
      addPlan(graph, {.input = b.normalized, .output = b.scratch.loraRows, .gateScratch = b.gateScratch,
                      .scratch = b.scratch, .prepared = normalized}, *ffn.up, sums, ffn.gate);
      if (rows <= lora::kSmallStepRows) {
        const auto &first = hasGate ? *g : *u;
        const auto &second = hasUp ? *u : first;
        const uint32_t secondValues = hasGate && hasUp ? uv : 0;
        const GgufFloatParams aParams{rows, k, {first.values(), secondValues}, {first.values(), second.values()}, {0, 0}, 0};
        graph.add("gguf_float_few_bf16_bf16",
                  {b.normalized, first.a.plane0, hasGate ? gt : ut, second.a.plane0, hasUp ? ut : gt}, aParams,
                  {(gv + uv) / GGUF_FLOAT_COLUMNS, (rows + GGUF_FLOAT_FEW_ROWS - 1) / GGUF_FLOAT_FEW_ROWS, 1},
                  {32 * GGUF_FLOAT_FEW_SPLITS, 1, 1});
      } else if (hasGate && hasUp) {
        const std::array<FloatProjection, 2> projections{{
            {&g->a, gt, gv, 0, floatPlan(rows, g->a)},
            {&u->a, ut, uv, 0, floatPlan(rows, u->a)},
        }};
        addGgufFloat(graph, b.normalized, projections, rows, FloatOutput::BFloat16);
      } else {
        if (hasGate)
          addGgufFloat(graph, b.normalized, g->a, gt, rows, gv, 0, FloatOutput::BFloat16, floatPlan(rows, g->a));
        if (hasUp)
          addGgufFloat(graph, b.normalized, u->a, ut, rows, uv, 0, FloatOutput::BFloat16, floatPlan(rows, u->a));
      }
      const bool shortRows = rows <= lora::kShortFinishRows;
      graph.add(shortRows ? "lora_pair_finish" : "lora_pair_tile",
                {b.scratch.loraRows, gt, hasGate ? g->segments[0].b : b.scratch.loraDown,
                 ut, hasUp ? u->segments[0].b : b.scratch.loraDown, b.intermediate},
                LoraPairParams{rows, n, hasGate ? g->rank : 0, gv, hasGate ? g->segments[0].slot * g->rank : 0,
                               hasUp ? u->rank : 0, uv, hasUp ? u->segments[0].slot * u->rank : 0},
                {(n + GGUF_STAGED_COLUMNS - 1) / GGUF_STAGED_COLUMNS,
                 shortRows ? rows : (rows + lora::kTileRows - 1) / lora::kTileRows, 1},
                {shortRows ? 256u : 32u, 1, 1});
      return;
    }
  }
  if (!owners.separatesGate() && pairs(ffn, rows, chunkRows)) {
    add(graph,
        {.input = b.normalized, .output = b.intermediate, .gateScratch = b.gateScratch, .scratch = b.scratch,
         .prepared = normalized},
        *ffn.up, plan(*ffn.up, rows, LinearEpilogue::GateUp, ffn.gate, chunkRows), ffn.gate);
  } else {
    normalized = add(graph,
                     {.input = b.normalized, .output = b.gateScratch, .scratch = b.scratch, .prepared = normalized,
                      .loraInput = owners.input},
                     *ffn.gate, plan(*ffn.gate, rows, LinearEpilogue::None, nullptr, chunkRows), nullptr, owners.gate);
    add(graph,
        {.input = b.normalized, .output = b.intermediate, .gateScratch = b.gateScratch, .scratch = b.scratch,
         .prepared = normalized, .loraInput = owners.input},
        *ffn.up, plan(*ffn.up, rows, LinearEpilogue::UpWithGate, nullptr, chunkRows), nullptr, owners.up);
  }
}

void Linear::addSwiGlu(metal::CommandGraph &graph, const SwiGluProjections &ffn, const PrefillFfnBuffers &b,
                       metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t rows, uint32_t chunkRows,
                       PreparedInput normalized, const SwiGluLoraRows &owners) const {
  addGateUp(graph, ffn, b, rows, chunkRows, normalized, owners);
  const auto epilogue = residual ? LinearEpilogue::Residual : LinearEpilogue::None;
  add(graph, {.input = b.intermediate, .output = output, .residual = residual, .scratch = b.scratch,
              .loraInput = owners.input},
      *ffn.down, plan(*ffn.down, rows, epilogue, nullptr, chunkRows), nullptr, owners.down);
}

} // namespace splash::ops
