#include "Linear.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/Lora.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

// Matrices of whole 64-row tiles (GGUF_TILE_COLUMNS) of whole 64-input spans,
// whose K is a multiple of a 64-input span (or of its format's superblock), and
// up to a prefill chunk's rows. A gate/up pair runs as one plan on the decode
// tiles alone (LinearEpilogue).
void validate(LinearWorkload w) {
  if (!w.matrix.outputSize || w.matrix.outputSize % 64 || !w.matrix.inputSize || w.matrix.inputSize % 64)
    throw std::invalid_argument("invalid linear matrix");
  if (!w.rows || w.rows > SPLASH_PREFILL_TOKEN_BUDGET ||
      (w.epilogue == LinearEpilogue::GateUp && w.rows > kMaximumDecodeTileRows))
    throw std::invalid_argument("invalid linear workload");
}

// LinearScratch::rotated bytes of `rows` bf16 rows of `width` inputs, which
// also hold the int8 rows' byte per input and fp32 scale per rotation block
// (gguf_rotate_int8).
constexpr uint64_t rotatedBytes(uint32_t width, uint64_t rows) noexcept { return uint64_t{width} * rows * 2; }

// Throws if `p` is a view of the leading inputs of wider weight rows
// (Projection::leadingInputs) that `plan` has no kernel for: only the prefill
// residual tiles of quantized segments, unrotated, take the planes' stride.
void requireLeadingInputs(const LinearPlan &plan, const Projection &p) {
  if (!p.planeInputs()) return;
  const LinearWorkload w = plan.workload();
  const LinearTile tile = plan.configuration().tile;
  if (w.epilogue != LinearEpilogue::Residual || (tile != LinearTile::GgufPrefill && tile != LinearTile::GgufPrefillInt8) ||
      p.rotation)
    throw std::invalid_argument("a view of leading inputs runs only the quantized prefill residual tiles");
}

// Throws unless a view of `p`'s leading inputs can stand for it (takesPlaneViews).
void requirePlaneViews(const Projection &p) {
  if (p.takesPlaneViews()) return;
  throw std::invalid_argument("a view of leading inputs takes one unrotated quantized tensor, not a view");
}

// The workload a plan of `w` is selected for: that of one of the tensors of a
// projection side by side (ProjectionShape::planOutputs), else its own.
LinearWorkload selectedWorkload(LinearWorkload w, uint32_t planOutputs) noexcept {
  if (planOutputs) w.matrix.outputSize = planOutputs;
  return w;
}

} // namespace

bool uniformQ4KHeaders(std::span<const uint8_t> headers) noexcept {
  if (headers.empty() || headers.size() % 16) return false;
  for (size_t i = 0; i < headers.size(); i += 16) {
    // In each of the first two words, bits 0..5 of byte j hold group j,
    // bits 6..7 the high bits of group j+4. Its low nibbles share word 3.
    uint32_t words[3];
    std::memcpy(words, headers.data() + i + 4, sizeof(words));
    const uint32_t s = words[0] & 63, m = words[1] & 63;
    constexpr uint32_t repeat = 0x01010101u;
    if (words[0] != (s | ((s & 48) << 2)) * repeat || words[1] != (m | ((m & 48) << 2)) * repeat ||
        words[2] != ((s & 15) | ((m & 15) << 4)) * repeat)
      return false;
  }
  return true;
}

void Projection::enableGlimmerFormats(bool lossy, bool mixed) noexcept {
  glimmerFormats_ = 0;
  if (rotation || !inputSize || inputSize % GGUF_PREFILL_INT8_GROUP || weights_.segments.empty()) return;
  bool q8 = false, affine = false, kquant = false, rounded = false;
  for (const auto &s : weights_.segments) {
    if (mixed && s.isFloat()) continue;
    if (s.layout != QuantizedSegment::Layout::Planes || s.inputSize != inputSize) return;
    if (s.formatId == GGUF_FMT_Q80) q8 = true;
    else if (s.formatId == GGUF_FMT_AF4G64 || s.formatId == GGUF_FMT_AF5G64) affine = true;
    else if (glimmerKQuantFormat(s.formatId)) kquant = true;
    else if (lossy && glimmerLossyFormat(s.formatId)) rounded = true;
    else return;
  }
  // A projection with lossy formats (decode pass) beside any of Q8_0 (packed walk) and the K-quant walk's formats:
  // each dispatch on its own walk. Without them a mix keeps the stock plans, as with `lossy` off.
  if (rounded) {
    if (affine || inputSize % 256) return;
    glimmerFormats_ = GlimmerLossy | (q8 ? GlimmerQ80 : 0) | (kquant ? GlimmerKQuant : 0);
    return;
  }
  // The K-quant walk reads whole 256-input superblocks.
  if (kquant && ((q8 && !mixed) || affine || inputSize % 256)) return;
  if (kquant && q8) {
    glimmerFormats_ = GlimmerKQuant | GlimmerQ80;
    return;
  }
  glimmerFormats_ = kquant ? GlimmerKQuant : q8 != affine ? (q8 ? GlimmerQ80 : GlimmerAffine) : 0;
}

Int8Order Projection::int8Order() const noexcept {
  // The int8 tile's last dispatch is of the last format to first appear in its segments (prefillSegments).
  uint32_t last = 0;
  for (size_t i = 0; i < weights_.segments.size(); ++i)
    if (std::none_of(weights_.segments.begin(), weights_.segments.begin() + i,
                     [&](const QuantizedSegment &s) { return s.kernelFormat() == weights_.segments[i].kernelFormat(); }))
      last = weights_.segments[i].kernelFormat();
  return int8Order(last);
}

void Projection::enableQ4KPrefill() noexcept {
  q4kCandidate_ = !rotation && !weights_.segments.empty() && inputSize && inputSize % 256 == 0 &&
                  std::ranges::all_of(weights_.segments, [this](const QuantizedSegment &s) {
                    return s.layout == QuantizedSegment::Layout::Planes && s.formatId == GGUF_FMT_Q4K &&
                           s.inputSize == inputSize;
                  });
  // The loader compacts an image whose Q4_K repeats one pair in every block
  // (QuantizedSegment::uniformQ4K), verified there. An image it left whole
  // (another tensor of it not uniform) is verified here. Reserved images
  // have no contents. Their shape still sizes the same arena as the live
  // image, even when the latter falls back to bf16.
  uniformQ4K_ = q4kCandidate_ && std::ranges::all_of(weights_.segments, [](const QuantizedSegment &s) {
    if (s.uniformQ4K) return true;
    const auto *bytes = static_cast<const uint8_t *>(s.meta.contents());
    return bytes && s.meta.sizeBytes() == uint64_t{s.outputSize} * (s.inputSize / 256) * 16 &&
           uniformQ4KHeaders({bytes, s.meta.sizeBytes()});
  });
}

std::optional<Projection> Projection::sideBySide(std::span<const Projection *const> projections) {
  // The fused dispatches run up to three segments (GgufDecodeFusedParams).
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
  // Every tensor is of the first one's format, and so of its walks where each has them.
  if (std::ranges::all_of(projections, [&](const Projection *p) {
        return p->glimmerFormats_ == first.glimmerFormats_ && p->uniformQ4K_ == first.uniformQ4K_ &&
               p->q4kCandidate_ == first.q4kCandidate_;
      }))
    result.takeInt8Walks(first);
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

// Every plane holds its rows in tiles of QUANT_TILE_ROWS rows, each tile's
// units in order, and float rows lie in row order, so the rows of whole tiles
// are one range of each plane.
Projection Projection::rows(const metal::MetalBackend &backend, std::initializer_list<RowRange> ranges) const {
  if (weights_.segments.size() != 1 || planeInputs_)
    throw std::invalid_argument("a view of rows takes a projection of one tensor, not a view of its inputs");
  const QuantizedSegment &tensor = weights_.segments.front();
  if (tensor.isTrellis()) throw std::invalid_argument("trellis rotations require complete projections");
  // Rows `range` of a plane of `rowBytes` bytes a row.
  const auto view = [&](const metal::MetalBuffer &plane, uint64_t rowBytes, RowRange range) {
    return rowBytes ? backend.view(plane, range.first * rowBytes, range.count * rowBytes) : metal::MetalBuffer{};
  };
  BlockWeights weights;
  // The tensor's update over each range's rows of B, on the tensor's A.
  ProjectionLora update = lora;
  update.segments.clear();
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
                                         view(tensor.meta, groups / format.meta_groups * tensor.metaBytes(), range));
      segment.uniformQ4K = tensor.uniformQ4K;
    }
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
  result.q4kCandidate_ = q4kCandidate_;
  result.uniformQ4K_ = uniformQ4K_;
  result.glimmerFormats_ = glimmerFormats_;
  result.lora = std::move(update);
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
  result.q4kCandidate_ = q4kCandidate_;
  result.uniformQ4K_ = uniformQ4K_;
  result.glimmerFormats_ = glimmerFormats_;
  return result;
}

// Table16 holds its sums per table tile (metal/abi/Gguf.h).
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
  // Gate/up runs as a gate pass into the gate scratch and an up-with-gate
  // pass, but in one pass (LinearConfig::oneGateUpPass).
  const bool needed = workload_.epilogue == LinearEpilogue::UpWithGate ||
                      (workload_.epilogue == LinearEpilogue::GateUp && !config_.oneGateUpPass);
  return needed ? uint64_t{storageRows()} * workload_.matrix.outputSize * 2 : 0;
}

LinearPlan::LinearPlan(LinearWorkload w, LinearConfig config, FloatOutput destination)
    : workload_(w), config_(config), destination_(destination) {
  validate(w);
  // The tiles' fp32 instances are of their plain projection.
  if (destination == FloatOutput::Float32 && w.epilogue != LinearEpilogue::None)
    throw std::invalid_argument("an fp32 destination takes a plain projection");
  // Kernel names follow the segment formats (LinearGguf.cpp).
  requireConfiguration();
}

LinearPlan::LinearPlan(LinearWorkload w, LinearConfig config, FloatOutput destination, uint32_t block)
    : workload_(w), config_(config), destination_(destination), rotated_(true), trellis_(true), block_(block) {
  validate(w);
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
  // The None and Residual plans share a tile; a gate/up pair of one format
  // counts both tensors' columns in one pass and may stage where they do not.
  // Past the decode tiles a pair runs as its tensors' own plans, and so does
  // a pair with a LoRA update (addSwiGlu):
  // its up plan, whose tile may stage where the pair's does not.
  if (shape.trellis)
    return trellisStorageRows(rows, trellisProjection(calibration_, {{shape.outputSize, shape.inputSize}, rows,
                                                                      LinearEpilogue::None},
                                                      shape.weightBits16)
                                            .tile == LinearTile::GgufPrefill);
  UnitFormats unit = unitFormats(shape);
  // Past the matrix tile's first row group a plan of other formats than the
  // shape names may run the prefill tile (prefillTakes).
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
    for (const bool fused : {false, true}) {
      unit.fused = fused;
      storage = std::max(
          storage, LinearPlan(w, selectProjection(calibration_, int8Activations_, step_, selected, unit)).storageRows());
    }
  }
  return storage;
}

uint32_t Linear::headStorageRows(uint32_t rows, ProjectionShape shape) const {
  const LinearWorkload w{{shape.outputSize, shape.inputSize}, rows, LinearEpilogue::None};
  const LinearConfig whole = shape.trellis
      ? trellisProjection(calibration_, w, shape.weightBits16)
      : selectProjection(calibration_, int8Activations_, step_, selectedWorkload(w, shape.planOutputs), unitFormats(shape));
  const uint32_t passRows = headPassRows(rows, whole.tile);
  uint32_t storage = 0;
  for (uint32_t first = 0; first < rows; first += passRows)
    storage = std::max(storage, first + storageRows(std::min(rows - first, passRows), shape));
  return storage;
}

LinearInput Linear::headInput(const Projection &head, uint32_t rows) const {
  const LinearPlan whole = plan(head, rows);
  return headPassRows(rows, whole.configuration().tile) == rows ? whole.input() : LinearInput::Plain;
}

PreparedInput Linear::addHead(metal::CommandGraph &graph, const metal::MetalBackend &backend, LinearBuffers buffers,
                              const Projection &head, uint32_t rows) const {
  const LinearPlan whole = plan(head, rows);
  const uint32_t passRows = headPassRows(rows, whole.configuration().tile);
  if (passRows == rows) return add(graph, std::move(buffers), head, whole);
  const uint64_t inputRow = uint64_t{head.inputSize} * sizeof(uint16_t),
                 outputRow = uint64_t{head.outputSize} * elementBytes(head.destination);
  for (uint32_t first = 0; first < rows; first += passRows) {
    const LinearPlan pass = plan(head, std::min(rows - first, passRows));
    add(graph,
        {.input = backend.view(buffers.input, first * inputRow, pass.storageRows() * inputRow),
         .output = backend.view(buffers.output, first * outputRow, pass.storageRows() * outputRow),
         .scratch = buffers.scratch},
        head, pass);
  }
  return {};
}

LinearPlan Linear::plan(LinearWorkload workload) const {
  validate(workload);
  return LinearPlan(workload, selectProjection(calibration_, int8Activations_, step_, workload, {}));
}
LinearPlan Linear::plan(LinearWorkload workload, LinearConfig config, FloatOutput destination) {
  return LinearPlan(workload, config, destination);
}
LinearPlan Linear::plan(LinearWorkload workload, LinearConfig config, const Projection &p) {
  return LinearPlan(workload, config, p.destination, p.rotation.block);
}
LinearPlan Linear::plan(LinearWorkload w, const Projection &p, const Projection *gate) const {
  validate(w);
  if (p.isTrellis())
    return LinearPlan(w, trellisProjection(calibration_, w, p.shape().weightBits16), p.destination, p.rotation.block);
  const LinearWorkload selected = selectedWorkload(w, p.planOutputs());
  validate(selected);
  const std::array<const Projection *, 2> projections{&p, gate};
  // A gate/up pair's 16-row tile follows its tensors' own formats.
  std::array<UnitFormats, 2> tensors{};
  const bool pair = w.epilogue == LinearEpilogue::GateUp && gate;
  if (pair) tensors = {unitFormats(std::span(&projections[0], 1)), unitFormats(std::span(&projections[1], 1))};
  LinearConfig selection =
      selectProjection(calibration_, int8Activations_, step_, selected, unitFormats(projections),
                       pair ? std::span<const UnitFormats>(tensors) : std::span<const UnitFormats>{});
  // A view of leading inputs runs on the prefill tiles alone (requireLeadingInputs).
  if (p.planeInputs() && selection.tile != LinearTile::GgufPrefillInt8) selection = {.tile = LinearTile::GgufPrefill};
  LinearPlan plan(w, selection, p.destination);
  plan.rotated_ = static_cast<bool>(p.rotation);
  if (const LinearConfig &config = plan.configuration(); taken_ && config.tile == LinearTile::GgufPrefillInt8)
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
  if (chunk.trellis_) return LinearPlan(w, chunk.configuration(), chunk.destination(), chunk.block_);
  LinearPlan part(w, chunk.configuration(), chunk.destination());
  part.rotated_ = chunk.rotated_;
  return part;
}

LinearScratchSize Linear::scratchSize(ProjectionShape shape, uint32_t rows) const {
  if (!rows || rows > SPLASH_PREFILL_TOKEN_BUDGET) throw std::invalid_argument("invalid linear scratch rows");
  if (shape.trellis) {
    // The rotated rows of `rows` rows on their plan's tile, as many as any fewer rows' (trellisStorageRows), and the
    // matrix tile's plans of up to a decode tile's rows (their split partials and counters), each epilogue its
    // destination takes.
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
            LinearPlan(w, trellisProjection(calibration_, w, shape.weightBits16), destination, shape.rotationBlock)
                .scratchSize());
      }
    return bound;
  }
  LinearScratchSize bound;
  // Split scratch and tables grow with the rows of the decode tiles, each
  // count of rows any tile the device may run it on, an updated pair's up
  // plan among them (storageRows), and past them with the rows of the int8
  // decode tiles, which keep the configuration of the staged tile's most rows
  // (decodeConfigurations), so that the most rows' plans hold any fewer's;
  // the prefill tiles never split (LinearGguf.cpp). The matrix tile's splits
  // change with its row groups (matrixSplits), so each count of them is bound
  // by the most rows it holds.
  const LinearMatrix matrix{shape.outputSize, shape.inputSize};
  const auto decodePlans = [&](uint32_t count) {
    for (const auto epilogue :
         {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp, LinearEpilogue::UpWithGate})
      if ((epilogue != LinearEpilogue::GateUp || count <= kMaximumDecodeTileRows) &&
          (epilogue != LinearEpilogue::UpWithGate || shape.loraValues))
        bound.include(ggufDecodeScratchSize({matrix, count, epilogue}, unitFormats(shape), shape.planOutputs));
  };
  const uint32_t decodeRows = std::max(kMaximumStagedRows, decodeTileRows(calibration_.projection, step_));
  for (uint32_t count = 1; count <= std::min(rows, decodeRows); ++count) decodePlans(count);
  if (calibration_.matmulLanes == MatmulLanes::Quads)
    for (uint32_t count = kMaximumStagedRows + kMatrixGroupRows; count < rows; count += kMatrixGroupRows)
      decodePlans(count);
  if (rows > decodeRows) decodePlans(rows);
  // A plan stores at most its tile's rows: the decode tiles' up to two staged
  // row groups' (decodeTileRows), the matrix tile's fragments and past its first
  // row group the prefill tiles' whole 32 rows, which hold the int8 decode
  // tiles' row groups of 32 and past 128 rows Apple9's staged ones.
  static_assert(prefillStorageRows(SPLASH_PREFILL_TOKEN_BUDGET) == SPLASH_PREFILL_TOKEN_BUDGET,
                "the prefill tiles cover the budget exactly");
  const uint32_t stagedRows = std::min(kMaximumStagedRows, decodeTileRows(calibration_.projection, step_)),
                 storage = std::max(rows <= stagedRows ? stagedStorageRows(rows, true) : 0,
                                    rows <= kMatrixGroupRows ? matrixStorageRows(rows) : prefillStorageRows(rows));
  if (shape.rotated) bound.rotated = rotatedBytes(shape.inputSize, storage);
  // Updated projections use the scratch in sequence, including gate and up.
  // An fp32 output already provides storage for the base projection's sums.
  if (shape.loraValues) {
    bound.loraDown = lora::rowsBytes(storage, shape.loraValues);
    if (!shape.float32Output) bound.loraRows = uint64_t{storage} * shape.outputSize * sizeof(float);
  }
  // The most rows' plan, whose codes and scales the int8 prefill tile holds
  // where it takes the shape's formats.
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
  // A gate/up plan runs its gate beside its up, and no other plan takes one: a gate and an up of one segment each,
  // which the tiles run as a gate pass into the gate scratch and an up pass over it, or in one pass. The matrix tile
  // would run an up of several segments a segment at a time over gate scratch no gate pass wrote, and a projection's
  // parts of three segments (Projection::segmentView) would each take the whole gate. No gate/up plan is on the int8
  // prefill tile, which has no gate pass (LinearPlan::requireConfiguration).
  if ((w.epilogue == LinearEpilogue::GateUp) != (gate != nullptr))
    throw std::invalid_argument("a gate/up plan takes a gate projection and no other plan does");
  if (gate && (p.blocks().segments.size() != 1 || gate->blocks().segments.size() != 1))
    throw std::invalid_argument("a gate/up pair takes single tensors, a gate and an up of one segment each");
  requireLeadingInputs(selected, p);
  if (gate) requireLeadingInputs(selected, *gate);
  const uint64_t rows = selected.storageRows();
  // An oQh plan reads its live rows: its rotation writes the rows the tile reads into the scratch.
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
  // An oQh plan's rotated rows are of their own size (trellisRotatedBytes, checked where they are written).
  if (p.rotation && !selected.trellis_) requireBytes(b.scratch.rotated, rotatedBytes(k, rows), "projection rotated input");
  addGguf(graph, b, p, selected, gate);
  // A rotated projection's plan prepares its table, if any, from the rotated
  // rows, which no other plan reads. The int8 prefill tile leaves its codes
  // and scales of the input in the table, for a next plan over the same rows.
  if (p.rotation) return {};
  if (selected.configuration().tile == LinearTile::GgufPrefillInt8)
    return {b.input, LinearInput::Int8, p.int8Order()};
  // Only quantized segments run the plan's tile: float segments alone leave
  // the scratch table as it was.
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  const bool tiled =
      std::any_of(segments.begin(), segments.end(), [](const QuantizedSegment &s) { return !s.isFloat(); });
  return tiled && selected.input() != LinearInput::Plain ? PreparedInput{b.input, selected.input()} : b.prepared;
}

PreparedInput Linear::add(metal::CommandGraph &graph, LinearBuffers b, const Projection &p,
                          const LinearPlan &selected, const Projection *gate) const {
  if (!p.lora && !(gate && gate->lora)) return addPlan(graph, std::move(b), p, selected, gate);
  if (gate) throw std::logic_error("updated gate and up projections require separate plans");
  // The plan's sums in fp32, into its fp32 destination or the scratch's rows, which lora_tile turns into the
  // plan's output: the update added, then the plan's epilogue, rounded once.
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
// A chunk's rows decide whether its plans run the pair as one, so that a plan
// of some of its rows computes them as the chunk's does.
bool Linear::pairs(const SwiGluProjections &ffn, uint32_t rows, uint32_t chunkRows) const {
  return (chunkRows ? chunkRows : rows) <= kMaximumDecodeTileRows && !ffn.gate->lora && !ffn.up->lora;
}

LinearInput Linear::swiGluInput(const SwiGluProjections &ffn, uint32_t rows, uint32_t chunkRows) const {
  if (pairs(ffn, rows, chunkRows)) return plan(*ffn.up, rows, LinearEpilogue::GateUp, ffn.gate, chunkRows).input();
  return plan(*ffn.gate, rows, LinearEpilogue::None, nullptr, chunkRows).input();
}

// The gate scratch of addGateUp over each rows: the pair's up to a decode
// tile's rows, past them the up-with-gate plan's, whose gate rows a plan of
// their own writes, on these plans' tiles. The shape names no formats, and a
// pair's tile follows its tensors' own (bf16Projection): the scratch holds the
// rows of any tile the device may run the plan on, as scratchSize bounds a
// plan's. A draft's pair of 8 rows, one lane's, stores 16 where it runs two
// passes on the 16-row tile (Apple10: Inkling-2-Mini's draft on 8 to 14 GPU
// cores, Ornith's on 16), which the shape's own plan never takes.
uint64_t Linear::gateUpWorkspace(ProjectionShape shape, uint32_t maximumRows) const {
  uint32_t storage = 0;
  // The fewest rows past which a plan may run the prefill tile.
  const uint32_t decodeTiles = calibration_.matmulLanes == MatmulLanes::Quads ? kMatrixGroupRows : kMaximumStagedRows;
  for (uint32_t rows = 1; rows <= maximumRows; ++rows) {
    const LinearEpilogue epilogue = rows <= kMaximumDecodeTileRows ? LinearEpilogue::GateUp : LinearEpilogue::UpWithGate;
    storage = std::max({storage, rows > decodeTiles ? prefillStorageRows(rows) : stagedStorageRows(rows, true),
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
