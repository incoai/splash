#pragma once

#include "metal/DeviceCapabilities.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/GgufInputs.h"
#include "metal/abi/Trellis.h"
#include "ops/KernelCalibration.hpp"
#include "ops/Weights.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <compare>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace splash::ops {

// The instance of kernel `name` that writes `destination`.
[[nodiscard]] inline std::string kernelInstance(std::string_view name, FloatOutput destination) {
  return std::string(name) + (destination == FloatOutput::Float32 ? "_f32" : "");
}
// Simdgroup multiplies in fp32; NeuralAccelerator multiplies a bf16 weight itself, or three bf16 parts that sum to it
// exactly. Both round only in the fp32 accumulation.
enum class FloatTile : uint8_t { Simdgroup, NeuralAccelerator };
[[nodiscard]] constexpr bool floatAcceleratorRuns(uint32_t rows, uint32_t inputSize) noexcept {
  return rows >= GGUF_FRAGMENT_ROWS && inputSize % GGUF_FLOAT_NA_STEP == 0;
}
// `rowsFirst` lays the grid's row tiles on x; the bits written are the same either way.
struct FloatPlan final {
  FloatTile tile = FloatTile::Simdgroup;
  bool rowsFirst = false;
  bool operator==(const FloatPlan &) const = default;
};
// out[r][outOffset + n] = sum_k input[r][k] W[n][k] for r < `rows`, into rows of `outStride` columns.
void addGgufFloat(metal::CommandGraph &graph, metal::MetalBuffer input, const QuantizedSegment &weights,
                  metal::MetalBuffer output, uint32_t rows, uint32_t outStride, uint32_t outOffset,
                  FloatOutput type, FloatPlan plan);
// One of several float projections of one input.
struct FloatProjection final {
  const QuantizedSegment *weights = nullptr;
  metal::MetalBuffer output;
  uint32_t outStride = 0;
  uint32_t outOffset = 0;
  FloatPlan plan{};
};
// Consecutive projections of one value type and plan share a dispatch, up to GGUF_FLOAT_PROJECTIONS of them.
void addGgufFloat(metal::CommandGraph &graph, metal::MetalBuffer input, std::span<const FloatProjection> projections,
                  uint32_t rows, FloatOutput type);
// Two projections of BF16 rows into fp32 on the Simdgroup tile in one dispatch, each of `rows` rows of its own input,
// whose outputs are those of their own dispatches: DeepSeek-V4.1's indexer's head weights and queries. Neither may read
// what the other writes. False, and no graph node added, where either is of another format or tile.
[[nodiscard]] bool addGgufFloatPair(metal::CommandGraph &graph, const std::array<metal::MetalBuffer,
                                    GGUF_INPUTS> &inputs,
                                    const std::array<FloatProjection, GGUF_INPUTS> &projections, uint32_t rows);

struct LinearMatrix final {
  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  auto operator<=>(const LinearMatrix &) const = default;
};

// Throws unless the segment's planes hold every tile of its weights. `planeInputs` is the row width of the planes
// where the segment is a view of their leading inputs; 0 for its own inputSize.
void requireSegmentPlanes(const QuantizedSegment &segment, std::string_view what, uint32_t planeInputs = 0);

// What a plan does with its sums v beside storing them.
enum class LinearEpilogue : uint8_t {
  None,
  Residual,    // adds the residual rows
  GateUp,      // silu(gate) * up in one plan, of up to kMaximumDecodeTileRows rows but on the int8 prefill tile
  UpWithGate,  // the up plan of a pair in two plans, which applies silu(gate); not on the column tile
  HyperLow,    // silu(v / HYPER_CONNECTION_MAXIMUM_STREAMS)
  HyperMix,    // gates the residual streams by sigmoid(v) and writes their mean
  ClampedSquare  // relu(16 tanh(v / 16))^2
};
enum class LinearTile : uint8_t {
  GgufStaged,       // dequantizes the weights into threadgroup memory: Apple9's fragments, or int8 matmuls; optional K splits
  GgufPrefill,      // the same for bf16 matmuls of any rows, in row groups of 48 and 32; unsplit
  GgufRegister,     // bf16 8x8 matrix operations over an activation table, up to kMaximumRegisterRows
  GgufPrefillInt8,  // int8 activations against the weights' exact codes; not exact, K splits in one threadgroup
  GgufColumn,       // at most GGUF_COLUMN_ROWS rows as a GEMV in registers
  GgufMatrix,       // matmul2d on 16-row fragments from registers, on the column tile's grid
  GgufMatrixInt8    // the same of GgufPrefillInt8's codes, for up to kMatrixGroupRows rows
};
// The most rows of one decode tile, and of a staged plan in bf16.
inline constexpr uint32_t kMaximumDecodeTileRows = GGUF_ROW_GROUP_ROWS;
inline constexpr uint32_t kMaximumStagedRows = 192;
// Every partition must start on an even step: on Apple9 one on an odd step computes wrong columns under validation.
[[nodiscard]] constexpr bool stagedTakesSplits(uint32_t k, uint32_t splits) noexcept {
  return splits == 1 || k / GGUF_STAGED_STEP % (2 * splits) == 0;
}
// The Table16 tiles that hold `rows` rows.
[[nodiscard]] constexpr uint32_t tableTiles(uint32_t rows) noexcept {
  return (rows + GGUF_TABLE16_ROWS - 1) / GGUF_TABLE16_ROWS;
}
inline constexpr uint32_t kMaximumRegisterRows = kRegisterTableTiles * GGUF_TABLE16_ROWS;
// One group of one or two fragments, or groups of two walked beside each column tile. No row's bits depend on them.
inline constexpr uint32_t kMatrixGroupRows = 2 * GGUF_FRAGMENT_ROWS;
struct MatrixRowGroups final {
  uint32_t groups;
  uint32_t rows;   // of one group
};
[[nodiscard]] constexpr MatrixRowGroups matrixRowGroups(uint32_t rows) noexcept {
  if (rows <= GGUF_FRAGMENT_ROWS) return {1, GGUF_FRAGMENT_ROWS};
  return {(rows + kMatrixGroupRows - 1) / kMatrixGroupRows, kMatrixGroupRows};
}
[[nodiscard]] constexpr uint32_t matrixStorageRows(uint32_t rows) noexcept {
  return (rows + GGUF_FRAGMENT_ROWS - 1) / GGUF_FRAGMENT_ROWS * GGUF_FRAGMENT_ROWS;
}
// The row groups walked side by side; 0 for all. More than half the cores would stream the rows from memory again.
[[nodiscard]] constexpr uint32_t matrixWalkGroups(const MatrixLaw &law, uint32_t rows, uint32_t k, uint32_t cores) noexcept {
  if (2 * matrixRowGroups(rows).groups > cores) return 4;
  return matrixStorageRows(rows) % kMatrixGroupRows && rows > kMatrixGroupRows && k >= law.pairedTailFromInputs ? 2 : 0;
}
// An oQh tile reads whole fragments and no more, so a plan must store the rows that fill them.
[[nodiscard]] constexpr uint32_t trellisStorageRows(uint32_t rows, bool prefill) noexcept {
  const uint32_t step = prefill ? TRELLIS_PREFILL_ROWS / 2 : GGUF_FRAGMENT_ROWS;
  return (rows + step - 1) / step * step;
}
// The rows that name an oQh plan's kernel; 0 on the prefill tile. `staged` where the strips stage their weights.
// They must change only at rows where a kernel class of decode steps starts, as the start creates kernels by class.
[[nodiscard]] constexpr uint32_t trellisKernelRows(uint32_t rows, bool staged) noexcept {
  if (rows > kMaximumDecodeTileRows) return 0;
  if (!staged) return matrixStorageRows(rows);
  return rows <= GGUF_COLUMN_ROWS ? GGUF_COLUMN_ROWS : (rows + TRELLIS_LAST_ROWS - 1) / TRELLIS_LAST_ROWS * TRELLIS_LAST_ROWS;
}
// A one-pass gate/up pair's simdgroup holds both tensors' sums of every row in registers.
inline constexpr uint32_t kMaximumPairRows = GGUF_FRAGMENT_ROWS;
// The int8 decode tiles' simdgroups hold two sums of every row; longer plans run row groups.
inline constexpr uint32_t kMaximumInt8Rows = 32;
// The row groups of one staged dispatch, all of one height: groups of mixed heights would compute fewer rows but need
// more pipelines at start. Of whole 8 rows, those that compute the fewest, then count least, then are fewest.
inline constexpr uint32_t kFewestStagedGroupRows = 24;
struct StagedRowGroups final {
  uint32_t rows = 0, groups = 0;
  // As the split laws count them: a group of 64 rows as two of 32, or its partials would outgrow theirs.
  uint32_t counted = groups;
};
[[nodiscard]] constexpr StagedRowGroups stagedRowGroups(uint32_t rows) noexcept {
  StagedRowGroups fewest;
  for (uint32_t groups = (rows + kMaximumDecodeTileRows - 1) / kMaximumDecodeTileRows;; ++groups) {
    const uint32_t height = ((rows + groups - 1) / groups + 7) / 8 * 8,
                   counted = height == kMaximumDecodeTileRows ? 2 * groups : groups;
    if (fewest.groups && height < kFewestStagedGroupRows) return fewest;
    if (!fewest.groups || std::pair(height * groups, counted) < std::pair(fewest.rows * fewest.groups, fewest.counted))
      fewest = {height, groups, counted};
  }
}
[[nodiscard]] constexpr uint32_t stagedTileRows(uint32_t rows) noexcept {
  const StagedRowGroups groups = stagedRowGroups(rows);
  return groups.rows * groups.groups;
}
// The int8 tiles are 16 or 32 rows high; past one decode tile's rows they store whole groups of 32.
[[nodiscard]] constexpr uint32_t int8StorageRows(uint32_t rows) noexcept {
  const uint32_t step = rows > kMaximumDecodeTileRows ? kMaximumInt8Rows : GGUF_FRAGMENT_ROWS;
  return (rows + step - 1) / step * step;
}
// Groups of 32 rows, or of 16 where 32 do not divide the stored rows.
struct Int8RowGroups final {
  uint32_t rows = 0, groups = 0;
};
[[nodiscard]] constexpr Int8RowGroups int8RowGroups(uint32_t storageRows) noexcept {
  const uint32_t rows = storageRows <= kMaximumInt8Rows ? storageRows : storageRows % kMaximumInt8Rows ? 16 : kMaximumInt8Rows;
  return {rows, storageRows / rows};
}
// Whole 32 rows, which hold the row groups of the bf16 tile and the row tiles of the int8 one.
static_assert(GGUF_PREFILL_SHORT_ROWS == GGUF_PREFILL_INT8_ROWS && 2 * GGUF_PREFILL_GROUP_ROWS == 3 * GGUF_PREFILL_SHORT_ROWS,
              "row groups of 48 and 32 rows end within whole 32");
[[nodiscard]] constexpr uint32_t prefillStorageRows(uint32_t rows) noexcept {
  return (rows + GGUF_PREFILL_SHORT_ROWS - 1) / GGUF_PREFILL_SHORT_ROWS * GGUF_PREFILL_SHORT_ROWS;
}
static_assert([] {
                for (uint32_t rows = 1; rows <= kMaximumStagedRows; ++rows)
                  if (stagedTileRows(rows) > int8StorageRows(rows)) return false;
                return true;
              }(),
              "a bound on the int8 tiles' rows holds a staged plan's of whole 8");
// The most rows any tile stores for a plan of `rows` rows.
[[nodiscard]] constexpr uint32_t mostStorageRows(uint32_t rows) noexcept {
  return rows <= kMatrixGroupRows ? matrixStorageRows(rows) : prefillStorageRows(rows);
}
// Where the prefill tile takes unsplit plans from the staged row groups: past two of them, where it stores no more rows.
[[nodiscard]] constexpr bool unsplitLeavesRowGroups(uint32_t rows) noexcept {
  return rows > 2 * kMaximumDecodeTileRows && prefillStorageRows(rows) <= stagedTileRows(rows);
}

// Rows past `rows` up to the plan's storage rows are padding, which tiles may compute and no reader reads.
struct LinearWorkload final {
  LinearMatrix matrix;
  uint32_t rows = 0;
  LinearEpilogue epilogue = LinearEpilogue::None;
  auto operator<=>(const LinearWorkload &) const = default;
};

struct LinearConfig final {
  LinearTile tile = LinearTile::GgufStaged;
  // K partitions, a power of two; always 1 on GgufPrefill.
  uint32_t splits = 1;
  static constexpr uint32_t kMaximumSplits = 16;
  // Gate and up in one dispatch: with decodeInt8, and always on GgufColumn.
  bool oneGateUpPass = false;
  // GgufStaged of rotated PQ2_0 segments in int8 activations, with one scale per row and rotation block.
  bool decodeInt8 = false;
  [[nodiscard]] constexpr bool validSplits() const noexcept {
    return splits && splits <= kMaximumSplits && !(splits & (splits - 1));
  }
  bool operator==(const LinearConfig &) const = default;
};

// Never share it between concurrent command streams. The counters start at zero, as each split dispatch leaves them.
struct LinearScratch final {
  // The register tile's table and its sums, or the int8 prefill tile's codes and scales.
  metal::MetalBuffer input;
  metal::MetalBuffer sums;
  metal::MetalBuffer partials;
  metal::MetalBuffer counters;
  // The rotated rows of a projection with an InputRotation or of an oQh one, with what its tile needs beside them.
  metal::MetalBuffer rotated{};
  // An updated projection's t = A x and base sums before the epilogue.
  metal::MetalBuffer loraDown{};
  metal::MetalBuffer loraRows{};
};
// down(silu(gate x) * up x)
struct SwiGluProjections final {
  const Projection *gate = nullptr;
  const Projection *up = nullptr;
  const Projection *down = nullptr;
};
// `normalized` holds the FFN's input rows.
struct PrefillFfnBuffers final {
  metal::MetalBuffer normalized, gateScratch, intermediate;
  LinearScratch scratch;
};
struct LinearScratchSize final {
  uint64_t input = 0, sums = 0, partials = 0, counters = 0, rotated = 0, loraDown = 0, loraRows = 0;
  LinearScratchSize &include(const LinearScratchSize &other) noexcept {
    input = std::max(input, other.input);
    sums = std::max(sums, other.sums);
    partials = std::max(partials, other.partials);
    counters = std::max(counters, other.counters);
    rotated = std::max(rotated, other.rotated);
    loraDown = std::max(loraDown, other.loraDown);
    loraRows = std::max(loraRows, other.loraRows);
    return *this;
  }
  bool operator==(const LinearScratchSize &) const = default;
};

// The layout in which a plan reads its activations. A producer can emit a table beside its ordinary output.
enum class LinearInput : uint8_t {
  Plain,    // bf16 [rows][K]
  Table16,  // the register tile's table, sums per 16 and 32 inputs
  Int8,     // int8 codes, scales per row and 64 inputs
  Int8ByRow,      // the same with a row's scales side by side, then what mins multiply
  // int8 codes by tiles of 32 rows, scales per row and as many inputs as the value says: with terms for 32, for 64 with
  // the codes' sums.
  Int8Tiles = 32,
  Int8Tiles64 = 64,
};
// How the int8 prefill tile of a segment's kernel format reads its rows.
[[nodiscard]] LinearInput int8PrefillInput(uint32_t kernelFormat);
// Quantizes bf16 rows into an Int8 layout; `storageRows` are the rows the codes and scales hold, whole 32 by row tiles.
void addGgufPrefillInt8Quantize(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                const metal::MetalBuffer &codes, const metal::MetalBuffer &scales, uint32_t inputSize,
                                uint32_t rows, uint32_t storageRows, LinearInput layout);
[[nodiscard]] constexpr uint64_t tableBytes(uint32_t width, uint64_t rows) noexcept {
  return uint64_t{width} * rows * 2;
}
[[nodiscard]] uint64_t tableSumsBytes(LinearInput layout, uint32_t width, uint64_t rows) noexcept;
// Throws unless `scratch` holds the table, whose padding rows no producer writes.
void requireTableScratch(const LinearScratch &scratch, LinearInput layout, uint32_t width, uint32_t rows);
// The kernel name suffix of a producer that writes `layout`; empty for Plain.
[[nodiscard]] const char *tableSuffix(LinearInput layout) noexcept;
// What the scratch table holds: `source` in `layout`, nothing for Plain. Producers return it, consumers take it.
struct PreparedInput final {
  metal::MetalBuffer source;
  LinearInput layout = LinearInput::Plain;
};

class LinearPlan final {
public:
  [[nodiscard]] LinearWorkload workload() const noexcept { return workload_; }
  [[nodiscard]] LinearConfig configuration() const noexcept { return config_; }
  [[nodiscard]] FloatOutput destination() const noexcept { return destination_; }
  [[nodiscard]] uint32_t storageRows() const noexcept;
  [[nodiscard]] uint32_t rowGroups() const noexcept;
  [[nodiscard]] uint32_t stagedColumns() const noexcept;
  // The layout this plan's producer must write: plain for a rotated projection, which prepares its own table.
  [[nodiscard]] LinearInput input() const noexcept;
  // The int8 rows a prompt's producer may write in place of bf16 ones: Plain where anything else reads those.
  [[nodiscard]] LinearInput int8Input() const noexcept { return int8Input_; }
  [[nodiscard]] LinearScratchSize scratchSize() const noexcept;
  [[nodiscard]] uint64_t gateScratchBytes() const noexcept;
  // The same plan without its epilogue, whose sums a LoRA update is added to.
  [[nodiscard]] LinearPlan sums() const;

private:
  friend class Linear;
  // `block`: an oQh projection's, rotated in blocks of as many inputs.
  LinearPlan(LinearWorkload workload, LinearConfig config, FloatOutput destination = FloatOutput::BFloat16,
             uint32_t block = 0);
  void requireConfiguration() const;
  LinearWorkload workload_;
  LinearConfig config_;
  FloatOutput destination_;
  // The plan multiplies the rotated input.
  bool rotated_ = false;
  // The projection is oQh, rotated in blocks of block_ inputs.
  bool trellis_ = false;
  uint32_t block_ = 0;
  LinearInput int8Input_ = LinearInput::Plain;
};

// An oQh plan's rotated scratch: the bf16 rows, for an fp32 destination their low parts (rotated value less its bf16),
// then, 16-byte aligned, each row's float sums of its k / block blocks.
[[nodiscard]] constexpr uint64_t trellisLowOffset(uint64_t rows, uint32_t k, uint32_t elementBytes) noexcept {
  return elementBytes == 4 ? rows * k * 2 : 0;
}
[[nodiscard]] constexpr uint64_t trellisSumsOffset(uint64_t rows, uint32_t k, uint32_t elementBytes) noexcept {
  return (rows * k * elementBytes + 15) / 16 * 16;
}
[[nodiscard]] constexpr uint64_t trellisRotatedBytes(uint64_t rows, uint32_t k, uint32_t block,
                                                     uint32_t elementBytes) noexcept {
  return trellisSumsOffset(rows, k, elementBytes) + rows * (k / block) * sizeof(float);
}

// The plan defines which fields it uses.
struct LinearBuffers final {
  metal::MetalBuffer input;
  metal::MetalBuffer output;
  metal::MetalBuffer residual;
  metal::MetalBuffer gateScratch;
  LinearScratch scratch{};
  // A plan that reads a table prepares one unless this describes its input.
  PreparedInput prepared{};
};

// A selection among each row's `most` greatest logits of a head's first `tokens`.
struct HeadRanks final {
  metal::MetalBuffer rows;  // GgufRankedRow [rows]
  uint32_t most = 0;
  uint32_t tokens = 0;
};

// EveryStep, for a target trained with int8 inputs, rounds those of its projections at any rows, no attention queries.
enum class Int8Activations : uint8_t { Off, On, EveryStep };
enum class StepKind : uint8_t { Prefill, Decode };

struct UnitFormats;

// The int8 paths that a runtime's plans have selected so far, for its status.
struct Int8PathsTaken final {
  std::atomic<bool> prefillTile{false}, prefillDecodeTiles{false}, decodeTiles{false}, everyStep{false};
  // Loads first, so that repeated marks do not write.
  static void mark(std::atomic<bool> &path) noexcept {
    if (!path.load(std::memory_order_relaxed)) path.store(true, std::memory_order_relaxed);
  }
};

// The records of the kernels with their shapes in their code (FixedShapes.hpp).
class FixedShapes;

// How a projection's outputs turn (Linear::addProjectionTurned): its rows are vectors of `width` values, and of each
// the last `pairs` pairs of values turn by the row's position (u32 [rows]) times the pair's frequency (fp32 [pairs]),
// as LatentRotation::addQuery turns them.
struct QueryTurn final {
  metal::MetalBuffer frequencies, positions;
  uint32_t width = 0, pairs = 0;
};

// Plans and dispatches projections for one device, precision choice and kind of step.
class Linear final {
public:
  // `taken` records the int8 paths its plans select.
  explicit Linear(const DeviceCapabilities &device, Int8Activations int8Activations, StepKind step,
                  std::shared_ptr<Int8PathsTaken> taken = {}) noexcept;
  [[nodiscard]] const KernelCalibration &calibration() const noexcept { return calibration_; }
  [[nodiscard]] Int8Activations int8Activations() const noexcept { return int8Activations_; }

  [[nodiscard]] LinearPlan plan(LinearWorkload workload) const;
  // A gate/up plan also runs `gate`. Tensors side by side take the configuration of one of them.
  [[nodiscard]] LinearPlan plan(LinearWorkload workload, const Projection &projection,
                                const Projection *gate = nullptr) const;
  // Rows of a chunk of `chunkRows` (0: `rows`) take the chunk's configuration, so each row computes as in the chunk.
  [[nodiscard]] LinearPlan plan(const Projection &projection, uint32_t rows,
                                LinearEpilogue epilogue = LinearEpilogue::None, const Projection *gate = nullptr,
                                uint32_t chunkRows = 0) const;
  // Use one matrix dispatch when every group has the same unmodified plan. On a mismatch no graph nodes are added.
  [[nodiscard]] bool addGroupedOutput(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                      std::span<const Projection> groups, const metal::MetalBuffer &output,
                                      uint32_t rows, const LinearScratch &scratch, uint32_t planRows = 0) const;
  // Two projections of the same input rows in one dispatch, each on its own plan at `rows` rows of a chunk of
  // `planRows` (0: `rows`), whose bits it computes: DeepSeek-V4.1's kv and first query projection. False, and no graph
  // node added, where either has no plain unmodified matrix plan of one fragment or the rows are more than a decode
  // lane's (addProjection then runs each).
  [[nodiscard]] bool addInputs(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                               std::array<const Projection *, GGUF_INPUTS> projections,
                               const std::array<metal::MetalBuffer, GGUF_INPUTS> &outputs, uint32_t rows,
                               uint32_t planRows = 0) const;
  // The matrix of a projection whose dispatch at `rows` rows of a chunk of `planRows` (0: `rows`) would be a
  // gguf_matrix_a_m16 of whole K, for a kernel that computes its tiles beside other work (ops::LatentIndexLists); none
  // where its plan is another. The dispatch then needs specializeMatrix.
  struct MatrixTile final {
    metal::MetalBuffer plane0, plane1, meta;
    GgufColumnParams params{};
  };
  [[nodiscard]] std::optional<MatrixTile> matrixTile(const Projection &projection, const metal::MetalBuffer &input,
                                                     const metal::MetalBuffer &output, uint32_t rows,
                                                     uint32_t planRows = 0) const;
  static void specializeMatrix(metal::CommandGraph &graph, const GgufColumnParams &params);
  // addProjection's bits for one live row of a plan of `planRows` (0: one row), from a kernel with the matrix's sizes
  // in its code (gguf_matrix_a_fixed_*). False, and no graph node added, for any other rows, sizes or plan.
  [[nodiscard]] bool addProjectionFixed(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                        const Projection &projection, const metal::MetalBuffer &output, uint32_t rows,
                                        uint32_t planRows = 0) const;
  // addGroupedOutput's bits where its plan is DeepSeek-V4.1's, Q5_K matrices in four K partitions, from a threadgroup
  // a column tile, which walks the tile's partitions itself (kernels/decode/linear_gguf_output8.metal). Only the tiles
  // of which some cores would get one more than others are split as in addGroupedOutput, and meet in the scratch's
  // partials and counters. False, and no graph node added, for any other plan, which addGroupedOutput then runs.
  // `fixed` runs one live row by the kernel
  // with the parameters in its code, other rows as ever.
  [[nodiscard]] bool addGroupedOutputFold(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                          std::span<const Projection> groups, const metal::MetalBuffer &output,
                                          uint32_t rows, const LinearScratch &scratch, uint32_t planRows = 0,
                                          bool fixed = false) const;
  // addProjection's bits and then LatentRotation::addQuery's over its output, of `rows` live rows of a plan of
  // `planRows` (0: `rows`), in one dispatch whose threadgroups turn their columns before they store them:
  // DeepSeek-V4.1's second query projection (kernels/decode/linear_gguf_query_turned.metal). False, and no graph node
  // added, where the plan is not a plain unmodified matrix plan of one fragment, a head or its turned columns are not
  // whole column tiles, or a buffer is short; the caller then adds the two. With `fixed`, one live row of the model's
  // sizes runs the same by
  // gguf_matrix_query_turned_fixed, which has them in its code.
  [[nodiscard]] bool addProjectionTurned(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                         const Projection &projection, const metal::MetalBuffer &output,
                                         const QueryTurn &turn, uint32_t rows, const LinearScratch &scratch,
                                         uint32_t planRows = 0, FixedShapes *fixed = nullptr) const;
  // The rows a step of `rows` rows must bind: the most any of its plans for the shape stores.
  [[nodiscard]] uint32_t storageRows(uint32_t rows, ProjectionShape shape) const;
  // The gate scratch of any gate/up of up to `maximumRows` rows: one buffer for the whole command, not one a lane.
  [[nodiscard]] uint64_t gateUpWorkspace(ProjectionShape shape, uint32_t maximumRows) const;
  // Covers every plan of up to `rows` rows on every tile the device may run the shape on.
  [[nodiscard]] LinearScratchSize scratchSize(ProjectionShape shape, uint32_t rows) const;
  [[nodiscard]] FloatPlan floatPlan(uint32_t rows, const QuantizedSegment &segment) const noexcept;
  // The plan of `config`, whether or not the device's policy picks it.
  [[nodiscard]] static LinearPlan plan(LinearWorkload workload, LinearConfig config,
                                       FloatOutput destination);
  [[nodiscard]] static LinearPlan plan(LinearWorkload workload, LinearConfig config, const Projection &projection);
  // Whether a plain plan can take the HyperLow epilogue, which is planned like it and so keeps the bits of its sums.
  [[nodiscard]] static bool takesHyperLow(const LinearPlan &plan, const Projection &projection) noexcept;
  // The same for HyperMix, which also needs one quantized segment of whole rows and whole 64-column tiles a stream.
  [[nodiscard]] static bool takesHyperMix(const LinearPlan &plan, const Projection &projection) noexcept;
  // Empty where no tile takes the fused epilogue, so that the mix needs a dispatch of its own.
  [[nodiscard]] std::optional<LinearPlan> hyperMixPlan(const Projection &up, uint32_t rows) const;
  // Returns what the scratch table holds afterwards. A LoRA update is added to the base plan's fp32 sums before the
  // epilogue, so the result rounds once. Only a gate/up plan takes `gate`.
  PreparedInput add(metal::CommandGraph &graph, LinearBuffers buffers,
                    const Projection &projection, const LinearPlan &plan,
                    const Projection *gate = nullptr) const;
  // Logits that at or above a row's final floor, its `most` greatest among them, are the bits of the whole codes on the
  // matrix tile, and elsewhere only lie below it. Takes a head that ranks (Projection::ranks) and plain input.
  void addRankedHead(metal::CommandGraph &graph, const LinearBuffers &buffers, const Projection &head, uint32_t rows,
                     const HeadRanks &ranks) const;

  void addProjection(metal::CommandGraph &graph, metal::MetalBuffer input, const Projection &projection,
                     metal::MetalBuffer output, uint32_t rows, LinearScratch scratch = {},
                     uint32_t chunkRows = 0) const;
  void addResidualProjection(metal::CommandGraph &graph, metal::MetalBuffer input, const Projection &projection,
                             metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t rows,
                             LinearScratch scratch, uint32_t chunkRows = 0) const;
  // intermediate = silu(gate x) * up x. `normalized` describes how the producer wrote the input of the first plan.
  void addGateUp(metal::CommandGraph &graph, const SwiGluProjections &ffn, const PrefillFfnBuffers &buffers,
                 uint32_t rows, uint32_t chunkRows = 0, PreparedInput normalized = {}) const;
  // output = residual + down(silu(gate x) * up x)
  void addSwiGlu(metal::CommandGraph &graph, const SwiGluProjections &ffn, const PrefillFfnBuffers &buffers,
                 metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t rows, uint32_t chunkRows = 0,
                 PreparedInput normalized = {}) const;
  // The layout the producer of the normalized rows must write.
  [[nodiscard]] LinearInput swiGluInput(const SwiGluProjections &ffn, uint32_t rows, uint32_t chunkRows = 0) const;

private:
  PreparedInput addPlan(metal::CommandGraph &graph, LinearBuffers buffers, const Projection &projection,
                        const LinearPlan &plan, const Projection *gate) const;
  [[nodiscard]] bool pairs(const SwiGluProjections &ffn, uint32_t rows, uint32_t chunkRows) const;
  // One partition reads neither buffer, so it binds the output in their place.
  [[nodiscard]] static std::array<metal::MetalBuffer, 2> splitScratch(const LinearBuffers &buffers,
                                                                      uint32_t splits);
  // Covers every tile a decode plan of the workload may take; `planOutputs` is the columns of one tensor side by side.
  [[nodiscard]] LinearScratchSize ggufDecodeScratchSize(LinearWorkload workload, const UnitFormats &unit,
                                                        uint32_t planOutputs) const;
  // Returns what the scratch table holds of the input: nothing where the projection rotated it.
  PreparedInput addGguf(metal::CommandGraph &graph, const LinearBuffers &buffers, const Projection &projection,
                        const LinearPlan &plan, const Projection *gate) const;
  void addGgufStaged(metal::CommandGraph &graph, const LinearBuffers &buffers,
                     const Projection &projection, const LinearPlan &plan,
                     const Projection *gate) const;
  void addGgufPrefill(metal::CommandGraph &graph, const LinearBuffers &buffers,
                      const Projection &projection, const LinearPlan &plan, const Projection *gate) const;
  // Returns the activations it leaves in the scratch table.
  LinearInput addGgufInt8(metal::CommandGraph &graph, const LinearBuffers &buffers, const Projection &projection,
                          const LinearPlan &plan, const Projection *gate) const;
  void addGgufRegister(metal::CommandGraph &graph, const LinearBuffers &buffers,
                       const Projection &projection, const LinearPlan &plan,
                       const Projection *gate) const;
  void addGgufColumn(metal::CommandGraph &graph, const LinearBuffers &buffers, const Projection &projection,
                     const LinearPlan &plan, const Projection *gate) const;
  // `buffers.input` holds the rotated rows and their block sums.
  void addTrellis(metal::CommandGraph &graph, const LinearBuffers &buffers, const Projection &projection,
                  const LinearPlan &plan) const;
  void addGgufMatrix(metal::CommandGraph &graph, const LinearBuffers &buffers, const Projection &projection,
                     const LinearPlan &plan, const Projection *gate) const;
  void addGgufFloatSegments(metal::CommandGraph &graph, const LinearBuffers &buffers,
                            const Projection &projection, const LinearPlan &plan) const;
  KernelCalibration calibration_;
  Int8Activations int8Activations_;
  StepKind step_;
  std::shared_ptr<Int8PathsTaken> taken_;
};

} // namespace splash::ops
