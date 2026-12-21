#pragma once

#include "metal/DeviceCapabilities.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/Trellis.h"
#include "ops/KernelCalibration.hpp"
#include "ops/Weights.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <compare>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace splash::ops {

// The instance of kernel `name` that writes `destination`: a plain decode
// kernel's fp32 instance is "<name>_f32".
[[nodiscard]] inline std::string kernelInstance(std::string_view name, FloatOutput destination) {
  return std::string(name) + (destination == FloatOutput::Float32 ? "_f32" : "");
}
// The tile of a float projection (kernels/shared/gguf_float.metal): fp32
// simdgroup MMA on the weights as stored, or the neural accelerator's bf16
// matmul on each weight's three bf16 parts, which sum to it exactly. Both
// round only in fp32 accumulation.
enum class FloatTile : uint8_t { Simdgroup, NeuralAccelerator };
// Whether the accelerator tile runs `rows` rows of `inputSize` inputs: a
// fragment's rows at least, in K steps of GGUF_FLOAT_NA_STEP inputs
// (metal/abi/Gguf.h).
[[nodiscard]] constexpr bool floatAcceleratorRuns(uint32_t rows, uint32_t inputSize) noexcept {
  return rows >= GGUF_FRAGMENT_ROWS && inputSize % GGUF_FLOAT_NA_STEP == 0;
}
// How a float projection runs: its tile, and whether its grid lies with its
// row tiles on x, which writes the same bits either way. A device's is
// Linear::floatPlan's (selectFloatPlan, KernelSelection.cpp).
struct FloatPlan final {
  FloatTile tile = FloatTile::Simdgroup;
  bool rowsFirst = false;
  bool operator==(const FloatPlan &) const = default;
};
// out[r][outOffset + n] = sum_k input[r][k] W[n][k] for rows r < `rows` of a
// float segment, into a destination of `outStride` columns, as `plan` runs it
// (LinearGguf.cpp).
void addGgufFloat(metal::CommandGraph &graph, metal::MetalBuffer input, const QuantizedSegment &weights,
                  metal::MetalBuffer output, uint32_t rows, uint32_t outStride, uint32_t outOffset,
                  FloatOutput type, FloatPlan plan);
// One of several float projections of an input, each into its own
// destination as its own plan runs it, as the QSA indexer projects its query
// and key.
struct FloatProjection final {
  const QuantizedSegment *weights = nullptr;
  metal::MetalBuffer output;
  uint32_t outStride = 0;
  uint32_t outOffset = 0;
  FloatPlan plan{};
};
// The projections of `rows` rows of one input, each dispatch running up to
// GGUF_FLOAT_PROJECTIONS (metal/abi/Gguf.h) consecutive ones of one value
// type and plan, so that each one's outputs are those of its own dispatch.
void addGgufFloat(metal::CommandGraph &graph, metal::MetalBuffer input, std::span<const FloatProjection> projections,
                  uint32_t rows, FloatOutput type);
// The int8 prefill tile's input (gguf_prefill_int8_quantize): `rows` bf16
// rows of `inputSize` as int8 activations (LinearInput::Int8), their scales
// at row stride `scaleStride` (gguf_prefill_int8_scale_bytes), in `order`.
void addGgufPrefillInt8Quantize(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                const metal::MetalBuffer &codes, const metal::MetalBuffer &scales, uint32_t inputSize,
                                uint32_t rows, uint32_t scaleStride, Int8Order order = Int8Order::Stock);

struct LinearMatrix final {
  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  auto operator<=>(const LinearMatrix &) const = default;
};

// Throws unless the planes of the quantized `segment` hold every tile of its
// outputSize x inputSize weights (metal/abi/QuantFormat.h), naming them
// "<what> plane0", "<what> plane1" and "<what> meta": in rows of
// `planeInputs` inputs, of which it is a view of the leading ones
// (Projection::leadingInputs), or of its inputSize when that is 0.
void requireSegmentPlanes(const QuantizedSegment &segment, std::string_view what, uint32_t planeInputs = 0);

// A gate/up pair runs as one plan, GateUp, of up to one row group's rows
// (kMaximumDecodeTileRows); past them, as a gate plan and an up plan that applies
// silu(gate), UpWithGate (Linear::addSwiGlu), which the column tile does not
// run. HyperLow stores silu(bf16(v) / HYPER_CONNECTION_MAXIMUM_STREAMS), a
// hyper-connection mix's low step (ops::HyperConnection::addLow), where its
// plan takes it (Linear::takesHyperLow). HyperMix fuses a hyper-connection
// mix's up projection and stream average (ops::HyperConnection::addMix): each
// threadgroup computes all HYPER_CONNECTION_MAXIMUM_STREAMS streams for its
// output columns, gates `residual` (the normalized streams) by sigmoid(bf16(v)),
// and writes the mean across streams (width outputSize / streams) to `output`
// where its plan takes it (Linear::takesHyperMix).
enum class LinearEpilogue : uint8_t { None, Residual, GateUp, UpWithGate, HyperLow, HyperMix };
// The staged, register and prefill tiles run 64 columns per threadgroup
// (GGUF_TILE_COLUMNS) and the column and matrix tiles 32 (GGUF_COLUMN_COLUMNS);
// a one-pass gate/up (LinearConfig::oneGateUpPass) runs 32 columns of both
// tensors per threadgroup of one simdgroup. The staged tiles, GgufStaged and GgufPrefill,
// dequantize the weights into threadgroup memory for matmul2d.
// GgufStaged: the two-simdgroup staged tile of 8, 16, 32, 48 or 64 rows, on
// Apple9 of whole 8 up to 56, each simdgroup staging its own columns, with
// optional K splits; a plan of more rows in row groups of it, a decode step's
// of up to 128 rows and on Apple9 any of up to 192 (stagedRowGroups).
// GgufPrefill: the same threadgroups, unsplit, over
// a plan of any rows in row groups of 48 and 32 walked beside its column tiles
// (prefillWholeGroups).
// GgufRegister: the exact register tile on bf16 8x8 matrix operations
// (Apple9), over an activation table, all the plan's rows in one threadgroup,
// up to kMaximumRegisterRows, optional K splits.
// GgufPrefillInt8: a prefill chunk's plans past one row group of weights in
// the formats it decodes (quant_prefill_int8_format: MLX affine 4-, 5- and
// 8-bit g64 and Q8_0) in int8 activations, quantized per row
// and 64-input group into the scratch table, against the weights' exact codes
// (kernels/prefill/gguf_prefill_int8.metal); not exact, unsplit, the prefill
// tile's storage rows, no gate/up pair: it has no gate pass.
// GgufColumn: a plan of at most GGUF_COLUMN_ROWS rows as a GEMV in registers,
// each lane one column, reading those rows alone
// (kernels/decode/linear_gguf_column.metal), split across threadgroups where
// its grid leaves cores short (ColumnLaw), a gate/up pair of one format in one
// pass.
// GgufMatrix: a plan of 32 rows or fewer, or of more that the prefill tile does
// not take (KernelSelection.cpp prefillTakes), on the column tile's grid whose
// simdgroups run matmul2d on 16-row fragments from registers
// (kernels/decode/linear_gguf_matrix.metal), in row groups walked beside its
// column tiles (matrixRowGroups), split across threadgroups as the column tile is.
enum class LinearTile : uint8_t { GgufStaged, GgufPrefill, GgufRegister, GgufPrefillInt8, GgufColumn, GgufMatrix };
// One staged tile's most rows, and the register and column tiles' (the decode
// tiles): a plan of more that the matrix tile does not take runs the staged
// tile's row groups, a decode step's up to kMaximumStagedRows and a prefill
// chunk's up to its device row's prefillDecodeTileRows (both on Apple9
// kMaximumFineStagedRows), and past them the prefill tile; a chunk whose paths
// take it (selectProjection) the int8 one; a gate/up pair of more runs as a gate
// plan and an up plan (LinearEpilogue).
inline constexpr uint32_t kMaximumDecodeTileRows = GGUF_ROW_GROUP_ROWS;
// Muse Glimmer's lossy decode scratch of `columns` columns of `k` inputs (kernels/common/glimmer_lossy.h): a byte a
// weight and an fp32 scale a 64-input group.
[[nodiscard]] constexpr uint64_t glimmerLossyBytes(uint32_t columns, uint32_t k) noexcept {
  return uint64_t{columns} * k + uint64_t{columns} * (k / 64) * 4;
}
inline constexpr uint32_t kMaximumStagedRows = GGUF_STAGED_ROWS;
// Whether the staged tile runs K in `splits` partitions: each of whole pairs
// of its steps of GGUF_STAGED_STEP inputs, so that every one starts on an even
// step, whose weights go to the first of the tile's two stages
// (gguf_staged_tile_walk). In partitions that start on an odd step a 10-core
// M4 computed four columns of 32 wrong under shader validation, on the 48-row
// tile of MLX 4-bit weights in groups of 64 and 128 with the residual or the
// gate epilogue: the first 8 weights of each in the second stage were written
// over. No plain run did, but every GPU's compiler builds the kernel anew, and
// no Apple9 GPU of more cores, which splits more, is at hand.
[[nodiscard]] constexpr bool stagedTakesSplits(uint32_t k, uint32_t splits) noexcept {
  return splits == 1 || k / GGUF_STAGED_STEP % (2 * splits) == 0;
}
// The register tile computes its rows in groups of an activation table's tile
// (Table16, metal/abi/Gguf.h): a plan of r rows stores ⌈r / 8⌉ of them, at
// most four (its kernels' lanes, kRegisterTableTiles), so it holds plans of
// up to 32 rows.
[[nodiscard]] constexpr uint32_t tableTiles(uint32_t rows) noexcept {
  return (rows + GGUF_TABLE16_ROWS - 1) / GGUF_TABLE16_ROWS;
}
inline constexpr uint32_t kMaximumRegisterRows = kRegisterTableTiles * GGUF_TABLE16_ROWS;
// The matrix tile's row groups of 16-row fragments: a plan of up to 16 rows is
// one group of one fragment (its pipelines _m16), of up to 32 one of two
// (_m32), a plan of more groups of two that walk grid.x beside each column
// tile (_w32), the last of at most 16 live rows on one fragment. A walked
// plan's weights stream from DRAM once for all of its groups, and it costs the
// fragments its rows fill. A value depends on its K partitions alone, so a
// row's bits are those of its row on any grouping. A group of four fragments
// reads its weights once for 64 rows but holds four fp32 accumulators a
// simdgroup: at 56-64 rows it took 37-55% more time than two groups of two
// over the 27B's af4g64 projections (32-core M5 Max), and walked groups of
// three up to 59% more there and 2-14% more at 96-128. Three took less on two
// shapes alone, 6-7% at 33-48 rows on the down projection (5120 x 17408) and
// the vocabulary head, which kept up to 3% to 144 rows; there the others took
// 2-7% more, and Q4_K's gate 15%.
inline constexpr uint32_t kMatrixGroupRows = 2 * GGUF_FRAGMENT_ROWS;
struct MatrixRowGroups final {
  uint32_t groups;
  uint32_t rows;   // a group's: its fragments' rows
};
[[nodiscard]] constexpr MatrixRowGroups matrixRowGroups(uint32_t rows) noexcept {
  if (rows <= GGUF_FRAGMENT_ROWS) return {1, GGUF_FRAGMENT_ROWS};
  return {(rows + kMatrixGroupRows - 1) / kMatrixGroupRows, kMatrixGroupRows};
}
// The rows a matrix plan of `rows` rows stores: the fragments they fill.
[[nodiscard]] constexpr uint32_t matrixStorageRows(uint32_t rows) noexcept {
  return (rows + GGUF_FRAGMENT_ROWS - 1) / GGUF_FRAGMENT_ROWS * GGUF_FRAGMENT_ROWS;
}
// The row groups a block of a matrix plan's walk over K inputs holds, 0 all of
// them: all side by side while they are at most half the GPU's cores, whose
// threadgroups then still hold several column tiles that read the same rows, but
// two from the law's inputs where the last group runs one fragment
// (MatrixLaw::pairedTailFromInputs). With more groups the rows stream from memory
// again for every few column tiles: against blocks of four, all of them took up
// to 4% less time at 144 to 384 rows on a 32-core M5 Max, as long at 512, but
// 5-28% more at 1024 and 1.8-2.8x at 2048, and on a 12-core M6 as long at 256,
// 1.4-1.9x at 512 and 3.8-4.2x past it.
[[nodiscard]] constexpr uint32_t matrixWalkGroups(const MatrixLaw &law, uint32_t rows, uint32_t k, uint32_t cores) noexcept {
  if (2 * matrixRowGroups(rows).groups > cores) return 4;
  return matrixStorageRows(rows) % kMatrixGroupRows && rows > kMatrixGroupRows && k >= law.pairedTailFromInputs ? 2 : 0;
}
// The rows an oQh plan stores, of which its tile reads whole fragments and no
// more: 16-row ones of the matrix tile's one row group (gguf_matrix_trellis_*,
// up to a decode tile's rows), the last of 8 rows where the strips stage their
// weights and those hold the rest (TRELLIS_LAST_ROWS), the prefill tile's
// halves of TRELLIS_PREFILL_ROWS (gguf_prefill_trellis_*).
[[nodiscard]] constexpr uint32_t trellisStorageRows(uint32_t rows, bool prefill) noexcept {
  const uint32_t step = prefill ? TRELLIS_PREFILL_ROWS / 2 : GGUF_FRAGMENT_ROWS;
  return (rows + step - 1) / step * step;
}
// The rows that name an oQh plan's kernel: its one row group's fragments on
// the matrix tile (_m16 to _m64); none (0) past a decode tile's rows, on the
// prefill tile. Where the strips stage their weights (trellisStaged) a plan of
// at most GGUF_COLUMN_ROWS runs column sums (_m2), and any other may end in a
// fragment of TRELLIS_LAST_ROWS (_m8 to _m64 by 8).
// They change at the rows where a class of a decode step's rows starts on the
// device (ExecutionPlans::decodeRowClasses): at 17, 33, 49 and 65 on every one,
// where the register and staged tiles' stored rows change too, and where the
// strips stage, on Apple9, also at 3, 9, 25, 41 and 57, where its column,
// register and staged tiles' do.
[[nodiscard]] constexpr uint32_t trellisKernelRows(uint32_t rows, bool staged) noexcept {
  if (rows > kMaximumDecodeTileRows) return 0;
  if (!staged) return matrixStorageRows(rows);
  return rows <= GGUF_COLUMN_ROWS ? GGUF_COLUMN_ROWS : (rows + TRELLIS_LAST_ROWS - 1) / TRELLIS_LAST_ROWS * TRELLIS_LAST_ROWS;
}
// A one-pass gate/up pair's simdgroup holds both tensors' sums of every row:
// up to 32 rows (kernels/shared/gguf_linear.metal); a plan of more runs the
// pair in two passes.
inline constexpr uint32_t kMaximumPairRows = 32;
// The int8 decode tiles' simdgroups hold their int32 and fp32 sums of every
// row up to 32 rows; a plan of more runs row groups of them (int8RowGroups,
// kernels/shared/gguf_linear.metal).
inline constexpr uint32_t kMaximumInt8Rows = 32;
// The staged tile that holds `rows` rows of one row group, the fewest whole
// fragments of the device's matmul: on Apple10 and Apple11, which compute 16
// rows at once, 8 rows or whole 16, so that 24 rows run the 32-row tile and 40
// the 48-row tile; `fine`, on Apple9, which computes 8 as fast a row, whole 8
// (ProjectionCalibration::fineStagedRows). A plan of at most 8 may run the
// 16-row tile (LinearConfig::sixteenRows). Every other bound on a plan's rows
// takes the first, the most rows either stores.
[[nodiscard]] constexpr uint32_t stagedGroupRows(uint32_t rows, bool fine = false) noexcept {
  return rows <= 8 ? 8 : fine ? (rows + 7) / 8 * 8 : (rows + 15) / 16 * 16;
}
// The row groups a staged plan runs in one dispatch, all of one height, whose
// threadgroups end on their own (kernels/shared/gguf_linear.metal,
// gguf_decode). Up to 64 rows it is one tile, and 65 to 128 rows are two
// groups of half the rows: 65-96 rows two of 48, 97-128 rows two of 64. Groups
// of two heights would compute 80 rows where these compute 96 and 112 where
// these compute 128 (on a 12-core M6 the 27B's [16640 x 5120] af4g64 projection
// took 0.71 against 0.80 ms at 65-80 rows, 1.00 against 1.12 at 97-112), but
// their pipelines added 3-6 s to every eight-lane start's decode warmups,
// uncached (M6, Qwen3.6-35B-A3B Q2, two starts).
//
// `fine`, it is one tile up to 56 rows, and past them the groups of 24 to 56
// rows that compute the fewest rows, the fewest of those: 57-64 rows two of 32,
// 65-72 three of 24, 73-80 two of 40, 113-120 three of 40, 121-128 and 145-160
// four of 32 and of 40. The tile of 64 rows is left to the other law: two of 32
// rows took 1 to 13% less time than it on a 10-core M4, over four projections of
// the 27B and the 35B in af4g64, Q4_K and Q8_0.
inline constexpr uint32_t kFewestFineGroupRows = 24, kMostFineGroupRows = 56;
inline constexpr uint32_t kMaximumFineStagedRows = GGUF_FINE_STAGED_ROWS;
struct StagedRowGroups final {
  uint32_t rows = 0, groups = 0;
};
[[nodiscard]] constexpr StagedRowGroups stagedRowGroups(uint32_t rows, bool fine = false) noexcept {
  if (!fine)
    return rows <= kMaximumDecodeTileRows ? StagedRowGroups{stagedGroupRows(rows), 1}
                                          : StagedRowGroups{stagedGroupRows((rows + 1) / 2), 2};
  if (rows <= kMostFineGroupRows) return {stagedGroupRows(rows, true), 1};
  StagedRowGroups fewest;
  for (uint32_t groups = (rows + kMostFineGroupRows - 1) / kMostFineGroupRows;; ++groups) {
    const uint32_t height = stagedGroupRows((rows + groups - 1) / groups, true);
    if (height < kFewestFineGroupRows) return fewest;
    if (!fewest.groups || height * groups < fewest.rows * fewest.groups) fewest = {height, groups};
  }
}
// The most rows of a hyper-connection mix's up projection that runs on
// Apple9's row groups with the mix in a dispatch after it; past them the
// prefill tile computes both in one (Linear::hyperMixPlan).
inline constexpr uint32_t kMostStagedMixRows = 160;
// The rows of the staged tile, or of its row groups, that hold `rows`.
[[nodiscard]] constexpr uint32_t stagedTileRows(uint32_t rows, bool fine = false) noexcept {
  const StagedRowGroups groups = stagedRowGroups(rows, fine);
  return groups.rows * groups.groups;
}
// The rows a staged plan of `rows` rows stores: its tile's, or 16 for a plan
// on the 16-row tile (LinearConfig::sixteenRows); on the int8 tiles
// (LinearConfig::decodeInt8), whose shortest height is 16 and tallest 32, at
// least 16 and past one staged tile's rows whole row groups of 32: on a 20-core
// M5 Pro Bonsai's [16640 x 5120] input took 0.42 ms at 80 rows as five groups
// of 16 and 0.38 at 96 as three of 32 (at 48 rows, three of 16 0.26 and two of
// 32 0.27).
[[nodiscard]] constexpr uint32_t stagedStorageRows(uint32_t rows, bool sixteenRows, bool decodeInt8 = false,
                                                  bool fine = false) noexcept {
  if (decodeInt8 && rows > kMaximumDecodeTileRows)
    return (rows + kMaximumInt8Rows - 1) / kMaximumInt8Rows * kMaximumInt8Rows;
  return sixteenRows || decodeInt8 ? std::max(16u, stagedTileRows(rows)) : stagedTileRows(rows, fine);
}
// The row groups of an int8 plan of `storageRows` (stagedStorageRows): one
// tile up to 32 rows, past them groups of 32, or of 16 where 32 do not divide
// them (48 rows), in one dispatch as the staged tile's
// (kernels/shared/gguf_linear.metal, gguf_decode_int8).
struct Int8RowGroups final {
  uint32_t rows = 0, groups = 0;
};
[[nodiscard]] constexpr Int8RowGroups int8RowGroups(uint32_t storageRows) noexcept {
  const uint32_t rows = storageRows <= kMaximumInt8Rows ? storageRows : storageRows % kMaximumInt8Rows ? 16 : kMaximumInt8Rows;
  return {rows, storageRows / rows};
}
// The rows a plan of `rows` rows on the prefill tiles stores: whole 32, which
// hold the bf16 tile's row groups (gguf_prefill_groups) and the int8 tile's
// row tiles.
static_assert(GGUF_PREFILL_SHORT_ROWS == GGUF_PREFILL_INT8_ROWS && 2 * GGUF_PREFILL_GROUP_ROWS == 3 * GGUF_PREFILL_SHORT_ROWS,
              "row groups of 48 and 32 rows end within whole 32");
[[nodiscard]] constexpr uint32_t prefillStorageRows(uint32_t rows) noexcept {
  return (rows + GGUF_PREFILL_SHORT_ROWS - 1) / GGUF_PREFILL_SHORT_ROWS * GGUF_PREFILL_SHORT_ROWS;
}
static_assert([] {
                for (uint32_t rows = 1; rows <= kMaximumFineStagedRows; ++rows)
                  if (stagedTileRows(rows, true) >
                      (rows <= kMaximumStagedRows ? stagedTileRows(rows) : prefillStorageRows(rows)))
                    return false;
                return true;
              }(),
              "a bound on a staged plan's rows in whole 16, or past them on the prefill tiles, holds its whole 8");
// The rows of each pass of a vocabulary head of `rows` rows whose one plan
// runs `whole` (Linear::addHead): all of them, but on the staged tile past a
// decode tile's rows and up to its two row groups', where passes of a decode
// tile's rows, each reading the weights again, run a head no slower than the
// groups.
[[nodiscard]] constexpr uint32_t headPassRows(uint32_t rows, LinearTile whole) noexcept {
  return whole == LinearTile::GgufStaged && rows > kMaximumDecodeTileRows && rows <= kMaximumStagedRows
             ? kMaximumDecodeTileRows : rows;
}

// `rows` rows of a matrix through an epilogue. The rows pick the plan's tile
// (selectProjection), whatever computes them: a plan stores at least its rows
// (LinearPlan::storageRows), and the rows past them are padding that its tiles
// may compute and no reader reads.
struct LinearWorkload final {
  LinearMatrix matrix;
  uint32_t rows = 0;
  LinearEpilogue epilogue = LinearEpilogue::None;
  auto operator<=>(const LinearWorkload &) const = default;
};

struct LinearConfig final {
  LinearTile tile = LinearTile::GgufStaged;
  // Cross-threadgroup K partitions for GgufStaged, GgufRegister, GgufColumn
  // and GgufMatrix, a power of two up to kMaximumSplits; GgufPrefill uses one.
  uint32_t splits = 1;
  static constexpr uint32_t kMaximumSplits = 16;
  // GgufStaged: each column tile starts its walk over its K partition at its
  // own step (kernels/common/gguf_staged_tile.h) instead of every tile at the
  // partition's first; no other tile spreads.
  bool spread = false;
  // GgufStaged gate/up of PQ2_0 tensors on a decode tile: gate and up in one
  // dispatch whose simdgroups each stage both tensors' 32 columns
  // (gguf_decode_pq20_m<rows>_gate_up), instead of a gate pass and an up pass;
  // a GgufColumn gate/up always, in any format that both share.
  bool oneGateUpPass = false;
  // GgufStaged plan of at most 8 rows: the 16-row tile (LinearPlan::
  // storageRows), whose padding rows it computes and discards, instead of the
  // 8-row tile.
  bool sixteenRows = false;
  // GgufStaged in bf16 activations, a gate/up pair in two passes: the tiles and
  // row groups of whole 8 rows (stagedRowGroups), the device's
  // (ProjectionCalibration::fineStagedRows).
  bool fineRows = false;
  // GgufStaged plan on a decode tile of rotated PQ2_0 segments in int8
  // activations: the rotated input as int8 rows, one scale per row and
  // rotation block (gguf_rotate_int8), into the int8 tiles
  // (gguf_decode_int8_pq20_m<rows>*) at the plan's storage rows, splits,
  // spread and passes.
  bool decodeInt8 = false;
  // GgufPrefillInt8 of Muse Glimmer's Q2_K (Int8Order::Sixteens): the scratch's
  // sums hold, past the scales, each row's 16-input code sums, a second span
  // of the scales' size (gguf_prefill_int8_quantize_sixteens).
  bool int8Sixteens = false;
  // GgufPrefillInt8 of Muse Glimmer's lossy formats (Projection::glimmerLossy): the partials hold their decode
  // pass's codes and scales (glimmerLossyBytes of the projection's columns).
  bool int8Lossy = false;
  [[nodiscard]] constexpr bool validSplits() const noexcept {
    return splits && splits <= kMaximumSplits && !(splits & (splits - 1));
  }
  bool operator==(const LinearConfig &) const = default;
};

// Reused serially within one command stream. Counters are zeroed at
// allocation and restored by each completed split dispatch. Never share this
// workspace between concurrent command streams.
struct LinearScratch final {
  // The register tile's Table16 table and its sums; the int8 prefill tile's
  // codes and scales.
  metal::MetalBuffer input;
  metal::MetalBuffer sums;
  metal::MetalBuffer partials;
  metal::MetalBuffer counters;
  // Rotated BF16 rows for InputRotation, or an oQh projection's for its
  // matrix or prefill tile, with their block sums and an fp32 destination's
  // low parts (trellisRotatedBytes). Sized by scratchSize(shape, rows).rotated.
  metal::MetalBuffer rotated{};
  // An updated projection's t = A x and base sums before the epilogue.
  metal::MetalBuffer loraDown{};
  metal::MetalBuffer loraRows{};
};
// One layer's SwiGLU projections: down(silu(gate x) * up x).
struct SwiGluProjections final {
  const Projection *gate = nullptr;
  const Projection *up = nullptr;
  const Projection *down = nullptr;
};
// A prefill chunk's buffers of its dense FFN: the normalized rows, gate's
// output, the intermediate rows and the linear scratch.
struct PrefillFfnBuffers final {
  metal::MetalBuffer normalized, gateScratch, intermediate;
  LinearScratch scratch;
};
struct LinearScratchSize final {
  uint64_t input = 0, sums = 0, partials = 0, counters = 0, rotated = 0, loraDown = 0, loraRows = 0;
  // Grows each field to hold `other`'s too.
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
};

// The activation layout a plan reads: the producer's bf16 rows, or an X^T
// table with fp32 row sums in LinearScratch that a producer can emit
// alongside its ordinary output; or int8 activations, which the int8 prefill
// tile quantizes its rows into, for a next plan over the same rows (a SwiGLU's
// up after its gate).
enum class LinearInput : uint8_t {
  Plain,    // bf16 [rows][K]
  Table16,  // the register tile's table, sums per 16 and 32 inputs (kernels/common/gguf_sgmatrix.h)
  Int8,     // int8 codes, scales per row and 64 inputs (Int8Rows, kernels/common/int8_activations.h)
};
// Scratch bytes a producer writes for `rows` rows of `width` inputs.
[[nodiscard]] constexpr uint64_t tableBytes(uint32_t width, uint64_t rows) noexcept {
  return uint64_t{width} * rows * 2;
}
[[nodiscard]] uint64_t tableSumsBytes(LinearInput layout, uint32_t width, uint64_t rows) noexcept;
// Throws unless `scratch` holds the `layout` table a producer writes for `rows`
// rows of `width` inputs: a table layout, whole 64-input spans, and the table
// tiles that hold the rows (tableTiles), whose padding rows no producer
// writes.
void requireTableScratch(const LinearScratch &scratch, LinearInput layout, uint32_t width, uint32_t rows);
// The kernel name suffix of a producer that writes the `layout` table:
// "_table16", or none for Plain.
[[nodiscard]] const char *tableSuffix(LinearInput layout) noexcept;
// The scratch table currently holds `source` in `layout`. Plain means the
// scratch describes nothing. Producers return it, consumers accept it and
// return what the scratch describes after their dispatch.
struct PreparedInput final {
  metal::MetalBuffer source;
  LinearInput layout = LinearInput::Plain;
  Int8Order int8 = Int8Order::Stock; // the order of Int8's codes (Projection::int8Order)
};

class LinearPlan final {
public:
  [[nodiscard]] LinearWorkload workload() const noexcept { return workload_; }
  [[nodiscard]] LinearConfig configuration() const noexcept { return config_; }
  [[nodiscard]] FloatOutput destination() const noexcept { return destination_; }
  [[nodiscard]] uint32_t storageRows() const noexcept;
  // The row groups a GgufStaged plan's stored rows are, one for every other
  // tile (stagedRowGroups, int8RowGroups): its kernels are named by the rows
  // of one.
  [[nodiscard]] uint32_t rowGroups() const noexcept;
  // The layout the producer of this plan's input writes. A rotated
  // projection prepares its table from the rotated rows itself
  // (LinearGguf.cpp), so its producer writes plain rows.
  [[nodiscard]] LinearInput input() const noexcept;
  [[nodiscard]] LinearScratchSize scratchSize() const noexcept;
  [[nodiscard]] uint64_t gateScratchBytes() const noexcept;
  // The plan's tile and configuration over its rows without its epilogue:
  // the sums a kernel after it adds a LoRA update to (Linear::add). A tile
  // takes the same rows whatever its epilogue.
  [[nodiscard]] LinearPlan sums() const;

private:
  friend class Linear;
  LinearPlan(LinearWorkload workload, LinearConfig config, FloatOutput destination = FloatOutput::BFloat16);
  // An oQh projection's plan, rotated in blocks of `block` inputs.
  LinearPlan(LinearWorkload workload, LinearConfig config, FloatOutput destination, uint32_t block);
  // Throws unless the tile takes the workload and the splits (LinearGguf.cpp).
  void requireConfiguration() const;
  LinearWorkload workload_;
  LinearConfig config_;
  FloatOutput destination_;
  // The plan's projection multiplies the rotated input (InputRotation).
  bool rotated_ = false;
  // Its projection is oQh (Projection::isTrellis), rotated in blocks of block_
  // inputs: its scratch holds the rotated rows and their block sums
  // (trellisRotatedBytes) and, split on the matrix tile, partials and a
  // counter per output block.
  bool trellis_ = false;
  uint32_t block_ = 0;
};

// An oQh plan's rotated scratch on the GGUF tiles: `rows` rotated bf16 rows of
// k, for an fp32 destination's (elementBytes 4) followed by their low parts,
// the rotated values less their bf16 rows (gguf_rotate_bits_f32_b*), then from
// the 16-byte aligned offset each row's float sums of its k / block rotation
// blocks.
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

// The plan defines which fields are used and how much scratch they require.
struct LinearBuffers final {
  metal::MetalBuffer input;
  metal::MetalBuffer output;
  metal::MetalBuffer residual;
  metal::MetalBuffer gateScratch;
  LinearScratch scratch{};
  // What the scratch table holds (for example after fused RMSNorm). A plan
  // that reads a table prepares one unless this describes its input.
  PreparedInput prepared{};
};

// Whether plans may round activations to int8 where an int8-activation path
// takes them, a precision choice made once per runtime (ExecutionPlans) beside
// the device's measured KernelCalibration: the int8 prefill and decode tiles
// (selectProjection) and INT8 attention queries (PagedAttention). Off keeps
// every activation bf16; on, the GPU's int8 matmul, twice its bf16 rate, takes
// about a quarter off Qwen3.8-27B MLX 4-bit prefill.
enum class Int8Activations : uint8_t { Off, On };
// The work a plan computes: a prefill chunk's rows, or a decode step's, the
// verify blocks of its lanes, which take no int8 prefill path whatever their
// rows (int8PrefillPaths, KernelSelection.cpp).
enum class StepKind : uint8_t { Prefill, Decode };

// What selection reads of a unit's formats (KernelSelection.hpp).
struct UnitFormats;

// The int8-activation paths a runtime's plans have selected so far, which each
// plan that selects one marks (ExecutionPlans::activationsDescription): the
// int8 prefill tile or expert passes, and the int8 decode tiles in a prefill
// chunk's plans and in a decode step's.
struct Int8PathsTaken final {
  std::atomic<bool> prefillTile{false}, prefillDecodeTiles{false}, decodeTiles{false};
  // Marks `path`, a load where it is marked already.
  static void mark(std::atomic<bool> &path) noexcept {
    if (!path.load(std::memory_order_relaxed)) path.store(true, std::memory_order_relaxed);
  }
};

// Owns projection pipeline selection and dispatch. Plans follow the device's
// KernelCalibration, the runtime's Int8Activations (KernelSelection.cpp),
// which ExecutionPlans also gives its attention plans, and the work they
// compute.
class Linear final {
public:
  // `taken`, where given, records the int8 paths its plans select.
  explicit Linear(const DeviceCapabilities &device, Int8Activations int8Activations, StepKind step,
                  std::shared_ptr<Int8PathsTaken> taken = {}) noexcept;
  [[nodiscard]] const KernelCalibration &calibration() const noexcept { return calibration_; }
  [[nodiscard]] Int8Activations int8Activations() const noexcept { return int8Activations_; }

  [[nodiscard]] LinearPlan plan(LinearWorkload workload) const;
  // The plan of `workload` for the projection, into its destination type; a gate/up plan also runs `gate`. A
  // projection of tensors side by side (Projection::sideBySide) takes the configuration one of them alone takes at
  // the workload's rows, over all their columns.
  [[nodiscard]] LinearPlan plan(LinearWorkload workload, const Projection &projection,
                                const Projection *gate = nullptr) const;
  // The projection's plan of `rows` rows (its input() the layout its
  // producer writes); a gate/up plan also runs `gate`. A plan of `rows` rows
  // of a chunk of `chunkRows` (0: `rows`) takes the chunk's configuration at
  // its own rows' height, which computes each row as the chunk's plan does.
  [[nodiscard]] LinearPlan plan(const Projection &projection, uint32_t rows,
                                LinearEpilogue epilogue = LinearEpilogue::None, const Projection *gate = nullptr,
                                uint32_t chunkRows = 0) const;
  // Rows of storage a step of `rows` rows binds for a projection of `shape`:
  // the most storageRows of its plans, a one-pass gate/up pair's among them,
  // and with a LoRA update a pair's up plan of its own (addSwiGlu).
  [[nodiscard]] uint32_t storageRows(uint32_t rows, ProjectionShape shape) const;
  // The gate scratch of every gate/up of 1 to `maximumRows` rows of a pair of
  // `shape` on these plans (addGateUp), the target's decode plans or the
  // draft's: one whole-command buffer, not a per-lane arena field.
  [[nodiscard]] uint64_t gateUpWorkspace(ProjectionShape shape, uint32_t maximumRows) const;
  // The scratch of every plan of up to `rows` rows of a projection of
  // `shape`, every epilogue and every tile the device may run them on: the
  // register tile's table and the split partials and counters of the decode
  // and staged tiles, the int8 decode tiles' row groups among them where they
  // take the shape, the rotated rows of `rows` rows, and where the device runs
  // the int8 prefill tile on the shape's formats, its codes and scales of
  // `rows` rows.
  [[nodiscard]] LinearScratchSize scratchSize(ProjectionShape shape, uint32_t rows) const;
  // How a float projection of `rows` rows of `segment` (QuantizedSegment::isFloat) runs on this device
  // (selectFloatPlan), asked at the rows it projects by every caller of addGgufFloat.
  [[nodiscard]] FloatPlan floatPlan(uint32_t rows, const QuantizedSegment &segment) const noexcept;
  // The plan of `config` for `workload`, whether or not the device's policy
  // picks it.
  [[nodiscard]] static LinearPlan plan(LinearWorkload workload, LinearConfig config,
                                       FloatOutput destination);
  // The plan of `config` for `workload` of the oQh `projection`, in its rotation's blocks, at its destination.
  [[nodiscard]] static LinearPlan plan(LinearWorkload workload, LinearConfig config, const Projection &projection);
  // Whether a plain `plan` of `projection` takes the HyperLow epilogue: into
  // bf16 on the column or matrix tile, whose kernels decode every quantized
  // format at run time, of quantized segments alone. The policy plans a
  // HyperLow workload as it plans the plain one, so its sums are the plain
  // plan's bit for bit.
  [[nodiscard]] static bool takesHyperLow(const LinearPlan &plan, const Projection &projection) noexcept;
  // Whether a plain `plan` of `projection` takes the HyperMix epilogue: unsplit
  // from plain rows into bf16 on the column, matrix or prefill tile of a single
  // quantized segment of whole rows whose columns are
  // HYPER_CONNECTION_MAXIMUM_STREAMS streams of whole 64-column tiles. The
  // policy plans a HyperMix workload as it plans the plain one, so its gate
  // sums and stream average match the two dispatches bit for bit.
  [[nodiscard]] static bool takesHyperMix(const LinearPlan &plan, const Projection &projection) noexcept;
  // The plan of a hyper-connection mix's up projection of `rows` rows with the
  // stream average as its epilogue (HyperMix), where a tile takes it: the
  // policy's of the plain projection, but the prefill tile's where that runs
  // the staged tile past kMostStagedMixRows (Apple9's), whose mix takes a
  // dispatch of its own.
  [[nodiscard]] std::optional<LinearPlan> hyperMixPlan(const Projection &up, uint32_t rows) const;
  // Returns what the scratch table describes after the dispatch. For an
  // updated projection, lora_tile adds B(Ax) to the base plan's FP32 sums
  // before applying the epilogue and rounding once. A gate/up plan takes
  // `gate`, no other plan one: the gate and the projection single tensors, a
  // segment each (addPlan).
  PreparedInput add(metal::CommandGraph &graph, LinearBuffers buffers,
                    const Projection &projection, const LinearPlan &plan,
                    const Projection *gate = nullptr) const;
  // A vocabulary head of `rows` rows of buffers.input into buffers.output:
  // one plan, or passes of headPassRows rows, each over views of `backend`
  // of its plan's storage rows, which read the input plain. Returns what the
  // scratch table describes after it, nothing after passes.
  PreparedInput addHead(metal::CommandGraph &graph, const metal::MetalBackend &backend, LinearBuffers buffers,
                        const Projection &head, uint32_t rows) const;
  // The layout the producer of a vocabulary head's input writes (addHead):
  // its plan's, or plain where it runs passes.
  [[nodiscard]] LinearInput headInput(const Projection &head, uint32_t rows) const;
  // Rows of storage a vocabulary head of `rows` rows of `shape` reaches
  // (addHead): its plan's (storageRows), or the furthest a pass's first row
  // and its plan's storage rows reach.
  [[nodiscard]] uint32_t headStorageRows(uint32_t rows, ProjectionShape shape) const;

  // The projections of `rows` rows through their own matrix, on the plans of
  // a chunk of `chunkRows` rows (plan). `scratch` holds what the plans need
  // beside their buffers: a table they prepare, partials and counters of a
  // split; reused serially within one command stream.
  void addProjection(metal::CommandGraph &graph, metal::MetalBuffer input, const Projection &projection,
                     metal::MetalBuffer output, uint32_t rows, LinearScratch scratch = {},
                     uint32_t chunkRows = 0) const;
  void addResidualProjection(metal::CommandGraph &graph, metal::MetalBuffer input, const Projection &projection,
                             metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t rows,
                             LinearScratch scratch, uint32_t chunkRows = 0) const;
  // intermediate = silu(gate x) * up x of `rows` normalized rows: one
  // gate/up plan where the chunk's rows run the decode tiles, otherwise a
  // gate plan and an up plan that takes what gate's plan leaves of x in the
  // scratch table; `normalized` describes what its producer wrote of the
  // first plan's input (swiGluInput). An updated gate or up runs separately.
  void addGateUp(metal::CommandGraph &graph, const SwiGluProjections &ffn, const PrefillFfnBuffers &buffers,
                 uint32_t rows, uint32_t chunkRows = 0, PreparedInput normalized = {}) const;
  // output = residual + down(addGateUp's intermediate).
  void addSwiGlu(metal::CommandGraph &graph, const SwiGluProjections &ffn, const PrefillFfnBuffers &buffers,
                 metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t rows, uint32_t chunkRows = 0,
                 PreparedInput normalized = {}) const;
  // The layout the producer of a SwiGLU's normalized rows writes for its first
  // plan (addSwiGlu).
  [[nodiscard]] LinearInput swiGluInput(const SwiGluProjections &ffn, uint32_t rows, uint32_t chunkRows = 0) const;

private:
  PreparedInput addPlan(metal::CommandGraph &graph, LinearBuffers buffers, const Projection &projection,
                        const LinearPlan &plan, const Projection *gate) const;
  [[nodiscard]] bool pairs(const SwiGluProjections &ffn, uint32_t rows, uint32_t chunkRows) const;
  // The partials and counters a dispatch of `splits` K partitions binds: the
  // scratch's, or for one partition, which reads neither, the output.
  [[nodiscard]] static std::array<metal::MetalBuffer, 2> splitScratch(const LinearBuffers &buffers,
                                                                      uint32_t splits);
  // The scratch of every tile a decode plan of the workload may take, the
  // register tile's and the int8 decode tiles' where they take the unit
  // (decodeConfigurations), those of planOutputs columns' workload for a
  // projection side by side (ProjectionShape::planOutputs).
  [[nodiscard]] LinearScratchSize ggufDecodeScratchSize(LinearWorkload workload, const UnitFormats &unit,
                                                        uint32_t planOutputs) const;
  void addGguf(metal::CommandGraph &graph, const LinearBuffers &buffers,
               const Projection &projection, const LinearPlan &plan,
               const Projection *gate) const;
  void addGgufStaged(metal::CommandGraph &graph, const LinearBuffers &buffers,
                     const Projection &projection, const LinearPlan &plan,
                     const Projection *gate) const;
  void addGgufPrefill(metal::CommandGraph &graph, const LinearBuffers &buffers,
                      const Projection &projection, const LinearPlan &plan, const Projection *gate) const;
  void addGgufPrefillInt8(metal::CommandGraph &graph, const LinearBuffers &buffers,
                          const Projection &projection, const LinearPlan &plan) const;
  void addGgufRegister(metal::CommandGraph &graph, const LinearBuffers &buffers,
                       const Projection &projection, const LinearPlan &plan,
                       const Projection *gate) const;
  void addGgufColumn(metal::CommandGraph &graph, const LinearBuffers &buffers, const Projection &projection,
                     const LinearPlan &plan, const Projection *gate) const;
  // An oQh projection's segments in one dispatch on the matrix tile (linear_gguf_matrix.metal) or the prefill tile
  // (gguf_prefill_trellis.metal), which ends in the output transform, its rotated rows and their block sums in
  // buffers.input (Linear::addGguf).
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
