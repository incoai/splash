#include "ops/KernelSelection.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"
#include "metal/abi/Trellis.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <variant>

namespace splash::ops {
namespace {

static_assert(kMaximumRegisterRows / GGUF_TABLE16_ROWS == kRegisterTableTiles,
              "a register boundary names each count of table tiles the register tile holds");
static_assert(kMaximumPairRows <= kMaximumDecodeTileRows && kMaximumRegisterRows <= kMaximumDecodeTileRows &&
                  kMaximumInt8Rows <= kMaximumDecodeTileRows,
              "the decode tiles hold every plan the pair, the register tile and the int8 tiles run");

// The register tile runs a unit of any class only at a count of table tiles
// and grid it runs a unit of FourBitsOrMore at, so that class's boundary
// bounds every unit's register plan (decodeConfigurations). A gate/up pair of
// a grid lookup (or Q2_K) tensor and a four-bit one is UnderFourBits, which
// registers wherever both its tensors' classes do, so their storage bounds the
// pair's (Linear::storageRows).
constexpr bool registerBoundsHold(const RegisterBoundary &boundary) noexcept {
  const auto &rows = boundary.belowQuarters;
  const auto &fourBits = rows[size_t(FormatClass::FourBitsOrMore)];
  const auto &underFourBits = rows[size_t(FormatClass::UnderFourBits)];
  for (size_t lane = 0; lane < fourBits.size(); ++lane) {
    for (const auto &row : rows)
      if (row[lane] > fourBits[lane]) return false;
    for (const FormatClass grid : {FormatClass::GridLookup, FormatClass::GridLookupOrQ2K})
      if (underFourBits[lane] < std::min(rows[size_t(grid)][lane], fourBits[lane])) return false;
  }
  return true;
}
static_assert(kApple9Projection.prefillDecodeTileRows >= kMaximumDecodeTileRows &&
                  kApple9Projection.prefillDecodeTileRows <= kMaximumStagedRows &&
                  kApple10Projection.prefillDecodeTileRows >= kMaximumDecodeTileRows &&
                  kApple10Projection.prefillDecodeTileRows <= kMaximumStagedRows,
              "a prefill chunk's decode tiles hold one row group's rows at least and two at most");
static_assert(registerBoundsHold(kApple9Projection.decodeRegister) &&
                  registerBoundsHold(kApple10Projection.decodeRegister) &&
                  registerBoundsHold(kApple11Projection.decodeRegister),
              "a class registers a grid FourBitsOrMore stages, or a mixed pair stages where its tensors register");

// The most bits per weight a format stores, in sixteenths (BF16 and F16).
constexpr uint32_t kMostWeightBits16 = [] {
  uint32_t most = 0;
  for (const QuantFormat &f : kQuantFormats) most = std::max(most, f.block_bytes * 128 / f.block_elements);
  return most;
}();

// The fewest bits per weight a format stores, in sixteenths (IQ1_S).
constexpr uint32_t kLeastWeightBits16 = [] {
  uint32_t least = UINT32_MAX;
  for (const QuantFormat &f : kQuantFormats) least = std::min(least, f.block_bytes * 128 / f.block_elements);
  return least;
}();

// The split count doubles while some tier asks (TierLaw).
uint32_t tierSplits(uint32_t n, uint32_t k, uint32_t cores, std::span<const SplitTier> tiers) {
  const uint64_t grid = n / GGUF_TILE_COLUMNS;
  uint32_t splits = 1;
  const auto asks = [&](const SplitTier &t) {
    return splits < t.splits && grid * splits < uint64_t{t.threadgroupsPerCore} * cores &&
           k / (2 * splits) >= t.inputs;
  };
  while ((k / 32) % (2 * splits) == 0 && std::any_of(tiers.begin(), tiers.end(), asks)) splits *= 2;
  return splits;
}

// The column tile's split of a unit of `bits16` sixteenths of a bit per
// weight (ColumnLaw); a unit of no known bits as the most a format stores.
uint32_t columnSplits(const ColumnLaw &law, uint32_t n, uint32_t k, uint32_t bits16, uint32_t cores) {
  const uint64_t grid = n / GGUF_COLUMN_COLUMNS, bits = bits16 ? bits16 : kMostWeightBits16;
  uint32_t splits = 1;
  while (splits < law.maximumSplits && grid * splits * bits < uint64_t{law.bits16PerCore} * cores &&
         k / (2 * splits) >= law.partitionInputs && (k / 32) % (2 * splits) == 0)
    splits *= 2;
  return splits;
}

// The bytes a matrix tile's threadgroup keeps in flight of a unit of `bits16`
// sixteenths of a bit per weight (MatrixLaw): its threads' chunks of eight
// weights of four columns each.
constexpr uint64_t matrixBytesInFlight(uint32_t bits16) noexcept {
  return uint64_t{GGUF_COLUMN_THREADS} * 4 * 8 * bits16 / (16 * 8);
}

// The oQh matrix tile's (gguf_matrix_trellis_*): a 64-input unit of each
// simdgroup's 16-column strip, its simdgroups' as the tile stages its weights
// or not (trellis_tile_threads).
constexpr uint64_t trellisBytesInFlight(uint32_t bits16, bool staged) noexcept {
  return uint64_t{trellis_tile_threads(staged) / 32} * 16 * 64 * bits16 / (16 * 8);
}

// The split of a matrix tile's grid that keeps `bytes` in flight unsplit on a
// device of `bytesPerSecond` (MatrixLaw).
uint32_t lawSplits(const MatrixLaw &law, uint64_t bytes, uint32_t k, uint64_t bytesPerSecond) {
  const uint64_t need = bytesPerSecond / 1'000'000 * law.latencyNanoseconds / 1'000;
  uint32_t splits = 1;
  while (splits < law.maximumSplits && bytes * splits < need && k / (2 * splits) >= law.partitionInputs &&
         (k / 32) % (2 * splits) == 0)
    splits *= 2;
  return splits;
}

// The matrix tile's split of a unit of `bits16` sixteenths of a bit per
// weight (MatrixLaw); a unit of no known bits as the most a format stores.
uint32_t matrixSplits(const MatrixLaw &law, uint32_t n, uint32_t k, uint32_t bits16, uint64_t bytesPerSecond) {
  return lawSplits(law, n / GGUF_COLUMN_COLUMNS * matrixBytesInFlight(bits16 ? bits16 : kMostWeightBits16), k,
                   bytesPerSecond);
}

// The waves of a dispatch of `groups` threadgroups of a staged tile on
// `cores` cores, `resident` on each core at once.
uint64_t waves(uint64_t groups, uint32_t cores, uint32_t resident) {
  return ((groups + cores - 1) / cores + resident - 1) / resident;
}

// The time of a dispatch of `groups` threadgroups of a staged tile, `steps`
// K steps each, on `cores` cores, in bits a core streams at its share of DRAM,
// times the cores: every wave but the last holds `resident` threadgroups on
// each core and the last the rest, each threadgroup streaming the weights of
// a step of 64 columns, of `bits16` sixteenths of a bit each, per step; the
// last wave takes at least `saturating` threadgroups' time when it is the
// grid's only one and `following`'s otherwise. A split grid's threadgroups
// each also store their fp32 partials of `rows` rows, which the last
// partition reads back.
uint64_t stagedTime(uint64_t groups, uint32_t steps, uint32_t splits, uint32_t rows, uint32_t bits16,
                    uint32_t cores, StagedOccupancy tile) {
  const uint64_t count = waves(groups, cores, tile.resident), full = (count - 1) * tile.resident * cores,
                 floor = uint64_t{count > 1 ? tile.following : tile.saturating} * cores;
  const uint64_t stepBits = uint64_t{GGUF_TILE_COLUMNS} * 32 * bits16 / 16,
                 partialBits = splits > 1 ? 2 * uint64_t{rows} * GGUF_TILE_COLUMNS * 32 : 0;
  return steps * stepBits * (full + std::max(groups - full, floor)) + groups * partialBits;
}

// The wave law's split of `rows` rows (a gate/up pair's two tensors when it
// may run in one pass), and passes, of least time; ties keep fewer
// partitions, then one pass. A `wide` unit's tile saturates from
// law.wideSaturating threadgroups per core. The law tells the pass modes
// apart only where a last wave falls below its floor (the 27B pair's 17
// one-pass threadgroups per core on a 32-core M5 Max: the 17th runs a second
// wave alone, 333 us against 245 in two passes). Elsewhere it ties, and one
// pass takes up to 22% less time in 133 of the 152 tied cases measured. Below
// ProjectionCalibration::onePassFromCores a pair runs two passes whatever the
// law.
SplitChoice waveSplits(const WaveLaw &law, uint32_t n, uint32_t k, uint32_t rows, uint32_t bits16, uint32_t cores,
                       Passes passes, bool wide) {
  const uint32_t tileRows = stagedTileRows(rows);
  StagedOccupancy tile = law.tile;
  if (wide) tile.saturating = law.wideSaturating;
  SplitChoice best;
  uint64_t least = UINT64_MAX;
  for (uint32_t splits = 1; splits <= law.maximumSplits && (k / 32) % splits == 0 &&
                            (splits == 1 || k / splits >= law.partitionInputs);
       splits *= 2) {
    const uint32_t steps = k / 32 / splits;
    const uint64_t tiles = uint64_t{n / GGUF_TILE_COLUMNS} * splits;
    if (passes != Passes::Two) {
      const uint64_t time = stagedTime(2 * tiles, steps, splits, tileRows, bits16, cores, law.gateUpPair);
      if (time < least) least = time, best = {splits, true};
    }
    if (passes != Passes::One) {
      // A pair's two passes take twice one tensor's time.
      const uint64_t time =
          (passes == Passes::Either ? 2 : 1) * stagedTime(tiles, steps, splits, tileRows, bits16, cores, tile);
      if (time < least) least = time, best = {splits, false};
    }
  }
  return best;
}

// Whether the register tile runs a plan of `tiles` table tiles over
// `columnTiles` column tiles of a unit of `formatClass` (RegisterBoundary):
// never past the four it holds.
bool registers(const RegisterBoundary &boundary, FormatClass formatClass, uint32_t tiles, uint64_t columnTiles,
               uint32_t cores) {
  return tiles <= kMaximumRegisterRows / GGUF_TABLE16_ROWS &&
         4 * columnTiles * tiles < uint64_t{boundary.belowQuarters[size_t(formatClass)][tiles - 1]} * cores;
}

// The staged tile's configuration of `rows` rows. A plan of two row groups
// (stagedRowGroups) splits as the tile of a group's rows over twice its
// columns: its grid's threadgroups, each storing its group's partials, which
// the laws count. Past those the int8 decode tiles alone take it, at its
// most rows' configuration.
LinearConfig staged(const ProjectionCalibration &p, uint32_t n, uint32_t k, uint32_t rows, uint32_t bits16,
                    uint32_t cores, Passes passes) {
  const StagedRowGroups groups = stagedRowGroups(std::min(rows, kMaximumStagedRows));
  const SplitChoice choice = splitsFor(p.stagedSplits, groups.groups * n, k, groups.groups > 1 ? groups.rows : rows,
                                       bits16, cores, passes);
  return {.tile = LinearTile::GgufStaged, .splits = choice.splits, .oneGateUpPass = choice.onePass};
}

// Whether one unsplit lane of `tiles` column tiles of `bits16` sixteenths of
// a bit per weight runs the 16-row tile: never of 0 bits (float segments
// alone or unknown formats, unmeasured), below sixteenRowBelowBits16, and
// from there under a wave law where its grid runs in as many waves of the
// 16-row tile as of the 8-row tile, sixteenRowWaves at most.
bool sixteenRowLane(const ProjectionCalibration &p, uint64_t tiles, uint32_t bits16, uint32_t cores) {
  if (!bits16) return false;
  if (bits16 < p.sixteenRowBelowBits16) return true;
  const WaveLaw *law = std::get_if<WaveLaw>(&p.stagedSplits);
  if (!law) return false;
  const uint64_t waves16 = waves(tiles, cores, law->sixteenRowResident);
  return waves16 <= p.sixteenRowWaves && waves16 == waves(tiles, cores, law->tile.resident);
}

// A decode-tile plan's configuration on the register or staged tile: the
// register tile where it takes every quantized segment and the class's
// RegisterBoundary holds for its table tiles, a one-pass-eligible gate/up
// pair's column tiles counting both tensors', splitting by registerSplits;
// else the staged tile, splitting by stagedSplits (a wave law also picks one
// or two passes for a pair the one-pass tile holds), its walks spread from
// spreadFromCores, and a plan of one table tile unsplit on the 16-row tile
// where sixteenRowLane takes it, a pair's only where both its tensors' own
// plans take it (a tensor's own plan of at most GGUF_COLUMN_ROWS rows runs
// the column tile).
LinearConfig stagedProjection(const KernelCalibration &calibration, StepKind step, LinearWorkload w,
                              const UnitFormats &unit, std::span<const UnitFormats> pairTensors) {
  const auto [n, k] = w.matrix;
  const ProjectionCalibration &p = calibration.projection;
  const uint32_t cores = calibration.cores;
  const uint32_t tiles = tableTiles(w.rows);
  const bool gateUp = w.epilogue == LinearEpilogue::GateUp,
             onePass = gateUp && unit.oneFormat && cores >= p.onePassFromCores && w.rows <= kMaximumPairRows;
  if (unit.registerTakes &&
      registers(p.decodeRegister, unit.formatClass, tiles, (onePass ? 2 : 1) * uint64_t{n / GGUF_TILE_COLUMNS},
                cores))
    return {.tile = LinearTile::GgufRegister,
            .splits = splitsFor(p.registerSplits, n, k, w.rows, unit.weightBits16, cores).splits};
  LinearConfig config = staged(p, n, k, w.rows, unit.weightBits16, cores, onePass ? Passes::Either : Passes::Two);
  config.spread = cores >= p.spreadFromCores;
  config.sixteenRows =
      tiles == 1 && config.splits == 1 &&
      (gateUp ? w.rows > GGUF_COLUMN_ROWS && !pairTensors.empty() &&
                    std::all_of(pairTensors.begin(), pairTensors.end(),
                                [&](const UnitFormats &tensor) {
                                  return stagedProjection(calibration, step, {w.matrix, w.rows}, tensor, {})
                                      .sixteenRows;
                                })
              : sixteenRowLane(p, n / GGUF_TILE_COLUMNS, unit.weightBits16, cores));
  return config;
}

// A dense GGUF projection's configuration in bf16 activations. A plan of more
// rows than `step`'s decode tiles hold (decodeTileRows) runs the prefill tile
// unsplit, but for a decode step's: on the matrix tile it stays there up to
// its law's rows of the unit's decode work and inputs (matrixDecodeRows), and
// on a device without that tile (Apple9) it runs up to
// kMaximumStagedDecodeRows the staged tile's row groups, unsplit too, whose
// rows are the prefill tile's bits, but past kNarrowStagedDecodeRows only
// where they are two threadgroups a core or more. On the decode tiles, a plan
// runs the column tile at up to GGUF_COLUMN_ROWS rows; else the matrix tile
// where the device's row has it (ProjectionCalibration::matrixSplits), K holds
// a group for each of its simdgroups and the unit takes no int8 decode tile,
// in its row groups (matrixRowGroups), a gate/up pair in two passes, splitting
// by its law; else the register or staged tile (stagedProjection), a plan of
// more rows than one staged tile holds the staged tile's two row groups.
LinearConfig bf16Projection(const KernelCalibration &calibration, StepKind step, LinearWorkload w,
                            const UnitFormats &unit, std::span<const UnitFormats> pairTensors) {
  const auto [n, k] = w.matrix;
  const ProjectionCalibration &p = calibration.projection;
  const uint32_t cores = calibration.cores;
  // A unit the int8 decode tiles take (rotated PQ2_0) keeps the staged and
  // register tiles, which host those tiles, in either activations: the matrix
  // tile runs bf16 activations alone, unmeasured against them.
  const bool matrix = p.matrixSplits && k / 32 >= GGUF_COLUMN_SPLITS && !unit.decodeInt8Takes;
  const bool decode = step == StepKind::Decode;
  const uint32_t mostRows = matrix && decode ? matrixDecodeRows(*p.matrixSplits, unit.decodeWork, k)
                                             : decodeTileRows(p, step);
  if (w.rows > mostRows) {
    const bool staged = decode && !p.matrixSplits && w.rows <= kMaximumStagedDecodeRows &&
                        (w.rows <= kNarrowStagedDecodeRows ||
                         n / GGUF_TILE_COLUMNS * stagedRowGroups(w.rows).groups >= 2 * cores);
    return {.tile = staged ? LinearTile::GgufStaged : LinearTile::GgufPrefill};
  }
  const bool gateUp = w.epilogue == LinearEpilogue::GateUp;
  // A plan of at most GGUF_COLUMN_ROWS rows runs the column tile, which reads
  // them alone, a gate/up pair of one format in one pass: the staged and
  // register tiles compute every row of their tiles. A [2048 x 6144] af4g64
  // projection at one row takes 18.4 us on it, 28 us on the staged tile (M5
  // Max). Its one gate/up form is the pair in one pass. It splits K by
  // columnSplits over its threadgroups of GGUF_COLUMN_COLUMNS columns.
  if (w.rows <= GGUF_COLUMN_ROWS && w.epilogue != LinearEpilogue::UpWithGate && (!gateUp || unit.oneFormat))
    return {.tile = LinearTile::GgufColumn,
            .splits = columnSplits(p.columnSplits, n, k, unit.weightBits16, cores),
            .oneGateUpPass = gateUp};
  if (matrix)
    return {.tile = LinearTile::GgufMatrix,
            .splits = matrixSplits(*p.matrixSplits, n, k, unit.weightBits16, calibration.memoryBytesPerSecond)};
  return stagedProjection(calibration, step, w, unit, pairTensors);
}

// Whether `step`'s plans take the int8 prefill paths, the int8 prefill tile
// (selectProjection) and the int8 expert passes (selectMoe), where their rows
// and formats do: a prefill chunk's, with int8 activations on, on a device
// whose row has prefillInt8 (Apple10, Apple11). A decode step's never,
// whatever its rows: a request's decode keeps bf16 activations however many
// requests share its step, its rows past one decode tile's 64 (five to eight
// lanes) on the decode tiles' row groups, past those (decodeTileRows,
// matrixDecodeRows) on the bf16 prefill tile, and on the bf16 expert passes. A
// decode step rounds where its units take the int8 decode tiles at any of its
// rows: a rotated PQ2_0 (Ternary-Bonsai) unit at every plan of 16 rows or
// more (decodeInt8).
bool int8PrefillPaths(const KernelCalibration &calibration, Int8Activations int8Activations,
                      StepKind step) noexcept {
  return int8Activations == Int8Activations::On && calibration.projection.prefillInt8 && step == StepKind::Prefill;
}

// Whether a staged `config` of `w` runs the int8 decode tiles, for a unit they
// take: it stores at least decodeInt8FromRows rows (a 16-row plan counts 16),
// its K splits keep whole PQ2_0 blocks, and `step`'s work takes them at its
// rows: a decode step's at every row count from there (past 32 rows in row
// groups of them, int8RowGroups, past the staged tile's 128 on its
// configuration of 128, selectProjection), so that a rotated PQ2_0 unit,
// Ternary-Bonsai's, decodes a plan of that many rows in one precision
// whatever its lanes; a prefill chunk's at the tiles' 16 or 32 rows, as in
// 1.7.0.
bool decodeInt8(const ProjectionCalibration &p, StepKind step, LinearWorkload w, const LinearConfig &config) noexcept {
  const uint32_t storage = stagedStorageRows(w.rows, config.sixteenRows);
  return config.tile == LinearTile::GgufStaged && decodeInt8TakesSplits(w.matrix.inputSize, config.splits) &&
         storage >= p.decodeInt8FromRows && (step == StepKind::Decode || storage <= kMaximumInt8Rows);
}

} // namespace

// A decode step's up to the staged tile's two row groups (stagedRowGroups),
// past which bf16Projection says which of its plans stay on the matrix tile
// and on Apple9's staged tile; a prefill chunk's up to its device row's
// prefillDecodeTileRows.
uint32_t decodeTileRows(const ProjectionCalibration &p, StepKind step) noexcept {
  return step == StepKind::Decode ? kMaximumStagedRows : p.prefillDecodeTileRows;
}

bool decodeInt8TakesSplits(uint32_t k, uint32_t splits) noexcept {
  return k % GGUF_ROTATION_BLOCK == 0 && splits && (k / 32) % (splits * kQuantFormats[GGUF_FMT_PQ20].meta_groups) == 0;
}

UnitFormats unitFormats(std::span<const Projection *const> projections) noexcept {
  UnitFormats unit;
  FormatClassifier classes;
  uint32_t bits = 0, count = 0;
  bool decodeInt8 = true, prefillInt8 = true, quantized = false;
  for (const Projection *p : projections) {
    if (!p) continue;
    bits += p->shape().weightBits16, ++count;
    for (const QuantizedSegment &s : p->blocks().segments) {
      if (s.isFloat()) continue;
      unit.registerTakes &= quant_register_tensor(s.formatId, s.inputSize);
      classes.add(s.formatId);
      unit.decodeWork = std::max(unit.decodeWork, decodeWork(s.formatId));
      decodeInt8 &= static_cast<bool>(p->rotation) && quant_decode_int8_format(s.formatId);
      prefillInt8 &= quant_prefill_int8_format(s.formatId);
      quantized = true;
    }
  }
  unit.decodeInt8Takes = quantized && decodeInt8;
  unit.prefillInt8Takes = quantized && prefillInt8;
  unit.formatClass = classes.formatClass();
  unit.weightBits16 = count ? bits / count : 0;
  if (projections.size() == 2 && projections[0] && projections[1]) {
    const std::vector<QuantizedSegment> &up = projections[0]->blocks().segments,
                                        &gate = projections[1]->blocks().segments;
    unit.oneFormat = up.size() == 1 && gate.size() == 1 && !up.front().isFloat() &&
                     up.front().formatId == gate.front().formatId;
  }
  return unit;
}

UnitFormats unitFormats(const ProjectionShape &shape) noexcept {
  return {.formatClass = shape.formatClass,
          .decodeWork = shape.decodeWork,
          .registerTakes = shape.registerFormats,
          .weightBits16 = shape.weightBits16,
          .decodeInt8Takes = shape.rotated && shape.decodeInt8Formats,
          .prefillInt8Takes = shape.prefillInt8Formats};
}

SplitChoice splitsFor(const SplitLaw &law, uint32_t n, uint32_t k, uint32_t rows, uint32_t bits16, uint32_t cores,
                      Passes passes) noexcept {
  if (const TierLaw *tiers = std::get_if<TierLaw>(&law)) return {tierSplits(n, k, cores, tiers->tiers), false};
  const WaveLaw &wave = std::get<WaveLaw>(law);
  return waveSplits(wave, n, k, rows, bits16 ? bits16 : kMostWeightBits16, cores, passes, bits16 >= wave.wideBits16);
}

// The configuration in bf16 activations (bf16Projection), then with int8
// activations on the plan's last choice: a plan of more rows than one tile
// holds runs the int8 prefill tile, unsplit, where its work takes the int8
// prefill paths and the tile takes the unit (1.13-2.4x less time than the bf16
// tiles over the 27B's shapes at 65-2048 rows on a 32-core M5 Max, a 16-core
// M5 Pro and a 12-core M6; with Q8_0 units on it, Inkling-2-Mini's and
// Qwen3.6-35B-A3B's GGUF prefills 0.4-4.1% less on a 20-core M5 Pro), and a staged
// plan runs the int8 decode tiles where they take the unit and its plan
// (decodeInt8), at the plan's storage rows, splits and passes; a plan past the
// decode tiles' rows, where they take it, on the staged tile's configuration
// of its rows, which is that of 128 (stagedRowGroups): a decode step's of a
// rotated PQ2_0 unit, which so keeps int8 activations however many lanes
// share its step.
LinearConfig selectProjection(const KernelCalibration &calibration, Int8Activations int8Activations, StepKind step,
                              LinearWorkload w, const UnitFormats &unit, std::span<const UnitFormats> pairTensors) {
  const LinearConfig config = bf16Projection(calibration, step, w, unit, pairTensors);
  if (int8Activations == Int8Activations::Off) return config;
  const bool decodeTiles = w.rows <= decodeTileRows(calibration.projection, step);
  if (!decodeTiles && int8PrefillPaths(calibration, int8Activations, step) && unit.prefillInt8Takes)
    return {.tile = LinearTile::GgufPrefillInt8};
  if (!unit.decodeInt8Takes) return config;
  LinearConfig int8 = decodeTiles ? config : stagedProjection(calibration, step, w, unit, pairTensors);
  int8.decodeInt8 = decodeInt8(calibration.projection, step, w, int8);
  return int8.decodeInt8 ? int8 : config;
}

// An oQh projection runs the matrix tile (gguf_matrix_trellis_*), which
// decodes its tiles, up to a decode tile's rows, K split by the matrix law at
// the code's bits (the law of the family's own matrix tile, or kMatrixLaw on a
// family whose oQh tile stages its weights, trellisStaged); a prompt chunk of
// more rows runs the prefill tile (gguf_prefill_trellis_*) unsplit, which
// decodes each weight once for a tile of TRELLIS_PREFILL_ROWS rows and reads
// each row once for its output block. K holds a 64-input unit for each
// simdgroup along it (requireTrellis checks a segment's, LinearPlan a split
// plan's); the plan refuses an epilogue but the residual (LinearPlan).
LinearConfig trellisProjection(const KernelCalibration &calibration, LinearWorkload w, uint32_t bits16) noexcept {
  const ProjectionCalibration &p = calibration.projection;
  const auto [n, k] = w.matrix;
  if (w.rows > kMaximumDecodeTileRows) return {.tile = LinearTile::GgufPrefill, .splits = 1};
  return {.tile = LinearTile::GgufMatrix,
          .splits = lawSplits(p.matrixSplits.value_or(kMatrixLaw),
                              n / TRELLIS_OUTPUT_BLOCK * trellisBytesInFlight(bits16, trellisStaged(calibration)), k,
                              calibration.memoryBytesPerSecond)};
}

// The plan of the shape's flags; where the register tile may run (it runs a
// unit of FourBitsOrMore), a unit of other formats or one it does not take
// stages, of the most bits per weight, whose partials weigh least against the
// weights, at the tile's floor, which a wide unit's lowers: the most K
// partitions of each pass mode, since at one floor the law's split never
// falls with the bits per weight, never falls as the floor rises and never
// rises with the rows (a split's partials grow with its rows alone, the same
// in either pass mode);
// and a gate/up pair of one format, which its shape does not tell from one of
// two, in one pass: on the column tile at the rows that holds, else on the
// staged one-pass tile where it may and that holds its rows. With int8
// activations on, a unit the int8 decode tiles take also has each staged
// configuration's int8 form where decodeInt8 takes it at its splits, or at the
// most fewer that keep whole PQ2_0 blocks, as a plan of the unit's own bits per
// weight may split; past the decode tiles' rows, where its plans stage in int8
// alone (selectProjection), the int8 form of its rows' staged configuration,
// whose row groups grow with the rows.
std::vector<LinearConfig> decodeConfigurations(const KernelCalibration &calibration, Int8Activations int8Activations,
                                               StepKind step, LinearWorkload w, const UnitFormats &unit) {
  const ProjectionCalibration &p = calibration.projection;
  const uint32_t cores = calibration.cores, n = w.matrix.outputSize, k = w.matrix.inputSize;
  std::vector<LinearConfig> configurations{bf16Projection(calibration, step, w,
                                                          {.decodeWork = unit.decodeWork,
                                                           .registerTakes = unit.registerTakes,
                                                           .decodeInt8Takes = unit.decodeInt8Takes},
                                                          {})};
  // The column and matrix tiles at the most splits, a unit of the fewest bits
  // per weight; the matrix tile runs every plan it takes, but for the one-pass
  // pair's on the column tile.
  if (configurations.front().tile == LinearTile::GgufColumn)
    configurations.front().splits = columnSplits(p.columnSplits, n, k, kLeastWeightBits16, cores);
  if (w.epilogue == LinearEpilogue::GateUp && w.rows <= GGUF_COLUMN_ROWS)
    configurations.push_back({.tile = LinearTile::GgufColumn,
                              .splits = columnSplits(p.columnSplits, n, k, kLeastWeightBits16, cores),
                              .oneGateUpPass = true});
  if (configurations.front().tile == LinearTile::GgufMatrix) {
    configurations.front().splits =
        matrixSplits(*p.matrixSplits, n, k, kLeastWeightBits16, calibration.memoryBytesPerSecond);
    return configurations;
  }
  if (registers(p.decodeRegister, FormatClass::FourBitsOrMore, tableTiles(w.rows), n / GGUF_TILE_COLUMNS, cores))
    configurations.push_back(staged(p, n, k, w.rows, 0, cores, Passes::Two));
  if (w.epilogue == LinearEpilogue::GateUp && cores >= p.onePassFromCores && w.rows <= kMaximumPairRows)
    configurations.push_back(staged(p, n, k, w.rows, 0, cores, Passes::One));
  if (int8Activations == Int8Activations::On && unit.decodeInt8Takes) {
    const std::vector<LinearConfig> stagedForms =
        w.rows > decodeTileRows(p, step) ? std::vector{staged(p, n, k, w.rows, 0, cores, Passes::Two)} : configurations;
    for (LinearConfig config : stagedForms) {
      while (config.splits > 1 && !decodeInt8TakesSplits(k, config.splits)) config.splits /= 2;
      config.decodeInt8 = decodeInt8(p, step, w, config);
      if (config.decodeInt8) configurations.push_back(config);
    }
  }
  return configurations;
}

uint32_t prefillColumns(const KernelCalibration &calibration, uint32_t rows, uint32_t columns, uint32_t k) noexcept {
  const uint64_t groups = uint64_t{(rows + GGUF_PREFILL_ROWS - 1) / GGUF_PREFILL_ROWS} * (columns / GGUF_TILE_COLUMNS);
  return k % GGUF_PREFILL_NARROW_STEP == 0 &&
                 groups < uint64_t{calibration.projection.narrowPrefillWaves} * calibration.cores
             ? GGUF_PREFILL_NARROW_COLUMNS
             : GGUF_TILE_COLUMNS;
}

// By K: 4 row tiles to 2048 inputs, 8 past them and 16 from the calibration's
// int8LongWalkInputs. At K 2048 4 took 2-7% less time than 8 on the 35B's Q8_0
// 12288 x 2048 in pairs on the 32-core M5 Max, and on the 12-core M6 3-5% less
// from 256 rows (4% more at 192); on af4g64 0-2% less. At 3072 and 4096 it took
// up to 11% more on the M5 Max, and 3% less to 6% more on the M6. A last block
// of 9 to 15 row tiles runs badly on 16, so such a chunk keeps 8: on the M6 5120
// columns of K 8192 and 17408 in af4g64 and af5g64 took 4-38% less time on 8 at
// 288, 384, 448, 800, 896 and 1408 rows (but af4g64 of 17408 8% more at 448).
uint32_t int8PrefillWalk(const KernelCalibration &calibration, uint32_t rows, uint32_t k) noexcept {
  constexpr uint32_t kShortWalkInputs = 2048;
  if (k <= kShortWalkInputs) return 4;
  const uint32_t tiles = (rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  return k >= calibration.projection.int8LongWalkInputs && tiles % 16 <= 8 ? 16 : 8;
}

// A threadgroup runs on one core, so row tiles stacked in one read their
// columns' weights from that core's cache. A chunk of 3, 5 or 7 row tiles
// stacks them all, and one of an even count in weights of a byte each or more,
// which stream twice the bytes of 4-bit ones, stacks them in pairs: pairs of 4-
// and 5-bit tiles took as long on the 32-core M5 Max and up to 41% more on the
// 12-core M6. A stack divides the chunk's row tiles, as one that does not
// leaves simdgroups idle (af4g64 on 2 of 3 took 13-54% more, M5 Max). 9 row
// tiles and more that only 3 divides run unstacked: by threes 8-bit weights
// took up to 10% less time on the M5 Max, but on the M6 up to 64% more (af8g64
// 5120 x 17408 at 288 rows). Both pay where the columns fill the cores or a
// core's share of the weights is large (ProjectionCalibration::int8StackWaves),
// and 4 row tiles in pairs everywhere: at most 1% more time, and 7% less on
// average, over 50 shapes of 1 to 14 threadgroups a core (M5 Max).
uint32_t int8PrefillStack(const KernelCalibration &calibration, uint32_t rows, uint32_t columns, uint32_t k,
                          uint32_t formatId) noexcept {
  const ProjectionCalibration &law = calibration.projection;
  const uint64_t cores = calibration.cores, weights = uint64_t{columns} * k,
                 across = columns / GGUF_TILE_COLUMNS * GGUF_PREFILL_INT8_SIMDGROUPS;
  const uint32_t tiles = (rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  const auto pays = [&](uint32_t share) { return across >= law.int8StackWaves * cores || weights >= share * cores; };
  if (tiles == 3 || tiles == 5 || tiles == 7) return pays(law.int8WholeStackWeights) ? tiles : 1;
  const bool bytes = kQuantFormats[formatId].block_bytes >= kQuantFormats[formatId].block_elements;
  if (!bytes || tiles % 2 || (formatId == GGUF_FMT_Q80 && k > law.int8PairQ80Inputs)) return 1;
  return tiles == 4 || pays(law.int8PairStackWeights) ? 2 : 1;
}

FloatTile selectFloatTile(const KernelCalibration &calibration, uint32_t rows, uint32_t outputSize,
                          uint32_t formatId) noexcept {
  const FloatTileCalibration &f = calibration.floatTile;
  const uint64_t tiles = uint64_t{floatTileRows(f, rows)} * ((outputSize + 31) / 32);
  // The grid in half tiles per core.
  const uint32_t halves = formatId == GGUF_FMT_BF16                 ? f.bf16Halves
                          : formatId == QuantizedSegment::kFloat32 ? f.f32Halves
                                                                   : f.quantizedRowsHalves;
  return tiles && 2 * tiles >= uint64_t{halves} * calibration.cores ? FloatTile::NeuralAccelerator
                                                                    : FloatTile::Simdgroup;
}

uint32_t floatTileRows(const FloatTileCalibration &calibration, uint32_t rows) noexcept {
  return calibration.neuralAccelerator && rows >= calibration.minimumRows ? (rows + 63) / 64 : 0;
}

uint32_t moeRouterFormat(std::span<const BlockMoeWeights *const> blocks) noexcept {
  // Routers per format, F32 counted one past the GGUF formats.
  std::array<uint32_t, GGUF_FMT_COUNT + 1> routers{};
  for (const BlockMoeWeights *block : blocks) ++routers[std::min<uint32_t>(block->router.formatId, GGUF_FMT_COUNT)];
  const auto router = std::max_element(routers.begin(), routers.end());
  return *router && router < routers.end() - 1 ? uint32_t(router - routers.begin()) : QuantizedSegment::kFloat32;
}

bool moeInt8Experts(const MoeShape &shape, std::span<const BlockMoeWeights *const> blocks) noexcept {
  // moe_int8.metal compiles the passes for a routing of one or two shared
  // slices (slicesSuffix "" and "_s2") whose gate/up applies SiLU (no
  // activationSuffix), in the formats quant_moe_int8_format takes.
  const CompiledMoeRouting *routing = shape.compiledRouting();
  if (!routing || (routing->sharedSlices != 1 && routing->sharedSlices != 2) || !routing->activationSuffix.empty())
    return false;
  const auto takes = [](const BlockExpertProjection &p) {
    return p.routed.formatId == p.shared.formatId && quant_moe_int8_format(p.routed.formatId);
  };
  return !blocks.empty() && std::ranges::all_of(blocks, [&](const BlockMoeWeights *block) {
    return takes(block->gate) && takes(block->up) && takes(block->down);
  });
}

// The experts run the staged tile, or the matrix tile below: against the
// register tile, a 35B-shaped layer takes 16-42% less time on a 10-core M4 at one to four
// decode lanes of random routes; Apple9 GPUs of 11 to 40 cores are
// unmeasured. Plans run 8-row tiles while a step's routes average at most one
// row per expert (rows * topK <= experts), where 8- and 32-row tiles take the
// same time, and 32-row tiles beyond, which stream an expert's weights once
// for up to 32 of its rows (its tiles run 8-, 16- or 32-row matmuls by their
// live rows, moe_live_rows). A decode step of four 16-row lanes routes up to
// 64 x topK times: past the experts, on 32-row tiles, from 33 rows of the
// 35B's and 122B's (top 8 of 256), 43 of Flint's (6 of 256) and 52 of
// Qwen3.8-Flash-Next's (10 of 512); either tile's grouped rows are the
// step's routes (MoeScratch). The router's float tile follows
// selectFloatTile by its rows' format.
//
// A prefill chunk on the staged passes whose routes average
// MoeCalibration::wideTileRoutes or more an expert (64 on the M5 Pro from 20
// cores, never elsewhere: KernelCalibration.hpp) runs
// 64-row tiles, which stream an expert's weights once for up to 64 of its
// rows, their tiles running 8-, 16-, 32- or 64-row matmuls by their live
// rows; a row's bits are the same on every staged tile. On an M5 Pro a target
// of oQh experts alone keeps the staged passes, whose router and one gated
// shared expert are the 35B's: of its shape or the 122B's (8 of 256 experts)
// it takes them at 2048 rows, where Flash-Next's (10 of 512) averages 40
// routes an expert. The int8 passes, whose
// tile holds 32 rows (GGUF_PREFILL_INT8_ROWS), and the matrix tile keep 32-row
// tiles.
//
// The passes of 32-row tiles that run apart on bf16 rows, a prefill chunk's and
// a decode step's past the decode tiles' 64 rows, run the matrix tile on
// Apple10 and Apple11 (MoeConfig::matrixTile), a target's of oQh experts
// excepted: its lanes load each route's row where the step holds it, so no
// gather writes a row a route first (75 MB at the 35B's 2,048 rows) for every
// column tile to read back. Routes of real prompts, one layer of the 35B's
// shape against the staged passes, at 64, 256, 512, 1,024 and 2,048 rows:
// UD-Q4_K_M's formats (IQ4_XS gate and up, Q5_K down) took 4, 15, 21, 22 and
// 23% less time on a 32-core M5 Max and 4, 17, 24, 30 and 34% on a 12-core M6;
// 18 other formats or pairs 1-14, 7-20, 11-22, 15-24 and 13-26% less on the M5
// Max and level to 5, 4-18, 8-26, 11-32 and 14-35% less on the M6. On a 16-core
// M5 Pro the first took 13, 29, 24, 25 and 25% less and 10 of the others 5-19,
// 10-27, 16-24, 14-23 and 10-21%. The grid lookups' (IQ3_XXS, IQ2, IQ1), an
// entry a lane (kernels/common/quant_entries.h), took 7-19, 8-22, 8-19, 5-15
// and 6-14% less on the M5 Max, 8-19, 9-22, 7-19, 5-16 and 6-14% on the M5 Pro
// and 4-20, 14-24, 13-20, 12-19 and 13-19% on the M6; while each of a column's
// four lanes decoded a whole group they took up to 12% more than the staged
// tile's. Apple9 keeps the staged tile, as its matmul runs on the shader cores:
// the matrix tile over gathered rows took 3% more at 2,048 rows and 45% at 64
// on a 10-core M4.
//
// Where the full tiles of the step's routes launch 256 down threadgroups a core
// or more (from 911 rows of the 35B on 32 cores, 342 on 12), each runs four
// column tiles in turn, of experts of at most MoeCalibration::wideDownInputs
// (1,024) intermediate inputs. The 35B's pass, of 512, took 4 and 11% less time
// in Q5_K at 1,024 and 2,048 rows on the M5 Max, where at 256 and 512 it took
// 8-9% more, and 2, 8 and 13% less at 512, 1,024 and 2,048 on the M6; in 3 bits
// and fewer it gains less, at 1,024 rows on the M5 Max 1-7% more time and at
// 2,048 within 2%. At 1,024 and 2,048 rows of random routes, on the M5 Max and
// on the M6, against a single tile that still ran in a loop, which cost it
// 1-2%: Flash-Next's (640) 10-15% and 8-15% less, the 122B's (1,024) 9-12% and
// 5-6% less, Inkling-2-Mini's (1,152) 2-4% less and 5-10% more. The whole layer
// of the 35B's shape on a 16-core M5 Pro, from 456 rows, against the same: up
// to 5% less in Q4_K with Q5_K, within 2% either way in Q2_K and Q3_K.
//
// A chunk's experts run the int8 passes where its dense projections run the
// int8 prefill tile (int8PrefillPaths: a prefill chunk's, int8 activations
// on, Apple10 and Apple11; more rows than the decode tiles' 64) and the
// blocks' experts take the passes (MoeShape::int8Experts: af4g64 or af5g64,
// not Q8_0, which the dense tile alone takes), once its routes average
// kInt8PassRoutesPerExpert (6) or more an expert: the quantity that drives
// the passes' cost, not the chunk's rows. Below it the int8 passes are not
// shorter in every run, as the int8 tile runs both 16-row fragments of an
// expert's tile whatever its live rows, where the staged passes run 8-, 16-
// or 32-row matmuls by live rows. gguf-moe-benchmark int8, af4g64 experts,
// random routes, int8 against staged ms a layer, two runs each on a 32-core
// M5 Max and a 20-core M5 Pro, the 35B's shape (top 8 of 256) and
// Flash-Next's (top 10 of 512): up to 5 routes an expert from 3% shorter to
// 0.7% longer on the M5 Max (the 35B's 4, 1.005 and 1.007; Flash-Next's 3.1,
// 1.004 twice), 0.3-5.7% shorter on the M5 Pro; from 6 on shorter in every
// run, by 0.7-3.0% on the M5 Max and 1.5-8.2% on the M5 Pro at 6 to 12, 4-6%
// at 16 and 15-21% at the 35B's 2,048 rows (64). So the 35B and the 122B (8
// of 256) take them from 192 rows, Flint (6 of 256) from 256 and Flash-Next
// (10 of 512) from 308. Those staged passes were not yet the matrix tile,
// against which the same benchmark has the int8 passes take 8-18% more time
// from 192 to 1,024 rows of the 35B's shape and as long at 2,048 on a 32-core
// M5 Max; on a 12-core M6 a real prompt's routes take them 1% less to 5% more.
// The rule stands as it was: moving it changes outputs.
MoeConfig selectMoe(const KernelCalibration &calibration, Int8Activations int8Activations, StepKind step,
                    const MoeShape &shape, uint32_t routerFormat, uint32_t rows, MoeChaining chaining) noexcept {
  const uint64_t routes = uint64_t{rows} * shape.expertsPerToken;
  MoeConfig config;
  config.ggufRouterTile = selectFloatTile(calibration, rows, shape.experts, routerFormat);
  config.int8Passes = shape.int8Experts && int8PrefillPaths(calibration, int8Activations, step) &&
                      rows > kMaximumDecodeTileRows && routes >= uint64_t{kInt8PassRoutesPerExpert} * shape.experts;
  // A step of at most the device's narrow rows reads its rows in place
  // (MoeCalibration::narrowRows, MoePlan::narrow), and a decode step of more
  // rows than an 8-row tile holds, up to them (a verify block on Apple10 and
  // Apple11), runs 16-row tiles: an expert takes at most one route a row, so
  // each expert's routes are one tile and its weights are read once, where
  // 8-row tiles read them again for each further 8 routes (a block's rows
  // route alike).
  config.narrowRows = calibration.moe.narrowRows;
  const bool matrix = calibration.moe.matrixTile && !shape.trellisExperts && !config.int8Passes;
  config.expertTile = step == StepKind::Decode && rows > uint32_t(MoeExpertTile::M8) && rows <= config.narrowRows
                          ? MoeExpertTile::M16
                      : routes <= shape.experts ? MoeExpertTile::M8
                      : step == StepKind::Prefill && !config.int8Passes && !matrix &&
                              routes >= uint64_t{calibration.moe.wideTileRoutes} * shape.experts
                          ? MoeExpertTile::M64
                          : MoeExpertTile::M32;
  // A decode step's pass on 8-row tiles splits K by its grid's threadgroups a
  // core (MoeCalibration): gate/up's of intermediate / 32 column tiles a tile,
  // down's of hidden / 64. Its tiles are the step's distinct experts,
  // E (1 - (1 - k / E)^rows) where its rows route independently (a verify
  // block's route fewer), and the shared slices' tiles.
  const MoePartitionLaw &law = calibration.moe.partitions;
  if (step == StepKind::Decode && config.expertTile == MoeExpertTile::M8 && law.waves) {
    const double tiles =
        shape.experts * (1.0 - std::pow(1.0 - double(shape.expertsPerToken) / shape.experts, rows)) +
        shape.sharedSlices * double((rows + 7) / 8);
    const auto partitions = [&](uint32_t columns) -> uint8_t {
      const double perCore = columns * tiles / calibration.cores;
      return perCore < law.occupancy.saturating ||
                     (perCore > double(law.fromWaves) * law.occupancy.resident &&
                      perCore <= double(law.waves) * law.occupancy.resident)
                 ? 2
                 : 1;
    };
    config.gateUpPartitions = partitions(shape.expertIntermediateSize / GGUF_STAGED_COLUMNS);
    config.downPartitions = partitions(shape.hiddenSize / GGUF_TILE_COLUMNS);
  }
  // A decode step of at most the decode tiles' rows (kMaximumDecodeTileRows,
  // 64) chains its passes in one dispatch where a kernel runs
  // its tiles: 8 rows in one or two K partitions, both passes alike, or 16 or
  // 32 in one (MoeConfig::chainedPasses). The down pass's threadgroups then
  // start beside the gate/up pass's tail. On the 35B
  // UD-Q4_K_M's shape and formats, rows routed as a verify block's (pooled;
  // gguf-moe-benchmark chained), 40 layers took 0.54, 0.87 and 1.48 ms less a
  // cycle at 8, 12 and 16 rows on a 16-core M5 Pro, 0.58, 0.87 and 0.86 on a
  // 20-core M5 Pro, 0.68, 0.69 and 1.00 on a 32-core M5 Max, 0.50, 0.51 and
  // 0.69 on a 12-core M6 and 0.68, 0.50 and 0.24 on a 10-core M4 (whose steps
  // past 8 rows gather onto 8-row tiles). Its decode cycles took 2.9-3.1%
  // less wall time on the M5 Max at 8 and 16 rows a lane, 4K and 32K tokens
  // of context, and on the 16-core M5 Pro 3.2% and 2.7% at 16 rows, 1.4% and
  // about 1% at 8 (decode-profile, one lane, ABBA, the same output digests).
  // Past a verify block's rows, lanes' steps gather onto 8-row tiles up to
  // the routes an expert set holds (32 rows of the 35B) and onto 32-row ones
  // past them, and chain as well: on the 35B's 40 layers, verify routes in
  // lanes of 8 rows (gguf-moe-benchmark chainstream), 24 and 32 rows took
  // 0.61 and 0.54 ms less a cycle on a 32-core M5 Max, 0.52 and 0.46 on a
  // 16-core M5 Pro, 0.49 and 0.41 on a 12-core M6 and 0.47 and 0.09 +- 0.20
  // on a 10-core M4; 48 and 64 rows 1.19 and 1.32, 1.01 and 1.03, 1.26 and
  // 1.47, 2.88 and 1.77. An 8-row tile step chains up to 32 rows: past them
  // (Qwen3.8-Flash-Next's 33 to 51, 10 routes a row of 512 experts) its
  // passes chained took 0.19-0.97 ms more a cycle at 48 rows on the M6 and
  // the 16-core M5 Pro, and on the M5 Max 0.23 more with random routes and
  // 0.10 less pooled (gguf-moe-benchmark chained).
  // Where the partition law splits the two passes differently (on Apple10:
  // the 35B's gate/up in one partition and down in two at 2 rows, Flash-Next's
  // and the 122B's in two and one at 8 rows on the M5 Pros), both take the
  // down pass's partitions and chain, which beat the passes apart in their
  // own: on the 35B UD-Q4_K_M's 40 layers, verify routes in lanes of 8 rows
  // (gguf-moe-benchmark chainstream), a step of 2 rows took 0.19 ms less a
  // cycle on a 32-core M5 Max (0.07 in one partition) and 0.40 on a 20-core
  // M5 Pro (0.32 in one); the Max's step of one row, gate/up in two and down
  // in one, 0.08 less (0.10 in two). gguf-moe-benchmark chained, the passes
  // chained against the law's apart, Flash-Next's 8-row step on a 16-core M5
  // Pro: 0.67 and 0.80 ms less (pooled and random routes).
  const bool chainable = chaining == MoeChaining::On && step == StepKind::Decode && rows <= kMaximumDecodeTileRows &&
                         !config.int8Passes &&
                         (config.expertTile == MoeExpertTile::M16 || config.expertTile == MoeExpertTile::M32 ||
                          (config.expertTile == MoeExpertTile::M8 && rows <= uint32_t(MoeExpertTile::M32))) &&
                         shape.hiddenSize / GGUF_TILE_COLUMNS <= MOE_CHAINED_MAX_DOWN_COLUMNS;
  if (chainable) config.gateUpPartitions = config.downPartitions;
  config.chainedPasses = chainable;
  config.matrixTile = matrix && config.expertTile == MoeExpertTile::M32 && !config.chainedPasses;
  // A down threadgroup's walk of K is short against its start: where the grid
  // keeps the cores busy anyway, each runs several column tiles in turn.
  const uint64_t downThreadgroups = uint64_t{rows} * shape.routesPerToken() / uint32_t(MoeExpertTile::M32) *
                                    (shape.hiddenSize / GGUF_TILE_COLUMNS);
  if (config.matrixTile && shape.expertIntermediateSize <= calibration.moe.wideDownInputs &&
      downThreadgroups >= uint64_t{calibration.moe.wideDownFromThreadgroups} * calibration.cores)
    config.downColumnTiles = kMoeDownColumnTiles;
  // A trellis block's passes (ops/MoE.cpp addTrellisExperts) gather every step, in one K partition, apart, on the
  // tiles of whole 16-row fragments: a decode step's 8-row tiles become 16-row ones, which hold each expert's routes
  // of up to 16 rows as one tile.
  if (shape.trellisExperts) {
    config.trellisStaged = trellisStaged(calibration);
    config.narrowRows = 0;
    config.int8Passes = false;
    config.chainedPasses = false;
    config.gateUpPartitions = config.downPartitions = 1;
    if (config.expertTile == MoeExpertTile::M8) config.expertTile = MoeExpertTile::M16;
  }
  return config;
}

} // namespace splash::ops
