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
// On every device row (KernelCalibration::of), a prefill chunk's decode tiles
// (decodeTileRows) hold one row group's rows at least, kMaximumDecodeTileRows:
// the int8 prefill tile runs only past them (selectProjection), so selection
// never puts a gate/up pair, of at most that many rows (validate), on that
// tile, which has no gate pass (LinearPlan::requireConfiguration).
static_assert(kApple9Projection.prefillDecodeTileRows >= kMaximumDecodeTileRows &&
                  kApple9Projection.prefillDecodeTileRows <= kMaximumFineStagedRows &&
                  kApple10Projection.prefillDecodeTileRows >= kMaximumDecodeTileRows &&
                  kApple10Projection.prefillDecodeTileRows <= kMaximumStagedRows &&
                  kApple10LargeProjection.prefillDecodeTileRows >= kMaximumDecodeTileRows &&
                  kApple10LargeProjection.prefillDecodeTileRows <= kMaximumStagedRows &&
                  kApple11Projection.prefillDecodeTileRows >= kMaximumDecodeTileRows &&
                  kApple11Projection.prefillDecodeTileRows <= kMaximumStagedRows,
              "a prefill chunk's decode tiles hold one row group's rows at least and their row groups' at most");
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
uint32_t tierSplits(uint32_t n, uint32_t k, uint32_t cores, const TierLaw &law) {
  const uint64_t grid = n / GGUF_TILE_COLUMNS;
  uint32_t splits = 1;
  const auto asks = [&](const SplitTier &t) {
    return splits < t.splits && grid * splits < uint64_t{t.threadgroupsPerCore} * cores &&
           k / (2 * splits) >= t.inputs;
  };
  while ((k / 32) % (2 * splits * law.partitionSteps) == 0 && std::ranges::any_of(law.tiers, asks)) splits *= 2;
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

// The fewest partitions of `k` inputs at which `have` a partition reach
// `need`, or the most `law` allows.
uint32_t splitsFrom(const MatrixLaw &law, uint64_t have, uint64_t need, uint32_t k) {
  uint32_t splits = 1;
  while (splits < law.maximumSplits && have * splits < need && k / (2 * splits) >= law.partitionInputs &&
         (k / 32) % (2 * splits) == 0)
    splits *= 2;
  return splits;
}

// The split of a matrix tile's grid that keeps `bytes` in flight unsplit on a
// device of `bytesPerSecond` (MatrixLaw).
uint32_t latencySplits(const MatrixLaw &law, uint64_t bytes, uint32_t k, uint64_t bytesPerSecond) {
  return splitsFrom(law, bytes, bytesPerSecond / 1'000'000 * law.latencyNanoseconds / 1'000, k);
}

// The matrix tile's split of a plan of `rows` rows of a unit of `bits16`
// sixteenths of a bit per weight (MatrixLaw): one row group's by the bytes its
// grid keeps in flight, a unit of no known bits as the most a format stores;
// several groups', whose products take longer than the weights they share, by
// the threadgroups it gives the cores.
uint32_t matrixSplits(const MatrixLaw &law, LinearWorkload w, uint32_t bits16, uint32_t cores, uint64_t bytesPerSecond) {
  const auto [n, k] = w.matrix;
  const uint32_t tiles = n / GGUF_COLUMN_COLUMNS, groups = matrixRowGroups(w.rows).groups;
  if (groups > 1) return splitsFrom(law, uint64_t{2} * tiles * groups, uint64_t{3} * cores, k);
  return latencySplits(law, tiles * matrixBytesInFlight(bits16 ? bits16 : kMostWeightBits16), k, bytesPerSecond);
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
// partitions, then one pass. The law tells the pass modes apart only where a
// last wave falls below its floor. Elsewhere it ties, and one pass took up to
// 22% less time in 133 of the 152 tied cases measured, of MLX 4-bit pairs.
// Below ProjectionCalibration::onePassFromCores a pair runs two passes
// whatever the law.
SplitChoice waveSplits(const WaveLaw &law, uint32_t n, uint32_t k, uint32_t rows, uint32_t bits16, uint32_t cores,
                       Passes passes) {
  const uint32_t tileRows = stagedTileRows(rows);
  SplitChoice best;
  uint64_t least = UINT64_MAX;
  for (uint32_t splits = 1; splits <= law.maximumSplits && stagedTakesSplits(k, splits) &&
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
          (passes == Passes::Either ? 2 : 1) * stagedTime(tiles, steps, splits, tileRows, bits16, cores, law.tile);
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

// The staged tile's configuration of `rows` rows. A plan of several row groups
// (stagedRowGroups) splits as the tile of a group's rows over as many times its
// columns: its grid's threadgroups, each storing its group's partials, which
// the laws count. Past the tile's most rows the int8 decode tiles alone take
// it, at its most rows' configuration.
LinearConfig staged(const ProjectionCalibration &p, uint32_t n, uint32_t k, uint32_t rows, uint32_t bits16,
                    uint32_t cores, Passes passes) {
  const bool fine = p.fineStagedRows;
  const StagedRowGroups groups = stagedRowGroups(std::min(rows, fine ? kMaximumFineStagedRows : kMaximumStagedRows), fine);
  const SplitChoice choice = splitsFor(p.stagedSplits, groups.groups * n, k, groups.groups > 1 ? groups.rows : rows,
                                       bits16, cores, passes);
  return {.tile = LinearTile::GgufStaged, .splits = choice.splits, .oneGateUpPass = choice.onePass, .fineRows = fine};
}

// Whether one unsplit lane of `bits16` sixteenths of a bit per weight runs
// the 16-row tile: below sixteenRowBelowBits16, but never of 0 bits (float
// segments alone or unknown formats, unmeasured).
bool sixteenRowLane(const ProjectionCalibration &p, uint32_t bits16) {
  return bits16 && bits16 < p.sixteenRowBelowBits16;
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
             onePass = gateUp && unit.oneFormat && unit.decodeInt8Takes && cores >= p.onePassFromCores &&
                       w.rows <= kMaximumPairRows;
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
              : sixteenRowLane(p, unit.weightBits16));
  return config;
}

// Whether a unit's plans of K inputs run the matrix tile and the prefill tile
// by prefillTakes: the device runs the first (MatmulLanes::Quads), and K holds
// a group for each of its simdgroups. A unit the int8 decode tiles take
// (rotated PQ2_0) keeps the staged and register tiles, which host those tiles,
// in either activations: the matrix tile runs bf16 activations alone,
// unmeasured against them.
bool runsMatrix(const KernelCalibration &calibration, uint32_t k, const UnitFormats &unit) noexcept {
  return calibration.matmulLanes == MatmulLanes::Quads && k / 32 >= GGUF_COLUMN_SPLITS && !unit.decodeInt8Takes;
}

// A dense GGUF projection's configuration in bf16 activations. Where its unit
// takes the matrix tile (runsMatrix), a plan of one or two rows runs the column
// tile, and of more the prefill tile, unsplit, where that takes it
// (prefillTakes), else the matrix tile in its row groups (matrixRowGroups), a
// gate/up pair in two passes, splitting by its law, whether a decode step's or
// a prompt chunk's. Any other unit's plan of at most `step`'s decode tile rows
// (decodeTileRows) runs the column tile at up to GGUF_COLUMN_ROWS rows and else
// the register or staged tile (stagedProjection), past one staged tile's rows
// its row groups, and of more the prefill tile; and so does one of several
// tensors past one of Apple9's staged tiles, whose row groups would take a
// dispatch a tensor.
LinearConfig bf16Projection(const KernelCalibration &calibration, StepKind step, LinearWorkload w,
                            const UnitFormats &unit, std::span<const UnitFormats> pairTensors) {
  const auto [n, k] = w.matrix;
  const ProjectionCalibration &p = calibration.projection;
  const uint32_t cores = calibration.cores;
  const bool matrix = runsMatrix(calibration, k, unit);
  const bool keepMatrix = step == StepKind::Decode && unit.keepDecodeMatrix;
  if ((matrix ? !keepMatrix && prefillTakes(calibration, w.rows, w.matrix, unit)
              : w.rows > decodeTileRows(p, step)) ||
      (p.fineStagedRows && unit.fused && w.epilogue == LinearEpilogue::None && w.rows > kMostFineGroupRows))
    return {.tile = LinearTile::GgufPrefill};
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
            .splits = matrixSplits(p.matrixSplits, w, unit.weightBits16, cores, calibration.memoryBytesPerSecond)};
  return stagedProjection(calibration, step, w, unit, pairTensors);
}

// Whether `step`'s plans take the int8 prefill paths, the int8 prefill tile
// (selectProjection) and the int8 expert passes (selectMoe), where their rows
// and formats do: a prefill chunk's, with int8 activations on, on a device
// whose row has prefillInt8 (Apple10, Apple11). A decode step's never,
// whatever its rows: a request's decode keeps bf16 activations however many
// requests share its step, at any rows on the tiles of bf16Projection, and on
// the bf16 expert passes. A decode step rounds where its units take the int8
// decode tiles at any of its rows: a rotated PQ2_0 (Ternary-Bonsai) unit at
// every plan of 16 rows or more (decodeInt8).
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

// A prefill chunk's up to its device row's prefillDecodeTileRows, a decode
// step's up to the staged tile's row groups at least (stagedRowGroups).
uint32_t decodeTileRows(const ProjectionCalibration &p, StepKind step) noexcept {
  return step == StepKind::Decode ? std::max(kMaximumStagedRows, p.prefillDecodeTileRows) : p.prefillDecodeTileRows;
}

// By the last rows of the plan's class of a decode step's rows
// (ExecutionPlans::decodeRowClasses: the staged tile's heights up to 128 rows,
// then every 64), so that no class holds both tiles.
bool prefillTakes(const KernelCalibration &calibration, uint32_t rows, LinearMatrix matrix,
                  const UnitFormats &unit) noexcept {
  const MatrixLaw &law = calibration.projection.matrixSplits;
  const uint32_t most = rows <= kMaximumStagedRows ? stagedTileRows(rows) : (rows + 63) / 64 * 64;
  const bool deep = matrix.inputSize >= law.deepInputs;
  if (most <= std::max(kMatrixGroupRows, deep ? law.rowsPerByte * unit.weightBits16 / 128 : 0)) return false;
  const uint32_t whole = gguf_prefill_most_whole_groups(most), groups = gguf_prefill_groups(most, whole);
  const bool light = deep && (unit.lightDecode || !whole) && groups > 1;
  return uint64_t{matrix.outputSize / GGUF_TILE_COLUMNS} * groups >=
         uint64_t{light ? law.lightFromThreadgroups : law.prefillFromThreadgroups} * calibration.cores;
}

bool decodeInt8TakesSplits(uint32_t k, uint32_t splits) noexcept {
  return k % GGUF_ROTATION_BLOCK == 0 && splits && (k / 32) % (splits * kQuantFormats[GGUF_FMT_PQ20].meta_groups) == 0;
}

UnitFormats unitFormats(std::span<const Projection *const> projections) noexcept {
  UnitFormats unit;
  FormatClassifier classes;
  uint32_t bits = 0, count = 0;
  bool decodeInt8 = true, prefillInt8 = true;
  uint32_t quantized = 0;
  for (const Projection *p : projections) {
    if (!p) continue;
    // Glimmer's Q4_K takes the uniform one's bound on the int8 tile, as its reserved shape plans it.
    unit.q4kPrefill |= p->q4kPrefill() || p->q4kCandidate();
    unit.prefillInt8Sixteens |= p->glimmerKQuantSixteens();
    unit.prefillInt8Lossy |= p->glimmerLossySegments();
    bits += p->shape().weightBits16, ++count;
    for (const QuantizedSegment &s : p->blocks().segments) {
      if (s.isFloat()) continue;
      unit.registerTakes &= quant_register_tensor(s.formatId, s.inputSize);
      classes.add(s.formatId);
      unit.lightDecode &= lightDecode(s.formatId);
      decodeInt8 &= static_cast<bool>(p->rotation) && quant_decode_int8_format(s.formatId);
      prefillInt8 &= quant_prefill_int8_format(s.formatId) || p->q4kPrefill() || p->glimmerKQuant(s.kernelFormat()) ||
                     p->glimmerLossy(s.kernelFormat());
      ++quantized;
    }
  }
  unit.fused = count == 1 && quantized > 1 && projections.front()->destination == FloatOutput::BFloat16 &&
               !projections.front()->planOutputs();
  unit.keepDecodeMatrix = unit.fused && projections.front()->keepDecodeMatrix;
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
          .lightDecode = shape.lightDecode,
          .registerTakes = shape.registerFormats,
          .weightBits16 = shape.weightBits16,
          .decodeInt8Takes = shape.rotated && shape.decodeInt8Formats,
          .prefillInt8Takes = shape.prefillInt8Formats,
          .q4kPrefill = shape.q4kCandidate,
          .prefillInt8Sixteens = shape.prefillInt8Sixteens,
          .prefillInt8Lossy = shape.prefillInt8Lossy};
}

SplitChoice splitsFor(const SplitLaw &law, uint32_t n, uint32_t k, uint32_t rows, uint32_t bits16, uint32_t cores,
                      Passes passes) noexcept {
  if (const TierLaw *tiers = std::get_if<TierLaw>(&law)) return {tierSplits(n, k, cores, *tiers), false};
  return waveSplits(std::get<WaveLaw>(law), n, k, rows, bits16 ? bits16 : kMostWeightBits16, cores, passes);
}

// Whether Muse Glimmer's uniform Q4_K chunk of `w` runs the int8 prefill tile:
// on a grid of q4kInt8FromTiles 32 x 32 tiles a core at least, one a 32 output
// columns and 32 rows (GGUF_PREFILL_INT8_ROWS), whatever their stacks, and over
// q4kInt8TailInputs inputs or more not from q4kInt8TailFromTiles to below
// q4kInt8TailToTiles a core, counted in half tiles of 16 rows
// (GGUF_FRAGMENT_ROWS): a row tile of 16 rows or fewer takes about half the
// time of a full one, as its rows past the chunk's read the last row again.
bool q4kInt8Fills(const KernelCalibration &calibration, LinearWorkload w) noexcept {
  const ProjectionCalibration &law = calibration.projection;
  const uint64_t columns = w.matrix.outputSize / 32, cores = calibration.cores,
                 tiles = columns * ((w.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS),
                 halves = columns * ((w.rows + GGUF_FRAGMENT_ROWS - 1) / GGUF_FRAGMENT_ROWS);
  const bool tail = law.q4kInt8TailInputs && w.matrix.inputSize >= law.q4kInt8TailInputs &&
                    halves >= 2 * uint64_t{law.q4kInt8TailFromTiles} * cores &&
                    halves < 2 * uint64_t{law.q4kInt8TailToTiles} * cores;
  return tiles >= uint64_t{law.q4kInt8FromTiles} * cores && !tail;
}

// Whether a chunk of `w` of Muse Glimmer's lossy formats (UnitFormats::prefillInt8Lossy) runs the int8 prefill tile:
// in glimmerLossyFromRowTiles of its 32-row tiles at least. Its decode pass reads and writes each weight once a chunk,
// at the memory's rate, and the tile saves time a weight a row tile at the int8 rate; both scale with the cores, so
// the pass is won back after one count of row tiles on any GPU of a family, however many tiles a core the grid holds.
bool glimmerLossyFills(const KernelCalibration &calibration, LinearWorkload w) noexcept {
  const uint32_t rowTiles = (w.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  return rowTiles >= calibration.projection.glimmerLossyFromRowTiles;
}

// The configuration in bf16 activations (bf16Projection), then with int8
// activations on the plan's last choice: a plan of more rows than one tile
// holds runs the int8 prefill tile, unsplit, where its work takes the int8
// prefill paths and the tile takes the unit (kApple10Projection's prefillInt8
// has its timings), and a staged plan runs the int8 decode tiles where they
// take the unit and its plan (decodeInt8), at the plan's storage rows, splits
// and passes; a plan past the decode tiles' rows, where they take it, on the
// staged tile's configuration of its rows, which is that of 128
// (stagedRowGroups): a decode step's of a rotated PQ2_0 unit, which so keeps
// int8 activations however many lanes share its step.
LinearConfig selectProjection(const KernelCalibration &calibration, Int8Activations int8Activations, StepKind step,
                              LinearWorkload w, const UnitFormats &unit, std::span<const UnitFormats> pairTensors) {
  const LinearConfig config = bf16Projection(calibration, step, w, unit, pairTensors);
  if (int8Activations == Int8Activations::Off) return config;
  const bool decodeTiles = w.rows <= decodeTileRows(calibration.projection, step);
  if (!decodeTiles && int8PrefillPaths(calibration, int8Activations, step) && unit.prefillInt8Takes &&
      (!unit.q4kPrefill || q4kInt8Fills(calibration, w)) &&
      (!unit.prefillInt8Lossy || glimmerLossyFills(calibration, w)))
    return {.tile = LinearTile::GgufPrefillInt8, .int8Sixteens = unit.prefillInt8Sixteens,
            .int8Lossy = unit.prefillInt8Lossy};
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
          .splits = latencySplits(p.matrixSplits,
                                  n / TRELLIS_OUTPUT_BLOCK * trellisBytesInFlight(bits16, trellisStaged(calibration)),
                                  k, calibration.memoryBytesPerSecond)};
}

// The plan of the shape's flags; where the register tile may run (it runs a
// unit of FourBitsOrMore), a unit of other formats or one it does not take
// stages, of the most bits per weight, whose partials weigh least against the
// weights, at the tile's floor: the most K partitions of each pass mode, since at one floor the law's split never
// falls with the bits per weight, never falls as the floor rises and never
// rises with the rows (a split's partials grow with its rows alone, the same
// in either pass mode);
// and a gate/up pair of one format, which its shape does not tell from one of
// two, in one pass: on the column tile at the rows that holds, else, a rotated
// PQ2_0 one, on the staged one-pass tile where it may and that holds its rows.
// With int8 activations on, a unit the int8 decode tiles take also has each
// staged configuration's int8 form where decodeInt8 takes it at its splits, or
// at the most fewer that keep whole PQ2_0 blocks, as a plan of the unit's own
// bits per weight may split; past the decode tiles' rows, where its plans stage
// in int8 alone (selectProjection), the int8 form of its rows' staged
// configuration, whose row groups grow with the rows.
std::vector<LinearConfig> decodeConfigurations(const KernelCalibration &calibration, Int8Activations int8Activations,
                                               StepKind step, LinearWorkload w, const UnitFormats &unit) {
  const ProjectionCalibration &p = calibration.projection;
  const uint32_t cores = calibration.cores, n = w.matrix.outputSize, k = w.matrix.inputSize;
  std::vector<LinearConfig> configurations{bf16Projection(calibration, step, w,
                                                          {.lightDecode = unit.lightDecode,
                                                           .registerTakes = unit.registerTakes,
                                                           .decodeInt8Takes = unit.decodeInt8Takes},
                                                          {})};
  // The column and matrix tiles at the most splits, a unit of the fewest bits
  // per weight; the matrix tile runs every plan it takes, but for the one-pass
  // pair's on the column tile. Past its first row group it or the prefill tile
  // does, by the bits of the unit's weights and by what the other tensor of a
  // pair holds (prefillTakes), neither of which the flags tell: both.
  if (runsMatrix(calibration, k, unit) && w.rows > kMatrixGroupRows)
    configurations = {{.tile = LinearTile::GgufMatrix}, {.tile = LinearTile::GgufPrefill}};
  if (configurations.front().tile == LinearTile::GgufColumn)
    configurations.front().splits = columnSplits(p.columnSplits, n, k, kLeastWeightBits16, cores);
  if (w.epilogue == LinearEpilogue::GateUp && w.rows <= GGUF_COLUMN_ROWS)
    configurations.push_back({.tile = LinearTile::GgufColumn,
                              .splits = columnSplits(p.columnSplits, n, k, kLeastWeightBits16, cores),
                              .oneGateUpPass = true});
  if (configurations.front().tile == LinearTile::GgufMatrix) {
    configurations.front().splits =
        matrixSplits(p.matrixSplits, w, kLeastWeightBits16, cores, calibration.memoryBytesPerSecond);
    return configurations;
  }
  if (registers(p.decodeRegister, FormatClass::FourBitsOrMore, tableTiles(w.rows), n / GGUF_TILE_COLUMNS, cores))
    configurations.push_back(staged(p, n, k, w.rows, 0, cores, Passes::Two));
  // One of several tensors may run the prefill tile where the shape's stages.
  const LinearConfig fused = bf16Projection(calibration, step, w, {.lightDecode = unit.lightDecode, .fused = true}, {});
  if (fused.tile == LinearTile::GgufPrefill && fused != configurations.front()) configurations.push_back(fused);
  if (w.epilogue == LinearEpilogue::GateUp && unit.decodeInt8Takes && cores >= p.onePassFromCores &&
      w.rows <= kMaximumPairRows)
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

// The fewest groups that compute no padding fragment, or short ones alone where
// those would leave cores idle, for their more threadgroups
// (kPrefillWholeFromThreadgroups).
uint32_t prefillWholeGroups(const KernelCalibration &calibration, uint32_t rows, uint32_t columns) noexcept {
  const uint32_t whole = gguf_prefill_most_whole_groups(rows);
  const uint64_t threadgroups = uint64_t{columns / GGUF_TILE_COLUMNS} * gguf_prefill_groups(rows, whole);
  return threadgroups < uint64_t{kPrefillWholeFromThreadgroups} * calibration.cores ? 0 : whole;
}

namespace {

// What the matmuls of the bf16 prefill tile ask of the memory for `format`
// weights that every whole row group reads anew, in percent of what it
// delivers; 0 on a device that reports no rate.
uint64_t prefillMemoryDemand(const KernelCalibration &calibration, uint32_t format) noexcept {
  if (!calibration.memoryBytesPerSecond) return 0;
  const uint64_t weightGroups = calibration.cores * calibration.projection.operationsPerSecond /
                                (uint64_t{2} * GGUF_PREFILL_GROUP_ROWS * 32);
  return 100 * weightGroups * quant_plane_bytes(format) / calibration.memoryBytesPerSecond;
}

} // namespace

uint32_t prefillWalk(const KernelCalibration &calibration, uint32_t format, uint32_t groups) noexcept {
  const uint64_t demand = prefillMemoryDemand(calibration, format);
  return groups <= (demand >= 200 ? 4U : demand >= 100 ? 3U : 2U) ? groups : 2;
}

// Weights that outrun the memory two groups side by side, and those that do by
// one and that the caches do not hold for the next. Those of fewer than 8 bits
// have no such kernels: the most any asks for, 6-bit ones 103% of what a 12-core
// M6 delivers, lost nothing on stages of their own.
bool prefillSharesStage(const KernelCalibration &calibration, uint32_t format, uint32_t rows, uint32_t columns,
                        uint32_t k) noexcept {
  const SharedStageLaw &law = calibration.projection.prefillSharedStage;
  const uint64_t demand = prefillMemoryDemand(calibration, format);
  const uint32_t groups = gguf_prefill_groups(rows, gguf_prefill_most_whole_groups(rows));
  const uint32_t tiles = (rows + GGUF_PREFILL_SHARED_ROWS - 1) / GGUF_PREFILL_SHARED_ROWS;
  const bool again = demand >= 200 ? groups > law.ownGroups
                                   : demand >= 100 && k / 32 * quant_plane_bytes(format) > law.cachedRowBytes &&
                                         groups > 2 * tiles;
  return again && quant_wide_format(format) &&
         uint64_t{tiles} * (columns / GGUF_TILE_COLUMNS) >= uint64_t{law.fromThreadgroups} * calibration.cores;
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

FloatPlan selectFloatPlan(const KernelCalibration &calibration, uint32_t rows, uint32_t outputSize, uint32_t formatId,
                          uint32_t inputSize) noexcept {
  const FloatTileCalibration &f = calibration.floatTile;
  const uint64_t tiles =
      uint64_t{floatTileRows(calibration, rows)} * ((outputSize + GGUF_FLOAT_NA_COLUMNS - 1) / GGUF_FLOAT_NA_COLUMNS);
  // The grid in half tiles per core.
  const uint32_t halves = formatId == GGUF_FMT_BF16                 ? f.bf16Halves
                          : formatId == QuantizedSegment::kFloat32 ? f.f32Halves
                                                                   : f.quantizedRowsHalves;
  const bool accelerator =
      tiles && 2 * tiles >= uint64_t{halves} * calibration.cores && floatAcceleratorRuns(rows, inputSize);
  return {accelerator ? FloatTile::NeuralAccelerator : FloatTile::Simdgroup,
          uint64_t{rows} * inputSize * sizeof(uint16_t) >= f.rowsFirstFromBytes};
}

uint32_t floatTileRows(const KernelCalibration &calibration, uint32_t rows) noexcept {
  const bool accelerators = calibration.matmulLanes == MatmulLanes::Quads;
  return accelerators && rows >= calibration.floatTile.minimumRows
             ? (rows + GGUF_FLOAT_NA_ROWS - 1) / GGUF_FLOAT_NA_ROWS
             : 0;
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
  // activationSuffix), in the formats quant_moe_int8_format takes, and its
  // gate/up pass decodes the gate and the up in one of them
  // (moe_expert_int8_<format>_gate_up): a block whose gate and up differ, as
  // an MLX target's bits a module may make them, keeps the bf16 passes, whose
  // simdgroups each decode their own tensor's format.
  const CompiledMoeRouting *routing = shape.compiledRouting();
  if (!routing || (routing->sharedSlices != 1 && routing->sharedSlices != 2) || !routing->activationSuffix.empty())
    return false;
  const auto takes = [](const BlockExpertProjection &p) {
    return p.routed.formatId == p.shared.formatId && quant_moe_int8_format(p.routed.formatId);
  };
  return !blocks.empty() && std::ranges::all_of(blocks, [&](const BlockMoeWeights *block) {
    return takes(block->gate) && takes(block->up) && takes(block->down) &&
           block->gate.routed.formatId == block->up.routed.formatId;
  });
}

bool moeGridLookupExperts(std::span<const BlockMoeWeights *const> blocks) noexcept {
  size_t lookups = 0;
  for (const BlockMoeWeights *block : blocks)
    for (const BlockExpertProjection *projection : {&block->gate, &block->up, &block->down})
      lookups += gridLookup(projection->routed.formatId);
  return 2 * lookups > 3 * blocks.size();
}

// On Apple10 and Apple11 the experts of every step run the matrix tile (below);
// on Apple9, and on every GPU in a target of oQh experts, the staged one:
// against the register tile, a 35B-shaped layer takes 16-42% less time on a
// 10-core M4 at one to four decode lanes of random routes; Apple9 GPUs of 11 to
// 40 cores are unmeasured. Its plans run 8-row tiles while a step's routes
// average at most one row per expert (rows * topK <= experts), where 8- and
// 32-row tiles take the same time, and 32-row tiles beyond, which stream an
// expert's weights once for up to 32 of its rows (its tiles run 8-, 16- or
// 32-row matmuls by their live rows, moe_live_rows). A decode step of four
// 16-row lanes routes up to 64 x topK times: past the experts, on 32-row tiles,
// from 33 rows of the 35B's and 122B's (top 8 of 256), 43 of Flint's (6 of 256)
// and 52 of Qwen3.8-Flash-Next's (10 of 512); either tile's grouped rows are
// the step's routes (MoeScratch). The router's float tile follows
// selectFloatPlan by its rows' format.
//
// A prefill chunk on the staged passes runs 32-row tiles however many routes
// its experts average. 64-row ones, which stream an expert's weights once for
// up to 64 of its rows, took longer where they ran, on the 20-core M5 Pro, in
// the one kind of target that keeps the staged passes on it, one of oQh experts:
// at 2,048 rows of the 35B's shape (64 routes an expert) a layer took 10.7% more
// time on them in oQh code T3 (T4 down), 9.0% more in T4 and 1.1% more in the
// 35B's GGUF formats (Q4_K, Q5_K and Q8_0), at 1,536 rows 6.5%, 4.3% and 3.0%
// more (macOS 26.5, 20 and 10 rounds in turn). The int8 passes' tile holds 32
// rows too (GGUF_PREFILL_INT8_ROWS), and so does the matrix tile's.
//
// Every step of bf16 rows, a prefill chunk's as a decode step's, runs the
// matrix tile on Apple10 and Apple11 (MoeConfig::matrixTile), a target's of oQh
// experts excepted: its lanes load each route's row where the step holds it, so no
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
// Up to MoeCalibration::matrixChainedRows (256) rows, of grid lookups
// gridChainedRows (16 on Apple10, 8 on Apple11), its gate/up and down passes
// run in one dispatch (MoeConfig::chainedPasses), where the down pass's
// threadgroups start beside the gate/up pass's last ones. Against the staged
// tile's passes, which a decode step of up to 64 rows ran chained, a layer of
// the 35B's shape, its rows blocks of 8 of different texts as lanes hold them,
// took between 6% less and 2% more time at 1 to 16 rows, 1.5% less on average,
// and 1-13% less at 20 to 64 in five sets of 3- to 8-bit formats on a 32-core
// M5 Max, between 9% less and 2% more, 4% less on average, and 1-18% less on a
// 16-core M5 Pro, and between 3% less and 1% more and 1-4% less on a 12-core
// M6. In IQ2_XS with IQ3_XXS it took 2-9% less at 1 to 16 rows, but 2-6% (2-6
// us) more at 2 to 4, and 7-14% less at 20 to 64 on the M5 Max, 3-14% and
// 11-18% less on the M5 Pro, and 2-7% and 14-19% less on the M6. A prefill
// chunk of up to 64 rows, whose staged passes ran apart, took 1-14% less in the
// former on the M5 Max and 2-12% on the M6, and in the latter 5-23% and 5-21%
// up to 32 rows.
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
// int8 prefill tile (int8PrefillPaths: a prefill chunk's, int8 activations on,
// Apple10 and Apple11; more rows than the decode tiles' 64) and the blocks'
// experts take the passes (MoeShape::int8Experts: af4g64 or af5g64, not Q8_0,
// which the dense tile alone takes), once its routes average
// kInt8PassRoutesPerExpert (6) or more an expert: the quantity that drives the
// passes' cost, not the chunk's rows. The 35B and the 122B (8 of 256) take them
// from 192 rows, Flint (6 of 256) from 256 and Flash-Next (10 of 512) from 308.
// At 192 and 256 rows they take as long as the bf16 plan (2% more on a 32-core
// M5 Max, as long to 3% less on a 12-core M6 and, against the passes apart on a
// 16-core M5 Pro, 5% less to 8% more from run to run, in af4g64), and with more
// routes an expert less: a layer of the 35B's shape on a prompt's routes 4-10%
// less in af4g64 and up to 8% less in af5g64 at 512 rows, 9-18 and 4-13% at
// 1,024, and 19-22 and 8-16% at 2,048 on the three. A later start would serve
// one of them at another's cost.
MoeConfig selectMoe(const KernelCalibration &calibration, Int8Activations int8Activations, StepKind step,
                    const MoeShape &shape, uint32_t routerFormat, uint32_t rows, MoeChaining chaining) noexcept {
  const uint64_t routes = uint64_t{rows} * shape.expertsPerToken;
  MoeConfig config;
  config.router = selectFloatPlan(calibration, rows, shape.experts, routerFormat, shape.hiddenSize);
  config.int8Passes = shape.int8Experts && int8PrefillPaths(calibration, int8Activations, step) &&
                      rows > kMaximumDecodeTileRows && routes >= uint64_t{kInt8PassRoutesPerExpert} * shape.experts;
  // The int8 passes and the matrix tile's: 32-row tiles that read the step's
  // rows in place.
  if (config.int8Passes || (calibration.matmulLanes == MatmulLanes::Quads && !shape.trellisExperts)) {
    config.expertTile = MoeExpertTile::M32;
    config.matrixTile = !config.int8Passes;
    const uint32_t downColumns = shape.hiddenSize / GGUF_TILE_COLUMNS;
    config.chainedPasses = config.matrixTile && chaining == MoeChaining::On &&
                           rows <= (shape.gridLookupExperts ? calibration.moe.gridChainedRows
                                                            : calibration.moe.matrixChainedRows) &&
                           downColumns <= MOE_CHAINED_MAX_DOWN_COLUMNS;
    // A down threadgroup's walk of K is short against its start: where the
    // grid keeps the cores busy anyway, each runs several column tiles in turn.
    const uint64_t downThreadgroups =
        uint64_t{rows} * shape.routesPerToken() / uint32_t(MoeExpertTile::M32) * downColumns;
    if (!config.chainedPasses && shape.expertIntermediateSize <= calibration.moe.wideDownInputs &&
        downThreadgroups >= uint64_t{calibration.moe.wideDownFromThreadgroups} * calibration.cores)
      config.downColumnTiles = kMoeDownColumnTiles;
    return config;
  }
  // A step of at most 8 rows reads them in place (MoePlan::narrow). Apple9
  // multiplies on the FP32 pipe that dequantizes, so its longer steps gather
  // their routed rows, the same bits: Qwen3.6-35B-A3B UD-Q4_K_M's 16-row decode
  // step took 19.18 ms so against 20.10 in place on 16-row tiles (80-core M3
  // Ultra).
  config.expertTile = routes <= shape.experts ? MoeExpertTile::M8 : MoeExpertTile::M32;
  // A decode step of at most the decode tiles' rows (kMaximumDecodeTileRows,
  // 64) chains its passes here too. On the 35B UD-Q4_K_M's shape and formats 40
  // layers took 0.68, 0.50 and 0.24 ms less a cycle at 8, 12 and 16 rows routed
  // as a verify block's (pooled; gguf-moe-benchmark chained) on a 10-core M4,
  // and at 24, 32, 48 and 64 rows of verify routes in lanes of 8 rows 0.47,
  // 0.09 +- 0.20, 2.88 and 1.77. On 8-row tiles it chains up to 32 rows: past
  // them (Qwen3.8-Flash-Next's 33 to 51, 10 routes a row of 512 experts) the
  // passes chained took 0.19-0.97 ms more a cycle at 48 rows on a 12-core M6 and
  // a 16-core M5 Pro, which then ran them; Apple9 is unmeasured there.
  config.chainedPasses = chaining == MoeChaining::On && step == StepKind::Decode && rows <= kMaximumDecodeTileRows &&
                         (config.expertTile == MoeExpertTile::M32 || rows <= uint32_t(MoeExpertTile::M32)) &&
                         shape.hiddenSize / GGUF_TILE_COLUMNS <= MOE_CHAINED_MAX_DOWN_COLUMNS;
  // A trellis block's passes (ops/MoE.cpp addTrellisExperts) gather every step, apart, on the tiles of whole 16-row
  // fragments: a decode step's 8-row tiles become 16-row ones, which hold each expert's routes of up to 16 rows as
  // one tile.
  if (shape.trellisExperts) {
    config.trellisStaged = trellisStaged(calibration);
    config.chainedPasses = false;
    if (config.expertTile == MoeExpertTile::M8) config.expertTile = MoeExpertTile::M16;
    config.trellisWide = config.expertTile == MoeExpertTile::M32 && rows >= calibration.moe.trellisWideRows;
  }
  return config;
}

} // namespace splash::ops
