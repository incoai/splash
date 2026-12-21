#pragma once

// Every measured constant of kernel selection, by GPU class and, where a
// measurement says so, by core range. The rules that read them are in
// KernelSelection.cpp; KernelCalibration::of is the only place that picks a
// row by the device's class.

#include "metal/DeviceCapabilities.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/MoE.h"
#include "ops/Weights.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <variant>

namespace splash::ops {

// A "from N" threshold nothing reaches (cores, pages, rows), and a register
// boundary every grid is below.
inline constexpr uint32_t kNever = UINT32_MAX;
inline constexpr uint32_t kAlways = UINT32_MAX;

// Where a GPU family's matmul2d(..., execution_simdgroup) leaves a product in a
// simdgroup's lanes (kernels/common/matmul_lanes.h). Apple10 and Apple11 run it
// on their neural accelerators, a lane holding runs of four of a row's columns
// (MatmulLaneQuads); Apple9 on the ALUs, its matrix operations sharing the FP32
// pipe, a lane holding pairs (MatmulLanePairs). A kernel is compiled for one
// layout, and on the other it permutes the product's rows and columns without a
// word. So the projections' and experts' matrix tiles, the GDN scan's blocks on
// the accelerators, the message gates' and the float projections' accelerator
// kernels and a prompt chunk's parts run where the family's lanes are quads
// alone, and relative attention runs the kernels of the family's layout; every
// rule that picks one reads the device's (KernelCalibration::of, by its class),
// and the plans refuse the others.
enum class MatmulLanes : uint8_t { Pairs, Quads };

// ---- K-split laws ---------------------------------------------------------

// K splits by tiers. A tier asks for more partitions, up to its `splits`,
// while the grid holds fewer than `threadgroupsPerCore` threadgroups per core
// and each partition would still keep `inputs` inputs; the split count
// doubles, in whole `partitionSteps` 32-input groups per partition, while some
// tier asks. Tiers ignore the batch width and serve the tiles with no
// residency step in their time: the register tile and Apple9's staged tile,
// whose partitions hold whole pairs (stagedTakesSplits).
struct SplitTier final {
  uint32_t threadgroupsPerCore;
  uint32_t inputs;
  uint32_t splits = 8;
};
struct TierLaw final {
  std::span<const SplitTier> tiers;
  uint32_t partitionSteps = 1;
};

// The Apple10 staged decode tiles' wave law. A threadgroup walks K / 32 /
// splits steps over a 64-column tile (a one-pass gate/up pair's 32 columns of
// both tensors). A core runs `resident` of them at once, so a grid runs in
// waves; from `saturating` per core a wave streams at DRAM's rate, so a first
// wave of fewer takes as long as one of that many; a later wave hides part of
// that latency and takes as long as at least `following`.
struct StagedOccupancy final {
  uint32_t resident, saturating, following;
};
struct WaveLaw final {
  // gguf_decode_<format>_m<rows> and gguf_decode_fused_m<rows>: two
  // simdgroups, 64 columns.
  StagedOccupancy tile;
  // gguf_decode_pq20_m<rows>_gate_up: one simdgroup, 32 columns of each
  // tensor.
  StagedOccupancy gateUpPair;
  // Partitions keep this many inputs, maximumSplits at most.
  uint32_t partitionInputs;
  uint32_t maximumSplits;
};
using SplitLaw = std::variant<TierLaw, WaveLaw>;

// Register tile against the staged tile for a plan of `tiles` table tiles
// (8 rows each, a decode lane's verify rows where it was measured), one to
// four (kRegisterTableTiles), the most the register tile holds (Linear.hpp,
// kMaximumRegisterRows), by the unit's FormatClass: register where
// 4 * columnTiles * tiles < belowQuarters * cores (in quarter threadgroups
// per core); kAlways where it takes the formats whatever the grid, 0 never.
inline constexpr uint32_t kRegisterTableTiles = 4;
struct RegisterBoundary final {
  std::array<std::array<uint32_t, kRegisterTableTiles>, kFormatClasses> belowQuarters;
};

// The column tile's K splits (decode plans of one or two rows). Its
// threadgroup of GGUF_COLUMN_COLUMNS columns streams in proportion to the
// bytes its lanes load a group, so a grid of g threadgroups of b sixteenths of
// a bit per weight splits while g * b < bits16PerCore * cores, into
// partitions of at least partitionInputs inputs, maximumSplits at most.
struct ColumnLaw final {
  uint32_t bits16PerCore;
  uint32_t partitionInputs;
  uint32_t maximumSplits;
};

// The matrix tile's K splits and its rows (bf16 plans of more rows than the
// column tile holds, on the GPUs whose row has the tile). A threadgroup keeps
// its threads' chunks in flight, eight weights of each of four columns a thread:
// GGUF_COLUMN_THREADS * 32 weights, 64 bytes a sixteenth of a bit per weight
// (matrixBytesInFlight). A grid of g threadgroups of one row group splits while
// g times those bytes fall short of what the device's DRAM delivers in
// latencyNanoseconds (KernelCalibration::memoryBytesPerSecond), one of several,
// whose products take longer than the weights they share, while it holds fewer
// than 1.5 threadgroups a core (KernelSelection.cpp matrixSplits), into
// partitions of at least partitionInputs inputs, maximumSplits at most; the oQh
// tile's threadgroups each keep a unit of 64 inputs of 16 columns in flight a
// simdgroup (KernelSelection.cpp trellisBytesInFlight); a device that reports no
// core count, which has no rate (DeviceCapabilities::classMemoryBytesPerSecond),
// runs unsplit.
struct MatrixLaw final {
  uint32_t latencyNanoseconds;
  uint32_t partitionInputs;
  uint32_t maximumSplits;
  // A plan of more rows than one of this tile's row groups runs the prefill
  // tile where that tile's row groups hold at least this many threadgroups a
  // core (prefillTakes): each of its simdgroups decodes a weight once for 48
  // rows and waits for no other, but its threadgroups are few and long.
  uint32_t prefillFromThreadgroups;
  // A unit whose weights decode for next to nothing (lightDecode) gains the
  // less by that, and one of 49 to 64 rows, whose two groups of 32 decode them
  // as often as this tile's: of at least deepInputs inputs, several groups of
  // either take it from this many.
  uint32_t lightFromThreadgroups, deepInputs;
  // Up to this many rows a byte of its weights a unit of at least deepInputs
  // inputs stays on this tile whatever its threadgroups: its time is the
  // memory's, of which the prefill tile's few threadgroups a core draw less; 0
  // none.
  uint32_t rowsPerByte = 0;
  // From this many inputs a plan whose last row group runs one fragment walks
  // its groups in blocks of two (matrixWalkGroups); kNever all in one.
  uint32_t pairedTailFromInputs = kNever;
};

// Where the bf16 prefill tile runs weights of 8 bits and more on a stage that
// its simdgroups share, for one reading of 128 rows
// (KernelSelection.cpp prefillSharesStage). On stages of their own every row
// group of GGUF_PREFILL_GROUP_ROWS rows reads the weights it multiplies, and at
// the GPU's matmul rate asks its memory for more than that delivers: 16-bit
// weights for 2.4 times as much on a 32-core M5 Max and 2.7 on a 12-core M6,
// 8-bit ones for 1.2 and 1.4. Row groups side by side read them once, as far as
// the caches hold them from one group to the next.
struct SharedStageLaw final {
  // Weights of which two groups side by side still ask for more than the memory
  // delivers share the stage in a plan of more row groups than this.
  uint32_t ownGroups;
  // Weights that one group asks too much of, but not two, share it where a row of
  // them is longer than this many bytes, the most the caches were seen to hold
  // for the next group, in a plan of more than twice as many row groups as the
  // shared stage has tiles of rows; kNever never.
  uint32_t cachedRowBytes;
  // The fewest threadgroups a core of the shared stage's grid, which are few and
  // long, that fill the GPU; on fewer the stages stay their own.
  uint32_t fromThreadgroups;
};

struct ProjectionCalibration final {
  // The bf16 operations a second of one core's matmuls, an addition and a
  // multiplication a weight and row: the GPU's peak over its cores.
  uint64_t operationsPerSecond;
  ColumnLaw columnSplits;
  SplitLaw registerSplits;
  SplitLaw stagedSplits;
  RegisterBoundary decodeRegister;
  // From this many cores the staged decode walks spread (LinearConfig::spread).
  uint32_t spreadFromCores;
  // From this many cores a rotated PQ2_0 gate/up pair, which no matrix tile
  // takes, may run in one pass.
  uint32_t onePassFromCores;
  // One unsplit table tile of rows (at most 8) of fewer bits per weight than
  // this, in sixteenths, runs the staged 16-row tile (sixteenRowLane); 0 never.
  uint32_t sixteenRowBelowBits16;
  // A staged plan on the decode tiles of a unit the int8 decode tiles take
  // (UnitFormats::decodeInt8Takes) runs them where it stores at least this
  // many rows (a 16-row plan counts 16).
  uint32_t decodeInt8FromRows;
  // The staged tile holds whole 8 rows, and plans of more than one tile's its
  // row groups that compute the fewest rows (stagedRowGroups).
  bool fineStagedRows = false;
  // A prefill chunk's plans of up to this many rows, of units the matrix tile
  // does not take, run the decode tiles at a decode step's configuration of
  // their rows (past one tile's the staged tile's row groups, stagedRowGroups),
  // and plans of more the prefill tiles (KernelSelection.cpp decodeTileRows).
  uint32_t prefillDecodeTileRows;
  // Longer prefill chunks of a unit the int8 prefill tile takes
  // (UnitFormats::prefillInt8Takes) run that tile, where the family's int8
  // matmul is faster than its bf16 one.
  bool prefillInt8;
  // The matrix tile's law. Where the device runs the tile (MatmulLanes::Quads,
  // the layout it is written for) it and the prefill tile take every bf16 plan
  // of more rows than the column tile holds, and the register and staged tiles
  // none but the int8 decode tiles' (decodeInt8). The oQh projections' matrix
  // tile splits by it on every family (trellisProjection).
  MatrixLaw matrixSplits;
  SharedStageLaw prefillSharedStage;
  // The bf16 prefill tile runs a projection of several formats in one dispatch
  // (gguf_prefill_fused), else in one a format.
  bool prefillFused;
  // The int8 prefill tile walks 16 row tiles down a column before the next from
  // this many inputs (KernelSelection.cpp int8PrefillWalk); kNever 8 at most.
  uint32_t int8LongWalkInputs = kNever;
  // Its threadgroups stack the row tiles of a chunk of 3, 5 or 7
  // (int8PrefillStack) where a row of stacks holds at least int8StackWaves
  // threadgroups a core or a core's share of the projection's weights is at
  // least int8WholeStackWeights of them; and those of an even count in weights
  // of a byte or more in pairs, 4 everywhere and more by the same waves or
  // int8PairStackWeights, in Q8_0 of at most int8PairQ80Inputs inputs.
  uint32_t int8StackWaves = kNever;
  uint32_t int8WholeStackWeights = kNever;
  uint32_t int8PairStackWeights = kNever;
  uint32_t int8PairQ80Inputs = kNever;
  // Minimum column tiles per core for one 48-row group on unsplit plain Q4_K decode.
  uint32_t q4kWideFromTiles = kNever;
  // Muse Glimmer 1.5's opt-in uniform Q4_K projections (UnitFormats::q4kPrefill)
  // run the int8 prefill tile only on a grid of at least this many of its
  // 32 x 32 tiles a core, else the plan of bf16 activations.
  uint32_t q4kInt8FromTiles = kNever;
  // Nor, over at least q4kInt8TailInputs inputs, on a grid that spills a tail
  // past the threadgroups the cores hold at once: from q4kInt8TailFromTiles to
  // below q4kInt8TailToTiles of those tiles a core, counted in the 16-row
  // fragments the tile computes (GGUF_FRAGMENT_ROWS); none for 0.
  uint32_t q4kInt8TailInputs = 0;
  uint32_t q4kInt8TailFromTiles = 0;
  uint32_t q4kInt8TailToTiles = 0;
  // Muse Glimmer 1.5's lossy formats (UnitFormats::prefillInt8Lossy) run the int8 prefill tile, after a decode pass
  // over the whole matrix, only on chunks of at least this many of its 32-row tiles, else the plan of bf16
  // activations: the pass costs a weight what the tile saves a weight over that many row tiles.
  uint32_t glimmerLossyFromRowTiles = kNever;
};

struct FloatTileCalibration final {
  // Where the family has neural accelerators (MatmulLanes::Quads): the
  // accelerator tile's fewest rows, and the grid it needs in half tiles
  // per core for BF16 values, F32 values and a quantized format's rows.
  uint32_t minimumRows;
  uint32_t bf16Halves, f32Halves, quantizedRowsHalves;
  // The bytes of input rows from which either tile's grid lies with its row
  // tiles on x (selectFloatPlan); kNever never.
  uint32_t rowsFirstFromBytes = kNever;
};

// The dense bf16 projections' tile rule (DenseLinear.cpp), its grids in half
// 64 x 64 output tiles per core: a projection of at least wideInputs inputs
// runs 64 x 128 tiles from wideFromHalves, and one of fewer than
// eightBelowHalves (or of one row tile) runs 64 x 64 tiles on eight
// simdgroups.
struct DenseTileCalibration final {
  uint32_t eightBelowHalves;
  uint32_t wideInputs, wideFromHalves;
};

// The dense attention tile of a decode step of several lanes on a GPU family,
// by which the device picks the step's splits (kernels/shared/
// attention_splits.metal): its costs, each a threadgroup's or a core's, fitted
// to forced splits over layers of distinct K/V.
struct DecodeTileCosts final {
  // The tile's threadgroups the GPU keeps resident, every four cores (its
  // registers' and threadgroup memory's share of a core, which need not be a
  // whole number of threadgroups): past them a split waits for a later wave.
  uint32_t residentPerFourCores = 0;
  // A split's fixed time: the dispatch's launch, its tile's staging, and its
  // partials' publish and arrival (ns).
  uint32_t splitNs = 0;
  // A page's time for a threadgroup alone on the GPU, and what it takes more
  // for each other of its wave's on its core (ns).
  uint32_t pageNs = 0;
  uint32_t corePageNs = 0;
  // The pages a threadgroup reads from which a step's waves lose their
  // synchrony (0: they keep it): past the resident threadgroups, a step of
  // threadgroups of `per` pages each takes per / (per + queuePages) of its
  // time as a queue's.
  uint32_t queuePages = 0;
};

// A prompt chunk's part on a GPU family, of heads of 256 dimensions
// (chunk_attention_tile.h), or relative attention's, its costs as if of such
// heads (relative_attention_part.h), fitted to forced splits (chunkSplits,
// AttentionPlanning.hpp): its threadgroups the GPU keeps resident, every four
// cores; and in ns a split's fixed time, a page's for a threadgroup alone on
// its core and what each other one there adds to it, the combine of a split in
// its rows' reduce, and that reduce's dispatch, which the chunk's others wait
// for.
struct ChunkPartCosts final {
  uint32_t residentPerFourCores = 0;
  uint32_t splitNs = 0;
  uint32_t pageNs = 0;
  uint32_t corePageNs = 0;
  uint32_t combineNs = 0;
  uint32_t reduceNs = 0;
};

struct AttentionCalibration final {
  // A dense tile of a sequence of tiles, a prompt chunk's or a 9- to 16-row
  // lane's, takes one history split per this many pages its rows read.
  uint32_t pagesPerSplit;
  // From this many pages each split of the longest tile or lane reads, a
  // dense split over INT8 pages scores INT8 queries (PagedAttention.cpp).
  uint32_t int8QueriesFromPages;
  // A part's costs (chunk_attention_tile.h), of heads of 256 dimensions, which
  // the splits of a dense prompt chunk's sequences follow (chunkSplits). A GPU
  // without them runs the chunk in the decode step's tiles, and so does every
  // family whose lanes are not quads, the parts' layout (PagedAttention::plan
  // refuses a row that gives it costs).
  std::optional<ChunkPartCosts> chunkPart;
  // The same through block lists (sparse_chunk_tile.h), a page's costs those of
  // a step of a list, SPLASH_ATTENTION_CHUNK_LIST_STEP blocks.
  std::optional<ChunkPartCosts> chunkListPart;
  // The keys and values of a KV head, in bytes, that a chunk's pass reads
  // (AttentionPlan::passPages), or a split of a chunk of fewer parts
  // (chunkRuns): what the GPU's caches hold while every part of the head reads
  // them. 0 bounds neither and reads every history in one pass.
  uint32_t chunkPassBytes;
  // A part's costs of relative attention (RelativeAttention::plan), a prompt
  // chunk's and a decode step's alike.
  ChunkPartCosts relativePart;
  DecodeTileCosts denseDecodeTile;
  // A sparse plan's tiles run in parts (PagedAttention::plan); one of verify
  // lanes takes splits filling this many threadgroups a GPU core where the
  // device is known (`cores`), no more.
  uint32_t sparseVerifyThreadgroupsPerCore;
  // The device's GPU cores (KernelCalibration::cores), which a decode step's
  // attention fills (PagedAttention::addStepSplits) and by which relative
  // attention takes its splits (RelativeAttention::plan); 0 in a row no device
  // made, by which no decode step of several dense lanes plans.
  uint32_t cores = 0;
  // The device's matmul lanes (KernelCalibration::matmulLanes), which pick
  // relative attention's kernels and whether a prompt chunk may run in parts;
  // the attention plans take the row alone, so KernelCalibration::of gives it
  // here as it gives `cores`. A row no device made has Apple10's.
  MatmulLanes matmulLanes = MatmulLanes::Quads;
};

// The MoE expert passes' tiles (selectMoe).
struct MoeCalibration final {
  // The most rows of a step that chains its two passes in one dispatch on the
  // matrix tile (MoeConfig::chainedPasses), which the bf16 passes run where the
  // family's lanes are quads (MoeConfig::matrixTile), the second of experts in
  // the grid lookup formats (MoeShape::gridLookupExperts): the family's
  // (KernelCalibration::of).
  uint32_t matrixChainedRows = 0, gridChainedRows = 0;
  // The down threadgroups a core, of one column tile each over the full
  // expert tiles a step's routes fill, from which a threadgroup of the matrix
  // tile runs kMoeDownColumnTiles of them in turn (MoeConfig::downColumnTiles),
  // and the widest intermediate size, a down tile's walk of K, of which it does.
  uint32_t wideDownFromThreadgroups = 256;
  uint32_t wideDownInputs = 1024;
  // The rows from which a target's oQh experts run strips of 32 columns on
  // 32-row tiles (MoeConfig::trellisWide): the family's (KernelCalibration::of).
  uint32_t trellisWideRows = kNever;
};

// The DFlash2 draft's decode kernels: the threadgroups every four cores keep
// resident of its top-16 pass, which a step's (lane, proposal position) rows'
// shards share (DraftSelector::shards). kNever: no share binds, each takes
// the most.
struct DraftKernelCalibration final {
  uint32_t topThreadgroupsPerFourCores;
};

struct GdnKernelCalibration final {
  // A decode step's GDN threadgroups (kernels/decode/gdn.metal), a value head
  // of a lane each: the simdgroups each takes where the step's threadgroups
  // are no more than the GPU's cores, a core each (GDN::decodeSimdgroups);
  // eight where they share cores.
  uint32_t ownCoreSimdgroups;
  // The rows a core from which a run of a prompt's scan runs in blocks
  // (ExecutionPlans::gdnPrefill): the pass that solves them takes about as long
  // on every GPU, the scan by tokens a time its cores share. The blocks'
  // products run on the neural accelerators where the family's lanes are quads,
  // else on the ALUs (GdnPrefillPlan::accelerators).
  uint32_t prefillBlockRowsPerCore;
};

// A mix norm of decode's rows (ops::HyperConnection::addNorm), a threadgroup
// per stream of a group of rows: groups of one row while the mix's
// threadgroups of one row are no more than this many a core, else of two
// (HyperConnection::normGroupRows).
struct HyperNormCalibration final {
  uint32_t rowThreadgroupsPerCore;
};

// The message gates' kernels, splits and tiles (ops::MessageGate::plan), by a
// call's gated rows a core: its rows times its gates.
struct MessageGateCalibration final {
  // BF16 gates run on the neural accelerators' kernels from these rows, where
  // the family's lanes are quads.
  uint32_t matrixFromRows;
  // The down projection's splits: as many as bring its workers, a threadgroup
  // of the simdgroup matrix kernels or a simdgroup of the accelerators', to
  // this many a core, up to the most that few rows repay.
  uint32_t workersPerCore;
  uint32_t mostSplits;
  // From these rows the simdgroup matrix kernels run the rest in whole tiles
  // of 16 rows, below them in slices of tiles of 8.
  uint32_t wholeFromRows;
};

// Every measured constant of kernel selection for one device.
struct KernelCalibration final {
  // DeviceCapabilities::plannedGpuCores.
  uint32_t cores;
  // The family's, by its GPU class: what of the kernels written for one layout
  // the device runs.
  MatmulLanes matmulLanes;
  ProjectionCalibration projection;
  FloatTileCalibration floatTile;
  DenseTileCalibration denseTile;
  AttentionCalibration attention;
  MoeCalibration moe;
  DraftKernelCalibration draft;
  GdnKernelCalibration gdn;
  HyperNormCalibration hyperNorm;
  MessageGateCalibration messageGate;
  // The memory rate of the device's class (DeviceCapabilities::memoryBytesPerSecond: a plain read in bytes a
  // second, by GPU family and core count), which the laws take per core over `cores`; 0 for a device that reports
  // no core count.
  uint64_t memoryBytesPerSecond = 0;

  [[nodiscard]] static KernelCalibration of(const DeviceCapabilities &device) noexcept;
};

// ---- Projections ----------------------------------------------------------

// Register tile (128 threads, four threadgroups a core). Below one wave K
// splits down to 256 inputs (whole coefficient units, quant_register_unit),
// below eight waves to 1024, shrinking the last wave's tail (40-core M3 Max).
// A grid eight partitions leave under three threadgroups per core takes
// sixteen of 512 inputs: 11-17% less time on Flash-Next's Q8_0 320 x 10240
// (20-core M5 Pro); eight take up to 21% more on a 10-core M4.
inline constexpr SplitTier kRegisterTiers[] = {{4, 256}, {32, 1024}, {3, 512, 16}};
// Apple10 and Apple11 split the register tile below one wave only to two
// threadgroups per core: at 4-16 rows Inkling-2-Mini's k (1024 x 2304, 16
// column tiles) took 15-27% less time on four partitions than on the eight
// four threadgroups ask on a 32-core M5 Max (af4g64, af8g64, Q4_K, Q6_K at 16
// rows; Q8_0 2% more at 4 and 8 rows, 9% less at 16) and 10-11% less on a
// 20-core M5 Pro (af8g64, Q8_0; Q4_K the same), and the DFlash2 draft's
// [576 x 2304] 2-14% less on a 16-core M5 Pro, where Inkling's own grids
// split as before.
inline constexpr SplitTier kApple10RegisterTiers[] = {{2, 256}, {32, 1024}, {3, 512, 16}};

// The column tile splits K only while its threadgroups times their bits per
// weight hold fewer than 4.5 a core (fewer threadgroups than cores in 4-bit
// formats, half as many in 8-bit), into partitions of at least 512 inputs (two
// groups a simdgroup), eight at most: where it splits, every split measured
// takes less time, and where it does not, none measured takes less on both
// M5 GPUs. A [320 x 10240] projection (Qwen3.8-Flash-Next's hyper-connection
// down, 10 threadgroups) on a 16-core M5 Pro took 24-29% less time on two
// partitions in Q4_K and af4g64 (30-34% on four). At one threadgroup a core
// the two GPUs disagree, a core of the 16-core M5 Pro streaming 17.6 GB/s
// against 13.3 on the 32-core M5 Max: a [512 x 5120] projection took 15-24%
// less time on two partitions in Q4_K and af4g64 on the M5 Pro, Inkling-2-
// Mini's k (1024 x 2304) 0-8% more on two on the M5 Max (Q4_K 2%, af4g64 0%);
// so neither splits. Q8_0 at 0.6 threadgroups a core took 17% less on two on
// the M5 Pro (320 x 10240), BF16 at 0.6 17% more, and neither splits.
// Inkling-2-Mini's projections split on no GPU of 10-32 cores, where every
// split measured lost (its k 4-12% more on two partitions on the M5 Pro, at two
// threadgroups a core); its 4-bit k splits in two from 40 cores, its k in every
// format but BF16 from 64, and on 80 its 4-bit k in four and its 4-bit k|v and
// o in two.
inline constexpr ColumnLaw kColumnLaw{.bits16PerCore = 72, .partitionInputs = 512, .maximumSplits = 8};

// The matrix tile's grid keeps the DRAM busy from about 600 ns of its rate in
// flight: on a 12-core M6 (160 GB/s, 96 KB) every projection of Inkling-2-
// Mini of 32 threadgroups or more ran fastest or within 2% of it unsplit at 3
// to 16 rows, its k (32 threadgroups) in IQ3_XXS among them (100 KB in
// flight), where two partitions took 17% more. Partitions keep two groups a
// simdgroup. Over several row groups the best split took 14% more time than
// none on the mean of 122 grids of 1.5 threadgroups a core or more on a 32-core
// M5 Max and 18% more of 59 on a 12-core M6, and on 15 smaller ones on the M5
// Max the fewest partitions that reach 1.5 a core took 2% more than the best,
// none up to 88% more.
//
// The prefill tile's threadgroups fill the cores from six a core, as the staged
// tile's do (StagedOccupancy::saturating): on smaller grids it took 1.9, 2.3
// and 2.0 times as long as this tile on the mean of 138 on a 32-core M5 Max, 36
// on a 16-core M5 Pro and 46 on a 12-core M6. From six on it took 7%, 13% and
// 9% less on the mean of 343, 169 and 177, several groups of 4096 inputs and
// more aside that hold light units or 49 to 64 rows: those took 2%, 6% and 5%
// more on 6 to 28 threadgroups a core (136, 39 and 51 grids; the 27B's down
// projection in Q8_0 at 64 rows 53% more on the M5 Pro), and 3%, 5% and 8% less
// from there (67, 64 and 44). The grids hold 40 to 512 rows, on the M6 to 256.
// The 27B's fused projections of two and three formats (16640 and 14336 columns
// of 5120 inputs, 40 to 512 rows) took 5% less on the M5 Max, its CPU idle, on
// the mean of 28 grids in three mixes, 18% less to 4% more, and on the M6 11%
// less on the mean of 24 in one, 6-15% less. What the law picks came within
// 1.0%, 0.4% and 1.2% of the better tile on the mean of all 684, 308 and 318
// grids of one format, 23% at worst.
inline constexpr MatrixLaw kMatrixLaw{.latencyNanoseconds = 600,
                                      .partitionInputs = 512,
                                      .maximumSplits = 8,
                                      .prefillFromThreadgroups = 6,
                                      .lightFromThreadgroups = 28,
                                      .deepInputs = 4096};

// Apple9's staged tile takes the register tile's tiers of eight partitions:
// over the 27B and 35B dense shapes they come within 0-9% of each shape's
// fastest split on a 40-core M3 Max, where a fitted tier was up to 50% slower.
inline constexpr std::span<const SplitTier> kApple9StagedTiers = std::span(kRegisterTiers).first(2);

// The wave law: time per byte steps up past 10 of the tile's threadgroups per
// core and 16 of the pair's (`resident`); `saturating` and `following` are a
// grid search's fit to every measured case's fastest split (32-core M5 Max,
// 20-core M5 Pro, 12-core M6), when the 27B's projections ran this tile, where
// its choice was at most 65 us a call from the fastest. Staged partitions keep
// 512 inputs, eight at most. Since 1.9.0 the matrix and prefill tiles run
// every bf16 plan of K 256 and more on Apple10 and Apple11 (runsMatrix): the
// law splits rotated PQ2_0 units, the int8 decode tiles' and their one-pass
// pairs', and units of fewer inputs, which no shipped model has.
inline constexpr WaveLaw kApple10StagedLaw{
    .tile = {10, 6, 2},
    .gateUpPair = {16, 10, 3},
    .partitionInputs = 512,
    .maximumSplits = 8,
};
static_assert(kApple10StagedLaw.tile.resident >= kApple10StagedLaw.tile.saturating &&
                  kApple10StagedLaw.gateUpPair.resident >= kApple10StagedLaw.gateUpPair.saturating,
              "a full wave streams at DRAM's rate");

// Apple9 decodes on the register tile but for a unit whose quantized segments
// are all GridLookup, or Q2_K from two table tiles: staged, those take 6-21%
// less time on a 40-core M3 Max (Q2_K 24-33% at two and four tiles), and at
// three, 24 rows, 4-5% less (IQ3_XXS) and 12% less (Q2_K) on a 10-core M4.
inline constexpr RegisterBoundary kApple9DecodeRegister{{{
    {0, 0, 0, 0},                   // GridLookup
    {kAlways, 0, 0, 0},             // GridLookupOrQ2K
    {kAlways, kAlways, kAlways, kAlways},  // UnderFourBits
    {kAlways, kAlways, kAlways, kAlways},  // FourBitsOrMore
}}};

// Apple10 decodes on the register tile where the grid, a threadgroup per 64
// columns (a one-pass gate/up pair's too) and lane, holds fewer than 1.5
// threadgroups per core, 0.75 under four bits per weight: there the staged
// tile's 64 threads per column tile issue too few loads. The register tile's
// time grows with lanes and decode: one lane takes 13-43% less below the
// bound, up to 20% more at 1.25 under four bits (32-core M5 Max).
inline constexpr RegisterBoundary kApple10DecodeRegister{{{
    {3, 3, 3, 3},  // GridLookup
    {3, 3, 3, 3},  // GridLookupOrQ2K
    {3, 3, 3, 3},  // UnderFourBits
    {6, 6, 6, 6},  // FourBitsOrMore
}}};

// Decode tiles walking K in lockstep all fetch the same fresh input slice on
// their critical paths; starting each column tile at its own step lets most
// find it brought in by others: the 27B decodes 4-10% faster on a 40-core M5
// Max, a 12-core M6 and Apple9 no faster. 16 lies between the measured 12
// and 20.
inline constexpr uint32_t kApple10SpreadFromCores = 16;

// From as many cores a rotated PQ2_0 gate/up pair may run in one pass, each
// simdgroup staging both tensors, where the wave law takes it: measured on the
// 27B's pair in bf16 activations, which took 8-9% less time on a 40-core M5
// Max, 2-11% more on a 12-core M6.
inline constexpr uint32_t kApple10OnePassFromCores = 16;

// One lane of a projection whose quantized segments store fewer than 4.5
// bits per weight together runs unsplit on the staged 16-row tile, the second
// lane of its storage padding: the 8-row tile's bits (gguf-projection checks
// it) in less time at every grid, as no measured format there has a
// residency step: IQ2, IQ3 and Q3_K take 3-6% less a wave on a 16-core M5 Pro
// and a 32-core M5 Max, and a 27B UD-IQ3_XXS lane decodes 3.3-3.6% faster on
// a 12-core M6. Split, the padding lane's partials double the traffic. An
// unsplit gate/up pair runs it where both its tensors' own plans do. A lane
// of more bits keeps 8 rows: those projections run the matrix tile since
// 1.9.0, and the 16-row tile's residency step went with them.
inline constexpr uint32_t kApple10SixteenRowBelowBits16 = 72;

// Rotated PQ2_0 units decode in int8 activations on Apple10 and Apple11,
// whose neural accelerators multiply int8 operands, from 16 rows: the 8-row
// int8 matmul takes about twice the 16-row one's time, so one lane's split
// 8-row plans keep bf16.
inline constexpr uint32_t kApple10DecodeInt8FromRows = 16;

// Apple9 GPUs of up to this many cores (the base M3 and M4) take the 10-core
// M4's rows, larger ones the 40-core M3 Max's; the boundary is unmeasured.
inline constexpr uint32_t kApple9SmallGpuCores = 10;

// Apple9 runs plans of up to 192 rows, a prefill chunk's as a decode step's, on
// the staged tile, past one tile's 56 rows on its row groups (stagedRowGroups),
// split as a grid of as many times the columns. On a 10-core M4 those took, at
// 57 to 192 rows, 0.78 to 1.02 of the prefill tile's time on projections of 8
// column tiles a core or more (the 27B's gate and up, down and output), 0.72 to
// 0.99 at 3.2 (the 35B's output) and 0.33 to 0.96 at fewer than one ([512 x 2048],
// [320 x 10240]). A projection of several tensors takes the prefill tile from 57
// rows (bf16Projection), a dispatch a format where they would take one a tensor:
// over the 35B's GDN input at its width, a half, a quarter and an eighth of it
// (its grid on 10 to 80 cores) their best split took 1 to 51% more time at 64 and
// 80 to 192 rows and 2 to 9% less at 72. Larger GPUs are unmeasured.
inline constexpr uint32_t kApple9PrefillDecodeTileRows = GGUF_FINE_STAGED_ROWS;
// On Apple10 and Apple11 a chunk of more than 64 rows runs the int8 prefill tile
// where that takes its unit, and the few units the matrix tile does not take
// the bf16 one. At 65 to 128 rows the matrix tile ran Q8_0 projections of 640
// columns or fewer faster than the int8 tile and took 1.1-1.6x as long from
// 2048 (12-core M6), so no one row count holds for every width; both have
// changed since and have not been compared again.
inline constexpr uint32_t kApple10PrefillDecodeTileRows = GGUF_ROW_GROUP_ROWS;

// A bf16 prefill dispatch whose row groups would hold fewer threadgroups a core
// than this runs short row groups alone (prefillWholeGroups), whose grid holds
// up to twice as many. On a 32-core M5 Max and a 12-core M6 (Q8_0 and Q4_K over
// 64 to 2048 columns, 80 to 2048 rows) they took 3-18% less time than the
// fewest groups on all 62 grids of less than 6, 13% on the mean, and on the 18
// of more 12% less to 24% more, 5% more on the mean. On a 10-core M4, over eight
// shapes in 4 to 8 bits, every limit from 3 to 8 came within 0.1% of the best on
// the mean, and 12 took 1.7% more, up to 30% at 33 to 48 rows.
inline constexpr uint32_t kPrefillWholeFromThreadgroups = 6;

// Apple9's matmuls ask its memory for 0.8 times what that delivers in 16-bit
// weights: the prefill tile keeps its own stages there, on which they took 3-34%
// less time than on the shared one on a 10-core M4 (bf16, over the 27B's gate/up
// and down projections at 144 to 2048 rows; F16 reads as many bytes and was not
// timed). It keeps a dispatch a format: in one dispatch, under shader validation
// on that M4, two sets of three formats summed wrong. Q2_K, IQ2_XS and IQ1_S, one
// set of 55, did in the short row groups of every run, as one set did on the
// decode tile's row groups (Linear::addGgufStaged); Q8_0, BF16 and Q4_K did in 47
// of 3,216 cases, in whole groups of 48 rows too. None of the 55 did without
// validation.
inline constexpr ProjectionCalibration kApple9Projection{
    .operationsPerSecond = 400'000'000'000,
    .columnSplits = kColumnLaw,
    .registerSplits = TierLaw{kRegisterTiers},
    .stagedSplits = TierLaw{kApple9StagedTiers, 2},
    .decodeRegister = kApple9DecodeRegister,
    .spreadFromCores = kNever,
    .onePassFromCores = kNever,
    .sixteenRowBelowBits16 = 0,
    // Apple9's matrix operations share the FP32 pipe and multiply int8 at
    // 0.9x their bf16 rate (40-core M3 Max, measured): it keeps bf16
    // activations in decode and prefill, end to end unmeasured.
    .decodeInt8FromRows = kNever,
    .fineStagedRows = true,
    .prefillDecodeTileRows = kApple9PrefillDecodeTileRows,
    .prefillInt8 = false,
    // Apple9 runs no matrix tile but the oQh projections' (trellisProjection),
    // whose staged strips split by Apple10's law, unmeasured here.
    .matrixSplits = kMatrixLaw,
    .prefillSharedStage = {.ownGroups = kNever, .cachedRowBytes = kNever, .fromThreadgroups = 0},
    .prefillFused = false,
};
// The int8 prefill tile's stacks (int8PrefillStack), each against one row tile a
// threadgroup on the 32-core M5 Max, whose widths stand for other core counts.
// Whole chunks of 3, 5 and 7 row tiles, over 19 widths of 5120 to 17408
// columns: from 12 threadgroups a core af4g64, af5g64 and Q8_0 took up to 14%
// less time and at most 2% more, af8g64 12-22% less. At 8 to 11.2 a core the
// first three took up to 11% more at K 2048 and 5120 (whether or not the cores
// divide them: 10 a core +8%, 8.25 +2%), which the rule leaves unstacked, as it
// does af8g64 of K 5120, which took 4-24% less there.
// Where K is deep they pay from fewer: 8 and 10 a core of K 17408 took up to
// 34% less time in the four formats (one of 24 chunks 8% more), 5 and 6, 2.7
// and 3.2 Mi weights a core, 7% less to 14% more. On the 12-core M6 K 17408
// took 0-36% less in the four formats at 8 (4.3 Mi) to 13 a core, and af4g64 at
// 6.7 (3.5 Mi) 6% more at 3 row tiles and 21-25% less at 5 and 7.
inline constexpr uint32_t kApple10Int8StackWaves = 12;
inline constexpr uint32_t kApple10Int8WholeStackWeights = 4 << 20;
// Pairs in 8-bit weights over 50 shapes of K 2048 to 17408 at 1 to 14
// threadgroups a core, 192 to 2048 rows: the 19 the rule pairs took 2.5% less
// time on average, 10 of 91 readings over 2% more (at most 7%, 4096 x 8192 at
// 256 rows), and the 31 it leaves 0.9% more. Pairs do not change how many
// threadgroups a chunk has, so few columns alone do not lose; a small share of
// the weights does, as Q8_0 of K 2048 at 2 to 10 a core, up to 15% more. Given
// up below both bounds: from 512 rows 1-6% on af8g64 of K 4096 to 6144 at 5 and
// 6 a core (the 27B's 5120 x 6144, 0.94 Mi weights a core, 2-3%).
inline constexpr uint32_t kApple10Int8PairStackWeights = 1 << 20;
// 16-bit weights on stages of their own, four row groups side by side, took
// 17-46% less time than on the shared stage at 144 to 192 rows over the 27B's
// gate/up and down projections on a 32-core M5 Max, and from 256 rows 23-39%
// more; on a grid of at most 2.5 shared threadgroups a core 23-39% less, on one
// of four 3-5% more. The ten 8-bit formats took 4-14% less at 256 to 2048 rows
// of 17408 inputs.
inline constexpr SharedStageLaw kApple10SharedStage{
    .ownGroups = 4, .cachedRowBytes = kNever, .fromThreadgroups = 4};
// Muse Glimmer 1.5's uniform Q4_K projections on the int8 prefill tile against
// the plan of bf16 activations, on the 64-core M5 Ultra (65 to 1024 rows, medians
// of three runs of 25 rounds, every 16 rows to 321): from 16 of its 32 x 32
// tiles a core, 97 rows of the packed QKV (8704 x 6656) and 129 of the attention
// output and down (6656 x 4096, 6656 x 19968 and its 17408 inputs beside the
// Neural Engine), the tile took 2-28% less time, but for down's 209 to 288 rows
// (2-7% more) and QKV's 161 to 176 (within 1%); below it 8-43% more. Gate and up
// (19968 and 17408 x 6656) hold 25 tiles a core from 65 rows: 6% less to 4% more
// there, up to 26% less past.
inline constexpr uint32_t kApple10Q4kInt8FromTiles = 16;
// A core holds about 20 of those tiles at once (10 threadgroups of two): from
// 22 to 30 a core the grid runs a short second wave of threadgroups, each as
// long as the whole first one. Over the deep K of down (19968 and 17408
// inputs) such a tail took 2-6% more time than the plan of bf16 activations, at
// 209 to 288 rows on the 64-core M5 Ultra (three runs of 25 rounds, every 2 to
// 4 rows: 22.75 to 29.25 a core in 16-row halves), against 1-6% less at
// 193-208 (21.1) and 289-304 (30.9), where the plan's own time steps up; the
// shorter threadgroups of 4096 and 6656 inputs (the attention output, QKV and
// gate/up) hide it and took 3-21% less there. No walk of 1 to 9 row tiles, nor a
// stack of 2 to 9, took less time than that plan across the band.
inline constexpr uint32_t kApple10Q4kInt8TailInputs = 16384;
inline constexpr uint32_t kApple10Q4kInt8TailFromTiles = 22;
inline constexpr uint32_t kApple10Q4kInt8TailToTiles = 30;
// Muse Glimmer 1.5's lossy formats on the int8 prefill tile, decode pass and quantization included, against the plan
// of bf16 activations on the 64-core M5 Ultra (Q6_K, NVFP4 and IQ2_S; the packed QKV, attention output, gate, up with
// its gate and down; 65 to 2,048 rows, 20 rounds): from 14 row tiles (417 rows) every one took less time but Q6_K's up
// at 432 rows (1% more), 6-23% less at 448; below, gate and up took up to 46% more at 65-384 rows, the narrower QKV,
// attention output and down up to 70% more below 256 rows. The pass costs each weight the same on every GPU of the
// family, and the tile saves each weight the same a row tile, so the count of row tiles, not their tiles a core,
// decides: no tiles-a-core bound held across the shapes (gate and up took more at 117 a core, QKV less from 30).
inline constexpr uint32_t kApple10GlimmerLossyFromRowTiles = 14;
inline constexpr ProjectionCalibration kApple10Projection{
    .operationsPerSecond = 1'640'000'000'000,
    .columnSplits = kColumnLaw,
    .registerSplits = TierLaw{kApple10RegisterTiers},
    .stagedSplits = kApple10StagedLaw,
    .decodeRegister = kApple10DecodeRegister,
    .spreadFromCores = kApple10SpreadFromCores,
    .onePassFromCores = kApple10OnePassFromCores,
    .sixteenRowBelowBits16 = kApple10SixteenRowBelowBits16,
    .decodeInt8FromRows = kApple10DecodeInt8FromRows,
    .prefillDecodeTileRows = kApple10PrefillDecodeTileRows,
    // Apple10 and Apple11 multiply int8 faster than bf16, so every chunk past
    // the decode tiles runs the int8 prefill tile where it takes the formats.
    // Against the bf16 tile of 1.6.1 to 1.7.4 it took at least 1.13x less time
    // over the 27B's projection shapes in af4g64 and af5g64 at 65-2048 rows
    // (M5 Max, M5 Pro and M6, measured); with Q8_0 projections on it,
    // Inkling-2-Mini's GGUF prefill took 0.4-1.5% less time at 512-32K tokens
    // and Qwen3.6-35B-A3B's 3.8-4.1% at 512-4K (20-core M5 Pro, measured); with
    // af8g64 ones, its 8-bit MLX pack's 4.4% at 8K (16-core M5 Pro, measured).
    // Both tiles have got faster since, not timed against each other again.
    .prefillInt8 = true,
    .matrixSplits = kMatrixLaw,
    .prefillSharedStage = kApple10SharedStage,
    .prefillFused = true,
    .int8StackWaves = kApple10Int8StackWaves,
    .int8WholeStackWeights = kApple10Int8WholeStackWeights,
    .int8PairStackWeights = kApple10Int8PairStackWeights,
    // On the 20-core M5 Pro, sharing the weights across three fragments wins on wide grids
    // (4096-8704 columns), but costs a quarter more at 512 columns.
    .q4kWideFromTiles = 6,
    .q4kInt8FromTiles = kApple10Q4kInt8FromTiles,
    .q4kInt8TailInputs = kApple10Q4kInt8TailInputs,
    .q4kInt8TailFromTiles = kApple10Q4kInt8TailFromTiles,
    .q4kInt8TailToTiles = kApple10Q4kInt8TailToTiles,
    .glimmerLossyFromRowTiles = kApple10GlimmerLossyFromRowTiles,
};

// The 32-core M5 Max's row, which the 40-core one, unmeasured, takes too.
inline constexpr uint32_t kApple10LargeGpuCores = 32;
inline constexpr ProjectionCalibration kApple10LargeProjection = [] {
  ProjectionCalibration row = kApple10Projection;
  // Within 80 rows a byte units of 5120 inputs and of six bits a weight and more
  // took 25% more time on the prefill tile on a 32-core M5 Max, on the mean of 6
  // grids that fill the cores, 10-36% (the 27B's gate/up in Q8_0 at 48 rows the
  // most). Of 256 to 3072 inputs they took 6% less on the mean of 40, 31% less to
  // 8% more, the less the fewer their inputs.
  row.matrixSplits.rowsPerByte = 80;
  row.q4kWideFromTiles = kNever;
  return row;
}();

// The int8 prefill tile's walk of a deep K on the M6: at 512 to 2048 rows of
// 5120 columns 16 row tiles took 1-9% less time than 8 at K 17408 in af4g64 and
// 0-3% less in af5g64 and Q8_0, and at K 12288 1-2% less in Q8_0; as long at
// 8192 and 5120, and up to 1% more at 6144. The 32-core M5 Max took 2-7% more on
// 16 at K 5120 and 17408 alike and keeps 8, as the other Apple10 GPUs do,
// unmeasured.
inline constexpr uint32_t kApple11Int8LongWalkInputs = 12288;
// Q8_0 row tiles in pairs on the M6, 5120 columns: at K 8192 0-15% less time at
// 256 to 2048 rows; at 12288 6-7% more at 1024 rows and 9-10% at 2048, and at
// 17408 4-6% more at 1024 and 1% less to 9% more at 2048 (two and three runs).
// The bound gives up the 9-10% they took less at 256 rows of both.
// af8g64 took 3-50% less there from 512 rows, and 9% more at 192 and 2% at 256.
inline constexpr uint32_t kApple11Int8PairQ80Inputs = 8192;

// The 12-core M6 holds fewer weights from one row group to the next. 16-bit ones
// took 1.7-1.8x as long on stages of their own as on the shared one at 128 rows
// over the 27B's projections and 1.4-2.6x at 256 to 2048; 3% less to 16% more at
// 64 and 96, and on a grid of at most 5.3 shared threadgroups a core 6-37% less.
// Q8_0 and 8-bit MLX took at most 1.3% more up to 8192 inputs and 11-17% more at
// 2048 rows of 10240; the ten 8-bit formats 14-37% more at 256 rows of 17408 and
// 52-78% at 2048, Q8_0 there 13% and 19% at 112 and 128, but 24% less at 144,
// where the shared stage computes 256.
inline constexpr SharedStageLaw kApple11SharedStage{
    .ownGroups = 1, .cachedRowBytes = 8192, .fromThreadgroups = 6};

// Apple11 takes Apple10's row but for its matmul rate, the shared stage and
// three values: those two and the matrix tile's walk of a deep K. Its matrix
// tile's walk of a deep K pairs the groups of a plan whose last runs one fragment: that
// group takes less time a weight than the others, and walked beside two or three
// of them the 27B's down projection (5120 x 17408, af4g64) took 9-11% longer at
// 80 rows and 13-17% at 112 than the groups before them on the M6, in blocks of
// two 1-2% and 18-20% less; at 5120 and 6144 inputs, and on the 32-core M5 Max,
// one block takes no longer than two.
inline constexpr uint32_t kApple11PairedTailInputs = 8192;
inline constexpr ProjectionCalibration kApple11Projection = [] {
  ProjectionCalibration row = kApple10Projection;
  row.operationsPerSecond = 1'775'000'000'000;
  row.prefillSharedStage = kApple11SharedStage;
  row.int8LongWalkInputs = kApple11Int8LongWalkInputs;
  row.int8PairQ80Inputs = kApple11Int8PairQ80Inputs;
  row.matrixSplits.pairedTailFromInputs = kApple11PairedTailInputs;
  row.q4kWideFromTiles = kNever;
  return row;
}();

// ---- Float projections ----------------------------------------------------

// The neural accelerator tile needs them (MatmulLanes::Quads) and enough of its
// 64 x 32 tiles per core, a grid that grows with the bf16 parts each K step
// stages (kernels/shared/gguf_float.metal): 2 tiles per core for F32 (three
// parts), 3 for quantized rows (decoded into three), at most 13% slower than
// the faster kernel at the measured crossings (32-core M5 Max, 12-core M6).
// BF16 crosses at 0.67-1.33 but keeps 1.5, which holds a decode step's 16-32
// rows on the 1.6-1.8x faster simdgroup tile on 12 cores.
//
// A 10-core M4 walks a grid four threadgroups across x and then down all of y,
// so with the column tiles on x it reads every row again for each four of
// them, from DRAM once the rows outgrow its cache. With the row tiles on x,
// four rest in the cache for all their columns. The 35B's BF16 router (256 of
// 2048 inputs) takes 2% more time so at 512 rows, 22% less at 640, 57% at 1024
// and 64% at 2048 (1.91 ms to 0.70), in F32 5% more, 26%, 53% and 60% less;
// its F32 alpha/beta (64 of 2048) 4% less at 512 and 61% at 2048, the 27B's (96
// of 5120) 16% less at 256 and 70% at 2048 (2.43 ms to 0.73). The edge is the
// same in bytes over 2560 and 3072 inputs: 7% more at 384 rows of 2560 and 14%
// less at 512, 1% less at 384 of 3072 and 18% at 448. Below it the rows on x
// take up to 8% more in BF16 and 20% in F32. Larger Apple9 GPUs, whose caches
// are larger too, are unmeasured and keep the column tiles on x.
inline constexpr FloatTileCalibration kApple9FloatTile{16, 3, 4, 6};
inline constexpr FloatTileCalibration kApple9SmallFloatTile{16, 3, 4, 6, 5u << 19};
inline constexpr FloatTileCalibration kApple10FloatTile{16, 3, 4, 6};

// ---- Dense projections ----------------------------------------------------

// Apple10 and Apple11. Measured on the 12-core M6 (dense-linear-benchmark at
// every tower projection and the rows images of 6x8 to 64x64 patches give it):
// from 4096 inputs a grid of 12 half tiles a core runs 64 x 128 tiles (the down
// projection at 4096 rows 2498 us against 3091 on 64 x 64 of four, the merger
// to 2048 at 1024 rows 1272 against 1624); a single row tile runs eight
// simdgroups (down at 64 rows 68.2 against 78.0 on four), and so does a grid of
// fewer than 8 half tiles a core; the rest run four (qkv at 4096 rows 1730
// against 1841 on eight). The pick is the fastest or within 6% of it at every
// shape (qkv at 48 rows 35.4 against 33.4). On Apple10 the two chips measured
// disagree: the 20-core M5 Pro's and the 32-core M5 Max's benchmarks both run
// the down projection about 4% faster on 64 x 64 of four than this row's 64 x
// 128 tile at 1024 and 4096 rows (M5 Pro 378 against 393 us and 1566 against
// 1606), while the M5 Max runs the merger at 1024 rows 8-21% faster on 64 x 128
// (up 973 against 1055 us; to 5120 1045 against 1268), where the M5 Pro is
// split (up 1851 against 1891 on 64 x 128; to 2048 670 against 708 and to 5120
// 2107 against 2155 on 64 x 64); on the M5 Pro the tower's encode is within 1%
// either way (a row without the 64 x 128 tile: 32x32 patches 48.09 ms against
// 47.76 on this row, 64x64 297.2 against 297.4). A rule per device would be a
// block of its own for about a percent of an image's encode.
inline constexpr DenseTileCalibration kApple10DenseTile{8, 4096, 12};
// Apple9 (10-core M4, dense-linear-benchmark at the tower's projections and
// rows): the 64 x 128 tile never won (merger at 1024 rows 13017 us against
// 12743 on 64 x 64 of four; down at 4096 rows 11190 against 10918), so no
// projection runs it; one of a single row tile runs fastest on eight
// simdgroups (the up projection at 48 rows 214.6 us against 244.8 on a
// 64 x 128 tile of eight, down 226.7 against 253.9), every
// other on four (qkv at 4096 rows 8646 against 8805 on eight).
inline constexpr DenseTileCalibration kApple9DenseTile{0, kNever, 0};

// ---- Attention ----------------------------------------------------------

// A chunk of a few hundred rows over a long history otherwise leaves much of
// the GPU idle: one split per 32 pages runs a 256-row chunk's attention after
// 32K-128K tokens 23-26% faster on an M5 Max (Apple10, 12-32 cores measured).
// The neural accelerator multiplies INT8 at twice its bf16 rate, so a split
// of 8 pages or more scores INT8 queries, repaying their quantization once
// per threadgroup: splits of 1-5 pages took up to 31% more, of 9 less (M6,
// 20-core M5 Pro).
// Relative attention's part costs are fitted to 123 cases of forced splits on a
// 32-core M5 Max, a 16-core M5 Pro and a 12-core M6: one lane of 1 to 16 rows
// after 256 to 32,768 tokens, 2 to 24 lanes after 2,048 and 8,192 and, but for
// the M5 Pro, 2 to 8 lanes after 256 and 512, and chunks of 32 to 600 rows
// after 2,048 to 65,536. The splits they pick, of two pages or more each, took
// 0.8% longer than the fastest forced ones, at the worst 7% (128 rows after
// 8,192 tokens on the M6). Other core counts are unmeasured. In passes a chunk
// of 2,048 rows read 131,072 tokens in 62 ms a layer for 68 at once (M5 Max),
// 122 for 132 (M5 Pro) and 141 for 158 (M6), and 32,768 tokens at most 2%
// faster.
// The dense tile's costs are fitted to steps of 2 to 64 equal lanes of 1 to 32
// splits each, after 1,024 to 32,768 tokens and of 6 and 12 rows a lane, of
// the 27B's, the 35B's, the 122B's and Flint's shapes (199 on each GPU,
// attention-sweep), and on a 32-core M5 Max to 19 of 8 to 64 lanes after 65,536
// and 200,000 tokens. These GPUs keep three of its threadgroups a core
// resident: with up to a third more, whose second wave holds only those, a step
// took 23% longer at the median on the M5 Max and 32% on a 12-core M6, at most
// half as long again. Over those steps the splits picked by these costs
// (kernels/shared/attention_splits.metal) took 0.5% longer than the fastest
// forced ones on the M5 Max and 1.0% on the M6, 11% and 22% at the worst of
// them, and over the long histories 0.3%, at most 3%. On a 16-core M5 Pro,
// which the fit did not see, 84 steps of 2 to 24 lanes of 8 rows took 13-56%
// less time at them than at each lane's own; other core counts are unmeasured.
// A dense prompt chunk's parts (chunkPart) are fitted to forced splits of
// chunks of 1 to 512 rows after none to 128K tokens, INT8 and BF16 pages: 630
// of the 27B's and the 35B's shapes on each of a 32-core M5 Max, a 16-core M5
// Pro and a 12-core M6, and on the last two 392 of the 122B's and Flint's.
// These GPUs keep two of a part's threadgroups a core resident. The law's
// splits took 1.0% longer than the fastest forced ones on average, 7% at the
// 95th percentile and 32% at the worst (24 rows of Flint's after 8K tokens on
// the M6, 27 us against 20), and 39% less time than the decode step's tiles,
// 3 us a layer more at the most (1 to 8 rows of the 35B's after 256 tokens on
// the M5 Max, 16 us against 13). A split's pages counted in whole steps of a
// page a simdgroup, as it reads them, fitted them worse.
// Through block lists (chunkListPart) the costs are fitted to 780 cases of
// forced splits on the same three GPUs: 1 to 256 rows after 300 to 64,000
// tokens, of Qwen4-35B-A3B's shape over INT8, BF16 and NVFP4 pages and of
// Qwen3.8-Flash-Next's over INT8. These GPUs keep about three of such a part's
// threadgroups a core resident. The law's splits took 2.3% longer than the
// fastest forced ones on average, 15% at the 95th percentile and 32% at the
// worst (48 rows after 300 tokens on the M5 Max, 41 us against 31), and 25%
// less time than the decode step's tiles, 16 us a layer more at the most (16
// rows after 64,000 tokens of BF16 pages on the M5 Pro, 180 us against 165).
// A pass of 4 MiB of a KV head's keys and values (chunkPassBytes) brought 2,048
// rows of the 27B's and the 35B's shapes after 8K to 128K tokens to 74-91% of
// what the accelerators of the M5 Max and the M6 can multiply, INT8 and BF16
// pages, against 64-89% in one pass. Half as much took 1-4% longer, twice
// between 1% less and 2% more but for one case (8%, the 35B's after 32K tokens
// on the M6), and four times 1-9%.
// A sparse verify step's splits fill four threadgroups a core: past them a
// step's splits only move more partials (verify steps of Qwen4-35B-A3B ran
// 11-17% faster at four a core than at eight on a 16-core M5 Pro, and 6-8%
// faster than at two on a 32-core M5 Max).
inline constexpr AttentionCalibration kApple10Attention{.pagesPerSplit = 32,
                                                        .int8QueriesFromPages = 8,
                                                        .chunkPart = ChunkPartCosts{.residentPerFourCores = 8,
                                                                                    .splitNs = 20'000,
                                                                                    .pageNs = 1'000,
                                                                                    .corePageNs = 700,
                                                                                    .combineNs = 200,
                                                                                    .reduceNs = 2'000},
                                                        .chunkListPart = ChunkPartCosts{.residentPerFourCores = 13,
                                                                                        .splitNs = 12'000,
                                                                                        .pageNs = 3'500,
                                                                                        .corePageNs = 1'600,
                                                                                        .combineNs = 100,
                                                                                        .reduceNs = 4'000},
                                                        .chunkPassBytes = 4 << 20,
                                                        .relativePart = {.residentPerFourCores = 9,
                                                                         .splitNs = 24'000,
                                                                         .pageNs = 1'500,
                                                                         .corePageNs = 800,
                                                                         .combineNs = 300,
                                                                         .reduceNs = 1'000},
                                                        .denseDecodeTile = {.residentPerFourCores = 12,
                                                                            .splitNs = 48'000,
                                                                            .pageNs = 4'000,
                                                                            .corePageNs = 800,
                                                                            .queuePages = 200},
                                                        .sparseVerifyThreadgroupsPerCore = 4};

// No Apple9 GPU scores INT8 queries: on a 10-core M4 they took 8-12% longer,
// its matrix operations sharing the FP32 pipe, which larger Apple9 GPUs,
// unmeasured, share too. It runs no prompt chunk in parts (MatmulLanes::Pairs).
// Its relative attention's part costs are fitted on the M4 to 45 cases as
// kApple10Attention's are: the splits they pick took 0.5% longer than the
// fastest forced ones, at the worst 6% (32 rows after 2,048 tokens). The dense
// tile shows no edge of the threadgroups a core keeps resident: its
// threadgroups of one core take nearly one after the other's time, so a step
// runs fastest where its splits divide evenly among the cores, and those these
// costs pick took 0.3% longer than the fastest forced ones and 5% at the worst
// step (kApple10Attention's steps, on the M4).
inline constexpr AttentionCalibration kApple9Attention = [] {
  AttentionCalibration row = kApple10Attention;
  row.int8QueriesFromPages = kNever;
  row.chunkPart = std::nullopt;
  row.chunkListPart = std::nullopt;
  row.chunkPassBytes = 0;
  row.relativePart = {.residentPerFourCores = 9,
                      .splitNs = 8'000,
                      .pageNs = 3'000,
                      .corePageNs = 400,
                      .combineNs = 1'500,
                      .reduceNs = 2'000};
  row.denseDecodeTile = {.residentPerFourCores = 12, .splitNs = 20'000, .pageNs = 8'000, .corePageNs = 7'200};
  return row;
}();

// On a 10-core M4 one split per 64 pages leaves every case within the A/A
// spread (0.7%), where one per 32 takes 1.8% more on the 35B's 512-row chunk
// after 4K tokens. Larger Apple9 GPUs, unmeasured, keep 32.
inline constexpr AttentionCalibration kApple9SmallAttention = [] {
  AttentionCalibration row = kApple9Attention;
  row.pagesPerSplit = 64;
  return row;
}();

// ---- MoE experts ------------------------------------------------------------

// The most rows of a step that chains its two passes on the matrix tile
// (MoeCalibration::matrixChainedRows, gridChainedRows). A layer of the 35B's
// shape, its rows blocks of 8 of different texts as lanes hold them, chained
// against its passes apart, in five sets of 3- to 8-bit formats: on a 32-core
// M5 Max 3-13% less time at 3 to 16 rows, 1-8% at 20 to 64, 1-4% at 96 and 128
// and up to 2% at 192 and 256, but between 1% less and 2% more past them; on a
// 12-core M6 2-7%, 1-3%, 2% and 1-3%, and between 4% less and 2% more; on a
// 16-core M5 Pro, on average, 6% less at 3 to 16, 1% at 24 to 128, as long at
// 192 and 256 and 1% more past them. A chained pass costs its waits and a
// larger kernel, which the grid lookups, whose decode bounds them rather than
// memory, win back only at fewer rows: in IQ2_XS with IQ3_XXS it took 5-12%
// less at 3 to 16 rows, 1-2% at 20 and 24 and up to 2% more from 40 to 256 on
// the M5 Max, 5-10% less at 3 to 8, as long at 12 and 16 and 4-8% more from 24
// on the M5 Pro, and 3-8% less at 3 to 8 and 2-5% more from 12 on the M6.
inline constexpr uint32_t kMatrixMoeChainedRows = 256, kApple10GridChainedRows = 16, kApple11GridChainedRows = 8;
// The rows from which an Apple11 runs a target's oQh experts on strips of 32
// columns (MoeCalibration::trellisWideRows). In codes of 2.5 to 6 bits a layer
// of the 35B's shape on a prompt's routes took 1-4% less time on them than on
// strips of 16 at 128 rows of a 12-core M6, 4-5% at 192, 6-8% at 256 and 384
// and 5-10% at 512 to 2,048, but up to 3% more at 96 and 5% at 64. Apple10
// keeps the 16: a 32-core M5 Max took 2-10% more on the wider ones up to 512
// rows and between 3% less and 5% more at 1,024 and 2,048, and a 16-core M5 Pro
// as long to 7% more from 128.
inline constexpr uint32_t kApple11TrellisWideRows = 128;

// ---- The DFlash2 draft --------------------------------------------------------

// Six of the top-16 pass's threadgroups every four cores (draft-selector-sweep,
// Inkling-2-Mini's 200,058 tokens in rows of 200,064): its 256 threads hold a
// sixteen-entry list and a 64-value chunk each, and past about one and a half
// a core a shard's partial and merge cost more than its residency hides. It
// takes 4, 2, 2 and 2 shards at 1, 2, 4 and 8 lanes on a 20-core M5 Pro, the
// best of 2 to 32 at each (top-16 alone 44.9, 79.1, 140.3 and 247.3 us; the
// fixed 8 took 44.7, 91.5, 158.6 and 278.1), and 2 at every lane count on a
// 12-core M6, the best at 1, 4 and 8 lanes (68.4, 184.0, 345.4 us) and 7.7%
// past it at 2 (119.6 against 4 shards' 111.0). Apple9 takes it unmeasured.
inline constexpr DraftKernelCalibration kApple10Draft{.topThreadgroupsPerFourCores = 6};

// ---- GDN ----------------------------------------------------------------------

// A threadgroup's chain of state rows sets a GDN decode layer's time, below
// DRAM's rate while each threadgroup has a core: sixteen simdgroups halve
// each one's rows. The 35B's 30 layers of one lane (32 threadgroups) in one
// command on a 32-core M5 Max took 0.20 ms less a step at 8 rows (25.4 us a
// layer to 18.6, a tree's rows) and 0.27 ms less at 16 (29.9 to 20.8), and
// its UD-Q4_K_M decode cycles 1.2-1.4% less time at 4K and 32K tokens of
// context, 8 and 16 rows a lane (0.24-0.32 ms of GPU time, 256 cycles, two
// ABBA blocks). Where threadgroups share cores they run at DRAM's rate and
// sixteen take longer: 0.10 ms more a step at 8 rows on a 20-core M5 Pro,
// whose 32 threadgroups share 20 cores. Apple9 keeps eight, unmeasured. These
// were measured before the chains of more than four rows and the trees of
// eight read their state by matrix products; they are not measured since.
//
// A prompt's layer in blocks (its prepare, solve, scan and gate, every state
// from DRAM) took this much less or more than by tokens, with 32 and with 48
// value heads, in percent:
//
//                    32         48         56         64        128       2048 rows
//   M6, 12 cores  -10 -13    -24 -26    -24 -27    -31 -34    -41 -42    -41 -50
//   M5 Pro, 16     -4  -9    -21 -24    -25 -26    -31 -32    -44 -43    -51 -47
//   M5 Max, 32    +24  +4     +6 -11     +3 -14     -5 -21    -26 -40    -37 -47
//   M4, 10        -14 -17    -18 -22    -14 -15    -21 -23    -24 -26    -29 -29
//
// Below 32 rows no GPU gains.
inline constexpr GdnKernelCalibration kApple10Gdn{.ownCoreSimdgroups = 16, .prefillBlockRowsPerCore = 2};
inline constexpr GdnKernelCalibration kApple9Gdn{.ownCoreSimdgroups = 8, .prefillBlockRowsPerCore = 2};

// ---- Hyper-connection mix norm ------------------------------------------------

// The 35B's 81 mixes in one command, each with its Q8_0 down and up
// projections, took these ms a step less than with 1.8.0's threadgroup a row,
// in groups of one row up to as many rows as the GPU has cores and of two
// past them:
//
//                    1     2     4     8    12    16    24    32    64 rows
//   M6, 12 cores   0.14  0.13  0.06  0.01  0.01  0.19  0.13  0.32  0.71
//   M5 Pro, 16     0.12  0.17  0.16  0.15  0.07  0.06  0.17  0.03 -0.03
//   M5 Max, 32     0.19  0.18  0.17  0.14  0.11  0.08  0.03 -0.03  0.05
//
// Against groups of one row, groups of two took 0.01 to 0.09 ms more from 12
// to 28 rows on the M5 Max and 0.02 to 0.04 less at 32, 0.01 to 0.05 more
// from 9 to 24 rows on the M5 Pro (within its noise) and 0.09 less at 32, and
// on the M6 0.01 to 0.07 less from 10 to 12 rows and 0.05 to 0.29 from 16:
// past about four threadgroups a core a group of one row reads its stream's
// injection weights once a row and waits on them. Apple9 takes it unmeasured.
inline constexpr HyperNormCalibration kHyperNorm{.rowThreadgroupsPerCore = 4};

// ---- Message gates ------------------------------------------------------------

// Inkling-2-Mini's calls of three gates and of one, both passes, each kernel
// timed over its 24 calls of a cycle (median of five; synthetic rows).
//
// Few rows wait on the weights, which a simdgroup's products read one after
// another, many rows on the multiplications: a call of three BF16 gates took
// these us on the accelerators / on the simdgroup matrix kernels, by its gated
// rows a core, and one gate's call crossed between 3 and 4:
//
//   gated rows a core    1.5 (M6: 2)     3               4 to 4.5        6
//   M5 Max, 32 cores     25.7 / 18.5     25.3 / 23.4     25.5 / 32.3     26.0 / 41.0
//   M5 Pro, 16 cores     27.5 / 19.3     30.6 / 25.8     28.0 / 37.2     29.8 / 42.8
//   M6, 12 cores         33.7 / 31.5                     34.6 / 37.5     35.2 / 46.7
//
// One row's down projection of one gate took 4.4 us in 18 splits on the M5 Max
// (12: 5.7, 8: 8.3, 4: 14.6) and 7.2 on a 10-core M4 (8.0, 10.0, 18.3); 512
// rows' of three 43.5 us in 8, 24 workers a core, on the M5 Max (4: 59.1, 18:
// 53.8). On the simdgroup matrix kernels whole tiles of 16 rows catch up with
// slices of 8 rows at about 8 gated rows a core on the M5 GPUs (F32 gates,
// which alone run so many there: 128 rows of one gate 38.3 us whole and 35.7
// sliced on the M5 Pro, of three 38.8 and 64.3 on the M5 Max) and at about 24
// on the M4 (BF16, three gates: 64 rows 84.1 and 67.2, 96 rows 85.8 and 95.0).
inline constexpr MessageGateCalibration kApple10MessageGate{
    .matrixFromRows = 4, .workersPerCore = 24, .mostSplits = 18, .wholeFromRows = 8};
// Apple9 has no accelerators (MatmulLanes::Pairs): its gates run the simdgroup
// matrix kernels alone. Larger Apple9 GPUs are unmeasured.
inline constexpr MessageGateCalibration kApple9MessageGate = [] {
  MessageGateCalibration row = kApple10MessageGate;
  row.wholeFromRows = 24;
  return row;
}();

// ---- The device's row ------------------------------------------------------

// Apple11 takes the rows measured on the 12-core M6 (kApple11Projection and
// Apple10's other rows) at every core count.
inline KernelCalibration KernelCalibration::of(const DeviceCapabilities &device) noexcept {
  const uint32_t cores = device.plannedGpuCores();
  const GpuClass gpu = device.gpuClass();
  const MatmulLanes lanes = gpu == GpuClass::Apple9 ? MatmulLanes::Pairs : MatmulLanes::Quads;
  AttentionCalibration attention =
      gpu != GpuClass::Apple9 ? kApple10Attention
                              : cores <= kApple9SmallGpuCores ? kApple9SmallAttention : kApple9Attention;
  attention.cores = cores;
  attention.matmulLanes = lanes;
  MoeCalibration moe;
  if (lanes == MatmulLanes::Quads) {
    moe.matrixChainedRows = kMatrixMoeChainedRows;
    moe.gridChainedRows = gpu == GpuClass::Apple11 ? kApple11GridChainedRows : kApple10GridChainedRows;
    if (gpu == GpuClass::Apple11) moe.trellisWideRows = kApple11TrellisWideRows;
  }
  if (gpu != GpuClass::Apple9)
    return {cores, lanes,
            gpu == GpuClass::Apple11            ? kApple11Projection
            : cores >= kApple10LargeGpuCores ? kApple10LargeProjection
                                              : kApple10Projection,
            kApple10FloatTile, kApple10DenseTile, attention, moe, kApple10Draft, kApple10Gdn, kHyperNorm,
            kApple10MessageGate, device.memoryBytesPerSecond};
  return {cores, lanes, kApple9Projection, cores <= kApple9SmallGpuCores ? kApple9SmallFloatTile : kApple9FloatTile,
          kApple9DenseTile, attention, moe, kApple10Draft, kApple9Gdn, kHyperNorm, kApple9MessageGate,
          device.memoryBytesPerSecond};
}

} // namespace splash::ops
