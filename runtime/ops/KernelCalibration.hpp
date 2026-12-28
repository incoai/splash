#pragma once

// The measured constants of kernel selection. Only KernelCalibration::of picks a row by the device's class.

#include "metal/DeviceCapabilities.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/MoE.h"
#include "ops/Weights.hpp"

#include <cstdint>
#include <optional>
#include <span>

namespace splash::ops {

// A "from N" threshold nothing reaches.
inline constexpr uint32_t kNever = UINT32_MAX;

// Whether a lane of matmul2d(..., execution_simdgroup) holds pairs or runs of four of a row's columns. A kernel is
// compiled for one layout and on the other permutes the product silently, so each rule must check the device's.
enum class MatmulLanes : uint8_t { Pairs, Quads };

// ---- K-split laws ---------------------------------------------------------

// The split count doubles, up to `splits`, while the grid holds fewer column tiles a core than some tier names and each
// partition would keep its `inputs`.
struct SplitTier final {
  uint32_t tilesPerCore;
  uint32_t inputs;
  uint32_t splits = 8;
};
struct TierLaw final {
  std::span<const SplitTier> tiers;
  uint32_t partitionSteps = 1; // in groups of 32 inputs
};

// The column and the matrix tile split K at most eight ways, each partition of two weight groups a simdgroup at least.
inline constexpr uint32_t kPartitionInputs = 512, kMaximumPartitions = 8;

// The column tile's K splits: a grid of g threadgroups of b sixteenths of a bit per weight splits while
// g * b < kColumnBits16PerCore * cores.
inline constexpr uint32_t kColumnBits16PerCore = 72;

// The matrix tile's K splits: a grid splits while its threads keep fewer bytes in flight than the DRAM delivers in
// latencyNanoseconds.
struct MatrixLaw final {
  uint32_t latencyNanoseconds;
  // Plans of several row groups go to the prefill tile from this many of its threadgroups a core.
  uint32_t prefillFromThreadgroups;
  // The same bound for units of at least deepInputs inputs whose weights decode for next to nothing, or whose
  // rows the prefill tile decodes as often as this one.
  uint32_t lightFromThreadgroups, deepInputs;
  // Up to this many rows a byte of its weights a unit of at least deepInputs inputs stays on this tile. 0: none.
  uint32_t rowsPerByte = 0;
  // From this many inputs a plan whose last row group runs one fragment walks its groups in blocks of two.
  uint32_t pairedTailFromInputs = kNever;
};

// Where the bf16 prefill tile's simdgroups share one stage for weights of 8 bits and more, which row groups with stages
// of their own read again faster than the memory delivers.
struct SharedStageLaw final {
  // Weights of which two groups still ask too much share the stage in plans of more row groups than this.
  uint32_t ownGroups;
  // The longest row of weights, in bytes, that the caches hold for the next group: above it, weights of which one group
  // alone asks too much share the stage.
  uint32_t cachedRowBytes;
  // The fewest threadgroups a core with which the shared stage's grid fills the GPU.
  uint32_t fromThreadgroups;
};

struct ProjectionCalibration final {
  // Of one core's bf16 matmuls: an addition and a multiplication a weight and row.
  uint64_t operationsPerSecond;
  // The int8 prefill tile needs weights whose scales cover this many inputs, as it converts its sums once a scale.
  uint32_t prefillInt8Inputs;
  // Whether the int8 decode tiles take less time than the bf16 ones. Only for MatmulLanes::Quads.
  bool decodeInt8 = false;
  // The matrix tile needs MatmulLanes::Quads. The oQh projections' tile splits by this law on every GPU family.
  MatrixLaw matrixSplits;
  SharedStageLaw prefillSharedStage;
  // One bf16 prefill dispatch of up to kWholeProjectionRows rows may hold several weight formats. More rows run one a
  // format, as macOS 27.3 compiles the kernel of several to slower code.
  bool prefillFused;
  // Where codes lie in the planes, the int8 prefill tile walks 32 row tiles down a column, not 8, two a threadgroup.
  bool int8PairsRowTiles = false;
  // Whether the int8 prefill tile of looked-up codes loads the next product's rows beside a product. On Apple11 shader
  // validation compiles that form to other sums.
  bool int8ReadsAhead = false;
  // The rows of one threadgroup of the matrix tile's int8 form.
  uint32_t matrixInt8Rows = 32;
  // Whether the int8 prefill tile of uniform Q4_K runs in one row of grid, and simdgroups of a threadgroup share a short
  // chunk's few long tiles.
  bool int8Teams = false;
  // Column tiles a core from which an unsplit Q4_K decode plan runs one 48-row group.
  uint32_t q4kWideFromTiles = kNever;
};

struct FloatTileCalibration final {
  // The accelerator tile's fewest rows, and its smallest grid in half tiles a core by the values' format.
  uint32_t minimumRows;
  uint32_t bf16Halves, f32Halves, quantizedRowsHalves;
  // Bytes of input rows from which the grid lies with its row tiles on x.
  uint32_t rowsFirstFromBytes = kNever;
};

// In half 64 x 64 output tiles a core: grids run two simdgroups a tile from pairFromHalves, else eight below
// eightBelowHalves or for one row tile, else four.
struct DenseTileCalibration final {
  uint32_t eightBelowHalves;
  uint32_t pairFromHalves;
  // The weights, in bytes, that the caches keep from one row tile to the next: a projection of more, from runRows rows
  // on, runs in dispatches of as many of its columns.
  uint32_t cachedWeights = kNever, runRows = 0;
};

// By these the GPU picks the splits of a dense decode step whose lanes run in tiles. Fitted to forced splits.
struct DecodeTileCosts final {
  // Threadgroups that four cores keep resident, which need not be a whole number a core; more wait for a later wave.
  uint32_t residentPerFourCores = 0;
  uint32_t splitNs = 0;
  // A page's time for a threadgroup alone, and what each other one of its wave on its core adds.
  uint32_t pageNs = 0;
  uint32_t corePageNs = 0;
  // Threadgroups of `per` pages each spend per / (per + queuePages) of their time as a queue, not in waves.
  // 0: always in waves.
  uint32_t queuePages = 0;
};

// For heads of 256 dimensions; relative attention's are stated as if for such heads. All of the chunk's other
// threadgroups wait for reduceNs.
struct ChunkPartCosts final {
  uint32_t residentPerFourCores = 0;
  uint32_t splitNs = 0;
  uint32_t pageNs = 0;
  uint32_t corePageNs = 0;
  uint32_t combineNs = 0;
  uint32_t reduceNs = 0;
};

struct AttentionCalibration final {
  // In pages of the longest split. Longer ones repay the quantization of their queries to INT8.
  uint32_t int8QueriesFromPages;
  // Of a prompt chunk and of decode lanes (lanePartPages). Without them both run in tiles. Only for MatmulLanes::Quads.
  std::optional<ChunkPartCosts> chunkPart;
  // The same through block lists, where a page stands for a list's step (SPLASH_ATTENTION_*_LIST_STEP blocks).
  std::optional<ChunkPartCosts> chunkListPart;
  // Bytes of a KV head's keys and values that one pass reads, which the caches must hold for all its parts.
  // 0: no bound.
  uint32_t chunkPassBytes;
  ChunkPartCosts relativePart;
  DecodeTileCosts denseDecodeTile;
  // A dense decode step's lanes run in a chunk's parts from this many pages a core that they read in them, but for the
  // crowded steps of PagedAttention::plan.
  uint32_t lanePartPages = kNever;
  uint32_t sparseVerifyThreadgroupsPerCore;
  // The device's. 0 in a row no device made, which plans nothing.
  uint32_t cores = 0;
  // Repeated here because the attention plans see only this row.
  MatmulLanes matmulLanes = MatmulLanes::Quads;
};

struct MoeCalibration final {
  // The most rows of a step that chains its two passes in one dispatch; the second is for grid lookup formats.
  uint32_t matrixChainedRows = 0, gridChainedRows = 0;
  // From this many down threadgroups a core one of them runs several column tiles in turn, for intermediate sizes
  // of at most wideDownInputs.
  uint32_t wideDownFromThreadgroups = 256;
  uint32_t wideDownInputs = 1024;
  // The fewest rows of a step from which an ungated block's down pass is parted (MoeConfig::partedDown).
  uint32_t partedDownFromRows = kNever;
  // The rows from which oQh experts run strips of 32 columns on 32-row tiles.
  uint32_t trellisWideRows = kNever;
};

struct GdnKernelCalibration final {
  // Simdgroups of a decode threadgroup that has a GPU core of its own; those that share cores take eight.
  uint32_t ownCoreSimdgroups;
};

// The rows here are gated rows a core: a call's rows times its gates.
struct MessageGateCalibration final {
  // From these rows BF16 gates run on the neural accelerators.
  uint32_t matrixFromRows;
  // The down projection splits until it has this many workers a core, mostSplits at most.
  uint32_t workersPerCore;
  uint32_t mostSplits;
  // From these rows the simdgroup matrix kernels run whole tiles of 16 rows, below them slices of 8.
  uint32_t wholeFromRows;
};

// Hy4's per-head projections and latent attention (selectPerHeadProjection, selectLatentAttention).
struct Hy4KernelCalibration final {
  // The fewest rows of the per-head row tile.
  uint32_t perHeadMmaMinimumRows;
  // The fewest rows of the latent attention's values pass on the matmul units, and of its scores pass there.
  uint32_t latentMppFewRows, latentMppMinimumRows;
  // The most parts of a row's keys and of its scores' width from latentMppMinimumRows rows.
  uint32_t latentMatrixSplits, latentScoreSplits;
  // The fewest rows of the simdgroup matrix passes, without matmul units.
  uint32_t latentMatrixRows;
  // The share of a DFly2 lane's cycles that must keep five drafts for its block's last two to pay.
  float dflyFullShare;
};

struct KernelCalibration final {
  // An assumed count where the device reports none.
  uint32_t cores;
  MatmulLanes matmulLanes;
  ProjectionCalibration projection;
  FloatTileCalibration floatTile;
  DenseTileCalibration denseTile;
  AttentionCalibration attention;
  MoeCalibration moe;
  GdnKernelCalibration gdn;
  MessageGateCalibration messageGate;
  Hy4KernelCalibration hy4;
  // Bytes a second of a plain read, for all cores; 0 for a device that reports no core count.
  uint64_t memoryBytesPerSecond = 0;

  [[nodiscard]] static KernelCalibration of(const DeviceCapabilities &device) noexcept;
};

// ---- Projections ----------------------------------------------------------

inline constexpr SplitTier kRegisterTiers[] = {{4, 256}, {32, 1024}, {3, 512, 16}};
inline constexpr TierLaw kRegisterSplits{kRegisterTiers};
inline constexpr TierLaw kStagedSplits{std::span(kRegisterTiers).first(2), 2};
// The int8 decode tiles', in whole blocks of PQ2_0.
inline constexpr SplitTier kDecodeInt8Tiers[] = {{6, 512}};
inline constexpr TierLaw kDecodeInt8Splits{kDecodeInt8Tiers, kQuantFormats[GGUF_FMT_PQ20].meta_groups};

inline constexpr MatrixLaw kMatrixLaw{
    .latencyNanoseconds = 600, .prefillFromThreadgroups = 6, .lightFromThreadgroups = 28, .deepInputs = 4096};

// Apple9 GPUs of up to this many cores count as small.
inline constexpr uint32_t kApple9SmallGpuCores = 10;

// Threadgroups a core. A bf16 prefill dispatch of fewer runs short groups alone.
inline constexpr uint32_t kPrefillWholeFromThreadgroups = 6;

// The int8 prefill tile pays from this many inputs and outputs, looked-up codes from this many 32 x 32 tiles a core.
inline constexpr uint32_t kPrefillInt8Side = 512, kPrefillLookupTiles = 24;
// Up to this many rows a projection's segments run together, as each dispatch would leave cores idle.
inline constexpr uint32_t kWholeProjectionRows = 128;
// Up to this many inputs its column walks stay short and its row tiles unpaired.
inline constexpr uint32_t kShortWalkInputs = 2048;
// It stacks a chunk's row tiles in one threadgroup from this many threadgroups a core in a row of stacks, or from this
// many weights a core.
inline constexpr uint32_t kInt8StackWaves = 12, kInt8WholeStackWeights = 4 << 20;
// Where the simdgroups of a team split its K, counted in simdgroups a core.
inline constexpr SplitTier kInt8TeamTiers[] = {{26, 512, GGUF_PREFILL_INT8_PARTS}, {44, 8192, 2}};

// Not fused: under shader validation a dispatch of several formats gives wrong sums on Apple9.
inline constexpr ProjectionCalibration kApple9Projection{
    .operationsPerSecond = 400'000'000'000,
    .prefillInt8Inputs = kNever,
    // Used by the oQh projections' tile alone.
    .matrixSplits = kMatrixLaw,
    .prefillSharedStage = {.ownGroups = kNever, .cachedRowBytes = kNever, .fromThreadgroups = 0},
    .prefillFused = false,
};
inline constexpr SharedStageLaw kApple10SharedStage{
    .ownGroups = 4, .cachedRowBytes = kNever, .fromThreadgroups = 4};
inline constexpr ProjectionCalibration kApple10Projection{
    .operationsPerSecond = 1'640'000'000'000,
    // Finer scales fold so often that the int8 matmuls save nothing.
    .prefillInt8Inputs = 32,
    .decodeInt8 = true,
    .matrixSplits = kMatrixLaw,
    .prefillSharedStage = kApple10SharedStage,
    .prefillFused = true,
    .int8ReadsAhead = true,
    .int8Teams = true,
    // Pays on wide grids only.
    .q4kWideFromTiles = 6,
};

inline constexpr uint32_t kApple10LargeGpuCores = 32;
inline constexpr ProjectionCalibration kApple10LargeProjection = [] {
  ProjectionCalibration row = kApple10Projection;
  row.matrixSplits.rowsPerByte = 80;
  row.q4kWideFromTiles = kNever;
  return row;
}();

// Its caches hold fewer weights from one row group to the next than Apple10's.
inline constexpr SharedStageLaw kApple11SharedStage{
    .ownGroups = 1, .cachedRowBytes = 8192, .fromThreadgroups = 6};

// The last group's one fragment takes less time a weight than the others, so walked beside them all it waits.
inline constexpr uint32_t kApple11PairedTailInputs = 8192;
inline constexpr ProjectionCalibration kApple11Projection = [] {
  ProjectionCalibration row = kApple10Projection;
  row.operationsPerSecond = 1'775'000'000'000;
  row.prefillInt8Inputs = 16;
  row.decodeInt8 = false;
  row.prefillSharedStage = kApple11SharedStage;
  row.int8PairsRowTiles = true;
  row.int8ReadsAhead = false;
  row.matrixInt8Rows = 16;
  row.int8Teams = false;
  row.matrixSplits.pairedTailFromInputs = kApple11PairedTailInputs;
  row.q4kWideFromTiles = kNever;
  return row;
}();

// ---- Float projections ----------------------------------------------------

// Half tiles a core. The small Apple9 GPUs walk a grid across x first, so with the column tiles there they read the
// rows from DRAM again once those outgrow the cache.
inline constexpr FloatTileCalibration kFloatTile{16, 3, 4, 6};
inline constexpr FloatTileCalibration kApple9SmallFloatTile{16, 3, 4, 6, 5u << 19};

// ---- Dense projections ----------------------------------------------------

inline constexpr DenseTileCalibration kApple10DenseTile{8, 12};
inline constexpr DenseTileCalibration kApple11DenseTile{8, 12, 6 << 20, 256};
inline constexpr DenseTileCalibration kApple9DenseTile{0, kNever};

// ---- Attention ----------------------------------------------------------

// The part and tile costs are fitted to forced splits. Scoring INT8 queries repays their quantization only once a
// threadgroup reads enough pages; past sparseVerifyThreadgroupsPerCore more splits only move more partials.
inline constexpr AttentionCalibration kApple10Attention{.int8QueriesFromPages = 8,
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
                                                        .lanePartPages = 512,
                                                        .sparseVerifyThreadgroupsPerCore = 4};

// Apple9 scores no INT8 queries, as its matrix operations share the FP32 pipe, and has no lanes for the chunk's parts.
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

// ---- MoE experts ------------------------------------------------------------

// Rows. A chained pass costs its waits and a larger kernel, which grid lookups win back only at few rows, as their
// decode bounds them rather than memory.
inline constexpr uint32_t kMatrixMoeChainedRows = 256, kApple10GridChainedRows = 16, kApple11GridChainedRows = 8;
// Rows. One row's pass runs at Apple11's memory rate whole.
inline constexpr uint32_t kApple11PartedDownFromRows = 2;
// Rows. Apple10 keeps the narrower strips.
inline constexpr uint32_t kApple11TrellisWideRows = 128;

// ---- The DFlash2 draft --------------------------------------------------------

// The threadgroups of the draft's top-16 pass that four cores keep resident. Past this a shard's partial and merge cost
// more than its residency hides.
inline constexpr uint32_t kDraftTopThreadgroupsPerFourCores = 6;

// ---- GDN ----------------------------------------------------------------------

// A threadgroup's chain of state rows sets the time while each has a core; where they share cores the memory does,
// and more simdgroups take longer.
inline constexpr GdnKernelCalibration kApple10Gdn{.ownCoreSimdgroups = 16};
inline constexpr GdnKernelCalibration kApple9Gdn{.ownCoreSimdgroups = 8};

// ---- Hyper-connection mix norm ------------------------------------------------

// Past this a group of one row reads its stream's injection weights once a row and waits on them.
inline constexpr uint32_t kHyperNormThreadgroupsPerCore = 4;

// ---- Message gates ------------------------------------------------------------

// Few rows wait on the weights, which a simdgroup's products read one after another, many on the multiplications.
inline constexpr MessageGateCalibration kApple10MessageGate{
    .matrixFromRows = 4, .workersPerCore = 24, .mostSplits = 18, .wholeFromRows = 8};
inline constexpr MessageGateCalibration kApple9MessageGate = [] {
  MessageGateCalibration row = kApple10MessageGate;
  row.wholeFromRows = 24;
  return row;
}();

// Measured on a 64-core Apple10 GPU alone; latentMatrixRows, where a decode values pass runs out of parts, unmeasured.
inline constexpr Hy4KernelCalibration kApple10Hy4{.perHeadMmaMinimumRows = 3,
                                                  .latentMppFewRows = 1,
                                                  .latentMppMinimumRows = 3,
                                                  .latentMatrixSplits = 4,
                                                  .latentScoreSplits = 4,
                                                  .latentMatrixRows = 17,
                                                  .dflyFullShare = 0.4F};
// Unmeasured: Apple10's.
inline constexpr Hy4KernelCalibration kApple9Hy4 = kApple10Hy4;

// ---- The device's row ------------------------------------------------------

inline KernelCalibration KernelCalibration::of(const DeviceCapabilities &device) noexcept {
  const uint32_t cores = device.plannedGpuCores();
  const GpuClass gpu = device.gpuClass();
  const MatmulLanes lanes = gpu == GpuClass::Apple9 ? MatmulLanes::Pairs : MatmulLanes::Quads;
  AttentionCalibration attention = gpu != GpuClass::Apple9 ? kApple10Attention : kApple9Attention;
  attention.cores = cores;
  attention.matmulLanes = lanes;
  MoeCalibration moe;
  if (lanes == MatmulLanes::Quads) {
    moe.matrixChainedRows = kMatrixMoeChainedRows;
    moe.gridChainedRows = gpu == GpuClass::Apple11 ? kApple11GridChainedRows : kApple10GridChainedRows;
    moe.partedDownFromRows = gpu == GpuClass::Apple11 ? kApple11PartedDownFromRows : 1;
    if (gpu == GpuClass::Apple11) moe.trellisWideRows = kApple11TrellisWideRows;
  }
  if (gpu != GpuClass::Apple9)
    return {cores, lanes,
            gpu == GpuClass::Apple11            ? kApple11Projection
            : cores >= kApple10LargeGpuCores ? kApple10LargeProjection
                                              : kApple10Projection,
            kFloatTile,
            gpu == GpuClass::Apple11 ? kApple11DenseTile : kApple10DenseTile,
            attention, moe, kApple10Gdn, kApple10MessageGate, kApple10Hy4, device.memoryBytesPerSecond};
  return {cores, lanes, kApple9Projection, cores <= kApple9SmallGpuCores ? kApple9SmallFloatTile : kFloatTile,
          kApple9DenseTile, attention, moe, kApple9Gdn, kApple9MessageGate, kApple9Hy4, device.memoryBytesPerSecond};
}

} // namespace splash::ops
