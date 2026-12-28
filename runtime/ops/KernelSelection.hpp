#pragma once

// Internal to ops: other code plans through Linear and ExecutionPlans.

#include "ops/KernelCalibration.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace splash::ops {

// What selection reads of a weight unit: one projection or a gate/up pair's two.
struct UnitFormats final {
  SegmentFormats segments;
  // Its projections multiply rotated inputs.
  bool rotated = false;
  // A gate/up pair of single tensors of one format, which the one-pass kernels need.
  bool oneFormat = false;
  // Projection::keepDecodeMatrix of several quantized tensors. Shape-only planning covers both tiles anyway.
  bool keepDecodeMatrix = false;
  // Only over a rotated input does one int8 scale per rotation block hold each row's values evenly.
  [[nodiscard]] bool decodeInt8Takes() const noexcept { return rotated && segments.decodeInt8Takes; }
  bool operator==(const UnitFormats &) const = default;
};
[[nodiscard]] UnitFormats unitFormats(std::span<const Projection *const> projections) noexcept;
// Of a shape alone, for arena bounds.
[[nodiscard]] UnitFormats unitFormats(const ProjectionShape &shape) noexcept;

// Whether the oQh tiles stage decoded weights in threadgroup memory: with paired lanes a matmul2d operand
// holds no runs of four inputs.
[[nodiscard]] inline bool trellisStaged(const KernelCalibration &calibration) noexcept {
  return calibration.matmulLanes == MatmulLanes::Pairs;
}

// The last of the rows whose steps run the projection kernels of one of `rows` rows (ExecutionPlans::decodeRowClasses).
[[nodiscard]] uint32_t projectionClassRows(const KernelCalibration &calibration, uint32_t rows,
                                           bool trellis = false) noexcept;
// Whether the prefill tile beats the matrix tile; only valid on a device with MatmulLanes::Quads.
[[nodiscard]] bool prefillTakes(const KernelCalibration &calibration, uint32_t rows, LinearMatrix matrix,
                                const UnitFormats &unit) noexcept;
// Only prefill: under On a decode step takes neither the int8 prefill tile nor the int8 expert passes.
[[nodiscard]] bool int8PrefillPaths(const KernelCalibration &calibration, Int8Activations int8Activations,
                                    StepKind step) noexcept;
// Whether the int8 prefill tile takes the segment on this device.
[[nodiscard]] bool int8PrefillTakes(const KernelCalibration &calibration, const QuantizedSegment &segment) noexcept;
// Each partition needs whole rotation blocks and whole 128-input PQ2_0 blocks.
[[nodiscard]] bool decodeInt8TakesSplits(uint32_t k, uint32_t splits) noexcept;
[[nodiscard]] LinearConfig selectProjection(const KernelCalibration &calibration, Int8Activations int8Activations,
                                            StepKind step, LinearWorkload workload, const UnitFormats &unit) noexcept;
[[nodiscard]] LinearConfig trellisProjection(const KernelCalibration &calibration, LinearWorkload workload,
                                             uint32_t bits16) noexcept;
// Every configuration a decode plan of the workload may take when only its shape is known, for arena bounds.
[[nodiscard]] std::vector<LinearConfig> decodeConfigurations(const KernelCalibration &calibration,
                                                             Int8Activations int8Activations, StepKind step,
                                                             LinearWorkload workload, const UnitFormats &unit);

// A bf16 prefill dispatch's, past which its rows run in short groups. Every split of the rows writes the same bits.
[[nodiscard]] uint32_t prefillWholeGroups(const KernelCalibration &calibration, uint32_t rows,
                                          uint32_t columns) noexcept;
// The row groups placed side by side, which share one stream of a column's weights. Every walk writes the same bits.
[[nodiscard]] uint32_t prefillWalk(const KernelCalibration &calibration, uint32_t format, uint32_t groups) noexcept;
// Whether the simdgroups of a bf16 prefill threadgroup share one stage. Both forms write the same bits.
[[nodiscard]] bool prefillSharesStage(const KernelCalibration &calibration, uint32_t format, uint32_t rows,
                                      uint32_t columns, uint32_t k) noexcept;
// The row tiles down a column that an int8 prefill dispatch takes before the next. Every walk writes the same bits.
[[nodiscard]] uint32_t int8PrefillWalk(const KernelCalibration &calibration, uint32_t rows, uint32_t k,
                                       uint32_t kernelFormat) noexcept;
// The row tiles a threadgroup of an int8 prefill dispatch stacks: in the plane formats all of a chunk of 3, 5 or 7
// where that pays, else 1, or 2 of an even count with int8PairsRowTiles.
[[nodiscard]] uint32_t int8PrefillStack(const KernelCalibration &calibration, uint32_t rows, uint32_t columns,
                                        uint32_t k, uint32_t kernelFormat) noexcept;
// An int8 prefill threadgroup's row tiles by strips of 32 columns, each tile computed by a team of `team` simdgroups.
struct Int8PrefillThreadgroup final {
  uint32_t stack, across;
};
[[nodiscard]] Int8PrefillThreadgroup int8PrefillThreadgroup(const KernelCalibration &calibration, uint32_t rows,
                                                            uint32_t columns, uint32_t k, uint32_t kernelFormat,
                                                            uint32_t team) noexcept;
// Whether the int8 prefill tile computes this gate and up in one pass, to the bits of two.
[[nodiscard]] bool int8PairTakes(const KernelCalibration &calibration, uint32_t rows, const Projection &gate,
                                 const Projection &up) noexcept;
[[nodiscard]] FloatPlan selectFloatPlan(const KernelCalibration &calibration, uint32_t rows, uint32_t outputSize,
                                        uint32_t formatId, uint32_t inputSize) noexcept;
// The accelerator tile's 64-row tiles that `rows` fill; 0 without accelerators or below its fewest rows.
[[nodiscard]] uint32_t floatTileRows(const KernelCalibration &calibration, uint32_t rows) noexcept;

// One plan per step serves every block, so this is the format of most routers; F32 for none.
[[nodiscard]] uint32_t moeRouterFormat(std::span<const BlockMoeWeights *const> blocks) noexcept;
// MoeShape::int8Routes for these blocks.
[[nodiscard]] uint32_t moeInt8Routes(std::span<const BlockMoeWeights *const> blocks) noexcept;
// MoeShape::codedIntermediate for them.
[[nodiscard]] bool moeCodedIntermediate(std::span<const BlockMoeWeights *const> blocks) noexcept;
// Whether most of the routed expert tensors are in grid lookup formats; one plan per step serves every block.
[[nodiscard]] bool moeGridLookupExperts(std::span<const BlockMoeWeights *const> blocks) noexcept;
// moeInt8Routes where every block's passes all take int8 rows, where only some do, and of ungated blocks.
inline constexpr uint32_t kInt8PassRoutesPerExpert = 6, kInt8GateUpRoutesPerExpert = 24,
                          kInt8UngatedRoutesPerExpert = 2;
[[nodiscard]] MoeConfig selectMoe(const KernelCalibration &calibration, Int8Activations int8Activations,
                                  StepKind step, const MoeShape &shape, uint32_t routerFormat,
                                  uint32_t rows) noexcept;

// Hy4's alone, below. The tile amortizes a load of the weights over its rows, which the dot repeats a row.
enum class PerHeadProjectionTile { Dot, Mma };
[[nodiscard]] PerHeadProjectionTile selectPerHeadProjection(const KernelCalibration &calibration,
                                                            uint32_t rows) noexcept;

enum class Hy4IndexScoreTile : uint8_t { Decode, Mma };
// Unmeasured.
[[nodiscard]] constexpr Hy4IndexScoreTile selectHy4IndexScore(uint32_t maxRowsPerSequence,
                                                              bool neuralAccelerator) noexcept {
  return maxRowsPerSequence == 1 || !neuralAccelerator ? Hy4IndexScoreTile::Decode : Hy4IndexScoreTile::Mma;
}

struct LatentAttentionTile final {
  bool matrix;
  uint32_t splits;
  // Two rows a threadgroup on the matmul units, in a layer of at most 32 heads.
  bool pairRows;
  // The parts of an unpaired row's keys and of its scores' width on the matmul units.
  uint32_t matrixSplits = 1;
  uint32_t scoreSplits = 1;
};
// A decode step's most rows.
inline constexpr uint32_t kLatentUnpairedRows = SPLASH_MAXIMUM_BATCH_WIDTH * SPLASH_TARGET_VERIFY_ROWS;
// `matmulUnits`: the matrix passes run on them.
[[nodiscard]] LatentAttentionTile selectLatentAttention(const KernelCalibration &calibration, uint32_t rows,
                                                        bool matmulUnits) noexcept;

} // namespace splash::ops
