#pragma once

#include "diffusion/Weights.hpp"
#include "metal/CommandGraph.hpp"

#include <cstdint>

// The dispatches of rows and projections (metal/abi/Diffusion.h,
// kernels/diffusion/{rows,projection}.metal). A projection reads the rows it
// multiplies and their scales in whole tiles (paddedRows); all else is read and
// written by the rows there are.
namespace splash::diffusion {

// The tiles that `count` rows or values take.
[[nodiscard]] constexpr uint32_t tiles(uint32_t count, uint32_t tile) noexcept { return (count + tile - 1) / tile; }
[[nodiscard]] constexpr uint32_t paddedRows(uint32_t rows) noexcept {
  return tiles(rows, DIFFUSION_TILE_ROWS) * DIFFUSION_TILE_ROWS;
}

// Throws unless the GPU holds the kernels' matmul tiles in its registers as
// they expect (kernels/diffusion/tiles.h).
void requireTileLayout(metal::MetalBackend &backend);

// Rows a projection multiplies, for int8 weights rotated as these are: bf16, or
// for those alone int8 with a scale a row.
struct ProjectionRows final {
  metal::MetalBuffer values;
  metal::MetalBuffer scales;
  bool ane = false;  // for the Neural Engine, whose scales are fp16
  [[nodiscard]] bool quantized() const noexcept { return static_cast<bool>(scales); }
};

// The rows that a half of a block, its attention or its feed-forward, has in
// each class of a modulation table: a shift, a scale and a gate.
inline constexpr uint32_t kHalfRows = DIFFUSION_MODULATION_ROWS / 2, kScaleRow = 1, kGateRow = 2;

// The class of a row: denoisers may have more than 256, one for each noise level
// of a mask and modality.
using RowClass = uint16_t;

// The modulation of one half of a block, by the class of each row.
struct Modulation final {
  metal::MetalBuffer table;    // the block's, bf16 [class][DIFFUSION_MODULATION_ROWS][hidden]
  metal::MetalBuffer classes;  // RowClass [row]
  uint32_t firstRow = 0;       // the half's in a class: 0, or kHalfRows for the feed-forward's
};

struct Heads final {
  uint32_t queries = 0, keys = 0;  // how many
  uint32_t size = 0;               // 128, 64 or 256
  uint32_t rotary = 0;             // leading dimensions that rotate
  bool neighbours = false;         // whether 2i turns with 2i + 1, or i with rotary / 2 + i
  float epsilon = 0.0f;
  metal::MetalBuffer queryNorm, keyNorm;
  metal::MetalBuffer angles;       // fp32 [row][rotary]: cosines, then sines
};
// Heads of so many dimensions lie as so many planes, one head after another:
// one, or two of those of 256 (DIFFUSION_ATTENTION_WIDE_HEAD).
[[nodiscard]] constexpr uint32_t headPlanes(uint32_t size) noexcept {
  return size == DIFFUSION_ATTENTION_WIDE_HEAD ? 2 : 1;
}
// bf16 [plane][headRows][dimension]
struct HeadTensors final {
  metal::MetalBuffer queries, keys, values;
  uint32_t headRows = 0;
};

// Makes the rows that `weights` multiply from `rows` fp32 ones of `residual`:
//   RMSNorm(row) (x) norm (1 + scale) + shift
// or, `centered`, with a LayerNorm.
void addNormalizedRows(metal::CommandGraph &graph, const metal::MetalBuffer &residual, const metal::MetalBuffer &norm,
                       float epsilon, bool centered, const Modulation &modulation, const ProjectionWeights &weights,
                       const ProjectionRows &output, uint32_t rows);
// Makes the rows that int8 weights multiply of `rows` bf16 ones of `inputs`
// values; bf16 ones may lie where these do.
void addPlainRows(metal::CommandGraph &graph, const metal::MetalBuffer &source, const ProjectionRows &output,
                  uint32_t rows, uint32_t inputs);
// Makes the rows that `weights` multiply of `rows` fp32 ones of `residual` as they are.
void addResidualRows(metal::CommandGraph &graph, const metal::MetalBuffer &residual, const ProjectionWeights &weights,
                     const ProjectionRows &output, uint32_t rows);

// Rows of weights that lie in a format of metal/abi/QuantFormat.h. `inputScales`: bf16
// [input], what each input is multiplied by before them; none: one.
struct PackedWeights final {
  metal::MetalBuffer rows;
  uint32_t format = 0;
  metal::MetalBuffer inputScales{};
};
// Writes `rows` such rows of `inputs` values as a projection takes them: in bf16 or, for
// int8 `output`, rotated and rounded as Comfy-Org's int8 weights are, with their scales
// as the Neural Engine takes them in `aneScales`, too.
void addWrittenRows(metal::CommandGraph &graph, const PackedWeights &packed, const ProjectionRows &output,
                    const metal::MetalBuffer &aneScales, uint32_t rows, uint32_t inputs);

// The norm of what a half of a block adds to the residual, ahead of its gate:
// RMSNorm(row) (x) weight. A row's size is known only once all its sums are
// there, so they wait for it in `rows`, unless they are computed already.
struct UpdateNorm final {
  metal::MetalBuffer weight;  // bf16 [output]; none: no norm
  float epsilon = 0.0f;
  metal::MetalBuffer rows;    // for bf16 [row][output]
  [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(weight); }
};

// How a GPU makes a projection's sums. What the threadgroups that run at once read of
// the weights has to stay cached, which weights of bf16 make harder than those of int8
// (Apple's Metal Performance Primitives Programming Guide, 2.3.3 and 2.3.4). Of what
// productPlan chooses only the parts change a bit, as each rounds its sums.
struct ProductPlan final {
  // The most inputs a dispatch multiplies of a projection that adds to what its output
  // holds, as a gated residual's does: wider rows go in parts, a dispatch each.
  uint32_t partInputs = DIFFUSION_PART_INPUTS;
  // Whether the simdgroups of a threadgroup wait for each other every
  // DIFFUSION_STEP_INPUTS: they drift apart along the inputs otherwise.
  bool steps = false;
  // Whether a SwiGLU makes its gates in a dispatch of their own. The values' weights lie
  // half a matrix from the gates': in one dispatch some threadgroups are at these while
  // others are at those.
  bool gatesApart = false;
  bool operator==(const ProductPlan &) const = default;
};
// A 12-core M6 (Apple family 11) takes 105 ms so for a block of 4,096 rows of
// Qwen-Image's in bf16 and 210 for one of 4,300 of MiniMax-H3's, in place of 160 and 435
// by the plan of the others. The steps take 7 % off MiniMax-H3's in int8, whose parts
// stay as they are: finer ones gained a tenth at most, and would round otherwise than
// before. A 16-core M5 Pro takes as long by either plan, or a hundredth longer by this one.
[[nodiscard]] constexpr ProductPlan productPlan(uint32_t appleGpuFamily, bool int8Weights) noexcept {
  if (appleGpuFamily < 11) return {};
  return int8Weights ? ProductPlan{.steps = true} : ProductPlan{.partInputs = 2048, .steps = true, .gatesApart = true};
}

// Where an adapter's first projection of a call's rows goes: its fp32 sums,
// and the rows of its second one that they make.
struct AdapterRows final {
  metal::MetalBuffer sums;
  ProjectionRows rows;
};
// A projection of `count` rows through one epilogue (kernels/diffusion/
// projection.metal), with its adapter's update if it has one.
struct ProjectionCall final {
  const ProjectionWeights &weights;
  ProjectionRows rows;
  uint32_t count = 0;
  const ProjectionAdapter *adapter = nullptr;
  AdapterRows adapterRows{};
  ProductPlan plan{};
};
// The sums themselves, fp32 [row][output].
void addSums(metal::CommandGraph &graph, const ProjectionCall &call, const metal::MetalBuffer &sums);
// The same in bf16, for another projection to multiply or as its weights.
void addValues(metal::CommandGraph &graph, const ProjectionCall &call, const metal::MetalBuffer &values);
void addHeads(metal::CommandGraph &graph, const ProjectionCall &call, const Heads &heads, const HeadTensors &output);
// residual += gate (x) sums, or gate (x) norm(sums) with a norm.
void addGatedResidual(metal::CommandGraph &graph, const ProjectionCall &call, const Modulation &modulation,
                      const metal::MetalBuffer &residual, const UpdateNorm &norm = {});
void addSwiGlu(metal::CommandGraph &graph, const ProjectionCall &call, const metal::MetalBuffer &hidden);

// Rows of a projection that the Neural Engine computed (diffusion/AneBlock.hpp).
struct ComputedRows final {
  metal::MetalBuffer values;   // fp16 [row][outputs + DIFFUSION_ANE_ROW_END]
  metal::MetalBuffer spoiled;  // uint32, set once a value that is not finite is read
  uint32_t outputs = 0, count = 0;
};
void addHeads(metal::CommandGraph &graph, const ComputedRows &rows, const Heads &heads, const HeadTensors &output);
void addGatedResidual(metal::CommandGraph &graph, const ComputedRows &rows, const Modulation &modulation,
                      const metal::MetalBuffer &residual, const UpdateNorm &norm = {});

} // namespace splash::diffusion
