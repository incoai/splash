#pragma once

#include "diffusion/AneShare.hpp"
#include "diffusion/Attention.hpp"
#include "diffusion/Operators.hpp"
#include "diffusion/Rotary.hpp"
#include "diffusion/SparseAttention.hpp"
#include "diffusion/Weights.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace splash::diffusion {

class AneBlock;

// The one transformer block of the text encoder, the text refiner, the
// denoisers and MiniMax's pixel decoders:
//   x += gate (x) attention(norm(x) (1 + scale) + shift)
//   x += gate (x) down(silu(g) (x) v), [g | v] = up(norm(x) (1 + scale) + shift)
// where a model without modulation has shift and scale 0 and gate 1
// (plainModulation), and a LayerScale is a gate. With norms of the updates what
// a gate multiplies goes through one more norm.
struct BlockShape final {
  uint32_t hidden = 0;
  uint32_t feedForward = 0;
  uint32_t queryHeads = 0, keyHeads = 0;
  uint32_t headSize = 0;  // 128, 64 of heads whose norms have no weights, or 256 of a denoiser's
  uint32_t rotary = 0;    // a head's leading dimensions that rotate; 0: none
  bool neighbours = false;  // whether 2i turns with 2i + 1, or i with rotary / 2 + i
  bool centered = false;    // whether norm(x) is a LayerNorm, or an RMSNorm
  bool updateNorms = false;  // whether what each half adds has an RMSNorm
  float epsilon = 1e-5f;
  // What any of the blocks attends in (BlockWeights::attentionArithmetic) where
  // attention over heads of 128 runs as SelfAttention; neither: it runs as
  // ops::DenseAttention, whose heads alone may share keys.
  bool int8Attention = false, bf16Attention = false;
  [[nodiscard]] bool selfAttention() const noexcept { return int8Attention || bf16Attention; }
  // The dimensions of a head that lie together (headPlanes).
  [[nodiscard]] uint32_t planeSize() const noexcept { return headSize / headPlanes(headSize); }
  // Whether int8 weights multiply bf16 rows and not int8 ones, as a text encoder's
  // do. The adapters of such blocks are in bf16.
  bool bf16Rows = false;
};

// The rows a block updates.
struct BlockRows final {
  uint32_t rows = 0;
  metal::MetalBuffer residual;  // fp32 [rows][hidden], updated in place
  metal::MetalBuffer classes;   // RowClass [rows], of the modulation table
  metal::MetalBuffer angles;    // fp32 [rows][rotary]: cosines, then sines
  metal::MetalBuffer ends{};    // of the keys each row attends (ops::DenseAttentionReach); none: all
  AttentionPlan plan{};         // of heads of 64 dimensions, in place of `ends`
  uint32_t slot = 0;            // of the workspace, for their queries, keys and values
  // The share of a video's keys that its rows attend one by one
  // (diffusion/SparseAttention.hpp); 1: all of them.
  float density = 1.0f;
};
// So many rows, all of one class, their residual and their angles still to be written.
[[nodiscard]] BlockRows blockRows(metal::MetalBackend &backend, const BlockShape &shape, uint64_t count);
// What they take.
[[nodiscard]] uint64_t rowBytes(const BlockShape &shape, uint64_t count) noexcept;
// The rows at `positions`, their residual still to be written.
[[nodiscard]] BlockRows placedRows(metal::MetalBackend &backend, const BlockShape &shape,
                                   std::span<const Position> positions,
                                   const std::array<std::span<const float>, 3> &frequencies);

// Encodes blocks of one shape, up to the rows and adapter values it was made
// for, in a workspace that each block uses anew.
class Block final {
public:
  // `slots`: how many times `rows` rows' queries, keys and values it holds.
  // `ane`: takes a share of the projections of every block, if there is one
  // (diffusion/AneBlock.hpp). `video`: the last of the rows, which may then
  // attend sparsely.
  Block(metal::MetalBackend &backend, BlockShape shape, uint32_t rows, uint32_t adapterValues = 0, uint32_t slots = 1,
        AneBlock *ane = nullptr, const std::optional<VideoRows> &video = std::nullopt);
  // With one slot.
  [[nodiscard]] static uint64_t workspaceBytes(const BlockShape &shape, uint32_t rows, uint32_t adapterValues = 0,
                                               const std::optional<VideoRows> &video = std::nullopt) noexcept;
  // `modulation`: the block's table, bf16 [class][6][hidden].
  void add(metal::CommandGraph &graph, const BlockWeights &weights, const metal::MetalBuffer &modulation,
           const BlockRows &rows, const BlockAdapters *adapters = nullptr, const KeyRuns &runs = {}) const;
  // The two halves of add(), for rows that attend those of other slots too: their
  // queries, keys and values, which stay in their slot until others take it, and
  // then their updates. Their plan's queries count from the first of the rows,
  // its keys from the first of slot 0.
  void addHeads(metal::CommandGraph &graph, const BlockWeights &weights, const metal::MetalBuffer &modulation,
                const BlockRows &rows, const BlockAdapters *adapters = nullptr) const;
  void addUpdates(metal::CommandGraph &graph, const BlockWeights &weights, const metal::MetalBuffer &modulation,
                  const BlockRows &rows, const BlockAdapters *adapters = nullptr, const KeyRuns &runs = {}) const;
  // to += gate (x) layer(from), of the residuals of `rows` rows: what lies between a
  // ControlNet's and its denoiser's. `gates`: of the first half of a block.
  void addLayer(metal::CommandGraph &graph, const ProjectionWeights &layer, const metal::MetalBuffer &from,
                const metal::MetalBuffer &to, const Modulation &gates, uint32_t rows) const;

private:
  // The heads of rows, from row `first` of their slot on.
  [[nodiscard]] HeadTensors headsOf(const BlockRows &rows, uint32_t first = 0) const;
  // What the Neural Engine takes of rows, by the block's weights: they are int8 there.
  [[nodiscard]] AneShare shareOf(const BlockWeights &weights, const BlockAdapters *adapters,
                                 uint32_t rows) const noexcept;
  // Where the rows go that `weights` multiply, in the type they take them in.
  [[nodiscard]] ProjectionRows inputOf(const ProjectionWeights &weights) const;
  [[nodiscard]] ProductPlan planOf(const ProjectionWeights &weights) const;
  // A run of a sequence's rows.
  [[nodiscard]] BlockRows runOf(const BlockRows &rows, const RowRun &run) const;

  metal::MetalBackend *backend_;
  AneBlock *ane_;
  BlockShape shape_;
  uint32_t rows_;
  ProjectionRows input_;            // the rows a projection multiplies, made for it
  std::vector<HeadTensors> slots_;  // the heads from each slot's first row on
  metal::MetalBuffer attended_, hidden_;
  // The hidden rows' place where all rows have attended before the first go on, and
  // a head tensor's that sparse attention in bf16 moves the heads' rows through.
  metal::MetalBuffer sparseHidden_, spare_;
  SelfAttention int8Attention_, bf16Attention_;
  std::optional<SparseAttention> sparse_;
  AdapterRows adapterRows_;
};

// The modulation of one class that only gates the updates of a block's halves,
// by a value a dimension: a LayerScale. Of rows of any other of `classes` classes
// nothing is updated.
[[nodiscard]] metal::MetalBuffer gateModulation(metal::MetalBackend &backend, std::span<const float> attentionGates,
                                                std::span<const float> feedForwardGates, uint32_t classes = 1);
// The modulation of a model that has none: gates of one.
[[nodiscard]] metal::MetalBuffer plainModulation(metal::MetalBackend &backend, uint32_t hidden);

} // namespace splash::diffusion
