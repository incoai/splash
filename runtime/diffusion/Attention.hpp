#pragma once

#include "diffusion/Arithmetic.hpp"
#include "diffusion/Operators.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace splash::diffusion {

// What a kernel multiplies the scores of heads of so many dimensions by
// (DiffusionAttentionParams::scale).
[[nodiscard]] float scoreScale(uint32_t dimensions);

// The code of a row's greatest probability in int8, as its log2: of all eight bits
// or, over many keys, as much as a sum holds in an int however the row attends. `most`:
// what a key's value adds to one at the most, on the mean of them all, for each code.
[[nodiscard]] float greatestShare(uint32_t keys, float most) noexcept;

// The keys and values of a sequence of `rows` rows as SelfAttention computes
// with them, of `heads` planes of 128 dimensions: in int8, or in bf16 as the heads
// hold them. Their scales and means are their own, so they stay as they are whatever
// rows attend them.
struct KeyCodes final {
  KeyCodes() = default;
  KeyCodes(metal::MetalBackend &backend, Arithmetic arithmetic, uint32_t heads, uint32_t rows);
  [[nodiscard]] static uint64_t bytes(Arithmetic arithmetic, uint32_t heads, uint32_t rows) noexcept;

  Arithmetic arithmetic = Arithmetic::Bf16;
  uint32_t rows = 0, headRows = 0;
  metal::MetalBuffer keys, values;  // [plane][headRows][128], int8 and uint8 or both bf16
  metal::MetalBuffer keyScales, valueScales, means;  // in int8 alone
};

// The runs of keys that a sequence reads and leaves: `before`, that of the rows
// before its own, which its rows attend too, and `kept`, where its own stays
// for rows after them. A denoiser whose prompt is the same at every step keeps
// the prompt's.
struct KeyRuns final {
  const KeyCodes *before = nullptr, *kept = nullptr;
};

// Which row each place of the codes is of, where that is not the row itself
// (diffusion/SparseAttention.hpp): one of several orders a head.
struct RowOrders final {
  metal::MetalBuffer order;   // uint32 [order][headRows], or DIFFUSION_NO_ROW
  metal::MetalBuffer orders;  // uint32 [head]
  uint32_t places = 0;        // that the codes fill
};

// The attention of a sequence over itself in int8 (kernels/diffusion/
// attention_int8.metal), or in bf16 of the heads themselves (attention_bf16.metal, or
// attention_alu.metal on a GPU without matrix units):
// softmax(queries keys^T / sqrt(d)) values of heads of d dimensions, 128 or 256. It
// is for a denoiser's thousands of rows: over 4,396 of 32 heads, a text around a
// picture, it takes 8.8 ms on a 16-core M5 Pro where ops::DenseAttention, in
// bf16, takes 44. That is for blocks that run once, over a prompt, and lets heads
// share keys.
class SelfAttention final {
public:
  SelfAttention() = default;
  // With a workspace for heads of up to `headRows` rows, which bf16 needs none of, and
  // of so many planes of 128 dimensions each (headPlanes): of two the scores add up.
  SelfAttention(metal::MetalBackend &backend, Arithmetic arithmetic, uint32_t heads, uint32_t headRows,
                uint32_t planes = 1);
  [[nodiscard]] static uint64_t int8WorkspaceBytes(uint32_t heads, uint32_t headRows) noexcept;

  // The codes of all rows, or of those at the places of `orders`, or in bf16 a copy
  // of the keys and values to keep. Of the heads' rows `rows` are the sequence's,
  // and the others fill up a tile of 32 keys or more.
  void addCodes(metal::CommandGraph &graph, const HeadTensors &heads, uint32_t rows, const KeyRuns &runs = {},
                const RowOrders &orders = {}) const;
  // What the `count` rows from `first` on, a multiple of
  // DIFFUSION_ATTENTION_ROWS, attend of all, to the first rows of the output. It
  // is bf16 [row][head][128], and in int8 may take the memory of the heads, which
  // only addCodes() reads. A row attends all keys, or those before its end of
  // `ends` (ops::DenseAttentionReach), and all of `runs.before`, which are of the
  // same arithmetic.
  void addAttended(metal::CommandGraph &graph, const HeadTensors &heads, uint32_t first, uint32_t count,
                   const metal::MetalBuffer &output, uint32_t rows, const metal::MetalBuffer &ends = {},
                   const KeyRuns &runs = {}) const;

  [[nodiscard]] Arithmetic arithmetic() const noexcept { return arithmetic_; }
  // In int8, what addCodes() makes, as the first buffers of a kernel that attends
  // with it, up to the output.
  [[nodiscard]] metal::BufferList codes(const metal::MetalBuffer &output) const;

private:
  // The bytes of the queries, keys or values it computes with.
  [[nodiscard]] uint64_t codeBytes(uint32_t headRows) const noexcept;
  // The rows' own keys and values as it computes with them: where their codes go,
  // or in bf16 the heads' or the copy to keep.
  [[nodiscard]] KeyCodes ownCodes(const HeadTensors &heads, uint32_t rows, const KeyRuns &runs) const;

  metal::MetalBackend *backend_ = nullptr;
  Arithmetic arithmetic_ = Arithmetic::Bf16;
  uint32_t heads_ = 0, planes_ = 1;  // the planes of all heads, and of one
  float scoreScale_ = 0.0f;
  // In int8 alone.
  KeyCodes own_;
  metal::MetalBuffer queryCodes_, queryScales_, ranges_, beforeWeights_;
};

// Rows that follow one another.
struct RowRun final {
  uint32_t row = 0, rows = 0;
};
// Rows that attend the same ones.
struct AttendingRows final {
  std::vector<RowRun> queries, keys;
};
// Which rows attend which, as the kernel's tables (metal/abi/Diffusion.h). A
// row is among the queries of one group.
struct AttentionPlan final {
  AttentionPlan() = default;
  AttentionPlan(metal::MetalBackend &backend, std::span<const AttendingRows> groups);

  metal::MetalBuffer queryRuns, keyRuns;
};

// The attention of rows by a plan, in bf16 (kernels/diffusion/
// unit_attention.metal): softmax(queries keys^T / 8) values of heads of 64
// dimensions, whose queries and keys have a mean square of 1, as a norm
// without weights leaves them. It reads whole tiles of 32 keys and values,
// finite past a run's rows, and writes bf16 [row][head][64].
void addUnitAttention(metal::CommandGraph &graph, const AttentionPlan &plan, const HeadTensors &tensors,
                      const metal::MetalBuffer &output, uint32_t heads);

} // namespace splash::diffusion
