#pragma once

// Latent attention (kernels/shared/latent_attention.metal), DeepSeek-V4.1's:
// every query head of a row attends to the row's keys, latents of
// LATENT_ATTENTION_DIM values each its own value, which all heads share,
// beside a sink logit per head. A row's keys are indices of bf16 latents
// (metal/abi/LatentAttention.h): its window's, the layer's own latents of the
// last positions (the step's, and a ring of those before it), and the
// compressed latents its indexer selected (a pool's, or a sequence's pages').

#include "metal/CommandGraph.hpp"
#include "metal/abi/LatentAttention.h"

#include <cstdint>
#include <span>

namespace splash::ops {

struct LatentAttention final {
  // The window latents a step's keys name: the step's own (`step`), and,
  // with ringSlots, a ring of the last ones before the step (`ring`).
  struct WindowLatents final {
    metal::MetalBuffer step;
    metal::MetalBuffer ring;
    uint32_t ringSlots = 0;
  };
  // The compressed latents a step's keys name: a pool of them (`pool`, a
  // key its index-th), or a sequence's pages (kv::Layout of one head of
  // LATENT_ATTENTION_DIM, keys token-major) through its page table, a key the
  // latent at the place of the position it names, in the region `kv`.
  struct CompressedKeys final {
    metal::MetalBuffer pool;
    metal::MetalBuffer pageTable;
    SplashKvLayer kv{};
    bool packedFp4 = false;
  };
  // out = fp32 [rows][heads][LATENT_ATTENTION_DIM]: each head of q (bf16
  // [rows][heads][LATENT_ATTENTION_DIM]) over its row's keys, the first
  // counts[row] of indices [rows][keyStride] (uint32) into `window` or
  // `compressed`, its scores scaled by `scale`, and its sink of `sinks`
  // (fp32 [heads]). `scores` (fp32 [rows][heads][keyStride]) holds the
  // weights between the passes, and `parts` (partBytes, none for many rows)
  // the sums over parts of the keys.
  // neuralAccelerator 为 true 时在多行步优先派发 Metal 4 NAX 大瓦片（适用于 Apple10+ M5/M6），
  // 为 false 时保持 8x8 sgmatrix 路径（适用于无 BF16 NAX 的 Apple8/9）。
  static void add(metal::CommandGraph &graph, metal::MetalBuffer q, const WindowLatents &window,
                  const CompressedKeys &compressed, metal::MetalBuffer indices, metal::MetalBuffer counts,
                  metal::MetalBuffer sinks, metal::MetalBuffer scores, metal::MetalBuffer parts,
                  metal::MetalBuffer out, uint32_t heads, uint32_t keyStride, float scale, uint32_t rows,
                  bool neuralAccelerator = false);
  // The same with a pool of window latents and a pool of compressed ones.
  static void add(metal::CommandGraph &graph, metal::MetalBuffer q, metal::MetalBuffer window,
                  metal::MetalBuffer compressed, metal::MetalBuffer indices, metal::MetalBuffer counts,
                  metal::MetalBuffer sinks, metal::MetalBuffer scores, metal::MetalBuffer parts,
                  metal::MetalBuffer out, uint32_t heads, uint32_t keyStride, float scale, uint32_t rows,
                  bool neuralAccelerator = false);
  // 多道合并解码 Metal 4 NAX 隐注意力输入：各道步内隐向量按 [lane * laneRows][512] 连续存放，
  // rings 与 compressed（分页页表或压缩池）按道号数组传入地址表，单次派发覆盖全部活跃道。
  struct BatchedLanes final {
    metal::MetalBuffer step;
    std::span<const metal::MetalBuffer> rings;
    std::span<const metal::MetalBuffer> compressed;
    uint32_t ringSlots = 0;
    uint32_t laneRows = 0;
    bool paged = false;
    bool packedFp4 = false;
    SplashKvLayer kv{};
  };
  // 功能：将多道解码步的隐注意力合并为单次 Metal 4 NAX 分数/Softmax/值加权派发，消除串行小网格调度与核闲置；
  //      当传入 parts 缓冲且总行数偏低时自动启用沿键维 Split-K 饱和多核。
  // 参数：graph 计算图；q 全道查询；lanes 多道窗口环与压缩键描述；indices/counts/sinks/scores/out 全道缓冲；
  //      heads/keyStride/scale 形状与缩放；parts 可选 Split-K 部分和暂存缓冲。
  // 返回值：无。
  static void addBatched(metal::CommandGraph &graph, metal::MetalBuffer q, const BatchedLanes &lanes,
                         metal::MetalBuffer indices, metal::MetalBuffer counts, metal::MetalBuffer sinks,
                         metal::MetalBuffer scores, metal::MetalBuffer out, uint32_t heads, uint32_t keyStride,
                         float scale, metal::MetalBuffer parts = {});
  // 功能：查询是否启用 Metal 4 NAX 单遍 FP16 值加权路径（默认开启，设 SPLASH_DS41_LATENT_VALUES_FP16=0/off/false 可退回双 BF16 残差）。
  // 参数：无。
  // 返回值：启用返回 true，显式关闭返回 false。
  [[nodiscard]] static bool valuesFp16Enabled() noexcept;
  // 功能：查询是否允许使用 Metal 4 NAX 隐注意力路径（未设置 SPLASH_DS41_LATENT_MMA=1 强制回退时为 true）。
  // 参数：无。
  // 返回值：允许使用 NAX 路径返回 true，否则返回 false。
  [[nodiscard]] static bool naxEnabled() noexcept;
  // A step's key lists for add: indices (uint32 [rows][keyStride]) and
  // counts (uint32 [rows]) of each row's `window` window keys that end at
  // positions[row] (uint32 [rows]), as slots of a pool of `ring` latents
  // (position p at slot p % ring), then of its selected groups, those of its
  // line of `selected` (uint32 [rows][selectedStride], ascending, then
  // LATENT_INDEX_NONE) before the first LATENT_INDEX_NONE; selectedStride 0
  // reads none.
  static void addKeys(metal::CommandGraph &graph, metal::MetalBuffer positions, metal::MetalBuffer selected,
                      metal::MetalBuffer indices, metal::MetalBuffer counts, uint32_t window, uint32_t ring,
                      uint32_t selectedStride, uint32_t keyStride, uint32_t rows);
  // The key lists of a sequence's step whose window keys name WindowLatents:
  // a position below `committed` (the sequence's tokens before the step) its
  // slot p % ring of the ring, one at or past it the step's latent p -
  // committed (slot ring + p - committed); and, with `ratio`, whose selected
  // groups are a sequence's pages' (CompressedKeys::pageTable), group g the
  // position (g + 1) * ratio - 1 of its place. With `limits` (uint32 per
  // lane), its rows from limits[lane] on have no keys: a verify lane's rows
  // past the ones it verifies, which attend nothing.
  struct SplitKeys final {
    uint32_t window = 0;
    uint32_t ring = 0;
    uint32_t committed = 0;
    uint32_t ratio = 0;
    metal::MetalBuffer limits{};
    uint32_t lane = 0;
    // CED 受限重放的局部滑动窗口最小绝对位置下界（0 表示不截断）。
    uint32_t windowFloor = 0;
  };
  static void addKeys(metal::CommandGraph &graph, metal::MetalBuffer positions, metal::MetalBuffer selected,
                      metal::MetalBuffer indices, metal::MetalBuffer counts, SplitKeys keys, uint32_t selectedStride,
                      uint32_t keyStride, uint32_t rows);
  // A sequence's ring of its window's last latents after a step
  // (LatentRingParams), each of `ring` slots of LATENT_ATTENTION_DIM bf16
  // values: of ringIn, the ring before the step, and the step's latents
  // `step` of positions from `committed` on, up to `rows` of them or, with
  // `retained` (a chain's row mask per lane), as many as lane `lane`
  // retained.
  static void addRingUpdate(metal::CommandGraph &graph, metal::MetalBuffer ringIn, metal::MetalBuffer step,
                            metal::MetalBuffer ringOut, metal::MetalBuffer retained, uint32_t committed,
                            uint32_t rows, uint32_t ring, uint32_t lane = 0);
  // A paired KV source's open group after a verify's retained rows
  // (LatentOpenParams): `open` (fp32 [2][width], kv then gate) from the
  // step's kv and gate projections (fp32 [rows][width], row 0 the position
  // before the step's first) where lane `lane`'s retained rows leave a
  // group open.
  static void addOpenCommit(metal::CommandGraph &graph, metal::MetalBuffer kv, metal::MetalBuffer gate,
                            metal::MetalBuffer open, metal::MetalBuffer retained, uint32_t committed, uint32_t width,
                            uint32_t lane);
  // A decode step's rows of `words` 32-bit words between the packed layout
  // `packed` (SplashLaneRows a lane, as its proposer writes it) and lanes of
  // `stride` rows from row lane * stride (LatentLaneRowsParams): gathering,
  // `from` packed into `to` laid out so, each lane's row count into
  // `counts`, that layout into `strided`, each row's position from
  // committed[lane] into `positions` and each lane's groups' positions into
  // `groups` (`groupStride` a kind); else `from` laid out so back into `to`
  // packed, the rows of each lane's packed layout alone.
  struct LaneRows final {
    metal::MetalBuffer packed;
    metal::MetalBuffer counts{};
    metal::MetalBuffer strided{};
    metal::MetalBuffer positions{};
    metal::MetalBuffer groups{};
    uint32_t groupStride = 0;
  };
  static void addLaneRows(metal::CommandGraph &graph, metal::MetalBuffer from, metal::MetalBuffer to,
                          const LaneRows &layout, std::span<const uint32_t> committed, uint32_t stride,
                          uint32_t words, bool gather);
  // The parts the values pass splits each of `rows` rows' keys into.
  [[nodiscard]] static uint32_t splits(uint32_t rows) noexcept;
  // The bytes of the sums over parts of the keys `rows` rows take.
  [[nodiscard]] static uint64_t partBytes(uint32_t heads, uint32_t rows) noexcept;
};

} // namespace splash::ops
