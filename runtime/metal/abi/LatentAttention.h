#pragma once

// Parameters of the latent attention kernels (kernels/shared/latent_attention.metal,
// ops/LatentAttention.cpp), DeepSeek-V4.1's: every query head attends to the
// same keys, latents of LATENT_ATTENTION_DIM values that are each a key and
// its value, plus a sink logit of its own. A row's keys are a list of
// indices of bf16 latents: the window's, an index with
// LATENT_ATTENTION_WINDOW_KEY set, of the step's own latents or of a ring of
// the last ones before the step; and the compressed ones, any other, of a
// pool or, in a paged pass, of a sequence's pages (kv::Layout of one head of
// LATENT_ATTENTION_DIM, keys token-major), there the position of their place.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/KvExtent.h"
#include "metal/abi/VerifyTree.h"

// The latent width the kernels are compiled for (head_dim).
#define LATENT_ATTENTION_DIM 512u
// The bit of a key index that names the window's pool.
#define LATENT_ATTENTION_WINDOW_KEY 0x80000000u
#define LATENT_ATTENTION_THREADS 256u
// The keys a scores threadgroup takes, and the heads a values threadgroup
// sums, each of its threads four values of each head.
#define LATENT_ATTENTION_KEY_BLOCK 32u
#define LATENT_ATTENTION_HEAD_BLOCK 8u
#define LATENT_ATTENTION_VALUE_THREADS (LATENT_ATTENTION_DIM / 4u)
// The matrix passes of a step of more rows than LATENT_ATTENTION_MAX_SPLITS,
// whose values pass splits no keys: a scores threadgroup takes
// LATENT_ATTENTION_MMA_KEYS keys of a row for every head, a values
// threadgroup LATENT_ATTENTION_MMA_VALUES of a row's latent values for every
// head, each in LATENT_ATTENTION_MMA_THREADS threads by 8x8 simdgroup
// matrices.
#define LATENT_ATTENTION_MMA_THREADS 128u
#define LATENT_ATTENTION_MMA_KEYS 64u
#define LATENT_ATTENTION_MMA_VALUES 64u
// Metal 4 NAX 大瓦片隐注意力分块常量：
// - scores_nax：64 头 × 64 键 × 128 隐维步进，128 线程（4 simdgroups），16 KiB 共享内存（4 轮完成 512 维）；
// - values_nax：64 头 × 128 输出维 × 32 键步进，256 线程（8 simdgroups），16 KiB 共享内存，双 BF16 残差保持 < 1e-4 精度；
// - values_nax_f16：单遍 FP16 权重×值加权（10 位尾数，高于后置 FP8 E4M3 量化 7 个保护位），支持 32/64 键步进。
#define LATENT_ATTENTION_NAX_HEADS 64u
#define LATENT_ATTENTION_NAX_SCORE_KEYS 64u
#define LATENT_ATTENTION_NAX_SCORE_K 128u
#define LATENT_ATTENTION_NAX_SCORE_THREADS 128u
#define LATENT_ATTENTION_NAX_VALUE_DIM 128u
#define LATENT_ATTENTION_NAX_VALUE_KEYS 32u
#define LATENT_ATTENTION_NAX_VALUE_F16_KEYS 64u
#define LATENT_ATTENTION_NAX_VALUE_THREADS 256u
// The most parts a values pass splits a row's keys into, so that a decode's
// few rows fill the GPU: each part's sums apart, then added in part order
// (latent_attention_sum).
#define LATENT_ATTENTION_MAX_SPLITS 16u
// Metal 4 NAX 低行解码 Split-K 暂存槽位数（rows * splits <= 64，仅占 8 MiB，保证 R1..R32 满载 M5 Ultra 80 核）。
#define LATENT_ATTENTION_NAX_PART_SLOTS 64u
// The most heads a row has: a scores lane holds two of them.
#define LATENT_ATTENTION_MAX_HEADS 64u

struct LatentAttentionParams {
  uint32_t rows;
  uint32_t heads;
  // The indices a row's list holds room for, and the scores it may write.
  uint32_t key_stride;
  // The scores' scale, head_dim^-0.5.
  float scale;
  // The parts the values pass splits each row's keys into.
  uint32_t splits;
  // The window keys below it name a ring of the window's last latents before
  // the step, those at or past it the step's own latents from slot `ring`
  // on; with 0 every window key names a step latent.
  uint32_t ring;
  // A paged pass's compressed keys' layer region in every extent.
  SplashKvLayer kv;
};

static_assert(sizeof(LatentAttentionParams) == 32,
              "latent attention parameters are 32 bytes on both sides");

// 多道合并解码 Metal 4 NAX 隐注意力参数：将所有活跃道的 q/indices/counts/scores/out 合并单次派发，
// 通过地址表 lane_addrs[0..lanes-1] 与 lane_addrs[lanes..2*lanes-1] 按 lane = row / lane_rows 索引各道窗口环与页表/压缩池。
struct LatentAttentionBatchedParams {
  LatentAttentionParams base;
  uint32_t lane_rows;
  uint32_t lanes;
};

static_assert(sizeof(LatentAttentionBatchedParams) == 40,
              "batched latent attention parameters are 40 bytes on both sides");

// A step's key lists (latent_attention_keys): each row's window, the
// `window` positions that end at its own, then its selected groups, the
// first entries of its line of the indexer's selection (`selected` per row,
// ascending, LATENT_INDEX_NONE past its last; none with `selected` 0). A
// window position p is slot p % ring of one pool; or, `split`, of the ring
// before the step below `committed` (the sequence's tokens before it) and
// step latent p - committed past it, slot ring + p - committed. A selected
// group g is its index; or, with `ratio`, the position (g + 1) * ratio - 1
// of its place in a sequence's pages.
struct LatentAttentionKeysParams {
  uint32_t rows;
  uint32_t window;
  uint32_t ring;
  uint32_t selected;
  uint32_t key_stride;
  uint32_t committed;
  uint32_t split;
  uint32_t ratio;
  // With `limited`, a row from limits[lane] on (a verify lane's rows past
  // the ones it verifies) has no keys.
  uint32_t limited;
  uint32_t lane;
  // CED 解码层受限重放的滑动窗口下界位置（0 表示无下界限制；非 0 时禁止访问早于 floor 的窗口槽位）。
  uint32_t floor;
  uint32_t pad;
};

static_assert(sizeof(LatentAttentionKeysParams) == 48,
              "latent attention key list parameters are 48 bytes on both sides");

// A sequence's ring of its window's last latents after a step
// (latent_ring_update): each slot s of `ring` holds the latent of the last
// position before `end` with p % ring == s, the step's latent p - committed
// where p is at or past `committed`, else the ring's before the step. `end`
// is committed + rows, or, `retained`, committed plus the step's retained
// rows of lane `lane` (a buffer of a row mask a lane, metal/abi/VerifyTree.h,
// of a chain: its set bits count them, at most `rows`).
struct LatentRingParams {
  uint32_t committed;
  uint32_t rows;
  uint32_t ring;
  uint32_t retained;
  uint32_t lane;
};

static_assert(sizeof(LatentRingParams) == 20, "latent ring parameters are 20 bytes on both sides");

// The open group of a paired KV source after a verify's retained rows
// (latent_open_commit, a row mask a lane of a chain, as LatentRingParams
// reads it): with committed + retained odd, the fp32 kv and gate
// projections of position committed + retained - 1, row `retained` of the
// step's, whose row 0 is the position before the step's first; left as they
// were otherwise.
struct LatentOpenParams {
  uint32_t committed;
  uint32_t width;
  uint32_t lane;
};

static_assert(sizeof(LatentOpenParams) == 12, "latent open group parameters are 12 bytes on both sides");

// A decode step's rows between the packed layout its proposer writes
// (SplashLaneRows, metal/abi/VerifyTree.h) and DeepSeek-V4.1's lanes of
// `stride` rows each, lane l's from row l * stride (latent_lane_rows), of
// `words` 32-bit words a row. Gathering (`gather`), row i of lane l takes
// the packed row first + i of its lane, its first where the lane holds fewer
// rows, and the lanes' rows are written as such a layout of stride rows a
// lane, with each lane's row count apart (uint32), and each row's position,
// committed[l] + i, and of each lane its groups' positions, of pairs and of
// single tokens (group_stride entries each, from (lane * 2 + kind) *
// group_stride): (committed[l] / ratio + g) * ratio for g up to stride.
// Scattering, lane l's first rows its packed layout holds go back to their
// packed rows.
struct LatentLaneRowsParams {
  uint32_t lanes;
  uint32_t stride;
  uint32_t words;
  uint32_t gather;
  uint32_t group_stride;
  uint32_t committed[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(LatentLaneRowsParams) == 20 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH, "latent lane rows parameters are 36 bytes on both sides");
