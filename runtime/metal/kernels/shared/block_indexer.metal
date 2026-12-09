#include "metal/abi/BlockIndexer.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/target_rope.h"
#include "metal/kernels/common/verify_tree.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// A block indexer (Qwen3.8-Flash-Next's QSA, for one). Past top_blocks
// complete blocks of BLOCK_INDEXER_BLOCK tokens, a query row attends to the
// top_blocks complete blocks its indexer scores highest and to the tokens
// after its last complete block, which are none when its own token completes
// its block. A block's score is sum over the indexer's heads of
// relu(q_h . k_b) / sqrt(dimension), accumulated in fp32: q_h the row's
// normalized, rotated query heads, k_b the block's pooled key, the
// normalized mean of its tokens' raw keys rotated to its first token's
// position, both stored bf16 as the model computes them. The kernels write
// each row's bitmap of the blocks it attends to (ops/BlockIndexer.cpp), which
// the sparse attention lists its tiles' blocks from
// (ops::PagedAttention::addBlockLists). A verify block's row (the _tree
// kernels, metal/abi/BlockIndexer.h) is at its anchor's position plus its
// depth, and the blocks its path completes are its path's own: it scores
// each from the block key of its path's row that completes it, in the same
// product as a block of the index, so that it scores what the path's rows run
// one at a time would.

constant constexpr uint kDimension = BLOCK_INDEXER_DIMENSION;
constant constexpr uint kHeads = BLOCK_INDEXER_HEADS;
constant constexpr uint kBlock = BLOCK_INDEXER_BLOCK;
constant constexpr uint kPending = BLOCK_INDEXER_PENDING;
constant constexpr uint kPairs = SPLASH_TARGET_ROPE_PAIRS; // rotated pairs (i, i + kPairs)
constant constexpr uint kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
constant constexpr uint kPageBlocks = kPageTokens / kBlock;

// Lane `lane` of a dispatch of `lanes`, none past a batch.
inline bool indexer_lane(uint lane, uint lanes) {
  return lane < min(lanes, SPLASH_MAXIMUM_BATCH_WIDTH);
}

// The pooled key of block `block` of a lane's index, its index table's entry
// of the block's page, for the layer whose index is `offset` bytes into each
// entry's plane.
inline device bfloat *indexer_block_key(device const SplashKvPage *index_table, uint offset, uint block) {
  const SplashKvPage entry = index_table[block / kPageBlocks];
  const uint index = splash_kv_page_index(entry);
  return reinterpret_cast<device bfloat *>(splash_kv_extent(entry, index) + offset) +
         (ulong(index) * kPageBlocks + block % kPageBlocks) * kDimension;
}

// The inverse RMS of the threadgroup's kDimension values, one per thread.
inline float indexer_rms_scale(float value, threadgroup float *scratch, uint lane, uint sg) {
  const float sum = simd_sum(value * value);
  if (lane == 0) scratch[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0; g < kDimension / 32; ++g) total += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return rsqrt(total / kDimension + kRmsEpsilon);
}

// Rotates the first 2 kPairs dimensions as the attention does (pairs i,
// i + kPairs by the table's frequency i) and writes the head as bf16.
template <class Table>
inline void indexer_rotate_store(float value, threadgroup float *rotated, Table cosine,
                                 Table sine, device bfloat *out, uint tid) {
  rotated[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float result = value;
  if (tid < kPairs) result = value * cosine[tid] - rotated[tid + kPairs] * sine[tid];
  else if (tid < 2 * kPairs) result = value * cosine[tid - kPairs] + rotated[tid - kPairs] * sine[tid - kPairs];
  out[tid] = bfloat(result);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Threadgroup (row, head, sequence) of 128 threads, of the sequence's rows
// its entry of the command's layout holds: query heads are normalized,
// rotated by the row's RoPE table and written as bf16 [rows][heads][dim];
// the key head (head == heads) is written raw, bf16, to the row's keys. A
// row past its sequence's rows, or a sequence whose rows run past the
// command's, writes nothing.
inline void indexer_project_row(device const float *query, device const float *key, device const float *query_norm,
                                device const float *rope_cos, device const float *rope_sin, device bfloat *queries,
                                device bfloat *keys, device const SplashLaneRows *layout, uint sequences,
                                uint command_rows, uint3 group, threadgroup float *scratch,
                                threadgroup float *rotated, uint tid, uint lane, uint sg) {
  const uint head = group.y;
  if (!indexer_lane(group.z, sequences)) return;
  const SplashLaneRows rows = layout[group.z];
  if (group.x >= rows.rows || ulong(rows.first) + rows.rows > command_rows) return;
  const ulong row = ulong(rows.first) + group.x;
  if (head == kHeads) {
    keys[row * kDimension + tid] = bfloat(key[row * kDimension + tid]);
    return;
  }
  const float value = query[(row * kHeads + head) * kDimension + tid];
  const float scale = indexer_rms_scale(value, scratch, lane, sg);
  indexer_rotate_store(value * scale * query_norm[tid], rotated, rope_cos + row * kPairs, rope_sin + row * kPairs,
                       queries + (row * kHeads + head) * kDimension, tid);
}

kernel void block_indexer_project(device const float *query [[buffer(0)]],
                                  device const float *key [[buffer(1)]],
                                  device const float *query_norm [[buffer(2)]],
                                  device const float *rope_cos [[buffer(3)]],
                                  device const float *rope_sin [[buffer(4)]],
                                  device bfloat *queries [[buffer(5)]],
                                  device bfloat *keys [[buffer(6)]],
                                  device const SplashLaneRows *layout [[buffer(7)]],
                                  constant BlockIndexerProjectParams &p [[buffer(8)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  indexer_project_row(query, key, query_norm, rope_cos, rope_sin, queries, keys, layout, p.sequences, p.rows, group,
                      scratch, rotated, tid, lane, sg);
}

// Threadgroup (row, sequence) of 128 threads: casts raw indexer keys from fp32
// to bf16 without projecting queries, used on dense steps whose weights write
// fp32.
kernel void block_indexer_project_keys(device const float *key [[buffer(0)]],
                                       device bfloat *keys [[buffer(1)]],
                                       device const SplashLaneRows *layout [[buffer(2)]],
                                       constant BlockIndexerProjectParams &p [[buffer(3)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  if (!indexer_lane(group.y, p.sequences)) return;
  const SplashLaneRows rows = layout[group.y];
  if (group.x >= rows.rows || ulong(rows.first) + rows.rows > p.rows) return;
  const ulong row = ulong(rows.first) + group.x;
  keys[row * kDimension + tid] = bfloat(key[row * kDimension + tid]);
}

// A block's pooled key from the sum of its tokens' raw keys, a thread per
// dimension: their mean, normalized and rotated to the block's first token's
// position (its record) by the target's RoPE scaled by rope_scale, into
// `out` as bf16.
inline void indexer_pool_store(float sum, BlockIndexerBlock block, device const float *key_norm,
                               device const float *inverse_frequencies, float rope_scale, device bfloat *out,
                               threadgroup float *scratch, threadgroup float *rotated, threadgroup float *cosine,
                               threadgroup float *sine, uint tid, uint lane, uint sg) {
  // The block's row of the target's RoPE table, scaled as the queries' are.
  if (tid < kPairs) {
    const float2 rope =
        target_rope_pair(uint3(block.rope[0], block.rope[1], block.rope[2]), inverse_frequencies, tid, rope_scale);
    cosine[tid] = rope.x;
    sine[tid] = rope.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = sum / kBlock;
  const float scale = indexer_rms_scale(mean, scratch, lane, sg);
  indexer_rotate_store(mean * scale * key_norm[tid], rotated, cosine, sine, out, tid);
}

// Threadgroup per block of a prompt sequence of 128 threads: the mean of the
// block's four tokens' raw keys, normalized and rotated to its first token's
// position, into the sequence's index. A token from the sequence's first row
// on is a row's; one before it is in the sequence's pending keys, whose open
// block this is.
kernel void block_indexer_pool(device const BlockIndexerBlock *blocks [[buffer(0)]],
                               device const bfloat *keys [[buffer(1)]],
                               device const bfloat *pending [[buffer(2)]],
                               device const float *key_norm [[buffer(3)]],
                               device const float *inverse_frequencies [[buffer(4)]],
                               device const SplashKvPage *index_table [[buffer(5)]],
                               constant BlockIndexerSequenceParams &p [[buffer(6)]],
                               uint index [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  threadgroup float cosine[kPairs], sine[kPairs];
  if (index >= p.blocks) return;
  const BlockIndexerBlock block = blocks[index];
  const uint first = p.first_position;
  float sum = 0.0f;
  for (uint t = 0; t < kBlock; ++t) {
    const uint position = block.position + t;
    sum += float(position >= first ? keys[ulong(position - first) * kDimension + tid] : pending[t * kDimension + tid]);
  }
  indexer_pool_store(sum, block, key_norm, inverse_frequencies, p.rope_scale,
                     indexer_block_key(index_table, p.index_offset, block.position / kBlock), scratch, rotated,
                     cosine, sine, tid, lane, sg);
}

// Threadgroup (row, lane) of 128 threads over a verify step's lanes' rows on
// the device: a row whose position, its lane's anchor plus its depth, ends a
// block pools the block from its path, its own raw key and its parents' back
// to the anchor and, for the block's tokens before the anchor, the lane's
// pending keys, in the order of the tokens as block_indexer_pool sums them;
// into its block key, rotated by the lane's record of the block (from the
// anchor's block on). Every other row pools nothing.
// Row `row` of lane `batch`'s pool (block_indexer_pool_tree), of its rows'
// raw keys `keys` as bf16: the projection's, or the fp32 keys it rounds.
template <typename Key>
inline void indexer_pool_tree_row(device const BlockIndexerBlock *blocks, device const Key *keys,
                                  device const SplashTreeRow *tree, device const SplashLaneRows *lane_rows,
                                  device const bfloat *pending, device const float *key_norm,
                                  device const float *inverse_frequencies, device bfloat *block_keys,
                                  constant BlockIndexerTreeParams &p, uint row, uint batch, threadgroup float *scratch,
                                  threadgroup float *rotated, threadgroup float *cosine, threadgroup float *sine,
                                  uint tid, uint lane, uint sg) {
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (row >= rows.rows) return;
  const uint anchor = p.first_position[batch], last = anchor + tree[rows.first + row].depth;
  const uint index = last / kBlock - anchor / kBlock;
  if (last % kBlock != kBlock - 1 || index >= p.counts[batch]) return;
  const BlockIndexerBlock block = blocks[ulong(batch) * p.lane_records + index];
  // The rows of the block's tokens from the anchor on: the row at its last,
  // each parent one token before its child.
  uint path[kBlock] = {};
  uint at = row;
  for (uint t = kBlock; t-- > 0 && block.position + t >= anchor;) {
    path[t] = at;
    if (block.position + t > anchor) at = tree[rows.first + at].parent;
  }
  float sum = 0.0f;
  for (uint t = 0; t < kBlock; ++t)
    sum += float(block.position + t >= anchor ? bfloat(keys[(ulong(rows.first) + path[t]) * kDimension + tid])
                                              : pending[t * kDimension + tid]);
  indexer_pool_store(sum, block, key_norm, inverse_frequencies, p.rope_scale,
                     block_keys + (ulong(rows.first) + row) * kDimension, scratch, rotated, cosine, sine, tid, lane,
                     sg);
}

kernel void block_indexer_pool_tree(device const BlockIndexerBlock *blocks [[buffer(0)]],
                                    device const bfloat *keys [[buffer(1)]],
                                    device const SplashTreeRow *tree [[buffer(2)]],
                                    device const SplashLaneRows *lane_rows [[buffer(3)]],
                                    device const bfloat *pending0 [[buffer(4)]],
                                    device const bfloat *pending1 [[buffer(5)]],
                                    device const bfloat *pending2 [[buffer(6)]],
                                    device const bfloat *pending3 [[buffer(7)]], device const bfloat *pending4 [[buffer(8)]], device const bfloat *pending5 [[buffer(9)]], device const bfloat *pending6 [[buffer(10)]], device const bfloat *pending7 [[buffer(11)]],
                                    device const float *key_norm [[buffer(12)]],
                                    device const float *inverse_frequencies [[buffer(13)]],
                                    device bfloat *block_keys [[buffer(14)]],
                                    constant BlockIndexerTreeParams &p [[buffer(15)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  threadgroup float cosine[kPairs], sine[kPairs];
  indexer_pool_tree_row(blocks, keys, tree, lane_rows,
                        SPLASH_LANE_BINDING(group.y, pending0, pending1, pending2, pending3, pending4, pending5, pending6, pending7),
                        key_norm, inverse_frequencies, block_keys, p, group.x, group.y, scratch, rotated, cosine,
                        sine, tid, lane, sg);
}

// A verify step's projection and pool in one dispatch: threadgroup (row,
// head, lane) of 128 threads, the heads past the key's (head == heads + 1)
// pooling the row's block (block_indexer_pool_tree) from the rows' fp32 raw
// keys rounded to the bf16 the projection writes, so that the pool waits for
// no other threadgroup. Its bindings: the projection's (block_indexer_project,
// the lanes' rows for its layout), then the pool's after its keys.
kernel void block_indexer_project_pool_tree(device const float *query [[buffer(0)]],
                                            device const float *key [[buffer(1)]],
                                            device const float *query_norm [[buffer(2)]],
                                            device const float *rope_cos [[buffer(3)]],
                                            device const float *rope_sin [[buffer(4)]],
                                            device bfloat *queries [[buffer(5)]],
                                            device bfloat *keys [[buffer(6)]],
                                            device const SplashLaneRows *lane_rows [[buffer(7)]],
                                            device const BlockIndexerBlock *blocks [[buffer(8)]],
                                            device const SplashTreeRow *tree [[buffer(9)]],
                                            device const bfloat *pending0 [[buffer(10)]],
                                            device const bfloat *pending1 [[buffer(11)]],
                                            device const bfloat *pending2 [[buffer(12)]],
                                            device const bfloat *pending3 [[buffer(13)]], device const bfloat *pending4 [[buffer(14)]], device const bfloat *pending5 [[buffer(15)]], device const bfloat *pending6 [[buffer(16)]], device const bfloat *pending7 [[buffer(17)]],
                                            device const float *key_norm [[buffer(18)]],
                                            device const float *inverse_frequencies [[buffer(19)]],
                                            device bfloat *block_keys [[buffer(20)]],
                                            constant BlockIndexerTreeProjectParams &p [[buffer(21)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  threadgroup float cosine[kPairs], sine[kPairs];
  if (group.y <= kHeads) {
    indexer_project_row(query, key, query_norm, rope_cos, rope_sin, queries, keys, lane_rows, p.tree.lanes, p.rows,
                        group, scratch, rotated, tid, lane, sg);
    return;
  }
  indexer_pool_tree_row(blocks, key, tree, lane_rows,
                        SPLASH_LANE_BINDING(group.z, pending0, pending1, pending2, pending3, pending4, pending5, pending6, pending7),
                        key_norm, inverse_frequencies, block_keys, p.tree, group.x, group.z, scratch, rotated,
                        cosine, sine, tid, lane, sg);
}

// One layer's pending keys of a lane after its tokens before `end` (a thread
// per dimension): those of the block they leave open, from
// end / kBlock * kBlock on, and zero from `end` on. Slot s of the block holds
// the step's key row rows[s] from position `first` on, or before `first`
// the lane's pending keys before the step.
inline void indexer_store_pending(device const bfloat *keys, thread const uint (&rows)[kPending],
                                  device const bfloat *pending_in, device bfloat *pending_out, uint first,
                                  uint end, uint tid) {
  const uint open = end / kBlock * kBlock;
  for (uint slot = 0; slot < kPending; ++slot) {
    const uint position = open + slot;
    bfloat value = bfloat(0.0f);
    if (position < end)
      value = position >= first ? keys[ulong(rows[slot]) * kDimension + tid] : pending_in[slot * kDimension + tid];
    pending_out[slot * kDimension + tid] = value;
  }
}

// One threadgroup of kDimension threads: a sequence's pending keys of one
// layer after its first `retained` rows from first_position, a count the
// host knows, its rows' keys in their order.
kernel void block_indexer_pending(device const bfloat *keys [[buffer(0)]],
                                  device const bfloat *pending_in [[buffer(1)]],
                                  device bfloat *pending_out [[buffer(2)]],
                                  constant BlockIndexerPendingParams &p [[buffer(3)]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint end = p.first_position + p.retained, open = end / kBlock * kBlock;
  uint rows[kPending] = {};
  for (uint slot = 0; slot < kPending; ++slot)
    if (open + slot >= p.first_position) rows[slot] = open + slot - p.first_position;
  indexer_store_pending(keys, rows, pending_in, pending_out, p.first_position, end, tid);
}

// Threadgroup (layer, lane) of kDimension threads, once a verify accepted a
// path of each lane's rows (a row mask, metal/abi/VerifyTree.h, of the lane's
// rows on the device): each block a row of the path completes goes into the
// layer's index, its pooled key that row's block key (block_indexer_pool_tree),
// and the lane's pending keys of the layer become those of the block the path
// leaves open, its rows' raw keys there by depth. A lane's pending keys of
// every layer follow each other. A fold (p.fold_rows) takes the path's first
// p.fold_rows rows alone and writes their pending keys alone, those the
// commit writes where the lane retained exactly those rows: the index is the
// lane's commit's. A path of fewer leaves its pending_out as it was.
kernel void block_indexer_commit(device const bfloat *keys [[buffer(0)]],
                                 device const bfloat *block_keys [[buffer(1)]],
                                 device const uint *paths [[buffer(2)]],
                                 device const SplashLaneRows *lane_rows [[buffer(3)]],
                                 device const bfloat *pending_in0 [[buffer(4)]],
                                 device const bfloat *pending_in1 [[buffer(5)]],
                                 device const bfloat *pending_in2 [[buffer(6)]],
                                 device const bfloat *pending_in3 [[buffer(7)]], device const bfloat *pending_in4 [[buffer(8)]], device const bfloat *pending_in5 [[buffer(9)]], device const bfloat *pending_in6 [[buffer(10)]], device const bfloat *pending_in7 [[buffer(11)]],
                                 device bfloat *pending_out0 [[buffer(12)]],
                                 device bfloat *pending_out1 [[buffer(13)]],
                                 device bfloat *pending_out2 [[buffer(14)]],
                                 device bfloat *pending_out3 [[buffer(15)]], device bfloat *pending_out4 [[buffer(16)]], device bfloat *pending_out5 [[buffer(17)]], device bfloat *pending_out6 [[buffer(18)]], device bfloat *pending_out7 [[buffer(19)]],
                                 device const SplashKvPage *index_table0 [[buffer(20)]],
                                 device const SplashKvPage *index_table1 [[buffer(21)]],
                                 device const SplashKvPage *index_table2 [[buffer(22)]],
                                 device const SplashKvPage *index_table3 [[buffer(23)]], device const SplashKvPage *index_table4 [[buffer(24)]], device const SplashKvPage *index_table5 [[buffer(25)]], device const SplashKvPage *index_table6 [[buffer(26)]], device const SplashKvPage *index_table7 [[buffer(27)]],
                                 constant BlockIndexerCommitParams &p [[buffer(28)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint layer = group.x, batch = group.y;
  if (!indexer_lane(batch, p.lanes)) return;
  const uint path = paths[batch], anchor = p.first_position[batch], retained = popcount(path);
  const uint taken = p.fold_rows ? p.fold_rows : retained;
  if (taken > retained) return;
  const uint end = anchor + taken;
  const ulong first = ulong(layer) * p.layer_rows + lane_rows[batch].first;
  // The path's rows by depth, the anchor's first.
  if (!p.fold_rows) {
    device const SplashKvPage *index_table =
        SPLASH_LANE_BINDING(batch, index_table0, index_table1, index_table2, index_table3, index_table4, index_table5, index_table6, index_table7);
    uint depth = 0;
    for (uint rest = path; rest; rest &= rest - 1, ++depth)
      if ((anchor + depth) % kBlock == kBlock - 1)
        indexer_block_key(index_table, layer * p.index_layer_bytes, (anchor + depth) / kBlock)[tid] =
            block_keys[(first + ctz(rest)) * kDimension + tid];
  }
  // The rows of the path's tokens in the block it leaves open, by depth.
  const uint open = end / kBlock * kBlock;
  uint rows[kPending] = {};
  for (uint position = max(open, anchor); position < end; ++position)
    rows[position - open] = splash_path_row(path, position - anchor);
  const ulong pending = ulong(layer) * kPending * kDimension;
  indexer_store_pending(keys + first * kDimension, rows,
                        SPLASH_LANE_BINDING(batch, pending_in0, pending_in1, pending_in2, pending_in3, pending_in4, pending_in5, pending_in6, pending_in7) + pending,
                        SPLASH_LANE_BINDING(batch, pending_out0, pending_out1, pending_out2, pending_out3, pending_out4, pending_out5, pending_out6, pending_out7) + pending,
                        anchor, end, tid);
}

// The score kernels' tiles: kPrefillScoreRows (64) rows per prefill
// threadgroup (two 32-row matmuls sharing each staged 32-block key tile),
// kScoreRows (8) rows for non-64-multiple tails and 8-row verify lanes, and
// SPLASH_TARGET_VERIFY_ROWS (16) rows for 16-row verify lanes. Each
// threadgroup loops over a contiguous run of 32-block steps.
constant constexpr uint kScoreRows = BLOCK_INDEXER_SCORE_ROWS;
constant constexpr uint kPrefillHalfRows = BLOCK_INDEXER_PREFILL_ROWS / 2;
constant constexpr uint kPrefillScoreRows = BLOCK_INDEXER_PREFILL_ROWS;
constant constexpr uint kScoreBlocks = BLOCK_INDEXER_SCORE_BLOCKS;
constant constexpr uint kScoreThreads = BLOCK_INDEXER_SCORE_THREADS;
// 16-byte chunks of a head's (or a key's) row.
constant constexpr uint kScoreChunks = kDimension * sizeof(bfloat) / sizeof(uint4);
static_assert((kScoreBlocks * kScoreChunks) % kScoreThreads == 0, "whole 16-byte key chunks per thread");
static_assert(kScoreBlocks % kPageBlocks == 0, "a score step spans whole KV pages");
static_assert((kPageBlocks * kScoreChunks) % 32 == 0, "each simdgroup reads one KV page per key chunk pass");
static_assert(kPrefillHalfRows * 2 == kPrefillScoreRows, "prefill tile runs two 32-row halves");

// Prefill score scratch (24 KiB): 32 staged keys + 32x4x32 float products;
// queries are read directly from device memory across both 32-row halves.
struct IndexerPrefillScoreTile {
  alignas(16) bfloat k[kScoreBlocks * kDimension];
  alignas(16) float products[kPrefillHalfRows * kHeads * kScoreBlocks];
};

// Small/8-row (16 KiB) and 16-row verify (24 KiB) score scratch: `products`
// aliases `k` once the MPP dot product finishes reading `k`.
template <uint Rows> struct IndexerStagedScoreTile {
  alignas(16) bfloat q[Rows * kHeads * kDimension];
  union {
    alignas(16) bfloat k[kScoreBlocks * kDimension];
    alignas(16) float products[Rows * kHeads * kScoreBlocks];
  };
};

// Stages `rows` (<= Rows) query rows into `dst`, zero-padded past `rows`.
template <uint Rows>
inline void indexer_load_queries(threadgroup bfloat *dst, device const bfloat *queries, uint rows, uint tid) {
  device const uint4 *source = reinterpret_cast<device const uint4 *>(queries);
  for (uint chunk = tid; chunk < Rows * kHeads * kScoreChunks; chunk += kScoreThreads)
    reinterpret_cast<threadgroup uint4 *>(dst)[chunk] =
        chunk / (kHeads * kScoreChunks) < rows ? source[chunk] : uint4(0);
}

// Loads kScoreBlocks pooled keys from `block0` into `tile_k`. Because each
// 8-block page holds 128 uint4 chunks (four full simdgroups), every simdgroup
// resolves one uniform index_table entry with no extra threadgroup barrier.
inline void indexer_load_index(threadgroup bfloat *tile_k, device const SplashKvPage *index_table, uint offset,
                               uint block0, uint blocks, uint tid) {
#pragma unroll
  for (uint chunk = tid; chunk < kScoreBlocks * kScoreChunks; chunk += kScoreThreads) {
    const uint b_local = chunk / kScoreChunks;
    const uint page_block = block0 + (b_local / kPageBlocks) * kPageBlocks;
    uint4 data = uint4(0);
    if (page_block < blocks) {
      const SplashKvPage entry = index_table[page_block / kPageBlocks];
      if (block0 + b_local < blocks) {
        const uint index = splash_kv_page_index(entry);
        device const bfloat *key = reinterpret_cast<device const bfloat *>(splash_kv_extent(entry, index) + offset) +
                                   (ulong(index) * kPageBlocks + b_local % kPageBlocks) * kDimension;
        data = reinterpret_cast<device const uint4 *>(key)[chunk % kScoreChunks];
      }
    }
    reinterpret_cast<threadgroup uint4 *>(tile_k)[chunk] = data;
  }
}

// Every head's dot product of `Rows` query rows and kScoreBlocks staged keys:
// products[(row * kHeads + head) * kScoreBlocks + key]. When `Aliased`, a
// barrier separates reading `tile_k` from storing into the aliased `products`.
template <uint Rows, bool Aliased, typename QTensor>
inline void indexer_tile_products(QTensor qt, threadgroup bfloat *tile_k, threadgroup float *products) {
  constexpr ushort M = Rows * kHeads, N = kScoreBlocks, D = kDimension;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto kt = tensor(tile_k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto pt = tensor(products, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto k0 = kt.template slice<D, N>(0, 0);
  constexpr auto descriptor =
      matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroups<kScoreThreads / 32>> product;
  auto dots = product.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
  product.run(q0, k0, dots);
  if constexpr (Aliased) threadgroup_barrier(mem_flags::mem_threadgroup);
  dots.store(pt.template slice<N, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Reduces the 4 heads' relu(q_h . k_b) / sqrt(kDimension) in float4 chunks and
// stores `active_rows` rows of blocks [block0, min(limit, block0 + kScoreBlocks)).
template <uint Rows>
inline void indexer_store_scores(threadgroup const float *products, device float *scores, uint row_offset,
                                 uint active_rows, uint score_stride, uint block0, uint limit, uint tid) {
  constexpr uint GroupsPerRow = kScoreBlocks / 4;
  constexpr uint TotalGroups = Rows * GroupsPerRow;
  static_assert(TotalGroups <= kScoreThreads, "at most one float4 score group per thread");
  if (tid >= TotalGroups) return;
  const uint r = tid / GroupsPerRow, g = tid % GroupsPerRow, b = g * 4;
  if (r >= active_rows || block0 + b >= limit) return;
  threadgroup const float4 *p4 = reinterpret_cast<threadgroup const float4 *>(products);
  float4 acc = max(p4[(r * kHeads + 0) * GroupsPerRow + g], 0.0f) +
               max(p4[(r * kHeads + 1) * GroupsPerRow + g], 0.0f) +
               max(p4[(r * kHeads + 2) * GroupsPerRow + g], 0.0f) +
               max(p4[(r * kHeads + 3) * GroupsPerRow + g], 0.0f);
  acc /= sqrt(float(kDimension));
  device float *dst = scores + ulong(row_offset + r) * score_stride + block0 + b;
  if ((score_stride & 3u) == 0 && block0 + b + 4 <= limit) {
    *reinterpret_cast<device float4 *>(dst) = acc;
  } else {
    dst[0] = acc.x;
    if (block0 + b + 1 < limit) dst[1] = acc.y;
    if (block0 + b + 2 < limit) dst[2] = acc.z;
    if (block0 + b + 3 < limit) dst[3] = acc.w;
  }
}

// The tile's row `row`'s score of its key `key` (for a verify lane's own path blocks).
inline float indexer_tile_score(threadgroup const float *products, uint row, uint key) {
  float score = 0.0f;
  for (uint h = 0; h < kHeads; ++h) score += max(products[(row * kHeads + h) * kScoreBlocks + key], 0.0f);
  return score / sqrt(float(kDimension));
}

inline void indexer_emit_own_scores(device const SplashTreeRow *tree, device float *scores,
                                    threadgroup const float *products, uint lane_first, uint rows, uint anchor,
                                    uint score_stride, uint tid) {
  if (tid >= rows) return;
  uint depth = 0;
  for (uint rest = tree[lane_first + tid].ancestors; rest; rest &= rest - 1, ++depth)
    if ((anchor + depth) % kBlock == kBlock - 1)
      scores[ulong(lane_first + tid) * score_stride + (anchor + depth) / kBlock] =
          indexer_tile_score(products, tid, ctz(rest));
}

// Prefill score (64 rows per threadgroup, two 32-row halves sharing each
// staged 32-block key tile, dispatched when p.rows is a multiple of 64).
kernel void block_indexer_score(device bfloat *queries [[buffer(0)]],
                                device const SplashKvPage *index_table [[buffer(1)]],
                                device float *scores [[buffer(2)]],
                                constant BlockIndexerSequenceParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint2 groups [[threadgroups_per_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup IndexerPrefillScoreTile tile;
  const uint row0 = group.y * kPrefillScoreRows;
  if (row0 + kPrefillScoreRows > p.rows) return;
  const uint complete = (p.first_position + p.row_offset + row0 + kPrefillScoreRows) / kBlock;
  if (complete <= p.top_blocks) return;
  const uint block_tiles = (complete + kScoreBlocks - 1) / kScoreBlocks;
  const uint steps = (block_tiles + groups.x - 1) / groups.x;
  const uint step_begin = group.x * steps;
  if (step_begin >= block_tiles) return;
  const uint step_end = min(block_tiles, step_begin + steps);
  device bfloat *q0_ptr = queries + (ulong(p.row_offset) + row0) * kHeads * kDimension;
  device bfloat *q1_ptr = q0_ptr + ulong(kPrefillHalfRows) * kHeads * kDimension;
  auto qt0 = tensor(q0_ptr, dextents<int, 2>{kDimension, kPrefillHalfRows * kHeads}, array<int, 2>{1, kDimension});
  auto qt1 = tensor(q1_ptr, dextents<int, 2>{kDimension, kPrefillHalfRows * kHeads}, array<int, 2>{1, kDimension});
  for (uint s = step_begin; s < step_end; ++s) {
    const uint block0 = s * kScoreBlocks;
    indexer_load_index(tile.k, index_table, p.index_offset, block0, complete, tid);
    indexer_tile_products<kPrefillHalfRows, false>(qt0, tile.k, tile.products);
    indexer_store_scores<kPrefillHalfRows>(tile.products, scores, row0, kPrefillHalfRows, p.score_stride, block0,
                                           complete, tid);
    indexer_tile_products<kPrefillHalfRows, false>(qt1, tile.k, tile.products);
    indexer_store_scores<kPrefillHalfRows>(tile.products, scores, row0 + kPrefillHalfRows, kPrefillHalfRows,
                                           p.score_stride, block0, complete, tid);
    if (s + 1 < step_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Prefill score for batches whose row count is not a multiple of 64 (8-row tile, 16 KiB TGEM).
kernel void block_indexer_score_small(device bfloat *queries [[buffer(0)]],
                                      device const SplashKvPage *index_table [[buffer(1)]],
                                      device float *scores [[buffer(2)]],
                                      constant BlockIndexerSequenceParams &p [[buffer(3)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint2 groups [[threadgroups_per_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup IndexerStagedScoreTile<kScoreRows> tile;
  const uint row0 = group.y * kScoreRows;
  if (row0 >= p.rows) return;
  const uint last = min(p.rows, row0 + kScoreRows);
  const uint rows = last - row0;
  const uint complete = (p.first_position + p.row_offset + last) / kBlock;
  if (complete <= p.top_blocks) return;
  const uint block_tiles = (complete + kScoreBlocks - 1) / kScoreBlocks;
  const uint steps = (block_tiles + groups.x - 1) / groups.x;
  const uint step_begin = group.x * steps;
  if (step_begin >= block_tiles) return;
  const uint step_end = min(block_tiles, step_begin + steps);
  indexer_load_queries<kScoreRows>(tile.q, queries + (ulong(p.row_offset) + row0) * kHeads * kDimension, rows, tid);
  auto qt = tensor(tile.q, dextents<int, 2>{kDimension, kScoreRows * kHeads}, array<int, 2>{1, kDimension});
  for (uint s = step_begin; s < step_end; ++s) {
    const uint block0 = s * kScoreBlocks;
    indexer_load_index(tile.k, index_table, p.index_offset, block0, complete, tid);
    indexer_tile_products<kScoreRows, true>(qt, tile.k, tile.products);
    indexer_store_scores<kScoreRows>(tile.products, scores, row0, rows, p.score_stride, block0, complete, tid);
    if (s + 1 < step_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Verify tree score body templated on tile row capacity (8 or 16). Full lanes
// (rows == TileRows) read queries directly from device memory without staging
// them into threadgroup memory; partial ragged lanes stage into `tile.q`.
template <uint TileRows>
inline void indexer_score_tree_body(
    device bfloat *queries, device const bfloat *block_keys, device const SplashTreeRow *tree,
    device const SplashLaneRows *lane_rows, device const SplashKvPage *index_table0,
    device const SplashKvPage *index_table1, device const SplashKvPage *index_table2,
    device const SplashKvPage *index_table3, device const SplashKvPage *index_table4,
    device const SplashKvPage *index_table5, device const SplashKvPage *index_table6,
    device const SplashKvPage *index_table7, device float *scores, constant BlockIndexerTreeParams &p,
    uint3 group, uint3 groups, uint tid, threadgroup IndexerStagedScoreTile<TileRows> &tile) {
  const uint batch = group.z;
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows lane = lane_rows[batch];
  if (!lane.rows) return;
  const uint rows = min(TileRows, lane.rows), anchor = p.first_position[batch], history = anchor / kBlock;
  const bool own = group.x + 1 == groups.x;
  if ((anchor + rows) / kBlock <= p.top_blocks) return;
  device bfloat *q_base = queries + ulong(lane.first) * kHeads * kDimension;
  if (own) {
    for (uint chunk = tid; chunk < kScoreBlocks * kScoreChunks; chunk += kScoreThreads) {
      const uint row = chunk / kScoreChunks;
      uint4 data = 0;
      if (row < rows && (anchor + tree[lane.first + row].depth) % kBlock == kBlock - 1)
        data = reinterpret_cast<device const uint4 *>(block_keys +
                                                      (ulong(lane.first) + row) * kDimension)[chunk % kScoreChunks];
      reinterpret_cast<threadgroup uint4 *>(tile.k)[chunk] = data;
    }
    if (rows == TileRows) {
      auto qt = tensor(q_base, dextents<int, 2>{kDimension, TileRows * kHeads}, array<int, 2>{1, kDimension});
      indexer_tile_products<TileRows, true>(qt, tile.k, tile.products);
    } else {
      indexer_load_queries<TileRows>(tile.q, q_base, rows, tid);
      auto qt = tensor(tile.q, dextents<int, 2>{kDimension, TileRows * kHeads}, array<int, 2>{1, kDimension});
      indexer_tile_products<TileRows, true>(qt, tile.k, tile.products);
    }
    indexer_emit_own_scores(tree, scores, tile.products, lane.first, rows, anchor, p.score_stride, tid);
    return;
  }
  const uint history_groups = groups.x - 1;
  const uint history_tiles = (history + kScoreBlocks - 1) / kScoreBlocks;
  if (!history_groups || !history_tiles) return;
  const uint steps = (history_tiles + history_groups - 1) / history_groups;
  const uint step_begin = group.x * steps;
  if (step_begin >= history_tiles) return;
  const uint step_end = min(history_tiles, step_begin + steps);
  device const SplashKvPage *index_table =
      SPLASH_LANE_BINDING(batch, index_table0, index_table1, index_table2, index_table3, index_table4, index_table5,
                          index_table6, index_table7);
  if (rows == TileRows) {
    auto qt = tensor(q_base, dextents<int, 2>{kDimension, TileRows * kHeads}, array<int, 2>{1, kDimension});
    for (uint s = step_begin; s < step_end; ++s) {
      const uint block0 = s * kScoreBlocks;
      indexer_load_index(tile.k, index_table, p.index_offset, block0, history, tid);
      indexer_tile_products<TileRows, true>(qt, tile.k, tile.products);
      indexer_store_scores<TileRows>(tile.products, scores, lane.first, rows, p.score_stride, block0, history, tid);
      if (s + 1 < step_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }
  indexer_load_queries<TileRows>(tile.q, q_base, rows, tid);
  auto qt = tensor(tile.q, dextents<int, 2>{kDimension, TileRows * kHeads}, array<int, 2>{1, kDimension});
  for (uint s = step_begin; s < step_end; ++s) {
    const uint block0 = s * kScoreBlocks;
    indexer_load_index(tile.k, index_table, p.index_offset, block0, history, tid);
    indexer_tile_products<TileRows, true>(qt, tile.k, tile.products);
    indexer_store_scores<TileRows>(tile.products, scores, lane.first, rows, p.score_stride, block0, history, tid);
    if (s + 1 < step_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

static_assert(SPLASH_TARGET_VERIFY_ROWS <= kScoreBlocks, "the last tile holds a key for each of a lane's rows");
#define INDEXER_SCORE_TREE_KERNEL(Name, TileRows)                                                                \
  kernel void Name(device bfloat *queries [[buffer(0)]], device const bfloat *block_keys [[buffer(1)]],          \
                   device const SplashTreeRow *tree [[buffer(2)]],                                               \
                   device const SplashLaneRows *lane_rows [[buffer(3)]],                                         \
                   device const SplashKvPage *index_table0 [[buffer(4)]],                                        \
                   device const SplashKvPage *index_table1 [[buffer(5)]],                                        \
                   device const SplashKvPage *index_table2 [[buffer(6)]],                                        \
                   device const SplashKvPage *index_table3 [[buffer(7)]],                                        \
                   device const SplashKvPage *index_table4 [[buffer(8)]],                                        \
                   device const SplashKvPage *index_table5 [[buffer(9)]],                                        \
                   device const SplashKvPage *index_table6 [[buffer(10)]],                                       \
                   device const SplashKvPage *index_table7 [[buffer(11)]],                                       \
                   device float *scores [[buffer(12)]], constant BlockIndexerTreeParams &p [[buffer(13)]],       \
                   uint3 group [[threadgroup_position_in_grid]], uint3 groups [[threadgroups_per_grid]],         \
                   uint tid [[thread_index_in_threadgroup]]) {                                                   \
    threadgroup IndexerStagedScoreTile<TileRows> tile;                                                           \
    indexer_score_tree_body<TileRows>(queries, block_keys, tree, lane_rows, index_table0, index_table1,          \
                                      index_table2, index_table3, index_table4, index_table5, index_table6,      \
                                      index_table7, scores, p, group, groups, tid, tile);                        \
  }
INDEXER_SCORE_TREE_KERNEL(block_indexer_score_tree, kScoreRows)
INDEXER_SCORE_TREE_KERNEL(block_indexer_score_tree16, SPLASH_TARGET_VERIFY_ROWS)
#undef INDEXER_SCORE_TREE_KERNEL

// A row's bitmap of attended blocks, a threadgroup per row. A row with at
// most top_blocks complete blocks attends causally to all of them; past
// that, to the top_blocks highest-scoring complete blocks (ties broken
// towards the earlier block). In both cases it also attends to the block
// after its complete ones (the tail), which holds its tokens past them, if
// any. The top blocks come from a radix select of the top_blocks-th highest
// score over its bits below the sign (a score is never negative),
// kSelectBits a pass from the highest: every thread sums a run of the pass's
// histogram from its top, and the runs' prefix sums find the bin of the
// threshold. The first pass reads the row; its threshold bin's scores, a few
// hundred of a long row, then go to threadgroup memory, where the later
// passes run, unless more than kCandidates fall in it, when they read the
// row again. Once a pass's bin holds just the scores still wanted, all of
// them are taken and the select ends. Each simdgroup then writes a run of the
// bitmap's words from ballots of 32 consecutive scores: those above the
// threshold are taken, and of those equal to it the earliest still wanted. A row
// writes the words the tiles that hold it list from (attention_block_lists:
// up to their last row's tail, at most BLOCK_INDEXER_TILE_SLACK blocks past
// its own).
constant constexpr uint kSelectBits = 12;
constant constexpr uint kSelectThreads = BLOCK_INDEXER_SELECT_THREADS;
constant constexpr uint kCandidates = 1920;

// The scratch of a select (~31.1 KiB): 4096-bin histogram plus threshold-bin (score, block) pairs.
struct IndexerSelectScratch {
  atomic_uint histogram[1u << kSelectBits];
  uint candidates[kCandidates];
  uint candidate_blocks[kCandidates];
  atomic_uint candidate_count;
  uint simd_counts[kSelectThreads / 32];
  uint threshold[4];
};

// A pass's threshold over its histogram of `bins` bins: the bin of the
// `wanted`-th highest value and how many of it are wanted, in threshold[0]
// and [1], in threshold[2] whether that is all of it, and in threshold[3]
// the bin's total count (published before the barrier so callers never race
// against the next pass clearing `histogram`).
template <uint Threads>
inline void indexer_threshold(threadgroup IndexerSelectScratch &x, uint bins, uint wanted, uint tid, uint lane,
                              uint sg) {
  constexpr uint kRun = (1u << kSelectBits) / Threads;
  static_assert((1u << kSelectBits) % Threads == 0, "the threads share the bins out evenly");
  // Thread t sums the t-th run of bins below the top.
  uint run[kRun];
  uint local = 0;
  for (uint j = 0; j < kRun; ++j) {
    const uint below = tid * kRun + j;
    run[j] = below < bins ? atomic_load_explicit(&x.histogram[bins - 1 - below], memory_order_relaxed) : 0u;
    local += run[j];
  }
  const uint inclusive = simd_prefix_inclusive_sum(local);
  if (lane == 31) x.simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - local;
  for (uint g = 0; g < sg; ++g) above += x.simd_counts[g];
  if (above < wanted && above + local >= wanted)
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= wanted) {
        x.threshold[0] = bins - 1 - (tid * kRun + j);
        x.threshold[1] = wanted - above;
        x.threshold[2] = run[j] == wanted - above;
        x.threshold[3] = run[j];
        break;
      }
      above += run[j];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Fast threshold over <=Threads bins (1 bin per thread, zero loop).
inline void indexer_fast_threshold(threadgroup atomic_uint *hist, threadgroup uint *simd_counts,
                                   threadgroup uint *out, uint bins, uint wanted, uint tid, uint lane, uint sg) {
  const uint cnt = tid < bins ? atomic_load_explicit(&hist[bins - 1 - tid], memory_order_relaxed) : 0u;
  const uint inclusive = simd_prefix_inclusive_sum(cnt);
  if (lane == 31) simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - cnt;
  for (uint g = 0; g < sg; ++g) above += simd_counts[g];
  if (above < wanted && above + cnt >= wanted) {
    out[0] = bins - 1 - tid;
    out[1] = wanted - above;
    out[2] = cnt == wanted - above;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Words [0, words) of the bitmap of a row with `complete` complete blocks,
// whose scores `s` holds.
template <uint Threads>
inline void indexer_select_row(device const float *s, uint complete, uint words, device uint *bits, uint top_blocks,
                               threadgroup IndexerSelectScratch &x, uint tid, uint lane, uint sg) {
  constexpr uint kBins = 1u << kSelectBits;
  constexpr uint kSimdgroups = Threads / 32;
  if (complete <= top_blocks) {
    // Blocks 0..complete, the tail included; later bits stay clear.
    for (uint w = tid; w < words; w += Threads) {
      const uint first = w * 32;
      const uint end = complete + 1;
      bits[w] = first >= end ? 0u : (end - first >= 32 ? ~0u : (1u << (end - first)) - 1u);
    }
    return;
  }
  // Pass 1: top 12 bits histogram over `s`.
  for (uint i = tid; i < kBins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr uint kShift0 = 31 - kSelectBits;
  for (uint b = tid; b < complete; b += Threads)
    atomic_fetch_add_explicit(&x.histogram[as_type<uint>(s[b]) >> kShift0], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  indexer_threshold<Threads>(x, kBins, top_blocks, tid, lane, sg);
  const uint bin0 = x.threshold[0];
  uint prefix = bin0 << kShift0;
  uint prefix_mask = (kBins - 1) << kShift0;
  uint wanted = x.threshold[1];
  bool all = x.threshold[2] != 0;
  const uint bin0_count = x.threshold[3];
  // Fast 2-pass path: emit all strictly-above bits (and the tail bit) during
  // Pass 2 in contiguous simdgroup runs while gathering bin0's (score, block).
  // Remaining radix passes run in TGEM at 1 bin/thread (10-bit on 1024 threads,
  // 8-bit on 256 threads) with zero clear/threshold loops.
  if (all || bin0_count <= kCandidates) {
    if (!all && tid == 0) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint per = (words + kSimdgroups - 1) / kSimdgroups;
    const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      const uint v = b < complete ? as_type<uint>(s[b]) : 0u;
      const uint top = v >> kShift0;
      const bool take = b < complete && (all ? top >= bin0 : top > bin0);
      uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
      if (w == complete / 32) word |= 1u << (complete % 32);
      if (lane == 0) bits[w] = word;
      if (!all && b < complete && top == bin0) {
        const uint idx = atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed);
        x.candidates[idx] = v;
        x.candidate_blocks[idx] = b;
      }
    }
    if (all) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);
    constexpr uint kSubBits = Threads >= 1024u ? 10u : 8u;
    for (int high = 30 - int(kSelectBits); high >= 0 && !all; high -= int(kSubBits)) {
      const uint width = min(kSubBits, uint(high) + 1), shift = uint(high) + 1 - width;
      const uint bins = 1u << width;
      if (tid < bins) atomic_store_explicit(&x.histogram[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < count; i += Threads) {
        const uint v = x.candidates[i];
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      indexer_fast_threshold(x.histogram, x.simd_counts, x.threshold, bins, wanted, tid, lane, sg);
      prefix |= x.threshold[0] << shift;
      prefix_mask |= (bins - 1) << shift;
      wanted = x.threshold[1];
      all = x.threshold[2] != 0;
    }
    if (all) {
      threadgroup_barrier(mem_flags::mem_device);
      device atomic_uint *atomic_bits = reinterpret_cast<device atomic_uint *>(bits);
      for (uint i = tid; i < count; i += Threads) {
        if ((x.candidates[i] & prefix_mask) >= prefix) {
          const uint b = x.candidate_blocks[i];
          atomic_fetch_or_explicit(&atomic_bits[b / 32], 1u << (b % 32), memory_order_relaxed);
        }
      }
      return;
    }
  } else {
    for (int high = 30 - int(kSelectBits); high >= 0 && !all; high -= int(kSelectBits)) {
      const uint width = min(kSelectBits, uint(high) + 1), shift = uint(high) + 1 - width;
      const uint bins = 1u << width;
      for (uint i = tid; i < bins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = tid; b < complete; b += Threads) {
        const uint v = as_type<uint>(s[b]);
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      indexer_threshold<Threads>(x, bins, wanted, tid, lane, sg);
      prefix |= x.threshold[0] << shift;
      prefix_mask |= (bins - 1) << shift;
      wanted = x.threshold[1];
      all = x.threshold[2] != 0;
    }
  }
  // Exact fallback bitmap pass (only when bin0 > kCandidates or exact tie at rank top_blocks).
  const uint per = (words + kSimdgroups - 1) / kSimdgroups;
  const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
  uint before = 0;
  if (!all) {
    uint equal = 0;
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      equal += b < complete && (as_type<uint>(s[b]) & prefix_mask) == prefix ? 1u : 0u;
    }
    equal = simd_sum(equal);
    if (lane == 0) x.simd_counts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sg; ++g) before += x.simd_counts[g];
  }
  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32 + lane;
    const uint v = b < complete ? as_type<uint>(s[b]) & prefix_mask : 0u;
    const bool equal = b < complete && v == prefix;
    const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(equal)));
    const bool take =
        (b < complete && v > prefix) || (equal && (all || before + popcount(equals & ((1u << lane) - 1u)) < wanted));
    uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (w == complete / 32) word |= 1u << (complete % 32);
    if (lane == 0) bits[w] = word;
    before += popcount(equals);
  }
}

// A threadgroup per row of a prompt sequence's batch.
kernel void block_indexer_select(device const float *scores [[buffer(0)]],
                                 device uint *mask [[buffer(1)]],
                                 constant BlockIndexerSequenceParams &p [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerSelectScratch scratch;
  if (row >= p.rows) return;
  const uint complete = (p.first_position + p.row_offset + row + 1) / kBlock;
  indexer_select_row<kSelectThreads>(scores + ulong(row) * p.score_stride, complete,
                                     min(p.mask_words, (complete + BLOCK_INDEXER_TILE_SLACK) / 32 + 1),
                                     mask + (ulong(p.row_offset) + row) * p.mask_words, p.top_blocks, scratch, tid,
                                     lane, sg);
}

constant constexpr uint kShardThreads = BLOCK_INDEXER_SELECT_SHARD_THREADS;
constant constexpr uint kShardBins = BLOCK_INDEXER_SELECT_HIST_BINS;
constant constexpr uint kShardMaxCands = BLOCK_INDEXER_SELECT_MAX_CANDIDATES;
static_assert(kShardBins == 2048u, "sharded pass-1 histogram uses 11-bit bins");

inline device uchar *indexer_select_row_scratch(device uchar *scratch, uint row) {
  return scratch + ulong(row) * BLOCK_INDEXER_SELECT_SCRATCH_ROW_BYTES;
}

// Pass 1 of sharded long-context tree selection: each shard (group.x) scans a
// word-aligned slice of row group.y's scores with coalesced uint4 loads and a
// 4-way replicated threadgroup histogram, writing its per-shard 2048-bin
// histogram into scratch without needing a separate zeroing dispatch.
kernel void block_indexer_select_hist_tree(device const float *scores [[buffer(0)]],
                                           device const SplashTreeRow *tree [[buffer(1)]],
                                           device const SplashLaneRows *lane_rows [[buffer(2)]],
                                           device uchar *scratch [[buffer(3)]],
                                           constant BlockIndexerTreeParams &p [[buffer(4)]],
                                           uint3 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[4][kShardBins];
  const uint shard = group.x, batch = group.z;
  if (!indexer_lane(batch, p.lanes) || shard >= p.select_shards) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.y >= rows.rows) return;
  const uint row = rows.first + group.y, anchor = p.first_position[batch], slot = anchor + group.y;
  const SplashTreeRow place = tree[row];
  const uint complete = (anchor + place.depth + 1) / kBlock;
  if (complete <= p.top_blocks) return;
  const uint words = min(p.mask_words, ((slot + 1) / kBlock + BLOCK_INDEXER_TILE_SLACK) / 32 + 1);
  const uint w_per = (words + p.select_shards - 1) / p.select_shards;
  const uint w0 = min(shard * w_per, words), w1 = min(w0 + w_per, words);
  const uint b0 = min(w0 * 32, complete), b1 = min(w1 * 32, complete);
  for (uint i = tid; i < 4 * kShardBins; i += kShardThreads)
    atomic_store_explicit(&hist[i / kShardBins][i % kShardBins], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float *s = scores + ulong(row) * p.score_stride;
  const uint replica = tid & 3u;
  uint zeros = 0;
  if (b0 < b1) {
    const bool aligned = (reinterpret_cast<ulong>(s + b0) & 15u) == 0;
    const uint count = b1 - b0;
    if (aligned) {
      const uint quads = count / 4;
      device const uint4 *s4 = reinterpret_cast<device const uint4 *>(s + b0);
      for (uint q = tid; q < quads; q += kShardThreads) {
        const uint4 vals = s4[q];
#pragma unroll
        for (uint c = 0; c < 4; ++c) {
          const uint v = vals[c];
          if (v == 0u) ++zeros;
          else atomic_fetch_add_explicit(&hist[replica][(v >> 20) & (kShardBins - 1)], 1u, memory_order_relaxed);
        }
      }
      const uint tail = b0 + quads * 4 + tid;
      if (tail < b1) {
        const uint v = as_type<uint>(s[tail]);
        if (v == 0u) ++zeros;
        else atomic_fetch_add_explicit(&hist[replica][(v >> 20) & (kShardBins - 1)], 1u, memory_order_relaxed);
      }
    } else {
      for (uint b = b0 + tid; b < b1; b += kShardThreads) {
        const uint v = as_type<uint>(s[b]);
        if (v == 0u) ++zeros;
        else atomic_fetch_add_explicit(&hist[replica][(v >> 20) & (kShardBins - 1)], 1u, memory_order_relaxed);
      }
    }
  }
  zeros = simd_sum(zeros);
  if (lane == 0 && zeros)
    atomic_fetch_add_explicit(&hist[replica][0], zeros, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device uchar *row_scratch = indexer_select_row_scratch(scratch, row);
  device uint *out_hist = reinterpret_cast<device uint *>(row_scratch) + ulong(shard) * kShardBins;
  for (uint bin = tid; bin < kShardBins; bin += kShardThreads) {
    out_hist[bin] = atomic_load_explicit(&hist[0][bin], memory_order_relaxed) +
                    atomic_load_explicit(&hist[1][bin], memory_order_relaxed) +
                    atomic_load_explicit(&hist[2][bin], memory_order_relaxed) +
                    atomic_load_explicit(&hist[3][bin], memory_order_relaxed);
  }
  if (shard == 0 && tid == 0) {
    device atomic_uint *cand_count =
        reinterpret_cast<device atomic_uint *>(row_scratch + BLOCK_INDEXER_SELECT_COUNT_OFFSET);
    atomic_store_explicit(cand_count, 0u, memory_order_relaxed);
  }
}

// Reduces a row's per-shard histograms once into uint4(tbin, wanted, all,
// bin_count) and resets cand_count so every gather shard reads 16 bytes instead
// of re-summing the shard histograms.
kernel void block_indexer_select_thresh_tree(device const SplashTreeRow *tree [[buffer(0)]],
                                             device const SplashLaneRows *lane_rows [[buffer(1)]],
                                             device uchar *scratch [[buffer(2)]],
                                             constant BlockIndexerTreeParams &p [[buffer(3)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kSimdgroups = kShardThreads / 32;
  constexpr uint kRun = kShardBins / kShardThreads;
  threadgroup uint simd_counts[kSimdgroups];
  const uint batch = group.y;
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.x >= rows.rows) return;
  const uint row = rows.first + group.x, anchor = p.first_position[batch];
  const uint complete = (anchor + tree[row].depth + 1) / kBlock;
  if (complete <= p.top_blocks) return;
  device uchar *row_scratch = indexer_select_row_scratch(scratch, row);
  device const uint *shard_hists = reinterpret_cast<device const uint *>(row_scratch);
  uint run[kRun];
  uint local = 0;
  for (uint j = 0; j < kRun; ++j) {
    const uint bin = kShardBins - 1 - (tid * kRun + j);
    uint sum = 0;
    for (uint s_idx = 0; s_idx < p.select_shards; ++s_idx)
      sum += shard_hists[ulong(s_idx) * kShardBins + bin];
    run[j] = sum;
    local += sum;
  }
  const uint inclusive = simd_prefix_inclusive_sum(local);
  if (lane == 31) simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - local;
  for (uint g = 0; g < sg; ++g) above += simd_counts[g];
  if (above < p.top_blocks && above + local >= p.top_blocks) {
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= p.top_blocks) {
        const uint tbin = kShardBins - 1 - (tid * kRun + j);
        const uint wanted = p.top_blocks - above;
        *reinterpret_cast<device uint4 *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET) =
            uint4(tbin, wanted, run[j] == wanted ? 1u : 0u, run[j]);
        break;
      }
      above += run[j];
    }
  }
  if (tid == 0) {
    device atomic_uint *cand_count =
        reinterpret_cast<device atomic_uint *>(row_scratch + BLOCK_INDEXER_SELECT_COUNT_OFFSET);
    atomic_store_explicit(cand_count, 0u, memory_order_relaxed);
  }
}

// Pass 2 of sharded long-context tree selection: each shard reads the 16-byte
// threshold metadata, emits its slice of bitmap words for all scores strictly
// above or below the pass-1 threshold bin, and gathers (score_bits, block_idx)
// candidates inside the threshold bin for finalize.
kernel void block_indexer_select_gather_tree(device const float *scores [[buffer(0)]],
                                             device const SplashTreeRow *tree [[buffer(1)]],
                                             device const SplashLaneRows *lane_rows [[buffer(2)]],
                                             device uint *mask [[buffer(3)]],
                                             device uchar *scratch [[buffer(4)]],
                                             constant BlockIndexerTreeParams &p [[buffer(5)]],
                                             uint3 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kSimdgroups = kShardThreads / 32;
  const uint shard = group.x, batch = group.z;
  if (!indexer_lane(batch, p.lanes) || shard >= p.select_shards) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.y >= rows.rows) return;
  const uint row = rows.first + group.y, anchor = p.first_position[batch], slot = anchor + group.y;
  const SplashTreeRow place = tree[row];
  const uint complete = (anchor + place.depth + 1) / kBlock;
  const uint words = min(p.mask_words, ((slot + 1) / kBlock + BLOCK_INDEXER_TILE_SLACK) / 32 + 1);
  const uint w_per = (words + p.select_shards - 1) / p.select_shards;
  const uint w0 = min(shard * w_per, words), w1 = min(w0 + w_per, words);
  device uint *bits = mask + ulong(row) * p.mask_words;
  if (complete <= p.top_blocks) {
    const uint end = complete + 1;
    for (uint w = w0 + tid; w < w1; w += kShardThreads) {
      const uint first = w * 32;
      bits[w] = first >= end ? 0u : (end - first >= 32 ? ~0u : (1u << (end - first)) - 1u);
    }
    return;
  }
  device uchar *row_scratch = indexer_select_row_scratch(scratch, row);
  const uint4 meta = *reinterpret_cast<device const uint4 *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET);
  const uint tbin = meta.x;
  const bool all = meta.z != 0;
  const uint bin_count = meta.w;
  if (!all && bin_count > kShardMaxCands) return;
  device const float *s = scores + ulong(row) * p.score_stride;
  device atomic_uint *cand_count =
      reinterpret_cast<device atomic_uint *>(row_scratch + BLOCK_INDEXER_SELECT_COUNT_OFFSET);
  device uint2 *cands = reinterpret_cast<device uint2 *>(row_scratch + BLOCK_INDEXER_SELECT_CANDS_OFFSET);
  for (uint w = w0 + sg; w < w1; w += kSimdgroups) {
    const uint b = w * 32 + lane;
    const uint v = b < complete ? as_type<uint>(s[b]) : 0u;
    const uint bin = (v >> 20) & (kShardBins - 1);
    const bool gt = b < complete && bin > tbin;
    const bool eq = b < complete && bin == tbin;
    uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(gt || (all && eq))));
    if (w == complete / 32) word |= 1u << (complete % 32);
    if (lane == 0) bits[w] = word;
    if (!all) {
      const uint eq_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(eq)));
      if (eq_mask) {
        uint base = 0;
        if (lane == 0) base = atomic_fetch_add_explicit(cand_count, popcount(eq_mask), memory_order_relaxed);
        base = simd_broadcast_first(base);
        if (eq) {
          const uint pos = base + popcount(eq_mask & ((1u << lane) - 1u));
          if (pos < kShardMaxCands) cands[pos] = uint2(v, b);
        }
      }
    }
  }
}

// The same for a verify lane's rows on the device, a row at its anchor's
// position plus its depth. Its K/V sit at the slots of the lane's rows from
// the anchor's (metal/abi/VerifyTree.h), so its bitmap names the blocks of
// slots it reads: below the anchor's block the blocks it attends, and from
// that block on the blocks of the slots of its path's rows in blocks it
// attends, which it writes as its row mask (a bit per row of its lane), and,
// as a chain's do, the words the tiles that hold it list from, by its slot.
// The anchor's block holds the slots of the lane's first rows, at positions
// in it whatever their depths, so its bit is the block's, as below it.
kernel void block_indexer_select_tree(device const float *scores [[buffer(0)]],
                                      device const SplashTreeRow *tree [[buffer(1)]],
                                      device const SplashLaneRows *lane_rows [[buffer(2)]],
                                      device uint *mask [[buffer(3)]],
                                      device uint *row_masks [[buffer(4)]],
                                      device uchar *select_scratch [[buffer(5)]],
                                      constant BlockIndexerTreeParams &p [[buffer(6)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerSelectScratch scratch;
  const uint batch = group.y;
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.x >= rows.rows) return;
  const uint row = rows.first + group.x, anchor = p.first_position[batch], slot = anchor + group.x;
  const SplashTreeRow place = tree[row];
  const uint complete = (anchor + place.depth + 1) / kBlock;
  const uint words = min(p.mask_words, ((slot + 1) / kBlock + BLOCK_INDEXER_TILE_SLACK) / 32 + 1);
  device uint *bits = mask + ulong(row) * p.mask_words;
  if (p.select_shards > 1) {
    // Launched with kShardThreads (256): resolve the gathered threshold-bin
    // candidates using fast 256-bin (1 bin/thread) radix passes.
    bool done = complete <= p.top_blocks;
    if (!done) {
      device uchar *row_scratch = indexer_select_row_scratch(select_scratch, row);
      const uint4 meta = *reinterpret_cast<device const uint4 *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET);
      const uint tbin = meta.x;
      uint wanted = meta.y;
      bool all = meta.z != 0;
      const uint bin_count = meta.w;
      if (all) {
        done = true;
      } else if (bin_count <= kShardMaxCands) {
        uint prefix = tbin << 20;
        uint prefix_mask = (kShardBins - 1) << 20;
        device atomic_uint *cand_count_ptr =
            reinterpret_cast<device atomic_uint *>(row_scratch + BLOCK_INDEXER_SELECT_COUNT_OFFSET);
        device const uint2 *cands =
            reinterpret_cast<device const uint2 *>(row_scratch + BLOCK_INDEXER_SELECT_CANDS_OFFSET);
        const uint count = atomic_load_explicit(cand_count_ptr, memory_order_relaxed);
        constexpr uint kFastBits = 8;
        for (int high = 19; high >= 0 && !all; high -= int(kFastBits)) {
          const uint width = min(kFastBits, uint(high) + 1), shift = uint(high) + 1 - width;
          const uint bins = 1u << width;
          atomic_store_explicit(&scratch.histogram[tid], 0u, memory_order_relaxed);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint i = tid; i < count; i += kShardThreads) {
            const uint v = cands[i].x;
            if ((v & prefix_mask) == prefix)
              atomic_fetch_add_explicit(&scratch.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          indexer_fast_threshold(scratch.histogram, scratch.simd_counts, scratch.threshold, bins, wanted, tid, lane,
                                 sg);
          prefix |= scratch.threshold[0] << shift;
          prefix_mask |= (bins - 1) << shift;
          wanted = scratch.threshold[1];
          all = scratch.threshold[2] != 0;
        }
        device atomic_uint *bits_atomic = reinterpret_cast<device atomic_uint *>(bits);
        for (uint i = tid; i < count; i += kShardThreads) {
          const uint2 entry = cands[i];
          const uint v = entry.x & prefix_mask;
          if (v > prefix || (all && v == prefix))
            atomic_fetch_or_explicit(&bits_atomic[entry.y / 32], 1u << (entry.y % 32), memory_order_relaxed);
        }
        if (!all) {
          uint tie_prefix = 0, tie_mask = 0, tie_wanted = wanted;
          bool tie_all = false;
          for (int high = 30; high >= 0 && !tie_all; high -= int(kFastBits)) {
            const uint width = min(kFastBits, uint(high) + 1), shift = uint(high) + 1 - width;
            const uint bins = 1u << width;
            atomic_store_explicit(&scratch.histogram[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < count; i += kShardThreads) {
              const uint2 entry = cands[i];
              if ((entry.x & prefix_mask) == prefix) {
                const uint inv_b = 0x7fffffffu - entry.y;
                if ((inv_b & tie_mask) == tie_prefix)
                  atomic_fetch_add_explicit(&scratch.histogram[(inv_b >> shift) & (bins - 1)], 1u,
                                            memory_order_relaxed);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            indexer_fast_threshold(scratch.histogram, scratch.simd_counts, scratch.threshold, bins, tie_wanted, tid,
                                   lane, sg);
            tie_prefix |= scratch.threshold[0] << shift;
            tie_mask |= (bins - 1) << shift;
            tie_wanted = scratch.threshold[1];
            tie_all = scratch.threshold[2] != 0;
          }
          for (uint i = tid; i < count; i += kShardThreads) {
            const uint2 entry = cands[i];
            if ((entry.x & prefix_mask) == prefix && ((0x7fffffffu - entry.y) & tie_mask) >= tie_prefix)
              atomic_fetch_or_explicit(&bits_atomic[entry.y / 32], 1u << (entry.y % 32), memory_order_relaxed);
          }
        }
        done = true;
      }
    }
    if (!done)
      indexer_select_row<kShardThreads>(scores + ulong(row) * p.score_stride, complete, words, bits, p.top_blocks,
                                        scratch, tid, lane, sg);
  } else {
    indexer_select_row<kSelectThreads>(scores + ulong(row) * p.score_stride, complete, words, bits, p.top_blocks,
                                       scratch, tid, lane, sg);
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (tid) return;
  uint attended = 0, depth = 0;
  for (uint rest = place.ancestors; rest; rest &= rest - 1, ++depth) {
    const uint block = (anchor + depth) / kBlock;
    if ((bits[block / 32] >> (block % 32)) & 1u) attended |= 1u << ctz(rest);
  }
  row_masks[row] = attended;
  const uint first = anchor / kBlock;
  for (uint w = first / 32; w < min(words, (slot + 1) / kBlock / 32 + 1); ++w)
    bits[w] &= w == first / 32 ? (1u << (first % 32)) - 1u : 0u;
  for (uint rest = attended; rest; rest &= rest - 1) {
    const uint block = (anchor + ctz(rest)) / kBlock;
    bits[block / 32] |= 1u << (block % 32);
  }
}
