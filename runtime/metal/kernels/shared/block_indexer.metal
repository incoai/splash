#include "metal/abi/BlockIndexer.h"
#include "metal/abi/Hy4Indexer.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_table.h"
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
  return lane < lanes;
}

// Lane `lane`'s pending keys of a layer, `offset` bytes into its state, its
// buffer of set `set` of the dispatch's lane table of `sets` sets.
inline device bfloat *indexer_pending(constant ulong *lanes, uint lane, uint sets, uint set, uint offset) {
  return reinterpret_cast<device bfloat *>(splash_lane_buffer<uchar>(lanes, lane, sets, set) + offset);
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
// `lanes` holds each lane's state, its pending keys of the layer
// p.pending_offset bytes in.
template <typename Key>
inline void indexer_pool_tree_row(device const BlockIndexerBlock *blocks, device const Key *keys,
                                  device const SplashTreeRow *tree, device const SplashLaneRows *lane_rows,
                                  constant ulong *lanes, device const float *key_norm,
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
  device const bfloat *pending = indexer_pending(lanes, batch, 1, 0, p.pending_offset);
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
                                    device const float *key_norm [[buffer(4)]],
                                    device const float *inverse_frequencies [[buffer(5)]],
                                    device bfloat *block_keys [[buffer(6)]],
                                    constant BlockIndexerTreeParams &p [[buffer(7)]],
                                    constant ulong *lanes [[buffer(8)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  threadgroup float cosine[kPairs], sine[kPairs];
  indexer_pool_tree_row(blocks, keys, tree, lane_rows, lanes, key_norm, inverse_frequencies, block_keys, p, group.x,
                        group.y, scratch, rotated, cosine, sine, tid, lane, sg);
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
                                            device const float *key_norm [[buffer(10)]],
                                            device const float *inverse_frequencies [[buffer(11)]],
                                            device bfloat *block_keys [[buffer(12)]],
                                            constant BlockIndexerTreeProjectParams &p [[buffer(13)]],
                                            constant ulong *lanes [[buffer(14)]],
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
  indexer_pool_tree_row(blocks, key, tree, lane_rows, lanes, key_norm, inverse_frequencies, block_keys, p.tree,
                        group.x, group.z, scratch, rotated, cosine, sine, tid, lane, sg);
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
// lane's commit's. A path of fewer leaves its pending_out as it was. `lanes`
// holds each lane's state before the step, then its state after it, its
// pending keys of the layers p.pending_offset bytes into each, then, but in a
// fold, its index table.
kernel void block_indexer_commit(device const bfloat *keys [[buffer(0)]],
                                 device const bfloat *block_keys [[buffer(1)]],
                                 device const uint *paths [[buffer(2)]],
                                 device const SplashLaneRows *lane_rows [[buffer(3)]],
                                 constant BlockIndexerCommitParams &p [[buffer(4)]],
                                 constant ulong *lanes [[buffer(5)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint layer = group.x, batch = group.y;
  if (!indexer_lane(batch, p.lanes)) return;
  const uint path = paths[batch], anchor = p.first_position[batch], retained = popcount(path);
  const uint taken = p.fold_rows ? p.fold_rows : retained;
  if (taken > retained) return;
  const uint end = anchor + taken;
  const ulong first = ulong(layer) * p.layer_rows + lane_rows[batch].first;
  const uint sets = p.fold_rows ? 2 : 3;
  // The path's rows by depth, the anchor's first.
  if (!p.fold_rows) {
    device const SplashKvPage *index_table = splash_lane_buffer<const SplashKvPage>(lanes, batch, sets, 2);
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
  const uint pending = p.pending_offset + layer * uint(kPending * kDimension * sizeof(bfloat));
  indexer_store_pending(keys + first * kDimension, rows, indexer_pending(lanes, batch, sets, 0, pending),
                        indexer_pending(lanes, batch, sets, 1, pending), anchor, end, tid);
}

// The score kernels' tiles (metal/abi/BlockIndexer.h): a prompt batch's rows
// in tiles of kPrefillScoreRows, two products of kPrefillHalfRows rows each,
// and the rows past its whole ones in tiles of kScoreRows; a verify lane's in
// one tile of its lane cap's rows. A tile's threadgroup loops over a run of
// steps of kScoreBlocks blocks: it gathers a step's pooled keys into
// threadgroup memory, every head's dot product of the tile's rows and the
// step's keys is one MPP product, and a row's score of a block sums its
// heads' relu over sqrt(dimension).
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

// The scratch of a prompt tile (24 KiB): a step's keys and a half's products.
// Its queries stay in device memory.
struct IndexerPrefillScoreTile {
  alignas(16) bfloat k[kScoreBlocks * kDimension];
  alignas(16) float products[kPrefillHalfRows * kHeads * kScoreBlocks];
};

// The scratch of a tile of Rows rows that stages its queries, 8 rows' (16
// KiB) or 16's (24 KiB): `products` aliases `k` once the MPP product finishes
// reading `k`.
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

// Every head's dot product of `Rows` rows' query heads from `queries`, in
// device or threadgroup memory, and kScoreBlocks staged keys:
// products[(row * kHeads + head) * kScoreBlocks + key]. When `Aliased`, a
// barrier separates reading `tile_k` from storing into the aliased `products`.
template <uint Rows, bool Aliased, typename Queries>
inline void indexer_tile_products(Queries queries, threadgroup bfloat *tile_k, threadgroup float *products) {
  constexpr ushort M = Rows * kHeads, N = kScoreBlocks, D = kDimension;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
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

// The tile's row `row`'s score of its key `key`.
inline float indexer_tile_score(threadgroup const float *products, uint row, uint key) {
  float score = 0.0f;
  for (uint h = 0; h < kHeads; ++h) score += max(products[(row * kHeads + h) * kScoreBlocks + key], 0.0f);
  return score / sqrt(float(kDimension));
}

// Each of a verify lane's `rows` rows' scores of the blocks its path
// completes, its rows by depth from the anchor's, from the products of the
// tile whose keys are the lane's rows' block keys.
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

// The run of steps of threadgroup `group` of `groups` that share out `steps`
// steps, [x, y): empty past them.
inline uint2 indexer_step_run(uint steps, uint group, uint groups) {
  const uint per = (steps + groups - 1) / groups;
  return uint2(min(steps, group * per), min(steps, group * per + per));
}

// The scores of `rows` rows of a tile, from row `row0` of the score scratch,
// of the index's blocks below `blocks` in the steps of `run`: a step's keys,
// staged once, for each of Parts products of Rows rows from `queries` (a
// tile of more than one part is whole). Unless `Aliased`, the next step's
// keys go to memory no row's scores read. An aliased tile has one part: a
// part's products overwrite the keys the next part's product would read.
template <uint Rows, uint Parts, bool Aliased, typename Queries>
inline void indexer_score_steps(Queries queries, threadgroup bfloat *tile_k, threadgroup float *products,
                                device const SplashKvPage *index_table, uint index_offset, device float *scores,
                                uint row0, uint rows, uint score_stride, uint2 run, uint blocks, uint tid) {
  static_assert(!Aliased || Parts == 1, "a part's products overwrite the keys the next part reads");
  for (uint s = run.x; s < run.y; ++s) {
    const uint block0 = s * kScoreBlocks;
    indexer_load_index(tile_k, index_table, index_offset, block0, blocks, tid);
    for (uint part = 0; part < Parts; ++part) {
      indexer_tile_products<Rows, Aliased>(queries + part * Rows * kHeads * kDimension, tile_k, products);
      indexer_store_scores<Rows>(products, scores, row0 + part * Rows, rows - part * Rows, score_stride, block0,
                                 blocks, tid);
    }
    if (Aliased && s + 1 < run.y) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Threadgroup per whole tile of kPrefillScoreRows rows of a prompt
// sequence's batch, over a run of the steps of the blocks its last row
// completes: each row's scores of them, in the score scratch's rows from the
// batch's first. A tile none of whose rows attends sparsely scores nothing.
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
  // Rows attend sparsely past top_blocks complete blocks; complete blocks
  // grow with the row.
  const uint complete = (p.first_position + p.row_offset + row0 + kPrefillScoreRows) / kBlock;
  const uint2 run = indexer_step_run((complete + kScoreBlocks - 1) / kScoreBlocks, group.x, groups.x);
  if (complete <= p.top_blocks || run.x == run.y) return;
  indexer_score_steps<kPrefillHalfRows, kPrefillScoreRows / kPrefillHalfRows, false>(
      queries + (ulong(p.row_offset) + row0) * kHeads * kDimension, tile.k, tile.products, index_table,
      p.index_offset, scores, row0, kPrefillScoreRows, p.score_stride, run, complete, tid);
}

// The same over the batch's rows past its whole tiles of kPrefillScoreRows,
// in tiles of kScoreRows rows, which stage their queries; a tile past the
// batch's rows has none.
kernel void block_indexer_score_small(device bfloat *queries [[buffer(0)]],
                                      device const SplashKvPage *index_table [[buffer(1)]],
                                      device float *scores [[buffer(2)]],
                                      constant BlockIndexerSequenceParams &p [[buffer(3)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint2 groups [[threadgroups_per_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup IndexerStagedScoreTile<kScoreRows> tile;
  const uint row0 = p.rows / kPrefillScoreRows * kPrefillScoreRows + group.y * kScoreRows;
  if (row0 >= p.rows) return;
  const uint rows = min(kScoreRows, p.rows - row0);
  const uint complete = (p.first_position + p.row_offset + row0 + rows) / kBlock;
  const uint2 run = indexer_step_run((complete + kScoreBlocks - 1) / kScoreBlocks, group.x, groups.x);
  if (complete <= p.top_blocks || run.x == run.y) return;
  indexer_load_queries<kScoreRows>(tile.q, queries + (ulong(p.row_offset) + row0) * kHeads * kDimension, rows, tid);
  indexer_score_steps<kScoreRows, 1, true>(tile.q, tile.k, tile.products, index_table, p.index_offset, scores, row0,
                                           rows, p.score_stride, run, complete, tid);
}

// Threadgroups of a verify lane's rows on the device, in one tile of TileRows
// rows; a row's scores sit at its row of the step. The grid's last
// threadgroup takes the lane's rows' block keys as its keys (zero for a row
// that completes no block) and scores, for each of its rows, every block the
// row's path completes from the key of the path's row at the block's last
// token; the ones before it score runs of the steps of the blocks complete
// before the lane's anchor from the index. A lane none of whose rows can
// attend sparsely (its last row's position bounds theirs) scores nothing. A
// lane of TileRows rows reads its queries in device memory; a shorter one
// stages them, zero past its rows. `lanes` holds each lane's index table.
template <uint TileRows>
inline void indexer_score_tree_body(
    device bfloat *queries, device const bfloat *block_keys, device const SplashTreeRow *tree,
    device const SplashLaneRows *lane_rows, device float *scores, constant BlockIndexerTreeParams &p,
    constant ulong *lanes, uint3 group, uint3 groups, uint tid, threadgroup IndexerStagedScoreTile<TileRows> &tile) {
  const uint batch = group.z;
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows lane = lane_rows[batch];
  if (!lane.rows) return;
  const uint rows = min(TileRows, lane.rows), anchor = p.first_position[batch], history = anchor / kBlock;
  if ((anchor + rows) / kBlock <= p.top_blocks) return;
  const bool own = group.x + 1 == groups.x;
  const uint2 run =
      own ? uint2(0) : indexer_step_run((history + kScoreBlocks - 1) / kScoreBlocks, group.x, groups.x - 1);
  if (!own && run.x == run.y) return;
  if (own)
    for (uint chunk = tid; chunk < kScoreBlocks * kScoreChunks; chunk += kScoreThreads) {
      const uint row = chunk / kScoreChunks;
      uint4 data = 0;
      if (row < rows && (anchor + tree[lane.first + row].depth) % kBlock == kBlock - 1)
        data = reinterpret_cast<device const uint4 *>(block_keys +
                                                      (ulong(lane.first) + row) * kDimension)[chunk % kScoreChunks];
      reinterpret_cast<threadgroup uint4 *>(tile.k)[chunk] = data;
    }
  threadgroup bfloat *tile_k = tile.k;
  threadgroup float *products = tile.products;
  device const SplashKvPage *index_table = splash_lane_buffer<const SplashKvPage>(lanes, batch);
  const uint index_offset = p.index_offset, score_stride = p.score_stride;
  const auto score = [&](auto lane_queries) {
    if (own) {
      indexer_tile_products<TileRows, true>(lane_queries, tile_k, products);
      indexer_emit_own_scores(tree, scores, products, lane.first, rows, anchor, score_stride, tid);
    } else {
      indexer_score_steps<TileRows, 1, true>(lane_queries, tile_k, products, index_table, index_offset, scores,
                                             lane.first, rows, score_stride, run, history, tid);
    }
  };
  device bfloat *lane_queries = queries + ulong(lane.first) * kHeads * kDimension;
  if (rows == TileRows) {
    score(lane_queries);
  } else {
    indexer_load_queries<TileRows>(tile.q, lane_queries, rows, tid);
    score(tile.q);
  }
}

// The verify score kernels of a lane cap of up to kScoreRows rows and of up
// to a verify block's.
static_assert(SPLASH_TARGET_VERIFY_ROWS <= kScoreBlocks, "the last tile holds a key for each of a lane's rows");
#define INDEXER_SCORE_TREE_KERNEL(Name, TileRows)                                                                \
  kernel void Name(device bfloat *queries [[buffer(0)]], device const bfloat *block_keys [[buffer(1)]],          \
                   device const SplashTreeRow *tree [[buffer(2)]],                                               \
                   device const SplashLaneRows *lane_rows [[buffer(3)]], device float *scores [[buffer(4)]],     \
                   constant BlockIndexerTreeParams &p [[buffer(5)]], constant ulong *lanes [[buffer(6)]],        \
                   uint3 group [[threadgroup_position_in_grid]], uint3 groups [[threadgroups_per_grid]],         \
                   uint tid [[thread_index_in_threadgroup]]) {                                                   \
    threadgroup IndexerStagedScoreTile<TileRows> tile;                                                           \
    indexer_score_tree_body<TileRows>(queries, block_keys, tree, lane_rows, scores, p, lanes, group, groups,     \
                                      tid, tile);                                                                \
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
// score over its bits below the sign (a score is never negative; a pass's
// bins take those bits alone, so a -0 or a NaN stays inside its histogram),
// from the highest: every thread sums a run of a pass's histogram from its
// top, and the runs' prefix sums find the bin of the threshold. The first
// pass reads the row, kSelectBits bits. Unless more than kCandidates scores
// fall in its bin, a second read of the row writes the bitmap, each
// simdgroup a run of its words from ballots of 32 consecutive scores, those
// above the bin taken, and gathers the bin's scores and their blocks into
// threadgroup memory, where the later passes run (indexer_select_candidates,
// as the sharded select's do over the candidates its gather wrote). With
// more in the first bin, the later passes read the row again, kSelectBits
// bits a pass, and a last read of the row writes the bitmap: those above the
// threshold are taken, and of those equal to it (the same bits to the last)
// the earliest still wanted. A row writes the words the tiles that hold it
// list from (attention_block_lists: up to their last row's tail, at most
// BLOCK_INDEXER_TILE_SLACK blocks past its own).
constant constexpr uint kSelectBits = 12;
constant constexpr uint kSelectThreads = BLOCK_INDEXER_SELECT_THREADS;
// The most of the first pass's threshold bin's scores the select gathers:
// as many, in a multiple of 128, as keep its scratch (IndexerSelectScratch)
// within the 32 KiB of threadgroup memory a threadgroup has; 2,048 would take
// it to 32,920 bytes.
constant constexpr uint kCandidates = 1920;

// Once each simdgroup has written its count, read those counts across
// the lanes and broadcast this simdgroup's exclusive offset. This avoids
// every lane walking up to 31 preceding counts in each radix pass.
template <uint Threads>
inline uint indexer_offset(threadgroup const uint *counts, uint lane, uint sg) {
  static_assert(Threads <= 1024 && Threads % 32 == 0);
  const uint n = lane < Threads / 32 ? counts[lane] : 0u;
  return simd_shuffle(simd_prefix_exclusive_sum(n), ushort(sg));
}

// A pass's threshold over its histogram: the bin of the `wanted`-th highest
// value, how many of the bin's values are wanted, whether that is all of
// them, and how many it holds. The sharded select keeps its first pass's in
// each row's scratch (BLOCK_INDEXER_SELECT_META_OFFSET).
struct IndexerThreshold {
  uint bin;
  uint wanted;
  uint all;
  uint count;
};

// The scratch of a select (31,896 bytes): the histogram, and the first
// pass's threshold bin's gathered scores and their blocks, uint2(score,
// block).
struct IndexerSelectScratch {
  atomic_uint histogram[1u << kSelectBits];
  uint2 candidates[kCandidates];
  atomic_uint candidate_count;
  uint simd_counts[kSelectThreads / 32];
  IndexerThreshold threshold;
};
static_assert(sizeof(IndexerSelectScratch) <= 32768, "a select's scratch fits a threadgroup's threadgroup memory");

// A pass's threshold over its histogram of `bins` bins, in x.threshold, which
// holds the bin's count apart from the histogram that the next pass clears.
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
  uint above = inclusive - local + indexer_offset<Threads>(x.simd_counts, lane, sg);
  if (above < wanted && above + local >= wanted)
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= wanted) {
        x.threshold = {bins - 1 - (tid * kRun + j), wanted - above, run[j] == wanted - above, run[j]};
        break;
      }
      above += run[j];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The same over at most the threadgroup's threads' bins, a bin a thread.
template <uint Threads>
inline void indexer_fast_threshold(threadgroup atomic_uint *hist, threadgroup uint *simd_counts,
                                   threadgroup IndexerThreshold &out, uint bins, uint wanted, uint tid, uint lane,
                                   uint sg) {
  const uint cnt = tid < bins ? atomic_load_explicit(&hist[bins - 1 - tid], memory_order_relaxed) : 0u;
  const uint inclusive = simd_prefix_inclusive_sum(cnt);
  if (lane == 31) simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint above = inclusive - cnt + indexer_offset<Threads>(simd_counts, lane, sg);
  if (above < wanted && above + cnt >= wanted) out = {bins - 1 - tid, wanted - above, cnt == wanted - above, cnt};
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The passes of a radix select over `count` gathered candidates,
// uint2(score, block): of those whose score's bits of `equal_mask` are
// `equal` and whose key's bits of `prefix_mask` are `prefix`, the `wanted`
// highest keys, a bin a thread, kBits bits a pass from bit `high`, until the
// threshold's bin holds just the keys still wanted (`all`). A candidate's
// key is its score's bits below the sign or, among equal scores (`Ties`),
// 0x7fffffff less its block, the highest for the earliest block.
template <uint Threads, bool Ties, typename Candidates>
inline void indexer_candidate_passes(Candidates candidates, uint count, int high, uint equal, uint equal_mask,
                                     thread uint &prefix, thread uint &prefix_mask, thread uint &wanted,
                                     thread bool &all, threadgroup IndexerSelectScratch &x, uint tid, uint lane,
                                     uint sg) {
  constexpr uint kBits = Threads >= 1024u ? 10u : 8u;
  static_assert((1u << kBits) <= Threads, "a bin a thread");
  for (; high >= 0 && !all; high -= int(kBits)) {
    const uint width = min(kBits, uint(high) + 1), shift = uint(high) + 1 - width;
    const uint bins = 1u << width;
    if (tid < bins) atomic_store_explicit(&x.histogram[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < count; i += Threads) {
      const uint2 candidate = candidates[i];
      const uint key = Ties ? 0x7fffffffu - candidate.y : candidate.x;
      if ((candidate.x & equal_mask) == equal && (key & prefix_mask) == prefix)
        atomic_fetch_add_explicit(&x.histogram[(key >> shift) & (bins - 1)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    indexer_fast_threshold<Threads>(x.histogram, x.simd_counts, x.threshold, bins, wanted, tid, lane, sg);
    prefix |= x.threshold.bin << shift;
    prefix_mask |= (bins - 1) << shift;
    wanted = x.threshold.wanted;
    all = x.threshold.all != 0;
  }
}

// The passes after a row's first over the `count` scores of its threshold
// bin, gathered with their blocks into `candidates` (uint2(score, block), in
// threadgroup or device memory), `wanted` of them wanted, their bits of
// `prefix_mask` the bin's `prefix`, from bit `high` down: sets in the row's
// bitmap, whose other bits are written, the bits of the blocks of those above
// the threshold and, of those equal to it (the same bits to the last), the
// earliest still wanted, which passes over their blocks find.
template <uint Threads, typename Candidates>
inline void indexer_select_candidates(Candidates candidates, uint count, int high, uint prefix, uint prefix_mask,
                                      uint wanted, device uint *bits, threadgroup IndexerSelectScratch &x, uint tid,
                                      uint lane, uint sg) {
  bool all = false;
  indexer_candidate_passes<Threads, false>(candidates, count, high, 0u, 0u, prefix, prefix_mask, wanted, all, x, tid,
                                           lane, sg);
  uint earliest = 0, earliest_mask = 0;
  if (!all)
    indexer_candidate_passes<Threads, true>(candidates, count, 30, prefix, prefix_mask, earliest, earliest_mask,
                                            wanted, all, x, tid, lane, sg);
  // After the bitmap's words, which the threadgroup may have written.
  threadgroup_barrier(mem_flags::mem_device);
  device atomic_uint *atomic_bits = reinterpret_cast<device atomic_uint *>(bits);
  for (uint i = tid; i < count; i += Threads) {
    const uint2 candidate = candidates[i];
    const uint v = candidate.x & prefix_mask;
    if (v > prefix || (v == prefix && ((0x7fffffffu - candidate.y) & earliest_mask) >= earliest))
      atomic_fetch_or_explicit(&atomic_bits[candidate.y / 32], 1u << (candidate.y % 32), memory_order_relaxed);
  }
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
  // The first pass, over the row.
  for (uint i = tid; i < kBins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr uint kShift0 = 31 - kSelectBits;
  for (uint b = tid; b < complete; b += Threads)
    atomic_fetch_add_explicit(&x.histogram[(as_type<uint>(s[b]) >> kShift0) & (kBins - 1)], 1u,
                              memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  indexer_threshold<Threads>(x, kBins, top_blocks, tid, lane, sg);
  const IndexerThreshold threshold = x.threshold;
  const uint bin0 = threshold.bin;
  uint prefix = bin0 << kShift0;
  uint prefix_mask = (kBins - 1) << kShift0;
  uint wanted = threshold.wanted;
  bool all = threshold.all != 0;
  // The second read of the row, its later passes over the first bin's
  // scores.
  if (all || threshold.count <= kCandidates) {
    if (!all && tid == 0) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint per = (words + kSimdgroups - 1) / kSimdgroups;
    const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      const uint v = b < complete ? as_type<uint>(s[b]) : 0u;
      const uint top = (v >> kShift0) & (kBins - 1);
      const bool take = b < complete && (all ? top >= bin0 : top > bin0);
      uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
      if (w == complete / 32) word |= 1u << (complete % 32);
      if (lane == 0) bits[w] = word;
      if (!all && b < complete && top == bin0)
        x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = uint2(v, b);
    }
    if (all) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    indexer_select_candidates<Threads>(x.candidates, atomic_load_explicit(&x.candidate_count, memory_order_relaxed),
                                       30 - int(kSelectBits), prefix, prefix_mask, wanted, bits, x, tid, lane, sg);
    return;
  }
  // With more in the first bin, the later passes over the row.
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
    prefix |= x.threshold.bin << shift;
    prefix_mask |= (bins - 1) << shift;
    wanted = x.threshold.wanted;
    all = x.threshold.all != 0;
  }
  // The last read of the row: each simdgroup writes a run of whole words, a
  // ballot of 32 consecutive scores each. Unless every score equal to the
  // threshold is taken, it first counts each run's, so that the earliest are.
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
    before = indexer_offset<Threads>(x.simd_counts, lane, sg);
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

// Hy4's scores, which may be negative (its index heads' weights are
// signed), as keys whose order is theirs: -0 as +0, a negative score's bits
// inverted, a positive one's sign set.
inline uint hy4_index_order(float score) {
  const uint bits = as_type<uint>(score);
  if ((bits & 0x7fffffffu) == 0) return 0x80000000u;
  return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

// indexer_select_row over Hy4's signed scores (hy4_index_order), all 32 bits
// of their keys from the highest, kSelectBits a pass: the first pass's bin,
// where it holds at most kCandidates scores, gathered for the passes after
// it; a last read of the row writes the bitmap, those above the threshold
// taken, of those equal to it the earliest still wanted, and no infinite or
// NaN score.
template <uint Threads>
inline void hy4_index_select_row(device const float *s, uint complete, uint words, device uint *bits,
                                 uint top_blocks, threadgroup IndexerSelectScratch &x, uint tid, uint lane, uint sg) {
  constexpr uint kBins = 1u << kSelectBits;
  if (complete <= top_blocks) {
    // Blocks 0..complete, the tail included; later bits stay clear.
    for (uint w = tid; w < words; w += Threads) {
      const uint first = w * 32;
      const uint end = complete + 1;
      bits[w] = first >= end ? 0u : (end - first >= 32 ? ~0u : (1u << (end - first)) - 1u);
    }
    return;
  }
  uint prefix = 0, prefix_mask = 0, wanted = top_blocks;
  bool gathered = false, all = false;
  for (int high = 31; high >= 0 && !all; high -= int(kSelectBits)) {
    const uint width = min(kSelectBits, uint(high) + 1), shift = uint(high) + 1 - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < kBins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gathered) {
      const uint count = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);
      for (uint i = tid; i < count; i += Threads) {
        const uint v = x.candidates[i].x;
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
    } else {
      for (uint b = tid; b < complete; b += Threads) {
        const uint v = hy4_index_order(s[b]);
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    indexer_threshold<Threads>(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold.bin << shift;
    prefix_mask |= (bins - 1) << shift;
    wanted = x.threshold.wanted;
    all = x.threshold.all != 0;
    // The first pass's bin, if it holds at most kCandidates scores, for the
    // passes after it.
    if (high == 31 && !all && x.threshold.count <= kCandidates) {
      if (tid == 0) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = tid; b < complete; b += Threads) {
        const uint v = hy4_index_order(s[b]);
        if ((v & prefix_mask) == prefix)
          x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = uint2(v, b);
      }
      gathered = true;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Each simdgroup writes a run of whole words, a ballot of 32 consecutive
  // scores each. Unless every score equal to the threshold is taken, a pass
  // first counts each run's, so that the earliest are.
  constexpr uint kSimdgroups = Threads / 32;
  const uint per = (words + kSimdgroups - 1) / kSimdgroups;
  const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
  uint before = 0;
  if (!all) {
    uint equal = 0;
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      equal += b < complete && (hy4_index_order(s[b]) & prefix_mask) == prefix ? 1u : 0u;
    }
    equal = simd_sum(equal);
    if (lane == 0) x.simd_counts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sg; ++g) before += x.simd_counts[g];
  }
  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32 + lane;
    const uint v = b < complete ? hy4_index_order(s[b]) & prefix_mask : 0u;
    const bool equal = b < complete && v == prefix;
    const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(equal)));
    const bool take = ((b < complete && v > prefix) ||
                       (equal && (all || before + popcount(equals & ((1u << lane) - 1u)) < wanted))) &&
                      (as_type<uint>(s[b]) & 0x7fffffffu) < 0x7f800000u;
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
// The sharded first pass bins a score's bits below the sign from kShardShift.
constant constexpr uint kShardShift = 20;
static_assert(kShardBins == 1u << (31 - kShardShift), "the sharded first pass's bins are a score's top bits");

inline device uchar *indexer_select_row_scratch(device uchar *scratch, uint row) {
  return scratch + ulong(row) * BLOCK_INDEXER_SELECT_SCRATCH_ROW_BYTES;
}

// The first of sharded long-context tree selection's dispatches (hist, thresh,
// gather, select_tree): each shard (group.x) scans a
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
          else
            atomic_fetch_add_explicit(&hist[replica][(v >> kShardShift) & (kShardBins - 1)], 1u, memory_order_relaxed);
        }
      }
      const uint tail = b0 + quads * 4 + tid;
      if (tail < b1) {
        const uint v = as_type<uint>(s[tail]);
        if (v == 0u) ++zeros;
        else atomic_fetch_add_explicit(&hist[replica][(v >> kShardShift) & (kShardBins - 1)], 1u, memory_order_relaxed);
      }
    } else {
      for (uint b = b0 + tid; b < b1; b += kShardThreads) {
        const uint v = as_type<uint>(s[b]);
        if (v == 0u) ++zeros;
        else atomic_fetch_add_explicit(&hist[replica][(v >> kShardShift) & (kShardBins - 1)], 1u, memory_order_relaxed);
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
}

// Reduces a row's per-shard histograms once into its first pass's threshold
// (IndexerThreshold), so that every gather shard reads 16 bytes instead of
// re-summing the shard histograms, and resets cand_count, the count of the
// candidates the gather writes.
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
  uint above = inclusive - local + indexer_offset<kShardThreads>(simd_counts, lane, sg);
  if (above < p.top_blocks && above + local >= p.top_blocks) {
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= p.top_blocks) {
        const uint wanted = p.top_blocks - above;
        *reinterpret_cast<device IndexerThreshold *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET) =
            {kShardBins - 1 - (tid * kRun + j), wanted, run[j] == wanted, run[j]};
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

// The gather of sharded long-context tree selection, after thresh: each shard
// reads the 16-byte threshold metadata, emits its slice of bitmap words for all
// scores strictly above or below the first pass's threshold bin, and gathers
// (score_bits, block_idx) candidates inside the threshold bin for
// block_indexer_select_tree. Where more than kShardMaxCands scores fall in
// that bin it writes nothing, and select_tree selects the row alone.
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
  const IndexerThreshold threshold =
      *reinterpret_cast<device const IndexerThreshold *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET);
  const uint tbin = threshold.bin;
  const bool all = threshold.all != 0;
  if (!all && threshold.count > kShardMaxCands) return;
  device const float *s = scores + ulong(row) * p.score_stride;
  device atomic_uint *cand_count =
      reinterpret_cast<device atomic_uint *>(row_scratch + BLOCK_INDEXER_SELECT_COUNT_OFFSET);
  device uint2 *cands = reinterpret_cast<device uint2 *>(row_scratch + BLOCK_INDEXER_SELECT_CANDS_OFFSET);
  for (uint w = w0 + sg; w < w1; w += kSimdgroups) {
    const uint b = w * 32 + lane;
    const uint v = b < complete ? as_type<uint>(s[b]) : 0u;
    const uint bin = (v >> kShardShift) & (kShardBins - 1);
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

// block_indexer_select's selection for a verify lane's rows on the device, a
// row at its anchor's position plus its depth. Its K/V sit at the slots of the
// lane's rows from the anchor's (metal/abi/VerifyTree.h), so its bitmap names
// the blocks of slots it reads: below the anchor's block the blocks it attends,
// and from that block on the blocks of the slots of its path's rows in blocks
// it attends, which it writes as its row mask (a bit per row of its lane), and,
// as a chain's do, the words the tiles that hold it list from, by its slot. The
// anchor's block holds the slots of the lane's first rows, at positions in it
// whatever their depths, so its bit is the block's, as below it.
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
    // Launched with kShardThreads (256). Unless more than kShardMaxCands
    // scores fall in the first pass's threshold bin, the gather wrote the
    // bitmap but for that bin's blocks and gathered its scores and blocks;
    // past that, the single select reads the row.
    bool done = complete <= p.top_blocks;
    if (!done) {
      device uchar *row_scratch = indexer_select_row_scratch(select_scratch, row);
      const IndexerThreshold threshold =
          *reinterpret_cast<device const IndexerThreshold *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET);
      if (threshold.all) {
        done = true;
      } else if (threshold.count <= kShardMaxCands) {
        device atomic_uint *count =
            reinterpret_cast<device atomic_uint *>(row_scratch + BLOCK_INDEXER_SELECT_COUNT_OFFSET);
        indexer_select_candidates<kShardThreads>(
            reinterpret_cast<device const uint2 *>(row_scratch + BLOCK_INDEXER_SELECT_CANDS_OFFSET),
            atomic_load_explicit(count, memory_order_relaxed), int(kShardShift) - 1, threshold.bin << kShardShift,
            (kShardBins - 1) << kShardShift, threshold.wanted, bits, scratch, tid, lane, sg);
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

// Hy4 uses the same four-token index plane and radix selector as QSA. Its
// cached keys and pending value/gate inputs are fp16. Its scores may be
// negative because its attention-head weights are signed.
namespace hy4_index {
constant constexpr uint kWidth = HY4_INDEX_WIDTH, kHeads = HY4_INDEX_HEADS;
constant constexpr uint kGroup = HY4_INDEX_GROUP, kPending = HY4_INDEX_PENDING;
constant constexpr uint kRows = HY4_INDEX_MMA_ROWS, kBlocks = HY4_INDEX_MMA_GROUPS;
constant constexpr uint kThreads = HY4_INDEX_MMA_THREADS;
static_assert(kWidth == BLOCK_INDEXER_DIMENSION && kGroup == BLOCK_INDEXER_BLOCK);
constant constexpr float kWeightScale = 0.02209708691207961f; // 1 / sqrt(16 * 128)

inline device half *key(device const SplashKvPage *table, uint offset, uint block) {
  return reinterpret_cast<device half *>(indexer_block_key(table, offset, block));
}

inline float2 rotate(float2 v, uint pair, uint position, float theta) {
  const float angle = float(position) / pow(theta, float(2 * pair) / float(HY4_ROPE_WIDTH));
  const float c = precise::cos(angle), s = precise::sin(angle);
  return float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

// An fp16 query row of sixteen heads. The first half of each head is unrotated.
[[host_name("hy4_index_query")]]
kernel void hy4_index_query(device const float *raw [[buffer(0)]], device const uint *positions [[buffer(1)]],
                            device half *query [[buffer(2)]], constant Hy4IndexerParams &p [[buffer(3)]],
                            uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const ulong i = (ulong(g.x) * kHeads + g.y) * kWidth + 2 * tid;
  const float2 v = *reinterpret_cast<device const float2 *>(raw + i);
  *reinterpret_cast<device half2 *>(query + i) =
      half2(tid < (kWidth - HY4_ROPE_WIDTH) / 2 ? v :
            rotate(v, tid - (kWidth - HY4_ROPE_WIDTH) / 2, positions[g.x], p.theta));
}

// One threadgroup writes a completed group's APE-softmax pooled key at once.
// Values before the chunk came from the previous pending state. Both sources
// carry the cache's fp16 rounding before the softmax.
[[host_name("hy4_index_pool")]]
kernel void hy4_index_pool(device const float *value [[buffer(0)]], device const float *gate [[buffer(1)]],
                           device const float *ape [[buffer(2)]], device const float *norm [[buffer(3)]],
                           device const SplashLaneRows *lanes [[buffer(4)]],
                           device const uint *retained [[buffer(5)]],
                           constant Hy4IndexerParams &p [[buffer(6)]],
                           constant ulong *tables [[buffer(7)]],
                           uint2 g [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const auto seq = hy4Sequence(p.sequences[g.y], lanes, g.y, p.use_lane_rows != 0);
  const uint block = seq.position / kGroup + g.x, start = block * kGroup;
  const uint rows = p.use_retained ? min(uint(popcount(retained[g.y])), seq.rows) : seq.rows;
  if (start + kGroup > seq.position + rows) return;
  device const half *pending = splash_lane_buffer<half>(tables, g.y, 2, 0);
  float values[kGroup], logits[kGroup];
  float peak = -INFINITY;
  for (uint i = 0; i < kGroup; ++i) {
    const uint pos = start + i;
    const ulong row = ulong(seq.row_begin + pos - min(pos, seq.position)) * kWidth + d;
    values[i] = pos < seq.position ? float(pending[(i * 2) * kWidth + d]) : float(half(value[row]));
    const float logit = pos < seq.position ? float(pending[(i * 2 + 1) * kWidth + d]) : float(half(gate[row]));
    logits[i] = logit + ape[i * kWidth + d];
    peak = max(peak, logits[i]);
  }
  float sum = 0, weight_sum = 0;
  for (uint i = 0; i < kGroup; ++i) {
    const float weight = exp(logits[i] - peak);
    sum += values[i] * weight;
    weight_sum += weight;
  }
  sum /= weight_sum;
  threadgroup float squares[kWidth / 32], unrotated[kWidth];
  const float across = simd_sum(sum * sum);
  if (lane == 0) squares[sg] = across;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float all = simd_sum(lane < kWidth / 32 ? squares[lane] : 0.f);
  unrotated[d] = sum * rsqrt(all / float(kWidth) + p.epsilon) * norm[d];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device half *pooled =
      key(splash_lane_buffer<SplashKvPage>(tables, g.y, 2, 1), p.index_offset, block + p.group_offset);
  if (d < kWidth - HY4_ROPE_WIDTH) {
    pooled[d] = half(unrotated[d]);
  } else if ((d & 1) == 0) {
    const auto v = rotate(float2(unrotated[d], unrotated[d + 1]), (d - (kWidth - HY4_ROPE_WIDTH)) / 2,
                          start, p.theta);
    *reinterpret_cast<device half2 *>(pooled + d) = half2(v);
  }
}

// The last (incomplete) group's iv/ig rows go to the next lane state. A
// capture can ask for a shorter retained prefix of the same input tile.
[[host_name("hy4_index_pending")]]
kernel void hy4_index_pending(device const float *value [[buffer(0)]], device const float *gate [[buffer(1)]],
                              device const uint *retained [[buffer(2)]],
                              device const SplashLaneRows *lanes [[buffer(3)]],
                              constant Hy4IndexerParams &p [[buffer(4)]],
                              constant ulong *tables [[buffer(5)]],
                              uint batch [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  const auto seq = hy4Sequence(p.sequences[batch], lanes, batch, p.use_lane_rows != 0);
  const uint kept = p.use_retained ? min(uint(popcount(retained[batch])), seq.rows) : seq.rows;
  const uint end = seq.position + kept, start = end / kGroup * kGroup;
  device const half *in = splash_lane_buffer<half>(tables, batch, 2, 0);
  device half *out = splash_lane_buffer<half>(tables, batch, 2, 1);
  for (uint i = 0; i < kPending; ++i) {
    const uint pos = start + i, offset = i * 2 * kWidth + d;
    half v = 0, g = 0;
    if (pos < end) {
      if (pos < seq.position) {
        v = in[offset];
        g = in[offset + kWidth];
      } else {
        const ulong row = ulong(seq.row_begin + pos - seq.position) * kWidth + d;
        v = half(value[row]);
        g = half(gate[row]);
      }
    }
    out[offset] = v;
    out[offset + kWidth] = g;
  }
}

struct Hy4ScoreTile {
  alignas(16) half q[kRows * kHeads * kWidth], k[kBlocks * kWidth];
  float dots[kRows * kHeads * kBlocks];
};

// Rows of sixteen heads and a tile of completed groups share one matrix
// product. Rows that see at most 511 complete groups require no scores.
[[host_name("hy4_index_score_mma")]]
kernel void hy4_index_score_mma(device const half *query [[buffer(0)]], device const float *weight [[buffer(1)]],
                                device float *scores [[buffer(2)]], device const SplashLaneRows *lanes [[buffer(3)]],
                                constant Hy4IndexerParams &p [[buffer(4)]],
                                constant ulong *tables [[buffer(5)]],
                                uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const auto seq = hy4Sequence(p.sequences[g.z], lanes, g.z, p.use_lane_rows != 0);
  const uint row0 = g.y * kRows, block0 = g.x * kBlocks;
  if (row0 >= seq.rows) return;
  const uint rows = min(kRows, seq.rows - row0), complete = (seq.position + row0 + rows - 1) / kGroup;
  if (complete <= HY4_INDEX_TOP || block0 >= complete) return;
  const uint first = seq.row_begin + row0;
  device const auto *table = splash_lane_buffer<SplashKvPage>(tables, g.z);
  threadgroup Hy4ScoreTile tile;
  constexpr uint kVector = sizeof(uint4) / sizeof(half), vectors = kWidth / kVector;
  device const auto *q = reinterpret_cast<device const uint4 *>(query + ulong(first) * kHeads * kWidth);
  for (uint i = tid; i < kRows * kHeads * vectors; i += kThreads)
    reinterpret_cast<threadgroup uint4 *>(tile.q)[i] = i < rows * kHeads * vectors ? q[i] : uint4(0);
  for (uint i = tid; i < kBlocks * vectors; i += kThreads) {
    const uint block = block0 + i / vectors;
    reinterpret_cast<threadgroup uint4 *>(tile.k)[i] = block < complete ?
        reinterpret_cast<device const uint4 *>(key(table, p.index_offset, block + p.group_offset))[i % vectors] : uint4(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr ushort M = kRows * kHeads, N = kBlocks, D = kWidth;
  auto qt = tensor(tile.q, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto kt = tensor(tile.k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto dt = tensor(tile.dots, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto qv = qt.template slice<D, M>(0, 0);
  auto kv = kt.template slice<D, N>(0, 0);
  constexpr auto mode = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<mode, execution_simdgroups<kThreads / 32>> product;
  auto dots = product.template get_destination_cooperative_tensor<decltype(qv), decltype(kv), float>();
  product.run(qv, kv, dots);
  dots.store(dt.template slice<N, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid >= rows * kBlocks) return;
  const uint r = tid / kBlocks, b = tid % kBlocks, row = first + r;
  const uint live = (seq.position + row0 + r) / kGroup;
  if (live <= HY4_INDEX_TOP || block0 + b >= live) return;
  float score = 0;
  for (uint h = 0; h < kHeads; ++h)
    score += weight[ulong(row) * kHeads + h] * max(tile.dots[(r * kHeads + h) * kBlocks + b], 0.f);
  scores[ulong(row) * p.score_stride + block0 + b] = score * kWeightScale;
}

// A SIMDgroup computes one group's score. A thread evaluates four of a
// head's dimensions and all sixteen head products reduce independently.
[[host_name("hy4_index_score_decode")]]
kernel void hy4_index_score_decode(device const half *query [[buffer(0)]], device const float *weight [[buffer(1)]],
                                   device float *scores [[buffer(2)]], device const SplashLaneRows *lanes [[buffer(3)]],
                                   constant Hy4IndexerParams &p [[buffer(4)]],
                                   constant ulong *tables [[buffer(5)]],
                                   uint3 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  const auto seq = hy4Sequence(p.sequences[g.z], lanes, g.z, p.use_lane_rows != 0);
  if (g.y >= seq.rows) return;
  const uint block = g.x * HY4_INDEX_DECODE_GROUPS + sg, live = (seq.position + g.y) / kGroup;
  if (live <= HY4_INDEX_TOP || block >= live) return;
  const uint row = seq.row_begin + g.y;
  device const auto *table = splash_lane_buffer<SplashKvPage>(tables, g.z);
  const float4 k = float4(reinterpret_cast<device const half4 *>(key(table, p.index_offset, block + p.group_offset))[lane]);
  device const auto *q = reinterpret_cast<device const half4 *>(query + ulong(row) * kHeads * kWidth);
  float score = 0;
  for (uint h = 0; h < kHeads; ++h) {
    const float part = simd_sum(dot(float4(q[h * 32 + lane]), k));
    score += weight[ulong(row) * kHeads + h] * max(part, 0.f);
  }
  if (lane == 0) scores[ulong(row) * p.score_stride + block] = score * kWeightScale;
}

[[host_name("hy4_index_select")]]
kernel void hy4_index_select(device const float *scores [[buffer(0)]], device uint *mask [[buffer(1)]],
                             device const SplashLaneRows *lanes [[buffer(2)]],
                             constant Hy4IndexerParams &p [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  const auto seq = hy4Sequence(p.sequences[g.y], lanes, g.y, p.use_lane_rows != 0);
  if (g.x >= seq.rows) return;
  const uint row = seq.row_begin + g.x, complete = (seq.position + g.x) / kGroup;
  threadgroup IndexerSelectScratch scratch;
  hy4_index_select_row<kSelectThreads>(scores + ulong(row) * p.score_stride, complete, complete / 32 + 1,
                                       mask + ulong(row) * p.mask_words, HY4_INDEX_TOP, scratch, tid, lane, sg);
}

} // namespace hy4_index
