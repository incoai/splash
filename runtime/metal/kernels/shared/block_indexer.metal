#include "metal/abi/BlockIndexer.h"
#include "metal/abi/Hy4Indexer.h"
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

// The score kernels' tiles: kScoreRows rows of a lane by kScoreBlocks blocks,
// a threadgroup of kScoreThreads threads each. The tile's query heads and its
// blocks' pooled keys are gathered into threadgroup memory, every head's dot
// product of the tile is one MPP product, and a row's score of a block sums
// its heads' relu over sqrt(dimension).
constant constexpr uint kScoreRows = BLOCK_INDEXER_SCORE_ROWS;
constant constexpr uint kScoreBlocks = BLOCK_INDEXER_SCORE_BLOCKS;
constant constexpr uint kScoreThreads = BLOCK_INDEXER_SCORE_THREADS;
// 16-byte chunks of a head's (or a key's) row.
constant constexpr uint kScoreChunks = kDimension * sizeof(bfloat) / sizeof(uint4);

// The scratch of a score tile: `products` aliases `k` once the MPP dot product
// finishes reading `k`, keeping the tile at 16 KiB (2 threadgroups/core).
struct IndexerScoreTile {
  alignas(16) bfloat q[kScoreRows * kHeads * kDimension];
  union {
    alignas(16) bfloat k[kScoreBlocks * kDimension];
    alignas(16) float products[kScoreRows * kHeads * kScoreBlocks];
  };
};

// The tile's query heads: `rows` rows from `queries` (the first's heads),
// zero past them.
inline void indexer_load_queries(threadgroup IndexerScoreTile &tile, device const bfloat *queries, uint rows,
                                 uint tid) {
  device const uint4 *source = reinterpret_cast<device const uint4 *>(queries);
  for (uint chunk = tid; chunk < kScoreRows * kHeads * kScoreChunks; chunk += kScoreThreads)
    reinterpret_cast<threadgroup uint4 *>(tile.q)[chunk] =
        chunk / (kHeads * kScoreChunks) < rows ? source[chunk] : uint4(0);
}

// Every head's dot product of the tile's rows and keys, once both are loaded:
// products[(row * kHeads + head) * kScoreBlocks + key].
inline void indexer_tile_products(threadgroup IndexerScoreTile &tile) {
  constexpr ushort M = kScoreRows * kHeads, N = kScoreBlocks, D = kDimension;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto qt = tensor(tile.q, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto kt = tensor(tile.k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto pt = tensor(tile.products, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto k0 = kt.template slice<D, N>(0, 0);
  constexpr auto descriptor =
      matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroups<kScoreThreads / 32>> product;
  auto dots = product.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
  product.run(q0, k0, dots);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  dots.store(pt.template slice<N, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The tile's row `row`'s score of its key `key`.
inline float indexer_tile_score(threadgroup const IndexerScoreTile &tile, uint row, uint key) {
  float score = 0.0f;
  for (uint h = 0; h < kHeads; ++h) score += max(tile.products[(row * kHeads + h) * kScoreBlocks + key], 0.0f);
  return score / sqrt(float(kDimension));
}

// Key `key` of the tile, blocks of the index from block0: zero past `blocks`.
inline void indexer_load_index(threadgroup IndexerScoreTile &tile, device const SplashKvPage *index_table,
                               uint offset, uint block0, uint blocks, uint tid) {
  for (uint chunk = tid; chunk < kScoreBlocks * kScoreChunks; chunk += kScoreThreads) {
    const uint block = block0 + chunk / kScoreChunks;
    uint4 data = 0;
    if (block < blocks)
      data = reinterpret_cast<device const uint4 *>(indexer_block_key(index_table, offset, block))[chunk % kScoreChunks];
    reinterpret_cast<threadgroup uint4 *>(tile.k)[chunk] = data;
  }
}

// Threadgroup per tile of kScoreRows rows of a prompt sequence's batch by
// kScoreBlocks blocks: each row's scores of the tile's complete blocks, in
// the score scratch's rows from the batch's first; a tile past the batch's
// rows has none.
kernel void block_indexer_score(device const bfloat *queries [[buffer(0)]],
                                device const SplashKvPage *index_table [[buffer(1)]],
                                device float *scores [[buffer(2)]],
                                constant BlockIndexerSequenceParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup IndexerScoreTile tile;
  const uint row0 = group.y * kScoreRows, block0 = group.x * kScoreBlocks;
  if (row0 >= p.rows) return;
  const uint last = min(p.rows, row0 + kScoreRows);
  // Rows attend sparsely past top_blocks complete blocks; complete blocks
  // grow with the row.
  const uint complete = (p.first_position + p.row_offset + last) / kBlock;
  if (block0 >= complete || complete <= p.top_blocks) return;
  indexer_load_queries(tile, queries + (ulong(p.row_offset) + row0) * kHeads * kDimension, last - row0, tid);
  indexer_load_index(tile, index_table, p.index_offset, block0, complete, tid);
  indexer_tile_products(tile);
  for (uint index = tid; index < kScoreRows * kScoreBlocks; index += kScoreThreads) {
    const uint r = index / kScoreBlocks, b = index % kScoreBlocks;
    if (row0 + r >= p.rows || block0 + b >= complete) continue;
    scores[ulong(row0 + r) * p.score_stride + block0 + b] = indexer_tile_score(tile, r, b);
  }
}

// Threadgroup per tile of kScoreRows rows of a verify lane's rows on the
// device by kScoreBlocks blocks; a row's scores sit at its row of the step.
// The grid's last tile of a row of tiles takes the lane's rows' block keys
// as its keys (zero for a row that completes no block) and scores, for each
// of its rows, every block the row's path completes from the key of the
// path's row at the block's last token; the tiles before it score the blocks
// complete before the lane's anchor from the index. A tile none of whose
// rows can attend sparsely (its last row's position bounds theirs) scores
// nothing.
static_assert(SPLASH_TARGET_VERIFY_ROWS <= kScoreBlocks, "the last tile holds a key for each of a lane's rows");
kernel void block_indexer_score_tree(device const bfloat *queries [[buffer(0)]],
                                     device const bfloat *block_keys [[buffer(1)]],
                                     device const SplashTreeRow *tree [[buffer(2)]],
                                     device const SplashLaneRows *lane_rows [[buffer(3)]],
                                     device const SplashKvPage *index_table0 [[buffer(4)]],
                                     device const SplashKvPage *index_table1 [[buffer(5)]],
                                     device const SplashKvPage *index_table2 [[buffer(6)]],
                                     device const SplashKvPage *index_table3 [[buffer(7)]], device const SplashKvPage *index_table4 [[buffer(8)]], device const SplashKvPage *index_table5 [[buffer(9)]], device const SplashKvPage *index_table6 [[buffer(10)]], device const SplashKvPage *index_table7 [[buffer(11)]],
                                     device float *scores [[buffer(12)]],
                                     constant BlockIndexerTreeParams &p [[buffer(13)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint3 groups [[threadgroups_per_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  threadgroup IndexerScoreTile tile;
  const uint row0 = group.y * kScoreRows, batch = group.z;
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows lane = lane_rows[batch];
  if (row0 >= lane.rows) return;
  const uint rows = min(kScoreRows, lane.rows - row0), anchor = p.first_position[batch];
  const uint history = anchor / kBlock, block0 = group.x * kScoreBlocks;
  const bool own = group.x + 1 == groups.x;
  if ((anchor + row0 + rows) / kBlock <= p.top_blocks || (!own && block0 >= history)) return;
  const uint first = lane.first + row0;
  indexer_load_queries(tile, queries + ulong(first) * kHeads * kDimension, rows, tid);
  if (own) {
    for (uint chunk = tid; chunk < kScoreBlocks * kScoreChunks; chunk += kScoreThreads) {
      const uint row = chunk / kScoreChunks;
      uint4 data = 0;
      if (row < lane.rows && (anchor + tree[lane.first + row].depth) % kBlock == kBlock - 1)
        data = reinterpret_cast<device const uint4 *>(block_keys +
                                                      (ulong(lane.first) + row) * kDimension)[chunk % kScoreChunks];
      reinterpret_cast<threadgroup uint4 *>(tile.k)[chunk] = data;
    }
  } else {
    indexer_load_index(tile, SPLASH_LANE_BINDING(batch, index_table0, index_table1, index_table2, index_table3, index_table4, index_table5, index_table6, index_table7),
                       p.index_offset, block0, history, tid);
  }
  indexer_tile_products(tile);
  if (own) {
    // A row's path, its rows by depth from the anchor's.
    if (tid < rows) {
      uint depth = 0;
      for (uint rest = tree[first + tid].ancestors; rest; rest &= rest - 1, ++depth)
        if ((anchor + depth) % kBlock == kBlock - 1)
          scores[ulong(first + tid) * p.score_stride + (anchor + depth) / kBlock] =
              indexer_tile_score(tile, tid, ctz(rest));
    }
    return;
  }
  for (uint index = tid; index < kScoreRows * kScoreBlocks; index += kScoreThreads) {
    const uint r = index / kScoreBlocks, b = index % kScoreBlocks;
    if (r >= rows || block0 + b >= history) continue;
    scores[ulong(first + r) * p.score_stride + block0 + b] = indexer_tile_score(tile, r, b);
  }
}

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
constant constexpr uint kSelectBits = 11;
constant constexpr uint kSelectThreads = BLOCK_INDEXER_SELECT_THREADS;
constant constexpr uint kCandidates = 4096;

// The scratch of a select.
struct IndexerSelectScratch {
  atomic_uint histogram[1u << kSelectBits];
  uint candidates[kCandidates];
  atomic_uint candidate_count;
  uint simd_counts[kSelectThreads / 32];
  uint threshold[3];
};

// A pass's threshold over its histogram of `bins` bins: the bin of the
// `wanted`-th highest value and how many of it are wanted, in threshold[0]
// and [1], and in threshold[2] whether that is all of it.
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
        break;
      }
      above += run[j];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Fast 256-thread threshold over <=256 bins (1 bin per thread, zero loop).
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
template<bool Signed>
inline uint indexer_order(float score) {
  const uint bits = as_type<uint>(score);
  if constexpr (Signed) {
    if ((bits & 0x7fffffffu) == 0) return 0x80000000u;
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
  }
  return bits;
}

template <uint Threads, bool Signed = false>
inline void indexer_select_row(device const float *s, uint complete, uint words, device uint *bits, uint top_blocks,
                               threadgroup IndexerSelectScratch &x, uint tid, uint lane, uint sg) {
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
  for (int high = Signed ? 31 : 30; high >= 0 && !all; high -= int(kSelectBits)) {
    const uint width = min(kSelectBits, uint(high) + 1), shift = uint(high) + 1 - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < kBins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gathered) {
      const uint count = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);
      for (uint i = tid; i < count; i += Threads) {
        const uint v = x.candidates[i];
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
    } else {
      for (uint b = tid; b < complete; b += Threads) {
        const uint v = indexer_order<Signed>(s[b]);
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    indexer_threshold<Threads>(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold[0] << shift;
    prefix_mask |= (bins - 1) << shift;
    wanted = x.threshold[1];
    all = x.threshold[2];
    // The first pass's bin, if it holds fewer than kCandidates scores, for
    // the passes after it.
    if (high == (Signed ? 31 : 30) && !all &&
        atomic_load_explicit(&x.histogram[x.threshold[0]], memory_order_relaxed) <= kCandidates) {
      if (tid == 0) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = tid; b < complete; b += Threads) {
        const uint v = indexer_order<Signed>(s[b]);
        if ((v & prefix_mask) == prefix)
          x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v;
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
      equal += b < complete && (indexer_order<Signed>(s[b]) & prefix_mask) == prefix ? 1u : 0u;
    }
    equal = simd_sum(equal);
    if (lane == 0) x.simd_counts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sg; ++g) before += x.simd_counts[g];
  }
  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32 + lane;
    const uint v = b < complete ? indexer_order<Signed>(s[b]) & prefix_mask : 0u;
    const bool equal = b < complete && v == prefix;
    const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(equal)));
    bool take =
        (b < complete && v > prefix) || (equal && (all || before + popcount(equals & ((1u << lane) - 1u)) < wanted));
    if constexpr (Signed) take = take && (as_type<uint>(s[b]) & 0x7fffffffu) < 0x7f800000u;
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
static_assert(kShardBins == (1u << kSelectBits), "sharded pass-1 histogram matches radix width");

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
                           device const half *pending0 [[buffer(4)]], device const half *pending1 [[buffer(5)]],
                           device const half *pending2 [[buffer(6)]], device const half *pending3 [[buffer(7)]], device const half *pending4 [[buffer(8)]], device const half *pending5 [[buffer(9)]], device const half *pending6 [[buffer(10)]], device const half *pending7 [[buffer(11)]],
                           device const SplashKvPage *index0 [[buffer(12)]],
                           device const SplashKvPage *index1 [[buffer(13)]],
                           device const SplashKvPage *index2 [[buffer(14)]],
                           device const SplashKvPage *index3 [[buffer(15)]], device const SplashKvPage *index4 [[buffer(16)]], device const SplashKvPage *index5 [[buffer(17)]], device const SplashKvPage *index6 [[buffer(18)]], device const SplashKvPage *index7 [[buffer(19)]],
                           device const SplashLaneRows *lanes [[buffer(20)]],
                           device const uint *retained [[buffer(21)]],
                           constant Hy4IndexerParams &p [[buffer(22)]],
                           uint2 g [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const auto seq = hy4Sequence(p.sequences[g.y], lanes, g.y, p.use_lane_rows != 0);
  const uint block = seq.position / kGroup + g.x, start = block * kGroup;
  const uint rows = p.use_retained ? min(uint(popcount(retained[g.y])), seq.rows) : seq.rows;
  if (start + kGroup > seq.position + rows) return;
  device const half *pending = SPLASH_LANE_BINDING(g.y, pending0, pending1, pending2, pending3, pending4, pending5, pending6, pending7);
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
  device half *pooled = key(SPLASH_LANE_BINDING(g.y, index0, index1, index2, index3, index4, index5, index6, index7), p.index_offset, block + p.group_offset);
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
                              device const half *in0 [[buffer(3)]], device const half *in1 [[buffer(4)]],
                              device const half *in2 [[buffer(5)]], device const half *in3 [[buffer(6)]], device const half *in4 [[buffer(7)]], device const half *in5 [[buffer(8)]], device const half *in6 [[buffer(9)]], device const half *in7 [[buffer(10)]],
                              device half *out0 [[buffer(11)]], device half *out1 [[buffer(12)]],
                              device half *out2 [[buffer(13)]], device half *out3 [[buffer(14)]], device half *out4 [[buffer(15)]], device half *out5 [[buffer(16)]], device half *out6 [[buffer(17)]], device half *out7 [[buffer(18)]],
                              device const SplashLaneRows *lanes [[buffer(19)]],
                           constant Hy4IndexerParams &p [[buffer(20)]],
                              uint batch [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  const auto seq = hy4Sequence(p.sequences[batch], lanes, batch, p.use_lane_rows != 0);
  const uint kept = p.use_retained ? min(uint(popcount(retained[batch])), seq.rows) : seq.rows;
  const uint end = seq.position + kept, start = end / kGroup * kGroup;
  device const half *in = SPLASH_LANE_BINDING(batch, in0, in1, in2, in3, in4, in5, in6, in7);
  device half *out = SPLASH_LANE_BINDING(batch, out0, out1, out2, out3, out4, out5, out6, out7);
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
                                device const SplashKvPage *index0 [[buffer(2)]],
                                device const SplashKvPage *index1 [[buffer(3)]],
                                device const SplashKvPage *index2 [[buffer(4)]],
                                device const SplashKvPage *index3 [[buffer(5)]], device const SplashKvPage *index4 [[buffer(6)]], device const SplashKvPage *index5 [[buffer(7)]], device const SplashKvPage *index6 [[buffer(8)]], device const SplashKvPage *index7 [[buffer(9)]],
                                device float *scores [[buffer(10)]], device const SplashLaneRows *lanes [[buffer(11)]],
                           constant Hy4IndexerParams &p [[buffer(12)]],
                                uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const auto seq = hy4Sequence(p.sequences[g.z], lanes, g.z, p.use_lane_rows != 0);
  const uint row0 = g.y * kRows, block0 = g.x * kBlocks;
  if (row0 >= seq.rows) return;
  const uint rows = min(kRows, seq.rows - row0), complete = (seq.position + row0 + rows - 1) / kGroup;
  if (complete <= HY4_INDEX_TOP || block0 >= complete) return;
  const uint first = seq.row_begin + row0;
  device const auto *table = SPLASH_LANE_BINDING(g.z, index0, index1, index2, index3, index4, index5, index6, index7);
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
                                   device const SplashKvPage *index0 [[buffer(2)]],
                                   device const SplashKvPage *index1 [[buffer(3)]],
                                   device const SplashKvPage *index2 [[buffer(4)]],
                                   device const SplashKvPage *index3 [[buffer(5)]], device const SplashKvPage *index4 [[buffer(6)]], device const SplashKvPage *index5 [[buffer(7)]], device const SplashKvPage *index6 [[buffer(8)]], device const SplashKvPage *index7 [[buffer(9)]],
                                   device float *scores [[buffer(10)]], device const SplashLaneRows *lanes [[buffer(11)]],
                           constant Hy4IndexerParams &p [[buffer(12)]],
                                   uint3 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  const auto seq = hy4Sequence(p.sequences[g.z], lanes, g.z, p.use_lane_rows != 0);
  if (g.y >= seq.rows) return;
  const uint block = g.x * HY4_INDEX_DECODE_GROUPS + sg, live = (seq.position + g.y) / kGroup;
  if (live <= HY4_INDEX_TOP || block >= live) return;
  const uint row = seq.row_begin + g.y;
  device const auto *table = SPLASH_LANE_BINDING(g.z, index0, index1, index2, index3, index4, index5, index6, index7);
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
  indexer_select_row<kSelectThreads, true>(scores + ulong(row) * p.score_stride, complete, complete / 32 + 1,
                                           mask + ulong(row) * p.mask_words, HY4_INDEX_TOP, scratch, tid, lane, sg);
}

} // namespace hy4_index
