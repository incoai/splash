#include "metal/abi/BlockIndexer.h"
#include "metal/abi/Hy4Indexer.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/target_rope.h"
#include "metal/kernels/common/verify_tree.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// Past top_blocks complete blocks, a row attends to the top_blocks that score highest and to its tail. A block's score
// is the sum over heads of relu(q_h . k_b) / sqrt(dimension), accumulated in fp32.

constant constexpr uint kDimension = BLOCK_INDEXER_DIMENSION;
constant constexpr uint kHeads = BLOCK_INDEXER_HEADS;
constant constexpr uint kBlock = BLOCK_INDEXER_BLOCK;
constant constexpr uint kPending = BLOCK_INDEXER_PENDING;
constant constexpr uint kPairs = SPLASH_TARGET_ROPE_PAIRS; // rotated pairs (i, i + kPairs)
constant constexpr uint kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
constant constexpr uint kPageBlocks = kPageTokens / kBlock;

inline bool indexer_lane(uint lane, uint lanes) {
  return lane < lanes;
}

// `offset` is in bytes, from the start of the lane's state.
inline device bfloat *indexer_pending(constant ulong *lanes, uint lane, uint sets, uint set, uint offset) {
  return reinterpret_cast<device bfloat *>(splash_lane_buffer<uchar>(lanes, lane, sets, set) + offset);
}

// `offset` is in bytes, the layer's index within each entry's plane.
inline device bfloat *indexer_block_key(device const SplashKvPage *index_table, uint offset, uint block) {
  const SplashKvPage entry = index_table[block / kPageBlocks];
  const uint index = splash_kv_page_index(entry);
  return reinterpret_cast<device bfloat *>(splash_kv_extent(entry, index) + offset) +
         (ulong(index) * kPageBlocks + block % kPageBlocks) * kDimension;
}

// One value per thread; the inverse RMS of all kDimension.
inline float indexer_rms_scale(float value, threadgroup float *scratch, uint lane, uint sg) {
  const float sum = simd_sum(value * value);
  if (lane == 0) scratch[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0; g < kDimension / 32; ++g) total += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return rsqrt(total / kDimension + kRmsEpsilon);
}

// Rotates only the first 2 * kPairs dimensions, as the attention does.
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

// One threadgroup per (row, head, sequence); head == kHeads stores the raw key instead.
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

// For dense steps, which need no queries.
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

// Stores the tokens' mean, normalized and rotated to the position of the block's first token.
inline void indexer_pool_store(float sum, BlockIndexerBlock block, device const float *key_norm,
                               device const float *inverse_frequencies, float rope_scale, device bfloat *out,
                               threadgroup float *scratch, threadgroup float *rotated, threadgroup float *cosine,
                               threadgroup float *sine, uint tid, uint lane, uint sg) {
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

// Tokens before the sequence's first row come from its pending keys.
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

// Only a row that ends a block pools it, along its own path; tokens before the anchor come from the lane's pending
// keys. In token order, as block_indexer_pool sums, so that both give the same key.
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
  // Each parent is one token before its child.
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

// The pool rounds the fp32 keys itself, so it waits for no other threadgroup.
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

// The keys of the block left open at `end`, zero from there on; rows[s] is the key row of the block's slot s.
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

// For a prompt sequence, whose retained rows the host knows.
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

// Writes the blocks each lane's accepted path completes, and the keys of the block it leaves open. A fold (fold_rows)
// writes only the keys left open after that many rows, and nothing for a shorter path.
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
  // By depth, the anchor's first.
  if (!p.fold_rows) {
    device const SplashKvPage *index_table = splash_lane_buffer<const SplashKvPage>(lanes, batch, sets, 2);
    uint depth = 0;
    for (uint rest = path; rest; rest &= rest - 1, ++depth)
      if ((anchor + depth) % kBlock == kBlock - 1)
        indexer_block_key(index_table, layer * p.index_layer_bytes, (anchor + depth) / kBlock)[tid] =
            block_keys[(first + ctz(rest)) * kDimension + tid];
  }
  // The rows of the path's tokens in the open block, by depth.
  const uint open = end / kBlock * kBlock;
  uint rows[kPending] = {};
  for (uint position = max(open, anchor); position < end; ++position)
    rows[position - open] = splash_path_row(path, position - anchor);
  const uint pending = p.pending_offset + layer * uint(kPending * kDimension * sizeof(bfloat));
  indexer_store_pending(keys + first * kDimension, rows, indexer_pending(lanes, batch, sets, 0, pending),
                        indexer_pending(lanes, batch, sets, 1, pending), anchor, end, tid);
}

// Prompt rows run in tiles of kPrefillScoreRows, and those left over in tiles of kScoreRows.
constant constexpr uint kScoreRows = BLOCK_INDEXER_SCORE_ROWS;
constant constexpr uint kPrefillHalfRows = BLOCK_INDEXER_PREFILL_ROWS / 2;
constant constexpr uint kPrefillScoreRows = BLOCK_INDEXER_PREFILL_ROWS;
constant constexpr uint kScoreBlocks = BLOCK_INDEXER_SCORE_BLOCKS;
constant constexpr uint kScoreThreads = BLOCK_INDEXER_SCORE_THREADS;
// 16-byte chunks of a head's or a key's row.
constant constexpr uint kScoreChunks = kDimension * sizeof(bfloat) / sizeof(uint4);
static_assert((kScoreBlocks * kScoreChunks) % kScoreThreads == 0, "whole 16-byte key chunks per thread");
static_assert(kScoreBlocks % kPageBlocks == 0, "a score step spans whole KV pages");
static_assert((kPageBlocks * kScoreChunks) % 32 == 0, "each simdgroup reads one KV page per key chunk pass");
static_assert(kPrefillHalfRows * 2 == kPrefillScoreRows, "prefill tile runs two 32-row halves");

// The queries stay in device memory.
struct IndexerPrefillScoreTile {
  alignas(16) bfloat k[kScoreBlocks * kDimension];
  alignas(16) float products[kPrefillHalfRows * kHeads * kScoreBlocks];
};

// For tiles that stage their queries. `products` may overwrite `k` only once the MPP product has read it.
template <uint Rows> struct IndexerStagedScoreTile {
  alignas(16) bfloat q[Rows * kHeads * kDimension];
  union {
    alignas(16) bfloat k[kScoreBlocks * kDimension];
    alignas(16) float products[Rows * kHeads * kScoreBlocks];
  };
};

template <uint Rows>
inline void indexer_load_queries(threadgroup bfloat *dst, device const bfloat *queries, uint rows, uint tid) {
  device const uint4 *source = reinterpret_cast<device const uint4 *>(queries);
  for (uint chunk = tid; chunk < Rows * kHeads * kScoreChunks; chunk += kScoreThreads)
    reinterpret_cast<threadgroup uint4 *>(dst)[chunk] =
        chunk / (kHeads * kScoreChunks) < rows ? source[chunk] : uint4(0);
}

// Every simdgroup reads from a single page, so it needs only one index_table entry.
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

// Fills products[(row * kHeads + head) * kScoreBlocks + key]. Aliased: `products` shares memory with `tile_k`, so a
// barrier must separate the read from the store.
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
  if (block0 + b + 4 <= limit) {
    *reinterpret_cast<device float4 *>(dst) = acc;
  } else {
    dst[0] = acc.x;
    if (block0 + b + 1 < limit) dst[1] = acc.y;
    if (block0 + b + 2 < limit) dst[2] = acc.z;
    if (block0 + b + 3 < limit) dst[3] = acc.w;
  }
}

inline float indexer_tile_score(threadgroup const float *products, uint row, uint key) {
  float score = 0.0f;
  for (uint h = 0; h < kHeads; ++h) score += max(products[(row * kHeads + h) * kScoreBlocks + key], 0.0f);
  return score / sqrt(float(kDimension));
}

// Each block is scored from the block key of the path's row that ends it. The tile's keys must be the lane's block
// keys.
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

// The group's share [x, y) of the steps; empty past them.
inline uint2 indexer_step_run(uint steps, uint group, uint groups) {
  const uint per = (steps + groups - 1) / groups;
  return uint2(min(steps, group * per), min(steps, group * per + per));
}

// Unless Aliased, the next step's keys overwrite nothing still read.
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
  // The last row completes the most blocks: if it attends to all of them, so does every row of the tile.
  const uint complete = (p.first_position + p.row_offset + row0 + kPrefillScoreRows) / kBlock;
  const uint2 run = indexer_step_run((complete + kScoreBlocks - 1) / kScoreBlocks, group.x, groups.x);
  if (complete <= p.top_blocks || run.x == run.y) return;
  indexer_score_steps<kPrefillHalfRows, kPrefillScoreRows / kPrefillHalfRows, false>(
      queries + (ulong(p.row_offset) + row0) * kHeads * kDimension, tile.k, tile.products, index_table,
      p.index_offset, scores, row0, kPrefillScoreRows, p.score_stride, run, complete, tid);
}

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

// Codes block b's key at b and head h of row r at score_stride + r * kHeads + h; `limits` bound a group's keys.
kernel void block_indexer_code(
    device const bfloat *queries [[buffer(0)]], device const SplashKvPage *index_table [[buffer(1)]],
    device char4 *codes [[buffer(2)]], device float *scales [[buffer(3)]], device float2 *limits [[buffer(4)]],
    constant BlockIndexerSequenceParams &p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],
    uint groups [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Simdgroups = kScoreThreads / 32;
  threadgroup float2 largest[Simdgroups];
  const uint blocks = (p.first_position + p.rows) / kBlock, entries = blocks + p.rows * kHeads;
  const uint2 run = indexer_step_run((entries + Simdgroups - 1) / Simdgroups, group, groups);
  float2 limit = 0.0f;
  for (uint at = run.x * Simdgroups + sg; at < min(run.y * Simdgroups, entries); at += Simdgroups) {
    const bool own = at < blocks;
    device const bfloat *values =
        own ? indexer_block_key(index_table, p.index_offset, at) : queries + ulong(at - blocks) * kDimension;
    const float4 x = float4(reinterpret_cast<device const bfloat4 *>(values)[lane]), size = fabs(x);
    const Int8Block block = int8_activation_block(simd_max(max(max(size.x, size.y), max(size.z, size.w))));
    const uint to = own ? at : p.score_stride + at - blocks;
    codes[ulong(to) * (kDimension / 4) + lane] = char4(int8_activation_code(x, block.inverse));
    if (lane == 0) scales[to] = block.scale;
    if (own) limit = max(limit, float2(block.scale, simd_sum(dot(x, x))));
  }
  if (lane == 0) largest[sg] = limit;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg > 0) return;
  limit = simd_max(lane < Simdgroups ? largest[lane] : 0.0f);
  if (lane == 0) limits[group] = limit;
}

inline float2 indexer_limits(device const float2 *limits, uint lane) {
  float2 limit = 0.0f;
  for (uint i = lane; i < BLOCK_INDEXER_CODE_GROUPS; i += 32) limit = max(limit, limits[i]);
  return simd_max(limit);
}
// Over this, a row's scores by the codes are at most 127 * 127 * 128 / 64 whatever the norms' weights: fp16 holds them.
inline float indexer_code_unit(float2 limit, float4 scales) {
  return max(64.0f * limit.x * dot(scales, 1.0f), FLT_MIN);
}

kernel void block_indexer_score_codes(
    device int8_t *codes [[buffer(0)]], device const float *scales [[buffer(1)]],
    device const float2 *limits [[buffer(2)]], device half *scores [[buffer(3)]],
    constant BlockIndexerSequenceParams &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr ushort R = kPrefillScoreRows / 4, N = kScoreBlocks, D = kDimension, Runs = N / MatmulLaneQuads::Stride;
  constexpr auto descriptor = matmul2d_descriptor(R, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroup> product;
  const uint row0 = (group.y * 4 + sg % 4) * R;
  if (row0 >= p.rows) return;
  const uint complete = (p.first_position + p.row_offset + min(row0 + R, p.rows)) / kBlock;
  if (complete <= p.top_blocks) return;
  const uint head0 = p.score_stride + (p.row_offset + row0) * kHeads;
  const ushort2 at = MatmulLaneQuads::at(lane);
  const float2 limit = indexer_limits(limits, lane);
  float4 heads[2];
#pragma unroll
  for (ushort r = 0; r < 2; ++r) {
    heads[r] = *reinterpret_cast<device const float4 *>(scales + head0 + (at.y + 8 * r) * kHeads);
    heads[r] /= indexer_code_unit(limit, heads[r]);
  }
  const uint2 run = indexer_step_run((complete + 2 * N - 1) / (2 * N), group.x, groups.x);
  for (uint block0 = (run.x * 2 + sg / 4) * N; block0 < min(run.y * 2 * N, complete); block0 += 2 * N) {
    // In registers, as four products take them.
    auto keys = product.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    keys.load(tensor(codes + ulong(block0) * D, extents<int, D, N>(), array<int, 2>{1, D}));
    float4 sums[2][Runs] = {};
#pragma clang loop unroll(disable)
    for (ushort h = 0; h < kHeads; ++h) {
      auto queries = tensor(codes + ulong(head0 + h) * D, extents<int, D, R>(), array<int, 2>{1, int(kHeads * D)});
      auto dots = product.template get_destination_cooperative_tensor<decltype(queries), decltype(keys), int>();
      product.run(queries, keys, dots);
#pragma unroll
      for (ushort e = 0; e < 2 * Runs; ++e) {
        const ushort r = e / Runs, j = e % Runs, i = MatmulLaneQuads::element(r, j, Runs);
        sums[r][j] = fma(max(float4(dots[i], dots[i + 1], dots[i + 2], dots[i + 3]), 0.0f), heads[r][h], sums[r][j]);
      }
    }
#pragma unroll
    for (ushort e = 0; e < 2 * Runs; ++e) {
      const ushort r = e / Runs, j = e % Runs;
      const uint b = block0 + at.x + MatmulLaneQuads::Stride * j;
      *reinterpret_cast<device half4 *>(scores + ulong(row0 + at.y + 8 * r) * p.score_stride + b) =
          half4(sums[r][j] * *reinterpret_cast<device const float4 *>(scales + b));
    }
  }
}

// The grid's last threadgroup scores the blocks that the rows' own paths complete; the others score the index's
// blocks before the anchor.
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

// A radix select finds the top_blocks-th highest score; of equal scores the earliest blocks win. It reads only the bits
// below the sign, so that a -0 or a NaN stays inside the histogram.
constant constexpr uint kSelectBits = 12;
constant constexpr uint kSelectThreads = BLOCK_INDEXER_SELECT_THREADS;
// The largest multiple of 128 that keeps the scratch within a threadgroup's 32 KiB of memory.
constant constexpr uint kCandidates = 1920;

// The exclusive prefix sum of the simdgroups' counts.
template <uint Threads>
inline uint indexer_offset(threadgroup const uint *counts, uint lane, uint sg) {
  static_assert(Threads <= 1024 && Threads % 32 == 0);
  const uint n = lane < Threads / 32 ? counts[lane] : 0u;
  return simd_shuffle(simd_prefix_exclusive_sum(n), ushort(sg));
}

// The bin that holds a pass's threshold. The sharded select also keeps one in each row's scratch.
struct IndexerThreshold {
  uint bin;
  uint wanted; // how many of the bin's values are wanted
  uint all;    // whether those are all of them
  uint count;  // how many values the bin holds
};

// `candidates` are uint2(score, block) of the first pass's threshold bin.
struct IndexerSelectScratch {
  atomic_uint histogram[1u << kSelectBits];
  uint2 candidates[kCandidates];
  atomic_uint candidate_count;
  uint simd_counts[kSelectThreads / 32];
  IndexerThreshold threshold;
};
static_assert(sizeof(IndexerSelectScratch) <= 32768, "a select's scratch fits a threadgroup's threadgroup memory");

// Leaves the threshold apart from the histogram, which the next pass clears.
template <uint Threads, uint Bits = kSelectBits>
inline void indexer_threshold(threadgroup IndexerSelectScratch &x, uint bins, uint wanted, uint tid, uint lane,
                              uint sg) {
  constexpr uint kRun = (1u << Bits) < Threads ? 1u : (1u << Bits) / Threads;
  static_assert(kRun == 1 || (1u << Bits) % Threads == 0, "the threads share the bins out evenly");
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

// A key is a score's bits or, with Ties, 0x7fffffff less the block, so that the earliest of equal scores wins.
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
    indexer_threshold<Threads, kBits>(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold.bin << shift;
    prefix_mask |= (bins - 1) << shift;
    wanted = x.threshold.wanted;
    all = x.threshold.all != 0;
  }
}

// The row's other bits must have been written.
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

inline uint indexer_bits(device const float *scores, uint b) { return as_type<uint>(scores[b]); }
template <class Score> inline uint indexer_bits(Score score, uint b) { return score(b); }

// The bits of mask word `w` that name one of the first `blocks` blocks.
inline uint indexer_word_bits(uint blocks, uint w) {
  const uint first = w * 32;
  return first >= blocks ? 0u : (blocks - first >= 32 ? ~0u : (1u << (blocks - first)) - 1u);
}

// `s` holds the scores of the row's `complete` blocks, or gives the bits of each.
template <uint Threads, class Scores>
inline void indexer_select_row(Scores s, uint complete, uint words, device uint *bits, uint top_blocks,
                               threadgroup IndexerSelectScratch &x, uint tid, uint lane, uint sg) {
  constexpr uint kBins = 1u << kSelectBits;
  constexpr uint kSimdgroups = Threads / 32;
  if (complete <= top_blocks) {
    // Blocks 0..complete, the tail included; later bits stay clear.
    for (uint w = tid; w < words; w += Threads) bits[w] = indexer_word_bits(complete + 1, w);
    return;
  }
  for (uint i = tid; i < kBins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr uint kShift0 = 31 - kSelectBits;
  for (uint b = tid; b < complete; b += Threads)
    atomic_fetch_add_explicit(&x.histogram[(indexer_bits(s, b) >> kShift0) & (kBins - 1)], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  indexer_threshold<Threads>(x, kBins, top_blocks, tid, lane, sg);
  const IndexerThreshold threshold = x.threshold;
  const uint bin0 = threshold.bin;
  uint prefix = bin0 << kShift0;
  uint prefix_mask = (kBins - 1) << kShift0;
  uint wanted = threshold.wanted;
  bool all = threshold.all != 0;
  // The first bin fits: write the bitmap in one read, and gather that bin's scores for the later passes.
  if (all || threshold.count <= kCandidates) {
    if (!all && tid == 0) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint per = (words + kSimdgroups - 1) / kSimdgroups;
    const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      const uint v = b < complete ? indexer_bits(s, b) : 0u;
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
  for (int high = 30 - int(kSelectBits); high >= 0 && !all; high -= int(kSelectBits)) {
    const uint width = min(kSelectBits, uint(high) + 1), shift = uint(high) + 1 - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < bins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < complete; b += Threads) {
      const uint v = indexer_bits(s, b);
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
  // Unless every score equal to the threshold is taken, count them first, so that the earliest are.
  const uint per = (words + kSimdgroups - 1) / kSimdgroups;
  const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
  uint before = 0;
  if (!all) {
    uint equal = 0;
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      equal += b < complete && (indexer_bits(s, b) & prefix_mask) == prefix ? 1u : 0u;
    }
    equal = simd_sum(equal);
    if (lane == 0) x.simd_counts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    before = indexer_offset<Threads>(x.simd_counts, lane, sg);
  }
  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32 + lane;
    const uint v = b < complete ? indexer_bits(s, b) & prefix_mask : 0u;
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

// Keys in the order of Hy4's scores, which may be negative: -0 as +0.
inline uint hy4_index_order(float score) {
  const uint bits = as_type<uint>(score);
  if ((bits & 0x7fffffffu) == 0) return 0x80000000u;
  return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

// indexer_select_row over all 32 bits of hy4_index_order's keys; takes no infinite or NaN score.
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

// Ranks blocks by the codes' scores and, where four deviations of their error reach the threshold, by bf16 ones.
kernel void block_indexer_select_codes(
    device const half *scores [[buffer(0)]], device uint *mask [[buffer(1)]], device bfloat *queries [[buffer(2)]],
    device const SplashKvPage *index_table [[buffer(3)]], device const float *scales [[buffer(4)]],
    device const float2 *limits [[buffer(5)]], constant BlockIndexerSequenceParams &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Threads = BLOCK_INDEXER_SELECT_CODES_THREADS, Simdgroups = Threads / 32;
  constexpr uint Bits = 11, Bins = 1u << Bits, Shift = 15 - Bits, NearBits = 24;
  threadgroup IndexerSelectScratch x;
  threadgroup atomic_uint certain;
  if (row >= p.rows) return;
  const uint at = p.row_offset + row, complete = (p.first_position + at + 1) / kBlock;
  const uint words = min(p.mask_words, (complete + BLOCK_INDEXER_TILE_SLACK) / 32 + 1);
  device uint *bits = mask + ulong(at) * p.mask_words;
  device const half *s = scores + ulong(row) * p.score_stride;
  device const bfloat4 *heads = reinterpret_cast<device const bfloat4 *>(queries + ulong(at) * kHeads * kDimension);
  const auto key = [&](uint b) {
    return reinterpret_cast<device const bfloat4 *>(indexer_block_key(index_table, p.index_offset, b));
  };
  if (complete <= p.top_blocks)
    return indexer_select_row<Threads>([](uint) { return 0u; }, complete, words, bits, p.top_blocks, x, tid, lane, sg);
  for (uint i = tid; i < Bins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
  if (tid == 0) {
    atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
    atomic_store_explicit(&certain, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid * 4; b < complete; b += Threads * 4) {
    const ushort4 bin = *reinterpret_cast<device const ushort4 *>(s + b) >> Shift & ushort(Bins - 1);
#pragma unroll
    for (uint i = 0; i < 4; ++i)
      if (b + i < complete) atomic_fetch_add_explicit(&x.histogram[bin[i]], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  indexer_threshold<Threads, Bits>(x, Bins, p.top_blocks, tid, lane, sg);
  float length = 0.0f;
#pragma unroll
  for (uint h = 0; h < kHeads; ++h) {
    const float4 q = float4(heads[h * (kDimension / 4) + lane]);
    length += dot(q, q);
  }
  const float4 scale = *reinterpret_cast<device const float4 *>(scales + p.score_stride + at * kHeads);
  const float2 limit = indexer_limits(limits, lane);
  const float unit = indexer_code_unit(limit, scale);
  const float near = 4.0f * sqrt((limit.x * limit.x * simd_sum(length) + limit.y * dot(scale, scale)) / 12.0f) / unit;
  const float least = float(as_type<half>(ushort(x.threshold.bin << Shift))) * (1.0f - 0x1p-10f) - near;
  const float most = float(as_type<half>(ushort((x.threshold.bin + 1) << Shift))) * (1.0f + 0x1p-10f) + near;
  const uint per = (words + Simdgroups - 1) / Simdgroups;
  uint above = 0;
  for (uint w = sg * per; w < min(sg * per + per, words); ++w) {
    const uint b = w * 32 + lane;
    const float v = b < complete ? float(s[b]) : -1.0f;
    uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(v > most)));
    above += popcount(word);
    if (w == complete / 32) word |= 1u << (complete % 32);
    if (lane == 0) bits[w] = word;
    if (b >= complete || v < least || v > most) continue;
    const uint to = atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed);
    if (to < kCandidates) x.candidates[to].y = b;
  }
  if (lane == 0) atomic_fetch_add_explicit(&certain, above, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint count = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);
  if (count > kCandidates) {
    const auto score = [&](uint b) {
      const float v = float(s[b]);
      if (v > most || v < least) return v > most ? as_type<uint>(FLT_MAX) : 0u;
      float4 dots = 0.0f;
      for (uint i = 0; i < kHeads * (kDimension / 4); ++i)
        dots[i / (kDimension / 4)] += dot(float4(heads[i]), float4(key(b)[i % (kDimension / 4)]));
      return as_type<uint>(dot(max(dots, 0.0f), 1.0f));
    };
    return indexer_select_row<Threads>(score, complete, words, bits, p.top_blocks, x, tid, lane, sg);
  }
  // The product takes the heads of two rows, of which this row is the last but in the first row's.
  constexpr ushort M = 2 * kHeads, N = 16, Slice = 32;
  constexpr auto descriptor =
      matmul2d_descriptor(M, N, Slice, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> product;
  const ushort2 to = MatmulLaneQuads::at(ushort(lane));
  const uint before = min(at, 1u);
  const auto two_rows = [&](ushort slice) {
    return tensor(queries + ulong(at - before) * kHeads * kDimension + slice * Slice, extents<int, Slice, M>(),
                  array<int, 2>{1, int(kDimension)});
  };
  // 24 bits between these bounds are finer than the near scores' own fp32 steps.
  const float bound = (least - near) * unit, stretch = float(1u << NearBits) / ((most + near) * unit - bound);
  for (uint first = sg * N; first < count; first += Simdgroups * N) {
    device const bfloat4 *const k[2] = {key(x.candidates[min(first + to.y, count - 1)].y),
                                        key(x.candidates[min(first + to.y + 8, count - 1)].y)};
    auto keys = product.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto dots = product.template get_destination_cooperative_tensor<decltype(two_rows(0)), decltype(keys), float>();
#pragma unroll
    for (ushort i = 0; i < 4; ++i) dots[i] = 0.0f;
#pragma clang loop unroll(disable)
    for (ushort slice = 0; slice < kDimension / Slice; ++slice) {
#pragma unroll
      for (ushort e = 0; e < 16; ++e) keys[e] = k[e / 4 % 2][slice * (Slice / 4) + e / 8 * 4 + to.x / 4][e % 4];
      auto left = two_rows(slice);
      product.run(left, keys, dots);
    }
    float4 sum = max(float4(dots[0], dots[1], dots[2], dots[3]), 0.0f);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 4);
    const uint4 place = uint4(clamp((sum - bound) * stretch, 0.0f, float((1u << NearBits) - 1)));
#pragma unroll
    for (ushort i = 0; i < 4; ++i)
      if (to.y == before * kHeads && first + to.x + i < count) x.candidates[first + to.x + i].x = place[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  indexer_select_candidates<Threads>(x.candidates, count, NearBits - 1, 0u, 0u,
                                     p.top_blocks - atomic_load_explicit(&certain, memory_order_relaxed), bits, x, tid,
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

// A sharded selection's dispatches run in the order hist, thresh, gather, select_tree. Each shard takes a slice of a
// row's scores.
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
  const auto count = [&](uint v) {
    if (v == 0u) ++zeros;
    else atomic_fetch_add_explicit(&hist[replica][(v >> kShardShift) & (kShardBins - 1)], 1u, memory_order_relaxed);
  };
  const uint quads = (b1 - b0) / 4, tail = b0 + quads * 4 + tid;
  device const uint4 *s4 = reinterpret_cast<device const uint4 *>(s + b0);
  for (uint q = tid; q < quads; q += kShardThreads) {
    const uint4 vals = s4[q];
#pragma unroll
    for (uint c = 0; c < 4; ++c) count(vals[c]);
  }
  if (tail < b1) count(as_type<uint>(s[tail]));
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

// Once for all gather shards; also clears the candidate count.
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

// Leaves the threshold bin's blocks to select_tree, for which it gathers their scores. With more than kShardMaxCands of
// them it writes nothing, and select_tree selects the row alone.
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
    for (uint w = w0 + tid; w < w1; w += kShardThreads) bits[w] = indexer_word_bits(complete + 1, w);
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

// From the anchor's block on, a verify row's bitmap names the blocks of K/V slots that hold its path's attended rows,
// which it also writes as its row mask.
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
    // Unless too many scores fell in the threshold bin, the gather has written the bitmap but for that bin.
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

// Hy4's indexer over QSA's index plane, its keys and pending rows in fp16.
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
