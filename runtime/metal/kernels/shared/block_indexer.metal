#include "metal/abi/BlockIndexer.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/radix_select.h"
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

constant constexpr uint kSelectThreads = BLOCK_INDEXER_SELECT_THREADS;

kernel void block_indexer_select(device const float *scores [[buffer(0)]],
                                 device uint *mask [[buffer(1)]],
                                 constant BlockIndexerSequenceParams &p [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup RadixSelectScratch scratch;
  if (row >= p.rows) return;
  const uint complete = (p.first_position + p.row_offset + row + 1) / kBlock;
  radix_select_row<kSelectThreads>(scores + ulong(row) * p.score_stride, complete,
                                   min(p.mask_words, (complete + BLOCK_INDEXER_TILE_SLACK) / 32 + 1),
                                   mask + (ulong(p.row_offset) + row) * p.mask_words, p.top_blocks, scratch, tid, lane,
                                   sg);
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
  threadgroup RadixSelectScratch x;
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
    return radix_select_row<Threads>([](uint) { return 0u; }, complete, words, bits, p.top_blocks, x, tid, lane, sg);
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
  radix_threshold<Threads, Bits>(x, Bins, p.top_blocks, tid, lane, sg);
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
    if (to < kRadixCandidates) x.candidates[to].y = b;
  }
  if (lane == 0) atomic_fetch_add_explicit(&certain, above, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint count = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);
  if (count > kRadixCandidates) {
    const auto score = [&](uint b) {
      const float v = float(s[b]);
      if (v > most || v < least) return v > most ? as_type<uint>(FLT_MAX) : 0u;
      float4 dots = 0.0f;
      for (uint i = 0; i < kHeads * (kDimension / 4); ++i)
        dots[i / (kDimension / 4)] += dot(float4(heads[i]), float4(key(b)[i % (kDimension / 4)]));
      return as_type<uint>(dot(max(dots, 0.0f), 1.0f));
    };
    return radix_select_row<Threads>(score, complete, words, bits, p.top_blocks, x, tid, lane, sg);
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
  radix_select_candidates<Threads>(x.candidates, count, NearBits - 1, 0u, 0u,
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
  uint above = inclusive - local + radix_offset<kShardThreads>(simd_counts, lane, sg);
  if (above < p.top_blocks && above + local >= p.top_blocks) {
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= p.top_blocks) {
        const uint wanted = p.top_blocks - above;
        *reinterpret_cast<device RadixThreshold *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET) =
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
    for (uint w = w0 + tid; w < w1; w += kShardThreads) bits[w] = radix_word_bits(complete + 1, w);
    return;
  }
  device uchar *row_scratch = indexer_select_row_scratch(scratch, row);
  const RadixThreshold threshold =
      *reinterpret_cast<device const RadixThreshold *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET);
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
template <uint Threads>
inline void indexer_select_tree(device const float *scores, device const SplashTreeRow *tree,
                                device const SplashLaneRows *lane_rows, device uint *mask, device uint *row_masks,
                                device uchar *select_scratch, constant BlockIndexerTreeParams &p,
                                threadgroup RadixSelectScratch &scratch, uint2 group, uint tid, uint lane, uint sg) {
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
      const RadixThreshold threshold =
          *reinterpret_cast<device const RadixThreshold *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET);
      if (threshold.all) {
        done = true;
      } else if (threshold.count <= kShardMaxCands) {
        device atomic_uint *count =
            reinterpret_cast<device atomic_uint *>(row_scratch + BLOCK_INDEXER_SELECT_COUNT_OFFSET);
        radix_select_candidates<kShardThreads>(
            reinterpret_cast<device const uint2 *>(row_scratch + BLOCK_INDEXER_SELECT_CANDS_OFFSET),
            atomic_load_explicit(count, memory_order_relaxed), int(kShardShift) - 1, threshold.bin << kShardShift,
            (kShardBins - 1) << kShardShift, threshold.wanted, bits, scratch, tid, lane, sg);
        done = true;
      }
    }
    if (!done)
      radix_select_row<kShardThreads>(scores + ulong(row) * p.score_stride, complete, words, bits, p.top_blocks,
                                      scratch, tid, lane, sg);
  } else {
    radix_select_row<Threads>(scores + ulong(row) * p.score_stride, complete, words, bits, p.top_blocks,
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
  threadgroup RadixSelectScratch scratch;
  indexer_select_tree<kSelectThreads>(scores, tree, lane_rows, mask, row_masks, select_scratch, p, scratch, group, tid,
                                      lane, sg);
}
// ============================================================================
// Level-2 Hierarchical Super-Box QSA Index (B=64 blocks = 256 tokens = 8 pages)
// ============================================================================

constant constexpr uint kSboxBlocks = BLOCK_INDEXER_SBOX_BLOCKS;
constant constexpr uint kSboxSelectThreads = BLOCK_INDEXER_SBOX_SELECT_THREADS;
constant constexpr uint kSboxBits = 10u;
constant constexpr uint kSboxBins = 1u << kSboxBits;
constant constexpr uint kSboxMaxWords = 512u; // 512 * 32 = 16,384 super-boxes (4M tokens)

static_assert(kSboxBlocks == 2u * kScoreBlocks, "a super-box spans two fine score tiles");
static_assert(SPLASH_MAXIMUM_CONTEXT_TOKENS / (kBlock * kSboxBlocks) <= kSboxMaxWords * 32u,
              "selected_bits covers the maximum context");

// Builds outward-rounded int8 [lo, hi] + float32 scale super-boxes for new complete groups of 64 blocks.
kernel void block_indexer_build_sbox(constant BlockIndexerBuildSboxParams &p [[buffer(0)]],
                                     constant ulong *lanes [[buffer(1)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  const uint layer = group.y, batch = group.z;
  if (!indexer_lane(batch, p.lanes)) return;
  const uint sbox = p.start_sbox[batch] + group.x;
  if (sbox >= p.end_sbox[batch]) return;
  device const SplashKvPage *index_table = splash_lane_buffer<const SplashKvPage>(lanes, batch, 2, 0);
  device BlockIndexerSuperBox *sboxes = splash_lane_buffer<BlockIndexerSuperBox>(lanes, batch, 2, 1);
  const uint index_offset = layer * p.index_layer_bytes;
  const uint first_block = sbox * kSboxBlocks;
  float lo = float(indexer_block_key(index_table, index_offset, first_block)[tid]);
  float hi = lo;
  for (uint j = 1; j < kSboxBlocks; ++j) {
    const float v = float(indexer_block_key(index_table, index_offset, first_block + j)[tid]);
    lo = min(lo, v);
    hi = max(hi, v);
  }
  const float local_amax = simd_max(max(fabs(lo), fabs(hi)));
  if (lane == 0) scratch[sg] = local_amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = 0.0f;
  for (uint g = 0; g < kDimension / 32; ++g) amax = max(amax, scratch[g]);
  float scale = max(amax / 127.0f, 1e-30f);
  if (127.0f * scale < amax) scale = as_type<float>(as_type<uint>(scale) + 1u);
  int qlo = clamp(int(floor(lo / scale)), -127, 127);
  int qhi = clamp(int(ceil(hi / scale)), -127, 127);
  if (float(qlo) * scale > lo && qlo > -127) --qlo;
  if (float(qhi) * scale < hi && qhi < 127) ++qhi;
  device BlockIndexerSuperBox *dst = sboxes + ulong(layer) * p.sbox_layer_stride + sbox;
  dst->lo[tid] = int8_t(qlo);
  dst->hi[tid] = int8_t(qhi);
  if (tid == 0) {
    dst->scale = scale;
    dst->pad[0] = 0u;
    dst->pad[1] = 0u;
    dst->pad[2] = 0u;
  }
}

// Scores every super-box using the max over all verify rows of the sound UB and midpoint ReLU sums.
// Writes UB scores at [0, n_sboxes) and midpoint scores at [n_sboxes, 2 * n_sboxes) in row 0's score slice.
kernel void block_indexer_score_sbox_tree(device const bfloat *queries [[buffer(0)]],
                                          device const SplashLaneRows *lane_rows [[buffer(1)]],
                                          device float *scores [[buffer(2)]],
                                          constant BlockIndexerSboxTreeParams &p [[buffer(3)]],
                                          constant ulong *lanes [[buffer(4)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint3 groups [[threadgroups_per_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kSimdgroups = kScoreThreads / 32u;
  constexpr uint kVecChunks = kDimension / 4u; // 32 float4 lanes
  threadgroup bfloat4 q_tg[SPLASH_TARGET_VERIFY_ROWS * kHeads * kVecChunks];
  threadgroup float q_l2[SPLASH_TARGET_VERIFY_ROWS * kHeads];
  const uint batch = group.z;
  if (!indexer_lane(batch, p.tree.lanes)) return;
  const SplashLaneRows lr = lane_rows[batch];
  if (!lr.rows) return;
  const uint history = p.tree.first_position[batch] / kBlock;
  if (history <= p.sbox_threshold) return;
  const uint n_sboxes = history / kSboxBlocks;
  if (!n_sboxes) return;
  const uint rows = min(uint(SPLASH_TARGET_VERIFY_ROWS), lr.rows);
  device const bfloat4 *q_src = reinterpret_cast<device const bfloat4 *>(queries + ulong(lr.first) * kHeads * kDimension);
  for (uint i = tid; i < rows * kHeads * kVecChunks; i += kScoreThreads) q_tg[i] = q_src[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint rh = sg; rh < rows * kHeads; rh += kSimdgroups) {
    const float4 qv = float4(q_tg[rh * kVecChunks + lane]);
    const float norm = sqrt(simd_sum(dot(qv, qv)));
    if (lane == 0) q_l2[rh] = norm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const BlockIndexerSuperBox *sboxes =
      splash_lane_buffer<const BlockIndexerSuperBox>(lanes, batch) + p.sbox_layer_offset;
  device float *ub_out = scores + ulong(lr.first) * p.tree.score_stride;
  device float *mid_out = ub_out + n_sboxes;
  constexpr float c_d = float(kDimension + 4u) * (1.0f / 4194304.0f); // (D + 4) * 2^-22
  const float inv_sqrt_d = rsqrt(float(kDimension));
  const uint stride = groups.x * kSimdgroups;
  for (uint s = group.x * kSimdgroups + sg; s < n_sboxes; s += stride) {
    device const BlockIndexerSuperBox &sb = sboxes[s];
    const float4 lo4 = float4(reinterpret_cast<device const char4 *>(sb.lo)[lane]);
    const float4 hi4 = float4(reinterpret_cast<device const char4 *>(sb.hi)[lane]);
    const float4 mid4 = 0.5f * (lo4 + hi4);
    const float4 abs4 = max(fabs(lo4), fabs(hi4));
    const float scale = sb.scale;
    const float k_l2 = sqrt(simd_sum(dot(abs4, abs4))) * scale;
    float max_ub = 0.0f;
    float max_mid = 0.0f;
    for (uint r = 0; r < rows; ++r) {
      float ub_sum = 0.0f;
      float mid_sum = 0.0f;
      for (uint h = 0; h < kHeads; ++h) {
        const uint rh = r * kHeads + h;
        const float4 qv = float4(q_tg[rh * kVecChunks + lane]);
        const float ub_part = simd_sum(dot(max(qv, 0.0f), hi4) + dot(min(qv, 0.0f), lo4));
        const float mid_part = simd_sum(dot(qv, mid4));
        const float ub_dot = ub_part * scale + c_d * q_l2[rh] * k_l2;
        const float mid_dot = mid_part * scale;
        ub_sum += max(ub_dot, 0.0f);
        mid_sum += max(mid_dot, 0.0f);
      }
      max_ub = max(max_ub, ub_sum);
      max_mid = max(max_mid, mid_sum);
    }
    if (lane == 0) {
      ub_out[s] = max_ub * inv_sqrt_d;
      mid_out[s] = max_mid * inv_sqrt_d;
    }
  }
}

struct IndexerSboxSelectScratch {
  atomic_uint histogram[kSboxBins];
  uint selected_bits[kSboxMaxWords];
  uint simd_counts[kSboxSelectThreads / 32u];
  uint threshold_bin;
  uint threshold_wanted;
  uint threshold_all;
};
static_assert(sizeof(IndexerSboxSelectScratch) <= 32768u, "sbox select scratch fits threadgroup memory");

inline void indexer_sbox_mark_top(device const float *s, uint n, uint k, threadgroup IndexerSboxSelectScratch &x,
                                  uint tid, uint lane, uint sg) {
  if (!k || !n) return;
  if (k >= n) {
    const uint full = n / 32u;
    for (uint w = tid; w < full; w += kSboxSelectThreads) x.selected_bits[w] = ~0u;
    if (tid == full && (n % 32u)) x.selected_bits[full] |= (1u << (n % 32u)) - 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }
  uint prefix = 0u, prefix_mask = 0u, wanted = k;
  bool all = false;
  for (int high = 30; high >= 0 && !all; high -= int(kSboxBits)) {
    const uint width = min(kSboxBits, uint(high) + 1u);
    const uint shift = uint(high) + 1u - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < bins; i += kSboxSelectThreads)
      atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += kSboxSelectThreads) {
      const uint v = as_type<uint>(s[i]);
      if ((v & prefix_mask) == prefix)
        atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint kRun = kSboxBins / kSboxSelectThreads;
    uint run[kRun];
    uint local = 0u;
    for (uint j = 0; j < kRun; ++j) {
      const uint below = tid * kRun + j;
      run[j] = below < bins ? atomic_load_explicit(&x.histogram[bins - 1u - below], memory_order_relaxed) : 0u;
      local += run[j];
    }
    const uint inclusive = simd_prefix_inclusive_sum(local);
    if (lane == 31u) x.simd_counts[sg] = inclusive;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint above = inclusive - local + radix_offset<kSboxSelectThreads>(x.simd_counts, lane, sg);
    if (above < wanted && above + local >= wanted)
      for (uint j = 0; j < kRun; ++j) {
        if (above + run[j] >= wanted) {
          x.threshold_bin = bins - 1u - (tid * kRun + j);
          x.threshold_wanted = wanted - above;
          x.threshold_all = run[j] == wanted - above ? 1u : 0u;
          break;
        }
        above += run[j];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= x.threshold_bin << shift;
    prefix_mask |= (bins - 1u) << shift;
    wanted = x.threshold_wanted;
    all = x.threshold_all != 0u;
  }
  constexpr uint kSimdgroups = kSboxSelectThreads / 32u;
  const uint words = (n + 31u) / 32u;
  const uint per = (words + kSimdgroups - 1u) / kSimdgroups;
  const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
  uint before = 0u;
  if (!all) {
    uint equal = 0u;
    for (uint w = w0; w < w1; ++w) {
      const uint i = w * 32u + lane;
      equal += i < n && (as_type<uint>(s[i]) & prefix_mask) == prefix ? 1u : 0u;
    }
    equal = simd_sum(equal);
    if (lane == 0u) x.simd_counts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    before = radix_offset<kSboxSelectThreads>(x.simd_counts, lane, sg);
  }
  for (uint w = w0; w < w1; ++w) {
    const uint i = w * 32u + lane;
    const uint v = i < n ? as_type<uint>(s[i]) & prefix_mask : 0u;
    const bool eq = i < n && v == prefix;
    const uint eqs = uint(static_cast<simd_vote::vote_t>(simd_ballot(eq)));
    const bool take =
        (i < n && v > prefix) || (eq && (all || before + popcount(eqs & ((1u << lane) - 1u)) < wanted));
    const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (lane == 0u && word) x.selected_bits[w] |= word;
    before += popcount(eqs);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Unions top UB, top midpoint, sink, and local super-boxes into a sorted compact list [count, id_0, id_1, ...].
kernel void block_indexer_select_sbox_tree(device const float *scores [[buffer(0)]],
                                           device const SplashLaneRows *lane_rows [[buffer(1)]],
                                           device uint *selected_sboxes [[buffer(2)]],
                                           constant BlockIndexerSboxTreeParams &p [[buffer(3)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerSboxSelectScratch x;
  const uint batch = group.y;
  if (!indexer_lane(batch, p.tree.lanes)) return;
  const SplashLaneRows lr = lane_rows[batch];
  if (!lr.rows) return;
  const uint history = p.tree.first_position[batch] / kBlock;
  if (history <= p.sbox_threshold) return;
  const uint n_sboxes = history / kSboxBlocks;
  const uint words = (n_sboxes + 31u) / 32u;
  for (uint w = tid; w < words; w += kSboxSelectThreads) x.selected_bits[w] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float *ub = scores + ulong(lr.first) * p.tree.score_stride;
  device const float *mid = ub + n_sboxes;
  indexer_sbox_mark_top(ub, n_sboxes, min(p.sbox_top_ub, n_sboxes), x, tid, lane, sg);
  indexer_sbox_mark_top(mid, n_sboxes, min(p.sbox_top_mid, n_sboxes), x, tid, lane, sg);
  if (tid == 0u) {
    const uint sink_end = min(uint(BLOCK_INDEXER_SBOX_SINK), n_sboxes);
    for (uint s = 0u; s < sink_end; ++s) x.selected_bits[s / 32u] |= 1u << (s % 32u);
    const uint loc_start = n_sboxes > BLOCK_INDEXER_SBOX_LOCAL ? n_sboxes - BLOCK_INDEXER_SBOX_LOCAL : 0u;
    for (uint s = loc_start; s < n_sboxes; ++s) x.selected_bits[s / 32u] |= 1u << (s % 32u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Compact ascending super-box IDs into selected_sboxes.
  constexpr uint kSimdgroups = kSboxSelectThreads / 32u;
  const uint per = (words + kSimdgroups - 1u) / kSimdgroups;
  const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
  uint my_count = 0u;
  for (uint w = w0 + lane; w < w1; w += 32u) my_count += popcount(x.selected_bits[w]);
  my_count = simd_sum(my_count);
  if (lane == 0u) x.simd_counts[sg] = my_count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device uint *out = selected_sboxes + ulong(batch) * p.sbox_list_stride;
  if (tid == 0u) {
    uint total = 0u;
    for (uint g = 0u; g < kSimdgroups; ++g) total += x.simd_counts[g];
    out[0] = min(total, uint(BLOCK_INDEXER_SBOX_MAX_SELECTED));
  }
  uint dst = radix_offset<kSboxSelectThreads>(x.simd_counts, lane, sg);
  for (uint w = w0; w < w1; ++w) {
    const uint bits = x.selected_bits[w];
    const uint c = popcount(bits);
    if (lane == 0u) {
      uint at = dst;
      for (uint rest = bits; rest && at < BLOCK_INDEXER_SBOX_MAX_SELECTED; rest &= rest - 1u, ++at)
        out[1u + at] = w * 32u + ctz(rest);
    }
    dst += c;
  }
}

// Fine scoring over the union of selected super-boxes + open tail + own tree blocks.
template <uint TileRows>
inline void indexer_score_sbox_fine_tree_body(
    device bfloat *queries, device const bfloat *block_keys, device const SplashTreeRow *tree,
    device const SplashLaneRows *lane_rows, device float *scores, device const uint *selected_sboxes,
    constant BlockIndexerSboxTreeParams &p, constant ulong *lanes, uint3 group, uint3 groups, uint tid,
    threadgroup IndexerStagedScoreTile<TileRows> &tile) {
  const uint batch = group.z;
  if (!indexer_lane(batch, p.tree.lanes)) return;
  const SplashLaneRows lr = lane_rows[batch];
  if (!lr.rows) return;
  const uint anchor = p.tree.first_position[batch], history = anchor / kBlock;
  if (history <= p.sbox_threshold) {
    indexer_score_tree_body<TileRows>(queries, block_keys, tree, lane_rows, scores, p.tree, lanes, group, groups, tid,
                                      tile);
    return;
  }
  const uint rows = min(TileRows, lr.rows);
  if ((anchor + rows) / kBlock <= p.tree.top_blocks) return;
  device const uint *sbox_list = selected_sboxes + ulong(batch) * p.sbox_list_stride;
  const uint M = sbox_list[0];
  const uint n_sboxes = history / kSboxBlocks;
  const uint tail = history - n_sboxes * kSboxBlocks;
  const uint compact_history = M * kSboxBlocks + tail;
  const bool own = group.x + 1u == groups.x;
  const uint fine_tiles = M * 2u + (tail + kScoreBlocks - 1u) / kScoreBlocks;
  const uint2 run = own ? uint2(0u) : indexer_step_run(fine_tiles, group.x, groups.x - 1u);
  if (!own && run.x == run.y) return;
  if (own)
    for (uint chunk = tid; chunk < kScoreBlocks * kScoreChunks; chunk += kScoreThreads) {
      const uint row = chunk / kScoreChunks;
      uint4 data = 0;
      if (row < rows && (anchor + tree[lr.first + row].depth) % kBlock == kBlock - 1u)
        data = reinterpret_cast<device const uint4 *>(block_keys +
                                                      (ulong(lr.first) + row) * kDimension)[chunk % kScoreChunks];
      reinterpret_cast<threadgroup uint4 *>(tile.k)[chunk] = data;
    }
  device const SplashKvPage *index_table = splash_lane_buffer<const SplashKvPage>(lanes, batch);
  const auto score_tile = [&](auto lane_queries) {
    if (own) {
      indexer_tile_products<TileRows, true>(lane_queries, tile.k, tile.products);
      if (tid < rows) {
        uint depth = 0u;
        for (uint rest = tree[lr.first + tid].ancestors; rest; rest &= rest - 1u, ++depth)
          if ((anchor + depth) % kBlock == kBlock - 1u)
            scores[ulong(lr.first + tid) * p.tree.score_stride + compact_history +
                   ((anchor + depth) / kBlock - history)] = indexer_tile_score(tile.products, tid, ctz(rest));
      }
      return;
    }
    for (uint s = run.x; s < run.y; ++s) {
      uint real_block0, compact_block0, limit;
      if (s < M * 2u) {
        const uint sbox_id = sbox_list[1u + s / 2u];
        real_block0 = sbox_id * kSboxBlocks + (s % 2u) * kScoreBlocks;
        compact_block0 = s * kScoreBlocks;
        limit = compact_block0 + kScoreBlocks;
      } else {
        const uint t_off = (s - M * 2u) * kScoreBlocks;
        real_block0 = n_sboxes * kSboxBlocks + t_off;
        compact_block0 = M * kSboxBlocks + t_off;
        limit = compact_history;
      }
      indexer_load_index(tile.k, index_table, p.tree.index_offset, real_block0, history, tid);
      indexer_tile_products<TileRows, true>(lane_queries, tile.k, tile.products);
      indexer_store_scores<TileRows>(tile.products, scores, lr.first, rows, p.tree.score_stride, compact_block0, limit,
                                     tid);
      if (s + 1u < run.y) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  };
  device bfloat *lane_queries = queries + ulong(lr.first) * kHeads * kDimension;
  if (rows == TileRows) {
    score_tile(lane_queries);
  } else {
    indexer_load_queries<TileRows>(tile.q, lane_queries, rows, tid);
    score_tile(tile.q);
  }
}

#define INDEXER_SCORE_SBOX_FINE_TREE_KERNEL(Name, TileRows)                                                        \
  kernel void Name(device bfloat *queries [[buffer(0)]], device const bfloat *block_keys [[buffer(1)]],            \
                   device const SplashTreeRow *tree [[buffer(2)]],                                                 \
                   device const SplashLaneRows *lane_rows [[buffer(3)]], device float *scores [[buffer(4)]],       \
                   device const uint *selected_sboxes [[buffer(5)]],                                               \
                   constant BlockIndexerSboxTreeParams &p [[buffer(6)]], constant ulong *lanes [[buffer(7)]],      \
                   uint3 group [[threadgroup_position_in_grid]], uint3 groups [[threadgroups_per_grid]],           \
                   uint tid [[thread_index_in_threadgroup]]) {                                                     \
    threadgroup IndexerStagedScoreTile<TileRows> tile;                                                             \
    indexer_score_sbox_fine_tree_body<TileRows>(queries, block_keys, tree, lane_rows, scores, selected_sboxes, p,  \
                                                lanes, group, groups, tid, tile);                                  \
  }
INDEXER_SCORE_SBOX_FINE_TREE_KERNEL(block_indexer_score_sbox_fine_tree, kScoreRows)
INDEXER_SCORE_SBOX_FINE_TREE_KERNEL(block_indexer_score_sbox_fine_tree16, SPLASH_TARGET_VERIFY_ROWS)
#undef INDEXER_SCORE_SBOX_FINE_TREE_KERNEL

// Maps compact candidate index back to its real block index and selects top_blocks.
template <uint Threads>
inline void indexer_select_sbox_fine_tree_body(device const float *scores, device const SplashTreeRow *tree,
                                               device const SplashLaneRows *lane_rows, device uint *mask,
                                               device uint *row_masks, device uchar *select_scratch,
                                               device const uint *selected_sboxes,
                                               constant BlockIndexerSboxTreeParams &p,
                                               threadgroup RadixSelectScratch &x, uint2 group, uint tid, uint lane,
                                               uint sg) {
  const uint batch = group.y;
  if (!indexer_lane(batch, p.tree.lanes)) return;
  const SplashLaneRows lr = lane_rows[batch];
  if (group.x >= lr.rows) return;
  const uint anchor = p.tree.first_position[batch], history = anchor / kBlock;
  if (history <= p.sbox_threshold) {
    indexer_select_tree<Threads>(scores, tree, lane_rows, mask, row_masks, select_scratch, p.tree, x, group, tid, lane,
                                 sg);
    return;
  }
  const uint row = lr.first + group.x, slot = anchor + group.x;
  const SplashTreeRow place = tree[row];
  const uint complete = (anchor + place.depth + 1u) / kBlock;
  const uint words = min(p.tree.mask_words, ((slot + 1u) / kBlock + BLOCK_INDEXER_TILE_SLACK) / 32u + 1u);
  device uint *bits = mask + ulong(row) * p.tree.mask_words;
  device const uint *sbox_list = selected_sboxes + ulong(batch) * p.sbox_list_stride;
  const uint M = sbox_list[0];
  const uint n_sboxes = history / kSboxBlocks;
  const uint tail = history - n_sboxes * kSboxBlocks;
  const uint compact_history = M * kSboxBlocks + tail;
  const uint cand_count = compact_history + (complete - history);
  const auto real_block = [&](uint c) {
    if (c < M * kSboxBlocks) return sbox_list[1u + c / kSboxBlocks] * kSboxBlocks + (c % kSboxBlocks);
    if (c < compact_history) return n_sboxes * kSboxBlocks + (c - M * kSboxBlocks);
    return history + (c - compact_history);
  };
  for (uint w = tid; w < words; w += Threads) bits[w] = 0u;
  threadgroup_barrier(mem_flags::mem_device);
  device atomic_uint *atomic_bits = reinterpret_cast<device atomic_uint *>(bits);
  if (cand_count <= p.tree.top_blocks) {
    for (uint c = tid; c < cand_count; c += Threads) {
      const uint rb = real_block(c);
      atomic_fetch_or_explicit(&atomic_bits[rb / 32u], 1u << (rb % 32u), memory_order_relaxed);
    }
  } else {
    device const float *s = scores + ulong(row) * p.tree.score_stride;
    constexpr uint kBins = 1u << kRadixBits;
    constexpr uint kShift0 = 31u - kRadixBits;
    for (uint i = tid; i < kBins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < cand_count; c += Threads)
      atomic_fetch_add_explicit(&x.histogram[(as_type<uint>(s[c]) >> kShift0) & (kBins - 1u)], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    radix_threshold<Threads>(x, kBins, p.tree.top_blocks, tid, lane, sg);
    const RadixThreshold threshold = x.threshold;
    const uint bin0 = threshold.bin;
    uint prefix = bin0 << kShift0;
    uint prefix_mask = (kBins - 1u) << kShift0;
    uint wanted = threshold.wanted;
    bool all = threshold.all != 0u;
    if (all || threshold.count <= kRadixCandidates) {
      if (!all && tid == 0u) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint c = tid; c < cand_count; c += Threads) {
        const uint v = as_type<uint>(s[c]);
        const uint top = (v >> kShift0) & (kBins - 1u);
        if (all ? top >= bin0 : top > bin0) {
          const uint rb = real_block(c);
          atomic_fetch_or_explicit(&atomic_bits[rb / 32u], 1u << (rb % 32u), memory_order_relaxed);
        } else if (!all && top == bin0) {
          x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] =
              uint2(v, real_block(c));
        }
      }
      if (!all) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        radix_select_candidates<Threads>(x.candidates, atomic_load_explicit(&x.candidate_count, memory_order_relaxed),
                                         30 - int(kRadixBits), prefix, prefix_mask, wanted, bits, x, tid, lane, sg);
      }
    } else {
      for (int high = 30 - int(kRadixBits); high >= 0 && !all; high -= int(kRadixBits)) {
        const uint width = min(kRadixBits, uint(high) + 1u), shift = uint(high) + 1u - width;
        const uint bins = 1u << width;
        for (uint i = tid; i < bins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < cand_count; c += Threads) {
          const uint v = as_type<uint>(s[c]);
          if ((v & prefix_mask) == prefix)
            atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        radix_threshold<Threads>(x, bins, wanted, tid, lane, sg);
        prefix |= x.threshold.bin << shift;
        prefix_mask |= (bins - 1u) << shift;
        wanted = x.threshold.wanted;
        all = x.threshold.all != 0u;
      }
      // Single-thread exact tie-break in strictly ascending real_block order.
      threadgroup_barrier(mem_flags::mem_device);
      if (tid == 0u) {
        uint taken_eq = 0u;
        for (uint c = 0u; c < cand_count; ++c) {
          const uint v = as_type<uint>(s[c]) & prefix_mask;
          if (v > prefix || (v == prefix && (all || taken_eq++ < wanted))) {
            const uint rb = real_block(c);
            bits[rb / 32u] |= 1u << (rb % 32u);
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (tid) return;
  bits[complete / 32u] |= 1u << (complete % 32u);
  uint attended = 0u, depth = 0u;
  for (uint rest = place.ancestors; rest; rest &= rest - 1u, ++depth) {
    const uint block = (anchor + depth) / kBlock;
    if ((bits[block / 32u] >> (block % 32u)) & 1u) attended |= 1u << ctz(rest);
  }
  row_masks[row] = attended;
  const uint first = anchor / kBlock;
  for (uint w = first / 32u; w < min(words, (slot + 1u) / kBlock / 32u + 1u); ++w)
    bits[w] &= w == first / 32u ? (1u << (first % 32u)) - 1u : 0u;
  for (uint rest = attended; rest; rest &= rest - 1u) {
    const uint block = (anchor + ctz(rest)) / kBlock;
    bits[block / 32u] |= 1u << (block % 32u);
  }
}

kernel void block_indexer_select_sbox_fine_tree(device const float *scores [[buffer(0)]],
                                                device const SplashTreeRow *tree [[buffer(1)]],
                                                device const SplashLaneRows *lane_rows [[buffer(2)]],
                                                device uint *mask [[buffer(3)]],
                                                device uint *row_masks [[buffer(4)]],
                                                device uchar *select_scratch [[buffer(5)]],
                                                device const uint *selected_sboxes [[buffer(6)]],
                                                constant BlockIndexerSboxTreeParams &p [[buffer(7)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]],
                                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup RadixSelectScratch scratch;
  indexer_select_sbox_fine_tree_body<kSboxSelectThreads>(scores, tree, lane_rows, mask, row_masks, select_scratch,
                                                         selected_sboxes, p, scratch, group, tid, lane, sg);
}
