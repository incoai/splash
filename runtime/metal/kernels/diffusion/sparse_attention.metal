// The attention of a video's rows over the keys that matter to them
// (diffusion/SparseAttention.hpp):
//   diffusion_sparse_queries    the mean of each block of queries, in both
//                               orders of the rows
//   diffusion_sparse_anchors    each head's mean query
//   diffusion_sparse_summaries  a key and a value for each block of keys, as the
//                               head's mean query attends its rows, and its mass
//   diffusion_sparse_routes     the blocks of keys a block of queries takes, or
//                               what they hold of its attention
//   diffusion_sparse_orders     the order in which a head's blocks hold the most
//   diffusion_sparse_places     a head's rows at the places of its order
//   diffusion_sparse_attention_bf16, diffusion_sparse_attention_int8  scores and
//                               sums, as diffusion_attention_bf16's, or as
//                               diffusion_attention_int8's on its codes
#include "metal/kernels/diffusion/bf16.h"
#include "metal/kernels/diffusion/int8.h"
#include "metal/kernels/diffusion/load_four.h"

constant uint kSampling [[function_constant(DIFFUSION_SPARSE_CONSTANT_SAMPLING)]];

constant constexpr uint kDimensions = DIFFUSION_ATTENTION_HEAD, kQueries = DIFFUSION_SPARSE_QUERIES,
                        kKeys = DIFFUSION_SPARSE_KEYS;

// The rows that an order's summaries take, whole tiles of keys, and the first of
// them.
inline uint summary_rows(constant DiffusionSparseParams &p) { return (2 * p.blocks + kKeys - 1) / kKeys * kKeys; }
inline uint summary_row(constant DiffusionSparseParams &p, uint order) { return p.summary + order * summary_rows(p); }

// Grid {blocks, heads, orders}, a thread a dimension.
kernel void diffusion_sparse_queries(device const bfloat *queries [[buffer(0)]], device const uint *order [[buffer(1)]],
                                     device half *means [[buffer(2)]], constant DiffusionSparseParams &p [[buffer(3)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     ushort dimension [[thread_index_in_threadgroup]]) {
  device const uint *rows = order + group.z * p.head_rows + p.first + group.x * kQueries;
  queries += ulong(group.y) * p.head_rows * kDimensions + dimension;
  float sum = 0.0f;
  for (ushort i = 0; i < kQueries; ++i) sum += float(queries[ulong(rows[i]) * kDimensions]);
  means[((group.z * p.heads + group.y) * p.blocks + group.x) * kDimensions + dimension] = half(sum / float(kQueries));
}

// Grid {heads}, a thread a dimension: the mean over the blocks, which are the same
// rows in either order.
kernel void diffusion_sparse_anchors(device const half *means [[buffer(0)]], device float *anchors [[buffer(1)]],
                                     constant DiffusionSparseParams &p [[buffer(2)]],
                                     uint head [[threadgroup_position_in_grid]],
                                     ushort dimension [[thread_index_in_threadgroup]]) {
  float sum = 0.0f;
  for (uint block = 0; block < p.blocks; ++block)
    sum += float(means[(ulong(head) * p.blocks + block) * kDimensions + dimension]);
  anchors[head * kDimensions + dimension] = sum / float(p.blocks);
}

// Grid {blocks of keys, heads, orders}, four simdgroups. For a query q near the
// anchor a, the sum of exp(q k) over a block's rows is about exp(q k' + mass),
// and their mean value v': k' and v' are the rows' means by their shares of a's
// attention to the block, and the mass makes both sides equal at a. The
// summaries follow the sequence's rows in the tensors of the keys and values.
kernel void diffusion_sparse_summaries(device bfloat *keys [[buffer(0)]], device bfloat *values [[buffer(1)]],
                                       device const uint *order [[buffer(2)]],
                                       device const float *anchors [[buffer(3)]],
                                       device float *masses [[buffer(4)]],
                                       constant DiffusionSparseParams &p [[buffer(5)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       ushort dimension [[thread_index_in_threadgroup]],
                                       ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
  constexpr ushort Threads = kDimensions, Rows = kKeys / (Threads / 32);
  const ulong head = ulong(group.y) * p.head_rows * kDimensions;
  device const uint *rows = order + group.z * p.head_rows + p.first + group.x * kKeys;
  keys += head;
  values += head;
  anchors += group.y * kDimensions;

  // The anchor's exponents, a simdgroup eight rows.
  threadgroup float shared[Threads];
  const float4 anchor = load4(anchors + 4 * lane);
#pragma unroll
  for (ushort i = 0; i < Rows; ++i) {
    const ushort at = simdgroup * Rows + i;
    const float exponent = simd_sum(dot(load4(keys + ulong(rows[at]) * kDimensions + 4 * lane), anchor)) * p.scale;
    if (lane == 0) shared[at] = exponent;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float greatest = -INFINITY, total = 0.0f, key = 0.0f, value = 0.0f;
  for (ushort i = 0; i < kKeys; ++i) greatest = max(greatest, shared[i]);
  for (ushort i = 0; i < kKeys; ++i) {
    const ulong at = ulong(rows[i]) * kDimensions + dimension;
    const float share = exp2(shared[i] - greatest);
    total += share;
    key += share * float(keys[at]);
    value += share * float(values[at]);
  }
  const ulong summary = ulong(summary_row(p, group.z) + group.x) * kDimensions + dimension;
  const bfloat stored = bfloat(key / total);
  keys[summary] = stored;
  values[summary] = bfloat(value / total);

  threadgroup_barrier(mem_flags::mem_threadgroup);
  shared[dimension] = float(stored) * anchors[dimension];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simdgroup) return;
  const float score = simd_sum(shared[lane] + shared[lane + 32] + shared[lane + 64] + shared[lane + 96]) * p.scale;
  if (lane == 0) masses[(group.z * p.heads + group.y) * 2 * p.blocks + group.x] = greatest + log2(total) - score;
}

// A matrix product has eight rows at least, twice as many as a threadgroup has
// memory for the scores of.
constexpr constant auto kRouteScore =
    matmul2d_descriptor(2 * DIFFUSION_SPARSE_ROUTED, kKeys, kDimensions, false, true, false);

// Grid {tiles of blocks x heads}, or {tiles of samples x heads x orders}: a
// simdgroup a block of queries. It takes the blocks of keys whose summaries say
// that they hold the most of its mean query's attention, the first of equal
// ones, as a bit a block, or tells the share they hold.
kernel void diffusion_sparse_routes(device const half *means [[buffer(0)]], device bfloat *keys [[buffer(1)]],
                                    device const float *masses [[buffer(2)]], device const uint *orders [[buffer(3)]],
                                    device uint *routes [[buffer(4)]], device float *shares [[buffer(5)]],
                                    constant DiffusionSparseParams &p [[buffer(6)]],
                                    uint index [[threadgroup_position_in_grid]],
                                    ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  constexpr ushort Queries = DIFFUSION_SPARSE_ROUTED;
  const uint asked = kSampling ? DIFFUSION_SPARSE_SAMPLES : p.blocks, tiles = (asked + Queries - 1) / Queries,
             sequence = index / tiles, head = sequence % p.heads, order = kSampling ? sequence / p.heads : orders[head],
             first = index % tiles * Queries, count = 2 * p.blocks, of = order * p.heads + head;
  means += of * p.blocks * kDimensions;
  masses += of * count;
  DiffusionMatrix<bfloat> summaries(keys + (ulong(head) * p.head_rows + summary_row(p, order)) * kDimensions,
                                    dextents<int, 2>(kDimensions, int(summary_rows(p))),
                                    array<int, 2>{1, kDimensions});
  matmul2d<kRouteScore, execution_simdgroup> score;
  auto query = score.template get_left_input_cooperative_tensor<half, bfloat, float>();
  for (ushort i = 0; i < query.get_capacity(); ++i) {
    const auto at = query.get_multidimensional_index(i);
    const uint asking = min(first + at[1], asked - 1),
               block = kSampling ? (2 * asking + 1) * p.blocks / (2 * asked) : asking;
    query[i] = means[block * kDimensions + at[0]];
  }
  // A simdgroup finds the scores of every fourth tile of keys.
  threadgroup half scores[Queries][DIFFUSION_SPARSE_BLOCKS];
  for (uint tile = simdgroup * kKeys; tile < count; tile += Queries * kKeys) {
    auto key_tile = summaries.template slice<kDimensions, kKeys>(0, int(tile));
    auto found = score.template get_destination_cooperative_tensor<decltype(query), decltype(key_tile), float>();
    score.run(query, key_tile, found);
    for (ushort i = 0; i < found.get_capacity(); ++i) {
      const auto at = found.get_multidimensional_index(i);
      const uint block = tile + at[0];
      // Ahead of the skip, as in projection.metal's each().
      const float exponent = found[i] * p.scale;
      if (at[1] < Queries && block < count) scores[at[1]][block] = half(exponent + masses[block]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (first + simdgroup >= asked) return;

  // The greatest score that as many blocks reach as are to be taken, found a
  // bit at a time among whole numbers in the scores' order.
  threadgroup const half *own = scores[simdgroup];
  const auto rank = [&](uint block) {
    const ushort bits = as_type<ushort>(own[block]);
    return ushort(bits ^ (bits & 0x8000 ? 0xFFFF : 0x8000));
  };
  ushort least = 0;
  for (ushort bit = 0x8000; bit; bit >>= 1) {
    const ushort tried = least | bit;
    ushort reached = 0;
    for (uint block = lane; block < count; block += 32) reached += rank(block) >= tried;
    if (simd_sum(uint(reached)) >= p.taken) least = tried;
  }
  if (kSampling) {
    float greatest = -INFINITY, held = 0.0f, all = 0.0f;
    for (uint block = lane; block < count; block += 32) greatest = max(greatest, float(own[block]));
    greatest = simd_max(greatest);
    for (uint block = lane; block < count; block += 32) {
      const float share = exp2(float(own[block]) - greatest);
      all += share;
      if (rank(block) >= least) held += share;
    }
    held = simd_sum(held);
    all = simd_sum(all);
    if (lane == 0) shares[of * asked + first + simdgroup] = held / all;
    return;
  }
  uint above = 0;
  for (uint block = lane; block < count; block += 32) above += rank(block) > least;
  // Of those at that score, the first ones that fill it up.
  uint room = p.taken - simd_sum(above);
  const uint words = (count + 31) / 32;
  device uint *route = routes + (ulong(head) * p.blocks + first + simdgroup) * words;
  for (uint word = 0; word < words; ++word) {
    const uint block = word * 32 + lane;
    const bool there = block < count, at = there && rank(block) == least;
    const uint before = simd_prefix_exclusive_sum(uint(at));
    const uint bits = simd_or(uint((there && rank(block) > least) || (at && before < room)) << lane);
    room -= min(room, simd_sum(uint(at)));
    if (lane == 0) route[word] = bits;
  }
}

// Grid {heads}, a thread a sample.
kernel void diffusion_sparse_orders(device const float *shares [[buffer(0)]], device uint *orders [[buffer(1)]],
                                    constant DiffusionSparseParams &p [[buffer(2)]],
                                    uint head [[threadgroup_position_in_grid]],
                                    ushort sample [[thread_index_in_threadgroup]]) {
  const uint at = head * DIFFUSION_SPARSE_SAMPLES + sample;
  const float more = simd_sum(shares[p.heads * DIFFUSION_SPARSE_SAMPLES + at] - shares[at]);
  if (sample == 0) orders[head] = more > 0.0f;
}

// Grid {tiles of 32 places, heads}, eight simdgroups: the queries, keys or values
// of a head's rows at the places of its order, and zeros at those of no row.
kernel void diffusion_sparse_places(device const uint4 *rows [[buffer(0)]], device const uint *order [[buffer(1)]],
                                    device const uint *orders [[buffer(2)]], device uint4 *places [[buffer(3)]],
                                    constant DiffusionSparseParams &p [[buffer(4)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    ushort member [[thread_index_in_threadgroup]]) {
  constexpr ushort Words = kDimensions * sizeof(bfloat) / sizeof(uint4);
  const ulong head = ulong(group.y) * p.head_rows;
  order += orders[group.y] * p.head_rows;
#pragma unroll
  for (ushort i = member; i < kKeys * Words; i += 256) {
    const uint place = group.x * kKeys + i / Words, row = order[place];
    places[(head + place) * Words + i % Words] = row == DIFFUSION_NO_ROW ? 0 : rows[(head + row) * Words + i % Words];
  }
}

// The tiles of keys that a block of queries goes through, which all its threads
// ask for alike: those that every row attends, the summaries of the blocks it
// does not take, and the blocks it takes.
struct SparseTiles {
  device const uint *route;    // a bit a block
  device const float *masses;  // log2 of the rows that each summary stands for
  uint rows, blocks, first, summary;  // the last two, tiles
  uint before, after, words;  // tiles of rows before the blocks and after them, and of summaries
  uint next = 0, word = 0, bits = 0;
  SparseTiles(device const uint *route, device const float *masses, constant DiffusionSparseParams &p)
      : route(route), masses(masses), rows(p.rows), blocks(2 * p.blocks), first(p.first / kKeys),
        summary(p.summary / kKeys), before(first), after((p.rows + kKeys - 1) / kKeys - first - 2 * p.blocks),
        words((2 * p.blocks + 31) / 32) {}
  // The next one, or false: whether all its keys count as they are goes to `whole`.
  bool take(thread uint &tile, thread bool &whole) thread {
    const uint at = next++;
    whole = at < before;
    if (whole) return tile = at, true;
    if (at < before + after) return tile = first + blocks + at - before, true;
    if (at < before + after + words) return tile = summary + at - before - after, true;
    whole = true;
    while (!bits && word < words) bits = route[word++];
    if (!bits) return false;
    tile = first + 32 * (word - 1) + ctz(bits);
    bits &= bits - 1;
    return true;
  }
  // What goes to a key's exponent in a tile that is not whole: -INFINITY for one
  // that counts for nothing.
  float added(uint tile, uint column) const thread {
    if (tile < summary) return tile * kKeys + column < rows ? 0.0f : -INFINITY;
    const uint block = (tile - summary) * kKeys + column;
    return block < blocks && !(route[tile - summary] >> column & 1) ? masses[block] : -INFINITY;
  }
};

// Grid {blocks x heads}, a head after another: a block's four simdgroups go
// through the same keys, which they read from memory once. Shares, codes and
// sums are diffusion_attention_int8's; only whole tiles of keys take its short way.
kernel void diffusion_sparse_attention_int8(device int8_t *query_codes [[buffer(0)]],
                                            device const uint4 *key_codes [[buffer(1)]],
                                            device uint8_t *value_codes [[buffer(2)]],
                                            device const float *query_scales [[buffer(3)]],
                                            device const float *key_scales [[buffer(4)]],
                                            device const float *value_scales [[buffer(5)]],
                                            device const float *means [[buffer(6)]],
                                            device bfloat *output [[buffer(7)]],
                                            device const float *masses [[buffer(8)]],
                                            device const uint *routes [[buffer(9)]],
                                            device const uint *order [[buffer(10)]],
                                            device const uint *orders [[buffer(11)]],
                                            constant DiffusionSparseParams &p [[buffer(12)]],
                                            uint index [[threadgroup_position_in_grid]],
                                            ushort member [[thread_index_in_threadgroup]],
                                            ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
  constexpr ushort Threads = kQueries / DIFFUSION_ATTENTION_QUERIES * 32,
                   TileWords = kKeys * kDimensions / sizeof(uint4);
  const uint block = index % p.blocks, head = index / p.blocks, of = orders[head];
  const int row0 = int(p.first + block * kQueries) + simdgroup * DIFFUSION_ATTENTION_QUERIES;
  const ulong head_row = ulong(head) * p.head_rows;
  const auto rows_from = [&](auto codes) {
    return DiffusionMatrix<remove_reference_t<decltype(*codes)>>(
        codes + head_row * kDimensions, dextents<int, 2>(kDimensions, int(p.head_rows)), array<int, 2>{1, kDimensions});
  };
  SparseTiles tiles(routes + ulong(index) * ((2 * p.blocks + 31) / 32), masses + (of * p.heads + head) * 2 * p.blocks,
                    p);
  threadgroup uint4 staged_keys[2][TileWords];
  threadgroup float staged_masses[2][kKeys];  // what SparseTiles::added says
  const auto stage = [&](uint tile, bool whole, ushort slot) {
    if (!whole && member < kKeys) staged_masses[slot][member] = tiles.added(tile, member);
    device const uint4 *from = key_codes + (head_row / kKeys + tile) * TileWords;
#pragma unroll
    for (ushort i = 0; i < TileWords / Threads; ++i) {
      const ushort at = member + i * Threads;
      staged_keys[slot][at] = from[at];
    }
  };
  auto values = rows_from(value_codes);
  DiffusionScore score;
  DiffusionAttend attend_values;
  auto query = score.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  auto query_tile = rows_from(query_codes).template slice<kDimensions, DIFFUSION_ATTENTION_QUERIES>(0, row0);
  query.load(query_tile);
  DiffusionShares shares;
  DiffusionSums sums;
#pragma unroll
  for (ushort i = 0; i < kDiffusionSums; ++i) sums[i] = 0;
  const auto row_of = [](ushort i, ushort held) { return diffusion_lane_row(i, held, false); };

  const ulong lane_row = head_row + row0 + diffusion_first_row(lane);
  const float2 scale = float2(query_scales[lane_row], query_scales[lane_row + 8]);
  // Finite, as the first tile may hold no key that counts: summaries of blocks that
  // are all attended row by row.
  DiffusionInt8Rows lane_rows{kDiffusionNoPower};
  key_scales += head_row / kKeys;
  uint tile = 0, next = 0;
  bool whole = false, next_whole = false;
  bool more = tiles.take(tile, whole);
  stage(tile, whole, 0);
  for (ushort count = 0; more; ++count) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    more = tiles.take(next, next_whole);
    if (more) stage(next, next_whole, (count + 1) & 1);
    auto key_tile = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
                        reinterpret_cast<threadgroup int8_t *>(staged_keys[count & 1]),
                        dextents<int, 2>(kDimensions, kKeys), array<int, 2>{1, kDimensions})
                        .template slice<kDimensions, kKeys>(0, 0);
    DiffusionScores<int8_t> scores;
    score.run(query, key_tile, scores);
    const float2 tile_scale = scale * key_scales[tile];
    const auto scale_down = [&](auto each) { each(sums); };
    ushort2 cut;
    if (whole) {
      int2 most = INT_MIN;
#pragma unroll
      for (ushort i = 0; i < kDiffusionScores; ++i) {
        const ushort r = row_of(i, kDiffusionScores);
        most[r] = max(most[r], int(scores[i]));
      }
      lane_rows.raise(max(lane_rows.greatest, float2(row_max(most)) * tile_scale), scale_down);
      cut = lane_rows.cut(shares, [&](ushort i, ushort r) {
        return exp2(fma(float(scores[i]), tile_scale[r], p.greatest_share - lane_rows.greatest[r]));
      });
    } else {
      float exponents[kDiffusionScores];
      float2 most = lane_rows.greatest;
#pragma unroll
      for (ushort i = 0; i < kDiffusionScores; ++i) {
        const ushort r = row_of(i, kDiffusionScores);
        exponents[i] = fma(float(scores[i]), tile_scale[r],
                           staged_masses[count & 1][diffusion_lane_column(lane, i, kDiffusionScores, false)]);
        most[r] = max(most[r], exponents[i]);
      }
      lane_rows.raise(row_max(most), scale_down);
      cut = lane_rows.cut(shares, [&](ushort i, ushort r) {
        return exp2(exponents[i] + (p.greatest_share - lane_rows.greatest[r]));
      });
    }
    lane_rows.total += int2(cut);
    auto value_tile = values.template slice<kDimensions, kKeys>(0, int(tile * kKeys));
    attend_values.run(shares, value_tile, sums);
    tile = next;
    whole = next_whole;
  }

  int2 zeros;
  const float2 inverse = 1.0f / lane_rows.totals(zeros);
  order += of * p.head_rows;
#pragma unroll
  for (ushort i = 0; i < kDiffusionSums; i += 4) {
    const ushort r = row_of(i, kDiffusionSums);
    const ushort2 at = diffusion_run_place(sums, i, lane);
    const uint row = order[row0 + at.y], dimension = at.x;
    store4(output + (ulong(row) * p.heads + head) * kDimensions + dimension,
           float4(diffusion_run<int>(sums, i, lane) - zeros[r]) * inverse[r] *
                   load4(value_scales + head * kDimensions + dimension) +
               load4(means + (p.heads + head) * kDimensions + dimension));
  }
}

// Grid {blocks x heads}, a head after another: a block's four simdgroups go through
// the same tiles of keys. Queries, keys and values are those at the places of the
// head's order (diffusion_sparse_places).
kernel void diffusion_sparse_attention_bf16(device bfloat *queries [[buffer(0)]], device bfloat *keys [[buffer(1)]],
                                            device bfloat *values [[buffer(2)]],
                                            device const float *masses [[buffer(3)]],
                                            device const uint *routes [[buffer(4)]],
                                            device const uint *order [[buffer(5)]],
                                            device const uint *orders [[buffer(6)]],
                                            device bfloat *output [[buffer(7)]],
                                            constant DiffusionSparseParams &p [[buffer(8)]],
                                            uint index [[threadgroup_position_in_grid]],
                                            ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint Tile = DIFFUSION_ATTENTION_BF16_KEYS;
  const uint block = index % p.blocks, head = index / p.blocks, of = orders[head],
             place0 = p.first + block * kQueries + simdgroup * DIFFUSION_ATTENTION_QUERIES, key_blocks = 2 * p.blocks,
             words = (key_blocks + 31) / 32;
  const ulong head_row = ulong(head) * p.head_rows;
  device const uint *route = routes + ulong(index) * words;
  masses += (of * p.heads + head) * key_blocks;
  order += of * p.head_rows;
  DiffusionBf16Score score;
  DiffusionBf16Attend attend;
  auto query = score.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto query_tile = diffusion_bf16_rows(queries + (head_row + place0) * kDimensions);
  query.load(query_tile);
  DiffusionBf16Shares shares;
  DiffusionBf16Sums sums;
#pragma unroll
  for (ushort i = 0; i < kDiffusionSums; ++i) sums[i] = 0.0f;
  const bool pairs = diffusion_pairs(sums);
  const auto row_of = [&](ushort i) { return diffusion_lane_row(i, kDiffusionSums, pairs); };
  float2 exponent = kDiffusionNoPower, total = 0.0f;
  int tiles = 0;
  // Adds the tile of keys from a place on, whose scores `change` may alter first.
  const auto add_tile = [&](uint place, auto change) {
    if (tiles++ % kDiffusionStretch == 0) threadgroup_barrier(mem_flags::mem_none);
    auto key_tile = diffusion_bf16_rows(keys + (head_row + place) * kDimensions);
    auto value_tile = diffusion_bf16_rows(values + (head_row + place) * kDimensions);
    DiffusionBf16Scores scores;
    score.run(query, key_tile, scores);
    change(scores);
    diffusion_bf16_shares(scores, p.scale, pairs, exponent, total, shares, [&](float2 down) {
#pragma unroll
      for (ushort i = 0; i < kDiffusionSums; ++i) sums[i] *= down[row_of(i)];
    });
    attend.run(shares, value_tile, sums);
  };

  // The summaries of the blocks that it does not take count as many rows, and of
  // the sequence's last tile the rows that there are.
  const uint whole_end = p.rows / Tile * Tile;
  for (uint place = p.rows % Tile ? whole_end : p.summary; place < p.summary + key_blocks;
       place = max(place + Tile, p.summary)) {
    add_tile(place, [&](thread DiffusionBf16Scores &scores) {
#pragma unroll
      for (ushort i = 0; i < kDiffusionBf16Scores; ++i) {
        const uint at = place + diffusion_lane_column(lane, i, kDiffusionBf16Scores, pairs), summary = at - p.summary;
        if (at < p.summary ? at >= p.rows : summary >= key_blocks || route[summary / 32] >> summary % 32 & 1)
          scores[i] = kDiffusionNoScore;
        else if (at >= p.summary)
          scores[i] += masses[summary] / p.scale;
      }
    });
  }
  // The rows before the blocks, those after them, and the blocks that it takes.
  uint word = 0, bits = 0;
  for (uint run = 0;; ++run) {
    uint place = 0, end = p.first;
    if (run == 1) place = p.first + p.blocks * kQueries, end = whole_end;
    if (run > 1) {
      while (!bits && word < words) bits = route[word++];
      if (!bits) break;
      place = p.first + (32 * (word - 1) + ctz(bits)) * kKeys;
      end = place + kKeys;
      bits &= bits - 1;
    }
    for (; place < end; place += Tile) add_tile(place, [](thread DiffusionBf16Scores &) {});
  }

  const float2 inverse = 1.0f / row_sum(total);
#pragma unroll
  for (ushort i = 0; i < kDiffusionSums; i += 4) {
    const ushort2 at = diffusion_run_place(sums, i, lane);
    store4(output + (ulong(order[place0 + at.y]) * p.heads + head) * kDimensions + at.x,
           diffusion_run<float>(sums, i, lane) * inverse[row_of(i)]);
  }
}
