#include "metal/abi/LatentScoresTiled.h"
#include "metal/kernels/common/latent_store.h"
#include "metal/kernels/common/params_space.h"

#include <metal_stdlib>

using namespace metal;

// The scores of latent_attention_scores_paged (latent_attention.metal) for a decode step's few rows, bit for bit: a
// score is ((0 + dot4) + dot4) + ... over a query's and a key's values in ascending steps of four, times the scale.
// Which thread adds a score, and when its values are loaded, is what differs.
//
// That kernel asks for a step's values when it needs them, 128 times one after the other. Here a thread waits for
// memory three times: for the row's count and key list with its first query values, for the keys' page entries, and for
// the first values of the keys. By then every 128-byte line its threadgroup reads is on its way, and each later value
// is loaded a turn of the loop before it is used. A row of 640 keys is 160 threadgroups, as there, or 80, and those
// side by side in the grid share their heads.
//
// Three rules keep the loads together and in registers. Arrays are indexed by constants only (scores_tiled_each), or
// they would live in memory. Both sides of a choice are computed before it is made, and no threadgroup returns early: a
// branch would hold back the loads after it. And a loaded line that is only a promise of later loads is looked at after
// the last sum, so that no sum waits for it.

constant constexpr uint kDim = LATENT_ATTENTION_DIM;
// The bf16 values of a 16-byte load, of a 4-byte one and of a line of 128 bytes, and the lines of a latent.
constant constexpr uint kPiece = 8, kWord = 2, kLine = 64;
constant constexpr uint kLines = kDim / kLine;

// step(0) to step(N - 1), one after the other, in straight code.
template <uint N, uint I = 0, class Step> __attribute__((always_inline)) inline void scores_tiled_each(Step step) {
  if constexpr (I < N) {
    step(I);
    scores_tiled_each<N, I + 1>(step);
  }
}

// x, whatever the compiler may do to the operations before and after it: `zero` is 0, which it does not know.
__attribute__((always_inline)) inline float scores_tiled_pinned(float x, uint zero) {
  return as_type<float>(as_type<uint>(x) ^ zero);
}

// A step of the general kernel: four values of a query and of a key, two to a word, added to their score, which the pin
// keeps the compiler from adding in another order.
__attribute__((always_inline)) inline float scores_tiled_step(float x, uint2 query, uint2 key, uint zero) {
  x += dot(float4(as_type<bfloat4>(query)), float4(as_type<bfloat4>(key)));
  return scores_tiled_pinned(x, zero);
}

// The first or the last four of the eight values of a load.
__attribute__((always_inline)) inline uint2 scores_tiled_four(uint4 values, uint last) {
  const uint2 low = values.xy, high = values.zw;
  return last ? high : low;
}

// The entry of the key list a slot reads: its own, or for a slot past the row's keys the step's first latent, which is
// always there. Its score is not written.
__attribute__((always_inline)) inline uint scores_tiled_index(uint index, bool held, uint ring) {
  const uint spare = LATENT_ATTENTION_WINDOW_KEY | ring;
  return held ? index : spare;
}

// Where the entry of a key's page is in the table: its first for a window key, which has none.
__attribute__((always_inline)) inline uint scores_tiled_page(uint index) {
  const uint page = index / SplashKvPageTokens;
  return (index & LATENT_ATTENTION_WINDOW_KEY) != 0 ? 0 : page;
}

// The values of key `index`, as latent_key<PagedKeys> finds them.
__attribute__((always_inline)) inline device const uint *
scores_tiled_key(device const bfloat *window, device const bfloat *ring, SplashKvPage entry,
                 PARAMS_SPACE LatentAttentionParams &p, uint index) {
  const uint page = splash_kv_page_index(entry);
  device const bfloat *paged = reinterpret_cast<device const bfloat *>(splash_kv_extent(entry, page) + p.kv.offset) +
                               latent_store_place<kDim>(page, index % SplashKvPageTokens);
  const uint slot = index & ~LATENT_ATTENTION_WINDOW_KEY;
  device const bfloat *before = ring + ulong(slot) * kDim;
  device const bfloat *fresh = window + ulong(slot - p.ring) * kDim;
  device const bfloat *recent = slot < p.ring ? before : fresh;
  return reinterpret_cast<device const uint *>((index & LATENT_ATTENTION_WINDOW_KEY) != 0 ? recent : paged);
}

// The kernel's parameters: a block, or what latent_scores_tiled_fixed.metal makes them of.
#ifndef FIXED_SHAPES
#define SCORES_TILED_PARAMS constant LatentScoresTiledParams &p [[buffer(7)]]
#define SCORES_TILED_START
#endif

// A lane owns `Heads` of the row's heads and loads their queries. The simdgroup's `Keys` keys are the same for all its
// lanes, which load a key's values once between them, a word a lane, and hand them round: lane l has values 2 l and 2 l
// + 1 of a turn of `Values`. A threadgroup is 32 * Heads heads by Keys keys for each of its `Simdgroups`.
template <uint Heads, uint Keys, uint Simdgroups, uint Values>
kernel void latent_scores_tiled(
    device const bfloat *q [[buffer(0)]], device const bfloat *window [[buffer(1)]],
    device const SplashKvPage *pages [[buffer(2)]], device const uint *indices [[buffer(3)]],
    device const uint *counts [[buffer(4)]], device float *scores [[buffer(5)]],
    device const bfloat *ring [[buffer(6)]], SCORES_TILED_PARAMS,
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  SCORES_TILED_START
  // A turn's loads of a query, the lanes that hold a turn of a key, and the lines of a query each simdgroup asks for.
  constexpr uint Pieces = Values / kPiece, Lanes = Values / kWord, Touched = kLines / Simdgroups;
  static_assert(Lanes <= 32 && kDim % Values == 0, "a simdgroup holds a turn of a key");
  static_assert(Touched * Simdgroups == kLines && Keys * kLines <= 32, "every line is asked for");
  const uint row = group.x, head = 32 * Heads * group.z + Heads * lane, first = (Simdgroups * group.y + sg) * Keys;
  const uint zero = p.zero, key_stride = p.attention.key_stride;
  const ulong row_head = ulong(row) * p.attention.heads + head;

  // What the thread's place alone names.
  const uint count = counts[row];
  device const uint *list = indices + ulong(row) * key_stride + first;
  uint index[Keys];
  device const uint4 *query[Heads];
  uint4 values[Heads][Pieces];
  uint lines[Heads][Touched];
  scores_tiled_each<Keys>([&](uint k) __attribute__((always_inline)) { index[k] = list[k]; });
  scores_tiled_each<Heads>([&](uint h) __attribute__((always_inline)) {
    query[h] = reinterpret_cast<device const uint4 *>(q + (row_head + h) * kDim);
    scores_tiled_each<Pieces>([&](uint i) __attribute__((always_inline)) { values[h][i] = query[h][i]; });
  });
  scores_tiled_each<Heads>([&](uint h) __attribute__((always_inline)) {
    scores_tiled_each<Touched>([&](uint i) __attribute__((always_inline)) {
      lines[h][i] = reinterpret_cast<device const uint *>(query[h])[(Touched * sg + i) * (kLine / kWord)];
    });
  });

  // The keys' page entries.
  SplashKvPage entry[Keys];
  scores_tiled_each<Keys>([&](uint k) __attribute__((always_inline)) {
    index[k] = scores_tiled_index(index[k], first + k < count, p.attention.ring);
    entry[k] = pages[scores_tiled_page(index[k])];
  });

  // The keys' first values, and a word of every line of them, a line a lane.
  const uint place = lane % Lanes;
  device const uint *key[Keys];
  uint now[Keys], next[Keys];
  scores_tiled_each<Keys>([&](uint k) __attribute__((always_inline)) {
    key[k] = scores_tiled_key(window, ring, entry[k], p.attention, index[k]);
    now[k] = key[k][place];
  });
  device const uint *part = key[0];
  scores_tiled_each<Keys>([&](uint k) __attribute__((always_inline)) {
    device const uint *other = key[k];
    part = lane / (32 / Keys) == k ? other : part;
  });
  uint seen = part[lane % kLines * (kLine / kWord)];

  // +0, but not to the compiler, which may drop an addition to a 0 it knows and with it the sign of a sum of -0.
  float x[Heads][Keys];
  scores_tiled_each<Heads>([&](uint h) __attribute__((always_inline)) {
    scores_tiled_each<Keys>([&](uint k) __attribute__((always_inline)) { x[h][k] = as_type<float>(zero); });
  });
  // A simdgroup without keys leaves after its first turn. The last turn's loads are the first values again, unused.
  const uint end = first < count ? kDim : Values;
  uint at = 0;
  do {
    const uint after = (at + Values) % kDim;
    scores_tiled_each<Keys>([&](uint k) __attribute__((always_inline)) { next[k] = key[k][after / kWord + place]; });
    scores_tiled_each<Pieces>([&](uint i) __attribute__((always_inline)) {
      scores_tiled_each<2>([&](uint last) __attribute__((always_inline)) {
        const ushort from = ushort(4 * i + 2 * last);
        uint2 shared[Keys];
        scores_tiled_each<Keys>([&](uint k) __attribute__((always_inline)) {
          shared[k] = uint2(simd_broadcast(now[k], from), simd_broadcast(now[k], ushort(from + 1)));
        });
        scores_tiled_each<Heads>([&](uint h) __attribute__((always_inline)) {
          const uint2 own = scores_tiled_four(values[h][i], last);
          scores_tiled_each<Keys>([&](uint k) __attribute__((always_inline)) {
            x[h][k] = scores_tiled_step(x[h][k], own, shared[k], zero);
          });
        });
      });
      scores_tiled_each<Heads>([&](uint h) __attribute__((always_inline)) {
        values[h][i] = query[h][after / kPiece + i];
      });
    });
    scores_tiled_each<Keys>([&](uint k) __attribute__((always_inline)) { now[k] = next[k]; });
    at += Values;
  } while (at < end);

  scores_tiled_each<Heads>([&](uint h) __attribute__((always_inline)) {
    scores_tiled_each<Touched>([&](uint i) __attribute__((always_inline)) { seen |= lines[h][i]; });
  });
  seen &= zero;
  device float *out = scores + row_head * key_stride + first;
  scores_tiled_each<Heads>([&](uint h) __attribute__((always_inline)) {
    scores_tiled_each<Keys>([&](uint k) __attribute__((always_inline)) {
      if (first + k < count) out[h * key_stride + k] = scores_tiled_pinned(x[h][k], seen) * p.attention.scale;
    });
  });
}

#ifndef FIXED_SHAPES
using LatentScoresTiledKernel = void(device const bfloat *, device const bfloat *, device const SplashKvPage *,
                                     device const uint *, device const uint *, device float *, device const bfloat *,
                                     constant LatentScoresTiledParams &, uint3, uint, uint);
template [[host_name("latent_attention_step_scores")]] kernel LatentScoresTiledKernel latent_scores_tiled<1, 2, 4, 32>;
#endif
