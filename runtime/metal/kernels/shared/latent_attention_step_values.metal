#include "metal/abi/LatentAttention.h"
#include "metal/abi/LatentStepValues.h"
#include "metal/kernels/common/latent_store.h"
#include "metal/kernels/common/params_space.h"
#include "metal/kernels/common/sgmatrix.h"

#include <metal_stdlib>

using namespace metal;

// A decode row's attention output from its raw scores in one dispatch (metal/abi/LatentStepValues.h): the softmax
// beside the sink, the keys' values summed by those weights in two splits, the splits added, the last pairs rotated
// back and the result rounded to FP8, as bf16. Its bits are those of the passes that do these one by one: a softmax's
// lane chains, every fused chain over a split's keys in the order of the list, the sum of the splits from zero, the
// rotation's separate roundings.
//
// - A list of 640 keys, which 38 of 40 layers have, takes code of its own in
//   which nothing depends on the count, so that no branch and no bound stands
//   between its loads.
// - Every key has a slot, and so has every place a shorter list leaves free,
//   with weight zero and an address that holds latents. A chain walks its
//   split's slots and never asks where the list ends. Zero times a latent
//   leaves a sum as it is but for the sign of a zero, and the sum of the
//   splits starts from zero, which drops that sign.
// - The rotation's sines are computed while the first values are on their
//   way, and FP8's powers of two are taken from the exponent's bits, since
//   frexp and ldexp keep an integer in stack memory.
// - A form (StepChains) is how a threadgroup's simdgroups share the chains.

constant constexpr uint kDim = LATENT_ATTENTION_DIM;
constant constexpr uint kLine = LATENT_STEP_VALUES;
constant constexpr uint kKeys = LATENT_STEP_KEYS;
constant constexpr uint kSplits = LATENT_STEP_SPLITS;
constant constexpr uint kSplitKeys = kKeys / kSplits;
constant constexpr uint kRows = kKeys / 32; // a lane's keys of one head's softmax
constant constexpr float kStepFp8Max = 448.0f;
static_assert(kSplits == 2 && kSplitKeys % 32 == 0 && kLine == 64, "whole rows of 32 keys in each of two splits");

#define STEP_INLINE __attribute__((always_inline))

// step(0) to step(N - 1) one after the other, in order: straight code, so that arrays stay in registers and loads go
// out together.
template <uint N, uint I = 0, class Step> STEP_INLINE inline void step_each(Step step) {
  if constexpr (I < N) {
    step(I);
    step_each<N, I + 1>(step);
  }
}

// Key k's slot. Split 0 has slots 0 to 319 and split 1 the rest, each filled from its start; the places past the list's
// end take what is left, one each.
STEP_INLINE inline uint step_slot(uint k, uint count, uint middle) {
  const uint second = k - middle + kSplitKeys, spare = k - count + middle;
  const uint held = k < middle ? k : second, free = spare < kSplitKeys ? spare : k;
  return k < count ? held : free;
}

// The address of the latent `key` names, with `entry` being its page's entry where it is a compressed key's.
STEP_INLINE inline ulong step_place(ulong window, ulong ring, SplashKvPage entry, PARAMS_SPACE LatentStepParams &p,
                                      uint key) {
  const uint page = splash_kv_page_index(entry);
  const ulong paged = ulong(entry - page) + p.kv.offset +
                      latent_store_place<kDim>(page, key % SplashKvPageTokens) * sizeof(bfloat);
  const uint slot = key & ~LATENT_ATTENTION_WINDOW_KEY;
  const bool ringed = slot < p.ring;
  const ulong base = ringed ? ring : window;
  const uint line = ringed ? slot : slot - p.ring;
  const ulong recent = base + ulong(line) * (kDim * sizeof(bfloat));
  return (key & LATENT_ATTENTION_WINDOW_KEY) != 0 ? recent : paged;
}

template <class T> STEP_INLINE inline T step_add(T sum, T term) {
#pragma clang fp reassociate(off)
  return sum + term;
}

// latent_attention_softmax for the heads of a simdgroup at once: score[h][i] of key 32 i + lane becomes its weight,
// zero past the count. A lane adds its keys one after the other and divides by the whole sum, as that kernel does once
// compiled: fast math makes a division of its product with the inverse.
template <bool Full, uint Heads>
STEP_INLINE inline void step_softmax(thread float (&score)[Heads][kRows], thread const float (&sink)[Heads],
                                       uint count, uint lane) {
  bool held[kRows];
  float peak[Heads], sum[Heads];
  step_each<kRows>([&](uint i) STEP_INLINE { held[i] = Full || 32 * i + lane < count; });
  step_each<Heads>([&](uint h) STEP_INLINE {
    peak[h] = sink[h];
    sum[h] = 0.0f;
  });
  step_each<kRows>([&](uint i) STEP_INLINE {
    step_each<Heads>([&](uint h) STEP_INLINE { peak[h] = max(peak[h], held[i] ? score[h][i] : sink[h]); });
  });
  step_each<Heads>([&](uint h) STEP_INLINE { peak[h] = simd_max(peak[h]); });
  step_each<kRows>([&](uint i) STEP_INLINE {
    step_each<Heads>([&](uint h) STEP_INLINE { score[h][i] = exp(score[h][i] - peak[h]); });
  });
  step_each<kRows>([&](uint i) STEP_INLINE {
    step_each<Heads>([&](uint h) STEP_INLINE { sum[h] = step_add(sum[h], held[i] ? score[h][i] : 0.0f); });
  });
  step_each<Heads>([&](uint h) STEP_INLINE { sum[h] = simd_sum(sum[h]) + exp(sink[h] - peak[h]); });
  step_each<kRows>([&](uint i) STEP_INLINE {
    step_each<Heads>([&](uint h) STEP_INLINE { score[h][i] = held[i] ? score[h][i] / sum[h] : 0.0f; });
  });
}

// latent_ceil_pow2 and latent_round_e4m3 of latent_rotation.metal, for the normal numbers they are called with: x
// itself where it is a power of two, else the next one, and 2^(e - 3) for |x| in [2^e, 2^(e + 1)).
STEP_INLINE inline float step_ceil_pow2(float x) {
  return as_type<float>((as_type<uint>(x) + 0x007FFFFFu) & 0x7F800000u);
}
STEP_INLINE inline float step_round_e4m3(float x) {
  const float step = as_type<float>((as_type<uint>(max(fabs(x), 0.015625f)) & 0x7F800000u) - (3u << 23));
  return copysign(rint(fabs(x) / step) * step, x);
}

// latent_rotate's cosine and sine of a pair, and its turn.
STEP_INLINE inline float2 step_angle(float position, float frequency, uint inverse) {
#pragma clang fp contract(off)
  const float angle = position * frequency;
  const float cosine = precise::cos(angle), sine = inverse ? -precise::sin(angle) : precise::sin(angle);
  return float2(cosine, sine);
}
STEP_INLINE inline float2 step_turn(float2 pair, float2 angle) {
#pragma clang fp contract(off)
  const float even = pair.x, odd = pair.y, cosine = angle.x, sine = angle.y;
  return float2(even * cosine - odd * sine, even * sine + odd * cosine);
}

// Rounds a lane's Pairs pairs of a head's values in blocks of 32 values, 16 / Pairs neighbouring lanes each.
template <uint Pairs> STEP_INLINE inline void step_round(thread float2 (&value)[Pairs]) {
#pragma clang fp contract(off)
  float amax = 0.0f;
  step_each<Pairs>([&](uint i) STEP_INLINE { amax = max(max(amax, fabs(value[i].x)), fabs(value[i].y)); });
  amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
  amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
  amax = max(amax, simd_shuffle_xor(amax, ushort(4)));
  if constexpr (Pairs == 1) amax = max(amax, simd_shuffle_xor(amax, ushort(8)));
  const float scale = step_ceil_pow2(precise::divide(max(amax, 1e-4f), kStepFp8Max));
  step_each<Pairs>([&](uint i) STEP_INLINE {
    value[i].x = step_round_e4m3(clamp(value[i].x / scale, -kStepFp8Max, kStepFp8Max)) * scale;
    value[i].y = step_round_e4m3(clamp(value[i].y / scale, -kStepFp8Max, kStepFp8Max)) * scale;
  });
}

// The threads' places of a form's work: `work` holds the softmax's weights, `places` the keys' addresses at the
// threadgroup's 64 values, `parts` the splits' sums, fp32 [splits][heads][64 values].
struct StepWork {
  threadgroup float4 *work;
  threadgroup const ulong2 *places;
  threadgroup float4 *parts;
};

// The chains by fused steps: the threads stage
// `Stretch` keys of each split at a time, and a simdgroup sums SgHeads heads
// over one split, a lane two values of each, the weight by a broadcast and the
// value from the stage. The next batch of eight keys is on its way out of the
// stage while a batch is summed. A stretch's memory held the weights before.
template <uint GroupHeads, uint SgHeads, uint Stretch> struct StepChains {
  static constexpr constant uint Heads = GroupHeads;
  static constexpr constant uint Side = GroupHeads / SgHeads; // the simdgroups of a split
  static constexpr constant uint Threads = 32 * kSplits * Side;
  static constexpr constant uint Pieces = Stretch * kSplits * 8 / Threads; // of 16 bytes, a thread's of a stretch
  static constexpr constant uint Apart = Threads / 16;                     // the keys between two of them
  static constexpr constant uint Batches = Stretch / 8, Blocks = Stretch / 32;
  static constexpr constant uint Vectors =
      Heads * kKeys / 4 > Threads * Pieces ? Heads * kKeys / 4 : Threads * Pieces;
  static_assert(Stretch % 32 == 0 && kSplitKeys % Stretch == 0 && GroupHeads % SgHeads == 0 &&
                Pieces * Apart == Stretch,
                "whole rows of keys, whole stretches, whole pieces");

  static uint place(uint slot) { return slot; }
  static uint weight(uint slot) { return slot; }

  template <class Idle>
  STEP_INLINE static void sum(StepWork w, uint longest, uint tid, uint lane, uint sg, Idle idle) {
    const uint split = sg / Side, first = sg % Side * SgHeads;
    threadgroup const float *own =
        reinterpret_cast<threadgroup const float *>(w.work) + first * kKeys + split * kSplitKeys + lane;
    float weight[SgHeads][kSplitKeys / 32];
    step_each<kSplitKeys / 32>([&](uint i) STEP_INLINE {
      step_each<SgHeads>([&](uint h) STEP_INLINE { weight[h][i] = own[h * kKeys + 32 * i]; });
    });

    // Lines of 128 bytes alternate between the splits in a stretch; a thread stages 16 bytes of one split's keys,
    // `Apart` keys apart.
    const uint piece = tid % 8;
    threadgroup const ulong *places =
        reinterpret_cast<threadgroup const ulong *>(w.places) + tid / 8 % kSplits * kSplitKeys + tid / 16;
    uint4 data[Pieces];
    const auto request = [&](uint base) STEP_INLINE {
      threadgroup const ulong *next = places + base;
      ulong place[Pieces];
      step_each<Pieces>([&](uint i) STEP_INLINE { place[i] = next[Apart * i]; });
      step_each<Pieces>([&](uint i) STEP_INLINE {
        data[i] = reinterpret_cast<device const uint4 *>(place[i])[piece];
      });
    };
    request(0);
    idle();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint4 *stage = reinterpret_cast<threadgroup uint4 *>(w.work) + tid;
    threadgroup const bfloat2 *lines = reinterpret_cast<threadgroup const bfloat2 *>(w.work) + split * 32 + lane;
    float2 total[SgHeads];
    step_each<SgHeads>([&](uint h) STEP_INLINE { total[h] = 0.0f; });
    for (uint base = 0;; base += Stretch) {
      step_each<Pieces>([&](uint i) STEP_INLINE { stage[Threads * i] = data[i]; });
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // After the last stretch its own lines again, which are near: a load under a condition would be waited for before
      // the chains.
      request(min(base + Stretch, kSplitKeys - Stretch));
      bfloat2 value[2][8];
      const auto fetch = [&](uint batch) STEP_INLINE {
        step_each<8>([&](uint i) STEP_INLINE { value[batch % 2][i] = lines[(batch * 8 + i) * kSplits * 32]; });
      };
      fetch(0);
      step_each<Batches>([&](uint batch) STEP_INLINE {
        if (batch + 1 < Batches) fetch(batch + 1);
        step_each<8>([&](uint i) STEP_INLINE {
          const uint k = batch * 8 + i;
          const float2 v = float2(value[batch % 2][i]);
          step_each<SgHeads>([&](uint h) STEP_INLINE {
            total[h] = fma(float2(simd_broadcast(weight[h][k / 32], ushort(k % 32))), v, total[h]);
          });
        });
      });
      if (base + Stretch >= longest) break;
      step_each<kSplitKeys / 32 - Blocks>([&](uint i) STEP_INLINE {
        step_each<SgHeads>([&](uint h) STEP_INLINE { weight[h][i] = weight[h][i + Blocks]; });
      });
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float2 *part =
        reinterpret_cast<threadgroup float2 *>(w.parts) + (split * Heads + first) * (kLine / 2) + lane;
    step_each<SgHeads>([&](uint h) STEP_INLINE { part[h * (kLine / 2)] = total[h]; });
  }
};

// What follows the first loads, for a full list or for any.
struct StepRow {
  device bfloat *output; // of the simdgroup's first head
  ulong window, ring;    // the latents of the step and of the ring
  uint count, values, at, tail;
  float position;
};
template <class Form, bool Full, uint Own, uint ThreadKeys>
STEP_INLINE inline void
step_rest(thread const StepRow &r, device const SplashKvPage *pages, PARAMS_SPACE LatentStepParams &p,
           thread const uint (&index)[ThreadKeys], thread const float (&sink)[Own], thread float (&score)[Own][kRows],
           thread const float (&frequency)[Own], StepWork w, threadgroup ulong *places, uint tid, uint lane, uint sg) {
  const uint count = Full ? kKeys : r.count, middle = count / kSplits;

  // The keys' page entries, the table's first where a key needs none. A place past the list's end names the first of
  // the step's own latents.
  uint key[ThreadKeys];
  SplashKvPage entry[ThreadKeys];
  step_each<ThreadKeys>([&](uint i) STEP_INLINE {
    const bool held = (Full && Form::Threads * (i + 1) <= kKeys) || tid + Form::Threads * i < count;
    key[i] = held ? index[i] : (LATENT_ATTENTION_WINDOW_KEY | p.ring);
    entry[i] = pages[(key[i] & LATENT_ATTENTION_WINDOW_KEY) != 0 ? 0 : key[i] / SplashKvPageTokens];
  });

  step_softmax<Full>(score, sink, count, lane);
  // A full list's keys k and k + 32 i have slots as far apart.
  threadgroup float *weights = reinterpret_cast<threadgroup float *>(w.work) + sg * Own * kKeys;
  threadgroup float *own_weights = weights + Form::weight(lane);
  step_each<kRows>([&](uint i) STEP_INLINE {
    threadgroup float *weight =
        Full ? own_weights + 32 * i : weights + Form::weight(step_slot(32 * i + lane, count, middle));
    step_each<Own>([&](uint h) STEP_INLINE { weight[h * kKeys] = score[h][i]; });
  });
  threadgroup ulong *own_places = places + Form::place(tid);
  step_each<ThreadKeys>([&](uint i) STEP_INLINE {
    threadgroup ulong *place = Full ? own_places + Form::Threads * i
                                    : places + Form::place(step_slot(tid + Form::Threads * i, count, middle));
    *place = step_place(r.window, r.ring, entry[i], p, key[i]) + r.values * sizeof(bfloat);
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float2 angle[Own];
  Form::sum(w, Full ? kSplitKeys : count - middle, tid, lane, sg, [&]() STEP_INLINE {
    step_each<Own>([&](uint i) STEP_INLINE { angle[i] = step_angle(r.position, frequency[i], p.inverse); });
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // latent_attention_sum's lines, a lane 2 Own values of one of its simdgroup's heads. The compiler does not know that
  // `zero` is one and keeps the first addition, which makes a chain's -0 a 0. It comes first: a sum too small for
  // fp32's normal range ends as a zero with its sign.
  const uint head = lane / (32 / Own), value = lane % (32 / Own) * 2 * Own;
  threadgroup const float2 *part =
      reinterpret_cast<threadgroup const float2 *>(w.parts) + ((sg * Own + head) * kLine + value) / 2;
  const float zero = float(p.splits - kSplits);
  float2 total[Own];
  step_each<Own>([&](uint i) STEP_INLINE {
    const float2 one = part[i], other = part[Form::Heads * (kLine / 2) + i];
    total[i] = step_add(step_add(float2(zero), one), other);
  });
  // select(), not a branch: the compiler would move the sines into it, behind the chains they are to hide in.
  step_each<Own>([&](uint i) STEP_INLINE {
    total[i] = select(total[i], step_turn(total[i], angle[i]), bool2(r.at + 2 * i >= r.tail));
  });
  step_round<Own>(total);
  device bfloat2 *output = reinterpret_cast<device bfloat2 *>(r.output + head * kDim + r.at);
  step_each<Own>([&](uint i) STEP_INLINE { output[i] = bfloat2(bfloat(total[i].x), bfloat(total[i].y)); });
}

// The kernel's parameters: a block, or what latent_attention_step_values_fixed.metal makes them of.
#ifndef FIXED_SHAPES
#define STEP_PARAMS constant LatentStepParams &p [[buffer(10)]]
#define STEP_START
#endif

// A threadgroup per row, Form::Heads heads and 64 latent values. A simdgroup takes the softmax of `Own` heads, and
// rounds the same heads at the end.
template <class Form>
kernel void latent_step_values(device const float *scores [[buffer(0)]], device const bfloat *window [[buffer(1)]],
                         device const SplashKvPage *pages [[buffer(2)]], device const uint *indices [[buffer(3)]],
                         device const uint *counts [[buffer(4)]], device const float *sinks [[buffer(5)]],
                         device const bfloat *ring [[buffer(6)]], device const float *frequencies [[buffer(7)]],
                         device const uint *positions [[buffer(8)]], device bfloat *output [[buffer(9)]],
                         STEP_PARAMS,
                         uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  STEP_START
  constexpr uint Own = Form::Heads * 32 / Form::Threads;
  constexpr uint ThreadKeys = (kKeys + Form::Threads - 1) / Form::Threads;
  threadgroup float4 work_memory[Form::Vectors];
  // Slots past the last key are written and never read.
  threadgroup ulong2 place_memory[ThreadKeys * Form::Threads / 2];
  threadgroup float4 part_memory[kSplits * Form::Heads * kLine / 4];
  const StepWork work{work_memory, place_memory, part_memory};
  const uint row = group.x, first = group.y * Form::Heads, values = group.z * kLine;
  if (row >= p.rows || first >= p.heads || values >= kDim) return;
  const uint tid = sg * 32 + lane;

  // Every load whose address is known, together. Entries of the key list past the row's count are old, so none of them
  // is followed.
  const uint tail = kDim - 2 * p.rope_pairs, at = values + lane % (32 / Own) * 2 * Own;
  device const uint *row_indices = indices + ulong(row) * p.key_stride, *own_indices = row_indices + tid;
  device const float *row_scores = scores + (ulong(row) * p.heads + first + sg * Own) * p.key_stride + lane;
  const uint count = counts[row];
  const uint position = positions[row];
  uint index[ThreadKeys];
  float sink[Own], frequency[Own], score[Own][kRows];
  step_each<ThreadKeys>([&](uint i) STEP_INLINE {
    const bool inside = Form::Threads * (i + 1) <= kKeys;
    index[i] = inside ? own_indices[Form::Threads * i] : row_indices[min(tid + Form::Threads * i, kKeys - 1)];
  });
  step_each<Own>([&](uint i) STEP_INLINE {
    sink[i] = sinks[first + sg * Own + i];
    frequency[i] = frequencies[at + 2 * i >= tail ? (at + 2 * i - tail) / 2 : 0];
  });
  step_each<kRows>([&](uint i) STEP_INLINE {
    step_each<Own>([&](uint h) STEP_INLINE { score[h][i] = row_scores[h * kKeys + 32 * i]; });
  });

  const StepRow r{output + (ulong(row) * p.heads + first + sg * Own) * kDim,
                   reinterpret_cast<ulong>(window),
                   reinterpret_cast<ulong>(ring),
                   count,
                   values,
                   at,
                   tail,
                   float(position)};
  threadgroup ulong *places = reinterpret_cast<threadgroup ulong *>(place_memory);
  if (count == kKeys)
    step_rest<Form, true>(r, pages, p, index, sink, score, frequency, work, places, tid, lane, sg);
  else
    step_rest<Form, false>(r, pages, p, index, sink, score, frequency, work, places, tid, lane, sg);
}
#ifndef FIXED_SHAPES
using LatentStepKernel = void(device const float *, device const bfloat *, device const SplashKvPage *,
                               device const uint *, device const uint *, device const float *, device const bfloat *,
                               device const float *, device const uint *, device bfloat *,
                               constant LatentStepParams &, uint3, uint, uint);
template [[host_name("latent_attention_step_values")]] kernel LatentStepKernel latent_step_values<StepChains<8, 2, 64>>;
#endif
#undef STEP_INLINE
