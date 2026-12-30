#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/logit_key.h"

// Argmax for greedy lanes, a draw after min-p, top-k and top-p for sampled ones. Every reduction runs in a fixed order,
// so that a row selects the same token on every run.

// SPLASH_NO_TOKEN, which pads the stop tokens, is none.
inline bool stop_token(constant uint *stop_tokens, uint token) {
  bool stop = false;
  for (uint place = 0; place < SPLASH_STOP_TOKENS; ++place)
    stop |= token == stop_tokens[place];
  return stop && token != SPLASH_NO_TOKEN;
}

// NaN has no order and -inf no probability; a bit test, which Metal's fast math keeps.
inline bool unselectable_logit(float value) {
  const uint bits = as_type<uint>(value);
  return (bits & 0x7fffffffu) > 0x7f800000u || bits == 0xff800000u;
}

// The row a lane selects from: its logits, the tokens it admits and, once its maximum is known, their softmax weights.
// The logits of a ranked head (ops::HeadRanks) below the row's floor are not all the head's, so none of them counts.
struct TargetRow {
  device const float *logits;
  device const uint *mask;
  bool constrained;
  bool exclude_stop;
  constant uint *stop_tokens;
  uint vocabulary;
  float temperature;
  uint floor;
  float maximum;

  bool admits(uint token) const {
    if (floor != kNoKey && logit_key(logits[token]) < floor)
      return false;
    if (constrained && (mask[token / 32] & (1u << (token % 32))) == 0)
      return false;
    return !exclude_stop || !stop_token(stop_tokens, token);
  }
  bool admits_value(uint token, float value) const {
    if (floor != kNoKey && logit_key(value) < floor)
      return false;
    if (constrained && (mask[token / 32] & (1u << (token % 32))) == 0)
      return false;
    return !exclude_stop || !stop_token(stop_tokens, token);
  }
  float weight(float value) const {
    return exp((value - maximum) / temperature);
  }
};

inline bool samples(constant TargetSamplingParams &params, uint lane) {
  return (params.flags[lane] & SPLASH_LANE_SAMPLES) != 0;
}
// Whether lane `lane` is sampled and has a row `index`; s: the row's index in workspaces and outputs.
inline bool sampled_row(constant TargetSamplingParams &params,
                        device const SplashLaneRows *lane_rows, uint lane, uint index) {
  return index < lane_rows[lane].rows && samples(params, lane);
}
inline uint selected_logits_row(device const SplashLaneRows *lane_rows,
                                uint lane, uint index) {
  return lane_rows[lane].first + index;
}

inline TargetRow selected_row(device const float *logits,
                              device const uint *token_mask,
                              constant TargetSamplingParams &params,
                              device const SplashLaneRows *lane_rows, uint lane,
                              uint index,
                              device const GgufRankedRow *ranks = nullptr) {
  return {logits + ulong(selected_logits_row(lane_rows, lane, index)) *
                       params.vocabulary,
          token_mask + (ulong(lane) * (SPLASH_TARGET_VERIFY_ROWS + 1) +
                        params.mask_row + index) *
                           params.mask_words,
          (params.flags[lane] & SPLASH_LANE_CONSTRAINED) != 0,
          (params.flags[lane] & SPLASH_LANE_EXCLUDES_STOP) != 0,
          params.stop_tokens,
          params.vocabulary,
          params.temperature[lane],
          ranks && params.ranked ? ranks[selected_logits_row(lane_rows, lane, index)].floor : kNoKey,
          0.0f};
}

// The splitmix64 finalizer.
inline ulong noise_hash(ulong value) {
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ul;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebul;
  return value ^ (value >> 31);
}

// The noise of the position `depth` past the lane's first (SPLASH_NOISE_STRIDE).
inline ulong noise_key(constant uint (&noise)[2], uint depth) {
  return noise_hash(as_type<ulong>(uint2(noise[0], noise[1])) + SPLASH_NOISE_STRIDE * depth);
}

// The standard exponential of `token` under `key`: -log(1 - u), whose small values, the likely draws', keep u's bits.
inline float noise_exponential(ulong key, uint token) {
  const uint bits = uint(noise_hash(key ^ 0xd1b54a32d192ed03ul * (ulong(token) + 1)) >> 32);
  const float u = (float(bits) + 0.5f) * 0x1p-32f;
  return u < 0x1p-10f ? u + 0.5f * u * u : -log(max(1.0f - u, 0x1p-25f));
}

// Gives each lane's first selection after its prompt the one-row tree a decode cycle's selection reads.
kernel void decode_sample_first_rows(
    device SplashLaneRows *lane_rows [[buffer(0)]],
    device SplashTreeRow *tree [[buffer(1)]],
    constant SampleFirstRowsParams &params [[buffer(2)]],
    uint lane [[threadgroup_position_in_grid]]) {
  lane_rows[lane] = {params.row[lane], 1};
  tree[params.row[lane]] = {1u, SPLASH_TREE_ROOT, 0};
}

// Combines shares of a row's softmax denominator in order, rescaled to their largest maximum.
template <class Shares>
inline TargetShardMass merge_masses(Shares shares, uint count,
                                    float temperature) {
  TargetShardMass total{-FLT_MAX, 0.0f, 0};
  for (uint index = 0; index < count; ++index)
    total.maximum = max(total.maximum, shares[index].maximum);
  for (uint index = 0; index < count; ++index) {
    const TargetShardMass share = shares[index];
    if (share.sum > 0.0f)
      total.sum +=
          share.sum * exp((share.maximum - total.maximum) / temperature);
    total.admitted += share.admitted;
  }
  return total;
}

// Monotonic logit_key histogram map: uniform quarter-logit interior bins with coarse tail bins so bin order matches key order.
constant constexpr uint kSampleHistLoKey = 0x3E7FFFFFu; // logit_key(-16.0f)
constant constexpr uint kSampleHistHiKey = 0xC2200000u; // logit_key(40.0f)

inline uint sample_hist_bin(float value, uint key) {
  if (key < kSampleHistLoKey)
    return key >> 26;
  if (key >= kSampleHistHiKey)
    return 240u + ((key - kSampleHistHiKey) >> 26);
  int bin = int(floor(value * 4.0f)) + 80;
  // Subnormals may flush to zero under fast math; pin to the sign boundary at 0x80000000.
  if (key < 0x80000000u && bin >= 80)
    bin = 79;
  else if (key >= 0x80000000u && bin < 80)
    bin = 80;
  return uint(clamp(bin, 16, 239));
}

inline uint sample_hist_bin_key(uint key) {
  if (key < kSampleHistLoKey)
    return key >> 26;
  if (key >= kSampleHistHiKey)
    return 240u + ((key - kSampleHistHiKey) >> 26);
  return sample_hist_bin(key_logit(key), key);
}

inline uint sample_hist_lo_key(uint bin) {
  if (bin < 16u)
    return bin << 26;
  if (bin >= 240u)
    return kSampleHistHiKey + ((bin - 240u) << 26);
  return logit_key(float(int(bin) - 80) * 0.25f);
}

// One shard's softmax share and logit_key histogram; skips exp() when the full-vocabulary denominator is unused.
inline void shard_mass(TargetRow row, uint shard, bool need_mass,
                       device TargetSamplingRowScratch &row_scratch,
                       threadgroup TargetShardMass *group_masses,
                       threadgroup atomic_uint (&local_hist)[4][SPLASH_SAMPLE_HIST_BINS],
                       uint thread_index, uint lane, uint simd_group) {
  constexpr uint Shards = SPLASH_TARGET_SAMPLING_SHARDS;
#pragma unroll
  for (uint bank = 0; bank < 4; ++bank)
    atomic_store_explicit(&local_hist[bank][thread_index], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint bank = simd_group & 3u;
  TargetShardMass mass{-FLT_MAX, 0.0f, 0};
  if (!need_mass) {
    const uint slice = ((row.vocabulary + Shards - 1) / Shards + 3) & ~3u;
    const uint begin = min(shard * slice, row.vocabulary);
    const uint finish = min(begin + slice, row.vocabulary);
    const ulong address = reinterpret_cast<ulong>(row.logits + begin);
    const uint head = min(uint(-address & 15) / 4, finish - begin);
    const uint first = begin + head;
    const uint quads = (finish - first) / 4;
    const uint tail = first + quads * 4;
    const auto visit = [&](uint token, float value) {
      if (!row.admits_value(token, value))
        return;
      const uint key = logit_key(value);
      atomic_fetch_add_explicit(&local_hist[bank][sample_hist_bin(value, key)], 1u, memory_order_relaxed);
      if (value > mass.maximum)
        mass.maximum = value;
      ++mass.admitted;
    };
    if (thread_index < head)
      visit(begin + thread_index, row.logits[begin + thread_index]);
    device const float4 *body = reinterpret_cast<device const float4 *>(row.logits + first);
    for (uint q = thread_index; q < quads; q += 256) {
      const float4 values = body[q];
      const uint base = first + 4 * q;
#pragma unroll
      for (uint c = 0; c < 4; ++c)
        visit(base + c, values[c]);
    }
    if (thread_index < finish - tail)
      visit(tail + thread_index, row.logits[tail + thread_index]);
    const float simd_maximum = simd_max(mass.maximum);
    const uint simd_admitted = simd_sum(mass.admitted);
    if (lane == 0)
      group_masses[simd_group] = {simd_maximum, 0.0f, simd_admitted};
  } else {
    for (uint token = shard * 256 + thread_index; token < row.vocabulary;
         token += Shards * 256) {
      const float value = row.logits[token];
      if (!row.admits_value(token, value))
        continue;
      const uint key = logit_key(value);
      atomic_fetch_add_explicit(&local_hist[bank][sample_hist_bin(value, key)], 1u, memory_order_relaxed);
      if (value > mass.maximum) {
        mass.sum =
            mass.sum * exp((mass.maximum - value) / row.temperature) + 1.0f;
        mass.maximum = value;
      } else {
        mass.sum += exp((value - mass.maximum) / row.temperature);
      }
      ++mass.admitted;
    }
    const float simd_maximum = simd_max(mass.maximum);
    const float scaled =
        mass.sum > 0.0f
            ? mass.sum * exp((mass.maximum - simd_maximum) / row.temperature)
            : 0.0f;
    const float simd_total = simd_sum(scaled);
    const uint simd_admitted = simd_sum(mass.admitted);
    if (lane == 0)
      group_masses[simd_group] = {simd_maximum, simd_total, simd_admitted};
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint bin_count = 0;
#pragma unroll
  for (uint b = 0; b < 4; ++b)
    bin_count += atomic_load_explicit(&local_hist[b][thread_index], memory_order_relaxed);
  // Saturated to uint16: parallel gather only tests counts against SPLASH_TARGET_VOCABULARY_THREADS (1024).
  row_scratch.shard_hists[shard][thread_index] = ushort(min(bin_count, 65535u));
  if (thread_index == 0) {
    row_scratch.masses[shard] = merge_masses(group_masses, 8, row.temperature);
    if (shard == 0)
      row_scratch.gathered_count = 0u;
  }
}

kernel void decode_sample_mass_sharded(
    device const float *logits [[buffer(0)]],
    device const uint *token_mask [[buffer(1)]],
    device TargetSamplingRowScratch *partial_masses [[buffer(2)]],
    device const SplashLaneRows *lane_rows [[buffer(3)]],
    device const GgufRankedRow *ranks [[buffer(4)]],
    constant TargetSamplingParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup TargetShardMass group_masses[8];
  threadgroup atomic_uint local_hist[4][SPLASH_SAMPLE_HIST_BINS];
  const uint batch = group.y, index = group.x / SPLASH_TARGET_SAMPLING_SHARDS;
  if (!sampled_row(params, lane_rows, batch, index))
    return;
  const uint shard = group.x % SPLASH_TARGET_SAMPLING_SHARDS;
  const uint s = selected_logits_row(lane_rows, batch, index);
  const TargetRow row = selected_row(logits, token_mask, params, lane_rows, batch, index, ranks);
  const bool need_mass =
      (params.top_p[batch] < 1.0f) &&
      (row.constrained || row.floor != kNoKey ||
       row.vocabulary <= SPLASH_STOP_TOKENS ||
       params.top_k[batch] >= row.vocabulary - SPLASH_STOP_TOKENS);
  shard_mass(row, shard, need_mass, partial_masses[s], group_masses, local_hist,
             thread_index, lane, simd_group);
}

constant constexpr uint kVocabularyThreads = SPLASH_TARGET_VOCABULARY_THREADS;
constant constexpr uint kVocabularySimdgroups = kVocabularyThreads / 32;
// Pivots per pass; in logit order kKeyPivots of them split the keys evenly, the others follow the logits' scale.
constant constexpr uint kPivots = 15;
constant constexpr uint kKeyPivots = 4;

// The key of -infinity, at or below that of every admitted logit.
constant constexpr uint kLowestKey = 0x007fffffu;

// The tokens at or before it have a larger key, or the same key and an id at most last; {kNoKey, 0} lies after all.
struct OrderBoundary {
  uint key;
  uint last;
};

inline bool at_or_before(uint key, uint token, OrderBoundary boundary) {
  return key > boundary.key || (key == boundary.key && token <= boundary.last);
}

// The tie order puts a smaller id first among the tokens of one logit; every other token has kNoKey.
struct LogitOrder {
  static constexpr constant bool by_logit = true;
  uint key(float value, uint) const { return logit_key(value); }
  float logit(uint key) const { return key_logit(key); }
};
struct TieOrder {
  uint tied_key;
  uint vocabulary;
  uint key(float value, uint token) const {
    return logit_key(value) == tied_key ? vocabulary - token : kNoKey;
  }
  static constexpr constant bool by_logit = false;
  float logit(uint) const { return key_logit(tied_key); }
};

// A search keeps the tokens in order until their count or mass exceeds the target.
struct CountTarget {
  static constexpr constant bool by_mass = false;
  uint count;

  bool exceeded(uint measured_count, float) const {
    return measured_count > count;
  }
};
struct MassTarget {
  static constexpr constant bool by_mass = true;
  float mass;

  bool exceeded(uint, float measured_mass) const {
    return measured_mass > mass;
  }
};

// Keys [lo, hi) with the count and mass of the tokens at or above each end: lo's exceed the target, hi's do not.
// A count search leaves the masses as they came in.
struct Bracket {
  uint lo;
  uint hi;
  uint lo_count;
  uint hi_count;
  float lo_mass;
  float hi_mass;

  uint tokens() const { return lo_count - hi_count; }
};

// The last token a search keeps, with the count and mass up to it; ranked: the scratch holds those tokens in order.
struct Selection {
  OrderBoundary last;
  uint count;
  float mass;
  bool ranked;
};

struct VocabularyScratch {
  uint counts[kVocabularySimdgroups][kPivots];
  float masses[kVocabularySimdgroups][kPivots];
  uint total_counts[kPivots];
  float total_masses[kPivots];
  atomic_uint gathered;
  uint keys[kVocabularyThreads];
  uint ids[kVocabularyThreads];
  Selection selection;
};

// Pivots inside [lo, hi): the last kKeyPivots split the keys evenly, which bounds the passes whatever the logits;
// the others step geometrically below the top while the bottom is open, then evenly in logit value.
template <class Order>
inline void place_pivots(Order order, Bracket bracket, float temperature,
                         thread uint (&pivots)[kPivots]) {
  const ulong width = bracket.hi - bracket.lo;
  if (!order.by_logit) {
    for (uint pivot = 0; pivot < kPivots; ++pivot)
      pivots[pivot] = bracket.lo + uint(width * (pivot + 1) / (kPivots + 1));
    return;
  }
  constexpr uint kScaled = kPivots - kKeyPivots;
  const float top = key_logit(bracket.hi - 1);
  const float bottom = key_logit(bracket.lo);
  const bool open = bracket.lo == kLowestKey;
  for (uint pivot = 0; pivot < kScaled; ++pivot) {
    const float value =
        open ? top - temperature * 0.5f * exp2(float(kScaled - 1 - pivot))
             : bottom + (top - bottom) * float(pivot + 1) / float(kScaled + 1);
    pivots[pivot] = clamp(logit_key(value), bracket.lo, bracket.hi - 1);
  }
  for (uint pivot = 0; pivot < kKeyPivots; ++pivot)
    pivots[kScaled + pivot] =
        bracket.lo + uint(width * (pivot + 1) / (kKeyPivots + 1));
}

// The count and, with Masses, the mass of the admitted tokens at or before the floor with at least each pivot's key,
// summed per thread in token order, then over the group in a fixed order.
template <bool Masses, uint Pivots, class Order>
inline void measure_pivots(TargetRow row, Order order, OrderBoundary floor,
                           thread const uint (&pivots)[Pivots],
                           threadgroup VocabularyScratch &scratch,
                           uint thread_index, uint lane, uint simd_group) {
  uint counts[Pivots];
  float masses[Pivots];
  uint lowest = pivots[0];
  for (uint pivot = 0; pivot < Pivots; ++pivot) {
    counts[pivot] = 0;
    if constexpr (Masses)
      masses[pivot] = 0.0f;
    lowest = min(lowest, pivots[pivot]);
  }
  for (uint token = thread_index; token < row.vocabulary;
       token += kVocabularyThreads) {
    const float value = row.logits[token];
    const uint key = order.key(value, token);
    if (key < lowest || !row.admits(token) ||
        !at_or_before(logit_key(value), token, floor))
      continue;
    if constexpr (Masses) {
      const float weight = row.weight(value);
      for (uint pivot = 0; pivot < Pivots; ++pivot) {
        const bool above = key >= pivots[pivot];
        counts[pivot] += above ? 1u : 0u;
        masses[pivot] += above ? weight : 0.0f;
      }
    } else {
      for (uint pivot = 0; pivot < Pivots; ++pivot)
        counts[pivot] += key >= pivots[pivot] ? 1u : 0u;
    }
  }
  for (uint pivot = 0; pivot < Pivots; ++pivot) {
    const uint count = simd_sum(counts[pivot]);
    if (lane == 0)
      scratch.counts[simd_group][pivot] = count;
    if constexpr (Masses) {
      const float mass = simd_sum(masses[pivot]);
      if (lane == 0)
        scratch.masses[simd_group][pivot] = mass;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < Pivots) {
    uint count = 0;
    for (uint simd = 0; simd < kVocabularySimdgroups; ++simd)
      count += scratch.counts[simd][thread_index];
    scratch.total_counts[thread_index] = count;
    if constexpr (Masses) {
      float mass = 0.0f;
      for (uint simd = 0; simd < kVocabularySimdgroups; ++simd)
        mass += scratch.masses[simd][thread_index];
      scratch.total_masses[thread_index] = mass;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

struct Measure {
  uint count;
  float mass;
};
inline Measure measure_at_or_above(TargetRow row, OrderBoundary floor,
                                   uint key,
                                   threadgroup VocabularyScratch &scratch,
                                   uint thread_index, uint lane,
                                   uint simd_group) {
  const uint pivots[1] = {key};
  measure_pivots<true>(row, LogitOrder{}, floor, pivots, scratch,
                       thread_index, lane, simd_group);
  const Measure measure{scratch.total_counts[0], scratch.total_masses[0]};
  // Every thread reads the totals before the next pass rewrites them.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return measure;
}

// Narrows the bracket until it holds at most one token per thread or a single key.
template <class Order, class Target>
inline Bracket narrow(TargetRow row, Order order, OrderBoundary floor,
                      Bracket bracket, Target target,
                      threadgroup VocabularyScratch &scratch,
                      uint thread_index, uint lane, uint simd_group) {
  while (bracket.tokens() > kVocabularyThreads &&
         bracket.hi - bracket.lo > 1) {
    uint pivots[kPivots];
    place_pivots(order, bracket, row.temperature, pivots);
    measure_pivots<Target::by_mass>(row, order, floor, pivots, scratch,
                                    thread_index, lane, simd_group);
    // A pivot at lo never becomes hi: lo's measure may come from another sum, and rounding must not empty the bracket.
    for (uint pivot = 0; pivot < kPivots; ++pivot) {
      const uint count = scratch.total_counts[pivot];
      const float mass = Target::by_mass ? scratch.total_masses[pivot] : 0.0f;
      if (target.exceeded(count, mass)) {
        if (pivots[pivot] >= bracket.lo) {
          bracket.lo = pivots[pivot];
          bracket.lo_count = count;
          if (Target::by_mass)
            bracket.lo_mass = mass;
        }
      } else if (pivots[pivot] > bracket.lo && pivots[pivot] < bracket.hi) {
        bracket.hi = pivots[pivot];
        bracket.hi_count = count;
        if (Target::by_mass)
          bracket.hi_mass = mass;
      }
    }
    // Every thread reads the totals before the next pass rewrites them.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return bracket;
}

// The last token kept in a bracket of at most one token per thread, whose tokens are gathered and ranked;
// a count search in logit order gathers every token from lo up where they fit, which leaves them ranked.
template <class Order, class Target>
inline Selection resolve(TargetRow row, Order order, OrderBoundary floor,
                         Bracket bracket, Target target,
                         threadgroup VocabularyScratch &scratch,
                         uint thread_index, uint lane, uint simd_group) {
  constexpr bool unmeasured = Order::by_logit && !Target::by_mass;
  const bool ranked = unmeasured && bracket.lo_count <= kVocabularyThreads;
  const bool measures = unmeasured && !ranked;
  if (thread_index == 0)
    atomic_store_explicit(&scratch.gathered, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float above = 0.0f;
  for (uint token = thread_index; token < row.vocabulary;
       token += kVocabularyThreads) {
    const float value = row.logits[token];
    const uint key = order.key(value, token);
    if (key < bracket.lo || !row.admits(token) ||
        !at_or_before(logit_key(value), token, floor))
      continue;
    if (!ranked && key >= bracket.hi) {
      if (measures)
        above += row.weight(value);
      continue;
    }
    const uint slot = atomic_fetch_add_explicit(&scratch.gathered, 1u,
                                                memory_order_relaxed);
    if (slot < kVocabularyThreads) {
      scratch.keys[slot] = key;
      scratch.ids[slot] = token;
    }
  }
  if (measures) {
    above = simd_sum(above);
    if (lane == 0)
      scratch.masses[simd_group][0] = above;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint gathered = min(atomic_load_explicit(&scratch.gathered,
                                                 memory_order_relaxed),
                            kVocabularyThreads);
  uint key = 0;
  uint id = 0;
  uint rank = 0;
  if (thread_index < gathered) {
    key = scratch.keys[thread_index];
    id = scratch.ids[thread_index];
    for (uint other = 0; other < gathered; ++other) {
      const uint other_key = scratch.keys[other];
      rank += other_key > key || (other_key == key && scratch.ids[other] < id)
                  ? 1u
                  : 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < gathered) {
    scratch.keys[rank] = key;
    scratch.ids[rank] = id;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    uint count = ranked ? 0 : bracket.hi_count;
    float mass = ranked ? 0.0f : bracket.hi_mass;
    if (measures) {
      mass = 0.0f;
      for (uint simd = 0; simd < kVocabularySimdgroups; ++simd)
        mass += scratch.masses[simd][0];
    }
    // Rounding may leave a mass target unreached: keep the whole bracket.
    Selection selection{{bracket.lo, 0xffffffffu},
                        bracket.lo_count,
                        Target::by_mass ? bracket.lo_mass : mass,
                        ranked};
    for (uint index = 0; index < gathered; ++index) {
      count += 1;
      mass += row.weight(order.logit(scratch.keys[index]));
      selection = {{scratch.keys[index], scratch.ids[index]}, count, mass,
                   ranked};
      if (target.exceeded(count, mass))
        break;
    }
    scratch.selection = selection;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return scratch.selection;
}

template <class Target>
inline Selection select_last(TargetRow row, OrderBoundary floor,
                             Bracket bracket, Target target,
                             threadgroup VocabularyScratch &scratch,
                             uint thread_index, uint lane, uint simd_group) {
  bracket = narrow(row, LogitOrder{}, floor, bracket, target, scratch,
                   thread_index, lane, simd_group);
  if (bracket.tokens() <= kVocabularyThreads)
    return resolve(row, LogitOrder{}, floor, bracket, target, scratch,
                   thread_index, lane, simd_group);
  // More tokens tie at one logit than a group gathers: keep the first ones by id, each of the same weight.
  const uint ties = bracket.tokens();
  const float weight = row.weight(key_logit(bracket.lo));
  float above;
  uint keep;
  if constexpr (Target::by_mass) {
    above = bracket.hi_mass;
    keep = 1u + uint(clamp((target.mass - above) / weight, 0.0f,
                           float(ties - 1)));
  } else {
    above = measure_at_or_above(row, floor, bracket.hi, scratch, thread_index,
                                lane, simd_group)
                .mass;
    keep = target.count + 1 - bracket.hi_count;
  }
  uint last = bracket.lo == floor.key ? floor.last : 0xffffffffu;
  if (keep < ties) {
    const TieOrder order{bracket.lo, row.vocabulary};
    const CountTarget first{keep - 1};
    Bracket tied{1, row.vocabulary + 1, ties, 0, 0.0f, 0.0f};
    tied = narrow(row, order, floor, tied, first, scratch, thread_index, lane,
                  simd_group);
    last = resolve(row, order, floor, tied, first, scratch, thread_index, lane,
                   simd_group)
               .last.last;
  }
  return {{bracket.lo, last}, bracket.hi_count + keep,
          above + float(keep) * weight, false};
}

// The last token after min_p, then top_k, then top_p of the mass those two keep; the row's floor when all stay.
inline OrderBoundary distribution_end(TargetRow row, float min_p, uint top_k,
                                      float top_p, float mass, uint admitted,
                                      threadgroup VocabularyScratch &scratch,
                                      uint thread_index, uint lane,
                                      uint simd_group) {
  OrderBoundary end{row.floor, 0xffffffffu};
  Bracket bracket{kLowestKey, logit_key(row.maximum) + 1, admitted, 0, mass,
                  0.0f};
  if (min_p > 0.0f) {
    // Tokens at or above maximum + temperature * log(min_p) stay, the heaviest always.
    const uint lowest = logit_key(
        min(row.maximum + row.temperature * log(min_p), row.maximum));
    const Measure kept = measure_at_or_above(row, end, lowest, scratch,
                                             thread_index, lane, simd_group);
    if (kept.count < admitted) {
      end = {lowest, 0xffffffffu};
      bracket.lo = lowest;
      bracket.lo_count = kept.count;
      bracket.lo_mass = kept.mass;
    }
  }
  if (top_k < row.vocabulary && top_k <= bracket.lo_count) {
    // A min_p cut ends on a whole key, which the bracket bounds from below, so this search needs no floor.
    const Selection top = select_last(row, {kNoKey, 0}, bracket,
                                      CountTarget{top_k - 1}, scratch,
                                      thread_index, lane, simd_group);
    end = top.last;
    if (top.ranked && top_p < 1.0f) {
      // Every thread reads the selection before the walk rewrites it.
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (thread_index == 0) {
        // Rounding may leave the nucleus unreached: keep the whole top-k.
        const float nucleus = top_p * top.mass;
        float walked = 0.0f;
        for (uint index = 0; index < top.count; ++index) {
          walked += row.weight(key_logit(scratch.keys[index]));
          if (walked > nucleus) {
            end = {scratch.keys[index], scratch.ids[index]};
            break;
          }
        }
        scratch.selection.last = end;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      return scratch.selection.last;
    }
    bracket.lo = end.key;
    bracket.lo_count = top.count;
    bracket.lo_mass = top.mass;
  }
  if (top_p < 1.0f)
    end = select_last(row, end, bracket, MassTarget{top_p * bracket.lo_mass},
                      scratch, thread_index, lane, simd_group)
              .last;
  return end;
}

inline void search_row(TargetRow row, device const TargetShardMass *masses,
                       float min_p, uint top_k, float top_p,
                       device TargetVocabularyRow &record,
                       threadgroup VocabularyScratch &scratch,
                       uint thread_index, uint lane, uint simd_group) {
  const TargetShardMass merged =
      merge_masses(masses, SPLASH_TARGET_SAMPLING_SHARDS, row.temperature);
  row.maximum = merged.maximum;
  const OrderBoundary end =
      distribution_end(row, min_p, top_k, top_p, merged.sum, merged.admitted,
                       scratch, thread_index, lane, simd_group);
  if (thread_index == 0)
    record = {merged.maximum, end.key, end.last};
}

// Merges shard histograms in threadgroup memory and picks the tightest suffix within kVocabularyThreads.
inline TargetGatherState sample_gather_state(
    device const TargetSamplingRowScratch &row_scratch,
    constant TargetSamplingParams &params, uint batch,
    threadgroup uint *hist, threadgroup uint *suffix,
    threadgroup uint *sg_totals, threadgroup TargetGatherState &shared_state,
    uint thread_index, uint lane, uint simd_group) {
  uint sum = 0;
#pragma unroll
  for (uint sh = 0; sh < SPLASH_TARGET_SAMPLING_SHARDS; ++sh)
    sum += uint(row_scratch.shard_hists[sh][thread_index]);
  hist[thread_index] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint b_rev = (SPLASH_SAMPLE_HIST_BINS - 1u) - thread_index;
  const uint sg_pre = simd_prefix_inclusive_sum(hist[b_rev]);
  if (lane == 31u)
    sg_totals[simd_group] = sg_pre;
  suffix[b_rev] = sg_pre;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint offset = 0;
  for (uint g = 0; g < simd_group; ++g)
    offset += sg_totals[g];
  suffix[b_rev] += offset;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (thread_index == 0) {
    const float temp = params.temperature[batch];
    const TargetShardMass merged =
        merge_masses(row_scratch.masses, SPLASH_TARGET_SAMPLING_SHARDS, temp);
    const float min_p = params.min_p[batch];
    const float top_p = params.top_p[batch];
    const uint top_k = params.top_k[batch];
    uint min_p_lowest = kLowestKey;
    uint min_p_active = 0;
    uint b_min = 0;
    uint fallback = 0;
    uint threshold_key = kLowestKey;
    // Delegate non-finite rows, extreme upper-bin (+inf/NaN) values, and unfiltered full-vocab sampling to stock.
    if (hist[SPLASH_SAMPLE_HIST_BINS - 1u] > 0u || !isfinite(merged.maximum) ||
        !isfinite(merged.sum) || merged.maximum == -FLT_MAX || merged.admitted == 0u ||
        (min_p == 0.0f && top_k >= params.vocabulary && top_p >= 1.0f)) {
      fallback = 1u;
    } else {
      if (min_p > 0.0f) {
        min_p_lowest = logit_key(min(merged.maximum + temp * log(min_p), merged.maximum));
        b_min = sample_hist_bin_key(min_p_lowest);
        const bool subsumed =
            (top_k < params.vocabulary && b_min < SPLASH_SAMPLE_HIST_BINS - 1u &&
             suffix[b_min + 1u] >= top_k);
        if (!subsumed)
          min_p_active = 1u;
      }
      if (top_k < params.vocabulary && top_k <= kVocabularyThreads && !min_p_active) {
        uint b_lo = SPLASH_SAMPLE_HIST_BINS;
        for (uint b = SPLASH_SAMPLE_HIST_BINS; b-- > 0;) {
          if (suffix[b] >= top_k) {
            b_lo = b;
            break;
          }
        }
        if (b_lo < SPLASH_SAMPLE_HIST_BINS && suffix[b_lo] <= kVocabularyThreads)
          threshold_key = sample_hist_lo_key(b_lo);
        else
          fallback = 1u;
      } else if (min_p_active && suffix[b_min] <= kVocabularyThreads) {
        threshold_key = min_p_lowest;
      } else {
        uint b_cut = SPLASH_SAMPLE_HIST_BINS;
        for (uint b = 0; b < SPLASH_SAMPLE_HIST_BINS; ++b) {
          if (suffix[b] <= kVocabularyThreads) {
            b_cut = b;
            break;
          }
        }
        if (b_cut >= SPLASH_SAMPLE_HIST_BINS || suffix[b_cut] == 0u) {
          fallback = 1u;
        } else {
          threshold_key = sample_hist_lo_key(b_cut);
          if (min_p_active && min_p_lowest > threshold_key)
            threshold_key = min_p_lowest;
          if (top_k < params.vocabulary && top_k > suffix[b_cut])
            fallback = 1u;
        }
      }
    }
    shared_state = {threshold_key, min_p_lowest, min_p_active, fallback,
                    merged.maximum, merged.sum, merged.admitted,
                    SPLASH_SAMPLE_FALLBACK_TOKEN};
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return shared_state;
}

// Gathers candidates across every shard in parallel; falls back when more than kVocabularyThreads survive.
kernel void decode_sample_gather_sharded(
    device const float *logits [[buffer(0)]],
    device const uint *token_mask [[buffer(1)]],
    device TargetSamplingRowScratch *partial_masses [[buffer(2)]],
    device const SplashLaneRows *lane_rows [[buffer(3)]],
    device const GgufRankedRow *ranks [[buffer(4)]],
    constant TargetSamplingParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint hist[SPLASH_SAMPLE_HIST_BINS];
  threadgroup uint suffix[SPLASH_SAMPLE_HIST_BINS];
  threadgroup uint sg_totals[8];
  threadgroup TargetGatherState shared_state;
  threadgroup uint sg_counts[8];
  threadgroup float sg_masses[8];
  const uint batch = group.y, index = group.x / SPLASH_TARGET_SAMPLING_SHARDS;
  if (!sampled_row(params, lane_rows, batch, index))
    return;
  const uint shard = group.x % SPLASH_TARGET_SAMPLING_SHARDS;
  const uint s = selected_logits_row(lane_rows, batch, index);
  device TargetSamplingRowScratch &row_scratch = partial_masses[s];
  const TargetGatherState st = sample_gather_state(
      row_scratch, params, batch, hist, suffix, sg_totals, shared_state,
      thread_index, lane, simd_group);
  if (shard == 0 && thread_index == 0)
    row_scratch.state = st;
  if (st.fallback)
    return;

  const uint threshold_key = st.threshold_key;
  const uint min_p_lowest = st.min_p_lowest;
  const bool min_p_active = st.min_p_active != 0u;
  TargetRow row = selected_row(logits, token_mask, params, lane_rows, batch, index, ranks);
  row.maximum = st.maximum;

  constexpr uint Shards = SPLASH_TARGET_SAMPLING_SHARDS;
  const uint slice = ((row.vocabulary + Shards - 1) / Shards + 3) & ~3u;
  const uint begin = min(shard * slice, row.vocabulary);
  const uint finish = min(begin + slice, row.vocabulary);
  const ulong address = reinterpret_cast<ulong>(row.logits + begin);
  const uint head = min(uint(-address & 15) / 4, finish - begin);
  const uint first = begin + head;
  const uint quads = (finish - first) / 4;
  const uint tail = first + quads * 4;

  device atomic_uint *count_ptr = reinterpret_cast<device atomic_uint *>(&row_scratch.gathered_count);
  uint local_minp_count = 0;
  float local_minp_mass = 0.0f;

  const auto visit = [&](uint token, float value) {
    const uint key = logit_key(value);
    const bool above_gather = key >= threshold_key;
    const bool above_minp = min_p_active && key >= min_p_lowest;
    if (!above_gather && !above_minp)
      return;
    if (!row.admits_value(token, value))
      return;
    if (above_minp) {
      ++local_minp_count;
      local_minp_mass += row.weight(value);
    }
    if (above_gather) {
      const uint slot = atomic_fetch_add_explicit(count_ptr, 1u, memory_order_relaxed);
      if (slot < kVocabularyThreads) {
        row_scratch.gathered_keys[slot] = key;
        row_scratch.gathered_ids[slot] = token;
      }
    }
  };
  if (thread_index < head)
    visit(begin + thread_index, row.logits[begin + thread_index]);
  device const float4 *body = reinterpret_cast<device const float4 *>(row.logits + first);
  for (uint q = thread_index; q < quads; q += 256) {
    const float4 values = body[q];
    const uint base = first + 4 * q;
#pragma unroll
    for (uint c = 0; c < 4; ++c)
      visit(base + c, values[c]);
  }
  if (thread_index < finish - tail)
    visit(tail + thread_index, row.logits[tail + thread_index]);

  if (min_p_active) {
    const uint sc = simd_sum(local_minp_count);
    const float sm = simd_sum(local_minp_mass);
    if (lane == 0) {
      sg_counts[simd_group] = sc;
      sg_masses[simd_group] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0) {
      uint tc = 0;
      float tm = 0.0f;
      for (uint g = 0; g < 8; ++g) {
        tc += sg_counts[g];
        tm += sg_masses[g];
      }
      row_scratch.min_p_shards[shard] = {tc, tm};
    }
  }
}

// Parallel threadgroup bitonic sort in descending (key, -id) order for up to 1024 gathered candidates.
inline void sample_bitonic_sort_desc(threadgroup uint *keys, threadgroup uint *ids,
                                     uint gathered, uint tid) {
  uint n = 1u;
  while (n < gathered)
    n <<= 1;
  if (tid >= gathered && tid < n) {
    keys[tid] = kNoKey;
    ids[tid] = SPLASH_NO_TOKEN;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint size = 2u; size <= n; size <<= 1) {
    const bool ascending = (tid & size) != 0u;
    for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
      const uint partner = tid ^ stride;
      if (tid < n && partner > tid) {
        const uint k0 = keys[tid], i0 = ids[tid];
        const uint k1 = keys[partner], i1 = ids[partner];
        const bool k0_better = (k0 > k1) || (k0 == k1 && i0 < i1);
        if (ascending ? k0_better : !k0_better) {
          keys[tid] = k1;
          ids[tid] = i1;
          keys[partner] = k0;
          ids[partner] = i0;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

struct FinalizeScratch {
  uint keys[kVocabularyThreads];
  uint ids[kVocabularyThreads];
  float sg_best[kVocabularySimdgroups];
  uint sg_idx[kVocabularySimdgroups];
  OrderBoundary end;
  uint keep_count;
  uint fallback;
};

// Sorts the <= 1024 gathered candidates in threadgroup memory, applies exact min-p/top-k/top-p, and draws directly.
kernel void decode_sample_finalize_draw(
    device const float *logits [[buffer(0)]],
    device TargetSamplingRowScratch *partial_masses [[buffer(1)]],
    device TargetVocabularyRow *vocabulary_rows [[buffer(2)]],
    device const SplashLaneRows *lane_rows [[buffer(3)]],
    device const SplashTreeRow *tree [[buffer(4)]],
    device const GgufRankedRow *ranks [[buffer(5)]],
    constant TargetSamplingParams &params [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup FinalizeScratch scratch;
  const uint batch = group.y, index = group.x;
  if (!sampled_row(params, lane_rows, batch, index))
    return;
  const uint s = selected_logits_row(lane_rows, batch, index);
  device TargetSamplingRowScratch &row_scratch = partial_masses[s];
  const TargetGatherState st = row_scratch.state;
  const uint gathered = row_scratch.gathered_count;
  if (st.fallback || gathered == 0u || gathered > kVocabularyThreads) {
    if (thread_index == 0) {
      row_scratch.state.fallback = 1u;
      row_scratch.state.direct_token = SPLASH_SAMPLE_FALLBACK_TOKEN;
    }
    return;
  }

  if (thread_index < gathered) {
    scratch.keys[thread_index] = row_scratch.gathered_keys[thread_index];
    scratch.ids[thread_index] = row_scratch.gathered_ids[thread_index];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (gathered <= 64u) {
    uint key = 0, id = 0, rank = 0;
    if (thread_index < gathered) {
      key = scratch.keys[thread_index];
      id = scratch.ids[thread_index];
      for (uint other = 0; other < gathered; ++other) {
        const uint other_key = scratch.keys[other];
        rank += other_key > key || (other_key == key && scratch.ids[other] < id) ? 1u : 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index < gathered) {
      scratch.keys[rank] = key;
      scratch.ids[rank] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    sample_bitonic_sort_desc(scratch.keys, scratch.ids, gathered, thread_index);
  }

  const float temp = params.temperature[batch];
  const float top_p = params.top_p[batch];
  const uint top_k = params.top_k[batch];
  const uint floor = ranks && params.ranked ? ranks[s].floor : kNoKey;
  if (thread_index == 0) {
    uint avail_count = st.total_admitted;
    float avail_mass = st.total_mass;
    OrderBoundary end{floor, SPLASH_NO_TOKEN};
    if (st.min_p_active) {
      uint mc = 0;
      float mm = 0.0f;
      for (uint sh = 0; sh < SPLASH_TARGET_SAMPLING_SHARDS; ++sh) {
        mc += row_scratch.min_p_shards[sh].count;
        mm += row_scratch.min_p_shards[sh].mass;
      }
      if (mc < st.total_admitted) {
        avail_count = mc;
        avail_mass = mm;
        end = {st.min_p_lowest, SPLASH_NO_TOKEN};
      }
    }
    uint fb = 0;
    uint keep = gathered;
    if (top_k < params.vocabulary && top_k <= avail_count) {
      if (top_k > gathered) {
        fb = 1u;
      } else {
        float top_mass = 0.0f;
        for (uint i = 0; i < top_k; ++i)
          top_mass += exp((key_logit(scratch.keys[i]) - st.maximum) / temp);
        end = {scratch.keys[top_k - 1u], scratch.ids[top_k - 1u]};
        keep = top_k;
        if (top_p < 1.0f) {
          const float nucleus = top_p * top_mass;
          float walked = 0.0f;
          for (uint i = 0; i < top_k; ++i) {
            walked += exp((key_logit(scratch.keys[i]) - st.maximum) / temp);
            if (walked > nucleus) {
              end = {scratch.keys[i], scratch.ids[i]};
              keep = i + 1u;
              break;
            }
          }
        }
      }
    } else if (top_p < 1.0f) {
      const float nucleus = top_p * avail_mass;
      float walked = 0.0f;
      bool reached = false;
      for (uint i = 0; i < gathered; ++i) {
        walked += exp((key_logit(scratch.keys[i]) - st.maximum) / temp);
        end = {scratch.keys[i], scratch.ids[i]};
        keep = i + 1u;
        if (walked > nucleus) {
          reached = true;
          break;
        }
      }
      if (!reached && gathered < avail_count)
        fb = 1u;
    } else if (gathered < avail_count) {
      fb = 1u;
    }
    scratch.end = end;
    scratch.keep_count = keep;
    scratch.fallback = fb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (scratch.fallback) {
    if (thread_index == 0) {
      row_scratch.state.fallback = 1u;
      row_scratch.state.direct_token = SPLASH_SAMPLE_FALLBACK_TOKEN;
    }
    return;
  }

  const uint keep = scratch.keep_count;
  const ulong nkey = noise_key(params.noise[batch], tree[s].depth);
  device const float *row_logits = logits + ulong(s) * params.vocabulary;
  float best = -INFINITY;
  uint best_idx = SPLASH_NO_TOKEN;
  if (thread_index < keep) {
    const uint tok = scratch.ids[thread_index];
    const float raw = row_logits[tok];
    if (!unselectable_logit(raw)) {
      best = exp((raw - st.maximum) / temp) / noise_exponential(nkey, tok);
      best_idx = tok;
    }
  }
  const float sg_best = simd_max(best);
  const uint sg_idx = simd_min(best == sg_best ? best_idx : SPLASH_NO_TOKEN);
  if (lane == 0) {
    scratch.sg_best[simd_group] = sg_best;
    scratch.sg_idx[simd_group] = sg_idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) {
    const float value = scratch.sg_best[lane];
    const float group_best = simd_max(value);
    const uint group_idx = simd_min(value == group_best ? scratch.sg_idx[lane] : SPLASH_NO_TOKEN);
    if (lane == 0) {
      vocabulary_rows[s] = {st.maximum, scratch.end.key, scratch.end.last};
      row_scratch.state.fallback = 0u;
      row_scratch.state.direct_token = group_idx;
    }
  }
}

kernel void decode_sample_vocabulary_search(
    device const float *logits [[buffer(0)]],
    device const uint *token_mask [[buffer(1)]],
    device const TargetSamplingRowScratch *partial_masses [[buffer(2)]],
    device TargetVocabularyRow *vocabulary_rows [[buffer(3)]],
    device const SplashLaneRows *lane_rows [[buffer(4)]],
    device const GgufRankedRow *ranks [[buffer(5)]],
    constant TargetSamplingParams &params [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup VocabularyScratch scratch;
  const uint batch = group.y, index = group.x;
  if (!sampled_row(params, lane_rows, batch, index))
    return;
  const uint s = selected_logits_row(lane_rows, batch, index);
  if (!partial_masses[s].state.fallback)
    return;
  search_row(selected_row(logits, token_mask, params, lane_rows, batch, index, ranks),
             partial_masses[s].masses,
             params.min_p[batch], params.top_k[batch], params.top_p[batch],
             vocabulary_rows[s], scratch, thread_index, lane, simd_group);
}

// Saturates, so that no rewritten logit is infinite; an unselectable one stays, or it would become selectable.
inline float penalize_logit(float value, uint count, float repetition,
                            float repetition_inverse, float presence,
                            float frequency) {
  if (unselectable_logit(value))
    return value;
  value *= value > 0.0f ? repetition_inverse : repetition;
  if (count)
    value -= frequency * float(count) + presence;
  return clamp(value, -FLT_MAX, FLT_MAX);
}

// Rewrites a penalized entry's rows, one thread per token: bit r of drafted is set when verify row r holds the token,
// and a row counts the bits of its ancestors but its anchor on top of the table's count.
kernel void decode_sample_penalize(
    device float *logits [[buffer(0)]], device const uint *words [[buffer(1)]],
    device const uint *input_tokens [[buffer(2)]],
    device const SplashTreeRow *tree [[buffer(3)]],
    device const SplashLaneRows *lane_rows [[buffer(4)]],
    constant SamplingPenaltyParams &params [[buffer(5)]],
    uint2 position [[thread_position_in_grid]]) {
  const uint token = position.x;
  const uint entry = position.y;
  if (token >= params.vocabulary || entry >= params.entries)
    return;
  const SplashLaneRows lane = lane_rows[params.lane[entry]];
  const uint rows = lane.rows;
  device const uint *inputs = input_tokens + lane.first;
  uint drafted = 0;
  for (uint row = 1; row < rows; ++row)
    drafted |= uint(inputs[row] == token) << row;
  const uint word =
      words[ulong(params.table_row[entry]) * params.vocabulary + token];
  if (!word && !drafted)
    return;
  device float *column = logits + ulong(lane.first) * params.vocabulary + token;
  for (uint row = 0; row < rows; ++row) {
    const uint path = tree[lane.first + row].ancestors;
    const uint count = (word & SPLASH_PENALTY_COUNT_MASK) + popcount(drafted & path & ~1u);
    if (!count && !(word & SPLASH_PENALTY_PROMPT_BIT))
      continue;
    device float &logit = column[ulong(row) * params.vocabulary];
    logit = penalize_logit(logit, count, params.repetition[entry],
                           params.repetition_inverse[entry],
                           params.presence[entry], params.frequency[entry]);
  }
}

// Sets each lane's excluded token to -inf, after the penalties, in the rows whose context ends with the tokens before
// it: the row's path past its anchor holds the last of them, the lane's tokens the ones before.
kernel void decode_sample_exclude(
    device float *logits [[buffer(0)]],
    device const SplashLaneRows *lane_rows [[buffer(1)]],
    device const uint *input_tokens [[buffer(2)]],
    device const SplashTreeRow *tree [[buffer(3)]],
    constant ExcludedTokenParams &params [[buffer(4)]],
    uint lane [[threadgroup_position_in_grid]]) {
  const uint token = params.token[lane];
  if (token >= params.vocabulary)
    return;
  const uint length = params.length[lane];
  constant uint *after = params.after[lane];
  const SplashLaneRows rows = lane_rows[lane];
  for (uint row = 0; row < rows.rows; ++row) {
    const uint path = tree[rows.first + row].ancestors & ~1u;
    const uint depth = popcount(path);
    // The path holds the last `held` of the tokens to follow.
    const uint held = min(depth, length);
    bool follows = (params.read[lane] >> (length - held)) & 1u;
    uint at = 0;
    for (uint walk = path; walk && follows; walk &= walk - 1, ++at)
      follows = at + held < depth || input_tokens[rows.first + ctz(walk)] == after[length - depth + at];
    if (follows)
      logits[ulong(rows.first + row) * params.vocabulary + token] = -INFINITY;
  }
}

inline bool top_beats(float value, uint token, float other, uint other_token) {
  return value > other || (value == other && token < other_token);
}

// The caller has checked the entry against the last slot; the unrolled shift keeps every index static.
inline void top16_insert(thread float (&values)[16], thread uint (&ids)[16],
                         float value, uint token) {
#pragma clang loop unroll(full)
  for (uint slot = 15; slot > 0; --slot) {
    bool here = top_beats(value, token, values[slot], ids[slot]);
    bool above = top_beats(value, token, values[slot - 1], ids[slot - 1]);
    values[slot] = here ? (above ? values[slot - 1] : value) : values[slot];
    ids[slot] = here ? (above ? ids[slot - 1] : token) : ids[slot];
  }
  bool top = top_beats(value, token, values[0], ids[0]);
  values[0] = top ? value : values[0];
  ids[0] = top ? token : ids[0];
}

template <uint Count>
inline void top_pop(thread float (&values)[Count], thread uint (&ids)[Count]) {
#pragma clang loop unroll(full)
  for (uint slot = 0; slot + 1 < Count; ++slot) {
    values[slot] = values[slot + 1];
    ids[slot] = ids[slot + 1];
  }
  values[Count - 1] = -INFINITY;
  ids[Count - 1] = 0xffffffffu;
}

// (value desc, id asc), so ties and the empty sentinel (-inf, ~0u) resolve the same way everywhere.
inline void simd_best_head(float value, uint token, thread float &best,
                           thread uint &best_token) {
  best = simd_max(value);
  best_token = simd_min(value == best ? token : 0xffffffffu);
}

// Inserts a threadgroup's share of `tokens` logits into its threads' sorted top-16 lists; `threshold`, the 16th largest
// of the threads' maxima, bounds the top-16 from below, so only the tokens above it are inserted.
inline void top16_scan(device const float *logits, ulong start, uint token, uint tokens, uint thread_index,
                       thread float (&values)[SPLASH_DRAFT_CANDIDATES], thread uint (&ids)[SPLASH_DRAFT_CANDIDATES],
                       thread float &threshold) {
  constexpr uint K = SPLASH_DRAFT_CANDIDATES;
  constexpr uint VectorTokens = 4, ChunkVectors = 16;
  // Vector loads need 16-byte alignment, so the run's head and tail are scalar; the logits binding must be aligned too.
  const uint head = min(uint((VectorTokens - start % VectorTokens) % VectorTokens), tokens);
  const uint vectors = (tokens - head) / VectorTokens;
  const uint tail_begin = head + vectors * VectorTokens;
  device const float *row = logits + start;
  device const float4 *vector_row = reinterpret_cast<device const float4 *>(row + head);
  if (thread_index < head) {
    const float value = row[thread_index];
    if (top_beats(value, token + thread_index, values[K - 1], ids[K - 1]))
      top16_insert(values, ids, value, token + thread_index);
  }
  if (thread_index < tokens - tail_begin) {
    const uint column = tail_begin + thread_index;
    const float value = row[column];
    if (top_beats(value, token + column, values[K - 1], ids[K - 1]))
      top16_insert(values, ids, value, token + column);
  }
  for (uint chunk = 0; chunk < vectors; chunk += 256 * ChunkVectors) {
    float4 loaded[ChunkVectors];
    float best = -INFINITY;
    for (uint i = 0; i < ChunkVectors; ++i) {
      uint index = chunk + thread_index + i * 256;
      loaded[i] = index < vectors ? vector_row[index] : float4(0.0f);
      if (index < vectors) {
        for (uint j = 0; j < VectorTokens; ++j)
          if (loaded[i][j] > best)
            best = loaded[i][j];
      }
    }
    // The 16th largest thread maximum, -infinity while fewer than sixteen threads hold a token.
    uint above = 0;
    for (ushort other = 0; other < 32; ++other)
      above += simd_shuffle(best, other) > best ? 1u : 0u;
    threshold = max(threshold, simd_min(above < K ? best : INFINITY));

    for (uint i = 0; i < ChunkVectors; ++i) {
      uint index = chunk + thread_index + i * 256;
      if (index >= vectors)
        continue;
      const uint first = token + head + index * VectorTokens;
      for (uint j = 0; j < VectorTokens; ++j) {
        float value = loaded[i][j];
        if (value >= threshold &&
            top_beats(value, first + j, values[K - 1], ids[K - 1]))
          top16_insert(values, ids, value, first + j);
      }
    }
  }
}

// One shard of a proposal row's tokens; the total order makes its top-16 the same whatever the shards and threads.
kernel void draft_select_top16_sharded(
    device const float *logits [[buffer(0)]],
    device uint *partial_ids [[buffer(1)]],
    device float *partial_values [[buffer(2)]],
    constant SelectorBatchParams &params [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint K = SPLASH_DRAFT_CANDIDATES;
  const uint shards = params.shards, positions = params.positions;
  uint batch = group / (positions * shards);
  uint local = group % (positions * shards);
  uint position = local / shards;
  uint shard = local % shards;
  const uint place = params.place[batch];
  uint tokens = 0;
  for (uint r = 0; r < params.runs && place < params.run[r].lanes; ++r)
    tokens += params.run[r].tokens;
  const uint shard_tokens = (tokens + shards - 1) / shards;
  const uint begin = min(shard * shard_tokens, tokens);
  const uint end = min(begin + shard_tokens, tokens);

  float values[K];
  uint ids[K];
  for (uint i = 0; i < K; ++i) {
    values[i] = -INFINITY;
    ids[i] = 0xffffffffu;
  }
  float threshold = -INFINITY;
  uint first = 0;
  for (uint r = 0; r < params.runs && place < params.run[r].lanes; ++r) {
    constant DraftTokenRun &run = params.run[r];
    const uint from = max(begin, first), to = min(end, first + run.tokens);
    if (from < to)
      top16_scan(logits, run.logits + (ulong(place) * positions + position) * run.stride + (from - first),
                 run.token + (from - first), to - from, thread_index, values, ids, threshold);
    first += run.tokens;
  }

  // The simdgroup bests alternate between two slots, so that one barrier per round suffices.
  threadgroup float round_values[2][8];
  threadgroup uint round_ids[2][8];
  for (uint rank = 0; rank < K; ++rank) {
    float head_value = values[0];
    uint head_id = ids[0];
    float simd_value;
    uint simd_id;
    simd_best_head(head_value, head_id, simd_value, simd_id);
    uint slot = rank & 1;
    if (lane == 0) {
      round_values[slot][simd_group] = simd_value;
      round_ids[slot][simd_group] = simd_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = round_values[slot][0];
    uint best_id = round_ids[slot][0];
    for (uint other = 1; other < 8; ++other) {
      float value = round_values[slot][other];
      uint token = round_ids[slot][other];
      if (top_beats(value, token, best, best_id)) {
        best = value;
        best_id = token;
      }
    }
    if (thread_index == rank) {
      partial_ids[group * K + rank] = best_id;
      partial_values[group * K + rank] = best;
    }
    if (head_value == best && head_id == best_id)
      top_pop<K>(values, ids);
  }
}

// Merges the sorted shard partials of one row (a power of two of them) into rank order, lane `rank` keeping its entry.
inline void top16_merge_shards(device const uint *partial_ids,
                               device const float *partial_values,
                               uint row, uint shards, uint lane,
                               thread float &value, thread uint &token) {
  constexpr uint K = SPLASH_DRAFT_CANDIDATES;
  constexpr uint MostEntries = SPLASH_DRAFT_SAMPLING_MOST_SHARDS * K / 32;
  static_assert(K % MostEntries == 0, "a lane's entries are of one shard");
  const uint entries = shards * K / 32;
  const uint origin = row * shards * K + lane * entries;
  float values[MostEntries];
  uint ids[MostEntries];
  for (uint i = 0; i < MostEntries; ++i) {
    values[i] = i < entries ? partial_values[origin + i] : -INFINITY;
    ids[i] = i < entries ? partial_ids[origin + i] : 0xffffffffu;
  }
  value = -INFINITY;
  token = 0xffffffffu;
  for (uint rank = 0; rank < K; ++rank) {
    float best;
    uint best_id;
    simd_best_head(values[0], ids[0], best, best_id);
    if (lane == rank) {
      value = best;
      token = best_id;
    }
    if (values[0] == best && ids[0] == best_id)
      top_pop<MostEntries>(values, ids);
  }
}

// Simdgroup 0 merges the row's candidates, simdgroup 1 the preceding row's (the anchor for row 0), the others score the
// 16 x 16 edge table, which follows the most shards' partials in the partial-values scratch.
kernel void draft_select_edges(
    device const uint *partial_ids [[buffer(0)]],
    device float *partial_values [[buffer(1)]],
    device uint *candidates [[buffer(2)]],
    device float *unary [[buffer(3)]],
    device const bfloat *hidden [[buffer(4)]],
    device const bfloat *predecessor_codebook [[buffer(5)]],
    device const bfloat *successor_codebook [[buffer(6)]],
    constant SelectorBatchParams &params [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint positions = params.positions;
  constexpr uint MostShards = SPLASH_DRAFT_SAMPLING_MOST_SHARDS;
  constexpr uint Candidates = SPLASH_DRAFT_CANDIDATES;
  constexpr uint Rank = SPLASH_DRAFT_SELECTOR_RANK;
  uint batch = row / positions;
  uint position = row % positions;
  threadgroup uint successors[Candidates];
  threadgroup uint predecessors[Candidates];
  if (simd_group == 0) {
    float value;
    uint token;
    top16_merge_shards(partial_ids, partial_values, row, params.shards, lane, value, token);
    if (lane < Candidates) {
      candidates[row * Candidates + lane] = token;
      unary[row * Candidates + lane] = value;
      successors[lane] = token;
    }
  } else if (simd_group == 1) {
    uint token = params.anchor[batch];
    if (position > 0) {
      float value;
      top16_merge_shards(partial_ids, partial_values, row - 1, params.shards, lane, value, token);
    }
    if (lane < Candidates)
      predecessors[lane] = token;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // One task is one predecessor and eight candidates, so that a simdgroup issues its codebook loads at once.
  constexpr uint TaskCandidates = 8, Dims = Rank / 32;
  uint tasks = (position > 0 ? Candidates : 1) * (Candidates / TaskCandidates);
  device float *table = partial_values +
                        ulong(params.lanes) * positions * MostShards * Candidates +
                        ulong(row) * Candidates * Candidates;
  device const bfloat *row_hidden = hidden + (ulong(params.place[batch]) * positions + position) * Rank;
  for (uint task = simd_group; task < tasks; task += threads / 32) {
    uint predecessor_index = task / (Candidates / TaskCandidates);
    uint first_candidate =
        task % (Candidates / TaskCandidates) * TaskCandidates;
    uint safe_predecessor =
        min(predecessors[predecessor_index], params.vocabulary - 1u);
    float context[Dims];
    float successor[TaskCandidates][Dims];
    for (uint i = 0; i < Dims; ++i) {
      uint dim = lane + i * 32;
      context[i] = float(predecessor_codebook[safe_predecessor * Rank + dim]) *
                   float(row_hidden[dim]);
    }
    for (uint j = 0; j < TaskCandidates; ++j) {
      uint safe_candidate =
          min(successors[first_candidate + j], params.vocabulary - 1u);
      for (uint i = 0; i < Dims; ++i)
        successor[j][i] =
            float(successor_codebook[safe_candidate * Rank + lane + i * 32]);
    }
    for (uint j = 0; j < TaskCandidates; ++j) {
      float score = 0.0f;
      for (uint i = 0; i < Dims; ++i)
        score += context[i] * successor[j][i];
      score = simd_sum(score);
      if (lane == 0)
        table[predecessor_index * Candidates + first_candidate + j] = score;
    }
  }
}

// An entry is a step the tree may take, from its parent row to a token one deeper, in the order of its estimate.
constant constexpr uint kTreeChildren = SPLASH_TREE_CHILDREN;
constant constexpr uint kTreeRows = SPLASH_TARGET_VERIFY_ROWS;
static_assert(kTreeRows <= 32, "a lane's rows fit its ancestors' masks");
// An entry's info word: whether its token is a host chain's, its parent row, proposal position and candidate index.
constant constexpr uint kTreeChain = 1u << 31;
// A row pushes its draft children once and one chain entry.
constant constexpr uint kTreeEntries = kTreeRows * (kTreeChildren + 1);
constant constexpr uint kNoChainToken = 0xffffffffu;
// The part of a sampled lane's noise its draft weighs in, as its scores stray from the target's.
constant constexpr float kDraftNoise = 0.5f;

// A lane's candidates at each position, their probabilities after each predecessor, a sampled lane's weighed by its
// target's noise, and its most likely ones.
struct TreeLattice {
  uint positions;
  uint ids[SPLASH_DRAFT_MOST_PROPOSAL_TOKENS][SPLASH_DRAFT_CANDIDATES];
  float probability[SPLASH_DRAFT_MOST_PROPOSAL_TOKENS][SPLASH_DRAFT_CANDIDATES]
                   [SPLASH_DRAFT_CANDIDATES];
  uchar likeliest[SPLASH_DRAFT_MOST_PROPOSAL_TOKENS][SPLASH_DRAFT_CANDIDATES]
                 [kTreeChildren];
};

// In the order pushed; a taken entry's score is -infinity. q and cap: a draft step's probability and its estimate's
// bound, -1 and 1 of a chain's.
struct TreeEntries {
  float score[kTreeEntries];
  float q[kTreeEntries];
  float cap[kTreeEntries];
  uint info[kTreeEntries];
  uint size;
  uint open;
};

// A lane's tree as it grows. on_chain: the row's tokens from the anchor are the host chain's first ones.
struct TreeRows {
  uint token[kTreeRows];
  uint ancestors[kTreeRows];
  ushort parent[kTreeRows];
  ushort depth[kTreeRows];
  bool on_chain[kTreeRows];
  float q[kTreeRows];
  float estimate[kTreeRows];
  float cap[kTreeRows];
  uint made;
};

inline void tree_push(threadgroup TreeEntries &entries, float score, uint info, float q = -1.0f, float cap = 1.0f) {
  const uint at = entries.size++;
  entries.score[at] = score;
  entries.q[at] = q;
  entries.cap[at] = cap;
  entries.info[at] = info;
  ++entries.open;
}

// The open entry of the largest score, the earliest pushed among equal ones; lane i looks at every 32nd from i.
inline uint tree_next_entry(threadgroup TreeEntries &entries, uint simd_lane) {
  float best = -INFINITY;
  uint at = kTreeEntries;
  for (uint entry = simd_lane; entry < entries.size; entry += 32)
    if (entries.score[entry] > best) {
      best = entries.score[entry];
      at = entry;
    }
  const float top = simd_max(best);
  return simd_min(best == top ? at : kTreeEntries);
}

inline uint tree_info(bool chain, uint parent, uint position, uint index) {
  return (chain ? kTreeChain : 0u) | parent << 16 | position << 8 | index;
}

// The calibrated estimate of a draft step of probability q, which is kept off 0 and 1 for its logit.
inline float tree_draft_estimate(constant DraftTreeParams &params, uint lane,
                                 float q, uint position) {
  q = clamp(q, 1.0e-6f, 1.0f - 1.0e-6f);
  const float z = params.slope[lane] * log(q / (1.0f - q)) +
                  params.intercept[lane][min(position, SPLASH_DRAFT_PROPOSAL_TOKENS - 1u)];
  return 1.0f / (1.0f + exp(-z));
}

// 0: the draft's likeliest candidate at its depth, 1: another, 2: none, 3: past its positions.
inline uint tree_agreement(threadgroup TreeLattice &lattice, uint token,
                           uint depth) {
  if (depth >= lattice.positions)
    return 3;
  if (token == lattice.ids[depth][0])
    return 0;
  for (uint i = 1; i < SPLASH_DRAFT_CANDIDATES; ++i)
    if (token == lattice.ids[depth][i])
      return 1;
  return 2;
}

inline float tree_chain_rate(threadgroup TreeLattice &lattice,
                             device const uint *chain,
                             device const float *rates, uint depth) {
  return rates[depth * SPLASH_TREE_AGREEMENTS +
               tree_agreement(lattice, chain[depth], depth)];
}

// Pushes a row's children, its likeliest candidates, whose estimates sum to at most the row's own, the chain's child
// included. Lane 0 alone calls it.
inline void tree_expand(threadgroup TreeLattice &lattice,
                        threadgroup TreeEntries &entries,
                        constant DraftTreeParams &params, uint lane, uint row,
                        uint position, uint predecessor, float score,
                        uint chain_token, float chain_rate) {
  float left = 1.0f - chain_rate, reserved = chain_rate;
  for (uint child = 0; child < params.children[lane]; ++child) {
    const uint index = lattice.likeliest[position][predecessor][child];
    const float q = lattice.probability[position][predecessor][index];
    if (!(q > 0.0f))
      return;
    const bool joins_chain = lattice.ids[position][index] == chain_token;
    const float cap = joins_chain ? left + reserved : left;
    const float own = min(tree_draft_estimate(params, lane, q, position), cap);
    left = joins_chain ? cap - max(own, reserved) : left - own;
    reserved = joins_chain ? 0.0f : reserved;
    tree_push(entries, score * own, tree_info(false, row, position, index), q, cap);
  }
}

// Grows a lane's tree (DraftTreeParams), its rows from row l * SPLASH_TARGET_VERIFY_ROWS, parents before children.
// scores holds a row's draft probability (-1 for a chain row no draft step joined) and its estimate.
kernel void draft_select_tree(
    device const uint *candidates [[buffer(0)]],
    device const float *unary [[buffer(1)]],
    device const float *partial_values [[buffer(2)]],
    device const uint *chain_tokens [[buffer(3)]],
    device const float *chain_rates [[buffer(4)]],
    device uint *tokens [[buffer(5)]],
    device SplashTreeRow *tree [[buffer(6)]],
    device float2 *scores [[buffer(7)]],
    device uint *sizes [[buffer(8)]],
    device float *caps [[buffer(9)]],
    constant DraftTreeParams &params [[buffer(10)]],
    uint lane [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint positions = params.positions;
  constexpr uint MostShards = SPLASH_DRAFT_SAMPLING_MOST_SHARDS;
  constexpr uint Candidates = SPLASH_DRAFT_CANDIDATES;
  threadgroup TreeLattice lattice;
  threadgroup TreeEntries entries;
  threadgroup TreeRows rows;

  if (thread_index == 0)
    lattice.positions = positions;
  const ulong origin = ulong(lane) * positions * Candidates;
  if (thread_index < positions * Candidates) {
    const uint position = thread_index / Candidates;
    const uint predecessor = thread_index % Candidates;
    lattice.ids[position][predecessor] = candidates[origin + thread_index];
    // Position 0 follows the anchor alone.
    if (position > 0 || predecessor == 0) {
      device const float *edges =
          partial_values +
          ulong(params.lanes) * positions * MostShards * Candidates +
          ((ulong(lane) * positions + position) * Candidates + predecessor) *
              Candidates;
      // The precise tanh, as the reference computes it; a candidate of no logit (-inf) stays none.
      const float softcap = params.softcap, temperature = params.temperature[lane];
      const ulong key = noise_key(params.noise[lane], position);
      float score[Candidates];
      for (uint i = 0; i < Candidates; ++i) {
        const ulong candidate = origin + position * Candidates + i;
        const float sum = unary[candidate] + edges[i];
        score[i] = softcap > 0.0f && sum > -INFINITY ? softcap * precise::tanh(sum / softcap) : sum;
        if (temperature > 0.0f)
          score[i] = score[i] / temperature - kDraftNoise * log(noise_exponential(key, candidates[candidate]));
      }
      float best = score[0];
      for (uint i = 1; i < Candidates; ++i)
        best = max(best, score[i]);
      float weight[Candidates];
      float mass = 0.0f;
      for (uint i = 0; i < Candidates; ++i) {
        weight[i] = exp(score[i] - best);
        mass += weight[i];
      }
      for (uint i = 0; i < Candidates; ++i)
        lattice.probability[position][predecessor][i] = weight[i] / mass;
      uint taken = 0;
      for (uint child = 0; child < kTreeChildren; ++child) {
        uint selected = Candidates;
        for (uint i = 0; i < Candidates; ++i)
          if (!(taken & (1u << i)) &&
              (selected == Candidates || score[i] > score[selected]))
            selected = i;
        taken |= 1u << selected;
        lattice.likeliest[position][predecessor][child] = uchar(selected);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint Rows = SPLASH_TARGET_VERIFY_ROWS;
  static_assert(Rows <= 32, "a made row a lane");
  // The first simdgroup grows the tree; lane 0 alone writes, seen by the others past the simdgroup barrier.
  if (simd_group == 0) {
    device const uint *chain =
        chain_tokens + ulong(lane) * SPLASH_TREE_CHAIN_TOKENS;
    device const float *rates = chain_rates + ulong(lane) *
                                                  SPLASH_TREE_CHAIN_TOKENS *
                                                  SPLASH_TREE_AGREEMENTS;
    const uint deepest = params.depth[lane], chained = params.chain[lane];
    if (simd_lane == 0) {
      entries.size = 0;
      entries.open = 0;
      rows.made = 1;
      rows.token[0] = params.anchor[lane];
      rows.ancestors[0] = 1;
      rows.parent[0] = SPLASH_TREE_ROOT;
      rows.depth[0] = 0;
      rows.on_chain[0] = true;
      rows.q[0] = 1.0f;
      rows.estimate[0] = 1.0f;
      rows.cap[0] = 1.0f;
      if (deepest > 0) {
        const float rate =
            chained ? tree_chain_rate(lattice, chain, rates, 0) : 0.0f;
        tree_expand(lattice, entries, params, lane, 0, 0, 0, 1.0f,
                    chained ? chain[0] : kNoChainToken, rate);
        if (chained)
          tree_push(entries, rate, tree_info(true, 0, 0, 0));
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint most = min(Rows, deepest + 1);
    while (entries.open && rows.made < most) {
      const uint taken = tree_next_entry(entries, simd_lane);
      const float score = entries.score[taken];
      const uint info = entries.info[taken];
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (simd_lane == 0) {
        entries.score[taken] = -INFINITY;
        --entries.open;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const bool from_chain = (info & kTreeChain) != 0;
      const uint parent = (info >> 16) & 0x7fffu;
      const uint position = (info >> 8) & 0xffu, index = info & 0xffu;
      const uint token =
          from_chain ? chain[position] : lattice.ids[position][index];
      // A row of a stop token would add no token.
      if (stop_token(params.stop_tokens, token))
        continue;
      // A token path the tree holds already gains no row: lane i looks at made row i + 1.
      const uint made = rows.made, other = simd_lane + 1;
      const uint same = simd_min(other < made && rows.parent[other] == parent && rows.token[other] == token
                                     ? other
                                     : Rows);
      if (simd_lane == 0) {
        const uint row = same < Rows ? same : made;
        if (row == made) {
          rows.made = made + 1;
          rows.token[row] = token;
          rows.ancestors[row] = rows.ancestors[parent] | (1u << row);
          rows.parent[row] = ushort(parent);
          rows.depth[row] = ushort(position + 1);
          rows.on_chain[row] = rows.on_chain[parent] && position < chained &&
                               token == chain[position];
          rows.estimate[row] = score;
        }
        // A draft step that joins a chain's row labels the draft's calibration like any draft row.
        if (row == made || rows.q[row] < 0.0f) {
          rows.q[row] = entries.q[taken];
          rows.cap[row] = entries.cap[taken];
        }
        const uint next = position + 1;
        if (next < deepest) {
          const bool chain_child = rows.on_chain[row] && next < chained;
          const float rate = chain_child ? tree_chain_rate(lattice, chain, rates, next) : 0.0f;
          if (!from_chain && next < positions)
            tree_expand(lattice, entries, params, lane, row, next, index, score,
                        chain_child ? chain[next] : kNoChainToken, rate);
          else if (from_chain && next < chained)
            tree_push(entries, score * rate, tree_info(true, row, next, 0));
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lane == 0)
      sizes[lane] = rows.made;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < rows.made) {
    const ulong at = ulong(lane) * Rows + thread_index;
    tokens[at] = rows.token[thread_index];
    tree[at] = {rows.ancestors[thread_index], rows.parent[thread_index],
                rows.depth[thread_index]};
    scores[at] = float2(rows.q[thread_index], rows.estimate[thread_index]);
    caps[at] = rows.cap[thread_index];
  }
}

// Packs the trees' best rows into a decode cycle's rows (VerifyRowsParams), each lane's in preorder, the likelier child
// first, then the rows of no lane; a thread for each candidate row.
kernel void draft_verify_rows(device const uint *tree_tokens [[buffer(0)]],
                              device const SplashTreeRow *trees [[buffer(1)]],
                              device const float2 *scores [[buffer(2)]],
                              device const uint *sizes [[buffer(3)]],
                              device uint *tokens [[buffer(4)]],
                              device SplashTreeRow *tree [[buffer(5)]],
                              device SplashLaneRows *lane_rows [[buffer(6)]],
                              constant VerifyRowsParams &params [[buffer(7)]],
                              uint index [[thread_position_in_threadgroup]]) {
  constexpr uint Lanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  constexpr uint Rows = SPLASH_TARGET_VERIFY_ROWS;
  constexpr uint Candidates = Lanes * (Rows - 1);
  threadgroup uint first_candidate[Lanes + 1];
  threadgroup float estimate_of[Candidates];
  threadgroup float ranked[Candidates];
  threadgroup uint owner_of[Candidates];
  threadgroup uint rows[Lanes], first_row[Lanes + 1];
  if (index == 0) {
    first_candidate[0] = 0;
    for (uint lane = 0; lane < params.lanes; ++lane)
      first_candidate[lane + 1] = first_candidate[lane] + sizes[lane] - 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint count = first_candidate[params.lanes];
  uint own_lane = 0;
  if (index < count) {
    while (index >= first_candidate[own_lane + 1])
      ++own_lane;
    estimate_of[index] = scores[own_lane * Rows + 1 + index - first_candidate[own_lane]].y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Their order by estimate, an earlier one first among equal ones.
  if (index < count) {
    const float estimate = estimate_of[index];
    uint rank = 0;
    for (uint other = 0; other < count; ++other)
      rank += estimate_of[other] > estimate || (estimate_of[other] == estimate && other < index);
    ranked[rank] = estimate;
    owner_of[rank] = own_lane;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (index == 0) {
    for (uint lane = 0; lane < params.lanes; ++lane)
      rows[lane] = 1;
    uint taken = params.lanes;
    for (uint i = 0; i < count && taken < params.rows; ++i) {
      if (ranked[i] < params.floor)
        break;
      if (rows[owner_of[i]] == params.lane_cap)
        continue;
      ++rows[owner_of[i]];
      ++taken;
    }
    first_row[0] = 0;
    for (uint lane = 0; lane < params.lanes; ++lane)
      first_row[lane + 1] = first_row[lane] + rows[lane];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Preorder: the rows before a row are its ancestors and the branches taken first below their deepest common ancestor,
  // the highest common row of the two ancestors' masks.
  threadgroup uint placed[Lanes][Rows];
  const uint lane = index / Rows, row = index % Rows;
  const bool laid = row < rows[lane];
  device const SplashTreeRow *lane_tree = trees + lane * Rows;
  const uint path = laid ? lane_tree[row].ancestors : 0u;
  if (laid) {
    uint place = 0;
    for (uint other = 0; other < rows[lane]; ++other) {
      const uint other_path = lane_tree[other].ancestors;
      if (other == row || other_path & (1u << row))
        continue;
      if (path & (1u << other)) {
        ++place;
        continue;
      }
      const uint common = 31u - clz(path & other_path);
      const uint below = ~((2u << common) - 1u);
      place += ctz(other_path & below) < ctz(path & below);
    }
    placed[lane][row] = place;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (laid) {
    const uint first = first_row[lane], at = placed[lane][row];
    uint ancestors = 0;
    for (uint bits = path; bits; bits &= bits - 1)
      ancestors |= 1u << placed[lane][ctz(bits)];
    const uint up = row ? placed[lane][lane_tree[row].parent] : uint(SPLASH_TREE_ROOT);
    tokens[first + at] = tree_tokens[lane * Rows + row];
    tree[first + at] = {ancestors, ushort(up), ushort(popcount(path) - 1)};
    if (!row)
      lane_rows[lane] = {first, rows[lane]};
  }
  // The rows of no lane, whose tokens the embedding still gathers.
  if (index >= first_row[params.lanes] && index < params.rows) {
    tokens[index] = tree_tokens[0];
    tree[index] = {0u, ushort(SPLASH_TREE_ROOT), ushort(0)};
  }
}

// The admitted token of the largest selectable logit or, Sampled, of the largest weight over its noise at or before
// `end`: the lowest id among ties, the sentinel without one. float4 loads start at the slice's first 16-byte boundary.
template <bool Sampled>
inline void argmax_shard(TargetRow row, OrderBoundary end, ulong key, uint shard,
                         device float &partial_value, device uint &partial_index,
                         threadgroup float *group_values,
                         threadgroup uint *group_indices, uint thread_index) {
  constexpr uint Shards = SPLASH_TARGET_SAMPLING_SHARDS;
  const uint slice = ((row.vocabulary + Shards - 1) / Shards + 3) & ~3u;
  const uint begin = min(shard * slice, row.vocabulary);
  const uint finish = min(begin + slice, row.vocabulary);
  const ulong address = reinterpret_cast<ulong>(row.logits + begin);
  const uint head = min(uint(-address & 15) / 4, finish - begin);
  const uint first = begin + head;
  const uint quads = (finish - first) / 4;
  const uint tail = first + quads * 4;
  float best = -INFINITY;
  uint best_index = 0xffffffffu;
  const auto consider = [&](uint token, float value) {
    if (unselectable_logit(value) || !row.admits(token))
      return;
    if constexpr (Sampled) {
      if (!at_or_before(logit_key(value), token, end))
        return;
      value = row.weight(value) / noise_exponential(key, token);
    }
    if (value > best || (value == best && token < best_index)) {
      best = value;
      best_index = token;
    }
  };
  if (thread_index < head)
    consider(begin + thread_index, row.logits[begin + thread_index]);
  device const float4 *body =
      reinterpret_cast<device const float4 *>(row.logits + first);
  for (uint q = thread_index; q < quads; q += 256) {
    const float4 values = body[q];
    for (uint k = 0; k < 4; ++k)
      consider(first + 4 * q + k, values[k]);
  }
  if (thread_index < finish - tail)
    consider(tail + thread_index, row.logits[tail + thread_index]);
  uint lane = thread_index & 31;
  uint simd_group = thread_index >> 5;
  float simd_best = simd_max(best);
  uint simd_index = simd_min(best == simd_best ? best_index : 0xffffffffu);
  if (lane == 0) {
    group_values[simd_group] = simd_best;
    group_indices[simd_group] = simd_index;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) {
    float value = lane < 8 ? group_values[lane] : -INFINITY;
    float group_best = simd_max(value);
    uint index =
        lane < 8 && value == group_best ? group_indices[lane] : 0xffffffffu;
    index = simd_min(index);
    if (lane == 0) {
      partial_value = group_best;
      partial_index = index;
    }
  }
}

kernel void decode_sample_argmax_sharded(
    device const float *logits [[buffer(0)]],
    device const uint *token_mask [[buffer(1)]],
    device const TargetVocabularyRow *vocabulary_rows [[buffer(2)]],
    device float *partial_values [[buffer(3)]],
    device uint *partial_indices [[buffer(4)]],
    device const SplashLaneRows *lane_rows [[buffer(5)]],
    device const SplashTreeRow *tree [[buffer(6)]],
    device const TargetSamplingRowScratch *partial_masses [[buffer(7)]],
    constant TargetSamplingParams &params [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup float group_values[8];
  threadgroup uint group_indices[8];
  const uint batch = group.y, index = group.x / SPLASH_TARGET_SAMPLING_SHARDS;
  if (index >= lane_rows[batch].rows)
    return;
  const uint shard = group.x % SPLASH_TARGET_SAMPLING_SHARDS;
  const uint s = selected_logits_row(lane_rows, batch, index);
  const ulong partial = ulong(s) * SPLASH_TARGET_SAMPLING_SHARDS + shard;
  if (samples(params, batch)) {
    const uint direct = partial_masses[s].state.direct_token;
    if (direct != SPLASH_SAMPLE_FALLBACK_TOKEN) {
      if (thread_index == 0) {
        partial_values[partial] = shard == 0 ? 1.0f : -INFINITY;
        partial_indices[partial] = shard == 0 ? direct : SPLASH_NO_TOKEN;
      }
      return;
    }
    TargetRow row = selected_row(logits, token_mask, params, lane_rows, batch, index);
    const TargetVocabularyRow record = vocabulary_rows[s];
    row.maximum = record.maximum;
    argmax_shard<true>(row, {record.end_key, record.end_last}, noise_key(params.noise[batch], tree[s].depth), shard,
                       partial_values[partial], partial_indices[partial], group_values, group_indices, thread_index);
  } else {
    TargetRow row = selected_row(logits, token_mask, params, lane_rows, batch, index);
    argmax_shard<false>(row, {kNoKey, 0}, 0, shard, partial_values[partial], partial_indices[partial], group_values,
                        group_indices, thread_index);
  }
}

inline uint argmax_reduce(device const float *partial_values,
                          device const uint *partial_indices, uint row,
                          uint lane) {
  constexpr uint Shards = SPLASH_TARGET_SAMPLING_SHARDS;
  float value = lane < Shards ? partial_values[row * Shards + lane] : -INFINITY;
  float best = simd_max(value);
  uint index = lane < Shards && value == best
                   ? partial_indices[row * Shards + lane]
                   : 0xffffffffu;
  return simd_min(index);
}

kernel void decode_sample_argmax_reduce(
    device const float *partial_values [[buffer(0)]],
    device const uint *partial_indices [[buffer(1)]],
    device uint *tokens [[buffer(2)]],
    device const SplashLaneRows *lane_rows [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint batch = group.y, index = group.x;
  if (index >= lane_rows[batch].rows)
    return;
  const uint s = selected_logits_row(lane_rows, batch, index);
  const uint token = argmax_reduce(partial_values, partial_indices, s, lane);
  if (lane == 0)
    tokens[s] = token;
}

// Past its thinking cutoff, a lane's row selects the end token of its depth past the cut (ThinkingCutoffParams);
// a lane that waits for its mask cuts at the first row whose mask admits the end's first token.
kernel void decode_sample_thinking_cutoff(
    device const uint *input_tokens [[buffer(0)]],
    device const uint *token_mask [[buffer(1)]],
    device const SplashTreeRow *tree [[buffer(2)]],
    device uint *tokens [[buffer(3)]],
    device const SplashLaneRows *lane_rows [[buffer(4)]],
    device const uint *cutoff_tokens [[buffer(5)]],
    constant ThinkingCutoffParams &params [[buffer(6)]],
    uint lane [[threadgroup_position_in_grid]]) {
  const uint rows = lane_rows[lane].rows, first = lane_rows[lane].first;
  const bool waits = params.waits[lane] != 0;
  // The lane's mask rows, as selected_row reads them.
  device const uint *masks =
      token_mask + (ulong(lane) * (SPLASH_TARGET_VERIFY_ROWS + 1) +
                    params.mask_row) *
                       params.mask_words;
  device const uint *end = cutoff_tokens + lane * SPLASH_TARGET_VERIFY_ROWS;
  const uint start = end[0];
  for (uint at = 0; at < rows; ++at) {
    const uint path = tree[first + at].ancestors;
    const uint depth = tree[first + at].depth;
    // The path's rows ascend from its anchor, one a depth.
    uint cut = 0;
    for (uint walk = path; walk; walk &= walk - 1, ++cut)
      if (cut >= params.row[lane] &&
          (!waits || (masks[ctz(walk) * params.mask_words + start / 32] &
                      (1u << (start % 32)))))
        break;
    if (cut > depth || depth - cut >= params.count[lane])
      continue;
    bool ended = false;
    for (uint walk = path & ~1u; walk; walk &= walk - 1) {
      const uint before = ctz(walk);
      const uint draft = input_tokens[first + before];
      ended = ended || (tree[first + before].depth <= cut &&
                        (draft == params.close[lane] || draft == params.also_ends[lane]));
    }
    // A row with no selectable logit keeps its sentinel, so the lane fails.
    if (!ended && tokens[first + at] < params.vocabulary)
      tokens[first + at] = end[depth - cut];
  }
}

// The path rows' selections move to the lane's first output tokens, each read before it is overwritten.
kernel void decode_accept_tree(
    device const uint *input_tokens [[buffer(0)]],
    device const SplashTreeRow *tree [[buffer(1)]],
    device uint *tokens [[buffer(2)]],
    device uint *retained [[buffer(3)]],
    device uint *accepted_count [[buffer(4)]],
    device uint *retained_rows [[buffer(5)]],
    device const SplashLaneRows *lane_rows [[buffer(6)]],
    constant AcceptBatchParams &params [[buffer(7)]],
    uint batch [[threadgroup_position_in_grid]]) {
  const uint first = lane_rows[batch].first, rows = lane_rows[batch].rows;
  device const uint *inputs = input_tokens + first;
  device const SplashTreeRow *nodes = tree + first;
  device uint *selected = tokens + first;
  uint path[SPLASH_TARGET_VERIFY_ROWS];
  path[0] = 0;
  uint accepted = 0;
  for (uint row = 0;;) {
    const uint token = selected[row];
    uint next = 0;
    for (uint child = row + 1; child < rows && !next; ++child)
      next = nodes[child].parent == row && inputs[child] == token ? child : 0;
    if (!next)
      break;
    path[++accepted] = next;
    row = next;
  }
  uint kept = min(accepted + 1, params.remaining[batch]);
  for (uint i = 0; i < kept; ++i) {
    const uint token = selected[path[i]];
    selected[i] = token;
    if (stop_token(params.stop_tokens, token) ||
        (token != SPLASH_NO_TOKEN &&
         (token == params.thinking_close[batch] || token == params.thinking_also_ends[batch])))
      kept = i + 1;
  }
  // Where a cap, a stop token or the end of strict thinking cuts the path, all retained tokens are accepted proposals.
  accepted_count[batch] = min(accepted, kept);
  retained[batch] = kept;
  retained_rows[batch] = nodes[path[kept - 1]].ancestors;
}
