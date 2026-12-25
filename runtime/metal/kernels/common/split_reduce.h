#pragma once
#include <metal_stdlib>
using namespace metal;

// The last threadgroup of an output tile to arrive adds the partials, which each stored through a device
// coherent(device) pointer, in split order, and resets the counter.

// True in every thread of the threadgroup that arrives last. Another threadgroup's store is visible only between two
// device-scope fences, the storing thread's after it and the loading thread's before it, so every thread fences.
inline bool split_arrive_last(device atomic_uint *counter, uint splits,
                              uint thread_index, threadgroup uint *arrival) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  threadgroup_barrier(mem_flags::mem_none);
  if (thread_index == 0)
    *arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (*arrival != splits - 1)
    return false;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  return true;
}

// split_arrive_last where one simdgroup alone stores the partials and arrives.
inline bool split_arrive_last_simdgroup(device atomic_uint *counter, uint splits, uint lane) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  simdgroup_barrier(mem_flags::mem_none);
  uint arrival = 0;
  if (lane == 0)
    arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  if (simd_broadcast(arrival, 0) != splits - 1)
    return false;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  return true;
}

// The first `count` sums of load(split, i) over the splits, a power of two: the loads of two splits are in flight together.
template <ushort N, class T, class Load>
__attribute__((always_inline)) inline void split_sums(thread T (&sums)[N], uint splits, uint count, Load load) {
#pragma clang fp reassociate(off)
#pragma unroll
  for (ushort i = 0; i < N; ++i) sums[i] = T(0.0f);
  for (uint s = 0; s < splits; s += 2) {
    T even[N], odd[N];
#pragma unroll
    for (ushort i = 0; i < N; ++i)
      if (i < count) even[i] = load(s, i), odd[i] = load(s + 1, i);
#pragma unroll
    for (ushort i = 0; i < N; ++i)
      if (i < count) sums[i] = sums[i] + even[i] + odd[i];
  }
}
// `Threads` share a tile's sums evenly: a thread's own count would part its loads. at() is a partial's address.
template <uint Columns, uint Rows, uint Threads, uint Tensors = 1, class At, class Store>
__attribute__((always_inline)) inline void split_add(uint splits, uint rows, uint thread_index, At at, Store store) {
  constexpr uint Share = (Rows * Columns + Threads - 1) / Threads, Width = Share > 2 ? 4 : Share, Across = Columns / Width,
                 Step = Threads / Across, Most = (Rows + Step - 1) / Step,
                 Sums = 16 / (Width * Tensors), Pass = Most < Sums ? Most : Sums; // 48 registers with the loads
  typedef conditional_t<Width == 1, float, vec<float, Width == 1 ? 2 : Width>> Wide;
  const uint count = (rows - 1) / Step + 1, column = thread_index % Across * Width;
  const auto row = [&](uint i) { return thread_index / Across + i * Step; };
  if (row(0) >= rows) return;
  for (uint first = 0; first < Most; first += Pass) {
    Wide sums[Pass * Tensors];
    split_sums(sums, splits, (max(count, first) - first) * Tensors, [&](uint s, uint i) {
      const uint r = first + i / Tensors;
      return *reinterpret_cast<device coherent(device) const Wide *>(
          at(s, r ? min(row(r), rows - 1) : row(0), column, i % Tensors)); // clamped, row(0) takes uniform registers
    });
#pragma unroll
    for (ushort i = 0; i < Pass; ++i)
      if (row(first + i) < rows)
#pragma unroll
        for (ushort c = 0; c < Width; ++c) {
          // Through a float pointer into `sums`, an M6's shader validation overwrites products the lane still holds.
          const auto sum = [&](ushort t) {
            if constexpr (Width == 1) return sums[i * Tensors + t]; else return sums[i * Tensors + t][c];
          };
          if constexpr (Tensors == 1) store(row(first + i), column + c, sum(0));
          else store(row(first + i), column + c, sum(0), sum(1));
        }
  }
}

inline void split_release(device atomic_uint *counter, uint thread_index) {
  if (thread_index == 0)
    atomic_store_explicit(counter, 0u, memory_order_relaxed);
}
