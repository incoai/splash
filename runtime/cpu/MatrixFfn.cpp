#include "cpu/MatrixFfn.hpp"

#include "cpu/Doze.hpp"
#include "metal/abi/AneFfn.h"
#ifdef SPLASH_CPU_INSTRUMENTATION
#include "cpu/MatrixFfnInstrumentation.hpp"
#endif

#include <arm_neon.h>
#include <arm_sme.h>
#include <pthread.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace splash::cpu {

namespace {

constexpr uint32_t kRotation = MatrixFfn::kRotation;
constexpr size_t kVector = 64;
static_assert(kRotation == ANE_FFN_INTERMEDIATE_BLOCK, "the share's rotation is the Neural Engine's");
// Minimum peak used to quantize a token's rotated row, matching ops::AneFfn's kIntermediateFloor.
constexpr float kFloor = 0x1p-9f;
constexpr float kUnit = 1.0f / (ANE_FFN_INT8_UNIT * ANE_FFN_INT8_UNIT);

#ifdef SPLASH_CPU_INSTRUMENTATION
// Faults armed for the next MatrixFfn by MatrixFfnInstrumentation::arm().
MatrixFfnInstrumentation::Faults armedFaults;
#endif

bool feature(const char *name) noexcept {
  int value = 0;
  size_t bytes = sizeof value;
  return !sysctlbyname(name, &value, &bytes, nullptr, 0) && value;
}

constexpr uint64_t pages(uint64_t bytes) { return (bytes + 16383) / 16384 * 16384; }
struct Free final {
  bool own = true;
  void operator()(void *memory) const noexcept {
    if (own) std::free(memory);
  }
};
template <class T> using Aligned = std::unique_ptr<T[], Free>;
// Use caller-owned `memory` when provided; otherwise allocate and free aligned storage here.
template <class T> Aligned<T> aligned(uint64_t count, const MatrixFfn::Memory &memory) {
  const uint64_t bytes = pages(count * sizeof(T));
  void *const taken = memory ? memory(bytes) : std::aligned_alloc(16384, bytes);
  if (!taken) throw std::bad_alloc();
  return Aligned<T>(static_cast<T *>(taken), Free{!memory});
}

#pragma clang attribute push(__attribute__((target("sme2"))), apply_to = function)

// Accumulate 32 rows by 32 outputs over inputs / 4 groups of four into four int32 tiles: tiles 0 and 1 hold rows 0-15
// for output halves 0-15 and 16-31; tiles 2 and 3 hold rows 16-31.
inline void sums(const int8_t *x, const int8_t *w, uint32_t inputs) __arm_streaming __arm_inout("za") {
  const svbool_t all = svptrue_b8();
  svzero_za();
  for (uint32_t k = 0; k < inputs / 4; ++k) {
    const svint8_t x0 = svld1_s8(all, x + k * 2 * kVector), x1 = svld1_s8(all, x + k * 2 * kVector + kVector),
                   w0 = svld1_s8(all, w + k * 2 * kVector), w1 = svld1_s8(all, w + k * 2 * kVector + kVector);
    svmopa_za32_s8_m(0, all, all, x0, w0);
    svmopa_za32_s8_m(1, all, all, x0, w1);
    svmopa_za32_s8_m(2, all, all, x1, w0);
    svmopa_za32_s8_m(3, all, all, x1, w1);
  }
}

// Four slices per tile take one sixth the time of one slice at 6,656 inputs (M4 Pro, both units: 3.3 vs 3.65 T
// multiply-adds/s; 3.9 without reads).

// Write 32 rows by channels to fp32 `out` [32][stride], applying one scale per channel.
__arm_locally_streaming __arm_new("za") void wide(const int8_t *x, const int8_t *w, uint32_t inputs,
                                                   const float *scale, float *out, size_t stride) {
  sums(x, w, inputs);
  const svbool_t all = svptrue_b32();
  const svfloat32_t s0 = svld1_f32(all, scale), s1 = svld1_f32(all, scale + 16);
  const auto store = [&](float *to, svint32x4_t sum, svfloat32_t by) __arm_streaming {
    const svfloat32x4_t value = svcvt_f32_s32_x4(sum);
    svst1_f32(all, to, svmul_f32_x(all, svget4_f32(value, 0), by));
    svst1_f32(all, to + stride, svmul_f32_x(all, svget4_f32(value, 1), by));
    svst1_f32(all, to + 2 * stride, svmul_f32_x(all, svget4_f32(value, 2), by));
    svst1_f32(all, to + 3 * stride, svmul_f32_x(all, svget4_f32(value, 3), by));
  };
  for (uint32_t r = 0; r < 16; r += 4) {
    float *upper = out + r * stride, *lower = out + (r + 16) * stride;
    store(upper, svread_hor_za32_s32_vg4(0, r), s0);
    store(upper + 16, svread_hor_za32_s32_vg4(1, r), s1);
    store(lower, svread_hor_za32_s32_vg4(2, r), s0);
    store(lower + 16, svread_hor_za32_s32_vg4(3, r), s1);
  }
}

// Write 32 outputs by rows to fp16 `out` [32][stride], applying one scale per output.
__arm_locally_streaming __arm_new("za") void narrow(const int8_t *x, const int8_t *w, uint32_t inputs,
                                                     const float *scale, _Float16 *out, size_t stride) {
  sums(x, w, inputs);
  const svbool_t all = svptrue_b32();
  // The first 16 rows and last 16 rows for four outputs.
  const auto store = [&](_Float16 *to, svint32x4_t first, svint32x4_t last, const float *by) __arm_streaming {
    const svfloat32x4_t a = svcvt_f32_s32_x4(first), b = svcvt_f32_s32_x4(last);
    const auto row = [&](_Float16 *at, svfloat32_t low, svfloat32_t high, float times) __arm_streaming {
      svst1_f16(svptrue_b16(), reinterpret_cast<float16_t *>(at),
                svcvt_f16_f32_x2(svcreate2_f32(svmul_n_f32_x(all, low, times), svmul_n_f32_x(all, high, times))));
    };
    row(to, svget4_f32(a, 0), svget4_f32(b, 0), by[0]);
    row(to + stride, svget4_f32(a, 1), svget4_f32(b, 1), by[1]);
    row(to + 2 * stride, svget4_f32(a, 2), svget4_f32(b, 2), by[2]);
    row(to + 3 * stride, svget4_f32(a, 3), svget4_f32(b, 3), by[3]);
  };
  for (uint32_t c = 0; c < 16; c += 4) {
    store(out + c * stride, svread_ver_za32_s32_vg4(0, c), svread_ver_za32_s32_vg4(2, c), scale + c);
    store(out + (c + 16) * stride, svread_ver_za32_s32_vg4(1, c), svread_ver_za32_s32_vg4(3, c), scale + c + 16);
  }
}

// Write the sums for up to 32 rows by outputs to `out` [rows][stride].
__arm_locally_streaming __arm_new("za") void summed(const int8_t *x, const int8_t *w, uint32_t inputs, uint32_t rows,
                                                     int32_t *out, size_t stride) {
  sums(x, w, inputs);
  const svbool_t all = svptrue_b32();
  for (uint32_t r = 0; r < std::min(rows, 16u); ++r) {
    svst1_hor_za32(0, r, all, out + r * stride);
    svst1_hor_za32(1, r, all, out + r * stride + 16);
  }
  for (uint32_t r = 16; r < rows; ++r) {
    svst1_hor_za32(2, r - 16, all, out + r * stride);
    svst1_hor_za32(3, r - 16, all, out + r * stride + 16);
  }
}

// Pack 32 rows of `width` bytes (width must be a multiple of 64) as [width / 4][32][4].
__arm_locally_streaming __arm_new("za") void pack(const int8_t *in, uint32_t width, int8_t *out) {
  const svbool_t all = svptrue_b32();
  for (uint32_t k = 0; k < width; k += kVector)
    for (uint32_t half = 0; half < 2; ++half) {
      for (uint32_t r = 0; r < 16; ++r)
        svld1_hor_za32(0, r, all, reinterpret_cast<const int32_t *>(in + size_t{half * 16 + r} * width + k));
      for (uint32_t c = 0; c < 16; ++c)
        svst1_ver_za32(0, c, all, reinterpret_cast<int32_t *>(out + size_t{k / 4 + c} * 2 * kVector + half * kVector));
    }
}

#pragma clang attribute pop

// Approximate exp(x) for x in [-87, 88] within 2 ULP.
inline float32x4_t exponential(float32x4_t x) {
  x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
  const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
  const float32x4_t r = vfmsq_n_f32(vfmsq_n_f32(x, n, 0.693145751953125f), n, 1.42860682030941723e-6f);
  float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
  for (const float c : {1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f, 1.0f}) p = vfmaq_f32(vdupq_n_f32(c), p, r);
  return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}

// Apply the unscaled Hadamard transform in place to kRotation values.
inline void hadamard(float *v) {
  for (uint32_t i = 0; i < kRotation; i += 4) {
    const float32x4_t a = vld1q_f32(v + i);
    const float32x4_t low = vtrn1q_f32(a, a), high = vtrn2q_f32(a, a);
    const float32x4_t pairs = vfmaq_f32(low, high, (float32x4_t){1.0f, -1.0f, 1.0f, -1.0f});
    const float32x4_t front = vreinterpretq_f32_f64(vdupq_laneq_f64(vreinterpretq_f64_f32(pairs), 0)),
                      back = vreinterpretq_f32_f64(vdupq_laneq_f64(vreinterpretq_f64_f32(pairs), 1));
    vst1q_f32(v + i, vfmaq_f32(front, back, (float32x4_t){1.0f, 1.0f, -1.0f, -1.0f}));
  }
  for (uint32_t span = 4; span < kRotation; span *= 2)
    for (uint32_t begin = 0; begin < kRotation; begin += 2 * span)
      for (uint32_t i = begin; i < begin + span; i += 4) {
        const float32x4_t a = vld1q_f32(v + i), b = vld1q_f32(v + i + span);
        vst1q_f32(v + i, vaddq_f32(a, b));
        vst1q_f32(v + i + span, vsubq_f32(a, b));
      }
}

// For one token, compute SiLU(gate * token) * up, rotate `channels` values, then quantize to int8 using their peak. The
// down scale carries the sums.
_Float16 activate(float *gate, const float *up, float token, uint32_t channels, const float *signs, int8_t *out) {
  const float norm = 1.0f / std::sqrt(static_cast<float>(kRotation));
  for (uint32_t i = 0; i < channels; i += 4) {
    const float32x4_t g = vmulq_n_f32(vld1q_f32(gate + i), token);
    const float32x4_t silu = vdivq_f32(g, vaddq_f32(vdupq_n_f32(1.0f), exponential(vnegq_f32(g))));
    const float32x4_t sign = vmulq_n_f32(vld1q_f32(signs + i % kRotation), norm);
    vst1q_f32(gate + i, vmulq_f32(vmulq_f32(silu, vld1q_f32(up + i)), sign));
  }
  float32x4_t most = vdupq_n_f32(0.0f);
  for (uint32_t begin = 0; begin < channels; begin += kRotation) {
    hadamard(gate + begin);
    for (uint32_t i = 0; i < kRotation; i += 4) most = vmaxq_f32(most, vabsq_f32(vld1q_f32(gate + begin + i)));
  }
  const float peak = std::max(vmaxvq_f32(most), kFloor), inverse = ANE_FFN_INT8_PEAK / peak;
  for (uint32_t i = 0; i < channels; i += 16) {
    int32x4_t q[4];
    for (uint32_t j = 0; j < 4; ++j) q[j] = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(gate + i + 4 * j), inverse));
    vst1q_s8(out + i, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q[0]), vqmovn_s32(q[1]))),
                                  vqmovn_s16(vcombine_s16(vqmovn_s32(q[2]), vqmovn_s32(q[3])))));
  }
  return static_cast<_Float16>(peak * (ANE_FFN_INT8_UNIT / ANE_FFN_INT8_PEAK));
}

// Return the core's cluster: E cores first, then two P clusters of `perCluster` cores on supported Macs.
uint32_t cluster() noexcept {
  static const uint32_t perCluster = [] {
    int value = 0;
    size_t bytes = sizeof value;
    return sysctlbyname("hw.perflevel0.cpusperl2", &value, &bytes, nullptr, 0) || value < 1 ? 1u : uint32_t(value);
  }();
  static const uint32_t efficient = [] {
    int value = 0;
    size_t bytes = sizeof value;
    return sysctlbyname("hw.perflevel1.logicalcpu", &value, &bytes, nullptr, 0) || value < 0 ? 0u : uint32_t(value);
  }();
  size_t core = 0;
  if (pthread_cpu_number_np(&core) || core < efficient) return 0;
  return 1 + (static_cast<uint32_t>(core) - efficient) / perCluster;
}

} // namespace

struct MatrixFfn::State final {
  State(Shape shape_, uint32_t mostRows_, std::span<const float, kRotation> signs_, uint32_t threads_, const Memory &memory)
      : shape(shape_), mostRows((mostRows_ + kPanel - 1) / kPanel * kPanel), threads(threads_),
        gate(aligned<float>(uint64_t{mostRows} * shape.channels, memory)),
        up(aligned<float>(uint64_t{mostRows} * shape.channels, memory)),
        intermediate(aligned<int8_t>(uint64_t{mostRows} * shape.channels, memory)), scales(2 * shape.channels + shape.hidden) {
    std::ranges::copy(signs_, signs.begin());
  }

  // Run gate and up channel panels, activation row panels, then down output panels. Threads take pieces in order; a
  // stage starts after the previous stage ends.
  uint32_t pieces(uint32_t stage, uint32_t panels) const {
    return stage == 0 ? 2 * shape.channels / kPanel : stage == 1 ? panels : shape.hidden / kPanel;
  }

  void piece(uint32_t stage, uint32_t index, uint32_t panels, int8_t *rowsOut) {
    const Weights &w = job.weights;
    const Rows &r = job.rows;
    if (stage == 0) {
      // Alternate gate and up panels so both threads stream weights in the same order.
      const bool isUp = index & 1;
      const uint32_t channel = index / 2 * kPanel;
      const int8_t *weights = (isUp ? w.up : w.gate) + uint64_t{channel} * shape.hidden;
      const float *scale = scales.data() + (isUp ? shape.channels : 0) + channel;
      float *out = (isUp ? up : gate).get() + channel;
      for (uint32_t p = 0; p < panels; ++p)
        wide(r.input + uint64_t{p} * kPanel * shape.hidden, weights, shape.hidden, scale,
             out + uint64_t{p} * kPanel * shape.channels, shape.channels);
    } else if (stage == 1) {
      _Float16 *peaks = r.partial + uint64_t{shape.hidden} * r.stride;
      for (uint32_t token = index * kPanel; token < (index + 1) * kPanel; ++token)
        peaks[token] = activate(gate.get() + uint64_t{token} * shape.channels, up.get() + uint64_t{token} * shape.channels,
                                static_cast<float>(r.tokenScale[token]), shape.channels, signs.data(),
                                rowsOut + uint64_t{token - index * kPanel} * shape.channels);
      pack(rowsOut, shape.channels, intermediate.get() + uint64_t{index} * kPanel * shape.channels);
    } else {
      const uint32_t output = index * kPanel;
      for (uint32_t p = 0; p < panels; ++p)
        narrow(intermediate.get() + uint64_t{p} * kPanel * shape.channels, w.down + uint64_t{output} * shape.channels,
               shape.channels, scales.data() + 2 * shape.channels + output,
               r.partial + uint64_t{output} * r.stride + p * kPanel, r.stride);
    }
  }

  // Try one ready product piece between job pieces and while waiting; return whether this thread ran one.
  bool serve() {
    if (!products.load(std::memory_order_acquire)) return false;
    const uint32_t pieces = shape.product / kProductPiece;
    if (static_cast<uint32_t>(ticket.load(std::memory_order_acquire)) >= pieces) {
      // No piece is available: the last product's pieces run elsewhere, or the next product is opening.
      if (open.load(std::memory_order_acquire) || publishing.exchange(true, std::memory_order_acquire)) return false;
      const bool published = !open.load(std::memory_order_acquire) && publish();
      publishing.store(false, std::memory_order_release);
      if (!published) return false;
    }
    // The low half counts pieces and the high half products. A taken piece belongs to the open product, which remains
    // `product` until its last piece finishes.
    const auto taken = static_cast<uint32_t>(ticket.fetch_add(1, std::memory_order_acq_rel));
    if (taken >= pieces) return false;
    multiply(taken * kProductPiece);
    if (productFinished.fetch_add(1, std::memory_order_acq_rel) + 1 == pieces) {
      const std::function<void()> done = std::move(product.done);
      product = {};
      open.store(false, std::memory_order_release);
      products.fetch_sub(1, std::memory_order_release);
      done();
    }
    return true;
  }

  // The thread holding `publishing` opens the next ready product.
  bool publish() {
    if (!waiting) {
      std::lock_guard lock(mutex);
      if (productJobs.empty()) return false;
      waiting = std::move(productJobs.front());
      productJobs.pop_front();
    }
    if (!waiting->ready()) return false;
#ifdef SPLASH_CPU_INSTRUMENTATION
    if (++productSequence == faults.stalledProduct) {
      waiting.reset();
      products.fetch_sub(1, std::memory_order_release);
      return false;
    }
    if (productSequence == faults.delayedProduct) std::this_thread::sleep_for(faults.delay);
#endif
    if (waiting->unread && waiting->unread->load(std::memory_order_acquire)) {
      const std::function<void()> done = std::move(waiting->done);
      waiting.reset();
      products.fetch_sub(1, std::memory_order_release);
      done();
      return false;
    }
    product = std::move(*waiting);
    waiting.reset();
    productFinished.store(0, std::memory_order_relaxed);
    open.store(true, std::memory_order_release);
    ticket.store(((ticket.load(std::memory_order_relaxed) >> 32) + 1) << 32, std::memory_order_release);
    return true;
  }

  // Read kProductPiece outputs per row, starting at `output`.
  void multiply(uint32_t output) {
    for (uint32_t c = output; c < output + kProductPiece; c += kPanel)
      for (uint32_t row = 0; row < product.rows; row += kPanel)
        summed(product.input + uint64_t{row} * shape.hidden, product.weights + uint64_t{c} * shape.hidden, shape.hidden,
               std::min(kPanel, product.rows - row),
               product.output + uint64_t{output} * product.rows + uint64_t{row} * kProductPiece + (c - output), kProductPiece);
  }

  // This thread's part of the published job `round`.
  void share(int8_t *rowsOut) {
    const uint32_t panels = (job.rows.rows + kPanel - 1) / kPanel;
    for (uint32_t stage = 0; stage < 3; ++stage) {
      const uint32_t count = pieces(stage, panels);
      for (;;) {
        // Run ready product pieces, then one job piece.
        while (serve()) {}
        const uint32_t index = next[stage].fetch_add(1, std::memory_order_relaxed);
        if (index >= count) break;
#ifdef SPLASH_CPU_INSTRUMENTATION
        overtaken.fetch_add(open.load() && static_cast<uint32_t>(ticket.load()) < shape.product / kProductPiece);
#endif
        piece(stage, index, panels, rowsOut);
        finished[stage].fetch_add(1, std::memory_order_release);
      }
      while (finished[stage].load(std::memory_order_acquire) < count)
        if (!serve()) doze();
    }
  }

  void lead(int8_t *rowsOut) {
    for (;;) {
      {
        std::unique_lock lock(mutex);
        wake.wait(lock, [&] { return stopping || !jobs.empty() || products.load(std::memory_order_acquire); });
        if (!jobs.empty()) {
          job = std::move(jobs.front());
          jobs.pop_front();
        } else if (!products.load(std::memory_order_acquire)) {
          return;
        }
      }
      if (!job.ready) {
        // Run products until a job arrives.
        while (products.load(std::memory_order_acquire) && !pending())
          if (!serve()) doze();
        continue;
      }
      while (!job.ready())
        if (!serve()) doze();
      if (job.unread && job.unread->load(std::memory_order_acquire)) {
        const std::function<void()> done = std::move(job.done);
        job = {};
        {
          std::lock_guard lock(mutex);
          --outstanding;
        }
        done();
        continue;
      }
#ifdef SPLASH_CPU_INSTRUMENTATION
      ++sequence;
      if (sequence == faults.stalledJob) {
        job = {};
        std::lock_guard lock(mutex);
        --outstanding;
        continue;
      }
      if (sequence == faults.delayedJob) std::this_thread::sleep_for(faults.delay);
#endif
      const Weights &w = job.weights;
      for (uint32_t c = 0; c < shape.channels; ++c) {
        scales[c] = static_cast<float>(w.gateScale[c]) * kUnit;
        scales[shape.channels + c] = static_cast<float>(w.upScale[c]) * kUnit;
      }
      for (uint32_t c = 0; c < shape.hidden; ++c) scales[2 * shape.channels + c] = static_cast<float>(w.downScale[c]) * kUnit;
      for (uint32_t stage = 0; stage < 3; ++stage) {
        next[stage].store(0, std::memory_order_relaxed);
        finished[stage].store(0, std::memory_order_relaxed);
      }
      left.store(threads - 1, std::memory_order_relaxed);
      leadCluster.store(cluster(), std::memory_order_relaxed);
      round.fetch_add(1, std::memory_order_release);
      share(rowsOut);
      while (left.load(std::memory_order_acquire))
        if (!serve()) doze();
      jobsRun.fetch_add(1, std::memory_order_relaxed);
#ifdef SPLASH_CPU_INSTRUMENTATION
      if (sequence == faults.poisonedJob) job.rows.partial[0] = static_cast<_Float16>(INFINITY);
#endif
      // Move the callback out so no job state outlives done(); its rows and weights may then serve another command.
      const std::function<void()> done = std::move(job.done);
      job = {};
      {
        std::lock_guard lock(mutex);
        --outstanding;
      }
      done();
    }
  }

  void follow(int8_t *rowsOut) {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock lock(mutex);
        wake.wait(lock, [&] { return stopping || outstanding || products.load(std::memory_order_acquire); });
        if (!outstanding && !products.load(std::memory_order_acquire)) return;
      }
      // Wait until the lead publishes another job or has none left.
      while (round.load(std::memory_order_acquire) == seen && (pending() || products.load(std::memory_order_acquire)))
        if (!serve()) doze();
      if (round.load(std::memory_order_acquire) == seen) continue;
      ++seen;
      if (cluster() == leadCluster.load(std::memory_order_relaxed)) sharedRun.fetch_add(1, std::memory_order_relaxed);
      share(rowsOut);
      left.fetch_sub(1, std::memory_order_release);
    }
  }
  bool pending() const { return outstanding.load(std::memory_order_acquire) != 0; }

  const Shape shape;
  const uint32_t mostRows, threads;
  std::array<float, kRotation> signs{};
  Aligned<float> gate, up;
  Aligned<int8_t> intermediate;
  std::vector<float> scales;

  std::mutex mutex;
  std::condition_variable wake;
  std::deque<Job> jobs;
  std::atomic<uint32_t> outstanding{0}; // queued or running
  bool stopping = false;

  Job job; // the lead's; the others read it between `round` and `left`
  std::atomic<uint64_t> round{0}, jobsRun{0}, sharedRun{0};
  std::atomic<uint32_t> left{0}, leadCluster{0};
  std::array<std::atomic<uint32_t>, 3> next{}, finished{};

  std::deque<Product> productJobs;     // under `mutex`
  std::atomic<uint32_t> products{0};   // queued or running
  std::optional<Product> waiting;      // the next one, `publishing`'s holder's
  Product product;                     // the open one, whose pieces the threads read
  std::atomic<bool> publishing{false}, open{false};
  std::atomic<uint64_t> ticket{~uint32_t{0} >> 1};
  std::atomic<uint32_t> productFinished{0};
  std::vector<Aligned<int8_t>> scratch;
#ifdef SPLASH_CPU_INSTRUMENTATION
  MatrixFfnInstrumentation::Faults faults = std::exchange(armedFaults, {});
  uint64_t sequence = 0, productSequence = 0;
  std::atomic<uint64_t> overtaken{0};
#endif
  std::vector<std::thread> workers;
};

bool MatrixFfn::supported() noexcept {
  int bytes = 0;
  size_t size = sizeof bytes;
  return feature("hw.optional.arm.FEAT_SME2") && feature("hw.optional.arm.SME_I8I32") &&
         !sysctlbyname("hw.optional.arm.sme_max_svl_b", &bytes, &size, nullptr, 0) && bytes == int(kVector);
}

uint64_t MatrixFfn::plannedBytes(Shape shape, uint32_t mostRows) noexcept {
  const uint64_t values = uint64_t{(mostRows + kPanel - 1) / kPanel * kPanel} * shape.channels;
  return 2 * pages(values * sizeof(float)) + pages(values) + kThreads * pages(uint64_t{kPanel} * shape.channels);
}

MatrixFfn::MatrixFfn(Shape shape, uint32_t mostRows, std::span<const float, kRotation> signs, uint32_t threads,
                     const Memory &memory) {
  if (!shape.hidden || shape.hidden % kPanel || !shape.channels || shape.channels % kRotation || !mostRows || !threads)
    throw std::invalid_argument("matrix FFN share is not of whole panels and rotations");
  if (shape.product % kProductPiece) throw std::invalid_argument("matrix FFN product is not of whole pieces");
  if (!supported()) throw std::runtime_error("this Mac has no matrix units of 64-byte vectors");
  state_ = std::make_unique<State>(shape, mostRows, signs, threads, memory);
  State &state = *state_;
  for (uint32_t thread = 0; thread < threads; ++thread)
    state.scratch.push_back(aligned<int8_t>(uint64_t{kPanel} * shape.channels, memory));
  for (uint32_t thread = 0; thread < threads; ++thread)
    state.workers.emplace_back([&state, thread] {
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
      pthread_setname_np("splash matrix ffn");
      if (thread) state.follow(state.scratch[thread].get());
      else state.lead(state.scratch[thread].get());
    });
}

MatrixFfn::~MatrixFfn() {
  if (!state_) return;
  {
    std::lock_guard lock(state_->mutex);
    state_->stopping = true;
  }
  state_->wake.notify_all();
  for (std::thread &worker : state_->workers) worker.join();
}

void MatrixFfn::queue(Job job) {
  if (!job.ready || !job.done || !job.rows.rows || job.rows.rows > state_->mostRows || job.rows.stride < job.rows.rows)
    throw std::invalid_argument("matrix FFN job without its rows or its ends");
  {
    std::lock_guard lock(state_->mutex);
    state_->jobs.push_back(std::move(job));
    ++state_->outstanding;
  }
  state_->wake.notify_all();
}

void MatrixFfn::queue(Product product) {
  if (!product.ready || !product.done || !state_->shape.product || !product.rows || product.rows > state_->mostRows)
    throw std::invalid_argument("matrix FFN product without its rows or its ends");
  {
    std::lock_guard lock(state_->mutex);
    state_->productJobs.push_back(std::move(product));
    state_->products.fetch_add(1, std::memory_order_release);
  }
  state_->wake.notify_all();
}

#ifdef SPLASH_CPU_INSTRUMENTATION
void MatrixFfnInstrumentation::arm(Faults faults) { armedFaults = faults; }
uint64_t MatrixFfnInstrumentation::overtaken(const MatrixFfn &share) { return share.state_->overtaken.load(); }
#endif

MatrixFfn::Placement MatrixFfn::placement() const noexcept {
  return {state_->jobsRun.load(std::memory_order_relaxed), state_->sharedRun.load(std::memory_order_relaxed)};
}

} // namespace splash::cpu
