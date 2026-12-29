#include "cpu/HistoryAttention.hpp"

#include "cpu/Doze.hpp"
#include "cpu/MatrixFfn.hpp"

#include <arm_neon.h>
#include <arm_sme.h>
#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

namespace splash::cpu {

namespace {

constexpr uint32_t R = HistoryAttention::kRows, D = HistoryAttention::kDimensions, N = HistoryAttention::kPageTokens;
constexpr float kLog2e = 1.44269504088896341f, kTop = 12.0f, kRoom = 2.9f, kLeast = -26.0f;
#pragma clang attribute push(__attribute__((target("sme2"))), apply_to = function)
// Computes rounded int16 scores for [tokens][32 rows] in units of 2^shift. `k` is [tokens/32][32 groups][32 tokens][4];
// `q` is [32 groups][32 rows][4].
__arm_locally_streaming __arm_new("za") inline void scores(const int8_t *q, const int8_t *k, uint32_t tokens, int shift,
                                                           int16_t *out) {
  const svbool_t all = svptrue_b8();
  const svcount_t c16 = svptrue_c16();
  const svint32_t by = svdup_s32(-shift);
  for (uint32_t page = 0; page < tokens / N; ++page, k += N * D, out += N * R) {
    svzero_za();
    for (uint32_t g = 0; g < D / 4; ++g) {
      const svint8_t k0 = svld1_s8(all, k + g * 128), k1 = svld1_s8(all, k + g * 128 + 64),
                     q0 = svld1_s8(all, q + g * 128), q1 = svld1_s8(all, q + g * 128 + 64);
      svmopa_za32_s8_m(0, all, all, k0, q0);
      svmopa_za32_s8_m(1, all, all, k0, q1);
      svmopa_za32_s8_m(2, all, all, k1, q0);
      svmopa_za32_s8_m(3, all, all, k1, q1);
    }
    for (uint32_t t = 0; t < 16; t += 4) {
      const svint32x4_t a = svrshl_single_s32_x4(svread_hor_za32_s32_vg4(0, t), by),
                        b = svrshl_single_s32_x4(svread_hor_za32_s32_vg4(1, t), by),
                        c = svrshl_single_s32_x4(svread_hor_za32_s32_vg4(2, t), by),
                        d = svrshl_single_s32_x4(svread_hor_za32_s32_vg4(3, t), by);
      svst1_s16_x4(c16, out + t * R,
                   svcreate4_s16(svqcvt_s16_s32_x2(svcreate2_s32(svget4_s32(a, 0), svget4_s32(b, 0))),
                                 svqcvt_s16_s32_x2(svcreate2_s32(svget4_s32(a, 1), svget4_s32(b, 1))),
                                 svqcvt_s16_s32_x2(svcreate2_s32(svget4_s32(a, 2), svget4_s32(b, 2))),
                                 svqcvt_s16_s32_x2(svcreate2_s32(svget4_s32(a, 3), svget4_s32(b, 3)))));
      svst1_s16_x4(c16, out + (t + 16) * R,
                   svcreate4_s16(svqcvt_s16_s32_x2(svcreate2_s32(svget4_s32(c, 0), svget4_s32(d, 0))),
                                 svqcvt_s16_s32_x2(svcreate2_s32(svget4_s32(c, 1), svget4_s32(d, 1))),
                                 svqcvt_s16_s32_x2(svcreate2_s32(svget4_s32(c, 2), svget4_s32(d, 2))),
                                 svqcvt_s16_s32_x2(svcreate2_s32(svget4_s32(c, 3), svget4_s32(d, 3)))));
    }
  }
}
// Computes fp32 scores for [tokens][32 rows] from bf16 queries and keys. `k` is [tokens/32][64 pairs][32 tokens][2];
// `q` is [64 pairs][32 rows][2].
__arm_locally_streaming __arm_new("za") inline void wideScores(const uint16_t *q, const uint16_t *k, uint32_t tokens,
                                                               float *out) {
  const svbool_t h = svptrue_b16();
  const svcount_t c16 = svptrue_c16(), c32 = svptrue_c32();
#define ATTN_AT(x) svld1_bf16_x2(c16, reinterpret_cast<const bfloat16_t *>(x))
  for (uint32_t page = 0; page < tokens / N; ++page, k += N * D, out += N * R) {
    svzero_za();
    for (uint32_t g = 0; g < D / 2; g += 2) {
      const svbfloat16x4_t key = svld1_bf16_x4(c16, reinterpret_cast<const bfloat16_t *>(k + g * 64)),
                           row = svld1_bf16_x4(c16, reinterpret_cast<const bfloat16_t *>(q + g * 64));
      svmopa_za32_bf16_m(0, h, h, svget4_bf16(key, 0), svget4_bf16(row, 0));
      svmopa_za32_bf16_m(1, h, h, svget4_bf16(key, 0), svget4_bf16(row, 1));
      svmopa_za32_bf16_m(2, h, h, svget4_bf16(key, 1), svget4_bf16(row, 0));
      svmopa_za32_bf16_m(3, h, h, svget4_bf16(key, 1), svget4_bf16(row, 1));
      svmopa_za32_bf16_m(0, h, h, svget4_bf16(key, 2), svget4_bf16(row, 2));
      svmopa_za32_bf16_m(1, h, h, svget4_bf16(key, 2), svget4_bf16(row, 3));
      svmopa_za32_bf16_m(2, h, h, svget4_bf16(key, 3), svget4_bf16(row, 2));
      svmopa_za32_bf16_m(3, h, h, svget4_bf16(key, 3), svget4_bf16(row, 3));
    }
    for (uint32_t t = 0; t < 16; t += 4) {
      const svfloat32x4_t a = svread_hor_za32_f32_vg4(0, t), b = svread_hor_za32_f32_vg4(1, t),
                          c = svread_hor_za32_f32_vg4(2, t), d = svread_hor_za32_f32_vg4(3, t);
#define ATTN_PUT(token, left, right, i)                                                                                \
  svst1_f32_x2(c32, out + (token + i) * R, svcreate2_f32(svget4_f32(left, i), svget4_f32(right, i)))
      ATTN_PUT(t, a, b, 0);
      ATTN_PUT(t, a, b, 1);
      ATTN_PUT(t, a, b, 2);
      ATTN_PUT(t, a, b, 3);
      ATTN_PUT(t + 16, c, d, 0);
      ATTN_PUT(t + 16, c, d, 1);
      ATTN_PUT(t + 16, c, d, 2);
      ATTN_PUT(t + 16, c, d, 3);
#undef ATTN_PUT
    }
  }
#undef ATTN_AT
}
// Computes `sum += p × v` from pair `first`. `p` is [tokens/2][32 rows][2]; `v` is [4][stride/2][32 dimensions][2];
// `sum` is [32][128].
__arm_locally_streaming __arm_new("za") inline void values(const _Float16 *p, const _Float16 *v, uint32_t stride,
                                                           uint32_t tokens, float *sum) {
  const svbool_t h = svptrue_b16(), all = svptrue_b32();
#define ATTN_AT(x) svld1_f16(h, reinterpret_cast<const float16_t *>(x))
  for (uint32_t part = 0; part < D / 32; ++part, v += size_t{stride} * 32) {
    svzero_za();
    for (uint32_t t = 0; t < tokens / 2; ++t) {
      const svfloat16_t p0 = ATTN_AT(p + t * 64), p1 = ATTN_AT(p + t * 64 + 32), v0 = ATTN_AT(v + t * 64),
                        v1 = ATTN_AT(v + t * 64 + 32);
      svmopa_za32_f16_m(0, h, h, p0, v0);
      svmopa_za32_f16_m(1, h, h, p0, v1);
      svmopa_za32_f16_m(2, h, h, p1, v0);
      svmopa_za32_f16_m(3, h, h, p1, v1);
    }
    for (uint32_t r = 0; r < 16; r += 4) {
      const svfloat32x4_t a = svread_hor_za32_f32_vg4(0, r), b = svread_hor_za32_f32_vg4(1, r),
                          c = svread_hor_za32_f32_vg4(2, r), d = svread_hor_za32_f32_vg4(3, r);
#define ATTN_ADD(row, low, high)                                                                                       \
  {                                                                                                                    \
    float *const to = sum + (row) * D + part * 32;                                                                     \
    svst1_f32(all, to, svadd_f32_x(all, svld1_f32(all, to), low));                                                     \
    svst1_f32(all, to + 16, svadd_f32_x(all, svld1_f32(all, to + 16), high));                                          \
  }
      ATTN_ADD(r, svget4_f32(a, 0), svget4_f32(b, 0));
      ATTN_ADD(r + 1, svget4_f32(a, 1), svget4_f32(b, 1));
      ATTN_ADD(r + 2, svget4_f32(a, 2), svget4_f32(b, 2));
      ATTN_ADD(r + 3, svget4_f32(a, 3), svget4_f32(b, 3));
      ATTN_ADD(r + 16, svget4_f32(c, 0), svget4_f32(d, 0));
      ATTN_ADD(r + 17, svget4_f32(c, 1), svget4_f32(d, 1));
      ATTN_ADD(r + 18, svget4_f32(c, 2), svget4_f32(d, 2));
      ATTN_ADD(r + 19, svget4_f32(c, 3), svget4_f32(d, 3));
    }
  }
#undef ATTN_ADD
#undef ATTN_AT
}
#pragma clang attribute pop
// `y` is a score times a power of two: score / 2^shift × key × row × 2^power / 1024. `key` and `row` use Q15; row
// rounds up.
struct Scales {
  int16_t row[R], power[R];
};
// Rows of `y` use units of 2^-(10 - wide). `kMost` leaves headroom so no value below it saturates.
constexpr int16_t kRoomed = int16_t(kRoom * 1024), kMost = 16383 - kRoomed;
struct Held {
  int16x8_t row[4], up[4];
};
inline Held held(const Scales &c, int wide) {
  Held h;
  for (int i = 0; i < 4; ++i)
    h.row[i] = vld1q_s16(c.row + i * 8), h.up[i] = vsubq_s16(vld1q_s16(c.power + i * 8), vdupq_n_s16(int16_t(wide)));
  return h;
}
inline int16x8_t scaled(int16x8_t s, int16_t key, int16x8_t row, int16x8_t up) {
  return vqrdmulhq_s16(vqrshlq_s16(vqrdmulhq_n_s16(s, key), up), row);
}
// For each row, returns its largest `y` and the first token with that value; also finds the largest across rows.
inline int16_t most(const int16_t *s, const int16_t *key, const Held &h, uint32_t tokens, int16_t *top, int16_t *at) {
  int16x8_t m[4], where[4];
  for (auto &x : m) x = vdupq_n_s16(INT16_MIN);
  for (auto &x : where) x = vdupq_n_s16(0);
  for (uint32_t t = 0; t < tokens; ++t)
    for (int i = 0; i < 4; ++i) {
      const int16x8_t y = scaled(vld1q_s16(s + t * R + i * 8), key[t], h.row[i], h.up[i]);
      where[i] = vbslq_s16(vcgtq_s16(y, m[i]), vdupq_n_s16(static_cast<int16_t>(t)), where[i]);
      m[i] = vmaxq_s16(m[i], y);
    }
  int16_t all = INT16_MIN;
  for (int i = 0; i < 4; ++i) {
    vst1q_s16(top + i * 8, m[i]);
    vst1q_s16(at + i * 8, where[i]);
    all = std::max(all, vmaxvq_s16(m[i]));
  }
  return all;
}
// Computes fp16 weights `p = 2^(y - top + kTop)` and row sums. Values more than `kLeast` powers below the top become
// the floor. Returns false if any value exceeds fp16 range and no weight is kept.
inline bool weights(const int16_t *s, const int16_t *key, const Held &c, int wide, const int16_t *top, uint32_t tokens,
                    _Float16 *p, float *sum) {
  int16x8_t ref[4], high = vdupq_n_s16(INT16_MIN);
  float32x4_t add[8];
  for (auto &x : add) x = vdupq_n_f32(0);
  const int16x8_t up = vdupq_n_s16(int16_t(wide));
  for (int i = 0; i < 4; ++i) ref[i] = vld1q_s16(top + i * 8);
  const int16x8_t low = vdupq_n_s16(int16_t(kLeast * 1024)), mantissa = vdupq_n_s16(1023),
                  lift = vdupq_n_s16(int16_t(kTop * 1024));
  const float16x8_t units = vdupq_n_f16(1.0f), a3 = vdupq_n_f16(0.0790f), a2 = vdupq_n_f16(0.2246f),
                    a1 = vdupq_n_f16(0.6964f);
  for (uint32_t t = 0; t < tokens; t += 2, p += 64)
    for (int i = 0; i < 4; ++i) {
      float16x8_t e[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        // Clamps differences to 32 powers of two below the row top; lower values saturate.
        int16x8_t y = vqshlq_s16(
            vqsubq_s16(scaled(vld1q_s16(s + (t + u) * R + i * 8), key[t + u], c.row[i], c.up[i]), ref[i]), up);
        high = vmaxq_s16(high, y);
        y = vmaxq_s16(y, low);
        const int16x8_t part = vandq_s16(y, mantissa);
        const float16x8_t f = vcvtq_n_f16_s16(part, 10);
        const float16x8_t g = vfmaq_f16(units, f, vfmaq_f16(a1, f, vfmaq_f16(a2, f, a3)));
        e[u] = vreinterpretq_f16_s16(vaddq_s16(vreinterpretq_s16_f16(g), vsubq_s16(vaddq_s16(y, lift), part)));
      }
      const float16x8_t both = vaddq_f16(e[0], e[1]);
      add[2 * i] = vfmlalq_low_f16(add[2 * i], both, units);
      add[2 * i + 1] = vfmlalq_high_f16(add[2 * i + 1], both, units);
      vst1q_f16(reinterpret_cast<float16_t *>(p + i * 16), vzip1q_f16(e[0], e[1]));
      vst1q_f16(reinterpret_cast<float16_t *>(p + i * 16 + 8), vzip2q_f16(e[0], e[1]));
    }
  if (vmaxvq_s16(high) >= kRoomed) return false;
  for (int i = 0; i < 8; ++i) vst1q_f32(sum + i * 4, vaddq_f32(vld1q_f32(sum + i * 4), add[i]));
  return true;
}
// One packed layer KV head: keys [tokens/32][32 groups][32 tokens][4], scales and Q15 key scales, and values
// [4][tokens/2][32 dimensions][2], normalized by the largest scale.
struct Span {
  const int8_t *keys;
  const float *scale;
  const int16_t *keyScale;
  const _Float16 *values;
  uint32_t tokens;
};
// Fuses 32 query rows over one KV head's history. Rows use weights 2^(y - reference + kTop), sums, and value sums
// [32][128]. Each reference is the largest `y` so far or one `kRoom` below it. Quantized `y` rounds within 16 bits; its
// codes and scales give the natural score.
constexpr uint32_t kBlock = 512;
struct Work {
  alignas(128) union {
    int16_t s[kBlock * R];
    float wide[kBlock * R];
  };
  alignas(128) _Float16 p[kBlock * R];
};
inline void rows(const int8_t *q, const float *scale, const Scales &c, const Span &h, int shift, Work &w,
                 float *reference, float *sum, float *out) {
  std::fill_n(sum, R, 0.0f);
  std::fill_n(out, R * D, 0.0f);
  const auto score = [&](uint32_t r, uint32_t t) {
    const int8_t *const k = h.keys + size_t{t / N} * N * D + t % N * 4, *const row = q + r * 4;
    int32_t dot = 0;
    for (uint32_t g = 0; g < D / 4; ++g)
      for (uint32_t i = 0; i < 4; ++i) dot += int32_t{k[g * N * 4 + i]} * row[g * R * 4 + i];
    return float(dot) * scale[r] * h.scale[t];
  };
  int wide = 0; // the y's are in 2^-(10 - wide)
  Held by{};
  alignas(16) int16_t top[R], at[R];
  // Chooses the smallest exponent that holds every block top without exceeding `kMost`, up to exponent 10.
  const auto look = [&](const int16_t *key, uint32_t n, int from, int16_t *now) {
    int e = from;
    for (;; ++e) {
      by = held(c, e);
      if (most(w.s, key, by, n, now, at) <= kMost || e == 10) return e;
    }
  };
  for (uint32_t t = 0; t < h.tokens; t += kBlock) {
    const uint32_t n = std::min(kBlock, h.tokens - t);
    scores(q, h.keys + size_t{t} * D, n, shift, w.s);
    if (!t) {
      wide = look(h.keyScale, n, 0, top);
      for (uint32_t r = 0; r < R; ++r) reference[r] = score(r, at[r]);
    }
    if (!weights(w.s, h.keyScale + t, by, wide, top, n, w.p, sum)) {
      alignas(16) int16_t now[R];
      const int e = look(h.keyScale + t, n, wide, now);
      for (uint32_t r = 0; r < R; ++r) {
        top[r] = int16_t(top[r] >> (e - wide));
        if (now[r] <= top[r]) continue;
        top[r] = now[r];
        const float next = score(r, t + at[r]), f = std::exp(reference[r] - next);
        reference[r] = next;
        sum[r] *= f;
        for (uint32_t d = 0; d < D; ++d) out[r * D + d] *= f;
      }
      wide = e;
      weights(w.s, h.keyScale + t, by, wide, top, n, w.p, sum);
    }
    values(w.p, h.values + size_t{t} * 32, h.tokens, n, out);
  }
}

// GPU score scale for 128 heads (`splash_attention_scale`).
constexpr float kScoreScale = 0.08838834764831845f;

// Computes fp16 weights `p = 2^(y + kTop)` and row sums. `y` is the score's power-of-two offset below `top`; values
// below `kLeast` use the floor and none exceed `kRoom`.
inline void wideWeights(const float *s, const float *top, uint32_t tokens, _Float16 *p, float *sum) {
  constexpr float kUnit = kScoreScale * kLog2e * 1024;
  float32x4_t add[8], under[8];
  for (int i = 0; i < 8; ++i) add[i] = vdupq_n_f32(0), under[i] = vmulq_n_f32(vld1q_f32(top + i * 4), -kUnit);
  const int16x8_t low = vdupq_n_s16(int16_t(kLeast * 1024)), mantissa = vdupq_n_s16(1023),
                  lift = vdupq_n_s16(int16_t(kTop * 1024));
  const float16x8_t units = vdupq_n_f16(1.0f), a3 = vdupq_n_f16(0.0790f), a2 = vdupq_n_f16(0.2246f),
                    a1 = vdupq_n_f16(0.6964f);
  for (uint32_t t = 0; t < tokens; t += 2, p += 64)
    for (int i = 0; i < 4; ++i) {
      float16x8_t e[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const float *const from = s + (t + u) * R + i * 8;
        const int32x4_t left = vcvtnq_s32_f32(vfmaq_n_f32(under[2 * i], vld1q_f32(from), kUnit)),
                        right = vcvtnq_s32_f32(vfmaq_n_f32(under[2 * i + 1], vld1q_f32(from + 4), kUnit));
        const int16x8_t y = vmaxq_s16(vqmovn_high_s32(vqmovn_s32(left), right), low);
        const int16x8_t part = vandq_s16(y, mantissa);
        const float16x8_t f = vcvtq_n_f16_s16(part, 10);
        const float16x8_t g = vfmaq_f16(units, f, vfmaq_f16(a1, f, vfmaq_f16(a2, f, a3)));
        e[u] = vreinterpretq_f16_s16(vaddq_s16(vreinterpretq_s16_f16(g), vsubq_s16(vaddq_s16(y, lift), part)));
      }
      const float16x8_t both = vaddq_f16(e[0], e[1]);
      add[2 * i] = vfmlalq_low_f16(add[2 * i], both, units);
      add[2 * i + 1] = vfmlalq_high_f16(add[2 * i + 1], both, units);
      vst1q_f16(reinterpret_cast<float16_t *>(p + i * 16), vzip1q_f16(e[0], e[1]));
      vst1q_f16(reinterpret_cast<float16_t *>(p + i * 16 + 8), vzip2q_f16(e[0], e[1]));
    }
  for (int i = 0; i < 8; ++i) vst1q_f32(sum + i * 4, vaddq_f32(vld1q_f32(sum + i * 4), add[i]));
}
// Largest score in each row.
inline void largest(const float *s, uint32_t tokens, float *now) {
  float32x4_t m[8];
  for (int i = 0; i < 8; ++i) m[i] = vld1q_f32(s + i * 4);
  for (uint32_t t = 1; t < tokens; ++t)
    for (int i = 0; i < 8; ++i) m[i] = vmaxq_f32(m[i], vld1q_f32(s + t * R + i * 4));
  for (int i = 0; i < 8; ++i) vst1q_f32(now + i * 4, m[i]);
}
// Like `rows()` for bf16 history. Keys are [tokens/32][64 pairs][32 tokens][2]; values are [4][tokens/2][32
// dimensions][2]. Each row references its largest score so far or one `kRoom` below it.
inline void wideRows(const uint16_t *q, const uint16_t *keys, const _Float16 *held, uint32_t tokens, Work &w,
                     float *reference, float *sum, float *out) {
  std::fill_n(sum, R, 0.0f);
  std::fill_n(out, R * D, 0.0f);
  alignas(64) float top[R], now[R];
  for (uint32_t t = 0; t < tokens; t += kBlock) {
    const uint32_t n = std::min(kBlock, tokens - t);
    wideScores(q, keys + size_t{t} * D, n, w.wide);
    largest(w.wide, n, now);
    for (uint32_t r = 0; r < R; ++r) {
      if (!t) top[r] = now[r];
      if ((now[r] - top[r]) * (kScoreScale * kLog2e) < kRoom) continue;
      const float f = std::exp((top[r] - now[r]) * kScoreScale);
      top[r] = now[r];
      sum[r] *= f;
      for (uint32_t d = 0; d < D; ++d) out[r * D + d] *= f;
    }
    wideWeights(w.wide, top, n, w.p, sum);
    values(w.p, held + size_t{t} * 32, tokens, n, out);
  }
  for (uint32_t r = 0; r < R; ++r) reference[r] = top[r] * kScoreScale;
}
// Packs 32 rows of bf16 queries into [64 pairs][32 rows][2]. Returns false if any value is not finite.
bool widePanel(const uint16_t *queries, uint16_t *panel) {
  uint16x8_t largest = vdupq_n_u16(0);
  for (uint32_t r = 0; r < R; ++r, queries += D) {
    for (uint32_t d = 0; d < D; d += 8)
      largest = vmaxq_u16(largest, vandq_u16(vld1q_u16(queries + d), vdupq_n_u16(0x7fff)));
    for (uint32_t g = 0; g < D / 2; ++g) std::memcpy(panel + (g * R + r) * 2, queries + g * 2, 4);
  }
  return vmaxvq_u16(largest) < 0x7f80;
}
// Largest magnitude among `count` bf16 values, returned as bits. Returns 0x7f80 or greater if any value is not finite.
uint16_t widest(const uint16_t *x, size_t count) {
  uint16x8_t m[4];
  for (auto &v : m) v = vdupq_n_u16(0);
  for (size_t i = 0; i < count; i += 32)
    for (int k = 0; k < 4; ++k) m[k] = vmaxq_u16(m[k], vandq_u16(vld1q_u16(x + i + k * 8), vdupq_n_u16(0x7fff)));
  return vmaxvq_u16(vmaxq_u16(vmaxq_u16(m[0], m[1]), vmaxq_u16(m[2], m[3])));
}

template <class T> struct Free final {
  void operator()(T *memory) const noexcept { std::free(memory); }
};
template <class T> using Aligned = std::unique_ptr<T[], Free<T>>;
template <class T> constexpr uint64_t alignedBytes(uint64_t count) {
  return (count * sizeof(T) + 16383) / 16384 * 16384;
}
template <class T> Aligned<T> aligned(uint64_t count) {
  void *const memory = std::aligned_alloc(16384, alignedBytes<T>(count));
  if (!memory) throw std::bad_alloc();
  return Aligned<T>(static_cast<T *>(memory));
}

// Encodes 32 query rows as GPU codes (`splash_attention_query_codes`), each with max magnitude 127. `panel` is [32
// groups][32 rows][4]; also records row scales and the largest squared code length. Returns false if a query is not
// finite.
bool codes(const uint16_t *queries, int8_t *panel, float *scale, int32_t &longest) {
  bool finite = true;
  longest = 0;
  for (uint32_t r = 0; r < R; ++r, queries += D) {
    float x[D];
    float32x4_t largest = vdupq_n_f32(0);
    for (uint32_t d = 0; d < D; d += 8) {
      const uint16x8_t bits = vld1q_u16(queries + d);
      const float32x4_t low = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits), 16)),
                        high = vreinterpretq_f32_u32(vshll_high_n_u16(bits, 16));
      vst1q_f32(x + d, low);
      vst1q_f32(x + d + 4, high);
      largest = vmaxq_f32(largest, vmaxq_f32(vabsq_f32(low), vabsq_f32(high))); // a NaN stays
    }
    const float peak = vmaxvq_f32(largest);
    finite &= std::isfinite(peak);
    const bool coded = peak > 0x1p-100f;
    scale[r] = coded ? peak / 127.0f : 0.0f;
    const float inverse = coded ? 127.0f / peak : 0.0f;
    int8_t code[D];
    int32x4_t length = vdupq_n_s32(0);
    for (uint32_t d = 0; d < D; d += 16) {
      int32x4_t q[4];
      for (int i = 0; i < 4; ++i) q[i] = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + d + i * 4), inverse));
      const int8x16_t c = vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q[0]), vqmovn_s32(q[1]))),
                                               vqmovn_s16(vcombine_s16(vqmovn_s32(q[2]), vqmovn_s32(q[3])))),
                                   vdupq_n_s8(-127));
      length = vdotq_s32(length, c, c);
      vst1q_s8(code + d, c);
    }
    longest = std::max(longest, vaddvq_s32(length));
    for (uint32_t g = 0; g < D / 4; ++g) std::memcpy(panel + (g * R + r) * 4, code + g * 4, 4);
  }
  return finite;
}

} // namespace

struct HistoryAttention::State final {
  State(Shape shape_, uint32_t threads_)
      : shape(shape_), threads(threads_), mostTokens(uint64_t{shape_.mostPages} * N),
        wide(shape_.elements == Elements::Bf16),
        keys(aligned<int8_t>(shape.kvHeads * mostTokens * D * (wide ? sizeof(uint16_t) : 1))),
        values(aligned<_Float16>(shape.kvHeads * mostTokens * D)),
        keyScales(wide ? nullptr : aligned<int16_t>(shape.kvHeads * mostTokens)),
        exactScales(wide ? nullptr : aligned<float>(shape.kvHeads * mostTokens)), heads(shape.kvHeads) {}

  // One packed KV head.
  struct Head final {
    float keyScale = 0, valueScale = 0; // the largest; of bf16 values, what their fp16 forms are to be multiplied by
    std::atomic<int32_t> longest{0};    // squared length of a token's key codes
  };
  struct Scratch final {
    Work work;
    alignas(64) union {
      int8_t panel[R * D];
      uint16_t widePanel[R * D];
    };
    float out[R * D];
  };

  // Measures the largest key and value scales across each layer's pages before worker threads pack them.
  void measure() {
    finite = true;
    for (uint32_t h = 0; h < shape.kvHeads; ++h) {
      if (wide) {
        uint16_t key = 0, value = 0;
        for (const Page &page : *packed) {
          key = std::max(key, widest(static_cast<const uint16_t *>(page.keys) + size_t{h} * N * D, N * D));
          value = std::max(value, widest(static_cast<const uint16_t *>(page.values) + size_t{h} * N * D, N * D));
        }
        finite &= key < 0x7f80 && value < 0x7f80;
        // Rounds the largest magnitude down to a power of two below 2^15; values above 2^-32 of it keep their bits.
        heads[h].valueScale = std::ldexp(1.0f, std::max(int(value >> 7) - 127 - 14, -126));
        continue;
      }
      float key = 0, value = 0;
      for (const Page &page : *packed)
        for (uint32_t t = h * N; t < (h + 1) * N; ++t) {
          finite &= std::isfinite(page.keyScales[t]) && std::isfinite(page.valueScales[t]);
          key = std::max(key, page.keyScales[t]);
          value = std::max(value, page.valueScales[t]);
        }
      heads[h].keyScale = key;
      heads[h].valueScale = value;
      heads[h].longest.store(0, std::memory_order_relaxed);
    }
  }

  // Packs one page for one KV head.
  void pack(uint32_t index) {
    const uint32_t h = index % shape.kvHeads, p = index / shape.kvHeads;
    const Page &page = (*packed)[p];
    Head &head = heads[h];
    const size_t tokens = packed->size() * N;
    if (wide) {
      const uint16_t *const k = static_cast<const uint16_t *>(page.keys) + size_t{h} * N * D,
                     *const v = static_cast<const uint16_t *>(page.values) + size_t{h} * N * D;
      uint16_t *const to = reinterpret_cast<uint16_t *>(keys.get()) + (h * mostTokens + size_t{p} * N) * D;
      for (uint32_t t = 0; t < N; ++t)
        for (uint32_t g = 0; g < D / 2; ++g) std::memcpy(to + (g * N + t) * 2, k + size_t{t} * D + g * 2, 4);
      const float factor = 1.0f / head.valueScale;
      _Float16 *const out = values.get() + h * mostTokens * D;
      for (uint32_t d = 0; d < D; ++d) {
        _Float16 *const row = out + (d / 32 * (tokens / 2) + size_t{p} * (N / 2)) * 64 + d % 32 * 2;
        for (uint32_t t = 0; t < N; t += 8) {
          const uint16x8_t bits = vld1q_u16(v + size_t{d} * N + t);
          const float32x4_t low = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits), 16)),
                            high = vreinterpretq_f32_u32(vshll_high_n_u16(bits, 16));
          uint32_t pair[4];
          vst1q_u32(pair, vreinterpretq_u32_f16(vcvt_high_f16_f32(vcvt_f16_f32(vmulq_n_f32(low, factor)),
                                                                 vmulq_n_f32(high, factor))));
          for (uint32_t i = 0; i < 4; ++i) std::memcpy(row + (t / 2 + i) * 64, pair + i, 4);
        }
      }
      return;
    }
    const int8_t *const k = static_cast<const int8_t *>(page.keys) + size_t{h} * N * D,
                 *const v = static_cast<const int8_t *>(page.values) + size_t{h} * N * D;
    int8_t *const to = keys.get() + h * mostTokens * D + size_t{p} * N * D;
    int16_t *const scales = keyScales.get() + h * mostTokens + size_t{p} * N;
    float *const exact = exactScales.get() + h * mostTokens + size_t{p} * N;
    const float byKey = head.keyScale > 0 ? 32768.0f / head.keyScale : 0.0f;
    const float byValue = head.valueScale > 0 ? 1.0f / head.valueScale : 0.0f;
    int32_t longest = 0;
    float factor[N];
    for (uint32_t t = 0; t < N; ++t) {
      const int8_t *const code = k + size_t{t} * D;
      for (uint32_t g = 0; g < D / 4; ++g) std::memcpy(to + (g * N + t) * 4, code + g * 4, 4);
      int32x4_t length = vdupq_n_s32(0);
      for (uint32_t d = 0; d < D; d += 16) {
        const int8x16_t c = vld1q_s8(code + d);
        length = vdotq_s32(length, c, c);
      }
      longest = std::max(longest, vaddvq_s32(length));
      exact[t] = page.keyScales[h * N + t];
      scales[t] = static_cast<int16_t>(std::min(32767.0f, std::rint(page.keyScales[h * N + t] * byKey)));
      factor[t] = page.valueScales[h * N + t] * byValue;
    }
    for (int32_t seen = head.longest.load(std::memory_order_relaxed);
         seen < longest && !head.longest.compare_exchange_weak(seen, longest, std::memory_order_relaxed);) {}
    _Float16 *const out = values.get() + h * mostTokens * D;
    for (uint32_t d = 0; d < D; ++d) {
      const int8_t *const code = v + size_t{d} * N;
      _Float16 *const row = out + (d / 32 * (tokens / 2) + size_t{p} * (N / 2)) * 64 + d % 32 * 2;
      for (uint32_t t = 0; t < N; t += 8) {
        const int16x8_t c = vmovl_s8(vld1_s8(code + t));
        const float16x8_t x =
            vcvt_high_f16_f32(vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(c))), vld1q_f32(factor + t))),
                              vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(c)), vld1q_f32(factor + t + 4)));
        const uint32x4_t pairs = vreinterpretq_u32_f16(x);
        uint32_t pair[4];
        vst1q_u32(pair, pairs);
        for (uint32_t i = 0; i < 4; ++i) std::memcpy(row + (t / 2 + i) * 64, pair + i, 4);
      }
    }
  }

  // Attends one part of one KV head: whole query rows.
  void attend(uint32_t index, Scratch &scratch) {
    const uint32_t parts = static_cast<uint32_t>(job.slots.size()) / shape.kvHeads, h = index / parts,
                   part = index % parts;
    const uint64_t slot = job.slots[index];
    const uint16_t *const queries =
        job.queries + (uint64_t{h} * job.stride * shape.headsPerKvHead + uint64_t{part} * job.partRows) * D;
    float *const partials = job.partials + slot * job.partRows * D, *const statistics =
                                                                        job.statistics + slot * job.partRows * 2;
    const auto tokens = static_cast<uint32_t>(packed->size() * N);
    const Head &head = heads[h];
    const _Float16 *const held = values.get() + h * mostTokens * D;
    for (uint32_t from = 0; from < job.partRows; from += R) {
      float scale[R], reference[R], sum[R];
      int32_t longest = 0;
      const uint16_t *const own = queries + uint64_t{from} * D;
      if (!(wide ? widePanel(own, scratch.widePanel) : codes(own, scratch.panel, scale, longest)) || !finite) {
        // Matches GPU behavior: if any query row is non-finite, all output rows are NaN.
        std::fill_n(partials + uint64_t{from} * D, R * D, std::numeric_limits<float>::quiet_NaN());
        std::fill_n(statistics + from * 2, R * 2, std::numeric_limits<float>::quiet_NaN());
        continue;
      }
      if (wide) {
        wideRows(scratch.widePanel, reinterpret_cast<const uint16_t *>(keys.get()) + h * mostTokens * D, held, tokens,
                 scratch.work, reference, sum, scratch.out);
      } else {
        const Span span{keys.get() + h * mostTokens * D, exactScales.get() + h * mostTokens,
                        keyScales.get() + h * mostTokens, held, tokens};
        // Shifts scores so the largest possible magnitude fits in int16: bound is the square root of the product of
        // query and key code lengths.
        const double bound = std::sqrt(double(longest) * head.longest.load(std::memory_order_relaxed));
        const int shift = bound > 32767 ? static_cast<int>(std::ceil(std::log2(bound / 32767))) : 0;
        Scales by;
        for (uint32_t r = 0; r < R; ++r) {
          int power = 0;
          scale[r] *= kScoreScale;
          const double row = double(scale[r]) * kLog2e * head.keyScale;
          const double fraction = std::frexp(std::ldexp(row, shift + 10), &power);
          by.power[r] = static_cast<int16_t>(power);
          by.row[r] = static_cast<int16_t>(std::min(32767L, std::lrint(fraction * 32768)));
        }
        rows(scratch.panel, scale, by, span, shift, scratch.work, reference, sum, scratch.out);
      }
      const float unit = 0x1p-12f, value = head.valueScale * unit; // 2^-kTop
      for (uint32_t r = 0; r < R; ++r) {
        statistics[(from + r) * 2] = reference[r];
        statistics[(from + r) * 2 + 1] = sum[r] * unit;
      }
      float *const to = partials + uint64_t{from} * D;
      for (uint32_t i = 0; i < R * D; i += 4) vst1q_f32(to + i, vmulq_n_f32(vld1q_f32(scratch.out + i), value));
    }
  }

  // Each thread takes pieces opened by the lead until none remain.
  void share(Scratch &scratch) {
    const uint32_t count = pieces;
    const bool packing = packs;
    for (uint32_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;)
      packing ? pack(i) : attend(i, scratch);
  }
  // Runs `count` pieces across all threads, including the lead.
  void run(bool packing, uint32_t count, Scratch &scratch) {
    packs = packing;
    pieces = count;
    next.store(0, std::memory_order_relaxed);
    left.store(threads - 1, std::memory_order_relaxed);
    round.fetch_add(1, std::memory_order_release);
    round.notify_all();
    share(scratch);
    while (left.load(std::memory_order_acquire)) doze();
  }

  void lead(Scratch &scratch) {
    for (;;) {
      {
        std::unique_lock lock(mutex);
        wake.wait(lock, [&] { return stopping || !jobs.empty(); });
        if (jobs.empty()) break;
        job = std::move(jobs.front());
        jobs.pop_front();
      }
      const auto unread = [this] { return job.unread && job.unread(); };
      if (packed != job.history && !unread()) {
        // History pages are available before the job's queries.
        packed = job.history;
        measure();
        run(true, static_cast<uint32_t>(packed->size()) * shape.kvHeads, scratch);
      }
      while (!job.ready()) doze();
      if (packed == job.history && !unread()) run(false, static_cast<uint32_t>(job.slots.size()), scratch);
      {
        // The layer's pages are writable after its last job finishes.
        std::lock_guard lock(mutex);
        if (jobs.empty()) packed.reset();
      }
      // Move the callback out so no job state outlives done().
      const std::function<void()> done = std::move(job.done);
      job = {};
      done();
    }
    ended.store(true, std::memory_order_relaxed);
    round.fetch_add(1, std::memory_order_release);
    round.notify_all();
  }

  void follow(Scratch &scratch) {
    for (uint64_t seen = 0;; ++seen) {
      round.wait(seen, std::memory_order_acquire);
      if (ended.load(std::memory_order_relaxed)) return;
      share(scratch);
      left.fetch_sub(1, std::memory_order_release);
    }
  }

  const Shape shape;
  const uint32_t threads;
  const uint64_t mostTokens;
  const bool wide;            // bf16 pages
  Aligned<int8_t> keys;       // [KV head][mostTokens][128], packed over the history's own tokens; of bf16 pages, bf16
  Aligned<_Float16> values;   // [KV head][mostTokens][128], likewise
  Aligned<int16_t> keyScales; // [KV head][mostTokens], over the head's largest in Q15
  Aligned<float> exactScales; // [KV head][mostTokens]
  std::vector<Head> heads;
  bool finite = true;

  std::mutex mutex;
  std::condition_variable wake;
  std::deque<Job> jobs;
  bool stopping = false;

  // The lead's job; other threads read it between `round` and `left`.
  Job job;
  std::shared_ptr<const History> packed;
  bool packs = false;
  uint32_t pieces = 0;
  std::atomic<uint32_t> next{0}, left{0};
  std::atomic<uint64_t> round{0};
  std::atomic<bool> ended{false};
  std::vector<Aligned<Scratch>> scratch;
  std::vector<std::thread> workers;
};

bool HistoryAttention::supported() noexcept { return MatrixFfn::supported(); }

uint64_t HistoryAttention::plannedBytes(Shape shape) noexcept {
  const uint64_t tokens = uint64_t{shape.kvHeads} * shape.mostPages * N;
  const bool wide = shape.elements == Elements::Bf16;
  return alignedBytes<int8_t>(tokens * D * (wide ? sizeof(uint16_t) : 1)) + alignedBytes<_Float16>(tokens * D) +
         (wide ? 0 : alignedBytes<int16_t>(tokens) + alignedBytes<float>(tokens)) +
         kThreads * alignedBytes<State::Scratch>(1);
}

HistoryAttention::HistoryAttention(Shape shape, uint32_t threads) {
  if (!shape.kvHeads || !shape.headsPerKvHead || !shape.mostPages || !threads)
    throw std::invalid_argument("history attention without heads, pages or threads");
  if (!supported()) throw std::runtime_error("this Mac has no matrix units of 64-byte vectors");
  state_ = std::make_unique<State>(shape, threads);
  State &state = *state_;
  for (uint32_t thread = 0; thread < threads; ++thread) state.scratch.push_back(aligned<State::Scratch>(1));
  for (uint32_t thread = 0; thread < threads; ++thread)
    state.workers.emplace_back([&state, thread] {
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
      pthread_setname_np("splash history attention");
      if (thread) state.follow(state.scratch[thread][0]);
      else state.lead(state.scratch[thread][0]);
    });
}

HistoryAttention::~HistoryAttention() {
  if (!state_) return;
  {
    std::lock_guard lock(state_->mutex);
    state_->stopping = true;
  }
  state_->wake.notify_all();
  for (std::thread &worker : state_->workers) worker.join();
}

void HistoryAttention::queue(Job job) {
  const Shape &shape = state_->shape;
  if (!job.ready || !job.done || !job.queries || !job.partials || !job.statistics)
    throw std::invalid_argument("history attention job without its rows or its ends");
  if (!job.history || job.history->empty() || job.history->size() > shape.mostPages)
    throw std::invalid_argument("history attention job over no pages or more than its share holds");
  if (!job.partRows || job.partRows % kRows || job.partRows % shape.headsPerKvHead || !job.rows)
    throw std::invalid_argument("history attention job whose parts are not whole rows");
  // Attend every part in full, including padding rows in the last part.
  const uint64_t parts = (uint64_t{job.rows} * shape.headsPerKvHead + job.partRows - 1) / job.partRows;
  if (job.slots.size() != shape.kvHeads * parts || uint64_t{job.stride} * shape.headsPerKvHead < parts * job.partRows)
    throw std::invalid_argument("history attention job whose parts are not its rows'");
  {
    std::lock_guard lock(state_->mutex);
    state_->jobs.push_back(std::move(job));
  }
  state_->wake.notify_one();
}

} // namespace splash::cpu
