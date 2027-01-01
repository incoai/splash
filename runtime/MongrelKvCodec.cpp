#define MONGRELKV_IMPLEMENTATION
#include "mongrelkv.h"

#include "MongrelKvCodec.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

namespace splash::mongrelkv {
namespace {

constexpr size_t kMaxManifestBytes = 4u * 1024u * 1024u;
constexpr uint32_t kBoltGlobalRopeDim = 128u;
constexpr double kBoltGlobalRopeBase = 1'000'000.0;
constexpr size_t kMaxParallelWorkers = 8u;

template <typename T>
void scrubVector(std::vector<T> &vec) noexcept {
  if (!vec.empty()) secureZeroBytes(vec.data(), vec.size() * sizeof(T));
  vec.clear();
  vec.shrink_to_fit();
}

// ----------------------------------------------------------------------------
// Table-driven slicing-by-8 IEEE 802.3 CRC32 (strictly aliasing & alignment safe)
// ----------------------------------------------------------------------------

constexpr std::array<std::array<uint32_t, 256>, 8> makeCrc32Tables() noexcept {
  std::array<std::array<uint32_t, 256>, 8> tables{};
  for (uint32_t i = 0u; i < 256u; ++i) {
    uint32_t c = i;
    for (unsigned int bit = 0u; bit < 8u; ++bit) {
      c = (c & 1u) != 0u ? ((c >> 1u) ^ 0xEDB88320u) : (c >> 1u);
    }
    tables[0][i] = c;
  }
  for (size_t t = 1u; t < 8u; ++t) {
    for (uint32_t i = 0u; i < 256u; ++i) {
      const uint32_t prev = tables[t - 1u][i];
      tables[t][i] = (prev >> 8u) ^ tables[0][prev & 0xFFu];
    }
  }
  return tables;
}

constexpr auto kCrc32Tables = makeCrc32Tables();

uint32_t readLeU32Safe(const uint8_t *p) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
  } else {
    return uint32_t{p[0]} | (uint32_t{p[1]} << 8u) |
           (uint32_t{p[2]} << 16u) | (uint32_t{p[3]} << 24u);
  }
}

uint16_t readLeU16Safe(const uint8_t *p) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    uint16_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
  } else {
    return static_cast<uint16_t>(uint16_t{p[0]} | (uint16_t{p[1]} << 8u));
  }
}

int32_t readLeI32Safe(const uint8_t *p) noexcept {
  const uint32_t u = readLeU32Safe(p);
  int32_t out = 0;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

float readLeF32Safe(const uint8_t *p) noexcept {
  const uint32_t u = readLeU32Safe(p);
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

// ----------------------------------------------------------------------------
// Runtime-dispatched hardware SHA-256 (Apple CommonCrypto / x86_64 SHA-NI /
// ARM64 SHA2 / portable scalar fallback)
// ----------------------------------------------------------------------------

alignas(16) constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

constexpr uint32_t kSha256InitState[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};

inline uint32_t rotr32(uint32_t x, unsigned int n) noexcept {
  return (x >> n) | (x << (32u - n));
}

void sha256TransformScalar(uint32_t state[8], const uint8_t *blocks, size_t nBlocks) noexcept {
  for (size_t blk = 0u; blk < nBlocks; ++blk) {
    const uint8_t *block = blocks + blk * 64u;
    uint32_t w[64];
    for (unsigned int i = 0u; i < 16u; ++i) {
      w[i] = (uint32_t{block[i * 4u]} << 24u) |
             (uint32_t{block[i * 4u + 1u]} << 16u) |
             (uint32_t{block[i * 4u + 2u]} << 8u) |
             uint32_t{block[i * 4u + 3u]};
    }
    for (unsigned int i = 16u; i < 64u; ++i) {
      const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
      const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
      w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (unsigned int i = 0u; i < 64u; ++i) {
      const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t temp1 = h + s1 + ch + kSha256K[i] + w[i];
      const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t temp2 = s0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
  }
}

#if !defined(__APPLE__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__))

bool detectX86ShaNi() noexcept {
  unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
  if (!__get_cpuid(1u, &eax, &ebx, &ecx, &edx)) return false;
  constexpr unsigned int kSsse3Bit = 1u << 9u;
  constexpr unsigned int kSse41Bit = 1u << 19u;
  if ((ecx & (kSsse3Bit | kSse41Bit)) != (kSsse3Bit | kSse41Bit)) return false;
  if (__get_cpuid_max(0u, nullptr) < 7u) return false;
  if (!__get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx)) return false;
  constexpr unsigned int kShaNiBit = 1u << 29u;
  return (ebx & kShaNiBit) != 0u;
}

bool hasX86ShaNi() noexcept {
  static const bool supported = detectX86ShaNi();
  return supported;
}

bool detectX86AvxF16c() noexcept {
  unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
  if (!__get_cpuid(1u, &eax, &ebx, &ecx, &edx)) return false;
  constexpr unsigned int kOsxsaveBit = 1u << 27u;
  constexpr unsigned int kAvxBit = 1u << 28u;
  constexpr unsigned int kF16cBit = 1u << 29u;
  if ((ecx & (kOsxsaveBit | kAvxBit | kF16cBit)) != (kOsxsaveBit | kAvxBit | kF16cBit)) {
    return false;
  }
  uint32_t xcr0Lo = 0u, xcr0Hi = 0u;
  __asm__ volatile("xgetbv" : "=a"(xcr0Lo), "=d"(xcr0Hi) : "c"(0u));
  (void)xcr0Hi;
  return (xcr0Lo & 0x6u) == 0x6u;
}

bool hasX86AvxF16c() noexcept {
  static const bool supported = detectX86AvxF16c();
  return supported;
}

__attribute__((target("sha,sse4.1")))
void sha256TransformShaNi(uint32_t state[8], const uint8_t *blocks, size_t nBlocks) noexcept {
  const __m128i shufMask = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
  __m128i tmp = _mm_shuffle_epi32(
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(state)), 0xB1);
  __m128i state1 = _mm_shuffle_epi32(
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(state + 4)), 0x1B);
  __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
  state1 = _mm_blend_epi16(state1, tmp, 0xF0);

  for (size_t blk = 0u; blk < nBlocks; ++blk) {
    const uint8_t *p = blocks + blk * 64u;
    const __m128i abefSave = state0;
    const __m128i cdghSave = state1;

    __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 0)), shufMask);
    __m128i msg = _mm_add_epi32(msg0, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + 0)));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

    __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 16)), shufMask);
    msg = _mm_add_epi32(msg1, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + 4)));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg0 = _mm_sha256msg1_epu32(msg0, msg1);

    __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 32)), shufMask);
    msg = _mm_add_epi32(msg2, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + 8)));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg1 = _mm_sha256msg1_epu32(msg1, msg2);

    __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 48)), shufMask);
    msg = _mm_add_epi32(msg3, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + 12)));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    tmp = _mm_alignr_epi8(msg3, msg2, 4);
    msg0 = _mm_add_epi32(msg0, tmp);
    msg0 = _mm_sha256msg2_epu32(msg0, msg3);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg2 = _mm_sha256msg1_epu32(msg2, msg3);

    for (size_t base : {size_t{16u}, size_t{32u}}) {
      msg = _mm_add_epi32(msg0, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + base)));
      state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
      tmp = _mm_alignr_epi8(msg0, msg3, 4);
      msg1 = _mm_add_epi32(msg1, tmp);
      msg1 = _mm_sha256msg2_epu32(msg1, msg0);
      msg = _mm_shuffle_epi32(msg, 0x0E);
      state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
      msg3 = _mm_sha256msg1_epu32(msg3, msg0);

      msg = _mm_add_epi32(msg1, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + base + 4u)));
      state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
      tmp = _mm_alignr_epi8(msg1, msg0, 4);
      msg2 = _mm_add_epi32(msg2, tmp);
      msg2 = _mm_sha256msg2_epu32(msg2, msg1);
      msg = _mm_shuffle_epi32(msg, 0x0E);
      state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
      msg0 = _mm_sha256msg1_epu32(msg0, msg1);

      msg = _mm_add_epi32(msg2, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + base + 8u)));
      state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
      tmp = _mm_alignr_epi8(msg2, msg1, 4);
      msg3 = _mm_add_epi32(msg3, tmp);
      msg3 = _mm_sha256msg2_epu32(msg3, msg2);
      msg = _mm_shuffle_epi32(msg, 0x0E);
      state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
      msg1 = _mm_sha256msg1_epu32(msg1, msg2);

      msg = _mm_add_epi32(msg3, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + base + 12u)));
      state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
      tmp = _mm_alignr_epi8(msg3, msg2, 4);
      msg0 = _mm_add_epi32(msg0, tmp);
      msg0 = _mm_sha256msg2_epu32(msg0, msg3);
      msg = _mm_shuffle_epi32(msg, 0x0E);
      state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
      msg2 = _mm_sha256msg1_epu32(msg2, msg3);
    }

    // Rounds 48-51
    msg = _mm_add_epi32(msg0, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + 48)));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    tmp = _mm_alignr_epi8(msg0, msg3, 4);
    msg1 = _mm_add_epi32(msg1, tmp);
    msg1 = _mm_sha256msg2_epu32(msg1, msg0);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg3 = _mm_sha256msg1_epu32(msg3, msg0);

    // Rounds 52-55
    msg = _mm_add_epi32(msg1, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + 52)));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    tmp = _mm_alignr_epi8(msg1, msg0, 4);
    msg2 = _mm_add_epi32(msg2, tmp);
    msg2 = _mm_sha256msg2_epu32(msg2, msg1);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

    // Rounds 56-59
    msg = _mm_add_epi32(msg2, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + 56)));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    tmp = _mm_alignr_epi8(msg2, msg1, 4);
    msg3 = _mm_add_epi32(msg3, tmp);
    msg3 = _mm_sha256msg2_epu32(msg3, msg2);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

    // Rounds 60-63
    msg = _mm_add_epi32(msg3, _mm_load_si128(reinterpret_cast<const __m128i *>(kSha256K + 60)));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

    state0 = _mm_add_epi32(state0, abefSave);
    state1 = _mm_add_epi32(state1, cdghSave);
  }

  tmp = _mm_shuffle_epi32(state0, 0x1B);
  state1 = _mm_shuffle_epi32(state1, 0xB1);
  state0 = _mm_blend_epi16(tmp, state1, 0xF0);
  state1 = _mm_alignr_epi8(state1, tmp, 8);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(state), state0);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(state + 4), state1);
}

#elif !defined(__APPLE__) && defined(__aarch64__) && \
    (defined(__GNUC__) || defined(__clang__))

bool detectArm64Sha2() noexcept {
#if defined(__ARM_FEATURE_SHA2)
  return true;
#elif defined(__linux__)
  constexpr unsigned long kHwcapSha2 = (1UL << 6);
  return (::getauxval(AT_HWCAP) & kHwcapSha2) != 0UL;
#else
  return false;
#endif
}

bool hasArm64Sha2() noexcept {
  static const bool supported = detectArm64Sha2();
  return supported;
}

__attribute__((target("+sha2")))
void sha256TransformArm64Sha2(uint32_t state[8], const uint8_t *blocks, size_t nBlocks) noexcept {
  uint32x4_t abcd = vld1q_u32(state);
  uint32x4_t efgh = vld1q_u32(state + 4);
  for (size_t blk = 0u; blk < nBlocks; ++blk) {
    const uint8_t *p = blocks + blk * 64u;
    const uint32x4_t abcdSave = abcd;
    const uint32x4_t efghSave = efgh;

    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 0)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 32)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 48)));

#define SPLASH_ARM64_SHA256_STEP4(m, kOff)                                                         \
  do {                                                                                             \
    const uint32x4_t _wk = vaddq_u32((m), vld1q_u32(kSha256K + (kOff)));                           \
    const uint32x4_t _tmp = abcd;                                                                  \
    abcd = vsha256hq_u32(abcd, efgh, _wk);                                                         \
    efgh = vsha256h2q_u32(efgh, _tmp, _wk);                                                        \
  } while (false)
#define SPLASH_ARM64_SHA256_NEXT(a, b, c, d) vsha256su1q_u32(vsha256su0q_u32((a), (b)), (c), (d))

    SPLASH_ARM64_SHA256_STEP4(m0, 0u);  m0 = SPLASH_ARM64_SHA256_NEXT(m0, m1, m2, m3);
    SPLASH_ARM64_SHA256_STEP4(m1, 4u);  m1 = SPLASH_ARM64_SHA256_NEXT(m1, m2, m3, m0);
    SPLASH_ARM64_SHA256_STEP4(m2, 8u);  m2 = SPLASH_ARM64_SHA256_NEXT(m2, m3, m0, m1);
    SPLASH_ARM64_SHA256_STEP4(m3, 12u); m3 = SPLASH_ARM64_SHA256_NEXT(m3, m0, m1, m2);

    SPLASH_ARM64_SHA256_STEP4(m0, 16u); m0 = SPLASH_ARM64_SHA256_NEXT(m0, m1, m2, m3);
    SPLASH_ARM64_SHA256_STEP4(m1, 20u); m1 = SPLASH_ARM64_SHA256_NEXT(m1, m2, m3, m0);
    SPLASH_ARM64_SHA256_STEP4(m2, 24u); m2 = SPLASH_ARM64_SHA256_NEXT(m2, m3, m0, m1);
    SPLASH_ARM64_SHA256_STEP4(m3, 28u); m3 = SPLASH_ARM64_SHA256_NEXT(m3, m0, m1, m2);

    SPLASH_ARM64_SHA256_STEP4(m0, 32u); m0 = SPLASH_ARM64_SHA256_NEXT(m0, m1, m2, m3);
    SPLASH_ARM64_SHA256_STEP4(m1, 36u); m1 = SPLASH_ARM64_SHA256_NEXT(m1, m2, m3, m0);
    SPLASH_ARM64_SHA256_STEP4(m2, 40u); m2 = SPLASH_ARM64_SHA256_NEXT(m2, m3, m0, m1);
    SPLASH_ARM64_SHA256_STEP4(m3, 44u); m3 = SPLASH_ARM64_SHA256_NEXT(m3, m0, m1, m2);

    SPLASH_ARM64_SHA256_STEP4(m0, 48u);
    SPLASH_ARM64_SHA256_STEP4(m1, 52u);
    SPLASH_ARM64_SHA256_STEP4(m2, 56u);
    SPLASH_ARM64_SHA256_STEP4(m3, 60u);

#undef SPLASH_ARM64_SHA256_NEXT
#undef SPLASH_ARM64_SHA256_STEP4

    abcd = vaddq_u32(abcd, abcdSave);
    efgh = vaddq_u32(efgh, efghSave);
  }
  vst1q_u32(state, abcd);
  vst1q_u32(state + 4, efgh);
}

#endif

#if !defined(__APPLE__)
void sha256TransformFast(uint32_t state[8], const uint8_t *blocks, size_t nBlocks) noexcept {
  if (nBlocks == 0u) return;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  if (hasX86ShaNi()) {
    sha256TransformShaNi(state, blocks, nBlocks);
    return;
  }
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
  if (hasArm64Sha2()) {
    sha256TransformArm64Sha2(state, blocks, nBlocks);
    return;
  }
#endif
  sha256TransformScalar(state, blocks, nBlocks);
}
#endif

class FastSha256Ctx final {
public:
  FastSha256Ctx() noexcept { init(); }

  void init() noexcept {
#if defined(__APPLE__)
    CC_SHA256_Init(&cc_);
#else
    std::memcpy(state_, kSha256InitState, sizeof(state_));
    totalBits_ = 0u;
    bufLen_ = 0u;
#endif
  }

  void update(const uint8_t *data, size_t len) noexcept {
    if (!data || len == 0u) return;
#if defined(__APPLE__)
    size_t offset = 0u;
    constexpr size_t kChunk = 0x40000000u;
    while (offset < len) {
      const size_t take = std::min(len - offset, kChunk);
      CC_SHA256_Update(&cc_, data + offset, static_cast<CC_LONG>(take));
      offset += take;
    }
#else
    totalBits_ += static_cast<uint64_t>(len) * 8u;
    size_t offset = 0u;
    if (bufLen_ > 0u) {
      const size_t need = 64u - bufLen_;
      const size_t take = std::min(len, need);
      std::memcpy(buf_ + bufLen_, data, take);
      bufLen_ += take;
      offset += take;
      if (bufLen_ == 64u) {
        sha256TransformFast(state_, buf_, 1u);
        bufLen_ = 0u;
      }
    }
    const size_t fullBlocks = (len - offset) / 64u;
    if (fullBlocks > 0u) {
      sha256TransformFast(state_, data + offset, fullBlocks);
      offset += fullBlocks * 64u;
    }
    if (offset < len) {
      bufLen_ = len - offset;
      std::memcpy(buf_, data + offset, bufLen_);
    }
#endif
  }

  void final(uint8_t out[MK_SHA256_BYTES]) noexcept {
#if defined(__APPLE__)
    CC_SHA256_Final(out, &cc_);
    secureZeroBytes(&cc_, sizeof(cc_));
#else
    buf_[bufLen_++] = 0x80u;
    if (bufLen_ > 56u) {
      std::memset(buf_ + bufLen_, 0, 64u - bufLen_);
      sha256TransformFast(state_, buf_, 1u);
      bufLen_ = 0u;
    }
    std::memset(buf_ + bufLen_, 0, 56u - bufLen_);
    for (unsigned int i = 0u; i < 8u; ++i) {
      buf_[56u + i] = static_cast<uint8_t>((totalBits_ >> ((7u - i) * 8u)) & 0xFFu);
    }
    sha256TransformFast(state_, buf_, 1u);
    for (unsigned int i = 0u; i < 8u; ++i) {
      out[i * 4u + 0u] = static_cast<uint8_t>((state_[i] >> 24u) & 0xFFu);
      out[i * 4u + 1u] = static_cast<uint8_t>((state_[i] >> 16u) & 0xFFu);
      out[i * 4u + 2u] = static_cast<uint8_t>((state_[i] >> 8u) & 0xFFu);
      out[i * 4u + 3u] = static_cast<uint8_t>(state_[i] & 0xFFu);
    }
    secureZeroBytes(this, sizeof(*this));
#endif
  }

private:
#if defined(__APPLE__)
  CC_SHA256_CTX cc_{};
#else
  uint32_t state_[8]{};
  uint64_t totalBits_ = 0u;
  uint8_t buf_[64]{};
  size_t bufLen_ = 0u;
#endif
};

void fastHmacSha256(std::span<const uint8_t> key,
                    std::span<const uint8_t> msg,
                    uint8_t outMac[MK_SHA256_BYTES]) noexcept {
  uint8_t kBlock[64]{};
  uint8_t ipad[64]{};
  uint8_t opad[64]{};
  uint8_t innerDigest[MK_SHA256_BYTES]{};

  if (key.size() > 64u) {
    sha256(key, kBlock);
  } else if (!key.empty()) {
    std::memcpy(kBlock, key.data(), key.size());
  }
  for (size_t i = 0u; i < 64u; ++i) {
    ipad[i] = static_cast<uint8_t>(kBlock[i] ^ 0x36u);
    opad[i] = static_cast<uint8_t>(kBlock[i] ^ 0x5Cu);
  }
  FastSha256Ctx ctx;
  ctx.update(ipad, sizeof(ipad));
  ctx.update(msg.data(), msg.size());
  ctx.final(innerDigest);

  ctx.init();
  ctx.update(opad, sizeof(opad));
  ctx.update(innerDigest, sizeof(innerDigest));
  ctx.final(outMac);

  secureZeroBytes(kBlock, sizeof(kBlock));
  secureZeroBytes(ipad, sizeof(ipad));
  secureZeroBytes(opad, sizeof(opad));
  secureZeroBytes(innerDigest, sizeof(innerDigest));
}

bool fastHmacSha256VerifyHex(std::span<const uint8_t> key,
                             std::span<const uint8_t> msg,
                             const char *expectedHex) noexcept {
  uint8_t expected[MK_SHA256_BYTES]{};
  uint8_t actual[MK_SHA256_BYTES]{};
  if (key.empty() || !expectedHex || mk_hex_decode_32(expectedHex, expected) != MK_OK) {
    return false;
  }
  fastHmacSha256(key, msg, actual);
  const bool ok = mk_ct_eq(actual, expected, MK_SHA256_BYTES) != 0;
  secureZeroBytes(actual, sizeof(actual));
  secureZeroBytes(expected, sizeof(expected));
  return ok;
}

void fastCombinedPageChecksum(std::span<const uint8_t> raw,
                              std::span<const uint8_t> page,
                              uint8_t outDigest[MK_SHA256_BYTES]) noexcept {
  const uint8_t sep = 0x01u;
  FastSha256Ctx ctx;
  ctx.update(raw.data(), raw.size());
  ctx.update(&sep, 1u);
  ctx.update(page.data(), page.size());
  ctx.final(outDigest);
}

// ----------------------------------------------------------------------------
// Exception-safe JoinAll parallel worker pool
// ----------------------------------------------------------------------------

struct JoinAll final {
  std::vector<std::thread> &threads;
  ~JoinAll() noexcept {
    for (std::thread &t : threads) {
      if (t.joinable()) t.join();
    }
  }
};

template <typename Fn>
void parallelFor(size_t itemCount, Fn &&fn) {
  if (itemCount == 0u) return;
  if (itemCount == 1u) {
    fn(size_t{0});
    return;
  }
  const unsigned int hw = std::thread::hardware_concurrency();
  const size_t maxWorkers = std::clamp<size_t>(hw == 0u ? 1u : hw, 1u, kMaxParallelWorkers);
  const size_t workerCount = std::min(itemCount, maxWorkers);
  if (workerCount <= 1u) {
    for (size_t i = 0u; i < itemCount; ++i) fn(i);
    return;
  }

  std::atomic<size_t> nextIdx{0u};
  std::atomic<bool> failed{false};
  std::mutex errMu;
  std::exception_ptr firstErr;

  auto workerLoop = [&]() noexcept {
    try {
      for (;;) {
        if (failed.load(std::memory_order_acquire)) break;
        const size_t idx = nextIdx.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= itemCount) break;
        fn(idx);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(errMu);
      if (!firstErr) firstErr = std::current_exception();
      failed.store(true, std::memory_order_release);
    }
  };

  {
    std::vector<std::thread> workers;
    workers.reserve(workerCount - 1u);
    JoinAll guard{workers};
    for (size_t w = 1u; w < workerCount; ++w) {
      try {
        workers.emplace_back(workerLoop);
      } catch (const std::system_error &) {
        break;
      }
    }
    workerLoop();
  }

  if (firstErr) std::rethrow_exception(firstErr);
}

// ----------------------------------------------------------------------------
// Fast inline IEEE-754 F32 <-> BF16 / FP16 finite conversion
// ----------------------------------------------------------------------------

inline float f16ToF32Inline(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h >> 15u) << 31u;
  const uint32_t exp = static_cast<uint32_t>((h >> 10u) & 0x1Fu);
  const uint32_t frac = static_cast<uint32_t>(h & 0x03FFu);
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (frac == 0u) {
      bits = sign;
    } else {
      uint32_t e = 0u;
      uint32_t fl = frac;
      while ((fl & 0x0400u) == 0u) {
        fl <<= 1u;
        ++e;
      }
      fl &= 0x03FFu;
      bits = sign | ((127u - 15u + 1u - e) << 23u) | (fl << 13u);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (frac << 13u);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint16_t f32ToBf16FiniteOrThrow(float val) {
  uint32_t u = 0u;
  std::memcpy(&u, &val, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    throw Error(ErrorKind::Validation, "non-finite activation during BF16 narrowing");
  }
  const uint32_t roundingBias = 0x7FFFu + ((u >> 16u) & 1u);
  const uint16_t bits = static_cast<uint16_t>((u + roundingBias) >> 16u);
  if ((bits & 0x7F80u) == 0x7F80u) {
    throw Error(ErrorKind::Validation, "BF16 overflow during activation narrowing");
  }
  return bits;
}

inline uint16_t f32ToF16FiniteOrThrow(float val) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &val, sizeof(bits));
  if ((bits & 0x7F800000u) == 0x7F800000u) {
    throw Error(ErrorKind::Validation, "non-finite activation during FP16 narrowing");
  }
  const uint16_t sign = static_cast<uint16_t>(((bits >> 31u) & 1u) << 15u);
  const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu);
  const uint32_t frac = bits & 0x007FFFFFu;
  const int32_t unb = exp - 127 + 15;
  if (unb >= 0x1F) {
    throw Error(ErrorKind::Validation, "out-of-range activation during FP16 narrowing");
  }
  if (unb <= 0) {
    if (unb < -10) return sign;
    const uint32_t mant = frac | 0x00800000u;
    const unsigned int shift = static_cast<unsigned int>(14 - unb);
    const uint32_t halfLsb = 1u << (shift - 1u);
    const uint32_t remMask = (1u << shift) - 1u;
    uint32_t outMant = mant >> shift;
    const uint32_t rem = mant & remMask;
    if (rem > halfLsb || (rem == halfLsb && (outMant & 1u) == 1u)) ++outMant;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(outMant));
  }
  uint16_t hExp = static_cast<uint16_t>(unb);
  uint16_t hFrac = static_cast<uint16_t>(frac >> 13u);
  const uint32_t rem = frac & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (hFrac & 1u) == 1u)) {
    ++hFrac;
    if (hFrac == 0x0400u) {
      hFrac = 0u;
      ++hExp;
      if (hExp >= 0x1Fu) {
        throw Error(ErrorKind::Validation, "out-of-range activation during FP16 narrowing");
      }
    }
  }
  return static_cast<uint16_t>(sign | static_cast<uint16_t>(hExp << 10u) | hFrac);
}

#if !defined(__APPLE__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx,f16c")))
bool narrowF32ToFp16AvxF16cChunk(const float *src, uint16_t *dst, size_t n) noexcept {
  const __m128i expMask = _mm_set1_epi16(0x7C00);
  size_t i = 0u;
  for (; i + 8u <= n; i += 8u) {
    const __m256 v = _mm256_loadu_ps(src + i);
    const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i nonFin = _mm_cmpeq_epi16(_mm_and_si128(h, expMask), expMask);
    if (_mm_movemask_epi8(nonFin) != 0) return false;
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), h);
  }
  for (; i < n; ++i) {
    const __m128 v = _mm_load_ss(src + i);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const uint16_t bits = static_cast<uint16_t>(_mm_extract_epi16(h, 0));
    if ((bits & 0x7C00u) == 0x7C00u) return false;
    dst[i] = bits;
  }
  return true;
}

#endif

ErrorKind mapMkStatus(mk_status_t st) noexcept {
  switch (st) {
  case MK_ERR_SECURITY:
  case MK_ERR_HMAC_MISMATCH:
  case MK_ERR_DIGEST_MISMATCH:
  case MK_ERR_CRC_MISMATCH:
    return ErrorKind::Security;
  case MK_ERR_IO:
    return ErrorKind::Io;
  case MK_ERR_UNSUPPORTED:
    return ErrorKind::UnsupportedArchitecture;
  default:
    return ErrorKind::Validation;
  }
}

[[noreturn]] void throwMkError(mk_status_t st, std::string_view context) {
  throw Error(mapMkStatus(st), std::string(context) + ": " + mk_status_str(st));
}

std::string sha256HexOf(std::span<const uint8_t> bytes) {
  uint8_t digest[MK_SHA256_BYTES];
  sha256(bytes, digest);
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_hex_encode(digest, MK_SHA256_BYTES, hex);
  return std::string(hex, MK_SHA256_HEX_LEN);
}

bool isValidHex64(std::string_view value) noexcept {
  if (value.size() != MK_SHA256_HEX_LEN) return false;
  uint8_t out[MK_SHA256_BYTES];
  return mk_hex_decode_32(std::string(value).c_str(), out) == MK_OK;
}

void requireValidHex64(std::string_view value, std::string_view label) {
  if (!isValidHex64(value)) {
    throw Error(ErrorKind::Security, std::string(label) + " must be 64 hexadecimal characters");
  }
}

void decodeHex64OrThrow(std::string_view value,
                        std::string_view label,
                        uint8_t out[MK_SHA256_BYTES]) {
  requireValidHex64(value, label);
  if (mk_hex_decode_32(std::string(value).c_str(), out) != MK_OK) {
    throw Error(ErrorKind::Security, std::string(label) + " must be 64 hexadecimal characters");
  }
}

std::string trimLowerAscii(std::string_view s) {
  size_t begin = 0u;
  size_t end = s.size();
  while (begin < end &&
         (s[begin] == ' ' || s[begin] == '\t' || s[begin] == '\r' || s[begin] == '\n')) {
    ++begin;
  }
  while (end > begin &&
         (s[end - 1u] == ' ' || s[end - 1u] == '\t' || s[end - 1u] == '\r' || s[end - 1u] == '\n')) {
    --end;
  }
  std::string out;
  out.reserve(end - begin);
  for (size_t i = begin; i < end; ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
  }
  return out;
}

std::string encodeJsonString(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2u);
  out.push_back('"');
  constexpr char kHex[] = "0123456789abcdef";
  for (unsigned char c : s) {
    switch (c) {
    case '"': out += "\\\""; break;
    case '\\': out += "\\\\"; break;
    case '\b': out += "\\b"; break;
    case '\f': out += "\\f"; break;
    case '\n': out += "\\n"; break;
    case '\r': out += "\\r"; break;
    case '\t': out += "\\t"; break;
    default:
      if (c < 0x20u) {
        out += "\\u00";
        out.push_back(kHex[(c >> 4u) & 0x0Fu]);
        out.push_back(kHex[c & 0x0Fu]);
      } else {
        out.push_back(static_cast<char>(c));
      }
      break;
    }
  }
  out.push_back('"');
  return out;
}

uint64_t readLeU64(const uint8_t *p) noexcept {
  uint64_t out = 0u;
  for (size_t i = 0; i < 8u; ++i) out |= uint64_t{p[i]} << (i * 8u);
  return out;
}

struct MkFreeDeleter final {
  void operator()(uint8_t *p) const noexcept { mk_free(p); }
};

struct OwnedBytes final {
  std::unique_ptr<uint8_t, MkFreeDeleter> ptr;
  size_t len = 0u;

  OwnedBytes() = default;
  OwnedBytes(uint8_t *raw, size_t n) noexcept : ptr(raw), len(n) {}

  [[nodiscard]] const uint8_t *data() const noexcept { return ptr.get(); }
  [[nodiscard]] size_t size() const noexcept { return len; }
  [[nodiscard]] std::span<const uint8_t> span() const noexcept {
    return std::span<const uint8_t>(ptr.get(), len);
  }
  operator std::span<const uint8_t>() const noexcept { return span(); }
};

struct ConfinedReadResult final {
  OwnedBytes bytes;
  std::filesystem::path matchedRoot;
  std::string matchedRelPath;
};

ConfinedReadResult readConfinedAcrossAllowedDirs(
    const std::vector<std::filesystem::path> &allowedDirs,
    const std::string &reqPath,
    size_t maxBytes,
    bool optionalNotFound,
    bool *foundOut = nullptr) {
  if (foundOut) *foundOut = false;
  if (reqPath.empty() || reqPath.find('\0') != std::string::npos) {
    throw Error(ErrorKind::Security,
                "MongrelKV path must be non-empty and contain no NUL bytes");
  }
  const bool isAbsolute = !reqPath.empty() && reqPath.front() == '/';
  mk_status_t lastStatus = MK_ERR_IO;
  bool anyRootMatchedPrefix = false;

  for (const std::filesystem::path &root : allowedDirs) {
    std::error_code ec;
    const std::filesystem::path canonRoot = std::filesystem::canonical(root, ec);
    if (ec || !std::filesystem::is_directory(canonRoot, ec)) {
      throw Error(ErrorKind::Security, "allowlisted MongrelKV directory is inaccessible");
    }
    const std::string rootStr = canonRoot.string();
    std::string relPath = reqPath;
    if (isAbsolute) {
      if (reqPath.size() <= rootStr.size() ||
          reqPath.compare(0, rootStr.size(), rootStr) != 0 ||
          reqPath[rootStr.size()] != '/') {
        continue;
      }
      anyRootMatchedPrefix = true;
      relPath = reqPath.substr(rootStr.size() + 1u);
    }
    uint8_t *raw = nullptr;
    size_t rawLen = 0u;
    const mk_status_t st =
        mk_read_file_confined(rootStr.c_str(), reqPath.c_str(), maxBytes, &raw, &rawLen);
    if (st == MK_OK) {
      ConfinedReadResult out;
      out.bytes = OwnedBytes(raw, rawLen);
      out.matchedRoot = canonRoot;
      out.matchedRelPath = std::move(relPath);
      if (foundOut) *foundOut = true;
      return out;
    }
    mk_free(raw);
    if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT) {
      throwMkError(st, "confined MongrelKV file read rejected");
    }
    lastStatus = st;
    if (isAbsolute) break;
  }

  if (isAbsolute && !anyRootMatchedPrefix) {
    throw Error(ErrorKind::Security,
                "MongrelKV path escapes configured --enable-mongrel-kv-dir allowlist");
  }
  if (optionalNotFound && lastStatus == MK_ERR_IO) return {};
  throwMkError(lastStatus, "failed to load confined MongrelKV file");
}

struct FieldDefault final {
  std::string_view name;
  std::string_view defaultJson;
};

constexpr std::array<FieldDefault, 25> kManifestRequiredFields{{
    {"memory_id", "0"},
    {"revision_id", "0"},
    {"parent_id", "null"},
    {"lineage_id", "0"},
    {"principal_scope", "[0,0]"},
    {"policy_generation", "0"},
    {"transaction_generation", "0"},
    {"valid_from_ts", "0"},
    {"valid_to_ts", "0"},
    {"content_hash", "\"\""},
    {"source_byte_ranges", "[]"},
    {"tokenizer_fingerprint", "\"\""},
    {"token_ids", "[]"},
    {"byte_token_map", "[]"},
    {"embedder_fingerprint", "\"\""},
    {"representation_kind", "\"\""},
    {"model_fingerprint", "\"\""},
    {"adapter_fingerprint", "null"},
    {"layer_set", "[]"},
    {"shape", "[]"},
    {"dtype", "\"\""},
    {"quantization", "\"\""},
    {"position_contract", "\"\""},
    {"payload_reference", "\"\""},
    {"checksum", "\"\""},
}};

enum class OptFieldMode : uint8_t {
  Opt,
  OrderedRevisions,
  ChunkSpans,
  BoolTrue,
  NonEmptyList,
  BaseFingerprint,
};

struct OptFieldSpec final {
  std::string_view name;
  OptFieldMode mode;
};

constexpr std::array<OptFieldSpec, 16> kManifestOptionalFields{{
    {"manifest_schema", OptFieldMode::Opt},
    {"ordered_revisions", OptFieldMode::OrderedRevisions},
    {"prefix_token_sha256", OptFieldMode::Opt},
    {"n_pos", OptFieldMode::Opt},
    {"tmax", OptFieldMode::Opt},
    {"enable_thinking", OptFieldMode::Opt},
    {"separator", OptFieldMode::Opt},
    {"family", OptFieldMode::Opt},
    {"question_sha256", OptFieldMode::Opt},
    {"system_prompt_sha256", OptFieldMode::Opt},
    {"chunk_spans", OptFieldMode::ChunkSpans},
    {"rank0_chunk_id", OptFieldMode::Opt},
    {"chunk_layout_unknown", OptFieldMode::BoolTrue},
    {"constituent_memory_ids", OptFieldMode::NonEmptyList},
    {"captured_token_origin", OptFieldMode::Opt},
    {"base_fingerprint", OptFieldMode::BaseFingerprint},
}};

constexpr std::array<std::string_view, 7> kBaseFingerprintKeys{{
    "schema",
    "base_model_name_or_path",
    "vo_basis_sha256",
    "is_oscar_rv_folded",
    "rotation_kind",
    "rotation_layers",
    "rotation_sha256",
}};

constexpr std::array<std::string_view, 7> kOrderedRevisionKeys{{
    "memory_id",
    "revision_id",
    "lineage_id",
    "content_hash",
    "valid_from_ts",
    "valid_to_ts",
    "repo_id",
}};

constexpr std::array<std::string_view, 3> kChunkSpanKeys{{
    "id",
    "start",
    "end",
}};

bool isAllowedTopLevelKey(std::string_view key) noexcept {
  if (key == "manifest_hmac_hex") return true;
  for (const auto &f : kManifestRequiredFields) {
    if (f.name == key) return true;
  }
  for (const auto &f : kManifestOptionalFields) {
    if (f.name == key) return true;
  }
  return false;
}

template <size_t N>
bool isAllowedNestedKey(std::string_view key, const std::array<std::string_view, N> &allowed) noexcept {
  for (std::string_view k : allowed) {
    if (k == key) return true;
  }
  return false;
}

struct ParsedManifestFields final {
  std::optional<std::string> checksum;
  std::optional<std::string> contentHash;
  std::optional<std::string> systemPromptSha256;
  std::optional<std::string> prefixTokenSha256;
  std::optional<std::string> manifestHmacHex;
  std::optional<uint32_t> capturedTokenOrigin;
  std::optional<std::string> baseFpSchema;
  std::optional<std::string> baseFpVoBasisSha256;
  std::optional<bool> baseFpIsOscarRvFolded;
  std::unordered_map<std::string, std::string> rawCanonicalFields;
};

void appendUtf8CodePoint(std::string &out, uint32_t cp) {
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp < 0x10000u) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

class StrictJsonReader final {
public:
  explicit StrictJsonReader(std::span<const uint8_t> bytes) : bytes_(bytes) {}

  void skipWs() noexcept {
    while (pos_ < bytes_.size() &&
           (bytes_[pos_] == ' ' || bytes_[pos_] == '\t' || bytes_[pos_] == '\r' || bytes_[pos_] == '\n')) {
      ++pos_;
    }
  }

  bool atEnd() noexcept {
    skipWs();
    return pos_ >= bytes_.size();
  }

  uint8_t peek() {
    skipWs();
    if (pos_ >= bytes_.size()) throw Error(ErrorKind::Validation, "unexpected end of manifest JSON");
    return bytes_[pos_];
  }

  void expect(uint8_t ch) {
    if (peek() != ch) throw Error(ErrorKind::Validation, "malformed manifest JSON syntax");
    ++pos_;
  }

  uint32_t parseHex4() {
    if (pos_ + 4u > bytes_.size()) throw Error(ErrorKind::Validation, "truncated unicode escape");
    uint32_t cp = 0u;
    for (size_t i = 0; i < 4u; ++i) {
      const uint8_t h = bytes_[pos_++];
      cp <<= 4u;
      if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
      else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10u);
      else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10u);
      else throw Error(ErrorKind::Validation, "invalid unicode escape in JSON");
    }
    return cp;
  }

  std::string parseString() {
    expect('"');
    std::string out;
    while (pos_ < bytes_.size()) {
      const uint8_t c = bytes_[pos_++];
      if (c == '"') return out;
      if (c < 0x20u) throw Error(ErrorKind::Validation, "control character in manifest JSON string");
      if (c == '\\') {
        if (pos_ >= bytes_.size()) throw Error(ErrorKind::Validation, "unterminated escape in JSON");
        const uint8_t esc = bytes_[pos_++];
        switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = parseHex4();
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 2u > bytes_.size() || bytes_[pos_] != '\\' || bytes_[pos_ + 1u] != 'u') {
              throw Error(ErrorKind::Validation, "unpaired high surrogate in manifest JSON");
            }
            pos_ += 2u;
            const uint32_t low = parseHex4();
            if (low < 0xDC00u || low > 0xDFFFu) {
              throw Error(ErrorKind::Validation, "invalid low surrogate in manifest JSON");
            }
            cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            throw Error(ErrorKind::Validation, "unpaired low surrogate in manifest JSON");
          }
          appendUtf8CodePoint(out, cp);
          break;
        }
        default:
          throw Error(ErrorKind::Validation, "invalid escape in manifest JSON");
        }
      } else {
        out.push_back(static_cast<char>(c));
      }
    }
    throw Error(ErrorKind::Validation, "unterminated manifest JSON string");
  }

  std::string parseNumberText() {
    skipWs();
    const size_t start = pos_;
    if (pos_ < bytes_.size() && bytes_[pos_] == '-') ++pos_;
    if (pos_ >= bytes_.size() || bytes_[pos_] < '0' || bytes_[pos_] > '9') {
      throw Error(ErrorKind::Validation, "invalid number in manifest JSON");
    }
    if (bytes_[pos_] == '0') {
      ++pos_;
      if (pos_ < bytes_.size() && bytes_[pos_] >= '0' && bytes_[pos_] <= '9') {
        throw Error(ErrorKind::Validation, "leading zero in manifest JSON number");
      }
    } else {
      while (pos_ < bytes_.size() && bytes_[pos_] >= '0' && bytes_[pos_] <= '9') ++pos_;
    }
    if (pos_ < bytes_.size() && bytes_[pos_] == '.') {
      ++pos_;
      if (pos_ >= bytes_.size() || bytes_[pos_] < '0' || bytes_[pos_] > '9') {
        throw Error(ErrorKind::Validation, "invalid fraction in manifest JSON");
      }
      while (pos_ < bytes_.size() && bytes_[pos_] >= '0' && bytes_[pos_] <= '9') ++pos_;
    }
    if (pos_ < bytes_.size() && (bytes_[pos_] == 'e' || bytes_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < bytes_.size() && (bytes_[pos_] == '+' || bytes_[pos_] == '-')) ++pos_;
      if (pos_ >= bytes_.size() || bytes_[pos_] < '0' || bytes_[pos_] > '9') {
        throw Error(ErrorKind::Validation, "invalid exponent in manifest JSON");
      }
      while (pos_ < bytes_.size() && bytes_[pos_] >= '0' && bytes_[pos_] <= '9') ++pos_;
    }
    return std::string(reinterpret_cast<const char *>(bytes_.data() + start), pos_ - start);
  }

  uint32_t parseU32FromText(std::string_view numText, std::string_view label) {
    if (numText.empty() || numText.front() == '-') {
      throw Error(ErrorKind::Validation, std::string(label) + " must be a valid u32");
    }
    uint64_t val = 0u;
    for (char ch : numText) {
      if (ch < '0' || ch > '9') {
        throw Error(ErrorKind::Validation, std::string(label) + " must be a valid u32");
      }
      const uint64_t d = static_cast<uint64_t>(ch - '0');
      if (val > (std::numeric_limits<uint64_t>::max() - d) / 10u) {
        throw Error(ErrorKind::Validation, std::string(label) + " overflows u32");
      }
      val = val * 10u + d;
    }
    if (val > std::numeric_limits<uint32_t>::max()) {
      throw Error(ErrorKind::Validation, std::string(label) + " exceeds u32 max");
    }
    return static_cast<uint32_t>(val);
  }

  void expectLiteral(std::string_view lit) {
    skipWs();
    if (pos_ + lit.size() > bytes_.size() ||
        std::memcmp(bytes_.data() + pos_, lit.data(), lit.size()) != 0) {
      throw Error(ErrorKind::Validation, "invalid literal in manifest JSON");
    }
    pos_ += lit.size();
  }

  std::string parseAnyCompact(size_t depth = 0u) {
    if (depth > 64u) throw Error(ErrorKind::Validation, "manifest JSON nesting too deep");
    const uint8_t ch = peek();
    if (ch == '"') return encodeJsonString(parseString());
    if (ch == '{') {
      ++pos_;
      std::string out = "{";
      std::unordered_set<std::string> seen;
      if (peek() == '}') {
        ++pos_;
        out.push_back('}');
        return out;
      }
      bool first = true;
      for (;;) {
        const std::string key = parseString();
        if (!seen.insert(key).second) {
          throw Error(ErrorKind::Security, "duplicate JSON key in manifest object: " + key);
        }
        expect(':');
        const std::string val = parseAnyCompact(depth + 1u);
        if (!first) out.push_back(',');
        first = false;
        out += encodeJsonString(key);
        out.push_back(':');
        out += val;
        if (peek() == ',') {
          ++pos_;
          continue;
        }
        expect('}');
        out.push_back('}');
        return out;
      }
    }
    if (ch == '[') {
      ++pos_;
      std::string out = "[";
      if (peek() == ']') {
        ++pos_;
        out.push_back(']');
        return out;
      }
      bool first = true;
      for (;;) {
        if (!first) out.push_back(',');
        first = false;
        out += parseAnyCompact(depth + 1u);
        if (peek() == ',') {
          ++pos_;
          continue;
        }
        expect(']');
        out.push_back(']');
        return out;
      }
    }
    if (ch == 't') { expectLiteral("true"); return "true"; }
    if (ch == 'f') { expectLiteral("false"); return "false"; }
    if (ch == 'n') { expectLiteral("null"); return "null"; }
    if (ch == '-' || (ch >= '0' && ch <= '9')) return parseNumberText();
    throw Error(ErrorKind::Validation, "unexpected token in manifest JSON");
  }

  template <size_t N>
  std::string parseClosedArrayOfObjects(const std::array<std::string_view, N> &allowedKeys,
                                        bool requireAllKeys,
                                        std::string_view fieldName) {
    expect('[');
    std::string out = "[";
    if (peek() == ']') {
      ++pos_;
      out.push_back(']');
      return out;
    }
    bool firstElem = true;
    for (;;) {
      if (peek() != '{') {
        throw Error(ErrorKind::Security, std::string(fieldName) + " entries must be JSON objects");
      }
      ++pos_;
      std::unordered_map<std::string, std::string> fields;
      if (peek() != '}') {
        for (;;) {
          const std::string key = parseString();
          if (!isAllowedNestedKey(key, allowedKeys)) {
            throw Error(ErrorKind::Security,
                        std::string(fieldName) + " entry contains unknown key: " + key);
          }
          if (fields.find(key) != fields.end()) {
            throw Error(ErrorKind::Security,
                        std::string(fieldName) + " entry contains duplicate key: " + key);
          }
          expect(':');
          fields.emplace(key, parseAnyCompact(2u));
          if (peek() == ',') { ++pos_; continue; }
          break;
        }
      }
      expect('}');
      if (!firstElem) out.push_back(',');
      firstElem = false;
      out.push_back('{');
      bool firstKey = true;
      for (std::string_view k : allowedKeys) {
        const auto it = fields.find(std::string(k));
        if (it == fields.end()) {
          if (requireAllKeys) {
            throw Error(ErrorKind::Security,
                        std::string(fieldName) + " entry missing required key: " + std::string(k));
          }
          continue;
        }
        if (!firstKey) out.push_back(',');
        firstKey = false;
        out += encodeJsonString(k);
        out.push_back(':');
        out += it->second;
      }
      out.push_back('}');
      if (peek() == ',') { ++pos_; continue; }
      expect(']');
      out.push_back(']');
      return out;
    }
  }

  std::string parseBaseFingerprintObject(ParsedManifestFields &out, bool requireSchema) {
    expect('{');
    std::unordered_map<std::string, std::string> fields;
    if (peek() != '}') {
      for (;;) {
        const std::string key = parseString();
        if (!isAllowedNestedKey(key, kBaseFingerprintKeys)) {
          throw Error(ErrorKind::Security,
                      "base_fingerprint contains unknown field: " + key);
        }
        if (fields.find(key) != fields.end()) {
          throw Error(ErrorKind::Security,
                      "duplicate key in base_fingerprint: " + key);
        }
        expect(':');
        if (peek() == 'n') {
          expectLiteral("null");
          fields.emplace(key, "null");
        } else if (key == "schema") {
          const std::string s = parseString();
          out.baseFpSchema = s;
          fields.emplace(key, encodeJsonString(s));
        } else if (key == "vo_basis_sha256") {
          const std::string s = parseString();
          requireValidHex64(s, "base_fingerprint.vo_basis_sha256");
          out.baseFpVoBasisSha256 = s;
          fields.emplace(key, encodeJsonString(s));
        } else if (key == "rotation_sha256") {
          const std::string s = parseString();
          requireValidHex64(s, "base_fingerprint.rotation_sha256");
          fields.emplace(key, encodeJsonString(s));
        } else if (key == "is_oscar_rv_folded") {
          if (peek() == 't') {
            expectLiteral("true");
            out.baseFpIsOscarRvFolded = true;
            fields.emplace(key, "true");
          } else if (peek() == 'f') {
            expectLiteral("false");
            out.baseFpIsOscarRvFolded = false;
            fields.emplace(key, "false");
          } else {
            throw Error(ErrorKind::Security, "is_oscar_rv_folded must be a JSON boolean");
          }
        } else if (key == "rotation_layers") {
          expect('[');
          std::string arr = "[";
          if (peek() != ']') {
            bool first = true;
            for (;;) {
              const std::string num = parseNumberText();
              if (num.find('.') != std::string::npos || num.find('e') != std::string::npos ||
                  num.find('E') != std::string::npos) {
                throw Error(ErrorKind::Security, "rotation_layers must contain integers");
              }
              if (!first) arr.push_back(',');
              first = false;
              arr += num;
              if (peek() == ',') { ++pos_; continue; }
              break;
            }
          }
          expect(']');
          arr.push_back(']');
          fields.emplace(key, std::move(arr));
        } else {
          const std::string s = parseString();
          fields.emplace(key, encodeJsonString(s));
        }
        if (peek() == ',') { ++pos_; continue; }
        break;
      }
    }
    expect('}');

    if (!out.baseFpSchema) {
      if (requireSchema) {
        throw Error(ErrorKind::Security, "base_fingerprint missing required schema field");
      }
    } else if (*out.baseFpSchema != "mindfall.base_vo_fingerprint.v1" &&
               *out.baseFpSchema != "mindfall.base_vo_fingerprint.v2") {
      throw Error(ErrorKind::Security, "unsupported base_fingerprint schema: " + *out.baseFpSchema);
    }

    std::string canon = "{";
    bool first = true;
    for (std::string_view k : kBaseFingerprintKeys) {
      const auto it = fields.find(std::string(k));
      if (it == fields.end() || it->second == "null") continue;
      if (!first) canon.push_back(',');
      first = false;
      canon += encodeJsonString(k);
      canon.push_back(':');
      canon += it->second;
    }
    canon.push_back('}');
    return canon;
  }

private:
  std::span<const uint8_t> bytes_;
  size_t pos_ = 0u;
};

ParsedManifestFields parseManifestJson(std::span<const uint8_t> bytes) {
  if (bytes.size() > kMaxManifestBytes) {
    throw Error(ErrorKind::Security, "manifest JSON exceeds 4 MiB ceiling");
  }
  StrictJsonReader r(bytes);
  ParsedManifestFields out;
  r.expect('{');
  if (r.peek() != '}') {
    for (;;) {
      const std::string key = r.parseString();
      if (!isAllowedTopLevelKey(key)) {
        throw Error(ErrorKind::Security,
                    "manifest contains unknown / unsigned top-level field: " + key);
      }
      if (out.rawCanonicalFields.find(key) != out.rawCanonicalFields.end()) {
        throw Error(ErrorKind::Security, "duplicate top-level JSON key in manifest: " + key);
      }
      r.expect(':');
      if (r.peek() == 'n') {
        r.expectLiteral("null");
        out.rawCanonicalFields.emplace(key, "null");
      } else if (key == "checksum") {
        const std::string s = r.parseString();
        out.checksum = s;
        out.rawCanonicalFields.emplace(key, encodeJsonString(s));
      } else if (key == "content_hash") {
        const std::string s = r.parseString();
        out.contentHash = s;
        out.rawCanonicalFields.emplace(key, encodeJsonString(s));
      } else if (key == "system_prompt_sha256") {
        const std::string s = r.parseString();
        out.systemPromptSha256 = s;
        out.rawCanonicalFields.emplace(key, encodeJsonString(s));
      } else if (key == "prefix_token_sha256") {
        const std::string s = r.parseString();
        out.prefixTokenSha256 = s;
        out.rawCanonicalFields.emplace(key, encodeJsonString(s));
      } else if (key == "manifest_hmac_hex") {
        const std::string s = r.parseString();
        out.manifestHmacHex = s;
        out.rawCanonicalFields.emplace(key, encodeJsonString(s));
      } else if (key == "captured_token_origin") {
        const std::string num = r.parseNumberText();
        out.capturedTokenOrigin = r.parseU32FromText(num, "captured_token_origin");
        out.rawCanonicalFields.emplace(key, num);
      } else if (key == "enable_thinking") {
        if (r.peek() == 't') {
          r.expectLiteral("true");
          throw Error(ErrorKind::Security, "manifest enable_thinking=true is forbidden");
        } else if (r.peek() == 'f') {
          r.expectLiteral("false");
          out.rawCanonicalFields.emplace(key, "false");
        } else {
          throw Error(ErrorKind::Security, "manifest enable_thinking must be boolean");
        }
      } else if (key == "chunk_layout_unknown") {
        if (r.peek() == 't') {
          r.expectLiteral("true");
          out.rawCanonicalFields.emplace(key, "true");
        } else if (r.peek() == 'f') {
          r.expectLiteral("false");
          out.rawCanonicalFields.emplace(key, "false");
        } else {
          throw Error(ErrorKind::Security, "manifest chunk_layout_unknown must be boolean");
        }
      } else if (key == "base_fingerprint") {
        const std::string canonBfp = r.parseBaseFingerprintObject(out, false);
        out.rawCanonicalFields.emplace(key, canonBfp);
      } else if (key == "ordered_revisions") {
        const std::string canonRevs =
            r.parseClosedArrayOfObjects(kOrderedRevisionKeys, true, "ordered_revisions");
        out.rawCanonicalFields.emplace(key, canonRevs);
      } else if (key == "chunk_spans") {
        const std::string canonSpans =
            r.parseClosedArrayOfObjects(kChunkSpanKeys, true, "chunk_spans");
        out.rawCanonicalFields.emplace(key, canonSpans);
      } else {
        out.rawCanonicalFields.emplace(key, r.parseAnyCompact(1u));
      }
      if (r.peek() == ',') { r.expect(','); continue; }
      break;
    }
  }
  r.expect('}');
  if (!r.atEnd()) throw Error(ErrorKind::Validation, "trailing bytes in manifest JSON");
  return out;
}

std::string buildCanonicalManifestSigningJson(const ParsedManifestFields &m) {
  std::string out = "{";
  bool first = true;
  const auto appendKv = [&](std::string_view k, std::string_view v) {
    if (!first) out.push_back(',');
    first = false;
    out += encodeJsonString(k);
    out.push_back(':');
    out += v;
  };

  for (const auto &req : kManifestRequiredFields) {
    const auto it = m.rawCanonicalFields.find(std::string(req.name));
    if (it != m.rawCanonicalFields.end()) {
      appendKv(req.name, it->second);
    } else {
      appendKv(req.name, req.defaultJson);
    }
  }

  for (const auto &opt : kManifestOptionalFields) {
    const auto it = m.rawCanonicalFields.find(std::string(opt.name));
    if (it == m.rawCanonicalFields.end() || it->second == "null") continue;
    switch (opt.mode) {
    case OptFieldMode::Opt:
    case OptFieldMode::BaseFingerprint:
      appendKv(opt.name, it->second);
      break;
    case OptFieldMode::BoolTrue:
      if (it->second == "true") appendKv(opt.name, "true");
      break;
    case OptFieldMode::NonEmptyList:
    case OptFieldMode::OrderedRevisions:
    case OptFieldMode::ChunkSpans:
      if (it->second != "[]") appendKv(opt.name, it->second);
      break;
    }
  }
  out.push_back('}');
  return out;
}

ParsedManifestFields parseBaseFingerprintJson(std::span<const uint8_t> bytes) {
  if (bytes.size() > kMaxManifestBytes) {
    throw Error(ErrorKind::Security, "base fingerprint JSON exceeds 4 MiB ceiling");
  }
  StrictJsonReader r(bytes);
  ParsedManifestFields out;
  static_cast<void>(r.parseBaseFingerprintObject(out, true));
  if (!r.atEnd()) throw Error(ErrorKind::Validation, "trailing bytes in base fingerprint JSON");
  return out;
}

struct LoadedPageBundle final {
  OwnedBytes blob;
  std::string blobSha256;
  std::optional<OwnedBytes> manifestBytes;
  std::optional<ParsedManifestFields> manifest;
  std::optional<OwnedBytes> rawSidecar;
};

LoadedPageBundle loadBundle(const Policy &policy, const PageSpec &spec) {
  if (!spec.manifestPath && !spec.rawPath) {
    if (spec.path.empty() || spec.path.find('\0') != std::string::npos) {
      throw Error(ErrorKind::Security,
                  "MongrelKV path must be non-empty and contain no NUL bytes");
    }
    const bool isAbsolute = !spec.path.empty() && spec.path.front() == '/';
    mk_status_t lastStatus = MK_ERR_IO;
    bool anyRootMatchedPrefix = false;
    for (const std::filesystem::path &root : policy.allowedDirs) {
      std::error_code ec;
      const std::filesystem::path canonRoot = std::filesystem::canonical(root, ec);
      if (ec || !std::filesystem::is_directory(canonRoot, ec)) {
        throw Error(ErrorKind::Security, "allowlisted MongrelKV directory is inaccessible");
      }
      const std::string rootStr = canonRoot.string();
      if (isAbsolute) {
        if (spec.path.size() <= rootStr.size() ||
            spec.path.compare(0, rootStr.size(), rootStr) != 0 ||
            spec.path[rootStr.size()] != '/') {
          continue;
        }
        anyRootMatchedPrefix = true;
      }
      size_t maxBlobBytes = MK_MAX_PAGE_BYTES;
#ifdef MK_MAX_DECODED_BYTES
      if (mk_resolve_max_page_bytes(&maxBlobBytes) != MK_OK) {
        throw Error(ErrorKind::Validation, "invalid MONGRELKV_MAX_BLOB_BYTES environment override");
      }
#endif
      mk_confined_bundle_t rawBundle{};
      const mk_status_t st = mk_read_confined_bundle(
          rootStr.c_str(), spec.path.c_str(), maxBlobBytes, &rawBundle);
      if (st == MK_OK) {
        LoadedPageBundle bundle;
        // Take zero-copy ownership of all malloc'd bundle buffers before any throwing work.
        bundle.blob = OwnedBytes(rawBundle.page_bytes, rawBundle.page_len);
        rawBundle.page_bytes = nullptr;
        rawBundle.page_len = 0u;
        if (rawBundle.has_manifest != 0) {
          bundle.manifestBytes = OwnedBytes(rawBundle.manifest_json, rawBundle.manifest_len);
          rawBundle.manifest_json = nullptr;
          rawBundle.manifest_len = 0u;
        }
        if (rawBundle.has_raw != 0) {
          bundle.rawSidecar = OwnedBytes(rawBundle.raw_bytes, rawBundle.raw_len);
          rawBundle.raw_bytes = nullptr;
          rawBundle.raw_len = 0u;
        }
        mk_confined_bundle_free(&rawBundle);
        bundle.blobSha256 = sha256HexOf(bundle.blob);
        if (bundle.manifestBytes) {
          bundle.manifest = parseManifestJson(*bundle.manifestBytes);
        }
        return bundle;
      }
      mk_confined_bundle_free(&rawBundle);
      if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT) {
        throwMkError(st, "confined MongrelKV bundle read rejected");
      }
      lastStatus = st;
      if (isAbsolute) break;
    }
    if (isAbsolute && !anyRootMatchedPrefix) {
      throw Error(ErrorKind::Security,
                  "MongrelKV path escapes configured --enable-mongrel-kv-dir allowlist");
    }
    throwMkError(lastStatus, "failed to load confined MongrelKV bundle");
  }

  size_t maxBlobBytes = MK_MAX_PAGE_BYTES;
#ifdef MK_MAX_DECODED_BYTES
  if (mk_resolve_max_page_bytes(&maxBlobBytes) != MK_OK) {
    throw Error(ErrorKind::Validation, "invalid MONGRELKV_MAX_BLOB_BYTES environment override");
  }
#endif
  ConfinedReadResult pageRes =
      readConfinedAcrossAllowedDirs(policy.allowedDirs, spec.path, maxBlobBytes, false);
  LoadedPageBundle bundle;
  bundle.blobSha256 = sha256HexOf(pageRes.bytes);
  bundle.blob = std::move(pageRes.bytes);

  const std::vector<std::filesystem::path> singleRoot{pageRes.matchedRoot};
  if (spec.manifestPath) {
    auto mRes = readConfinedAcrossAllowedDirs(
        policy.allowedDirs, *spec.manifestPath, kMaxManifestBytes, false);
    bundle.manifest = parseManifestJson(mRes.bytes);
    bundle.manifestBytes = std::move(mRes.bytes);
  } else {
    const std::string cand1 = pageRes.matchedRelPath + ".manifest.json";
    std::filesystem::path altPath(pageRes.matchedRelPath);
    altPath.replace_extension(".manifest.json");
    const std::string cand2 = altPath.string();
    for (const std::string &cand : {cand1, cand2}) {
      bool found = false;
      auto mRes = readConfinedAcrossAllowedDirs(singleRoot, cand, kMaxManifestBytes, true, &found);
      if (found) {
        bundle.manifest = parseManifestJson(mRes.bytes);
        bundle.manifestBytes = std::move(mRes.bytes);
        break;
      }
    }
  }

  if (spec.rawPath) {
    auto rRes = readConfinedAcrossAllowedDirs(
        policy.allowedDirs, *spec.rawPath, maxBlobBytes, false);
    bundle.rawSidecar = std::move(rRes.bytes);
  } else if (bundle.manifest &&
             ((bundle.manifest->contentHash && !bundle.manifest->contentHash->empty()) ||
              (bundle.manifest->checksum && !bundle.manifest->checksum->empty()))) {
    std::filesystem::path rawAlt(pageRes.matchedRelPath);
    rawAlt.replace_extension(".raw");
    bool found = false;
    auto rRes = readConfinedAcrossAllowedDirs(
        singleRoot, rawAlt.string(), maxBlobBytes, true, &found);
    if (found) bundle.rawSidecar = std::move(rRes.bytes);
  }
  return bundle;
}

void verifyBundleSecurity(const Policy &policy,
                          const PageSpec &spec,
                          const LoadedPageBundle &bundle,
                          std::optional<std::string_view> requestSysSha) {
  if (spec.expectedSystemPromptSha256) {
    requireValidHex64(*spec.expectedSystemPromptSha256, "request expected_system_prompt_sha256");
    if (requestSysSha &&
        !mk_ct_eq_hex32(spec.expectedSystemPromptSha256->c_str(),
                        std::string(*requestSysSha).c_str())) {
      throw Error(ErrorKind::Security,
                  "request expected_system_prompt_sha256 disagrees with request system prompt");
    }
  }

  // Single-pass integrity checks: compute CRC32 once (if requested) using slicing-by-8
  // and reuse bundle.blobSha256 (already computed during loadBundle) without re-hashing.
  if (spec.expectedCrc32) {
    const uint32_t actualCrc = crc32(bundle.blob);
    if (actualCrc != *spec.expectedCrc32) {
      throw Error(ErrorKind::Security, "page integrity verification failed: CRC32 mismatch");
    }
  }
  if (spec.expectedSha256) {
    requireValidHex64(*spec.expectedSha256, "expected_sha256");
    if (!mk_ct_eq_hex32(bundle.blobSha256.c_str(), spec.expectedSha256->c_str())) {
      throw Error(ErrorKind::Security, "page integrity verification failed: SHA-256 mismatch");
    }
  }

  const bool needManifest = policy.requireManifest || policy.requireChecksum ||
                            policy.requireSystemPromptSha256 || policy.requireBaseFingerprint ||
                            !policy.hmacKey.empty() || policy.expectedSystemPromptSha256.has_value() ||
                            policy.expectedBaseFingerprint.has_value() ||
                            policy.expectedIsOscarRvFolded.has_value() ||
                            spec.expectedBaseFingerprint.has_value() ||
                            spec.expectedSystemPromptSha256.has_value();
  if (needManifest && !bundle.manifest) {
    throw Error(ErrorKind::Security,
                "MongrelKV security policy requires a verified .manifest.json sidecar");
  }

  if (!policy.hmacKey.empty()) {
    if (!bundle.manifest || !bundle.manifest->manifestHmacHex ||
        bundle.manifest->manifestHmacHex->empty()) {
      throw Error(ErrorKind::Security, "manifest missing required manifest_hmac_hex");
    }
    requireValidHex64(*bundle.manifest->manifestHmacHex, "manifest_hmac_hex");
    const std::string canon = buildCanonicalManifestSigningJson(*bundle.manifest);
    if (!fastHmacSha256VerifyHex(
            policy.hmacKey,
            std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(canon.data()), canon.size()),
            bundle.manifest->manifestHmacHex->c_str())) {
      throw Error(ErrorKind::Security, "manifest HMAC-SHA256 verification failed");
    }
  }

  if (bundle.manifest) {
    const ParsedManifestFields &m = *bundle.manifest;
    const bool hasContentHash = m.contentHash && !m.contentHash->empty();
    const bool hasChecksum = m.checksum && !m.checksum->empty();
    // Mandatory page-digest binding whenever HMAC authentication or requireChecksum is enabled.
    if ((!policy.hmacKey.empty() || policy.requireChecksum) && (!hasContentHash || !hasChecksum)) {
      throw Error(ErrorKind::Security,
                  "authenticated or checksum-required manifest must bind non-empty content_hash and checksum");
    }
    if (hasContentHash) {
      requireValidHex64(*m.contentHash, "manifest content_hash");
      if (!bundle.rawSidecar) {
        throw Error(ErrorKind::Security, "manifest specifies content_hash but .raw sidecar is missing");
      }
      const std::string rawSha = sha256HexOf(*bundle.rawSidecar);
      if (!mk_ct_eq_hex32(m.contentHash->c_str(), rawSha.c_str())) {
        throw Error(ErrorKind::Security, "manifest content_hash mismatch against .raw sidecar");
      }
    }
    if (hasChecksum) {
      requireValidHex64(*m.checksum, "manifest checksum");
      if (!bundle.rawSidecar) {
        throw Error(ErrorKind::Security, "manifest specifies checksum but .raw sidecar is missing");
      }
      uint8_t combined[MK_SHA256_BYTES];
      fastCombinedPageChecksum(*bundle.rawSidecar, bundle.blob, combined);
      char hex[MK_SHA256_HEX_LEN + 1u];
      mk_hex_encode(combined, MK_SHA256_BYTES, hex);
      if (!mk_ct_eq_hex32(m.checksum->c_str(), hex)) {
        throw Error(ErrorKind::Security, "manifest combined checksum mismatch");
      }
    }

    const bool hasManifestSys = m.systemPromptSha256 && !m.systemPromptSha256->empty();
    if (hasManifestSys) requireValidHex64(*m.systemPromptSha256, "manifest system_prompt_sha256");
    const auto checkSys = [&](std::string_view expected, std::string_view label) {
      requireValidHex64(expected, label);
      if (!hasManifestSys) {
        throw Error(ErrorKind::Security, "manifest missing required system_prompt_sha256");
      }
      if (!mk_ct_eq_hex32(m.systemPromptSha256->c_str(), std::string(expected).c_str())) {
        throw Error(ErrorKind::Security,
                    std::string(label) + " does not match manifest system_prompt_sha256");
      }
    };
    if (policy.requireSystemPromptSha256 && !hasManifestSys) {
      throw Error(ErrorKind::Security, "manifest missing required system_prompt_sha256");
    }
    if (policy.expectedSystemPromptSha256) {
      checkSys(*policy.expectedSystemPromptSha256, "server expected_system_prompt_sha256");
    }
    if (spec.expectedSystemPromptSha256) {
      checkSys(*spec.expectedSystemPromptSha256, "request expected_system_prompt_sha256");
    }
    if (hasManifestSys && requestSysSha) {
      checkSys(*requestSysSha, "effective request system_prompt_sha256");
    }

    const bool hasManifestFp = m.baseFpVoBasisSha256 && !m.baseFpVoBasisSha256->empty();
    if (hasManifestFp) {
      requireValidHex64(*m.baseFpVoBasisSha256, "manifest base_fingerprint.vo_basis_sha256");
    }
    const auto checkFp = [&](std::string_view expected, std::string_view label) {
      requireValidHex64(expected, label);
      if (!hasManifestFp) {
        throw Error(ErrorKind::Security, "manifest missing required base_fingerprint.vo_basis_sha256");
      }
      if (!mk_ct_eq_hex32(m.baseFpVoBasisSha256->c_str(), std::string(expected).c_str())) {
        throw Error(ErrorKind::Security,
                    std::string(label) + " does not match manifest vo_basis_sha256");
      }
    };
    if (policy.requireBaseFingerprint && !hasManifestFp) {
      throw Error(ErrorKind::Security, "manifest missing required base_fingerprint.vo_basis_sha256");
    }
    if (policy.expectedBaseFingerprint) {
      checkFp(*policy.expectedBaseFingerprint, "server expected_base_fingerprint");
    }
    if (spec.expectedBaseFingerprint) {
      checkFp(*spec.expectedBaseFingerprint, "request expected_base_fingerprint");
    }
    if (policy.expectedIsOscarRvFolded) {
      if (!m.baseFpIsOscarRvFolded) {
        throw Error(ErrorKind::Security,
                    "manifest missing required base_fingerprint.is_oscar_rv_folded");
      }
      if (*policy.expectedIsOscarRvFolded != *m.baseFpIsOscarRvFolded) {
        throw Error(ErrorKind::Security,
                    "manifest base_fingerprint.is_oscar_rv_folded disagrees with loaded model");
      }
    }
  }
}

void verifyHybridManifestAndEnvelope(const Policy &policy,
                                     const PageSpec &spec,
                                     const LoadedPageBundle &bundle,
                                     const mk_hybrid_envelope_t &env) {
  if (bundle.manifest && bundle.manifest->capturedTokenOrigin &&
      *bundle.manifest->capturedTokenOrigin != 0u) {
    throw Error(ErrorKind::Security,
                "hybrid manifest captured_token_origin must be 0 or absent");
  }

  const auto checkDigest = [](const uint8_t actual[MK_FINGERPRINT_BYTES],
                              const std::optional<std::string> &expected,
                              std::string_view label) {
    if (!expected) return;
    uint8_t want[MK_SHA256_BYTES];
    decodeHex64OrThrow(*expected, label, want);
    if (!mk_ct_eq(actual, want, MK_SHA256_BYTES)) {
      throw Error(ErrorKind::Security,
                  "hybrid envelope " + std::string(label) + " mismatch");
    }
  };

  checkDigest(env.model_fingerprint, policy.expectedModelFingerprint, "model_fingerprint");
  checkDigest(env.model_fingerprint, spec.expectedModelFingerprint, "request model_fingerprint");
  checkDigest(env.tokenizer_fingerprint, policy.expectedTokenizerFingerprint, "tokenizer_fingerprint");
  checkDigest(env.tokenizer_fingerprint, spec.expectedTokenizerFingerprint, "request tokenizer_fingerprint");
  checkDigest(env.adapter_fingerprint, policy.expectedAdapterFingerprint, "adapter_fingerprint");
  checkDigest(env.adapter_fingerprint, spec.expectedAdapterFingerprint, "request adapter_fingerprint");
  checkDigest(env.prefix_token_sha256, policy.expectedPrefixTokenSha256, "prefix_token_sha256");
  checkDigest(env.prefix_token_sha256, spec.expectedPrefixTokenSha256, "request prefix_token_sha256");

  if (bundle.manifest && bundle.manifest->prefixTokenSha256 &&
      !bundle.manifest->prefixTokenSha256->empty()) {
    checkDigest(env.prefix_token_sha256, bundle.manifest->prefixTokenSha256,
                "manifest prefix_token_sha256");
  }
}

bool addSizeChecked(size_t a, size_t b, size_t &out) noexcept {
  if (a > std::numeric_limits<size_t>::max() - b) return false;
  out = a + b;
  return true;
}

bool mulU64Checked(uint64_t a, uint64_t b, uint64_t &out) noexcept {
  if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
  out = a * b;
  return true;
}

bool addU64Checked(uint64_t a, uint64_t b, uint64_t &out) noexcept {
  if (a > std::numeric_limits<uint64_t>::max() - b) return false;
  out = a + b;
  return true;
}

size_t checkedByteLen(std::initializer_list<uint64_t> factors, size_t limit, std::string_view label) {
  uint64_t acc = 1u;
  for (uint64_t f : factors) {
    if (!mulU64Checked(acc, f, acc)) {
      throw Error(ErrorKind::Validation, std::string(label) + " integer overflow");
    }
  }
  if (acc > static_cast<uint64_t>(limit)) {
    throw Error(ErrorKind::Validation,
                std::string(label) + " byte size " + std::to_string(acc) + " exceeds " +
                    std::to_string(limit) + " bytes");
  }
  return static_cast<size_t>(acc);
}

void decodeFiniteF32Slice(const uint8_t *src, size_t nElems, float *dst, std::string_view label) {
  for (size_t i = 0u; i < nElems; ++i) {
    const float v = readLeF32Safe(src + i * 4u);
    if (!std::isfinite(v)) {
      throw Error(ErrorKind::Validation, "non-finite FP32 value in " + std::string(label));
    }
    dst[i] = v;
  }
}

void validateFiniteF32Slice(const uint8_t *src, size_t nElems, std::string_view label) {
  for (size_t i = 0u; i < nElems; ++i) {
    const float v = readLeF32Safe(src + i * 4u);
    if (!std::isfinite(v)) {
      throw Error(ErrorKind::Validation, "non-finite FP32 value in " + std::string(label));
    }
  }
}

// ----------------------------------------------------------------------------
// Zero-copy MKKV descriptor parsing + single-pass validate/dequant/transpose
// ----------------------------------------------------------------------------

struct ParsedMkkvPage final {
  uint16_t version = 0u;
  mk_mkkv_scope_t scope = MK_SCOPE_FA_5_11_17_23;
  mk_mkkv_quant_t pageQuant = MK_MKKV_QUANT_BF16;
  uint16_t groupSize = 0u;
  uint16_t nKvHeads = 0u;
  uint32_t nTokens = 0u;
  uint16_t nLayers = 0u;
  bool isMixedV2 = false;
  std::vector<mk_mkkv_layer_view_t> layers;
};

ParsedMkkvPage parseMkkvDescriptors(std::span<const uint8_t> data, bool strictBoltGeometry) {
  size_t maxBlobBytes = static_cast<size_t>(1024ull * 1024ull * 1024ull);
  uint64_t maxDecodedBytes = 4ull * 1024ull * 1024ull * 1024ull;
  uint64_t hardMaxBlobBytes = 4ull * 1024ull * 1024ull * 1024ull;
  uint64_t hardMaxDecodedBytes = 16ull * 1024ull * 1024ull * 1024ull;
#ifdef MK_HARD_MAX_PAGE_BYTES
  hardMaxBlobBytes = static_cast<uint64_t>(MK_HARD_MAX_PAGE_BYTES);
#endif
#ifdef MK_HARD_MAX_DECODED_BYTES
  hardMaxDecodedBytes = static_cast<uint64_t>(MK_HARD_MAX_DECODED_BYTES);
#endif
#ifdef MK_MAX_DECODED_BYTES
  {
    size_t mb = 0u, md = 0u;
    if (mk_resolve_max_page_bytes(&mb) != MK_OK || mk_resolve_max_decoded_bytes(&md) != MK_OK) {
      throw Error(ErrorKind::Validation,
                  "invalid MONGRELKV_MAX_BLOB_BYTES or MONGRELKV_MAX_DECODED_BYTES environment override");
    }
    maxBlobBytes = mb;
    maxDecodedBytes = static_cast<uint64_t>(md);
  }
#endif
  auto formatCapHint = [](const char *varName, uint64_t requiredBytes, uint64_t hardMax) -> std::string {
    if (requiredBytes > hardMax) {
      return "exceeds hard maximum " + std::to_string(hardMax) + " bytes";
    }
    return std::string("set ") + varName + " to at least " + std::to_string(requiredBytes) +
           " to override";
  };
  if (data.size() > maxBlobBytes) {
    const uint64_t req = static_cast<uint64_t>(data.size());
    throw Error(ErrorKind::Validation,
                "MKKV page length " + std::to_string(req) + " exceeds " +
                    std::to_string(maxBlobBytes) + " bytes (" +
                    formatCapHint("MONGRELKV_MAX_BLOB_BYTES", req, hardMaxBlobBytes) + ")");
  }
  if (data.size() < MK_MKKV_HEADER_BYTES) {
    throw Error(ErrorKind::Validation, "MKKV header truncated");
  }
  if (std::memcmp(data.data(), "MKKV", 4u) != 0) {
    throw Error(ErrorKind::Validation, "MKKV bad magic");
  }

  const uint16_t version = readLeU16Safe(data.data() + 4u);
  const uint8_t scopeByte = data[6u];
  const uint8_t quantByte = data[7u];
  const uint16_t groupSize = readLeU16Safe(data.data() + 8u);
  const uint16_t nKvHeads = readLeU16Safe(data.data() + 10u);
  const uint32_t nTokens = readLeU32Safe(data.data() + 12u);
  const uint16_t nLayers = readLeU16Safe(data.data() + 16u);
  const uint16_t flags = readLeU16Safe(data.data() + 18u);

  if (flags != 0u) {
    throw Error(ErrorKind::Validation, "MKKV non-zero header flags");
  }
  if (scopeByte > static_cast<uint8_t>(MK_SCOPE_TOP_11_23)) {
    throw Error(ErrorKind::Validation, "MKKV unknown scope_id");
  }
  const auto scope = static_cast<mk_mkkv_scope_t>(scopeByte);
  const uint16_t *expLayers = nullptr;
  size_t expCount = 0u;
  const mk_status_t sst = mk_mkkv_scope_layers(scope, &expLayers, &expCount);
  if (sst != MK_OK) throwMkError(sst, "MKKV invalid scope");

  if (nTokens == 0u || nKvHeads == 0u || static_cast<size_t>(nLayers) != expCount) {
    throw Error(ErrorKind::Validation, "MKKV invalid header geometry");
  }
  if (strictBoltGeometry && nKvHeads != MK_BOLT_N_KV_HEADS) {
    throw Error(ErrorKind::Validation, "MKKV n_kv_heads violates strict Bolt geometry");
  }

  mk_mkkv_quant_t pageQuant = MK_MKKV_QUANT_BF16;
  if (version == MK_MKKV_VERSION_V1) {
    if (quantByte == 0u) pageQuant = MK_MKKV_QUANT_BF16;
    else if (quantByte == 1u) pageQuant = MK_MKKV_QUANT_INT8_G32;
    else if (quantByte == 2u) pageQuant = MK_MKKV_QUANT_INT4_G32;
    else throw Error(ErrorKind::Validation, "MKKV v1 unsupported quant_id");
    const uint16_t expGs = pageQuant == MK_MKKV_QUANT_BF16 ? 0u : MK_MKKV_GROUP_SIZE;
    if (groupSize != expGs) {
      throw Error(ErrorKind::Validation, "MKKV v1 group_size mismatch");
    }
  } else if (version == MK_MKKV_VERSION_V2) {
    if (quantByte != MK_MKKV_QUANT_MIXED_V2) {
      throw Error(ErrorKind::Validation, "MKKV v2 header quant_id must be 0xFF");
    }
    if (groupSize != 0u) {
      throw Error(ErrorKind::Validation, "MKKV v2 header group_size must be 0");
    }
  } else {
    throw Error(ErrorKind::Validation, "MKKV unsupported version");
  }

  ParsedMkkvPage out;
  out.version = version;
  out.scope = scope;
  out.pageQuant = pageQuant;
  out.groupSize = groupSize;
  out.nKvHeads = nKvHeads;
  out.nTokens = nTokens;
  out.nLayers = nLayers;
  out.isMixedV2 = (version == MK_MKKV_VERSION_V2);
  out.layers.resize(expCount);

  size_t pos = MK_MKKV_HEADER_BYTES;
  uint64_t expandedFp32Bytes = 0u;
  const size_t descBytes = out.isMixedV2 ? MK_MKKV_V2_LAYER_DESC_BYTES : MK_MKKV_V1_LAYER_DESC_BYTES;

  for (size_t i = 0u; i < expCount; ++i) {
    size_t descEnd = 0u;
    if (!addSizeChecked(pos, descBytes, descEnd) || descEnd > data.size()) {
      throw Error(ErrorKind::Validation, "MKKV truncated layer descriptor");
    }
    const uint8_t *d = data.data() + pos;
    pos = descEnd;

    const uint16_t lid = readLeU16Safe(d + 0u);
    const uint16_t headDim = readLeU16Safe(d + 2u);
    if (lid != expLayers[i] || headDim == 0u) {
      throw Error(ErrorKind::Validation, "MKKV layer descriptor id or head_dim invalid");
    }

    uint8_t isGlobal = 0u;
    mk_mkkv_quant_t lq = pageQuant;
    uint32_t kLen = 0u, vLen = 0u, ksLen = 0u, vsLen = 0u;

    if (!out.isMixedV2) {
      if (d[4u] > 1u) throw Error(ErrorKind::Validation, "MKKV v1 invalid is_global byte");
      if (d[5u] != 0u) throw Error(ErrorKind::Validation, "MKKV v1 non-zero reserved byte");
      isGlobal = d[4u];
      kLen = readLeU32Safe(d + 6u);
      vLen = readLeU32Safe(d + 10u);
      ksLen = readLeU32Safe(d + 14u);
      vsLen = readLeU32Safe(d + 18u);
    } else {
      if (d[4u] == 1u) lq = MK_MKKV_QUANT_BF16;
      else if (d[4u] == 2u) lq = MK_MKKV_QUANT_INT8_G32;
      else if (d[4u] == 3u) lq = MK_MKKV_QUANT_INT4_G32;
      else throw Error(ErrorKind::Validation, "MKKV v2 invalid layer_quant_id");
      const uint16_t expGs = lq == MK_MKKV_QUANT_BF16 ? 0u : MK_MKKV_GROUP_SIZE;
      if (uint16_t{d[5u]} != expGs) {
        throw Error(ErrorKind::Validation, "MKKV v2 layer_group_size mismatch");
      }
      if (d[6u] != 0u || d[7u] != 0u) {
        throw Error(ErrorKind::Validation, "MKKV v2 non-zero reserved descriptor bytes");
      }
      isGlobal = static_cast<uint8_t>(mk_mkkv_is_global_layer(lid));
      kLen = readLeU32Safe(d + 8u);
      vLen = readLeU32Safe(d + 12u);
      ksLen = readLeU32Safe(d + 16u);
      vsLen = readLeU32Safe(d + 20u);
    }

    if (static_cast<int>(isGlobal) != mk_mkkv_is_global_layer(lid)) {
      throw Error(ErrorKind::Validation, "MKKV layer is_global disagrees with layer_id");
    }
    if (strictBoltGeometry) {
      const uint16_t expHd = isGlobal ? MK_BOLT_GLOBAL_HEAD_DIM : MK_BOLT_LOCAL_HEAD_DIM;
      if (headDim != expHd) {
        throw Error(ErrorKind::Validation, "MKKV layer head_dim violates strict Bolt geometry");
      }
    }

    uint64_t nEl = 0u, tmp = 0u;
    if (!mulU64Checked(nTokens, nKvHeads, tmp) || !mulU64Checked(tmp, headDim, nEl) ||
        nEl > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      throw Error(ErrorKind::Validation, "MKKV element count overflow");
    }
    size_t expDLen = 0u, expSLen = 0u;
    if (lq == MK_MKKV_QUANT_BF16) {
      expDLen = checkedByteLen({nEl, 2u}, maxBlobBytes, "MKKV BF16 tensor");
      expSLen = 0u;
    } else {
      if ((headDim % MK_MKKV_GROUP_SIZE) != 0u) {
        throw Error(ErrorKind::Validation, "MKKV quantized head_dim must be a multiple of 32");
      }
      expSLen = checkedByteLen({nEl / MK_MKKV_GROUP_SIZE, 2u}, maxBlobBytes, "MKKV scales");
      if (lq == MK_MKKV_QUANT_INT8_G32) {
        expDLen = checkedByteLen({nEl}, maxBlobBytes, "MKKV int8_g32 tensor");
      } else {
        if ((nEl % 2u) != 0u) {
          throw Error(ErrorKind::Validation, "MKKV int4_g32 element count must be even");
        }
        expDLen = checkedByteLen({nEl / 2u}, maxBlobBytes, "MKKV int4_g32 tensor");
      }
    }
    if (kLen != expDLen || vLen != expDLen || ksLen != expSLen || vsLen != expSLen) {
      throw Error(ErrorKind::Validation, "MKKV descriptor byte lengths disagree with geometry");
    }

    uint64_t layerFp32 = 0u;
    if (!mulU64Checked(nEl, 8u, layerFp32) ||
        !addU64Checked(expandedFp32Bytes, layerFp32, expandedFp32Bytes)) {
      throw Error(ErrorKind::Validation, "MKKV expanded FP32 K+V byte size overflow");
    }

    mk_mkkv_layer_view_t &lv = out.layers[i];
    lv.layer_id = lid;
    lv.head_dim = headDim;
    lv.is_global = isGlobal;
    lv.quant = lq;

    size_t endOff = 0u;
    if (!addSizeChecked(pos, expDLen, endOff) || endOff > data.size()) {
      throw Error(ErrorKind::Validation, "MKKV truncated K payload");
    }
    lv.k_data = data.data() + pos;
    lv.k_data_len = expDLen;
    pos = endOff;

    if (!addSizeChecked(pos, expDLen, endOff) || endOff > data.size()) {
      throw Error(ErrorKind::Validation, "MKKV truncated V payload");
    }
    lv.v_data = data.data() + pos;
    lv.v_data_len = expDLen;
    pos = endOff;

    if (!addSizeChecked(pos, expSLen, endOff) || endOff > data.size()) {
      throw Error(ErrorKind::Validation, "MKKV truncated K scales");
    }
    lv.k_scales_f16 = expSLen > 0u ? (data.data() + pos) : nullptr;
    lv.k_scales_len = expSLen;
    pos = endOff;

    if (!addSizeChecked(pos, expSLen, endOff) || endOff > data.size()) {
      throw Error(ErrorKind::Validation, "MKKV truncated V scales");
    }
    lv.v_scales_f16 = expSLen > 0u ? (data.data() + pos) : nullptr;
    lv.v_scales_len = expSLen;
    pos = endOff;
  }

  if (pos != data.size()) {
    throw Error(ErrorKind::Validation, "MKKV trailing bytes after payload");
  }
  if (expandedFp32Bytes > maxDecodedBytes) {
    throw Error(ErrorKind::Validation,
                "MKKV expanded FP32 K+V size " + std::to_string(expandedFp32Bytes) + " exceeds " +
                    std::to_string(maxDecodedBytes) + " bytes (" +
                    formatCapHint("MONGRELKV_MAX_DECODED_BYTES", expandedFp32Bytes, hardMaxDecodedBytes) +
                    ")");
  }
  return out;
}

void validateMkkvTensorOnly(const uint8_t *qData,
                            size_t qLen,
                            const uint8_t *scales,
                            size_t scalesLen,
                            mk_mkkv_quant_t quant) {
  if (quant == MK_MKKV_QUANT_BF16) {
    for (size_t i = 0u; i < qLen; i += 2u) {
      if ((readLeU16Safe(qData + i) & 0x7F80u) == 0x7F80u) {
        throw Error(ErrorKind::Validation, "MKKV BF16 tensor contains non-finite value");
      }
    }
    return;
  }
  const size_t nGroups = scalesLen / 2u;
  if (quant == MK_MKKV_QUANT_INT8_G32) {
    if (scalesLen != nGroups * 2u || qLen != nGroups * MK_MKKV_GROUP_SIZE) {
      throw Error(ErrorKind::Validation, "MKKV int8_g32 length mismatch");
    }
    for (size_t g = 0u; g < nGroups; ++g) {
      const uint16_t sBits = readLeU16Safe(scales + g * 2u);
      if ((sBits & 0x7C00u) == 0x7C00u) {
        throw Error(ErrorKind::Validation, "MKKV int8_g32 contains non-finite FP16 scale");
      }
      if ((sBits & 0x8000u) != 0u) {
        throw Error(ErrorKind::Validation,
                    "MKKV int8_g32 contains negative or negative-zero FP16 scale");
      }
      const uint8_t *grp = qData + g * MK_MKKV_GROUP_SIZE;
      if (sBits == 0u) {
        for (size_t j = 0u; j < MK_MKKV_GROUP_SIZE; ++j) {
          if (grp[j] != 0u) {
            throw Error(ErrorKind::Validation,
                        "MKKV int8_g32 has zero scale with non-zero quantized element");
          }
        }
      } else {
        for (size_t j = 0u; j < MK_MKKV_GROUP_SIZE; ++j) {
          if (grp[j] == 0x80u) {
            throw Error(ErrorKind::Validation,
                        "MKKV int8_g32 contains non-canonical quantized value -128");
          }
        }
      }
    }
    return;
  }
  if (quant == MK_MKKV_QUANT_INT4_G32) {
    for (size_t g = 0u; g < nGroups; ++g) {
      if ((readLeU16Safe(scales + g * 2u) & 0x7C00u) == 0x7C00u) {
        throw Error(ErrorKind::Validation, "MKKV int4_g32 contains non-finite FP16 scale");
      }
    }
    return;
  }
  throw Error(ErrorKind::Validation, "MKKV unsupported quant kind");
}

// Single-pass validate + dequantize + THD->HTD transpose directly into [H, T, D] FP32.
void dequantizeMkkvTensorToF32Htd(const uint8_t *qData,
                                  size_t qLen,
                                  const uint8_t *scales,
                                  size_t scalesLen,
                                  mk_mkkv_quant_t quant,
                                  size_t srcTokens,
                                  size_t dstTotalTokens,
                                  size_t dstTokenOffset,
                                  size_t nKvHeads,
                                  size_t headDim,
                                  float *dstHtd) {
  const size_t nElems = srcTokens * nKvHeads * headDim;
  if (quant == MK_MKKV_QUANT_BF16) {
    if (qLen != nElems * 2u || scalesLen != 0u) {
      throw Error(ErrorKind::Validation, "MKKV BF16 length mismatch");
    }
    for (size_t t = 0u; t < srcTokens; ++t) {
      for (size_t h = 0u; h < nKvHeads; ++h) {
        const uint8_t *src = qData + (t * nKvHeads + h) * headDim * 2u;
        float *dst = dstHtd + (h * dstTotalTokens + (dstTokenOffset + t)) * headDim;
        for (size_t d = 0u; d < headDim; ++d) {
          const uint16_t bits = readLeU16Safe(src + d * 2u);
          if ((bits & 0x7F80u) == 0x7F80u) {
            throw Error(ErrorKind::Validation, "MKKV BF16 tensor contains non-finite value");
          }
          const uint32_t u = uint32_t{bits} << 16u;
          std::memcpy(dst + d, &u, sizeof(float));
        }
      }
    }
    return;
  }

  if ((headDim % MK_MKKV_GROUP_SIZE) != 0u) {
    throw Error(ErrorKind::Validation, "MKKV quantized head_dim must be a multiple of 32");
  }
  const size_t groupsPerHead = headDim / MK_MKKV_GROUP_SIZE;
  const size_t totalGroups = srcTokens * nKvHeads * groupsPerHead;
  if (scalesLen != totalGroups * 2u) {
    throw Error(ErrorKind::Validation, "MKKV scale length mismatch");
  }

  if (quant == MK_MKKV_QUANT_INT8_G32) {
    if (qLen != nElems) {
      throw Error(ErrorKind::Validation, "MKKV int8_g32 data length mismatch");
    }
    for (size_t t = 0u; t < srcTokens; ++t) {
      for (size_t h = 0u; h < nKvHeads; ++h) {
        const size_t baseGroup = (t * nKvHeads + h) * groupsPerHead;
        float *dstVec = dstHtd + (h * dstTotalTokens + (dstTokenOffset + t)) * headDim;
        for (size_t gb = 0u; gb < groupsPerHead; ++gb) {
          const size_t g = baseGroup + gb;
          const uint16_t sBits = readLeU16Safe(scales + g * 2u);
          if ((sBits & 0x7C00u) == 0x7C00u) {
            throw Error(ErrorKind::Validation, "MKKV int8_g32 contains non-finite FP16 scale");
          }
          if ((sBits & 0x8000u) != 0u) {
            throw Error(ErrorKind::Validation,
                        "MKKV int8_g32 contains negative or negative-zero FP16 scale");
          }
          const uint8_t *srcGrp = qData + g * MK_MKKV_GROUP_SIZE;
          float *dstGrp = dstVec + gb * MK_MKKV_GROUP_SIZE;
          if (sBits == 0u) {
            for (size_t j = 0u; j < MK_MKKV_GROUP_SIZE; ++j) {
              if (srcGrp[j] != 0u) {
                throw Error(ErrorKind::Validation,
                            "MKKV int8_g32 has zero scale with non-zero quantized element");
              }
              dstGrp[j] = 0.0f;
            }
          } else {
            const float scale = f16ToF32Inline(sBits);
            for (size_t j = 0u; j < MK_MKKV_GROUP_SIZE; ++j) {
              const int8_t q = static_cast<int8_t>(srcGrp[j]);
              if (q == -128) {
                throw Error(ErrorKind::Validation,
                            "MKKV int8_g32 contains non-canonical quantized value -128");
              }
              dstGrp[j] = static_cast<float>(q) * scale;
            }
          }
        }
      }
    }
    return;
  }

  if (quant == MK_MKKV_QUANT_INT4_G32) {
    if (qLen != nElems / 2u) {
      throw Error(ErrorKind::Validation, "MKKV int4_g32 data length mismatch");
    }
    for (size_t t = 0u; t < srcTokens; ++t) {
      for (size_t h = 0u; h < nKvHeads; ++h) {
        const size_t baseGroup = (t * nKvHeads + h) * groupsPerHead;
        float *dstVec = dstHtd + (h * dstTotalTokens + (dstTokenOffset + t)) * headDim;
        for (size_t gb = 0u; gb < groupsPerHead; ++gb) {
          const size_t g = baseGroup + gb;
          const uint16_t sBits = readLeU16Safe(scales + g * 2u);
          if ((sBits & 0x7C00u) == 0x7C00u) {
            throw Error(ErrorKind::Validation, "MKKV int4_g32 contains non-finite FP16 scale");
          }
          const float scale = f16ToF32Inline(sBits);
          const uint8_t *srcGrp = qData + g * 16u;
          float *dstGrp = dstVec + gb * MK_MKKV_GROUP_SIZE;
          for (size_t b = 0u; b < 16u; ++b) {
            const uint8_t packed = srcGrp[b];
            const int lo = static_cast<int>(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
            const int hi = static_cast<int>(packed >> 4u) - (((packed & 0x80u) != 0u) ? 16 : 0);
            dstGrp[b * 2u] = static_cast<float>(lo) * scale;
            dstGrp[b * 2u + 1u] = static_cast<float>(hi) * scale;
          }
        }
      }
    }
    return;
  }
  throw Error(ErrorKind::Validation, "MKKV unsupported quant kind");
}

// Single-pass validate + dequantize + THD->HTD transpose directly into [H, T, D] uint16 (BF16/FP16),
// eliminating intermediate FP32 buffers completely.
void dequantizeMkkvTensorToU16Htd(const uint8_t *qData,
                                  size_t qLen,
                                  const uint8_t *scales,
                                  size_t scalesLen,
                                  mk_mkkv_quant_t quant,
                                  size_t srcTokens,
                                  size_t dstTotalTokens,
                                  size_t dstTokenOffset,
                                  size_t nKvHeads,
                                  size_t headDim,
                                  bool toFp16,
                                  uint16_t *dstHtd) {
  const size_t nElems = srcTokens * nKvHeads * headDim;
  if (quant == MK_MKKV_QUANT_BF16) {
    if (qLen != nElems * 2u || scalesLen != 0u) {
      throw Error(ErrorKind::Validation, "MKKV BF16 length mismatch");
    }
    for (size_t t = 0u; t < srcTokens; ++t) {
      for (size_t h = 0u; h < nKvHeads; ++h) {
        const uint8_t *src = qData + (t * nKvHeads + h) * headDim * 2u;
        uint16_t *dst = dstHtd + (h * dstTotalTokens + (dstTokenOffset + t)) * headDim;
        if (!toFp16) {
          // Direct BF16 -> BF16: validate finite exponent & transpose without FP32 expansion.
          for (size_t d = 0u; d < headDim; ++d) {
            const uint16_t bits = readLeU16Safe(src + d * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) {
              throw Error(ErrorKind::Validation, "MKKV BF16 tensor contains non-finite value");
            }
            dst[d] = bits;
          }
        } else {
          for (size_t d = 0u; d < headDim; ++d) {
            const uint16_t bits = readLeU16Safe(src + d * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) {
              throw Error(ErrorKind::Validation, "MKKV BF16 tensor contains non-finite value");
            }
            dst[d] = f32ToF16FiniteOrThrow(mk_bf16_to_f32(bits));
          }
        }
      }
    }
    return;
  }

  if ((headDim % MK_MKKV_GROUP_SIZE) != 0u) {
    throw Error(ErrorKind::Validation, "MKKV quantized head_dim must be a multiple of 32");
  }
  const size_t groupsPerHead = headDim / MK_MKKV_GROUP_SIZE;
  const size_t totalGroups = srcTokens * nKvHeads * groupsPerHead;
  if (scalesLen != totalGroups * 2u) {
    throw Error(ErrorKind::Validation, "MKKV scale length mismatch");
  }

  const auto narrowOne = [toFp16](float v) -> uint16_t {
    return toFp16 ? f32ToF16FiniteOrThrow(v) : f32ToBf16FiniteOrThrow(v);
  };

  if (quant == MK_MKKV_QUANT_INT8_G32) {
    if (qLen != nElems) {
      throw Error(ErrorKind::Validation, "MKKV int8_g32 data length mismatch");
    }
    for (size_t t = 0u; t < srcTokens; ++t) {
      for (size_t h = 0u; h < nKvHeads; ++h) {
        const size_t baseGroup = (t * nKvHeads + h) * groupsPerHead;
        uint16_t *dstVec = dstHtd + (h * dstTotalTokens + (dstTokenOffset + t)) * headDim;
        for (size_t gb = 0u; gb < groupsPerHead; ++gb) {
          const size_t g = baseGroup + gb;
          const uint16_t sBits = readLeU16Safe(scales + g * 2u);
          if ((sBits & 0x7C00u) == 0x7C00u) {
            throw Error(ErrorKind::Validation, "MKKV int8_g32 contains non-finite FP16 scale");
          }
          if ((sBits & 0x8000u) != 0u) {
            throw Error(ErrorKind::Validation,
                        "MKKV int8_g32 contains negative or negative-zero FP16 scale");
          }
          const uint8_t *srcGrp = qData + g * MK_MKKV_GROUP_SIZE;
          uint16_t *dstGrp = dstVec + gb * MK_MKKV_GROUP_SIZE;
          if (sBits == 0u) {
            for (size_t j = 0u; j < MK_MKKV_GROUP_SIZE; ++j) {
              if (srcGrp[j] != 0u) {
                throw Error(ErrorKind::Validation,
                            "MKKV int8_g32 has zero scale with non-zero quantized element");
              }
              dstGrp[j] = 0u;
            }
          } else {
            const float scale = f16ToF32Inline(sBits);
            for (size_t j = 0u; j < MK_MKKV_GROUP_SIZE; ++j) {
              const int8_t q = static_cast<int8_t>(srcGrp[j]);
              if (q == -128) {
                throw Error(ErrorKind::Validation,
                            "MKKV int8_g32 contains non-canonical quantized value -128");
              }
              dstGrp[j] = narrowOne(static_cast<float>(q) * scale);
            }
          }
        }
      }
    }
    return;
  }

  if (quant == MK_MKKV_QUANT_INT4_G32) {
    if (qLen != nElems / 2u) {
      throw Error(ErrorKind::Validation, "MKKV int4_g32 data length mismatch");
    }
    for (size_t t = 0u; t < srcTokens; ++t) {
      for (size_t h = 0u; h < nKvHeads; ++h) {
        const size_t baseGroup = (t * nKvHeads + h) * groupsPerHead;
        uint16_t *dstVec = dstHtd + (h * dstTotalTokens + (dstTokenOffset + t)) * headDim;
        for (size_t gb = 0u; gb < groupsPerHead; ++gb) {
          const size_t g = baseGroup + gb;
          const uint16_t sBits = readLeU16Safe(scales + g * 2u);
          if ((sBits & 0x7C00u) == 0x7C00u) {
            throw Error(ErrorKind::Validation, "MKKV int4_g32 contains non-finite FP16 scale");
          }
          const float scale = f16ToF32Inline(sBits);
          const uint8_t *srcGrp = qData + g * 16u;
          uint16_t *dstGrp = dstVec + gb * MK_MKKV_GROUP_SIZE;
          for (size_t b = 0u; b < 16u; ++b) {
            const uint8_t packed = srcGrp[b];
            const int lo = static_cast<int>(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
            const int hi = static_cast<int>(packed >> 4u) - (((packed & 0x80u) != 0u) ? 16 : 0);
            dstGrp[b * 2u] = narrowOne(static_cast<float>(lo) * scale);
            dstGrp[b * 2u + 1u] = narrowOne(static_cast<float>(hi) * scale);
          }
        }
      }
    }
    return;
  }
  throw Error(ErrorKind::Validation, "MKKV unsupported quant kind");
}

// Single-pass validate + dequantize + THD->HTD transpose for MHSP/CHSP F16 / Q8_0 KV.
size_t hybridKvExpectedBytes(uint8_t kvType, uint32_t nPos, uint32_t nKvHeads, uint32_t headDim) {
  if (headDim == 0u) throw Error(ErrorKind::Validation, "hybrid KV head_dim must be > 0");
  size_t headBytes = 0u;
  if (kvType == MK_HYBRID_KV_F16) {
    headBytes = checkedByteLen({headDim, 2u}, MK_MAX_PAGE_BYTES, "hybrid F16 head bytes");
  } else if (kvType == MK_HYBRID_KV_Q8_0) {
    if ((headDim % 32u) != 0u) {
      throw Error(ErrorKind::Validation, "hybrid Q8_0 head_dim must be a multiple of 32");
    }
    headBytes = checkedByteLen({headDim / 32u, 34u}, MK_MAX_PAGE_BYTES, "hybrid Q8_0 head bytes");
  } else {
    throw Error(ErrorKind::Validation, "unsupported hybrid kv_type");
  }
  return checkedByteLen({nPos, nKvHeads, headBytes}, MK_MAX_PAGE_BYTES, "hybrid KV tensor");
}

void dequantizeHybridKvToF32Htd(const uint8_t *src,
                                 size_t srcLen,
                                 uint8_t kvType,
                                 size_t nPos,
                                 size_t nKvHeads,
                                 size_t headDim,
                                 float *dstHtd) {
  const size_t expLen = hybridKvExpectedBytes(
      kvType, static_cast<uint32_t>(nPos), static_cast<uint32_t>(nKvHeads),
      static_cast<uint32_t>(headDim));
  if (srcLen != expLen) {
    throw Error(ErrorKind::Validation, "hybrid KV tensor byte length mismatch");
  }
  if (kvType == MK_HYBRID_KV_F16) {
    for (size_t t = 0u; t < nPos; ++t) {
      for (size_t h = 0u; h < nKvHeads; ++h) {
        const uint8_t *s = src + (t * nKvHeads + h) * headDim * 2u;
        float *dst = dstHtd + (h * nPos + t) * headDim;
        for (size_t d = 0u; d < headDim; ++d) {
          const uint16_t bits = readLeU16Safe(s + d * 2u);
          if ((bits & 0x7C00u) == 0x7C00u) {
            throw Error(ErrorKind::Validation, "hybrid F16 KV tensor contains non-finite value");
          }
          dst[d] = f16ToF32Inline(bits);
        }
      }
    }
    return;
  }
  const size_t blocksPerHead = headDim / 32u;
  for (size_t t = 0u; t < nPos; ++t) {
    for (size_t h = 0u; h < nKvHeads; ++h) {
      const size_t baseBlk = (t * nKvHeads + h) * blocksPerHead;
      float *dstVec = dstHtd + (h * nPos + t) * headDim;
      for (size_t b = 0u; b < blocksPerHead; ++b) {
        const uint8_t *blk = src + (baseBlk + b) * 34u;
        const uint16_t sBits = readLeU16Safe(blk);
        if ((sBits & 0x7C00u) == 0x7C00u) {
          throw Error(ErrorKind::Validation, "hybrid Q8_0 KV tensor contains non-finite scale");
        }
        const float scale = f16ToF32Inline(sBits);
        float *dstGrp = dstVec + b * 32u;
        for (size_t j = 0u; j < 32u; ++j) {
          dstGrp[j] = static_cast<float>(static_cast<int8_t>(blk[2u + j])) * scale;
        }
      }
    }
  }
}

void dequantizeHybridKvToU16Htd(const uint8_t *src,
                                 size_t srcLen,
                                 uint8_t kvType,
                                 size_t nPos,
                                 size_t nKvHeads,
                                 size_t headDim,
                                 bool toFp16,
                                 uint16_t *dstHtd) {
  const size_t expLen = hybridKvExpectedBytes(
      kvType, static_cast<uint32_t>(nPos), static_cast<uint32_t>(nKvHeads),
      static_cast<uint32_t>(headDim));
  if (srcLen != expLen) {
    throw Error(ErrorKind::Validation, "hybrid KV tensor byte length mismatch");
  }
  if (kvType == MK_HYBRID_KV_F16) {
    for (size_t t = 0u; t < nPos; ++t) {
      for (size_t h = 0u; h < nKvHeads; ++h) {
        const uint8_t *s = src + (t * nKvHeads + h) * headDim * 2u;
        uint16_t *dst = dstHtd + (h * nPos + t) * headDim;
        if (toFp16) {
          // Direct FP16 -> FP16: validate finite exponent & transpose without FP32 expansion.
          for (size_t d = 0u; d < headDim; ++d) {
            const uint16_t bits = readLeU16Safe(s + d * 2u);
            if ((bits & 0x7C00u) == 0x7C00u) {
              throw Error(ErrorKind::Validation, "hybrid F16 KV tensor contains non-finite value");
            }
            dst[d] = bits;
          }
        } else {
          for (size_t d = 0u; d < headDim; ++d) {
            const uint16_t bits = readLeU16Safe(s + d * 2u);
            if ((bits & 0x7C00u) == 0x7C00u) {
              throw Error(ErrorKind::Validation, "hybrid F16 KV tensor contains non-finite value");
            }
            dst[d] = f32ToBf16FiniteOrThrow(f16ToF32Inline(bits));
          }
        }
      }
    }
    return;
  }
  const size_t blocksPerHead = headDim / 32u;
  for (size_t t = 0u; t < nPos; ++t) {
    for (size_t h = 0u; h < nKvHeads; ++h) {
      const size_t baseBlk = (t * nKvHeads + h) * blocksPerHead;
      uint16_t *dstVec = dstHtd + (h * nPos + t) * headDim;
      for (size_t b = 0u; b < blocksPerHead; ++b) {
        const uint8_t *blk = src + (baseBlk + b) * 34u;
        const uint16_t sBits = readLeU16Safe(blk);
        if ((sBits & 0x7C00u) == 0x7C00u) {
          throw Error(ErrorKind::Validation, "hybrid Q8_0 KV tensor contains non-finite scale");
        }
        const float scale = f16ToF32Inline(sBits);
        uint16_t *dstGrp = dstVec + b * 32u;
        if (toFp16) {
          for (size_t j = 0u; j < 32u; ++j) {
            dstGrp[j] = f32ToF16FiniteOrThrow(static_cast<float>(static_cast<int8_t>(blk[2u + j])) * scale);
          }
        } else {
          for (size_t j = 0u; j < 32u; ++j) {
            dstGrp[j] = f32ToBf16FiniteOrThrow(static_cast<float>(static_cast<int8_t>(blk[2u + j])) * scale);
          }
        }
      }
    }
  }
}

void validateHybridKvOnly(const uint8_t *src,
                          size_t srcLen,
                          uint8_t kvType,
                          size_t nPos,
                          size_t nKvHeads,
                          size_t headDim) {
  const size_t expLen = hybridKvExpectedBytes(
      kvType, static_cast<uint32_t>(nPos), static_cast<uint32_t>(nKvHeads),
      static_cast<uint32_t>(headDim));
  if (srcLen != expLen) {
    throw Error(ErrorKind::Validation, "hybrid KV tensor byte length mismatch");
  }
  if (kvType == MK_HYBRID_KV_F16) {
    for (size_t i = 0u; i < srcLen; i += 2u) {
      if ((readLeU16Safe(src + i) & 0x7C00u) == 0x7C00u) {
        throw Error(ErrorKind::Validation, "hybrid F16 KV tensor contains non-finite value");
      }
    }
    return;
  }
  for (size_t i = 0u; i < srcLen; i += 34u) {
    if ((readLeU16Safe(src + i) & 0x7C00u) == 0x7C00u) {
      throw Error(ErrorKind::Validation, "hybrid Q8_0 KV tensor contains non-finite scale");
    }
  }
}

void validateRecurrentSliceOnly(const uint8_t *data,
                                size_t dataLen,
                                size_t nElements,
                                mk_hybrid_recurrent_quant_t quant) {
  size_t expLen = 0u;
  const mk_status_t lst = mk_hybrid_recurrent_encoded_len(nElements, quant, &expLen);
  if (lst != MK_OK) throwMkError(lst, "recurrent state size error");
  if (dataLen != expLen) {
    throw Error(ErrorKind::Validation, "recurrent state wire length mismatch");
  }
  if (quant == MK_RECURRENT_FP32) {
    validateFiniteF32Slice(data, nElements, "recurrent FP32 state");
    return;
  }
  if (quant == MK_RECURRENT_BF16) {
    for (size_t i = 0u; i < nElements; ++i) {
      if ((readLeU16Safe(data + i * 2u) & 0x7F80u) == 0x7F80u) {
        throw Error(ErrorKind::Validation, "recurrent BF16 state contains non-finite value");
      }
    }
    return;
  }
  if (quant == MK_RECURRENT_INT8_G32) {
    size_t cursor = 0u;
    size_t rem = nElements;
    while (rem > 0u) {
      const size_t grpLen = std::min<size_t>(rem, MK_HYBRID_GROUP_SIZE);
      const uint16_t sBits = readLeU16Safe(data + cursor);
      cursor += 2u;
      if ((sBits & 0x8000u) != 0u || (sBits & 0x7C00u) == 0x7C00u) {
        throw Error(ErrorKind::Validation, "recurrent int8_g32 contains invalid FP16 scale");
      }
      for (size_t j = 0u; j < grpLen; ++j) {
        const uint8_t b = data[cursor + j];
        if (b == 0x80u || (sBits == 0u && b != 0u)) {
          throw Error(ErrorKind::Validation, "recurrent int8_g32 contains non-canonical byte");
        }
      }
      cursor += grpLen;
      rem -= grpLen;
    }
    return;
  }
  throw Error(ErrorKind::Validation, "unsupported hybrid recurrent quantization");
}

// ----------------------------------------------------------------------------
// Zero-copy MHSP layout parser (single-pass tok_hist SHA-256 via HW SHA-256)
// ----------------------------------------------------------------------------

struct MhspLayerOffsets final {
  mk_mhsp_layer_row_t row{};
  const uint8_t *kBytes = nullptr;
  const uint8_t *vBytes = nullptr;
  const uint8_t *indexerRingBytes = nullptr;
  const uint8_t *indexerPooledBytes = nullptr;
  size_t indexerPooledElems = 0u;
  const uint8_t *gdnConvBytes = nullptr;
  const uint8_t *gdnStateBytes = nullptr;
};

struct ParsedMhspLayout final {
  mk_hybrid_envelope_t envelope{};
  mk_mhsp_header_t header{};
  size_t kvBytes = 0u;
  size_t ringElems = 0u;
  size_t convElems = 0u;
  size_t stateElems = 0u;
  size_t stateWireBytes = 0u;
  size_t pleElems = 0u;
  size_t nextnElems = 0u;
  std::vector<MhspLayerOffsets> layers;
  const uint8_t *pleConvBytes = nullptr;
  const uint8_t *tokHistBytes = nullptr;
  const uint8_t *lastHNextnBytes = nullptr;
};

ParsedMhspLayout parseMhspLayout(std::span<const uint8_t> data) {
  if (data.size() < 4u) throw Error(ErrorKind::Validation, "MHSP page truncated");
  if (std::memcmp(data.data(), "MHSP", 4u) != 0) {
    throw Error(ErrorKind::Validation, "MHSP bad magic");
  }
  ParsedMhspLayout out;
  const mk_status_t est = mk_hybrid_envelope_decode(data.data(), data.size(), &out.envelope);
  if (est != MK_OK) throwMkError(est, "MHSP envelope decode failed");

  const size_t fhLen = static_cast<size_t>(out.envelope.header_bytes) - MK_HYBRID_ENVELOPE_BYTES;
  if (fhLen != MK_MHSP_FIXED_HEADER_BYTES) {
    throw Error(ErrorKind::Validation, "MHSP fixed header length mismatch");
  }
  const uint8_t *fh = data.data() + MK_HYBRID_ENVELOPE_BYTES;
  const uint8_t *payload = data.data() + out.envelope.header_bytes;
  const size_t payloadLen = static_cast<size_t>(out.envelope.payload_bytes);

  mk_mhsp_header_t &h = out.header;
  h.hidden = readLeU32Safe(fh + 0u);
  h.n_layers = readLeU32Safe(fh + 4u);
  h.n_qsa = readLeU32Safe(fh + 8u);
  h.n_gdn = readLeU32Safe(fh + 12u);
  h.n_kv_heads = readLeU32Safe(fh + 16u);
  h.head_dim = readLeU32Safe(fh + 20u);
  h.idx_hd = readLeU32Safe(fh + 24u);
  h.idx_kpool = readLeU32Safe(fh + 28u);
  h.ple_index = readLeU32Safe(fh + 32u);
  h.hc = readLeU32Safe(fh + 36u);
  h.gdn_nk = readLeU32Safe(fh + 40u);
  h.gdn_nv = readLeU32Safe(fh + 44u);
  h.gdn_dk = readLeU32Safe(fh + 48u);
  h.gdn_dv = readLeU32Safe(fh + 52u);
  h.gdn_dconv = readLeU32Safe(fh + 56u);
  h.ple_conv_k = readLeU32Safe(fh + 60u);
  h.ple_ngram = readLeU32Safe(fh + 64u);
  h.vocab = readLeU32Safe(fh + 68u);
  h.kv_type = fh[72u];
  h.has_mtp = fh[73u];
  h.enable_thinking = fh[74u];
  h.reserved = fh[75u];

  if (h.enable_thinking != 0u || h.reserved != 0u) {
    throw Error(ErrorKind::Validation, "MHSP header flags invalid");
  }
  if (h.has_mtp > 1u || h.hidden == 0u || h.head_dim == 0u || h.n_kv_heads == 0u ||
      h.vocab == 0u || h.gdn_dconv == 0u || h.ple_conv_k == 0u) {
    throw Error(ErrorKind::Validation, "MHSP header geometry invalid");
  }
  const uint32_t maxLayers = h.has_mtp != 0u ? 65535u : 65536u;
  if (h.n_layers > maxLayers ||
      (uint64_t{h.n_qsa} + uint64_t{h.n_gdn}) != uint64_t{h.n_layers}) {
    throw Error(ErrorKind::Validation, "MHSP layer counts disagree");
  }
  if ((h.n_layers > 0u && h.ple_index >= h.n_layers) || h.ple_ngram > 64u) {
    throw Error(ErrorKind::Validation, "MHSP PLE metadata out of range");
  }

  out.kvBytes = hybridKvExpectedBytes(h.kv_type, out.envelope.n_pos, h.n_kv_heads, h.head_dim);
  const size_t kvFp32PairBytes =
      checkedByteLen({2u, out.envelope.n_pos, h.n_kv_heads, h.head_dim, 4u},
                     MK_MAX_PAGE_BYTES, "MHSP materialized KV");
  uint64_t gdnKeys = 0u, gdnVals = 0u, gdnC = 0u;
  if (!mulU64Checked(h.gdn_nk, h.gdn_dk, gdnKeys) ||
      !mulU64Checked(gdnKeys, 2u, gdnKeys) ||
      !mulU64Checked(h.gdn_nv, h.gdn_dv, gdnVals) ||
      !addU64Checked(gdnKeys, gdnVals, gdnC)) {
    throw Error(ErrorKind::Validation, "MHSP gdn_c overflow");
  }
  out.convElems = checkedByteLen({h.gdn_dconv - 1u, gdnC}, MK_MAX_PAGE_BYTES, "MHSP GDN conv");
  out.stateElems = checkedByteLen({h.gdn_nv, h.gdn_dk, h.gdn_dv}, MK_MAX_PAGE_BYTES, "MHSP GDN state");
  out.pleElems = checkedByteLen({h.ple_conv_k - 1u, h.ple_ngram, h.hc, h.hidden},
                                MK_MAX_PAGE_BYTES, "MHSP PLE conv");
  out.nextnElems = checkedByteLen({h.hc, h.hidden}, MK_MAX_PAGE_BYTES, "MHSP last_h_nextn");
  out.ringElems = checkedByteLen({MK_MHSP_INDEXER_RING_ENTRIES, h.idx_hd},
                                 MK_MAX_PAGE_BYTES, "MHSP indexer ring");
  const mk_status_t swst = mk_hybrid_recurrent_encoded_len(
      out.stateElems, out.envelope.recurrent_quant, &out.stateWireBytes);
  if (swst != MK_OK) throwMkError(swst, "MHSP recurrent encoded length failed");

  uint64_t expectedRowsU64 = 0u;
  if (!addU64Checked(h.n_layers, h.has_mtp, expectedRowsU64) ||
      expectedRowsU64 > payloadLen / MK_MHSP_LAYER_ROW_BYTES) {
    throw Error(ErrorKind::Validation, "MHSP truncated layer table");
  }
  const size_t expectedRows = static_cast<size_t>(expectedRowsU64);
  out.layers.resize(expectedRows);

  size_t pos = 0u;
  std::vector<uint8_t> seen(h.n_layers, 0u);
  uint32_t qsaRows = 0u, gdnRows = 0u, mtpRows = 0u;
  for (size_t i = 0u; i < expectedRows; ++i) {
    const uint8_t *rp = payload + pos;
    mk_mhsp_layer_row_t &row = out.layers[i].row;
    row.layer_id = readLeU16Safe(rp + 0u);
    row.layer_type = rp[2u];
    row.presence = rp[3u];
    row.pool_stride = readLeU32Safe(rp + 4u);
    row.n_pool = readLeU32Safe(rp + 8u);
    row.reserved = readLeU32Safe(rp + 12u);
    pos += MK_MHSP_LAYER_ROW_BYTES;

    if (row.reserved != 0u || (row.presence & ~uint8_t{0x0Fu}) != 0u) {
      throw Error(ErrorKind::Validation, "MHSP layer row reserved or presence bits invalid");
    }
    if (row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
      if ((row.presence & ~uint8_t{MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV}) != 0u) {
        throw Error(ErrorKind::Validation, "MHSP GDN layer row has invalid presence");
      }
      ++gdnRows;
      if (row.layer_id >= h.n_layers || seen[row.layer_id] != 0u) {
        throw Error(ErrorKind::Validation, "MHSP duplicate or out-of-range layer_id");
      }
      seen[row.layer_id] = 1u;
    } else if (row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
      if ((row.presence & ~uint8_t{MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER}) != 0u) {
        throw Error(ErrorKind::Validation, "MHSP QSA layer row has invalid presence");
      }
      ++qsaRows;
      if (row.layer_id >= h.n_layers || seen[row.layer_id] != 0u) {
        throw Error(ErrorKind::Validation, "MHSP duplicate or out-of-range layer_id");
      }
      seen[row.layer_id] = 1u;
    } else if (row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
      if ((row.presence & ~uint8_t{MK_MHSP_PRESENCE_KV}) != 0u || row.layer_id != h.n_layers) {
        throw Error(ErrorKind::Validation, "MHSP MTP layer row invalid");
      }
      ++mtpRows;
    } else {
      throw Error(ErrorKind::Validation, "MHSP unknown layer_type");
    }
    if (row.pool_stride == 0u || row.n_pool != (out.envelope.n_pos / row.pool_stride)) {
      throw Error(ErrorKind::Validation, "MHSP layer row pool_stride / n_pool mismatch");
    }
    if ((row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
      if (h.idx_hd == 0u || h.idx_kpool == 0u ||
          row.pool_stride > 64u || row.pool_stride != h.idx_kpool) {
        throw Error(ErrorKind::Validation, "MHSP indexer pool_stride invalid");
      }
    }
  }
  if (qsaRows != h.n_qsa || gdnRows != h.n_gdn || mtpRows != h.has_mtp) {
    throw Error(ErrorKind::Validation, "MHSP layer table counts disagree with header");
  }

  const size_t pleBytes = checkedByteLen({out.pleElems, 4u}, MK_MAX_PAGE_BYTES, "MHSP PLE bytes");
  const size_t tokHistBytes =
      checkedByteLen({out.envelope.n_pos, 4u}, MK_MAX_PAGE_BYTES, "MHSP tok_hist bytes");
  const size_t nextnBytes =
      checkedByteLen({out.nextnElems, 4u}, MK_MAX_PAGE_BYTES, "MHSP last_h_nextn bytes");
  const size_t kvPairBytes = checkedByteLen({2u, out.kvBytes}, MK_MAX_PAGE_BYTES, "MHSP KV pair");
  const size_t ringBytes = checkedByteLen({out.ringElems, 4u}, MK_MAX_PAGE_BYTES, "MHSP ring bytes");
  const size_t convBytes = checkedByteLen({out.convElems, 4u}, MK_MAX_PAGE_BYTES, "MHSP conv bytes");
  const size_t fp32StateBytes =
      checkedByteLen({out.stateElems, 4u}, MK_MAX_PAGE_BYTES, "MHSP FP32 GDN state bytes");

  size_t expectedBody = 0u, expandedBody = 0u;
  for (size_t i = 0u; i < expectedRows; ++i) {
    const uint8_t p = out.layers[i].row.presence;
    if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
      if (!addSizeChecked(expectedBody, kvPairBytes, expectedBody) ||
          !addSizeChecked(expandedBody, kvFp32PairBytes, expandedBody)) {
        throw Error(ErrorKind::Validation, "MHSP KV size overflow");
      }
    }
    if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
      const size_t pooledElems =
          checkedByteLen({out.layers[i].row.n_pool, h.idx_hd}, MK_MAX_PAGE_BYTES, "MHSP pooled");
      const size_t pooledBytes = checkedByteLen({pooledElems, 4u}, MK_MAX_PAGE_BYTES, "MHSP pooled");
      out.layers[i].indexerPooledElems = pooledElems;
      if (!addSizeChecked(expectedBody, ringBytes, expectedBody) ||
          !addSizeChecked(expectedBody, pooledBytes, expectedBody) ||
          !addSizeChecked(expandedBody, ringBytes, expandedBody) ||
          !addSizeChecked(expandedBody, pooledBytes, expandedBody)) {
        throw Error(ErrorKind::Validation, "MHSP indexer size overflow");
      }
    }
    if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
      if (!addSizeChecked(expectedBody, convBytes, expectedBody) ||
          !addSizeChecked(expandedBody, convBytes, expandedBody)) {
        throw Error(ErrorKind::Validation, "MHSP conv size overflow");
      }
    }
    if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
      if (!addSizeChecked(expectedBody, out.stateWireBytes, expectedBody) ||
          !addSizeChecked(expandedBody, fp32StateBytes, expandedBody)) {
        throw Error(ErrorKind::Validation, "MHSP GDN state size overflow");
      }
    }
  }
  if (!addSizeChecked(expectedBody, pleBytes, expectedBody) ||
      !addSizeChecked(expectedBody, tokHistBytes, expectedBody) ||
      !addSizeChecked(expectedBody, nextnBytes, expectedBody)) {
    throw Error(ErrorKind::Validation, "MHSP payload size overflow");
  }
  if (expectedBody != payloadLen - pos) {
    throw Error(ErrorKind::Validation, "MHSP payload length mismatch");
  }
  size_t expandedTotal = 0u;
  if (!addSizeChecked(static_cast<size_t>(out.envelope.header_bytes),
                      expectedRows * MK_MHSP_LAYER_ROW_BYTES, expandedTotal) ||
      !addSizeChecked(expandedTotal, expandedBody, expandedTotal) ||
      !addSizeChecked(expandedTotal, pleBytes, expandedTotal) ||
      !addSizeChecked(expandedTotal, tokHistBytes, expandedTotal) ||
      !addSizeChecked(expandedTotal, nextnBytes, expandedTotal) ||
      expandedTotal > MK_MAX_PAGE_BYTES) {
    throw Error(ErrorKind::Validation, "MHSP expanded FP32 size exceeds 256 MiB ceiling");
  }

  // Compute zero-copy pointers into payload for all 4 sections.
  for (size_t i = 0u; i < expectedRows; ++i) {
    if ((out.layers[i].row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
      out.layers[i].kBytes = payload + pos;
      pos += out.kvBytes;
      out.layers[i].vBytes = payload + pos;
      pos += out.kvBytes;
    }
  }
  for (size_t i = 0u; i < expectedRows; ++i) {
    if ((out.layers[i].row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
      out.layers[i].indexerRingBytes = payload + pos;
      pos += ringBytes;
      out.layers[i].indexerPooledBytes = payload + pos;
      pos += out.layers[i].indexerPooledElems * 4u;
    }
  }
  for (size_t i = 0u; i < expectedRows; ++i) {
    const uint8_t p = out.layers[i].row.presence;
    if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
      out.layers[i].gdnConvBytes = payload + pos;
      pos += convBytes;
    }
    if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
      out.layers[i].gdnStateBytes = payload + pos;
      pos += out.stateWireBytes;
    }
  }
  out.pleConvBytes = payload + pos;
  pos += pleBytes;
  out.tokHistBytes = payload + pos;
  pos += tokHistBytes;
  out.lastHNextnBytes = payload + pos;
  pos += nextnBytes;
  if (pos != payloadLen) {
    throw Error(ErrorKind::Validation, "MHSP trailing bytes");
  }

  // Validate tok_hist vocab bounds and verify prefix_token_sha256 == SHA256(le32(tok_hist)) ONCE
  // using hardware-accelerated SHA-256 (zero redundant re-hash).
  for (size_t i = 0u; i < out.envelope.n_pos; ++i) {
    const int32_t tok = readLeI32Safe(out.tokHistBytes + i * 4u);
    if (tok < 0 || static_cast<uint64_t>(static_cast<uint32_t>(tok)) >= uint64_t{h.vocab}) {
      throw Error(ErrorKind::Validation, "MHSP tok_hist token ID out of vocab range");
    }
  }
  uint8_t tokDigest[MK_SHA256_BYTES]{};
  sha256(std::span<const uint8_t>(out.tokHistBytes, tokHistBytes), tokDigest);
  if (!mk_ct_eq(tokDigest, out.envelope.prefix_token_sha256, MK_SHA256_BYTES)) {
    throw Error(ErrorKind::Security,
                "MHSP envelope prefix_token_sha256 disagrees with SHA256(le32(tok_hist))");
  }
  return out;
}

void validateMhspPayloadsParallel(const ParsedMhspLayout &layout) {
  const size_t nTasks = layout.layers.size() + 1u;
  parallelFor(nTasks, [&](size_t taskIdx) {
    if (taskIdx < layout.layers.size()) {
      const MhspLayerOffsets &lo = layout.layers[taskIdx];
      if (lo.kBytes) {
        validateHybridKvOnly(lo.kBytes, layout.kvBytes, layout.header.kv_type,
                             layout.envelope.n_pos, layout.header.n_kv_heads,
                             layout.header.head_dim);
        validateHybridKvOnly(lo.vBytes, layout.kvBytes, layout.header.kv_type,
                             layout.envelope.n_pos, layout.header.n_kv_heads,
                             layout.header.head_dim);
      }
      if (lo.indexerRingBytes) {
        validateFiniteF32Slice(lo.indexerRingBytes, layout.ringElems, "MHSP indexer ring");
        validateFiniteF32Slice(lo.indexerPooledBytes, lo.indexerPooledElems, "MHSP pooled keys");
      }
      if (lo.gdnConvBytes) {
        validateFiniteF32Slice(lo.gdnConvBytes, layout.convElems, "MHSP GDN conv");
      }
      if (lo.gdnStateBytes) {
        validateRecurrentSliceOnly(lo.gdnStateBytes, layout.stateWireBytes,
                                   layout.stateElems, layout.envelope.recurrent_quant);
      }
    } else {
      validateFiniteF32Slice(layout.pleConvBytes, layout.pleElems, "MHSP PLE conv");
      validateFiniteF32Slice(layout.lastHNextnBytes, layout.nextnElems, "MHSP last_h_nextn");
    }
  });
}

// ----------------------------------------------------------------------------
// Zero-copy CHSP layout parser
// ----------------------------------------------------------------------------

struct ParsedChspLayout final {
  mk_hybrid_envelope_t envelope{};
  mk_chsp_header_t header{};
  std::string_view positionContract;
  std::string_view layerPattern;
  size_t convElems = 0u;
  size_t convBytes = 0u;
  size_t ssmElems = 0u;
  size_t ssmWireBytes = 0u;
  size_t attnBytes = 0u;
  const uint8_t *mambaBase = nullptr;
  const uint8_t *attnBase = nullptr;
  const uint8_t *lastHiddenBytes = nullptr;
};

ParsedChspLayout parseChspLayout(std::span<const uint8_t> data) {
  if (data.size() < 4u) throw Error(ErrorKind::Validation, "CHSP page truncated");
  if (std::memcmp(data.data(), "CHSP", 4u) != 0) {
    throw Error(ErrorKind::Validation, "CHSP bad magic");
  }
  ParsedChspLayout out;
  const mk_status_t est = mk_hybrid_envelope_decode(data.data(), data.size(), &out.envelope);
  if (est != MK_OK) throwMkError(est, "CHSP envelope decode failed");

  const size_t fhLen = static_cast<size_t>(out.envelope.header_bytes) - MK_HYBRID_ENVELOPE_BYTES;
  if (fhLen < MK_CHSP_FIXED_HEADER_BYTES) {
    throw Error(ErrorKind::Validation, "CHSP fixed header truncated");
  }
  const uint8_t *fh = data.data() + MK_HYBRID_ENVELOPE_BYTES;
  const uint8_t *payload = data.data() + out.envelope.header_bytes;
  const size_t payloadLen = static_cast<size_t>(out.envelope.payload_bytes);

  mk_chsp_header_t &h = out.header;
  h.hidden = readLeU32Safe(fh + 0u);
  h.n_mamba = readLeU32Safe(fh + 4u);
  h.n_attn = readLeU32Safe(fh + 8u);
  h.n_heads = readLeU32Safe(fh + 12u);
  h.n_kv_heads = readLeU32Safe(fh + 16u);
  h.head_dim = readLeU32Safe(fh + 20u);
  h.rope_dim = readLeU32Safe(fh + 24u);
  h.ssm_conv_kernel = readLeU32Safe(fh + 28u);
  h.ssm_inner_size = readLeU32Safe(fh + 32u);
  h.ssm_n_groups = readLeU32Safe(fh + 36u);
  h.ssm_state_size = readLeU32Safe(fh + 40u);
  h.ssm_n_heads = readLeU32Safe(fh + 44u);
  h.ssm_head_dim = readLeU32Safe(fh + 48u);
  h.kv_type = fh[52u];
  h.last_hidden_valid = fh[53u];
  h.position_contract_len = readLeU16Safe(fh + 54u);
  h.layer_pattern_len = readLeU16Safe(fh + 56u);

  const size_t needFh =
      MK_CHSP_FIXED_HEADER_BYTES + size_t{h.position_contract_len} + size_t{h.layer_pattern_len};
  if (needFh != fhLen) {
    throw Error(ErrorKind::Validation, "CHSP family header length mismatch");
  }
  const uint8_t *pcPtr = fh + MK_CHSP_FIXED_HEADER_BYTES;
  const uint8_t *lpPtr = pcPtr + h.position_contract_len;
  for (uint16_t i = 0u; i < h.position_contract_len; ++i) {
    if (pcPtr[i] < 0x20u || pcPtr[i] > 0x7Eu) {
      throw Error(ErrorKind::Validation,
                  "CHSP position_contract must contain printable ASCII bytes only");
    }
  }
  if (h.layer_pattern_len > 0u) {
    uint32_t patMamba = 0u, patAttn = 0u;
    for (uint16_t i = 0u; i < h.layer_pattern_len; ++i) {
      const uint8_t b = lpPtr[i];
      if (b == 'M') ++patMamba;
      else if (b == 'A' || b == '*') ++patAttn;
      else if (b == 'E' || b == '-') continue;
      else throw Error(ErrorKind::Validation, "CHSP layer_pattern contains unsupported character");
    }
    if (patMamba != h.n_mamba || patAttn != h.n_attn) {
      throw Error(ErrorKind::Validation,
                  "CHSP layer_pattern layer counts disagree with header n_mamba / n_attn");
    }
  }
  out.positionContract =
      std::string_view(reinterpret_cast<const char *>(pcPtr), h.position_contract_len);
  out.layerPattern =
      std::string_view(reinterpret_cast<const char *>(lpPtr), h.layer_pattern_len);

  if (h.last_hidden_valid != 1u || h.hidden == 0u || h.head_dim == 0u ||
      h.n_kv_heads == 0u || h.ssm_conv_kernel == 0u ||
      h.n_mamba > 65536u || h.n_attn > 65536u) {
    throw Error(ErrorKind::Validation, "CHSP header geometry invalid");
  }
  if (h.rope_dim != 0u && ((h.rope_dim % 2u) != 0u || h.rope_dim > h.head_dim)) {
    throw Error(ErrorKind::Validation, "CHSP rope_dim invalid");
  }
  if (h.n_mamba > 0u) {
    uint64_t expectedInner = 0u;
    if (h.ssm_n_heads == 0u || h.ssm_head_dim == 0u || h.ssm_state_size == 0u ||
        !mulU64Checked(h.ssm_n_heads, h.ssm_head_dim, expectedInner) ||
        expectedInner != uint64_t{h.ssm_inner_size}) {
      throw Error(ErrorKind::Validation,
                  "CHSP ssm_inner_size disagrees with ssm_n_heads * ssm_head_dim");
    }
  }

  out.attnBytes = hybridKvExpectedBytes(h.kv_type, out.envelope.n_pos, h.n_kv_heads, h.head_dim);
  const size_t attnFp32PairBytes =
      checkedByteLen({2u, out.envelope.n_pos, h.n_kv_heads, h.head_dim, 4u},
                     MK_MAX_PAGE_BYTES, "CHSP materialized attention KV");
  uint64_t groups = 0u, convDim = 0u;
  if (!mulU64Checked(h.ssm_n_groups, h.ssm_state_size, groups) ||
      !mulU64Checked(groups, 2u, groups) ||
      !addU64Checked(h.ssm_inner_size, groups, convDim)) {
    throw Error(ErrorKind::Validation, "CHSP conv_dim overflow");
  }
  out.convElems = checkedByteLen({h.ssm_conv_kernel - 1u, convDim}, MK_MAX_PAGE_BYTES, "CHSP conv");
  out.ssmElems =
      checkedByteLen({h.ssm_n_heads, h.ssm_head_dim, h.ssm_state_size}, MK_MAX_PAGE_BYTES, "CHSP ssm");
  out.convBytes = checkedByteLen({out.convElems, 4u}, MK_MAX_PAGE_BYTES, "CHSP conv bytes");
  const mk_status_t sst = mk_hybrid_recurrent_encoded_len(
      out.ssmElems, out.envelope.recurrent_quant, &out.ssmWireBytes);
  if (sst != MK_OK) throwMkError(sst, "CHSP SSM wire size failed");

  size_t mambaLayerWire = 0u;
  if (!addSizeChecked(out.convBytes, out.ssmWireBytes, mambaLayerWire)) {
    throw Error(ErrorKind::Validation, "CHSP mamba layer size overflow");
  }
  const size_t totalMambaWire =
      checkedByteLen({h.n_mamba, mambaLayerWire}, MK_MAX_PAGE_BYTES, "CHSP total mamba wire");
  const size_t totalAttnWire =
      checkedByteLen({h.n_attn, 2u, out.attnBytes}, MK_MAX_PAGE_BYTES, "CHSP total attn wire");
  const size_t lastHiddenBytes =
      checkedByteLen({h.hidden, 4u}, MK_MAX_PAGE_BYTES, "CHSP last_hidden bytes");

  size_t expPayload = 0u;
  if (!addSizeChecked(totalMambaWire, totalAttnWire, expPayload) ||
      !addSizeChecked(expPayload, lastHiddenBytes, expPayload)) {
    throw Error(ErrorKind::Validation, "CHSP payload size overflow");
  }
  if (expPayload != payloadLen) {
    throw Error(ErrorKind::Validation, "CHSP payload length mismatch");
  }

  size_t expMambaEl = 0u;
  if (!addSizeChecked(out.convElems, out.ssmElems, expMambaEl)) {
    throw Error(ErrorKind::Validation, "CHSP expanded mamba overflow");
  }
  const size_t expMambaLayer = checkedByteLen({expMambaEl, 4u}, MK_MAX_PAGE_BYTES, "CHSP mamba fp32");
  const size_t expTotalMamba =
      checkedByteLen({h.n_mamba, expMambaLayer}, MK_MAX_PAGE_BYTES, "CHSP total mamba fp32");
  const size_t expTotalAttn =
      checkedByteLen({h.n_attn, attnFp32PairBytes}, MK_MAX_PAGE_BYTES, "CHSP total attn fp32");
  size_t expTotal = 0u;
  if (!addSizeChecked(static_cast<size_t>(out.envelope.header_bytes), expTotalMamba, expTotal) ||
      !addSizeChecked(expTotal, expTotalAttn, expTotal) ||
      !addSizeChecked(expTotal, lastHiddenBytes, expTotal) ||
      expTotal > MK_MAX_PAGE_BYTES) {
    throw Error(ErrorKind::Validation, "CHSP expanded FP32 size exceeds 256 MiB ceiling");
  }

  out.mambaBase = payload;
  out.attnBase = payload + totalMambaWire;
  out.lastHiddenBytes = out.attnBase + totalAttnWire;
  return out;
}

void validateChspPayloadsParallel(const ParsedChspLayout &layout) {
  const size_t nMamba = layout.header.n_mamba;
  const size_t nAttn = layout.header.n_attn;
  const size_t mambaStride = layout.convBytes + layout.ssmWireBytes;
  const size_t attnStride = layout.attnBytes * 2u;
  const size_t nTasks = nMamba + nAttn + 1u;
  parallelFor(nTasks, [&](size_t taskIdx) {
    if (taskIdx < nMamba) {
      const uint8_t *base = layout.mambaBase + taskIdx * mambaStride;
      validateFiniteF32Slice(base, layout.convElems, "CHSP Mamba conv");
      validateRecurrentSliceOnly(base + layout.convBytes, layout.ssmWireBytes,
                                 layout.ssmElems, layout.envelope.recurrent_quant);
    } else if (taskIdx < nMamba + nAttn) {
      const size_t ai = taskIdx - nMamba;
      const uint8_t *base = layout.attnBase + ai * attnStride;
      validateHybridKvOnly(base, layout.attnBytes, layout.header.kv_type,
                           layout.envelope.n_pos, layout.header.n_kv_heads,
                           layout.header.head_dim);
      validateHybridKvOnly(base + layout.attnBytes, layout.attnBytes, layout.header.kv_type,
                           layout.envelope.n_pos, layout.header.n_kv_heads,
                           layout.header.head_dim);
    } else {
      validateFiniteF32Slice(layout.lastHiddenBytes, layout.header.hidden, "CHSP last_hidden");
    }
  });
}

void checkKvFormatSupported(KvFormatHint fmt) {
  if (fmt != KvFormatHint::BFloat16 && fmt != KvFormatHint::Int8) {
    throw Error(ErrorKind::UnsupportedRuntime,
                "MongrelKV injection requires bf16 or int8 KV format; 4-bit KV formats fail closed");
  }
}

HydratedPrefix hydrateMkkv(const Policy &policy,
                           const TargetSpec &target,
                           std::span<const PageSpec> specs,
                           const std::vector<LoadedPageBundle> &bundles,
                           std::optional<std::string_view> requestSysSha) {
  checkKvFormatSupported(target.kvFormat);
  if (target.layerKinds.size() != target.numLayers) {
    throw Error(ErrorKind::UnsupportedArchitecture, "target layerKinds size disagrees with numLayers");
  }
  const auto &expectedTenant = specs[0].tenantId;
  std::vector<ParsedMkkvPage> decoded;
  std::vector<int64_t> deltas;
  decoded.reserve(specs.size());
  deltas.reserve(specs.size());

  uint32_t startPos = 0u, cursor = 0u, totalTokens = 0u;
  mk_mkkv_scope_t commonScope = MK_SCOPE_FA_5_11_17_23;
  uint16_t commonKvHeads = 0u;
  std::vector<uint16_t> unpopulatedSwa;

  for (size_t i = 0; i < specs.size(); ++i) {
    if (specs[i].tenantId != expectedTenant) {
      throw Error(ErrorKind::Security, "composed MKKV pages must share identical tenant_id");
    }
    verifyBundleSecurity(policy, specs[i], bundles[i], requestSysSha);
    ParsedMkkvPage parsed = parseMkkvDescriptors(bundles[i].blob, policy.strictBoltGeometry);

    const uint32_t posOff = [&] {
      if (i == 0u) return specs[0].posOffset.value_or(0u);
      if (specs[i].posOffset && *specs[i].posOffset != cursor) {
        throw Error(ErrorKind::Validation,
                    "composed MKKV page pos_offset must equal contiguous cursor");
      }
      return cursor;
    }();
    if (i == 0u) {
      startPos = posOff;
      cursor = posOff;
    }
    const uint32_t pOrig =
        bundles[i].manifest && bundles[i].manifest->capturedTokenOrigin
            ? *bundles[i].manifest->capturedTokenOrigin
            : 0u;
    const int64_t deltaPos = static_cast<int64_t>(posOff) - static_cast<int64_t>(pOrig);

    std::optional<std::string> archMismatch;
    if (parsed.nKvHeads != target.numKvHeads) {
      archMismatch = "MKKV n_kv_heads does not match Splash target";
    }
    std::vector<uint16_t> populated;
    populated.reserve(parsed.nLayers);
    for (uint16_t li = 0; li < parsed.nLayers; ++li) {
      const mk_mkkv_layer_view_t &lv = parsed.layers[li];
      if (!archMismatch) {
        if (lv.layer_id >= target.numLayers) {
          archMismatch = "MKKV layer_id exceeds target numLayers";
        } else {
          const bool targetIsGlobal = target.layerKinds[lv.layer_id] == LayerKind::Global;
          if ((lv.is_global != 0u) != targetIsGlobal) {
            archMismatch = "MKKV layer is_global disagrees with target schedule";
          } else {
            const uint16_t expectedHd = targetIsGlobal ? target.globalHeadDim : target.localHeadDim;
            if (lv.head_dim != expectedHd) {
              archMismatch = "MKKV layer head_dim disagrees with target geometry";
            }
          }
        }
      }
      if (!archMismatch) {
        const bool targetIsGlobal = target.layerKinds[lv.layer_id] == LayerKind::Global;
        if (!targetIsGlobal && deltaPos != 0) {
          throw Error(ErrorKind::Validation,
                      "MKKV local SWA layer cannot be RoPE-rebased with non-zero delta_pos");
        }
        if (targetIsGlobal && deltaPos != 0 && target.hasKNormAfterRope) {
          throw Error(ErrorKind::Validation,
                      "MKKV global layer cannot be RoPE-rebased when K-norm is post-RoPE");
        }
      }
      populated.push_back(lv.layer_id);
    }
    if (archMismatch) {
      parallelFor(parsed.layers.size(), [&](size_t li) {
        const mk_mkkv_layer_view_t &lv = parsed.layers[li];
        validateMkkvTensorOnly(lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len, lv.quant);
        validateMkkvTensorOnly(lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len, lv.quant);
      });
      throw Error(ErrorKind::UnsupportedArchitecture, *archMismatch);
    }

    if (i == 0u) {
      commonScope = parsed.scope;
      commonKvHeads = parsed.nKvHeads;
      for (uint16_t lid = 0; lid < target.numLayers; ++lid) {
        if (target.layerKinds[lid] == LayerKind::SlidingWindow &&
            std::find(populated.begin(), populated.end(), lid) == populated.end()) {
          unpopulatedSwa.push_back(lid);
        }
      }
    } else if (parsed.scope != commonScope || parsed.nKvHeads != commonKvHeads) {
      throw Error(ErrorKind::Validation,
                  "composed MKKV pages must share identical scope and n_kv_heads");
    }

    if (parsed.nTokens > std::numeric_limits<uint32_t>::max() - cursor ||
        parsed.nTokens > std::numeric_limits<uint32_t>::max() - totalTokens) {
      throw Error(ErrorKind::Validation, "MKKV token offset overflow");
    }
    cursor += parsed.nTokens;
    totalTokens += parsed.nTokens;
    if (cursor > policy.maxTotalTokens || cursor > target.maxContextTokens) {
      throw Error(ErrorKind::Validation, "MKKV composed end position exceeds context/policy limit");
    }
    decoded.push_back(std::move(parsed));
    deltas.push_back(deltaPos);
  }

  SparseMkkvHydration plan;
  plan.scope = commonScope;
  plan.nKvHeads = commonKvHeads;
  plan.startPos = startPos;
  plan.totalTokens = totalTokens;
  plan.unpopulatedSwaLayers = std::move(unpopulatedSwa);
  plan.swaSkipTokens = totalTokens;

  const uint16_t nLayers = decoded[0].nLayers;
  // Pre-validate aggregate expanded FP32 K+V bytes <= MK_MAX_PAGE_BYTES (256 MiB)
  // across composed multi-page requests with overflow-checked arithmetic before allocating.
  size_t aggExpandedBytes = 0u;
  for (uint16_t li = 0; li < nLayers; ++li) {
    const mk_mkkv_layer_view_t &meta = decoded[0].layers[li];
    const size_t nKv = commonKvHeads;
    const size_t hd = meta.head_dim;
    const size_t totalT = totalTokens;
    if (nKv != 0u && totalT > std::numeric_limits<size_t>::max() / nKv) {
      throw Error(ErrorKind::Validation, "composed MKKV element count overflow");
    }
    const size_t kvT = nKv * totalT;
    if (kvT != 0u && hd > std::numeric_limits<size_t>::max() / kvT) {
      throw Error(ErrorKind::Validation, "composed MKKV element count overflow");
    }
    const size_t layerElems = kvT * hd;
    if (layerElems > MK_MAX_PAGE_BYTES / (2u * sizeof(float))) {
      throw Error(ErrorKind::Validation,
                  "composed MKKV expanded FP32 K+V bytes exceed 256 MiB ceiling");
    }
    const size_t layerBytes = layerElems * 2u * sizeof(float);
    if (layerBytes > MK_MAX_PAGE_BYTES - aggExpandedBytes) {
      throw Error(ErrorKind::Validation,
                  "composed MKKV expanded FP32 K+V bytes exceed 256 MiB ceiling");
    }
    aggExpandedBytes += layerBytes;
  }

  // Parallel single-pass validate + dequantize + THD->HTD transpose across layers
  // (zero intermediate kThd/vThd buffers, zero redundant canonical int8 scan).
  plan.layers.resize(nLayers);
  parallelFor(nLayers, [&](size_t li) {
    const mk_mkkv_layer_view_t &meta = decoded[0].layers[li];
    const size_t nKv = commonKvHeads, hd = meta.head_dim, totalT = totalTokens;
    const size_t totalElems = nKv * totalT * hd;

    SparseMkkvLayerHydration &outLayer = plan.layers[li];
    outLayer.layerId = meta.layer_id;
    outLayer.headDim = meta.head_dim;
    outLayer.isGlobal = meta.is_global != 0u;
    outLayer.kHtd.resize(totalElems);
    outLayer.vHtd.resize(totalElems);

    size_t tWrite = 0u;
    for (size_t pi = 0; pi < decoded.size(); ++pi) {
      const ParsedMkkvPage &pg = decoded[pi];
      const mk_mkkv_layer_view_t &lv = pg.layers[li];
      dequantizeMkkvTensorToF32Htd(lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len,
                                   lv.quant, pg.nTokens, totalT, tWrite, nKv, hd,
                                   outLayer.kHtd.data());
      dequantizeMkkvTensorToF32Htd(lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len,
                                   lv.quant, pg.nTokens, totalT, tWrite, nKv, hd,
                                   outLayer.vHtd.data());

      if (deltas[pi] != 0 && outLayer.isGlobal && target.globalRopeDim > 0u) {
        mk_rope_params_t rp{};
        rp.style = target.ropeStyle;
        rp.head_dim = hd;
        rp.rope_dim = target.globalRopeDim;
        rp.rope_base = target.globalRopeBase;
        rp.freq_scale = 1.0;
        rp.has_k_norm_after_rope = target.hasKNormAfterRope ? 1 : 0;
        if (decoded.size() == 1u) {
          const mk_status_t rst = mk_rope_rebase_keys_f32_checked(
              outLayer.kHtd.data(), outLayer.kHtd.size(), size_t{pg.nTokens} * nKv, deltas[pi], &rp);
          if (rst != MK_OK) throwMkError(rst, "MKKV FP64 RoPE rebasing failed");
        } else {
          for (size_t h = 0u; h < nKv; ++h) {
            float *slice = outLayer.kHtd.data() + (h * totalT + tWrite) * hd;
            const mk_status_t rst = mk_rope_rebase_keys_f32_checked(
                slice, size_t{pg.nTokens} * hd, pg.nTokens, deltas[pi], &rp);
            if (rst != MK_OK) throwMkError(rst, "MKKV FP64 RoPE rebasing failed");
          }
        }
      }
      tWrite += pg.nTokens;
    }
  });
  plan.finiteValidated.value = true;

  std::vector<std::string> shas;
  shas.reserve(bundles.size());
  for (const auto &b : bundles) shas.push_back(b.blobSha256);
  std::optional<std::string_view> effSys = requestSysSha;
  if (!effSys && policy.expectedSystemPromptSha256) effSys = *policy.expectedSystemPromptSha256;
  if (!effSys) {
    for (const auto &b : bundles) {
      if (b.manifest && b.manifest->systemPromptSha256 && !b.manifest->systemPromptSha256->empty()) {
        effSys = *b.manifest->systemPromptSha256;
        break;
      }
    }
  }
  std::optional<std::string_view> effFp;
  if (policy.expectedBaseFingerprint) effFp = *policy.expectedBaseFingerprint;
  else if (specs[0].expectedBaseFingerprint) effFp = *specs[0].expectedBaseFingerprint;
  else {
    for (const auto &b : bundles) {
      if (b.manifest && b.manifest->baseFpVoBasisSha256 && !b.manifest->baseFpVoBasisSha256->empty()) {
        effFp = *b.manifest->baseFpVoBasisSha256;
        break;
      }
    }
  }
  plan.isolation = computeIsolationToken(
      expectedTenant ? std::optional<std::string_view>(*expectedTenant) : std::nullopt,
      shas, effSys, effFp, startPos);
  return plan;
}

HydratedPrefix hydrateMhsp(const Policy &policy,
                           const TargetSpec &target,
                           const PageSpec &spec,
                           const LoadedPageBundle &bundle,
                           std::optional<std::string_view> requestSysSha) {
  checkKvFormatSupported(target.kvFormat);
  if (target.stateFormat != StateFormatHint::Float32) {
    throw Error(ErrorKind::UnsupportedRuntime,
                "MHSP FP32 recurrent-state restoration requires --state-format fp32");
  }
  verifyBundleSecurity(policy, spec, bundle, requestSysSha);
  const ParsedMhspLayout layout = parseMhspLayout(bundle.blob);
  verifyHybridManifestAndEnvelope(policy, spec, bundle, layout.envelope);

  const mk_mhsp_header_t &h = layout.header;
  std::optional<std::string> archMismatch;
  const auto checkEq = [&](std::string_view name, uint32_t actual, uint32_t expected) {
    if (!archMismatch && actual != expected) {
      archMismatch = "MHSP header " + std::string(name) + " does not match Splash Qwen target";
    }
  };
  checkEq("hidden", h.hidden, target.hidden);
  checkEq("n_layers", h.n_layers, target.numLayers);
  checkEq("n_qsa", h.n_qsa, target.nQsa);
  checkEq("n_gdn", h.n_gdn, target.nGdn);
  checkEq("n_kv_heads", h.n_kv_heads, target.numKvHeads);
  checkEq("head_dim", h.head_dim, target.globalHeadDim);
  checkEq("idx_hd", h.idx_hd, target.idxHd);
  checkEq("idx_kpool", h.idx_kpool, target.idxKpool);
  checkEq("ple_index", h.ple_index, target.pleIndex);
  checkEq("hc", h.hc, target.hc);
  checkEq("gdn_nk", h.gdn_nk, target.gdnNk);
  checkEq("gdn_nv", h.gdn_nv, target.gdnNv);
  checkEq("gdn_dk", h.gdn_dk, target.gdnDk);
  checkEq("gdn_dv", h.gdn_dv, target.gdnDv);
  checkEq("gdn_dconv", h.gdn_dconv, target.gdnDconv);
  checkEq("ple_conv_k", h.ple_conv_k, target.pleConvK);
  checkEq("ple_ngram", h.ple_ngram, target.pleNgram);
  checkEq("vocab", h.vocab, target.vocab);
  if (archMismatch) {
    validateMhspPayloadsParallel(layout);
    throw Error(ErrorKind::UnsupportedArchitecture, *archMismatch);
  }
  if (layout.envelope.n_pos > target.maxContextTokens ||
      layout.envelope.n_pos > policy.maxTotalTokens) {
    throw Error(ErrorKind::Validation, "MHSP n_pos exceeds target/policy context window");
  }

  Qwen4MhspHydration plan;
  plan.version = layout.envelope.version;
  plan.recurrentQuant = layout.envelope.recurrent_quant;
  plan.nPos = layout.envelope.n_pos;
  plan.tmax = layout.envelope.tmax;
  plan.nKvHeads = h.n_kv_heads;
  plan.headDim = h.head_dim;
  plan.idxHd = h.idx_hd;
  plan.pleIndex = h.ple_index;
  plan.hc = h.hc;
  plan.hidden = h.hidden;
  plan.gdnC = 2u * h.gdn_nk * h.gdn_dk + h.gdn_nv * h.gdn_dv;
  plan.gdnDconv = h.gdn_dconv;
  plan.gdnNv = h.gdn_nv;
  plan.gdnDv = h.gdn_dv;
  plan.gdnDk = h.gdn_dk;
  plan.pleConvK = h.ple_conv_k;
  plan.pleNgram = h.ple_ngram;

  struct MhspTask final {
    bool isQsa = false;
    size_t srcIdx = 0u;
    size_t dstIdx = 0u;
  };
  std::vector<MhspTask> tasks;
  tasks.reserve(layout.layers.size());
  size_t qsaCount = 0u, gdnCount = 0u;

  for (size_t i = 0u; i < layout.layers.size(); ++i) {
    const MhspLayerOffsets &lo = layout.layers[i];
    if (lo.row.layer_type != MK_MHSP_LAYER_TYPE_MTP) {
      if (lo.row.layer_id >= target.layerKinds.size()) {
        throw Error(ErrorKind::UnsupportedArchitecture, "MHSP layer_id out of range for target");
      }
      const LayerKind expectedKind = target.layerKinds[lo.row.layer_id];
      if ((expectedKind == LayerKind::Gdn && lo.row.layer_type != MK_MHSP_LAYER_TYPE_GDN) ||
          (expectedKind == LayerKind::Qsa && lo.row.layer_type != MK_MHSP_LAYER_TYPE_QSA)) {
        throw Error(ErrorKind::UnsupportedArchitecture,
                    "MHSP layer type disagrees with Splash target schedule");
      }
    }
    if (lo.row.layer_type == MK_MHSP_LAYER_TYPE_QSA ||
        lo.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
      if (!lo.kBytes || !lo.vBytes) {
        throw Error(ErrorKind::Validation, "MHSP attention layer missing K/V payload");
      }
      const bool isMtp = lo.row.layer_type == MK_MHSP_LAYER_TYPE_MTP;
      if (!isMtp && (plan.nPos > 0u || lo.row.n_pool > 0u) && !lo.indexerRingBytes) {
        throw Error(ErrorKind::Validation, "MHSP QSA layer missing required indexer state");
      }
      tasks.push_back(MhspTask{true, i, qsaCount++});
    } else if (lo.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
      if (plan.nPos > 0u && (!lo.gdnConvBytes || !lo.gdnStateBytes)) {
        throw Error(ErrorKind::Validation,
                    "MHSP GDN layer missing required conv_state or recurrent_state");
      }
      tasks.push_back(MhspTask{false, i, gdnCount++});
    } else {
      throw Error(ErrorKind::Validation, "unexpected MHSP layer_type");
    }
  }

  plan.qsaLayers.resize(qsaCount);
  plan.gdnLayers.resize(gdnCount);
  const size_t totalTasks = tasks.size() + 1u;
  const size_t kvElems = size_t{plan.nPos} * h.n_kv_heads * h.head_dim;

  parallelFor(totalTasks, [&](size_t ti) {
    if (ti == tasks.size()) {
      if (layout.pleElems > 0u) {
        plan.pleConv.resize(layout.pleElems);
        decodeFiniteF32Slice(layout.pleConvBytes, layout.pleElems, plan.pleConv.data(), "MHSP PLE conv");
      }
      if (layout.nextnElems > 0u) {
        plan.lastHNextn.resize(layout.nextnElems);
        decodeFiniteF32Slice(layout.lastHNextnBytes, layout.nextnElems, plan.lastHNextn.data(),
                             "MHSP last_h_nextn");
      }
      return;
    }

    const MhspTask &task = tasks[ti];
    const MhspLayerOffsets &lo = layout.layers[task.srcIdx];
    if (task.isQsa) {
      Qwen4QsaHydration &qsa = plan.qsaLayers[task.dstIdx];
      qsa.layerId = lo.row.layer_id;
      qsa.isMtp = lo.row.layer_type == MK_MHSP_LAYER_TYPE_MTP;
      qsa.poolStride = lo.row.pool_stride;
      qsa.nPool = lo.row.n_pool;
      if (kvElems > 0u) {
        qsa.kHtd.resize(kvElems);
        qsa.vHtd.resize(kvElems);
        dequantizeHybridKvToF32Htd(lo.kBytes, layout.kvBytes, h.kv_type,
                                   plan.nPos, h.n_kv_heads, h.head_dim, qsa.kHtd.data());
        dequantizeHybridKvToF32Htd(lo.vBytes, layout.kvBytes, h.kv_type,
                                   plan.nPos, h.n_kv_heads, h.head_dim, qsa.vHtd.data());
      }
      if (lo.indexerRingBytes) {
        // Validate finiteness across the full 64-entry ring without copying the entire ring.
        validateFiniteF32Slice(lo.indexerRingBytes, layout.ringElems, "MHSP indexer ring");
        const uint32_t effStride = std::max(lo.row.pool_stride, uint32_t{1});
        const uint32_t rem = plan.nPos % effStride;
        qsa.rawIndexTailLen = rem;
        qsa.rawIndexTail.resize(size_t{rem} * h.idx_hd);
        const uint32_t basePos = plan.nPos - rem;
        for (uint32_t m = 0u; m < rem; ++m) {
          const size_t slot = (basePos + m) & (MK_MHSP_INDEXER_RING_ENTRIES - 1u);
          const uint8_t *slotPtr = lo.indexerRingBytes + slot * h.idx_hd * 4u;
          float *dstPtr = qsa.rawIndexTail.data() + size_t{m} * h.idx_hd;
          for (uint32_t d = 0u; d < h.idx_hd; ++d) {
            dstPtr[d] = readLeF32Safe(slotPtr + d * 4u);
          }
        }
      }
      if (lo.indexerPooledBytes && lo.indexerPooledElems > 0u) {
        qsa.pooledIndexKeys.resize(lo.indexerPooledElems);
        decodeFiniteF32Slice(lo.indexerPooledBytes, lo.indexerPooledElems,
                             qsa.pooledIndexKeys.data(), "MHSP pooled indexer keys");
      }
    } else {
      Qwen4GdnHydration &gdn = plan.gdnLayers[task.dstIdx];
      gdn.layerId = lo.row.layer_id;
      if (lo.gdnConvBytes && layout.convElems > 0u) {
        gdn.convState.resize(layout.convElems);
        decodeFiniteF32Slice(lo.gdnConvBytes, layout.convElems, gdn.convState.data(), "MHSP GDN conv");
      }
      if (lo.gdnStateBytes && layout.stateElems > 0u) {
        gdn.recurrentState.resize(layout.stateElems);
        const mk_status_t rst = mk_hybrid_recurrent_decode(
            lo.gdnStateBytes, layout.stateWireBytes, layout.stateElems,
            layout.envelope.recurrent_quant, gdn.recurrentState.data());
        if (rst != MK_OK) throwMkError(rst, "MHSP GDN recurrent decode failed");
      }
    }
  });

  // Extract trailing pleNgram - 1 tokens directly from verified tok_hist wire bytes.
  const size_t ctxLen = h.ple_ngram > 0u ? size_t{h.ple_ngram - 1u} : 0u;
  if (ctxLen > 0u) {
    plan.pleTokenHistory.assign(ctxLen, target.pleEosToken);
    const size_t avail = layout.envelope.n_pos;
    if (avail >= ctxLen) {
      const size_t start = avail - ctxLen;
      for (size_t i = 0u; i < ctxLen; ++i) {
        plan.pleTokenHistory[i] = readLeI32Safe(layout.tokHistBytes + (start + i) * 4u);
      }
    } else {
      const size_t pad = ctxLen - avail;
      for (size_t i = 0u; i < avail; ++i) {
        plan.pleTokenHistory[pad + i] = readLeI32Safe(layout.tokHistBytes + i * 4u);
      }
    }
  }
  plan.finiteValidated.value = true;

  std::optional<std::string_view> effSys = requestSysSha;
  if (!effSys && policy.expectedSystemPromptSha256) effSys = *policy.expectedSystemPromptSha256;
  if (!effSys && bundle.manifest && bundle.manifest->systemPromptSha256 &&
      !bundle.manifest->systemPromptSha256->empty()) {
    effSys = *bundle.manifest->systemPromptSha256;
  }
  std::optional<std::string_view> effFp;
  if (policy.expectedBaseFingerprint) effFp = *policy.expectedBaseFingerprint;
  else if (spec.expectedBaseFingerprint) effFp = *spec.expectedBaseFingerprint;
  else if (bundle.manifest && bundle.manifest->baseFpVoBasisSha256 &&
           !bundle.manifest->baseFpVoBasisSha256->empty()) {
    effFp = *bundle.manifest->baseFpVoBasisSha256;
  }
  const std::array<std::string, 1> shas{bundle.blobSha256};
  plan.isolation = computeIsolationToken(
      spec.tenantId ? std::optional<std::string_view>(*spec.tenantId) : std::nullopt,
      shas, effSys, effFp, 0u);
  return plan;
}

HydratedPrefix hydrateChsp(const Policy &policy,
                           const TargetSpec &target,
                           const PageSpec &spec,
                           const LoadedPageBundle &bundle,
                           std::optional<std::string_view> requestSysSha) {
  checkKvFormatSupported(target.kvFormat);
  verifyBundleSecurity(policy, spec, bundle, requestSysSha);
  const ParsedChspLayout layout = parseChspLayout(bundle.blob);
  verifyHybridManifestAndEnvelope(policy, spec, bundle, layout.envelope);

  const mk_chsp_header_t &h = layout.header;
  std::optional<std::string> archMismatch;
  const auto checkEq = [&](std::string_view name, uint32_t actual, uint32_t expected) {
    if (!archMismatch && actual != expected) {
      archMismatch = "CHSP header " + std::string(name) + " does not match Cascade 3 target";
    }
  };
  checkEq("hidden", h.hidden, target.hidden);
  checkEq("n_mamba", h.n_mamba, target.nMamba);
  checkEq("n_attn", h.n_attn, target.nAttn);
  checkEq("n_heads", h.n_heads, target.nHeads);
  checkEq("n_kv_heads", h.n_kv_heads, target.numKvHeads);
  checkEq("head_dim", h.head_dim, target.globalHeadDim);
  checkEq("rope_dim", h.rope_dim, target.ropeDim);
  checkEq("ssm_conv_kernel", h.ssm_conv_kernel, target.ssmConvKernel);
  checkEq("ssm_inner_size", h.ssm_inner_size, target.ssmInnerSize);
  checkEq("ssm_n_groups", h.ssm_n_groups, target.ssmNGroups);
  checkEq("ssm_state_size", h.ssm_state_size, target.ssmStateSize);
  checkEq("ssm_n_heads", h.ssm_n_heads, target.ssmNHeads);
  checkEq("ssm_head_dim", h.ssm_head_dim, target.ssmHeadDim);
  if (!archMismatch && layout.layerPattern != target.layerPattern) {
    archMismatch = "CHSP layer_pattern disagrees with Cascade 3 target";
  }
  if (archMismatch) {
    validateChspPayloadsParallel(layout);
    throw Error(ErrorKind::UnsupportedArchitecture, *archMismatch);
  }
  if (layout.envelope.n_pos > target.maxContextTokens ||
      layout.envelope.n_pos > policy.maxTotalTokens) {
    throw Error(ErrorKind::Validation, "CHSP n_pos exceeds target/policy context window");
  }

  CascadeChspHydration plan;
  plan.version = layout.envelope.version;
  plan.recurrentQuant = layout.envelope.recurrent_quant;
  plan.nPos = layout.envelope.n_pos;
  plan.tmax = layout.envelope.tmax;
  plan.nKvHeads = h.n_kv_heads;
  plan.headDim = h.head_dim;
  plan.ropeDim = h.rope_dim;

  const size_t nMamba = h.n_mamba;
  const size_t nAttn = h.n_attn;
  plan.mambaLayers.resize(nMamba);
  plan.attnLayers.resize(nAttn);

  const size_t mambaStride = layout.convBytes + layout.ssmWireBytes;
  const size_t attnStride = layout.attnBytes * 2u;
  const size_t kvElems = size_t{plan.nPos} * h.n_kv_heads * h.head_dim;
  const size_t totalTasks = nMamba + nAttn + 1u;

  parallelFor(totalTasks, [&](size_t ti) {
    if (ti < nMamba) {
      const uint8_t *base = layout.mambaBase + ti * mambaStride;
      CascadeMambaHydration &out = plan.mambaLayers[ti];
      out.mambaIdx = ti;
      if (layout.convElems > 0u) {
        out.convState.resize(layout.convElems);
        decodeFiniteF32Slice(base, layout.convElems, out.convState.data(), "CHSP Mamba conv");
      }
      if (layout.ssmElems > 0u) {
        out.ssmState.resize(layout.ssmElems);
        const mk_status_t rst = mk_hybrid_recurrent_decode(
            base + layout.convBytes, layout.ssmWireBytes, layout.ssmElems,
            layout.envelope.recurrent_quant, out.ssmState.data());
        if (rst != MK_OK) throwMkError(rst, "CHSP Mamba SSM decode failed");
      }
    } else if (ti < nMamba + nAttn) {
      const size_t ai = ti - nMamba;
      const uint8_t *base = layout.attnBase + ai * attnStride;
      CascadeAttnHydration &out = plan.attnLayers[ai];
      out.attnIdx = ai;
      if (kvElems > 0u) {
        out.kHtd.resize(kvElems);
        out.vHtd.resize(kvElems);
        dequantizeHybridKvToF32Htd(base, layout.attnBytes, h.kv_type,
                                   plan.nPos, h.n_kv_heads, h.head_dim, out.kHtd.data());
        dequantizeHybridKvToF32Htd(base + layout.attnBytes, layout.attnBytes, h.kv_type,
                                   plan.nPos, h.n_kv_heads, h.head_dim, out.vHtd.data());
      }
    } else if (h.hidden > 0u) {
      plan.lastHidden.resize(h.hidden);
      decodeFiniteF32Slice(layout.lastHiddenBytes, h.hidden, plan.lastHidden.data(),
                           "CHSP last_hidden");
    }
  });
  plan.finiteValidated.value = true;

  const std::array<std::string, 1> shas{bundle.blobSha256};
  std::optional<std::string_view> effSys = requestSysSha;
  if (!effSys && policy.expectedSystemPromptSha256) effSys = *policy.expectedSystemPromptSha256;
  if (!effSys && bundle.manifest && bundle.manifest->systemPromptSha256 &&
      !bundle.manifest->systemPromptSha256->empty()) {
    effSys = *bundle.manifest->systemPromptSha256;
  }
  std::optional<std::string_view> effFp;
  if (policy.expectedBaseFingerprint) effFp = *policy.expectedBaseFingerprint;
  else if (spec.expectedBaseFingerprint) effFp = *spec.expectedBaseFingerprint;
  else if (bundle.manifest && bundle.manifest->baseFpVoBasisSha256 &&
           !bundle.manifest->baseFpVoBasisSha256->empty()) {
    effFp = *bundle.manifest->baseFpVoBasisSha256;
  }
  plan.isolation = computeIsolationToken(
      spec.tenantId ? std::optional<std::string_view>(*spec.tenantId) : std::nullopt,
      shas, effSys, effFp, 0u);
  return plan;
}

} // namespace

void secureZeroBytes(void *ptr, size_t len) noexcept {
  if (!ptr || len == 0u) return;
  auto *p = static_cast<volatile uint8_t *>(ptr);
  for (size_t i = 0; i < len; ++i) p[i] = 0u;
}

void sha256(std::span<const uint8_t> data, uint8_t outDigest[MK_SHA256_BYTES]) noexcept {
  if (!outDigest) return;
  FastSha256Ctx ctx;
  ctx.update(data.data(), data.size());
  ctx.final(outDigest);
}

void sha256Scalar(std::span<const uint8_t> data, uint8_t outDigest[MK_SHA256_BYTES]) noexcept {
  if (!outDigest) return;
  uint32_t state[8];
  std::memcpy(state, kSha256InitState, sizeof(state));
  const uint64_t totalBits = static_cast<uint64_t>(data.size()) * 8u;
  const size_t fullBlocks = data.size() / 64u;
  if (fullBlocks > 0u) sha256TransformScalar(state, data.data(), fullBlocks);
  uint8_t tail[64]{};
  size_t rem = data.size() - fullBlocks * 64u;
  if (rem > 0u) std::memcpy(tail, data.data() + fullBlocks * 64u, rem);
  tail[rem++] = 0x80u;
  if (rem > 56u) {
    std::memset(tail + rem, 0, 64u - rem);
    sha256TransformScalar(state, tail, 1u);
    rem = 0u;
  }
  std::memset(tail + rem, 0, 56u - rem);
  for (unsigned int i = 0u; i < 8u; ++i) {
    tail[56u + i] = static_cast<uint8_t>((totalBits >> ((7u - i) * 8u)) & 0xFFu);
  }
  sha256TransformScalar(state, tail, 1u);
  for (unsigned int i = 0u; i < 8u; ++i) {
    outDigest[i * 4u + 0u] = static_cast<uint8_t>((state[i] >> 24u) & 0xFFu);
    outDigest[i * 4u + 1u] = static_cast<uint8_t>((state[i] >> 16u) & 0xFFu);
    outDigest[i * 4u + 2u] = static_cast<uint8_t>((state[i] >> 8u) & 0xFFu);
    outDigest[i * 4u + 3u] = static_cast<uint8_t>(state[i] & 0xFFu);
  }
  secureZeroBytes(state, sizeof(state));
  secureZeroBytes(tail, sizeof(tail));
}

bool hasHardwareSha256() noexcept {
#if defined(__APPLE__)
  return true;
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  return hasX86ShaNi();
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
  return hasArm64Sha2();
#else
  return false;
#endif
}

uint32_t crc32(std::span<const uint8_t> data, uint32_t initialCrc) noexcept {
  if (data.empty()) return initialCrc;
  uint32_t c = initialCrc ^ 0xFFFFFFFFu;
  const uint8_t *p = data.data();
  size_t remaining = data.size();
  while (remaining >= 8u) {
    const uint32_t lo = readLeU32Safe(p);
    const uint32_t hi = readLeU32Safe(p + 4u);
    c ^= lo;
    c = kCrc32Tables[7][c & 0xFFu] ^
        kCrc32Tables[6][(c >> 8u) & 0xFFu] ^
        kCrc32Tables[5][(c >> 16u) & 0xFFu] ^
        kCrc32Tables[4][(c >> 24u) & 0xFFu] ^
        kCrc32Tables[3][hi & 0xFFu] ^
        kCrc32Tables[2][(hi >> 8u) & 0xFFu] ^
        kCrc32Tables[1][(hi >> 16u) & 0xFFu] ^
        kCrc32Tables[0][(hi >> 24u) & 0xFFu];
    p += 8u;
    remaining -= 8u;
  }
  while (remaining > 0u) {
    c = (c >> 8u) ^ kCrc32Tables[0][(c ^ *p++) & 0xFFu];
    --remaining;
  }
  return c ^ 0xFFFFFFFFu;
}

Policy::~Policy() { scrubVector(hmacKey); }

bool Policy::loadModelDirBaseFingerprint(const std::filesystem::path &modelRoot) {
  std::error_code ec;
  const std::filesystem::path canonRoot = std::filesystem::canonical(modelRoot, ec);
  if (ec || !std::filesystem::is_directory(canonRoot, ec)) return false;
  uint8_t *raw = nullptr;
  size_t rawLen = 0u;
  const mk_status_t st = mk_read_file_confined(
      canonRoot.string().c_str(), "mindfall_base_fingerprint.json", kMaxManifestBytes, &raw, &rawLen);
  if (st == MK_ERR_IO) {
    mk_free(raw);
    return false;
  }
  if (st != MK_OK) {
    mk_free(raw);
    throwMkError(st, "failed to load mindfall_base_fingerprint.json");
  }
  const std::span<const uint8_t> span(raw, rawLen);
  ParsedManifestFields parsed;
  try {
    parsed = parseBaseFingerprintJson(span);
  } catch (...) {
    mk_free(raw);
    throw;
  }
  mk_free(raw);
  if (!parsed.baseFpVoBasisSha256 || parsed.baseFpVoBasisSha256->empty()) {
    throw Error(ErrorKind::Security, "mindfall_base_fingerprint.json missing vo_basis_sha256");
  }
  requireValidHex64(*parsed.baseFpVoBasisSha256, "model mindfall_base_fingerprint.json vo_basis_sha256");
  if (expectedBaseFingerprint) {
    requireValidHex64(*expectedBaseFingerprint, "configured expected_base_fingerprint");
    if (!mk_ct_eq_hex32(expectedBaseFingerprint->c_str(), parsed.baseFpVoBasisSha256->c_str())) {
      throw Error(ErrorKind::Security,
                  "configured --mongrel-kv-expected-base-fingerprint disagrees with model directory mindfall_base_fingerprint.json");
    }
  } else {
    expectedBaseFingerprint = *parsed.baseFpVoBasisSha256;
  }
  if (parsed.baseFpIsOscarRvFolded) expectedIsOscarRvFolded = *parsed.baseFpIsOscarRvFolded;
  return true;
}

TargetSpec TargetSpec::boltE4b(KvFormatHint kvFmt) {
  TargetSpec t;
  t.kind = TargetKind::HybridSparseAttention;
  t.family = "Bolt-E4B";
  t.maxContextTokens = 131'072;
  t.kvFormat = kvFmt;
  t.numLayers = 24;
  t.numKvHeads = MK_BOLT_N_KV_HEADS;
  t.globalHeadDim = MK_BOLT_GLOBAL_HEAD_DIM;
  t.localHeadDim = MK_BOLT_LOCAL_HEAD_DIM;
  t.globalRopeDim = kBoltGlobalRopeDim;
  t.globalRopeBase = kBoltGlobalRopeBase;
  t.ropeStyle = MK_ROPE_PROPORTIONAL;
  t.layerKinds.resize(24, LayerKind::SlidingWindow);
  for (uint16_t lid = 0; lid < 24; ++lid) {
    if (mk_mkkv_is_global_layer(lid)) t.layerKinds[lid] = LayerKind::Global;
  }
  return t;
}

TargetSpec TargetSpec::museGlimmer(KvFormatHint kvFmt) {
  TargetSpec t;
  t.kind = TargetKind::HybridSparseAttention;
  t.family = "Muse-Glimmer-1.5-30B";
  t.maxContextTokens = 1'048'576;
  t.kvFormat = kvFmt;
  t.numLayers = 52;
  t.numKvHeads = 2;
  t.globalHeadDim = 128;
  t.localHeadDim = 128;
  t.globalRopeDim = 0;
  t.ropeStyle = MK_ROPE_NONE;
  t.layerKinds.resize(52, LayerKind::SlidingWindow);
  for (uint16_t lid = 0; lid < 52; ++lid) {
    if (lid % 4u == 3u) t.layerKinds[lid] = LayerKind::Global;
  }
  return t;
}

TargetSpec TargetSpec::qwen4_35b(KvFormatHint kvFmt, StateFormatHint stFmt) {
  TargetSpec t;
  t.kind = TargetKind::QwenHybrid;
  t.family = "Qwen4-35B-A3B";
  t.maxContextTokens = 1'048'576;
  t.kvFormat = kvFmt;
  t.stateFormat = stFmt;
  t.hidden = 2048;
  t.numLayers = 40;
  t.nQsa = 10;
  t.nGdn = 30;
  t.numKvHeads = 2;
  t.globalHeadDim = 256;
  t.idxHd = 128;
  t.idxKpool = 4;
  t.pleIndex = 1;
  t.hc = 4;
  t.gdnNk = 16;
  t.gdnNv = 32;
  t.gdnDk = 128;
  t.gdnDv = 128;
  t.gdnDconv = 4;
  t.pleConvK = 4;
  t.pleNgram = 3;
  t.pleEosToken = 248044;
  t.vocab = 248320;
  t.layerKinds.resize(40, LayerKind::Gdn);
  for (uint16_t lid = 0; lid < 40; ++lid) {
    if ((lid + 1u) % 4u == 0u) t.layerKinds[lid] = LayerKind::Qsa;
  }
  return t;
}

TargetSpec TargetSpec::qwen3_8FlashNext(KvFormatHint kvFmt, StateFormatHint stFmt) {
  TargetSpec t = qwen4_35b(kvFmt, stFmt);
  t.family = "Qwen3.8-Flash-Next";
  t.maxContextTokens = 262'144;
  t.hidden = 2560;
  t.numLayers = 48;
  t.nQsa = 12;
  t.nGdn = 36;
  t.gdnNv = 48;
  t.layerKinds.assign(48, LayerKind::Gdn);
  for (uint16_t lid = 0; lid < 48; ++lid) {
    if ((lid + 1u) % 4u == 0u) t.layerKinds[lid] = LayerKind::Qsa;
  }
  return t;
}

TargetSpec TargetSpec::fromMhspPage(const mk_mhsp_page_t &page,
                                    KvFormatHint kvFmt,
                                    StateFormatHint stFmt) {
  TargetSpec t;
  t.kind = TargetKind::QwenHybrid;
  t.family = "Qwen4-Custom";
  t.kvFormat = kvFmt;
  t.stateFormat = stFmt;
  t.maxContextTokens = std::max(page.envelope.tmax, page.envelope.n_pos);
  t.hidden = page.header.hidden;
  t.numLayers = static_cast<uint16_t>(page.header.n_layers);
  t.nQsa = page.header.n_qsa;
  t.nGdn = page.header.n_gdn;
  t.numKvHeads = static_cast<uint16_t>(page.header.n_kv_heads);
  t.globalHeadDim = static_cast<uint16_t>(page.header.head_dim);
  t.idxHd = page.header.idx_hd;
  t.idxKpool = page.header.idx_kpool;
  t.pleIndex = page.header.ple_index;
  t.hc = page.header.hc;
  t.gdnNk = page.header.gdn_nk;
  t.gdnNv = page.header.gdn_nv;
  t.gdnDk = page.header.gdn_dk;
  t.gdnDv = page.header.gdn_dv;
  t.gdnDconv = page.header.gdn_dconv;
  t.pleConvK = page.header.ple_conv_k;
  t.pleNgram = page.header.ple_ngram;
  t.vocab = page.header.vocab;
  t.layerKinds.assign(page.header.n_layers, LayerKind::Gdn);
  for (size_t i = 0; i < page.n_layer_rows; ++i) {
    const auto &row = page.layers[i].row;
    if (row.layer_type == MK_MHSP_LAYER_TYPE_QSA && row.layer_id < t.layerKinds.size()) {
      t.layerKinds[row.layer_id] = LayerKind::Qsa;
    }
  }
  return t;
}

TargetSpec TargetSpec::fromChspPage(const mk_chsp_page_t &page, KvFormatHint kvFmt) {
  TargetSpec t;
  t.kind = TargetKind::Cascade3;
  t.family = "Cascade-3";
  t.kvFormat = kvFmt;
  t.maxContextTokens = std::max(page.envelope.tmax, page.envelope.n_pos);
  t.hidden = page.header.hidden;
  t.nMamba = page.header.n_mamba;
  t.nAttn = page.header.n_attn;
  t.nHeads = page.header.n_heads;
  t.numKvHeads = static_cast<uint16_t>(page.header.n_kv_heads);
  t.globalHeadDim = static_cast<uint16_t>(page.header.head_dim);
  t.ropeDim = page.header.rope_dim;
  t.ssmConvKernel = page.header.ssm_conv_kernel;
  t.ssmInnerSize = page.header.ssm_inner_size;
  t.ssmNGroups = page.header.ssm_n_groups;
  t.ssmStateSize = page.header.ssm_state_size;
  t.ssmNHeads = page.header.ssm_n_heads;
  t.ssmHeadDim = page.header.ssm_head_dim;
  t.layerPattern.assign(reinterpret_cast<const char *>(page.header.layer_pattern),
                        page.header.layer_pattern_len);
  return t;
}

TargetSpec TargetSpec::unsupported(std::string familyName) {
  TargetSpec t;
  t.kind = TargetKind::Unsupported;
  t.family = std::move(familyName);
  return t;
}

void SparseMkkvHydration::scrub() noexcept {
  for (auto &layer : layers) {
    scrubVector(layer.kHtd);
    scrubVector(layer.vHtd);
  }
  layers.clear();
  totalTokens = 0u;
  swaSkipTokens = 0u;
  finiteValidated.value = false;
}

void Qwen4MhspHydration::scrub() noexcept {
  for (auto &q : qsaLayers) {
    scrubVector(q.kHtd);
    scrubVector(q.vHtd);
    scrubVector(q.rawIndexTail);
    scrubVector(q.pooledIndexKeys);
  }
  qsaLayers.clear();
  for (auto &g : gdnLayers) {
    scrubVector(g.convState);
    scrubVector(g.recurrentState);
  }
  gdnLayers.clear();
  scrubVector(pleConv);
  scrubVector(pleTokenHistory);
  scrubVector(lastHNextn);
  nPos = 0u;
  finiteValidated.value = false;
}

void CascadeChspHydration::scrub() noexcept {
  for (auto &m : mambaLayers) {
    scrubVector(m.convState);
    scrubVector(m.ssmState);
  }
  mambaLayers.clear();
  for (auto &a : attnLayers) {
    scrubVector(a.kHtd);
    scrubVector(a.vHtd);
  }
  attnLayers.clear();
  scrubVector(lastHidden);
  nPos = 0u;
  finiteValidated.value = false;
}

std::string escapeStandardCacheSalt(std::string_view salt) {
  if (salt.find('\0') != std::string_view::npos) {
    throw Error(ErrorKind::Security, "cache_salt must not contain NUL bytes");
  }
  constexpr std::string_view kReserved = "mongrelkv:";
  if (salt.size() >= kReserved.size()) {
    bool match = true;
    for (size_t i = 0; i < kReserved.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(salt[i])) != kReserved[i]) {
        match = false;
        break;
      }
    }
    if (match) return "standard:" + std::string(salt);
  }
  return std::string(salt);
}

IsolationToken computeIsolationToken(
    std::optional<std::string_view> tenantId,
    std::span<const std::string> pageSha256s,
    std::optional<std::string_view> systemPromptSha256,
    std::optional<std::string_view> baseFingerprintHex,
    uint32_t startPos) {
  const auto checkNoNul = [](std::string_view s, std::string_view label) {
    if (s.find('\0') != std::string_view::npos) {
      throw Error(ErrorKind::Security,
                  "isolation salt " + std::string(label) + " must not contain NUL bytes");
    }
  };
  const std::string_view tenant = tenantId.value_or("");
  checkNoNul(tenant, "tenant_id");
  const std::string_view sysRaw = systemPromptSha256.value_or("");
  checkNoNul(sysRaw, "system_prompt_sha256");
  const std::string_view bfpRaw = baseFingerprintHex.value_or("");
  checkNoNul(bfpRaw, "base_fingerprint");
  const std::string normSys = trimLowerAscii(sysRaw);
  const std::string normBfp = trimLowerAscii(bfpRaw);

  // Normative MongrelKV §5 cross-language prefix-cache isolation binary transcript.
  FastSha256Ctx ctx;
  constexpr std::string_view kDomain = "mongrelkv:salt_v1:";
  constexpr uint8_t kNul = 0u;
  ctx.update(reinterpret_cast<const uint8_t *>(kDomain.data()), kDomain.size());
  if (!tenant.empty()) {
    ctx.update(reinterpret_cast<const uint8_t *>(tenant.data()), tenant.size());
  }
  ctx.update(&kNul, 1u);
  const uint8_t lePos[4] = {
      static_cast<uint8_t>(startPos & 0xFFu),
      static_cast<uint8_t>((startPos >> 8u) & 0xFFu),
      static_cast<uint8_t>((startPos >> 16u) & 0xFFu),
      static_cast<uint8_t>((startPos >> 24u) & 0xFFu),
  };
  ctx.update(lePos, sizeof(lePos));
  ctx.update(&kNul, 1u);
  if (!normSys.empty()) {
    ctx.update(reinterpret_cast<const uint8_t *>(normSys.data()), normSys.size());
  }
  ctx.update(&kNul, 1u);
  if (!normBfp.empty()) {
    ctx.update(reinterpret_cast<const uint8_t *>(normBfp.data()), normBfp.size());
  }
  for (const std::string &sha : pageSha256s) {
    checkNoNul(sha, "page_sha256");
    const std::string normSha = trimLowerAscii(sha);
    ctx.update(&kNul, 1u);
    if (!normSha.empty()) {
      ctx.update(reinterpret_cast<const uint8_t *>(normSha.data()), normSha.size());
    }
  }

  uint8_t digest[MK_SHA256_BYTES];
  ctx.final(digest);
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_hex_encode(digest, MK_SHA256_BYTES, hex);

  IsolationToken token;
  token.isolationKey = "mongrelkv:" + std::string(hex, MK_SHA256_HEX_LEN);
  token.saltLo = readLeU64(digest);
  token.saltHi = readLeU64(digest + 8u);
  return token;
}

std::vector<float> extractMhspRawIndexTail(
    std::span<const float> ring, uint32_t nPos, uint32_t stride, uint32_t idxHd) {
  const size_t expected = MK_MHSP_INDEXER_RING_ENTRIES * size_t{idxHd};
  if (ring.size() != expected) {
    throw Error(ErrorKind::Validation, "MHSP indexer ring length does not match 64 * idx_hd");
  }
  const uint32_t effStride = std::max(stride, uint32_t{1});
  const uint32_t rem = nPos % effStride;
  std::vector<float> tail(size_t{rem} * idxHd, 0.0f);
  const uint32_t basePos = nPos - rem;
  for (uint32_t m = 0; m < rem; ++m) {
    const size_t slot = (basePos + m) & (MK_MHSP_INDEXER_RING_ENTRIES - 1u);
    std::memcpy(tail.data() + size_t{m} * idxHd,
                ring.data() + slot * idxHd,
                size_t{idxHd} * sizeof(float));
  }
  return tail;
}

std::vector<int64_t> trailingPleTokenHistory(
    std::span<const int32_t> tokHist, uint32_t ngramSize, int64_t eosTokenId) {
  const size_t contextLen = ngramSize > 0u ? size_t{ngramSize - 1u} : 0u;
  if (contextLen == 0u) return {};
  if (tokHist.size() >= contextLen) {
    std::vector<int64_t> out(contextLen);
    const size_t start = tokHist.size() - contextLen;
    for (size_t i = 0; i < contextLen; ++i) out[i] = tokHist[start + i];
    return out;
  }
  std::vector<int64_t> out(contextLen, eosTokenId);
  const size_t pad = contextLen - tokHist.size();
  for (size_t i = 0; i < tokHist.size(); ++i) out[pad + i] = tokHist[i];
  return out;
}

void narrowF32CheckedInto(std::span<const float> values, std::span<uint16_t> out, bool toFp16) {
  if (out.size() != values.size()) {
    throw Error(ErrorKind::InvalidRequest, "narrowF32CheckedInto output length mismatch");
  }
  const size_t n = values.size();
  if (n == 0u) return;

  constexpr size_t kChunkElems = 262'144u;
  const size_t nChunks = (n + kChunkElems - 1u) / kChunkElems;
  parallelFor(nChunks, [&](size_t chunkIdx) {
    const size_t start = chunkIdx * kChunkElems;
    const size_t count = std::min(kChunkElems, n - start);
    const float *src = values.data() + start;
    uint16_t *dst = out.data() + start;
    if (toFp16) {
#if !defined(__APPLE__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__))
      if (hasX86AvxF16c()) {
        if (!narrowF32ToFp16AvxF16cChunk(src, dst, count)) {
          throw Error(ErrorKind::Validation, "non-finite or out-of-range activation narrowing");
        }
        return;
      }
#endif
      for (size_t i = 0u; i < count; ++i) dst[i] = f32ToF16FiniteOrThrow(src[i]);
    } else {
      for (size_t i = 0u; i < count; ++i) dst[i] = f32ToBf16FiniteOrThrow(src[i]);
    }
  });
}

std::vector<uint16_t> narrowF32Checked(std::span<const float> values, bool toFp16) {
  std::vector<uint16_t> out(values.size());
  narrowF32CheckedInto(values, out, toFp16);
  return out;
}

void dequantizeMkkvToNarrowedHtd(
    const mk_mkkv_layer_view_t &layer,
    uint32_t srcTokens,
    uint32_t dstTotalTokens,
    uint32_t dstTokenOffset,
    uint16_t nKvHeads,
    bool toFp16,
    std::span<uint16_t> dstKHtd,
    std::span<uint16_t> dstVHtd) {
  if (dstTokenOffset > dstTotalTokens || srcTokens > dstTotalTokens - dstTokenOffset) {
    throw Error(ErrorKind::Validation, "dequantizeMkkvToNarrowedHtd token slice out of bounds");
  }
  const size_t totalElems =
      checkedByteLen({nKvHeads, dstTotalTokens, layer.head_dim}, MK_MAX_PAGE_BYTES / 2u,
                     "narrowed MKKV destination");
  if (dstKHtd.size() < totalElems || dstVHtd.size() < totalElems) {
    throw Error(ErrorKind::InvalidRequest, "dequantizeMkkvToNarrowedHtd output buffer too small");
  }
  dequantizeMkkvTensorToU16Htd(layer.k_data, layer.k_data_len, layer.k_scales_f16,
                               layer.k_scales_len, layer.quant, srcTokens, dstTotalTokens,
                               dstTokenOffset, nKvHeads, layer.head_dim, toFp16, dstKHtd.data());
  dequantizeMkkvTensorToU16Htd(layer.v_data, layer.v_data_len, layer.v_scales_f16,
                               layer.v_scales_len, layer.quant, srcTokens, dstTotalTokens,
                               dstTokenOffset, nKvHeads, layer.head_dim, toFp16, dstVHtd.data());
}

void dequantizeHybridKvToNarrowedHtd(
    std::span<const uint8_t> kBytes,
    std::span<const uint8_t> vBytes,
    uint8_t kvType,
    uint32_t nPos,
    uint32_t nKvHeads,
    uint32_t headDim,
    bool toFp16,
    std::span<uint16_t> dstKHtd,
    std::span<uint16_t> dstVHtd) {
  const size_t totalElems =
      checkedByteLen({nKvHeads, nPos, headDim}, MK_MAX_PAGE_BYTES / 2u,
                     "narrowed hybrid KV destination");
  if (dstKHtd.size() < totalElems || dstVHtd.size() < totalElems) {
    throw Error(ErrorKind::InvalidRequest,
                "dequantizeHybridKvToNarrowedHtd output buffer too small");
  }
  dequantizeHybridKvToU16Htd(kBytes.data(), kBytes.size(), kvType, nPos, nKvHeads, headDim,
                             toFp16, dstKHtd.data());
  dequantizeHybridKvToU16Htd(vBytes.data(), vBytes.size(), kvType, nPos, nKvHeads, headDim,
                             toFp16, dstVHtd.data());
}

HydratedPrefix loadAndHydrate(
    const Policy &policy,
    const TargetSpec &target,
    std::span<const PageSpec> specs,
    std::optional<std::string_view> requestSystemPromptSha256) {
  if (!policy.enabled()) {
    throw Error(ErrorKind::Disabled,
                "MongrelKV page loading is disabled; pass --enable-mongrel-kv-dir <DIR>");
  }
  if (specs.empty()) {
    throw Error(ErrorKind::InvalidRequest, "at least one MongrelKV page spec is required");
  }
  if (specs.size() > policy.maxPagesPerRequest) {
    throw Error(ErrorKind::InvalidRequest, "requested page count exceeds maxPagesPerRequest");
  }

  LoadedPageBundle first = loadBundle(policy, specs[0]);
  const mk_format_t fmt = mk_detect_format(first.blob.data(), first.blob.size());
  switch (fmt) {
  case MK_FORMAT_MKKV: {
    if (target.kind != TargetKind::HybridSparseAttention) {
      verifyBundleSecurity(policy, specs[0], first, requestSystemPromptSha256);
      const ParsedMkkvPage probe = parseMkkvDescriptors(first.blob, policy.strictBoltGeometry);
      parallelFor(probe.layers.size(), [&](size_t li) {
        const mk_mkkv_layer_view_t &lv = probe.layers[li];
        validateMkkvTensorOnly(lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len, lv.quant);
        validateMkkvTensorOnly(lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len, lv.quant);
      });
      throw Error(ErrorKind::UnsupportedArchitecture,
                  "MKKV pages are unsupported on Splash target family " + target.family);
    }
    std::vector<LoadedPageBundle> bundles;
    bundles.reserve(specs.size());
    bundles.push_back(std::move(first));
    for (size_t i = 1; i < specs.size(); ++i) {
      LoadedPageBundle next = loadBundle(policy, specs[i]);
      if (mk_detect_format(next.blob.data(), next.blob.size()) != MK_FORMAT_MKKV) {
        throw Error(ErrorKind::InvalidRequest, "cannot mix non-MKKV pages inside mongrel_kv_pages");
      }
      bundles.push_back(std::move(next));
    }
    return hydrateMkkv(policy, target, specs, bundles, requestSystemPromptSha256);
  }
  case MK_FORMAT_MHSP: {
    if (target.kind != TargetKind::QwenHybrid) {
      verifyBundleSecurity(policy, specs[0], first, requestSystemPromptSha256);
      const ParsedMhspLayout probe = parseMhspLayout(first.blob);
      validateMhspPayloadsParallel(probe);
      verifyHybridManifestAndEnvelope(policy, specs[0], first, probe.envelope);
      throw Error(ErrorKind::UnsupportedArchitecture,
                  "MHSP Qwen4 hybrid-state pages are unsupported on Splash target family " + target.family);
    }
    if (specs.size() > 1u) {
      throw Error(ErrorKind::InvalidRequest,
                  "MHSP pages cannot be composed in multi-page mongrel_kv_pages");
    }
    if (specs[0].posOffset && *specs[0].posOffset != 0u) {
      throw Error(ErrorKind::Validation, "MHSP pages require pos_offset == 0");
    }
    return hydrateMhsp(policy, target, specs[0], first, requestSystemPromptSha256);
  }
  case MK_FORMAT_CHSP: {
    if (target.kind != TargetKind::Cascade3) {
      verifyBundleSecurity(policy, specs[0], first, requestSystemPromptSha256);
      const ParsedChspLayout probe = parseChspLayout(first.blob);
      validateChspPayloadsParallel(probe);
      verifyHybridManifestAndEnvelope(policy, specs[0], first, probe.envelope);
      throw Error(ErrorKind::UnsupportedArchitecture,
                  "CHSP Cascade 3 pages are unsupported on Splash target family " + target.family);
    }
    if (specs.size() > 1u) {
      throw Error(ErrorKind::InvalidRequest,
                  "CHSP pages cannot be composed in multi-page mongrel_kv_pages");
    }
    if (specs[0].posOffset && *specs[0].posOffset != 0u) {
      throw Error(ErrorKind::Validation, "CHSP pages require pos_offset == 0");
    }
    return hydrateChsp(policy, target, specs[0], first, requestSystemPromptSha256);
  }
  default:
    throw Error(ErrorKind::Validation, "unrecognized MongrelKV binary page magic");
  }
}

} // namespace splash::mongrelkv
