#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/state_codec.h"

// The cached form of a GDN state's recurrent layers (ops::StateCodec,
// common/state_codec.h's arithmetic): one thread per
// SPLASH_STATE_CODEC_THREAD_VALUES consecutive values of a value row, two
// threads per block of SPLASH_STATE_CODEC_BLOCK, which any even threadgroup
// width keeps neighbours in one simdgroup.

constant constexpr uint kValues = SPLASH_STATE_CODEC_THREAD_VALUES;
static_assert(SPLASH_STATE_CODEC_BLOCK == 2 * SPLASH_STATE_CODEC_THREAD_VALUES,
              "a block is the values of two neighbouring threads");
static_assert(kValues == 16u, "a thread's codes are one uint4 (four char4)");

// Four consecutive State values, loaded as vec<State, 4> when naturally aligned
// and falling back cleanly to scalar or byte-wise loads on arbitrary strides.
template <class State>
inline float4 state_load4(device const uchar *bytes) {
  const ulong addr = reinterpret_cast<ulong>(bytes);
  if ((addr & (4ul * sizeof(State) - 1ul)) == 0ul)
    return float4(*reinterpret_cast<device const vec<State, 4> *>(bytes));
  if ((addr & (sizeof(State) - 1ul)) == 0ul) {
    device const State *in = reinterpret_cast<device const State *>(bytes);
    return float4(float(in[0]), float(in[1]), float(in[2]), float(in[3]));
  }
  float4 out;
#pragma unroll
  for (uint i = 0; i < 4; ++i) {
    device const uchar *at = bytes + i * sizeof(State);
    if constexpr (sizeof(State) == 4) {
      const uint bits = uint(at[0]) | (uint(at[1]) << 8) | (uint(at[2]) << 16) | (uint(at[3]) << 24);
      out[i] = as_type<float>(bits);
    } else {
      const ushort bits = ushort(at[0]) | (ushort(at[1]) << 8);
      out[i] = float(as_type<bfloat>(bits));
    }
  }
  return out;
}

template <class State>
inline void state_store4(device uchar *bytes, float4 v) {
  const ulong addr = reinterpret_cast<ulong>(bytes);
  if ((addr & (4ul * sizeof(State) - 1ul)) == 0ul) {
    *reinterpret_cast<device vec<State, 4> *>(bytes) = vec<State, 4>(v);
    return;
  }
  if ((addr & (sizeof(State) - 1ul)) == 0ul) {
    device State *out = reinterpret_cast<device State *>(bytes);
#pragma unroll
    for (uint i = 0; i < 4; ++i)
      out[i] = State(v[i]);
    return;
  }
#pragma unroll
  for (uint i = 0; i < 4; ++i) {
    device uchar *at = bytes + i * sizeof(State);
    if constexpr (sizeof(State) == 4) {
      const uint bits = as_type<uint>(float(v[i]));
      at[0] = uchar(bits & 0xFFu);
      at[1] = uchar((bits >> 8) & 0xFFu);
      at[2] = uchar((bits >> 16) & 0xFFu);
      at[3] = uchar(bits >> 24);
    } else {
      const ushort bits = as_type<ushort>(bfloat(v[i]));
      at[0] = uchar(bits & 0xFFu);
      at[1] = uchar(bits >> 8);
    }
  }
}

inline bfloat state_load_scale(device const char *layerCodes, ulong offset, uint pair) {
  device const uchar *at = reinterpret_cast<device const uchar *>(layerCodes) + offset + ulong(pair) * 2;
  if ((reinterpret_cast<ulong>(at) & 1ul) == 0ul)
    return *reinterpret_cast<device const bfloat *>(at);
  return as_type<bfloat>(ushort(at[0] | (ushort(at[1]) << 8)));
}

inline void state_store_scale(device char *layerCodes, ulong offset, uint pair, bfloat scale) {
  device uchar *at = reinterpret_cast<device uchar *>(layerCodes) + offset + ulong(pair) * 2;
  if ((reinterpret_cast<ulong>(at) & 1ul) == 0ul) {
    *reinterpret_cast<device bfloat *>(at) = scale;
    return;
  }
  const ushort bits = as_type<ushort>(scale);
  at[0] = uchar(bits & 0xFFu);
  at[1] = uchar(bits >> 8);
}

// Four consecutive values' codes, read as a `State` cell stores them.
template <class State>
inline char4 state_code4(device const uchar *valueBytes, float wide) {
  const float4 four = state_load4<State>(valueBytes);
  return char4(state_code(four.x, wide), state_code(four.y, wide), state_code(four.z, wide),
               state_code(four.w, wide));
}

template <class State>
__attribute__((noinline)) inline void state_quantize_unaligned(
    device const uchar *valueBytes, device char *layerCodes, device char *threadCodes,
    constant StateCodecParams &p, uint index) {
  uint amax = 0;
  for (uint i = 0; i < kValues; i += 4) {
    const float4 four = state_load4<State>(valueBytes + i * sizeof(State));
    amax = max(amax, max(max(state_codec_magnitude(four.x), state_codec_magnitude(four.y)),
                         max(state_codec_magnitude(four.z), state_codec_magnitude(four.w))));
  }
  amax = max(amax, simd_shuffle_xor(amax, 1));
  const bfloat scale = state_codec_scale(amax);
  const ushort scaleBits = as_type<ushort>(scale);
  const float wide = float(scale);
  char4 c0 = char4(0), c1 = char4(0), c2 = char4(0), c3 = char4(0);
  // Check finite non-zero scale in integer bits so fast-math cannot miscompile NaN comparisons.
  if (scaleBits != 0u && scaleBits < 0x7f80u) {
    c0 = state_code4<State>(valueBytes, wide);
    c1 = state_code4<State>(valueBytes + 4 * sizeof(State), wide);
    c2 = state_code4<State>(valueBytes + 8 * sizeof(State), wide);
    c3 = state_code4<State>(valueBytes + 12 * sizeof(State), wide);
  }
  const ulong layerAlign = reinterpret_cast<ulong>(layerCodes);
  if ((layerAlign & 3ul) == 0ul) {
    device char4 *out = reinterpret_cast<device char4 *>(threadCodes);
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
  } else {
    const char4 cs[4] = {c0, c1, c2, c3};
#pragma unroll
    for (uint g = 0; g < 4; ++g)
#pragma unroll
      for (uint j = 0; j < 4; ++j)
        threadCodes[g * 4 + j] = cs[g][j];
  }
  if ((index & 1) == 0)
    state_store_scale(layerCodes, p.scales_offset, index / 2, scale);
}

template <class State>
__attribute__((noinline)) inline void state_dequantize_unaligned(
    device const char *layerCodes, device const char *threadCodes, device uchar *valueBytes,
    constant StateCodecParams &p, uint index) {
  const float scale = float(state_load_scale(layerCodes, p.scales_offset, index / 2));
  char4 c0, c1, c2, c3;
  const ulong layerAlign = reinterpret_cast<ulong>(layerCodes);
  if ((layerAlign & 3ul) == 0ul) {
    device const char4 *in = reinterpret_cast<device const char4 *>(threadCodes);
    c0 = in[0];
    c1 = in[1];
    c2 = in[2];
    c3 = in[3];
  } else {
    c0 = char4(threadCodes[0], threadCodes[1], threadCodes[2], threadCodes[3]);
    c1 = char4(threadCodes[4], threadCodes[5], threadCodes[6], threadCodes[7]);
    c2 = char4(threadCodes[8], threadCodes[9], threadCodes[10], threadCodes[11]);
    c3 = char4(threadCodes[12], threadCodes[13], threadCodes[14], threadCodes[15]);
  }
  state_store4<State>(valueBytes, float4(c0) * scale);
  state_store4<State>(valueBytes + 4 * sizeof(State), float4(c1) * scale);
  state_store4<State>(valueBytes + 8 * sizeof(State), float4(c2) * scale);
  state_store4<State>(valueBytes + 12 * sizeof(State), float4(c3) * scale);
}

template <class State>
inline void state_quantize_thread(device const uchar *state, device char *codes, constant StateCodecParams &p,
                                  uint index, uint layer) {
  // Both threads of a block are in or out together: threads_per_layer is
  // even and the pairs start at even threads.
  if (index >= p.threads_per_layer)
    return;
  device const uchar *layerState = state + ulong(layer) * p.state_layer_bytes;
  device const uchar *valueBytes = layerState + ulong(index) * kValues * sizeof(State);
  device char *layerCodes = codes + ulong(layer) * p.codes_layer_bytes;
  device char *threadCodes = layerCodes + ulong(index) * kValues;
  const bool aligned = ((reinterpret_cast<ulong>(layerState) & (4ul * sizeof(State) - 1ul)) == 0ul) &&
                       ((reinterpret_cast<ulong>(layerCodes) & 15ul) == 0ul) && ((p.scales_offset & 1ul) == 0ul);
  if (!aligned) {
    state_quantize_unaligned<State>(valueBytes, layerCodes, threadCodes, p, index);
    return;
  }
  // The block's scale from one pass over the values and their codes from a
  // second: Apple11's compiler (macOS 27.0) crashed in register allocation
  // when the thread held its values in an array across the shuffle.
  device const State *values = reinterpret_cast<device const State *>(valueBytes);
  uint amax = 0;
  for (uint i = 0; i < kValues; i += 4) {
    const float4 four = float4(*reinterpret_cast<device const vec<State, 4> *>(values + i));
    amax = max(amax, max(max(state_codec_magnitude(four.x), state_codec_magnitude(four.y)),
                         max(state_codec_magnitude(four.z), state_codec_magnitude(four.w))));
  }
  amax = max(amax, simd_shuffle_xor(amax, 1));
  const bfloat scale = state_codec_scale(amax);
  const float wide = float(scale);
  char4 c[4];
  for (uint i = 0; i < 4; ++i) {
    const float4 four = float4(*reinterpret_cast<device const vec<State, 4> *>(values + i * 4));
    c[i] = char4(state_code(four.x, wide), state_code(four.y, wide), state_code(four.z, wide),
                 state_code(four.w, wide));
  }
  *reinterpret_cast<device uint4 *>(threadCodes) =
      uint4(as_type<uint>(c[0]), as_type<uint>(c[1]), as_type<uint>(c[2]), as_type<uint>(c[3]));
  if ((index & 1) == 0)
    reinterpret_cast<device bfloat *>(layerCodes + p.scales_offset)[index / 2] = scale;
}

template <class State>
inline void state_dequantize_thread(device const char *codes, device uchar *state, constant StateCodecParams &p,
                                    uint index, uint layer) {
  if (index >= p.threads_per_layer)
    return;
  device const char *layerCodes = codes + ulong(layer) * p.codes_layer_bytes;
  device const char *threadCodes = layerCodes + ulong(index) * kValues;
  device uchar *layerState = state + ulong(layer) * p.state_layer_bytes;
  device uchar *valueBytes = layerState + ulong(index) * kValues * sizeof(State);
  const bool aligned = ((reinterpret_cast<ulong>(layerState) & (4ul * sizeof(State) - 1ul)) == 0ul) &&
                       ((reinterpret_cast<ulong>(layerCodes) & 15ul) == 0ul) && ((p.scales_offset & 1ul) == 0ul);
  if (!aligned) {
    state_dequantize_unaligned<State>(layerCodes, threadCodes, valueBytes, p, index);
    return;
  }
  const float scale = float(reinterpret_cast<device const bfloat *>(layerCodes + p.scales_offset)[index / 2]);
  const uint4 packed = *reinterpret_cast<device const uint4 *>(threadCodes);
  device State *values = reinterpret_cast<device State *>(valueBytes);
  *reinterpret_cast<device vec<State, 4> *>(values + 0) = vec<State, 4>(float4(as_type<char4>(packed.x)) * scale);
  *reinterpret_cast<device vec<State, 4> *>(values + 4) = vec<State, 4>(float4(as_type<char4>(packed.y)) * scale);
  *reinterpret_cast<device vec<State, 4> *>(values + 8) = vec<State, 4>(float4(as_type<char4>(packed.z)) * scale);
  *reinterpret_cast<device vec<State, 4> *>(values + 12) = vec<State, 4>(float4(as_type<char4>(packed.w)) * scale);
}

// A cached state that keeps the running format (ops::StateCodec::addCopy):
// each layer's state bytes as they are, 16 a thread.
kernel void state_copy(device const uchar *from [[buffer(0)]], device uchar *to [[buffer(1)]],
                       constant StateCodecParams &p [[buffer(2)]], uint2 position [[thread_position_in_grid]]) {
  if (position.x >= p.threads_per_layer)
    return;
  const ulong offset = ulong(position.x) * 16;
  device const uchar *src = from + ulong(position.y) * p.state_layer_bytes + offset;
  device uchar *dst = to + ulong(position.y) * p.codes_layer_bytes + offset;
  const ulong align = reinterpret_cast<ulong>(src) | reinterpret_cast<ulong>(dst);
  if ((align & 15ul) == 0ul) {
    *reinterpret_cast<device uint4 *>(dst) = *reinterpret_cast<device const uint4 *>(src);
  } else if ((align & 3ul) == 0ul) {
    device const uint *src4 = reinterpret_cast<device const uint *>(src);
    device uint *dst4 = reinterpret_cast<device uint *>(dst);
#pragma unroll
    for (uint i = 0; i < 4; ++i)
      dst4[i] = src4[i];
  } else {
#pragma unroll
    for (uint i = 0; i < 16; ++i)
      dst[i] = src[i];
  }
}

#define STATE_CODEC_KERNELS(Suffix, State)                                                           \
  kernel void state_quantize##Suffix(device const uchar *state [[buffer(0)]],                        \
                                     device char *codes [[buffer(1)]],                               \
                                     constant StateCodecParams &p [[buffer(2)]],                     \
                                     uint2 position [[thread_position_in_grid]]) {                   \
    state_quantize_thread<State>(state, codes, p, position.x, position.y);                           \
  }                                                                                                  \
  kernel void state_dequantize##Suffix(device const char *codes [[buffer(0)]],                       \
                                       device uchar *state [[buffer(1)]],                            \
                                       constant StateCodecParams &p [[buffer(2)]],                   \
                                       uint2 position [[thread_position_in_grid]]) {                 \
    state_dequantize_thread<State>(codes, state, p, position.x, position.y);                         \
  }

// The running state in fp32 and, as Name_bf16_state, in bf16 (GdnStateFormat).
STATE_CODEC_KERNELS(, float)
STATE_CODEC_KERNELS(_bf16_state, bfloat)
#undef STATE_CODEC_KERNELS
