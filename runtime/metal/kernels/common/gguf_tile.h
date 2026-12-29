#pragma once
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/clamped_square.h"

// What the GGUF tiles of a projection (ops::Linear) do to a finished fp32 sum.
enum GgufEpilogue : ushort { EpNone, EpResidual, EpUpWithGate, EpHyperLow, EpClampedSquare };

// EpUpWithGate: aux holds the gate. EpHyperLow: a hyper-connection mix's low step, as hyper_connection_low computes it.
template <GgufEpilogue Ep, class Out = bfloat> inline Out gguf_epilogue(float v, device const bfloat *aux, ulong at) {
  if constexpr (Ep == EpResidual) v += float(aux[at]);
  if constexpr (Ep == EpUpWithGate) v = float(bfloat(v)) * splash_silu(float(aux[at]));
  if constexpr (Ep == EpHyperLow) v = splash_silu(float(bfloat(v)) / float(HYPER_CONNECTION_MAXIMUM_STREAMS));
  if constexpr (Ep == EpClampedSquare) v = ClampedSquare::value(v);
  return Out(v);
}
// `output` holds fp32 rows instead of bf16 ones when `epilogue` is GGUF_DECODE_FLOAT32.
inline void gguf_decode_store(device bfloat *output, float v, device const bfloat *aux, ulong at, uint epilogue) {
  if (epilogue == GGUF_DECODE_FLOAT32) reinterpret_cast<device float *>(output)[at] = v;
  else if (epilogue == GGUF_DECODE_RESIDUAL) output[at] = gguf_epilogue<EpResidual>(v, aux, at);
  else if (epilogue == GGUF_DECODE_UP_WITH_GATE) output[at] = gguf_epilogue<EpUpWithGate>(v, aux, at);
  else if (epilogue == GGUF_DECODE_CLAMPED_SQUARE) output[at] = gguf_epilogue<EpClampedSquare>(v, aux, at);
  else output[at] = gguf_epilogue<EpNone>(v, aux, at);
}

// The same sums as hyper_connection_mix, which builds with fast math, so reassociation is turned back on here.
template <class T> inline T hyper_mix_accum(T sum, T normalized_value, T gate) {
#pragma clang fp reassociate(on)
  return sum + normalized_value * splash_sigmoid(gate);
}
template <class T> inline auto hyper_mix_finish(T sum) {
#pragma clang fp reassociate(on)
  sum = sum / float(HYPER_CONNECTION_MAXIMUM_STREAMS);
  if constexpr (is_same_v<T, float>) return bfloat(sum);
  else return bfloat4(sum);
}
