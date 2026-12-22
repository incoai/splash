#pragma once
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "metal/kernels/common/activation.h"

// What the GGUF tiles of a projection (ops::Linear) do to a finished fp32 sum. A vision image's instances of the
// prefill tile (ops::DenseLinear) take the epilogues of dense_epilogue.h.
enum GgufEpilogue : ushort { EpNone, EpResidual, EpUpWithGate, EpHyperLow };

// The output of sum v at element `at`: v, v plus the residual aux[at], the bf16-rounded up value v times silu of the
// gate aux[at], or silu of the bf16-rounded v over the streams, a hyper-connection mix's low step as
// hyper_connection_low computes it from the bf16 row, as the destination's type Out: bf16, or fp32 (the plain
// epilogue's logits).
template <GgufEpilogue Ep, class Out = bfloat> inline Out gguf_epilogue(float v, device const bfloat *aux, ulong at) {
  if constexpr (Ep == EpResidual) v += float(aux[at]);
  if constexpr (Ep == EpUpWithGate) v = float(bfloat(v)) * splash_silu(float(aux[at]));
  if constexpr (Ep == EpHyperLow) v = splash_silu(float(bfloat(v)) / float(HYPER_CONNECTION_MAXIMUM_STREAMS));
  return Out(v);
}
// Stores sum v at element `at` of a decode dispatch's destination with the epilogue its pipeline's constant names
// (GGUF_CONSTANT_DECODE_EPILOGUE): bf16 rows, or fp32 ones behind the same pointer (the logits,
// ops::Projection::destination).
inline void gguf_decode_store(device bfloat *output, float v, device const bfloat *aux, ulong at, uint epilogue) {
  if (epilogue == GGUF_DECODE_FLOAT32) reinterpret_cast<device float *>(output)[at] = v;
  else if (epilogue == GGUF_DECODE_RESIDUAL) output[at] = gguf_epilogue<EpResidual>(v, aux, at);
  else if (epilogue == GGUF_DECODE_UP_WITH_GATE) output[at] = gguf_epilogue<EpUpWithGate>(v, aux, at);
  else output[at] = gguf_epilogue<EpNone>(v, aux, at);
}

// A hyper-connection mix as an up projection's epilogue (ops::LinearEpilogue::HyperMix): the running sum over the
// streams of normalized * sigmoid(the bf16 gate), and its mean, as hyper_connection_mix computes them under Metal's
// default fast math, which the GGUF tiles otherwise turn off (reassociate(off)).
inline float hyper_mix_accum(float sum, float normalized_value, float gate) {
#pragma clang fp reassociate(on)
  return sum + normalized_value * splash_sigmoid(gate);
}
inline bfloat hyper_mix_finish(float sum) {
#pragma clang fp reassociate(on)
  return bfloat(sum / float(HYPER_CONNECTION_MAXIMUM_STREAMS));
}
