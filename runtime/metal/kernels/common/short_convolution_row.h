#pragma once

#include "metal/abi/ShortConvolution.h"
#include "metal/kernels/common/verify_tree.h"

#include <metal_stdlib>

// A row's output of the short convolution (metal/abi/ShortConvolution.h) at
// channel c, as moe_combine_convolution writes it: its static taps (and with
// p.heads the row's head's dynamic taps, `dynamic`) times its inputs k rows
// back, a verify block's (p.tree) along its path (`path`, `depth`), each read
// by `at` (a row's input by its place in the sequence, before its first row
// its state's), plus its own input `own`, over the divisor, rounded to bf16,
// then onto the residual where p.residual adds one, into the row's output
// (`packed`, its place in the command's rows). Its sums keep their order
// (reassociate(off)) and each tap's product and sum are one fma, which the
// compiler would otherwise contract or not by the kernel around it, so that it
// writes the bits of short_convolution's, which takes four channels at a time
// (short_convolution_quad).
template <class Out, class Residual, class At>
inline void short_convolution_output(At at, device const float *taps, device const bfloat *dynamic,
                                     device const Residual *residual, device Out *output,
                                     constant ShortConvolutionParams &p, uint c, uint packed, uint path, int depth,
                                     bfloat own) {
#pragma clang fp reassociate(off)
  constexpr uint kTaps = SHORT_CONVOLUTION_TAPS;
  float sum = 0.0f;
  // Lag k's static tap is column kTaps - 1 - k of the channel's (the stored
  // order), its dynamic tap the head's k.
  for (uint k = 0; k < kTaps; ++k) {
    const int back = depth - int(k);
    const float weight = taps[ulong(c) * kTaps + (kTaps - 1 - k)] + (p.heads ? float(dynamic[k]) : 0.0f);
    sum = fma(weight, float(at(back >= 0 && p.tree ? int(splash_path_row(path, uint(back))) : back)), sum);
  }
  const float y = float(bfloat((sum + float(own)) / p.divisor));
  const ulong i = ulong(packed) * p.channels + c;
  output[i] = Out((p.residual ? float(residual[i]) : 0.0f) + y);
}

// The static taps of channels [c, c + 4), by lag: lag k's weigh the inputs k
// rows back.
struct ShortConvolutionTaps {
  float4 lag0, lag1, lag2, lag3;
  ShortConvolutionTaps(device const float *taps, uint c) {
    static_assert(SHORT_CONVOLUTION_TAPS == 4, "a channel's taps are a float4");
    device const float4 *channel = reinterpret_cast<device const float4 *>(taps + ulong(c) * SHORT_CONVOLUTION_TAPS);
    const float4 c0 = channel[0], c1 = channel[1], c2 = channel[2], c3 = channel[3];
    lag0 = float4(c0.w, c1.w, c2.w, c3.w);
    lag1 = float4(c0.z, c1.z, c2.z, c3.z);
    lag2 = float4(c0.y, c1.y, c2.y, c3.y);
    lag3 = float4(c0.x, c1.x, c2.x, c3.x);
  }
};

// short_convolution_output's bf16(y) of four channels, the bits of each
// channel's own, as short_convolution's kernels and the mixes that convolve
// (block_residual_mix_convolved) take it: from their inputs of the row (`own`)
// and of the three rows back, and the row's dynamic taps of their head by lag,
// zeros without. With contraction on the compiler took the rounding to bf16
// and back for nothing and left y as it was.
__attribute__((always_inline)) inline float4 short_convolution_quad(ShortConvolutionTaps taps, float4 dynamic,
                                                                    bfloat4 own, bfloat4 back1, bfloat4 back2,
                                                                    bfloat4 back3, float divisor) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  float4 sum = fma(taps.lag0 + dynamic.x, float4(own), float4(0.0f));
  sum = fma(taps.lag1 + dynamic.y, float4(back1), sum);
  sum = fma(taps.lag2 + dynamic.z, float4(back2), sum);
  sum = fma(taps.lag3 + dynamic.w, float4(back3), sum);
  return float4(bfloat4((sum + float4(own)) / divisor));
}
