#pragma once

#include "metal/abi/ShortConvolution.h"
#include "metal/kernels/common/verify_tree.h"

#include <metal_stdlib>

// Where a verify block's row at `depth` of its path `path` (SplashTreeRow)
// reads its input k rows back: its ancestor's place among the lane's rows,
// or, past the lane's first row, a negative place t, the row
// SHORT_CONVOLUTION_STATE_ROWS + t of the lane's state.
__attribute__((always_inline)) inline int short_convolution_back(uint path, int depth, int k) {
  return depth >= k ? int(splash_path_row(path, uint(depth - k))) : depth - k;
}

// The static taps of a thread's channels, by lag: lag k's weigh the inputs k
// rows back. Lags float4 holds channels [c, c + 4), as short_convolution's
// kernels and the mixes that convolve (block_residual_mix_convolved) take
// them, float channel c alone, as moe_combine_convolution does.
template <class Lags>
struct ShortConvolutionTaps {
  Lags lag0, lag1, lag2, lag3;
  ShortConvolutionTaps(device const float *taps, uint c) {
    static_assert(SHORT_CONVOLUTION_TAPS == 4, "a channel's taps are a float4");
    if constexpr (is_same_v<Lags, float4>) {
      device const float4 *channel = reinterpret_cast<device const float4 *>(taps + ulong(c) * SHORT_CONVOLUTION_TAPS);
      const float4 c0 = channel[0], c1 = channel[1], c2 = channel[2], c3 = channel[3];
      lag0 = float4(c0.w, c1.w, c2.w, c3.w);
      lag1 = float4(c0.z, c1.z, c2.z, c3.z);
      lag2 = float4(c0.y, c1.y, c2.y, c3.y);
      lag3 = float4(c0.x, c1.x, c2.x, c3.x);
    } else {
      device const float *channel = taps + ulong(c) * SHORT_CONVOLUTION_TAPS;
      lag0 = channel[3];
      lag1 = channel[2];
      lag2 = channel[1];
      lag3 = channel[0];
    }
  }
};

// bf16(y) of a thread's channels (metal/abi/ShortConvolution.h), a Lags of
// them, from their inputs (Inputs, bf16 of as many) of the row (`own`) and of
// the three rows back and the row's dynamic taps of their head by lag, zeros
// without: the one form every kernel that convolves runs, so that a channel's
// bits are the same whichever runs it. Its sums keep their order
// (reassociate(off)) and each tap's product and sum are one fma; with
// contraction on the compiler took the rounding to bf16 and back for nothing
// and left y as it was.
template <class Lags, class Inputs>
__attribute__((always_inline)) inline Lags short_convolution_y(ShortConvolutionTaps<Lags> taps, float4 dynamic,
                                                               Inputs own, Inputs back1, Inputs back2, Inputs back3,
                                                               float divisor) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  Lags sum = fma(taps.lag0 + dynamic.x, Lags(own), Lags(0.0f));
  sum = fma(taps.lag1 + dynamic.y, Lags(back1), sum);
  sum = fma(taps.lag2 + dynamic.z, Lags(back2), sum);
  sum = fma(taps.lag3 + dynamic.w, Lags(back3), sum);
  return Lags(Inputs((sum + Lags(own)) / divisor));
}
