#pragma once
// The attention in int8, a tile of keys at a time: over all keys
// (kernels/diffusion/attention_int8.metal) or some (sparse_attention.metal).
//
// A probability is its share of the row's greatest so far, as a code of up to
// 254, and codes and sums stay integers: where a tile of keys raises the
// greatest, those so far are scaled down to it. A lane cuts its shares of a
// row from their running total, so that what one code leaves off counts in the
// next, and the many small shares of a row that attends widely count by their
// sum instead of vanishing. A sum counts the values' zero once for every
// share, which the shares' total takes off again. Only then must it lie within
// an int, for which the codes of very many keys end below 254 (greatestShare in
// diffusion/Attention.hpp).
#include "metal/kernels/diffusion/tiles.h"

// Which of a lane's two rows holds an element, in runs of four.
inline ushort diffusion_int8_row(ushort i, ushort held) { return diffusion_lane_row(i, held, false); }

// Of the lane's two rows: the greatest exponent so far, what the lane's last code
// left off, and the total of its codes since the greatest last rose. The row's total
// before that is scaled down with the sums, which are rid of their zeros there.
struct DiffusionInt8Rows {
  float2 greatest, left = 0.5f, scaled_total = 0.0f;
  int2 total = 0;

  // Takes the greatest exponents of a tile's keys, or of those before it. Where one
  // rises, `planes` calls what it is given on each of the lane's sums.
  template <class Planes> void raise(float2 exponent, Planes planes) {
    if (!any(exponent > greatest)) return;
    const float2 change = exp2(greatest - exponent);
    const int2 counted = row_sum(total);
    greatest = exponent;
    scaled_total = (scaled_total + float2(counted)) * change;
    total = 0;
    planes([&](thread DiffusionSums &sums) {
#pragma unroll
      for (ushort i = 0; i < kDiffusionSums; ++i) {
        const ushort r = diffusion_int8_row(i, kDiffusionSums);
        sums[i] = int(rint(float(sums[i] - DIFFUSION_ATTENTION_ZERO * counted[r]) * change[r]));
      }
    });
  }

  // Cuts the codes of a tile's keys, of the `share` that each has of its row, and
  // returns their totals. These are ushort: in int the kernel took 7% longer.
  template <class Share> ushort2 cut(thread DiffusionShares &codes, Share share) {
    float2 running = left;
    ushort2 reached = 0;
#pragma unroll
    for (ushort i = 0; i < kDiffusionScores; ++i) {
      const ushort r = diffusion_int8_row(i, kDiffusionScores);
      running[r] += share(i, r);
      const ushort whole = ushort(running[r]);
      codes[i] = uchar(whole - reached[r]);
      reached[r] = whole;
    }
    left = running - float2(reached);
    return reached;
  }

  // Once all tiles are through: the totals of the rows' shares, and the zeros in
  // their sums.
  float2 totals(thread int2 &zeros) const {
    const int2 codes = row_sum(total);
    zeros = DIFFUSION_ATTENTION_ZERO * codes;
    return scaled_total + float2(codes);
  }
};
