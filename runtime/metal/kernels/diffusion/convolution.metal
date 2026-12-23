// The convolutions of the codecs that are made of them and what goes with them
// (metal/abi/Diffusion.h), over images [image][row][column][channel], fp32 or
// with kHalves fp16, and the sums {value, square} [image][row tile]
// [channel / 4] of their channels, in fours:
//   diffusion_image_statistics       what normalizes an image's groups of
//                                    channels, by its sums
//   diffusion_image_sums             the sums of an image, fp32, that no
//                                    convolution made as it is
//   diffusion_image_points           the points of an image as it is, or with
//                                    its groups normalized
//   diffusion_image_points_by_pixel  or its pixels
//   diffusion_convolution_128, _144  points through 1 or 3 taps over time,
//                                    down and across, to an image, in tiles of
//                                    so many outputs
//   diffusion_convolution_summed     and, in tiles of 128, to its sums
//   diffusion_image_shortcut         an image resampled, for a convolution to
//                                    be added to, or added to one itself
#include "metal/kernels/diffusion/tiles.h"
#include "metal/kernels/diffusion/load_four.h"

constant uint kGroups [[function_constant(DIFFUSION_IMAGE_CONSTANT_GROUPS)]];
constant uint kAdds [[function_constant(DIFFUSION_IMAGE_CONSTANT_ADDS)]];
constant uint kResampling [[function_constant(DIFFUSION_IMAGE_CONSTANT_RESAMPLING)]];
constant uint kZeroEdge [[function_constant(DIFFUSION_IMAGE_CONSTANT_ZERO_EDGE)]];
constant uint kHalves [[function_constant(DIFFUSION_IMAGE_CONSTANT_HALVES)]];
constant bool kStrides = kResampling == DIFFUSION_IMAGE_HALVED, kDoubles = kResampling == DIFFUSION_IMAGE_DOUBLED;

// Four values of an image from value `at` on, and their storing.
inline float4 loaded(device const float *image, ulong at) {
  return kHalves ? float4(load4(reinterpret_cast<device const half *>(image) + at)) / DIFFUSION_IMAGE_SCALE
                 : load4(image + at);
}
inline void store(device float *image, ulong at, float4 value) {
  if (kHalves)
    *reinterpret_cast<device packed_half4 *>(reinterpret_cast<device half *>(image) + at) =
        half4(value * DIFFUSION_IMAGE_SCALE);
  else
    *reinterpret_cast<device packed_float4 *>(image + at) = value;
}

// Grid {channels / 128, row tiles}, a lane four channels: the sums of one image
// whose lines follow one another, a simdgroup every fourth place.
kernel void diffusion_image_sums(device const float *image [[buffer(0)]],
                                 device float2 *sums [[buffer(1)]],
                                 constant DiffusionImageParams &p [[buffer(2)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                 ushort simdgroups [[simdgroups_per_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 shared[8][32];
  const uint channel = (group.x * 32 + lane) * 4, first = group.y * DIFFUSION_IMAGE_SUM_PLACES;
  float2 sum = 0.0f;
  for (uint place = first + simdgroup; place < min(first + DIFFUSION_IMAGE_SUM_PLACES, p.height * p.width);
       place += simdgroups) {
    const float4 value = load4(image + ulong(place) * p.channels + channel);
    sum += float2(dot(value, 1.0f), dot(value, value));
  }
  shared[simdgroup][lane] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simdgroup) return;
  for (ushort s = 1; s < simdgroups; ++s) sum += shared[s][lane];
  sums[ulong(group.y) * (p.channels / 4) + channel / 4] = sum;
}

// Grid {images}, a lane a group of channels: {mean, 1 / deviation} [image]
// [group]. A group's mean is within a few deviations of 0, so that its
// variance is not lost in the sums' rounding.
kernel void diffusion_image_statistics(device const float2 *sums [[buffer(0)]],
                                       device float2 *statistics [[buffer(1)]],
                                       constant DiffusionImageParams &p [[buffer(2)]],
                                       uint image [[threadgroup_position_in_grid]],
                                       ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                       ushort simdgroups [[simdgroups_per_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 shared[8][DIFFUSION_IMAGE_GROUPS];
  const uint row = p.channels / 4, fours = row / DIFFUSION_IMAGE_GROUPS;
  sums += (ulong(image) * p.row_tiles + simdgroup) * row + lane * fours;
  float2 sum = 0.0f;
  for (uint tile = simdgroup; tile < p.row_tiles; tile += simdgroups, sums += simdgroups * row)
    for (uint i = 0; i < fours; ++i) sum += sums[i];
  shared[simdgroup][lane] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simdgroup) return;
  for (ushort s = 1; s < simdgroups; ++s) sum += shared[s][lane];
  sum /= float(p.height * p.width * fours * 4);
  statistics[image * DIFFUSION_IMAGE_GROUPS + lane] = float2(sum.x, rsqrt(sum.y - sum.x * sum.x + p.epsilon));
}

// Grid {inputs / 128, tiles of bands and columns, images}, a simdgroup a
// column, a lane four channels. A norm by pixels, which takes a kernel of its
// own for its threadgroup memory, needs all channels of a column at once: grid
// {1, tiles of bands and columns, images}, a simdgroup 128 of its channels.
template <bool ByPixel>
kernel void diffusion_image_points(device const float *image [[buffer(0)]],
                                   device const float2 *statistics [[buffer(1)]],
                                   device const float *scale [[buffer(2)]],
                                   device const float *shift [[buffer(3)]],
                                   device half *points [[buffer(4)]],
                                   constant DiffusionImageParams &p [[buffer(5)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                   ushort simdgroups [[simdgroups_per_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint kColumns = ByPixel ? 1 : DIFFUSION_IMAGE_POINT_COLUMNS;
  const uint channel = ((ByPixel ? simdgroup : group.x) * 32 + lane) * 4;
  const int height = p.height << kDoubles, width = p.width << kDoubles;
  const uint line = width + 2;
  const uint across = (line + kColumns - 1) / kColumns, column = group.y % across * kColumns + simdgroup % kColumns;
  const uint first_band = group.y / across * DIFFUSION_IMAGE_POINT_BANDS;
  if (column >= line || (!ByPixel && channel >= p.inputs)) return;
  // Inputs past the channels are zeros, as is what lies past a zero edge.
  const bool stored = channel < p.channels;
  const auto placed = [](int at, int size) { return kZeroEdge ? at : at < size ? abs(at) : 2 * size - 2 - at; };
  const int x = placed(int(column) - 1, width);
  const ulong start = ulong(group.z) * p.height * p.line + (uint(x) >> kDoubles) * p.channels + channel;
  // Of a line, counted from the one before the image. A band that goes on past the image asks for lines that no
  // output sees: the last there is stands for them.
  const auto row = [&](uint padded) { return placed(min(int(padded) - 1, height), height); };
  const auto surrounds = [&](int y) { return kZeroEdge && (y < 0 || y >= height || x < 0 || x >= width); };
  const auto held = [&](uint padded) {
    const int y = row(padded);
    return stored && !surrounds(y) ? loaded(image, start + ulong(uint(y) >> kDoubles) * p.line) : 0.0f;
  };
  float4 factor = ByPixel || kGroups ? 0.0f : DIFFUSION_IMAGE_SCALE, offset = 0.0f;
  if ((ByPixel || kGroups) && stored) factor = load4(scale + channel);
  if (kGroups && stored) {
    const float2 group_statistics =
        statistics[group.z * DIFFUSION_IMAGE_GROUPS + channel / (p.channels / DIFFUSION_IMAGE_GROUPS)];
    factor *= group_statistics.y;
    offset = load4(shift + channel) - group_statistics.x * factor;
  }
  // What the pixels of the lines are multiplied by.
  constexpr uint kLines = DIFFUSION_IMAGE_POINT_BANDS * DIFFUSION_IMAGE_BAND + 2;
  const uint first_line = (p.first_band + first_band) * DIFFUSION_IMAGE_BAND;
  float inverse[ByPixel ? kLines : 1];
  if constexpr (ByPixel) {
    threadgroup float shared[32][kLines];
#pragma unroll
    for (uint i = 0; i < kLines; ++i) {
      const float4 v = held(first_line + i);
      const float sum = simd_sum(dot(v, v));
      if (lane == 0) shared[simdgroup][i] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < kLines; ++i) {
      float sum = 0.0f;
      for (ushort s = 0; s < simdgroups; ++s) sum += shared[s][i];
      inverse[i] = rsqrt(max(sum, p.epsilon));
    }
    if (channel >= p.inputs) return;
  }
  const auto value = [&](uint padded) {
    float4 v = held(padded);
    if (ByPixel) v *= inverse[padded - first_line];
    if (!ByPixel && !kGroups) return v * factor;
    // Zeros surround what the norm and the SiLU make of an image.
    if (kGroups && surrounds(row(padded))) return float4(0.0f);
    const float4 activated = v * factor + offset;
    return activated / (1.0f + precise::exp(-activated));
  };
  const ulong plane = ulong(p.bands) * line * p.inputs;
  points += group.z * DIFFUSION_IMAGE_POINTS * plane + (ulong(first_band) * line + column) * p.inputs + channel;
  const auto put = [&](uint point, float4 v) {
    *reinterpret_cast<device half4 *>(points + point * plane) = half4(v);
  };
  float4 before = value(first_line), first = value(first_line + 1);
  for (uint band = first_band; band < min(first_band + DIFFUSION_IMAGE_POINT_BANDS, p.bands); ++band) {
    const uint next = (p.first_band + band) * DIFFUSION_IMAGE_BAND + 2;
    const float4 second = value(next), third = value(next + 1), fourth = value(next + 2), after = value(next + 3);
    const float4 even_a = fourth - 2.0f * second, odd_a = M_SQRT1_2_F * (third - 2.0f * first);
    const float4 even_b = fourth - 0.5f * second, odd_b = M_SQRT2_F * (third - 0.5f * first);
    put(0, before - 2.5f * second + fourth);
    put(1, even_a + odd_a);
    put(2, even_a - odd_a);
    put(3, even_b + odd_b);
    put(4, even_b - odd_b);
    put(5, first - 2.5f * third + after);
    points += line * p.inputs;
    before = fourth;
    first = after;
  }
}
#define IMAGE_POINTS(name, by_pixel)                                          \
  template [[host_name(name)]] kernel void diffusion_image_points<by_pixel>( \
      device const float *, device const float2 *, device const float *, device const float *, device half *, \
      constant DiffusionImageParams &, uint3, ushort, ushort, ushort);
IMAGE_POINTS("diffusion_image_points", false)
IMAGE_POINTS("diffusion_image_points_by_pixel", true)

// output = bias + the convolution of an image and of those before it in its
// clip, summed in fp32, or with kAdds addend + it, or output + it. A
// row of a product is a column of a band, or with kStrides every second one,
// and its values are the taps' columns as they follow one another, so that
// rows overlap. Weights [image back][point][whole tiles of outputs][tap
// across][input]. The rows count through whole lines of points: those past the
// output's width, or the last band there are points of, are left out. Grid
// {row tiles x output images x output tiles} in this order, so that the
// threadgroups side by side read the same weights, for which an M6 otherwise
// waits: a convolution of 576 channels took it 2.4 times as long by its output
// tiles first.
//
// The four tiles of sums that a threadgroup holds are products with four
// points, then in their place the lines of a band.
template <int N, int Simdgroups, bool Summed>
kernel void diffusion_convolution(device half *points [[buffer(0)]],
                                  device half *weights [[buffer(1)]],
                                  device const float *bias [[buffer(2)]],
                                  device const float *addend [[buffer(3)]],
                                  device float *output [[buffer(4)]],
                                  device float2 *sums [[buffer(5)]],
                                  constant DiffusionConvolutionParams &p [[buffer(6)]],
                                  uint index [[threadgroup_position_in_grid]],
                                  ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int M = DIFFUSION_CONVOLUTION_ROWS;
  using Tile = DiffusionConvolutionTile<N, Simdgroups>;
  DiffusionConvolve<N, Simdgroups> operation;
  const uint row_tile = index % p.row_tiles, output_image = index / p.row_tiles % p.images;
  const uint row0 = row_tile * M, output0 = index / (p.row_tiles * p.images) * N, step = kStrides ? 2 : 1;
  const uint width = p.taps * p.inputs, line_outputs = (p.outputs + N - 1) / N * N;
  // An image whose sums are asked for is made at once.
  const uint first_value = Summed ? 0 : p.first_value, values = Summed ? width : p.values;
  // Taps around the first pixel start a column before it.
  const uint first = p.taps == 3 && !kStrides ? 0 : 1;
  const uint frame = output_image % p.frames * p.time_stride;
  const uint image = output_image / p.frames * p.input_frames + frame;
  const auto rows = [&](uint point, uint back) {
    const ulong plane = ulong(image - back) * DIFFUSION_IMAGE_POINTS + point;
    device half *row = points + (plane * p.bands * p.line + row0 * step + first) * p.inputs + first_value;
    return DiffusionMatrix<half>(row, dextents<int, 2>(values, M), array<int, 2>{1, int(step * p.inputs)})
        .template slice<dynamic_extent, M>(0, 0);
  };
  const auto taps = [&](uint point, uint back) {
    device half *row =
        weights + ulong((back * DIFFUSION_IMAGE_POINTS + point) * line_outputs + output0) * width + first_value;
    return DiffusionMatrix<half>(row, dextents<int, 2>(values, N), array<int, 2>{1, int(width)})
        .template slice<dynamic_extent, N>(0, 0);
  };
  const auto add = [&](uint point, thread Tile &sums) {
    for (uint back = 0; back < min(frame + 1, p.taps); ++back) {
      auto a = rows(point, back);
      auto w = taps(point, back);
      operation.run(a, w, sums);
    }
  };
  Tile y0, y1, y2, y3;
#pragma unroll
  for (ushort i = 0; i < y0.get_capacity(); ++i) y0[i] = y1[i] = y2[i] = y3[i] = 0.0f;
  add(1, y0);
  add(2, y1);
  add(3, y2);
  add(4, y3);
#pragma unroll
  for (ushort i = 0; i < y0.get_capacity(); ++i) {
    const float even_a = y0[i] + y1[i], odd_a = M_SQRT1_2_F * (y0[i] - y1[i]);
    const float even_b = y2[i] + y3[i], odd_b = M_SQRT2_F * (y2[i] - y3[i]);
    y0[i] = even_a + even_b;
    y1[i] = odd_a + odd_b;
    y2[i] = 0.5f * even_a + 2.0f * even_b;
    y3[i] = 0.5f * odd_a + 2.0f * odd_b;
  }
  if (p.taps == 3) {
    if (!kStrides) add(0, y0);
    add(5, y3);
  }

  const ulong start = ulong(output_image) * p.height * p.output_line;
  threadgroup float2 shared[Summed ? M : 1][Summed ? N / 4 : 1];
#pragma unroll
  for (ushort i = 0; i < y0.get_capacity(); i += 4) {
    if (N != DIFFUSION_TILE_OUTPUTS && !y0.is_valid_element(i)) continue;
    const ushort2 at = diffusion_run_place(y0, i, lane);
    const uint row = row0 + at.y, channel = output0 + at.x, line = p.line / step, x = row % line;
    const bool within = x < p.width && channel < p.outputs && row / line < p.bands;
    uint y = p.first_line + row / line * (DIFFUSION_IMAGE_BAND / step);
    float2 sum = 0.0f;
    const auto finish = [&](thread const Tile &sums) {
      float4 value = diffusion_run<float>(sums, i, lane);
      if (within && y < p.height) {
        const ulong to = start + ulong(y) * p.output_line + x * p.outputs + channel;
        if (!first_value) value += load4(bias + channel);
        if (kAdds) value += loaded(kAdds == DIFFUSION_IMAGE_ADDS_OUTPUT ? output : addend, to);
        store(output, to, value);
        sum += float2(dot(value, 1.0f), dot(value, value));
      }
      ++y;
    };
    if (!kStrides) finish(y0);
    finish(y1);
    if (!kStrides) finish(y2);
    finish(y3);
    if constexpr (Summed) shared[at.y][at.x / 4] = sum;
  }
  if (!Summed) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // A lane four channels, of which images in groups have whole 128.
  if (simdgroup) return;
  float2 sum = 0.0f;
  for (ushort row = 0; row < M; ++row) sum += shared[row][lane];
  sums[(ulong(output_image) * p.sum_tiles + p.first_sum + row_tile) * (p.outputs / 4) + output0 / 4 + lane] = sum;
}
#define CONVOLUTION(name, N, S, summed)                                       \
  template [[host_name("diffusion_convolution_" name)]] kernel void diffusion_convolution<N, S, summed>( \
      device half *, device half *, device const float *, device const float *, device float *, device float2 *, \
      constant DiffusionConvolutionParams &, uint, ushort, ushort);
CONVOLUTION("summed", DIFFUSION_TILE_OUTPUTS, DIFFUSION_TILE_SIMDGROUPS, true)
CONVOLUTION("128", DIFFUSION_TILE_OUTPUTS, DIFFUSION_TILE_SIMDGROUPS, false)
CONVOLUTION("144", DIFFUSION_WIDE_OUTPUTS, DIFFUSION_WIDE_SIMDGROUPS, false)

// output = image, resampled, or with kAdds output + it. Grid {outputs / 128,
// columns / 8, rows}, a simdgroup a column, a lane four channels.
kernel void diffusion_image_shortcut(device const float *image [[buffer(0)]],
                                     device float *output [[buffer(1)]],
                                     constant DiffusionShortcutParams &p [[buffer(2)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
  const uint channel = (group.x * 32 + lane) * 4, x = group.y * DIFFUSION_IMAGE_POINT_COLUMNS + simdgroup, y = group.z;
  if (channel >= p.outputs || x >= p.width) return;
  float4 value;
  if (kStrides) {
    const ulong line = ulong(p.width) * 2 * p.channels;
    image += y * 2 * line + x * 2 * p.channels;
    const auto mean = [&](uint c) {
      return 0.25f * (image[c] + image[p.channels + c] + image[line + c] + image[line + p.channels + c]);
    };
    const uint half_channel = channel / 2;
    value = p.outputs == p.channels ? float4(mean(channel), mean(channel + 1), mean(channel + 2), mean(channel + 3))
                                    : float4(0.0f, mean(half_channel), 0.0f, mean(half_channel + 1));
  } else {
    image += (ulong(y >> kDoubles) * (p.width >> kDoubles) + (x >> kDoubles)) * p.channels;
    if (p.outputs == p.channels) {
      value = load4(image + channel);
    } else {
      image += 2 * channel + (p.phase == DIFFUSION_PHASE_LINE ? y % 2 : p.phase);
      value = float4(image[0], image[2], image[4], image[6]);
    }
  }
  device packed_float4 *to =
      reinterpret_cast<device packed_float4 *>(output + (ulong(y) * p.width + x) * p.outputs + channel);
  *to = kAdds ? float4(*to) + value : value;
}
