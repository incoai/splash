#pragma once
// The matmul tiles of the diffusion kernels (kernels/diffusion/) and where a
// simdgroup's lanes hold their elements. The kernels store and reduce them by
// these layouts, one of GPUs with matrix units (M5 on) and one of those without,
// which diffusion_layout checks.
#include "metal/abi/Diffusion.h"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

template <class T> using DiffusionMatrix = tensor<device T, dextents<int, 2>, tensor_inline>;

// Whether a lane holds a tile's columns in runs of two, as without matrix units,
// and not of four. The compiler knows, so that a kernel has the code of one.
template <class Tile> inline bool diffusion_pairs(thread const Tile &tile) {
  return tile.get_multidimensional_index(ushort(3))[0] != tile.get_multidimensional_index(ushort(0))[0] + 3;
}
// Runs of four consecutive columns of a row, one for each four elements of a
// lane, `i` the first: its place {column, row}, a column in whole fours, and its
// values. Lanes 2n and 2n + 1 hold the halves of the same runs in runs of two:
// each takes every other run whole, for which both have to ask at once.
template <class Tile> inline ushort2 diffusion_run_place(thread const Tile &tile, ushort i, ushort lane) {
  const ushort later = diffusion_pairs(tile) ? 2 * (lane & 1) : 0;
  const auto at = tile.get_multidimensional_index(ushort(i + later));
  return ushort2(at[0] - later, at[1]);
}
template <class T, class Tile> inline vec<T, 4> diffusion_run(thread const Tile &tile, ushort i, ushort lane) {
  const vec<T, 4> held(tile[i], tile[i + 1], tile[i + 2], tile[i + 3]);
  if (!diffusion_pairs(tile)) return held;
  const vec<T, 2> other = simd_shuffle_xor(lane & 1 ? held.xy : held.zw, ushort(1));
  return lane & 1 ? vec<T, 4>(other, held.zw) : vec<T, 4>(held.xy, other);
}

// A projection's: rows W^T of `Rows` x DIFFUSION_TILE_OUTPUTS sums over any
// inputs. int8 rows and weights sum exactly, without matrix units to fp32's
// precision; bf16 rows, over weights of either type, in fp32.
template <class Row> struct DiffusionSumOf { using type = float; };
template <> struct DiffusionSumOf<int8_t> { using type = int; };
template <class Row> using DiffusionSum = typename DiffusionSumOf<Row>::type;

template <class Row, class Weight>
constant constexpr int kDiffusionTileRows = is_same_v<Row, Weight> ? DIFFUSION_TILE_ROWS : DIFFUSION_MIXED_TILE_ROWS;
using DiffusionMode = matmul2d_descriptor::mode;
template <int Rows, DiffusionMode Mode>
constexpr constant auto kDiffusionProjection = matmul2d_descriptor(
    Rows, DIFFUSION_TILE_OUTPUTS, static_cast<int>(dynamic_extent), false, true, false, Mode);
template <int Rows, DiffusionMode Mode = DiffusionMode::multiply>
using DiffusionProject = matmul2d<kDiffusionProjection<Rows, Mode>, execution_simdgroups<DIFFUSION_TILE_SIMDGROUPS>>;
template <class Row, class Weight, int Rows>
using DiffusionProjectionTile = decltype(
    declval<thread DiffusionProject<Rows> &>().template get_destination_cooperative_tensor<
    decltype(declval<thread DiffusionMatrix<Row> &>().template slice<dynamic_extent, Rows>(0, 0)),
    decltype(declval<thread DiffusionMatrix<Weight> &>().template slice<dynamic_extent, DIFFUSION_TILE_OUTPUTS>(0, 0)),
    DiffusionSum<Row>>());

// A convolution's: rows W^T of DIFFUSION_CONVOLUTION_ROWS x Outputs sums on so
// many simdgroups.
template <int Outputs>
constexpr constant auto kDiffusionConvolution =
    matmul2d_descriptor(DIFFUSION_CONVOLUTION_ROWS, Outputs, static_cast<int>(dynamic_extent), false, true, false,
                        matmul2d_descriptor::mode::multiply_accumulate);
template <int Outputs, int Simdgroups>
using DiffusionConvolve = matmul2d<kDiffusionConvolution<Outputs>, execution_simdgroups<Simdgroups>>;
template <int Rows>
using DiffusionConvolutionRows =
    decltype(declval<thread DiffusionMatrix<half> &>().template slice<dynamic_extent, Rows>(0, 0));
template <int Outputs, int Simdgroups>
using DiffusionConvolutionTile = decltype(
    declval<thread DiffusionConvolve<Outputs, Simdgroups> &>().template get_destination_cooperative_tensor<
    DiffusionConvolutionRows<DIFFUSION_CONVOLUTION_ROWS>, DiffusionConvolutionRows<Outputs>, float>());

// Attention's, a simdgroup's own: the scores of DIFFUSION_ATTENTION_QUERIES
// rows over DIFFUSION_ATTENTION_KEYS keys, those rows' shares of the keys,
// and their sums of the keys' values. In each a lane holds two rows, eight
// apart, whose four lanes are one xor by 1 and one by 8 apart. In runs of four
// the rows take turns, a run each, and a row's next is 16 columns on; in runs of
// two a lane holds one row and then the other, a row's next run 8 columns on.
constexpr constant auto kDiffusionScore = matmul2d_descriptor(DIFFUSION_ATTENTION_QUERIES, DIFFUSION_ATTENTION_KEYS,
                                                              DIFFUSION_ATTENTION_HEAD, false, true, false);
constexpr constant auto kDiffusionAttend =
    matmul2d_descriptor(DIFFUSION_ATTENTION_QUERIES, DIFFUSION_ATTENTION_HEAD, DIFFUSION_ATTENTION_KEYS, false, false,
                        false, matmul2d_descriptor::mode::multiply_accumulate);
using DiffusionScore = matmul2d<kDiffusionScore, execution_simdgroup>;
using DiffusionAttend = matmul2d<kDiffusionAttend, execution_simdgroup>;
template <class T>
using DiffusionQueryTile = decltype(declval<thread DiffusionMatrix<T> &>()
                                        .template slice<DIFFUSION_ATTENTION_HEAD, DIFFUSION_ATTENTION_QUERIES>(0, 0));
template <class T>
using DiffusionKeyTile = decltype(declval<thread DiffusionMatrix<T> &>()
                                      .template slice<DIFFUSION_ATTENTION_HEAD, DIFFUSION_ATTENTION_KEYS>(0, 0));
template <class T>
using DiffusionScores = decltype(declval<thread DiffusionScore &>().template get_destination_cooperative_tensor<
                                 DiffusionQueryTile<T>, DiffusionKeyTile<T>, DiffusionSum<T>>());
using DiffusionShares =
    decltype(declval<thread DiffusionAttend &>().template get_left_input_cooperative_tensor<uint8_t, uint8_t, int>());
using DiffusionSums = decltype(declval<thread DiffusionAttend &>().template get_destination_cooperative_tensor<
                               DiffusionShares, DiffusionKeyTile<uint8_t>, int>());
constant constexpr ushort kDiffusionScores = 16, kDiffusionSums = 64;  // elements a lane holds

// The same in bf16 with matrix units (attention_bf16.metal), with fp16 shares, over
// tiles of DIFFUSION_ATTENTION_BF16_KEYS.
constexpr constant auto kDiffusionBf16Score =
    matmul2d_descriptor(DIFFUSION_ATTENTION_QUERIES, DIFFUSION_ATTENTION_BF16_KEYS, DIFFUSION_ATTENTION_HEAD, false,
                        true, false);
constexpr constant auto kDiffusionBf16Attend =
    matmul2d_descriptor(DIFFUSION_ATTENTION_QUERIES, DIFFUSION_ATTENTION_HEAD, DIFFUSION_ATTENTION_BF16_KEYS, false,
                        false, false, matmul2d_descriptor::mode::multiply_accumulate);
using DiffusionBf16Score = matmul2d<kDiffusionBf16Score, execution_simdgroup>;
using DiffusionBf16Attend = matmul2d<kDiffusionBf16Attend, execution_simdgroup>;
using DiffusionBf16KeyTile =
    decltype(declval<thread DiffusionMatrix<bfloat> &>()
                 .template slice<DIFFUSION_ATTENTION_HEAD, DIFFUSION_ATTENTION_BF16_KEYS>(0, 0));
using DiffusionBf16Scores =
    decltype(declval<thread DiffusionBf16Score &>().template get_destination_cooperative_tensor<
             DiffusionQueryTile<bfloat>, DiffusionBf16KeyTile, float>());
using DiffusionBf16Shares =
    decltype(declval<thread DiffusionBf16Attend &>().template get_left_input_cooperative_tensor<half, bfloat, float>());
using DiffusionBf16Sums = decltype(declval<thread DiffusionBf16Attend &>().template get_destination_cooperative_tensor<
                                   DiffusionBf16Shares, DiffusionBf16KeyTile, float>());
constant constexpr ushort kDiffusionBf16Scores = 8;

inline ushort diffusion_first_row(ushort lane) { return ((lane >> 1) & 3) + 4 * (lane >> 4); }
// Which of the lane's two rows holds element i of `held`, and its column.
inline ushort diffusion_lane_row(ushort i, ushort held, bool pairs) { return pairs ? 2 * i / held : (i >> 2) & 1; }
inline ushort diffusion_lane_column(ushort lane, ushort i, ushort held, bool pairs) {
  const ushort first = (lane & 1) + 2 * ((lane >> 3) & 1);
  return pairs ? 8 * (i % (held / 2) / 2) + 2 * first + (i & 1) : 16 * (i >> 3) + 4 * first + (i & 3);
}
// Over the four lanes that hold a row of such a tile.
template <class T> inline T row_sum(T x) {
  x += simd_shuffle_xor(x, ushort(1));
  return x + simd_shuffle_xor(x, ushort(8));
}
template <class T> inline T row_max(T x) {
  x = max(x, simd_shuffle_xor(x, ushort(1)));
  return max(x, simd_shuffle_xor(x, ushort(8)));
}

// The attention of heads of 64 dimensions (unit_attention.metal): tiles of
// the same rows and keys, laid out alike, in floating point.
constexpr constant auto kDiffusionUnitScore =
    matmul2d_descriptor(DIFFUSION_ATTENTION_QUERIES, DIFFUSION_ATTENTION_KEYS, DIFFUSION_UNIT_ATTENTION_HEAD, false,
                        true, false);
constexpr constant auto kDiffusionUnitAttend =
    matmul2d_descriptor(DIFFUSION_ATTENTION_QUERIES, DIFFUSION_UNIT_ATTENTION_HEAD, DIFFUSION_ATTENTION_KEYS, false,
                        false, false, matmul2d_descriptor::mode::multiply_accumulate);
using DiffusionUnitScore = matmul2d<kDiffusionUnitScore, execution_simdgroup>;
using DiffusionUnitAttend = matmul2d<kDiffusionUnitAttend, execution_simdgroup>;
template <int Rows>
using DiffusionUnitTile = decltype(declval<thread DiffusionMatrix<bfloat> &>()
                                       .template slice<DIFFUSION_UNIT_ATTENTION_HEAD, Rows>(0, 0));
using DiffusionUnitScores =
    decltype(declval<thread DiffusionUnitScore &>().template get_destination_cooperative_tensor<
             DiffusionUnitTile<DIFFUSION_ATTENTION_QUERIES>, DiffusionUnitTile<DIFFUSION_ATTENTION_KEYS>, float>());
using DiffusionUnitShares =
    decltype(declval<thread DiffusionUnitAttend &>().template get_left_input_cooperative_tensor<half, bfloat, float>());
using DiffusionUnitSums = decltype(declval<thread DiffusionUnitAttend &>().template get_destination_cooperative_tensor<
                                   DiffusionUnitShares, DiffusionUnitTile<DIFFUSION_ATTENTION_KEYS>, float>());
constant constexpr ushort kDiffusionUnitSums = 32;
