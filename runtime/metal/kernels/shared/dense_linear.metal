// Dense bf16 projections (ops/DenseLinear.hpp): output[r][n] =
// epilogue(sum_k input[r][k] weight[n][k] + bias[n]); a row's bits are the same in any tile.

#include "metal/abi/DenseLinear.h"
#include "metal/kernels/common/dense_epilogue.h"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

template <ushort TileM, ushort TileN, ushort Simdgroups,
          DenseEpilogue Epilogue, typename Output>
__attribute__((always_inline)) inline void dense_linear_tile(
    device bfloat *input,
    device bfloat *weights,
    device bfloat *bias,
    device Output *output,
    constant DenseLinearParams &params,
    uint2 group,
    device bfloat *scale = nullptr)
{
    const uint row_origin = group.x * TileM;
    const uint output_origin = group.y * TileN;
    const uint input_size = params.input_size;
    constexpr ushort BK = 128;
    // Extents and a count of sums that the compiler does not know, or a call, cost the tile up to a tenth of its speed.
    constexpr ushort Sums = TileM * TileN / (Simdgroups * 32);
    const auto rows_from = [&](uint first) __attribute__((always_inline)) {
        return tensor(input + ulong(row_origin) * input_size + first,
                      extents<int, BK, TileM>(),
                      array<int, 2>{1, int(input_size)});
    };
    const auto weights_from = [&](uint first) __attribute__((always_inline)) {
        return tensor(weights + ulong(output_origin) * input_size + first,
                      extents<int, BK, TileN>(),
                      array<int, 2>{1, int(input_size)});
    };
    constexpr auto descriptor = matmul2d_descriptor(
        TileM, TileN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<Simdgroups>> operation;
    auto accumulated = operation.template get_destination_cooperative_tensor<
        decltype(rows_from(0)), decltype(weights_from(0)), float>();
    #pragma unroll
    for (ushort i = 0; i < Sums; ++i) {
        accumulated[i] = 0.0f;
    }
    for (uint first = 0; first < input_size; first += BK) {
        auto tile_rows = rows_from(first);
        auto tile_weights = weights_from(first);
        operation.run(tile_rows, tile_weights, accumulated);
        threadgroup_barrier(mem_flags::mem_none);
    }

    #pragma unroll
    for (ushort i = 0; i < Sums; ++i) {
        if (!accumulated.is_valid_element(i)) continue;
        auto index = accumulated.get_multidimensional_index(i);
        const uint row = row_origin + index[1];
        if (row >= params.rows) continue;
        const uint column = output_origin + index[0];
        dense_epilogue_store<Epilogue>(accumulated[i], bias, scale,
                                       output + ulong(row) * params.output_size + column, column);
    }
}

#define DENSE_LINEAR_KERNEL(name, tile_m, tile_n, simdgroups, epilogue,       \
                            output_type)                                      \
kernel void name(                                                             \
    device bfloat *input [[buffer(0)]],                                       \
    device bfloat *weights [[buffer(1)]],                                     \
    device bfloat *bias [[buffer(2)]],                                        \
    device output_type *output [[buffer(3)]],                                 \
    constant DenseLinearParams &params [[buffer(4)]],                         \
    uint2 group [[threadgroup_position_in_grid]])                             \
{                                                                             \
    dense_linear_tile<tile_m, tile_n, simdgroups, epilogue, output_type>(     \
        input, weights, bias, output, params, group);                         \
}

#define DENSE_LINEAR_SCALED_KERNEL(name, tile_m, tile_n, simdgroups)          \
kernel void name(                                                             \
    device bfloat *input [[buffer(0)]],                                       \
    device bfloat *weights [[buffer(1)]],                                     \
    device bfloat *bias [[buffer(2)]],                                        \
    device float *output [[buffer(3)]],                                       \
    device bfloat *scale [[buffer(4)]],                                       \
    constant DenseLinearParams &params [[buffer(5)]],                         \
    uint2 group [[threadgroup_position_in_grid]])                             \
{                                                                             \
    dense_linear_tile<tile_m, tile_n, simdgroups, DenseScaledResidual,        \
                      float>(input, weights, bias, output, params, group,     \
                             scale);                                          \
}

// The residual rows stay fp32: rounding each update to bf16 drifts.
#define DENSE_LINEAR_TILE(tile, tile_m, tile_n, simdgroups)                   \
DENSE_LINEAR_KERNEL(dense_linear_##tile, tile_m, tile_n, simdgroups,          \
                    DenseNone, bfloat)                                        \
DENSE_LINEAR_KERNEL(dense_linear_##tile##_gelu_tanh, tile_m, tile_n,          \
                    simdgroups, DenseGeluTanh, bfloat)                        \
DENSE_LINEAR_KERNEL(dense_linear_##tile##_gelu_erf, tile_m, tile_n,           \
                    simdgroups, DenseGeluErf, bfloat)                         \
DENSE_LINEAR_KERNEL(dense_linear_##tile##_silu_gated, tile_m, tile_n,         \
                    simdgroups, DenseSiluGated, bfloat)                       \
DENSE_LINEAR_KERNEL(dense_linear_##tile##_residual, tile_m, tile_n,           \
                    simdgroups, DenseResidual, float)                         \
DENSE_LINEAR_SCALED_KERNEL(dense_linear_##tile##_scaled_residual, tile_m,     \
                           tile_n, simdgroups)

DENSE_LINEAR_TILE(m64n64s8, 64, 64, 8)
DENSE_LINEAR_TILE(m64n64s4, 64, 64, 4)
DENSE_LINEAR_TILE(m64n64s2, 64, 64, 2)
