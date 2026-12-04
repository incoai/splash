// The MoE experts' prefill passes on int8 activations (ops/MoE.cpp): the dense prefill's int8 tile
// (kernels/common/gguf_prefill_int8_tile.h) over the grouping's tiles (kernels/shared/moe.metal), each tile's expert
// reached as the staged passes reach it (moe_gguf_segment), in af4g64 or af5g64 (quant_moe_int8_format).
#include "metal/abi/MoE.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

#include <metal_stdlib>
using namespace metal;

// Copies each grouped row's codes and scales from its chunk row's, so every expert tile is a dense matrix of its
// live rows. Threadgroup (tile, part) copies the part's 256 codes of the tile's rows, sixteen rows at once, each
// thread sixteen codes of one row, and its four 64-input groups' scales.
kernel void moe_gather_int8(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                            device const uint *grouped_routes [[buffer(2)]],
                            device const MoeTileDescriptor *tiles [[buffer(3)]],
                            device const uint *tile_count [[buffer(4)]], device char *grouped_codes [[buffer(5)]],
                            device float2 *grouped_scales [[buffer(6)]],
                            constant MoeGatherInt8Params &p [[buffer(7)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.x];
  const uint lane = thread_index % 16, column = group.y * 256 + lane * 16;
  for (uint row = tile.first_row + thread_index / 16; row < tile.first_row + tile.rows; row += 16) {
    const uint source = grouped_routes[row] / p.routes_per_row;
    *reinterpret_cast<device uint4 *>(grouped_codes + ulong(row) * p.input_size + column) =
        *reinterpret_cast<device const uint4 *>(codes + ulong(source) * p.input_size + column);
    if (lane < 4) {
      const uint g = group.y * 4 + lane;
      grouped_scales[ulong(g) * p.routes + row] = scales[ulong(g) * p.rows + source];
    }
  }
}

// 功能：仅将路由专家瓦片（排除单共享切片尾路由）的 INT8 激活与缩放聚拢到连续缓冲，
//      供 MXFP4(INT8 路由) + MXFP8(BF16 共享) 混合预填充跳过 14.3% 共享专家无效拷贝。
// 参数：同 moe_gather_int8。
// 返回值：无。
kernel void moe_gather_int8_routed(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                                   device const uint *grouped_routes [[buffer(2)]],
                                   device const MoeTileDescriptor *tiles [[buffer(3)]],
                                   device const uint *tile_count [[buffer(4)]], device char *grouped_codes [[buffer(5)]],
                                   device float2 *grouped_scales [[buffer(6)]],
                                   constant MoeGatherInt8Params &p [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.x];
  if (tile.rows == 0u || grouped_routes[tile.first_row] % p.routes_per_row == p.routes_per_row - 1u) return;
  const uint lane = thread_index % 16, column = group.y * 256 + lane * 16;
  for (uint row = tile.first_row + thread_index / 16; row < tile.first_row + tile.rows; row += 16) {
    const uint source = grouped_routes[row] / p.routes_per_row;
    *reinterpret_cast<device uint4 *>(grouped_codes + ulong(row) * p.input_size + column) =
        *reinterpret_cast<device const uint4 *>(codes + ulong(source) * p.input_size + column);
    if (lane < 4) {
      const uint g = group.y * 4 + lane;
      grouped_scales[ulong(g) * p.routes + row] = scales[ulong(g) * p.rows + source];
    }
  }
}

// An expert pass of the grouping's tiles: threadgroup (x, y) computes column tile x of tile moe_first_tile + y with
// its expert's weights, the tile's rows (at most GGUF_PREFILL_INT8_ROWS, the grouping's tile_rows) as the dense tile's
// one row tile, its sums times its expert's scale of the projection (moe_expert_scale). The up pass (EpUpWithGate)
// multiplies by the gate the gate pass wrote to `output`, each element in place: the thread that writes an element
// has read its gate there.
// 功能：执行 MoE 分组专家瓦片的 INT8 激活矩阵乘，支持同构（如 af4g64/af5g64/mxfp4）及异构（MXFP4 路由 + Q8_0 共享专家）混合精度派发。
// 参数：RoutedF 路由专家量化格式；SharedF 共享专家量化格式；Ep 尾声类型；Shared 共享专家切片数；Projection 投影索引（0=gate,1=up,2=down）。
// 返回值：无（输出写入 output 对应分组行）。
template <uint RoutedF, uint SharedF, GgufEpilogue Ep, uint Shared, uint Projection>
kernel void moe_expert_int8(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                            device const MoeTileDescriptor *tiles [[buffer(2)]],
                            device const uint *tile_count [[buffer(3)]], device uchar *sw0 [[buffer(4)]],
                            device uchar *sw1 [[buffer(5)]], device uchar *smeta [[buffer(6)]],
                            device bfloat *output [[buffer(7)]], device const uint *slots [[buffer(8)]],
                            device const float *expert_scales [[buffer(9)]],
                            constant MoeInt8ExpertParams &p [[buffer(10)]], constant ulong *chunks [[buffer(11)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               p.routed_slot_bytes, slots, chunks, p.floor_slots, p.chunk_slots, Projection, sw0, sw1,
                               smeta);
  const ulong out = ulong(tile.first_row) * p.output_size;
  const float expert_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, Projection);
  const PrefillInt8Shape shape{p.input_size, tile.rows, p.routes, p.output_size, 0, p.input_size};
  if constexpr (RoutedF == SharedF) {
    prefill_int8_tile<RoutedF, Ep>(codes + ulong(tile.first_row) * p.input_size, scales + tile.first_row, s.w0, s.w1,
                                   s.meta, output + out, output + out, shape, uint2(group.x, 0), lane, simd_group,
                                   expert_scale, p.swiglu_limit);
  } else if (tile.expert >= p.experts) {
    // 同一 threadgroup 共享同一个 tile.expert，整组均匀走共享专家分支（零分歧）。
    prefill_int8_tile<SharedF, Ep>(codes + ulong(tile.first_row) * p.input_size, scales + tile.first_row, s.w0, s.w1,
                                   s.meta, output + out, output + out, shape, uint2(group.x, 0), lane, simd_group,
                                   expert_scale, p.swiglu_limit);
  } else {
    prefill_int8_tile<RoutedF, Ep>(codes + ulong(tile.first_row) * p.input_size, scales + tile.first_row, s.w0, s.w1,
                                   s.meta, output + out, output + out, shape, uint2(group.x, 0), lane, simd_group,
                                   expert_scale, p.swiglu_limit);
  }
}

using MoeExpertInt8Kernel = void(device const char *, device const float2 *, device const MoeTileDescriptor *,
                                 device const uint *, device uchar *, device uchar *, device uchar *, device bfloat *,
                                 device const uint *, device const float *, constant MoeInt8ExpertParams &,
                                 constant ulong *, uint2, ushort, ushort);
// moe_expert_int8_<format>_<pass><slices suffix>: the gate (plain), up (times the gate's SiLU) and down passes.
#define MOE_EXPERT_INT8(RF, SF, name, Shared, suffix)                                                                  \
  template [[host_name("moe_expert_int8_" #name "_gate" suffix)]] kernel MoeExpertInt8Kernel                           \
      moe_expert_int8<RF, SF, EpNone, Shared, 0>;                                                                      \
  template [[host_name("moe_expert_int8_" #name "_up" suffix)]] kernel MoeExpertInt8Kernel                             \
      moe_expert_int8<RF, SF, EpUpWithGate, Shared, 1>;                                                                \
  template [[host_name("moe_expert_int8_" #name "_down" suffix)]] kernel MoeExpertInt8Kernel                           \
      moe_expert_int8<RF, SF, EpNone, Shared, 2>;
MOE_EXPERT_INT8(GGUF_FMT_AF4G64, GGUF_FMT_AF4G64, af4g64, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_AF5G64, GGUF_FMT_AF5G64, af5g64, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, mxfp4, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_MXFP4, GGUF_FMT_Q80, mxfp4_q80, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_AF4G64, GGUF_FMT_AF4G64, af4g64, 2, "_s2")
MOE_EXPERT_INT8(GGUF_FMT_AF5G64, GGUF_FMT_AF5G64, af5g64, 2, "_s2")
MOE_EXPERT_INT8(GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, mxfp4, 2, "_s2")
#undef MOE_EXPERT_INT8

// 功能：单指令快速将 4 路 MXFP4 E8M0 指数解码为 2^(e - 127)（半倍因子 0.5 合并至尾声专家缩放，减少内层循环 5 条向量指令）。
// 参数：e 4 个 8 位无符号 E8M0 指数。
// 返回值：4 路 FP32 缩放因子向量（e==0 返回 0.0f，e>=1 精确返回 2^(e - 127)）。
inline float4 mxfp4_e8m0_scale4_fast(uchar4 e) {
  return as_type<float4>(uint4(e) << 23u);
}

// 功能：单瓦片 BM=64 融合 INT8 Gate+Up+ClampedSwiGLU 内核主体（模板化 TwoFrags 消除内层全部条件分支，4 simdgroup = 128 线程）。
//      通过 grouped_routes 直接就地索引输入 INT8 激活与行组缩放，彻底跳过 moe_gather_int8，
//      在单个 matmul2d(16x32x16) 寄存器内同时产出同一 16 输出列的 gate 与 up，零线程组内存与零屏障完成 SwiGLU 融合写回。
// 参数：F 权重格式（GGUF_FMT_MXFP4 或 GGUF_FMT_Q80）；TwoFrags 编译期指示是否运行第二组 16 行片段；
//      codes/scales 输入激活编码与缩放；gs/us 门控与上投影权重段；output 专家中间结果缓冲；
//      grouped_routes 分组行到原路由映射；tile 当前专家瓦片描述；p 融合门控参数；
//      gate_scale/up_scale 专家缩放因子；group/lane/simd_group 线程坐标。
// 返回值：无（结果写入 output[tile.first_row + ms][col]）。
template <uint F, bool TwoFrags, bool Gathered>
inline void moe_int8_gate_up_m64_body(device const char *codes, device const float2 *scales, MoeGgufSegment gs,
                                      MoeGgufSegment us, device bfloat *output, device const uint *grouped_routes,
                                      MoeTileDescriptor tile, constant MoeGgufGateUpParams &p, float gate_scale,
                                      float up_scale, uint2 group, ushort lane, ushort simd_group) {
  using namespace mpp::tensor_ops;
  constexpr bool kMxfp4 = F == GGUF_FMT_MXFP4;
  constexpr uint T = QUANT_TILE_ROWS;
  const uint sg_m = uint(simd_group) >> 1u;
  const uint sg_n = uint(simd_group) & 1u;
  const uint row_base = sg_m * 32u;
  const uint col_base = group.x * 32u + sg_n * 16u;
  const short2 coord = prefill_int8_coord(lane);
  const int cx = coord.x >> 2;
  const uint K = p.input_size, groups = K / GGUF_PREFILL_INT8_GROUP, groups32 = K / 32u;

  constexpr auto desc = matmul2d_descriptor(kInt8FragM, kInt8FragN, kInt8FragK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(kInt8FragM, kInt8FragN, kInt8FragK, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

  float cf[TwoFrags ? 2 : 1][kInt8Elements];
#pragma unroll
  for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) cf[i][e] = 0.0f;

  // 在 K 循环前一次性缓存本线程负责的行号（Gathered 路径为瓦片内连续行，非 Gathered 为原 token 行）。
  uint mt_row[TwoFrags ? 2 : 1][2];
#pragma unroll
  for (int i = 0; i < (TwoFrags ? 2 : 1); ++i) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint ms = min(row_base + uint(i * 16 + r * 8 + coord.y), tile.rows - 1u);
      mt_row[i][r] = Gathered ? (tile.first_row + ms) : (grouped_routes[tile.first_row + ms] / p.routes_per_row);
    }
  }

  const uint n_lane = col_base + uint(coord.y);
  const ulong record0 = ulong(n_lane / T) * groups32 * T + n_lane % T;
  const uint n_run = col_base + uint(coord.x);
  const ulong meta0 = ulong(n_run / T) * groups32 * T + n_run % T;

  if constexpr (kMxfp4) {
    device const uchar *gw = gs.w0 + record0 * 16u + 4u * uint(cx);
    device const uchar *uw = us.w0 + record0 * 16u + 4u * uint(cx);
    device const uchar *gmm = gs.meta + meta0;
    device const uchar *umm = us.meta + meta0;
    device const uchar *gml = gs.meta + record0;
    device const uchar *uml = us.meta + record0;
    for (uint g = 0; g < groups; ++g) {
      float sa[TwoFrags ? 2 : 1][2];
#pragma unroll
      for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sa[i][r] = scales[ulong(g) * p.input_rows + mt_row[i][r]].x;
      const ulong g32_0 = ulong(2u * g) * T;
      const ulong g32_1 = ulong(2u * g + 1u) * T;
      const uchar e0[4] = {gml[g32_0 + 0u], gml[g32_0 + 8u], uml[g32_0 + 0u], uml[g32_0 + 8u]};
      const uchar e1[4] = {gml[g32_1 + 0u], gml[g32_1 + 8u], uml[g32_1 + 0u], uml[g32_1 + 8u]};
      uint sh_packed = 0u;
      bool can_fuse = true;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint a = uint(e0[q]), b = uint(e1[q]);
        const uint mn = min(a, b), mx = max(a, b);
        can_fuse = can_fuse && (mn >= 1u) && (mx <= 254u) && (mx - mn <= 3u);
        sh_packed |= ((a - mn) << (2 * q)) | ((b - mn) << (8 + 2 * q));
      }
      if (simd_all(can_fuse)) {
        // 64 组 E8M0 合并折叠快速路径（真实 764B 权重命中率 100.00%）：
        // 1 个 uint 紧缩 8 组移位 + kE2M1x2Shifted 无损左移查表，连续 4 次 NAX 乘加后单次 FP32 折叠。
#pragma unroll
        for (uint h = 0; h < 2; ++h) {
          const ulong g32 = h ? g32_1 : g32_0;
          uint wv[4];
          wv[0] = *((device const uint *)(gw + (g32 + 0u) * 16u));
          wv[1] = *((device const uint *)(gw + (g32 + 8u) * 16u));
          wv[2] = *((device const uint *)(uw + (g32 + 0u) * 16u));
          wv[3] = *((device const uint *)(uw + (g32 + 8u) * 16u));
#pragma unroll
          for (uint t = 0; t < 2; ++t) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint w = t ? (wv[q] >> 8) : wv[q];
              const uint sh = (sh_packed >> (h * 8u + uint(2 * q))) & 3u;
              const char2 p0 = kE2M1x2Shifted[sh][w & 0xFFu];
              const char2 p1 = kE2M1x2Shifted[sh][(w >> 16) & 0xFFu];
              const int base = (q >> 1) * 8 + (q & 1) * 4;
              ct_b[base + 0] = p0.x;
              ct_b[base + 1] = p1.x;
              ct_b[base + 2] = p0.y;
              ct_b[base + 3] = p1.y;
            }
            const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[0][r]) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (h == 0 && t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
            if constexpr (TwoFrags) {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[1][r]) * K + k_off)));
                ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
              }
              if (h == 0 && t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
            }
          }
        }
        const uchar4 ge = min(*((device const uchar4 *)(gmm + g32_0)), *((device const uchar4 *)(gmm + g32_1)));
        const uchar4 ue = min(*((device const uchar4 *)(umm + g32_0)), *((device const uchar4 *)(umm + g32_1)));
        const float4 d0 = mxfp4_e8m0_scale4_fast(ge);
        const float4 d1 = mxfp4_e8m0_scale4_fast(ue);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
          cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
          cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
          cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
          if constexpr (TwoFrags) {
            cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
            cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
            cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
            cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
          }
        }
      } else {
#pragma unroll
        for (uint h = 0; h < 2; ++h) {
          const ulong g32 = h ? g32_1 : g32_0;
          uint wv[4];
          wv[0] = *((device const uint *)(gw + (g32 + 0u) * 16u));
          wv[1] = *((device const uint *)(gw + (g32 + 8u) * 16u));
          wv[2] = *((device const uint *)(uw + (g32 + 0u) * 16u));
          wv[3] = *((device const uint *)(uw + (g32 + 8u) * 16u));
          const uchar4 ge = *((device const uchar4 *)(gmm + g32));
          const uchar4 ue = *((device const uchar4 *)(umm + g32));
#pragma unroll
          for (uint t = 0; t < 2; ++t) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint w = t ? (wv[q] >> 8) : wv[q];
              const char2 p0 = kE2M1x2[w & 0xFFu];
              const char2 p1 = kE2M1x2[(w >> 16) & 0xFFu];
              const int base = (q >> 1) * 8 + (q & 1) * 4;
              ct_b[base + 0] = p0.x;
              ct_b[base + 1] = p1.x;
              ct_b[base + 2] = p0.y;
              ct_b[base + 3] = p1.y;
            }
            const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[0][r]) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
            if constexpr (TwoFrags) {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[1][r]) * K + k_off)));
                ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
              }
              if (t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
            }
          }
          const float4 d0 = mxfp4_e8m0_scale4_fast(ge);
          const float4 d1 = mxfp4_e8m0_scale4_fast(ue);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
            cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
            cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
            cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
            if constexpr (TwoFrags) {
              cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
              cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
              cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
              cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
            }
          }
        }
      }
    }
  } else {
    device const uchar *gw = gs.w0 + record0 * 32u + 8u * uint(cx);
    device const uchar *uw = us.w0 + record0 * 32u + 8u * uint(cx);
    device const half *gmq = (device const half *)(gs.meta) + meta0;
    device const half *umq = (device const half *)(us.meta) + meta0;
    for (uint g = 0; g < groups; ++g) {
      float sa[TwoFrags ? 2 : 1][2];
#pragma unroll
      for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sa[i][r] = scales[ulong(g) * p.input_rows + mt_row[i][r]].x;
#pragma unroll
      for (uint h = 0; h < 2; ++h) {
        const ulong g32 = ulong(2u * g + h) * T;
        uint2 wv[4];
        wv[0] = *((device const uint2 *)(gw + (g32 + 0u) * 32u));
        wv[1] = *((device const uint2 *)(gw + (g32 + 8u) * 32u));
        wv[2] = *((device const uint2 *)(uw + (g32 + 0u) * 32u));
        wv[3] = *((device const uint2 *)(uw + (g32 + 8u) * 32u));
        const float4 d0 = float4(*((device const half4 *)(gmq + g32)));
        const float4 d1 = float4(*((device const half4 *)(umq + g32)));
#pragma unroll
        for (uint t = 0; t < 2; ++t) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const char4 lo = as_type<char4>(wv[q].x), hi = as_type<char4>(wv[q].y);
            const int base = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[base + 0] = t ? lo.z : lo.x; ct_b[base + 1] = t ? hi.z : hi.x;
            ct_b[base + 2] = t ? lo.w : lo.y; ct_b[base + 3] = t ? hi.w : hi.y;
          }
          const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[0][r]) * K + k_off)));
            ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
          }
          if (t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
          if constexpr (TwoFrags) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[1][r]) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
          }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
          cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
          cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
          cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
          if constexpr (TwoFrags) {
            cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
            cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
            cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
            cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
          }
        }
      }
    }
  }

  // MXFP4 编码值为 2*E2M1，半倍因子 0.5 在尾声一次性乘入专家缩放。
  const float gs_final = kMxfp4 ? gate_scale * 0.5f : gate_scale;
  const float us_final = kMxfp4 ? up_scale * 0.5f : up_scale;
  const ulong out_base = ulong(tile.first_row) * p.output_size;
#pragma unroll
  for (int i = 0; i < (TwoFrags ? 2 : 1); ++i) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint ms = row_base + uint(i * 16 + (e >> 2) * 8 + coord.y);
      if (ms >= tile.rows) continue;
      const uint col = n_run + uint(e & 3);
      const float gval = float(bfloat(cf[i][e] * gs_final));
      const float uval = float(bfloat(cf[i][e + 8] * us_final));
      output[out_base + ulong(ms) * p.output_size + col] = bfloat(splash_swiglu(uval, gval, p.swiglu_limit));
    }
  }
}

// 功能：按行数均匀派发 TwoFrags（true/false）模板分支，避免内层 K 循环中出现任何运行时条件判断。
// 参数：F 权重格式；其余参数透传至 moe_int8_gate_up_m64_body。
// 返回值：无。
template <uint F, bool Gathered>
inline void moe_int8_gate_up_m64_dispatch(device const char *codes, device const float2 *scales, MoeGgufSegment gs,
                                          MoeGgufSegment us, device bfloat *output, device const uint *grouped_routes,
                                          MoeTileDescriptor tile, constant MoeGgufGateUpParams &p, float gate_scale,
                                          float up_scale, uint2 group, ushort lane, ushort simd_group) {
  const uint row_base = (uint(simd_group) >> 1u) * 32u;
  if (row_base >= tile.rows) return;
  if (row_base + 16u < tile.rows)
    moe_int8_gate_up_m64_body<F, true, Gathered>(codes, scales, gs, us, output, grouped_routes, tile, p, gate_scale,
                                                 up_scale, group, lane, simd_group);
  else
    moe_int8_gate_up_m64_body<F, false, Gathered>(codes, scales, gs, us, output, grouped_routes, tile, p, gate_scale,
                                                  up_scale, group, lane, simd_group);
}

// 功能：BM=64 融合 INT8 Gate+Up+SwiGLU 入口内核，按专家类型均匀分派路由格式或共享格式（支持就地与预聚拢两种激活布局）。
// 参数：RoutedF 路由专家格式；SharedF 共享专家格式；Shared 共享切片数；Gathered 是否读取已聚拢的连续激活缓冲。
// 返回值：无。
template <uint RoutedF, uint SharedF, uint Shared, bool Gathered>
kernel void moe_expert_int8_gate_up_m64(device const char *codes [[buffer(0)]],
                                        device const float2 *scales [[buffer(1)]],
                                        device const MoeTileDescriptor *tiles [[buffer(2)]],
                                        device const uint *tile_count [[buffer(3)]],
                                        device uchar *gsw0 [[buffer(4)]], device uchar *gsw1 [[buffer(5)]],
                                        device uchar *gsmeta [[buffer(6)]],
                                        device uchar *usw0 [[buffer(7)]], device uchar *usw1 [[buffer(8)]],
                                        device uchar *usmeta [[buffer(9)]],
                                        device bfloat *output [[buffer(10)]],
                                        device const uint *slots [[buffer(11)]],
                                        device const float *expert_scales [[buffer(12)]],
                                        device const uint *grouped_routes [[buffer(13)]],
                                        constant MoeGgufGateUpParams &p [[buffer(14)]],
                                        constant ulong *chunks [[buffer(15)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  if (p.tiles == MOE_TILES_ROUTED && tile.expert >= p.experts) return;
  const MoeGgufSegment gs =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.gate_routed_format,
                               p.gate_shared_format, p.routed_slot_bytes, slots, chunks, p.floor_slots, p.chunk_slots,
                               0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.up_routed_format,
                               p.up_shared_format, p.routed_slot_bytes, slots, chunks, p.floor_slots, p.chunk_slots,
                               1, usw0, usw1, usmeta);
  const float gate_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 0);
  const float up_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 1);
  if constexpr (RoutedF == SharedF) {
    moe_int8_gate_up_m64_dispatch<RoutedF, Gathered>(codes, scales, gs, us, output, grouped_routes, tile, p, gate_scale,
                                                     up_scale, group, lane, simd_group);
  } else if (tile.expert >= p.experts) {
    moe_int8_gate_up_m64_dispatch<SharedF, Gathered>(codes, scales, gs, us, output, grouped_routes, tile, p, gate_scale,
                                                     up_scale, group, lane, simd_group);
  } else {
    moe_int8_gate_up_m64_dispatch<RoutedF, Gathered>(codes, scales, gs, us, output, grouped_routes, tile, p, gate_scale,
                                                     up_scale, group, lane, simd_group);
  }
}

// 功能：单瓦片 BM=64×BN=64 INT8 专家投影内核主体（模板化 TwoFrags 与尾声 Ep，统一支撑 gate/up+SwiGLU/down，4 simdgroup = 128 线程）。
// 参数：F 权重格式（MXFP4 或 Q8_0）；TwoFrags 是否执行第二组 16 行片段；Ep 尾声类型（EpNone 写结果，EpUpWithGate 原地融合 SwiGLU）；
//      codes/scales 分组激活编码与缩放；s 投影权重段；output 专家输出/中间缓冲；tile 瓦片描述；p 参数结构；expert_scale 专家缩放因子；group/lane/simd_group 线程坐标。
// 返回值：无。
template <uint F, bool TwoFrags, GgufEpilogue Ep = EpNone>
inline void moe_int8_down_m64_body(device const char *codes, device const float2 *scales, MoeGgufSegment s,
                                   device bfloat *output, MoeTileDescriptor tile, constant MoeInt8ExpertParams &p,
                                   float expert_scale, uint2 group, ushort lane, ushort simd_group) {
  using namespace mpp::tensor_ops;
  constexpr bool kMxfp4 = F == GGUF_FMT_MXFP4;
  constexpr uint T = QUANT_TILE_ROWS;
  const uint sg_m = uint(simd_group) >> 1u;
  const uint sg_n = uint(simd_group) & 1u;
  const uint row_base = sg_m * 32u;
  const uint col_base = group.x * GGUF_TILE_COLUMNS + sg_n * kInt8FragN;
  const short2 coord = prefill_int8_coord(lane);
  const int cx = coord.x >> 2;
  const uint K = p.input_size, groups = K / GGUF_PREFILL_INT8_GROUP, groups32 = K / 32u;

  constexpr auto desc = matmul2d_descriptor(kInt8FragM, kInt8FragN, kInt8FragK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(kInt8FragM, kInt8FragN, kInt8FragK, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

  float cf[TwoFrags ? 2 : 1][kInt8Elements];
#pragma unroll
  for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) cf[i][e] = 0.0f;

  device const char *tile_codes = codes + ulong(tile.first_row) * K;
  device const float2 *tile_scales = scales + tile.first_row;
  const uint n_lane = col_base + uint(coord.y);
  const ulong record0 = ulong(n_lane / T) * groups32 * T + n_lane % T;
  const uint n_run = col_base + uint(coord.x);
  const ulong meta0 = ulong(n_run / T) * groups32 * T + n_run % T;
  const uint m_base = row_base + uint(coord.y);

  if constexpr (kMxfp4) {
    device const uchar *wm = s.w0 + record0 * 16u + 4u * uint(cx);
    device const uchar *mm = s.meta + meta0;
    device const uchar *ml = s.meta + record0;
    for (uint g = 0; g < groups; ++g) {
      float sa[TwoFrags ? 2 : 1][2];
#pragma unroll
      for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sa[i][r] = tile_scales[ulong(g) * p.routes + min(m_base + uint(i * 16 + r * 8), tile.rows - 1u)].x;
      const ulong g32_0 = ulong(2u * g) * T;
      const ulong g32_1 = ulong(2u * g + 1u) * T;
      const uchar e0[4] = {ml[g32_0 + 0u], ml[g32_0 + 8u], ml[g32_0 + 16u], ml[g32_0 + 24u]};
      const uchar e1[4] = {ml[g32_1 + 0u], ml[g32_1 + 8u], ml[g32_1 + 16u], ml[g32_1 + 24u]};
      uint sh_packed = 0u;
      bool can_fuse = true;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint a = uint(e0[q]), b = uint(e1[q]);
        const uint mn = min(a, b), mx = max(a, b);
        can_fuse = can_fuse && (mn >= 1u) && (mx <= 254u) && (mx - mn <= 3u);
        sh_packed |= ((a - mn) << (2 * q)) | ((b - mn) << (8 + 2 * q));
      }
      if (simd_all(can_fuse)) {
#pragma unroll
        for (uint h = 0; h < 2; ++h) {
          const ulong g32 = h ? g32_1 : g32_0;
          uint wv[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            wv[q] = *((device const uint *)(wm + (g32 + uint((q & 1) * 8 + (q >> 1) * 16)) * 16u));
#pragma unroll
          for (uint t = 0; t < 2; ++t) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint w = t ? (wv[q] >> 8) : wv[q];
              const uint sh = (sh_packed >> (h * 8u + uint(2 * q))) & 3u;
              const char2 p0 = kE2M1x2Shifted[sh][w & 0xFFu];
              const char2 p1 = kE2M1x2Shifted[sh][(w >> 16) & 0xFFu];
              const int base = (q >> 1) * 8 + (q & 1) * 4;
              ct_b[base + 0] = p0.x;
              ct_b[base + 1] = p1.x;
              ct_b[base + 2] = p0.y;
              ct_b[base + 3] = p1.y;
            }
            const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const uint m = min(m_base + uint(r * 8), tile.rows - 1u);
              const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (h == 0 && t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
            if constexpr (TwoFrags) {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                const uint m = min(m_base + uint(16 + r * 8), tile.rows - 1u);
                const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
                ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
              }
              if (h == 0 && t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
            }
          }
        }
        const uchar4 m0 = min(*((device const uchar4 *)(mm + g32_0)), *((device const uchar4 *)(mm + g32_1)));
        const uchar4 m1 = min(*((device const uchar4 *)(mm + g32_0 + 16u)), *((device const uchar4 *)(mm + g32_1 + 16u)));
        const float4 d0 = mxfp4_e8m0_scale4_fast(m0);
        const float4 d1 = mxfp4_e8m0_scale4_fast(m1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
          cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
          cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
          cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
          if constexpr (TwoFrags) {
            cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
            cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
            cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
            cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
          }
        }
      } else {
#pragma unroll
        for (uint h = 0; h < 2; ++h) {
          const ulong g32 = h ? g32_1 : g32_0;
          uint wv[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            wv[q] = *((device const uint *)(wm + (g32 + uint((q & 1) * 8 + (q >> 1) * 16)) * 16u));
          const uchar4 me0 = *((device const uchar4 *)(mm + g32));
          const uchar4 me1 = *((device const uchar4 *)(mm + g32 + 16u));
#pragma unroll
          for (uint t = 0; t < 2; ++t) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint w = t ? (wv[q] >> 8) : wv[q];
              const char2 p0 = kE2M1x2[w & 0xFFu];
              const char2 p1 = kE2M1x2[(w >> 16) & 0xFFu];
              const int base = (q >> 1) * 8 + (q & 1) * 4;
              ct_b[base + 0] = p0.x;
              ct_b[base + 1] = p1.x;
              ct_b[base + 2] = p0.y;
              ct_b[base + 3] = p1.y;
            }
            const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const uint m = min(m_base + uint(r * 8), tile.rows - 1u);
              const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
            if constexpr (TwoFrags) {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                const uint m = min(m_base + uint(16 + r * 8), tile.rows - 1u);
                const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
                ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
              }
              if (t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
            }
          }
          const float4 d0 = mxfp4_e8m0_scale4_fast(me0);
          const float4 d1 = mxfp4_e8m0_scale4_fast(me1);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
            cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
            cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
            cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
            if constexpr (TwoFrags) {
              cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
              cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
              cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
              cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
            }
          }
        }
      }
    }
  } else {
    device const uchar *wq = s.w0 + record0 * 32u + 8u * uint(cx);
    device const half *mq = (device const half *)(s.meta) + meta0;
    for (uint g = 0; g < groups; ++g) {
      float sa[TwoFrags ? 2 : 1][2];
#pragma unroll
      for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sa[i][r] = tile_scales[ulong(g) * p.routes + min(m_base + uint(i * 16 + r * 8), tile.rows - 1u)].x;
#pragma unroll
      for (uint h = 0; h < 2; ++h) {
        const ulong g32 = ulong(2u * g + h) * T;
        uint2 wv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          wv[q] = *((device const uint2 *)(wq + (g32 + uint((q & 1) * 8 + (q >> 1) * 16)) * 32u));
        const float4 d0 = float4(*((device const half4 *)(mq + g32)));
        const float4 d1 = float4(*((device const half4 *)(mq + g32 + 16u)));
#pragma unroll
        for (uint t = 0; t < 2; ++t) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const char4 lo = as_type<char4>(wv[q].x), hi = as_type<char4>(wv[q].y);
            const int base = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[base + 0] = t ? lo.z : lo.x; ct_b[base + 1] = t ? hi.z : hi.x;
            ct_b[base + 2] = t ? lo.w : lo.y; ct_b[base + 3] = t ? hi.w : hi.y;
          }
          const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint m = min(m_base + uint(r * 8), tile.rows - 1u);
            const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
            ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
          }
          if (t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
          if constexpr (TwoFrags) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const uint m = min(m_base + uint(16 + r * 8), tile.rows - 1u);
              const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
          }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
          cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
          cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
          cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
          if constexpr (TwoFrags) {
            cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
            cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
            cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
            cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
          }
        }
      }
    }
  }

  const float final_scale = kMxfp4 ? expert_scale * 0.5f : expert_scale;
  const ulong out_base = ulong(tile.first_row) * p.output_size;
#pragma unroll
  for (int i = 0; i < (TwoFrags ? 2 : 1); ++i) {
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) {
      const uint ms = row_base + uint(i * 16 + ((e & 7) >> 2) * 8 + coord.y);
      if (ms >= tile.rows) continue;
      const uint col = n_run + uint(e & 3) + 16u * uint(e >> 3);
      const ulong at = out_base + ulong(ms) * p.output_size + col;
      const bfloat val = bfloat(cf[i][e] * final_scale);
      if constexpr (Ep == EpUpWithGate) {
        const float gval = float(output[at]);
        output[at] = bfloat(splash_swiglu(float(val), gval, p.swiglu_limit));
      } else {
        output[at] = val;
      }
    }
  }
}

// 功能：按行数均匀派发 BM=64×BN=64 INT8 专家投影的 TwoFrags（true/false）模板分支。
// 参数：F 权重格式；Ep 尾声类型；其余参数透传至 moe_int8_down_m64_body。
// 返回值：无。
template <uint F, GgufEpilogue Ep = EpNone>
inline void moe_int8_down_m64_dispatch(device const char *codes, device const float2 *scales, MoeGgufSegment s,
                                       device bfloat *output, MoeTileDescriptor tile, constant MoeInt8ExpertParams &p,
                                       float expert_scale, uint2 group, ushort lane, ushort simd_group) {
  const uint row_base = (uint(simd_group) >> 1u) * 32u;
  if (row_base >= tile.rows) return;
  if (row_base + 16u < tile.rows)
    moe_int8_down_m64_body<F, true, Ep>(codes, scales, s, output, tile, p, expert_scale, group, lane, simd_group);
  else
    moe_int8_down_m64_body<F, false, Ep>(codes, scales, s, output, tile, p, expert_scale, group, lane, simd_group);
}

// 功能：BM=64×BN=64 INT8 专家投影入口内核（支持 gate/up+SwiGLU/down 与同构/异构 MXFP4+Q8_0）。
// 参数：RoutedF 路由专家格式；SharedF 共享专家格式；Shared 共享切片数；Projection 投影索引（0=gate,1=up,2=down）；Ep 尾声类型。
// 返回值：无。
template <uint RoutedF, uint SharedF, uint Shared, uint Projection = 2, GgufEpilogue Ep = EpNone>
kernel void moe_expert_int8_down_m64(device const char *codes [[buffer(0)]],
                                     device const float2 *scales [[buffer(1)]],
                                     device const MoeTileDescriptor *tiles [[buffer(2)]],
                                     device const uint *tile_count [[buffer(3)]],
                                     device uchar *sw0 [[buffer(4)]], device uchar *sw1 [[buffer(5)]],
                                     device uchar *smeta [[buffer(6)]],
                                     device bfloat *output [[buffer(7)]],
                                     device const uint *slots [[buffer(8)]],
                                     device const float *expert_scales [[buffer(9)]],
                                     constant MoeInt8ExpertParams &p [[buffer(10)]],
                                     constant ulong *chunks [[buffer(11)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]],
                                     ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  if (p.tiles == MOE_TILES_ROUTED && tile.expert >= p.experts) return;
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               p.routed_slot_bytes, slots, chunks, p.floor_slots, p.chunk_slots, Projection, sw0, sw1,
                               smeta);
  const float expert_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, Projection);
  if constexpr (RoutedF == SharedF) {
    moe_int8_down_m64_dispatch<RoutedF, Ep>(codes, scales, s, output, tile, p, expert_scale, group, lane, simd_group);
  } else if (tile.expert >= p.experts) {
    moe_int8_down_m64_dispatch<SharedF, Ep>(codes, scales, s, output, tile, p, expert_scale, group, lane, simd_group);
  } else {
    moe_int8_down_m64_dispatch<RoutedF, Ep>(codes, scales, s, output, tile, p, expert_scale, group, lane, simd_group);
  }
}

using MoeExpertInt8GateUpM64Kernel = void(device const char *, device const float2 *, device const MoeTileDescriptor *,
                                          device const uint *, device uchar *, device uchar *, device uchar *,
                                          device uchar *, device uchar *, device uchar *, device bfloat *,
                                          device const uint *, device const float *, device const uint *,
                                          constant MoeGgufGateUpParams &, constant ulong *, uint2, ushort, ushort);
template [[host_name("moe_expert_int8_mxfp4_gate_up_m64")]] kernel MoeExpertInt8GateUpM64Kernel
    moe_expert_int8_gate_up_m64<GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, 1, false>;
template [[host_name("moe_expert_int8_mxfp4_q80_gate_up_m64")]] kernel MoeExpertInt8GateUpM64Kernel
    moe_expert_int8_gate_up_m64<GGUF_FMT_MXFP4, GGUF_FMT_Q80, 1, false>;
template [[host_name("moe_expert_int8_mxfp4_gate_up_m64_gathered")]] kernel MoeExpertInt8GateUpM64Kernel
    moe_expert_int8_gate_up_m64<GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, 1, true>;
template [[host_name("moe_expert_int8_mxfp4_q80_gate_up_m64_gathered")]] kernel MoeExpertInt8GateUpM64Kernel
    moe_expert_int8_gate_up_m64<GGUF_FMT_MXFP4, GGUF_FMT_Q80, 1, true>;
template [[host_name("moe_expert_int8_mxfp4_gate_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, 1, 0, EpNone>;
template [[host_name("moe_expert_int8_mxfp4_q80_gate_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_Q80, 1, 0, EpNone>;
template [[host_name("moe_expert_int8_mxfp4_up_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, 1, 1, EpUpWithGate>;
template [[host_name("moe_expert_int8_mxfp4_q80_up_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_Q80, 1, 1, EpUpWithGate>;
template [[host_name("moe_expert_int8_mxfp4_down_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, 1, 2, EpNone>;
template [[host_name("moe_expert_int8_mxfp4_q80_down_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_Q80, 1, 2, EpNone>;
