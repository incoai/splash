#pragma once

#include "metal/abi/LatentIndex.h"
#include "metal/kernels/common/kv_extent.h"

#include <metal_stdlib>

using namespace metal;

// DeepSeek-V4.1 无损压缩 FP4 KV 页布局（单页 64 KiB，较 BF16 256 KiB 节省 4 倍显存）：
// 每个 token 占用 K-slab 256 字节与 V-slab 256 字节（合计 512 B/token，每层每页 16 KiB，4 层 64 KiB）：
// - K-slab [0..255]  (256 B): 512 维压缩隐向量 FP4 E2M1 半字节打包（偶维低 4 位、奇维高 4 位）
// - V-slab [0..63]   ( 64 B): 32 个 bfloat 隐向量缩放因子（每 16 维 1 块，与 Fp4E4m3Scale 完全逐比特无损）
// - V-slab [64..127] ( 64 B): 128 维索引键 FP4 E2M1 半字节打包（偶维低 4 位、奇维高 4 位）
// - V-slab [128..135](  8 B): 4 个 bfloat 索引键缩放因子（每 32 维 1 块，与 Fp4Pow2Scale 完全逐比特无损）
// - V-slab [136..255](120 B): 保留零填充
constant constexpr uint kLatentFp4TokenBytes = LATENT_STORE_WIDTH / 2u;
constant constexpr uint kLatentFp4PageDataBytes = SplashKvPageTokens * kLatentFp4TokenBytes;
constant constexpr uint kLatentFp4LatentScalesOffset = 0u;
constant constexpr uint kLatentFp4IndexNibblesOffset = 64u;
constant constexpr uint kLatentFp4IndexScalesOffset = 128u;

// 标准 IEEE FP4 E2M1 查表（高 1 位为符号位，低 3 位为幅值索引 0..7）。
constant constexpr float kLatentFp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// 功能：将已按块缩放因子归一化的 E2M1 浮点值编码为 4 位无符号 FP4 码字（含 -0.0 符号保留）。
// 参数：q 归一化后的 E2M1 值。
// 返回值：4 位 FP4 E2M1 码字（0..15）。
inline uchar latent_fp4_encode(float q) {
  const uchar sign = (as_type<uint>(q) >> 31) ? uchar(8u) : uchar(0u);
  const float m = fabs(q);
  uchar mag;
  if (m < 0.25f) mag = 0u;
  else if (m < 0.75f) mag = 1u;
  else if (m < 1.25f) mag = 2u;
  else if (m < 1.75f) mag = 3u;
  else if (m < 2.5f) mag = 4u;
  else if (m < 3.5f) mag = 5u;
  else if (m < 5.0f) mag = 6u;
  else mag = 7u;
  return sign | mag;
}

// 功能：纯寄存器 ALU 四路向量化将 4 个 FP4 E2M1 半字节解码为 IEEE FP32（与 kLatentFp4Lut[0..15] 含 -0.0 逐比特完全一致，零常量表访存）。
// 参数：c4 四个 4 位 E2M1 码字向量（每个分量 0..15）。
// 返回值：解码后的 4 维 FP32 向量。
inline float4 latent_fp4_decode4_f32(uint4 c4) {
  const uint4 sign = (c4 & 8u) << 28;
  const uint4 mag = c4 & 7u;
  const uint4 bits = select(uint4(0u), 0x3F000000u + select(uint4(0u), mag << 22, mag >= 2u), mag != 0u);
  return as_type<float4>(sign | bits);
}

// 功能：将连续 2 个打包字节（4 个 FP4 码字）乘以块缩放因子无损解压为 bfloat4。
// 参数：b0/b1 连续打包字节（低半字节为偶维、高半字节为奇维）；scale 块缩放因子（FP32）。
// 返回值：解压后的 4 维 bfloat4 向量。
inline bfloat4 latent_fp4_unpack4_bf16(uchar b0, uchar b1, float scale) {
  const uint4 c4 = uint4(b0 & 0xFu, b0 >> 4, b1 & 0xFu, b1 >> 4);
  return bfloat4(latent_fp4_decode4_f32(c4) * scale);
}

// 功能：将 1 个 32 位打包字（8 个 FP4 码字，对应半个 16 维块）按同一块缩放因子解压并写入两个 bfloat4。
// 参数：word 32 位打包字（按小端字节序存放 8 个 4 位码字）；scale 块缩放因子；dst 线程组目标 bfloat 指针（8 元素对齐）。
// 返回值：无。
inline void latent_fp4_unpack8_to_tg_bf16(uint word, float scale, threadgroup bfloat *dst) {
  const uint4 lo4 = (uint4(word) >> uint4(0u, 4u, 8u, 12u)) & 0xFu;
  const uint4 hi4 = (uint4(word) >> uint4(16u, 20u, 24u, 28u)) & 0xFu;
  *reinterpret_cast<threadgroup bfloat4 *>(dst) = bfloat4(latent_fp4_decode4_f32(lo4) * scale);
  *reinterpret_cast<threadgroup bfloat4 *>(dst + 4u) = bfloat4(latent_fp4_decode4_f32(hi4) * scale);
}

// 功能：将 1 个 32 位打包字（8 个 FP4 码字）按同一块缩放因子解压为 FP16 并写入线程组目标（经 bfloat 保证与 BF16 路径逐比特等价）。
// 参数：word 32 位打包字；scale 块缩放因子；dst 线程组目标 half 指针（8 元素对齐）。
// 返回值：无。
inline void latent_fp4_unpack8_to_tg_half(uint word, float scale, threadgroup half *dst) {
  const uint4 lo4 = (uint4(word) >> uint4(0u, 4u, 8u, 12u)) & 0xFu;
  const uint4 hi4 = (uint4(word) >> uint4(16u, 20u, 24u, 28u)) & 0xFu;
  *reinterpret_cast<threadgroup half4 *>(dst) = half4(float4(bfloat4(latent_fp4_decode4_f32(lo4) * scale)));
  *reinterpret_cast<threadgroup half4 *>(dst + 4u) = half4(float4(bfloat4(latent_fp4_decode4_f32(hi4) * scale)));
}
