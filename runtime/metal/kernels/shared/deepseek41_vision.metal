// DeepSeek-V4.1 视觉编码器专用 Metal 核函数（与官方 inference/vision.py 逐算子对齐）：
// 1. patchify：uint8 RGB [H, W, 3] -> bf16 [padded_patches, 640]（通道优先 [3, 14, 14] 并归一到 [-1, 1]）；
// 2. rope：清零 fp32 残差缓冲并预计算 2D RoPE 表 [patches, 32]；
// 3. rms_norm：fp32 [rows, 1024] -> bf16 [padded_rows, 1024]（含尾部填充行清零）；
// 4. qkv_prepare：拆分 Q/K/V 到 [16, padded_tokens, 64] 并对 Q/K 施加半拆分 2D RoPE；
// 5. swiglu：拆分 gate/up [rows, 5632] -> bf16 [padded_rows, 2816]；
// 6. aligner_unfold：3x3 右/下零填充空间展开 [n_vit_h, n_vit_w, 1024] -> bf16 [padded_out_rows, 9216]；
// 7. assemble_span：拼装 [image_start] + ([aligner_row * n_llm_w] + [image_newline]) * n_llm_h + [image_end]。

#include "metal/abi/Vision.h"
#include <metal_stdlib>

using namespace metal;

constant uint kDs41VisionHeads = 16;
constant uint kDs41VisionHeadDim = 64;
constant uint kDs41VisionRopeDim = 32;
constant uint kDs41VisionHidden = 1024;
static_assert(kDs41VisionHeads * kDs41VisionHeadDim == kDs41VisionHidden, "vision heads * head_dim == hidden");
constant uint kDs41VisionPatch = 14;
constant uint kDs41VisionPatchValues = 3 * 14 * 14;
constant uint kDs41VisionPatchDim = 640;
constant uint kDs41VisionDownsample = 3;
constant uint kDs41VisionMergedDim = 1024 * 9;

// 功能：将 uint8 RGB 图像切分为 14x14 补丁并归一化至 [-1, 1]，按 [C, 14, 14] 写入 640 维对齐行（尾部及填充行置零）。
// 参数：pixels 源像素 [H*W*3]；patches 输出补丁行 [padded_patches, 640]；params 网格参数；token 行号；tid 线程号。
kernel void deepseek41_vision_patchify(device const uchar *pixels [[buffer(0)]],
                                       device bfloat *patches [[buffer(1)]],
                                       constant VisionGridParams &params [[buffer(2)]],
                                       uint token [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  const uint total_patches = params.grid_height * params.grid_width;
  device bfloat *row = patches + ulong(token) * kDs41VisionPatchDim;
  if (token >= total_patches) {
    for (uint f = tid; f < kDs41VisionPatchDim; f += 256) row[f] = bfloat(0.0f);
    return;
  }
  const uint py = token / params.grid_width;
  const uint px = token % params.grid_width;
  const uint image_width = params.grid_width * kDs41VisionPatch;
  for (uint f = tid; f < kDs41VisionPatchDim; f += 256) {
    if (f >= kDs41VisionPatchValues) {
      row[f] = bfloat(0.0f);
      continue;
    }
    const uint c = f / (kDs41VisionPatch * kDs41VisionPatch);
    const uint within = f % (kDs41VisionPatch * kDs41VisionPatch);
    const uint y = py * kDs41VisionPatch + within / kDs41VisionPatch;
    const uint x = px * kDs41VisionPatch + within % kDs41VisionPatch;
    const float v = float(pixels[(ulong(y) * image_width + x) * 3u + c]) * (1.0f / 255.0f);
    row[f] = bfloat((v - 0.5f) * 2.0f);
  }
}

// 功能：清零 fp32 残差流并计算每个补丁的 2D RoPE cos/sin 表（前 16 维编码行坐标 y，后 16 维编码列坐标 x）。
// 参数：hidden fp32 残差缓冲；rope_cos/rope_sin 输出表 [patches, 32]；params 网格参数；token 补丁号；tid 线程号。
kernel void deepseek41_vision_prepare_rope(device float *hidden [[buffer(0)]],
                                           device float *rope_cos [[buffer(1)]],
                                           device float *rope_sin [[buffer(2)]],
                                           constant VisionGridParams &params [[buffer(3)]],
                                           uint token [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
  reinterpret_cast<device float4 *>(hidden)[ulong(token) * (kDs41VisionHidden >> 2) + tid] = float4(0.0f);
  const uint total_patches = params.grid_height * params.grid_width;
  if (token < total_patches && tid < kDs41VisionRopeDim) {
    const uint y = token / params.grid_width;
    const uint x = token % params.grid_width;
    const uint pos = tid < 16u ? y : x;
    const uint freq = tid & 15u;
    const float inv_freq = precise::pow(SPLASH_DEEPSEEK41_VISION_ROPE_THETA, -float(2u * freq) / 32.0f);
    const float angle = float(pos) * inv_freq;
    rope_cos[ulong(token) * kDs41VisionRopeDim + tid] = precise::cos(angle);
    rope_sin[ulong(token) * kDs41VisionRopeDim + tid] = precise::sin(angle);
  }
}

// 功能：对 fp32 视觉残差行执行 RMSNorm 并输出 bf16（width=1024 走单趟 float4 寄存器缓存 + bfloat4 合并写，全局读减半）。
// 参数：input fp32 输入；weight bf16 权重；output bf16 输出；params 形状与 eps；row 行号；tid/lane/sg 线程索引。
kernel void deepseek41_vision_rms_norm(device const float *input [[buffer(0)]],
                                       device const bfloat *weight [[buffer(1)]],
                                       device bfloat *output [[buffer(2)]],
                                       constant DeepSeek41VisionRmsParams &params [[buffer(3)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= params.padded_rows) return;
  device bfloat *dst = output + ulong(row) * params.width;
  if (params.width == kDs41VisionHidden) {
    device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(dst);
    if (row >= params.rows) {
      dst4[tid] = bfloat4(bfloat(0.0f));
      return;
    }
    const float4 v = reinterpret_cast<device const float4 *>(input + ulong(row) * kDs41VisionHidden)[tid];
    float sum_sq = fma(v.x, v.x, 0.0f);
    sum_sq = fma(v.y, v.y, sum_sq);
    sum_sq = fma(v.z, v.z, sum_sq);
    sum_sq = fma(v.w, v.w, sum_sq);
    sum_sq = simd_sum(sum_sq);
    threadgroup float partials[8];
    if (lane == 0) partials[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float total = 0.0f;
      for (uint i = 0; i < 8; ++i) total += partials[i];
      partials[0] = rsqrt(total / float(kDs41VisionHidden) + params.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = partials[0];
    const float4 w = float4(reinterpret_cast<device const bfloat4 *>(weight)[tid]);
    dst4[tid] = bfloat4((v * scale) * w);
    return;
  }
  if (row >= params.rows) {
    for (uint d = tid; d < params.width; d += 256) dst[d] = bfloat(0.0f);
    return;
  }
  device const float *src = input + ulong(row) * params.width;
  float sum_sq = 0.0f;
  for (uint d = tid; d < params.width; d += 256) {
    const float v = src[d];
    sum_sq = fma(v, v, sum_sq);
  }
  sum_sq = simd_sum(sum_sq);
  threadgroup float partials[8];
  if (lane == 0) partials[sg] = sum_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += partials[i];
    partials[0] = rsqrt(total / float(params.width) + params.epsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = partials[0];
  for (uint d = tid; d < params.width; d += 256) {
    dst[d] = bfloat(src[d] * scale * float(weight[d]));
  }
}

// 功能：将 wqkv 输出 [tokens, 3072] 按 bfloat2/float2 向量化零循环拆分为 [16, padded_tokens, 64] 并对 Q/K 施加半拆分 2D RoPE。
// 参数：qkv 投影输出；rope_cos/rope_sin 2D RoPE 表；queries/keys/values 输出缓冲；params token 数；token 位置；tid 线程索引。
kernel void deepseek41_vision_qkv_prepare(device const bfloat *qkv [[buffer(0)]],
                                          device const float *rope_cos [[buffer(1)]],
                                          device const float *rope_sin [[buffer(2)]],
                                          device bfloat *queries [[buffer(3)]],
                                          device bfloat *keys [[buffer(4)]],
                                          device bfloat *values [[buffer(5)]],
                                          constant VisionQkvParams &params [[buffer(6)]],
                                          uint token [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
  if (token >= params.padded_tokens) return;
  const uint head_stride = params.padded_tokens * kDs41VisionHeadDim;
  const uint head = tid >> 4;
  const uint lane16 = tid & 15u;
  if (token >= params.tokens) {
    const ulong dst4 = ulong(head) * (head_stride >> 2) + ulong(token) * 16u + lane16;
    reinterpret_cast<device bfloat4 *>(queries)[dst4] = bfloat4(bfloat(0.0f));
    reinterpret_cast<device bfloat4 *>(keys)[dst4] = bfloat4(bfloat(0.0f));
    reinterpret_cast<device bfloat4 *>(values)[dst4] = bfloat4(bfloat(0.0f));
    return;
  }
  // 16 头 x 每头 16 组 float2/bfloat2（覆盖 32 对半拆分 RoPE）= 256 线程零循环完成整行。
  const float2 c = reinterpret_cast<device const float2 *>(rope_cos + ulong(token) * kDs41VisionRopeDim)[lane16];
  const float2 s = reinterpret_cast<device const float2 *>(rope_sin + ulong(token) * kDs41VisionRopeDim)[lane16];
  device const bfloat2 *row2 = reinterpret_cast<device const bfloat2 *>(qkv + ulong(token) * (3u * kDs41VisionHidden));
  const ulong base_in2 = ulong(head) * 32u;
  const float2 q0 = float2(row2[base_in2 + lane16]);
  const float2 q1 = float2(row2[base_in2 + 16u + lane16]);
  const float2 k0 = float2(row2[512u + base_in2 + lane16]);
  const float2 k1 = float2(row2[512u + base_in2 + 16u + lane16]);
  const bfloat2 v0 = row2[1024u + base_in2 + lane16];
  const bfloat2 v1 = row2[1024u + base_in2 + 16u + lane16];
  const ulong base_out2 = ulong(head) * (head_stride >> 1) + ulong(token) * 32u;
  device bfloat2 *q_out2 = reinterpret_cast<device bfloat2 *>(queries);
  device bfloat2 *k_out2 = reinterpret_cast<device bfloat2 *>(keys);
  device bfloat2 *v_out2 = reinterpret_cast<device bfloat2 *>(values);
  q_out2[base_out2 + lane16] = bfloat2(q0 * c - q1 * s);
  q_out2[base_out2 + 16u + lane16] = bfloat2(q1 * c + q0 * s);
  k_out2[base_out2 + lane16] = bfloat2(k0 * c - k1 * s);
  k_out2[base_out2 + 16u + lane16] = bfloat2(k1 * c + k0 * s);
  v_out2[base_out2 + lane16] = v0;
  v_out2[base_out2 + 16u + lane16] = v1;
}

// 功能：对视觉 MLP w1 的门控/上升拼接输出 [rows, 2*inter_dim] 执行四路向量化 SwiGLU（silu(gate) * up），填充行清零。
// 参数：gate_up 输入；out 输出 [padded_rows, inter_dim]；params 行数与中间维；row 行号；tid 线程索引。
kernel void deepseek41_vision_swiglu(device const bfloat *gate_up [[buffer(0)]],
                                     device bfloat *out [[buffer(1)]],
                                     constant DeepSeek41VisionSwigluParams &params [[buffer(2)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  if (row >= params.padded_rows) return;
  device bfloat *dst = out + ulong(row) * params.inter_dim;
  if ((params.inter_dim & 3u) == 0u) {
    const uint inter4 = params.inter_dim >> 2;
    device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(dst);
    if (row >= params.rows) {
      for (uint d4 = tid; d4 < inter4; d4 += 256u) dst4[d4] = bfloat4(bfloat(0.0f));
      return;
    }
    device const bfloat4 *src4 = reinterpret_cast<device const bfloat4 *>(gate_up) + ulong(row) * (2u * inter4);
    for (uint d4 = tid; d4 < inter4; d4 += 256u) {
      const float4 gate = float4(src4[d4]);
      const float4 up = float4(src4[d4 + inter4]);
      const float4 silu = gate / (float4(1.0f) + exp(-gate));
      dst4[d4] = bfloat4(silu * up);
    }
    return;
  }
  if (row >= params.rows) {
    for (uint d = tid; d < params.inter_dim; d += 256) dst[d] = bfloat(0.0f);
    return;
  }
  device const bfloat *src = gate_up + ulong(row) * (2u * params.inter_dim);
  for (uint d = tid; d < params.inter_dim; d += 256) {
    const float gate = float(src[d]);
    const float up = float(src[d + params.inter_dim]);
    const float silu = gate / (1.0f + exp(-gate));
    dst[d] = bfloat(silu * up);
  }
}

// 功能：将 ViT 归一化输出 [grid_h * grid_w, 1024] 按 3x3 补零并执行与 F.unfold 一致的通道优先空间展开（输出 [padded_out_rows, 9216]）。
// 参数：input ViT 后归一化输出；output Aligner 输入缓冲；params 网格与输出行数；row 输出行号；tid 线程索引。
kernel void deepseek41_vision_aligner_unfold(device const bfloat *input [[buffer(0)]],
                                             device bfloat *output [[buffer(1)]],
                                             constant DeepSeek41VisionUnfoldParams &params [[buffer(2)]],
                                             uint row [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
  if (row >= params.padded_out_rows) return;
  device bfloat *dst = output + ulong(row) * kDs41VisionMergedDim;
  if (row >= params.out_rows) {
    device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(dst);
    for (uint d4 = tid; d4 < (kDs41VisionMergedDim >> 2); d4 += 256u) dst4[d4] = bfloat4(bfloat(0.0f));
    return;
  }
  const uint out_w = (params.grid_width + kDs41VisionDownsample - 1u) / kDs41VisionDownsample;
  const uint by = row / out_w;
  const uint bx = row % out_w;
  for (uint d = tid; d < kDs41VisionMergedDim; d += 256) {
    const uint channel = d / 9u;
    const uint within = d % 9u;
    const uint sy = by * kDs41VisionDownsample + within / 3u;
    const uint sx = bx * kDs41VisionDownsample + within % 3u;
    if (sy < params.grid_height && sx < params.grid_width) {
      dst[d] = input[(ulong(sy) * params.grid_width + sx) * kDs41VisionHidden + channel];
    } else {
      dst[d] = bfloat(0.0f);
    }
  }
}

// 功能：将 Aligner 输出行与 image_start / image_newline / image_end 边界嵌入按官方阅读顺序四路向量化拼装为语言模型图像区嵌入。
// 参数：aligner_out Aligner 输出 [llm_h * llm_w, hidden]；delimiters 边界嵌入 [3, hidden]；embeddings 目标输出；params 维度；row 目标行号；tid 线程索引。
kernel void deepseek41_vision_assemble_span(device const bfloat *aligner_out [[buffer(0)]],
                                            device const bfloat *delimiters [[buffer(1)]],
                                            device bfloat *embeddings [[buffer(2)]],
                                            constant DeepSeek41VisionAssembleParams &params [[buffer(3)]],
                                            uint row [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
  const uint total_rows = params.llm_height * (params.llm_width + 1u) + 2u;
  if (row >= total_rows) return;
  const uint hidden = params.hidden_size;
  device const bfloat *src = nullptr;
  if (row == 0u) {
    src = delimiters; // image_start
  } else if (row == total_rows - 1u) {
    src = delimiters + ulong(2u) * hidden; // image_end
  } else {
    const uint body = row - 1u;
    const uint stride = params.llm_width + 1u;
    const uint r = body / stride;
    const uint c = body % stride;
    if (c == params.llm_width) {
      src = delimiters + ulong(hidden); // image_newline
    } else {
      src = aligner_out + ulong(r * params.llm_width + c) * hidden;
    }
  }
  device bfloat *dst = embeddings + ulong(row) * hidden;
  if ((hidden & 3u) == 0u) {
    const uint hidden4 = hidden >> 2;
    device const bfloat4 *src4 = reinterpret_cast<device const bfloat4 *>(src);
    device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(dst);
    for (uint d4 = tid; d4 < hidden4; d4 += 256u) dst4[d4] = src4[d4];
    return;
  }
  for (uint d = tid; d < hidden; d += 256) dst[d] = src[d];
}
