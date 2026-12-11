// MiniMax-H3-Image VAE decoder kernels the video decoder's cannot serve, copied from its templates under image_ names
// (kernels/video/vae; no host name there is instantiated again here):
//   image_vae_qkv_i8   the QKV GEMM with its fused epilogue (linear.metal vae_gemm, EPI_QKV) at width 1024:
//                      +bias -> per-head RMS q / k norm (non-affine, fp32) -> RoPE (32 of 64 dims) ->
//                      fp16 head-major Q, K, V [tile][16][Spad][64]  (weight rows reordered q | k | v)
//   image_vae_embed    folded post_quant_conv + x_embedder (fp32), register tokens, zero token -> fp32 residual, for
//                      2D tiles of TH x TW latents (io.metal vae_embed)
//   image_vae_finish   the stitch of a batch of tiles into the canvas, ImageNet un-normalisation, clamp, x 255,
//                      truncation to uint8 (io.metal vae_finish without the temporal parts)
#include "metal/abi/video/ImageABI.h"
#include "metal/kernels/video/common/quant.h"

using namespace h3;

// ---- QKV ---------------------------------------------------------------------------------------------------------
// Columns [q heads 0..15 | k | v] x 64; a TN = 128 tile is two heads of one part.
// Pass 1: acc * sa[row] * sw[col] + bias -> fp32 threadgroup tile [TM][128]. Pass 2: one simdgroup per row, lane l
// holds dims 4 (l % 16)..+3 of head (l / 16):
//   q/k: y = x * rsqrt(mean_64(x^2) + eps)   (non-affine, fp32)
//        d < 16       : y[d] cos[d] - y[d+16] sin[d]
//        16 <= d < 32 : y[d] cos[d] + y[d-16] sin[d]       (rotate_half on 32 dims; cos, sin [S][32])
//        d >= 32      : pass through
//   v  : copy.  -> fp16 [tile][16][Spad][64]
template <int TM, int TN, int NSG, class Op, class TA, class TB>
inline void image_vae_qkv_tile(thread Op &op, thread TA &a, thread TB &b, int m0, int n0, device const float *sa,
                               device const float *sw, device const float *bias, constant VaeParams &p,
                               device half *Qh, device half *Kh, device half *Vh, device const float *cosT,
                               device const float *sinT, threadgroup float *tile, ushort sg, ushort lane) {
  constexpr int D = H3_IMAGE_VAE_HIDDEN, HD = H3_IMAGE_VAE_HEAD_DIM, R = H3_IMAGE_VAE_ROTARY;
  static_assert(TN == 2 * HD, "a 128-wide tile is two heads of one part");
  static_assert(R == 32, "the rotation pairs lanes 4 apart: 16 dims = 4 lanes of 4");
  auto c = op.template get_destination_cooperative_tensor<TA, TB, int>();
#pragma unroll
  for (ushort i = 0; i < c.get_capacity(); ++i)
    if (c.is_valid_element(i)) c[i] = 0;
  op.run(a, b, c);
  const ushort cap = c.get_capacity();
#pragma unroll
  for (ushort i0 = 0; i0 < cap; i0 += 4) {
    bool run4 = (cap % 4 == 0) && c.is_valid_element(i0) && c.is_valid_element(i0 + 3);
    int r = 0, cc = 0;
    if (run4) {
      auto a0 = c.get_multidimensional_index(i0);
      auto a3 = c.get_multidimensional_index(i0 + 3);
      r = a0[1];
      cc = a0[0];
      run4 = a3[1] == a0[1] && a3[0] == a0[0] + 3 && (cc & 3) == 0;
    }
    if (run4) {
      int row = m0 + r;
      float4 v = float4(float(c[i0]), float(c[i0 + 1]), float(c[i0 + 2]), float(c[i0 + 3]));
      if (row < p.M) v *= sa[row] * ld4(sw + n0 + cc);
      v += ld4(bias + n0 + cc);
      *(threadgroup float4 *)(tile + r * TN + cc) = v;
    } else {
      for (ushort i = i0; i < i0 + 4 && i < cap; ++i) {
        if (!c.is_valid_element(i)) continue;
        auto idx = c.get_multidimensional_index(i);
        int row = m0 + idx[1], col = n0 + idx[0];
        tile[idx[1] * TN + idx[0]] = row < p.M ? float(c[i]) * (sa[row] * sw[col]) + bias[col] : 0.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int part = n0 / D, head = (n0 % D) / HD + lane / 16, dl = lane & 15, d = 4 * dl;
  device half *dstb = part == 0 ? Qh : (part == 1 ? Kh : Vh);
  for (int r = sg; r < TM; r += NSG) {
    int row = m0 + r;
    if (row >= p.M) break;
    const int tb = row / p.S, rr = row - tb * p.S;
    float4 y = *(threadgroup float4 *)(tile + r * TN + 4 * lane);
    if (part < 2) {
      float ss = dot(y, y);
      ss += simd_shuffle_xor(ss, 1);
      ss += simd_shuffle_xor(ss, 2);
      ss += simd_shuffle_xor(ss, 4);
      ss += simd_shuffle_xor(ss, 8);
      y = y * rsqrt(ss / float(HD) + p.eps);
      float4 up = simd_shuffle_down(y, ushort(4)), dn = simd_shuffle_up(y, ushort(4));
      if (dl < 8) {
        float4 cs = ld4(cosT + rr * R + d), sn = ld4(sinT + rr * R + d);
        y = dl < 4 ? y * cs - up * sn : y * cs + dn * sn;
      }
    }
    *(device half4 *)(dstb + ((ulong(tb) * p.H + head) * p.Spad + rr) * HD + d) = half4(y);
  }
}

// Arguments at the video GEMM's indices (linear.metal vae_gemm), so the host binds both alike; buffer 5 (the
// residual) is not read.
template <int TM, int TN, int NSG>
kernel void image_vae_qkv(device int8_t *A [[buffer(0)]], device int8_t *W [[buffer(1)]],
                          device const float *sa [[buffer(2)]], device const float *sw [[buffer(3)]],
                          device const float *bias [[buffer(4)]], device const float *cosT [[buffer(6)]],
                          constant VaeParams &p [[buffer(7)]], device half *Qh [[buffer(8)]],
                          device half *Kh [[buffer(9)]], device half *Vh [[buffer(10)]],
                          device const float *sinT [[buffer(11)]], uint2 tg0 [[threadgroup_position_in_grid]],
                          uint2 ng [[threadgroups_per_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  const uint2 tg = swz(tg0, ng, p.swizzle);
  threadgroup float tile[TM * TN];
  auto tA = mk<int8_t>(A, p.K, p.M);
  auto tW = mk<int8_t>(W, p.K, p.N);
  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  const int m0 = tg.y * TM, n0 = tg.x * TN;
  if (m0 + TM <= p.M && n0 + TN <= p.N) {
    auto a = tA.template slice<dynamic_extent, TM>(0, m0);
    auto b = tW.template slice<dynamic_extent, TN>(0, n0);
    image_vae_qkv_tile<TM, TN, NSG, decltype(op), decltype(a), decltype(b)>(op, a, b, m0, n0, sa, sw, bias, p, Qh, Kh,
                                                                          Vh, cosT, sinT, tile, sg, lane);
  } else {
    auto a = tA.slice(0, m0);
    auto b = tW.slice(0, n0);
    image_vae_qkv_tile<TM, TN, NSG, decltype(op), decltype(a), decltype(b)>(op, a, b, m0, n0, sa, sw, bias, p, Qh, Kh,
                                                                          Vh, cosT, sinT, tile, sg, lane);
  }
}
template [[host_name("image_vae_qkv_i8")]] [[kernel]] void image_vae_qkv<H3_VAE_QKV_TM, H3_VAE_TN, H3_VAE_NSG>(
    device int8_t *, device int8_t *, device const float *, device const float *, device const float *,
    device const float *, constant VaeParams &, device half *, device half *, device half *, device const float *,
    uint2, uint2, ushort, ushort);

// ---- input ---------------------------------------------------------------------------------------------------------
// One thread per (row, 4 output channels). lat: de-normalised fp32 channels-last [LH][LW][24]; tiles: the batch's
// records. Rows r < n = S - 5: We' z + be' (We' = We Wpq, be' = We bpq + be, folded in fp64 by the converter);
// rows n..n+3: register tokens; row n+4: zero (diffusers' all-zero suffix token).
kernel void image_vae_embed(device const float *lat [[buffer(0)]], device const float *We [[buffer(1)]],
                            device const float *be [[buffer(2)]], device const float *reg [[buffer(3)]],
                            device float *X [[buffer(4)]], device const ImageVaeTile *tiles [[buffer(5)]],
                            constant ImageVaeEmbedParams &p [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
  constexpr int D = H3_IMAGE_VAE_HIDDEN, C = H3_IMAGE_VAE_LATENT, P = H3_IMAGE_VAE_PATCH;
  const int c4 = int(gid.x) * 4, row = int(gid.y);
  if (row >= p.M || c4 >= D) return;
  const int b = row / p.S, r = row - b * p.S, n = p.S - (H3_IMAGE_VAE_REGISTERS + 1);
  float4 y = float4(0.0f);
  if (r < n) {
    const int hh = r / p.TW, ww = r - hh * p.TW;
    const int ly = tiles[b].y0 / P + hh, lx = tiles[b].x0 / P + ww;
    device const float *z = lat + (ulong(ly) * p.LW + lx) * C;
    float4 acc = ld4(be + c4);
    for (int c = 0; c < C; ++c) {
      float zc = z[c];
      acc += zc * float4(We[(c4 + 0) * C + c], We[(c4 + 1) * C + c], We[(c4 + 2) * C + c], We[(c4 + 3) * C + c]);
    }
    y = acc;
  } else if (r < n + H3_IMAGE_VAE_REGISTERS) {
    y = ld4(reg + (r - n) * D + c4);
  }
  *(device float4 *)(X + ulong(row) * D + c4) = y;
}

// ---- output --------------------------------------------------------------------------------------------------------
// AutoencoderKLMiniMaxH3Image._stitch_tiles semantics: blend with the ORIGINAL upper tile over the top overlap, then
// with the ORIGINAL left tile over the left overlap, as a (1 - p / e) + b (p / e); keep the first keptH rows and keptW
// columns; then the pipeline's clamp(x * std + mean, 0, 1) * 255, truncated to uint8 (decoders.py:154-163).
// OUT: fp32 proj_out tokens of the ring slots [slot][S][768]; channel n = c 256 + py 16 + px; token = (y / 16) TW + x / 16.
// Thread (x, y, k): pixel (x, y) of the batch's tile k, from its origin.
static inline float image_tval(device const float *OUT, constant ImageVaeFinishParams &p, int slot, int r, int q,
                               int c) {
  const int tok = (r >> 4) * p.TW + (q >> 4);
  const int n = c * 256 + (r & 15) * 16 + (q & 15);
  return OUT[(ulong(slot) * p.S + tok) * H3_IMAGE_VAE_PATCH_OUT + n];
}
kernel void image_vae_finish(device const float *OUT [[buffer(0)]], device const ImageVaeTile *tiles [[buffer(1)]],
                             device uchar *U8 [[buffer(2)]], device atomic_uint *bad [[buffer(3)]],
                             constant ImageVaeFinishParams &p [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
  // bad[0]: count of non-finite stitched values (bit test: survives fast-math)
  const int q = int(gid.x), r = int(gid.y);
  device const ImageVaeTile &t = tiles[gid.z];
  if (r >= t.keptH || q >= t.keptW) return;
  const int y = t.y0 + r, x = t.x0 + q;
  if (y >= p.H || x >= p.W) return;
  for (int c = 0; c < 3; ++c) {
    float v = image_tval(OUT, p, t.slot, r, q, c);
    if (t.top > 0 && r < t.top) {
      const int e = t.top;
      float a = image_tval(OUT, p, t.slotUp, r + p.TPH - e, q, c);
      float w = float(r) / float(e);
      v = a * (1.0f - w) + v * w;
    }
    if (t.left > 0 && q < t.left) {
      const int e = t.left;
      float a = image_tval(OUT, p, t.slotLeft, r, q + p.TPW - e, c);
      float w = float(q) / float(e);
      v = a * (1.0f - w) + v * w;
    }
    if ((as_type<uint>(v) & 0x7f800000u) == 0x7f800000u) atomic_fetch_add_explicit(bad, 1u, memory_order_relaxed);
    float z = clamp(v * p.ps[c] + p.pm[c], 0.0f, 1.0f);
    U8[(ulong(y) * p.W + x) * 3 + c] = uchar(z * 255.0f);
  }
}
