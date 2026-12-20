#pragma once

// Video Sparse Attention (VSA) of the FastH3 variants (kernels/video/dit/vsa.metal, video/ops/VsaTable): FastVideo's VSA-H3
// contract on 64-token cubes. Inside the blocks the rows are stored in tile order (video/ops/VsaTable): every video cube
// of 4 x 4 x 4 latent tokens (t, h, w; partial at the grid edges) is a contiguous run of rows, the video tiles first in
// (t, h, w) tile order, then the dense prefix tiles (text and audio, each segment cut into 64-row chunks).
#include "metal/abi/video/AttentionABI.h"

#define H3_VSA_TILE 64          // tokens per full tile (4 x 4 x 4)
#define H3_VSA_MAX_TILES 6144   // tiles per request held in threadgroup memory by dit_vsa_route (24 KB)
#define H3_VSA_ROUTE_THREADS 256
#define H3_VSA_DENSE_CHUNKS 2   // dit_vsa_attention_dense_staged: 64-row chunks per threadgroup (128 threads each)

// dit_vsa_permute: dst[i] = src[index[i]], rows of D bf16 (i < rows)
struct VsaPermuteParams {
  int32_t rows, D;
};

// dit_vsa_pool / dit_vsa_route / dit_vsa_attention / dit_vsa_attention_qkfix
//   tiles int2 [T] (start row, rows); video tiles are [0, V), prefix tiles [V, T); the prefix rows are [Nv, M)
//   pooled Q / K / V, compressed output fp32 [H][Tp][128]; scores / softmax fp32 [H][Tp][Tp] (Tp = T rounded up to
//   32, zero pad rows); selection int32 [H][V][topk] (ascending tile indices)
struct VsaParams {
  int32_t M, Spad, H, T;  // rows (tile order), padded rows of the head-major tensors, heads, tiles
  int32_t Tp, tilesH, tilesW, localRadii;  // tiles padded to 32; 3D video tile grid H/W; localT | (localHW << 16)
  int32_t V, Nv, topk, nkb;  // video tiles, video rows (= start of the prefix rows), kept video tiles, key blocks/head
  int32_t nitems, head0, hb, flags;  // attention items (prefix tiles first), head range;
                                     // flags bit0: QKFIX split term,
                                     //       bit1: dense (every query chunk attends to [0, M); no gate term),
                                     //       bit2: force-keep 3D local tile neighborhood in dit_vsa_route,
                                     //       bit3: skip softmax writeback in dit_vsa_route (no compression branch),
                                     //       bit4: dit_vsa_attention -> write fine-stage (m, l) LSE for residual merge;
                                     //             dit_vsa_route -> head-adaptive dynamic threshold (mu + dynamicBeta * sigma)
  float score_scale;  // 1 / sqrt(128) (routing scores)
  float qk_scale;     // QKFIX attention / residual merge: log2(e) / sqrt(128)
  int32_t minTopk;    // lower bound on kept video tiles per (head, qt) in dynamic-threshold routing
  float dynamicBeta;  // beta in thresh = mean + beta * std (dit_vsa_route flags bit4)
};
