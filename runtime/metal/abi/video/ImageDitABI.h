#pragma once

// The image DiT's own GEMM instances (host names image_dit_*), compiled beside the video DiT's in
// kernels/video/dit/linear.metal and qkfix.metal, where the templates they instantiate or follow live. Only the image
// DiT dispatches them (runtime/video/image/ImageDit.mm), through a copy of the shared device row with the kernel name
// and tile changed, when its profile row names them (ImageProfile.hpp: the M6 row). Every video instance keeps its
// template arguments.

// image_dit_fc2_kloop: fc2 (K = 14336) in K blocks of BK with a threadgroup barrier before each block
#define H3_IMAGE_FC2_TM 64
#define H3_IMAGE_FC2_TN 128
#define H3_IMAGE_FC2_NSG 4
#define H3_IMAGE_FC2_BK 1792  // 14336 = 8 x 1792
// image_dit_fc1_swiglu_kloop: fc1 + SwiGLU (K = 5376) the same way, tile swizzle 4 as dit_fc1_swiglu
#define H3_IMAGE_FC1_TM 64
#define H3_IMAGE_FC1_TN 128
#define H3_IMAGE_FC1_NSG 4
#define H3_IMAGE_FC1_GM 4
#define H3_IMAGE_FC1_BK 1792  // 5376 = 3 x 1792
// image_dit_qkfix_qkv_tm64: dit_qkfix_qkv's template at 64 tile rows (threadgroup tile 64 x 128 fp32 = 32768 bytes)
#define H3_IMAGE_QKFIX_TM 64
