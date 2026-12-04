#pragma once

// MiniMax-H3-Image VAE decoder (2D ViT, 24 layers, width 1024) shapes shared by host code and kernels
// (runtime/video/image/ImageVaeDecoder, kernels/video/image/vae.metal). Its linears, producers, attention and GLU are
// the video decoder's kernels with run-time dims (VaeABI.h, VaeParams); the kernels here are the ones the video
// decoder fixes to its own dims: the QKV epilogue (2048-wide parts, 48 rotary dims), the embedding (2048 wide, 3D
// tile-clips) and the finish (3072 channels, 4-frame tokens, a compile-time tile cap).
#include "metal/abi/video/VaeABI.h"

#define H3_IMAGE_VAE_LAYERS 24       // layers of the released decoder (a manifest may hold fewer: synthetic tests)
#define H3_IMAGE_VAE_HIDDEN 1024
#define H3_IMAGE_VAE_HEADS 16
#define H3_IMAGE_VAE_HEAD_DIM 64
#define H3_IMAGE_VAE_FFN 4096        // SwiGLU width; fc1 holds 2 x 4096 rows (gate | up)
#define H3_IMAGE_VAE_PATCH 16        // pixels per latent side
#define H3_IMAGE_VAE_PATCH_OUT 768   // proj_out: 3 colours x 16 x 16 pixels, channel c 256 + py 16 + px
#define H3_IMAGE_VAE_LATENT 24
#define H3_IMAGE_VAE_REGISTERS 4     // register tokens, then one zero token, after the latent tokens
#define H3_IMAGE_VAE_TILE 16         // latent tile side (256 px); a canvas side of at most 256 px is one tile of it
#define H3_IMAGE_VAE_TILE_ROWS (H3_IMAGE_VAE_TILE * H3_IMAGE_VAE_TILE + H3_IMAGE_VAE_REGISTERS + 1)  // 261
#define H3_IMAGE_VAE_ROTARY 32       // rotated dims per head: (h, w) x 8 frequencies, twice

// One decoded tile of a canvas, in the decode's row-major tile order. Pixels are canvas pixels.
struct ImageVaeTile {
  int32_t y0, x0;          // tile origin (multiples of 16)
  int32_t top, left;       // overlap blended with the tile above / to the left (0: none)
  int32_t keptH, keptW;    // rows / columns this tile writes, from its origin
  int32_t slot, slotUp, slotLeft;  // proj_out ring slots of this tile and of the tiles above and to the left
  int32_t pad0, pad1, pad2;
};

// image_vae_embed: rows of a batch of tiles, S = TH TW + 5 each.
struct ImageVaeEmbedParams {
  int32_t M, S, TH, TW;  // rows, rows per tile, tile latent height / width
  int32_t LH, LW, pad0, pad1;  // latent height / width of the canvas
};

// image_vae_finish: a batch of tiles -> uint8 canvas pixels.
struct ImageVaeFinishParams {
  int32_t S, TW, TPH, TPW;  // rows per tile, tile latent width, tile pixel height / width
  int32_t H, W, pad0, pad1; // canvas pixels
  float pm[4], ps[4];       // pixel mean / std
};
