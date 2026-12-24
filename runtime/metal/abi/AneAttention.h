#pragma once

// The GPU side of a full layer's attention shared with the Neural Engine
// (ops/AneAttention.cpp): Gemma 4 26B-A4B's 16 query heads over 2 KV heads of
// 512 dimensions, stored as a view in pages of 8 x 256.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/KvExtent.h"

#define ANE_ATTENTION_KV_HEADS 2u
#define ANE_ATTENTION_GROUP 8u
#define ANE_ATTENTION_HEAD_DIMENSION 512u
// The channels of a surface, KV head after KV head: of the queries (a column
// a query head of a row), of a piece's keys and values (a column a token),
// and of an output, which holds after them each KV head's largest score and
// then each one's largest probability.
#define ANE_ATTENTION_CHANNELS (ANE_ATTENTION_KV_HEADS * ANE_ATTENTION_HEAD_DIMENSION)
#define ANE_ATTENTION_OUTPUT_CHANNELS (ANE_ATTENTION_CHANNELS + 2u * ANE_ATTENTION_KV_HEADS)
// The history tokens of a piece, one evaluation's keys and values, and the
// most pieces a layer gives the Neural Engine.
#define ANE_ATTENTION_PIECE_TOKENS 4096u
#define ANE_ATTENTION_PIECES 4u

// Staged queries [KV head][chunk_stride rows][query head][dimension] as the
// columns of a surface of `stride` halves a channel; columns past `rows` rows
// are zero.
struct AneAttentionQueryParams {
  uint32_t rows;
  uint32_t chunk_stride;
  uint32_t stride;
};

// The pages of a piece from table entry first_page on, as FP16 surfaces of
// `stride` halves a channel.
struct AneAttentionPieceParams {
  SplashKvLayer kv;
  uint32_t first_page;
  uint32_t stride;
};

// The outputs a reduce joins: `pieces` of them, `stride` halves a channel.
struct AneAttentionJoinParams {
  uint32_t pieces;
  uint32_t stride;
};

static_assert(sizeof(AneAttentionQueryParams) == 12, "ANE attention query parameters are 12 bytes");
static_assert(sizeof(AneAttentionPieceParams) == 16, "ANE attention piece parameters are 16 bytes");
static_assert(sizeof(AneAttentionJoinParams) == 8, "ANE attention join parameters are 8 bytes");
static_assert(ANE_ATTENTION_PIECE_TOKENS % SPLASH_TARGET_KV_BLOCK_TOKENS == 0, "a piece holds whole pages");
