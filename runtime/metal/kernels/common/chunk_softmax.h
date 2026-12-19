#pragma once
#include <metal_stdlib>
using namespace metal;

// The softmax constants of the prompt-attention tiles: the chunk's
// (chunk_attention_tile.h), the sparse chunk's through it
// (sparse_chunk_tile.h) and relative attention's (relative_attention_part.h).
// Their scores are taken in powers of two, times SplashLog2E. A row's weights
// are 2^(score - reference), FP16: its reference sets the largest weight of its
// first step, its value scale counted in, at 2^SplashChunkHead.
constant constexpr float SplashLog2E = 1.44269504088896f;
constant constexpr float SplashChunkHead = 4.0f;
// The weight a row's reference is raised at: what the sum of the weights of a
// lane's eight tokens of a page, each at the largest value scale among those
// the row sees, may reach.
constant constexpr float SplashChunkMostWeight = 0x1p15f;
// A value scale counts in its token's logarithm as at least this, so that a
// token of zero values weighs its row's sum and not its reference.
constant constexpr float SplashChunkLeastValueScale = 0x1p-40f;
