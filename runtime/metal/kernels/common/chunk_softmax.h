#pragma once
#include <metal_stdlib>
using namespace metal;

// Scores are in powers of two, times SplashLog2E. A row's weights are 2^(score - reference) in FP16; its
// reference sets the largest weight of its first step at 2^SplashChunkHead.
constant constexpr float SplashLog2E = 1.44269504088896f;
constant constexpr float SplashChunkHead = 4.0f;
// The weight a row's reference is raised at: the most that eight tokens of a lane may sum to.
constant constexpr float SplashChunkMostWeight = 0x1p15f;
// The least a value scale counts as, so that a token of zero values weighs its row's sum, not its reference, and
// weights that overflow fp32 raise the reference even where every value is zero.
constant constexpr float SplashChunkLeastValueScale = 0x1p-40f;
