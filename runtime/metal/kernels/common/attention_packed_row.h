#pragma once

#include "metal/abi/KernelABI.h"

// A layer's packed projection row, which its attention input projection
// writes: its QHeads query heads' queries and, gated, their output gates,
// then its K heads and its V heads, HeadDim values each. Where a gated row
// holds the gates (ops::CompiledAttention::gatesAfterQueries):
// - SplashGateEachHead: each query head's after its own queries, as Qwen3.5's
//   gated q_proj holds them;
// - SplashGateAfterQueries: every head's after every head's queries, as Muse
//   Glimmer's gate projection (a GGUF's attn_gate) writes them beside its
//   q projection, a segment of its own where the two differ in format.
enum SplashAttentionGate : uint { SplashGateNone, SplashGateEachHead, SplashGateAfterQueries };

template <uint QHeads, uint HeadDim, SplashAttentionGate Gate> struct SplashPackedRow {
  // The queries and gates of every query head, after which the K heads start.
  static constexpr constant uint QueryWidth = (Gate == SplashGateNone ? 1 : 2) * QHeads * HeadDim;
  // The first value of query head `head`'s queries in a row, and of its gate
  // in the row that starts at value `row` of the rows.
  static uint query(uint head) { return head * (Gate == SplashGateEachHead ? 2 * HeadDim : HeadDim); }
  static ulong gate(ulong row, uint head) {
    return Gate == SplashGateEachHead ? row + head * 2 * HeadDim + HeadDim : row + QHeads * HeadDim + head * HeadDim;
  }
};
