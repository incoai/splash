#pragma once

// Parameter layouts of an MTP head's own kernels (kernels/shared/mtp_head.metal)
// and their host dispatch (ops/MtpHead.hpp).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The threads of a threadgroup of either kernel, and the most keys a head's
// query attends: its context ring's and its chain's own.
#define SPLASH_MTP_HEAD_THREADS 128u
#define SPLASH_MTP_HEAD_KEYS 1040u

// One query row of `query_heads` heads of `dimension` values, without
// positions, over the K/V rows of `kv_heads` heads (every head's keys, then
// every head's values): `ring_count` rows of a ring of `ring_rows` from row
// `ring_first` on, then the first `chain_rows` of the chain's.
struct MtpAttentionParams {
  uint32_t query_heads;
  uint32_t kv_heads;
  uint32_t dimension;
  uint32_t ring_rows;
  uint32_t ring_first;
  uint32_t ring_count;
  uint32_t chain_rows;
  float scale;
};
static_assert(sizeof(MtpAttentionParams) == 32, "MTP attention parameters are 32 bytes on both sides");

// The first index of the largest of `values` logits, through `groups`
// threadgroups' of `span` logits each.
struct MtpArgmaxParams {
  uint32_t values;
  uint32_t span;
  uint32_t groups;
};
static_assert(sizeof(MtpArgmaxParams) == 12, "MTP argmax parameters are 12 bytes on both sides");
