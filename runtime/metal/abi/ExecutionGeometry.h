#pragma once

// Constants shared by host and shader compilation.
// A draft's block beside other lanes, and the longest of a lane alone (ops::ExecutionPlans::draftBlockRows).
#define SPLASH_DRAFT_QUERY_ROWS 8u
#define SPLASH_DRAFT_LONG_QUERY_ROWS 16u
#define SPLASH_DRAFT_PROPOSAL_TOKENS 7u
#define SPLASH_DRAFT_MOST_PROPOSAL_TOKENS (SPLASH_DRAFT_LONG_QUERY_ROWS - 1u)
// The most rows of a lane's verify block: its anchor and the chain or tree proposed after it.
#define SPLASH_TARGET_VERIFY_ROWS 16u
// Rows held by the narrow GDN decode kernels (kernels/decode/gdn.metal, those without _r16).
#define SPLASH_GDN_NARROW_ROWS 8u
// Four times the targets' native window, the most YaRN serves.
#define SPLASH_MAXIMUM_CONTEXT_TOKENS 1048576u
// The KV slots past the context that a block at its last position writes.
#define SPLASH_SPECULATIVE_SCRATCH_TOKENS                                  \
  (SPLASH_TARGET_VERIFY_ROWS - 1u)
// A SoloSpec draft block's rows (its anchor and 31 proposals): the most rows
// any decode command writes past the committed context, which the physical
// token bound allows for.
#define SPLASH_SOLOSPEC_BLOCK_ROWS 32u
#define SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS                                  \
  (SPLASH_MAXIMUM_CONTEXT_TOKENS + SPLASH_SOLOSPEC_BLOCK_ROWS)
// draft_verify_rows takes a thread a verify row (64 x 16 = 1,024, the most),
// and DraftTreeParams must fit in 4 KB inline.
#define SPLASH_MAXIMUM_BATCH_WIDTH 64u
#define SPLASH_MAXIMUM_STEP_ROWS 512u
#define SPLASH_DEFAULT_LANES 4u
#define SPLASH_PREFILL_TOKEN_BUDGET 2048u
// The most rows of a layer's run of expert passes: two chunks of a group.
#define SPLASH_PREFILL_EXPERT_ROWS (2u * SPLASH_PREFILL_TOKEN_BUDGET)
#define SPLASH_DRAFT_SLIDING_WINDOW 2048u
#define SPLASH_TARGET_KV_BLOCK_TOKENS 32u
// Attention runs a sequence's rows in tiles, each over at most SPLASH_ATTENTION_MAXIMUM_SPLITS history splits.
#define SPLASH_ATTENTION_TILE_ROWS 8u
#define SPLASH_ATTENTION_MAXIMUM_SPLITS 128u
#define SPLASH_TARGET_SAMPLING_SHARDS 16u
// Threads per group sampling a row over the whole vocabulary, and the most
// tokens a bracket orders in threadgroup memory.
#define SPLASH_TARGET_VOCABULARY_THREADS 1024u
// The most context tokens matched before an excluded token (ExcludedTokenParams, metal/abi/Sampling.h).
#define SPLASH_EXCLUSION_CONTEXT_TOKENS 6u
// A power of two: the merge's simdgroup holds each shard's sixteen in 32 / shards lanes.
#define SPLASH_DRAFT_SAMPLING_MOST_SHARDS 32u
// Candidates the draft selector keeps per proposal position.
#define SPLASH_DRAFT_CANDIDATES 16u
#define SPLASH_DRAFT_SELECTOR_RANK 256u
// Rows of a value head's state a scan threadgroup carries, 128 columns each; a thread owns 16 columns of two rows.
#define SPLASH_GDN_SCAN_STATE_ROWS 16u
#define SPLASH_GDN_SCAN_THREADS 64u
// Unsuffixed, so the host compares a configuration's double exactly and the kernels take a float.
#define SPLASH_RMS_EPSILON 1e-6
#define SPLASH_RMS_EPSILON_E5 1e-5
#define SPLASH_RMS_EPSILON_E8 1e-8
// X(epsilon, kernel Epsilon type (kernels/common/rms_inverse.h), kernel name suffix).
#define SPLASH_RMS_EPSILONS(X)                                                 \
  X(SPLASH_RMS_EPSILON, RmsEpsilon, )                                          \
  X(SPLASH_RMS_EPSILON_E5, RmsEpsilonE5, _e5)                                  \
  X(SPLASH_RMS_EPSILON_E8, RmsEpsilonE8, _e8)
// Norms within these bounds run norm_rms_staged, which holds a row in threadgroup memory.
#define SPLASH_STAGED_NORM_WIDTH 2048u
#define SPLASH_STAGED_NORM_ROWS 64u
#define SPLASH_STAGED_NORM_THREADS 1024u
