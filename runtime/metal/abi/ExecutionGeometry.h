#pragma once

// C/Metal ABI constants shared by host and shader compilation. Compile-time
// static assertions, beside the model's ExecutionLimits (model/Model.hpp)
// and the operators sized by these, check the contracts between them.
#define SPLASH_DRAFT_QUERY_ROWS 8u
#define SPLASH_DRAFT_PROPOSAL_TOKENS 7u
// The most rows of a lane's verify block: its anchor's and the rows proposed
// after it, a chain or a tree of them (metal/abi/VerifyTree.h), which may
// hold more rows than the draft's block: alternatives beside the draft's
// proposals, and chains deeper than them. Every target kernel of a verify
// takes blocks of 1 to this many rows a lane. Sixteen: a replay of 17,432
// served cycles estimated trees of up to 16 rows a lane, the draft's
// proposals with lookup branches, to decode 28% faster than the draft's
// eight rows on Qwen3.8-27B. A decode cycle's bounds follow it: the KV a
// lane's block writes past the context (SPLASH_SPECULATIVE_SCRATCH_TOKENS),
// the KV the engine holds for a lane's cycle and the decode arena's rows.
#define SPLASH_TARGET_VERIFY_ROWS 16u
// The rows of a lane's verify block and of its pending path that the narrow
// GDN decode kernels hold (kernels/decode/gdn.metal, those without _r16, which
// hold SPLASH_TARGET_VERIFY_ROWS): a draft's block, a chain or a tree. A step
// takes them when none of its lanes may hold more rows (ops::verifyLaneCap)
// and none of its pending paths holds more (ops::GDN::addDecode).
#define SPLASH_GDN_NARROW_ROWS 8u
// The KV ceiling: four times the targets' native window of 262,144 tokens,
// which holds the most context YaRN serves them
// (QwenTargetDimensions::yarnContextTokens).
#define SPLASH_MAXIMUM_CONTEXT_TOKENS 1048576u
// The KV slots past the context a decode cycle writes: a lane's block at the
// context's last position stores its rows from there, 15 past it.
#define SPLASH_SPECULATIVE_SCRATCH_TOKENS                                  \
  (SPLASH_TARGET_VERIFY_ROWS - 1u)
// A SoloSpec draft block's rows (its anchor and 31 proposals): the most rows
// any decode command writes past the committed context, which the physical
// token bound allows for.
#define SPLASH_SOLOSPEC_BLOCK_ROWS 32u
#define SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS                                  \
  (SPLASH_MAXIMUM_CONTEXT_TOKENS + SPLASH_SOLOSPEC_BLOCK_ROWS)
// The most lanes of a decode step, the most requests a runtime may be started
// to run at once (--max-concurrent-requests). A step is ragged, so its lanes
// share its rows: past a lane's eighth row its rows hold few tokens (a replay
// of chat cycles on Qwen3.6-35B-A3B: 64 rows hold 13.3 tokens over four
// lanes, 25.0 over eight), while a lane costs what about five rows do (1.6 to
// 2.7 ms a cycle on a 36 GB M5 Max, Qwen3.6-35B-A3B and Qwen3.8-27B).
// Sixty-four: one threadgroup lays out a cycle's rows, a thread for each
// verify row of each lane (draft_verify_rows: 64 x 16 = 1,024 threads, a
// pipeline's most), and the draft trees' parameters, which a dispatch takes
// inline within 4 KB, hold each lane's fields (DraftTreeParams: 24 + 60
// bytes a lane, 3,864 at 64). Past these the layout would take threadgroups
// of its own and the trees' fields a buffer. A start's memory follows its own
// lanes (RuntimeArenas): the bound costs it the inline bytes alone.
#define SPLASH_MAXIMUM_BATCH_WIDTH 64u
// The most rows of a decode step (model::ExecutionLimits::stepRows): a draft's
// block a lane at 64 lanes, which a prompt chunk's rows hold in the prefill
// tiles' storage (model::stepStorageRows).
#define SPLASH_MAXIMUM_STEP_ROWS 512u
// The lanes a runtime runs unless its start asks for others: Splash 1.7.0's
// four, whose memory and context a default start keeps. More
// lanes cost each a lane state, its arenas' share and, past four, context
// where memory is short; a start says what they cost (RuntimeResources).
#define SPLASH_DEFAULT_LANES 4u
#define SPLASH_PREFILL_TOKEN_BUDGET 2048u
#define SPLASH_DRAFT_SLIDING_WINDOW 2048u
#define SPLASH_TARGET_KV_BLOCK_TOKENS 32u
// Attention runs a sequence's rows in tiles of this many, each over at most
// SPLASH_ATTENTION_MAXIMUM_SPLITS history splits (ops::PagedAttention).
#define SPLASH_ATTENTION_TILE_ROWS 8u
#define SPLASH_ATTENTION_MAXIMUM_SPLITS 128u
#define SPLASH_TARGET_SAMPLING_SHARDS 16u
// Threads of each group that selects a sampled row over the whole
// vocabulary (decode_sample_vocabulary*); a bracket of at most this many
// tokens is ordered in threadgroup memory, one token per thread.
#define SPLASH_TARGET_VOCABULARY_THREADS 1024u
// Groups that share such a row's draw, each over its own slice of the
// vocabulary, so the eight rows of a lane spread over the GPU's cores.
#define SPLASH_TARGET_VOCABULARY_GROUPS 8u
// The ranges of the vocabulary such a row's draw sums: one per simdgroup of
// the row's groups.
#define SPLASH_TARGET_VOCABULARY_RANGES                                    \
  (SPLASH_TARGET_VOCABULARY_GROUPS * (SPLASH_TARGET_VOCABULARY_THREADS / 32u))
// The most tokens before a lane's excluded token that its rows' contexts must
// end with (ExcludedAfterParams, metal/abi/Sampling.h): a header's before its
// recipient, the thinking budget's start less the recipient and the close.
// The engine reads it through the model interface (model/Model.hpp), as it
// does the other limits here: engine/Protocol.hpp asserts that the
// protocol's cap on a start (kMaximumThinkingStartTokens) fits it.
#define SPLASH_EXCLUSION_CONTEXT_TOKENS 6u
// The most shards a draft proposal row's top-16 takes (SelectorBatchParams,
// ops::DraftSelector::shards). The merge's simdgroup holds each shard's
// sixteen in 32 / shards lanes, so a row's shards are a power of two from 2
// to this.
#define SPLASH_DRAFT_SAMPLING_MOST_SHARDS 32u
// Candidates the draft selector keeps per proposal position; acceptance and
// the sampled draw read them.
#define SPLASH_DRAFT_CANDIDATES 16u
// The rank of the draft selector's codebooks.
#define SPLASH_DRAFT_SELECTOR_RANK 256u
// Rows of one value head's recurrent state a prefill GDN scan threadgroup
// carries through the chunk: two simdgroups whose lanes each own sixteen key
// columns of two rows. The thread count follows from the rows: 128 columns /
// 16 per lane = 8 lanes per row, times 16 rows / 2 rows per lane = 64 threads;
// a static_assert in prefill/gdn.metal ties the two literals together.
#define SPLASH_GDN_SCAN_STATE_ROWS 16u
#define SPLASH_GDN_SCAN_THREADS 64u
// The epsilon of every RMS norm the kernels compute, which a target's and a
// draft's configurations must state, but for the norms of a family that
// states another (below). Unsuffixed, so the host compares a configuration's
// double with it exactly and the kernels take it as a float.
#define SPLASH_RMS_EPSILON 1e-6
// The other epsilons a norm is compiled for, unsuffixed likewise. An epsilon
// is a compiled value of a kernel, as an attention's geometry is: each of
// these has instances of the kernels the norms that state it run, named by
// its suffix, and no other kernel computes it.
#define SPLASH_RMS_EPSILON_E5 1e-5
#define SPLASH_RMS_EPSILON_E8 1e-8
// Every epsilon a norm is compiled for, the one list of them, as
// X(epsilon, type, suffix): the type the kernels take as a norm's Epsilon
// (kernels/common/rms_inverse.h), and the suffix after the names of the
// kernels instanced for it (ops::normKernel), none for SPLASH_RMS_EPSILON.
#define SPLASH_RMS_EPSILONS(X)                                                 \
  X(SPLASH_RMS_EPSILON, RmsEpsilon, )                                          \
  X(SPLASH_RMS_EPSILON_E5, RmsEpsilonE5, _e5)                                  \
  X(SPLASH_RMS_EPSILON_E8, RmsEpsilonE8, _e8)
// Plain norms of at most SPLASH_STAGED_NORM_ROWS rows of at most
// SPLASH_STAGED_NORM_WIDTH columns run norm_rms_staged, whose 1024-thread
// groups hold a row in threadgroup memory: the region where it beats norm_rms
// (shared/normalization.metal), which covers every decode norm of a 2048-wide
// model and its short prefill chunks.
#define SPLASH_STAGED_NORM_WIDTH 2048u
#define SPLASH_STAGED_NORM_ROWS 64u
#define SPLASH_STAGED_NORM_THREADS 1024u
