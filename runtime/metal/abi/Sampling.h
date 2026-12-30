#pragma once

// Parameter layouts shared by the host and the Metal kernels.
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/VerifyTree.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The next position's noise less this one's. A sampled lane takes token x of largest p(x) / E(x), E independent standard
// exponentials hashed from the position's noise and x, whatever its draft proposed from the same noise.
#define SPLASH_NOISE_STRIDE 0x9e3779b97f4a7c15ul

// Fills unused stop places. A row without a selectable logit selects it, which fails its lane.
#define SPLASH_STOP_TOKENS 4u
#define SPLASH_NO_TOKEN 0xFFFFFFFFu

// The lane samples; it reads constraint masks; it never selects a stop token.
#define SPLASH_LANE_SAMPLES 1u
#define SPLASH_LANE_CONSTRAINED 2u
#define SPLASH_LANE_EXCLUDES_STOP 4u

// Row i of lane l reads its logits at first + i and its mask at l * (SPLASH_TARGET_VERIFY_ROWS + 1) + mask_row + i.
struct TargetSamplingParams {
  uint32_t vocabulary;
  uint32_t mask_words;
  uint32_t mask_row;
  uint32_t top_k[SPLASH_MAXIMUM_BATCH_WIDTH];
  float temperature[SPLASH_MAXIMUM_BATCH_WIDTH];
  float top_p[SPLASH_MAXIMUM_BATCH_WIDTH];
  float min_p[SPLASH_MAXIMUM_BATCH_WIDTH];
  // SPLASH_LANE_* flags
  uint32_t flags[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t stop_tokens[SPLASH_STOP_TOKENS];
  // Whether the logits are of a ranked head, whose rows' floors are bound.
  uint32_t ranked;
  uint32_t noise[SPLASH_MAXIMUM_BATCH_WIDTH][2]; // 64 bits, low word first: the noise of the lane's first row
};

static_assert(sizeof(TargetSamplingParams) == 32 + 28 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Target sampling parameters are the same size on both sides");

// The logits row of each lane's first token after its prompt.
struct SampleFirstRowsParams {
  uint32_t row[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(SampleFirstRowsParams) == 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "First-token row parameters are the same size on both sides");

// Of a shard's admitted tokens: `sum` adds up exp((logit - maximum) / temperature).
struct TargetShardMass {
  float maximum;
  float sum;
  uint32_t admitted;
};

static_assert(sizeof(TargetShardMass) == 12,
              "Target shard masses are 12 bytes on both sides");

// Per-shard min-p count and softmax mass accumulated during parallel candidate gather.
struct TargetShardMinP {
  uint32_t count;
  float mass;
};

static_assert(sizeof(TargetShardMinP) == 8,
              "Target min-p shards are 8 bytes on both sides");

#define SPLASH_SAMPLE_HIST_BINS 256u
#define SPLASH_SAMPLE_FALLBACK_TOKEN 0xFFFFFFFEu

// Per-row gather state; direct_token holds SPLASH_SAMPLE_FALLBACK_TOKEN when argmax_sharded must scan.
struct TargetGatherState {
  uint32_t threshold_key;
  uint32_t min_p_lowest;
  uint32_t min_p_active;
  uint32_t fallback;
  float maximum;
  float total_mass;
  uint32_t total_admitted;
  uint32_t direct_token;
};

static_assert(sizeof(TargetGatherState) == 32,
              "Target gather states are 32 bytes on both sides");

// Per sampled row workspace in partialMasses: shard masses, gather state, shard histograms, and candidates.
struct TargetSamplingRowScratch {
  TargetShardMass masses[SPLASH_TARGET_SAMPLING_SHARDS];
  TargetShardMinP min_p_shards[SPLASH_TARGET_SAMPLING_SHARDS];
  TargetGatherState state;
  uint32_t gathered_count;
  uint32_t pad[3];
  uint16_t shard_hists[SPLASH_TARGET_SAMPLING_SHARDS][SPLASH_SAMPLE_HIST_BINS];
  uint32_t gathered_keys[SPLASH_TARGET_VOCABULARY_THREADS];
  uint32_t gathered_ids[SPLASH_TARGET_VOCABULARY_THREADS];
};

static_assert(sizeof(TargetSamplingRowScratch) == 16752,
              "Target sampling row scratch is 16752 bytes on both sides");

// end_key and end_last are the key and id of the last token in the row's min-p/top-k/top-p distribution.
struct TargetVocabularyRow {
  float maximum;
  uint32_t end_key;
  uint32_t end_last;
};

static_assert(sizeof(TargetVocabularyRow) == 12,
              "Target vocabulary rows are 12 bytes on both sides");

// A penalty word: whether the prompt has the token, and how often the target selected it.
#define SPLASH_PENALTY_PROMPT_BIT 0x80000000u
#define SPLASH_PENALTY_COUNT_MASK 0x7fffffffu

// Entry e penalizes lane lane[e] by table row table_row[e]. repetition_inverse is 1 / repetition, saturated to the
// largest float.
struct SamplingPenaltyParams {
  uint32_t vocabulary;
  uint32_t entries;
  uint32_t lane[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t table_row[SPLASH_MAXIMUM_BATCH_WIDTH];
  float repetition[SPLASH_MAXIMUM_BATCH_WIDTH];
  float repetition_inverse[SPLASH_MAXIMUM_BATCH_WIDTH];
  float presence[SPLASH_MAXIMUM_BATCH_WIDTH];
  float frequency[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(SamplingPenaltyParams) == 8 + 24 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Sampling penalty parameters are the same size on both sides");

// Cuts lane l's thinking at depth row[l]: row row[l] + i selects end token i, unless a draft token ended it before.
// A lane that waits is cut at the first row from there whose mask admits end token 0.
struct ThinkingCutoffParams {
  uint32_t vocabulary;
  uint32_t mask_words;
  uint32_t mask_row;
  uint32_t row[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t count[SPLASH_MAXIMUM_BATCH_WIDTH];
  // The last of the lane's end tokens.
  uint32_t close[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t also_ends[SPLASH_MAXIMUM_BATCH_WIDTH];
  // Whether the lane's end waits for its constraint mask.
  uint32_t waits[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(ThinkingCutoffParams) == 12 + 20 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Thinking cutoff parameters are the same size on both sides");

// Takes token[l]'s logit as -inf, SPLASH_NO_TOKEN excluding none, in lane l's rows whose context ends with the first
// length[l] tokens of after[l]. Bit j of read[l]: the tokens through the lane's anchor end with the first j of them.
struct ExcludedTokenParams {
  uint32_t vocabulary;
  uint32_t token[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t length[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t read[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t after[SPLASH_MAXIMUM_BATCH_WIDTH][SPLASH_EXCLUSION_CONTEXT_TOKENS];
};

static_assert(sizeof(ExcludedTokenParams) ==
                  4 + (12 + 4 * SPLASH_EXCLUSION_CONTEXT_TOKENS) * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Excluded token parameters are the same size on both sides");

// Two for each of the three vocabularies a lane may propose from.
#define SPLASH_DRAFT_TOKEN_RUNS 6u
// The lane at place p has the logit of token `token` + c at position i in logits + (p * positions + i) * stride + c.
struct DraftTokenRun {
  uint32_t token;
  uint32_t tokens;
  uint32_t logits;
  uint32_t stride;
  uint32_t lanes;
};
static_assert(sizeof(DraftTokenRun) == 20, "Draft token runs are 20 bytes on both sides");

// Lane l proposes from the first run that holds place[l]; runs are in descending order of `lanes`. `shards` is a power
// of two.
struct SelectorBatchParams {
  uint32_t positions;
  uint32_t anchor[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint8_t place[SPLASH_MAXIMUM_BATCH_WIDTH];
  DraftTokenRun run[SPLASH_DRAFT_TOKEN_RUNS];
  uint32_t runs;
  uint32_t lanes;
  uint32_t vocabulary;
  uint32_t shards;
};

static_assert(sizeof(SelectorBatchParams) == 20 + 20 * SPLASH_DRAFT_TOKEN_RUNS + 5 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft selector parameters are the same size on both sides");

// The rows of a verify block after its anchor.
#define SPLASH_TREE_CHAIN_TOKENS (SPLASH_TARGET_VERIFY_ROWS - 1u)
// A chain token agrees with the draft's top candidate, another one or none, or lies past its positions.
#define SPLASH_TREE_AGREEMENTS 4u
// The most children of a draft row.
#define SPLASH_TREE_CHILDREN 4u

// Grows trees best first by the product of step estimates sigmoid(slope * logit(q) + intercept[min(p, 6)]), a parent's
// children, its likeliest candidates, adding up to at most its own. Past temperature 0, q weighs in the target's noise.
struct DraftTreeParams {
  uint32_t positions;
  uint32_t anchor[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t depth[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t chain[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t children[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t lanes;
  float softcap; // 0: none
  uint32_t stop_tokens[SPLASH_STOP_TOKENS];
  float slope[SPLASH_MAXIMUM_BATCH_WIDTH];
  float intercept[SPLASH_MAXIMUM_BATCH_WIDTH][SPLASH_DRAFT_PROPOSAL_TOKENS];
  float temperature[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t noise[SPLASH_MAXIMUM_BATCH_WIDTH][2]; // as TargetSamplingParams has it
};

static_assert(sizeof(DraftTreeParams) ==
                  12 + 4 * SPLASH_STOP_TOKENS + (32 + 4 * SPLASH_DRAFT_PROPOSAL_TOKENS) * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft tree parameters are the same size on both sides");

// Rows go to the anchors, then to the largest estimates of all trees.
struct VerifyRowsParams {
  uint32_t lanes;
  uint32_t rows;
  uint32_t lane_cap;
  float floor;
};

static_assert(sizeof(VerifyRowsParams) == 16, "Verify rows parameters are 16 bytes on both sides");

// A lane retains at most remaining[l] selections, none past a stop token.
struct AcceptBatchParams {
  uint32_t remaining[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t stop_tokens[SPLASH_STOP_TOKENS];
  // A thinking lane retains nothing past these tokens; SPLASH_NO_TOKEN for other lanes.
  uint32_t thinking_close[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t thinking_also_ends[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(AcceptBatchParams) == 16 + 12 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Batched acceptance parameters are the same size on both sides");
