#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/VerifyTree.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The uniforms one lane draws a decode cycle with, in [0, 1): row r of a
// lane's selection draws with its uniform r, the first token after a prompt
// (a selection of one row) with uniform 0, and a sampled verify row tests the
// children its draft drew (DraftTreeParams) with its uniforms
// SPLASH_TARGET_VERIFY_ROWS + r * SPLASH_TREE_CHILDREN on. Such a row selects
// by recursive rejection sampling without replacement: it tests its children
// in the order drawn, selecting child i, of probability q_i under the draft
// and p_i under the target, with probability min(1, p_i / q_i), where after
// each rejection the target's distribution becomes its residual
// max(p - q, 0), renormalized, and the draft's loses the rejected child,
// renormalized; one that selects none draws from the last residual. Its
// selection is so a draw from the target's distribution and a child it
// rejected only at fp32 rounding, and acceptance follows a row's child only
// when the child's token is that selection, so
// every token a lane keeps is a draw from the target; the rows of one path
// draw with uniforms of their own. A greedy row's argmax is the same rule at
// temperature 0, where the draft's children are its most likely candidates
// and every distribution falls on one token. Lane l's uniforms start at
// l * SPLASH_SAMPLING_UNIFORMS.
#define SPLASH_SAMPLING_UNIFORMS (SPLASH_TARGET_VERIFY_ROWS * (1u + SPLASH_TREE_CHILDREN))

// The stop tokens a target's selections and acceptance compare
// (ops::StopTokens): up to SPLASH_STOP_TOKENS ids, every place past them
// SPLASH_NO_TOKEN, which no vocabulary holds. It is no stop token: a row with
// no selectable logit selects it, and the runtime fails that lane
// (Runtime.cpp, invalidSelection) whatever its family's list.
#define SPLASH_STOP_TOKENS 4u
#define SPLASH_NO_TOKEN 0xFFFFFFFFu

// A lane's flags in a target-policy dispatch (TargetSamplingParams): it
// samples, where the others take the argmax; its rows read their constraint
// mask rows; it ignores end-of-sequence, so it never selects a stop token.
#define SPLASH_LANE_SAMPLES 1u
#define SPLASH_LANE_CONSTRAINED 2u
#define SPLASH_LANE_EXCLUDES_STOP 4u

// One target-policy dispatch over the selected rows of its lanes, a grid of a
// lane's rows by lanes: lane l selects every one of its lane rows
// (SplashLaneRows, metal/abi/VerifyTree.h), which a decode cycle's selector
// writes (VerifyRowsParams), at most SPLASH_TARGET_VERIFY_ROWS, and no row
// of no lane. Its row i, the logits row s = first + i, reads
// mask row l * (SPLASH_TARGET_VERIFY_ROWS + 1) + mask_row + i of the lane's
// SPLASH_TARGET_VERIFY_ROWS + 1 constraint-mask rows and draws with uniform
// l * SPLASH_SAMPLING_UNIFORMS + i; workspaces, vocabulary rows and output
// tokens are indexed by s.
struct TargetSamplingParams {
  uint32_t vocabulary;
  uint32_t mask_words;
  uint32_t mask_row;
  uint32_t top_k[SPLASH_MAXIMUM_BATCH_WIDTH];
  float temperature[SPLASH_MAXIMUM_BATCH_WIDTH];
  float top_p[SPLASH_MAXIMUM_BATCH_WIDTH];
  float min_p[SPLASH_MAXIMUM_BATCH_WIDTH];
  // Each lane's SPLASH_LANE_* flags.
  uint32_t flags[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t stop_tokens[SPLASH_STOP_TOKENS];
  // Whether the rows are a decode step's verify rows, whose sampled rows test
  // the children their draft drew (SPLASH_SAMPLING_UNIFORMS).
  uint32_t trees;
};

static_assert(sizeof(TargetSamplingParams) == 32 + 20 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Target sampling parameters are the same size on both sides");

// The selection of each lane's first token after its prompt from its one row
// of the logits, row[l]: decode_sample_first_rows writes the lane rows
// (TargetSamplingParams) and that row's tree row, a tree's root, that the
// selection's kernels read.
struct SampleFirstRowsParams {
  uint32_t row[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(SampleFirstRowsParams) == 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "First-token row parameters are the same size on both sides");

// One shard's share of a sampled row's softmax denominator: the largest
// logit it admits, the sum of exp((logit - maximum) / temperature) over its
// admitted tokens, and how many it admits.
struct TargetShardMass {
  float maximum;
  float sum;
  uint32_t admitted;
};

static_assert(sizeof(TargetShardMass) == 12,
              "Target shard masses are 12 bytes on both sides");

// A sampled row's selection over the whole vocabulary. The search records
// the row's largest admitted logit and where its min-p/top-k/top-p
// distribution ends in the order of the logits (the key and id of its last
// token, metal/kernels/decode/sampling.metal); the token the draw takes from
// that distribution goes to the output tokens.
struct TargetVocabularyRow {
  float maximum;
  uint32_t end_key;
  uint32_t end_last;
};

static_assert(sizeof(TargetVocabularyRow) == 12,
              "Target vocabulary rows are 12 bytes on both sides");

// One range of the vocabulary in such a row's draw, which one simdgroup of
// the row's groups sums: the kept weight of its tokens, and one past the last
// of those with weight.
struct TargetVocabularyRange {
  float weight;
  uint32_t after;
};

static_assert(sizeof(TargetVocabularyRange) == 8,
              "Target vocabulary ranges are 8 bytes on both sides");

// A penalized request's word for each vocabulary token, in its state lane's
// row of the penalty table (ops::Sampling::rebuildPenaltyWords): the
// prompt bit marks a prompt token, and the count is how often the target
// selected it.
#define SPLASH_PENALTY_PROMPT_BIT 0x80000000u
#define SPLASH_PENALTY_COUNT_MASK 0x7fffffffu

// The penalized lanes of one penalty dispatch. Entry e penalizes the selected
// rows of the dispatch's lane lane[e] (TargetSamplingParams), from the
// penalty table row table_row[e]; the rows' verify input rows hold its draft
// tokens, of which a row's context adds its ancestors'
// (metal/abi/VerifyTree.h). repetition_inverse is 1 / repetition, saturated
// to the largest float.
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

// One selection's thinking cutoffs (ops::SamplingPolicy::thinkingCutoff) over
// its lanes' selected rows (TargetSamplingParams), each a row of its block's
// tree (metal/abi/VerifyTree.h). A lane whose row is below its rows cuts each
// row's path at the path's row of depth row: the path's row of depth cut + i
// selects the lane's end token i, for each i below its count, unless a draft
// token on the path up to the cut is close or also_ends, which ended thinking
// first. The end tokens are a buffer's (ops::SamplingBuffers::cutoffTokens),
// SPLASH_TARGET_VERIFY_ROWS a lane from lane l * SPLASH_TARGET_VERIFY_ROWS:
// at 64 bytes a lane they would take many lanes' parameters past the 4 KB
// setBytes passes. The end of a lane that waits, a constrained one, waits for
// its mask: a path's cut is instead the first of its rows from depth row on
// whose constraint mask row (mask_row on, of mask_words words, as in
// TargetSamplingParams) admits its end token 0, the path's rows before it
// keeping their own selections, as do all the rows of a path without one. A
// row whose selection is the sentinel of a row with no selectable logit (a
// token outside the vocabulary) keeps it, so the lane still fails. A lane
// whose row is 0 and whose end does not wait proposes its end tokens as a
// host chain of its tree (DraftTreeParams), so acceptance keeps them all.
struct ThinkingCutoffParams {
  uint32_t vocabulary;
  uint32_t mask_words;
  uint32_t mask_row;
  uint32_t row[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t count[SPLASH_MAXIMUM_BATCH_WIDTH];
  // The token that closes thinking, the last of the lane's end.
  uint32_t close[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t also_ends[SPLASH_MAXIMUM_BATCH_WIDTH];
  // 1 where the lane's end waits for its mask, else 0.
  uint32_t waits[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(ThinkingCutoffParams) == 12 + 20 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Thinking cutoff parameters are the same size on both sides");

// One selection's excluded tokens (ops::SamplingPolicy::excludedToken): each
// row of lane l (SplashLaneRows) selects anything but token[l], whose logit
// it takes as -inf before the selection reads it; a token past the
// vocabulary, such as SPLASH_NO_TOKEN, excludes none.
struct ExcludedTokenParams {
  uint32_t vocabulary;
  uint32_t token[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(ExcludedTokenParams) == 4 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Excluded token parameters are the same size on both sides");

// One selection's excluded tokens where a lane's rows exclude theirs only
// after `after` (ops::SamplingPolicy::excludedAfter): a row of lane l whose
// context, the lane's tokens and then its path's draft tokens, ends with the
// first length[l] tokens of after[l], at most SPLASH_EXCLUSION_CONTEXT_TOKENS
// (metal/abi/ExecutionGeometry.h), takes token[l]'s logit as -inf before
// the selection reads it. Bit j of read[l] is set where the lane's tokens
// through its anchor end with after[l]'s first j, so a row whose path past
// its anchor holds d tokens needs bit length[l] - min(d, length[l]) and its
// path's last min(d, length[l]) tokens to be after[l]'s last; with a length
// of 0 every row excludes, as ExcludedTokenParams' do.
struct ExcludedAfterParams {
  uint32_t vocabulary;
  uint32_t token[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t length[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t read[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t after[SPLASH_MAXIMUM_BATCH_WIDTH][SPLASH_EXCLUSION_CONTEXT_TOKENS];
};

static_assert(sizeof(ExcludedAfterParams) ==
                  4 + (12 + 4 * SPLASH_EXCLUSION_CONTEXT_TOKENS) * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Excluded-after parameters are the same size on both sides");

// The most runs of a draft step's logits (DraftTokenRun): two of each of the
// three vocabularies a lane may propose from (model::DFlashDraft).
#define SPLASH_DRAFT_TOKEN_RUNS 6u
// The logits of the `tokens` tokens from `token` on for the lanes at places 0
// to lanes - 1 of a draft step: token + c's at proposal position i of the lane
// at place p lies at logits + (p * SPLASH_DRAFT_PROPOSAL_TOKENS + i) * stride
// + c, a float. A lane's anchor, whose query row proposes nothing, has none.
struct DraftTokenRun {
  uint32_t token;
  uint32_t tokens;
  uint32_t logits;
  uint32_t stride;
  uint32_t lanes;
};
static_assert(sizeof(DraftTokenRun) == 20, "Draft token runs are 20 bytes on both sides");

// The batched selector and acceptance kernels' grids cover exactly the
// dispatch's lanes: per-lane arrays hold those lanes, and entries past them
// are zero and unread. Lane l's logits and selector hidden rows are those at
// place[l], and it proposes from the tokens of the first of the `runs` runs
// that hold its place, the runs of no more lanes each than the one before:
// the lanes of a wider vocabulary take the first places. A head's rows of no
// token lie in no run. The codebooks hold a row of each of the `vocabulary`
// tokens. Each proposal row's top-16 takes `shards` shards of its lane's
// tokens, a power of two from 2 to SPLASH_DRAFT_SAMPLING_MOST_SHARDS; their
// partials fill the first of the partial values, and the edge tables follow
// the most shards'.
struct SelectorBatchParams {
  uint32_t anchor[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint8_t place[SPLASH_MAXIMUM_BATCH_WIDTH];
  DraftTokenRun run[SPLASH_DRAFT_TOKEN_RUNS];
  uint32_t runs;
  uint32_t lanes;
  uint32_t vocabulary;
  uint32_t shards;
};

static_assert(sizeof(SelectorBatchParams) == 16 + 20 * SPLASH_DRAFT_TOKEN_RUNS + 5 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft selector parameters are the same size on both sides");

// The most tokens a host chain proposes: a verify block's rows after its
// anchor.
#define SPLASH_TREE_CHAIN_TOKENS (SPLASH_TARGET_VERIFY_ROWS - 1u)
// A host chain token's estimates, by its agreement with the draft at its
// depth (model::LookupAgreement): the draft's most likely candidate there,
// another of its candidates, none of them, or past the draft's positions.
#define SPLASH_TREE_AGREEMENTS 4u
// The most children a tree's draft row takes: a greedy lane's most likely
// candidates, a sampled lane's draws (DraftTreeParams). On Qwen3.8-27B's
// sampled cycles (temperature 1, top_k 20, top_p 0.95) a row kept 0.701 of
// the proposals at each position with one child, 0.785 with two and 0.841
// with four.
#define SPLASH_TREE_CHILDREN 4u

// The tree each lane grows (draft_select_tree), up to a verify block's rows
// from row l * SPLASH_TARGET_VERIFY_ROWS of the selector's trees, its
// anchor's first, in the order it takes them. A row's estimate is the
// probability that the target accepts the path to it:
// the product over the path of its steps' estimates. A step to a draft
// candidate at proposal position p, of probability q among the position's
// candidates after its parent's (the softmax at temperature 1 of their unary
// scores plus the edge from the parent's candidate, each sum softcapped,
// softcap tanh(sum / softcap), where the draft's head takes a softcap, as
// DFlash2 trains a draft of such a head; as it is at a softcap of 0), is
// estimated at
// sigmoid(slope[l] * logit(q) + intercept[l][p]), the lane's acceptance model
// (a greedy lane's or a sampled one's, model::VerifyBudget), at most its cap:
// what its parent's host chain child and the steps its parent drew before it
// left of 1, as the target selects one token after the parent, so that a
// row's children have estimates summing to at most its own; a step to host
// chain token d of the lane, chain[l] tokens from the anchor, at its rate for
// its agreement with the draft at depth d, beside its parent's drawn
// children, whose caps count the rate first (a step the parent drew to the
// chain's token is that child: its cap is what the others left, and it takes
// the more of its estimate and the rate). The tree grows best first by
// estimate, a draft row taking children[l] candidates and a chain token the
// next, one row for each token path (a step to a token its parent already
// has a child of joins that child), until it holds the lane's rows, or
// depth[l] + 1 rows, as many as the tokens a walk of it may retain, or none
// no deeper than depth[l] is left. A row of one of the target's stop tokens
// (stop_tokens, as ops::StopTokens pads them) grows no children, as
// acceptance retains no token past a stop (AcceptBatchParams), and a greedy
// lane takes no row of one: its parent's argmax selects the stop with or
// without the row, so the row adds no token, while its estimate still
// counts against its later siblings' caps. A sampled lane keeps the row, as
// its parent's rejection sampling tests every child it drew. A greedy lane's
// row (temperature[l] 0) takes its most
// likely candidates; a sampled lane's draws them without replacement from
// q_T, the candidates' probabilities at the lane's temperature T, its
// Gumbel-top-k: the largest log q_T + G, G a Gumbel of the row's key and the
// candidate's token, a row's key a hash of its parent's and its token, the
// anchor's the lane's noise[l] (a 64-bit seed, low word first), so that every
// row draws with noise of its own. A sampled lane's q is q_T. A row's draft
// probability is the q of the draft step that made it, or joined it where a
// host chain made it first; a chain row no draft step joined has none (-1).
struct DraftTreeParams {
  uint32_t anchor[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t depth[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t chain[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t children[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t lanes;
  float softcap;
  uint32_t stop_tokens[SPLASH_STOP_TOKENS];
  float slope[SPLASH_MAXIMUM_BATCH_WIDTH];
  float intercept[SPLASH_MAXIMUM_BATCH_WIDTH][SPLASH_DRAFT_PROPOSAL_TOKENS];
  float temperature[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t noise[SPLASH_MAXIMUM_BATCH_WIDTH][2];
};

static_assert(sizeof(DraftTreeParams) ==
                  8 + 4 * SPLASH_STOP_TOKENS + (32 + 4 * SPLASH_DRAFT_PROPOSAL_TOKENS) * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft tree parameters are the same size on both sides");

// One step of a chain a draft's head proposes token by token from logits over
// the whole vocabulary (draft_chain_draw; Hy4's MTP block): row r, its lane
// lane[r] of the decode step, proposes the token after its tree's row
// `position` (the anchor's row is 0), at proposal position `position`. A row
// whose samples[r] is 1 draws it: its candidates are its
// SPLASH_DRAFT_CANDIDATES largest selectable logits, the larger first and the
// lower id first among equal ones (ids past the vocabulary where it has
// fewer), and q their probabilities at the lane's temperature among those its
// policy keeps of them, in order: none less likely than min_p times the first,
// the first top_k (0: all), then the shortest prefix that holds top_p of what
// is left; a candidate the policy drops has q 0. The row draws one of them
// from q with uniform[r] by the inverse of q's cumulative sums, and writes
// what a sampled verify row tests (TargetSamplingParams): the candidates at
// the position, q as the tree row's next probabilities, the draw as its only
// child, and the drawn token to the step's tokens. The target's row then
// accepts that token with probability min(1, p / q) and otherwise selects from
// the residual of p, so what the lane keeps is a draw from the target whatever
// q is: a q that follows the lane's policy only makes the two agree more
// often. A row whose samples[r] is 0 is left alone, its token the step's
// greedy one and its tree row without draws, which the target accepts by token
// match.
// The shards of a chain row's vocabulary whose best candidates
// draft_chain_top16_sharded finds, a thread of draft_chain_draw's simdgroup
// each.
#define SPLASH_CHAIN_DRAW_SHARDS 32u

struct ChainDrawParams {
  uint32_t vocabulary;
  uint32_t rows;
  uint32_t position;
  uint32_t samples[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t lane[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t top_k[SPLASH_MAXIMUM_BATCH_WIDTH];
  float temperature[SPLASH_MAXIMUM_BATCH_WIDTH];
  float top_p[SPLASH_MAXIMUM_BATCH_WIDTH];
  float min_p[SPLASH_MAXIMUM_BATCH_WIDTH];
  float uniform[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(ChainDrawParams) == 12 + 28 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Chain draw parameters are the same size on both sides");

// The rows of a decode cycle (draft_verify_rows): the `rows` rows of its
// step's plan (ops::StepRows), laid out over its lanes' trees
// (DraftTreeParams), 1 to lane_cap a lane, every row a lane holds verified.
// Every lane holds its anchor; the plan's other rows go to the largest
// estimates of the trees' rows, a lane's in the order its tree took them
// (each at most its parent's, which comes before it), the earlier lane first
// among equal ones, none past a lane's cap and none estimated below `floor`
// (at 0, every row the plan and the caps hold). A row is so taken by its own
// estimate and its rank among all rows: its estimate reads its ancestors'
// draws, which made it and the siblings drawn before it, and never its own;
// every row ranked above it is another lane's, or its own tree's that its
// draws did not make, and its own descendants rank below it. So no row is
// verified for its own draws, which would leave its selection no draw from
// the target: a rule may weigh a row by its own estimate and the rows ranked
// above it, as the rank and the floor do, and never by the rows ranked after
// it, its own descendants among them. A tree's estimates are finite (no row
// is made of a candidate whose probability is not above 0), so they sort. A
// sampled row tests every child its draft drew, whether or not the layout
// holds the child's row (decode_sample_vocabulary_draw), and acceptance
// follows its selection only to a row its lane holds (AcceptBatchParams): a
// child the plan, the cap or the floor left out ends the lane's path, its
// token the next cycle's anchor. A lane's rows are its anchor and the rows
// it took, numbered in preorder, its likeliest path on its first rows, and
// lanes' rows are packed in lane order (SplashLaneRows). Where the lanes
// take fewer rows than the plan (rows under the floor, a sampled lane that
// drew fewer children than its chances promised, or a tree shallower than
// its lane's share of the step), the plan's rows past the lanes' belong to
// no lane: no kernel selects, retains, attends or routes through the MoE
// experts a row of no lane, and the projections compute it unread, as they
// compute a tile's spare rows. Each carries lane 0's anchor, as the
// embedding gathers by token. The rows, the cap and the floor come from the
// host before this cycle's draws, so they admit no row by its own draws: the
// step costs' choice from the last cycle's chances
// (model::StepCosts::choose), a draft's block a lane under --verify-rows
// all, a step within that block at its cost line's floor for a target whose
// experts stream (model::CostLine::choose), or a step a test forces.
struct VerifyRowsParams {
  uint32_t lanes;
  uint32_t rows;
  uint32_t lane_cap;
  float floor;
};

static_assert(sizeof(VerifyRowsParams) == 16, "Verify rows parameters are 16 bytes on both sides");

// Acceptance of each lane's rows (SplashLaneRows) of the command's packed
// rows, as a tree (metal/abi/VerifyTree.h): from its anchor's row the lane
// follows the child whose token (its verify input row) is the current row's
// selection, until no child is. It retains the selections of that path's
// rows in order, the last the target's token after the path, at most
// remaining[l] of them and none after a stop token; the mask of the rows it
// retains (bit j for row j of its block); and the path's proposals among
// them, all of them where the cap or a stop token cuts the path. A greedy
// row selects its argmax and a sampled row by rejection sampling over the
// children its draft drew there (SPLASH_SAMPLING_UNIFORMS), a draw from the
// target's distribution, so a lane retains the target's own tokens under
// either policy.
struct AcceptBatchParams {
  uint32_t remaining[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t stop_tokens[SPLASH_STOP_TOKENS];
  // The tokens that end a strictly thinking lane's thinking (Model.hpp
  // RequestStrictThinking): its path retains none of its rows past either,
  // whose selections excluded the stop tokens. A lane whose model opens its
  // thinking itself (Model.hpp ThinkingBudget::start) has them while a
  // block is open, and the opening's last token as its close while none is.
  // SPLASH_NO_TOKEN for others, which ends no path, as it is no stop token.
  uint32_t thinking_close[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t thinking_also_ends[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(AcceptBatchParams) == 16 + 12 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Batched acceptance parameters are the same size on both sides");
