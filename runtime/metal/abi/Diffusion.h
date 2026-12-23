#pragma once

// Parameter layouts of the diffusion kernels (kernels/diffusion/) and their
// host dispatch: the parts of one transformer block, which the text encoder,
// the denoiser and MiniMax's pixel decoders share (diffusion/Operators.hpp, and
// Attention.hpp for its attention), and at the end the codecs' convolutions
// (diffusion/Convolution.hpp) and attention (diffusion/ImageAttention.hpp).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// An int8 weight row is stored rotated: every group of this many inputs
// multiplied by the regular Hadamard matrix H4 (x) H4 (x) H4 (x) H4 / 16,
// H4 = 1 - 2 antidiag(1), symmetric and orthogonal, so that rows rotated the
// same way give the same dot products (ConvRot, arXiv 2512.03673).
#define DIFFUSION_ROTATION 256u
// The rotation groups one simdgroup of diffusion_rows holds in registers: a
// row of up to 32 simdgroups' groups, 32768 values.
#define DIFFUSION_ROW_GROUPS 4u

// The tile of rows and outputs a threadgroup of a projection computes on its
// simdgroups. A tile of outputs is one head of 128 dimensions, two of 64 or a
// plane of one of 256.
#define DIFFUSION_TILE_ROWS 64u
#define DIFFUSION_TILE_OUTPUTS 128u
#define DIFFUSION_TILE_SIMDGROUPS 4u
// The rows of a tile where bf16 rows meet int8 weights: in tiles of 64 the matrix
// units make a tenth to a fifth fewer products of these a second (M5 Pro, M5 Max).
#define DIFFUSION_MIXED_TILE_ROWS 32u
// The row tiles a dispatch computes of an output tile before the next. A
// denoiser's block of 8056 rows took 289 ms at 16 on a 12-core M6, 319 at 8
// and 306 at 32; a 16-core M5 Pro takes the same from 8 to 32, and its
// projections nearly twice as long at 1.
#define DIFFUSION_TILE_WALK 16u

// The most inputs a dispatch multiplies that adds to what its output holds,
// as a gated residual's does: wider rows go in parts, a dispatch each. The
// 14336 inputs of a denoiser's took an M6 more than twice as long in one.
#define DIFFUSION_PART_INPUTS 8192u
// The inputs of a step, before each of which the simdgroups of a threadgroup wait
// for each other (DIFFUSION_CONSTANT_STEPPED). From 256 to 2048 made no difference.
#define DIFFUSION_STEP_INPUTS 1024u

// The rows of a modulation table's class: shift, scale and gate of the
// attention half of a block, then of its feed-forward half.
#define DIFFUSION_MODULATION_ROWS 6u

// diffusion_rows_*: what a projection multiplies, made from one of these:
// fp32 residual rows, as RMSNorm(row) (x) weight (1 + scale[class]) +
// shift[class]; bf16 values as they are; or fp32 ones as they are: the sums of
// another projection, never rotated, since the weights they meet are not, or a
// residual. They are int8, or bf16 for weights of either type.
#define DIFFUSION_ROWS_RESIDUAL 0
#define DIFFUSION_ROWS_VALUES 1
#define DIFFUSION_ROWS_SUMS 2
struct DiffusionRowsParams {
  uint32_t inputs;
  uint32_t shift_row;  // the half's first row of the modulation table
  float epsilon;
  uint32_t padding;
};
#define DIFFUSION_ROWS_CONSTANT_SOURCE 0
// Whether the norm takes a row's mean off first, as a LayerNorm does.
#define DIFFUSION_ROWS_CONSTANT_CENTERED 1
// Whether the rows are for the Neural Engine, which takes their scales in fp16.
#define DIFFUSION_ROWS_CONSTANT_ANE 2
// Whether the weights they meet are, so that the rows are rotated too.
#define DIFFUSION_ROWS_CONSTANT_ROTATED 3
// Of rows of weights that are written out: whether they take a scale an input too.
#define DIFFUSION_ROWS_CONSTANT_SCALED 4

// A program of the Neural Engine (diffusion/AneProgram.hpp) divides int8
// values by this, against overflow in fp16. The fp16 scales of rows and of
// weights that it takes make up for it, each once.
#define DIFFUSION_ANE_UNIT 128.0f
// The values at the end of a row it computes, of which the first is the scale
// of all others: as many as keep the rows' starts 64 bytes apart.
#define DIFFUSION_ANE_ROW_END 32u
// The threads that add a row that is computed already to the residual.
#define DIFFUSION_RESIDUAL_ROW_THREADS 128u

// The values [first, first + count) of an adapter's rows that its second
// projection multiplies for a tile of outputs. A projection's outputs fall
// into up to three parts (queries, keys and values; gates and values), each
// with values of its own.
struct DiffusionAdapterPart {
  uint32_t first;
  uint32_t count;
};
struct DiffusionProjectionParams {
  uint32_t rows;
  uint32_t first_input;  // of a row's `stride`, the first this dispatch multiplies
  uint32_t inputs;
  uint32_t stride;
  uint32_t outputs;      // a SwiGLU's: of one of its halves
  // Heads.
  uint32_t query_heads;     // or planes of heads of 256
  uint32_t key_heads;
  uint32_t head_stride;     // values from a head's or a plane's rows to the next one's
  uint32_t rotary;          // a head's leading dimensions that rotate
  float epsilon;            // of their norm, or of the update's
  // Residual.
  uint32_t gate_row;
  // An adapter's: values of one of its rows, and of its weights' rows.
  uint32_t adapter_stride;
  uint32_t adapter_inputs;
  DiffusionAdapterPart parts[3];
};
#define DIFFUSION_CONSTANT_BIASED 0
#define DIFFUSION_CONSTANT_ADAPTED 1
#define DIFFUSION_CONSTANT_HEAD_SIZE 2
// Whether a dispatch multiplies a part of its inputs.
#define DIFFUSION_CONSTANT_PARTED 3
// Whether the two dimensions that rotate together are neighbours, not half of
// the rotating ones apart.
#define DIFFUSION_CONSTANT_NEIGHBOURS 4
// Whether an update goes through an RMSNorm before its gate.
#define DIFFUSION_CONSTANT_NORMED 5
// Whether a dispatch multiplies its inputs in steps.
#define DIFFUSION_CONSTANT_STEPPED 6

// The int8 attention (kernels/diffusion/attention_int8.metal) of `rows` rows over
// a run of keys, their own or those before them: 16 query rows a simdgroup, 32
// a threadgroup, over tiles of 32 keys.
#define DIFFUSION_ATTENTION_HEAD 128u
// A head of twice as many dimensions lies as two planes of 128, the first 128
// and the others, each in the place of a head: `heads` counts planes.
#define DIFFUSION_ATTENTION_WIDE_HEAD 256u
#define DIFFUSION_ATTENTION_QUERIES 16u
#define DIFFUSION_ATTENTION_ROWS 32u
#define DIFFUSION_ATTENTION_KEYS 32u
// The code of a value of zero.
#define DIFFUSION_ATTENTION_ZERO 128
// The chunks of rows whose sums and ranges are found side by side, and what each
// holds of a dimension of a head's keys or values.
#define DIFFUSION_ATTENTION_CHUNKS 64u
struct DiffusionRange {
  float sum;
  float least;
  float greatest;
};
struct DiffusionAttentionParams {
  uint32_t rows;
  uint32_t heads;
  uint32_t head_rows;     // rows a head's tensors hold: whole tiles of keys
  float scale;            // of a score, times log2 e: probabilities are powers of two
  // Of the run of keys, for diffusion_attention_int8 alone.
  uint32_t keys;
  uint32_t head_keys;     // rows a head's keys and values hold
  float greatest_share;   // log2 of the code of a row's greatest probability
};
// Of `rows` rows over their own keys and a run before them, in bf16: with
// matrix units (kernels/diffusion/attention_bf16.metal) 64 query rows a
// threadgroup, over tiles of 16 keys, and without (attention_alu.metal) 16, over
// tiles of 32.
#define DIFFUSION_ATTENTION_BF16_ROWS 64u
#define DIFFUSION_ATTENTION_BF16_KEYS 16u
struct DiffusionAttentionBf16Params {
  uint32_t rows;
  uint32_t heads;
  uint32_t head_rows;  // as above
  float scale;         // as above
  uint32_t keys;
  uint32_t before_keys;
  uint32_t before_head_rows;
};
// Whether the rows attend another run of keys before this one, and after it.
#define DIFFUSION_ATTENTION_CONSTANT_BEFORE 0
#define DIFFUSION_ATTENTION_CONSTANT_AFTER 1
// Whether a row attends the run's keys only up to its own of `ends`, which
// never fall from one row to the next.
#define DIFFUSION_ATTENTION_CONSTANT_ENDED 2
// The planes of a head: 1 or 2.
#define DIFFUSION_ATTENTION_CONSTANT_PLANES 3
// Whether each head takes its rows in one of two orders (diffusion/
// SparseAttention.hpp): a table, uint32 [order][head_rows], of the row at a
// place, or DIFFUSION_NO_ROW, and the order of each head.
#define DIFFUSION_ATTENTION_CONSTANT_ORDERED 4
#define DIFFUSION_NO_ROW 0xFFFFFFFFu

// A sparse attention (diffusion/SparseAttention.hpp) over the places of a head:
//   [rows before the blocks | blocks of queries, each two of keys | rows after]
// and from `summary` on a summary of each block of keys, a tile's worth of rows.
#define DIFFUSION_SPARSE_ORDERS 2u
#define DIFFUSION_SPARSE_QUERIES 64u
#define DIFFUSION_SPARSE_KEYS DIFFUSION_ATTENTION_KEYS
// The blocks of queries whose keys a threadgroup finds, and the most blocks of
// keys among which: their scores, in fp16, fill the 32 KB of its memory.
#define DIFFUSION_SPARSE_ROUTED 4u
#define DIFFUSION_SPARSE_BLOCKS 4096u
// The blocks of queries by which a head's order is chosen.
#define DIFFUSION_SPARSE_SAMPLES 32u
struct DiffusionSparseParams {
  uint32_t rows;          // of the sequence
  uint32_t heads;
  uint32_t head_rows;     // rows a head's tensors hold
  float scale;            // as DiffusionAttentionParams'
  uint32_t first;         // the place of the first block
  uint32_t blocks;        // of queries
  uint32_t taken;         // blocks of keys that a block of queries attends row by row
  uint32_t summary;       // the place of the first summary
  float greatest_share;   // as DiffusionAttentionParams'
};
// Whether the kernel that finds a block's keys tells what they hold of its
// attention, for some blocks in both orders, or which they are, for all.
#define DIFFUSION_SPARSE_CONSTANT_SAMPLING 0

// The bf16 attention (kernels/diffusion/unit_attention.metal) of heads of
// this many dimensions, whose simdgroups take the same tiles. Two tables say
// which rows attend which: a run of queries, no longer than their tile,
// attends the runs [first_key_run, first_key_run + key_runs) of keys, each no
// longer than theirs.
#define DIFFUSION_UNIT_ATTENTION_HEAD 64u
struct DiffusionQueryRun {
  uint32_t row;
  uint32_t rows;
  uint32_t first_key_run;
  uint32_t key_runs;
};
struct DiffusionKeyRun {
  uint32_t row;
  uint32_t rows;
};
struct DiffusionUnitAttentionParams {
  uint32_t query_runs;
  uint32_t heads;
  uint32_t head_rows;  // rows a head's tensors hold
  float scale;         // as above
};

// The convolutions of the codecs that are made of them (kernels/diffusion/
// convolution.metal) over images fp32 [image][row][column][channel] of
// channels in whole fours, the frames of one or more clips of one length, or
// fp16 ones, times DIFFUSION_IMAGE_SCALE, whose lines may lie further apart. A
// dispatch makes the bands of the points buffer, some of an image's or all. Down
// the image they go by Winograd's F(4, 3): a band of four lines of the output
// takes six products where three taps a line take twelve. A product has a
// point p of the lines d0..d5 that the band sees and the same point of the taps
// g0..g2. For p of 0, a, -a, b, -b, and q the other four of them:
//   lines:  the sum of c[k] d[k], where c[k] are the coefficients of the
//           polynomial prod (x - q); at 0, d0 - 2.5 d2 + d4
//   taps:   (g0 + p g1 + p^2 g2) / prod (p - q)
//   output: line k is the sum of p^k times the products
// The sixth point, infinity, has d1 - 2.5 d3 + d5 and g2, and its product adds
// to line 3 alone. With a = sqrt(1/2) and b = sqrt(2) the rounding of points
// to fp16 costs about twice what that of lines does.
// The input of a convolution is fp16 [image][point][band][column][input], with
// a column more on each side of the image; that and the lines past its edges
// mirror those next to them or are zeros.
#define DIFFUSION_IMAGE_POINTS 6u
#define DIFFUSION_IMAGE_BAND 4u
// fp16 images hold this share of their values, and points of images that nothing
// normalizes are made of it, which the weights make up for: where a picture is
// transparent the values inside its decoder reach 4 million, and fp16 ends at
// 65504.
#define DIFFUSION_IMAGE_SCALE (1.0f / 1024.0f)
// A threadgroup computes 32 rows of a tile of outputs: of 128 on 4 simdgroups
// or, for the 144 and 288 outputs that would leave a quarter or more of whole
// such tiles empty, of 144 on 3. 144 outputs of 1024 x 128 pixels took a
// 16-core M5 Pro 1.4 ms so and 2.2 in tiles of 128, and an M6 2.4 and 3.1; 576
// take the M5 Pro as long in either, and the M6 nearly twice as long in 144s.
#define DIFFUSION_CONVOLUTION_ROWS 32u
#define DIFFUSION_WIDE_OUTPUTS 144u
#define DIFFUSION_WIDE_SIMDGROUPS 3u
struct DiffusionConvolutionParams {
  uint32_t inputs;        // of a column of points
  uint32_t first_value;   // of a row's taps x inputs, the first a dispatch without sums multiplies
  uint32_t values;        // and how many
  uint32_t outputs;
  uint32_t taps;          // over time, down and across: 3 or 1
  uint32_t input_frames;  // of a clip
  uint32_t frames;        // of a clip of the output
  uint32_t height;        // of the output
  uint32_t width;
  uint32_t bands;         // of the input's that there are points of
  uint32_t line;          // columns of a line of points
  uint32_t time_stride;
  uint32_t row_tiles;     // of these bands of an image of the output
  uint32_t images;        // of the output
  uint32_t output_line;   // values from a line of the output to the next
  uint32_t first_line;    // of the output's, that these bands make
  uint32_t first_sum;     // of an image's row tiles of sums, theirs
  uint32_t sum_tiles;     // of a whole image
};

// The normalization that precedes a convolution, then SiLU: the channels in
// this many groups by their mean and deviation over the image, a scale and a
// shift a channel; or the channels of a pixel by the root of the sum of their
// squares, a scale a channel.
#define DIFFUSION_IMAGE_GROUPS 32u
// The bands and the columns a threadgroup makes points of, of 128 channels.
#define DIFFUSION_IMAGE_POINT_BANDS 4u
#define DIFFUSION_IMAGE_POINT_COLUMNS 8u
struct DiffusionImageParams {
  uint32_t channels;
  uint32_t height;
  uint32_t width;
  uint32_t inputs;      // the channels, filled up with zeros, of a column of points
  uint32_t row_tiles;   // that the image's sums were made in
  float epsilon;
  uint32_t line;        // values from a line of the image to the next
  uint32_t first_band;  // that points are made of
  uint32_t bands;       // and how many
};
// The places of a tile of sums of an image that no convolution made.
#define DIFFUSION_IMAGE_SUM_PLACES 1024u
// Where a convolution's taps go, if not around every place of its input:
// around every second one of a line and a column, or over an image with its
// lines and columns doubled.
#define DIFFUSION_IMAGE_HALVED 1
#define DIFFUSION_IMAGE_DOUBLED 2
// What a convolution or a resampled image is added to, if to anything: an
// addend, which is bound apart from the output, or what the output holds.
#define DIFFUSION_IMAGE_ADDS_ADDEND 1u
#define DIFFUSION_IMAGE_ADDS_OUTPUT 2u
// The function constants of the kernel that makes points, of the one that
// convolves and of the one that resamples an image. The images that are fp16 are
// those that points are made of, or those that a convolution makes or adds to.
#define DIFFUSION_IMAGE_CONSTANT_GROUPS 0
#define DIFFUSION_IMAGE_CONSTANT_ADDS 1
#define DIFFUSION_IMAGE_CONSTANT_RESAMPLING 2
#define DIFFUSION_IMAGE_CONSTANT_ZERO_EDGE 3
#define DIFFUSION_IMAGE_CONSTANT_HALVES 4

// What goes past a level of convolutions: an image of half the lines and the
// columns, each place the mean of 2 x 2, or of twice, each place there four
// times. Half as many outputs as channels are every second of them, the one at
// `phase` of each two or, with DIFFUSION_PHASE_LINE, the first on even lines
// and the second on odd ones; of twice as many every second one is a channel,
// and the others are 0.
#define DIFFUSION_PHASE_LINE 2u
struct DiffusionShortcutParams {
  uint32_t channels;
  uint32_t outputs;
  uint32_t width;  // of the output
  uint32_t phase;
};

// The scores of rows of an image over all its places, to their shares.
struct DiffusionSharesParams {
  uint32_t places;
  uint32_t stride;  // scores of a row, those past the places no place's
  float scale;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(DiffusionRowsParams) == 16 && sizeof(DiffusionProjectionParams) == 76 &&
                  sizeof(DiffusionAttentionParams) == 28 && sizeof(DiffusionAttentionBf16Params) == 28 &&
                  sizeof(DiffusionQueryRun) == 16 && sizeof(DiffusionKeyRun) == 8 &&
                  sizeof(DiffusionUnitAttentionParams) == 16 && sizeof(DiffusionConvolutionParams) == 72 &&
                  sizeof(DiffusionImageParams) == 36 && sizeof(DiffusionShortcutParams) == 16 &&
                  sizeof(DiffusionSharesParams) == 12 && sizeof(DiffusionSparseParams) == 36,
              "diffusion parameters have one layout on both sides");
#endif
