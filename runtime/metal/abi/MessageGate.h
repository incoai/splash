#pragma once

// Parameters of the message gate kernels (kernels/shared/message_gate.metal,
// message_gate_matrix.metal, ops/MessageGate.cpp): a row x takes a message m
// by gates of a low-rank projection of both, g = down(norm(x), norm(m)), as
// (1 - tanh(forget g)) x + tanh(gain g) m, in fp32; a weighted RMS norm then
// writes the projections' bf16 input. A message is a mix of the pass before's
// two states, which the gates mix themselves from the states' bf16 rows and
// the coefficients the mix that writes x leaves beside it (MessageGateRow):
// the four messages of a row as fp32 rows took four times the bytes of the
// two states to write and again to read.
//
// A call's gates (a layer's q, k and v inputs, or its FFN's) run in two
// dispatches. The first, message_gate_down, projects tiles of rows of a gate,
// each row's x and message normalized and rounded to bf16 as the source
// rounds its bf16 projection's input, to their MESSAGE_GATE_RANK rank values.
// The projection's inputs are taken in parts of MESSAGE_GATE_PART_INPUTS,
// whose fp32 sums are added in order: `splits` workers of a tile take the
// parts between them, so that few rows still spread the weights' bytes over
// the cores. The second, message_gate_apply, adds the workers' sums, rounds
// them to bf16, and takes tiles of rows of a gate through forget, gain and the
// norm: in one threadgroup of simdgroups of MESSAGE_GATE_WORKER_COLUMNS
// columns, whose values stay in registers until the rows' norms are known, or
// in `slices` threadgroups of simdgroups of MESSAGE_GATE_PIECE_COLUMNS
// columns, whose values go through device scratch and of which the last to
// finish writes the rows (kernels/common/split_reduce.h). A row's squares are
// added by pieces of MESSAGE_GATE_PIECE_COLUMNS columns in column order either
// way, so that a row's bits are the same whatever the tiles and the slices;
// the splits add the parts' sums in other groups.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define MESSAGE_GATE_MAXIMUM_GATES 3u
// A row's messages, its q, k, v and FFN inputs', and the states each mixes.
#define MESSAGE_GATE_MESSAGES 4u
#define MESSAGE_GATE_MESSAGE_STATES 2u
#define MESSAGE_GATE_RANK 64u
// The inputs of a part of the down projection, of x's or of the message's
// alone, and the most parts of a row.
#define MESSAGE_GATE_PART_INPUTS 128u
#define MESSAGE_GATE_MAXIMUM_PARTS 36u
// A simdgroup's columns of the rest in one threadgroup, the most simdgroups of
// a row, the pieces of columns its squares are added by, and the columns a row
// is whole runs of, whole workers' and whole float4s of pieces. A worker of 96
// columns keeps within a thread's registers on Apple10 and Apple11, which one
// of 128 did not, in the same time.
#define MESSAGE_GATE_WORKER_COLUMNS 96u
#define MESSAGE_GATE_MAXIMUM_WORKERS 24u
#define MESSAGE_GATE_PIECE_COLUMNS 32u
#define MESSAGE_GATE_MAXIMUM_PIECES 72u
#define MESSAGE_GATE_ROW_COLUMNS 384u

// What a row's mixes leave for its gates: each message's coefficients of the
// pass before's states (its softmax weight of a state times the state's
// inverse RMS) and its inverse RMS, and the inverse RMS of each of the row's
// mixed inputs in the slot of its query of the mix that writes them: a
// mixer's up to three, its FFN's one in slot 0. No mix writes the last slot.
struct MessageGateRow {
  float coefficients[MESSAGE_GATE_MESSAGES][MESSAGE_GATE_MESSAGE_STATES];
  float message_inverse[MESSAGE_GATE_MESSAGES];
  float input_inverse[MESSAGE_GATE_MESSAGES];
};

static_assert(sizeof(MessageGateRow) == 64, "a row's gate scalars are 64 bytes on both sides");

// `gates` gates of `rows` rows of `hidden` values, whole runs of
// MESSAGE_GATE_ROW_COLUMNS: gate g's x the mixed input inputs[g] of rows of
// x_stride values (column inputs[g] hidden), its message messages[g] of the
// rows' MessageGateRow, the pass before's states state_plane values apart.
struct MessageGateParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t gates;
  uint32_t x_stride;
  uint32_t state_plane;
  uint32_t splits;
  uint32_t slices;
  uint32_t inputs[MESSAGE_GATE_MAXIMUM_GATES];
  uint32_t messages[MESSAGE_GATE_MAXIMUM_GATES];
};

static_assert(sizeof(MessageGateParams) == 52, "message gate parameters are 52 bytes on both sides");
