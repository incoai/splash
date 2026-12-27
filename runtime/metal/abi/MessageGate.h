#pragma once

// Parameters of the message gate kernels: with g = down(norm(x), norm(m)), a row becomes
// (1 - tanh(forget g)) x + tanh(gain g) m, then takes a weighted RMS norm.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define MESSAGE_GATE_MAXIMUM_GATES 3u
#define MESSAGE_GATE_MESSAGES 4u
#define MESSAGE_GATE_MESSAGE_STATES 2u
#define MESSAGE_GATE_RANK 64u
// The inputs of a part of the down projection, of x's or of the message's alone.
#define MESSAGE_GATE_PART_INPUTS 128u
#define MESSAGE_GATE_MAXIMUM_PARTS 36u
// A row's columns are whole workers and whole float4s of pieces.
#define MESSAGE_GATE_WORKER_COLUMNS 96u
#define MESSAGE_GATE_MAXIMUM_WORKERS 24u
#define MESSAGE_GATE_PIECE_COLUMNS 32u
#define MESSAGE_GATE_MAXIMUM_PIECES 72u
#define MESSAGE_GATE_ROW_COLUMNS 384u
#define MESSAGE_GATE_SLICED_ROWS 512u

// Each message's coefficients (softmax weight times inverse RMS of a state) and inverse RMS, and the inverse RMS of
// each mixed input in its query's slot.
struct MessageGateRow {
  float coefficients[MESSAGE_GATE_MESSAGES][MESSAGE_GATE_MESSAGE_STATES];
  float message_inverse[MESSAGE_GATE_MESSAGES];
  float input_inverse[MESSAGE_GATE_MESSAGES];
};

static_assert(sizeof(MessageGateRow) == 64, "a row's gate scalars are 64 bytes on both sides");

// Gate g takes the mixed input inputs[g] and the message messages[g]; `hidden` is whole runs of
// MESSAGE_GATE_ROW_COLUMNS, and x_stride and state_plane count values.
struct MessageGateParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t gates;
  uint32_t x_stride;
  uint32_t state_plane;
  uint32_t splits;
  uint32_t slices;
  uint32_t row_offset;
  uint32_t inputs[MESSAGE_GATE_MAXIMUM_GATES];
  uint32_t messages[MESSAGE_GATE_MAXIMUM_GATES];
};

static_assert(sizeof(MessageGateParams) == 56, "message gate parameters are 56 bytes on both sides");
