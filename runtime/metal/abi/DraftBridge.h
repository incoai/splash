#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#include "metal/abi/ExecutionGeometry.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The code bridge of a DSpine draft (ops::DraftBridge), the one the kernels
// are compiled for: after each layer every block row's output is read into a
// code of SPLASH_DRAFT_BRIDGE_CODE values, the anchor's code its token's
// codebook row, and each row past the anchor is written a message of
// SPLASH_DRAFT_BRIDGE_RANK values from its predecessor's code, gated by its
// own.
#define SPLASH_DRAFT_BRIDGE_CODE 1024u
#define SPLASH_DRAFT_BRIDGE_RANK 512u
// The bridge's epsilon, of its row norms and its codes' L2 norm.
#define SPLASH_DRAFT_BRIDGE_EPSILON 1e-6

// A bridge kernel's rows, `lanes` lanes of SPLASH_DRAFT_QUERY_ROWS block rows
// `hidden` wide, and each lane's anchor token.
struct DraftBridgeParams {
  uint32_t lanes;
  uint32_t hidden;
  uint32_t anchor[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DraftBridgeParams) == 8 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft bridge parameters are the same size on both sides");

// The exact-sender edges of a DSpine draft's proposal rows (ops::DraftSelector
// with ops::DraftSenderEdges), `lanes` lanes of SPLASH_DRAFT_QUERY_ROWS block
// rows `hidden` wide: each proposal row's last write redone with each of its
// SPLASH_DRAFT_CANDIDATES predecessor candidates (the anchor for the first),
// whose rows the sender buffers hold at block row x SPLASH_DRAFT_CANDIDATES +
// sender (a lane's anchor row's unused), and scored against each of its
// candidates through the sender table, [vocabulary][SPLASH_DRAFT_BRIDGE_RANK].
struct DraftSenderParams {
  uint32_t lanes;
  uint32_t hidden;
  uint32_t vocabulary;
};

static_assert(sizeof(DraftSenderParams) == 12, "Draft sender parameters are 12 bytes on both sides");

// A step of the sender table's build (model::buildSenderTable): `rows` rows
// from row `first` of the table's SPLASH_DRAFT_BRIDGE_RANK rows of the last
// write's columns `hidden` wide, and of the head's `vocabulary` outputs.
struct DraftSenderTableParams {
  uint32_t first;
  uint32_t rows;
  uint32_t hidden;
  uint32_t vocabulary;
};

static_assert(sizeof(DraftSenderTableParams) == 16, "Draft sender table parameters are 16 bytes on both sides");
