#pragma once

// The end of a DeepSeek-V4.1 decode step in few dispatches (kernels/decode/step_end.metal, ops/StepEnd.hpp): a lane's
// state after the step, every layer's at once, and the selection of a step of one greedy row.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/LatentAttention.h"

// The slots of one layer's ring a threadgroup of a state commit writes, each of its threads 16 bytes of one; another
// threadgroup writes a paired source's open group, a thread 16 bytes of its kv and of its gate.
#define STATE_COMMIT_SLOTS 2u
#define STATE_COMMIT_THREADS (LATENT_ATTENTION_DIM / 4u)

// A lane's state after a verify's retained rows (latent_state_commit), as latent_ring_update leaves each layer's ring
// (LatentRingParams) and each paired source's open group: with committed + retained odd, the projections of position
// committed + retained - 1, else as they were. A state holds the `layers` rings, `ring` bf16 latents each, then the
// `sources` open groups, fp32 kv then gate. Of each ring the `slots` slots from slot `first` on (mod ring) are written:
// all of them, or only those whose latent the state written to lacks. The step's latents of a layer lie `layer_rows`
// rows after the layer's before it, and a source's projections `source_rows` rows after the source's before it, row 0
// the position before the step's first. `committed`, `rows`, `retained` and `lane` are LatentRingParams': without
// `retained` the step retains all of `rows`.
struct StateCommitParams {
  uint32_t committed;
  uint32_t rows;
  uint32_t ring;
  uint32_t retained;
  uint32_t lane;
  uint32_t layers;
  uint32_t layer_rows;
  uint32_t first;
  uint32_t slots;
  uint32_t sources;
  uint32_t source_rows;
};

static_assert(sizeof(StateCommitParams) == 44, "state commit parameters are 44 bytes on both sides");
