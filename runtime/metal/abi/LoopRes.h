#pragma once

// Parameter layout of the LoopRes route (kernels/shared/loopres_route.metal,
// ops/LoopRes.hpp): one route step of a Sabi-Noema-1.5 target, mixing the bank
// rows of the listed source slots into the current hidden rows.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define LOOPRES_MAX_SOURCES 32u

struct LoopResRouteParams {
  uint32_t rows;
  // Rows each bank slot holds: slot s's row r is at (s * max_rows + r).
  uint32_t max_rows;
  uint32_t hidden;
  uint32_t num_heads;
  uint32_t head_dim;
  uint32_t query_rank;
  uint32_t site;
  uint32_t pass_slot;
  uint32_t num_sources;
  uint32_t rel_slots;
  uint32_t sites;
  float inv_sqrt_head_dim;
  uint32_t source_slots[LOOPRES_MAX_SOURCES];
  uint32_t key_ids[LOOPRES_MAX_SOURCES];
  uint32_t rel_ids[LOOPRES_MAX_SOURCES];
};

static_assert(sizeof(LoopResRouteParams) == 12 * 4 + 3 * LOOPRES_MAX_SOURCES * 4,
              "LoopRes route parameters are the same on both sides");
