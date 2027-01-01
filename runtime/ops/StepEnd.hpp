#pragma once

// The end of a DeepSeek-V4.1 decode step in few dispatches (kernels/decode/step_end.metal): the bytes of
// LatentAttention::addRingUpdate and every paired source's open group from one dispatch a lane.

#include "metal/CommandGraph.hpp"
#include "metal/abi/StepEnd.h"
#include "ops/BufferExtent.hpp"

#include <cstdint>
#include <stdexcept>

namespace splash::ops {

struct StepEnd final {
  // A lane's state after a verify's retained rows (StateCommitParams).
  struct StateCommit final {
    // The state before the step and the one after it, two buffers: `layers` rings of `ring` bf16 latents each, then
    // `sources` open groups (fp32 [2][LATENT_ATTENTION_DIM], kv then gate).
    metal::MetalBuffer stateIn;
    metal::MetalBuffer stateOut;
    // The step's bf16 latents [layers][layerRows], of the lane's rows from its first on.
    metal::MetalBuffer latents;
    uint32_t layerRows = 0;
    // The paired sources' fp32 projections [sources][sourceRows], of the lane's rows, row 0 the position before the
    // step's first; none without sources.
    metal::MetalBuffer kv{};
    metal::MetalBuffer gate{};
    uint32_t sourceRows = 0;
    uint32_t layers = 0;
    uint32_t sources = 0;
    uint32_t ring = 0;
    // The sequence's tokens before the step, and the rows the lane may retain of it: the first set bits of its mask in
    // `retained`, a chain's, or all of them without `retained`.
    uint32_t committed = 0;
    uint32_t rows = 0;
    metal::MetalBuffer retained{};
    uint32_t lane = 0;
    // The rows stateOut's rings lack of stateIn's: with 0 stateOut may hold anything, and every slot is written. Else
    // stateOut is the state before the lane's last step, which retained so many rows, and only their slots and those of
    // this step's rows are.
    uint32_t behind = 0;
  };

  static void addStateCommit(metal::CommandGraph &graph, const StateCommit &commit) {
    const uint32_t layers = commit.layers, ring = commit.ring, rows = commit.rows, sources = commit.sources;
    if (!layers || !ring || !rows || (layers > 1 && commit.layerRows < rows) ||
        (sources > 1 && commit.sourceRows < rows + 1))
      throw std::invalid_argument("invalid latent state commit");
    constexpr uint64_t narrow = LATENT_ATTENTION_DIM * sizeof(uint16_t), wide = LATENT_ATTENTION_DIM * sizeof(float);
    const uint64_t state = uint64_t{layers} * ring * narrow + uint64_t{sources} * 2 * wide;
    requireBytes(commit.stateIn, state, "latent state");
    requireBytes(commit.stateOut, state, "latent state");
    requireBytes(commit.latents, (uint64_t{layers - 1} * commit.layerRows + rows) * narrow, "latent state step");
    if (sources) {
      const uint64_t projections = (uint64_t{sources - 1} * commit.sourceRows + rows + 1) * wide;
      requireBytes(commit.kv, projections, "latent open group kv");
      requireBytes(commit.gate, projections, "latent open group gate");
    }
    const bool counted = static_cast<bool>(commit.retained);
    if (counted) requireBytes(commit.retained, (uint64_t{commit.lane} + 1) * sizeof(uint32_t), "latent retained rows");
    // The slots of the rows behind and of the step's, which end at the last row's; every slot where those reach around
    // the ring.
    const uint64_t lacking = uint64_t{commit.behind} + rows;
    const bool whole = !commit.behind || commit.behind > commit.committed || lacking >= ring;
    const uint32_t slots = whole ? ring : static_cast<uint32_t>(lacking);
    const uint32_t first = whole ? 0 : (commit.committed - commit.behind) % ring;
    const StateCommitParams params{commit.committed, rows,  ring,  counted, commit.lane, layers,
                                   commit.layerRows, first, slots, sources, commit.sourceRows};
    // Without a source, and without retained rows, the latents stand in their bindings, unread.
    graph.add("latent_state_commit",
              {commit.stateIn, commit.latents, sources ? commit.kv : commit.latents,
               sources ? commit.gate : commit.latents, commit.stateOut, counted ? commit.retained : commit.latents},
              params, {layers * ((slots + STATE_COMMIT_SLOTS - 1) / STATE_COMMIT_SLOTS) + sources, 1, 1},
              {STATE_COMMIT_THREADS, 1, 1});
  }
};

} // namespace splash::ops
