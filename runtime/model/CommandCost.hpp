#pragma once

// What a prefill command may hold and what a command or a pass of it does, in the model's units. No value is a time the
// model guesses.

#include "metal/abi/ExecutionGeometry.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>

namespace splash::model {

struct LayerRange final {
  uint32_t first = 0, end = 0;
  bool operator==(const LayerRange &) const = default;
};
// The layers a pass from layer `first` runs with `passesLeft` passes left, itself included: an even share.
[[nodiscard]] constexpr LayerRange passLayers(uint32_t first, uint32_t passesLeft, uint32_t layers) noexcept {
  return {first, first + (layers - first) / passesLeft};
}
// The first rows of a lone prompt's command, which in its first pass run the layers before `end` alone while the SSD
// reads the streamed table's rows of the others.
struct PrefillLead final {
  uint32_t rows = 0;  // none without a lead
  uint32_t end = 0;
  // A lead and the rows behind it in its chunk each hold more, so that they take the kernels of a chunk.
  static constexpr uint32_t kFewRows = 64;
  explicit operator bool() const noexcept { return rows != 0; }
  bool operator==(const PrefillLead &) const = default;
};

// The capabilities of one prefill command that differ between models; the scheduler takes them anew between commands.
struct CommandLimits final {
  uint32_t commandRows = 0;      // of one command, all lanes together
  uint32_t layers = 1;           // the target's, and the most passes
  uint32_t tableLayer = 0;       // the layer that reads a streamed table's rows, where a prompt may lead; else 0
  // The fewest rows the command's faster path takes; commands below it are priced apart.
  uint32_t minimumUnitRows = 1;
  uint32_t lanes = SPLASH_DEFAULT_LANES;  // the most requests the runtime runs at once
  // Lanes whose history may hold pages of only an index while the command runs; 0 for K/V that does not spill.
  uint32_t indexPageLanes = 0;
  bool streamsWeights = false;   // commands then run in layer passes, each reading only its layers' weights
  uint32_t expertLoads = 0;      // the most a pass may hold (ExpertStore::commandLoads), 0 where none load
  // The most query-key pairs of one attention layer, which the GPU's wait limit binds and only fewer rows lower.
  // Planning keeps to it; the runtime does not refuse more.
  uint64_t attentionPairs = std::numeric_limits<uint64_t>::max();
  // The most tiles of a pass each layer of which loads streamed experts a tile at a time, as Hy4-flash's do: each adds
  // command buffers, which the queue bounds.
  uint32_t passTileRows = 1;
  uint32_t maximumPassTiles = std::numeric_limits<uint32_t>::max();

  [[nodiscard]] constexpr uint32_t layersPerPass(uint32_t rows) const noexcept {
    const uint32_t tiles = rows ? 1 + (rows - 1) / passTileRows : 1;
    return std::max(1u, maximumPassTiles / tiles);
  }

  bool operator==(const CommandLimits &) const = default;
};

// The most layers before the end of a lead in a command of `rows` rows: the first pass's, never the last, whose output
// rows its chunks share. The lead, the rest of its chunk and each further chunk load a led layer's experts in turn.
[[nodiscard]] constexpr uint32_t leadLayers(uint32_t passes, const CommandLimits &limits, uint32_t rows) noexcept {
  const uint32_t pass = passLayers(0, passes, limits.layers).end, most = passes > 1 ? pass : pass - 1;
  if (!limits.expertLoads) return most;
  const uint32_t chunks = (rows + SPLASH_PREFILL_TOKEN_BUDGET - 1) / SPLASH_PREFILL_TOKEN_BUDGET;
  return std::min(most, limits.expertLoads > pass ? (limits.expertLoads - pass) / chunks : 0);
}

// One lane of a prefill command as the engine would run it.
struct PrefillLane final {
  uint32_t position = 0;  // rows already in its K/V
  uint32_t rows = 0;      // rows this command adds
  bool operator==(const PrefillLane &) const = default;
};

// What a command or one pass of it does.
struct CommandWork final {
  uint64_t attentionPairs = 0;      // query-key pairs over the attention layers run
  // The pairs of the target's heaviest attention layer, whatever the pass.
  uint64_t layerAttentionPairs = 0;
  uint64_t weightReadBytes = 0;     // weights read from the SSD on demand
  uint64_t spilledKvReadBytes = 0;  // spilled K/V read from the SSD
  bool operator==(const CommandWork &) const = default;
};

// One completed command or pass.
struct CommandSample final {
  CommandWork work;                       // realized, not expected
  double wallMilliseconds = 0.0;
  double imageEncodeMilliseconds = 0.0;   // the encode command ahead of a prefill
  bool representative = true;             // false when the completion added work of its own
};

// What planning asks a model, on the engine thread with no command in flight.
class PrefillWorkSource {
public:
  virtual ~PrefillWorkSource() = default;
  // Expected work of a whole command. The lanes fill its chunks in order.
  [[nodiscard]] virtual CommandWork prefillWork(std::span<const PrefillLane> lanes) const = 0;
};

} // namespace splash::model
