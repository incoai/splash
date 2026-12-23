#pragma once

#include "diffusion/Weights.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SsdReaders.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace splash::diffusion {

// When the backend gives up on a command. One holds a whole block, whose
// attention takes four times as long for twice the rows: an M6 took 30 s for
// 160,000. A request with long references has 300,000, and other programs may
// use the GPU as well.
inline constexpr double kBlockTimeoutSeconds = 1800;

// A model's transformer blocks, run in order, once or again and again. Their
// projections are read from the SSD ahead of the GPU, into two slots that come
// around, so a stack takes the memory of two blocks as long as the GPU takes
// twice as long for a block as the drive. Where it does not, blocks stay in memory
// after they ran (ReadPace), as far as there is room, spread evenly over all: so many
// that the drive keeps up with the rest, also where it comes to read at half its rate.
// Norms, scales and biases, small, always stay. run() throws what fails in the reads.
//
// Another program may have weights of a block (model::SafetensorsCheckpoint), which
// it gives only while a run waits for them. So no such block is read ahead of its
// run, and each stays as far as there is room.
//
// Blocks of other checkpoints, a ControlNet's, may be in the same stack. A run then
// says in which order they come, and all share the slots and the room.
class BlockStack final {
public:
  BlockStack(metal::MetalBackend &backend, model::SsdReaders &readers,
             std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint, std::vector<BlockSource> blocks);
  ~BlockStack();
  BlockStack(const BlockStack &) = delete;
  BlockStack &operator=(const BlockStack &) = delete;
  // Adds blocks of another checkpoint, unless it has them, and returns the index of
  // the first. They run where an order names them.
  uint32_t include(const std::shared_ptr<const model::SafetensorsCheckpoint> &checkpoint,
                   std::span<const BlockSource> blocks);
  // Lets go of a checkpoint's again, if it has them. No others get their indices.
  void exclude(const model::SafetensorsCheckpoint &checkpoint);
  // The memory that `blocks` take at the least: the two slots, and what is written of a
  // block whose weights are packed.
  [[nodiscard]] static uint64_t leastBytes(const model::SafetensorsCheckpoint &checkpoint,
                                           std::span<const BlockSource> blocks);

  // Starts to read the first blocks of an order, for a run that comes soon; none: of
  // all that it was made of.
  void readAhead(std::span<const uint32_t> order = {});
  // Runs every block once, or those of a part, each known by its place in the order.
  // `encode` adds a block's dispatches to its command, whose weights are read once it
  // is submitted; the next block is encoded while the GPU runs it. `finished` hears of
  // each block as its command ends, before the next one's is submitted, and of the
  // GPU's `seconds` for it. It may throw to give up the run, which then stops the reads before it
  // throws on. `again`: whether another run follows, whose first blocks are read as
  // the last ones run, and for which blocks may stay. `part`: the blocks that run:
  // those at the places [first, end) of an order, where the others of it follow in a
  // run of their own. No order: all that it was made of, one after another.
  using Encode = std::function<void(metal::CommandGraph &graph, uint32_t place, const BlockWeights &weights)>;
  using Finished = std::function<void(uint32_t place, double seconds)>;
  struct Part final {
    uint32_t first = 0, end = UINT32_MAX;
    std::span<const uint32_t> order{};
  };
  void run(const Encode &encode, const Finished &finished, bool again, const Part &part);
  void run(const Encode &encode, const Finished &finished = {}, bool again = false) { run(encode, finished, again, {}); }

  // Gives back `bytes` of its memory or more, if it holds as many, and returns how
  // much: that of blocks that stay, and then of the slots. Not while it runs.
  uint64_t giveBack(uint64_t bytes);
  // Gives back as many of the blocks that stay as keep something else from taking
  // `bytes`.
  void makeRoom(uint64_t bytes);

  // How many it was made of.
  [[nodiscard]] uint32_t blocks() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::diffusion
