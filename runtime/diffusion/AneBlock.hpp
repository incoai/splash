#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "diffusion/AneShare.hpp"
#include "diffusion/Block.hpp"
#include "diffusion/BlockStack.hpp"
#include "diffusion/Operators.hpp"
#include "diffusion/Weights.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace splash::diffusion {

// What the GPU computes a denoiser's blocks in: the attention of most, as the times of
// the others find no share, and the products with their weights, bf16 if any are.
struct GpuArithmetic final {
  Arithmetic attention = Arithmetic::Int8, weights = Arithmetic::Int8;
};

// The projections of a denoiser's blocks on the Neural Engine, beside the GPU
// that runs the rest: it takes some of a block's rows (AneShare), each run of
// runRows() through the block's heads, its attention's output or its feed-forward
// half, a stage at a time. The GPU makes the int8 rows of a run, and puts what
// comes of them where its own projections go (diffusion/Operators.hpp). int8
// weights stay where they are. Of weights that the GPU multiplies in bf16, as a
// GGUF's are unless asked otherwise, the GPU makes int8 ones at the start of each
// block's stage that takes a run.
//
// What fails on the Neural Engine spoils the residual it was to update, and
// leaves the blocks to the GPU from then on: succeeded() tells.
class AneBlock final {
public:
  // The rows of a run through blocks of `rows`: the more, the less time each takes. But
  // a run is to end before the GPU is done with the other rows, so it is a third of
  // them at most, down to the least that is worth a run.
  static constexpr uint32_t kMostRows = 1024, kLeastRows = 256;
  [[nodiscard]] static constexpr uint32_t runRows(uint32_t rows) noexcept {
    uint32_t run = kMostRows;
    while (run > kLeastRows && 3 * run > rows) run /= 2;
    return run;
  }
  enum class Stage : uint8_t { Heads, Attention, FeedForward };

  // Whether the weights of blocks are such as it takes: all rounded by their
  // checkpoint, and without biases.
  [[nodiscard]] static bool takes(const model::SafetensorsCheckpoint &checkpoint, std::span<const BlockSource> sources);
  // None where the Neural Engine cannot run them: without its private interface, or
  // for other weights. `adapters`: a block's of `sources` each, or none; `share`: what
  // shareOut() gives it, in place of the share that is fastest.
  [[nodiscard]] static std::unique_ptr<AneBlock> create(metal::MetalBackend &backend, const BlockShape &shape,
                                                        const model::SafetensorsCheckpoint &checkpoint,
                                                        std::span<const BlockSource> sources,
                                                        std::span<const BlockAdapters> adapters,
                                                        const std::optional<AneShare> &share = std::nullopt);
  // `adapters` stay as they are for as long as it lives.
  AneBlock(metal::MetalBackend &backend, const BlockShape &shape, std::span<const BlockAdapters> adapters,
           const std::optional<AneShare> &share = std::nullopt, const GpuArithmetic &gpu = {});
  ~AneBlock();
  AneBlock(const AneBlock &) = delete;
  AneBlock &operator=(const AneBlock &) = delete;

  // The memory of its runs of blocks of `rows` rows.
  [[nodiscard]] uint64_t runBytes(uint32_t rows) const;
  // Has the program for blocks of `rows` rows compiled meanwhile, and the memory of
  // its runs made, if they are not yet.
  void prepare(uint32_t rows);
  // Has it take the share of blocks of `rows` rows, which attend `keys`, under
  // which they take the least time, and which may be none: what earlier blocks of
  // as many runs of both found, what this Mac keeps for those and what most blocks
  // attend in, or what the blocks of the runs to come find (ShareSearch). The GPU
  // alone runs them until the program is compiled.
  void shareOut(uint32_t rows, uint32_t keys);
  // Has the Mac keep the shares that the blocks found, and forgets them.
  void keepShares();
  // Gives back what it holds only while blocks run, and returns how much: not while
  // they do.
  uint64_t giveBack();
  // Runs `blocks` over the residual that `write` fills, and if a run failed once
  // more on the GPU alone, which `finished` hears of too; `again`, `part`:
  // BlockStack::run's. `times`: whether the time of the block at a place finds
  // the share; none: that of each. Those of other rows than it takes a share of find
  // none, and those of a ControlNet do more. `alike`: whether they take as long as in
  // the runs to come, as with a prompt they do not.
  void run(BlockStack &blocks, const std::function<void()> &write, const BlockStack::Encode &encode,
           const BlockStack::Finished &finished, bool again, const std::function<bool(uint32_t place)> &times = {},
           bool alike = true, const BlockStack::Part &part = {});
  // Has it take its share of blocks that no adapter updates too, a ControlNet's beside
  // those of a model with LoRAs, whose program may have no functions for them. The GPU
  // alone runs them until theirs is compiled.
  void takePlain();
  // What it takes of a block of `rows` rows with these updates, or none.
  [[nodiscard]] AneShare share(uint32_t rows, const BlockAdapters *adapters = nullptr) const noexcept;

  // Where the GPU writes the rows of a stage's run. Two runs of a stage have
  // memory at a time: a run's is that of the second before it, which
  // finish() is done with by then.
  [[nodiscard]] ProjectionRows rows(Stage stage, uint32_t run) const;
  // Has a run computed once the GPU has done what `graph` holds so far.
  void start(metal::CommandGraph &graph, Stage stage, uint32_t run, const BlockWeights &weights,
             const BlockAdapters *adapters);
  // Holds what follows in `graph` until it is, and gives the first `count` rows
  // of what it computed. `beside`, if any, adds what the GPU computes meanwhile,
  // however long that takes.
  [[nodiscard]] ComputedRows finish(metal::CommandGraph &graph, Stage stage, uint32_t run, uint32_t count,
                                    const std::function<void()> &beside = {});

  // Once the commands with its runs have completed: whether all since the last
  // call came out right. If not, it takes no more, and has said why on stderr.
  [[nodiscard]] bool succeeded();

private:
  // The memory of one run at a time, and its turns between the GPU and the
  // Neural Engine.
  struct Slot final {
    Slot(metal::MetalBackend &backend, const BlockShape &shape, Stage stage, uint32_t runRows);
    ane::Surface rows, scales;
    metal::MetalBuffer output;
    std::vector<ane::Surface> pieces;  // of the output: a function's outputs (AneFunction)
    ane::Handoff handoff;
    uint64_t done = 0;
    std::optional<ane::Program::Binding> binding{};  // to the weights of the block encoded last
    bool late = false;  // whether the GPU may have rows of its own to compute before the run begins
  };
  static constexpr uint32_t kSlots = 2;
  // A program, and whether it has the heads' functions.
  struct Built final {
    std::unique_ptr<ane::Program> program;
    bool heads = true;
  };
  // One that macOS compiles, or has.
  struct Compiled final {
    std::string record;  // names it, for what a Mac keeps of it (ane::recall)
    std::future<std::unique_ptr<Built>> building;
    std::unique_ptr<Built> built{};
    bool awaited = false;  // whether the first blocks have waited for it
    // Whether it is there, or will never be.
    [[nodiscard]] bool done() const;
    // Has the first blocks that want it wait a moment for it.
    void await();
  };
  // What computes runs of so many rows.
  struct Runs final {
    uint32_t rows = 0;
    Compiled updated;                 // for the denoiser's blocks
    std::optional<Compiled> plain{};  // for those without updates, where that has no functions for them
    std::array<std::array<std::unique_ptr<Slot>, kSlots>, 3> slots{};
  };
  // What it takes of blocks, and how that is found.
  struct Taken final {
    AneShare share{};
    std::optional<ShareSearch> search{};  // once the program is compiled
    std::string record{};                 // what the Mac keeps it as (ane::recall)
  };

  // Has macOS compile the functions for runs of `rows` rows through blocks with the
  // updates of each of `blocks`, null for none.
  [[nodiscard]] Compiled compile(uint32_t rows, std::span<const BlockAdapters *const> blocks) const;
  [[nodiscard]] Compiled compilePlain(uint32_t rows) const;
  // Takes the plain blocks' program once it is there, or `wait`s for it.
  void finishPlain(bool wait);
  // That of the blocks with these updates, or none.
  [[nodiscard]] ane::Program &programOf(const BlockAdapters *adapters) const;
  [[nodiscard]] Slot &slot(Stage stage, uint32_t run) const;
  // A projection's scales as the Neural Engine takes them, made once.
  [[nodiscard]] const metal::MetalBuffer &halves(const metal::MetalBuffer &scales);
  // The int8 weights of a stage's projections, by their index in it, where the GPU's
  // are bf16. All have memory once one is asked for.
  [[nodiscard]] const ProjectionWeights &codesOf(Stage stage, size_t projection);
  [[nodiscard]] ane::Program::Binding bind(Stage stage, const Slot &slot, const BlockWeights &weights,
                                           const BlockAdapters *adapters);
  // Once the program is compiled: has the blocks to come find the share, from what
  // the Mac keeps on.
  void beginSearch(bool alike);
  // The most it can take of blocks of rows_ rows.
  [[nodiscard]] AneShare most() const;
  // Whether it can run, which waits for the program.
  [[nodiscard]] bool ready();
  void fail(const std::string &reason);

  metal::MetalBackend *backend_;
  BlockShape shape_;
  std::span<const BlockAdapters> adapters_;
  std::vector<BlockAdapters> own_;  // these in int8
  GpuArithmetic gpu_;
  std::array<ProjectionWeights, 4> codes_{};  // of the block that runs
  bool plain_ = false;  // whether some of these blocks have no updates
  bool apart_ = false;  // whether blocks without come beside them
  std::optional<AneShare> given_;
  std::shared_ptr<std::atomic<bool>> stopped_;
  std::map<uint32_t, Runs> runs_;  // by their rows
  Runs *of_ = nullptr;             // those of the blocks whose share it takes
  struct Scales final {
    metal::MetalBuffer of, halves;
  };
  std::map<const void *, Scales> scales_;  // by where those they are made of lie
  metal::MetalBuffer spoiled_;
  uint32_t rows_ = 0, keys_ = 0;  // the blocks' whose share it takes
  // By a run's rows, the runs of the blocks' rows and of their keys, and whether they
  // attend sparsely.
  std::map<std::tuple<uint32_t, uint32_t, uint32_t, bool>, Taken> taken_;
  Taken *now_ = nullptr;  // of those blocks
  bool failed_ = false;
};

} // namespace splash::diffusion
