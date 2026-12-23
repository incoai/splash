#pragma once

#include "diffusion/Adapter.hpp"
#include "diffusion/AneBlock.hpp"
#include "diffusion/AneShare.hpp"
#include "diffusion/Arithmetic.hpp"
#include "diffusion/Block.hpp"
#include "diffusion/BlockStack.hpp"
#include "diffusion/ControlNet.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/Request.hpp"
#include "diffusion/Sampling.hpp"
#include "diffusion/Sequence.hpp"
#include "diffusion/Weights.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SsdReaders.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::diffusion {

// The model that takes a latent from noise to a picture, or to a video with
// its sound: a stack of blocks (diffusion/BlockStack.hpp) over the rows of a
// sequence (diffusion/Sequence.hpp), whose output rows become a velocity. Each
// family's is a class of its own, which knows the layers around its blocks. What
// a request is as rows, and its way through the steps (diffusion/Sampling.hpp),
// is the same for all.
class Denoiser {
public:
  // The model that the checkpoint holds, which the names of its tensors tell. Throws
  // std::invalid_argument for a file of another.
  // `ane`: whether the Neural Engine may take a share of its blocks; `share`:
  // which, in place of the fastest.
  [[nodiscard]] static std::unique_ptr<Denoiser> load(metal::MetalBackend &backend, model::SsdReaders &readers,
                                                      std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint,
                                                      std::span<const AdapterFile> adapters,
                                                      const AskedArithmetic &asked, bool ane,
                                                      const std::optional<AneShare> &share = std::nullopt);
  virtual ~Denoiser() = default;
  Denoiser(const Denoiser &) = delete;
  Denoiser &operator=(const Denoiser &) = delete;

  // After how many layers of its text encoder it reads the states of a token,
  // in ascending order; none: after all that the encoder's checkpoint holds.
  [[nodiscard]] virtual std::vector<uint32_t> textLayers() const { return {}; }

  // Whether the Neural Engine may take a share of its blocks, and how many of these
  // attend in int8 and how many of their projections, four each, hold int8 weights.
  struct Precision final {
    bool ane = false;
    size_t blocks = 0, int8Attentions = 0, int8Projections = 0;
  };
  [[nodiscard]] Precision precision() const;
  // How many of a request's steps attend sparsely: none of a video that is too long or
  // too small for it, whatever density they ask for.
  [[nodiscard]] virtual size_t sparseSteps(const Request &) const { return 0; }
  // The memory a request's steps take beside the loaded model, at the least.
  [[nodiscard]] virtual uint64_t workingBytes(const Request &request) const = 0;
  // Throws std::invalid_argument for a request that takes more memory than the
  // GPU may use, which its sizes tell before anything of it is encoded.
  void requireMemory(const Request &request) const;
  // The finished latent of a request's steps, from its seed's noise.
  // `text`: the text encoder's states of its tokens, fp32 [token][of
  // textLayers()][hidden]; `given`: the latents of its references, and then of
  // its keyframes. What it took for that it gives back.
  [[nodiscard]] Latent denoise(const Request &request, const metal::MetalBuffer &text, std::span<const Given> given,
                               const Progress &progress, const Take &take);

  // The steps one by one, for whoever takes the latent through them. A sequence
  // with all that is the same of it at every noise level; it needs its denoiser.
  class Held {
  public:
    virtual ~Held() = default;
    // What the model predicts of the output's rows, `values` as its stretches take
    // them, at the levels and with the heads of a step: their velocity x0 - noise.
    // `finished` and `again`: BlockStack::run's. What it throws leaves all as it was.
    [[nodiscard]] virtual std::vector<float> velocity(std::span<const float> values, const Step &step,
                                                      const BlockStack::Finished &finished, bool again) = 0;
    // How many blocks that runs, those of its ControlNets among them.
    [[nodiscard]] virtual uint32_t turns() const = 0;
    // The blocks alone, for who changes their rows in between: runs those of `part`
    // of the list that the checkpoint has as `list`, over the residual of the
    // sequence, or of as many of its rows as the list is for. `read` writes that
    // residual from value `at` on, more than once where a run failed, and `write`
    // gets what it comes to. `rows`: how many there are. Not for a sequence with
    // ControlNets, which run in whole steps.
    struct Residual final {
      uint32_t rows = 0;
      std::function<void(size_t at, std::span<float> to)> read;
      std::function<void(size_t at, std::span<const float> from)> write;
    };
    virtual void blocks(const std::string &list, const BlockStack::Part &part, const Residual &residual,
                        const Step &step, const BlockStack::Finished &finished) = 0;
  };
  // Reads the sequence's values. Throws std::invalid_argument for one that is not
  // of this model.
  [[nodiscard]] virtual std::unique_ptr<Held> hold(const Sequence &sequence) = 0;
  // Another program has rows as the checkpoint's own layers take and make them. A
  // family that has their values in another order brings those of a stretch from the
  // one to the other, `out` to the program or from it.
  virtual void reorder(Stretch::Of, std::span<float>, uint32_t /*rows*/, bool /*out*/) const {}
  // Makes all that these noise levels need at once, and forgets the others. That of
  // another level is made as a step comes to it.
  virtual void expect(std::span<const float> sigmas) = 0;
  // Has the Mac keep what the Neural Engine's blocks found (AneBlock).
  void keepShares();
  // Runs the blocks in the memory of another denoiser's of the same file.
  void shareBlocks(Denoiser &other) { blocks_ = other.stack(); }
  // Lets go of a ControlNet's blocks, whose sequences are gone.
  virtual void forget(const model::SafetensorsCheckpoint &net);
  [[nodiscard]] uint32_t blocks() const noexcept { return static_cast<uint32_t>(sources_.size()); }
  // Gives back `bytes` of the blocks' memory or more, if it holds as many, and
  // returns how much. They come again when a step needs them.
  uint64_t giveBack(uint64_t bytes) {
    const uint64_t given = ane_ ? ane_->giveBack() : 0;
    return given < bytes && blocks_ ? given + blocks_->giveBack(bytes - given) : given;
  }

  // A request as rows, and a latent as those of the output and back. `channels`,
  // `patch`: of the latent's noise (drawLatent).
  [[nodiscard]] virtual uint32_t channels() const = 0;
  [[nodiscard]] virtual uint32_t patch() const { return 1; }
  [[nodiscard]] virtual LatentSize outputSize(const Request &request) const { return pictureSize(request); }
  [[nodiscard]] virtual Sequence sequenceOf(const Request &request, const metal::MetalBuffer &text,
                                            std::span<const Given> given) const = 0;
  [[nodiscard]] virtual std::vector<float> rowsOf(const Latent &latent) const = 0;
  [[nodiscard]] virtual Latent latentOf(std::span<const float> rows, const LatentSize &size) const = 0;
  // Brings a video or a picture from the statistics that the model has it in, if it
  // has its own, to its codec's.
  virtual void toCodec(std::span<float>) const {}

protected:
  // Of blocks of one shape, and updates by adapters, for which each family has names
  // of its own.
  Denoiser(metal::MetalBackend &backend, model::SsdReaders &readers,
           std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint, std::span<const AdapterFile> adapters,
           const BlockShape &shape, std::vector<BlockSource> sources, const AskedArithmetic &asked);
  // What each family's constructor ends with, once refinerSources_ and names_ are there.
  // Loads the updates of the blocks, `fp32`: of what else there may be some
  // (loadAdapters). `first`: of the blocks of a step, the one from which on the Neural
  // Engine takes a share, if it may.
  void finish(const std::map<std::string, Fp32Weights> &fp32, bool ane, const std::optional<AneShare> &share,
              size_t first = 0);
  // A layer around the blocks (loadLayer).
  [[nodiscard]] AffineMap load(const std::string &module, uint64_t outputs, uint64_t inputs) const {
    return loadLayer(*checkpoint_, files_, module, outputs, inputs, names_);
  }
  // The updates of a step's block, or none for a model without adapters.
  [[nodiscard]] const BlockAdapters *updatesOf(size_t block) const {
    return adaptersOf(adapters_, refinerSources_.size() + block);
  }
  // Runs a text's rows through the blocks that refine it (diffusion/TextRefiner.hpp).
  void refine(const metal::MetalBuffer &residual, const metal::MetalBuffer &angles = {}) const;

  // The blocks, which take memory from their first run on.
  [[nodiscard]] std::shared_ptr<BlockStack> stack();
  // The blocks of a step that goes by ControlNets, whose own are in the stack from then
  // on and attend in what the denoiser is asked for or else in what their file marks.
  struct NetKind final {
    // Reads what the blocks of a file are.
    std::function<std::vector<BlockSource>(const model::SafetensorsCheckpoint &net)> sources;
    // The denoiser's blocks ahead of its last list, each of which one of a net's follows
    // before the others.
    uint32_t refiners = 0;
    // Whether they run over as many rows as the blocks of which the Neural Engine takes a
    // share, and so have it take one of them too.
    bool shared = true;
  };
  [[nodiscard]] ControlOrder orderOf(std::span<const Control> controls, const NetKind &kind);
  // One that such a step has.
  [[nodiscard]] const ControlNet &netOf(const Control &control) const { return nets_.at(control.net.get()); }
  // A block for up to `rows` rows, in a workspace that all who need as many share;
  // `video`: Block's, for which it has one of its own.
  [[nodiscard]] std::shared_ptr<const Block> blockOf(uint32_t rows, const std::optional<VideoRows> &video = {});
  // Has blocks of a checkpoint, the denoiser's or a ControlNet's, compute as was asked
  // for. A GPU without matrix units multiplies int8 no faster, and packed weights
  // become bf16 there.
  void chooseArithmetic(const model::SafetensorsCheckpoint &checkpoint, std::span<BlockSource> blocks,
                        BlockShape &shape) const;
  // Has the Neural Engine's program for blocks of `rows` rows made, and its memory: a
  // sequence does before it makes room for its own.
  void prepare(uint32_t rows);
  // What rows take that blocks run over together, with a workspace for them; `video`:
  // blockOf's.
  [[nodiscard]] uint64_t runBytes(uint32_t rows, const std::optional<VideoRows> &video = {}) const {
    return rowBytes(shape_, rows) + Block::workspaceBytes(shape_, rows, adapterValues(adapters_), video);
  }
  // The residual alone of so many rows.
  [[nodiscard]] uint64_t residualBytes(uint64_t rows) const { return rows * shape_.hidden * sizeof(float); }
  // What the steps of a sequence of so many rows take at the least, with no block kept
  // beyond the slots.
  [[nodiscard]] uint64_t stepBytes(uint32_t rows, const std::optional<VideoRows> &video = {}) const {
    return BlockStack::leastBytes(*checkpoint_, sources_) + (ane_ ? ane_->runBytes(rows) : 0) + runBytes(rows, video);
  }
  // Where blocks are among those of a step: `part` of the `count` that a list has
  // from `first` on. Throws std::invalid_argument for a list without them, or for
  // more or fewer `rows` than it is for.
  struct List final {
    uint32_t first = 0, count = 0, rows = 0;
  };
  [[nodiscard]] static BlockStack::Part among(const List &list, const BlockStack::Part &part, uint32_t rows);
  // Runs all blocks over the residual that `write` fills, and the Neural Engine its
  // share of those of `rows` rows that attend `keys`; `times`, `alike`:
  // AneBlock::run's.
  struct Shared final {
    uint32_t rows = 0, keys = 0;
    std::function<bool(uint32_t place)> times{};
    bool alike = true;
  };
  void run(const std::function<void()> &write, const BlockStack::Encode &encode, const BlockStack::Finished &finished,
           bool again, const Shared &shared, const BlockStack::Part &part = {});
  // Writes what a layer makes of `rows` rows of a stretch. Refuses values of another
  // width than it takes.
  static void embed(const AffineMap &layer, std::span<const float> values, uint32_t rows, float *to);

  metal::MetalBackend &backend_;
  model::SsdReaders &readers_;
  std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint_;
  std::vector<AdapterFile> files_;       // the adapters, of which adapters_ is what updates the blocks
  BlockShape shape_;
  std::vector<BlockSource> refinerSources_, sources_;  // of the blocks that refine a text, and those of a step
  std::map<std::string, OutputRange> names_;           // that other tools have for modules, where there are adapters
  std::vector<BlockAdapters> adapters_;                // a block's, those of the refiner's first
  std::unique_ptr<AneBlock> ane_;        // for the blocks of a step, or the last of them

private:
  AskedArithmetic asked_;
  std::map<const model::SafetensorsCheckpoint *, ControlNet> nets_;
  std::shared_ptr<BlockStack> blocks_;
  std::weak_ptr<const Block> block_;
  uint32_t blockRows_ = 0;  // of block_
};

} // namespace splash::diffusion
