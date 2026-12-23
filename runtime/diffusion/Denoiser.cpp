#include "diffusion/Denoiser.hpp"

#include "diffusion/AttentionChoice.hpp"
#include "diffusion/IdeogramDenoiser.hpp"
#include "diffusion/MiniMaxDenoiser.hpp"
#include "diffusion/QwenImageDenoiser.hpp"
#include "diffusion/StoredWeights.hpp"
#include "diffusion/TextRefiner.hpp"
#include "diffusion/ZImageDenoiser.hpp"

#include <algorithm>
#include <format>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace splash::diffusion {

std::unique_ptr<Denoiser> Denoiser::load(metal::MetalBackend &backend, model::SsdReaders &readers,
                                         std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint,
                                         std::span<const AdapterFile> adapters,
                                         const AskedArithmetic &asked, bool ane,
                                         const std::optional<AneShare> &share) {
  const auto made = [&]<class Model>(std::type_identity<Model>) -> std::unique_ptr<Denoiser> {
    return std::make_unique<Model>(backend, readers, checkpoint, adapters, asked, ane, share);
  };
  const auto holds = [&](std::string_view prefix) { return !checkpoint->names(prefix).empty(); };
  if (holds("transformer_blocks.")) return made(std::type_identity<QwenImageDenoiser>{});
  if (holds("noise_refiner.")) return made(std::type_identity<ZImageDenoiser>{});
  if (holds("reference_latent_indicator.")) return made(std::type_identity<IdeogramDenoiser>{});
  if (holds("adaln_t_table")) return made(std::type_identity<MiniMaxDenoiser>{});
  throw std::invalid_argument("this file holds no image or video model that Splash knows");
}

Denoiser::Denoiser(metal::MetalBackend &backend, model::SsdReaders &readers,
                   std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint,
                   std::span<const AdapterFile> adapters, const BlockShape &shape, std::vector<BlockSource> sources,
                   const AskedArithmetic &asked)
    : backend_(backend), readers_(readers), checkpoint_(std::move(checkpoint)), files_(adapters.begin(), adapters.end()),
      shape_(shape), sources_(std::move(sources)), asked_(asked) {
  chooseArithmetic(*checkpoint_, sources_, shape_);
}

void Denoiser::chooseArithmetic(const model::SafetensorsCheckpoint &checkpoint, std::span<BlockSource> blocks,
                                BlockShape &shape) const {
  chooseAttention(backend_, checkpoint, asked_.attention, blocks, shape);
  for (BlockSource &block : blocks)
    block.packedArithmetic = backend_.capabilities().hasMatrixUnits() ? asked_.packed : Arithmetic::Bf16;
}

void Denoiser::finish(const std::map<std::string, Fp32Weights> &fp32, bool ane, const std::optional<AneShare> &share,
                      size_t first) {
  if (!files_.empty()) {
    std::vector<BlockSource> all = refinerSources_;
    all.insert(all.end(), sources_.begin(), sources_.end());
    adapters_ = loadAdapters(backend_, files_, *checkpoint_, all, fp32, names_);
  }
  if (ane)
    ane_ = AneBlock::create(backend_, shape_, *checkpoint_, std::span(sources_).subspan(first),
                            std::span(adapters_).subspan(adapters_.empty() ? 0 : refinerSources_.size() + first),
                            share);
}

void Denoiser::refine(const metal::MetalBuffer &residual, const metal::MetalBuffer &angles) const {
  refineText(backend_, readers_, checkpoint_, refinerSources_, adapters_, shape_, residual, angles);
}

Denoiser::Precision Denoiser::precision() const {
  return {ane_ != nullptr, sources_.size(), int8Attentions(sources_), int8Projections(*checkpoint_, sources_)};
}

std::shared_ptr<BlockStack> Denoiser::stack() {
  if (!blocks_) blocks_ = std::make_shared<BlockStack>(backend_, readers_, checkpoint_, sources_);
  return blocks_;
}

ControlOrder Denoiser::orderOf(std::span<const Control> controls, const NetKind &kind) {
  std::vector<ControlOrder::Net> placed;
  for (const Control &control : controls) {
    if (!nets_.contains(control.net.get())) {
      ControlNet net{.sources = kind.sources(*control.net)};
      if (std::ranges::any_of(net.sources.begin() + std::min<ptrdiff_t>(kind.refiners, std::ssize(net.sources)),
                              net.sources.end(), &ProjectionSource::empty, &BlockSource::after))
        throw std::invalid_argument("a ControlNet has a block without the layer after it, which would add nothing");
      BlockShape shape = shape_;
      chooseArithmetic(*control.net, net.sources, shape);
      net.first = stack()->include(control.net, net.sources);
      // Blocks that run both have a workspace for what any of them attends in.
      if (shape.int8Attention > shape_.int8Attention || shape.bf16Attention > shape_.bf16Attention) {
        shape_.int8Attention |= shape.int8Attention;
        shape_.bf16Attention |= shape.bf16Attention;
        block_.reset();
      }
      if (ane_ && kind.shared && AneBlock::takes(*control.net, net.sources))
        ane_->takePlain();
      nets_.emplace(control.net.get(), std::move(net));
    }
    ControlOrder::Net &net = placed.emplace_back(ControlOrder::Net{netOf(control).first});
    for (uint32_t block = 0; block < kind.refiners; ++block) net.after.push_back(block);
    for (const uint32_t block : control.after) net.after.push_back(kind.refiners + block);
    if (net.after.size() > netOf(control).sources.size())
      throw std::invalid_argument("a ControlNet has fewer blocks than places are named for");
  }
  return {blocks(), placed};
}

void Denoiser::forget(const model::SafetensorsCheckpoint &net) {
  nets_.erase(&net);
  if (blocks_) blocks_->exclude(net);
  if (ane_) ane_->giveBack();  // which may hold some of its weights
}

std::shared_ptr<const Block> Denoiser::blockOf(uint32_t rows, const std::optional<VideoRows> &video) {
  std::shared_ptr<const Block> block = video ? nullptr : block_.lock();
  if (block && blockRows_ >= rows) return block;
  block = std::make_shared<const Block>(backend_, shape_, rows, adapterValues(adapters_), 1, ane_.get(), video);
  if (!video) {
    block_ = block;
    blockRows_ = rows;
  }
  return block;
}

void Denoiser::run(const std::function<void()> &write, const BlockStack::Encode &encode,
                   const BlockStack::Finished &finished, bool again, const Shared &shared,
                   const BlockStack::Part &part) {
  const std::shared_ptr<BlockStack> blocks = stack();
  if (ane_) {
    ane_->shareOut(shared.rows, shared.keys);
    ane_->run(*blocks, write, encode, finished, again, shared.times, shared.alike, part);
  } else {
    write();
    blocks->run(encode, finished, again, part);
  }
}

BlockStack::Part Denoiser::among(const List &list, const BlockStack::Part &part, uint32_t rows) {
  if (part.first >= part.end || part.end > list.count)
    throw std::invalid_argument(std::format("there are no blocks {} to {} of {}", part.first, part.end, list.count));
  if (rows != list.rows)
    throw std::invalid_argument(std::format("these blocks run over {} rows, not {}", list.rows, rows));
  return {list.first + part.first, list.first + part.end};
}

void Denoiser::embed(const AffineMap &layer, std::span<const float> values, uint32_t rows, float *to) {
  if (values.size() != rows * layer.inputs())
    throw std::invalid_argument(std::format("{} rows of {} values each are {} values, not {}", rows, layer.inputs(),
                                            rows * layer.inputs(), values.size()));
  layer.apply(values.data(), rows, to);
}

void Denoiser::keepShares() {
  if (ane_) ane_->keepShares();
}

Latent Denoiser::denoise(const Request &request, const metal::MetalBuffer &text, std::span<const Given> given,
                         const Progress &progress, const Take &take) {
  // However it ends, what only its steps need goes.
  struct Rest final {
    Denoiser &denoiser;
    ~Rest() {
      denoiser.giveBack(std::numeric_limits<uint64_t>::max());
      denoiser.expect({});
    }
  } const rest{*this};
  const LatentSize size = outputSize(request);
  const std::unique_ptr<Held> held = hold(sequenceOf(request, text, given));
  std::vector<float> sigmas;
  for (const Step &step : request.steps) sigmas.push_back(step.sigma);
  expect(sigmas);

  const auto total = static_cast<uint32_t>(request.steps.size()) * blocks();
  uint32_t done = 0;
  size_t left = request.steps.size();
  progress(Stage::Denoise, done, total);
  const auto velocity = [&](const Latent &latent, const Step &step) {
    const auto finished = [&, before = done](uint32_t place, double) {
      progress(Stage::Denoise, done = std::max(done, before + place + 1), total);
    };
    return latentOf(held->velocity(rowsOf(latent), step, finished, --left > 0), size);
  };
  Latent made = sample(request, size, channels(), velocity, !take ? take : [&](std::vector<float> latent) {
    toCodec(latent);
    take(std::move(latent));
  }, patch());
  keepShares();
  toCodec(made.video);
  return made;
}

void Denoiser::prepare(uint32_t rows) {
  if (ane_) ane_->prepare(rows);
}

void Denoiser::requireMemory(const Request &request) const {
  const uint64_t needed = backend_.memoryStats().allocatedBytes + workingBytes(request),
                 limit = backend_.capabilities().recommendedMaxWorkingSetBytes;
  if (needed > limit)
    throw std::invalid_argument(std::format("this takes {:.1f} GB of memory, and the GPU may use {:.1f} GB: "
                                            "make it smaller or shorter, or give it fewer references",
                                            double(needed) / 1e9, double(limit) / 1e9));
}

} // namespace splash::diffusion
