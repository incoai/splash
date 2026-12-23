#include "diffusion/ZImageDenoiser.hpp"

#include "diffusion/LatentStatistics.hpp"
#include "diffusion/LevelModulation.hpp"
#include "diffusion/StoredWeights.hpp"
#include "diffusion/ZImageSequence.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;
using model::SafetensorsCheckpoint;

// The dimensions of a head that turn with a row's time, and with its height and
// its width each, and the base of their frequencies.
constexpr uint32_t kTimeDimensions = 32, kSideDimensions = 48;
constexpr double kRotaryBase = 256.0;
// Of the LayerNorm ahead of the output layer.
constexpr float kOutputEpsilon = 1e-6f;

// What the names of each kind of blocks begin with.
const std::string kPromptBlocks = "context_refiner.", kOutputBlocks = "noise_refiner.", kBlocks = "layers.";
// The layers around the blocks, each loaded where it is used, and that of each
// block that modulates it.
const std::string kOutputIn = "x_embedder", kPromptNorm = "cap_embedder.0", kPromptIn = "cap_embedder.1",
                  kTimeIn = "t_embedder.mlp.0", kTimeOut = "t_embedder.mlp.2", kOutput = "final_layer.linear",
                  kOutputScale = "final_layer.adaLN_modulation.1", kModulation = "adaLN_modulation.0";

// A ControlNet's blocks beside the denoiser's that refine the output and beside the
// others, and what a picture to go by goes through before the first.
const std::string kControlOutputBlocks = "control_noise_refiner.", kControlBlocks = "control_layers.",
                  kControlIn = "control_all_x_embedder.2-1", kControlBefore = "before_proj",
                  kControlAfter = "after_proj";

std::string blockName(const std::string &kind, size_t block) { return kind + std::to_string(block) + "."; }

// The blocks of some kinds, one kind after another.
std::vector<BlockSource> blockSources(const SafetensorsCheckpoint &checkpoint,
                                      std::initializer_list<std::string> kinds) {
  std::vector<BlockSource> sources;
  for (const std::string &kind : kinds)
    for (size_t index = 0; checkpoint.find(blockName(kind, index) + "attention_norm1.weight"); ++index) {
      const std::string block = blockName(kind, index), attention = block + "attention.", mlp = block + "feed_forward.";
      const auto whole = [&](const std::string &module) { return wholeModule(checkpoint, module); };
      const auto has = [&](const std::string &module) { return checkpoint.find(module + ".weight") != nullptr; };
      // A ControlNet's file has diffusers' names for the attention.
      const bool joined = has(attention + "qkv");
      const ProjectionSource heads =
          joined ? ProjectionSource{whole(attention + "qkv")}
                 : ProjectionSource{whole(attention + "to_q"), whole(attention + "to_k"), whole(attention + "to_v")};
      sources.push_back({.attentionNorm = block + "attention_norm1.weight",
                         .feedForwardNorm = block + "ffn_norm1.weight",
                         .queryNorm = attention + (joined ? "q_norm.weight" : "norm_q.weight"),
                         .keyNorm = attention + (joined ? "k_norm.weight" : "norm_k.weight"),
                         .heads = heads,
                         .attention = {whole(attention + (joined ? "out" : "to_out.0"))},
                         .gate = {whole(mlp + "w1"), whole(mlp + "w3")},
                         .feedForward = {whole(mlp + "w2")},
                         .attentionUpdateNorm = block + "attention_norm2.weight",
                         .feedForwardUpdateNorm = block + "ffn_norm2.weight",
                         // That of the first refiner is a part of what the rows start from.
                         .before = kind == kControlBlocks ? wholeIfThere(checkpoint, block + kControlBefore)
                                                          : ProjectionSource{},
                         .after = wholeIfThere(checkpoint, block + kControlAfter)});
    }
  return sources;
}

BlockShape blockShape(const SafetensorsCheckpoint &checkpoint) {
  const auto rows = [&](const char *tensor) { return static_cast<uint32_t>(checkpoint.require(tensor).shape.at(0)); };
  const uint32_t headSize = rows("layers.0.attention.q_norm.weight"),
                 heads = rows("layers.0.attention.qkv.weight") / 3 / headSize;
  return {.hidden = rows("layers.0.attention_norm1.weight"),
          .feedForward = rows("layers.0.feed_forward.w1.weight"),
          .queryHeads = heads,
          .keyHeads = heads,
          .headSize = headSize,
          .rotary = kTimeDimensions + 2 * kSideDimensions,
          .neighbours = true,
          .updateNorms = true};
}

// Makes each row the one that a tensor holds for it.
void fill(std::span<float> rows, const SafetensorsCheckpoint &checkpoint, const std::string &tensor, size_t hidden) {
  const std::vector<float> row = loadTensor(checkpoint, tensor, {1, hidden}).values;
  for (size_t at = 0; at < rows.size(); at += hidden) std::ranges::copy(row, rows.begin() + at);
}

} // namespace

ZImageDenoiser::ZImageDenoiser(metal::MetalBackend &backend, model::SsdReaders &readers,
                               std::shared_ptr<const SafetensorsCheckpoint> checkpoint,
                               std::span<const AdapterFile> adapters, const AskedArithmetic &asked, bool ane,
                               const std::optional<AneShare> &share)
    : Denoiser(backend, readers, checkpoint, adapters, blockShape(*checkpoint),
               blockSources(*checkpoint, {kOutputBlocks, kBlocks}), asked),
      refiners_(static_cast<uint32_t>(blockSources(*checkpoint_, {kOutputBlocks}).size())) {
  refinerSources_ = blockSources(*checkpoint_, {kPromptBlocks});
  std::map<std::string, Fp32Weights> layers;
  if (!adapters.empty()) {
    for (const std::string &layer : {kOutputIn, kPromptNorm, kPromptIn, kTimeIn, kTimeOut, kOutput, kOutputScale})
      layers[layer];
    // Diffusers has the layers of the output by the size of a patch, 2 x 2 places
    // of 1 frame.
    names_["all_x_embedder.2-1"] = wholeModule(*checkpoint_, kOutputIn);
    names_["all_final_layer.2-1.linear"] = wholeModule(*checkpoint_, kOutput);
    names_["all_final_layer.2-1.adaLN_modulation.1"] = wholeModule(*checkpoint_, kOutputScale);
    for (size_t block = 0; block < sources_.size(); ++block) layers[modulationOf(block)];
    // It holds as three modules what the checkpoint joins, and has other names for
    // the attention's output and its norms.
    const uint32_t outputs = shape_.queryHeads * shape_.headSize;
    for (const std::vector<BlockSource> *blocks : {&refinerSources_, &sources_})
      for (const BlockSource &block : *blocks) {
        const std::string &heads = block.heads.front().module, attention = heads.substr(0, heads.rfind('.') + 1);
        names_[attention + "to_q"] = {heads, 0, outputs};
        names_[attention + "to_k"] = {heads, outputs, outputs};
        names_[attention + "to_v"] = {heads, 2 * outputs, outputs};
        names_[attention + "to_out.0"] = block.attention.front();
        names_[attention + "norm_q"] = wholeModule(*checkpoint_, attention + "q_norm");
        names_[attention + "norm_k"] = wholeModule(*checkpoint_, attention + "k_norm");
      }
  }
  finish(layers, ane, share, refiners_);
}

std::string ZImageDenoiser::modulationOf(size_t block) const {
  return (block < refiners_ ? blockName(kOutputBlocks, block) : blockName(kBlocks, block - refiners_)) + kModulation;
}

uint64_t ZImageDenoiser::workingBytes(const Request &request) const {
  const LatentSize size = pictureSize(request);
  const uint32_t promptRows = ZImageSequence::filled(static_cast<uint32_t>(request.tokens.size()) - request.unread),
                 rows = promptRows + ZImageSequence::filled(size.height * size.width);
  return stepBytes(rows) + residualBytes(promptRows) +
         request.steps.size() * blockTableBytes(shape_.hidden, sources_.size());
}

uint32_t ZImageDenoiser::channels() const { return kFlux1LatentChannels; }
uint32_t ZImageDenoiser::patch() const { return kFlux1LatentPatch; }

Sequence ZImageDenoiser::sequenceOf(const Request &request, const MetalBuffer &text,
                                    std::span<const Given> given) const {
  if (!given.empty()) throw std::invalid_argument("Z-Image makes a picture of a prompt alone");
  ZImageSequence sequence(static_cast<uint32_t>(request.tokens.size()) - request.unread, pictureSize(request));
  const std::span<const float> states = floats(text);
  sequence.stretches.front().values = states.subspan(states.size() / request.tokens.size() * request.unread);
  return sequence;
}

std::vector<float> ZImageDenoiser::rowsOf(const Latent &latent) const { return zImageRows(latent.video); }

Latent ZImageDenoiser::latentOf(std::span<const float> rows, const LatentSize &size) const {
  return {size, zImageLatent(rows), {}};
}

MetalBuffer ZImageDenoiser::refinedPrompt(std::span<const Stretch> prompt, uint32_t rows,
                                          const MetalBuffer &angles) const {
  const size_t hidden = shape_.hidden;
  const MetalBuffer refined =
      backend_.allocateBuffer(rows * hidden * sizeof(float), metal::BufferStorage::Shared, "prompt rows");
  std::optional<AffineMap> embedding;
  std::span<float> to = floats(refined);
  for (const Stretch &stretch : prompt) {
    const std::span<float> made = to.first(stretch.rows * hidden);
    to = to.subspan(made.size());
    if (stretch.of == Stretch::Of::Filler) {
      fill(made, *checkpoint_, stretch.filler, hidden);
      continue;
    }
    const size_t width = stretch.values.size() / stretch.rows;
    if (!embedding) {
      embedding = load(kPromptIn, hidden, width);
      // The weights of the states' norm go to the columns of the layer after it.
      std::vector<float> norm = loadTensor(*checkpoint_, kPromptNorm + ".weight", {width}).values;
      updateModules(files_, *checkpoint_, {{kPromptNorm, {norm, {}}}});
      for (size_t i = 0; i < embedding->weights.size(); ++i) embedding->weights[i] *= norm[i % width];
    }
    embedding->applyNormalized(stretch.values.data(), stretch.rows, shape_.epsilon, false, made.data());
  }
  refine(refined, angles);
  return refined;
}

std::vector<std::vector<float>> ZImageDenoiser::loadTimes(std::span<const float> sigmas) const {
  const AffineMap first = load(kTimeIn, 0, kZImageWaves), second = load(kTimeOut, 0, first.outputs());
  std::vector<std::vector<float>> times;
  for (const float sigma : sigmas) times.push_back(zImageTime(first, second, sigma));
  return times;
}

std::vector<ZImageDenoiser::Level> ZImageDenoiser::loadLevels(std::span<const float> sigmas) const {
  const uint64_t hidden = shape_.hidden;
  std::vector<std::vector<float>> times = loadTimes(sigmas);
  const size_t known = times.front().size();
  std::vector<BlockTables> tables = blockTables(
      backend_, hidden, sources_.size(), [&](size_t block) { return load(modulationOf(block), 4 * hidden, known); },
      times);
  const AffineMap output = load(kOutput, kFlux1LatentChannels, hidden), outputScale = load(kOutputScale, hidden, known);
  std::vector<Level> levels;
  for (size_t level = 0; level < times.size(); ++level) {
    silu(times[level]);  // for the output layer alone
    levels.push_back({std::move(tables[level]), levelOutputMap(output, outputScale, times[level])});
  }
  return levels;
}

Levels<BlockTables> &ZImageDenoiser::netLevels(const std::shared_ptr<const SafetensorsCheckpoint> &net,
                                              std::span<const BlockSource> blocks) {
  const auto at = netLevels_.find(net.get());
  if (at != netLevels_.end()) return at->second;
  std::vector<std::string> modules;
  for (const BlockSource &block : blocks) {
    const std::string &norm = block.attentionNorm;
    modules.push_back(norm.substr(0, norm.find('.', norm.find('.') + 1) + 1) + kModulation);
  }
  const auto make = [this, net, modules](std::span<const float> sigmas) {
    const std::vector<std::vector<float>> times = loadTimes(sigmas);
    const auto map = [&](size_t block) {
      return loadMap(*net, modules[block], 4 * shape_.hidden, times.front().size());
    };
    return blockTables(backend_, shape_.hidden, modules.size(), map, times);
  };
  return netLevels_.try_emplace(net.get(), make).first->second;
}

void ZImageDenoiser::forget(const SafetensorsCheckpoint &net) {
  netLevels_.erase(&net);
  Denoiser::forget(net);
}

class ZImageDenoiser::HeldPicture final : public Held {
public:
  HeldPicture(ZImageDenoiser &denoiser, const Sequence &sequence);
  std::vector<float> velocity(std::span<const float> values, const Step &step, const BlockStack::Finished &finished,
                              bool again) override;
  void blocks(const std::string &list, const BlockStack::Part &part, const Residual &residual, const Step &step,
              const BlockStack::Finished &finished) override;
  uint32_t turns() const override { return order_.blocks(); }

private:
  // A ControlNet's rows beside those of the output, without what fills these up: they
  // run beside the refiners, and then, with what these make of the output, beside the
  // other blocks.
  struct Branch final {
    ControlRows refined;
    bool besideRefiners = false;  // whether these start from the output's rows too
    Levels<BlockTables> *levels = nullptr;
    BlockRows rows;
  };
  // Runs blocks over the residual that `write` fills.
  void run(const Step &step, const std::function<void()> &write, const BlockStack::Finished &finished, bool again,
           const BlockStack::Part &part = {});

  ZImageDenoiser &of_;
  BlockRows rows_, outputRows_;  // of the whole sequence, and from the output's first on
  uint32_t output_ = 0;          // the output's own
  MetalBuffer prompt_;           // the residual that the rows before the output start from
  std::vector<float> after_;     // and those after it
  AffineMap embed_;
  std::shared_ptr<const Block> block_;
  std::vector<Branch> branches_;
  MetalBuffer whole_;  // the gates of a ControlNet's layer that adds all
  ControlOrder order_;
};

std::unique_ptr<Denoiser::Held> ZImageDenoiser::hold(const Sequence &sequence) {
  return std::make_unique<HeldPicture>(*this, sequence);
}

ZImageDenoiser::HeldPicture::HeldPicture(ZImageDenoiser &denoiser, const Sequence &sequence) : of_(denoiser) {
  using enum Stretch::Of;
  const std::span<const Stretch> stretches = sequence.stretches;
  const auto output = std::ranges::find(stretches, Output, &Stretch::of);
  const std::span<const Stretch> prompt(stretches.begin(), output);
  if (output == stretches.end() || std::ranges::none_of(prompt, [](const Stretch &each) { return each.of == Text; }) ||
      std::ranges::any_of(prompt, [](const Stretch &each) { return each.of != Text && each.of != Filler; }) ||
      std::ranges::any_of(output + 1, stretches.end(), [](const Stretch &each) { return each.of != Filler; }) ||
      std::ranges::any_of(stretches, [](const Stretch &each) { return each.most < 1.0f; }))
    throw std::invalid_argument("Z-Image makes a picture of a prompt alone");
  const auto count = static_cast<uint32_t>(sequence.positions.size());
  const uint32_t promptRows = sequence.before(Output);
  const size_t hidden = of_.shape_.hidden;
  const std::span<const Control> controls = sequence.controls;
  // The first version's go by a picture alone, and later ones by a mask and what is around it too.
  for (const Control &control : controls) requireRows(control, output->rows, control.values.size() / output->rows);
  const auto sources = [&](const SafetensorsCheckpoint &net) {
    if (blockSources(net, {kControlOutputBlocks}).size() != of_.refiners_)
      throw std::invalid_argument("a ControlNet has other refiners than Z-Image");
    return blockSources(net, {kControlOutputBlocks, kControlBlocks});
  };
  // Which run over the output's rows alone, and those that are shared out over all.
  order_ = of_.orderOf(controls, {.sources = sources, .refiners = of_.refiners_, .shared = false});
  of_.prepare(count);
  of_.stack()->makeRoom(of_.runBytes(count) + of_.residualBytes(promptRows) +
                        controls.size() * of_.residualBytes(2 * output->rows));

  const std::vector<float> times = axisFrequencies(kTimeDimensions, kRotaryBase),
                           sides = axisFrequencies(kSideDimensions, kRotaryBase);
  rows_ = placedRows(of_.backend_, of_.shape_, sequence.positions, {times, sides, sides});
  // Rows [first, end) of what the rows hold.
  const auto part = [&](const MetalBuffer &buffer, uint32_t first, uint32_t end) {
    const uint64_t rowBytes = buffer.sizeBytes() / count;
    return of_.backend_.view(buffer, first * rowBytes, (end - first) * rowBytes);
  };
  outputRows_ = {count - promptRows, part(rows_.residual, promptRows, count), part(rows_.classes, promptRows, count),
                 part(rows_.angles, promptRows, count)};
  output_ = output->rows;
  prompt_ = of_.refinedPrompt(prompt, promptRows, part(rows_.angles, 0, promptRows));
  // The prompt's blocks are gone by now.
  of_.stack()->readAhead(order_.all().order);
  after_.resize((outputRows_.rows - output_) * hidden);
  std::span<float> to = after_;
  for (const Stretch &filler : std::span(output + 1, stretches.end())) {
    fill(to.first(filler.rows * hidden), *of_.checkpoint_, filler.filler, hidden);
    to = to.subspan(filler.rows * hidden);
  }
  embed_ = of_.load(kOutputIn, hidden, kFlux1LatentChannels);
  block_ = of_.blockOf(count);
  if (!controls.empty()) whole_ = plainModulation(of_.backend_, of_.shape_.hidden);
  for (const Control &control : controls) {
    AffineMap in = loadMap(*control.net, kControlIn, hidden, control.values.size() / output_);
    const std::string before = blockName(kControlOutputBlocks, 0) + kControlBefore;
    const bool besideRefiners = control.net->find(before + ".weight") != nullptr;
    if (besideRefiners) in = loadMap(*control.net, before, hidden, hidden).after(in);
    const BlockRows own{output_, {}, outputRows_.classes, outputRows_.angles};
    Branch &branch = branches_.emplace_back(controlRows(of_.backend_, control, std::move(in), own), besideRefiners,
                                            &of_.netLevels(control.net, of_.netOf(control).sources), own);
    branch.rows.residual = of_.backend_.allocateBuffer(output_ * hidden * sizeof(float), metal::BufferStorage::Shared,
                                                       "ControlNet rows");
  }
}

void ZImageDenoiser::HeldPicture::run(const Step &step, const std::function<void()> &write,
                                      const BlockStack::Finished &finished, bool again,
                                      const BlockStack::Part &part) {
  const Level &level = of_.levels_.at(step);
  // Whenever a ControlNet comes, it makes all that the denoiser has at once.
  const std::vector<float> sigmas = of_.levels_.sigmas();
  std::vector<const BlockTables *> tables;
  for (const Branch &branch : branches_) {
    branch.levels->expect(sigmas);
    tables.push_back(&branch.levels->at(step));
  }
  const auto encode = [&](metal::CommandGraph &graph, uint32_t place, const BlockWeights &weights) {
    const ControlOrder::Turn &turn = order_.at(place);
    const uint32_t index = turn.block;
    const bool refines = index < of_.refiners_;
    if (turn.own()) {
      // The refined output is what the ControlNets' other blocks start from.
      const ops::RowRegion rows{.stride = of_.shape_.hidden, .element = ops::FloatOutput::Float32};
      if (index == of_.refiners_)
        for (const Branch &branch : branches_)
          ops::RowCopy::add(graph, outputRows_.residual, rows, branch.rows.residual, rows, output_, of_.shape_.hidden);
      block_->add(graph, weights, level.modulation[index], refines ? outputRows_ : rows_,
                  of_.updatesOf(index));
      return;
    }
    const Branch &branch = branches_[turn.net];
    const BlockRows &rows = refines ? branch.refined.rows : branch.rows;
    if (weights.before)
      block_->addLayer(graph, weights.before, branch.refined.rows.residual, rows.residual, {whole_, rows.classes, 0},
                       output_);
    branch.refined.add(graph, *block_, weights, (*tables[turn.net])[index], rows, outputRows_.residual);
  };
  const auto times = [&](uint32_t place) {
    const ControlOrder::Turn &turn = order_.at(place);
    return turn.own() && turn.block >= of_.refiners_;
  };
  of_.run(write, encode, finished, again, {.rows = rows_.rows, .keys = rows_.rows, .times = times}, part);
}

std::vector<float> ZImageDenoiser::HeldPicture::velocity(std::span<const float> values, const Step &step,
                                                         const BlockStack::Finished &finished, bool again) {
  const std::span<float> output = floats(outputRows_.residual);
  const auto write = [&] {
    std::ranges::copy(floats(prompt_), floats(rows_.residual).begin());
    embed(embed_, values, output_, output.data());
    std::ranges::copy(after_, output.end() - static_cast<ptrdiff_t>(after_.size()));
    for (const Branch &branch : branches_) {
      const ControlRows &refined = branch.refined;
      const std::span<float> to = floats(refined.rows.residual);
      if (branch.besideRefiners) refined.start(output, to);
      else refined.in.apply(refined.values.data(), output_, to.data());
    }
  };
  run(step, write, finished, again, order_.all());
  std::vector<float> velocity(values.size());
  of_.levels_.at(step).output.applyNormalized(output.data(), output_, kOutputEpsilon, true, velocity.data());
  return velocity;
}

void ZImageDenoiser::HeldPicture::blocks(const std::string &list, const BlockStack::Part &part,
                                         const Residual &residual, const Step &step,
                                         const BlockStack::Finished &finished) {
  const bool refines = list + "." == kOutputBlocks;
  const BlockRows &rows = refines ? outputRows_ : rows_;
  const List blocks{refines ? 0 : of_.refiners_,
                    refines                ? of_.refiners_
                    : list + "." == kBlocks ? of_.blocks() - of_.refiners_
                                            : 0,
                    rows.rows};
  const BlockStack::Part run = among(blocks, part, residual.rows);
  this->run(step, [&] { residual.read(0, floats(rows.residual)); }, finished, true, run);
  residual.write(0, floats(rows.residual));
}

} // namespace splash::diffusion
