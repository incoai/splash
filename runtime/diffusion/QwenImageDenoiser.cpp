#include "diffusion/QwenImageDenoiser.hpp"

#include "diffusion/LatentStatistics.hpp"
#include "diffusion/LevelModulation.hpp"
#include "diffusion/QwenImageSequence.hpp"
#include "diffusion/StoredWeights.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;
using model::SafetensorsCheckpoint;

// The dimensions of a head that turn with a row's time, and with its height and
// its width each, and the base of their frequencies.
constexpr uint32_t kTimeDimensions = 16, kSideDimensions = 56;
constexpr double kRotaryBase = 1e4;

const std::string kBlocks = "transformer_blocks.";
std::string blockName(size_t block, const std::string &kind = kBlocks) { return kind + std::to_string(block) + "."; }
// A ControlNet's, and what a picture to go by goes through before them.
const std::string kControlBlocks = "control_blocks.", kControlIn = "control_img_in",
                  kControlBefore = "control_blocks.0.before_proj";
// Its values a row: the picture's, which rows to keep, and those of a picture that they are of.
constexpr size_t kControlValues = 2 * kRgbaLatentChannels + 1;

std::vector<BlockSource> blockSources(const SafetensorsCheckpoint &checkpoint, const std::string &kind = kBlocks) {
  std::vector<BlockSource> sources;
  while (checkpoint.find(blockName(sources.size(), kind) + "attn.norm_q.weight")) {
    const std::string block = blockName(sources.size(), kind), attention = block + "attn.", mlp = block + "img_mlp.";
    const auto whole = [&](const std::string &module) { return wholeModule(checkpoint, module); };
    // Some files join the two halves of it.
    const ProjectionSource gate = checkpoint.find(mlp + "gate_up.weight")
                                      ? ProjectionSource{whole(mlp + "gate_up")}
                                      : ProjectionSource{whole(mlp + "gate_layer"), whole(mlp + "proj")};
    sources.push_back({.attentionNorm = {},
                       .feedForwardNorm = {},
                       .queryNorm = attention + "norm_q.weight",
                       .keyNorm = attention + "norm_k.weight",
                       .heads = {whole(attention + "to_q"), whole(attention + "to_k"), whole(attention + "to_v")},
                       .attention = {whole(attention + "to_out.0")},
                       .gate = gate,
                       .feedForward = {whole(mlp + "out")},
                       .after = wholeIfThere(checkpoint, block + "after_proj")});
  }
  return sources;
}

BlockShape blockShape(const SafetensorsCheckpoint &checkpoint) {
  const auto rows = [&](const std::string &tensor) {
    return static_cast<uint32_t>(checkpoint.require(tensor).shape.at(0));
  };
  const uint32_t headSize = rows(blockName(0) + "attn.norm_q.weight"),
                 heads = rows(blockName(0) + "attn.to_q.weight") / headSize;
  return {.hidden = rows("img_in.weight"),
          .feedForward = static_cast<uint32_t>(inputsOf(checkpoint, blockName(0) + "img_mlp.out")),
          .queryHeads = heads,
          .keyHeads = heads,
          .headSize = headSize,
          .rotary = kTimeDimensions + 2 * kSideDimensions,
          .neighbours = true,
          .centered = true,
          .epsilon = 1e-6f};
}

// The layers around the blocks, each loaded where it is used.
const std::string kTime = "time_text_embed.timestep_embedder.", kImageIn = "img_in", kTextNorm = "txt_in.text_norm",
                  kTextIn = "txt_in.in_layer", kTextOut = "txt_in.out_layer", kTimeIn = kTime + "linear_1",
                  kTimeOut = kTime + "linear_2", kModulation = "modulation.1", kOutput = "proj_out",
                  kOutputScale = "norm_out.linear";

// Writes text's rows in the blocks' width: the text encoder's states, `width`
// values each, normalized, projected and, after a GELU, projected again.
class TextLayers final {
public:
  TextLayers(const SafetensorsCheckpoint &checkpoint, std::span<const AdapterFile> adapters, uint64_t width,
             const BlockShape &shape)
      : in_(loadLayer(checkpoint, adapters, kTextIn, shape.hidden, width)),
        out_(loadLayer(checkpoint, adapters, kTextOut, shape.hidden, shape.hidden)), epsilon_(shape.epsilon) {
    // The norm's weights, stored less one, go to the columns of the first layer.
    std::vector<float> norm = loadTensor(checkpoint, kTextNorm + ".weight", {width}).values;
    updateModules(adapters, checkpoint, {{kTextNorm, {norm, {}}}});
    for (size_t i = 0; i < in_.weights.size(); ++i) in_.weights[i] *= 1.0f + norm[i % width];
  }
  void write(const float *states, size_t count, float *rows) const {
    std::vector<float> hidden(count * in_.outputs());
    in_.applyNormalized(states, count, epsilon_, false, hidden.data());
    gelu(hidden);
    out_.apply(hidden.data(), count, rows);
  }

private:
  AffineMap in_, out_;
  float epsilon_;
};

MetalBuffer allocate(metal::MetalBackend &backend, uint64_t bytes, const char *label) {
  return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
}

BlockRows rowsAt(metal::MetalBackend &backend, const BlockShape &shape, std::span<const Position> positions) {
  const std::vector<float> times = axisFrequencies(kTimeDimensions, kRotaryBase),
                           sides = axisFrequencies(kSideDimensions, kRotaryBase);
  return placedRows(backend, shape, positions, {times, sides, sides});
}

} // namespace

QwenImageDenoiser::QwenImageDenoiser(metal::MetalBackend &backend, model::SsdReaders &readers,
                                     std::shared_ptr<const SafetensorsCheckpoint> checkpoint,
                                     std::span<const AdapterFile> adapters, const AskedArithmetic &asked,
                                     bool ane, const std::optional<AneShare> &share)
    : Denoiser(backend, readers, checkpoint, adapters, blockShape(*checkpoint), blockSources(*checkpoint), asked) {
  std::map<std::string, Fp32Weights> layers;
  if (!adapters.empty()) {
    // Diffusers holds as two modules what the checkpoint joins.
    for (size_t block = 0; block < sources_.size(); ++block) {
      const std::string mlp = blockName(block) + "img_mlp.";
      names_[mlp + "gate_layer"] = {mlp + "gate_up", 0, shape_.feedForward};
      names_[mlp + "proj"] = {mlp + "gate_up", shape_.feedForward, shape_.feedForward};
    }
    for (const std::string &layer : {kImageIn, kTextNorm, kTextIn, kTextOut, kTimeIn, kTimeOut, kModulation, kOutput,
                                     kOutputScale})
      layers[layer];
  }
  finish(layers, ane, share);
}

uint64_t QwenImageDenoiser::keyBytes(std::span<const BlockSource> blocks, uint32_t promptRows) const {
  uint64_t bytes = 0;
  for (const BlockSource &block : blocks)
    bytes += KeyCodes::bytes(block.attentionArithmetic, shape_.keyHeads, promptRows);
  return bytes;
}

uint64_t QwenImageDenoiser::workingBytes(const Request &request) const {
  // A picture's tokens each stand for four of its rows.
  auto promptRows = static_cast<uint32_t>(request.tokens.size()) - request.unread;
  for (const Request::Reference &reference : request.references) {
    const uint32_t rows = QwenImageSequence::rows(latentSize(reference));
    promptRows += rows - rows / QwenImageSequence::kTokenRows;
  }
  return stepBytes(QwenImageSequence::rows(pictureSize(request))) + runBytes(promptRows) +
         keyBytes(sources_, promptRows);
}

uint32_t QwenImageDenoiser::channels() const { return kRgbaLatentChannels; }

Sequence QwenImageDenoiser::sequenceOf(const Request &request, const MetalBuffer &text,
                                       std::span<const Given> given) const {
  std::vector<LatentSize> pictures;
  for (const Given &each : given) pictures.push_back(each.latent.size);
  QwenImageSequence sequence(std::span(request.tokens).subspan(request.unread), pictures, pictureSize(request));
  const size_t width = floats(text).size() / request.tokens.size();
  std::span<const float> states = floats(text).subspan(request.unread * width);
  for (Stretch &stretch : sequence.stretches) {
    if (stretch.of == Stretch::Of::Output) break;
    const bool picture = stretch.of == Stretch::Of::Given;
    const size_t tokens = picture ? stretch.rows / QwenImageSequence::kTokenRows : stretch.rows;
    if (picture) sequence.give(stretch, placesOf(given[sequence.made.size()].latent.video, kRgbaLatentChannels));
    else stretch.values = states.first(tokens * width);
    states = states.subspan(tokens * width);
  }
  return sequence;
}

std::vector<float> QwenImageDenoiser::rowsOf(const Latent &latent) const {
  return placesOf(latent.video, kRgbaLatentChannels);
}

Latent QwenImageDenoiser::latentOf(std::span<const float> rows, const LatentSize &size) const {
  return {size, channelsOf(rows, kRgbaLatentChannels), {}};
}

void QwenImageDenoiser::expect(std::span<const float> sigmas) {
  if (sigmas.empty()) return levels_.expect({});
  std::vector<float> all{0.0f};  // the prompt's
  all.insert(all.end(), sigmas.begin(), sigmas.end());
  levels_.expect(all);
}

std::vector<QwenImageDenoiser::Level> QwenImageDenoiser::loadLevels(std::span<const float> sigmas) const {
  const uint64_t hidden = shape_.hidden, values = DIFFUSION_MODULATION_ROWS * hidden;
  const AffineMap first = load(kTimeIn, hidden, kQwenImageWaves), second = load(kTimeOut, hidden, hidden),
                  modulation = load(kModulation, 4 * hidden, hidden), outputScale = load(kOutputScale, hidden, hidden);
  AffineMap output = load(kOutput, kRgbaLatentChannels, hidden);
  // The model predicts noise - x0, the reverse of a velocity.
  for (std::vector<float> *negated : {&output.weights, &output.bias})
    std::ranges::transform(*negated, negated->begin(), std::negate());
  std::vector<Level> levels;
  for (const float sigma : sigmas) {
    const std::vector<float> at = qwenImageTime(first, second, sigma);
    levels.push_back({allocate(backend_, values * sizeof(uint16_t), "block modulation"),
                      levelOutputMap(output, outputScale, at)});
    writeLevelModulation(modulation, at, {static_cast<uint16_t *>(levels.back().modulation.contents()), values});
  }
  return levels;
}

class QwenImageDenoiser::HeldPicture final : public Held {
public:
  HeldPicture(QwenImageDenoiser &denoiser, const Sequence &sequence);
  std::vector<float> velocity(std::span<const float> values, const Step &step, const BlockStack::Finished &finished,
                              bool again) override;
  void blocks(const std::string &list, const BlockStack::Part &part, const Residual &residual, const Step &step,
              const BlockStack::Finished &finished) override;
  uint32_t turns() const override { return order_.blocks(); }

private:
  // The prompt's rows and what runs them, while blocks have to.
  struct Prompt final {
    BlockRows rows;
    Block block;
  };
  // A ControlNet's rows beside those of the prompt and of the output. The prompt's
  // are the same at every step too, and so are its keys.
  struct Branch final {
    ControlRows output;
    std::vector<float> promptIn;  // what the layers make of a row of it, which goes by nothing
    std::vector<KeyCodes> kept;
    BlockRows prompt{};
  };
  void addBranch(const Control &control);
  void placePrompt();
  // Runs blocks over the residual that `write` fills, the prompt's rows among it if
  // they are placed.
  void run(const Step &step, const std::function<void()> &write, const BlockStack::Finished &finished, bool again,
           const BlockStack::Part &part = {});

  QwenImageDenoiser &of_;
  std::vector<KeyCodes> kept_;  // the prompt's, of each block
  bool keeps_ = false;          // those of the prompt as it is held, once a step has run it
  std::vector<Position> promptPositions_;
  std::vector<uint32_t> ends_;   // of the keys that each row of the prompt attends
  std::vector<float> embedded_;  // the residual that the prompt's rows start from
  AffineMap embed_;
  std::optional<Prompt> prompt_;
  BlockRows rows_;
  std::shared_ptr<const Block> block_;
  std::vector<Branch> branches_;
  ControlOrder order_;
};

std::unique_ptr<Denoiser::Held> QwenImageDenoiser::hold(const Sequence &sequence) {
  return std::make_unique<HeldPicture>(*this, sequence);
}

QwenImageDenoiser::HeldPicture::HeldPicture(QwenImageDenoiser &denoiser, const Sequence &sequence) : of_(denoiser) {
  const auto output = std::ranges::find(sequence.stretches, Stretch::Of::Output, &Stretch::of);
  const std::span<const Stretch> prompt(sequence.stretches.begin(), output);
  if (prompt.empty() || output == sequence.stretches.end() || output + 1 != sequence.stretches.end() ||
      std::ranges::any_of(prompt, [](const Stretch &stretch) {
        return stretch.of == Stretch::Of::Filler || stretch.most > 0.0f;
      }))
    throw std::invalid_argument("Qwen-Image-2.1 makes one output after a prompt that is free of noise");
  const uint32_t promptRows = sequence.before(Stretch::Of::Output), outputRows = output->rows;
  const size_t hidden = of_.shape_.hidden;
  metal::MetalBackend &backend = of_.backend_;

  const std::span<const Control> controls = sequence.controls;
  for (const Control &control : controls) requireRows(control, outputRows, kControlValues);
  order_ = of_.orderOf(controls, {.sources = [](const SafetensorsCheckpoint &net) {
    return blockSources(net, kControlBlocks);
  }});
  of_.prepare(outputRows);
  // These come before the blocks, which stay in what memory is left: a byte
  // of the prompt's keys saves more time than one of a block.
  uint64_t bytes = of_.runBytes(outputRows) + of_.runBytes(promptRows) + of_.keyBytes(of_.sources_, promptRows);
  for (const Control &control : controls)
    bytes += of_.residualBytes(uint64_t{promptRows} + outputRows) +
             of_.keyBytes(std::span(of_.netOf(control).sources).first(control.after.size()), promptRows);
  of_.stack()->makeRoom(bytes);
  for (const BlockSource &block : of_.sources_)
    kept_.emplace_back(backend, block.attentionArithmetic, of_.shape_.keyHeads, promptRows);
  of_.stack()->readAhead(order_.all().order);

  const std::span<const Position> positions = sequence.positions;
  promptPositions_.assign(positions.begin(), positions.begin() + promptRows);
  ends_ = qwenImageEnds(prompt);
  embedded_.resize(promptRows * hidden);
  embed_ = of_.load(kImageIn, hidden, kRgbaLatentChannels);
  std::optional<TextLayers> text;
  float *to = embedded_.data();
  for (const Stretch &stretch : prompt) {
    if (stretch.of == Stretch::Of::Given) {
      embed(embed_, stretch.values, stretch.rows, to);
    } else {
      if (!text) text.emplace(*of_.checkpoint_, of_.files_, stretch.values.size() / stretch.rows, of_.shape_);
      text->write(stretch.values.data(), stretch.rows, to);
    }
    to += stretch.rows * hidden;
  }

  rows_ = rowsAt(backend, of_.shape_, positions.subspan(promptRows));
  block_ = of_.blockOf(outputRows);
  for (const Control &control : controls) addBranch(control);
  placePrompt();
}

void QwenImageDenoiser::HeldPicture::addBranch(const Control &control) {
  const size_t hidden = of_.shape_.hidden;
  const AffineMap before = loadMap(*control.net, kControlBefore, hidden, hidden),
                  in = before.after(loadMap(*control.net, kControlIn, hidden, kControlValues));
  Branch &branch = branches_.emplace_back(controlRows(of_.backend_, control, in, rows_), before.bias);
  for (size_t block = 0; block < control.after.size(); ++block)
    branch.kept.emplace_back(of_.backend_, of_.netOf(control).sources[block].attentionArithmetic, of_.shape_.keyHeads,
                             kept_.front().rows);
}

void QwenImageDenoiser::HeldPicture::placePrompt() {
  if (prompt_) return;
  const auto rows = static_cast<uint32_t>(ends_.size());
  metal::MetalBackend &backend = of_.backend_;
  prompt_.emplace(rowsAt(backend, of_.shape_, promptPositions_),
                  Block(backend, of_.shape_, rows, adapterValues(of_.adapters_)));
  prompt_->rows.ends = allocate(backend, rows * sizeof(uint32_t), "attention ends");
  std::ranges::copy(ends_, static_cast<uint32_t *>(prompt_->rows.ends.contents()));
  for (Branch &branch : branches_) {
    branch.prompt = prompt_->rows;
    branch.prompt.residual = allocate(backend, embedded_.size() * sizeof(float), "ControlNet rows");
  }
}

void QwenImageDenoiser::HeldPicture::run(const Step &step, const std::function<void()> &write,
                                         const BlockStack::Finished &finished, bool again,
                                         const BlockStack::Part &part) {
  const Level &promptLevel = of_.levels_.at(0.0f), &level = of_.levels_.at(step);
  const auto encode = [&](metal::CommandGraph &graph, uint32_t place, const BlockWeights &weights) {
    const ControlOrder::Turn &turn = order_.at(place);
    if (turn.own()) {
      const BlockAdapters *adapters = of_.updatesOf(turn.block);
      KeyCodes &kept = kept_[turn.block];
      if (prompt_)
        prompt_->block.add(graph, weights, promptLevel.modulation, prompt_->rows, adapters, {.kept = &kept});
      block_->add(graph, weights, level.modulation, rows_, adapters, {.before = &kept});
      return;
    }
    Branch &branch = branches_[turn.net];
    const ControlRows &output = branch.output;
    KeyCodes &kept = branch.kept[turn.block];
    if (prompt_)
      output.add(graph, prompt_->block, weights, promptLevel.modulation, branch.prompt, prompt_->rows.residual, {},
                 {.kept = &kept});
    output.add(graph, *block_, weights, level.modulation, output.rows, rows_.residual, {}, {.before = &kept});
  };
  of_.run(write, encode, finished, again,
          {.rows = rows_.rows,
           .keys = kept_.front().rows + rows_.rows,
           .times = [&](uint32_t place) { return order_.at(place).own(); },
           .alike = !prompt_},
          part);
}

std::vector<float> QwenImageDenoiser::HeldPicture::velocity(std::span<const float> values, const Step &step,
                                                            const BlockStack::Finished &finished, bool again) {
  if (!keeps_) placePrompt();
  const std::span<float> residual = floats(rows_.residual);
  const auto write = [&] {
    if (prompt_) std::ranges::copy(embedded_, floats(prompt_->rows.residual).begin());
    embed(embed_, values, rows_.rows, residual.data());
    for (const Branch &branch : branches_) {
      if (prompt_) startBeside(branch.promptIn, embedded_, floats(branch.prompt.residual));
      const ControlRows &output = branch.output;
      output.start(residual, floats(output.rows.residual));
    }
  };
  run(step, write, finished, again, order_.all());
  prompt_.reset();
  for (Branch &branch : branches_) branch.prompt = {};
  keeps_ = true;
  std::vector<float> velocity(values.size());
  of_.levels_.at(step).output.applyNormalized(residual.data(), rows_.rows, of_.shape_.epsilon, true,
                                                    velocity.data());
  return velocity;
}

// Whoever changes rows between blocks may change the prompt's too.
void QwenImageDenoiser::HeldPicture::blocks(const std::string &list, const BlockStack::Part &part,
                                            const Residual &residual, const Step &step,
                                            const BlockStack::Finished &finished) {
  const List all{0, list + "." == kBlocks ? of_.blocks() : 0, kept_.front().rows + rows_.rows};
  const BlockStack::Part run = among(all, part, residual.rows);
  keeps_ = false;
  placePrompt();
  const std::span<float> prompt = floats(prompt_->rows.residual), output = floats(rows_.residual);
  const auto write = [&] {
    residual.read(0, prompt);
    residual.read(prompt.size(), output);
  };
  this->run(step, write, finished, true, run);
  residual.write(0, prompt);
  residual.write(prompt.size(), output);
}

} // namespace splash::diffusion
