#include "diffusion/MiniMaxDenoiser.hpp"

#include "ParallelFor.hpp"
#include "diffusion/MiniMaxSequence.hpp"
#include "diffusion/StoredWeights.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <array>
#include <format>
#include <map>
#include <stdexcept>
#include <string>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;
using model::SafetensorsCheckpoint;

// A ControlNet's blocks, and what a video to go by goes through before them.
const std::string kControlBlocks = "control_blocks.", kControlIn = "control_proj_in",
                  kControlBefore = "control_blocks.0.before_proj";
// Its values a row, of patches as the video's: its latent, which places to keep, and
// the latent of a video that they are of.
constexpr size_t kControlValues = 4 * (2 * kLatentChannels + 1);

BlockSource blockSource(const SafetensorsCheckpoint &checkpoint, const std::string &block) {
  const auto whole = [&](const char *name) { return ProjectionSource{wholeModule(checkpoint, block + name)}; };
  return {.attentionNorm = block + "norm1.weight",
          .feedForwardNorm = block + "norm2.weight",
          .queryNorm = block + "attn.q_norm.weight",
          .keyNorm = block + "attn.k_norm.weight",
          .heads = whole("attn.qkv_proj"),
          .attention = whole("attn.out_proj"),
          .gate = whole("mlp.fc1"),
          .feedForward = whole("mlp.fc2"),
          .after = wholeIfThere(checkpoint, block + "after_proj")};
}

// The blocks named `prefix`0., `prefix`1. and so on.
std::vector<BlockSource> blockSources(const SafetensorsCheckpoint &checkpoint, const std::string &prefix) {
  std::vector<BlockSource> sources;
  while (checkpoint.find(prefix + std::to_string(sources.size()) + ".norm1.weight"))
    sources.push_back(blockSource(checkpoint, prefix + std::to_string(sources.size()) + "."));
  if (sources.empty()) throw std::invalid_argument("the denoiser's checkpoint holds no " + prefix + "0");
  return sources;
}

BlockShape blockShape(const SafetensorsCheckpoint &checkpoint) {
  const auto rows = [&](const char *tensor) { return static_cast<uint32_t>(checkpoint.require(tensor).shape.at(0)); };
  const uint32_t headSize = rows("blocks.0.attn.q_norm.weight"),
                 heads = rows("blocks.0.attn.qkv_proj.weight") / 3 / headSize;
  return {.hidden = rows("blocks.0.norm1.weight"),
          .feedForward = rows("blocks.0.mlp.fc1.weight") / 2,
          .queryHeads = heads,
          .keyHeads = heads,
          .headSize = headSize,
          .rotary = 2 * 3 * rows("rope.inv_freq")};
}

// What a step weighs a stream's output heads by.
const std::vector<float> &headsOf(const Step &step, Stretch::Kind kind) {
  return kind == Stretch::Kind::Audio && !step.audioHeads.empty() ? step.audioHeads : step.heads;
}

// Calls body(the first, how many) for each run of rows of a class.
template <class Body> void forEachRun(std::span<const RowClass> rows, size_t rowClass, const Body &body) {
  for (auto run = std::ranges::find(rows, rowClass); run != rows.end();) {
    const auto end = std::find_if(run, rows.end(), [&](RowClass other) { return other != rowClass; });
    body(static_cast<size_t>(run - rows.begin()), static_cast<size_t>(end - run));
    run = std::find(end, rows.end(), rowClass);
  }
}

// The output's video, which ends a sequence of `rows` rows.
VideoRows videoOf(uint32_t rows, const LatentSize &size) {
  return {rows - MiniMaxSequence::videoRows(size), size.frames, size.height / 2, size.width / 2};
}

// That video, if its rows attend sparsely at a step.
std::optional<VideoRows> sparseVideo(const Request &request, uint32_t rows, const LatentSize &size) {
  const VideoRows video = videoOf(rows, size);
  const auto sparse = [&](const Step &step) { return SparseAttention::takes(rows, video, step.density); };
  return std::ranges::any_of(request.steps, sparse) ? std::optional(video) : std::nullopt;
}

} // namespace

MiniMaxDenoiser::MiniMaxDenoiser(metal::MetalBackend &backend, model::SsdReaders &readers,
                                 std::shared_ptr<const SafetensorsCheckpoint> checkpoint,
                                 std::span<const AdapterFile> adapters, const AskedArithmetic &asked, bool ane,
                                 const std::optional<AneShare> &share)
    : Denoiser(backend, readers, checkpoint, adapters, blockShape(*checkpoint), blockSources(*checkpoint, "blocks."),
               asked) {
  refinerSources_ = blockSources(*checkpoint_, "token_refiner.blocks.");
  const uint64_t hidden = shape_.hidden;
  // What adapters update besides the blocks. A vector that is moved keeps its
  // values where they are.
  std::map<std::string, Fp32Weights> fp32;
  const auto map = [&](const std::string &module, uint64_t outputs, uint64_t inputs) {
    AffineMap loaded = loadMap(*checkpoint_, module, outputs, inputs);
    fp32[module] = {loaded.weights, loaded.bias};
    return loaded;
  };
  video_ = {map("video_patch_proj", hidden, kMiniMaxVideoRowValues), map("final_layer.video_out", 0, hidden)};
  if (checkpoint_->find("audio_patch_proj.weight"))
    audio_ = {map("audio_patch_proj", hidden, kSoundValues), map("final_layer.audio_out", 0, hidden)};
  frequencies_ = loadTensor(*checkpoint_, "rope.inv_freq", {0}).values;
  curve_ = loadTensor(*checkpoint_, "adaln_t_table", {0, kMiniMaxTimeCoordinates}).values;
  outputNorm_ = loadTensor(*checkpoint_, "final_layer.norm.weight", {hidden}).values;
  fp32["final_layer.norm"] = {outputNorm_, {}};
  outputModulation_ = map("final_layer.adaln_proj.linear", 2 * hidden, kMiniMaxTimeCoordinates);
  for (size_t b = 0; b < sources_.size(); ++b)
    modulations_.push_back(map("blocks." + std::to_string(b) + ".adaln_proj.linear",
                               3 * DIFFUSION_MODULATION_ROWS * hidden, kMiniMaxTimeCoordinates));
  finish(fp32, ane, share);
}

uint32_t MiniMaxDenoiser::channels() const { return kLatentChannels; }

LatentSize MiniMaxDenoiser::outputSize(const Request &request) const {
  return {latentFrames(request.frames), request.height / 16, request.width / 16,
          audio_.in.bias.empty() ? 0 : audioFrames(request.frames)};
}

size_t MiniMaxDenoiser::sparseSteps(const Request &request) const {
  const uint32_t rows = rowCount(request);
  const VideoRows video = videoOf(rows, outputSize(request));
  return static_cast<size_t>(std::ranges::count_if(
      request.steps, [&](const Step &step) { return SparseAttention::takes(rows, video, step.density); }));
}

uint32_t MiniMaxDenoiser::rowCount(const Request &request) const {
  const auto rowsOf = [](const LatentSize &size) {
    return uint64_t{MiniMaxSequence::videoRows(size)} + MiniMaxSequence::audioRows(size);
  };
  const LatentSize output = outputSize(request), keyframe{1, output.height, output.width};
  uint64_t rows = request.tokens.size() + request.keyframes.size() * rowsOf(keyframe) + rowsOf(output);
  for (const Request::Reference &reference : request.references) rows += rowsOf(latentSize(reference));
  return static_cast<uint32_t>(rows);
}

uint64_t MiniMaxDenoiser::workingBytes(const Request &request) const {
  const uint32_t rows = rowCount(request);
  return stepBytes(rows, sparseVideo(request, rows, outputSize(request)));
}

Sequence MiniMaxDenoiser::sequenceOf(const Request &request, const MetalBuffer &text,
                                     std::span<const Given> given) const {
  MiniMaxSequence sequence(request.tokens, given, outputSize(request));
  std::span<const float> states = floats(text);
  const size_t width = states.size() / request.tokens.size();
  auto stretch = sequence.stretches.begin();
  for (; stretch->of == Stretch::Of::Text; ++stretch) {
    stretch->values = states.first(stretch->rows * width);
    states = states.subspan(stretch->values.size());
  }
  for (const Given &each : given) {
    MiniMaxRows rows = miniMaxGivenRows(each, request.seed);
    if (!rows.audio.empty()) sequence.give(*stretch++, std::move(rows.audio));
    if (!rows.video.empty()) sequence.give(*stretch++, std::move(rows.video));
  }
  sequence.video = sparseVideo(request, static_cast<uint32_t>(sequence.positions.size()), outputSize(request));
  return sequence;
}

std::vector<float> MiniMaxDenoiser::rowsOf(const Latent &latent) const {
  MiniMaxRows rows = miniMaxRows(latent);
  rows.audio.insert(rows.audio.end(), rows.video.begin(), rows.video.end());
  return std::move(rows.audio);
}

Latent MiniMaxDenoiser::latentOf(std::span<const float> rows, const LatentSize &size) const {
  const std::span<const float> audio = rows.first(size_t{MiniMaxSequence::audioRows(size)} * kSoundValues),
                               video = rows.subspan(audio.size());
  return miniMaxLatent({{video.begin(), video.end()}, {audio.begin(), audio.end()}}, size);
}

std::vector<float> MiniMaxDenoiser::refined(std::span<const float> states, uint32_t rows) const {
  const size_t hidden = shape_.hidden;
  std::vector<float> normalized(rows * hidden);
  const MetalBuffer text =
      backend_.allocateBuffer(normalized.size() * sizeof(float), metal::BufferStorage::Shared, "text rows");
  const std::span<float> residual = floats(text);
  loadMap(*checkpoint_, "condition_proj", hidden, states.size() / rows).apply(states.data(), rows, residual.data());
  refine(text);
  const std::vector<float> norm = loadTensor(*checkpoint_, "token_refiner.final_norm.weight", {hidden}).values;
  for (size_t r = 0; r < rows; ++r) {
    const float *row = &residual[r * hidden];
    float *const to = &normalized[r * hidden];
    const float scale = normalizer(row, hidden, shape_.epsilon);
    vDSP_vsmul(norm.data(), 1, &scale, to, 1, hidden);
    vDSP_vmul(to, 1, row, 1, to, 1, hidden);
  }
  return normalized;
}

const MiniMaxDenoiser::Stream &MiniMaxDenoiser::streamOf(Stretch::Kind kind) const {
  if (kind == Stretch::Kind::Audio && audio_.in.bias.empty())
    throw std::invalid_argument("this denoiser makes no sound");
  return kind == Stretch::Kind::Audio ? audio_ : video_;
}

class MiniMaxDenoiser::HeldVideo final : public Held {
public:
  HeldVideo(MiniMaxDenoiser &denoiser, const Sequence &sequence);
  std::vector<float> velocity(std::span<const float> values, const Step &step, const BlockStack::Finished &finished,
                              bool again) override;
  void blocks(const std::string &list, const BlockStack::Part &part, const Residual &residual, const Step &step,
              const BlockStack::Finished &finished) override;
  uint32_t turns() const override { return order_.blocks(); }

private:
  // A ControlNet's rows beside the sequence's: the video's go by what it is given,
  // other pictures and videos by nothing, and text and sound by themselves. It adds
  // nothing to a sound.
  struct Branch final {
    ControlRows visual;                    // all rows, of which the video's go by what it is given
    AffineMap audio{};                     // of a sound's row
    std::vector<float> text{};             // the text's rows as they start
    std::vector<AffineMap> modulations{};  // a block's
    MetalBuffer classes{};                 // class 0: a row that gets what it adds, as no sound's does
  };
  void addBranch(const Control &control);
  // Writes the rows of a stretch that a branch starts from, once those of the
  // sequence, `own`, are there. `values`: what these were made of.
  void start(Branch &branch, const Stretch &stretch, std::span<const float> values, std::span<const float> own) const;
  // Runs blocks over the residual that `write` fills, and gives the classes of its
  // rows at the step.
  std::vector<MiniMaxClass> run(const Step &step, const std::function<void()> &write,
                                const BlockStack::Finished &finished, bool again, const BlockStack::Part &part = {});
  [[nodiscard]] std::span<RowClass> rowClasses() const {
    return {static_cast<RowClass *>(rows_.classes.contents()), rows_.rows};
  }
  // Refuses the values of an output, and what a step says of its rows and heads, if
  // they are not of this sequence and denoiser.
  void require(std::span<const float> values, const Step &step) const;

  MiniMaxDenoiser &of_;
  // Without its places. Its values start every step alike: the text's rows as they
  // enter the blocks, and what is given as it came, far less than its rows take.
  Sequence sequence_;
  BlockRows rows_;
  std::array<MetalBuffer, 2> tables_;  // the modulation of the block that runs, and of the next
  std::shared_ptr<const Block> block_;
  std::vector<Branch> branches_;
  ControlOrder order_;
};

std::unique_ptr<Denoiser::Held> MiniMaxDenoiser::hold(const Sequence &sequence) {
  return std::make_unique<HeldVideo>(*this, sequence);
}

MiniMaxDenoiser::HeldVideo::HeldVideo(MiniMaxDenoiser &denoiser, const Sequence &sequence)
    : of_(denoiser), sequence_{.stretches = sequence.stretches, .video = sequence.video} {
  using enum Stretch::Of;
  const auto count = static_cast<uint32_t>(sequence.positions.size());
  const size_t hidden = of_.shape_.hidden, textWidth = inputsOf(*of_.checkpoint_, "condition_proj");
  std::vector<float> states;
  for (const Stretch &stretch : sequence.stretches) {
    if (stretch.of == Filler) throw std::invalid_argument("MiniMax-H3 has no rows that fill others up");
    const size_t width = stretch.of == Text ? textWidth : of_.streamOf(stretch.kind).in.inputs();
    if (stretch.of != Output && stretch.values.size() != stretch.rows * width)
      throw std::invalid_argument(std::format("{} rows of {} values each are given {}", stretch.rows, width,
                                              stretch.values.size()));
    if (stretch.of == Text) states.insert(states.end(), stretch.values.begin(), stretch.values.end());
  }
  uint32_t pictureRows = 0;
  for (const Stretch &stretch : sequence.stretches)
    if (stretch.of == Output && stretch.kind == Stretch::Kind::Visual) pictureRows += stretch.rows;
  const std::span<const Control> controls = sequence.controls;
  for (const Control &control : controls) requireRows(control, pictureRows, kControlValues);
  order_ = of_.orderOf(controls, {.sources = [](const SafetensorsCheckpoint &net) {
    return blockSources(net, kControlBlocks);
  }});
  of_.prepare(count);
  of_.stack()->makeRoom(of_.runBytes(count, sequence.video) + controls.size() * of_.residualBytes(count));

  std::span<const float> text;
  if (!states.empty()) text = sequence_.made.emplace_back(of_.refined(states, sequence.rows(Text)));
  // The refiner's blocks are gone by now.
  of_.stack()->readAhead(order_.all().order);
  for (Stretch &stretch : sequence_.stretches) {
    if (stretch.of == Text) {
      stretch.values = text.first(stretch.rows * hidden);
      text = text.subspan(stretch.values.size());
    } else if (stretch.of == Given) {
      sequence_.give(stretch, {stretch.values.begin(), stretch.values.end()});
    }
  }

  rows_ = placedRows(of_.backend_, of_.shape_, sequence.positions,
                     {of_.frequencies_, of_.frequencies_, of_.frequencies_});
  block_ = of_.blockOf(count, sequence.video);
  for (const Control &control : controls) addBranch(control);
}

void MiniMaxDenoiser::HeldVideo::addBranch(const Control &control) {
  using enum Stretch::Of;
  const size_t hidden = of_.shape_.hidden;
  const AffineMap before = loadMap(*control.net, kControlBefore, hidden, hidden),
                  in = before.after(loadMap(*control.net, kControlIn, hidden, kControlValues));
  Branch &branch = branches_.emplace_back(controlRows(of_.backend_, control, in, rows_, 2));
  if (!of_.audio_.in.bias.empty()) branch.audio = before.after(of_.audio_.in);
  for (size_t block = 0; block < control.after.size(); ++block)
    branch.modulations.push_back(loadMap(*control.net, kControlBlocks + std::to_string(block) + ".adaln_proj.linear",
                                         3 * DIFFUSION_MODULATION_ROWS * hidden, kMiniMaxTimeCoordinates));
  branch.classes =
      of_.backend_.allocateBuffer(rows_.classes.sizeBytes(), metal::BufferStorage::Shared, "row classes");
  auto *classes = static_cast<RowClass *>(branch.classes.contents());
  for (const Stretch &stretch : sequence_.stretches) {
    classes = std::fill_n(classes, stretch.rows, stretch.kind == Stretch::Kind::Audio ? 1 : 0);
    if (stretch.of != Text) continue;
    const size_t at = branch.text.size();
    branch.text.resize(at + stretch.values.size());
    startBeside(before, stretch.values, stretch.values, std::span(branch.text).subspan(at));
  }
}

void MiniMaxDenoiser::HeldVideo::start(Branch &branch, const Stretch &stretch, std::span<const float> values,
                                       std::span<const float> own) const {
  using enum Stretch::Of;
  const ControlRows &visual = branch.visual;
  const std::span<float> to = floats(visual.rows.residual)
                                  .subspan(static_cast<size_t>(own.data() - floats(rows_.residual).data()), own.size());
  if (stretch.of == Text) {
    size_t before = 0;
    for (const Stretch &each : sequence_.stretches) {
      if (&each == &stretch) break;
      if (each.of == Text) before += each.values.size();
    }
    std::ranges::copy(std::span(branch.text).subspan(before, to.size()), to.begin());
  } else if (stretch.kind == Stretch::Kind::Audio) {
    startBeside(branch.audio, values, own, to);
  } else if (stretch.of == Output) {
    visual.start(own, to);
  } else {
    startBeside(visual.in.bias, own, to);
  }
}

void MiniMaxDenoiser::HeldVideo::require(std::span<const float> values, const Step &step) const {
  size_t expected = 0;
  for (const Stretch &stretch : sequence_.stretches) {
    if (stretch.of != Stretch::Of::Output) continue;
    const Stream &stream = of_.streamOf(stretch.kind);
    const size_t width = stream.in.inputs();
    if (headsOf(step, stretch.kind).size() * width != stream.out.outputs())
      throw std::invalid_argument(std::format("a step weighs each of the denoiser's {} output heads",
                                              stream.out.outputs() / width));
    expected += stretch.rows * width;
  }
  if (values.size() != expected)
    throw std::invalid_argument(std::format("the output's rows have {} values, not {}", expected, values.size()));
  if (const uint32_t rows = sequence_.rows(Stretch::Of::Output); !step.levels.empty() && step.levels.size() != rows)
    throw std::invalid_argument(std::format("the output has {} rows, not {} noise levels", rows, step.levels.size()));
}

std::vector<MiniMaxClass> MiniMaxDenoiser::HeldVideo::run(const Step &step, const std::function<void()> &write,
                                                          const BlockStack::Finished &finished, bool again,
                                                          const BlockStack::Part &part) {
  const size_t hidden = of_.shape_.hidden, tableValues = DIFFUSION_MODULATION_ROWS * hidden;  // of a class
  const std::optional<VideoRows> &video = sequence_.video;
  const bool sparse = video && SparseAttention::takes(rows_.rows, *video, step.density);
  rows_.density = sparse ? step.density : 1.0f;
  // With fewer keys a block takes another time, and another share is the best.
  const uint32_t keys = sparse ? SparseAttention::keys(rows_.rows, *video, step.density) : rows_.rows;
  const std::vector<MiniMaxClass> classes = miniMaxClasses(sequence_.stretches, step, rowClasses());
  for (MetalBuffer &table : tables_)
    if (const uint64_t bytes = classes.size() * tableValues * sizeof(uint16_t); table.sizeBytes() < bytes)
      table = of_.backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, "block modulation");
  const auto encode = [&](metal::CommandGraph &graph, uint32_t place, const BlockWeights &weights) {
    const ControlOrder::Turn &turn = order_.at(place);
    const AffineMap &modulation =
        turn.own() ? of_.modulations_[turn.block] : branches_[turn.net].modulations[turn.block];
    const MetalBuffer &table = tables_[place % tables_.size()];
    const std::span<uint16_t> tables(static_cast<uint16_t *>(table.contents()), classes.size() * tableValues);
    parallelFor(classes.size(), [&](size_t each, unsigned) {
      writeMiniMaxModulation(modulation, of_.curve_, classes[each], tables.subspan(each * tableValues, tableValues));
    });
    if (turn.own())
      return block_->add(graph, weights, table, rows_,
                         of_.updatesOf(turn.block));
    // Its rows attend all others at every step.
    const Branch &branch = branches_[turn.net];
    branch.visual.add(graph, *block_, weights, table, branch.visual.rows, rows_.residual, branch.classes);
  };
  of_.run(write, encode, finished, again,
          {.rows = rows_.rows, .keys = keys, .times = [&](uint32_t place) { return order_.at(place).own(); }}, part);
  return classes;
}

std::vector<float> MiniMaxDenoiser::HeldVideo::velocity(std::span<const float> values, const Step &step,
                                                        const BlockStack::Finished &finished, bool again) {
  using enum Stretch::Of;
  require(values, step);
  const size_t hidden = of_.shape_.hidden;
  const std::span<float> residual = floats(rows_.residual);
  const auto write = [&] {
    std::span<const float> output = values;
    float *to = residual.data();
    for (const Stretch &stretch : sequence_.stretches) {
      std::span<const float> from = stretch.values;
      if (stretch.of == Text) {
        std::ranges::copy(stretch.values, to);
      } else {
        const AffineMap &in = of_.streamOf(stretch.kind).in;
        if (stretch.of == Output) {
          from = output.first(stretch.rows * in.inputs());
          output = output.subspan(from.size());
        }
        embed(in, from, stretch.rows, to);
      }
      for (Branch &branch : branches_) start(branch, stretch, from, {to, stretch.rows * hidden});
      to += stretch.rows * hidden;
    }
  };
  const std::vector<MiniMaxClass> classes = run(step, write, finished, again, order_.all());

  std::vector<float> velocity(values.size());
  float *to = velocity.data();
  size_t row = 0;
  for (const Stretch &stretch : sequence_.stretches) {
    if (stretch.of == Output) {
      const Stream &stream = of_.streamOf(stretch.kind);
      const std::span<const RowClass> own = rowClasses().subspan(row, stretch.rows);
      for (size_t each = 0; each < classes.size(); ++each) {
        std::optional<AffineMap> map;
        forEachRun(own, each, [&](size_t first, size_t rows) {
          if (!map)
            map = miniMaxOutputMap({of_.outputNorm_, of_.outputModulation_, stream.out}, of_.curve_,
                                   classes[each].sigma, headsOf(step, stretch.kind));
          map->applyNormalized(&residual[(row + first) * hidden], rows, of_.shape_.epsilon, false,
                               to + first * map->outputs());
        });
      }
      to += stretch.rows * stream.in.inputs();
    }
    row += stretch.rows;
  }
  return velocity;
}

void MiniMaxDenoiser::HeldVideo::blocks(const std::string &list, const BlockStack::Part &part,
                                        const Residual &residual, const Step &step,
                                        const BlockStack::Finished &finished) {
  const BlockStack::Part these = among({0, list == "blocks" ? of_.blocks() : 0, rows_.rows}, part, residual.rows);
  run(step, [&] { residual.read(0, floats(rows_.residual)); }, finished, true, these);
  residual.write(0, floats(rows_.residual));
}

} // namespace splash::diffusion
