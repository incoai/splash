#include "diffusion/TextEncoder.hpp"

#include "Bfloat16.hpp"
#include "diffusion/StoredWeights.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/Vision.h"
#include "model/VisionLoader.hpp"
#include "model/WeightImages.hpp"
#include "ops/DenseLinear.hpp"
#include "ops/Normalization.hpp"
#include "ops/Vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

using metal::BufferStorage;
using metal::MetalBuffer;

constexpr uint32_t kHeadSize = 128;
constexpr uint32_t kFrequencies = kHeadSize / 2;
// The vision tower's block that the DeepStack merger of each of the first
// layers follows.
constexpr std::array<uint32_t, TextEncoder::kGains> kMergerBlocks{8, 16, 24};
constexpr uint32_t kTowerBlocks = ops::visionLayout(ops::VisionTower::Qwen, 0).depth;

std::string layerName(size_t layer) { return "model.layers." + std::to_string(layer) + "."; }
// What the names of the vision tower's tensors begin with. MiniMax-H3's
// checkpoint holds the tower beside the model, Qwen-Image's within it.
std::string towerName(const model::SafetensorsCheckpoint &checkpoint) {
  return checkpoint.find("visual.patch_embed.proj.weight") ? "visual." : "model.visual.";
}
// Qwen3's rotary base, or Qwen3-VL's.
double rotaryBase(const model::SafetensorsCheckpoint &checkpoint) {
  return checkpoint.names(towerName(checkpoint)).empty() ? 1e6 : 5e6;
}

BlockShape blockShape(const model::SafetensorsCheckpoint &checkpoint) {
  const auto side = [&](const std::string &tensor, size_t axis) {
    return static_cast<uint32_t>(checkpoint.require(tensor).shape.at(axis));
  };
  const std::string layer = layerName(0);
  return {.hidden = side(layer + "input_layernorm.weight", 0),
          .feedForward = side(layer + "mlp.gate_proj.weight", 0),
          .queryHeads = side(layer + "self_attn.q_proj.weight", 0) / kHeadSize,
          .keyHeads = side(layer + "self_attn.k_proj.weight", 0) / kHeadSize,
          .headSize = kHeadSize,
          .rotary = kHeadSize,
          .epsilon = 1e-6f,
          .bf16Rows = true};
}

// The layers that the checkpoint holds.
std::vector<BlockSource> layerSources(const model::SafetensorsCheckpoint &checkpoint) {
  const auto whole = [&](const std::string &module) { return wholeModule(checkpoint, module); };
  std::vector<BlockSource> sources;
  while (checkpoint.find(layerName(sources.size()) + "input_layernorm.weight")) {
    const std::string layer = layerName(sources.size()), attention = layer + "self_attn.", mlp = layer + "mlp.";
    sources.push_back({.attentionNorm = layer + "input_layernorm.weight",
                       .feedForwardNorm = layer + "post_attention_layernorm.weight",
                       .queryNorm = attention + "q_norm.weight",
                       .keyNorm = attention + "k_norm.weight",
                       .heads = {whole(attention + "q_proj"), whole(attention + "k_proj"), whole(attention + "v_proj")},
                       .attention = {whole(attention + "o_proj")},
                       .gate = {whole(mlp + "gate_proj"), whole(mlp + "up_proj")},
                       .feedForward = {whole(mlp + "down_proj")}});
  }
  return sources;
}

// A picture and its tokens in the prompt: from `first` on, one a merged patch
// of its grid, row by row.
struct PlacedPicture final {
  const Picture &picture;
  uint32_t first = 0;
  ops::ImageGrid grid;
  [[nodiscard]] uint32_t tokens() const noexcept { return grid.mergedTokens(); }
};

// The patches of a picture, which must be whole tokens of 32 x 32 pixels.
ops::ImageGrid gridOf(const Picture &picture) {
  constexpr uint32_t patch = ops::kImagePatchPixels;
  const ops::ImageGrid grid{.height = picture.height / patch, .width = picture.width / patch, .frames = picture.frames};
  if (picture.height % patch || picture.width % patch || !grid.valid() ||
      picture.pixels.size() != grid.pixelBytes(patch))
    throw std::invalid_argument("a picture of " + std::to_string(picture.width) + " x " +
                                std::to_string(picture.height) + " pixels does not hold those of whole tokens of 32 x 32");
  return grid;
}

std::vector<PlacedPicture> placePictures(std::span<const uint32_t> tokens, std::span<const Picture> pictures) {
  const auto isPicture = [](uint32_t token) { return token == kPictureToken; };
  std::vector<PlacedPicture> placed;
  auto end = tokens.begin();
  for (const Picture &picture : pictures) {
    const auto begin = std::find_if(end, tokens.end(), isPicture);
    end = std::find_if_not(begin, tokens.end(), isPicture);
    const ops::ImageGrid grid = gridOf(picture);
    if (grid.mergedTokens() != end - begin)
      throw std::invalid_argument("a picture of " + std::to_string(picture.width) + " x " +
                                  std::to_string(picture.height) + " pixels does not fill its " +
                                  std::to_string(end - begin) + " tokens of 32 x 32");
    placed.push_back({picture, static_cast<uint32_t>(begin - tokens.begin()), grid});
  }
  if (std::any_of(end, tokens.end(), isPicture))
    throw std::invalid_argument("the prompt has tokens of more pictures than came with it");
  return placed;
}

// The places of a prompt's tokens. Text moves on in time, rows and columns
// alike. A picture's tokens stay at one time and count its rows and columns from
// there, and the text after it moves on from its longer side.
std::vector<Position> positionsOf(size_t tokens, std::span<const PlacedPicture> pictures) {
  std::vector<Position> positions;
  uint32_t next = 0;
  const auto text = [&](size_t end) {
    for (; positions.size() < end; ++next) positions.push_back({double(next), double(next), double(next)});
  };
  for (const PlacedPicture &picture : pictures) {
    text(picture.first);
    const uint32_t rows = picture.grid.height / 2, columns = picture.grid.width / 2;
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t column = 0; column < columns; ++column)
        positions.push_back({double(next), double(next + row), double(next + column)});
    next += std::max(rows, columns);
  }
  text(tokens);
  return positions;
}

// The rows of a text at their places, each attending itself and those before it,
// their residual still to be written.
BlockRows textRows(metal::MetalBackend &backend, const BlockShape &shape, std::span<const Position> positions,
                   double base) {
  const uint64_t count = positions.size();
  BlockRows rows = blockRows(backend, shape, count);
  rows.ends = backend.allocateBuffer(count * sizeof(uint32_t), BufferStorage::Shared, "text ends");
  auto *const ends = static_cast<uint32_t *>(rows.ends.contents());
  std::iota(ends, ends + count, 1u);
  // As writeInterleavedRotary, but in fp64, by which each seed has the picture it has.
  std::array<double, kFrequencies> frequencies;
  for (uint32_t i = 0; i < kFrequencies; ++i) frequencies[i] = std::pow(base, -double(i) / kFrequencies);
  float *cosines = floats(rows.angles).data();
  for (const Position &position : positions) {
    const std::array places{position.time, position.height, position.width};
    for (uint32_t i = 0; i < kFrequencies; ++i) {
      const double angle = places[interleavedAxis(i)] * frequencies[i];
      cosines[i] = static_cast<float>(std::cos(angle));
      cosines[kFrequencies + i] = static_cast<float>(std::sin(angle));
    }
    cosines += kHeadSize;
  }
  return rows;
}

// A DeepStack merger: a LayerNorm over the hidden states of a merged patch,
// `up` with its GELU and `down`.
struct Merger final {
  ops::LayerNormWeights norm;
  ops::DenseWeights up, down;
};

Merger loadMerger(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint, size_t index,
                  const ops::VisionLayout &layout) {
  const std::string merger = towerName(checkpoint) + "deepstack_merger_list." + std::to_string(index) + ".";
  const auto load = [&](const std::string &name) { return loadBf16(backend, checkpoint, merger + name); };
  Merger result{{load("norm.weight"), load("norm.bias")},
                {load("linear_fc1.weight"), load("linear_fc1.bias")},
                {load("linear_fc2.weight"), load("linear_fc2.bias")}};
  const uint32_t merged = layout.mergedHiddenSize;
  ops::Normalization::requireLayer(result.norm, merged, merger + "norm");
  ops::DenseLinear::requireWeights(result.up, merged, merged, merger + "linear_fc1");
  ops::DenseLinear::requireWeights(result.down, layout.outputHiddenSize, merged, merger + "linear_fc2");
  return result;
}

// DeepStack's mergers, whose rows the first layers add to a picture's tokens. A
// merger's `up` runs with the tower and its `down` with a layer.
class DeepStack final {
public:
  DeepStack(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
            const ops::VisionLayout &layout)
      : layout_(layout), dense_(backend.capabilities()) {
    for (size_t index = 0; index < mergers_.size(); ++index)
      mergers_[index] = loadMerger(backend, checkpoint, index, layout_);
  }
  // Merger `index`'s bf16 rows of the tower's hidden ones, by way of `normalized`.
  void addUp(metal::CommandGraph &graph, size_t index, const MetalBuffer &hidden, const MetalBuffer &normalized,
             const MetalBuffer &merged, uint32_t tokens) const {
    const uint32_t width = layout_.mergedHiddenSize;
    ops::Normalization::addLayer(graph, hidden, mergers_[index].norm, normalized, width, tokens,
                                 static_cast<float>(SPLASH_VISION_NORM_EPSILON));
    dense_.add(graph, mergers_[index].up, width, width, normalized, merged, tokens, ops::DenseEpilogue::GeluErf);
  }
  // Adds what they come to to the tokens' fp32 states.
  void addDown(metal::CommandGraph &graph, size_t index, const MetalBuffer &merged, const MetalBuffer &states,
               uint32_t tokens) const {
    dense_.add(graph, mergers_[index].down, layout_.outputHiddenSize, layout_.mergedHiddenSize, merged, states, tokens,
               ops::DenseEpilogue::Residual);
  }

private:
  ops::VisionLayout layout_;
  ops::DenseLinear dense_;
  std::array<Merger, TextEncoder::kGains> mergers_;
};

} // namespace

// The vision tower in memory, Qwen3.5's with DeepStack's mergers.
class PictureTower final {
public:
  PictureTower(metal::MetalBackend &backend, const std::shared_ptr<const model::SafetensorsCheckpoint> &checkpoint,
               uint32_t hidden)
      : backend_(backend), layout_(ops::visionLayout(ops::VisionTower::Qwen, hidden)),
        mergers_(std::make_shared<const DeepStack>(backend, *checkpoint, layout_)), images_(backend, {}),
        weights_(model::loadVisionTowerWeights(backend, images_, model::VisionLoader(checkpoint, layout_))) {}

  // Takes memory for pictures of up to so many patches, unless it has it.
  void hold(uint64_t patches) {
    if (vision_ && vision_->maximumPatches() >= patches) return;
    vision_.reset();
    vision_.emplace(backend_, weights_.tensors, static_cast<uint32_t>(patches));
  }

  // Writes the rows of a picture's tokens to `states`, fp32 [token][hidden], and
  // returns each merger's. `finished` hears of each of the tower's blocks.
  using Merged = std::array<MetalBuffer, TextEncoder::kGains>;
  Merged see(const PlacedPicture &placed, const MetalBuffer &states, const std::function<void()> &finished) const {
    const std::vector<uint8_t> &rgb = placed.picture.pixels;
    const uint32_t count = placed.tokens();
    const MetalBuffer pixels = backend_.allocateBuffer(rgb.size(), BufferStorage::Shared, "picture pixels"),
                      embeddings = backend_.allocateBuffer(uint64_t{count} * layout_.outputHiddenSize * 2,
                                                           BufferStorage::Shared, "picture embeddings");
    std::memcpy(pixels.contents(), rgb.data(), rgb.size());
    const auto allocate = [&] {
      return backend_.allocateBuffer(uint64_t{ops::DenseLinear::paddedRows(count)} * layout_.mergedHiddenSize * 2,
                                     BufferStorage::Private, "picture merger");
    };
    const MetalBuffer normalized = allocate();
    Merged merged;
    // Each block is a command of its own, so that a request can stop between
    // two: all of them take 14 s on a picture of 2048 x 3648.
    metal::CommandGraph graph;
    const auto submit = [&] {
      static_cast<void>(backend_.submitCommandAsync(std::exchange(graph, {}).command()).wait());
    };
    vision_->encode(graph, placed.grid, pixels, embeddings, [&](uint32_t block, const MetalBuffer &hidden) {
      const size_t index = std::ranges::find(kMergerBlocks, block) - kMergerBlocks.begin();
      if (index < merged.size()) mergers_->addUp(graph, index, hidden, normalized, merged[index] = allocate(), count);
      submit();
      finished();
    });
    submit();
    const auto *from = static_cast<const uint16_t *>(embeddings.contents());
    std::ranges::transform(std::span(from, uint64_t{count} * layout_.outputHiddenSize),
                           static_cast<float *>(states.contents()), widenBfloat16);
    return merged;
  }

  // They are needed longer than the tower where the layers run next.
  [[nodiscard]] const std::shared_ptr<const DeepStack> &mergers() const noexcept { return mergers_; }

private:
  metal::MetalBackend &backend_;
  ops::VisionLayout layout_;
  std::shared_ptr<const DeepStack> mergers_;
  model::WeightImages images_;
  model::VisionTowerWeights weights_;
  std::optional<ops::Vision> vision_;  // of weights_
};

namespace {

// What the tower makes of a prompt's pictures: their tokens' rows, which it writes
// into `states`, and what these gain after each of the first layers.
class PictureStates final {
public:
  PictureStates(metal::MetalBackend &backend, PictureTower &tower, std::span<const PlacedPicture> pictures,
                const MetalBuffer &states, uint64_t hidden, const std::function<void()> &finished)
      : mergers_(tower.mergers()) {
    uint64_t patches = 0;
    for (const PlacedPicture &picture : pictures) patches = std::max(patches, picture.grid.patches());
    tower.hold(patches);
    for (const PlacedPicture &picture : pictures) {
      const uint64_t rowBytes = hidden * sizeof(float);
      const MetalBuffer own = backend.view(states, picture.first * rowBytes, picture.tokens() * rowBytes);
      rows_.push_back({picture.tokens(), own, tower.see(picture, own, finished)});
    }
  }

  // Adds what the pictures' tokens gain after layer `layer` to their states.
  void add(metal::CommandGraph &graph, uint32_t layer) const {
    if (layer >= TextEncoder::kGains) return;
    for (const Rows &rows : rows_) mergers_->addDown(graph, layer, rows.merged[layer], rows.states, rows.count);
  }

private:
  struct Rows final {
    uint32_t count = 0;
    MetalBuffer states;  // the picture's
    PictureTower::Merged merged;
  };
  std::shared_ptr<const DeepStack> mergers_;
  std::vector<Rows> rows_;
};

} // namespace

TextEncoder::TextEncoder(metal::MetalBackend &backend, model::SsdReaders &readers,
                         std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint)
    : backend_(&backend), readers_(&readers), checkpoint_(std::move(checkpoint)), shape_(blockShape(*checkpoint_)),
      sources_(layerSources(*checkpoint_)), modulation_(plainModulation(backend, shape_.hidden)) {}

std::vector<std::string> TextEncoder::updatable() const {
  std::vector<std::string> modules;
  for (const BlockSource &layer : sources_)
    for (const BlockProjection &projection : kBlockProjections)
      for (const OutputRange &outputs : layer.*projection.source) modules.push_back(outputs.module);
  return modules;
}

std::vector<BlockAdapters> TextEncoder::updatesBy(std::span<const AdapterFile> files) const {
  if (files.empty()) return {};
  return loadAdapters(*backend_, files, *checkpoint_, sources_, {}, {}, shape_.bf16Rows);
}

// Each prompt reads the same layers, which stay in no memory of ours: from the file
// cache they come seven times as fast as from the drive, for the next generation's
// process too, and macOS drops them where memory is short.
void TextEncoder::chooseReads() const {
  const auto host = model::sampleFileCache();
  checkpoint_->setReads(host && model::fileCacheHolds(*host, checkpoint_->bytes()) ? model::WeightReads::Cached
                                                                                   : model::WeightReads::Uncached);
}

std::vector<uint32_t> TextEncoder::taken(std::span<const uint32_t> layers) const {
  if (layers.empty()) return {TextEncoder::layers()};
  if (std::ranges::adjacent_find(layers, std::greater_equal{}) != layers.end() || layers.back() > sources_.size())
    throw std::invalid_argument("the states of a text are those after some of " + std::to_string(sources_.size()) +
                                " layers, in ascending order");
  return {layers.begin(), layers.end()};
}

BlockStack &TextEncoder::stackOf(uint32_t layers) {
  if (!stack_ || stack_->blocks() != layers) {
    stack_.reset();
    stack_ = std::make_unique<BlockStack>(*backend_, *readers_, checkpoint_,
                                          std::vector(sources_.begin(), sources_.begin() + layers));
  }
  return *stack_;
}

MetalBuffer TextEncoder::encode(std::span<const uint32_t> tokens, std::span<const Picture> pictures,
                                std::span<const uint32_t> layers, const Progress &progress) {
  const uint32_t count = static_cast<uint32_t>(tokens.size()), hidden = shape_.hidden;
  const std::vector<uint32_t> taken = TextEncoder::taken(layers);
  const StoredTable embeddings = storedTable(*checkpoint_, "model.embed_tokens");
  if (!count) throw std::invalid_argument("the prompt has no tokens");
  if (*std::ranges::max_element(tokens) >= embeddings.rows())
    throw std::invalid_argument("the prompt has a token outside the text encoder's vocabulary");
  if (embeddings.width != hidden)
    throw std::invalid_argument("model.embed_tokens has rows of " + std::to_string(embeddings.width) +
                                " values, not of the " + std::to_string(hidden) + " that the layers take");
  const std::vector<PlacedPicture> placed = placePictures(tokens, pictures);
  chooseReads();
  stackOf(taken.back()).readAhead();
  const uint32_t parts = static_cast<uint32_t>(placed.size()) * kTowerBlocks + taken.back();
  uint32_t done = 0;
  const auto finished = [&] { progress(Stage::Text, ++done, parts); };

  const BlockRows rows = textRows(*backend_, shape_, positionsOf(count, placed), rotaryBase(*checkpoint_));
  if (embeddings.packed())
    embeddings.write(tokens, floats(rows.residual));
  else
    readers_->run(count, [&](size_t token) {
      if (tokens[token] != kPictureToken)
        embeddings.read(tokens[token], floats(rows.residual).subspan(token * hidden, hidden));
    });
  std::optional<PictureStates> seen;
  {  // The tower goes before the layers come.
    const std::shared_ptr<PictureTower> tower = std::exchange(tower_, nullptr);
    if (!placed.empty())
      seen.emplace(*backend_, tower ? *tower : *std::make_shared<PictureTower>(*backend_, checkpoint_, hidden), placed,
                   rows.residual, hidden, finished);
  }
  const auto gain = [&](metal::CommandGraph &graph, uint32_t layer) {
    if (seen) seen->add(graph, layer);
  };
  return states(rows, taken, true, {}, gain, [&](uint32_t, double) { finished(); });
}

MetalBuffer TextEncoder::see(const Picture &picture, const std::function<void(uint32_t, uint32_t)> &finished) {
  const PlacedPicture placed{picture, 0, gridOf(picture)};
  chooseReads();
  if (!tower_) tower_ = std::make_shared<PictureTower>(*backend_, checkpoint_, shape_.hidden);
  tower_->hold(placed.grid.patches());
  const uint64_t bytes = uint64_t{placed.tokens()} * shape_.hidden * sizeof(float);
  const MetalBuffer seen = backend_->allocateBuffer((1 + kGains) * bytes, BufferStorage::Shared, "picture states");
  uint32_t done = 0;
  const PictureTower::Merged merged = tower_->see(placed, seen, [&] { finished(++done, kTowerBlocks); });
  // They add to rows of zeros.
  metal::CommandGraph graph;
  for (uint32_t layer = 0; layer < kGains; ++layer)
    tower_->mergers()->addDown(graph, layer, merged[layer], backend_->view(seen, (1 + layer) * bytes, bytes),
                             placed.tokens());
  static_cast<void>(backend_->submitCommandAsync(graph.command()).wait());
  return seen;
}

uint64_t TextEncoder::giveBack(uint64_t bytes) {
  uint64_t freed = 0;
  if (tower_) {
    const uint64_t before = backend_->memoryStats().allocatedBytes;
    tower_.reset();
    freed = before - std::min(before, backend_->memoryStats().allocatedBytes);
  }
  return stack_ && freed < bytes ? freed + stack_->giveBack(bytes - freed) : freed;
}

MetalBuffer TextEncoder::encode(const TextRows &text, std::span<const uint32_t> layers,
                                std::span<const BlockAdapters> adapters, const BlockStack::Finished &finished) {
  const size_t count = text.positions.size(), hidden = shape_.hidden, gained = text.shown.size() * hidden;
  if (!count || text.values.size() != count * hidden)
    throw std::invalid_argument("the text encoder takes rows of " + std::to_string(hidden) +
                                " values, each at a place");
  if ((gained ? text.features.size() % gained : text.features.size()) ||
      std::ranges::any_of(text.shown, [&](uint32_t row) { return row >= count; }))
    throw std::invalid_argument("the rows that show pictures are not those that the pictures add to");
  tower_.reset();
  chooseReads();
  const BlockRows rows = textRows(*backend_, shape_, text.positions, rotaryBase(*checkpoint_));
  const std::span<float> residual = floats(rows.residual);
  std::ranges::copy(text.values, residual.begin());
  // The GPU has the next layer's command only once `finished` returns.
  const auto gain = [&](uint32_t layer, double seconds) {
    if (layer * gained < text.features.size()) {
      const float *feature = &text.features[layer * gained];
      for (const uint32_t row : text.shown)
        for (float &value : residual.subspan(row * hidden, hidden)) value += *feature++;
    }
    if (finished) finished(layer, seconds);
  };
  return states(rows, taken(layers), false, adapters, {}, gain);
}

MetalBuffer TextEncoder::states(const BlockRows &rows, std::span<const uint32_t> taken, bool byRow,
                                std::span<const BlockAdapters> adapters, const Gain &gain,
                                const BlockStack::Finished &finished) {
  // The next layer updates a layer's rows, which are copied before it runs, but
  // for the last one's.
  const uint64_t rowBytes = shape_.hidden * sizeof(float), count = rows.rows, each = taken.size();
  const MetalBuffer states =
      each == 1 ? rows.residual
                : backend_->allocateBuffer(count * each * rowBytes, BufferStorage::Shared, "text states");
  const auto take = [&](uint32_t layers) {
    const auto at = std::ranges::find(taken, layers);
    if (each == 1 || at == taken.end()) return;
    const uint64_t index = static_cast<uint64_t>(at - taken.begin());
    const auto *from = static_cast<const uint8_t *>(rows.residual.contents());
    auto *to = static_cast<uint8_t *>(states.contents());
    for (uint64_t row = 0; row < count; ++row)
      std::memcpy(to + (byRow ? row * each + index : index * count + row) * rowBytes, from + row * rowBytes, rowBytes);
  };
  take(0);
  if (!taken.back()) return states;
  const Block block(*backend_, shape_, rows.rows, adapterValues(adapters));
  stackOf(taken.back()).run(
      [&](metal::CommandGraph &graph, uint32_t layer, const BlockWeights &weights) {
        block.add(graph, weights, modulation_, rows, adaptersOf(adapters, layer));
        if (gain) gain(graph, layer);
      },
      [&](uint32_t layer, double seconds) {
        finished(layer, seconds);
        take(layer + 1);
      });
  return states;
}

} // namespace splash::diffusion
