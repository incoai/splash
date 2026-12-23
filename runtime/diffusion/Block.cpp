#include "diffusion/Block.hpp"

#include "diffusion/AneBlock.hpp"
#include "ops/DenseAttention.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;

bool unitHeads(const BlockShape &shape) { return shape.headSize == DIFFUSION_UNIT_ATTENTION_HEAD; }

// Rows a head's tensors hold: whole tiles of keys (ops::DenseAttention), of
// which the int8 kernel's tiles are parts. A plan's keys may start at the last
// row, and their tile then reaches 31 rows past it.
uint32_t headRows(const BlockShape &shape, uint32_t rows, const std::optional<VideoRows> &video = std::nullopt) {
  if (video) return SparseAttention::headRows(rows, *video);
  return ops::DenseAttention::paddedKeys(rows + (unitHeads(shape) ? DIFFUSION_ATTENTION_KEYS - 1 : 0));
}

// The bytes of each tensor of a block's workspace.
struct Workspace final {
  uint64_t rowValues, rowScales, queries, keys, attended, hidden, int8Attention, adapterValues;
  // Whether all attention reads codes of the heads and not them, and whether rows
  // may attend the heads after others' hidden rows are computed: those of other
  // slots, or without codes a sequence's next run (AneShare).
  bool codes, headsWait;
  // Whether rows may attend sparsely, which all do before the first go on.
  bool sparse;
  // The hidden rows take the memory of the queries, keys and values, or where
  // these wait, that of the attention's output: they are read no more by then.
  // The output of attention that reads codes takes the memory of the heads too,
  // and sparse attention's lies past the hidden rows there. Sparse attention in
  // bf16 needs a head tensor's more beside its output.
  [[nodiscard]] uint64_t heads() const noexcept {
    return std::max(queries + 2 * keys, sparse ? hidden + (codes ? attended : 0) : headsWait ? 0 : hidden);
  }
  [[nodiscard]] uint64_t updates() const noexcept {
    return headsWait ? std::max(attended + spare(), hidden) : codes ? 0 : attended;
  }
  [[nodiscard]] uint64_t spare() const noexcept { return sparse && !codes ? keys : 0; }
  [[nodiscard]] uint64_t total() const noexcept {
    return rowValues + rowScales + heads() + updates() + int8Attention +
           (adapterValues ? 3 * adapterValues + rowScales : 0);
  }
};

Workspace workspace(const BlockShape &s, uint32_t rows, uint32_t adapterValues, uint32_t slots,
                    const std::optional<VideoRows> &video) noexcept {
  const uint64_t padded = paddedRows(rows), perHead = uint64_t{headRows(s, slots * rows, video)} * s.headSize * 2;
  const uint64_t attended = uint64_t{s.queryHeads} * s.headSize;
  // An update that waits for its norm takes the memory of the rows that it was made of.
  const uint64_t update = s.updateNorms ? s.hidden : 0;
  // Rows of the hidden width are bf16 or int8, the wider ones only int8: bf16
  // ones are multiplied where they lie.
  return {.rowValues = padded * std::max({uint64_t{s.hidden} * 2, attended, uint64_t{s.feedForward}}),
          .rowScales = s.bf16Rows ? 0 : padded * sizeof(float),
          .queries = s.queryHeads * perHead,
          .keys = s.keyHeads * perHead,
          .attended = padded * std::max(attended, update) * 2,
          .hidden = padded * std::max<uint64_t>(s.feedForward, update) * 2,
          .int8Attention = s.int8Attention ? SelfAttention::int8WorkspaceBytes(s.queryHeads * headPlanes(s.headSize),
                                                                               headRows(s, rows, video))
                                           : 0,
          .adapterValues = padded * adapterValues * 2,
          .codes = s.int8Attention && !s.bf16Attention,
          .headsWait = slots > 1 || s.bf16Attention,
          .sparse = video.has_value()};
}

// One of a block's norms, or what adapters make of it.
const MetalBuffer &normOf(const BlockWeights &weights, const BlockAdapters *adapters, MetalBuffer BlockWeights::*own,
                          MetalBuffer BlockAdapters::*changed) {
  return adapters && adapters->*changed ? adapters->*changed : weights.*own;
}

// How a block's rows part between the Neural Engine, which takes the first ones
// in runs, and the GPU, which takes as many of the others beside each run.
class Parted final {
public:
  Parted(uint32_t rows, uint32_t runs)
      : rows_(rows), runs_(runs), runRows_(AneBlock::runRows(rows)), taken_(std::min(rows, runs * runRows_)) {}
  [[nodiscard]] RowRun ane(uint32_t run) const {
    const uint32_t first = run * runRows_;
    return {first, std::min(runRows_, rows_ - first)};
  }
  [[nodiscard]] RowRun gpu(uint32_t run) const { return {start(run), start(run + 1) - start(run)}; }

private:
  // Whole tiles before it.
  [[nodiscard]] uint32_t start(uint32_t run) const {
    return run == runs_ ? rows_ : taken_ + (rows_ - taken_) / runs_ * run / DIFFUSION_TILE_ROWS * DIFFUSION_TILE_ROWS;
  }
  uint32_t rows_, runs_, runRows_, taken_;
};

// Encodes the stages of each of `runs` runs, each stage of a run beside the next
// stage of the run before it, so that the Neural Engine computes one while the
// GPU makes the other ready.
void overlap(uint32_t runs, std::initializer_list<std::function<void(uint32_t run)>> stages) {
  for (uint32_t step = 0; step + 1 < runs + stages.size(); ++step)
    for (uint32_t stage = 0; stage < stages.size(); ++stage)
      if (step >= stage && step - stage < runs) stages.begin()[stage](step - stage);
}

} // namespace

uint64_t Block::workspaceBytes(const BlockShape &shape, uint32_t rows, uint32_t adapterValues,
                               const std::optional<VideoRows> &video) noexcept {
  return workspace(shape, rows, adapterValues, 1, video).total() +
         (video ? SparseAttention::workspaceBytes(shape.queryHeads, rows, *video) : 0);
}

Block::Block(metal::MetalBackend &backend, BlockShape shape, uint32_t rows, uint32_t adapterValues, uint32_t slots,
             AneBlock *ane, const std::optional<VideoRows> &video)
    : backend_(&backend), ane_(ane), shape_(shape), rows_(rows) {
  const bool unit = unitHeads(shape);
  const uint32_t planes = headPlanes(shape.headSize);
  if (!rows || !shape.keyHeads || shape.queryHeads % shape.keyHeads ||
      (shape.headSize != DIFFUSION_ATTENTION_HEAD && planes == 1 && !unit) || shape.rotary > shape.headSize)
    throw std::invalid_argument("a diffusion block takes rows of heads of 128, 64 or 256 dimensions");
  if (planes > 1 && !shape.selfAttention())
    throw std::invalid_argument("heads of 256 dimensions attend as SelfAttention");
  if ((unit || shape.selfAttention()) && shape.keyHeads != shape.queryHeads)
    throw std::invalid_argument("only heads that attend as ops::DenseAttention share keys");
  if (unit && shape.selfAttention()) throw std::invalid_argument("heads of 64 dimensions attend by a plan");
  if (!unit && slots > 1) throw std::invalid_argument("only heads of 64 dimensions attend across slots");
  if (video && (!shape.selfAttention() || planes > 1))
    throw std::invalid_argument("only SelfAttention of heads of 128 dimensions has a sparse one in its place");
  const Workspace w = workspace(shape, rows, adapterValues, slots, video);
  const auto allocate = [&](uint64_t bytes, const char *label) {
    return bytes ? backend.allocateBuffer(bytes, metal::BufferStorage::Private, label) : MetalBuffer{};
  };
  input_ = {allocate(w.rowValues, "block rows"), allocate(w.rowScales, "block row scales")};
  const MetalBuffer heads = allocate(w.heads(), "block heads"), updates = allocate(w.updates(), "block attention");
  for (uint32_t slot = 0; slot < slots; ++slot) {
    const uint64_t first = uint64_t{slot} * rows * shape.planeSize() * 2;
    const auto tensor = [&](uint64_t offset, uint64_t bytes) {
      return backend.view(heads, offset + first, bytes - first);
    };
    slots_.push_back({tensor(0, w.queries), tensor(w.queries, w.keys), tensor(w.queries + w.keys, w.keys),
                      headRows(shape, slots * rows, video)});
  }
  hidden_ = backend.view(w.headsWait ? updates : heads, 0, w.hidden);
  attended_ = w.codes ? backend.view(heads, video ? w.heads() - w.attended : 0, w.attended)
                      : backend.view(updates, 0, w.attended);
  if (video) {
    sparseHidden_ = backend.view(heads, 0, w.hidden);
    if (w.spare()) spare_ = backend.view(updates, w.attended, w.spare());
    sparse_.emplace(backend, shape.queryHeads, rows, *video);
  }
  const auto attention = [&](Arithmetic arithmetic) {
    return SelfAttention(backend, arithmetic, shape.queryHeads, slots_.front().headRows, planes);
  };
  if (shape.int8Attention) int8Attention_ = attention(Arithmetic::Int8);
  if (shape.bf16Attention) bf16Attention_ = attention(Arithmetic::Bf16);
  if (adapterValues)
    adapterRows_ = {allocate(2 * w.adapterValues, "block adapter sums"),
                    {allocate(w.adapterValues, "block adapter rows"),
                     allocate(w.rowScales, "block adapter row scales")}};
}

// In one slot the heads of fewer rows lie closer, as KeyCodes takes them.
HeadTensors Block::headsOf(const BlockRows &rows, uint32_t first) const {
  HeadTensors heads = slots_[rows.slot];
  if (slots_.size() == 1 && !sparse_) heads.headRows = headRows(shape_, rows.rows);
  if (first)
    for (MetalBuffer *tensor : {&heads.queries, &heads.keys, &heads.values}) {
      const uint64_t offset = uint64_t{first} * shape_.planeSize() * 2;
      *tensor = backend_->view(*tensor, offset, tensor->sizeBytes() - offset);
    }
  return heads;
}

AneShare Block::shareOf(const BlockWeights &weights, const BlockAdapters *adapters, uint32_t rows) const noexcept {
  return ane_ && weights.shared ? ane_->share(rows, adapters) : AneShare{};
}

ProductPlan Block::planOf(const ProjectionWeights &weights) const {
  return productPlan(backend_->capabilities().appleGpuFamily, weights.quantized());
}

ProjectionRows Block::inputOf(const ProjectionWeights &weights) const {
  return {input_.values, weights.quantized() ? input_.scales : MetalBuffer{}};
}

BlockRows Block::runOf(const BlockRows &rows, const RowRun &run) const {
  const auto view = [&](const MetalBuffer &buffer, uint64_t rowBytes) {
    return backend_->view(buffer, run.row * rowBytes, run.rows * rowBytes);
  };
  BlockRows result = rows;
  result.rows = run.rows;
  result.residual = view(rows.residual, shape_.hidden * sizeof(float));
  result.classes = view(rows.classes, sizeof(RowClass));
  if (rows.angles) result.angles = view(rows.angles, shape_.rotary * sizeof(float));
  return result;
}

void Block::add(metal::CommandGraph &graph, const BlockWeights &weights, const MetalBuffer &modulation,
                const BlockRows &rows, const BlockAdapters *adapters, const KeyRuns &runs) const {
  addHeads(graph, weights, modulation, rows, adapters);
  addUpdates(graph, weights, modulation, rows, adapters, runs);
}

void Block::addHeads(metal::CommandGraph &graph, const BlockWeights &weights, const MetalBuffer &modulation,
                     const BlockRows &rows, const BlockAdapters *adapters) const {
  const BlockShape &s = shape_;
  if (rows.rows > rows_ || rows.slot >= slots_.size())
    throw std::invalid_argument("a diffusion block's rows exceed its workspace");
  const auto normalize = [&](const BlockRows &run, const ProjectionRows &to) {
    addNormalizedRows(graph, run.residual,
                      normOf(weights, adapters, &BlockWeights::attentionNorm, &BlockAdapters::attentionNorm), s.epsilon,
                      s.centered, {modulation, run.classes, 0}, weights.heads, to, run.rows);
  };
  const auto heads = [&](const BlockRows &run) {
    return Heads{s.queryHeads, s.keyHeads, s.headSize, s.rotary, s.neighbours, s.epsilon,
                 normOf(weights, adapters, &BlockWeights::queryNorm, &BlockAdapters::queryNorm),
                 normOf(weights, adapters, &BlockWeights::keyNorm, &BlockAdapters::keyNorm), run.angles};
  };
  const auto onGpu = [&](const BlockRows &run, uint32_t first) {
    const ProjectionRows input = inputOf(weights.heads);
    normalize(run, input);
    diffusion::addHeads(graph,
                        {weights.heads, input, run.rows, adapters ? &adapters->heads : nullptr, adapterRows_,
                         planOf(weights.heads)},
                        heads(run), headsOf(rows, first));
  };
  const uint32_t runs = shareOf(weights, adapters, rows.rows).heads;
  if (!runs) return onGpu(rows, 0);

  constexpr auto kStage = AneBlock::Stage::Heads;
  const Parted parted(rows.rows, runs);
  overlap(runs, {[&](uint32_t run) {
                   normalize(runOf(rows, parted.ane(run)), ane_->rows(kStage, run));
                   ane_->start(graph, kStage, run, weights, adapters);
                 },
                 [&](uint32_t run) {
                   const RowRun computed = parted.ane(run), beside = parted.gpu(run);
                   std::function<void()> addBeside;
                   if (beside.rows) addBeside = [&] { onGpu(runOf(rows, beside), beside.row); };
                   diffusion::addHeads(graph, ane_->finish(graph, kStage, run, computed.rows, addBeside),
                                       heads(runOf(rows, computed)), headsOf(rows, computed.row));
                 }});
}

void Block::addUpdates(metal::CommandGraph &graph, const BlockWeights &weights, const MetalBuffer &modulation,
                       const BlockRows &rows, const BlockAdapters *adapters, const KeyRuns &runs) const {
  const BlockShape &s = shape_;
  if ((unitHeads(s) && rows.ends) || (!s.selfAttention() && (runs.before || runs.kept)))
    throw std::invalid_argument("only heads that attend as SelfAttention keep keys, and those of 64 dimensions attend "
                                "to no ends");
  const SelfAttention &attention =
      weights.attentionArithmetic == Arithmetic::Int8 ? int8Attention_ : bf16Attention_;
  HeadTensors heads = headsOf(rows);
  heads.keys = slots_.front().keys;
  heads.values = slots_.front().values;
  const bool sparse = rows.density < 1.0f;
  if (sparse) {
    if (!sparse_ || rows.rows != rows_ || rows.ends || runs.before || runs.kept)
      throw std::invalid_argument("a sequence attends sparsely whose video the block was made with");
    sparse_->add(graph, attention, heads, spare_, attended_, rows.density);
  } else if (s.selfAttention()) {
    attention.addCodes(graph, heads, rows.rows, runs);
  }

  // The steps of a run of rows. What the GPU computes between them goes to the
  // first rows of the workspace, whichever run it is, but for the output of
  // sparse attention, which is there for all rows.
  const MetalBuffer &hidden = sparse ? sparseHidden_ : hidden_;
  const auto attendedOf = [&](const RowRun &run) {
    const uint64_t offset = sparse ? uint64_t{run.row} * s.queryHeads * s.headSize * 2 : 0;
    return offset ? backend_->view(attended_, offset, attended_.sizeBytes() - offset) : attended_;
  };
  const auto attend = [&](const RowRun &run) {
    if (sparse) return;
    if (s.selfAttention()) {
      attention.addAttended(graph, heads, run.row, run.rows, attended_, rows.rows, rows.ends, runs);
    } else if (unitHeads(s)) {
      addUnitAttention(graph, rows.plan, heads, attended_, s.queryHeads);
    } else {
      const uint32_t headStride = heads.headRows * s.headSize;
      ops::DenseAttention::add(graph,
                               {{heads.queries, headStride, s.headSize},
                                {heads.keys, headStride, s.headSize},
                                {heads.values, headStride, s.headSize},
                                {attended_, s.headSize, s.queryHeads * s.headSize}},
                               s.queryHeads, s.headSize, run.rows, 1.0f / std::sqrt(static_cast<float>(s.headSize)),
                               {rows.ends, s.queryHeads / s.keyHeads});
    }
  };
  const auto attentionHalf = [&](const BlockRows &run) { return Modulation{modulation, run.classes, 0}; };
  const auto feedForwardHalf = [&](const BlockRows &run) { return Modulation{modulation, run.classes, kHalfRows}; };
  const auto updateNorm = [&](const MetalBuffer &weight, const MetalBuffer &rows = {}) {
    return s.updateNorms ? UpdateNorm{weight, s.epsilon, rows} : UpdateNorm{};
  };
  const MetalBuffer attentionNorm = normOf(weights, adapters, &BlockWeights::attentionUpdateNorm,
                                           &BlockAdapters::attentionUpdateNorm),
                    feedForwardNorm = normOf(weights, adapters, &BlockWeights::feedForwardUpdateNorm,
                                             &BlockAdapters::feedForwardUpdateNorm);
  // Adds the projection of `source`, bf16, to a run's residual: of the rows themselves, which int8 weights take
  // quantized or, in bf16, rotated in place. An update that waits for its norm is written over those of the source
  // and the workspace that the projection does not read.
  const auto update = [&](const BlockRows &run, const ProjectionWeights &w, const ProjectionAdapter *adapter,
                          const MetalBuffer &source, const Modulation &half, const MetalBuffer &norm) {
    const ProjectionRows input = inputOf(w), rows = input.quantized() ? input : ProjectionRows{source, {}};
    if (w.quantized()) addPlainRows(graph, source, rows, run.rows, w.inputs);
    addGatedResidual(graph, {w, rows, run.rows, adapter, adapterRows_, planOf(w)}, half, run.residual,
                     updateNorm(norm, rows.quantized() ? source : input.values));
  };
  const auto project = [&](const BlockRows &run, const RowRun &at) {
    update(run, weights.attention, adapters ? &adapters->attention : nullptr, attendedOf(at), attentionHalf(run),
           attentionNorm);
  };
  const auto normalize = [&](const BlockRows &run, const ProjectionRows &to) {
    addNormalizedRows(graph, run.residual,
                      normOf(weights, adapters, &BlockWeights::feedForwardNorm, &BlockAdapters::feedForwardNorm),
                      s.epsilon, s.centered, feedForwardHalf(run), weights.gate, to, run.rows);
  };
  const auto onGpu = [&](const BlockRows &run, const RowRun &at) {
    attend(at);
    project(run, at);
    const ProjectionRows input = inputOf(weights.gate);
    normalize(run, input);
    addSwiGlu(graph,
              {weights.gate, input, run.rows, adapters ? &adapters->gate : nullptr, adapterRows_, planOf(weights.gate)},
              hidden);
    update(run, weights.feedForward, adapters ? &adapters->feedForward : nullptr, hidden, feedForwardHalf(run),
           feedForwardNorm);
  };
  const AneShare share = shareOf(weights, adapters, rows.rows);
  if (!share.updates) return onGpu(rows, {0, rows.rows});

  using enum AneBlock::Stage;
  const Parted parted(rows.rows, share.updates);
  const auto runAt = [&](uint32_t run) { return runOf(rows, parted.ane(run)); };
  const auto startFeedForward = [&](uint32_t run) {
    normalize(runAt(run), ane_->rows(FeedForward, run));
    ane_->start(graph, FeedForward, run, weights, adapters);
  };
  const auto finishFeedForward = [&](uint32_t run) {
    const RowRun beside = parted.gpu(run);
    std::function<void()> addBeside;
    if (beside.rows) addBeside = [&] { onGpu(runOf(rows, beside), beside); };
    const BlockRows computed = runAt(run);
    addGatedResidual(graph, ane_->finish(graph, FeedForward, run, computed.rows, addBeside),
                     feedForwardHalf(computed), computed.residual, updateNorm(feedForwardNorm));
  };
  if (!share.attention)
    return overlap(share.updates, {[&](uint32_t run) {
                                     attend(parted.ane(run));
                                     project(runAt(run), parted.ane(run));
                                     startFeedForward(run);
                                   },
                                   finishFeedForward});
  overlap(share.updates, {[&](uint32_t run) {
                            const RowRun at = parted.ane(run);
                            attend(at);
                            addPlainRows(graph, attendedOf(at), ane_->rows(Attention, run), at.rows,
                                         weights.attention.inputs);
                            ane_->start(graph, Attention, run, weights, adapters);
                          },
                          [&](uint32_t run) {
                            const BlockRows computed = runAt(run);
                            addGatedResidual(graph, ane_->finish(graph, Attention, run, computed.rows),
                                             attentionHalf(computed), computed.residual,
                                             updateNorm(attentionNorm));
                            startFeedForward(run);
                          },
                          finishFeedForward});
}

void Block::addLayer(metal::CommandGraph &graph, const ProjectionWeights &layer, const MetalBuffer &from,
                     const MetalBuffer &to, const Modulation &gates, uint32_t rows) const {
  if (rows > rows_ || layer.inputs != shape_.hidden || layer.outputs != shape_.hidden)
    throw std::invalid_argument("a layer beside a diffusion block takes its rows and makes such rows");
  const ProjectionRows input = inputOf(layer);
  addResidualRows(graph, from, layer, input, rows);
  addGatedResidual(graph, {layer, input, rows, nullptr, {}, planOf(layer)}, gates, to);
}

BlockRows blockRows(metal::MetalBackend &backend, const BlockShape &shape, uint64_t count) {
  const auto allocate = [&](uint64_t bytes, const char *label) {
    return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  };
  const BlockRows rows{static_cast<uint32_t>(count), allocate(count * shape.hidden * sizeof(float), "block rows"),
                       allocate(count * sizeof(RowClass), "row classes"),
                       allocate(count * shape.rotary * sizeof(float), "rotary angles")};
  std::memset(rows.classes.contents(), 0, rows.classes.sizeBytes());
  return rows;
}

uint64_t rowBytes(const BlockShape &shape, uint64_t count) noexcept {
  return count * ((shape.hidden + shape.rotary) * sizeof(float) + sizeof(RowClass));
}

BlockRows placedRows(metal::MetalBackend &backend, const BlockShape &shape, std::span<const Position> positions,
                     const std::array<std::span<const float>, 3> &frequencies) {
  const BlockRows rows = blockRows(backend, shape, positions.size());
  writeRotary(positions, frequencies, {static_cast<float *>(rows.angles.contents()), positions.size() * shape.rotary});
  return rows;
}

MetalBuffer gateModulation(metal::MetalBackend &backend, std::span<const float> attentionGates,
                           std::span<const float> feedForwardGates, uint32_t classes) {
  const size_t hidden = attentionGates.size();
  MetalBuffer table = backend.allocateBuffer(classes * DIFFUSION_MODULATION_ROWS * hidden * 2,
                                             metal::BufferStorage::Shared, "gate modulation");
  std::memset(table.contents(), 0, table.sizeBytes());
  auto *gates = static_cast<__bf16 *>(table.contents()) + kGateRow * hidden;
  const auto bf16 = [](float gate) { return __bf16(gate); };
  std::ranges::transform(attentionGates, gates, bf16);
  std::ranges::transform(feedForwardGates, gates + kHalfRows * hidden, bf16);
  return table;
}

MetalBuffer plainModulation(metal::MetalBackend &backend, uint32_t hidden) {
  const std::vector<float> ones(hidden, 1.0f);
  return gateModulation(backend, ones, ones);
}

} // namespace splash::diffusion
