#include "diffusion/AneBlock.hpp"

#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "diffusion/Adapter.hpp"
#include "diffusion/AneProgram.hpp"
#include "diffusion/AttentionChoice.hpp"
#include "diffusion/StoredWeights.hpp"
#include "metal/abi/Diffusion.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

using ane::Surface;
using metal::CommandGraph;
using metal::MetalBuffer;
using Element = Surface::Element;
using Stage = AneBlock::Stage;

// How long the first blocks wait for the program, which macOS takes seconds to
// compile. One that it has compiled before is there after 20 ms, and takes its share
// of all blocks then, so that a seed gives what it gave before.
constexpr auto kLoadLimit = std::chrono::milliseconds(250);

// The most runs of a stage: the client holds those of three stages of two blocks,
// one that runs and one that is encoded.
constexpr uint32_t kMostRuns = 20;
static_assert(3 * 2 * kMostRuns <= ane::Program::kMostInFlight);

// The projections of a stage.
std::span<const BlockProjection> members(Stage stage) {
  const std::span all(kBlockProjections);
  return stage == Stage::Heads ? all.subspan(0, 1) : stage == Stage::Attention ? all.subspan(1, 1) : all.subspan(2);
}
constexpr Stage kStages[] = {Stage::Heads, Stage::Attention, Stage::FeedForward};

uint32_t attended(const BlockShape &shape) { return shape.queryHeads * shape.headSize; }
// The outputs of a stage, and the inputs of its rows.
uint32_t outputs(const BlockShape &shape, Stage stage) {
  return stage == Stage::Heads ? 3 * attended(shape) : shape.hidden;
}
uint32_t inputs(const BlockShape &shape, Stage stage) {
  return stage == Stage::Attention ? attended(shape) : shape.hidden;
}
// The outputs and the inputs of a block's weights, in the order of the stages.
std::array<std::pair<uint32_t, uint32_t>, 4> weightShapes(const BlockShape &shape) {
  return {{{outputs(shape, Stage::Heads), inputs(shape, Stage::Heads)},
           {outputs(shape, Stage::Attention), inputs(shape, Stage::Attention)},
           {2 * shape.feedForward, shape.hidden},
           {shape.hidden, shape.feedForward}}};
}
// What int8 ones take, and their scales.
uint64_t codeBytes(uint32_t outputs, uint32_t inputs) { return alignUp(uint64_t{outputs} * inputs); }
uint64_t scaleBytes(uint32_t outputs) { return alignUp(outputs * sizeof(__fp16)); }

// The function of a stage for runs of `rows`, and for the updates that a block's
// adapters have.
AneFunction function(const BlockShape &shape, Stage stage, uint32_t rows, const BlockAdapters *adapters) {
  static constexpr const char *kNames[] = {"heads", "attention", "feed_forward"};
  std::string name = kNames[static_cast<size_t>(stage)];
  std::vector<AneProjection> projections;
  for (const BlockProjection &member : members(stage)) {
    const bool gate = member.weights == &BlockWeights::gate, down = member.weights == &BlockWeights::feedForward;
    AneProjection p{.inputs = down ? shape.feedForward : inputs(shape, stage),
                    .outputs = gate ? 2 * shape.feedForward : outputs(shape, stage),
                    .parts = member.parts};
    if (adapters && adapters->*member.adapter) {
      const ProjectionAdapter &adapter = adapters->*member.adapter;
      p.values = adapter.down.outputs;
      p.valueInputs = adapter.up.inputs;
      p.reads = adapter.parts;
    }
    name += "_" + std::to_string(p.values);
    for (uint32_t part = 0; p.values && part < p.parts; ++part)
      name += "_" + std::to_string(p.reads[part].first) + "_" + std::to_string(p.reads[part].count);
    projections.push_back(p);
  }
  return projections.size() == 1 ? aneFunction(name, rows, projections[0])
                                 : aneFunction(name, rows, projections[0], projections[1]);
}

// The share that the Mac keeps as `record` (AneBlock::keepShares).
std::optional<FoundShare> keptShare(const std::string &record) {
  FoundShare found;
  int attention = 0;
  if (std::sscanf(ane::recall(record).value_or("").c_str(), "%u %u %d %lf", &found.share.heads, &found.share.updates,
                  &attention, &found.alone) != 4)
    return std::nullopt;
  found.share.attention = attention;
  return found;
}

bool within(const AneShare &share, const AneShare &most) {
  return share.heads <= most.heads && share.updates <= most.updates;
}

} // namespace

bool AneBlock::takes(const model::SafetensorsCheckpoint &checkpoint, std::span<const BlockSource> sources) {
  return std::ranges::all_of(sources, [&](const BlockSource &block) {
    return std::ranges::all_of(kBlockProjections, [&](const BlockProjection &projection) {
      return storedProjection(checkpoint, block.*projection.source).shared();
    });
  });
}

std::unique_ptr<AneBlock> AneBlock::create(metal::MetalBackend &backend, const BlockShape &shape,
                                           const model::SafetensorsCheckpoint &checkpoint,
                                           std::span<const BlockSource> sources,
                                           std::span<const BlockAdapters> adapters,
                                           const std::optional<AneShare> &share) {
  if (ane::unavailable() || !takes(checkpoint, sources)) return nullptr;
  const auto either = [](bool int8) { return int8 ? Arithmetic::Int8 : Arithmetic::Bf16; };
  return std::make_unique<AneBlock>(backend, shape, adapters, share,
                                    GpuArithmetic{either(2 * int8Attentions(sources) > sources.size()),
                                                  either(int8Projections(checkpoint, sources) == 4 * sources.size())});
}

AneBlock::AneBlock(metal::MetalBackend &backend, const BlockShape &shape, std::span<const BlockAdapters> adapters,
                   const std::optional<AneShare> &share, const GpuArithmetic &gpu)
    : backend_(&backend), shape_(shape), adapters_(adapters), own_(int8Adapters(backend, adapters)), gpu_(gpu),
      given_(share),
      stopped_(std::make_shared<std::atomic<bool>>(false)),
      spoiled_(backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "Neural Engine spoiled")) {
  if (!shape.selfAttention() || shape.keyHeads != shape.queryHeads)
    throw std::invalid_argument("the Neural Engine takes blocks that attend as SelfAttention");
  plain_ = adapters.empty() || std::ranges::any_of(adapters, [](const BlockAdapters &block) {
             return std::ranges::none_of(kBlockProjections, [&](const BlockProjection &projection) {
               return static_cast<bool>(block.*projection.adapter);
             });
           });
}

void AneBlock::prepare(uint32_t rows) {
  const uint32_t run = runRows(rows);
  if (runs_.contains(run)) return;
  std::vector<const BlockAdapters *> blocks;
  for (const BlockAdapters &block : own_) blocks.push_back(&block);
  if (blocks.empty()) blocks.push_back(nullptr);
  Runs runs{.rows = run, .updated = compile(run, blocks)};
  if (apart_) runs.plain = compilePlain(run);
  for (const Stage stage : kStages)
    for (std::unique_ptr<Slot> &slot : runs.slots[static_cast<size_t>(stage)])
      slot = std::make_unique<Slot>(*backend_, shape_, stage, run);
  runs_.emplace(run, std::move(runs));
  if (gpu_.weights == Arithmetic::Bf16) static_cast<void>(codesOf(Stage::Heads, 0));
}

void AneBlock::takePlain() {
  if (plain_ || std::exchange(apart_, true)) return;
  for (auto &[rows, runs] : runs_) runs.plain = compilePlain(rows);
}

AneBlock::Compiled AneBlock::compilePlain(uint32_t rows) const {
  const BlockAdapters *const none = nullptr;
  return compile(rows, {&none, 1});
}

AneBlock::Compiled AneBlock::compile(uint32_t rows, std::span<const BlockAdapters *const> blocks) const {
  // A function for each shape that blocks have, by its name.
  std::map<std::string, AneFunction> functions;
  for (const BlockAdapters *const block : blocks)
    for (const Stage stage : kStages) {
      AneFunction made = function(shape_, stage, rows, block);
      functions.insert_or_assign(made.name, std::move(made));
    }
  const auto source = [functions = std::move(functions), feedForward = shape_.feedForward](uint32_t widest) {
    std::vector<AneFunction> built;
    for (const auto &[name, function] : functions)
      if (function.outputs.front().width <= widest) built.push_back(function);
    return aneProgram(built, feedForward);
  };
  constexpr uint32_t kAny = std::numeric_limits<uint32_t>::max();
  // What a Mac's Neural Engine makes of a program stays true for one macOS.
  std::string record =
      "diffusion block on macOS " + backend_->capabilities().macosVersion() + ", program " + source(kAny).text;
  const bool wide = outputs(shape_, Stage::Heads) + DIFFUSION_ANE_ROW_END > ane::Program::kWidest;
  const auto building = [source, wide, refusals = record + " refusals", stopped = stopped_] {
    const auto build = [&](bool heads) {
      const AneSource made = source(heads ? kAny : ane::Program::kWidest);
      return std::make_unique<Built>(
          Built{std::make_unique<ane::Program>(made.text, made.constants,
                                               ane::Program::Limits{ane::Program::kCompileLimit, [stopped] { return stopped->load(); }}),
                heads});
    };
    if (!wide) return build(true);
    // One refusal may be of the moment: the heads are left out for good at the
    // second in a row.
    const std::optional<std::string> refused = ane::recall(refusals);
    if (refused == "2") return build(false);
    try {
      std::unique_ptr<Built> built = build(true);
      if (refused) ane::forget(refusals);
      return built;
    } catch (const ane::Refused &) {
      std::unique_ptr<Built> built = build(false);
      ane::remember(refusals, refused ? "2" : "1");
      return built;
    }
  };
  return {std::move(record), std::async(std::launch::async, building)};
}

bool AneBlock::Compiled::done() const {
  return !building.valid() || building.wait_until(AwakeClock::now()) == std::future_status::ready;
}

void AneBlock::Compiled::await() {
  if (!std::exchange(awaited, true) && building.valid()) building.wait_until(AwakeClock::now() + kLoadLimit);
}

void AneBlock::finishPlain(bool wait) {
  std::optional<Compiled> &plain = of_->plain;
  if (!plain) return;
  plain->await();
  if (!plain->building.valid() || (!wait && !plain->done())) return;
  try {
    plain->built = plain->building.get();
  } catch (const std::exception &error) {
    logWarning("the GPU alone runs the blocks of ControlNets: ", error.what());
  }
}

AneBlock::~AneBlock() { stopped_->store(true); }

void AneBlock::shareOut(uint32_t rows, uint32_t keys) {
  rows_ = rows;
  keys_ = keys;
  prepare(rows);
  const uint32_t run = runRows(rows);
  of_ = &runs_.at(run);
  of_->updated.await();
  const auto [taken, first] = taken_.try_emplace({run, tiles(rows, run), tiles(keys, run), keys < rows});
  now_ = &taken->second;
  if (first && given_ && ready() && within(*given_, most())) now_->share = *given_;
  finishPlain(given_.has_value());
}

void AneBlock::beginSearch(bool alike) {
  // In a small video the keys of a sparse step make as many runs as all of them do.
  now_->record = of_->updated.record + (of_->updated.built->heads ? "" : " without heads") + " share of " +
                 std::to_string(tiles(rows_, of_->rows)) + " and " + std::to_string(tiles(keys_, of_->rows)) +
                 (keys_ < rows_ ? ", sparse" : "") +
                 (gpu_.attention == Arithmetic::Int8 ? "" : ", bf16 attention") +
                 (gpu_.weights == Arithmetic::Int8 ? "" : ", bf16 weights");
  std::optional<FoundShare> kept = keptShare(now_->record);
  if (kept && !within(kept->share, most())) kept.reset();
  now_->search.emplace(most().heads, most().updates, now_->share, kept, alike);
}

void AneBlock::keepShares() {
  now_ = nullptr;
  for (const auto &[runs, taken] : std::exchange(taken_, {})) {
    if (!taken.search || !taken.search->found() || failed_) continue;
    const auto &[share, alone] = *taken.search->found();
    ane::remember(taken.record, std::to_string(share.heads) + " " + std::to_string(share.updates) + " " +
                                    std::to_string(share.attention) + " " + std::to_string(alone));
  }
}

void AneBlock::run(BlockStack &blocks, const std::function<void()> &write, const BlockStack::Encode &encode,
                   const BlockStack::Finished &finished, bool again,
                   const std::function<bool(uint32_t place)> &times, bool alike, const BlockStack::Part &part) {
  std::optional<ShareSearch> &search = now_->search;
  // The times of blocks that take others than before tell nothing to a search that
  // knows those, and what they find themselves is where the next one begins.
  const bool apart = !alike && !search;
  std::queue<std::optional<AneShare>> encoded;  // of the blocks that have yet to finish, where their time counts
  write();
  try {
    blocks.run(
        [&](CommandGraph &graph, uint32_t place, const BlockWeights &weights) {
          if (!given_ && !search && of_->updated.done() && ready()) beginSearch(alike);
          const bool counts =
              (alike || apart) && (!times || times(place)) && weights.attentionArithmetic == gpu_.attention;
          if (search) now_->share = counts ? search->next() : search->fastest();
          encoded.push(counts ? std::optional(now_->share) : std::nullopt);
          encode(graph, place, weights);
        },
        [&](uint32_t place, double seconds) {
          if (search && encoded.front()) search->took(*encoded.front(), seconds);
          encoded.pop();
          if (finished) finished(place, seconds);
        },
        again, part);
  } catch (...) {
    // The block after the last that ran is encoded, and its command never goes to the
    // GPU, for which the Neural Engine would wait into the runs to come.
    for (const auto &stage : of_->slots)
      for (const std::unique_ptr<Slot> &slot : stage) slot->handoff.abandon();
    for (const auto &stage : of_->slots)
      for (const std::unique_ptr<Slot> &slot : stage) static_cast<void>(slot->handoff.finish());
    *static_cast<uint32_t *>(spoiled_.contents()) = 0;
    if (apart) search.reset();
    else if (search) search->abandon();
    throw;
  }
  if (search && apart) {
    now_->share = search->fastest();
    search.reset();
  }
  if (succeeded()) {
    // Each block binds its weights anew, and a binding holds the memory that they were in.
    for (const auto &stage : of_->slots)
      for (const std::unique_ptr<Slot> &slot : stage) slot->binding.reset();
    return;
  }
  write();
  blocks.run(encode, finished, again, part);
}

AneShare AneBlock::share(uint32_t rows, const BlockAdapters *adapters) const noexcept {
  if (failed_ || !now_ || rows != rows_) return {};
  AneShare share = now_->share;
  if (adapters || plain_) return share;
  if (!of_->plain || !of_->plain->built) return {};
  if (!of_->plain->built->heads) share.heads = 0;
  return share;
}

uint64_t AneBlock::runBytes(uint32_t rows) const {
  uint64_t values = 0;  // bytes, of a row in all slots
  for (const Stage stage : kStages)
    values += kSlots * (inputs(shape_, stage) + (outputs(shape_, stage) + DIFFUSION_ANE_ROW_END) * sizeof(uint16_t));
  uint64_t held = runRows(rows) * values;
  if (gpu_.weights == Arithmetic::Bf16)
    for (const auto &[outputs, inputs] : weightShapes(shape_)) held += codeBytes(outputs, inputs) + scaleBytes(outputs);
  return held;
}

uint64_t AneBlock::giveBack() {
  scales_.clear();
  uint64_t bytes = 0;
  for (ProjectionWeights &codes : codes_) {
    if (codes) bytes += codes.values.sizeBytes() + codes.aneScales.sizeBytes();
    codes = {};
  }
  return bytes;
}

const ProjectionWeights &AneBlock::codesOf(Stage stage, size_t projection) {
  if (!codes_.front())
    for (size_t index = 0; index < codes_.size(); ++index) {
      const auto [outputs, inputs] = weightShapes(shape_)[index];
      const auto allocate = [&](uint64_t bytes) {
        return backend_->allocateBuffer(bytes, metal::BufferStorage::Shared, "Neural Engine weights");
      };
      codes_[index] = {outputs, inputs, allocate(codeBytes(outputs, inputs)), {}, {}, allocate(scaleBytes(outputs))};
    }
  return codes_[static_cast<size_t>(stage) + projection];
}

AneBlock::Slot::Slot(metal::MetalBackend &backend, const BlockShape &shape, Stage stage, uint32_t runRows)
    : rows(Surface::create(backend, runRows, inputs(shape, stage), Element::Int8)),
      scales(Surface::create(backend, 1, runRows, Element::Float16)), handoff(backend) {
  const uint32_t width = outputs(shape, stage) + DIFFUSION_ANE_ROW_END;
  const uint64_t bytes = uint64_t{kAnePiece} * Surface::rowBytes(width, Element::Float16);
  output = backend.allocateBuffer(runRows / kAnePiece * bytes, metal::BufferStorage::Shared, "Neural Engine output");
  for (uint64_t first = 0; first < output.sizeBytes(); first += bytes)
    pieces.push_back(Surface::over(backend.view(output, first, bytes), kAnePiece, width, Element::Float16));
}

AneBlock::Slot &AneBlock::slot(Stage stage, uint32_t run) const {
  return *of_->slots[static_cast<size_t>(stage)][run % kSlots];
}

ProjectionRows AneBlock::rows(Stage stage, uint32_t run) const {
  const Slot &to = slot(stage, run);
  return {to.rows.buffer, to.scales.buffer, true};
}

const MetalBuffer &AneBlock::halves(const MetalBuffer &scales) {
  Scales &made = scales_[scales.contents()];
  if (!made.of) {
    const std::span from(static_cast<const float *>(scales.contents()), scales.sizeBytes() / sizeof(float));
    made = {scales, backend_->allocateBuffer(alignUp(from.size() * sizeof(__fp16)), metal::BufferStorage::Shared,
                                             "Neural Engine scales")};
    std::ranges::transform(from, static_cast<__fp16 *>(made.halves.contents()),
                           [](float scale) { return static_cast<__fp16>(scale * DIFFUSION_ANE_UNIT); });
  }
  return made.halves;
}

ane::Program &AneBlock::programOf(const BlockAdapters *adapters) const {
  return *(adapters || plain_ ? of_->updated : *of_->plain).built->program;
}

ane::Program::Binding AneBlock::bind(Stage stage, const Slot &slot, const BlockWeights &weights,
                                     const BlockAdapters *adapters) {
  // As the function's inputs (AneFunction).
  std::vector<Surface> surfaces{slot.rows, slot.scales};
  if (adapters) adapters = &own_[static_cast<size_t>(adapters - adapters_.data())];
  const auto add = [&](const ProjectionWeights &w, uint32_t parts) {
    const uint32_t height = w.outputs / parts;
    const uint64_t bytes = uint64_t{height} * w.inputs;
    for (uint32_t part = 0; part < parts; ++part)
      surfaces.push_back(Surface::over(backend_->view(w.values, part * bytes, bytes), height, w.inputs, Element::Int8));
    surfaces.push_back(Surface::over(w.aneScales ? w.aneScales : halves(w.scales), parts, height, Element::Float16));
  };
  for (size_t index = 0; const BlockProjection &member : members(stage)) {
    const ProjectionWeights &w = weights.*member.weights;
    const size_t at = index++;
    add(w.quantized() ? w : codesOf(stage, at), member.parts);
    if (!adapters || !(adapters->*member.adapter)) continue;
    add((adapters->*member.adapter).down, 1);
    add((adapters->*member.adapter).up, member.parts);
  }
  const ane::Program &program = programOf(adapters);
  const uint32_t procedure = program.procedure(function(shape_, stage, of_->rows, adapters).name);
  const auto ordered = [](const std::vector<std::string> &names, const std::vector<Surface> &of) {
    std::vector<Surface> result;
    for (const std::string &name : names) result.push_back(of.at(std::stoul(name.substr(1))));
    return result;
  };
  return program.bind(procedure, ordered(program.inputs(procedure), surfaces),
                      ordered(program.outputs(procedure), slot.pieces));
}

void AneBlock::start(CommandGraph &graph, Stage stage, uint32_t run, const BlockWeights &weights,
                     const BlockAdapters *adapters) {
  Slot &on = slot(stage, run);
  // int8 weights of the GPU's bf16 ones, for all runs of the stage.
  if (!run)
    for (size_t index = 0; const BlockProjection &member : members(stage)) {
      const ProjectionWeights &w = weights.*member.weights;
      const size_t at = index++;
      if (w.quantized()) continue;
      const ProjectionWeights &codes = codesOf(stage, at);
      addPlainRows(graph, w.values, {codes.values, codes.aneScales, true}, w.outputs, w.inputs);
    }
  const uint64_t ready = on.handoff.next();
  on.done = on.handoff.next();
  // The GPU's own rows, which may take it any time, come before a command's first
  // host step and beside the others.
  const std::span<const metal::EventStep> steps = graph.command().events;
  const auto host = std::ranges::find(steps.rbegin(), steps.rend(), metal::EventStep::Kind::Host,
                                      &metal::EventStep::kind);
  on.late = host == steps.rend() || host->beside;
  graph.signal(on.handoff.event(), ready);
  on.handoff.queue(ready, on.done,
                   [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
                     // A block's later runs take the binding of its first in the slot, as each has
                     // surfaces of its own over the weights: macOS 26 holds 512 of the evaluations
                     // that are queued, which refuses those of many runs with an adapter.
                     if (run < kSlots) on.binding = bind(stage, on, weights, adapters);
                     programOf(adapters).enqueue(on.binding.value(), event, wait, signal, std::move(report));
                   });
}

ComputedRows AneBlock::finish(CommandGraph &graph, Stage stage, uint32_t run, uint32_t count,
                              const std::function<void()> &beside) {
  const Slot &from = slot(stage, run);
  // Metal fails a wait still unmet 5 s after its commit, whatever the GPU has yet
  // to do before it (metal::EventStep), and a large block's rows take longer. So a
  // host step has the wait committed once its run has begun, which then ends within
  // Handoff::kBound.
  if (beside || from.late) {
    graph.host([] {}, {}, metal::HostStepGpu::Idle, {}, beside);
    for (const auto &each : of_->slots)
      for (const std::unique_ptr<Slot> &slot : each) slot->late = false;
  }
  graph.wait(from.handoff.event(), from.done);
  return {from.output, spoiled_, outputs(shape_, stage), count};
}

bool AneBlock::succeeded() {
  if (failed_) return true;  // The GPU ran them all.
  for (const auto &stage : of_->slots)
    for (const std::unique_ptr<Slot> &slot : stage)
      if (!slot->handoff.finish()) fail(slot->handoff.reason());
  if (std::exchange(*static_cast<uint32_t *>(spoiled_.contents()), 0)) fail("a sum is not finite");
  return !failed_;
}

AneShare AneBlock::most() const {
  const uint32_t runs = std::min(tiles(rows_, of_->rows), kMostRuns);
  return {of_->updated.built->heads ? runs : 0, runs, true};
}

bool AneBlock::ready() {
  if (failed_) return false;
  if (of_->updated.built) return true;
  try {
    of_->updated.built = of_->updated.building.get();
  } catch (const std::exception &error) {
    fail(error.what());
  }
  return !failed_;
}

void AneBlock::fail(const std::string &reason) {
  if (!std::exchange(failed_, true))
    logWarning("the GPU goes on without the Neural Engine: ", reason);
}

} // namespace splash::diffusion
