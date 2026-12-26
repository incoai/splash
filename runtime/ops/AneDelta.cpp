#include "ops/AneDelta.hpp"

#include "StderrLine.hpp"
#include "metal/abi/DeltaProduct.h"
#include "metal/abi/LatentExperts.h"
#include "ops/AneProjection.hpp"
#include "ops/DenseLinear.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace splash::ops {

namespace {

using Element = ane::Surface::Element;

// Two evaluations a layer, each within the Neural Engine's channel limit.
constexpr uint32_t kBlock = GDP_PACKED_WIDTH / 2;
static_assert(kBlock * 2 == GDP_PACKED_WIDTH && kBlock <= 16384 && kBlock % 32 == 0 && WIDE_WIDTH % 32 == 0);
// As AneFfn's: a job's bound, and the compile and load of the program.
constexpr auto kBound = std::chrono::seconds(2);
constexpr auto kProgramLimit = std::chrono::seconds(210);

uint64_t packedBytes(uint32_t rows) noexcept {
  return uint64_t{DenseLinear::paddedRows(rows)} * GDP_PACKED_WIDTH * 2;
}
uint64_t expertOutBytes(uint32_t rows) noexcept { return uint64_t{rows} * LATENT_ROUTES * LATENT_WIDTH * 2; }

bool supportsWhole(const TextMatrix &m) noexcept {
  return m.inputs == WIDE_WIDTH && m.parts.empty() && (m.trunkFormat || (m.isQ8() && !m.fp16Scales));
}

} // namespace

uint64_t AneDelta::plannedBytes(uint32_t rows) noexcept {
  return 4 * ane::Surface::bytes(kBlock, WIDE_WIDTH, Element::Float16) +
         ane::Surface::bytes(WIDE_WIDTH, rows, Element::Float16) +
         2 * ane::Surface::bytes(kBlock, rows, Element::Float16) + packedBytes(rows) + expertOutBytes(rows);
}

bool AneDelta::supports(const TextMatrix &matrix) noexcept {
  if (matrix.outputs != GDP_PACKED_WIDTH) return false;
  if (matrix.parts.empty()) return supportsWhole(matrix);
  return std::ranges::all_of(matrix.parts, supportsWhole);
}

AneDelta::AneDelta(metal::MetalBackend &backend, std::vector<const TextMatrix *> layers, uint32_t rows)
    : backend_(backend), layers_(std::move(layers)), rows_(rows), handoff_(backend, kBound) {
  if (layers_.empty() || !std::ranges::all_of(layers_, [](const TextMatrix *m) { return supports(*m); }))
    throw std::invalid_argument("the delta projections' format is not one the split stages");
  if (!rows_ || rows_ % 32) throw std::invalid_argument("the split takes chunks of a multiple of 32 rows");
  if (const auto why = ane::unavailable()) throw std::runtime_error(*why);
  input_ = ane::Surface::create(backend_, WIDE_WIDTH, rows_, Element::Float16);
  for (auto &set : weights_)
    for (auto &surface : set) surface = ane::Surface::create(backend_, kBlock, WIDE_WIDTH, Element::Float16);
  for (auto &surface : outputs_) surface = ane::Surface::create(backend_, kBlock, rows_, Element::Float16);
  packed_ = backend_.allocateBuffer(packedBytes(rows_), metal::BufferStorage::Shared, "ane delta projection");
  expertOut_ = backend_.allocateBuffer(expertOutBytes(rows_), metal::BufferStorage::Shared, "ane delta expert output");
  program_ = std::make_unique<ane::Program>(
      aneProjectionProgram(weights_[0][0], input_, outputs_[0], kBlock, WIDE_WIDTH, rows_), std::span<const uint8_t>{},
      ane::Program::Limits{kProgramLimit, [] { return false; }});
  const uint32_t procedure = program_->procedure(kAneProjectionFunction);
  for (uint32_t set = 0; set < 2; ++set)
    for (uint32_t block = 0; block < kBlocks; ++block) {
      std::vector<ane::Surface> inputs;
      for (const std::string &name : program_->inputs(procedure))
        inputs.push_back(name == "w" ? weights_[set][block] : input_);
      bindings_[set][block] =
          std::make_unique<ane::Program::Binding>(program_->bind(procedure, inputs, outputs_[block]));
    }
  start();
}

bool AneDelta::takes(uint32_t rows) const {
  return rows == rows_ && !handoff_.retired() && jobs_.size() + kBlocks <= kMostJobs;
}

void AneDelta::start() {
  jobs_.clear();
  staged_.fill(UINT32_MAX);
}

void AneDelta::stage(metal::CommandGraph &graph, uint32_t ordinal) {
  const uint32_t set = ordinal & 1;
  if (staged_[set] == ordinal) return;
  staged_[set] = ordinal;
  const TextMatrix &matrix = *layers_[ordinal];
  const auto parts = matrix.parts.empty() ? std::span<const TextMatrix>(&matrix, 1) : std::span(matrix.parts);
  for (const TextMatrix &part : parts)
    for (uint32_t block = 0; block < kBlocks; ++block) {
      // The part's output rows that lie in this block.
      const uint32_t begin = std::max(part.first, block * kBlock),
                     end = std::min(part.first + part.outputs, (block + 1) * kBlock);
      if (begin >= end) continue;
      const uint32_t row = begin - part.first, rows = end - begin;
      const ane::Surface &surface = weights_[set][block];
      const metal::MetalBuffer out = backend_.view(surface.buffer, uint64_t{begin - block * kBlock} * surface.strideBytes,
                                                   uint64_t{rows} * surface.strideBytes);
      // Four weights a thread.
      const metal::DispatchSize grid{rows * (WIDE_WIDTH / 4) / 256, 1, 1};
      if (part.trunkFormat) {
        const uint64_t rowBytes = part.trunkRowBytes();
        graph.add(std::string("ane_delta_stage_") + part.trunkFormat,
                  {backend_.view(part.values, row * rowBytes, rows * rowBytes), out}, grid, {256, 1, 1});
      } else {
        constexpr uint64_t scaleBytes = WIDE_WIDTH / 32 * 2;
        graph.add("ane_delta_stage_q8",
                  {backend_.view(part.values, uint64_t{row} * WIDE_WIDTH, uint64_t{rows} * WIDE_WIDTH),
                   backend_.view(part.scales, row * scaleBytes, rows * scaleBytes), out},
                  grid, {256, 1, 1});
      }
    }
}

void AneDelta::transposeIn(metal::CommandGraph &graph, const metal::MetalBuffer &input) const {
  graph.add("ane_delta_in", {input, input_.buffer}, AneDeltaParams{input_.strideBytes / 2, 0, WIDE_WIDTH},
            {rows_ / 32, WIDE_WIDTH / 32, 1}, {32, 8, 1});
}

void AneDelta::transposeOut(metal::CommandGraph &graph) const {
  for (uint32_t block = 0; block < kBlocks; ++block)
    graph.add("ane_delta_out", {outputs_[block].buffer, packed_},
              AneDeltaParams{outputs_[block].strideBytes / 2, block * kBlock, GDP_PACKED_WIDTH},
              {rows_ / 32, kBlock / 32, 1}, {32, 8, 1});
}

void AneDelta::begin(metal::CommandGraph &graph, uint32_t ordinal, const metal::MetalBuffer &input) {
  const uint32_t set = ordinal & 1;
  stage(graph, ordinal);
  transposeIn(graph, input);
  const uint64_t ready = handoff_.next(), middle = handoff_.next(), done = handoff_.next();
  graph.signal(handoff_.event(), ready);
  jobs_.push_back({set, 0, ready, middle});
  jobs_.push_back({set, 1, middle, done});
  joinValue_ = done;
  // The next layer's weights, staged beside this layer's evaluations.
  if (ordinal + 1 < layers_.size()) stage(graph, ordinal + 1);
}

void AneDelta::join(metal::CommandGraph &graph) {
  graph.wait(handoff_.event(), joinValue_);
  transposeOut(graph);
}

void AneDelta::prepare(metal::CommandGraph &graph) {
  for (uint32_t ordinal = 0; ordinal < layers_.size(); ++ordinal) stage(graph, ordinal);
  transposeIn(graph, packed_);
  transposeOut(graph);
  start();
}

metal::CommandTicket AneDelta::commit(const metal::CommandGraph &graph, metal::CommandCompletion completion) {
  const std::vector<Job> jobs = std::exchange(jobs_, {});
  auto completed = std::make_shared<std::atomic<bool>>(false);
  metal::CommandTicket ticket;
  try {
    ticket = backend_.submitCommandAsync(graph.command(), [completed, completion = std::move(completion)] {
      completed->store(true);
      completed->notify_all();
      if (completion) completion();
    });
  } catch (...) {
    handoff_.cancel("its Metal command was not submitted");
    throw;
  }
  completed_ = std::move(completed);
  committed_ = jobs.size();
  // Queued once the command is submitted, as AneFfn queues its own.
  for (const Job &job : jobs)
    handoff_.queue(job.ready, job.done,
                   [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
                     if (std::exchange(failNext_, false)) throw std::runtime_error("an injected fault");
                     program_->enqueue(*bindings_[job.set][job.block], event, wait, signal, std::move(report));
                   });
  return ticket;
}

bool AneDelta::finish() {
  if (!completed_) return true;
  completed_->wait(false);
  completed_.reset();
  if (!handoff_.finish()) {
    logWarning("Neural Engine delta projection off for this process (", handoff_.reason(),
               "); the GPU runs the command again.");
    return false;
  }
  served_ += committed_;
  return true;
}

} // namespace splash::ops
