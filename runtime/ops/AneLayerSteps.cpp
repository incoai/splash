#include "ops/AneLayerSteps.hpp"

#ifdef SPLASH_ANE_INSTRUMENTATION
#include "ops/AneLayerStepsInstrumentation.hpp"
#endif

#include "Checked.hpp"
#include "AwakeClock.hpp"
#include "ane/Feed.hpp"
#include "metal/abi/AneFfn.h"
#include "ops/LoanPlaces.hpp"

#include <algorithm>
#include <array>
#ifdef SPLASH_ANE_INSTRUMENTATION
#include <atomic>
#endif
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kRows = ane_products::kRows;
// At most 10 evaluations are in flight; at most 4 output projections are in flight.
constexpr uint32_t kInFlight = 10, kOutputsInFlight = 4;
#ifdef SPLASH_ANE_INSTRUMENTATION
std::atomic<bool> failTakeArmed{false};
#endif

} // namespace

#ifdef SPLASH_ANE_INSTRUMENTATION
void AneLayerStepsInstrumentation::failNextTake() { failTakeArmed.store(true, std::memory_order_release); }
#endif

struct AneLayerSteps::Fed final {
  uint32_t layer = 0, step = 0; // or the output projection's place
  uint32_t function = 0;        // functionOf() its rows
  // Classifies products by their positions in AneLayers::source(); Products covers gate and up.
  enum class Kind { Products, Down, Output } kind = Kind::Down;
  // Turns completed after the destination place becomes free.
  uint32_t turns = 0;
  metal::SharedEvent ready, done;
  uint64_t wait = 0, signal = 0;
  ane::Handoff::Report report;
};

// Jobs can outlive a command because worker, window, client, and Metal threads retain the pass.
struct AneLayerSteps::Pass final {
  using Feed = ane::Feed<Fed>;
  // Keep output waits separate and ahead of product waits, since each step's output precedes its products.
  static constexpr uint32_t kOutputs = 0, kProducts = 1;
  std::shared_ptr<Feed> feed;
  std::atomic<uint32_t> loaded = 0, turned = 0;
  std::vector<std::atomic<uint32_t>> left; // evaluations a layer has to report
  std::mutex mutex;
  std::condition_variable changed;
  int turning = 0; // turns submitted and not over
  std::string failure;

  explicit Pass(uint32_t layers) : left(layers) {}
  void fail(const std::string &reason) {
    std::lock_guard lock(mutex);
    if (failure.empty()) failure = reason;
  }
  void look() noexcept { feed->look(); }
  void drop(bool unread) noexcept { feed->drop(unread); }
};

// Allocate the largest products first to leave the loan buffers with the smallest unused tails.
template <class MakeBuffer, class MakeSurface>
AneLayerSteps::Memory AneLayerSteps::allocate(const ane_products::Source &source, const Options &options, MakeBuffer &&buffer,
                                              MakeSurface &&surface) {
  using Element = ane::Surface::Element;
  const std::vector<ane_products::Product> &products = source.products();
  const ane_products::Product &pair = products.at(0), &down = products.at(1);
  Memory memory;
  memory.places.resize(std::min(options.places, options.steps));
  for (Place &place : memory.places) place.products = surface(pair.outputs, Element::Float16);
  for (Place &place : memory.places)
    for (const uint32_t width : down.segments) place.turned.push_back(surface(width, Element::Int8));
  if (products.size() > 2 && products[2].inputs() > pair.inputs())
    memory.outputCodes = buffer(uint64_t{kRows} * products[2].inputs(), "ane layer output codes");
  for (uint32_t step = 0; step < options.steps; ++step)
    memory.steps.push_back({surface(pair.inputs(), Element::Int8), surface(down.outputs, Element::Float16),
                            buffer(kRows * sizeof(uint16_t), "ane layer middle scales")});
  if (products.size() > 2)
    for (uint32_t place = 0; place < kOutputPlaces; ++place)
      memory.outputs.push_back({surface(products[2].inputs(), Element::Int8), surface(products[2].outputs, Element::Float16),
                                buffer(kRows * sizeof(uint16_t), "ane layer output scales")});
  for (Place &place : memory.places)
    place.peaks = buffer(uint64_t{pair.outputs / 2 / ANE_FFN_INTERMEDIATE_BLOCK} * kRows * sizeof(float), "ane layer peaks");
  return memory;
}

uint64_t AneLayerSteps::plannedBytes(const ane_products::Source &source, uint32_t layers, const Options &options,
                                     std::span<const uint64_t> loan) {
  uint64_t bytes = alignUp(ANE_FFN_INTERMEDIATE_BLOCK * sizeof(float)) + layers * alignUp(AneLayers::scaleBytes(source));
  if (source.products().size() > 2) bytes += alignUp(ANE_FFN_WIDE_BLOCK * sizeof(float));
  LoanPlaces places({loan.begin(), loan.end()});
  static_cast<void>(allocate(
      source, options,
      [&](uint64_t size, const char *) {
        if (!places.take(alignUp(size))) bytes += alignUp(size);
        return metal::MetalBuffer{};
      },
      [&](uint32_t rows, ane::Surface::Element element) {
        const uint64_t size = ane::Surface::bytes(rows, kRows, element);
        if (!places.take(size)) bytes += size;
        return ane::Surface{};
      }));
  return bytes;
}

AneLayerSteps::AneLayerSteps(metal::MetalBackend &backend, std::unique_ptr<AneLayers> layers, Options options,
                             std::chrono::nanoseconds bound)
    : backend_(backend), options_(options), layers_(std::move(layers)), products_(backend, bound),
      down_(backend, bound), outputs_(backend, bound) {
  if (!options_.steps || !options_.places) throw std::invalid_argument("steps of Neural Engine layers without a step or a place");
  const std::vector<ane_products::Product> &products = layers_->source().products();
  const ane_products::Product &pair = products.at(0), &down = products.at(1);
  if (pair.segments.size() != 1) throw std::invalid_argument("gate and up read their rows in several segments");
  for (uint32_t layer = 0; layer < layers_->layers(); ++layer)
    if (!layers_->kept(layer)) throw std::invalid_argument("layer " + std::to_string(layer) + " of the Neural Engine's is not kept");
  channels_ = pair.outputs / 2;
  downWidths_ = down.segments;
  const auto buffer = [&](uint64_t bytes, const char *label) {
    metal::MetalBuffer made = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    allocatedBytes_ += made.allocatedBytes();
    return made;
  };
  const std::vector<float> signs = aneRotationSigns(ANE_FFN_INTERMEDIATE_BLOCK);
  signs_ = buffer(signs.size() * sizeof(float), "ane layer signs");
  std::memcpy(signs_.contents(), signs.data(), signs.size() * sizeof(float));
  if (products.size() > 2) {
    const ane_products::Product &output = products[2];
    if (output.segments.size() != 1) throw std::invalid_argument("the output projection reads its rows in several segments");
    outputInputs_ = output.inputs();
    outputRows_ = output.outputs;
    const std::vector<float> wide = aneRotationSigns(ANE_FFN_WIDE_BLOCK);
    outputSigns_ = buffer(wide.size() * sizeof(float), "ane layer output signs");
    std::memcpy(outputSigns_.contents(), wide.data(), wide.size() * sizeof(float));
  }
  bound_.resize(layers_->layers());
  // Read scales before a command waits for them.
  for (uint32_t layer = 0; layer < layers_->layers(); ++layer) allocatedBytes_ += downScale(layer).allocatedBytes();
  window_ = std::make_shared<ane::Window>(
      layers_->layers(), options_.ahead,
      ane::Window::Service{[this](uint32_t layer) {
                             layers_->load(layer);
                             bind(layer);
                           },
                           [this](uint32_t layer) { layers_->unload(layer); }});
}

AneLayerSteps::~AneLayerSteps() {
  if (pass_) static_cast<void>(finish(true));
}

void AneLayerSteps::take(std::span<const metal::MetalBuffer> loan) {
  if (pass_ || !memory_.steps.empty()) throw std::logic_error("steps of Neural Engine layers given buffers they have");
  std::vector<uint64_t> sizes;
  for (const metal::MetalBuffer &lent : loan) sizes.push_back(lent.sizeBytes());
  LoanPlaces places(std::move(sizes));
  const auto lent = [&](uint64_t size) {
    const auto place = places.take(size);
    return place ? backend_.view(loan[place->first], place->second, size) : metal::MetalBuffer{};
  };
  uint64_t bytes = 0;
  Memory memory = allocate(
      layers_->source(), options_,
      [&](uint64_t size, const char *label) {
        if (metal::MetalBuffer view = lent(alignUp(size))) return view;
        metal::MetalBuffer made = backend_.allocateBuffer(size, metal::BufferStorage::Shared, label);
        bytes += made.allocatedBytes();
        return made;
      },
      [&](uint32_t rows, ane::Surface::Element element) {
        const metal::MetalBuffer view = lent(ane::Surface::bytes(rows, kRows, element));
        ane::Surface made = ane::Surface::create(backend_, rows, kRows, element, view);
        if (!view) bytes += made.buffer.allocatedBytes();
        return made;
      });
  for (Place &place : memory.places) {
    const uint64_t half = uint64_t{channels_} * place.products.strideBytes;
    place.gate = backend_.view(place.products.buffer, 0, half);
    place.up = backend_.view(place.products.buffer, half, half);
  }
#ifdef SPLASH_ANE_INSTRUMENTATION
  if (failTakeArmed.exchange(false, std::memory_order_acq_rel))
    throw std::runtime_error("injected layer step allocation failure");
#endif
  memory_ = std::move(memory);
  memoryBytes_ = bytes;
  allocatedBytes_ += bytes;
}

void AneLayerSteps::drop() {
  if (pass_ || !settled() || window_->loadedPrograms())
    throw std::logic_error("steps of Neural Engine layers give back buffers in use");
  // Bindings retain surfaces, and each surface retains its backing buffer.
  for (Bound &bound : bound_) bound = {};
  memory_ = {};
  allocatedBytes_ -= std::exchange(memoryBytes_, 0);
}

// Runs on the window thread before any work for this layer is queued.
void AneLayerSteps::bind(uint32_t layer) {
  Bound &bound = bound_[layer];
  if (!bound.products.empty()) return;
  const auto bindings = [&](std::vector<ane::Program::Binding> &bound, Fed::Kind kind, std::span<const ane::Surface> surfaces,
                            const ane::Surface &output) {
    const auto product = static_cast<uint32_t>(kind);
    const ane::Program &program = layers_->program(layer, product);
    for (const uint32_t rows : layers_->source().rows()) {
      const uint32_t procedure = program.procedure(layers_->source().functionFor(product, rows));
      std::vector<ane::Surface> inputs;
      for (const std::string &input : program.inputs(procedure)) inputs.push_back(surfaces[std::stoul(input.substr(1))]);
      bound.push_back(program.bind(procedure, inputs, output));
    }
  };
  for (uint32_t step = 0; step < memory_.steps.size(); ++step) {
    const Place &place = memory_.places[step % memory_.places.size()];
    bindings(bound.products, Fed::Kind::Products, {&memory_.steps[step].input, 1}, place.products);
    bindings(bound.down, Fed::Kind::Down, place.turned, memory_.steps[step].partial);
  }
  for (const OutputPlace &place : memory_.outputs) bindings(bound.outputs, Fed::Kind::Output, {&place.input, 1}, place.partial);
}

uint32_t AneLayerSteps::functionOf(uint32_t rows) const {
  const std::vector<uint32_t> &all = layers_->source().rows();
  const auto least = std::ranges::lower_bound(all, rows);
  if (!rows || least == all.end()) throw std::invalid_argument("rows no Neural Engine layer takes");
  return static_cast<uint32_t>(least - all.begin());
}

void AneLayerSteps::submitTurn(const Job &job, uint64_t product, uint64_t freed) {
  const Step &step = memory_.steps[job.step];
  const Place &place = memory_.places[job.step % memory_.places.size()];
  // Rows are rounded up to whole threadgroups for both kernels.
  const uint32_t rows = (job.rows + ANE_FFN_TURNED_ROWS - 1) / ANE_FFN_TURNED_ROWS * ANE_FFN_TURNED_ROWS;
  const uint32_t units = channels_ / ANE_FFN_INTERMEDIATE_BLOCK,
                 stride = place.products.strideBytes / uint32_t{sizeof(uint16_t)};
  metal::CommandGraph graph;
  graph.add("ane_ffn_turn",
            {place.gate, place.up, layers_->scales(job.layer, AneLayers::Matrix::Gate),
             layers_->scales(job.layer, AneLayers::Matrix::Up), job.tokenScale, signs_, place.peaks},
            AneFfnTurnParams{stride, rows}, {rows / ANE_FFN_TURN_ROWS, units, 1},
            {ANE_FFN_TURN_THREADS, 1, 1});
  uint32_t channel = 0;
  for (size_t k = 0; k < downWidths_.size(); ++k) {
    const ane::Surface &segment = place.turned[k];
    graph.add("ane_ffn_turned_int8", {place.gate, segment.buffer, step.middle, place.peaks},
              AneFfnTurnedParams{channel, stride, segment.strideBytes, units, rows},
              {rows / ANE_FFN_TURNED_ROWS, downWidths_[k] / ANE_FFN_TURNED_CHANNELS, 1}, {ANE_FFN_TURNED_ROWS / 4, 16, 1});
    channel += downWidths_[k];
  }
  std::vector<std::pair<metal::SharedEvent, uint64_t>> waits{{products_.done(), product}};
  if (freed) waits.emplace_back(down_.done(), freed);
  const auto count = [pass = pass_](int by) {
    std::lock_guard lock(pass->mutex);
    pass->turning += by;
    pass->changed.notify_all();
  };
  count(1);
  try {
    backend_.submitAside({graph.dispatches(), waits, down_.ready(), job.turned, [pass = pass_, count](bool ran) {
                             if (!ran) pass->fail("the GPU's turn of a product failed");
                             ++pass->turned;
                             pass->look();
                             count(-1);
                           }});
  } catch (...) {
    count(-1);
    throw;
  }
}

void AneLayerSteps::begin() {
  clearJobs();
  if (pass_) static_cast<void>(finish(true));
}

uint64_t AneLayerSteps::add(metal::CommandGraph &graph, uint32_t layer, uint32_t step, uint32_t rows,
                            metal::MetalBuffer tokenScale) {
  if (layer >= layers_->layers() || step >= memory_.steps.size() || !rows || rows > kRows)
    throw std::invalid_argument("a step no Neural Engine layer takes");
  // The first layer starts loading before the command runs; its remaining layers load while it is encoded.
  if (!layer) wake();
  const uint64_t packed = products_.next(), turned = down_.next(), done = down_.next();
  graph.signal(products_.ready(), packed);
  jobs_.push_back({layer, step, rows, packed, turned, done, std::move(tokenScale)});
  return done;
}

void AneLayerSteps::addOutput(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &attention,
                              const metal::MetalBuffer &scratch, uint32_t rows) {
  if (!outputs()) throw std::logic_error("Neural Engine layers without an output projection are given one");
  if (layer >= layers_->layers() || !rows || rows > kRows)
    throw std::invalid_argument("an attention output no Neural Engine layer takes");
  if (!layer) wake();
  if (outputJobs_.size() - outputsJoined_ == kOutputPlaces)
    throw std::logic_error("an attention output is handed over before the one whose place it takes was joined");
  const auto at = static_cast<uint32_t>(outputJobs_.size() % kOutputPlaces);
  const OutputPlace &place = memory_.outputs[at];
  const metal::MetalBuffer &codes = memory_.outputCodes ? memory_.outputCodes : scratch;
  if (attention.sizeBytes() < uint64_t{rows} * outputInputs_ * sizeof(uint16_t) ||
      codes.sizeBytes() < uint64_t{rows} * outputInputs_)
    throw std::invalid_argument("an attention output's rows lie outside their buffer");
  graph.add("ane_ffn_rotate_wide", {attention, outputSigns_, codes, place.tokenScale}, AneFfnRotateParams{outputInputs_},
            {rows, 1, 1}, {ANE_FFN_WIDE_THREADS, 1, 1});
  graph.add("ane_ffn_pack", {codes, place.input.buffer}, AneFfnPackParams{outputInputs_, 0, place.input.strideBytes},
            {(rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE, outputInputs_ / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
  const uint64_t packed = outputs_.next(), done = outputs_.next();
  graph.signal(outputs_.ready(), packed);
  outputJobs_.push_back({layer, at, rows, packed, done});
}

void AneLayerSteps::joinOutput(metal::CommandGraph &graph, metal::MetalBuffer output, metal::MetalBuffer status) {
  if (outputsJoined_ == outputJobs_.size()) throw std::logic_error("an attention output is joined that was not handed over");
  const OutputJob &job = outputJobs_[outputsJoined_++];
  const OutputPlace &place = memory_.outputs[job.place];
  if (output.sizeBytes() < uint64_t{job.rows} * outputRows_ * sizeof(uint16_t))
    throw std::invalid_argument("an attention output's projected rows lie outside their buffer");
  graph.wait(outputs_.done(), job.done);
  graph.add("ane_ffn_join_projection",
            {std::move(output), place.partial.buffer, layers_->scales(job.layer, AneLayers::Matrix::Output), place.tokenScale,
             std::move(status)},
            AneFfnProductParams{outputRows_, place.partial.strideBytes / uint32_t{sizeof(uint16_t)}, job.rows, 0},
            {(job.rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE, outputRows_ / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
}

void AneLayerSteps::clearJobs() noexcept {
  jobs_.clear();
  outputJobs_.clear();
  outputsJoined_ = 0;
}

ane::Handoff::Report AneLayerSteps::reporting(uint32_t layer, bool output, ane::Handoff::Report report) {
  return [pass = pass_, window = std::weak_ptr(window_), layer, output, report = std::move(report)](bool success) {
    if (--pass->left[layer] == 0)
      if (const std::shared_ptr<ane::Window> held = window.lock()) held->ended(layer);
    report(success);
    pass->feed->ended(success, output ? Pass::kOutputs : Pass::kProducts);
  };
}

void AneLayerSteps::queue(const Job &job, bool products, uint64_t ready, uint64_t done, uint32_t turns) {
  (products ? products_ : down_).queue(ready, done, [&](const metal::SharedEvent &waited, uint64_t wait, const metal::SharedEvent &raised,
                                                       uint64_t signal, ane::Handoff::Report report) {
    pass_->feed->add({job.layer, job.step, functionOf(job.rows), products ? Fed::Kind::Products : Fed::Kind::Down, turns, waited, raised, wait,
                      signal, reporting(job.layer, false, std::move(report))},
                     Pass::kProducts);
  });
}

void AneLayerSteps::queue(const OutputJob &job) {
  outputs_.queue(job.packed, job.done, [&](const metal::SharedEvent &waited, uint64_t wait, const metal::SharedEvent &raised,
                                           uint64_t signal, ane::Handoff::Report report) {
    pass_->feed->add({job.layer, job.place, functionOf(job.rows), Fed::Kind::Output, 0, waited, raised, wait, signal,
                      reporting(job.layer, true, std::move(report))},
                     Pass::kOutputs);
  });
}

void AneLayerSteps::start(bool followed) {
  if (outputsJoined_ != outputJobs_.size()) throw std::logic_error("a command starts with an attention output it did not join");
  const std::vector<Job> jobs = std::exchange(jobs_, {});
  const std::vector<OutputJob> outputs = std::exchange(outputJobs_, {});
  clearJobs();
  if (jobs.empty() && outputs.empty()) return;
  if (pass_) throw std::logic_error("steps of Neural Engine layers begin before the last command's finished");
  pass_ = std::make_shared<Pass>(layers_->layers());
  for (const Job &job : jobs) pass_->left[job.layer] += 2;
  for (const OutputJob &job : outputs) ++pass_->left[job.layer];
  const auto loaded = [pass = pass_.get()](const Fed &next) { return next.layer < pass->loaded.load(); };
  pass_->feed = std::make_shared<Pass::Feed>(
      [this](const Fed &next) {
        const Bound &bound = bound_[next.layer];
        const auto &bindings = next.kind == Fed::Kind::Output     ? bound.outputs
                               : next.kind == Fed::Kind::Products ? bound.products
                                                                  : bound.down;
        layers_->program(next.layer, static_cast<uint32_t>(next.kind)).enqueue(bindings[next.step * layers_->source().rows().size() + next.function], next.ready, next.wait, next.done, next.signal, next.report);
      },
      std::vector<Pass::Feed::Line>{
          {kOutputsInFlight, loaded},
          {kInFlight, [pass = pass_.get(), loaded](const Fed &next) { return loaded(next) && next.turns <= pass->turned.load(); }}});
  try {
    window_->start({[pass = pass_, window = window_.get()](uint32_t layer) {
                      if (!pass->left[layer]) window->ended(layer);
                      pass->loaded = layer + 1;
                      pass->look();
                    },
                    [pass = pass_](const std::string &reason) {
                      pass->fail("a layer of the Neural Engine's did not load: " + reason);
                      pass->drop(false);
                    },
                    followed,
                    [pass = pass_](uint32_t layer) { return pass->left[layer] != 0; }});
    for (const OutputJob &job : outputs) queue(job);
    std::vector<uint32_t> turns(memory_.places.size());
    std::vector<uint64_t> downs(memory_.places.size());
    uint32_t count = 0;
    for (const Job &job : jobs) {
      const size_t place = job.step % memory_.places.size();
      const uint64_t product = products_.next();
      queue(job, true, job.packed, product, turns[place]);
      submitTurn(job, product, downs[place]);
      queue(job, false, job.turned, job.done, 0);
      turns[place] = ++count;
      downs[place] = job.done;
    }
  } catch (const std::exception &error) {
    pass_->fail(error.what());
    retire(error.what());
    pass_->drop(false);
  }
}

std::optional<ane::Handoff::Ran> AneLayerSteps::finish(bool discard) {
  clearJobs();
  if (!pass_) return ane::Handoff::Ran{};
  ane::Handoff::Ran ran;
  bool good = true;
  for (ane::Handoff *const handoff : {&products_, &down_, &outputs_}) {
    const std::optional<ane::Handoff::Ran> own = handoff->finish();
    good &= own.has_value();
    if (!own) continue;
    ran.total += own->total;
    ran.longest = std::max(ran.longest, own->longest);
  }
  if (!good) retire(reason());
  pass_->drop(discard);
  {
    std::unique_lock lock(pass_->mutex);
    if (!pass_->changed.wait_until(lock, AwakeClock::now() + std::chrono::seconds(2),
                                   [&] { return !pass_->turning; })) {
      turnsLost_ = true;
      if (pass_->failure.empty()) pass_->failure = "the GPU's turns of products did not end";
    }
    if (!pass_->failure.empty()) {
      if (failure_.empty()) failure_ = pass_->failure;
      good = false;
    }
  }
  if (!good) retire(reason());
  if (!good || discard) {
    window_->halt();
    if (idle()) window_->rest();
  }
  pass_.reset();
  return good ? std::optional(ran) : std::nullopt;
}

void AneLayerSteps::giveUp() {
  if (!pass_) return;
  pass_->drop(true);
  outputs_.giveUp();
  products_.giveUp();
  down_.giveUp();
}

void AneLayerSteps::retire(const std::string &reason) {
  for (ane::Handoff *const handoff : {&products_, &down_, &outputs_}) handoff->retire(reason);
}

void AneLayerSteps::cancel(const std::string &reason) {
  clearJobs();
  retire(reason);
  static_cast<void>(finish(true));
}

std::string AneLayerSteps::reason() const {
  if (!failure_.empty()) return failure_;
  for (const ane::Handoff *const handoff : {&products_, &down_, &outputs_})
    if (const std::string own = handoff->reason(); !own.empty()) return own;
  return {};
}

void AneLayerSteps::rest() {
  if (pass_) throw std::logic_error("Neural Engine layers rest while a command runs");
  window_->halt();
  window_->rest();
}

} // namespace splash::ops
