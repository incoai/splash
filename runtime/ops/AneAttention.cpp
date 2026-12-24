#include "ops/AneAttention.hpp"

#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

using Element = ane::Surface::Element;

constexpr uint32_t kChannels = ANE_ATTENTION_CHANNELS, kOutputChannels = ANE_ATTENTION_OUTPUT_CHANNELS;
constexpr uint32_t kHeads = ANE_ATTENTION_KV_HEADS, kGroup = ANE_ATTENTION_GROUP, kDim = ANE_ATTENTION_HEAD_DIMENSION;
constexpr uint32_t kPiece = ANE_ATTENTION_PIECE_TOKENS, kPieces = ANE_ATTENTION_PIECES;
constexpr uint32_t kColumns = AneAttention::kMaximumRows * kGroup;
// The rows of the program's functions: a chunk takes the least that holds it.
constexpr std::array<uint32_t, 3> kFunctionRows{1024, 1536, 2048};
static_assert(kFunctionRows.front() == AneAttention::kMinimumRows && kFunctionRows.back() == AneAttention::kMaximumRows);
static_assert(kColumns <= 16384, "Apple9's compiler takes dimensions up to 16,384");
// How long an evaluation may run once it may start (ane::Handoff). One takes
// 55 ms on an M3 Pro; a layer waits for kPieces of them.
constexpr auto kHandoffBound = std::chrono::seconds(1);
static_assert(kPieces * kHandoffBound < supervision::kGpuWaitLimit);
constexpr auto kProgramLimit = std::chrono::seconds(210);
// The most the program's output may differ from the CPU's, as the RMS of
// the difference relative to the output's: FP16 leaves about 0.1%.
constexpr double kMaximumError = 0.02;
// Every so many layers that could take a piece and took none, one takes one,
// so that a rate another process's work spoiled is measured again.
constexpr uint32_t kRetryLayers = 64;

template <class Surface> void eachSurface(Surface &&surface) {
  surface(kChannels, kColumns);
  for (uint32_t piece = 0; piece < kPieces; ++piece) {
    surface(kChannels, kPiece);
    surface(kChannels, kPiece);
    surface(kOutputChannels, kColumns);
  }
}

std::string functionName(uint32_t rows) { return "attention_full_" + std::to_string(rows); }

// One piece's attention of `rows` rows, the eight query heads of a KV head
// side by side along the columns: softmax(q^T k) over the piece, its
// probabilities' sum of the values, and each column's largest score and
// largest probability.
std::string function(uint32_t rows, const ane::Surface &queries, const ane::Surface &keys, const ane::Surface &values,
                     const ane::Surface &output) {
  const uint32_t columns = rows * kGroup;
  const auto shape = [](uint32_t a, uint32_t b, uint32_t c) {
    return "[1, " + std::to_string(a) + ", " + std::to_string(b) + ", " + std::to_string(c) + "]";
  };
  std::string body;
  const auto line = [&](const std::string &dimensions, const std::string &name, const std::string &expression) {
    body += "        tensor<fp16, " + dimensions + "> " + name + " = " + expression + ";\n";
  };
  const auto reshape = [&](const std::string &dimensions, const std::string &name, const std::string &from) {
    line(dimensions, name, "reshape(x = " + from + ", shape = tensor<int32, [4]>(" + dimensions + "))");
  };
  const auto input = [&](const std::string &name, uint32_t width) {
    line(shape(1, kChannels, width), name + "_t", "tensor_buffer_to_tensor<ios17>(input = " + name + "_in)");
    reshape(shape(kHeads, kDim, width), name, name + "_t");
  };
  const auto largest = [&](const std::string &name, const std::string &from) {
    line(shape(kHeads, columns, 1), name + "_c",
         "reduce_max(x = " + from + ", axes = tensor<int32, [1]>([3]), keep_dims = bool(true))");
    reshape(shape(1, kHeads, columns), name, name + "_c");
  };
  input("q", columns);
  input("k", kPiece);
  input("v", kPiece);
  line(shape(kHeads, columns, kPiece), "s",
       "matmul(transpose_x = bool(true), transpose_y = bool(false), x = q, y = k)");
  line(shape(kHeads, columns, kPiece), "p", "softmax(x = s, axis = int32(3))");
  line(shape(kHeads, kDim, columns), "o",
       "matmul(transpose_x = bool(false), transpose_y = bool(true), x = v, y = p)");
  reshape(shape(1, kChannels, columns), "rows", "o");
  largest("score", "s");
  largest("probability", "p");
  line(shape(1, kOutputChannels, columns), "yt",
       "concat(axis = int32(2), interleave = bool(false), values = (rows, score, probability))");
  body += "        " + output.bufferType(kOutputChannels, columns) +
          " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
          "strides = tensor<int64, [4]>(" + output.strides(kOutputChannels) + "));\n";
  return "    func " + functionName(rows) + "<ios18>(" + queries.bufferType(kChannels, columns) + " q_in, " +
         keys.bufferType(kChannels, kPiece) + " k_in, " + values.bufferType(kChannels, kPiece) + " v_in) {\n" + body +
         "    } -> (y);\n";
}

_Float16 *channel(const ane::Surface &surface, uint32_t index) {
  return reinterpret_cast<_Float16 *>(static_cast<uint8_t *>(surface.buffer.contents()) +
                                      uint64_t{index} * surface.strideBytes);
}

uint32_t halves(const ane::Surface &surface) { return surface.strideBytes / uint32_t{sizeof(_Float16)}; }

// A layer's times, which the events' notices write on their own thread.
double millisecondsBetween(AwakeClock::time_point from, AwakeClock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

} // namespace

struct AneAttention::Times final {
  struct Layer final {
    std::optional<AwakeClock::time_point> ready, split, done;
  };
  std::mutex mutex;
  std::vector<Layer> layers;
};

bool AneAttention::supports(const kv::Layout &layout) noexcept {
  return layout.format == kv::Format::Int8 && layout.isView() && layout.kvHeads == kHeads &&
         layout.headDimension == kDim && layout.pageKvHeads == 8 && layout.pageHeadDimension == 256;
}

bool AneAttention::enabled(Mode mode, const kv::Layout &layout, const DeviceCapabilities &device) noexcept {
  return mode == Mode::On ||
         (mode == Mode::Auto && layout.hasBaseView() && supports(layout.baseView()) && device.appleGpuFamily == 9);
}

uint64_t AneAttention::plannedBytes() {
  uint64_t bytes = alignUp(sizeof(uint32_t));
  eachSurface([&](uint32_t rows, uint32_t width) { bytes += ane::Surface::bytes(rows, width, Element::Float16); });
  return bytes;
}

uint32_t AneAttention::choose(uint32_t history, uint32_t rows, double piece, double token) noexcept {
  const auto gpu = [&](uint32_t pieces) { return token * rows * (history - pieces * kPiece + rows / 2.0); };
  uint32_t best = 0;
  double least = (1.0 - kLeastGain) * gpu(0);
  for (uint32_t pieces = 1; pieces <= std::min(history / kPiece, kPieces); ++pieces) {
    const double time = std::max(pieces * piece, gpu(pieces));
    if (time < least) best = pieces, least = time;
  }
  return best;
}

AneAttention::AneAttention(metal::MetalBackend &backend, std::function<bool()> interrupted)
    : backend_(backend), handoff_(backend, kHandoffBound), split_(backend.newSharedEvent()),
      times_(std::make_shared<Times>()) {
  std::vector<ane::Surface> made;
  eachSurface([&](uint32_t rows, uint32_t width) {
    made.push_back(ane::Surface::create(backend_, rows, width, Element::Float16));
    bytes_ += made.back().buffer.allocatedBytes();
  });
  queries_ = made[0];
  for (uint32_t piece = 0; piece < kPieces; ++piece) {
    keys_[piece] = made[1 + 3 * piece];
    values_[piece] = made[2 + 3 * piece];
    outputs_[piece] = made[3 + 3 * piece];
  }
  status_ = backend_.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "ane attention status");
  bytes_ += status_.allocatedBytes();
  *static_cast<uint32_t *>(status_.contents()) = 0;

  // A private attribute of the compiler, found in paoloanzn/ane-native #26: the
  // binary point of the accumulators. At 22 a piece's error on an M3 Pro falls
  // from 4.0% to under 0.1% of the CPU's output.
  std::string text = "program(1.3) [ANEBinaryPoint = int32(22)]\n{\n";
  for (const uint32_t rows : kFunctionRows) text += function(rows, queries_, keys_[0], values_[0], outputs_[0]);
  program_ = std::make_unique<ane::Program>(text + "}\n", ane::constantBlob(std::vector<_Float16>(64)),
                                            ane::Program::Limits{kProgramLimit, std::move(interrupted)});
  for (const uint32_t rows : kFunctionRows) {
    Function &made = functions_.emplace_back();
    made.rows = rows;
    const uint32_t procedure = program_->procedure(functionName(rows));
    for (uint32_t piece = 0; piece < kPieces; ++piece) {
      std::vector<ane::Surface> inputs;
      for (const std::string &name : program_->inputs(procedure)) {
        if (name != "q_in" && name != "k_in" && name != "v_in")
          throw std::logic_error("ANE attention program has an unknown input " + name);
        inputs.push_back(name == "q_in" ? queries_ : name == "k_in" ? keys_[piece] : values_[piece]);
      }
      made.pieces.push_back(program_->bind(procedure, inputs, outputs_[piece]));
    }
  }
  // Queries whose scores spread by about three, so that some keys weigh much
  // and most little.
  uint64_t state = 0x9e3779b97f4a7c15;
  const auto fill = [&](const ane::Surface &surface, uint32_t width, float scale) {
    for (uint32_t row = 0; row < kChannels; ++row)
      for (uint32_t column = 0; column < width; ++column) {
        state ^= state << 13, state ^= state >> 7, state ^= state << 17;
        channel(surface, row)[column] = _Float16(scale * (float(state >> 40) / 0x1p23F - 1.0F));
      }
  };
  fill(queries_, kColumns, 0.4F);
  fill(keys_[0], kPiece, 1.0F);
  fill(values_[0], kPiece, 1.0F);
  for (uint32_t index = 0; index < functions_.size(); ++index) check(functions_[index], index);
}

AneAttention::~AneAttention() = default;

// Runs the function twice over the first piece, the first time to load it,
// and compares two columns of each KV head with the CPU's.
void AneAttention::check(Function &function, uint32_t index) {
  const uint32_t last = function.rows * kGroup - 1;
  const std::array<uint32_t, 2> columns{0, last};
  for (uint32_t run = 0; run < 2; ++run) {
    for (uint32_t row = 0; row < kOutputChannels; ++row)
      for (const uint32_t column : columns)
        channel(outputs_[0], row)[column] = std::numeric_limits<_Float16>::quiet_NaN();
    const uint64_t ready = handoff_.next(), done = handoff_.next();
    queue(index, 0, ready, done);
    handoff_.event().signal(ready);
    const std::optional<ane::Handoff::Ran> ran = handoff_.finish();
    if (!ran) throw std::runtime_error("the Neural Engine did not run the attention: " + handoff_.reason());
    function.milliseconds = std::chrono::duration<double, std::milli>(ran->total).count();
  }
  double error = 0, square = 0;
  for (uint32_t head = 0; head < kHeads; ++head)
    for (const uint32_t column : columns) {
      std::vector<double> weights(kPiece);
      for (uint32_t d = 0; d < kDim; ++d) {
        const double query = channel(queries_, head * kDim + d)[column];
        const _Float16 *keys = channel(keys_[0], head * kDim + d);
        for (uint32_t token = 0; token < kPiece; ++token) weights[token] += query * double(keys[token]);
      }
      const double largest = *std::ranges::max_element(weights);
      double sum = 0;
      for (double &weight : weights) sum += weight = std::exp(weight - largest);
      const auto compare = [&](double value, double expected) {
        error += std::isfinite(value) ? (value - expected) * (value - expected) : INFINITY;
        square += expected * expected;
      };
      for (uint32_t d = 0; d < kDim; ++d) {
        const _Float16 *values = channel(values_[0], head * kDim + d);
        double expected = 0;
        for (uint32_t token = 0; token < kPiece; ++token) expected += weights[token] / sum * double(values[token]);
        compare(channel(outputs_[0], head * kDim + d)[column], expected);
      }
      const double score = channel(outputs_[0], kChannels + head)[column],
                   probability = channel(outputs_[0], kChannels + kHeads + head)[column];
      if (!(std::fabs(score - largest) <= kMaximumError * std::fabs(largest)) ||
          !(std::fabs(probability * sum - 1.0) <= 4 * kMaximumError))
        throw std::runtime_error("the Neural Engine computes other attention weights than the CPU");
    }
  if (!(std::sqrt(error / square) <= kMaximumError))
    throw std::runtime_error("the Neural Engine computes another attention than the CPU");
}

uint32_t AneAttention::functionOf(uint32_t rows) const {
  const auto found = std::ranges::find_if(functions_, [&](const Function &function) { return function.rows >= rows; });
  if (found == functions_.end()) throw std::invalid_argument("ANE attention has no function of the chunk's rows");
  return static_cast<uint32_t>(found - functions_.begin());
}

double AneAttention::pieceMilliseconds(uint32_t rows) const { return functions_[functionOf(rows)].milliseconds; }

void AneAttention::begin() {
  if (std::exchange(unfinished_, false)) {
    handoff_.cancel("a command it split did not finish");
    warnStopped();
  }
  jobs_.clear();
  begun_ = !handoff_.retired();
}

uint32_t AneAttention::pieces(uint32_t history, uint32_t rows) {
  const uint32_t most = std::min(history / kPiece, kPieces);
  if (!begun_ || !most || rows < kMinimumRows || rows > kMaximumRows) return 0;
  if (forced_) return std::min(*forced_, most);
  // Before the GPU's rate is known, one piece beside two or more teaches it.
  uint32_t pieces = token_ > 0.0 ? choose(history, rows, pieceMilliseconds(rows), token_) : most >= 3;
  if (!pieces && most >= 2 && ++passed_ % kRetryLayers == 0) pieces = 1;
  return pieces;
}

AttentionJoin AneAttention::add(metal::CommandGraph &graph, metal::MetalBuffer queries, uint32_t rows,
                                uint32_t chunkStride, const LaneTable &pageTable, SplashKvLayer kv, uint32_t pieces,
                                uint32_t left) {
  if (!begun_ || !pieces || pieces > kPieces || rows < kMinimumRows || rows > kMaximumRows || chunkStride < rows)
    throw std::invalid_argument("ANE attention does not take this chunk");
  requireBytes(queries, uint64_t{kHeads} * chunkStride * kGroup * kDim * sizeof(uint16_t), "ANE attention queries");
  Job job{.function = functionOf(rows), .pieces = pieces, .rows = rows, .left = left};
  graph.add("ane_attention_queries", {std::move(queries), queries_.buffer},
            AneAttentionQueryParams{rows, chunkStride, halves(queries_)},
            {kHeads, functions_[job.function].rows * kGroup / 32, 1}, {kDim, 1, 1});
  constexpr uint32_t kPages = kPiece / kv::kPageTokens;
  for (uint32_t piece = 0; piece < pieces; ++piece) {
    graph.add("ane_attention_piece", {keys_[piece].buffer, values_[piece].buffer},
              AneAttentionPieceParams{kv, piece * kPages, halves(keys_[piece])}, {kHeads, kPages, 1}, {kDim, 1, 1});
    graph.addresses(pageTable);
  }
  job.ready = handoff_.next();
  graph.signal(handoff_.event(), job.ready);
  for (uint32_t piece = 0; piece < pieces; ++piece) job.done[piece] = handoff_.next();
  job.split = ++splitValue_;
  jobs_.push_back(job);
  AttentionJoin join{.suffix = "_ane",
                     .buffers = {},
                     .params = {pieces, halves(outputs_[0])},
                     .before = [this, split = job.split, done = job.done[pieces - 1]](metal::CommandGraph &command) {
                       command.signal(split_, split);
                       command.wait(handoff_.event(), done);
                     }};
  for (const ane::Surface &output : outputs_) join.buffers.push_back(output.buffer);
  join.buffers.push_back(status_);
  return join;
}

void AneAttention::queue(uint32_t function, uint32_t piece, uint64_t ready, uint64_t done) {
  handoff_.queue(ready, done,
                 [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
                   if (std::exchange(failNext_, false)) throw std::runtime_error("a test failed it");
                   program_->enqueue(functions_[function].pieces[piece], event, wait, signal, std::move(report));
                 });
}

void AneAttention::commit() {
  begun_ = false;
  unfinished_ = !jobs_.empty();
  if (jobs_.empty()) return;
  // Notices of a command before, which finish() has read, find their own.
  times_ = std::make_shared<Times>();
  times_->layers.resize(jobs_.size());
  const auto note = [&](const metal::SharedEvent &event, uint64_t value, size_t layer, auto member) {
    event.notify(value, [times = times_, layer, member] {
      const AwakeClock::time_point now = AwakeClock::now();
      const std::lock_guard lock(times->mutex);
      times->layers[layer].*member = now;
    });
  };
  for (size_t layer = 0; layer < jobs_.size(); ++layer) {
    const Job &job = jobs_[layer];
    // Each evaluation starts once the one before it is done, so that the last
    // one's value says that all are.
    for (uint32_t piece = 0; piece < job.pieces; ++piece)
      queue(job.function, piece, piece ? job.done[piece - 1] : job.ready, job.done[piece]);
    note(handoff_.event(), job.ready, layer, &Times::Layer::ready);
    note(split_, job.split, layer, &Times::Layer::split);
    note(handoff_.event(), job.done[job.pieces - 1], layer, &Times::Layer::done);
  }
}

bool AneAttention::finish() {
  if (!std::exchange(unfinished_, false)) return true;
  const std::vector<Job> jobs = std::exchange(jobs_, {});
  const bool ran = handoff_.finish().has_value();
  if (std::exchange(*static_cast<uint32_t *>(status_.contents()), 0U) && ran)
    handoff_.retire("the Neural Engine's output was not finite");
  if (!ran || handoff_.retired()) {
    warnStopped();
    return false;
  }
  const auto learn = [](double &rate, double measured) {
    rate = rate > 0.0 ? 0.75 * rate + 0.25 * measured : measured;
  };
  const std::lock_guard lock(times_->mutex);
  for (size_t layer = 0; layer < jobs.size(); ++layer) {
    const Job &job = jobs[layer];
    const Times::Layer &times = times_->layers[layer];
    ++served_.layers;
    served_.pieces += job.pieces;
    if (times.ready && times.done && *times.done > *times.ready) {
      const double milliseconds = millisecondsBetween(*times.ready, *times.done);
      served_.aneMilliseconds += milliseconds;
      learn(functions_[job.function].milliseconds, milliseconds / job.pieces);
    }
    if (times.ready && times.split && *times.split > *times.ready) {
      const double milliseconds = millisecondsBetween(*times.ready, *times.split);
      served_.gpuMilliseconds += milliseconds;
      learn(token_, milliseconds / (double(job.rows) * (job.left + job.rows / 2.0)));
    }
  }
  return true;
}

void AneAttention::warnStopped() {
  if (std::exchange(warned_, true)) return;
  logWarning("Neural Engine attention split stopped (", handoff_.reason(),
             "); the GPU runs the prefill attention alone until the engine restarts.");
}

} // namespace splash::ops
