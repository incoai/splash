#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/AneAttention.h"
#include "ops/PagedAttention.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace splash::ops {

// The Neural Engine's share of a prompt chunk's attention over a long
// history, in Gemma 4 26B-A4B's full layers. It takes the oldest pieces of
// the history, ANE_ATTENTION_PIECE_TOKENS committed tokens each, which every
// row of the chunk sees whole, so that it needs no mask; the GPU's splits run
// the rest of the history and the chunk beside it, and the reduce joins its
// outputs as further splits. The GPU writes the chunk's queries and the
// pieces' keys and values into FP16 surfaces for each layer and chunk, a
// small part of what a piece costs, so that nothing is kept between
// commands.
//
// The pieces a layer gives it follow both agents' measured rates, so that
// they end together: the Neural Engine's from the check at construction and
// each of its evaluations since, the GPU's from the time its splits beside
// them took. None where that gains less than kLeastGain.
//
// Any failure of the Neural Engine's work stops the split for the life of the
// process: finish() then reports the command's results unusable, and the
// caller runs it again, which the GPU computes alone (ops::AneFfn does the
// same for the dense FFN, on a hand-off of its own).
// ponytail: commands of one sequence only, and the program stays loaded while
// the engine is idle; both when the split has shown its gain on the model.
class AneAttention final {
public:
  // --ane-attention: auto takes the split on the GPU family it was measured on.
  enum class Mode : uint8_t { Off, On, Auto };
  static constexpr uint32_t kMinimumRows = 1024, kMaximumRows = SPLASH_PREFILL_TOKEN_BUDGET;
  static constexpr double kLeastGain = 0.05;

  // Whether `mode` splits the full layers of the model's `layout` on `device`:
  // On always, which the runtime refuses for a layout the split does not take.
  [[nodiscard]] static bool enabled(Mode mode, const kv::Layout &layout, const DeviceCapabilities &device) noexcept;
  // Whether the split takes full layers of `layout`: INT8 pages with Gemma
  // 4's view of 2 KV heads of 512.
  [[nodiscard]] static bool supports(const kv::Layout &layout) noexcept;
  // The memory a split allocates.
  [[nodiscard]] static uint64_t plannedBytes();
  // The pieces of `history` tokens that end a chunk of `rows` rows earliest,
  // where the Neural Engine takes `piece` ms for one and the GPU `token` ms
  // for a history token's scores of a row.
  [[nodiscard]] static uint32_t choose(uint32_t history, uint32_t rows, double piece, double token) noexcept;

  // Compiles the program, and checks and times each of its functions on
  // synthetic keys, values and queries. Throws std::runtime_error where the
  // Neural Engine does not run it or computes other values.
  explicit AneAttention(metal::MetalBackend &backend, std::function<bool()> interrupted = {});
  ~AneAttention();
  AneAttention(const AneAttention &) = delete;
  AneAttention &operator=(const AneAttention &) = delete;

  // Starts encoding a command that commit() submits the evaluations of. A
  // graph encoded without it takes no pieces.
  void begin();
  // The pieces the Neural Engine takes of `history` committed tokens beside a
  // chunk of `rows` rows; 0: the GPU runs the layer alone.
  [[nodiscard]] uint32_t pieces(uint32_t history, uint32_t rows);
  // Gives the Neural Engine the first `pieces` pieces of the history
  // `pageTable` holds, for a chunk of `rows` staged `queries` (addProjection,
  // `chunkStride` rows a KV head), the GPU's splits running the `left`
  // tokens after them: the join PagedAttention::addAttention takes for those.
  [[nodiscard]] AttentionJoin add(metal::CommandGraph &graph, metal::MetalBuffer queries, uint32_t rows,
                                  uint32_t chunkStride, const LaneTable &pageTable, SplashKvLayer kv,
                                  uint32_t pieces, uint32_t left);
  // Queues the evaluations of the command begun, once it is submitted.
  void commit();
  // After the command completed: whether its results stand.
  [[nodiscard]] bool finish();

  struct Served final {
    uint64_t layers = 0, pieces = 0;
    // The Neural Engine's time over its pieces and the GPU's over its splits
    // beside them.
    double aneMilliseconds = 0.0, gpuMilliseconds = 0.0;
  };
  [[nodiscard]] const Served &served() const noexcept { return served_; }
  // The rates choose() takes at `rows` rows: ms a piece, and ms a history
  // token and row (0 until measured).
  [[nodiscard]] double pieceMilliseconds(uint32_t rows) const;
  [[nodiscard]] double tokenMilliseconds() const noexcept { return token_; }
  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  [[nodiscard]] std::string reason() const { return handoff_.reason(); }

  // For tests: every layer takes `pieces` pieces, as many as its history
  // holds; and the next evaluation fails to start.
  void force(std::optional<uint32_t> pieces) noexcept { forced_ = pieces; }
  void failNext() noexcept { failNext_ = true; }

private:
  // The function of `rows` rows (a chunk takes the least that holds its own),
  // over each piece's surfaces, and its time.
  struct Function final {
    uint32_t rows = 0;
    std::vector<ane::Program::Binding> pieces;
    double milliseconds = 0.0;
  };
  // A layer's evaluations, one after another from `ready` on, evaluation i
  // done at done[i], and the event value of the end of the GPU's splits.
  struct Job final {
    uint32_t function = 0, pieces = 0, rows = 0, left = 0;
    uint64_t ready = 0, split = 0;
    std::array<uint64_t, ANE_ATTENTION_PIECES> done{};
  };
  struct Times;

  [[nodiscard]] uint32_t functionOf(uint32_t rows) const;
  void queue(uint32_t function, uint32_t piece, uint64_t ready, uint64_t done);
  void check(Function &function, uint32_t index);
  void warnStopped();

  metal::MetalBackend &backend_;
  ane::Surface queries_;
  std::array<ane::Surface, ANE_ATTENTION_PIECES> keys_, values_, outputs_;
  metal::MetalBuffer status_;
  uint64_t bytes_ = 0;
  std::unique_ptr<ane::Program> program_;
  std::vector<Function> functions_;
  ane::Handoff handoff_;
  // Raised by the GPU as its splits of a layer end: apart from the
  // hand-off's, whose value the Neural Engine may have raised past them.
  metal::SharedEvent split_;
  uint64_t splitValue_ = 0;
  std::vector<Job> jobs_;
  std::shared_ptr<Times> times_;
  double token_ = 0.0;
  Served served_;
  std::optional<uint32_t> forced_;
  uint32_t passed_ = 0;
  bool begun_ = false, unfinished_ = false, failNext_ = false, warned_ = false;
};

} // namespace splash::ops
