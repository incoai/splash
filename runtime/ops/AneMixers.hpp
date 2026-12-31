#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "ops/AneSplit.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

// The input projections of a prompt's mixers on the Neural Engine, each whole, and in longer commands their output
// projections. A command runs as two to four chunks, and while the GPU runs one chunk's layer the engine projects
// another's rows, so neither waits where the engine ends within that work. In fp16, whose rounding is within the
// projections' bf16 output's.
class AneMixers final : public AneSplit {
public:
  // Commands of outputRows() or more, and all that two chunks do not hold, run in three or four with the output
  // projections there too; shorter ones run in two with the inputs alone.
  static constexpr uint32_t kChunks = 4, kMinimumRows = 512;
  enum class Side : uint8_t { Input, Output };
  static constexpr uint32_t kSides = 2;
  static constexpr uint32_t kMaximumRows = kChunks * SPLASH_PREFILL_TOKEN_BUDGET;
  // Each chunk hands a layer over once a side, and each time ends a command buffer.
  static constexpr uint32_t kMostOutputLayers = metal::MetalBackend::kMaximumCommandBuffers / (kSides * kChunks);
  // The most rows of a command of two chunks, and the least of one with the outputs.
  static constexpr uint32_t kPairRows = 2 * SPLASH_PREFILL_TOKEN_BUDGET, kLeastOutputRows = 3 * kMinimumRows;
  // A chunk runs on the smallest function that holds its rows.
  static constexpr std::array<uint32_t, 6> kFunctionRows{256, 512, 768, 1024, 1536, SPLASH_PREFILL_TOKEN_BUDGET};
  // Each program projects half of the output channels: an Ultra runs them on its two Neural Engines, and one engine
  // takes no longer for two halves than for the whole.
  static constexpr uint32_t kPrograms = 2;
  // A function multiplies its input in 2, 4 or 8 equal segments of at most kSegmentInputs values and adds them: the
  // engine slows on wider ones. An M3 Ultra's two take 2,560 values in 22% less time in two than whole, and 6,144 in
  // 21% less in four than in two.
  static constexpr uint32_t kSegmentInputs = 1536, kMostSegments = 8;
  [[nodiscard]] static constexpr uint32_t segmentsOf(uint32_t inputs) noexcept {
    uint32_t segments = 2;
    while (segments < kMostSegments && inputs / segments > kSegmentInputs) segments *= 2;
    return segments;
  }

  // Takes commands of `minimumRows` rows or more. Compiles and loads until `interrupted` (ane::Interrupted).
  // `outputs` are the mixers' output projections, a layer each; empty leaves them on the GPU.
  AneMixers(metal::MetalBackend &backend, std::span<const Projection *const> layers, uint32_t minimumRows,
            std::function<bool()> interrupted, std::span<const Projection *const> outputs = {});
  ~AneMixers() override { settle(); }
  [[nodiscard]] AneMixers *mixers() noexcept override { return this; }

  // Why the split does not take the mixers' projections `layers` of `side`, or null when it does.
  [[nodiscard]] static const char *unsupported(std::span<const Projection *const> layers, Side side = Side::Input);
  [[nodiscard]] static uint64_t plannedBytes(std::span<const Projection *const> layers,
                                             std::span<const Projection *const> outputs = {});
  // Tells calibrations apart by the projections' shapes and formats and by the Int8Activations of `linear`.
  [[nodiscard]] static std::string calibrationKey(std::span<const Projection *const> layers, const Linear &linear,
                                                  std::span<const Projection *const> outputs = {});

  [[nodiscard]] double largestShare() const noexcept override { return 1.0; }
  [[nodiscard]] uint32_t minimumRows() const noexcept override { return minimumRows_; }
  // Without the outputs a longer command than two chunks' would gain nothing.
  [[nodiscard]] uint32_t mostRows() const noexcept override {
    return takesOutputs() && outputRows_ <= kMaximumRows ? kMaximumRows : kPairRows;
  }
  // Commands of `rows` rows or more take the outputs too, as then do all longer than kPairRows; none do where `rows`
  // passes kMaximumRows.
  void setOutputRows(uint32_t rows) noexcept {
    outputRows_ = rows > kMaximumRows ? rows : std::clamp(rows, kLeastOutputRows, kPairRows + 1);
  }
  [[nodiscard]] uint32_t outputRows() const noexcept { return outputRows_; }
  void setMinimumRows(uint32_t rows);
  // An even part of them, in whole attention tiles and engine tiles, so that no chunk waits long for another.
  [[nodiscard]] uint32_t firstStepRows(uint32_t rows) const override;
  // The chunks a command of `rows` rows is cut into. Lanes that end a chunk short of its room may add one.
  [[nodiscard]] uint32_t chunksOf(uint32_t rows) const noexcept {
    constexpr uint32_t chunk = SPLASH_PREFILL_TOKEN_BUDGET;
    return takesOutputs() && rows >= outputRows_ ? std::max(3u, (rows + chunk - 1) / chunk) : 2;
  }
  // Whether the layers of a command of `rows` rows in `chunks` chunks may take turns.
  [[nodiscard]] bool takesChunks(uint32_t rows, size_t chunks) const noexcept {
    return chunksOf(rows) == 2 ? chunks == 2 : chunks > 2 && chunks <= kChunks;
  }
  [[nodiscard]] bool takesOutputs() const noexcept { return !sides_[1].layers.empty(); }
  bool begin(uint32_t rows) override;

  // Starts the engine on a chunk's `rows` normalized rows for `layer`. The chunks hand each layer over in turn.
  void hand(metal::CommandGraph &graph, uint32_t layer, uint32_t chunk, const metal::MetalBuffer &normalized,
            uint32_t rows, Side side = Side::Input);
  // Whether hand() started the engine on the chunk's rows and take() has not read them.
  [[nodiscard]] bool handed(uint32_t chunk, Side side = Side::Input) const {
    return sides_[size_t(side)].pending.at(chunk).has_value();
  }
  // Waits for the engine and writes the projection's rows, onto the `residual` rows where given.
  void take(metal::CommandGraph &graph, uint32_t chunk, const metal::MetalBuffer &projected, Side side = Side::Input,
            const metal::MetalBuffer &residual = {});

  // Checks every function against `linear`'s projection, overwriting the buffers, and returns the largest error.
  // Throws ane::Refused, which stops the split, if that passes its bound or the engine's work fails.
  [[nodiscard]] double verify(const Linear &linear, const metal::MetalBuffer &normalized,
                              const metal::MetalBuffer &projected, const LinearScratch &scratch,
                              Side side = Side::Input);

private:
  // A program's output channels of a layer.
  struct Part final {
    uint32_t first = 0, channels = 0;
  };
  struct Memory final {
    std::array<metal::MetalBuffer, kChunks> scales;
    // By chunk, then segment.
    std::array<std::vector<ane::Surface>, kChunks> inputs;
    // By program, then chunk, or weight set and segment.
    std::array<std::array<ane::Surface, kChunks>, kPrograms> outputs;
    std::array<std::array<std::vector<ane::Surface>, 2>, kPrograms> weights;
  };
  struct Pending final {
    uint32_t layer = 0, rows = 0;
    std::array<uint64_t, kPrograms> done{};
  };
  // Bound by weight set and chunk. `loaded` is its program's place in programs_. Those of a row count share one, as
  // after 10 s without use macOS takes the longer to map a function, the more its program has: 22 ms with 16 on an M3
  // Ultra, 4 with 2, and a prompt uses eight or more.
  struct Function final {
    uint32_t program = 0, channels = 0, rows = 0, copy = 0, loaded = 0, procedure = 0;
    std::array<std::vector<ane::Program::Binding>, 2> bindings;
  };

  // The value of a lane's event once the weights of a layer lie in their set.
  struct Staged final {
    uint32_t layer = 0, lane = 0;
    uint64_t ready = 0;
  };
  // The input projections of the layers' mixers, or their output projections.
  struct Half final {
    std::vector<Projection> layers;
    // The Neural Engine takes fp16 values under 2^-14 for zero, so each layer's weights are multiplied by its factor,
    // and the join divides by it.
    std::vector<float> factors;
    uint32_t inputs = 0, segments = 0, firstLane = 0;
    // A program holds kMostInFlight evaluations in flight: the layers take turns over as many copies as that needs.
    uint32_t copies = 1;
    Memory memory;
    std::vector<Function> functions;
    std::array<std::optional<Pending>, kChunks> pending;
    // What this command staged last.
    std::optional<Staged> staged;
  };
  [[nodiscard]] static Part partOf(const Projection &projection, uint32_t program) noexcept;
  // plannedBytes() counts these allocations, and the constructor makes them.
  template <class MakeBuffer, class MakeSurface>
  [[nodiscard]] static Memory allocate(std::span<const Projection *const> layers, MakeBuffer &&buffer,
                                       MakeSurface &&surface);
  [[nodiscard]] static std::string source(const Half &half, uint32_t channels, uint32_t rows, uint32_t copy);
  // The smallest that holds `rows` rows of the program's channels.
  [[nodiscard]] static const Function &function(const Half &half, uint32_t program, uint32_t channels, uint32_t rows,
                                                uint32_t copy);
  void addWeights(metal::CommandGraph &graph, const Half &half, uint32_t layer) const;
  // The power of two that lifts a layer's weights as far as no sum of a row's products passes fp16's range.
  [[nodiscard]] float factorOf(const Half &half, uint32_t layer, const metal::MetalBuffer &peaks) const;
  void requireJoined() const override;
  // A side's surfaces and scales, and its functions' bindings over them: all the split holds but the status word.
  void freeElastic() noexcept override;
  void allocateElastic() override;
  // Returns the bytes.
  uint64_t allocate(Half &half);
  void bind(Half &half);

  void prepare(Half &half, std::span<const Projection *const> layers, const std::function<bool()> &interrupted);

  // Until a start times both (setOutputRows), only the commands that two chunks do not hold take the outputs.
  uint32_t minimumRows_, outputRows_ = kPairRows + 1;
  // Of the command being encoded.
  uint32_t commandChunks_ = 2;
  std::array<Half, kSides> sides_;
};

} // namespace splash::ops
