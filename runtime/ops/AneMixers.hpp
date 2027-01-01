#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "ops/AneSplit.hpp"
#include "ops/Linear.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

// The input projections of a prompt's mixers on the Neural Engine, each whole. A command runs as two chunks, and while
// the GPU runs one chunk's layer the engine projects the other's next mixer input, so neither waits where the engine
// ends within a layer. In fp16, whose rounding is within the projections' bf16 output's.
class AneMixers final : public AneSplit {
public:
  static constexpr uint32_t kChunks = 2, kMinimumRows = 512;
  static constexpr uint32_t kMaximumRows = kChunks * SPLASH_PREFILL_TOKEN_BUDGET;
  // A chunk runs on the smallest function that holds its rows.
  static constexpr std::array<uint32_t, 6> kFunctionRows{256, 512, 768, 1024, 1536, SPLASH_PREFILL_TOKEN_BUDGET};
  static_assert(kFunctionRows.front() * kChunks <= kMinimumRows, "half the least rows fill the least function");
  // Each program projects half of the output channels: an Ultra runs them on its two Neural Engines, and one engine
  // takes no longer for two halves than for the whole.
  static constexpr uint32_t kPrograms = 2;
  // The input halves a function multiplies apart and adds: an M3 Ultra's Neural Engines take a 2,560-value input in
  // 24% less time so, and no Mac measured prefills slower with it.
  static constexpr uint32_t kSegments = 2;

  // Takes commands of `minimumRows` rows or more. Compiles and loads until `interrupted` (ane::Interrupted).
  AneMixers(metal::MetalBackend &backend, std::span<const Projection *const> layers, uint32_t minimumRows,
            std::function<bool()> interrupted);
  ~AneMixers() override { settle(); }
  [[nodiscard]] AneMixers *mixers() noexcept override { return this; }

  // Why the split does not take the mixers' input projections `layers`, or null when it does.
  [[nodiscard]] static const char *unsupported(std::span<const Projection *const> layers);
  [[nodiscard]] static uint64_t plannedBytes(std::span<const Projection *const> layers);
  // Tells calibrations apart by the projections' shapes and formats and by the Int8Activations of `linear`.
  [[nodiscard]] static std::string calibrationKey(std::span<const Projection *const> layers, const Linear &linear);

  [[nodiscard]] double largestShare() const noexcept override { return 1.0; }
  [[nodiscard]] uint32_t minimumRows() const noexcept override { return minimumRows_; }
  [[nodiscard]] uint32_t mostRows() const noexcept override { return kMaximumRows; }
  void setMinimumRows(uint32_t rows);
  // Half of them, in whole attention tiles and engine tiles, so that neither chunk waits long for the other.
  [[nodiscard]] uint32_t firstStepRows(uint32_t rows) const override;
  bool begin(uint32_t rows) override;

  // Starts the engine on a chunk's `rows` normalized rows for `layer`. The chunks hand each layer over in turn.
  void hand(metal::CommandGraph &graph, uint32_t layer, uint32_t chunk, const metal::MetalBuffer &normalized,
            uint32_t rows);
  // Whether hand() started the engine on the chunk's rows and take() has not read them.
  [[nodiscard]] bool handed(uint32_t chunk) const { return pending_.at(chunk).has_value(); }
  // Waits for the engine and writes the projection's rows.
  void take(metal::CommandGraph &graph, uint32_t chunk, const metal::MetalBuffer &projected);

  // Checks every function against `linear`'s projection, overwriting the buffers, and returns the largest error.
  // Throws ane::Refused, which stops the split, if that passes its bound or the engine's work fails.
  [[nodiscard]] double verify(const Linear &linear, const metal::MetalBuffer &normalized,
                              const metal::MetalBuffer &projected, const LinearScratch &scratch);

private:
  // A program's output channels of a layer.
  struct Part final {
    uint32_t first = 0, channels = 0;
  };
  struct Memory final {
    metal::MetalBuffer status;
    std::array<metal::MetalBuffer, kChunks> scales;
    // By chunk, then segment.
    std::array<std::array<ane::Surface, kSegments>, kChunks> inputs;
    // By program, then chunk, or weight set and segment.
    std::array<std::array<ane::Surface, kChunks>, kPrograms> outputs;
    std::array<std::array<std::array<ane::Surface, kSegments>, 2>, kPrograms> weights;
  };
  struct Pending final {
    uint32_t layer = 0, rows = 0;
    std::array<uint64_t, kPrograms> done{};
  };
  // Bound by weight set and chunk. `loaded` is its program's place in programs_. Those of a row count share one, as
  // after 10 s without use macOS takes the longer to map a function, the more its program has: 22 ms with 16 on an M3
  // Ultra, 4 with 2, and a prompt uses four or more.
  struct Function final {
    uint32_t program = 0, channels = 0, rows = 0, loaded = 0;
    std::array<std::vector<ane::Program::Binding>, 2> bindings;
  };

  [[nodiscard]] static Part partOf(const Projection &projection, uint32_t program) noexcept;
  // plannedBytes() counts these allocations, and the constructor makes them.
  template <class MakeBuffer, class MakeSurface>
  [[nodiscard]] static Memory allocate(std::span<const Projection *const> layers, MakeBuffer &&buffer,
                                       MakeSurface &&surface);
  [[nodiscard]] std::string source(uint32_t channels, uint32_t rows) const;
  // The smallest that holds `rows` rows of the program's channels.
  [[nodiscard]] const Function &function(uint32_t program, uint32_t channels, uint32_t rows) const;
  void addWeights(metal::CommandGraph &graph, uint32_t layer) const;
  // The power of two that lifts a layer's weights as far as no sum of a row's products passes fp16's range.
  [[nodiscard]] float factorOf(uint32_t layer, const metal::MetalBuffer &peaks) const;
  void requireJoined() const override;

  std::vector<Projection> layers_;
  // The Neural Engine takes fp16 values under 2^-14 for zero, so each layer's weights are multiplied by its factor, and
  // the join divides by it.
  std::vector<float> factors_;
  uint32_t inputs_, minimumRows_;
  Memory memory_;
  std::vector<Function> functions_;
  std::array<std::optional<Pending>, kChunks> pending_;
};

} // namespace splash::ops
