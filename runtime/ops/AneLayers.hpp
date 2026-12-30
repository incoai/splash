#pragma once

#include "ane/Program.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/AneFfn.h"
#include "ops/AneProducts.hpp"
#include "ops/Weights.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::ops {

[[nodiscard]] std::vector<float> aneRotationSigns(uint32_t count);

// For each layer, the Neural Engine programs hold gate and up products over rotated hidden inputs, then down products
// over the selected channels. An optional output program projects attention rows. Programs load and unload together.
// The service reads each program file twice when it exceeds spare page cache. On Muse Glimmer, a 395 MB file took
// 94–185 ms; 245 MB and 150 MB files took 38 ms and 24 ms. Weights are written once per model beside row scales. Each
// result uses its row scale and the token input scale.
class AneLayers final {
public:
  struct Layer final {
    const Projection *gate = nullptr, *up = nullptr, *down = nullptr, *output = nullptr;
  };
  enum class Matrix : uint8_t { Gate, Up, Down, Output };
  struct Options final {
    uint32_t channels = 0;
    uint32_t inputBlock = ANE_FFN_INPUT_BLOCK;
  };

  // Returns why these layers and options cannot make programs, or null when supported.
  [[nodiscard]] static const char *unsupported(std::span<const Layer> layers, const Options &options);

  AneLayers(metal::MetalBackend &backend, std::span<const Layer> layers, Options options, std::string_view model,
            std::filesystem::path directory, ane::Program::Limits limits);

  [[nodiscard]] uint32_t layers() const noexcept { return static_cast<uint32_t>(layers_.size()); }
  [[nodiscard]] const ane_products::Source &source() const noexcept { return source_; }
  // Returns per-layer disk use for weights and service-compiled copies; 34 Muse Glimmer layers with 395 MB of weights
  // used 25.7 GB.
  [[nodiscard]] uint64_t layerBytes() const noexcept;
  // Reserve 16 GB free: below about 11.6 GB macOS clears caches until 14.8 GB is free, including compiled layers.
  static constexpr uint64_t kDiskReserve = 16'000'000'000;
  // True when layer files match these programs; macOS may still have cleared its compiled copy. mend() or load()
  // rebuilds it.
  [[nodiscard]] bool kept(uint32_t layer) const;
  [[nodiscard]] bool hasForeignPrograms() const;
  // Recompiles kept layers whose compiled copies macOS cleared, returning the count. Throws before compiling if
  // `available` free bytes would leave less than kDiskReserve.
  uint32_t mend(uint64_t available);
  // Writes weights and compiles the layer, leaving its program unloaded. Holds two copies of the weights in memory
  // during the build.
  void build(uint32_t layer);
  // Removes a layer's files and the service's compiled copy.
  void forget(uint32_t layer);
  static uint32_t clear(const std::filesystem::path &directory, const ane::Program::Limits &limits);

  // Loads and unloads kept layer programs from one thread at a time. Rebuilds cleared compiled copies at most
  // kMostRemade times per object lifetime; if disk space stays low, load() throws after repeated clears. A failed load
  // leaves no programs loaded.
  static constexpr uint32_t kMostRemade = 8;
  void load(uint32_t layer);
  void unload(uint32_t layer);
  // Returns the loaded program for `product`; its bindings remain valid after unload.
  [[nodiscard]] ane::Program &program(uint32_t layer, uint32_t product) const;
  // Returns a kept layer's row scales, loading them from disk on first use. Gate and up scales follow channel order.
  [[nodiscard]] metal::MetalBuffer scales(uint32_t layer, Matrix matrix);
  [[nodiscard]] static uint64_t scaleBytes(const ane_products::Source &source) noexcept;

private:
  struct Planes final {
    explicit Planes(const Projection &projection);
    std::array<metal::MetalBuffer, 3> buffers;
    uint32_t groups = 0, format = 0;
  };
  struct Part final {
    Matrix matrix;
    uint32_t scaleRow, row, rows, input, width, begin, count, block;
    uint64_t offset;
  };
  // A program file contains the products beginning at `first`.
  struct File final {
    uint32_t first = 0;
    ane_products::Source source;
  };
  static constexpr uint32_t kFiles = 2;
  [[nodiscard]] static ane_products::Source sourceOf(std::span<const Layer> layers, const Options &options);
  [[nodiscard]] static std::array<File, kFiles> filesOf(const ane_products::Source &source);
  // Parts of a constant's weights stored in `file`.
  [[nodiscard]] std::vector<Part> partsOf(const File &file, const ane_products::Constant &constant) const;
  [[nodiscard]] uint32_t scaleRows() const noexcept;
  [[nodiscard]] std::filesystem::path scaleFile(uint32_t layer) const;
  void checked(uint32_t layer) const;
  [[nodiscard]] std::string key(uint32_t layer, uint32_t file) const;
  using Programs = std::array<std::unique_ptr<ane::Program>, kFiles>;
  // The programs opened for a layer.
  Programs &opened(uint32_t layer);

  metal::MetalBackend &backend_;
  const Options options_;
  const ane_products::Source source_;
  const std::array<File, kFiles> files_;
  const std::array<std::string, kFiles> texts_; // each file's
  const std::filesystem::path directory_;
  const ane::Program::Limits limits_;
  uint32_t hidden_ = 0, intermediate_ = 0, attention_ = 0;
  std::vector<std::array<std::optional<Planes>, 4>> layers_;
  std::vector<std::string> keys_;
  std::vector<Programs> programs_;
  std::vector<metal::MetalBuffer> scales_;
  uint32_t remade_ = 0;
};

} // namespace splash::ops
