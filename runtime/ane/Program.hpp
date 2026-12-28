#pragma once

#include "AwakeClock.hpp"
#include "metal/MetalBackend.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace splash::ane {

// An IOSurface the GPU and the Neural Engine share, each row padded to 64 bytes, and the Metal buffer over it.
struct Surface final {
  enum class Element : uint8_t { Float16, Int8 };

  [[nodiscard]] static Surface create(metal::MetalBackend &backend, uint32_t rows, uint32_t width,
                                      Element element);
  // rowBytes() with the padding, bytes() in whole pages.
  [[nodiscard]] static uint32_t rowBytes(uint32_t width, Element element) noexcept;
  [[nodiscard]] static uint64_t bytes(uint32_t rows, uint32_t width, Element element) noexcept;

  [[nodiscard]] static const char *milType(Element element) noexcept;
  // The MIL strides of the leading `rows` rows, and the tensor_buffer type of their leading `width` elements.
  [[nodiscard]] std::string strides(uint32_t rows) const;
  [[nodiscard]] std::string bufferType(uint32_t rows, uint32_t width) const;

  std::shared_ptr<void> surface;
  metal::MetalBuffer buffer;
  Element element = Element::Float16;
  uint32_t strideBytes = 0;
};

// A blob of one fp16 constant: MIL's BLOBFILE(path = string("@model_path/weights.bin"), offset = kConstantOffset).
inline constexpr uint64_t kConstantOffset = 64;
[[nodiscard]] std::vector<uint8_t> constantBlob(std::span<const _Float16> values);

// Throws if macOS names no per-user cache directory.
[[nodiscard]] std::filesystem::path cacheDirectory();

// Why no Program can run in this process, none when one can; compiles nothing.
[[nodiscard]] std::optional<std::string> unavailable();

// The Neural Engines of this Mac, which run evaluations of two programs at once: two on an Ultra. One where macOS does
// not say.
[[nodiscard]] uint32_t engines() noexcept;

// Limits::interrupted() ended the wait: the caller stopped, the service did not fail.
class Interrupted final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The service failed to compile, load or evaluate a program; not a timeout or a missing interface.
class Refused final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// A MIL program loaded on the Neural Engine through the private AppleNeuralEngine client. Its
// functions share one allocation for intermediate values, sized by the largest.
class Program final {
public:
  // The service's work for the process runs on one queue, so a wait covers what was queued before it.
  // Work whose caller stopped waiting still runs to its end.
  struct Limits final {
    AwakeClock::duration limit;
    std::function<bool()> interrupted;
  };

  // Keeps the source and `weights` in `cache` under the service's key, so that later processes load without compiling.
  Program(std::string_view mil, std::span<const uint8_t> weights, Limits limits,
          const std::filesystem::path &cache = cacheDirectory());
  // Does not throw; an unload whose wait ended stays queued.
  ~Program();
  Program(const Program &) = delete;
  Program &operator=(const Program &) = delete;

  [[nodiscard]] uint32_t procedure(std::string_view function) const;
  // In the order bind() takes their surfaces.
  [[nodiscard]] const std::vector<std::string> &inputs(uint32_t procedure) const;

  // A procedure over fixed surfaces, which it keeps alive; copies share it.
  class Binding final {
  private:
    struct State;
    explicit Binding(std::shared_ptr<const State> state) : state_(std::move(state)) {}
    std::shared_ptr<const State> state_;
    friend class Program;
  };
  [[nodiscard]] Binding bind(uint32_t procedure, std::span<const Surface> inputs, const Surface &output) const;

  // Starts once `event` reaches `wait` and raises it to `signal`, unless the evaluation fails. `done` gets
  // whether it ran, on a thread of the service's or before enqueue() returns; the caller ignores all but the first
  // report, and any for an enqueue() that threw.
  void enqueue(const Binding &binding, const metal::SharedEvent &event, uint64_t wait, uint64_t signal,
               std::function<void(bool)> done);

  // No evaluation may be in flight. The service keeps the compilation.
  void unload(Limits limits);
  // Never compiles: throws, leaving the program unloaded, if the service no longer holds the compilation.
  void load(Limits limits);

private:
  struct Impl;
  // Shared with the work this program queues on the service's queue.
  std::shared_ptr<Impl> impl_;
  Limits limits_;
};

// A line kept beside the compiled programs under `key`; macOS may clear the directory.
[[nodiscard]] std::optional<std::string> recall(std::string_view key) noexcept;
bool remember(std::string_view key, std::string_view line) noexcept;

} // namespace splash::ane
