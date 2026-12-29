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

  // Creates a surface over whole pages of `memory`, when supplied, or over owned memory. The surface is valid only
  // while those pages remain allocated.
  [[nodiscard]] static Surface create(metal::MetalBackend &backend, uint32_t rows, uint32_t width,
                                      Element element, const metal::MetalBuffer &memory = {});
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
  // A cached program whose source and blob remain on disk, but whose compiled model is not loaded. The first `load()`
  // throws if the service no longer holds the compilation. A kept key names all program dependencies and selects the
  // files' directory.
  struct Kept final {
    std::string key;
  };
  Program(std::string_view mil, std::span<const uint8_t> weights, const Kept &kept, Limits limits,
          const std::filesystem::path &cache);
  Program(const Kept &kept, Limits limits, const std::filesystem::path &cache);
  // Removes the kept program's files and the service's compiled copy, which retains the weights after files are
  // removed. No Program for this key may remain. Removes files even if the service is unavailable, then throws its
  // error.
  static void discard(const Kept &kept, Limits limits, const std::filesystem::path &cache);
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

  // Queues an evaluation after `waited` reaches `wait`, then raises `signalled` to `signal` on success. Throws if
  // unbound, unloaded, or unable to queue; then `done` is not called. Otherwise `done` runs at most once with the
  // service result, on a service thread or before `enqueue()` returns. A service that never reports never calls it.
  void enqueue(const Binding &binding, const metal::SharedEvent &waited, uint64_t wait,
               const metal::SharedEvent &signalled, uint64_t signal, std::function<void(bool)> done);
  // Starts once `event` reaches `wait` and raises it to `signal`, unless the evaluation fails. `done` gets
  // whether it ran, on a thread of the service's or before enqueue() returns; the caller ignores all but the first
  // report, and any for an enqueue() that threw.
  void enqueue(const Binding &binding, const metal::SharedEvent &event, uint64_t wait, uint64_t signal,
               std::function<void(bool)> done) {
    enqueue(binding, event, wait, event, signal, std::move(done));
  }

  // No evaluation may be in flight. The service keeps the compilation.
  void unload(Limits limits);
  // Loads the service's compilation under `limits`; does nothing if loaded. Throws and leaves it unloaded if procedures
  // differ from the constructor or first kept-program load. If the service lost the compilation, recompiles from the
  // files only when `compiling` is true; otherwise throws `not compiled`. Returns true if it compiled.
  bool load(Limits limits, bool compiling = false);
  // Checks whether the service holds the compilation, recompiling from files if absent. Returns true when it
  // recompiles.
  [[nodiscard]] bool compiled(Limits limits);
  bool compile(Limits limits);

private:
  struct Impl;
  static std::shared_ptr<Impl> made();
  void construct(std::string_view mil, std::span<const uint8_t> weights, const std::string &key,
                 const std::filesystem::path &cache);
  // Shared with the work this program queues on the service's queue.
  std::shared_ptr<Impl> impl_;
  Limits limits_;
};

// A line kept beside the compiled programs under `key`; macOS may clear the directory.
[[nodiscard]] std::optional<std::string> recall(std::string_view key) noexcept;
bool remember(std::string_view key, std::string_view line) noexcept;

} // namespace splash::ane
