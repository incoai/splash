#pragma once

#include "Supervision.hpp"
#include "metal/Allocation.hpp"
#include "metal/DeviceCapabilities.hpp"
#include "metal/InlineVector.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef __OBJC__
@class NSError;
#endif

namespace splash::metal {

enum class BufferStorage {
  Shared,
  Private,
};

// An Addressed buffer is reached only through its GPU address in a table, which must name it (setTableReach).
enum class BufferReach {
  Bound,
  Addressed,
};

class MetalBackend;
class CommandTicket;

// A cheap reference to a backend-owned allocation. Views keep the base allocation alive.
class MetalBuffer final {
public:
  MetalBuffer();
  ~MetalBuffer();
  MetalBuffer(const MetalBuffer &);
  MetalBuffer &operator=(const MetalBuffer &);
  MetalBuffer(MetalBuffer &&) noexcept;
  MetalBuffer &operator=(MetalBuffer &&) noexcept;

  [[nodiscard]] explicit operator bool() const noexcept;
  [[nodiscard]] uint64_t sizeBytes() const noexcept;
  // Of the whole base allocation; its views all report the same.
  [[nodiscard]] uint64_t allocatedBytes() const noexcept;
  [[nodiscard]] BufferStorage storage() const noexcept;
  // Null for private buffers and for released memory.
  [[nodiscard]] void *contents() const noexcept;
  // Throws past this view's last byte.
  [[nodiscard]] MetalBuffer from(uint64_t offsetBytes) const;
  // Only an Addressed buffer has one; zero for released memory. Commands reach it only through a table that names it.
  [[nodiscard]] uint64_t gpuAddress() const;
  // The same allocation and range; never reads the contents.
  [[nodiscard]] bool sameView(const MetalBuffer &other) const noexcept;
  [[nodiscard]] bool overlaps(const MetalBuffer &other, uint64_t bytes) const noexcept {
    return overlaps(other, bytes, bytes);
  }
  [[nodiscard]] bool overlaps(const MetalBuffer &other, uint64_t bytes, uint64_t otherBytes) const noexcept;

private:
  struct Impl;
  explicit MetalBuffer(std::shared_ptr<Impl> impl);

  std::shared_ptr<Impl> impl_;

  friend class MetalBackend;
};

// An event that another agent, such as the Neural Engine, waits on or signals. Signal it with rising values only.
class SharedEvent final {
public:
  SharedEvent();
  ~SharedEvent();
  SharedEvent(const SharedEvent &);
  SharedEvent &operator=(const SharedEvent &);
  SharedEvent(SharedEvent &&) noexcept;
  SharedEvent &operator=(SharedEvent &&) noexcept;

  [[nodiscard]] explicit operator bool() const noexcept;
  // An id<MTLSharedEvent>.
  [[nodiscard]] void *nativeHandle() const noexcept;
  void signal(uint64_t value) const noexcept;
  // Runs `callback` once at `value`, on a serial queue of the backend, never within notify(). It must not throw.
  void notify(uint64_t value, std::function<void()> callback) const;

private:
  struct Impl;
  explicit SharedEvent(std::shared_ptr<Impl> impl);

  std::shared_ptr<Impl> impl_;

  friend class MetalBackend;
};

struct DispatchSize {
  uint64_t x = 1;
  uint64_t y = 1;
  uint64_t z = 1;
};

struct BufferBinding {
  uint32_t index = 0;
  MetalBuffer buffer;
};

// The data need only stay valid until submit() returns.
struct BytesBinding {
  uint32_t index = 0;
  const void *data = nullptr;
  uint64_t sizeBytes = 0;
};

// A grid that an earlier dispatch of the same command may write: three uint32 threadgroup counts, 4-byte aligned.
struct IndirectGrid {
  MetalBuffer buffer;
  uint64_t offsetBytes = 0;
};

// Up to these counts a dispatch's bindings stay inline, so that encoding allocates nothing.
inline constexpr size_t kInlineBufferBindings = 20;
inline constexpr size_t kInlineBytesBindings = 2;
// Metal's limit for setBytes, which carries a parameter struct or an address table of at most 512 addresses.
inline constexpr uint64_t kBytesArgumentLimit = 4096;
// Buffers a dispatch reaches by GPU address, read at encode time, so that one restored elsewhere is still found.
struct AddressTable {
  uint32_t index = 0;
  std::shared_ptr<const std::vector<MetalBuffer>> buffers; // none when null
  bool writes = false;
};

struct ComputeDispatch {
  std::string pipelineName;
  InlineVector<BufferBinding, kInlineBufferBindings> buffers;
  InlineVector<BytesBinding, kInlineBytesBindings> bytes;
  // Overrides `threadgroups`, which then only bounds the grid.
  DispatchSize threadgroups;
  DispatchSize threadsPerThreadgroup;
  IndirectGrid indirectThreadgroups = {};
  AddressTable addresses = {};
  // Function constants at indices 0 up; there is one pipeline per name and values.
  std::vector<uint32_t> constants = {};
  // Runs beside the dispatches before it, back to the last without this mark; every other one waits for all before it.
  bool beside = false;
};

// On the host clock: from the end of the GPU work before the step to its start, its work, and to the next GPU start.
struct HostStepTiming {
  double pickupSeconds = 0.0;
  double workSeconds = 0.0;
  double resumeSeconds = 0.0;
  // When the GPU work before the step ended, in AwakeClock seconds.
  double reachedSeconds = 0.0;
};

// Awake keeps one GPU thread spinning through the step, which pays only for steps as short as the GPU's wake-up.
enum class HostStepGpu : uint8_t {
  Idle,
  Awake,
};

// Orders a command against the CPU or another agent. A signal arrives even when the work before it fails. Metal fails
// the command on a Wait unmet after supervision::kGpuWaitLimit; a host step's work may take longer. The work behind a
// Hold is encoded with the rest and goes to the GPU once CommandTicket::proceed() was called; a command has at most one.
struct EventStep {
  enum class Kind : uint8_t { Signal, Wait, Host, Hold };

  // The step comes after this many of the command's dispatches.
  size_t before = 0;
  // Unused by a host step and a Hold.
  SharedEvent event;
  uint64_t value = 0;
  Kind kind = Kind::Signal;
  // A host step's CPU work, on a backend thread. It must not call the backend, and must own what it touches, as it may
  // run after submission or wait() threw. Once earlier work failed it is skipped, but later GPU work still runs.
  std::function<void()> work{};
  // On Metal's completion thread, only if the command succeeded; must not throw. A Hold's pickup is proceed().
  std::function<void(const HostStepTiming &)> timed{};
  HostStepGpu gpu = HostStepGpu::Idle;
  // Runs after the GPU work behind the step was let go, perhaps after the command completed; must not throw.
  std::function<void()> then{};
  // How many dispatches after the step run beside its work. They may not touch a 128-byte line of `writes`, nor write
  // what the work reads; the work after the step must use what they write, as nothing else orders it after them.
  size_t beside = 0;
  std::vector<MetalBuffer> writes{};
};

// In submission order; events by their `before`. A command's second part (MetalBackend::submitCommandPartsAsync) may
// name with `ready` the end of host work whose results its dispatches read, such as reads begun before it was built. It
// runs once, on the submitting thread, before any buffer of the part is committed, so that what it writes is visible to
// all of them, and, but for a part that event steps split, behind the part's encoding, which the work then overlaps.
struct Command {
  std::span<const ComputeDispatch> dispatches;
  std::span<const EventStep> events;
  std::function<void()> ready{};
};

struct CommandTiming {
  // From the GPU start of the first command buffer to the end of the last, waits between them included.
  double gpuSeconds = 0.0;
  double wallSeconds = 0.0;
  // Of a command split at signals, its buffers' times, waits included.
  std::vector<double> bufferSeconds{};
};

// Destroying or replacing an unfinished ticket waits for the GPU. If the watchdog gives up, wait() throws
// MetalBackendError and the completion handler keeps the allocations.
class CommandTicket final {
public:
  CommandTicket();
  ~CommandTicket();
  CommandTicket(const CommandTicket &) = delete;
  CommandTicket &operator=(const CommandTicket &) = delete;
  CommandTicket(CommandTicket &&) noexcept;
  CommandTicket &operator=(CommandTicket &&) noexcept;

  [[nodiscard]] bool ready() const noexcept;
  // The thread that submitted the command only: lets the work behind its Hold go, as wait() and the ticket's end do.
  void proceed() noexcept;
  [[nodiscard]] CommandTiming wait();

private:
  struct State;
  explicit CommandTicket(std::shared_ptr<State> state);

  std::shared_ptr<State> state_;

  friend class MetalBackend;
};

using CommandCompletion = std::function<void()>;

[[nodiscard]] inline uint64_t allocationDelta(uint64_t before, uint64_t after) {
  if (after < before)
    throw std::logic_error("Metal allocation accounting moved backwards");
  return after - before;
}

struct MetalMemoryStats {
  // Live base buffers of this backend; views add nothing.
  uint64_t allocatedBytes = 0;
  uint64_t peakAllocatedBytes = 0;

  // All of the process's Metal memory. Outside the backend's buffers it is only as fresh as the last sample.
  uint64_t deviceCurrentAllocatedBytes = 0;
  uint64_t devicePeakAllocatedBytes = 0;
};

#ifdef __OBJC__
[[nodiscard]] bool commandOutOfMemory(NSError *error) noexcept;
#endif

// Loads no kernels and allocates nothing, so an unsupported Mac can be refused before a download.
[[nodiscard]] DeviceCapabilities probeDeviceCapabilities();

// Without progress, in time the Mac is awake.
inline constexpr double kCommandTimeoutSeconds =
    std::chrono::duration<double>(supervision::kCommandTimeout).count();
inline constexpr double kResidencyKeepAliveSeconds = 600.0;
static_assert(kCommandTimeoutSeconds > 0.0 && kResidencyKeepAliveSeconds > 0.0);

// One command in flight, and behind it at most one tail. One thread submits, allocates, names tables' reach and looks
// up pipelines; checkHealth, healthy, unhealthyReason, memoryStats and commandInFlight may run on any thread.
class MetalBackend final {
public:
  // What the queue holds. A command takes one, one more for each signal and Hold, and one to three for each host step.
  static constexpr uint32_t kMaximumCommandBuffers = 512;
  // Buffers stay wired for the keep-alive after the last command; infinite: for the backend's life.
  explicit MetalBackend(std::string metallibPath,
                        double residencyKeepAliveSeconds = kResidencyKeepAliveSeconds,
                        double commandTimeoutSeconds = kCommandTimeoutSeconds);
  ~MetalBackend();
  // Runs before allocations, given the bytes one takes, and submissions; may throw to stop the start.
  void setOperationGuard(std::function<void(uint64_t bytes)> guard);
  // Polled while a ticket waits; true gives the wait up and marks the backend unhealthy, for a shutdown.
  void setWaitInterrupt(std::function<bool()> shuttingDown);
  void checkOperation(uint64_t bytes = 0) const;
  // Refuses new submissions; committed commands still finish.
  void stop() noexcept;

  MetalBackend(const MetalBackend &) = delete;
  MetalBackend &operator=(const MetalBackend &) = delete;
  MetalBackend(MetalBackend &&) = delete;
  MetalBackend &operator=(MetalBackend &&) = delete;

  [[nodiscard]] const DeviceCapabilities &capabilities() const noexcept;

  // The buffer stays wired from its allocation until the keep-alive passes without a command, as macOS would otherwise
  // compress it. A command makes resident only the memory it uses.
  [[nodiscard]] MetalBuffer
  allocateBuffer(uint64_t bytes, BufferStorage storage,
                 std::string_view label,
                 BufferReach reach = BufferReach::Bound);
  // As allocateBuffer, but without memory until restoreMemory.
  [[nodiscard]] MetalBuffer
  reserveBuffer(uint64_t bytes, BufferStorage storage,
                std::string_view label,
                BufferReach reach = BufferReach::Bound);
  // Whole pages of another agent's memory, not copied; `owner` lives as long as the buffer. releaseMemory refuses it.
  [[nodiscard]] MetalBuffer wrapSharedMemory(void *address, uint64_t bytes,
                                             std::shared_ptr<void> owner,
                                             std::string_view label);

  [[nodiscard]] MetalBuffer view(const MetalBuffer &base, uint64_t offsetBytes,
                                 uint64_t lengthBytes) const;
  // Starts at 0; its callbacks run on this backend's event queue.
  [[nodiscard]] SharedEvent newSharedEvent();

  // Only while no command is in flight. A restore changes the views' GPU address and leaves the contents undefined.
  void releaseMemory(const MetalBuffer &buffer);
  void restoreMemory(const MetalBuffer &buffer);
  // All of them or none. Throws MetalAllocationError, naming `what`, when the admission is refused.
  void restoreMemory(std::span<const MetalBuffer> buffers, const AllocationAdmission &admit,
                     std::string_view what);
  // Names the Addressed buffers whose addresses these bytes of `table` hold, so that encoders make them resident. Call
  // it again whenever the entries change; it holds the buffers weakly.
  void setTableReach(const MetalBuffer &table, std::span<const MetalBuffer> reached);

  // Waits for the GPU.
  [[nodiscard]] CommandTiming submit(const ComputeDispatch &dispatch);

  // Work before an event step may run while later work is still encoded. A second command is refused until wait() has
  // consumed the first ticket; `completion` may only wake the caller.
  [[nodiscard]] CommandTicket
  submitCommandAsync(const Command &command, CommandCompletion completion = {});
  // Without event steps.
  [[nodiscard]] CommandTicket
  submitCommandAsync(std::span<const ComputeDispatch> dispatches,
                     CommandCompletion completion = {});
  // The GPU starts on `first` while `rest` and then `tail` run, once each, on this thread. They may not submit, read
  // what a running part writes or write a 128-byte line it uses. What they throw is thrown once running parts ended.
  // `firstEnded` runs as `completion` does once `first` ended: whether it succeeded, and when in AwakeClock seconds.
  //
  // `kept`, where given beside `tail`, runs once after it, on the submitting thread like it, and gives the rest of the
  // command that is to continue that tail: dispatches without event steps, which the backend prepares and encodes into
  // a buffer of its own while the GPU runs this command, and keeps, not committed (keepsRest). submitKeptAsync commits
  // it, or the backend drops it, without a trace on the GPU: with its tail, or once a table's reach changes
  // (setTableReach), as what it declared resident may then lack memory it reaches. Its dispatches read the buffers they
  // bind as the host leaves them before that submission, and hold the bytes and the grids they are encoded with. It
  // fails, and is left out, as a tail is; the tail stays in flight either way.
  [[nodiscard]] CommandTicket
  submitCommandPartsAsync(const Command &first, const std::function<Command()> &rest,
                          CommandCompletion completion = {}, const std::function<Command()> &tail = {},
                          bool continuesTail = false, std::function<void(bool, double)> firstEnded = {},
                          const std::function<Command()> &kept = {});
  // Submits the command that continues the tail in flight with the rest the backend kept for it: nothing of it is built
  // or encoded any more. Its `tail` and `kept` are the next command's, as submitCommandPartsAsync's. MetalBackendError
  // where the backend keeps none.
  [[nodiscard]] CommandTicket submitKeptAsync(CommandCompletion completion = {},
                                              const std::function<Command()> &tail = {},
                                              const std::function<Command()> &kept = {});
  // Whether the rest of the command that continues the tail in flight is kept.
  [[nodiscard]] bool keepsRest() const noexcept;
  // The tail runs on after its command's ticket completes. This is the submission it follows, or 0 without a tail.
  [[nodiscard]] uint64_t tailFollows() const noexcept;
  // Call it before the host touches a buffer the tail uses. It drops a tail that still waits behind a host step or a
  // Hold. Throws if the tail failed or never ended.
  void settleTail();

  // Compiles the pipelines these dispatches need; throws as a submission would, but for a bound buffer without memory.
  void preparePipelines(std::span<const ComputeDispatch> dispatches);
  // From here on each new pipeline is counted and logged: it blocks the submitting thread while Metal compiles.
  void beginServing() noexcept;
  [[nodiscard]] uint64_t pipelinesCreatedWhileServing() const noexcept;

  [[nodiscard]] MetalMemoryStats memoryStats() const noexcept;
  // May wait behind an active command, so status queries must use memoryStats().
  [[nodiscard]] MetalMemoryStats refreshMemoryStats() const noexcept;
  // Call it only where nothing else allocates.
  void restartPeaks() noexcept;
  // Also true for a command that the backend gave up: its buffers may still run, so memory it reaches must stay.
  [[nodiscard]] bool commandInFlight() const noexcept;
  [[nodiscard]] bool healthy() const noexcept;
  // Regularly while a command is in flight: it may run a late `completion`; a timeout marks the backend unhealthy.
  void checkHealth();
  [[nodiscard]] std::string unhealthyReason() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  friend class BackendInstrumentation;
};

} // namespace splash::metal
