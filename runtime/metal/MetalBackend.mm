#import "MetalBackend.hpp"
#include "AwakeClock.hpp"
#include "CommandWatchdog.hpp"
#include "ReadsInFlight.hpp"
#include "Residency.hpp"
#include "StderrLine.hpp"
#include "cpu/Doze.hpp"
#ifdef SPLASH_BACKEND_INSTRUMENTATION
#include "BackendInstrumentation.hpp"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <IOKit/IOKitLib.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>

#include <fcntl.h>
#include <pthread.h>
#include <sys/clonefile.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace splash::metal {
namespace {

// The first IOAccelerator service is the fallback, as Apple silicon Macs have one GPU. Zero means not found.
uint32_t gpuCoreCountForDevice(uint64_t registryId) noexcept {
    uint32_t count = 0;
    const auto read = [&](io_registry_entry_t entry) {
        if (!entry) return false;
        CFTypeRef value = IORegistryEntryCreateCFProperty(
            entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (value) {
            int64_t number = 0;
            if (CFGetTypeID(value) == CFNumberGetTypeID() &&
                CFNumberGetValue(static_cast<CFNumberRef>(value),
                                 kCFNumberSInt64Type, &number) &&
                number > 0 && number <= 4096) {
                count = static_cast<uint32_t>(number);
            }
            CFRelease(value);
        }
        return count != 0;
    };
    io_registry_entry_t entry = IOServiceGetMatchingService(
        kIOMainPortDefault, IORegistryEntryIDMatching(registryId));
    for (int depth = 0; entry && depth < 4 && !read(entry); ++depth) {
        io_registry_entry_t parent = MACH_PORT_NULL;
        if (IORegistryEntryGetParentEntry(entry, kIOServicePlane, &parent) !=
            KERN_SUCCESS) {
            parent = MACH_PORT_NULL;
        }
        IOObjectRelease(entry);
        entry = parent;
    }
    if (entry) IOObjectRelease(entry);
    if (!count) {
        io_registry_entry_t accelerator = IOServiceGetMatchingService(
            kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
        if (accelerator) {
            read(accelerator);
            IOObjectRelease(accelerator);
        }
    }
    return count;
}

std::string stringFromNSString(NSString *value) {
    if (!value) return {};
    const char *utf8 = value.UTF8String;
    return utf8 ? utf8 : "";
}

std::string errorDescription(NSError *error) {
    if (!error) return "unknown Metal error";
    std::string result = stringFromNSString(error.localizedDescription);
    return result.empty() ? "unknown Metal error" : result;
}

void readMacosVersion(DeviceCapabilities &capabilities) {
    const NSOperatingSystemVersion os =
        NSProcessInfo.processInfo.operatingSystemVersion;
    const auto component = [](NSInteger value) {
        return value > 0 ? static_cast<uint32_t>(value) : 0U;
    };
    capabilities.macosMajor = component(os.majorVersion);
    capabilities.macosMinor = component(os.minorVersion);
    capabilities.macosPatch = component(os.patchVersion);
}

void readDeviceCapabilities(id<MTLDevice> device,
                            DeviceCapabilities &capabilities) {
    capabilities.deviceName = stringFromNSString(device.name);
    capabilities.gpuCoreCount = gpuCoreCountForDevice(device.registryID);
    // Apple GPU families nest, so the last one supported is the device's.
    uint32_t family = 0;
    for (uint32_t next = 7;
         [device supportsFamily:static_cast<MTLGPUFamily>(1000 + next)]; ++next)
        family = next;
    capabilities.appleGpuFamily = family;
    capabilities.memoryBytesPerSecond =
        DeviceCapabilities::classMemoryBytesPerSecond(capabilities.gpuClass(), capabilities.gpuCoreCount);
    capabilities.physicalMemoryBytes = NSProcessInfo.processInfo.physicalMemory;
    capabilities.recommendedMaxWorkingSetBytes =
        device.recommendedMaxWorkingSetSize;
    capabilities.maxBufferLengthBytes = device.maxBufferLength;
    capabilities.maxThreadgroupMemoryBytes = device.maxThreadgroupMemoryLength;
    MTLSize maximumThreads = device.maxThreadsPerThreadgroup;
    capabilities.maxThreadgroupWidth = maximumThreads.width;
    capabilities.hasUnifiedMemory = device.hasUnifiedMemory;
}

// Every uint64_t size, offset and length passes to Metal as it is.
static_assert(sizeof(NSUInteger) == sizeof(uint64_t),
              "Splash builds for arm64 only");

MTLSize metalSize(const DispatchSize &size, std::string_view field) {
    if (!size.x || !size.y || !size.z) {
        throw MetalBackendError(std::string(field) + " must be non-zero");
    }
    return MTLSizeMake(size.x, size.y, size.z);
}

bool multiplyOverflows(uint64_t left, uint64_t right) {
    return right && left > std::numeric_limits<uint64_t>::max() / right;
}

// Entries of a kernel's buffer argument table on every Apple GPU family.
constexpr uint32_t kBufferArgumentEntries = 31;
// The GPU's cache line in bytes: a host step's beside dispatches share none with a buffer its work writes.
constexpr uint64_t kCacheLineBytes = 128;
// How long a ticket waits for its command before it asks the watchdog.
constexpr auto kTicketWaitSlice = std::chrono::seconds(1);
// The most loads one awake step's spin makes, longer than nearly every step's work.
constexpr uint32_t kHostStepWaitLoads = 1u << 18;
// The fastest load host_step_wait makes at any GPU clock.
constexpr std::chrono::nanoseconds kHostStepFastestLoad{220};
// When after its commit the spin check releases each spin; the later ones wait out a GPU busy with other work.
constexpr std::chrono::milliseconds kHostStepCheckDelays[] = {std::chrono::milliseconds(2),
                                                              std::chrono::milliseconds(20),
                                                              std::chrono::milliseconds(100)};
// Four times the delay at the fastest load, so a spin begun before its release still spins at it, at any clock.
constexpr uint32_t hostStepCheckLoads(std::chrono::milliseconds delay) noexcept {
    return static_cast<uint32_t>(4 * delay / kHostStepFastestLoad);
}
// Byte offset where host_step_wait writes the release it saw and its loads: a cache line past the CPU's counter.
constexpr NSUInteger kHostStepSeenOffset = 128;
// Built apart, as its compiler may refuse it, and loaded only for awake steps.
constexpr std::string_view kHostStepLibrary = "host-step.metallib";
// How long after an undecided spin check (the GPU was busy) awake steps check again.
constexpr auto kHostStepSpinRecheck = std::chrono::seconds(10);

// A signal ends a command buffer; a host step adds one more for the GPU's spin and one for its beside dispatches.
NSUInteger addedBuffers(const EventStep &step) noexcept {
    switch (step.kind) {
    case EventStep::Kind::Signal: return 1;
    case EventStep::Kind::Wait: return 0;
    case EventStep::Kind::Hold: return 1;
    case EventStep::Kind::Host: return 1 + (step.gpu == HostStepGpu::Awake) + (step.beside > 0);
    }
    return 0;
}

// Validates the steps and returns the command buffers their command takes, with the `earlier` ones of its first part.
NSUInteger checkEvents(std::span<const EventStep> events, size_t dispatches, NSUInteger earlier = 0) {
    size_t before = 0, joined = 0;
    NSUInteger buffers = earlier + 1;
    if (std::ranges::count(events, EventStep::Kind::Hold, &EventStep::kind) > 1)
        throw MetalBackendError("a command holds its work back once at most");
    for (const EventStep &step : events) {
        if (step.kind == EventStep::Kind::Host ? !step.work
                                               : step.kind != EventStep::Kind::Hold && (!step.event || !step.value))
            throw MetalBackendError(step.kind == EventStep::Kind::Host
                                        ? "host step needs work"
                                        : "event step needs an event and a nonzero value");
        if (step.gpu == HostStepGpu::Awake && step.kind != EventStep::Kind::Host)
            throw MetalBackendError("only a host step keeps the GPU awake");
        if ((step.beside || !step.writes.empty()) && step.kind != EventStep::Kind::Host)
            throw MetalBackendError("only a host step has beside dispatches and writes buffers");
        if (std::ranges::any_of(step.writes, [](const MetalBuffer &buffer) { return !buffer; }))
            throw MetalBackendError("a host step writes an empty buffer");
        if (step.before < before)
            throw MetalBackendError("event steps are out of dispatch order");
        if (step.before < joined)
            throw MetalBackendError("event step comes among a host step's beside dispatches");
        if (step.before > dispatches || step.beside > dispatches - step.before)
            throw MetalBackendError(
                "event step follows more dispatches than its command has");
        before = step.before;
        joined = step.before + step.beside;
        buffers += addedBuffers(step);
    }
    if (buffers > MetalBackend::kMaximumCommandBuffers)
        throw MetalBackendError("Metal command's event steps take more command "
                                "buffers than its queue holds");
    return buffers;
}

void release(id<MTLBuffer> releases, uint32_t value) noexcept {
    static_cast<std::atomic<uint32_t> *>(releases.contents)->store(value, std::memory_order_release);
}

double awakeSeconds() noexcept {
    return std::chrono::duration<double>(AwakeClock::now().time_since_epoch()).count();
}

const char *commandStatusName(MTLCommandBufferStatus status) noexcept {
    switch (status) {
    case MTLCommandBufferStatusNotEnqueued: return "not_enqueued";
    case MTLCommandBufferStatusEnqueued: return "enqueued";
    case MTLCommandBufferStatusCommitted: return "committed";
    case MTLCommandBufferStatusScheduled: return "scheduled";
    case MTLCommandBufferStatusCompleted: return "completed";
    case MTLCommandBufferStatusError: return "error";
    }
    return "unknown";
}

template <typename T>
void raisePeak(std::atomic<T> &peak, T value) noexcept {
    T current = peak.load(std::memory_order_relaxed);
    while (value > current &&
           !peak.compare_exchange_weak(current, value,
                                       std::memory_order_relaxed)) {}
}

// The cache hashes and compares keys as views, so a lookup allocates nothing.
struct PipelineKeyView {
    std::string_view name;
    std::span<const uint32_t> constants;
};
struct PipelineKey {
    std::string name;
    std::vector<uint32_t> constants;
    operator PipelineKeyView() const noexcept { return {name, constants}; }
};
struct PipelineKeyHash {
    using is_transparent = void;
    size_t operator()(PipelineKeyView key) const noexcept {
        size_t hash = std::hash<std::string_view>{}(key.name);
        for (const uint32_t value : key.constants) hash = hash * 31 + value;
        return hash;
    }
};
struct PipelineKeyEqual {
    using is_transparent = void;
    bool operator()(PipelineKeyView a, PipelineKeyView b) const noexcept {
        return a.name == b.name && std::ranges::equal(a.constants, b.constants);
    }
};

NSString *checkedNSString(std::string_view value, std::string_view field) {
    NSString *result = [[NSString alloc]
        initWithBytes:value.data()
        length:value.size()
        encoding:NSUTF8StringEncoding];
    if (!result) {
        throw MetalBackendError(std::string(field) + " is not UTF-8");
    }
    return result;
}

// Maps a clone of the library file so the mapping survives path replacement. Returns null if the volume cannot clone
// files or the temporary directory is on another volume.
dispatch_data_t mappedClone(const std::string &path) {
    std::error_code error;
    const std::filesystem::path directory = std::filesystem::temp_directory_path(error);
    if (error) return nullptr;
    char suffix[48];
    std::snprintf(suffix, sizeof(suffix), "splash-library-%d-%08x", getpid(), arc4random());
    const std::string clone = (directory / suffix).string();
    if (clonefile(path.c_str(), clone.c_str(), 0) != 0) return nullptr;
    const int file = open(clone.c_str(), O_RDONLY | O_CLOEXEC);
    unlink(clone.c_str());
    if (file < 0) return nullptr;
    struct stat status {};
    const bool sized = fstat(file, &status) == 0 && status.st_size > 0;
    const size_t bytes = sized ? size_t(status.st_size) : 0;
    void *mapping = sized ? mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, file, 0) : MAP_FAILED;
    close(file);
    if (mapping == MAP_FAILED) return nullptr;
    return dispatch_data_create(mapping, bytes, nullptr, ^{ munmap(mapping, bytes); });
}

id<MTLLibrary> loadLibrary(id<MTLDevice> device, const std::string &metallibPath) {
    NSString *path = checkedNSString(metallibPath, "metallib path");
    NSError *error = nil;
    dispatch_data_t data = mappedClone(metallibPath);
    if (!data) {
    // Mapped, so that its 100 MiB are file pages, which macOS may drop, and not the process's own memory. A build or an
    // update puts another file in its place and leaves this one as it was.
    NSData *fileData = [NSData dataWithContentsOfFile:path
                                             options:NSDataReadingMappedAlways
                                               error:&error];
    if (!fileData) {
        throw MetalBackendError(
            "unable to read metallib " + metallibPath + ": " +
            errorDescription(error));
    }
        // The dispatch data retains these file bytes without copying them, so replacing the path does not change the
        // library data.
        data = dispatch_data_create(
        fileData.bytes, fileData.length, nullptr, ^{ (void)fileData; });
    }
    error = nil;
    id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
    if (!library) {
        throw MetalBackendError(
            "unable to load metallib " + metallibPath + ": " +
            errorDescription(error));
    }
    return library;
}

// Any thread may call this: it touches no backend state, and Metal's device and library are thread-safe.
id<MTLComputePipelineState> createPipeline(id<MTLDevice> device, id<MTLLibrary> source,
                                           std::string_view name, std::span<const uint32_t> constants,
                                           [[maybe_unused]] bool stagedExpertTiles) {
    NSString *key = checkedNSString(name, "pipeline name");
    NSError *error = nil;
    id<MTLFunction> function = nil;
    if (constants.empty()) {
        function = [source newFunctionWithName:key];
    } else {
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValues:constants.data() type:MTLDataTypeUInt
                        withRange:NSMakeRange(0, constants.size())];
#ifdef SPLASH_BACKEND_INSTRUMENTATION
        if (stagedExpertTiles && [source newFunctionWithName:key].functionConstantsDictionary[@"kMoeStagedOnly"]) {
            const bool staged = true;
            [values setConstantValue:&staged type:MTLDataTypeBool withName:@"kMoeStagedOnly"];
        }
#endif
        function = [source newFunctionWithName:key constantValues:values error:&error];
    }
    if (!function) {
        throw MetalBackendError(
            "missing Metal function: " + std::string(name) +
            (error ? ": " + errorDescription(error) : ""));
    }
    id<MTLComputePipelineState> result =
        [device newComputePipelineStateWithFunction:function error:&error];
    if (!result) {
        throw MetalBackendError(
            "unable to create Metal pipeline " + std::string(name) +
            ": " + errorDescription(error));
    }
    return result;
}

}  // namespace

bool commandOutOfMemory(NSError *error) noexcept {
    return error && [error.domain isEqualToString:MTLCommandBufferErrorDomain] &&
           error.code == MTLCommandBufferErrorOutOfMemory;
}

struct AllocationAccounting {
    std::atomic<uint64_t> allocatedBytes{0};
    std::atomic<uint64_t> peakAllocatedBytes{0};
};

struct MetalAllocation;

// A view of an Addressed buffer, held weakly: the owner releases it only while no command reaches it.
struct ReachedView {
    std::weak_ptr<MetalAllocation> allocation;
    uint64_t offsetBytes = 0;
    uint64_t lengthBytes = 0;
};

// The views whose addresses a range of a table's bytes holds.
struct TableReach {
    uint64_t offsetBytes = 0;
    uint64_t lengthBytes = 0;
    std::shared_ptr<const std::vector<ReachedView>> reached;
};

struct MetalAllocation {
    // Nil while the memory is released.
    __strong id<MTLBuffer> buffer = nil;
    std::shared_ptr<AllocationAccounting> accounting;
    // The allocated size, or zero while released.
    uint64_t bytes = 0;
    uint64_t length = 0;
    BufferStorage storage = BufferStorage::Shared;
    __strong NSString *label = nil;
    BufferReach reach = BufferReach::Bound;
    // A table's: what each range of its bytes points at, for encoders to declare. Ranges never overlap.
    std::vector<TableReach> reaches;
    // The owner of wrapped memory, which is never released: our views keep it as well as Metal's deallocator.
    std::shared_ptr<void> owner;
    // Weak, as allocations may outlive the backend. The set retains the buffer, so the last view takes it out.
    std::weak_ptr<Residency> residency;
    // The last encoder that declared the buffer: for reading, and for reading and writing.
    uint64_t declaredIn[2] = {};
    // A hint into the submitting thread's current list of owners.
    size_t ownerIndex = 0;

    void attach(id<MTLBuffer> allocated) {
        buffer = allocated;
        bytes = allocated.allocatedSize;
        if (auto kept = residency.lock()) kept->add(buffer);
        raisePeak(accounting->peakAllocatedBytes,
                  accounting->allocatedBytes.fetch_add(
                      bytes, std::memory_order_relaxed) + bytes);
    }
    void detach() noexcept {
        if (!buffer) return;
        if (auto kept = residency.lock()) kept->remove(buffer);
        accounting->allocatedBytes.fetch_sub(bytes, std::memory_order_relaxed);
        buffer = nil;
        bytes = 0;
    }

    ~MetalAllocation() { detach(); }
};

// Always has an allocation, whose buffer is nil only while its memory is released.
struct MetalBuffer::Impl {
    std::shared_ptr<MetalAllocation> allocation;
    uint64_t offsetBytes = 0;
    uint64_t lengthBytes = 0;
};

struct SharedEvent::Impl {
    __strong id<MTLSharedEvent> event = nil;
    // Runs the notify() callbacks; the backend and each of its events hold it.
    __strong MTLSharedEventListener *listener = nil;
};

struct BackendAsyncState {
    explicit BackendAsyncState(double commandTimeoutSeconds)
        : commandWatchdog(commandTimeoutSeconds) {}

    __strong id<MTLDevice> device = nil;
    // The backend's own buffers, which Metal's count of the process's memory includes.
    std::shared_ptr<const AllocationAccounting> accounting;
    // Metal's count less the backend's own buffers. Signed, as Metal's count may fall below the backend's.
    mutable std::atomic<int64_t> deviceUntrackedBytes{0};
    mutable std::atomic<uint64_t> devicePeakAllocatedBytes{0};
    std::atomic<bool> healthy{true};
    mutable std::mutex healthMutex;
    std::string healthReason;
    bool healthOutOfMemory = false;
    mutable std::mutex gateMutex;
    uint64_t nextSequence = 0;
    uint64_t activeSequence = 0;
    size_t activeDispatchCount = 0;
    // The host progress last observed, under gateMutex: tells a step awaiting pickup from one doing work.
    size_t activeHostSteps = 0;
    uint64_t lastPickup = 0, lastReturn = 0;
    __weak id<MTLCommandBuffer> activeCommand = nil;
    std::function<void(id<MTLCommandBuffer>)> activeCompletion;
    CommandWatchdog commandWatchdog;
    bool stopping = false;
    std::function<bool()> waitInterrupt;

    void sampleDeviceMemory() const noexcept {
        if (!device) return;
        const uint64_t current = static_cast<uint64_t>(device.currentAllocatedSize);
        const uint64_t own = accounting->allocatedBytes.load(std::memory_order_relaxed);
        deviceUntrackedBytes.store(static_cast<int64_t>(current) - static_cast<int64_t>(own),
                                   std::memory_order_relaxed);
        raisePeak(devicePeakAllocatedBytes, current);
    }

    [[noreturn]] void throwUnhealthy() const {
        std::lock_guard lock(healthMutex);
        throw MetalBackendError("Metal backend is unhealthy: " + healthReason, healthOutOfMemory);
    }

    void ensureHealthy() const {
        if (!healthy.load(std::memory_order_acquire)) throwUnhealthy();
    }

    void markUnhealthy(std::string reason, bool outOfMemory = false) {
        {
            std::lock_guard lock(healthMutex);
            if (healthReason.empty()) {
                healthReason = std::move(reason);
                healthOutOfMemory = outOfMemory;
            }
        }
        healthy.store(false, std::memory_order_release);
    }

    uint64_t beginSubmission() {
        ensureHealthy();
        std::lock_guard lock(gateMutex);
        if (stopping)
            throw MetalBackendError("Metal backend is stopping");
        if (activeSequence) {
            throw MetalBackendError(
                "Metal backend already has an in-flight command");
        }
        activeSequence = ++nextSequence;
        // The runner may take a step up before commitSubmission.
        lastPickup = lastReturn = 0;
        return activeSequence;
    }

    // `commit` commits the command's last buffer; a timeout names `dispatchCount`.
    template <class Commit>
    void commitSubmission(uint64_t sequence, id<MTLCommandBuffer> command, size_t dispatchCount,
                          size_t hostSteps, std::function<void(id<MTLCommandBuffer>)> completion, Commit &&commit) {
        std::lock_guard lock(gateMutex);
        activeCommand = command;
        activeDispatchCount = dispatchCount;
        activeHostSteps = hostSteps;
        activeCompletion = std::move(completion);
        commandWatchdog.start(sequence, awakeSeconds());
        commit(command);
    }

    void releaseSubmission(uint64_t sequence) noexcept {
        std::lock_guard lock(gateMutex);
        commandWatchdog.complete(sequence);
        if (activeSequence == sequence) {
            activeSequence = 0;
            activeCommand = nil;
            activeCompletion = {};
        }
    }

    void completeSubmission(uint64_t sequence) noexcept {
        std::lock_guard lock(gateMutex);
        commandWatchdog.complete(sequence);
    }

    void progressSubmission(uint64_t sequence, double nowSeconds, uint64_t step, bool returned) noexcept {
        std::lock_guard lock(gateMutex);
        if (activeSequence != sequence) return;
        (returned ? lastReturn : lastPickup) = step;
        commandWatchdog.progress(sequence, nowSeconds);
    }

    // True when the backend gave up on a command past its timeout. Completes a terminal command whose callback is late.
    [[nodiscard]] bool commandAbandoned() noexcept {
        id<MTLCommandBuffer> command = nil;
        std::function<void(id<MTLCommandBuffer>)> complete;
        {
            std::lock_guard lock(gateMutex);
            if (!commandWatchdog.expired(awakeSeconds())) return false;
            command = activeCommand;
            const auto status = command ? command.status
                                        : MTLCommandBufferStatusNotEnqueued;
            // The driver may not have delivered its callback. Finish outside the gate: it takes the ticket lock.
            if (command && (status == MTLCommandBufferStatusCompleted ||
                            status == MTLCommandBufferStatusError)) {
                complete = activeCompletion;
            } else {
                // Waits that must not throw run this too: the reason drops its details when they cannot be formatted.
                std::string reason = "Metal command completion timed out";
                try {
                    std::ostringstream message;
                    message << reason << " after "
                            << commandWatchdog.timeoutSeconds()
                            << " seconds (sequence=" << activeSequence
                            << ", status=" << (command ? commandStatusName(status)
                                                       : "unavailable")
                            << ", dispatches=" << activeDispatchCount;
                    if (activeHostSteps)
                        message << ", host_steps=" << activeHostSteps << ", last_pickup=" << lastPickup
                                << ", last_return=" << lastReturn;
                    message << ')';
                    // The read may be another command's: this only shows that a step of the command has not returned.
                    if (lastPickup && lastReturn < activeHostSteps)
                        message << ReadsInFlight::describeOldest(commandWatchdog.timeoutSeconds() / 2);
                    reason = message.str();
                } catch (const std::bad_alloc &) {
                }
                markUnhealthy(std::move(reason));
                return true;
            }
        }
        if (complete) complete(command);
        return false;
    }

    void checkCommandHealth() {
        static_cast<void>(commandAbandoned());
        ensureHealthy();
    }

    // True when the process is shutting down; the waiter decides whether that gives its command up.
    [[nodiscard]] bool waitInterrupted() const noexcept {
        return waitInterrupt && waitInterrupt();
    }

    [[nodiscard]] bool hasActiveSubmission() const noexcept {
        std::lock_guard lock(gateMutex);
        return activeSequence != 0;
    }

    [[nodiscard]] uint64_t lastSequence() const noexcept {
        std::lock_guard lock(gateMutex);
        return nextSequence;
    }
};

// The host steps of one command, its Hold among them. The buffers after a step are committed only once it returned,
// never before with a GPU wait: Metal fails a wait left unmet for supervision::kGpuWaitLimit, and a step may take longer.
struct HostSteps {
    struct Step {
        uint64_t ready = 0;
        std::function<void()> work;
        std::function<void(const HostStepTiming &)> timed;
        std::function<void()> then;
        __weak id<MTLCommandBuffer> before = nil;
        __weak id<MTLCommandBuffer> after = nil;
        // AwakeClock seconds, zero while the step has not run.
        double pickup = 0.0;
        double done = 0.0;
        // The release counter's value past the step, when the GPU spins through it.
        std::optional<uint32_t> release;
        // The last buffer of an earlier step's beside dispatches, if any.
        __weak id<MTLCommandBuffer> besideBefore = nil;
    };
    __strong id<MTLSharedEvent> readyEvent = nil;
    // The last buffer of beside dispatches handed on; the encoder's alone.
    __weak id<MTLCommandBuffer> lastBeside = nil;
    std::shared_ptr<BackendAsyncState> backend;
    uint64_t sequence = 0;
    // Set while awake steps spin, before the first step reaches the runner, which reads it.
    __strong id<MTLBuffer> releases = nil;
    // A deque, so that the runner holds on to a step while the submission appends the next.
    std::deque<Step> steps;
    std::mutex mutex;
    std::string failure;
    // A command whose late callback the watchdog recovered finishes twice.
    bool reported = false;
    // A step did not run or threw, so none of the command's later steps runs; the runner's alone.
    bool halted = false;
    // Orders every commit; guards the held buffers, each with the steps it waits for, and the count of steps returned.
    std::mutex commitMutex;
    std::deque<std::pair<uint64_t, id<MTLCommandBuffer>>> held;
    uint64_t returnedSteps = 0;
    // The Hold's number, which returns once it was let go and the steps before it returned.
    uint64_t hold = 0;
    bool proceeds = false;

    // Commits `buffer` once the first `after` steps returned, and after every buffer handed here before it.
    void commitAfter(id<MTLCommandBuffer> buffer, uint64_t after) {
        std::lock_guard lock(commitMutex);
        if (held.empty() && after <= returnedSteps) [buffer commit];
        else held.emplace_back(after, buffer);
    }
    // The runner's alone, once step `ready` ran or was skipped.
    void stepReturned(uint64_t ready) {
        std::lock_guard lock(commitMutex);
        returnedSteps = ready;
        commitReturned();
    }
    void proceed() {
        std::lock_guard lock(commitMutex);
        if (!hold || proceeds) return;
        const double now = awakeSeconds();
        ran(steps[hold - 1], now, now);
        proceeds = true;
        commitReturned();
    }
    // Whether `buffer` was the last still held; it never runs then.
    bool drop(id<MTLCommandBuffer> buffer) {
        std::lock_guard lock(commitMutex);
        if (held.empty() || held.back().second != buffer) return false;
        held.pop_back();
        return true;
    }
    // Under commitMutex.
    void commitReturned() {
        if (proceeds && returnedSteps + 1 == hold) returnedSteps = hold;
        const uint64_t ready = returnedSteps;
        // Reserve the batch's queue order first: the ticket may complete between the commits of the last buffer and the
        // tail, and a continuation must run after the tail even then. Reserve nothing for a step yet to return.
        if (held.size() > 1 && held[1].first <= ready) {
            for (const auto &[after, buffer] : held) {
                if (after > ready) break;
                [buffer enqueue];
            }
        }
        for (; !held.empty() && held.front().first <= ready; held.pop_front()) [held.front().second commit];
    }

    void fail(std::string message) {
        std::lock_guard lock(mutex);
        if (failure.empty()) failure = std::move(message);
    }
    [[nodiscard]] std::string firstFailure() {
        std::lock_guard lock(mutex);
        return failure;
    }
    void ran(Step &step, double pickup, double done) {
        std::lock_guard lock(mutex);
        step.pickup = pickup;
        step.done = done;
    }
    // Call once every buffer of the command completed.
    void report() {
        std::lock_guard lock(mutex);
        if (reported) return;
        reported = true;
        for (const Step &step : steps) {
            id<MTLCommandBuffer> before = step.before, after = step.after;
            if (!step.done || !before || !after || !step.timed) continue;
            HostStepTiming timing;
            timing.reachedSeconds = before.GPUEndTime;
            timing.pickupSeconds = std::max(0.0, step.pickup - before.GPUEndTime);
            timing.workSeconds = step.done - step.pickup;
            timing.resumeSeconds = std::max(0.0, after.GPUStartTime - step.done);
            step.timed(timing);
        }
    }
    // A failed command's longest work and pickup, with their steps counted from 1; empty when no step ran.
    std::string longest() {
        std::lock_guard lock(mutex);
        double work = 0.0, pickup = 0.0;
        size_t ran = 0, workStep = 0, pickupStep = 0;
        for (size_t index = 0; index < steps.size(); ++index) {
            const Step &step = steps[index];
            if (!step.done) continue;
            ++ran;
            if (!workStep || step.done - step.pickup > work) {
                work = step.done - step.pickup;
                workStep = index + 1;
            }
            id<MTLCommandBuffer> before = step.before;
            const double ended = before ? before.GPUEndTime : 0.0;
            if (ended > 0.0 && (!pickupStep || step.pickup - ended > pickup)) {
                pickup = step.pickup - ended;
                pickupStep = index + 1;
            }
        }
        if (!ran) return {};
        std::ostringstream text;
        text << std::fixed << std::setprecision(3) << " (host steps: " << ran << " of " << steps.size()
             << " ran; the longest worked " << work << " s, step " << workStep;
        if (pickupStep) text << "; the longest pickup " << pickup << " s, step " << pickupStep;
        text << ')';
        return text.str();
    }
};

// Runs the host steps of committed commands in order, on a thread of its own. Once stopping, a step runs only if the
// GPU work before it has completed; the others return without running, so that their commands drain.
class HostStepRunner final {
public:
    HostStepRunner() : thread_([this] { run(); }) {}
    ~HostStepRunner() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        queued_.notify_all();
        thread_.join();
    }
    HostStepRunner(const HostStepRunner &) = delete;
    HostStepRunner &operator=(const HostStepRunner &) = delete;

    // Call once the buffer before the step is handed on.
    void add(std::shared_ptr<HostSteps> steps, HostSteps::Step &step) {
        {
            std::lock_guard lock(mutex_);
            queue_.push_back({std::move(steps), &step});
        }
        queued_.notify_one();
    }

private:
    // Longer than the GPU work between two decode steps, so that those are taken up without blocking on the event.
    static constexpr auto kHostStepSpin = std::chrono::milliseconds(5);
    // How often a blocked runner looks whether it is stopping.
    static constexpr uint64_t kStopCheckMilliseconds = 10;

    // False when stopped first. A buffer that fails may end without its signal, so the wait also ends at its failure.
    bool reached(id<MTLSharedEvent> event, uint64_t value, id<MTLCommandBuffer> before) const {
        const auto ended = [&] { return stopping_ || before.status == MTLCommandBufferStatusError; };
        const auto spinEnd = AwakeClock::now() + kHostStepSpin;
        while (event.signaledValue < value) {
            if (ended()) return false;
            if (AwakeClock::now() < spinEnd) {
                cpu::doze();
                continue;
            }
            while (![event waitUntilSignaledValue:value timeoutMS:kStopCheckMilliseconds])
                if (ended()) return false;
            return true;
        }
        return true;
    }

    void run() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        for (;;) {
            Queued queued;
            {
                std::unique_lock lock(mutex_);
                queued_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
                if (queue_.empty()) return;
                queued = std::move(queue_.front());
                queue_.pop_front();
            }
            @autoreleasepool {
                HostSteps &steps = *queued.steps;
                HostSteps::Step &step = *queued.step;
                id<MTLCommandBuffer> before = step.before, besideBefore = step.besideBefore;
                bool worked = false;
                std::optional<double> returned;
                // A halted command's step still waits for the work before it, which the event's value then follows.
                const bool ready = before && reached(steps.readyEvent, step.ready, before) &&
                                   before.status != MTLCommandBufferStatusError &&
                                   besideBefore.status != MTLCommandBufferStatusError;
                // The step's spin waits for this signal, which a failed buffer never raises and a late one may lower.
                if (step.release && !ready) steps.readyEvent.signaledValue = step.ready;
                if (ready && !steps.halted) {
                    const double pickup = awakeSeconds();
                    steps.backend->progressSubmission(steps.sequence, pickup, step.ready, false);
                    try {
                        step.work();
                        worked = true;
                    } catch (const std::exception &error) {
                        steps.fail(std::string("host step failed: ") + error.what());
                    } catch (...) {
                        steps.fail("host step failed");
                    }
                    returned = awakeSeconds();
                    steps.ran(step, pickup, *returned);
                } else if (stopping_) {
                    steps.fail("host step not run: the backend stopped");
                }
                if (!worked) steps.halted = true;
                // Commit the work after the step while the spin still keeps the GPU awake.
                steps.stepReturned(step.ready);
                if (step.release) release(steps.releases, *step.release);
                // The step's return moves the deadline once the GPU went on.
                if (returned) steps.backend->progressSubmission(steps.sequence, *returned, step.ready, true);
                if (worked && step.then) {
                    try {
                        step.then();
                    } catch (...) {
                        steps.backend->markUnhealthy("Metal host step's then threw an exception");
                    }
                }
            }
        }
    }

    struct Queued {
        std::shared_ptr<HostSteps> steps;
        HostSteps::Step *step = nullptr;
    };

    std::mutex mutex_;
    std::condition_variable queued_;
    std::deque<Queued> queue_;
    std::atomic<bool> stopping_{false};
    std::thread thread_; // last: it starts once the members it uses exist
};

// The GPU's spin through awake host steps: it polls word 0 of `releases`, which the runner raises past each step.
struct HostStepSpin {
    __strong id<MTLComputePipelineState> pipeline = nil;
    __strong id<MTLBuffer> releases = nil;
    // The release value of the last spin encoded.
    uint32_t sequence = 0;
};

struct CommandPace::State final {
    explicit State(uint32_t ahead_) : ahead(std::max(ahead_, 1u)) {}

    // Commits held buffers while fewer than `ahead` are running. The mutex orders all command commits.
    void go() {
        for (; running < ahead && !held.empty(); held.pop_front()) {
            ++running;
            commit(held.front());
        }
        if (held.empty() && last && !givenUp) commit(std::exchange(last, nil));
    }
    // Commits each paced buffer after all host steps.
    void commit(id<MTLCommandBuffer> buffer) {
        if (hostSteps) hostSteps->commitAfter(buffer, hostSteps->steps.size());
        else [buffer commit];
    }
    // The completion block owns `state` by value; it copies `steps` into the state.
    static void add(std::shared_ptr<State> state, id<MTLCommandBuffer> buffer,
                    const std::shared_ptr<HostSteps> &steps) {
        [buffer addCompletedHandler:^(id<MTLCommandBuffer>) {
            ended(state);
        }];
        std::lock_guard lock(state->mutex);
        state->hostSteps = steps;
        state->held.push_back(buffer);
        state->go();
    }
    static void finish(const std::shared_ptr<State> &state, id<MTLCommandBuffer> buffer,
                       const std::shared_ptr<HostSteps> &steps) {
        std::lock_guard lock(state->mutex);
        state->hostSteps = steps;
        state->last = buffer;
        state->go();
    }
    static void ended(const std::shared_ptr<State> &state) {
        {
            std::lock_guard lock(state->mutex);
            --state->running;
            if (!state->givenUp) return state->go();
            if (state->running) return;
        }
        drained(state);
    }
    // The last handed-off buffer completed after the remaining buffers were given up.
    static void drained(std::shared_ptr<State> state) {
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            try {
                if (state->drain) state->drain();
            } catch (...) {
            }
            std::lock_guard lock(state->mutex);
            state->drain = {};
            state->commit(std::exchange(state->last, nil));
        });
    }

    const uint32_t ahead;
    std::mutex mutex;
    std::deque<id<MTLCommandBuffer>> held; // not handed on, in order
    __strong id<MTLCommandBuffer> last = nil;
    uint32_t running = 0; // handed on and not ended
    bool givenUp = false;
    std::function<void()> drain;
    std::shared_ptr<HostSteps> hostSteps;
};

CommandPace::CommandPace(uint32_t ahead) : state_(std::make_shared<State>(ahead)) {}

bool CommandPace::giveUp(std::function<void()> drain) {
    {
        std::lock_guard lock(state_->mutex);
        if (state_->givenUp || state_->held.empty() || !state_->last) return false;
        state_->givenUp = true;
        state_->drain = std::move(drain);
        // The ticket retains held buffers uncommitted until the command ends.
        state_->held.clear();
        if (state_->running) return true;
    }
    State::drained(state_);
    return true;
}

struct CommandTicket::State {
    std::shared_ptr<BackendAsyncState> backend;
    std::vector<std::shared_ptr<MetalAllocation>> retainedAllocations;
    CommandCompletion completion;
    mutable std::mutex mutex;
    std::condition_variable condition;
    uint64_t sequence = 0;
    CommandTiming timing;
    AwakeClock::time_point wallStart;
    // Command buffers handed on before the last one, split at event signals and host steps.
    std::vector<id<MTLCommandBuffer>> leadingCommands;
    // The first of leadingCommands is the tail of the command before.
    bool continuesTail = false;
    std::shared_ptr<HostSteps> hostSteps;
    std::string error;
    bool outOfMemory = false;
    bool completed = false;
    bool released = false;

    void finishCommand(id<MTLCommandBuffer> command) {
        auto wallEnd = AwakeClock::now();
        CommandTiming timing;
        // A continued tail adds its run, not the GPU's idle time between it and the command's first buffer.
        const size_t own = continuesTail ? 1 : 0;
        const double gpuStart = leadingCommands.size() > own
            ? leadingCommands[own].GPUStartTime : command.GPUStartTime;
        timing.gpuSeconds = command.GPUEndTime - gpuStart;
        if (continuesTail) {
            id<MTLCommandBuffer> tail = leadingCommands.front();
            timing.gpuSeconds += std::max(0.0, std::min(tail.GPUEndTime, gpuStart) - tail.GPUStartTime);
        }
        if (!std::isfinite(timing.gpuSeconds) || timing.gpuSeconds < 0.0) {
            timing.gpuSeconds = 0.0;
        }
        timing.wallSeconds =
            std::chrono::duration<double>(wallEnd - wallStart).count();
        if (!leadingCommands.empty()) {
            for (id<MTLCommandBuffer> buffer : leadingCommands) {
                timing.bufferSeconds.push_back(buffer.GPUEndTime - buffer.GPUStartTime);
            }
            timing.bufferSeconds.push_back(command.GPUEndTime - command.GPUStartTime);
        }

        std::string error;
        // A host step that threw names the error, or else the first buffer that failed: the buffers after either still
        // run and may fail on what it left.
        id<MTLCommandBuffer> failed =
            command.status != MTLCommandBufferStatusCompleted ? command : nil;
        for (id<MTLCommandBuffer> earlier : leadingCommands) {
            if (earlier.status == MTLCommandBufferStatusError) {
                failed = earlier;
                break;
            }
        }
        const std::string host = hostSteps ? hostSteps->firstFailure() : std::string();
        if (failed || !host.empty()) {
            std::ostringstream message;
            message << "Metal command " << sequence << " failed";
            if (!host.empty()) message << ": " << host;
            if (failed && !host.empty()) message << "; then a command buffer failed";
            if (failed && failed.error) {
                message << ": " << errorDescription(failed.error);
            }
            if (hostSteps) message << hostSteps->longest();
            error = message.str();
        }
        if (hostSteps && error.empty()) {
            try {
                hostSteps->report();
            } catch (...) {
                backend->markUnhealthy("Metal host step timing callback threw an exception");
            }
        }

        finish(std::move(timing), std::move(error), host.empty() && failed && commandOutOfMemory(failed.error));
    }

    void finish(CommandTiming result, std::string failure, bool failedOutOfMemory) {
        CommandCompletion notify;
        {
            std::lock_guard lock(mutex);
            // Host recovery, late callbacks and discarded commands all end here: only the first may publish or notify.
            if (completed) return;
            backend->completeSubmission(sequence);
            if (!failure.empty()) backend->markUnhealthy(failure, failedOutOfMemory);
            timing = std::move(result);
            error = std::move(failure);
            outOfMemory = failedOutOfMemory;
            completed = true;
            notify = completion;
        }
        if (notify) {
            try {
                notify();
            } catch (...) {
                backend->markUnhealthy(
                    "Metal completion callback threw an exception");
            }
        }
        condition.notify_all();
    }

    void release() noexcept {
        bool shouldRelease = false;
        {
            std::lock_guard lock(mutex);
            if (!released) {
                released = true;
                retainedAllocations.clear();
                shouldRelease = true;
            }
        }
        if (shouldRelease && backend) {
            // Refreshes the telemetry that status reports; admission samples its own.
            if (backend->healthy.load(std::memory_order_acquire))
                backend->sampleDeviceMemory();
            backend->releaseSubmission(sequence);
        }
    }

    // False when the backend gave up on a command that never completed: the GPU may still use the retained allocations,
    // which the command's completion handler keeps alive with this state.
    [[nodiscard]] bool awaitCompletion(bool honorShutdown) noexcept {
        std::unique_lock lock(mutex);
        while (!condition.wait_until(lock, AwakeClock::now() + kTicketWaitSlice,
                                     [this] { return completed; })) {
            // Not under `mutex`: the watchdog may finish this ticket.
            lock.unlock();
            const bool abandoned = backend->commandAbandoned();
            const bool interrupted =
                !abandoned && honorShutdown && backend->waitInterrupted();
            lock.lock();
            if (completed) break;
            // Only under the lock: a command that completed meanwhile leaves the backend healthy.
            if (interrupted) backend->markUnhealthy(shutdownReason());
            if (abandoned || interrupted) return false;
        }
        return true;
    }

    [[nodiscard]] std::string shutdownReason() const noexcept {
        std::string reason = "shutdown requested while waiting for a Metal command";
        try {
            reason = "shutdown requested while waiting for Metal command " +
                     std::to_string(sequence);
        } catch (const std::bad_alloc &) {
        }
        return reason;
    }

    // Even through a shutdown. A command given up keeps its allocations until its completion handler ran.
    void abandon() noexcept {
        if (hostSteps) hostSteps->proceed();
        if (awaitCompletion(false)) release();
    }
};

// One buffer the GPU runs right after a command, outside its ticket. The next command continues it or waits for it.
struct CommandTail {
    // What the buffer's completion handler holds, so nothing here may hold the buffer.
    struct End {
        std::mutex mutex;
        std::condition_variable condition;
        std::vector<std::shared_ptr<MetalAllocation>> retainedAllocations;
        std::shared_ptr<BackendAsyncState> backend;
        bool ended = false;

        // A failed tail leaves the backend unhealthy at once, as no command may follow soon to report it.
        void finish(id<MTLCommandBuffer> buffer) {
            if (buffer.status == MTLCommandBufferStatusError)
                backend->markUnhealthy("Metal command tail failed" +
                                           (buffer.error ? ": " + errorDescription(buffer.error) : std::string()),
                                       commandOutOfMemory(buffer.error));
            // Release before it counts as ended: whoever waits for it expects that memory released.
            retainedAllocations.clear();
            {
                std::lock_guard lock(mutex);
                ended = true;
            }
            condition.notify_all();
        }
    };
    __strong id<MTLCommandBuffer> buffer = nil;
    std::shared_ptr<End> end = std::make_shared<End>();
    // The ticket keeps them, with what their steps own, while they hold a buffer back.
    std::weak_ptr<HostSteps> hostSteps;
    // The submission of the command it follows.
    uint64_t after = 0;
};

struct MetalBackend::Impl {
    explicit Impl(double commandTimeoutSeconds)
        : asyncState(std::make_shared<BackendAsyncState>(commandTimeoutSeconds)) {}

    // An address table resolved with its command: `allocations` holds each once, `reaching` the entries that reach on.
    struct PreparedTable {
        const std::vector<MetalBuffer> *source = nullptr;
        std::vector<uint64_t> addresses;
        std::vector<MetalAllocation *> allocations;
        std::vector<const MetalBuffer::Impl *> reaching;
    };

    struct PreparedDispatch {
        const ComputeDispatch *source = nullptr;
        MTLSize groups{};
        MTLSize threads{};
        uint64_t threadCount = 0;
        // The argument table entries its buffers take, one bit each.
        uint32_t bufferIndices = 0;
        __strong id<MTLComputePipelineState> pipeline = nil;
        // Among its command's tables, or kNoTable.
        static constexpr size_t kNoTable = SIZE_MAX;
        size_t table = kNoTable;
    };

    // A validated command. Dispatches that reach the same buffers share a table; the ticket takes retainedAllocations.
    struct PreparedCommand {
        std::vector<PreparedDispatch> dispatches;
        std::vector<PreparedTable> tables;
        std::vector<std::shared_ptr<MetalAllocation>> retainedAllocations;
    };

    // The numbers of the encoders that last declared each table, for reading and for reading and writing. Never
    // cleared, as encoder numbers only grow. The submitting thread's alone.
    struct EncoderStamps {
        uint64_t encoders = 0;
        std::vector<std::array<uint64_t, 2>> tables;
    };

    // Each buffer once per usage. Keeps nothing alive: the ticket and the owners of the tables do.
    class EncoderResidency final {
    public:
        EncoderResidency(EncoderStamps &stamps, std::span<const PreparedTable> tables)
            : stamps_(stamps), tables_(tables) {
            if (stamps.tables.size() < tables.size()) stamps.tables.resize(tables.size());
        }

        // The caller holds `encoder` until it ends.
        void begin(id<MTLComputeCommandEncoder> encoder) {
            encoder_ = encoder;
            current_ = ++stamps_.encoders;
        }

        // Declares what these bytes reach, and in turn what that reaches, as a kernel may follow addresses from table
        // to table. Each reach is declared once per encoder, so a table that reaches itself ends.
        void reach(const MetalAllocation &allocation, uint64_t offsetBytes, uint64_t lengthBytes) {
            for (const TableReach &range : allocation.reaches) {
                if (range.offsetBytes >= offsetBytes + lengthBytes ||
                    offsetBytes >= range.offsetBytes + range.lengthBytes)
                    continue;
                Reach &resolved = resolve(range.reached);
                if (resolved.declaredIn == current_) continue;
                resolved.declaredIn = current_;
                use(resolved.allocations, true);
                for (const ReachedTable &table : resolved.tables)
                    reach(*table.allocation, table.offsetBytes, table.lengthBytes);
            }
        }

        // Declares the buffers of the command's table `index` and what they reach.
        void listed(size_t index, bool writes) {
            uint64_t &declared = stamps_.tables[index][writes];
            if (declared == current_) return;
            declared = current_;
            const PreparedTable &table = tables_[index];
            use(table.allocations, writes);
            for (const MetalBuffer::Impl *view : table.reaching)
                reach(*view->allocation, view->offsetBytes, view->lengthBytes);
        }

    private:
        // A view a reach names whose allocation is a table.
        struct ReachedTable {
            const MetalAllocation *allocation = nullptr;
            uint64_t offsetBytes = 0;
            uint64_t lengthBytes = 0;
        };

        // A resolved TableReach. It holds `source`, so that no other vector takes its address during encoding.
        struct Reach {
            std::shared_ptr<const std::vector<ReachedView>> source;
            std::vector<MetalAllocation *> allocations;
            std::vector<ReachedTable> tables;
            uint64_t declaredIn = 0;
        };

        Reach &resolve(const std::shared_ptr<const std::vector<ReachedView>> &source) {
            const auto known = std::ranges::find(reaches_, source, &Reach::source);
            if (known != reaches_.end()) return *known;
            Reach &added = reaches_.emplace_back();
            added.source = source;
            for (const ReachedView &view : *source) {
                const std::shared_ptr<MetalAllocation> allocation = view.allocation.lock();
                if (!allocation || !allocation->buffer) continue;
                added.allocations.push_back(allocation.get());
                if (!allocation->reaches.empty())
                    added.tables.push_back({allocation.get(), view.offsetBytes, view.lengthBytes});
            }
            return added;
        }

        void use(std::span<MetalAllocation *const> allocations, bool writes) {
            pending_.clear();
            for (MetalAllocation *allocation : allocations) {
                uint64_t &declared = allocation->declaredIn[writes];
                if (declared == current_) continue;
                declared = current_;
                pending_.push_back(allocation->buffer);
            }
            if (!pending_.empty())
                [encoder_ useResources:pending_.data()
                                 count:pending_.size()
                                 usage:writes ? MTLResourceUsageRead | MTLResourceUsageWrite : MTLResourceUsageRead];
        }

        EncoderStamps &stamps_;
        uint64_t current_ = 0;
        std::span<const PreparedTable> tables_;
        __unsafe_unretained id<MTLComputeCommandEncoder> encoder_ = nil;
        // A deque, so that a Reach stays in place while those it follows are resolved.
        std::deque<Reach> reaches_;
        std::vector<__unsafe_unretained id<MTLResource>> pending_;
    };

    EncoderStamps encoderStamps;

    std::function<void(uint64_t)> operationGuard;

#ifdef SPLASH_BACKEND_INSTRUMENTATION
    bool dispatchProfiling = false;
    std::vector<DispatchTiming> dispatchProfile;
    uint64_t lastCommandBuffers = 0;
    // Encodes a command's second part into its first part's buffer.
    bool wholeParts = false;
    // Copies a binding, counted from the last, after each dispatch of a pipeline with this name prefix.
    std::string everyPrefix;
    uint32_t everyFromLast = 0;
    std::vector<DispatchSnapshot> everySnapshots;

    // Splits a host step whose beside dispatches the snapshot comes among: those after it run after the step's work,
    // which reads nothing they write.
    static void insertSnapshot(std::vector<EventStep> &events, EventStep step) {
        for (EventStep &other : events)
            if (other.kind == EventStep::Kind::Host && other.before <= step.before &&
                step.before < other.before + other.beside)
                other.beside = step.before - other.before;
        events.insert(std::ranges::upper_bound(events, step.before, {}, &EventStep::before), std::move(step));
    }

    // None if `command` holds no dispatch of everyPrefix.
    std::optional<Command> withEverySnapshot(const Command &command, std::vector<EventStep> &events) {
        events.assign(command.events.begin(), command.events.end());
        bool any = false;
        for (size_t index = 0; index < command.dispatches.size(); ++index) {
            const ComputeDispatch &dispatch = command.dispatches[index];
            if (!dispatch.pipelineName.starts_with(everyPrefix)) continue;
            if (dispatch.buffers.size() <= everyFromLast || dispatch.bytes.empty())
                throw MetalBackendError("a snapshot's dispatch binds too few buffers or no parameters");
            const MetalBuffer view = dispatch.buffers[dispatch.buffers.size() - 1 - everyFromLast].buffer;
            const auto *bytes = static_cast<const uint8_t *>(dispatch.bytes[0].data);
            DispatchSnapshot taken{dispatch.pipelineName, {bytes, bytes + dispatch.bytes[0].sizeBytes}, {}};
            EventStep step;
            step.before = index + 1;
            step.kind = EventStep::Kind::Host;
            step.work = [this, view, taken = std::move(taken)]() mutable {
                const auto *contents = static_cast<const uint8_t *>(view.contents());
                if (!contents) throw MetalBackendError("a snapshot's view is not host-visible");
                taken.buffer.assign(contents, contents + view.sizeBytes());
                everySnapshots.push_back(taken);
            };
            insertSnapshot(events, std::move(step));
            any = true;
        }
        if (!any) return std::nullopt;
        return Command{command.dispatches, events};
    }

    bool capturing = false;
    std::vector<CapturedCommand> captured;

    // Each bytes binding points into the capture's own copy of the bytes.
    void capture(std::span<const ComputeDispatch> dispatches) {
        CapturedCommand command;
        command.dispatches.assign(dispatches.begin(), dispatches.end());
        for (ComputeDispatch &dispatch : command.dispatches)
            for (BytesBinding &binding : dispatch.bytes) {
                const auto *bytes = static_cast<const uint8_t *>(binding.data);
                binding.data = command.payloads.emplace_back(bytes, bytes + binding.sizeBytes).data();
            }
        captured.push_back(std::move(command));
    }
    bool stagedExpertTiles = false;
    // The next command that holds this pipeline copies these bindings after its first dispatch of it.
    std::string snapshotPipeline;
    std::vector<uint32_t> snapshotBindings;
    std::vector<std::vector<uint8_t>> snapshot;

    // None if `command` holds no dispatch of the snapshot's pipeline.
    std::optional<Command> withSnapshot(const Command &command, std::vector<EventStep> &events) {
        const auto at = std::ranges::find(command.dispatches, snapshotPipeline, &ComputeDispatch::pipelineName);
        if (at == command.dispatches.end()) return std::nullopt;
        std::vector<MetalBuffer> views;
        for (const uint32_t binding : snapshotBindings) {
            const auto bound = std::ranges::find(at->buffers, binding, &BufferBinding::index);
            if (bound == at->buffers.end())
                throw MetalBackendError("a snapshot's dispatch binds no buffer at " + std::to_string(binding));
            views.push_back(bound->buffer);
        }
        const size_t before = static_cast<size_t>(at - command.dispatches.begin()) + 1;
        EventStep step;
        step.before = before;
        step.kind = EventStep::Kind::Host;
        step.work = [this, views] {
            snapshot.clear();
            for (const MetalBuffer &view : views) {
                const auto *bytes = static_cast<const uint8_t *>(view.contents());
                snapshot.emplace_back(bytes, bytes + view.sizeBytes());
            }
        };
        events.assign(command.events.begin(), command.events.end());
        insertSnapshot(events, std::move(step));
        snapshotPipeline.clear();
        return Command{command.dispatches, events};
    }
#endif
    __strong id<MTLDevice> device = nil;
    __strong id<MTLCommandQueue> queue = nil;
    // The queue used by submitAside(), starting with its first work item.
    __strong id<MTLCommandQueue> asideQueue = nil;
    // Runs the notify() callbacks of the backend's shared events, on a serial queue.
    __strong MTLSharedEventListener *eventListener = nil;
    // Allocations hold it weakly: they may outlive the backend.
    std::shared_ptr<Residency> residency;
    __strong id<MTLLibrary> library = nil;
    // Looked up for every dispatch, so a hit allocates nothing. The submitting thread's alone.
    std::unordered_map<PipelineKey, id<MTLComputePipelineState>,
                       PipelineKeyHash, PipelineKeyEqual>
        pipelines;
    std::atomic<bool> serving{false};
    std::atomic<uint64_t> pipelinesWhileServing{0};

    DeviceCapabilities capabilities;
    std::shared_ptr<AllocationAccounting> accounting =
        std::make_shared<AllocationAccounting>();
    std::shared_ptr<BackendAsyncState> asyncState;

    void sampleDeviceMemory() const noexcept {
        asyncState->sampleDeviceMemory();
    }

    void ensureHealthy() const {
        asyncState->ensureHealthy();
    }

    void markUnhealthy(std::string reason) {
        asyncState->markUnhealthy(std::move(reason));
    }

    // Retained, never autoreleased: the serving thread's autorelease pool never drains, so the memory would stay.
    NS_RETURNS_RETAINED id<MTLBuffer> newBuffer(uint64_t bytes, BufferStorage storage,
                                                NSString *label) {
        MTLResourceOptions options = storage == BufferStorage::Shared
            ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
        id<MTLBuffer> buffer = [device newBufferWithLength:bytes
                                                   options:options];
        if (!buffer)
            throw MetalAllocationError("Metal buffer allocation failed");
        if (label) buffer.label = label;
        return buffer;
    }

    // Throws unless `buffer` is a whole buffer of this backend.
    MetalAllocation &baseAllocation(const MetalBuffer &buffer) const {
        if (!buffer.impl_ ||
            buffer.impl_->allocation->accounting.get() != accounting.get())
            throw MetalBackendError("Metal buffer is not a buffer of this backend");
        MetalAllocation &allocation = *buffer.impl_->allocation;
        if (buffer.impl_->offsetBytes ||
            buffer.impl_->lengthBytes != allocation.length)
            throw MetalBackendError("a view's memory is its base buffer's");
        return allocation;
    }

    // Each compilation holds memory of its own; more at once would outgrow the free memory a start keeps.
    static constexpr size_t kPipelinesCreatedAtOnce = 4;

    // Creates the missing pipelines together and caches them before it throws the first failure in dispatch order.
    void resolvePipelines(std::span<PreparedDispatch> dispatches) {
        std::vector<PipelineKeyView> missing;
        for (PreparedDispatch &item : dispatches) {
            const PipelineKeyView key{item.source->pipelineName, item.source->constants};
            if (key.name.empty()) throw MetalBackendError("Metal pipeline name must not be empty");
            if (const auto cached = pipelines.find(key); cached != pipelines.end())
                item.pipeline = cached->second;
            else if (std::ranges::none_of(missing, [&](PipelineKeyView known) { return PipelineKeyEqual{}(known, key); }))
                missing.push_back(key);
        }
        if (!missing.empty()) {
            createPipelines(missing);
            for (PreparedDispatch &item : dispatches)
                if (!item.pipeline)
                    item.pipeline =
                        pipelines.find(PipelineKeyView{item.source->pipelineName, item.source->constants})->second;
        }
        for (const PreparedDispatch &item : dispatches)
            if (item.threadCount > item.pipeline.maxTotalThreadsPerThreadgroup)
                throw MetalBackendError("threadsPerThreadgroup exceeds pipeline capability");
    }

    // None of `keys` may be cached. Caches each pipeline created, then throws the first failure.
    void createPipelines(std::span<const PipelineKeyView> keys) {
        struct Creation {
            __strong id<MTLComputePipelineState> pipeline = nil;
            double milliseconds = 0;
            std::exception_ptr failure;
        };
        std::vector<Creation> creations(keys.size());
        Creation *created = creations.data();
        const PipelineKeyView *requested = keys.data();
#ifdef SPLASH_BACKEND_INSTRUMENTATION
        const bool staged = stagedExpertTiles;
#else
        constexpr bool staged = false;
#endif
        std::atomic<size_t> claimed{0};
        std::atomic<size_t> *next = &claimed;
        dispatch_apply(std::min(keys.size(), kPipelinesCreatedAtOnce), DISPATCH_APPLY_AUTO, ^(size_t) {
            for (size_t index = next->fetch_add(1); index < keys.size(); index = next->fetch_add(1)) {
                @autoreleasepool {
                    const auto started = AwakeClock::now();
                    try {
                        created[index].pipeline = createPipeline(device, library, requested[index].name,
                                                                 requested[index].constants, staged);
                    } catch (...) {
                        created[index].failure = std::current_exception();
                    }
                    created[index].milliseconds = millisecondsSince(started);
                }
            }
        });
        for (size_t index = 0; index < keys.size(); ++index) {
            if (!creations[index].pipeline) continue;
            const PipelineKeyView key = keys[index];
            pipelines.emplace(PipelineKey{std::string(key.name), {key.constants.begin(), key.constants.end()}},
                              creations[index].pipeline);
            noteCreated(key.name, key.constants, creations[index].milliseconds);
        }
        sampleDeviceMemory();
        for (const Creation &creation : creations)
            if (creation.failure) std::rethrow_exception(creation.failure);
    }

    // From this creation time on, a pipeline created while serving is logged as a warning.
    static constexpr double kNoticedPipelineMs = 100;

    // Once serving began, counts and logs a pipeline that a request waited for.
    void noteCreated(std::string_view name, std::span<const uint32_t> constants, double milliseconds) {
        if (!serving.load(std::memory_order_relaxed)) return;
        pipelinesWhileServing.fetch_add(1, std::memory_order_relaxed);
        std::string values;
        for (const uint32_t value : constants)
            values += (values.empty() ? "(" : ",") + std::to_string(value);
        if (!values.empty()) values += ')';
        if (milliseconds >= kNoticedPipelineMs)
            logWarning("Metal created pipeline ", name, values, " while serving, in ", milliseconds,
                       " ms: no warmup of the start created it");
        else
            logLine("Metal created pipeline ", name, values, " while serving, in ", milliseconds, " ms");
    }

    // A pipeline the backend dispatches itself, kept outside the cache.
    id<MTLComputePipelineState> newPipeline(id<MTLLibrary> source, std::string_view name) {
        const auto started = AwakeClock::now();
        id<MTLComputePipelineState> result = createPipeline(device, source, name, {}, false);
        noteCreated(name, {}, millisecondsSince(started));
        return result;
    }

    // Offsets give the cache lines, as an allocation starts on a page.
    static bool shareLine(const MetalBuffer::Impl &a, const MetalBuffer::Impl &b) noexcept {
        return a.allocation == b.allocation && a.lengthBytes && b.lengthBytes &&
               a.offsetBytes / kCacheLineBytes <= (b.offsetBytes + b.lengthBytes - 1) / kCacheLineBytes &&
               b.offsetBytes / kCacheLineBytes <= (a.offsetBytes + a.lengthBytes - 1) / kCacheLineBytes;
    }

    // A host step's work writes `writes` while `dispatch` runs, so the two may share no cache line.
    static void requireApart(const MetalBuffer::Impl &buffer, const std::vector<MetalBuffer> &writes,
                             const ComputeDispatch &dispatch) {
        for (const MetalBuffer &written : writes)
            if (shareLine(buffer, *written.impl_))
                throw MetalBackendError("host step's beside dispatch '" + dispatch.pipelineName +
                                        "' uses a 128-byte line of a buffer its work writes");
    }

    // A dispatch `uses` the buffer at `place` `index`: it must be this backend's and, where the command runs, have memory.
    void requireBuffer(const MetalBuffer &buffer, const ComputeDispatch &dispatch, bool runs, std::string_view uses,
                       std::string_view place, uint64_t index) const {
        const auto refuse = [&](std::string_view why) {
            std::ostringstream message;
            message << "compute dispatch '" << dispatch.pipelineName << "' " << why << " at " << place << ' ' << index;
            throw MetalBackendError(message.str());
        };
        if (!buffer.impl_) refuse("contains an empty buffer");
        if (buffer.impl_->allocation->accounting.get() != accounting.get())
            throw MetalBackendError("compute dispatch buffer belongs to another backend");
        if (runs && !buffer.impl_->allocation->buffer) refuse(std::string(uses) + " released memory");
    }

    // `events` are in dispatch order.
    PreparedCommand prepare(std::span<const ComputeDispatch> dispatches, std::span<const EventStep> events = {},
                            bool runs = true) {
        if (dispatches.empty()) {
            throw MetalBackendError("Metal command must contain a dispatch");
        }
        PreparedCommand command;
        command.dispatches.reserve(dispatches.size());
        // A command has at most a table per dispatch.
        command.tables.reserve(dispatches.size());
        // The index may be from an earlier command, even one whose preparation failed.
        const auto retain = [&](const std::shared_ptr<MetalAllocation> &allocation) {
            auto &owners = command.retainedAllocations;
            const size_t index = allocation->ownerIndex;
            if (index < owners.size() && owners[index] == allocation) return;
            allocation->ownerIndex = owners.size();
            owners.push_back(allocation);
        };
        auto step = events.begin();
        for (size_t index = 0; index < dispatches.size(); ++index) {
            const ComputeDispatch &dispatch = dispatches[index];
            // The buffers written by the step this dispatch runs beside.
            while (step != events.end() && step->before + step->beside <= index) ++step;
            const std::vector<MetalBuffer> *writes =
                step != events.end() && step->before <= index ? &step->writes : nullptr;
            PreparedDispatch item;
            item.source = &dispatch;
            item.groups = metalSize(dispatch.threadgroups, "threadgroups");
            item.threads = metalSize(
                dispatch.threadsPerThreadgroup, "threadsPerThreadgroup");
            if (multiplyOverflows(dispatch.threadsPerThreadgroup.x,
                                  dispatch.threadsPerThreadgroup.y) ||
                multiplyOverflows(dispatch.threadsPerThreadgroup.x *
                                      dispatch.threadsPerThreadgroup.y,
                                  dispatch.threadsPerThreadgroup.z)) {
                throw MetalBackendError("threadsPerThreadgroup size overflows");
            }
            item.threadCount = dispatch.threadsPerThreadgroup.x *
                dispatch.threadsPerThreadgroup.y *
                dispatch.threadsPerThreadgroup.z;

            uint32_t indices = 0;
            const auto claim = [&](uint32_t index) {
                if (index >= kBufferArgumentEntries) {
                    throw MetalBackendError(
                        "compute binding index exceeds the argument table");
                }
                if (indices & (uint32_t{1} << index)) {
                    throw MetalBackendError("duplicate compute binding index");
                }
                indices |= uint32_t{1} << index;
            };
            for (const BufferBinding &binding : dispatch.buffers) {
                requireBuffer(binding.buffer, dispatch, runs, "binds", "index", binding.index);
                claim(binding.index);
                retain(binding.buffer.impl_->allocation);
                item.bufferIndices |= uint32_t{1} << binding.index;
                if (writes) requireApart(*binding.buffer.impl_, *writes, dispatch);
            }
            for (const BytesBinding &binding : dispatch.bytes) {
                if (!binding.data || !binding.sizeBytes) {
                    throw MetalBackendError("compute byte binding is empty");
                }
                claim(binding.index);
            }
            // An address table takes its entry as bytes do; its buffers are checked and resolved once per command.
            if (const std::vector<MetalBuffer> *source = dispatch.addresses.buffers.get()) {
                if (source->empty() || source->size() * sizeof(uint64_t) > kBytesArgumentLimit) {
                    std::ostringstream message;
                    message << "compute dispatch '" << dispatch.pipelineName << "' reaches " << source->size()
                            << " addresses; a table holds 1 to " << kBytesArgumentLimit / sizeof(uint64_t);
                    throw MetalBackendError(message.str());
                }
                const auto known = std::ranges::find(command.tables, source, &PreparedTable::source);
                item.table = static_cast<size_t>(known - command.tables.begin());
                if (known == command.tables.end()) {
                    PreparedTable &table = command.tables.emplace_back();
                    table.source = source;
                    table.addresses.reserve(source->size());
                    for (size_t entry = 0; entry < source->size(); ++entry) {
                        const MetalBuffer &buffer = (*source)[entry];
                        requireBuffer(buffer, dispatch, true, "reaches", "address", entry);
                        retain(buffer.impl_->allocation);
                        MetalAllocation *allocation = buffer.impl_->allocation.get();
                        table.addresses.push_back(allocation->buffer.gpuAddress + buffer.impl_->offsetBytes);
                        if (std::ranges::find(table.allocations, allocation) == table.allocations.end())
                            table.allocations.push_back(allocation);
                        if (!allocation->reaches.empty()) table.reaching.push_back(buffer.impl_.get());
                    }
                }
                claim(dispatch.addresses.index);
                const PreparedTable &table = command.tables[item.table];
                if (writes)
                    for (const MetalBuffer &written : *writes)
                        if (std::ranges::find(table.allocations, written.impl_->allocation.get()) !=
                            table.allocations.end())
                            for (const MetalBuffer &buffer : *table.source)
                                requireApart(*buffer.impl_, *writes, dispatch);
            }
            // Metal wants an indirect grid at a multiple of 4 bytes from the allocation's start, not the view's.
            const IndirectGrid &grid = dispatch.indirectThreadgroups;
            if (grid.buffer) {
                const MetalBuffer::Impl &arguments = *grid.buffer.impl_;
                if (arguments.allocation->accounting.get() != accounting.get() ||
                    !arguments.allocation->buffer ||
                    (arguments.offsetBytes + grid.offsetBytes) %
                        sizeof(uint32_t) ||
                    grid.offsetBytes > arguments.lengthBytes ||
                    arguments.lengthBytes - grid.offsetBytes <
                        3 * sizeof(uint32_t)) {
                    throw MetalBackendError(
                        "compute dispatch '" + dispatch.pipelineName +
                        "' reads its grid outside a buffer of this backend");
                }
                if (writes) requireApart(arguments, *writes, dispatch);
                retain(arguments.allocation);
            }
            command.dispatches.push_back(item);
        }

        resolvePipelines(command.dispatches);
        return command;
    }

    // The buffers a host step adds after the one it ends, in queue order.
    struct HostStepJoin {
        __strong id<MTLCommandBuffer> beside = nil, awake = nil, next = nil;
    };

    // Ends `command` with host step `step` and returns the buffer for the dispatches after it. That is always a new
    // buffer: only a buffer's start makes what the CPU wrote visible to the GPU, a wait inside one does not.
    template <class Fail>
    id<MTLCommandBuffer> encodeHostStep(id<MTLCommandBuffer> command, std::vector<id<MTLCommandBuffer>> &leading,
                                        std::shared_ptr<HostSteps> &steps, uint64_t sequence, const EventStep &step,
                                        HostStepJoin &join, Fail &&failEncoding) {
        if (!steps) {
            steps = std::make_shared<HostSteps>();
            steps->backend = asyncState;
            steps->sequence = sequence;
            steps->readyEvent = [device newSharedEvent];
            if (!steps->readyEvent) failEncoding("unable to create Metal shared event");
            if (hostStepSpin) steps->releases = hostStepSpin->releases;
        }
        const uint64_t ready = steps->steps.size() + 1;
        [command encodeSignalEvent:steps->readyEvent value:ready];
        HostStepJoin made;
        if (step.beside) {
            made.beside = [queue commandBuffer];
            if (!made.beside) failEncoding("unable to create Metal command buffer");
        }
        std::optional<uint32_t> released;
        if (step.gpu == HostStepGpu::Awake && hostStepSpin) {
            made.awake = [queue commandBuffer];
            if (!made.awake) failEncoding("unable to create Metal command buffer");
            // Without this wait the spin could run ahead of the work before the step and hold it up.
            [made.awake encodeWaitForEvent:steps->readyEvent value:ready];
            released = encodeSpin(*hostStepSpin, made.awake, kHostStepWaitLoads, failEncoding);
        }
        made.next = [queue commandBuffer];
        if (!made.next) failEncoding("unable to create Metal command buffer");
        steps->steps.push_back(
            {ready, step.work, step.timed, step.then, command, made.next, 0.0, 0.0, released, steps->lastBeside});
        if (made.beside) steps->lastBeside = made.beside;
        // Nothing may fail from here to the commit: `leading` holds the buffers handed on.
        leading.push_back(command);
        steps->commitAfter(command, ready - 1);
        if (step.kind == EventStep::Kind::Hold) {
            std::lock_guard lock(steps->commitMutex);
            steps->hold = ready;
        } else {
            hostStepRunner->add(steps, steps->steps.back());
        }
        join = made;
        return made.beside ? made.beside : joinHostStep(join, leading, *steps);
    }

    // Call once a step's beside dispatches are encoded: hands on their buffer and the spin's, and returns the next.
    id<MTLCommandBuffer> joinHostStep(HostStepJoin &join, std::vector<id<MTLCommandBuffer>> &leading,
                                      HostSteps &steps) {
        for (id<MTLCommandBuffer> buffer : {join.beside, join.awake}) {
            if (!buffer) continue;
            leading.push_back(buffer);
            steps.commitAfter(buffer, steps.steps.size() - 1);
        }
        id<MTLCommandBuffer> next = join.next;
        join = {};
        return next;
    }

    // Encodes one thread that spins until the release counter reaches the returned value, at most `loads` loads.
    template <class Fail>
    static uint32_t encodeSpin(HostStepSpin &spin, id<MTLCommandBuffer> buffer, uint32_t loads, Fail &&fail) {
        id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
        if (!encoder) fail("unable to create Metal compute encoder");
        const uint32_t release[2] = {++spin.sequence, loads};
        [encoder setComputePipelineState:spin.pipeline];
        [encoder setBuffer:spin.releases offset:0 atIndex:0];
        [encoder setBytes:release length:sizeof(release) atIndex:1];
        [encoder setBuffer:spin.releases offset:kHostStepSeenOffset atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [encoder endEncoding];
        return release[0];
    }

    // Seen: a spin ended at its release. Unseen: it ran past it. Late: none was spinning at its release.
    enum class SpinCheck : uint8_t { Seen, Unseen, Late };

    SpinCheck runSpinCheck(HostStepSpin &spin) {
        const auto fail = [](std::string message) { throw MetalBackendError(std::move(message)); };
        id<MTLCommandQueue> checkQueue = [device newCommandQueue];
        if (!checkQueue) fail("unable to create Metal command queue");
        const auto *seen = reinterpret_cast<const uint32_t *>(
            static_cast<const uint8_t *>(spin.releases.contents) + kHostStepSeenOffset);
        for (const auto delay : kHostStepCheckDelays) {
            id<MTLCommandBuffer> buffer = [checkQueue commandBuffer];
            if (!buffer) fail("unable to create Metal command buffer");
            const uint32_t value = encodeSpin(spin, buffer, hostStepCheckLoads(delay), fail);
            [buffer commit];
            std::this_thread::sleep_for(delay);
            const double released = awakeSeconds();
            release(spin.releases, value);
            [buffer waitUntilCompleted];
            if (buffer.status != MTLCommandBufferStatusCompleted)
                fail("a GPU spin failed: " + errorDescription(buffer.error));
            // A spin that was not running at its release shows nothing: try again with a later release.
            if (buffer.GPUStartTime >= released || buffer.GPUEndTime <= released) continue;
            // Nor does one that saw it at its first load, as the release may have come before.
            if (seen[0] == value && seen[1] == 0) continue;
            return seen[0] == value ? SpinCheck::Seen : SpinCheck::Unseen;
        }
        return SpinCheck::Late;
    }

    // host_step_wait relies on a memory scope that Metal's public headers leave out. Should a Metal release stop
    // honoring it, each awake step would wait out the spin's bound, so awake steps spin only once this check passed.
    void checkHostStepSpin() {
        @autoreleasepool {
            try {
                HostStepSpin spin = newHostStepSpin();
                switch (runSpinCheck(spin)) {
                case SpinCheck::Seen:
                    hostStepSpin = std::move(spin);
                    nextSpinCheck = AwakeClock::time_point::max();
                    return;
                case SpinCheck::Unseen:
                    logWarning("Metal host steps run without keeping the GPU awake: a GPU spin did not see the "
                               "CPU's release (host_step_wait), so the work after each step starts later");
                    nextSpinCheck = AwakeClock::time_point::max();
                    return;
                case SpinCheck::Late:
                    nextSpinCheck = AwakeClock::now() + kHostStepSpinRecheck;
                    return;
                }
            } catch (const std::exception &error) {
                logWarning("Metal host steps run without keeping the GPU awake (", error.what(),
                           "), so the work after each step starts later");
                nextSpinCheck = AwakeClock::time_point::max();
            }
        }
    }

    HostStepSpin newHostStepSpin() {
        if (!hostStepWait) hostStepWait = newPipeline(loadLibrary(device, hostStepLibraryPath), "host_step_wait");
        HostStepSpin spin;
        spin.pipeline = hostStepWait;
        spin.releases = newBuffer(kHostStepSeenOffset + 2 * sizeof(uint32_t), BufferStorage::Shared,
                                  @"host-step releases");
        std::memset(spin.releases.contents, 0, spin.releases.length);
        return spin;
    }

    // Whether a command's first part is committed before its second is built.
    bool firstPartAhead() const noexcept {
#ifdef SPLASH_BACKEND_INSTRUMENTATION
        return !wholeParts;
#else
        return true;
#endif
    }

    // Call before any of the command's event steps is encoded.
    void prepareSteps(std::span<const EventStep> events) {
        if (!hostStepSpin && AwakeClock::now() >= nextSpinCheck &&
            std::ranges::any_of(events, [](const EventStep &step) { return step.gpu == HostStepGpu::Awake; }))
            checkHostStepSpin();
        if (!hostStepRunner &&
            std::ranges::any_of(events, [](const EventStep &step) { return step.kind == EventStep::Kind::Host; }))
            hostStepRunner = std::make_unique<HostStepRunner>();
    }

    // Encodes and commits a command whose dispatches index `tables`. With `rest` they are its first part, committed
    // before `rest` builds the second, which goes into the same ticket.
    CommandTicket commit(std::span<const PreparedDispatch> dispatches,
                         std::span<const PreparedTable> tables,
                         std::span<const EventStep> events,
                         std::vector<std::shared_ptr<MetalAllocation>> retained,
                         CommandCompletion completion,
                         const std::function<Command()> &rest = {},
                         const std::function<Command()> &tailPart = {},
                         bool continuesTail = false,
                         std::function<void(bool, double)> firstEnded = {},
                         const std::shared_ptr<CommandPace::State> &pace = {}) {
        if (pace) {
            const auto host = [](const EventStep &step) { return step.kind == EventStep::Kind::Host; };
            if (std::ranges::any_of(std::ranges::find_if_not(events, host), events.end(), host))
                throw MetalBackendError("a paced command has a host step after an event of another agent");
        }
        // Take the tail only once the submission began: a command refused before then leaves it to the next one.
        std::shared_ptr<CommandTail> continued;
        if (continuesTail) {
            if (!tail || tail->after != asyncState->lastSequence())
                throw MetalBackendError("a command continues no tail of the command before it");
        } else {
            // A refused submission must neither wait for nor consume the tail of a command still in flight.
            if (tail && asyncState->hasActiveSubmission())
                throw MetalBackendError("Metal backend already has an in-flight command");
            settleTail();
        }
        // Before the submission: a runner that cannot start leaves nothing held.
        prepareSteps(events);
        auto ticketState = std::make_shared<CommandTicket::State>();
        ticketState->backend = asyncState;
        ticketState->completion = std::move(completion);
        ticketState->retainedAllocations = std::move(retained);
        ticketState->sequence = asyncState->beginSubmission();
        if (continuesTail) continued = std::move(tail);

        auto failEncoding = [](std::string message) { throw MetalBackendError(std::move(message)); };
        // Why a second part or the tail was not built.
        std::exception_ptr unbuilt;

        auto wallStart = AwakeClock::now();
        // The buffers are handed on one by one, so that the GPU starts while the rest is still encoded.
        residency->use();
        // The serving loop's autorelease pool never drains, so what Metal autoreleases must end with this submission.
        @autoreleasepool {
            // The buffers before `command` handed on to be committed.
            std::vector<id<MTLCommandBuffer>> leading;
            // A failure here marks the backend unhealthy. The buffers handed on still run, so the backend keeps their
            // allocations, and their submission, which owners read as a command in flight before they free memory.
            try {
                id<MTLCommandBuffer> command = [queue commandBuffer];
                if (!command) {
                    failEncoding("unable to create Metal command buffer");
                }
                ticketState->wallStart = wallStart;
                const auto commitEncoded = [&](id<MTLCommandBuffer> buffer) {
                    if (pace)
                        CommandPace::State::add(pace, buffer, ticketState->hostSteps);
                    else if (const std::shared_ptr<HostSteps> &steps = ticketState->hostSteps)
                        steps->commitAfter(buffer, steps->steps.size());
                    else
                        [buffer commit];
                };
                // Encodes a part and leaves in `command` the last buffer its steps add, with its encoding ended.
                const auto encode = [&](std::span<const PreparedDispatch> dispatches,
                                        std::span<const PreparedTable> tables,
                                        std::span<const EventStep> events) {
                    id<MTLComputeCommandEncoder> encoder = nil;
                    auto step = events.begin();
                    size_t joinAt = 0;
                    HostStepJoin join;
                    const auto encodeSteps = [&](size_t encoded) {
                        if (joinAt && joinAt == encoded) {
                            if (encoder) {
                                [encoder endEncoding];
                                encoder = nil;
                            }
                            command = joinHostStep(join, leading, *ticketState->hostSteps);
                            joinAt = 0;
                        }
                        for (; step != events.end() && step->before == encoded; ++step) {
                            if (encoder) {
                                [encoder endEncoding];
                                encoder = nil;
                            }
                            if (step->kind == EventStep::Kind::Host || step->kind == EventStep::Kind::Hold) {
                                command = encodeHostStep(command, leading, ticketState->hostSteps,
                                                         ticketState->sequence, *step, join, failEncoding);
                                if (step->beside) joinAt = encoded + step->beside;
                                continue;
                            }
                            id<MTLSharedEvent> event =
                                (__bridge id<MTLSharedEvent>)step->event.nativeHandle();
                            if (step->kind == EventStep::Kind::Wait) {
                                [command encodeWaitForEvent:event value:step->value];
                                continue;
                            }
                            [command encodeSignalEvent:event value:step->value];
                            // A buffer that fails may end without its signal, and an agent waiting on that would stall
                            // until a timeout: the CPU delivers the signal instead.
                            const SharedEvent signaled = step->event;
                            const uint64_t value = step->value;
                            [command addCompletedHandler:^(id<MTLCommandBuffer> ended) {
                                if (ended.status == MTLCommandBufferStatusError)
                                    signaled.signal(value);
                            }];
                            leading.push_back(command);
                            commitEncoded(command);
                            command = [queue commandBuffer];
                            if (!command) {
                                failEncoding("unable to create Metal command buffer");
                            }
                        }
                    };
                    // By argument table entry. The ticket and the dispatches keep the buffers alive.
                    __unsafe_unretained id<MTLBuffer> buffers[kBufferArgumentEntries];
                    NSUInteger offsets[kBufferArgumentEntries];
                    EncoderResidency encoderResidency(encoderStamps, tables);
                    for (size_t index = 0; index < dispatches.size(); ++index) {
                        encodeSteps(index);
                        const PreparedDispatch &item = dispatches[index];
                        const ComputeDispatch &dispatch = *item.source;
                        if (!encoder) {
                            encoder = [command computeCommandEncoder];
                            if (!encoder) {
                                failEncoding("unable to create Metal compute encoder");
                            }
                            encoderResidency.begin(encoder);
                        }
                        [encoder setComputePipelineState:item.pipeline];
                        for (const BufferBinding &binding : dispatch.buffers) {
                            const MetalBuffer::Impl &buffer = *binding.buffer.impl_;
                            buffers[binding.index] = buffer.allocation->buffer;
                            offsets[binding.index] = buffer.offsetBytes;
                            encoderResidency.reach(*buffer.allocation, buffer.offsetBytes, buffer.lengthBytes);
                        }
                        // One call per run of consecutive entries.
                        for (uint32_t unbound = item.bufferIndices; unbound;) {
                            const uint32_t first = std::countr_zero(unbound);
                            const uint32_t count = std::countr_one(unbound >> first);
                            [encoder setBuffers:buffers + first
                                        offsets:offsets + first
                                      withRange:NSMakeRange(first, count)];
                            unbound &= ~(((uint32_t{1} << count) - 1) << first);
                        }
                        for (const BytesBinding &binding : dispatch.bytes) {
                            [encoder setBytes:binding.data
                                       length:binding.sizeBytes
                                      atIndex:binding.index];
                        }
                        if (item.table != PreparedDispatch::kNoTable) {
                            encoderResidency.listed(item.table, dispatch.addresses.writes);
                            const PreparedTable &table = tables[item.table];
                            [encoder setBytes:table.addresses.data()
                                       length:table.addresses.size() * sizeof(uint64_t)
                                      atIndex:dispatch.addresses.index];
                        }
                        const IndirectGrid &grid = dispatch.indirectThreadgroups;
                        if (grid.buffer) {
                            const MetalBuffer::Impl &arguments = *grid.buffer.impl_;
                            [encoder
                                dispatchThreadgroupsWithIndirectBuffer:
                                    arguments.allocation->buffer
                                                  indirectBufferOffset:
                                    arguments.offsetBytes + grid.offsetBytes
                                                 threadsPerThreadgroup:item.threads];
                        } else {
                            [encoder dispatchThreadgroups:item.groups
                                     threadsPerThreadgroup:item.threads];
                        }
                    }
                    encodeSteps(dispatches.size());
                    if (encoder) [encoder endEncoding];
                };
                encode(dispatches, tables, events);
                size_t dispatchCount = dispatches.size();
                if (rest) {
                    // The GPU runs the first part while the second is built; its failure is the command's.
                    const bool ahead = firstPartAhead() || firstEnded;
                    if (ahead) {
                        if (firstEnded)
                            [command addCompletedHandler:^(id<MTLCommandBuffer> ended) {
                                firstEnded(ended.status == MTLCommandBufferStatusCompleted, ended.GPUEndTime);
                            }];
                        leading.push_back(command);
                        commitEncoded(command);
                    }
                    // If the second part cannot be built, an empty buffer ends the command, and the submission throws
                    // why once the first part ended, in place of the completion's notice.
                    Command second;
#ifdef SPLASH_BACKEND_INSTRUMENTATION
                    std::vector<EventStep> snapshotEvents;
#endif
                    std::optional<PreparedCommand> prepared;
                    try {
                        second = rest();
#ifdef SPLASH_BACKEND_INSTRUMENTATION
                        if (!snapshotPipeline.empty())
                            second = withSnapshot(second, snapshotEvents).value_or(second);
#endif
                        [[maybe_unused]] const NSUInteger buffers =
                            checkEvents(second.events, second.dispatches.size(), ahead ? 1 : 0);
#ifdef SPLASH_BACKEND_INSTRUMENTATION
                        lastCommandBuffers = buffers;
#endif
                        prepareSteps(second.events);
                        prepared = prepare(second.dispatches, second.events);
                    } catch (...) {
                        unbuilt = std::current_exception();
                        ticketState->completion = {};
                    }
                    if (ahead) {
                        command = [queue commandBuffer];
                        if (!command) {
                            failEncoding("unable to create Metal command buffer");
                        }
                    }
                    if (prepared) {
                        ticketState->retainedAllocations.insert(
                            ticketState->retainedAllocations.end(),
                            std::make_move_iterator(prepared->retainedAllocations.begin()),
                            std::make_move_iterator(prepared->retainedAllocations.end()));
                        encode(prepared->dispatches, prepared->tables, second.events);
                        dispatchCount += second.dispatches.size();
                    }
                }
                ticketState->leadingCommands = leading;
                if (continued) {
                    ticketState->leadingCommands.insert(ticketState->leadingCommands.begin(), continued->buffer);
                    ticketState->continuesTail = true;
                }

                // The handler holds the ticket's state strongly: once a waiter gives up on the command, this keeps the
                // retained allocations until the GPU ends.
                [command addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                    ticketState->finishCommand(completed);
                }];
                const HostSteps *steps = ticketState->hostSteps.get();
                // Without the Hold, which the runner never takes up.
                asyncState->commitSubmission(ticketState->sequence, command, dispatchCount,
                    steps ? steps->steps.size() - (steps->hold != 0) : 0,
                    [weakTicket = std::weak_ptr(ticketState)](
                        id<MTLCommandBuffer> completed) {
                        if (auto ticket = weakTicket.lock())
                            ticket->finishCommand(completed);
                    },
                    [&](id<MTLCommandBuffer> buffer) {
                        if (pace) CommandPace::State::finish(pace, buffer, ticketState->hostSteps);
                        else commitEncoded(buffer);
                    });
                // A tail that cannot be built is a mistake, thrown once the command ended. One that Metal gives no
                // buffer or encoder is left out: the next command finds none to continue.
                std::optional<PreparedCommand> preparedTail;
                if (tailPart && !unbuilt) {
                    try {
                        const Command built = tailPart();
                        if (!built.events.empty()) throw MetalBackendError("a command's tail has no event steps");
                        preparedTail = prepare(built.dispatches);
                    } catch (...) {
                        unbuilt = std::current_exception();
                    }
                }
                if (preparedTail) {
                    try {
                        command = [queue commandBuffer];
                        if (!command) failEncoding("unable to create Metal command buffer");
                        encode(preparedTail->dispatches, preparedTail->tables, {});
                        auto made = std::make_shared<CommandTail>();
                        made->buffer = command;
                        made->after = ticketState->sequence;
                        made->hostSteps = ticketState->hostSteps;
                        made->end->backend = asyncState;
                        made->end->retainedAllocations = std::move(preparedTail->retainedAllocations);
                        const std::shared_ptr<CommandTail::End> end = made->end;
                        [command addCompletedHandler:^(id<MTLCommandBuffer> ended) {
                            end->finish(ended);
                        }];
                        commitEncoded(command);
                        tail = std::move(made);
                    } catch (...) {
                        if (!tailLeftOut) {
                            tailLeftOut = true;
                            constexpr std::string_view kLeftOut =
                                ": the GPU does not run its work behind the command; tails left out later are not "
                                "logged";
                            try {
                                throw;
                            } catch (const std::exception &error) {
                                logWarning("Metal left a command's tail out (", error.what(), ")", kLeftOut);
                            } catch (...) {
                                logWarning("Metal left a command's tail out", kLeftOut);
                            }
                        }
                    }
                }
            } catch (...) {
                std::string reason = "Metal command encoding failed";
                try {
                    throw;
                } catch (const std::exception &error) {
                    reason += std::string(": ") + error.what();
                } catch (...) {
                }
                markUnhealthy(std::move(reason));
                // HostSteps holds the buffers weakly, so the state must keep those handed on.
                if (leading.empty()) {
                    asyncState->releaseSubmission(ticketState->sequence);
                } else {
                    ticketState->leadingCommands = leading;
                    abandonedCommands.push_back(ticketState);
                }
                throw;
            }
        }
        CommandTicket ticket(std::move(ticketState));
        // Unwinding destroys the ticket, which waits for what was handed on.
        if (unbuilt) std::rethrow_exception(unbuilt);
        return ticket;
    }

#ifdef SPLASH_BACKEND_INSTRUMENTATION
    // Runs each dispatch as a command of its own and returns a completed ticket with the summed timing. Host steps run
    // in order between the dispatches.
    CommandTicket submitProfiled(std::span<const ComputeDispatch> dispatches,
                                 std::span<const EventStep> events,
                                 CommandCompletion completion) {
        if (std::ranges::any_of(events, [](const EventStep &step) { return step.kind != EventStep::Kind::Host; }))
            throw MetalBackendError("dispatch profiling does not replay event steps");
        const PreparedCommand command = prepare(dispatches, events);
        CommandTiming total;
        auto step = events.begin();
        const auto runSteps = [&](size_t before) {
            for (; step != events.end() && step->before == before; ++step) {
                step->work();
                if (step->then) step->then();
            }
        };
        for (size_t index = 0; index < command.dispatches.size(); ++index) {
            runSteps(index);
            const PreparedDispatch &item = command.dispatches[index];
            const CommandTiming timing =
                commit({&item, 1}, command.tables, {}, command.retainedAllocations, {}).wait();
            dispatchProfile.push_back(
                {item.source->pipelineName, timing.gpuSeconds});
            total.gpuSeconds += timing.gpuSeconds;
            total.wallSeconds += timing.wallSeconds;
        }
        runSteps(command.dispatches.size());
        auto ticketState = std::make_shared<CommandTicket::State>();
        ticketState->backend = asyncState;
        ticketState->sequence = asyncState->beginSubmission();
        ticketState->timing = total;
        ticketState->completed = true;
        if (completion) completion();
        return CommandTicket(std::move(ticketState));
    }
#endif

    std::string hostStepLibraryPath;
    __strong id<MTLComputePipelineState> hostStepWait = nil;
    // Empty until the spin check passed: awake steps then run as plain ones.
    std::optional<HostStepSpin> hostStepSpin;
    // The first command with an awake step from this time on checks the spin.
    AwakeClock::time_point nextSpinCheck{};
    // Commands whose encoding failed after buffers were handed on: those still run and use what these hold.
    std::vector<std::shared_ptr<CommandTicket::State>> abandonedCommands;
    // The last command's tail while no command continued or waited for it; the submitting thread's alone.
    std::shared_ptr<CommandTail> tail;
    bool tailLeftOut = false;

    // Waits for the tail in flight, if any, until the watchdog's timeout or a shutdown. A tail that failed or never
    // ended leaves the backend unhealthy.
    void settleTail() {
        // A wait given up earlier leaves no tail here, though the GPU may still use its buffers.
        asyncState->ensureHealthy();
        const std::shared_ptr<CommandTail> pending = std::move(tail);
        if (!pending) return;
        // Waiting for one still held could wait for this thread's own proceed().
        if (const auto steps = pending->hostSteps.lock(); steps && steps->drop(pending->buffer)) return;
        const auto deadline =
            AwakeClock::now() + std::chrono::duration_cast<AwakeClock::duration>(
                                    std::chrono::duration<double>(asyncState->commandWatchdog.timeoutSeconds()));
        {
            CommandTail::End &end = *pending->end;
            std::unique_lock lock(end.mutex);
            while (!end.condition.wait_until(lock, std::min(deadline, AwakeClock::now() + kTicketWaitSlice),
                                             [&] { return end.ended; })) {
                if (AwakeClock::now() >= deadline) {
                    lock.unlock();
                    markUnhealthy("Metal command tail did not end within the command timeout");
                    asyncState->throwUnhealthy();
                }
                // Outside the lock, which the tail's end takes. One that ended meanwhile leaves the backend healthy.
                lock.unlock();
                const bool interrupted = asyncState->waitInterrupted();
                lock.lock();
                if (interrupted && !end.ended) {
                    lock.unlock();
                    markUnhealthy("shutdown requested while waiting for a Metal command tail");
                    asyncState->throwUnhealthy();
                }
            }
        }
        asyncState->ensureHealthy();
    }
    // Last, so that it stops first, raising the steps it holds.
    std::unique_ptr<HostStepRunner> hostStepRunner;
};

SharedEvent::SharedEvent() = default;
SharedEvent::~SharedEvent() = default;
SharedEvent::SharedEvent(const SharedEvent &) = default;
SharedEvent &SharedEvent::operator=(const SharedEvent &) = default;
SharedEvent::SharedEvent(SharedEvent &&) noexcept = default;
SharedEvent &SharedEvent::operator=(SharedEvent &&) noexcept = default;
SharedEvent::SharedEvent(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

SharedEvent::operator bool() const noexcept { return impl_ && impl_->event; }

void *SharedEvent::nativeHandle() const noexcept {
    return impl_ ? (__bridge void *)impl_->event : nullptr;
}

// Metal ignores a value below the event's, but a signal under way may still undo this one.
void SharedEvent::signal(uint64_t value) const noexcept {
    if (*this) impl_->event.signaledValue = value;
}

uint64_t SharedEvent::value() const noexcept { return *this ? impl_->event.signaledValue : 0; }

void SharedEvent::notify(uint64_t value, std::function<void()> callback) const {
    if (!*this) throw MetalBackendError("an empty shared event cannot notify");
    [impl_->event notifyListener:impl_->listener
                         atValue:value
                           block:^(id<MTLSharedEvent>, uint64_t) { callback(); }];
}

MetalBuffer::MetalBuffer() = default;
MetalBuffer::~MetalBuffer() = default;
MetalBuffer::MetalBuffer(const MetalBuffer &) = default;
MetalBuffer &MetalBuffer::operator=(const MetalBuffer &) = default;
MetalBuffer::MetalBuffer(MetalBuffer &&) noexcept = default;
MetalBuffer &MetalBuffer::operator=(MetalBuffer &&) noexcept = default;

MetalBuffer::MetalBuffer(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

MetalBuffer::operator bool() const noexcept {
    return impl_ != nullptr;
}

uint64_t MetalBuffer::sizeBytes() const noexcept {
    return impl_ ? impl_->lengthBytes : 0;
}

uint64_t MetalBuffer::allocatedBytes() const noexcept {
    return impl_ ? impl_->allocation->bytes : 0;
}

bool MetalBuffer::sameView(const MetalBuffer &other) const noexcept {
    if (impl_ == other.impl_) return true;
    return impl_ && other.impl_ &&
           impl_->allocation == other.impl_->allocation &&
           impl_->offsetBytes == other.impl_->offsetBytes &&
           impl_->lengthBytes == other.impl_->lengthBytes;
}

bool MetalBuffer::overlaps(const MetalBuffer &other, uint64_t bytes, uint64_t otherBytes) const noexcept {
    return bytes && otherBytes && impl_ && other.impl_ &&
           impl_->allocation == other.impl_->allocation &&
           impl_->offsetBytes < other.impl_->offsetBytes + otherBytes &&
           other.impl_->offsetBytes < impl_->offsetBytes + bytes;
}

BufferStorage MetalBuffer::storage() const noexcept {
    return impl_ ? impl_->allocation->storage : BufferStorage::Shared;
}

void *MetalBuffer::contents() const noexcept {
    if (!impl_ || impl_->allocation->storage != BufferStorage::Shared ||
        !impl_->allocation->buffer) {
        return nullptr;
    }
    return static_cast<uint8_t *>(impl_->allocation->buffer.contents) +
           impl_->offsetBytes;
}

MetalBuffer MetalBuffer::from(uint64_t offsetBytes) const {
    if (offsetBytes >= sizeBytes())
        throw MetalBackendError("Metal buffer view starts past its " + std::to_string(sizeBytes()) + " bytes");
    auto result = std::make_shared<Impl>(*impl_);
    result->offsetBytes += offsetBytes;
    result->lengthBytes -= offsetBytes;
    return MetalBuffer(std::move(result));
}

uint64_t MetalBuffer::gpuAddress() const {
    if (impl_ && impl_->allocation->reach != BufferReach::Addressed)
        throw MetalBackendError("only a Metal buffer allocated BufferReach::Addressed has a GPU address");
    if (!impl_ || !impl_->allocation->buffer) return 0;
    return impl_->allocation->buffer.gpuAddress + impl_->offsetBytes;
}

CommandTicket::CommandTicket() = default;

CommandTicket::CommandTicket(std::shared_ptr<State> state)
    : state_(std::move(state)) {}

CommandTicket::~CommandTicket() {
    if (state_) state_->abandon();
}

CommandTicket::CommandTicket(CommandTicket &&) noexcept = default;

CommandTicket &CommandTicket::operator=(CommandTicket &&other) noexcept {
    if (this == &other) return *this;
    if (state_) state_->abandon();
    state_ = std::move(other.state_);
    return *this;
}

bool CommandTicket::ready() const noexcept {
    if (!state_) return false;
    std::lock_guard lock(state_->mutex);
    return state_->completed;
}

void CommandTicket::proceed() noexcept {
    if (state_ && state_->hostSteps) state_->hostSteps->proceed();
}

CommandTiming CommandTicket::wait() {
    if (!state_) throw MetalBackendError("Metal command ticket is empty");
    proceed();
    if (!state_->awaitCompletion(true)) {
        // Let go first, so that unwinding does not wait again.
        auto backend = state_->backend;
        state_.reset();
        backend->throwUnhealthy();
    }
    CommandTiming timing;
    std::string error;
    bool outOfMemory = false;
    {
        std::lock_guard lock(state_->mutex);
        timing = state_->timing;
        error = state_->error;
        outOfMemory = state_->outOfMemory;
    }
    state_->release();
    if (!error.empty()) throw MetalBackendError(error, outOfMemory);
    return timing;
}

MetalBackend::MetalBackend(std::string metallibPath, double residencyKeepAliveSeconds,
                           double commandTimeoutSeconds)
    : impl_(std::make_unique<Impl>(commandTimeoutSeconds)) {
    @autoreleasepool {
        if (metallibPath.empty()) {
            throw MetalBackendError("metallib path must not be empty");
        }
        if (!(residencyKeepAliveSeconds > 0.0)) {
            throw MetalBackendError("residency keep-alive must be positive");
        }
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            throw MetalBackendError("Metal device unavailable");
        }
        // Before any Metal resource loads, so that an unsupported system reports the version requirement first.
        readMacosVersion(impl_->capabilities);
        readDeviceCapabilities(impl_->device, impl_->capabilities);
        if (!impl_->capabilities.meetsMinimumMacos()) {
            throw MetalBackendError(*impl_->capabilities.validationMessage());
        }
        impl_->asyncState->device = impl_->device;
        impl_->asyncState->accounting = impl_->accounting;
        // Creating a buffer blocks at the queue's limit, and a command's buffers stay outstanding while they wait on
        // its later steps: with a smaller limit one command could wait on itself.
        impl_->queue = [impl_->device
            newCommandQueueWithMaxCommandBufferCount:MetalBackend::kMaximumCommandBuffers];
        if (!impl_->queue) {
            throw MetalBackendError("unable to create Metal command queue");
        }
        impl_->eventListener = [[MTLSharedEventListener alloc]
            initWithDispatchQueue:dispatch_queue_create(
                "splash.metal.events",
                dispatch_queue_attr_make_with_autorelease_frequency(
                    DISPATCH_QUEUE_SERIAL,
                    DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM))];

        impl_->library = loadLibrary(impl_->device, metallibPath);
        impl_->hostStepLibraryPath =
            std::filesystem::path(metallibPath).replace_filename(kHostStepLibrary).string();
        // Built here, so that nothing is compiled when a keep-alive lapses.
        impl_->residency = std::make_shared<Residency>(
            impl_->device,
            impl_->newPipeline(impl_->library, Residency::kKickPipeline), residencyKeepAliveSeconds);
    }
    impl_->sampleDeviceMemory();
}

MetalBackend::~MetalBackend() = default;

void MetalBackend::stop() noexcept {
    std::lock_guard lock(impl_->asyncState->gateMutex);
    impl_->asyncState->stopping = true;
}

const DeviceCapabilities &MetalBackend::capabilities() const noexcept {
    return impl_->capabilities;
}

DeviceCapabilities probeDeviceCapabilities() {
    @autoreleasepool {
        DeviceCapabilities capabilities;
        readMacosVersion(capabilities);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) throw MetalBackendError("Metal device unavailable");
        readDeviceCapabilities(device, capabilities);
        return capabilities;
    }
}

void MetalBackend::checkOperation(uint64_t bytes) const {
    impl_->ensureHealthy();
    if (impl_->operationGuard) impl_->operationGuard(bytes);
}

void MetalBackend::setOperationGuard(std::function<void(uint64_t)> guard) {
    impl_->operationGuard = std::move(guard);
}

void MetalBackend::setWaitInterrupt(std::function<bool()> shuttingDown) {
    impl_->asyncState->waitInterrupt = std::move(shuttingDown);
}

MetalBuffer MetalBackend::allocateBuffer(uint64_t bytes,
                                         BufferStorage storage,
                                         std::string_view label,
                                         BufferReach reach) {
    MetalBuffer buffer = reserveBuffer(bytes, storage, label, reach);
    restoreMemory(buffer);
    return buffer;
}

MetalBuffer MetalBackend::reserveBuffer(uint64_t bytes,
                                        BufferStorage storage,
                                        std::string_view label,
                                        BufferReach reach) {
    checkOperation();
    if (!bytes) throw MetalBackendError("Metal buffer size must be positive");
    if (bytes > impl_->capabilities.maxBufferLengthBytes) {
        throw MetalBackendError("Metal buffer exceeds maxBufferLength");
    }
    if (reach == BufferReach::Addressed && storage != BufferStorage::Shared)
        throw MetalBackendError("only a Shared Metal buffer is reached by its address");
    auto allocation = std::make_shared<MetalAllocation>();
    allocation->accounting = impl_->accounting;
    allocation->length = bytes;
    allocation->storage = storage;
    allocation->reach = reach;
    if (!label.empty()) allocation->label = checkedNSString(label, "buffer label");
    allocation->residency = impl_->residency;
    auto result = std::make_shared<MetalBuffer::Impl>();
    result->lengthBytes = bytes;
    result->allocation = std::move(allocation);
    return MetalBuffer(std::move(result));
}

MetalBuffer MetalBackend::wrapSharedMemory(void *address, uint64_t bytes,
                                           std::shared_ptr<void> owner,
                                           std::string_view label) {
    checkOperation();
    const uint64_t page = static_cast<uint64_t>(getpagesize());
    if (!address || !bytes || !owner ||
        reinterpret_cast<uintptr_t>(address) % page || bytes % page) {
        throw MetalBackendError(
            "wrapped memory needs an owner and whole pages");
    }
    if (bytes > impl_->capabilities.maxBufferLengthBytes) {
        throw MetalBackendError("Metal buffer exceeds maxBufferLength");
    }
    auto allocation = std::make_shared<MetalAllocation>();
    allocation->accounting = impl_->accounting;
    allocation->length = bytes;
    allocation->owner = owner;
    if (!label.empty()) allocation->label = checkedNSString(label, "buffer label");
    allocation->residency = impl_->residency;
    // Metal may keep the buffer past our last view, so its deallocator holds the owner too.
    id<MTLBuffer> buffer = [impl_->device
        newBufferWithBytesNoCopy:address
                          length:bytes
                         options:MTLResourceStorageModeShared
                     deallocator:^(void *, NSUInteger) { (void)owner; }];
    if (!buffer)
        throw MetalAllocationError("zero-copy Metal buffer creation failed");
    if (allocation->label) buffer.label = allocation->label;
    allocation->attach(buffer);
    impl_->sampleDeviceMemory();
    auto result = std::make_shared<MetalBuffer::Impl>();
    result->lengthBytes = bytes;
    result->allocation = std::move(allocation);
    return MetalBuffer(std::move(result));
}

void MetalBackend::releaseMemory(const MetalBuffer &buffer) {
    MetalAllocation &allocation = impl_->baseAllocation(buffer);
    if (allocation.owner)
        throw MetalBackendError("wrapped memory is its owner's to release");
    if (!allocation.buffer)
        throw MetalBackendError("Metal buffer memory is already released");
    if (commandInFlight())
        throw MetalBackendError(
            "Metal buffer memory is released while a command is in flight");
    impl_->settleTail();
    allocation.detach();
    impl_->sampleDeviceMemory();
}

void MetalBackend::restoreMemory(const MetalBuffer &buffer) {
    MetalAllocation &allocation = impl_->baseAllocation(buffer);
    checkOperation(allocation.length);
    if (allocation.buffer)
        throw MetalBackendError("Metal buffer memory is not released");
    allocation.attach(impl_->newBuffer(allocation.length, allocation.storage,
                                       allocation.label));
    impl_->sampleDeviceMemory();
}

void MetalBackend::restoreMemory(std::span<const MetalBuffer> buffers, const AllocationAdmission &admit,
                                 std::string_view what) {
    uint64_t bytes = 0;
    for (const MetalBuffer &buffer : buffers) bytes += buffer.sizeBytes();
    size_t restored = 0;
    const AllocationResult admitted = admit(bytes, [&] {
        try {
            for (; restored < buffers.size(); ++restored) restoreMemory(buffers[restored]);
        } catch (const MetalAllocationError &) {
            while (restored) releaseMemory(buffers[--restored]);
            throw;
        }
    });
    if (!admitted)
        throw MetalAllocationError("unable to restore " + std::string(what) + ": " +
                                       allocationFailureName(admitted.failure),
                                   admitted.failure);
}

void MetalBackend::setTableReach(const MetalBuffer &table, std::span<const MetalBuffer> reached) {
    const auto owned = [&](const MetalBuffer &buffer) {
        return buffer.impl_ && buffer.impl_->allocation->accounting.get() == impl_->accounting.get();
    };
    if (!owned(table)) throw MetalBackendError("Metal buffer is not a buffer of this backend");
    MetalAllocation &allocation = *table.impl_->allocation;
    if (allocation.storage != BufferStorage::Shared)
        throw MetalBackendError("only a Shared Metal buffer holds addresses the host writes");
    auto weak = std::make_shared<std::vector<ReachedView>>();
    weak->reserve(reached.size());
    for (const MetalBuffer &buffer : reached) {
        if (!owned(buffer)) throw MetalBackendError("Metal buffer is not a buffer of this backend");
        if (buffer.impl_->allocation->reach != BufferReach::Addressed)
            throw MetalBackendError("only a Metal buffer allocated BufferReach::Addressed is reached by address");
        weak->push_back({buffer.impl_->allocation, buffer.impl_->offsetBytes, buffer.impl_->lengthBytes});
    }
    const uint64_t offset = table.impl_->offsetBytes, length = table.impl_->lengthBytes;
    // The new range replaces what older ranges said of its bytes; they keep the rest of theirs.
    std::vector<TableReach> kept;
    for (TableReach &reach : allocation.reaches) {
        const uint64_t end = reach.offsetBytes + reach.lengthBytes;
        if (end <= offset || offset + length <= reach.offsetBytes) {
            kept.push_back(std::move(reach));
            continue;
        }
        if (reach.offsetBytes < offset)
            kept.push_back({reach.offsetBytes, offset - reach.offsetBytes, reach.reached});
        if (offset + length < end)
            kept.push_back({offset + length, end - offset - length, reach.reached});
    }
    if (!weak->empty()) kept.push_back({offset, length, std::move(weak)});
    allocation.reaches = std::move(kept);
}

MetalBuffer MetalBackend::view(const MetalBuffer &base,
                               uint64_t offsetBytes,
                               uint64_t lengthBytes) const {
    impl_->ensureHealthy();
    if (!base.impl_) {
        throw MetalBackendError("cannot view an empty Metal buffer");
    }
    if (base.impl_->allocation->accounting.get() != impl_->accounting.get()) {
        throw MetalBackendError("Metal buffer belongs to another backend");
    }
    if (!lengthBytes || offsetBytes > base.impl_->lengthBytes ||
        lengthBytes > base.impl_->lengthBytes - offsetBytes) {
        std::ostringstream message;
        message << "Metal buffer view is out of range: offset=" << offsetBytes
                << " length=" << lengthBytes
                << " base_length=" << base.impl_->lengthBytes;
        throw MetalBackendError(message.str());
    }
    auto result = std::make_shared<MetalBuffer::Impl>();
    result->allocation = base.impl_->allocation;
    result->offsetBytes = base.impl_->offsetBytes + offsetBytes;
    result->lengthBytes = lengthBytes;
    return MetalBuffer(std::move(result));
}

SharedEvent MetalBackend::newSharedEvent() {
    checkOperation();
    auto result = std::make_shared<SharedEvent::Impl>();
    result->event = [impl_->device newSharedEvent];
    if (!result->event) {
        throw MetalBackendError("unable to create Metal shared event");
    }
    result->listener = impl_->eventListener;
    return SharedEvent(std::move(result));
}

CommandTiming MetalBackend::submit(const ComputeDispatch &dispatch) {
    return submitCommandAsync({&dispatch, 1}).wait();
}

CommandTicket MetalBackend::submitCommandAsync(
    std::span<const ComputeDispatch> dispatches,
    CommandCompletion completion) {
    return submitCommandAsync(Command{dispatches, {}}, std::move(completion));
}

CommandTicket MetalBackend::submitCommandAsync(const Command &command,
                                               CommandCompletion completion) {
    checkOperation();
#ifdef SPLASH_BACKEND_INSTRUMENTATION
    if (!impl_->snapshotPipeline.empty()) {
        std::vector<EventStep> events;
        if (const std::optional<Command> snapshotted = impl_->withSnapshot(command, events))
            return submitCommandAsync(*snapshotted, std::move(completion));
    }
    if (!impl_->everyPrefix.empty()) {
        // Clear the prefix for this submission, which already holds the copies' host steps.
        std::vector<EventStep> events;
        if (const std::optional<Command> snapshotted = impl_->withEverySnapshot(command, events)) {
            const std::string prefix = std::exchange(impl_->everyPrefix, {});
            CommandTicket ticket = submitCommandAsync(*snapshotted, std::move(completion));
            impl_->everyPrefix = prefix;
            return ticket;
        }
    }
#endif
    [[maybe_unused]] const NSUInteger buffers = checkEvents(command.events, command.dispatches.size());
#ifdef SPLASH_BACKEND_INSTRUMENTATION
    impl_->lastCommandBuffers = buffers;
    if (impl_->capturing) impl_->capture(command.dispatches);
    if (impl_->dispatchProfiling)
        return impl_->submitProfiled(command.dispatches, command.events, std::move(completion));
#endif
    Impl::PreparedCommand prepared = impl_->prepare(command.dispatches, command.events);
    return impl_->commit(prepared.dispatches, prepared.tables, command.events,
                         std::move(prepared.retainedAllocations),
                         std::move(completion), {}, {}, false, {},
                         command.pace ? command.pace->state_ : nullptr);
}

CommandTicket MetalBackend::submitCommandPartsAsync(const Command &first, const std::function<Command()> &rest,
                                                    CommandCompletion completion,
                                                    const std::function<Command()> &tail, bool continuesTail,
                                                    std::function<void(bool, double)> firstEnded) {
    checkOperation();
    if (!rest) throw MetalBackendError("a command in two parts needs its second");
    if (!first.events.empty()) throw MetalBackendError("a command's first part has no event steps");
#ifdef SPLASH_BACKEND_INSTRUMENTATION
    // Profiled, captured or snapshotted, the parts run as one command without a tail.
    if (impl_->dispatchProfiling || impl_->capturing || !impl_->everyPrefix.empty()) {
        if (continuesTail || firstEnded)
            throw MetalBackendError("a profiled command continues no tail and tells no end of its first part");
        const Command second = rest();
        std::vector<ComputeDispatch> dispatches(first.dispatches.begin(), first.dispatches.end());
        dispatches.insert(dispatches.end(), second.dispatches.begin(), second.dispatches.end());
        std::vector<EventStep> events(second.events.begin(), second.events.end());
        for (EventStep &step : events) step.before += first.dispatches.size();
        return submitCommandAsync(Command{dispatches, events}, std::move(completion));
    }
#endif
    Impl::PreparedCommand prepared = impl_->prepare(first.dispatches);
    return impl_->commit(prepared.dispatches, prepared.tables, {}, std::move(prepared.retainedAllocations),
                         std::move(completion), rest, tail, continuesTail, std::move(firstEnded));
}

uint64_t MetalBackend::tailFollows() const noexcept { return impl_->tail ? impl_->tail->after : 0; }

void MetalBackend::settleTail() { impl_->settleTail(); }

void MetalBackend::submitAside(const Aside &work) {
    checkOperation();
    const SharedEvent work_signal = work.signal;
    const uint64_t work_value = work.value;
    const std::function<void(bool)> done = work.done;
    Impl::PreparedCommand prepared = impl_->prepare(work.dispatches);
    for (const ComputeDispatch &dispatch : work.dispatches)
        if (dispatch.addresses.buffers || dispatch.indirectThreadgroups.buffer)
            throw MetalBackendError("work aside binds an address table or an indirect grid");
    @autoreleasepool {
        if (!impl_->asideQueue)
            impl_->asideQueue = [impl_->device newCommandQueueWithMaxCommandBufferCount:kMaximumCommandBuffers];
        id<MTLCommandBuffer> command = [impl_->asideQueue commandBuffer];
        if (!command) throw MetalBackendError("unable to create a Metal command buffer for work aside");
        for (const auto &[event, value] : work.waits)
            [command encodeWaitForEvent:(__bridge id<MTLSharedEvent>)event.nativeHandle() value:value];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) throw MetalBackendError("unable to create a Metal compute encoder for work aside");
        for (const Impl::PreparedDispatch &item : prepared.dispatches) {
            [encoder setComputePipelineState:item.pipeline];
            for (const BufferBinding &binding : item.source->buffers) {
                const MetalBuffer::Impl &buffer = *binding.buffer.impl_;
                [encoder setBuffer:buffer.allocation->buffer offset:buffer.offsetBytes atIndex:binding.index];
            }
            for (const BytesBinding &binding : item.source->bytes)
                [encoder setBytes:binding.data length:binding.sizeBytes atIndex:binding.index];
            [encoder dispatchThreadgroups:item.groups threadsPerThreadgroup:item.threads];
        }
        [encoder endEncoding];
        [command encodeSignalEvent:(__bridge id<MTLSharedEvent>)work.signal.nativeHandle() value:work.value];
        // Retain allocations until the command buffer completes, even if other owners release them.
        auto retained = std::make_shared<std::vector<std::shared_ptr<MetalAllocation>>>(
            std::move(prepared.retainedAllocations));
        [command addCompletedHandler:^(id<MTLCommandBuffer> ended) {
            const bool ran = ended.status == MTLCommandBufferStatusCompleted;
            // A buffer that fails may end without its signal.
            if (!ran) work_signal.signal(work_value);
            retained->clear();
            if (done) done(ran);
        }];
        [command commit];
    }
}

void MetalBackend::preparePipelines(
    std::span<const ComputeDispatch> dispatches) {
    checkOperation();
    static_cast<void>(impl_->prepare(dispatches, {}, false));
}

void MetalBackend::beginServing() noexcept {
    impl_->serving.store(true, std::memory_order_relaxed);
}

uint64_t MetalBackend::pipelinesCreatedWhileServing() const noexcept {
    return impl_->pipelinesWhileServing.load(std::memory_order_relaxed);
}

MetalMemoryStats MetalBackend::memoryStats() const noexcept {
    // Never read MTLDevice.currentAllocatedSize here: on some Apple GPUs it can wait for an active command.
    const uint64_t allocated = impl_->accounting->allocatedBytes.load(std::memory_order_relaxed);
    const int64_t device = static_cast<int64_t>(allocated) +
                           impl_->asyncState->deviceUntrackedBytes.load(std::memory_order_relaxed);
    return {
        allocated,
        impl_->accounting->peakAllocatedBytes.load(std::memory_order_relaxed),
        static_cast<uint64_t>(std::max<int64_t>(device, 0)),
        impl_->asyncState->devicePeakAllocatedBytes.load(
            std::memory_order_relaxed),
    };
}

MetalMemoryStats MetalBackend::refreshMemoryStats() const noexcept {
    impl_->sampleDeviceMemory();
    return memoryStats();
}

void MetalBackend::restartPeaks() noexcept {
    impl_->accounting->peakAllocatedBytes.store(
        impl_->accounting->allocatedBytes.load(std::memory_order_relaxed),
        std::memory_order_relaxed);
    impl_->asyncState->devicePeakAllocatedBytes.store(0, std::memory_order_relaxed);
    impl_->sampleDeviceMemory();
}

bool MetalBackend::commandInFlight() const noexcept {
    return impl_->asyncState->hasActiveSubmission();
}

void MetalBackend::checkHealth() {
    impl_->asyncState->checkCommandHealth();
}

bool MetalBackend::healthy() const noexcept {
    return impl_->asyncState->healthy.load(std::memory_order_acquire);
}

std::string MetalBackend::unhealthyReason() const {
    std::lock_guard lock(impl_->asyncState->healthMutex);
    return impl_->asyncState->healthReason;
}

#ifdef SPLASH_BACKEND_INSTRUMENTATION
uint64_t BackendInstrumentation::submittedCommands(
    const MetalBackend &backend) {
    std::lock_guard lock(backend.impl_->asyncState->gateMutex);
    return backend.impl_->asyncState->nextSequence;
}

size_t BackendInstrumentation::cachedPipelines(const MetalBackend &backend) {
    return backend.impl_->pipelines.size();
}

void BackendInstrumentation::snapshotAfter(MetalBackend &backend, std::string pipeline,
                                           std::vector<uint32_t> bindings) {
    backend.impl_->snapshotPipeline = std::move(pipeline);
    backend.impl_->snapshotBindings = std::move(bindings);
    backend.impl_->snapshot.clear();
}

std::vector<std::vector<uint8_t>> BackendInstrumentation::takeSnapshot(MetalBackend &backend) {
    backend.impl_->snapshotPipeline.clear();
    return std::exchange(backend.impl_->snapshot, {});
}

void BackendInstrumentation::stageExpertTiles(MetalBackend &backend) {
    if (!backend.impl_->pipelines.empty())
        throw MetalBackendError("expert tiles are staged before the backend creates its first pipeline");
    backend.impl_->stagedExpertTiles = true;
}

bool BackendInstrumentation::hasFunction(const MetalBackend &backend, std::string_view name) {
    return [backend.impl_->library.functionNames containsObject:checkedNSString(name, "function name")];
}

uint64_t BackendInstrumentation::lastCommandBuffers(const MetalBackend &backend) {
    return backend.impl_->lastCommandBuffers;
}

void BackendInstrumentation::setDispatchProfiling(MetalBackend &backend,
                                                  bool enabled) {
    backend.impl_->settleTail();
    backend.impl_->dispatchProfiling = enabled;
}

std::vector<DispatchTiming>
BackendInstrumentation::takeDispatchProfile(MetalBackend &backend) {
    return std::exchange(backend.impl_->dispatchProfile, {});
}

void BackendInstrumentation::submitPartsWhole(MetalBackend &backend, bool enabled) {
    backend.impl_->wholeParts = enabled;
}

void BackendInstrumentation::snapshotEvery(MetalBackend &backend, std::string prefix, uint32_t fromLast) {
    backend.impl_->settleTail();
    backend.impl_->everyPrefix = std::move(prefix);
    backend.impl_->everyFromLast = fromLast;
}

std::vector<DispatchSnapshot> BackendInstrumentation::takeSnapshots(MetalBackend &backend) {
    return std::exchange(backend.impl_->everySnapshots, {});
}

void BackendInstrumentation::captureCommands(MetalBackend &backend, bool enabled) {
    backend.impl_->settleTail();
    backend.impl_->capturing = enabled;
}

std::vector<CapturedCommand> BackendInstrumentation::takeCapturedCommands(MetalBackend &backend) {
    return std::exchange(backend.impl_->captured, {});
}

std::optional<bool> BackendInstrumentation::awakeHostStepsSpin(MetalBackend &backend) {
    MetalBackend::Impl &impl = *backend.impl_;
    if (!impl.hostStepSpin && impl.nextSpinCheck != AwakeClock::time_point::max())
        impl.checkHostStepSpin();
    return hostStepSpinDecision(backend);
}

std::optional<bool> BackendInstrumentation::hostStepSpinDecision(const MetalBackend &backend) {
    const MetalBackend::Impl &impl = *backend.impl_;
    if (impl.hostStepSpin) return true;
    if (impl.nextSpinCheck == AwakeClock::time_point::max()) return false;
    return std::nullopt;
}
#endif

}  // namespace splash::metal
