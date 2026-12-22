#import "MetalBackend.hpp"
#include "AwakeClock.hpp"
#include "CommandWatchdog.hpp"
#include "Residency.hpp"
#include "StderrLine.hpp"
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

#include <pthread.h>
#include <unistd.h>

namespace splash::metal {
namespace {

// The accelerator entry that backs a Metal device publishes gpu-core-count.
// The device's registry ID names that entry or a child of it; the first
// IOAccelerator service is the fallback, since Apple silicon Macs have one
// GPU. Zero means the property was not found anywhere.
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

// The backend and probeDeviceCapabilities() share one reading of the device,
// so the probe judges a Mac by the values the engine validates.
void readDeviceCapabilities(id<MTLDevice> device,
                            DeviceCapabilities &capabilities) {
    capabilities.deviceName = stringFromNSString(device.name);
    capabilities.gpuCoreCount = gpuCoreCountForDevice(device.registryID);
    // Apple GPU families nest, so the device's is the last one supported
    // counting up from Apple7.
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
// The GPU's cache line, which a host step's beside dispatches share with no
// buffer its work writes (EventStep::beside).
constexpr uint64_t kCacheLineBytes = 128;
// How long a ticket waits for its command before it asks the watchdog.
constexpr auto kTicketWaitSlice = std::chrono::seconds(1);
// The queue's outstanding command buffers; a command takes one, and one more
// per buffer its event steps add (addedBuffers).
constexpr NSUInteger kMaximumCommandBuffers = 512;
// The most loads host_step_wait spins for through an awake step: 60-190 ms on
// the M5 Max (0.23-0.71 us a load), longer than nearly every step's work.
// The spin check bounds its spins by their release (hostStepCheckLoads).
constexpr uint32_t kHostStepWaitLoads = 1u << 18;
// The fastest load host_step_wait makes: 0.23 us on the M5 Max, 0.226 us on
// the 20-core M5 Pro, at the high clocks of a GPU busy with other work.
constexpr std::chrono::nanoseconds kHostStepFastestLoad{220};
// How long after its commit the spin check (checkHostStepSpin) releases each
// of its spins: the later ones wait out a GPU busy with other work.
constexpr std::chrono::milliseconds kHostStepCheckDelays[] = {std::chrono::milliseconds(2),
                                                              std::chrono::milliseconds(20),
                                                              std::chrono::milliseconds(100)};
// The most loads of a check's spin released `delay` after its commit: four
// times the delay at the fastest load, so a spin that started before its
// release still spins at it, at any clock, unless the CPU releases it more
// than three delays late. kHostStepWaitLoads would not do: at the fastest
// load it ends 58 ms after its start, before the last release.
constexpr uint32_t hostStepCheckLoads(std::chrono::milliseconds delay) noexcept {
    return static_cast<uint32_t>(4 * delay / kHostStepFastestLoad);
}
// Where in the spin's release buffer (HostStepSpin) host_step_wait writes the
// release it saw and the loads it made before: a cache line past the counter
// the CPU raises (word 0).
constexpr NSUInteger kHostStepSeenOffset = 128;
// The library of host_step_wait, beside the backend's own: built apart, as
// its compiler may refuse it (Makefile), and loaded only for awake steps.
constexpr std::string_view kHostStepLibrary = "host-step.metallib";
// How long after a spin check that decided nothing (no spin was spinning at
// its release, the GPU busy with other work) awake steps check it again.
constexpr auto kHostStepSpinRecheck = std::chrono::seconds(10);

// The command buffers an event step adds to its command: a signal ends one,
// and a host step one more for the GPU's spin when it keeps the GPU awake and
// one for its beside dispatches.
NSUInteger addedBuffers(const EventStep &step) noexcept {
    switch (step.kind) {
    case EventStep::Kind::Signal: return 1;
    case EventStep::Kind::Wait: return 0;
    case EventStep::Kind::Host: return 1 + (step.gpu == HostStepGpu::Awake) + (step.beside > 0);
    }
    return 0;
}

// The command buffers a command of `dispatches` dispatches and these event
// steps takes: one, and those its steps add, after the `earlier` buffers of
// its first part (MetalBackend::submitCommandPartsAsync). Refuses the steps when
// its submission cannot encode them.
NSUInteger checkEvents(std::span<const EventStep> events, size_t dispatches, NSUInteger earlier = 0) {
    size_t before = 0, joined = 0;
    NSUInteger buffers = earlier + 1;
    for (const EventStep &step : events) {
        if (step.kind == EventStep::Kind::Host ? !step.work : !step.event || !step.value)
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
    if (buffers > kMaximumCommandBuffers)
        throw MetalBackendError("Metal command's event steps take more command "
                                "buffers than its queue holds");
    return buffers;
}

// Raises the release counter of host steps (word 0 of `releases`) to
// `value`, which ends the GPU's spin through the step of that value
// (host_step_wait).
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

// A pipeline: its function's name and the values of its function constants
// (ComputeDispatch::constants). The cache hashes and compares keys as views,
// so a lookup builds nothing.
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

id<MTLLibrary> loadLibrary(id<MTLDevice> device, const std::string &metallibPath) {
    NSString *path = checkedNSString(metallibPath, "metallib path");
    NSError *error = nil;
    NSData *fileData = [NSData dataWithContentsOfFile:path
                                             options:0
                                               error:&error];
    if (!fileData) {
        throw MetalBackendError(
            "unable to read metallib " + metallibPath + ": " +
            errorDescription(error));
    }
    // The library keeps the bytes read here, whatever later replaces the
    // path; the dispatch data retains them rather than copying them.
    dispatch_data_t data = dispatch_data_create(
        fileData.bytes, fileData.length, nullptr, ^{ (void)fileData; });
    error = nil;
    id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
    if (!library) {
        throw MetalBackendError(
            "unable to load metallib " + metallibPath + ": " +
            errorDescription(error));
    }
    return library;
}

// The one shader the shipped metallib does not carry (glp_project, from
// op source text). Compiled by the Metal framework once, on the first
// pipeline that names a function the shipped metallib lacks (createPipeline);
// nil if it does not compile, so the missing function is reported as before.
id<MTLLibrary> glpSourceLibrary(id<MTLDevice> device) {
    static std::once_flag once;
    static id<MTLLibrary> library = nil;
    static std::string failure;
    std::call_once(once, [&]() {
        static const char *const source = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct GlpParams {
  uint32_t rows;
  uint32_t width;
  float alpha;
  uint32_t pad;
};

// ops::GlpProject: row <- row - alpha (row . direction) direction, fp32.
kernel void glp_project(device float *streams [[buffer(0)]],
                            device const float *direction [[buffer(1)]],
                            constant GlpParams &p [[buffer(2)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint tg [[threads_per_threadgroup]]) {
  if (group >= p.rows) return;
  device float *row = streams + ulong(group) * p.width;
  float part = 0.0f;
  for (uint i = tid; i < p.width; i += tg) part += row[i] * direction[i];
  threadgroup float lanes[256];
  lanes[tid] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tg / 2; s > 0; s >>= 1) {
    if (tid < s) lanes[tid] += lanes[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = p.alpha * lanes[0];
  for (uint i = tid; i < p.width; i += tg) row[i] -= scale * direction[i];
}

struct GlpCombineParams {
  uint32_t rows;
  uint32_t width;
  uint32_t hidden;
  uint32_t streams;
  float alpha;
  uint32_t pad;
};

// ops::GlpProject::addWithCombine: the hyper-connection combine (streams[s]
// += weight[s] * branch) followed by the GLP projection, in one dispatch:
// h <- h - alpha (h . d) d over each row's width = streams * hidden fp32.
kernel void glp_combine(device float *streams [[buffer(0)]],
                        device const float *direction [[buffer(1)]],
                        device const bfloat *branch [[buffer(2)]],
                        device const float *weights [[buffer(3)]],
                        constant GlpCombineParams &p [[buffer(4)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint tg [[threads_per_threadgroup]]) {
  if (group >= p.rows) return;
  device float *row = streams + ulong(group) * p.width;
  device const bfloat *brow = branch + ulong(group) * p.hidden;
  device const float *wrow = weights + ulong(group) * p.streams;
  float part = 0.0f;
  for (uint s = 0; s < p.streams; ++s) {
    device float *xs = row + s * p.hidden;
    device const float *ds = direction + s * p.hidden;
    const float w = wrow[s];
    for (uint d = tid; d < p.hidden; d += tg) {
      const float h = xs[d] + float(brow[d]) * w;
      xs[d] = h;
      part += h * ds[d];
    }
  }
  threadgroup float lanes[256];
  lanes[tid] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tg / 2; s > 0; s >>= 1) {
    if (tid < s) lanes[tid] += lanes[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = p.alpha * lanes[0];
  for (uint i = tid; i < p.width; i += tg) row[i] -= scale * direction[i];
}
)METAL";
        NSError *error = nil;
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                       options:nil
                                         error:&error];
        if (!library) {
            failure = error ? errorDescription(error) : "unknown error";
            logWarning("GLP: the runtime-compiled shader library did not compile: ", failure);
        }
    });
    return library;
}

// The pipeline of function `name` of `source` at these function constants,
// and with `stagedExpertTiles` (an instrumented backend's,
// BackendInstrumentation::stageExpertTiles) kMoeStagedOnly true where the
// function declares it. It touches no backend state, and Metal's device and
// library are thread-safe, so any thread may create one.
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
    if (!function && constants.empty()) {
        // GLP: the functions of the runtime-compiled library
        // (glpSourceLibrary), which the shipped metallib does not carry.
        if (id<MTLLibrary> glp = glpSourceLibrary(device)) function = [glp newFunctionWithName:key];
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

// A view of an Addressed buffer whose address a table holds, held weakly:
// the owner releases it only while no command reaches it.
struct ReachedView {
    std::weak_ptr<MetalAllocation> allocation;
    uint64_t offsetBytes = 0;
    uint64_t lengthBytes = 0;
};

// The views of Addressed buffers whose addresses a range of a table's bytes
// holds (MetalBackend::setTableReach).
struct TableReach {
    uint64_t offsetBytes = 0;
    uint64_t lengthBytes = 0;
    std::shared_ptr<const std::vector<ReachedView>> reached;
};

struct MetalAllocation {
    // Nil while the memory is released (MetalBackend::releaseMemory).
    __strong id<MTLBuffer> buffer = nil;
    std::shared_ptr<AllocationAccounting> accounting;
    // What the buffer adds to the accounting: its allocated size, or zero
    // while released.
    uint64_t bytes = 0;
    // The length, storage and label a restored buffer is allocated with, and
    // how kernels reach it.
    uint64_t length = 0;
    BufferStorage storage = BufferStorage::Shared;
    __strong NSString *label = nil;
    BufferReach reach = BufferReach::Bound;
    // A table's: the views of Addressed buffers each range of its bytes
    // holds the addresses of (MetalBackend::setTableReach), which each
    // encoder that uses those bytes declares. Ranges never overlap.
    std::vector<TableReach> reaches;
    // The owner of wrapped memory (MetalBackend::wrapSharedMemory), which is
    // never released: our views keep it as well as Metal's deallocator.
    std::shared_ptr<void> owner;
    // The residency set the buffer belongs to, held weakly as allocations
    // may outlive the backend. The set retains the buffer, and with it its
    // memory, so the last view takes it out.
    std::weak_ptr<Residency> residency;
    // The last encoder that declared the buffer for reading, and for reading
    // and writing (MetalBackend::Impl::EncoderResidency, its only writer).
    uint64_t declaredIn[2] = {};
    // A hint into the submitting thread's current list of owners (prepare).
    size_t ownerIndex = 0;

    // Takes the buffer, which joins the residency set and the accounting.
    void attach(id<MTLBuffer> allocated) {
        buffer = allocated;
        bytes = allocated.allocatedSize;
        if (auto kept = residency.lock()) kept->add(buffer);
        raisePeak(accounting->peakAllocatedBytes,
                  accounting->allocatedBytes.fetch_add(
                      bytes, std::memory_order_relaxed) + bytes);
    }
    // Lets the buffer go: it leaves the residency set and the accounting.
    void detach() noexcept {
        if (!buffer) return;
        if (auto kept = residency.lock()) kept->remove(buffer);
        accounting->allocatedBytes.fetch_sub(bytes, std::memory_order_relaxed);
        buffer = nil;
        bytes = 0;
    }

    ~MetalAllocation() { detach(); }
};

// Every Impl has an allocation, whose buffer is nil only while its memory is
// released: only reserveBuffer, wrapSharedMemory and view create one.
struct MetalBuffer::Impl {
    std::shared_ptr<MetalAllocation> allocation;
    uint64_t offsetBytes = 0;
    uint64_t lengthBytes = 0;
};

struct SharedEvent::Impl {
    __strong id<MTLSharedEvent> event = nil;
    // The listener of the backend that created the event, which runs its
    // notify() callbacks; the backend and each of its events hold it.
    __strong MTLSharedEventListener *listener = nil;
};

struct BackendAsyncState {
    explicit BackendAsyncState(double commandTimeoutSeconds)
        : commandWatchdog(commandTimeoutSeconds) {}

    __strong id<MTLDevice> device = nil;
    // The backend's own buffers, which Metal's count of the process's memory
    // includes.
    std::shared_ptr<const AllocationAccounting> accounting;
    // Metal's count less the backend's own buffers at the last sample: the
    // pipelines, command buffers and other memory Metal holds for the
    // process. Signed, so that a sample reports Metal's count as it is, even
    // below the backend's (the memory audit's accounting check).
    mutable std::atomic<int64_t> deviceUntrackedBytes{0};
    mutable std::atomic<uint64_t> devicePeakAllocatedBytes{0};
    std::atomic<bool> healthy{true};
    mutable std::mutex healthMutex;
    std::string healthReason;
    mutable std::mutex gateMutex;
    uint64_t nextSequence = 0;
    uint64_t activeSequence = 0;
    size_t activeDispatchCount = 0;
    // Last observed host progress, under gateMutex. A final buffer still
    // not enqueued cannot tell a step awaiting pickup from one doing work.
    size_t activeHostSteps = 0;
    uint64_t lastPickup = 0, lastReturn = 0;
    __weak id<MTLCommandBuffer> activeCommand = nil;
    std::function<void(id<MTLCommandBuffer>)> activeCompletion;
    CommandWatchdog commandWatchdog;
    bool stopping = false;
    // MetalBackend::setWaitInterrupt's predicate.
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
        throw MetalBackendError("Metal backend is unhealthy: " + healthReason);
    }

    void ensureHealthy() const {
        if (!healthy.load(std::memory_order_acquire)) throwUnhealthy();
    }

    void markUnhealthy(std::string reason) {
        {
            std::lock_guard lock(healthMutex);
            if (healthReason.empty()) healthReason = std::move(reason);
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

    // Commits a command's last buffer through `commit`, which holds it after
    // the command's host steps (Impl::commit), the buffers before it handed
    // on as their encoding ended; the command has `dispatchCount` dispatches,
    // which a timeout names.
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

    // A host step of the command was taken up or returned at nowSeconds
    // (CommandWatchdog).
    void progressSubmission(uint64_t sequence, double nowSeconds, uint64_t step, bool returned) noexcept {
        std::lock_guard lock(gateMutex);
        if (activeSequence != sequence) return;
        (returned ? lastReturn : lastPickup) = step;
        commandWatchdog.progress(sequence, nowSeconds);
    }

    // Runs the command watchdog. A terminal command whose callback is late
    // is completed here; one still running past its timeout marks the
    // backend unhealthy, and the answer is then true: the backend gave up on
    // that command.
    [[nodiscard]] bool commandAbandoned() noexcept {
        id<MTLCommandBuffer> command = nil;
        std::function<void(id<MTLCommandBuffer>)> complete;
        {
            std::lock_guard lock(gateMutex);
            if (!commandWatchdog.expired(awakeSeconds())) return false;
            command = activeCommand;
            const auto status = command ? command.status
                                        : MTLCommandBufferStatusNotEnqueued;
            // Recover terminal results even if the driver has not delivered
            // its callback. Finish outside the gate: it takes the ticket lock.
            if (command && (status == MTLCommandBufferStatusCompleted ||
                            status == MTLCommandBufferStatusError)) {
                complete = activeCompletion;
            } else {
                // Waits that must not throw run this too: the reason drops
                // its details when they cannot be formatted.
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

    // True when the process is shutting down; the waiter decides whether
    // that gives its command up.
    [[nodiscard]] bool waitInterrupted() const noexcept {
        return waitInterrupt && waitInterrupt();
    }

    [[nodiscard]] bool hasActiveSubmission() const noexcept {
        std::lock_guard lock(gateMutex);
        return activeSequence != 0;
    }

    // The last submission begun.
    [[nodiscard]] uint64_t lastSequence() const noexcept {
        std::lock_guard lock(gateMutex);
        return nextSequence;
    }
};

// The host steps of one command (EventStep::Kind::Host). The GPU raises
// readyEvent to i + 1 once the work before step i has completed, which the
// runner waits for, and the buffers after the step are committed once the
// runner ran or skipped it, never before it with a wait for it: Metal fails a
// wait still unmet supervision::kGpuWaitLimit after its queue reached it
// ("Caused GPU Timeout Error"), and with it the engine, and a step's work has
// no such bound (an expert load from a slow disk). So commitAfter holds a
// buffer that follows a step that has not returned, and every buffer after
// it, and the runner commits them in the order they came once the step
// returned: the queue runs its buffers in the order they were enqueued. The
// exception is an awake step's spin, which waits for readyEvent: a failed
// buffer may never raise it and one still running when the runner gives the
// step up raises it late, so for an awake step it gives up or that follows a
// failed buffer the runner raises readyEvent to i + 1 itself, which the GPU
// signals of later steps follow; the buffer's own signal carries the same
// value. A shared event holds the value written last, and a GPU signal can
// land after a later value the CPU wrote to the same event (M5 Max, macOS 27:
// about once in a million steps): an earlier step's buffer whose signal lands
// after the runner gave up a later awake step can put readyEvent back below
// that step's value, whose spin then waits for its own buffer's signal, or,
// where that buffer failed too, for Metal's limit: two faults. Once a step
// returned the runner commits the buffers after it, raises the backend's
// release counter to an awake step's value, which ends the GPU's spin through
// it (host_step_wait), and then runs the step's `then`. Each step runs unless
// the command buffer before it failed, or the buffer of an earlier step's
// beside dispatches failed by then, or an earlier step of its command did not
// run or threw (halted); the first step that throws names the command's
// failure, and a `then` that throws marks the backend unhealthy (EventStep).
// The runner notes when it took each step up and when its work returned,
// which the command's completion reports (timed) against the GPU times of the
// buffers before and after the step, and each is the command's progress for
// the watchdog (CommandWatchdog).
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
        // The release counter's value past the step, when the GPU spins
        // through it.
        std::optional<uint32_t> release;
        // The last buffer of an earlier step's beside dispatches, if any.
        __weak id<MTLCommandBuffer> besideBefore = nil;
    };
    __strong id<MTLSharedEvent> readyEvent = nil;
    // The last buffer of beside dispatches handed on (the encoder's alone).
    __weak id<MTLCommandBuffer> lastBeside = nil;
    std::shared_ptr<BackendAsyncState> backend;
    // The command's submission (BackendAsyncState::beginSubmission).
    uint64_t sequence = 0;
    // The spin's release buffer (HostStepSpin) while awake steps spin, set
    // before the first step reaches the runner, which reads it.
    __strong id<MTLBuffer> releases = nil;
    // A deque, so that the runner holds on to a step while the submission
    // appends the next.
    std::deque<Step> steps;
    std::mutex mutex;
    std::string failure;
    // Whether report() handed the round trips on: a command whose late
    // callback the watchdog recovered finishes twice.
    bool reported = false;
    // Whether a step did not run or threw, after which the runner runs none
    // of the command's steps (the runner's alone).
    bool halted = false;
    // The buffers handed to commitAfter while a step they follow had not
    // returned, each with the steps it waits for, in the order they came, and
    // the steps that returned: both under commitMutex, which orders every
    // commit of the command.
    std::mutex commitMutex;
    std::deque<std::pair<uint64_t, id<MTLCommandBuffer>>> held;
    uint64_t returnedSteps = 0;

    // Commits `buffer` once the command's first `after` steps returned, and
    // after every buffer handed here before it.
    void commitAfter(id<MTLCommandBuffer> buffer, uint64_t after) {
        std::lock_guard lock(commitMutex);
        if (held.empty() && after <= returnedSteps) [buffer commit];
        else held.emplace_back(after, buffer);
    }
    // The runner's, once step `ready` (its value) ran or was skipped: commits
    // the buffers that waited for it.
    void stepReturned(uint64_t ready) {
        std::lock_guard lock(commitMutex);
        returnedSteps = ready;
        // Reserve this batch's queue order before the first commit. If the
        // step held both the last buffer and a tail, the ticket may complete
        // in between their commits. A continuation must run after the tail
        // even then. Reserve nothing for a step that has yet to return.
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
    // Hands each step that ran its round trip, once every buffer of the
    // command completed.
    void report() {
        std::lock_guard lock(mutex);
        if (reported) return;
        reported = true;
        for (const Step &step : steps) {
            id<MTLCommandBuffer> before = step.before, after = step.after;
            if (!step.done || !before || !after || !step.timed) continue;
            HostStepTiming timing;
            timing.pickupSeconds = std::max(0.0, step.pickup - before.GPUEndTime);
            timing.workSeconds = step.done - step.pickup;
            timing.resumeSeconds = std::max(0.0, after.GPUStartTime - step.done);
            step.timed(timing);
        }
    }
    // A failed command's account of the steps that ran: how many, the longest
    // work, and the longest pickup (from the end of the GPU work before a
    // step to its start, which a runner held up by earlier work lengthens),
    // each with its step, counted from 1; empty when none ran.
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

// Runs the host steps of committed command buffers in order, on a thread of
// its own: for each step it waits for the step's event to reach its value,
// runs the step, commits the buffers after it, and raises the release counter
// past it (HostSteps). The value shows 15-40 us after the GPU ended the buffer
// before the step; the runner spins on it for up to kHostStepSpin, longer
// than the GPU work between two decode steps (about 1 ms), so it takes a step
// up as soon as the value shows, and past that blocks on the event (long
// prefill work), which wakes it 30-60 us later: at most 1% of a step behind
// more than 5 ms of GPU work. Streamed decode runs 4% faster than with a
// runner that blocks at once (M5 Max, ISTA Q2_0 with 16G of experts: pickup
// 26 against 70 us), for about half a core while a streamed command runs;
// waking through MTLSharedEventListener took about 0.3 ms. Once stopping it no
// longer waits: a step whose work before it has completed still runs, and the
// others return without running, which commits the buffers after them, so
// their commands drain; it waits for the work of a step that is running,
// which nothing can interrupt.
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

    // Queues `step` of `steps` once the buffer before it is handed on.
    void add(std::shared_ptr<HostSteps> steps, HostSteps::Step &step) {
        {
            std::lock_guard lock(mutex_);
            queue_.push_back({std::move(steps), &step});
        }
        queued_.notify_one();
    }

private:
    static constexpr auto kHostStepSpin = std::chrono::milliseconds(5);
    // How often a blocked runner looks whether it is stopping.
    static constexpr uint64_t kStopCheckMilliseconds = 10;

    // Whether `event` reached `value`, which `before` signals, before the
    // runner was stopped. A buffer that fails may end without its signal, so
    // the wait also ends at its failure.
    bool reached(id<MTLSharedEvent> event, uint64_t value, id<MTLCommandBuffer> before) const {
        const auto ended = [&] { return stopping_ || before.status == MTLCommandBufferStatusError; };
        const auto spinEnd = AwakeClock::now() + kHostStepSpin;
        while (event.signaledValue < value) {
            if (ended()) return false;
            if (AwakeClock::now() < spinEnd) continue;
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
                // A halted command's step still waits for the work before
                // it, which the event's value then follows.
                const bool ready = before && reached(steps.readyEvent, step.ready, before) &&
                                   before.status != MTLCommandBufferStatusError &&
                                   besideBefore.status != MTLCommandBufferStatusError;
                // The signal the step's spin waits for (HostSteps).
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
                // The work after the step is committed while the spin keeps
                // the GPU awake.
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

// The GPU's spin through awake host steps: host_step_wait, and the buffer it
// looks at, whose counter (word 0) the runner raises past each awake step and
// where the spin writes the last release it saw (kHostStepSeenOffset).
struct HostStepSpin {
    __strong id<MTLComputePipelineState> pipeline = nil;
    __strong id<MTLBuffer> releases = nil;
    // The release value of the last spin encoded.
    uint32_t sequence = 0;
};

struct CommandTicket::State {
    std::shared_ptr<BackendAsyncState> backend;
    std::vector<std::shared_ptr<MetalAllocation>> retainedAllocations;
    CommandCompletion completion;
    mutable std::mutex mutex;
    std::condition_variable condition;
    uint64_t sequence = 0;
    CommandTiming timing;
    AwakeClock::time_point wallStart;
    // Command buffers handed on before the last one, split at event signals
    // and host steps.
    std::vector<id<MTLCommandBuffer>> leadingCommands;
    // The first of leadingCommands is the tail of the command before, which
    // this one continued (CommandTail).
    bool continuesTail = false;
    std::shared_ptr<HostSteps> hostSteps;
    std::string error;
    // The failure was a command buffer's want of GPU memory.
    bool outOfMemory = false;
    bool completed = false;
    bool released = false;

    void finishCommand(id<MTLCommandBuffer> command) {
        auto wallEnd = AwakeClock::now();
        CommandTiming timing;
        // A continued tail adds its run, not the GPU's idle time between it
        // and the command's first buffer while the host planned the command.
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
            std::vector<double> buffers;
            for (id<MTLCommandBuffer> buffer : leadingCommands) {
                buffers.push_back(buffer.GPUEndTime - buffer.GPUStartTime);
            }
            buffers.push_back(command.GPUEndTime - command.GPUStartTime);
            std::ranges::nth_element(buffers, buffers.begin() + buffers.size() / 2);
            timing.medianBufferSeconds = buffers[buffers.size() / 2];
            timing.longestBufferSeconds = std::ranges::max(buffers);
        }

        std::string error;
        // The first buffer that failed names the error: the buffers after a
        // failed one still run, as its signal is delivered (EventStep). A
        // host step that threw comes first: it ran only after the buffers
        // before it succeeded, and the work after it may then fail on what
        // it left.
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

        finish(timing, std::move(error), host.empty() && failed && commandOutOfMemory(failed.error));
    }

    void finish(CommandTiming result, std::string failure, bool failedOutOfMemory) {
        CommandCompletion notify;
        {
            std::lock_guard lock(mutex);
            // Host recovery, late callbacks, and discarded commands all share
            // this completion path; only the first result may publish or notify.
            if (completed) return;
            backend->completeSubmission(sequence);
            if (!failure.empty()) backend->markUnhealthy(failure);
            timing = result;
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
            // Refresh the cached device telemetry, which status reports, on
            // the consuming thread after GPU completion; admission samples
            // its own (refreshMemoryStats).
            if (backend->healthy.load(std::memory_order_acquire))
                backend->sampleDeviceMemory();
            backend->releaseSubmission(sequence);
        }
    }

    // Waits for the command in kTicketWaitSlice slices. Between them, outside
    // `mutex` (the watchdog may finish this ticket through finishCommand), it
    // asks the backend whether to stop, and with honorShutdown also whether
    // the process is shutting down. False when the backend gave up on a
    // command that never completed: the GPU may still use the retained
    // allocations, which the command's completion handler keeps alive with
    // this state.
    [[nodiscard]] bool awaitCompletion(bool honorShutdown) noexcept {
        std::unique_lock lock(mutex);
        while (!condition.wait_until(lock, AwakeClock::now() + kTicketWaitSlice,
                                     [this] { return completed; })) {
            lock.unlock();
            const bool abandoned = backend->commandAbandoned();
            const bool interrupted =
                !abandoned && honorShutdown && backend->waitInterrupted();
            lock.lock();
            if (completed) break;
            // A shutdown gives the command up only here, where the lock shows
            // it unfinished: one that completed meanwhile leaves the backend
            // healthy.
            if (interrupted) backend->markUnhealthy(shutdownReason());
            if (abandoned || interrupted) return false;
        }
        return true;
    }

    // Why the backend is unhealthy once a shutdown gave this command up.
    [[nodiscard]] std::string shutdownReason() const noexcept {
        std::string reason = "shutdown requested while waiting for a Metal command";
        try {
            reason = "shutdown requested while waiting for Metal command " +
                     std::to_string(sequence);
        } catch (const std::bad_alloc &) {
        }
        return reason;
    }

    // An abandoned command keeps its allocations until its completion
    // handler lets go of this state; the unhealthy backend admits no more.
    // A shutdown does not give up this wait: teardown waits for the command,
    // as long as the watchdog lets it.
    void abandon() noexcept {
        if (awaitCompletion(false)) release();
    }
};

// A command's tail (MetalBackend::submitCommandPartsAsync): one buffer the
// GPU runs right after the command, outside its ticket. It holds what it
// binds until it ends, and the next command either continues it, taking its
// buffer as its own first (its time and its failure the next command's), or
// waits for it first (Impl::settleTail).
struct CommandTail {
    // What the buffer's completion handler holds, and nothing that holds the
    // buffer: whether it ended, and what it binds until then.
    struct End {
        std::mutex mutex;
        std::condition_variable condition;
        std::vector<std::shared_ptr<MetalAllocation>> retainedAllocations;
        std::shared_ptr<BackendAsyncState> backend;
        bool ended = false;

        // A tail that failed leaves the backend unhealthy at once, as a
        // command's failed buffer does: no command may follow soon to report
        // it.
        void finish(id<MTLCommandBuffer> buffer) {
            if (buffer.status == MTLCommandBufferStatusError)
                backend->markUnhealthy("Metal command tail failed" +
                                       (buffer.error ? ": " + errorDescription(buffer.error) : std::string()));
            // What it binds goes before it counts as ended, so that whoever
            // waits for it (Impl::settleTail) finds that memory released.
            std::vector<std::shared_ptr<MetalAllocation>> released;
            {
                std::lock_guard lock(mutex);
                released.swap(retainedAllocations);
            }
            released.clear();
            {
                std::lock_guard lock(mutex);
                ended = true;
            }
            condition.notify_all();
        }
    };
    __strong id<MTLCommandBuffer> buffer = nil;
    std::shared_ptr<End> end = std::make_shared<End>();
    // The submission of the command it follows.
    uint64_t after = 0;
};

struct MetalBackend::Impl {
    explicit Impl(double commandTimeoutSeconds)
        : asyncState(std::make_shared<BackendAsyncState>(commandTimeoutSeconds)) {}

    // An address table of a command (AddressTable), resolved as the command
    // is prepared: its buffers' GPU addresses at that point, their
    // allocations, each once, and the entries whose bytes reach other
    // buffers as a table (setTableReach).
    struct PreparedTable {
        const std::vector<MetalBuffer> *source = nullptr;
        std::vector<uint64_t> addresses;
        std::vector<MetalAllocation *> allocations;
        std::vector<const MetalBuffer::Impl *> reaching;
    };

    // One dispatch of a command, validated and resolved to its pipeline.
    struct PreparedDispatch {
        const ComputeDispatch *source = nullptr;
        MTLSize groups{};
        MTLSize threads{};
        uint64_t threadCount = 0;
        // The argument table entries its buffers take, one bit each.
        uint32_t bufferIndices = 0;
        __strong id<MTLComputePipelineState> pipeline = nil;
        // The index of its address table among its command's tables, or
        // kNoTable.
        static constexpr size_t kNoTable = SIZE_MAX;
        size_t table = kNoTable;
    };

    // A command as submission encodes it: its dispatches, their address
    // tables, each once (dispatches that reach the same buffers share one
    // list), and every allocation they bind or list, which its ticket
    // retains.
    struct PreparedCommand {
        std::vector<PreparedDispatch> dispatches;
        std::vector<PreparedTable> tables;
        std::vector<std::shared_ptr<MetalAllocation>> retainedAllocations;
    };

    // What EncoderResidency keeps between the commands it serves: the count
    // of the backend's encoders, and the last encoder that declared each of
    // a command's address tables, by its index, for reading and for reading
    // and writing. A stamp left by an earlier command holds an older
    // encoder's number than any of a later one, so the stamps are kept, not
    // cleared, and grow only to the most tables a command has had: a commit
    // allocates none for them. Used only by the submitting thread.
    struct EncoderStamps {
        uint64_t encoders = 0;
        std::vector<std::array<uint64_t, 2>> tables;
    };

    // What an encoder makes resident for its dispatches (useResources), as
    // opposed to the residency set (Residency), which keeps memory wired
    // between commands. The rule: an encoder declares each buffer once per
    // usage, from the first dispatch that uses it to the encoder's end, the
    // buffers its dispatches list (AddressTable) for reading, or for reading
    // and writing where a dispatch writes, and the Addressed buffers the
    // bytes of a view a dispatch binds or lists reach as a table
    // (setTableReach), and in turn what the bytes of the views they name
    // reach, for reading and writing. Metal makes a buffer resident for
    // every usage an encoder declared. A buffer, a table or a reach is
    // declared in an encoder when its stamp (declaredIn, EncoderStamps)
    // holds the encoder's number, which counts the backend's encoders, so
    // nothing is cleared between encoders. One serves a command and keeps
    // nothing alive: the ticket keeps what its dispatches bind and list, the
    // owner of a table what the table reaches; the command's prepared data
    // stays as prepare() made it.
    class EncoderResidency final {
    public:
        // `stamps` are the backend's; `tables` are the command's address
        // tables.
        EncoderResidency(EncoderStamps &stamps, std::span<const PreparedTable> tables)
            : stamps_(stamps), tables_(tables) {
            if (stamps.tables.size() < tables.size()) stamps.tables.resize(tables.size());
        }

        // Declares for `encoder`, which follows the last one; the caller
        // holds it until it ends.
        void begin(id<MTLComputeCommandEncoder> encoder) {
            encoder_ = encoder;
            current_ = ++stamps_.encoders;
        }

        // Declares what bytes [offsetBytes, offsetBytes + lengthBytes) of
        // `allocation` reach: those of a view a dispatch binds or lists, and
        // in turn those of each view a declared reach names, as a kernel may
        // follow an address it reads in one table to the entries of another.
        // A reach is declared once per encoder, so a table that reaches
        // itself ends.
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

        // Declares the buffers of the command's table `index`, which a
        // dispatch lists, and what they reach.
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

        // A table reach (TableReach), resolved once: the allocations of the
        // views it names that hold memory, and those views among them whose
        // allocation is a table. It holds the names, so that no other vector
        // takes their address while the command is encoded.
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

        // Makes the buffers of `allocations` the encoder has not declared for
        // this usage resident, in one call: the backend's only useResources.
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
        // A deque, so a Reach stays where reach() holds it while the reaches
        // it follows are resolved.
        std::deque<Reach> reaches_;
        std::vector<__unsafe_unretained id<MTLResource>> pending_;
    };

    EncoderStamps encoderStamps;

    std::function<void()> operationGuard;

#ifdef SPLASH_BACKEND_INSTRUMENTATION
    bool dispatchProfiling = false;
    std::vector<DispatchTiming> dispatchProfile;
    uint64_t lastCommandBuffers = 0;
    // BackendInstrumentation::submitPartsWhole.
    bool wholeParts = false;
    // BackendInstrumentation::snapshotEvery: the pipelines' name prefix, the
    // binding counted from the last, and the copies.
    std::string everyPrefix;
    uint32_t everyFromLast = 0;
    std::vector<DispatchSnapshot> everySnapshots;

    // Puts a snapshot's host step `step` among `events` in dispatch order. A
    // host step whose beside dispatches it comes among keeps those before it
    // beside its work, and the rest run after its work, as the dispatches
    // after a step's beside ones do: no other step comes among them
    // (EventStep::beside), and they write nothing the work reads, so either
    // order holds what they compute. A command whose work streams (a PLE
    // table's rows, an expert load) then takes its snapshots.
    static void insertSnapshot(std::vector<EventStep> &events, EventStep step) {
        for (EventStep &other : events)
            if (other.kind == EventStep::Kind::Host && other.before <= step.before &&
                step.before < other.before + other.beside)
                other.beside = step.before - other.before;
        events.insert(std::ranges::upper_bound(events, step.before, {}, &EventStep::before), std::move(step));
    }

    // `command` with a host step after each of its dispatches of everyPrefix,
    // its events in `events`; none if it holds none.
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

    // BackendInstrumentation::captureCommands: whether submitted commands are
    // kept, and those kept.
    bool capturing = false;
    std::vector<CapturedCommand> captured;

    // Keeps `dispatches` as a CapturedCommand, each bytes binding pointing
    // into its own copy of the bytes.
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
    // BackendInstrumentation::stageExpertTiles.
    bool stagedExpertTiles = false;
    // BackendInstrumentation::snapshotAfter: the pipeline a host step follows
    // the first dispatch of in the next command that holds one, the bindings
    // it copies, and its copies.
    std::string snapshotPipeline;
    std::vector<uint32_t> snapshotBindings;
    std::vector<std::vector<uint8_t>> snapshot;

    // `command` with the snapshot's host step after its first dispatch of the
    // snapshot's pipeline, its events in `events`; none if it holds none.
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
    // Runs the notify() callbacks of the backend's shared events, on a
    // serial dispatch queue.
    __strong MTLSharedEventListener *eventListener = nil;
    // Allocations hold it weakly: they may outlive the backend.
    std::shared_ptr<Residency> residency;
    __strong id<MTLLibrary> library = nil;
    // Looked up for every dispatch when its command is prepared, which the
    // GPU may be waiting for; a hit allocates nothing. Used only by the
    // submitting thread.
    std::unordered_map<PipelineKey, id<MTLComputePipelineState>,
                       PipelineKeyHash, PipelineKeyEqual>
        pipelines;
    // From Ready on (MetalBackend::beginServing), the pipelines created since.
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

    // Returned retained, never autoreleased: a buffer's memory returns with
    // its last reference though the serving thread's autorelease pool never
    // drains, also where ARC cannot elide an autoreleased return (a
    // ThreadSanitizer build's instrumentation keeps it from doing so).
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

    // The base allocation of a buffer, which must be a whole buffer of this
    // backend.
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

    // The most pipelines created at once (resolvePipelines). Metal compiles a
    // pipeline its shader cache lacks, as it lacks an updated kernel's, and
    // runs compilations side by side, each holding memory of its own until it
    // ends: 4 at once took the 27B's cold start from 129 s to 49 s on the M5
    // Max, its compiler at 1.4 GB against 0.7 GB one at a time; 16 took 38 s
    // at 2.6 GB, more than the 2 GiB of free memory a start keeps.
    static constexpr size_t kPipelinesCreatedAtOnce = 4;

    // Resolves each of `dispatches` to its pipeline. The pipelines the backend
    // has not created are created together (kPipelinesCreatedAtOnce) and
    // cached. Creation fails as it does one at a time (createPipeline), with
    // the first failure in dispatch order, once those created are cached. A
    // hit allocates nothing.
    void resolvePipelines(std::span<PreparedDispatch> dispatches) {
        // What the cache lacks, each once, in the order dispatches name it.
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

    // Creates the pipelines of `keys`, none of them cached, together
    // (kPipelinesCreatedAtOnce), and caches each one created; then throws the
    // first failure.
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
        // Each worker creates the next pipeline no other has taken.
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

    // The creation time from which a pipeline created while serving is logged
    // as a warning (noteCreated): a wait its request notices, as the seconds
    // of a cold format were, past the 93 ms at most of the paths no warmup takes.
    static constexpr double kNoticedPipelineMs = 100;

    // A pipeline created in `milliseconds`: once serving began, one a request
    // waited for, counted and logged once with its function constants.
    void noteCreated(std::string_view name, std::span<const uint32_t> constants, double milliseconds) {
        if (!serving.load(std::memory_order_relaxed)) return;
        pipelinesWhileServing.fetch_add(1, std::memory_order_relaxed);
        std::string values;
        for (const uint32_t value : constants)
            values += (values.empty() ? "(" : ",") + std::to_string(value);
        if (!values.empty()) values += ')';
        // Its request waited for it: a warning where that is a wait to
        // notice, as a cold pipeline of every format's seconds were; a
        // notice otherwise, as an image's first kernels.
        if (milliseconds >= kNoticedPipelineMs)
            logWarning("Metal created pipeline ", name, values, " while serving, in ", milliseconds,
                       " ms: no warmup of the start created it");
        else
            logLine("Metal created pipeline ", name, values, " while serving, in ", milliseconds, " ms");
    }

    // A pipeline the backend dispatches itself, of no function constants and
    // outside the cache.
    id<MTLComputePipelineState> newPipeline(id<MTLLibrary> source, std::string_view name) {
        const auto started = AwakeClock::now();
        id<MTLComputePipelineState> result = createPipeline(device, source, name, {}, false);
        noteCreated(name, {}, millisecondsSince(started));
        return result;
    }

    // Whether two views share a 128-byte line of one allocation, whose start
    // is on a line (a page).
    static bool shareLine(const MetalBuffer::Impl &a, const MetalBuffer::Impl &b) noexcept {
        return a.allocation == b.allocation && a.lengthBytes && b.lengthBytes &&
               a.offsetBytes / kCacheLineBytes <= (b.offsetBytes + b.lengthBytes - 1) / kCacheLineBytes &&
               b.offsetBytes / kCacheLineBytes <= (a.offsetBytes + a.lengthBytes - 1) / kCacheLineBytes;
    }

    // Refuses `buffer`, which a host step's beside dispatch `dispatch` uses,
    // where it shares a line with one of `writes`, the buffers the step's work
    // writes (EventStep::beside).
    static void requireApart(const MetalBuffer::Impl &buffer, const std::vector<MetalBuffer> &writes,
                             const ComputeDispatch &dispatch) {
        for (const MetalBuffer &written : writes)
            if (shareLine(buffer, *written.impl_))
                throw MetalBackendError("host step's beside dispatch '" + dispatch.pipelineName +
                                        "' uses a 128-byte line of a buffer its work writes");
    }

    // Validates `dispatches` and resolves them to their pipelines and address
    // tables. The beside dispatches of `events`' host steps use no line of the
    // buffers the step's work writes (EventStep::beside); events are in
    // dispatch order (checkEvents).
    PreparedCommand prepare(std::span<const ComputeDispatch> dispatches, std::span<const EventStep> events = {}) {
        if (dispatches.empty()) {
            throw MetalBackendError("Metal command must contain a dispatch");
        }
        PreparedCommand command;
        command.dispatches.reserve(dispatches.size());
        // A command has at most a table per dispatch: room for them all, so
        // the tables are allocated once.
        command.tables.reserve(dispatches.size());
        // Retain each allocation once as we validate its bindings. The
        // index can be from an earlier command, even a failed preparation.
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
            // The buffers the step whose beside dispatches hold this one writes.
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

            // Each binding takes its own entry of the argument table.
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
                if (!binding.buffer.impl_) {
                    std::ostringstream message;
                    message << "compute dispatch '" << dispatch.pipelineName
                            << "' contains an empty buffer at index "
                            << binding.index;
                    throw MetalBackendError(message.str());
                }
                if (binding.buffer.impl_->allocation->accounting.get() !=
                    accounting.get()) {
                    throw MetalBackendError(
                        "compute dispatch buffer belongs to another backend");
                }
                if (!binding.buffer.impl_->allocation->buffer) {
                    std::ostringstream message;
                    message << "compute dispatch '" << dispatch.pipelineName
                            << "' binds released memory at index "
                            << binding.index;
                    throw MetalBackendError(message.str());
                }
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
            // An address table takes its entry as bytes do; its buffers are
            // checked as bindings are, and resolved, once per command.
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
                        if (!buffer.impl_) {
                            std::ostringstream message;
                            message << "compute dispatch '" << dispatch.pipelineName
                                    << "' contains an empty buffer at address " << entry;
                            throw MetalBackendError(message.str());
                        }
                        if (buffer.impl_->allocation->accounting.get() != accounting.get()) {
                            throw MetalBackendError("compute dispatch buffer belongs to another backend");
                        }
                        if (!buffer.impl_->allocation->buffer) {
                            std::ostringstream message;
                            message << "compute dispatch '" << dispatch.pipelineName
                                    << "' reaches released memory at address " << entry;
                            throw MetalBackendError(message.str());
                        }
                        retain(buffer.impl_->allocation);
                        MetalAllocation *allocation = buffer.impl_->allocation.get();
                        table.addresses.push_back(allocation->buffer.gpuAddress + buffer.impl_->offsetBytes);
                        if (std::ranges::find(table.allocations, allocation) == table.allocations.end())
                            table.allocations.push_back(allocation);
                        if (!allocation->reaches.empty()) table.reaching.push_back(buffer.impl_.get());
                    }
                }
                claim(dispatch.addresses.index);
                // The table's buffers in an allocation the step writes.
                const PreparedTable &table = command.tables[item.table];
                if (writes)
                    for (const MetalBuffer &written : *writes)
                        if (std::ranges::find(table.allocations, written.impl_->allocation.get()) !=
                            table.allocations.end())
                            for (const MetalBuffer &buffer : *table.source)
                                requireApart(*buffer.impl_, *writes, dispatch);
            }
            // Metal reads an indirect grid's three counts at a multiple of 4
            // bytes, counted from the allocation's start, not the view's.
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

    // The buffers a host step adds after the one it ends: its beside
    // dispatches', its awake spin's, and the one after it.
    struct HostStepJoin {
        __strong id<MTLCommandBuffer> beside = nil, awake = nil, next = nil;
    };

    // Ends `command` with host step `step` (EventStep::Kind::Host) of a
    // command's `steps`, creating them with its first, makes the buffers the
    // step adds (HostStepJoin) before it commits any, appends `command` to
    // `leading` and commits it once the steps before it returned, hands the
    // step to the runner (HostStepRunner), and returns the buffer the
    // dispatches after it go in: the GPU raises readyEvent to i + 1 once the
    // work before step i has completed (a failure skips the step); the runner
    // then runs the step and commits the buffer after it (HostSteps). A step
    // with beside dispatches (EventStep::beside) returns a buffer of their
    // own, which waits for nothing and which joinHostStep commits with the
    // rest of `join`; else the buffer after the step. Between the two, for an
    // awake step, a buffer of one host_step_wait waits for the step's signal
    // and spins until the runner raises the release counter past the step,
    // which keeps the GPU awake: a GPU idle through 3-10 ms of a step starts
    // the work after it 0.4-0.7 ms after the release, at low clocks for 2-3 ms
    // more. What the spin does not save is the start of the buffer after the
    // step, which the runner commits once the step returned: the spin ends
    // 3-15 us after the release, but that buffer starts 0.11-0.13 ms after it
    // on an M5 Max and 0.20-0.23 ms on a 16-core M5 Pro (a decode cycle's
    // streamed PLE step, 0.12-0.27 ms from the step's return to the work
    // after it); an earlier commit, held by an event the runner raises,
    // starts as late. The spin orders
    // nothing: the work after the step starts in a buffer of its own, and only
    // a buffer's start makes what the CPU wrote visible (a wait inside a buffer
    // that the GPU reaches after the signal leaves stale lines); a runner done
    // before the spin is committed still ends it. The spin starts at the
    // step's signal: one that ran ahead of the work before its step, while
    // that work waited for earlier beside dispatches, held it up to its bound
    // (100 ms). An awake step spins only once the spin was seen to end at its
    // release (checkHostStepSpin).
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
            [made.awake encodeWaitForEvent:steps->readyEvent value:ready];
            released = encodeSpin(*hostStepSpin, made.awake, kHostStepWaitLoads, failEncoding);
        }
        made.next = [queue commandBuffer];
        if (!made.next) failEncoding("unable to create Metal command buffer");
        steps->steps.push_back(
            {ready, step.work, step.timed, step.then, command, made.next, 0.0, 0.0, released, steps->lastBeside});
        if (made.beside) steps->lastBeside = made.beside;
        // `leading` holds the buffers handed on, nothing failing in between.
        leading.push_back(command);
        steps->commitAfter(command, ready - 1);
        hostStepRunner->add(steps, steps->steps.back());
        join = made;
        return made.beside ? made.beside : joinHostStep(join, leading, *steps);
    }

    // Commits the buffers of a host step's beside dispatches and of its
    // awake spin, if any, after the buffer before the step, and returns the
    // buffer after the step (encodeHostStep).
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

    // Encodes into `buffer` one host_step_wait thread, which spins until the
    // release counter reaches the spin's next release value, at most `loads`
    // loads, and returns that value.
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

    // How a check of the spin ended (checkHostStepSpin): a spin ended at its
    // release, or ran past it, or no spin was spinning at its release.
    enum class SpinCheck : uint8_t { Seen, Unseen, Late };

    // Runs spins on a queue of their own, each released while it spins, as
    // checkHostStepSpin describes.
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
            // A spin that was not spinning at its release shows nothing, so it
            // runs again, released later: one that started after it, as when
            // the GPU, busy with other work, started it late, or one that
            // ended before it, which its bound leaves to a GPU four times
            // faster than any seen or a release more than three delays late
            // (hostStepCheckLoads).
            if (buffer.GPUStartTime >= released || buffer.GPUEndTime <= released) continue;
            // A spin that saw its release at its first load proves nothing:
            // a release that came before that load shows to any load.
            if (seen[0] == value && seen[1] == 0) continue;
            return seen[0] == value ? SpinCheck::Seen : SpinCheck::Unseen;
        }
        return SpinCheck::Late;
    }

    // Whether a GPU thread spinning through an awake host step sees the CPU
    // raise the release counter. host_step_wait looks through a memory scope
    // that Metal's public headers leave out (host_step.metal), and should a
    // Metal release stop honoring it, the work after every awake step would
    // wait out the spin's bound, 60 ms or more. So before the first command
    // with an awake step is encoded, the backend builds the spin
    // (HostStepSpin), and one spin runs on a queue of its own and is released
    // 2 ms after its commit, while it spins: it must end at that release, not
    // at its bound, which outlasts the release (hostStepCheckLoads). A spin
    // that started after its release, or ended before it, shows nothing and
    // runs again, released 20, then 100 ms after commit (kHostStepCheckDelays).
    // Once a spin ended at its release, awake steps spin. If one ran past its
    // release, or the spin cannot be built or run, awake steps run as plain
    // ones (encodeHostStep), which only gives up the spin's head start, and a
    // warning says so. If no spin was spinning at its release, the GPU busy
    // with other work, the check decides nothing: awake steps run as plain
    // ones for kHostStepSpinRecheck, and the first command with one after
    // that checks again.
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

    // The spin of awake host steps, from host_step_wait of the library beside
    // the backend's, created once and reused by every check, with a release
    // buffer whose counter starts at zero.
    HostStepSpin newHostStepSpin() {
        if (!hostStepWait) hostStepWait = newPipeline(loadLibrary(device, hostStepLibraryPath), "host_step_wait");
        HostStepSpin spin;
        spin.pipeline = hostStepWait;
        spin.releases = newBuffer(kHostStepSeenOffset + 2 * sizeof(uint32_t), BufferStorage::Shared,
                                  @"host-step releases");
        std::memset(spin.releases.contents, 0, spin.releases.length);
        return spin;
    }

    // Whether a command in two parts sends its first part ahead of its
    // second's building (MetalBackend::submitCommandPartsAsync): always, but
    // under BackendInstrumentation::submitPartsWhole, where the second part is
    // encoded behind the first in the same buffer, so that nothing goes before
    // the whole command is encoded.
    bool firstPartAhead() const noexcept {
#ifdef SPLASH_BACKEND_INSTRUMENTATION
        return !wholeParts;
#else
        return true;
#endif
    }

    // What a command's event steps need before any of them is encoded: the
    // check of the GPU's spin with the first awake step, and the runner with
    // the first host step.
    void prepareSteps(std::span<const EventStep> events) {
        if (!hostStepSpin && AwakeClock::now() >= nextSpinCheck &&
            std::ranges::any_of(events, [](const EventStep &step) { return step.gpu == HostStepGpu::Awake; }))
            checkHostStepSpin();
        if (!hostStepRunner &&
            std::ranges::any_of(events, [](const EventStep &step) { return step.kind == EventStep::Kind::Host; }))
            hostStepRunner = std::make_unique<HostStepRunner>();
    }

    // Encodes and commits prepared dispatches, which index `tables`, and the
    // event steps between them; the ticket retains `retained` until it is
    // consumed. With `rest` they are a command's first part, in one buffer
    // (MetalBackend::submitCommandPartsAsync): committed as its encoding ends, and
    // the part `rest` then gives is prepared and encoded after it, into the
    // same ticket.
    CommandTicket commit(std::span<const PreparedDispatch> dispatches,
                         std::span<const PreparedTable> tables,
                         std::span<const EventStep> events,
                         std::vector<std::shared_ptr<MetalAllocation>> retained,
                         CommandCompletion completion,
                         const std::function<Command()> &rest = {},
                         const std::function<Command()> &tailPart = {},
                         bool continuesTail = false) {
        // A command that does not continue the tail in flight waits for it
        // first; one that does takes its buffer (CommandTail) once its
        // submission began, so that a command refused before then leaves the
        // tail to the next one, or to settleTail.
        std::shared_ptr<CommandTail> continued;
        if (continuesTail) {
            if (!tail || tail->after != asyncState->lastSequence())
                throw MetalBackendError("a command continues no tail of the command before it");
        } else {
            // A refused submission must neither wait for nor consume the
            // tail of a command whose ticket is still in flight.
            if (tail && asyncState->hasActiveSubmission())
                throw MetalBackendError("Metal backend already has an in-flight command");
            settleTail();
        }
        // Before the submission: a runner that cannot start leaves nothing
        // held.
        prepareSteps(events);
        auto ticketState = std::make_shared<CommandTicket::State>();
        ticketState->backend = asyncState;
        ticketState->completion = std::move(completion);
        ticketState->retainedAllocations = std::move(retained);
        ticketState->sequence = asyncState->beginSubmission();
        if (continuesTail) continued = std::move(tail);

        auto failEncoding = [](std::string message) { throw MetalBackendError(std::move(message)); };
        // Why a second part, or the tail, was not built (below), if it was
        // not and the submission throws it.
        std::exception_ptr unbuilt;

        auto wallStart = AwakeClock::now();
        // The buffers before the last commit as their encoding ends, or once
        // the host steps before them returned, so the GPU starts the
        // command's work while the rest is still encoded.
        residency->use();
        // Metal may autorelease the command and its encoder, and the serving
        // loop's pool never drains, so their temporary ownership ends with
        // this submission. The command retains everything the GPU still
        // needs.
        @autoreleasepool {
            // The buffers before `command` handed on to be committed, each
            // ended by an event signal or a host step, or a first part's.
            std::vector<id<MTLCommandBuffer>> leading;
            // Any failure while encoding, such as Metal creating no buffer or
            // encoder, marks the backend unhealthy. The buffers already
            // handed on run on, with the host steps after them, so the backend
            // keeps their command's state, with its allocations, and its
            // submission, which owners read as a command in flight before
            // they free memory the buffers may reach by address (KV pages).
            try {
                id<MTLCommandBuffer> command = [queue commandBuffer];
                if (!command) {
                    failEncoding("unable to create Metal command buffer");
                }
                ticketState->wallStart = wallStart;
                // Commits a buffer whose encoding ended, once every host step
                // before it returned (HostSteps).
                const auto commitEncoded = [&](id<MTLCommandBuffer> buffer) {
                    if (const std::shared_ptr<HostSteps> &steps = ticketState->hostSteps)
                        steps->commitAfter(buffer, steps->steps.size());
                    else
                        [buffer commit];
                };
                // Encodes a part's dispatches, which index `tables`, and the
                // event steps between them into `command` and the buffers the
                // steps add, of which it leaves the last, its encoding ended.
                const auto encode = [&](std::span<const PreparedDispatch> dispatches,
                                        std::span<const PreparedTable> tables,
                                        std::span<const EventStep> events) {
                    id<MTLComputeCommandEncoder> encoder = nil;
                    // Encodes the event steps that follow the first `encoded`
                    // dispatches, after the join of a host step whose beside
                    // dispatches end there.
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
                            if (step->kind == EventStep::Kind::Host) {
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
                            // A buffer that fails may end without its signal; the
                            // work after it, waiting on an agent that waits on the
                            // signal, would then stall until a timeout ends it. The
                            // CPU delivers the signal instead, so the command ends
                            // with the failure at once.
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
                    // Indexed by argument table entry. The ticket and the dispatches
                    // keep the buffers alive.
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
                        // One call per run of consecutive entries: a command graph's
                        // dispatch binds a single run.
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
                    // The first part goes: the GPU runs it while the second
                    // is built, prepared and encoded. Its failure is the
                    // command's, as that of any buffer handed on.
                    const bool ahead = firstPartAhead();
                    if (ahead) {
                        leading.push_back(command);
                        commitEncoded(command);
                    }
                    // A second part that cannot be built, or that is refused
                    // as a command is before any of it is encoded, leaves the
                    // command its first part: an empty buffer ends it, and
                    // the submission throws the reason once that part ended
                    // (below), in place of the completion's notice.
                    Command second;
                    std::optional<PreparedCommand> prepared;
                    try {
                        second = rest();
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

                // Driver callbacks only complete the ticket. Device-wide memory
                // telemetry is sampled on the host when consuming the result. The
                // handler holds the ticket's state strongly: once a waiter gives
                // up on the command, it keeps the retained allocations until the
                // GPU ends.
                [command addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                    ticketState->finishCommand(completed);
                }];
                asyncState->commitSubmission(ticketState->sequence, command, dispatchCount,
                    ticketState->hostSteps ? ticketState->hostSteps->steps.size() : 0,
                    [weakTicket = std::weak_ptr(ticketState)](
                        id<MTLCommandBuffer> completed) {
                        if (auto ticket = weakTicket.lock())
                            ticket->finishCommand(completed);
                    }, commitEncoded);
                // The tail, if any, after the command's last buffer, which
                // the GPU then runs while the host takes the command's
                // results. A tail that cannot be built, or that is refused
                // as a command is before any of it is encoded, is a mistake,
                // as a second part's is: the submission throws the reason
                // once the command, which went whole, ended. One Metal gives
                // no buffer or encoder (a backend short of memory) is left
                // out: the next command finds none to continue.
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
                // The state holds the buffers handed on too: a host step's
                // runner reaches the buffer before it only through that.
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
        // The first part runs alone, or the command without its tail: the
        // ticket, let go, waits for it, and the submission throws why the
        // part was not built.
        if (unbuilt) std::rethrow_exception(unbuilt);
        return ticket;
    }

#ifdef SPLASH_BACKEND_INSTRUMENTATION
    // Commits every dispatch of the command as its own command and waits
    // for it, then hands back an already-completed ticket with the summed
    // timing, so callers observe the usual asynchronous contract.
    // Host steps run between the dispatches, in order, each `then` after its
    // work (EventStep::Kind::Host); a command with other event steps is
    // refused.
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

    // host-step.metallib beside the backend's library (kHostStepLibrary).
    std::string hostStepLibraryPath;
    // Its host_step_wait, created by the first spin check (newHostStepSpin).
    __strong id<MTLComputePipelineState> hostStepWait = nil;
    // The spin of awake host steps, once checked (checkHostStepSpin); until
    // then they run as plain ones.
    std::optional<HostStepSpin> hostStepSpin;
    // When a command with an awake step checks the spin: the first, or one
    // kHostStepSpinRecheck after a check that decided nothing; never once a
    // check decided.
    AwakeClock::time_point nextSpinCheck{};
    // Commands whose encoding failed after their first buffers were
    // committed (commit): those buffers, which these hold, still run on these
    // commands' allocations, with the host steps after them, and each keeps
    // its submission, as a command the watchdog gave up does.
    std::vector<std::shared_ptr<CommandTicket::State>> abandonedCommands;
    // The tail the last command left that no command continued or waited
    // for yet (CommandTail); the submitting thread's.
    std::shared_ptr<CommandTail> tail;
    // Whether a tail was left out (commit), which is logged once.
    bool tailLeftOut = false;

    // Waits for the tail in flight, if any, as long as the watchdog lets a
    // command go without progress, and, as a command's wait does
    // (CommandTicket::State::awaitCompletion), until the process shuts down;
    // a tail that failed or never ended leaves the backend unhealthy.
    void settleTail() {
        // A wait given up leaves no tail here, but the GPU can still
        // use its buffers. Refuse a later release on that backend.
        asyncState->ensureHealthy();
        const std::shared_ptr<CommandTail> pending = std::move(tail);
        if (!pending) return;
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
                // Between slices, outside the lock, which the tail's end
                // takes; a tail that ended meanwhile leaves the backend
                // healthy.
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
        if (pending->buffer.status != MTLCommandBufferStatusCompleted) {
            std::string reason = "Metal command tail failed";
            if (pending->buffer.error) reason += ": " + errorDescription(pending->buffer.error);
            markUnhealthy(std::move(reason));
            asyncState->throwUnhealthy();
        }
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

// Metal ignores a value below the event's, so the write alone raises it.
void SharedEvent::signal(uint64_t value) const noexcept {
    if (*this) impl_->event.signaledValue = value;
}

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

CommandTiming CommandTicket::wait() {
    if (!state_) throw MetalBackendError("Metal command ticket is empty");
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
        // Check the OS floor before loading Metal resources so an unsupported
        // system reports the version requirement first, in a message that
        // names the device as the device check does.
        readMacosVersion(impl_->capabilities);
        readDeviceCapabilities(impl_->device, impl_->capabilities);
        if (!impl_->capabilities.meetsMinimumMacos()) {
            throw MetalBackendError(*impl_->capabilities.validationMessage());
        }
        impl_->asyncState->device = impl_->device;
        impl_->asyncState->accounting = impl_->accounting;
        // A command takes one Metal command buffer, and one more per buffer
        // its event steps add (addedBuffers), and creating one waits while
        // the queue's limit of them is outstanding. The buffers a command
        // made stay outstanding while they wait on its later steps, so the
        // queue holds as many as a command may take: at the default of 64, a
        // 64-layer prefill with a Neural Engine step each would wait on
        // itself.
        impl_->queue = [impl_->device
            newCommandQueueWithMaxCommandBufferCount:kMaximumCommandBuffers];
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
        // Ending residency dispatches a kernel built here, so no pipeline or
        // driver program is compiled when a keep-alive lapses.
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

void MetalBackend::checkOperation() const {
    impl_->ensureHealthy();
    if (impl_->operationGuard) impl_->operationGuard();
}

void MetalBackend::setOperationGuard(std::function<void()> guard) {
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
    // Metal may keep the buffer past our last view, so its deallocator holds
    // the owner too.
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
    checkOperation();
    MetalAllocation &allocation = impl_->baseAllocation(buffer);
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
    // The new range replaces what the old ranges said of its bytes; the
    // bytes of theirs outside it keep their reach.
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
        // The copies' host steps go in once: the command they are in is
        // submitted with the prefix cleared for it.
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
                         std::move(completion));
}

CommandTicket MetalBackend::submitCommandPartsAsync(const Command &first, const std::function<Command()> &rest,
                                                    CommandCompletion completion,
                                                    const std::function<Command()> &tail, bool continuesTail) {
    checkOperation();
    if (!rest) throw MetalBackendError("a command in two parts needs its second");
    if (!first.events.empty()) throw MetalBackendError("a command's first part has no event steps");
#ifdef SPLASH_BACKEND_INSTRUMENTATION
    // Profiled, captured or snapshotted, the parts are one command: the
    // first part's dispatches, then the second's, and no tail.
    if (impl_->dispatchProfiling || impl_->capturing || !impl_->everyPrefix.empty()) {
        if (continuesTail) throw MetalBackendError("a profiled command continues no tail");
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
                         std::move(completion), rest, tail, continuesTail);
}

uint64_t MetalBackend::tailFollows() const noexcept { return impl_->tail ? impl_->tail->after : 0; }

void MetalBackend::settleTail() { impl_->settleTail(); }

void MetalBackend::preparePipelines(
    std::span<const ComputeDispatch> dispatches) {
    checkOperation();
    static_cast<void>(impl_->prepare(dispatches));
}

void MetalBackend::beginServing() noexcept {
    impl_->serving.store(true, std::memory_order_relaxed);
}

uint64_t MetalBackend::pipelinesCreatedWhileServing() const noexcept {
    return impl_->pipelinesWhileServing.load(std::memory_order_relaxed);
}

MetalMemoryStats MetalBackend::memoryStats() const noexcept {
    // Reading MTLDevice.currentAllocatedSize can synchronize with an active
    // command on some Apple GPUs, so a control-plane query must not read it.
    // The device count is the backend's own buffers as they are now, which a
    // buffer freed by destruction leaves at once, and the rest as the last
    // allocation or command lifecycle boundary sampled it.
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
    // A command no command after continues: it is replayed as one.
    backend.impl_->settleTail();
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
