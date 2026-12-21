#include "../../../runtime/Supervision.hpp"
#include "../../../runtime/metal/BackendInstrumentation.hpp"
#include "../../../runtime/metal/CommandGraph.hpp"
#include "../../../runtime/metal/MetalBackend.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestMethodReplacement.hpp"
#include "TestRegistry.hpp"
#include "TestStderr.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using splash::metal::AllocationFailure;
using splash::metal::BackendInstrumentation;
using splash::metal::MetalAllocationError;
using splash::metal::BufferBinding;
using splash::metal::BufferList;
using splash::metal::BufferReach;
using splash::metal::BufferStorage;
using splash::metal::BytesBinding;
using splash::metal::Command;
using splash::metal::CommandGraph;
using splash::metal::CommandTicket;
using splash::metal::CommandTiming;
using splash::metal::ComputeDispatch;
using splash::metal::DispatchSnapshot;
using splash::metal::EventStep;
using splash::metal::HostStepGpu;
using splash::metal::HostStepTiming;
using splash::metal::IndirectGrid;
using splash::metal::MetalBackend;
using splash::metal::MetalBackendError;
using splash::metal::SharedEvent;
using splash::test::EncoderUses;
using splash::test::MethodReplacement;
using splash::test::QueueSets;
using splash::test::TemporaryDirectory;
using splash::test::capturedStderr;
using splash::test::rejects;
using splash::test::sharedBuffer;
using splash::test::writeFile;
using splash::metal::MetalBuffer;
using splash::metal::kResidencyKeepAliveSeconds;

// The watchdog limit of the tests whose commands the GPU holds for 200 ms.
constexpr double kShortCommandTimeoutSeconds = 0.1;

[[noreturn]] void fail(const std::string &message) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
}

void require(bool condition, const std::string &message) {
    if (!condition) fail(message);
}

// A dispatch of test_add_u32 that adds `increment` to the first `count`
// words of `buffer`.
ComputeDispatch addition(const MetalBuffer &buffer, const uint32_t &count,
                         const uint32_t &increment) {
    return {"test_add_u32", {{0, buffer}},
            {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
            {1, 1, 1}, {1, 1, 1}};
}

struct TemporaryMetallib final {
    TemporaryMetallib()
        : path((std::filesystem::temp_directory_path() /
                "splash-metal-backend.XXXXXX").string()) {
        const int descriptor = ::mkstemp(path.data());
        if (descriptor < 0)
            throw std::runtime_error("could not create temporary metallib");
        ::close(descriptor);
    }
    ~TemporaryMetallib() { ::unlink(path.c_str()); }
    std::string path;
};

thread_local bool inCompletionHandler = false;
IMP originalCompletedHandler = nullptr;
IMP originalAllocatedSize = nullptr;
std::promise<void> completedOnGpu;
std::promise<void> completionReturned;
std::shared_future<void> releaseMemoryQuery;
std::atomic<unsigned> completionMemoryQueries{0};
std::atomic<unsigned> memoryQueries{0};

// A graph dispatch with the production maximum of buffers and one parameter
// struct keeps every binding inside the dispatch, each payload keeps its
// address and alignment as the graph grows, and a list past the inline
// capacity moves to the heap with its bindings intact, copied or moved.
void dispatchBindingsStayInline(const MetalBuffer &buffer) {
    constexpr size_t kBindings = splash::metal::kInlineBufferBindings;
    constexpr uint32_t kFirstValue = 7;
    constexpr uint32_t kLaterDispatches = 2048;
    struct alignas(16) WideParams {
        uint32_t values[5];
    };
    BufferList buffers;
    for (size_t index = 0; index < kBindings; ++index) buffers.push_back(buffer);
    require(buffers.isInline() && buffers.size() == kBindings,
            "a production-sized buffer list left its inline storage");

    CommandGraph graph;
    graph.add("test_add_u32", buffers, kFirstValue, {1, 1, 1});
    const void *payload = graph.dispatches().front().bytes[0].data;
    {
        const ComputeDispatch &first = graph.dispatches().front();
        require(first.buffers.isInline() && first.buffers.size() == kBindings &&
                    first.bytes.isInline() && first.bytes.size() == 1 &&
                    first.bytes[0].index == kBindings,
                "a production-sized dispatch did not keep its bindings inline");
        for (uint32_t index = 0; index < kBindings; ++index) {
            require(first.buffers[index].index == index &&
                        first.buffers[index].buffer.sameView(buffer),
                    "an inline buffer binding lost its index or buffer");
        }
    }
    for (uint32_t value = 0; value < kLaterDispatches; ++value) {
        if (value % 3)
            graph.add("test_add_u32", {buffer}, value, {1, 1, 1});
        else
            graph.add("test_add_u32", {buffer}, WideParams{{value}}, {1, 1, 1});
    }
    uint32_t stored = 0;
    std::memcpy(&stored, graph.dispatches().front().bytes[0].data, sizeof(stored));
    require(graph.dispatches().front().bytes[0].data == payload &&
                stored == kFirstValue,
            "a parameter payload moved as the graph grew");
    for (uint32_t value = 0; value < kLaterDispatches; ++value) {
        const splash::metal::BytesBinding &bytes = graph.dispatches()[value + 1].bytes[0];
        std::memcpy(&stored, bytes.data, sizeof(stored));
        require(stored == value, "a parameter payload was not stored");
        require(value % 3 || (reinterpret_cast<uintptr_t>(bytes.data) % alignof(WideParams) == 0 &&
                              bytes.sizeBytes == sizeof(WideParams)),
                "a parameter payload lost its alignment");
    }

    buffers.push_back(buffer);
    require(!buffers.isInline() && buffers.size() == kBindings + 1 &&
                buffers.back().sameView(buffer),
            "a buffer list past its inline capacity lost a binding");
    const BufferList copied = buffers;
    require(!copied.isInline() && copied.size() == kBindings + 1 && buffers.size() == kBindings + 1 &&
                copied.back().sameView(buffer),
            "copying a heap buffer list lost a binding");
    const BufferList moved = std::move(buffers);
    require(!moved.isInline() && moved.size() == kBindings + 1 &&
                buffers.empty() && buffers.isInline(),
            "moving a heap buffer list did not hand over its storage");
}

void observeCompletion(id command, SEL selector, MTLCommandBufferHandler handler) {
    reinterpret_cast<void (*)(id, SEL, MTLCommandBufferHandler)>(
        originalCompletedHandler)(command, selector, ^(id<MTLCommandBuffer> completed) {
        completedOnGpu.set_value();
        inCompletionHandler = true;
        handler(completed);
        inCompletionHandler = false;
        completionReturned.set_value();
    });
}

NSUInteger delayedCompletionMemoryQuery(id device, SEL selector) {
    ++memoryQueries;
    if (inCompletionHandler) {
        ++completionMemoryQueries;
        releaseMemoryQuery.wait();
    }
    return reinterpret_cast<NSUInteger (*)(id, SEL)>(originalAllocatedSize)(device, selector);
}

void completionDoesNotWaitForMemoryTelemetry(const std::string &metallibPath) {
    MetalBackend backend(metallibPath, kResidencyKeepAliveSeconds, kShortCommandTimeoutSeconds);
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    *static_cast<uint32_t *>(buffer.contents()) = 0;
    const uint32_t count = 1, increment = 7;
    ComputeDispatch dispatch;
    dispatch.pipelineName = "test_add_u32";
    dispatch.buffers = {{0, buffer}};
    dispatch.bytes = {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}};
    dispatch.threadgroups = {1, 1, 1};
    dispatch.threadsPerThreadgroup = {1, 1, 1};
    // Creates the pipeline, whose creation samples memory, before counting.
    (void)backend.submit(dispatch);
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    std::promise<void> release;
    releaseMemoryQuery = release.get_future().share();
    auto gpuDone = completedOnGpu.get_future();
    auto callbackDone = completionReturned.get_future();
    MethodReplacement completion(command, @selector(addCompletedHandler:),
                                 reinterpret_cast<IMP>(observeCompletion));
    originalCompletedHandler = completion.original;
    MethodReplacement memory(device, @selector(currentAllocatedSize),
                             reinterpret_cast<IMP>(delayedCompletionMemoryQuery));
    originalAllocatedSize = memory.original;
    auto ticket = backend.submitCommandAsync({&dispatch, 1});
    const bool sampledOnSubmission = memoryQueries != 0;
    const bool completed = gpuDone.wait_for(std::chrono::seconds(5)) ==
                           std::future_status::ready;
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const bool ready = ticket.ready();
    bool healthy = true;
    try { backend.checkHealth(); }
    catch (const MetalBackendError &) { healthy = false; }
    release.set_value();
    const unsigned queriesBeforeConsumption = memoryQueries;
    (void)ticket.wait();
    require(callbackDone.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
            "completion handler did not drain after telemetry was released");
    require(completed, "test GPU command did not complete");
    require(!sampledOnSubmission,
            "submission sampled device memory while the GPU idled");
    require(ready && healthy && completionMemoryQueries == 0,
            "completed GPU work depends on memory telemetry and can trip the watchdog");
    require(memoryQueries > queriesBeforeConsumption,
            "consuming a completed command did not refresh admission telemetry");
    const unsigned queriesAfterConsumption = memoryQueries;
    (void)ticket.wait();
    require(memoryQueries == queriesAfterConsumption,
            "an already-released ticket queried device memory again");
    require(*static_cast<uint32_t *>(buffer.contents()) == 2 * increment,
            "completion telemetry test produced the wrong result");
    std::cout << "PASS GPU completion independent of memory telemetry\n";
}

id<MTLSharedEvent> commandWatchdogGate = nil;
std::promise<void> delayedCompletionStarted;
std::promise<void> delayedCompletionReturned;
std::shared_future<void> releaseCompletionNotification;
IMP originalCommandStatus = nullptr;
std::atomic<void *> failedCommand{nullptr};
bool injectCommandFailure = false;
std::atomic<bool> delayNextCompletion{false};

IMP originalCommandCommit = nullptr;
void commitBehindWatchdogGate(id command, SEL selector) {
    [command encodeWaitForEvent:commandWatchdogGate value:1];
    reinterpret_cast<void (*)(id, SEL)>(originalCommandCommit)(command, selector);
}

std::atomic<unsigned> commits{0};
IMP originalCountedCommit = nullptr;
void countCommit(id command, SEL selector) {
    ++commits;
    reinterpret_cast<void (*)(id, SEL)>(originalCountedCommit)(command, selector);
}

MTLCommandBufferStatus terminalCommandStatus(id command, SEL selector) {
    if ((__bridge void *)command == failedCommand.load())
        return MTLCommandBufferStatusError;
    return reinterpret_cast<MTLCommandBufferStatus (*)(id, SEL)>(
        originalCommandStatus)(command, selector);
}

void delayCompletionNotification(id command, SEL selector, MTLCommandBufferHandler handler) {
    if (!delayNextCompletion.exchange(false)) {
        reinterpret_cast<void (*)(id, SEL, MTLCommandBufferHandler)>(
            originalCompletedHandler)(command, selector, handler);
        return;
    }
    reinterpret_cast<void (*)(id, SEL, MTLCommandBufferHandler)>(
        originalCompletedHandler)(command, selector, ^(id<MTLCommandBuffer> completed) {
        require(completed.status == MTLCommandBufferStatusCompleted,
                "delayed notification test did not complete on the GPU");
        if (injectCommandFailure)
            failedCommand.store((__bridge void *)completed);
        delayedCompletionStarted.set_value();
        releaseCompletionNotification.wait();
        handler(completed);
        delayedCompletionReturned.set_value();
    });
}

void terminalCommandRecovers(const std::string &metallibPath, bool failed,
                                   bool pendingNext = false) {
    MetalBackend backend(metallibPath, kResidencyKeepAliveSeconds, kShortCommandTimeoutSeconds);
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    *static_cast<uint32_t *>(buffer.contents()) = 0;
    const uint32_t count = 1, increment = 7;
    ComputeDispatch dispatch;
    dispatch.pipelineName = "test_add_u32";
    dispatch.buffers = {{0, buffer}};
    dispatch.bytes = {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}};
    dispatch.threadgroups = {1, 1, 1};
    dispatch.threadsPerThreadgroup = {1, 1, 1};
    id<MTLCommandQueue> queue = [MTLCreateSystemDefaultDevice() newCommandQueue];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    std::promise<void> release;
    releaseCompletionNotification = release.get_future().share();
    delayedCompletionStarted = std::promise<void>{};
    delayedCompletionReturned = std::promise<void>{};
    auto gpuDone = delayedCompletionStarted.get_future();
    auto callbackDone = delayedCompletionReturned.get_future();
    std::atomic<bool> healthy{true};
    std::atomic<unsigned> notifications{0};
    std::string error;
    injectCommandFailure = failed;
    delayNextCompletion = true;
    {
        MethodReplacement status(command, @selector(status),
                                 reinterpret_cast<IMP>(terminalCommandStatus));
        originalCommandStatus = status.original;
        MethodReplacement completion(command, @selector(addCompletedHandler:),
                                     reinterpret_cast<IMP>(delayCompletionNotification));
        originalCompletedHandler = completion.original;
        auto ticket = backend.submitCommandAsync({&dispatch, 1}, [&] { ++notifications; });
        require(gpuDone.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
                "GPU did not reach the delayed completion handler");
        require(!ticket.ready(), "test did not delay the completion notification");
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        const auto check = [&] {
            try { backend.checkHealth(); }
            catch (const MetalBackendError &) { healthy = false; }
        };
        auto peer = std::async(std::launch::async, check);
        check();
        peer.get();
        require(ticket.ready(), "terminal command still depends on its completion handler");
        try { (void)ticket.wait(); }
        catch (const MetalBackendError &failure) { error = failure.what(); }
        require(notifications == 1, "host completion did not notify exactly once");
        require(callbackDone.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready,
                "test released the callback before consuming its result");
        require(*static_cast<uint32_t *>(buffer.contents()) == increment,
                "host completion returned the wrong GPU result");
        dispatch.buffers.clear();
        buffer = {};
        require(backend.memoryStats().allocatedBytes == 0,
                "terminal ticket retained allocations until the callback returned");
        splash::metal::CommandTicket next;
        if (!failed) {
            buffer = sharedBuffer(backend, sizeof(uint32_t));
            *static_cast<uint32_t *>(buffer.contents()) = 0;
            dispatch.buffers = {{0, buffer}};
            if (pendingNext) {
                commandWatchdogGate = [MTLCreateSystemDefaultDevice() newSharedEvent];
                MethodReplacement commit(command, @selector(commit),
                                         reinterpret_cast<IMP>(commitBehindWatchdogGate));
                originalCommandCommit = commit.original;
                next = backend.submitCommandAsync({&dispatch, 1});
            } else {
                next = backend.submitCommandAsync({&dispatch, 1});
            }
        }
        // Metal may serialize later status notifications behind this handler.
        release.set_value();
        require(callbackDone.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
                "delayed completion handler did not drain");
        if (pendingNext) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            std::string failure;
            try { backend.checkHealth(); }
            catch (const MetalBackendError &caught) { failure = caught.what(); }
            require(!next.ready() && failure.find("sequence=2") != std::string::npos,
                    "late callback disarmed the next command's watchdog");
            commandWatchdogGate.signaledValue = 1;
            (void)next.wait();
            commandWatchdogGate = nil;
        } else if (!failed) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!next.ready() && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            require(next.ready(), "backend did not resume after the delayed callback");
            (void)next.wait();
        }
    }
    failedCommand.store(nullptr);
    require(healthy == !failed && notifications == 1,
            "completed GPU work timed out while its notification was delayed");
    if (failed) {
        require(!backend.healthy() && error.find("Metal command 1 failed") != std::string::npos,
                "delayed GPU failure was lost or misclassified: " + error);
        rejects([&] { (void)backend.submitCommandAsync({&dispatch, 1}); },
                "Metal backend is unhealthy", "failed GPU command admitted further work");
        std::cout << "PASS delayed GPU failure preserves its error\n";
        return;
    }
    require(error.empty(), "successful command failed: " + error);
    require(*static_cast<uint32_t *>(buffer.contents()) == increment,
            "backend did not continue after the delayed completion");
    std::cout << (pendingNext ? "PASS late completion preserves the next watchdog\n"
                             : "PASS terminal command completes without its callback\n");
}

void pendingCommandStillTimesOut(const std::string &metallibPath) {
    MetalBackend backend(metallibPath, kResidencyKeepAliveSeconds, kShortCommandTimeoutSeconds);
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    *static_cast<uint32_t *>(buffer.contents()) = 0;
    const uint32_t count = 1, increment = 7;
    ComputeDispatch dispatch;
    dispatch.pipelineName = "test_add_u32";
    dispatch.buffers = {{0, buffer}};
    dispatch.bytes = {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}};
    dispatch.threadgroups = {1, 1, 1};
    dispatch.threadsPerThreadgroup = {1, 1, 1};
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    commandWatchdogGate = [device newSharedEvent];
    splash::metal::CommandTicket ticket;
    {
        MethodReplacement commit(command, @selector(commit),
                                 reinterpret_cast<IMP>(commitBehindWatchdogGate));
        originalCommandCommit = commit.original;
        ticket = backend.submitCommandAsync({&dispatch, 1});
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const bool pending = !ticket.ready();
    std::string failure;
    try { backend.checkHealth(); }
    catch (const MetalBackendError &error) { failure = error.what(); }
    commandWatchdogGate.signaledValue = 1;
    (void)ticket.wait();
    commandWatchdogGate = nil;
    require(pending && !backend.healthy(), "pending GPU command escaped the watchdog");
    require(failure.find("sequence=1") != std::string::npos &&
                failure.find("dispatches=1") != std::string::npos &&
                (failure.find("status=committed") != std::string::npos ||
                 failure.find("status=scheduled") != std::string::npos),
            "command timeout lost its submission diagnostics: " + failure);
    rejects([&] { (void)backend.submitCommandAsync({&dispatch, 1}); },
            "Metal backend is unhealthy", "timed-out backend accepted more work");
    require(*static_cast<uint32_t *>(buffer.contents()) == increment,
            "timed-out command lost resources before GPU completion");

    // A command split at a signal, whose wait the other agent never meets,
    // times out the same way.
    MetalBackend split(metallibPath, kResidencyKeepAliveSeconds, kShortCommandTimeoutSeconds);
    auto splitBuffer = sharedBuffer(split, sizeof(uint32_t));
    const ComputeDispatch splitAddition = addition(splitBuffer, count, increment);
    const SharedEvent event = split.newSharedEvent();
    const std::vector<EventStep> events{{1, event, 1, EventStep::Kind::Signal},
                                        {1, event, 2, EventStep::Kind::Wait}};
    CommandTicket splitTicket =
        split.submitCommandAsync(Command{{&splitAddition, 1}, events});
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::string splitFailure;
    try { split.checkHealth(); }
    catch (const MetalBackendError &error) { splitFailure = error.what(); }
    event.signal(2);
    (void)splitTicket.wait();
    require(!split.healthy() &&
                splitFailure.find("completion timed out") != std::string::npos &&
                splitFailure.find("sequence=1") != std::string::npos &&
                splitFailure.find("dispatches=1") != std::string::npos,
            "a split command's timeout lost its submission diagnostics: " + splitFailure);
    std::cout << "PASS pending GPU command watchdog and resource lifetime\n";
}

// Polls until the backend holds no allocations.
bool awaitAllocationsReleased(const MetalBackend &backend) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (backend.memoryStats().allocatedBytes != 0 &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return backend.memoryStats().allocatedBytes == 0;
}

// A rejected preparation saw the owners in one order. The next command
// binds them in reverse, including two views of the first allocation.
void retainsReorderedViews(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    SharedEvent hold = backend.newSharedEvent();
    CommandTicket ticket;
    uint64_t bytes = 0;
    {
        const uint32_t one = 1;
        const MetalBuffer a = sharedBuffer(backend, 2 * sizeof(uint32_t));
        const MetalBuffer b = sharedBuffer(backend, sizeof(uint32_t));
        bytes = backend.memoryStats().allocatedBytes;
        const std::array invalid{addition(a, one, one), addition(b, one, one), addition({}, one, one)};
        rejects([&] { backend.preparePipelines(invalid); }, "empty buffer", "an empty binding was accepted");
        const std::array dispatches{addition(b, one, one), addition(a, one, one),
                                    addition(backend.view(a, sizeof(uint32_t), sizeof(uint32_t)), one, one)};
        const std::array events{EventStep{0, hold, 1, EventStep::Kind::Wait}};
        ticket = backend.submitCommandAsync(Command{dispatches, events});
    }
    const uint64_t retained = backend.memoryStats().allocatedBytes;
    hold.signal(1);
    (void)ticket.wait();
    require(retained == bytes && awaitAllocationsReleased(backend),
            "a command did not keep both allocations until completion");
}

// A synchronous submission throws once the watchdog gives up on its command,
// which keeps its allocations until the GPU ends it.
void synchronousWaitObeysTheWatchdog(const std::string &metallibPath) {
    MetalBackend backend(metallibPath, kResidencyKeepAliveSeconds, kShortCommandTimeoutSeconds);
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    const uint32_t count = 1, increment = 7;
    ComputeDispatch dispatch{"test_add_u32", {{0, buffer}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
    commandWatchdogGate = [device newSharedEvent];
    std::future<std::string> submitted;
    {
        MethodReplacement commit(command, @selector(commit),
                                 reinterpret_cast<IMP>(commitBehindWatchdogGate));
        originalCommandCommit = commit.original;
        submitted = std::async(std::launch::async, [&]() -> std::string {
            try {
                (void)backend.submitCommandAsync({&dispatch, 1}).wait();
            } catch (const MetalBackendError &error) {
                return error.what();
            }
            return "the command completed";
        });
        require(submitted.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
                "a synchronous wait outlasted the command watchdog");
    }
    const std::string failure = submitted.get();
    require(failure.find("completion timed out") != std::string::npos && !backend.healthy(),
            "a synchronous wait did not fail with the command timeout: " + failure);
    dispatch.buffers.clear();
    buffer = {};
    require(backend.memoryStats().allocatedBytes != 0,
            "an abandoned wait released the allocations of a pending command");
    commandWatchdogGate.signaledValue = 1;
    const bool released = awaitAllocationsReleased(backend);
    commandWatchdogGate = nil;
    require(released, "an abandoned command kept its allocations after the GPU ended it");
    std::cout << "PASS synchronous wait obeys the command watchdog\n";
}

// Destroying a ticket whose command the watchdog gave up on returns while the
// command is still pending, and the command completes once the GPU ends it.
void abandonedTicketReturnsAfterTheWatchdog(const std::string &metallibPath) {
    MetalBackend backend(metallibPath, kResidencyKeepAliveSeconds, kShortCommandTimeoutSeconds);
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    const uint32_t count = 1, increment = 7;
    ComputeDispatch dispatch{"test_add_u32", {{0, buffer}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
    commandWatchdogGate = [device newSharedEvent];
    std::atomic<bool> completed{false};
    splash::metal::CommandTicket ticket;
    {
        MethodReplacement commit(command, @selector(commit),
                                 reinterpret_cast<IMP>(commitBehindWatchdogGate));
        originalCommandCommit = commit.original;
        ticket = backend.submitCommandAsync({&dispatch, 1}, [&] { completed = true; });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    // A failure exits here: unwinding would destroy the ticket, which waits for
    // the watchdog this checks.
    try {
        rejects([&] { backend.checkHealth(); }, "Metal command completion timed out",
                "the watchdog did not give up on a pending command");
    } catch (const std::exception &error) {
        fail(error.what());
    }
    auto destroyed = std::async(std::launch::async, [&ticket] {
        splash::metal::CommandTicket dropped = std::move(ticket);
    });
    require(destroyed.wait_for(std::chrono::seconds(3)) == std::future_status::ready,
            "destroying an abandoned ticket waited for its command");
    dispatch.buffers.clear();
    buffer = {};
    require(!completed && backend.memoryStats().allocatedBytes != 0,
            "an abandoned ticket let go of a pending command's allocations");
    commandWatchdogGate.signaledValue = 1;
    const bool released = awaitAllocationsReleased(backend);
    commandWatchdogGate = nil;
    require(completed && released,
            "an abandoned command did not complete once the GPU ended it");
    std::cout << "PASS abandoned ticket returns after the command watchdog\n";
}

// A stopped backend refuses the next submission before encoding it, and
// stopping is not a failure: the backend stays healthy with nothing in flight.
void stopRefusesSubmission(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    const uint32_t count = 1, increment = 7;
    const ComputeDispatch dispatch{"test_add_u32", {{0, buffer}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    backend.stop();
    rejects([&] { (void)backend.submitCommandAsync({&dispatch, 1}); },
            "Metal backend is stopping", "a stopped backend accepted a submission");
    require(backend.healthy() && !backend.commandInFlight(),
            "refusing a submission while stopping marked the backend unhealthy "
            "or left a command in flight");
    std::cout << "PASS stopped backend refuses submission\n";
}

// A shutdown gives up a synchronous wait as the watchdog does: the wait
// throws and the backend is unhealthy, and the command keeps its allocations
// until the GPU ends it.
void shutdownInterruptsACommandWait(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    std::atomic<bool> stop{false};
    backend.setWaitInterrupt([&] { return stop.load(); });
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    const uint32_t count = 1, increment = 7;
    ComputeDispatch dispatch{"test_add_u32", {{0, buffer}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
    commandWatchdogGate = [device newSharedEvent];
    std::future<std::string> submitted;
    {
        MethodReplacement commit(command, @selector(commit),
                                 reinterpret_cast<IMP>(commitBehindWatchdogGate));
        originalCommandCommit = commit.original;
        submitted = std::async(std::launch::async, [&]() -> std::string {
            try {
                (void)backend.submitCommandAsync({&dispatch, 1}).wait();
            } catch (const MetalBackendError &error) {
                return error.what();
            }
            return "the command completed";
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        stop = true;
        require(submitted.wait_for(std::chrono::seconds(3)) == std::future_status::ready,
                "a shutdown did not end a synchronous wait");
    }
    const std::string failure = submitted.get();
    require(failure.find("shutdown") != std::string::npos && !backend.healthy(),
            "a shutdown did not fail the synchronous wait: " + failure);
    dispatch.buffers.clear();
    buffer = {};
    require(backend.memoryStats().allocatedBytes != 0,
            "an interrupted wait released the allocations of a pending command");
    commandWatchdogGate.signaledValue = 1;
    const bool released = awaitAllocationsReleased(backend);
    commandWatchdogGate = nil;
    require(released, "an interrupted command kept its allocations after the GPU ended it");
    std::cout << "PASS shutdown interrupts a command wait\n";
}

// A shutdown gives up a wait for a command's tail (settleTail) as it gives up
// a command's wait, long before the watchdog would: the wait throws and the
// backend is unhealthy, and the tail keeps its allocations until the GPU ends
// it.
void shutdownInterruptsATailWait(const std::string &metallibPath) {
    constexpr double kTimeoutSeconds = 30.0;
    MetalBackend backend(metallibPath, kResidencyKeepAliveSeconds, kTimeoutSeconds);
    std::atomic<bool> stop{false};
    backend.setWaitInterrupt([&] { return stop.load(); });
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    const uint32_t count = 1, one = 1;
    std::vector<ComputeDispatch> part(1, addition(buffer, count, one));
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
    commandWatchdogGate = [device newSharedEvent];
    // The command commits as usual; its tail, built after that, commits
    // behind the gate.
    std::optional<MethodReplacement> gated;
    (void)backend
        .submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {},
                                 [&] {
                                     gated.emplace(command, @selector(commit),
                                                   reinterpret_cast<IMP>(commitBehindWatchdogGate));
                                     originalCommandCommit = gated->original;
                                     return Command{part, {}};
                                 })
        .wait();
    gated.reset();
    require(backend.tailFollows() != 0, "the held tail was left out");
    auto settled = std::async(std::launch::async, [&]() -> std::string {
        try {
            backend.settleTail();
        } catch (const MetalBackendError &error) {
            return error.what();
        }
        return "the tail ended";
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    stop = true;
    const bool interrupted = settled.wait_for(std::chrono::seconds(3)) == std::future_status::ready;
    bool refused = false;
    if (interrupted) {
        try {
            backend.releaseMemory(buffer);
        } catch (const MetalBackendError &) {
            refused = true;
        }
    }
    part.clear();
    buffer = {};
    const bool kept = backend.memoryStats().allocatedBytes != 0;
    commandWatchdogGate.signaledValue = 1;
    const std::string failure = settled.get();
    const bool released = awaitAllocationsReleased(backend);
    commandWatchdogGate = nil;
    require(interrupted && failure.find("shutdown") != std::string::npos && !backend.healthy(),
            "a shutdown did not give up the wait for a tail: " + failure);
    require(refused, "a release succeeded while the abandoned tail still held the buffer");
    require(kept && released, "an interrupted wait for a tail released its allocations before the GPU ended it, "
                              "or they stayed after");
    std::cout << "PASS shutdown interrupts a tail wait\n";
}

// Destroying a ticket during a shutdown still waits for its command: only
// wait() gives a command up for a shutdown, and only the watchdog judges the
// backend's health meanwhile.
void shutdownLeavesTicketTeardownToTheCommand(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    backend.setWaitInterrupt([] { return true; });
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    const uint32_t count = 1, increment = 7;
    ComputeDispatch dispatch{"test_add_u32", {{0, buffer}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
    commandWatchdogGate = [device newSharedEvent];
    splash::metal::CommandTicket ticket;
    {
        MethodReplacement commit(command, @selector(commit),
                                 reinterpret_cast<IMP>(commitBehindWatchdogGate));
        originalCommandCommit = commit.original;
        ticket = backend.submitCommandAsync({&dispatch, 1});
    }
    auto destroyed = std::async(std::launch::async, [&ticket] {
        splash::metal::CommandTicket dropped = std::move(ticket);
    });
    // Longer than a wait slice, after which a wait for wait() would give up.
    const bool waited = destroyed.wait_for(std::chrono::milliseconds(1500)) ==
                        std::future_status::timeout;
    backend.checkHealth();
    commandWatchdogGate.signaledValue = 1;
    const bool returned = destroyed.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready;
    commandWatchdogGate = nil;
    require(waited && returned && backend.healthy(),
            "a shutdown gave up a command its ticket's teardown waits for");
    std::cout << "PASS shutdown leaves ticket teardown to the command\n";
}

// A command that completes while its wait asks about a shutdown stays a
// success: the wait gives up only a command still unfinished, so the backend
// stays healthy.
void shutdownSparesACommandThatCompletes(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    const uint32_t count = 1, increment = 7;
    ComputeDispatch dispatch{"test_add_u32", {{0, buffer}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
    commandWatchdogGate = [device newSharedEvent];
    std::atomic<bool> completed{false};
    // The command completes after the wait's slice ended, before the wait
    // decides.
    backend.setWaitInterrupt([&] {
        commandWatchdogGate.signaledValue = 1;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!completed && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return true;
    });
    splash::metal::CommandTicket ticket;
    {
        MethodReplacement commit(command, @selector(commit),
                                 reinterpret_cast<IMP>(commitBehindWatchdogGate));
        originalCommandCommit = commit.original;
        ticket = backend.submitCommandAsync({&dispatch, 1}, [&] { completed = true; });
    }
    std::string failure;
    try {
        (void)ticket.wait();
    } catch (const MetalBackendError &error) {
        failure = error.what();
    }
    commandWatchdogGate = nil;
    require(completed && failure.empty() && backend.healthy(),
            "a shutdown gave up a command that completed: " + failure);
    std::cout << "PASS shutdown spares a command that completes\n";
}

// Profiling times every dispatch of every command, a command of one dispatch
// included, and hands back a completed ticket with their summed time.
void dispatchProfilingCoversEveryCommand(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, increment = 1;
    const ComputeDispatch dispatch{"test_add_u32", {{0, buffer}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    BackendInstrumentation::setDispatchProfiling(backend, true);
    for (const size_t dispatches : {1, 2}) {
        const std::vector<ComputeDispatch> command(dispatches, dispatch);
        bool notified = false;
        auto ticket =
            backend.submitCommandAsync(command, [&] { notified = true; });
        require(notified && ticket.ready(),
                "a profiled command was not complete on return");
        const auto timing = ticket.wait();
        const auto profile = BackendInstrumentation::takeDispatchProfile(backend);
        double total = 0.0;
        for (const auto &entry : profile) {
            require(entry.pipelineName == dispatch.pipelineName,
                    "a profiled dispatch lost its pipeline name");
            total += entry.gpuSeconds;
        }
        require(profile.size() == dispatches && timing.gpuSeconds == total,
                "profiling skipped a dispatch or misreported the command");
    }
    // A command without event steps profiles as its dispatches do; one with
    // them is refused.
    const std::vector<ComputeDispatch> pair(2, dispatch);
    auto ticket = backend.submitCommandAsync(Command{pair, {}});
    require(ticket.ready() &&
                BackendInstrumentation::takeDispatchProfile(backend).size() == 2,
            "a command without event steps was not profiled");
    (void)ticket.wait();
    const EventStep step{1, backend.newSharedEvent(), 1, EventStep::Kind::Signal};
    rejects([&] { (void)backend.submitCommandAsync(Command{pair, {&step, 1}}); },
            "does not replay event steps",
            "profiling replayed a command without its event steps");
    BackendInstrumentation::setDispatchProfiling(backend, false);
    require(*value == 5, "profiling did not run each dispatch exactly once");
    std::cout << "PASS dispatch profiling covers every command\n";
}

// Preparing a dispatch compiles its pipeline without submitting anything, so
// its submission compiles nothing, and rejects what submission would.
void preparedPipelinesCompileAhead(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, increment = 1;
    const ComputeDispatch dispatch{"test_add_u32", {{0, buffer}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    backend.preparePipelines({&dispatch, 1});
    require(BackendInstrumentation::cachedPipelines(backend) == 1 &&
                BackendInstrumentation::submittedCommands(backend) == 0 &&
                *value == 0,
            "preparing a dispatch did more than compile its pipeline");
    (void)backend.submit(dispatch);
    require(BackendInstrumentation::cachedPipelines(backend) == 1 && *value == 1,
            "submitting a prepared dispatch compiled its pipeline again");
    ComputeDispatch oversized = dispatch;
    oversized.threadsPerThreadgroup = {4096, 1, 1};
    rejects([&] { backend.preparePipelines({&oversized, 1}); },
            "threadsPerThreadgroup exceeds pipeline capability",
            "a dispatch past its pipeline's thread limit was prepared");
    ComputeDispatch missing = dispatch;
    missing.pipelineName = "does_not_exist";
    rejects([&] { backend.preparePipelines({&missing, 1}); },
            "missing Metal function: does_not_exist",
            "a dispatch of a missing function was prepared");
    require(backend.healthy() &&
                BackendInstrumentation::submittedCommands(backend) == 1,
            "a rejected preparation poisoned the backend or submitted work");
    std::cout << "PASS prepared pipelines compile ahead\n";
}

// A dispatch's function constants specialize its pipeline: a pipeline per
// name and values, each running with its values.
void functionConstantsSpecializePipelines(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    auto buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<uint32_t *>(buffer.contents());
    *value = 0;
    ComputeDispatch dispatch{"test_add_constant_u32", {{0, buffer}}, {}, {1, 1, 1}, {1, 1, 1}};
    for (const uint32_t increment : {3u, 5u, 3u}) {
        dispatch.constants = {increment};
        (void)backend.submit(dispatch);
    }
    require(*value == 11 && BackendInstrumentation::cachedPipelines(backend) == 2,
            "function constants did not specialize a pipeline per value");
    std::cout << "PASS function constants specialize pipelines\n";
}

// The pipelines a command names that the backend has not created are created
// together: each once, as many as creating them a dispatch at a time makes,
// running as those do; a failure throws as one alone does, the first in
// dispatch order, with the pipelines created beside it cached. Serving has
// begun, so the backend counts and logs each pipeline it creates.
void pipelinesCreatedTogether(const std::string &metallibPath) {
    const uint32_t count = 1, one = 1;
    // Nine dispatches of five pipelines: test_add_constant_u32 at 3, 5 and 7,
    // test_add_u32 and test_copy_u32. The word ends at 3 + 5 + 3 + 7 + 4.
    const auto dispatches = [&](const MetalBuffer &word, const MetalBuffer &copy) {
        std::vector<ComputeDispatch> result;
        for (const uint32_t increment : {3u, 5u, 3u, 7u}) {
            ComputeDispatch specialized{"test_add_constant_u32", {{0, word}}, {}, {1, 1, 1}, {1, 1, 1}};
            specialized.constants = {increment};
            result.push_back(specialized);
            result.push_back(addition(word, count, one));
        }
        result.push_back({"test_copy_u32", {{0, word}, {1, copy}}, {{2, &count, sizeof(count)}}, {1, 1, 1}, {1, 1, 1}});
        return result;
    };
    const auto run = [&](bool together, std::string &log) {
        MetalBackend backend(metallibPath);
        backend.beginServing();
        const MetalBuffer word = sharedBuffer(backend, sizeof(uint32_t)), copy = sharedBuffer(backend, sizeof(uint32_t));
        *static_cast<uint32_t *>(word.contents()) = 0;
        const std::vector<ComputeDispatch> command = dispatches(word, copy);
        log = capturedStderr([&] {
            if (together)
                (void)backend.submitCommandAsync(command).wait();
            else
                for (const ComputeDispatch &dispatch : command) (void)backend.submit(dispatch);
        });
        require(*static_cast<uint32_t *>(word.contents()) == 22 && *static_cast<uint32_t *>(copy.contents()) == 22,
                std::string(together ? "pipelines created together" : "pipelines created one at a time") +
                    " did not run as their dispatches ask");
        return std::pair(backend.pipelinesCreatedWhileServing(), BackendInstrumentation::cachedPipelines(backend));
    };
    std::string together, alone;
    require(run(true, together) == std::pair<uint64_t, size_t>(5, 5) && run(false, alone) == std::pair<uint64_t, size_t>(5, 5),
            "a command's pipelines were not each created once, as a dispatch at a time creates them");
    // Logged once each, in the order the command first names them.
    size_t at = 0;
    for (const char *name : {"test_add_constant_u32(3)", "test_add_u32", "test_add_constant_u32(5)",
                             "test_add_constant_u32(7)", "test_copy_u32"}) {
        const std::string line = std::string("Metal created pipeline ") + name + " while serving";
        const size_t found = together.find(line, at);
        require(found != std::string::npos && together.find(line, found + 1) == std::string::npos &&
                    alone.find(line) != std::string::npos,
                "a pipeline created together was not logged once, in dispatch order: " + together);
        at = found + 1;
    }

    MetalBackend backend(metallibPath);
    const MetalBuffer word = sharedBuffer(backend, sizeof(uint32_t));
    *static_cast<uint32_t *>(word.contents()) = 0;
    ComputeDispatch specialized{"test_add_constant_u32", {{0, word}}, {}, {1, 1, 1}, {1, 1, 1}};
    specialized.constants = {9};
    ComputeDispatch missingB = addition(word, count, one), missingA = missingB;
    missingB.pipelineName = "does_not_exist_b";
    missingA.pipelineName = "does_not_exist_a";
    const ComputeDispatch failing[] = {addition(word, count, one), missingB, specialized, missingA};
    rejects([&] { backend.preparePipelines(failing); }, "missing Metal function: does_not_exist_b",
            "a command's first failing pipeline did not fail its preparation");
    require(backend.healthy() && BackendInstrumentation::cachedPipelines(backend) == 2,
            "the pipelines created beside a failing one were not cached");
    const ComputeDispatch working[] = {addition(word, count, one), specialized};
    (void)backend.submitCommandAsync(working).wait();
    require(*static_cast<uint32_t *>(word.contents()) == 10 && BackendInstrumentation::cachedPipelines(backend) == 2,
            "the pipelines created beside a failing one did not serve their dispatches");
    std::cout << "PASS pipelines created together\n";
}

std::atomic<unsigned> blitEncoders{0};
std::atomic<unsigned> computeEncoders{0};
IMP originalBlitEncoder = nullptr;
IMP originalComputeEncoder = nullptr;
id countBlitEncoder(id command, SEL selector) {
    ++blitEncoders;
    return reinterpret_cast<id (*)(id, SEL)>(originalBlitEncoder)(command, selector);
}
id countComputeEncoder(id command, SEL selector) {
    ++computeEncoders;
    return reinterpret_cast<id (*)(id, SEL)>(originalComputeEncoder)(command, selector);
}

// Counts what residency sets ask of Metal while it lives, passing every call
// on: requests and ends of residency, removals of a member and commits. All
// sets share the class of the one it creates. Arm it before the backend it
// observes, so that no call races the swap.
class ResidencyCalls final {
public:
    ResidencyCalls() {
        originalRequest = request_.original;
        originalEnd = end_.original;
        originalRemoval = removal_.original;
        originalCommit = commit_.original;
        requests = ends = removals = commits = 0;
    }

    static inline std::atomic<unsigned> requests{0};
    static inline std::atomic<unsigned> ends{0};
    static inline std::atomic<unsigned> removals{0};
    static inline std::atomic<unsigned> commits{0};

private:
    static inline IMP originalRequest = nullptr;
    static inline IMP originalEnd = nullptr;
    static inline IMP originalRemoval = nullptr;
    static inline IMP originalCommit = nullptr;

    static void countRequest(id set, SEL selector) {
        ++requests;
        reinterpret_cast<void (*)(id, SEL)>(originalRequest)(set, selector);
    }
    static void countEnd(id set, SEL selector) {
        ++ends;
        reinterpret_cast<void (*)(id, SEL)>(originalEnd)(set, selector);
    }
    static void countRemoval(id set, SEL selector, id allocation) {
        ++removals;
        reinterpret_cast<void (*)(id, SEL, id)>(originalRemoval)(set, selector, allocation);
    }
    static void countSetCommit(id set, SEL selector) {
        ++commits;
        reinterpret_cast<void (*)(id, SEL)>(originalCommit)(set, selector);
    }

    id<MTLResidencySet> set_ = [MTLCreateSystemDefaultDevice()
        newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
    MethodReplacement request_{set_, @selector(requestResidency),
                               reinterpret_cast<IMP>(countRequest)};
    MethodReplacement end_{set_, @selector(endResidency), reinterpret_cast<IMP>(countEnd)};
    MethodReplacement removal_{set_, @selector(removeAllocation:),
                               reinterpret_cast<IMP>(countRemoval)};
    MethodReplacement commit_{set_, @selector(commit), reinterpret_cast<IMP>(countSetCommit)};
};

// Polls until `done` holds or `limit` passes, and returns whether it held.
template <typename Predicate>
bool waitFor(Predicate done, std::chrono::milliseconds limit) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!done() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return done();
}

// A lapsed keep-alive ends residency with one dispatch of a kernel built with
// the library, never a blit whose driver program compiles at that moment, and
// destroying a backend that holds its set submits no GPU work at all.
void residencyEndsWithoutBlits(const std::string &metallibPath) {
    constexpr double kKeepAliveSeconds = 0.2;
    id<MTLCommandBuffer> command =
        [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
    commits = 0;
    blitEncoders = 0;
    computeEncoders = 0;
    MethodReplacement committing(command, @selector(commit),
                                 reinterpret_cast<IMP>(countCommit));
    originalCountedCommit = committing.original;
    MethodReplacement blits(command, @selector(blitCommandEncoder),
                            reinterpret_cast<IMP>(countBlitEncoder));
    originalBlitEncoder = blits.original;
    MethodReplacement computes(command, @selector(computeCommandEncoder),
                               reinterpret_cast<IMP>(countComputeEncoder));
    originalComputeEncoder = computes.original;
    ResidencyCalls calls;
    unsigned lapseCommits = 0, lapseComputes = 0;
    {
        MetalBackend backend(metallibPath, kKeepAliveSeconds);
        const uint64_t page = static_cast<uint64_t>(getpagesize());
        MetalBuffer lapsing = sharedBuffer(backend, page);
        (void)waitFor([] { return commits != 0; }, std::chrono::seconds(5));
        lapseCommits = commits.exchange(0);
        lapseComputes = computeEncoders.exchange(0);
        // Allocating another buffer holds the set again for the teardown.
        const unsigned requested = calls.requests;
        MetalBuffer held = sharedBuffer(backend, page);
        require(waitFor([&] { return calls.requests > requested; }, std::chrono::seconds(1)),
                "an allocation did not hold the set");
    }
    require(lapseCommits == 1 && lapseComputes == 1,
            "a lapsed keep-alive did not end residency with one compute dispatch");
    require(commits == 0 && computeEncoders == 0 && calls.ends == 2,
            "backend teardown submitted GPU work or did not end residency");
    require(blitEncoders == 0, "residency encoded a blit");
    std::cout << "PASS residency ends without blits\n";
}

// A buffer's memory returns once its last view is gone, and a set the
// backend still holds lets its buffers go with the backend, though the
// serving thread's autorelease pool, like this one, never drains.
void residencyReturnsRemovedBuffers(const std::string &metallibPath) {
    constexpr uint64_t kBytes = 64ull << 20;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    {
        MetalBackend backend(metallibPath);
        const uint64_t before = device.currentAllocatedSize;
        MetalBuffer buffer = sharedBuffer(backend, kBytes);
        buffer = {};
        require(device.currentAllocatedSize <= before + (1ull << 20),
                "a buffer taken out of the residency set kept its memory");
    }
    const uint64_t before = device.currentAllocatedSize;
    {
        MetalBuffer buffer;
        {
            MetalBackend backend(metallibPath);
            buffer = sharedBuffer(backend, kBytes);
        }
    }
    require(device.currentAllocatedSize <= before + (32ull << 20),
            "a destroyed backend's residency set kept its buffers");
    std::cout << "PASS residency returns removed buffers\n";
}

// Every buffer is held from its allocation until the keep-alive passes
// without a command, the next command holds it again at once, and its last
// view takes it out of the set.
void buffersStayResident(const std::string &metallibPath) {
    constexpr double kKeepAliveSeconds = 1.0;
    ResidencyCalls calls;
    MetalBackend backend(metallibPath, kKeepAliveSeconds);
    const uint64_t page = static_cast<uint64_t>(getpagesize());
    const auto start = std::chrono::steady_clock::now();
    MetalBuffer dropped = backend.view(sharedBuffer(backend, page), 0, 64);
    MetalBuffer used = sharedBuffer(backend, page);
    const uint64_t each = backend.memoryStats().allocatedBytes / 2;
    require(waitFor([&] { return calls.requests != 0; }, std::chrono::seconds(1)),
            "buffers were not held at once");
    (void)waitFor([&] { return calls.ends != 0; }, std::chrono::seconds(5));
    const std::chrono::duration<double> lapsedAfter = std::chrono::steady_clock::now() - start;
    require(calls.ends == 1 && lapsedAfter.count() >= kKeepAliveSeconds,
            "buffers did not lapse once the keep-alive passed without a command");
    dropped = {};
    require(calls.removals == 1 && backend.memoryStats().allocatedBytes == each,
            "a buffer whose last view is gone is still a member");
    const uint32_t count = 1, increment = 7;
    *static_cast<uint32_t *>(used.contents()) = 0;
    ComputeDispatch dispatch{"test_add_u32", {{0, used}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    const unsigned requested = calls.requests;
    auto ticket = backend.submitCommandAsync({&dispatch, 1});
    require(waitFor([&] { return calls.requests > requested; }, std::chrono::seconds(1)),
            "a command did not hold the buffers again");
    (void)ticket.wait();
    require(*static_cast<uint32_t *>(used.contents()) == increment,
            "a command on a resident buffer produced the wrong result");
    std::cout << "PASS buffers stay resident keep_alive_seconds=" << kKeepAliveSeconds
              << " lapsed_after_seconds=" << lapsedAfter.count() << '\n';
}

// An infinite keep-alive (--idle-release off) holds the set while the backend
// lives: the heartbeat goes on requesting residency and never ends it. A
// keep-alive that is not positive is refused.
void infiniteKeepAliveHoldsResidency(const std::string &metallibPath) {
    ResidencyCalls calls;
    {
        MetalBackend backend(metallibPath, std::numeric_limits<double>::infinity());
        MetalBuffer held = sharedBuffer(backend, static_cast<uint64_t>(getpagesize()));
        require(waitFor([&] { return calls.requests >= 3; }, std::chrono::seconds(5)),
                "the heartbeat stopped requesting an infinitely kept set");
        require(calls.ends == 0, "an infinite keep-alive ended residency");
    }
    for (double keepAlive : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()})
        rejects([&] { MetalBackend backend(metallibPath, keepAlive); },
                "residency keep-alive must be positive",
                "a keep-alive that is not positive was accepted");
    std::cout << "PASS infinite keep-alive holds residency\n";
}

// Allocating into a held set wires the buffer at the set's commit: the
// serving thread asks Metal for no residency of its own, and only the
// heartbeat requests the set while allocations follow one another.
void allocationDoesNotRequestResidency(const std::string &metallibPath) {
    constexpr uint32_t kAllocations = 20;
    constexpr double kBeatSeconds = 0.5;
    ResidencyCalls calls;
    MetalBackend backend(metallibPath);
    const uint64_t page = static_cast<uint64_t>(getpagesize());
    MetalBuffer used = sharedBuffer(backend, page);
    const uint32_t count = 1, increment = 7;
    const ComputeDispatch dispatch{"test_add_u32", {{0, used}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    (void)backend.submitCommandAsync({&dispatch, 1}).wait();
    require(waitFor([&] { return calls.requests != 0; }, std::chrono::seconds(1)),
            "the set was not held before the allocations");
    const unsigned held = calls.requests;
    const auto start = std::chrono::steady_clock::now();
    std::vector<MetalBuffer> buffers;
    for (uint32_t index = 0; index < kAllocations; ++index)
        buffers.push_back(sharedBuffer(backend, page));
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    const unsigned requests = calls.requests - held;
    require(requests <= 1 + elapsed.count() / kBeatSeconds,
            "allocations requested residency: " + std::to_string(requests) +
                " requests in " + std::to_string(elapsed.count()) + " s");
    std::cout << "PASS allocation does not request residency allocations=" << kAllocations
              << " requests=" << requests << '\n';
}

// Allocating, lapsing and holding again race the heartbeat while another
// thread drops buffers, as command completion can, and the backend is then
// destroyed with its heartbeat live and a buffer outliving it. Nothing may
// block, and every command must see its buffer.
void residencyRacesTheHeartbeat(const std::string &metallibPath) {
    constexpr double kKeepAliveSeconds = 0.05;
    constexpr int kRounds = 24;
    ResidencyCalls calls;
    auto backend = std::make_unique<MetalBackend>(metallibPath, kKeepAliveSeconds);
    const uint64_t page = static_cast<uint64_t>(getpagesize());
    MetalBuffer used = sharedBuffer(*backend, page);
    *static_cast<uint32_t *>(used.contents()) = 0;
    std::mutex mutex;
    std::condition_variable ready;
    std::vector<MetalBuffer> handed;
    bool finished = false;
    std::thread dropper([&] {
        std::unique_lock lock(mutex);
        while (!finished || !handed.empty()) {
            ready.wait(lock, [&] { return finished || !handed.empty(); });
            std::vector<MetalBuffer> drop = std::move(handed);
            handed.clear();
            lock.unlock();
            drop.clear();
            lock.lock();
        }
    });
    const uint32_t count = 1, increment = 1;
    ComputeDispatch dispatch{"test_add_u32", {{0, used}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    int lapses = 0;
    for (int round = 0; round < kRounds; ++round) {
        MetalBuffer member = sharedBuffer(*backend, page);
        {
            std::lock_guard lock(mutex);
            handed.push_back(std::move(member));
        }
        ready.notify_one();
        // Every third round lets the heartbeat end residency, so that its
        // command holds the set again.
        if (round % 3 == 2) {
            const unsigned ended = calls.ends;
            lapses += waitFor([&] { return calls.ends > ended; }, std::chrono::seconds(2));
        }
        (void)backend->submitCommandAsync({&dispatch, 1}).wait();
    }
    {
        std::lock_guard lock(mutex);
        finished = true;
    }
    ready.notify_one();
    dropper.join();
    require(*static_cast<uint32_t *>(used.contents()) == kRounds,
            "a command racing the residency heartbeat produced the wrong result");
    require(lapses == kRounds / 3, "residency did not lapse between the racing commands");
    (void)backend->submitCommandAsync({&dispatch, 1}).wait();
    backend.reset();
    used = {};
    std::cout << "PASS residency races the heartbeat rounds=" << kRounds
              << " lapses=" << lapses << '\n';
}

// Kernels reach shared buffers only through GPU addresses in a table, as
// they reach KV extents (BufferReach::Addressed). The table names them
// (MetalBackend::setTableReach), and each encoder that binds it makes them
// resident, also once the backend's set has lapsed, while no residency set
// is attached to the command queue; one dispatch reads what the previous one
// wrote through them; the CPU reads what kernels wrote and kernels read what
// the CPU wrote between commands; and buffers released and allocated again
// between commands work at once. Only a Shared table names buffers, only
// Addressed ones, and only an Addressed buffer has a GPU address.
void buffersReachedThroughTables(const std::string &metallibPath) {
    constexpr double kKeepAliveSeconds = 0.2;
    constexpr uint32_t kBuffers = 6, kWords = 16384, kRounds = 60;
    constexpr uint64_t kBytes = uint64_t{kWords} * sizeof(uint32_t);
    QueueSets sets;
    EncoderUses recorded;
    ResidencyCalls calls;
    MetalBackend backend(metallibPath, kKeepAliveSeconds);
    MetalBuffer table = sharedBuffer(backend, kBuffers * sizeof(uint64_t));
    MetalBuffer mismatches = sharedBuffer(backend, sizeof(uint32_t));
    // A second table of the same buffers.
    MetalBuffer other = sharedBuffer(backend, kBuffers * sizeof(uint64_t));
    const uint64_t before = backend.memoryStats().allocatedBytes;
    const auto addressedBuffer = [&] {
        return backend.allocateBuffer(kBytes, BufferStorage::Shared, "addressed", BufferReach::Addressed);
    };
    std::vector<MetalBuffer> buffers(kBuffers);
    for (MetalBuffer &buffer : buffers) buffer = addressedBuffer();
    require(buffers[0].storage() == BufferStorage::Shared && buffers[0].contents() &&
                buffers[0].sizeBytes() == kBytes &&
                backend.memoryStats().allocatedBytes == before + kBuffers * kBytes,
            "buffers were not allocated or counted at their size");
    require(buffers[0].gpuAddress() &&
                backend.view(buffers[0], 4096, 4096).gpuAddress() ==
                    buffers[0].gpuAddress() + 4096,
            "a view's GPU address does not start at its offset");

    auto *entries = static_cast<uint64_t *>(table.contents());
    for (uint32_t index = 0; index < kBuffers; ++index)
        entries[index] = buffers[index].gpuAddress();
    backend.setTableReach(table, buffers);
    const uint32_t words = kWords;
    uint32_t seed = 0;
    const std::array<ComputeDispatch, 2> command{
        ComputeDispatch{"addressed_write_u32", {{0, table}},
            {{1, &words, sizeof(words)}, {2, &seed, sizeof(seed)}},
            {kWords / 256, kBuffers, 1}, {256, 1, 1}},
        ComputeDispatch{"addressed_check_u32", {{0, table}, {3, mismatches}},
            {{1, &words, sizeof(words)}, {2, &seed, sizeof(seed)}},
            {kWords / 256, kBuffers, 1}, {256, 1, 1}}};
    const std::array<ComputeDispatch, 1> check{command[1]};
    const auto expected = [&](uint32_t index, uint32_t word) {
        return seed ^ (index * 131071u + word);
    };
    uint32_t regrown = 0;
    bool lapsedRound = false;
    for (uint32_t round = 0; round < kRounds; ++round) {
        if (round % 5 == 4) {
            const uint32_t index = round % kBuffers;
            buffers[index] = {};
            require(backend.memoryStats().allocatedBytes ==
                        before + (kBuffers - 1) * kBytes,
                    "a released buffer is still counted");
            buffers[index] = addressedBuffer();
            entries[index] = buffers[index].gpuAddress();
            backend.setTableReach(table, buffers);
            ++regrown;
        }
        if (round == kRounds / 2) {
            const unsigned ended = calls.ends;
            require(waitFor([&] { return calls.ends > ended; }, std::chrono::seconds(5)),
                    "the buffers did not lapse with the residency set");
            lapsedRound = true;
        }
        seed = 0x9e3779b9u * (round + 1);
        *static_cast<uint32_t *>(mismatches.contents()) = 0;
        // Every third round the CPU writes what the check expects, and the
        // command only checks it.
        const bool hostWrites = round % 3 == 2;
        if (hostWrites) {
            for (uint32_t index = 0; index < kBuffers; ++index) {
                auto *contents = static_cast<uint32_t *>(buffers[index].contents());
                for (uint32_t word = 0; word < kWords; ++word)
                    contents[word] = expected(index, word);
            }
        }
        recorded.uses.clear();
        auto ticket = hostWrites ? backend.submitCommandAsync(check)
                                 : backend.submitCommandAsync(command);
        require(backend.commandInFlight(), "a submitted command is not in flight");
        (void)ticket.wait();
        require(recorded.uses.size() == 1 && recorded.uses[0].count == kBuffers &&
                    recorded.uses[0].usage == (MTLResourceUsageRead | MTLResourceUsageWrite),
                "an encoder did not make the buffers its table reaches resident once");
        require(!backend.commandInFlight(), "a consumed command is still in flight");
        require(*static_cast<uint32_t *>(mismatches.contents()) == 0,
                "round " + std::to_string(round) +
                    " read wrong data through the addresses of its buffers");
        for (uint32_t index = 0; index < kBuffers; ++index) {
            const auto *contents = static_cast<const uint32_t *>(buffers[index].contents());
            for (uint32_t word = 0; word < kWords; ++word) {
                if (contents[word] != expected(index, word))
                    fail("round " + std::to_string(round) +
                         ": the CPU read other data than the kernels wrote");
            }
        }
    }
    require(sets.added.empty(), "a residency set was attached to the command queue");

    // Two tables that reach the same buffers, as a lane's page and index
    // tables do, make them resident once in an encoder that binds both.
    std::memcpy(other.contents(), entries, kBuffers * sizeof(uint64_t));
    backend.setTableReach(other, buffers);
    *static_cast<uint32_t *>(mismatches.contents()) = 0;
    const std::array<ComputeDispatch, 2> both{
        command[1],
        ComputeDispatch{"addressed_check_u32", {{0, other}, {3, mismatches}},
            {{1, &words, sizeof(words)}, {2, &seed, sizeof(seed)}},
            {kWords / 256, kBuffers, 1}, {256, 1, 1}}};
    recorded.uses.clear();
    (void)backend.submitCommandAsync(both).wait();
    require(recorded.uses.size() == 1 && recorded.uses[0].count == kBuffers &&
                *static_cast<uint32_t *>(mismatches.contents()) == 0,
            "an encoder made the buffers two tables reach resident more than once");
    // Naming what the last entry reaches keeps what the entries before it
    // reach: an encoder binding only the first still declares their buffers.
    const uint64_t entryBytes = sizeof(uint64_t);
    backend.setTableReach(backend.view(table, (kBuffers - 1) * entryBytes, entryBytes),
                          std::span(&buffers[kBuffers - 1], 1));
    const std::array<ComputeDispatch, 1> first{
        ComputeDispatch{"addressed_check_u32", {{0, backend.view(table, 0, entryBytes)}, {3, mismatches}},
            {{1, &words, sizeof(words)}, {2, &seed, sizeof(seed)}},
            {kWords / 256, 1, 1}, {256, 1, 1}}};
    recorded.uses.clear();
    (void)backend.submitCommandAsync(first).wait();
    require(recorded.uses.size() == 1 && recorded.uses[0].count == kBuffers &&
                *static_cast<uint32_t *>(mismatches.contents()) == 0,
            "rewriting a table's last entry dropped what its first entry reaches");
    const std::vector<MetalBuffer> reached{buffers[0]};
    buffers.clear();
    require(backend.memoryStats().allocatedBytes == before + kBytes && calls.removals == kBuffers - 1 + regrown,
            "released buffers stayed counted or in the residency set");
    const MetalBuffer privateTable = backend.allocateBuffer(64, BufferStorage::Private, "private-table");
    rejects([&] { backend.setTableReach(privateTable, reached); },
            "only a Shared Metal buffer holds addresses the host writes", "a table was not Shared");
    const MetalBuffer bound = sharedBuffer(backend, sizeof(uint64_t));
    rejects([&] { backend.setTableReach(table, std::span(&bound, 1)); },
            "only a Metal buffer allocated BufferReach::Addressed is reached by address",
            "a table named a Bound buffer");
    rejects([&] { (void)bound.gpuAddress(); }, "allocated BufferReach::Addressed has a GPU address",
            "a Bound buffer had a GPU address");
    rejects([&] {
                (void)backend.allocateBuffer(kBytes, BufferStorage::Private, "private", BufferReach::Addressed);
            },
            "only a Shared Metal buffer is reached by its address", "a Private buffer was reached by its address");
    std::cout << "PASS buffers reached through tables rounds=" << kRounds
              << " regrown=" << regrown << " lapsed_round=" << lapsedRound << '\n';
}

// Dispatches reach Bound buffers through the table of their addresses the
// backend writes at encode time (AddressTable, CommandGraph::addresses): a
// dispatch writes through a table of views what the next ones read back
// through it. Each encoder makes a table's buffers resident once per usage,
// for writing where the dispatch writes, again in the encoder after an
// event step, and no residency set is attached to the command queue. A
// buffer released and restored between commands is reached at its new memory
// by the same table; a table that reaches released memory, lists no buffer
// or more than setBytes passes, or takes another binding's entry is refused.
void addressTables(const std::string &metallibPath) {
    QueueSets sets;
    EncoderUses recorded;
    MetalBackend backend(metallibPath);
    constexpr uint32_t kBuffers = 4, kWords = 4096;
    constexpr uint64_t kBytes = uint64_t{kWords} * sizeof(uint32_t), kOffset = 256;
    std::vector<MetalBuffer> buffers;
    auto table = std::make_shared<std::vector<MetalBuffer>>();
    for (uint32_t index = 0; index < kBuffers; ++index) {
        buffers.push_back(sharedBuffer(backend, kBytes + kOffset));
        table->push_back(backend.view(buffers.back(), index % 2 ? kOffset : 0, kBytes));
    }
    MetalBuffer mismatches = sharedBuffer(backend, sizeof(uint32_t));
    struct TableParams {
        uint32_t words;
        uint32_t seed;
    };
    const auto commandOf = [&](CommandGraph &graph, uint32_t seed) {
        const TableParams params{kWords, seed};
        graph.add("address_table_write_u32", {}, params, {kWords / 256, kBuffers, 1}, {256, 1, 1});
        graph.addresses(table, true);
        for (int checks = 0; checks < 2; ++checks) {
            graph.add("address_table_check_u32", {mismatches}, params, {kWords / 256, kBuffers, 1}, {256, 1, 1});
            graph.addresses(table);
        }
    };
    // Runs the command of round `round`, with an event step before the last
    // check when `split`, and checks what it wrote and read.
    const auto run = [&](uint32_t round, bool split) {
        const uint32_t seed = 0x9e3779b9u * (round + 1);
        *static_cast<uint32_t *>(mismatches.contents()) = 0;
        recorded.uses.clear();
        CommandGraph graph;
        commandOf(graph, seed);
        const EventStep step{2, backend.newSharedEvent(), 1, EventStep::Kind::Signal};
        (void)backend.submitCommandAsync(Command{graph.dispatches(), split ? std::span(&step, 1)
                                                                           : std::span<const EventStep>()})
            .wait();
        require(*static_cast<uint32_t *>(mismatches.contents()) == 0,
                "round " + std::to_string(round) + " read other data through its table than it wrote");
        for (uint32_t index = 0; index < kBuffers; ++index) {
            const auto *contents = static_cast<const uint32_t *>((*table)[index].contents());
            for (uint32_t word = 0; word < kWords; ++word)
                if (contents[word] != (seed ^ (index * 131071u + word)))
                    fail("round " + std::to_string(round) + ": the CPU read other data than the kernels wrote");
        }
        const MTLResourceUsage read = MTLResourceUsageRead, write = MTLResourceUsageRead | MTLResourceUsageWrite;
        const std::vector<MTLResourceUsage> usages =
            split ? std::vector{write, read, read} : std::vector{write, read};
        require(recorded.uses.size() == usages.size(), "round " + std::to_string(round) +
                    ": its encoders did not make the table resident once per usage each");
        for (size_t use = 0; use < usages.size(); ++use)
            require(recorded.uses[use].count == kBuffers && recorded.uses[use].usage == usages[use],
                    "round " + std::to_string(round) + ": an encoder made other buffers resident, or for "
                    "another use, than its table's");
    };
    {
        CommandGraph graph;
        commandOf(graph, 0);
        require(graph.dispatches()[0].addresses.index == 1 && graph.dispatches()[1].addresses.index == 2 &&
                    graph.dispatches()[0].addresses.writes && !graph.dispatches()[1].addresses.writes,
                "a table does not follow its dispatch's parameters");
        // What a dispatch binds beside its parameters takes the entries after
        // them in turn, a struct's copy or a buffer, and its table the next.
        graph.add("address_table_write_u32", {}, TableParams{kWords, 0}, {1, 1, 1}, {256, 1, 1});
        graph.alsoBind(TableParams{7, 9});
        graph.alsoBind(mismatches);
        graph.addresses(table);
        const ComputeDispatch &bound = graph.dispatches().back();
        require(bound.bytes.size() == 2 && bound.bytes.isInline() && bound.bytes[0].index == 0 &&
                    bound.bytes[1].index == 1 && bound.bytes[1].sizeBytes == sizeof(TableParams) &&
                    static_cast<const TableParams *>(bound.bytes[1].data)->seed == 9 && bound.buffers.size() == 1 &&
                    bound.buffers[0].index == 2 && bound.buffers[0].buffer.sameView(mismatches) &&
                    bound.addresses.index == 3,
                "a dispatch's other bindings do not follow its parameters");
    }
    run(0, false);
    run(1, true);
    require(sets.added.empty(),
            "a residency set was attached to the command queue");
    backend.releaseMemory(buffers[1]);
    {
        CommandGraph graph;
        commandOf(graph, 0);
        rejects([&] { (void)backend.submitCommandAsync(graph.dispatches()); }, "reaches released memory at address 1",
                "a table that reaches released memory was accepted");
    }
    backend.restoreMemory(buffers[1]);
    run(2, false);
    CommandGraph empty;
    rejects([&] { empty.addresses(table); }, "needs a dispatch", "a table without a dispatch was accepted");
    rejects([&] { empty.alsoBind(mismatches); }, "needs a dispatch", "a binding without a dispatch was accepted");
    const TableParams params{kWords, 0};
    empty.add("address_table_write_u32", {}, params, {1, 1, 1}, {256, 1, 1});
    rejects([&] { empty.addresses(std::make_shared<std::vector<MetalBuffer>>()); }, "needs a buffer",
            "a table of no buffer was accepted");
    ComputeDispatch dispatch = empty.dispatches()[0];
    dispatch.addresses = {1, std::make_shared<std::vector<MetalBuffer>>(513, (*table)[0])};
    rejects([&] { (void)backend.submit(dispatch); }, "a table holds 1 to 512",
            "a table of more addresses than setBytes passes was accepted");
    dispatch.addresses = {0, table};
    rejects([&] { (void)backend.submit(dispatch); }, "duplicate compute binding index",
            "a table on its dispatch's parameters' entry was accepted");
    std::cout << "PASS address tables\n";
}

// A kernel may follow an address to the entries of the table it names
// (setTableReach), so what an encoder makes resident brings what it reaches:
// a bound table brings what its bytes reach and in turn what the bytes they
// name reach, and a table listed in an AddressTable what the listed bytes
// reach, each buffer once, also when a table reaches itself, as a test
// fixture's tables lie in the memory they reach.
void tablesBringWhatTheyReach(const std::string &metallibPath) {
    EncoderUses recorded;
    MetalBackend backend(metallibPath);
    constexpr uint32_t kWords = 256;
    constexpr uint64_t kBytes = uint64_t{kWords} * sizeof(uint32_t);
    // outer, a Bound table, reaches inner, an Addressed table that reaches leaf.
    MetalBuffer leaf = backend.allocateBuffer(kBytes, BufferStorage::Shared, "leaf", BufferReach::Addressed);
    MetalBuffer inner = backend.allocateBuffer(kBytes, BufferStorage::Shared, "inner", BufferReach::Addressed);
    MetalBuffer outer = backend.allocateBuffer(kBytes, BufferStorage::Shared, "outer");
    *static_cast<uint64_t *>(inner.contents()) = leaf.gpuAddress();
    *static_cast<uint64_t *>(outer.contents()) = inner.gpuAddress();
    const MetalBuffer innerEntry = backend.view(inner, 0, sizeof(uint64_t));
    backend.setTableReach(innerEntry, std::span(&leaf, 1));
    backend.setTableReach(backend.view(outer, 0, sizeof(uint64_t)), std::span(&inner, 1));
    MetalBuffer mismatches = sharedBuffer(backend, sizeof(uint32_t));
    const auto declared = [&](const char *label) {
        size_t count = 0;
        for (const EncoderUses::Use &use : recorded.uses)
            count += std::count(use.labels.begin(), use.labels.end(), std::string(label));
        return count;
    };
    const auto declaredOnce = [&](std::initializer_list<const char *> labels) {
        return std::ranges::all_of(labels, [&](const char *label) { return declared(label) == 1; });
    };

    // The kernel reads inner through outer's entry.
    const uint32_t words = kWords, seed = 0;
    recorded.uses.clear();
    (void)backend.submit({"addressed_check_u32", {{0, outer}, {3, mismatches}},
                          {{1, &words, sizeof(words)}, {2, &seed, sizeof(seed)}}, {1, 1, 1}, {kWords, 1, 1}});
    require(declaredOnce({"inner", "leaf"}),
            "an encoder binding a table did not make the table it reaches and what that reaches resident once");

    // The kernel reads outer through the address table.
    struct TableParams {
        uint32_t words;
        uint32_t seed;
    };
    CommandGraph graph;
    graph.add("address_table_check_u32", {mismatches}, TableParams{kWords, 0}, {1, 1, 1}, {kWords, 1, 1});
    graph.addresses(std::make_shared<std::vector<MetalBuffer>>(1, outer));
    recorded.uses.clear();
    (void)backend.submitCommandAsync(graph.dispatches()).wait();
    require(declaredOnce({"outer", "inner", "leaf"}),
            "an encoder listing a table in an address table did not make what it reaches resident once");
    // Listed bytes of outer past its entry reach nothing, as bound ones.
    CommandGraph past;
    past.add("address_table_check_u32", {mismatches}, TableParams{0, 0}, {1, 1, 1}, {1, 1, 1});
    past.addresses(std::make_shared<std::vector<MetalBuffer>>(
        1, backend.view(outer, sizeof(uint64_t), sizeof(uint64_t))));
    recorded.uses.clear();
    (void)backend.submitCommandAsync(past.dispatches()).wait();
    require(declared("outer") == 1 && declared("inner") == 0 && declared("leaf") == 0,
            "listed bytes of a table that hold none of its entries made what it reaches resident");

    const std::array<MetalBuffer, 2> itself{leaf, inner};
    backend.setTableReach(innerEntry, itself);
    recorded.uses.clear();
    (void)backend.submitCommandAsync(graph.dispatches()).wait();
    require(declaredOnce({"outer", "inner", "leaf"}),
            "an encoder did not make what a table reaching itself reaches resident once");

    // Reached bytes of inner past its entry reach nothing in turn: each hop
    // brings what its bytes reach, as the first does.
    const MetalBuffer innerPast = backend.view(inner, sizeof(uint64_t), sizeof(uint64_t));
    backend.setTableReach(backend.view(outer, 0, sizeof(uint64_t)), std::span(&innerPast, 1));
    recorded.uses.clear();
    (void)backend.submitCommandAsync(graph.dispatches()).wait();
    require(declared("outer") == 1 && declared("inner") == 1 && declared("leaf") == 0,
            "reached bytes of a table that hold none of its entries made what it reaches resident");
    std::cout << "PASS tables bring what they reach\n";
}

// An encoder declares each buffer once per usage, however many of its
// dispatches list it or tables reach it: x listed by two tables, y listed
// for writing and then for reading by one, l listed for writing and reached
// by a bound table, and r, a table that reaches rleaf, listed first for
// writing and then for reading.
void encodersDeclareEachUseOnce(const std::string &metallibPath) {
    EncoderUses recorded;
    MetalBackend backend(metallibPath);
    constexpr uint64_t kBytes = 256;
    const auto buffer = [&](const char *label, BufferReach reach = BufferReach::Bound) {
        return backend.allocateBuffer(kBytes, BufferStorage::Shared, label, reach);
    };
    const MetalBuffer x = buffer("x"), y = buffer("y"), l = buffer("l", BufferReach::Addressed);
    const MetalBuffer t = buffer("t"), r = buffer("r"), rleaf = buffer("rleaf", BufferReach::Addressed);
    *static_cast<uint64_t *>(t.contents()) = l.gpuAddress();
    backend.setTableReach(backend.view(t, 0, sizeof(uint64_t)), std::span(&l, 1));
    *static_cast<uint64_t *>(r.contents()) = rleaf.gpuAddress();
    backend.setTableReach(backend.view(r, 0, sizeof(uint64_t)), std::span(&rleaf, 1));
    MetalBuffer mismatches = sharedBuffer(backend, sizeof(uint32_t));
    const auto list = [](const MetalBuffer &buffer) { return std::make_shared<std::vector<MetalBuffer>>(1, buffer); };

    // Kernels that touch no word: the test is what the encoder declares.
    struct TableParams {
        uint32_t words;
        uint32_t seed;
    };
    const TableParams none{0, 0};
    const uint32_t words = 0, seed = 0;
    CommandGraph graph;
    const auto read = [&](std::shared_ptr<std::vector<MetalBuffer>> table) {
        graph.add("address_table_check_u32", {mismatches}, none, {1, 1, 1}, {1, 1, 1});
        graph.addresses(std::move(table));
    };
    const auto write = [&](std::shared_ptr<std::vector<MetalBuffer>> table) {
        graph.add("address_table_write_u32", {}, none, {1, 1, 1}, {1, 1, 1});
        graph.addresses(std::move(table), true);
    };
    read(list(x));
    read(list(x));
    const auto ys = list(y);
    write(ys);
    read(ys);
    write(list(l));
    const auto rs = list(r);
    write(rs);
    read(rs);
    // t, bound after l is listed, reaches l.
    std::vector<ComputeDispatch> dispatches(graph.dispatches().begin(), graph.dispatches().end());
    dispatches.insert(dispatches.begin() + 5,
                      {"addressed_check_u32", {{0, t}, {3, mismatches}},
                       {{1, &words, sizeof(words)}, {2, &seed, sizeof(seed)}}, {1, 1, 1}, {1, 1, 1}});

    recorded.uses.clear();
    (void)backend.submitCommandAsync(dispatches).wait();
    // How many times the encoder declared each buffer for reading ("r") and
    // for writing ("w").
    using Uses = std::map<std::string, int>;
    Uses declared;
    for (const EncoderUses::Use &use : recorded.uses)
        for (const std::string &label : use.labels)
            ++declared[label + (use.usage & MTLResourceUsageWrite ? ":w" : ":r")];
    const Uses expected{{"x:r", 1}, {"y:w", 1}, {"y:r", 1}, {"l:w", 1}, {"r:w", 1}, {"r:r", 1}, {"rleaf:w", 1}};
    const auto describe = [](const Uses &uses) {
        std::string text;
        for (const auto &[use, count] : uses) text += " " + use + "=" + std::to_string(count);
        return text;
    };
    require(declared == expected, "the encoder declared" + describe(declared) + " instead of" + describe(expected));
    std::cout << "PASS encoders declare each use once\n";
}

// Bindings of consecutive entries reach Metal as one run, each buffer at its
// own offset, in whatever order the dispatch lists them.
void bindingRunsKeepOffsets(MetalBackend &backend) {
    constexpr uint32_t kWords = 8, count = 4;
    MetalBuffer source = sharedBuffer(backend, kWords * sizeof(uint32_t));
    MetalBuffer destination = sharedBuffer(backend, kWords * sizeof(uint32_t));
    auto *in = static_cast<uint32_t *>(source.contents());
    auto *out = static_cast<uint32_t *>(destination.contents());
    for (uint32_t word = 0; word < kWords; ++word) {
        in[word] = 100 + word;
        out[word] = 0;
    }
    const ComputeDispatch dispatch{"test_copy_u32",
        {{1, backend.view(destination, 4 * sizeof(uint32_t), 4 * sizeof(uint32_t))},
         {0, backend.view(source, 2 * sizeof(uint32_t), 4 * sizeof(uint32_t))}},
        {{2, &count, sizeof(count)}}, {1, 1, 1}, {count, 1, 1}};
    (void)backend.submit(dispatch);
    for (uint32_t word = 0; word < kWords; ++word) {
        require(out[word] == (word < 4 ? 0 : 98 + word),
                "a run of bindings lost a buffer's entry or offset");
    }
}

// An indirect dispatch runs the grid that an earlier dispatch of its command
// wrote, at the grid's offset into a view; a grid unaligned in its allocation
// or past its buffer is refused.
void indirectGridsRunTheWrittenGrid(MetalBackend &backend) {
    constexpr uint32_t kWords = 8, gridWords = 3, increment = 1;
    MetalBuffer grid = sharedBuffer(backend, 8 * sizeof(uint32_t));
    MetalBuffer written = sharedBuffer(backend, gridWords * sizeof(uint32_t));
    MetalBuffer values = sharedBuffer(backend, kWords * sizeof(uint32_t));
    auto *source = static_cast<uint32_t *>(written.contents());
    source[0] = 3;
    source[1] = source[2] = 1;
    std::fill_n(static_cast<uint32_t *>(grid.contents()), 8, 0u);
    std::fill_n(static_cast<uint32_t *>(values.contents()), kWords, 0u);
    // The grid {3, 1, 1} lands at byte 8 of the view from byte 4.
    const MetalBuffer view = backend.view(grid, 4, 7 * sizeof(uint32_t));
    const ComputeDispatch write{"test_copy_u32",
        {{0, written}, {1, backend.view(grid, 12, gridWords * sizeof(uint32_t))}},
        {{2, &gridWords, sizeof(gridWords)}}, {1, 1, 1}, {gridWords, 1, 1}};
    ComputeDispatch add{"test_add_u32", {{0, values}},
        {{1, &kWords, sizeof(kWords)}, {2, &increment, sizeof(increment)}},
        {kWords, 1, 1}, {1, 1, 1}, {view, 8}};
    const std::array<ComputeDispatch, 2> command{write, add};
    (void)backend.submitCommandAsync(command).wait();
    const auto *out = static_cast<const uint32_t *>(values.contents());
    for (uint32_t word = 0; word < kWords; ++word) {
        require(out[word] == (word < 3 ? increment : 0),
                "an indirect dispatch ran another grid than the one written");
    }
    // Byte 8 of a view from byte 2 lies at byte 10 of the buffer.
    const MetalBuffer unaligned = backend.view(grid, 2, 6 * sizeof(uint32_t));
    for (const IndirectGrid &outside : {IndirectGrid{view, 6},
                                        IndirectGrid{view, 20},
                                        IndirectGrid{unaligned, 8}}) {
        add.indirectThreadgroups = outside;
        rejects([&] { (void)backend.submit(add); }, "reads its grid outside",
                "an unaligned or out-of-range grid was accepted");
    }
}

// Released memory leaves the residency set and the accounting while the
// buffer's views stay handles that no command may bind; a restore gives the
// buffer memory again, which commands use as before. Only whole buffers with
// no command in flight are released, each once until restored.
void releasedMemory(const std::string &metallibPath) {
    ResidencyCalls calls;
    MetalBackend backend(metallibPath);
    const uint64_t page = static_cast<uint64_t>(getpagesize());
    const uint64_t before = backend.memoryStats().allocatedBytes;
    MetalBuffer buffer = sharedBuffer(backend, page);
    const MetalBuffer view = backend.view(buffer, 0, sizeof(uint32_t));
    const uint64_t bytes = backend.memoryStats().allocatedBytes - before;
    const uint32_t count = 1, increment = 7;
    const ComputeDispatch dispatch{"test_add_u32", {{0, view}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    {
        auto ticket = backend.submitCommandAsync({&dispatch, 1});
        rejects([&] { backend.releaseMemory(buffer); }, "command is in flight",
                "memory was released under a command in flight");
        (void)ticket.wait();
    }
    rejects([&] { backend.releaseMemory(view); }, "base buffer", "a view's memory was released");
    rejects([&] { backend.restoreMemory(buffer); }, "not released", "allocated memory was restored");
    const unsigned removals = calls.removals;
    backend.releaseMemory(buffer);
    require(!buffer.contents() && !view.contents() &&
                backend.memoryStats().allocatedBytes == before && calls.removals == removals + 1,
            "released memory kept its contents, its accounting or its residency");
    rejects([&] { backend.releaseMemory(buffer); }, "already released", "memory was released twice");
    rejects([&] { (void)backend.submit(dispatch); }, "binds released memory",
            "a command bound released memory");
    backend.restoreMemory(buffer);
    require(view.contents() && view.sizeBytes() == sizeof(uint32_t) &&
                backend.memoryStats().allocatedBytes == before + bytes,
            "restored memory lacks its contents or its accounting");
    *static_cast<uint32_t *>(view.contents()) = 0;
    (void)backend.submit(dispatch);
    require(*static_cast<uint32_t *>(view.contents()) == increment,
            "a command on restored memory produced the wrong result");
    buffer = {};
    std::cout << "PASS released memory\n";
}

// A reserved buffer starts as a released one is left: no accounting and no
// contents, its views handles no command may bind, and nothing to release;
// a restore gives it memory, which commands use as an allocated buffer's,
// and a release takes it back out of the residency set and the accounting.
void reservedMemory(const std::string &metallibPath) {
    ResidencyCalls calls;
    MetalBackend backend(metallibPath);
    const uint64_t page = static_cast<uint64_t>(getpagesize());
    const uint64_t before = backend.memoryStats().allocatedBytes;
    MetalBuffer buffer = backend.reserveBuffer(page, BufferStorage::Shared, "reserved page");
    const MetalBuffer view = backend.view(buffer, 0, sizeof(uint32_t));
    require(!buffer.contents() && !view.contents() && buffer.sizeBytes() == page && !buffer.allocatedBytes() &&
                backend.memoryStats().allocatedBytes == before,
            "a reserved buffer holds memory, contents or accounting");
    const uint32_t count = 1, increment = 7;
    const ComputeDispatch dispatch{"test_add_u32", {{0, view}},
        {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
        {1, 1, 1}, {1, 1, 1}};
    rejects([&] { (void)backend.submit(dispatch); }, "binds released memory",
            "a command bound a reserved buffer");
    rejects([&] { backend.releaseMemory(buffer); }, "already released", "a reserved buffer's memory was released");
    backend.restoreMemory(buffer);
    require(view.contents() && buffer.allocatedBytes() >= page &&
                backend.memoryStats().allocatedBytes == before + buffer.allocatedBytes(),
            "a restored reserved buffer lacks its contents or its accounting");
    *static_cast<uint32_t *>(view.contents()) = 0;
    (void)backend.submit(dispatch);
    require(*static_cast<uint32_t *>(view.contents()) == increment,
            "a command on a restored reserved buffer produced the wrong result");
    const unsigned removals = calls.removals;
    backend.releaseMemory(buffer);
    require(!view.contents() && backend.memoryStats().allocatedBytes == before && calls.removals == removals + 1,
            "a restored reserved buffer's release kept its accounting or its residency");
    buffer = {};
    std::cout << "PASS reserved memory\n";
}

// Memory another agent shares, such as the Neural Engine's surfaces, wrapped
// without a copy: kernels and the CPU see the same bytes, the accounting
// counts them, and only their owner frees them.
void wrappedMemory(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    const uint64_t page = static_cast<uint64_t>(getpagesize());
    void *memory = nullptr;
    require(posix_memalign(&memory, page, page) == 0, "could not allocate a page");
    std::shared_ptr<void> owner(memory, std::free);
    const uint64_t before = backend.memoryStats().allocatedBytes;
    MetalBuffer buffer = backend.wrapSharedMemory(memory, page, owner, "wrapped page");
    require(buffer.contents() == memory && buffer.allocatedBytes() == page &&
                backend.memoryStats().allocatedBytes == before + page,
            "a wrapped page is not the memory it wraps or is not counted");
    *static_cast<uint32_t *>(memory) = 5;
    const uint32_t count = 1, increment = 7;
    (void)backend.submit({"test_add_u32", {{0, backend.view(buffer, 0, sizeof(uint32_t))}},
                          {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
                          {1, 1, 1}, {1, 1, 1}});
    require(*static_cast<uint32_t *>(memory) == 12, "a kernel did not write the wrapped page");
    rejects([&] { backend.releaseMemory(buffer); }, "owner's to release",
            "wrapped memory was released");
    rejects([&] {
                (void)backend.wrapSharedMemory(static_cast<uint8_t *>(memory) + 64, page,
                                               owner, "");
            },
            "whole pages", "misaligned memory was wrapped");
    std::cout << "PASS wrapped memory\n";
}

// A capped backend (BackendInstrumentation::capAllocations) refuses an
// allocation, a restore or a wrap that would take what its buffers hold past
// the cap, before it allocates and with its accounting as it was, and takes
// one that fits; a released buffer's bytes no longer count, a buffer Metal
// rounds past the cap does not count, and zero lifts the cap.
void allocationCap(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    const uint64_t page = static_cast<uint64_t>(getpagesize());
    const uint64_t before = backend.memoryStats().allocatedBytes;
    MetalBuffer first = sharedBuffer(backend, page);
    const uint64_t held = backend.memoryStats().allocatedBytes, unit = held - before;
    require(unit >= page, "a page's buffer holds less than a page");
    // Room for one more page's buffer.
    BackendInstrumentation::capAllocations(backend, held + unit);
    rejects([&] { (void)sharedBuffer(backend, unit + page); }, "allocation cap",
            "an allocation past the cap was made");
    MetalBuffer reserved = backend.reserveBuffer(unit + page, BufferStorage::Shared, "capped pages");
    rejects([&] { backend.restoreMemory(reserved); }, "allocation cap", "a restore past the cap was made");
    void *memory = nullptr;
    require(posix_memalign(&memory, page, unit + page) == 0, "could not allocate the wrapped pages");
    std::shared_ptr<void> owner(memory, std::free);
    rejects([&] { (void)backend.wrapSharedMemory(memory, unit + page, owner, ""); }, "allocation cap",
            "a wrap past the cap was made");
    require(backend.memoryStats().allocatedBytes == held && !reserved.contents(),
            "a refused allocation changed the accounting");
    MetalBuffer second = sharedBuffer(backend, page);
    require(backend.memoryStats().allocatedBytes == held + unit, "an allocation within the cap was refused");
    backend.releaseMemory(first);
    backend.releaseMemory(second);
    // The cap's room is two pages' buffers, the reserved buffer's pages once
    // the released buffers no longer count.
    backend.restoreMemory(reserved);
    require(reserved.contents() && backend.memoryStats().allocatedBytes == before + reserved.allocatedBytes(),
            "a restore within the cap, the released buffers not counted, was refused");
    // A length that fits the room but whose buffer Metal rounds past it
    // (allocatedSize, which the accounting charges): refused with the
    // accounting as it was, or taken within the cap.
    const uint64_t boundary = backend.memoryStats().allocatedBytes;
    BackendInstrumentation::capAllocations(backend, boundary + page + 1);
    try {
        const MetalBuffer rounded = sharedBuffer(backend, page + 1);
        require(backend.memoryStats().allocatedBytes <= boundary + page + 1,
                "an allocation within the cap by its length took the accounting past the cap");
    } catch (const MetalAllocationError &error) {
        require(std::string(error.what()).find("allocation cap") != std::string::npos &&
                    backend.memoryStats().allocatedBytes == boundary,
                "a refused rounded allocation changed the accounting");
    }
    BackendInstrumentation::capAllocations(backend, 0);
    const MetalBuffer uncapped = sharedBuffer(backend, unit + page);
    require(uncapped.contents() != nullptr, "a lifted cap still refused an allocation");
    std::cout << "PASS allocation cap\n";
}

// A buffer freed by destruction, which samples nothing, leaves the device
// count status reads at once, as it leaves Metal's; a sample still reports
// Metal's count, and the device peak keeps the buffer.
void destroyedBufferLeavesTheDeviceCount(const std::string &metallibPath) {
    constexpr uint64_t kBytes = 64ull << 20;
    MetalBackend backend(metallibPath);
    const uint64_t before = backend.refreshMemoryStats().allocatedBytes;
    MetalBuffer buffer = sharedBuffer(backend, kBytes);
    const auto held = backend.memoryStats();
    require(held.allocatedBytes >= before + kBytes &&
                held.deviceCurrentAllocatedBytes >= held.allocatedBytes,
            "an allocated buffer is missing from the backend's or the device's count");
    buffer = {};
    const auto freed = backend.memoryStats();
    require(freed.allocatedBytes == before &&
                std::max(freed.allocatedBytes, freed.deviceCurrentAllocatedBytes) + kBytes / 2 <
                    held.deviceCurrentAllocatedBytes,
            "a buffer freed by destruction stayed in the device count until the next sample");
    const auto sampled = backend.refreshMemoryStats();
    require(sampled.deviceCurrentAllocatedBytes >= sampled.allocatedBytes &&
                sampled.devicePeakAllocatedBytes >= held.deviceCurrentAllocatedBytes,
            "a sample lost Metal's count, or the device peak lost the freed buffer");
    std::cout << "PASS a destroyed buffer leaves the device count\n";
}

// notify() calls back once, when the event reaches its value, and promptly
// for a value already reached, never on the thread that asked; a signal below
// the event's value leaves it as it is.
void sharedEventNotifies(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    const SharedEvent event = backend.newSharedEvent();
    id<MTLSharedEvent> native = (__bridge id<MTLSharedEvent>)event.nativeHandle();
    const std::thread::id caller = std::this_thread::get_id();
    std::atomic<unsigned> calls{0};
    std::atomic<bool> onCaller{false};
    event.notify(3, [&] {
        if (std::this_thread::get_id() == caller) onCaller = true;
        ++calls;
    });
    event.signal(2);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    require(calls == 0, "notify called back before the event reached its value");
    event.signal(3);
    require(waitFor([&] { return calls != 0; }, std::chrono::seconds(5)),
            "notify did not call back when the event reached its value");
    event.signal(4);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    require(calls == 1 && !onCaller,
            "notify called back more than once or on the thread that asked");
    event.signal(1);
    require(native.signaledValue == 4, "a signal below the event's value lowered it");
    std::promise<std::thread::id> reached;
    auto called = reached.get_future();
    event.notify(2, [&] { reached.set_value(std::this_thread::get_id()); });
    require(called.wait_for(std::chrono::seconds(1)) == std::future_status::ready,
            "notify of a value already reached did not call back promptly");
    require(called.get() != caller, "notify called back on the thread that asked");
    rejects([] { SharedEvent{}.notify(1, [] {}); }, "empty shared event",
            "an empty shared event accepted a notification");
    std::cout << "PASS shared event notifies\n";
}

// Event steps order a command against another agent, the CPU here: the work
// before a signal completes before the event rises, and the work after a wait
// runs only once the agent raises the event to its value.
void eventSteps(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const SharedEvent event = backend.newSharedEvent();
    id<MTLSharedEvent> native = (__bridge id<MTLSharedEvent>)event.nativeHandle();
    const uint32_t count = 1, one = 1, ten = 10;
    const std::vector<ComputeDispatch> dispatches{addition(buffer, count, one),
                                                  addition(buffer, count, ten)};
    const std::vector<EventStep> events{{1, event, 1, EventStep::Kind::Signal},
                                        {1, event, 2, EventStep::Kind::Wait}};
    CommandTicket ticket = backend.submitCommandAsync(Command{dispatches, events});
    require(waitFor([&] { return native.signaledValue >= 1; }, std::chrono::seconds(10)) &&
                native.signaledValue == 1 && *value == 1,
            "the event rose before the work ahead of its signal, or never");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    require(*value == 1, "the work after a wait ran before the event reached it");
    event.signal(2);
    (void)ticket.wait();
    require(*value == 11, "the work after a wait did not run once the event reached it");
    std::cout << "PASS event steps\n";
}

// Submission refuses event steps it cannot encode before it submits anything:
// a step without an event or a value, one not a host step that would keep the
// GPU awake, out of dispatch order or past the dispatches, and a command of
// more signals (one command buffer each) or host steps (one each, two when
// awake) than its queue holds command buffers for besides its last. The backend stays healthy, and a command of the most
// signals it takes runs.
void malformedEventStepsRefused(const std::string &metallibPath) {
    using enum EventStep::Kind;
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches(2, addition(buffer, count, one));
    const SharedEvent event = backend.newSharedEvent();
    const auto submit = [&](const std::vector<EventStep> &events) {
        return backend.submitCommandAsync(Command{dispatches, events}).wait();
    };
    rejects([&] { (void)submit({{1, SharedEvent{}, 1, Signal}}); }, "needs an event",
            "an event step without an event was submitted");
    rejects([&] { (void)submit({{1, event, 0, Wait}}); }, "nonzero value",
            "an event step of value 0 was submitted");
    rejects([&] { (void)submit({{1, event, 1, Signal, {}, {}, HostStepGpu::Awake}}); },
            "only a host step keeps the GPU awake", "a signal that keeps the GPU awake was submitted");
    rejects([&] { (void)submit({{2, event, 1, Signal}, {1, event, 2, Wait}}); },
            "out of dispatch order", "event steps out of dispatch order were submitted");
    rejects([&] { (void)submit({{3, event, 1, Signal}}); },
            "more dispatches than its command has",
            "an event step past the command's dispatches was submitted");
    std::vector<EventStep> signals;
    for (uint64_t signal = 1; signal <= 512; ++signal)
        signals.push_back({2, event, signal, Signal});
    rejects([&] { (void)submit(signals); }, "more command buffers than its queue holds",
            "a command of 512 signals was submitted");
    // A host step takes a command buffer, and one more when it keeps the GPU
    // awake.
    const std::vector<EventStep> hostSteps(512, EventStep{2, {}, 0, Host, [] {}});
    rejects([&] { (void)submit(hostSteps); }, "more command buffers than its queue holds",
            "a command of 512 host steps was submitted");
    const std::vector<EventStep> awakeSteps(256, EventStep{2, {}, 0, Host, [] {}, {}, HostStepGpu::Awake});
    rejects([&] { (void)submit(awakeSteps); }, "more command buffers than its queue holds",
            "a command of 256 awake host steps was submitted");
    // Beside dispatches and the buffers the work writes: a host step's alone,
    // within the command, no event step among them and no empty buffer; their
    // buffer counts.
    EventStep besideSignal{1, event, 1, Signal};
    besideSignal.beside = 1;
    rejects([&] { (void)submit({besideSignal}); }, "only a host step has beside dispatches",
            "a signal with beside dispatches was submitted");
    EventStep writingSignal{1, event, 1, Signal};
    writingSignal.writes = {buffer};
    rejects([&] { (void)submit({writingSignal}); }, "only a host step has beside dispatches and writes buffers",
            "a signal that writes a buffer was submitted");
    EventStep writesNothing{1, {}, 0, Host, [] {}};
    writesNothing.writes = {MetalBuffer{}};
    rejects([&] { (void)submit({writesNothing}); }, "writes an empty buffer",
            "a host step that writes an empty buffer was submitted");
    EventStep beside{1, {}, 0, Host, [] {}};
    beside.beside = 2;
    rejects([&] { (void)submit({beside}); }, "more dispatches than its command has",
            "beside dispatches past the command's were submitted");
    beside.beside = 1;
    rejects([&] { (void)submit({beside, {1, event, 1, Signal}}); }, "among a host step's beside dispatches",
            "an event step among beside dispatches was submitted");
    // 511 host steps take 512 command buffers; beside dispatches one more.
    std::vector<EventStep> besideSteps(511, EventStep{2, {}, 0, Host, [] {}});
    besideSteps.front() = beside;
    rejects([&] { (void)submit(besideSteps); }, "more command buffers than its queue holds",
            "a command of 511 host steps, one with beside dispatches, was submitted");
    require(backend.healthy() && BackendInstrumentation::submittedCommands(backend) == 0,
            "a refused event step marked the backend unhealthy or submitted work");
    // 511 signals take 512 command buffers, as many as the queue holds.
    signals.pop_back();
    auto submitted = std::async(std::launch::async, [&] { return submit(signals); });
    require(submitted.wait_for(std::chrono::seconds(30)) == std::future_status::ready,
            "a command of as many command buffers as its queue holds did not finish");
    (void)submitted.get();
    id<MTLSharedEvent> native = (__bridge id<MTLSharedEvent>)event.nativeHandle();
    require(*value == 2 && native.signaledValue == 511,
            "a command of 511 signals did not run");
    std::cout << "PASS malformed event steps are refused\n";
}

// A command of 100 signal and wait pairs, more command buffers than a queue
// holds by default, runs in order against an agent that answers each signal:
// a signal follows the work before it, and the work after its wait waits for
// the answer.
void eventPairsRunInOrder(const std::string &metallibPath) {
    constexpr uint64_t kPairs = 100;
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches(kPairs + 1, addition(buffer, count, one));
    const SharedEvent event = backend.newSharedEvent();
    std::vector<EventStep> events;
    for (uint64_t pair = 0; pair < kPairs; ++pair) {
        events.push_back({pair + 1, event, 2 * pair + 1, EventStep::Kind::Signal});
        events.push_back({pair + 1, event, 2 * pair + 2, EventStep::Kind::Wait});
    }
    // Answers signal 2p + 1, which follows p + 1 additions, with 2p + 2.
    std::atomic<uint64_t> answered{0}, disordered{0};
    std::thread agent([&] {
        for (uint64_t pair = 0; pair < kPairs; ++pair) {
            auto reached = std::make_shared<std::promise<void>>();
            event.notify(2 * pair + 1, [reached] { reached->set_value(); });
            if (reached->get_future().wait_for(std::chrono::seconds(10)) !=
                std::future_status::ready)
                return;
            if (*value != pair + 1) ++disordered;
            event.signal(2 * pair + 2);
            ++answered;
        }
    });
    auto submitted = std::async(std::launch::async, [&] {
        return backend.submitCommandAsync(Command{dispatches, events}).wait();
    });
    const bool finished =
        submitted.wait_for(std::chrono::seconds(30)) == std::future_status::ready;
    agent.join();
    require(finished, "a command of 101 command buffers did not finish");
    (void)submitted.get();
    require(answered == kPairs && disordered == 0 && *value == kPairs + 1,
            "event pairs ran out of order");
    std::cout << "PASS 100 event pairs run in order\n";
}

id<MTLSharedEvent> faultedEvent = nil;
IMP originalSignalEncoding = nullptr;
IMP originalCommandError = nullptr;

// The command buffer that signals faultedEvent to 1 fails instead: it reports
// a failure once it ends (terminalCommandStatus, failedCommandError) and never
// signals.
void failBeforeSignal(id command, SEL selector, id<MTLSharedEvent> event, uint64_t value) {
    if (event != faultedEvent || value != 1) {
        reinterpret_cast<void (*)(id, SEL, id<MTLSharedEvent>, uint64_t)>(
            originalSignalEncoding)(command, selector, event, value);
        return;
    }
    [command addCompletedHandler:^(id<MTLCommandBuffer> ended) {
        failedCommand.store((__bridge void *)ended);
    }];
}

NSError *failedCommandError(id command, SEL selector) {
    if ((__bridge void *)command == failedCommand.load())
        return [NSError
            errorWithDomain:MTLCommandBufferErrorDomain
                       code:MTLCommandBufferErrorPageFault
                   userInfo:@{NSLocalizedDescriptionKey : @"test fault before a signal"}];
    return reinterpret_cast<NSError *(*)(id, SEL)>(originalCommandError)(command, selector);
}

// A command buffer that fails before its signal, which the GPU then never
// delivers, still lets its command drain: the CPU delivers the signal, the
// agent waiting on it answers, and the command fails at once with that
// buffer's error. Without the signal, the buffer after it would wait until
// Metal fails it, after 5 seconds on macOS 27.0 ("Caused GPU Timeout
// Error"), and the command would fail that late; the watchdog here waits
// longer.
void failedBufferStillSignals(const std::string &metallibPath) {
    MetalBackend backend(metallibPath, kResidencyKeepAliveSeconds, 10.0);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches(2, addition(buffer, count, one));
    const SharedEvent event = backend.newSharedEvent();
    const std::vector<EventStep> events{{1, event, 1, EventStep::Kind::Signal},
                                        {1, event, 2, EventStep::Kind::Wait}};
    event.notify(1, [event] { event.signal(2); });
    faultedEvent = (__bridge id<MTLSharedEvent>)event.nativeHandle();
    id<MTLCommandBuffer> command =
        [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
    std::string error;
    const auto start = std::chrono::steady_clock::now();
    {
        MethodReplacement signal(command, @selector(encodeSignalEvent:value:),
                                 reinterpret_cast<IMP>(failBeforeSignal));
        originalSignalEncoding = signal.original;
        MethodReplacement status(command, @selector(status),
                                 reinterpret_cast<IMP>(terminalCommandStatus));
        originalCommandStatus = status.original;
        MethodReplacement failure(command, @selector(error),
                                  reinterpret_cast<IMP>(failedCommandError));
        originalCommandError = failure.original;
        try {
            (void)backend.submitCommandAsync(Command{dispatches, events}).wait();
        } catch (const MetalBackendError &caught) {
            error = caught.what();
        }
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    failedCommand.store(nullptr);
    faultedEvent = nil;
    require(error.find("Metal command 1 failed: test fault before a signal") !=
                std::string::npos,
            "a command did not fail with its failed buffer's error: " + error);
    const double seconds = std::chrono::duration<double>(elapsed).count();
    require(seconds < 2.0 && *value == 2 && !backend.healthy(),
            "a command did not drain promptly past its failed buffer: " +
                std::to_string(seconds) + " seconds, value " + std::to_string(*value));
    std::cout << "PASS a failed command buffer still delivers its signal\n";
}

// The backend's check that a GPU spin sees the CPU end it, run again while
// it decides nothing (the GPU busy with other work), for up to ten checks;
// nothing then, with a SKIP line naming what `test` could not check.
std::optional<bool> spinCheck(MetalBackend &backend, std::string_view test) {
    for (int check = 0; check < 10; ++check)
        if (const std::optional<bool> spins = BackendInstrumentation::awakeHostStepsSpin(backend)) return spins;
    std::cout << "SKIP " << test << ": the GPU stayed too busy for the spin check to decide\n";
    return std::nullopt;
}

// How long the GPU work after a host step may take to start: the spin's bound
// (60 ms or more) is far above both, and a GPU idle through the step only wakes
// up, at times slowly under the validation layer or other work.
constexpr double kSpinningResumeSeconds = 0.01;
constexpr double kIdleResumeSeconds = 0.05;

// The longest resume of a command's plain and of its awake host steps, and
// whether the GPU spun through the awake ones.
struct HostStepResumes {
    double plain = 0.0, awake = 0.0;
    bool spins = false;
};

// Host steps run between a command's work in order: each sees what the GPU
// wrote before it, and the GPU reads what it wrote after it; a command of
// fifty of them (more command buffers than a queue holds by default) runs
// them in order, keeping the GPU awake or not, and on the backend's runner,
// never on the submitting thread; a GPU spin through an awake step sees the
// CPU end it on this system (host_step.metal).
// Once the command completed, before its wait returns, each step's round trip
// reached its `timed`: its work as long as the step took, and pickup and
// resume within a second. A step without work is refused. Returns the longest
// resumes it saw.
HostStepResumes hostSteps(const std::string &metallibPath) {
    constexpr uint32_t kSteps = 50;
    // How long the step that sleeps works.
    constexpr double kSleepSeconds = 0.002;
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches(kSteps + 1, addition(buffer, count, one));
    const std::thread::id submitter = std::this_thread::get_id();
    const std::optional<bool> spins = spinCheck(backend, "the awake host steps' resume");
    require(spins.value_or(true), "a GPU spin through an awake host step did not see the CPU end it");
    HostStepResumes resumes{.spins = spins.value_or(false)};
    for (const bool awake : {false, true}) {
        const std::string kind = awake ? "awake" : "plain";
        double &longest = awake ? resumes.awake : resumes.plain;
        *value = 0;
        std::vector<uint32_t> seen;
        std::atomic<bool> onSubmitter{false};
        std::vector<EventStep> steps;
        std::mutex timedMutex;
        std::vector<std::pair<uint32_t, HostStepTiming>> timings;
        for (uint32_t step = 0; step < kSteps; ++step)
            steps.push_back({step + 1, {}, 0, EventStep::Kind::Host,
                             [&, step] {
                                 if (std::this_thread::get_id() == submitter) onSubmitter = true;
                                 seen.push_back(uint32_t{*value});
                                 if (step == 1)
                                   std::this_thread::sleep_for(std::chrono::duration<double>(kSleepSeconds));
                                 // The GPU adds one to what the step left.
                                 if (step == kSteps - 1) *value += 1000;
                             },
                             [&, step](const HostStepTiming &timing) {
                                 std::lock_guard lock(timedMutex);
                                 timings.push_back({step, timing});
                             },
                             awake ? HostStepGpu::Awake : HostStepGpu::Idle});
        const Command command{dispatches, steps};
        const auto started = std::chrono::steady_clock::now();
        (void)backend.submitCommandAsync(command).wait();
        const double microseconds =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
        std::cout << "  " << kSteps << " host steps of a " << kind << " command: " << microseconds / kSteps
                  << " us each\n";
        bool ordered = seen.size() == kSteps;
        for (uint32_t step = 0; ordered && step < kSteps; ++step) ordered = seen[step] == step + 1;
        require(ordered && !onSubmitter && *value == kSteps + 1 + 1000,
                "host steps of a " + kind +
                    " command ran out of order, on the submitting thread, or unseen by the GPU");
        std::lock_guard lock(timedMutex);
        std::vector<bool> reported(kSteps);
        double pickup = 0.0, resume = 0.0;
        for (const auto &[step, timing] : timings) {
            require(step < kSteps && !reported[step], "a host step's round trip was reported twice");
            reported[step] = true;
            require(timing.pickupSeconds >= 0.0 && timing.pickupSeconds < 1.0 && timing.resumeSeconds >= 0.0 &&
                        timing.resumeSeconds < 1.0 && timing.workSeconds >= (step == 1 ? kSleepSeconds : 0.0) &&
                        timing.workSeconds < 1.0,
                    "a host step's round trip is implausible: pickup " + std::to_string(timing.pickupSeconds) +
                        " s, work " + std::to_string(timing.workSeconds) + " s, resume " +
                        std::to_string(timing.resumeSeconds) + " s");
            pickup += timing.pickupSeconds;
            resume += timing.resumeSeconds;
            longest = std::max(longest, timing.resumeSeconds);
        }
        require(timings.size() == kSteps, "a host step's round trip was not reported before the command's wait");
        std::cout << "  pickup " << pickup / kSteps * 1e6 << " us, resume " << resume / kSteps * 1e6
                  << " us per step\n";
    }
    rejects([&] {
        const EventStep empty{1, {}, 0, EventStep::Kind::Host, {}};
        (void)backend.submitCommandAsync(Command{dispatches, {&empty, 1}});
    }, "host step needs work", "a host step without work was submitted");
    // Dispatch profiling runs the host steps between the dispatches it
    // replays, and reports no round trip.
    *value = 0;
    std::vector<uint32_t> profiled;
    bool profiledTimed = false;
    const std::vector<EventStep> one_step{{1, {}, 0, EventStep::Kind::Host,
                                           [&] { profiled.push_back(uint32_t{*value}); },
                                           [&](const HostStepTiming &) { profiledTimed = true; }}};
    BackendInstrumentation::setDispatchProfiling(backend, true);
    (void)backend.submitCommandAsync(Command{std::span(dispatches).first(2), one_step}).wait();
    (void)BackendInstrumentation::takeDispatchProfile(backend);
    BackendInstrumentation::setDispatchProfiling(backend, false);
    require(profiled == std::vector<uint32_t>{1} && *value == 2 && !profiledTimed,
            "dispatch profiling did not run a host step between its dispatches, or timed it");
    require(backend.healthy(), "host steps marked the backend unhealthy");
    std::cout << "PASS host steps run in order between a command's work\n";
    return resumes;
}

// The GPU work after a host step starts within kSpinningResumeSeconds of the
// step's end where the GPU spins through an awake step (the spin,
// host_step_wait, ends at the runner's release, not at its bound of 60 ms or
// more), and within kIdleResumeSeconds where it only wakes up.
void hostStepsResumePromptly(const std::string &metallibPath) {
    const HostStepResumes resumes = hostSteps(metallibPath);
    require(resumes.plain < kIdleResumeSeconds,
            "plain host steps' GPU work resumed as late as " + std::to_string(resumes.plain) + " s");
    const double awakeBound = resumes.spins ? kSpinningResumeSeconds : kIdleResumeSeconds;
    require(resumes.awake < awakeBound,
            "awake host steps' GPU work resumed as late as " + std::to_string(resumes.awake) + " s");
}

// The first command of a fresh backend may hold an awake host step: the
// backend builds and checks the spin before it encodes the command, which
// runs the step between its work, and spins through it on this system once
// the check decided. A check the busy GPU kept from deciding ran the step
// without the spin, as designed: its resume is then not the spin's.
// Returns the step's resume where the check decided.
std::optional<double> firstCommandWithAnAwakeHostStep(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches(2, addition(buffer, count, one));
    uint32_t seen = 0;
    HostStepTiming timing;
    const std::vector<EventStep> steps{{1, {}, 0, EventStep::Kind::Host, [&] { seen = *value; },
                                        [&](const HostStepTiming &step) { timing = step; }, HostStepGpu::Awake}};
    (void)backend.submitCommandAsync(Command{dispatches, steps}).wait();
    require(seen == 1 && *value == 2 && backend.healthy(),
            "an awake host step in a fresh backend's first command did not run between its work");
    // What the check made of the first command, before anything checks again.
    const std::optional<bool> spins = BackendInstrumentation::hostStepSpinDecision(backend);
    require(spins.value_or(true), "a GPU spin through an awake host step did not see the CPU end it");
    if (!spins) {
        std::cout << "SKIP a fresh backend's first awake host step: the GPU stayed too busy for the spin check "
                     "to decide\n";
        return std::nullopt;
    }
    std::cout << "PASS a fresh backend's first command runs its awake host step\n";
    return timing.resumeSeconds;
}

// The GPU spins through the awake host step of a fresh backend's first
// command: its work after the step resumes within kIdleResumeSeconds.
void firstCommandSpinsThroughItsAwakeHostStep(const std::string &metallibPath) {
    const std::optional<double> resume = firstCommandWithAnAwakeHostStep(metallibPath);
    require(!resume || *resume < kIdleResumeSeconds,
            "the GPU did not spin through an awake host step of a fresh backend's first command: resume " +
                std::to_string(resume.value_or(0.0)) + " s");
}

id noCommandQueue(id, SEL) { return nil; }
CFTimeInterval startedLate(id, SEL) { return std::numeric_limits<CFTimeInterval>::max(); }
CFTimeInterval startedEarly(id, SEL) { return 0.0; }
CFTimeInterval endedEarly(id, SEL) { return 0.0; }
CFTimeInterval endedLate(id, SEL) { return std::numeric_limits<CFTimeInterval>::max(); }

// The warning of awake host steps that run as plain ones.
constexpr std::string_view kNoSpinWarning = "Metal host steps run without keeping the GPU awake";

// Awake host steps run as plain ones, with one warning, when the backend
// cannot build or check their spin or a spin ran past its release: without
// host-step.metallib beside the backend's library, with one Metal cannot
// load, with one whose host_step_wait runs past its release without seeing
// it (the test library's, metal_backend_test.metal, whose spin ends at once,
// with its times reported across its release), and when Metal creates no
// queue for the check.
// A check whose every spin started after its release, as when the GPU is busy
// with other work, decides nothing and warns of nothing: a later check spins.
void hostStepSpinFallsBack(const std::string &metallibPath) {
    namespace fs = std::filesystem;
    const auto runAwakeSteps = [](MetalBackend &backend) {
        MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
        auto *value = static_cast<volatile uint32_t *>(buffer.contents());
        const uint32_t count = 1, one = 1;
        const std::vector<ComputeDispatch> dispatches(2, addition(buffer, count, one));
        for (int command = 0; command < 2; ++command) {
            *value = 0;
            uint32_t seen = 0;
            const std::vector<EventStep> steps{{1, {}, 0, EventStep::Kind::Host, [&] { seen = *value; }, {}, HostStepGpu::Awake}};
            (void)backend.submitCommandAsync(Command{dispatches, steps}).wait();
            require(seen == 1 && *value == 2, "an awake host step without its spin did not run between its work");
        }
    };
    // `warnings` holds those of a check run before the awake steps.
    const auto fallsBack = [&](MetalBackend &backend, std::string_view cause, std::string warnings = {}) {
        warnings += capturedStderr([&] { runAwakeSteps(backend); });
        const size_t warning = warnings.find(kNoSpinWarning);
        require(warning != std::string::npos && warnings.find(cause) != std::string::npos &&
                    warnings.find(kNoSpinWarning, warning + 1) == std::string::npos,
                "awake host steps without their spin did not warn once of \"" + std::string(cause) + "\": " +
                    warnings);
        require(backend.healthy() && BackendInstrumentation::awakeHostStepsSpin(backend) == false,
                "awake host steps without their spin marked the backend unhealthy or spun");
    };
    TemporaryDirectory directory("splash-host-step");
    const fs::path library = directory.path() / "test.metallib";
    const fs::path spinLibrary = directory.path() / "host-step.metallib";
    fs::copy_file(metallibPath, library);
    {
        MetalBackend backend(library.string());
        fallsBack(backend, spinLibrary.string());
    }
    writeFile(spinLibrary, "not a metallib");
    {
        MetalBackend backend(library.string());
        fallsBack(backend, "unable to load metallib");
    }
    fs::copy_file(library, spinLibrary, fs::copy_options::overwrite_existing);
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    {
        MetalBackend backend(library.string());
        std::string warnings;
        {
            id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
            MethodReplacement early(command, @selector(GPUStartTime), reinterpret_cast<IMP>(startedEarly));
            MethodReplacement late(command, @selector(GPUEndTime), reinterpret_cast<IMP>(endedLate));
            warnings = capturedStderr([&] { (void)BackendInstrumentation::awakeHostStepsSpin(backend); });
        }
        fallsBack(backend, "did not see the CPU's release", warnings);
    }
    {
        MetalBackend backend(metallibPath);
        MethodReplacement noQueue(device, @selector(newCommandQueue), reinterpret_cast<IMP>(noCommandQueue));
        fallsBack(backend, "unable to create Metal command queue");
    }
    MetalBackend backend(metallibPath);
    std::string warnings;
    std::optional<bool> decision;
    {
        id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
        MethodReplacement late(command, @selector(GPUStartTime), reinterpret_cast<IMP>(startedLate));
        warnings = capturedStderr([&] { decision = BackendInstrumentation::awakeHostStepsSpin(backend); });
    }
    require(!decision.has_value(), "a check whose spins all started late decided: " + warnings);
    runAwakeSteps(backend);
    require(warnings.find(kNoSpinWarning) == std::string::npos &&
                spinCheck(backend, "a check after one that decided nothing").value_or(true),
            "a check whose spins all started late warned, or kept a later check from spinning: " + warnings);
    std::cout << "PASS awake host steps run as plain ones without a spin that sees its release\n";
}

// A check whose every spin ended before its release, which only a GPU faster
// than the spins' bounds allow for would show (their end times are reported
// as zero), decides nothing and warns of nothing, like one whose spins all
// started after their release: a later check spins.
void hostStepSpinEndedEarlyDecidesNothing(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    std::optional<bool> decision;
    std::string warnings;
    {
        id<MTLCommandBuffer> command = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
        MethodReplacement ended(command, @selector(GPUEndTime), reinterpret_cast<IMP>(endedEarly));
        warnings = capturedStderr([&] { decision = BackendInstrumentation::awakeHostStepsSpin(backend); });
    }
    require(!decision.has_value(), "a check whose spins all ended before their release decided: " + warnings);
    require(warnings.find(kNoSpinWarning) == std::string::npos &&
                spinCheck(backend, "a check after one that decided nothing").value_or(true),
            "a check whose spins all ended before their release warned, or kept a later check from spinning: " +
                warnings);
    std::cout << "PASS a spin check whose spins all ended before their release decides nothing\n";
}

// Once serving began, each pipeline the backend creates is one a request
// waited for: counted, and logged once with its name and function constants.
// One created before, or cached, is not, but its function at other constants
// is; nor is the awake steps' spin again when a check that decided nothing
// runs once more.
void pipelinesCreatedWhileServingAreCounted(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    const uint32_t count = 1, one = 1;
    ComputeDispatch specialized{"test_add_constant_u32", {{0, buffer}}, {}, {1, 1, 1}, {1, 1, 1}};
    specialized.constants = {3};
    const ComputeDispatch prepared[] = {addition(buffer, count, one), specialized};
    backend.preparePipelines(prepared);
    backend.beginServing();
    for (const ComputeDispatch &dispatch : prepared) (void)backend.submit(dispatch);
    require(backend.pipelinesCreatedWhileServing() == 0, "a pipeline created before serving began was counted");
    const ComputeDispatch copy{"test_copy_u32", {{0, buffer}, {1, sharedBuffer(backend, sizeof(uint32_t))}},
                               {{2, &count, sizeof(count)}}, {1, 1, 1}, {1, 1, 1}};
    specialized.constants = {5};
    const std::string log = capturedStderr([&] {
        (void)backend.submit(copy);
        (void)backend.submit(copy);
        (void)backend.submit(specialized);
    });
    const size_t logged = log.find("Metal created pipeline test_copy_u32 while serving");
    require(backend.pipelinesCreatedWhileServing() == 2 && logged != std::string::npos &&
                log.find("Metal created pipeline test_copy_u32", logged + 1) == std::string::npos &&
                log.find("Metal created pipeline test_add_constant_u32(5) while serving") != std::string::npos,
            "a pipeline created while serving was not counted and logged once: " + log);
    {
        id<MTLCommandBuffer> command = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
        MethodReplacement late(command, @selector(GPUStartTime), reinterpret_cast<IMP>(startedLate));
        (void)capturedStderr([&] { (void)BackendInstrumentation::awakeHostStepsSpin(backend); });
    }
    (void)capturedStderr([&] { (void)spinCheck(backend, "a check after one that decided nothing"); });
    require(backend.pipelinesCreatedWhileServing() == 3,
            "a spin check after one that decided nothing created the spin's pipeline again");
    std::cout << "PASS pipelines created while serving are counted\n";
}

// The fastest load host_step_wait makes: 0.23 us on the M5 Max, 0.226 us on
// the 20-core M5 Pro, at the high clocks of a GPU busy with other work.
constexpr double kFastestSpinLoadSeconds = 0.22e-6;

// The spins of a spin check run on `checker`, recorded by the replacements
// below: each spin's bound in loads, the release.y its encoder passes
// host_step_wait, and the seconds from its GPU start to its GPU end, which a
// spin that sees its release reaches at it.
std::atomic<std::thread::id> checker;
std::vector<uint32_t> spinBounds;
std::vector<double> spinRuns;
IMP originalSetBytes = nullptr, originalGPUStartTime = nullptr, originalGPUEndTime = nullptr;

void recordSpinBound(id encoder, SEL selector, const void *bytes, NSUInteger length, NSUInteger index) {
    if (std::this_thread::get_id() == checker && index == 1 && length == 2 * sizeof(uint32_t))
        spinBounds.push_back(static_cast<const uint32_t *>(bytes)[1]);
    reinterpret_cast<void (*)(id, SEL, const void *, NSUInteger, NSUInteger)>(originalSetBytes)(encoder, selector,
                                                                                               bytes, length, index);
}

// The check reads a spin's start once it completed, so its end is known.
CFTimeInterval recordSpinRun(id command, SEL selector) {
    using Time = CFTimeInterval (*)(id, SEL);
    const CFTimeInterval start = reinterpret_cast<Time>(originalGPUStartTime)(command, selector);
    if (std::this_thread::get_id() == checker)
        spinRuns.push_back(reinterpret_cast<Time>(originalGPUEndTime)(command, @selector(GPUEndTime)) - start);
    return start;
}

// Every spin of a spin check is still spinning at its release, at any clock:
// its bound, at the fastest load host_step_wait makes, outlasts the time from
// its GPU start to its end at its release. Each spin is reported to end at
// once (endedEarly), so the check runs all of them.
void hostStepCheckSpinsOutlastTheirRelease(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    checker = std::this_thread::get_id();
    spinBounds.clear();
    spinRuns.clear();
    {
        id<MTLCommandBuffer> command = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder endEncoding];
        MethodReplacement bytes(encoder, @selector(setBytes:length:atIndex:), reinterpret_cast<IMP>(recordSpinBound));
        MethodReplacement start(command, @selector(GPUStartTime), reinterpret_cast<IMP>(recordSpinRun));
        MethodReplacement end(command, @selector(GPUEndTime), reinterpret_cast<IMP>(endedEarly));
        originalSetBytes = bytes.original;
        originalGPUStartTime = start.original;
        originalGPUEndTime = end.original;
        require(!BackendInstrumentation::awakeHostStepsSpin(backend).has_value(),
                "a check whose spins all ended at once decided");
    }
    checker = std::thread::id{};
    require(!spinBounds.empty() && spinBounds.size() == spinRuns.size(),
            "a spin check's spins were not recorded: " + std::to_string(spinBounds.size()) + " bounds, " +
                std::to_string(spinRuns.size()) + " runs");
    for (size_t spin = 0; spin < spinBounds.size(); ++spin) {
        const double bound = spinBounds[spin] * kFastestSpinLoadSeconds;
        require(bound > spinRuns[spin],
                "the bound of spin " + std::to_string(spin) + " of a check, " + std::to_string(spinBounds[spin]) +
                    " loads, ends " + std::to_string(bound * 1e3) +
                    " ms after its start at the fastest load, within the " + std::to_string(spinRuns[spin] * 1e3) +
                    " ms it ran");
    }
    std::cout << "PASS a spin check's spins outlast their release\n";
}

// The buffers of a command before its last are committed as their encoding
// ends: a host step after the first dispatch runs while the backend still
// encodes the many dispatches after it, before submission returns.
void earlyBuffersRunWhileTheRestEncodes(const std::string &metallibPath) {
    constexpr uint32_t kDispatchesAfter = 20000;
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches(kDispatchesAfter + 1, addition(buffer, count, one));
    std::atomic<bool> submitted{false}, ranBeforeSubmitted{false};
    const std::vector<EventStep> steps{{1, {}, 0, EventStep::Kind::Host, [&] { ranBeforeSubmitted = !submitted; }}};
    CommandTicket ticket = backend.submitCommandAsync(Command{dispatches, steps});
    submitted = true;
    (void)ticket.wait();
    require(*value == kDispatchesAfter + 1 && ranBeforeSubmitted,
            "a host step after a command's first buffer did not run before its submission returned");
    std::cout << "PASS a command's early buffers run while the rest encodes\n";
}

// A command in two parts is one command whose first part the GPU runs while
// the caller builds the second: the first part's work shows before the
// second is built, the second's dispatches and host steps follow it in order,
// and one submission and one ticket hold both, the ticket's GPU time from the
// first part's start and its wall time with the building of the second.
void commandInTwoParts(const std::string &metallibPath) {
    constexpr auto kBuilding = std::chrono::milliseconds(20);
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> first(1, addition(buffer, count, one)), second(3, addition(buffer, count, one));
    // After the second part's first dispatch, the command's second.
    std::atomic<uint32_t> atStep{0};
    const std::vector<EventStep> steps{{1, {}, 0, EventStep::Kind::Host, [&] { atStep = *value; }}};
    bool ranAhead = false, inFlight = false;
    std::atomic<unsigned> notified{0};
    const uint64_t submitted = BackendInstrumentation::submittedCommands(backend);
    CommandTicket ticket = backend.submitCommandPartsAsync(
        Command{first, {}},
        [&] {
            ranAhead = waitFor([&] { return *value == 1; }, std::chrono::seconds(5));
            inFlight = backend.commandInFlight();
            std::this_thread::sleep_for(kBuilding);
            return Command{second, steps};
        },
        [&] { ++notified; });
    const CommandTiming timing = ticket.wait();
    require(ranAhead, "a command's first part did not run before its second was built");
    require(inFlight && atStep == 2 && *value == 4,
            "a command's second part did not follow its first in order, in the same command");
    const double building = std::chrono::duration<double>(kBuilding).count();
    require(timing.gpuSeconds >= building && timing.wallSeconds >= timing.gpuSeconds,
            "a command in two parts does not time from its first part's start");
    require(BackendInstrumentation::submittedCommands(backend) == submitted + 1 &&
                BackendInstrumentation::lastCommandBuffers(backend) == 3 &&
                waitFor([&] { return notified == 1; }, std::chrono::seconds(5)) && !backend.commandInFlight(),
            "a command in two parts was not one submission of its parts' buffers, notified once");
    // Refused before anything of it is committed: a first part with event
    // steps, and a command without a second.
    rejects([&] { (void)backend.submitCommandPartsAsync(Command{second, steps}, [&] { return Command{first, {}}; }); },
            "a command's first part has no event steps", "a first part with event steps was submitted");
    rejects([&] { (void)backend.submitCommandPartsAsync(Command{first, {}}, {}); },
            "a command in two parts needs its second", "a command in two parts was submitted without its second");
    require(backend.healthy() && !backend.commandInFlight() && *value == 4,
            "a refused command in two parts ran or held the backend");
    // Profiled, its dispatches are the first part's and then the second's,
    // its host step between the second's.
    BackendInstrumentation::setDispatchProfiling(backend, true);
    atStep = 0;
    CommandTicket profiled =
        backend.submitCommandPartsAsync(Command{first, {}}, [&] { return Command{second, steps}; });
    require(profiled.ready() && BackendInstrumentation::takeDispatchProfile(backend).size() == 4 && atStep == 6 &&
                *value == 8,
            "a profiled command in two parts was not its first part's dispatches and then its second's");
    (void)profiled.wait();
    BackendInstrumentation::setDispatchProfiling(backend, false);
    // Submitted whole (BackendInstrumentation::submitPartsWhole), nothing of
    // it runs before its second part is built, and it takes a buffer less:
    // its second part follows its first in the same buffer.
    BackendInstrumentation::submitPartsWhole(backend, true);
    const uint32_t whole = *value;
    uint32_t whileBuilding = 0;
    (void)backend
        .submitCommandPartsAsync(Command{first, {}},
                                 [&] {
                                     std::this_thread::sleep_for(kBuilding);
                                     whileBuilding = *value;
                                     return Command{second, steps};
                                 })
        .wait();
    BackendInstrumentation::submitPartsWhole(backend, false);
    require(whileBuilding == whole && atStep == whole + 2 && *value == whole + 4 &&
                BackendInstrumentation::lastCommandBuffers(backend) == 2,
            "a command in two parts submitted whole ran before its second part was built, or not as one command "
            "of a buffer less");
    std::cout << "PASS a command in two parts runs its first while its second is built\n";
}

// Stop the host-step runner between the commits of the last buffer and
// the tail. The first buffer can complete while the second is still held.
thread_local bool pauseAfterCommit = false;
std::atomic<bool> resumeCommits{false}, resumedCommits{false};
void pauseBetweenCommits(id command, SEL selector) {
    reinterpret_cast<void (*)(id, SEL)>(originalCommandCommit)(command, selector);
    if (!pauseAfterCommit) return;
    pauseAfterCommit = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!resumeCommits && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    resumedCommits = true;
}

void continuationReadsTheHeldTail(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    const uint32_t count = 1, one = 1;
    MetalBuffer source = sharedBuffer(backend, 4), snapshot = sharedBuffer(backend, 4);
    *static_cast<uint32_t *>(source.contents()) = 0;
    const std::vector<ComputeDispatch> part{addition(source, count, one)};
    const std::vector<ComputeDispatch> read{
        {"test_copy_u32", {{0, source}, {1, snapshot}}, {{2, &count, sizeof(count)}}, {1, 1, 1}, {1, 1, 1}}};
    backend.preparePipelines(read);
    std::atomic<bool> submitted{false};
    std::vector<EventStep> hold{{1, {}, 0, EventStep::Kind::Host, [&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!submitted && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        pauseAfterCommit = true;
    }}};
    hold[0].gpu = HostStepGpu::Idle;
    resumeCommits = false;
    resumedCommits = false;
    id<MTLCommandBuffer> command = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
    MethodReplacement pause(command, @selector(commit), reinterpret_cast<IMP>(pauseBetweenCommits));
    originalCommandCommit = pause.original;
    auto first = backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, hold}; }, {},
                                                 [&] { return Command{part, {}}; });
    submitted = true;
    (void)first.wait();
    // Both orders give a final source of four. Only the intermediate
    // snapshot distinguishes a read before the tail from one after it.
    auto next = backend.submitCommandPartsAsync(Command{read, {}}, [&] { return Command{part, {}}; }, {}, {}, true);
    const bool blocked = resumedCommits;
    resumeCommits = true;
    (void)next.wait();
    require(!blocked && resumedCommits && *static_cast<uint32_t *>(snapshot.contents()) == 3 &&
                *static_cast<uint32_t *>(source.contents()) == 4,
            "a continuation waited for the runner or read before the tail it continued");
    std::cout << "PASS a continuation reads a host-held tail in queue order\n";
}

// A command's tail (submitCommandPartsAsync) runs after the command's last
// buffer, also one a host step held, outside the command: its ticket
// completes first, nothing of the tail in flight to the gate. The next
// command continues it, its time the tail's run and its own, only where no
// other command came between; any other command, or a release of memory,
// waits for it first. A tail that cannot be built, or that the backend
// refuses, throws once its command ended.
void commandTails(const std::string &metallibPath) {
    constexpr auto kHeld = std::chrono::milliseconds(20);
    constexpr uint32_t kTailDispatches = 256;
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> part(1, addition(buffer, count, one)),
        tail(kTailDispatches, addition(buffer, count, one));
    // The command's last buffer follows a host step that returns after
    // kHeld, and the tail follows that buffer: at the step the tail has not
    // run.
    std::atomic<uint32_t> atStep{0};
    const std::vector<EventStep> steps{{1, {}, 0, EventStep::Kind::Host, [&] {
                                           std::this_thread::sleep_for(kHeld);
                                           atStep = *value;
                                       }}};
    const auto tailPart = [&] { return Command{tail, {}}; };
    CommandTicket ticket =
        backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, steps}; }, {}, tailPart);
    const uint64_t follows = backend.tailFollows();
    (void)ticket.wait();
    require(follows != 0 && atStep == 2 && !backend.commandInFlight(),
            "a command's tail ran before the command's held buffer, or held the gate");
    backend.settleTail();
    require(*value == 2 + kTailDispatches && backend.tailFollows() == 0,
            "a settled tail did not run whole after its command");

    // Continued: the next command's parts follow the tail, and its time
    // counts the tail's run; one submission each.
    uint32_t expected = 2 + kTailDispatches;
    const uint64_t submitted = BackendInstrumentation::submittedCommands(backend);
    (void)backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {}, tailPart).wait();
    expected += 2 + kTailDispatches;
    const std::vector<ComputeDispatch> two(2, addition(buffer, count, one));
    std::atomic<uint32_t> atContinuation{0};
    const std::vector<EventStep> check{{1, {}, 0, EventStep::Kind::Host, [&] { atContinuation = *value; }}};
    const CommandTiming continued =
        backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{two, check}; }, {}, {}, true).wait();
    require(atContinuation == expected + 2 && *value == expected + 3 && backend.tailFollows() == 0 &&
                BackendInstrumentation::submittedCommands(backend) == submitted + 2,
            "a command that continues a tail did not follow it in order, as one submission");
    expected += 3;
    const CommandTiming alone =
        backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }).wait();
    expected += 2;
    require(continued.gpuSeconds > alone.gpuSeconds, "a command that continues a tail does not time from its start");
    // The GPU's idle time between the tail and the command that continues
    // it, while the host plans that command, is none of the command's.
    constexpr auto kIdle = std::chrono::milliseconds(300);
    (void)backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {}, tailPart).wait();
    std::this_thread::sleep_for(kIdle);
    const CommandTiming afterIdle =
        backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {}, {}, true).wait();
    expected += 2 + kTailDispatches + 2;
    require(afterIdle.gpuSeconds > alone.gpuSeconds &&
                afterIdle.gpuSeconds < std::chrono::duration<double>(kIdle).count() / 2,
            "a command that continues a tail does not time the tail's run and its own, apart from the GPU's idle "
            "time between them: " + std::to_string(afterIdle.gpuSeconds * 1000.0) + " ms");

    // A tail no command continues: the next command waits for it.
    (void)backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {}, tailPart).wait();
    (void)backend.submitCommandAsync(part).wait();
    expected += 2 + kTailDispatches + 1;
    require(*value == expected && backend.tailFollows() == 0,
            "a command after a tail it does not continue did not wait for it");
    // Only the command right after a tail continues it.
    rejects([&] { (void)backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {}, {}, true); },
            "a command continues no tail of the command before it", "a command continued a tail it did not follow");
    (void)backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {}, tailPart).wait();
    (void)backend.submitCommandAsync(part).wait();
    expected += 2 + kTailDispatches + 1;
    rejects([&] { (void)backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {}, {}, true); },
            "a command continues no tail of the command before it", "a command continued a tail another followed");
    require(*value == expected && backend.healthy() && !backend.commandInFlight(),
            "a refused continuation ran or held the backend");
    // A continuation refused as its submission begins (here: its command is
    // still in flight, held at a host step) leaves the tail in flight to the
    // next command.
    std::atomic<bool> release{false};
    const std::vector<EventStep> hold{{1, {}, 0, EventStep::Kind::Host, [&] {
                                           while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                                       }}};
    CommandTicket held =
        backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, hold}; }, {}, tailPart);
    const uint64_t heldTail = backend.tailFollows();
    rejects([&] { (void)backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {}, {}, true); },
            "Metal backend already has an in-flight command", "a continuation ran beside the command in flight");
    const uint64_t afterRefusal = backend.tailFollows();
    release = true;
    rejects([&] { (void)backend.submitCommandAsync(part); }, "Metal backend already has an in-flight command",
            "a command ran beside the command in flight");
    require(backend.tailFollows() == heldTail, "a refused command consumed a tail");
    (void)held.wait();
    expected += 2;
    require(heldTail != 0 && afterRefusal == heldTail,
            "a continuation refused as its submission began dropped the tail in flight");
    (void)backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {}, {}, true).wait();
    expected += kTailDispatches + 2;
    require(*value == expected && backend.tailFollows() == 0 && backend.healthy() && !backend.commandInFlight(),
            "the command after a refused continuation did not continue the tail in flight");
    // Memory goes once the tail ends.
    MetalBuffer released = sharedBuffer(backend, sizeof(uint32_t));
    (void)backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {}, tailPart).wait();
    expected += 2 + kTailDispatches;
    backend.releaseMemory(released);
    require(backend.tailFollows() == 0 && *value == expected, "memory was released before the tail ended");
    // A tail that cannot be built, or that the backend refuses as it refuses
    // a second part, is a mistake, never left out: the submission throws the
    // reason once the command, which went whole, ended, leaving no tail,
    // nothing in flight and the backend healthy, and logs nothing; the next
    // command runs.
    MetalBackend other(metallibPath);
    const std::vector<ComputeDispatch> foreign(1, addition(sharedBuffer(other, sizeof(uint32_t)), count, one));
    ComputeDispatch twice = addition(buffer, count, one);
    twice.buffers.push_back(twice.buffers.front());
    ComputeDispatch noBytes = addition(buffer, count, one);
    noBytes.bytes.front().sizeBytes = 0;
    const std::vector<ComputeDispatch> duplicated(1, twice), emptyBytes(1, noBytes);
    MetalBuffer freed = sharedBuffer(backend, sizeof(uint32_t));
    const std::vector<ComputeDispatch> unbacked(1, addition(freed, count, one));
    backend.releaseMemory(freed);
    const std::vector<std::pair<std::function<Command()>, std::string>> wrongTails{
        {[]() -> Command { throw std::invalid_argument("a tail built wrong"); }, "a tail built wrong"},
        {[]() -> Command { throw std::runtime_error("no tail"); }, "no tail"},
        {[&] { return Command{tail, check}; }, "a command's tail has no event steps"},
        {[] { return Command{}; }, "Metal command must contain a dispatch"},
        {[&] { return Command{duplicated, {}}; }, "duplicate compute binding index"},
        {[&] { return Command{foreign, {}}; }, "compute dispatch buffer belongs to another backend"},
        {[&] { return Command{unbacked, {}}; }, "binds released memory"},
        {[&] { return Command{emptyBytes, {}}; }, "compute byte binding is empty"}};
    for (const auto &[wrongTail, reason] : wrongTails) {
        const uint32_t before = *value;
        const std::string log = capturedStderr([&] {
            rejects(
                [&] {
                    (void)backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {},
                                                          wrongTail);
                },
                reason, "a tail built wrong (" + reason + ") was left out");
        });
        require(*value == before + 2 && backend.tailFollows() == 0 && backend.healthy() &&
                    !backend.commandInFlight() && log.find("Metal left a command's tail") == std::string::npos,
                "a tail built wrong (" + reason +
                    ") left its command unfinished, a tail, the backend unhealthy or a warning: " +
                    backend.unhealthyReason() + log);
        (void)backend.submitCommandAsync(part).wait();
        require(*value == before + 3, "the command after a tail built wrong (" + reason + ") did not run");
    }
    std::cout << "PASS a command's tail runs after it, continued or waited for\n";
}

// A second part that throws while it is built, or that the backend refuses
// before it encodes any of it, leaves the command its first part alone: the
// submission waits for that part, then throws the reason, with no completion
// notified, nothing in flight and the backend healthy, as a command built
// whole that is refused leaves it; the next command runs.
void unbuiltSecondPartLeavesTheFirstAlone(const std::string &metallibPath) {
    for (const bool refused : {false, true}) {
        MetalBackend backend(metallibPath);
        MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
        auto *value = static_cast<volatile uint32_t *>(buffer.contents());
        *value = 0;
        const uint32_t count = 1, one = 1;
        const std::vector<ComputeDispatch> first(1, addition(buffer, count, one));
        const char *reason = refused ? "Metal command must contain a dispatch" : "the second part was not built";
        std::atomic<unsigned> notified{0};
        rejects(
            [&] {
                (void)backend.submitCommandPartsAsync(
                    Command{first, {}},
                    [&]() -> Command {
                        if (!refused) throw std::runtime_error(reason);
                        return {};
                    },
                    [&] { ++notified; });
            },
            reason, "a command whose second part was not built was submitted");
        require(*value == 1, "the first part of a command whose second was not built had not run when its submission "
                             "threw");
        require(backend.healthy() && !backend.commandInFlight() && notified == 0,
                "an unbuilt second part left the backend unhealthy, its command in flight or a completion notified: " +
                    backend.unhealthyReason());
        (void)backend.submitCommandAsync(first).wait();
        require(*value == 2, "the command after one whose second part was not built did not run");
    }
    std::cout << "PASS an unbuilt second part leaves the command its first part alone\n";
}

std::atomic<unsigned> encodersLeft{0};
IMP originalEncoderAfterCommit = nullptr;
// Hands out encoders until encodersLeft runs out, then none.
id encoderUntilExhausted(id command, SEL selector) {
    if (encodersLeft.fetch_sub(1) == 0) {
        encodersLeft = 0;
        return nil;
    }
    return reinterpret_cast<id (*)(id, SEL)>(originalEncoderAfterCommit)(command, selector);
}

// The command queue gives this many more Metal command buffers, then none.
std::atomic<int> commandBuffersLeft{-1};
IMP originalQueueCommandBuffer = nullptr;
id limitedCommandBuffer(id queue, SEL selector) {
    if (commandBuffersLeft.load() >= 0 && commandBuffersLeft.fetch_sub(1) == 0) return nil;
    return reinterpret_cast<id (*)(id, SEL)>(originalQueueCommandBuffer)(queue, selector);
}

// A command whose encoding fails after its first buffer was committed (Metal
// creates no encoder for the work after a host step) throws, marks the
// backend unhealthy with the reason and keeps the submission, which memory
// owners read as a command in flight before they free memory that buffer may
// reach; the committed buffer still runs, and so does the host step after it.
// One that fails before any commit (Metal creates no buffer for the command,
// or none for the work after its host step) releases the submission. A
// command in two parts fails after a commit once its first part went: Metal
// creates no buffer for its second.
void encodingFailureAfterACommit(const std::string &metallibPath) {
    {
        MetalBackend backend(metallibPath);
        MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
        auto *value = static_cast<volatile uint32_t *>(buffer.contents());
        *value = 0;
        const uint32_t count = 1, one = 1;
        const std::vector<ComputeDispatch> dispatches(2, addition(buffer, count, one));
        std::atomic<bool> ran{false};
        const std::vector<EventStep> steps{{1, {}, 0, EventStep::Kind::Host, [&] { ran = true; }}};
        id<MTLCommandBuffer> command = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
        {
            encodersLeft = 1;
            MethodReplacement encoders(command, @selector(computeCommandEncoder),
                                       reinterpret_cast<IMP>(encoderUntilExhausted));
            originalEncoderAfterCommit = encoders.original;
            rejects([&] { (void)backend.submitCommandAsync(Command{dispatches, steps}); },
                    "unable to create Metal compute encoder", "a command Metal gave no encoder was submitted");
        }
        require(!backend.healthy() &&
                    backend.unhealthyReason().find(
                        "Metal command encoding failed: unable to create Metal compute encoder") != std::string::npos &&
                    backend.commandInFlight(),
                "a failed encoding left the backend healthy or released the submission its committed buffer runs in: " +
                    backend.unhealthyReason());
        require(waitFor([&] { return ran.load(); }, std::chrono::seconds(5)) &&
                    waitFor([&] { return *value == 1; }, std::chrono::seconds(5)),
                "the buffer committed before a failed encoding or the host step after it did not run");
    }
    MethodReplacement limited([MTLCreateSystemDefaultDevice() newCommandQueue], @selector(commandBuffer),
                              reinterpret_cast<IMP>(limitedCommandBuffer));
    originalQueueCommandBuffer = limited.original;
    for (const int buffers : {0, 1}) {
        MetalBackend backend(metallibPath);
        MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
        const uint32_t count = 1, one = 1;
        const std::vector<ComputeDispatch> dispatches(2, addition(buffer, count, one));
        const std::vector<EventStep> steps{{1, {}, 0, EventStep::Kind::Host, [] {}}};
        commandBuffersLeft = buffers;
        rejects([&] { (void)backend.submitCommandAsync(Command{dispatches, steps}); },
                "unable to create Metal command buffer", "a command encoded without its Metal buffers");
        commandBuffersLeft = -1;
        require(!backend.healthy() && !backend.commandInFlight(),
                "a command that failed before any commit kept the submission or the backend healthy");
    }
    {
        MetalBackend backend(metallibPath);
        MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
        auto *value = static_cast<volatile uint32_t *>(buffer.contents());
        *value = 0;
        const uint32_t count = 1, one = 1;
        const std::vector<ComputeDispatch> part(1, addition(buffer, count, one));
        commandBuffersLeft = 1;
        rejects([&] { (void)backend.submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }); },
                "unable to create Metal command buffer", "a command in two parts encoded without its second buffer");
        commandBuffersLeft = -1;
        require(!backend.healthy() && backend.commandInFlight() &&
                    waitFor([&] { return *value == 1; }, std::chrono::seconds(5)),
                "a command in two parts that failed after its first part's commit released the submission, left the "
                "backend healthy or did not run that part: " +
                    backend.unhealthyReason());
    }
    std::cout << "PASS an encoding failure keeps the submission only after a commit\n";
}

// A command's tail that Metal gives no command buffer, or no encoder, as it
// may give none to a backend short of memory, is left out: the command ran
// whole, its submission returns, no tail follows it and the backend stays
// healthy; the next command runs. The first tail left out is logged, with
// why, and no later one.
void tailMetalCannotEncodeIsLeftOut(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> part(1, addition(buffer, count, one));
    const auto submit = [&] {
        (void)backend
            .submitCommandPartsAsync(Command{part, {}}, [&] { return Command{part, {}}; }, {},
                                     [&] { return Command{part, {}}; })
            .wait();
    };
    // A command in two parts takes two buffers and two encoders before its
    // tail's.
    id<MTLCommandBuffer> command = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
    const std::string log = capturedStderr([&] {
        for (const bool noEncoder : {false, true}) {
            const uint32_t before = *value;
            if (noEncoder) {
                encodersLeft = 2;
                MethodReplacement encoders(command, @selector(computeCommandEncoder),
                                           reinterpret_cast<IMP>(encoderUntilExhausted));
                originalEncoderAfterCommit = encoders.original;
                submit();
            } else {
                MethodReplacement buffers([MTLCreateSystemDefaultDevice() newCommandQueue], @selector(commandBuffer),
                                          reinterpret_cast<IMP>(limitedCommandBuffer));
                originalQueueCommandBuffer = buffers.original;
                commandBuffersLeft = 2;
                submit();
                commandBuffersLeft = -1;
            }
            require(*value == before + 2 && backend.tailFollows() == 0 && backend.healthy() &&
                        !backend.commandInFlight(),
                    std::string("a tail Metal gave no ") + (noEncoder ? "encoder" : "buffer") +
                        " was kept, or failed its command: " + backend.unhealthyReason());
            (void)backend.submitCommandAsync(part).wait();
            require(*value == before + 3, "the command after a tail left out did not run");
        }
    });
    const size_t logged = log.find("Metal left a command's tail out (unable to create Metal command buffer)");
    require(logged != std::string::npos && log.find("Metal left a command's tail", logged + 1) == std::string::npos,
            "a tail left out was not logged once, with why: " + log);
    std::cout << "PASS a tail Metal cannot encode is left out, logged once\n";
}

// A host step that throws fails its command with its message once the
// command ends; the work after it still runs, the backend is unhealthy, and
// the failed command reports no round trip. A `timed` that throws leaves its
// command's result alone and marks the backend unhealthy.
void throwingHostStepFailsItsCommand(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches(2, addition(buffer, count, one));
    bool timed = false;
    const std::vector<EventStep> steps{{1, {}, 0, EventStep::Kind::Host,
                                        [] { throw std::runtime_error("test host failure"); },
                                        [&](const HostStepTiming &) { timed = true; }}};
    std::string error;
    try {
        (void)backend.submitCommandAsync(Command{dispatches, steps}).wait();
    } catch (const MetalBackendError &caught) {
        error = caught.what();
    }
    require(error.find("Metal command 1 failed: host step failed: test host failure") != std::string::npos,
            "a command did not fail with its host step's error: " + error);
    require(*value == 2 && !backend.healthy(),
            "a failed host step stopped the work after it or left the backend healthy");
    require(!timed, "a failed command reported a host step's round trip");
    MetalBackend timedBackend(metallibPath);
    MetalBuffer timedBuffer = sharedBuffer(timedBackend, sizeof(uint32_t));
    const std::vector<ComputeDispatch> timedDispatches(2, addition(timedBuffer, count, one));
    const std::vector<EventStep> throwingTimed{{1, {}, 0, EventStep::Kind::Host, [] {},
                                                [](const HostStepTiming &) { throw std::runtime_error("timed"); }}};
    (void)timedBackend.submitCommandAsync(Command{timedDispatches, throwingTimed}).wait();
    require(!timedBackend.healthy() && timedBackend.unhealthyReason().find("timing callback") != std::string::npos,
            "a throwing timing callback left the backend healthy");
    std::cout << "PASS a throwing host step fails its command\n";
}

std::atomic<bool> failFirstHostStep{false};

// Once armed, the command buffer that raises a command's first host step's
// event (its value 1) fails instead, as failBeforeSignal's does.
void failBeforeFirstHostStep(id command, SEL selector, id<MTLSharedEvent> event, uint64_t value) {
    if (value != 1 || !failFirstHostStep.exchange(false)) {
        reinterpret_cast<void (*)(id, SEL, id<MTLSharedEvent>, uint64_t)>(
            originalSignalEncoding)(command, selector, event, value);
        return;
    }
    [command addCompletedHandler:^(id<MTLCommandBuffer> ended) {
        failedCommand.store((__bridge void *)ended);
    }];
}

// A command runs none of its host steps after one that threw or did not run
// (the buffer before it failed): a later step may build on an earlier one, as
// an expert load's later rounds build on its first. The command fails with
// the first failure, which names the steps that ran and the longest's work,
// and the work after the steps still runs, plain or awake: the spin of an
// awake step whose buffer failed without its signal still ends, so the
// command fails at once, not when Metal times the spin's wait out (5 s).
void failedCommandRunsNoLaterHostStep(const std::string &metallibPath) {
    for (const auto [gpu, fault] : {std::pair{HostStepGpu::Idle, false}, std::pair{HostStepGpu::Idle, true},
                                    std::pair{HostStepGpu::Awake, false}, std::pair{HostStepGpu::Awake, true}}) {
        MetalBackend backend(metallibPath);
        MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
        auto *value = static_cast<volatile uint32_t *>(buffer.contents());
        *value = 0;
        const uint32_t count = 1, one = 1;
        const std::vector<ComputeDispatch> dispatches(3, addition(buffer, count, one));
        bool first = false, second = false;
        const std::vector<EventStep> steps{
            {1, {}, 0, EventStep::Kind::Host,
             [&] {
                 first = true;
                 std::this_thread::sleep_for(std::chrono::milliseconds(50));
                 throw std::runtime_error("test host failure");
             },
             {}, gpu},
            {2, {}, 0, EventStep::Kind::Host, [&] { second = true; }, {}, gpu}};
        id<MTLCommandBuffer> command = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
        std::string error;
        double seconds = 0.0;
        {
            MethodReplacement signal(command, @selector(encodeSignalEvent:value:),
                                     reinterpret_cast<IMP>(failBeforeFirstHostStep));
            originalSignalEncoding = signal.original;
            MethodReplacement status(command, @selector(status), reinterpret_cast<IMP>(terminalCommandStatus));
            originalCommandStatus = status.original;
            MethodReplacement failure(command, @selector(error), reinterpret_cast<IMP>(failedCommandError));
            originalCommandError = failure.original;
            failFirstHostStep = fault;
            const auto start = std::chrono::steady_clock::now();
            try {
                (void)backend.submitCommandAsync(Command{dispatches, steps}).wait();
            } catch (const MetalBackendError &caught) {
                error = caught.what();
            }
            seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
        failFirstHostStep = false;
        failedCommand.store(nullptr);
        const std::string expected = fault ? "Metal command 1 failed: test fault before a signal"
                                           : "Metal command 1 failed: host step failed: test host failure";
        // The step that ran is named with its work; none ran past the fault.
        const std::string named = " (host steps: 1 of 2 ran; the longest worked ";
        const size_t at = error.find(named);
        const bool accounted =
            fault ? error.find("host steps:") == std::string::npos
                  : at != std::string::npos && std::stod(error.substr(at + named.size())) >= 0.05 &&
                        error.find(" s, step 1", at) != std::string::npos;
        require(error.find(expected) != std::string::npos && accounted && first != fault && !second && *value == 3 &&
                    seconds < 2.0,
                std::string(fault ? "a command whose buffer failed before its first host step"
                                  : "a command whose first host step threw") +
                    (gpu == HostStepGpu::Awake ? ", awake," : ", plain,") + " ran its second step (" +
                    std::to_string(second) + "), or failed with \"" + error + "\" after " + std::to_string(seconds) +
                    " s, or its work stopped at " + std::to_string(*value));
    }
    std::cout << "PASS a failed command runs no later host step\n";
}

// A host step's beside dispatches run while its work runs, plain or awake:
// its work sees what they wrote before it returns, and the work after the
// step sees what the work wrote. CommandGraph::host counts them and keeps the
// buffers the work writes, and refuses beside work that adds an event step;
// CommandGraph::hostBeside's are those up to joinHost or the next event step,
// and none where neither comes.
void hostStepBesideDispatches(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    MetalBuffer besideBuffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    auto *besideValue = static_cast<volatile uint32_t *>(besideBuffer.contents());
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches{addition(buffer, count, one), addition(besideBuffer, count, one),
                                                  addition(buffer, count, one)};
    for (const bool awake : {false, true}) {
        *value = 0;
        *besideValue = 0;
        bool sawBeside = false;
        uint32_t before = 0;
        EventStep step{1, {}, 0, EventStep::Kind::Host,
                       [&] {
                           before = *value;
                           const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                           while (!(sawBeside = *besideValue == 1) && std::chrono::steady_clock::now() < until)
                               std::this_thread::yield();
                           *value += 1000;
                       },
                       {}, awake ? HostStepGpu::Awake : HostStepGpu::Idle};
        step.beside = 1;
        step.writes = {buffer};
        (void)backend.submitCommandAsync(Command{dispatches, {&step, 1}}).wait();
        require(sawBeside && before == 1 && *value == 1002 && *besideValue == 1,
                std::string(awake ? "an awake" : "a plain") +
                    " host step's beside dispatches did not run while its work ran, or the work after it did not "
                    "see the step");
        require(BackendInstrumentation::lastCommandBuffers(backend) == (awake ? 4u : 3u),
                "a host step with beside dispatches took other than one more command buffer");
    }
    CommandGraph graph;
    graph.add("test_add_u32", {buffer}, {1, 1, 1}, {1, 1, 1});
    graph.host(
        [] {}, {}, HostStepGpu::Idle, {},
        [&] {
            graph.add("test_add_u32", {besideBuffer}, {1, 1, 1}, {1, 1, 1});
            graph.add("test_add_u32", {besideBuffer}, {1, 1, 1}, {1, 1, 1});
        },
        {buffer});
    graph.add("test_add_u32", {buffer}, {1, 1, 1}, {1, 1, 1});
    require(graph.command().events.size() == 1 && graph.command().events[0].before == 1 &&
                graph.command().events[0].beside == 2 && graph.command().events[0].writes.size() == 1 &&
                graph.command().events[0].writes[0].sameView(buffer),
            "CommandGraph::host did not count its beside dispatches or keep what its work writes");
    rejects([&] { graph.host([] {}, {}, HostStepGpu::Idle, {}, [&] { graph.host([] {}); }); },
            "beside work adds dispatches only", "beside work that added a host step was taken");
    CommandGraph open;
    const auto add = [&](const MetalBuffer &to) { open.add("test_add_u32", {to}, {1, 1, 1}, {1, 1, 1}); };
    add(buffer);
    open.hostBeside([] {}, HostStepGpu::Awake, {buffer});
    add(besideBuffer);
    add(besideBuffer);
    open.joinHost();
    add(buffer);
    open.hostBeside([] {}, HostStepGpu::Idle, {buffer});
    add(besideBuffer);
    open.host([] {});
    add(buffer);
    open.hostBeside([] {}, HostStepGpu::Idle, {buffer});
    add(buffer);
    const std::span<const EventStep> steps = open.command().events;
    require(steps.size() == 4 && steps[0].before == 1 && steps[0].beside == 2 &&
                steps[0].gpu == HostStepGpu::Awake && steps[0].writes.size() == 1 && steps[1].before == 4 &&
                steps[1].beside == 1 && steps[2].before == 5 && steps[2].beside == 0 && steps[3].beside == 0,
            "CommandGraph::hostBeside did not end its beside dispatches at joinHost or the next event step");
    require(backend.healthy(), "beside dispatches marked the backend unhealthy");
    std::cout << "PASS a host step's beside dispatches run while its work runs\n";
}

// A snapshot (BackendInstrumentation::snapshotEvery) of a dispatch among a
// host step's beside dispatches, as decode-profile's --census and --experts
// take a MoE route's while a streamed PLE table's rows stage, is taken right
// after it: the beside dispatches up to it stay beside the step's work, and
// those after it run after the work, each over what the one before wrote.
void snapshotAmongBesideDispatches(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    MetalBuffer source = sharedBuffer(backend, sizeof(uint32_t));
    MetalBuffer copy = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    *static_cast<uint32_t *>(source.contents()) = 7;
    *static_cast<uint32_t *>(copy.contents()) = 0;
    const uint32_t count = 1, one = 1;
    // The step after the first dispatch, the copy and the addition after it
    // beside its work, and the snapshot of the copy's destination after it.
    const std::vector<ComputeDispatch> dispatches{
        addition(buffer, count, one),
        {"test_copy_u32", {{0, source}, {1, copy}}, {{2, &count, sizeof(count)}}, {1, 1, 1}, {1, 1, 1}},
        addition(copy, count, one), addition(buffer, count, one)};
    EventStep step{1, {}, 0, EventStep::Kind::Host, [&] { *value += 1000; }};
    step.beside = 2;
    step.writes = {buffer};
    BackendInstrumentation::snapshotEvery(backend, "test_copy", 0);
    (void)backend.submitCommandAsync(Command{dispatches, {&step, 1}}).wait();
    BackendInstrumentation::snapshotEvery(backend, {}, 0);
    const std::vector<DispatchSnapshot> snapshots = BackendInstrumentation::takeSnapshots(backend);
    uint32_t copied = 0;
    if (snapshots.size() == 1 && snapshots[0].buffer.size() >= sizeof(copied))
        std::memcpy(&copied, snapshots[0].buffer.data(), sizeof(copied));
    require(snapshots.size() == 1 && copied == 7 && *static_cast<uint32_t *>(copy.contents()) == 8 &&
                *value == 1002 && backend.healthy(),
            "a snapshot among a host step's beside dispatches was not taken right after its dispatch, or the "
            "command did not run as without it");
    std::cout << "PASS a snapshot among a host step's beside dispatches\n";
}

// A command whose host step's beside dispatches use a 128-byte line of a
// buffer the step's work writes (EventStep::writes) is refused before any of
// it runs: a beside dispatch that binds a view of one, binds another view in
// its line, reads its grid there or lists such a view in its address table,
// also when CommandGraph::host names the writes. Beside dispatches on the
// lines next to it in the same buffer, or on another buffer, run.
void besideDispatchesUseNoLineTheStepWrites(const std::string &metallibPath) {
    constexpr uint64_t kLine = 128;
    MetalBackend backend(metallibPath);
    MetalBuffer lines = sharedBuffer(backend, 4 * kLine);
    MetalBuffer other = sharedBuffer(backend, kLine);
    MetalBuffer mismatches = sharedBuffer(backend, sizeof(uint32_t));
    const auto view = [&](uint64_t offset, uint64_t bytes) { return backend.view(lines, offset, bytes); };
    // The work writes a word of line 1; a grid of one threadgroup lies in that
    // line, another in line 3.
    const MetalBuffer written = view(kLine, sizeof(uint32_t));
    auto *words = static_cast<uint32_t *>(lines.contents());
    for (const uint64_t at : {kLine + 64, 3 * kLine})
        std::fill_n(words + at / sizeof(uint32_t), 3, 1u);
    const uint32_t count = 1, one = 1;
    const std::array<uint32_t, 2> tableParams{1, 0};
    const auto gridIn = [&](uint64_t offset) {
        ComputeDispatch dispatch = addition(other, count, one);
        dispatch.indirectThreadgroups = {view(offset, 3 * sizeof(uint32_t)), 0};
        return dispatch;
    };
    const auto listing = [&](uint64_t offset) {
        ComputeDispatch dispatch{"address_table_check_u32", {{0, mismatches}},
                                 {{1, tableParams.data(), sizeof(tableParams)}}, {1, 1, 1}, {1, 1, 1}};
        dispatch.addresses = {2, std::make_shared<std::vector<MetalBuffer>>(1, view(offset, sizeof(uint32_t)))};
        return dispatch;
    };
    // A command of a step that writes `written`, the dispatch beside it and
    // one after it; refused or run.
    const auto submit = [&](const ComputeDispatch &beside) {
        EventStep step{1, {}, 0, EventStep::Kind::Host, [] {}};
        step.beside = 1;
        step.writes = {written};
        const std::vector<ComputeDispatch> dispatches{addition(other, count, one), beside,
                                                      addition(other, count, one)};
        (void)backend.submitCommandAsync(Command{dispatches, {&step, 1}}).wait();
    };
    const std::string refusal = "beside dispatch '";
    const uint64_t before = BackendInstrumentation::submittedCommands(backend);
    for (const auto &[beside, what] :
         {std::pair{addition(written, count, one), "a view of a buffer the work writes"},
          std::pair{addition(view(kLine + 124, sizeof(uint32_t)), count, one), "another view in its line"},
          std::pair{gridIn(kLine + 64), "a grid in its line"},
          std::pair{listing(kLine + 32), "an address table that lists a view in its line"}})
        rejects([&] { submit(beside); }, refusal + beside.pipelineName + "' uses a 128-byte line",
                std::string("a beside dispatch that uses ") + what + " was submitted");
    CommandGraph graph;
    graph.add("test_add_u32", {other}, {1, 1, 1}, {1, 1, 1});
    graph.host([] {}, {}, HostStepGpu::Idle, {}, [&] { graph.add("test_add_u32", {written}, {1, 1, 1}, {1, 1, 1}); },
               {written});
    rejects([&] { (void)backend.submitCommandAsync(graph.command()).wait(); }, refusal,
            "a beside dispatch of CommandGraph::host that binds what its work writes was submitted");
    require(backend.healthy() && BackendInstrumentation::submittedCommands(backend) == before,
            "a refused command marked the backend unhealthy or submitted work");
    for (const ComputeDispatch &beside :
         {addition(view(kLine - sizeof(uint32_t), sizeof(uint32_t)), count, one),
          addition(view(2 * kLine, sizeof(uint32_t)), count, one), addition(other, count, one), gridIn(3 * kLine),
          listing(2 * kLine)})
        submit(beside);
    require(backend.healthy() && BackendInstrumentation::submittedCommands(backend) == before + 5,
            "a beside dispatch apart from what its step's work writes did not run");
    std::cout << "PASS beside dispatches use no line of what their host step's work writes\n";
}

// Awake host steps whose beside dispatches outlast them, and the work after
// each reads what they wrote, as a streamed MoE decode's loads: each step's
// spin starts once the work before its step completed (encodeHostStep). One
// that started before that work would at times hold it till the spin's bound
// (60 ms or more). Of 1024 such steps, each one's work after it resumes
// within kSpinningResumeSeconds.
void awakeHostStepsBesideLongWorkResumePromptly(const std::string &metallibPath) {
    constexpr uint32_t kSteps = 128, kCommands = 8, kCopyWords = 8u << 20;
    MetalBackend backend(metallibPath);
    const std::optional<bool> spins = spinCheck(backend, "awake host steps beside long work");
    require(spins.value_or(true), "a GPU spin through an awake host step did not see the CPU end it");
    if (!spins) return;
    const uint32_t copyWords = kCopyWords, one = 1;
    MetalBuffer source = sharedBuffer(backend, kCopyWords * sizeof(uint32_t));
    MetalBuffer copy = sharedBuffer(backend, kCopyWords * sizeof(uint32_t));
    MetalBuffer read = sharedBuffer(backend, sizeof(uint32_t));
    std::mutex timedMutex;
    double resume = 0.0;
    std::vector<ComputeDispatch> dispatches;
    std::vector<EventStep> steps;
    for (uint32_t step = 0; step < kSteps; ++step) {
        EventStep host{dispatches.size(), {}, 0, EventStep::Kind::Host, [] {},
                       [&](const HostStepTiming &timing) {
                           std::lock_guard lock(timedMutex);
                           resume = std::max(resume, timing.resumeSeconds);
                       },
                       HostStepGpu::Awake};
        host.beside = 1;
        steps.push_back(std::move(host));
        dispatches.push_back({"test_copy_u32", {{0, source}, {1, copy}}, {{2, &copyWords, sizeof(copyWords)}},
                              {kCopyWords / 256, 1, 1}, {256, 1, 1}});
        dispatches.push_back(
            {"test_copy_u32", {{0, copy}, {1, read}}, {{2, &one, sizeof(one)}}, {1, 1, 1}, {1, 1, 1}});
    }
    for (uint32_t command = 0; command < kCommands; ++command)
        (void)backend.submitCommandAsync(Command{dispatches, steps}).wait();
    require(resume < kSpinningResumeSeconds,
            "the work after an awake host step beside long work resumed as late as " + std::to_string(resume) + " s");
    std::cout << "PASS awake host steps beside long work resume promptly\n";
}

std::atomic<unsigned> besideCommits{0};
IMP originalBesideCommit = nullptr;

// Once armed (besideCommits at 1), the second command buffer committed, a
// first host step's beside dispatches', fails once it ends
// (terminalCommandStatus, failedCommandError).
void failSecondCommit(id command, SEL selector) {
    if (besideCommits && ++besideCommits == 3)
        [command addCompletedHandler:^(id<MTLCommandBuffer> ended) {
            failedCommand.store((__bridge void *)ended);
        }];
    reinterpret_cast<void (*)(id, SEL)>(originalBesideCommit)(command, selector);
}

// A host step after a buffer of beside dispatches that failed by its turn is
// skipped, and the command fails with that buffer's error.
void failedBesideBufferSkipsLaterSteps(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches(3, addition(buffer, count, one));
    bool second = false;
    EventStep first{1, {}, 0, EventStep::Kind::Host,
                    [] { (void)waitFor([] { return failedCommand.load() != nullptr; }, std::chrono::seconds(5)); }};
    first.beside = 1;
    const std::vector<EventStep> steps{first, {2, {}, 0, EventStep::Kind::Host, [&] { second = true; }}};
    id<MTLCommandBuffer> command = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
    std::string error;
    {
        MethodReplacement commit(command, @selector(commit), reinterpret_cast<IMP>(failSecondCommit));
        originalBesideCommit = commit.original;
        MethodReplacement status(command, @selector(status), reinterpret_cast<IMP>(terminalCommandStatus));
        originalCommandStatus = status.original;
        MethodReplacement failure(command, @selector(error), reinterpret_cast<IMP>(failedCommandError));
        originalCommandError = failure.original;
        besideCommits = 1;
        try {
            (void)backend.submitCommandAsync(Command{dispatches, steps}).wait();
        } catch (const MetalBackendError &caught) {
            error = caught.what();
        }
        besideCommits = 0;
    }
    const bool failed = failedCommand.exchange(nullptr) != nullptr;
    require(failed && !second && error.find("Metal command 1 failed: test fault") != std::string::npos,
            "a host step after a failed buffer of beside dispatches ran (" + std::to_string(second) +
                "), or its command failed with \"" + error + "\"");
    std::cout << "PASS a failed buffer of beside dispatches skips the later host steps\n";
}

// A host step's `then` runs after its work, once the work after the step
// may go: it sees that work's result; it does not run after work that threw,
// and one that throws marks the backend unhealthy (the command may have
// completed by then). Dispatch profiling runs it right after its work.
void hostStepThen(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches(2, addition(buffer, count, one));
    uint32_t seen = 0;
    std::atomic<bool> after{false};
    const std::vector<EventStep> steps{{1, {}, 0, EventStep::Kind::Host, [&] { seen = *value; }, {}, HostStepGpu::Idle, [&] {
                                            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                                            while (*value != 2 && std::chrono::steady_clock::now() < end) {}
                                            after = *value == 2;
                                        }}};
    (void)backend.submitCommandAsync(Command{dispatches, steps}).wait();
    require(waitFor([&] { return after.load(); }, std::chrono::seconds(5)) && seen == 1,
            "a host step's then did not run once the work after the step went");
    *value = 0;
    std::vector<uint32_t> order;
    const std::vector<EventStep> profiled{{1, {}, 0, EventStep::Kind::Host, [&] { order.push_back(uint32_t{*value}); }, {}, HostStepGpu::Idle,
                                           [&] { order.push_back(uint32_t{*value} + 10); }}};
    BackendInstrumentation::setDispatchProfiling(backend, true);
    (void)backend.submitCommandAsync(Command{dispatches, profiled}).wait();
    (void)BackendInstrumentation::takeDispatchProfile(backend);
    BackendInstrumentation::setDispatchProfiling(backend, false);
    require(order == std::vector<uint32_t>{1, 11}, "dispatch profiling did not run a host step's then after its work");
    std::atomic<bool> ran{false};
    const std::vector<EventStep> throwing{{1, {}, 0, EventStep::Kind::Host,
                                           [] { throw std::runtime_error("test host failure"); }, {}, HostStepGpu::Idle,
                                           [&] { ran = true; }}};
    MetalBackend failing(metallibPath);
    MetalBuffer failingBuffer = sharedBuffer(failing, sizeof(uint32_t));
    const std::vector<ComputeDispatch> failingDispatches(2, addition(failingBuffer, count, one));
    rejects([&] { (void)failing.submitCommandAsync(Command{failingDispatches, throwing}).wait(); },
            "test host failure", "a command whose host step threw did not fail");
    require(!ran, "a host step's then ran after its work threw");
    MetalBackend thenFails(metallibPath);
    MetalBuffer thenBuffer = sharedBuffer(thenFails, sizeof(uint32_t));
    const std::vector<ComputeDispatch> thenDispatches(2, addition(thenBuffer, count, one));
    const std::vector<EventStep> throwingThen{{1, {}, 0, EventStep::Kind::Host, [] {}, {}, HostStepGpu::Idle,
                                               [] { throw std::runtime_error("test then failure"); }}};
    (void)thenFails.submitCommandAsync(Command{thenDispatches, throwingThen}).wait();
    require(waitFor([&] { return !thenFails.healthy(); }, std::chrono::seconds(5)) &&
                thenFails.unhealthyReason().find("then threw") != std::string::npos,
            "a host step's then that threw left the backend healthy");
    std::cout << "PASS a host step's then runs once the work after it went\n";
}

// A host step whose work before it ends long after the runner began to wait
// for it (the command held 50 ms on an event, past the runner's spin, so the
// runner blocks on the step's event) still runs once that work ended.
// Returns the step's pickup.
double hostStepAfterALongWait(const std::string &metallibPath) {
    MetalBackend backend(metallibPath);
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches(3, addition(buffer, count, one));
    const SharedEvent hold = backend.newSharedEvent();
    uint32_t seen = 0;
    HostStepTiming timing;
    bool timed = false;
    // The step's buffer ends with work after the wait: the GPU end time of a
    // buffer is that of its last work.
    const std::vector<EventStep> steps{{1, hold, 1, EventStep::Kind::Wait},
                                       {2, {}, 0, EventStep::Kind::Host, [&] { seen = *value; },
                                        [&](const HostStepTiming &step) {
                                            timing = step;
                                            timed = true;
                                        }}};
    CommandTicket ticket = backend.submitCommandAsync(Command{dispatches, steps});
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    hold.signal(1);
    (void)ticket.wait();
    require(seen == 2 && *value == 3, "a host step after a long wait did not run between the command's work");
    require(timed, "a host step after a long wait reported no round trip");
    require(backend.healthy(), "a host step after a long wait marked the backend unhealthy");
    std::cout << "PASS a host step after a long wait runs (pickup " << timing.pickupSeconds * 1e6 << " us)\n";
    return timing.pickupSeconds;
}

// A host step after a long wait is taken up within 25 ms of the work before
// it: the runner looks at the step's event at least every 10 ms.
void hostStepAfterALongWaitIsTakenUpPromptly(const std::string &metallibPath) {
    const double pickup = hostStepAfterALongWait(metallibPath);
    require(pickup < 0.025, "a host step after a long wait was not taken up promptly: " + std::to_string(pickup) + " s");
}

// The watchdog bounds each stretch of a command between its progress, its
// host steps as the work before each ends and as each returns, not the whole
// command: checked as often as the engine's health checks may, a command of
// eight host steps of 50 ms each outlasts the 100 ms timeout and completes
// with the backend healthy, and one host step of 300 ms is given up on.
void watchdogFollowsHostSteps(const std::string &metallibPath) {
    // The reason the backend gave up a command of `steps` host steps of
    // `each`, empty while it stays healthy.
    const auto givenUp = [&](uint32_t steps, std::chrono::milliseconds each) {
        MetalBackend backend(metallibPath, kResidencyKeepAliveSeconds, kShortCommandTimeoutSeconds);
        MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
        auto *value = static_cast<volatile uint32_t *>(buffer.contents());
        *value = 0;
        const uint32_t count = 1, one = 1;
        const std::vector<ComputeDispatch> dispatches(steps + 1, addition(buffer, count, one));
        std::vector<EventStep> events;
        for (uint32_t step = 1; step <= steps; ++step)
            events.push_back({step, {}, 0, EventStep::Kind::Host, [each] { std::this_thread::sleep_for(each); }});
        std::atomic<bool> done{false};
        std::thread checks([&] {
            while (!done) {
                try {
                    backend.checkHealth();
                } catch (const MetalBackendError &) {
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
        try {
            (void)backend.submitCommandAsync(Command{dispatches, events}).wait();
        } catch (const MetalBackendError &) {
        }
        done = true;
        checks.join();
        require(!backend.healthy() || *value == steps + 1, "a command completed without its work");
        return backend.healthy() ? std::string() : backend.unhealthyReason();
    };
    const std::string progressing = givenUp(8, std::chrono::milliseconds(50));
    require(progressing.empty(),
            "a command whose host steps each ended within the timeout was given up: " + progressing);
    const std::string stalled = givenUp(1, std::chrono::milliseconds(300));
    require(stalled.find("completion timed out") != std::string::npos,
            "a host step longer than the timeout was not given up: " + stalled);
    std::cout << "PASS the watchdog follows a command's host steps\n";
}

// All three timeouts see the last buffer not enqueued. Hold either the GPU
// before the first host step, the work itself or its then, which runs after
// the step returned but before the runner can take up the next one.
void watchdogReportsHostProgress(const std::string &metallibPath) {
    enum class Hold { Before, Work, Then };
    for (const Hold hold : {Hold::Before, Hold::Work, Hold::Then}) {
        MetalBackend backend(metallibPath, kResidencyKeepAliveSeconds, kShortCommandTimeoutSeconds);
        const MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
        const uint32_t count = 1, one = 1;
        const std::vector<ComputeDispatch> dispatches(3, addition(buffer, count, one));
        CommandTicket ticket;
        bool reached = false;
        std::string failure;
        {
            // Release both gates before waiting for the ticket, including
            // when pickup was late or a check threw. The runner owns its
            // captures even if the ticket is abandoned.
            struct Gates {
                SharedEvent before;
                std::promise<void> release;
                ~Gates() {
                    before.signal(1);
                    release.set_value();
                }
            } gates{backend.newSharedEvent(), {}};
            auto entered = std::make_shared<std::promise<void>>();
            const auto block = [entered, released = gates.release.get_future().share()] {
                entered->set_value();
                released.wait();
            };
            std::vector<EventStep> steps;
            if (hold == Hold::Before) steps.push_back({0, gates.before, 1, EventStep::Kind::Wait});
            steps.push_back({1, {}, 0, EventStep::Kind::Host, [=] { if (hold == Hold::Work) block(); },
                             {}, HostStepGpu::Idle, [=] { if (hold == Hold::Then) block(); }});
            steps.push_back({2, {}, 0, EventStep::Kind::Host, [] {}});
            ticket = backend.submitCommandAsync(Command{dispatches, steps});
            reached = hold == Hold::Before ||
                      entered->get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready;
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            try { backend.checkHealth(); }
            catch (const MetalBackendError &error) { failure = error.what(); }
        }
        (void)ticket.wait();
        require(reached, "the host step did not reach its gate");
        const char *progress = hold == Hold::Before ? "last_pickup=0, last_return=0"
                             : hold == Hold::Work ? "last_pickup=1, last_return=0"
                                                  : "last_pickup=1, last_return=1";
        require(failure.find("completion timed out") != std::string::npos &&
                    failure.find("status=not_enqueued") != std::string::npos &&
                    failure.find("host_steps=2") != std::string::npos && failure.find(progress) != std::string::npos,
                "a timeout lost the last host progress: " + failure);
    }
}

// A host step may work longer than Metal's wait limit (supervision::
// kGpuWaitLimit), plain or awake, as an expert load from a slow disk does: the
// command completes, the work after each step sees what the step wrote, and
// the backend stays healthy. Were the work after a step committed with a wait
// for it, Metal would fail that wait and the command ("Caused GPU Timeout
// Error").
void hostStepOutlastsTheGpuWaitLimit(const std::string &metallibPath) {
    constexpr auto kPastLimit = splash::supervision::kGpuWaitLimit + std::chrono::seconds(1);
    MetalBackend backend(metallibPath);
    (void)spinCheck(backend, "an awake host step past Metal's wait limit");
    MetalBuffer buffer = sharedBuffer(backend, sizeof(uint32_t));
    auto *value = static_cast<volatile uint32_t *>(buffer.contents());
    *value = 0;
    const uint32_t count = 1, one = 1;
    const std::vector<ComputeDispatch> dispatches(3, addition(buffer, count, one));
    std::vector<uint32_t> seen;
    const auto slowStep = [&] {
        seen.push_back(uint32_t{*value});
        std::this_thread::sleep_for(kPastLimit);
        *value += 1000;
    };
    const std::vector<EventStep> steps{{1, {}, 0, EventStep::Kind::Host, slowStep},
                                       {2, {}, 0, EventStep::Kind::Host, slowStep, {}, HostStepGpu::Awake}};
    std::string error;
    try {
        (void)backend.submitCommandAsync(Command{dispatches, steps}).wait();
    } catch (const MetalBackendError &caught) {
        error = caught.what();
    }
    require(error.empty() && backend.healthy() && seen == std::vector<uint32_t>{1, 1002} && *value == 2003,
            "a command whose host steps outlasted Metal's wait limit failed or lost their work (value " +
                std::to_string(*value) + "): " + error);
    std::cout << "PASS a host step may outlast Metal's wait limit\n";
}

// A backend destroyed while its runner is blocked on a step, plain or awake
// (the command held on an event past the runner's spin), stops the runner
// within its stop check: the runner gives the step up without running it and
// commits the work after it, so the command drains once the event lets its
// work go, and fails, as its step never ran. It drains at once also when the
// buffer before the step then fails
// without its signal, which an awake step's spin waits for: the runner raised
// it as it gave the step up (else Metal times the wait out after 5 s). Returns
// the longest destruction of the backend.
double blockedHostStepRunnerStops(const std::string &metallibPath) {
    double teardownSeconds = 0.0;
    for (const auto [gpu, fault] : {std::pair{HostStepGpu::Idle, false}, std::pair{HostStepGpu::Idle, true},
                                    std::pair{HostStepGpu::Awake, false}, std::pair{HostStepGpu::Awake, true}}) {
        auto backend = std::make_unique<MetalBackend>(metallibPath);
        if (gpu == HostStepGpu::Awake) (void)spinCheck(*backend, "a stopped runner's awake step");
        MetalBuffer buffer = sharedBuffer(*backend, sizeof(uint32_t));
        auto *value = static_cast<volatile uint32_t *>(buffer.contents());
        *value = 0;
        const uint32_t count = 1, one = 1;
        const std::vector<ComputeDispatch> dispatches(2, addition(buffer, count, one));
        const SharedEvent hold = backend->newSharedEvent();
        bool ran = false;
        const std::vector<EventStep> steps{
            {0, hold, 1, EventStep::Kind::Wait},
            {1, {}, 0, EventStep::Kind::Host, [&] { ran = true; }, {}, gpu}};
        id<MTLCommandBuffer> command = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
        std::string error;
        double drainSeconds = 0.0;
        {
            MethodReplacement signal(command, @selector(encodeSignalEvent:value:),
                                     reinterpret_cast<IMP>(failBeforeFirstHostStep));
            originalSignalEncoding = signal.original;
            MethodReplacement status(command, @selector(status), reinterpret_cast<IMP>(terminalCommandStatus));
            originalCommandStatus = status.original;
            MethodReplacement failure(command, @selector(error), reinterpret_cast<IMP>(failedCommandError));
            originalCommandError = failure.original;
            failFirstHostStep = fault;
            CommandTicket ticket = backend->submitCommandAsync(Command{dispatches, steps});
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            const auto destroying = std::chrono::steady_clock::now();
            backend.reset();
            const auto draining = std::chrono::steady_clock::now();
            teardownSeconds = std::max(teardownSeconds, std::chrono::duration<double>(draining - destroying).count());
            hold.signal(1);
            try {
                (void)ticket.wait();
            } catch (const MetalBackendError &caught) {
                error = caught.what();
            }
            drainSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - draining).count();
        }
        failFirstHostStep = false;
        failedCommand.store(nullptr);
        require(!ran && *value == 2 && drainSeconds < 2.0,
                std::string(fault ? "a stopped runner's command whose buffer failed before its step"
                                  : "a stopped runner's command") +
                    (gpu == HostStepGpu::Awake ? ", awake," : ", plain,") + " ran the step (" +
                    std::to_string(ran) + "), or its work stopped at " +
                    std::to_string(*value) + ", or it drained after " + std::to_string(drainSeconds) + " s");
        require(error.find("host step not run: the backend stopped") != std::string::npos,
                "a command whose step a stopped runner skipped did not fail: " + error);
    }
    std::cout << "PASS a blocked host-step runner stops (" << teardownSeconds * 1e3 << " ms)\n";
    return teardownSeconds;
}

// The runner's stop check comes at least every 10 ms: a backend whose runner
// blocked on a step is destroyed within 0.5 s.
void blockedHostStepRunnerStopsPromptly(const std::string &metallibPath) {
    const double teardown = blockedHostStepRunnerStops(metallibPath);
    require(teardown < 0.5, "destroying a backend whose runner blocked on a step took " + std::to_string(teardown) + " s");
}

void run(const std::string &metallibPath) {
    NSData *libraryData = [NSData dataWithContentsOfFile:
        [NSString stringWithUTF8String:metallibPath.c_str()]];
    TemporaryMetallib temporary;
    NSString *temporaryPath = [NSString stringWithUTF8String:temporary.path.c_str()];
    require([libraryData writeToFile:temporaryPath options:0 error:nullptr],
            "could not copy test metallib");
    MetalBackend backend(temporary.path);
    const auto guardedBytes = backend.memoryStats().allocatedBytes;
    const auto denyOperation = [] {
        throw MetalAllocationError("test host pressure", AllocationFailure::HostPressure);
    };
    backend.setOperationGuard(denyOperation);
    try {
        (void)sharedBuffer(backend, 16384);
        fail("operation guard admitted an allocation");
    } catch (const MetalAllocationError &error) {
        require(error.failure() == AllocationFailure::HostPressure,
                "operation guard lost its failure classification");
    }
    require(backend.healthy() && backend.memoryStats().allocatedBytes == guardedBytes,
            "operation guard leaked memory or poisoned the backend");
    backend.setOperationGuard({});

    NSData *replacement = [@"replaced after library loading"
        dataUsingEncoding:NSUTF8StringEncoding];
    require([replacement writeToFile:temporaryPath
                            options:NSDataWritingAtomic error:nullptr],
            "could not replace temporary metallib");
    // All existing pipeline/dispatch checks below run from the original
    // loaded library even though its former path now contains invalid bytes.
    const auto &capabilities = backend.capabilities();
    require(!capabilities.deviceName.empty(), "device name is empty");
    require(capabilities.physicalMemoryBytes > 0,
            "physical memory capability is missing");
    require(capabilities.recommendedMaxWorkingSetBytes > 0,
            "recommended working set capability is missing");
    require(capabilities.maxBufferLengthBytes > 0,
            "maximum buffer length capability is missing");
    require(capabilities.appleGpuFamily >= 9,
            "Apple GPU family capability is missing");
    require(capabilities.maxThreadgroupMemoryBytes >= 32 * 1024,
            "threadgroup memory capability is insufficient");
    require(capabilities.maxThreadgroupWidth >= 1024,
            "threadgroup thread capability is insufficient");
    const auto probed = splash::metal::probeDeviceCapabilities();
    require(probed.deviceName == capabilities.deviceName &&
                probed.appleGpuFamily == capabilities.appleGpuFamily &&
                probed.macosVersion() == capabilities.macosVersion() &&
                !probed.validationMessage(),
            "the device check read the device differently from the backend");
    // The memory rate is the device class's constant (DeviceCapabilities::classMemoryBytesPerSecond), which the
    // backend and the device check read alike: no start measures it.
    require(capabilities.memoryBytesPerSecond ==
                    splash::DeviceCapabilities::classMemoryBytesPerSecond(capabilities.gpuClass(),
                                                                          capabilities.gpuCoreCount) &&
                probed.memoryBytesPerSecond == capabilities.memoryBytesPerSecond,
            "the device's memory rate is not its class's");
    static_assert(splash::DeviceCapabilities::classMemoryBytesPerSecond(splash::GpuClass::Apple10, 20) ==
                          290'677'085'356ULL &&
                      splash::DeviceCapabilities::classMemoryBytesPerSecond(splash::GpuClass::Apple10, 16) ==
                          290'677'085'356ULL &&
                      splash::DeviceCapabilities::classMemoryBytesPerSecond(splash::GpuClass::Apple9, 10) ==
                          109'553'136'383ULL &&
                      splash::DeviceCapabilities::classMemoryBytesPerSecond(splash::GpuClass::Apple10, 64) ==
                          2 * 450'935'564'252ULL &&
                      splash::DeviceCapabilities::classMemoryBytesPerSecond(splash::GpuClass::Apple11, 0) == 0,
                  "a listed class has its rate, another count its family's scaled, and no count none");
    require(backend.healthy(), "new backend is unhealthy");
    require(BackendInstrumentation::submittedCommands(backend) == 0,
            "new backend has submissions");
    require(BackendInstrumentation::cachedPipelines(backend) == 0,
            "pipeline cache is not empty");

    constexpr uint32_t kElementCount = 64;
    constexpr uint32_t kViewElementCount = kElementCount / 2;
    constexpr uint32_t kIncrement = 7;
    constexpr uint64_t kAllocationBytes =
        sizeof(uint32_t) * kElementCount;

    MetalBuffer base = backend.allocateBuffer(
        kAllocationBytes, BufferStorage::Shared, "metal-backend-test");
    require(base && base.contents(), "shared allocation is not CPU-visible");
    require(base.sizeBytes() == kAllocationBytes,
            "allocation length is unexpected");

    auto stats = backend.memoryStats();
    const uint64_t actualAllocationBytes = stats.allocatedBytes;
    require(actualAllocationBytes >= base.sizeBytes(),
            "actual live allocation bytes were not tracked");
    require(stats.peakAllocatedBytes == actualAllocationBytes,
            "peak allocation bytes were not tracked");
    require(stats.deviceCurrentAllocatedBytes >= actualAllocationBytes,
            "device allocation counter is smaller than backend allocations");
    require(stats.devicePeakAllocatedBytes >=
                stats.deviceCurrentAllocatedBytes,
            "device peak counter is smaller than current allocations");

    auto *values = static_cast<uint32_t *>(base.contents());
    for (uint32_t i = 0; i < kElementCount; ++i) values[i] = i;

    MetalBuffer view = backend.view(
        base, sizeof(uint32_t) * kViewElementCount,
        sizeof(uint32_t) * kViewElementCount);
    require(view.contents() == values + kViewElementCount,
            "view contents pointer has the wrong offset");
    require(view.sameView(backend.view(base, sizeof(uint32_t) * kViewElementCount,
                                      sizeof(uint32_t) * kViewElementCount)) &&
                view.sameView(backend.view(view, 0, view.sizeBytes())) &&
                !view.sameView(base) && !view.sameView(MetalBuffer{}) &&
                MetalBuffer{}.sameView(MetalBuffer{}),
            "buffer view identity does not compare allocation and exact range");
    require(backend.memoryStats().allocatedBytes == actualAllocationBytes,
            "view was counted as a new allocation");

    double lastWallSeconds = 0.0;
    {
        ComputeDispatch dispatch;
        dispatch.pipelineName = "test_add_u32";
        dispatch.buffers.push_back(BufferBinding{0, view});
        dispatch.bytes.push_back(BytesBinding{
            1, &kViewElementCount, sizeof(kViewElementCount)});
        dispatch.bytes.push_back(
            BytesBinding{2, &kIncrement, sizeof(kIncrement)});
        dispatch.threadgroups = {1, 1, 1};
        dispatch.threadsPerThreadgroup = {kViewElementCount, 1, 1};

        backend.setOperationGuard(denyOperation);
        try {
            (void)backend.submit(dispatch);
            fail("operation guard admitted a GPU submission");
        } catch (const MetalAllocationError &error) {
            require(error.failure() == AllocationFailure::HostPressure &&
                        backend.healthy() &&
                        BackendInstrumentation::submittedCommands(backend) == 0,
                    "guarded submission lost its cause or altered the backend");
        }
        backend.setOperationGuard({});

        for (int runIndex = 0; runIndex < 2; ++runIndex) {
            splash::metal::CommandTiming timing;
            if (!runIndex) {
                timing = backend.submit(dispatch);
            } else {
                std::promise<void> completion;
                auto notified = completion.get_future();
                auto ticket = backend.submitCommandAsync(
                    {&dispatch, 1}, [&] { completion.set_value(); });
                rejects(
                    [&] { (void)backend.submit(dispatch); },
                    "Metal backend already has an in-flight command",
                    "a second in-flight command was accepted");
                timing = ticket.wait();
                require(ticket.ready(),
                        "completed async ticket is not ready");
                // Completion is published before the callback runs, so
                // wait() may return first; only the callback's own signal
                // shows the notification was delivered.
                require(notified.wait_for(std::chrono::seconds(5)) ==
                            std::future_status::ready,
                        "async completion notification was not delivered");
            }
            require(std::isfinite(timing.gpuSeconds) &&
                        timing.gpuSeconds >= 0.0,
                    "GPU timing is invalid");
            require(std::isfinite(timing.wallSeconds) &&
                        timing.wallSeconds > 0.0,
                    "wall timing is invalid");
            lastWallSeconds = timing.wallSeconds;
        }
    }

    require(BackendInstrumentation::submittedCommands(backend) == 2,
            "successful submissions were not counted");
    require(BackendInstrumentation::cachedPipelines(backend) == 1,
            "pipeline cache did not reuse the pipeline");
    for (uint32_t i = 0; i < kViewElementCount; ++i) {
        require(values[i] == i, "dispatch wrote before the buffer view");
    }
    for (uint32_t i = kViewElementCount; i < kElementCount; ++i) {
        require(values[i] == i + 2 * kIncrement,
                "dispatch produced an incorrect result");
    }

    {
        ComputeDispatch first;
        first.pipelineName = "test_add_u32";
        first.buffers.push_back(BufferBinding{0, view});
        first.bytes.push_back(BytesBinding{
            1, &kViewElementCount, sizeof(kViewElementCount)});
        first.bytes.push_back(
            BytesBinding{2, &kIncrement, sizeof(kIncrement)});
        first.threadgroups = {1, 1, 1};
        first.threadsPerThreadgroup = {kViewElementCount, 1, 1};
        std::vector<ComputeDispatch> command{first, first};
        (void)backend.submitCommandAsync(command).wait();
        dispatchBindingsStayInline(view);
    }
    require(BackendInstrumentation::submittedCommands(backend) == 3,
            "explicit operation list did not use one command buffer");
    for (uint32_t i = kViewElementCount; i < kElementCount; ++i) {
        require(values[i] == i + 4 * kIncrement,
                "multi-dispatch command produced an incorrect result");
    }

    rejects(
        [&] { (void)backend.view(base, base.sizeBytes(), 1); },
        "Metal buffer view is out of range", "out-of-range view was accepted");

    ComputeDispatch missingPipeline;
    missingPipeline.pipelineName = "does_not_exist";
    rejects(
        [&] { (void)backend.submit(missingPipeline); },
        "missing Metal function: does_not_exist", "missing pipeline was accepted");
    {
        // A binding takes one of the argument table's 31 entries of its own.
        ComputeDispatch rebound;
        rebound.pipelineName = "test_add_u32";
        rebound.buffers = {{0, view}};
        rebound.bytes = {{0, &kIncrement, sizeof(kIncrement)}};
        rejects(
            [&] { (void)backend.submit(rebound); },
            "duplicate compute binding index", "a binding index bound twice was accepted");
        rebound.bytes = {{31, &kIncrement, sizeof(kIncrement)}};
        rejects(
            [&] { (void)backend.submit(rebound); },
            "compute binding index exceeds the argument table",
            "a binding index past the argument table was accepted");
    }
    require(backend.healthy(),
            "a descriptor error incorrectly poisoned the backend");
    require(backend.unhealthyReason().empty(),
            "healthy backend has an unhealthy reason");
    require(BackendInstrumentation::submittedCommands(backend) == 3,
            "failed pre-commit dispatch was counted as submitted");
    require(BackendInstrumentation::cachedPipelines(backend) == 1,
            "failed pipeline lookup polluted the cache");

    base = MetalBuffer{};
    require(backend.memoryStats().allocatedBytes == actualAllocationBytes,
            "a live view did not retain its base allocation");
    view = MetalBuffer{};
    stats = backend.memoryStats();
    require(stats.allocatedBytes == 0,
            "released allocation remains in live byte accounting");
    require(stats.peakAllocatedBytes == actualAllocationBytes,
            "peak allocation accounting changed after release");
    require(stats.devicePeakAllocatedBytes >=
                stats.deviceCurrentAllocatedBytes,
            "device peak allocation accounting regressed");
    // Restarted, both peaks are what is allocated now.
    backend.restartPeaks();
    stats = backend.memoryStats();
    require(stats.peakAllocatedBytes == 0 &&
                stats.devicePeakAllocatedBytes == stats.deviceCurrentAllocatedBytes,
            "restarted peaks kept a released allocation");

    MetalBuffer privateBuffer = backend.allocateBuffer(
        16, BufferStorage::Private, "private-test");
    require(privateBuffer.contents() == nullptr,
            "private allocation unexpectedly exposed CPU contents");
    require(privateBuffer.sameView(backend.view(privateBuffer, 0, 16)) &&
                !privateBuffer.sameView(backend.view(privateBuffer, 0, 8)),
            "private buffer view identity depended on CPU visibility");
    privateBuffer = MetalBuffer{};
    require(backend.memoryStats().allocatedBytes == 0,
            "private allocation release was not tracked");

    bindingRunsKeepOffsets(backend);
    indirectGridsRunTheWrittenGrid(backend);
    require(capabilities.gpuCoreCount >= 1 && capabilities.gpuCoreCount <= 4096,
            "GPU core count was not read from the IORegistry");
    require(capabilities.meetsMinimumMacos(),
            "the running macOS version was not recorded");

    std::cout << "PASS MetalBackend device=\"" << capabilities.deviceName
              << "\" apple_gpu_family=" << capabilities.appleGpuFamily
              << " gpu_core_count=" << capabilities.gpuCoreCount
              << " macos=" << capabilities.macosVersion()
              << " recommended_working_set="
              << capabilities.recommendedMaxWorkingSetBytes
              << " last_wall_seconds=" << lastWallSeconds << '\n';
}

// A command buffer that failed for want of GPU memory says so in its error
// (MTLCommandBufferErrorDomain, MTLCommandBufferErrorOutOfMemory), which the
// error a ticket throws carries (MetalBackendError::outOfMemory) for the
// engine's start failure and its failure code; no other error does.
void testACommandOutOfMemoryIsClassed() {
    using splash::metal::commandOutOfMemory;
    require(commandOutOfMemory([NSError errorWithDomain:MTLCommandBufferErrorDomain
                                                   code:MTLCommandBufferErrorOutOfMemory
                                               userInfo:nil]),
            "a command buffer's want of GPU memory was not classed");
    require(!commandOutOfMemory([NSError errorWithDomain:MTLCommandBufferErrorDomain
                                                    code:MTLCommandBufferErrorTimeout
                                                userInfo:nil]) &&
                !commandOutOfMemory([NSError errorWithDomain:NSPOSIXErrorDomain
                                                        code:MTLCommandBufferErrorOutOfMemory
                                                    userInfo:nil]) &&
                !commandOutOfMemory(nil),
            "a command buffer failure of another kind was classed as out of memory");
    require(MetalBackendError("Metal command 1 failed", true).outOfMemory() &&
                !MetalBackendError("Metal command 1 failed").outOfMemory(),
            "a backend error did not keep whether its command ran out of GPU memory");
    std::cout << "PASS a command out of GPU memory is classed\n";
}

// The test library every test loads: main's first argument.
std::string metallib;

// Tests of what the backend does, its threads' interplay among it, which
// test-sanitizers-metal also runs under ThreadSanitizer.
std::span<const splash::test::TestCase> behaviourTests() {
    static constexpr splash::test::TestCase kTests[] = {
        {"testACommandOutOfMemoryIsClassed", [] { testACommandOutOfMemoryIsClassed(); }},
        {"completionDoesNotWaitForMemoryTelemetry", [] { completionDoesNotWaitForMemoryTelemetry(metallib); }},
        {"terminalCommandRecovers", [] { terminalCommandRecovers(metallib, false); }},
        {"terminalCommandRecoversFailedAtCommit", [] { terminalCommandRecovers(metallib, false, true); }},
        {"terminalCommandRecoversFailed", [] { terminalCommandRecovers(metallib, true); }},
        {"pendingCommandStillTimesOut", [] { pendingCommandStillTimesOut(metallib); }},
        {"synchronousWaitObeysTheWatchdog", [] { synchronousWaitObeysTheWatchdog(metallib); }},
        {"abandonedTicketReturnsAfterTheWatchdog", [] { abandonedTicketReturnsAfterTheWatchdog(metallib); }},
        {"stopRefusesSubmission", [] { stopRefusesSubmission(metallib); }},
        {"shutdownInterruptsACommandWait", [] { shutdownInterruptsACommandWait(metallib); }},
        {"shutdownInterruptsATailWait", [] { shutdownInterruptsATailWait(metallib); }},
        {"shutdownLeavesTicketTeardownToTheCommand", [] { shutdownLeavesTicketTeardownToTheCommand(metallib); }},
        {"shutdownSparesACommandThatCompletes", [] { shutdownSparesACommandThatCompletes(metallib); }},
        {"dispatchProfilingCoversEveryCommand", [] { dispatchProfilingCoversEveryCommand(metallib); }},
        {"retainsReorderedViews", [] { retainsReorderedViews(metallib); }},
        {"preparedPipelinesCompileAhead", [] { preparedPipelinesCompileAhead(metallib); }},
        {"functionConstantsSpecializePipelines", [] { functionConstantsSpecializePipelines(metallib); }},
        {"pipelinesCreatedTogether", [] { pipelinesCreatedTogether(metallib); }},
        {"buffersStayResident", [] { buffersStayResident(metallib); }},
        {"infiniteKeepAliveHoldsResidency", [] { infiniteKeepAliveHoldsResidency(metallib); }},
        {"releasedMemory", [] { releasedMemory(metallib); }},
        {"reservedMemory", [] { reservedMemory(metallib); }},
        {"wrappedMemory", [] { wrappedMemory(metallib); }},
        {"allocationCap", [] { allocationCap(metallib); }},
        {"destroyedBufferLeavesTheDeviceCount", [] { destroyedBufferLeavesTheDeviceCount(metallib); }},
        {"sharedEventNotifies", [] { sharedEventNotifies(metallib); }},
        {"eventSteps", [] { eventSteps(metallib); }},
        {"eventPairsRunInOrder", [] { eventPairsRunInOrder(metallib); }},
        {"malformedEventStepsRefused", [] { malformedEventStepsRefused(metallib); }},
        {"failedBufferStillSignals", [] { failedBufferStillSignals(metallib); }},
        {"firstCommandWithAnAwakeHostStep", [] { (void)firstCommandWithAnAwakeHostStep(metallib); }},
        {"hostSteps", [] { (void)hostSteps(metallib); }},
        {"hostStepSpinFallsBack", [] { hostStepSpinFallsBack(metallib); }},
        {"hostStepSpinEndedEarlyDecidesNothing", [] { hostStepSpinEndedEarlyDecidesNothing(metallib); }},
        {"pipelinesCreatedWhileServingAreCounted", [] { pipelinesCreatedWhileServingAreCounted(metallib); }},
        {"hostStepCheckSpinsOutlastTheirRelease", [] { hostStepCheckSpinsOutlastTheirRelease(metallib); }},
        {"earlyBuffersRunWhileTheRestEncodes", [] { earlyBuffersRunWhileTheRestEncodes(metallib); }},
        {"commandInTwoParts", [] { commandInTwoParts(metallib); }},
        {"commandTails", [] { commandTails(metallib); }},
        {"continuationReadsTheHeldTail", [] { continuationReadsTheHeldTail(metallib); }},
        {"unbuiltSecondPartLeavesTheFirstAlone", [] { unbuiltSecondPartLeavesTheFirstAlone(metallib); }},
        {"encodingFailureAfterACommit", [] { encodingFailureAfterACommit(metallib); }},
        {"tailMetalCannotEncodeIsLeftOut", [] { tailMetalCannotEncodeIsLeftOut(metallib); }},
        {"throwingHostStepFailsItsCommand", [] { throwingHostStepFailsItsCommand(metallib); }},
        {"failedCommandRunsNoLaterHostStep", [] { failedCommandRunsNoLaterHostStep(metallib); }},
        {"hostStepThen", [] { hostStepThen(metallib); }},
        {"hostStepBesideDispatches", [] { hostStepBesideDispatches(metallib); }},
        {"snapshotAmongBesideDispatches", [] { snapshotAmongBesideDispatches(metallib); }},
        {"besideDispatchesUseNoLineTheStepWrites", [] { besideDispatchesUseNoLineTheStepWrites(metallib); }},
        {"failedBesideBufferSkipsLaterSteps", [] { failedBesideBufferSkipsLaterSteps(metallib); }},
        {"hostStepAfterALongWait", [] { (void)hostStepAfterALongWait(metallib); }},
        {"watchdogFollowsHostSteps", [] { watchdogFollowsHostSteps(metallib); }},
        {"watchdogReportsHostProgress", [] { watchdogReportsHostProgress(metallib); }},
        {"hostStepOutlastsTheGpuWaitLimit", [] { hostStepOutlastsTheGpuWaitLimit(metallib); }},
        {"blockedHostStepRunnerStops", [] { (void)blockedHostStepRunnerStops(metallib); }},
        {"allocationDoesNotRequestResidency", [] { allocationDoesNotRequestResidency(metallib); }},
        {"residencyRacesTheHeartbeat", [] { residencyRacesTheHeartbeat(metallib); }},
        {"residencyEndsWithoutBlits", [] { residencyEndsWithoutBlits(metallib); }},
        {"residencyReturnsRemovedBuffers", [] { residencyReturnsRemovedBuffers(metallib); }},
        {"buffersReachedThroughTables", [] { buffersReachedThroughTables(metallib); }},
        {"addressTables", [] { addressTables(metallib); }},
        {"tablesBringWhatTheyReach", [] { tablesBringWhatTheyReach(metallib); }},
        {"encodersDeclareEachUseOnce", [] { encodersDeclareEachUseOnce(metallib); }},
        {"run", [] { run(metallib); }},
    };
    return kTests;
}

// Tests that bound the host-step runner's times on the wall clock, which
// ThreadSanitizer's instrumentation of the runner lengthens.
std::span<const splash::test::TestCase> latencyTests() {
    static constexpr splash::test::TestCase kTests[] = {
        {"hostStepsResumePromptly", [] { hostStepsResumePromptly(metallib); }},
        {"firstCommandSpinsThroughItsAwakeHostStep", [] { firstCommandSpinsThroughItsAwakeHostStep(metallib); }},
        {"hostStepAfterALongWaitIsTakenUpPromptly", [] { hostStepAfterALongWaitIsTakenUpPromptly(metallib); }},
        {"blockedHostStepRunnerStopsPromptly", [] { blockedHostStepRunnerStopsPromptly(metallib); }},
        {"awakeHostStepsBesideLongWorkResumePromptly", [] { awakeHostStepsBesideLongWorkResumePromptly(metallib); }},
    };
    return kTests;
}

}  // namespace

int main(int argc, char *argv[]) {
    @autoreleasepool {
        if (argc < 2) {
            std::cerr << "usage: metal_backend_test <test.metallib> [--list] [--filter substring[,substring...]]\n";
            return 2;
        }
        metallib = argv[1];
        argv[1] = argv[0];
        const splash::test::TestGroup groups[] = {{"behaviour", behaviourTests()}, {"latency", latencyTests()}};
        return splash::test::runTests("metal-backend", groups, argc - 1, argv + 1);
    }
}
