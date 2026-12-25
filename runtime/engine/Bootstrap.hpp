#pragma once

#include "AwakeClock.hpp"
#include "engine/MemoryControl.hpp"
#include "engine/NativeRuntime.hpp"
#include "engine/RuntimeResources.hpp"
#include "engine/Status.hpp"
#include "engine/ThermalState.hpp"
#include "model/ResidentDecoder.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace splash::engine {

using ResidentModel = model::ResidentDecoder;

enum class RuntimeBootstrapStage {
    ResourceAssembly,
    ModelCreation,
    MaximumPrefill,
    PrefillRowClasses,
    DecodeWarmup,
    CompositeStateRestore,
    AneFfnSetUp,
    MemoryAudit,
    Ready,
};

[[nodiscard]] std::string_view runtimeBootstrapStageName(
    RuntimeBootstrapStage stage);

// At stage Ready after a successful bootstrap.
struct RuntimeBootstrapReport {
    RuntimeBootstrapStage stage = RuntimeBootstrapStage::ResourceAssembly;
    // The step that failed; empty past resource assembly.
    std::optional<RuntimeResourceStage> resourceStage;
    protocol::StartFailureKind kind = protocol::StartFailureKind::Internal;
    std::string message;
    WarmupReport warmup;
    MemoryAuditResult memoryAudit;
    std::string budgetDescription;
    // Set where the start was refused for want of memory or context.
    std::optional<protocol::StartShortfall> shortfall;

    [[nodiscard]] std::string describe() const;
};

class RuntimeBootstrapError final : public std::runtime_error {
public:
    explicit RuntimeBootstrapError(RuntimeBootstrapReport report);
    explicit RuntimeBootstrapError(const RuntimeResourcesError &error);

    [[nodiscard]] const RuntimeBootstrapReport &report() const noexcept {
        return report_;
    }

private:
    RuntimeBootstrapReport report_;
};

[[nodiscard]] protocol::StartFailedEvent startFailedEvent(
    const RuntimeBootstrapReport &report);

// Bounds the retries of temporary allocation failures; a failure at a later stage than the last opens a new window.
class StartupRetryWindow final {
public:
    using Clock = AwakeClock;

    explicit StartupRetryWindow(Clock::duration length) noexcept
        : length_(length) {}

    // Nothing when the failure is not temporary or its window has closed.
    [[nodiscard]] std::optional<Clock::time_point>
    retryUntil(const RuntimeBootstrapReport &failure, Clock::time_point now);

private:
    Clock::duration length_;
    std::optional<Clock::time_point> deadline_;
    // How far the failure that opened the window got.
    std::pair<RuntimeBootstrapStage, std::optional<RuntimeResourceStage>>
        reached_;
};

// The interval between retries within supervision::kStartRetryWindow.
inline constexpr auto kStartupMemoryRecoveryPoll = std::chrono::seconds(1);

[[nodiscard]] protocol::ProtocolLimits
protocolLimitsFor(const model::ModelCapabilities &capabilities,
                  uint32_t maxContext) noexcept;

[[nodiscard]] protocol::ReadyEvent readyEventFor(
    const model::ModelDescriptor &model, const EngineConfig &engine,
    const protocol::ProtocolLimits &limits, uint32_t lanes);

struct RuntimeBootstrapConfig {
    RuntimeResourcesConfig resources;
    // A zero engine maxContext takes what the memory plan holds; a larger one than that fails the bootstrap.
    NativeLoopConfig nativeLoop;
};

using ActualMemoryReporter = std::function<ActualMemoryReport()>;
using WarmupProgress = std::function<void(const protocol::WarmingEvent &)>;

// The serving runtime. Everything that can refuse a start runs in start(), nothing after Ready.
class ServingRuntime final {
public:
    // loopMaxTick: the transport's longest loop tick; std::invalid_argument without it.
    [[nodiscard]] static std::unique_ptr<ServingRuntime> start(
        RuntimeBootstrapConfig config,
        NativeRuntime::ByteSink output,
        std::function<double()> loopMaxTick);

    // `setUp` gets the largest prefill's GPU milliseconds and returns the rows of one more prefill.
    [[nodiscard]] static RuntimeBootstrapReport requireWarmup(
        const EngineMemoryPlan &memoryPlan,
        std::span<const uint32_t> prefillRowClasses,
        model::RuntimeModel &modelRuntime,
        KvPool &kvPool,
        WarmupProgress progress,
        ActualMemoryReporter memoryReporter,
        const std::function<uint32_t(double gpuMilliseconds)> &setUp = {});

    ServingRuntime(const ServingRuntime &) = delete;
    ServingRuntime &operator=(const ServingRuntime &) = delete;
    ~ServingRuntime();

    [[nodiscard]] RuntimeResources &resources() noexcept {
        return *resources_;
    }
    [[nodiscard]] model::RuntimeModel &modelRuntime() noexcept { return *model_; }
    [[nodiscard]] NativeRuntime &nativeLoop() noexcept {
        return *nativeLoop_;
    }

    // Sends Ready and begins serving; a throw must end the process, as StartFailed is invalid after Ready.
    void announceReady();

    // Runs at a command-free point.
    [[nodiscard]] bool controlPass(MemoryPressure pressure) {
        sampleThermalState();
        resources_->cache().keepDiskLimit();
        return memoryControl_.run(pressure);
    }
private:
    ServingRuntime(std::unique_ptr<RuntimeResources> resources,
                   std::unique_ptr<model::RuntimeModel> modelRuntime,
                   std::unique_ptr<NativeRuntime> nativeLoop,
                   protocol::ReadyEvent ready, RuntimeBootstrapReport report,
                   std::function<double()> loopMaxTick);

    [[nodiscard]] std::string statusJson();

    // Polled by the control pass; logs a change.
    void sampleThermalState();

    // Reverse destruction order is loop -> modelRuntime -> resources.
    std::unique_ptr<RuntimeResources> resources_;
    std::unique_ptr<model::RuntimeModel> model_;
    std::unique_ptr<NativeRuntime> nativeLoop_;
    MemoryControl memoryControl_;
    protocol::ReadyEvent ready_;
    RuntimeBootstrapReport report_;
    ThermalStateReporter thermalState_;
    std::function<double()> loopMaxTick_;
};

}  // namespace splash::engine
