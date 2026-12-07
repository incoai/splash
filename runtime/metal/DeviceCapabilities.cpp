#include "metal/DeviceCapabilities.hpp"

#include "metal/abi/ExecutionGeometry.h"

#include <algorithm>
#include <string>

namespace splash {
namespace {

// The widest threadgroups the kernels dispatch: the vocabulary groups of a
// sampled row and the staged norm.
constexpr uint64_t kWidestThreadgroup = std::max(SPLASH_TARGET_VOCABULARY_THREADS, SPLASH_STAGED_NORM_THREADS);
static_assert(kWidestThreadgroup == 1024, "name the width in the reason");

} // namespace

std::string DeviceCapabilities::macosVersion() const {
    return std::to_string(macosMajor) + '.' + std::to_string(macosMinor) + '.' +
           std::to_string(macosPatch);
}

std::optional<std::string> DeviceCapabilities::validationError() const {
#if defined(__APPLE__)
    // As at startup, the operating system is checked before the device.
    if (!meetsMinimumMacos()) return "macos_26_4_required";
#endif
    if (!physicalMemoryBytes) return "physical_memory_unavailable";
    if (!recommendedMaxWorkingSetBytes) {
        return "recommended_working_set_unavailable";
    }
    if (recommendedMaxWorkingSetBytes > physicalMemoryBytes) {
        return "recommended_working_set_exceeds_physical_memory";
    }
    if (!maxBufferLengthBytes) return "max_buffer_length_unavailable";
#if defined(__APPLE__)
    if (appleGpuFamily < kMinimumAppleGpuFamily) return "apple_gpu_family_9_required";
#endif
    if (maxThreadgroupMemoryBytes < 32 * 1024) {
        return "threadgroup_memory_below_32_kib";
    }
    if (maxThreadgroupWidth < kWidestThreadgroup) {
        return "threadgroup_width_below_1024";
    }
#if defined(__APPLE__)
    if (!hasUnifiedMemory) return "unified_memory_required";
#else
    // Every shared-path buffer is host-visible, so a discrete card serves from
    // its host-visible heaps (its local heaps refuse a map like Metal's
    // private storage); only a device with no host-visible memory is refused.
    if (!hostVisibleBytes) return "unified_memory_required";
#endif
    return std::nullopt;
}

std::optional<std::string> DeviceCapabilities::validationMessage() const {
    const std::optional<std::string> error = validationError();
    if (!error) return std::nullopt;
#if defined(__APPLE__)
    // People know their chip, not its GPU family.
    static_assert(kMinimumAppleGpuFamily == 9, "name the family's first chip");
    const std::string family =
        appleGpuFamily ? "Apple GPU family " + std::to_string(appleGpuFamily)
                       : "no known Apple GPU family";
    return "Splash needs Apple GPU family " +
           std::to_string(kMinimumAppleGpuFamily) +
           " or newer (M3 or later) on macOS " +
           std::to_string(kMinimumMacosMajor) + '.' +
           std::to_string(kMinimumMacosMinor) + " or newer; this Mac has " +
           deviceName + " (" + family + ") on macOS " + macosVersion() + " (" +
           *error + ')';
#else
    return "Splash needs a Vulkan device with 32 KiB of shared memory, "
           "1024-wide threadgroups and unified (host-visible) memory; this "
           "host has " + deviceName + " (" + *error + ')';
#endif
}

} // namespace splash
