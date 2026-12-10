// The Vulkan implementation of the MetalBackend ABI on Linux; see
// VulkanBackend.hpp for the mapping. Link-time cost is none: the loader is
// dlopen'd so hosts need only libvulkan.so.1 and an ICD.

#include "VulkanBackend.hpp"

#if !defined(__APPLE__)

#include "AwakeClock.hpp"
#include "StderrLine.hpp"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <thread>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

namespace splash::metal {

namespace {

[[noreturn]] void vkError(const std::string &what, VkResult result) {
  throw MetalBackendError(what + " (VkResult " + std::to_string(result) + ")");
}

void vkCheck(VkResult result, const std::string &what) {
  if (result != VK_SUCCESS) vkError(what, result);
}

} // namespace

SharedEventQueue::SharedEventQueue()
    : worker([this] {
        std::unique_lock lock(mutex);
        for (;;) {
          ready.wait(lock, [&] { return stopping || !callbacks.empty(); });
          if (stopping && callbacks.empty()) return;
          auto callback = std::move(callbacks.front());
          callbacks.pop_front();
          lock.unlock();
          callback();
          lock.lock();
        }
      }) {}

SharedEventQueue::~SharedEventQueue() {
  {
    std::lock_guard lock(mutex);
    stopping = true;
  }
  ready.notify_all();
  worker.join();
}

void SharedEventQueue::post(std::function<void()> callback) {
  {
    std::lock_guard lock(mutex);
    callbacks.push_back(std::move(callback));
  }
  ready.notify_one();
}

// ---------------------------------------------------------------- impl

VulkanImpl::VulkanImpl(std::string path, double keepAlive, double timeout)
    : libraryPath(std::move(path)),
      keepAliveSeconds(keepAlive),
      commandTimeoutSeconds(timeout) {
  library = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!library) library = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
  if (!library)
    throw MetalBackendError("no Vulkan driver is installed (libvulkan.so.1: " +
                            std::string(dlerror() ? dlerror() : "not found") + ")");
  const auto global = [&](const char *name) {
    return reinterpret_cast<PFN_vkVoidFunction>(dlsym(library, name));
  };
  vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(global("vkGetInstanceProcAddr"));
  if (!vkGetInstanceProcAddr) throw MetalBackendError("libvulkan.so.1 has no vkGetInstanceProcAddr");
  const auto instanceFn = [&](const char *name) {
    auto fn = reinterpret_cast<PFN_vkVoidFunction>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, name));
    if (!fn) fn = global(name);
    if (!fn) throw MetalBackendError(std::string("Vulkan entry point missing: ") + name);
    return fn;
  };
#define VK_LOAD(name) name = reinterpret_cast<PFN_##name>(instanceFn(#name))
  VK_LOAD(vkCreateInstance);
  VK_LOAD(vkDestroyInstance);
  VK_LOAD(vkEnumeratePhysicalDevices);
  VK_LOAD(vkGetPhysicalDeviceProperties);
  VK_LOAD(vkGetPhysicalDeviceProperties2);
  VK_LOAD(vkGetPhysicalDeviceMemoryProperties);
  VK_LOAD(vkGetPhysicalDeviceQueueFamilyProperties);
  VK_LOAD(vkGetPhysicalDeviceFeatures2);
  VK_LOAD(vkCreateDevice);
  VK_LOAD(vkGetDeviceProcAddr);
#undef VK_LOAD

  VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  application.pApplicationName = "splash";
  application.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  instanceInfo.pApplicationInfo = &application;
  VkResult result = vkCreateInstance(&instanceInfo, nullptr, &instance);
  if (result == VK_ERROR_INCOMPATIBLE_DRIVER)
    throw MetalBackendError("no Vulkan driver is installed (no ICD enumerated)");
  vkCheck(result, "vkCreateInstance failed");

  const auto deviceFn = [&](const char *name) {
    auto fn = reinterpret_cast<PFN_vkVoidFunction>(vkGetDeviceProcAddr(device, name));
    if (!fn)
      fn = reinterpret_cast<PFN_vkVoidFunction>(vkGetInstanceProcAddr(instance, name));
    if (!fn) fn = global(name);
    if (!fn) throw MetalBackendError(std::string("Vulkan entry point missing: ") + name);
    return fn;
  };
  // Device functions resolve after vkCreateDevice below; the few needed
  // during setup resolve through the instance path.
  const auto setupFn = [&](const char *name) {
    auto fn = reinterpret_cast<PFN_vkVoidFunction>(vkGetInstanceProcAddr(instance, name));
    if (!fn) fn = global(name);
    if (!fn) throw MetalBackendError(std::string("Vulkan entry point missing: ") + name);
    return fn;
  };
  vkGetPhysicalDeviceProperties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(setupFn("vkGetPhysicalDeviceProperties"));
  vkGetPhysicalDeviceMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
      setupFn("vkGetPhysicalDeviceMemoryProperties"));

  uint32_t deviceCount = 0;
  vkCheck(vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr), "vkEnumeratePhysicalDevices failed");
  if (!deviceCount) throw MetalBackendError("no Vulkan device is available (no GPU or ICD device)");
  std::vector<VkPhysicalDevice> devices(deviceCount);
  vkCheck(vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data()),
          "vkEnumeratePhysicalDevices failed");

  // The device is a choice, not the enumeration's first: SPLASH_VULKAN_DEVICE
  // pins an index or a name substring, otherwise the best class wins —
  // discrete, then integrated, then virtual, then CPU.
  const char *const devicePin = getenv("SPLASH_VULKAN_DEVICE");
  auto computeFamily = [&](VkPhysicalDevice candidate) -> int {
    uint32_t familyCount = 0;
    auto families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        setupFn("vkGetPhysicalDeviceQueueFamilyProperties"));
    families(candidate, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(familyCount);
    families(candidate, &familyCount, queueFamilies.data());
    for (uint32_t family = 0; family < familyCount; ++family)
      if (queueFamilies[family].queueFlags & VK_QUEUE_COMPUTE_BIT) return family;
    return -1;
  };
  auto deviceClass = [](VkPhysicalDeviceType type) -> int {
    switch (type) {
      case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 3;
      case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 2;
      case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 1;
      default: return 0;
    }
  };
  VkPhysicalDeviceProperties candidateProperties{};
  physicalDevice = VK_NULL_HANDLE;
  int bestClass = -1;
  for (const VkPhysicalDevice candidate : devices) {
    const int family = computeFamily(candidate);
    if (family < 0) continue;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(candidate, &props);
    if (devicePin) {
      bool match = false;
      try {
        match = devices[std::stoul(devicePin)] == candidate;
      } catch (...) {
        match = std::string(props.deviceName).find(devicePin) != std::string::npos;
      }
      if (!match) continue;
    }
    const int cls = deviceClass(props.deviceType);
    if (physicalDevice && cls <= bestClass) continue;
    physicalDevice = candidate;
    queueFamily = family;
    bestClass = cls;
    candidateProperties = props;
  }
  if (!physicalDevice)
    throw MetalBackendError(devicePin ? "no Vulkan device matches SPLASH_VULKAN_DEVICE"
                                      : "no Vulkan device has a compute queue");
  {
    std::ostringstream line;
    line << "splash-vulkan: device " << candidateProperties.deviceName;
    writeStderrLine(line.str());
  }

  // Buffer device addresses, for Addressed buffers and their tables; an
  // allocation that needs one on a device without it is refused, the rest
  // still run.
  VkPhysicalDeviceVulkan11Features features11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  auto features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      setupFn("vkGetPhysicalDeviceFeatures2"));
  features.pNext = &features11;
  features11.pNext = &features12;
  if (features2) features2(physicalDevice, &features);
  deviceAddresses = features12.bufferDeviceAddress == VK_TRUE;

  float priority = 1.0f;
  VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  queueInfo.queueFamilyIndex = queueFamily;
  queueInfo.queueCount = 1;
  queueInfo.pQueuePriorities = &priority;
  VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  deviceInfo.queueCreateInfoCount = 1;
  deviceInfo.pQueueCreateInfos = &queueInfo;
  // The kernels' arithmetic types: 16-bit storage elements (the bf16 layouts
  // match Metal byte for byte) and 64-bit offsets for the GDN state cells.
  VkPhysicalDeviceFeatures enabled{};
  enabled.shaderInt16 = features.features.shaderInt16;
  enabled.shaderInt64 = features.features.shaderInt64;
  deviceInfo.pEnabledFeatures = &enabled;
  VkPhysicalDeviceVulkan11Features enabled11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  enabled11.storageBuffer16BitAccess = features11.storageBuffer16BitAccess;
  VkPhysicalDeviceVulkan12Features enabled12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  enabled12.bufferDeviceAddress = deviceAddresses ? VK_TRUE : VK_FALSE;
  // The params UBOs are packed C structs; scalar layout is what makes their
  // member offsets the struct's, which every kernel's Params block assumes.
  enabled12.scalarBlockLayout = features12.scalarBlockLayout;
  deviceInfo.pNext = &enabled11;
  enabled11.pNext = &enabled12;
  vkCheck(vkCreateDevice(physicalDevice, &deviceInfo, nullptr, &device), "vkCreateDevice failed");

#define VK_LOAD_DEV(name) name = reinterpret_cast<PFN_##name>(deviceFn(#name))
  VK_LOAD_DEV(vkDestroyDevice);
  VK_LOAD_DEV(vkGetDeviceQueue);
  VK_LOAD_DEV(vkDeviceWaitIdle);
  VK_LOAD_DEV(vkCreateBuffer);
  VK_LOAD_DEV(vkDestroyBuffer);
  VK_LOAD_DEV(vkGetBufferMemoryRequirements);
  VK_LOAD_DEV(vkAllocateMemory);
  VK_LOAD_DEV(vkFreeMemory);
  VK_LOAD_DEV(vkBindBufferMemory);
  VK_LOAD_DEV(vkMapMemory);
  VK_LOAD_DEV(vkUnmapMemory);
  VK_LOAD_DEV(vkCreateShaderModule);
  VK_LOAD_DEV(vkDestroyShaderModule);
  VK_LOAD_DEV(vkCreateDescriptorSetLayout);
  VK_LOAD_DEV(vkDestroyDescriptorSetLayout);
  VK_LOAD_DEV(vkCreatePipelineLayout);
  VK_LOAD_DEV(vkDestroyPipelineLayout);
  VK_LOAD_DEV(vkCreateComputePipelines);
  VK_LOAD_DEV(vkDestroyPipeline);
  VK_LOAD_DEV(vkCreateDescriptorPool);
  VK_LOAD_DEV(vkDestroyDescriptorPool);
  VK_LOAD_DEV(vkAllocateDescriptorSets);
  VK_LOAD_DEV(vkUpdateDescriptorSets);
  VK_LOAD_DEV(vkCreateCommandPool);
  VK_LOAD_DEV(vkDestroyCommandPool);
  VK_LOAD_DEV(vkAllocateCommandBuffers);
  VK_LOAD_DEV(vkFreeCommandBuffers);
  VK_LOAD_DEV(vkBeginCommandBuffer);
  VK_LOAD_DEV(vkEndCommandBuffer);
  VK_LOAD_DEV(vkCmdBindPipeline);
  VK_LOAD_DEV(vkCmdBindDescriptorSets);
  VK_LOAD_DEV(vkCmdDispatch);
  VK_LOAD_DEV(vkCmdDispatchIndirect);
  VK_LOAD_DEV(vkCmdPipelineBarrier);
  VK_LOAD_DEV(vkQueueSubmit);
  VK_LOAD_DEV(vkCreateFence);
  VK_LOAD_DEV(vkDestroyFence);
  VK_LOAD_DEV(vkWaitForFences);
  VK_LOAD_DEV(vkGetFenceStatus);
  if (deviceAddresses) VK_LOAD_DEV(vkGetBufferDeviceAddress);
#undef VK_LOAD_DEV

  vkGetDeviceQueue(device, queueFamily, 0, &queue);
  vkGetPhysicalDeviceProperties(physicalDevice, &properties);
  capabilities.deviceName = properties.deviceName;
  capabilities.maxThreadgroupWidth = properties.limits.maxComputeWorkGroupInvocations;
  capabilities.maxThreadgroupMemoryBytes = properties.limits.maxComputeSharedMemorySize;
  capabilities.maxBufferLengthBytes = properties.limits.maxStorageBufferRange;
  vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);
  // The host's RAM is the device memory a software device shares and the
  // backing a real device's working set competes for.
  const long pages = sysconf(_SC_PHYS_PAGES), pageSize = sysconf(_SC_PAGESIZE);
  capabilities.physicalMemoryBytes =
      pages > 0 && pageSize > 0 ? static_cast<uint64_t>(pages) * pageSize : 0;
  // A device is "unified" when all of its device-local memory is host-visible,
  // as llvmpipe and Honeykrisp report and as a discrete card offers only with
  // the full BAR resizable: every device-local heap needs a host-visible type.
  // A heap without one (a card's non-Resizable BAR region) refuses like
  // Metal's, until a staging path exists.
  uint64_t deviceLocalBytes = 0, hostVisibleBytes = 0;
  bool unified = true;
  for (uint32_t heap = 0; heap < memoryProperties.memoryHeapCount; ++heap) {
    bool hostVisible = false;
    for (uint32_t type = 0; type < memoryProperties.memoryTypeCount; ++type) {
      if (memoryProperties.memoryTypes[type].heapIndex == heap &&
          (memoryProperties.memoryTypes[type].propertyFlags &
           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
        hostVisible = true;
    }
    if (hostVisible) hostVisibleBytes += memoryProperties.memoryHeaps[heap].size;
    if (!(memoryProperties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
      continue;
    deviceLocalBytes += memoryProperties.memoryHeaps[heap].size;
    if (!hostVisible) unified = false;
  }
  capabilities.hasUnifiedMemory = unified;
  capabilities.hostVisibleBytes = hostVisibleBytes;
  // A unified device's working set is its share of host memory or, when it is
  // also device-local, its local heaps; a discrete card's is what its
  // host-visible heaps hold, where the shared-path allocations land. A CPU
  // device's heaps are host memory however they are flagged: lavapipe's
  // single heap reports a nominal gigabyte, not the host's RAM.
  const bool software = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
  capabilities.recommendedMaxWorkingSetBytes =
      unified ? (software || !deviceLocalBytes ? capabilities.physicalMemoryBytes : deviceLocalBytes)
              : hostVisibleBytes;

  VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  poolInfo.queueFamilyIndex = queueFamily;
  vkCheck(vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool), "vkCreateCommandPool failed");

  eventQueue = std::make_shared<SharedEventQueue>();
}

void VulkanImpl::fail(std::string reason) {
  unhealthy = true;
  unhealthyWhy = std::move(reason);
}

VulkanImpl::~VulkanImpl() {
  {
    std::lock_guard lock(runnerMutex);
    runnerStopping = true;
  }
  runnerReady.notify_all();
  if (runnerStarted) runner.join();
  eventQueue.reset();
  if (device) {
    vkDeviceWaitIdle(device);
    for (const CachedPipeline &cached : pipelines) {
      if (cached.pipeline) vkDestroyPipeline(device, cached.pipeline, nullptr);
      if (cached.layout) vkDestroyPipelineLayout(device, cached.layout, nullptr);
      if (cached.setLayout) vkDestroyDescriptorSetLayout(device, cached.setLayout, nullptr);
    }
    if (module) vkDestroyShaderModule(device, module, nullptr);
    if (commandPool) vkDestroyCommandPool(device, commandPool, nullptr);
    vkDestroyDevice(device, nullptr);
  }
  if (instance) vkDestroyInstance(instance, nullptr);
  if (library) dlclose(library);
}

uint32_t VulkanImpl::memoryType(uint32_t bits, VkMemoryPropertyFlags want,
                                        VkMemoryPropertyFlags prefer) const {
  uint32_t fallback = UINT32_MAX;
  for (uint32_t type = 0; type < memoryProperties.memoryTypeCount; ++type) {
    if (!(bits & (1u << type))) continue;
    const VkMemoryPropertyFlags flags = memoryProperties.memoryTypes[type].propertyFlags;
    if ((flags & want) != want) continue;
    if ((flags & prefer) == prefer) return type;
    if (fallback == UINT32_MAX) fallback = type;
  }
  if (fallback != UINT32_MAX) return fallback;
  throw MetalAllocationError("no Vulkan memory type has the properties a buffer needs");
}

std::shared_ptr<vk::Allocation> VulkanImpl::allocate(uint64_t bytes, BufferStorage storage,
                                                           bool addressed, std::string_view label) {
  const auto started = AwakeClock::now();
  auto allocation = std::make_shared<vk::Allocation>();
  VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bufferInfo.size = bytes;
  bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
  // Every buffer gets a device address when the device offers them: address
  // tables name Bound buffers too, so the usage bit and flag are not
  // Addressed-only, only the 16 KiB placement is.
  if (deviceAddresses)
    bufferInfo.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  vkCheck(vkCreateBuffer(device, &bufferInfo, nullptr, &allocation->buffer),
          "vkCreateBuffer failed (" + std::to_string(bytes) + " bytes, " + std::string(label) + ")");

  VkMemoryRequirements requirements;
  vkGetBufferMemoryRequirements(device, allocation->buffer, &requirements);
  const uint32_t type =
      storage == BufferStorage::Shared
          ? memoryType(requirements.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
          : memoryType(requirements.memoryTypeBits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  // An Addressed buffer's device address must leave the page index's low
  // bits free (SPLASH_KV_PAGE_INDEX_BITS; ops/PageStorage.cpp checks). A
  // memory's base carries no such promise, so the buffer binds at the offset
  // that puts its address on the boundary; the slack covers both.
  constexpr uint64_t kAddressAlignment = 1ull << 14;
  const bool needsAddress = deviceAddresses && addressed;
  const uint64_t alignment = requirements.alignment;
  const uint64_t slack = needsAddress ? kAddressAlignment + alignment : 0;
  VkMemoryAllocateFlagsInfo flagsInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  VkMemoryAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  allocateInfo.allocationSize = requirements.size + slack;
  allocateInfo.memoryTypeIndex = type;
  if (deviceAddresses) {
    flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    allocateInfo.pNext = &flagsInfo;
  }
  for (int attempt = 0; attempt < 8; ++attempt) {
    VkResult result = vkAllocateMemory(device, &allocateInfo, nullptr, &allocation->memory);
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY) {
      static const bool logAllocs = std::getenv("SPLASH_VULKAN_LOG_ALLOCS") != nullptr;
      if (logAllocs) {
        std::ostringstream line;
        line << "splash-vulkan: alloc FAILED " << (allocateInfo.allocationSize >> 20)
             << " MiB " << (storage == BufferStorage::Shared ? "shared" : "device-local")
             << " heap" << memoryProperties.memoryTypes[allocateInfo.memoryTypeIndex].heapIndex
             << " type" << allocateInfo.memoryTypeIndex << " result " << result << ", "
             << (allocatedBytes >> 20) << " MiB live, " << allocCount << " allocs";
        writeStderrLine(line.str());
      }
      // A device-local request on a card whose local heap cannot hold the plan
      // still runs from a host-visible heap: the GPU reads it over the bus and
      // the buffer maps like a Shared one, only slower.
      if (storage != BufferStorage::Shared && allocateInfo.memoryTypeIndex == type) {
        try {
          const uint32_t spill = memoryType(
              requirements.memoryTypeBits,
              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
              VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
          if (spill != type) {
            allocateInfo.memoryTypeIndex = spill;
            continue;
          }
        } catch (const MetalAllocationError &) {
        }
      }
      throw MetalAllocationError(
          "Vulkan memory allocation failed (" +
          std::string(result == VK_ERROR_OUT_OF_DEVICE_MEMORY ? "VK_ERROR_OUT_OF_DEVICE_MEMORY"
                                                             : "VK_ERROR_OUT_OF_HOST_MEMORY") +
          ", " + std::to_string(allocateInfo.allocationSize >> 20) + " MiB, " +
          (storage == BufferStorage::Shared ? "shared" : "device-local") + " heap " +
          std::to_string(memoryProperties.memoryTypes[allocateInfo.memoryTypeIndex].heapIndex) +
          ")");
    }
    vkCheck(result, "vkAllocateMemory failed");
    if (!needsAddress) break;
    // The memory's base address, probed through a one-byte buffer bound at
    // its start: a buffer's device address is its memory's base plus the
    // bound offset.
    VkBuffer probe = VK_NULL_HANDLE;
    VkBufferCreateInfo probeInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    probeInfo.size = 1;
    probeInfo.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    probeInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vkCheck(vkCreateBuffer(device, &probeInfo, nullptr, &probe), "vkCreateBuffer failed");
    vkCheck(vkBindBufferMemory(device, probe, allocation->memory, 0), "vkBindBufferMemory failed");
    VkBufferDeviceAddressInfo probeAddress{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    probeAddress.buffer = probe;
    const uint64_t base = vkGetBufferDeviceAddress(device, &probeAddress);
    vkDestroyBuffer(device, probe, nullptr);
    allocation->offset = (kAddressAlignment - (base & (kAddressAlignment - 1))) & (kAddressAlignment - 1);
    if (!(allocation->offset % alignment)) break;
    vkFreeMemory(device, allocation->memory, nullptr);
    allocation->memory = VK_NULL_HANDLE;
    if (attempt == 7)
      throw MetalAllocationError("Vulkan memory allocation failed (no 16 KiB-aligned base)");
  }
  vkCheck(vkBindBufferMemory(device, allocation->buffer, allocation->memory, allocation->offset),
          "vkBindBufferMemory failed");
  allocation->bytes = requirements.size + slack;
  const VkMemoryPropertyFlags flags =
      memoryProperties.memoryTypes[allocateInfo.memoryTypeIndex].propertyFlags;
  allocation->hostVisible = (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
  if (deviceAddresses) {
    VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    addressInfo.buffer = allocation->buffer;
    allocation->deviceAddress = vkGetBufferDeviceAddress(device, &addressInfo);
    // The probe fixed the memory's base, not the buffer's; the page index's
    // low bits corrupt silently if a driver placed it differently.
    if (addressed && (allocation->deviceAddress & (kAddressAlignment - 1)))
      throw MetalAllocationError("Vulkan device placed an addressed buffer off its 16 KiB "
                                 "boundary");
  }
  allocatedBytes += allocation->bytes;
  peakAllocatedBytes = std::max(peakAllocatedBytes, allocatedBytes);
  // In SPLASH_VULKAN_STEP mode a big allocation is on record with its time:
  // the serve's first MoE block of a narrow step stalled 493 ms before its
  // GPU timeout, the time a multi-GiB mapping takes.
  static const bool logMemory = std::getenv("SPLASH_VULKAN_STEP") != nullptr;
  if (logMemory && allocation->bytes >= (64u << 20)) {
    std::ostringstream line;
    line << "splash-vulkan: allocated " << (allocation->bytes >> 20) << " MiB" << (addressed ? " addressed" : "")
         << " in " << millisecondsSince(started) << " ms, " << (allocatedBytes >> 20) << " MiB live";
    writeStderrLine(line.str());
  }
  static const bool logAllocs = std::getenv("SPLASH_VULKAN_LOG_ALLOCS") != nullptr;
  if (logAllocs && allocation->bytes >= (32u << 20)) {
    std::ostringstream line;
    line << "splash-vulkan: alloc " << (bytes >> 20) << " MiB "
         << (storage == BufferStorage::Shared ? "shared" : "device-local") << " heap"
         << memoryProperties.memoryTypes[allocateInfo.memoryTypeIndex].heapIndex << ", "
         << ++allocCount << " allocs, " << (allocatedBytes >> 20) << " MiB live";
    writeStderrLine(line.str());
  }
  return allocation;
}

void VulkanImpl::free(const vk::Allocation &allocation) {
  const auto started = AwakeClock::now();
  if (allocation.buffer) vkDestroyBuffer(device, allocation.buffer, nullptr);
  if (allocation.memory) vkFreeMemory(device, allocation.memory, nullptr);
  allocatedBytes -= allocation.bytes;
  static const bool logMemory = std::getenv("SPLASH_VULKAN_STEP") != nullptr;
  if (logMemory && allocation.bytes >= (64u << 20)) {
    std::ostringstream line;
    line << "splash-vulkan: freed " << (allocation.bytes >> 20) << " MiB in " << millisecondsSince(started) << " ms, "
         << (allocatedBytes >> 20) << " MiB live";
    writeStderrLine(line.str());
  }
}

void *VulkanImpl::map(const vk::Allocation &allocation) {
  if (allocation.mapped) return allocation.mapped;
  if (!allocation.hostVisible) return nullptr;
  void *raw = nullptr;
  vkCheck(vkMapMemory(device, allocation.memory, 0, allocation.bytes, 0, &raw),
          "vkMapMemory failed");
  // mapped is the buffer's base, not the memory's, so a view's offset lands
  // on the same rows its device address names.
  allocation.mapped = static_cast<char *>(raw) + allocation.offset;
  return allocation.mapped;
}

void VulkanImpl::ensureModule() {
  if (module) return;
  std::ifstream file(libraryPath, std::ios::binary | std::ios::ate);
  if (!file)
    throw MetalBackendError("the SPIR-V library " + libraryPath + " cannot be read");
  const std::streamsize bytes = file.tellg();
  file.seekg(0);
  std::vector<char> code(static_cast<size_t>(bytes));
  if (!file.read(code.data(), bytes))
    throw MetalBackendError("the SPIR-V library " + libraryPath + " cannot be read");
  VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  moduleInfo.codeSize = code.size();
  moduleInfo.pCode = reinterpret_cast<const uint32_t *>(code.data());
  vkCheck(vkCreateShaderModule(device, &moduleInfo, nullptr, &module),
          "the SPIR-V library is invalid");
}

// The descriptor layout a dispatch needs: a storage buffer at each buffer
// binding's index, a uniform buffer at each bytes binding's and address
// table's. Binding indices are sparse, as Metal's are.
const VulkanImpl::CachedPipeline &
VulkanImpl::pipeline(const ComputeDispatch &dispatch) {
  ensureModule();
  if (std::getenv("SPLASH_VULKAN_LOG_PIPELINES")) {
    std::ostringstream line;
    line << "pipeline " << dispatch.pipelineName << " constants [";
    for (const uint32_t c : dispatch.constants) line << c << " ";
    line << "] groups " << dispatch.threadgroups.x << "x" << dispatch.threadgroups.y << "x"
         << dispatch.threadgroups.z << " threads " << dispatch.threadsPerThreadgroup.x << "x"
         << dispatch.threadsPerThreadgroup.y << "x" << dispatch.threadsPerThreadgroup.z << " buffers [";
    for (const BufferBinding &b : dispatch.buffers) line << b.index << " ";
    line << "] bytes [";
    for (const BytesBinding &b : dispatch.bytes) line << b.index << ":" << b.sizeBytes << " ";
    line << "]";
    if (dispatch.addresses.buffers)
      line << " addresses@" << dispatch.addresses.index << " n=" << dispatch.addresses.buffers->size()
           << (dispatch.addresses.writes ? " w" : "");
    writeStderrLine("splash-vulkan: " + line.str());
  }
  for (size_t i = 0; i < pipelineKeys.size(); ++i)
    if (pipelineKeys[i].first == dispatch.pipelineName && pipelineKeys[i].second == dispatch.constants)
      return pipelines[i];

  std::vector<VkDescriptorSetLayoutBinding> bindings;
  const auto at = [&](uint32_t index, VkDescriptorType type) {
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = index;
    binding.descriptorType = type;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings.push_back(binding);
  };
  for (const BufferBinding &binding : dispatch.buffers) at(binding.index, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
  for (const BytesBinding &binding : dispatch.bytes) at(binding.index, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
  if (dispatch.addresses.buffers) at(dispatch.addresses.index, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);

  CachedPipeline cached;
  VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  setInfo.bindingCount = bindings.size();
  setInfo.pBindings = bindings.data();
  vkCheck(vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &cached.setLayout),
          "vkCreateDescriptorSetLayout failed");
  VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  layoutInfo.setLayoutCount = 1;
  layoutInfo.pSetLayouts = &cached.setLayout;
  vkCheck(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &cached.layout),
          "vkCreatePipelineLayout failed");

  std::vector<VkSpecializationMapEntry> entries(dispatch.constants.size());
  for (uint32_t i = 0; i < entries.size(); ++i)
    entries[i] = {.constantID = i,
                  .offset = static_cast<uint32_t>(i * sizeof(uint32_t)),
                  .size = sizeof(uint32_t)};
  VkSpecializationInfo specialization{};
  specialization.mapEntryCount = entries.size();
  specialization.pMapEntries = entries.data();
  specialization.dataSize = dispatch.constants.size() * sizeof(uint32_t);
  specialization.pData = dispatch.constants.data();

  VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  stage.module = module;
  stage.pName = dispatch.pipelineName.c_str();
  stage.pSpecializationInfo = dispatch.constants.empty() ? nullptr : &specialization;
  VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pipelineInfo.stage = stage;
  pipelineInfo.layout = cached.layout;
  const VkResult result =
      vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &cached.pipeline);
  if (result != VK_SUCCESS) {
    vkDestroyPipelineLayout(device, cached.layout, nullptr);
    vkDestroyDescriptorSetLayout(device, cached.setLayout, nullptr);
    if (std::getenv("SPLASH_VULKAN_LOG_PIPELINES")) {
      // Manifest collection: a null pipeline the encoder skips, so the run
      // reaches every dispatch and logs every name the model asks for.
      writeStderrLine("splash-vulkan: MISSING " + dispatch.pipelineName);
      cached.layout = VK_NULL_HANDLE;
      cached.setLayout = VK_NULL_HANDLE;
      cached.pipeline = VK_NULL_HANDLE;
    } else {
      vkError("pipeline " + dispatch.pipelineName + " is not an entry point of " + libraryPath, result);
    }
  }
  pipelineKeys.emplace_back(dispatch.pipelineName, dispatch.constants);
  pipelines.push_back(cached);
  if (serving) ++pipelinesWhileServing;
  return pipelines.back();
}

// The one transient uniform buffer of a command: every bytes binding and
// address table of its dispatches, each at an offset the device's uniform
// alignment allows. One buffer a command, not two a dispatch: a 1036-dispatch
// prefill command bound 2000 of them, and Borealis wedged (GPU timeout, no
// fault) after 4533 and 6075 such one-dispatch commands on 2026-12-06.
struct TransientArena {
  vk::Transient transient;
  uint8_t *mapped = nullptr;
  uint64_t alignment = 0, cursor = 0, size = 0;
  uint64_t aligned(uint64_t bytes) const {
    return (std::max<uint64_t>(bytes, 4) + alignment - 1) / alignment * alignment;
  }
  // The offset `bytes` of `data` were copied to.
  uint64_t place(const void *data, uint64_t bytes) {
    const uint64_t at = cursor;
    cursor += aligned(bytes);
    if (cursor > size) throw MetalBackendError("a command's transient arena overflowed");
    std::memcpy(mapped + at, data, bytes);
    return at;
  }
};

static TransientArena arenaOf(VulkanImpl &impl, std::span<const ComputeDispatch> dispatches,
                              std::vector<vk::Transient> &transients) {
  TransientArena arena;
  arena.alignment = std::max<uint64_t>(impl.properties.limits.minUniformBufferOffsetAlignment, 16);
  for (const ComputeDispatch &dispatch : dispatches) {
    for (const BytesBinding &binding : dispatch.bytes) arena.size += arena.aligned(binding.sizeBytes);
    if (dispatch.addresses.buffers)
      arena.size += arena.aligned(dispatch.addresses.buffers->size() * sizeof(uint64_t));
  }
  if (!arena.size) return arena;
  VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bufferInfo.size = arena.size;
  bufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
  vkCheck(impl.vkCreateBuffer(impl.device, &bufferInfo, nullptr, &arena.transient.buffer),
          "vkCreateBuffer failed");
  VkMemoryRequirements requirements;
  impl.vkGetBufferMemoryRequirements(impl.device, arena.transient.buffer, &requirements);
  VkMemoryAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  allocateInfo.allocationSize = requirements.size;
  allocateInfo.memoryTypeIndex = impl.memoryType(
      requirements.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
  vkCheck(impl.vkAllocateMemory(impl.device, &allocateInfo, nullptr, &arena.transient.memory),
          "vkAllocateMemory failed");
  vkCheck(impl.vkBindBufferMemory(impl.device, arena.transient.buffer, arena.transient.memory, 0),
          "vkBindBufferMemory failed");
  void *mapped = nullptr;
  vkCheck(impl.vkMapMemory(impl.device, arena.transient.memory, 0, requirements.size, 0, &mapped),
          "vkMapMemory failed");
  arena.mapped = static_cast<uint8_t *>(mapped);
  transients.push_back(arena.transient);
  return arena;
}

VkCommandBuffer VulkanImpl::encode(std::span<const ComputeDispatch> dispatches,
                                           VkDescriptorPool *poolOut,
                                           std::vector<vk::Transient> &transients,
                                           std::vector<std::shared_ptr<vk::Allocation>> &touched) {
  // One descriptor pool covers every set this command allocates.
  uint32_t maxSet = 0, storageBuffers = 0, uniformBuffers = 0;
  for (const ComputeDispatch &dispatch : dispatches) {
    ++maxSet;
    storageBuffers += dispatch.buffers.size();
    uniformBuffers += dispatch.bytes.size() + (dispatch.addresses.buffers ? 1 : 0);
  }
  VkDescriptorPoolSize sizes[2]{};
  sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  sizes[0].descriptorCount = std::max(storageBuffers, 1u);
  sizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  sizes[1].descriptorCount = std::max(uniformBuffers, 1u);
  VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  poolInfo.maxSets = maxSet;
  poolInfo.poolSizeCount = 2;
  poolInfo.pPoolSizes = sizes;
  VkDescriptorPool pool;
  vkCheck(vkCreateDescriptorPool(device, &poolInfo, nullptr, &pool), "vkCreateDescriptorPool failed");

  TransientArena arena = arenaOf(*this, dispatches, transients);
  VkCommandBuffer commandBuffer;
  VkCommandBufferAllocateInfo bufferInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  bufferInfo.commandPool = commandPool;
  bufferInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  bufferInfo.commandBufferCount = 1;
  VkResult result = vkAllocateCommandBuffers(device, &bufferInfo, &commandBuffer);
  if (result != VK_SUCCESS) {
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkError("vkAllocateCommandBuffers failed", result);
  }
  VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  vkCheck(vkBeginCommandBuffer(commandBuffer, &beginInfo), "vkBeginCommandBuffer failed");

  // SPLASH_VULKAN_STEP[=N]: every N dispatches (1 without a value) are
  // submitted and waited for on their own, the last named with its time, so
  // a GPU hang or fault names the dispatch that caused it (the driver
  // reports faults per queue, not per shader) and no command buffer runs
  // past the DRM scheduler's 100 s job limit. The last dispatch stays in
  // the command buffer the caller submits.
  const char *stepEnv = std::getenv("SPLASH_VULKAN_STEP");
  const uint32_t step = stepEnv ? std::max<uint32_t>(1, std::atoi(stepEnv)) : 0;
  uint32_t stepped = 0;
  // Before a submit, so a dispatch the GPU never finishes is on record
  // with its parameters (the first 16 words of each bytes binding, hex)
  // and its address table's size.
  const auto logSubmit = [&](const ComputeDispatch &dispatch) {
    {
      std::ostringstream line;
      line << "splash-vulkan: submit " << dispatch.pipelineName << " groups " << dispatch.threadgroups.x << "x"
           << dispatch.threadgroups.y << "x" << dispatch.threadgroups.z;
      for (const BytesBinding &b : dispatch.bytes) {
        line << " bytes" << b.index << "=[" << std::hex;
        const auto *words = static_cast<const uint32_t *>(b.data);
        for (uint64_t i = 0; i < std::min<uint64_t>(16, b.sizeBytes / 4); ++i) line << (i ? " " : "") << words[i];
        line << std::dec << "]";
      }
      if (dispatch.addresses.buffers) line << " addresses@" << dispatch.addresses.index << " n=" << dispatch.addresses.buffers->size();
      if (std::getenv("SPLASH_VULKAN_WATCH_FINITE"))
        for (const BufferBinding &b : dispatch.buffers) {
          const MetalBuffer::Impl &view = *b.buffer.impl_;
          line << " b" << b.index << "=" << view.allocation.get() << "+" << std::hex << view.offset
               << "+" << view.size << std::dec;
        }
      writeStderrLine(line.str());
      // SPLASH_VULKAN_DUMP=<pipeline>: that pipeline's bound buffers' first
      // 1024 words (hex), read from their host mapping before the submit.
      const char *dump = std::getenv("SPLASH_VULKAN_DUMP");
      if (dump && dispatch.pipelineName == dump) {
        for (const BufferBinding &b : dispatch.buffers) {
          const auto *words = static_cast<const uint32_t *>(b.buffer.contents());
          std::ostringstream row;
          row << "splash-vulkan: dump buffer" << b.index << " bytes " << b.buffer.sizeBytes() << " [" << std::hex;
          if (words)
            for (uint64_t i = 0; i < std::min<uint64_t>(1024, b.buffer.sizeBytes() / 4); ++i) row << (i ? " " : "") << words[i];
          else
            row << "unmapped";
          row << "]";
          writeStderrLine(row.str());
        }
      }
    }
  };
  // A fence wait covers device access only: the last dispatch's writes reach
  // the host through an explicit HOST_READ barrier, which Shared buffers'
  // mapped reads then see.
  const auto hostBarrier = [&]() {
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
  };
  const auto stepThrough = [&](const ComputeDispatch &dispatch) {
    hostBarrier();
    vkCheck(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer failed");
    logSubmit(dispatch);
    const auto started = AwakeClock::now();
    VkFence fence = submitBuffer(commandBuffer);
    const bool finished = waitFence(*this, fence);
    std::ostringstream line;
    line << "splash-vulkan: step " << dispatch.pipelineName << " groups " << dispatch.threadgroups.x << "x"
         << dispatch.threadgroups.y << "x" << dispatch.threadgroups.z << " " << millisecondsSince(started)
         << " ms" << (finished ? "" : " TIMED OUT");
    writeStderrLine(line.str());
    if (!finished) throw MetalBackendError("dispatch " + dispatch.pipelineName + " timed out (SPLASH_VULKAN_STEP)");
    // SPLASH_VULKAN_WATCH_FINITE: after a stepped dispatch's fence, scan its
    // bound buffers under 8 MiB for bf16/fp32 non-finite patterns (exponent
    // all-ones in either 16-bit half) and name the buffer indices. The host
    // barrier before the submit makes the device writes visible here.
    if (std::getenv("SPLASH_VULKAN_WATCH_FINITE"))
      for (const BufferBinding &b : dispatch.buffers) {
        if (b.buffer.sizeBytes() > (8u << 20)) continue;
        const auto *words = static_cast<const uint16_t *>(b.buffer.contents());
        if (!words) continue;
        const uint64_t n = b.buffer.sizeBytes() / 2;
        uint64_t bad = 0;
        for (uint64_t i = 0; i < n; ++i)
          if ((words[i] & 0x7F80) == 0x7F80) ++bad;
        if (bad) {
          const MetalBuffer::Impl &view = *b.buffer.impl_;
          std::ostringstream row;
          row << "splash-vulkan: finite-watch " << dispatch.pipelineName << " buffer" << b.index
              << " nonfinite " << bad << " of " << n << " at " << view.allocation.get() << "+"
              << std::hex << view.offset << "+" << view.size << std::dec;
          writeStderrLine(row.str());
        }
      }
    // SPLASH_VULKAN_WATCH_SAMPLE: after decode_sample_argmax_reduce, dump the
    // tokens, lane_rows and per-row partials for a sentinel hunt.
    if (std::getenv("SPLASH_VULKAN_WATCH_SAMPLE") &&
        dispatch.pipelineName == "decode_sample_argmax_reduce") {
      const uint32_t *toks = static_cast<const uint32_t *>(dispatch.buffers[2].buffer.contents());
      const uint32_t *lr = static_cast<const uint32_t *>(dispatch.buffers[3].buffer.contents());
      const float *pv = static_cast<const float *>(dispatch.buffers[0].buffer.contents());
      const uint32_t *pi = static_cast<const uint32_t *>(dispatch.buffers[1].buffer.contents());
      const uint32_t ntok =
          toks ? std::min<uint64_t>(64, dispatch.buffers[2].buffer.sizeBytes() / 4) : 0;
      const uint32_t nlr =
          lr ? std::min<uint64_t>(16, dispatch.buffers[3].buffer.sizeBytes() / 4) : 0;
      const uint32_t nrow = (pv && pi)
          ? std::min<uint64_t>(16, dispatch.buffers[0].buffer.sizeBytes() / 64) : 0;
      std::ostringstream row;
      row << "splash-vulkan: sample-watch tokens";
      for (uint32_t i = 0; i < ntok; ++i) row << " " << toks[i];
      writeStderrLine(row.str());
      std::ostringstream lrow;
      lrow << "splash-vulkan: sample-watch lane_rows";
      for (uint32_t i = 0; i < nlr; ++i) lrow << " " << lr[i];
      writeStderrLine(lrow.str());
      if (pv && pi)
        for (uint32_t r = 0; r < nrow; ++r) {
          std::ostringstream prow;
          prow << "splash-vulkan: sample-watch partial row" << r;
          for (uint32_t s2 = 0; s2 < 16; ++s2)
            prow << " {" << pv[r * 16 + s2] << "," << pi[r * 16 + s2] << "}";
          writeStderrLine(prow.str());
        }
    }
    // The kernel's output is what the engine's invalidSelection check reads:
    // the retained tokens packed at each lane's first row.
    if (std::getenv("SPLASH_VULKAN_WATCH_SAMPLE") && dispatch.pipelineName == "decode_accept_tree") {
      const uint32_t *toks = static_cast<const uint32_t *>(dispatch.buffers[2].buffer.contents());
      const uint32_t *ret = static_cast<const uint32_t *>(dispatch.buffers[3].buffer.contents());
      const uint32_t *lr = static_cast<const uint32_t *>(dispatch.buffers[6].buffer.contents());
      const uint32_t ntok =
          toks ? std::min<uint64_t>(160, dispatch.buffers[2].buffer.sizeBytes() / 4) : 0;
      const uint32_t nret =
          ret ? std::min<uint64_t>(8, dispatch.buffers[3].buffer.sizeBytes() / 4) : 0;
      const uint32_t nlr =
          lr ? std::min<uint64_t>(16, dispatch.buffers[6].buffer.sizeBytes() / 4) : 0;
      std::ostringstream trow;
      trow << "splash-vulkan: accept-watch tokens";
      for (uint32_t i = 0; i < ntok; ++i) trow << " " << toks[i];
      writeStderrLine(trow.str());
      std::ostringstream rrow;
      rrow << "splash-vulkan: accept-watch retained";
      for (uint32_t i = 0; i < nret; ++i) rrow << " " << ret[i];
      writeStderrLine(rrow.str());
      std::ostringstream lrow;
      lrow << "splash-vulkan: accept-watch lane_rows";
      for (uint32_t i = 0; i < nlr; ++i) lrow << " " << lr[i];
      writeStderrLine(lrow.str());
    }
    vkDestroyFence(device, fence, nullptr);
    vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
    vkCheck(vkAllocateCommandBuffers(device, &bufferInfo, &commandBuffer), "vkAllocateCommandBuffers failed");
    vkCheck(vkBeginCommandBuffer(commandBuffer, &beginInfo), "vkBeginCommandBuffer failed");
  };

  const ComputeDispatch *previous = nullptr;
  for (const ComputeDispatch &dispatch : dispatches) {
    const CachedPipeline &cached = pipeline(dispatch);
    if (!cached.pipeline) continue;
    if (step && previous && ++stepped % step == 0) stepThrough(*previous);
    previous = &dispatch;
    {
      // Every dispatch reads what the previous one wrote, the first of a
      // command buffer the previous command's: its indirect grid among them
      // (MoeTileCount, written by moe_group_routes), which the command
      // processor reads, not a shader. A barrier before the first dispatch
      // too: without one, Borealis ran moe_expert_gguf_m8_gate_up, the first
      // indirect dispatch after the grouping, off a stale grid at random
      // (GPU timeouts in 4 of 5 warmups on 2026-12-06).
      VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
      barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT |
                              VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
      vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0,
                           nullptr);
    }

    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.descriptorPool = pool;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &cached.setLayout;
    VkDescriptorSet set;
    vkCheck(vkAllocateDescriptorSets(device, &setInfo, &set), "vkAllocateDescriptorSets failed");

    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorBufferInfo> infos;
    // pBufferInfo points at infos' elements; it must not reallocate while the
    // writes gather.
    writes.reserve(dispatch.buffers.size() + dispatch.bytes.size() + 1);
    infos.reserve(dispatch.buffers.size() + dispatch.bytes.size() + 1);
    const auto write = [&](uint32_t index, VkDescriptorType type, VkBuffer buffer, uint64_t offset,
                           uint64_t range) {
      VkDescriptorBufferInfo info{buffer, offset, range};
      infos.push_back(info);
      VkWriteDescriptorSet entry{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      entry.dstSet = set;
      entry.dstBinding = index;
      entry.descriptorCount = 1;
      entry.descriptorType = type;
      entry.pBufferInfo = &infos.back();
      writes.push_back(entry);
    };
    for (const BufferBinding &binding : dispatch.buffers) {
      const MetalBuffer::Impl &view = *binding.buffer.impl_;
      if (!view.allocation || !view.allocation->buffer)
        throw MetalBackendError("a dispatch binds a buffer of no memory (view " + view.label + ")");
      write(binding.index, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, view.allocation->buffer, view.offset,
            view.size);
      touched.push_back(view.allocation);
    }
    for (const BytesBinding &binding : dispatch.bytes)
      write(binding.index, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, arena.transient.buffer,
            arena.place(binding.data, binding.sizeBytes), binding.sizeBytes);
    if (dispatch.addresses.buffers) {
      if (!deviceAddresses)
        throw MetalBackendError("an address table needs buffer device addresses, which this "
                                "Vulkan device does not support");
      std::vector<uint64_t> addresses;
      for (const MetalBuffer &buffer : *dispatch.addresses.buffers) {
        const MetalBuffer::Impl &view = *buffer.impl_;
        if (!view.allocation || !view.allocation->buffer)
          throw MetalBackendError("an address table names a buffer of no memory");
        addresses.push_back(view.allocation->deviceAddress + view.offset);
        touched.push_back(view.allocation);
      }
      write(dispatch.addresses.index, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, arena.transient.buffer,
            arena.place(addresses.data(), addresses.size() * sizeof(uint64_t)),
            addresses.size() * sizeof(uint64_t));
    }
    if (!writes.empty()) vkUpdateDescriptorSets(device, writes.size(), writes.data(), 0, nullptr);

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, cached.pipeline);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, cached.layout, 0, 1, &set,
                            0, nullptr);
    // An indirect grid runs as its cap (threadgroups), which its writer keeps
    // it within and the kernels guard (moe_end_tile), unless
    // SPLASH_VULKAN_INDIRECT asks for vkCmdDispatchIndirect: on the 16-inch
    // M1 Max (Borealis, 2026-12-06) the first indirect dispatch after the
    // grouping, moe_expert_gguf_m8_gate_up, wedged the GPU at random in 5 of
    // 6 warmups with sane inputs and a barrier before it, the m32 twin never.
    static const bool indirect = std::getenv("SPLASH_VULKAN_INDIRECT") != nullptr;
    if (dispatch.indirectThreadgroups.buffer && indirect) {
      const MetalBuffer::Impl &view = *dispatch.indirectThreadgroups.buffer.impl_;
      vkCmdDispatchIndirect(commandBuffer, view.allocation->buffer, view.offset +
                            dispatch.indirectThreadgroups.offsetBytes);
      touched.push_back(view.allocation);
    } else {
      vkCmdDispatch(commandBuffer, static_cast<uint32_t>(dispatch.threadgroups.x),
                    static_cast<uint32_t>(dispatch.threadgroups.y),
                    static_cast<uint32_t>(dispatch.threadgroups.z));
    }
  }
  // The command's last dispatch goes with the caller's submit: on record too.
  if (step && previous) logSubmit(*previous);
  hostBarrier();
  vkCheck(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer failed");
  *poolOut = pool;
  return commandBuffer;
}

VkFence VulkanImpl::submitBuffer(VkCommandBuffer commandBuffer) {
  VkFence fence;
  VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  vkCheck(vkCreateFence(device, &fenceInfo, nullptr, &fence), "vkCreateFence failed");
  VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submitInfo.commandBufferCount = 1;
  submitInfo.pCommandBuffers = &commandBuffer;
  const VkResult result = vkQueueSubmit(queue, 1, &submitInfo, fence);
  if (result != VK_SUCCESS) {
    vkDestroyFence(device, fence, nullptr);
    vkError("vkQueueSubmit failed", result);
  }
  return fence;
}

bool waitFence(VulkanImpl &impl, VkFence fence) {
  const auto deadline = AwakeClock::now() +
      std::chrono::duration_cast<AwakeClock::duration>(std::chrono::duration<double>(impl.commandTimeoutSeconds));
  for (;;) {
    const VkResult result = impl.vkWaitForFences(impl.device, 1, &fence, VK_TRUE, 100'000'000);
    if (result == VK_SUCCESS) return true;
    if (result != VK_TIMEOUT) vkError("vkWaitForFences failed", result);
    if (impl.waitInterrupt && impl.waitInterrupt()) return false;
    if (AwakeClock::now() >= deadline) return false;
  }
}

void VulkanImpl::finish(std::shared_ptr<CommandTicket::State> state, const std::string &error) {
  {
    std::lock_guard lock(state->mutex);
    state->error = error;
    state->finished = true;
  }
  state->done.notify_all();
  if (error.empty() && state->completion) {
    try {
      state->completion();
    } catch (...) {
      fail("a command's completion callback threw");
    }
  }
  inFlight = false;
}

// The runner starts when the first command with event steps arrives.
void VulkanImpl::startRunner() {
  if (runnerStarted) return;
  runnerStarted = true;
  runner = std::thread([this] {
    std::unique_lock lock(runnerMutex);
    for (;;) {
      runnerReady.wait(lock, [&] { return runnerStopping || !runnerWork.empty(); });
      if (runnerStopping && runnerWork.empty()) return;
      auto work = std::move(runnerWork.front());
      runnerWork.pop_front();
      lock.unlock();
      work();
      lock.lock();
    }
  });
}

void VulkanImpl::ticketCleanup(const std::shared_ptr<CommandTicket::State> &state) {
  if (state->abandoned) return;
  for (const vk::Transient &transient : state->transients) {
    if (transient.buffer) vkDestroyBuffer(device, transient.buffer, nullptr);
    if (transient.memory) vkFreeMemory(device, transient.memory, nullptr);
  }
  for (const VkDescriptorPool pool : state->pools)
    vkDestroyDescriptorPool(device, pool, nullptr);
  for (const VkCommandBuffer buffer : state->commandBuffers)
    vkFreeCommandBuffers(device, commandPool, 1, &buffer);
  for (const VkFence fence : state->earlierFences) vkDestroyFence(device, fence, nullptr);
  if (state->fence) vkDestroyFence(device, state->fence, nullptr);
  state->transients.clear();
  state->pools.clear();
  state->commandBuffers.clear();
  state->earlierFences.clear();
  state->fence = VK_NULL_HANDLE;
}

// A Wait step's host gate: the event's notify callback flips the flag on the
// backend's serial event queue once the value is reached (SharedEvent).
bool VulkanImpl::awaitEventValue(const SharedEvent &event, uint64_t value) {
  auto reached = std::make_shared<std::atomic<bool>>(false);
  event.notify(value, [reached] { reached->store(true, std::memory_order_release); });
  const auto deadline = AwakeClock::now() +
      std::chrono::duration_cast<AwakeClock::duration>(std::chrono::duration<double>(commandTimeoutSeconds));
  while (!reached->load(std::memory_order_acquire)) {
    if (waitInterrupt && waitInterrupt()) return false;
    if (AwakeClock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

// The runner's segment loop for a command with event steps (VulkanBackend.hpp).
void VulkanImpl::runCommand(const Command &command, std::shared_ptr<CommandTicket::State> state) {
  const auto started = AwakeClock::now();
  std::string error;
  try {
    // Segments end at each event's `before`; every event but a Wait submits
    // the work before it first, as Metal splits command buffers at signals.
    std::vector<const EventStep *> events;
    for (const EventStep &step : command.events) events.push_back(&step);
    std::sort(events.begin(), events.end(), [](const EventStep *a, const EventStep *b) {
      return a->before < b->before;
    });
    size_t cursor = 0;
    const auto segment = [&](size_t end) -> VkFence {
      if (end == cursor) return VK_NULL_HANDLE;
      std::vector<vk::Transient> transients;
      std::vector<std::shared_ptr<vk::Allocation>> touched;
      VkDescriptorPool pool;
      VkCommandBuffer buffer = encode(
          command.dispatches.subspan(cursor, end - cursor), &pool, transients, touched);
      state->pools.push_back(pool);
      state->transients.insert(state->transients.end(), transients.begin(), transients.end());
      state->touched.insert(state->touched.end(), touched.begin(), touched.end());
      VkFence fence = submitBuffer(buffer);
      state->commandBuffers.push_back(buffer);
      cursor = end;
      return fence;
    };
    for (const EventStep *step : events) {
      VkFence before = segment(step->before);
      if (step->kind == EventStep::Kind::Signal) {
        if (before && !waitFence(*this, before)) {
          state->abandoned = true;
          throw MetalBackendError("a command timed out");
        }
        step->event.signal(step->value);
      } else if (step->kind == EventStep::Kind::Wait) {
        if (!awaitEventValue(step->event, step->value))
          throw MetalBackendError("a command's wait on a shared event timed out");
      } else {
        if (before && !waitFence(*this, before)) {
          state->abandoned = true;
          throw MetalBackendError("a command timed out");
        }
        if (step->gpu == HostStepGpu::Awake)
          writeStderrLine("splash: the Vulkan backend runs awake host steps as plain ones");
        step->work();
        if (step->then) step->then();
      }
      if (before) vkDestroyFence(device, before, nullptr);
    }
    VkFence last = segment(command.dispatches.size());
    if (last) {
      if (!waitFence(*this, last)) {
        state->abandoned = true;
        throw MetalBackendError("a command timed out");
      }
      vkDestroyFence(device, last, nullptr);
    }
  } catch (const std::exception &failure) {
    error = failure.what();
  }
  {
    std::lock_guard lock(state->mutex);
    state->timing.wallSeconds = millisecondsSince(started) / 1000.0;
    state->timing.gpuSeconds = state->timing.wallSeconds;
  }
  finish(state, error);
}

} // namespace splash::metal

#endif // !__APPLE__
