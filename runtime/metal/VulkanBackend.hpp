#pragma once

// The Linux compute backend behind MetalBackend.hpp: the Metal-facing ABI
// (buffers, dispatches, tickets, shared events) over Vulkan. Loaded through
// dlopen so the engine links against no Vulkan SDK; a missing libvulkan.so.1
// fails construction with MetalBackendError. Shaders are SPIR-V entry points
// of the one module `metallibPath` names: a dispatch's pipelineName is the
// entry point's, its function constants specialize at constantID=index.
//
// Mapping: a buffer binding is a storage buffer at descriptor binding=index;
// a bytes binding is a uniform buffer written per dispatch; an address table
// is a uniform buffer of device addresses (VK_KHR_buffer_device_address);
// an indirect grid is vkCmdDispatchIndirect. Every dispatch is separated by
// a full compute barrier, so dispatch order is the engine's.

#if !defined(__APPLE__)

#include "MetalBackend.hpp"
#include "DeviceCapabilities.hpp"
#include "AwakeClock.hpp"

#include <vulkan/vulkan.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace splash::metal {

namespace vk {

// One buffer's memory: the allocation every view of it shares.
struct Allocation {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  mutable void *mapped = nullptr;
  uint64_t bytes = 0;
  uint64_t deviceAddress = 0;
  // The buffer's offset into the memory: nonzero when it was bound off the
  // memory's base to land its device address on the page-index alignment.
  uint64_t offset = 0;
  bool hostVisible = false;
};

// A transient buffer a command's bytes bindings and address tables write,
// freed when its fence completes.
struct Transient {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
};

} // namespace vk

// Serializes SharedEvent notify() callbacks: one worker drains them in the
// order events reached their values, never inside signal() or notify().
struct SharedEventQueue {
  std::mutex mutex;
  std::condition_variable ready;
  std::deque<std::function<void()>> callbacks;
  bool stopping = false;
  std::thread worker;

  SharedEventQueue();
  ~SharedEventQueue();
  void post(std::function<void()> callback);
};

struct SharedEvent::Impl {
  std::shared_ptr<SharedEventQueue> queue;
  std::atomic<uint64_t> value{0};
  std::mutex mutex;
  std::vector<std::pair<uint64_t, std::function<void()>>> pending;
};

struct MetalBuffer::Impl {
  std::shared_ptr<vk::Allocation> allocation;
  uint64_t offset = 0;
  uint64_t size = 0;
  BufferStorage storage = BufferStorage::Shared;
  BufferReach reach = BufferReach::Bound;
  std::string label;
};

struct CommandTicket::State {
  VulkanImpl *backend = nullptr;
  VkFence fence = VK_NULL_HANDLE;
  std::vector<VkFence> earlierFences;
  AwakeClock::time_point created{};
  std::mutex mutex;
  std::condition_variable done;
  bool finished = false;
  // A command whose fence never signaled (a timeout) may still run: its
  // objects are leaked, never destroyed under the GPU (lavapipe read a freed
  // transient arena and crashed; a driver would fault on a freed BO).
  bool abandoned = false;
  CommandTiming timing;
  std::string error;
  CommandCompletion completion;
  // Everything the command owns until its fence completes: its command
  // buffer's transients and the buffers it may still touch.
  std::vector<vk::Transient> transients;
  std::vector<VkDescriptorPool> pools;
  std::vector<VkCommandBuffer> commandBuffers;
  std::vector<std::shared_ptr<vk::Allocation>> touched;
};

class VulkanImpl {
 public:
  // Vulkan entry points resolved through dlopen: a row per call the backend
  // makes. Instance functions load through vkGetInstanceProcAddr, device
  // functions through vkGetDeviceProcAddr.
  void *library = nullptr;
  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
  PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;
#define VK_FN(name) PFN_##name name = nullptr
  VK_FN(vkCreateInstance);
  VK_FN(vkDestroyInstance);
  VK_FN(vkEnumeratePhysicalDevices);
  VK_FN(vkGetPhysicalDeviceProperties);
  VK_FN(vkGetPhysicalDeviceProperties2);
  VK_FN(vkGetPhysicalDeviceMemoryProperties);
  VK_FN(vkGetPhysicalDeviceQueueFamilyProperties);
  VK_FN(vkGetPhysicalDeviceFeatures2);
  VK_FN(vkCreateDevice);
  VK_FN(vkDestroyDevice);
  VK_FN(vkGetDeviceQueue);
  VK_FN(vkDeviceWaitIdle);
  VK_FN(vkCreateBuffer);
  VK_FN(vkDestroyBuffer);
  VK_FN(vkGetBufferMemoryRequirements);
  VK_FN(vkAllocateMemory);
  VK_FN(vkFreeMemory);
  VK_FN(vkBindBufferMemory);
  VK_FN(vkMapMemory);
  VK_FN(vkUnmapMemory);
  VK_FN(vkCreateShaderModule);
  VK_FN(vkDestroyShaderModule);
  VK_FN(vkCreateDescriptorSetLayout);
  VK_FN(vkDestroyDescriptorSetLayout);
  VK_FN(vkCreatePipelineLayout);
  VK_FN(vkDestroyPipelineLayout);
  VK_FN(vkCreateComputePipelines);
  VK_FN(vkDestroyPipeline);
  VK_FN(vkCreateDescriptorPool);
  VK_FN(vkDestroyDescriptorPool);
  VK_FN(vkAllocateDescriptorSets);
  VK_FN(vkUpdateDescriptorSets);
  VK_FN(vkCreateCommandPool);
  VK_FN(vkDestroyCommandPool);
  VK_FN(vkAllocateCommandBuffers);
  VK_FN(vkFreeCommandBuffers);
  VK_FN(vkBeginCommandBuffer);
  VK_FN(vkEndCommandBuffer);
  VK_FN(vkCmdBindPipeline);
  VK_FN(vkCmdBindDescriptorSets);
  VK_FN(vkCmdDispatch);
  VK_FN(vkCmdDispatchIndirect);
  VK_FN(vkCmdPipelineBarrier);
  VK_FN(vkQueueSubmit);
  VK_FN(vkCreateFence);
  VK_FN(vkDestroyFence);
  VK_FN(vkWaitForFences);
  VK_FN(vkGetFenceStatus);
  VK_FN(vkGetBufferDeviceAddress);
#undef VK_FN

  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties properties{};
  DeviceCapabilities capabilities{};
  VkPhysicalDeviceMemoryProperties memoryProperties{};
  uint32_t allocCount = 0;
  VkDevice device = VK_NULL_HANDLE;
  uint32_t queueFamily = 0;
  VkQueue queue = VK_NULL_HANDLE;
  VkCommandPool commandPool = VK_NULL_HANDLE;
  bool deviceAddresses = false;

  // The SPIR-V module metallibPath names, loaded when the first pipeline is
  // resolved; an entry point is a dispatch's pipelineName.
  std::string libraryPath;
  VkShaderModule module = VK_NULL_HANDLE;

  double keepAliveSeconds = 0;
  double commandTimeoutSeconds = 0;
  std::function<void()> operationGuard;
  std::function<bool()> waitInterrupt;
  std::atomic<bool> stopped{false};
  std::atomic<bool> unhealthy{false};
  std::string unhealthyWhy;

  // One command in flight, as MetalBackend.hpp's contract states.
  std::atomic<bool> inFlight{false};
  std::weak_ptr<CommandTicket::State> current;
  std::shared_ptr<SharedEventQueue> eventQueue;

  // The runner serializes commands that carry event steps: it submits their
  // segments in order, fires each Signal once the segment's fence completes,
  // holds a Wait's segment until the event's value is reached, and runs each
  // host step's work between fences.
  std::mutex runnerMutex;
  std::condition_variable runnerReady;
  std::deque<std::function<void()>> runnerWork;
  bool runnerStopping = false;
  std::thread runner;
  bool runnerStarted = false;

  struct CachedPipeline {
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
  };
  // Pipelines by entry point and specialization constants.
  std::vector<std::pair<std::string, std::vector<uint32_t>>> pipelineKeys;
  std::vector<CachedPipeline> pipelines;
  uint64_t pipelinesWhileServing = 0;
  bool serving = false;

  MetalMemoryStats stats;
  uint64_t allocatedBytes = 0, peakAllocatedBytes = 0;

  VulkanImpl(std::string path, double keepAlive, double timeout);
  ~VulkanImpl();

  void fail(std::string reason);
  std::shared_ptr<vk::Allocation> allocate(uint64_t bytes, BufferStorage storage,
                                                           bool addressed = false, std::string_view label = "");
  void free(const vk::Allocation &allocation);
  void *map(const vk::Allocation &allocation);
  uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags prefer) const;
  void ensureModule();
  const CachedPipeline &pipeline(const ComputeDispatch &dispatch);
  // Encodes dispatches into a fresh command buffer: one descriptor pool
  // (out-param), transients for its bytes and tables, a barrier between
  // dispatches. `transients` and `touched` keep what it needs until its
  // fence completes.
  VkCommandBuffer encode(std::span<const ComputeDispatch> dispatches, VkDescriptorPool *poolOut,
                         std::vector<vk::Transient> &transients,
                         std::vector<std::shared_ptr<vk::Allocation>> &touched);
  VkFence submitBuffer(VkCommandBuffer buffer);
  void startRunner();
  void runCommand(const Command &command, std::shared_ptr<CommandTicket::State> state);
  // Frees what a finished ticket owns: its transient buffers, descriptor
  // pools, command buffers and fences, after the last fence is signaled.
  void ticketCleanup(const std::shared_ptr<CommandTicket::State> &state);
  void finish(std::shared_ptr<CommandTicket::State> state, const std::string &error = {});
  bool awaitEventValue(const SharedEvent &event, uint64_t value);
};

// Waits on `fence` in slices, honoring the command timeout and the wait
// interrupt. True when the fence was signaled.
bool waitFence(VulkanImpl &impl, VkFence fence);

// MetalBackend's pimpl is the Vulkan implementation itself.
struct MetalBackend::Impl : VulkanImpl {
  using VulkanImpl::VulkanImpl;
};

} // namespace splash::metal

#endif // !__APPLE__
