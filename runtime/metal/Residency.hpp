#pragma once

#include "AwakeClock.hpp"
#include "MetalBackend.hpp"

#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>

namespace splash::metal {

// Keeps a backend's buffers resident: Metal holds a request about two seconds, so a heartbeat renews it until keepAlive
// passes without a command. Never attach the set to the queue: each command would wait for all of it.
class Residency final {
public:
  // Metal ends residency only at its next GPU operation: this kernel writes one word of its buffer 0.
  static constexpr std::string_view kKickPipeline = "residency_kick";

  Residency(id<MTLDevice> device, id<MTLComputePipelineState> kick,
            double keepAliveSeconds)
      : kick_(kick), keepAlive_(keepAliveSeconds) {
    set_ = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                           error:nil];
    kickQueue_ = [device newCommandQueue];
    kickTarget_ = [device newBufferWithLength:sizeof(uint32_t)
                                      options:MTLResourceStorageModePrivate];
    if (!set_ || !kickQueue_ || !kickTarget_)
      throw MetalBackendError("unable to create the Metal residency set");
    queue_ = dispatch_queue_create(
        "splash.metal.residency",
        dispatch_queue_attr_make_with_autorelease_frequency(
            DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM));
    heartbeat_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue_);
    dispatch_source_set_event_handler(heartbeat_, ^{ beat(); });
    dispatch_activate(heartbeat_);
  }

  ~Residency() {
    dispatch_source_cancel(heartbeat_);
    // Runs after any beat or request already queued: they use this object.
    dispatch_sync(queue_, ^{
      std::lock_guard lock(mutex_);
      if (held_) [set_ endResidency];
    });
  }

  Residency(const Residency &) = delete;
  Residency &operator=(const Residency &) = delete;

  void add(id<MTLBuffer> buffer) {
    dispatch_sync(queue_, ^{
      [set_ addAllocation:buffer];
      [set_ commit];
      lastResidency_ = AwakeClock::now();
    });
    use();
  }

  void remove(id<MTLBuffer> buffer) {
    remove(std::span<const id<MTLBuffer>>(&buffer, 1));
  }

  void remove(std::span<const id<MTLBuffer>> buffers) {
    if (buffers.empty()) return;
    dispatch_sync(queue_, ^{
      for (const id<MTLBuffer> &buffer : buffers) [set_ removeAllocation:buffer];
      [set_ commit];
      lastResidency_ = AwakeClock::now();
    });
  }

  // Marks a command; a lapsed set is requested again off the caller's thread.
  void use() {
    {
      std::lock_guard lock(mutex_);
      lastUse_ = AwakeClock::now();
      if (held_) return;
      held_ = true;
    }
    dispatch_async(queue_, ^{
      [set_ requestResidency];
      lastResidency_ = AwakeClock::now();
      dispatch_source_set_timer(heartbeat_, dispatch_time(DISPATCH_TIME_NOW, kBeat),
                                kBeat, kBeat / 10);
    });
  }

private:
  static constexpr uint64_t kBeat = 500 * NSEC_PER_MSEC;
  // Metal holds a request about two seconds, so a commit or request within one second skips renewal.
  static constexpr auto kRenewInterval = std::chrono::seconds(1);

  void beat() {
    bool lapsed;
    {
      std::lock_guard lock(mutex_);
      lapsed = AwakeClock::now() - lastUse_ >= keepAlive_;
      held_ = !lapsed;
    }
    if (!lapsed) {
      const AwakeClock::time_point now = AwakeClock::now();
      if (!lastResidency_ || now - *lastResidency_ >= kRenewInterval) {
        [set_ requestResidency];
        lastResidency_ = now;
      }
      return;
    }
    lastResidency_.reset();
    dispatch_source_set_timer(heartbeat_, DISPATCH_TIME_FOREVER, 0, 0);
    [set_ endResidency];
    kickResidencyEnd();
  }

  void kickResidencyEnd() {
    id<MTLCommandBuffer> command = [kickQueue_ commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:kick_];
    [encoder setBuffer:kickTarget_ offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    [command commit];
  }

  __strong id<MTLComputePipelineState> kick_ = nil;
  __strong id<MTLResidencySet> set_ = nil;
  __strong id<MTLCommandQueue> kickQueue_ = nil;
  __strong id<MTLBuffer> kickTarget_ = nil;
  __strong dispatch_queue_t queue_ = nil;
  __strong dispatch_source_t heartbeat_ = nil;
  const std::chrono::duration<double> keepAlive_;
  std::mutex mutex_;
  AwakeClock::time_point lastUse_;
  bool held_ = false;
  // Accessed only on serial queue_.
  std::optional<AwakeClock::time_point> lastResidency_;
};

} // namespace splash::metal
