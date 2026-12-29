#pragma once

#include <sys/sysctl.h>

#include <cstddef>
#include <cstdint>

namespace splash::cpu {

// True when the core supports a wait-for-event timeout (WFET).
inline bool dozes() noexcept {
  static const bool value = [] {
    int has = 0;
    size_t bytes = sizeof has;
    return !sysctlbyname("hw.optional.arm.FEAT_WFxT", &has, &bytes, nullptr, 0) && has == 1;
  }();
  return value;
}

// For polling GPU, Neural Engine, or thread work expected within milliseconds, rests for up to one microsecond or until
// an event. No wake is needed; the rest adds at most about one microsecond, plus scheduler delay. On M4 Pro, two
// waiting threads used 1.0 W versus 8.1 W with yield. Cores without timed wait yield.
inline void doze() noexcept {
  if (!dozes()) {
    __builtin_arm_yield();
    return;
  }
  uint64_t now = 0, hertz = 0;
  __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
  __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(hertz));
  register uint64_t until __asm__("x0") = now + hertz / 1'000'000;
  __asm__ volatile(".inst 0xd5031000" : : "r"(until) : "memory"); // wfet x0, which the assembler takes only for newer targets
}

} // namespace splash::cpu
