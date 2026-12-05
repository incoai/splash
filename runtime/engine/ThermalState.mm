#include "engine/ThermalState.hpp"

#if defined(__APPLE__)
#import <Foundation/Foundation.h>
#endif

namespace splash::engine {

ThermalState queryThermalState() noexcept {
#if defined(__APPLE__)
  // The control pass asks twice a second for as long as the engine runs, on
  // a thread whose outer pool never drains; this one keeps whatever the
  // query autoreleases from piling up there.
  @autoreleasepool {
    switch (NSProcessInfo.processInfo.thermalState) {
    case NSProcessInfoThermalStateNominal:
      return ThermalState::Nominal;
    case NSProcessInfoThermalStateFair:
      return ThermalState::Fair;
    case NSProcessInfoThermalStateSerious:
      return ThermalState::Serious;
    case NSProcessInfoThermalStateCritical:
      return ThermalState::Critical;
    }
    return ThermalState::Critical;
  }
#else
  // Linux exposes no portable whole-system thermal state; /sys/class/thermal
  // names per-zone sensors with no shared severity scale, so the engine
  // reports nominal until a platform reader lands.
  return ThermalState::Nominal;
#endif
}

} // namespace splash::engine
