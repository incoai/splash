#include "engine/ThermalState.hpp"

#import <Foundation/Foundation.h>

namespace splash::engine {

ThermalState queryThermalState() noexcept {
  // The calling thread's outer pool never drains.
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
}

} // namespace splash::engine
