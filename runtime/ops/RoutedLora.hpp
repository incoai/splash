#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/RoutedLora.h"

#include <cstdint>

namespace splash::ops {

using ::RoutedLoraEntry;

// One block's routed-expert updates. Entries are ordered by projection
// (gate, up, down), then by logical expert; rank zero means absent.
struct RoutedLoraLayer final {
  metal::MetalBuffer weights;
  metal::MetalBuffer entries;
  uint32_t maxRank = 0;
  uint32_t projectionMask = 0;
};

struct RoutedLoraOwner final {
  const RoutedLoraLayer *layer = nullptr;
  uint32_t rowBegin = 0;
  uint32_t rowEnd = 0;
};

} // namespace splash::ops
