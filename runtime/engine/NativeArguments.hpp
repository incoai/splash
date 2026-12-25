#pragma once

#include "engine/Engine.hpp"
#include "engine/RuntimeResources.hpp"

#include <cstdint>
#include <stdexcept>

namespace splash::engine {

class UsageError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class ModelRootError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The serve-native command line; server/server.py `_native_command` writes it.
struct NativeArguments final {
  // Its model is as served for maxContext (model::servedFor); an empty cacheRoot stands for
  // ~/Library/Caches/Splash/prefix-cache.
  RuntimeResourcesConfig resources{.cacheDisk = {.automatic = true}};
  bool residentTarget = false;
  // Zero for auto.
  uint32_t maxContext = 0;
  SchedulerConfig scheduling;
  uint32_t gpuSharePercent = 100;
  bool preventIdleSleep = true;
};

// Also inspects the model root. Throws UsageError or ModelRootError.
[[nodiscard]] NativeArguments parseNativeArguments(int argc,
                                                   const char *const *argv);

} // namespace splash::engine
