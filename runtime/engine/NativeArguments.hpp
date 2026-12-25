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
  // Zero for auto.
  uint32_t maxContext = 0;
  SchedulerConfig scheduling;
  // The model root holds a single-sequence target (model::NemoChonk::isResidentRoot), which resources.model
  // does not describe.
  bool residentTarget = false;
  // --cache-point-spacing TOKENS and --cache-first oldest|newest: how far
  // apart a persistent cache copies a conversation's newest points, from
  // WriteBehind::kMinimumTokens, and which of those due goes first.
  uint32_t cachePointSpacingTokens = WriteBehind::kMinimumTokens;
  bool cacheNewestPointFirst = false;
  // --prefill-checkpoints TOKENS: how far apart a prompt read from its start
  // leaves states, whole prefill chunks, 0 for none; 4K without.
  std::optional<uint32_t> prefillCheckpointTokens;
  uint32_t gpuSharePercent = 100;
  bool preventIdleSleep = true;
};

// Also inspects the model root. Throws UsageError or ModelRootError.
[[nodiscard]] NativeArguments parseNativeArguments(int argc,
                                                   const char *const *argv);

} // namespace splash::engine
