#pragma once

#include "TestEngine.hpp"
#include "TestMetalStatistics.hpp"
#include "engine/MemoryGovernor.hpp"
#include "metal/MetalBackend.hpp"

#include <deque>
#include <memory>
#include <string>

// Defines the backend's memory statistics for a test without a GPU: include it in one translation unit alone.
namespace splash::metal {

struct MetalBackend::Impl {};
MetalBackend::MetalBackend(std::string, double, double)
    : impl_(std::make_unique<Impl>()) {}
MetalBackend::~MetalBackend() = default;
MetalMemoryStats MetalBackend::memoryStats() const noexcept {
  return test::metalStatistics();
}
MetalMemoryStats MetalBackend::refreshMemoryStats() const noexcept {
  return test::metalStatistics();
}

} // namespace splash::metal

namespace splash::test {

// A limit and a host far beyond any test's memory, for engines built without a governor.
inline engine::MemoryGovernor *newAmpleGovernor() {
  static metal::MetalBackend backend("");
  static std::deque<engine::MemoryGovernor> governors;
  constexpr uint64_t ample = 1ULL << 50;
  engine::MemoryGovernor &governor = governors.emplace_back(
      backend, ample, 1, 0, [] { return std::optional<engine::HostMemory>({ample, ample}); }, 0);
  return &governor;
}
inline const bool kAmpleGovernorSet = (ampleGovernor = &newAmpleGovernor, true);

} // namespace splash::test
