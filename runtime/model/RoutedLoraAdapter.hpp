#pragma once

#include "ops/RoutedLora.hpp"

#include <cstdint>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::metal { class MetalBackend; }
namespace splash::model {
class SafetensorsCheckpoint;
struct LoraAdapterLayout;
struct LoraPackingDevice;
struct LoraLayerTargets;

// Physical routed geometry by weight layer; zero dimensions mean no experts.
struct RoutedLoraShape final {
  uint32_t experts = 0, hidden = 0, intermediate = 0;
  bool operator==(const RoutedLoraShape &) const = default;
};

// The checkpoint must outlive the plan. Construction validates all claimed
// tensor headers and geometry; packing also validates values and file identity.
class RoutedLoraPlan final {
public:
  [[nodiscard]] const std::set<std::string, std::less<>> &claimedTensorNames() const noexcept;
  [[nodiscard]] uint64_t bytes() const noexcept;
  [[nodiscard]] std::vector<ops::RoutedLoraLayer> geometry() const;
  [[nodiscard]] std::vector<ops::RoutedLoraLayer> pack(const LoraPackingDevice &device,
                                                        std::span<const LoraLayerTargets> targets = {}) const;
  [[nodiscard]] std::vector<ops::RoutedLoraLayer> pack(metal::MetalBackend &backend) const;
private:
  struct Impl;
  explicit RoutedLoraPlan(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
  std::shared_ptr<const Impl> impl_;
  [[nodiscard]] ops::RoutedLoraLayer packLayerInto(uint32_t, const metal::MetalBuffer &, uint64_t &) const;
  friend RoutedLoraPlan planRoutedLora(const SafetensorsCheckpoint &, const LoraAdapterLayout &,
                                      std::span<const RoutedLoraShape>, std::span<const std::string>);
};

[[nodiscard]] RoutedLoraPlan planRoutedLora(const SafetensorsCheckpoint &checkpoint, const LoraAdapterLayout &layout,
                                             std::span<const RoutedLoraShape> layers,
                                             std::span<const std::string> targetParameters = {});
} // namespace splash::model
