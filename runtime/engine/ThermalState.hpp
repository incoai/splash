#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace splash::engine {

enum class ThermalState : uint8_t {
  Nominal,
  Fair,
  Serious,
  Critical,
};

[[nodiscard]] inline const char *thermalStateName(ThermalState state) noexcept {
  switch (state) {
  case ThermalState::Nominal:
    return "nominal";
  case ThermalState::Fair:
    return "fair";
  case ThermalState::Serious:
    return "serious";
  case ThermalState::Critical:
    return "critical";
  }
  return "critical";
}

// A state this build does not know reads as critical.
[[nodiscard]] ThermalState queryThermalState() noexcept;

// Returns a line for each transition, and none for a nominal first state.
class ThermalStateReporter final {
public:
  [[nodiscard]] std::string update(ThermalState state) {
    const std::optional<ThermalState> previous = state_;
    state_ = state;
    if (previous == state || (!previous && state == ThermalState::Nominal))
      return {};
    std::string line = "Thermal state: ";
    if (previous)
      line = line + thermalStateName(*previous) + " → ";
    return line + thermalStateName(state);
  }
  [[nodiscard]] ThermalState state() const noexcept {
    return state_.value_or(ThermalState::Nominal);
  }

private:
  std::optional<ThermalState> state_;
};

} // namespace splash::engine
