#import "ane/Awake.hpp"

#include "ane/Program.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <optional>
#include <span>
#include <string>

namespace splash::ane {
namespace {

// The driver places a program's jobs, and those of two that wait at once go to an Ultra's two engines.
constexpr uint32_t kPrograms = 2, kRows = 32;
constexpr auto kInterval = std::chrono::seconds(1);
// Less than macOS waits before it turns the engine off: 4 s kept it on, 5 s on an M3 Ultra did not.
constexpr auto kOff = std::chrono::seconds(4);

} // namespace

struct Awake::State final {
  struct Lane final {
    std::unique_ptr<Program> program;
    std::optional<Program::Binding> binding;
    metal::SharedEvent event;
    uint64_t value = 0;
  };
  std::array<Lane, kPrograms> lanes;
  std::atomic<uint32_t> running{0};
  std::atomic<bool> failed{false};
  AwakeClock::time_point last{};
};

Awake::Awake(metal::MetalBackend &backend) : state_(std::make_shared<State>()) {
  for (uint32_t index = 0; index < kPrograms; ++index) {
    State::Lane &lane = state_->lanes[index];
    // A width of its own, as equal programs may share an engine.
    const uint32_t width = 64 * (index + 1);
    const Surface x = Surface::create(backend, kRows, width, Surface::Element::Float16),
                  y = Surface::create(backend, kRows, width, Surface::Element::Float16);
    const std::string type = "tensor<fp16, [1, 1, " + std::to_string(kRows) + ", " + std::to_string(width) + "]>";
    lane.program = std::make_unique<Program>(
        "program(1.3)\n{\n    func awake<ios18>(" + x.bufferType(kRows, width) + " x0) {\n        " + type +
            " x = tensor_buffer_to_tensor<ios17>(input = x0);\n        " + type + " s = add(x = x, y = x);\n        " +
            y.bufferType(kRows, width) +
            " y = tensor_to_tensor_buffer<ios17>(input = s, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
            "strides = tensor<int64, [4]>(" +
            y.strides(kRows) + "));\n    } -> (y);\n}\n",
        std::span<const uint8_t>{}, Program::Limits{std::chrono::seconds(30), {}});
    lane.binding = lane.program->bind(lane.program->procedure("awake"), std::array{x}, y);
    lane.event = backend.newSharedEvent();
  }
}

Awake::~Awake() = default;

void Awake::worked() noexcept { state_->last = AwakeClock::now(); }

std::optional<AwakeClock::duration> Awake::keep() noexcept {
  State &state = *state_;
  const AwakeClock::duration idle = AwakeClock::now() - state.last;
  if (state.failed || idle > kOff) return std::nullopt;
  if (idle < kInterval) return kInterval - idle;
  if (state.running) return kInterval;
  state.last = AwakeClock::now();
  try {
    for (State::Lane &lane : state.lanes) {
      ++state.running;
      lane.program->enqueue(*lane.binding, lane.event, lane.value + 1, lane.value + 2, [held = state_](bool success) {
        if (!success) held->failed = true;
        --held->running;
      });
      lane.value += 2;
    }
  } catch (...) {
    state.failed = true;
  }
  // Released together, so that one engine doesn't take both.
  for (const State::Lane &lane : state.lanes)
    if (lane.value) lane.event.signal(lane.value - 1);
  return kInterval;
}

} // namespace splash::ane
