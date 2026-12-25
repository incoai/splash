// When the Neural Engine split pauses and stops for losing to the GPU alone (ops/AneFfnCalibration.cpp).

#include "TestChecks.hpp"
#include "ops/AneFfnCalibration.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace splash::ops::ane_ffn;
using splash::AwakeClock;
using splash::test::require;
using std::chrono::minutes;
using std::chrono::seconds;
using Verdict = Pause::Verdict;

// Milliseconds a layer of the GPU alone by rows, and of the rest of the layer, as an M5 Pro and an M6 timed them.
const Breaker kM5Pro({{{512, 6.06275}, {2048, 23.5735625}}}, 13.4039438);
const Breaker kM6({{{512, 16.3128333}, {2048, 63.4825522}}}, 32.7093027);
// The 27B's last layer runs on the GPU alone.
constexpr uint32_t kLayers = 63;

// A command loses when its evaluations take as long as the GPU alone takes its layers.
void testCommands() {
  for (const double milliseconds : {2330.0, 3341.1, 4133.1, 20060.3, 29472.2})
    require(!kM5Pro.judge(2048, kLayers, true, milliseconds).empty(),
            std::to_string(milliseconds) + " ms of the Neural Engine over a command did not lose on its own");
  require(kM5Pro.judge(2048, kLayers, true, 4133.1) ==
              "losing to the GPU alone (41.8 ms on the Neural Engine per 2048-row layer against 23.6 ms on the GPU "
              "alone)",
          "a losing command's reason is not the Neural Engine's time against the GPU alone's");
  for (const double milliseconds : {1545.0, 1565.8, 2329.0})
    require(kM5Pro.judge(2048, kLayers, true, milliseconds).empty(),
            std::to_string(milliseconds) + " ms of the Neural Engine over a command lost to the GPU alone");
}

// A loss pauses the split; the first split command after the pause probes: a win resumes it, a loss stops it.
void testPause() {
  const AwakeClock::time_point start = AwakeClock::now();
  const auto at = [&](AwakeClock::duration since) { return start + since; };
  Pause pause;
  require(pause.finished(at(seconds(0)), true, false) == Verdict::Kept && !pause.paused(),
          "a command that won paused the split");
  require(pause.finished(at(seconds(10)), true, true) == Verdict::Paused && pause.paused() &&
              pause.until() == at(seconds(10) + minutes(5)),
          "a command that lost did not pause the split for five minutes");
  for (const AwakeClock::duration since : {minutes(1), minutes(5)})
    require(pause.finished(at(since), false, false) == Verdict::Kept && pause.paused(),
            "a command on the GPU alone ended the pause before its end");
  require(pause.finished(at(seconds(10) + minutes(5)), false, false) == Verdict::Kept && !pause.paused(),
          "the first command to finish at the pause's end did not end it");
  require(pause.finished(at(minutes(6)), true, false) == Verdict::Kept && !pause.paused(),
          "a probe that won did not resume the split");
  require(pause.finished(at(minutes(30)), true, true) == Verdict::Paused && pause.until() == at(minutes(35)),
          "a loss after a probe that won did not pause the split for five minutes again");
  require(pause.finished(at(minutes(36)), false, false) == Verdict::Kept && !pause.paused() &&
              pause.finished(at(minutes(37)), false, false) == Verdict::Kept,
          "commands on the GPU alone after the pause's end changed the split");
  require(pause.finished(at(minutes(38)), true, true) == Verdict::Stopped, "a probe that lost did not stop the split");

  // A pause after a probe that won is never longer than the first.
  Pause days;
  AwakeClock::duration since = seconds(0);
  for (int loss = 0; loss < 100; ++loss, since += std::chrono::hours(1))
    require(days.finished(at(since), true, true) == Verdict::Paused && days.until() == at(since + minutes(5)) &&
                days.finished(at(since + minutes(5)), false, false) == Verdict::Kept &&
                days.finished(at(since + minutes(6)), true, false) == Verdict::Kept,
            "a pause after " + std::to_string(loss) + " others was not five minutes");
}

// The slowest command each Mac's healthy split ran in minutes of prefill does not trip, nor one 5.3% slower.
void testWarm() {
  struct Command {
    const char *mac;
    const Breaker &breaker;
    uint32_t rows;
    bool pipelined;
    double milliseconds;
  };
  const Command slowest[] = {{"the M5 Pro's two steps", kM5Pro, 2048, true, 1565.8},
                             {"the M5 Pro's two steps, a slow half minute", kM5Pro, 2048, true, 1841.1},
                             {"the M5 Pro's one step at its least rows", kM5Pro, 640, false, 387.6},
                             {"the M5 Pro's hottest one step", kM5Pro, 2048, false, kLayers * 21.2},
                             {"the M6's two steps", kM6, 2048, true, 2499.0}};
  Pause pause;
  AwakeClock::time_point now = AwakeClock::now();
  for (const Command &command : slowest)
    for (const double slower : {1.0, 1.053}) {
      const std::string losing =
          command.breaker.judge(command.rows, kLayers, command.pipelined, slower * command.milliseconds);
      now += seconds(3);
      require(losing.empty() && pause.finished(now, true, false) == Verdict::Kept,
              std::string(command.mac) + ", warm, tripped the breaker: " + losing);
    }
}

// A command's 64 buffers in seconds, ascending: one layer in four reads the whole history, and the last few stalled.
std::vector<double> buffers(double usual, double attending, double stalled = 0.0) {
  std::vector<double> result(48, usual);
  result.resize(stalled ? 62 : 64, attending);
  result.resize(64, stalled);
  return result;
}

void testLate() {
  require(late({buffers(0.017, 0.017, 1.52), 1.51}) == Late::NeuralEngine &&
              late({buffers(0.017, 0.6, 11.2), 10.6}) == Late::NeuralEngine,
          "a late evaluation's buffer did not name the Neural Engine");
  require(late({buffers(0.017, 0.017, 1.83), 0.040}) == Late::Gpu &&
              late({buffers(0.017, 0.6, 13.6), 0.0124}) == Late::Gpu,
          "a buffer whose evaluations were on time did not name the GPU");
  require(!late({buffers(0.017, 0.017, 0.9), 0.9}) && !late({buffers(0.2, 0.2, 1.9), 0.7}) && !late({}),
          "a buffer under 1 s or under ten times the others stalled");
  require(!late({buffers(0.040, 1.2), 0.0124}), "attention over a long history stalled");
}

void testShared() {
  const double alone = *kM5Pro.alone(640, 1, true) / 1000.0;
  require(!shared({buffers(0.0102, 0.0102), 0.0, alone}) && !shared({buffers(0.0102, 0.6), 0.0, alone}) &&
              !shared({buffers(0.0102, 0.6)}),
          "a command that had the GPU to itself, or no time of the GPU alone, shared it");
  require(shared({buffers(2.1 * alone, 0.6), 0.0, alone}) && !shared({buffers(1.9 * alone, 0.6), 0.0, alone}),
          "a command shared the GPU at other than twice the GPU alone's");
  require(!Breaker().alone(2048, kLayers, true), "a breaker never given the GPU alone had a time for it");
}

} // namespace

int main() {
  try {
    testCommands();
    testPause();
    testWarm();
    testLate();
    testShared();
    std::cout << "ane ffn breaker tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "ane ffn breaker tests failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
