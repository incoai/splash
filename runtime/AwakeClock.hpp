#pragma once

#include <time.h>

#include <chrono>
#include <cstdio>
#include <string>

namespace splash {

// As the server's time.monotonic(); the standard steady clock counts sleep too.
struct AwakeClock final {
  using duration = std::chrono::nanoseconds;
  using rep = duration::rep;
  using period = duration::period;
  using time_point = std::chrono::time_point<AwakeClock>;
  static constexpr bool is_steady = true;

  [[nodiscard]] static time_point now() noexcept {
    return time_point(
        duration(static_cast<rep>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW))));
  }
};

[[nodiscard]] inline double millisecondsSince(AwakeClock::time_point start) noexcept {
  return std::chrono::duration<double, std::milli>(AwakeClock::now() - start).count();
}

[[nodiscard]] inline double awakeMilliseconds() noexcept {
  return std::chrono::duration<double, std::milli>(AwakeClock::now().time_since_epoch())
      .count();
}

[[nodiscard]] inline std::string secondsText(AwakeClock::duration duration) {
  char text[32];
  std::snprintf(text, sizeof text, "%g", std::chrono::duration<double>(duration).count());
  return text;
}

} // namespace splash
