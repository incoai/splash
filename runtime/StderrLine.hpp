#pragma once

#include <unistd.h>

#include <cerrno>
#include <ctime>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>

namespace splash {

// Threads take turns: lines run past PIPE_BUF (512 bytes), beyond which a pipe may
// interleave their writes.
inline void writeStderrLine(std::string_view text) noexcept {
  try {
    std::string line(text);
    line += '\n';
    static std::mutex writing;
    const std::lock_guard<std::mutex> hold(writing);
    for (std::string_view rest = line; !rest.empty();) {
      const ssize_t written = ::write(STDERR_FILENO, rest.data(), rest.size());
      if (written < 0 && errno == EINTR)
        continue;
      if (written <= 0)
        return;
      rest.remove_prefix(static_cast<size_t>(written));
    }
  } catch (...) {
    // Diagnostics must not affect startup or serving.
  }
}

// One bounded line in the form of server/diagnostics.py print_status, control characters
// as spaces.
template <typename... Parts> void logLine(const Parts &...parts) noexcept {
  try {
    std::ostringstream text;
    (text << ... << parts);
    const std::string message = text.str();
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    char timestamp[32] = "--:--:--";
    if (localtime_r(&now, &local))
      std::strftime(timestamp, sizeof(timestamp), "%Y-%m-%dT%H:%M:%S%z", &local);
    std::ostringstream line;
    line << timestamp << ' ';
    for (unsigned char character : std::string_view(message).substr(0, 768))
      line << (character < 32 || character == 127 ? ' ' : char(character));
    if (message.size() > 768) line << "...";
    writeStderrLine(line.str());
  } catch (...) {
    // Diagnostics must not affect startup or serving.
  }
}

// A fault the runtime goes on serving past, in the form of server/server.py's warnings.
template <typename... Parts> void logWarning(const Parts &...parts) noexcept {
  logLine("Warning · ", parts...);
}

} // namespace splash
