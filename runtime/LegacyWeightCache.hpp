#pragma once

#include "StderrLine.hpp"

#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <ios>
#include <system_error>

namespace splash {

// Reports the prepared weights Splash 1.1 left at `path`, which no later version reads or
// removes; the files are the user's to delete.
inline void reportLegacyWeightCache(const std::filesystem::path &path) noexcept {
  try {
    std::error_code ignored;
    if (!std::filesystem::is_directory(std::filesystem::symlink_status(path, ignored)))
      return;
    std::uintmax_t bytes = 0;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(path))
      if (!entry.is_symlink() && entry.is_regular_file())
        bytes += entry.file_size();
    // Written read-only, so a plain rm -r asks about them file by file.
    if (bytes)
      logLine("Splash 1.1's prepared weights in ", path.string(), " hold ", std::fixed,
              std::setprecision(1), static_cast<double>(bytes) / (1ULL << 30),
              " GiB, which nothing reads now: rm -rf \"", path.string(), "\" frees them");
  } catch (...) {
    // Diagnostics must not affect startup.
  }
}

} // namespace splash
