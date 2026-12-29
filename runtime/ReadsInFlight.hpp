#pragma once

#include "AwakeClock.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace splash {

// macOS can keep a read for good, with no error that names it and a process that no signal ends.
class ReadsInFlight final {
  struct Shard;

public:
  // A read of `bytes` at `offset` of `file`, listed until this goes.
  class Read final {
  public:
    Read(std::string_view file, uint64_t offset, uint64_t bytes) : file_(file), offset_(offset), bytes_(bytes) {
      const std::lock_guard lock(shard_.mutex);
      shard_.reads.push_back(this);
    }
    ~Read() {
      const std::lock_guard lock(shard_.mutex);
      std::erase(shard_.reads, this);
    }
    Read(const Read &) = delete;
    Read &operator=(const Read &) = delete;

  private:
    friend class ReadsInFlight;
    Shard &shard_ = shards()[std::hash<std::thread::id>{}(std::this_thread::get_id()) % shards().size()];
    const std::string_view file_;
    const uint64_t offset_, bytes_;
    const AwakeClock::time_point start_ = AwakeClock::now();
  };

  // The read that has been out longest, as the end of a failure's message; empty where none has for `leastSeconds`.
  [[nodiscard]] static std::string describeOldest(double leastSeconds) {
    std::ostringstream oldest;
    double longest = leastSeconds;
    for (Shard &shard : shards()) {
      const std::lock_guard lock(shard.mutex);
      for (const Read *read : shard.reads) {
        const double seconds = std::chrono::duration<double>(AwakeClock::now() - read->start_).count();
        if (seconds < longest) continue;
        longest = seconds;
        oldest.str({});
        oldest << "; the oldest read of the SSD still out: " << read->bytes_ << " bytes at " << read->offset_ << " of "
               << read->file_ << ", for " << seconds << " s";
      }
    }
    return oldest.str();
  }

private:
  // The reads of a few threads, so that readers of small rows do not wait for one lock.
  struct alignas(128) Shard final {
    std::mutex mutex;
    std::vector<const Read *> reads;
  };
  // Never destroyed: a read can outlast the process's statics.
  static std::array<Shard, 64> &shards() {
    static auto &shards = *new std::array<Shard, 64>;
    return shards;
  }
};

} // namespace splash
