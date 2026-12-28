#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace splash::engine {

// One directory a cache namespace, locked by one process. After repeated early failures the next start empties it.
class CacheDirectory final {
public:
  // Hex digits of a 128-bit digest. No path can break such a name, and no directory of the user's is taken for a cache.
  static constexpr size_t kNamespaceDigits = 32;

  // A cache nobody held when it was looked at; `bytes` is what its files occupy.
  struct Idle final {
    std::filesystem::path path;
    std::chrono::system_clock::time_point lastUsed;
    uint64_t bytes = 0;
  };

  // Null if another process holds the lock past lockWait. Throws for a bad name or a directory not ours alone.
  [[nodiscard]] static std::unique_ptr<CacheDirectory>
  open(const std::filesystem::path &root, std::string_view cacheNamespace,
       std::chrono::milliseconds lockWait, const std::function<bool()> &cancelled = {});
  // Caches whose lock nobody holds, not even this process; oldest first. Those that cannot be read are left out.
  [[nodiscard]] static std::vector<Idle> idle(const std::filesystem::path &root) noexcept;
  // Removes caches unused for staleAfter, except those locked by now. Failures are not reported. Returns the bytes of
  // those in plain text.
  static uint64_t removeStale(const std::vector<Idle> &caches, std::chrono::hours staleAfter) noexcept;
  // Deletes only the cache's known files; false if someone holds the cache or has used it since, or if a file stays.
  static bool remove(const Idle &cache) noexcept;
  ~CacheDirectory();
  CacheDirectory(const CacheDirectory &) = delete;
  CacheDirectory &operator=(const CacheDirectory &) = delete;

  [[nodiscard]] const std::filesystem::path &path() const noexcept { return path_; }
  [[nodiscard]] std::filesystem::path kvSlots() const { return path_ / "kv.slots"; }
  [[nodiscard]] std::filesystem::path kvRecords() const { return path_ / "kv.records"; }
  [[nodiscard]] std::filesystem::path kvWindowSlots() const { return path_ / "kv-window.slots"; }
  [[nodiscard]] std::filesystem::path kvWindowRecords() const { return path_ / "kv-window.records"; }
  [[nodiscard]] std::filesystem::path stateSlots() const { return path_ / "state.slots"; }
  [[nodiscard]] std::filesystem::path stateRecords() const { return path_ / "state.records"; }
  // Generated replies' tokens, which text does not always encode to. Only the server uses it, under its engine's lock.
  [[nodiscard]] std::filesystem::path replies() const { return path_ / "splash-replies"; }
  // The most `replies` takes; set aside from the quota.
  static constexpr uint64_t kRepliesBytes = uint64_t{64} << 20;
  // Why this start found the cache emptied; empty otherwise.
  [[nodiscard]] const std::string &coldReason() const noexcept { return coldReason_; }
  // The last process served and did not close cleanly.
  [[nodiscard]] bool uncleanExit() const noexcept { return uncleanExit_; }

  // Starts the probation; until close() the process counts as having ended uncleanly.
  void beginServing();
  // From now on neither this process's failures nor earlier ones count toward emptying the cache.
  void endProbation();
  // Call only once the tier's files are on the drive.
  void close();

private:
  CacheDirectory(std::filesystem::path path, int directory, int lock);
  // Both are durable when they return.
  void mark(const char *name);
  void unmark(const char *name);

  std::filesystem::path path_;
  int directory_ = -1;
  int lock_ = -1;
  std::string coldReason_;
  bool uncleanExit_ = false;
};

} // namespace splash::engine
