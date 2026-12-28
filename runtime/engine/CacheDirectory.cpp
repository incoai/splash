#include "engine/CacheDirectory.hpp"
#include "AwakeClock.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace splash::engine {
namespace {

constexpr char kLock[] = "lock";
constexpr char kServing[] = "serving";
constexpr char kProbation[] = "probation";
// Set when a start fails within its probation; the next one that also fails empties the cache.
constexpr char kFailedProbation[] = "failed-probation";
// Nothing else in a cache directory is ever touched.
constexpr const char *kCacheFiles[] = {"kv.slots",    "kv.records",    "kv-window.slots",
                                       "kv-window.records", "state.slots", "state.records",
                                       "splash-replies"};
// Made before a cache's first file. Releases until 1.9.2 wrote theirs in plain text and without it.
constexpr char kEncrypted[] = "encrypted";
constexpr const char *kMarks[] = {kServing, kProbation, kFailedProbation, kEncrypted, kLock};

[[noreturn]] void fail(const char *operation) {
  throw std::system_error(errno, std::generic_category(), operation);
}

class Descriptor final {
public:
  explicit Descriptor(int descriptor) noexcept : descriptor_(descriptor) {}
  Descriptor(Descriptor &&other) noexcept : descriptor_(other.release()) {}
  ~Descriptor() {
    if (descriptor_ >= 0)
      ::close(descriptor_);
  }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  Descriptor &operator=(Descriptor &&) = delete;
  [[nodiscard]] int get() const noexcept { return descriptor_; }
  [[nodiscard]] int release() noexcept { return std::exchange(descriptor_, -1); }

private:
  int descriptor_;
};

// For a call safe to repeat after EINTR, so never close().
template <class F> int retryInterrupted(F call) {
  for (unsigned attempt = 0; attempt < 8; ++attempt) {
    const int result = call();
    if (result >= 0 || errno != EINTR)
      return result;
  }
  return -1;
}

bool namespaceName(std::string_view name) noexcept {
  return name.size() == CacheDirectory::kNamespaceDigits &&
         name.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

// Its files are trusted as this process's own, so nobody else may write there.
bool owned(int directory) noexcept {
  struct stat status {};
  return ::fstat(directory, &status) == 0 && status.st_uid == ::geteuid() &&
         !(status.st_mode & (S_IWGRP | S_IWOTH));
}

// Made (0700) when missing; empty when it was removed before it could be opened.
std::optional<Descriptor> openDirectory(const std::filesystem::path &path, const char *what) {
  if (retryInterrupted([&] { return ::mkdir(path.c_str(), 0700); }) < 0 && errno != EEXIST)
    fail(what);
  Descriptor directory(retryInterrupted(
      [&] { return ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW); }));
  if (directory.get() < 0) {
    if (errno == ENOENT)
      return std::nullopt;
    fail(what);
  }
  if (!owned(directory.get()))
    throw std::system_error(std::make_error_code(std::errc::permission_denied),
                            std::string(what) +
                                ": it belongs to another user or others may write to it");
  return directory;
}

bool present(int directory, const char *name) noexcept {
  struct stat status {};
  return ::fstatat(directory, name, &status, AT_SYMLINK_NOFOLLOW) == 0;
}

// False once stale cleanup has removed the lock or directory under a process that waited for it.
bool named(const std::filesystem::path &path, int descriptor) noexcept {
  struct stat held {}, current {};
  return ::fstat(descriptor, &held) == 0 && ::lstat(path.c_str(), &current) == 0 &&
         held.st_dev == current.st_dev && held.st_ino == current.st_ino;
}

// While this is open, no other process serves from the namespace or removes it.
struct Taken final {
  Descriptor directory;
  Descriptor lock;
};

// Empty when another process holds the lock. LOCK_SH is to look, LOCK_EX to remove.
std::optional<Taken> take(const std::filesystem::path &path, int operation) noexcept {
  Descriptor directory(::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
  if (directory.get() < 0 || !owned(directory.get()))
    return std::nullopt;
  Descriptor lock(::openat(directory.get(), kLock, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600));
  if (lock.get() < 0 || ::flock(lock.get(), operation | LOCK_NB) < 0 || !named(path / kLock, lock.get()))
    return std::nullopt;
  return Taken{std::move(directory), std::move(lock)};
}

constexpr std::chrono::system_clock::time_point kNeverUsed{};

// The lock's time says when it was last opened, its files' times when it last served. A cache in plain text counts as
// never used, so the next cleanup removes it.
std::chrono::system_clock::time_point lastUse(const Taken &taken, uint64_t &bytes) noexcept {
  struct stat status {};
  auto lastUsed = ::fstat(taken.lock.get(), &status) == 0 ? status.st_mtimespec.tv_sec : 0;
  bool files = false;
  bytes = 0;
  for (const char *name : kCacheFiles) {
    struct stat file {};
    if (::fstatat(taken.directory.get(), name, &file, AT_SYMLINK_NOFOLLOW) == 0) {
      files = true;
      lastUsed = std::max(lastUsed, file.st_mtimespec.tv_sec);
      bytes += static_cast<uint64_t>(file.st_blocks) * 512;
    }
  }
  const bool plain = files && !present(taken.directory.get(), kEncrypted);
  return plain ? kNeverUsed : std::chrono::system_clock::from_time_t(lastUsed);
}

} // namespace

std::unique_ptr<CacheDirectory>
CacheDirectory::open(const std::filesystem::path &root, std::string_view cacheNamespace,
                     std::chrono::milliseconds lockWait, const std::function<bool()> &cancelled) {
  if (!namespaceName(cacheNamespace))
    throw std::invalid_argument("a cache namespace is 32 lowercase hex digits");
  std::error_code made;
  if (root.has_parent_path() && retryInterrupted([&] {
        std::filesystem::create_directories(root.parent_path(), made);
        errno = made.value();
        return made ? -1 : 0;
      }) < 0)
    throw std::filesystem::filesystem_error("create_directories", root.parent_path(), made);
  if (!openDirectory(root, "open cache root"))
    throw std::system_error(ENOENT, std::generic_category(), "open cache root");
  const std::filesystem::path path = root / cacheNamespace;
  // A restarting server's new engine can race the end of the old one.
  const auto deadline = AwakeClock::now() + lockWait;
  const auto expired = [&] {
    return AwakeClock::now() >= deadline || (cancelled && cancelled());
  };
  std::unique_ptr<CacheDirectory> result;
  for (;;) {
    // Another process may remove the namespace before the lock is made here (ENOENT or EINVAL); then try again.
    std::optional<Descriptor> directory = openDirectory(path, "open cache directory");
    Descriptor lock(directory ? retryInterrupted([&] {
      return ::openat(directory->get(), kLock, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    }) : -1);
    if (lock.get() < 0) {
      if (directory && errno != ENOENT && (errno != EINVAL || named(path, directory->get())))
        fail("open cache directory lock");
      if (expired())
        return nullptr;
      continue;
    }
    result.reset(new CacheDirectory(path, directory->release(), lock.release()));
    while (::flock(result->lock_, LOCK_EX | LOCK_NB) < 0) {
      if (errno == EINTR)
        continue;
      if (errno != EWOULDBLOCK)
        fail("lock cache directory");
      if (expired())
        return nullptr;
      std::this_thread::sleep_for(std::min<AwakeClock::duration>(
          std::chrono::milliseconds(200), deadline - AwakeClock::now()));
    }
    // Stale cleanup may have removed the lock while this process waited, so the path must still name it.
    if (named(path / kLock, result->lock_))
      break;
    if (expired())
      return nullptr;
  }
  if (::futimens(result->lock_, nullptr) < 0)
    fail("stamp cache directory lock");
  result->mark(kEncrypted);
  result->uncleanExit_ = present(result->directory_, kServing);
  // The last start failed within its probation.
  if (present(result->directory_, kProbation)) {
    if (present(result->directory_, kFailedProbation)) {
      for (const char *name : kCacheFiles) {
        if (::unlinkat(result->directory_, name, 0) < 0 && errno != ENOENT)
          fail("empty cache directory");
      }
      result->unmark(kFailedProbation);
      result->coldReason_ = "the last two starts failed within their probation";
    } else {
      result->mark(kFailedProbation);
    }
    result->unmark(kProbation);
  }
  return result;
}

std::vector<CacheDirectory::Idle> CacheDirectory::idle(const std::filesystem::path &root) noexcept {
  std::vector<Idle> result;
  try {
    std::error_code ignored;
    for (const auto &entry : std::filesystem::directory_iterator(root, ignored)) {
      const auto holds = [&](const char *name) { return std::filesystem::exists(entry.path() / name, ignored); };
      // Another program's folder may have such a name, and to look at a cache makes its lock.
      if (!namespaceName(entry.path().filename().string()) || !entry.is_directory(ignored) ||
          !(holds(kLock) || std::ranges::any_of(kCacheFiles, holds)))
        continue;
      if (const std::optional<Taken> taken = take(entry.path(), LOCK_SH)) {
        Idle cache{entry.path(), {}, 0};
        cache.lastUsed = lastUse(*taken, cache.bytes);
        result.push_back(std::move(cache));
      }
    }
    std::sort(result.begin(), result.end(),
              [](const Idle &left, const Idle &right) { return left.lastUsed < right.lastUsed; });
  } catch (...) {
    // Housekeeping: what was found so far is good enough.
  }
  return result;
}

uint64_t CacheDirectory::removeStale(const std::vector<Idle> &caches, std::chrono::hours staleAfter) noexcept {
  const auto now = std::chrono::system_clock::now();
  uint64_t plainBytes = 0;
  for (const Idle &cache : caches)
    if (now - cache.lastUsed >= staleAfter && remove(cache) && cache.lastUsed == kNeverUsed)
      plainBytes += cache.bytes;
  return plainBytes;
}

bool CacheDirectory::remove(const Idle &cache) noexcept {
  const std::optional<Taken> taken = take(cache.path, LOCK_EX);
  uint64_t bytes = 0;
  if (!taken || lastUse(*taken, bytes) > cache.lastUsed)
    return false;
  bool gone = true;
  for (const char *name : kCacheFiles)
    gone = (::unlinkat(taken->directory.get(), name, 0) == 0 || errno == ENOENT) && gone;
  if (!gone)
    return false;
  for (const char *name : kMarks)
    ::unlinkat(taken->directory.get(), name, 0);
  // Fails, and leaves the directory, while anything else is in it.
  ::rmdir(cache.path.c_str());
  return true;
}

CacheDirectory::CacheDirectory(std::filesystem::path path, int directory, int lock)
    : path_(std::move(path)), directory_(directory), lock_(lock) {}

CacheDirectory::~CacheDirectory() {
  ::close(lock_);
  ::close(directory_);
}

void CacheDirectory::beginServing() {
  mark(kServing);
  mark(kProbation);
}

void CacheDirectory::endProbation() {
  unmark(kFailedProbation);
  unmark(kProbation);
}

void CacheDirectory::close() {
  endProbation();
  unmark(kServing);
}

void CacheDirectory::mark(const char *name) {
  Descriptor file(retryInterrupted([&] {
    return ::openat(directory_, name, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
  }));
  if (file.get() < 0 || retryInterrupted([&] { return ::fsync(file.get()); }) < 0 ||
      retryInterrupted([&] { return ::fsync(directory_); }) < 0)
    fail("mark cache directory");
}

void CacheDirectory::unmark(const char *name) {
  if ((::unlinkat(directory_, name, 0) < 0 && errno != ENOENT) ||
      retryInterrupted([&] { return ::fsync(directory_); }) < 0)
    fail("unmark cache directory");
}

} // namespace splash::engine
