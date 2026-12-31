#include "TestChecks.hpp"
#include "TestRegistry.hpp"
#include "engine/CacheDirectory.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

using splash::engine::CacheDirectory;
using splash::test::rejects;
using splash::test::require;
using namespace std::chrono_literals;

namespace cache_syscall_test {

enum class Operation { mkdir, open, openat, fsync };

// Only this thread's exact temporary path is armed. Unarmed calls use libc;
// no production injection interface or modified copy of CacheDirectory is used.
struct Fault final {
  Operation operation;
  std::string path;
  std::vector<int> errors;
  size_t calls = 0;
  int flags = 0;
  mode_t mode = 0;
  // An empty directory that goes as a call fails.
  std::string removed = {};
};
thread_local Fault *active = nullptr;

bool inject(Operation operation, const char *path, int flags, mode_t mode) {
  Fault *fault = active;
  if (!fault || fault->operation != operation || fault->path != path)
    return false;
  fault->flags = flags;
  fault->mode = mode;
  const size_t call = fault->calls++;
  if (call >= fault->errors.size())
    return false;
  ::rmdir(fault->removed.c_str());
  errno = fault->errors[call];
  return true;
}

class Armed final {
public:
  explicit Armed(Fault &fault) { active = &fault; }
  ~Armed() { active = nullptr; }
  Armed(const Armed &) = delete;
  Armed &operator=(const Armed &) = delete;
};

} // namespace cache_syscall_test

// Resolve libc's actual syscall wrappers rather than recursively calling the
// executable's interposed symbol. This also observes the original mode/flags.
extern "C" int mkdir(const char *path, mode_t mode) {
  using Function = int (*)(const char *, mode_t);
  static const auto real = reinterpret_cast<Function>(::dlsym(RTLD_NEXT, "mkdir"));
  if (!real)
    std::abort();
  if (cache_syscall_test::inject(cache_syscall_test::Operation::mkdir, path, 0, mode))
    return -1;
  return real(path, mode);
}

extern "C" int open(const char *path, int flags, ...) {
  using Function = int (*)(const char *, int, ...);
  static const auto real = reinterpret_cast<Function>(::dlsym(RTLD_NEXT, "open"));
  if (!real)
    std::abort();
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list arguments;
    va_start(arguments, flags);
    mode = static_cast<mode_t>(va_arg(arguments, int));
    va_end(arguments);
  }
  if (cache_syscall_test::inject(cache_syscall_test::Operation::open, path, flags, mode))
    return -1;
  return real(path, flags, mode);
}

// A namespace's lock opens relative to its directory, so its fault names the
// lock's file name.
extern "C" int openat(int directory, const char *path, int flags, ...) {
  using Function = int (*)(int, const char *, int, ...);
  static const auto real = reinterpret_cast<Function>(::dlsym(RTLD_NEXT, "openat"));
  if (!real)
    std::abort();
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list arguments;
    va_start(arguments, flags);
    mode = static_cast<mode_t>(va_arg(arguments, int));
    va_end(arguments);
  }
  if (cache_syscall_test::inject(cache_syscall_test::Operation::openat, path, flags, mode))
    return -1;
  return real(directory, path, flags, mode);
}

// An fsync names no path: its fault names none either.
extern "C" int fsync(int descriptor) {
  using Function = int (*)(int);
  static const auto real = reinterpret_cast<Function>(::dlsym(RTLD_NEXT, "fsync"));
  if (!real)
    std::abort();
  if (cache_syscall_test::inject(cache_syscall_test::Operation::fsync, "", 0, 0))
    return -1;
  return real(descriptor);
}

namespace {

constexpr std::string_view testArea = "cache-directory";

// A namespace's name, 32 lowercase hex digits, and one of 32 `digit`s.
const std::string kNamespace = "0123456789abcdef0123456789abcdef";
std::string cacheNamespace(char digit) {
  return std::string(CacheDirectory::kNamespaceDigits, digit);
}

// A root in the temporary directory, removed with everything in it.
class Root final {
public:
  Root() {
    std::string name = (std::filesystem::temp_directory_path() / "splash-cache-root-XXXXXX").string();
    require(::mkdtemp(name.data()) != nullptr, "temporary directory could not be made");
    path_ = std::filesystem::path(name) / "prefix-cache";
  }
  ~Root() {
    std::error_code ignored;
    std::filesystem::remove_all(path_.parent_path(), ignored);
  }
  Root(const Root &) = delete;
  Root &operator=(const Root &) = delete;

  [[nodiscard]] const std::filesystem::path &path() const noexcept { return path_; }
  [[nodiscard]] std::unique_ptr<CacheDirectory> open(const std::string &cacheNamespace = kNamespace,
                                                     std::chrono::milliseconds wait = 0ms) const {
    return CacheDirectory::open(path_, cacheNamespace, wait);
  }

private:
  std::filesystem::path path_;
};

void touch(const std::filesystem::path &path) { std::ofstream(path) << "cache"; }

TEST(OneProcessAtATime) {
  Root root;
  auto first = root.open();
  require(first && std::filesystem::is_directory(first->path()) &&
              first->path() == root.path() / kNamespace && !first->uncleanExit() &&
              first->coldReason().empty(),
          "a new cache directory did not open clean");
  struct stat status {};
  require(::stat(root.path().c_str(), &status) == 0 && (status.st_mode & 0777) == 0700 &&
              ::stat(first->path().c_str(), &status) == 0 && (status.st_mode & 0777) == 0700,
          "the cache directories were not private");
  const auto started = std::chrono::steady_clock::now();
  require(!root.open(kNamespace, 300ms), "a held cache directory was opened twice");
  require(std::chrono::steady_clock::now() - started >= 300ms,
          "a second opener gave up before its wait");
  bool asked = false;
  require(!CacheDirectory::open(root.path(), kNamespace, 10s, [&] { return asked = true; }) &&
              asked,
          "a cancelled wait for the lock did not stop");
  first.reset();
  require(root.open() != nullptr, "a released cache directory could not be opened");
  for (const std::string &name : {std::string("../escape"), std::string("cafe"),
                                  kNamespace.substr(1), kNamespace + "0", cacheNamespace('A')})
    rejects([&] { static_cast<void>(root.open(name)); },
            "a cache namespace is 32 lowercase hex digits",
            "a namespace that is not 32 lowercase hex digits was accepted");
}

// A signal can interrupt mkdir/open before the cache root is available.
// Retry only that syscall; never reopen/empty the whole cache.
TEST(InterruptedDirectorySyscalls) {
  using cache_syscall_test::Armed;
  using cache_syscall_test::Fault;
  using cache_syscall_test::Operation;
  for (const bool namespacePath : {false, true}) {
    for (const Operation operation : {Operation::mkdir, Operation::open}) {
      for (const bool existing : {false, true}) {
        Root root;
        if (existing) {
          auto first = root.open();
          touch(first->kvSlots());
        }
        Fault fault{operation, (namespacePath ? root.path() / kNamespace : root.path()).string(),
                    {EINTR, EINTR}};
        Armed armed(fault);
        auto directory = root.open();
        require(directory && fault.calls == 3, "interrupted directory syscall was not retried");
        if (operation == Operation::mkdir)
          require(fault.mode == 0700, "mkdir retry changed private directory mode");
        else
          require(fault.flags == (O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW),
                  "open retry changed directory security flags");
        struct stat status {};
        require(::stat(fault.path.c_str(), &status) == 0 && (status.st_mode & 0777) == 0700,
                "interrupted directory creation changed final permissions");
        if (existing)
          require(std::filesystem::exists(directory->kvSlots()), "retry discarded existing cache files");
      }
    }
  }
}

// A permanent error must escape once, including after an interruption. It
// must not be mistaken for a removed directory or restart the cache operation.
TEST(DirectoryErrorsKeepTheirErrno) {
  using cache_syscall_test::Armed;
  using cache_syscall_test::Fault;
  using cache_syscall_test::Operation;
  for (const bool namespacePath : {false, true}) {
    for (const Operation operation : {Operation::mkdir, Operation::open}) {
      for (const std::vector<int> &errors : {std::vector<int>{EACCES},
                                            std::vector<int>{EINTR, EIO}}) {
        Root root;
        Fault fault{operation, (namespacePath ? root.path() / kNamespace : root.path()).string(),
                    errors};
        Armed armed(fault);
        bool failed = false;
        try {
          static_cast<void>(root.open());
        } catch (const std::system_error &error) {
          failed = true;
          require(error.code() == std::error_code(errors.back(), std::generic_category()),
                  "directory failure lost its final errno");
        }
        require(failed && fault.calls == errors.size(), "non-EINTR directory error was retried");
      }
    }
  }
}

// A signal storm cannot spin startup forever. ENOENT retains its original
// root-error/namespace-race behavior, and interrupted opens still reject links.
TEST(DirectoryRetryBoundAndSecurity) {
  using cache_syscall_test::Armed;
  using cache_syscall_test::Fault;
  using cache_syscall_test::Operation;
  for (const bool namespacePath : {false, true}) {
    for (const Operation operation : {Operation::mkdir, Operation::open}) {
      Root root;
      Fault fault{operation, (namespacePath ? root.path() / kNamespace : root.path()).string(),
                  std::vector<int>(16, EINTR)};
      Armed armed(fault);
      bool failed = false;
      try {
        static_cast<void>(root.open());
      } catch (const std::system_error &error) {
        failed = error.code() == std::error_code(EINTR, std::generic_category());
      }
      require(failed && fault.calls == 8, "repeated interruptions exceeded the startup bound");
    }
    {
      Root root;
      Fault fault{Operation::open,
                  (namespacePath ? root.path() / kNamespace : root.path()).string(), {ENOENT}};
      Armed armed(fault);
      if (namespacePath)
        require(!root.open(), "removed namespace did not retain its expired-race result");
      else {
        bool failed = false;
        try {
          static_cast<void>(root.open());
        } catch (const std::system_error &error) {
          failed = error.code() == std::error_code(ENOENT, std::generic_category());
        }
        require(failed, "removed cache root did not retain ENOENT");
      }
      require(fault.calls == 1, "ENOENT was retried as EINTR");
    }
    {
      Root root;
      const auto target = root.path().parent_path() / "outside";
      std::filesystem::create_directory(target);
      const auto link = namespacePath ? root.path() / kNamespace : root.path();
      if (namespacePath)
        std::filesystem::create_directory(root.path());
      std::filesystem::create_directory_symlink(target, link);
      Fault fault{Operation::open, link.string(), {EINTR, EINTR}};
      Armed armed(fault);
      bool failed = false;
      try {
        static_cast<void>(root.open());
      } catch (const std::system_error &error) {
        failed = error.code().value() == ELOOP || error.code().value() == ENOTDIR;
      }
      require(failed && fault.calls == 3, "interrupted directory open followed a symlink");
      require(std::filesystem::is_empty(target), "symlink target acquired cache files");
    }
  }
}

TEST(InterruptedLockOpen) {
  using cache_syscall_test::Armed;
  using cache_syscall_test::Fault;
  using cache_syscall_test::Operation;
  {
    Root root;
    Fault fault{Operation::openat, "lock", {EINTR, EINTR}};
    Armed armed(fault);
    require(root.open() && fault.calls == 3 && fault.flags == (O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW) &&
                fault.mode == 0600,
            "an interrupted open of the lock was not retried as it was made");
  }
  for (const std::vector<int> &errors : {std::vector<int>(16, EINTR), std::vector<int>{EINTR, EIO}}) {
    Root root;
    Fault fault{Operation::openat, "lock", errors};
    Armed armed(fault);
    int failed = 0;
    try {
      static_cast<void>(root.open());
    } catch (const std::system_error &error) {
      failed = error.code().value();
    }
    require(failed == (errors.size() > 8 ? EINTR : EIO) && fault.calls == std::min<size_t>(errors.size(), 8),
            "an open of the lock retried past its bound or another error than EINTR");
  }
  // In a directory a cleanup removes meanwhile the open says EINVAL: the start makes both again.
  Root root;
  Fault fault{Operation::openat, "lock", {EINVAL}, 0, 0, 0, (root.path() / kNamespace).string()};
  Armed armed(fault);
  require(root.open(kNamespace, 10s) && fault.calls == 2, "a start whose directory was removed did not make it again");
  fault = {Operation::openat, "lock", {EINVAL}};
  rejects([&] { static_cast<void>(root.open(kNamespace, 10s)); }, "open cache directory lock",
          "a lock that cannot be made in a directory that stands was asked for again");
}

TEST(InterruptedMarks) {
  using cache_syscall_test::Armed;
  using cache_syscall_test::Fault;
  using cache_syscall_test::Operation;
  {
    Root root;
    auto directory = root.open();
    Fault fault{Operation::openat, "serving", {EINTR, EINTR}};
    Armed armed(fault);
    directory->beginServing();
    require(fault.calls == 3 && fault.flags == (O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW) &&
                fault.mode == 0600 && std::filesystem::exists(directory->path() / "serving"),
            "an interrupted open of a mark was not retried as it was made");
  }
  // Two marks made, each with two fsyncs; three removed, each with one.
  for (const bool closing : {false, true}) {
    Root root;
    auto directory = root.open();
    if (closing)
      directory->beginServing();
    Fault fault{Operation::fsync, "", {EINTR, EINTR}};
    Armed armed(fault);
    if (closing)
      directory->close();
    else
      directory->beginServing();
    require(fault.calls == (closing ? 5u : 6u) &&
                std::filesystem::exists(directory->path() / "serving") == !closing,
            "an interrupted fsync of a mark was not retried");
  }
  Root root;
  auto directory = root.open();
  Fault fault{Operation::fsync, "", std::vector<int>(16, EINTR)};
  Armed armed(fault);
  int failed = 0;
  try {
    directory->beginServing();
  } catch (const std::system_error &error) {
    failed = error.code().value();
  }
  require(failed == EINTR && fault.calls == 8, "an fsync of a mark retried past its bound");
}

// A root whose parents are missing, as a first start's ~/Library/Caches/Splash
// is, has them made; a parent that cannot be made fails the open, naming it.
TEST(RootParentsAreMade) {
  Root root;
  const auto nested = root.path() / "a" / "b" / "prefix-cache";
  require(CacheDirectory::open(nested, kNamespace, 0ms) && std::filesystem::is_directory(nested / kNamespace),
          "a root's missing parents were not made");
  touch(root.path() / "file");
  const auto under = root.path() / "file" / "c";
  bool failed = false;
  try {
    static_cast<void>(CacheDirectory::open(under / "prefix-cache", kNamespace, 0ms));
  } catch (const std::filesystem::filesystem_error &error) {
    failed = error.code() == std::errc::not_a_directory && error.path1() == under;
  }
  require(failed, "a parent under a file did not fail the open with its path");
}

// Two failures in a row within probation empty the cache. A probation served out ends the run.
TEST(MarksFollowTheLastEnd) {
  Root root;
  const auto fill = [](const CacheDirectory &directory) {
    for (const auto &file : {directory.kvSlots(), directory.kvRecords(), directory.stateSlots(),
                             directory.stateRecords()})
      touch(file);
  };
  const auto kept = [](const CacheDirectory &directory) {
    return directory.coldReason().empty() && std::filesystem::exists(directory.kvSlots()) &&
           std::filesystem::exists(directory.stateRecords());
  };
  const auto emptied = [](const CacheDirectory &directory) {
    return !directory.coldReason().empty() && !std::filesystem::exists(directory.kvSlots()) &&
           !std::filesystem::exists(directory.stateRecords());
  };
  {
    auto directory = root.open();
    fill(*directory);
    directory->beginServing();
  }
  {
    auto directory = root.open();
    require(directory->uncleanExit() && kept(*directory),
            "one failure within probation emptied the cache");
    directory->beginServing();
    directory->endProbation();
  }
  {
    auto directory = root.open();
    require(directory->uncleanExit() && kept(*directory),
            "a failure after probation emptied the cache");
    directory->beginServing();
  }
  {
    auto directory = root.open();
    require(kept(*directory),
            "a failure within probation after a probation served out emptied the cache");
    directory->beginServing();
  }
  {
    auto directory = root.open();
    require(directory->uncleanExit() && emptied(*directory),
            "a second failure in a row within probation left the cache to the next start");
    fill(*directory);
    directory->beginServing();
    directory->close();
  }
  auto directory = root.open();
  require(!directory->uncleanExit() && kept(*directory), "a clean close counted as unclean");
}

// Unless its lock is held, by this process too, or it holds something else.
TEST(StaleNamespacesGo) {
  Root root;
  const std::string a = cacheNamespace('a'), b = cacheNamespace('b'), c = cacheNamespace('c'),
                    d = cacheNamespace('d'), e = cacheNamespace('e');
  const auto age = [&](const std::string &cacheNamespace,
                       std::initializer_list<const char *> files) {
    const timeval old[2] = {{0, 0}, {1000000000, 0}};
    for (const char *file : files)
      require(::utimes((root.path() / cacheNamespace / file).c_str(), old) == 0,
              "a cache file could not be aged");
  };
  for (const std::string &cacheNamespace : {a, b, c, d, e}) {
    auto directory = root.open(cacheNamespace);
    touch(directory->kvSlots());
  }
  age(a, {"lock", "kv.slots"});
  age(c, {"lock", "kv.slots"});
  age(d, {"lock", "kv.slots"});
  touch(root.path() / d / "notes");
  // Opened long ago, written since: in use.
  age(e, {"lock"});
  auto held = root.open(c);
  age(c, {"lock"});
  CacheDirectory::removeStale(CacheDirectory::idle(root.path()), std::chrono::hours(24 * 14));
  const std::vector<CacheDirectory::Idle> kept = CacheDirectory::idle(root.path());
  const auto keptNamed = [&](const std::string &cacheNamespace) {
    return std::any_of(kept.begin(), kept.end(), [&](const CacheDirectory::Idle &cache) {
      return cache.path == root.path() / cacheNamespace;
    });
  };
  require(kept.size() == 2 && keptNamed(b) && keptNamed(e),
          "cleanup did not keep just the idle namespaces in use within the stale period");
  require(!std::filesystem::exists(root.path() / a) &&
              std::filesystem::exists(root.path() / b / "kv.slots") &&
              std::filesystem::exists(root.path() / c / "kv.slots") &&
              std::filesystem::exists(root.path() / d / "notes") &&
              !std::filesystem::exists(root.path() / d / "kv.slots") &&
              !std::filesystem::exists(root.path() / d / "lock") &&
              std::filesystem::exists(root.path() / e / "kv.slots"),
          "stale namespaces were not removed exactly by their known files");
  require(CacheDirectory::idle(root.path() / "missing").empty(), "a missing root had caches");
}

// A cache of a release that wrote plain text lacks the mark and goes at the next cleanup, however new, unless a server
// holds it. A folder without a cache's files is none.
TEST(PlainCachesGoAtOnce) {
  Root root;
  const std::string plain = cacheNamespace('a'), held = cacheNamespace('b'), encrypted = cacheNamespace('c'),
                    empty = cacheNamespace('d');
  for (const std::string &name : {plain, held, encrypted, empty}) {
    const auto directory = root.open(name);
    if (name != empty)
      touch(directory->kvRecords());
  }
  auto holder = root.open(held);
  for (const std::string &name : {plain, held, empty})
    require(std::filesystem::remove(root.path() / name / "encrypted"), "a cache was opened without its mark");
  const auto clean = [&](std::chrono::hours staleAfter = std::chrono::hours(24 * 14)) {
    return CacheDirectory::removeStale(CacheDirectory::idle(root.path()), staleAfter);
  };
  require(clean() > 0, "a cleanup did not say what it removed in plain text");
  require(!std::filesystem::exists(root.path() / plain) && std::filesystem::exists(root.path() / held / "kv.records") &&
              std::filesystem::exists(root.path() / encrypted / "kv.records") &&
              std::filesystem::exists(root.path() / empty),
          "a cleanup kept a plain cache, or took one in use, an encrypted one or an empty folder");
  holder.reset();
  using std::filesystem::perms;
  std::filesystem::permissions(root.path() / held, perms::owner_read | perms::owner_exec);
  const uint64_t locked = clean();
  std::filesystem::permissions(root.path() / held, perms::owner_all);
  require(locked == 0 && std::filesystem::exists(root.path() / held / "kv.records"),
          "a plain cache that could not be deleted was told of as deleted");
  require(clean() > 0 && !std::filesystem::exists(root.path() / held),
          "a plain cache outlived the server that held it");
  require(clean(std::chrono::hours(0)) == 0 && !std::filesystem::exists(root.path() / encrypted),
          "a stale encrypted cache stayed or counted as plain");
}

// The replies file a server keeps beside the slots counts as one of its cache's files and goes with it: stale (a),
// or left alone without a lock by an older version's cleanup (c). One in use keeps its cache (b).
TEST(TheRepliesFileGoesWithItsCache) {
  const std::string a = cacheNamespace('a'), b = cacheNamespace('b'), c = cacheNamespace('c');
  Root root;
  const auto aged = [&](const std::string &name, const char *file) {
    const timeval old[2] = {{0, 0}, {1000000000, 0}};
    require(::utimes((root.path() / name / file).c_str(), old) == 0, "a cache file could not be aged");
  };
  const auto clean = [&] {
    CacheDirectory::removeStale(CacheDirectory::idle(root.path()), std::chrono::hours(24 * 14));
  };
  for (const std::string &name : {a, b, c}) {
    std::ofstream(root.open(name)->replies()) << "Splash replies 1\n";
    aged(name, "lock");
  }
  std::filesystem::remove(root.path() / c / "lock");
  aged(a, "splash-replies");
  clean();
  require(!std::filesystem::exists(root.path() / a) && std::filesystem::exists(root.path() / b / "splash-replies"),
          "a replies file did not go with its stale cache, or went from one in use");
  // The look made c the lock it lacked.
  aged(c, "lock");
  aged(c, "splash-replies");
  clean();
  require(!std::filesystem::exists(root.path() / c), "what an older version left did not go");
}

// A listed one goes only while nobody holds it or has used it since.
TEST(IdleNamespacesGoOldestFirst) {
  Root root;
  const std::string a = cacheNamespace('a'), b = cacheNamespace('b'), c = cacheNamespace('c'),
                    d = cacheNamespace('d');
  const std::string block(64 * 1024, 'x');
  long when = 1000000000;
  for (const std::string &cacheNamespace : {b, a, c, d}) {
    auto directory = root.open(cacheNamespace);
    std::ofstream(directory->kvSlots()) << block;
    const timeval used[2] = {{when, 0}, {when, 0}};
    for (const char *file : {"lock", "kv.slots"})
      require(::utimes((directory->path() / file).c_str(), used) == 0,
              "a cache file could not be aged");
    when += 1000;
  }
  auto held = root.open(d);
  const std::vector<CacheDirectory::Idle> idle = CacheDirectory::idle(root.path());
  require(idle.size() == 3 && idle[0].path == root.path() / b && idle[1].path == root.path() / a &&
              idle[2].path == root.path() / c && idle[0].lastUsed < idle[1].lastUsed &&
              idle[0].bytes >= block.size() && idle[1].bytes >= block.size(),
          "the namespaces nobody holds were not listed oldest first with their blocks");
  touch(root.path() / a / "kv.slots");
  require(!CacheDirectory::remove(idle[1]) && std::filesystem::exists(root.path() / a / "kv.slots"),
          "a namespace used since it was listed was removed");
  require(CacheDirectory::remove(idle[0]) && !std::filesystem::exists(root.path() / b),
          "an idle namespace was not removed");
  require(!CacheDirectory::remove({root.path() / d, std::chrono::system_clock::now(), 0}) &&
              std::filesystem::exists(root.path() / d / "kv.slots"),
          "a held namespace was removed");
}

// One that another process looks at is still listed, but removed only once it stops.
TEST(LookingSharesTheLock) {
  Root root;
  const std::string a = cacheNamespace('a'), b = cacheNamespace('b');
  static_cast<void>(root.open(a));
  auto held = root.open(b);
  const std::filesystem::path lock = root.path() / a / "lock";
  const int looking = ::open(lock.c_str(), O_RDWR | O_CLOEXEC);
  require(looking >= 0 && ::flock(looking, LOCK_SH) == 0, "a namespace's lock could not be taken shared");
  const std::vector<CacheDirectory::Idle> idle = CacheDirectory::idle(root.path());
  require(idle.size() == 1 && idle[0].path == root.path() / a,
          "a namespace another process looks at was not listed, or one a server holds was");
  require(!CacheDirectory::remove(idle[0]) && std::filesystem::exists(lock),
          "a namespace another process looks at was removed");
  ::close(looking);
  require(CacheDirectory::remove(idle[0]) && !std::filesystem::exists(root.path() / a),
          "a namespace nobody looks at any more was not removed");
}

// The root may be the user's own directory (--cache-dir), with directories of hex names in it.
TEST(OnlyNamespacesAreCaches) {
  Root root;
  const std::string stale = cacheNamespace('a');
  static_cast<void>(root.open(stale));
  // Uppercase F: a volume that ignores case would take an uppercase A for
  // the stale namespace's directory.
  const std::vector<std::string> others{"cafe", "0123abcd", kNamespace.substr(1), kNamespace + "0",
                                        cacheNamespace('F')};
  const timeval old[2] = {{0, 0}, {1000000000, 0}};
  for (const std::string &name : others) {
    std::filesystem::create_directory(root.path() / name);
    for (const char *file : {"lock", "kv.slots", "state.slots"}) {
      touch(root.path() / name / file);
      require(::utimes((root.path() / name / file).c_str(), old) == 0, "a file could not be aged");
    }
  }
  require(::utimes((root.path() / stale / "lock").c_str(), old) == 0,
          "a cache file could not be aged");
  const std::vector<CacheDirectory::Idle> idle = CacheDirectory::idle(root.path());
  require(idle.size() == 1 && idle[0].path == root.path() / stale,
          "a directory not named as a namespace was listed as a cache");
  CacheDirectory::removeStale(idle, std::chrono::hours(24 * 14));
  require(!std::filesystem::exists(root.path() / stale),
          "the stale namespace beside the others was not removed");
  for (const std::string &name : others)
    for (const char *file : {"lock", "kv.slots", "state.slots"})
      require(std::filesystem::exists(root.path() / name / file),
              "cleanup touched " + name + ", which is not named as a namespace");
}

// Nor one named as a namespace that holds nothing of a cache.
TEST(AnotherProgramsFoldersStay) {
  Root root;
  static_cast<void>(root.open());
  const std::filesystem::path empty = root.path() / cacheNamespace('a'), used = root.path() / cacheNamespace('b');
  std::filesystem::create_directory(empty);
  std::filesystem::create_directory(used);
  touch(used / "encrypted");
  const std::vector<CacheDirectory::Idle> idle = CacheDirectory::idle(root.path());
  require(idle.size() == 1 && idle[0].path == root.path() / kNamespace,
          "another program's folder was listed as a cache");
  CacheDirectory::removeStale(idle, 0h);
  require(std::filesystem::is_empty(empty) && std::filesystem::exists(used / "encrypted") &&
              !std::filesystem::exists(used / "lock"),
          "a cleanup touched another program's folder");
}

// The waiter must contend for the lock the path names now, not own the directory by the removed one.
TEST(RemovedLockGivesNoOwnership) {
  Root root;
  auto first = root.open();
  std::promise<void> waiting;
  auto waited = waiting.get_future();
  bool signalled = false;
  auto second = std::async(std::launch::async, [&] {
    return CacheDirectory::open(root.path(), kNamespace, 10s, [&] {
      if (!std::exchange(signalled, true))
        waiting.set_value();
      return false;
    });
  });
  waited.wait();
  // Cleanup removed the lock the waiter has open, and another engine made
  // a new one and holds it.
  const std::filesystem::path lock = root.path() / kNamespace / "lock";
  std::filesystem::remove(lock);
  const int replacement = ::open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
  require(replacement >= 0 && ::flock(replacement, LOCK_EX) == 0,
          "a replacement lock could not be held");
  first.reset();
  require(second.wait_for(600ms) == std::future_status::timeout,
          "a removed lock gave its directory while the lock its path names was held");
  ::close(replacement);
  const auto owner = second.get();
  const int probe = ::open(lock.c_str(), O_RDWR | O_CLOEXEC);
  const bool held = probe >= 0 && ::flock(probe, LOCK_EX | LOCK_NB) < 0 && errno == EWOULDBLOCK;
  if (probe >= 0)
    ::close(probe);
  require(owner && held, "the directory's owner does not hold the lock its path names");
}

// Nobody else may write where the cache trusts its files.
TEST(ForeignDirectoriesAreRefused) {
  Root root;
  static_cast<void>(root.open());
  require(::chmod((root.path() / kNamespace).c_str(), 0777) == 0,
          "cache directory permissions could not be widened");
  rejects([&] { static_cast<void>(root.open()); },
          "it belongs to another user or others may write to it",
          "a cache directory others may write to was opened");
}

} // namespace

int main(int argc, char **argv) { return splash::test::runTests("cache-directory", argc, argv); }
