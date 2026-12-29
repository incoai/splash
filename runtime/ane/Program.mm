#import "ane/Program.hpp"

#include "Checked.hpp"
#ifdef SPLASH_ANE_INSTRUMENTATION
#include "ane/ProgramInstrumentation.hpp"
#endif

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>

#include <dirent.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <objc/runtime.h>
#include <sys/qos.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <variant>

// The private AppleNeuralEngine interface this file uses.
@protocol SplashAneModel
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end
@protocol SplashAneClient
+ (id)sharedConnection;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)compiledModelExistsFor:(id)model;
- (void)purgeCompiledModel:(id)model;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)options request:(id)request qos:(unsigned)qos
                    error:(NSError **)error;
@end
@protocol SplashAneSurface
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end
@protocol SplashAneRequest
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)inputIndices outputs:(NSArray *)outputs
          outputIndices:(NSArray *)outputIndices weightsBuffer:(id)weights perfStats:(id)stats
         procedureIndex:(NSNumber *)procedure sharedEvents:(id)events transactionHandle:(NSNumber *)transaction;
- (void)setCompletionHandler:(void (^)(BOOL success, NSError *error))handler;
@end
@protocol SplashAneEvents
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event eventType:(uint64_t)type;
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(unsigned)symbol eventType:(int64_t)type sharedEvent:(id)event;
+ (id)sharedEventsWithSignalEvents:(NSArray *)signals waitEvents:(NSArray *)waits;
@end

namespace splash::ane {
namespace {

// A method as the framework must define it: '+' or '-', and its arm64 type encoding without the frame offsets.
struct Signature final {
  const char *owner;
  char kind;
  const char *selector;
  const char *types;
};
constexpr Signature kSignatures[] = {
    {"_ANEModel", '+', "modelAtURL:key:", "@@:@@"},
    {"_ANEModel", '-', "modelAttributes", "@@:"},
    {"_ANEClient", '+', "sharedConnection", "@@:"},
    {"_ANEClient", '-', "compileModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "compiledModelExistsFor:", "B@:@"},
    {"_ANEClient", '-', "purgeCompiledModel:", "v@:@"},
    {"_ANEClient", '-', "loadModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "unloadModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "evaluateWithModel:options:request:qos:error:", "B@:@@@I^@"},
    {"_ANEIOSurfaceObject", '+', "objectWithIOSurface:", "@@:^{__IOSurface=}"},
    {"_ANERequest", '+',
     "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:"
     "transactionHandle:",
     "@@:@@@@@@@@@"},
    {"_ANERequest", '-', "setCompletionHandler:", "v@:@?"},
    {"_ANESharedWaitEvent", '+', "waitEventWithValue:sharedEvent:eventType:", "@@:Q@Q"},
    {"_ANESharedSignalEvent", '+', "signalEventWithValue:symbolIndex:eventType:sharedEvent:", "@@:QIq@"},
    {"_ANESharedEvents", '+', "sharedEventsWithSignalEvents:waitEvents:", "@@:@@"},
};

// Orders the ANE's queue: user-initiated requests go ahead of background clients' queued work.
constexpr unsigned kQos = QOS_CLASS_USER_INITIATED;
// How often a caller waiting for the service asks whether to stop.
constexpr auto kWaitSlice = std::chrono::milliseconds(50);

[[noreturn]] void fail(const char *what, NSError *error) {
  throw Refused(std::string("ANE ") + what + " failed" +
                (error ? std::string(": ") + error.description.UTF8String : std::string()));
}

// Rethrows an NSException `body` raises as a std::runtime_error: std::exception handlers do not catch one.
template <class F> decltype(auto) guarded(const char *step, F &&body) {
  @try {
    return std::forward<F>(body)();
  } @catch (NSException *exception) {
    throw std::runtime_error(
        [NSString stringWithFormat:@"ANE %s raised %@: %@", step, exception.name, exception.reason].UTF8String);
  }
}

// The queue runs the service's work for every Program, one block at a time.
struct Api final {
  __strong id<SplashAneClient> client = nil;
  Class<SplashAneModel> model = nil;
  Class<SplashAneSurface> surface = nil;
  Class<SplashAneEvents> events = nil, signalEvent = nil, waitEvent = nil;
  Class<SplashAneRequest> request = nil;
  __strong dispatch_queue_t queue = nil;
};

std::string methodName(const Signature &signature) {
  return std::string(1, signature.kind) + "[" + signature.owner + " " + signature.selector + "]";
}

void check(std::span<const Signature> signatures) {
  for (const Signature &signature : signatures) {
    Class owner = NSClassFromString(@(signature.owner));
    if (!owner) throw std::runtime_error(std::string("AppleNeuralEngine lacks ") + signature.owner);
    const SEL selector = sel_registerName(signature.selector);
    Method method =
        signature.kind == '+' ? class_getClassMethod(owner, selector) : class_getInstanceMethod(owner, selector);
    if (!method) throw std::runtime_error("AppleNeuralEngine lacks " + methodName(signature));
    const char *encoding = method_getTypeEncoding(method);
    std::string types = encoding ? encoding : "";
    std::erase_if(types, [](char c) { return c >= '0' && c <= '9'; });
    if (types != signature.types) throw std::runtime_error("AppleNeuralEngine changed " + methodName(signature));
  }
}

Api resolve() {
  if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) {
    const char *reason = dlerror();
    throw std::runtime_error(std::string("AppleNeuralEngine does not load: ") + (reason ? reason : "no reason"));
  }
  check(kSignatures);
  const auto named = [](const char *name) { return NSClassFromString(@(name)); };
  Api api;
  api.model = named("_ANEModel");
  api.surface = named("_ANEIOSurfaceObject");
  api.events = named("_ANESharedEvents");
  api.signalEvent = named("_ANESharedSignalEvent");
  api.waitEvent = named("_ANESharedWaitEvent");
  api.request = named("_ANERequest");
  Class client = named("_ANEClient");
  id shared = [(Class<SplashAneClient>)client sharedConnection];
  if (![shared isKindOfClass:client]) throw std::runtime_error("AppleNeuralEngine lacks a shared connection");
  api.client = shared;
  api.queue = dispatch_queue_create("splash.ane", DISPATCH_QUEUE_SERIAL);
  return api;
}

// Resolved once; a failure is thrown at each use. Never destroyed: the service's queue may use it at process exit.
const Api &api() {
  static const auto *const resolved = new std::variant<Api, std::string>([]() -> std::variant<Api, std::string> {
    @autoreleasepool {
      try {
        return guarded("interface lookup", resolve);
      } catch (const std::exception &error) {
        return std::string(error.what());
      }
    }
  }());
  if (const std::string *failure = std::get_if<std::string>(resolved)) throw std::runtime_error(*failure);
  return std::get<Api>(*resolved);
}

struct Outcome final {
  std::mutex mutex;
  std::condition_variable changed;
  bool finished = false;
  std::exception_ptr failure;
};

// `body` must own what it uses: it runs to its end on the service's queue after the caller stops waiting.
void runOnQueue(const Api &api, const Program::Limits &limits, std::function<void()> body) {
  const auto outcome = std::make_shared<Outcome>();
  dispatch_async(api.queue, ^{
    std::exception_ptr failure;
    @autoreleasepool {
      try {
        body();
      } catch (...) {
        failure = std::current_exception();
      }
    }
    std::lock_guard lock(outcome->mutex);
    outcome->finished = true;
    outcome->failure = failure;
    outcome->changed.notify_all();
  });
  const AwakeClock::time_point deadline = AwakeClock::now() + limits.limit;
  std::unique_lock lock(outcome->mutex);
  while (!outcome->finished) {
    lock.unlock();
    const bool interrupted = limits.interrupted && limits.interrupted();
    lock.lock();
    if (outcome->finished) break;
    if (interrupted) throw Interrupted("interrupted while waiting for the Neural Engine");
    const AwakeClock::time_point now = AwakeClock::now();
    if (now >= deadline)
      throw std::runtime_error("the Neural Engine did not answer within " + secondsText(limits.limit) + " s");
    outcome->changed.wait_until(lock, std::min(deadline, now + kWaitSlice), [&] { return outcome->finished; });
  }
  if (outcome->failure) std::rethrow_exception(outcome->failure);
}

uint32_t elementBytes(Surface::Element element) noexcept { return element == Surface::Element::Int8 ? 1 : 2; }

// FNV-1a, which names the cache's files.
constexpr uint64_t kFnvBasis = 14695981039346656037ULL;
uint64_t fnv1a(std::span<const uint8_t> bytes, uint64_t hash = kFnvBasis) {
  for (const uint8_t byte : bytes) hash = (hash ^ byte) * 1099511628211ULL;
  return hash;
}
std::string hex(uint64_t value) {
  char text[17];
  std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(value));
  return text;
}
std::span<const uint8_t> bytesOf(std::string_view text) {
  return {reinterpret_cast<const uint8_t *>(text.data()), text.size()};
}

#ifdef SPLASH_ANE_INSTRUMENTATION
struct Armed final {
  std::mutex mutex;
  std::optional<ProgramInstrumentation::Faults> faults;
  std::map<std::string, uint64_t> queued;
};
Armed &armed() {
  static Armed value;
  return value;
}

ProgramInstrumentation::Faults takeArmed() {
  std::lock_guard lock(armed().mutex);
  if (armed().faults && armed().faults->after) {
    --armed().faults->after;
    return {};
  }
  return std::exchange(armed().faults, std::nullopt).value_or(ProgramInstrumentation::Faults{});
}

std::vector<Signature> changed(std::string_view method) {
  std::vector<Signature> signatures(std::begin(kSignatures), std::end(kSignatures));
  const auto found = std::ranges::find(signatures, method, methodName);
  if (found == signatures.end())
    throw std::invalid_argument("AppleNeuralEngine has no method " + std::string(method) + " to change");
  found->types = "";
  return signatures;
}

void evaluateWithFaults(const ProgramInstrumentation::Faults &faults, uint64_t sequence,
                        void (^report)(BOOL, NSError *), const std::function<void()> &evaluate,
                        const std::function<void()> &poison) {
  dispatch_queue_t elsewhere = dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
  if (sequence == faults.poisonedEvaluation) {
    poison();
  } else if (sequence == faults.failingEvaluation) {
    dispatch_async(elsewhere, ^{
      report(NO, nil);
    });
  } else if (sequence == faults.delayedEvaluation) {
    const std::function<void()> later = evaluate;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, std::chrono::nanoseconds(faults.delay).count()), elsewhere, ^{
      try {
        later();
      } catch (const std::exception &) {
        report(NO, nil);
      }
    });
  } else if (sequence != faults.stalledEvaluation) {
    evaluate();
  }
}
#endif

std::filesystem::path rememberedFile(std::string_view key) {
  return cacheDirectory() / ("remembered-" + hex(fnv1a(bytesOf(key))));
}

class Descriptor final {
public:
  explicit Descriptor(int value = -1) noexcept : value_(value) {}
  Descriptor(Descriptor &&other) noexcept : value_(other.release()) {}
  ~Descriptor() {
    if (value_ >= 0) ::close(value_);
  }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  Descriptor &operator=(Descriptor &&) = delete;
  [[nodiscard]] int get() const noexcept { return value_; }
  [[nodiscard]] int release() noexcept { return std::exchange(value_, -1); }

private:
  int value_;
};

struct FileIdentity final {
  std::string name;
  dev_t device = 0;
  ino_t inode = 0;
};

struct ProgramDirectory final {
  Descriptor fd;
  std::vector<FileIdentity> files;
};

void writeWhole(int directory, std::string_view name, std::span<const uint8_t> bytes) {
  const std::string file(name), partial = file + "." + std::to_string(getpid()) + ".partial";
  struct stat status {};
  const int inspected = ::fstatat(directory, file.c_str(), &status, AT_SYMLINK_NOFOLLOW);
  if (inspected == 0 && !S_ISREG(status.st_mode))
    throw std::runtime_error("refusing to replace non-file ANE artifact " + file);
  if (inspected != 0 && errno != ENOENT) throw std::runtime_error("unable to inspect ANE artifact " + file);
  const int raw = ::openat(directory, partial.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (raw < 0) throw std::runtime_error("unable to create ANE artifact " + partial);
  Descriptor output(raw);
  size_t written = 0;
  while (written < bytes.size()) {
    const ssize_t count = ::write(output.get(), bytes.data() + written, bytes.size() - written);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) {
      ::unlinkat(directory, partial.c_str(), 0);
      throw std::runtime_error("unable to write ANE artifact " + file);
    }
    written += static_cast<size_t>(count);
  }
  if (::fsync(output.get()) != 0 || ::renameat(directory, partial.c_str(), directory, file.c_str()) != 0) {
    ::unlinkat(directory, partial.c_str(), 0);
    throw std::runtime_error("unable to install ANE artifact " + file);
  }
}


std::filesystem::path normalizedRootPath(const std::filesystem::path &path) {
  std::string text = path.string();
  for (;;) {
    while (text.size() > 1 && text.back() == '/') text.pop_back();
    if (text.size() > 2 && text.ends_with("/.")) text.resize(text.size() - 2);
    else if (text == "/.") return "/";
    else break;
  }
  return text;
}

std::optional<Descriptor> openDirectoryNoFollow(const std::filesystem::path &path) {
  if (path.empty()) return std::nullopt;
  const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return std::nullopt;
  return Descriptor(fd);
}

bool sameEntry(int fd, const std::filesystem::path &path) noexcept {
  struct stat held {}, current {};
  return ::fstat(fd, &held) == 0 && ::lstat(path.c_str(), &current) == 0 &&
         held.st_dev == current.st_dev && held.st_ino == current.st_ino;
}

bool sameFile(int dirFd, const FileIdentity &file) noexcept {
  struct stat current {};
  return ::fstatat(dirFd, file.name.c_str(), &current, AT_SYMLINK_NOFOLLOW) == 0 &&
         S_ISREG(current.st_mode) && current.st_dev == file.device && current.st_ino == file.inode;
}

bool isSinglePathComponent(std::string_view name) noexcept {
  return !name.empty() && name != "." && name != ".." && name.find('/') == std::string_view::npos;
}

bool isProcessId(std::string_view text) noexcept {
  if (text.empty() || text.front() < '1' || text.front() > '9') return false;
  constexpr uint64_t kMaxPid = static_cast<uint64_t>(std::numeric_limits<pid_t>::max());
  uint64_t value = 0;
  for (const char byte : text) {
    if (byte < '0' || byte > '9') return false;
    value = value * 10 + static_cast<uint64_t>(byte - '0');
    if (value > kMaxPid) return false;
  }
  return true;
}

bool isPartialWriteName(std::string_view name, std::string_view artifact) noexcept {
  constexpr std::string_view kPartial = ".partial";
  if (!name.starts_with(artifact) || !name.ends_with(kPartial)) return false;
  const size_t pidStart = artifact.size();
  if (name.size() <= pidStart + 1 + kPartial.size() || name[pidStart] != '.') return false;
  return isProcessId(name.substr(pidStart + 1, name.size() - pidStart - 1 - kPartial.size()));
}

bool isGeneratedProgramArtifact(std::string_view name) noexcept {
  return name == "model.mil" || name == "weights.bin" ||
         isPartialWriteName(name, "model.mil") || isPartialWriteName(name, "weights.bin");
}

std::optional<ProgramDirectory> openProgramDirectory(int rootFd, const std::string &name) {
  if (!isSinglePathComponent(name)) return std::nullopt;
  const int raw = ::openat(rootFd, name.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (raw < 0) return std::nullopt;
  Descriptor dirFd(raw);
  const int streamFd = ::dup(dirFd.get());
  if (streamFd < 0) return std::nullopt;
  DIR *stream = ::fdopendir(streamFd);
  if (!stream) {
    ::close(streamFd);
    return std::nullopt;
  }
  std::vector<FileIdentity> files;
  bool valid = true;
  for (;;) {
    errno = 0;
    dirent *entry = ::readdir(stream);
    if (!entry) {
      valid = errno == 0;
      break;
    }
    const std::string_view entryName(entry->d_name);
    if (entryName == "." || entryName == "..") continue;
    struct stat status {};
    if (!isGeneratedProgramArtifact(entryName) ||
        ::fstatat(dirFd.get(), entry->d_name, &status, AT_SYMLINK_NOFOLLOW) != 0 ||
        !S_ISREG(status.st_mode)) {
      valid = false;
      break;
    }
    files.push_back({std::string(entryName), status.st_dev, status.st_ino});
  }
  ::closedir(stream);
  if (!valid) return std::nullopt;
  return ProgramDirectory{std::move(dirFd), std::move(files)};
}

bool holds(int directory, std::string_view name, std::span<const uint8_t> bytes) {
  const std::string file(name);
  const int raw = ::openat(directory, file.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (raw < 0) {
    if (errno == ENOENT) return false;
    throw std::runtime_error("unable to read ANE artifact " + file);
  }
  Descriptor input(raw);
  struct stat status {};
  if (::fstat(input.get(), &status) != 0 || !S_ISREG(status.st_mode))
    throw std::runtime_error("refusing non-file ANE artifact " + file);
  if (static_cast<uint64_t>(status.st_size) != bytes.size()) return false;
  std::vector<uint8_t> contents(bytes.size());
  size_t read = 0;
  while (read < contents.size()) {
    const ssize_t count = ::read(input.get(), contents.data() + read, contents.size() - read);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) throw std::runtime_error("unable to read ANE artifact " + file);
    read += static_cast<size_t>(count);
  }
  return std::ranges::equal(contents, bytes);
}

} // namespace

std::filesystem::path cacheDirectory() {
  char path[PATH_MAX];
  const size_t size = confstr(_CS_DARWIN_USER_CACHE_DIR, path, sizeof path);
  if (!size || size > sizeof path) throw std::runtime_error("macOS names no per-user cache directory");
  return std::filesystem::path(path) / "splash-ane";
}

std::optional<std::string> unavailable() {
  try {
    static_cast<void>(api());
  } catch (const std::exception &error) {
    return error.what();
  }
  return std::nullopt;
}

uint32_t Surface::rowBytes(uint32_t width, Element element) noexcept {
  return (width * elementBytes(element) + 63) / 64 * 64;
}

uint64_t Surface::bytes(uint32_t rows, uint32_t width, Element element) noexcept {
  return alignUp(uint64_t{rowBytes(width, element)} * rows);
}

const char *Surface::milType(Element element) noexcept { return element == Element::Int8 ? "int8" : "fp16"; }

std::string Surface::strides(uint32_t rows) const {
  const uint64_t stride = strideBytes / elementBytes(element), plane = uint64_t{rows} * stride;
  return "[" + std::to_string(plane) + ", " + std::to_string(plane) + ", " + std::to_string(stride) + ", 1]";
}

std::string Surface::bufferType(uint32_t rows, uint32_t width) const {
  return std::string("tensor_buffer<") + milType(element) + ", shape=[1, 1, " + std::to_string(rows) + ", " +
         std::to_string(width) + "], strides=" + strides(rows) + ", interleave_factors=[1, 1, 1, 1]>";
}

Surface Surface::create(metal::MetalBackend &backend, uint32_t rows, uint32_t width, Element element,
                        const metal::MetalBuffer &memory) {
  const uint32_t stride = rowBytes(width, element);
  const uint64_t size = bytes(rows, width, element);
  NSMutableDictionary *properties = [@{
    (id)kIOSurfaceWidth : @(width),
    (id)kIOSurfaceHeight : @(rows),
    (id)kIOSurfaceBytesPerElement : @(elementBytes(element)),
    (id)kIOSurfaceBytesPerRow : @(stride),
    (id)kIOSurfaceAllocSize : @(size),
    (id)kIOSurfacePixelFormat : @(element == Element::Int8 ? 0x4c303038 : 0x4c303068), // 'L008', 'L00h'
  } mutableCopy];
  if (memory) {
    const auto address = reinterpret_cast<uintptr_t>(memory.contents());
    if (!address || address % static_cast<uintptr_t>(getpagesize()) || memory.sizeBytes() != size)
      throw std::invalid_argument("an IOSurface takes whole pages of memory the CPU reaches");
    // The SDK headers do not define this key.
    properties[@"IOSurfaceAddress"] = @(address);
  }
  IOSurfaceRef created = IOSurfaceCreate((__bridge CFDictionaryRef)properties);
  if (!created) throw std::runtime_error("IOSurface creation failed");
  std::shared_ptr<void> owner(created, [](void *surface) { CFRelease(surface); });
  if (IOSurfaceGetBytesPerRow(created) != stride || IOSurfaceGetAllocSize(created) != size)
    throw std::runtime_error("IOSurface took another row stride or size");
  if (memory && IOSurfaceGetBaseAddress(created) != memory.contents())
    throw std::runtime_error("IOSurface did not take the memory it was given");
  Surface result;
  result.buffer = memory ? memory
                         : backend.wrapSharedMemory(IOSurfaceGetBaseAddress(created), size, owner, "ane surface");
  result.surface = std::move(owner);
  result.element = element;
  result.strideBytes = stride;
  return result;
}

std::vector<uint8_t> constantBlob(std::span<const _Float16> values) {
  constexpr uint64_t kData = 128;
  std::vector<uint8_t> blob(kData + values.size_bytes());
  const auto put = [&](uint64_t offset, auto value) { std::memcpy(blob.data() + offset, &value, sizeof value); };
  put(0, uint32_t{1}); // blobs
  put(4, uint32_t{2}); // storage version
  put(kConstantOffset, uint32_t{0xdeadbeef}); // the record's sentinel
  put(kConstantOffset + 4, uint32_t{1});      // fp16
  put(kConstantOffset + 8, uint64_t{values.size_bytes()});
  put(kConstantOffset + 16, kData);
  std::memcpy(blob.data() + kData, values.data(), values.size_bytes());
  return blob;
}

// `inputs` and `output` are symbol indices among all procedures', which a request takes.
struct Procedure final {
  std::string function;
  std::vector<std::string> inputs;
  std::vector<uint32_t> inputSymbols;
  uint32_t outputSymbol = 0;

  bool operator==(const Procedure &) const = default;
};

// Shared with the work it queues, which may outlive the Program; the last owner deletes it on the service's queue.
struct Program::Impl {
  explicit Impl(const Api &api) : api(api) {}
  ~Impl() { release(); }

  template <class F> decltype(auto) guarded(const char *step, F &&body);
  // A directory's source model, neither compiled nor loaded.
  void open(const std::filesystem::path &directory, const std::string &key);
  [[nodiscard]] bool compiled();
  void purge();
  void compile();
  // Loads the compiled model. With `recompile`, a failed load purges, recompiles, and retries because the service may
  // retain an unloadable compilation or lose one it just named. Returns whether it compiled.
  bool load(bool recompile);
  [[nodiscard]] std::vector<Procedure> describe();
  void unload();
  // unload(), ignoring a failure.
  void release() noexcept;

  const Api &api;
  __strong id model = nil;
  // `model` and `procedures` are set, and `loaded` changed, only on the service's queue.
  std::vector<Procedure> procedures;
  std::atomic<bool> loaded = false;
#ifdef SPLASH_ANE_INSTRUMENTATION
  ProgramInstrumentation::Faults faults;
  std::atomic<uint64_t> enqueues = 0;
#endif
};

struct Program::Binding::State final {
  std::weak_ptr<const Program::Impl> program;
  __strong NSNumber *procedure = nil;
  __strong NSArray *inputs = nil, *inputIndices = nil, *outputs = nil, *outputIndices = nil;
  // The IOSurfaces the service's objects wrap.
  std::vector<std::shared_ptr<void>> surfaces;
};

template <class F> decltype(auto) Program::Impl::guarded(const char *step, F &&body) {
#ifdef SPLASH_ANE_INSTRUMENTATION
  return ane::guarded(step, [&]() -> decltype(auto) {
    if (faults.raiseAt == step) [NSException raise:@"SplashInjectedFault" format:@"an injected fault"];
    return std::forward<F>(body)();
  });
#else
  return ane::guarded(step, std::forward<F>(body));
#endif
}

void Program::Impl::open(const std::filesystem::path &directory, const std::string &key) {
  model = guarded("model creation", [&] {
    return [api.model modelAtURL:[NSURL fileURLWithPath:@(directory.c_str()) isDirectory:YES] key:@(key.c_str())];
  });
  if (!model) fail("model creation", nil);
}

void Program::Impl::purge() {
  guarded("purge", [&] { [api.client purgeCompiledModel:model]; });
}

bool Program::Impl::compiled() {
  return guarded("compiled model lookup", [&] { return [api.client compiledModelExistsFor:model]; });
}

void Program::Impl::compile() {
  guarded("compilation", [&] {
    NSDictionary *options = @{@"kANEFModelType" : @"kANEFModelMIL", @"kANEFNetPlistFilenameKey" : @"model.mil"};
    NSError *error = nil;
    if (![api.client compileModel:model options:options qos:kQos error:&error]) fail("compilation", error);
  });
}

bool Program::Impl::load(bool recompile) {
  const bool again = guarded("load", [&] {
    NSError *error = nil;
    bool lost = false;
#ifdef SPLASH_ANE_INSTRUMENTATION
    lost = faults.lostLoads && faults.lostLoads--;
#endif
    if (!lost && [api.client loadModel:model options:@{} qos:kQos error:&error]) return false;
    if (!recompile) fail("load", error);
    purge();
    compile();
    error = nil;
    if (![api.client loadModel:model options:@{} qos:kQos error:&error]) fail("load", error);
    return true;
  });
  loaded = true;
  return again;
}

std::vector<Procedure> Program::Impl::describe() {
  return guarded("model attributes", [&] {
    const auto undescribed = [] { return std::runtime_error("ANE program does not describe its procedures"); };
    NSDictionary *attributes = [model modelAttributes];
    if (![attributes isKindOfClass:NSDictionary.class]) throw undescribed();
    NSDictionary *description = attributes[@"ANEFModelDescription"];
    if (![description isKindOfClass:NSDictionary.class]) throw undescribed();
    NSArray *symbols = description[@"kANEFModelInputSymbolsArrayKey"];
    NSDictionary *functions = description[@"kANEFModelProcedureNameToIDMapKey"];
    NSArray *entries = description[@"ANEFModelProcedures"];
    if (![symbols isKindOfClass:NSArray.class] || ![functions isKindOfClass:NSDictionary.class] ||
        ![entries isKindOfClass:NSArray.class] || entries.count != functions.count)
      throw undescribed();
    std::vector<Procedure> result(entries.count);
    for (NSString *function in functions) {
      NSNumber *index = functions[function];
      if (![function isKindOfClass:NSString.class] || ![index isKindOfClass:NSNumber.class]) throw undescribed();
      if (index.unsignedIntegerValue >= entries.count)
        throw std::runtime_error("ANE program names an unknown procedure");
      result[index.unsignedIntegerValue].function = function.UTF8String;
    }
    for (NSDictionary *entry in entries) {
      if (![entry isKindOfClass:NSDictionary.class]) throw undescribed();
      NSNumber *index = entry[@"ANEFModelProcedureID"];
      NSArray *outputs = entry[@"ANEFModelOutputSymbolIndexArray"];
      NSArray *inputs = entry[@"ANEFModelInputSymbolIndexArray"];
      if (![index isKindOfClass:NSNumber.class] || ![outputs isKindOfClass:NSArray.class] ||
          ![inputs isKindOfClass:NSArray.class])
        throw undescribed();
      if (index.unsignedIntegerValue >= entries.count || outputs.count != 1)
        throw std::runtime_error("ANE program has a procedure of other than one output");
      NSNumber *output = outputs[0];
      if (![output isKindOfClass:NSNumber.class]) throw undescribed();
      Procedure &procedure = result[index.unsignedIntegerValue];
      procedure.outputSymbol = output.unsignedIntValue;
      for (NSNumber *symbol in inputs) {
        if (![symbol isKindOfClass:NSNumber.class]) throw undescribed();
        if (symbol.unsignedIntegerValue >= symbols.count)
          throw std::runtime_error("ANE program names an unknown input");
        NSString *input = symbols[symbol.unsignedIntegerValue];
        if (![input isKindOfClass:NSString.class]) throw undescribed();
        procedure.inputSymbols.push_back(symbol.unsignedIntValue);
        procedure.inputs.emplace_back(input.UTF8String);
      }
    }
    return result;
  });
}

void Program::Impl::unload() {
  guarded("unload", [&] {
    NSError *error = nil;
    if (![api.client unloadModel:model options:@{} qos:kQos error:&error]) fail("unload", error);
  });
  loaded = false;
}

void Program::Impl::release() noexcept {
  if (!loaded) return;
  try {
    unload();
  } catch (...) {
  }
}

// The last owner, a Program or queued work, deletes the state on the service queue. Any loaded model is unloaded there;
// callers do not wait.
std::shared_ptr<Program::Impl> Program::made() {
  return {new Impl(api()), [](Impl *impl) {
              dispatch_async(impl->api.queue, ^{
                @autoreleasepool {
                  delete impl;
                }
              });
          }};
}

// The source's hash names its directory and the service's key.
Program::Program(std::string_view mil, std::span<const uint8_t> weights, Limits limits,
                 const std::filesystem::path &cache)
    : impl_(made()), limits_(std::move(limits)) {
  construct(mil, weights, hex(fnv1a(weights, fnv1a(bytesOf(mil)))), cache);
}

Program::Program(std::string_view mil, std::span<const uint8_t> weights, const Kept &kept, Limits limits,
                 const std::filesystem::path &cache)
    : impl_(made()), limits_(std::move(limits)) {
  construct(mil, weights, kept.key, cache);
}

Program::Program(const Kept &kept, Limits limits, const std::filesystem::path &cache)
    : impl_(made()), limits_(std::move(limits)) {
#ifdef SPLASH_ANE_INSTRUMENTATION
  impl_->faults = takeArmed();
#endif
  const std::filesystem::path directory = cache / kept.key;
  for (const char *name : {"model.mil", "weights.bin"})
    if (!std::filesystem::is_regular_file(directory / name)) throw std::runtime_error("ANE program is not kept");
  runOnQueue(impl_->api, limits_, [impl = impl_, directory, key = kept.key] { impl->open(directory, key); });
}

void Program::discard(const Kept &kept, Limits limits, const std::filesystem::path &cache) {
  const std::filesystem::path rootPath = normalizedRootPath(cache);
  const std::optional<Descriptor> root = openDirectoryNoFollow(rootPath);
  if (!root) return;
  const std::optional<ProgramDirectory> program = openProgramDirectory(root->get(), kept.key);
  if (!program) return;
  const std::filesystem::path directory = rootPath / kept.key;
  std::exception_ptr failure;
  if (sameEntry(root->get(), rootPath) && sameEntry(program->fd.get(), directory)) try {
      const std::shared_ptr<Impl> impl = made();
      runOnQueue(impl->api, limits, [impl, directory, key = kept.key] {
        impl->open(directory, key);
        if (impl->compiled()) impl->purge();
      });
    } catch (...) {
      failure = std::current_exception();
    }
  for (const FileIdentity &file : program->files)
    if (sameFile(program->fd.get(), file)) ::unlinkat(program->fd.get(), file.name.c_str(), 0);
  if (sameEntry(root->get(), rootPath) && sameEntry(program->fd.get(), directory))
    ::unlinkat(root->get(), kept.key.c_str(), AT_REMOVEDIR);
  if (failure) std::rethrow_exception(failure);
}

// Rewrites any directory file whose bytes differ from the source.
void Program::construct(std::string_view mil, std::span<const uint8_t> weights, const std::string &key,
                        const std::filesystem::path &cache) {
#ifdef SPLASH_ANE_INSTRUMENTATION
  impl_->faults = takeArmed();
  if (!impl_->faults.changedMethod.empty()) check(changed(impl_->faults.changedMethod));
#endif
  const std::filesystem::path rootPath = normalizedRootPath(cache);
  if (!isSinglePathComponent(key)) throw std::runtime_error("refusing an unsafe ANE program key");
  std::filesystem::create_directories(rootPath);
  const std::optional<Descriptor> root = openDirectoryNoFollow(rootPath);
  if (!root || !sameEntry(root->get(), rootPath)) throw std::runtime_error("refusing an unsafe ANE cache directory");
  if (::mkdirat(root->get(), key.c_str(), 0700) != 0 && errno != EEXIST)
    throw std::runtime_error("unable to create ANE program directory");
  std::optional<ProgramDirectory> program = openProgramDirectory(root->get(), key);
  if (!program) throw std::runtime_error("refusing an unsafe ANE program directory");
  const std::filesystem::path directory = rootPath / key;
  bool written = false;
  for (const auto &[name, bytes] : {std::pair{"model.mil", bytesOf(mil)}, std::pair{"weights.bin", weights}})
    if (!holds(program->fd.get(), name, bytes)) {
      writeWhole(program->fd.get(), name, bytes);
      written = true;
    }
  if (!sameEntry(root->get(), rootPath) || !sameEntry(program->fd.get(), directory))
    throw std::runtime_error("ANE cache directory changed while writing");

  runOnQueue(impl_->api, limits_, [impl = impl_, directory, key, written] {
    impl->open(directory, key);
    bool compiled = impl->compiled();
    // A compilation under the caller's key may describe the previous files.
    if (compiled && written) {
      impl->purge();
      compiled = false;
    }
    if (!compiled) impl->compile();
    // A newly compiled model can also be lost before it loads.
    impl->load(true);
    impl->procedures = impl->describe();
  });
}

Program::~Program() {
  try {
    unload(limits_);
  } catch (...) {
  }
}

uint32_t Program::procedure(std::string_view function) const {
  const auto found = std::ranges::find(impl_->procedures, function, &Procedure::function);
  if (found == impl_->procedures.end())
    throw std::invalid_argument("ANE program has no function " + std::string(function));
  return static_cast<uint32_t>(found - impl_->procedures.begin());
}

const std::vector<std::string> &Program::inputs(uint32_t procedure) const {
  return impl_->procedures.at(procedure).inputs;
}

Program::Binding Program::bind(uint32_t procedure, std::span<const Surface> inputs, const Surface &output) const {
#ifdef SPLASH_ANE_INSTRUMENTATION
  const auto &[bound, instead] = impl_->faults.swappedBinding;
  if (!bound.empty() && impl_->procedures.at(procedure).function == bound) procedure = Program::procedure(instead);
#endif
  const Procedure &called = impl_->procedures.at(procedure);
  if (inputs.size() != called.inputs.size()) throw std::invalid_argument("ANE program input count mismatch");
  auto state = std::make_shared<Binding::State>();
  state->program = impl_;
  @autoreleasepool {
    const auto object = [&](const Surface &surface) {
      if (!surface.surface) throw std::invalid_argument("ANE program bound to a surface of no IOSurface");
      state->surfaces.push_back(surface.surface);
      return impl_->guarded("surface object creation", [&] {
        id result = [impl_->api.surface objectWithIOSurface:(IOSurfaceRef)surface.surface.get()];
        if (!result) fail("surface object creation", nil);
        return result;
      });
    };
    NSMutableArray *objects = [NSMutableArray arrayWithCapacity:inputs.size()];
    NSMutableArray *indices = [NSMutableArray arrayWithCapacity:inputs.size()];
    for (size_t index = 0; index < inputs.size(); ++index) {
      [objects addObject:object(inputs[index])];
      [indices addObject:@(called.inputSymbols[index])];
    }
    state->inputs = [objects copy];
    state->inputIndices = [indices copy];
    state->outputs = @[ object(output) ];
    state->outputIndices = @[ @(called.outputSymbol) ];
    state->procedure = @(procedure);
  }
  return Binding(std::move(state));
}

void Program::enqueue(const Binding &binding, const metal::SharedEvent &waited, uint64_t wait,
                      const metal::SharedEvent &signalled, uint64_t signal, std::function<void(bool)> done) {
#ifdef SPLASH_ANE_INSTRUMENTATION
  const uint64_t sequence = ++impl_->enqueues;
  if (sequence == impl_->faults.throwingEnqueue) throw std::runtime_error("ANE enqueue failed: an injected fault");
#endif
  if (!binding.state_ || binding.state_->program.lock() != impl_)
    throw std::invalid_argument("ANE program given another program's binding");
  if (!impl_->loaded) throw std::runtime_error("ANE program is not loaded");
  const Binding::State &bound = *binding.state_;
#ifdef SPLASH_ANE_INSTRUMENTATION
  {
    std::lock_guard lock(armed().mutex);
    ++armed().queued[impl_->procedures.at(bound.procedure.unsignedIntegerValue).function];
  }
#endif
  const Api &api = impl_->api;
  @autoreleasepool {
    id waitNative = (__bridge id)waited.nativeHandle(), signalNative = (__bridge id)signalled.nativeHandle();
    // The service shares events by Mach port. Metal validation wrappers lack `eventPort` and would raise an Objective-C
    // exception.
    const SEL port = NSSelectorFromString(@"eventPort");
    if (![waitNative respondsToSelector:port] || ![signalNative respondsToSelector:port])
      throw std::runtime_error("the Neural Engine cannot share a Metal event the validation layer wraps");
    id events = impl_->guarded("event creation", [&] {
      id signalEvent = [api.signalEvent signalEventWithValue:signal symbolIndex:0 eventType:0 sharedEvent:signalNative];
      id waitEvent = [api.waitEvent waitEventWithValue:wait sharedEvent:waitNative eventType:0];
      if (!signalEvent || !waitEvent) fail("event creation", nil);
      id result = [api.events sharedEventsWithSignalEvents:@[ signalEvent ] waitEvents:@[ waitEvent ]];
      if (!result) fail("event creation", nil);
      return result;
    });
    id request = impl_->guarded("request creation", [&] {
      id result = [api.request requestWithInputs:bound.inputs
                                    inputIndices:bound.inputIndices
                                         outputs:bound.outputs
                                   outputIndices:bound.outputIndices
                                   weightsBuffer:nil
                                       perfStats:nil
                                  procedureIndex:bound.procedure
                                    sharedEvents:events
                               transactionHandle:nil];
      if (!result) fail("request creation", nil);
      return result;
    });
    // An evaluation with shared events runs asynchronously and requires a completion handler.
    void (^report)(BOOL, NSError *) = ^(BOOL success, NSError *) {
      done(success);
    };
    const std::function<void()> evaluate = [impl = impl_, request] {
      impl->guarded("evaluation", [&] {
        NSError *error = nil;
        if (![impl->api.client evaluateWithModel:impl->model options:@{} request:request qos:kQos error:&error])
          fail("evaluation", error);
      });
    };
    impl_->guarded("completion handler", [&] { [request setCompletionHandler:report]; });
#ifdef SPLASH_ANE_INSTRUMENTATION
      const auto poison = [waited, signalled, wait, signal, output = bound.surfaces.back(), report] {
        waited.notify(wait, [signalled, signal, output, report] {
        *static_cast<uint16_t *>(IOSurfaceGetBaseAddress(static_cast<IOSurfaceRef>(output.get()))) = 0x7c00;
          signalled.signal(signal);
        report(YES, nil);
      });
    };
      const std::function<void()> lagged = [waited, wait, evaluate, report, lag = impl_->faults.lag] {
        waited.notify(wait, [evaluate, report, lag] {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, std::chrono::nanoseconds(lag).count()),
                       dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
                         try {
                           evaluate();
                         } catch (const std::exception &) {
                           report(NO, nil);
                         }
                       });
      });
    };
    evaluateWithFaults(impl_->faults, sequence, report, impl_->faults.lag.count() ? lagged : evaluate, poison);
#else
    evaluate();
#endif
  }
}

void Program::unload(Limits limits) {
  limits_ = std::move(limits);
  runOnQueue(impl_->api, limits_, [impl = impl_] {
    if (impl->loaded) impl->unload();
  });
}

bool Program::compiled(Limits limits) {
  limits_ = std::move(limits);
  // Keeps the implementation alive if the caller stops waiting.
  const auto held = std::make_shared<bool>();
  runOnQueue(impl_->api, limits_, [impl = impl_, held] { *held = impl->compiled(); });
  return *held;
}

bool Program::compile(Limits limits) {
  limits_ = std::move(limits);
  const auto made = std::make_shared<bool>();
  runOnQueue(impl_->api, limits_, [impl = impl_, made] {
    if (impl->compiled()) return;
    impl->compile();
    *made = true;
  });
  return *made;
}

bool Program::load(Limits limits, bool compiling) {
  limits_ = std::move(limits);
  const auto made = std::make_shared<bool>();
  runOnQueue(impl_->api, limits_, [impl = impl_, compiling, made] {
    if (impl->loaded) return;
#ifdef SPLASH_ANE_INSTRUMENTATION
    if (impl->faults.failingLoad) throw std::runtime_error("ANE load failed: an injected fault");
#endif
    if (!impl->compiled()) {
      if (!compiling) throw std::runtime_error("ANE program is not compiled");
      impl->compile();
      *made = true;
    }
    if (impl->load(compiling)) *made = true;
    try {
      std::vector<Procedure> described = impl->describe();
      if (impl->procedures.empty()) impl->procedures = std::move(described);
      else if (described != impl->procedures)
        throw std::runtime_error("ANE program describes other procedures once loaded again");
    } catch (...) {
      impl->release();
      throw;
    }
  });
  return *made;
}

#ifdef SPLASH_ANE_INSTRUMENTATION
void ProgramInstrumentation::arm(Faults faults) {
  std::lock_guard lock(armed().mutex);
  armed().faults = std::move(faults);
}
std::map<std::string, uint64_t> ProgramInstrumentation::takeQueued() {
  std::lock_guard lock(armed().mutex);
  return std::exchange(armed().queued, {});
}
#endif

std::optional<std::string> recall(std::string_view key) noexcept {
  try {
    std::ifstream file(rememberedFile(key));
    std::string line;
    if (std::getline(file, line)) return line;
  } catch (const std::exception &) {
    // Nothing remembered can be read.
  }
  return std::nullopt;
}

bool remember(std::string_view key, std::string_view line) noexcept {
  try {
    const std::filesystem::path rootPath = normalizedRootPath(cacheDirectory());
    std::filesystem::create_directories(rootPath);
    const std::optional<Descriptor> root = openDirectoryNoFollow(rootPath);
    if (!root || !sameEntry(root->get(), rootPath)) return false;
    writeWhole(root->get(), rememberedFile(key).filename().string(), bytesOf(line));
    return true;
  } catch (const std::exception &) {
    return false;
  }
}

} // namespace splash::ane
