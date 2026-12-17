#include "Checked.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestStderr.hpp"
#include "model/Crc32c.hpp"
#include "model/SlotFile.hpp"
#include "model/SsdReaders.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <csignal>
#include <cstdarg>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// While set, a write of this test's files fails with this error, as a full
// volume fails it: the slot file's pwrite is this one in the test binary,
// which otherwise passes the call on.
static std::atomic<int> failingWrites{0};

extern "C" ssize_t pwrite(int descriptor, const void *data, size_t bytes, off_t offset) {
  if (const int error = failingWrites.load()) {
    errno = error;
    return -1;
  }
  using Write = ssize_t (*)(int, const void *, size_t, off_t);
  static const auto next = reinterpret_cast<Write>(::dlsym(RTLD_NEXT, "pwrite"));
  return next(descriptor, data, bytes, offset);
}

// While set, this test's files find a volume that returns no blocks, as HFS+
// and exFAT refuse a punch: the slot file's fcntl is this one in the test
// binary, which otherwise passes the call and its argument on.
static std::atomic<bool> refusingPunches{false};
// While set, each punch takes this long first, as on slow storage.
static std::atomic<int> punchMilliseconds{0};

extern "C" int fcntl(int descriptor, int command, ...) {
  if (command == F_PUNCHHOLE && refusingPunches.load()) {
    errno = ENOTTY;
    return -1;
  }
  if (command == F_PUNCHHOLE)
    std::this_thread::sleep_for(std::chrono::milliseconds(punchMilliseconds.load()));
  va_list arguments;
  va_start(arguments, command);
  void *const argument = va_arg(arguments, void *);
  va_end(arguments);
  using Control = int (*)(int, int, ...);
  static const auto next = reinterpret_cast<Control>(::dlsym(RTLD_NEXT, "fcntl"));
  return next(descriptor, command, argument);
}

using splash::AwakeClock;
using splash::kHostPageBytes;
using splash::model::DiskBudget;
using splash::model::SlotFile;
using splash::model::SlotRecord;
using splash::model::slotFileDamage;
using splash::model::SsdReaders;

// A slot is its payload rounded up to whole host pages, as uncached IO wants.
static_assert(SlotFile::slotBytesFor(1) == kHostPageBytes &&
              SlotFile::slotBytesFor(kHostPageBytes) == kHostPageBytes &&
              SlotFile::slotBytesFor(kHostPageBytes + 1) == 2 * kHostPageBytes);

using splash::test::capturedStderr;
using splash::test::dataBytes;
using splash::test::rejects;
using splash::test::require;

static void testFailedWriteStopsWriting() {
  const pid_t child = fork();
  require(child >= 0, "failed to isolate file limit test");
  if (!child) {
    int result = 0;
    try {
      constexpr size_t size = kHostPageBytes;
      // The engine starts with the default disposition, which kills the
      // process on a write past the limit, so the file has to change it.
      signal(SIGXFSZ, SIG_DFL);
      auto budget = std::make_shared<DiskBudget>(2 * size);
      SlotFile file(size, budget);
      auto complete = file.acquire(size);
      auto partial = file.acquire(size);
      std::vector<std::byte> source(size, std::byte{1}), output(size);
      require(file.write(complete, {source}, {})->wait(), "initial write failed");
      struct rlimit original;
      require(getrlimit(RLIMIT_FSIZE, &original) == 0, "file limit unavailable");
      auto limited = original;
      // The second slot starts at size: allow half its payload before failure.
      limited.rlim_cur = size + size / 2;
      require(setrlimit(RLIMIT_FSIZE, &limited) == 0, "file limit could not be set");
      std::fill(source.begin(), source.end(), std::byte{2});
      require(!file.write(partial, {source}, {})->wait(), "partial write reported success");
      require(!file.read(partial, {output}, {})->wait(), "partially written slot was readable");
      require(budget->writtenBytes() == size + size / 2 && budget->readBytes() == 0,
              "IO counters lost a partial write or counted an invalid read");
      require(setrlimit(RLIMIT_FSIZE, &original) == 0, "file limit restore failed");
      require(!file.writable() && budget->writesStopped() &&
                  file.write(partial, {source}, {}) == nullptr,
              "storage failure did not stop further writes");
      // A closed file still rejects a write that does not fit its slots.
      std::vector<std::byte> oversized(size + 1);
      rejects([&] { static_cast<void>(file.write(partial, {oversized}, {})); },
              "slot write does not match this file's slots",
              "a closed file absorbed a write of more than a slot");
      require(file.read(complete, {output}, {})->wait() && output.front() == std::byte{1},
              "complete slot became unreadable after a storage failure");
      require(budget->readBytes() == size, "successful read bytes were not counted");
    } catch (const std::exception &error) {
      std::cerr << error.what() << '\n';
      result = 1;
    }
    _exit(result);
  }
  int status = 0;
  require(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "file failure/integrity test failed");
}

// Unaligned spans of any size move through the worker's buffer; a write stores only the host pages
// they reach, and a read may take less than was written.
static void testScatteredSpans() {
  // Three of the worker's 1 MiB chunks, the last one partial.
  constexpr size_t size = (2 << 20) + 3 * kHostPageBytes;
  auto budget = std::make_shared<DiskBudget>(size);
  SlotFile file(size, budget);
  auto slot = file.acquire(size);
  std::vector<std::byte> source(size);
  for (size_t index = 0; index < source.size(); ++index)
    source[index] = static_cast<std::byte>(index * 131 + 7);
  // Odd addresses and lengths, an empty span, and one span across the first
  // chunk's end, adding up to less than a slot.
  const std::span<const std::byte> bytes(source);
  const std::vector<std::span<const std::byte>> spans{
      bytes.subspan(1, 7), bytes.subspan(4099, 0), bytes.subspan(4099, (1 << 20) + 12345),
      bytes.subspan(33, 999'983)};
  std::vector<std::byte> expected;
  for (auto span : spans) expected.insert(expected.end(), span.begin(), span.end());
  require(splash::alignUp(expected.size()) < size, "the scattered spans fill the slot");
  require(file.write(slot, spans, {})->wait() && budget->writtenBytes() == splash::alignUp(expected.size()),
          "a scattered write failed or did not store exactly the pages of its spans");

  // The pages the write stored through one unaligned span: the spans in
  // order and zeros to the end of the last page. A read past them fails.
  std::vector<std::byte> whole(splash::alignUp(expected.size()) + 1, std::byte{0xff});
  require(file.read(slot, {std::span(whole).subspan(1)}, {})->wait() &&
              std::equal(expected.begin(), expected.end(), whole.begin() + 1) &&
              std::all_of(whole.begin() + 1 + static_cast<std::ptrdiff_t>(expected.size()), whole.end(),
                          [](std::byte value) { return value == std::byte{0}; }),
          "a scattered write did not store its spans in order, then zeros to its last page's end");
  whole.push_back(std::byte{0});
  require(!file.read(slot, {std::span(whole).subspan(1)}, {})->wait(),
          "a read past the pages a write stored succeeded");
  // Less than was written, across the first chunk's end into odd addresses:
  // the read takes the two chunks its spans reach, the second ending with
  // the payload's pages, and nothing around them.
  std::vector<std::byte> head(3 * 4096 + 3), tail((1 << 20) + 5);
  const uint64_t readBefore = budget->readBytes();
  require(file.read(slot, {std::span(head).subspan(3), std::span(tail).subspan(5)}, {})->wait() &&
              budget->readBytes() - readBefore == splash::alignUp(expected.size()),
          "a partial read failed or did not take exactly the chunks it needs");
  require(std::all_of(head.begin(), head.begin() + 3, [](std::byte b) { return b == std::byte{0}; }) &&
              std::all_of(tail.begin(), tail.begin() + 5, [](std::byte b) { return b == std::byte{0}; }) &&
              std::equal(head.begin() + 3, head.end(), expected.begin()) &&
              std::equal(tail.begin() + 5, tail.end(), expected.begin() + (head.size() - 3)),
          "a partial read returned the wrong bytes or wrote outside its spans");
}

// Spans of the given sizes, carved from `storage`: each starts at an address
// aligned like slot offsets, as a Metal buffer does, or where `aligned` is
// false one byte past one.
using Shape = std::vector<std::pair<size_t, bool>>;
static std::vector<std::span<std::byte>> placeSpans(std::vector<std::byte> &storage,
                                                    const Shape &shape) {
  const auto room = [](size_t bytes) { return splash::alignUp(bytes + 1); };
  size_t total = kHostPageBytes;
  for (const auto &[bytes, aligned] : shape) total += room(bytes);
  storage.assign(total, std::byte{0});
  void *base = storage.data();
  size_t space = storage.size();
  auto *cursor = static_cast<std::byte *>(
      std::align(kHostPageBytes, total - kHostPageBytes, base, space));
  std::vector<std::span<std::byte>> spans;
  for (const auto &[bytes, aligned] : shape) {
    spans.emplace_back(cursor + (aligned ? 0 : 1), bytes);
    cursor += room(bytes);
  }
  return spans;
}

// Aligned runs of at least a chunk move straight between memory and file, the rest through the
// buffer; either way the bytes round-trip in order.
static void testAlignedRunsMoveDirectly() {
  constexpr size_t chunk = 1 << 20;
  constexpr size_t size = 3 * chunk;
  auto budget = std::make_shared<DiskBudget>(size);
  SlotFile file(size, budget);
  auto slot = file.acquire(size);
  const std::vector<Shape> shapes{
      // Two chunks straight, and the run's last half chunk through the buffer.
      {{5 * chunk / 2, true}},
      // The last run starts at an unaligned offset of the slot.
      {{3 * chunk / 2, true}, {100, false}, {chunk, true}},
      // The buffer takes only the host pages before a run, so the run starts
      // at an aligned offset of the slot.
      {{3 * kHostPageBytes, false}, {5 * chunk / 4, true}},
  };
  uint32_t state = 1;
  for (const Shape &shape : shapes) {
    std::vector<std::byte> sourceMemory;
    const auto sources = placeSpans(sourceMemory, shape);
    std::vector<std::byte> expected;
    for (const auto span : sources) {
      for (std::byte &value : span) {
        state = state * 1664525u + 1013904223u;
        value = static_cast<std::byte>(state >> 24);
      }
      expected.insert(expected.end(), span.begin(), span.end());
    }
    const uint64_t writtenBefore = budget->writtenBytes();
    require(file.write(slot, {sources.begin(), sources.end()}, {})->wait() &&
                budget->writtenBytes() - writtenBefore == splash::alignUp(expected.size()),
            "a write of aligned runs failed or did not store its pages exactly once");

    // The whole payload into one unaligned span, all of it through the buffer.
    std::vector<std::byte> wholeMemory;
    const auto whole = placeSpans(wholeMemory, {{expected.size(), false}}).front();
    require(file.read(slot, {whole}, {})->wait() &&
                std::equal(expected.begin(), expected.end(), whole.begin()),
            "aligned runs did not land in order");
    // Back into spans of the same shape, the aligned runs straight.
    std::vector<std::byte> destinationMemory;
    const auto destinations = placeSpans(destinationMemory, shape);
    require(file.read(slot, destinations, {})->wait(), "a read into aligned runs failed");
    for (size_t index = 0; index < sources.size(); ++index) {
      require(std::equal(sources[index].begin(), sources[index].end(),
                         destinations[index].begin()),
              "a read into aligned runs returned the wrong bytes");
    }
  }
}

// A queued direct write cancelled behind a parked worker fails and leaves its slot unreadable.
static void testCancelledDirectWrite() {
  constexpr size_t size = 3 << 20;
  SlotFile file(size, std::make_shared<DiskBudget>(size));
  auto slot = file.acquire(size);
  std::vector<std::byte> memory;
  const auto source = placeSpans(memory, {{size, true}}).front();
  require(file.write(slot, {source}, {})->wait(), "the first write of aligned runs failed");
  std::promise<void> reached, release;
  auto released = release.get_future().share();
  std::vector<std::byte> output(size);
  auto hold = file.read(slot, {output}, [&] { reached.set_value(); released.wait(); });
  reached.get_future().wait();
  auto cancelled = file.write(slot, {source}, {});
  cancelled->cancel();
  release.set_value();
  require(hold->wait() && !cancelled->wait(), "a cancelled write of aligned runs succeeded");
  require(file.writable() && !file.read(slot, {output}, {})->wait(),
          "a cancelled write of aligned runs left its slot readable or closed the file");
}

// A freed slot gives its blocks back: two files filling one quota in turn
// occupy what the quota holds on disk, not twice it.
static void testFreedSlotsReturnTheirBlocks() {
  constexpr size_t size = kHostPageBytes;
  auto budget = std::make_shared<DiskBudget>(4 * size);
  SlotFile first(size, budget), second(size, budget);
  std::vector<std::byte> source(size, std::byte{7}), output(size);
  const auto fill = [&](SlotFile &file) {
    std::vector<std::shared_ptr<SlotFile::Slot>> slots;
    for (int index = 0; index < 4; ++index) {
      slots.push_back(file.acquire(size));
      require(slots.back() && file.write(slots.back(), {source}, {})->wait(),
              "a slot of the quota could not be written");
    }
    return slots;
  };
  auto slots = fill(first);
  require(budget->fileBytes() == 4 * size, "written slots were not counted on disk");
  slots.clear();
  // A read of an unwritten slot completes behind the punches queued before it.
  require(!first.read(first.acquire(size), {output}, {})->wait() && budget->fileBytes() == 0,
          "freed slots kept their blocks");
  slots = fill(second);
  require(budget->fileBytes() == 4 * size,
          "two files filling one quota in turn occupied more than it");
}

// A punched slot takes a new write that lands in the hole and reads back.
static void testPunchedSlotIsReusable() {
  constexpr size_t size = 2 * kHostPageBytes;
  auto budget = std::make_shared<DiskBudget>(size);
  SlotFile file(size, budget);
  std::vector<std::byte> first(size, std::byte{1}), second(size / 2, std::byte{2});
  require(file.write(file.acquire(size), {first}, {})->wait(), "the first write failed");
  // The quota holds one slot, so this is the same one.
  auto slot = file.acquire(size);
  std::vector<std::byte> output(second.size());
  require(slot && file.write(slot, {second}, {})->wait() &&
              file.read(slot, {output}, {})->wait() && output == second &&
              budget->fileBytes() == size,
          "a punched slot did not take a new write");
}

// A directory of the temporary directory, removed with everything in it.
class Directory final {
public:
  Directory() {
    std::string name = (std::filesystem::temp_directory_path() / "splash-slots-XXXXXX").string();
    require(::mkdtemp(name.data()) != nullptr, "temporary directory could not be made");
    path_ = name;
  }
  ~Directory() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  Directory(const Directory &) = delete;
  Directory &operator=(const Directory &) = delete;

  [[nodiscard]] std::filesystem::path slots() const { return path_ / "slots"; }
  [[nodiscard]] std::filesystem::path records() const { return path_ / "records"; }
  [[nodiscard]] SlotFile::Persistence persistence(std::string_view tag = "cache") const {
    const auto bytes = std::as_bytes(std::span(tag));
    return {slots(), records(), {bytes.begin(), bytes.end()}, sizeof(uint64_t)};
  }

private:
  std::filesystem::path path_;
};

static std::vector<std::byte> labelOf(uint64_t value) {
  std::vector<std::byte> label(sizeof(value));
  std::memcpy(label.data(), &value, sizeof(value));
  return label;
}

// Flips one byte of a file in place, as damage after the fact would.
static void flipByte(const std::filesystem::path &path, off_t offset) {
  const int descriptor = ::open(path.c_str(), O_RDWR);
  require(descriptor >= 0, "file to damage could not be opened");
  std::byte value{};
  require(::pread(descriptor, &value, 1, offset) == 1, "byte to damage could not be read");
  value ^= std::byte{0xff};
  require(::pwrite(descriptor, &value, 1, offset) == 1, "byte could not be damaged");
  ::close(descriptor);
}

static uint64_t sizeOf(const std::filesystem::path &path) {
  struct stat status {};
  require(::stat(path.c_str(), &status) == 0, "file could not be measured");
  return static_cast<uint64_t>(status.st_size);
}

// A persistent file keeps written, labelled slots for the next process, which adopts them and frees
// the rest.
static void testPersistentSlotsComeBack() {
  constexpr size_t size = kHostPageBytes;
  Directory directory;
  std::vector<std::byte> one(size / 2, std::byte{1}), two(size, std::byte{2}),
      three(size, std::byte{3});
  {
    auto budget = std::make_shared<DiskBudget>(4 * size);
    SlotFile file(size, budget, directory.persistence());
    require(file.persistent() && file.records().empty(), "a new persistent file listed records");
    file.finishAdoption();
    auto first = file.acquire(size), second = file.acquire(size), third = file.acquire(size),
         unlabelled = file.acquire(size);
    require(file.write(first, {one}, {})->wait() && file.write(second, {two}, {})->wait() &&
                file.write(third, {three}, {})->wait() &&
                file.write(unlabelled, {three}, {})->wait(),
            "persistent writes failed");
    file.label(first, labelOf(1));
    file.label(second, labelOf(2));
    file.label(third, labelOf(3));
    third.reset();
    require(file.synchronize({})->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  {
    auto budget = std::make_shared<DiskBudget>(4 * size);
    SlotFile file(size, budget, directory.persistence());
    const std::vector<SlotRecord> records = file.records();
    require(records.size() == 2 && records[0].index == 0 && records[0].label == labelOf(1) &&
                records[0].payloadBytes == size / 2 && records[1].label == labelOf(2) &&
                records[1].payloadBytes == size,
            "the next process did not find exactly the labelled slots it kept");
    auto first = file.adopt(records[0]);
    rejects([&] { static_cast<void>(file.adopt(records[0])); },
            "adopted slot is not one of this file's records", "a slot was adopted twice");
    file.finishAdoption();
    require(budget->usedBytes() == size && budget->fileBytes() == size &&
                sizeOf(directory.slots()) == size,
            "adoption did not keep exactly the adopted slot");
    std::vector<std::byte> output(size / 2);
    require(file.read(first, {output}, {})->wait() && output == one,
            "an adopted slot did not read back");
    rejects([&] { static_cast<void>(file.adopt(records[1])); },
            "slots are adopted only while a persistent slot file opens",
            "a slot was adopted after adoption finished");
    file.seal();
  }
  auto budget = std::make_shared<DiskBudget>(4 * size);
  SlotFile file(size, budget, directory.persistence());
  require(file.records().size() == 1 && file.records()[0].label == labelOf(1),
          "a slot the previous process did not adopt kept its record");
}

// A slot whose payload is shorter than the slot is stored only to the end of
// its last host page, which may end the file; the next process still adopts it.
static void testShortPayloadEndsTheFile() {
  constexpr size_t size = 2 * kHostPageBytes;
  Directory directory;
  const std::vector<std::byte> payload(kHostPageBytes - 1, std::byte{6});
  {
    auto budget = std::make_shared<DiskBudget>(size);
    SlotFile file(size, budget, directory.persistence());
    file.finishAdoption();
    auto slot = file.acquire(size);
    require(file.write(slot, {payload}, {})->wait() && budget->writtenBytes() == kHostPageBytes &&
                sizeOf(directory.slots()) == kHostPageBytes,
            "a short payload's write stored more than its page");
    file.label(slot, labelOf(6));
    require(file.synchronize({})->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  SlotFile file(size, std::make_shared<DiskBudget>(size), directory.persistence());
  require(file.records().size() == 1 && file.records()[0].payloadBytes == payload.size(),
          "a slot whose payload ends the file did not come back");
  auto slot = file.adopt(file.records()[0]);
  file.finishAdoption();
  std::vector<std::byte> output(payload.size());
  require(file.read(slot, {output}, {})->wait() && output == payload, "a short adopted payload did not read back");
}

// An adopted slot's first read checks its payload against the record; damage fails only that slot, which the log
// says once, naming the file, and /status counts.
static void testAdoptedSlotsCheckTheirFirstRead() {
  constexpr size_t size = kHostPageBytes;
  Directory directory;
  std::vector<std::byte> four(size, std::byte{4}), five(size, std::byte{5}), output(size);
  {
    SlotFile file(size, std::make_shared<DiskBudget>(3 * size), directory.persistence());
    file.finishAdoption();
    const std::vector<std::pair<const std::vector<std::byte> *, uint64_t>> payloads{
        {&four, 4}, {&five, 5}, {&five, 6}};
    std::vector<std::shared_ptr<SlotFile::Slot>> kept;
    for (const auto &[payload, label] : payloads) {
      kept.push_back(file.acquire(size));
      require(file.write(kept.back(), {*payload}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(label));
    }
    require(file.synchronize({})->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  flipByte(directory.slots(), 10);
  SlotFile file(size, std::make_shared<DiskBudget>(4 * size), directory.persistence());
  const std::vector<SlotRecord> records = file.records();
  require(records.size() == 3, "the records of three written slots did not come back");
  auto damaged = file.adopt(records[0]);
  auto intact = file.adopt(records[1]);
  auto partial = file.adopt(records[2]);
  file.finishAdoption();
  const uint64_t failures = slotFileDamage().checksumFailures;
  const std::string log = capturedStderr([&] {
    require(!file.read(damaged, {output}, {})->wait(), "a damaged slot read back");
    require(!file.read(damaged, {output}, {})->wait(), "a damaged slot read back the second time");
  });
  require(log.find("Persistent cache file " + directory.slots().string() +
                   ": the copy in slot 0 fails its checksum; the server gives it up, and the request that needed it "
                   "recomputes what it held.") != std::string::npos &&
              log.find("fails its checksum", log.find("fails its checksum") + 1) == std::string::npos &&
              slotFileDamage().checksumFailures == failures + 1,
          "a damaged copy was not said once in the log, naming its file, and counted: " + log);
  require(file.read(intact, {output}, {})->wait() && output == five &&
              file.read(intact, {output}, {})->wait(),
          "an intact adopted slot did not read back");
  std::vector<std::byte> half(size / 2);
  require(!file.read(partial, {half}, {})->wait(),
          "an adopted slot passed a read that did not cover its payload");
  auto fresh = file.acquire(size);
  require(file.write(fresh, {four}, {})->wait() && file.read(fresh, {half}, {})->wait(),
          "a slot this process wrote was checked against a record");
}

// A persistent file cut short leaves behind the records past its end, keeps those within it, and says how short it is
// and how many it left behind (SlotFile::cutShort), which /status counts.
static void testAFileCutShortSaysWhatItLeftBehind() {
  constexpr size_t size = kHostPageBytes;
  Directory directory;
  const std::vector<std::byte> payload(size, std::byte{7});
  {
    SlotFile file(size, std::make_shared<DiskBudget>(3 * size), directory.persistence());
    require(!file.cutShort(), "a new file was cut short");
    file.finishAdoption();
    std::vector<std::shared_ptr<SlotFile::Slot>> kept;
    for (uint64_t label = 1; label <= 3; ++label) {
      kept.push_back(file.acquire(size));
      require(file.write(kept.back(), {payload}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(label));
    }
    require(file.synchronize({})->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  require(::truncate(directory.slots().c_str(), static_cast<off_t>(size + size / 2)) == 0,
          "the slot file could not be cut short");
  const uint64_t cutCopies = slotFileDamage().cutCopies;
  SlotFile file(size, std::make_shared<DiskBudget>(3 * size), directory.persistence());
  const std::optional<SlotFile::CutShort> &cut = file.cutShort();
  require(file.records().size() == 1 && cut && cut->path == directory.slots().string() &&
              cut->fileBytes == size + size / 2 && cut->reachBytes == 3 * size && cut->records == 3 &&
              cut->cut == 2 && slotFileDamage().cutCopies == cutCopies + 2,
          "a file cut short did not say what it left behind: records " + std::to_string(file.records().size()) +
              (cut ? ", file " + std::to_string(cut->fileBytes) + ", reach " + std::to_string(cut->reachBytes) +
                         ", records " + std::to_string(cut->records) + ", cut " + std::to_string(cut->cut)
                   : std::string(", none cut")));
}

// A slot an earlier process wrote checks the whole segment a read touches, so its first bytes need a buffer that
// holds the segment: one of their own size reads them in the process that wrote the slot and not in the next, and
// one of the slot's size reads them in both.
static void testAnAdoptedSlotsFirstBytesNeedTheSegmentsRoom() {
  constexpr size_t size = 4 * kHostPageBytes, prefix = kHostPageBytes;
  Directory directory;
  const std::vector<std::byte> payload(size, std::byte{7});
  const auto firstBytes = [&](SlotFile &file, const SlotFile::Slot &slot, size_t room) {
    auto *bytes = static_cast<std::byte *>(::operator new(room, std::align_val_t{splash::kSlotReadAlignmentBytes}));
    const auto read = file.readAt(slot, 0, prefix, {bytes, room});
    const bool whole = read && read->size() == prefix && (*read)[prefix - 1] == std::byte{7};
    ::operator delete(bytes, std::align_val_t{splash::kSlotReadAlignmentBytes});
    return whole;
  };
  {
    SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence());
    file.finishAdoption();
    auto slot = file.acquire(size);
    require(file.write(slot, {payload}, {})->wait(), "persistent write failed");
    file.label(slot, labelOf(1));
    require(firstBytes(file, *slot, prefix + splash::kSlotReadAlignmentBytes),
            "the process that wrote the slot did not read its first bytes into a buffer of their size");
    require(file.synchronize({})->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence());
  require(file.records().size() == 1, "the written slot's record did not come back");
  auto slot = file.adopt(file.records()[0]);
  file.finishAdoption();
  require(!firstBytes(file, *slot, prefix + splash::kSlotReadAlignmentBytes) && firstBytes(file, *slot, size),
          "an adopted slot's first bytes were read without its segment's room, or not with it");
}

// A file written for another tag empties when it opens; so does a record
// whose bytes changed, alone.
static void testForeignFilesAndDamagedRecordsAreDropped() {
  constexpr size_t size = kHostPageBytes;
  Directory directory;
  std::vector<std::byte> payload(size, std::byte{6});
  const auto fill = [&](std::string_view tag, int slots) {
    SlotFile file(size, std::make_shared<DiskBudget>(4 * size), directory.persistence(tag));
    file.finishAdoption();
    std::vector<std::shared_ptr<SlotFile::Slot>> kept;
    for (int index = 0; index < slots; ++index) {
      kept.push_back(file.acquire(size));
      require(file.write(kept.back(), {payload}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(static_cast<uint64_t>(index)));
    }
    require(file.synchronize({})->wait(), "a persistent file did not synchronize");
    file.seal();
  };
  fill("one", 2);
  {
    SlotFile other(size, std::make_shared<DiskBudget>(4 * size), directory.persistence("two"));
    require(other.records().empty() && sizeOf(directory.slots()) == 0,
            "a file written for another tag was taken back");
  }
  fill("one", 2);
  // The second record starts one record after the first, past the header.
  flipByte(directory.records(), 4096 + 64 + 3);
  SlotFile file(size, std::make_shared<DiskBudget>(4 * size), directory.persistence("one"));
  require(file.records().size() == 1 && file.records()[0].label == labelOf(0),
          "a damaged record was taken back, or took an intact one with it");
}

// Adopted slots count against the budget past its capacity; nothing new is granted until they fit.
static void testAdoptionCountsPastTheQuota() {
  constexpr size_t size = kHostPageBytes;
  Directory directory;
  std::vector<std::byte> payload(size, std::byte{7});
  {
    SlotFile file(size, std::make_shared<DiskBudget>(3 * size), directory.persistence());
    file.finishAdoption();
    std::vector<std::shared_ptr<SlotFile::Slot>> kept;
    for (int index = 0; index < 3; ++index) {
      kept.push_back(file.acquire(size));
      require(file.write(kept.back(), {payload}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(static_cast<uint64_t>(index)));
    }
    require(file.synchronize({})->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  auto budget = std::make_shared<DiskBudget>(size);
  SlotFile file(size, budget, directory.persistence());
  rejects([&] { static_cast<void>(file.acquire(size)); },
          "a persistent slot file acquires slots only after adoption",
          "a persistent file acquired a slot before adoption finished");
  rejects([&] { static_cast<void>(file.synchronize({})); },
          "a persistent slot file takes operations only after adoption",
          "a persistent file ran an operation before adoption finished");
  std::vector<std::shared_ptr<SlotFile::Slot>> adopted;
  for (const SlotRecord &record : file.records())
    adopted.push_back(file.adopt(record));
  file.finishAdoption();
  require(budget->usedBytes() == 3 * size && !file.acquire(size),
          "adoption did not count past the quota, or a slot was granted beyond it");
  adopted.pop_back();
  adopted.pop_back();
  require(budget->usedBytes() == size && !file.acquire(size), "a full quota granted a slot");
  adopted.pop_back();
  require(file.acquire(size) != nullptr, "the quota did not return once adoption gave it up");
}

// Bytes that differ from one place and seed to the next.
static std::vector<std::byte> patterned(size_t size, uint32_t seed) {
  std::vector<std::byte> bytes(size);
  uint32_t state = seed;
  for (std::byte &value : bytes) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<std::byte>(state >> 24);
  }
  return bytes;
}

// A slot counts the host pages of the payload it was acquired for: a quota holds as many shorter
// payloads as its bytes allow beside whole ones, through release and reuse by a payload of
// another size, and the file keeps no more on the volume than the quota counts.
static void testSlotsCountTheirPayloads() {
  constexpr size_t page = kHostPageBytes, size = 4 * page;
  Directory directory;
  auto budget = std::make_shared<DiskBudget>(4 * size);
  SlotFile file(size, budget, directory.persistence());
  file.finishAdoption();
  require(file.quotaBytesFor(1) == page && file.quotaBytesFor(page + 1) == 2 * page &&
              file.quotaBytesFor(size) == size,
          "a slot does not count its payload's host pages");
  std::vector<std::pair<std::shared_ptr<SlotFile::Slot>, std::vector<std::byte>>> held;
  uint32_t seed = 0;
  const auto store = [&](size_t bytes) {
    auto slot = file.acquire(bytes);
    if (!slot)
      return false;
    held.emplace_back(std::move(slot), patterned(bytes, ++seed));
    require(file.write(held.back().first, {held.back().second}, {})->wait(), "a slot write failed");
    return true;
  };
  const auto intact = [&] {
    for (const auto &[slot, payload] : held) {
      std::vector<std::byte> output(payload.size());
      if (!file.read(slot, {output}, {})->wait() || output != payload)
        return false;
    }
    return true;
  };
  // Two whole payloads and eight of a page fill the sixteen pages of the
  // quota, where four slots counted whole would.
  require(store(size) && store(size), "a whole payload was refused");
  for (int index = 0; index < 8; ++index)
    require(store(page - 5), "a quota with room for a page refused a payload of one");
  require(budget->usedBytes() == 4 * size && budget->fileBytes() == 4 * size && !store(1) && intact(),
          "the quota did not hold the payloads its bytes allow, or held more");
  require(file.synchronize({})->wait() && dataBytes(directory.slots()) <= budget->usedBytes(),
          "the file kept more on its volume than the quota counts");
  rejects([&] { static_cast<void>(file.write(held.back().first, {held.front().second}, {})); },
          "slot write does not match this file's slots", "a slot took a payload of more pages than it counts");
  // A payload of a page gives its room to another of one, not to a whole
  // one; a whole one gives its room to four of a page, the first in its slot.
  held.pop_back();
  require(budget->usedBytes() == 4 * size - page && !store(size) && store(page) && !store(1),
          "a released payload's pages did not return, or more than they did");
  held.erase(held.begin());
  for (int index = 0; index < 4; ++index)
    require(store(page), "a released whole slot's pages did not hold payloads of a page");
  require(budget->usedBytes() == 4 * size && !store(1) && intact(), "payloads in a reused slot lost their bytes");
  // Four payloads of a page give their room to a whole one, in a slot that
  // last held one page.
  held.erase(held.end() - 4, held.end());
  require(store(size) && budget->usedBytes() == 4 * size && budget->fileBytes() == 4 * size && intact(),
          "a slot reused for a larger payload did not hold it");
  require(file.synchronize({})->wait() && dataBytes(directory.slots()) <= budget->usedBytes(),
          "reused slots kept more on the volume than the quota counts");
  held.clear();
  require(file.synchronize({})->wait() && budget->usedBytes() == 0 && budget->fileBytes() == 0 &&
              dataBytes(directory.slots()) == 0,
          "released slots kept quota or blocks");
  file.seal();
}

// A clean stop seals the KV file with an end to its punches (RuntimeResources::closePersistentCache,
// supervision::kDrain): on storage that takes 10 ms a punch, the punches of 200 freed slots take 2 s,
// and the sync after them waits past an end 0.1 s away for one punch and itself; the slots whose punch
// had not started keep their records, which the next process frees. Punches that start by the end
// land.
static void testSealedPunchesStopAtTheirEnd() {
  using namespace std::chrono_literals;
  constexpr size_t size = kHostPageBytes;
  constexpr uint32_t count = 200;
  Directory directory;
  const std::vector<std::byte> payload = patterned(size, 4);
  // A file of `slots` labelled slots, freed and sealed with punches until `end` from then, each
  // punch taking `punch`: how long the sync after them took.
  const auto close = [&](uint32_t slots, std::chrono::milliseconds punch, AwakeClock::duration end) {
    auto budget = std::make_shared<DiskBudget>(count * size);
    SlotFile file(size, budget, directory.persistence());
    file.finishAdoption();
    std::vector<std::shared_ptr<SlotFile::Slot>> held;
    for (uint32_t index = 0; index < slots; ++index) {
      held.push_back(file.acquire(size));
      require(file.write(held.back(), {payload}, {})->wait(), "a slot write failed");
      file.label(held.back(), labelOf(index));
    }
    require(file.synchronize({})->wait(), "the slots did not reach the drive");
    punchMilliseconds = static_cast<int>(punch.count());
    const AwakeClock::time_point start = AwakeClock::now();
    held.clear();
    file.seal(start + end);
    require(file.synchronize({})->wait(), "the sync after the punches failed");
    punchMilliseconds = 0;
    return AwakeClock::now() - start;
  };
  const auto took = close(count, 10ms, 100ms);
  require(took < 1s, "the sync after a sealed file's punches waited " +
                         std::to_string(std::chrono::duration<double>(took).count()) + " s, past their end");
  {
    auto budget = std::make_shared<DiskBudget>(count * size);
    SlotFile file(size, budget, directory.persistence());
    require(!file.records().empty(), "the slots whose punch had not started by the end lost their records");
    file.finishAdoption();
    require(file.synchronize({})->wait() && budget->usedBytes() == 0 && dataBytes(directory.slots()) == 0,
            "the next process did not free the slots the punches left");
    file.seal();
  }
  static_cast<void>(close(20, 10ms, 60s));
  auto budget = std::make_shared<DiskBudget>(count * size);
  SlotFile file(size, budget, directory.persistence());
  require(file.records().empty(), "a punch that started before the end did not land");
  file.finishAdoption();
  file.seal();
}

// The file ends where the highest slot that holds blocks does: slots freed at its end leave no
// hole there, which the volume would fill whole under a shorter payload written into it.
static void testTheFileEndsWithItsLastSlot() {
  constexpr size_t page = kHostPageBytes, size = 4 * page;
  Directory directory;
  auto budget = std::make_shared<DiskBudget>(8 * size);
  SlotFile file(size, budget, directory.persistence());
  file.finishAdoption();
  const std::vector<std::byte> whole = patterned(size, 1), small = patterned(page, 2);
  std::vector<std::byte> output(size);
  std::vector<std::shared_ptr<SlotFile::Slot>> slots;
  for (int index = 0; index < 3; ++index) {
    slots.push_back(file.acquire(size));
    require(file.write(slots.back(), {whole}, {})->wait(), "a slot write failed");
  }
  require(file.synchronize({})->wait() && sizeOf(directory.slots()) == 3 * size,
          "three whole payloads did not make a file of three slots");
  slots.pop_back();
  slots.pop_back();
  // A synchronization completes behind the punches queued before it.
  require(file.synchronize({})->wait() && sizeOf(directory.slots()) == size && dataBytes(directory.slots()) == size,
          "the file did not end with the last slot that holds blocks");
  // The slots come back with a page each, the lower one first.
  for (int index = 1; index < 3; ++index) {
    slots.push_back(file.acquire(page));
    require(file.write(slots.back(), {small}, {})->wait() && file.synchronize({})->wait() &&
                sizeOf(directory.slots()) == index * size + page &&
                dataBytes(directory.slots()) == budget->usedBytes(),
            "a shorter payload in a slot freed at the file's end kept more than its pages");
  }
  require(file.read(slots.front(), {output}, {})->wait() && output == whole, "the slot below lost its payload");
  file.seal();
}

// On a volume that returns no blocks a slot keeps whatever was stored in it, so it counts whole:
// the quota bounds the file as it bounds the slots. A punch that fails later counts the slots
// after it whole too.
static void testVolumeWithoutHolesCountsWholeSlots() {
  constexpr size_t page = kHostPageBytes, size = 4 * page;
  const std::vector<std::byte> payload = patterned(page, 3);
  std::vector<std::byte> output(page);
  {
    Directory directory;
    refusingPunches = true;
    auto budget = std::make_shared<DiskBudget>(4 * size);
    SlotFile file(size, budget, directory.persistence());
    file.finishAdoption();
    require(file.quotaBytesFor(page) == size, "a slot on a volume without holes did not count whole");
    std::vector<std::shared_ptr<SlotFile::Slot>> slots;
    for (int round = 0; round < 3; ++round) {
      for (int index = 0; index < 4; ++index) {
        slots.push_back(file.acquire(page));
        require(slots.back() && file.write(slots.back(), {payload}, {})->wait(), "a slot write failed");
      }
      require(budget->usedBytes() == 4 * size && !file.acquire(page) && sizeOf(directory.slots()) <= 4 * size,
              "the quota did not bound a file whose volume keeps whole slots");
      slots.clear();
    }
    // The freed slots keep their blocks, which the budget goes on counting.
    require(!file.read(file.acquire(page), {output}, {})->wait() && budget->fileBytes() == 4 * size,
            "slots a volume keeps the blocks of stopped counting on disk");
    refusingPunches = false;
    file.seal();
  }
  auto budget = std::make_shared<DiskBudget>(4 * size);
  SlotFile file(size, budget);
  auto first = file.acquire(page), second = file.acquire(page);
  require(first && second && budget->usedBytes() == 2 * page && file.write(first, {payload}, {})->wait(),
          "slots on a volume that returns blocks did not count their pages");
  refusingPunches = true;
  first.reset();
  // A read completes behind the punch queued before it.
  require(!file.read(second, {output}, {})->wait() && file.quotaBytesFor(page) == size,
          "a file whose punch failed went on counting pages");
  auto third = file.acquire(page);
  require(third && budget->usedBytes() == page + size && budget->fileBytes() == page,
          "a slot acquired after a punch failed did not count whole, or the kept blocks stopped counting");
  refusingPunches = false;
}

// A punch that fails leaves its slot's blocks in the file, which goes on counting them, and what
// is written there next counts with them, the larger of the two: a larger payload stays whole
// when the file ends below it and when the file grows again, a smaller one leaves the blocks
// under it counted, and the punch that succeeds returns all of them.
static void testAFailedPunchLeavesItsBlocksCounted() {
  constexpr size_t page = kHostPageBytes, size = 4 * page;
  const std::vector<std::byte> small = patterned(page, 1), whole = patterned(size, 2), other = patterned(size, 3);
  std::vector<std::byte> output(size), piece(page);
  {
    // A page in the lower slot, whose punch fails, then a whole payload there.
    Directory directory;
    auto budget = std::make_shared<DiskBudget>(4 * size);
    SlotFile file(size, budget, directory.persistence());
    file.finishAdoption();
    auto lower = file.acquire(page), upper = file.acquire(size);
    require(file.write(lower, {small}, {})->wait() && file.write(upper, {whole}, {})->wait(), "a slot write failed");
    refusingPunches = true;
    lower.reset();
    // A synchronization completes behind the punch queued before it.
    const bool refused = file.synchronize({})->wait();
    refusingPunches = false;
    require(refused && budget->fileBytes() == page + size, "a slot whose punch failed stopped counting on disk");
    lower = file.acquire(size);
    require(lower && file.write(lower, {other}, {})->wait() && budget->fileBytes() == 2 * size &&
                dataBytes(directory.slots()) == 2 * size,
            "a payload over what a failed punch left did not count what it holds");
    // The slot above goes, and the file ends with the whole payload below it.
    upper.reset();
    require(file.synchronize({})->wait() && sizeOf(directory.slots()) == size && budget->fileBytes() == size &&
                file.read(lower, {output}, {})->wait() && output == other,
            "the file ended short of a payload written over what a failed punch left");
    // A write past the file's end returns the hole before it, and no more.
    upper = file.acquire(size);
    require(upper && file.write(upper, {whole}, {})->wait() && file.read(lower, {output}, {})->wait() &&
                output == other,
            "a write past the file's end returned blocks of a payload written over what a failed punch left");
    file.seal();
  }
  // A whole payload in the lower slot, whose punch fails once a page is on its way there: the
  // page's slot was acquired while the volume returned blocks, so it takes a page of the quota,
  // and the file goes on counting the whole payload's blocks, which it holds.
  Directory directory;
  auto budget = std::make_shared<DiskBudget>(4 * size);
  SlotFile file(size, budget, directory.persistence());
  file.finishAdoption();
  auto lower = file.acquire(size), upper = file.acquire(page);
  require(file.write(lower, {whole}, {})->wait() && file.write(upper, {small}, {})->wait(), "a slot write failed");
  // Park the worker in a completion, so the punch runs once the page's write is queued behind it.
  std::promise<void> reached, release;
  auto released = release.get_future().share();
  auto parked = file.synchronize([&] { reached.set_value(); released.wait(); });
  reached.get_future().wait();
  lower.reset();
  lower = file.acquire(page);
  auto written = file.write(lower, {small}, {});
  refusingPunches = true;
  release.set_value();
  const bool landed = written->wait();
  refusingPunches = false;
  require(parked->wait() && landed && budget->usedBytes() == 2 * page && budget->fileBytes() == size + page &&
              dataBytes(directory.slots()) == size + page && file.read(lower, {piece}, {})->wait() && piece == small,
          "a smaller payload over what a failed punch left did not read back, or the blocks under it stopped counting");
  // The punch that succeeds returns the page and what the failed one left under it.
  lower.reset();
  require(file.synchronize({})->wait() && budget->fileBytes() == page && dataBytes(directory.slots()) == page &&
              file.read(upper, {piece}, {})->wait() && piece == small,
          "a punch after one that failed left blocks counted or on the volume");
  file.seal();
}

// A write past the file's end whose hole's punch fails leaves the hole's blocks in the file, which
// counts each slot's range the hole lies in whole until a punch of that slot returns it.
static void testAFailedPunchOfAHoleLeavesItsBlocksCounted() {
  constexpr size_t page = kHostPageBytes, size = 4 * page;
  const std::vector<std::byte> whole = patterned(size, 1), small = patterned(page, 2);
  auto budget = std::make_shared<DiskBudget>(4 * size);
  SlotFile file(size, budget);
  // A page in the lowest slot; the next one's range is the hole before a whole payload above it.
  auto lowest = file.acquire(page), middle = file.acquire(page), upper = file.acquire(size);
  require(file.write(lowest, {small}, {})->wait(), "a slot write failed");
  refusingPunches = true;
  const bool landed = file.write(upper, {whole}, {})->wait();
  refusingPunches = false;
  require(landed && budget->fileBytes() == 3 * size,
          "the hole a failed punch left before a write past the file's end was not counted");
  // A page written in the middle slot adds nothing; its punch returns the hole's blocks with it.
  require(file.write(middle, {small}, {})->wait() && budget->fileBytes() == 3 * size,
          "a payload over a hole a failed punch left counted again");
  middle.reset();
  std::vector<std::byte> output(page);
  require(file.read(lowest, {output}, {})->wait() && output == small && budget->fileBytes() == 2 * size,
          "a punch of a slot a hole a failed punch left lay in did not return it");
}

// A file whose earlier process kept every slot whole on the volume, as one that returned no hole
// around a shorter payload left it: its records and payloads are what this process writes, so the
// next one takes them back as they are, counts each by its payload's pages, and returns the rest.
static void testAdoptionReturnsTheHolesAnEarlierProcessKept() {
  constexpr size_t page = kHostPageBytes, size = 4 * page;
  Directory directory;
  // Slot by slot: the payloads, of which the fourth is not taken back.
  const std::vector<std::vector<std::byte>> payloads{patterned(page - 3, 1), patterned(size, 2), patterned(2 * page, 3),
                                                     patterned(page, 4), patterned(page + 1, 5)};
  {
    SlotFile file(size, std::make_shared<DiskBudget>(8 * size), directory.persistence());
    file.finishAdoption();
    std::vector<std::shared_ptr<SlotFile::Slot>> kept;
    for (uint64_t index = 0; index < payloads.size(); ++index) {
      kept.push_back(file.acquire(payloads[index].size()));
      require(file.write(kept.back(), {payloads[index]}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(index));
    }
    require(file.synchronize({})->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  // That process's volume filled every slot to its end: zeros past each
  // payload's pages, which no record covers.
  {
    const int descriptor = ::open(directory.slots().c_str(), O_WRONLY);
    require(descriptor >= 0, "slot file could not be opened");
    const std::vector<std::byte> zeros(size);
    for (uint64_t index = 0; index < payloads.size(); ++index) {
      const uint64_t stored = SlotFile::slotBytesFor(payloads[index].size());
      require(stored == size || ::pwrite(descriptor, zeros.data(), size - stored,
                                         static_cast<off_t>(index * size + stored)) ==
                                    static_cast<ssize_t>(size - stored),
              "a slot could not be filled");
    }
    require(::fsync(descriptor) == 0, "slot file did not synchronize");
    ::close(descriptor);
  }
  require(dataBytes(directory.slots()) == payloads.size() * size,
          "the earlier process's file does not hold whole slots");
  auto budget = std::make_shared<DiskBudget>(8 * size);
  SlotFile file(size, budget, directory.persistence());
  const std::vector<SlotRecord> records = file.records();
  require(records.size() == payloads.size(), "the earlier process's records did not come back");
  std::vector<std::shared_ptr<SlotFile::Slot>> adopted;
  for (const SlotRecord &record : records)
    if (record.index != 3)
      adopted.push_back(file.adopt(record));
  file.finishAdoption();
  // One page, four, two and two.
  require(budget->usedBytes() == 9 * page && budget->fileBytes() == 9 * page &&
              adopted[0]->bytes() == page && adopted[1]->bytes() == size && adopted[3]->bytes() == 2 * page,
          "adopted slots did not count their payloads' pages");
  require(file.synchronize({})->wait() && sizeOf(directory.slots()) == 4 * size + 2 * page &&
              dataBytes(directory.slots()) <= budget->usedBytes(),
          "adoption left the holes an earlier process kept on the volume");
  for (size_t index = 0; index < adopted.size(); ++index) {
    const std::vector<std::byte> &payload = payloads[index < 3 ? index : index + 1];
    std::vector<std::byte> output(payload.size());
    require(file.read(adopted[index], {output}, {})->wait() && output == payload,
            "an adopted payload did not read back after its holes went");
  }
  // The slot not taken back is free, for a payload of any size.
  auto fresh = file.acquire(size);
  std::vector<std::byte> output(size);
  require(fresh && file.write(fresh, {payloads[1]}, {})->wait() && file.read(fresh, {output}, {})->wait() &&
              output == payloads[1] && budget->usedBytes() == 13 * page,
          "the slot adoption freed did not take a whole payload");
  file.seal();
}

// The limit bounds live slots below the quota; a limit below a slot takes no write at all.
static void testTheLimitBoundsLiveSlots() {
  constexpr size_t size = kHostPageBytes;
  auto budget = std::make_shared<DiskBudget>(4 * size);
  SlotFile file(size, budget);
  budget->setLimitBytes(8 * size);
  require(budget->limitBytes() == 4 * size, "the limit passed the quota");
  budget->setLimitBytes(2 * size);
  auto first = file.acquire(size), second = file.acquire(size);
  require(first && second && !file.acquire(size), "the limit did not bound live slots");
  budget->setLimitBytes(size - 1);
  require(!file.takesWrite(), "a file took a write under a limit that holds no slot");
  budget->setLimitBytes(size);
  require(file.takesWrite(), "a file took no write under a limit that holds a slot");
  first.reset();
  require(!file.acquire(size), "a slot was granted while more than the limit was live");
  second.reset();
  first = file.acquire(size);
  require(first != nullptr, "the limit granted nothing once enough was freed");
  const std::vector<std::byte> payload(size, std::byte{3});
  require(file.write(first, {payload}, {})->wait() && file.allocatedBytes() >= size,
          "a written file did not measure its blocks");
}

// Writes draw their host pages from the write budget; overdrawn, it holds back every cache write
// until it refills.
static void testWritesDrawOnTheWriteBudget() {
  constexpr size_t size = kHostPageBytes;
  constexpr double kDay = 86'400'000.0;
  double now = 0.0;
  auto budget = std::make_shared<DiskBudget>(16 * size, [&now] { return now; });
  SlotFile file(2 * size, budget);
  require(file.takesWrite() && !budget->admitsAgainAt() && !budget->writeBudgetBytes(),
          "a budget without a write budget held a write back");
  // Four pages a day, one at once.
  budget->setWriteBudget(4 * size);
  require(budget->writeBudgetBytes() == static_cast<int64_t>(size) && file.takesWrite(),
          "a new write budget did not start full");
  const std::vector<std::byte> half(size / 2, std::byte{1});
  std::vector<std::shared_ptr<SlotFile::Slot>> slots;
  const auto write = [&] {
    slots.push_back(file.acquire(size));
    require(file.write(slots.back(), {half}, {})->wait(), "a slot write failed");
  };
  write();
  require(!budget->writeBudgetBytes() && file.takesWrite(),
          "half a page's payload did not take its page");
  write();
  // Overdrawn by a page, it reopens once it holds an eighth of its burst again: 9/32 of a day.
  const auto again = budget->admitsAgainAt();
  require(!file.takesWrite() && again && std::abs(*again - 9 * kDay / 32) < 1.0 &&
              budget->writeBudgetBytes() == -static_cast<int64_t>(size + size / 8),
          "an overdrawn budget took a write, or did not say until when");
  now = 9 * kDay / 32 + 1.0;
  require(file.takesWrite() && !budget->admitsAgainAt(), "the budget did not refill at its rate");
  now = 10 * kDay;
  require(budget->writeBudgetBytes() == static_cast<int64_t>(size),
          "the budget refilled past a quarter of a day's");
}

// A spent budget is a read-only spell: back at a balance of zero it takes no write, one write at a time, but stays
// closed until it holds an eighth of its burst, and then takes writes until it is overdrawn again.
static void testASpentBudgetStaysClosedUntilItHasRefilled() {
  constexpr size_t size = kHostPageBytes;
  constexpr double kDay = 86'400'000.0;
  double now = 0.0;
  auto budget = std::make_shared<DiskBudget>(1024 * size, [&now] { return now; });
  SlotFile file(size, budget);
  // 256 pages a day, 64 at once; it reopens at 8.
  budget->setWriteBudget(256 * size);
  const std::vector<std::byte> page(size, std::byte{2});
  std::vector<std::shared_ptr<SlotFile::Slot>> slots;
  const auto writes = [&] {
    uint32_t count = 0;
    for (; file.takesWrite(); ++count) {
      slots.push_back(file.acquire(size));
      require(file.write(slots.back(), {page}, {})->wait(), "a slot write failed");
    }
    slots.clear();
    return count;
  };
  require(writes() == 65, "a full budget did not take its burst and one write");
  // A page's refill brings the balance back to zero: the old gate took one write there.
  now += kDay / 256 + 1.0;
  require(budget->writeBudgetBytes() < -7 * static_cast<int64_t>(size) && !writes(),
          "a spent budget took a write at a balance of zero");
  now += 8 * kDay / 256 - 2.0;
  require(!writes(), "a spent budget took a write short of its reopen level");
  now += 2.0;
  const uint32_t reopened = writes();
  require(reopened == 9, "a refilled budget did not take what it reopened with and one write: " + std::to_string(reopened));
  now += kDay / 256 + 1.0;
  require(!writes(), "a budget overdrawn again took a write before it refilled");
}

// Over days of a writer that writes whenever it may, the cache never writes more than the burst, the refill and one
// write, and each spell reopens with at least an eighth of the burst.
static void testTheCapHoldsAcrossSpells() {
  constexpr size_t size = kHostPageBytes;
  constexpr double kDay = 86'400'000.0;
  double now = 0.0;
  auto budget = std::make_shared<DiskBudget>(1024 * size, [&now] { return now; });
  SlotFile file(size, budget);
  budget->setWriteBudget(256 * size);
  const std::vector<std::byte> page(size, std::byte{3});
  uint64_t written = 0;
  uint32_t spells = 0, spellWrites = 0, fewest = UINT32_MAX;
  bool open = true;
  for (; now < 3 * kDay; now += kDay / 2048) {
    const bool takes = file.takesWrite();
    if (takes && !open) {
      ++spells;
      spellWrites = 0;
    }
    if (!takes && open && spells)
      fewest = std::min(fewest, spellWrites);
    open = takes;
    while (file.takesWrite()) {
      require(file.write(file.acquire(size), {page}, {})->wait(), "a slot write failed");
      written += size;
      ++spellWrites;
    }
    const double cap = 64.0 * size + 256.0 * size * now / kDay + size;
    require(static_cast<double>(written) <= cap, "the cache wrote past its write budget");
  }
  require(spells >= 20 && fewest >= 8, "the budget did not reopen in spells of an eighth of its burst: " +
                                           std::to_string(spells) + " spells, fewest writes " + std::to_string(fewest));
}

// The write rate counts what every write took, with a write budget or without, over the last hour
// and the last day of the budget's clock.
static void testWritesCountOverTheLastHourAndDay() {
  constexpr size_t size = kHostPageBytes;
  constexpr double kMinute = 60'000.0, kHour = 60 * kMinute, kDay = 24 * kHour;
  // A clock that has run for days, as the awake clock has when an engine starts.
  double now = 3 * kDay + 17 * kMinute;
  auto budget = std::make_shared<DiskBudget>(64 * size, [&now] { return now; });
  SlotFile file(size, budget);
  const std::vector<std::byte> half(size / 2, std::byte{1});
  const auto rate = [&] { return budget->writeRate(); };
  const auto write = [&] { require(file.write(file.acquire(half.size()), {half}, {})->wait(), "a slot write failed"); };
  require(!rate().hourBytes && !rate().dayBytes, "a tier that wrote nothing had a write rate");
  write();
  require(rate().hourBytes == size && rate().dayBytes == size,
          "half a page's payload did not count as the page its write stores");
  now += 30 * kMinute;
  write();
  write();
  require(rate().hourBytes == 3 * size && rate().dayBytes == 3 * size, "the last hour lost a write");
  now += 45 * kMinute;
  require(rate().hourBytes == 2 * size && rate().dayBytes == 3 * size,
          "a write 75 minutes old still counted in the last hour, or left the last day");
  now += 30 * kMinute;
  require(!rate().hourBytes && rate().dayBytes == 3 * size, "an idle hour had a write rate");
  // A day and a minute after the first write, while the day still holds the others.
  now += kDay - 105 * kMinute + kMinute;
  require(rate().dayBytes == 2 * size, "a write more than a day old still counted in the last day");
  write();
  require(rate().hourBytes == size && rate().dayBytes == 3 * size,
          "a write a day after the first did not count beside those the day still holds");
  now += 5 * kDay;
  require(!rate().hourBytes && !rate().dayBytes, "writes days old still counted");
  write();
  require(rate().hourBytes == size && rate().dayBytes == size,
          "a write after idle days counted those of the days before");
  budget->setWriteBudget(4 * size);
  write();
  require(rate().hourBytes == 2 * size, "a write budget changed what the write rate counts");
}

// A write that hits a full volume (ENOSPC, EDQUOT) only reports it; the file keeps taking writes.
static void testFullVolumeIsReported() {
  constexpr size_t size = kHostPageBytes;
  auto budget = std::make_shared<DiskBudget>(4 * size);
  SlotFile file(size, budget);
  const std::vector<std::byte> payload(size, std::byte{5});
  std::vector<std::byte> output(size);
  for (const int error : {ENOSPC, EDQUOT}) {
    auto slot = file.acquire(size);
    failingWrites = error;
    const bool written = file.write(slot, {payload}, {})->wait();
    failingWrites = 0;
    require(!written && budget->takeFullReport() && file.writable() && !budget->writesStopped() &&
                !file.read(slot, {output}, {})->wait(),
            "a write that found the volume full was not reported, or stopped the file");
    require(file.write(slot, {payload}, {})->wait() && file.read(slot, {output}, {})->wait() &&
                output == payload && !budget->fullReported(),
            "the file took no write after its volume was full");
  }
}

// Memory aligned for reads beside the worker (SlotFile::readAt).
class AlignedBytes final {
public:
  explicit AlignedBytes(size_t size) : size_(size) {
    void *memory = nullptr;
    require(::posix_memalign(&memory, splash::kSlotReadAlignmentBytes, size) == 0,
            "aligned memory could not be allocated");
    memory_.reset(static_cast<std::byte *>(memory));
  }
  [[nodiscard]] std::span<std::byte> span() const noexcept { return {memory_.get(), size_}; }

private:
  struct Free {
    void operator()(std::byte *memory) const noexcept { std::free(memory); }
  };
  std::unique_ptr<std::byte, Free> memory_;
  size_t size_;
};

// Every byte of a file.
static std::vector<std::byte> contentsOf(const std::filesystem::path &path) {
  std::vector<std::byte> bytes(sizeOf(path));
  const int descriptor = ::open(path.c_str(), O_RDONLY);
  require(descriptor >= 0 && ::pread(descriptor, bytes.data(), bytes.size(), 0) ==
                                 static_cast<ssize_t>(bytes.size()),
          "file could not be read");
  ::close(descriptor);
  return bytes;
}

// `value` at `offset` of `bytes`, as this host lays it out.
template <class Value> static void put(std::vector<std::byte> &bytes, size_t offset, Value value) {
  std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

// readAt reads a landed slot's bytes with one aligned pread, and nothing for unwritten, out-of-
// range or misaligned requests.
static void testReadAtReadsAlignedUnits() {
  constexpr size_t size = 4 * kHostPageBytes;
  constexpr uint64_t unit = splash::kSlotReadAlignmentBytes;
  auto budget = std::make_shared<DiskBudget>(4 * size);
  SlotFile file(size, budget), other(size, budget);
  auto slot = file.acquire(size), unwritten = file.acquire(size), foreign = other.acquire(size);
  const std::vector<std::byte> payload = patterned(size - 1000, 3);
  require(file.write(slot, {payload}, {})->wait() && other.write(foreign, {payload}, {})->wait(),
          "slot writes failed");
  const AlignedBytes buffer(size);
  const std::vector<std::pair<uint64_t, uint64_t>> ranges{
      {0, 1}, {unit - 1, 2}, {5000, 20000}, {0, payload.size()}, {payload.size(), 0}};
  for (const auto [offset, bytes] : ranges) {
    const uint64_t before = budget->readBytes();
    const auto read = file.readAt(*slot, offset, bytes, buffer.span());
    const uint64_t units = bytes ? (offset + bytes + unit - 1) / unit - offset / unit : 0;
    require(read && read->size() == bytes && std::equal(read->begin(), read->end(), payload.begin() + offset) &&
                budget->readBytes() - before == units * unit,
            "a read beside the worker did not return its bytes from the aligned units around them");
  }
  require(!file.readAt(*unwritten, 0, 1, buffer.span()), "an unwritten slot read back");
  require(!file.readAt(*slot, payload.size() - 1, 2, buffer.span()), "bytes past the payload read back");
  require(!file.readAt(*slot, 0, 1, buffer.span().subspan(1)), "a read landed in unaligned memory");
  require(!file.readAt(*slot, unit - 100, 200, buffer.span().first(unit)),
          "a read landed in memory smaller than its aligned units");
  require(!file.readAt(*foreign, 0, 1, buffer.span()), "another file's slot read back through this one");
}

// Reads beside the worker run on any thread and see a slot only once its write landed (built under
// TSan too).
static void testReadAtBesideTheWorker() {
  constexpr size_t size = 2 * kHostPageBytes;
  auto budget = std::make_shared<DiskBudget>(16 * size);
  SlotFile file(size, budget);
  const AlignedBytes buffer(size);
  const std::vector<std::byte> first = patterned(size, 1), second = patterned(size, 2);
  auto written = file.acquire(size);
  require(file.write(written, {first}, {})->wait(), "slot write failed");
  std::promise<void> reached, release;
  auto released = release.get_future().share();
  std::vector<std::byte> output(size);
  auto hold = file.read(written, {output}, [&] {
    reached.set_value();
    released.wait();
  });
  reached.get_future().wait();
  auto queued = file.acquire(size);
  auto write = file.write(queued, {second}, {});
  require(!file.readAt(*queued, 0, size, buffer.span()), "a slot read back before its write landed");
  release.set_value();
  require(hold->wait() && write->wait(), "queued operations failed");
  const auto landed = file.readAt(*queued, 0, size, buffer.span());
  require(landed && std::ranges::equal(*landed, second), "a slot did not read back once its write landed");

  std::atomic<bool> stop = false;
  std::atomic<int> wrong = 0;
  std::vector<std::thread> readers;
  for (const auto &target : {std::pair{written, &first}, std::pair{queued, &second}}) {
    readers.emplace_back([&, target] {
      const AlignedBytes mine(size);
      for (uint64_t round = 0; !stop.load(); ++round) {
        const uint64_t offset = round * 4099 % (size - 512);
        const auto read = file.readAt(*target.first, offset, 512, mine.span());
        if (!read || !std::equal(read->begin(), read->end(), target.second->begin() + offset)) ++wrong;
      }
    });
  }
  for (uint32_t round = 0; round < 64; ++round) {
    const std::vector<std::byte> payload = patterned(size, round);
    auto other = file.acquire(size);
    require(other && file.write(other, {payload}, {})->wait(), "a write beside reads failed");
  }
  stop = true;
  for (std::thread &reader : readers) reader.join();
  require(!wrong.load(), "a read beside the worker's writes and punches returned the wrong bytes");
}

// Reused worker storage and the oversized fallback keep identical record bytes,
// including the zero tail after the CRC, even after the buffer held payload data.
static void testLabelsReuseStorageWithoutChangingRecords() {
  const auto payload = patterned(kHostPageBytes, 7);
  for (const uint32_t labelBytes : {8u, (1u << 20) + 1}) {
    Directory directory;
    auto persistence = directory.persistence();
    persistence.labelBytes = labelBytes;
    const auto label = patterned(labelBytes, 11);
    {
      SlotFile file(payload.size(), std::make_shared<DiskBudget>(payload.size()), persistence);
      file.finishAdoption();
      auto slot = file.acquire(payload.size());
      require(file.write(slot, {payload}, {})->wait(), "label fixture payload failed");
      file.label(slot, label);
      require(file.synchronize({})->wait(), "label fixture did not synchronize");
      file.seal();
    }
    const size_t crcOffset = 16 + labelBytes;
    std::vector<std::byte> expected((crcOffset + sizeof(uint32_t) + 63) / 64 * 64);
    put(expected, 0, uint32_t{0x53524543});
    put(expected, 4, splash::model::crc32c(payload));
    put(expected, 8, uint64_t{payload.size()});
    std::ranges::copy(label, expected.begin() + 16);
    put(expected, crcOffset, splash::model::crc32c(std::span(expected).first(crcOffset)));
    const auto records = contentsOf(directory.records());
    require(records.size() == 4096 + expected.size() &&
                std::ranges::equal(std::span(records).subspan(4096), expected),
            "buffered or oversized label changed the record format or zero padding");
    SlotFile reopened(payload.size(), std::make_shared<DiskBudget>(payload.size()), persistence);
    require(reopened.records().size() == 1 && reopened.records().front().label == label,
            "buffered or oversized label did not survive restart");
  }
}

// A one-segment file keeps version 1 records byte for byte (on-disk format).
static void testOneSegmentKeepsVersionOneRecords() {
  constexpr size_t size = kHostPageBytes;
  const std::vector<std::byte> payload = patterned(size - 100, 5);
  for (const SlotFile::Options &options : {SlotFile::Options{}, SlotFile::Options{.segments = {size - 100}}}) {
    Directory directory;
    {
      SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence("tag"), options);
      file.finishAdoption();
      auto slot = file.acquire(size);
      require(file.write(slot, {payload}, {})->wait(), "persistent write failed");
      file.label(slot, labelOf(9));
      require(file.synchronize({})->wait(), "a persistent file did not synchronize");
      file.seal();
    }
    std::vector<std::byte> expected(4096 + 64);
    std::memcpy(expected.data(), "SPLASHSF", 8);
    put(expected, 8, uint32_t{1});
    put(expected, 12, uint32_t{sizeof(uint64_t)});
    put(expected, 16, uint64_t{size});
    put(expected, 24, uint32_t{3});
    std::memcpy(expected.data() + 32, "tag", 3);
    put(expected, 28, splash::model::crc32c(std::span(expected).first(35)));
    put(expected, 4096, uint32_t{0x53524543});
    put(expected, 4100, splash::model::crc32c(payload));
    put(expected, 4104, uint64_t{payload.size()});
    put(expected, 4112, uint64_t{9});
    put(expected, 4120, splash::model::crc32c(std::span(expected).subspan(4096, 24)));
    require(contentsOf(directory.records()) == expected, "a file of one segment did not keep version 1 records");
  }
}

// A segmented file keeps a CRC-32C per segment in version 2 records; a reader expecting other
// segments starts empty.
static void testSegmentedRecords() {
  constexpr size_t size = 2 * kHostPageBytes;
  const std::vector<uint64_t> segments{8192, 4160, 4160, 4160, 4160};
  const SlotFile::Options options{.segments = segments};
  const std::vector<std::byte> payload = patterned(24832, 7);
  Directory directory;
  const auto fill = [&](const SlotFile::Options &with, size_t bytes) {
    SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence("tag"), with);
    file.finishAdoption();
    auto slot = file.acquire(size);
    require(file.write(slot, {std::span(payload).first(bytes)}, {})->wait(), "persistent write failed");
    file.label(slot, labelOf(4));
    require(file.synchronize({})->wait(), "a persistent file did not synchronize");
    file.seal();
  };
  fill(options, payload.size());
  std::vector<uint32_t> checksums;
  for (uint64_t start = 0; const uint64_t bytes : segments) {
    checksums.push_back(splash::model::crc32c(std::span(payload).subspan(start, bytes)));
    start += bytes;
  }
  std::vector<std::byte> expected(4096 + 64);
  std::memcpy(expected.data(), "SPLASHSF", 8);
  put(expected, 8, uint32_t{2});
  put(expected, 12, uint32_t{sizeof(uint64_t)});
  put(expected, 16, uint64_t{size});
  put(expected, 24, uint32_t{3 + 2 * 16});
  std::memcpy(expected.data() + 32, "tag", 3);
  for (size_t run = 0; const auto [bytes, count] : {std::pair<uint64_t, uint64_t>{8192, 1}, {4160, 4}}) {
    put(expected, 35 + 16 * run, bytes);
    put(expected, 43 + 16 * run++, count);
  }
  put(expected, 28, splash::model::crc32c(std::span(expected).first(67)));
  put(expected, 4096, uint32_t{0x53524543});
  put(expected, 4100, checksums.front());
  put(expected, 4104, uint64_t{payload.size()});
  std::memcpy(expected.data() + 4112, checksums.data() + 1, 16);
  put(expected, 4128, uint64_t{4});
  put(expected, 4136, splash::model::crc32c(std::span(expected).subspan(4096, 40)));
  require(contentsOf(directory.records()) == expected,
          "a file of several segments did not keep version 2 records naming them");
  {
    SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence("tag"), options);
    require(file.records().size() == 1 && file.records()[0].checksums == checksums &&
                file.records()[0].payloadBytes == payload.size(),
            "the next process did not find each segment's checksum");
    rejects([&] { static_cast<void>(file.adopt({0, payload.size(), {checksums.front()}, labelOf(4)})); },
            "adopted slot is not one of this file's records", "a record of other segments was adopted");
    file.finishAdoption();
    auto slot = file.acquire(size);
    rejects([&] { static_cast<void>(file.write(slot, {std::span(payload).first(100)}, {})); },
            "slot write does not match this file's slots", "a payload of other than the segments was written");
    file.seal();
  }
  for (const SlotFile::Options &other :
       {SlotFile::Options{.segments = {8192, 4160, 4160, 8320}}, SlotFile::Options{}}) {
    fill(options, payload.size());
    SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence("tag"), other);
    require(file.records().empty() && sizeOf(directory.slots()) == 0,
            "a file opened for other segments took slots of these back");
  }
  fill({}, payload.size());
  SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence("tag"), options);
  require(file.records().empty(), "a file opened for several segments took slots of one back");
  for (const std::vector<uint64_t> &bad : {std::vector<uint64_t>{size, 1}, std::vector<uint64_t>{8192, 0, 4096}})
    rejects([&] { SlotFile(size, std::make_shared<DiskBudget>(size), {.segments = bad}); },
            "slot file segments do not fit its slots", "segments past a slot, or empty, were accepted");
}

// An adopted read checks every segment it covers; damage to one segment fails only the reads that
// cover it.
static void testAdoptedReadsCheckTheirSegments() {
  constexpr size_t size = 2 * kHostPageBytes;
  constexpr uint64_t unit = splash::kSlotReadAlignmentBytes;
  const SlotFile::Options options{.segments = {8192, 4160, 4160, 4160, 4160}};
  const std::vector<std::byte> payload = patterned(24832, 9);
  Directory directory;
  {
    SlotFile file(size, std::make_shared<DiskBudget>(4 * size), directory.persistence(), options);
    file.finishAdoption();
    std::vector<std::shared_ptr<SlotFile::Slot>> kept;
    for (uint64_t label = 0; label < 3; ++label) {
      kept.push_back(file.acquire(size));
      require(file.write(kept.back(), {payload}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(label));
    }
    require(file.synchronize({})->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  // The second slot's third segment, its second record.
  flipByte(directory.slots(), static_cast<off_t>(size + 8192 + 4160 + 10));
  auto budget = std::make_shared<DiskBudget>(4 * size);
  SlotFile file(size, budget, directory.persistence(), options);
  require(file.records().size() == 3, "the records of three written slots did not come back");
  auto intact = file.adopt(file.records()[0]), damaged = file.adopt(file.records()[1]),
       whole = file.adopt(file.records()[2]);
  file.finishAdoption();
  const AlignedBytes buffer(size);
  const auto reads = [&](const SlotFile::Slot &slot, uint64_t offset, uint64_t bytes) {
    const auto read = file.readAt(slot, offset, bytes, buffer.span());
    return read && std::equal(read->begin(), read->end(), payload.begin() + offset);
  };
  uint64_t before = budget->readBytes();
  require(reads(*intact, 8192 + 100, 50) && budget->readBytes() - before == 2 * unit,
          "a read of an adopted slot did not cover the segment it lies in");
  require(reads(*damaged, 0, 8192) && reads(*damaged, 8192, 4160) && reads(*damaged, 8192 + 2 * 4160, 4160) &&
              !reads(*damaged, 8192 + 4160 + 5, 1) && !reads(*damaged, 8192 + 4000, 300),
          "damage to one segment failed reads that do not cover it, or passed one that does");
  std::vector<std::byte> output(payload.size());
  require(!file.read(damaged, {output}, {})->wait() && file.read(intact, {output}, {})->wait() &&
              output == payload,
          "the worker's first read of an adopted slot did not check its whole payload");
  before = budget->readBytes();
  require(reads(*intact, 8192 + 100, 50) && budget->readBytes() - before == unit,
          "an adopted slot the worker checked was not trusted");
  require(reads(*whole, 0, payload.size()), "a read beside the worker of a whole adopted slot failed");
  before = budget->readBytes();
  require(reads(*whole, 8192 + 100, 50) && budget->readBytes() - before == unit,
          "an adopted slot a read beside the worker checked whole was not trusted");
  auto fresh = file.acquire(size);
  require(file.write(fresh, {payload}, {})->wait() && reads(*fresh, 8192 + 4160 + 5, 1),
          "a slot this process wrote was checked against a record");
}

// Commitments lock room within the active limit without taking a slot; draws never exceed what is
// committed.
static void testCommitmentsDrawWithinTheActiveLimit() {
  constexpr size_t size = kHostPageBytes;
  auto budget = std::make_shared<DiskBudget>(10 * size);
  require(budget->activeLimitBytes() == 10 * size, "the active limit was not the quota before a measure");
  budget->setActiveLimitBytes(20 * size);
  require(budget->activeLimitBytes() == 10 * size, "the active limit passed the quota");
  budget->setActiveLimitBytes(8 * size);
  budget->setLimitBytes(2 * size);
  SlotFile file(size, budget);
  require(budget->commit(4 * size, 3 * size) && !budget->commit(2 * size, 3 * size) &&
              budget->commit(size, 3 * size) && budget->committedBytes() == 5 * size,
          "a commitment passed the active limit beside what is held and committed");
  budget->uncommit(size);
  std::vector<std::shared_ptr<SlotFile::Slot>> slots{file.acquire(size), file.acquire(size)};
  require(slots[0] && slots[1] && !file.acquire(size), "cached copies passed the limit");
  for (int page = 0; page < 4; ++page) {
    slots.push_back(file.acquire(size, DiskBudget::Draw::Commitment));
    require(slots.back() && budget->committedBytes() == (3 - page) * size,
            "a committed page did not draw its slot from the commitment within the active limit");
  }
  require(!file.acquire(size, DiskBudget::Draw::Commitment) && budget->usedBytes() == 6 * size,
          "a draw took more than was committed");
  require(budget->commit(3 * size, 0), "a commitment beside nothing held was refused");
  for (int page = 0; page < 2; ++page) {
    slots.push_back(file.acquire(size, DiskBudget::Draw::Commitment));
    require(slots.back() != nullptr, "a committed page did not draw its slot within the active limit");
  }
  require(!file.acquire(size, DiskBudget::Draw::Commitment) && budget->committedBytes() == size,
          "a committed draw passed what the files hold under the active limit");
  slots.pop_back();
  require(file.acquire(size, DiskBudget::Draw::Commitment) && !budget->committedBytes(),
          "a freed slot's room did not take the committed draw");
}

// A request may start to spill while the write budget covers what Spill
// requests committed: always without one, and once it is lifted.
static void testSpillsWithinTheWriteBudget() {
  constexpr size_t size = kHostPageBytes;
  double now = 0.0;
  auto budget = std::make_shared<DiskBudget>(8 * size, [&now] { return now; });
  require(budget->admitsSpill(uint64_t{1} << 50), "a budget without a write budget refused a spill");
  // Four slots a day, one at once.
  budget->setWriteBudget(4 * size);
  require(budget->admitsSpill(size) && !budget->admitsSpill(size + 1),
          "a write budget did not cover exactly its balance of committed writes");
  SlotFile file(size, budget);
  auto slot = file.acquire(size);
  const std::vector<std::byte> payload(size, std::byte{2});
  require(file.write(slot, {payload}, {})->wait(), "slot write failed");
  require(budget->admitsSpill(0) && !budget->admitsSpill(1), "a spent write budget covered a committed write");
  // It covers half a slot once it refilled an eighth of a day's, a slot
  // and a half once its refill passes what it holds at once.
  require(!budget->admitsSpillAt(0) && std::abs(*budget->admitsSpillAt(size / 2) - 86'400'000.0 / 8) < 1.0 &&
              std::abs(*budget->admitsSpillAt(3 * size / 2) - 3 * 86'400'000.0 / 8) < 1.0,
          "the write budget did not say when it covers committed writes again");
  now = 86'400'000.0 / 8;
  require(budget->admitsSpill(size / 2) && !budget->admitsSpill(size), "the write budget did not refill");
}

// While reads a step waits for run, write chunks defer to them; without such reads, or with a read
// queued behind the write, they do not.
static void testWritesDeferToReads() {
  constexpr size_t size = 3 << 20;
  constexpr uint64_t bound = std::chrono::microseconds(SlotFile::kWriteDeferral).count();
  std::atomic<bool> reading = true;
  std::atomic<int> asked = 0;
  auto budget = std::make_shared<DiskBudget>(2 * size);
  SlotFile file(size, budget, {.deferWrites = [&] {
                                 ++asked;
                                 return reading.load();
                               }});
  auto slot = file.acquire(size);
  const std::vector<std::byte> payload = patterned(size, 11);
  require(file.write(slot, {payload}, {})->wait(), "a deferred write failed");
  const uint64_t deferred = budget->writesDeferredMicroseconds();
  // Three chunks, each held back at least its bound.
  require(deferred >= 3 * bound, "a write's chunks did not each wait for reads");
  reading = false;
  asked = 0;
  require(file.write(slot, {payload}, {})->wait() && budget->writesDeferredMicroseconds() == deferred &&
              asked.load() > 0,
          "a write waited without reads to wait for, or never asked");
  std::vector<std::byte> output(size);
  require(file.read(slot, {output}, {})->wait() && output == payload, "a deferred write did not land");

  reading = true;
  std::promise<void> reached, release;
  auto released = release.get_future().share();
  auto hold = file.read(slot, {output}, [&] {
    reached.set_value();
    released.wait();
  });
  reached.get_future().wait();
  const std::vector<std::byte> later = patterned(size, 12);
  auto write = file.write(slot, {later}, {});
  auto behind = file.read(slot, {output}, {});
  release.set_value();
  require(hold->wait() && write->wait() && behind->wait() && output == later &&
              budget->writesDeferredMicroseconds() == deferred,
          "a write held back for other reads while a read of its file waited behind it");
  require(file.write(slot, {payload}, {})->wait() && budget->writesDeferredMicroseconds() >= deferred + 3 * bound,
          "a write did not hold back again once the read behind the last one was taken");
}

// A file's writes watch the readers without owning them, so a reader task holding the last slot
// never keeps the readers alive (TSan).
static void testSlotsKeepNoReaders() {
  constexpr size_t size = kHostPageBytes;
  auto readers = std::make_shared<SsdReaders>(1);
  const std::weak_ptr<SsdReaders> watched = readers;
  auto file = std::make_unique<SlotFile>(size, std::make_shared<DiskBudget>(size),
                                         SlotFile::Options{.deferWrites = readers->criticalBusyProbe()});
  require(watched.use_count() == 1, "a slot file kept the readers its writes watch");
  std::promise<void> began, release;
  auto batch = readers->start(
      1,
      [slot = file->acquire(size), &began, released = release.get_future().share()](size_t) {
        began.set_value();
        released.wait();
      },
      1);
  began.get_future().wait();
  readers->halt(*batch);
  batch.reset();
  file.reset();
  std::thread owner([&] {
    while (!watched.expired()) std::this_thread::yield();
    release.set_value();
  });
  readers.reset();
  owner.join();
}

int main() {
  try {
    testFailedWriteStopsWriting();
    testScatteredSpans();
    testAlignedRunsMoveDirectly();
    testCancelledDirectWrite();
    testFreedSlotsReturnTheirBlocks();
    testPunchedSlotIsReusable();
    testPersistentSlotsComeBack();
    testShortPayloadEndsTheFile();
    testAdoptedSlotsCheckTheirFirstRead();
    testAFileCutShortSaysWhatItLeftBehind();
    testForeignFilesAndDamagedRecordsAreDropped();
    testAdoptionCountsPastTheQuota();
    testSlotsCountTheirPayloads();
    testTheFileEndsWithItsLastSlot();
    testSealedPunchesStopAtTheirEnd();
    testVolumeWithoutHolesCountsWholeSlots();
    testAFailedPunchLeavesItsBlocksCounted();
    testAFailedPunchOfAHoleLeavesItsBlocksCounted();
    testAdoptionReturnsTheHolesAnEarlierProcessKept();
    testTheLimitBoundsLiveSlots();
    testWritesDrawOnTheWriteBudget();
    testASpentBudgetStaysClosedUntilItHasRefilled();
    testTheCapHoldsAcrossSpells();
    testWritesCountOverTheLastHourAndDay();
    testFullVolumeIsReported();
    testReadAtReadsAlignedUnits();
    testReadAtBesideTheWorker();
    testLabelsReuseStorageWithoutChangingRecords();
    testOneSegmentKeepsVersionOneRecords();
    testSegmentedRecords();
    testAdoptedReadsCheckTheirSegments();
    testAnAdoptedSlotsFirstBytesNeedTheSegmentsRoom();
    testCommitmentsDrawWithinTheActiveLimit();
    testSpillsWithinTheWriteBudget();
    testWritesDeferToReads();
    testSlotsKeepNoReaders();
    constexpr size_t size = 4 * kHostPageBytes;
    auto budget = std::make_shared<DiskBudget>(size * 2 + 1);
    SlotFile file(size, budget);
    require(file.slotBytes() == size && budget->usedBytes() == 0,
            "file did not report its slot size or took quota");
    auto first = file.acquire(size);
    auto second = file.acquire(size);
    require(first && second && budget->usedBytes() == size * 2 && !file.acquire(size),
            "a partial slot of the quota was granted");
    std::vector<std::byte> source(size, std::byte{0xa5}), restored(size);
    auto write = file.write(first, {std::span(source).first(128), std::span(source).subspan(128)}, {});
    require(write->wait(), "slot write failed");
    require(file.read(first, {restored}, {})->wait() && restored == source,
            "slot did not roundtrip across IO spans");
    require(!file.read(second, {restored}, {})->wait(), "unwritten slot was readable");
    require(write->ready(), "a write that finished did not report ready");

    // Park the worker in a completion so the queue behind it is deterministic:
    // a queued write, a cancelled read and a cancelled overwrite behind it.
    std::promise<void> reached, release;
    auto released = release.get_future().share();
    auto hold = file.read(first, {restored}, [&] { reached.set_value(); released.wait(); });
    reached.get_future().wait();
    std::vector<std::byte> later(size, std::byte{0x5a});
    write = file.write(second, {later}, {});
    std::vector<std::byte> untouched(size, std::byte{0});
    auto cancelled = file.read(second, {untouched}, {});
    cancelled->cancel();
    auto cancelledWrite = file.write(first, {later}, {});
    cancelledWrite->cancel();
    require(!write->ready() && !cancelled->ready() && !cancelledWrite->ready(),
            "an operation queued behind a parked worker reported ready");
    release.set_value();
    require(hold->wait() && write->wait() && !cancelled->wait() && !cancelledWrite->wait(),
            "queued operations misreported");
    require(hold->ready() && write->ready() && cancelled->ready() && cancelledWrite->ready(),
            "the queue drained but an operation did not report ready");
    require(untouched.front() == std::byte{0} && untouched.back() == std::byte{0},
            "cancelled queued read touched destination");
    require(file.read(second, {restored}, {})->wait() && restored == later,
            "queued write did not land in order");
    require(file.writable() && !file.read(first, {restored}, {})->wait(),
            "cancelled overwrite exposed stale data or disabled the file");
    require(file.write(first, {later}, {})->wait() &&
                file.read(first, {restored}, {})->wait() && restored == later,
            "slot did not recover after a cancelled overwrite");

    // A completion is the caller's wake-up: one that throws is not the
    // worker's to die of.
    require(file.write(second, {later}, [] { throw std::runtime_error("completion"); })->wait(),
            "write with a throwing completion failed");
    require(file.read(second, {restored}, {})->wait() && restored == later,
            "the worker did not survive a throwing completion");
    first.reset();
    second.reset();
    auto reused = file.acquire(size);
    second = file.acquire(size);
    require(reused && second && !file.acquire(size), "released quota was not reusable");
    rejects([&] { SlotFile(size, std::make_shared<DiskBudget>(size - 1)); },
            "slot file quota holds no slot", "quota below one slot was accepted");
    rejects([&] { SlotFile(size + 1, std::make_shared<DiskBudget>(4 * size)); },
            "slot size is not aligned for uncached IO", "unaligned slot size was accepted");
    std::vector<std::byte> oversized(size + 1);
    rejects([&] { static_cast<void>(file.read(reused, {oversized}, {})); },
            "slot read does not match this file's slots",
            "a read of more than a slot was accepted");
    rejects(
        [&] {
          static_cast<void>(file.write(
              reused, {std::span<const std::byte>(source), std::span<const std::byte>(oversized).first(1)},
              {}));
        },
        "slot write does not match this file's slots", "a write of more than a slot was accepted");
    {
      // Two files of different slot sizes draw on one budget.
      auto shared = std::make_shared<DiskBudget>(4 * size);
      SlotFile small(size, shared);
      SlotFile large(2 * size, shared);
      auto one = large.acquire(2 * size);
      auto two = small.acquire(size);
      require(one && two && shared->usedBytes() == 3 * size && !large.acquire(2 * size),
              "the shared budget did not bound the second file");
      std::vector<std::byte> largePayload(2 * size, std::byte{3});
      require(large.write(one, {largePayload}, {})->wait() &&
                  small.write(two, {source}, {})->wait(), "shared IO writes failed");
      require(shared->writtenBytes() == 3 * size,
              "shared IO counters did not include both slot files");
      auto three = small.acquire(size);
      require(three && !small.acquire(size) && shared->usedBytes() == 4 * size,
              "the last slot of the budget was not granted exactly once");
      one.reset();
      require(shared->usedBytes() == 2 * size && large.acquire(2 * size) && !small.acquire(size),
              "a released slot did not return its bytes to the budget");
      rejects([&] { SlotFile(8 * size, shared); }, "slot file quota holds no slot",
              "a file whose slot exceeds the shared budget was accepted");
    }
    std::cout << "Slot file tests passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
