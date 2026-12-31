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
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// Fails the slot file's pwrite, which this binary defines.
static std::atomic<int> failingWrites{0};
// The file of the last one: the only way to a temporary file, which has no name.
static std::atomic<int> writtenDescriptor{-1};

extern "C" ssize_t pwrite(int descriptor, const void *data, size_t bytes, off_t offset) {
  if (const int error = failingWrites.load()) {
    errno = error;
    return -1;
  }
  using Write = ssize_t (*)(int, const void *, size_t, off_t);
  static const auto next = reinterpret_cast<Write>(::dlsym(RTLD_NEXT, "pwrite"));
  writtenDescriptor = descriptor;
  return next(descriptor, data, bytes, offset);
}

// Refuses its punches, as HFS+ and exFAT do; this binary defines its fcntl.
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
using splash::model::applyCipher;
using splash::model::DiskBudget;
using splash::model::SlotFile;
using splash::model::SlotKey;
using splash::model::SlotNonce;
using splash::model::SlotRecord;
using splash::model::slotFileDamage;
using splash::model::SsdReaders;

// A slot is its payload rounded up to whole host pages, as uncached IO wants.
static_assert(SlotFile::slotBytesFor(1) == kHostPageBytes &&
              SlotFile::slotBytesFor(kHostPageBytes) == kHostPageBytes &&
              SlotFile::slotBytesFor(kHostPageBytes + 1) == 2 * kHostPageBytes);

using splash::test::capturedStderr;
using splash::test::dataBytes;
using splash::test::flipByte;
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
      auto complete = file.acquire();
      auto partial = file.acquire();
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
  auto slot = file.acquire();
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
  // Less than was written, across the first chunk's end into odd addresses.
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

// Each aligned as a Metal buffer is, or where `aligned` is false one byte past.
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
  auto slot = file.acquire();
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
  auto slot = file.acquire();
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

// A read cancelled on its way stops there. One may end before the cancellation reaches it, so one of several will do.
static void testCancelledReadStopsOnItsWay() {
  constexpr size_t size = 32 << 20;
  auto budget = std::make_shared<DiskBudget>(size);
  SlotFile file(size, budget);
  auto slot = file.acquire();
  std::vector<std::byte> memory;
  const auto span = placeSpans(memory, {{size, true}}).front();
  require(file.write(slot, {span}, {})->wait(), "the slot of a read to cancel could not be written");
  for (int attempt = 0; attempt < 20; ++attempt) {
    const uint64_t before = budget->readBytes();
    auto read = file.read(slot, {span}, {});
    while (budget->readBytes() == before && !read->ready())
      std::this_thread::yield();
    read->cancel();
    if (!read->wait() && budget->readBytes() - before < size)
      return;
  }
  require(false, "no cancelled read stopped before its end");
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
      slots.push_back(file.acquire());
      require(slots.back() && file.write(slots.back(), {source}, {})->wait(),
              "a slot of the quota could not be written");
    }
    return slots;
  };
  auto slots = fill(first);
  require(budget->fileBytes() == 4 * size, "written slots were not counted on disk");
  slots.clear();
  // A read of an unwritten slot completes behind the punches queued before it.
  require(!first.read(first.acquire(), {output}, {})->wait() && budget->fileBytes() == 0,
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
  require(file.write(file.acquire(), {first}, {})->wait(), "the first write failed");
  // The quota holds one slot, so this is the same one.
  auto slot = file.acquire();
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

  static constexpr SlotKey kKey{std::byte{1}, std::byte{2}};
  [[nodiscard]] std::filesystem::path slots() const { return path_ / "slots"; }
  [[nodiscard]] std::filesystem::path records() const { return path_ / "records"; }
  [[nodiscard]] SlotFile::Persistence persistence(std::string_view tag = "cache", const SlotKey &key = kKey) const {
    const auto bytes = std::as_bytes(std::span(tag));
    return {slots(), records(), key, {bytes.begin(), bytes.end()}, sizeof(uint64_t)};
  }

private:
  std::filesystem::path path_;
};

static std::vector<std::byte> labelOf(uint64_t value) {
  std::vector<std::byte> label(sizeof(value));
  std::memcpy(label.data(), &value, sizeof(value));
  return label;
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
    auto first = file.acquire(), second = file.acquire(), third = file.acquire(),
         unlabelled = file.acquire();
    require(file.write(first, {one}, {})->wait() && file.write(second, {two}, {})->wait() &&
                file.write(third, {three}, {})->wait() &&
                file.write(unlabelled, {three}, {})->wait(),
            "persistent writes failed");
    file.label(first, labelOf(1));
    file.label(second, labelOf(2));
    file.label(third, labelOf(3));
    third.reset();
    require(file.synchronize()->wait(), "a persistent file did not synchronize");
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
    auto slot = file.acquire();
    require(file.write(slot, {payload}, {})->wait() && budget->writtenBytes() == kHostPageBytes &&
                sizeOf(directory.slots()) == kHostPageBytes,
            "a short payload's write stored more than its page");
    file.label(slot, labelOf(6));
    require(file.synchronize()->wait(), "a persistent file did not synchronize");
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
      kept.push_back(file.acquire());
      require(file.write(kept.back(), {*payload}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(label));
    }
    require(file.synchronize()->wait(), "a persistent file did not synchronize");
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
  auto fresh = file.acquire();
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
      kept.push_back(file.acquire());
      require(file.write(kept.back(), {payload}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(label));
    }
    require(file.synchronize()->wait(), "a persistent file did not synchronize");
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

// A read checks the whole segment it touches.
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
    auto slot = file.acquire();
    require(file.write(slot, {payload}, {})->wait(), "persistent write failed");
    file.label(slot, labelOf(1));
    require(firstBytes(file, *slot, prefix + splash::kSlotReadAlignmentBytes),
            "the process that wrote the slot did not read its first bytes into a buffer of their size");
    require(file.synchronize()->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence());
  require(file.records().size() == 1, "the written slot's record did not come back");
  auto slot = file.adopt(file.records()[0]);
  file.finishAdoption();
  require(!firstBytes(file, *slot, prefix + splash::kSlotReadAlignmentBytes) && firstBytes(file, *slot, size),
          "an adopted slot's first bytes were read without its segment's room, or not with it");
}

// A file written for another tag empties when it opens, one under another key once nothing of it is adopted; a record
// whose bytes changed goes alone.
static void testForeignFilesAndDamagedRecordsAreDropped() {
  constexpr size_t size = kHostPageBytes;
  Directory directory;
  std::vector<std::byte> payload(size, std::byte{6});
  const auto fill = [&](std::string_view tag, int slots) {
    SlotFile file(size, std::make_shared<DiskBudget>(4 * size), directory.persistence(tag));
    file.finishAdoption();
    std::vector<std::shared_ptr<SlotFile::Slot>> kept;
    for (int index = 0; index < slots; ++index) {
      kept.push_back(file.acquire());
      require(file.write(kept.back(), {payload}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(static_cast<uint64_t>(index)));
    }
    require(file.synchronize()->wait(), "a persistent file did not synchronize");
    file.seal();
  };
  fill("one", 2);
  {
    SlotFile other(size, std::make_shared<DiskBudget>(4 * size), directory.persistence("two"));
    require(other.records().empty() && sizeOf(directory.slots()) == 0,
            "a file written for another tag was taken back");
  }
  fill("one", 2);
  {
    SlotFile other(size, std::make_shared<DiskBudget>(4 * size), directory.persistence("one", {std::byte{3}}));
    require(other.records().empty(), "records under another key were taken back");
    other.finishAdoption();
    require(sizeOf(directory.slots()) == 0, "a file under another key was not emptied");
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
      kept.push_back(file.acquire());
      require(file.write(kept.back(), {payload}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(static_cast<uint64_t>(index)));
    }
    require(file.synchronize()->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  auto budget = std::make_shared<DiskBudget>(size);
  SlotFile file(size, budget, directory.persistence());
  rejects([&] { static_cast<void>(file.acquire()); },
          "a persistent slot file acquires slots only after adoption",
          "a persistent file acquired a slot before adoption finished");
  rejects([&] { static_cast<void>(file.synchronize()); },
          "a persistent slot file takes operations only after adoption",
          "a persistent file ran an operation before adoption finished");
  std::vector<std::shared_ptr<SlotFile::Slot>> adopted;
  for (const SlotRecord &record : file.records())
    adopted.push_back(file.adopt(record));
  file.finishAdoption();
  require(budget->usedBytes() == 3 * size && !file.acquire(),
          "adoption did not count past the quota, or a slot was granted beyond it");
  adopted.pop_back();
  adopted.pop_back();
  require(budget->usedBytes() == size && !file.acquire(), "a full quota granted a slot");
  adopted.pop_back();
  require(file.acquire() != nullptr, "the quota did not return once adoption gave it up");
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

// Slots whose punch had not started keep their records, which the next process frees.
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
      held.push_back(file.acquire());
      require(file.write(held.back(), {payload}, {})->wait(), "a slot write failed");
      file.label(held.back(), labelOf(index));
    }
    require(file.synchronize()->wait(), "the slots did not reach the drive");
    punchMilliseconds = static_cast<int>(punch.count());
    const AwakeClock::time_point start = AwakeClock::now();
    held.clear();
    file.seal(start + end);
    require(file.synchronize()->wait(), "the sync after the punches failed");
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
    require(file.synchronize()->wait() && budget->usedBytes() == 0 && dataBytes(directory.slots()) == 0,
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
// hole there, which the volume would fill whole under a write into it.
static void testTheFileEndsWithItsLastSlot() {
  constexpr size_t size = 4 * kHostPageBytes;
  Directory directory;
  auto budget = std::make_shared<DiskBudget>(8 * size);
  SlotFile file(size, budget, directory.persistence());
  file.finishAdoption();
  const std::vector<std::byte> payload = patterned(size, 1);
  std::vector<std::byte> output(size);
  std::vector<std::shared_ptr<SlotFile::Slot>> slots;
  for (int index = 0; index < 3; ++index) {
    slots.push_back(file.acquire());
    require(file.write(slots.back(), {payload}, {})->wait(), "a slot write failed");
  }
  require(file.synchronize()->wait() && sizeOf(directory.slots()) == 3 * size,
          "three payloads did not make a file of three slots");
  slots.pop_back();
  slots.pop_back();
  // A synchronization completes behind the punches queued before it.
  require(file.synchronize()->wait() && sizeOf(directory.slots()) == size && dataBytes(directory.slots()) == size,
          "the file did not end with the last slot that holds blocks");
  // The slots come back, the lower one first.
  for (int index = 1; index < 3; ++index) {
    slots.push_back(file.acquire());
    require(file.write(slots.back(), {payload}, {})->wait() && file.synchronize()->wait() &&
                sizeOf(directory.slots()) == (index + 1) * size &&
                dataBytes(directory.slots()) == budget->usedBytes(),
            "a payload in a slot freed at the file's end kept more than its slot");
  }
  require(file.read(slots.front(), {output}, {})->wait() && output == payload, "the slot below lost its payload");
  file.seal();
}

// As on a volume without holes: once with what is written there next, until a punch returns them.
static void testAFailedPunchLeavesItsBlocksCounted() {
  constexpr size_t size = 4 * kHostPageBytes;
  const std::vector<std::byte> payload = patterned(size, 1), other = patterned(size, 2);
  std::vector<std::byte> output(size);
  Directory directory;
  auto budget = std::make_shared<DiskBudget>(2 * size);
  SlotFile file(size, budget, directory.persistence());
  file.finishAdoption();
  auto lower = file.acquire(), upper = file.acquire();
  require(file.write(lower, {payload}, {})->wait() && file.write(upper, {payload}, {})->wait(), "a slot write failed");
  refusingPunches = true;
  lower.reset();
  // A synchronization completes behind the punch queued before it.
  const bool refused = file.synchronize()->wait();
  refusingPunches = false;
  require(refused && budget->usedBytes() == size && budget->fileBytes() == 2 * size,
          "a slot whose punch failed stopped counting on disk, or kept its quota");
  lower = file.acquire();
  require(lower && file.write(lower, {other}, {})->wait() && budget->fileBytes() == 2 * size &&
              dataBytes(directory.slots()) == 2 * size,
          "a payload over what a failed punch left counted again");
  // The slot above goes, and the file ends with the payload below it.
  upper.reset();
  require(file.synchronize()->wait() && sizeOf(directory.slots()) == size && budget->fileBytes() == size &&
              file.read(lower, {output}, {})->wait() && output == other,
          "the file ended short of a payload written over what a failed punch left");
  lower.reset();
  require(file.synchronize()->wait() && !budget->fileBytes() && !dataBytes(directory.slots()),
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
  auto lowest = file.acquire(), middle = file.acquire(), upper = file.acquire();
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

// The slot not taken back goes to the volume, and is free.
static void testAdoptionReturnsTheSlotsItLeavesBehind() {
  constexpr size_t size = 4 * kHostPageBytes;
  Directory directory;
  std::vector<std::vector<std::byte>> payloads;
  {
    SlotFile file(size, std::make_shared<DiskBudget>(8 * size), directory.persistence());
    file.finishAdoption();
    std::vector<std::shared_ptr<SlotFile::Slot>> kept;
    for (uint32_t index = 0; index < 4; ++index) {
      payloads.push_back(patterned(size, index + 1));
      kept.push_back(file.acquire());
      require(file.write(kept.back(), {payloads.back()}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(index));
    }
    require(file.synchronize()->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  auto budget = std::make_shared<DiskBudget>(8 * size);
  SlotFile file(size, budget, directory.persistence());
  std::map<uint32_t, std::shared_ptr<SlotFile::Slot>> adopted;
  for (const SlotRecord &record : file.records())
    if (record.index != 2)
      adopted[record.index] = file.adopt(record);
  file.finishAdoption();
  require(file.synchronize()->wait() && adopted.size() == 3 && budget->usedBytes() == 3 * size &&
              budget->fileBytes() == 3 * size && sizeOf(directory.slots()) == 4 * size &&
              dataBytes(directory.slots()) == 3 * size,
          "adoption kept the slot it left behind on the volume, or counted other than the slots it took back");
  std::vector<std::byte> output(size);
  for (const auto &[index, slot] : adopted)
    require(file.read(slot, {output}, {})->wait() && output == payloads[index],
            "an adopted payload did not read back after the slot beside it went");
  auto fresh = file.acquire();
  require(fresh && file.write(fresh, {payloads[2]}, {})->wait() && file.read(fresh, {output}, {})->wait() &&
              output == payloads[2] && budget->usedBytes() == 4 * size && sizeOf(directory.slots()) == 4 * size,
          "the slot adoption freed did not take a payload");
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
  auto first = file.acquire(), second = file.acquire();
  require(first && second && !file.acquire(), "the limit did not bound live slots");
  budget->setLimitBytes(size - 1);
  require(!file.takesWrite(), "a file took a write under a limit that holds no slot");
  require(file.stagingState(size, true, false).floorBytes == size, "a short limit gave the staging back");
  budget->setLimitBytes(size);
  require(file.takesWrite(), "a file took no write under a limit that holds a slot");
  first.reset();
  require(!file.acquire(), "a slot was granted while more than the limit was live");
  second.reset();
  first = file.acquire();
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
  require(file.takesWrite() && !budget->writeBudgetBytes(),
          "a budget without a write budget held a write back");
  // Four pages a day, one at once.
  budget->setWriteBudget(4 * size);
  require(budget->writeBudgetBytes() == static_cast<int64_t>(size) && file.takesWrite(),
          "a new write budget did not start full");
  const std::vector<std::byte> half(size / 2, std::byte{1});
  std::vector<std::shared_ptr<SlotFile::Slot>> slots;
  const auto write = [&] {
    slots.push_back(file.acquire());
    require(file.write(slots.back(), {half}, {})->wait(), "a slot write failed");
  };
  write();
  require(!budget->writeBudgetBytes() && file.takesWrite(),
          "half a page's payload did not take its page");
  write();
  // Overdrawn by a page, it reopens once it holds an eighth of its burst again: 9/32 of a day.
  require(!file.takesWrite() && budget->writeBudgetBytes() == -static_cast<int64_t>(size + size / 8),
          "an overdrawn budget took a write, or did not say what it lacks");
  now = 9 * kDay / 32 - 1.0;
  require(!file.takesWrite(), "the budget refilled faster than its rate");
  now = 9 * kDay / 32 + 1.0;
  require(file.takesWrite(), "the budget did not refill at its rate");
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
      slots.push_back(file.acquire());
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
      require(file.write(file.acquire(), {page}, {})->wait(), "a slot write failed");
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
  const auto write = [&] { require(file.write(file.acquire(), {half}, {})->wait(), "a slot write failed"); };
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
    auto slot = file.acquire();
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
  auto slot = file.acquire(), unwritten = file.acquire(), foreign = other.acquire();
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
  auto written = file.acquire();
  require(file.write(written, {first}, {})->wait(), "slot write failed");
  std::promise<void> reached, release;
  auto released = release.get_future().share();
  std::vector<std::byte> output(size);
  auto hold = file.read(written, {output}, [&] {
    reached.set_value();
    released.wait();
  });
  reached.get_future().wait();
  auto queued = file.acquire();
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
    auto other = file.acquire();
    require(other && file.write(other, {payload}, {})->wait(), "a write beside reads failed");
  }
  stop = true;
  for (std::thread &reader : readers) reader.join();
  require(!wrong.load(), "a read beside the worker's writes and punches returned the wrong bytes");
}

// The records file, its one record deciphered past its nonce.
static std::vector<std::byte> decipheredRecords(const Directory &directory) {
  std::vector<std::byte> file = contentsOf(directory.records());
  SlotNonce nonce;
  std::memcpy(nonce.data(), file.data() + 4096, nonce.size());
  const auto rest = std::span(file).subspan(4096 + nonce.size());
  require(applyCipher(Directory::kKey, nonce, 0, rest, rest.data()), "a record could not be deciphered");
  return file;
}

// The records file is `file`, a header, and slot 0's record. The two nonces, which are random, are taken as found; the
// slot's deciphers its payload.
static void requireRecord(const Directory &directory, std::vector<std::byte> file, std::span<const std::byte> payload,
                          const std::vector<uint32_t> &checksums, uint64_t label) {
  const std::vector<std::byte> found = decipheredRecords(directory);
  const size_t sums = checksums.size() * sizeof(uint32_t);
  file.resize(4096 + (48 + sums + 63) / 64 * 64);
  std::copy_n(found.begin() + 4096, 12, file.begin() + 4096);
  put(file, 4108, uint32_t{0x53524543});
  std::copy_n(found.begin() + 4112, 12, file.begin() + 4112);
  put(file, 4124, uint64_t{payload.size()});
  std::memcpy(file.data() + 4132, checksums.data(), sums);
  put(file, 4132 + sums, label);
  put(file, 4140 + sums, splash::model::crc32c(std::span(file).subspan(4108, 32 + sums)));
  require(found == file, "a records file is not laid out as its version says");
  SlotNonce nonce;
  std::memcpy(nonce.data(), found.data() + 4112, nonce.size());
  std::vector<std::byte> slot = contentsOf(directory.slots());
  require(applyCipher(Directory::kKey, nonce, 0, slot, slot.data()) &&
              std::ranges::equal(payload, std::span(slot).first(payload.size())),
          "a record's nonce does not decipher its slot");
}

// Counter mode as NIST SP 800-38A F.5.5 has it, whole or from any block on.
static void testTheCipher() {
  const auto bytesOf = [](std::string_view hex) {
    std::vector<std::byte> bytes;
    for (size_t at = 0; at < hex.size(); at += 2)
      bytes.push_back(static_cast<std::byte>(std::stoi(std::string(hex.substr(at, 2)), nullptr, 16)));
    return bytes;
  };
  SlotKey key;
  SlotNonce nonce;
  std::ranges::copy(bytesOf("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4"), key.begin());
  std::ranges::copy(bytesOf("f0f1f2f3f4f5f6f7f8f9fafb"), nonce.begin());
  std::vector<std::byte> block = bytesOf("6bc1bee22e409f96e93d7e117393172a");
  require(applyCipher(key, nonce, uint64_t{0xfcfdfeff} * 16, block, block.data()) &&
              block == bytesOf("601ec313775789a5b7a7f504bbf3d228"),
          "the cipher is not AES-256 in counter mode");
  const std::vector<std::byte> plain = patterned(3 * 4096 + 100, 1);
  std::vector<std::byte> whole(plain.size()), parts(plain.size());
  require(applyCipher(key, nonce, 0, plain, whole.data()) && whole != plain, "a payload was not enciphered");
  for (size_t at = 0; at < whole.size(); at += 4096)
    require(applyCipher(key, nonce, at, std::span(whole).subspan(at, std::min<size_t>(4096, whole.size() - at)),
                        parts.data() + at),
            "a part was not deciphered");
  require(parts == plain, "the parts of a payload do not decipher by themselves");
}

// Nothing of a payload, its padding, its label or its checksum is on the disk as it is, in a temporary file either,
// and a payload written twice is not the same twice.
static void testFilesHoldNothingPlain() {
  constexpr size_t size = 3 * kHostPageBytes;
  const std::vector<std::byte> payload = patterned(size - 100, 5);
  const uint32_t checksum = splash::model::crc32c(payload);
  const auto holds = [](const std::vector<std::byte> &file, std::span<const std::byte> bytes) {
    return !std::ranges::search(file, bytes).empty();
  };
  const auto fill = [&](SlotFile &file) {
    std::vector<std::shared_ptr<SlotFile::Slot>> kept{file.acquire(), file.acquire()};
    for (const auto &slot : kept) {
      require(file.write(slot, {payload}, {})->wait(), "a slot could not be written");
      file.label(slot, labelOf(0x1122334455667788));
    }
    return kept;
  };
  const auto requireNothingPlain = [&](const std::vector<std::byte> &slots) {
    require(slots.size() == 2 * size, "two slots do not fill their file");
    for (size_t at = 0; at + 16 <= payload.size(); at += 1024)
      require(!holds(slots, std::span(payload).subspan(at, 16)), "a payload is in its file as it is");
    require(!holds(slots, std::vector<std::byte>(16)), "a payload's padding is in its file as it is");
    require(!std::equal(slots.begin(), slots.begin() + 4096, slots.begin() + size), "two writes share a keystream");
  };
  {
    SlotFile temporary(size, std::make_shared<DiskBudget>(2 * size));
    const auto kept = fill(temporary);
    std::vector<std::byte> slots(2 * size);
    require(::pread(writtenDescriptor, slots.data(), slots.size(), 0) == static_cast<ssize_t>(slots.size()),
            "a temporary file could not be read");
    requireNothingPlain(slots);
  }
  Directory directory;
  SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence());
  file.finishAdoption();
  const auto kept = fill(file);
  require(file.synchronize()->wait(), "a persistent file did not synchronize");
  requireNothingPlain(contentsOf(directory.slots()));
  const std::vector<std::byte> records = contentsOf(directory.records());
  require(!holds(records, labelOf(0x1122334455667788)) && !holds(records, std::as_bytes(std::span(&checksum, 1))),
          "a label or a payload's checksum is in the records as it is");
}

// Each slot has a nonce of its own, so one that lies where another was fails its checksum.
static void testSwappedSlotsAreMisses() {
  constexpr size_t size = kHostPageBytes;
  Directory directory;
  const std::vector<std::byte> payload = patterned(size, 6);
  {
    SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence());
    file.finishAdoption();
    const std::vector<std::shared_ptr<SlotFile::Slot>> kept{file.acquire(), file.acquire()};
    for (const auto &slot : kept) {
      require(file.write(slot, {payload}, {})->wait(), "persistent write failed");
      file.label(slot, labelOf(1));
    }
    require(file.synchronize()->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  std::vector<std::byte> slots = contentsOf(directory.slots());
  std::ranges::rotate(slots, slots.begin() + size);
  std::ofstream(directory.slots(), std::ios::binary).write(reinterpret_cast<const char *>(slots.data()), 2 * size);
  SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence());
  require(file.records().size() == 2, "the records of two written slots did not come back");
  const std::vector<std::shared_ptr<SlotFile::Slot>> kept{file.adopt(file.records()[0]), file.adopt(file.records()[1])};
  file.finishAdoption();
  std::vector<std::byte> output(size);
  static_cast<void>(capturedStderr([&] {
    for (const auto &slot : kept)
      require(!file.read(slot, {output}, {})->wait(), "a slot read back from another's place");
  }));
}

// The record's bytes on disk, and a label written again under a nonce of its own.
static void testRecordsOfOneSegment() {
  constexpr size_t size = kHostPageBytes;
  const std::vector<std::byte> payload = patterned(size - 100, 5);
  for (const SlotFile::Options &options : {SlotFile::Options{}, SlotFile::Options{.segments = {size - 100}}}) {
    Directory directory;
    SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence("tag"), options);
    file.finishAdoption();
    auto slot = file.acquire();
    require(file.write(slot, {payload}, {})->wait(), "persistent write failed");
    std::vector<std::byte> header(4096);
    std::memcpy(header.data(), "SPLASHSF", 8);
    put(header, 8, uint32_t{3});
    put(header, 12, uint32_t{sizeof(uint64_t)});
    put(header, 16, uint64_t{size});
    put(header, 24, uint32_t{3});
    std::memcpy(header.data() + 32, "tag", 3);
    put(header, 28, splash::model::crc32c(std::span(header).first(35)));
    std::vector<std::vector<std::byte>> nonces;
    for (int written = 0; written < 2; ++written) {
      file.label(slot, labelOf(9));
      require(file.synchronize()->wait(), "a persistent file did not synchronize");
      requireRecord(directory, header, payload, {splash::model::crc32c(payload)}, 9);
      const std::vector<std::byte> records = contentsOf(directory.records());
      nonces.emplace_back(records.begin() + 4096, records.begin() + 4108);
    }
    require(nonces[0] != nonces[1], "a label written again kept its record's nonce");
  }
}

// A segmented file keeps a CRC-32C per segment; a reader expecting other segments starts empty.
static void testSegmentedRecords() {
  constexpr size_t size = 2 * kHostPageBytes;
  const std::vector<uint64_t> segments{8192, 4160, 4160, 4160, 4160};
  const SlotFile::Options options{.segments = segments};
  const std::vector<std::byte> payload = patterned(24832, 7);
  Directory directory;
  const auto fill = [&](const SlotFile::Options &with, size_t bytes) {
    SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence("tag"), with);
    file.finishAdoption();
    auto slot = file.acquire();
    require(file.write(slot, {std::span(payload).first(bytes)}, {})->wait(), "persistent write failed");
    file.label(slot, labelOf(4));
    require(file.synchronize()->wait(), "a persistent file did not synchronize");
    file.seal();
  };
  fill(options, payload.size());
  std::vector<uint32_t> checksums;
  for (uint64_t start = 0; const uint64_t bytes : segments) {
    checksums.push_back(splash::model::crc32c(std::span(payload).subspan(start, bytes)));
    start += bytes;
  }
  std::vector<std::byte> header(4096);
  std::memcpy(header.data(), "SPLASHSF", 8);
  put(header, 8, uint32_t{3});
  put(header, 12, uint32_t{sizeof(uint64_t)});
  put(header, 16, uint64_t{size});
  put(header, 24, uint32_t{3 + 2 * 16});
  std::memcpy(header.data() + 32, "tag", 3);
  for (size_t run = 0; const auto [bytes, count] : {std::pair<uint64_t, uint64_t>{8192, 1}, {4160, 4}}) {
    put(header, 35 + 16 * run, bytes);
    put(header, 43 + 16 * run++, count);
  }
  put(header, 28, splash::model::crc32c(std::span(header).first(67)));
  requireRecord(directory, header, payload, checksums, 4);
  {
    SlotFile file(size, std::make_shared<DiskBudget>(2 * size), directory.persistence("tag"), options);
    require(file.records().size() == 1 && file.records()[0].checksums == checksums &&
                file.records()[0].payloadBytes == payload.size(),
            "the next process did not find each segment's checksum");
    rejects([&] { static_cast<void>(file.adopt({0, payload.size(), {checksums.front()}, labelOf(4)})); },
            "adopted slot is not one of this file's records", "a record of other segments was adopted");
    file.finishAdoption();
    auto slot = file.acquire();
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
      kept.push_back(file.acquire());
      require(file.write(kept.back(), {payload}, {})->wait(), "persistent write failed");
      file.label(kept.back(), labelOf(label));
    }
    require(file.synchronize()->wait(), "a persistent file did not synchronize");
    file.seal();
  }
  // The second slot's third segment, its second record.
  flipByte(directory.slots(), size + 8192 + 4160 + 10);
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
  auto fresh = file.acquire();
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
  std::vector<std::shared_ptr<SlotFile::Slot>> slots{file.acquire(), file.acquire()};
  require(slots[0] && slots[1] && !file.acquire(), "cached copies passed the limit");
  for (int page = 0; page < 4; ++page) {
    slots.push_back(file.acquire(DiskBudget::Draw::Commitment));
    require(slots.back() && budget->committedBytes() == (3 - page) * size,
            "a committed page did not draw its slot from the commitment within the active limit");
  }
  require(!file.acquire(DiskBudget::Draw::Commitment) && budget->usedBytes() == 6 * size,
          "a draw took more than was committed");
  require(budget->commit(3 * size, 0), "a commitment beside nothing held was refused");
  for (int page = 0; page < 2; ++page) {
    slots.push_back(file.acquire(DiskBudget::Draw::Commitment));
    require(slots.back() != nullptr, "a committed page did not draw its slot within the active limit");
  }
  require(!file.acquire(DiskBudget::Draw::Commitment) && budget->committedBytes() == size,
          "a committed draw passed what the files hold under the active limit");
  slots.pop_back();
  require(file.acquire(DiskBudget::Draw::Commitment) && !budget->committedBytes(),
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
  auto slot = file.acquire();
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
  auto slot = file.acquire();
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
      [slot = file->acquire(), &began, released = release.get_future().share()](size_t) {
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

static uint32_t referenceCrc32c(std::span<const std::byte> bytes, uint32_t crc = 0) noexcept {
  uint32_t state = ~crc;
  for (const std::byte b : bytes) {
    state ^= static_cast<uint8_t>(b);
    for (int bit = 0; bit < 8; ++bit)
      state = (state & 1u) ? ((state >> 1) ^ 0x82F63B78u) : (state >> 1);
  }
  return ~state;
}

static void testCrc32cParallel3Way() {
  // Standard CRC-32C (Castagnoli) 9-byte ASCII check value ("123456789" -> 0xE3069283).
  const char checkStr[] = "123456789";
  const auto checkBytes = std::as_bytes(std::span<const char>(checkStr, 9));
  require(splash::model::crc32c(checkBytes) == 0xE3069283u, "crc32c failed standard 123456789 check value");
  // RFC 3720 Appendix B.4 32-zero-byte CRC-32C vector (0x8A9136AA in reflected integer form).
  const std::array<std::byte, 32> zero32{};
  require(splash::model::crc32c(zero32) == 0x8A9136AAu, "crc32c failed RFC 3720 32-zero-byte vector");

  constexpr size_t kMaxSize = 16413;
  std::vector<std::byte> buf(kMaxSize);
  uint32_t x = 0x9E3779B9u;
  for (size_t i = 0; i < kMaxSize; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    buf[i] = static_cast<std::byte>(x & 0xFFu);
  }

  // Exercise scalar tail, 3x128B (384B) stripe, 3x1024B (3072B) stripe, all 0..15 alignment offsets, and non-zero seeds.
  for (size_t alignOffset = 0; alignOffset < 16; ++alignOffset) {
    for (const size_t n : {size_t{0}, size_t{1}, size_t{7}, size_t{8}, size_t{15}, size_t{16}, size_t{127},
                           size_t{128}, size_t{383}, size_t{384}, size_t{385}, size_t{768}, size_t{1024},
                           size_t{3071}, size_t{3072}, size_t{3073}, size_t{3455}, size_t{3456}, size_t{3457},
                           size_t{4096}, size_t{9999}, size_t{16397}}) {
      const auto span = std::span<const std::byte>(buf).subspan(alignOffset, n);
      for (const uint32_t seed : {0u, 0x12345678u, 0xFFFFFFFFu}) {
        require(splash::model::crc32c(span, seed) == referenceCrc32c(span, seed),
                "3-way PMULL crc32c diverged from Castagnoli reference");
      }
    }
  }

  // Incremental composition across 3072B and 384B stripe boundaries.
  const auto full = std::span<const std::byte>(buf).first(8192);
  const uint32_t expectedFull = referenceCrc32c(full);
  for (const size_t split : {size_t{0}, size_t{1}, size_t{383}, size_t{384}, size_t{3071}, size_t{3072}, size_t{3456},
                             size_t{6144}, size_t{8192}}) {
    const uint32_t c1 = splash::model::crc32c(full.first(split));
    const uint32_t c2 = splash::model::crc32c(full.subspan(split), c1);
    require(c2 == expectedFull, "incremental crc32c composition failed across stripe boundary");
  }
}

int main() {
  try {
    testCrc32cParallel3Way();
    testFailedWriteStopsWriting();
    testScatteredSpans();
    testAlignedRunsMoveDirectly();
    testCancelledDirectWrite();
    testCancelledReadStopsOnItsWay();
    testFreedSlotsReturnTheirBlocks();
    testPunchedSlotIsReusable();
    testPersistentSlotsComeBack();
    testShortPayloadEndsTheFile();
    testAdoptedSlotsCheckTheirFirstRead();
    testAFileCutShortSaysWhatItLeftBehind();
    testForeignFilesAndDamagedRecordsAreDropped();
    testAdoptionCountsPastTheQuota();
    testTheFileEndsWithItsLastSlot();
    testSealedPunchesStopAtTheirEnd();
    testAFailedPunchLeavesItsBlocksCounted();
    testAFailedPunchOfAHoleLeavesItsBlocksCounted();
    testAdoptionReturnsTheSlotsItLeavesBehind();
    testTheLimitBoundsLiveSlots();
    testWritesDrawOnTheWriteBudget();
    testASpentBudgetStaysClosedUntilItHasRefilled();
    testTheCapHoldsAcrossSpells();
    testWritesCountOverTheLastHourAndDay();
    testFullVolumeIsReported();
    testReadAtReadsAlignedUnits();
    testReadAtBesideTheWorker();
    testTheCipher();
    testFilesHoldNothingPlain();
    testSwappedSlotsAreMisses();
    testRecordsOfOneSegment();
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
    auto first = file.acquire();
    auto second = file.acquire();
    require(first && second && budget->usedBytes() == size * 2 && !file.acquire(),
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
    auto reused = file.acquire();
    second = file.acquire();
    require(reused && second && !file.acquire(), "released quota was not reusable");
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
      auto one = large.acquire();
      auto two = small.acquire();
      require(one && two && shared->usedBytes() == 3 * size && !large.acquire(),
              "the shared budget did not bound the second file");
      std::vector<std::byte> largePayload(2 * size, std::byte{3});
      require(large.write(one, {largePayload}, {})->wait() &&
                  small.write(two, {source}, {})->wait(), "shared IO writes failed");
      require(shared->writtenBytes() == 3 * size,
              "shared IO counters did not include both slot files");
      auto three = small.acquire();
      require(three && !small.acquire() && shared->usedBytes() == 4 * size,
              "the last slot of the budget was not granted exactly once");
      one.reset();
      require(shared->usedBytes() == 2 * size && large.acquire() && !small.acquire(),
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
