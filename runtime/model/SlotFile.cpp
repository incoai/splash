#include "model/SlotFile.hpp"

#include "StderrLine.hpp"
#include "model/Crc32c.hpp"

#include <compression.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <new>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>

namespace splash::model {

struct SlotFile::Backing {
  int descriptor = -1;
  // A persistent file's path, which the log names when it is damaged.
  std::string path;
  uint64_t slotBytes = 0;
  std::shared_ptr<DiskBudget> budget;
  std::atomic<bool> failed{false};
  // Where each segment of a payload ends (Options::segments); empty when the
  // whole payload, whatever its size, is one.
  std::vector<uint64_t> segmentEnds;
  std::function<bool()> deferWrites;
  compression_algorithm codec = COMPRESSION_LZFSE;
  std::unique_ptr<std::byte, Free> packed;
  std::vector<std::byte> codecScratch;
  // A persistent file's record file, the label each record holds, the size
  // of a record and a cleared one.
  bool persistent = false;
  int records = -1;
  uint32_t labelBytes = 0;
  uint64_t recordBytes = 0;
  std::vector<std::byte> clearedRecord;
  // Guards the slots and the worker's queue.
  std::mutex mutex;
  std::condition_variable wake;
  uint32_t allocated = 0;
  std::vector<uint32_t> free;
  // Freed slots whose blocks go back before the next operation runs.
  std::vector<uint32_t> punches;
  std::deque<Work> work;
  // The reads in it, which every write ahead of them delays: while any
  // waits, a write holds back for no other reads (Options::deferWrites).
  std::atomic<uint32_t> queuedReads{0};
  bool stopping = false;
  // A persistent file between opening and finishAdoption(): the worker
  // waits, and the slots are adoption's alone.
  bool adopting = false;
  // The process is ending: freed slots keep their blocks and records, and
  // those still to punch at punchesEnd too (seal).
  bool sealed = false;
  AwakeClock::time_point punchesEnd = AwakeClock::time_point::max();
  // Until a punch fails: the volume returns the blocks of a punched range,
  // so a slot keeps only its payload's host pages (quotaBytesFor).
  std::atomic<bool> volumeReturnsBlocks{true};
  // Worker-only: how far from its start each slot's range may hold blocks of
  // the file, zero for a slot that holds none: what a slot written there
  // takes of the quota (Slot::bytes), from its write's first chunk until a
  // punch returns the range, and the most of them when a punch failed
  // between two, which leaves the earlier one's blocks under what the later
  // one stores; the whole slot where the hole before a write past the
  // file's end stayed (stored). The budget's file bytes count it, and the
  // file ends with the last slot's (released).
  std::vector<uint64_t> backed;
  // Worker-only: where what the file's slots hold ends, which is where the
  // file ends (stored, released).
  uint64_t end = 0;
  ~Backing() {
    if (descriptor >= 0) ::close(descriptor);
    if (records >= 0) ::close(records);
  }

  // A payload's segments, the one that holds its byte `offset`, and where
  // segment `index` of a payload of payloadBytes starts and ends.
  [[nodiscard]] size_t segments() const noexcept { return std::max<size_t>(1, segmentEnds.size()); }
  [[nodiscard]] size_t segmentAt(uint64_t offset) const noexcept {
    return static_cast<size_t>(std::ranges::upper_bound(segmentEnds, offset) - segmentEnds.begin());
  }
  [[nodiscard]] uint64_t segmentStart(size_t index) const noexcept {
    return index ? segmentEnds[index - 1] : 0;
  }
  [[nodiscard]] uint64_t segmentEnd(size_t index, uint64_t payloadBytes) const noexcept {
    return segmentEnds.empty() ? payloadBytes : segmentEnds[index];
  }

  // Moves a chunk whole between memory and the slot file at `offset`
  // (moveChunk), counting what moved in the budget's totals.
  bool load(std::span<std::byte> chunk, off_t offset) const noexcept;
  bool loadChunk(std::span<std::byte> chunk, off_t offset, uint32_t compressedBytes,
                 std::byte *encoded, void *scratch) const noexcept;
  bool store(std::span<const std::byte> chunk, off_t offset) const noexcept;

  // Counts the blocks slot `index`'s range holds up to `bytes`, what a slot
  // written there takes of the quota. A range that holds blocks already, an
  // earlier holder's that a failed punch left, counts what `bytes` adds.
  void back(uint32_t index, uint64_t bytes) {
    if (backed.size() <= index)
      backed.resize(index + 1);
    if (backed[index] >= bytes)
      return;
    budget->file_.fetch_add(bytes - backed[index], std::memory_order_relaxed);
    backed[index] = bytes;
  }
  // Returns the blocks of a range that holds no payload to the volume
  // (F_PUNCHHOLE); offsets and sizes of slots and of what writes store are
  // whole host pages, so whole blocks. False, reported once, on a volume
  // that returns none: the file's slots count whole from then on.
  bool returnBlocks(uint64_t offset, uint64_t bytes) noexcept;
  // On the worker, after a write stored `bytes` at `offset`: a write past
  // where the file's writes ended returns the hole before it, which the
  // volume allocates with the write. A hole whose punch failed stays, and
  // each slot's range it lies in counts whole, as a slot's own does. The
  // write counted its slot's range (back) before its first chunk, so none
  // of these grows `backed`.
  void stored(uint64_t offset, uint64_t bytes) noexcept {
    if (offset > end && !returnBlocks(end, offset - end))
      for (uint64_t index = end / slotBytes; index < offset / slotBytes; ++index)
        back(static_cast<uint32_t>(index), slotBytes);
    end = std::max(end, offset + bytes);
  }
  // On the worker, after a punch returned the blocks of slot `index`: when
  // it was the last slot that held any, the file ends with the one below
  // that does. A hole left at the file's end is not kept one: the volume
  // allocates all of it under a write into it (a 464 KiB payload in a slot
  // freed there after one of 1.59 MiB kept the whole slot), where a write
  // past the file's end has only the hole before it allocated, which
  // stored() returns.
  void released(uint32_t index) noexcept {
    const uint64_t start = uint64_t{index} * slotBytes;
    if (end <= start || end > start + slotBytes)
      return;
    uint32_t above = index;
    while (above && !backed[above - 1])
      --above;
    end = above ? uint64_t{above - 1} * slotBytes + backed[above - 1] : 0;
    static_cast<void>(::ftruncate(descriptor, static_cast<off_t>(end)));
  }
};

SlotFile::Slot::Slot(std::shared_ptr<Backing> backing, uint32_t index)
    : backing_(std::move(backing)), index_(index) {
  static std::atomic<uint64_t> ids{0};
  id_ = ids.fetch_add(1, std::memory_order_relaxed) + 1;
}
SlotFile::Slot::~Slot() {
  if (!backing_) return;
  bool punch = false;
  {
    std::lock_guard lock(backing_->mutex);
    // The punch precedes any write of the index's next holder, which is
    // submitted after acquire() finds the index on the free list. Once the
    // file is stopping, its blocks go with it; once it is sealed, they stay
    // for the next process.
    punch = returnsBlocks_ && !backing_->stopping && !backing_->sealed;
    if (punch)
      backing_->punches.push_back(index_);
    backing_->free.push_back(index_);
  }
  // The quota returns now; the blocks only once the worker has finished the
  // transfer it is in and punched them. A write to another file of the
  // budget can take the quota meanwhile, so the files' blocks exceed the
  // budget by this slot until the punch.
  backing_->budget->release(bytes_);
  if (punch)
    backing_->wake.notify_one();
}

bool SlotFile::Operation::ready() const noexcept {
  return done_.load(std::memory_order_acquire);
}
bool SlotFile::Operation::wait() {
  std::unique_lock lock(mutex_);
  wake_.wait(lock, [&] { return ready(); });
  return success_;
}

namespace {
// One transfer of the worker: a whole number of host pages.
constexpr size_t kChunkBytes = 1 << 20;
static_assert(kChunkBytes % kHostPageBytes == 0);

off_t slotOffset(uint64_t index, uint64_t slotBytes) {
  return static_cast<off_t>(index * slotBytes);
}

// An errno value as a part of a notice: logLine builds its message inside
// its try, so the notices below, which must not throw, build no string.
struct ErrnoMessage final {
  int error;
  friend std::ostream &operator<<(std::ostream &out, ErrnoMessage part) {
    return out << std::generic_category().message(part.error);
  }
};

// Once per process. The slots a persistent file does not take back keep
// their records until they are reused: their payloads are punched, so a
// later read of one fails its check, and the next start looks at them again.
void reportRecordFailure(int error) noexcept {
  static std::atomic<bool> reported{false};
  if (!reported.exchange(true, std::memory_order_relaxed))
    logLine("A persistent cache file could not clear the records it does not take back (",
            ErrnoMessage{error}, "); they stay until reused.");
}

// Once per process: the volume keeps the blocks of freed slots and of the
// holes around shorter payloads.
void reportPunchFailure(int error) noexcept {
  static std::atomic<bool> reported{false};
  if (!reported.exchange(true, std::memory_order_relaxed))
    logLine("The SSD cache's volume returns no blocks of its files (", ErrnoMessage{error},
            "): each copy counts a whole slot, and disk use may exceed the cache's limit.");
}

std::atomic<uint64_t> checksumFailures{0};
std::atomic<uint64_t> cutCopies{0};

// Once per slot: a read of an adopted copy that fails its record's
// checksums, which the caller gives up and its request recomputes.
void reportDamage(const std::string &path, uint32_t index, std::atomic<bool> &damaged) noexcept {
  if (damaged.exchange(true, std::memory_order_relaxed))
    return;
  checksumFailures.fetch_add(1, std::memory_order_relaxed);
  logLine("Persistent cache file ", path, ": the copy in slot ", index,
          " fails its checksum; the server gives it up, and the request that needed it recomputes what it held.");
}

// Once per file: the write that stopped it.
void reportWriteFailure(int error) noexcept {
  logLine("An SSD cache file takes no more writes after one failed (", ErrnoMessage{error},
          "); what it holds stays readable.");
}

template <typename Span>
uint64_t totalBytes(const std::vector<Span> &spans) {
  uint64_t total = 0;
  for (auto span : spans) {
    if (span.size() > std::numeric_limits<uint64_t>::max() - total)
      throw std::invalid_argument("slot transfer size overflowed");
    total += span.size();
  }
  return total;
}

// Memory the file can move straight: at least one chunk at an aligned
// address.
template <typename Span>
bool direct(Span span) noexcept {
  return span.size() >= kChunkBytes &&
         reinterpret_cast<std::uintptr_t>(span.data()) % kHostPageBytes == 0;
}

// Walks the spans of an operation in order, one piece at a time.
template <typename Span>
class Pieces final {
public:
  explicit Pieces(const std::vector<Span> &spans) : spans_(spans), left_(totalBytes(spans)) {
    settle();
  }
  [[nodiscard]] bool done() const noexcept { return !left_; }
  // The rest of the current span when it is memory the file can move
  // straight; empty otherwise.
  [[nodiscard]] Span directRun() const noexcept {
    if (span_ == spans_.size()) return {};
    const Span rest = spans_[span_].subspan(offset_);
    return direct(rest) ? rest : Span{};
  }
  // The length of the next chunk through the buffer: `limit`, or the bytes
  // before a later span the file can move straight when they are fewer and
  // a whole number of host pages, so that span starts at an aligned offset
  // of the slot.
  [[nodiscard]] size_t gatherBytes(size_t limit) const noexcept {
    if (span_ == spans_.size()) return limit;
    size_t before = spans_[span_].size() - offset_;
    for (size_t index = span_ + 1; index < spans_.size() && before < limit; ++index) {
      if (direct(spans_[index]) && before % kHostPageBytes == 0) return before;
      before += spans_[index].size();
    }
    return limit;
  }
  // The next piece of at most `bytes` bytes; empty once every span is done.
  Span next(size_t bytes) {
    if (span_ == spans_.size()) return {};
    const Span piece = spans_[span_].subspan(offset_, std::min(bytes, spans_[span_].size() - offset_));
    skip(piece.size());
    return piece;
  }
  // Moves past `bytes` bytes of the current span.
  void skip(size_t bytes) noexcept {
    offset_ += bytes;
    left_ -= bytes;
    settle();
  }

private:
  // Moves past every span that is done, so the current one has bytes left.
  void settle() noexcept {
    while (span_ < spans_.size() && offset_ == spans_[span_].size()) {
      ++span_;
      offset_ = 0;
    }
  }

  const std::vector<Span> &spans_;
  uint64_t left_;
  size_t span_ = 0;
  size_t offset_ = 0;
};

// Moves one chunk through io(data, bytes, offset), continuing a short
// transfer where it stopped; one that moves nothing fails as an IO error.
template <typename Span, typename Io>
bool moveChunk(Span chunk, off_t offset, Io io) {
  while (!chunk.empty()) {
    const ssize_t count = io(chunk.data(), chunk.size(), offset);
    if (count < 0 && errno == EINTR) continue;
    if (!count) errno = EIO;
    if (count <= 0) return false;
    chunk = chunk.subspan(static_cast<size_t>(count));
    offset += count;
  }
  return true;
}

bool writeAll(int descriptor, std::span<const std::byte> bytes, off_t offset) {
  return moveChunk(bytes, offset, [descriptor](const std::byte *data, size_t size, off_t at) {
    return ::pwrite(descriptor, data, size, at);
  });
}

bool readAll(int descriptor, std::span<std::byte> bytes, off_t offset) {
  return moveChunk(bytes, offset, [descriptor](std::byte *data, size_t size, off_t at) {
    return ::pread(descriptor, data, size, at);
  });
}

// The record file: a header naming what the slots are for, then one record
// per slot index. A record is the payload's size and the CRC-32C of each of
// its segments, the first in the head, the slot's label, and a CRC-32C of
// all of that; an all-zero record is a free slot. With one segment that is
// version 1; with several, version 2, whose header also names them after the
// tag, run by run: a length and how many segments in a row have it. Fields
// are stored as this host lays them out: Splash runs on little-endian arm64
// only.
constexpr char kRecordsMagic[8] = {'S', 'P', 'L', 'A', 'S', 'H', 'S', 'F'};
constexpr uint32_t kRecordsVersion = 1;
constexpr uint32_t kSegmentedRecordsVersion = 2;
constexpr off_t kRecordsHeaderBytes = 4096;
constexpr uint32_t kRecordMagic = 0x53524543;

struct RecordsHeader final {
  char magic[8];
  uint32_t version;
  uint32_t labelBytes;
  uint64_t slotBytes;
  uint32_t tagBytes;
  uint32_t checksum;
};

struct RecordHead final {
  uint32_t magic;
  uint32_t firstChecksum;
  uint64_t payloadBytes;
};

// A run of segments of one length (version 2's header).
struct SegmentRun final {
  uint64_t bytes;
  uint64_t count;
};

static_assert(std::endian::native == std::endian::little);
static_assert(std::is_trivially_copyable_v<RecordsHeader> && sizeof(RecordsHeader) == 32);
static_assert(std::is_trivially_copyable_v<RecordHead> && sizeof(RecordHead) == 16);
static_assert(std::is_trivially_copyable_v<SegmentRun> && sizeof(SegmentRun) == 16);

// The header and the tag after it, then the segments' runs; its checksum
// covers all of it.
std::vector<std::byte> recordsHeader(uint64_t slotBytes, uint32_t labelBytes,
                                     std::span<const std::byte> tag,
                                     std::span<const uint64_t> segmentEnds) {
  std::vector<SegmentRun> runs;
  for (uint64_t start = 0; const uint64_t end : segmentEnds) {
    if (!runs.empty() && runs.back().bytes == end - start) ++runs.back().count;
    else runs.push_back({end - start, 1});
    start = end;
  }
  const auto named = std::as_bytes(std::span(runs));
  if (sizeof(RecordsHeader) + tag.size() + named.size() > kRecordsHeaderBytes)
    throw std::invalid_argument("slot file tag is too long");
  RecordsHeader header{};
  std::memcpy(header.magic, kRecordsMagic, sizeof(header.magic));
  header.version = segmentEnds.empty() ? kRecordsVersion : kSegmentedRecordsVersion;
  header.labelBytes = labelBytes;
  header.slotBytes = slotBytes;
  header.tagBytes = static_cast<uint32_t>(tag.size() + named.size());
  std::vector<std::byte> bytes(sizeof(header));
  bytes.insert(bytes.end(), tag.begin(), tag.end());
  bytes.insert(bytes.end(), named.begin(), named.end());
  std::memcpy(bytes.data(), &header, sizeof(header));
  header.checksum = crc32c(bytes);
  std::memcpy(bytes.data(), &header, sizeof(header));
  return bytes;
}

uint64_t recordBytesFor(uint32_t labelBytes, size_t segments) noexcept {
  constexpr uint64_t alignment = 64;
  const uint64_t bytes = sizeof(RecordHead) + (segments - 1) * sizeof(uint32_t) + uint64_t{labelBytes} +
                         sizeof(uint32_t);
  return (bytes + alignment - 1) / alignment * alignment;
}

off_t recordOffset(uint64_t index, uint64_t recordBytes) {
  return kRecordsHeaderBytes + static_cast<off_t>(index * recordBytes);
}

std::vector<std::byte> encodeRecord(uint64_t recordBytes, uint64_t payloadBytes,
                                    std::span<const uint32_t> checksums,
                                    std::span<const std::byte> label) {
  std::vector<std::byte> record(recordBytes);
  const RecordHead head{kRecordMagic, checksums.front(), payloadBytes};
  size_t written = 0;
  const auto append = [&](std::span<const std::byte> bytes) {
    std::ranges::copy(bytes, std::span(record).subspan(written).begin());
    written += bytes.size();
  };
  append(std::as_bytes(std::span(&head, 1)));
  append(std::as_bytes(checksums.subspan(1)));
  append(label);
  const uint32_t checksum = crc32c(std::span(record).first(written));
  append(std::as_bytes(std::span(&checksum, 1)));
  return record;
}

// The record's slot, or nothing for a free index or a damaged record. Its
// payload is `segmentedBytes` in a file of several segments, else at most
// a slot.
std::optional<SlotRecord> decodeRecord(std::span<const std::byte> record, uint32_t index,
                                       uint32_t labelBytes, size_t segments, uint64_t slotBytes,
                                       uint64_t segmentedBytes) {
  RecordHead head;
  std::memcpy(&head, record.data(), sizeof(head));
  if (head.magic != kRecordMagic || !head.payloadBytes || head.payloadBytes > slotBytes ||
      (segmentedBytes && head.payloadBytes != segmentedBytes))
    return std::nullopt;
  const size_t rest = (segments - 1) * sizeof(uint32_t);
  const size_t covered = sizeof(head) + rest + labelBytes;
  uint32_t checksum;
  std::memcpy(&checksum, record.data() + covered, sizeof(checksum));
  if (checksum != crc32c(record.first(covered)))
    return std::nullopt;
  std::vector<uint32_t> checksums(segments);
  checksums.front() = head.firstChecksum;
  std::memcpy(checksums.data() + 1, record.data() + sizeof(head), rest);
  const auto label = record.subspan(sizeof(head) + rest, labelBytes);
  return SlotRecord{index, head.payloadBytes, std::move(checksums), {label.begin(), label.end()}};
}

// The CRC-32C of each segment of a payload whose bytes come in order: of
// the whole payload as one without segments (Backing::segmentEnds).
class SegmentChecksums final {
public:
  explicit SegmentChecksums(std::span<const uint64_t> segmentEnds) : ends_(segmentEnds) {
    checksums_.reserve(std::max<size_t>(1, ends_.size()));
  }
  void add(std::span<const std::byte> bytes) {
    while (!bytes.empty()) {
      const uint64_t end =
          checksums_.size() < ends_.size() ? ends_[checksums_.size()] : std::numeric_limits<uint64_t>::max();
      const auto piece = bytes.first(static_cast<size_t>(std::min<uint64_t>(bytes.size(), end - offset_)));
      crc_ = crc32c(piece, crc_);
      offset_ += piece.size();
      bytes = bytes.subspan(piece.size());
      if (offset_ == end) {
        checksums_.push_back(crc_);
        crc_ = 0;
      }
    }
  }
  // Once every byte of the payload came.
  [[nodiscard]] std::vector<uint32_t> take() {
    if (ends_.empty()) checksums_.push_back(crc_);
    return std::move(checksums_);
  }

private:
  std::span<const uint64_t> ends_;
  std::vector<uint32_t> checksums_;
  uint64_t offset_ = 0;
  uint32_t crc_ = 0;
};

// How often a write's chunk looks again whether the reads it waits for ended.
constexpr auto kDeferralPoll = std::chrono::microseconds(100);

int openPersistent(const std::filesystem::path &path, const char *what) {
  const int descriptor = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (descriptor < 0)
    throw std::system_error(errno, std::generic_category(), what);
  return descriptor;
}

uint64_t fileBytes(int descriptor, const char *what) {
  struct stat status {};
  if (::fstat(descriptor, &status) < 0)
    throw std::system_error(errno, std::generic_category(), what);
  return static_cast<uint64_t>(status.st_size);
}
} // namespace

bool SlotFile::Backing::load(std::span<std::byte> chunk, off_t offset) const noexcept {
  return moveChunk(chunk, offset, [this](std::byte *data, size_t bytes, off_t at) {
    const auto count = ::pread(descriptor, data, bytes, at);
    if (count > 0)
      budget->read_.fetch_add(count, std::memory_order_relaxed);
    return count;
  });
}

bool SlotFile::Backing::store(std::span<const std::byte> chunk, off_t offset) const noexcept {
  return moveChunk(chunk, offset, [this](const std::byte *data, size_t bytes, off_t at) {
    const auto count = ::pwrite(descriptor, data, bytes, at);
    if (count > 0)
      budget->written_.fetch_add(count, std::memory_order_relaxed);
    return count;
  });
}

bool SlotFile::Backing::loadChunk(std::span<std::byte> chunk, off_t offset, uint32_t compressedBytes,
                                 std::byte *encoded, void *scratch) const noexcept {
  if (!compressedBytes)
    return load(chunk, offset);
  return load({encoded, SlotFile::slotBytesFor(compressedBytes)}, offset) &&
         compression_decode_buffer(reinterpret_cast<uint8_t *>(chunk.data()), chunk.size(),
                                   reinterpret_cast<const uint8_t *>(encoded), compressedBytes,
                                   scratch, codec) == chunk.size();
}

bool SlotFile::Backing::returnBlocks(uint64_t offset, uint64_t bytes) noexcept {
  fpunchhole_t hole{0, 0, static_cast<off_t>(offset), static_cast<off_t>(bytes)};
  if (::fcntl(descriptor, F_PUNCHHOLE, &hole) == 0)
    return true;
  const int error = errno;
  volumeReturnsBlocks.store(false, std::memory_order_relaxed);
  reportPunchFailure(error);
  return false;
}

SlotFile::SlotFile(uint64_t slotBytes, std::shared_ptr<DiskBudget> budget, const Options &options)
    : SlotFile(slotBytes, std::move(budget), options, Storage::Raw) {}

std::shared_ptr<SlotFile> SlotFile::compressedWindow(uint64_t slotBytes, std::shared_ptr<DiskBudget> budget,
                                                      const Options &options) {
  return std::shared_ptr<SlotFile>(new SlotFile(slotBytes, std::move(budget), options, Storage::CompressedWindow));
}

SlotFile::SlotFile(uint64_t slotBytes, std::shared_ptr<DiskBudget> budget, const Options &options, Storage storage)
    : backing_(std::make_shared<Backing>()) {
  prepare(slotBytes, std::move(budget), options);
  if (storage == Storage::CompressedWindow)
    prepareCompression();
  std::string name = (std::filesystem::temp_directory_path() / "splash-cache-XXXXXX").string();
  backing_->descriptor = ::mkstemp(name.data());
  if (backing_->descriptor < 0)
    throw std::system_error(errno, std::generic_category(), "create slot file");
  const int unlinked = ::unlink(name.c_str());
  if (unlinked < 0)
    throw std::system_error(errno, std::generic_category(), "unlink slot file");
  if (::fcntl(backing_->descriptor, F_SETFD, FD_CLOEXEC) < 0)
    throw std::system_error(errno, std::generic_category(), "close-on-exec slot file");
  uncache();
  askVolume();
  worker_ = std::thread([this] { run(); });
}

SlotFile::SlotFile(uint64_t slotBytes, std::shared_ptr<DiskBudget> budget,
                   const Persistence &persistence, const Options &options)
    : backing_(std::make_shared<Backing>()) {
  prepare(slotBytes, std::move(budget), options);
  open(persistence);
  worker_ = std::thread([this] { run(); });
}

void SlotFile::prepare(uint64_t slotBytes, std::shared_ptr<DiskBudget> budget, const Options &options) {
  if (!budget)
    throw std::invalid_argument("slot file needs a disk budget");
  const uint64_t capacityBytes = budget->capacityBytes();
  // Slots are indexed in 32 bits (acquire), and each starts at an offset an
  // off_t holds.
  if (!slotBytes || slotBytes > uint64_t{std::numeric_limits<off_t>::max()} >> 32)
    throw std::invalid_argument("invalid slot size");
  if (capacityBytes < slotBytes)
    throw std::invalid_argument("slot file quota holds no slot");
  if (slotBytes % kHostPageBytes)
    throw std::invalid_argument("slot size is not aligned for uncached IO");
  if (options.segments.size() > 1) {
    for (uint64_t end = 0; const uint64_t bytes : options.segments) {
      if (!bytes || bytes > slotBytes - end)
        throw std::invalid_argument("slot file segments do not fit its slots");
      end += bytes;
      backing_->segmentEnds.push_back(end);
    }
  }
  backing_->deferWrites = options.deferWrites;
  backing_->slotBytes = slotBytes;
  backing_->budget = std::move(budget);
  // A write past the file-size limit (ulimit -f, a launchd FileSize) raises
  // SIGXFSZ, whose default action kills the process. Ignored, the write fails
  // with EFBIG and stops the file like any other storage error. The change is
  // process-wide, which is safe because every other engine writer checks its
  // errors; a handler someone installed is left alone.
  struct sigaction fileSize {};
  if (::sigaction(SIGXFSZ, nullptr, &fileSize) == 0 && fileSize.sa_handler == SIG_DFL)
    std::signal(SIGXFSZ, SIG_IGN);
  void *buffer = nullptr;
  if (::posix_memalign(&buffer, kHostPageBytes, kChunkBytes) != 0)
    throw std::bad_alloc();
  buffer_.reset(static_cast<std::byte *>(buffer));
}

void SlotFile::prepareCompression() {
  if (!backing_->segmentEnds.empty())
    throw std::invalid_argument("segmented slot files cannot use compression");
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
  if (__builtin_available(macOS 27.0, *))
    backing_->codec = COMPRESSION_LZMESH;
#endif
  void *packed = nullptr;
  if (::posix_memalign(&packed, kHostPageBytes, kChunkBytes) != 0)
    throw std::bad_alloc();
  backing_->packed.reset(static_cast<std::byte *>(packed));
  backing_->codecScratch.resize(std::max(compression_encode_scratch_buffer_size(backing_->codec),
                                        compression_decode_scratch_buffer_size(backing_->codec)));
}

void SlotFile::uncache() {
  // Avoid turning the cold tier into another long-lived RAM copy. Host VM
  // pressure accounting still covers any transient kernel IO memory.
  if (::fcntl(backing_->descriptor, F_NOCACHE, 1) < 0)
    throw std::system_error(errno, std::generic_category(), "uncached slot file");
}

void SlotFile::askVolume() {
  // Past the file's end nothing is stored, so a punch there changes nothing
  // and only says whether the volume takes one.
  static_cast<void>(backing_->returnBlocks(alignUp(fileBytes(backing_->descriptor, "stat slot file")),
                                           kHostPageBytes));
}

void SlotFile::open(const Persistence &persistence) {
  Backing &backing = *backing_;
  if (!persistence.labelBytes)
    throw std::invalid_argument("a persistent slot file needs a label size");
  backing.persistent = true;
  backing.labelBytes = persistence.labelBytes;
  backing.recordBytes = recordBytesFor(persistence.labelBytes, backing.segments());
  backing.clearedRecord.assign(backing.recordBytes, std::byte{0});
  const std::vector<std::byte> header =
      recordsHeader(backing.slotBytes, backing.labelBytes, persistence.tag, backing.segmentEnds);
  backing.path = persistence.slots.string();
  backing.descriptor = openPersistent(persistence.slots, "open slot file");
  uncache();
  askVolume();
  backing.records = openPersistent(persistence.records, "open slot record file");
  backing.adopting = true;
  const uint64_t recordFileBytes = fileBytes(backing.records, "stat slot record file");
  std::vector<std::byte> found(header.size());
  if (recordFileBytes < uint64_t{kRecordsHeaderBytes} || !readAll(backing.records, found, 0) ||
      found != header) {
    // Written for something else, or new: start empty.
    if (::ftruncate(backing.descriptor, 0) < 0 || ::ftruncate(backing.records, 0) < 0 ||
        !writeAll(backing.records, header, 0) ||
        ::ftruncate(backing.records, kRecordsHeaderBytes) < 0)
      throw std::system_error(errno, std::generic_category(), "reset slot file");
    return;
  }
  // A record counts only while the pages of its payload lie wholly inside
  // the slot file: a write stores no further than them.
  const uint64_t slotFileBytes = fileBytes(backing.descriptor, "stat slot file");
  const uint64_t slots = (slotFileBytes + backing.slotBytes - 1) / backing.slotBytes;
  const uint64_t recorded = (recordFileBytes - kRecordsHeaderBytes) / backing.recordBytes;
  if (std::max(slots, recorded) > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error("slot file holds more slots than it can index");
  adopted_.assign(std::max(slots, recorded), 0);
  // Every record is read, those past the slot file's end too: a file cut
  // short says what it left behind.
  std::vector<std::byte> records(recorded * backing.recordBytes);
  if (!readAll(backing.records, records, kRecordsHeaderBytes))
    throw std::system_error(errno, std::generic_category(), "read slot records");
  CutShort cut{.path = backing.path, .fileBytes = slotFileBytes};
  for (uint64_t index = 0; index < records.size() / backing.recordBytes; ++index) {
    const auto record = std::span(records).subspan(index * backing.recordBytes, backing.recordBytes);
    auto slot = decodeRecord(record, static_cast<uint32_t>(index), backing.labelBytes, backing.segments(),
                             backing.slotBytes, backing.segmentEnds.empty() ? 0 : backing.segmentEnds.back());
    if (!slot)
      continue;
    ++cut.records;
    const uint64_t end = slotOffset(index, backing.slotBytes) + slotBytesFor(slot->payloadBytes);
    if (end <= slotFileBytes) {
      records_.push_back(std::move(*slot));
    } else {
      ++cut.cut;
      cut.reachBytes = std::max(cut.reachBytes, end);
    }
  }
  // The file was cut short (a copy, a full volume, a crash of the volume):
  // the records past its end are left behind, which the start says.
  if (cut.cut) {
    cutCopies.fetch_add(cut.cut, std::memory_order_relaxed);
    cutShort_ = std::move(cut);
  }
}

SlotFileDamage slotFileDamage() noexcept {
  return {checksumFailures.load(std::memory_order_relaxed), cutCopies.load(std::memory_order_relaxed)};
}

void SlotFile::Free::operator()(std::byte *memory) const noexcept { std::free(memory); }

SlotFile::~SlotFile() {
  {
    std::lock_guard lock(backing_->mutex);
    backing_->stopping = true;
    for (auto &work : backing_->work) work.operation->cancel();
  }
  backing_->wake.notify_one();
  worker_.join();
}

uint64_t SlotFile::quotaBytesFor(uint64_t payloadBytes) const noexcept {
  return backing_->volumeReturnsBlocks.load(std::memory_order_relaxed) ? slotBytesFor(payloadBytes)
                                                                       : backing_->slotBytes;
}

std::shared_ptr<SlotFile::Slot> SlotFile::acquire(uint64_t payloadBytes, DiskBudget::Draw draw) {
  if (!payloadBytes || payloadBytes > backing_->slotBytes)
    throw std::invalid_argument("slot payload does not fit this file's slots");
  auto slot = std::shared_ptr<Slot>(new Slot({}, 0));
  std::lock_guard lock(backing_->mutex);
  if (backing_->adopting)
    throw std::logic_error("a persistent slot file acquires slots only after adoption");
  // Every index is taken: the file holds no more slots, as at its limit.
  if (backing_->free.empty() && backing_->allocated == std::numeric_limits<uint32_t>::max())
    return {};
  // A new index needs room in the free and punch lists, made before bytes
  // are reserved so allocation failure cannot strand quota, and returning a
  // slot never needs to allocate. An index waits for at most one punch:
  // freeing it again punches only after a write, which runs once the worker
  // has taken the earlier punch. Each list grows on its own, so one a failed
  // reserve left short grows on the next call.
  if (backing_->free.empty()) {
    for (std::vector<uint32_t> *list : {&backing_->free, &backing_->punches}) {
      if (list->capacity() == backing_->allocated)
        list->reserve(std::max<size_t>(1, 2 * list->capacity()));
    }
  }
  const uint64_t bytes = quotaBytesFor(payloadBytes);
  if (!backing_->budget->reserve(bytes, draw)) return {};
  uint32_t index;
  if (!backing_->free.empty()) {
    index = backing_->free.back();
    backing_->free.pop_back();
  } else {
    index = backing_->allocated++;
  }
  slot->backing_ = backing_;
  slot->index_ = index;
  slot->bytes_ = bytes;
  return slot;
}

uint64_t SlotFile::slotBytes() const noexcept { return backing_->slotBytes; }

bool SlotFile::writable() const noexcept {
  return !backing_->failed.load(std::memory_order_relaxed);
}

bool SlotFile::takesWrite() const noexcept {
  const DiskBudget &budget = *backing_->budget;
  return writable() && budget.limitBytes() >= backing_->slotBytes && budget.admits();
}

bool SlotFile::stop(Backing &backing) noexcept {
  if (backing.failed.exchange(true, std::memory_order_relaxed))
    return false;
  backing.budget->stopped_.store(true, std::memory_order_relaxed);
  return true;
}

bool SlotFile::persistent() const noexcept { return backing_->persistent; }

uint64_t SlotFile::allocatedBytes() const noexcept {
  uint64_t bytes = 0;
  for (const int descriptor : {backing_->descriptor, backing_->records}) {
    struct stat status {};
    if (descriptor >= 0 && ::fstat(descriptor, &status) == 0)
      bytes += static_cast<uint64_t>(status.st_blocks) * 512;
  }
  return bytes;
}

// Adoption runs before the worker takes any operation or punch, so it owns
// the slots and their blocks (Backing::backed) meanwhile.
std::shared_ptr<SlotFile::Slot> SlotFile::adopt(const SlotRecord &record) {
  Backing &backing = *backing_;
  auto slot = std::shared_ptr<Slot>(new Slot({}, 0));
  std::lock_guard lock(backing.mutex);
  if (!backing.adopting)
    throw std::logic_error("slots are adopted only while a persistent slot file opens");
  if (record.index >= adopted_.size() || adopted_[record.index] || !record.payloadBytes ||
      record.payloadBytes > backing.slotBytes || record.checksums.size() != backing.segments())
    throw std::invalid_argument("adopted slot is not one of this file's records");
  // Room for every index in the free and punch lists, as acquire() makes
  // it, so that returning a slot never needs to allocate.
  const uint32_t allocated = std::max(backing.allocated, record.index + 1);
  for (std::vector<uint32_t> *list : {&backing.free, &backing.punches})
    list->reserve(allocated);
  const uint64_t bytes = quotaBytesFor(record.payloadBytes);
  adopted_[record.index] = slotBytesFor(record.payloadBytes);
  backing.allocated = allocated;
  backing.budget->used_.fetch_add(bytes, std::memory_order_relaxed);
  backing.back(record.index, bytes);
  slot->backing_ = backing_;
  slot->index_ = record.index;
  slot->bytes_ = bytes;
  slot->payloadBytes_ = record.payloadBytes;
  slot->checksums_ = record.checksums;
  slot->verify_.store(true, std::memory_order_relaxed);
  slot->written_.store(true, std::memory_order_relaxed);
  slot->returnsBlocks_ = true;
  return slot;
}

void SlotFile::finishAdoption() {
  Backing &backing = *backing_;
  {
    std::lock_guard lock(backing.mutex);
    if (!backing.adopting)
      throw std::logic_error("slot file adoption already finished");
    // Each run of slots not adopted is free and its records cleared, and the
    // blocks between one adopted payload's host pages and the next one's
    // slot go back: the slots not adopted, and what the volume kept around a
    // shorter payload (a file whose process returned no such hole holds
    // every slot whole; a punch of a hole already there took 3 us). Past the
    // last adopted payload the files end. None of it is needed for serving:
    // a failure leaves records and blocks behind, and the file goes on.
    const std::vector<std::byte> cleared(kChunkBytes);
    uint64_t kept = 0;
    for (uint32_t begin = 0; begin < backing.allocated;) {
      if (adopted_[begin]) {
        const uint64_t start = uint64_t{begin} * backing.slotBytes;
        if (start > kept)
          static_cast<void>(backing.returnBlocks(kept, start - kept));
        kept = start + adopted_[begin];
        ++begin;
        continue;
      }
      uint32_t end = begin;
      while (end < backing.allocated && !adopted_[end])
        backing.free.push_back(end++);
      for (off_t offset = recordOffset(begin, backing.recordBytes),
                 stop = recordOffset(end, backing.recordBytes);
           offset < stop;) {
        const auto bytes = std::min<off_t>(stop - offset, static_cast<off_t>(cleared.size()));
        if (!writeAll(backing.records, std::span(cleared).first(static_cast<size_t>(bytes)), offset)) {
          reportRecordFailure(errno);
          break;
        }
        offset += bytes;
      }
      begin = end;
    }
    if (::ftruncate(backing.descriptor, static_cast<off_t>(kept)) < 0 ||
        ::ftruncate(backing.records, recordOffset(backing.allocated, backing.recordBytes)) < 0)
      reportRecordFailure(errno);
    backing.end = kept;
    backing.adopting = false;
  }
  adopted_ = {};
  records_ = {};
  // Slots dropped during adoption wait for the worker to punch them.
  backing.wake.notify_one();
}

void SlotFile::label(std::shared_ptr<Slot> slot, std::vector<std::byte> label) {
  if (!slot || slot->backing_ != backing_)
    throw std::invalid_argument("slot label does not match this file's slots");
  if (!backing_->persistent)
    return;
  if (label.size() != backing_->labelBytes)
    throw std::invalid_argument("slot label does not match the file's label size");
  static_cast<void>(submit(
      [slot, label = std::move(label)](std::span<std::byte>, const std::atomic<bool> &) {
        const Backing &backing = *slot->backing_;
        if (!slot->written_.load(std::memory_order_relaxed)) return false;
        return writeAll(backing.records,
                        encodeRecord(backing.recordBytes, slot->payloadBytes_,
                                     slot->checksums_, label),
                        recordOffset(slot->index_, backing.recordBytes));
      },
      {}));
}

std::shared_ptr<SlotFile::Operation> SlotFile::synchronize(std::function<void()> completion) {
  return submit(
      [backing = backing_](std::span<std::byte>, const std::atomic<bool> &) {
        // Both files' metadata first; F_FULLFSYNC then asks the drive to
        // flush its cache, which holds the slots' uncached writes too.
        return !backing->persistent ||
               (::fsync(backing->descriptor) == 0 && ::fcntl(backing->records, F_FULLFSYNC) == 0);
      },
      std::move(completion));
}

void SlotFile::seal(AwakeClock::time_point punchesEnd) noexcept {
  std::lock_guard lock(backing_->mutex);
  backing_->sealed = true;
  backing_->punchesEnd = std::min(backing_->punchesEnd, punchesEnd);
}

std::shared_ptr<SlotFile::Operation> SlotFile::submit(Run run, std::function<void()> completion,
                                                     bool read) {
  auto operation = std::make_shared<Operation>();
  {
    std::lock_guard lock(backing_->mutex);
    if (backing_->stopping)
      throw std::logic_error("slot file is shutting down");
    if (backing_->adopting)
      throw std::logic_error("a persistent slot file takes operations only after adoption");
    backing_->work.push_back({operation, std::move(run), std::move(completion), read});
    if (read)
      backing_->queuedReads.fetch_add(1, std::memory_order_relaxed);
  }
  backing_->wake.notify_one();
  return operation;
}

void SlotFile::run() {
  Backing &backing = *backing_;
  for (;;) {
    Work work;
    {
      std::unique_lock lock(backing.mutex);
      // Adoption owns the slots until it finishes, and no operation is
      // submitted before.
      backing.wake.wait(lock, [&] {
        return backing.stopping || !backing.work.empty() ||
               (!backing.punches.empty() && !backing.adopting);
      });
      if (!backing.stopping && !backing.adopting && !backing.punches.empty()) {
        if (AwakeClock::now() >= backing.punchesEnd) {
          backing.punches.clear();
          continue;
        }
        const uint32_t index = backing.punches.back();
        backing.punches.pop_back();
        lock.unlock();
        punchHole(index);
        continue;
      }
      if (backing.work.empty()) return;
      work = std::move(backing.work.front());
      backing.work.pop_front();
      if (work.read)
        backing.queuedReads.fetch_sub(1, std::memory_order_relaxed);
    }
    bool success = false;
    try { success = work.run({buffer_.get(), kChunkBytes}, work.operation->cancelled_); }
    catch (...) { success = false; }
    // Drop the operation's captures (its slot and the memory it moves)
    // before it reports, so a waiter wakes to a worker that holds nothing of
    // it.
    work.run = {};
    {
      std::lock_guard lock(work.operation->mutex_);
      work.operation->success_ = success;
      work.operation->done_.store(true, std::memory_order_release);
    }
    work.operation->wake_.notify_all();
    // A completion is a wake-up, not part of the transfer: one that throws
    // must not take the worker with it.
    if (work.completion) {
      try { work.completion(); } catch (...) {}
    }
  }
}

void SlotFile::punchHole(uint32_t index) noexcept {
  Backing &backing = *backing_;
  // A write cancelled before its first chunk took no blocks.
  if (index >= backing.backed.size() || !backing.backed[index])
    return;
  // The record goes first: a crash between the two leaves an unrecorded
  // slot, which the next process frees. A record whose clearing failed names
  // a payload that is gone, and its slot's first read fails.
  if (backing.persistent)
    static_cast<void>(writeAll(backing.records, backing.clearedRecord,
                               recordOffset(index, backing.recordBytes)));
  if (!backing.returnBlocks(uint64_t{index} * backing.slotBytes, backing.slotBytes))
    return;
  backing.budget->file_.fetch_sub(std::exchange(backing.backed[index], 0), std::memory_order_relaxed);
  backing.released(index);
}

// A write gathers its spans into the worker's buffer one chunk at a time and
// zeros the rest of their last host page, and no more: a payload shorter
// than its slot leaves the slot past it unwritten, which nothing reads, and
// a hole (Backing::stored); a read moves
// the chunks its spans reach and scatters each into them, ignoring the slot
// past them. A chunk of a span the file can move straight skips the buffer.
// Every pwrite and pread is an aligned range of the slot, and cancellation is
// noticed before each chunk. In a persistent file a write checksums each
// segment of its spans as they go, and the first read of an adopted slot
// checks them.
std::shared_ptr<SlotFile::Operation> SlotFile::write(
    std::shared_ptr<Slot> slot, std::vector<std::span<const std::byte>> source,
    std::function<void()> completion) {
  const uint64_t payloadBytes = totalBytes(source);
  // A slot counts at least its payload's host pages, at most the slot.
  if (!slot || slot->backing_ != backing_ || payloadBytes > slot->bytes_ ||
      (!backing_->segmentEnds.empty() && payloadBytes != backing_->segmentEnds.back()))
    throw std::invalid_argument("slot write does not match this file's slots");
  if (!writable())
    return nullptr;
  slot->returnsBlocks_ = true;
  auto operation = submit([slot, source = std::move(source), payloadBytes](std::span<std::byte> buffer,
                                                                          const std::atomic<bool> &cancelled) {
    Backing &backing = *slot->backing_;
    const off_t start = slotOffset(slot->index_, backing.slotBytes);
    // Reads a step waits for go first: while they run, a chunk waits for
    // them, a bounded while, unless a read of this file waits behind it.
    const auto deferred = [&backing] {
      return !backing.queuedReads.load(std::memory_order_relaxed) && backing.deferWrites();
    };
    const auto defer = [&] {
      if (!backing.deferWrites || !deferred()) return;
      const auto began = AwakeClock::now();
      do {
        std::this_thread::sleep_for(kDeferralPoll);
      } while (!cancelled.load(std::memory_order_relaxed) && deferred() &&
               AwakeClock::now() - began < kWriteDeferral);
      const auto waited = std::chrono::duration_cast<std::chrono::microseconds>(AwakeClock::now() - began);
      backing.budget->deferred_.fetch_add(static_cast<uint64_t>(waited.count()), std::memory_order_relaxed);
    };
    slot->written_.store(false, std::memory_order_relaxed);
    slot->verify_.store(false, std::memory_order_relaxed);
    std::optional<SegmentChecksums> checksums;
    if (backing.persistent)
      checksums.emplace(backing.segmentEnds);
    Pieces pieces(source);
    slot->compressedChunks_.clear();
    uint64_t stored = 0;
    for (uint64_t done = 0, end = slotBytesFor(payloadBytes); done < end;) {
      if (cancelled.load(std::memory_order_relaxed)) return false;
      if (!done && !backing.packed)
        backing.back(slot->index_, slot->bytes_);
      std::span<const std::byte> chunk = pieces.directRun();
      if (!chunk.empty()) {
        chunk = chunk.first(kChunkBytes);
        pieces.skip(kChunkBytes);
        if (checksums)
          checksums->add(chunk);
      } else {
        const size_t available = std::min<uint64_t>(buffer.size(), end - done);
        const auto gathered = buffer.first(backing.packed ? available : pieces.gatherBytes(available));
        size_t filled = 0;
        for (auto piece = pieces.next(gathered.size()); !piece.empty();
             piece = pieces.next(gathered.size() - filled)) {
          std::memcpy(gathered.data() + filled, piece.data(), piece.size());
          filled += piece.size();
        }
        if (checksums)
          checksums->add(gathered.first(filled));
        std::memset(gathered.data() + filled, 0, gathered.size() - filled);
        chunk = gathered;
      }
      std::span<const std::byte> output = chunk;
      if (backing.packed) {
        const size_t packed = compression_encode_buffer(
            reinterpret_cast<uint8_t *>(backing.packed.get()), chunk.size(),
            reinterpret_cast<const uint8_t *>(chunk.data()), chunk.size(), backing.codecScratch.data(),
            backing.codec);
        const size_t rounded = slotBytesFor(packed);
        const bool compressed = packed && rounded < chunk.size();
        slot->compressedChunks_.push_back(compressed ? static_cast<uint32_t>(packed) : 0);
        if (compressed) {
          std::memset(backing.packed.get() + packed, 0, rounded - packed);
          output = {backing.packed.get(), rounded};
        }
        backing.back(slot->index_, backing.volumeReturnsBlocks.load(std::memory_order_relaxed)
                                       ? stored + output.size() : slot->bytes_);
      }
      defer();
      if (!backing.store(output, start + static_cast<off_t>(stored))) {
        // A full volume is the volume's, which the engine measures again
        // (DiskBudget::fullReported), and the file goes on. Any other error
        // stops it.
        if (errno == ENOSPC || errno == EDQUOT)
          backing.budget->reportFull();
        else if (const int error = errno; stop(backing))
          reportWriteFailure(error);
        return false;
      }
      backing.stored(static_cast<uint64_t>(start) + stored, output.size());
      stored += output.size();
      done += chunk.size();
    }
    slot->payloadBytes_ = payloadBytes;
    slot->checksums_ = checksums ? checksums->take() : std::vector<uint32_t>{};
    slot->written_.store(true, std::memory_order_release);
    return true;
  }, std::move(completion));
  backing_->budget->charge(slotBytesFor(payloadBytes));
  return operation;
}

std::shared_ptr<SlotFile::Operation> SlotFile::read(
    std::shared_ptr<Slot> slot, std::vector<std::span<std::byte>> destination,
    std::function<void()> completion) {
  if (!slot || slot->backing_ != backing_ || totalBytes(destination) > backing_->slotBytes)
    throw std::invalid_argument("slot read does not match this file's slots");
  return submit([slot, destination = std::move(destination)](std::span<std::byte> buffer,
                                                             const std::atomic<bool> &cancelled) {
    if (!slot->written_.load(std::memory_order_acquire)) return false;
    Backing &backing = *slot->backing_;
    // A read takes at most the payload's host pages, which is all a write
    // stores: the payload and zeros to the end of its last page. The first
    // read of an adopted slot reads its whole payload and checks each
    // segment against the record.
    const uint64_t bytes = totalBytes(destination);
    const uint64_t stored = slotBytesFor(slot->payloadBytes_);
    const bool verify = slot->verify_.load(std::memory_order_relaxed);
    if (bytes > stored || (verify && bytes != slot->payloadBytes_)) return false;
    std::optional<SegmentChecksums> checksums;
    if (verify)
      checksums.emplace(backing.segmentEnds);
    const off_t start = slotOffset(slot->index_, backing.slotBytes);
    Pieces pieces(destination);
    if (backing.packed) {
      uint64_t read = 0;
      uint64_t done = 0;
      for (const uint32_t packed : slot->compressedChunks_) {
        if (pieces.done()) return true;
        if (cancelled.load(std::memory_order_relaxed)) return false;
        const auto chunk = buffer.first(std::min<uint64_t>(kChunkBytes, stored - done));
        const off_t offset = start + static_cast<off_t>(read);
        if (!backing.loadChunk(chunk, offset, packed, backing.packed.get(), backing.codecScratch.data()))
          return false;
        read += packed ? slotBytesFor(packed) : chunk.size();
        size_t used = 0;
        for (auto piece = pieces.next(chunk.size()); !piece.empty(); piece = pieces.next(chunk.size() - used)) {
          std::memcpy(piece.data(), chunk.data() + used, piece.size());
          used += piece.size();
        }
        done += chunk.size();
      }
      return pieces.done();
    }
    for (uint64_t done = 0; !pieces.done();) {
      if (cancelled.load(std::memory_order_relaxed)) return false;
      const off_t offset = start + static_cast<off_t>(done);
      if (const auto run = pieces.directRun(); !run.empty()) {
        const auto chunk = run.first(kChunkBytes);
        if (!backing.load(chunk, offset)) return false;
        if (checksums)
          checksums->add(chunk);
        pieces.skip(kChunkBytes);
        done += kChunkBytes;
        continue;
      }
      const auto chunk = buffer.first(
          pieces.gatherBytes(std::min<uint64_t>(buffer.size(), stored - done)));
      if (!backing.load(chunk, offset)) return false;
      size_t used = 0;
      for (auto piece = pieces.next(chunk.size()); !piece.empty();
           piece = pieces.next(chunk.size() - used)) {
        std::memcpy(piece.data(), chunk.data() + used, piece.size());
        used += piece.size();
      }
      if (checksums)
        checksums->add(chunk.first(used));
      done += chunk.size();
    }
    if (checksums) {
      if (checksums->take() != slot->checksums_) {
        reportDamage(backing.path, slot->index_, slot->damaged_);
        return false;
      }
      slot->verify_.store(false, std::memory_order_relaxed);
    }
    return true;
  }, std::move(completion), true);
}

// A slot read beside the worker, which writes it no more: it reads what the
// write that landed stored (written_), and the pread is of whole aligned
// units, which an uncached file moves at the drive's rate.
std::optional<std::span<const std::byte>> SlotFile::readAt(const Slot &slot, uint64_t offset, uint64_t bytes,
                                                           std::span<std::byte> buffer) const noexcept {
  const Backing &backing = *backing_;
  if (slot.backing_ != backing_ || !slot.written_.load(std::memory_order_acquire))
    return std::nullopt;
  const uint64_t payloadBytes = slot.payloadBytes_;
  if (offset > payloadBytes || bytes > payloadBytes - offset)
    return std::nullopt;
  if (!bytes)
    return buffer.first(0);
  if (backing.packed) {
    constexpr uint64_t unit = kSlotReadAlignmentBytes;
    if (reinterpret_cast<std::uintptr_t>(buffer.data()) % unit || buffer.size() < bytes)
      return std::nullopt;
    thread_local std::unique_ptr<std::byte, Free> encoded;
    thread_local std::unique_ptr<std::byte, Free> partial;
    const off_t start = slotOffset(slot.index_, backing.slotBytes);
    const uint64_t stored = slotBytesFor(payloadBytes);
    uint64_t fileOffset = 0;
    uint64_t chunkStart = 0;
    for (const uint32_t packed : slot.compressedChunks_) {
      const size_t chunkBytes = std::min<uint64_t>(kChunkBytes, stored - chunkStart);
      const uint64_t chunkEnd = chunkStart + chunkBytes;
      if (chunkEnd > offset) {
        const uint64_t begin = std::max(offset, chunkStart);
        const uint64_t end = std::min(offset + bytes, chunkEnd);
        auto output = buffer.subspan(begin - offset, end - begin);
        const bool direct = output.size() == chunkBytes &&
                            reinterpret_cast<std::uintptr_t>(output.data()) % unit == 0;
        if (packed && !encoded)
          encoded.reset(static_cast<std::byte *>(std::aligned_alloc(unit, kChunkBytes)));
        if (!direct && !partial)
          partial.reset(static_cast<std::byte *>(std::aligned_alloc(unit, kChunkBytes)));
        if ((packed && !encoded) || (!direct && !partial))
          return std::nullopt;
        auto chunk = direct ? output : std::span<std::byte>{partial.get(), chunkBytes};
        if (!backing.loadChunk(chunk, start + static_cast<off_t>(fileOffset), packed, encoded.get(), nullptr))
          return std::nullopt;
        if (!direct)
          std::memcpy(output.data(), chunk.data() + begin - chunkStart, output.size());
        if (end == offset + bytes)
          return buffer.first(bytes);
      }
      chunkStart = chunkEnd;
      fileOffset += packed ? slotBytesFor(packed) : chunkBytes;
    }
    return std::nullopt;
  }
  // An adopted slot's bytes count once every segment they lie in matches.
  const bool verify = slot.verify_.load(std::memory_order_relaxed);
  const size_t first = verify ? backing.segmentAt(offset) : 0;
  const size_t last = verify ? backing.segmentAt(offset + bytes - 1) : 0;
  const uint64_t begin = verify ? backing.segmentStart(first) : offset;
  const uint64_t end = verify ? backing.segmentEnd(last, payloadBytes) : offset + bytes;
  constexpr uint64_t unit = kSlotReadAlignmentBytes;
  const uint64_t from = begin / unit * unit;
  const uint64_t to = (end + unit - 1) / unit * unit;
  if (reinterpret_cast<std::uintptr_t>(buffer.data()) % unit || buffer.size() < to - from)
    return std::nullopt;
  const off_t at = slotOffset(slot.index_, backing.slotBytes) + static_cast<off_t>(from);
  if (!backing.load(buffer.first(to - from), at))
    return std::nullopt;
  for (size_t index = first; verify && index <= last; ++index) {
    const uint64_t start = backing.segmentStart(index);
    if (crc32c(buffer.subspan(start - from, backing.segmentEnd(index, payloadBytes) - start)) !=
        slot.checksums_[index]) {
      reportDamage(backing.path, slot.index_, slot.damaged_);
      return std::nullopt;
    }
  }
  if (verify && first == 0 && last + 1 == backing.segments())
    slot.verify_.store(false, std::memory_order_relaxed);
  return buffer.subspan(offset - from, bytes);
}

} // namespace splash::model
