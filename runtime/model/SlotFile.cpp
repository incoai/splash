#include "model/SlotFile.hpp"

#include "ReadsInFlight.hpp"
#include "StderrLine.hpp"
#include "model/Crc32c.hpp"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <csignal>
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
  // Only names it in the log; a temporary file's path no longer exists.
  std::string path;
  uint64_t slotBytes = 0;
  std::shared_ptr<DiskBudget> budget;
  SlotKey key = randomBytes<SlotKey>();
  std::atomic<bool> failed{false};
  std::vector<uint64_t> segmentEnds;
  std::function<bool()> deferWrites;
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
  // Reads that wait behind a write: while there are any, the write defers to no other reads.
  std::atomic<uint32_t> queuedReads{0};
  bool stopping = false;
  // Until finishAdoption() the worker waits and the slots belong to adoption alone.
  bool adopting = false;
  // The process is ending: freed slots keep their blocks and records for the next one.
  bool sealed = false;
  AwakeClock::time_point punchesEnd = AwakeClock::time_point::max();
  // Worker only: the slots whose ranges may hold blocks of the file.
  std::vector<bool> backed;
  // Worker only: where the file ends.
  uint64_t end = 0;
  ~Backing() {
    if (descriptor >= 0) ::close(descriptor);
    if (records >= 0) ::close(records);
  }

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

  // Move a chunk that starts `offset` bytes into the slot; what moved counts in the budget's totals.
  bool load(const Slot &slot, uint64_t offset, std::span<std::byte> chunk) const noexcept;
  // The chunk may be the start of `buffer`, which holds what goes to the file.
  bool store(const Slot &slot, uint64_t offset, std::span<const std::byte> chunk,
             std::span<std::byte> buffer) const noexcept;

  // Counts the slot's blocks, unless a failed punch left it counted.
  void back(uint64_t index) {
    if (backed.size() <= index)
      backed.resize(index + 1);
    if (backed[index])
      return;
    budget->file_.fetch_add(slotBytes, std::memory_order_relaxed);
    backed[index] = true;
  }
  bool returnBlocks(uint64_t offset, uint64_t bytes) noexcept;
  // Worker only. The volume allocates the hole before a write past the file's end, so the hole is punched here.
  void stored(uint64_t offset, uint64_t bytes) noexcept {
    if (offset > end && !returnBlocks(end, offset - end))
      for (uint64_t index = end / slotBytes; index < offset / slotBytes; ++index)
        back(index);
    end = std::max(end, offset + bytes);
  }
  // Worker only. Cuts the file after its last slot in use: the volume would allocate all of a hole at the file's end
  // under the next write into it.
  void released(uint32_t index) noexcept {
    const uint64_t start = uint64_t{index} * slotBytes;
    if (end <= start || end > start + slotBytes)
      return;
    uint64_t used = index;
    while (used && !backed[used - 1])
      --used;
    end = used * slotBytes;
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
    // The punch must come before any write by the index's next holder, which acquire() can hand out only from here on.
    // A sealed file's blocks stay for the next process.
    punch = returnsBlocks_ && !backing_->stopping && !backing_->sealed;
    if (punch)
      backing_->punches.push_back(index_);
    backing_->free.push_back(index_);
  }
  // The quota returns now, the blocks only at the punch, so the files may exceed the budget by this slot meanwhile.
  backing_->budget->release(bytes());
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
// A whole number of host pages.
constexpr size_t kChunkBytes = 1 << 20;
static_assert(kChunkBytes % kHostPageBytes == 0);

off_t slotOffset(uint64_t index, uint64_t slotBytes) {
  return static_cast<off_t>(index * slotBytes);
}

// Lets a notice that must not throw avoid building a string.
struct ErrnoMessage final {
  int error;
  friend std::ostream &operator<<(std::ostream &out, ErrnoMessage part) {
    return out << std::generic_category().message(part.error);
  }
};

// The payloads of these slots are punched, so a later read fails its check and the next start tries again.
void reportRecordFailure(int error) noexcept {
  static std::atomic<bool> reported{false};
  if (!reported.exchange(true, std::memory_order_relaxed))
    logLine("A persistent cache file could not clear the records it does not take back (",
            ErrnoMessage{error}, "); they stay until reused.");
}

void reportPunchFailure(int error) noexcept {
  static std::atomic<bool> reported{false};
  if (!reported.exchange(true, std::memory_order_relaxed))
    logLine("The SSD cache's volume returns no blocks of its files (", ErrnoMessage{error},
            "): disk use may exceed the cache's limit.");
}

std::atomic<uint64_t> checksumFailures{0};
std::atomic<uint64_t> cutCopies{0};

void reportDamage(const std::string &path, uint32_t index, std::atomic<bool> &damaged) noexcept {
  if (damaged.exchange(true, std::memory_order_relaxed))
    return;
  checksumFailures.fetch_add(1, std::memory_order_relaxed);
  logLine("Persistent cache file ", path, ": the copy in slot ", index,
          " fails its checksum; the server gives it up, and the request that needed it recomputes what it held.");
}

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

// Whether the span moves as it lies, not gathered with others in the worker's buffer.
template <typename Span>
bool direct(Span span) noexcept {
  return span.size() >= kChunkBytes &&
         reinterpret_cast<std::uintptr_t>(span.data()) % kHostPageBytes == 0;
}

template <typename Span>
class Pieces final {
public:
  explicit Pieces(const std::vector<Span> &spans) : spans_(spans), left_(totalBytes(spans)) {
    settle();
  }
  [[nodiscard]] bool done() const noexcept { return !left_; }
  // Empty when the rest of the current span has to be gathered.
  [[nodiscard]] Span directRun() const noexcept {
    if (span_ == spans_.size()) return {};
    const Span rest = spans_[span_].subspan(offset_);
    return direct(rest) ? rest : Span{};
  }
  // Stops before a later direct span if that keeps its offset in the slot aligned.
  [[nodiscard]] size_t gatherBytes(size_t limit) const noexcept {
    if (span_ == spans_.size()) return limit;
    size_t before = spans_[span_].size() - offset_;
    for (size_t index = span_ + 1; index < spans_.size() && before < limit; ++index) {
      if (direct(spans_[index]) && before % kHostPageBytes == 0) return before;
      before += spans_[index].size();
    }
    return limit;
  }
  // Empty once every span is done.
  Span next(size_t bytes) {
    if (span_ == spans_.size()) return {};
    const Span piece = spans_[span_].subspan(offset_, std::min(bytes, spans_[span_].size() - offset_));
    skip(piece.size());
    return piece;
  }
  // `bytes` must lie within the current span.
  void skip(size_t bytes) noexcept {
    offset_ += bytes;
    left_ -= bytes;
    settle();
  }

private:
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

// Moves one chunk, continuing after a short transfer; one that moves nothing fails as an IO error.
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

// Whether `move(begin, bytes)` succeeded for every part, on several cores: one that mostly waits for the drive is
// clocked too low to encipher at its pace.
template <typename Move> bool inParts(size_t bytes, const Move &move) noexcept {
  constexpr size_t kPartBytes = 128 << 10;
  std::atomic<bool> moved{true};
  std::atomic<bool> *const all = &moved;
  const Move *const each = &move;
  ::dispatch_apply((bytes + kPartBytes - 1) / kPartBytes, DISPATCH_APPLY_AUTO, ^(size_t part) {
    const size_t begin = part * kPartBytes;
    if (!(*each)(begin, std::min(kPartBytes, bytes - begin)))
      all->store(false, std::memory_order_relaxed);
  });
  return moved.load(std::memory_order_relaxed);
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

// The record file is a header, then one record per slot: a nonce and, enciphered under it, RecordHead, the segments'
// checksums, the label, a CRC-32C of all that and zeros. An all-zero record is a free slot.
constexpr char kRecordsMagic[8] = {'S', 'P', 'L', 'A', 'S', 'H', 'S', 'F'};
constexpr uint32_t kRecordsVersion = 3;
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
  SlotNonce nonce;
  uint64_t payloadBytes;
};

struct SegmentRun final {
  uint64_t bytes;
  uint64_t count;
};

static_assert(std::endian::native == std::endian::little);
static_assert(std::is_trivially_copyable_v<RecordsHeader> && sizeof(RecordsHeader) == 32);
static_assert(std::is_trivially_copyable_v<RecordHead> && sizeof(RecordHead) == 24);
static_assert(std::is_trivially_copyable_v<SegmentRun> && sizeof(SegmentRun) == 16);

// The header, the tag and the segment runs; its checksum covers all of them.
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
  header.version = kRecordsVersion;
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
  const uint64_t bytes = sizeof(SlotNonce) + sizeof(RecordHead) + segments * sizeof(uint32_t) +
                         uint64_t{labelBytes} + sizeof(uint32_t);
  return (bytes + alignment - 1) / alignment * alignment;
}

off_t recordOffset(uint64_t index, uint64_t recordBytes) {
  return kRecordsHeaderBytes + static_cast<off_t>(index * recordBytes);
}

// Empty without memory for the cipher.
std::vector<std::byte> encodeRecord(const SlotKey &key, uint64_t recordBytes, const SlotRecord &slot) {
  std::vector<std::byte> record(recordBytes);
  const auto nonce = randomBytes<SlotNonce>();
  const RecordHead head{kRecordMagic, slot.nonce, slot.payloadBytes};
  std::ranges::copy(nonce, record.begin());
  const auto rest = std::span(record).subspan(nonce.size());
  size_t written = 0;
  const auto append = [&](std::span<const std::byte> bytes) {
    std::ranges::copy(bytes, rest.subspan(written).begin());
    written += bytes.size();
  };
  append(std::as_bytes(std::span(&head, 1)));
  append(std::as_bytes(std::span(slot.checksums)));
  append(slot.label);
  const uint32_t checksum = crc32c(rest.first(written));
  append(std::as_bytes(std::span(&checksum, 1)));
  return applyCipher(key, nonce, 0, rest, rest.data()) ? record : std::vector<std::byte>{};
}

// Nothing for a free index, a damaged record or one under another key. Deciphers in place. `segmentedBytes` is the
// exact payload size, or zero for up to a slot.
std::optional<SlotRecord> decodeRecord(const SlotKey &key, std::span<std::byte> record, uint32_t index,
                                       uint32_t labelBytes, size_t segments, uint64_t slotBytes,
                                       uint64_t segmentedBytes) {
  SlotNonce nonce;
  std::memcpy(nonce.data(), record.data(), nonce.size());
  const auto rest = record.subspan(nonce.size());
  if (!applyCipher(key, nonce, 0, rest, rest.data()))
    return std::nullopt;
  RecordHead head;
  std::memcpy(&head, rest.data(), sizeof(head));
  if (head.magic != kRecordMagic || !head.payloadBytes || head.payloadBytes > slotBytes ||
      (segmentedBytes && head.payloadBytes != segmentedBytes))
    return std::nullopt;
  std::vector<uint32_t> checksums(segments);
  const auto sums = rest.subspan(sizeof(head), std::as_bytes(std::span(checksums)).size());
  const auto label = rest.subspan(sizeof(head) + sums.size(), labelBytes);
  const size_t covered = sizeof(head) + sums.size() + label.size();
  uint32_t checksum;
  std::memcpy(&checksum, rest.data() + covered, sizeof(checksum));
  if (checksum != crc32c(rest.first(covered)))
    return std::nullopt;
  std::memcpy(checksums.data(), sums.data(), sums.size());
  return SlotRecord{index, head.payloadBytes, std::move(checksums), {label.begin(), label.end()}, head.nonce};
}

// The CRC-32C of each segment of a payload whose bytes are added in order.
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

bool SlotFile::Backing::load(const Slot &slot, uint64_t offset, std::span<std::byte> chunk) const noexcept {
  const off_t start = slotOffset(slot.index_, slotBytes) + static_cast<off_t>(offset);
  const ReadsInFlight::Read listed(path, static_cast<uint64_t>(start), chunk.size());
  return moveChunk(chunk, start, [this](std::byte *data, size_t bytes, off_t at) {
    const auto count = ::pread(descriptor, data, bytes, at);
    if (count > 0)
      budget->read_.fetch_add(count, std::memory_order_relaxed);
    return count;
  }) && applyCipher(key, slot.nonce_, offset, chunk, chunk.data());
}

bool SlotFile::Backing::store(const Slot &slot, uint64_t offset, std::span<const std::byte> chunk,
                              std::span<std::byte> buffer) const noexcept {
  if (!inParts(chunk.size(), [&](size_t begin, size_t bytes) {
        return applyCipher(key, slot.nonce_, offset + begin, chunk.subspan(begin, bytes), buffer.data() + begin);
      })) {
    errno = ENOMEM;
    return false;
  }
  const std::span<const std::byte> enciphered = buffer.first(chunk.size());
  return moveChunk(enciphered, slotOffset(slot.index_, slotBytes) + static_cast<off_t>(offset),
                   [this](const std::byte *data, size_t bytes, off_t at) {
    const auto count = ::pwrite(descriptor, data, bytes, at);
    if (count > 0)
      budget->written_.fetch_add(count, std::memory_order_relaxed);
    return count;
  });
}

bool SlotFile::Backing::returnBlocks(uint64_t offset, uint64_t bytes) noexcept {
  fpunchhole_t hole{0, 0, static_cast<off_t>(offset), static_cast<off_t>(bytes)};
  if (::fcntl(descriptor, F_PUNCHHOLE, &hole) == 0)
    return true;
  reportPunchFailure(errno);
  return false;
}

SlotFile::SlotFile(uint64_t slotBytes, std::shared_ptr<DiskBudget> budget, const Options &options)
    : backing_(std::make_shared<Backing>()) {
  prepare(slotBytes, std::move(budget), options);
  std::string &name = backing_->path;
  name = (std::filesystem::temp_directory_path() / "splash-cache-XXXXXX").string();
  backing_->descriptor = ::mkostemp(name.data(), O_CLOEXEC);
  if (backing_->descriptor < 0)
    throw std::system_error(errno, std::generic_category(), "create slot file");
  if (::unlink(name.c_str()) < 0)
    throw std::system_error(errno, std::generic_category(), "unlink slot file");
  uncache();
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
  // Slots are indexed in 32 bits, and each must start at an offset that an off_t holds.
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
  // Past a file-size limit a write raises SIGXFSZ, which kills the process by default. Ignored, the write fails with
  // EFBIG. A handler that someone installed stays.
  struct sigaction fileSize {};
  if (::sigaction(SIGXFSZ, nullptr, &fileSize) == 0 && fileSize.sa_handler == SIG_DFL)
    std::signal(SIGXFSZ, SIG_IGN);
  buffer_.reset(static_cast<std::byte *>(::operator new(kChunkBytes, std::align_val_t{kHostPageBytes})));
}

void SlotFile::uncache() {
  // Otherwise the kernel would keep the cold tier in RAM as well.
  if (::fcntl(backing_->descriptor, F_NOCACHE, 1) < 0)
    throw std::system_error(errno, std::generic_category(), "uncached slot file");
}

void SlotFile::open(const Persistence &persistence) {
  Backing &backing = *backing_;
  if (!persistence.labelBytes)
    throw std::invalid_argument("a persistent slot file needs a label size");
  backing.persistent = true;
  backing.key = persistence.key;
  backing.labelBytes = persistence.labelBytes;
  backing.recordBytes = recordBytesFor(persistence.labelBytes, backing.segments());
  backing.clearedRecord.assign(backing.recordBytes, std::byte{0});
  const std::vector<std::byte> header =
      recordsHeader(backing.slotBytes, backing.labelBytes, persistence.tag, backing.segmentEnds);
  backing.path = persistence.slots.string();
  backing.descriptor = openPersistent(persistence.slots, "open slot file");
  uncache();
  backing.records = openPersistent(persistence.records, "open slot record file");
  backing.adopting = true;
  const uint64_t recordFileBytes = fileBytes(backing.records, "stat slot record file");
  std::vector<std::byte> found(header.size());
  if (recordFileBytes < uint64_t{kRecordsHeaderBytes} || !readAll(backing.records, found, 0) ||
      found != header) {
    // Written for something else, or new.
    if (::ftruncate(backing.descriptor, 0) < 0 || ::ftruncate(backing.records, 0) < 0 ||
        !writeAll(backing.records, header, 0) ||
        ::ftruncate(backing.records, kRecordsHeaderBytes) < 0)
      throw std::system_error(errno, std::generic_category(), "reset slot file");
    return;
  }
  // A record counts only if its payload's pages lie wholly inside the slot file.
  const uint64_t slotFileBytes = fileBytes(backing.descriptor, "stat slot file");
  const uint64_t recorded = (recordFileBytes - kRecordsHeaderBytes) / backing.recordBytes;
  if (recorded > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error("slot file holds more slots than it can index");
  adopted_.assign(recorded, false);
  // Records past the slot file's end are read too, to report what a file cut short has lost.
  std::vector<std::byte> records(recorded * backing.recordBytes);
  if (!readAll(backing.records, records, kRecordsHeaderBytes))
    throw std::system_error(errno, std::generic_category(), "read slot records");
  CutShort cut{.path = backing.path, .fileBytes = slotFileBytes};
  for (uint64_t index = 0; index < recorded; ++index) {
    const auto record = std::span(records).subspan(index * backing.recordBytes, backing.recordBytes);
    auto slot = decodeRecord(backing.key, record, static_cast<uint32_t>(index), backing.labelBytes, backing.segments(),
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
  if (cut.cut) {
    cutCopies.fetch_add(cut.cut, std::memory_order_relaxed);
    cutShort_ = std::move(cut);
  }
}

SlotFileDamage slotFileDamage() noexcept {
  return {checksumFailures.load(std::memory_order_relaxed), cutCopies.load(std::memory_order_relaxed)};
}

void SlotFile::Free::operator()(std::byte *memory) const noexcept {
  ::operator delete(memory, std::align_val_t{kHostPageBytes});
}

SlotFile::~SlotFile() {
  {
    std::lock_guard lock(backing_->mutex);
    backing_->stopping = true;
    for (auto &work : backing_->work) work.operation->cancel();
  }
  backing_->wake.notify_one();
  worker_.join();
}

uint64_t SlotFile::Slot::bytes() const noexcept { return backing_->slotBytes; }

std::shared_ptr<SlotFile::Slot> SlotFile::acquire(DiskBudget::Draw draw) {
  auto slot = std::shared_ptr<Slot>(new Slot({}, 0));
  std::lock_guard lock(backing_->mutex);
  if (backing_->adopting)
    throw std::logic_error("a persistent slot file acquires slots only after adoption");
  if (backing_->free.empty() && backing_->allocated == std::numeric_limits<uint32_t>::max())
    return {};
  // Allocated before the quota is reserved, so that a failure strands none, and freeing a slot never allocates.
  if (backing_->free.empty()) {
    for (std::vector<uint32_t> *list : {&backing_->free, &backing_->punches}) {
      if (list->capacity() == backing_->allocated)
        list->reserve(std::max<size_t>(1, 2 * list->capacity()));
    }
  }
  if (!backing_->budget->reserve(backing_->slotBytes, draw)) return {};
  uint32_t index;
  if (!backing_->free.empty()) {
    index = backing_->free.back();
    backing_->free.pop_back();
  } else {
    index = backing_->allocated++;
  }
  slot->backing_ = backing_;
  slot->index_ = index;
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

PoolState SlotFile::stagingState(uint64_t bytes, bool held, bool read) const noexcept {
  const bool open = writable() && backing_->budget->admits();
  const bool kept = held && (open || read);
  return {.name = "state_staging",
          .floorBytes = kept ? bytes : 0,
          .currentBytes = held ? bytes : 0,
          .capBytes = open ? bytes : 0,
          .releaseUnitBytes = held && !kept ? bytes : 0,
          .growUnitBytes = !held && takesWrite() ? bytes : 0,
          .rebuildOnly = true};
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

// Runs before the worker takes any operation, so it owns the slots and their blocks.
std::shared_ptr<SlotFile::Slot> SlotFile::adopt(const SlotRecord &record) {
  Backing &backing = *backing_;
  auto slot = std::shared_ptr<Slot>(new Slot({}, 0));
  std::lock_guard lock(backing.mutex);
  if (!backing.adopting)
    throw std::logic_error("slots are adopted only while a persistent slot file opens");
  if (record.index >= adopted_.size() || adopted_[record.index] || !record.payloadBytes ||
      record.payloadBytes > backing.slotBytes || record.checksums.size() != backing.segments())
    throw std::invalid_argument("adopted slot is not one of this file's records");
  // As in acquire(): freeing a slot must never allocate.
  const uint32_t allocated = std::max(backing.allocated, record.index + 1);
  for (std::vector<uint32_t> *list : {&backing.free, &backing.punches})
    list->reserve(allocated);
  adopted_[record.index] = true;
  backing.allocated = allocated;
  backing.budget->used_.fetch_add(backing.slotBytes, std::memory_order_relaxed);
  backing.back(record.index);
  slot->backing_ = backing_;
  slot->index_ = record.index;
  slot->payloadBytes_ = record.payloadBytes;
  slot->nonce_ = record.nonce;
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
    // Slots not adopted go back to the volume. A failure only leaves blocks and records.
    const std::vector<std::byte> cleared(kChunkBytes);
    uint64_t kept = 0;
    for (uint32_t begin = 0; begin < backing.allocated;) {
      if (adopted_[begin]) {
        const uint64_t start = uint64_t{begin} * backing.slotBytes;
        if (start > kept)
          static_cast<void>(backing.returnBlocks(kept, start - kept));
        kept = start + backing.slotBytes;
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
        const auto record = encodeRecord(backing.key, backing.recordBytes,
                                         {slot->index_, slot->payloadBytes_, slot->checksums_, label, slot->nonce_});
        return !record.empty() && writeAll(backing.records, record, recordOffset(slot->index_, backing.recordBytes));
      },
      {}));
}

std::shared_ptr<SlotFile::Operation> SlotFile::synchronize() {
  return submit(
      [backing = backing_](std::span<std::byte>, const std::atomic<bool> &) {
        // F_FULLFSYNC also flushes the drive's cache, which holds the slots' writes, so the slot file needs only fsync.
        return !backing->persistent ||
               (::fsync(backing->descriptor) == 0 && ::fcntl(backing->records, F_FULLFSYNC) == 0);
      },
      {});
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
    // Freed before the operation reports, so that a waiter wakes to a worker that holds nothing of it.
    work.run = {};
    {
      std::lock_guard lock(work.operation->mutex_);
      work.operation->success_ = success;
      work.operation->done_.store(true, std::memory_order_release);
    }
    work.operation->wake_.notify_all();
    // A completion that throws must not end the worker.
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
  // The record goes first: after a crash between the two, the next process frees the slot.
  if (backing.persistent)
    static_cast<void>(writeAll(backing.records, backing.clearedRecord,
                               recordOffset(index, backing.recordBytes)));
  if (!backing.returnBlocks(uint64_t{index} * backing.slotBytes, backing.slotBytes))
    return;
  backing.budget->file_.fetch_sub(backing.slotBytes, std::memory_order_relaxed);
  backing.backed[index] = false;
  backing.released(index);
}

// Every pwrite and pread is an aligned range of the slot. A payload is zeroed to the end of its last host page; the
// slot past that stays unwritten.
std::shared_ptr<SlotFile::Operation> SlotFile::write(
    std::shared_ptr<Slot> slot, std::vector<std::span<const std::byte>> source,
    std::function<void()> completion) {
  const uint64_t payloadBytes = totalBytes(source);
  if (!slot || slot->backing_ != backing_ || payloadBytes > backing_->slotBytes ||
      (!backing_->segmentEnds.empty() && payloadBytes != backing_->segmentEnds.back()))
    throw std::invalid_argument("slot write does not match this file's slots");
  if (!writable())
    return nullptr;
  slot->returnsBlocks_ = true;
  auto operation = submit([slot, source = std::move(source), payloadBytes](std::span<std::byte> buffer,
                                                                          const std::atomic<bool> &cancelled) {
    Backing &backing = *slot->backing_;
    const uint64_t start = uint64_t{slot->index_} * backing.slotBytes;
    // A chunk waits, for a bounded time, while a decode step's reads run, unless a read of this file waits behind it.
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
    slot->nonce_ = randomBytes<SlotNonce>();
    std::optional<SegmentChecksums> checksums;
    if (backing.persistent)
      checksums.emplace(backing.segmentEnds);
    Pieces pieces(source);
    for (uint64_t done = 0, end = slotBytesFor(payloadBytes); done < end;) {
      if (cancelled.load(std::memory_order_relaxed)) return false;
      if (!done)
        backing.back(slot->index_);
      std::span<const std::byte> chunk = pieces.directRun();
      if (!chunk.empty()) {
        chunk = chunk.first(kChunkBytes);
        pieces.skip(kChunkBytes);
        if (checksums)
          checksums->add(chunk);
      } else {
        const auto gathered = buffer.first(
            pieces.gatherBytes(std::min<uint64_t>(buffer.size(), end - done)));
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
      defer();
      if (!backing.store(*slot, done, chunk, buffer)) {
        // A full volume may have room again later, so only other errors stop the file.
        if (errno == ENOSPC || errno == EDQUOT)
          backing.budget->reportFull();
        else if (const int error = errno; !backing.failed.exchange(true, std::memory_order_relaxed)) {
          backing.budget->stopped_.store(true, std::memory_order_relaxed);
          reportWriteFailure(error);
        }
        return false;
      }
      backing.stored(start + done, chunk.size());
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
    // The first read of an adopted slot must cover its whole payload, to check it against the record.
    const uint64_t bytes = totalBytes(destination);
    const uint64_t stored = slotBytesFor(slot->payloadBytes_);
    const bool verify = slot->verify_.load(std::memory_order_relaxed);
    if (bytes > stored || (verify && bytes != slot->payloadBytes_)) return false;
    std::optional<SegmentChecksums> checksums;
    if (verify)
      checksums.emplace(backing.segmentEnds);
    Pieces pieces(destination);
    uint64_t done = 0;
    const auto load = [&](std::span<std::byte> chunk) {
      return inParts(chunk.size(), [&](size_t begin, size_t size) {
        return !cancelled.load(std::memory_order_relaxed) &&
               backing.load(*slot, done + begin, chunk.subspan(begin, size));
      });
    };
    while (!pieces.done()) {
      if (const auto run = pieces.directRun(); !run.empty()) {
        const auto chunk = run.first(run.size() / kChunkBytes * kChunkBytes);
        if (!load(chunk)) return false;
        if (checksums)
          checksums->add(chunk);
        pieces.skip(chunk.size());
        done += chunk.size();
        continue;
      }
      const auto chunk = buffer.first(
          pieces.gatherBytes(std::min<uint64_t>(buffer.size(), stored - done)));
      if (!load(chunk)) return false;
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

// Runs beside the worker. Aligned units let an uncached file read at the drive's full rate.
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
  // An adopted slot's bytes count only once every segment they lie in matches.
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
  if (!backing.load(slot, from, buffer.first(to - from)))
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
