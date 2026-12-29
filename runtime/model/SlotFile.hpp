#pragma once

#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "model/ElasticPool.hpp"
#include "model/SlotCipher.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

namespace splash::model {

// The disk quota and the optional write budget of one cache tier, shared by every slot file of the tier. The write
// budget belongs to the engine thread; slots may be released on any thread.
class DiskBudget final {
public:
  // Milliseconds; must not throw. The engine schedules its wake-ups on the same clock.
  using Clock = std::function<double()>;

  explicit DiskBudget(uint64_t capacityBytes, Clock clock = {})
      : capacity_(capacityBytes), limit_(capacityBytes), activeLimit_(capacityBytes),
        clock_(clock ? std::move(clock) : Clock(awakeMilliseconds)) {}
  [[nodiscard]] uint64_t capacityBytes() const noexcept { return capacity_; }
  // What the tier may hold now, at most the quota. Live slots can exceed it until the cache gives copies up.
  [[nodiscard]] uint64_t limitBytes() const noexcept {
    return limit_.load(std::memory_order_relaxed);
  }
  void setLimitBytes(uint64_t bytes) noexcept {
    limit_.store(std::min(bytes, capacity_), std::memory_order_relaxed);
  }
  // What the volume had available when it was last measured; zero before.
  [[nodiscard]] uint64_t volumeAvailableBytes() const noexcept {
    return volumeAvailable_.load(std::memory_order_relaxed);
  }
  void setVolumeAvailableBytes(uint64_t bytes) noexcept {
    volumeAvailable_.store(bytes, std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t usedBytes() const noexcept {
    return used_.load(std::memory_order_relaxed);
  }

  // K/V that requests hold or committed to write may use more of the volume than cached copies may.
  [[nodiscard]] uint64_t activeLimitBytes() const noexcept {
    return activeLimit_.load(std::memory_order_relaxed);
  }
  void setActiveLimitBytes(uint64_t bytes) noexcept {
    activeLimit_.store(std::min(bytes, capacity_), std::memory_order_relaxed);
  }
  // Locks quota for a Spill request's pages; `heldBytes` are the copies of K/V that requests hold. Engine thread.
  [[nodiscard]] bool commit(uint64_t bytes, uint64_t heldBytes) noexcept {
    const uint64_t limit = activeLimitBytes(), committed = committedBytes();
    if (heldBytes > limit || committed > limit - heldBytes || bytes > limit - heldBytes - committed)
      return false;
    committed_.store(committed + bytes, std::memory_order_relaxed);
    return true;
  }
  // Engine thread.
  void uncommit(uint64_t bytes) noexcept { committed_.fetch_sub(bytes, std::memory_order_relaxed); }
  [[nodiscard]] uint64_t committedBytes() const noexcept {
    return committed_.load(std::memory_order_relaxed);
  }
  // A cached copy draws on the limit. A committed page moves its bytes from committed to used within the active
  // limit, on the engine thread only.
  enum class Draw : uint8_t { Cache, Commitment };
  [[nodiscard]] bool reserve(uint64_t bytes, Draw draw = Draw::Cache) noexcept {
    const bool committed = draw == Draw::Commitment;
    if (committed && bytes > committedBytes())
      return false;
    const uint64_t limit = committed ? activeLimitBytes() : limitBytes();
    uint64_t used = used_.load(std::memory_order_relaxed);
    do {
      // Adopted slots, or a limit that fell, may leave more in use than it.
      if (used > limit || bytes > limit - used)
        return false;
    } while (!used_.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed));
    if (committed)
      uncommit(bytes);
    return true;
  }
  void release(uint64_t bytes) noexcept { used_.fetch_sub(bytes, std::memory_order_relaxed); }

  // bytesPerDay on average, and at most a quarter of a day's at once. Until this is called every write passes.
  void setWriteBudget(uint64_t bytesPerDay) {
    refillPerMillisecond_ = static_cast<double>(bytesPerDay) / kDayMilliseconds;
    burstBytes_ = static_cast<double>(bytesPerDay) / 4.0;
    balance_ = burstBytes_;
    balanceTime_ = clock_();
    spent_ = false;
  }
  // An overdrawn budget stays closed until it has refilled to kReopenShare. Engine thread.
  [[nodiscard]] bool admits() const noexcept {
    return !refillPerMillisecond_ || writeBudgetAt(clock_()) >= 0.0;
  }
  // While Spill requests still have `outstandingBytes` to write, which pass whatever the balance. Engine thread.
  [[nodiscard]] bool admitsSpill(uint64_t outstandingBytes) const noexcept {
    return !refillPerMillisecond_ || balanceAt(clock_()) >= static_cast<double>(outstandingBytes);
  }
  // When admitsSpill(outstandingBytes) holds again, on the budget's clock; empty while it holds now.
  [[nodiscard]] std::optional<double> admitsSpillAt(uint64_t outstandingBytes) const noexcept {
    if (admitsSpill(outstandingBytes))
      return std::nullopt;
    const double now = clock_();
    return now + (static_cast<double>(outstandingBytes) - balanceAt(now)) / refillPerMillisecond_;
  }
  // What the next cache write may take now; negative while none may start, zero without a budget.
  [[nodiscard]] int64_t writeBudgetBytes() const noexcept {
    return refillPerMillisecond_ ? static_cast<int64_t>(writeBudgetAt(clock_())) : 0;
  }

  // Over the last hour and the last day, in the host pages stored, exact to a minute. Engine thread.
  struct WriteRate final {
    uint64_t hourBytes = 0;
    uint64_t dayBytes = 0;
  };
  [[nodiscard]] WriteRate writeRate() const noexcept {
    const uint64_t minute = minuteAt(clock_());
    return {chargedWithin(kHourMinutes, minute), chargedWithin(kDayMinutes, minute)};
  }

  // A worker reports a write that found the volume full; the engine takes the report when it measures the volume.
  void reportFull() noexcept { full_.store(true, std::memory_order_relaxed); }
  [[nodiscard]] bool fullReported() const noexcept {
    return full_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] bool takeFullReport() noexcept {
    return full_.exchange(false, std::memory_order_relaxed);
  }
  // A file of the tier takes no more writes.
  [[nodiscard]] bool writesStopped() const noexcept {
    return stopped_.load(std::memory_order_relaxed);
  }
  // Cumulative bytes accepted by file IO, partial and cancelled work included; not the drive's physical traffic.
  [[nodiscard]] uint64_t readBytes() const noexcept {
    return read_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t writtenBytes() const noexcept {
    return written_.load(std::memory_order_relaxed);
  }
  // Bytes the tier's files hold on disk; where blocks could not be returned, the most their range may hold.
  [[nodiscard]] uint64_t fileBytes() const noexcept {
    return file_.load(std::memory_order_relaxed);
  }
  // Cumulative microseconds the files' writes waited for reads that a step waits for.
  [[nodiscard]] uint64_t writesDeferredMicroseconds() const noexcept {
    return deferred_.load(std::memory_order_relaxed);
  }

private:
  friend class SlotFile;
  static constexpr double kDayMilliseconds = 86'400'000.0;
  // An overdrawn budget reopens at this share of its burst, so that it reopens for more than one write.
  static constexpr double kReopenShare = 1.0 / 8.0;

  static constexpr double kMinuteMilliseconds = 60'000.0;
  static constexpr uint64_t kHourMinutes = 60;
  static constexpr uint64_t kDayMinutes = 1440;

  [[nodiscard]] double balanceAt(double now) const noexcept {
    return std::min(burstBytes_, balance_ + refillPerMillisecond_ * (now - balanceTime_));
  }
  // Negative while no cache write may start, by what the balance lacks of its reopening level.
  [[nodiscard]] double writeBudgetAt(double now) const noexcept {
    const double balance = balanceAt(now), reopen = burstBytes_ * kReopenShare;
    return spent_ && balance < reopen ? balance - reopen : balance;
  }
  [[nodiscard]] static uint64_t minuteAt(double now) noexcept {
    return static_cast<uint64_t>(now / kMinuteMilliseconds);
  }
  // Skips the minutes since the last charge: their places still hold what was charged a day before them.
  [[nodiscard]] uint64_t chargedWithin(uint64_t minutes, uint64_t minute) const noexcept {
    uint64_t bytes = 0;
    for (uint64_t ago = minute - chargedMinute_; ago < minutes && ago <= minute; ++ago)
      bytes += charged_[(minute - ago) % kDayMinutes];
    return bytes;
  }
  // `bytes` counts the host pages a write stores.
  void charge(uint64_t bytes) noexcept {
    const double now = clock_();
    const uint64_t minute = minuteAt(now);
    // The minutes since the last charge took nothing.
    for (uint64_t idle = chargedMinute_ + 1; idle <= minute && idle - chargedMinute_ <= kDayMinutes; ++idle)
      charged_[idle % kDayMinutes] = 0;
    chargedMinute_ = minute;
    charged_[minute % kDayMinutes] += bytes;
    if (!refillPerMillisecond_)
      return;
    // A write at the reopening level ends an overdrawn spell; one that overdraws the budget starts the next.
    spent_ = writeBudgetAt(now) < 0.0;
    balance_ = balanceAt(now) - static_cast<double>(bytes);
    balanceTime_ = now;
    spent_ = spent_ || balance_ < 0.0;
  }

  uint64_t capacity_;
  std::atomic<uint64_t> limit_;
  std::atomic<uint64_t> activeLimit_;
  std::atomic<uint64_t> volumeAvailable_{0};
  std::atomic<uint64_t> used_{0};
  std::atomic<uint64_t> committed_{0};
  std::atomic<uint64_t> read_{0};
  std::atomic<uint64_t> written_{0};
  std::atomic<uint64_t> file_{0};
  std::atomic<uint64_t> deferred_{0};
  std::atomic<bool> full_{false};
  std::atomic<bool> stopped_{false};
  // The write budget, on the engine thread; none while the refill is zero.
  Clock clock_;
  double refillPerMillisecond_ = 0.0;
  double burstBytes_ = 0.0;
  double balance_ = 0.0;
  double balanceTime_ = 0.0;
  // Overdrawn since the balance was last at the level it reopens at.
  bool spent_ = false;
  // The write rate, on the engine thread: each minute's charge, at the minute's number modulo kDayMinutes.
  std::array<uint64_t, kDayMinutes> charged_{};
  uint64_t chargedMinute_ = 0;
};

// From an earlier process: the payload's size, the CRC-32C of each of its segments and its writer's label.
struct SlotRecord final {
  uint32_t index = 0;
  uint64_t payloadBytes = 0;
  std::vector<uint32_t> checksums;
  std::vector<std::byte> label;
  SlotNonce nonce{};
};

// Fixed-size slots in one file, bounded by a disk budget and served by one IO worker in submission order. Callers
// keep the memory an operation moves alive until it is ready. A slot is readable only after one complete write.
// All but the header of the records is enciphered, in a temporary file under a key that only its memory holds.
class SlotFile final {
  struct Backing;

public:
  // A file written for another tag, slot size or label size is emptied when it opens; one under another key holds no
  // records.
  struct Persistence final {
    std::filesystem::path slots;
    std::filesystem::path records;
    SlotKey key;
    std::vector<std::byte> tag;
    uint32_t labelBytes = 0;
  };

  // What a write of the payload stores: whole host pages, zeros to the end of the last.
  [[nodiscard]] static constexpr uint64_t slotBytesFor(uint64_t payloadBytes) noexcept {
    return alignUp(payloadBytes);
  }

  struct Options final {
    // The byte lengths of a payload's consecutive segments; a persistent file keeps a CRC-32C of each. With fewer
    // than two the whole payload, of any size, is one segment; otherwise a write stores exactly their sum.
    std::vector<uint64_t> segments;
    // While true, a write's next chunk waits, at most kWriteDeferral, for reads that a step waits for. It runs on
    // the worker but may be destroyed on any thread, so it must own nothing that forbids that.
    std::function<bool()> deferWrites;
  };
  // The longest a write's chunk waits for reads.
  static constexpr std::chrono::milliseconds kWriteDeferral{2};

  class Slot final {
  public:
    ~Slot();
    Slot(const Slot &) = delete;
    Slot &operator=(const Slot &) = delete;
    // Unique in the process. A slot is written once while held, so the id names the bytes of one write.
    [[nodiscard]] uint64_t id() const noexcept { return id_; }
    [[nodiscard]] uint64_t bytes() const noexcept;

  private:
    friend class SlotFile;
    Slot(std::shared_ptr<Backing> backing, uint32_t index);
    std::shared_ptr<Backing> backing_;
    uint32_t index_;
    uint64_t id_;
    // Set by the worker once a write landed. readAt reads it on other threads, and then finds the fields below valid.
    std::atomic<bool> written_{false};
    // Reads of an adopted slot are checked against `checksums_`, one per segment, while `verify_` holds. The first
    // read that matched the whole payload clears it.
    uint64_t payloadBytes_ = 0;
    SlotNonce nonce_{};
    std::vector<uint32_t> checksums_;
    mutable std::atomic<bool> verify_{false};
    // A read failed its checksums, which the log says once.
    mutable std::atomic<bool> damaged_{false};
    // Set when a write is submitted, because even a failed one may have taken blocks to return.
    bool returnsBlocks_ = false;
  };

  class Operation final {
  public:
    [[nodiscard]] bool ready() const noexcept;
    [[nodiscard]] bool wait();
    void cancel() noexcept { cancelled_.store(true, std::memory_order_relaxed); }
    // Stops the operation and waits until the worker has let go of its memory, which the owner may then free.
    void drain() {
      cancel();
      static_cast<void>(wait());
    }

  private:
    friend class SlotFile;
    std::atomic<bool> cancelled_{false};
    std::atomic<bool> done_{false};
    bool success_ = false;
    std::mutex mutex_;
    std::condition_variable wake_;
  };

  // A temporary file, gone with the process. The budget must hold at least one slot. Constructing any file makes the
  // process ignore SIGXFSZ, so that a file-size limit fails a write instead of killing it.
  SlotFile(uint64_t slotBytes, std::shared_ptr<DiskBudget> budget, const Options &options = {});
  // A persistent file. It takes no slot of its own until finishAdoption().
  SlotFile(uint64_t slotBytes, std::shared_ptr<DiskBudget> budget,
           const Persistence &persistence, const Options &options = {});
  ~SlotFile();
  SlotFile(const SlotFile &) = delete;
  SlotFile &operator=(const SlotFile &) = delete;
  // Null when the budget has no room for a slot.
  [[nodiscard]] std::shared_ptr<Slot> acquire(DiskBudget::Draw draw = DiskBudget::Draw::Cache);
  [[nodiscard]] uint64_t slotBytes() const noexcept;
  // False once a write has failed for another reason than a full volume; complete slots stay readable.
  [[nodiscard]] bool writable() const noexcept;
  // The file is writable, the limit holds a slot and the write budget admits it. Engine thread.
  [[nodiscard]] bool takesWrite() const noexcept;
  // The staging buffer as an elastic pool: `held` now, `read` by a write in flight. It is given back only where no
  // write starts for long, not for a limit that holds no slot, which may soon grow again.
  [[nodiscard]] PoolState stagingState(uint64_t bytes, bool held, bool read) const noexcept;
  [[nodiscard]] bool persistent() const noexcept;
  // The bytes the file and its records take on their volume; zero when they cannot be measured.
  [[nodiscard]] uint64_t allocatedBytes() const noexcept;

  // The slots earlier processes left in a persistent file, as read when it opened.
  [[nodiscard]] const std::vector<SlotRecord> &records() const noexcept { return records_; }
  // A persistent file found shorter than its records reach as it opened. records() leaves out the `cut` of its
  // `records` that lay past the end.
  struct CutShort final {
    std::string path;
    uint64_t fileBytes = 0;
    uint64_t reachBytes = 0;
    uint32_t records = 0;
    uint32_t cut = 0;
  };
  [[nodiscard]] const std::optional<CutShort> &cutShort() const noexcept { return cutShort_; }
  // Takes back the slot a record names, before finishAdoption(). It counts against the budget even past the quota.
  // Its reads fail unless what they cover matches the record.
  [[nodiscard]] std::shared_ptr<Slot> adopt(const SlotRecord &record);
  // Frees what was not adopted. A persistent file must be past it before acquire().
  void finishAdoption();
  // Once the write submitted before it has landed. A temporary file ignores it.
  void label(std::shared_ptr<Slot> slot, std::vector<std::byte> label);
  [[nodiscard]] std::shared_ptr<Operation> synchronize();
  // Slots dropped from now on keep their blocks and records for the next process. Punches stop at the earliest end.
  void seal(AwakeClock::time_point punchesEnd = AwakeClock::time_point::max()) noexcept;
  // Stores the spans from the slot's start and charges the write budget at once. The spans stay valid until the
  // operation is ready. Null once the file accepts no writes.
  [[nodiscard]] std::shared_ptr<Operation> write(
      std::shared_ptr<Slot> slot, std::vector<std::span<const std::byte>> source,
      std::function<void()> completion);
  // Fills the spans from the slot's start; they stay valid until the operation is ready. Until a read has verified an
  // adopted slot, the spans must hold exactly its payload.
  [[nodiscard]] std::shared_ptr<Operation> read(
      std::shared_ptr<Slot> slot, std::vector<std::span<std::byte>> destination,
      std::function<void()> completion);
  // Reads on the calling thread into 4 KiB-aligned memory; a buffer of slotBytes() always suffices. Nothing on any
  // failure. The caller holds the slot, and no write of it may run meanwhile.
  [[nodiscard]] std::optional<std::span<const std::byte>>
  readAt(const Slot &slot, uint64_t offset, uint64_t bytes, std::span<std::byte> buffer) const noexcept;

private:
  // Runs on the worker, moving the slot straight or through the worker's buffer.
  using Run = std::function<bool(std::span<std::byte>, const std::atomic<bool> &)>;
  struct Work {
    std::shared_ptr<Operation> operation;
    Run run;
    std::function<void()> completion;
    // The writes ahead of a read hold back for no other reads.
    bool read = false;
  };
  struct Free {
    void operator()(std::byte *memory) const noexcept;
  };
  [[nodiscard]] std::shared_ptr<Operation> submit(Run run, std::function<void()> completion,
                                                  bool read = false);
  // What both constructors share before the file opens. Each must start the worker last.
  void prepare(uint64_t slotBytes, std::shared_ptr<DiskBudget> budget, const Options &options);
  void uncache();
  // Reads the file's records, or empties it when it was written for something else.
  void open(const Persistence &persistence);
  void run();
  // Worker only. The slot's record must be cleared before its blocks go back.
  void punchHole(uint32_t index) noexcept;
  // Holds the worker's queue too, so that a slot freed on any thread can queue the return of its blocks.
  std::shared_ptr<Backing> backing_;
  // The worker's own, aligned for uncached IO: chunks that cannot move straight go through it.
  std::unique_ptr<std::byte, Free> buffer_;
  std::thread worker_;
  std::vector<SlotRecord> records_;
  std::optional<CutShort> cutShort_;
  // Until finishAdoption(): whether the record at each index was adopted.
  std::vector<bool> adopted_;
};

// Copies that failed their checksums, and records past the end of a file cut short.
struct SlotFileDamage final {
  uint64_t checksumFailures = 0;
  uint64_t cutCopies = 0;
};
[[nodiscard]] SlotFileDamage slotFileDamage() noexcept;

} // namespace splash::model
