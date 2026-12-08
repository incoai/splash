#pragma once

#include "AwakeClock.hpp"
#include "model/SlotFile.hpp"
#include "ops/Q4KvCodec.hpp"
#include "ops/VideoToolboxKvCodec.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>

namespace splash::model {

// Persistent variable-size cold KV store backed by Apple's hardware VideoToolbox
// 10-bit HEVC codec. Uses a bounded worker pool with per-worker reusable hardware
// encoder/decoder sessions, APFS hole punching on slot release, and atomic record
// persistence compatible with CacheDirectory adoption across restarts.
class CompressedKvStore final {
public:
  enum class Codec : uint8_t { Hevc10, Q4 };
  static constexpr uint32_t kMaxPendingWrites = 64;
  static constexpr uint32_t kMaxPendingRestores = 4096;
  static constexpr uint32_t kEncodeWorkers = 2;
  static constexpr uint32_t kDecodeWorkers = 4;
  static constexpr uint32_t kDecodeBatchSize = 16;

  struct Persistence final {
    std::filesystem::path blobPath;
    std::filesystem::path recordsPath;
    std::vector<std::byte> tag;
    uint32_t labelBytes = 0;
  };

  struct Record final {
    uint64_t slotId = 0;
    std::vector<std::byte> label;
    uint64_t blobOffset = 0;
    uint32_t compressedBytes = 0;
    uint32_t alignedBytes = 0;
    uint64_t rawBytes = 0;
  };

  struct Stats final {
    uint64_t compressedWrites = 0;
    uint64_t compressedRestores = 0;
    uint64_t indexOnlyRestores = 0;
    uint64_t totalRawBytes = 0;
    uint64_t totalCompressedBytes = 0;
    uint64_t liveSlots = 0;
    uint64_t liveCompressedBytes = 0;
  };

  struct Operation final {
    std::atomic<bool> done{false};
    std::atomic<bool> ready{false};
    std::atomic<bool> success{false};
    std::function<void()> completion;
  };

  struct Slot final {
    uint64_t id = 0;
    uint64_t quotaBytes = 0;
    uint64_t blobOffset = 0;
    uint32_t compressedBytes = 0;
    uint32_t alignedBytes = 0;
    uint64_t rawBytes = 0;
    bool landed = false;
    bool freed = false;
    bool budgetReleased = false;
    std::vector<std::byte> label;
    CompressedKvStore *owner = nullptr;
    std::shared_ptr<DiskBudget> budget;
    mutable std::mutex mu;

    ~Slot();
  };

  CompressedKvStore(kv::Layout layout, kv::VideoToolboxKvConfig codecConfig, uint64_t slotQuotaBytes,
                    std::shared_ptr<DiskBudget> budget, std::optional<Persistence> persistence = std::nullopt,
                    Codec codec = Codec::Hevc10);
  ~CompressedKvStore();

  CompressedKvStore(const CompressedKvStore &) = delete;
  CompressedKvStore &operator=(const CompressedKvStore &) = delete;

  [[nodiscard]] bool persistent() const noexcept { return persistence_.has_value(); }
  [[nodiscard]] bool writable() const noexcept { return writable_.load(std::memory_order_acquire); }
  [[nodiscard]] uint64_t slotQuotaBytes() const noexcept { return slotQuotaBytes_; }
  [[nodiscard]] uint64_t fileBytes() const noexcept;
  [[nodiscard]] bool canEncode() const noexcept;
  [[nodiscard]] bool canDecode(uint32_t extra = 0) const noexcept;

  [[nodiscard]] std::vector<Record> records() const;
  [[nodiscard]] std::shared_ptr<Slot> adopt(const Record &record);
  void finishAdoption();

  [[nodiscard]] std::shared_ptr<Slot> acquire(DiskBudget::Draw draw);
  void label(const std::shared_ptr<Slot> &slot, std::vector<std::byte> label);
  void release(const std::shared_ptr<Slot> &slot);

  struct DecodeTask final {
    std::shared_ptr<Slot> slot;
    bool indexOnly = false;
    std::function<void(const kv::KvBatchInput &, const std::vector<std::vector<std::byte>> &)> scatter;
    std::shared_ptr<Operation> op;
  };

  [[nodiscard]] std::shared_ptr<Operation> enqueueEncode(std::shared_ptr<Slot> slot, kv::KvBatchInput batch,
                                                         std::function<void()> completion);
  [[nodiscard]] bool enqueueDecode(
      std::shared_ptr<Slot> slot, bool indexOnly,
      std::function<void(const kv::KvBatchInput &, const std::vector<std::vector<std::byte>> &)> scatter,
      std::shared_ptr<Operation> op);
  // Enqueues an entire batch under a single lock and wakes all decode workers once.
  // Any tasks beyond kMaxPendingRestores are immediately marked failed + ready.
  void enqueueDecodeBatch(std::vector<DecodeTask> tasks);

  // Retires completed operations on the engine thread, marking them ready.
  void poll();

  // Stops accepting writes and waits up to drainEnd for in-flight encodes.
  void seal(AwakeClock::time_point drainEnd = {});
  // Flushes blob data and atomically writes the persistent records table.
  [[nodiscard]] bool synchronize();

  [[nodiscard]] Stats stats() const;

private:
  struct EncodeTask final {
    std::shared_ptr<Slot> slot;
    kv::KvBatchInput batch;
    std::shared_ptr<Operation> op;
  };

  struct FreeRange final {
    uint64_t offset = 0;
    uint32_t alignedBytes = 0;
  };

  void encodeWorkerLoop();
  void decodeWorkerLoop();
  void loadPersistentRecords();
  uint64_t allocateBlobSpace(uint32_t alignedBytes);
  void freeBlobSpace(uint64_t offset, uint32_t alignedBytes);
  void releaseSlotInternal(Slot &slot) noexcept;

  kv::Layout layout_;
  kv::VideoToolboxKvConfig codecConfig_;
  Codec codecKind_ = Codec::Hevc10;
  uint64_t slotQuotaBytes_ = 0;
  std::shared_ptr<DiskBudget> budget_;
  std::optional<Persistence> persistence_;

  int blobFd_ = -1;
  std::atomic<bool> writable_{true};
  std::atomic<uint64_t> nextSlotId_{1};
  std::atomic<uint32_t> pendingWrites_{0};
  std::atomic<uint32_t> pendingRestores_{0};

  mutable std::mutex blobMu_;
  uint64_t blobEnd_ = 0;
  std::vector<FreeRange> freeRanges_;
  std::unordered_map<uint64_t, std::weak_ptr<Slot>> liveSlots_;
  std::vector<Record> pendingAdopt_;
  std::unordered_map<uint64_t, bool> adoptedIds_;

  mutable std::mutex encMu_;
  std::condition_variable encCv_;
  std::condition_variable drainCv_;
  std::deque<EncodeTask> encQueue_;
  bool encStopping_ = false;
  uint32_t activeEncodes_ = 0;

  mutable std::mutex decMu_;
  std::condition_variable decCv_;
  std::deque<DecodeTask> decQueue_;
  bool decStopping_ = false;

  mutable std::mutex doneMu_;
  std::vector<std::shared_ptr<Operation>> completedOps_;

  mutable std::mutex statsMu_;
  Stats stats_;

  std::vector<std::thread> encodeWorkers_;
  std::vector<std::thread> decodeWorkers_;
};

} // namespace splash::model
