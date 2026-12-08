#include "model/CompressedKvStore.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>

namespace splash::model {
namespace {

constexpr uint32_t kRecordsMagic = 0x52544B56u; // "VKTR"
constexpr uint32_t kRecordsVersion = 1;
constexpr uint32_t kBlockAlign = 4096;

uint32_t alignUp(uint32_t bytes) noexcept { return (bytes + kBlockAlign - 1u) & ~(kBlockAlign - 1u); }

uint32_t crc32Bytes(const uint8_t *data, size_t size) noexcept {
  uint32_t c = ~0u;
  size_t i = 0;
#if defined(__ARM_FEATURE_CRC32)
  for (; i + 8 <= size; i += 8) {
    uint64_t v = 0;
    std::memcpy(&v, data + i, 8);
    c = __crc32d(c, v);
  }
  for (; i < size; ++i)
    c = __crc32b(c, data[i]);
#else
  for (; i < size; ++i) {
    c ^= data[i];
    for (int b = 0; b < 8; ++b)
      c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
  }
#endif
  return ~c;
}

bool pwriteAll(int fd, const void *buf, size_t size, uint64_t offset) noexcept {
  const auto *p = static_cast<const uint8_t *>(buf);
  size_t done = 0;
  while (done < size) {
    const ssize_t n = ::pwrite(fd, p + done, size - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return false;
    }
    if (n == 0)
      return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

bool preadAll(int fd, void *buf, size_t size, uint64_t offset) noexcept {
  auto *p = static_cast<uint8_t *>(buf);
  size_t done = 0;
  while (done < size) {
    const ssize_t n = ::pread(fd, p + done, size - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return false;
    }
    if (n == 0)
      return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

bool writeAllFd(int fd, const void *buf, size_t size) noexcept {
  const auto *p = static_cast<const uint8_t *>(buf);
  size_t done = 0;
  while (done < size) {
    const ssize_t n = ::write(fd, p + done, size - done);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return false;
    }
    if (n == 0)
      return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

struct RecordsHeader final {
  uint32_t magic;
  uint32_t version;
  uint32_t tagBytes;
  uint32_t labelBytes;
  uint32_t recordCount;
  uint32_t crc32;
};

struct DiskRecordEntry final {
  uint64_t slotId;
  uint64_t blobOffset;
  uint32_t compressedBytes;
  uint32_t alignedBytes;
  uint64_t rawBytes;
};

} // namespace

CompressedKvStore::Slot::~Slot() {
  if (owner)
    owner->releaseSlotInternal(*this);
}

CompressedKvStore::CompressedKvStore(kv::Layout layout, kv::VideoToolboxKvConfig codecConfig, uint64_t slotQuotaBytes,
                                     std::shared_ptr<DiskBudget> budget, std::optional<Persistence> persistence,
                                     Codec codec)
    : layout_(layout),
      codecConfig_(codecConfig),
      codecKind_(codec),
      slotQuotaBytes_(slotQuotaBytes),
      budget_(std::move(budget)),
      persistence_(std::move(persistence)) {
  if (persistence_) {
    blobFd_ = ::open(persistence_->blobPath.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (blobFd_ < 0)
      throw std::runtime_error("CompressedKvStore: failed to open persistent blob " + persistence_->blobPath.string());
    loadPersistentRecords();
  } else {
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    std::string tmpl = (dir / "splash-kv-cold-XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    blobFd_ = ::mkstemp(buf.data());
    if (blobFd_ < 0)
      throw std::runtime_error("CompressedKvStore: failed to create temporary blob");
    // Unlink immediately so the OS reclaims blocks even on unclean termination.
    ::unlink(buf.data());
    ::fcntl(blobFd_, F_SETFD, FD_CLOEXEC);
  }

  encodeWorkers_.reserve(kEncodeWorkers);
  for (uint32_t i = 0; i < kEncodeWorkers; ++i)
    encodeWorkers_.emplace_back(&CompressedKvStore::encodeWorkerLoop, this);

  decodeWorkers_.reserve(kDecodeWorkers);
  for (uint32_t i = 0; i < kDecodeWorkers; ++i)
    decodeWorkers_.emplace_back(&CompressedKvStore::decodeWorkerLoop, this);
}

CompressedKvStore::~CompressedKvStore() {
  {
    std::lock_guard lock(encMu_);
    writable_.store(false, std::memory_order_release);
    encStopping_ = true;
  }
  encCv_.notify_all();
  {
    std::lock_guard lock(decMu_);
    decStopping_ = true;
  }
  decCv_.notify_all();

  for (auto &t : encodeWorkers_) {
    if (t.joinable())
      t.join();
  }
  for (auto &t : decodeWorkers_) {
    if (t.joinable())
      t.join();
  }

  // Detach any surviving external Slot handles so they don't call back into a destroyed store.
  {
    std::lock_guard lock(blobMu_);
    for (auto &[id, weak] : liveSlots_) {
      if (auto sp = weak.lock()) {
        std::lock_guard sl(sp->mu);
        sp->owner = nullptr;
      }
    }
    liveSlots_.clear();
  }

  if (blobFd_ >= 0) {
    ::close(blobFd_);
    blobFd_ = -1;
  }
}

void CompressedKvStore::loadPersistentRecords() {
  struct stat st {};
  const uint64_t blobSize = (::fstat(blobFd_, &st) == 0 && st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0;

  auto resetEmpty = [&]() {
    ::ftruncate(blobFd_, 0);
    blobEnd_ = 0;
    pendingAdopt_.clear();
  };

  int rfd = ::open(persistence_->recordsPath.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (rfd < 0) {
    resetEmpty();
    return;
  }
  struct stat rst {};
  if (::fstat(rfd, &rst) != 0 || rst.st_size < static_cast<off_t>(sizeof(RecordsHeader))) {
    ::close(rfd);
    resetEmpty();
    return;
  }
  std::vector<uint8_t> raw(static_cast<size_t>(rst.st_size));
  const bool ok = preadAll(rfd, raw.data(), raw.size(), 0);
  ::close(rfd);
  if (!ok) {
    resetEmpty();
    return;
  }

  RecordsHeader hdr{};
  std::memcpy(&hdr, raw.data(), sizeof(hdr));
  if (hdr.magic != kRecordsMagic || hdr.version != kRecordsVersion || hdr.tagBytes != persistence_->tag.size() ||
      hdr.labelBytes != persistence_->labelBytes) {
    resetEmpty();
    return;
  }

  const size_t bodyOff = sizeof(RecordsHeader);
  const uint32_t crc = crc32Bytes(raw.data() + bodyOff, raw.size() - bodyOff);
  if (crc != hdr.crc32) {
    resetEmpty();
    return;
  }

  const size_t entrySize = sizeof(DiskRecordEntry) + hdr.labelBytes;
  if (bodyOff + hdr.tagBytes + static_cast<size_t>(hdr.recordCount) * entrySize != raw.size()) {
    resetEmpty();
    return;
  }

  if (hdr.tagBytes > 0 && std::memcmp(raw.data() + bodyOff, persistence_->tag.data(), hdr.tagBytes) != 0) {
    resetEmpty();
    return;
  }

  size_t off = bodyOff + hdr.tagBytes;
  uint64_t maxId = 0;
  uint64_t maxEnd = 0;
  pendingAdopt_.reserve(hdr.recordCount);
  for (uint32_t i = 0; i < hdr.recordCount; ++i) {
    DiskRecordEntry e{};
    std::memcpy(&e, raw.data() + off, sizeof(e));
    off += sizeof(e);
    if (e.blobOffset + e.compressedBytes > blobSize || e.alignedBytes < e.compressedBytes) {
      off += hdr.labelBytes;
      continue;
    }
    Record rec;
    rec.slotId = e.slotId;
    rec.blobOffset = e.blobOffset;
    rec.compressedBytes = e.compressedBytes;
    rec.alignedBytes = e.alignedBytes;
    rec.rawBytes = e.rawBytes;
    rec.label.resize(hdr.labelBytes);
    if (hdr.labelBytes > 0) {
      std::memcpy(rec.label.data(), raw.data() + off, hdr.labelBytes);
      off += hdr.labelBytes;
    }
    maxId = std::max(maxId, rec.slotId);
    maxEnd = std::max(maxEnd, rec.blobOffset + rec.alignedBytes);
    pendingAdopt_.push_back(std::move(rec));
  }
  blobEnd_ = std::max(blobSize, maxEnd);
  nextSlotId_.store(maxId + 1, std::memory_order_relaxed);
}

std::vector<CompressedKvStore::Record> CompressedKvStore::records() const {
  std::lock_guard lock(blobMu_);
  return pendingAdopt_;
}

std::shared_ptr<CompressedKvStore::Slot> CompressedKvStore::adopt(const Record &record) {
  if (budget_ && !budget_->reserve(slotQuotaBytes_, DiskBudget::Draw::Cache))
    return nullptr;
  auto slot = std::make_shared<Slot>();
  slot->id = record.slotId;
  slot->quotaBytes = slotQuotaBytes_;
  slot->blobOffset = record.blobOffset;
  slot->compressedBytes = record.compressedBytes;
  slot->alignedBytes = record.alignedBytes;
  slot->rawBytes = record.rawBytes;
  slot->landed = true;
  slot->label = record.label;
  slot->owner = this;
  slot->budget = budget_;
  {
    std::lock_guard lock(blobMu_);
    liveSlots_[slot->id] = slot;
    adoptedIds_[slot->id] = true;
  }
  {
    std::lock_guard lock(statsMu_);
    stats_.liveSlots += 1;
    stats_.liveCompressedBytes += record.compressedBytes;
  }
  return slot;
}

void CompressedKvStore::finishAdoption() {
  std::vector<FreeRange> toPunch;
  {
    std::lock_guard lock(blobMu_);
    for (const Record &rec : pendingAdopt_) {
      if (!adoptedIds_.contains(rec.slotId)) {
        toPunch.push_back({rec.blobOffset, rec.alignedBytes});
      }
    }
    pendingAdopt_.clear();
    adoptedIds_.clear();
  }
  for (const FreeRange &r : toPunch)
    freeBlobSpace(r.offset, r.alignedBytes);
}

uint64_t CompressedKvStore::fileBytes() const noexcept {
  if (blobFd_ < 0)
    return 0;
  struct stat st {};
  if (::fstat(blobFd_, &st) != 0)
    return 0;
  return static_cast<uint64_t>(st.st_blocks) * 512u;
}

bool CompressedKvStore::canEncode() const noexcept {
  return writable_.load(std::memory_order_acquire) &&
         pendingWrites_.load(std::memory_order_relaxed) < kMaxPendingWrites;
}

bool CompressedKvStore::canDecode(uint32_t extra) const noexcept {
  return pendingRestores_.load(std::memory_order_relaxed) + extra < kMaxPendingRestores;
}

std::shared_ptr<CompressedKvStore::Slot> CompressedKvStore::acquire(DiskBudget::Draw draw) {
  if (!writable_.load(std::memory_order_acquire))
    return nullptr;
  if (budget_ && !budget_->reserve(slotQuotaBytes_, draw))
    return nullptr;
  auto slot = std::make_shared<Slot>();
  slot->id = nextSlotId_.fetch_add(1, std::memory_order_relaxed);
  slot->quotaBytes = slotQuotaBytes_;
  slot->owner = this;
  slot->budget = budget_;
  {
    std::lock_guard lock(blobMu_);
    liveSlots_[slot->id] = slot;
  }
  return slot;
}

void CompressedKvStore::label(const std::shared_ptr<Slot> &slot, std::vector<std::byte> label) {
  if (!slot)
    return;
  std::lock_guard lock(slot->mu);
  slot->label = std::move(label);
}

void CompressedKvStore::release(const std::shared_ptr<Slot> &slot) {
  if (!slot)
    return;
  releaseSlotInternal(*slot);
}

void CompressedKvStore::releaseSlotInternal(Slot &slot) noexcept {
  uint64_t offset = 0;
  uint32_t aligned = 0;
  uint32_t compBytes = 0;
  uint64_t quotaToRelease = 0;
  std::shared_ptr<DiskBudget> budget;
  uint64_t id = 0;
  bool wasLanded = false;
  {
    std::lock_guard lock(slot.mu);
    if (slot.freed)
      return;
    slot.freed = true;
    id = slot.id;
    wasLanded = slot.landed;
    if (slot.landed && slot.alignedBytes > 0) {
      offset = slot.blobOffset;
      aligned = slot.alignedBytes;
      compBytes = slot.compressedBytes;
    }
    slot.landed = false;
    slot.compressedBytes = 0;
    slot.alignedBytes = 0;
    if (!slot.budgetReleased && slot.budget && slot.quotaBytes > 0) {
      slot.budgetReleased = true;
      quotaToRelease = slot.quotaBytes;
      budget = slot.budget;
    }
    slot.owner = nullptr;
  }
  {
    std::lock_guard lock(blobMu_);
    liveSlots_.erase(id);
  }
  if (aligned > 0 && (!persistence_ || writable_.load(std::memory_order_acquire)))
    freeBlobSpace(offset, aligned);
  if (wasLanded) {
    std::lock_guard lock(statsMu_);
    if (stats_.liveSlots > 0)
      stats_.liveSlots -= 1;
    if (stats_.liveCompressedBytes >= compBytes)
      stats_.liveCompressedBytes -= compBytes;
  }
  if (budget && quotaToRelease > 0)
    budget->release(quotaToRelease);
}

uint64_t CompressedKvStore::allocateBlobSpace(uint32_t alignedBytes) {
  std::lock_guard lock(blobMu_);
  for (size_t i = 0; i < freeRanges_.size(); ++i) {
    if (freeRanges_[i].alignedBytes >= alignedBytes) {
      const uint64_t offset = freeRanges_[i].offset;
      if (freeRanges_[i].alignedBytes > alignedBytes) {
        freeRanges_[i].offset += alignedBytes;
        freeRanges_[i].alignedBytes -= alignedBytes;
      } else {
        freeRanges_[i] = freeRanges_.back();
        freeRanges_.pop_back();
      }
      return offset;
    }
  }
  const uint64_t offset = blobEnd_;
  blobEnd_ += alignedBytes;
  return offset;
}

void CompressedKvStore::freeBlobSpace(uint64_t offset, uint32_t alignedBytes) {
  if (alignedBytes == 0 || blobFd_ < 0)
    return;
#ifdef F_PUNCHHOLE
  fpunchhole_t punch{};
  punch.fp_flags = 0;
  punch.fp_offset = static_cast<off_t>(offset);
  punch.fp_length = static_cast<off_t>(alignedBytes);
  ::fcntl(blobFd_, F_PUNCHHOLE, &punch);
#endif
  std::lock_guard lock(blobMu_);
  freeRanges_.push_back({offset, alignedBytes});
}

std::shared_ptr<CompressedKvStore::Operation>
CompressedKvStore::enqueueEncode(std::shared_ptr<Slot> slot, kv::KvBatchInput batch, std::function<void()> completion) {
  if (!canEncode() || !slot)
    return nullptr;
  auto op = std::make_shared<Operation>();
  op->completion = std::move(completion);
  pendingWrites_.fetch_add(1, std::memory_order_relaxed);
  {
    std::lock_guard lock(encMu_);
    encQueue_.push_back(EncodeTask{std::move(slot), std::move(batch), op});
  }
  encCv_.notify_one();
  return op;
}

bool CompressedKvStore::enqueueDecode(
    std::shared_ptr<Slot> slot, bool indexOnly,
    std::function<void(const kv::KvBatchInput &, const std::vector<std::vector<std::byte>> &)> scatter,
    std::shared_ptr<Operation> op) {
  if (!canDecode() || !slot || !op)
    return false;
  pendingRestores_.fetch_add(1, std::memory_order_relaxed);
  {
    std::lock_guard lock(decMu_);
    decQueue_.push_back(DecodeTask{std::move(slot), indexOnly, std::move(scatter), std::move(op)});
  }
  decCv_.notify_one();
  return true;
}

void CompressedKvStore::enqueueDecodeBatch(std::vector<DecodeTask> tasks) {
  if (tasks.empty())
    return;
  size_t accepted = 0;
  {
    std::lock_guard lock(decMu_);
    const uint32_t current = pendingRestores_.load(std::memory_order_relaxed);
    const size_t room = current < kMaxPendingRestores ? static_cast<size_t>(kMaxPendingRestores - current) : 0;
    const size_t count = std::min(tasks.size(), room);
    for (size_t i = 0; i < count; ++i) {
      if (!tasks[i].slot || !tasks[i].op)
        break;
      decQueue_.push_back(std::move(tasks[i]));
      ++accepted;
    }
    if (accepted > 0)
      pendingRestores_.fetch_add(static_cast<uint32_t>(accepted), std::memory_order_relaxed);
  }
  if (accepted == 1)
    decCv_.notify_one();
  else if (accepted > 1)
    decCv_.notify_all();
  for (size_t i = accepted; i < tasks.size(); ++i) {
    if (!tasks[i].op)
      continue;
    tasks[i].op->success.store(false, std::memory_order_release);
    tasks[i].op->done.store(true, std::memory_order_release);
    tasks[i].op->ready.store(true, std::memory_order_release);
    if (tasks[i].op->completion)
      tasks[i].op->completion();
  }
}

void CompressedKvStore::encodeWorkerLoop() {
  std::optional<kv::VideoToolboxKvCodec> hevcCodec;
  if (codecKind_ == Codec::Hevc10)
    hevcCodec.emplace(layout_, codecConfig_);
  const kv::Q4KvCodec q4Codec(layout_);

  for (;;) {
    EncodeTask task;
    {
      std::unique_lock lock(encMu_);
      encCv_.wait(lock, [&] { return encStopping_ || !encQueue_.empty(); });
      if (encStopping_ && encQueue_.empty())
        return;
      task = std::move(encQueue_.front());
      encQueue_.pop_front();
      ++activeEncodes_;
    }

    bool ok = false;
    try {
      uint64_t rawBytes = 0;
      std::vector<std::byte> wire;
      if (codecKind_ == Codec::Q4) {
        wire = q4Codec.encodeToWire(task.batch, rawBytes);
      } else {
        const kv::CompressedKvChunk chunk = hevcCodec->encode(task.batch);
        rawBytes = chunk.rawBytes;
        wire = chunk.serialize();
      }
      const uint32_t compBytes = static_cast<uint32_t>(wire.size());
      const uint32_t aligned = alignUp(compBytes);
      const uint64_t offset = allocateBlobSpace(aligned);
      if (!pwriteAll(blobFd_, wire.data(), wire.size(), offset)) {
        freeBlobSpace(offset, aligned);
        throw std::runtime_error("CompressedKvStore: pwrite failed");
      }

      bool slotFreed = false;
      {
        std::lock_guard sl(task.slot->mu);
        if (task.slot->freed) {
          slotFreed = true;
        } else {
          task.slot->blobOffset = offset;
          task.slot->compressedBytes = compBytes;
          task.slot->alignedBytes = aligned;
          task.slot->rawBytes = rawBytes;
          task.slot->landed = true;
        }
      }
      if (slotFreed) {
        freeBlobSpace(offset, aligned);
      } else {
        std::lock_guard sl(statsMu_);
        stats_.compressedWrites += 1;
        stats_.totalRawBytes += rawBytes;
        stats_.totalCompressedBytes += compBytes;
        stats_.liveSlots += 1;
        stats_.liveCompressedBytes += compBytes;
        ok = true;
      }
    } catch (...) {
      ok = false;
    }

    auto notify = task.op->completion;
    task.op->success.store(ok, std::memory_order_release);
    task.op->done.store(true, std::memory_order_release);
    {
      std::lock_guard lock(doneMu_);
      completedOps_.push_back(std::move(task.op));
    }
    pendingWrites_.fetch_sub(1, std::memory_order_relaxed);
    {
      std::lock_guard lock(encMu_);
      --activeEncodes_;
      if (encQueue_.empty() && activeEncodes_ == 0)
        drainCv_.notify_all();
    }
    if (notify)
      notify();
  }
}

void CompressedKvStore::decodeWorkerLoop() {
  std::optional<kv::VideoToolboxKvCodec> hevcCodec;
  if (codecKind_ == Codec::Hevc10)
    hevcCodec.emplace(layout_, codecConfig_);
  const kv::Q4KvCodec q4Codec(layout_);
  std::vector<std::byte> wire;

  auto finishBatch = [&](std::vector<DecodeTask> &doneBatch, const std::vector<bool> &okFlags) {
    std::function<void()> notify;
    {
      std::lock_guard lock(doneMu_);
      completedOps_.reserve(completedOps_.size() + doneBatch.size());
      for (size_t i = 0; i < doneBatch.size(); ++i) {
        if (!notify && doneBatch[i].op->completion)
          notify = doneBatch[i].op->completion;
        doneBatch[i].op->success.store(okFlags[i], std::memory_order_release);
        doneBatch[i].op->done.store(true, std::memory_order_release);
        completedOps_.push_back(std::move(doneBatch[i].op));
      }
    }
    pendingRestores_.fetch_sub(static_cast<uint32_t>(doneBatch.size()), std::memory_order_release);
    if (notify)
      notify();
  };

  for (;;) {
    std::vector<DecodeTask> batch;
    {
      std::unique_lock lock(decMu_);
      decCv_.wait(lock, [&] { return decStopping_ || !decQueue_.empty(); });
      if (decStopping_ && decQueue_.empty())
        return;
      const size_t maxPop = codecKind_ == Codec::Hevc10 ? kDecodeBatchSize : 8u;
      while (!decQueue_.empty() && batch.size() < maxPop) {
        if (!batch.empty() && decQueue_.front().indexOnly != batch.front().indexOnly)
          break;
        batch.push_back(std::move(decQueue_.front()));
        decQueue_.pop_front();
      }
    }

    std::vector<bool> okFlags(batch.size(), false);

    // Fast path: Q4 or Index-only restores (zero VideoToolbox involvement).
    if (codecKind_ == Codec::Q4 || batch.front().indexOnly) {
      uint64_t okIdx = 0;
      uint64_t okFull = 0;
      for (size_t i = 0; i < batch.size(); ++i) {
        auto &task = batch[i];
        try {
          uint64_t offset = 0;
          uint32_t compBytes = 0;
          {
            std::lock_guard sl(task.slot->mu);
            if (!task.slot->landed || task.slot->freed || task.slot->compressedBytes == 0)
              throw std::runtime_error("CompressedKvStore: slot not landed");
            offset = task.slot->blobOffset;
            compBytes = task.slot->compressedBytes;
          }
          wire.resize(compBytes);
          if (!preadAll(blobFd_, wire.data(), wire.size(), offset))
            throw std::runtime_error("CompressedKvStore: pread failed");

          if (task.indexOnly) {
            const auto indices =
                codecKind_ == Codec::Q4
                    ? kv::Q4KvCodec::decodeIndexFromWire(wire, layout_.attentionLayers)
                    : kv::CompressedKvChunk::decodeIndexFromWire(wire, layout_.attentionLayers);
            const kv::KvBatchInput emptyBatch;
            if (task.scatter)
              task.scatter(emptyBatch, indices);
            ++okIdx;
          } else {
            const kv::KvBatchInput restored = q4Codec.decodeFromWire(wire);
            if (task.scatter)
              task.scatter(restored, restored.index);
            ++okFull;
          }
          okFlags[i] = true;
        } catch (...) {
          okFlags[i] = false;
        }
      }
      if (okIdx > 0 || okFull > 0) {
        std::lock_guard sl(statsMu_);
        stats_.indexOnlyRestores += okIdx;
        stats_.compressedRestores += okFull;
      }
      finishBatch(batch, okFlags);
      continue;
    }

    // Pipelined VideoToolbox HEVC10 batch decode: 1 Media Engine drain per up to 16 pages.
    std::vector<kv::CompressedKvChunk> chunks;
    std::vector<size_t> validIdx;
    chunks.reserve(batch.size());
    validIdx.reserve(batch.size());

    for (size_t i = 0; i < batch.size(); ++i) {
      try {
        uint64_t offset = 0;
        uint32_t compBytes = 0;
        {
          std::lock_guard sl(batch[i].slot->mu);
          if (!batch[i].slot->landed || batch[i].slot->freed || batch[i].slot->compressedBytes == 0)
            throw std::runtime_error("CompressedKvStore: slot not landed");
          offset = batch[i].slot->blobOffset;
          compBytes = batch[i].slot->compressedBytes;
        }
        wire.resize(compBytes);
        if (!preadAll(blobFd_, wire.data(), wire.size(), offset))
          throw std::runtime_error("CompressedKvStore: pread failed");
        chunks.push_back(kv::CompressedKvChunk::deserialize(wire));
        validIdx.push_back(i);
      } catch (...) {
        okFlags[i] = false;
      }
    }

    if (!chunks.empty()) {
      try {
        const auto decoded = hevcCodec->decodeBatch(chunks);
        for (size_t k = 0; k < validIdx.size(); ++k) {
          const size_t i = validIdx[k];
          if (batch[i].scatter)
            batch[i].scatter(decoded[k], decoded[k].index);
          okFlags[i] = true;
        }
        std::lock_guard sl(statsMu_);
        stats_.compressedRestores += validIdx.size();
      } catch (...) {
        // Fallback per-chunk so one corrupt frame doesn't fail valid neighbors.
        for (size_t k = 0; k < validIdx.size(); ++k) {
          const size_t i = validIdx[k];
          try {
            const auto restored = hevcCodec->decode(chunks[k]);
            if (batch[i].scatter)
              batch[i].scatter(restored, restored.index);
            okFlags[i] = true;
            std::lock_guard sl(statsMu_);
            stats_.compressedRestores += 1;
          } catch (...) {
            okFlags[i] = false;
          }
        }
      }
    }

    finishBatch(batch, okFlags);
  }
}

void CompressedKvStore::poll() {
  std::vector<std::shared_ptr<Operation>> batch;
  {
    std::lock_guard lock(doneMu_);
    batch.swap(completedOps_);
  }
  for (auto &op : batch)
    op->ready.store(true, std::memory_order_release);
}

void CompressedKvStore::seal(AwakeClock::time_point drainEnd) {
  std::unique_lock lock(encMu_);
  writable_.store(false, std::memory_order_release);
  auto drained = [&] { return encQueue_.empty() && activeEncodes_ == 0; };
  if (drainEnd == AwakeClock::time_point{}) {
    drainCv_.wait(lock, drained);
  } else {
    drainCv_.wait_until(lock, drainEnd, drained);
  }
}

bool CompressedKvStore::synchronize() {
  if (!persistence_)
    return true;
  {
    std::unique_lock lock(encMu_);
    drainCv_.wait(lock, [&] { return encQueue_.empty() && activeEncodes_ == 0; });
  }
  if (blobFd_ >= 0 && ::fsync(blobFd_) != 0)
    return false;

  std::vector<Record> live;
  {
    std::lock_guard lock(blobMu_);
    live.reserve(liveSlots_.size());
    for (const auto &[id, weak] : liveSlots_) {
      if (auto sp = weak.lock()) {
        std::lock_guard sl(sp->mu);
        if (sp->landed && !sp->freed && sp->label.size() == persistence_->labelBytes) {
          live.push_back(Record{sp->id, sp->label, sp->blobOffset, sp->compressedBytes, sp->alignedBytes, sp->rawBytes});
        }
      }
    }
  }

  std::vector<uint8_t> out;
  const size_t bodySize =
      persistence_->tag.size() + live.size() * (sizeof(DiskRecordEntry) + persistence_->labelBytes);
  out.resize(sizeof(RecordsHeader) + bodySize);

  size_t off = sizeof(RecordsHeader);
  if (!persistence_->tag.empty()) {
    std::memcpy(out.data() + off, persistence_->tag.data(), persistence_->tag.size());
    off += persistence_->tag.size();
  }
  for (const Record &r : live) {
    DiskRecordEntry e{r.slotId, r.blobOffset, r.compressedBytes, r.alignedBytes, r.rawBytes};
    std::memcpy(out.data() + off, &e, sizeof(e));
    off += sizeof(e);
    if (!r.label.empty()) {
      std::memcpy(out.data() + off, r.label.data(), r.label.size());
      off += r.label.size();
    }
  }

  RecordsHeader hdr{};
  hdr.magic = kRecordsMagic;
  hdr.version = kRecordsVersion;
  hdr.tagBytes = static_cast<uint32_t>(persistence_->tag.size());
  hdr.labelBytes = persistence_->labelBytes;
  hdr.recordCount = static_cast<uint32_t>(live.size());
  hdr.crc32 = crc32Bytes(out.data() + sizeof(RecordsHeader), out.size() - sizeof(RecordsHeader));
  std::memcpy(out.data(), &hdr, sizeof(hdr));

  const std::filesystem::path tmpPath = persistence_->recordsPath.string() + ".tmp";
  int fd = ::open(tmpPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd < 0)
    return false;
  const bool wrote = writeAllFd(fd, out.data(), out.size()) && (::fsync(fd) == 0);
  ::close(fd);
  if (!wrote) {
    ::unlink(tmpPath.c_str());
    return false;
  }
  if (::rename(tmpPath.c_str(), persistence_->recordsPath.c_str()) != 0) {
    ::unlink(tmpPath.c_str());
    return false;
  }
  return true;
}

CompressedKvStore::Stats CompressedKvStore::stats() const {
  std::lock_guard lock(statsMu_);
  return stats_;
}

} // namespace splash::model
