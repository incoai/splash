#pragma once

#include "AwakeClock.hpp"
#include "engine/KvPageTier.hpp"
#include "engine/KvTier.hpp"
#include "model/CompressedKvStore.hpp"

#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace splash::engine {

// KvTier adapter that keeps active spilled KV (Draw::Commitment) and windowed
// layouts on raw direct-I/O BasicKvPageTier, while routing cold KV (Persist /
// Reclaim) through model::CompressedKvStore on Apple's hardware Media Engine.
template <class Pages> class BasicCompressedKvTier final : public KvTier {
public:
  BasicCompressedKvTier(Pages &pages, BasicKvPageTier<Pages> &rawTier, std::shared_ptr<model::CompressedKvStore> store)
      : pages_(pages), rawTier_(rawTier), store_(std::move(store)) {}

  [[nodiscard]] model::CompressedKvStore &store() noexcept { return *store_; }
  [[nodiscard]] const model::CompressedKvStore &store() const noexcept { return *store_; }
  [[nodiscard]] kv::Components components() const noexcept override { return rawTier_.components(); }
  [[nodiscard]] uint64_t slotBytes(kv::Components parts) const override {
    return pages_.layout().windowedLayers ? rawTier_.slotBytes(parts) : store_->slotQuotaBytes();
  }
  [[nodiscard]] bool writable() const noexcept override { return rawTier_.writable() && store_->writable(); }
  [[nodiscard]] bool persistent() const noexcept override { return store_->persistent(); }

  [[nodiscard]] std::shared_ptr<KvDiskSlot> adopt(const model::CompressedKvStore::Record &record, kv::Component part,
                                                  std::shared_ptr<KvDiskSlot> into) {
    if (into || part != kv::Component::Base)
      return nullptr;
    auto slot = store_->adopt(record);
    return slot ? std::make_shared<CompressedDiskSlot>(std::move(slot)) : nullptr;
  }

  void label(const std::shared_ptr<KvDiskSlot> &copy, kv::Components parts, std::vector<std::byte> label) override {
    if (auto cslot = std::dynamic_pointer_cast<CompressedDiskSlot>(copy)) {
      store_->label(cslot->slot, std::move(label));
      return;
    }
    rawTier_.label(copy, parts, std::move(label));
  }

  [[nodiscard]] bool canDemote(WriteClass write) const noexcept override {
    return write == WriteClass::Spill ? rawTier_.canDemote(write) : store_->canEncode();
  }
  [[nodiscard]] bool canRestore() const noexcept override {
    return rawTier_.canRestore() && store_->canDecode(static_cast<uint32_t>(queuedRestores_.size()));
  }

  [[nodiscard]] std::shared_ptr<KvDiskSlot> acquireSlot(kv::Components parts, model::DiskBudget::Draw draw,
                                                        std::shared_ptr<KvDiskSlot> into) override {
    if (into)
      return std::dynamic_pointer_cast<CompressedDiskSlot>(into) ? into : rawTier_.acquireSlot(parts, draw, std::move(into));
    if (draw == model::DiskBudget::Draw::Commitment || pages_.layout().windowedLayers > 0)
      return rawTier_.acquireSlot(parts, draw, nullptr);
    auto slot = store_->acquire(draw);
    return slot ? std::make_shared<CompressedDiskSlot>(std::move(slot)) : nullptr;
  }

  [[nodiscard]] std::unique_ptr<KvTransfer> demote(std::span<const uint32_t> pages,
                                                   const std::shared_ptr<KvDiskSlot> &copy, kv::Components parts,
                                                   WriteClass write, std::function<void()> completion) override {
    auto cslot = std::dynamic_pointer_cast<CompressedDiskSlot>(copy);
    if (!cslot)
      return rawTier_.demote(pages, copy, parts, write, std::move(completion));
    auto op = store_->enqueueEncode(cslot->slot, snapshotPages(pages), std::move(completion));
    return op ? std::make_unique<Ticket>(std::move(op)) : nullptr;
  }

  [[nodiscard]] std::unique_ptr<KvTransfer> restore(const std::shared_ptr<KvDiskSlot> &copy, kv::Components parts,
                                                    std::span<const uint32_t> pages,
                                                    std::function<void()> completion) override {
    auto cslot = std::dynamic_pointer_cast<CompressedDiskSlot>(copy);
    if (!cslot)
      return rawTier_.restore(copy, parts, pages, std::move(completion));
    auto op = std::make_shared<model::CompressedKvStore::Operation>();
    op->completion = std::move(completion);
    queuedRestores_.push_back({cslot->slot, std::vector<uint32_t>(pages.begin(), pages.end()),
                               pages_.form(pages.front()), op});
    return std::make_unique<Ticket>(std::move(op));
  }

  void giveUp(const std::shared_ptr<KvDiskSlot> &copy, kv::Components parts) override {
    if (auto cslot = std::dynamic_pointer_cast<CompressedDiskSlot>(copy)) {
      if (parts & kv::componentBit(kv::Component::Base))
        store_->release(cslot->slot);
      return;
    }
    rawTier_.giveUp(copy, parts);
  }

  void submitRestores() override {
    rawTier_.submitRestores();
    if (queuedRestores_.empty())
      return;
    std::vector<model::CompressedKvStore::DecodeTask> tasks;
    tasks.reserve(queuedRestores_.size());
    for (auto &req : queuedRestores_) {
      auto targetPages = std::move(req.pages);
      const bool indexOnly = req.form == kv::PageForm::Index;
      tasks.push_back(model::CompressedKvStore::DecodeTask{
          std::move(req.slot), indexOnly,
          [this, targetPages = std::move(targetPages), indexOnly](
              const kv::KvBatchInput &batch, uint32_t pageIndex, const std::vector<std::vector<std::byte>> &indices) {
            indexOnly ? scatterIndex(indices, pageIndex, targetPages.front())
                      : scatterPages(batch, pageIndex, targetPages);
          },
          std::move(req.op)});
    }
    queuedRestores_.clear();
    store_->enqueueDecodeBatch(std::move(tasks));
  }

  [[nodiscard]] std::shared_ptr<const model::KvCopy> copy(const std::shared_ptr<KvDiskSlot> &slot) const override {
    return std::dynamic_pointer_cast<CompressedDiskSlot>(slot) ? nullptr : rawTier_.copy(slot);
  }

  void poll() override {
    rawTier_.poll();
    store_->poll();
  }

  void seal(AwakeClock::time_point drainEnd = {}) { store_->seal(drainEnd); }
  [[nodiscard]] bool synchronize() { return store_->synchronize(); }

private:
  class Ticket final : public KvTransfer {
  public:
    explicit Ticket(std::shared_ptr<model::CompressedKvStore::Operation> op) : op_(std::move(op)) {}
    bool ready() const noexcept override { return op_->ready.load(std::memory_order_acquire); }
    bool finish() override { return op_->success.load(std::memory_order_acquire); }

  private:
    std::shared_ptr<model::CompressedKvStore::Operation> op_;
  };

  struct CompressedDiskSlot final : KvDiskSlot {
    explicit CompressedDiskSlot(std::shared_ptr<model::CompressedKvStore::Slot> s) : slot(std::move(s)) {}
    [[nodiscard]] uint64_t bytes() const noexcept override { return bytes(kv::Component::Base); }
    [[nodiscard]] uint64_t bytes(kv::Component part) const noexcept override {
      if (part != kv::Component::Base)
        return 0;
      std::lock_guard lock(slot->mu);
      return slot->freed ? 0 : slot->quotaBytes;
    }
    [[nodiscard]] Presence presence(kv::Component part) const noexcept override {
      if (part != kv::Component::Base)
        return Presence::None;
      std::lock_guard lock(slot->mu);
      if (slot->freed)
        return Presence::None;
      return slot->landed ? Presence::Landed : Presence::Writing;
    }
    std::shared_ptr<model::CompressedKvStore::Slot> slot;
  };

  struct QueuedRestore final {
    std::shared_ptr<model::CompressedKvStore::Slot> slot;
    std::vector<uint32_t> pages;
    kv::PageForm form = kv::PageForm::Full;
    std::shared_ptr<model::CompressedKvStore::Operation> op;
  };

  [[nodiscard]] kv::KvBatchInput snapshotPages(std::span<const uint32_t> blockPages) const {
    const kv::Layout layout = pages_.layout();
    const uint32_t layers = layout.attentionLayers;
    kv::KvBatchInput batch;
    batch.pageCount = 1;
    batch.keys.resize(layers);
    batch.values.resize(layers);
    batch.kScales.resize(layers);
    batch.vScales.resize(layers);
    batch.index.resize(layers);
    for (uint32_t l = 0; l < layers; ++l) {
      const auto spans = pages_.layerSpans(blockPages[layout.blockPage(l)], l);
      batch.keys[l].assign(spans[SPLASH_KV_KEYS].begin(), spans[SPLASH_KV_KEYS].end());
      batch.values[l].assign(spans[SPLASH_KV_VALUES].begin(), spans[SPLASH_KV_VALUES].end());
      if (!spans[SPLASH_KV_KEY_SCALES].empty()) {
        batch.kScales[l].assign(spans[SPLASH_KV_KEY_SCALES].begin(), spans[SPLASH_KV_KEY_SCALES].end());
        batch.vScales[l].assign(spans[SPLASH_KV_VALUE_SCALES].begin(), spans[SPLASH_KV_VALUE_SCALES].end());
      }
    }
    const auto idxSpans = pages_.indexSpans(blockPages.front());
    for (size_t l = 0; l < idxSpans.size(); ++l)
      batch.index[l].assign(idxSpans[l].begin(), idxSpans[l].end());
    return batch;
  }

  void scatterIndex(const std::vector<std::vector<std::byte>> &indices, uint32_t pageIndex, uint32_t basePage) const {
    const auto idxSpans = pages_.indexSpans(basePage);
    const size_t ib = pages_.layout().indexBytesPerLayerPage();
    for (size_t l = 0; l < idxSpans.size() && l < indices.size(); ++l) {
      if (ib > 0 && static_cast<size_t>(pageIndex + 1) * ib <= indices[l].size())
        std::memcpy(idxSpans[l].data(), indices[l].data() + static_cast<size_t>(pageIndex) * ib, idxSpans[l].size());
    }
  }

  void scatterPages(const kv::KvBatchInput &restored, uint32_t pageIndex, std::span<const uint32_t> blockPages) const {
    const kv::Layout layout = pages_.layout();
    const size_t db = layout.dataBytesPerLayerPage(), sb = layout.scaleBytesPerLayerPage();
    for (uint32_t l = 0; l < layout.attentionLayers; ++l) {
      const auto spans = pages_.layerSpans(blockPages[layout.blockPage(l)], l);
      std::memcpy(spans[SPLASH_KV_KEYS].data(), restored.keys[l].data() + static_cast<size_t>(pageIndex) * db, db);
      std::memcpy(spans[SPLASH_KV_VALUES].data(), restored.values[l].data() + static_cast<size_t>(pageIndex) * db, db);
      if (!spans[SPLASH_KV_KEY_SCALES].empty()) {
        std::memcpy(spans[SPLASH_KV_KEY_SCALES].data(), restored.kScales[l].data() + static_cast<size_t>(pageIndex) * sb, sb);
        std::memcpy(spans[SPLASH_KV_VALUE_SCALES].data(), restored.vScales[l].data() + static_cast<size_t>(pageIndex) * sb, sb);
      }
    }
    scatterIndex(restored.index, pageIndex, blockPages.front());
  }

  Pages &pages_;
  BasicKvPageTier<Pages> &rawTier_;
  std::shared_ptr<model::CompressedKvStore> store_;
  std::vector<QueuedRestore> queuedRestores_;
};

} // namespace splash::engine
