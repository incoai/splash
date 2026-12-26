#include "engine/ResidentCache.hpp"

#include "StderrLine.hpp"
#include "engine/DiskLabels.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace splash::engine {
namespace {

DiskTier openTier(const RuntimeResourcesConfig &config, const model::ResidentDecoder &target,
                  const ResidentPageFormat &format, const std::shared_ptr<model::SsdReaders> &readers) {
  const uint64_t quota = config.cacheDisk.automatic ? kAutomaticCacheDiskBytes : config.cacheDisk.bytes;
  if (!quota) return {};
  const uint64_t stateBytes = target.stateBytes();
  if (quota < model::SlotFile::slotBytesFor(stateBytes)) {
    DiskTier off;
    off.offReason = "its quota holds no state of " + std::to_string(stateBytes >> 20) + " MiB";
    logLine("SSD cache off: ", off.offReason, ".");
    return off;
  }
  const model::SlotFile::Options options{.deferWrites = readers->criticalBusyProbe()};
  const std::string name =
      config.persistentCache
          ? residentCacheNamespace(model::NemoChonk::packIdentity(config.modelRoot),
                                   config.weights == model::gguf::Float16Weights::Q8_0, stateBytes,
                                   format.payloadBytes(kv::Component::Base), config.expertsPerToken,
                                   config.sparseKv)
          : std::string{};
  return openDiskTier(config, name, quota,
                      {{model::SlotFile::slotBytesFor(format.payloadBytes(kv::Component::Base)), options}},
                      kvSlotLabelBytes(false), stateBytes, options, false, readers);
}

} // namespace

std::string residentCacheNamespace(std::string_view packIdentity, bool quantizedTrunk, uint64_t stateBytes,
                                   uint64_t pageBytes, uint32_t expertsPerToken, model::NemoKv kv) {
  std::ostringstream canonical;
  canonical << "splash-resident-cache-v" << kPersistentCacheFormat << '.' << model::NemoChonk::cacheFormat << '\n'
            << packIdentity << (quantizedTrunk ? " trunk q8_0\n" : "\n") << "page " << kv::kPageTokens << ' '
            << pageBytes << "\nstate " << stateBytes << '\n';
  if (expertsPerToken && expertsPerToken != model::NemoChonk::expertsPerToken)
    canonical << "experts " << expertsPerToken << '\n';
  if (kv != model::NemoKv{})
    canonical << "kv " << ops::sparseKvFormat(kv.target).name << ' ' << ops::sparseKvFormat(kv.predictor).name << '\n';
  if (kv.window) canonical << "kv window " << kv.window << ' ' << kv.kept << '\n';
  return model::weightDigest(canonical.str()).substr(0, CacheDirectory::kNamespaceDigits);
}

ResidentPages::ResidentPages(const model::ResidentDecoder &decoder)
    : target(decoder), held{decoder.pageSpanBytes()} {}

std::vector<std::span<const std::byte>> ResidentPageFormat::transferSpans(const ResidentPages &pages,
                                                                          std::span<const uint32_t> block,
                                                                          kv::Component) const {
  const auto spans = pages.target.pageSpans(block.front());
  return {spans.begin(), spans.end()};
}

void ResidentPageFormat::scatterPage(std::span<const std::byte> payload, const ResidentPages &pages,
                                     std::span<const uint32_t> block, kv::Component) const {
  if (payload.size() != layout_.pageBytes) throw std::invalid_argument("a KV slot's payload has another size");
  for (const auto span : pages.target.pageSpans(block.front())) {
    std::copy_n(payload.begin(), span.size(), span.begin());
    payload = payload.subspan(span.size());
  }
  pages.target.coarsenPage(block.front());
}

ResidentCache::ResidentCache(const RuntimeResourcesConfig &config, model::ResidentDecoder &target,
                             std::shared_ptr<model::SsdReaders> readers)
    : target_(target), pages_(target),
      disk_(openTier(config, target, ResidentPageFormat(pages_.layout()), readers)),
      persistent_(std::move(disk_.persistent)),
      tier_(disk_.kv.empty() ? nullptr
                             : std::make_unique<Tier>(pages_, ResidentPageFormat(pages_.layout()), disk_.kv,
                                                      std::move(readers))),
      pool_(target, target.pageCount()), cache_(pool_, tier_.get(), disk_.budget) {
  target_.keepStatesIn(disk_.states);
  cache_.sparseHistory(config.cacheHistorySpacingTokens);
  if (DiskSpace *space = disk_.space.get())
    cache_.setDiskMeasure([space] { space->measure(); }, [space] { return space->fullReportWaits(); });
  if (!disk_.offReason.empty()) cache_.setDiskOff(disk_.offReason);
  persistent_.adopt(
      cache_,
      [this](const model::SlotRecord &record, kv::Component part, std::shared_ptr<KvDiskSlot> into) {
        return tier_->adopt(record, part, std::move(into));
      },
      [this](const model::SlotRecord &record, uint32_t) { return target_.adoptState(record); });
  target_.setKvMemory(&kvMemory_);
}

ResidentCache::~ResidentCache() {
  persistent_.seal();
  target_.setKvMemory(nullptr);
  target_.keepStatesIn(nullptr);
}

void ResidentCache::KvMemory::release() {
  cache_.setWantedChains({});
  const uint64_t bytes = pool_.allocatedBytes();
  if (!bytes) return;
  VictimQuery query;
  query.need.bytes = query.lackingBytes = bytes;
  query.rights.units = query.rights.inUse = query.rights.waitsForWrites = true;
  query.rights.certainReuse = TakeRights::CertainReuse::All;
  query.rights.reserves = TakeRights::Reserves::NextExtent;
  while (const auto victim = cache_.peek(query, nullptr))
    if (!cache_.take(query, *victim).gave()) break;
  static_cast<void>(cache_.releaseEmptyExtents(false));
}

bool ResidentCache::drainReleased() {
  if (!kvMemory_.released()) kvMemory_.release();
  return !kvMemory_.released() && (cache_.writesInFlight() || cache_.transfersInFlight());
}

bool ResidentCache::KvMemory::restore(const metal::AllocationAdmission &) {
  // The target admits the memory itself (ResidentDecoder::allocateExtent).
  const metal::AllocationResult restored = pool_.fillRunway(kv::PageForm::Full);
  if (!restored)
    throw metal::MetalAllocationError(
        "unable to restore KV history: " + std::string(metal::allocationFailureName(restored.failure)),
        restored.failure);
  return true;
}

} // namespace splash::engine
