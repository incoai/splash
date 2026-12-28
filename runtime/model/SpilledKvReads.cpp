#include "model/SpilledKvReads.hpp"

#include "model/KvBlockCache.hpp"

#include <stdexcept>
#include <utility>

namespace splash::model {

SpilledKvReads::SpilledKvReads(KvBlockCache &cache, std::vector<std::shared_ptr<const KvPageSources>> lanes,
                               metal::MetalBuffer locations)
    : cache_(&cache), sources_(std::move(lanes)), locations_(std::move(locations)) {}

SpilledKvReads::SpilledKvReads(KvBlockCache &cache, uint32_t sequence, std::shared_ptr<const KvPageSources> sources,
                               metal::MetalBuffer locations)
    : cache_(&cache), sources_{std::move(sources)}, locations_(std::move(locations)), locatedSequence_(sequence) {
  if (!sources_.front()) throw std::invalid_argument("a located prefill has no page sources");
}

SpilledKvReads::SpilledKvReads(KvHistoryStream &stream, uint32_t sequence,
                               std::shared_ptr<const KvPageSources> sources, uint32_t pages,
                               metal::MetalBuffer poolTable, std::span<const SplashKvLayer> poolLayers,
                               AttentionLayers layers)
    : stream_(&stream), sources_{std::move(sources)}, sequence_(sequence), pages_(pages),
      poolTable_(std::move(poolTable)), poolLayers_(poolLayers), layers_(layers) {
  if (!sources_.front()) throw std::invalid_argument("a streamed prefill has no page sources");
}

// Ends what a dropped or failed command started; its failures have no reader left.
SpilledKvReads::~SpilledKvReads() {
  try {
    end();
  } catch (...) {
  }
}

bool SpilledKvReads::active() const noexcept { return cache_ || stream_; }

ops::AttentionBlocks SpilledKvReads::verify(metal::CommandGraph &graph, uint32_t layer,
                                            const ops::AttentionBlocks &blocks, uint32_t laneLists) {
  if (!cache_ || locatedSequence_)
    throw std::logic_error("only a decode command's reads of spilled K/V resolve blocks");
  if (!running_) {
    stats_ = std::make_shared<KvReadStats>();
    running_ = true;
  }
  return cache_->addResolve(graph, layer, sources_, blocks, laneLists, locations_, stats_);
}

ops::AttentionBlocks SpilledKvReads::locatePrefill(metal::CommandGraph &graph, uint32_t layer,
                                                   const ops::AttentionBlocks &blocks, uint32_t listCount) {
  if (!cache_ || !locatedSequence_)
    throw std::logic_error("only a located prefill resolves spilled K/V blocks through the hot cache");
  if (!running_) {
    stats_ = std::make_shared<KvReadStats>();
    running_ = true;
  }
  return cache_->addResolve(graph, layer, sources_, blocks, listCount, locations_, stats_);
}

PrefillKv SpilledKvReads::prefill(metal::CommandGraph &graph, uint32_t layer, uint32_t sequence,
                                  uint32_t chunkFirstPage, uint32_t chunkPages, const PrefillKv &pool,
                                  const ops::AttentionBlocks &blocks, uint32_t count) {
  if (!stream_ || sequence != sequence_) return pool;
  if (!running_) {
    stream_->begin(*sources_.front(), pages_, poolTable_, poolLayers_, layers_,
                   uint64_t{count} * blocks.stride);
    running_ = true;
  }
  if (stagedLayer_ != layer) {
    staged_ = stream_->addLayer(graph, layer, blocks, count);
    stagedLayer_ = layer;
  }
  stream_->addChunk(graph, layer, chunkFirstPage, chunkPages);
  return staged_;
}

void SpilledKvReads::layerEnd(metal::CommandGraph &graph, uint32_t layer) {
  if (stagedLayer_ == layer) stream_->addLayerEnd(graph, layer);
}

void SpilledKvReads::end() {
  if (!running_) return;
  running_ = false;
  if (cache_) {
    readBytes_ += cache_->mergeStats(*stats_);
    const std::vector<KvReadFailure> failed = cache_->takeFailures();
    if (locatedSequence_)
      for (const KvReadFailure &failure : failed) failures_.push_back({*locatedSequence_, failure.block});
    else
      failures_.insert(failures_.end(), failed.begin(), failed.end());
    return;
  }
  const KvStreamResult result = stream_->end();
  for (const KvReadFailure &failure : result.failures) failures_.push_back({sequence_, failure.block});
  readBytes_ += result.readBytes;
  stagedLayer_.reset();
}

} // namespace splash::model
