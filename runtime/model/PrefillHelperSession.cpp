#include "model/PrefillHelperSession.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>

namespace splash::model::helper {

namespace {

double blendEwma(std::optional<double> oldVal, double newVal) {
  return oldVal.has_value() ? (kEwmaAlpha * newVal + (1.0 - kEwmaAlpha) * (*oldVal)) : newVal;
}

} // namespace

std::vector<double> deepSeek41LayerWork(uint32_t layers, uint64_t engramLayersMask, uint32_t cedMidpoint,
                                        bool cedEnabled) {
  std::vector<double> work(layers, 1.0);
  if (cedEnabled && cedMidpoint < layers) {
    work[cedMidpoint] = 0.1;
    for (uint32_t i = cedMidpoint + 1; i < layers; ++i) work[i] = 0.0;
  }
  for (uint32_t i = 0; i < layers && i < 64; ++i) {
    if ((engramLayersMask >> i) & 1ull) work[i] *= 2.0;
  }
  return work;
}

PrefillHelperPlanner::PrefillHelperPlanner(uint32_t maxHelperLayers, std::vector<double> layerWork,
                                           uint32_t fixedLayers, uint32_t minTokens)
    : maxHelperLayers_(std::min<uint32_t>(maxHelperLayers, static_cast<uint32_t>(layerWork.size()))),
      layerWork_(std::move(layerWork)),
      fixedLayers_(fixedLayers),
      minTokens_(minTokens) {}

void PrefillHelperPlanner::seedHelperWarmup(uint32_t warmTokens, double warmSeconds) {
  if (!warmTokens || warmSeconds <= 0.0 || !maxHelperLayers_ || unitHelper_.has_value()) return;
  unitHelper_ = warmSeconds / (workRange(0, maxHelperLayers_) * static_cast<double>(warmTokens));
}

double PrefillHelperPlanner::workRange(uint32_t start, uint32_t end) const {
  const uint32_t s = std::min<uint32_t>(start, static_cast<uint32_t>(layerWork_.size()));
  const uint32_t e = std::min<uint32_t>(end, static_cast<uint32_t>(layerWork_.size()));
  double total = 0.0;
  for (uint32_t i = s; i < e; ++i) total += layerWork_[i];
  return std::max(total, 1e-6);
}

double PrefillHelperPlanner::linkSecondsPerToken(uint32_t k) const {
  if (!linkBps_.has_value() || *linkBps_ <= 0.0 || tokenBytes_.empty()) return 0.0;
  double knownSum = 0.0;
  size_t knownCount = 0;
  for (const auto &[layer, bytes] : tokenBytes_) {
    if (layer >= 0) {
      knownSum += bytes;
      ++knownCount;
    }
  }
  const double typical = knownCount > 0 ? (knownSum / static_cast<double>(knownCount)) : 0.0;
  double stateBytes = 0.0;
  for (uint32_t layer = 0; layer < k; ++layer) {
    const auto it = tokenBytes_.find(static_cast<int32_t>(layer));
    stateBytes += (it != tokenBytes_.end()) ? it->second : typical;
  }
  const auto boundaryIt = tokenBytes_.find(-1);
  const double boundaryBytes = (boundaryIt != tokenBytes_.end()) ? boundaryIt->second : 0.0;
  return (boundaryBytes + stateBytes) / (*linkBps_);
}

double PrefillHelperPlanner::predictSplitSeconds(uint32_t k, std::span<const uint32_t> chunkGrid,
                                                 double helperUnit) const {
  const double hostUnit = unitHost_.value_or(0.0);
  const double extra = unitExtra_.value_or(0.0);
  const uint32_t totalLayers = static_cast<uint32_t>(layerWork_.size());
  double tokens = 1.0, first = 0.0;
  if (!chunkGrid.empty()) {
    tokens = std::accumulate(chunkGrid.begin(), chunkGrid.end(), 0.0);
    first = static_cast<double>(chunkGrid.front());
  }
  const double mine = helperUnit * workRange(0, k);
  const double link = linkSecondsPerToken(k);
  const double rest = hostUnit * workRange(k, totalLayers) + extra;
  const double pace = std::max({mine, rest, link});
  return first * (mine + link) + tokens * pace;
}

uint32_t PrefillHelperPlanner::pickLayers(std::span<const uint32_t> chunkGrid) const {
  if (maxHelperLayers_ == 0) return 0;
  if (fixedLayers_ > 0) return std::min(fixedLayers_, maxHelperLayers_);
  if (!unitHelper_.has_value() || !unitHost_.has_value()) return maxHelperLayers_;

  uint32_t bestK = 1;
  double bestSeconds = predictSplitSeconds(1, chunkGrid, *unitHelper_);
  for (uint32_t k = 2; k <= maxHelperLayers_; ++k) {
    const double candidate = predictSplitSeconds(k, chunkGrid, *unitHelper_);
    if (candidate < bestSeconds) {
      bestSeconds = candidate;
      bestK = k;
    }
  }
  const double tokens = chunkGrid.empty() ? 1.0 : std::accumulate(chunkGrid.begin(), chunkGrid.end(), 0.0);
  double alone = tokens * (*unitHost_) * workRange(0, static_cast<uint32_t>(layerWork_.size()));
  alone *= aloneRatio_.has_value() ? (*aloneRatio_) : (1.0 - kTimeAloneBelow);
  // 仅当传输链路本身拖慢了总耗时（即便远端零算力耗时仍慢于本机）才彻底禁用远端 Helper。
  return (predictSplitSeconds(bestK, chunkGrid, 0.0) > alone) ? 0u : bestK;
}

void PrefillHelperPlanner::observeChunk(uint32_t layers, uint32_t tokens, double helperSeconds, double hostSeconds,
                                        double extraSeconds) {
  if (tokens < kObserveMinTokens || layers == 0 || layers >= layerWork_.size()) return;
  const double tok = static_cast<double>(tokens);
  const double hUnit = helperSeconds / (workRange(0, layers) * tok);
  const double mUnit = hostSeconds / (workRange(layers, static_cast<uint32_t>(layerWork_.size())) * tok);
  unitHelper_ = blendEwma(unitHelper_, hUnit);
  unitHost_ = blendEwma(unitHost_, mUnit);
  unitExtra_ = blendEwma(unitExtra_, extraSeconds / tok);
}

void PrefillHelperPlanner::observeAlone(uint32_t tokens, double seconds) {
  if (tokens < kObserveMinTokens || !unitHost_.has_value() || seconds <= 0.0) return;
  const double estimate =
      static_cast<double>(tokens) * (*unitHost_) * workRange(0, static_cast<uint32_t>(layerWork_.size()));
  if (estimate > 0.0) aloneRatio_ = blendEwma(aloneRatio_, seconds / estimate);
}

void PrefillHelperPlanner::observeLink(uint32_t chunkTokens, const std::map<int32_t, uint64_t> &bytesByKey,
                                       double recvSeconds) {
  uint64_t totalBytes = 0;
  for (const auto &[_, n] : bytesByKey) totalBytes += n;
  if (totalBytes >= kLinkMeasureMinBytes && recvSeconds > 0.0) {
    linkBps_ = blendEwma(linkBps_, static_cast<double>(totalBytes) / recvSeconds);
  }
  if (chunkTokens >= kObserveMinTokens) {
    for (const auto &[key, n] : bytesByKey) {
      tokenBytes_[key] = static_cast<double>(n) / static_cast<double>(chunkTokens);
    }
  }
}

PrefillHelperClient::PrefillHelperClient(int fd, std::string helloMetaJson)
    : fd_(fd), helloMetaJson_(std::move(helloMetaJson)), lastHeard_(AwakeClock::now()) {
  recvThread_ = std::thread([this] { receiveLoop(); });
}

PrefillHelperClient::~PrefillHelperClient() { close(); }

bool PrefillHelperClient::sendUnlocked(std::string_view metaJson, std::span<const WireArrayView> arrays) {
  std::lock_guard<std::mutex> lock(sendMutex_);
  if (fd_ < 0 || !alive()) return false;
  if (!sendFrame(fd_, metaJson, arrays, 30000)) {
    failAll("prefill helper send failed");
    return false;
  }
  return true;
}

bool PrefillHelperClient::submitJob(const std::string &jobId, std::span<const int32_t> tokens,
                                    std::span<const uint32_t> chunks, uint32_t layers, bool hasFeed,
                                    std::span<const WireArrayView> prefixArrays) {
  if (!alive() || tokens.empty() || chunks.empty()) return false;
  {
    std::lock_guard<std::mutex> lock(stateMutex_);
    if (jobs_.empty()) lastHeard_ = AwakeClock::now();
    jobs_[jobId] = std::make_shared<JobQueue>();
  }

  std::ostringstream meta;
  meta << "{\"op\":\"job\",\"job_id\":\"" << escapeJsonString(jobId) << "\",\"chunks\":[";
  for (size_t i = 0; i < chunks.size(); ++i) {
    if (i > 0) meta << ',';
    meta << chunks[i];
  }
  meta << "],\"layers\":" << layers << ",\"fewer_layers\":true";
  if (hasFeed) meta << ",\"feed\":true";
  meta << '}';

  std::vector<WireArrayView> arrays;
  arrays.reserve(1 + prefixArrays.size());
  arrays.push_back({
      .spec =
          {
              .name = "tokens",
              .dtype = "int32",
              .npDtype = "<i4",
              .shape = {1, static_cast<uint64_t>(tokens.size())},
              .byteSize = tokens.size() * sizeof(int32_t),
          },
      .bytes = {reinterpret_cast<const uint8_t *>(tokens.data()), tokens.size() * sizeof(int32_t)},
  });
  for (const WireArrayView &p : prefixArrays) arrays.push_back(p);

  if (!sendUnlocked(meta.str(), arrays)) {
    std::lock_guard<std::mutex> lock(stateMutex_);
    jobs_.erase(jobId);
    return false;
  }
  return true;
}

bool PrefillHelperClient::sendFeed(const std::string &jobId, uint32_t chunkIndex,
                                   std::span<const WireArrayView> arrays) {
  std::ostringstream meta;
  meta << "{\"op\":\"feed\",\"job_id\":\"" << escapeJsonString(jobId) << "\",\"index\":" << chunkIndex << '}';
  return sendUnlocked(meta.str(), arrays);
}

bool PrefillHelperClient::takeChunk(const std::string &jobId, HelperChunkResult &outResult, uint32_t timeoutMs) {
  std::shared_ptr<JobQueue> q;
  {
    std::lock_guard<std::mutex> lock(stateMutex_);
    const auto it = jobs_.find(jobId);
    if (it == jobs_.end()) return false;
    q = it->second;
  }
  const auto deadline = AwakeClock::now() + std::chrono::milliseconds(timeoutMs);
  std::unique_lock<std::mutex> lock(stateMutex_);
  const bool ready = cv_.wait_until(lock, deadline, [&] { return !q->items.empty() || q->closed || !alive(); });
  if (!ready) return false;
  if (q->items.empty()) {
    outResult = {};
    outResult.ok = false;
    outResult.error = lastError_.empty() ? "prefill helper connection closed" : lastError_;
    jobs_.erase(jobId);
    return true;
  }
  outResult = std::move(q->items.front());
  q->items.pop_front();
  const bool isError = !outResult.ok;
  if (isError) jobs_.erase(jobId);
  lock.unlock();

  if (!isError) {
    std::ostringstream ack;
    ack << "{\"op\":\"ack\",\"job_id\":\"" << escapeJsonString(jobId) << "\",\"index\":" << outResult.chunkIndex << '}';
    (void)sendUnlocked(ack.str(), {});
  }
  return true;
}

void PrefillHelperClient::cancelJob(const std::string &jobId) {
  {
    std::lock_guard<std::mutex> lock(stateMutex_);
    jobs_.erase(jobId);
  }
  std::ostringstream cancel;
  cancel << "{\"op\":\"cancel\",\"job_id\":\"" << escapeJsonString(jobId) << "\"}";
  (void)sendUnlocked(cancel.str(), {});
}

void PrefillHelperClient::close() {
  if (alive_.exchange(false, std::memory_order_acq_rel)) {
    std::lock_guard<std::mutex> lock(sendMutex_);
    if (fd_ >= 0) {
      (void)sendFrame(fd_, "{\"op\":\"bye\"}", {}, 1000);
      ::shutdown(fd_, SHUT_RDWR);
    }
  }
  if (recvThread_.joinable()) recvThread_.join();
  std::lock_guard<std::mutex> lock(sendMutex_);
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

bool PrefillHelperClient::stalled(double stallSeconds) const {
  if (!alive()) return false;
  std::lock_guard<std::mutex> lock(stateMutex_);
  if (jobs_.empty()) return false;
  const double silent = std::chrono::duration<double>(AwakeClock::now() - lastHeard_).count();
  return silent > stallSeconds;
}

std::string PrefillHelperClient::lastError() const {
  std::lock_guard<std::mutex> lock(stateMutex_);
  return lastError_;
}

void PrefillHelperClient::failAll(const std::string &reason) {
  alive_.store(false, std::memory_order_release);
  std::lock_guard<std::mutex> lock(stateMutex_);
  if (lastError_.empty()) lastError_ = reason;
  for (auto &[_, q] : jobs_) {
    HelperChunkResult err;
    err.ok = false;
    err.outOfMemory = outOfMemory_.load(std::memory_order_acquire);
    err.error = reason;
    q->items.push_back(std::move(err));
    q->closed = true;
  }
  cv_.notify_all();
}

void PrefillHelperClient::receiveLoop() {
  while (alive()) {
    WireFrame frame;
    double payloadSec = 0.0;
    if (!recvFrame(fd_, frame, 5000, &payloadSec)) {
      if (!alive()) return;
      // 检查是否仅为短时无数据超时：poll 超时且无在途错误时继续等；真实断链由下一轮检测。
      int err = 0;
      socklen_t errLen = sizeof(err);
      if (::getsockopt(fd_, SOL_SOCKET, SO_ERROR, &err, &errLen) != 0 || err != 0) {
        failAll("prefill helper socket disconnected");
        return;
      }
      // 探测对端是否已 EOF（MSG_PEEK 非阻塞探测）。
      uint8_t peek = 0;
      const ssize_t pr = ::recv(fd_, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
      if (pr == 0 || (pr < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
        failAll("prefill helper connection closed by peer");
        return;
      }
      continue;
    }

    std::string op, jobId;
    (void)extractJsonString(frame.metaJson, "op", op);
    (void)extractJsonString(frame.metaJson, "job_id", jobId);

    {
      std::lock_guard<std::mutex> lock(stateMutex_);
      lastHeard_ = AwakeClock::now();
    }

    if (op == "stopped") {
      stoppedByHelper_.store(true, std::memory_order_release);
      failAll("stopped on helper");
      return;
    }

    if (op == "error") {
      bool oom = false;
      (void)extractJsonBool(frame.metaJson, "out_of_memory", oom);
      if (oom) outOfMemory_.store(true, std::memory_order_release);
      std::string errMsg = "helper reported error";
      (void)extractJsonString(frame.metaJson, "error", errMsg);
      std::lock_guard<std::mutex> lock(stateMutex_);
      const auto it = jobs_.find(jobId);
      if (it != jobs_.end()) {
        HelperChunkResult res;
        res.ok = false;
        res.outOfMemory = oom;
        res.error = errMsg;
        it->second->items.push_back(std::move(res));
        it->second->closed = true;
        cv_.notify_all();
      }
      continue;
    }

    if (op == "chunk") {
      HelperChunkResult res;
      res.ok = true;
      res.recvSeconds = payloadSec;
      int64_t idx = 0, start = 0, size = 0, layersRan = 0;
      double sec = 0.0;
      if (extractJsonInt(frame.metaJson, "index", idx)) res.chunkIndex = static_cast<uint32_t>(idx);
      if (extractJsonInt(frame.metaJson, "start", start)) res.start = static_cast<uint32_t>(start);
      if (extractJsonInt(frame.metaJson, "size", size)) res.size = static_cast<uint32_t>(size);
      if (extractJsonInt(frame.metaJson, "layers", layersRan)) res.layersRan = static_cast<uint32_t>(layersRan);
      if (extractJsonDouble(frame.metaJson, "seconds", sec)) res.helperSeconds = sec;
      res.arrays = std::move(frame.arrays);

      std::lock_guard<std::mutex> lock(stateMutex_);
      const auto it = jobs_.find(jobId);
      if (it != jobs_.end()) {
        it->second->items.push_back(std::move(res));
        cv_.notify_all();
      }
    }
  }
}

} // namespace splash::model::helper
