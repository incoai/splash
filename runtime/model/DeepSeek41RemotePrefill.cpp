#include "model/DeepSeek41RemotePrefill.hpp"

#include "StderrLine.hpp"
#include "model/EngramHash.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <netdb.h>
#include <netinet/in.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>

namespace splash::model {

namespace {

// 功能：从环境变量解析正整数覆盖项，非法值回退默认值。
// 参数：name 环境变量名；fallback 默认值。
// 返回值：解析后的无符号 32 位整数。
uint32_t envUint32(const char *name, uint32_t fallback) {
  const char *raw = std::getenv(name);
  if (!raw || !*raw) return fallback;
  char *end = nullptr;
  const unsigned long val = std::strtoul(raw, &end, 10);
  return (end && *end == '\0' && val > 0) ? static_cast<uint32_t>(val) : fallback;
}

// 功能：建立带超时控制的 TCP 连接到 host:port。
// 参数：host 目标主机或 IP；port 端口；timeoutMs 连接超时毫秒数。
// 返回值：成功返回已连接 fd；失败返回 -1。
int connectTcpWithTimeout(const std::string &host, uint16_t port, uint32_t timeoutMs) {
  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo *res = nullptr;
  const std::string portStr = std::to_string(port);
  if (::getaddrinfo(host.c_str(), portStr.c_str(), &hints, &res) != 0 || !res) return -1;

  int sock = -1;
  for (addrinfo *p = res; p != nullptr; p = p->ai_next) {
    sock = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (sock < 0) continue;
    timeval tv{};
    tv.tv_sec = static_cast<time_t>(timeoutMs / 1000);
    tv.tv_usec = static_cast<suseconds_t>((timeoutMs % 1000) * 1000);
    (void)::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    if (::connect(sock, p->ai_addr, p->ai_addrlen) == 0) {
      timeval zero{};
      (void)::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &zero, sizeof(zero));
      (void)::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &zero, sizeof(zero));
      helper::tuneSocket(sock);
      break;
    }
    ::close(sock);
    sock = -1;
  }
  ::freeaddrinfo(res);
  return sock;
}

} // namespace

struct DeepSeek41RemotePrefill::ActiveJob final {
  uint64_t requestId = 0;
  std::string jobId;
  uint32_t layers = 0;
  bool needSelected = false;
  std::vector<uint32_t> prompt;
  std::vector<uint32_t> captureBoundaries;
  std::vector<std::pair<uint32_t, uint32_t>> chunks; // (offset, count)
  int fd = -1;

  std::mutex mutex;
  std::condition_variable cv;
  uint32_t nextConsumeIdx = 0;
  uint32_t sentCount = 0;
  uint32_t receivedCount = 0;
  std::deque<RemotePrefillChunk> ready;
  bool failed = false;
  bool cancelled = false;
  bool outOfMemory = false;
  std::string error;
};

std::optional<RemotePrefillConfig> DeepSeek41RemotePrefill::configFromEnv() {
  const char *raw = std::getenv("SPLASH_PREFILL_HELPER");
  if (!raw || !*raw) return std::nullopt;
  const std::string spec(raw);
  const size_t colon = spec.rfind(':');
  if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) return std::nullopt;

  RemotePrefillConfig cfg;
  cfg.host = spec.substr(0, colon);
  char *end = nullptr;
  const unsigned long port = std::strtoul(spec.c_str() + colon + 1, &end, 10);
  if (!end || *end != '\0' || port == 0 || port > 65535) return std::nullopt;
  cfg.port = static_cast<uint16_t>(port);

  if (const char *tokFile = std::getenv("SPLASH_PREFILL_HELPER_TOKEN_FILE"); tokFile && *tokFile) {
    cfg.tokenFile = tokFile;
  }
  cfg.fixedLayers = envUint32("SPLASH_PREFILL_HELPER_LAYERS", 0);
  cfg.minTokens = envUint32("SPLASH_PREFILL_HELPER_MIN_TOKENS", 20480);
  cfg.chunkTimeoutMs = envUint32("SPLASH_PREFILL_HELPER_TIMEOUT_MS", 45000);
  if (const char *dt = std::getenv("SPLASH_PREFILL_HELPER_H_DTYPE"); dt && *dt) {
    if (std::string_view(dt) == "float32" || std::string_view(dt) == "bfloat16") cfg.hDtype = dt;
  }
  return cfg;
}

DeepSeek41RemotePrefill::DeepSeek41RemotePrefill(RemotePrefillConfig config, const DeepSeek41Weights &weights,
                                                 uint32_t commandRows, bool cedEnabled)
    : config_(std::move(config)), weights_(weights), commandRows_(commandRows), cedEnabled_(cedEnabled) {
  std::ifstream tf(config_.tokenFile);
  std::string tok;
  if (tf && std::getline(tf, tok)) {
    while (!tok.empty() && (tok.back() == '\r' || tok.back() == '\n' || tok.back() == ' ')) tok.pop_back();
    tokenBytes_.assign(tok.begin(), tok.end());
  }
  if (tokenBytes_.empty()) {
    writeStderrLine("Prefill helper disabled: empty or unreadable token file " + config_.tokenFile);
    return;
  }
  (void)ensureConnected();
}

DeepSeek41RemotePrefill::~DeepSeek41RemotePrefill() {
  stopActiveJob(true);
  dropConnection("shutdown");
}

bool DeepSeek41RemotePrefill::ensureConnected() {
  std::lock_guard<std::mutex> lock(connMutex_);
  if (fd_ >= 0 && connected_.load(std::memory_order_acquire)) {
    // 非阻塞窥探对端是否已关闭连接（如 GX10 空闲期重启），避免首块发出后才发现断链。
    char probe = 0;
    const ssize_t n = ::recv(fd_, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
      connected_.store(false, std::memory_order_release);
      ::close(fd_);
      fd_ = -1;
      writeStderrLine("Prefill helper idle connection closed by peer; reconnecting");
    } else {
      return true;
    }
  }
  if (tokenBytes_.empty()) return false;
  if (hasFailedBefore_) {
    const double sinceFail = std::chrono::duration<double>(AwakeClock::now() - lastFailTime_).count();
    if (sinceFail < config_.reconnectCooldownSec) return false;
  }

  const int sock = connectTcpWithTimeout(config_.host, config_.port, 3000);
  if (sock < 0) {
    hasFailedBefore_ = true;
    lastFailTime_ = AwakeClock::now();
    writeStderrLine("Prefill helper unreachable at " + config_.host + ":" + std::to_string(config_.port) +
                    "; falling back to local M5 prefill");
    return false;
  }
  if (!helper::authenticateSocket(sock, tokenBytes_, false, 5000)) {
    ::close(sock);
    hasFailedBefore_ = true;
    lastFailTime_ = AwakeClock::now();
    writeStderrLine("Prefill helper HMAC authentication failed; falling back to local M5 prefill");
    return false;
  }
  helper::WireFrame hello;
  if (!helper::recvFrame(sock, hello, 5000)) {
    ::close(sock);
    hasFailedBefore_ = true;
    lastFailTime_ = AwakeClock::now();
    writeStderrLine("Prefill helper HELLO receive failed; falling back to local M5 prefill");
    return false;
  }

  std::string op;
  int64_t protocol = 0, layers = 0, warmTokens = 0;
  double warmSeconds = 0.0;
  std::string device;
  if (!helper::extractJsonString(hello.metaJson, "op", op) || op != "hello" ||
      !helper::extractJsonInt(hello.metaJson, "protocol", protocol) || protocol != helper::kProtocolVersion ||
      !helper::extractJsonInt(hello.metaJson, "layers", layers) || layers <= 0) {
    ::close(sock);
    hasFailedBefore_ = true;
    lastFailTime_ = AwakeClock::now();
    writeStderrLine("Prefill helper HELLO incompatible; falling back to local M5 prefill");
    return false;
  }
  (void)helper::extractJsonInt(hello.metaJson, "warm_tokens", warmTokens);
  (void)helper::extractJsonDouble(hello.metaJson, "warm_seconds", warmSeconds);
  (void)helper::extractJsonString(hello.metaJson, "device", device);

  const uint32_t maxSplit = std::min<uint32_t>(static_cast<uint32_t>(layers), weights_.layout.deepseek.candidateLayer);
  fd_ = sock;
  helperMaxLayers_ = maxSplit;
  connected_.store(true, std::memory_order_release);
  hasFailedBefore_ = false;

  {
    std::lock_guard<std::mutex> pLock(plannerMutex_);
    if (!planner_ || planner_->maxHelperLayers() != maxSplit) {
      const auto work = helper::deepSeek41LayerWork(weights_.layout.layers, weights_.layout.deepseek.engramLayers,
                                                    weights_.layout.deepseek.candidateLayer, cedEnabled_);
      planner_ =
          std::make_unique<helper::PrefillHelperPlanner>(maxSplit, work, config_.fixedLayers, config_.minTokens);
    }
    if (warmTokens > 0 && warmSeconds > 0.0) {
      planner_->seedHelperWarmup(static_cast<uint32_t>(warmTokens), warmSeconds);
    }
  }

  writeStderrLine("Prefill helper connected: " + config_.host + ":" + std::to_string(config_.port) + " (" +
                  (device.empty() ? std::string("remote GPU") : device) + ", layers=0.." +
                  std::to_string(maxSplit - 1) + ", h=" + config_.hDtype + ")");
  return true;
}

void DeepSeek41RemotePrefill::dropConnection(const std::string &reason, bool applyCooldown) {
  std::lock_guard<std::mutex> lock(connMutex_);
  connected_.store(false, std::memory_order_release);
  if (fd_ >= 0) {
    if (reason == "shutdown") (void)helper::sendFrame(fd_, "{\"op\":\"bye\"}", {}, 500);
    ::shutdown(fd_, SHUT_RDWR);
    ::close(fd_);
    fd_ = -1;
  }
  if (reason != "shutdown" && applyCooldown) {
    hasFailedBefore_ = true;
    lastFailTime_ = AwakeClock::now();
    writeStderrLine("Prefill helper disconnected (" + reason + "); local M5 prefill active");
  }
}

void DeepSeek41RemotePrefill::stopActiveJob(bool sendCancel) {
  std::shared_ptr<ActiveJob> job;
  {
    std::lock_guard<std::mutex> lock(jobMutex_);
    job = std::move(activeJob_);
  }
  if (!job) return;
  bool inFlight = false;
  {
    std::lock_guard<std::mutex> lk(job->mutex);
    job->cancelled = true;
    inFlight = (job->receivedCount < job->chunks.size()) && !job->failed;
  }
  job->cv.notify_all();
  if (sendCancel && inFlight) {
    // 中途取消在途作业时主动无冷却重连，立即唤醒阻塞中的 recvFrame 避免等待超时且零冷却恢复。
    dropConnection("cancel in-flight job", false);
  }
  if (feederThread_.joinable()) feederThread_.join();
  if (receiverThread_.joinable()) receiverThread_.join();
}

void DeepSeek41RemotePrefill::cancelRequest(uint64_t requestId) {
  bool matches = false;
  {
    std::lock_guard<std::mutex> lock(jobMutex_);
    matches = activeJob_ && activeJob_->requestId == requestId;
  }
  if (matches) stopActiveJob(true);
}

bool DeepSeek41RemotePrefill::startJobLocked(uint64_t requestId, std::span<const uint32_t> fullPrompt,
                                             uint32_t firstOffset, uint32_t firstCount,
                                             std::span<const uint32_t> captureBoundaries) {
  if (firstOffset != 0 || fullPrompt.size() < config_.minTokens) return false;
  if (!ensureConnected()) return false;

  // 按 Scheduler::uncontendedRows 完全一致的网格切分完整提示词，确保后续块大小严格对齐。
  std::vector<std::pair<uint32_t, uint32_t>> chunks;
  std::vector<uint32_t> grid;
  uint32_t pos = 0;
  const uint32_t total = static_cast<uint32_t>(fullPrompt.size());
  constexpr uint32_t kChunk = ExecutionLimits::prefillTokenBudget;
  while (pos < total) {
    const uint32_t rem = total - pos;
    uint32_t sz = firstCount;
    if (pos > 0) {
      if (rem <= kChunk || commandRows_ <= kChunk) {
        sz = std::min(rem, kChunk);
      } else {
        const uint32_t chunksCnt = (rem + kChunk - 1) / kChunk;
        const uint32_t groupCap = commandRows_ / kChunk;
        const uint32_t groupsCnt = (chunksCnt + groupCap - 1) / groupCap;
        sz = std::min(rem, ((chunksCnt + groupsCnt - 1) / groupsCnt) * kChunk);
      }
    }
    chunks.push_back({pos, sz});
    grid.push_back(sz);
    pos += sz;
  }

  uint32_t layers = 0;
  {
    std::lock_guard<std::mutex> pLock(plannerMutex_);
    layers = planner_ ? planner_->pickLayers(grid) : 0;
  }
  if (layers == 0) return false;

  const auto &d = weights_.layout.deepseek;
  const bool needSelected =
      DeepSeek41Dimensions::has(d.compressedLayers, layers) && !weights_.layers[layers].indexer;

  auto job = std::make_shared<ActiveJob>();
  job->requestId = requestId;
  job->jobId = "r" + std::to_string(requestId) + "-" + std::to_string(nextJobSeq_++);
  job->layers = layers;
  job->needSelected = needSelected;
  job->prompt.assign(fullPrompt.begin(), fullPrompt.end());
  job->captureBoundaries.assign(captureBoundaries.begin(), captureBoundaries.end());
  std::sort(job->captureBoundaries.begin(), job->captureBoundaries.end());
  job->captureBoundaries.erase(std::unique(job->captureBoundaries.begin(), job->captureBoundaries.end()),
                               job->captureBoundaries.end());
  job->chunks = std::move(chunks);
  job->fd = fd_;

  writeStderrLine("Prefill helper job " + job->jobId + ": " + std::to_string(total) + " tokens in " +
                  std::to_string(job->chunks.size()) + " chunks, K=" + std::to_string(layers));

  activeJob_ = job;
  feederThread_ = std::thread([this, job] { feederLoop(job); });
  receiverThread_ = std::thread([this, job] { receiverLoop(job); });
  return true;
}

void DeepSeek41RemotePrefill::feederLoop(std::shared_ptr<ActiveJob> job) {
  const auto &d = weights_.layout.deepseek;
  const uint32_t perToken = (d.engramNgram - 1) * d.engramHeads;
  const bool hasEngram0 = job->layers > 1 && DeepSeek41Dimensions::has(d.engramLayers, 1) && weights_.streamedTable;
  const EngramHashTables hash = weights_.engramHash();
  const uint64_t rowBytes = weights_.streamedTable ? weights_.streamedTable->table().rowBytes : 0;

  std::vector<uint32_t> rowIds(uint64_t{hash.layers} * hash.rowsPerLayer());
  std::vector<uint32_t> uniqueIds;
  std::vector<uint32_t> batchSlots;
  std::vector<uint32_t> table0Slots;
  std::vector<uint8_t> table0Staging;
  std::vector<int32_t> tokensI32;
  std::unordered_map<uint32_t, uint32_t> idToSlot;

  for (uint32_t idx = 0; idx < job->chunks.size(); ++idx) {
    // WINDOW=2 背压：未消费完的分块最多超前 2 块，控制 GX10 与主机内存峰值。
    {
      std::unique_lock<std::mutex> lk(job->mutex);
      job->cv.wait(lk, [&] {
        return job->cancelled || job->failed || (idx < job->nextConsumeIdx + helper::kWindowSize);
      });
      if (job->cancelled || job->failed) return;
    }

    const auto [offset, count] = job->chunks[idx];
    tokensI32.resize(count);
    for (uint32_t i = 0; i < count; ++i) tokensI32[i] = static_cast<int32_t>(job->prompt[offset + i]);

    uint32_t uniqueRows = 0;
    if (hasEngram0) {
      const uint64_t totalSlots = uint64_t{count} * perToken;
      table0Slots.resize(totalSlots);
      uniqueIds.clear();
      idToSlot.clear();
      idToSlot.reserve(totalSlots);
      const uint32_t firstRow0 = weights_.engramFirstRows[0];
      for (uint32_t r = 0; r < count; ++r) {
        engramRows(hash, job->prompt, offset + r, rowIds.data());
        for (uint32_t j = 0; j < perToken; ++j) {
          const uint32_t id = rowIds[j] + firstRow0;
          const auto [it, inserted] = idToSlot.emplace(id, static_cast<uint32_t>(uniqueIds.size()));
          if (inserted) uniqueIds.push_back(id);
          table0Slots[uint64_t{r} * perToken + j] = it->second;
        }
      }
      uniqueRows = static_cast<uint32_t>(uniqueIds.size());
      table0Staging.resize(uint64_t{uniqueRows} * rowBytes);
      // 分批按 <= kPrefillRows * perToken 暂存（严格不超过 SparseRowStore::stageRows 上限）。
      const uint32_t maxBatch = ExecutionLimits::prefillTokenBudget * perToken;
      batchSlots.resize(maxBatch);
      for (uint32_t pos = 0; pos < uniqueRows; pos += maxBatch) {
        const uint32_t n = std::min(maxBatch, uniqueRows - pos);
        (void)weights_.streamedTable->stage(
            std::span<const uint32_t>(uniqueIds).subspan(pos, n),
            std::span<uint8_t>(table0Staging).subspan(uint64_t{pos} * rowBytes, uint64_t{n} * rowBytes),
            std::span<uint32_t>(batchSlots).first(n), SparseRowUse::Prefill, true);
      }
    }

    const bool isLast = (idx + 1 == job->chunks.size());
    std::ostringstream meta;
    meta << "{\"op\":\"chunk_run\",\"job_id\":\"" << helper::escapeJsonString(job->jobId)
         << "\",\"index\":" << idx << ",\"start\":" << offset << ",\"size\":" << count
         << ",\"layers\":" << job->layers << ",\"need_ring\":true"
         << ",\"need_selected\":" << (job->needSelected ? "true" : "false")
         << ",\"reset\":" << (idx == 0 ? "true" : "false")
         << ",\"finish\":" << (isLast ? "true" : "false")
         << ",\"h_dtype\":\"" << config_.hDtype << "\"";
    bool anyCap = false;
    for (uint32_t cap : job->captureBoundaries) {
      if (cap > offset && cap < offset + count) {
        meta << (anyCap ? "," : ",\"capture_positions\":[") << cap;
        anyCap = true;
      }
    }
    if (anyCap) meta << "]";
    meta << "}";

    std::vector<helper::WireArrayView> views;
    views.reserve(3);
    views.push_back({
        .spec = {.name = "tokens", .dtype = "int32", .npDtype = "<i4", .shape = {count}},
        .bytes = {reinterpret_cast<const uint8_t *>(tokensI32.data()), tokensI32.size() * sizeof(int32_t)},
    });
    if (hasEngram0) {
      views.push_back({
          .spec = {.name = "e1.staging", .dtype = "uint8", .npDtype = "|u1", .shape = {uniqueRows, rowBytes}},
          .bytes = {table0Staging.data(), static_cast<size_t>(uint64_t{uniqueRows} * rowBytes)},
      });
      views.push_back({
          .spec = {.name = "e1.slots", .dtype = "uint32", .npDtype = "<u4", .shape = {count, perToken}},
          .bytes = {reinterpret_cast<const uint8_t *>(table0Slots.data()), table0Slots.size() * sizeof(uint32_t)},
      });
    }

    if (!helper::sendFrame(job->fd, meta.str(), views, config_.chunkTimeoutMs)) {
      std::lock_guard<std::mutex> lk(job->mutex);
      job->failed = true;
      job->error = "send chunk_run failed";
      job->cv.notify_all();
      return;
    }
    {
      std::lock_guard<std::mutex> lk(job->mutex);
      job->sentCount = idx + 1;
    }
  }
}

void DeepSeek41RemotePrefill::receiverLoop(std::shared_ptr<ActiveJob> job) {
  for (uint32_t expectedIdx = 0; expectedIdx < job->chunks.size();) {
    helper::WireFrame frame;
    double recvSec = 0.0;
    if (!helper::recvFrame(job->fd, frame, config_.chunkTimeoutMs, &recvSec)) {
      std::lock_guard<std::mutex> lk(job->mutex);
      if (!job->cancelled) {
        job->failed = true;
        job->error = "recv chunk frame failed or timed out";
      }
      job->cv.notify_all();
      return;
    }

    std::string op, jid;
    (void)helper::extractJsonString(frame.metaJson, "op", op);
    (void)helper::extractJsonString(frame.metaJson, "job_id", jid);
    if (op == "chunk" && jid != job->jobId) {
      // 丢弃前序已取消作业在途残留的旧分块帧，无需断开健康 TCP 连接。
      continue;
    }
    if (op == "error") {
      if (!jid.empty() && jid != job->jobId) continue;
      bool oom = false;
      std::string errMsg = "remote helper error";
      (void)helper::extractJsonBool(frame.metaJson, "out_of_memory", oom);
      (void)helper::extractJsonString(frame.metaJson, "error", errMsg);
      std::lock_guard<std::mutex> lk(job->mutex);
      job->failed = true;
      job->outOfMemory = oom;
      job->error = errMsg;
      job->cv.notify_all();
      return;
    }
    if (op != "chunk") {
      std::lock_guard<std::mutex> lk(job->mutex);
      job->failed = true;
      job->error = "unexpected wire frame op=" + op;
      job->cv.notify_all();
      return;
    }

    int64_t start = 0, size = 0, layersRan = 0;
    double helperSec = 0.0;
    (void)helper::extractJsonInt(frame.metaJson, "start", start);
    (void)helper::extractJsonInt(frame.metaJson, "size", size);
    (void)helper::extractJsonInt(frame.metaJson, "layers", layersRan);
    (void)helper::extractJsonDouble(frame.metaJson, "seconds", helperSec);

    // 统计链路吞吐并喂给动态切分规划器。
    std::map<int32_t, uint64_t> bytesByKey;
    for (const helper::WireArray &a : frame.arrays) {
      int32_t key = -1;
      if (a.spec.name.size() > 2 && a.spec.name[0] == 's' && a.spec.name[1] == ':') {
        const size_t dot = a.spec.name.find('.', 2);
        if (dot != std::string::npos) key = std::atoi(a.spec.name.substr(2, dot - 2).c_str());
      }
      bytesByKey[key] += a.bytes.size();
    }
    {
      std::lock_guard<std::mutex> pLock(plannerMutex_);
      if (planner_) planner_->observeLink(static_cast<uint32_t>(size), bytesByKey, recvSec);
    }

    RemotePrefillChunk chunk;
    chunk.requestId = job->requestId;
    chunk.offset = static_cast<uint32_t>(start);
    chunk.count = static_cast<uint32_t>(size);
    chunk.layersRan = static_cast<uint32_t>(layersRan);
    chunk.helperSeconds = helperSec;
    chunk.recvSeconds = recvSec;
    chunk.arrays = std::move(frame.arrays);

    {
      std::lock_guard<std::mutex> lk(job->mutex);
      job->ready.push_back(std::move(chunk));
      job->receivedCount = ++expectedIdx;
    }
    job->cv.notify_all();
  }
}

std::optional<RemotePrefillChunk> DeepSeek41RemotePrefill::acquireChunk(uint64_t requestId,
                                                                        std::span<const uint32_t> fullPrompt,
                                                                        uint32_t offset, uint32_t count,
                                                                        std::span<const uint32_t> captureBoundaries) {
  std::shared_ptr<ActiveJob> job;
  if (offset == 0) {
    stopActiveJob(true);
    std::lock_guard<std::mutex> lock(jobMutex_);
    if (!startJobLocked(requestId, fullPrompt, offset, count, captureBoundaries)) return std::nullopt;
    job = activeJob_;
  } else {
    std::lock_guard<std::mutex> lock(jobMutex_);
    if (!activeJob_ || activeJob_->requestId != requestId) return std::nullopt;
    job = activeJob_;
  }

  RemotePrefillChunk result;
  bool shouldDropConn = false;
  bool finished = false;
  std::string failReason;
  {
    std::unique_lock<std::mutex> lk(job->mutex);
    const auto deadline = AwakeClock::now() + std::chrono::milliseconds(config_.chunkTimeoutMs);
    const bool woke =
        job->cv.wait_until(lk, deadline, [&] { return !job->ready.empty() || job->failed || job->cancelled; });
    if (!woke) {
      job->failed = true;
      failReason = "chunk wait timeout";
      shouldDropConn = true;
    } else if (job->cancelled) {
      return std::nullopt;
    } else if (job->ready.empty()) {
      failReason = job->error.empty() ? "remote job failed" : job->error;
      shouldDropConn = !job->outOfMemory;
    } else {
      result = std::move(job->ready.front());
      job->ready.pop_front();
      ++job->nextConsumeIdx;
      finished = (job->nextConsumeIdx >= job->chunks.size());
    }
  }
  job->cv.notify_all();

  if (!failReason.empty()) {
    if (shouldDropConn) dropConnection(failReason);
    stopActiveJob(false);
    return std::nullopt;
  }
  if (result.offset != offset || result.count != count) {
    // 并发争用导致调度器临时缩块：仅取消当前远端作业并回退本地，保留健康 TCP 长连接。
    stopActiveJob(true);
    return std::nullopt;
  }
  if (finished) {
    stopActiveJob(false);
  }
  return result;
}

void DeepSeek41RemotePrefill::observeStage2(uint32_t layersRan, uint32_t tokens, double helperSeconds,
                                            double hostSeconds) {
  // 仅用已预热的满块（== commandRows_，如 8192）校准动态规划器，避免非标准尾块编译抖动污染 EWMA。
  if (tokens < commandRows_) return;
  std::lock_guard<std::mutex> lock(plannerMutex_);
  if (planner_) planner_->observeChunk(layersRan, tokens, helperSeconds, hostSeconds, 0.0);
}

void DeepSeek41RemotePrefill::observeAlone(uint32_t tokens, double seconds) {
  std::lock_guard<std::mutex> lock(plannerMutex_);
  if (planner_) planner_->observeAlone(tokens, seconds);
}

} // namespace splash::model
