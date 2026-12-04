#pragma once

#include "AwakeClock.hpp"
#include "model/DeepSeek41.hpp"
#include "model/PrefillHelperSession.hpp"
#include "model/PrefillHelperWire.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace splash::model {

// 远端 GX10 Prefill Helper 运行配置（由环境变量解析，默认未配置时零开销关闭）。
struct RemotePrefillConfig final {
  std::string host;
  uint16_t port = 0;
  std::string tokenFile = "/Users/ai/llm/secrets/splash-helper-key";
  uint32_t fixedLayers = 0;      // 0 表示由 PrefillHelperPlanner 动态选层
  uint32_t minTokens = 20480;    // 低于此长度的提示词直接在 M5 本地完成（避免 1–2 块流水线填满气泡）
  std::string hDtype = "bfloat16"; // "bfloat16"（默认半带宽）或 "float32"
  uint32_t chunkTimeoutMs = 45000;
  double reconnectCooldownSec = 10.0;

  [[nodiscard]] bool enabled() const noexcept { return !host.empty() && port != 0; }
};

// 从远端 Helper 收到的单次预填充命令（最多 8192 token）跨界结果包。
struct RemotePrefillChunk final {
  uint64_t requestId = 0;
  uint32_t offset = 0;
  uint32_t count = 0;
  uint32_t layersRan = 0;
  double helperSeconds = 0.0;
  double recvSeconds = 0.0;
  std::vector<helper::WireArray> arrays;
};

// 管理 M5 Ultra ↔ GX10 的持久化鉴权 TCP 连接、双缓冲异步 Engram 喂入流水线、
// 动态分层规划（PrefillHelperPlanner）以及断链/OOM 自动无缝本地回退。
class DeepSeek41RemotePrefill final {
public:
  // 功能：从环境变量（SPLASH_PREFILL_HELPER 等）解析远端 Helper 配置。
  // 参数：无。
  // 返回值：若未配置 SPLASH_PREFILL_HELPER 则返回 std::nullopt。
  [[nodiscard]] static std::optional<RemotePrefillConfig> configFromEnv();

  // 功能：构造 DeepSeek-V4.1 远端预填充协调器并尝试建立初始鉴权连接。
  // 参数：config 远端配置；weights DeepSeek-V4.1 权重引用（用于表 0 Engram 哈希与暂存）；
  //      commandRows 单次预填充命令最大行数（8192）；cedEnabled 是否启用 CED。
  // 返回值：无。
  DeepSeek41RemotePrefill(RemotePrefillConfig config, const DeepSeek41Weights &weights, uint32_t commandRows,
                          bool cedEnabled);
  ~DeepSeek41RemotePrefill();

  DeepSeek41RemotePrefill(const DeepSeek41RemotePrefill &) = delete;
  DeepSeek41RemotePrefill &operator=(const DeepSeek41RemotePrefill &) = delete;

  // 功能：为当前预填充命令获取 GX10 执行完 [0, K) 的跨界结果；首块时启动后台异步流水线提前喂入后续分块。
  //      若远端不可用、超时、OOM 或动态规划返回 K=0，则立刻返回 std::nullopt 以便调用方无缝回退本地。
  // 参数：requestId 请求唯一 ID；fullPrompt 完整提示词 token 数组；offset 本命令起始偏移；count 本命令 token 数；
  //      captureBoundaries 请求计划中的全部前缀状态捕获边界（供 GX10 在块内精确截留滑动窗口环）。
  // 返回值：成功时返回 RemotePrefillChunk；需回退本机计算时返回 std::nullopt。
  [[nodiscard]] std::optional<RemotePrefillChunk> acquireChunk(uint64_t requestId,
                                                               std::span<const uint32_t> fullPrompt,
                                                               uint32_t offset, uint32_t count,
                                                               std::span<const uint32_t> captureBoundaries = {});

  // 功能：向动态规划器反馈本块的 M5 Stage 2 实测耗时以持续校准最优切分层 K。
  // 参数：layersRan 远端执行的层数 K；tokens 本块 token 数；helperSeconds 远端耗时；hostSeconds 本地 Stage 2 耗时。
  // 返回值：无。
  void observeStage2(uint32_t layersRan, uint32_t tokens, double helperSeconds, double hostSeconds);

  // 功能：向动态规划器反馈一次单机完整预填充耗时，校准 aloneRatio。
  // 参数：tokens 提示词 token 数；seconds 本地单机耗时（秒）。
  // 返回值：无。
  void observeAlone(uint32_t tokens, double seconds);

  // 功能：当请求结束、被取消或中途放弃时，立即取消远端在途作业并停止后台喂入线程。
  // 参数：requestId 请求 ID。
  // 返回值：无。
  void cancelRequest(uint64_t requestId);

  // 功能：查询当前远端连接是否处于活跃健康状态。
  // 返回值：健康返回 true。
  [[nodiscard]] bool connected() const noexcept { return connected_.load(std::memory_order_acquire); }

private:
  struct ActiveJob;

  bool ensureConnected();
  void dropConnection(const std::string &reason, bool applyCooldown = true);
  bool startJobLocked(uint64_t requestId, std::span<const uint32_t> fullPrompt, uint32_t firstOffset,
                      uint32_t firstCount, std::span<const uint32_t> captureBoundaries);
  void stopActiveJob(bool sendCancel);
  void feederLoop(std::shared_ptr<ActiveJob> job);
  void receiverLoop(std::shared_ptr<ActiveJob> job);

  RemotePrefillConfig config_;
  const DeepSeek41Weights &weights_;
  uint32_t commandRows_ = 8192;
  bool cedEnabled_ = true;
  std::vector<uint8_t> tokenBytes_;

  mutable std::mutex connMutex_;
  int fd_ = -1;
  uint32_t helperMaxLayers_ = 0;
  std::atomic<bool> connected_{false};
  AwakeClock::time_point lastFailTime_{};
  bool hasFailedBefore_ = false;

  mutable std::mutex plannerMutex_;
  std::unique_ptr<helper::PrefillHelperPlanner> planner_;

  std::mutex jobMutex_;
  std::shared_ptr<ActiveJob> activeJob_;
  std::thread feederThread_;
  std::thread receiverThread_;
  uint64_t nextJobSeq_ = 1;
};

} // namespace splash::model
