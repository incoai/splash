#pragma once

#include "AwakeClock.hpp"
#include "model/PrefillHelperWire.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace splash::model::helper {

// 默认触发远端 Helper 预填充的最短提示词长度与观测门槛（与 oMLX session.py 对齐）。
inline constexpr uint32_t kDefaultMinTokens = 2048;
inline constexpr uint32_t kObserveMinTokens = 1024;
inline constexpr uint64_t kLinkMeasureMinBytes = 32ull << 20;
inline constexpr double kEwmaAlpha = 0.5;
inline constexpr double kTimeAloneBelow = 0.1;

// 功能：生成 DeepSeek-V4.1 各层相对预填充工作量权重向量（CED 解码层裁剪 + Engram 双倍权重）。
// 参数：layers 模型总层数（40）；engramLayersMask Engram 层位掩码（如 1<<1 | 1<<14）；
//      cedMidpoint CED 解码起始层（20）；cedEnabled 是否开启 CED。
// 返回值：长度为 layers 的相对耗时权重数组。
std::vector<double> deepSeek41LayerWork(uint32_t layers, uint64_t engramLayersMask, uint32_t cedMidpoint,
                                        bool cedEnabled);

// 远端 Helper 会话的动态切分规划器与观测遥测（移植自 oMLX prefill_helper/session.py）。
class PrefillHelperPlanner final {
public:
  // 功能：构造预填充切分规划器。
  // 参数：maxHelperLayers Helper 驻留的最大层数；layerWork 模型各层相对工作量；
  //      fixedLayers 可选固定层数（>0 时跳过动态选择）；minTokens 启用 Helper 的最小 token 数。
  // 返回值：无。
  PrefillHelperPlanner(uint32_t maxHelperLayers, std::vector<double> layerWork, uint32_t fixedLayers = 0,
                       uint32_t minTokens = kDefaultMinTokens);

  // 功能：设置从 Helper HELLO 帧拿到的初始预热速度估算。
  // 参数：warmTokens 预热 token 数；warmSeconds 预热耗时（秒）。
  // 返回值：无。
  void seedHelperWarmup(uint32_t warmTokens, double warmSeconds);

  // 功能：根据当前已测算力与链路带宽，选择下一请求的最优切分层数 K（返回 0 表示应退回本机执行）。
  // 参数：chunkGrid 本次预填充的分块大小序列（可空，空时按稳态单 token 估算）。
  // 返回值：最优卸载层数 K ∈ [0, maxHelperLayers]。
  [[nodiscard]] uint32_t pickLayers(std::span<const uint32_t> chunkGrid = {}) const;

  // 功能：将单个分块的远端与本地实测耗时折叠进 EWMA 算力模型。
  // 参数：layers 卸载层数 K；tokens 本块 token 数；helperSeconds 远端耗时；hostSeconds 本地耗时；extraSeconds 额外开销。
  // 返回值：无。
  void observeChunk(uint32_t layers, uint32_t tokens, double helperSeconds, double hostSeconds,
                    double extraSeconds = 0.0);

  // 功能：记录一次单机完整预填充耗时，用于校准相对比例 aloneRatio。
  // 参数：tokens 提示词 token 数；seconds 本地单机完整耗时（秒）。
  // 返回值：无。
  void observeAlone(uint32_t tokens, double seconds);

  // 功能：记录一次分块载荷接收带宽与按层归属的每 token 传输字节数（key=-1 为跨界激活，key>=0 为对应层状态）。
  // 参数：chunkTokens 本块 token 数；bytesByKey 各归属键字节数；recvSeconds 载荷接收秒数。
  // 返回值：无。
  void observeLink(uint32_t chunkTokens, const std::map<int32_t, uint64_t> &bytesByKey, double recvSeconds);

  // 功能：估算给定切分层 K 与输入分块序列下的流水线总耗时（秒）。
  // 参数：k 切分层数；chunkGrid 分块大小序列；helperUnit 远端单工作量单 token 耗时（秒）。
  // 返回值：预测端到端总耗时（秒）。
  [[nodiscard]] double predictSplitSeconds(uint32_t k, std::span<const uint32_t> chunkGrid, double helperUnit) const;

  // 功能：返回给定切分层 K 下每 token 的链路传输耗时（秒）。
  // 参数：k 切分层数。
  // 返回值：链路耗时（秒/token），尚无链路测量时返回 0。
  [[nodiscard]] double linkSecondsPerToken(uint32_t k) const;

  [[nodiscard]] uint32_t maxHelperLayers() const noexcept { return maxHelperLayers_; }
  [[nodiscard]] uint32_t minTokens() const noexcept { return minTokens_; }
  [[nodiscard]] std::optional<double> unitHelper() const noexcept { return unitHelper_; }
  [[nodiscard]] std::optional<double> unitHost() const noexcept { return unitHost_; }
  [[nodiscard]] std::optional<double> linkBps() const noexcept { return linkBps_; }

private:
  [[nodiscard]] double workRange(uint32_t start, uint32_t end) const;

  uint32_t maxHelperLayers_ = 0;
  std::vector<double> layerWork_;
  uint32_t fixedLayers_ = 0;
  uint32_t minTokens_ = kDefaultMinTokens;
  std::optional<double> unitHelper_;
  std::optional<double> unitHost_;
  std::optional<double> unitExtra_;
  std::optional<double> aloneRatio_;
  std::optional<double> linkBps_;
  std::map<int32_t, double> tokenBytes_;
};

// 从 Helper 返回的单个分块结果（若 ok=false 则触发本地无缝回退）。
struct HelperChunkResult final {
  bool ok = false;
  bool outOfMemory = false;
  uint32_t chunkIndex = 0;
  uint32_t start = 0;
  uint32_t size = 0;
  uint32_t layersRan = 0;
  double helperSeconds = 0.0;
  double recvSeconds = 0.0;
  std::string error;
  std::vector<WireArray> arrays;
};

// 与远端 Prefill Helper 交互的多线程客户端：维护 WINDOW=2 背压、ack、cancel、停顿检测与故障回退。
class PrefillHelperClient final {
public:
  // 功能：接管已完成鉴权的已连接 TCP 套接口并启动后台接收线程。
  // 参数：fd 已鉴权套接口（由本类接管关闭）；helloMetaJson Helper 发回的 HELLO 元信息 JSON。
  // 返回值：无。
  PrefillHelperClient(int fd, std::string helloMetaJson);
  ~PrefillHelperClient();

  PrefillHelperClient(const PrefillHelperClient &) = delete;
  PrefillHelperClient &operator=(const PrefillHelperClient &) = delete;

  // 功能：提交一个多块预填充作业并可附加前缀缓存状态。
  // 参数：jobId 作业唯一标识；tokens 提示词 token 序列；chunks 分块大小列表；layers 请求卸载层数 K；
  //      hasFeed 是否启用分块前向喂入（如 Engram 行）；prefixArrays 可选前缀缓存张量视图。
  // 返回值：发送成功返回 true；连接异常返回 false（调用方应立刻回退本地计算）。
  bool submitJob(const std::string &jobId, std::span<const int32_t> tokens, std::span<const uint32_t> chunks,
                 uint32_t layers, bool hasFeed = false, std::span<const WireArrayView> prefixArrays = {});

  // 功能：向正在执行的作业喂入某分块的主机侧输入张量（如表 0 Engram 行）。
  // 参数：jobId 作业标识；chunkIndex 分块下标；arrays 待喂入张量列表。
  // 返回值：发送成功返回 true。
  bool sendFeed(const std::string &jobId, uint32_t chunkIndex, std::span<const WireArrayView> arrays);

  // 功能：阻塞等待并取出指定作业的下一个分块结果，自动发送 ack 释放 WINDOW=2 流控窗口。
  // 参数：jobId 作业标识；outResult 输出分块结果；timeoutMs 最大等待毫秒数。
  // 返回值：在超时内收到分块或明确错误帧返回 true；超时未到达返回 false。
  bool takeChunk(const std::string &jobId, HelperChunkResult &outResult, uint32_t timeoutMs = 30000);

  // 功能：取消远端在途作业，释放 Helper 队列。
  // 参数：jobId 作业标识。
  // 返回值：无。
  void cancelJob(const std::string &jobId);

  // 功能：有序关闭连接（尝试发送 bye 帧并等待接收线程退出）。
  // 参数：无。
  // 返回值：无。
  void close();

  // 功能：检查是否存在在途作业但远端静默超过阈值秒数（用于检测死锁或无 FIN 断线）。
  // 参数：stallSeconds 静默超时阈值（秒）。
  // 返回值：发生停顿返回 true。
  [[nodiscard]] bool stalled(double stallSeconds) const;

  [[nodiscard]] bool alive() const noexcept { return alive_.load(std::memory_order_acquire); }
  [[nodiscard]] bool outOfMemory() const noexcept { return outOfMemory_.load(std::memory_order_acquire); }
  [[nodiscard]] bool stoppedByHelper() const noexcept { return stoppedByHelper_.load(std::memory_order_acquire); }
  [[nodiscard]] const std::string &helloMeta() const noexcept { return helloMetaJson_; }
  [[nodiscard]] std::string lastError() const;

private:
  struct JobQueue final {
    std::deque<HelperChunkResult> items;
    bool closed = false;
  };

  bool sendUnlocked(std::string_view metaJson, std::span<const WireArrayView> arrays);
  void receiveLoop();
  void failAll(const std::string &reason);

  int fd_ = -1;
  std::string helloMetaJson_;
  std::atomic<bool> alive_{true};
  std::atomic<bool> outOfMemory_{false};
  std::atomic<bool> stoppedByHelper_{false};

  mutable std::mutex sendMutex_;
  mutable std::mutex stateMutex_;
  std::condition_variable cv_;
  std::map<std::string, std::shared_ptr<JobQueue>> jobs_;
  std::string lastError_;
  AwakeClock::time_point lastHeard_;
  std::thread recvThread_;
};

} // namespace splash::model::helper
