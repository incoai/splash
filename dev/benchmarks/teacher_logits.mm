// Teacher-forced next-token logits of the production runtime, for numerical
// parity checks against another engine fed the same token ids.
//
//   teacher-logits METALLIB MODEL_ROOT TOKENS OUTPUT --window END:ROWS [--window END:ROWS...]
//                  [--kv-format int8|bf16] [--state-format fp32|bf16] [--activations auto|bf16]
//                  [--weights original|auto] [--expert-memory SIZE] [--ple-memory SIZE] [--captures yes]
//                  [--draft yes] [--captured-rows FILE]
//
// TOKENS holds little-endian uint32 token ids, read as they are: no BOS, no
// chat template. For each window a cold request prefills ids [0, END - ROWS)
// and then decodes ROWS positions teacher-forced through the production
// verify: a thinking budget of no tokens whose end is the true continuation
// makes each verify row select the next true id and replaces the draft's
// proposals with them, so every cycle retains all its rows (the runtime's
// thinking cutoff); a sentinel id that is not in the window closes the end.
// OUTPUT-END.f32 receives ROWS + 1 rows of the target's vocabulary of fp32
// logits for positions END - ROWS - 1 .. END - 1, position p's predicting
// id p + 1: the row of the prefill's final position, then the verify rows,
// which RuntimeInstrumentation::lastLogits reads after each command. With
// --captures yes, OUTPUT-END.captures.f32 receives, of a window whose prefill
// is one command, the rows of the target layers the model's draft reads (its
// target_layer_ids: each layer's output rows, or the rows passed into each
// and past them the final norm's where the family's drafts read layer inputs,
// QwenTargetDimensions::draftReadsLayerInputs) at positions
// 0 .. END - ROWS - 1, as the draft captures them
// (RuntimeInstrumentation::lastCapturedRows), in fp32: a row per position of
// each layer's hidden values in the draft's layer order, which a reference's
// residuals compare with. With --draft yes, OUTPUT-END.draft.json receives
// the draft's lattice of the window's first decode cycle
// (RuntimeInstrumentation::lastDraftLattice): its anchor, the first forced
// id, at position END - ROWS, after its context of the positions before,
// each proposal position's candidates, their unary scores and the edges to
// them from the position before's candidates, and the first position's
// probabilities after the anchor, which a reference draft fed the same
// context rows (--captures yes) and ids compares with. With --captured-rows
// FILE, each window's draft reads FILE's rows at positions 0 .. END - ROWS -
// 1 in place of those its target captured
// (RuntimeInstrumentation::replaceCapturedRows): fp32 rows laid out as
// --captures yes writes them, each value a bf16, such as a reference's
// captured rows, so that Splash's draft and the reference's read the same.

#include "engine/MemoryGovernor.hpp"
#include "engine/Types.hpp"
#include "metal/MetalBackend.hpp"
#include "model/Bfloat16.hpp"
#include "model/ModelFactory.hpp"
#include "model/PrefillHelperWire.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "model/SsdReaders.hpp"
#include "ops/PageStorage.hpp"
#include "tools/LoadOptions.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <arpa/inet.h>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <netinet/in.h>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <variant>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

constexpr uint32_t kRows = model::ExecutionLimits::draftQueryRows;

struct Window final {
  uint32_t end = 0;
  uint32_t rows = 0;
};

uint64_t parseNumber(std::string_view text, std::string_view label) {
  uint64_t value = 0;
  auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || !value)
    throw std::invalid_argument(std::string(label) + " must be a positive integer");
  return value;
}

// END:ROWS, ROWS a positive multiple of the verify rows below END.
Window parseWindow(std::string_view text) {
  const size_t colon = text.find(':');
  if (colon == std::string_view::npos)
    throw std::invalid_argument("--window takes END:ROWS");
  const Window window{static_cast<uint32_t>(parseNumber(text.substr(0, colon), "a window's END")),
                      static_cast<uint32_t>(parseNumber(text.substr(colon + 1), "a window's ROWS"))};
  if (window.rows % kRows || window.rows >= window.end)
    throw std::invalid_argument("a window's ROWS must be a multiple of " + std::to_string(kRows) +
                                " below its END");
  return window;
}

std::vector<uint32_t> readTokens(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  const std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
  if (!file || bytes.size() % sizeof(uint32_t))
    throw std::runtime_error("cannot read uint32 token ids from " + path.string());
  std::vector<uint32_t> tokens(bytes.size() / sizeof(uint32_t));
  std::memcpy(tokens.data(), bytes.data(), bytes.size());
  return tokens;
}

// The logits a window collects, and how well they predict the true ids.
class WindowLogits final {
public:
  WindowLogits(uint32_t rows, uint32_t vocabulary)
      : vocabulary_(vocabulary), logits_(uint64_t{rows} * vocabulary) {}

  void put(uint32_t row, std::span<const float> logits, uint32_t next) {
    std::copy(logits.begin(), logits.end(), logits_.begin() + uint64_t{row} * vocabulary_);
    const auto top = std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (const float logit : logits)
      sum += std::exp(double(logit) - *top);
    negativeLogLikelihood_ += std::log(sum) + *top - logits[next];
    correct_ += static_cast<uint32_t>(top - logits.begin()) == next;
    ++filled_;
  }

  void write(const std::filesystem::path &path) const {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(logits_.data()),
               static_cast<std::streamsize>(logits_.size() * sizeof(float)));
    if (!file)
      throw std::runtime_error("cannot write " + path.string());
  }

  [[nodiscard]] double meanNegativeLogLikelihood() const { return negativeLogLikelihood_ / filled_; }
  [[nodiscard]] double accuracy() const { return double(correct_) / filled_; }

private:
  uint32_t vocabulary_;
  std::vector<float> logits_;
  double negativeLogLikelihood_ = 0.0;
  uint32_t correct_ = 0;
  uint32_t filled_ = 0;
};

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

// The draft's lattice of the last decode cycle of lane 0, alone in its step,
// as JSON arrays in its order (RuntimeInstrumentation::DraftLattice).
void writeDraftLattice(const model::Runtime &executor, const std::string &path, uint32_t position, uint32_t anchor) {
  const model::RuntimeInstrumentation::DraftLattice lattice =
      model::RuntimeInstrumentation::lastDraftLattice(executor, 0, 1);
  std::ofstream file(path);
  file << std::setprecision(9) << "{\"position\": " << position << ", \"anchor\": " << anchor;
  const auto list = [&](const char *name, const auto &values) {
    file << ", \"" << name << "\": [";
    for (size_t index = 0; index < values.size(); ++index)
      file << (index ? ", " : "") << values[index];
    file << ']';
  };
  list("candidates", lattice.candidates);
  list("unary", lattice.unary);
  list("edges", lattice.edges);
  list("first", lattice.first);
  file << "}\n";
  require(static_cast<bool>(file), "cannot write " + path);
}

// 缓存一致性三臂对照模式：cold 为正常冷预填充；split 为在边界处额外切块但保持同一状态道；
// restore 为在边界处执行 snapshot + end + beginColdRequest + beginRestore 完整状态恢复后再续跑后缀。
enum class RestoreMode { Cold, Split, Restore };

// 功能：解析命令行 --restore-mode 参数（cold / split / restore）。
// 参数：value 命令行字符串。
// 返回值：对应的 RestoreMode 枚举值。
RestoreMode parseRestoreMode(std::string_view value) {
  if (value == "cold") return RestoreMode::Cold;
  if (value == "split") return RestoreMode::Split;
  if (value == "restore") return RestoreMode::Restore;
  throw std::invalid_argument("--restore-mode takes cold, split, or restore");
}

// 分阶段预填充跨 TCP 回环配置与累计统计（B1/B2 真机 764B 等效性验证）。
struct SplitStageConfig final {
  uint32_t splitLayer = 0;
  uint32_t totalLayers = 0;
  bool bf16Streams = false;
  int clientFd = -1;
  int serverFd = -1;
  uint64_t totalWireBytes = 0;
  uint64_t totalKvBytes = 0;
  double totalWireSeconds = 0.0;
};

// 功能：建立一对经双向 HMAC-SHA256 鉴权的 127.0.0.1 TCP 回环套接口，用于跨段张量真实线协议传输验证。
// 参数：cfg 分阶段配置引用（写入 clientFd 与 serverFd）。
// 返回值：无（失败抛异常）。
void openAuthenticatedLoopback(SplitStageConfig &cfg) {
  const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
  require(listener >= 0, "failed to create loopback listener socket");
  int one = 1;
  (void)::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  require(::bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0 && ::listen(listener, 1) == 0,
          "failed to bind/listen loopback socket");
  socklen_t len = sizeof(addr);
  require(::getsockname(listener, reinterpret_cast<sockaddr *>(&addr), &len) == 0, "getsockname failed");
  const int client = ::socket(AF_INET, SOCK_STREAM, 0);
  require(client >= 0, "failed to create loopback client socket");
  int server = -1;
  std::thread acceptThread([&] { server = ::accept(listener, nullptr, nullptr); });
  const int connRc = ::connect(client, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
  acceptThread.join();
  ::close(listener);
  require(connRc == 0 && server >= 0, "failed to connect loopback TCP pair");
  model::helper::tuneSocket(client);
  model::helper::tuneSocket(server);
  const std::string tokenStr = "splash-teacher-logits-b1-split-verify";
  const std::span<const uint8_t> token{reinterpret_cast<const uint8_t *>(tokenStr.data()), tokenStr.size()};
  bool serverAuthed = false;
  std::thread authThread([&] { serverAuthed = model::helper::authenticateSocket(server, token, true, 10000); });
  const bool clientAuthed = model::helper::authenticateSocket(client, token, false, 10000);
  authThread.join();
  require(clientAuthed && serverAuthed, "loopback mutual HMAC authentication failed");
  cfg.clientFd = client;
  cfg.serverFd = server;
}

// 功能：按给定偏移区间分块执行预填充（可选经真实认证 TCP 回环切分 [0,K) 与 [K,40) 并涂污验真），
//      到达提示末尾时校验首个强制 token。
// 参数：executor 运行时实例；id 请求 ID；prompt 完整提示 token；pages/windowTables KV 页表；
//      kvStorage KV 页存储（供导出/涂污/恢复压缩 FP4 KV 页）；splitCfg 分阶段回环配置；
//      begin/end 本段预填充起止位置；start 提示总长度；firstForced 提示末尾首个强制目标 token。
// 返回值：无（失败时抛异常）。
void prefillRange(model::Runtime &executor, uint64_t id, std::span<const uint32_t> prompt,
                  std::span<const uint32_t> pages, std::span<const std::vector<uint32_t>> windowTables,
                  kv::PageStorage &kvStorage, SplitStageConfig &splitCfg, uint32_t begin, uint32_t end,
                  uint32_t start, uint32_t firstForced) {
  const uint32_t chunk = executor.commandLimits().commandRows;
  const uint32_t kPrefillChunkRows = model::ExecutionLimits::prefillTokenBudget;
  for (uint32_t offset = begin; offset < end;) {
    const uint32_t count = std::min(chunk, end - offset);
    BatchPlan plan{.kind = WorkKind::Prefill, .items = {{id, count, offset}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item{id, offset, count, pages, 1};
    item.windowTables = windowTables;
    item.inputTokens = prompt.subspan(offset, count);
    std::vector<ModelStepResult> results;
    if (splitCfg.splitLayer == 0) {
      results = executor.prefill(plan, std::span(&item, 1));
    } else {
      // Stage 1：[0, splitLayer)
      const auto stage1 = model::RuntimeInstrumentation::prefillStageRange(
          executor, plan, std::span(&item, 1), 0, splitCfg.splitLayer);
      require(stage1.size() == 1 && stage1[0].failure.empty(),
              "stage1 prefill failed: " + (stage1.empty() ? std::string("no result") : stage1[0].failure));

      std::vector<uint32_t> chunkRows;
      for (uint32_t rem = count; rem > 0;) {
        const uint32_t r = std::min(kPrefillChunkRows, rem);
        chunkRows.push_back(r);
        rem -= r;
      }
      // 导出跨界张量（h、pre 及按需 selected）并导出/涂污 Stage 1 写入的压缩 FP4 KV 页。
      std::vector<model::helper::WireArray> payload = model::RuntimeInstrumentation::exportDeepSeek41PrefillStage(
          executor, chunkRows, splitCfg.splitLayer, splitCfg.bf16Streams);
      const std::vector<uint32_t> sources =
          model::RuntimeInstrumentation::deepSeek41KvSourcesBefore(executor, splitCfg.splitLayer);
      const uint32_t firstPage = offset / kv::kPageTokens;
      const uint32_t lastPage = (offset + count - 1) / kv::kPageTokens;
      uint64_t kvBytesThisCmd = 0;
      for (uint32_t source : sources) {
        for (uint32_t p = firstPage; p <= lastPage; ++p) {
          const auto spans = kvStorage.layerSpans(pages[p], source);
          for (uint32_t part = 0; part < spans.size(); ++part) {
            if (spans[part].empty()) continue;
            model::helper::WireArray arr;
            arr.spec.name = "kv.s" + std::to_string(source) + ".p" + std::to_string(p) + ".k" + std::to_string(part);
            arr.spec.dtype = "uint8";
            arr.spec.npDtype = "|u1";
            arr.spec.shape = {static_cast<uint64_t>(spans[part].size())};
            arr.spec.byteSize = static_cast<uint64_t>(spans[part].size());
            arr.bytes.resize(spans[part].size());
            std::memcpy(arr.bytes.data(), spans[part].data(), spans[part].size());
            // 涂污本地 GPU KV 页，证明 Stage 2 必须且完全依赖网络收到的 FP4 KV 页。
            std::fill(spans[part].begin(), spans[part].end(), std::byte{0xff});
            kvBytesThisCmd += arr.bytes.size();
            payload.push_back(std::move(arr));
          }
        }
      }

      std::vector<model::helper::WireArrayView> views;
      views.reserve(payload.size());
      uint64_t totalBytesThisCmd = 0;
      for (const model::helper::WireArray &a : payload) {
        totalBytesThisCmd += a.bytes.size();
        views.push_back({a.spec, a.bytes});
      }
      model::helper::WireFrame received;
      double recvSec = 0.0;
      bool recvOk = false;
      std::thread recvThread([&] { recvOk = model::helper::recvFrame(splitCfg.clientFd, received, 60000, &recvSec); });
      const std::string meta = "{\"op\":\"chunk\",\"offset\":" + std::to_string(offset) +
                               ",\"count\":" + std::to_string(count) +
                               ",\"layers\":" + std::to_string(splitCfg.splitLayer) + "}";
      const bool sendOk = model::helper::sendFrame(splitCfg.serverFd, meta, views, 60000);
      recvThread.join();
      require(sendOk && recvOk, "loopback TCP wire transfer failed");
      splitCfg.totalWireBytes += totalBytesThisCmd;
      splitCfg.totalKvBytes += kvBytesThisCmd;
      splitCfg.totalWireSeconds += recvSec;

      // 从 TCP 接收帧恢复 FP4 KV 页，再涂污并恢复 Stage 2 跨界激活张量。
      const auto findRecv = [&](const std::string &name) -> const model::helper::WireArray & {
        for (const model::helper::WireArray &a : received.arrays) {
          if (a.spec.name == name) return a;
        }
        throw std::runtime_error("missing received wire array: " + name);
      };
      for (uint32_t source : sources) {
        for (uint32_t p = firstPage; p <= lastPage; ++p) {
          const auto spans = kvStorage.layerSpans(pages[p], source);
          for (uint32_t part = 0; part < spans.size(); ++part) {
            if (spans[part].empty()) continue;
            const std::string key =
                "kv.s" + std::to_string(source) + ".p" + std::to_string(p) + ".k" + std::to_string(part);
            const model::helper::WireArray &a = findRecv(key);
            require(a.bytes.size() == spans[part].size(), "received KV span byte size mismatch");
            std::memcpy(spans[part].data(), a.bytes.data(), spans[part].size());
          }
        }
      }
      model::RuntimeInstrumentation::importDeepSeek41PrefillStage(executor, chunkRows, splitCfg.splitLayer,
                                                                  received.arrays);

      // Stage 2：[splitLayer, totalLayers)
      results = model::RuntimeInstrumentation::prefillStageRange(
          executor, plan, std::span(&item, 1), splitCfg.splitLayer, splitCfg.totalLayers);
    }
    require(results.size() == 1 && results[0].failure.empty() && results[0].consumedPromptTokens == count,
            "prefill failed: " + (results.empty() ? std::string("no result") : results[0].failure));
    offset += count;
    if (offset == start)
      require(results[0].firstToken == firstForced, "the prefill did not select the first forced id");
  }
}

// One window on state lane 0 (or restoredLane when testing cross-lane restore), which the request leaves free.
void runWindow(model::Runtime &executor, std::span<const uint32_t> tokens, Window window, uint64_t id,
               std::span<const uint32_t> pages, std::span<const std::vector<uint32_t>> windowTables,
               kv::PageStorage &kvStorage, SplitStageConfig &splitCfg, uint32_t vocabulary, const std::string &output,
               uint32_t captureWidth, bool draft, RestoreMode restoreMode, uint32_t restoreBoundary,
               uint32_t restoreLane) {
  const uint32_t start = window.end - window.rows;
  const std::span<const uint32_t> prompt = tokens.first(start);
  const std::span<const uint32_t> forced = tokens.subspan(start, window.rows + 1);
  uint32_t sentinel = vocabulary - 1;
  while (std::ranges::find(forced, sentinel) != forced.end())
    --sentinel;
  EngineRequest request;
  request.id = id;
  request.prompt.assign(prompt.begin(), prompt.end());
  request.maxNewTokens = window.rows + 2 * kRows;
  ThinkingBudget budget{0, {forced.begin(), forced.end()}, sentinel};
  budget.end.push_back(sentinel);
  require(!budget.unusable(), "the forced ids cannot form a thinking end");
  request.thinkingBudget = std::move(budget);
  executor.beginColdRequest(request.modelView(), 0);

  WindowLogits logits(window.rows + 1, vocabulary);
  const auto started = std::chrono::steady_clock::now();
  const uint32_t chunk = executor.commandLimits().commandRows;
  uint32_t activeLane = 0;
  if (restoreMode == RestoreMode::Cold) {
    prefillRange(executor, id, prompt, pages, windowTables, kvStorage, splitCfg, 0, start, start, forced[0]);
  } else {
    require(restoreBoundary > 0 && restoreBoundary < start && restoreBoundary % kv::kPageTokens == 0,
            "--restore-boundary must be a positive multiple of page tokens strictly below window start");
    const std::array<uint32_t, 1> boundaries{restoreBoundary};
    executor.setDraftContextPlan(id, planDraftContext(0, start, boundaries));
    prefillRange(executor, id, prompt, pages, windowTables, kvStorage, splitCfg, 0, restoreBoundary, start, forced[0]);
    if (restoreMode == RestoreMode::Restore) {
      std::shared_ptr<const CompositeState> cachedState = executor.snapshot(id);
      require(static_cast<bool>(cachedState), "snapshot at restore boundary returned null");
      executor.end(id);
      activeLane = restoreLane;
      executor.beginColdRequest(request.modelView(), activeLane);
      require(!executor.beginRestore(id, restoreBoundary, cachedState, true, {}),
              "resident state restore unexpectedly returned an async read");
      executor.setDraftContextPlan(id, planDraftContext(restoreBoundary, start, {}));
    }
    prefillRange(executor, id, prompt, pages, windowTables, kvStorage, splitCfg, restoreBoundary, start, start, forced[0]);
  }
  if (captureWidth) {
    require(start <= chunk, "--captures takes a window whose prefill is one command");
    const std::span<const uint16_t> captured = model::RuntimeInstrumentation::lastCapturedRows(executor, 0);
    require(captured.size() >= uint64_t{start} * captureWidth, "the prefill captured fewer rows than its prompt");
    std::vector<float> rows(uint64_t{start} * captureWidth);
    std::ranges::transform(captured.first(rows.size()), rows.begin(), model::widenBfloat16);
    const std::string path = output + "-" + std::to_string(window.end) + ".captures.f32";
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(float)));
    require(static_cast<bool>(file), "cannot write " + path);
  }
  logits.put(0, model::RuntimeInstrumentation::lastLogits(executor, 0).first(vocabulary), forced[0]);
  const double prefillSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

  uint32_t position = start;
  for (uint32_t cycle = 0; cycle < window.rows / kRows; ++cycle) {
    BatchPlan plan{.kind = WorkKind::Decode, .items = {{id, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item{id, position, 0, pages, 1};
    item.windowTables = windowTables;
    const std::vector<ModelStepResult> results = executor.decode(plan, std::span(&item, 1));
    require(results.size() == 1 && results[0].failure.empty(),
            "decode failed: " + (results.empty() ? std::string("no result") : results[0].failure));
    // A cycle emits its anchor and the ids its rows retained before the next
    // anchor: every row's, when the forcing held.
    const std::vector<uint32_t> &emitted = results[0].outputTokens;
    require(emitted.size() == kRows && results[0].outputTokensWithoutKv == 0 &&
                std::ranges::equal(emitted, tokens.subspan(position, kRows)),
            "decode cycle " + std::to_string(cycle) + " did not retain the forced ids");
    if (draft && !cycle)
      writeDraftLattice(executor, output + "-" + std::to_string(window.end) + ".draft.json", position,
                        tokens[position]);
    const std::span<const float> rows = model::RuntimeInstrumentation::lastLogits(executor, 0);
    for (uint32_t row = 0; row < kRows; ++row)
      logits.put(1 + cycle * kRows + row, rows.subspan(uint64_t{row} * vocabulary, vocabulary),
                 tokens[position + row + 1]);
    position += kRows;
  }
  executor.end(id);
  const double totalSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

  const std::string path = output + "-" + std::to_string(window.end) + ".f32";
  logits.write(path);
  std::printf("window end=%u rows=%u prefill_s=%.1f decode_s=%.1f nll=%.4f top1_true=%.4f -> %s\n", window.end,
              window.rows + 1, prefillSeconds, totalSeconds - prefillSeconds, logits.meanNegativeLogLikelihood(),
              logits.accuracy(), path.c_str());
  std::fflush(stdout);
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 5) {
        std::cerr << "usage: teacher-logits METALLIB MODEL_ROOT TOKENS OUTPUT --window END:ROWS "
                     "[--window END:ROWS...] [--kv-format int8|bf16] [--state-format fp32|bf16] "
                     "[--activations auto|bf16] [--weights original|auto] [--expert-memory SIZE] [--ple-memory SIZE] "
                     "[--captures yes] "
                     "[--draft yes] [--captured-rows FILE]\n";
        return 2;
      }
      std::vector<Window> windows;
      bool captures = false, draft = false;
      std::string capturedRows;
      std::optional<ops::Int8Activations> int8Activations;
      kv::Format format = kv::Format::Int8;
      ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
      model::ModelLoadOptions loadOptions;
      RestoreMode restoreMode = RestoreMode::Cold;
      uint32_t restoreBoundary = 0;
      uint32_t restoreLane = 0;
      SplitStageConfig splitCfg{};
      for (int index = 5; index < argc; index += 2) {
        const std::string_view option(argv[index]);
        if (index + 1 >= argc)
          throw std::invalid_argument(std::string(option) + " requires a value");
        const std::string_view value(argv[index + 1]);
        if (option == "--window")
          windows.push_back(parseWindow(value));
        else if (option == "--captured-rows")
          capturedRows = value;
        else if (option == "--restore-mode")
          restoreMode = parseRestoreMode(value);
        else if (option == "--restore-boundary")
          restoreBoundary = static_cast<uint32_t>(parseNumber(value, "--restore-boundary"));
        else if (option == "--restore-lane") {
          if (value != "0" && value != "1")
            throw std::invalid_argument("--restore-lane takes 0 or 1");
          restoreLane = value == "1" ? 1u : 0u;
        } else if (option == "--split-layer") {
          splitCfg.splitLayer = static_cast<uint32_t>(parseNumber(value, "--split-layer"));
        } else if (option == "--split-dtype") {
          if (value != "f32" && value != "bf16")
            throw std::invalid_argument("--split-dtype takes f32 or bf16");
          splitCfg.bf16Streams = (value == "bf16");
        } else if (option == "--captures" || option == "--draft") {
          if (value != "yes")
            throw std::invalid_argument(std::string(option) + " takes yes");
          (option == "--captures" ? captures : draft) = true;
        }
        else if (option == "--kv-format") {
          if (value != "int8" && value != "bf16")
            throw std::invalid_argument("--kv-format takes int8 or bf16");
          format = value == "int8" ? kv::Format::Int8 : kv::Format::BFloat16;
        } else if (option == "--state-format") {
          if (value != "fp32" && value != "bf16")
            throw std::invalid_argument("--state-format takes fp32 or bf16");
          stateFormat = value == "fp32" ? ops::GdnStateFormat::Float32 : ops::GdnStateFormat::BFloat16;
        } else if (option == "--activations") {
          if (value != "auto" && value != "bf16")
            throw std::invalid_argument("--activations requires auto or bf16");
          int8Activations = value == "auto" ? ops::Int8Activations::On : ops::Int8Activations::Off;
        } else if (!tools::takeLoadOption(option, value, loadOptions))
          throw std::invalid_argument("unknown option " + std::string(option));
      }
      if (windows.empty())
        throw std::invalid_argument("no --window given");
      const std::vector<uint32_t> tokens = readTokens(argv[3]);
      uint32_t lastEnd = 0;
      for (const Window &window : windows)
        lastEnd = std::max(lastEnd, window.end);
      // The last window's last row predicts id END.
      require(lastEnd < tokens.size(), "TOKENS holds no id " + std::to_string(lastEnd));

      metal::MetalBackend backend(argv[1]);
      const std::filesystem::path root(argv[2]);
      // Streamed weights read on a pool of SSD readers, as the engine's do.
      loadOptions.readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      const model::ModelDescriptor descriptor = model::inspectModelRoot(root);
      model::LoadedModel model = model::loadModel(backend, root, descriptor, loadOptions);
      ops::ExecutionPlans operators(backend.capabilities(), int8Activations.value_or(descriptor.activations()));
      const uint32_t vocabulary =
          std::visit([](const auto &layout) { return layout.vocabularySize; }, model.descriptor.target);
      for (const uint32_t token : tokens)
        require(token < vocabulary, "TOKENS holds an id outside the vocabulary");

      // The longest window's rows and its last cycle's, every page of their
      // blocks (kv::Layout::blockPages), in whole extents.
      const kv::Layout kvLayout = model.targetKvLayout(format);
      const uint32_t extentPages = kvLayout.maximumExtentPages();
      const uint32_t lanePages = (lastEnd + kRows + kv::kPageTokens - 1) / kv::kPageTokens;
      const uint32_t pageCount = (lanePages * kvLayout.blockPages() + extentPages - 1) / extentPages * extentPages;
      MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1, queryHostMemory,
                              0);
      // Every allocation through the governor is for a claim: the run's are
      // a start's, one Floor claim for all of it.
      const MemoryGovernor::Scope run(governor, governor.ledger().open({.cls = ClaimClass::Floor}));
      kv::PageStorage pages(backend, governor.allocationAdmission(), kvLayout, pageCount, extentPages);
      for (uint32_t extent = 0; extent < pageCount / extentPages; ++extent)
        require(static_cast<bool>(pages.allocateExtent(extent)), "could not allocate the KV extents");
      model::QwenStateStorage states(backend, governor.allocationAdmission(), model.stateLayout(stateFormat),
                                     nullptr);
      // Every cycle verifies, and so retains, every row of its block.
      model::RuntimeContext context{backend, model, pages, states, operators};
      context.verifyRows = model::VerifyRows::All;
      model::Runtime executor(context);

      // Block b's base page is page b, and its window unit's j-th page
      // b + (j + 1) x lanePages.
      std::vector<uint32_t> pageTable(lanePages);
      for (uint32_t page = 0; page < lanePages; ++page)
        pageTable[page] = page;
      std::vector<std::vector<uint32_t>> windowTables(kvLayout.blockPages() - 1);
      for (uint32_t table = 0; table < windowTables.size(); ++table)
        for (uint32_t page = 0; page < lanePages; ++page)
          windowTables[table].push_back(page + (table + 1) * lanePages);
      std::printf("device %s, %s KV, %s state, %zu ids\n", backend.capabilities().deviceName.c_str(),
                  format == kv::Format::Int8 ? "int8" : "bf16", std::string(ops::formatName(stateFormat)).c_str(),
                  tokens.size());
      // The rows its draft reads in place of its target's, as bf16.
      const uint32_t rowWidth = model.draft.layout.targetHiddenSize();
      std::vector<uint16_t> replacedRows;
      if (!capturedRows.empty()) {
        std::ifstream file(capturedRows, std::ios::binary | std::ios::ate);
        const auto bytes = static_cast<uint64_t>(file.tellg());
        require(file && bytes % (uint64_t{rowWidth} * sizeof(float)) == 0,
                "--captured-rows is not whole rows of " + std::to_string(rowWidth) + " fp32 values");
        std::vector<float> values(bytes / sizeof(float));
        file.seekg(0);
        file.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(bytes));
        require(static_cast<bool>(file), "cannot read " + capturedRows);
        replacedRows.resize(values.size());
        for (size_t index = 0; index < values.size(); ++index) {
          const std::optional<uint16_t> bits = model::exactBfloat16(values[index]);
          require(bits.has_value(), "--captured-rows holds a value that is not a bf16");
          replacedRows[index] = *bits;
        }
      }
      model::RuntimeInstrumentation::replaceCapturedRows(executor, replacedRows);
      if (splitCfg.splitLayer > 0) {
        splitCfg.totalLayers =
            std::visit([](const auto &layout) { return layout.layers; }, model.descriptor.target);
        require(splitCfg.splitLayer < splitCfg.totalLayers, "--split-layer must be strictly below total layers");
        openAuthenticatedLoopback(splitCfg);
      }
      for (size_t index = 0; index < windows.size(); ++index)
        runWindow(executor, tokens, windows[index], index + 1, pageTable, windowTables, pages, splitCfg, vocabulary,
                  argv[4], captures ? rowWidth : 0, draft, restoreMode, restoreBoundary, restoreLane);
      if (splitCfg.splitLayer > 0) {
        std::printf("split_stage layer=%u dtype=%s wire_mib=%.2f kv_mib=%.2f wire_ms=%.1f\n", splitCfg.splitLayer,
                    splitCfg.bf16Streams ? "bf16" : "f32",
                    static_cast<double>(splitCfg.totalWireBytes) / (1024.0 * 1024.0),
                    static_cast<double>(splitCfg.totalKvBytes) / (1024.0 * 1024.0),
                    splitCfg.totalWireSeconds * 1000.0);
        ::close(splitCfg.clientFd);
        ::close(splitCfg.serverFd);
      }
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "teacher-logits: " << error.what() << '\n';
      return 1;
    }
  }
}
