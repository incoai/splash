#include "model/PrefillHelperSession.hpp"
#include "model/PrefillHelperWire.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace splash::model::helper;

// 功能：将字节数组格式化为小写十六进制字符串用于标准测试向量核验。
// 参数：bytes 字节视图。
// 返回值：小写十六进制文本。
std::string toHex(std::span<const uint8_t> bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (uint8_t b : bytes) {
    out.push_back(kHex[b >> 4]);
    out.push_back(kHex[b & 0x0fu]);
  }
  return out;
}

// 功能：在 127.0.0.1 上创建一对已连接的 TCP 回环套接口。
// 参数：outClient 输出客户端 fd；outServer 输出服务端 fd。
// 返回值：成功返回 true。
bool makeTcpPair(int &outClient, int &outServer) {
  const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listener < 0) return false;
  int one = 1;
  (void)::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || ::listen(listener, 1) != 0) {
    ::close(listener);
    return false;
  }
  socklen_t len = sizeof(addr);
  if (::getsockname(listener, reinterpret_cast<sockaddr *>(&addr), &len) != 0) {
    ::close(listener);
    return false;
  }
  const int client = ::socket(AF_INET, SOCK_STREAM, 0);
  if (client < 0) {
    ::close(listener);
    return false;
  }
  std::thread acceptThread([&] { outServer = ::accept(listener, nullptr, nullptr); });
  const int connRc = ::connect(client, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
  acceptThread.join();
  ::close(listener);
  if (connRc != 0 || outServer < 0) {
    ::close(client);
    if (outServer >= 0) ::close(outServer);
    return false;
  }
  tuneSocket(client);
  tuneSocket(outServer);
  outClient = client;
  return true;
}

// 功能：校验 FIPS 180-4 SHA-256 与 RFC 4231 HMAC-SHA256 标准测试向量。
// 返回值：无（失败时断言中止）。
void testCryptoVectors() {
  const std::string abc = "abc";
  const auto hAbc = sha256({reinterpret_cast<const uint8_t *>(abc.data()), abc.size()});
  assert(toHex(hAbc) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  // RFC 4231 Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
  const std::string key = "Jefe";
  const std::string msg = "what do ya want for nothing?";
  const auto mac = hmacSha256({reinterpret_cast<const uint8_t *>(key.data()), key.size()},
                              {reinterpret_cast<const uint8_t *>(msg.data()), msg.size()});
  assert(toHex(mac) == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");

  // RFC 4231 Test Case 6: 131-byte key (0xaa * 131) triggers >64B key hashing.
  const std::vector<uint8_t> longKey(131, 0xaa);
  const std::string msg6 = "Test Using Larger Than Block-Size Key - Hash Key First";
  const auto mac6 = hmacSha256(longKey, {reinterpret_cast<const uint8_t *>(msg6.data()), msg6.size()});
  assert(toHex(mac6) == "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
}

// 功能：在真实 TCP 回环上验证双向鉴权、错误密钥拒绝与反射攻击拦截。
// 返回值：无。
void testMutualAuth() {
  const std::string tokStr = "splash-b1-session-token-0123456789";
  const std::span<const uint8_t> tok{reinterpret_cast<const uint8_t *>(tokStr.data()), tokStr.size()};

  // 1. 合法双向鉴权必须通过。
  {
    int cfd = -1, sfd = -1;
    assert(makeTcpPair(cfd, sfd));
    bool serverOk = false;
    std::thread srv([&] { serverOk = authenticateSocket(sfd, tok, true, 5000); });
    const bool clientOk = authenticateSocket(cfd, tok, false, 5000);
    srv.join();
    ::close(cfd);
    ::close(sfd);
    assert(clientOk && serverOk);
  }

  // 2. 错误密钥必须双端拒绝。
  {
    int cfd = -1, sfd = -1;
    assert(makeTcpPair(cfd, sfd));
    const std::string wrong = "wrong-token";
    bool serverOk = true;
    std::thread srv([&] {
      serverOk = authenticateSocket(sfd, {reinterpret_cast<const uint8_t *>(wrong.data()), wrong.size()}, true, 5000);
    });
    const bool clientOk = authenticateSocket(cfd, tok, false, 5000);
    srv.join();
    ::close(cfd);
    ::close(sfd);
    assert(!clientOk && !serverOk);
  }

  // 3. 反射攻击（攻击者原样反射客户端 nonce 和 MAC）必须被拒绝。
  {
    int cfd = -1, sfd = -1;
    assert(makeTcpPair(cfd, sfd));
    std::thread reflector([&] {
      uint8_t buf[kAuthNonceBytes]{};
      if (::recv(sfd, buf, sizeof(buf), MSG_WAITALL) == static_cast<ssize_t>(sizeof(buf))) {
        (void)::send(sfd, buf, sizeof(buf), 0);
        if (::recv(sfd, buf, sizeof(buf), MSG_WAITALL) == static_cast<ssize_t>(sizeof(buf))) {
          (void)::send(sfd, buf, sizeof(buf), 0);
        }
      }
    });
    const bool clientOk = authenticateSocket(cfd, tok, false, 5000);
    reflector.join();
    ::close(cfd);
    ::close(sfd);
    assert(!clientOk);
  }
}

// 功能：验证二进制帧编码/解码回环及大张量（80 MiB bf16 跨界激活）TCP 回环吞吐。
// 返回值：无。
void testWireFrameAndLoopbackThroughput() {
  int cfd = -1, sfd = -1;
  assert(makeTcpPair(cfd, sfd));

  std::vector<uint16_t> hBf16(2048ull * 4 * 5120); // 80 MiB
  for (size_t i = 0; i < hBf16.size(); ++i) hBf16[i] = static_cast<uint16_t>((i * 2654435761u) >> 16);
  std::vector<float> pre(2048 * 4, 0.25f);
  std::vector<uint8_t> fp4Kv(392 * 1024, 0x5au);

  std::vector<WireArrayView> views = {
      {.spec = {.name = "h", .dtype = "bfloat16", .npDtype = "<u2", .shape = {1, 2048, 4, 5120}},
       .bytes = {reinterpret_cast<const uint8_t *>(hBf16.data()), hBf16.size() * sizeof(uint16_t)}},
      {.spec = {.name = "pre", .dtype = "float32", .npDtype = "<f4", .shape = {1, 2048, 4}},
       .bytes = {reinterpret_cast<const uint8_t *>(pre.data()), pre.size() * sizeof(float)}},
      {.spec = {.name = "s:2.kv_fp4", .dtype = "uint8", .npDtype = "|u1", .shape = {392 * 1024}},
       .bytes = fp4Kv},
  };

  WireFrame received;
  double recvSec = 0.0;
  bool recvOk = false;
  std::thread reader([&] { recvOk = recvFrame(sfd, received, 15000, &recvSec); });
  const bool sendOk = sendFrame(cfd, "{\"op\":\"chunk\",\"job_id\":\"j1\",\"index\":0,\"size\":2048}", views, 15000);
  reader.join();
  ::close(cfd);
  ::close(sfd);

  assert(sendOk && recvOk);
  assert(received.arrays.size() == 3);
  assert(received.arrays[0].spec.name == "h" && received.arrays[0].bytes.size() == hBf16.size() * 2);
  assert(std::memcmp(received.arrays[0].bytes.data(), hBf16.data(), hBf16.size() * 2) == 0);
  assert(received.arrays[1].spec.name == "pre" && received.arrays[1].bytes.size() == pre.size() * 4);
  assert(received.arrays[2].spec.name == "s:2.kv_fp4" && received.arrays[2].bytes.size() == fp4Kv.size());
  std::string op;
  int64_t size = 0;
  assert(extractJsonString(received.metaJson, "op", op) && op == "chunk");
  assert(extractJsonInt(received.metaJson, "size", size) && size == 2048);

  const double mib = static_cast<double>(hBf16.size() * 2 + pre.size() * 4 + fp4Kv.size()) / (1024.0 * 1024.0);
  std::printf("[prefill-helper] loopback 80.4 MiB frame round-trip: %.2f ms (%.2f GiB/s)\n", recvSec * 1000.0,
              (mib / 1024.0) / std::max(recvSec, 1e-6));
}

// 功能：校验动态分层规划器在 Splash Wave 4 + GX10、高速 CUDA Helper 及慢速 1GbE 链路三种工况下的切分决策。
// 返回值：无。
void testPlannerCalibration() {
  const uint64_t engramMask = (1ull << 1) | (1ull << 14);
  const std::vector<double> work = deepSeek41LayerWork(40, engramMask, 20, true);
  assert(work.size() == 40);
  assert(work[0] == 1.0 && work[1] == 2.0 && work[14] == 2.0 && work[20] == 0.1 && work[21] == 0.0);

  // 1. Splash Wave 4 M5 Ultra (unitHost=1.04e-5) + 实测 omlx-cuda-helper GX10 (unitHelper=3.848e-5) + 10GbE:
  //    稳态最优切分必为 K=4（而非静态照搬 oMLX 的 K=7）。
  {
    PrefillHelperPlanner planner(10, work);
    const std::vector<uint32_t> grid(26, 2048); // ~53K prompt
    // 观测一个 2048-tok 块：helper 跑 4 层 (work=5) 耗时 0.394s，host 跑余下 (work=17.1) 耗时 0.364s。
    planner.observeChunk(4, 2048, 3.848e-5 * 5.0 * 2048.0, 1.04e-5 * 17.1 * 2048.0, 0.0);
    // 10GbE 链路：1.12 GB/s，bf16 跨界 80 MiB + 0.4 MiB KV。
    const std::map<int32_t, uint64_t> bytes = {{-1, 80ull << 20}, {2, 400ull << 10}};
    planner.observeLink(2048, bytes, static_cast<double>(80ull << 20) / 1.12e9);
    planner.observeAlone(53248, 1.04e-5 * 22.1 * 53248.0);
    const uint32_t k = planner.pickLayers(grid);
    std::printf("[prefill-helper] Splash Wave 4 + GX10(omlx-cuda-helper) 10GbE -> optimal K=%u\n", k);
    // 层 1 为双倍工作量 Engram 层：K=3 (work 4.0/18.1, pace 188.2us) 优于 K=4 (work 5.0/17.1, pace 192.4us) 与 K=7。
    assert(k == 3);
    assert(planner.predictSplitSeconds(3, grid, *planner.unitHelper()) <
           planner.predictSplitSeconds(4, grid, *planner.unitHelper()));
    assert(planner.predictSplitSeconds(4, grid, *planner.unitHelper()) <
           planner.predictSplitSeconds(7, grid, *planner.unitHelper()));
  }

  // 2. 更快的原生 C/CUDA FP4 Helper (unitHelper=2.0e-5) + 10GbE -> 自动抬升至 K=6..7。
  {
    PrefillHelperPlanner planner(10, work);
    const std::vector<uint32_t> grid(26, 2048);
    planner.observeChunk(7, 2048, 2.0e-5 * 8.0 * 2048.0, 1.04e-5 * 14.1 * 2048.0, 0.0);
    const std::map<int32_t, uint64_t> bytes = {{-1, 80ull << 20}, {2, 400ull << 10}};
    planner.observeLink(2048, bytes, static_cast<double>(80ull << 20) / 1.12e9);
    planner.observeAlone(53248, 1.04e-5 * 22.1 * 53248.0);
    const uint32_t k = planner.pickLayers(grid);
    std::printf("[prefill-helper] Splash Wave 4 + native FP4 GX10 10GbE -> optimal K=%u\n", k);
    assert(k >= 6 && k <= 8);
  }

  // 3. 慢速 1GbE 链路 (0.11 GB/s) -> 链路本身比 M5 单机还慢，必须自动回落 K=0。
  {
    PrefillHelperPlanner planner(10, work);
    const std::vector<uint32_t> grid(26, 2048);
    planner.observeChunk(4, 2048, 3.848e-5 * 5.0 * 2048.0, 1.04e-5 * 17.1 * 2048.0, 0.0);
    const std::map<int32_t, uint64_t> bytes = {{-1, 80ull << 20}, {2, 400ull << 10}};
    planner.observeLink(2048, bytes, static_cast<double>(80ull << 20) / 1.1e8);
    planner.observeAlone(53248, 1.04e-5 * 22.1 * 53248.0);
    const uint32_t k = planner.pickLayers(grid);
    std::printf("[prefill-helper] Splash Wave 4 + 1GbE slow link -> fallback K=%u\n", k);
    assert(k == 0);
  }
}

// 功能：验证客户端多线程流控（4 块收发+ack）、OOM 错误帧回退与中途断链无缝失败转本地。
// 返回值：无。
void testClientFlowAndFaultFallback() {
  // 1. 正常 4 块流式回环 + ack。
  {
    int cfd = -1, sfd = -1;
    assert(makeTcpPair(cfd, sfd));
    std::atomic<int> acksSeen{0};
    std::thread fakeHelper([&] {
      WireFrame jobFrame;
      assert(recvFrame(sfd, jobFrame, 5000));
      std::string op, jid;
      assert(extractJsonString(jobFrame.metaJson, "op", op) && op == "job");
      assert(extractJsonString(jobFrame.metaJson, "job_id", jid) && jid == "req-1");
      std::vector<float> payload(64, 3.5f);
      for (uint32_t idx = 0; idx < 4; ++idx) {
        std::vector<WireArrayView> arr = {
            {.spec = {.name = "h", .dtype = "float32", .npDtype = "<f4", .shape = {64}},
             .bytes = {reinterpret_cast<const uint8_t *>(payload.data()), payload.size() * sizeof(float)}},
        };
        const std::string meta = "{\"op\":\"chunk\",\"job_id\":\"req-1\",\"index\":" + std::to_string(idx) +
                                 ",\"start\":" + std::to_string(idx * 2048) +
                                 ",\"size\":2048,\"layers\":4,\"seconds\":0.15}";
        assert(sendFrame(sfd, meta, arr, 5000));
      }
      // 读取客户端发来的 ack + bye。
      for (int i = 0; i < 4; ++i) {
        WireFrame ack;
        if (recvFrame(sfd, ack, 5000)) {
          std::string aop;
          if (extractJsonString(ack.metaJson, "op", aop) && aop == "ack") ++acksSeen;
        }
      }
      WireFrame bye;
      (void)recvFrame(sfd, bye, 2000);
      ::close(sfd);
    });

    PrefillHelperClient client(cfd, "{\"protocol\":1,\"layers\":8}");
    const std::vector<int32_t> tokens(8192, 42);
    const std::vector<uint32_t> chunks = {2048, 2048, 2048, 2048};
    assert(client.submitJob("req-1", tokens, chunks, 4));
    for (uint32_t idx = 0; idx < 4; ++idx) {
      HelperChunkResult res;
      assert(client.takeChunk("req-1", res, 5000));
      assert(res.ok && res.chunkIndex == idx && res.size == 2048 && res.layersRan == 4);
      assert(res.arrays.size() == 1 && res.arrays[0].bytes.size() == 64 * sizeof(float));
    }
    client.close();
    fakeHelper.join();
    assert(acksSeen.load() == 4);
  }

  // 2. 远端 OOM 错误帧触发清晰回退信号（不崩溃、不死锁）。
  {
    int cfd = -1, sfd = -1;
    assert(makeTcpPair(cfd, sfd));
    std::thread oomHelper([&] {
      WireFrame jobFrame;
      assert(recvFrame(sfd, jobFrame, 5000));
      assert(sendFrame(sfd, "{\"op\":\"error\",\"job_id\":\"req-oom\",\"error\":\"GPU OOM\",\"out_of_memory\":true}",
                       {}, 5000));
      WireFrame bye;
      (void)recvFrame(sfd, bye, 2000);
      ::close(sfd);
    });

    PrefillHelperClient client(cfd, "{\"protocol\":1,\"layers\":8}");
    const std::vector<int32_t> tokens(2048, 7);
    const std::vector<uint32_t> chunks = {2048};
    assert(client.submitJob("req-oom", tokens, chunks, 4));
    HelperChunkResult res;
    assert(client.takeChunk("req-oom", res, 5000));
    assert(!res.ok && res.outOfMemory && client.outOfMemory());
    client.close();
    oomHelper.join();
  }

  // 3. 中途硬断链（模拟拔网线/Helper 崩溃）必须快速唤醒等待线程并切本地回退。
  {
    int cfd = -1, sfd = -1;
    assert(makeTcpPair(cfd, sfd));
    std::thread crashHelper([&] {
      WireFrame jobFrame;
      assert(recvFrame(sfd, jobFrame, 5000));
      ::close(sfd); // 立刻断开，不发任何响应。
    });

    PrefillHelperClient client(cfd, "{\"protocol\":1,\"layers\":8}");
    const std::vector<int32_t> tokens(2048, 9);
    const std::vector<uint32_t> chunks = {2048};
    assert(client.submitJob("req-drop", tokens, chunks, 4));
    HelperChunkResult res;
    assert(client.takeChunk("req-drop", res, 5000));
    assert(!res.ok && !client.alive());
    client.close();
    crashHelper.join();
  }
}

} // namespace

int main() {
  testCryptoVectors();
  testMutualAuth();
  testWireFrameAndLoopbackThroughput();
  testPlannerCalibration();
  testClientFlowAndFaultFallback();
  std::printf("prefill-helper: PASS\n");
  return 0;
}
