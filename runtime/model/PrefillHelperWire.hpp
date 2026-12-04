#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model::helper {

// 与 oMLX prefill_helper/wire.py 逐字节对齐的二进制帧协议常量。
inline constexpr uint32_t kProtocolVersion = 1;
inline constexpr uint32_t kWindowSize = 2;
inline constexpr uint32_t kMaxHeaderBytes = 16u << 20;
inline constexpr size_t kAuthNonceBytes = 32;
inline constexpr size_t kSha256Bytes = 32;

// 跨网传输的单个张量描述（与 wire.py JSON header 中 arrays 条目完全一致）。
struct WireArraySpec final {
  std::string name;
  std::string dtype;    // 例如 "bfloat16"、"float32"、"int32"、"uint8"
  std::string npDtype;  // 例如 "<u2"、"<f4"、"<i4"、"|u1"
  std::vector<uint64_t> shape;
  uint64_t byteSize = 0;
};

// 发送端零拷贝张量视图。
struct WireArrayView final {
  WireArraySpec spec;
  std::span<const uint8_t> bytes;
};

// 接收端持有字节缓冲的张量对象。
struct WireArray final {
  WireArraySpec spec;
  std::vector<uint8_t> bytes;
};

// 单帧消息：包含 UTF-8 JSON 元数据对象和有序张量列表。
struct WireFrame final {
  std::string metaJson;
  std::vector<WireArray> arrays;
};

// 功能：计算输入字节序列的 FIPS 180-4 SHA-256 摘要。
// 参数：data 输入字节视图。
// 返回值：32 字节 SHA-256 摘要。
std::array<uint8_t, kSha256Bytes> sha256(std::span<const uint8_t> data);

// 功能：计算输入消息的 RFC 2104 HMAC-SHA256 认证码。
// 参数：key 共享密钥字节视图；message 待认证消息字节视图。
// 返回值：32 字节 HMAC-SHA256 摘要。
std::array<uint8_t, kSha256Bytes> hmacSha256(std::span<const uint8_t> key, std::span<const uint8_t> message);

// 功能：以常量时间比较两段等长字节数组，防止时序侧信道泄露。
// 参数：a 字节视图 A；b 字节视图 B。
// 返回值：两段长度相同且逐字节相等时返回 true。
bool constantTimeEqual(std::span<const uint8_t> a, std::span<const uint8_t> b);

// 功能：按 dtype 字符串推断单元素字节数（与 numpy/wire.py 对齐）。
// 参数：npDtype numpy dtype 编码（如 "<u2"、"<f4"、"<i4"、"<i8"、"<u4"、"|u1"）。
// 返回值：单元素字节数；未知格式返回 0。
uint64_t npDtypeElementBytes(std::string_view npDtype);

// 功能：对大载荷长连接套接口执行 8 MiB 收发缓冲、TCP_NODELAY 与 25 秒保活调优。
// 参数：fd 已建立或待使用的 TCP 文件描述符。
// 返回值：无（尽力配置，单个可选套接口项不支持时静默跳过）。
void tuneSocket(int fd);

// 功能：在新建 TCP 连接上执行双向 32 字节 nonce HMAC-SHA256 角色鉴权（防反射攻击）。
// 参数：fd TCP 文件描述符；token 共享会话密钥；isServer true 为 Helper 服务端，false 为 Host 客户端；
//      timeoutMs 单次读写超时毫秒数（0 表示无限等待）。
// 返回值：鉴权通过返回 true；超时、断链或签名不匹配返回 false。
bool authenticateSocket(int fd, std::span<const uint8_t> token, bool isServer, uint32_t timeoutMs = 10000);

// 功能：将元信息 JSON 与张量列表按小端 u32 头长 + JSON 头 + 连续原始字节格式编码为完整帧缓冲。
// 参数：metaJson 合法 JSON 对象文本；arrays 待编码张量视图列表；outHeader 输出含 4 字节前缀的帧头。
// 返回值：编码成功返回 true，输入非法（如张量尺寸与字节数不符或头过大）返回 false。
bool encodeFrameHeader(std::string_view metaJson, std::span<const WireArrayView> arrays,
                       std::vector<uint8_t> &outHeader);

// 功能：解析从套接口读取的 JSON 帧头，提取 meta 原始 JSON 文本与全部张量规格。
// 参数：headerJson UTF-8 帧头 JSON 文本；outMeta 输出 meta 字段对应 JSON 子串；outSpecs 输出张量规格列表。
// 返回值：解析合法且无溢出返回 true，否则返回 false。
bool decodeFrameHeader(std::string_view headerJson, std::string &outMeta, std::vector<WireArraySpec> &outSpecs);

// 功能：向 TCP 套接口发送完整二进制帧（u32 头长 + JSON 头 + 各张量连续载荷）。
// 参数：fd TCP 文件描述符；metaJson JSON 元信息对象；arrays 待发送张量视图列表；timeoutMs 超时毫秒数。
// 返回值：发送成功返回 true，连接断开或超时返回 false。
bool sendFrame(int fd, std::string_view metaJson, std::span<const WireArrayView> arrays, uint32_t timeoutMs = 30000);

// 功能：从 TCP 套接口接收完整二进制帧，可选记录纯载荷接收秒数用于链路带宽测速。
// 参数：fd TCP 文件描述符；outFrame 输出帧对象；timeoutMs 超时毫秒数；outPayloadSeconds 可选输出载荷接收耗时（秒）。
// 返回值：接收并解析成功返回 true，断链、超时或协议非法返回 false。
bool recvFrame(int fd, WireFrame &outFrame, uint32_t timeoutMs = 30000, double *outPayloadSeconds = nullptr);

// 功能：从扁平 JSON 对象文本中提取字符串字段值（支持基本转义）。
// 参数：jsonObj JSON 对象文本；key 字段名；outValue 输出字符串值。
// 返回值：找到合法字符串字段返回 true。
bool extractJsonString(std::string_view jsonObj, std::string_view key, std::string &outValue);

// 功能：从扁平 JSON 对象文本中提取有符号 64 位整数字段值。
// 参数：jsonObj JSON 对象文本；key 字段名；outValue 输出整数值。
// 返回值：找到合法整数字段返回 true。
bool extractJsonInt(std::string_view jsonObj, std::string_view key, int64_t &outValue);

// 功能：从扁平 JSON 对象文本中提取双精度浮点数字段值。
// 参数：jsonObj JSON 对象文本；key 字段名；outValue 输出浮点值。
// 返回值：找到合法数字字段返回 true。
bool extractJsonDouble(std::string_view jsonObj, std::string_view key, double &outValue);

// 功能：从扁平 JSON 对象文本中提取布尔字段值。
// 参数：jsonObj JSON 对象文本；key 字段名；outValue 输出布尔值。
// 返回值：找到合法布尔字段返回 true。
bool extractJsonBool(std::string_view jsonObj, std::string_view key, bool &outValue);

// 功能：对字符串执行 JSON 转义（不含首尾双引号）。
// 参数：text 原始 UTF-8 文本。
// 返回值：可直接嵌入 JSON 字符串字面量的转义结果。
std::string escapeJsonString(std::string_view text);

} // namespace splash::model::helper
