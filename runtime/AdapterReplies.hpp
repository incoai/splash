#pragma once

#include "Wire.hpp"

#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace splash::protocol {

// Account for JSON's worst-case escaping of the name and version.
constexpr size_t kMaxAdapterFingerprintBytes = 64; // SHA-256 in hex
constexpr uint64_t kAdapterListEnvelopeBytes = sizeof("{\"adapters\":[]}") - 1;
constexpr uint64_t kAdapterListEntryBytes =
    (sizeof("{\"name\":") - 1) + (sizeof(",\"version\":") - 1) +
    2 + 2 + 1 + 1 + 6 * kMaxAdapterNameBytes +
    6 * kMaxAdapterFingerprintBytes;
inline uint64_t adapterAliasLimit(uint64_t limit) {
  if (limit < kAdapterListEnvelopeBytes)
    throw std::invalid_argument("the status frame limit cannot carry adapter status");
  return (limit - kAdapterListEnvelopeBytes) / kAdapterListEntryBytes;
}

inline std::string adapterQuotedString(std::string_view value) {
  static constexpr char hex[] = "0123456789abcdef";
  std::string result = "\"";
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') {
      result += '\\';
      result += static_cast<char>(c);
    } else if (c < 0x20) {
      result += "\\u00";
      result += hex[c >> 4];
      result += hex[c & 15];
    } else {
      result += static_cast<char>(c);
    }
  }
  result += '"';
  return result;
}

// Build exactly the reply PIN will send, including escaped token bytes and the
// dynamic version. Registration uses the same bound before publishing an alias.
inline std::string adapterPinJson(std::span<const std::string> tokens, uint32_t firstToken,
                           std::optional<std::string_view> version, uint64_t limit) {
  if (version && version->size() > kMaxAdapterFingerprintBytes)
    throw std::invalid_argument("adapter fingerprint exceeds its safe limit");
  std::string json;
  const auto append = [&](std::string_view value) {
    if (json.size() > limit || value.size() > limit - json.size())
      throw std::invalid_argument("adapter token metadata exceeds status limit");
    json.append(value);
  };
  const auto quote = [&](std::string_view value) {
    static constexpr char hex[] = "0123456789abcdef";
    append("\"");
    for (unsigned char c : value) {
      if (c == '"' || c == '\\') {
        const char escaped[] = {'\\', static_cast<char>(c)};
        append(std::string_view(escaped, sizeof(escaped)));
      } else if (c < 0x20) {
        const char escaped[] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15]};
        append(std::string_view(escaped, sizeof(escaped)));
      } else {
        const char character = static_cast<char>(c);
        append(std::string_view(&character, 1));
      }
    }
    append("\"");
  };
  append("{");
  if (version) {
    append("\"version\":");
    quote(*version);
  }
  if (!tokens.empty()) {
    if (version) append(",");
    append("\"first_added_token\":");
    append(std::to_string(firstToken));
    append(",\"added_tokens\":[");
    bool first = true;
    for (const auto &token : tokens) {
      if (!first) append(",");
      first = false;
      quote(token);
    }
    append("]");
  }
  append("}");
  return json;
}

constexpr size_t kAdapterErrorEnvelopeBytes = sizeof("{\"error\":\"\"}") - 1;

inline std::string adapterErrorJson(std::string_view message, uint64_t limit) {
  uint64_t space = limit - kAdapterErrorEnvelopeBytes;
  size_t used = 0;
  for (; used < message.size(); ++used) {
    const unsigned char c = message[used];
    const unsigned bytes = c < 0x20 ? 6 : c == '"' || c == '\\' ? 2 : 1;
    if (space < bytes) break;
    space -= bytes;
  }
  if (used < message.size()) {
    // An error can end with a tensor name in any language. Do not cut a UTF-8 code point.
    while (used && (static_cast<unsigned char>(message[used]) & 0xc0) == 0x80) --used;
  }
  std::string quoted = adapterQuotedString(message.substr(0, used));
  if (used < message.size() && space >= 3) quoted.insert(quoted.size() - 1, "...");
  return "{\"error\":" + quoted + "}";
}

inline std::string adapterVersionJson(std::string_view name, std::string_view version) {
  return "{\"name\":" + adapterQuotedString(name) + ",\"version\":" + adapterQuotedString(version) + "}";
}

inline std::string adapterListJson(std::span<const std::pair<std::string_view, std::string_view>> entries) {
  std::string json = "{\"adapters\":[";
  for (const auto &[name, version] : entries) {
    if (json.back() != '[') json += ',';
    json += adapterVersionJson(name, version);
  }
  json += "]}";
  return json;
}

} // namespace splash::protocol
