#include "AsrServing.hpp"
#include "model/CohereAsr.hpp"
#include "StderrLine.hpp"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace splash::engine {
namespace {

constexpr uint32_t kMaxRequestJsonBytes = 4096;
constexpr uint32_t kMaxChunkSamples = 35 * 16000;

bool readExact(int fd, uint8_t *bytes, size_t size) {
  while (size > 0) {
    const ssize_t count = ::read(fd, bytes, size);
    if (count < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("asr-native input read failed");
    }
    if (count == 0) {
      if (size == 0) return true;
      return false;
    }
    bytes += count;
    size -= size_t(count);
  }
  return true;
}

void writeExact(int fd, const uint8_t *bytes, size_t size) {
  while (size > 0) {
    const ssize_t count = ::write(fd, bytes, size);
    if (count < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("asr-native output write failed");
    }
    if (count == 0) throw std::runtime_error("asr-native output closed");
    bytes += count;
    size -= size_t(count);
  }
}

void writeFrame(int fd, std::string_view payload) {
  const uint32_t length = static_cast<uint32_t>(payload.size());
  uint8_t header[4];
  for (int i = 0; i < 4; ++i) header[i] = uint8_t((length >> (8 * i)) & 0xFF);
  writeExact(fd, header, 4);
  writeExact(fd, reinterpret_cast<const uint8_t *>(payload.data()), payload.size());
}

std::string jsonEscaped(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 16);
  auto appendUtf8 = [&](unsigned char byte) { out.push_back(char(byte)); };
  for (size_t i = 0; i < text.size();) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(char(c));
      ++i;
      continue;
    }
    if (c == '\n') { out += "\\n"; ++i; continue; }
    if (c == '\r') { out += "\\r"; ++i; continue; }
    if (c == '\t') { out += "\\t"; ++i; continue; }
    if (c < 0x20) {
      char buffer[8];
      std::snprintf(buffer, sizeof(buffer), "\\u%04x", unsigned(c));
      out += buffer;
      ++i;
      continue;
    }
    if (c < 0x80) {
      appendUtf8(c);
      ++i;
      continue;
    }
    size_t length = 0;
    if ((c & 0xE0) == 0xC0) length = 2;
    else if ((c & 0xF0) == 0xE0) length = 3;
    else if ((c & 0xF8) == 0xF0) length = 4;
    bool valid = length > 0 && i + length <= text.size();
    for (size_t k = 1; valid && k < length; ++k)
      valid = (static_cast<unsigned char>(text[i + k]) & 0xC0) == 0x80;
    if (!valid) {
      out += "\\ufffd";
      ++i;
      continue;
    }
    for (size_t k = 0; k < length; ++k) appendUtf8(static_cast<unsigned char>(text[i + k]));
    i += length;
  }
  return out;
}

std::string jsonStringField(std::string_view json, std::string_view key) {
  const std::string needle = "\"" + std::string(key) + "\"";
  size_t at = json.find(needle);
  if (at == std::string_view::npos) return {};
  at = json.find(':', at + needle.size());
  if (at == std::string_view::npos) return {};
  ++at;
  while (at < json.size() && (json[at] == ' ' || json[at] == '\n' || json[at] == '\t'))
    ++at;
  if (at >= json.size() || json[at] != '"')
    throw std::invalid_argument("invalid request field: " + std::string(key));
  ++at;
  std::string value;
  while (at < json.size() && json[at] != '"') {
    if (json[at] == '\\' && at + 1 < json.size()) {
      ++at;
      if (json[at] == 'n') value.push_back('\n');
      else if (json[at] == 't') value.push_back('\t');
      else if (json[at] == 'r') value.push_back('\r');
      else value.push_back(json[at]);
    } else {
      value.push_back(json[at]);
    }
    ++at;
  }
  if (at >= json.size()) throw std::invalid_argument("invalid request field: " + std::string(key));
  return value;
}

bool jsonBoolField(std::string_view json, std::string_view key, bool fallback) {
  const std::string needle = "\"" + std::string(key) + "\"";
  size_t at = json.find(needle);
  if (at == std::string_view::npos) return fallback;
  at = json.find(':', at + needle.size());
  if (at == std::string_view::npos)
    throw std::invalid_argument("invalid request field: " + std::string(key));
  while (++at < json.size() && (json[at] == ' ' || json[at] == '\n' || json[at] == '\t')) {}
  if (json.substr(at, 4) == "true") return true;
  if (json.substr(at, 5) == "false") return false;
  throw std::invalid_argument("invalid request field: " + std::string(key));
}

uint32_t jsonUIntField(std::string_view json, std::string_view key, uint32_t fallback) {
  const std::string needle = "\"" + std::string(key) + "\"";
  size_t at = json.find(needle);
  if (at == std::string_view::npos) return fallback;
  at = json.find(':', at + needle.size());
  if (at == std::string_view::npos) throw std::invalid_argument("invalid request field: " + std::string(key));
  ++at;
  while (at < json.size() && (json[at] == ' ' || json[at] == '\n' || json[at] == '\t')) ++at;
  uint64_t value = 0;
  size_t digits = 0;
  while (at < json.size() && json[at] >= '0' && json[at] <= '9') {
    value = value * 10 + uint64_t(json[at] - '0');
    if (value > 1000000) throw std::invalid_argument("invalid request field: " + std::string(key));
    ++at;
    ++digits;
  }
  if (digits == 0) throw std::invalid_argument("invalid request field: " + std::string(key));
  return static_cast<uint32_t>(value);
}

} // namespace

int serveAsrNative(int argc, char **argv, const std::filesystem::path &metallibPath) {
  if (argc != 3) throw std::invalid_argument("asr-native takes MODEL_DIRECTORY");
  const std::filesystem::path modelRoot = argv[2];

  model::CohereAsr transcriber(modelRoot, metallibPath);
  writeFrame(STDOUT_FILENO, "{\"ready\":true}");

  for (;;) {
    uint8_t header[8];
    if (!readExact(STDIN_FILENO, header, 1)) return 0;
    if (!readExact(STDIN_FILENO, header + 1, 7))
      throw std::runtime_error("asr-native request header is truncated");
    uint32_t jsonLength = 0, sampleCount = 0;
    for (int i = 0; i < 4; ++i) {
      jsonLength |= uint32_t(header[i]) << (8 * i);
      sampleCount |= uint32_t(header[4 + i]) << (8 * i);
    }
    if (jsonLength > kMaxRequestJsonBytes || sampleCount > kMaxChunkSamples) {
      writeFrame(STDOUT_FILENO, "{\"error\":\"request exceeds the engine's audio limits\"}");
      continue;
    }
    std::string json(size_t(jsonLength), '\0');
    if (jsonLength && !readExact(STDIN_FILENO, reinterpret_cast<uint8_t *>(json.data()), jsonLength))
      throw std::runtime_error("asr-native request is truncated");
    std::vector<float> samples(static_cast<size_t>(sampleCount));
    if (sampleCount && !readExact(STDIN_FILENO, reinterpret_cast<uint8_t *>(samples.data()),
                                  size_t(sampleCount) * sizeof(float)))
      throw std::runtime_error("asr-native request audio is truncated");

    try {
      if (sampleCount == 0) throw std::invalid_argument("audio chunk is empty");
      model::CohereAsr::Options options;
      options.language = jsonStringField(json, "language");
      const std::string mode = jsonStringField(json, "transcript_mode");
      if (!mode.empty()) options.transcriptMode = mode;
      options.maxNewTokens = jsonUIntField(json, "max_new_tokens", 0);
      options.alignment = jsonBoolField(json, "alignment", false);
      options.decode = jsonBoolField(json, "decode", true);
      const model::CohereAsr::Result result = transcriber.transcribe(samples, options);
      std::string payload = "{\"text\":\"";
      payload += jsonEscaped(result.text);
      payload += "\",\"tokens\":[";
      for (size_t i = 0; i < result.tokens.size(); ++i) {
        if (i) payload.push_back(',');
        payload += std::to_string(result.tokens[i]);
      }
      if (result.alignment) {
        const auto &alignment = *result.alignment;
        payload += "],\"alignment\":{\"frames\":";
        payload += std::to_string(alignment.frames);
        payload += ",\"classes\":";
        payload += std::to_string(alignment.classes);
        payload += ",\"boundary_frames\":";
        payload += std::to_string(alignment.boundaryFrames);
        payload += "}}";
      } else {
        payload += "]}";
      }
      writeFrame(STDOUT_FILENO, payload);
      if (result.alignment) {
        const auto &alignment = *result.alignment;
        const uint64_t logProbsBytes =
            uint64_t(alignment.logProbs.size()) * sizeof(float);
        const uint64_t boundaryBytes =
            uint64_t(alignment.boundaryLogits.size()) * sizeof(float);
        if (logProbsBytes + boundaryBytes >
            std::numeric_limits<uint32_t>::max())
          throw std::runtime_error("alignment logits exceed the frame size limit");
        const uint32_t length =
            static_cast<uint32_t>(logProbsBytes + boundaryBytes);
        uint8_t header[4];
        for (int i = 0; i < 4; ++i)
          header[i] = uint8_t((length >> (8 * i)) & 0xFF);
        writeExact(STDOUT_FILENO, header, 4);
        writeExact(STDOUT_FILENO,
                   reinterpret_cast<const uint8_t *>(alignment.logProbs.data()),
                   size_t(logProbsBytes));
        writeExact(STDOUT_FILENO,
                   reinterpret_cast<const uint8_t *>(alignment.boundaryLogits.data()),
                   size_t(boundaryBytes));
      }
    } catch (const std::exception &error) {
      writeFrame(STDOUT_FILENO, "{\"error\":\"" + jsonEscaped(error.what()) + "\"}");
    }
  }
}

} // namespace splash::engine
