#include "model/FitqCheckpoint.hpp"

#include "Checked.hpp"
#include "metal/kernels/common/trellis.h"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"

#import <Foundation/Foundation.h>

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <string>

namespace splash::model {
namespace {

constexpr uint64_t kMaxHeaderBytes = 100'000'000;

[[noreturn]] void invalid(std::string_view field) {
  throw WeightStoreError("invalid FITQ " + std::string(field));
}

uint64_t integer(id value, std::string_view field) {
  if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
    invalid(field);
  const double real = [value doubleValue];
  if (!std::isfinite(real) || real < 0 || real > 9007199254740991.0 || std::floor(real) != real)
    invalid(field);
  return [value unsignedLongLongValue];
}

std::string stringValue(id value, std::string_view field) {
  if (![value isKindOfClass:[NSString class]]) invalid(field);
  const char *utf8 = [value UTF8String];
  if (!utf8) invalid(field);
  std::string result(utf8);
  if (result.size() != [value lengthOfBytesUsingEncoding:NSUTF8StringEncoding]) invalid(field);
  return result;
}

NSDictionary *object(id value, std::string_view field) {
  if (![value isKindOfClass:[NSDictionary class]]) invalid(field);
  return value;
}

// Locate the raw JSON object values that FITQ hashes. Foundation validates the
// JSON grammar; track object keys here because its parser collapses duplicates.
class HeaderRanges final {
public:
  explicit HeaderRanges(std::string_view json) : json_(json) {}
  std::map<std::string, std::string_view, std::less<>> fields() {
    std::map<std::string, std::string_view, std::less<>> result;
    readObject(0, &result);
    if (at_ != json_.size()) invalid("header JSON");
    return result;
  }

private:
  char next() const { return at_ < json_.size() ? json_[at_] : '\0'; }
  bool take(char c) {
    if (next() != c) return false;
    ++at_;
    return true;
  }
  void expect(char c) { if (!take(c)) invalid("header JSON"); }
  std::string_view readString() {
    const size_t start = at_;
    expect('"');
    while (at_ < json_.size()) {
      const char c = json_[at_++];
      if (c == '"') return json_.substr(start, at_ - start);
      if (c == '\\' && at_ < json_.size()) ++at_;
    }
    invalid("header string");
  }
  std::string key() {
    const std::string_view raw = readString();
    if (raw.find('\\') == raw.npos) return std::string(raw.substr(1, raw.size() - 2));
    NSData *data = [NSData dataWithBytes:raw.data() length:raw.size()];
    return stringValue([NSJSONSerialization JSONObjectWithData:data options:NSJSONReadingFragmentsAllowed error:nil],
                       "header key");
  }
  void readObject(unsigned depth, std::map<std::string, std::string_view, std::less<>> *result = nullptr) {
    expect('{');
    if (take('}')) return;
    std::set<std::string, std::less<>> keys;
    do {
      std::string name = key();
      if (!keys.insert(name).second) invalid("duplicate key " + name);
      expect(':');
      const size_t start = at_;
      value(depth + 1);
      if (result) result->emplace(std::move(name), json_.substr(start, at_ - start));
    } while (take(','));
    expect('}');
  }
  void value(unsigned depth) {
    if (depth > 64) invalid("header nesting");
    switch (next()) {
    case '"': static_cast<void>(readString()); return;
    case '{': readObject(depth); return;
    case '[':
      ++at_;
      if (take(']')) return;
      do { value(depth + 1); } while (take(','));
      expect(']');
      return;
    default:
      const size_t start = at_;
      while (const char c = next()) {
        if (c == ']' || c == '}' || c == ',') break;
        if (c <= ' ') invalid("header whitespace");
        ++at_;
      }
      if (at_ == start) invalid("header value");
    }
  }
  std::string_view json_;
  size_t at_ = 0;
};

bool digestText(std::string_view hash) {
  return hash.size() == 64 && std::ranges::all_of(hash, [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

std::string_view checkHeaderDigests(std::string_view json, NSDictionary *meta) {
  const auto root = HeaderRanges(json).fields();
  const auto fields = HeaderRanges(root.at("meta")).fields();
  const std::string signature = stringValue(meta[@"signature"], "header signature");
  const auto signatureField = fields.find("signature"), tensorsField = fields.find("tensor_sha256");
  if (!digestText(signature) || signatureField == fields.end() || signatureField->second != '"' + signature + '"')
    invalid("header signature");
  std::string unsignedHeader(json);
  unsignedHeader.replace(signatureField->second.data() - json.data() + 1, signature.size(), signature.size(), '0');
  if (weightDigest(unsignedHeader) != signature) invalid("header signature");
  if (tensorsField == fields.end()) invalid("tensor digests");
  std::string weights = "{\"tensor_sha256\":";
  weights += tensorsField->second;
  weights += ",\"tensors\":";
  weights += root.at("tensors");
  weights += '}';
  if (weightDigest(weights) != stringValue(meta[@"weights_sha256"], "weight digest")) invalid("weight digest");
  return root.at("tensors");
}

struct Record final {
  std::string kind, digest;
  SourceTensor tensor;
  std::map<std::string, SourceTensor, std::less<>> parts;
  uint32_t rotIn = 0, rotOut = 0;
  std::string inputSigns;
  TrellisCode code{};
  float unit = 0;

  const SourceTensor &part(std::string_view name, uint64_t bytes, std::string_view tensor) const {
    const auto at = parts.find(name);
    if (at == parts.end() || at->second.bytes != bytes) invalid(std::string(tensor) + " part " + std::string(name));
    return at->second;
  }
};

uint32_t dimension(id value, std::string_view field) {
  const uint64_t n = integer(value, field);
  if (!n || n > UINT32_MAX) invalid(field);
  return static_cast<uint32_t>(n);
}

std::vector<std::string> keys(NSDictionary *dictionary) {
  std::vector<std::string> result;
  result.reserve(dictionary.count);
  for (id key in dictionary) result.push_back(stringValue(key, "key"));
  std::ranges::sort(result);
  return result;
}

NSString *nsKey(std::string_view name) {
  return [[NSString alloc] initWithBytes:name.data() length:name.size() encoding:NSUTF8StringEncoding];
}

void readRotation(Record &record, NSDictionary *entry, std::string_view name) {
  record.rotIn = dimension(entry[@"rot_in"], name);
  record.rotOut = dimension(entry[@"rot_out"], name);
  if (entry[@"sign_in"] != [NSNull null]) record.inputSigns = stringValue(entry[@"sign_in"], name);
}

void readPackedFields(Record &record, NSDictionary *entry, std::string_view name, std::string_view json) {
  record.code = oqhCode(stringValue(entry[@"code"], name));
  if (![entry[@"unit"] isKindOfClass:[NSNumber class]] || ![entry[@"centre"] isKindOfClass:[NSNumber class]])
    invalid(name);
  // Foundation can round decimal units differently in doubleValue and stringValue.
  // Convert the stored token, whose nearest fp64 value must itself be an fp32 value.
  const auto fields = HeaderRanges(json).fields();
  const auto unitText = fields.at("unit");
  double unit = 0;
  const auto [end, error] = std::from_chars(unitText.data(), unitText.data() + unitText.size(), unit);
  if (error != std::errc{} || end != unitText.data() + unitText.size()) invalid(name);
  record.unit = static_cast<float>(unit);
  const uint64_t state = record.code == TrellisT3p5 ? 24 : 32;
  if (!(unit > 0) || !std::isfinite(unit) || unit != record.unit ||
      [entry[@"centre"] doubleValue] != trellis_centre(record.code) || integer(entry[@"L"], name) != state ||
      integer(entry[@"V"], name) != 4 || integer(entry[@"kS"], name) != record.code / 2)
    invalid(name);
  readRotation(record, entry, name);
}

uint32_t exactItemBytes(std::string_view type) {
  if (type == "BF16" || type == "F16" || type == "I16" || type == "U16") return 2;
  if (type == "F32" || type == "I32" || type == "U32") return 4;
  if (type == "F64" || type == "I64" || type == "U64") return 8;
  if (type == "BOOL" || type == "I8" || type == "U8" || type == "F8_E4M3" || type == "F8_E5M2") return 1;
  return 0;
}

// Check the zero alignment gap while the previous part's extent is known.
void checkGap(const WeightSource &file, uint64_t from, uint64_t until) {
  std::array<uint8_t, 63> padding;
  const std::span gap = std::span(padding).first(until - from);
  if (!gap.empty()) file.readData(from, gap);
  if (std::ranges::any_of(gap, [](uint8_t value) { return value != 0; })) invalid("payload padding");
}

void verify(const Record &record, std::string_view name, std::span<uint8_t> buffer) {
  CC_SHA256_CTX context;
  CC_SHA256_Init(&context);
  for (const auto &[key, source] : record.parts)
    for (uint64_t at = 0; at < source.bytes; at += buffer.size()) {
      auto part = buffer.first(std::min<uint64_t>(buffer.size(), source.bytes - at));
      source.read(at, part);
      CC_SHA256_Update(&context, part.data(), static_cast<CC_LONG>(part.size()));
    }
  std::array<uint8_t, CC_SHA256_DIGEST_LENGTH> digest;
  CC_SHA256_Final(digest.data(), &context);
  if (digestHex(digest) != record.digest) invalid(std::string(name) + " digest");
}

} // namespace

struct FitqCheckpoint::Impl {
  Impl(const std::filesystem::path &path, SourceContents sourceContents) : file(path), contents(sourceContents) {}
  WeightSource file;
  SourceContents contents;
  std::optional<std::pair<uint64_t, std::string>> configIdentity;
  std::map<std::string, Record, std::less<>> records;
};

FitqCheckpoint::FitqCheckpoint(const std::filesystem::path &path, SourceContents contents)
    : impl_(std::make_unique<Impl>(path, contents)) {
  WeightSource &file = impl_->file;
  @autoreleasepool {
    std::array<uint8_t, 16> prefix;
    if (file.bytes() < prefix.size()) invalid("prefix");
    file.readFile(0, prefix);
    if (std::memcmp(prefix.data(), "FITQ\1\0\0\0", 8)) invalid("magic or version");
    uint64_t length;
    std::memcpy(&length, prefix.data() + 8, sizeof(length));
    if (!length || length > kMaxHeaderBytes || length > file.bytes() - prefix.size() || (16 + length) % 64)
      invalid("header length");
    file.setDataOffset(16 + length);
    std::string header(length, '\0');
    file.readFile(16, {reinterpret_cast<uint8_t *>(header.data()), header.size()});
    const size_t last = header.find_last_not_of(' ');
    if (last == header.npos || length - last > 64 || header[last] != '}') invalid("header padding");
    header.resize(last + 1);
    NSData *json = [NSData dataWithBytesNoCopy:header.data() length:header.size() freeWhenDone:NO];
    NSDictionary *root = object([NSJSONSerialization JSONObjectWithData:json options:0 error:nil], "header object");
    NSDictionary *meta = object(root[@"meta"], "metadata");
    NSDictionary *tensors = object(root[@"tensors"], "tensor index");
    NSDictionary *digests = object(meta[@"tensor_sha256"], "tensor digests");
    static_cast<void>(object(meta[@"names"], "model names"));
    if (root.count != 4 || ![root[@"format"] isEqual:@"FITQ"] || integer(root[@"version"], "version") != 1 ||
        !tensors.count || tensors.count != digests.count)
      invalid("header fields");
    const auto tensorJson = HeaderRanges(checkHeaderDigests(header, meta)).fields();
    if (id sourceFiles = meta[@"source_files"]) {
      NSDictionary *sources = object(sourceFiles, "source files");
      for (const std::string &name : keys(sources)) {
        if (name.empty() || name == "." || name == ".." || name.ends_with(".fitq") ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") != name.npos)
          invalid("source file name");
        NSDictionary *source = object(sources[nsKey(name)], name);
        const uint64_t bytes = integer(source[@"bytes"], name);
        std::string digest = stringValue(source[@"sha256"], name);
        if (source.count != 2 || !digestText(digest)) invalid(name);
        if (name == "config.json") impl_->configIdentity = {bytes, std::move(digest)};
      }
    }

    const bool complete = contents == SourceContents::Files;
    const uint64_t payload = complete ? file.bytes() - file.dataOffset() : UINT64_MAX / 2;
    uint64_t end = 0;
    for (const std::string &name : keys(tensors)) {
      @autoreleasepool {
        NSString *key = nsKey(name);
        NSDictionary *entry = object(tensors[key], name);
        NSDictionary *parts = object(entry[@"parts"], name);
        Record record{.kind = stringValue(entry[@"kind"], name), .digest = stringValue(digests[key], name)};
        if (!digestText(record.digest) || ![entry[@"shape"] isKindOfClass:[NSArray class]] ||
            ![entry[@"role"] isKindOfClass:[NSString class]] || ![entry[@"layer"] isKindOfClass:[NSNumber class]])
          invalid(name);
        for (id value in entry[@"shape"]) record.tensor.shape.push_back(integer(value, name));
        for (const std::string &part : keys(parts)) {
          NSArray *range = parts[nsKey(part)];
          if (![range isKindOfClass:[NSArray class]] || range.count != 2) invalid(name);
          const uint64_t offset = integer(range[0], name), bytes = integer(range[1], name);
          if (offset != ((end + 63) & ~uint64_t{63}) || offset > payload || !bytes || bytes > payload - offset)
            invalid(std::string(name) + " part " + part);
          if (complete) checkGap(file, end, offset);
          end = offset + bytes;
          record.parts.emplace(part, SourceTensor{.file = &file, .offset = offset, .bytes = bytes});
        }
        if (record.kind == "packed") readPackedFields(record, entry, name, tensorJson.at(name));
        if (record.kind == "plain8") readRotation(record, entry, name);
        if (record.kind == "signs") {
          record.rotIn = dimension(entry[@"block"], name);
          if (record.tensor.shape != std::vector<uint64_t>{dimension(entry[@"n"], name)} ||
              !std::has_single_bit(record.rotIn) || record.tensor.shape.front() % record.rotIn)
            invalid(name);
        }
        if (record.kind == "exact") {
          record.tensor.dtype = stringValue(entry[@"dtype"], name);
          uint64_t bytes = exactItemBytes(record.tensor.dtype);
          if (!bytes || record.parts.size() != 1) invalid(name);
          for (const auto size : record.tensor.shape) bytes = checkedMultiply<WeightStoreError>(bytes, size, name);
          const auto &source = record.part("data", bytes, name);
          record.tensor.file = source.file;
          record.tensor.offset = source.offset;
          record.tensor.bytes = source.bytes;
        }
        impl_->records.emplace(name, std::move(record));
      }
    }
    if (complete && end != payload) invalid("payload length");
  }
  checkUnchanged();
}

FitqCheckpoint::~FitqCheckpoint() = default;

bool FitqCheckpoint::hasPacked(std::string_view name) const noexcept {
  const auto at = impl_->records.find(name);
  return at != impl_->records.end() && at->second.kind == "packed";
}

const SourceTensor *FitqCheckpoint::find(std::string_view name) const noexcept {
  const auto range = impl_->records.find(name);
  return range == impl_->records.end() ? nullptr : &range->second.tensor;
}

std::vector<std::string> FitqCheckpoint::names(std::string_view prefix) const {
  std::vector<std::string> result;
  for (auto it = impl_->records.lower_bound(prefix); it != impl_->records.end() && it->first.starts_with(prefix); ++it)
    result.push_back(it->first);
  return result;
}

std::optional<FitqMatrix> FitqCheckpoint::matrix(std::string_view name) const {
  const auto at = impl_->records.find(name);
  if (at == impl_->records.end()) return std::nullopt;
  const Record &record = at->second;
  const bool packed = record.kind == "packed", int8Row = record.kind == "int8row";
  if (!packed && !int8Row && record.kind != "plain8") return std::nullopt;
  const auto &shape = record.tensor.shape;
  if (shape.size() != 2 || !shape[0] || !shape[1] || shape[0] > UINT32_MAX || shape[1] > UINT32_MAX)
    invalid(name);
  const auto rows = static_cast<uint32_t>(shape[0]), columns = static_cast<uint32_t>(shape[1]);
  if (int8Row) {
    if (record.parts.size() != 2) invalid(name);
    return FitqMatrix{FitqMatrixKind::Int8Row, rows, columns, 1, 1, {}, 1,
                     record.part("u8", uint64_t{rows} * columns, name), record.part("scale", 2ULL * rows, name), {}, {}};
  }
  if (rows % 16 || columns % 16 || !std::has_single_bit(record.rotOut) || !std::has_single_bit(record.rotIn) ||
      record.rotIn > 8192 || record.rotOut > TRELLIS_OUTPUT_BLOCK || rows % record.rotOut || columns % record.rotIn ||
      record.parts.size() != (record.rotOut == 1 ? 2 : 3))
    invalid(std::string(name) + " rotation or shape");
  const auto input = impl_->records.find(record.inputSigns);
  SourceTensor inputSigns, outputSigns;
  if (record.rotIn > 1) {
    if (input == impl_->records.end() || input->second.kind != "signs" || input->second.rotIn != record.rotIn ||
        input->second.parts.size() != 1 || input->second.tensor.shape != std::vector<uint64_t>{columns})
      invalid(std::string(name) + " input signs");
    inputSigns = input->second.part("bits", (uint64_t{columns} + 31) / 32 * 4, input->first);
  } else if (!record.inputSigns.empty()) {
    invalid(std::string(name) + " input signs");
  }
  if (record.rotOut > 1) outputSigns = record.part("out_signs", (uint64_t{rows} + 31) / 32 * 4, name);
  const uint64_t bytes = packed ? uint64_t{rows / 16} * (columns / 16) * record.code * sizeof(uint32_t)
                                : uint64_t{rows} * columns;
  const auto kind = packed ? FitqMatrixKind::Packed : FitqMatrixKind::Plain8;
  return FitqMatrix{kind, rows, columns, record.rotIn, record.rotOut, record.code, packed ? record.unit : 1,
                   record.part(packed ? "streams" : "u8", bytes, name), record.part("s_row", 2ULL * rows, name),
                   std::move(inputSigns), std::move(outputSigns)};
}

FitqMatrix FitqCheckpoint::packed(std::string_view name) const {
  auto result = matrix(name);
  if (!result || result->kind != FitqMatrixKind::Packed) invalid(std::string(name) + " is not a packed matrix");
  if (impl_->contents == SourceContents::Files) {
    const auto at = impl_->records.find(name);
    std::vector<uint8_t> buffer(1 << 20);
    verify(at->second, name, buffer);
    if (result->rotIn > 1) {
      const auto input = impl_->records.find(at->second.inputSigns);
      verify(input->second, input->first, buffer);
    }
    checkUnchanged();
  }
  return *result;
}

void FitqCheckpoint::verifyConfig(const std::filesystem::path &path) const {
  if (!impl_->configIdentity) return;
  const auto &[length, digest] = *impl_->configIdentity;
  const WeightSource config(path);
  if (config.bytes() != length || length > kMaxHeaderBytes) invalid("config.json size");
  std::vector<uint8_t> bytes(length);
  config.readFile(0, bytes);
  if (weightDigest(bytes) != digest) invalid("config.json digest");
  config.checkUnchanged();
}

void FitqCheckpoint::verifyPayload() const {
  if (impl_->contents != SourceContents::Files) invalid("payload is absent");
  std::vector<uint8_t> buffer(1 << 20);
  for (const auto &[name, record] : impl_->records) verify(record, name, buffer);
  checkUnchanged();
}

void FitqCheckpoint::checkUnchanged() const { impl_->file.checkUnchanged(); }

} // namespace splash::model
