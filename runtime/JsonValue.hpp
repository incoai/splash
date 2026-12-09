#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace splash::json {

// A JSON value as the runtime reads one: an object, array, string, number,
// boolean or null, parsed by `read` from UTF-8 bytes. Numbers hold the
// double the text names; keys of objects are unique and kept sorted.
class Value final {
public:
  enum class Kind : uint8_t { Null, Boolean, Number, String, Array, Object };
  using Array = std::vector<Value>;
  using Object = std::map<std::string, Value, std::less<>>;

  [[nodiscard]] Kind kind() const noexcept { return kind_; }
  [[nodiscard]] bool isNull() const noexcept { return kind_ == Kind::Null; }
  [[nodiscard]] bool isBoolean() const noexcept { return kind_ == Kind::Boolean; }
  [[nodiscard]] bool isNumber() const noexcept { return kind_ == Kind::Number; }
  [[nodiscard]] bool isString() const noexcept { return kind_ == Kind::String; }
  [[nodiscard]] bool isArray() const noexcept { return kind_ == Kind::Array; }
  [[nodiscard]] bool isObject() const noexcept { return kind_ == Kind::Object; }

  // Object access: null where the value is not an object or holds no key.
  [[nodiscard]] const Value *operator[](std::string_view key) const noexcept {
    if (kind_ != Kind::Object) return nullptr;
    const auto found = object_.find(key);
    return found == object_.end() ? nullptr : &found->second;
  }
  // Array access: checked.
  [[nodiscard]] const Value &at(size_t index) const {
    if (kind_ != Kind::Array || index >= array_.size())
      throw std::out_of_range("json array index out of range");
    return array_[index];
  }
  // The entries of an array, or of an object in key order.
  [[nodiscard]] const Array &array() const noexcept { return array_; }
  [[nodiscard]] const Object &object() const noexcept { return object_; }
  [[nodiscard]] size_t count() const noexcept {
    return kind_ == Kind::Array ? array_.size() : kind_ == Kind::Object ? object_.size() : 0;
  }
  [[nodiscard]] const std::string &string() const noexcept { return string_; }
  [[nodiscard]] double number() const noexcept { return number_; }
  [[nodiscard]] bool boolean() const noexcept { return boolean_; }

  bool operator==(const Value &) const = default;

private:
  Kind kind_ = Kind::Null;
  bool boolean_ = false;
  double number_ = 0.0;
  std::string string_;
  Array array_;
  Object object_;

  friend class Parser;
};

// Parses the JSON text in `input`; throws std::invalid_argument naming the
// offset of the first byte it cannot read.
[[nodiscard]] Value read(std::string_view input);

class Parser final {
public:
  explicit Parser(std::string_view input) : input_(input) {}

  Value parse() {
    Value value = parseValue();
    whitespace();
    if (at_ != input_.size()) fail("trailing content");
    return value;
  }

private:
  std::string_view input_;
  size_t at_ = 0;

  [[noreturn]] void fail(const char *problem) const {
    throw std::invalid_argument("json: " + std::string(problem) + " at byte " + std::to_string(at_));
  }
  [[nodiscard]] char peek() const { return at_ < input_.size() ? input_[at_] : '\0'; }
  char take() {
    if (at_ == input_.size()) fail("unexpected end");
    return input_[at_++];
  }
  void whitespace() {
    while (at_ < input_.size() && (input_[at_] == ' ' || input_[at_] == '\t' || input_[at_] == '\n' || input_[at_] == '\r'))
      ++at_;
  }
  void expect(char c) {
    if (take() != c) fail(std::string("expected '").append(1, c).append("'").c_str());
  }
  void literal(std::string_view word) {
    if (input_.substr(at_, word.size()) != word) fail("invalid literal");
    at_ += word.size();
  }

  Value parseValue() {
    whitespace();
    switch (peek()) {
    case '{': return parseObject();
    case '[': return parseArray();
    case '"': { Value v; v.kind_ = Value::Kind::String; v.string_ = parseString(); return v; }
    case 't': literal("true"); { Value v; v.kind_ = Value::Kind::Boolean; v.boolean_ = true; return v; }
    case 'f': literal("false"); { Value v; v.kind_ = Value::Kind::Boolean; return v; }
    case 'n': literal("null"); return Value{};
    default: return parseNumber();
    }
  }

  Value parseObject() {
    Value value;
    value.kind_ = Value::Kind::Object;
    take();
    whitespace();
    if (peek() == '}') { take(); return value; }
    for (;;) {
      whitespace();
      if (peek() != '"') fail("expected object key");
      std::string key = parseString();
      whitespace();
      expect(':');
      Value item = parseValue();
      if (!value.object_.emplace(std::move(key), std::move(item)).second)
        fail("duplicate object key");
      whitespace();
      if (take() == '}') return value;
      if (input_[at_ - 1] != ',') fail("expected ',' or '}'");
    }
  }

  Value parseArray() {
    Value value;
    value.kind_ = Value::Kind::Array;
    take();
    whitespace();
    if (peek() == ']') { take(); return value; }
    for (;;) {
      value.array_.push_back(parseValue());
      whitespace();
      if (take() == ']') return value;
      if (input_[at_ - 1] != ',') fail("expected ',' or ']'");
    }
  }

  std::string parseString() {
    expect('"');
    std::string result;
    for (;;) {
      const char c = take();
      if (c == '"') return result;
      if (static_cast<unsigned char>(c) < 0x20) fail("control character in string");
      if (c != '\\') {
        result.push_back(c);
        continue;
      }
      switch (take()) {
      case '"': result.push_back('"'); break;
      case '\\': result.push_back('\\'); break;
      case '/': result.push_back('/'); break;
      case 'b': result.push_back('\b'); break;
      case 'f': result.push_back('\f'); break;
      case 'n': result.push_back('\n'); break;
      case 'r': result.push_back('\r'); break;
      case 't': result.push_back('\t'); break;
      case 'u': parseUnicodeEscape(result); break;
      default: fail("invalid escape");
      }
    }
  }

  uint32_t hex4() {
    uint32_t code = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = take();
      code <<= 4;
      if (c >= '0' && c <= '9') code += c - '0';
      else if (c >= 'a' && c <= 'f') code += c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') code += c - 'A' + 10;
      else fail("invalid \\u escape");
    }
    return code;
  }

  void utf8(uint32_t code, std::string &out) {
    if (code < 0x80) out.push_back(static_cast<char>(code));
    else if (code < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (code >> 6)));
      out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else if (code < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (code >> 12)));
      out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (code >> 18)));
      out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    }
  }

  void parseUnicodeEscape(std::string &out) {
    uint32_t code = hex4();
    if (code >= 0xD800 && code <= 0xDBFF) {
      if (input_.substr(at_, 2) == "\\u") {
        at_ += 2;
        const uint32_t low = hex4();
        if (low >= 0xDC00 && low <= 0xDFFF) {
          code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
          utf8(code, out);
          return;
        }
        fail("invalid surrogate pair");
      }
      fail("lone surrogate");
    }
    if (code >= 0xDC00 && code <= 0xDFFF) fail("lone surrogate");
    utf8(code, out);
  }

  Value parseNumber() {
    const size_t begin = at_;
    if (peek() == '-') ++at_;
    if (peek() == '0') ++at_;
    else if (peek() >= '1' && peek() <= '9')
      while (peek() >= '0' && peek() <= '9') ++at_;
    else fail("invalid number");
    if (peek() == '.') {
      ++at_;
      if (!(peek() >= '0' && peek() <= '9')) fail("invalid fraction");
      while (peek() >= '0' && peek() <= '9') ++at_;
    }
    if (peek() == 'e' || peek() == 'E') {
      ++at_;
      if (peek() == '+' || peek() == '-') ++at_;
      if (!(peek() >= '0' && peek() <= '9')) fail("invalid exponent");
      while (peek() >= '0' && peek() <= '9') ++at_;
    }
    Value value;
    value.kind_ = Value::Kind::Number;
    const std::string_view text = input_.substr(begin, at_ - begin);
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value.number_);
    if (parsed.ec == std::errc::result_out_of_range)
      // Past the double range the grammar still accepts: inf stands, as
      // strtod's, and the checks that read it refuse it.
      value.number_ = text.front() == '-' ? -INFINITY : INFINITY;
    else if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size())
      fail("invalid number");
    return value;
  }
};

inline Value read(std::string_view input) { return Parser(input).parse(); }

// The JSON value of the file at path; refuses a file past `maximumBytes` or
// one it cannot read, naming it `label` ("upstream model config").
[[nodiscard]] inline Value readFile(const std::filesystem::path &path, std::string_view label,
                                    uint64_t maximumBytes) {
  std::error_code sizeError;
  const uintmax_t bytes = std::filesystem::file_size(path, sizeError);
  if (sizeError)
    throw std::invalid_argument("could not read " + std::string(label) + ": " + sizeError.message());
  if (bytes > maximumBytes)
    throw std::invalid_argument(std::string(label) + " exceeds " + std::to_string(maximumBytes) + " bytes");
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::invalid_argument("could not read " + std::string(label));
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  try {
    return read(text);
  } catch (const std::invalid_argument &error) {
    throw std::invalid_argument("could not parse " + std::string(label) + ": " + error.what());
  }
}

} // namespace splash::json
