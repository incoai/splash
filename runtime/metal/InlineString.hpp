#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>

namespace splash::metal {

// A null-terminated string that keeps up to Capacity bytes inline and falls
// back to std::string only past that. Every production Metal pipeline name in
// splash.metallib is at most 59 bytes, so 63 bytes keeps all of them inline
// without heap allocation during CommandGraph build and teardown.
template <size_t Capacity>
class InlineString final {
  static_assert(Capacity > 0 && Capacity <= UINT32_MAX,
                "inline string capacity must be positive and fit 32 bits");

public:
  InlineString() noexcept { inline_[0] = '\0'; }
  InlineString(std::string_view value) { assign(value); }
  InlineString(const char *value) { assign(value ? std::string_view(value) : std::string_view{}); }
  InlineString(const std::string &value) { assign(std::string_view(value)); }

  InlineString(const InlineString &other) { assign(other.view()); }
  InlineString(InlineString &&other) noexcept { moveFrom(std::move(other)); }

  InlineString &operator=(const InlineString &other) {
    if (this != &other) assign(other.view());
    return *this;
  }
  InlineString &operator=(InlineString &&other) noexcept {
    if (this != &other) moveFrom(std::move(other));
    return *this;
  }
  InlineString &operator=(std::string_view value) {
    assign(value);
    return *this;
  }
  InlineString &operator=(const char *value) {
    assign(value ? std::string_view(value) : std::string_view{});
    return *this;
  }
  InlineString &operator=(const std::string &value) {
    assign(std::string_view(value));
    return *this;
  }

  [[nodiscard]] std::string_view view() const noexcept {
    return overflow_.empty() ? std::string_view(inline_, size_) : std::string_view(overflow_);
  }
  [[nodiscard]] const char *data() const noexcept {
    return overflow_.empty() ? inline_ : overflow_.data();
  }
  [[nodiscard]] const char *c_str() const noexcept {
    return overflow_.empty() ? inline_ : overflow_.c_str();
  }
  [[nodiscard]] size_t size() const noexcept {
    return overflow_.empty() ? size_ : overflow_.size();
  }
  [[nodiscard]] bool empty() const noexcept { return size() == 0; }

  operator std::string_view() const noexcept { return view(); }
  operator std::string() const { return std::string(view()); }

  [[nodiscard]] bool starts_with(std::string_view prefix) const noexcept {
    return view().starts_with(prefix);
  }
  [[nodiscard]] bool ends_with(std::string_view suffix) const noexcept {
    return view().ends_with(suffix);
  }
  [[nodiscard]] size_t find(std::string_view needle, size_t pos = 0) const noexcept {
    return view().find(needle, pos);
  }
  [[nodiscard]] size_t rfind(std::string_view needle, size_t pos = std::string_view::npos) const noexcept {
    return view().rfind(needle, pos);
  }
  [[nodiscard]] std::string substr(size_t pos = 0, size_t count = std::string_view::npos) const {
    return std::string(view().substr(pos, count));
  }

  friend bool operator==(const InlineString &a, const InlineString &b) noexcept { return a.view() == b.view(); }
  friend bool operator==(const InlineString &a, std::string_view b) noexcept { return a.view() == b; }
  friend bool operator==(std::string_view a, const InlineString &b) noexcept { return a == b.view(); }
  friend bool operator==(const InlineString &a, const char *b) noexcept {
    return b && a.view() == std::string_view(b);
  }
  friend bool operator==(const char *a, const InlineString &b) noexcept {
    return a && std::string_view(a) == b.view();
  }
  friend bool operator==(const InlineString &a, const std::string &b) noexcept { return a.view() == b; }
  friend bool operator==(const std::string &a, const InlineString &b) noexcept { return a == b.view(); }

  friend std::string operator+(const InlineString &a, const char *b) {
    std::string out(a.view());
    if (b) out.append(b);
    return out;
  }
  friend std::string operator+(const char *a, const InlineString &b) {
    std::string out(a ? a : "");
    out.append(b.view());
    return out;
  }
  friend std::string operator+(const InlineString &a, std::string_view b) {
    std::string out(a.view());
    out.append(b);
    return out;
  }
  friend std::string operator+(std::string_view a, const InlineString &b) {
    std::string out(a);
    out.append(b.view());
    return out;
  }
  friend std::string operator+(const InlineString &a, const std::string &b) {
    std::string out(a.view());
    out.append(b);
    return out;
  }
  friend std::string operator+(const std::string &a, const InlineString &b) {
    std::string out(a);
    out.append(b.view());
    return out;
  }
  friend std::ostream &operator<<(std::ostream &out, const InlineString &value) {
    return out << value.view();
  }

private:
  void assign(std::string_view value) {
    if (value.size() <= Capacity) {
      if (!value.empty()) std::memmove(inline_, value.data(), value.size());
      inline_[value.size()] = '\0';
      size_ = static_cast<uint32_t>(value.size());
      overflow_.clear();
    } else {
      overflow_.assign(value.data(), value.size());
      inline_[0] = '\0';
      size_ = 0;
    }
  }

  void moveFrom(InlineString &&other) noexcept {
    if (other.overflow_.empty()) {
      overflow_.clear();
      if (other.size_) std::memcpy(inline_, other.inline_, other.size_);
      inline_[other.size_] = '\0';
      size_ = other.size_;
      other.inline_[0] = '\0';
      other.size_ = 0;
    } else {
      overflow_ = std::move(other.overflow_);
      other.overflow_.clear();
      inline_[0] = '\0';
      size_ = 0;
    }
  }

  char inline_[Capacity + 1];
  uint32_t size_ = 0;
  std::string overflow_;
};

} // namespace splash::metal
