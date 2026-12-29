#pragma once

#include "ane/Program.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace splash::ops::ane_products {

// ANE matrix products use int8 constant weights. On M4 Pro, product-only functions run 16 to 19 T multiply-adds/s;
// weights are read at program load.

// Functions use rows in `kRowBlock` increments through `kRows`; 256 rows run at 15 to 19 T multiply-adds/s on M4 Pro.
inline constexpr uint32_t kRows = 1024, kRowBlock = 256;
// Functions use multiples of `kRowBlock` through `kRows`. Smaller functions add 1 to 2 ms load time on M4 Pro.
[[nodiscard]] inline std::vector<uint32_t> everyRows() {
  std::vector<uint32_t> rows;
  for (uint32_t each = kRowBlock; each <= kRows; each += kRowBlock) rows.push_back(each);
  return rows;
}
// On M4 Pro, blocks above 18,432 outputs or segments above 7,680 inputs lose throughput; 8,192 inputs run four times
// slower.
inline constexpr uint32_t kMostBlock = 18432, kMostSegment = 7680;

// `segments` gives input counts; weights are [outputs, inputs] int8 and output is [outputs, kRows] fp16. Each product
// is scaled by 2^-7.
struct Product final {
  std::string name;
  uint32_t outputs = 0;
  std::vector<uint32_t> segments;
  [[nodiscard]] uint32_t inputs() const noexcept;
};
// At most 65,504 unit-magnitude terms fit in fp16 without overflow.
inline constexpr uint32_t kMostInputs = 65504;

// Split `count` into the fewest whole `unit` multiples, each at most `most`, with larger parts first.
[[nodiscard]] std::vector<uint32_t> parts(uint32_t count, uint32_t unit, uint32_t most);

// A constant stores [outputs, inputs] weights for one product segment. `offset` and `record` are byte offsets in the
// blob.
struct Constant final {
  uint32_t product = 0, segment = 0, firstOutput = 0, outputs = 0, firstInput = 0, inputs = 0;
  uint64_t record = 0, offset = 0;
};

// Build the program and blob layout. Throws std::invalid_argument if outputs are zero, a segment is zero or exceeds
// kMostSegment, or inputs exceed kMostInputs.
class Source final {
public:
  // `rows` must rise in whole `kRowBlock` steps through `kRows`. Each product's functions share constants; evaluation
  // cost follows function rows, even when unfilled.
  explicit Source(std::vector<Product> products, std::vector<uint32_t> rows = {kRows});

  [[nodiscard]] const std::vector<Product> &products() const noexcept { return products_; }
  [[nodiscard]] const std::vector<Constant> &constants() const noexcept { return constants_; }
  [[nodiscard]] const std::vector<uint32_t> &rows() const noexcept { return rows_; }
  // Return the smallest function for `product` that supports `rows`.
  [[nodiscard]] std::string functionFor(uint32_t product, uint32_t rows) const;
  // The blob size in bytes, approximately the weight size.
  [[nodiscard]] uint64_t blobBytes() const noexcept { return bytes_; }
  // Create a zero-weight blob with constant records, or write only those records into a blob of `blobBytes()` bytes.
  [[nodiscard]] std::vector<uint8_t> blob() const;
  void record(std::span<uint8_t> blob) const;
  // Generated ANE text uses surfaces with a `kRows`-value row stride.
  [[nodiscard]] std::string text() const;

private:
  [[nodiscard]] std::string function(uint32_t product, uint32_t rows) const;

  std::vector<Product> products_;
  std::vector<uint32_t> rows_;
  std::vector<Constant> constants_;
  uint64_t bytes_ = 0;
};

} // namespace splash::ops::ane_products
