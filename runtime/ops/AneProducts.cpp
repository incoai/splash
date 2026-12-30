#include "ops/AneProducts.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace splash::ops::ane_products {
namespace {

using Element = ane::Surface::Element;

constexpr uint64_t kRecordBytes = 64;
uint64_t aligned(uint64_t bytes) { return (bytes + kRecordBytes - 1) / kRecordBytes * kRecordBytes; }

// ANE image shape for `channels` by `rows` values.
std::string image(uint32_t channels, uint32_t rows) {
  return "[1, " + std::to_string(channels) + ", 1, " + std::to_string(rows) + "]";
}
// An ANE surface descriptor with `element` and a `kRows` row stride.
ane::Surface surfaceOf(Element element) {
  ane::Surface surface;
  surface.element = element;
  surface.strideBytes = ane::Surface::rowBytes(kRows, element);
  return surface;
}

} // namespace

uint32_t Product::inputs() const noexcept { return std::accumulate(segments.begin(), segments.end(), 0U); }

std::vector<uint32_t> parts(uint32_t count, uint32_t unit, uint32_t most) {
  if (!count || !unit || most < unit) throw std::invalid_argument("no parts of a product");
  const uint32_t units = (count + unit - 1) / unit, each = most / unit, number = (units + each - 1) / each;
  std::vector<uint32_t> result;
  for (uint32_t part = 0, left = count; part < number; ++part) {
    const uint32_t size = std::min(left, (units / number + (part < units % number)) * unit);
    result.push_back(size);
    left -= size;
  }
  return result;
}

Source::Source(std::vector<Product> products, std::vector<uint32_t> rows)
    : products_(std::move(products)), rows_(std::move(rows)), bytes_(kRecordBytes) {
  if (rows_.empty() || rows_.back() != kRows || !rows_.front() || std::ranges::adjacent_find(rows_, std::greater_equal{}) != rows_.end() ||
      std::ranges::any_of(rows_, [](uint32_t each) { return each % kRowBlock; }))
    throw std::invalid_argument("a Neural Engine program of rows it does not run");
  std::unordered_set<std::string> names;
  for (uint32_t index = 0; index < products_.size(); ++index) {
    const Product &product = products_[index];
    if (!product.outputs || product.segments.empty() || product.inputs() > kMostInputs || !names.insert(product.name).second)
      throw std::invalid_argument("the Neural Engine takes no product " + product.name);
    uint32_t firstInput = 0;
    for (uint32_t segment = 0; segment < product.segments.size(); ++segment) {
      const uint32_t inputs = product.segments[segment];
      if (!inputs || inputs > kMostSegment)
        throw std::invalid_argument("the Neural Engine takes no " + std::to_string(inputs) + " inputs at once of " + product.name);
      uint32_t firstOutput = 0;
      for (const uint32_t outputs : parts(product.outputs, 128, kMostBlock)) {
        const uint64_t record = bytes_, offset = record + kRecordBytes;
        constants_.push_back({index, segment, firstOutput, outputs, firstInput, inputs, record, offset});
        bytes_ = aligned(offset + uint64_t{outputs} * inputs);
        firstOutput += outputs;
      }
      firstInput += inputs;
    }
  }
  if (constants_.empty()) throw std::invalid_argument("a Neural Engine program of no products");
}

std::vector<uint8_t> Source::blob() const {
  std::vector<uint8_t> blob(bytes_);
  record(blob);
  return blob;
}

// Write the constant count, storage header, and each constant record into a blob of exactly `blobBytes()` bytes.
void Source::record(std::span<uint8_t> blob) const {
  if (blob.size() != bytes_) throw std::invalid_argument("records of a Neural Engine program in another blob");
  const auto put = [&](uint64_t offset, auto value) { std::memcpy(blob.data() + offset, &value, sizeof value); };
  put(0, static_cast<uint32_t>(constants_.size()));
  put(4, uint32_t{2}); // storage version
  for (const Constant &constant : constants_) {
    put(constant.record, uint32_t{0xdeadbeef});
    put(constant.record + 4, uint32_t{4}); // int8
    put(constant.record + 8, uint64_t{constant.outputs} * constant.inputs);
    put(constant.record + 16, constant.offset);
  }
}

std::string Source::functionFor(uint32_t product, uint32_t rows) const {
  const auto least = std::ranges::lower_bound(rows_, rows);
  if (!rows || least == rows_.end()) throw std::invalid_argument("rows no function of a Neural Engine program takes");
  // Use the product name for `kRows`; append the row count for smaller functions.
  return products_.at(product).name + (*least == kRows ? "" : "_" + std::to_string(*least));
}

std::string Source::function(uint32_t index, uint32_t count) const {
  const Product &product = products_[index];
  std::string parameters, body;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  const auto rows = [&](const std::string &name, uint32_t channels, uint32_t width, const std::string &expression) {
    line("tensor<fp16, " + image(channels, width) + "> " + name + " = " + expression);
  };
  const auto joined = [&](const std::vector<std::string> &names, uint32_t axis) {
    std::string values;
    for (const std::string &name : names) values += (values.empty() ? "" : ", ") + name;
    return "concat(axis = int32(" + std::to_string(axis) + "), interleave = bool(false), values = (" + values + "))";
  };
  const ane::Surface input = surfaceOf(Element::Int8), output = surfaceOf(Element::Float16);
  for (uint32_t segment = 0; segment < product.segments.size(); ++segment) {
    const uint32_t inputs = product.segments[segment];
    const std::string x = "x" + std::to_string(segment), size = "[1, 1, " + std::to_string(inputs) + ", " + std::to_string(count) + "]";
    parameters += (segment ? ", " : "") + input.bufferType(inputs, count) + " " + x;
    line("tensor<int8, " + size + "> " + x + "_t = tensor_buffer_to_tensor<ios17>(input = " + x + ")");
    line("tensor<fp16, " + size + "> " + x + "_d = dequantize(input = " + x + "_t, scale = fp16(0x1p-7))");
    rows(x + "_i", inputs, count, "reshape(x = " + x + "_d, shape = tensor<int32, [4]>(" + image(inputs, count) + "))");
  }
  // Each constant supplies one weight block for this product's row block.
  std::vector<std::pair<const Constant *, std::string>> weights;
  for (const Constant &constant : constants_) {
    if (constant.product != index) continue;
    const std::string name = "w" + std::to_string(weights.size()), size = "[" + std::to_string(constant.outputs) + ", " + std::to_string(constant.inputs) + ", 1, 1]";
    line("tensor<fp16, " + size + "> " + name + " = constexpr_blockwise_shift_scale(data = tensor<int8, " + size +
         ">(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" + std::to_string(constant.record) +
         "))), scale = tensor<fp16, [1, 1, 1, 1]>([[[[0x1p-7]]]]))[name = string(\"" + product.name + "_" + name + "\")]");
    weights.emplace_back(&constant, name);
  }
  std::vector<std::string> blocks;
  for (uint32_t block = 0; block < count / kRowBlock; ++block) {
    const std::string at = "r" + std::to_string(block);
    for (uint32_t segment = 0; segment < product.segments.size(); ++segment) {
      const std::string x = "x" + std::to_string(segment);
      rows(at + x, product.segments[segment], kRowBlock,
           "slice_by_size(x = " + x + "_i, begin = tensor<int32, [4]>([0, 0, 0, " + std::to_string(block * kRowBlock) +
               "]), size = tensor<int32, [4]>(" + image(product.segments[segment], kRowBlock) + "))");
    }
    std::vector<std::string> outputs;
    for (const auto &[first, name] : weights) {
      if (first->segment) continue;
      std::string total;
      for (const auto &[constant, weight] : weights) {
        if (constant->firstOutput != first->firstOutput) continue;
        const std::string product1 = at + weight + "p";
        rows(product1, constant->outputs, kRowBlock,
             "conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32(1), pad = tensor<int32, [4]>([0, 0, 0, 0]), "
             "pad_type = string(\"valid\"), strides = tensor<int32, [2]>([1, 1]), weight = " + weight + ", x = " + at +
                 "x" + std::to_string(constant->segment) + ")");
        if (total.empty()) {
          total = product1;
          continue;
        }
        rows(product1 + "s", constant->outputs, kRowBlock, "add(x = " + total + ", y = " + product1 + ")");
        total = product1 + "s";
      }
      outputs.push_back(total);
    }
    if (outputs.size() > 1) rows(at + "y", product.outputs, kRowBlock, joined(outputs, 1));
    blocks.push_back(outputs.size() > 1 ? at + "y" : outputs.front());
  }
  rows("yi", product.outputs, count, blocks.size() > 1 ? joined(blocks, 3) : "identity(x = " + blocks.front() + ")");
  const std::string size = "[1, 1, " + std::to_string(product.outputs) + ", " + std::to_string(count) + "]";
  line("tensor<fp16, " + size + "> yt = reshape(x = yi, shape = tensor<int32, [4]>(" + size + "))");
  line(output.bufferType(product.outputs, count) +
       " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = "
       "tensor<int64, [4]>(" + output.strides(product.outputs) + "))");
  return "    func " + functionFor(index, count) + "<ios18>(" + parameters + ") {\n" + body + "    } -> (y);\n";
}

std::string Source::text() const {
  std::string text = "program(1.3)\n{\n";
  for (uint32_t index = 0; index < products_.size(); ++index)
    for (const uint32_t rows : rows_) text += function(index, rows);
  return text + "}\n";
}

} // namespace splash::ops::ane_products
