#include "model/SafetensorsCheckpoint.hpp"
#include "Checked.hpp"
#include "model/WeightStore.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>

namespace splash::model {
namespace {

uint64_t number(id value) {
  if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
    throw WeightStoreError("safetensors metadata requires an integer");
  const double real = [value doubleValue];
  // The checks run on the value as a double, which holds every integer
  // exactly only up to 2^53 - 1; larger values, far beyond any tensor shape
  // or file offset, are rejected rather than checked inexactly.
  if (!std::isfinite(real) || real < 0 || real > 9007199254740991.0 || std::floor(real) != real)
    throw WeightStoreError("invalid safetensors integer");
  return [value unsignedLongLongValue];
}

uint32_t elementBytes(const std::string &type) {
  if (type == "BF16" || type == "F16" || type == "I16" || type == "U16") return 2;
  if (type == "F32" || type == "I32" || type == "U32") return 4;
  if (type == "F64" || type == "I64" || type == "U64") return 8;
  if (type == "BOOL" || type == "I8" || type == "U8" || type == "F8_E4M3") return 1;
  throw WeightStoreError("unsupported safetensors dtype: " + type);
}

using TensorIndex = std::map<std::string, SourceTensor, std::less<>>;

// A shard's tensor record: its dtype, shape and bytes [begin, end) of the
// file's dataBytes of tensor data.
SourceTensor tensorRecord(NSDictionary *record, const WeightSource &file, uint64_t dataBytes) {
  if (![record isKindOfClass:[NSDictionary class]] || ![record[@"dtype"] isKindOfClass:[NSString class]] ||
      ![record[@"shape"] isKindOfClass:[NSArray class]] || ![record[@"data_offsets"] isKindOfClass:[NSArray class]] ||
      [record[@"data_offsets"] count] != 2)
    throw WeightStoreError("invalid safetensors record");
  if ([record[@"shape"] count] > 8) throw WeightStoreError("source tensor metadata exceeds bounds");
  SourceTensor tensor;
  tensor.file = &file;
  tensor.dtype = [record[@"dtype"] UTF8String];
  tensor.bytes = elementBytes(tensor.dtype);
  for (id dimension in record[@"shape"]) {
    tensor.shape.push_back(number(dimension));
    tensor.bytes = checkedMultiply<WeightStoreError>(tensor.bytes, tensor.shape.back(), "source tensor size");
  }
  const uint64_t begin = number(record[@"data_offsets"][0]);
  const uint64_t end = number(record[@"data_offsets"][1]);
  if (end < begin || end - begin != tensor.bytes || end > dataBytes)
    throw WeightStoreError("safetensors data range is invalid");
  tensor.offset = begin;
  return tensor;
}

// The bound on one shard's header, the safetensors format's own
// (MAX_HEADER_SIZE), on all of a checkpoint's and on its tensors: one that
// stores each routed expert's tensors of its own, as Model Optimizer's do,
// names 124K tensors in 21 MB of headers.
constexpr uint64_t kMaxHeaderBytes = 100'000'000, kMaxMetadataBytes = uint64_t{256} << 20;
constexpr size_t kMaxTensors = size_t{1} << 20;

// Adds the tensors of a shard's header to tensors, whose count and the
// checkpoint's metadataBytes are bounded, and sets where its data starts.
void indexShard(WeightSource &file, TensorIndex &tensors, uint64_t &metadataBytes,
                 std::string_view prefix = {}) {
  if (file.bytes() < 8) throw WeightStoreError("truncated safetensors file");
  uint64_t headerBytes = 0;
  readWeightBytes(file.descriptor(), 0, {reinterpret_cast<uint8_t *>(&headerBytes), 8});
  if (!headerBytes || headerBytes > kMaxHeaderBytes || headerBytes > file.bytes() - 8 ||
      (metadataBytes += headerBytes) > kMaxMetadataBytes)
    throw WeightStoreError("safetensors header exceeds metadata or file bounds");
  file.setDataOffset(8 + headerBytes);
  NSMutableData *header = [NSMutableData dataWithLength:headerBytes];
  readWeightBytes(file.descriptor(), 8, {static_cast<uint8_t *>(header.mutableBytes), static_cast<size_t>(headerBytes)});
  NSDictionary *index = [NSJSONSerialization JSONObjectWithData:header options:0 error:nil];
  if (![index isKindOfClass:[NSDictionary class]]) throw WeightStoreError("invalid safetensors JSON object");
  if (!prefix.empty()) {
    NSDictionary *metadata = index[@"__metadata__"];
    if (![metadata isKindOfClass:[NSDictionary class]] || ![metadata[@"format"] isEqual:@"mlx-serve-ngram"])
      throw WeightStoreError("ngram_table.bin must be an mlx-serve-ngram safetensors table");
  }
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (id key in index) {
    if (![key isKindOfClass:[NSString class]] || [key lengthOfBytesUsingEncoding:NSUTF8StringEncoding] > 1024)
      throw WeightStoreError("invalid tensor name");
    if ([key isEqualToString:@"__metadata__"]) continue;
    if (tensors.size() == kMaxTensors) throw WeightStoreError("source tensor metadata exceeds bounds");
    SourceTensor tensor = tensorRecord(index[key], file, file.bytes() - file.dataOffset());
    if (tensor.bytes) ranges.emplace_back(tensor.offset, tensor.offset + tensor.bytes);
    const std::string name = std::string(prefix) + [key UTF8String];
    if (!tensors.emplace(name, std::move(tensor)).second)
      throw WeightStoreError("duplicate source tensor: " + name);
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].first < ranges[i - 1].second) throw WeightStoreError("overlapping source tensors");
}

// The .safetensors shards of directory, in name order. A directory that is
// absent or holds none is a part of the model that is not installed, which
// the weight error names by its path.
std::vector<std::filesystem::path> shardPaths(const std::filesystem::path &directory) {
  const std::string missing = "no safetensors weights in " + directory.string();
  std::error_code unreadable;
  std::filesystem::directory_iterator entries(directory, unreadable);
  if (unreadable) throw WeightStoreError(missing + ": " + unreadable.message());
  std::vector<std::filesystem::path> paths;
  for (const auto &entry : entries)
    if (entry.path().extension() == ".safetensors") {
      if (paths.size() == 1024) throw WeightStoreError("too many source shards");
      paths.push_back(entry.path());
    }
  if (paths.empty()) throw WeightStoreError(missing);
  std::sort(paths.begin(), paths.end());
  return paths;
}

} // namespace

struct SafetensorsCheckpoint::Impl {
  std::vector<std::unique_ptr<WeightSource>> files;
  TensorIndex tensors;
};

SafetensorsCheckpoint::SafetensorsCheckpoint(const std::filesystem::path &directory)
    : impl_(std::make_unique<Impl>()) {
  @autoreleasepool {
    uint64_t metadataBytes = 0;
    for (const auto &path : shardPaths(directory)) {
      @autoreleasepool {
        auto file = std::make_unique<WeightSource>(path);
        indexShard(*file, impl_->tensors, metadataBytes);
        impl_->files.push_back(std::move(file));
      }
    }
    // mlx-serve's sidecar uses the safetensors wire format, with the short
    // tensor names weight, scales and biases (or just a BF16 weight).
    if (std::filesystem::exists(directory / "ngram_table.bin")) {
      auto table = std::make_unique<WeightSource>(directory / "ngram_table.bin");
      indexShard(*table, impl_->tensors, metadataBytes, "ngram_table.");
      impl_->files.push_back(std::move(table));
    }
  }
}
SafetensorsCheckpoint::~SafetensorsCheckpoint() = default;

const SourceTensor *SafetensorsCheckpoint::find(std::string_view name) const noexcept {
  const auto found = impl_->tensors.find(name);
  return found == impl_->tensors.end() ? nullptr : &found->second;
}
const SourceTensor &SafetensorsCheckpoint::require(std::string_view name) const {
  const SourceTensor *tensor = find(name);
  if (!tensor) throw WeightStoreError("missing source tensor: " + std::string(name));
  return *tensor;
}
std::vector<std::string> SafetensorsCheckpoint::names(std::string_view prefix) const {
  std::vector<std::string> result;
  for (auto it = impl_->tensors.lower_bound(prefix); it != impl_->tensors.end() && it->first.starts_with(prefix); ++it)
    result.push_back(it->first);
  return result;
}
void SafetensorsCheckpoint::checkUnchanged() const { for (const auto &source : impl_->files) source->checkUnchanged(); }

} // namespace splash::model
