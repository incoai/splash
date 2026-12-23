#include "model/SafetensorsCheckpoint.hpp"
#include "Checked.hpp"
#include "model/WeightStore.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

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

using TensorIndex = SafetensorsCheckpoint::Tensors;

constexpr std::pair<std::string_view, TrellisCode> kOqhFormats[] = {
    {"t2", TrellisT2}, {"t2p5", TrellisT2p5}, {"t3", TrellisT3}, {"t3p5", TrellisT3p5},
    {"t4", TrellisT4}, {"t5", TrellisT5}, {"t6", TrellisT6},
};

OqhProjection projection(const SafetensorsCheckpoint &checkpoint, const std::string &name, TrellisCode code) {
  if (!trellis_words(code)) throw WeightStoreError("invalid oQh code for " + name);
  const auto &words = checkpoint.require(name + ".tq_words");
  const auto &scales = checkpoint.require(name + ".tq_rscale");
  const auto &input = checkpoint.require(name + ".tq_isign");
  const auto &output = checkpoint.require(name + ".tq_osign");
  const bool routed = name.find(".mlp.switch_mlp.") != std::string::npos;
  const bool sharedInput = routed && name.ends_with(".gate_up_proj");
  const auto invalid = [&] { return WeightStoreError("inconsistent oQh tensor type or shape: " + name); };
  if (words.dtype != "U32" || scales.dtype != "F32" || input.dtype != "U32" || output.dtype != "U32" ||
      words.shape.size() != (routed ? 3u : 2u) || input.shape.size() != (routed && !sharedInput ? 3u : 2u))
    throw invalid();
  const uint64_t experts = routed ? words.shape[0] : 1;
  const uint64_t rows = words.shape[words.shape.size() - 2];
  const uint64_t blocks = input.shape[input.shape.size() - 2], signs = input.shape.back();
  if (!experts || experts > UINT32_MAX || !rows || rows > UINT32_MAX || rows % TRELLIS_OUTPUT_BLOCK ||
      !std::has_single_bit(signs) || signs > TRELLIS_ROTATION_MAX / 32 || !blocks ||
      blocks > UINT32_MAX / (32 * signs))
    throw invalid();
  const uint32_t rotation = static_cast<uint32_t>(32 * signs);
  const uint32_t columns = static_cast<uint32_t>(blocks * rotation);
  const auto matches = [&](const SourceTensor &tensor, std::vector<uint64_t> shape) {
    if (routed) shape.insert(shape.begin(), experts);
    return tensor.shape == shape;
  };
  // The input signs of gate/up are shared across the routed experts.
  // Their output signs and scales, and both sides of down, are per expert.
  if ((routed && !sharedInput && input.shape[0] != experts) ||
      rotation != std::min(TRELLIS_ROTATION_MAX, columns & -columns) || !matches(scales, {rows}) ||
      !matches(output, {rows / TRELLIS_OUTPUT_BLOCK, TRELLIS_OUTPUT_BLOCK / 32}) ||
      words.shape.back() * 256 != uint64_t{columns} * code)
    throw invalid();
  return {code, static_cast<uint32_t>(rows), columns, static_cast<uint32_t>(experts), rotation, TRELLIS_OUTPUT_BLOCK,
          &words, &scales, &input, &output};
}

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
  if (tensor.dtype.size() != [record[@"dtype"] lengthOfBytesUsingEncoding:NSUTF8StringEncoding])
    throw WeightStoreError("invalid safetensors record");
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
// checkpoint's metadataBytes are bounded, and sets where its data starts. Of
// a header alone, its tensors' data lies past it.
void indexShard(WeightSource &file, TensorIndex &tensors, uint64_t &metadataBytes, SourceContents contents) {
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
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (id key in index) {
    if (![key isKindOfClass:[NSString class]]) throw WeightStoreError("invalid tensor name");
    const size_t nameBytes = [key lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
    if (nameBytes > 1024) throw WeightStoreError("invalid tensor name");
    const std::string name = [key UTF8String];
    if (name.size() != nameBytes) throw WeightStoreError("invalid tensor name");
    if ([key isEqualToString:@"__metadata__"]) continue;
    if (tensors.size() == kMaxTensors) throw WeightStoreError("source tensor metadata exceeds bounds");
    SourceTensor tensor = tensorRecord(index[key], file,
                                       contents == SourceContents::Headers ? std::numeric_limits<uint64_t>::max()
                                                                           : file.bytes() - file.dataOffset());
    if (tensor.bytes) ranges.emplace_back(tensor.offset, tensor.offset + tensor.bytes);
    if (!tensors.emplace(name, std::move(tensor)).second)
      throw WeightStoreError("duplicate source tensor: " + name);
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].first < ranges[i - 1].second) throw WeightStoreError("overlapping source tensors");
}

// The .safetensors shards of directory, in name order; of a file, itself. A
// directory that is absent or holds none is a part of the model that is not
// installed, which the weight error names by its path.
std::vector<std::filesystem::path> shardPaths(const std::filesystem::path &directory) {
  const std::string missing = "no safetensors weights in " + directory.string();
  std::error_code unreadable;
  if (std::filesystem::is_regular_file(directory, unreadable)) return {directory};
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

TrellisCode oqhCode(std::string_view name) {
  for (const auto &[key, code] : kOqhFormats)
    if (key == name) return code;
  throw std::invalid_argument("unsupported oQh trellis code: " + std::string(name));
}

struct SafetensorsCheckpoint::Impl {
  std::vector<std::shared_ptr<const WeightSource>> files;
  TensorIndex tensors;
  std::map<std::string, OqhProjection, std::less<>> projections;
  SourceContents contents = SourceContents::Files;
  std::shared_ptr<const SafetensorsCheckpoint> under;  // whose files hold some of the tensors
  Decode decode;
};

SafetensorsCheckpoint::SafetensorsCheckpoint(const std::filesystem::path &directory, SourceContents contents,
                                             const OqhManifest *manifest)
    : impl_(std::make_unique<Impl>()) {
  impl_->contents = contents;
  @autoreleasepool {
    uint64_t metadataBytes = 0;
    for (const auto &path : shardPaths(directory)) {
      @autoreleasepool {
        auto file = std::make_unique<WeightSource>(path);
        indexShard(*file, impl_->tensors, metadataBytes, contents);
        impl_->files.push_back(std::move(file));
      }
    }
  }
  if (!manifest) return;
  // A projection must have one source. Reject a second spelling that
  // would otherwise be silently ignored by the image planner.
  const auto rejectAlias = [&](const std::string &prefix) {
    auto alias = impl_->tensors.lower_bound(prefix);
    if (alias != impl_->tensors.end() && alias->first.starts_with(prefix))
      throw WeightStoreError("ambiguous oQh source: " + alias->first);
  };
  if (!manifest->empty()) {
    const bool mlx = manifest->begin()->first.starts_with("language_model.model.");
    rejectAlias(mlx ? "model.layers." : "language_model.model.layers.");
    rejectAlias(mlx ? "model.embed_tokens." : "language_model.model.embed_tokens.");
    rejectAlias("model.language_model.");
  }
  for (const auto &[name, code] : *manifest) {
    // MLX tensor scales can use a _weight_ suffix outside the module's
    // dot namespace. Applying one again would change the trellis product.
    rejectAlias(name + "_weight_");
    if (name.ends_with(".gate_up_proj")) {
      const auto parent = name.substr(0, name.rfind('.') + 1);
      for (const auto *split : {"gate_proj", "up_proj"}) {
        rejectAlias(parent + split + ".");
        rejectAlias(parent + split + "_weight_");
      }
    }
    if (const auto pos = name.find(".mlp.switch_mlp."); pos != name.npos)
      rejectAlias(name.substr(0, pos) + ".mlp.experts.");
    impl_->projections.emplace(name, projection(*this, name, code));
  }
  // A target must account for every trellis tensor, including a shard
  // omitted from a stale config, and never shadow an ordinary weight.
  for (const auto &[key, tensor] : impl_->tensors) {
    const std::string_view path(key);
    const auto dot = path.rfind('.');
    if (dot == path.npos) continue;
    const auto suffix = path.substr(dot);
    if (suffix.starts_with(".oqh_")) throw WeightStoreError("unsupported oQh v1 tensor: " + key);
    if (const auto *part = oqh(path.substr(0, dot))) {
      if (&tensor != part->words && &tensor != part->inputSigns && &tensor != part->outputSigns &&
          &tensor != part->rowScales)
        throw WeightStoreError("unexpected tensor in oQh projection: " + key);
    } else if (suffix.starts_with(".tq_")) {
      throw WeightStoreError("undeclared oQh tensor: " + key);
    }
  }
}
SafetensorsCheckpoint::SafetensorsCheckpoint(const std::string &name, std::span<const Tensor> tensors, Read read,
                                             std::shared_ptr<const SafetensorsCheckpoint> under)
    : impl_(std::make_unique<Impl>()) {
  std::vector<uint64_t> starts;
  uint64_t end = 0;
  std::vector<SourceTensor> sources;
  for (const Tensor &tensor : tensors) {
    uint64_t bytes = elementBytes(tensor.dtype);
    for (const uint64_t side : tensor.shape) bytes = checkedMultiply<WeightStoreError>(bytes, side, "source tensor size");
    starts.push_back(end);
    sources.push_back({.dtype = tensor.dtype, .shape = tensor.shape, .offset = end, .bytes = bytes});
    end = checkedAdd<WeightStoreError>(end, bytes, "source tensor size");
  }
  impl_->files.push_back(std::make_unique<WeightSource>(
      name, end, [starts, read = std::move(read)](uint64_t offset, std::span<uint8_t> bytes) {
        // Whoever reads them reads one tensor at a time. The last that begins there has bytes.
        const auto tensor = static_cast<size_t>(std::ranges::upper_bound(starts, offset) - starts.begin()) - 1;
        read(tensor, offset - starts[tensor], bytes);
      }));
  for (size_t index = 0; index < tensors.size(); ++index) {
    sources[index].file = impl_->files.front().get();
    if (!impl_->tensors.emplace(tensors[index].name, std::move(sources[index])).second)
      throw WeightStoreError("duplicate source tensor: " + tensors[index].name);
  }
  if (under) {
    impl_->tensors.insert(under->impl_->tensors.begin(), under->impl_->tensors.end());
    impl_->decode = under->impl_->decode;
  }
  impl_->under = std::move(under);
}
SafetensorsCheckpoint::SafetensorsCheckpoint(Tensors tensors, std::vector<std::shared_ptr<const WeightSource>> files,
                                             Decode decode, std::shared_ptr<const SafetensorsCheckpoint> under)
    : impl_(std::make_unique<Impl>()) {
  impl_->tensors = std::move(tensors);
  impl_->files = std::move(files);
  impl_->decode = std::move(decode);
  impl_->under = std::move(under);
}
SafetensorsCheckpoint::~SafetensorsCheckpoint() = default;

bool SafetensorsCheckpoint::holdsValues() const noexcept { return impl_->contents == SourceContents::Files; }

const SafetensorsCheckpoint::Decode &SafetensorsCheckpoint::decode() const noexcept { return impl_->decode; }
const SourceTensor *SafetensorsCheckpoint::find(std::string_view name) const noexcept {
  const auto found = impl_->tensors.find(name);
  return found == impl_->tensors.end() ? nullptr : &found->second;
}
const SourceTensor &SafetensorsCheckpoint::require(std::string_view name) const {
  const SourceTensor *tensor = find(name);
  if (!tensor) throw WeightStoreError("missing source tensor: " + std::string(name));
  return *tensor;
}
const OqhProjection *SafetensorsCheckpoint::oqh(std::string_view module) const noexcept {
  const auto found = impl_->projections.find(module);
  return found == impl_->projections.end() ? nullptr : &found->second;
}
std::vector<std::string> SafetensorsCheckpoint::names(std::string_view prefix) const {
  std::vector<std::string> result;
  for (auto it = impl_->tensors.lower_bound(prefix); it != impl_->tensors.end() && it->first.starts_with(prefix); ++it)
    result.push_back(it->first);
  return result;
}
void SafetensorsCheckpoint::checkUnchanged() const {
  for (const auto &source : impl_->files) source->checkUnchanged();
  if (impl_->under) impl_->under->checkUnchanged();
}
uint64_t SafetensorsCheckpoint::bytes() const noexcept {
  uint64_t bytes = impl_->under ? impl_->under->bytes() : 0;
  for (const auto &source : impl_->files)
    if (source->descriptor() >= 0) bytes += source->bytes();
  return bytes;
}
void SafetensorsCheckpoint::setReads(WeightReads reads) const {
  for (const auto &source : impl_->files) source->setReads(reads);
  if (impl_->under) impl_->under->setReads(reads);
}

} // namespace splash::model
