#include "model/GgufFile.hpp"

#include "Checked.hpp"
#include "metal/abi/Gguf.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <thread>

namespace splash::model {
namespace {

enum ValueType : uint32_t {
  kUint8 = 0, kInt8 = 1, kUint16 = 2, kInt16 = 3, kUint32 = 4, kInt32 = 5,
  kFloat32 = 6, kBool = 7, kString = 8, kArray = 9, kUint64 = 10, kInt64 = 11,
  kFloat64 = 12,
};

constexpr uint64_t kMaxRetainedStringBytes = uint64_t{8} << 20;

struct HeaderScratch {
  std::unique_ptr<uint8_t[]> &data;
  size_t &capacity;

  uint8_t *ensure(size_t bytes) {
    if (bytes > capacity) {
      data = std::make_unique_for_overwrite<uint8_t[]>(bytes);
      capacity = bytes;
    }
    return data.get();
  }
};

[[nodiscard]] inline uint64_t hashStringView(std::string_view sv) noexcept {
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(sv.size()) * 0xbf58476d1ce4e5b9ULL);
  const char *p = sv.data();
  size_t n = sv.size();
  while (n >= 8) {
    uint64_t w = 0;
    std::memcpy(&w, p, 8);
    h ^= w * 0xbf58476d1ce4e5b9ULL;
    h = ((h << 31) | (h >> 33)) * 0x94d049bb133111ebULL;
    p += 8;
    n -= 8;
  }
  if (n > 0) {
    uint64_t tail = 0;
    std::memcpy(&tail, p, n);
    h ^= tail * 0xbf58476d1ce4e5b9ULL;
    h = ((h << 27) | (h >> 37)) * 0x94d049bb133111ebULL;
  }
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  return h;
}

// The slots of an open-addressing table of `entries`: a power of two, at least 16, that leaves it at most half full.
// A slot names its entry in 32 bits, so a count beyond them is refused, before twice it could overflow.
[[nodiscard]] size_t tableSlots(size_t entries) {
  if (entries > std::numeric_limits<uint32_t>::max()) throw GgufError("implausible GGUF header counts");
  return static_cast<size_t>(std::bit_ceil(std::max<uint64_t>(uint64_t{entries} * 2, 16)));
}

class SeenKeySet {
public:
  explicit SeenKeySet(size_t expectedKeys) {
    if (expectedKeys == 0) return;
    grow(expectedKeys);
  }

  [[nodiscard]] bool insert(std::string_view key) {
    if ((keys_.size() + 1) * 2 > table_.size()) grow(keys_.size() + 1);
    const uint64_t h = hashStringView(key);
    size_t pos = static_cast<size_t>(h) & mask_;
    for (;;) {
      Slot &slot = table_[pos];
      if (slot.index == kEmpty) {
        slot.hash = h;
        slot.index = static_cast<uint32_t>(keys_.size());
        keys_.emplace_back(key);
        return true;
      }
      if (slot.hash == h && keys_[slot.index] == key) return false;
      pos = (pos + 1) & mask_;
    }
  }

private:
  void grow(size_t wantEntries) {
    const size_t cap = tableSlots(wantEntries);
    if (cap <= table_.size()) return;
    keys_.reserve(wantEntries);
    std::vector<Slot> grown(cap, Slot{});
    const size_t newMask = cap - 1;
    for (const Slot &s : table_) {
      if (s.index == kEmpty) continue;
      size_t pos = static_cast<size_t>(s.hash) & newMask;
      while (grown[pos].index != kEmpty) pos = (pos + 1) & newMask;
      grown[pos] = s;
    }
    table_ = std::move(grown);
    mask_ = newMask;
  }
  static constexpr uint32_t kEmpty = std::numeric_limits<uint32_t>::max();
  struct Slot {
    uint64_t hash = 0;
    uint32_t index = kEmpty;
  };
  std::vector<std::string> keys_;
  std::vector<Slot> table_;
  size_t mask_ = 0;
};

class Reader {
public:
  Reader(const WeightSource &source, HeaderScratch &scratch, size_t initialChunkBytes)
      : source_(source), scratch_(scratch), fileBytes_(source.bytes()), chunkBytes_(initialChunkBytes) {}

  void requireRemaining(uint64_t count) const {
    if (count > fileBytes_ - position_) throw GgufError("GGUF header is truncated");
  }
  [[nodiscard]] uint64_t remaining() const noexcept { return fileBytes_ - position_; }

  void bytes(void *destination, uint64_t count) {
    requireRemaining(count);
    auto *to = static_cast<uint8_t *>(destination);
    while (count) {
      if (position_ < bufferStart_ || position_ >= bufferStart_ + buffered_) fill();
      const uint64_t at = position_ - bufferStart_;
      const uint64_t part = std::min(count, buffered_ - at);
      std::memcpy(to, buffer_ + at, static_cast<size_t>(part));
      to += part;
      count -= part;
      position_ += part;
    }
  }

  void skip(uint64_t count) {
    requireRemaining(count);
    position_ += count;
  }

  template <class T> T scalar() {
    T value{};
    if (position_ >= bufferStart_ && buffered_ >= sizeof(T) && position_ - bufferStart_ <= buffered_ - sizeof(T))
        [[likely]] {
      std::memcpy(&value, buffer_ + (position_ - bufferStart_), sizeof(T));
      position_ += sizeof(T);
      return value;
    }
    bytes(&value, sizeof value);
    return value;
  }

  std::string string() {
    const uint64_t length = scalar<uint64_t>();
    if (length > kMaxRetainedStringBytes || retainedStrings_ > kMaxRetainedStringBytes - length)
      throw GgufError("GGUF string metadata exceeds bounds");
    requireRemaining(length);
    retainedStrings_ += length;
    if (length == 0) return {};
    if (position_ >= bufferStart_ && buffered_ >= length && position_ - bufferStart_ <= buffered_ - length) [[likely]] {
      std::string value(reinterpret_cast<const char *>(buffer_ + (position_ - bufferStart_)),
                        static_cast<size_t>(length));
      position_ += length;
      return value;
    }
    std::string value(static_cast<size_t>(length), '\0');
    bytes(value.data(), length);
    return value;
  }

  void skipString() { skip(scalar<uint64_t>()); }

  void skipStringArray(uint64_t count) {
    if (count > remaining() / sizeof(uint64_t)) throw GgufError("GGUF header is truncated");
    while (count > 0) {
      if (position_ < bufferStart_ || position_ >= bufferStart_ + buffered_) fill();
      const uint8_t *base = buffer_;
      uint64_t at = position_ - bufferStart_;
      const uint64_t avail = buffered_;
      bool refilledOut = false;
      while (count > 0 && at + sizeof(uint64_t) <= avail) {
        uint64_t len = 0;
        std::memcpy(&len, base + at, sizeof(len));
        at += sizeof(uint64_t);
        const uint64_t remBuf = avail - at;
        if (len <= remBuf) [[likely]] {
          at += len;
          --count;
          continue;
        }
        const uint64_t absAt = bufferStart_ + at;
        if (len > fileBytes_ - absAt) throw GgufError("GGUF header is truncated");
        position_ = absAt + len;
        --count;
        refilledOut = true;
        break;
      }
      if (!refilledOut) {
        position_ = bufferStart_ + at;
        if (count > 0) {
          skip(scalar<uint64_t>());
          --count;
        }
      }
    }
  }

  [[nodiscard]] uint64_t position() const noexcept { return position_; }

private:
  void fill() {
    const uint64_t rem = fileBytes_ - position_;
    if (rem == 0) throw GgufError("GGUF header is truncated");
    const size_t want = static_cast<size_t>(std::min<uint64_t>(chunkBytes_, rem));
    buffer_ = scratch_.ensure(want);
    bufferStart_ = position_;
    buffered_ = want;
    readWeightBytes(source_.descriptor(), bufferStart_, {buffer_, want});
    if (chunkBytes_ < detail::kHeaderWidestChunkBytes) {
      chunkBytes_ = std::min<size_t>(chunkBytes_ * 4, detail::kHeaderWidestChunkBytes);
    }
  }

  const WeightSource &source_;
  HeaderScratch &scratch_;
  const uint64_t fileBytes_;
  uint8_t *buffer_ = nullptr;
  size_t chunkBytes_;
  uint64_t bufferStart_ = 0, buffered_ = 0;
  uint64_t position_ = 0;
  uint64_t retainedStrings_ = 0;
};

uint64_t scalarBytes(uint32_t type) {
  switch (type) {
  case kUint8: case kInt8: case kBool: return 1;
  case kUint16: case kInt16: return 2;
  case kUint32: case kInt32: case kFloat32: return 4;
  case kUint64: case kInt64: case kFloat64: return 8;
  default: throw GgufError("unknown GGUF value type " + std::to_string(type));
  }
}

// Enough for the vision metadata, which has an entry per block or channel; tokenizer arrays are far longer.
constexpr uint64_t kMaximumKeptArray = 1024;
// Rotation arrays are kept whole: a tensor name per rotated tensor and a sign per input of each width.
constexpr std::string_view kRotationPrefix = "prism.hadamard.";
constexpr uint64_t kMaximumRotationArray = uint64_t{1} << 20;

template <class T> void readScalarsAsDouble(Reader &reader, uint64_t count, std::vector<double> &out) {
  out.reserve(static_cast<size_t>(count));
  for (uint64_t i = 0; i < count; ++i) out.push_back(static_cast<double>(reader.scalar<T>()));
}

void readNumericArray(Reader &reader, uint32_t element, uint64_t count, std::vector<double> &out) {
  const uint64_t totalBytes = checkedMultiply<GgufError>(count, scalarBytes(element), "GGUF size");
  reader.requireRemaining(totalBytes);
  switch (element) {
  case kUint8: readScalarsAsDouble<uint8_t>(reader, count, out); break;
  case kInt8: readScalarsAsDouble<int8_t>(reader, count, out); break;
  case kBool:
    out.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) out.push_back(reader.scalar<uint8_t>() != 0 ? 1.0 : 0.0);
    break;
  case kUint16: readScalarsAsDouble<uint16_t>(reader, count, out); break;
  case kInt16: readScalarsAsDouble<int16_t>(reader, count, out); break;
  case kUint32: readScalarsAsDouble<uint32_t>(reader, count, out); break;
  case kInt32: readScalarsAsDouble<int32_t>(reader, count, out); break;
  case kFloat32: readScalarsAsDouble<float>(reader, count, out); break;
  case kUint64: readScalarsAsDouble<uint64_t>(reader, count, out); break;
  case kInt64: readScalarsAsDouble<int64_t>(reader, count, out); break;
  case kFloat64: readScalarsAsDouble<double>(reader, count, out); break;
  default: throw GgufError("unknown GGUF value type " + std::to_string(element));
  }
}

void skipValue(Reader &reader, uint32_t type, unsigned depth);

void skipArray(Reader &reader, uint32_t element, uint64_t count, unsigned depth) {
  if (element == kString) {
    if (count > 0 && depth >= 16) throw GgufError("GGUF metadata nesting is too deep");
    reader.skipStringArray(count);
  } else if (element == kArray) {
    if (count > 0 && depth >= 16) throw GgufError("GGUF metadata nesting is too deep");
    if (count > reader.remaining() / (sizeof(uint32_t) + sizeof(uint64_t)))
      throw GgufError("GGUF header is truncated");
    for (uint64_t i = 0; i < count; ++i) skipValue(reader, element, depth + 1);
  } else {
    reader.skip(checkedMultiply<GgufError>(count, scalarBytes(element), "GGUF size"));
  }
}

void skipValue(Reader &reader, uint32_t type, unsigned depth) {
  if (depth > 16) throw GgufError("GGUF metadata nesting is too deep");
  if (type == kString) {
    reader.skipString();
  } else if (type == kArray) {
    const uint32_t element = reader.scalar<uint32_t>();
    skipArray(reader, element, reader.scalar<uint64_t>(), depth);
  } else {
    reader.skip(scalarBytes(type));
  }
}

[[nodiscard]] GgufTensor readTensorHeader(Reader &reader, uint32_t file, uint64_t alignment) {
  GgufTensor tensor;
  tensor.file = file;
  tensor.name = reader.string();
  const uint32_t dimensions = reader.scalar<uint32_t>();
  if (dimensions == 0 || dimensions > 4) throw GgufError("invalid tensor rank for " + tensor.name);
  tensor.dims.reserve(dimensions);
  for (uint32_t d = 0; d < dimensions; ++d) {
    const uint64_t dim = reader.scalar<uint64_t>();
    if (!dim) throw GgufError("zero tensor dimension for " + tensor.name);
    tensor.dims.push_back(dim);
  }
  (void)tensor.elements(); // Reject overflowing shapes even when quantized bytes would fit.
  tensor.type = reader.scalar<uint32_t>();
  tensor.offset = reader.scalar<uint64_t>();
  if (tensor.offset % alignment) throw GgufError("tensor data is misaligned: " + tensor.name);
  const GgmlTypeTraits *traits = ggmlTypeTraits(tensor.type);
  if (!traits) throw GgufError("unknown ggml type " + std::to_string(tensor.type) + " for " + tensor.name);
  if (tensor.columns() % traits->blockElements)
    throw GgufError("tensor row is not block aligned: " + tensor.name);
  tensor.bytes = checkedMultiply<GgufError>(
      checkedMultiply<GgufError>(tensor.rows(), tensor.columns() / traits->blockElements, "GGUF size"),
      traits->blockBytes, "GGUF size");
  return tensor;
}

struct SplitPartResult {
  std::vector<GgufTensor> tensors;
  uint64_t dataOffset = 0;
  bool hasDataOffset = false;
  std::exception_ptr error;
};

void parseSplitTailPart(const WeightSource &source, uint32_t file, uint64_t alignment, SourceContents contents,
                        HeaderScratch &scratch, SplitPartResult &out) {
  try {
    Reader reader(source, scratch, detail::kHeaderSplitChunkBytes);
    char magic[4];
    reader.bytes(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) throw GgufError("not a GGUF file");
    const uint32_t version = reader.scalar<uint32_t>();
    if (version != 3) throw GgufError("unsupported GGUF version " + std::to_string(version));
    const uint64_t tensorCount = reader.scalar<uint64_t>();
    const uint64_t keyCount = reader.scalar<uint64_t>();
    if (tensorCount > 16384 || keyCount > 16384) throw GgufError("implausible GGUF header counts");
    SeenKeySet keys(static_cast<size_t>(std::min<uint64_t>(keyCount, reader.remaining() / 12)));
    for (uint64_t i = 0; i < keyCount; ++i) {
      const std::string key = reader.string();
      if (!keys.insert(key)) throw GgufError("duplicate GGUF metadata key: " + key);
      const uint32_t type = reader.scalar<uint32_t>();
      if (key == "split.no") {
        if (type != kUint16 && type != kUint32) throw GgufError("invalid split.no");
        const uint64_t number = type == kUint16 ? reader.scalar<uint16_t>() : reader.scalar<uint32_t>();
        if (number != file) throw GgufError("GGUF split file is out of order");
      } else {
        skipValue(reader, type, 0);
      }
    }
    out.tensors.reserve(static_cast<size_t>(std::min<uint64_t>(tensorCount, reader.remaining() / 32)));
    for (uint64_t i = 0; i < tensorCount; ++i) out.tensors.push_back(readTensorHeader(reader, file, alignment));
    if (contents == SourceContents::Headers) return;
    const uint64_t headerEnd = reader.position();
    const uint64_t padding = out.tensors.empty() && headerEnd == source.bytes()
                                 ? 0
                                 : (alignment - headerEnd % alignment) % alignment;
    if (padding > source.bytes() - headerEnd) throw GgufError("GGUF data section is truncated");
    out.dataOffset = headerEnd + padding;
    out.hasDataOffset = true;
    const uint64_t dataBytes = source.bytes() - out.dataOffset;
    for (const GgufTensor &tensor : out.tensors) {
      if (tensor.offset > dataBytes || tensor.bytes > dataBytes - tensor.offset)
        throw GgufError("tensor data runs past the end of the file: " + tensor.name);
    }
  } catch (...) {
    out.error = std::current_exception();
  }
}

template <class Map> bool hasPrefixKey(const Map &values, std::string_view prefix) noexcept {
  const auto it = values.lower_bound(prefix);
  return it != values.end() && std::string_view(it->first).starts_with(prefix);
}

// The returned addresses stay valid as `sources` grows, because a deque never moves its elements.
std::vector<WeightSource *> openSources(std::deque<WeightSource> &sources,
                                        const std::vector<std::filesystem::path> &paths) {
  std::vector<WeightSource *> opened;
  opened.reserve(paths.size());
  for (const std::filesystem::path &path : paths) opened.push_back(&sources.emplace_back(path));
  return opened;
}

} // namespace

std::string ggmlTypeName(uint32_t type) {
  const GgmlTypeTraits *traits = ggmlTypeTraits(type);
  return traits ? traits->name : "type-" + std::to_string(type);
}

uint64_t GgufTensor::rows() const {
  uint64_t rows = 1;
  for (size_t i = 1; i < dims.size(); ++i) rows = checkedMultiply<GgufError>(rows, dims[i], "GGUF size");
  return rows;
}

uint64_t GgufTensor::elements() const {
  uint64_t elements = 1;
  for (uint64_t dim : dims) elements = checkedMultiply<GgufError>(elements, dim, "GGUF size");
  return elements;
}

GgufFile::GgufFile(WeightSource &source) : GgufFile(std::array<WeightSource *, 1>{&source}) {}

GgufFile::GgufFile(std::span<WeightSource *const> sources, SourceContents contents)
    : sources_(sources.begin(), sources.end()) {
  if (sources_.empty()) throw GgufError("a GGUF needs at least one file");
  for (WeightSource *source : sources_) {
    if (!source) throw GgufError("GGUF source is null");
  }
  std::unique_ptr<uint8_t[]> scratchBuf;
  size_t scratchCap = 0;
  try {
    parseFirstPart(*sources_[0], contents, scratchBuf, scratchCap);
  } catch (const GgufError &error) {
    throw GgufError(std::string(error.what()) + ": " + sources_[0]->path().string());
  }
  if (sources_.size() > 1) {
    const uint64_t alignment = metadata_.unsignedValue("general.alignment").value_or(32);
    const size_t tailCount = sources_.size() - 1;
    std::vector<SplitPartResult> results(tailCount);
    if (tailCount == 1) {
      HeaderScratch scratch{scratchBuf, scratchCap};
      parseSplitTailPart(*sources_[1], 1, alignment, contents, scratch, results[0]);
    } else {
      const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
      const size_t workerCount = std::min<size_t>(tailCount, std::min<size_t>(8, hw));
      std::atomic<size_t> nextIdx{0};
      auto runWorker = [&](std::unique_ptr<uint8_t[]> *sharedBuf, size_t *sharedCap) {
        std::unique_ptr<uint8_t[]> localBuf;
        size_t localCap = 0;
        HeaderScratch scratch{sharedBuf ? *sharedBuf : localBuf, sharedCap ? *sharedCap : localCap};
        for (;;) {
          const size_t idx = nextIdx.fetch_add(1, std::memory_order_relaxed);
          if (idx >= tailCount) break;
          parseSplitTailPart(*sources_[idx + 1], static_cast<uint32_t>(idx + 1), alignment, contents, scratch,
                             results[idx]);
        }
      };
      std::vector<std::thread> workers;
      // Joins the launched workers on every exit: a thread destroyed while it can be joined ends the process.
      struct JoinGuard final {
        std::vector<std::thread> &threads;
        ~JoinGuard() {
          for (std::thread &thread : threads) {
            if (thread.joinable()) thread.join();
          }
        }
      } joinGuard{workers};
      workers.reserve(workerCount - 1);
      try {
        for (size_t w = 1; w < workerCount; ++w) workers.emplace_back(runWorker, nullptr, nullptr);
      } catch (...) {
        // A worker that could not start: those that did take no further part, and are joined as the stack unwinds.
        nextIdx.store(tailCount, std::memory_order_relaxed);
        throw;
      }
      runWorker(&scratchBuf, &scratchCap);
      for (std::thread &worker : workers) worker.join();
    }
    size_t extraTensors = 0;
    for (const SplitPartResult &res : results) extraTensors += res.tensors.size();
    if (extraTensors > 0) {
      const size_t total = tensors_.size() + extraTensors;
      tensors_.reserve(total);
      ensureIndexCapacity(total);
    }
    for (size_t idx = 0; idx < tailCount; ++idx) {
      SplitPartResult &res = results[idx];
      for (GgufTensor &tensor : res.tensors) {
        const uint32_t tensorIdx = static_cast<uint32_t>(tensors_.size());
        if (!insertTensorIndex(tensor.name, tensorIdx))
          throw GgufError("duplicate GGUF tensor: " + tensor.name + ": " + sources_[idx + 1]->path().string());
        tensors_.push_back(std::move(tensor));
      }
      if (res.error) {
        try {
          std::rethrow_exception(res.error);
        } catch (const GgufError &error) {
          throw GgufError(std::string(error.what()) + ": " + sources_[idx + 1]->path().string());
        }
      }
      if (res.hasDataOffset) sources_[idx + 1]->setDataOffset(res.dataOffset);
    }
  }
  // One part of a split GGUF read alone is refused here instead of failing later on missing tensors.
  if (metadata_.unsignedValue("split.count").value_or(1) != sources_.size())
    throw GgufError("the GGUF's split.count does not match its " + std::to_string(sources_.size()) +
                    (sources_.size() == 1 ? " file" : " files"));
  if (metadata_.unsignedValue("split.tensors.count").value_or(tensors_.size()) != tensors_.size())
    throw GgufError("the GGUF's split files hold another number of tensors than split.tensors.count");
  rotation_ = readRotation();
}

void GgufFile::ensureIndexCapacity(size_t totalTensors) {
  if (totalTensors == 0) return;
  const size_t need = tableSlots(totalTensors);
  if (need <= indexTable_.size()) return;
  std::vector<TensorSlot> grown(need, TensorSlot{});
  const size_t newMask = need - 1;
  for (const TensorSlot &slot : indexTable_) {
    if (slot.index == kEmptySlot) continue;
    size_t pos = static_cast<size_t>(slot.hash) & newMask;
    while (grown[pos].index != kEmptySlot) pos = (pos + 1) & newMask;
    grown[pos] = slot;
  }
  indexTable_ = std::move(grown);
  indexMask_ = newMask;
}

bool GgufFile::insertTensorIndex(std::string_view name, uint32_t tensorIdx) {
  const uint64_t h = hashStringView(name);
  size_t pos = static_cast<size_t>(h) & indexMask_;
  for (;;) {
    TensorSlot &slot = indexTable_[pos];
    if (slot.index == kEmptySlot) {
      slot.hash = h;
      slot.index = tensorIdx;
      return true;
    }
    if (slot.hash == h && tensors_[slot.index].name == name) return false;
    pos = (pos + 1) & indexMask_;
  }
}

void GgufFile::parseFirstPart(WeightSource &source, SourceContents contents, std::unique_ptr<uint8_t[]> &scratchBuf,
                              size_t &scratchCap) {
  // Only the first file's metadata is kept: later split files repeat split.* alone (parseSplitTailPart).
  HeaderScratch scratch{scratchBuf, scratchCap};
  Reader reader(source, scratch, detail::kHeaderFirstChunkBytes);
  char magic[4];
  reader.bytes(magic, 4);
  if (std::memcmp(magic, "GGUF", 4) != 0) throw GgufError("not a GGUF file");
  const uint32_t version = reader.scalar<uint32_t>();
  if (version != 3) throw GgufError("unsupported GGUF version " + std::to_string(version));
  const uint64_t tensorCount = reader.scalar<uint64_t>();
  const uint64_t keyCount = reader.scalar<uint64_t>();
  if (tensorCount > 16384 || keyCount > 16384) throw GgufError("implausible GGUF header counts");
  SeenKeySet keys(static_cast<size_t>(std::min<uint64_t>(keyCount, reader.remaining() / 12)));
  for (uint64_t i = 0; i < keyCount; ++i) {
    const std::string key = reader.string();
    if (!keys.insert(key)) throw GgufError("duplicate GGUF metadata key: " + key);
    const uint32_t type = reader.scalar<uint32_t>();
    switch (type) {
    case kUint8: metadata_.unsigneds.emplace(key, reader.scalar<uint8_t>()); break;
    case kUint16: metadata_.unsigneds.emplace(key, reader.scalar<uint16_t>()); break;
    case kUint32: metadata_.unsigneds.emplace(key, reader.scalar<uint32_t>()); break;
    case kUint64: metadata_.unsigneds.emplace(key, reader.scalar<uint64_t>()); break;
    case kInt8: metadata_.unsigneds.emplace(key, static_cast<uint64_t>(reader.scalar<int8_t>())); break;
    case kInt16: metadata_.unsigneds.emplace(key, static_cast<uint64_t>(reader.scalar<int16_t>())); break;
    case kInt32: metadata_.unsigneds.emplace(key, static_cast<uint64_t>(reader.scalar<int32_t>())); break;
    case kInt64: metadata_.unsigneds.emplace(key, static_cast<uint64_t>(reader.scalar<int64_t>())); break;
    case kBool: metadata_.unsigneds.emplace(key, static_cast<uint64_t>(reader.scalar<uint8_t>() != 0)); break;
    case kString: metadata_.strings.emplace(key, reader.string()); break;
    case kFloat32: metadata_.floats.emplace(key, reader.scalar<float>()); break;
    case kFloat64: metadata_.floats.emplace(key, reader.scalar<double>()); break;
    case kArray: {
      // Strings and long arrays (vocabularies, merges) are skipped, except the rotation's.
      const uint32_t element = reader.scalar<uint32_t>();
      const uint64_t count = reader.scalar<uint64_t>();
      if (key.starts_with(kRotationPrefix)) {
        if (count > kMaximumRotationArray || element == kArray)
          throw GgufError("implausible rotation metadata: " + key);
        if (element == kString) {
          if (count > reader.remaining() / sizeof(uint64_t)) throw GgufError("GGUF header is truncated");
          auto &names = names_[key];
          names.reserve(static_cast<size_t>(count));
          for (uint64_t j = 0; j < count; ++j) names.push_back(reader.string());
        } else {
          readNumericArray(reader, element, count, arrays_[key]);
        }
        break;
      }
      if (count > kMaximumKeptArray || element == kString || element == kArray) {
        skipArray(reader, element, count, 0);
        break;
      }
      readNumericArray(reader, element, count, arrays_[key]);
      break;
    }
    default: skipValue(reader, type, 0); break;
    }
  }
  // At least 8, as the GGUF spec requires: the GPU repack reads blocks as words.
  const uint64_t alignment = metadata_.unsignedValue("general.alignment").value_or(32);
  if (alignment < 8 || alignment > 65536 || (alignment & (alignment - 1)))
    throw GgufError("invalid GGUF alignment");
  const size_t boundedReserve = static_cast<size_t>(std::min<uint64_t>(tensorCount, reader.remaining() / 32));
  tensors_.reserve(boundedReserve);
  ensureIndexCapacity(boundedReserve);
  for (uint64_t i = 0; i < tensorCount; ++i) {
    GgufTensor tensor = readTensorHeader(reader, 0, alignment);
    const uint32_t tensorIdx = static_cast<uint32_t>(tensors_.size());
    ensureIndexCapacity(tensors_.size() + 1);
    if (!insertTensorIndex(tensor.name, tensorIdx))
      throw GgufError("duplicate GGUF tensor: " + tensor.name);
    tensors_.push_back(std::move(tensor));
  }
  if (contents == SourceContents::Headers) return;
  const uint64_t headerEnd = reader.position();
  // A part without tensors may end right after its header, without padding.
  const uint64_t padding =
      tensors_.empty() && headerEnd == source.bytes() ? 0 : (alignment - headerEnd % alignment) % alignment;
  if (padding > source.bytes() - headerEnd) throw GgufError("GGUF data section is truncated");
  source.setDataOffset(headerEnd + padding);
  const uint64_t dataBytes = source.bytes() - source.dataOffset();
  for (const GgufTensor &tensor : tensors_) {
    if (tensor.offset > dataBytes || tensor.bytes > dataBytes - tensor.offset)
      throw GgufError("tensor data runs past the end of the file: " + tensor.name);
  }
}

std::optional<GgufRotation> GgufFile::readRotation() const {
  if (!hasPrefixKey(metadata_.unsigneds, kRotationPrefix) && !hasPrefixKey(metadata_.strings, kRotationPrefix) &&
      !hasPrefixKey(metadata_.floats, kRotationPrefix) && !hasPrefixKey(arrays_, kRotationPrefix) &&
      !hasPrefixKey(names_, kRotationPrefix))
    return std::nullopt;
  // An unknown rotation key describes a rotation the kernels cannot run.
  std::set<std::string, std::less<>> keys;
  const auto collect = [&](const auto &values) {
    for (auto it = values.lower_bound(kRotationPrefix);
         it != values.end() && std::string_view(it->first).starts_with(kRotationPrefix); ++it)
      keys.insert(it->first);
  };
  collect(metadata_.unsigneds);
  collect(metadata_.strings);
  collect(metadata_.floats);
  collect(arrays_);
  collect(names_);
  static constexpr std::string_view kKnown[] = {"version",       "block_size",   "transform",
                                                "axis",          "sign_mode",    "gdn_v_grouped",
                                                "weight_names",  "inverse_weight_names", "sign_widths",
                                                "sign_values"};
  for (const std::string &key : keys)
    if (std::find(std::begin(kKnown), std::end(kKnown), std::string_view(key).substr(kRotationPrefix.size())) ==
        std::end(kKnown))
      throw GgufError("unsupported rotation metadata: " + key);
  const auto key = [](std::string_view name) { return std::string(kRotationPrefix) + std::string(name); };
  if (metadata_.unsignedValue(key("version")) != 1) throw GgufError("unsupported prism.hadamard.version");
  if (metadata_.unsignedValue(key("block_size")) != GGUF_ROTATION_BLOCK ||
      metadata_.stringValue(key("transform")) != "normalized-sylvester-walsh-hadamard" ||
      metadata_.stringValue(key("axis")) != "input-last-dimension" ||
      metadata_.stringValue(key("sign_mode")) != "explicit")
    throw GgufError("unsupported rotation: the kernels run explicit signs and normalized Sylvester "
                    "Walsh-Hadamard blocks of " + std::to_string(GGUF_ROTATION_BLOCK) + " inputs");
  GgufRotation rotation;
  rotation.valueHeadsGrouped = metadata_.unsignedValue(key("gdn_v_grouped")).value_or(0) != 0;
  const auto widths = numericArray(key("sign_widths")), values = numericArray(key("sign_values"));
  if (!widths || !values || widths->empty()) throw GgufError("rotation signs are missing");
  size_t at = 0;
  for (const double width : *widths) {
    if (!(width > 0) || width != std::floor(width) || width > std::numeric_limits<uint32_t>::max() ||
        uint64_t(width) % GGUF_ROTATION_BLOCK || width > double(values->size() - at))
      throw GgufError("invalid rotation sign width");
    auto [signs, inserted] = rotation.signs.emplace(uint32_t(width), std::vector<int8_t>{});
    if (!inserted) throw GgufError("duplicate rotation sign width");
    signs->second.reserve(uint32_t(width));
    for (uint32_t i = 0; i < uint32_t(width); ++i, ++at) {
      const double sign = (*values)[at];
      if (sign != 1 && sign != -1) throw GgufError("rotation signs are +1 or -1");
      signs->second.push_back(int8_t(sign));
    }
  }
  if (at != values->size()) throw GgufError("rotation signs do not match their widths");
  const auto named = [&](std::string_view name, std::set<std::string, std::less<>> &into) {
    const auto found = names_.find(key(name));
    if (found == names_.end()) return;
    for (const std::string &tensorName : found->second) {
      const GgufTensor &tensor = require(tensorName);
      if (tensor.dims.size() != 2 || tensor.columns() > std::numeric_limits<uint32_t>::max() ||
          !rotation.signs.contains(uint32_t(tensor.columns())))
        throw GgufError("no rotation signs of the width of " + tensorName);
      if (!into.insert(tensorName).second) throw GgufError("rotation names a tensor twice: " + tensorName);
    }
  };
  named("weight_names", rotation.weights);
  named("inverse_weight_names", rotation.tables);
  if (rotation.weights.empty()) throw GgufError("the rotation names no weights");
  for (const std::string &name : rotation.tables)
    if (rotation.weights.contains(name)) throw GgufError("rotation names a tensor twice: " + name);
  return rotation;
}

std::optional<uint64_t> GgufMetadata::unsignedValue(std::string_view key) const {
  const auto it = unsigneds.find(key);
  return it == unsigneds.end() ? std::nullopt : std::optional<uint64_t>(it->second);
}

std::optional<double> GgufMetadata::floatValue(std::string_view key) const {
  const auto it = floats.find(key);
  return it == floats.end() ? std::nullopt : std::optional<double>(it->second);
}

std::optional<std::string> GgufMetadata::stringValue(std::string_view key) const {
  const auto it = strings.find(key);
  return it == strings.end() ? std::nullopt : std::optional<std::string>(it->second);
}

std::string GgufMetadata::architecture() const { return stringValue("general.architecture").value_or(""); }

std::optional<std::span<const double>> GgufFile::numericArray(std::string_view key) const {
  const auto it = arrays_.find(key);
  if (it == arrays_.end()) return std::nullopt;
  return std::span<const double>(it->second);
}

const GgufTensor *GgufFile::find(std::string_view name) const noexcept {
  if (indexTable_.empty()) return nullptr;
  const uint64_t h = hashStringView(name);
  size_t pos = static_cast<size_t>(h) & indexMask_;
  for (;;) {
    const TensorSlot &slot = indexTable_[pos];
    if (slot.index == kEmptySlot) return nullptr;
    if (slot.hash == h && tensors_[slot.index].name == name) return &tensors_[slot.index];
    pos = (pos + 1) & indexMask_;
  }
}

const GgufTensor &GgufFile::require(std::string_view name) const {
  const GgufTensor *tensor = find(name);
  if (!tensor) throw GgufError("GGUF is missing tensor " + std::string(name));
  return *tensor;
}

OpenGguf::OpenGguf(const std::vector<std::filesystem::path> &paths, SourceContents contents)
    : file_(openSources(sources_, paths), contents) {}

void OpenGguf::checkUnchanged() const {
  for (const WeightSource &source : sources_) source.checkUnchanged();
}

} // namespace splash::model
