#include "model/MtpDump.hpp"

#include "Bfloat16.hpp"
#include "metal/abi/KvExtent.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <exception>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace splash::model {

namespace {

constexpr std::array<char, 8> kMagic{'E', 'C', 'M', 'T', 'P', 'D', 'M', 'P'};
constexpr uint64_t kDataAlignment = 4096;

[[noreturn]] void fail(const char *what) { throw std::system_error(errno, std::generic_category(), what); }

void writeAt(int fd, const void *data, size_t bytes, uint64_t offset) {
  const auto *at = static_cast<const std::byte *>(data);
  while (bytes) {
    const ssize_t done = ::pwrite(fd, at, bytes, static_cast<off_t>(offset));
    if (done < 0) {
      if (errno == EINTR)
        continue;
      fail("MTP dump write");
    }
    at += done;
    bytes -= static_cast<size_t>(done);
    offset += static_cast<uint64_t>(done);
  }
}

// A JSON string: quotes, backslashes and control bytes escaped (model/ does not reach engine/'s JSON writer).
std::string jsonString(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      char escape[8];
      std::snprintf(escape, sizeof escape, "\\u%04x", static_cast<unsigned>(c));
      out += escape;
    } else {
      out += c;
    }
  }
  return out + "\"";
}

std::string numbers(std::span<const uint32_t> values) {
  std::string out = "[";
  for (size_t i = 0; i < values.size(); ++i) out += (i ? "," : "") + std::to_string(values[i]);
  return out + "]";
}

std::string header(const MtpDumpShape &shape, std::span<const uint32_t> tokens, const MtpDumpIdentity &identity,
                   uint64_t dataOffset, std::span<const uint32_t> at) {
  uint64_t offset = 0;
  std::string fields;
  const auto field = [&](std::string_view name, std::string_view dtype, std::initializer_list<uint32_t> dims,
                         uint64_t elementBytes) {
    fields += std::string(fields.empty() ? "" : ",") + "{\"name\":" + jsonString(name) + ",\"dtype\":" + jsonString(dtype) +
              ",\"shape\":" + numbers(std::span(dims.begin(), dims.size())) + ",\"offset\":" + std::to_string(offset) +
              "}";
    offset += std::accumulate(dims.begin(), dims.end(), elementBytes, std::multiplies<>());
  };
  field("hidden", "bf16", {shape.hidden}, 2);
  if (!shape.hiddenOnly) {
    field("sliding_keys", "bf16", {shape.slidingHeads, shape.slidingDimension}, 2);
    field("sliding_values", "bf16", {shape.slidingHeads, shape.slidingDimension}, 2);
    field("full_keys", "bf16", {shape.fullHeads, shape.fullDimension}, 2);
    field("full_values", "bf16", {shape.fullHeads, shape.fullDimension}, 2);
    field("top_ids", "u32", {MtpDumpShape::kTopLogits}, 4);
    field("top_logits", "f32", {MtpDumpShape::kTopLogits}, 4);
  }
  const uint32_t version = shape.hiddenOnly ? MtpDumpShard::kHiddenVersion : MtpDumpShard::kVersion;
  std::string out = "{\"format\":\"ec-mtp-dump\",\"version\":" + std::to_string(version) +
                    ",\"positions\":" + std::to_string(shape.hiddenOnly ? at.size() : tokens.size()) +
                    ",\"record_bytes\":" + std::to_string(shape.recordBytes()) +
                    ",\"data_offset\":" + std::to_string(dataOffset) + ",\"tokens\":" + numbers(tokens);
  if (shape.hiddenOnly)
    return out + ",\"at\":" + numbers(at) + ",\"fields\":[" + fields + "],\"model\":" + jsonString(identity.model) +
           ",\"engine\":" + jsonString(identity.engine) + "}";
  return out + ",\"fields\":[" + fields + "],\"layers\":{\"sliding\":" + std::to_string(shape.slidingLayer) +
         ",\"full\":" + std::to_string(shape.fullLayer) + "},\"top_logits\":" +
         std::to_string(MtpDumpShape::kTopLogits) + ",\"model\":" + jsonString(identity.model) +
         ",\"engine\":" + jsonString(identity.engine) + ",\"kv_format\":" + jsonString(identity.kvFormat) + "}";
}

} // namespace

MtpDumpShard::MtpDumpShard(const std::filesystem::path &path, const MtpDumpShape &shape,
                           std::span<const uint32_t> tokens, const MtpDumpIdentity &identity,
                           std::span<const uint32_t> at)
    : shape_(shape), positions_(static_cast<uint32_t>(tokens.size())), at_(at.begin(), at.end()),
      written_(shape.hiddenOnly ? at.size() : tokens.size(), false) {
  if (tokens.empty() || !shape.hidden || (!shape.hiddenOnly && (!shape.slidingWidth() || !shape.fullWidth())))
    throw std::invalid_argument("an MTP dump needs tokens and a whole shape");
  if (shape.hiddenOnly != !at.empty() ||
      std::ranges::adjacent_find(at, std::greater_equal<>()) != at.end() || (!at.empty() && at.back() >= tokens.size()))
    throw std::invalid_argument("a hidden-only MTP dump lists ascending prompt positions, and only it does");
  // The header's data offset depends on the header's length: twice, the
  // second with the offset the first one's length needs.
  std::string text = header(shape, tokens, identity, 0, at);
  dataOffset_ = (kPreludeBytes + text.size() + 32 + kDataAlignment - 1) / kDataAlignment * kDataAlignment;
  text = header(shape, tokens, identity, dataOffset_, at);
  if (kPreludeBytes + text.size() > dataOffset_)
    throw std::logic_error("the MTP dump header outgrew its room");
  fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd_ < 0)
    fail("MTP dump open");
  try {
    std::array<std::byte, kPreludeBytes> prelude{};
    const uint32_t version = shape.hiddenOnly ? kHiddenVersion : kVersion,
                   headerBytes = static_cast<uint32_t>(text.size());
    const uint64_t none = 0;
    std::memcpy(prelude.data(), kMagic.data(), kMagic.size());
    std::memcpy(prelude.data() + 8, &version, 4);
    std::memcpy(prelude.data() + 12, &headerBytes, 4);
    std::memcpy(prelude.data() + 16, &dataOffset_, 8);
    std::memcpy(prelude.data() + 24, &none, 8);
    writeAt(fd_, prelude.data(), prelude.size(), 0);
    writeAt(fd_, text.data(), text.size(), kPreludeBytes);
    if (::ftruncate(fd_, static_cast<off_t>(dataOffset_ + written_.size() * shape.recordBytes())))
      fail("MTP dump size");
  } catch (...) {
    ::close(fd_);
    throw;
  }
  scratch_.resize(shape.recordBytes());
}

MtpDumpShard::~MtpDumpShard() {
  try {
    finish();
  } catch (...) {
  }
}

bool MtpDumpShard::wants(uint32_t first, uint32_t rows) const noexcept {
  if (!shape_.hiddenOnly)
    return first < positions_;
  const auto next = std::ranges::lower_bound(at_, first);
  return next != at_.end() && *next - first < rows;
}

void MtpDumpShard::write(uint32_t position, const MtpDumpRecord &record) {
  if (fd_ < 0)
    throw std::logic_error("the MTP dump is finished");
  if (shape_.hiddenOnly) {
    const auto listed = std::ranges::lower_bound(at_, position);
    if (listed == at_.end() || *listed != position || record.hidden.size() != shape_.hidden)
      throw std::invalid_argument("a hidden-only MTP dump record of a position it does not list or of another width");
    const auto index = static_cast<uint64_t>(listed - at_.begin());
    writeAt(fd_, record.hidden.data(), record.hidden.size_bytes(), dataOffset_ + index * shape_.recordBytes());
    if (!written_[index]) {
      written_[index] = true;
      ++writtenCount_;
    }
    return;
  }
  if (position >= written_.size() || record.hidden.size() != shape_.hidden ||
      record.slidingKeys.size() != shape_.slidingWidth() || record.slidingValues.size() != shape_.slidingWidth() ||
      record.fullKeys.size() != shape_.fullWidth() || record.fullValues.size() != shape_.fullWidth() ||
      record.topIds.size() != MtpDumpShape::kTopLogits || record.topLogits.size() != MtpDumpShape::kTopLogits)
    throw std::invalid_argument("an MTP dump record does not fit its shard");
  std::byte *at = scratch_.data();
  const auto put = [&](auto field) {
    std::memcpy(at, field.data(), field.size_bytes());
    at += field.size_bytes();
  };
  put(record.hidden);
  put(record.slidingKeys);
  put(record.slidingValues);
  put(record.fullKeys);
  put(record.fullValues);
  put(record.topIds);
  put(record.topLogits);
  writeAt(fd_, scratch_.data(), scratch_.size(), dataOffset_ + uint64_t{position} * scratch_.size());
  if (!written_[position]) {
    written_[position] = true;
    ++writtenCount_;
  }
}

void MtpDumpShard::finish() {
  if (fd_ < 0)
    return;
  const int fd = std::exchange(fd_, -1);
  const uint64_t count = writtenCount_;
  try {
    writeAt(fd, &count, sizeof(count), 24);
  } catch (...) {
    ::close(fd);
    throw;
  }
  if (::close(fd))
    fail("MTP dump close");
}

void writeMtpDumpHidden(MtpDumpShard &shard, uint32_t first, uint32_t rows, const uint16_t *hidden) {
  const uint32_t width = shard.shape().hidden;
  for (uint32_t row = 0; row < rows; ++row)
    if (shard.wants(first + row, 1))
      shard.write(first + row, {.hidden = {hidden + uint64_t{row} * width, width}});
}

void readMtpDumpKv(const kv::SlotFormat::LayerSpans &spans, const kv::Layout &layout, uint32_t token,
                   std::span<uint16_t> keys, std::span<uint16_t> values) {
  const uint32_t heads = layout.kvHeads, dimension = layout.headDimension;
  const uint64_t width = uint64_t{heads} * dimension;
  if (token >= kv::kPageTokens || keys.size() != width || values.size() != width)
    throw std::invalid_argument("an MTP dump K/V read past its page or into rows of another width");
  const bool int8 = layout.format == kv::Format::Int8;
  if (!int8 && layout.format != kv::Format::BFloat16)
    throw std::invalid_argument("an MTP dump reads INT8 or BF16 pages");
  const uint64_t elementBytes = int8 ? 1 : 2;
  const uint64_t lastElement = (uint64_t{heads - 1} * kv::kPageTokens + kv::kPageTokens) * dimension;
  if (spans[SPLASH_KV_KEYS].size() < lastElement * elementBytes ||
      spans[SPLASH_KV_VALUES].size() < lastElement * elementBytes ||
      (int8 && (spans[SPLASH_KV_KEY_SCALES].size() < uint64_t{heads} * kv::kPageTokens * sizeof(float) ||
                spans[SPLASH_KV_VALUE_SCALES].size() < uint64_t{heads} * kv::kPageTokens * sizeof(float))))
    throw std::invalid_argument("an MTP dump K/V read past its spans");
  // Keys token-major ([head][token][dimension]), values dimension-major
  // ([head][dimension][token]) unless the layout keeps them token-major, a
  // view's heads at its own head dimension in its pages' slabs, and one
  // INT8 scale a (head, token) (metal/abi/KvExtent.h).
  for (uint32_t head = 0; head < heads; ++head) {
    float keyScale = 1.0F, valueScale = 1.0F;
    if (int8) {
      const uint64_t scale = splash_kv_scale_element(head, token) * sizeof(float);
      std::memcpy(&keyScale, spans[SPLASH_KV_KEY_SCALES].data() + scale, sizeof(float));
      std::memcpy(&valueScale, spans[SPLASH_KV_VALUE_SCALES].data() + scale, sizeof(float));
    }
    for (uint32_t d = 0; d < dimension; ++d) {
      const uint64_t key = splash_kv_key_element(head, token, d, dimension);
      const uint64_t value = layout.valuesTokenMajor ? key : splash_kv_value_element(head, token, d, dimension);
      const uint64_t out = uint64_t{head} * dimension + d;
      if (int8) {
        keys[out] = roundBfloat16(static_cast<float>(static_cast<int8_t>(spans[SPLASH_KV_KEYS][key])) * keyScale);
        values[out] =
            roundBfloat16(static_cast<float>(static_cast<int8_t>(spans[SPLASH_KV_VALUES][value])) * valueScale);
      } else {
        std::memcpy(&keys[out], spans[SPLASH_KV_KEYS].data() + key * 2, 2);
        std::memcpy(&values[out], spans[SPLASH_KV_VALUES].data() + value * 2, 2);
      }
    }
  }
}

void topMtpDumpLogits(std::span<const float> row, std::span<uint32_t> ids, std::span<float> values) {
  const size_t k = std::min(ids.size(), row.size());
  if (values.size() != ids.size() || k != ids.size())
    throw std::invalid_argument("MTP dump top logits of another count than the row holds");
  // A min-heap of the k best seen, its worst at the front; NaN ranks lowest.
  const auto better = [&](uint32_t a, uint32_t b) {
    const float x = row[a], y = row[b];
    if (std::isnan(x) || std::isnan(y))
      return !std::isnan(x) && std::isnan(y);
    return x > y || (x == y && a < b);
  };
  std::vector<uint32_t> heap(k);
  std::iota(heap.begin(), heap.end(), 0u);
  std::ranges::make_heap(heap, better);
  // A block none of whose values beats the heap's least (a later id never wins a tie, NaN never beats a number) is
  // skipped on its largest value alone, a loop the compiler vectorizes: once the heap holds the row's high logits,
  // nearly every block of a vocabulary row (P68 cost: the scan held the prefill command).
  constexpr size_t kBlock = 64;
  for (size_t id = k; id < row.size();) {
    const size_t end = std::min(row.size(), id + kBlock);
    const float least = row[heap.front()];
    if (!std::isnan(least) && end - id == kBlock) {
      // 32 lanes of maxima (no reduction order for the compiler to keep; eight NEON compare-and-selects in flight).
      std::array<float, 32> most;
      most.fill(-std::numeric_limits<float>::infinity());
      for (size_t i = id; i < end; i += most.size())
        for (size_t lane = 0; lane < most.size(); ++lane)
          most[lane] = row[i + lane] > most[lane] ? row[i + lane] : most[lane];
      if (std::ranges::none_of(most, [&](float value) { return value > least; })) {
        id = end;
        continue;
      }
    }
    for (; id < end; ++id) {
      if (!better(static_cast<uint32_t>(id), heap.front()))
        continue;
      std::ranges::pop_heap(heap, better);
      heap.back() = static_cast<uint32_t>(id);
      std::ranges::push_heap(heap, better);
    }
  }
  std::ranges::sort(heap, better);
  for (size_t i = 0; i < k; ++i) {
    ids[i] = heap[i];
    values[i] = row[heap[i]];
  }
}

void topMtpDumpRows(const float *logits, uint32_t rows, uint32_t vocabulary, std::span<uint32_t> ids,
                    std::span<float> values) {
  constexpr uint32_t k = MtpDumpShape::kTopLogits;
  if (vocabulary < k || ids.size() != uint64_t{rows} * k || values.size() != ids.size())
    throw std::invalid_argument("MTP dump top logits of another count than the rows hold");
  // A row's scan reads a vocabulary of logits (1 MiB at Gemma 4's), so a batch's rows split over the cores; the
  // first failure (an allocation) is rethrown here, as libdispatch's workers must not throw.
  struct Work {
    const float *logits;
    uint32_t vocabulary;
    std::span<uint32_t> ids;
    std::span<float> values;
    std::atomic<bool> failed{false};
    std::exception_ptr failure;
  } work{logits, vocabulary, ids, values, {false}, nullptr};
  dispatch_apply_f(rows, DISPATCH_APPLY_AUTO, &work, [](void *context, size_t row) {
    auto &w = *static_cast<Work *>(context);
    try {
      topMtpDumpLogits({w.logits + row * w.vocabulary, w.vocabulary}, w.ids.subspan(row * k, k),
                       w.values.subspan(row * k, k));
    } catch (...) {
      if (!w.failed.exchange(true))
        w.failure = std::current_exception();
    }
  });
  if (work.failure)
    std::rethrow_exception(work.failure);
}

} // namespace splash::model
