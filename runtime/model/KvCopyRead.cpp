#include "model/KvCopyRead.hpp"

#include <new>
#include <utility>

namespace splash::model {
namespace {

constexpr uint64_t kAlignment = kv::SlotFormat::kReadAlignmentBytes;

constexpr uint64_t alignUp(uint64_t value) noexcept { return (value + kAlignment - 1) / kAlignment * kAlignment; }

} // namespace

KvReadBuffer::~KvReadBuffer() { ::operator delete(held_.data(), std::align_val_t{kAlignment}); }

std::span<std::byte> KvReadBuffer::hold(uint64_t bytes) {
  if (held_.size() < bytes) {
    ::operator delete(std::exchange(held_, {}).data(), std::align_val_t{kAlignment});
    held_ = {static_cast<std::byte *>(::operator new(bytes, std::align_val_t{kAlignment})), bytes};
  }
  return held_;
}

std::optional<std::span<const std::byte>> readKvCopy(const KvCopy &copy, kv::SlotRange range,
                                                     KvReadBuffer &buffer) {
  // An adopted copy reads the whole segments a range touches (SlotFile::readAt), so the hold is a unit more.
  return copy.readAt(range.offset, range.bytes,
                     buffer.hold(alignUp(range.offset % kAlignment + range.bytes) + kAlignment));
}

std::optional<std::span<const std::byte>> readKvCopy(const KvCopy &copy, kv::SlotRange range) {
  thread_local KvReadBuffer buffer;
  return readKvCopy(copy, range, buffer);
}

} // namespace splash::model
