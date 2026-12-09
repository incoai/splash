#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace splash::model {

// Bytes [offset, offset + size) of the file open at descriptor.
void readWeightBytes(int descriptor, uint64_t offset, std::span<uint8_t> bytes);

// How a source reads a span of its file: at its own offset and length
// (Plain), or as the 4 KiB-aligned blocks it lies in (Blocks), read into an
// aligned buffer of the reading thread and copied out. A source reads
// uncached (F_NOCACHE), and an unaligned uncached read goes through the file
// cache all the same: a resident page is copied, and a missing one is read
// from the drive as a whole 16 KiB page and not kept; a read of the aligned
// blocks is a true direct read of one or two. So the small reads a step waits
// for, a streamed table's rows (model/SparseRowStore.hpp), read as blocks; a
// span whose blocks exceed kBlockReadBytes reads as Plain.
enum class SourceRead : uint8_t { Plain, Blocks };
// The widest span a Blocks read takes as blocks, a streamed table's widest
// row (kSparseRowMaximumBytes).
inline constexpr uint64_t kBlockReadBytes = 64 << 10;
// The buffer a thread that read spans of at most `bytes` as Blocks holds
// until it ends: the blocks such a span lies in, in whole 16 KiB pages. It
// grows to the widest span the thread read; a streamed table counts its
// readers' (SparseRowStore::workingBytes).
[[nodiscard]] constexpr uint64_t blockReadBufferBytes(uint64_t bytes) noexcept {
  constexpr uint64_t block = 4096, page = 16384;
  return ((bytes + block - 1) / block * block + block + page - 1) / page * page;
}

// A source file of a model's weights, open until the model is unloaded: its
// images are written from it again whenever their memory is restored
// (WeightImages). Its parser reads the metadata through descriptor() and
// sets where the tensor data starts; tensor offsets are relative to it.
// checkUnchanged throws once the open file was written since it was opened,
// so no image mixes its old and new bytes; replacing it at its path does not
// change the open file.
class WeightSource final {
public:
  explicit WeightSource(const std::filesystem::path &path);
  ~WeightSource();
  WeightSource(const WeightSource &) = delete;
  WeightSource &operator=(const WeightSource &) = delete;
  [[nodiscard]] const std::filesystem::path &path() const noexcept;
  [[nodiscard]] int descriptor() const noexcept;
  // The file's size when it was opened.
  [[nodiscard]] uint64_t bytes() const noexcept;
  // The file as it was opened: its device, inode, size and modification time
  // (seconds, nanoseconds), which checkUnchanged holds it to; equal for every
  // source open on the same unchanged file.
  [[nodiscard]] std::array<int64_t, 5> identity() const noexcept;
  void setDataOffset(uint64_t offset);
  [[nodiscard]] uint64_t dataOffset() const noexcept;
  // Bytes [offset, offset + size) of the tensor data.
  void readData(uint64_t offset, std::span<uint8_t> bytes, SourceRead read = SourceRead::Plain) const;
  // Bytes [offset, offset + size) of the file, from its start.
  void readFile(uint64_t offset, std::span<uint8_t> bytes, SourceRead read = SourceRead::Plain) const;
  void checkUnchanged() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// A tensor of a source file: dtype and shape as the file names them, and
// where its bytes are in the file's tensor data.
struct SourceTensor final {
  const WeightSource *file = nullptr;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  void read(uint64_t at, std::span<uint8_t> destination, SourceRead read = SourceRead::Plain) const;
};

} // namespace splash::model
