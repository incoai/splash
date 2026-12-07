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

// How a source's reads reach its file: around the page cache, or through it.
// Loading reads each tensor once into memory, so F_NOCACHE keeps a second
// copy of the model out of the page cache; a table streamed row by row reads
// its bytes scattered and again as its memory is restored, so leaving those
// pages cached costs nothing the engine holds and the system reclaims them
// under memory pressure.
enum class WeightReads : uint8_t { Uncached, PageCache };

// A source file of a model's weights, open until the model is unloaded: its
// images are written from it again whenever their memory is restored
// (WeightImages). Its parser reads the metadata through descriptor() and
// sets where the tensor data starts; tensor offsets are relative to it.
// checkUnchanged throws once the open file was written since it was opened,
// so no image mixes its old and new bytes; replacing it at its path does not
// change the open file.
class WeightSource final {
public:
  explicit WeightSource(const std::filesystem::path &path, WeightReads reads = WeightReads::Uncached);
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
  void readData(uint64_t offset, std::span<uint8_t> bytes) const;
  // Bytes [offset, offset + size) of the file, from its start.
  void readFile(uint64_t offset, std::span<uint8_t> bytes) const;
  void checkUnchanged() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The file `source` has open, opened again to read as `reads` says, with the
// same data offset. Throws once the file at its path is no longer the one
// `source` opened, or was written since.
[[nodiscard]] std::shared_ptr<const WeightSource> reopenWeightSource(const WeightSource &source, WeightReads reads);

// A tensor of a source file: dtype and shape as the file names them, and
// where its bytes are in the file's tensor data.
struct SourceTensor final {
  const WeightSource *file = nullptr;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  void read(uint64_t at, std::span<uint8_t> destination) const;
};

} // namespace splash::model
