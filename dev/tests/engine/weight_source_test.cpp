// A weight source reads the file it opened for as long as the model is loaded:
// a write to that file fails the next image written from it, while a new
// file at its path changes nothing. Its failures name it.
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/WeightSource.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace splash::model;
using splash::test::rejects;
using splash::test::require;

namespace {

const std::vector<uint8_t> kBytes{1, 2, 3, 4, 5, 6, 7, 8};

void readsTensorDataAfterItsOffset(const std::filesystem::path &path) {
  WeightSource source(path);
  source.setDataOffset(2);
  std::array<uint8_t, 3> bytes{};
  source.readData(1, bytes);
  require(bytes == std::array<uint8_t, 3>{4, 5, 6}, "tensor data was not read after its offset");
  const SourceTensor tensor{&source, "U8", {4}, 2, 4};
  rejects([&] { tensor.read(2, bytes); }, "out of bounds", "a read past a tensor was accepted");
  rejects([&] { source.setDataOffset(kBytes.size() + 1); }, "starts past its end", "data past the file was accepted");
}

void aWriteToTheOpenFileIsRejected(const std::filesystem::path &path) {
  const WeightSource source(path);
  source.checkUnchanged();
  const int file = open(path.c_str(), O_WRONLY);
  const uint8_t value = 9;
  require(file >= 0 && pwrite(file, &value, 1, 0) == 1, "write the source fixture");
  close(file);
  rejects([&] { source.checkUnchanged(); }, "written while the model is loaded", "a written source was accepted");
}

void aNewFileAtThePathChangesNothing(const std::filesystem::path &path) {
  const WeightSource source(path);
  const auto replacement = path.parent_path() / "replacement";
  splash::test::writeFile(replacement, std::vector<uint8_t>(kBytes.size(), 0));
  std::filesystem::rename(replacement, path);
  source.checkUnchanged();
  std::array<uint8_t, 1> byte{};
  source.readData(1, byte);
  require(byte[0] == kBytes[1], "a source read the file that replaced it");
}

// A read as the aligned blocks it lies in (SourceRead::Blocks) is the bytes a
// plain read gives: within a block, across two, ending in the file's short
// last block, past the widest span it takes as blocks, through a tensor, and
// from threads at once, each with its own buffer.
void readsBlocksAsPlain(const std::filesystem::path &path) {
  std::vector<uint8_t> bytes(kBlockReadBytes + 3 * 4096 + 100);
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i * 131 + i / 251);
  splash::test::writeFile(path, bytes);
  const WeightSource source(path);
  const std::vector<std::pair<uint64_t, uint64_t>> spans{
      {5, 64}, {4096 - 30, 72}, {bytes.size() - 72, 72}, {bytes.size() - 1, 1}, {1, kBlockReadBytes + 2 * 4096}};
  std::vector<std::thread> threads;
  std::atomic<bool> wrong = false;
  for (uint32_t thread = 0; thread < 3; ++thread)
    threads.emplace_back([&] {
      for (const auto &[offset, size] : spans) {
        std::vector<uint8_t> plain(size), blocks(size);
        source.readFile(offset, plain);
        source.readFile(offset, blocks, SourceRead::Blocks);
        if (plain != blocks || !std::equal(blocks.begin(), blocks.end(), bytes.begin() + offset)) wrong = true;
      }
    });
  for (std::thread &thread : threads) thread.join();
  require(!wrong, "a read as blocks differs from the file's bytes");
  const SourceTensor tensor{&source, "U8", {4096}, 4000, 4096};
  std::array<uint8_t, 8> read{};
  tensor.read(90, read, SourceRead::Blocks);
  require(std::equal(read.begin(), read.end(), bytes.begin() + 4090), "a tensor's read as blocks is not its bytes");
}

void aFailingSourceIsNamed(const std::filesystem::path &path) {
  const auto missing = path.parent_path() / "missing.gguf";
  rejects([&] { static_cast<void>(WeightSource(missing)); }, "unable to open " + missing.string(),
          "a missing source was reported without its path");
  rejects([&] { static_cast<void>(WeightSource(path.parent_path())); }, "not a regular file",
          "a directory was opened as a source");
  const WeightSource source(path);
  std::filesystem::resize_file(path, 2);
  std::array<uint8_t, 4> bytes{};
  rejects([&] { source.readData(0, bytes); }, "truncated weight file: " + path.string(),
          "a failed read was reported without its path");
  rejects([&] { source.readData(0, bytes, SourceRead::Blocks); }, "truncated weight file: " + path.string(),
          "a failed read as blocks was reported without its path");
}

} // namespace

int main() {
  try {
    const splash::test::TemporaryDirectory directory("splash-weight-source");
    const auto path = directory.path() / "source.bin";
    splash::test::writeFile(path, kBytes);
    readsTensorDataAfterItsOffset(path);
    aWriteToTheOpenFileIsRejected(path);
    splash::test::writeFile(path, kBytes);
    aNewFileAtThePathChangesNothing(path);
    readsBlocksAsPlain(directory.path() / "blocks.bin");
    aFailingSourceIsNamed(path);
    std::cout << "weight source: reads, reads as blocks, writes to the open file, replacement and naming PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
