#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "model/GgufFile.hpp"

#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
namespace gguf = splash::test::gguf;
using splash::test::require;
using splash::model::ggml::kF32;

constexpr uint32_t kQ4_K = 12;
static_assert(std::string_view(splash::model::ggmlTypeTraits(kQ4_K)->name) == "Q4_K");
constexpr uint64_t kQ4KBlockBytes = 144;

// A file of one tensor, "weight", with one Q4_K block of data.
gguf::Bytes model(const std::vector<uint64_t> &dims, uint64_t displacement = 0, uint32_t type = kQ4_K) {
  return gguf::file({}, {{"weight", dims, type, gguf::Bytes(kQ4KBlockBytes), displacement}});
}

// An array under a key no reader uses: its element type and count, then the encoded elements.
gguf::Bytes array(const gguf::Bytes &value) { return gguf::file({{"unused", gguf::kArray, value}}, {}); }

// An array that declares count uint64 elements and holds none.
gguf::Bytes emptyUint64Array(uint64_t count) {
  gguf::Bytes value;
  gguf::append(value, gguf::kUint64);
  gguf::append(value, count);
  return array(value);
}

// Every byte `fill`, which tells its bytes from another tensor's.
gguf::Tensor filled(std::string name, uint64_t count, uint8_t fill) {
  return {std::move(name), {count}, kF32, gguf::Bytes(count * sizeof(float), fill)};
}

gguf::Bytes part(std::vector<gguf::Key> keys, uint16_t number, uint16_t count, int32_t tensors,
                 const std::vector<gguf::Tensor> &held) {
  for (gguf::Key &key : gguf::splitKeys(number, count, tensors)) keys.push_back(std::move(key));
  return gguf::file(keys, held);
}

// Tensors in both parts, the metadata in the first. Parts out of split order, a tensor in both parts and a
// split.tensors.count the parts do not hold are refused.
void checkSplit(const std::filesystem::path &directory) {
  const std::vector<gguf::Tensor> first{filled("a", 8, 0xa1), filled("b", 16, 0xb2)},
      second{filled("c", 8, 0xc3), filled("d", 24, 0xd4)};
  const std::vector<std::filesystem::path> paths{directory / "split-00001-of-00002.gguf",
                                                 directory / "split-00002-of-00002.gguf"};
  const auto write = [&](int32_t tensors, const std::vector<gguf::Tensor> &later) {
    splash::test::writeFile(paths[0], part({gguf::stringKey("general.architecture", "fixture")}, 0, 2, tensors, first));
    splash::test::writeFile(paths[1], part({}, 1, 2, tensors, later));
  };
  write(4, second);
  {
    const splash::model::OpenGguf split(paths);
    const splash::model::GgufFile &file = split.file();
    require(file.tensors().size() == 4 && file.tensors().back().file == 1 &&
                file.metadata().architecture() == "fixture" && file.metadata().unsignedValue("split.count") == 2,
            "a split GGUF's tensors and its first part's metadata changed");
    // So that a tensor read at the other part's data offset reads other bytes.
    require(file.source(0).dataOffset() != file.source(1).dataOffset(), "the split parts' data offsets are the same");
    require(file.require("c").offset == 0 && file.require("d").offset == second[0].data.size(),
            "a split part's tensor offsets are not in its own data");
    for (uint32_t number = 0; number < 2; ++number)
      for (const gguf::Tensor &expected : number ? second : first) {
        const splash::model::GgufTensor &tensor = file.require(expected.name);
        gguf::Bytes read(tensor.bytes);
        file.source(tensor.file).readData(tensor.offset, read);
        require(tensor.file == number && read == expected.data,
                "split GGUF tensor " + expected.name + " is not read from its part");
      }
  }
  splash::test::rejects([&] { splash::model::OpenGguf reversed({paths[1], paths[0]}); },
                        "GGUF split file is out of order: " + paths[0].string(),
                        "accepted a split GGUF's parts out of order");
  // A damaged part is named.
  splash::test::writeFile(paths[1], std::string_view("GGUF"));
  splash::test::rejects([&] { splash::model::OpenGguf split(paths); },
                        "GGUF header is truncated: " + paths[1].string(), "a split GGUF's cut part was not named");
  write(3, {first[0]});
  splash::test::rejects([&] { splash::model::OpenGguf split(paths); }, "duplicate GGUF tensor: a",
                        "accepted a tensor in two split parts");
  write(5, second);
  splash::test::rejects([&] { splash::model::OpenGguf split(paths); },
                        "the GGUF's split files hold another number of tensors than split.tensors.count",
                        "accepted a split.tensors.count the parts do not hold");
}

// The first part holds the metadata alone and ends at its header, unpadded.
void checkMetadataPart(const std::filesystem::path &directory) {
  const std::vector<gguf::Tensor> tensors{filled("a", 8, 0xa1), filled("b", 16, 0xb2)};
  const std::vector<std::filesystem::path> paths{directory / "metadata-00001-of-00002.gguf",
                                                 directory / "metadata-00002-of-00002.gguf"};
  // An architecture name of the length that leaves the header unaligned.
  std::string architecture = "fixture";
  gguf::Bytes first = part({gguf::stringKey("general.architecture", architecture)}, 0, 2, 2, {});
  if (first.size() % gguf::kAlignment == 0)
    first = part({gguf::stringKey("general.architecture", architecture += "s")}, 0, 2, 2, {});
  splash::test::writeFile(paths[0], first);
  splash::test::writeFile(paths[1], part({}, 1, 2, 2, tensors));
  const splash::model::OpenGguf split(paths);
  const splash::model::GgufFile &file = split.file();
  require(file.tensors().size() == 2 && file.tensors().front().file == 1 &&
              file.metadata().architecture() == architecture && file.source(0).dataOffset() == first.size(),
          "a split GGUF's metadata-only first part was not read as an empty data section");
  for (const gguf::Tensor &expected : tensors) {
    const splash::model::GgufTensor &tensor = file.require(expected.name);
    gguf::Bytes read(tensor.bytes);
    file.source(tensor.file).readData(tensor.offset, read);
    require(tensor.file == 1 && read == expected.data,
            "split GGUF tensor " + expected.name + " is not read from the part after the metadata");
  }
}

// A table file (`splash serve --ple`), stamped the one part of a split, after a split GGUF's parts: its tensor replaces
// the parts' one of that name, from whole files and from headers alike.
void checkTable(const std::filesystem::path &directory) {
  const std::vector<std::filesystem::path> paths{directory / "table-00001-of-00002.gguf",
                                                 directory / "table-00002-of-00002.gguf",
                                                 directory / splash::model::kGgufTableFile};
  splash::test::writeFile(
      paths[0], part({gguf::stringKey("general.architecture", "fixture")}, 0, 2, 3, {filled("a", 8, 0xa1)}));
  splash::test::writeFile(paths[1], part({}, 1, 2, 3, {filled("c", 8, 0xc3), filled("d", 24, 0xd4)}));
  const gguf::Tensor replacement{"d", {24}, splash::model::ggml::kF16, gguf::Bytes(24 * 2, 0xe5)};
  const auto writeTable = [&](const std::vector<gguf::Tensor> &held) {
    splash::test::writeFile(paths[2], part({gguf::stringKey("general.architecture", "table")}, 0, 1, 3, held));
  };
  writeTable({replacement});
  for (const auto contents : {splash::model::SourceContents::Files, splash::model::SourceContents::Headers}) {
    const splash::model::OpenGguf split(paths, contents);
    const splash::model::GgufFile &file = split.file();
    const splash::model::GgufTensor &d = file.require("d");
    require(file.tensors().size() == 3 && d.file == 2 && d.type == splash::model::ggml::kF16 &&
                d.bytes == replacement.data.size() && file.require("c").file == 1 &&
                file.metadata().architecture() == "fixture" && file.metadata().unsignedValue("split.count") == 2,
            "a table file's tensor did not take the place of the parts' tensor of its name");
    if (contents == splash::model::SourceContents::Headers) continue;
    gguf::Bytes read(d.bytes);
    file.source(d.file).readData(d.offset, read);
    require(read == replacement.data, "a table file's tensor is not read from the table file");
  }
  const auto refused = [&](const std::vector<gguf::Tensor> &held, const std::string &expected) {
    writeTable(held);
    splash::test::rejects([&] { splash::model::OpenGguf split(paths); }, expected, "not refused: " + expected);
  };
  refused({filled("e", 8, 0xe6)}, "the table file holds e, which the GGUF does not");
  refused({filled("d", 16, 0xe7)}, "the table file holds d in another shape than the GGUF");
  refused({}, "the table file holds no tensor");
}
} // namespace

int main() {
  try {
    const splash::test::TemporaryDirectory directory("splash-gguf-file");
    const auto path = directory.path() / "test.gguf";
    const auto rejects = [&](const char *name, const gguf::Bytes &data, std::string_view expected) {
      splash::test::writeFile(path, data);
      splash::test::rejects([&] {
        splash::model::WeightSource source(path);
        splash::model::GgufFile file(source);
      }, expected, std::string("accepted invalid GGUF: ") + name);
    };
    splash::test::writeFile(path, gguf::file({gguf::stringKey("general.architecture", "fixture"),
                                              gguf::uint32Key("fixture.block_count", 2)},
                                             {{"weight", {256, 1}, kQ4_K, gguf::Bytes(kQ4KBlockBytes)}}));
    splash::model::WeightSource source(path);
    splash::model::GgufFile valid(source);
    const splash::model::GgufMetadata &metadata = valid.metadata();
    require(metadata.architecture() == "fixture" && metadata.unsignedValue("fixture.block_count") == 2,
            "metadata values changed");
    const auto &weight = valid.require("weight");
    require(weight.bytes == kQ4KBlockBytes && weight.elements() == 256 && weight.rows() == 1,
            "valid Q4_K shape/size changed");
    require(source.dataOffset() + weight.offset + weight.bytes == source.bytes(),
            "valid data must end exactly at EOF");

    constexpr std::string_view overflow = "GGUF size overflows", pastEnd = "runs past the end of the file";
    rejects("shape overflow", model({256, uint64_t{1} << 60}), overflow);
    rejects("row product overflow", model({256, uint64_t{1} << 63, 2}), overflow);
    rejects("byte size overflow", model({uint64_t{1} << 62}, 0, kF32), overflow);
    rejects("offset addition overflow", model({256, 1}, std::numeric_limits<uint64_t>::max() - 31), pastEnd);
    rejects("offset past EOF", model({256, 1}, 160), pastEnd);
    rejects("zero dimension", model({256, 0}), "zero tensor dimension");
    rejects("unaligned block", model({255, 1}), "not block aligned");
    rejects("unaligned offset", model({256, 1}, 1), "tensor data is misaligned");
    auto truncated = model({256, 1});
    truncated.pop_back();
    rejects("truncated tensor", truncated, pastEnd);
    const gguf::Tensor block{"weight", {256, 1}, kQ4_K, gguf::Bytes(kQ4KBlockBytes)};
    rejects("duplicate name", gguf::file({}, {block, block}), "duplicate GGUF tensor: weight");
    rejects("alignment under 8", gguf::file({gguf::uint32Key("general.alignment", 4)}, {block}),
            "invalid GGUF alignment");
    rejects("lone split part", gguf::file({gguf::uint32Key("split.count", 3)}, {block}),
            "the GGUF's split.count does not match its 1 file");
    rejects("duplicate key",
            gguf::file({gguf::uint32Key("fixture.block_count", 2), gguf::stringKey("fixture.block_count", "2")}, {}),
            "duplicate GGUF metadata key: fixture.block_count");
    rejects("duplicate array key",
            gguf::file({gguf::int32ArrayKey("fixture.widths", {1}), gguf::int32ArrayKey("fixture.widths", {2})}, {}),
            "duplicate GGUF metadata key: fixture.widths");
    rejects("overflowing array size", emptyUint64Array(uint64_t{1} << 62), overflow);
    rejects("truncated array", emptyUint64Array(100), "GGUF header is truncated");
    gguf::Bytes nested;
    for (int i = 0; i < 18; ++i) {
      gguf::append(nested, gguf::kArray);
      gguf::append<uint64_t>(nested, 1);
    }
    rejects("excessive nesting", array(nested), "nesting is too deep");
    checkSplit(directory.path());
    checkMetadataPart(directory.path());
    checkTable(directory.path());
    std::cout << "GGUF parser bounds tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
