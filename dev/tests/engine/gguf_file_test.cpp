#include "AllocationFailure.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "model/GgufFile.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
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

void checkTypeTraitsTable() {
  for (const auto &[id, traits] : splash::model::kGgmlTypes) {
    const auto *found = splash::model::ggmlTypeTraits(id);
    require(found && std::string_view(found->name) == traits.name && found->blockElements == traits.blockElements &&
                found->blockBytes == traits.blockBytes,
            "ggmlTypeTraits lookup mismatch for id " + std::to_string(id));
  }
  for (uint32_t missing : std::array<uint32_t, 7>{4, 5, 31, 43, 141, 143, std::numeric_limits<uint32_t>::max()})
    require(splash::model::ggmlTypeTraits(missing) == nullptr, "ggmlTypeTraits accepted unknown id");
}

void checkLargeSkippedStringsAndHashIndex(const std::filesystem::path &directory) {
  const auto path = directory / "large-skipped-strings.gguf";
  // A vocabulary's length of skipped strings, one wider than 64 KiB, then 512 tensors. The array ends inside the
  // header's first chunk, which checkStringArraysAcrossChunkEnds lays one across; the tensor table runs past it.
  std::vector<std::string> skipped;
  skipped.reserve(6002);
  for (size_t i = 0; i < 6000; ++i) skipped.push_back("tok_" + std::to_string(i) + "_payload_abcdef");
  skipped.push_back(std::string(70000, 'x'));
  skipped.push_back("final_token");
  std::vector<gguf::Tensor> tensors;
  tensors.reserve(512);
  for (uint32_t i = 0; i < 512; ++i) {
    tensors.push_back(filled("blk." + std::to_string(i / 8) + ".w" + std::to_string(i % 8) + ".weight", 8,
                             static_cast<uint8_t>((i * 17 + 3) & 0xff)));
  }
  const std::vector<gguf::Key> keys{gguf::stringKey("general.architecture", "fixture"),
                                    gguf::stringArrayKey("tokenizer.ggml.tokens", skipped)};
  splash::test::writeFile(path, gguf::file(keys, tensors));
  splash::model::WeightSource source(path);
  const splash::model::GgufFile file(source);
  // The keys alone are as long as the file is up to its tensor table.
  require(gguf::file(keys, {}).size() < splash::model::detail::kHeaderFirstChunkBytes &&
              source.dataOffset() > splash::model::detail::kHeaderFirstChunkBytes,
          "the large skipped string array must end inside the first chunk, and the tensor table past it");
  require(file.tensors().size() == tensors.size(), "tensor count changed after large skipped string array");
  for (const gguf::Tensor &expected : tensors) {
    const splash::model::GgufTensor *found = file.find(expected.name);
    require(found != nullptr && found->bytes == expected.data.size(), "hash lookup missed tensor " + expected.name);
    gguf::Bytes read(found->bytes);
    file.source().readData(found->offset, read);
    require(read == expected.data, "tensor payload shifted after large skipped string array: " + expected.name);
  }
  for (uint32_t i = 0; i < 128; ++i) {
    require(file.find("blk.999.missing_" + std::to_string(i)) == nullptr, "hash lookup returned phantom tensor");
  }
}

constexpr std::string_view kSkippedArray = "tokenizer.ggml.tokens";

// Where the elements of a string array under kSkippedArray begin, in a file whose keys ahead of it are `keys`.
uint64_t stringArrayBegin(std::vector<gguf::Key> keys) {
  keys.push_back(gguf::stringArrayKey(std::string(kSkippedArray), {}));
  return gguf::file(keys, {}).size();
}

// A string array under kSkippedArray whose elements begin at `begin` in their file: strings up to `lengthAt`, where the
// length field of one of `payload` bytes begins, and `trailing` short ones behind it. The strings are of nonzero bytes,
// which a reader that lost its place does not take for the lengths of empty strings.
gguf::Key stringArrayAcross(uint64_t begin, uint64_t lengthAt, uint64_t payload, uint64_t trailing) {
  gguf::Bytes elements;
  uint64_t count = 0;
  const auto element = [&](uint64_t bytes, uint8_t fill) {
    gguf::append(elements, bytes);
    elements.insert(elements.end(), static_cast<size_t>(bytes), fill);
    ++count;
  };
  require(lengthAt >= begin && (lengthAt == begin || lengthAt - begin >= sizeof(uint64_t)),
          "no room for the strings ahead of the one laid across");
  // Each string ahead takes its length field and up to 4 KiB, and leaves nothing or room for another's field.
  for (uint64_t ahead = lengthAt - begin; ahead;) {
    uint64_t take = std::min<uint64_t>(ahead, sizeof(uint64_t) + 4096);
    if (ahead != take && ahead - take < sizeof(uint64_t)) take -= sizeof(uint64_t);
    element(take - sizeof(uint64_t), 0xee);
    ahead -= take;
  }
  element(payload, 0xff);
  for (uint64_t i = 0; i < trailing; ++i) element(5 + i, 0xdd);
  gguf::Key key{std::string(kSkippedArray), gguf::kArray, {}};
  gguf::append(key.value, gguf::kString);
  gguf::append(key.value, count);
  key.value.insert(key.value.end(), elements.begin(), elements.end());
  return key;
}

// A skipped string array lies across the end of a header's first chunk, in a first file and in a later split part. The
// length field of one string begins from 16 bytes ahead of the chunk's end up to at it: 1 to 7 bytes ahead the field
// lies across the end, 9 and more the string does when it is wide enough, and at 0 and 8 one of them begins there. The
// string is the array's last or not, and one is wider than any chunk. What is read behind a reader that lost its place
// is other bytes: the key and the tensors of a first file, the split keys and the tensors of a later part.
void checkStringArraysAcrossChunkEnds(const std::filesystem::path &directory) {
  namespace detail = splash::model::detail;
  constexpr uint32_t kAfter = 0xc0ffee;
  const std::vector<gguf::Tensor> first{filled("a", 8, 0xa1), filled("b", 16, 0xb2)},
      second{filled("c", 8, 0xc3), filled("d", 24, 0xd4)};
  const std::filesystem::path alone = directory / "across.gguf";
  const std::vector<std::filesystem::path> parts{directory / "across-00001-of-00002.gguf",
                                                 directory / "across-00002-of-00002.gguf"};
  const gguf::Key architecture = gguf::stringKey("general.architecture", "fixture");
  splash::test::writeFile(parts[0], part({architecture}, 0, 2, 4, first));
  // Whether each tensor is found in its part and read from that part's data, which begins where the header ended.
  const auto holds = [](const splash::model::GgufFile &file, uint32_t number, const std::vector<gguf::Tensor> &held) {
    for (const gguf::Tensor &expected : held) {
      const splash::model::GgufTensor *tensor = file.find(expected.name);
      if (!tensor || tensor->file != number || tensor->bytes != expected.data.size()) return false;
      gguf::Bytes read(tensor->bytes);
      file.source(number).readData(tensor->offset, read);
      if (read != expected.data) return false;
    }
    return true;
  };
  const auto across = [&](bool later, uint64_t before, uint64_t payload, uint64_t trailing) {
    const uint64_t chunk = later ? detail::kHeaderSplitChunkBytes : detail::kHeaderFirstChunkBytes;
    const uint64_t lengthAt = chunk - before;
    const std::string where = std::string(later ? "a later split part" : "a first file") + "'s skipped string of " +
                              std::to_string(payload) + " bytes, " + std::to_string(trailing) + " behind it, " +
                              std::to_string(before) + " bytes ahead of the first chunk's end";
    std::vector<gguf::Key> keys;
    if (!later) keys.push_back(architecture);
    keys.push_back(stringArrayAcross(stringArrayBegin(keys), lengthAt, payload, trailing));
    if (!later) keys.push_back(gguf::uint32Key("fixture.after", kAfter));
    const gguf::Bytes bytes = later ? part(keys, 1, 2, 4, second) : gguf::file(keys, first);
    // The file holds the string's length field where this laid it, and more than the chunk.
    uint64_t length = ~payload;
    if (lengthAt + sizeof length <= bytes.size()) std::memcpy(&length, bytes.data() + lengthAt, sizeof length);
    require(length == payload && bytes.size() > chunk, where + " is not laid there");
    splash::test::writeFile(later ? parts[1] : alone, bytes);
    try {
      if (later) {
        const splash::model::OpenGguf split(parts);
        require(split.file().tensors().size() == first.size() + second.size() && holds(split.file(), 0, first) &&
                    holds(split.file(), 1, second),
                "the tensors behind it changed");
      } else {
        splash::model::WeightSource source(alone);
        const splash::model::GgufFile file(source);
        const splash::model::GgufMetadata &metadata = file.metadata();
        require(metadata.architecture() == "fixture" && metadata.unsignedValue("fixture.after") == kAfter &&
                    file.tensors().size() == first.size() && holds(file, 0, first),
                "the key or the tensors behind it changed");
      }
    } catch (const std::exception &error) {
      throw std::runtime_error(where + ": " + error.what());
    }
  };
  for (const bool later : {false, true}) {
    for (uint64_t before = 0; before <= 16; ++before)
      for (const uint64_t payload : {0, 1, 9, 4096})
        for (const uint64_t trailing : {0, 3}) across(later, before, payload, trailing);
    // A string wider than any chunk, behind a length field that lay across the end and as the string that did: the
    // reader goes on past the chunk that would have followed.
    for (const uint64_t before : {4, 12}) across(later, before, detail::kHeaderWidestChunkBytes + 4096, 3);
  }
}

void checkParallelSplitAndDeterminism(const std::filesystem::path &directory) {
  constexpr uint16_t kParts = 4;
  constexpr uint32_t kPerPart = 32;
  std::vector<std::filesystem::path> paths;
  std::vector<std::vector<gguf::Tensor>> partTensors(kParts);
  for (uint16_t p = 0; p < kParts; ++p) {
    paths.push_back(directory / ("p4-" + std::to_string(p) + ".gguf"));
    for (uint32_t i = 0; i < kPerPart; ++i) {
      partTensors[p].push_back(filled("p" + std::to_string(p) + ".t" + std::to_string(i), 8,
                                      static_cast<uint8_t>(p * 40 + i + 1)));
    }
    std::vector<gguf::Key> keys;
    if (p == 0) keys.push_back(gguf::stringKey("general.architecture", "fixture"));
    splash::test::writeFile(paths[p], part(std::move(keys), p, kParts, int32_t(kParts * kPerPart), partTensors[p]));
  }
  {
    const splash::model::OpenGguf split(paths);
    const splash::model::GgufFile &file = split.file();
    require(file.tensors().size() == kParts * kPerPart, "4-part parallel split tensor count mismatch");
    for (uint16_t p = 0; p < kParts; ++p) {
      for (const gguf::Tensor &expected : partTensors[p]) {
        const splash::model::GgufTensor &tensor = file.require(expected.name);
        gguf::Bytes read(tensor.bytes);
        file.source(tensor.file).readData(tensor.offset, read);
        require(tensor.file == p && read == expected.data, "4-part parallel split data mismatch: " + expected.name);
      }
    }
  }
  // Deterministic error order: part 2 out-of-order, part 3 truncated -> must report part 2 error.
  splash::test::writeFile(paths[2], part({}, 99, kParts, int32_t(kParts * kPerPart), partTensors[2]));
  splash::test::writeFile(paths[3], gguf::Bytes{'G', 'G', 'U', 'F'});
  splash::test::rejects([&] { splash::model::OpenGguf bad(paths); },
                        "GGUF split file is out of order: " + paths[2].string(),
                        "parallel split did not report errors in deterministic part order");

  // Null WeightSource pointer in span must be rejected cleanly.
  splash::model::WeightSource validSource(paths[0]);
  std::array<splash::model::WeightSource *, 2> withNull{&validSource, nullptr};
  splash::test::rejects([&] { splash::model::GgufFile bad(withNull); }, "GGUF source is null",
                        "accepted null WeightSource pointer");
}

// Each allocation of the thread that opens a split GGUF fails in turn, those that start a header worker among them:
// starting a std::thread allocates on the thread that starts it. Every failure leaves the open as that failure, once
// the workers that had started have ended, where a std::thread left joinable would have ended the process; the same
// sources then open whole. The five later parts take four workers beside the opening thread on a Mac of five cores or
// more; one of fewer than three starts at most one, and has none running beside a worker that cannot start.
void checkWorkerLaunchFailure(const std::filesystem::path &directory) {
  constexpr uint16_t kParts = 6;
  constexpr uint32_t kPerPart = 4;
  std::vector<std::filesystem::path> paths;
  std::vector<std::vector<gguf::Tensor>> partTensors(kParts);
  for (uint16_t p = 0; p < kParts; ++p) {
    paths.push_back(directory / ("launch-" + std::to_string(p) + ".gguf"));
    for (uint32_t i = 0; i < kPerPart; ++i) {
      partTensors[p].push_back(filled("p" + std::to_string(p) + ".t" + std::to_string(i), 8,
                                      static_cast<uint8_t>(p * 16 + i + 1)));
    }
    std::vector<gguf::Key> keys;
    if (p == 0) keys.push_back(gguf::stringKey("general.architecture", "fixture"));
    splash::test::writeFile(paths[p], part(std::move(keys), p, kParts, int32_t(kParts * kPerPart), partTensors[p]));
  }
  std::deque<splash::model::WeightSource> opened;
  std::vector<splash::model::WeightSource *> sources;
  for (const std::filesystem::path &path : paths) sources.push_back(&opened.emplace_back(path));
  for (int failure = 0;; ++failure) {
    require(failure < 4096, "the open of a split GGUF never ran out of allocations to fail");
    allocationFailureAfter = failure;
    try {
      const splash::model::GgufFile file(sources);
      // -1 once an allocation failed: this open made fewer than `failure` of them.
      const bool failed = allocationFailureAfter == -1;
      allocationFailureAfter = -1;
      require(!failed, "a split GGUF opened though an allocation of its open failed");
      require(failure > 0 && file.tensors().size() == size_t{kParts} * kPerPart,
              "a split GGUF did not open whole after the opens that failed");
      for (uint16_t p = 0; p < kParts; ++p) {
        for (const gguf::Tensor &expected : partTensors[p]) {
          const splash::model::GgufTensor &tensor = file.require(expected.name);
          gguf::Bytes read(tensor.bytes);
          file.source(tensor.file).readData(tensor.offset, read);
          require(tensor.file == p && read == expected.data,
                  "split data mismatch after the opens that failed: " + expected.name);
        }
      }
      return;
    } catch (const std::bad_alloc &) {
      allocationFailureAfter = -1;
    }
  }
}

void checkAdversarialTruncatedCounts(const std::filesystem::path &directory) {
  const auto path = directory / "adversarial.gguf";
  const auto rejects = [&](const char *name, const gguf::Bytes &data, std::string_view expected) {
    splash::test::writeFile(path, data);
    splash::test::rejects([&] {
      splash::model::WeightSource source(path);
      splash::model::GgufFile file(source);
    }, expected, std::string("accepted invalid GGUF: ") + name);
  };
  // Huge kString array count on tiny file.
  {
    gguf::Bytes val;
    gguf::append(val, gguf::kString);
    gguf::append<uint64_t>(val, uint64_t{1} << 60);
    rejects("huge skipped string count", array(val), "GGUF header is truncated");
  }
  // Huge nested kArray count on tiny file.
  {
    gguf::Bytes val;
    gguf::append(val, gguf::kArray);
    gguf::append<uint64_t>(val, uint64_t{1} << 60);
    rejects("huge nested array count", array(val), "GGUF header is truncated");
  }
  // Overflowing string length inside skipped string array (UINT64_MAX).
  {
    gguf::Bytes val;
    gguf::append(val, gguf::kString);
    gguf::append<uint64_t>(val, 1);
    gguf::append<uint64_t>(val, std::numeric_limits<uint64_t>::max());
    rejects("UINT64_MAX skipped string length", array(val), "GGUF header is truncated");
  }
  // Truncated rotation sign array claiming 1M entries on tiny file (must not reserve 8 MiB).
  {
    gguf::Bytes val;
    gguf::append(val, gguf::kInt32);
    gguf::append<uint64_t>(val, uint64_t{1} << 20);
    rejects("truncated rotation sign_values", gguf::file({{"prism.hadamard.sign_values", gguf::kArray, val}}, {}),
            "GGUF header is truncated");
  }
  // Truncated rotation string array claiming 1M entries on tiny file.
  {
    gguf::Bytes val;
    gguf::append(val, gguf::kString);
    gguf::append<uint64_t>(val, uint64_t{1} << 20);
    rejects("truncated rotation weight_names", gguf::file({{"prism.hadamard.weight_names", gguf::kArray, val}}, {}),
            "GGUF header is truncated");
  }
  // Truncated header claiming 16000 tensors or 16000 keys on tiny 24-byte file.
  {
    gguf::Bytes hdr{'G', 'G', 'U', 'F'};
    gguf::append<uint32_t>(hdr, 3);
    gguf::append<uint64_t>(hdr, 16000);
    gguf::append<uint64_t>(hdr, 0);
    rejects("truncated 16000 tensorCount", hdr, "GGUF header is truncated");
  }
  {
    gguf::Bytes hdr{'G', 'G', 'U', 'F'};
    gguf::append<uint32_t>(hdr, 3);
    gguf::append<uint64_t>(hdr, 0);
    gguf::append<uint64_t>(hdr, 16000);
    rejects("truncated 16000 keyCount", hdr, "GGUF header is truncated");
  }
  // Tail-part tensor-level diagnostic precedence: duplicate tensor prefix in a tail part must surface before
  // subsequent invalid rank, unknown ggml type, truncated payload, or later-part errors (both 2-part and 4-part).
  for (const uint16_t partCount : {uint16_t{2}, uint16_t{4}}) {
    std::vector<std::filesystem::path> paths;
    for (uint16_t p = 0; p < partCount; ++p)
      paths.push_back(directory / ("dup-prec-" + std::to_string(partCount) + "-part" + std::to_string(p) + ".gguf"));
    splash::test::writeFile(paths[0],
                            part({gguf::stringKey("general.architecture", "fixture")}, 0, partCount, 4,
                                 {filled("a", 8, 0xa1)}));
    for (uint16_t p = 2; p < partCount; ++p)
      splash::test::writeFile(paths[p], std::string_view("GGUF")); // damaged later parts
    const std::string expectedDup = "duplicate GGUF tensor: a: " + paths[1].string();

    // 1. Duplicate "a" followed by invalid rank (5D tensor).
    splash::test::writeFile(
        paths[1], part({}, 1, partCount, 4, {filled("a", 8, 0xa1), {"bad_rank", {1, 1, 1, 1, 1}, kF32, gguf::Bytes(4)}}));
    splash::test::rejects([&] { splash::model::OpenGguf split(paths); }, expectedDup,
                          "tail duplicate lost precedence to later invalid rank");

    // 2. Duplicate "a" followed by unknown ggml type (999).
    splash::test::writeFile(paths[1],
                            part({}, 1, partCount, 4, {filled("a", 8, 0xa1), {"bad_type", {8}, 999u, gguf::Bytes(32)}}));
    splash::test::rejects([&] { splash::model::OpenGguf split(paths); }, expectedDup,
                          "tail duplicate lost precedence to later unknown ggml type");

    // 3. Duplicate "a" followed by truncated payload in the same tail part (and damaged later parts in 4-part mode).
    gguf::Bytes truncatedTail = part({}, 1, partCount, 4, {filled("a", 8, 0xa1), filled("b", 16, 0xb2)});
    truncatedTail.pop_back();
    splash::test::writeFile(paths[1], truncatedTail);
    splash::test::rejects([&] { splash::model::OpenGguf split(paths); }, expectedDup,
                          "tail duplicate lost precedence to truncated payload");

    // 4. Intra-part duplicate "dup" inside tail part 1 followed by truncated payload.
    gguf::Bytes intraDupTail = part({}, 1, partCount, 4, {filled("dup", 8, 0xd1), filled("dup", 8, 0xd2)});
    intraDupTail.pop_back();
    splash::test::writeFile(paths[1], intraDupTail);
    splash::test::rejects([&] { splash::model::OpenGguf split(paths); },
                          "duplicate GGUF tensor: dup: " + paths[1].string(),
                          "intra-part tail duplicate lost precedence to truncated payload");

    // 5. Inflated tensorCount with intact duplicate tensor header prefix (truncated immediately after the prefix):
    // must report the duplicate tensor (cross-part "a" and intra-part "dup"), and report truncation once renamed.
    const auto makeInflatedTensorHeader = [&](uint64_t claimedTensors, std::initializer_list<std::string_view> names) {
      gguf::Bytes raw{'G', 'G', 'U', 'F'};
      gguf::append<uint32_t>(raw, 3);
      gguf::append<uint64_t>(raw, claimedTensors);
      gguf::append<uint64_t>(raw, 1); // 1 metadata key: split.no = 1
      gguf::append<uint64_t>(raw, 8);
      raw.insert(raw.end(), {'s', 'p', 'l', 'i', 't', '.', 'n', 'o'});
      gguf::append<uint32_t>(raw, gguf::kUint16);
      gguf::append<uint16_t>(raw, 1);
      for (const std::string_view nm : names) {
        gguf::append<uint64_t>(raw, nm.size());
        raw.insert(raw.end(), nm.begin(), nm.end());
        gguf::append<uint32_t>(raw, 1); // 1D
        gguf::append<uint64_t>(raw, 8); // dim0 = 8
        gguf::append<uint32_t>(raw, kF32);
        gguf::append<uint64_t>(raw, 0); // offset = 0
      }
      return raw; // ends right after the intact tensor header prefix; remaining claimed tensors are missing
    };
    splash::test::writeFile(paths[1], makeInflatedTensorHeader(5, {"a"}));
    splash::test::rejects([&] { splash::model::OpenGguf split(paths); }, expectedDup,
                          "inflated tensorCount hid intact cross-part duplicate tensor prefix");
    splash::test::writeFile(paths[1], makeInflatedTensorHeader(5, {"dup", "dup"}));
    splash::test::rejects([&] { splash::model::OpenGguf split(paths); },
                          "duplicate GGUF tensor: dup: " + paths[1].string(),
                          "inflated tensorCount hid intact intra-part duplicate tensor prefix");
    splash::test::writeFile(paths[1], makeInflatedTensorHeader(5, {"unique_ok"}));
    splash::test::rejects([&] { splash::model::OpenGguf split(paths); },
                          "GGUF header is truncated: " + paths[1].string(),
                          "positive control with unique prefix did not report truncated tensor header");

    // 6. Inflated keyCount with intact duplicate metadata key prefix must report duplicate key before truncation.
    {
      gguf::Bytes raw{'G', 'G', 'U', 'F'};
      gguf::append<uint32_t>(raw, 3);
      gguf::append<uint64_t>(raw, 0);
      gguf::append<uint64_t>(raw, 10); // claims 10 keys, holds only 2 duplicate "k" keys
      for (int k = 0; k < 2; ++k) {
        gguf::append<uint64_t>(raw, 1);
        raw.push_back('k');
        gguf::append<uint32_t>(raw, gguf::kUint32);
        gguf::append<uint32_t>(raw, 1u);
      }
      splash::test::writeFile(paths[1], raw);
      splash::test::rejects([&] { splash::model::OpenGguf split(paths); },
                            "duplicate GGUF metadata key: k: " + paths[1].string(),
                            "inflated keyCount hid intact duplicate metadata key prefix");
    }
  }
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
    checkTypeTraitsTable();
    checkLargeSkippedStringsAndHashIndex(directory.path());
    checkStringArraysAcrossChunkEnds(directory.path());
    checkParallelSplitAndDeterminism(directory.path());
    checkWorkerLaunchFailure(directory.path());
    checkAdversarialTruncatedCounts(directory.path());
    std::cout << "GGUF parser bounds tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
