// An ec_dump shard (model/MtpDump.hpp) of a tiny synthetic model: a KV layout
// of Gemma 4's shape in small (two windowed layers in a window unit of two
// pages, one full layer stored as a view of one head of 16 in slots of two
// heads of 8), 70 prompt positions over three pages each placed on its own
// physical page, rows of a hidden of 6 and logits of a vocabulary of 50. The
// shard's records must hold each position's values as written, its K/V read
// back through the right page and slot, INT8 dequantized and BF16 as stored;
// a position written twice counts once; the shard refuses what does not fit.
// With --write <path> it also leaves the INT8 shard at <path> for
// run_mtp_dump.py, which reads it with dev/tools/mtp_shard.py.

#include "Bfloat16.hpp"
#include "HostKvPages.hpp"
#include "TestChecks.hpp"
#include "metal/abi/KvExtent.h"
#include "model/MtpDump.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash;
using splash::test::rejects;
using splash::test::require;

namespace {

constexpr uint32_t kPositions = 70;
constexpr uint32_t kHidden = 6;
constexpr uint32_t kVocabulary = 50;
constexpr uint32_t kSlidingLayer = 1;
constexpr uint32_t kFullLayer = 2;
// Each logical page's physical page: its base page (the full layer's) and its
// window unit's second page (the last sliding layer's).
const std::vector<uint32_t> kFullPages{5, 1, 9};
const std::vector<uint32_t> kSlidingPages{7, 3, 11};

kv::Layout layout(kv::Format format) {
  kv::Layout result{.attentionLayers = 3, .kvHeads = 2, .headDimension = 8, .format = format};
  result.windowTokens = 64;
  result.windowedLayers = 0b011;
  result.baseKvHeads = 1;
  result.baseHeadDimension = 16;
  require(result.valid(), "the synthetic layout is valid");
  require(result.blockPage(kSlidingLayer) == 2 && result.blockPage(kFullLayer) == 0,
          "the synthetic layout keeps its layers where the test places them");
  return result;
}

// The values the synthetic model stores, as run_mtp_dump.py computes them:
// small integers times a power of two, exact in BF16 and in INT8 pages.
int keyCode(uint32_t layer, uint32_t position, uint32_t head, uint32_t dim) {
  return static_cast<int>((position * 3 + head * 5 + dim + layer) % 17) - 8;
}
int valueCode(uint32_t layer, uint32_t position, uint32_t head, uint32_t dim) {
  return static_cast<int>((position + head * 7 + dim * 2 + layer) % 19) - 9;
}
float keyScale(uint32_t head) { return 0.25F * static_cast<float>(head + 1); }
float valueScale(uint32_t head) { return 0.125F * static_cast<float>(head + 1); }
float hiddenValue(uint32_t position, uint32_t i) { return static_cast<float>(position) + static_cast<float>(i) / 8.0F; }
float logitValue(uint32_t position, uint32_t token) { return static_cast<float>((token * 13 + position) % kVocabulary); }

void store(test::HostKvPages &pages, const kv::Layout &whole, uint32_t layer, uint32_t page, uint32_t position) {
  const kv::Layout l = whole.layerLayout(layer);
  const kv::SlotFormat::LayerSpans spans = pages.layerSpans(page, layer);
  const uint32_t token = position % kv::kPageTokens;
  const bool int8 = l.format == kv::Format::Int8;
  for (uint32_t head = 0; head < l.kvHeads; ++head) {
    if (int8) {
      const uint64_t scale = splash_kv_scale_element(head, token) * sizeof(float);
      const float k = keyScale(head), v = valueScale(head);
      std::memcpy(spans[SPLASH_KV_KEY_SCALES].data() + scale, &k, sizeof(float));
      std::memcpy(spans[SPLASH_KV_VALUE_SCALES].data() + scale, &v, sizeof(float));
    }
    for (uint32_t d = 0; d < l.headDimension; ++d) {
      const uint64_t key = splash_kv_key_element(head, token, d, l.headDimension);
      const uint64_t value = splash_kv_value_element(head, token, d, l.headDimension);
      const int k = keyCode(layer, position, head, d), v = valueCode(layer, position, head, d);
      if (int8) {
        spans[SPLASH_KV_KEYS][key] = static_cast<std::byte>(static_cast<int8_t>(k));
        spans[SPLASH_KV_VALUES][value] = static_cast<std::byte>(static_cast<int8_t>(v));
      } else {
        const uint16_t kb = roundBfloat16(static_cast<float>(k) * keyScale(head));
        const uint16_t vb = roundBfloat16(static_cast<float>(v) * valueScale(head));
        std::memcpy(spans[SPLASH_KV_KEYS].data() + key * 2, &kb, 2);
        std::memcpy(spans[SPLASH_KV_VALUES].data() + value * 2, &vb, 2);
      }
    }
  }
}

std::vector<uint16_t> expectedKv(const kv::Layout &whole, uint32_t layer, uint32_t position, bool keys) {
  const kv::Layout l = whole.layerLayout(layer);
  std::vector<uint16_t> result;
  for (uint32_t head = 0; head < l.kvHeads; ++head)
    for (uint32_t d = 0; d < l.headDimension; ++d)
      result.push_back(keys ? roundBfloat16(static_cast<float>(keyCode(layer, position, head, d)) * keyScale(head))
                            : roundBfloat16(static_cast<float>(valueCode(layer, position, head, d)) *
                                                   valueScale(head)));
  return result;
}

model::MtpDumpShape shape(const kv::Layout &whole) {
  const kv::Layout sliding = whole.layerLayout(kSlidingLayer), full = whole.layerLayout(kFullLayer);
  return {.hidden = kHidden,
          .slidingLayer = kSlidingLayer,
          .slidingHeads = sliding.kvHeads,
          .slidingDimension = sliding.headDimension,
          .fullLayer = kFullLayer,
          .fullHeads = full.kvHeads,
          .fullDimension = full.headDimension};
}

std::vector<uint32_t> tokens() {
  std::vector<uint32_t> result;
  for (uint32_t p = 0; p < kPositions; ++p) result.push_back(100 + p);
  return result;
}

// Writes the shard as a runtime would: its prompt in two chunks of rows,
// the second chunk given again (a resumed request's replay).
void writeShard(const std::filesystem::path &path, kv::Format format) {
  const kv::Layout whole = layout(format);
  test::HostKvPages pages(whole, 12);
  for (uint32_t p = 0; p < kPositions; ++p) {
    store(pages, whole, kSlidingLayer, kSlidingPages[p / kv::kPageTokens], p);
    store(pages, whole, kFullLayer, kFullPages[p / kv::kPageTokens], p);
  }
  const std::vector<uint32_t> prompt = tokens();
  model::MtpDumpShard shard(path, shape(whole), prompt,
                            {.model = "synthetic", .engine = "test", .kvFormat = std::string(kv::formatName(format))});
  const model::MtpDumpPages tables{.sliding = kSlidingPages, .full = kFullPages};
  const auto chunk = [&](uint32_t first, uint32_t rows) {
    std::vector<uint16_t> hidden;
    std::vector<float> logits;
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t i = 0; i < kHidden; ++i) hidden.push_back(roundBfloat16(hiddenValue(first + r, i)));
      for (uint32_t t = 0; t < kVocabulary; ++t) logits.push_back(logitValue(first + r, t));
    }
    model::writeMtpDumpRows(shard, pages, whole, tables, first, rows, hidden.data(), logits.data(), kVocabulary);
  };
  chunk(0, 40);
  // Its rows run past the prompt, as a chunk of a replay with generated
  // tokens may: those past it are not written.
  chunk(40, 34);
  chunk(40, 30);
  require(shard.written() == kPositions, "a position written twice counts once");
  rejects([&] { model::writeMtpDumpRows(shard, pages, whole, {.sliding = {7}, .full = {5}}, 33, 1, nullptr, nullptr, 0); },
          "page is not held", "a position past its page tables is refused");
  shard.finish();
  require(shard.finished(), "a finished shard closes");
}

template <class T> T at(const std::vector<char> &bytes, uint64_t offset) {
  T value;
  require(offset + sizeof(T) <= bytes.size(), "the shard holds the field");
  std::memcpy(&value, bytes.data() + offset, sizeof(T));
  return value;
}

void checkShard(const std::filesystem::path &path, kv::Format format) {
  std::ifstream in(path, std::ios::binary);
  const std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  require(bytes.size() > 32 && std::string(bytes.data(), 8) == "ECMTPDMP", "the shard starts with its magic");
  require(at<uint32_t>(bytes, 8) == model::MtpDumpShard::kVersion, "the shard names its version");
  const uint32_t headerBytes = at<uint32_t>(bytes, 12);
  const uint64_t data = at<uint64_t>(bytes, 16);
  require(at<uint64_t>(bytes, 24) == kPositions, "a finished shard counts its positions");
  require(data % 4096 == 0 && 32 + headerBytes <= data, "the records start aligned past the header");
  const std::string header(bytes.data() + 32, headerBytes);
  for (const char *expected : {"\"format\":\"ec-mtp-dump\"", "\"positions\":70", "\"tokens\":[100,101,",
                               "\"layers\":{\"sliding\":1,\"full\":2}", "\"model\":\"synthetic\""})
    require(header.find(expected) != std::string::npos, std::string("the header holds ") + expected);
  const kv::Layout whole = layout(format);
  const model::MtpDumpShape s = shape(whole);
  require(bytes.size() == data + kPositions * s.recordBytes(), "the shard holds a record a position");
  for (uint32_t p = 0; p < kPositions; ++p) {
    uint64_t offset = data + p * s.recordBytes();
    const auto field = [&](uint64_t count, uint64_t size) {
      const uint64_t begin = offset;
      offset += count * size;
      return begin;
    };
    const uint64_t hidden = field(kHidden, 2);
    for (uint32_t i = 0; i < kHidden; ++i)
      require(at<uint16_t>(bytes, hidden + 2 * i) == roundBfloat16(hiddenValue(p, i)), "hidden as written");
    for (const auto [layer, keys] : {std::pair{kSlidingLayer, true}, std::pair{kSlidingLayer, false},
                                     std::pair{kFullLayer, true}, std::pair{kFullLayer, false}}) {
      const std::vector<uint16_t> expected = expectedKv(whole, layer, p, keys);
      const uint64_t begin = field(expected.size(), 2);
      for (size_t i = 0; i < expected.size(); ++i)
        require(at<uint16_t>(bytes, begin + 2 * i) == expected[i],
                "K/V of position " + std::to_string(p) + " layer " + std::to_string(layer) + " element " +
                    std::to_string(i) + " as its page holds it");
    }
    const uint64_t ids = field(32, 4), values = field(32, 4);
    for (uint32_t rank = 0; rank < 32; ++rank) {
      const uint32_t id = at<uint32_t>(bytes, ids + 4 * rank);
      require(logitValue(p, id) == static_cast<float>(kVocabulary - 1 - rank), "the top logits are the highest");
      require(at<float>(bytes, values + 4 * rank) == logitValue(p, id), "a top logit's value is its token's");
    }
  }
}

void testTopLogits() {
  const std::vector<float> row{1.0F, 3.0F, 3.0F, -2.0F, std::nanf(""), 7.0F};
  std::vector<uint32_t> ids(3);
  std::vector<float> values(3);
  model::topMtpDumpLogits(row, ids, values);
  require(ids == std::vector<uint32_t>{5, 1, 2} && values == std::vector<float>{7.0F, 3.0F, 3.0F},
          "top logits highest first, the lower id first among equals, NaN last");
  std::vector<uint32_t> tooMany(7);
  std::vector<float> tooManyValues(7);
  rejects([&] { model::topMtpDumpLogits(row, tooMany, tooManyValues); }, "another count",
          "more top logits than the row holds are refused");
}

// The plain heap scan the block skip must equal (the scan of c1112323..53e4dfac).
void referenceTop(std::span<const float> row, std::span<uint32_t> ids, std::span<float> values) {
  const auto better = [&](uint32_t a, uint32_t b) {
    const float x = row[a], y = row[b];
    if (std::isnan(x) || std::isnan(y))
      return !std::isnan(x) && std::isnan(y);
    return x > y || (x == y && a < b);
  };
  std::vector<uint32_t> heap(ids.size());
  std::iota(heap.begin(), heap.end(), 0u);
  std::ranges::make_heap(heap, better);
  for (uint32_t id = static_cast<uint32_t>(ids.size()); id < row.size(); ++id) {
    if (!better(id, heap.front()))
      continue;
    std::ranges::pop_heap(heap, better);
    heap.back() = id;
    std::ranges::push_heap(heap, better);
  }
  std::ranges::sort(heap, better);
  for (size_t i = 0; i < ids.size(); ++i) {
    ids[i] = heap[i];
    values[i] = row[heap[i]];
  }
}

// Rows of Gemma 4's vocabulary as a keep-list head leaves them (about 30 % -inf), with ties, NaN, a row whose
// first values are NaN and the largest values late, and short rows: the block skip's top-32 equals the plain
// scan's on every one. Prints both scans' time a row, the host share of an ec_dump prefill (P68 cost).
void testTopLogitsBlocks() {
  std::mt19937 random(7);
  std::normal_distribution<float> logit(0.0F, 4.0F);
  std::uniform_real_distribution<float> unit(0.0F, 1.0F);
  constexpr uint32_t kRow = 262144, kRows = 24;
  std::vector<std::vector<float>> rows;
  for (uint32_t r = 0; r < kRows; ++r) {
    std::vector<float> row(r % 6 == 5 ? 100 + r : kRow);
    for (float &v : row) {
      const float u = unit(random);
      v = u < 0.3F ? -std::numeric_limits<float>::infinity() : std::round(std::clamp(logit(random), -30.0F, 30.0F) * (r % 3 ? 64.0F : 1.0F)) / 64.0F;
    }
    if (r % 4 == 1)
      for (uint32_t i = 0; i < 40; ++i) row[i * 7 % row.size()] = std::nanf("");
    if (r % 4 == 2) {
      std::fill_n(row.begin(), 32, std::nanf(""));
      for (uint32_t i = 0; i < 40; ++i) row[row.size() - 1 - i] = 29.0F;
    }
    rows.push_back(std::move(row));
  }
  std::vector<uint32_t> ids(32), want(32);
  std::vector<float> values(32), wantValues(32);
  double fast = 0, plain = 0;
  uint32_t timed = 0;
  for (const std::vector<float> &row : rows) {
    const auto t0 = std::chrono::steady_clock::now();
    model::topMtpDumpLogits(row, ids, values);
    const auto t1 = std::chrono::steady_clock::now();
    referenceTop(row, want, wantValues);
    const auto t2 = std::chrono::steady_clock::now();
    require(ids == want && std::memcmp(values.data(), wantValues.data(), values.size() * sizeof(float)) == 0,
            "the block skip's top logits equal the plain scan's");
    if (row.size() == kRow) {
      fast += std::chrono::duration<double, std::micro>(t1 - t0).count();
      plain += std::chrono::duration<double, std::micro>(t2 - t1).count();
      ++timed;
    }
  }
  // The batch over the cores: every row's top logits where topMtpDumpRows puts them.
  std::vector<float> batch;
  for (const std::vector<float> &row : rows)
    if (row.size() == kRow)
      batch.insert(batch.end(), row.begin(), row.end());
  const uint32_t batchRows = static_cast<uint32_t>(batch.size() / kRow);
  std::vector<uint32_t> batchIds(uint64_t{batchRows} * 32);
  std::vector<float> batchValues(batchIds.size());
  const auto b0 = std::chrono::steady_clock::now();
  model::topMtpDumpRows(batch.data(), batchRows, kRow, batchIds, batchValues);
  const double parallel = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - b0).count();
  for (uint32_t r = 0; r < batchRows; ++r) {
    referenceTop({batch.data() + uint64_t{r} * kRow, kRow}, want, wantValues);
    require(std::equal(want.begin(), want.end(), batchIds.begin() + r * 32) &&
                std::memcmp(wantValues.data(), batchValues.data() + r * 32, 32 * sizeof(float)) == 0,
            "a batch's rows' top logits equal the plain scan's");
  }
  rejects([&] { model::topMtpDumpRows(batch.data(), batchRows, kRow, std::span(batchIds).first(32), batchValues); },
          "another count", "a batch's top logits of another count are refused");
  std::cout << "mtp_dump_test: top-32 of a " << kRow << " row: block skip " << fast / timed << " us, plain scan "
            << plain / timed << " us (" << timed << " rows); a batch of " << batchRows << " rows over the cores "
            << parallel / batchRows << " us a row\n";
}

void testRefusals(const std::filesystem::path &directory) {
  const kv::Layout whole = layout(kv::Format::Int8);
  const std::vector<uint32_t> prompt = tokens();
  rejects([&] { model::MtpDumpShard(directory / "missing" / "x.mtpd", shape(whole), prompt, {}); }, "MTP dump open",
          "a shard in a directory that does not exist is refused");
  model::MtpDumpShard shard(directory / "short.mtpd", shape(whole), prompt, {});
  const std::vector<uint16_t> one(1);
  rejects([&] { shard.write(0, {.hidden = one}); }, "does not fit", "a record of another shape is refused");
  kv::Layout nvfp4 = whole;
  nvfp4.format = kv::Format::Nvfp4;
  std::vector<uint16_t> keys(16), values(16);
  test::HostKvPages pages(whole, 1);
  rejects([&] { model::readMtpDumpKv(pages.layerSpans(0, kFullLayer), nvfp4.layerLayout(kFullLayer), 0, keys, values); },
          "INT8 or BF16", "pages of another format are refused");
}

} // namespace

// A hidden-only shard (version 2) of listed positions: written as a runtime writes it, batches of rows of which
// only the listed are kept, one batch again; its header lists them and its records hold their hidden rows alone,
// in list order. Unlisted writes, positions not ascending or past the prompt, and a mode mismatch are refused.
const std::vector<uint32_t> kListed{0, 5, 31, 32, 63, 69};

void writeHiddenShard(const std::filesystem::path &path) {
  const std::vector<uint32_t> prompt = tokens();
  model::MtpDumpShard shard(path, {.hidden = kHidden, .hiddenOnly = true}, prompt,
                            {.model = "synthetic", .engine = "test", .kvFormat = "bf16"}, kListed);
  require(shard.records() == kListed.size() && shard.positions() == kPositions, "one record a listed position");
  require(shard.wants(1, 5) && !shard.wants(1, 4) && !shard.wants(33, 30) && shard.wants(33, 31),
          "a batch is wanted where it holds a listed position");
  const auto batch = [&](uint32_t first, uint32_t rows) {
    std::vector<uint16_t> hidden;
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t i = 0; i < kHidden; ++i) hidden.push_back(roundBfloat16(hiddenValue(first + r, i)));
    model::writeMtpDumpHidden(shard, first, rows, hidden.data());
  };
  batch(0, 64);
  batch(64, 6);
  batch(64, 6);
  require(shard.written() == kListed.size(), "a listed position written twice counts once");
  const uint16_t one = 0;
  rejects([&] { shard.write(6, {.hidden = std::span(&one, 1)}); }, "does not list",
          "a hidden-only shard refuses a position it does not list");
  shard.finish();
}

void checkHiddenShard(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  const std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  require(at<uint32_t>(bytes, 8) == model::MtpDumpShard::kHiddenVersion, "a hidden-only shard is version 2");
  const uint32_t headerBytes = at<uint32_t>(bytes, 12);
  const uint64_t data = at<uint64_t>(bytes, 16);
  require(at<uint64_t>(bytes, 24) == kListed.size(), "a finished hidden-only shard counts its records");
  const std::string header(bytes.data() + 32, headerBytes);
  for (const char *expected : {"\"version\":2", "\"positions\":6", "\"at\":[0,5,31,32,63,69]", "\"tokens\":[100,101,",
                               "\"fields\":[{\"name\":\"hidden\""})
    require(header.find(expected) != std::string::npos, std::string("the header holds ") + expected);
  require(header.find("top_ids") == std::string::npos, "a hidden-only shard holds no logits");
  require(bytes.size() == data + kListed.size() * kHidden * 2, "a record of its hidden alone a listed position");
  for (size_t index = 0; index < kListed.size(); ++index)
    for (uint32_t i = 0; i < kHidden; ++i)
      require(at<uint16_t>(bytes, data + (index * kHidden + i) * 2) ==
                  roundBfloat16(hiddenValue(kListed[index], i)),
              "the hidden row of listed position " + std::to_string(kListed[index]));
}

void testHiddenRefusals(const std::filesystem::path &directory) {
  const std::vector<uint32_t> prompt = tokens();
  const model::MtpDumpIdentity identity{.model = "m", .engine = "e", .kvFormat = "bf16"};
  for (const auto &[what, listed, hiddenOnly] :
       {std::tuple{"unsorted", std::vector<uint32_t>{3, 2}, true}, std::tuple{"repeated", std::vector<uint32_t>{2, 2}, true},
        std::tuple{"past the prompt", std::vector<uint32_t>{kPositions}, true},
        std::tuple{"unlisted hidden-only", std::vector<uint32_t>{}, true},
        std::tuple{"listed whole", std::vector<uint32_t>{1}, false}})
    rejects([&] {
      model::MtpDumpShape s{.hidden = kHidden, .slidingHeads = 1, .slidingDimension = 1, .fullHeads = 1,
                            .fullDimension = 1, .hiddenOnly = hiddenOnly};
      model::MtpDumpShard shard(directory / "refused.mtpd", s, prompt, identity, listed);
    }, "ascending prompt positions", std::string("a hidden-only shard ") + what + " is refused");
}

int main(int argc, char **argv) {
  try {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "splash-mtp-dump-test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    testTopLogits();
    testTopLogitsBlocks();
    for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
      const std::filesystem::path path = directory / (std::string(kv::formatName(format)) + ".mtpd");
      writeShard(path, format);
      checkShard(path, format);
    }
    testRefusals(directory);
    writeHiddenShard(directory / "hidden.mtpd");
    checkHiddenShard(directory / "hidden.mtpd");
    testHiddenRefusals(directory);
    std::filesystem::remove_all(directory);
    if (argc == 3 && std::string(argv[1]) == "--write") {
      writeShard(argv[2], kv::Format::Int8);
      writeHiddenShard(std::string(argv[2]) + ".hidden");
    } else if (argc != 1)
      throw std::invalid_argument("usage: mtp_dump_test [--write <shard>]");
  } catch (const std::exception &error) {
    std::cerr << "mtp_dump_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "mtp_dump_test: PASS\n";
  return 0;
}
