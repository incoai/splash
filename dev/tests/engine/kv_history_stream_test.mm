#include "TestAdmission.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestKvTier.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/KvHistoryStream.hpp"
#include "model/SpilledKvReads.hpp"
#include "ops/PageStorage.hpp"
#include "ops/PagedAttention.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace splash;
using metal::MetalBackend;
using metal::MetalBuffer;
using model::KvHistoryStream;
using model::KvPageSource;
using model::KvPageSources;
using model::KvStreamResult;
using test::rejects;
using test::require;
using test::sourcesOf;
using test::TestKvCopy;

constexpr uint32_t kExtentPages = 256, kLayers = 3;
// 80 pages of history, then two chunks of 10 pages each.
constexpr uint32_t kHistoryPages = 80, kPages = 100, kChunkPages = 10;

constexpr kv::Layout layoutOf(kv::Format format) {
  return {kLayers, 2, 256, format, 128, true, 0, 0, kv::Reads::SelectedBlocks};
}

std::vector<std::byte> layerBytes(const kv::PageStorage &storage, uint32_t page, uint32_t layer) {
  std::vector<std::byte> bytes;
  for (const std::span<std::byte> tensor : storage.layerSpans(page, layer))
    bytes.insert(bytes.end(), tensor.begin(), tensor.end());
  return bytes;
}

// Holds the reads of the copies that share it until it opens.
struct Gate final {
  void pass() {
    std::unique_lock lock(mutex);
    ++waiting;
    changed.notify_all();
    changed.wait(lock, [this] { return open; });
  }
  // Whether `reads` reads wait, within ten seconds.
  bool hold(uint32_t reads) {
    std::unique_lock lock(mutex);
    return changed.wait_for(lock, std::chrono::seconds(10), [&] { return waiting >= reads; });
  }
  void release() {
    {
      const std::lock_guard lock(mutex);
      open = true;
    }
    changed.notify_all();
  }

  std::mutex mutex;
  std::condition_variable changed;
  uint32_t waiting = 0;
  bool open = false;
};

class GatedKvCopy final : public TestKvCopy {
public:
  GatedKvCopy(std::vector<std::byte> content, std::shared_ptr<Gate> gate)
      : TestKvCopy(std::move(content)), gate_(std::move(gate)) {}

  std::optional<std::span<const std::byte>> readAt(uint64_t offset, uint64_t count,
                                                   std::span<std::byte> buffer) const noexcept override {
    gate_->pass();
    return TestKvCopy::readAt(offset, count, buffer);
  }

private:
  std::shared_ptr<Gate> gate_;
};

// From the fourth on each third history page is written only in its tier copy: the pool's bytes are overwritten and the
// table does not name it.
struct Sequence final {
  Sequence(MetalBackend &backend, kv::Layout layout)
      : layout(layout), pool(backend, test::admitAll, layout, 2 * kExtentPages, kExtentPages),
        table(test::sharedBuffer(backend, kPages * sizeof(SplashKvPage))) {
    std::mt19937 random(11);
    for (uint32_t extent = 0; extent < 2; ++extent)
      require(static_cast<bool>(pool.allocateExtent(extent)), "the pool's extents were refused");
    std::vector<KvPageSource> sources(kPages);
    for (uint32_t page = 0; page < kPages; ++page) {
      pages.push_back(page * 5 % (2 * kExtentPages));
      for (const std::span<std::byte> tensor : pool.spans(pages.back()))
        for (std::byte &byte : tensor) byte = std::byte(random());
      expected.emplace_back();
      for (uint32_t layer = 0; layer < kLayers; ++layer)
        expected.back().push_back(layerBytes(pool, pages.back(), layer));
    }
    pool.writeEntries(pages, 0, table);
    const kv::SlotFormat format(layout);
    for (uint32_t page = 4; page < kHistoryPages; ++page) {
      if (page % 3 == 0) continue;
      std::vector<std::byte> payload;
      for (const auto &span : format.transferSpans(pool, std::array<uint32_t, 1>{pages[page]}))
        payload.insert(payload.end(), span.begin(), span.end());
      copies.push_back(std::make_shared<TestKvCopy>(std::move(payload)));
      sources[page] = {1000 + page, copies.back()};
      for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer)
        for (const std::span<std::byte> tensor : pool.layerSpans(pages[page], layer))
          std::ranges::fill(tensor, std::byte{0x5a});
      static_cast<SplashKvPage *>(table.contents())[page] = SPLASH_KV_PAGE_ABSENT;
    }
    this->sources = sourcesOf(sources);
  }

  kv::Layout layout;
  kv::PageStorage pool;
  MetalBuffer table;
  std::vector<uint32_t> pages;
  // Before the pool's K/V of the Index pages was overwritten.
  std::vector<std::vector<std::vector<std::byte>>> expected;
  std::vector<std::shared_ptr<TestKvCopy>> copies;
  std::shared_ptr<const KvPageSources> sources;
};

KvHistoryStream makeStream(MetalBackend &backend, kv::Layout layout, uint32_t buffers,
                           metal::AllocationAdmission admission = test::admitAll) {
  return KvHistoryStream(backend, std::move(admission), layout, kExtentPages,
                         std::make_shared<model::SsdReaders>(8), kv::SlotFormat(layout), buffers);
}

// A pass over `layers`, each layer's staged pages copied to `readback` before its attention would read them.
metal::CommandGraph prefillGraph(KvHistoryStream &stream, const Sequence &sequence,
                                 const kv::PageStorage *readback = nullptr, const MetalBuffer &readbackTable = {},
                                 model::AttentionLayers layers = {0, kLayers}) {
  metal::CommandGraph graph;
  for (uint32_t layer = layers.first; layer < layers.end; ++layer) {
    const model::PrefillKv staged = stream.addLayer(graph, layer);
    for (uint32_t first = kHistoryPages; first < kPages; first += kChunkPages)
      stream.addChunk(graph, layer, first, kChunkPages);
    if (readback)
      ops::PagedAttention::addStageLayer(graph, staged.kv, staged.table, readback->layers()[layer], readbackTable,
                                         0, kPages, sequence.layout);
    stream.addLayerEnd(graph, layer);
  }
  return graph;
}

// What the stream's end says. Host steps hold the command's end until the reads its steps started have started.
KvStreamResult prefill(MetalBackend &backend, KvHistoryStream &stream, const Sequence &sequence,
                       const kv::PageStorage &readback, const MetalBuffer &readbackTable,
                       model::AttentionLayers layers = {0, kLayers}) {
  stream.begin(*sequence.sources, kPages, sequence.table, sequence.pool.layers(), layers);
  metal::CommandGraph graph = prefillGraph(stream, sequence, &readback, readbackTable, layers);
  graph.host([] {});
  ops::PagedAttention::addStageLayer(graph, sequence.pool.layers()[0], sequence.table, readback.layers()[0],
                                     readbackTable, 0, 1, sequence.layout);
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  return stream.end();
}

struct Readback final {
  Readback(MetalBackend &backend, kv::Layout layout)
      : storage(backend, test::admitAll, withoutIndex(layout), kExtentPages, kExtentPages),
        table(test::sharedBuffer(backend, kPages * sizeof(SplashKvPage))) {
    require(static_cast<bool>(storage.allocateExtent(0)), "the readback extent was refused");
    std::vector<uint32_t> pages(kPages);
    std::iota(pages.begin(), pages.end(), 0u);
    storage.writeEntries(pages, 0, table);
  }
  static kv::Layout withoutIndex(kv::Layout layout) {
    layout.indexDimension = 0;
    return layout;
  }

  kv::PageStorage storage;
  MetalBuffer table;
};

// Lists differ by layer and hold several blocks of a page, repeated entries, Full pages and the freshly appended page.
// A missed read must report its own block, not its place in the filtered list.
void stagesListedPages(MetalBackend &backend, kv::Format format, uint32_t buffers, uint32_t stride) {
  const kv::Layout layout = layoutOf(format);
  Sequence sequence(backend, layout);
  KvHistoryStream stream = makeStream(backend, layout, buffers);
  require(stream.reserve(kPages).granted(), "staging was refused");
  Readback out(backend, layout);
  const ops::AttentionBlocks lists{test::sharedBuffer(backend, 3 * stride * sizeof(uint32_t)),
                                   test::sharedBuffer(backend, 3 * sizeof(uint32_t)), stride, 1};
  sequence.copies[1]->failAll = true; // page 5 belongs to the other lane
  for (const bool fail : {true, false}) {
    sequence.copies[0]->failAll = fail; // page 4
    stream.begin(*sequence.sources, kPages, sequence.table, sequence.pool.layers(), {0, kLayers}, true);
    metal::CommandGraph graph;
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      graph.host([lists, layer, stride] {
        const auto entry = [](uint32_t page, uint32_t offset) {
          return ((page << SPLASH_ATTENTION_LOCATION_BLOCK_BITS | offset) << SPLASH_ATTENTION_BLOCK_ROW_BITS) | 1u;
        };
        const uint32_t page = 7 + 3 * layer;
        auto *blocks = static_cast<uint32_t *>(lists.lists.contents());
        auto *counts = static_cast<uint32_t *>(lists.counts.contents());
        counts[0] = 1;
        counts[1] = 3;
        counts[2] = 4;
        blocks[0] = entry(5, 0);
        blocks[stride] = entry(4, 1);
        blocks[stride + 1] = entry(4, 7);
        blocks[stride + 2] = entry(page, 2);
        blocks[stride + 3] = entry(5, 1); // past count
        blocks[2 * stride] = entry(0, 1);
        blocks[2 * stride + 1] = entry(page, 2);
        blocks[2 * stride + 2] = entry(page + 1, 7);
        blocks[2 * stride + 3] = entry(kPages - 1, 0);
      });
      const auto staged = stream.addLayer(graph, layer, lists, 2);
      stream.addChunk(graph, layer, kHistoryPages, kPages - kHistoryPages);
      ops::PagedAttention::addStageLayer(graph, staged.kv, staged.table, out.storage.layers()[layer], out.table, 0,
                                         kPages, layout);
      stream.addLayerEnd(graph, layer);
    }
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const auto result = stream.end();
    require(result.readBytes == kv::SlotFormat(layout).layerRange(0).bytes * kLayers * (fail ? 2 : 3),
            "a layer read beyond the pages of its lists");
    require(result.failures ==
                std::vector<model::KvReadFailure>(fail ? kLayers : 0, {0, (*sequence.sources)[4].block}),
            "a failed filtered read reported the wrong page");
    require(sequence.copies[1]->reads() == 0, "an unlisted page was read");
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (uint32_t page : {0u, 4u, 7 + 3 * layer, 8 + 3 * layer, kPages - 1}) {
        const auto bytes = layerBytes(out.storage, page, layer);
        require(fail && page == 4 ? std::ranges::all_of(bytes, [](std::byte b) { return b == std::byte{}; })
                                  : bytes == sequence.expected[page][layer],
                "a selected history page has the wrong contents");
      }
  }
  std::cout << "listed pages: " << kv::formatName(format) << ", " << buffers << " buffer(s) PASS\n";
}

void streams(MetalBackend &backend, kv::Format format, uint32_t buffers) {
  const kv::Layout layout = layoutOf(format);
  Sequence sequence(backend, layout);
  KvHistoryStream stream = makeStream(backend, layout, buffers);
  // holds() goes by whole extents.
  require(!stream.holds(1), "staging nothing reserved held a page");
  require(stream.reserve(kPages).granted() && stream.holds(kPages) && stream.holds(kExtentPages) &&
              !stream.holds(kExtentPages + 1) &&
              stream.stats().stagingBytes == uint64_t{buffers} * kExtentPages * layout.bytesPerLayerPage() &&
              stream.stats().buffers == buffers,
          "staging does not hold a sequence's pages in each buffer");
  kv::Layout readbackLayout = layout;
  readbackLayout.indexDimension = 0;
  kv::PageStorage readback(backend, test::admitAll, readbackLayout, kExtentPages, kExtentPages);
  require(static_cast<bool>(readback.allocateExtent(0)), "the readback extent was refused");
  const MetalBuffer readbackTable = test::sharedBuffer(backend, kPages * sizeof(SplashKvPage));
  std::vector<uint32_t> readbackPages(kPages);
  std::iota(readbackPages.begin(), readbackPages.end(), 0u);
  readback.writeEntries(readbackPages, 0, readbackTable);
  // A page that cannot be read fails in every layer.
  constexpr uint32_t kUnreadable = 11;
  const auto unreadable = std::ranges::find_if(
      sequence.copies, [&](const auto &copy) { return copy == (*sequence.sources)[kUnreadable].copy; });
  require(unreadable != sequence.copies.end(), "the unreadable page has no copy");
  const uint64_t unreadableBlock = (*sequence.sources)[kUnreadable].block;
  (*unreadable)->failAll = true;
  const KvStreamResult result = prefill(backend, stream, sequence, readback, readbackTable);
  for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer)
    for (uint32_t page = 0; page < kPages; ++page) {
      const std::vector<std::byte> staged = layerBytes(readback, page, layer);
      if (page == kUnreadable)
        require(std::ranges::all_of(staged, [](std::byte byte) { return byte == std::byte{0}; }),
                "a page that could not be read left bytes in staging");
      else
        require(staged == sequence.expected[page][layer],
                "a staged page differs from its pool page: layer " + std::to_string(layer) + ", page " +
                    std::to_string(page));
    }
  require(result.failures == std::vector<model::KvReadFailure>(kLayers, {0, unreadableBlock}),
          "a page that could not be read did not fail in every layer");
  const uint64_t index = sequence.copies.size();
  const model::KvHistoryStreamStats stats = stream.stats();
  require(stats.commands == 1 && stats.layers == kLayers && stats.pages == (index - 1) * kLayers &&
              stats.bytes == stats.pages * kv::SlotFormat(layout).layerRange(0).bytes && stats.wait.count == kLayers &&
              stats.read.count == kLayers && stats.read.totalMilliseconds > 0,
          "the stream's counts are off");
  for (const auto &copy : sequence.copies)
    require(copy->reads() == (copy == *unreadable ? 2 : 1) * kLayers,
            "a page was not read once a layer, twice on failure");
  // The next turn reuses staging.
  (*unreadable)->failAll = false;
  const KvStreamResult next = prefill(backend, stream, sequence, readback, readbackTable);
  require(next.failures.empty() && layerBytes(readback, kUnreadable, 2) == sequence.expected[kUnreadable][2] &&
              stream.stats().commands == 2,
          "a second command did not stream the history again");
  require(stream.releaseIdle() == stats.stagingBytes && stream.stats().stagingBytes == 0 &&
              !stream.holds(1),
          "an idle reclaim did not give staging back");
  std::cout << "kv_history_stream_test: " << kv::formatName(format) << ", " << buffers << " buffer"
            << (buffers == 1 ? "" : "s") << ", " << index << " pages read a layer PASS\n";
}

// Each pass starts its first layer's reads and none past its last layer's.
void passesStageWhatOneCommandStages(MetalBackend &backend, uint32_t buffers) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  Sequence sequence(backend, layout);
  KvHistoryStream stream = makeStream(backend, layout, buffers);
  require(stream.reserve(kPages).granted(), "staging was refused");
  const uint64_t pageBytes = kv::SlotFormat(layout).layerRange(0).bytes;
  const uint64_t index = sequence.copies.size();
  for (uint32_t split = 1; split < kLayers; ++split) {
    Readback readback(backend, layout);
    const model::KvHistoryStreamStats before = stream.stats();
    std::vector<uint64_t> reads;
    for (const auto &copy : sequence.copies) reads.push_back(copy->reads());
    for (const model::AttentionLayers pass :
         {model::AttentionLayers{0, split}, model::AttentionLayers{split, kLayers}}) {
      const model::KvHistoryStreamStats started = stream.stats();
      const KvStreamResult result = prefill(backend, stream, sequence, readback.storage, readback.table, pass);
      const model::KvHistoryStreamStats ended = stream.stats();
      require(result.failures.empty() && ended.layers - started.layers == pass.end - pass.first &&
                  ended.pages - started.pages == index * (pass.end - pass.first),
              "a pass over layers [" + std::to_string(pass.first) + ", " + std::to_string(pass.end) + ") with " +
                  std::to_string(buffers) + " buffers read other layers than its own");
      require(result.readBytes == (ended.pages - started.pages) * pageBytes &&
                  ended.bytes - started.bytes == result.readBytes,
              "a pass's read bytes are not its pages' records of a layer");
    }
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (uint32_t page = 0; page < kPages; ++page)
        require(layerBytes(readback.storage, page, layer) == sequence.expected[page][layer],
                "two passes staged other bytes than one command: layer " + std::to_string(layer) + ", page " +
                    std::to_string(page));
    for (size_t copy = 0; copy < sequence.copies.size(); ++copy)
      require(sequence.copies[copy]->reads() - reads[copy] == kLayers,
              "two passes read a page other than once a layer");
    require(stream.stats().commands == before.commands + 2, "two passes were not two commands");
  }
  stream.begin(*sequence.sources, kPages, sequence.table, sequence.pool.layers(), {1, 2});
  metal::CommandGraph outside;
  rejects([&] { static_cast<void>(stream.addLayer(outside, 0)); }, "outside its stream",
          "a pass staged a layer before its own");
  rejects([&] { static_cast<void>(stream.addLayer(outside, 2)); }, "outside its stream",
          "a pass staged a layer past its own");
  rejects([&] { stream.addChunk(outside, 2, kHistoryPages, kChunkPages); }, "outside its stream",
          "a pass staged a chunk of a layer past its own");
  static_cast<void>(stream.end());
  for (const model::AttentionLayers none : {model::AttentionLayers{1, 1}, model::AttentionLayers{2, kLayers + 1}})
    rejects([&] { stream.begin(*sequence.sources, kPages, sequence.table, sequence.pool.layers(), none); },
            "no layer or layers past", "a stream began over no layer or past the pool's");
  std::cout << "kv_history_stream_test: passes with " << buffers << " buffer" << (buffers == 1 ? "" : "s")
            << " PASS\n";
}

// Under one admission of every buffer's extents.
void reservesItsShortfall(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  uint64_t allocated = 0;
  uint32_t admissions = 0;
  const metal::AllocationAdmission counting = [&](uint64_t bytes, const std::function<void()> &allocate) {
    allocated += bytes;
    ++admissions;
    return test::admitAll(bytes, allocate);
  };
  KvHistoryStream stream = makeStream(backend, layout, 2, counting);
  for (const uint32_t pages : {1u, kExtentPages, kExtentPages + 1, 3 * kExtentPages}) {
    const uint64_t shortfall = stream.shortfallBytes(pages);
    allocated = 0;
    admissions = 0;
    require((shortfall == 0) == stream.holds(pages) && stream.reserve(pages).granted() && allocated == shortfall &&
                !stream.shortfallBytes(pages) && stream.holds(pages),
            "staging for " + std::to_string(pages) + " pages did not allocate its shortfall");
    require(admissions == (shortfall ? 1u : 0u), "staging for " + std::to_string(pages) + " pages took " +
                                                     std::to_string(admissions) + " admissions, not one of its shortfall");
  }
  require(stream.shortfallBytes(1) == 0 && stream.releaseIdle() &&
              stream.shortfallBytes(1) == 2 * kExtentPages * layout.bytesPerLayerPage(),
          "staging given back lacked other than an extent in each buffer");
  std::cout << "kv_history_stream_test: shortfall PASS\n";
}

void lifecycle(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  Sequence sequence(backend, layout);
  // Room for one buffer's extent of two: refused, it asked for both, which is what the ledger frees for.
  uint64_t room = kExtentPages * layout.bytesPerLayerPage();
  std::vector<uint64_t> asked;
  KvHistoryStream refused = makeStream(backend, layout, 2, [&](uint64_t bytes, const std::function<void()> &allocate) {
    asked.push_back(bytes);
    if (bytes > room) return metal::AllocationResult(metal::AllocationFailure::EngineBudget);
    room -= bytes;
    return test::admitAll(bytes, allocate);
  });
  const uint64_t shortfall = refused.shortfallBytes(kPages);
  const model::ModelMemoryAdmission admission = refused.reserve(kPages);
  require(!admission.granted() && admission.allocationFailure == metal::AllocationFailure::EngineBudget &&
              refused.stats().stagingBytes == 0,
          "refused staging kept an extent");
  require(!asked.empty() && asked.back() == shortfall,
          "refused staging asked its admission for " + std::to_string(asked.empty() ? 0 : asked.back()) +
              " bytes at once, not the " + std::to_string(shortfall) + " it lacks");
  rejects([&] { refused.begin(*sequence.sources, kPages, sequence.table, sequence.pool.layers(), {0, kLayers}); },
          "staging do not hold", "a stream began without staging for its pages");
  KvHistoryStream stream = makeStream(backend, layout, 1);
  require(stream.reserve(kPages).granted(), "staging was refused");
  // A command given up before it ran ends with its reads stopped, and the next begins.
  stream.begin(*sequence.sources, kPages, sequence.table, sequence.pool.layers(), {0, kLayers});
  rejects([&] { stream.begin(*sequence.sources, kPages, sequence.table, sequence.pool.layers(), {0, kLayers}); },
          "before the last command's ended", "a stream began twice");
  rejects([&] { static_cast<void>(stream.releaseIdle()); }, "while a command streams",
          "staging was released while a command streamed");
  metal::CommandGraph refusedChunks;
  rejects([&] { stream.addChunk(refusedChunks, 0, kPages - 5, kChunkPages); }, "past the command's pages",
          "a chunk past the command's pages was staged");
  rejects([&] { stream.addChunk(refusedChunks, 0, kHistoryPages - kChunkPages, kChunkPages); },
          "writes a page that holds only its index", "a prefill wrote an Index page");
  require(stream.end().failures.empty() && stream.end().failures.empty(), "a command given up failed a page");
  stream.begin(*sequence.sources, kPages, sequence.table, sequence.pool.layers(), {0, kLayers});
  require(stream.end().failures.empty(), "a stream did not begin again once the last ended");
  // A stream that goes with reads in flight drains them first.
  {
    KvHistoryStream going = makeStream(backend, layout, 2);
    require(going.reserve(kPages).granted(), "staging was refused");
    going.begin(*sequence.sources, kPages, sequence.table, sequence.pool.layers(), {0, kLayers});
  }
  for (const auto &copy : sequence.copies)
    require(copy->reads() <= 3, "a page was read past the commands that read it");
  std::cout << "kv_history_stream_test: lifecycle PASS\n";
}

// Nine reads wait at the gate, on eight readers and the host step's thread: end() leaves the others unread and returns
// once those nine ended.
void endsTheReadsOfACommandGivenUp(MetalBackend &backend, bool selective) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  Sequence sequence(backend, layout);
  const auto gate = std::make_shared<Gate>();
  std::vector<KvPageSource> pages(kPages);
  std::vector<std::shared_ptr<GatedKvCopy>> copies;
  for (uint32_t page = 0; page < kPages; ++page) {
    const KvPageSource &source = (*sequence.sources)[page];
    if (!source.indexed()) continue;
    copies.push_back(
        std::make_shared<GatedKvCopy>(static_cast<const TestKvCopy &>(*source.copy).bytes, gate));
    pages[page] = {source.block, copies.back()};
  }
  const std::shared_ptr<const KvPageSources> sources = sourcesOf(pages);
  KvHistoryStream stream = makeStream(backend, layout, 1);
  require(stream.reserve(kPages).granted(), "staging was refused");
  stream.begin(*sources, kPages, sequence.table, sequence.pool.layers(), {0, kLayers}, selective);
  const metal::CommandGraph graph = prefillGraph(stream, sequence);
  metal::CommandTicket command = backend.submitCommandAsync(graph.command());
  constexpr uint32_t kTaken = 9;
  const bool held = gate->hold(kTaken);
  std::thread opener([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    gate->release();
  });
  const KvStreamResult result = held ? stream.end() : KvStreamResult{};
  opener.join();
  static_cast<void>(command.wait());
  require(held, "the first layer's host step did not read with the readers");
  uint64_t reads = 0;
  for (const auto &copy : copies) reads += copy->reads();
  require(result.failures.empty() && reads == kTaken && stream.stats().pages == kTaken &&
              stream.stats().read.count == 0,
          "a command given up read past the reads its step had taken, or timed them");
  std::cout << "kv_history_stream_test: a command given up PASS\n";
}

// Sparse lists stay selective even when count * stride exceeds the spilled block count; at 75% of spilled pages,
// double-buffered runs switch later layers to overlapped full scans while single-buffered runs stay selective, and
// failures attribute to the exact block in both modes.
void adaptiveCrossoverAndSpilledReads(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  const uint64_t pageBytes = kv::SlotFormat(layout).layerRange(0).bytes;
  const uint32_t stride = kv::attentionListStride(512);
  const auto entry = [](uint32_t page, uint32_t offset) {
    return ((page << SPLASH_ATTENTION_LOCATION_BLOCK_BITS | offset) << SPLASH_ATTENTION_BLOCK_ROW_BITS) | 1u;
  };
  // Collect the 51 Index pages in order (51 * 3 = 153: 38 * 4 = 152 < 153 stays selective; 39 * 4 = 156 >= 153
  // triggers the crossover on 2 buffers).
  Sequence base(backend, layout);
  std::vector<uint32_t> indexPages;
  for (uint32_t page = 0; page < kHistoryPages; ++page)
    if ((*base.sources)[page].indexed()) indexPages.push_back(page);
  require(indexPages.size() == 51 && 2 * uint64_t{stride} > indexPages.size() * 8,
          "fixture needs 51 spilled pages and a stride larger than all spilled blocks");

  const auto runCase = [&](uint32_t buffers, size_t layer0Pages, bool expectFullAfter0) {
    Sequence sequence(backend, layout);
    // Page indexPages[0] is always listed on layer 0 only; page indexPages.back() is unlisted on every layer.
    const uint32_t listedFailPage = indexPages.front(), unlistedFailPage = indexPages.back();
    const uint32_t gatedPage = indexPages[indexPages.size() - 2]; // unlisted on every layer
    const auto gate = std::make_shared<Gate>();
    std::vector<KvPageSource> patched(kPages);
    std::shared_ptr<GatedKvCopy> gatedCopy;
    for (uint32_t page = 0; page < kPages; ++page) {
      patched[page] = (*sequence.sources)[page];
      if (page == gatedPage) {
        gatedCopy = std::make_shared<GatedKvCopy>(static_cast<const TestKvCopy &>(*patched[page].copy).bytes, gate);
        patched[page].copy = gatedCopy;
      }
    }
    const std::shared_ptr<const KvPageSources> sources = sourcesOf(patched);
    sequence.copies.front()->failAll = true; // listedFailPage (layer 0 selected)
    sequence.copies.back()->failAll = true;  // unlistedFailPage (never listed)

    KvHistoryStream stream = makeStream(backend, layout, buffers);
    require(stream.reserve(kPages).granted(), "staging was refused");
    Readback out(backend, layout);
    const ops::AttentionBlocks lists{test::sharedBuffer(backend, 2 * stride * sizeof(uint32_t)),
                                     test::sharedBuffer(backend, 2 * sizeof(uint32_t)), stride, 0};
    stream.begin(*sources, kPages, sequence.table, sequence.pool.layers(), {0, kLayers}, true);
    bool layer1Prefetched = false;
    metal::CommandGraph graph;
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      graph.host([lists, layer, layer0Pages, &indexPages, entry] {
        auto *blocks = static_cast<uint32_t *>(lists.lists.contents());
        auto *counts = static_cast<uint32_t *>(lists.counts.contents());
        const size_t pick = layer == 0 ? layer0Pages : 2;
        counts[0] = static_cast<uint32_t>(pick);
        counts[1] = 1;
        for (size_t i = 0; i < pick; ++i)
          blocks[i] = entry(indexPages[layer == 0 ? i : i + 1], static_cast<uint32_t>(i & 7));
        blocks[lists.stride] = entry(indexPages[1], 3);
      });
      const auto staged = stream.addLayer(graph, layer, lists, 2);
      stream.addChunk(graph, layer, kHistoryPages, kPages - kHistoryPages);
      ops::PagedAttention::addStageLayer(graph, staged.kv, staged.table, out.storage.layers()[layer], out.table, 0,
                                         kPages, layout);
      stream.addLayerEnd(graph, layer);
      if (layer == 0 && expectFullAfter0)
        graph.host([gate, &layer1Prefetched] {
          layer1Prefetched = gate->hold(1);
          gate->release();
        });
    }
    if (!expectFullAfter0) gate->release();
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const KvStreamResult result = stream.end();
    const uint64_t expectedPages = expectFullAfter0 ? (layer0Pages - 1) + 2 * (indexPages.size() - 2)
                                                    : (layer0Pages - 1) + 2 * 2;
    require(result.readBytes == expectedPages * pageBytes,
            "unexpected bytes read for buffers=" + std::to_string(buffers) + ", layer0=" + std::to_string(layer0Pages));
    if (expectFullAfter0) {
      require(layer1Prefetched, "layer 0 crossover on 2 buffers did not prefetch layer 1 before layer 1's host step");
      require(gatedCopy->reads() == 2, "overlapped full scan did not read unlisted page on layers 1 and 2");
    } else {
      require(gatedCopy->reads() == 0 && sequence.copies.back()->reads() == 0,
              "selective run read unlisted spilled pages");
    }
    const uint64_t listedBlock = (*sources)[listedFailPage].block;
    const uint64_t unlistedBlock = (*sources)[unlistedFailPage].block;
    const size_t listedFailures =
        static_cast<size_t>(std::ranges::count(result.failures, model::KvReadFailure{0, listedBlock}));
    const size_t unlistedFailures =
        static_cast<size_t>(std::ranges::count(result.failures, model::KvReadFailure{0, unlistedBlock}));
    require(listedFailures == (expectFullAfter0 ? kLayers : 1) &&
                unlistedFailures == (expectFullAfter0 ? kLayers - 1 : 0) &&
                result.failures.size() == listedFailures + unlistedFailures,
            "failure attribution mismatch across selective and full-scan layers");
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (uint32_t page : {indexPages[1], indexPages[2], kPages - 1})
        require(layerBytes(out.storage, page, layer) == sequence.expected[page][layer],
                "staged page contents differ after crossover check");
  };

  // Below 75% (38/51 = 74.5%) stays selective on 2 buffers.
  runCase(2, 38, false);
  // At/above 75% (39/51 = 76.5%) flips to overlapped full scans on 2 buffers, stays selective on 1 buffer.
  runCase(2, 39, true);
  runCase(1, 39, false);

  // Mid-stream crossover (layer 0 sparse, layer 1 >= 75% -> layer 2 full scan) and zero-selected-spilled-pages.
  {
    Sequence sequence(backend, layout);
    KvHistoryStream stream = makeStream(backend, layout, 2);
    require(stream.reserve(kPages).granted(), "staging was refused");
    const ops::AttentionBlocks lists{test::sharedBuffer(backend, 2 * stride * sizeof(uint32_t)),
                                     test::sharedBuffer(backend, 2 * sizeof(uint32_t)), stride, 0};
    stream.begin(*sequence.sources, kPages, sequence.table, sequence.pool.layers(), {0, kLayers}, true);
    metal::CommandGraph graph;
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      graph.host([lists, layer, &indexPages, entry] {
        auto *blocks = static_cast<uint32_t *>(lists.lists.contents());
        auto *counts = static_cast<uint32_t *>(lists.counts.contents());
        if (layer == 0) {
          // Reference only Full page 0 -> 0 spilled pages read on layer 0.
          counts[0] = 1;
          counts[1] = 0;
          blocks[0] = entry(0, 0);
        } else {
          const size_t pick = layer == 1 ? 39 : 2;
          counts[0] = static_cast<uint32_t>(pick);
          counts[1] = 0;
          for (size_t i = 0; i < pick; ++i) blocks[i] = entry(indexPages[i], static_cast<uint32_t>(i & 7));
        }
      });
      static_cast<void>(stream.addLayer(graph, layer, lists, 2));
      stream.addChunk(graph, layer, kHistoryPages, kPages - kHistoryPages);
      stream.addLayerEnd(graph, layer);
    }
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const KvStreamResult result = stream.end();
    require(result.failures.empty() && result.readBytes == (0 + 39 + indexPages.size()) * pageBytes,
            "mid-stream 75% crossover or zero-selected spilled layer read unexpected bytes");
  }

  // SpilledKvReads::prefill: count > 0 with large stride stays selective; count == 0 (multi-chunk) runs full scan.
  for (const bool multiChunk : {false, true}) {
    Sequence sequence(backend, layout);
    KvHistoryStream stream = makeStream(backend, layout, 2);
    require(stream.reserve(kPages).granted(), "staging was refused");
    const ops::AttentionBlocks lists{test::sharedBuffer(backend, 2 * stride * sizeof(uint32_t)),
                                     test::sharedBuffer(backend, 2 * sizeof(uint32_t)), stride, 0};
    auto *blocks = static_cast<uint32_t *>(lists.lists.contents());
    auto *counts = static_cast<uint32_t *>(lists.counts.contents());
    counts[0] = 2;
    counts[1] = 1;
    blocks[0] = entry(indexPages[0], 0);
    blocks[1] = entry(indexPages[1], 4);
    blocks[stride] = entry(indexPages[1], 5);
    model::SpilledKvReads spilled(stream, 0, sequence.sources, kPages, sequence.table, sequence.pool.layers(),
                                  {0, kLayers});
    metal::CommandGraph graph;
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      const model::PrefillKv pool{sequence.table, sequence.pool.layers()[layer]};
      static_cast<void>(spilled.prefill(graph, layer, 0, kHistoryPages, kChunkPages, pool,
                                        multiChunk ? ops::AttentionBlocks{} : lists, multiChunk ? 0 : 2));
      if (multiChunk)
        static_cast<void>(spilled.prefill(graph, layer, 0, kHistoryPages + kChunkPages, kChunkPages, pool, {}, 0));
      spilled.layerEnd(graph, layer);
    }
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    spilled.end();
    const uint64_t expected = (multiChunk ? indexPages.size() : 2) * kLayers * pageBytes;
    require(spilled.readBytes() == expected && spilled.failures().empty(),
            multiChunk ? "multi-chunk SpilledKvReads did not read all spilled pages"
                       : "single-chunk SpilledKvReads with large stride fell back to full scan");
  }
  std::cout << "kv_history_stream_test: adaptive crossover and spilled reads PASS\n";
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: kv_history_stream_test METALLIB\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      for (const kv::FormatFacts &facts : kv::kFormatFacts)
        if (layoutOf(facts.format).valid())
          for (const uint32_t buffers : {1u, 2u}) {
            streams(backend, facts.format, buffers);
            // A short list, a medium list, and Qwen4's 512-block stride (more entries than all spilled blocks).
            for (uint32_t stride : {4u, kv::attentionListStride(16), kv::attentionListStride(512)})
              stagesListedPages(backend, facts.format, buffers, stride);
          }
      for (const uint32_t buffers : {1u, 2u}) passesStageWhatOneCommandStages(backend, buffers);
      reservesItsShortfall(backend);
      lifecycle(backend);
      for (bool selective : {false, true}) endsTheReadsOfACommandGivenUp(backend, selective);
      adaptiveCrossoverAndSpilledReads(backend);
      std::cout << "kv_history_stream_test: PASS\n";
    } catch (const std::exception &error) {
      std::cerr << "kv_history_stream_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}
