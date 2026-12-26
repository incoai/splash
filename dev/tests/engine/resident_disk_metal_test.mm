// The resident target's restore points on the SSD, on the synthetic pack of
// dev/tests/nano_pack.py: a prompt resumed from them equals a cold one bit for
// bit where both take the same chunks.

#include "AwakeClock.hpp"
#include "TestCache.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "engine/Engine.hpp"
#include "engine/ResidentCache.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ResidentDecoder.hpp"
#include "model/SlotFile.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace splash;
using model::ResidentDecoder;
using test::require;

constexpr uint32_t kContext = 8192, kLanes = 2;
constexpr uint32_t kPointPages = 4, kPoint = kPointPages * kv::kPageTokens;
constexpr uint32_t kRequestPages = 8;

std::vector<uint32_t> promptOf(uint32_t tokens, uint32_t seed) {
  std::vector<uint32_t> prompt(tokens);
  for (uint32_t i = 0; i < tokens; ++i) prompt[i] = 1024u + (i * 37u + seed * 101u) % 2000u;
  return prompt;
}

const std::vector<uint32_t> &scored() {
  static const std::vector<uint32_t> tokens = [] {
    std::vector<uint32_t> result(255);
    std::iota(result.begin(), result.end(), 1024u);
    return result;
  }();
  return tokens;
}

std::vector<uint32_t> pagesFrom(uint32_t first) {
  std::vector<uint32_t> pages(kRequestPages);
  std::iota(pages.begin(), pages.end(), first);
  return pages;
}

std::vector<std::byte> contents(const ResidentDecoder &decoder, std::span<const uint32_t> pages) {
  std::vector<std::byte> result;
  for (const uint32_t page : pages)
    for (const auto span : decoder.pageSpans(page)) result.insert(result.end(), span.begin(), span.end());
  return result;
}

void fill(const ResidentDecoder &decoder, std::span<const uint32_t> pages, std::span<const std::byte> bytes) {
  for (const uint32_t page : pages)
    for (const auto span : decoder.pageSpans(page)) {
      std::copy_n(bytes.begin(), span.size(), span.begin());
      bytes = bytes.subspan(span.size());
    }
  require(bytes.empty(), "pages hold another number of bytes");
}

// What the rows after the point leave: the last one's logits, which every
// layer's state goes into, and the K/V they wrote in every sparse layer.
struct Tail final {
  std::vector<float> logits;
  std::vector<std::byte> kv;
  bool operator==(const Tail &other) const {
    return logits.size() == other.logits.size() && kv == other.kv &&
           !std::memcmp(logits.data(), other.logits.data(), logits.size() * sizeof(float));
  }
};

class Requests final {
public:
  explicit Requests(ResidentDecoder &decoder) : decoder_(decoder) {}

  // A prompt from its start, with the state at the point.
  Tail cold(std::span<const uint32_t> prompt, std::span<const uint32_t> pages,
            std::shared_ptr<const CompositeState> &point) {
    const uint64_t id = begin(prompt, 0);
    auto refusal = metal::AllocationFailure::None;
    auto reservation = decoder_.reserveState(id, kPoint, refusal);
    require(reservation != nullptr, "no room for a state");
    const ModelStepResult result = run(id, prompt, 0, pages, std::move(reservation));
    require(result.capturedStates.size() == 1, "the prefill left no state");
    point = result.capturedStates.front();
    return end(id, result, pages);
  }
  // The same prompt from a state at the point; `promoted` takes the RAM copy
  // a read left.
  Tail resumed(std::span<const uint32_t> prompt, std::span<const uint32_t> pages,
               const std::shared_ptr<const CompositeState> &point,
               std::shared_ptr<const CompositeState> *promoted = nullptr) {
    const uint64_t id = begin(prompt, kPoint);
    const auto restore = decoder_.beginRestore(id, kPoint, point, true, {});
    require((restore != nullptr) == !point->residentBytes(), "a state came back from the wrong tier");
    require(!restore || restore->finish(), "a state's read did not land");
    if (promoted) *promoted = restore->snapshot();
    return end(id, run(id, prompt, kPoint, pages, {}), pages);
  }

private:
  uint64_t begin(std::span<const uint32_t> prompt, uint32_t restored) {
    ModelRequest request{};
    request.id = ++last_;
    request.prompt = prompt;
    request.scoreTokens = scored();
    request.restoredTokens = restored;
    require(decoder_.begin(request).granted(), "no lane");
    return request.id;
  }
  ModelStepResult run(uint64_t id, std::span<const uint32_t> prompt, uint32_t from, std::span<const uint32_t> pages,
                      std::shared_ptr<StateReservation> capture) {
    ModelBatchItem item{};
    item.requestId = id;
    item.logicalPosition = from;
    item.pageTable = pages;
    item.inputTokens = prompt.subspan(from);
    item.tokenCount = static_cast<uint32_t>(prompt.size()) - from;
    if (capture) item.stateCaptures.push_back({kPoint, std::move(capture)});
    BatchPlan plan{};
    plan.kind = WorkKind::Prefill;
    auto results = decoder_.submit(plan, {&item, 1}, {})->wait();
    require(results.size() == 1 && results.front().failure.empty(), "a prefill failed");
    return std::move(results.front());
  }
  Tail end(uint64_t id, const ModelStepResult &result, std::span<const uint32_t> pages) {
    decoder_.end(id);
    require(result.scoreLogits.size() == scored().size(), "a prompt left no logits");
    return {result.scoreLogits, contents(decoder_, pages.subspan(kPointPages))};
  }

  ResidentDecoder &decoder_;
  uint64_t last_ = 0;
};

// A state that left memory for its file and came back gives the rows after it
// what the cold run gave them: one row, and rows that fill pages. Another
// prompt's state does not, so the comparison sees a wrong state.
void testStatesComeBackFromTheirFile(ResidentDecoder &decoder) {
  Requests requests(decoder);
  const auto pages = pagesFrom(0), others = pagesFrom(kRequestPages);
  const std::span prefix = std::span(pages).first(kPointPages), restored = std::span(others).first(kPointPages);
  for (const uint32_t rows : {1u, 90u}) {
    const auto prompt = promptOf(kPoint + rows, 1);
    std::shared_ptr<const CompositeState> point, other;
    for (const uint32_t page : pages) decoder.clearPages({&page, 1});
    const Tail cold = requests.cold(prompt, pages, point);
    const auto kv = contents(decoder, prefix);
    require(std::ranges::any_of(cold.logits, [&](float value) { return value != cold.logits.front(); }),
            "the pack's logits say nothing");

    const auto write = point->offload({});
    require(write && write->finish(), "a state's write did not land");
    point.reset();
    const auto disk = write->state();
    require(!disk->residentBytes() && disk->bytes() == decoder.stateBytes(), "a copy is not the state's");

    for (const uint32_t page : others) decoder.clearPages({&page, 1});
    static_cast<void>(requests.cold(promptOf(kPoint + rows, 2), others, other));
    for (const uint32_t page : others) decoder.clearPages({&page, 1});
    fill(decoder, restored, kv);
    std::shared_ptr<const CompositeState> promoted;
    require(requests.resumed(prompt, others, disk, &promoted) == cold, "a prompt resumed from the SSD differs");
    require(promoted && promoted->residentBytes(), "a read left no copy in memory");
    require(requests.resumed(prompt, others, promoted) == cold, "a prompt resumed from the read's copy differs");
    require(!(requests.resumed(prompt, others, other) == cold), "another prompt's state went unnoticed");
  }
}

// A state being written no longer counts among the cached ones, so the state
// a reclaim made room for is granted at once.
void testAWrittenStateLeavesItsSlot(ResidentDecoder &decoder) {
  const auto prompt = promptOf(kPoint, 3);
  ModelRequest request{};
  request.id = 1000;
  request.prompt = prompt;
  require(decoder.begin(request).granted(), "no lane");
  std::vector<std::shared_ptr<const CompositeState>> states;
  while (auto state = decoder.snapshot(request.id)) states.push_back(std::move(state));
  auto refusal = metal::AllocationFailure::None;
  require(!decoder.reserveState(request.id, kPoint, refusal) && refusal == metal::AllocationFailure::EngineBudget,
          "cached states have no limit");
  const auto write = states.back()->offload({});
  states.pop_back();
  require(write && decoder.reserveState(request.id, kPoint, refusal), "a state being written holds its slot");
  // With every slot taken again, the state goes from its lane to the file.
  while (auto state = decoder.snapshot(request.id)) states.push_back(std::move(state));
  require(decoder.canSnapshotToDisk(), "the file takes no state");
  const auto direct = decoder.snapshotToDisk(request.id, {});
  require(direct && direct->finish() && write->finish(), "a lane's state did not reach the file");
  decoder.end(request.id);
}

class Events final : public engine::EngineEventSink {
public:
  void batchCompleted(const engine::CompletedBatch &) override {}
  void started(uint64_t, const engine::StartFound &found, uint32_t) override { start = found; }
  void tokens(uint64_t, std::span<const uint32_t> values) override {
    text.insert(text.end(), values.begin(), values.end());
  }
  void maskRequested(const ModelMaskRequest &) override {}
  void pixelsRequested(uint64_t, std::span<const uint32_t>) override {}
  void completed(uint64_t, engine::EngineFinishReason, bool, uint32_t, uint32_t, uint32_t,
                 std::span<const float> scores, const engine::SpeculativeCounts &) override {
    logits.assign(scores.begin(), scores.end());
    done = true;
  }
  void failed(uint64_t, engine::LaneOutcome, std::string message, uint32_t, engine::CapacityShortfall) override {
    throw std::runtime_error("a request failed: " + message);
  }

  engine::StartFound start;
  std::vector<uint32_t> text;
  std::vector<float> logits;
  bool done = false;
};

// The target behind the engine and its cache as serveResident builds them.
class Served final {
public:
  Served(metal::MetalBackend &backend, ResidentDecoder &decoder, const engine::RuntimeResourcesConfig &config,
         uint32_t checkpointTokens = 0)
      : governor_(backend, uint64_t{24} << 30, 1, 1, engine::queryHostMemory, 0), extent_{decoder},
        cache_(config, decoder, std::make_shared<model::SsdReaders>(4)),
        engine_(engineConfig(governor_, checkpointTokens), cache_.cache(), decoder, events_) {}

  // Greedy tokens of the prompt, or with none asked for its last logits.
  Events run(const std::vector<uint32_t> &prompt, uint32_t tokens) {
    engine::EngineRequest request;
    request.id = ++last_;
    request.prompt = prompt;
    request.maxNewTokens = tokens;
    request.flags = RequestIgnoreEndOfSequence;
    if (!tokens) request.scoreTokens = scored();
    request.deadlineMilliseconds = awakeMilliseconds() + 60'000.0;
    events_ = {};
    engine_.submit(std::move(request));
    while (!events_.done || !engine_.idle())
      if (!engine_.tick(awakeMilliseconds())) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return events_;
  }
  // Memory runs short until nothing the cache can give up is in it.
  void emptyMemory() {
    auto &cache = cache_.cache();
    for (uint32_t still = 0; still < 50;) {
      const bool state = test::stateStep(cache).gave(), page = test::evictStep(cache).gave();
      const bool freed = cache.pollTransfers() || state || page;
      still = freed ? 0 : still + 1;
      if (!freed) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    require(!cache.snapshot().pool.pagesPrefix, "the cache keeps pages in memory");
  }
  // The idle release, the control passes after it and the next request's
  // restore: all the K/V memory goes, whatever still had to be written.
  void releaseIdle(ResidentDecoder &decoder) {
    auto &memory = decoder.weightMemory();
    memory.release();
    while (cache_.drainReleased())
      if (!cache_.cache().pollTransfers()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(!cache_.cache().snapshot().pool.allocatedBytes, "an idle release left K/V in memory");
    while (!memory.restore(metal::admittedWithin))
      while (memory.writing()) std::this_thread::yield();
  }
  engine::ResidentCache &cache() { return cache_; }

private:
  static engine::EngineConfig engineConfig(engine::MemoryGovernor &governor, uint32_t checkpointTokens) {
    engine::EngineConfig config;
    config.maxContext = kContext;
    config.vocabularySize = ResidentDecoder::vocabulary;
    config.prefillCheckpointTokens = checkpointTokens;
    engine::connectToGovernor(config, governor);
    return config;
  }

  // A process has one pool, which keeps its extent to the end; the next one
  // here takes the decoder's again.
  struct Extent final {
    ~Extent() {
      if (decoder.extentAllocated()) decoder.releaseExtent(0);
    }
    ResidentDecoder &decoder;
  };

  engine::MemoryGovernor governor_;
  Extent extent_;
  engine::ResidentCache cache_;
  Events events_;
  engine::Engine engine_;
  uint64_t last_ = 0;
};

engine::RuntimeResourcesConfig cacheConfig(uint64_t diskBytes) {
  engine::RuntimeResourcesConfig config;
  config.cacheDisk = {.bytes = diskBytes};
  config.diskVolume = [](const std::filesystem::path &) {
    return std::optional(engine::DiskVolume{"/", uint64_t{1} << 40, uint64_t{2} << 40, true});
  };
  return config;
}

// A conversation whose K/V and state left memory, as it ran short or in an
// idle release, comes back from the SSD: the same logits, bit for bit, and the same text, where without a quota the
// prompt is read again from its start.
void testConversationsComeBackFromTheSsd(metal::MetalBackend &backend, ResidentDecoder &decoder, bool windowed = false) {
  // One token past whole pages, where the replay point lies: the cold run
  // ends a command there too, so both take the same chunks.
  constexpr uint32_t point = 7 * kv::kPageTokens;
  for (const uint64_t quota : {uint64_t{0}, uint64_t{1} << 30}) {
    Served served(backend, decoder, cacheConfig(quota));
    for (const auto [tokens, idle] : {std::pair(0u, false), std::pair(24u, false), std::pair(0u, true), std::pair(24u, true)}) {
      const auto prompt = promptOf(point + 1, 5 + tokens + (idle ? 50 : 0));
      const Events cold = served.run(prompt, tokens);
      require(!cold.start.matchedPromptTokens, "a new prompt was found in the cache");
      const Events warm = served.run(prompt, tokens);
      require(warm.start.matchedPromptTokens == point && warm.start.stateSource == engine::StateSource::Memory,
              "a conversation in memory was not found");
      if (idle) served.releaseIdle(decoder);
      else served.emptyMemory();
      const Events back = served.run(prompt, tokens);
      require(back.start.matchedPromptTokens == (quota ? point : 0) &&
                  back.start.stateSource == (quota ? engine::StateSource::Disk : engine::StateSource::None),
              "a conversation that left memory did not come back as the quota says");
      // A window's bits are not on the SSD: what comes back is INT4 alone.
      for (const Events *run : {&warm, &back})
        require((windowed && quota && run == &back) ||
                    (run->text == cold.text && run->logits.size() == cold.logits.size() &&
                     !std::memcmp(run->logits.data(), cold.logits.data(), cold.logits.size() * sizeof(float))),
                "a resumed prompt differs from a cold one");
    }
  }
}

// A prompt that parts from an earlier one resumes at the last checkpoint
// before that where prefill left some, from the SSD too, and is read again
// from its start by default. The cold run splits its chunks at the same
// checkpoints, so both agree bit for bit.
void testCheckpointsServeAChangedPrompt(metal::MetalBackend &backend, ResidentDecoder &decoder) {
  constexpr uint32_t interval = 2048, shared = 5000, tokens = 6145;
  const auto prompt = promptOf(tokens, 60);
  auto changed = prompt;
  for (uint32_t i = shared; i < tokens; ++i) changed[i] = 1024u + (changed[i] + 7u) % 2000u;
  for (const uint32_t checkpoints : {0u, interval}) {
    std::vector<float> cold;
    {
      Served fresh(backend, decoder, cacheConfig(0), checkpoints);
      cold = fresh.run(changed, 0).logits;
    }
    Served served(backend, decoder, cacheConfig(uint64_t{1} << 30), checkpoints);
    static_cast<void>(served.run(prompt, 0));
    served.emptyMemory();
    const Events run = served.run(changed, 0);
    require(run.start.matchedPromptTokens == (checkpoints ? shared / interval * interval : 0),
            "a changed prompt resumed from " + std::to_string(run.start.matchedPromptTokens));
    require(run.logits.size() == cold.size() &&
                !std::memcmp(run.logits.data(), cold.data(), cold.size() * sizeof(float)),
            "a prompt resumed from a checkpoint differs from a cold one");
  }
}

// A pack's record as the installer writes it, one file of `digest`.
void recordPack(const std::filesystem::path &root, std::string_view digest, uint64_t written) {
  test::writeFile(root / "model.json", R"({"version":1,"files":{"tokenizer/config.json":{"digest":")" +
                                           std::to_string(written) + R"("},"target/nano.gguf":{"path":"/)" +
                                           std::to_string(written) + R"(","mtime_ns":)" + std::to_string(written) +
                                           R"(,"digest":")" + std::string(digest) + R"("}}})");
}

// A persistent tier's directory is named after the pack and the format of
// what its copies hold, and after nothing else.
void testTheNamespaceNamesThePackAndTheFormat() {
  const test::TemporaryDirectory root("splash-resident-names");
  const auto pack = [&](std::string_view digest, uint64_t written) {
    recordPack(root.path(), digest, written);
    return model::NemoChonk::packIdentity(root.path());
  };
  const std::string first = pack("aa", 1);
  require(first == pack("aa", 2) && first != pack("ab", 1), "a pack is not named by its content");
  const std::string name = engine::residentCacheNamespace(first, false, 100, 10);
  require(name.size() == engine::CacheDirectory::kNamespaceDigits &&
              name == engine::residentCacheNamespace(first, false, 100, 10) &&
              name != engine::residentCacheNamespace(pack("ab", 1), false, 100, 10) &&
              name != engine::residentCacheNamespace(first, true, 100, 10) &&
              name != engine::residentCacheNamespace(first, false, 101, 10) &&
              name != engine::residentCacheNamespace(first, false, 100, 11) &&
              name != engine::residentCacheNamespace(first, false, 100, 10, 6) &&
              name == engine::residentCacheNamespace(first, false, 100, 10, LATENT_ROUTES) &&
              name != engine::residentCacheNamespace(first, false, 100, 10, 0, {.target = ops::SparseKv::Int8}) &&
              name != engine::residentCacheNamespace(first, false, 100, 10, 0, {.predictor = ops::SparseKv::Int8}) &&
              engine::residentCacheNamespace(first, false, 100, 10, 0, {.target = ops::SparseKv::Int4}) !=
                  engine::residentCacheNamespace(first, false, 100, 10, 0,
                                                 {.target = ops::SparseKv::Int4, .window = 512}),
          "a namespace does not follow the pack and the format");
  std::filesystem::remove(root.path() / "model.json");
  bool refused = false;
  try {
    static_cast<void>(model::NemoChonk::packIdentity(root.path()));
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  require(refused, "a pack without a record has a name");
}

// A conversation comes back in the next engine from the files the last one
// left, bit for bit; not for another pack, and not from a file whose state
// changed, which the read's checksum refuses.
void testConversationsSurviveARestart(metal::MetalBackend &backend, ResidentDecoder &decoder) {
  const test::TemporaryDirectory root("splash-resident-restart");
  engine::RuntimeResourcesConfig config = cacheConfig(uint64_t{1} << 30);
  config.persistentCache = true;
  config.cacheRoot = root.path() / "cache";
  config.modelRoot = root.path();
  constexpr uint32_t point = 7 * kv::kPageTokens;
  const auto prompt = promptOf(point + 1, 40);
  std::vector<float> cold;
  const auto serve = [&](uint32_t found, std::string_view what) {
    Served served(backend, decoder, config);
    // Nothing of the last engine is left in memory.
    for (uint32_t page = 0; page < 2 * kRequestPages; ++page)
      for (const auto span : decoder.pageSpans(page)) std::ranges::fill(span, std::byte{0});
    served.cache().beginServing();
    const Events run = served.run(prompt, 0);
    require(run.start.matchedPromptTokens == found, what);
    if (cold.empty()) cold = run.logits;
    require(run.logits.size() == cold.size() &&
                !std::memcmp(run.logits.data(), cold.data(), cold.size() * sizeof(float)),
            "a prompt after a restart differs from a cold one");
    served.emptyMemory();
    require(served.cache().closePersistentCache(), "the cache did not close");
  };
  recordPack(root.path(), "aa", 1);
  serve(0, "a new cache held the prompt");
  recordPack(root.path(), "aa", 2);
  serve(point, "a conversation did not survive a restart");
  recordPack(root.path(), "ab", 2);
  serve(0, "another pack took the copies back");
  recordPack(root.path(), "aa", 3);
  for (const auto &cache : std::filesystem::directory_iterator(config.cacheRoot)) {
    std::fstream file(cache.path() / "state.slots", std::ios::in | std::ios::out | std::ios::binary);
    file.seekg(4096);
    const char changed = static_cast<char>(file.get() ^ 1);
    file.seekp(4096);
    file.put(changed);
    require(bool(file.flush()), "cannot change a state's copy");
  }
  serve(0, "a changed state was restored");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3) throw std::invalid_argument("usage: resident-disk METALLIB PACK_DIRECTORY");
    testTheNamespaceNamesThePackAndTheFormat();
    metal::MetalBackend backend(argv[1]);
    const auto floor = ResidentDecoder::minimumExpertMemoryBytes();
    // --sparse-kv-format: pages of every other format, the target's and the predictor's apart.
    for (const model::NemoKv kv : {model::NemoKv{ops::SparseKv::Int8, ops::SparseKv::Bf16},
                                   model::NemoKv{ops::SparseKv::Int4, ops::SparseKv::Int4},
                                   model::NemoKv{ops::SparseKv::Int4, ops::SparseKv::Int4, 64, 64}}) {
      ResidentDecoder decoder(backend, std::filesystem::path(argv[2]) / "target", kContext, 0, kLanes, true,
                              {floor, floor}, std::nullopt, metal::admittedWithin, {}, {}, false, 0, false, false, kv);
      testConversationsComeBackFromTheSsd(backend, decoder, kv.window != 0);
    }
    ResidentDecoder decoder(backend, std::filesystem::path(argv[2]) / "target", kContext, 0, kLanes, true,
                            {floor, floor});
    testConversationsComeBackFromTheSsd(backend, decoder);
    testConversationsSurviveARestart(backend, decoder);
    testCheckpointsServeAChangedPrompt(backend, decoder);
    static_cast<void>(decoder.allocateExtent(0, kv::PageForm::Full));
    decoder.keepStatesIn(std::make_shared<model::SlotFile>(
        model::SlotFile::slotBytesFor(decoder.stateBytes()), std::make_shared<model::DiskBudget>(uint64_t{1} << 30)));
    std::cout << "state " << decoder.stateBytes() << " bytes, page " << decoder.bytesPerPage(kv::PageForm::Full)
              << " bytes\n";
    testStatesComeBackFromTheirFile(decoder);
    testAWrittenStateLeavesItsSlot(decoder);
    std::cout << "resident restore points on the SSD passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
