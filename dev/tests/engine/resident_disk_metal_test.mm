// The resident target's restore points on the SSD, on the synthetic pack of
// dev/tests/nano_pack.py: a prompt resumed from them equals a cold one bit for
// bit where both take the same chunks.

#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ResidentDecoder.hpp"
#include "model/SlotFile.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <vector>

namespace {

using namespace splash;
using model::ResidentDecoder;
using test::require;

constexpr uint32_t kContext = 1024, kLanes = 2;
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

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3) throw std::invalid_argument("usage: resident-disk METALLIB PACK_DIRECTORY");
    metal::MetalBackend backend(argv[1]);
    const auto floor = ResidentDecoder::minimumExpertMemoryBytes();
    ResidentDecoder decoder(backend, std::filesystem::path(argv[2]) / "target", kContext, 0, kLanes, true,
                            {floor, floor});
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
