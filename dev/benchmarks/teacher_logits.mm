// Teacher-forced next-token logits of the production runtime, for numerical
// parity checks against another engine fed the same token ids.
//
//   teacher-logits METALLIB MODEL_ROOT TOKENS OUTPUT --window END:ROWS [--window END:ROWS...]
//                  [--kv-format int8|bf16|nvfp4|q4_gs32_zpf16] [--state-format fp32|bf16] [--activations auto|bf16]
//                  [--weights original|auto] [--expert-memory auto|off|SIZE] [--ple-memory auto|off|SIZE]
//                  [--captures yes]
//                  [--draft yes] [--captured-rows FILE] [--cycle-rows N] [--max-memory SIZE]
//
// TOKENS holds little-endian uint32 token ids, read as they are: no BOS, no
// chat template. --expert-memory and --ple-memory hold a MoE target's
// routed experts and a PLE table as splash serve's do
// (tools/LoadOptions.hpp): auto, the default, as serve's memory plan holds
// them on this Mac (tools::planStreamedParts), off whole, a SIZE through a
// store of SIZE. For each window a cold
// request prefills ids [0, END - ROWS) and then decodes ROWS positions
// teacher-forced through the production verify: a thinking budget of no
// tokens whose end is the true continuation
// makes each verify row select the next true id and replaces the draft's
// proposals with them, so every cycle retains all its rows (the runtime's
// thinking cutoff); a sentinel id that is not in the window closes the end.
// OUTPUT-END.f32 receives ROWS + 1 rows of the target's vocabulary of fp32
// logits for positions END - ROWS - 1 .. END - 1, position p's predicting
// id p + 1: the row of the prefill's final position, then the verify rows,
// which RuntimeInstrumentation::lastLogits reads after each command. With
// --captures yes, OUTPUT-END.captures.f32 receives, of a window whose prefill
// is one command, the rows of the target layers the model's draft reads (its
// target_layer_ids: each layer's output rows, or the rows passed into each
// and past them the final norm's where the family's drafts read layer inputs,
// QwenTargetDimensions::draftReadsLayerInputs) at positions
// 0 .. END - ROWS - 1, as the draft captures them
// (RuntimeInstrumentation::lastCapturedRows), in fp32: a row per position of
// each layer's hidden values in the draft's layer order, which a reference's
// residuals compare with. With --draft yes, OUTPUT-END.draft.json receives
// the draft's lattice of the window's first decode cycle
// (RuntimeInstrumentation::lastDraftLattice): its anchor, the first forced
// id, at position END - ROWS, after its context of the positions before,
// each proposal position's candidates, their unary scores and the edges to
// them from the position before's candidates, and the first position's
// probabilities after the anchor, which a reference draft fed the same
// context rows (--captures yes) and ids compares with. With --captured-rows
// FILE, each window's draft reads FILE's rows at positions 0 .. END - ROWS -
// 1 in place of those its target captured
// (RuntimeInstrumentation::replaceCapturedRows): fp32 rows laid out as
// --captures yes writes them, each value a bf16, such as a reference's
// captured rows, so that Splash's draft and the reference's read the same.
// With --cycle-rows N each decode cycle verifies N rows, 1 to the draft's
// query rows (RuntimeInstrumentation::forceStepRows), in place of all of
// them: 1 has the logits come from the single-row decode kernels. Each
// window's ROWS is then a multiple of N. --max-memory SIZE holds the memory
// governor to SIZE, as serve's limit holds the engine's, and the automatic
// plan of the parts that stream under it, and refuses any allocation past
// SIZE in all (BackendInstrumentation::capAllocations), so that a run fails
// as a Mac with less memory would.

#include "Bfloat16.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/Types.hpp"
#include "metal/BackendInstrumentation.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "model/SsdReaders.hpp"
#include "ops/PageStorage.hpp"
#include "tools/LoadOptions.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

struct Window final {
  uint32_t end = 0;
  uint32_t rows = 0;
};

// A positive integer of at most `most`, checked before it narrows: 2^32
// would wrap to 0.
uint32_t parseNumber(std::string_view text, std::string_view label,
                     uint32_t most = std::numeric_limits<uint32_t>::max()) {
  uint64_t value = 0;
  auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || !value)
    throw std::invalid_argument(std::string(label) + " must be a positive integer");
  if (value > most)
    throw std::invalid_argument(std::string(label) + " takes 1 to " + std::to_string(most));
  return static_cast<uint32_t>(value);
}

// END:ROWS, ROWS a positive multiple of a cycle's `cycleRows` below END.
Window parseWindow(std::string_view text, uint32_t cycleRows) {
  const size_t colon = text.find(':');
  if (colon == std::string_view::npos)
    throw std::invalid_argument("--window takes END:ROWS");
  const Window window{parseNumber(text.substr(0, colon), "a window's END"),
                      parseNumber(text.substr(colon + 1), "a window's ROWS")};
  if (window.rows % cycleRows || window.rows >= window.end)
    throw std::invalid_argument("a window's ROWS must be a multiple of " + std::to_string(cycleRows) +
                                " below its END");
  return window;
}

std::vector<uint32_t> readTokens(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  const std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
  if (!file || bytes.size() % sizeof(uint32_t))
    throw std::runtime_error("cannot read uint32 token ids from " + path.string());
  std::vector<uint32_t> tokens(bytes.size() / sizeof(uint32_t));
  std::memcpy(tokens.data(), bytes.data(), bytes.size());
  return tokens;
}

// The logits a window collects, and how well they predict the true ids.
class WindowLogits final {
public:
  WindowLogits(uint32_t rows, uint32_t vocabulary)
      : vocabulary_(vocabulary), logits_(uint64_t{rows} * vocabulary) {}

  void put(uint32_t row, std::span<const float> logits, uint32_t next) {
    std::copy(logits.begin(), logits.end(), logits_.begin() + uint64_t{row} * vocabulary_);
    const auto top = std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (const float logit : logits)
      sum += std::exp(double(logit) - *top);
    negativeLogLikelihood_ += std::log(sum) + *top - logits[next];
    correct_ += static_cast<uint32_t>(top - logits.begin()) == next;
    ++filled_;
  }

  void write(const std::filesystem::path &path) const {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(logits_.data()),
               static_cast<std::streamsize>(logits_.size() * sizeof(float)));
    if (!file)
      throw std::runtime_error("cannot write " + path.string());
  }

  [[nodiscard]] double meanNegativeLogLikelihood() const { return negativeLogLikelihood_ / filled_; }
  [[nodiscard]] double accuracy() const { return double(correct_) / filled_; }

private:
  uint32_t vocabulary_;
  std::vector<float> logits_;
  double negativeLogLikelihood_ = 0.0;
  uint32_t correct_ = 0;
  uint32_t filled_ = 0;
};

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

// The draft's lattice of the last decode cycle of lane 0, alone in its step,
// as JSON arrays in its order (RuntimeInstrumentation::DraftLattice).
void writeDraftLattice(const model::Runtime &executor, const std::string &path, uint32_t position, uint32_t anchor) {
  const model::RuntimeInstrumentation::DraftLattice lattice =
      model::RuntimeInstrumentation::lastDraftLattice(executor, 0, 1);
  std::ofstream file(path);
  file << std::setprecision(9) << "{\"position\": " << position << ", \"anchor\": " << anchor;
  const auto list = [&](const char *name, const auto &values) {
    file << ", \"" << name << "\": [";
    for (size_t index = 0; index < values.size(); ++index)
      file << (index ? ", " : "") << values[index];
    file << ']';
  };
  list("candidates", lattice.candidates);
  list("unary", lattice.unary);
  list("edges", lattice.edges);
  list("first", lattice.first);
  file << "}\n";
  require(static_cast<bool>(file), "cannot write " + path);
}

// One window on state lane 0, which the request leaves free, `cycleRows` rows
// a decode cycle.
void runWindow(model::Runtime &executor, std::span<const uint32_t> tokens, Window window, uint32_t cycleRows,
               uint64_t id, std::span<const uint32_t> pages, std::span<const std::vector<uint32_t>> windowTables,
               uint32_t vocabulary, const std::string &output, uint32_t captureWidth, bool draft) {
  const uint32_t start = window.end - window.rows;
  const std::span<const uint32_t> prompt = tokens.first(start);
  const std::span<const uint32_t> forced = tokens.subspan(start, window.rows + 1);
  uint32_t sentinel = vocabulary - 1;
  while (std::ranges::find(forced, sentinel) != forced.end())
    --sentinel;
  EngineRequest request;
  request.id = id;
  request.prompt.assign(prompt.begin(), prompt.end());
  request.maxNewTokens = window.rows + 2 * cycleRows;
  ThinkingBudget budget{0, {forced.begin(), forced.end()}, sentinel};
  budget.end.push_back(sentinel);
  require(!budget.unusable(), "the forced ids cannot form a thinking end");
  request.thinkingBudget = std::move(budget);
  executor.beginColdRequest(request.modelView(), 0);

  WindowLogits logits(window.rows + 1, vocabulary);
  const auto started = std::chrono::steady_clock::now();
  const uint32_t chunk = executor.commandLimits().commandRows;
  for (uint32_t offset = 0; offset < start;) {
    const uint32_t count = std::min(chunk, start - offset);
    BatchPlan plan{.kind = WorkKind::Prefill, .items = {{id, count, offset}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item{id, offset, count, pages, 1};
    item.windowTables = windowTables;
    item.inputTokens = prompt.subspan(offset, count);
    const std::vector<ModelStepResult> results = executor.prefill(plan, std::span(&item, 1));
    require(results.size() == 1 && results[0].failure.empty() && results[0].consumedPromptTokens == count,
            "prefill failed: " + (results.empty() ? std::string("no result") : results[0].failure));
    offset += count;
    if (offset == start)
      require(results[0].firstToken == forced[0], "the prefill did not select the first forced id");
  }
  if (captureWidth) {
    require(start <= chunk, "--captures takes a window whose prefill is one command");
    const std::span<const uint16_t> captured = model::RuntimeInstrumentation::lastCapturedRows(executor, 0);
    require(captured.size() >= uint64_t{start} * captureWidth, "the prefill captured fewer rows than its prompt");
    std::vector<float> rows(uint64_t{start} * captureWidth);
    std::ranges::transform(captured.first(rows.size()), rows.begin(), widenBfloat16);
    const std::string path = output + "-" + std::to_string(window.end) + ".captures.f32";
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(float)));
    require(static_cast<bool>(file), "cannot write " + path);
  }
  logits.put(0, model::RuntimeInstrumentation::lastLogits(executor, 0).first(vocabulary), forced[0]);
  const double prefillSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

  uint32_t position = start;
  for (uint32_t cycle = 0; cycle < window.rows / cycleRows; ++cycle) {
    BatchPlan plan{.kind = WorkKind::Decode, .items = {{id, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item{id, position, 0, pages, 1};
    item.windowTables = windowTables;
    const std::vector<ModelStepResult> results = executor.decode(plan, std::span(&item, 1));
    require(results.size() == 1 && results[0].failure.empty(),
            "decode failed: " + (results.empty() ? std::string("no result") : results[0].failure));
    // A cycle emits its anchor and the ids its rows retained before the next
    // anchor: every row's, when the forcing held.
    const std::vector<uint32_t> &emitted = results[0].outputTokens;
    require(emitted.size() == cycleRows && results[0].outputTokensWithoutKv == 0 &&
                std::ranges::equal(emitted, tokens.subspan(position, cycleRows)),
            "decode cycle " + std::to_string(cycle) + " did not retain the forced ids");
    if (draft && !cycle)
      writeDraftLattice(executor, output + "-" + std::to_string(window.end) + ".draft.json", position,
                        tokens[position]);
    const std::span<const float> rows = model::RuntimeInstrumentation::lastLogits(executor, 0);
    for (uint32_t row = 0; row < cycleRows; ++row)
      logits.put(1 + cycle * cycleRows + row, rows.subspan(uint64_t{row} * vocabulary, vocabulary),
                 tokens[position + row + 1]);
    position += cycleRows;
  }
  executor.end(id);
  const double totalSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

  const std::string path = output + "-" + std::to_string(window.end) + ".f32";
  logits.write(path);
  std::printf("window end=%u rows=%u prefill_s=%.1f decode_s=%.1f nll=%.4f top1_true=%.4f -> %s\n", window.end,
              window.rows + 1, prefillSeconds, totalSeconds - prefillSeconds, logits.meanNegativeLogLikelihood(),
              logits.accuracy(), path.c_str());
  std::fflush(stdout);
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 5) {
        std::cerr << "usage: teacher-logits METALLIB MODEL_ROOT TOKENS OUTPUT --window END:ROWS "
                     "[--window END:ROWS...] [--kv-format int8|bf16|nvfp4|q4_gs32_zpf16] [--state-format fp32|bf16] "
                     "[--activations auto|bf16] [--weights original|auto] [--expert-memory auto|off|SIZE] "
                     "[--ple-memory auto|off|SIZE] "
                     "[--captures yes] "
                     "[--draft yes] [--captured-rows FILE] [--cycle-rows N] [--max-memory SIZE]\n";
        return 2;
      }
      // The windows' END:ROWS, read once every option is (ROWS is a
      // multiple of --cycle-rows).
      std::vector<std::string_view> windowTexts;
      // The rows each decode cycle verifies (--cycle-rows): every query row
      // of the draft's block, or fewer, down to one.
      uint32_t cycleRows = model::ExecutionLimits::draftQueryRows;
      // The most bytes the backend's buffers hold (--max-memory), zero for
      // what the device holds.
      uint64_t maxMemory = 0;
      bool captures = false, draft = false;
      std::optional<std::string> capturedRows;
      std::optional<ops::Int8Activations> int8Activations;
      kv::Format format = kv::Format::Int8;
      ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
      model::ModelLoadOptions loadOptions;
      tools::StreamedSettings streamed;
      for (int index = 5; index < argc; index += 2) {
        const std::string_view option(argv[index]);
        if (index + 1 >= argc)
          throw std::invalid_argument(std::string(option) + " requires a value");
        const std::string_view value(argv[index + 1]);
        if (option == "--window")
          windowTexts.push_back(value);
        else if (option == "--cycle-rows") {
          cycleRows = parseNumber(value, "--cycle-rows", model::ExecutionLimits::draftQueryRows);
        } else if (option == "--max-memory") {
          maxMemory = tools::parseBytes(value);
          if (!maxMemory) throw std::invalid_argument("--max-memory takes a size such as 24G");
        } else if (option == "--captured-rows")
          capturedRows = value;
        else if (option == "--captures" || option == "--draft") {
          if (value != "yes")
            throw std::invalid_argument(std::string(option) + " takes yes");
          (option == "--captures" ? captures : draft) = true;
        }
        else if (option == "--kv-format") {
          const std::optional<kv::Format> parsed = kv::parseFormat(value);
          if (!parsed) throw std::invalid_argument("--kv-format takes " + kv::formatChoices());
          format = *parsed;
        } else if (option == "--state-format") {
          if (value != "fp32" && value != "bf16")
            throw std::invalid_argument("--state-format takes fp32 or bf16");
          stateFormat = value == "fp32" ? ops::GdnStateFormat::Float32 : ops::GdnStateFormat::BFloat16;
        } else if (option == "--activations") {
          if (value != "auto" && value != "bf16")
            throw std::invalid_argument("--activations requires auto or bf16");
          int8Activations = value == "auto" ? ops::Int8Activations::On : ops::Int8Activations::Off;
        } else if (!tools::takeLoadOption(option, value, loadOptions, &streamed))
          throw std::invalid_argument("unknown option " + std::string(option));
      }
      if (windowTexts.empty())
        throw std::invalid_argument("no --window given");
      std::vector<Window> windows;
      for (const std::string_view text : windowTexts)
        windows.push_back(parseWindow(text, cycleRows));
      std::set<uint32_t> ends;
      for (const Window &window : windows)
        if (!ends.insert(window.end).second)
          throw std::invalid_argument("--window arguments must have distinct END values (repeated " +
                                      std::to_string(window.end) + ")");
      const uint32_t lastEnd = *ends.rbegin();
      std::ifstream captureFile;
      if (capturedRows) {
        captureFile.open(*capturedRows, std::ios::binary | std::ios::ate);
        require(captureFile.is_open(), "cannot read " + *capturedRows);
        require(captureFile.tellg() > 0, "--captured-rows requires a nonempty file");
      }
      const std::vector<uint32_t> tokens = readTokens(argv[3]);
      // The last window's last row predicts id END.
      require(lastEnd < tokens.size(), "TOKENS holds no id " + std::to_string(lastEnd));

      metal::MetalBackend backend(argv[1]);
      if (maxMemory) metal::BackendInstrumentation::capAllocations(backend, maxMemory);
      const std::filesystem::path root(argv[2]);
      // Streamed weights read on a pool of SSD readers, as the engine's do.
      loadOptions.readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      const model::ModelDescriptor descriptor = model::inspectModelRoot(root);
      if (const std::optional<std::string> refusal = model::kvFormatRefusal(descriptor, format))
        throw std::invalid_argument(*refusal);
      ops::ExecutionPlans operators(backend.capabilities(), int8Activations.value_or(descriptor.activations()));
      // The routed experts and the PLE table as splash serve's plan holds
      // them, unless --expert-memory or --ple-memory says otherwise.
      tools::planStreamedParts(backend, root, descriptor, operators, format, stateFormat,
                               model::ExecutionLimits::defaultLanes, maxMemory, streamed, loadOptions);
      model::LoadedModel model = model::loadModel(backend, root, descriptor, loadOptions);
      const uint32_t vocabulary =
          std::visit([](const auto &layout) { return layout.vocabularySize; }, model.descriptor.target);
      for (const uint32_t token : tokens)
        require(token < vocabulary, "TOKENS holds an id outside the vocabulary");

      // The longest window's rows and its last cycle's, every page of their
      // blocks (kv::Layout::blockPages), in whole extents.
      const kv::Layout kvLayout = model.targetKvLayout(format);
      const uint32_t extentPages = kvLayout.maximumExtentPages();
      const uint32_t lanePages = (lastEnd + cycleRows + kv::kPageTokens - 1) / kv::kPageTokens;
      const uint32_t pageCount = (lanePages * kvLayout.blockPages() + extentPages - 1) / extentPages * extentPages;
      const uint64_t workingSet = backend.capabilities().recommendedMaxWorkingSetBytes;
      MemoryGovernor governor(backend, maxMemory ? std::min(maxMemory, workingSet) : workingSet, 1, 1,
                              queryHostMemory, 0);
      // Every allocation through the governor is for a claim: the run's are
      // a start's, one Floor claim for all of it.
      const MemoryGovernor::Scope run(governor, governor.ledger().open({.cls = ClaimClass::Floor}));
      kv::PageStorage pages(backend, governor.allocationAdmission(), kvLayout, pageCount, extentPages);
      for (uint32_t extent = 0; extent < pageCount / extentPages; ++extent)
        require(static_cast<bool>(pages.allocateExtent(extent)), "could not allocate the KV extents");
      model::QwenStateStorage states(backend, governor.allocationAdmission(), model.stateLayout(stateFormat),
                                     nullptr);
      // Every cycle verifies, and so retains, every row of its block.
      model::RuntimeContext context{backend, model, pages, states, operators};
      context.verifyRows = model::VerifyRows::All;
      model::Runtime executor(context);
      if (cycleRows != model::ExecutionLimits::draftQueryRows)
        model::RuntimeInstrumentation::forceStepRows(executor, cycleRows);

      // Block b's base page is page b, and its window unit's j-th page
      // b + (j + 1) x lanePages.
      std::vector<uint32_t> pageTable(lanePages);
      for (uint32_t page = 0; page < lanePages; ++page)
        pageTable[page] = page;
      std::vector<std::vector<uint32_t>> windowTables(kvLayout.blockPages() - 1);
      for (uint32_t table = 0; table < windowTables.size(); ++table)
        for (uint32_t page = 0; page < lanePages; ++page)
          windowTables[table].push_back(page + (table + 1) * lanePages);
      std::printf("device %s, %s KV, %s state, %zu ids\n", backend.capabilities().deviceName.c_str(),
                  std::string(kv::formatName(format)).c_str(), std::string(ops::formatName(stateFormat)).c_str(),
                  tokens.size());
      // The rows its draft reads in place of its target's, as bf16.
      const uint32_t rowWidth = model.draft.layout.targetHiddenSize();
      std::vector<uint16_t> replacedRows;
      if (capturedRows) {
        const auto bytes = static_cast<uint64_t>(captureFile.tellg());
        require(bytes % (uint64_t{rowWidth} * sizeof(float)) == 0,
                "--captured-rows is not whole rows of " + std::to_string(rowWidth) + " fp32 values");
        std::vector<float> values(bytes / sizeof(float));
        captureFile.seekg(0);
        captureFile.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(bytes));
        require(static_cast<bool>(captureFile), "cannot read " + *capturedRows);
        replacedRows.resize(values.size());
        for (size_t index = 0; index < values.size(); ++index) {
          const std::optional<uint16_t> bits = exactBfloat16(values[index]);
          require(bits.has_value(), "--captured-rows holds a value that is not a bf16");
          replacedRows[index] = *bits;
        }
      }
      model::RuntimeInstrumentation::replaceCapturedRows(executor, replacedRows);
      for (size_t index = 0; index < windows.size(); ++index)
        runWindow(executor, tokens, windows[index], cycleRows, index + 1, pageTable, windowTables, vocabulary,
                  argv[4], captures ? rowWidth : 0, draft);
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "teacher-logits: " << error.what() << '\n';
      return 1;
    }
  }
}
