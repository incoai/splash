// Muse Glimmer's target on a small seeded GGUF of the family, against the fp32 reference forward of the same file
// (dev/tools/muse_glimmer_reference.py).

#include "Bfloat16.hpp"
#include "MuseGlimmerFixtures.hpp"
#include "TargetHarness.hpp"
#include "TestCheckpoint.hpp"
#include "TestFiles.hpp"
#include "ane/Program.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "cpu/MatrixFfn.hpp"
#include "engine/RuntimeResources.hpp"
#include "engine/SplitLoan.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/PagedAttention.h"
#include "metal/abi/RoPE.h"
#include "metal/BackendInstrumentation.hpp"
#include "ops/AneFfn.hpp"
#include "ops/AneLayers.hpp"
#include "ops/HistoryShare.hpp"
#include "ops/Vision.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <compare>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

// The reference's run read these seeds; the prompt's last row selects its token well ahead of the next (expected.json's
// first_token_margin).
constexpr uint32_t kSeed = 4127, kPromptSeed = 5004;
constexpr uint32_t kPromptRows = 3072;
// The most rows of a prefill command of the family (Harness::run holds the
// runtime to it), and the rows of the reference's first command, the keys of
// its window.
constexpr uint32_t kCommandRows = 1024, kFirstRows = model::ExecutionLimits::prefillTokenBudget;
// The draft reads every layer.
constexpr uint32_t kLayers = 8;
// Either side of a page, of a chunk's half and of the window's edge (row 2048 is the first that drops a key), and the
// last.
constexpr std::array<uint32_t, 12> kSampledRows{0, 1, 31, 32, 1023, 1024, 2046, 2047, 2048, 2049, 2080, 3071};
// Inside a page.
constexpr uint32_t kSplitRow = 1500;
// The lanes' prompts are prefixes of the prompt, whose logits the reference holds.
constexpr uint32_t kLanes = 4;
constexpr std::array<uint32_t, kLanes> kLaneRows{1, 2, 33, 1000};
// The rows whose logits the fixture holds, in its order: each lane's last,
// the first command's last, the prompt's last, and the row of the first
// token after the prompt.
constexpr std::array<uint32_t, kLanes + 3> kLogitRows{0, 1, 32, 999, kFirstRows - 1, kPromptRows - 1, kPromptRows};
static_assert(kLayers <= model::ExecutionLimits::maximumDraftTargetLayers && kSampledRows.back() == kPromptRows - 1 &&
              kPromptRows == 3 * kCommandRows && kFirstRows == 2 * kCommandRows && kSplitRow > kCommandRows &&
              kSplitRow < kFirstRows && kSplitRow % kv::kPageTokens);

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

// Three sliding layers and a full one, twice, so that sliding layers read a full layer's rows.
model::MuseGlimmerLayout fixtureLayout(uint32_t hidden = 768) {
  model::MuseGlimmerLayout layout = gguf_fixtures::museGlimmerLayout(hidden, 1024, 1024);
  layout.layers = kLayers;
  layout.slidingLayers = 0b0111'0111;
  layout.unrotatedLayers = 0b1000'1000;
  return layout;
}

// Over random bytes a dmin of 7.5 d centres a Q4_K block on zero, and its root mean square is 258 d.
constexpr float kQ4KMin = 7.5F, kQ4KSize = 258.0F;

// Each block's root mean square is 0.75 to 1.25 of `size`.
void scaleBlocks(gguf_fixtures::Tensor &tensor, float size, std::mt19937 &rng) {
  const uint64_t blockBytes = kQuantFormats[gguf_reference::Q4K].block_bytes;
  for (uint64_t at = 0; at < tensor.data.size(); at += blockBytes) {
    const float d = (0.75F + 0.5F * float(rng() >> 8) * 0x1p-24F) * size / kQ4KSize;
    const std::array<uint16_t, 2> scales{gguf_reference::f2h(d), gguf_reference::f2h(kQ4KMin * d)};
    std::memcpy(tensor.data.data() + at, scales.data(), sizeof scales);
  }
}

// Relative to a checkpoint's sizes, each chosen so that a mechanism of the family weighs in the outputs compared.
constexpr float kTokenSize = 0.25F, kQueryKeySize = 1.0F / 128, kOutputSize = 1.0F / 16, kPostNormSize = 0.25F,
                kFinalNormSize = 40.0F;
float sizeOf(std::string_view name) {
  for (const auto &[tensor, size] :
       {std::pair{"token_embd.weight", kTokenSize}, std::pair{"attn_q.weight", kQueryKeySize},
        std::pair{"attn_k.weight", kQueryKeySize}, std::pair{"attn_v.weight", kOutputSize},
        std::pair{"attn_output.weight", kOutputSize}, std::pair{"ffn_up.weight", kOutputSize},
        std::pair{"ffn_down.weight", kOutputSize}, std::pair{"post_attention_norm.weight", kPostNormSize},
        std::pair{"post_ffw_norm.weight", kPostNormSize}, std::pair{"output_norm.weight", kFinalNormSize}})
    if (name.ends_with(tensor)) return size;
  return 1.0F;
}

// The converter's tensors, one seed each in file order from kSeed + 1, in the sizes above (sizeOf).
std::vector<gguf_fixtures::Tensor> seededTensors(const model::MuseGlimmerLayout &layout) {
  gguf_fixtures::TensorTypes types;
  for (const char *name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
                           "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "output.weight",
                           "token_embd.weight"})
    types[name] = gguf_fixtures::kQ4_K;
  std::vector<gguf_fixtures::Tensor> tensors = gguf_fixtures::museGlimmerTable(layout, types);
  uint32_t seed = kSeed;
  for (gguf_fixtures::Tensor &tensor : tensors) {
    const uint64_t inputs = tensor.dims[0], rows = tensor.dims.size() > 1 ? tensor.dims[1] : 1;
    const float size = sizeOf(tensor.name);
    std::mt19937 rng(++seed);
    if (tensor.type == gguf_fixtures::kQ4_K) {
      tensor.data = gguf_fixtures::fixture(gguf_reference::Q4K, uint32_t(rows), uint32_t(inputs), seed);
      scaleBlocks(tensor, size / std::sqrt(float(inputs)), rng);
      continue;
    }
    tensor.data = gguf_fixtures::floatValues(inputs, seed);
    const bool query = tensor.name.ends_with("attn_q_norm.weight"), key = tensor.name.ends_with("attn_k_norm.weight");
    for (uint64_t i = 0; i < inputs; ++i) {
      float value;
      std::memcpy(&value, tensor.data.data() + i * 4, 4);
      value = query ? model::MuseGlimmerLayout::queryScale : key ? 1.0F : value * size;
      std::memcpy(tensor.data.data() + i * 4, &value, 4);
    }
  }
  return tensors;
}

std::vector<uint32_t> prompt(uint32_t tokens, uint32_t rows = kPromptRows) {
  std::mt19937 rng(kPromptSeed);
  std::vector<uint32_t> ids(rows);
  for (uint32_t &id : ids) id = rng() % tokens;
  return ids;
}

model::DFlashDraftLayout draftReading(const model::MuseGlimmerLayout &layout) {
  std::array<uint32_t, kLayers> ids;
  std::iota(ids.begin(), ids.end(), 0u);
  return model::draftLayout(layout.hiddenSize, layout.vocabularySize, 1, 256, layout.rotaryTheta, ids,
                            {.longestBlock = SPLASH_DRAFT_LONG_QUERY_ROWS}, layout.rmsEpsilon);
}

// The GGUF in target/ and the draft's zero weights in draft/.
struct Fixture final {
  std::filesystem::path root;
  model::MuseGlimmerLayout layout;

  [[nodiscard]] model::ModelDescriptor descriptor() const {
    return model::makeModelDescriptor("muse-glimmer-target-test", layout, draftReading(layout),
                                      ops::visionLayout(layout.visionTower, layout.hiddenSize),
                                      model::TargetSource::Gguf, model::VisionSource::None);
  }
};

Fixture writeFixture(const std::filesystem::path &root, uint32_t hidden = 768,
                     test::SyntheticFill draft = test::SyntheticFill::Zeros) {
  const Fixture fixture{root, fixtureLayout(hidden)};
  std::filesystem::create_directories(root / "target");
  gguf_fixtures::writeMuseGlimmerGguf(root / "target" / "muse-glimmer-fixture.gguf", seededTensors(fixture.layout),
                                      fixture.layout);
  test::writeSyntheticShard(root / "draft" / "model.safetensors", test::draftTensors(draftReading(fixture.layout)),
                            draft);
  return fixture;
}

struct DispatchShape final {
  std::string pipelineName;
  uint64_t gridX = 0, gridY = 0, gridZ = 0;
  uint64_t groupX = 0, groupY = 0, groupZ = 0;
  std::vector<uint32_t> constants;
  auto operator<=>(const DispatchShape &) const = default;
};

struct RopeChunkGeometry final {
  uint32_t targetRows = 0;
  uint32_t draftRows = 0;
  float targetScale = 0.0F;
  bool operator==(const RopeChunkGeometry &) const = default;
};

struct AttentionChunkGeometry final {
  bool chunked = false;
  std::string pipelineName;
  uint32_t sequences = 0;
  uint32_t firstSequence = 0;
  uint32_t rows = 0;
  uint32_t trees = 0;
  uint32_t lastRows = 0;
  uint32_t committedTokens = 0;
  uint32_t rowBound = 0;
  uint32_t layoutRow = 0;
  uint32_t stageRow = 0;
  uint32_t chunkStride = 0;
  uint32_t pageTableEntries = 0;
  uint32_t splitCount = 0;
  uint32_t pass = 0;
  uint32_t passPages = 0;
  auto operator<=>(const AttentionChunkGeometry &) const = default;
};

struct CommandGeometry final {
  std::vector<RopeChunkGeometry> ropeChunks;
  std::vector<AttentionChunkGeometry> attentionDispatches;
  std::vector<DispatchShape> dispatches;
  bool hasAneFfnDispatch = false;
};

struct PrefillCommandRecord final {
  uint32_t offset = 0;
  uint32_t rows = 0;
  uint64_t reruns = 0;
  bool corruptedAfterCommand = false;
  std::vector<CommandGeometry> submissions;
  std::vector<std::vector<uint32_t>> targetPositions;
};

class CaptureScope final {
public:
  CaptureScope(metal::MetalBackend &backend, bool enabled) : backend_(backend), enabled_(enabled) {
    if (enabled_) metal::BackendInstrumentation::captureCommands(backend_, true);
  }
  ~CaptureScope() {
    if (enabled_) metal::BackendInstrumentation::captureCommands(backend_, false);
  }
  CaptureScope(const CaptureScope &) = delete;
  CaptureScope &operator=(const CaptureScope &) = delete;

private:
  metal::MetalBackend &backend_;
  bool enabled_;
};

class ProgramFaultScope final {
public:
  explicit ProgramFaultScope(const ane::ProgramInstrumentation::Faults &faults) {
    ane::ProgramInstrumentation::arm(faults);
  }
  ~ProgramFaultScope() { ane::ProgramInstrumentation::arm({}); }
  ProgramFaultScope(const ProgramFaultScope &) = delete;
  ProgramFaultScope &operator=(const ProgramFaultScope &) = delete;
};

DispatchShape dispatchShapeOf(const metal::ComputeDispatch &dispatch) {
  return {dispatch.pipelineName,
          dispatch.threadgroups.x,
          dispatch.threadgroups.y,
          dispatch.threadgroups.z,
          dispatch.threadsPerThreadgroup.x,
          dispatch.threadsPerThreadgroup.y,
          dispatch.threadsPerThreadgroup.z,
          dispatch.constants};
}

bool isRopeTableKernel(std::string_view pipelineName) {
  return pipelineName == "rope_build_tables" || pipelineName == "rope_build_tables_p64";
}

bool isAttentionGeometryKernel(std::string_view pipelineName) {
  return pipelineName.starts_with("attention_") || pipelineName.find("_qkv") != std::string_view::npos;
}

AttentionChunkGeometry attentionGeometryOf(std::string_view pipelineName, const SplashAttentionParams &attention,
                                           bool chunked, uint32_t pass, uint32_t passPages) {
  require(attention.sequences == 1, "expected single-sequence attention geometry in " + std::string(pipelineName));
  const SplashAttentionSequence &sequence = attention.sequence[0];
  return {chunked,
          std::string(pipelineName),
          attention.sequences,
          attention.first_sequence,
          attention.rows,
          attention.trees,
          attention.last_rows,
          sequence.committed_tokens,
          sequence.row_bound,
          sequence.layout_row,
          sequence.stage_row,
          sequence.chunk_stride,
          sequence.page_table_entries,
          sequence.split_count,
          pass,
          passPages};
}

CommandGeometry extractCommandGeometry(const metal::CapturedCommand &command) {
  CommandGeometry geometry;
  geometry.dispatches.reserve(command.dispatches.size());
  for (const metal::ComputeDispatch &dispatch : command.dispatches) {
    geometry.dispatches.push_back(dispatchShapeOf(dispatch));
    geometry.hasAneFfnDispatch = geometry.hasAneFfnDispatch || dispatch.pipelineName.starts_with("ane_ffn_");
    if (isRopeTableKernel(dispatch.pipelineName)) {
      require(dispatch.bytes.size() == 1 && dispatch.bytes[0].sizeBytes == sizeof(RopeTableParams),
              "unexpected RoPE table parameter payload in " + dispatch.pipelineName);
      RopeTableParams params{};
      std::memcpy(&params, dispatch.bytes[0].data, sizeof(params));
      geometry.ropeChunks.push_back({params.target_rows, params.draft_rows, params.target_scale});
      continue;
    }
    if (!isAttentionGeometryKernel(dispatch.pipelineName) || dispatch.bytes.empty()) continue;
    const metal::BytesBinding &first = dispatch.bytes[0];
    if (first.sizeBytes == sizeof(SplashAttentionChunkParams)) {
      SplashAttentionChunkParams params{};
      std::memcpy(&params, first.data, sizeof(params));
      geometry.attentionDispatches.push_back(
          attentionGeometryOf(dispatch.pipelineName, params.attention, true, params.pass, params.pass_pages));
    } else if (first.sizeBytes == sizeof(SplashAttentionParams)) {
      SplashAttentionParams params{};
      std::memcpy(&params, first.data, sizeof(params));
      geometry.attentionDispatches.push_back(attentionGeometryOf(dispatch.pipelineName, params, false, 0, 0));
    }
  }
  return geometry;
}

std::vector<CommandGeometry> extractCapturedGeometries(metal::MetalBackend &backend) {
  std::vector<CommandGeometry> geometries;
  for (const metal::CapturedCommand &command : metal::BackendInstrumentation::takeCapturedCommands(backend))
    geometries.push_back(extractCommandGeometry(command));
  return geometries;
}

std::vector<uint32_t> expectedTargetPositions(uint32_t offset, uint32_t rows) {
  std::vector<uint32_t> positions(uint64_t{rows} * 3);
  for (uint32_t row = 0; row < rows; ++row)
    positions[row * 3] = positions[row * 3 + 1] = positions[row * 3 + 2] = offset + row;
  return positions;
}

// The captured rows from `first` on, the last row's logits and token, and the last decode cycle's logits where one ran.
struct Run final {
  uint32_t first = 0;
  std::vector<uint16_t> captured;
  std::vector<float> logits;
  uint32_t firstToken = 0;
  std::vector<float> decoded;
  // The tokens that cycle copied from the prompt.
  size_t copied = 0;
  // The cycles' choices; none under --verify-rows all.
  std::vector<model::RuntimeInstrumentation::StepChoice> choices;
  // Commands the GPU ran again alone, as the split's work of them failed.
  uint64_t reruns = 0;
  std::vector<PrefillCommandRecord> prefill;
  std::vector<CommandGeometry> decode;
};

class Harness final : test::TargetHarness {
public:
  // `promptRows`: the most rows of a lane's prompt.
  Harness(metal::MetalBackend &backend, model::LoadedModel &model, kv::Format format = kv::Format::BFloat16,
          ops::Int8Activations int8 = ops::Int8Activations::Off, uint32_t promptRows = kPromptRows)
      : TargetHarness(backend, model, kLanes, promptRows, format, int8),
        hidden_(std::visit([](const auto &layout) { return layout.hiddenSize; }, model.descriptor.target)),
        chunkRows_(std::visit([](const auto &layout) { return model::familyPrefillRows(layout); },
                              model.descriptor.target)),
        format_(format) {}

  // `passes` a command (BatchPlan::passes); a stop token does not end the request, so every decode cycle runs.
  Run run(std::span<const uint32_t> ids, std::span<const uint32_t> commands, uint32_t passes, uint32_t cycles = 0,
          ops::AneFfn *split = nullptr, uint32_t maxNewTokens = 2,
          model::VerifyRows verifyRows = model::VerifyRows::Auto, bool corruptRetainedKvAfterFirstCommand = false,
          bool recordGeometry = false) {
    model::RuntimeContext context = this->context();
    context.verifyRows = verifyRows;
    context.aneFfn = split;
    lendSplitArena(context, split);
    model::Runtime executor(context);
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    EngineRequest request;
    request.id = ++id_;
    request.prompt.assign(ids.begin(), ids.end());
    request.maxNewTokens = maxNewTokens;
    request.flags = RequestIgnoreEndOfSequence;
    executor.beginColdRequest(request.modelView(), 0);
    const auto rows = static_cast<uint32_t>(ids.size());
    Run result;
    result.first = rows - std::min(rows, model::ExecutionLimits::draftContextTokens);
    std::optional<uint32_t> firstToken;
    uint32_t offset = 0;
    for (size_t command = 0; command < commands.size(); ++command) {
      const uint32_t count = commands[command];
      BatchPlan plan{.kind = WorkKind::Prefill, .items = {{request.id, count, offset}},
                     .decodeStage = DecodeStage::Regular, .passes = passes};
      ModelBatchItem item = windowed(ModelBatchItem{request.id, offset, count, pageTable_, 1});
      item.inputTokens = ids.subspan(offset, count);
      const bool splits = split && split->splits(count);
      const uint32_t arenaRows = chunkRows_;
      const uint32_t stepRows = splits ? split->firstStepRows(count) : count > chunkRows_ ? arenaRows : count;
      const uint64_t reruns = executor.telemetry().aneFfnReruns;
      PrefillCommandRecord record{.offset = offset, .rows = count};
      {
        const CaptureScope capture(backend_, recordGeometry);
        for (uint32_t pass = 0; pass < passes; ++pass) {
          const std::vector<ModelStepResult> results = executor.prefill(plan, std::span(&item, 1));
          require(results.size() == 1 && results[0].failure.empty(),
                  "prefill failed: " + (results.empty() ? std::string("no result") : results[0].failure));
          firstToken = results[0].firstToken;
          if (pass + 1 < passes) plan = followingPass(plan, executor.commandLimits().layers);
        }
      }
      record.reruns = executor.telemetry().aneFfnReruns - reruns;
      if (recordGeometry) {
        record.submissions = extractCapturedGeometries(backend_);
        require(!record.submissions.empty(), "prefill command captured no GPU submission");
        const CommandGeometry &executed = record.submissions.back();
        uint32_t coveredRows = 0;
        for (uint32_t chunk = 0; chunk < executed.ropeChunks.size(); ++chunk) {
          const uint32_t chunkRows = executed.ropeChunks[chunk].targetRows;
          const std::span<const uint32_t> positions = model::RuntimeInstrumentation::lastTargetPositions(executor, chunk);
          const uint64_t needed = uint64_t{chunkRows} * 3;
          require(positions.size() >= needed, "target positions buffer is smaller than the captured chunk");
          record.targetPositions.emplace_back(positions.begin(), positions.begin() + needed);
          coveredRows += chunkRows;
        }
        require(coveredRows == count, "captured RoPE table rows do not cover the prefill command");
      }
      if (corruptRetainedKvAfterFirstCommand && command == 0 && commands.size() > 1) {
        const auto retainedKeySlots = pages_->layerSpans(pageTable_.front(), 3);
        require(retainedKeySlots.front().size() >= sizeof(uint16_t), "the retained KV page has no key bytes");
        uint16_t originalKey = 0;
        constexpr uint16_t corruptedKey = 0x447AU;
        std::memcpy(&originalKey, retainedKeySlots.front().data(), sizeof(originalKey));
        require(originalKey != corruptedKey, "the retained KV key already matched the corruption value");
        std::memcpy(retainedKeySlots.front().data(), &corruptedKey, sizeof(corruptedKey));
        record.corruptedAfterCommand = true;
      }
      if (recordGeometry) result.prefill.push_back(std::move(record));
      const uint32_t begin = std::max(offset, result.first);
      offset += count;
      if (begin >= offset) continue;
      const uint32_t from = offset - count,
                     each = executor.telemetry().aneFfnReruns == reruns ? stepRows : arenaRows;
      uint32_t before = 0;
      for (uint32_t chunk = 0; chunk * each < count; ++chunk) {
        const uint32_t first = std::max(begin, from + chunk * each), last = std::min(offset, from + (chunk + 1) * each);
        if (first >= last) continue;
        const std::span<const uint16_t> captured = model::RuntimeInstrumentation::lastCapturedRows(executor, chunk, before);
        const uint64_t values = uint64_t{last - first} * kLayers * hidden_;
        require(captured.size() >= values, "a command captured fewer rows than its draft's context holds of it");
        result.captured.insert(result.captured.end(), captured.begin(), captured.begin() + values);
        before += last - first;
      }
    }
    require(offset == rows && firstToken, "the prompt's commands did not end it");
    const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(executor, 0);
    result.logits.assign(logits.begin(), logits.begin() + vocabulary_);
    result.firstToken = *firstToken;
    for (uint32_t cycle = 0, position = rows; cycle < cycles; ++cycle) {
      BatchPlan decode{.kind = WorkKind::Decode, .items = {{request.id, 0}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem step = windowed(ModelBatchItem{request.id, position, 0, pageTable_, 1});
      std::vector<ModelStepResult> decoded;
      {
        const CaptureScope capture(backend_, recordGeometry);
        decoded = executor.decode(decode, std::span(&step, 1));
      }
      require(decoded.size() == 1 && decoded[0].failure.empty(),
              "a decode cycle failed: " + (decoded.empty() ? std::string("no result") : decoded[0].failure));
      if (recordGeometry) {
        std::vector<CommandGeometry> submissions = extractCapturedGeometries(backend_);
        require(submissions.size() == 1, "decode cycle captured an unexpected number of GPU submissions");
        result.decode.push_back(std::move(submissions.front()));
      }
      position += static_cast<uint32_t>(decoded[0].outputTokens.size());
      const std::span<const float> stepLogits = model::RuntimeInstrumentation::lastLogits(executor, 0);
      result.decoded.assign(stepLogits.begin(), stepLogits.begin() + vocabulary_);
      result.copied = model::RuntimeInstrumentation::lookupChain(executor, request.id).size();
    }
    result.reruns = executor.telemetry().aneFfnReruns;
    result.choices = model::RuntimeInstrumentation::takeStepChoices(executor);
    executor.end(request.id);
    return result;
  }

  // The prompt `ids` in commands of `commands` rows, the last of which is given up `after` it was submitted, as the
  // engine does once its request was stopped: whether its split took that, and the time from then to its end.
  std::pair<bool, std::chrono::duration<double>> stop(std::span<const uint32_t> ids, std::span<const uint32_t> commands,
                                                      std::chrono::microseconds after, ops::AneFfn &split) {
    model::RuntimeContext context = this->context();
    context.aneFfn = &split;
    lendSplitArena(context, &split);
    model::Runtime executor(context);
    EngineRequest request;
    request.id = ++id_;
    request.prompt.assign(ids.begin(), ids.end());
    request.maxNewTokens = 2;
    request.flags = RequestIgnoreEndOfSequence;
    executor.beginColdRequest(request.modelView(), 0);
    std::pair<bool, std::chrono::duration<double>> result{};
    uint32_t offset = 0;
    for (size_t index = 0; index < commands.size(); ++index) {
      const uint32_t count = commands[index];
      const BatchPlan plan{.kind = WorkKind::Prefill, .items = {{request.id, count, offset}},
                           .decodeStage = DecodeStage::Regular, .passes = 1};
      ModelBatchItem item = windowed(ModelBatchItem{request.id, offset, count, pageTable_, 1});
      item.inputTokens = ids.subspan(offset, count);
      const std::unique_ptr<ModelBatchTicket> ticket =
          executor.submit(plan, std::span(&item, 1), {});
      auto from = std::chrono::steady_clock::now();
      if (index + 1 == commands.size()) {
        std::this_thread::sleep_for(after);
        from = std::chrono::steady_clock::now();
        result.first = ticket->giveUp();
      }
      const std::vector<ModelStepResult> results = ticket->wait();
      result.second = std::chrono::steady_clock::now() - from;
      require(results.size() == 1 && results[0].failure.empty(),
              "a prompt's command failed: " + (results.empty() ? std::string("no result") : results[0].failure));
      offset += count;
    }
    executor.end(request.id);
    return result;
  }

  std::vector<test::LaneLogits> runLanes(const std::vector<std::vector<uint32_t>> &prompts) {
    model::Runtime executor(context());
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    return TargetHarness::runLanes(executor, prompts, RequestIgnoreEndOfSequence);
  }

  // The draft's context after the prompt `ids`, whose draft reads `rows` in
  // place of the captured rows, in commands of the family's rows, `commandRows`.
  // With `saved`, the request first stops at it and saves its state, from
  // which a second request, on another state lane, resumes: its window, which
  // the draft's rings are rebuilt from, and the rest of the prompt. Without `rows` the draft reads the layers' own.
  std::vector<uint8_t> draftContext(std::span<const uint32_t> ids, std::span<const uint16_t> rows,
                                    uint32_t commandRows, uint32_t saved = 0, uint32_t passes = 1,
                                    ops::AneFfn *split = nullptr) {
    model::RuntimeContext context = this->context();
    context.aneFfn = split;
    lendSplitArena(context, split);
    model::Runtime executor(context);
    if (!split)
      require(executor.commandLimits().commandRows == commandRows,
              "a command does not hold " + std::to_string(commandRows) + " rows");
    model::RuntimeInstrumentation::replaceCapturedRows(executor, rows);
    const auto length = static_cast<uint32_t>(ids.size());
    EngineRequest request;
    request.id = ++id_;
    request.prompt.assign(ids.begin(), ids.end());
    request.maxNewTokens = 2;
    request.flags = RequestIgnoreEndOfSequence;
    executor.beginColdRequest(request.modelView(), 0);
    // Commands of `commandRows` rows from `offset` through `end`, with a state
    // at `end` where `state`.
    std::shared_ptr<const CompositeState> state;
    const auto prefill = [&](uint32_t offset, uint32_t end, bool capture) {
      while (offset < end) {
        const uint32_t count = std::min(commandRows, end - offset);
        BatchPlan plan{.kind = WorkKind::Prefill, .items = {{request.id, count, offset}},
                       .decodeStage = DecodeStage::Regular, .passes = passes};
        ModelBatchItem item = windowed(ModelBatchItem{request.id, offset, count, pageTable_, 1});
        item.inputTokens = ids.subspan(offset, count);
        offset += count;
        if (capture && offset == end) {
          metal::AllocationFailure refusal;
          item.stateCaptures.push_back({end, executor.reserveState(request.id, end, refusal)});
          require(item.stateCaptures.back().reservation != nullptr, "a state's buffers were refused");
        }
        for (uint32_t pass = 0; pass < passes; ++pass) {
          const std::vector<ModelStepResult> results = executor.prefill(plan, std::span(&item, 1));
          require(results.size() == 1 && results[0].failure.empty(), "a prefill command failed");
          if (!results[0].capturedStates.empty()) state = results[0].capturedStates.front();
          if (pass + 1 < passes) plan = followingPass(plan, executor.commandLimits().layers);
        }
      }
    };
    if (!saved) {
      prefill(0, length, false);
      std::vector<uint8_t> result = model::RuntimeInstrumentation::draftContext(executor, 0);
      executor.end(request.id);
      return result;
    }
    executor.setDraftContextPlan(request.id, planDraftContext(0, length, std::array{saved}));
    prefill(0, saved, true);
    require(state != nullptr, "a command saved no state");
    executor.end(request.id);
    request.id = ++id_;
    executor.beginColdRequest(request.modelView(), 1);
    require(!executor.beginRestore(request.id, saved, state, true, {}), "a RAM restore returned a read");
    executor.setDraftContextPlan(request.id, planDraftContext(saved, length, {}));
    prefill(saved, length, false);
    std::vector<uint8_t> result = model::RuntimeInstrumentation::draftContext(executor, 1);
    executor.end(request.id);
    return result;
  }

  [[nodiscard]] const ops::Linear &linear() const { return operators_.linear(); }

private:
  void lendSplitArena(model::RuntimeContext &context, ops::AneFfn *split) {
    if (!split) return;
    for (const uint64_t bytes : engine::splitArenaPieces(model_, context.operators, format_, kLanes))
      context.splitArena.push_back(backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, "test-split-arena"));
  }

  uint32_t hidden_, chunkRows_;
  kv::Format format_;
};

struct Expected final {
  std::vector<float> outputs;
  std::vector<float> logitRows;
  uint32_t tokens = 0;

  [[nodiscard]] std::span<const float> logits(uint32_t row) const {
    const auto at = std::ranges::find(kLogitRows, row);
    require(at != kLogitRows.end(), "the fixture holds no logits of row " + std::to_string(row));
    return std::span(logitRows).subspan(uint64_t(at - kLogitRows.begin()) * tokens, tokens);
  }
};

Expected readExpected(const std::filesystem::path &directory, const model::MuseGlimmerLayout &layout) {
  std::ifstream file(directory / "expected.f32", std::ios::binary);
  Expected expected{std::vector<float>(uint64_t{kLayers} * kSampledRows.size() * layout.hiddenSize),
                    std::vector<float>(kLogitRows.size() * uint64_t{layout.vocabularySize}), layout.vocabularySize};
  for (std::vector<float> *values : {&expected.outputs, &expected.logitRows})
    file.read(reinterpret_cast<char *>(values->data()), static_cast<std::streamsize>(values->size() * 4));
  require(file && file.peek() == EOF, "expected.f32 is not the fixture's outputs (" + directory.string() + ")");
  return expected;
}

// Mean |engine - reference| over mean |reference| at the sampled rows: 1.5 times the most an M4, an M5 Max and an M6
// measured. A residual stream held in bf16 exceeds them.
constexpr std::array<double, kLayers> kOutputBounds{0.0034, 0.0045, 0.0055, 0.0058, 0.0064, 0.0072, 0.0079, 0.0082};
// Twice the most the three devices measured (KL); a residual stream held in bf16 exceeds it.
constexpr double kLogitsBound = 0.00035;

// The mean absolute difference over the mean absolute value at the sampled rows from `from` on, and those rows' count.
std::pair<double, uint32_t> relativeError(const Run &run, uint32_t layer, uint32_t from, const Expected &expected,
                                          uint32_t hidden) {
  const uint64_t end = run.first + run.captured.size() / (uint64_t{kLayers} * hidden);
  double difference = 0.0, magnitude = 0.0;
  uint32_t rows = 0;
  for (uint32_t sample = 0; sample < kSampledRows.size(); ++sample) {
    const uint32_t row = kSampledRows[sample];
    if (row < from || row >= end) continue;
    require(row >= run.first, "a run captured no row " + std::to_string(row));
    ++rows;
    const uint16_t *got = run.captured.data() + (uint64_t{row - run.first} * kLayers + layer) * hidden;
    const float *want = expected.outputs.data() + (uint64_t{layer} * kSampledRows.size() + sample) * hidden;
    for (uint32_t column = 0; column < hidden; ++column) {
      difference += std::abs(widenBfloat16(got[column]) - want[column]);
      magnitude += std::abs(want[column]);
    }
  }
  return {difference / magnitude, rows};
}

struct Loaded final {
  Loaded(const char *metallib, const std::filesystem::path &fixtureDirectory,
         test::SyntheticFill draft = test::SyntheticFill::Zeros)
      : fixture(writeFixture(root.path(), 768, draft)), expected(readExpected(fixtureDirectory, fixture.layout)),
        ids(prompt(fixture.layout.vocabularySize)), backend(metallib),
        model(model::loadModel(backend, root.path(), fixture.descriptor())) {}

  test::TemporaryDirectory root{"muse-glimmer-target-test"};
  Fixture fixture;
  Expected expected;
  std::vector<uint32_t> ids;
  metal::MetalBackend backend;
  model::LoadedModel model;
};

// Whether the draft of `model` takes a prompt's context a target layer at a
// time (DFlashDraftLayout::contextByLayers).
void takeContextByLayers(model::LoadedModel &model, bool byLayers) {
  model.descriptor.draft.contextByLayers = model.draft.layout.contextByLayers = byLayers;
}

// The draft's context taken a target layer at a time against the whole projection of the layers' rows side by side:
// in the family's commands, in passes of a layer each, and resumed from a saved state, over random rows and the layers'
// own. A sum rounded to bf16 a layer moves the values by some thousandths of their size, a layer left out or read twice
// by a third.
struct DraftContextParts final {
  std::span<const uint8_t> rings;
  std::span<const uint8_t> window;
};

DraftContextParts splitDraftContext(std::span<const uint8_t> context, const model::DraftStateLayout &layout) {
  require(layout.valid(), "invalid draft state layout");
  const uint64_t ringBytes = layout.ringBytes();
  const uint64_t windowBytes = layout.windowBytes();
  require(ringBytes % sizeof(uint16_t) == 0, "a draft context ring is not whole BF16 values");
  require(context.size() == ringBytes + windowBytes, "a draft context of another size");
  return {context.first(ringBytes), context.subspan(ringBytes, windowBytes)};
}

void requireDraftWindow(std::span<const uint8_t> window, uint32_t width) {
  require(width && width % SPLASH_DRAFT_CONTEXT_GROUP == 0, "invalid draft context window width");
  require(window.size() == draft_context_window_bytes(width), "a context window of another size");
}

struct DraftWindowValue final {
  float value = 0.0F;
  float scale = 0.0F;
  bool finite = false;
};

DraftWindowValue decodeDraftWindowValue(std::span<const uint8_t> window, uint32_t width, uint32_t slot,
                                        uint32_t column) {
  constexpr uint32_t kGroup = SPLASH_DRAFT_CONTEXT_GROUP;
  const uint32_t groups = width / kGroup;
  const uint64_t parameterOffset = draft_context_codes_bytes(width) + (uint64_t{slot} * groups + column / kGroup) * 4;
  uint16_t scaleBits = 0, minimumBits = 0;
  std::memcpy(&scaleBits, window.data() + parameterOffset, sizeof(scaleBits));
  std::memcpy(&minimumBits, window.data() + parameterOffset + sizeof(scaleBits), sizeof(minimumBits));
  const float scale = widenFloat16(scaleBits, true);
  const float minimum = widenFloat16(minimumBits, true);
  const uint8_t packed = window[uint64_t{slot} * (width / 2) + column / 2];
  const uint8_t code = (column & 1) ? (packed >> 4) : (packed & 0x0Fu);
  const float value = std::fma(static_cast<float>(code), scale, minimum);
  const bool finite = std::isfinite(scale) && scale >= 0.0F && std::isfinite(minimum) && std::isfinite(value);
  return {value, scale, finite};
}

uint64_t countNonFiniteRings(std::span<const uint8_t> rings) {
  require(rings.size() % sizeof(uint16_t) == 0, "a draft context ring is not whole BF16 values");
  uint64_t nonFinite = 0;
  for (size_t at = 0; at + 1 < rings.size(); at += sizeof(uint16_t)) {
    uint16_t bits = 0;
    std::memcpy(&bits, rings.data() + at, sizeof(bits));
    if ((bits & 0x7F80) == 0x7F80) ++nonFinite;
  }
  return nonFinite;
}

uint64_t countNonFiniteWindowValues(std::span<const uint8_t> window, uint32_t width, uint32_t contextRows) {
  requireDraftWindow(window, width);
  const uint32_t populatedSlots = std::min(contextRows, SPLASH_DRAFT_SLIDING_WINDOW);
  uint64_t nonFinite = 0;
  for (uint32_t slot = 0; slot < populatedSlots; ++slot)
    for (uint32_t column = 0; column < width; ++column)
      if (!decodeDraftWindowValue(window, width, slot, column).finite) ++nonFinite;
  return nonFinite;
}

uint64_t countNonZeroUnpopulatedWindowBytes(std::span<const uint8_t> window, uint32_t width, uint32_t contextRows) {
  requireDraftWindow(window, width);
  const uint32_t populatedSlots = std::min(contextRows, SPLASH_DRAFT_SLIDING_WINDOW);
  const uint64_t codeRowBytes = width / 2;
  const uint64_t parameterRowBytes = uint64_t{width / SPLASH_DRAFT_CONTEXT_GROUP} * 4;
  const uint64_t codesBytes = draft_context_codes_bytes(width);
  uint64_t nonZero = 0;
  for (uint32_t slot = populatedSlots; slot < SPLASH_DRAFT_SLIDING_WINDOW; ++slot) {
    const std::span<const uint8_t> codes = window.subspan(uint64_t{slot} * codeRowBytes, codeRowBytes);
    const std::span<const uint8_t> parameters =
        window.subspan(codesBytes + uint64_t{slot} * parameterRowBytes, parameterRowBytes);
    nonZero += static_cast<uint64_t>(codes.size() - std::ranges::count(codes, uint8_t{0}));
    nonZero += static_cast<uint64_t>(parameters.size() - std::ranges::count(parameters, uint8_t{0}));
  }
  return nonZero;
}

double ringDistance(std::span<const uint8_t> got, std::span<const uint8_t> want) {
  require(got.size() == want.size() && got.size() % sizeof(uint16_t) == 0, "a draft context ring of another size");
  double off = 0, size = 0;
  for (size_t at = 0; at + 1 < want.size(); at += sizeof(uint16_t)) {
    uint16_t x = 0, y = 0;
    std::memcpy(&x, got.data() + at, sizeof(x));
    std::memcpy(&y, want.data() + at, sizeof(y));
    if ((x & 0x7F80) == 0x7F80 || (y & 0x7F80) == 0x7F80) return INFINITY;
    const double value = widenBfloat16(y), d = widenBfloat16(x) - value;
    off += d * d, size += value * value;
  }
  if (size == 0) return INFINITY;
  const double by = std::sqrt(off / size);
  return std::isfinite(by) ? by : INFINITY;
}

double draftWindowDistance(std::span<const uint8_t> got, std::span<const uint8_t> want, uint32_t width,
                           uint32_t contextRows) {
  requireDraftWindow(got, width);
  requireDraftWindow(want, width);
  const uint32_t populatedSlots = std::min(contextRows, SPLASH_DRAFT_SLIDING_WINDOW);
  double off = 0, size = 0;
  for (uint32_t slot = 0; slot < populatedSlots; ++slot)
    for (uint32_t column = 0; column < width; ++column) {
      const DraftWindowValue actual = decodeDraftWindowValue(got, width, slot, column);
      const DraftWindowValue expected = decodeDraftWindowValue(want, width, slot, column);
      if (!actual.finite || !expected.finite) return INFINITY;
      const double value = expected.value, d = actual.value - value;
      off += d * d, size += value * value;
    }
  if (size == 0) return INFINITY;
  const double by = std::sqrt(off / size);
  return std::isfinite(by) ? by : INFINITY;
}

uint64_t countApartDraftWindowValues(std::span<const uint8_t> got, std::span<const uint8_t> want, uint32_t width,
                                     uint32_t contextRows) {
  requireDraftWindow(got, width);
  requireDraftWindow(want, width);
  const uint32_t populatedSlots = std::min(contextRows, SPLASH_DRAFT_SLIDING_WINDOW);
  uint64_t apart = 0;
  for (uint32_t slot = 0; slot < populatedSlots; ++slot)
    for (uint32_t column = 0; column < width; ++column) {
      const DraftWindowValue actual = decodeDraftWindowValue(got, width, slot, column);
      const DraftWindowValue expected = decodeDraftWindowValue(want, width, slot, column);
      if (!actual.finite || !expected.finite) continue;
      if (!(std::abs(actual.value - expected.value) <= std::max(actual.scale, expected.scale) * 1.05F + 0.002F))
        ++apart;
    }
  return apart;
}

constexpr double kSumBound = 0.02, kResumed = 1.01;
int runContextByLayers(Loaded &loaded) {
  constexpr std::array<uint32_t, 7> kLengths{7, 40, 1000, 1024, 1500, 3072, 4120};
  const model::DraftStateLayout stateLayout = loaded.model.draft.layout.stateLayout();
  const std::vector<uint32_t> ids = prompt(loaded.fixture.layout.vocabularySize, kLengths.back());
  std::mt19937 rng(kPromptSeed + 2);
  std::vector<uint16_t> random(uint64_t{kLengths.back()} * kLayers * loaded.fixture.layout.hiddenSize);
  for (uint16_t &value : random) value = uint16_t((rng() & 0x81FF) | 0x3C00);
  int failures = 0;
  for (const bool own : {false, true})
    for (const uint32_t length : kLengths) {
      std::vector<uint8_t> neverBytes;
      bool plain = false;
      const uint32_t saved = length > 64 ? (length - 1) / kv::kPageTokens * kv::kPageTokens : 0;
      for (const auto &[passes, resumed] : {std::pair{1u, 0u}, std::pair{kLayers, 0u}, std::pair{1u, saved}}) {
        if (passes == 1 && !resumed && saved == 0 && std::exchange(plain, true)) continue;
        const auto context = [&](bool byLayers) {
          takeContextByLayers(loaded.model, byLayers);
          Harness harness(loaded.backend, loaded.model, kv::Format::BFloat16, ops::Int8Activations::Off, kLengths.back());
          return harness.draftContext(std::span(ids).first(length),
                                      own ? std::span<const uint16_t>{} : std::span<const uint16_t>(random),
                                      kCommandRows, resumed, passes);
        };
        std::vector<uint8_t> wholeBytes = context(false);
        const std::vector<uint8_t> layersBytes = context(true);
        const DraftContextParts whole = splitDraftContext(wholeBytes, stateLayout);
        const DraftContextParts layers = splitDraftContext(layersBytes, stateLayout);
        const uint64_t layersRingNonFinite = countNonFiniteRings(layers.rings);
        const uint64_t wholeRingNonFinite = countNonFiniteRings(whole.rings);
        const uint64_t layersWindowNonFinite =
            countNonFiniteWindowValues(layers.window, stateLayout.contextWidth, length);
        const uint64_t wholeWindowNonFinite =
            countNonFiniteWindowValues(whole.window, stateLayout.contextWidth, length);
        const uint64_t layersUnpopulated =
            countNonZeroUnpopulatedWindowBytes(layers.window, stateLayout.contextWidth, length);
        const uint64_t wholeUnpopulated =
            countNonZeroUnpopulatedWindowBytes(whole.window, stateLayout.contextWidth, length);
        const double by = ringDistance(layers.rings, whole.rings);
        const double windowBy = draftWindowDistance(layers.window, whole.window, stateLayout.contextWidth, length);
        const bool another = !std::ranges::equal(layers.rings, whole.rings);
        const bool ringsFinite = !layersRingNonFinite && !wholeRingNonFinite;
        const bool windowValid =
            !layersWindowNonFinite && !wholeWindowNonFinite && !layersUnpopulated && !wholeUnpopulated;
        bool ok = false;
        if (resumed) {
          const DraftContextParts never = splitDraftContext(neverBytes, stateLayout);
          const double wholeFromNever = ringDistance(whole.rings, never.rings);
          const double layersFromNever = ringDistance(layers.rings, never.rings);
          const bool near = std::isfinite(wholeFromNever) && wholeFromNever > 0 && std::isfinite(layersFromNever) &&
                            layersFromNever <= kResumed * wholeFromNever && std::isfinite(by) && by < wholeFromNever;
          ok = near && another && ringsFinite && windowValid;
          std::printf("%sthe draft's context a layer at a time, %u rows, resumed at %u, of %s rows: %.5f of its size "
                      "from the context never saved, the whole projection's %.5f, %.5f between the two, window "
                      "%.5f%s\n",
                      ok ? "" : "FAIL: ", length, resumed, own ? "the layers'" : "random", layersFromNever,
                      wholeFromNever, by, windowBy,
                      another ? "" : ": the same bits, so not taken a layer at a time");
        } else {
          const bool near = std::isfinite(by) && by <= kSumBound;
          ok = near && another && ringsFinite && windowValid;
          std::printf("%sthe draft's context a layer at a time, %u rows%s, of %s rows: %.5f of its size from the whole "
                      "projection's (bound %.3g), window %.5f%s\n",
                      ok ? "" : "FAIL: ", length, passes == 1 ? "" : " in passes of a layer",
                      own ? "the layers'" : "random", by, kSumBound, windowBy,
                      another ? "" : ": the same bits, so not taken a layer at a time");
        }
        if (!ringsFinite || !windowValid)
          std::printf("  rings non-finite: layers %llu, whole %llu; window non-finite: layers %llu, whole %llu; "
                      "unpopulated window bytes: layers %llu, whole %llu\n",
                      static_cast<unsigned long long>(layersRingNonFinite),
                      static_cast<unsigned long long>(wholeRingNonFinite),
                      static_cast<unsigned long long>(layersWindowNonFinite),
                      static_cast<unsigned long long>(wholeWindowNonFinite),
                      static_cast<unsigned long long>(layersUnpopulated),
                      static_cast<unsigned long long>(wholeUnpopulated));
        failures += !ok;
        if (!resumed && passes == 1) neverBytes = std::move(wholeBytes);
      }
    }
  takeContextByLayers(loaded.model, false);
  return failures;
}

// The draft's context of prompts of the family's chunks against commands of
// 2,048 rows (kFirstRows), the same bytes, and of restored prompts too.
int runContext(Loaded &loaded) {
  const uint32_t tokens = loaded.fixture.layout.vocabularySize;
  const model::DraftStateLayout stateLayout = loaded.model.draft.layout.stateLayout();
  const uint32_t hidden = stateLayout.contextWidth;
  constexpr std::array<uint32_t, 11> kLengths{1000, 1024, 1048, 2040, 2048, 2072, 3072, 4000, 4096, 4120, 5000};
  const std::vector<uint32_t> ids = prompt(tokens, kLengths.back());
  std::mt19937 rng(kPromptSeed + 1);
  std::vector<uint16_t> rows(uint64_t{kLengths.back()} * kLayers * loaded.fixture.layout.hiddenSize);
  // bf16 of an exponent from 2^-7 to 2^-4, either sign.
  for (uint16_t &value : rows) value = uint16_t((rng() & 0x81FF) | 0x3C00);
  auto &family = std::get<model::MuseGlimmerLayout>(loaded.model.descriptor.target);
  const uint32_t own = family.prefillRows;
  int failures = 0;
  const auto context = [&](uint32_t length, uint32_t commandRows, uint32_t saved) {
    family.prefillRows = commandRows == kFirstRows ? kFirstRows : own;
    Harness harness(loaded.backend, loaded.model, kv::Format::BFloat16, ops::Int8Activations::Off, kLengths.back());
    return harness.draftContext(std::span(ids).first(length), rows, commandRows, saved);
  };
  const auto check = [&](uint32_t length, uint32_t saved, const std::vector<uint8_t> &gotBytes,
                         const std::vector<uint8_t> &wantBytes) {
    const DraftContextParts got = splitDraftContext(gotBytes, stateLayout);
    const DraftContextParts want = splitDraftContext(wantBytes, stateLayout);
    size_t apart = 0, rounded = 0, unset = 0;
    for (size_t at = 0; at + 1 < got.rings.size(); at += sizeof(uint16_t)) {
      uint16_t x = 0, y = 0;
      std::memcpy(&x, got.rings.data() + at, sizeof(x));
      std::memcpy(&y, want.rings.data() + at, sizeof(y));
      if ((x & 0x7F80) == 0x7F80 || (y & 0x7F80) == 0x7F80) {
        ++unset;
        continue;
      }
      if (x == y) continue;
      const float a = widenBfloat16(x), b = widenBfloat16(y);
      ++(std::abs(a - b) <= std::max(std::abs(b) / 64, 0.002F) ? rounded : apart);
    }
    const bool windowSame = std::ranges::equal(got.window, want.window);
    const uint64_t gotWindowNonFinite = countNonFiniteWindowValues(got.window, hidden, length);
    const uint64_t wantWindowNonFinite =
        windowSame ? gotWindowNonFinite : countNonFiniteWindowValues(want.window, hidden, length);
    const uint64_t gotUnpopulated = countNonZeroUnpopulatedWindowBytes(got.window, hidden, length);
    const uint64_t wantUnpopulated =
        windowSame ? gotUnpopulated : countNonZeroUnpopulatedWindowBytes(want.window, hidden, length);
    const uint64_t windowValues =
        windowSame ? 0 : countApartDraftWindowValues(got.window, want.window, hidden, length);
    const bool windowValid = !gotWindowNonFinite && !wantWindowNonFinite && !gotUnpopulated && !wantUnpopulated;
    const bool same = !apart && !unset && windowValid && (windowSame || (rounded && !windowValues));
    std::printf("%sdraft context after a prompt of %u rows%s: of %zu values %zu apart, %zu rounded, %zu not finite, "
                "window %s, %llu of its values apart\n",
                same ? "" : "FAIL: ", length, saved ? (", resumed at " + std::to_string(saved)).c_str() : "",
                got.rings.size() / sizeof(uint16_t), apart, rounded, unset, windowSame ? "the same" : "another",
                static_cast<unsigned long long>(windowValues));
    if (!windowValid)
      std::printf("  window non-finite: got %llu, want %llu; unpopulated window bytes: got %llu, want %llu\n",
                  static_cast<unsigned long long>(gotWindowNonFinite),
                  static_cast<unsigned long long>(wantWindowNonFinite),
                  static_cast<unsigned long long>(gotUnpopulated),
                  static_cast<unsigned long long>(wantUnpopulated));
    failures += !same;
  };
  for (const uint32_t length : kLengths) {
    const std::vector<uint8_t> coldBytes = context(length, kFirstRows, 0);
    const DraftContextParts cold = splitDraftContext(coldBytes, stateLayout);
    const size_t written = cold.rings.size() * std::min(length, kFirstRows) / kFirstRows;
    require(cold.rings.size() - std::ranges::count(cold.rings, uint8_t{0}) > written / 2,
            "the hashed draft left its context mostly zero");
    check(length, 0, context(length, kCommandRows, 0), coldBytes);
    // A state saved at the last page before the end, and one half way: its
    // window, of up to 2,048 rows, the draft rebuilds whole in commands of
    // 2,048 rows and in parts in the family's.
    for (const uint32_t saved : {(length - 1) / kv::kPageTokens * kv::kPageTokens, length / 2 / 32 * 32})
      check(length, saved, context(length, kCommandRows, saved), context(length, kFirstRows, saved));
  }
  family.prefillRows = own;
  return failures;
}

std::vector<std::vector<uint32_t>> lanePrompts(const std::vector<uint32_t> &ids) {
  std::vector<std::vector<uint32_t>> prompts;
  for (const uint32_t rows : kLaneRows) prompts.emplace_back(ids.begin(), ids.begin() + rows);
  return prompts;
}

// Which decode cycles run their draft, and which leave the next one's layers behind them, a tail.
int runDraftDecisions(Harness &harness, metal::MetalBackend &backend, std::span<const uint32_t> ids) {
  int failures = 0;
  const auto check = [&](bool holds, const char *what) {
    std::printf("%s%s\n", holds ? "" : "FAIL: ", what);
    failures += !holds;
  };
  const auto run = [&](std::span<const uint32_t> prompt, uint32_t cycles, uint32_t tokensLeft,
                       model::VerifyRows verifyRows = model::VerifyRows::Auto) {
    return harness.run(prompt, std::array{static_cast<uint32_t>(prompt.size())}, 1, cycles, nullptr, tokensLeft,
                       verifyRows);
  };
  // Rows, a token and the rows again, after which the target selects that token.
  const auto copyOf = [&](std::span<const uint32_t> rows) {
    std::vector<uint32_t> copy(rows.begin(), rows.end());
    copy.push_back(0);
    copy.insert(copy.end(), rows.begin(), rows.end());
    for (uint32_t tries = 0; tries < 8; ++tries) copy[rows.size()] = run(copy, 0, 2).firstToken;
    return copy;
  };
  // Its first token is sure, a block of its tokens is not.
  const std::vector<uint32_t> copy = copyOf(ids.first(40));
  const auto kernels = [&](uint32_t tokensLeft, model::VerifyRows verifyRows) {
    metal::BackendInstrumentation::captureCommands(backend, true);
    require(run(copy, 1, tokensLeft, verifyRows).copied, "a cycle copied nothing");
    metal::BackendInstrumentation::captureCommands(backend, false);
    std::vector<std::string> names;
    for (const metal::CapturedCommand &command : metal::BackendInstrumentation::takeCapturedCommands(backend))
      for (const metal::ComputeDispatch &dispatch : command.dispatches) names.push_back(dispatch.pipelineName);
    return names;
  };
  const auto drafts = [](const std::vector<std::string> &names) {
    return std::ranges::find(names, "draft_select_tree") != names.end();
  };
  const std::vector<std::string> two = kernels(2, model::VerifyRows::All);
  check(drafts(two) && two == kernels(64, model::VerifyRows::All),
        "a copy under --verify-rows all: the draft, and the same kernels with two tokens left as with 64");
  check(!drafts(kernels(2, model::VerifyRows::Auto)), "a cycle whose one copied token is sure: no draft");
  const auto continues = [&](std::span<const uint32_t> prompt) {
    return run(prompt, 2, 64).choices.at(1).continuesTail;
  };
  check(continues(ids.first(40)), "two cycles in a row: the second continues the tail of the first");
  // A block after a match of 63 tokens is not sure; after the longest, of 64, it is.
  check(!continues(copyOf(ids.first(62))), "a cycle whose next block is sure, though its own is not: no tail");
  return failures;
}

int runComparisons(Loaded &loaded) {
  const model::MuseGlimmerLayout &layout = loaded.fixture.layout;
  const Expected &expected = loaded.expected;
  const std::span<const uint32_t> ids = loaded.ids;
  int failures = 0;
  // The run's captured rows from `from` on, and its last row's logits against the reference's of `row`.
  const auto check = [&](const char *what, const Run &run, uint32_t from, uint32_t row) {
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      const auto [error, rows] = relativeError(run, layer, from, expected, layout.hiddenSize);
      const bool within = rows && error <= kOutputBounds[layer];
      std::printf("%s%s, layer %u's output at %u rows: mean|d|/mean|ref| %.5f (bound %.4f)\n", within ? "" : "FAIL: ",
                  what, layer, rows, error, kOutputBounds[layer]);
      failures += !within;
    }
    const double kl = test::klDivergence(expected.logits(row), run.logits);
    std::printf("%s%s, row %u's logits: KL %.3g (bound %.3g)\n", kl <= kLogitsBound ? "" : "FAIL: ", what, row, kl,
                kLogitsBound);
    failures += !(kl <= kLogitsBound);
  };
  Harness harness(loaded.backend, loaded.model);
  const std::array<uint32_t, 2> first{kCommandRows, kCommandRows};
  check("the first 2048 rows in two commands", harness.run(ids.first(kFirstRows), first, 1), 0, kFirstRows - 1);
  // The prompt in two commands: the second's rows read the K/V the first
  // left, its sliding layers' rows their window's keys and its full layers'
  // every key; then a decode step, whose first row is the first token.
  const std::array<uint32_t, 3> whole{kCommandRows, kCommandRows, kCommandRows};
  const Run run = harness.run(ids, whole, 1, 1);
  check("the prompt in three commands of 1024 rows", run, kFirstRows, kPromptRows - 1);
  const std::array<uint32_t, 4> split{kCommandRows, kSplitRow - kCommandRows, kCommandRows,
                                      kPromptRows - kSplitRow - kCommandRows};
  check("the prompt in commands split at row 1500", harness.run(ids, split, 1), kSplitRow, kPromptRows - 1);
  const std::span<const float> last = expected.logits(kPromptRows - 1);
  const auto selected = static_cast<uint32_t>(std::ranges::max_element(last) - last.begin());
  const double decodeKl = test::klDivergence(expected.logits(kPromptRows), run.decoded);
  const bool decoded = run.firstToken == selected && decodeKl <= kLogitsBound;
  std::printf("%sa decode step after the prompt: first token %u (the reference's %u), its row's logits KL %.3g "
              "(bound %.3g)\n",
              decoded ? "" : "FAIL: ", run.firstToken, selected, decodeKl, kLogitsBound);
  failures += !decoded;
  const std::vector<test::LaneLogits> lanes = harness.runLanes(lanePrompts(loaded.ids));
  bool finite = true;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const double kl = test::klDivergence(expected.logits(kLaneRows[lane] - 1), lanes[lane].prompt);
    std::printf("%slane %u of %u, a prompt of %u rows, its logits: KL %.3g (bound %.3g)\n",
                kl <= kLogitsBound ? "" : "FAIL: ", lane, kLanes, kLaneRows[lane], kl, kLogitsBound);
    failures += !(kl <= kLogitsBound);
    finite = finite && std::ranges::all_of(lanes[lane].step, [](float logit) { return std::isfinite(logit); });
  }
  std::printf("%sfour lanes: a decode step of the four ran\n", finite ? "" : "FAIL: ");
  failures += !finite;
  metal::BackendInstrumentation::captureCommands(loaded.backend, true);
  static_cast<void>(Harness(loaded.backend, loaded.model, kv::Format::Int8, ops::Int8Activations::On)
                        .run(ids, whole, 1, 1));
  bool bf16 = true;
  for (const metal::CapturedCommand &command : metal::BackendInstrumentation::takeCapturedCommands(loaded.backend))
    for (const metal::ComputeDispatch &dispatch : command.dispatches)
      bf16 = bf16 && !dispatch.pipelineName.starts_with("attention_q8q");
  std::printf("%sINT8 activations over INT8 K/V: bf16 queries\n", bf16 ? "" : "FAIL: ");
  failures += !bf16;
  metal::BackendInstrumentation::captureCommands(loaded.backend, false);
  return failures + runDraftDecisions(harness, loaded.backend, ids);
}

// On the kernels as serving compiles them.
int runBitwise(Loaded &loaded) {
  int failures = runComparisons(loaded);
  const std::span<const uint32_t> ids = loaded.ids;
  const uint32_t tokens = loaded.fixture.layout.vocabularySize;
  const auto check = [&](bool same, const std::string &what) {
    std::printf("%s%s\n", same ? "" : "FAIL: ", what.c_str());
    failures += !same;
  };
  // Stopped between every two layers, a command computes what it computes whole.
  Harness harness(loaded.backend, loaded.model);
  const std::array<uint32_t, 3> whole{kCommandRows, kCommandRows, kCommandRows};
  const Run run = harness.run(ids, whole, 1), cut = harness.run(ids, whole, kLayers);
  check(cut.captured == run.captured && cut.logits == run.logits,
        "the prompt's commands in passes of one layer each: the whole commands' bits");
  // So do commands of few rows: the norm a pass leaves its next is plain rows, whose Table16 the projection prepares
  // (Apple9).
  const std::array<uint32_t, 2> few{24, 16};
  const Run fewRun = harness.run(ids.first(40), few, 1), fewCut = harness.run(ids.first(40), few, kLayers);
  check(fewCut.captured == fewRun.captured && fewCut.logits == fewRun.logits,
        "a prompt in commands of 24 and 16 rows, in passes of one layer each: the whole commands' bits");
  // The Neural Engine splits rows of 1024 values, not 768. An evaluation that fails has the GPU alone run the command's
  // layers again, in its own chunks.
  const test::TemporaryDirectory root{"muse-glimmer-split-test"};
  Fixture fixture = writeFixture(root.path(), 1024);
  fixture.layout.splitPrefillSteps = 4;
  model::LoadedModel model = model::loadModel(loaded.backend, root.path(), fixture.descriptor());
  Harness wide(loaded.backend, model);
  const ops::ExecutionPlans operators(loaded.backend.capabilities(), ops::Int8Activations::Off);
  const auto equal = [](const Run &a, const Run &b) {
    return a.captured == b.captured && a.logits == b.logits && a.decoded == b.decoded;
  };
  const Run alone = wide.run(ids, whole, 1, 1);
  const auto split = [&](uint64_t failing) {
    ane::ProgramInstrumentation::arm({.failingEvaluation = failing});
    ops::AneFfn ane(loaded.backend, operators.linear(), model::aneFfnLayers(model), {1, 1},
                    {ops::AneFfn::kMinimumRows, ops::AneFfn::kTwoStepRows}, nullptr, std::nullopt,
                    ops::AneFfn::End::PostNorm);
    const Run run = wide.run(ids, whole, 1, 1, &ane);
    require(ane.retired() == (failing != 0), "the split stopped without a fault, or not at one");
    return run;
  };
  check(!equal(split(0), alone), "split commands: other bits than the GPU alone's");
  for (const uint64_t failing : {3u, 9u, 15u})
    check(equal(split(failing), alone),
          "split commands whose evaluation " + std::to_string(failing) + " failed: the GPU alone's bits");
  const std::vector<std::vector<uint32_t>> prompts = lanePrompts(loaded.ids);
  const std::vector<test::LaneLogits> lanes = harness.runLanes(prompts);
  // A lane reads its own pages and rows alone, so other prompts beside it change no bit.
  std::vector<std::vector<uint32_t>> others = prompts;
  for (uint32_t lane = 1; lane < kLanes; ++lane)
    for (uint32_t &id : others[lane]) id = (id + 101) % tokens;
  check(harness.runLanes(others)[0] == lanes[0], "lane 0 beside other prompts of the same lengths: the same bits");
  const std::vector<test::LaneLogits> same =
      harness.runLanes(std::vector<std::vector<uint32_t>>(kLanes, prompts[2]));
  bool alike = true;
  for (uint32_t lane = 1; lane < kLanes; ++lane) alike = alike && same[lane] == same[0];
  check(alike, "four lanes of one prompt: the same bits on every lane");
  return failures;
}

} // namespace

namespace {

// A Muse Glimmer whose FFN has eight units for the split, two beside the
// Neural Engine's six, and whose attention is as wide as the family's.
Fixture writeSplitFixture(const std::filesystem::path &root, test::SyntheticFill draft = test::SyntheticFill::Zeros) {
  Fixture fixture;
  fixture.root = root;
  const model::MuseGlimmerLayout own = fixtureLayout();
  fixture.layout = gguf_fixtures::museGlimmerLayout(2048, 1024, 4096);
  fixture.layout.layers = own.layers;
  fixture.layout.slidingLayers = own.slidingLayers;
  fixture.layout.unrotatedLayers = own.unrotatedLayers;
  std::filesystem::create_directories(root / "target");
  gguf_fixtures::writeMuseGlimmerGguf(root / "target" / "muse-glimmer-fixture.gguf", seededTensors(fixture.layout),
                                      fixture.layout);
  test::writeSyntheticShard(root / "draft" / "model.safetensors", test::draftTensors(draftReading(fixture.layout)),
                            draft);
  return fixture;
}

// The largest distance of a layer's captured rows, as a share of their size.
double farthestLayer(const Run &expected, const Run &got, uint32_t hidden) {
  if (expected.captured.size() != got.captured.size() || got.captured.empty()) return INFINITY;
  std::array<double, kLayers> error{}, size{};
  for (size_t index = 0; index < got.captured.size(); ++index) {
    const size_t layer = index / hidden % kLayers;
    const double value = widenBfloat16(expected.captured[index]), off = widenBfloat16(got.captured[index]) - value;
    error[layer] += off * off, size[layer] += value * value;
  }
  double most = 0;
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    const double by = std::sqrt(error[layer] / size[layer]);
    most = std::isfinite(by) ? std::max(most, by) : INFINITY;
  }
  return most;
}

template <class T>
std::vector<T> sortedCopy(std::vector<T> values) {
  std::ranges::sort(values);
  return values;
}

template <class T>
std::vector<T> combinedSorted(const std::vector<T> &first, const std::vector<T> &second) {
  std::vector<T> combined;
  combined.reserve(first.size() + second.size());
  combined.insert(combined.end(), first.begin(), first.end());
  combined.insert(combined.end(), second.begin(), second.end());
  std::ranges::sort(combined);
  return combined;
}

template <class Fail>
void checkRecoveryGeometry(const Run &control, const Run &recovered, const std::string &label, const Fail &fail) {
  if (control.prefill.size() != 3 || control.decode.size() != 1) {
    fail(label + ": control did not record 3 prefill commands and 1 decode cycle");
    return;
  }
  if (recovered.prefill.size() != 2 || recovered.decode.size() != 1) {
    fail(label + ": recovery did not record 2 prefill commands and 1 decode cycle");
    return;
  }
  for (size_t index = 0; index < control.prefill.size(); ++index) {
    const PrefillCommandRecord &command = control.prefill[index];
    if (command.reruns || command.submissions.size() != 1 || command.submissions.front().hasAneFfnDispatch) {
      fail(label + ": control prefill command " + std::to_string(index) + " did not run once on the GPU alone");
      return;
    }
  }
  if (control.prefill[0].submissions[0].ropeChunks.size() != 1 ||
      control.prefill[1].submissions[0].ropeChunks.size() != 1 ||
      control.prefill[2].submissions[0].ropeChunks.size() != 1) {
    fail(label + ": control prefill commands did not each build one RoPE chunk");
    return;
  }
  const float scale = control.prefill[0].submissions[0].ropeChunks[0].targetScale;
  const std::vector<RopeChunkGeometry> expectedControlRope{{2048, 0, scale}, {2048, 2047, scale}, {1, 1, scale}};
  for (size_t index = 0; index < 3; ++index)
    if (control.prefill[index].submissions[0].ropeChunks[0] != expectedControlRope[index])
      fail(label + ": control prefill command " + std::to_string(index) + " had unexpected RoPE chunk rows");
  const std::vector<std::vector<uint32_t>> expectedControlPositions{
      expectedTargetPositions(0, 2048), expectedTargetPositions(2048, 2048), expectedTargetPositions(4096, 1)};
  for (size_t index = 0; index < 3; ++index)
    if (control.prefill[index].targetPositions != std::vector<std::vector<uint32_t>>{expectedControlPositions[index]})
      fail(label + ": control prefill command " + std::to_string(index) + " had unexpected target positions");

  const PrefillCommandRecord &first = recovered.prefill[0];
  if (first.reruns != 1 || first.submissions.size() != 2) {
    fail(label + ": recovery prefill command 0 recorded " + std::to_string(first.reruns) + " reruns and " +
         std::to_string(first.submissions.size()) + " submissions");
    return;
  }
  const CommandGeometry &attempt = first.submissions[0];
  const CommandGeometry &rerun = first.submissions[1];
  const std::vector<RopeChunkGeometry> expectedSplitRope{
      {1024, 0, scale}, {1024, 0, scale}, {1024, 1023, scale}, {1024, 1024, scale}};
  if (!attempt.hasAneFfnDispatch || attempt.ropeChunks != expectedSplitRope)
    fail(label + ": failed split attempt did not use the 4x1024 ANE split geometry");
  std::vector<uint32_t> splitOffsets;
  bool splitAttentionMatches = !attempt.attentionDispatches.empty();
  for (const AttentionChunkGeometry &dispatch : attempt.attentionDispatches) {
    if (dispatch.rowBound != 1024 || dispatch.chunkStride != 1024) splitAttentionMatches = false;
    splitOffsets.push_back(dispatch.committedTokens);
  }
  std::ranges::sort(splitOffsets);
  splitOffsets.erase(std::unique(splitOffsets.begin(), splitOffsets.end()), splitOffsets.end());
  const std::vector<uint32_t> expectedSplitOffsets{0, 1024, 2048, 3072};
  if (!splitAttentionMatches || splitOffsets != expectedSplitOffsets)
    fail(label + ": failed split attempt attention parameters did not cover 4x1024 chunks");

  if (rerun.hasAneFfnDispatch) fail(label + ": GPU rerun emitted ANE FFN split dispatches");
  const std::vector<RopeChunkGeometry> controlFirstRope{expectedControlRope[0], expectedControlRope[1]};
  if (rerun.ropeChunks != controlFirstRope)
    fail(label + ": GPU rerun RoPE chunks do not match control {2048, 2048}");
  const std::vector<AttentionChunkGeometry> controlFirstAttention = combinedSorted(
      control.prefill[0].submissions[0].attentionDispatches, control.prefill[1].submissions[0].attentionDispatches);
  if (controlFirstAttention.empty() || sortedCopy(rerun.attentionDispatches) != controlFirstAttention)
    fail(label + ": GPU rerun attention geometry does not match control {2048, 2048}");
  const std::vector<DispatchShape> controlFirstDispatches =
      combinedSorted(control.prefill[0].submissions[0].dispatches, control.prefill[1].submissions[0].dispatches);
  if (controlFirstDispatches.empty() || sortedCopy(rerun.dispatches) != controlFirstDispatches)
    fail(label + ": GPU rerun dispatch shapes do not match control {2048, 2048}");
  const std::vector<std::vector<uint32_t>> expectedRerunPositions{
      expectedControlPositions[0], expectedControlPositions[1]};
  if (first.targetPositions != expectedRerunPositions)
    fail(label + ": GPU rerun target positions do not match control {2048, 2048}");

  const PrefillCommandRecord &continuation = recovered.prefill[1];
  const PrefillCommandRecord &controlContinuation = control.prefill[2];
  if (continuation.reruns || continuation.submissions.size() != 1 || continuation.submissions[0].hasAneFfnDispatch) {
    fail(label + ": continuation prefill command did not run once on the GPU alone");
    return;
  }
  const CommandGeometry &cont = continuation.submissions[0];
  const CommandGeometry &controlCont = controlContinuation.submissions[0];
  if (controlCont.attentionDispatches.empty() || cont.ropeChunks != controlCont.ropeChunks ||
      cont.attentionDispatches != controlCont.attentionDispatches ||
      cont.dispatches != controlCont.dispatches ||
      continuation.targetPositions != controlContinuation.targetPositions)
    fail(label + ": continuation prefill command geometry does not match control");

  if (control.decode[0].attentionDispatches.empty() || recovered.decode[0].hasAneFfnDispatch ||
      recovered.decode[0].attentionDispatches != control.decode[0].attentionDispatches ||
      recovered.decode[0].dispatches != control.decode[0].dispatches)
    fail(label + ": recovered decode cycle geometry does not match control");
}

// Prompts through the split whose Neural Engine weights are constants of a
// program a layer (ops::AneFfn::takeLayers), without the attention's output
// projection and with it, whose steps roll (QwenTarget::addPrefillLayers),
// against the GPU alone and the weights fed in: commands of 3 to 8 steps, a
// last step of fewer rows, commands behind one another, and one of two steps,
// which does not roll. Every layer's output at the last 2,048 rows is as near
// to the GPU's as with the weights fed in, the output projection's rounding
// aside, the first token is the GPU's, and the same prompt gives the same bits.
int runLayerPrograms(const char *metallib, bool useMatrix) {
  if (const std::optional<std::string> why = ane::unavailable()) {
    std::printf("SKIP layer programs: %s\n", why->c_str());
    return 0;
  }
  // A line at a time: a test that hangs shows where.
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const test::TemporaryDirectory root("muse-glimmer-split-test"), cache("muse-glimmer-split-programs");
  const Fixture fixture = writeSplitFixture(root.path(), test::SyntheticFill::Hashed);
  metal::MetalBackend backend(metallib);
  constexpr uint32_t kSteps = 8, kMost = kSteps * ops::AneFfn::kStepRows, kUnits = 6;
  // The rows of a command the split takes, as a server's start sets them; its arenas hold the GPU's own commands too.
  model::ModelDescriptor descriptor = fixture.descriptor();
  auto &family = std::get<model::MuseGlimmerLayout>(descriptor.target);
  family.prefillRows = ops::AneFfn::kMaximumRows;
  family.splitPrefillRows = 2 * ops::AneFfn::kMaximumRows;
  family.splitPrefillSteps = kSteps;
  model::LoadedModel model = model::loadModel(backend, root.path(), descriptor);
  Harness harness(backend, model, kv::Format::BFloat16, ops::Int8Activations::Off, kMost);
  const uint32_t hidden = fixture.layout.hiddenSize;
  const std::vector<uint32_t> ids = prompt(fixture.layout.vocabularySize, kMost);
  const std::vector<ops::SwiGluProjections> ffns = model::aneFfnLayers(model);
  const std::vector<const ops::Projection *> outputs = model::aneAttentionOutputs(model);
  int failures = 0;
  const auto fail = [&](const std::string &what) {
    std::printf("FAIL layer programs: %s\n", what.c_str());
    ++failures;
  };
  require(outputs.size() == ffns.size(), "the family's attention outputs are not given to the split");
  // The CPU takes a unit and the attention's gate where it can, as it does for a server.
  const std::vector<ops::AttentionGate> gates =
      useMatrix ? model::aneFfnGates(backend, model) : std::vector<ops::AttentionGate>{};
  require(gates.empty() == !useMatrix, "the family's attention gates are not given to the split");
  const ops::AneFfn::Shares shares{.oneStep = kUnits, .twoSteps = kUnits, .cpu = gates.empty() ? 0u : 1u,
                                   .gate = gates.empty() ? 0u : gates.front().gate.blocks().segments.front().outputSize,
                                   .steps = kSteps};
  const auto splitOf = [&] {
    return std::make_unique<ops::AneFfn>(backend, harness.linear(), ffns, shares,
                                         ops::AneFfn::Rows{ops::AneFfn::kLeastCommandRows, ops::AneFfn::kLeastStagedRows}, nullptr,
                                         std::nullopt, ops::AneFfn::End::PostNorm, std::vector<metal::MetalBuffer>{}, gates);
  };
  const auto programs = [&](bool projections) {
    std::vector<ops::AneLayers::Layer> layers;
    for (size_t index = 0; index < ffns.size(); ++index)
      layers.push_back({ffns[index].gate, ffns[index].up, ffns[index].down, projections ? outputs[index] : nullptr});
    auto made = std::make_unique<ops::AneLayers>(backend, layers, ops::AneLayers::Options{kUnits * 512},
                                                 projections ? "with outputs" : "without", cache.path(),
                                                 ane::Program::Limits{std::chrono::seconds(120), {}});
    for (uint32_t layer = 0; layer < made->layers(); ++layer)
      if (!made->kept(layer)) made->build(layer);
    return made;
  };
  const std::unique_ptr<ops::AneFfn> fed = splitOf(), own = splitOf(), rolling = splitOf();
  for (const auto &[split, projections] : {std::pair{own.get(), false}, std::pair{rolling.get(), true}}) {
    const uint64_t before = split->allocatedBytes(), planned = ops::AneFfn::layersBytes(ffns, programs(projections)->source(), shares);
    split->takeLayers(ffns, programs(projections), 2, 2);
    const auto requireWarm = [&](const char *name) {
      const size_t beforeProbe = metal::BackendInstrumentation::cachedPipelines(backend);
      metal::ComputeDispatch probe;
      probe.pipelineName = name;
      backend.preparePipelines({&probe, 1});
      require(metal::BackendInstrumentation::cachedPipelines(backend) == beforeProbe,
              std::string("prepared layers missed Metal warmup for ") + name);
    };
    requireWarm("ane_ffn_turn");
    requireWarm("ane_ffn_turned_int8");
    requireWarm(shares.cpu ? "ane_ffn_join_product_cpu" : "ane_ffn_join_product");
    if (projections) {
      requireWarm("ane_ffn_rotate_wide");
      requireWarm("ane_ffn_join_projection");
    }
    // Metal rounds a small buffer to less than a page.
    const uint64_t taken = split->allocatedBytes() - before;
    require(taken <= planned && planned - taken < 256 * 1024, "the programs' buffers take " + std::to_string(split->allocatedBytes() - before) +
                                                             " bytes, not the " + std::to_string(planned) + " a memory plan counts");
  }
  const std::vector<std::vector<uint32_t>> prompts{{4096}, {3500}, {3072}, {2048}, {8192}, {4096, 4096}, {3072, 700}};
  for (const std::vector<uint32_t> &commands : prompts) {
    const uint32_t rows = std::accumulate(commands.begin(), commands.end(), 0u);
    std::string label = std::to_string(rows) + " rows in " + std::to_string(commands.size());
    const std::span<const uint32_t> given = std::span(ids).first(rows);
    std::vector<uint32_t> chunks;
    for (uint32_t left = rows; left; left -= chunks.back()) chunks.push_back(std::min(left, kCommandRows));
    const Run alone = harness.run(given, chunks, 1, true);
    const Run a = harness.run(given, commands, 1, true, fed.get()), b = harness.run(given, commands, 1, true, own.get()),
              c = harness.run(given, commands, 1, true, rolling.get()), again = harness.run(given, commands, 1, true, rolling.get());
    const double byFed = farthestLayer(alone, a, hidden), byOwn = farthestLayer(alone, b, hidden),
                 byRolling = farthestLayer(alone, c, hidden);
    std::printf("  %s: %.3f%% fed in, %.3f%% a program a layer, %.3f%% with the output projection\n", label.c_str(),
                100 * byFed, 100 * byOwn, 100 * byRolling);
    if (!(byFed > 0) || !(byFed < 0.1)) fail(label + ": the split's own distance shows nothing");
    if (!(byOwn <= 1.25 * byFed)) fail(label + ": a program a layer is farther from the GPU alone");
    if (!(byRolling <= 1.75 * byFed)) fail(label + ": the output projection's programs are farther from the GPU alone");
    if (a.captured == b.captured) fail(label + ": no program a layer ran");
    // Two steps do not roll.
    if ((c.captured == b.captured) != (rows == 2048)) fail(label + ": the output projection ran where it should not, or not");
    if (c.captured != again.captured || c.logits != again.logits) fail(label + ": the same prompt gave other values");
    if (c.firstToken != alone.firstToken) fail(label + ": another first token");
    for (const auto &split : {fed.get(), own.get(), rolling.get()})
      if (split->retired()) fail(label + ": a split stopped: " + split->reason());
    if (a.reruns || b.reruns || c.reruns || again.reruns) fail(label + ": the GPU ran a command again");
    if (rows != 2048 && !rolling->throughLayers()) fail(label + ": the programs a layer stopped: " + rolling->reason());
  }
  // The draft's context, which the steps of a command take a layer at a time each into its own rows of the sum, against
  // the whole projection's of the same steps' rows.
  const model::DraftStateLayout stateLayout = model.draft.layout.stateLayout();
  for (const auto &[length, command] : {std::pair{4096u, 4096u}, std::pair{3500u, 3500u}, std::pair{8192u, 8192u},
                                        std::pair{2048u, 2048u}, std::pair{4796u, 4096u}}) {
    const auto context = [&](bool byLayers) {
      takeContextByLayers(model, byLayers);
      Harness other(backend, model, kv::Format::BFloat16, ops::Int8Activations::Off, kMost);
      return other.draftContext(std::span(ids).first(length), {}, command, 0, 1, rolling.get());
    };
    const std::vector<uint8_t> whollyBytes = context(false), byLayersBytes = context(true), againBytes = context(true);
    const DraftContextParts wholly = splitDraftContext(whollyBytes, stateLayout);
    const DraftContextParts byLayers = splitDraftContext(byLayersBytes, stateLayout);
    const DraftContextParts again = splitDraftContext(againBytes, stateLayout);
    const uint64_t layersRingNonFinite = countNonFiniteRings(byLayers.rings);
    const uint64_t whollyRingNonFinite = countNonFiniteRings(wholly.rings);
    const uint64_t layersWindowNonFinite =
        countNonFiniteWindowValues(byLayers.window, stateLayout.contextWidth, length);
    const uint64_t whollyWindowNonFinite =
        countNonFiniteWindowValues(wholly.window, stateLayout.contextWidth, length);
    const uint64_t layersUnpopulated =
        countNonZeroUnpopulatedWindowBytes(byLayers.window, stateLayout.contextWidth, length);
    const uint64_t whollyUnpopulated =
        countNonZeroUnpopulatedWindowBytes(wholly.window, stateLayout.contextWidth, length);
    const double by = ringDistance(byLayers.rings, wholly.rings);
    const double windowBy = draftWindowDistance(byLayers.window, wholly.window, stateLayout.contextWidth, length);
    const bool ringsFinite = !layersRingNonFinite && !whollyRingNonFinite;
    const bool windowValid =
        !layersWindowNonFinite && !whollyWindowNonFinite && !layersUnpopulated && !whollyUnpopulated;
    std::printf("  the draft's context a layer at a time, %u rows in commands of %u: %.5f of its size from the whole "
                "projection's, window %.5f\n",
                length, command, by, windowBy);
    if (!ringsFinite || !windowValid) {
      std::printf("  rings non-finite: layers %llu, whole %llu; window non-finite: layers %llu, whole %llu; "
                  "unpopulated window bytes: layers %llu, whole %llu\n",
                  static_cast<unsigned long long>(layersRingNonFinite),
                  static_cast<unsigned long long>(whollyRingNonFinite),
                  static_cast<unsigned long long>(layersWindowNonFinite),
                  static_cast<unsigned long long>(whollyWindowNonFinite),
                  static_cast<unsigned long long>(layersUnpopulated),
                  static_cast<unsigned long long>(whollyUnpopulated));
      fail("the draft's context of " + std::to_string(length) + " rows has non-finite values or non-zero unpopulated window bytes");
    }
    if (!(std::isfinite(by) && by <= kSumBound)) fail("the draft's context of " + std::to_string(length) + " rows a layer at a time is another");
    if (std::ranges::equal(byLayers.rings, wholly.rings)) fail("the draft's context was not taken a layer at a time");
    if (!std::ranges::equal(byLayers.rings, again.rings) || !std::ranges::equal(byLayers.window, again.window))
      fail("the draft's context is another each time");
    if (rolling->retired()) fail("a split stopped: " + rolling->reason());
  }
  takeContextByLayers(model, false);
  // Whatever fails of an output projection ends its command, which the GPU computes again alone, to the bit; the next
  // command's weights are fed in. A layer's first evaluation is its first step's output projection, the others' order
  // follows the chip's.
  const std::span<const uint32_t> given = std::span(ids).first(4097);
  const std::array<uint32_t, 2> commands{4096, 1};
  const std::array<uint32_t, 3> gpuCommands{2048, 2048, 1};
  const std::array<uint32_t, 1> whole{4096};
  const Run alone = harness.run(given, gpuCommands, 1, 1, nullptr, 2, model::VerifyRows::Auto, false, true);
  const Run corrupted = harness.run(given, gpuCommands, 1, 1, nullptr, 2, model::VerifyRows::Auto, true);
  using Faults = ane::ProgramInstrumentation::Faults;
  if (corrupted.captured == alone.captured && corrupted.logits == alone.logits && corrupted.decoded == alone.decoded)
    fail("a changed retained KV byte did not change the same-request continuation");
  const auto runRecovered = [&](Faults faults, uint32_t layer, uint32_t second, bool corruptAfterRecovery,
                                const std::string &label) {
    const std::unique_ptr<ops::AneFfn> faulty = splitOf();
    std::unique_ptr<ops::AneLayers> made = programs(true);
    for (uint32_t other = 0; other < made->layers(); ++other)
      if (other != layer) made->load(other), made->unload(other);
    faults.after = second;
    Run got;
    {
      const ProgramFaultScope armed(faults);
      faulty->takeLayers(ffns, std::move(made));
      got = harness.run(given, commands, 1, 1, faulty.get(), 2, model::VerifyRows::Auto, corruptAfterRecovery, true);
    }
    const bool stalled = faults.stalledEvaluation != 0;
    if (!stalled && faulty->throughLayers())
      fail(label + ": the next command's weights were not fed in: " + faulty->reason());
    checkRecoveryGeometry(alone, got, label, fail);
    if (got.reruns != 1) fail(label + ": the GPU ran " + std::to_string(got.reruns) + " commands again");
    return got;
  };
  const std::pair<const char *, Faults (*)(uint64_t)> kinds[] = {
      {"a throwing", [](uint64_t at) { return Faults{.throwingEnqueue = at}; }},
      {"a failed", [](uint64_t at) { return Faults{.failingEvaluation = at}; }},
      {"a stalled", [](uint64_t at) { return Faults{.stalledEvaluation = at}; }},
      {"a poisoned", [](uint64_t at) { return Faults{.poisonedEvaluation = at}; }}};
  for (const auto &[name, arm] : kinds)
    // Of a layer's first program, gate's and up's, 4 a command, or its second, down's and the attention's output's, 8.
    for (const auto &[layer, second, at] : {std::tuple{0u, 0u, uint64_t{1}}, std::tuple{0u, 1u, uint64_t{1}}, std::tuple{3u, 0u, uint64_t{4}}, std::tuple{5u, 1u, uint64_t{6}}}) {
      const std::string label = std::string(name) + " evaluation " + std::to_string(at) + " of layer " + std::to_string(layer) + "'s program " + std::to_string(second);
      const Run got = runRecovered(arm(at), layer, second, false, label);
      const Run &expected = alone;
      if (got.captured != expected.captured) {
        size_t first = 0, differ = 0;
        const size_t width = size_t{hidden} * kLayers, rows = std::min(got.captured.size(), expected.captured.size()) / width;
        for (size_t row = rows; row--;)
          if (!std::equal(got.captured.begin() + row * width, got.captured.begin() + (row + 1) * width,
                          expected.captured.begin() + row * width))
            first = row, ++differ;
        fail(label + ": " + std::to_string(differ) + " of " + std::to_string(rows) +
             " continuation rows differ from the control, from row " + std::to_string(first));
      }
      if (got.logits != expected.logits) fail(label + ": continuation logits differ from the same-geometry control");
      if (got.decoded != expected.decoded)
        fail(label + ": decoded logits differ from the same-geometry control");
      if (got.copied != expected.copied)
        fail(label + ": decode copied a different number of prompt tokens");
      const std::string corruptedLabel = label + " with retained KV corrupted after recovery";
      const Run corruptedRecovered = runRecovered(arm(at), layer, second, true, corruptedLabel);
      if (corruptedRecovered.prefill.empty() || !corruptedRecovered.prefill[0].corruptedAfterCommand)
        fail(corruptedLabel + ": retained KV corruption was not injected after recovery");
      if (corruptedRecovered.captured == expected.captured)
        fail(corruptedLabel + ": continuation rows did not change after retained KV corruption");
      if (corruptedRecovered.logits == expected.logits)
        fail(corruptedLabel + ": continuation logits did not change after retained KV corruption");
      if (corruptedRecovered.decoded == expected.decoded)
        fail(corruptedLabel + ": decoded logits did not change after retained KV corruption");
    }
  // A server's start (engine::aneFfnModel) with a directory of programs: none written, all written, one lost since. The
  // split it prepares runs them where all are there, in the bytes planned, and else has its weights fed in; it computes
  // what the ones above do.
  const test::TemporaryDirectory directory("muse-glimmer-start-programs");
  const ops::ExecutionPlans operators(backend.capabilities(), model.descriptor.activations());
  const engine::AneFfnSetting setting{.cpuUnits = shares.cpu, .layers = directory.path(), .layerUnits = kUnits};
  const auto start = [&](const engine::AneFfnSetting &given) {
    engine::AneFfnModel made = engine::aneFfnModel(backend, model, operators, kv::Format::BFloat16,
                                                   model::ExecutionLimits::defaultLanes, "a test", {}, given);
    require(made.unsupported.empty(), "a start has no split to give programs to: " + made.unsupported);
    return made;
  };
  const ops::AneFfn::Rows least{ops::AneFfn::kLeastCommandRows, ops::AneFfn::kLeastStagedRows};
  const engine::AneFfnModel without = start({.cpuUnits = shares.cpu});
  const uint64_t plannedWithout = without.plannedBytes(kUnits), heldWithout = without.prepare(shares, least, false).split->allocatedBytes();
  const auto taken = [&](bool all, const std::string &label) {
    const engine::AneFfnModel with = start(setting);
    const engine::AneFfnPrepared prepared = with.prepare(shares, least, false);
    const uint64_t planned = with.plannedBytes(kUnits) - plannedWithout, held = prepared.split->allocatedBytes() - heldWithout;
    std::printf("  a start with %s: %llu bytes planned, %llu held\n", label.c_str(), static_cast<unsigned long long>(planned),
                static_cast<unsigned long long>(held));
    if (all && (!held || held > planned || planned - held >= 256 * 1024))
      fail("a start with " + label + " plans " + std::to_string(planned) + " bytes for its programs, which take " + std::to_string(held));
    const std::span<const uint32_t> tokens = std::span(ids).first(4096);
    const Run got = harness.run(tokens, whole, 1, false, prepared.split.get()),
              expected = harness.run(tokens, whole, 1, false, all ? rolling.get() : fed.get());
    if (prepared.split->throughLayers() != all) fail("a start with " + label + (all ? " does not use them" : " uses them"));
    if (got.captured != expected.captured || got.logits != expected.logits || got.reruns)
      fail("a start with " + label + " computes other values");
  };
  const std::unique_ptr<ops::AneLayers> written =
      engine::aneLayersOf(backend, model, setting, ane::Program::Limits{std::chrono::seconds(120), {}});
  taken(false, "no programs written");
  for (uint32_t layer = 0; layer < written->layers(); ++layer) written->build(layer);
  taken(true, "every program written");
  // The CPU's part of a long history, of either format: planned with the split's bytes and given to the splits it makes.
  for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
    const auto of = [&](double history) {
      return engine::aneFfnModel(backend, model, operators, format, model::ExecutionLimits::defaultLanes, "a test", {},
                                 {.cpuUnits = shares.cpu, .history = history});
    };
    const engine::AneFfnModel none = of(0.0), some = of(0.35);
    const uint32_t queryHeads = std::get<model::MuseGlimmerLayout>(model.descriptor.target).attentionQueryHeads;
    const bool attends = ops::HistoryShare::attends(queryHeads, model.targetKvLayout(format));
    if (!attends) fail("the CPU attends no pages of a format");
    const uint64_t more = some.plannedBytes(kUnits) - none.plannedBytes(kUnits),
                   each = ops::HistoryShare::plannedBytes(queryHeads, model.targetKvLayout(format));
    if (more != (attends ? each : 0) || (attends && !each))
      fail("a start with the CPU's part of the history plans " + std::to_string(more) + " bytes for it, not " + std::to_string(each));
    const std::unique_ptr<ops::AneFfn> without = none.prepare(shares, least, false).split,
                                       with = some.prepare(shares, least, false).split;
    if (without->history() || !with->history() != !attends) fail("a start gives its split the CPU's part of the history unasked, or not");
    if (attends && with->history()->pages(8192, 12288) != 134) fail("a start gives its split another part of the history than asked");
  }
  written->forget(written->layers() - 1);
  taken(false, "one program lost");
  bool refused = false;
  try {
    static_cast<void>(start({.layers = directory.path(), .layerUnits = 100}));
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  if (!refused) fail("a start takes programs of more units than the FFNs have");
  return failures;
}

// Prompts stopped while the CPU attends a part of their history (ops::HistoryShare), at several moments of a command:
// the command ends soon, the split goes on serving, and the same prompt read to its end gives the bits it gave before.
int runStops(const char *metallib) {
  if (const std::optional<std::string> why = ane::unavailable()) {
    std::printf("SKIP stopped prompts: %s\n", why->c_str());
    return 0;
  }
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const test::TemporaryDirectory root("muse-glimmer-stop-test");
  const Fixture fixture = writeSplitFixture(root.path(), test::SyntheticFill::Hashed);
  metal::MetalBackend backend(metallib);
  constexpr uint32_t kSteps = 4, kMost = 3 * kSteps * ops::AneFfn::kStepRows, kUnits = 6;
  model::ModelDescriptor descriptor = fixture.descriptor();
  auto &family = std::get<model::MuseGlimmerLayout>(descriptor.target);
  family.prefillRows = 1024;
  family.splitPrefillRows = ops::AneFfn::kMaximumRows;
  family.splitPrefillSteps = kSteps;
  model::LoadedModel model = model::loadModel(backend, root.path(), descriptor);
  const kv::Layout pages = model.targetKvLayout(kv::Format::Int8);
  if (!ops::HistoryShare::attends(family.attentionQueryHeads, pages)) {
    std::printf("SKIP stopped prompts: this CPU attends no history\n");
    return 0;
  }
  Harness harness(backend, model, kv::Format::Int8, ops::Int8Activations::Off, kMost);
  const std::vector<uint32_t> ids = prompt(fixture.layout.vocabularySize, kMost);
  const std::vector<uint32_t> commands(3, kSteps * ops::AneFfn::kStepRows);
  const ops::AneFfn::Shares shares{.oneStep = kUnits, .twoSteps = kUnits, .cpu = 0, .gate = 0, .steps = kSteps};
  const auto split = std::make_unique<ops::AneFfn>(
      backend, harness.linear(), model::aneFfnLayers(model), shares,
      ops::AneFfn::Rows{ops::AneFfn::kLeastCommandRows, ops::AneFfn::kLeastStagedRows}, nullptr, std::nullopt,
      ops::AneFfn::End::PostNorm, std::vector<metal::MetalBuffer>{}, std::vector<ops::AttentionGate>{});
  // As a server gives it (engine::aneFfnModel), and half of the history, more than it does.
  split->setHistory(std::make_unique<ops::HistoryShare>(backend, 0.5, family.attentionQueryHeads, pages, std::chrono::seconds(2)));
  int failures = 0;
  const auto fail = [&](const std::string &what) {
    std::printf("FAIL stopped prompts: %s\n", what.c_str());
    ++failures;
  };
  const Run whole = harness.run(ids, commands, 1, false, split.get());
  if (!(split->served().historyMilliseconds > 0)) fail("the CPU attended no part of the history");
  if (whole.reruns || split->retired()) fail("the split stopped before anything was: " + split->reason());
  uint32_t given = 0;
  for (const uint32_t after : {0u, 5'000u, 20'000u, 60'000u, 120'000u}) {
    const auto [gaveUp, took] = harness.stop(ids, commands, std::chrono::microseconds(after), *split);
    const std::string label = "stopped after " + std::to_string(after / 1000) + " ms";
    std::printf("  %s: %s, %.0f ms to its end\n", label.c_str(), gaveUp ? "given up" : "ran whole", 1000 * took.count());
    given += gaveUp;
    if (took.count() > 1.0) fail(label + ": the command went on for " + std::to_string(took.count()) + " s");
    if (split->retired()) {
      fail(label + ": the split stopped: " + split->reason());
      break;
    }
    const Run again = harness.run(ids, commands, 1, false, split.get());
    if (again.reruns || again.captured != whole.captured || again.logits != whole.logits)
      fail(label + ": the same prompt gives other values after it");
  }
  if (!given) fail("no command was given up");
  return failures;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 4 && std::string_view(argv[2]) == "--write-fixture") {
        const std::filesystem::path directory(argv[3]);
        const Fixture fixture = writeFixture(directory);
        const std::vector<uint32_t> ids = prompt(fixture.layout.vocabularySize);
        std::ofstream file(directory / "prompt.u32", std::ios::binary);
        file.write(reinterpret_cast<const char *>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
        require(static_cast<bool>(file), "cannot write the prompt");
        std::printf("wrote %s/target/muse-glimmer-fixture.gguf and %s/prompt.u32\n", argv[3], argv[3]);
        return 0;
      }
      if (argc == 3 && std::string_view(argv[2]) == "layers") {
        int failures = runLayerPrograms(argv[1], false);
        if (cpu::MatrixFfn::supported()) failures += runLayerPrograms(argv[1], true);
        std::printf(failures ? "muse-glimmer-target layers: %d failures\n" : "muse-glimmer-target layers: passed\n", failures);
        return failures ? 1 : 0;
      }
      if (argc == 3 && std::string_view(argv[2]) == "stop") {
        const int failures = runStops(argv[1]);
        std::printf(failures ? "muse-glimmer-target stop: %d failures\n" : "muse-glimmer-target stop: passed\n", failures);
        return failures ? 1 : 0;
      }
      const bool bitwise = argc == 4 && std::string_view(argv[3]) == "bitwise";
      const bool context = argc == 4 && std::string_view(argv[3]) == "context";
      if (argc != 3 && !bitwise && !context) {
        std::cerr << "usage: muse-glimmer-target METALLIB FIXTURE_DIR [bitwise | context] | METALLIB "
                     "--write-fixture DIR\n";
        return 2;
      }
      // Shader validation compiles the kernels apart, which can move a value by its last bit.
      if (bitwise && splash::test::shaderValidation())
        throw std::runtime_error("bitwise runs without shader validation");
      int failures = 0;
      if (!context) {
      Loaded loaded(argv[1], argv[2]);
        failures = bitwise ? runBitwise(loaded) : runComparisons(loaded);
      }
      // Every run holds the draft's context, on a draft of hashed weights.
      Loaded hashed(argv[1], argv[2], test::SyntheticFill::Hashed);
      failures += runContext(hashed);
      failures += runContextByLayers(hashed);
      std::printf(failures ? "muse-glimmer-target: %d failures\n" : "muse-glimmer-target: passed\n", failures);
      return failures ? 1 : 0;
    } catch (const std::exception &error) {
      std::cerr << "muse-glimmer-target: " << error.what() << '\n';
      return 1;
    }
  }
}
