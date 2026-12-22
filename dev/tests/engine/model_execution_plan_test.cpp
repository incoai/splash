#include "TestChecks.hpp"
#include "TestDrafts.hpp"
#include "TestFamilies.hpp"
#include "TestLanes.hpp"
#include "TestModel.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/RuntimeArenas.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/Lora.hpp"

#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"
#include "metal/abi/Trellis.h"

#include <algorithm>
#include <array>
#include <bit>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

// The devices stream 13.5 GB/s a core, the plain read the backend measures on the 12-core M6 (161.9 GB/s), which
// the matrix tile's split law reads (KernelCalibration::memoryBytesPerSecond).
constexpr uint64_t kBytesPerSecondPerCore = 13'500'000'000;
// The devices, by GPU family and cores, whose arenas are checked against the plans of every step: a GPU of 20 cores of
// each family, and those of two dies, the M3 Ultra's 60 and 80 cores and the M5 Ultra's 64 and 80.
constexpr std::pair<uint32_t, uint32_t> kDevices[] = {{9, 20},  {9, 60},  {9, 80}, {10, 20},
                                                      {10, 64}, {10, 80}, {11, 20}};

using namespace splash;

using splash::test::checkedLanes;
using splash::test::rejects;
using splash::test::require;

// A family's layout check: its architecture's own where it has one, else the
// Qwen hybrid's.
template <class Layout> void requireLayout(const Layout &layout) { model::requireQwenLayout(layout); }
void requireLayout(const model::Inkling2LoopLayout &layout) { model::requireInkling2Layout(layout); }
void requireLayout(const model::NemotronHLayout &layout) { model::requireNemotronHLayout(layout); }

template <class Weights>
model::DFlashDraftLayout draftOf() {
  if constexpr (std::is_same_v<Weights, model::Qwen3_6MoeWeights>)
    return test::qwen3_6MoeDraft();
  else if constexpr (std::is_same_v<Weights, model::Qwen4ExpWeights>)
    return test::flashNextDraft();
  else if constexpr (std::is_same_v<Weights, model::FlintWeights>)
    return test::flintDraft();
  else if constexpr (std::is_same_v<Weights, model::Inkling2LoopWeights>)
    return test::inkling2Draft();
  else if constexpr (std::is_same_v<Weights, model::MuseGlimmerWeights>)
    return test::museGlimmerDraft();
  else
    return test::qwen3_8Draft();
}

// A target of Weights' architecture at the sizes of `family`, its first
// family's by default, its projections in `format`, paired with `draft`.
template <class Weights>
model::LoadedModel loadedModel(const decltype(Weights::layout) &family = {},
                               const model::DFlashDraftLayout &draft = draftOf<Weights>(),
                               uint32_t format = GGUF_FMT_Q4K) {
  model::LoadedModel result;
  Weights target;
  target.layout = family;
  const auto projection = [format](uint32_t n, uint32_t k) {
    return ops::Projection(n, k, ops::BlockWeights{{ops::QuantizedSegment::planes(format, n, k, {}, {}, {})}});
  };
  const auto &layout = target.layout;
  target.logitsProjection = projection(layout.vocabularySize, layout.hiddenSize);
  if constexpr (std::is_same_v<Weights, model::MuseGlimmerWeights>) {
    // Every layer its attention and its dense FFN.
    target.layers.resize(layout.layers);
    for (auto &layer : target.layers) {
      layer.mixer.inputProjection = projection(layout.packedFullWidth, layout.hiddenSize);
      layer.mixer.outputProjection = projection(layout.hiddenSize, layout.attentionWidth);
      layer.gateProjection = projection(layout.intermediateSize, layout.hiddenSize);
      layer.upProjection = layer.gateProjection;
      layer.downProjection = projection(layout.hiddenSize, layout.intermediateSize);
    }
  } else if constexpr (std::is_same_v<Weights, model::Inkling2LoopWeights>) {
    const auto floatProjection = [](uint32_t n, uint32_t k) {
      return ops::Projection(n, k, ops::BlockWeights{{ops::QuantizedSegment::floats(n, k, {})}});
    };
    const uint32_t taps =
        (layout.convolutionTapsWidth() + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
    target.layers.resize(layout.weightLayers);
    for (uint32_t i = 0; i < layout.weightLayers; ++i) {
      auto &layer = target.layers[i];
      layer.mixer.inputProjection = projection(layout.packedFullWidth, layout.hiddenSize);
      layer.mixer.key = projection(layout.kvWidth(), layout.hiddenSize);
      layer.mixer.value = projection(layout.kvWidth(), layout.hiddenSize);
      layer.mixer.outputProjection = projection(layout.hiddenSize, layout.attentionWidth);
      if (layout.slides(i)) {
        layer.inputs = model::Inkling2LoopSlidingInputs{};
      } else {
        layer.inputs = model::Inkling2LoopFullInputs{.keyTaps = floatProjection(taps, layout.hiddenSize),
                                                     .valueTaps = floatProjection(taps, layout.hiddenSize)};
      }
      if (layout.schedule().isLoopLayer(i)) {
        model::Inkling2LoopMessageWeights messages;
        for (auto &gate : messages.gates) {
          gate.down = floatProjection(layout.loopGateRank, 2 * layout.hiddenSize);
          gate.forget = floatProjection(layout.hiddenSize, layout.loopGateRank);
          gate.gain = floatProjection(layout.hiddenSize, layout.loopGateRank);
        }
        layer.messages = std::move(messages);
      }
    }
  } else {
    // Qwen3.8-Flash-Next's hyper-connection mixes, QSA indexers and PLE layer.
    const auto hyper = [&] {
      return model::Qwen4HyperWeights{.norm = {}, .down = projection(layout.hyperRank, layout.streamWidth()),
                                      .up = projection(layout.streamWidth(), layout.hyperRank), .inject = {}};
    };
    target.layers.resize(layout.layers);
    for (uint32_t i = 0; i < layout.layers; ++i) {
      auto &layer = target.layers[i];
      if (layout.isFullAttentionLayer(i)) {
        model::QwenAttentionWeights attention;
        attention.inputProjection = projection(layout.packedFullWidth, layout.hiddenSize);
        attention.outputProjection = projection(layout.hiddenSize, layout.attentionWidth);
        layer.mixer = std::move(attention);
      } else {
        model::QwenGdnWeights gdn;
        gdn.inputProjection = projection(layout.packedGdnWidth, layout.hiddenSize);
        gdn.outputProjection = projection(layout.hiddenSize, layout.attentionWidth);
        layer.mixer = std::move(gdn);
      }
      if constexpr (std::is_same_v<Weights, model::Qwen3_8Weights>) {
        layer.gateProjection = projection(layout.intermediateSize, layout.hiddenSize);
        layer.upProjection = layer.gateProjection;
        layer.downProjection = projection(layout.hiddenSize, layout.intermediateSize);
      }
      if constexpr (std::is_same_v<Weights, model::FlintWeights>) {
        if (i < layout.leadingDenseLayers) {
          layer.ffn = model::FlintDenseFfnWeights{
              .gate = projection(layout.intermediateSize, layout.hiddenSize),
              .up = projection(layout.intermediateSize, layout.hiddenSize),
              .down = projection(layout.hiddenSize, layout.intermediateSize)};
        } else {
          layer.ffn = ops::BlockMoeWeights{};
        }
      }
      if constexpr (std::is_same_v<Weights, model::Qwen4ExpWeights>) {
        layer.mixerHyper = hyper();
        layer.ffnHyper = hyper();
        if (layout.isFullAttentionLayer(i))
          layer.indexer = model::Qwen4IndexerWeights{
              .query = projection(layout.indexerHeads * layout.indexerHeadDimension, layout.hiddenSize),
              .key = projection(layout.indexerHeadDimension, layout.hiddenSize), .queryNorm = {}, .keyNorm = {}};
        if (i == layout.pleLayer)
          layer.ple = model::Qwen4PleWeights{.key = projection(layout.hiddenSize, layout.pleWidth()),
                                             .value = projection(layout.hiddenSize, layout.pleWidth()),
                                             .keyNorm = {}, .queryNorm = {}, .convolutionNorm = {},
                                             .convolution = {}};
      }
    }
    if constexpr (std::is_same_v<Weights, model::Qwen4ExpWeights>)
      target.finalHyper = hyper();
  }
  ops::VisionLayout vision;
  vision.outputHiddenSize = target.layout.hiddenSize;
  result.descriptor = model::makeModelDescriptor(
      "operator workspace test", target.layout, draft, vision,
      model::TargetSource::Safetensors, model::VisionSource::Safetensors);
  result.target = std::move(target);
  result.draft.layout = draft;
  return result;
}

// `rows` rows of `inputs` inputs in an oQh code.
ops::QuantizedSegment trellisSegment(uint32_t rows, uint32_t inputs) {
  return {.outputSize = rows, .inputSize = inputs, .formatId = GGUF_FMT_COUNT,
          .layout = ops::QuantizedSegment::Layout::Trellis, .trellisCode = TrellisT6, .rotIn = inputs, .rotOut = 128};
}

// Qwen3.6-35B-A3B with its routed experts in an oQh code.
model::LoadedModel trellisExperts() {
  model::LoadedModel result = loadedModel<model::Qwen3_6MoeWeights>();
  auto &target = std::get<model::Qwen3_6MoeWeights>(result.target);
  const uint32_t h = target.layout.hiddenSize, n = target.layout.expertIntermediateSize, e = target.layout.experts;
  for (auto &layer : target.layers) {
    layer.ffn.gate.routed = layer.ffn.up.routed = trellisSegment(e * n, h);
    layer.ffn.down.routed = trellisSegment(e * h, n);
  }
  return result;
}

// A layer's gate and up projections run as one gate/up plan, so their shapes
// must match, though not their formats: a pair with an F16 tensor, which the
// Apple9 register tile does not take, stages on Apple9 and runs the matrix
// tile on Apple10 and Apple11, as every pair does there. The vocabulary head reserves
// workspace only in decode, and the arenas hold a gate/up layer's decode and
// short-prefill plans and a mixed pair's decode plans at the rows they store.
void checkGateUpLayers() {
  auto dense = loadedModel<model::Qwen3_8Weights>();
  auto &target = std::get<model::Qwen3_8Weights>(dense.target);
  const ops::Projection up = target.layers.front().upProjection;
  target.layers.front().upProjection = ops::Projection(
      up.outputSize, up.inputSize + 256,
      ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_Q4K, up.outputSize, up.inputSize + 256, {}, {}, {})}});
  rejects([&] { static_cast<void>(model::qwenTargetGeometry(target, dense.draft.layout.targetLayerIds())); },
          "fused gate/up projections must have matching shapes", "mismatched fused gate/up shapes reached execution");
  target.layers.front().upProjection = up;
  // The last layer's gate in F16 and its up in Q8_0.
  const auto planes = [&](uint32_t format) {
    return ops::Projection(
        up.outputSize, up.inputSize,
        ops::BlockWeights{{ops::QuantizedSegment::planes(format, up.outputSize, up.inputSize, {}, {}, {})}});
  };
  auto &mixed = target.layers.back();
  mixed.upProjection = planes(GGUF_FMT_Q80);
  for (uint32_t family : {9U, 10U, 11U}) {
    mixed.gateProjection = planes(GGUF_FMT_F16);
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = 16;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
    ops::ExecutionPlans plans(device, ops::Int8Activations::On);
    for (const uint32_t runtimeLanes : {model::ExecutionLimits::defaultLanes, model::kLaneCount}) {
      const auto geometry = model::RuntimeGeometry::from(dense, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                         model::StreamedParts::loaded(dense), runtimeLanes);
      const auto head = target.logitsProjection.shape();
      const auto containsHead = [&](const auto &shapes) {
        return std::find(shapes.begin(), shapes.end(), head) != shapes.end();
      };
      require(!containsHead(geometry.target.prefillProjections) &&
                  containsHead(geometry.target.decodeProjections),
              "vocabulary head must reserve workspace only in decode");
      const auto scratch = model::DecodeArena::linearScratchSize(geometry, plans);
      for (const uint32_t lanes : checkedLanes(runtimeLanes)) {
        // A step's rows (ExecutionLimits::stepRows): a gate/up pair on the
        // decode tiles, past them the up-with-gate pass after the gate's
        // (Linear::addSwiGlu), each the plan it runs.
        const uint32_t rows = model::ExecutionLimits::stepRows(lanes);
        const auto plan = plans.decodeLinear().plan({{up.outputSize, up.inputSize}, rows,
            rows <= ops::kMaximumDecodeTileRows ? ops::LinearEpilogue::GateUp : ops::LinearEpilogue::UpWithGate}, up);
        const uint64_t gate = plan.gateScratchBytes();
        const auto required = plan.scratchSize();
        require(scratch.input >= required.input && scratch.sums >= required.sums &&
                    scratch.partials >= required.partials && scratch.counters >= required.counters,
                "the decode arena is below a gate/up layer's scratch");
        require(model::DecodeArena::gateScratchBytes(geometry, plans) >= gate, "the gate/up workspace is too small");
        // The F16 and Q8_0 pair stages on Apple9 and runs the matrix tile on
        // Apple10 and Apple11, past its row group the prefill tile where that
        // fills the cores, at rows the storage of the target's projections over
        // a step's rows holds (ops::Linear::storageRows).
        if (rows > ops::kMaximumDecodeTileRows) continue;
        const auto pair = plans.decodeLinear().plan(mixed.upProjection, rows,
                                                    ops::LinearEpilogue::GateUp, &mixed.gateProjection);
        const auto paired = pair.scratchSize();
        uint32_t storage = 0;
        for (const auto &shape : geometry.target.decodeProjections)
          storage = std::max(storage, plans.decodeLinear().storageRows(rows, shape));
        const std::array<const ops::Projection *, 2> tensors{&mixed.upProjection, &mixed.gateProjection};
        const bool prefill = family != 9 && ops::prefillTakes(plans.calibration(), rows, pair.workload().matrix,
                                                              ops::unitFormats(tensors));
        require(pair.configuration().tile == (family == 9 ? ops::LinearTile::GgufStaged
                                              : prefill   ? ops::LinearTile::GgufPrefill
                                                          : ops::LinearTile::GgufMatrix) &&
                    pair.storageRows() <= storage,
                "a gate/up pair with an F16 gate did not run its device's tile within the decode storage");
        require(scratch.input >= paired.input && scratch.sums >= paired.sums && scratch.partials >= paired.partials &&
                    scratch.counters >= paired.counters &&
                    model::DecodeArena::gateScratchBytes(geometry, plans) >= pair.gateScratchBytes(),
                "the arenas are below a gate/up pair in two formats");
      }
      const auto sizes = model::prefillTensorBytes(geometry, plans);
      for (uint32_t rows : {1U, 8U, 17U, 32U, 33U, 48U, 64U}) {
        const auto required = plans.linear().plan({{up.outputSize, up.inputSize}, rows,
            ops::LinearEpilogue::None}, up).scratchSize();
        require(sizes[uint32_t(model::PrefillTensor::LinearPartials)] >= required.partials &&
                    sizes[uint32_t(model::PrefillTensor::LinearCounters)] >= required.counters,
                "the short-prefill split scratch is too small");
      }
    }
    // Even at one or two rows a mixed pair cannot use the column tile. Updating either tensor
    // separates the plans, so a plain up after an updated gate still runs UpWithGate.
    mixed.gateProjection = planes(GGUF_FMT_Q4K);
    auto &gate = mixed.gateProjection, &up = mixed.upProjection;
    for (auto *updated : {&gate, &up, static_cast<ops::Projection *>(nullptr)}) {
      if (updated) updated->lora = {.rank = 32, .slots = 1};
      const auto geometry = model::RuntimeGeometry::from(dense, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                         model::StreamedParts::loaded(dense), 1);
      const auto scratch = model::DecodeArena::linearScratchSize(geometry, plans);
      const auto &linear = plans.decodeLinear();
      for (uint32_t rows : {1U, 2U, geometry.target.stepRows()}) {
        const auto plan = updated ? linear.plan(up, rows, ops::LinearEpilogue::UpWithGate)
                                  : linear.plan(up, rows, ops::LinearEpilogue::GateUp, &gate);
        auto required = plan.scratchSize();
        if (updated) {
          const auto first = linear.plan(gate, rows);
          required.include(first.scratchSize());
          const auto storage = updated == &gate ? first.storageRows() : plan.storageRows();
          required.loraRows = uint64_t{storage} * up.outputSize * sizeof(float);
          required.loraDown = ops::lora::rowsBytes(rows, updated->lora.values());
        }
        require(scratch.input >= required.input && scratch.sums >= required.sums &&
                    scratch.partials >= required.partials && scratch.counters >= required.counters &&
                    scratch.loraRows >= required.loraRows && scratch.loraDown >= required.loraDown &&
                    model::DecodeArena::gateScratchBytes(geometry, plans) >= plan.gateScratchBytes() &&
                    geometry.target.stepStorageRows() >= plan.storageRows(),
                "the decode arena cannot hold the mixed gate/up plan");
      }
      if (updated) updated->lora = {};
    }
  }
}

// A decode arena's gate scratch holds its draft's gate/up pair, af4g64 planes
// (DraftCheckpoint) of 8 rows a lane, on the tile their format takes, at every
// lane count of every runtime: a MoE target adds no bound of its own, and one
// lane's pair stores 16 rows where it runs two passes on the 16-row tile.
void checkDraftGateScratch(const model::LoadedModel &loaded) {
  const auto &d = loaded.draft.layout;
  const ops::Projection up(d.intermediateSize, d.hiddenSize,
                           ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_AF4G64, d.intermediateSize,
                                                                            d.hiddenSize, {}, {}, {})}});
  const model::StreamedParts parts = model::StreamedParts::loaded(loaded);
  for (uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores : {8U, 10U, 12U, 14U, 16U, 18U, 20U, 30U, 32U, 40U, 60U, 64U, 80U}) {
      DeviceCapabilities device;
      device.appleGpuFamily = family;
      device.gpuCoreCount = cores;
      device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
      const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
      for (const uint32_t runtimeLanes : checkedLanes(model::kLaneCount)) {
        const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts,
                                                           runtimeLanes);
        const uint64_t held = model::DecodeArena::gateScratchBytes(geometry, plans);
        for (const uint32_t lanes : checkedLanes(runtimeLanes)) {
          // A pair on the decode tiles, past them the up-with-gate pass (Linear::addGateUp).
          const uint32_t rows = lanes * model::kDraftRows;
          const bool pairs = rows <= ops::kMaximumDecodeTileRows;
          require(held >= plans.draftLinear()
                              .plan(up, rows, pairs ? ops::LinearEpilogue::GateUp : ops::LinearEpilogue::UpWithGate,
                                    pairs ? &up : nullptr)
                              .gateScratchBytes(),
                  "the decode arena's gate scratch is below its draft's pair of " + std::to_string(lanes) +
                      " lanes on Apple" + std::to_string(family) + " of " + std::to_string(cores) + " cores");
        }
      }
    }
}

// The prefill arena holds the int8 prefill tile's codes and scales of a full
// chunk of the target's widest projection the tile takes, wherever the family
// runs it with int8 activations on, and none for the draft, which prefills on
// the bf16 tiles, beside the tables of its plans of up to 32 rows on the
// decode tiles (Apple9's register tile): a GGUF target holds those tables
// alone, and Qwen3.8-27B MLX 4-bit its down projection's codes (17408 inputs),
// not its draft's context projection's (25600).
void checkPrefillInt8Scratch() {
  for (uint32_t family : {9U, 10U, 11U})
    for (const ops::Int8Activations setting : {ops::Int8Activations::On, ops::Int8Activations::Off}) {
      DeviceCapabilities device;
      device.appleGpuFamily = family;
      device.gpuCoreCount = 20;
      device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
      const ops::ExecutionPlans plans(device, setting);
      // The arena's codes and scales for `loaded`, and the tables of its plans
      // on the decode tiles.
      const auto int8Scratch = [&](const model::LoadedModel &loaded) {
        const auto sizes = model::prefillTensorBytes(
            model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32), plans);
        return std::pair{sizes[uint32_t(model::PrefillTensor::LinearTable)],
                         sizes[uint32_t(model::PrefillTensor::LinearSums)]};
      };
      const auto tables = [&](const model::LoadedModel &loaded) {
        const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
        ops::LinearScratchSize bound;
        for (const auto &shape : geometry.target.prefillProjections)
          bound.include(plans.linear().scratchSize(shape, ops::kMaximumDecodeTileRows));
        const auto &draft = geometry.draft;
        for (const ops::ProjectionShape shape : {ops::ProjectionShape{draft.hiddenSize, draft.targetHiddenSize()},
                                                 {draft.contextKvSize(), draft.hiddenSize}})
          bound.include(plans.draftLinear().scratchSize(shape, ops::kMaximumDecodeTileRows));
        return std::pair{bound.input, bound.sums};
      };
      for (const model::LoadedModel &gguf :
           {loadedModel<model::Qwen3_8Weights>(), loadedModel<model::Qwen3_6MoeWeights>()})
        require(int8Scratch(gguf) == tables(gguf), "the prefill arena of a GGUF target holds int8 prefill scratch");
      const uint32_t down = model::Qwen3_8Layout{}.intermediateSize;
      const model::LoadedModel mlx = loadedModel<model::Qwen3_8Weights>({}, test::qwen3_8Draft(), GGUF_FMT_AF4G64);
      const auto [table, sums] = int8Scratch(mlx);
      const auto [decodeTable, decodeSums] = tables(mlx);
      const bool int8 = family >= 10 && setting == ops::Int8Activations::On;
      require(table == std::max<uint64_t>(decodeTable, int8 ? gguf_prefill_int8_table_bytes(down, SPLASH_PREFILL_TOKEN_BUDGET) : 0) &&
                  sums == std::max<uint64_t>(decodeSums, int8 ? gguf_prefill_int8_scale_bytes(down, SPLASH_PREFILL_TOKEN_BUDGET) : 0),
              "the prefill arena of an MLX target holds other int8 prefill scratch than its down projection's");
    }
}

// Where a start gives no --activations its model's family gives the default (ModelDescriptor::activations):
// bf16 for Inkling-2, Qwen4-35B-A3B and Muse Glimmer, auto's int8 paths for every other family. So on a GPU with
// int8-activation paths (Apple10, Apple11) Inkling-2's plans by default run an af4g64 projection's 2048-row chunk
// on the bf16 prefill tile and score no INT8 queries after 32K tokens, --activations auto gives it both as it
// gives every family, and a Qwen target's default takes both as it did.
void checkFamilyActivations() {
  uint32_t families = 0;
  model::forEachFamily([&](const auto &layout) {
    model::ModelDescriptor descriptor;
    descriptor.target = layout;
    const bool bf16 = std::is_same_v<std::decay_t<decltype(layout)>, model::Inkling2LoopLayout> ||
                      std::is_same_v<std::decay_t<decltype(layout)>, model::MuseGlimmerLayout> ||
                      std::string_view(layout.family) == std::string_view(model::kQwen4_35BLayout.family);
    require(descriptor.activations() == (bf16 ? ops::Int8Activations::Off : ops::Int8Activations::On),
            std::string(layout.family) + " has another default of --activations than its family's");
    ++families;
  });
  require(families == std::tuple_size_v<decltype(model::kFamilies)>, "a family's activations were not read");
  model::ModelDescriptor inkling, qwen;
  inkling.target = model::Inkling2LoopLayout{};
  qwen.target = model::Qwen3_8Layout{};
  const ops::Projection af4(5120, 17408,
                            ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_AF4G64, 5120, 17408, {}, {}, {})}});
  const kv::Layout layout{1, 2, 256};
  const std::array sequence{ops::PagedAttention::chunkParams(32768, 64, 64, (32768 + 64 + 31) / 32)};
  for (uint32_t family : {9U, 10U, 11U}) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    // Whether the plans of a start that gave `given`, or nothing, take the int8 paths.
    const auto int8Paths = [&](std::optional<ops::Int8Activations> given, const model::ModelDescriptor &model) {
      const ops::ExecutionPlans plans(device, given.value_or(model.activations()));
      const bool tile = plans.linear().plan(af4, 2048, ops::LinearEpilogue::Residual).configuration().tile ==
                        ops::LinearTile::GgufPrefillInt8;
      const bool queries = plans.attention(sequence, 16, layout, plans.sequenceAttentionWorkspace(16, layout),
                                           ops::StepKind::Prefill)
                               .splitPipeline()
                               .find("q8q") != std::string::npos;
      require(tile == queries && tile == (plans.linear().int8Activations() == ops::Int8Activations::On && family >= 10),
              "the int8 prefill tile and INT8 queries do not follow the plans' activations");
      return tile;
    };
    const bool int8 = family >= 10;
    require(!int8Paths({}, inkling) && int8Paths(ops::Int8Activations::On, inkling) == int8 &&
                !int8Paths(ops::Int8Activations::Off, inkling),
            "Inkling-2 took int8 activations by default, or --activations auto did not give it them");
    require(int8Paths({}, qwen) == int8 && int8Paths(ops::Int8Activations::On, qwen) == int8 &&
                !int8Paths(ops::Int8Activations::Off, qwen),
            "a Qwen target's default left the int8 activations it took, or bf16 did not turn them off");
  }
}

// A decode arena, of four lanes or eight, serves every lane count up to its
// own, and a staged plan's partials grow with its rows. It must hold every lane's plan of every target
// projection and the draft's context projections, over a lane's most rows,
// and of the draft's own and of its head over its subset of the vocabulary
// (DFlashDraft), over its block's, at the measured core counts and those of
// the M3 Ultra and the M5 Ultra: on the M3 Ultra's 80 the register tile splits
// K for the subset head's 2,322 column tiles and not for the whole head's
// 3,880, whose plan takes no partials.
void checkLaneScratch(const model::LoadedModel &loaded) {
  for (const uint32_t runtimeLanes : {model::ExecutionLimits::defaultLanes, model::kLaneCount}) {
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                     model::StreamedParts::loaded(loaded), runtimeLanes);
  const auto &d = geometry.draft;
  const auto &target = geometry.target;
  // Each matrix with the rows a lane gives it, and the output columns its plans are selected for where they are another
  // view's of the head (ops::ProjectionShape::planOutputs).
  struct LaneMatrix {
    ops::LinearMatrix matrix;
    uint32_t rows = 0, planOutputs = 0;
  };
  std::vector<LaneMatrix> matrices{
      {{d.dynamicSize, d.hiddenSize}, model::kDraftRows},       {{d.qkvSize, d.hiddenSize}, model::kDraftRows},
      {{d.hiddenSize, d.attentionSize}, model::kDraftRows},     {{d.intermediateSize, d.hiddenSize}, model::kDraftRows},
      {{d.hiddenSize, d.intermediateSize}, model::kDraftRows},  {{d.selectorRank, d.hiddenSize}, model::kDraftRows},
      {{d.contextKvSize(), d.hiddenSize}, model::kDecodeRows}, {{d.hiddenSize, d.targetHiddenSize()}, model::kDecodeRows},
      {{target.draftVocabulary.columns(target.vocabularySize), target.hiddenSize}, model::kDraftRows}};
  for (const auto &p : target.decodeProjections)
    matrices.push_back({{p.outputSize, p.inputSize}, model::kDecodeRows, p.planOutputs});
  for (uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores : {12U, 20U, 40U, 60U, 64U, 80U}) {
      DeviceCapabilities device;
      device.appleGpuFamily = family;
      device.gpuCoreCount = cores;
      device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
      const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
      const auto scratch = model::DecodeArena::linearScratchSize(geometry, plans);
      for (const auto &[matrix, laneRows, planOutputs] : matrices)
        for (const uint32_t lanes : checkedLanes(runtimeLanes))
          for (auto epilogue : {ops::LinearEpilogue::None, ops::LinearEpilogue::Residual,
                                ops::LinearEpilogue::GateUp}) {
            const uint32_t rows = std::min(lanes * laneRows, geometry.target.stepRows());
            if (epilogue == ops::LinearEpilogue::GateUp && rows > ops::kMaximumDecodeTileRows) continue;
            const ops::LinearMatrix planned{planOutputs ? planOutputs : matrix.outputSize, matrix.inputSize};
            const auto need = ops::Linear::plan({matrix, rows, epilogue},
                                                plans.decodeLinear().plan({planned, rows, epilogue}).configuration(),
                                                ops::FloatOutput::BFloat16)
                                  .scratchSize();
            require(scratch.input >= need.input && scratch.sums >= need.sums && scratch.partials >= need.partials &&
                        scratch.counters >= need.counters,
                    "decode arena scratch of " + std::to_string(runtimeLanes) + " lanes below a lane's plan: Apple" +
                        std::to_string(family) + ", " + std::to_string(cores) + " cores, N " +
                        std::to_string(matrix.outputSize) + ", K " + std::to_string(matrix.inputSize) + ", " +
                        std::to_string(rows) + " rows, epilogue " + std::to_string(unsigned(epilogue)));
          }
    }
  }
}

// A draft step's logits, a block of the head's rows of its lanes' narrowest
// vocabulary and one of those each wider one adds (DFlashDraft::addHead), lie
// in the decode arena's slice of its lanes whatever vocabularies they take:
// most where every lane proposes from the whole one. A family without subsets
// (Muse Glimmer) has that one block alone.
void checkDraftLogits(const model::LoadedModel &loaded) {
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                     model::StreamedParts::loaded(loaded),
                                                     model::ExecutionLimits::maximumBatchWidth);
  const auto &target = geometry.target;
  const uint32_t narrow = target.narrowDraftVocabulary.columns(target.vocabularySize),
                 subset = target.draftVocabulary.columns(target.vocabularySize);
  for (uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores : {10U, 20U, 60U, 64U, 80U}) {
      DeviceCapabilities device;
      device.appleGpuFamily = family;
      device.gpuCoreCount = cores;
      device.memoryBytesPerSecond = kBytesPerSecondPerCore * cores;
      const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
      const uint64_t share = model::decodeTensorBytes(geometry, plans)[uint32_t(model::DecodeTensor::Logits)];
      for (uint32_t lanes = 1; lanes <= model::ExecutionLimits::maximumBatchWidth; ++lanes) {
        uint64_t bytes = 0;
        for (const uint32_t columns : {narrow, subset - narrow, target.vocabularySize - subset})
          for (ops::ProjectionShape shape : target.decodeProjections)
            if (columns && shape.outputSize == subset && shape.inputSize == target.hiddenSize && !shape.planOutputs) {
              shape.outputSize = columns;
              shape.planOutputs = subset;
              bytes += uint64_t{plans.decodeLinear().headStorageRows(lanes * model::kDraftProposalTokens, shape)} *
                       columns * sizeof(float);
            }
        require(bytes && bytes <= share * model::decodeTensorShares(model::DecodeTensor::Logits, lanes),
                "the decode arena does not hold a draft step's logits of " + std::to_string(lanes) + " lanes");
      }
    }
}

// A decode step of any rows its lanes may give it, up to 128 at eight lanes and
// a step's most at 32, finds its MoE plan's workspace in the decode arena: past
// 32 rows the 35B's and the 122B's plans take 32-row expert tiles, whose 274
// tiles at 64 rows a bound of four lanes of 8 rows did not hold.
void checkDecodeStepMoe(const model::LoadedModel &loaded) {
  for (const auto &[lanes, stepRows] : {std::pair{4U, 64U}, {8U, 128U}, {32U, SPLASH_MAXIMUM_STEP_ROWS}})
  for (const auto [family, cores] : kDevices) {
    const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                       model::StreamedParts::loaded(loaded), lanes);
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = cores;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
    const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
    const model::TargetRows step = model::decodeTargetRows(geometry, plans);
    require(step.rows == stepRows, "the decode arena does not hold a step's rows");
    for (uint32_t rows = 1; rows <= step.rows; ++rows) {
      const ops::MoeWorkspace need =
          plans.moe(geometry.target.moeBlockShape(), geometry.target.moeRouterFormat, rows, ops::StepKind::Decode).workspace();
      for (const auto field : ops::kMoeWorkspaceFields)
        require(step.moe.*field >= need.*field,
                "the decode arena does not hold the MoE plan of a step of " + std::to_string(rows) + " rows");
    }
  }
}

// A decode step holds a verify block a lane, 64 rows at four lanes, up to a
// step's most (ExecutionLimits::stepRows); past one decode tile's 64 its
// projections run the decode tiles' row groups, which store up to 96 rows at
// five and six lanes and 128 at seven and eight, so the decode arena's row
// tensors and its target tensors hold the storage of every plan over the
// step's rows on a decode step's plans: the target's projections, the
// vocabulary head and the draft's context projections, on every device family.
void checkDecodeStepRows(const model::LoadedModel &loaded) {
  const model::StreamedParts parts = model::StreamedParts::loaded(loaded);
  for (const auto [family, cores] : kDevices) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = cores;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
    const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
    // The most rows the plans over a step of `rows` rows store.
    const auto storage = [&](const model::RuntimeGeometry &geometry, uint32_t rows) {
      uint32_t most = 0;
      for (const auto &p : geometry.target.decodeProjections)
        most = std::max(most, plans.decodeLinear().storageRows(rows, p));
      const auto &d = geometry.draft;
      for (const ops::ProjectionShape p : {ops::ProjectionShape{d.hiddenSize, d.targetHiddenSize()},
                                           ops::ProjectionShape{d.contextKvSize(), d.hiddenSize}})
        most = std::max(most, plans.draftDecodeLinear().storageRows(rows, p));
      return most;
    };
    for (const uint32_t lanes : checkedLanes(model::kLaneCount)) {
      const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts,
                                                         lanes);
      const uint32_t rows = model::ExecutionLimits::stepRows(lanes);
      const uint32_t held = model::decodeTargetRows(geometry, plans).rows;
      // Up to four lanes its own, but three lanes' 48, which the prefill tile stores in whole 32.
      require(held == model::decodeTensorShares(model::DecodeTensor::CapturedTargetHidden, lanes) * model::kDecodeRows &&
                  (lanes > 4 || held == (lanes == 3 ? 64 : rows)),
              "a decode step of " + std::to_string(lanes) +
                  " lanes holds other rows than its step's (ExecutionLimits::stepRows)");
      require(storage(geometry, rows) <= held, "the decode arena does not hold the storage of a step of " +
                                                   std::to_string(lanes) + " lanes' plans on Apple" +
                                                   std::to_string(family));
      // Past the staged tile's two row groups, up to a step's most, the plans
      // store at most the prefill tile's whole tiles, which stepStorageRows
      // holds.
      if (lanes == model::kLaneCount)
        for (uint32_t most = ops::kMaximumStagedRows + 1; most <= model::ExecutionLimits::maximumStepRows; ++most)
          require(storage(geometry, most) <= model::stepStorageRows(most),
                  "a decode step of " + std::to_string(most) + " rows stores more than its row tensors hold on Apple" +
                      std::to_string(family));
    }
  }
}

// A stream of experts whose loads add nothing.
struct NoLoads final : ops::MoeExpertStream {
  void addLoad(metal::CommandGraph &, std::span<const ops::MoeLoadPart>, uint32_t,
               const std::function<void()> &) const override {}
};

// Qwen4 oQ6h has both affine and trellis blocks. They share a plan, but
// only the trellis block may dispatch the matrix kernels.
void checkMixedTrellisExperts() {
  const auto &layout = model::kQwen4_35BLayout;
  const ops::Projection head(layout.vocabularySize, layout.hiddenSize,
      ops::BlockWeights{{ops::QuantizedSegment::floats(layout.vocabularySize, layout.hiddenSize, {})}});
  const ops::ExecutionPlans plans({.appleGpuFamily = 10, .gpuCoreCount = 20}, ops::Int8Activations::On);
  ops::BlockMoeWeights plain, trellis;
  for (auto *block : {&plain, &trellis}) {
    const auto projection = [&](uint32_t n, uint32_t k, bool shared) {
      const uint32_t rows = shared ? n : n * layout.experts;
      if (block == &plain)
        return ops::QuantizedSegment::planes(shared ? GGUF_FMT_AF8G128 : GGUF_FMT_AF8G64, rows, k, {}, {}, {});
      return trellisSegment(rows, k);
    };
    block->gate = block->up = {projection(512, 2048, false), projection(512, 2048, true)};
    block->down = {projection(2048, 512, false), projection(2048, 512, true)};
  }
  const auto check = [&](const auto *first, const auto *second, bool matrix) {
    const ops::BlockMoeWeights *blocks[]{first, second};
    model::QwenTargetGeometry geometry(layout, {});
    geometry.finish(blocks, head);
    const auto plan = plans.moe(geometry.moeShape(), geometry.moeRouterFormat, 8, ops::StepKind::Decode);
    require(plan.shape().trellisExperts == matrix &&
                (!matrix || (plan.tileRows() >= 16 && !plan.narrow())),
            "wrong shared plan for Qwen4 experts");
    return plan;
  };
  check(&plain, &plain, false);
  check(&trellis, &trellis, true);
  check(&trellis, &plain, true);
  const auto mixed = check(&plain, &trellis, true);
  metal::CommandGraph graph;
  // Both paths bind expert chunks. This fixture has no GPU buffers, so
  // check the dispatch each one entered before binding the missing table.
  rejects([&] { ops::MoE::addExpertOutputs(graph, {}, trellis, mixed); }, "an address table needs a buffer",
          "a trellis layer skipped its expert chunks under a mixed plan");
  require(graph.dispatches().back().pipelineName == "moe_trellis_rotate_b2048", "mixed plan lost trellis experts");
  rejects([&] { ops::MoE::addExpertOutputs(graph, {}, plain, mixed); }, "an address table needs a buffer",
          "an affine layer skipped its expert chunks under a mixed plan");
  require(graph.dispatches().back().pipelineName.starts_with("moe_expert_gguf"), "mixed plan lost affine experts");
  const NoLoads stream;
  plain.stream = &stream;
  check(&trellis, &plain, true);
  check(&plain, &trellis, true);
}

// A MoE plan runs its experts' int8 passes only where the block's experts
// take them (MoeShape::int8Experts), int8 activations are on, the device's
// dense prefill runs the int8 tile and the chunk has more rows than the
// decode tiles' 64. The kernel-selection golden pins the plan lines of each
// device, format set and row count with them on; this checks what it does
// not hold: experts streamed take no int8 passes, which refuse them, and
// `--activations bf16` keeps a chunk the passes would take on its experts'
// exact activations, with no int8 scratch.
void checkMoeInt8Passes(const model::LoadedModel &loaded) {
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  // Experts in the int8 tile's formats take the passes as the start keeps
  // them resident and not as it streams them, whether the geometry comes
  // from the files or from the model as it loaded: both go through
  // RuntimeGeometry::from with the start's streamed parts.
  for (const bool streamed : {false, true}) {
    model::QwenTargetGeometry target = geometry.target;
    target.moeInt8Experts = true;
    const auto planned = model::RuntimeGeometry::from(loaded.descriptor, loaded.draft.layout, target,
                                                      kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                      {.experts = streamed});
    require(planned.target.moeShape().int8Experts == !streamed,
            streamed ? "a start that streams its experts plans their int8 passes"
                     : "a start that keeps its experts resident plans no int8 passes");
  }
  for (uint32_t family : {10U, 11U}) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = 20;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
    const ops::ExecutionPlans plans(device, ops::Int8Activations::Off), int8(device, ops::Int8Activations::On);
    ops::MoeShape shape = geometry.target.moeBlockShape();
    shape.int8Experts = true;
    // Every chunk the passes take with int8 activations on, the largest
    // among them.
    uint32_t taken = 0;
    for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; ++rows) {
      if (!int8.moe(shape, geometry.target.moeRouterFormat, rows, ops::StepKind::Prefill).configuration().int8Passes) continue;
      ++taken;
      const ops::MoePlan plan = plans.moe(shape, geometry.target.moeRouterFormat, rows, ops::StepKind::Prefill);
      require(!plan.configuration().int8Passes && plan.workspace().intermediateCodesBytes == 0,
              "a MoE plan of Apple" + std::to_string(family) + " with bf16 activations of " +
                  std::to_string(rows) + " rows runs int8 passes");
    }
    const ops::MoePlan widest =
        int8.moe(shape, geometry.target.moeRouterFormat, SPLASH_PREFILL_TOKEN_BUDGET, ops::StepKind::Prefill);
    require(taken && widest.configuration().int8Passes,
            "no chunk of Apple" + std::to_string(family) + " takes the int8 passes with int8 activations on");
    const NoLoads stream;
    ops::BlockMoeWeights streamed;
    streamed.stream = &stream;
    metal::CommandGraph graph;
    rejects([&] { ops::MoE::addRouting(graph, {}, streamed, widest); }, "has no passes for streamed experts",
            "an int8 plan routed a streamed block, whose bf16 passes it holds no grouped rows for");
  }
}

// The decode arena's plan counts each buffer it allocates in whole host
// pages, as Metal allocates them and the memory ledger charges them: one
// request's KV capacity rests on it, and a plan of the scratch fields' sum
// left Qwen3.8-Flash-Next's context a KV extent more than a request could
// use (RuntimeArenas.cpp, decodeArenaBytes).
void checkDecodeArenaPages(const model::LoadedModel &loaded) {
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  for (const auto [family, cores] : kDevices) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = cores;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
    const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
    const ops::LinearScratchSize linear = model::DecodeArena::linearScratchSize(geometry, plans);
    uint64_t pages = model::decodeArenaBaseBytes(geometry, plans);
    for (const uint64_t scratch : {model::DecodeArena::gateScratchBytes(geometry, plans), linear.input, linear.sums,
                                   linear.partials, linear.counters, linear.rotated})
      pages += alignUp(scratch);
    require(model::decodeArenaBytes(geometry, plans) == pages,
            "the decode arena's plan does not count each of its buffers in whole host pages");
  }
}

// A runtime's arenas hold its lanes: eight lanes' more than the default's
// four, each lane's tensors and its logits most, and a step's most rows
// (ExecutionLimits::stepRows); a runtime of more lanes than a step holds is
// refused.
//
// A default runtime's arenas are pinned to the byte: `decode`, Apple9's and
// Apple10's (Apple11 plans as Apple10), and `prefill`, Apple9's, Apple10's
// and Apple11's, are what model::plannedDecodeBytes and plannedPrefillBytes
// give a runtime of four lanes on 20 cores, which the planning of more lanes
// leaves as they are. A dense target's prefill arena holds its two half
// chunks' group cell, one GDN layer's state (3.26 MB on Qwen3.8-27B). A MoE
// target's chunks gather their routes' rows on Apple9 (75 MB at the 35B's 2048
// rows), and on every GPU where its experts are oQh ones; Apple10's and
// Apple11's others read them in place (MoePlan::readsInPlace). Apple9's
// also holds the split partials of its chunks' staged plans of up to 192 rows
// (kApple9PrefillDecodeTileRows), against 64 on Apple10 and Apple11: than of up
// to 128 rows 4.0 MB more on the 35B, 1.0 MB on Flash-Next and 4.7 MB on
// Inkling-2-Mini, and 2.2 MB less on the 27B, whose largest partials were a tile
// of 64 rows' and are one of 56's. Flash-Next's decode
// arena, whose context reaches sharded block selection (past 128K tokens),
// holds its selection scratch: 131,104 B a row, 8.4 MB at four lanes' 64 rows;
// its decode and prefill arenas each hold its mix norms' dot parts and
// counters (ops::HyperNormScratch), a page each. A prefill arena's draft
// context tables lie over its target's transient layer workspace
// (prefillContextTensor), which takes 48 MiB off Qwen3.8-27B's, 24 MiB off
// Qwen3.6-35B-A3B's, 28 MiB off Flash-Next's and 26 MiB off Inkling-2-Mini's.
// Muse Glimmer's first hidden rows are its fp32 residual stream
// (QwenTargetDimensions::residualElement), twice a bf16 stream's bytes: 0.85
// MB more in its decode arena (four lanes' 64 rows of 6,656 values) and 27.3
// MB more in its prefill arena (of 2,048 rows).
void checkArenasHoldTheirLanes(const char *name, const model::LoadedModel &loaded, std::array<uint64_t, 2> decode,
                               std::array<uint64_t, 3> prefill) {
  const model::StreamedParts parts = model::StreamedParts::loaded(loaded);
  const auto four = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts);
  const auto eight = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts, 8);
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
  require(four.target.lanes == model::ExecutionLimits::defaultLanes &&
              model::plannedDecodeBytes(eight, plans) > model::plannedDecodeBytes(four, plans) &&
              model::plannedPrefillBytes(eight, plans) >= model::plannedPrefillBytes(four, plans),
          std::string(name) + "'s eight lanes' arenas hold no more than four's");
  rejects([&] { static_cast<void>(model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                               parts, model::ExecutionLimits::maximumBatchWidth + 1)); },
          "invalid model runtime lanes", "a runtime of more lanes than a step holds was planned");
  for (uint32_t family : {9U, 10U, 11U}) {
    device.appleGpuFamily = family;
    const ops::ExecutionPlans familyPlans(device, ops::Int8Activations::On);
    require(model::plannedDecodeBytes(four, familyPlans) == decode[family == 9 ? 0 : 1] &&
                model::plannedPrefillBytes(four, familyPlans) == prefill[family - 9],
            std::string(name) + "'s default arenas are not the base's on Apple" + std::to_string(family) + " (" +
                std::to_string(model::plannedDecodeBytes(four, familyPlans)) + " and " +
                std::to_string(model::plannedPrefillBytes(four, familyPlans)) + " bytes)");
  }
  // The checked lane counts on every device: arenas that grow with the
  // lanes, the draft's row tensors of at least the lanes (the default's four
  // at four), and a step of its most rows (ExecutionLimits::stepRows).
  for (const auto [family, cores] : kDevices) {
    device.appleGpuFamily = family;
    device.gpuCoreCount = cores;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * cores;
    const ops::ExecutionPlans familyPlans(device, ops::Int8Activations::On);
    uint64_t fewer = 0;
    for (const uint32_t lanes : checkedLanes(model::ExecutionLimits::maximumBatchWidth)) {
      const auto geometry =
          model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts, lanes);
      const uint64_t decode = model::plannedDecodeBytes(geometry, familyPlans);
      const uint32_t held = model::draftArenaLanes(geometry, familyPlans);
      require(decode >= fewer && held >= lanes && held <= model::ExecutionLimits::maximumBatchWidth &&
                  (lanes != model::ExecutionLimits::defaultLanes || held == lanes) &&
                  model::decodeTargetRows(geometry, familyPlans).rows >= geometry.target.stepRows(),
              std::string(name) + "'s arenas of " + std::to_string(lanes) + " lanes on Apple" +
                  std::to_string(family) + ", " + std::to_string(cores) + " cores, do not hold their lanes");
      fewer = decode;
    }
  }
}

// Block selection shards once a lane's anchor has more than 32,768 complete
// blocks, past 128K tokens: a context of 128K cannot reach it, one token past
// 131,075 can. Arenas planned without its scratch hold it only where a plan
// of them holds such a context, or the one asked for where less, does:
// Flash-Next's decode arena then grows by 131,104 B a row, 8.4 MB at four
// lanes' 64 rows and 16.8 MB at eight lanes' 128, to its geometry's with the
// scratch, and its prefill arena is the same. Where the plan with it no
// longer holds such a context they give it back, and serve 128K at most
// (contextCapTokens). Arenas planned with it for --max-context past 128K
// keep it while the plan holds such a context, and give it back too where
// it does not, as a relaunch's whose budget shrank; a target without QSA
// indexers never takes it.
void checkShardedSelectionScratch() {
  static_assert(!ops::BlockIndexer::shardsSelection(131'072) && !ops::BlockIndexer::shardsSelection(131'075) &&
                ops::BlockIndexer::shardsSelection(131'076) && ops::BlockIndexer::shardsSelection(163'840));
  require(!model::ModelMemoryPlan::plannedWithShardedSelection(0) &&
              !model::ModelMemoryPlan::plannedWithShardedSelection(131'072) &&
              model::ModelMemoryPlan::plannedWithShardedSelection(163'840),
          "arenas were planned with sharded selection's scratch for a context asked for that cannot reach it, or "
          "without it for one that can");
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
  // The bytes the scratch adds to `loaded`'s arenas of `lanes` lanes.
  const auto scratch = [&](const model::LoadedModel &loaded, uint32_t lanes) {
    const model::StreamedParts parts = model::StreamedParts::loaded(loaded);
    const auto sharded =
        model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts, lanes, true);
    const auto whole =
        model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts, lanes, false);
    const auto planned = [&](bool shardedSelection) {
      return model::plannedRuntimeMemory(loaded, plans, kv::Format::Int8, ops::GdnStateFormat::Float32, parts,
                                         lanes, shardedSelection);
    };
    model::ModelMemoryPlan without = planned(false), with = planned(true);
    const uint64_t bytes = model::plannedDecodeBytes(sharded, plans) - model::plannedDecodeBytes(whole, plans);
    const uint64_t decode = model::plannedDecodeBytes(whole, plans);
    require(model::plannedPrefillBytes(sharded, plans) == model::plannedPrefillBytes(whole, plans) &&
                without.sharedDecodePlannedAllocatedBytes == decode && !without.shardedSelection &&
                !whole.target.shardedSelection && without.shardedSelectionBytes == bytes &&
                with.sharedDecodePlannedAllocatedBytes == decode + bytes && with.shardedSelection,
            "arenas planned with or without sharded selection's scratch are not their geometry's");
    // None at 128K, asked for or held, and any context.
    constexpr uint32_t any = std::numeric_limits<uint32_t>::max();
    require(!without.holdShardedSelection(0, 131'072) && !without.holdShardedSelection(131'072, 262'144) &&
                !without.holdShardedSelection(262'144, 131'072) && !without.shardedSelection &&
                without.contextCapTokens == any,
            "arenas took sharded selection's scratch where a lane's history cannot reach that selection");
    // Past it, asked for and held, once.
    require(without.holdShardedSelection(163'840, 262'144) == (bytes != 0) &&
                without.shardedSelection == (bytes != 0) &&
                without.sharedDecodePlannedAllocatedBytes == decode + bytes &&
                !without.holdShardedSelection(0, 262'144) && without.contextCapTokens == any,
            "arenas did not take sharded selection's scratch, once, where a lane's history may reach that selection");
    // Given back where the plan with it holds 131,057 tokens: they serve
    // 128K, which the plan made again holds without it.
    require(without.holdShardedSelection(0, 131'057) == (bytes != 0) && !without.shardedSelection &&
                without.sharedDecodePlannedAllocatedBytes == decode &&
                without.contextCapTokens == (bytes ? 131'072 : any) && !without.holdShardedSelection(0, 131'072) &&
                !without.shardedSelection,
            "arenas kept sharded selection's scratch where the plan with it cannot reach that selection");
    // Planned with it, they keep it where the plan holds 160K, and give it
    // back where it holds 131,057 tokens, as a relaunch of --max-context
    // 160K whose budget shrank: the decode arena 8.4 MB less, and 128K
    // served.
    require(!with.holdShardedSelection(163'840, 163'840) && with.shardedSelection && with.contextCapTokens == any,
            "arenas planned with sharded selection's scratch gave it back where the plan reaches that selection");
    require(with.shardedSelectionBytes == bytes && with.holdShardedSelection(163'840, 131'057) == (bytes != 0) &&
                with.shardedSelection == !bytes && with.sharedDecodePlannedAllocatedBytes == decode &&
                with.contextCapTokens == (bytes ? 131'072 : any),
            "arenas planned with sharded selection's scratch kept its " + std::to_string(bytes) +
                " bytes where the plan with it cannot reach that selection");
    return bytes;
  };
  const model::LoadedModel flash = loadedModel<model::Qwen4ExpWeights>();
  require(scratch(flash, 4) == 8'404'992 && scratch(flash, 8) == 16'793'600,
          "Flash-Next's sharded selection scratch is not 131,104 B a decode row (" +
              std::to_string(scratch(flash, 4)) + " and " + std::to_string(scratch(flash, 8)) + " bytes)");
  require(scratch(loadedModel<model::Qwen3_6MoeWeights>(), 4) == 0,
          "a target without QSA indexers reserved sharded selection's scratch");
}

// A model served with YaRN reaches the runtime's geometry with its scaling
// and the window it serves, which everything sized by the context follows; a
// descriptor whose window is not the one its scaling serves is refused.
void checkYarnGeometry() {
  auto loaded = loadedModel<model::Qwen3_6MoeWeights>();
  loaded.descriptor = model::servedFor(std::move(loaded.descriptor), 524'288);
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  require(geometry.target.ropeScaling == loaded.descriptor.ropeScaling &&
              geometry.target.contextTokens() == 524'288 && geometry.target.nativeContextTokens == 262'144,
          "the runtime's geometry does not serve YaRN's window");
  loaded.descriptor.capabilities.maximumContextTokens = 262'144;
  rejects([&] {
    static_cast<void>(model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32));
  }, "invalid model runtime geometry", "a geometry serving another window than the model's was accepted");
}

// A decode tensor's bytes per lane in a runtime of `geometry`, on an M5's
// plans.
uint64_t decodeBytes(const model::RuntimeGeometry &geometry, model::DecodeTensor tensor) {
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  return model::decodeTensorBytes(geometry, ops::ExecutionPlans(device, ops::Int8Activations::On))[static_cast<uint32_t>(tensor)];
}

// A block-sparse target selects its blocks through index tables of their
// own, a lane's beside its page table (kv::PageStorage::writeIndexEntries);
// a target without a block index has none, and its arenas are as they were.
void checkIndexTables() {
  const auto geometry = [](const model::LoadedModel &loaded) {
    return model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  };
  require(decodeBytes(geometry(loadedModel<model::Qwen4ExpWeights>()), model::DecodeTensor::IndexTable) ==
                  model::kMaximumPageTableEntries * sizeof(SplashKvPage) &&
              !decodeBytes(geometry(loadedModel<model::Qwen3_8Weights>()), model::DecodeTensor::IndexTable) &&
              !decodeBytes(geometry(loadedModel<model::Qwen3_6MoeWeights>()), model::DecodeTensor::IndexTable),
          "a lane's index table is not its block index's alone");
}

// A runtime whose K/V spills (one given the readers of spilled K/V,
// model::RuntimeContext) runs its prefill commands as groups, which read an
// attention layer's spilled history once each, and its decode arena holds
// where its verify's listed blocks are: a verify block's 16 rows make 4 lists
// of parts, each of its 4 rows' 512 blocks and the 5 blocks its rows' tails
// can span. The K/V of a target
// without a block index cannot spill.
void checkSpilledKvGeometry() {
  const auto flash = loadedModel<model::Qwen4ExpWeights>();
  const auto resident = model::RuntimeGeometry::from(flash, kv::Format::Int8, ops::GdnStateFormat::Float32);
  const auto spilled = model::RuntimeGeometry::from(flash, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                    model::StreamedParts::loaded(flash, true));
  require(resident.prefillChunks == 1 && !resident.spilledKv &&
              spilled.prefillChunks == model::kPrefillGroupChunks && spilled.spilledKv == test::sparseKvShape(),
          "a runtime's prefill groups do not follow whether its K/V spills");
  require(!decodeBytes(resident, model::DecodeTensor::Locations) &&
              decodeBytes(spilled, model::DecodeTensor::Locations) == uint64_t{4} * (4 * 512 + 5) * sizeof(uint32_t),
          "a runtime's decode arena does not hold its spilled blocks' locations exactly when its K/V spills");
  for (const model::LoadedModel &loaded :
       {loadedModel<model::Qwen3_8Weights>(), loadedModel<model::Qwen3_6MoeWeights>()})
    rejects([&] {
      static_cast<void>(model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                     model::StreamedParts::loaded(loaded, true)));
    }, "invalid model runtime geometry", "the K/V of a target without a block index was let spill");
}

// A target without GDN layers (model::GdnStateLayout without layers) has no
// GDN scratch: its arenas leave out exactly the GDN layers' step tensors and
// a prefill group's scratch cell, whose cell holds nothing, and size every
// other tensor as a hybrid target's. Its decode arena is a hybrid's: a lane's
// decode tapes are in its cells (GdnStateLayout::runningCellBytes).
void checkArenasWithoutGdnLayers() {
  const auto sparse = loadedModel<model::Qwen3_6MoeWeights>();
  // Streamed experts make a prefill command a group, which a hybrid target's
  // scratch cell serves.
  model::StreamedParts parts = model::StreamedParts::loaded(sparse);
  parts.experts = true;
  const auto hybrid = model::RuntimeGeometry::from(sparse, kv::Format::Int8, ops::GdnStateFormat::Float32, parts);
  auto attentionOnly = hybrid;
  attentionOnly.target.stateLayout = {};
  require(hybrid.prefillChunks > 1 && attentionOnly.target.stateLayout.valid() &&
              !attentionOnly.target.stateLayout.cellBytes(),
          "the arenas' geometries are not a prefill group's with and without GDN layers");
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
  // Whether `bytes` are the hybrid's but for the GDN tensors, which only the
  // hybrid's arena holds.
  const auto withoutGdn = [](const auto &hybridBytes, const auto &bytes, const auto &gdnTensors) {
    using Tensor = typename std::decay_t<decltype(gdnTensors)>::value_type;
    for (uint32_t index = 0; index < hybridBytes.size(); ++index) {
      const bool gdn = std::ranges::find(gdnTensors, static_cast<Tensor>(index)) != gdnTensors.end();
      if (gdn ? !hybridBytes[index] || bytes[index] : bytes[index] != hybridBytes[index]) return false;
    }
    return true;
  };
  using model::DecodeTensor;
  using model::PrefillTensor;
  using model::TargetTensor;
  constexpr std::array gdnTarget{TargetTensor::GdnPacked, TargetTensor::GdnKeyRows,
                                 TargetTensor::GdnValues, TargetTensor::GdnDecay,   TargetTensor::GdnBeta,
                                 TargetTensor::Recurrent, TargetTensor::GdnHidden,  TargetTensor::GdnOutput};
  constexpr std::array gdnPrefill{PrefillTensor::GroupCell};
  for (const auto rows : {model::prefillTargetRows, model::decodeTargetRows})
    require(withoutGdn(model::targetTensorBytes(hybrid.target, rows(hybrid, plans)),
                       model::targetTensorBytes(attentionOnly.target, rows(attentionOnly, plans)), gdnTarget),
            "the target step tensors without GDN layers are not a hybrid's without its GDN scratch");
  require(withoutGdn(model::prefillTensorBytes(hybrid, plans), model::prefillTensorBytes(attentionOnly, plans),
                     gdnPrefill),
          "the prefill arena without GDN layers is not a hybrid's without its GDN scratch");
  require(model::decodeTensorBytes(hybrid, plans) == model::decodeTensorBytes(attentionOnly, plans),
          "the decode arena without GDN layers is not a hybrid's");
}

// A dense target's prefill commands run in two chunks of half the rows, the steps its Neural Engine split pipelines
// (ops::AneFfn::firstStepRows): a command still holds kPrefillRows rows, its group tensors hold no more than one chunk
// of them would, and its group cell holds one GDN layer's state and the auxiliary, which the second chunk reads within
// the layer the first wrote it (PrefillArena::groupCell). A MoE target's commands stay one chunk.
void checkDenseHalves() {
  const auto dense = model::RuntimeGeometry::from(loadedModel<model::Qwen3_8Weights>(), kv::Format::Int8,
                                                  ops::GdnStateFormat::Float32);
  const auto moe = model::RuntimeGeometry::from(loadedModel<model::Qwen3_6MoeWeights>(), kv::Format::Int8,
                                                ops::GdnStateFormat::Float32);
  require(dense.prefillChunks == 2 && dense.prefillChunkRows == model::kPrefillRows / 2 &&
              model::commandLimits(dense, 0).commandRows == model::kPrefillRows && moe.prefillChunks == 1 &&
              model::commandLimits(moe, 0).commandRows == model::kPrefillRows,
          "a dense target's commands are not two chunks of half the rows, or a MoE target's not one");
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
  auto single = dense;
  single.prefillChunks = 1;
  single.prefillChunkRows = model::kPrefillRows;
  const auto halves = model::targetTensorBytes(dense.target, model::prefillTargetRows(dense, plans)),
             whole = model::targetTensorBytes(single.target, model::prefillTargetRows(single, plans));
  for (uint32_t index = 0; index < halves.size(); ++index)
    require(halves[index] >= whole[index] && halves[index] - whole[index] < 2 * kHostPageBytes,
            "a dense target's tensor " + std::to_string(index) + " holds more than a chunk of its command's rows");
  const auto prefill = model::prefillTensorBytes(dense, plans);
  const model::GdnStateLayout &state = dense.target.stateLayout;
  require(prefill[static_cast<uint32_t>(model::PrefillTensor::GroupCell)] ==
              state.convolutionLayerBytes() + state.recurrentLayerBytes() + alignUp(state.auxiliaryBytes),
          "a dense target's group cell does not hold one GDN layer's state");
}

// Arenas are sized from the projections the weights hold, so each must have
// sizes; an empty one would drop its workspace from the bound silently.
void checkUnsizedProjection() {
  auto broken = loadedModel<model::Qwen3_8Weights>();
  std::get<model::Qwen3_8Weights>(broken.target).layers.back().downProjection = ops::Projection();
  rejects([&] {
    static_cast<void>(model::RuntimeGeometry::from(broken, kv::Format::Int8, ops::GdnStateFormat::Float32));
  }, "invalid model runtime geometry", "a target projection without sizes reached arena sizing");
}

// The target layers the draft reads are the target's, ascending: arena
// sizing refuses a draft reading past the last one or one twice.
void checkCaptureLayers() {
  const auto refuses = [](uint32_t index, uint32_t layer, const std::string &what) {
    auto model = loadedModel<model::Qwen3_8Weights>();
    model.draft.layout.targetLayers[index] = layer;
    rejects([&] {
      static_cast<void>(model::RuntimeGeometry::from(model, kv::Format::Int8, ops::GdnStateFormat::Float32));
    }, "invalid model runtime geometry", what + " reached arena sizing");
  };
  refuses(4, 64, "a draft reading past the target's last layer");
  refuses(1, 5, "a draft reading a layer twice");
}

// The GDN value rows are sized with attentionWidth, so a layout whose value
// heads span another width is refused before loading. Arena sizing checks
// the GDN shape, whose packed rows must also hold the two gates of every
// value head.
void checkGdnWidths() {
  const auto sparse = loadedModel<model::Qwen3_6MoeWeights>();
  const auto sizeArenas = [&](const model::Qwen3_6MoeLayout &layout) {
    auto candidate = sparse;
    std::get<model::Qwen3_6MoeWeights>(candidate.target).layout = layout;
    static_cast<void>(model::RuntimeGeometry::from(candidate, kv::Format::Int8, ops::GdnStateFormat::Float32));
  };
  // The shipped sparse layout passes both checks.
  const model::Qwen3_6MoeLayout shipped;
  model::requireQwenLayout(shipped);
  sizeArenas(shipped);
  auto narrowValues = shipped;
  narrowValues.gdnValueHeads = narrowValues.gdnKeyHeads;
  narrowValues.convolutionDimension = 3 * narrowValues.gdnKeyHeads * narrowValues.gdnHeadDimension;
  rejects([&] { model::requireQwenLayout(narrowValues); }, "Qwen target layout is inconsistent",
          "a GDN value width other than attentionWidth was accepted");
  auto withoutGates = shipped;
  withoutGates.packedGdnWidth = shipped.convolutionDimension + shipped.attentionWidth;
  rejects([&] { sizeArenas(withoutGates); }, "invalid model runtime geometry",
          "packed GDN rows without the gates reached arena sizing");
  // Every family's layout, the 122B's among them, passes its architecture's
  // layout check, and its state layout sizes a layer's decode tape as the
  // GDN decode reads it, or the Mamba-2 decode a Mamba-2 family's; a layout
  // without recurrent layers holds no tape.
  model::forEachFamily([](const auto &family) {
    requireLayout(family);
    const model::GdnStateLayout state = family.gdnStateLayout();
    if constexpr (requires { family.mamba2Shape(); }) {
      require(state.tapeLayerBytes() == ops::mamba2TapeLayerBytes(family.mamba2Shape()),
              "a family's state layout does not size its decode tape as the Mamba-2 decode reads it");
      return;
    }
    require(family.gdnLayerCount() ? state.tapeLayerBytes() == ops::gdnTapeLayerBytes(test::gdnShape(family))
                                   : !state.tapeBytes(),
            "a family's state layout does not size its decode tape as the GDN decode reads it");
  });
  // A layout without GDN layers sets none of the GDN dimensions.
  auto strayGdn = model::FlintLayout{};
  strayGdn.gdnKeyHeads = 16;
  rejects([&] { model::requireQwenLayout(strayGdn); }, "Qwen target layout is inconsistent",
          "a layout without GDN layers was accepted with a GDN dimension");
  // The dense layout is checked like the sparse one: its convolution width
  // against its GDN heads.
  const model::Qwen3_8Layout dense;
  model::requireQwenLayout(dense);
  auto convolutionMismatch = dense;
  convolutionMismatch.convolutionDimension += dense.gdnHeadDimension;
  rejects([&] { model::requireQwenLayout(convolutionMismatch); }, "Qwen target layout is inconsistent",
          "an inconsistent dense layout was accepted");
}

// Muse Glimmer's layers as its own target runs them: 52 that attend through
// the shared attention, none of GDN state, three of every four over the 2047
// keys before a row with RoPE and the fourth over every key without; no MoE
// block, and a dense FFN each, which ends in a post norm: the Neural Engine's
// split is offered every one (aneFfnLayers), and their gate and up
// projections are the geometry's.
// Its norms' epsilons are the constants their kernels are compiled for; its
// drafts take its head's tokens and no softcap, and the head its softcap.
void checkMuseGlimmer() {
  const model::LoadedModel loaded = loadedModel<model::MuseGlimmerWeights>();
  const auto &weights = std::get<model::MuseGlimmerWeights>(loaded.target);
  const model::QwenTargetGeometry geometry =
      model::qwenTargetGeometry(weights, loaded.draft.layout.targetLayerIds());
  require(geometry.valid() && geometry.kvLayout.attentionLayers == 52 && !geometry.stateLayout.layers &&
              geometry.kvLayout.windowTokens == 2047 && std::popcount(geometry.kvLayout.windowedLayers) == 39,
          "Muse Glimmer's geometry is not its 52 attention layers', 39 of them windowed");
  for (uint32_t layer = 0; layer < geometry.layers; ++layer) {
    const bool full = layer % 4 == 3;
    require(geometry.attentionVariant(layer) ==
                ops::AttentionVariant{.rotated = !full, .windowTokens = full ? 0u : 2047u},
            "Muse Glimmer's layer " + std::to_string(layer) + " attends as another variant");
    require(!model::qwenMoeBlock(weights.layers[layer]) && model::denseFfn(weights.layers[layer]),
            "Muse Glimmer's layer " + std::to_string(layer) + " offers a MoE block, or no dense FFN");
  }
  require(model::aneFfnLayers(loaded).size() == 52 && !geometry.gateUpProjections.empty() &&
              !weights.layout.ffnEndsOnResidual,
          "the Neural Engine's split was not offered Muse Glimmer's FFNs, which end in a post norm, or its geometry "
          "lacks their gate and up");
  require(weights.layout.rmsEpsilon == SPLASH_RMS_EPSILON_E5 &&
              weights.layout.postNormEpsilon == SPLASH_RMS_EPSILON_E8 &&
              loaded.draft.layout.rmsEpsilon == SPLASH_RMS_EPSILON_E5 &&
              loaded.draft.layout.attentionShape().epsilon == SPLASH_RMS_EPSILON_E5 &&
              test::qwen3_8Draft().attentionShape().epsilon == SPLASH_RMS_EPSILON &&
              model::Qwen3_8Layout{}.rmsEpsilon == SPLASH_RMS_EPSILON,
          "a family's norms are of another epsilon than their kernels'");
  // Its drafts' finish beside its head's; every other family's drafts take
  // their head's, Inkling-2-Mini's its softcap.
  const auto finishes = [](const model::QwenTargetDimensions &target, float softcap, float draftSoftcap) {
    const ops::LogitFinishValues head = target.logitFinish(), draft = target.draftLogitFinish();
    return head.softcap == softcap && draft.softcap == draftSoftcap && head.tokens == target.tokens() &&
           draft.tokens == target.tokens();
  };
  require(finishes(geometry, 20.0F, 0.0F) && finishes(model::Qwen3_8Layout{}, 0.0F, 0.0F) &&
              finishes(model::Inkling2LoopLayout{}, 30.0F, 30.0F),
          "a family's drafts take another finish than theirs");
}

// A family's drafts' subsets of its vocabulary (draftVocabulary and
// narrowDraftVocabulary) lie in it, whole tiles of its head's rows, or the
// layout is refused before loading, rather than its logits width wrapping:
// the Qwen subsets over a vocabulary of 1,024 tokens, parts of half a tile
// and parts that cross. The whole vocabulary fits any.
void checkDraftVocabulary() {
  const model::Qwen3_8Layout shipped;
  auto small = shipped;
  small.vocabularySize = 1024;
  rejects([&] { model::requireQwenLayout(small); }, "Qwen target layout is inconsistent",
          "a subset past the vocabulary was accepted");
  small.draftVocabulary = {};
  rejects([&] { model::requireQwenLayout(small); }, "Qwen target layout is inconsistent",
          "a narrower subset past the vocabulary was accepted");
  small.narrowDraftVocabulary = {};
  model::requireQwenLayout(small);
  auto halfTile = shipped;
  halfTile.draftVocabulary.leading += QUANT_TILE_ROWS / 2;
  rejects([&] { model::requireQwenLayout(halfTile); }, "Qwen target layout is inconsistent",
          "a subset of part of a tile was accepted");
  auto crossed = shipped;
  crossed.draftVocabulary = {512, 448};
  rejects([&] { model::requireQwenLayout(crossed); }, "Qwen target layout is inconsistent",
          "a subset whose parts cross was accepted");
  auto narrowHalfTile = shipped;
  narrowHalfTile.narrowDraftVocabulary.leading += QUANT_TILE_ROWS / 2;
  rejects([&] { model::requireQwenLayout(narrowHalfTile); }, "Qwen target layout is inconsistent",
          "a narrower subset of part of a tile was accepted");
}

// A Qwen draft's narrower subset (96,064 head rows) costs no decode memory:
// its view is planned as the subset's (148,608 rows, Projection::plannedAs),
// so a layout's decode arenas with it are those without it on every family,
// core count and lane count. Planned on its own, it split K on Apple9 from 47
// to 72 cores (3,002 column tiles against 64 a core; the subset's 4,644 split
// from 73), and its partials took 7.5-10.2 MiB more at one lane and
// 29.9-40.8 MiB at four on a 60-core M3 Ultra.
template <class Weights>
void checkNarrowDraftArenas(const char *name, const decltype(Weights::layout) &layout,
                            const model::DFlashDraftLayout &draft) {
  auto without = layout;
  without.narrowDraftVocabulary = {};
  const model::LoadedModel narrow = loadedModel<Weights>(layout, draft), wide = loadedModel<Weights>(without, draft);
  for (uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores = 1; cores <= 80; ++cores) {
      DeviceCapabilities device;
      device.appleGpuFamily = family;
      device.gpuCoreCount = cores;
      device.memoryBytesPerSecond = kBytesPerSecondPerCore * cores;
      const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
      for (const uint32_t lanes : checkedLanes(model::ExecutionLimits::maximumBatchWidth)) {
        const auto planned = [&](const model::LoadedModel &loaded) {
          return model::plannedDecodeBytes(
              model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                           model::StreamedParts::loaded(loaded), lanes),
              plans);
        };
        require(planned(narrow) == planned(wide),
                std::string(name) + "'s narrower draft subset grew the decode arena of " + std::to_string(lanes) +
                    " lanes on " + std::to_string(cores) + " Apple" + std::to_string(family) + " cores");
      }
    }
}

// A target arena overlays mutually exclusive transient layer phases (GDN,
// attention, dense FFN and MoE FFN) past the carried group tensors: every
// carried tensor stays disjoint from every other tensor, every pair within one
// phase stays disjoint, every tensor is page-aligned and fits within the
// arena's bytes, and any model with two non-empty transient phases uses less
// memory than placing all tensors end to end. A prefill arena places the
// draft's context tables (prefillContextTensor) from the end of the carried
// tensors and its other tensors past the target's, all page-aligned and
// disjoint, and saves what of the tables the transient workspace holds: on
// each target's prompt commands and, for a MoE target whose experts stream,
// on its prefill group; the targets include Qwen4-35B-A3B's layout with its
// draft.
void checkTargetArenaTransientAliasing(const char *name, const model::LoadedModel &loaded) {
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
  const auto checkShape = [&](const model::RuntimeGeometry &geometry, const model::TargetRows &shape,
                              const char *kind) {
    const model::TargetArenaLayout layout = model::targetArenaLayout(geometry.target, shape);
    require(layout.bytes == model::TargetArena::bytes(geometry.target, shape),
            std::string(name) + " " + kind + ": target arena bytes disagree with its layout");
    uint64_t unaliased = 0;
    std::array<uint64_t, static_cast<uint32_t>(model::TargetPhase::Count)> phaseBytes{};
    for (uint32_t i = 0; i < model::targetTensorCount; ++i) {
      const uint64_t size = layout.sizes[i];
      if (!size) continue;
      const uint64_t start = layout.offsets[i], end = start + alignUp(size);
      require(start % kHostPageBytes == 0 && end <= layout.bytes,
              std::string(name) + " " + kind + ": target tensor is misaligned or past the arena");
      unaliased += alignUp(size);
      const model::TargetPhase phase = model::targetTensorPhase(static_cast<model::TargetTensor>(i));
      phaseBytes[static_cast<uint32_t>(phase)] += alignUp(size);
      for (uint32_t j = i + 1; j < model::targetTensorCount; ++j) {
        if (!layout.sizes[j]) continue;
        const model::TargetPhase other = model::targetTensorPhase(static_cast<model::TargetTensor>(j));
        const bool mustDisjoint = phase == model::TargetPhase::Carried || other == model::TargetPhase::Carried ||
                                  phase == other;
        if (!mustDisjoint) continue;
        const uint64_t otherStart = layout.offsets[j], otherEnd = otherStart + alignUp(layout.sizes[j]);
        const auto mixRows = [](uint32_t index) {
          const auto tensor = static_cast<model::TargetTensor>(index);
          return tensor == model::TargetTensor::Hidden0 || tensor == model::TargetTensor::Hidden1 ||
                 tensor == model::TargetTensor::Normalized;
        };
        if (shape.chunks > 1 && geometry.target.hyperConnected() && mixRows(i) && mixRows(j)) {
          const uint64_t chunk = alignUp(uint64_t{shape.chunkRows} * geometry.target.hiddenSize * sizeof(uint16_t));
          require(start == otherStart && size == layout.sizes[j] && size == chunk * shape.chunks,
                  std::string(name) + ": grouped mixes must share one complete bf16 row table per chunk");
        } else {
          require(end <= otherStart || otherEnd <= start,
                  std::string(name) + " " + kind + ": carried or same-phase target tensors overlap");
        }
      }
    }
    uint32_t nonEmptyTransient = 0;
    for (uint32_t p = 1; p < phaseBytes.size(); ++p) nonEmptyTransient += phaseBytes[p] != 0;
    require(nonEmptyTransient < 2 || layout.bytes < unaliased,
            std::string(name) + " " + kind + ": mutually exclusive transient phases did not share memory");
  };
  const model::StreamedParts loadedParts = model::StreamedParts::loaded(loaded);
  const auto four = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, loadedParts);
  const auto checkContext = [&](const model::RuntimeGeometry &geometry) {
    const model::PrefillArenaLayout layout = model::prefillArenaLayout(geometry, plans);
    const model::TargetArenaLayout &target = layout.target;
    uint64_t contextBytes = 0, unshared = target.bytes;
    for (uint32_t i = 0; i < model::prefillTensorCount; ++i) {
      const uint64_t size = alignUp(layout.sizes[i]);
      if (!size) continue;
      const bool context = model::prefillContextTensor(static_cast<model::PrefillTensor>(i));
      const uint64_t start = layout.offsets[i], end = start + size;
      unshared += size;
      if (context) contextBytes += size;
      require(start % kHostPageBytes == 0 && end <= layout.bytes &&
                  start >= (context ? target.carriedBytes : target.bytes),
              std::string(name) + ": prefill tensor outside its phase");
      for (uint32_t j = 0; j < i; ++j)
        if (layout.sizes[j])
          require(end <= layout.offsets[j] || layout.offsets[j] + alignUp(layout.sizes[j]) <= start,
                  std::string(name) + ": prefill tensors overlap");
    }
    require(layout.bytes + std::min(contextBytes, target.bytes - target.carriedBytes) == unshared,
            std::string(name) + ": the draft's context tables did not share the target's transient workspace");
  };
  checkContext(four);
  checkShape(four, model::prefillTargetRows(four, plans), "prefill");
  checkShape(four, model::decodeTargetRows(four, plans), "decode-4L");
  const auto eight =
      model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, loadedParts, 8);
  checkShape(eight, model::decodeTargetRows(eight, plans), "decode-8L");
  if (four.target.ffnKind == model::QwenFfnKind::SparseMoe) {
    model::StreamedParts streamed = loadedParts;
    streamed.experts = true;
    const auto grouped =
        model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, streamed);
    checkContext(grouped);
    checkShape(grouped, model::prefillTargetRows(grouped, plans), "prefill-group");
  }
}

} // namespace

// A prefill chunk's attention plan follows the history its chunk committed:
// a short chunk after a long cached prefix shares its parts' pages out over
// more splits than the same chunk after none.
void checkPrefillAttentionHistory() {
  const auto geometry = model::RuntimeGeometry::from(loadedModel<model::Qwen3_6MoeWeights>(), kv::Format::Int8,
                                                     ops::GdnStateFormat::Float32);
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
  const uint32_t heads = geometry.target.attentionQueryHeads;
  const kv::Layout &layout = geometry.target.kvLayout;
  const auto splitsAfter = [&](uint32_t history) {
    const std::array chunk{ops::PagedAttention::chunkParams(history, 24, 32, (history + 24 + 31) / 32)};
    return plans.attention(chunk, heads, layout, plans.sequenceAttentionWorkspace(heads, layout), ops::StepKind::Prefill)
        .sequences()[0]
        .splits;
  };
  require(splitsAfter(65'536) > splitsAfter(0), "a chunk's attention plan does not follow its history");
}

int main() {
  try {
    checkPrefillAttentionHistory();
    checkUnsizedProjection();
    checkCaptureLayers();
    checkGdnWidths();
    checkMuseGlimmer();
    checkDraftVocabulary();
    checkNarrowDraftArenas<model::Qwen3_8Weights>("Qwen3.8-27B", {}, test::qwen3_8Draft());
    checkNarrowDraftArenas<model::Qwen3_6MoeWeights>("Qwen3.6-35B-A3B", {}, test::qwen3_6MoeDraft());
    checkNarrowDraftArenas<model::Qwen3_6MoeWeights>("Qwen3.5-122B", model::kQwen3_5_122BLayout,
                                                     test::qwen3_5_122BDraft());
    checkNarrowDraftArenas<model::Qwen4ExpWeights>("Qwen3.8-Flash-Next", {}, test::flashNextDraft());
    checkNarrowDraftArenas<model::Qwen4ExpWeights>("Qwen4-35B-A3B", model::kQwen4_35BLayout, test::qwen4_35bDraft());
    checkGateUpLayers();
    checkMixedTrellisExperts();
    checkDraftGateScratch(loadedModel<model::Qwen3_8Weights>());
    checkDraftGateScratch(loadedModel<model::Qwen3_6MoeWeights>());
    checkDraftGateScratch(loadedModel<model::Qwen3_6MoeWeights>(model::kQwen3_5_122BLayout, test::qwen3_5_122BDraft()));
    checkDraftGateScratch(loadedModel<model::Qwen4ExpWeights>());
    checkDraftGateScratch(loadedModel<model::MuseGlimmerWeights>());
    checkYarnGeometry();
    checkIndexTables();
    checkSpilledKvGeometry();
    checkArenasWithoutGdnLayers();
    checkDenseHalves();
    checkPrefillInt8Scratch();
    checkFamilyActivations();
    checkDraftLogits(loadedModel<model::Qwen3_8Weights>());
    checkDraftLogits(loadedModel<model::Qwen3_6MoeWeights>());
    checkDraftLogits(loadedModel<model::MuseGlimmerWeights>());
    checkLaneScratch(loadedModel<model::Qwen3_8Weights>());
    checkLaneScratch(loadedModel<model::Qwen3_6MoeWeights>());
    checkLaneScratch(loadedModel<model::Qwen3_6MoeWeights>(model::kQwen3_5_122BLayout, test::qwen3_5_122BDraft()));
    checkLaneScratch(loadedModel<model::MuseGlimmerWeights>());
    // Decode arenas: a layer's transient tensors share one region by phase (TargetArena), and the draft
    // selector's partial ids and values are sized for its most shards (32), two buffers of four lanes' 28 positions.
    checkArenasHoldTheirLanes("Qwen3.8-27B", loadedModel<model::Qwen3_8Weights>(), {137'478'144, 120'586'240},
                              {464'830'464, 447'807'488, 447'807'488});
    checkArenasHoldTheirLanes("Qwen3.6-35B-A3B", loadedModel<model::Qwen3_6MoeWeights>(), {109'101'056, 101'957'632},
                              {299'270'144, 230'572'032, 230'572'032});
    checkArenasHoldTheirLanes("Qwen3.6-35B-A3B of oQh experts", trellisExperts(), {109'068'288, 101'924'864},
                              {320'536'576, 302'956'544, 302'956'544});
    // PLE and the mixer share their row buffers with the block scores,
    // saving one 40 MiB stream and the 64 MiB + 32 KiB score matrix.
    checkArenasHoldTheirLanes("Qwen3.8-Flash-Next", loadedModel<model::Qwen4ExpWeights>(),
                              {136'413'184, 127'827'968}, {678'051'840, 560'889'856, 560'889'856});
    checkArenasHoldTheirLanes("Inkling-2-Mini", loadedModel<model::Inkling2LoopWeights>(),
                              {148'275'200, 143'900'672}, {470'155'264, 382'812'160, 382'812'160});
    checkArenasHoldTheirLanes("Muse-Glimmer-1.5-30B", loadedModel<model::MuseGlimmerWeights>(),
                              {124'043'264, 104'136'704}, {481'427'456, 461'520'896, 461'520'896});
    checkShardedSelectionScratch();
    checkTargetArenaTransientAliasing("Qwen3.8-27B", loadedModel<model::Qwen3_8Weights>());
    checkTargetArenaTransientAliasing("Qwen3.6-35B-A3B", loadedModel<model::Qwen3_6MoeWeights>());
    checkTargetArenaTransientAliasing("Qwen3.5-122B",
                                      loadedModel<model::Qwen3_6MoeWeights>(model::kQwen3_5_122BLayout,
                                                                            test::qwen3_5_122BDraft()));
    checkTargetArenaTransientAliasing("Qwen3.8-Flash-Next", loadedModel<model::Qwen4ExpWeights>());
    checkTargetArenaTransientAliasing("Qwen4-35B-A3B",
                                      loadedModel<model::Qwen4ExpWeights>(model::kQwen4_35BLayout,
                                                                         test::qwen4_35bDraft()));
    checkTargetArenaTransientAliasing("Flint", loadedModel<model::FlintWeights>());
    checkTargetArenaTransientAliasing("Inkling-2-Mini", loadedModel<model::Inkling2LoopWeights>());
    checkTargetArenaTransientAliasing("Muse-Glimmer-1.5-30B", loadedModel<model::MuseGlimmerWeights>());
    checkDecodeArenaPages(loadedModel<model::Qwen3_8Weights>());
    checkDecodeArenaPages(loadedModel<model::Qwen3_6MoeWeights>());
    checkDecodeArenaPages(loadedModel<model::MuseGlimmerWeights>());
    checkDecodeStepRows(loadedModel<model::Qwen3_8Weights>());
    checkDecodeStepRows(loadedModel<model::Qwen3_6MoeWeights>());
    checkDecodeStepRows(loadedModel<model::MuseGlimmerWeights>());
    checkDecodeStepMoe(loadedModel<model::Qwen3_6MoeWeights>());
    checkMoeInt8Passes(loadedModel<model::Qwen3_6MoeWeights>());
    checkDecodeStepMoe(loadedModel<model::Qwen3_6MoeWeights>(model::kQwen3_5_122BLayout, test::qwen3_5_122BDraft()));
    checkDecodeStepMoe(loadedModel<model::Qwen4ExpWeights>());
    checkDecodeStepMoe(loadedModel<model::Inkling2LoopWeights>());
    std::cout << "model execution plans: PASS (four paired geometries)\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
