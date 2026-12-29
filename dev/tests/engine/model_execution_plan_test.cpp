#include "TestChecks.hpp"
#include "TestDrafts.hpp"
#include "TestFamilies.hpp"
#include "TestLanes.hpp"
#include "TestModel.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/RuntimeArenas.hpp"
#include "ops/AneFfn.hpp"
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

// The matrix tile's split law reads it (KernelCalibration::memoryBytesPerSecond).
constexpr uint64_t kBytesPerSecondPerCore = 13'500'000'000;
// By GPU family and cores: 20 cores of each family, and the Ultras' two dies.
constexpr std::pair<uint32_t, uint32_t> kDevices[] = {{9, 20},  {9, 60},  {9, 80}, {10, 20},
                                                      {10, 64}, {10, 80}, {11, 20}};

using namespace splash;

using splash::test::checkedLanes;
using splash::test::rejects;
using splash::test::require;

ops::ExecutionPlans plansOf(uint32_t family = 10, uint32_t cores = 20,
                            ops::Int8Activations int8 = ops::Int8Activations::On) {
  DeviceCapabilities device;
  device.appleGpuFamily = family;
  device.gpuCoreCount = cores;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * cores;
  return ops::ExecutionPlans(device, int8);
}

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

// At the sizes of `family`, its projections in `format`, paired with `draft`.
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
    target.layers.resize(layout.layers);
    for (auto &layer : target.layers) {
      layer.mixer.inputProjection = projection(layout.packedFullWidth, layout.hiddenSize);
      layer.mixer.outputProjection = projection(layout.hiddenSize, layout.attentionWidth);
      layer.ffn.gate = projection(layout.intermediateSize, layout.hiddenSize);
      layer.ffn.up = layer.ffn.gate;
      layer.ffn.down = projection(layout.hiddenSize, layout.intermediateSize);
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
        layer.ffn.gate = projection(layout.intermediateSize, layout.hiddenSize);
        layer.ffn.up = layer.ffn.gate;
        layer.ffn.down = projection(layout.hiddenSize, layout.intermediateSize);
      }
      if constexpr (std::is_same_v<Weights, model::FlintWeights>) {
        if (i < layout.leadingDenseLayers) {
          layer.ffn = model::QwenDenseFfnWeights{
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

// Gate and up run as one plan: their shapes must match, their formats need not.
void checkGateUpLayers() {
  auto dense = loadedModel<model::Qwen3_8Weights>();
  auto &target = std::get<model::Qwen3_8Weights>(dense.target);
  const ops::Projection up = target.layers.front().ffn.up;
  target.layers.front().ffn.up = ops::Projection(
      up.outputSize, up.inputSize + 256,
      ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_Q4K, up.outputSize, up.inputSize + 256, {}, {}, {})}});
  rejects([&] { static_cast<void>(model::qwenTargetGeometry(target, dense.draft.layout.targetLayerIds())); },
          "fused gate/up projections must have matching shapes", "mismatched fused gate/up shapes reached execution");
  target.layers.front().ffn.up = up;
  const auto planes = [&](uint32_t format) {
    return ops::Projection(
        up.outputSize, up.inputSize,
        ops::BlockWeights{{ops::QuantizedSegment::planes(format, up.outputSize, up.inputSize, {}, {}, {})}});
  };
  auto &mixed = target.layers.back();
  mixed.ffn.up = planes(GGUF_FMT_Q80);
  for (uint32_t family : {9U, 10U, 11U}) {
    mixed.ffn.gate = planes(GGUF_FMT_F16);
    const ops::ExecutionPlans plans = plansOf(family, 16);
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
        // A gate/up pair on the decode tiles, past them the up-with-gate pass (Linear::addSwiGlu).
        const uint32_t rows = model::ExecutionLimits::stepRows(lanes);
        const auto plan = plans.decodeLinear().plan({{up.outputSize, up.inputSize}, rows,
            rows <= ops::kMaximumDecodeTileRows ? ops::LinearEpilogue::GateUp : ops::LinearEpilogue::UpWithGate}, up);
        const uint64_t gate = plan.gateScratchBytes();
        const auto required = plan.scratchSize();
        require(scratch.input >= required.input && scratch.sums >= required.sums &&
                    scratch.partials >= required.partials && scratch.counters >= required.counters,
                "the decode arena is below a gate/up layer's scratch");
        require(model::DecodeArena::gateScratchBytes(geometry, plans) >= gate, "the gate/up workspace is too small");
        // An F16 and Q8_0 pair stages on Apple9 and runs the matrix tile elsewhere, past its row group the prefill tile
        // where that fills the cores.
        if (rows > ops::kMaximumDecodeTileRows) continue;
        const auto pair = plans.decodeLinear().plan(mixed.ffn.up, rows,
                                                    ops::LinearEpilogue::GateUp, &mixed.ffn.gate);
        const auto paired = pair.scratchSize();
        uint32_t storage = 0;
        for (const auto &shape : geometry.target.decodeProjections)
          storage = std::max(storage, plans.decodeLinear().storageRows(rows, shape));
        const std::array<const ops::Projection *, 2> tensors{&mixed.ffn.up, &mixed.ffn.gate};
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
      for (uint32_t columns = 512; columns <= up.outputSize; columns += 512)
        for (uint32_t rows = 1; rows <= 64; ++rows)
          for (const auto epilogue : {ops::LinearEpilogue::None, ops::LinearEpilogue::GateUp}) {
            const auto required = plans.linear().plan({{columns, up.inputSize}, rows, epilogue}, up).scratchSize();
            require(sizes[uint32_t(model::PrefillTensor::LinearPartials)] >= required.partials &&
                        sizes[uint32_t(model::PrefillTensor::LinearCounters)] >= required.counters &&
                        sizes[uint32_t(model::PrefillTensor::LinearTable)] >= required.input &&
                        sizes[uint32_t(model::PrefillTensor::LinearSums)] >= required.sums,
                    "the prefill scratch does not hold " + std::to_string(columns) + " channels of a split gate and up over " +
                        std::to_string(rows) + " rows, family " + std::to_string(family));
          }
    }
    // Even at one or two rows a mixed pair cannot use the column tile, and updating either tensor separates the plans.
    mixed.ffn.gate = planes(GGUF_FMT_Q4K);
    auto &gate = mixed.ffn.gate, &up = mixed.ffn.up;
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

// A draft's gate/up pair fits the arena's gate scratch at every lane count; one lane's stores 16 rows where it runs two
// passes on the 16-row tile.
void checkDraftGateScratch(const model::LoadedModel &loaded) {
  const auto &d = loaded.draft.layout;
  const ops::Projection up(d.intermediateSize, d.hiddenSize,
                           ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_AF4G64, d.intermediateSize,
                                                                            d.hiddenSize, {}, {}, {})}});
  const model::StreamedParts parts = model::StreamedParts::loaded(loaded);
  for (uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores : {8U, 10U, 12U, 14U, 16U, 18U, 20U, 30U, 32U, 40U, 60U, 64U, 80U}) {
      const ops::ExecutionPlans plans = plansOf(family, cores);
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

// The arena holds the int8 tile's codes and scales for a full chunk of the target's widest projection, wherever the
// family runs that tile.
void checkPrefillInt8Scratch() {
  for (uint32_t family : {9U, 10U, 11U})
    for (const ops::Int8Activations setting : {ops::Int8Activations::On, ops::Int8Activations::Off}) {
      const ops::ExecutionPlans plans = plansOf(family, 20, setting);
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
      for (const model::LoadedModel &sixBit :
           {loadedModel<model::Qwen3_8Weights>({}, test::qwen3_8Draft(), GGUF_FMT_Q6K),
            loadedModel<model::Qwen3_6MoeWeights>({}, draftOf<model::Qwen3_6MoeWeights>(), GGUF_FMT_Q6K)})
        require(int8Scratch(sixBit) == tables(sixBit), "the prefill arena of a Q6_K target holds int8 prefill scratch");
      const uint32_t down = model::Qwen3_8Layout{}.intermediateSize;
      const model::LoadedModel q4k = loadedModel<model::Qwen3_8Weights>();
      const auto [table, sums] = int8Scratch(q4k);
      const auto [decodeTable, decodeSums] = tables(q4k);
      const bool int8 = family >= 10 && setting == ops::Int8Activations::On;
      require(table == std::max<uint64_t>(decodeTable, int8 ? gguf_prefill_int8_table_bytes(down, SPLASH_PREFILL_TOKEN_BUDGET) : 0) &&
                  sums == std::max<uint64_t>(
                              decodeSums, int8 ? gguf_int8_tiles_sums_bytes(down, SPLASH_PREFILL_TOKEN_BUDGET) : 0),
              "the prefill arena of a Q4_K target holds other int8 prefill scratch than its down projection's");
    }
}

// A start without --activations takes its family's default (ModelDescriptor::activations).
void checkFamilyActivations() {
  uint32_t families = 0;
  model::forEachFamily([&](const auto &layout) {
    model::ModelDescriptor descriptor;
    descriptor.target = layout;
    const bool bf16 = std::is_same_v<std::decay_t<decltype(layout)>, model::Inkling2LoopLayout>;
    using enum ops::Int8Activations;
    const ops::Int8Activations rounds = layout.int8EveryStep ? EveryStep : On;
    require(descriptor.activations() == (bf16 ? Off : rounds) && descriptor.activations(On) == rounds &&
                descriptor.activations(Off) == Off,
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
  const std::array sequence{ops::PagedAttention::chunkParams(32768, 64, (32768 + 64 + 31) / 32)};
  for (uint32_t family : {9U, 10U, 11U}) {
    const auto int8Paths = [&](std::optional<ops::Int8Activations> given, const model::ModelDescriptor &model) {
      const ops::ExecutionPlans plans = plansOf(family, 20, given.value_or(model.activations()));
      const bool tile = plans.linear().plan(af4, 2048, ops::LinearEpilogue::Residual).configuration().tile ==
                        ops::LinearTile::GgufPrefillInt8;
      const bool queries = plans.attention(sequence, 16, layout, plans.sequenceAttentionWorkspace(16, layout),
                                           ops::StepKind::Prefill)
                               .splitPipeline()
                               .find("q8q") != std::string::npos;
      require(tile == queries && tile == (plans.hyperStreamElement() == ops::FloatOutput::BFloat16) &&
                  tile == (plans.linear().int8Activations() == ops::Int8Activations::On && family >= 10),
              "the int8 prefill tile, INT8 queries and bf16 residual streams do not follow the plans' activations");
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

// A decode arena serves every lane count up to its own, and a staged plan's partials grow with its rows.
void checkLaneScratch(const model::LoadedModel &loaded) {
  for (const uint32_t runtimeLanes : {model::ExecutionLimits::defaultLanes, model::kLaneCount}) {
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                     model::StreamedParts::loaded(loaded), runtimeLanes);
  const auto &d = geometry.draft;
  const auto &target = geometry.target;
  // The output columns select the plan where the matrix is a view of the head (ops::ProjectionShape::planOutputs).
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
      const ops::ExecutionPlans plans = plansOf(family, cores);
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

// A draft's logits fit the arena whatever vocabularies its lanes take: most where all take the whole one.
void checkDraftLogits(const model::LoadedModel &loaded) {
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                     model::StreamedParts::loaded(loaded),
                                                     model::ExecutionLimits::maximumBatchWidth);
  const auto &target = geometry.target;
  const uint32_t subset = target.draftVocabulary.columns(target.vocabularySize),
                 narrow = target.narrowDraftVocabulary == ops::DraftVocabulary{}
                              ? subset
                              : target.narrowDraftVocabulary.columns(target.vocabularySize);
  for (uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores : {10U, 20U, 60U, 64U, 80U}) {
      const ops::ExecutionPlans plans = plansOf(family, cores);
      const uint64_t share = model::decodeTensorBytes(geometry, plans)[uint32_t(model::DecodeTensor::Logits)];
      for (uint32_t lanes = 1; lanes <= model::ExecutionLimits::maximumBatchWidth; ++lanes) {
        uint64_t bytes = 0;
        require(uint64_t{narrow} + (subset - narrow) + (target.vocabularySize - subset) == target.vocabularySize &&
                    narrow <= subset && subset <= target.vocabularySize,
                "a draft step's blocks are not the head's rows once");
        for (const uint32_t columns : {narrow, subset - narrow, target.vocabularySize - subset})
          for (ops::ProjectionShape shape : target.decodeProjections)
            if (columns && shape.outputSize == subset && shape.inputSize == target.hiddenSize && !shape.planOutputs) {
              shape.outputSize = columns;
              shape.planOutputs = subset;
              const uint32_t proposals = lanes * (plans.draftBlockRows(geometry.draft.longestBlock, lanes) - 1);
              bytes += uint64_t{plans.decodeLinear().storageRows(proposals, shape)} * columns * sizeof(float);
            }
        require(bytes && bytes <= share * model::decodeTensorShares(model::DecodeTensor::Logits, lanes),
                "the decode arena does not hold a draft step's logits of " + std::to_string(lanes) + " lanes");
      }
    }
}

// A step's MoE workspace fits the arena at any rows, also past 32, where plans take 32-row expert tiles.
void checkDecodeStepMoe(const model::LoadedModel &loaded) {
  for (const auto &[lanes, stepRows] : {std::pair{4U, 64U}, {8U, 128U}, {32U, SPLASH_MAXIMUM_STEP_ROWS}})
  for (const auto [family, cores] : kDevices) {
    const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                       model::StreamedParts::loaded(loaded), lanes);
    const ops::ExecutionPlans plans = plansOf(family, cores);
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

// Past one decode tile's 64 rows the plans store whole row groups, up to 128 rows at eight lanes, which the arena's row
// tensors hold.
void checkDecodeStepRows(const model::LoadedModel &loaded) {
  const model::StreamedParts parts = model::StreamedParts::loaded(loaded);
  for (const auto [family, cores] : kDevices) {
    const ops::ExecutionPlans plans = plansOf(family, cores);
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
      // Three lanes' 48 rows are stored in the prefill tile's whole 32.
      require(held == model::decodeTensorShares(model::DecodeTensor::CapturedTargetHidden, lanes) * model::kDecodeRows &&
                  (lanes > 4 || held == (lanes == 3 ? 64 : rows)),
              "a decode step of " + std::to_string(lanes) +
                  " lanes holds other rows than its step's (ExecutionLimits::stepRows)");
      require(storage(geometry, rows) <= held, "the decode arena does not hold the storage of a step of " +
                                                   std::to_string(lanes) + " lanes' plans on Apple" +
                                                   std::to_string(family));
      // Past two row groups the plans store at most the prefill tile's whole tiles.
      if (lanes == model::kLaneCount)
        for (uint32_t most = 2 * ops::kMaximumDecodeTileRows + 1; most <= model::ExecutionLimits::maximumStepRows; ++most)
          require(storage(geometry, most) <= ops::mostStorageRows(most),
                  "a decode step of " + std::to_string(most) + " rows stores more than its row tensors hold on Apple" +
                      std::to_string(family));
    }
  }
}

// A stream of experts whose loads add nothing.
struct NoLoads final : ops::MoeExpertStream {
  void addLoad(metal::CommandGraph &, std::span<const ops::MoeLoadPart>, uint32_t,
               const std::function<void()> &) const override {}
  bool whole() const override { return false; }
};

// Affine and trellis blocks share a plan, but only a trellis block dispatches the matrix kernels.
void checkMixedTrellisExperts() {
  const auto &layout = model::kQwen4_35BLayout;
  const ops::Projection head(layout.vocabularySize, layout.hiddenSize,
      ops::BlockWeights{{ops::QuantizedSegment::floats(layout.vocabularySize, layout.hiddenSize, {})}});
  const ops::ExecutionPlans plans({.appleGpuFamily = 10, .gpuCoreCount = 20}, ops::Int8Activations::On);
  ops::BlockMoeWeights plain, rounded, trellis;
  for (auto *block : {&plain, &rounded, &trellis}) {
    const auto projection = [&](uint32_t n, uint32_t k, bool shared) {
      const uint32_t rows = shared ? n : n * layout.experts;
      if (block == &trellis) return trellisSegment(rows, k);
      const uint32_t format = block == &rounded ? GGUF_FMT_AF4G64 : shared ? GGUF_FMT_AF8G128 : GGUF_FMT_AF8G64;
      return ops::QuantizedSegment::planes(format, rows, k, {}, {}, {});
    };
    block->gate = block->up = {projection(512, 2048, false), projection(512, 2048, true)};
    block->down = {projection(2048, 512, false), projection(2048, 512, true)};
  }
  const auto check = [&](const auto *first, const auto *second, bool matrix) {
    const ops::BlockMoeWeights *blocks[]{first, second};
    model::QwenTargetGeometry geometry(layout, {});
    geometry.finish(blocks, head);
    const auto chunk = plans.moe(geometry.moeShape(), geometry.moeRouterFormat, SPLASH_PREFILL_TOKEN_BUDGET,
                                 ops::StepKind::Prefill);
    require(chunk.configuration().int8Passes == (!matrix && (first == &rounded || second == &rounded)),
            "wrong int8 passes in a chunk of Qwen4 experts");
    const auto plan = plans.moe(geometry.moeShape(), geometry.moeRouterFormat, 8, ops::StepKind::Decode);
    require(plan.shape().trellisExperts == matrix &&
                (!matrix || (plan.tileRows() >= 16 && !plan.narrow())),
            "wrong shared plan for Qwen4 experts");
    return plan;
  };
  check(&plain, &plain, false);
  check(&trellis, &trellis, true);
  check(&trellis, &plain, true);
  check(&plain, &rounded, false);
  check(&trellis, &rounded, true);
  const auto mixed = check(&plain, &trellis, true);
  metal::CommandGraph graph;
  // This fixture has no GPU buffers: check the dispatch each path entered before it binds the missing table.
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

// The int8 passes run where the experts take them (MoeShape::int8Routes), int8 is on, the dense prefill runs int8 and
// the chunk is past 64 rows.
void checkMoeInt8Passes(const model::LoadedModel &loaded) {
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  model::QwenTargetGeometry target = geometry.target;
  target.moeInt8Routes = ops::kInt8PassRoutesPerExpert;
  const auto planned = model::RuntimeGeometry::from(loaded.descriptor, loaded.draft.layout, target, kv::Format::Int8,
                                                    ops::GdnStateFormat::Float32, {.experts = true});
  require(planned.target.moeShape().int8Routes == target.moeInt8Routes,
          "a start that streams its experts plans no int8 passes");
  for (uint32_t family : {10U, 11U}) {
    const ops::ExecutionPlans plans = plansOf(family, 20, ops::Int8Activations::Off), int8 = plansOf(family);
    ops::MoeShape shape = geometry.target.moeBlockShape();
    shape.int8Routes = ops::kInt8PassRoutesPerExpert;
    uint32_t taken = 0;
    for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; ++rows) {
      if (!int8.moe(shape, geometry.target.moeRouterFormat, rows, ops::StepKind::Prefill).configuration().int8Passes) continue;
      ++taken;
      const ops::MoePlan plan = plans.moe(shape, geometry.target.moeRouterFormat, rows, ops::StepKind::Prefill);
      require(!plan.configuration().int8Passes && plan.workspace().inputCodesBytes == 0,
              "a MoE plan of Apple" + std::to_string(family) + " with bf16 activations of " +
                  std::to_string(rows) + " rows runs int8 passes");
    }
    const ops::MoePlan widest =
        int8.moe(shape, geometry.target.moeRouterFormat, SPLASH_PREFILL_TOKEN_BUDGET, ops::StepKind::Prefill);
    require(taken && widest.configuration().int8Passes,
            "no chunk of Apple" + std::to_string(family) + " takes the int8 passes with int8 activations on");
  }
}

// The plan counts whole host pages, as Metal allocates and the memory ledger charges them.
void checkDecodeArenaPages(const model::LoadedModel &loaded) {
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  for (const auto [family, cores] : kDevices) {
    const ops::ExecutionPlans plans = plansOf(family, cores);
    const ops::LinearScratchSize linear = model::DecodeArena::linearScratchSize(geometry, plans);
    uint64_t pages = model::decodeArenaBaseBytes(geometry, plans);
    for (const uint64_t scratch : {model::DecodeArena::gateScratchBytes(geometry, plans), linear.input, linear.sums,
                                   linear.partials, linear.counters, linear.rotated})
      pages += alignUp(scratch);
    require(model::decodeArenaBytes(geometry, plans) == pages,
            "the decode arena's plan does not count each of its buffers in whole host pages");
  }
}

// Arenas hold their runtime's lanes; a default runtime's are pinned to the byte: `decode` for Apple9 and Apple10
// (Apple11 plans as Apple10), and `prefill`.
void checkArenasHoldTheirLanes(const char *name, const model::LoadedModel &loaded, std::array<uint64_t, 2> decode,
                               std::array<uint64_t, 3> prefill) {
  const model::StreamedParts parts = model::StreamedParts::loaded(loaded);
  const auto four = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts);
  const auto eight = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts, 8);
  const ops::ExecutionPlans plans = plansOf();
  require(four.target.lanes == model::ExecutionLimits::defaultLanes &&
              model::plannedDecodeBytes(eight, plans) > model::plannedDecodeBytes(four, plans) &&
              model::plannedPrefillBytes(eight, plans) >= model::plannedPrefillBytes(four, plans),
          std::string(name) + "'s eight lanes' arenas hold no more than four's");
  rejects([&] { static_cast<void>(model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                               parts, model::ExecutionLimits::maximumBatchWidth + 1)); },
          "invalid model runtime lanes", "a runtime of more lanes than a step holds was planned");
  for (uint32_t family : {9U, 10U, 11U}) {
    const ops::ExecutionPlans familyPlans = plansOf(family);
    require(model::plannedDecodeBytes(four, familyPlans) == decode[family == 9 ? 0 : 1] &&
                model::plannedPrefillBytes(four, familyPlans) == prefill[family - 9],
            std::string(name) + "'s default arenas are not the base's on Apple" + std::to_string(family) + " (" +
                std::to_string(model::plannedDecodeBytes(four, familyPlans)) + " and " +
                std::to_string(model::plannedPrefillBytes(four, familyPlans)) + " bytes)");
  }
  for (const auto [family, cores] : kDevices) {
    const ops::ExecutionPlans familyPlans = plansOf(family, cores);
    uint64_t fewer = 0;
    for (const uint32_t lanes : checkedLanes(model::ExecutionLimits::maximumBatchWidth)) {
      const auto geometry =
          model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts, lanes);
      const uint64_t decode = model::plannedDecodeBytes(geometry, familyPlans);
      const uint32_t longest = geometry.draft.longestBlock, drafted = familyPlans.draftStepRows(longest, lanes),
                     held = model::draftArenaLanes(geometry, familyPlans) * familyPlans.draftBlockRows(longest, 1);
      require(decode >= fewer && held >= drafted && held <= model::ExecutionLimits::maximumStepRows &&
                  (lanes != model::ExecutionLimits::defaultLanes || held == drafted) &&
                  model::decodeTargetRows(geometry, familyPlans).rows >= geometry.target.stepRows(),
              std::string(name) + "'s arenas of " + std::to_string(lanes) + " lanes on Apple" +
                  std::to_string(family) + ", " + std::to_string(cores) + " cores, do not hold their lanes");
      fewer = decode;
    }
  }
}

// Selection shards past 32,768 complete blocks before a lane's anchor, from 131,075 tokens on; arenas hold its scratch
// only for such a context.
void checkShardedSelectionScratch() {
  static_assert(!ops::BlockIndexer::shardsSelection(131'072) && !ops::BlockIndexer::shardsSelection(131'075) &&
                ops::BlockIndexer::shardsSelection(131'076) && ops::BlockIndexer::shardsSelection(163'840));
  require(!model::ModelMemoryPlan::plannedWithShardedSelection(0) &&
              !model::ModelMemoryPlan::plannedWithShardedSelection(131'072) &&
              model::ModelMemoryPlan::plannedWithShardedSelection(163'840),
          "arenas were planned with sharded selection's scratch for a context asked for that cannot reach it, or "
          "without it for one that can");
  const ops::ExecutionPlans plans = plansOf();
  // The bytes the scratch adds to `loaded`'s arenas of `lanes` lanes.
  const auto scratch = [&](const model::LoadedModel &loaded, uint32_t lanes) {
    const model::StreamedParts parts = model::StreamedParts::loaded(loaded);
    const auto sharded =
        model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts, lanes, true,
                                     plans.hyperStreamElement());
    const auto whole =
        model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts, lanes, false,
                                     plans.hyperStreamElement());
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
    // Given back where the plan with it holds less than the first context that shards.
    require(without.holdShardedSelection(0, 131'057) == (bytes != 0) && !without.shardedSelection &&
                without.sharedDecodePlannedAllocatedBytes == decode &&
                without.contextCapTokens == (bytes ? 131'072 : any) && !without.holdShardedSelection(0, 131'072) &&
                !without.shardedSelection,
            "arenas kept sharded selection's scratch where the plan with it cannot reach that selection");
    // As a relaunch of --max-context 160K whose budget shrank.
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
  require(model::qwenTargetGeometry(std::get<model::Qwen4ExpWeights>(flash.target), flash.draft.layout.targetLayerIds())
                  .attentionVariant(0).selectedBlocks == 512,
          "a QSA target's attention names no block budget");
  require(scratch(loadedModel<model::Qwen3_6MoeWeights>(), 4) == 0,
          "a target without QSA indexers reserved sharded selection's scratch");
}

// The window a YaRN model serves, not its native one, sizes everything that follows the context.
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

uint64_t decodeBytes(const model::RuntimeGeometry &geometry, model::DecodeTensor tensor) {
  return model::decodeTensorBytes(geometry, plansOf())[static_cast<uint32_t>(tensor)];
}

// A block-sparse target's index tables lie beside its page tables; a target without a block index has none.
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

// A runtime that reads spilled K/V runs prefill commands as groups, and its decode arena holds where a verify's listed
// blocks are.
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

// Without GDN layers the arenas leave out exactly the GDN tensors.
void checkArenasWithoutGdnLayers() {
  const auto sparse = loadedModel<model::Qwen3_6MoeWeights>();
  // Streamed experts make a prefill command a group, which a hybrid target's scratch cell serves.
  model::StreamedParts parts = model::StreamedParts::loaded(sparse);
  parts.experts = true;
  const auto hybrid = model::RuntimeGeometry::from(sparse, kv::Format::Int8, ops::GdnStateFormat::Float32, parts);
  auto attentionOnly = hybrid;
  attentionOnly.target.stateLayout = {};
  require(hybrid.prefillChunks > 1 && attentionOnly.target.stateLayout.valid() &&
              !attentionOnly.target.stateLayout.cellBytes(),
          "the arenas' geometries are not a prefill group's with and without GDN layers");
  const ops::ExecutionPlans plans = plansOf();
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

// A dense target's command is two chunks of half the rows, the steps its Neural Engine split pipelines
// (AneFfn::firstStepRows).
void checkDenseHalves() {
  const auto dense = model::RuntimeGeometry::from(loadedModel<model::Qwen3_8Weights>(), kv::Format::Int8,
                                                  ops::GdnStateFormat::Float32);
  const auto moe = model::RuntimeGeometry::from(loadedModel<model::Qwen3_6MoeWeights>(), kv::Format::Int8,
                                                ops::GdnStateFormat::Float32);
  require(dense.prefillChunks == 2 && model::commandLimits(dense, 0).commandRows == model::kPrefillRows &&
              moe.prefillChunks == 1 && model::commandLimits(moe, 0).commandRows == model::kPrefillRows,
          "a dense target's commands are not two chunks of half the rows, or a MoE target's not one");
  const ops::ExecutionPlans plans = plansOf();
  auto single = dense;
  single.prefillChunks = 1;
  const auto halves = model::targetTensorBytes(dense.target, model::prefillTargetRows(dense, plans)),
             whole = model::targetTensorBytes(single.target, model::prefillTargetRows(single, plans));
  for (uint32_t index = 0; index < halves.size(); ++index)
    require(halves[index] >= whole[index] && halves[index] - whole[index] < 2 * kHostPageBytes,
            "a dense target's tensor " + std::to_string(index) + " holds more than a chunk of its command's rows");
  const auto prefill = model::prefillTensorBytes(dense, plans);
  const model::GdnStateLayout &state = dense.target.stateLayout;
  require(prefill[static_cast<uint32_t>(model::PrefillTensor::GroupCell)] ==
              state.convolutionBytes() + alignUp(state.auxiliaryBytes),
          "a dense target's group cell does not hold every convolution state");
}

// An empty projection would drop its workspace from the bound silently.
void checkUnsizedProjection() {
  auto broken = loadedModel<model::Qwen3_8Weights>();
  std::get<model::Qwen3_8Weights>(broken.target).layers.back().ffn.down = ops::Projection();
  rejects([&] {
    static_cast<void>(model::RuntimeGeometry::from(broken, kv::Format::Int8, ops::GdnStateFormat::Float32));
  }, "invalid model runtime geometry", "a target projection without sizes reached arena sizing");
}

// Arena sizing refuses a draft that reads past the last layer or one twice.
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

// The GDN value rows are sized with attentionWidth, so a layout whose value heads span another width is refused.
void checkGdnWidths() {
  const auto sparse = loadedModel<model::Qwen3_6MoeWeights>();
  const auto sizeArenas = [&](const model::Qwen3_6MoeLayout &layout) {
    auto candidate = sparse;
    std::get<model::Qwen3_6MoeWeights>(candidate.target).layout = layout;
    static_cast<void>(model::RuntimeGeometry::from(candidate, kv::Format::Int8, ops::GdnStateFormat::Float32));
  };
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
  // A layer's decode tape is sized as the GDN decode reads it, and is none without GDN layers.
  model::forEachFamily([](const auto &family) {
    model::requireQwenLayout(family);
    const model::GdnStateLayout state = family.gdnStateLayout();
    require(family.gdnLayerCount() ? state.tapeLayerBytes() == ops::gdnTapeLayerBytes(test::gdnShape(family))
                                   : !state.tapeBytes(),
            "a family's state layout does not size its decode tape as the GDN decode reads it");
  });
  auto strayGdn = model::FlintLayout{};
  strayGdn.gdnKeyHeads = 16;
  rejects([&] { model::requireQwenLayout(strayGdn); }, "Qwen target layout is inconsistent",
          "a layout without GDN layers was accepted with a GDN dimension");
  // The dense layout is checked like the sparse one.
  const model::Qwen3_8Layout dense;
  model::requireQwenLayout(dense);
  auto convolutionMismatch = dense;
  convolutionMismatch.convolutionDimension += dense.gdnHeadDimension;
  rejects([&] { model::requireQwenLayout(convolutionMismatch); }, "Qwen target layout is inconsistent",
          "an inconsistent dense layout was accepted");
}

// Muse Glimmer: 52 attention layers, three of every four sliding, each with a dense FFN that ends in a post norm.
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
  // Its draft has a finish of its own; every other family's drafts take their head's.
  const auto finishes = [](const model::QwenTargetDimensions &target, float softcap, float draftSoftcap) {
    const ops::LogitFinishValues head = target.logitFinish(), draft = target.draftLogitFinish();
    return head.softcap == softcap && draft.softcap == draftSoftcap && head.tokens == target.tokens() &&
           draft.tokens == target.tokens();
  };
  require(finishes(geometry, 20.0F, 0.0F) && finishes(model::Qwen3_8Layout{}, 0.0F, 0.0F) &&
              finishes(model::Inkling2LoopLayout{}, 30.0F, 30.0F),
          "a family's drafts take another finish than theirs");
}

// Muse Glimmer prefills in chunks of 1,024 rows (MuseGlimmerLayout::
// prefillRows), each of two halves, which the Neural Engine's split pipelines:
// a command holds one, its buffers and its table's stage take
// its rows, the memory plan charges them, and its cache keeps eight states. A
// family without rows of its own keeps kPrefillRows. Prints the prompt
// arena's tensors at both.
void checkMusePrefillChunk() {
  model::LoadedModel loaded = loadedModel<model::MuseGlimmerWeights>();
  DeviceCapabilities device;
  device.appleGpuFamily = 9;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::Off);
  const auto geometry = [&] {
    return model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  };
  auto &family = std::get<model::MuseGlimmerLayout>(loaded.descriptor.target);
  const model::RuntimeGeometry small = geometry();
  family.prefillRows = model::kPrefillRows;
  const model::RuntimeGeometry large = geometry();
  family.prefillRows = model::MuseGlimmerLayout{}.prefillRows;
  require(small.prefillChunks == 2 && small.prefillChunkRows() == 512 && small.commandChunkRows() == 1024 &&
              model::commandLimits(small, 0).commandRows == 1024 &&
              large.prefillChunks == 2 && large.commandChunkRows() == model::kPrefillRows &&
              model::commandLimits(large, 0).commandRows == model::kPrefillRows,
          "Muse Glimmer's commands do not hold 1,024 rows");
  require(model::familyPrefillRows(model::Qwen3_8Layout{}) == model::kPrefillRows &&
              model::streamedTableRows(family).stageRows == 2048,
          "a family's chunk rows or table stage are not its own");
  // The split's own chunks: 2,048 rows in two halves, in an arena of the same tensors as chunks of that size have, as
  // pieces that lie apart. Its workspace's transient part lies in the usual arena's workspace.
  const std::optional<model::RuntimeGeometry> split = small.splitGeometry();
  require(split && split->prefillChunks == 2 && split->prefillChunkRows() == 1024 &&
              split->commandChunkRows() == ops::AneFfn::kMaximumRows && !split->splitGeometry() &&
              model::commandLimits(*split, 256).commandRows == 2048 && !large.splitGeometry() &&
              !model::RuntimeGeometry::from(loadedModel<model::Qwen3_8Weights>(), kv::Format::Int8,
                                            ops::GdnStateFormat::Float32).splitGeometry(),
          "the split's own chunks are not 2,048 rows, or a family has them that prefills in as many");
  {
    const model::PrefillArenaLayout own = model::prefillArenaLayout(*split, plans),
                                    whole = model::prefillArenaLayout(large, plans);
    const std::vector<uint64_t> pieces = own.pieces();
    require(own.bytes == whole.bytes && own.sizes == whole.sizes &&
                std::accumulate(pieces.begin(), pieces.end(), uint64_t{0}) == own.bytes &&
                std::ranges::all_of(pieces, [](uint64_t bytes) { return bytes && bytes % kHostPageBytes == 0; }),
            "the pieces of the split's arena are not the whole arena's pages");
    require(pieces[0] == own.workspaceBytes - own.target.carriedBytes && pieces[1] == own.target.carriedBytes &&
                pieces[0] <= model::prefillArenaLayout(small, plans).workspaceBytes,
            "the usual arena's workspace does not hold the transient part of the split's");
  }
  // Commands of more steps: each a chunk of 1,024 rows, in an arena of no memory of its own but what the draft lends.
  // Every carried tensor's copies and every other of the prompt's own have a place, apart from one another and from what
  // the usual arena keeps between commands: its context tables, and the constants of both.
  for (const uint32_t steps : {3u, 4u, 6u, 8u}) {
    family.splitPrefillSteps = steps;
    const model::RuntimeGeometry usual = geometry();
    const std::optional<model::RuntimeGeometry> longer = usual.splitGeometry();
    const std::string of = " of commands of " + std::to_string(steps) + " steps";
    require(longer && longer->sharesRows && longer->prefillChunks == steps && longer->commandChunkRows() == 1024 &&
                model::commandLimits(*longer, 256).commandRows == steps * 1024 &&
                model::commandLimits(*longer, 256).attentionPairs > model::commandLimits(usual, 256).attentionPairs &&
                model::commandLimits(usual, 256).commandRows == 1024 && !usual.sharesRows && !split->sharesRows,
            "the geometry" + of + " is another");
    const model::PrefillArenaLayout from = model::prefillArenaLayout(usual, plans),
                                    whole = model::prefillArenaLayout(*longer, plans);
    const model::SplitArenaPlan plan = model::splitArenaPlan(usual, *longer, plans);
    // The scratch holds what the GPU's part of a gate and an up needs, whatever its units and the step's rows.
    for (const uint32_t gpu : {9u, 10u, 11u}) {
      DeviceCapabilities other = device;
      other.appleGpuFamily = gpu;
      const ops::ExecutionPlans its(other, ops::Int8Activations::Off);
      const auto scratch = model::prefillArenaLayout(*longer, its).sizes;
      for (ops::ProjectionShape part : longer->target.gateUpProjections)
        for (uint32_t channels = 512; channels < part.outputSize; channels += 512)
          for (const uint32_t rows : {64u, 128u, 256u, 512u, 1024u}) {
            const auto needed = its.linear().scratchSize({channels, part.inputSize}, rows);
            require(scratch[uint32_t(model::PrefillTensor::LinearPartials)] >= needed.partials &&
                        scratch[uint32_t(model::PrefillTensor::LinearCounters)] >= needed.counters &&
                        scratch[uint32_t(model::PrefillTensor::LinearTable)] >= needed.input &&
                        scratch[uint32_t(model::PrefillTensor::LinearSums)] >= needed.sums,
                    "the scratch" + of + " does not hold " + std::to_string(channels) + " channels over " +
                        std::to_string(rows) + " rows on family " + std::to_string(gpu));
          }
    }
    require(plan.transientOffset == from.target.carriedBytes &&
                plan.transientBytes == whole.workspaceBytes - whole.target.carriedBytes &&
                plan.transientOffset + plan.transientBytes <= from.workspaceBytes,
            "the usual arena's workspace does not hold the transient part" + of);
    // What a usual command finds in its arena, and where the split's transient part lies.
    std::vector<std::pair<uint64_t, uint64_t>> taken{{plan.transientOffset, from.workspaceBytes - plan.transientOffset}};
    const auto constant = [](model::PrefillTensor tensor) {
      return tensor == model::PrefillTensor::TargetInverseFrequencies ||
             tensor == model::PrefillTensor::DraftInverseFrequencies || tensor == model::PrefillTensor::LinearCounters;
    };
    for (uint32_t index = 0; index < from.sizes.size(); ++index)
      if (from.sizes[index] && (constant(static_cast<model::PrefillTensor>(index)) ||
                                model::prefillContextTensor(static_cast<model::PrefillTensor>(index))))
        taken.push_back({from.offsets[index], from.sizes[index]});
    uint64_t pieces = 0, lent = 0;
    for (const model::SplitArenaPlan::Piece &piece : plan.pieces) {
      pieces += piece.bytes;
      require(piece.bytes && piece.bytes % kHostPageBytes == 0, "a piece" + of + " is not of whole pages");
      if (!piece.usualOffset) {
        lent += piece.bytes;
        continue;
      }
      require(piece.target || !constant(piece.prefill), "a constant" + of + " lies where usual commands write");
      require(*piece.usualOffset + piece.bytes <= from.bytes, "a piece" + of + " ends past the usual arena");
      for (const auto &[at, bytes] : taken)
        require(*piece.usualOffset >= at + bytes || at >= *piece.usualOffset + piece.bytes,
                "a piece" + of + " lies over another, or over what the usual arena keeps");
      taken.push_back({*piece.usualOffset, piece.bytes});
    }
    const std::vector<uint64_t> each = plan.lentBytes();
    uint64_t own = whole.target.carriedBytes;
    for (uint32_t index = 0; index < whole.sizes.size(); ++index)
      if (whole.sizes[index] && !model::prefillContextTensor(static_cast<model::PrefillTensor>(index)))
        own += (whole.sizes[index] + kHostPageBytes - 1) / kHostPageBytes * kHostPageBytes;
    require(pieces == own && std::accumulate(each.begin(), each.end(), uint64_t{0}) == lent,
            "the pieces" + of + " are not every tensor's copies");
    // Two copies of the normalized rows, one of the sublayers' outputs, and the captured rows of the draft's window, a page more and a whole tile of 32 past them.
    const auto copies = [&](model::TargetTensor tensor) {
      return std::ranges::count_if(plan.pieces, [&](const auto &piece) { return piece.target == tensor; });
    };
    require(copies(model::TargetTensor::Hidden0) == steps && copies(model::TargetTensor::Normalized) == 2 &&
                copies(model::TargetTensor::AttentionOutput) == 1 &&
                whole.sizes[static_cast<uint32_t>(model::PrefillTensor::Captured)] ==
                    uint64_t{2048 + 32 + 32} * usual.target.capturedHiddenSize() * 2,
            "the chunks" + of + " share other rows: " + std::to_string(copies(model::TargetTensor::Hidden0)) + " hidden, " +
                std::to_string(copies(model::TargetTensor::Normalized)) + " normalized, " +
                std::to_string(copies(model::TargetTensor::AttentionOutput)) + " outputs, captured " +
                std::to_string(whole.sizes[static_cast<uint32_t>(model::PrefillTensor::Captured)]) + " of " +
                std::to_string(uint64_t{2048 + 32 + 32} * usual.target.capturedHiddenSize() * 2) + " bytes");
    std::printf("commands of %u steps: arena %llu, lent %llu in %zu pieces, the usual arena's idle tensors hold %llu\n",
                steps, (unsigned long long)(own + plan.transientBytes), (unsigned long long)lent, each.size(),
                (unsigned long long)(pieces - lent));
  }
  family.splitPrefillSteps = model::MuseGlimmerLayout{}.splitPrefillSteps;
  rejects([&] { static_cast<void>(model::splitArenaPlan(small, *split, plans)); }, "shares no rows",
          "chunks that share no rows were placed apart");
  const auto prefill = model::prefillArenaLayout(small, plans), before = model::prefillArenaLayout(large, plans);
  const auto rows = [&](const model::RuntimeGeometry &at) {
    return model::targetTensorBytes(at.target, model::prefillTargetRows(at, plans));
  };
  const auto smallRows = rows(small), largeRows = rows(large);
  for (uint32_t index = 0; index < smallRows.size(); ++index)
    if (largeRows[index])
      std::printf("target tensor %u: %llu -> %llu\n", index, (unsigned long long)largeRows[index],
                  (unsigned long long)smallRows[index]);
  for (uint32_t index = 0; index < prefill.sizes.size(); ++index)
    if (before.sizes[index])
      std::printf("prefill tensor %u%s: %llu -> %llu\n", index,
                  model::prefillContextTensor(static_cast<model::PrefillTensor>(index)) ? " (context table)" : "",
                  (unsigned long long)before.sizes[index], (unsigned long long)prefill.sizes[index]);
  std::printf("target tensors: %llu -> %llu (carried %llu -> %llu)\nprefill arena: %llu -> %llu\n",
              (unsigned long long)before.target.bytes, (unsigned long long)prefill.target.bytes,
              (unsigned long long)before.target.carriedBytes, (unsigned long long)prefill.target.carriedBytes,
              (unsigned long long)before.bytes, (unsigned long long)prefill.bytes);
  // The context buffers hold a chunk's rows, a part of the draft's window.
  const auto size = [&](model::PrefillTensor tensor) { return prefill.sizes[static_cast<uint32_t>(tensor)]; };
  require(size(model::PrefillTensor::ContextHidden) == uint64_t{1024} * small.draft.hiddenSize * 2 &&
              size(model::PrefillTensor::DraftRopeCos) == uint64_t{1024} * small.draftRotaryPairs() * 4 &&
              size(model::PrefillTensor::Captured) == uint64_t{1024} * small.target.capturedHiddenSize() * 2,
          "a buffer of a prompt chunk does not hold 1,024 rows");
  const model::ModelMemoryPlan plan = model::plannedRuntimeMemory(loaded.descriptor, small.target, plans,
                                                                 kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                                 model::StreamedParts::loaded(loaded), 1, true);
  const uint64_t oneLane = model::plannedPrefillBytes(
      model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                   model::StreamedParts::loaded(loaded), 1),
      plans);
  require(plan.sharedPrefillPlannedAllocatedBytes == oneLane && oneLane < before.bytes * 3 / 5,
          "the memory plan does not report the smaller prompt arena: " +
              std::to_string(plan.sharedPrefillPlannedAllocatedBytes) + " of " + std::to_string(oneLane));
}

// A draft's vocabulary subset must be whole tiles of the head's rows, or its logits width would wrap.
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

// A narrower subset costs no decode memory, as its view is planned as the subset's (Projection::plannedAs).
template <class Weights>
void checkNarrowDraftArenas(const char *name, const decltype(Weights::layout) &layout,
                            const model::DFlashDraftLayout &draft) {
  auto without = layout;
  without.narrowDraftVocabulary = {};
  const model::LoadedModel narrow = loadedModel<Weights>(layout, draft), wide = loadedModel<Weights>(without, draft);
  for (uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores = 1; cores <= 80; ++cores) {
      const ops::ExecutionPlans plans = plansOf(family, cores);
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

// Transient phases (GDN, attention, dense FFN, MoE FFN) overlay each other past the carried tensors, and nothing within
// a phase overlaps.
void checkTargetArenaTransientAliasing(const char *name, const model::LoadedModel &loaded) {
  const ops::ExecutionPlans plans = plansOf();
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
    // A group's experts join in pairs of chunks; a command of one chunk has none to join.
    for (const bool groups : {true, false}) {
      streamed.experts = groups;
      const auto joined = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, streamed,
                                                       4, true, ops::FloatOutput::Float32, true);
      const uint32_t chunks = groups ? model::kPrefillGroupChunks : 1;
      require(joined.prefillChunks == chunks && joined.target.joinsExperts() == groups &&
                  model::commandLimits(joined, 0).commandRows == chunks * model::kPrefillRows,
              std::string(name) + ": joined experts change a command's chunks, or join outside a group");
      checkContext(joined);
      checkShape(joined, model::prefillTargetRows(joined, plans), "joined");
    }
  }
}

} // namespace

// A short chunk after a long cached prefix shares its parts' pages out over more splits.
void checkPrefillAttentionHistory() {
  const auto geometry = model::RuntimeGeometry::from(loadedModel<model::Qwen3_6MoeWeights>(), kv::Format::Int8,
                                                     ops::GdnStateFormat::Float32);
  const ops::ExecutionPlans plans = plansOf();
  const uint32_t heads = geometry.target.attentionQueryHeads;
  const kv::Layout &layout = geometry.target.kvLayout;
  const auto splitsAfter = [&](uint32_t history) {
    const std::array chunk{ops::PagedAttention::chunkParams(history, 24, (history + 24 + 31) / 32)};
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
    checkMusePrefillChunk();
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
    checkArenasHoldTheirLanes("Qwen3.8-27B", loadedModel<model::Qwen3_8Weights>(), {137'297'920, 120'406'016},
                              {464'764'928, 490'356'736, 490'356'736});
    checkArenasHoldTheirLanes("Qwen3.6-35B-A3B", loadedModel<model::Qwen3_6MoeWeights>(), {108'920'832, 101'777'408},
                              {299'270'144, 240'599'040, 240'599'040});
    checkArenasHoldTheirLanes("Qwen3.6-35B-A3B of oQh experts", trellisExperts(), {108'888'064, 101'744'640},
                              {320'536'576, 312'983'552, 312'983'552});
    // PLE and the mixer share their row buffers with the block scores.
    checkArenasHoldTheirLanes("Qwen3.8-Flash-Next", loadedModel<model::Qwen4ExpWeights>(),
                              {136'249'344, 127'664'128}, {464'683'008, 398'671'872, 398'671'872});
    checkArenasHoldTheirLanes("Inkling-2-Mini", loadedModel<model::Inkling2LoopWeights>(),
                              {147'800'064, 143'425'536}, {460'718'080, 380'895'232, 380'895'232});
    checkArenasHoldTheirLanes("Muse-Glimmer-1.5-30B", loadedModel<model::MuseGlimmerWeights>(),
                              {123'863'040, 104'251'392}, {268'566'528, 273'104'896, 273'104'896});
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
