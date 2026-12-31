#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestLanes.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/GDN.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/LaneRows.hpp"
#include "ops/Linear.hpp"
#include "ops/Lora.hpp"
#include "ops/Normalization.hpp"
#include "ops/PagedAttention.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace splash;
using namespace splash::ops;

using splash::test::rejects;
using splash::test::require;
using splash::test::requireExtent;

// Each streams 13.5 GB/s a core exactly, so that twice the cores stream twice the bytes.
DeviceCapabilities simulatedDevice(uint32_t family, uint32_t cores) {
  DeviceCapabilities device;
  device.appleGpuFamily = family;
  device.gpuCoreCount = cores;
  device.memoryBytesPerSecond = uint64_t{13'500'000'000} * device.plannedGpuCores();
  return device;
}
Linear gpu(uint32_t family, uint32_t cores, StepKind step = StepKind::Prefill) {
  return Linear(simulatedDevice(family, cores), Int8Activations::On, step);
}

[[noreturn]] void broke(const char *rule, uint32_t family, uint32_t cores, LinearWorkload w) {
  throw std::runtime_error(std::string(rule) + ": family " + std::to_string(family) + ", " +
                           std::to_string(cores) + " cores, N " + std::to_string(w.matrix.outputSize) +
                           ", K " + std::to_string(w.matrix.inputSize) + ", " + std::to_string(w.rows) +
                           " rows, epilogue " + std::to_string(unsigned(w.epilogue)));
}

bool sameScratch(LinearScratchSize a, LinearScratchSize b) {
  return a.input == b.input && a.sums == b.sums && a.partials == b.partials && a.counters == b.counters;
}

// Equal segments that tile its columns, one per format; planning reads only their geometry and formats.
Projection blockProjection(uint32_t n, uint32_t k, std::span<const uint32_t> formats) {
  BlockWeights weights;
  const uint32_t width = n / uint32_t(formats.size());
  for (const uint32_t format : formats) {
    QuantizedSegment s = QuantizedSegment::planes(format, width, k, {}, {}, {});
    s.columnOffset = uint32_t(weights.segments.size()) * width;
    weights.segments.push_back(s);
  }
  return Projection(n, k, std::move(weights));
}
Projection blockProjection(uint32_t n, uint32_t k, uint32_t segments, uint32_t format = GGUF_FMT_Q4K) {
  return blockProjection(n, k, std::vector<uint32_t>(segments, format));
}

// A plan into fp32 rows keeps the configuration, table and scratch of its bf16 plan, and only plain plans take one.
void floatOutputPlans() {
  const auto fp32 = [](Projection p) {
    p.destination = FloatOutput::Float32;
    return p;
  };
  for (const uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores = 0; cores <= 128; ++cores) {
      const Linear linear = gpu(family, cores);
      for (const uint32_t n : {256U, 5120U, 16640U, 248320U})
        for (const uint32_t k : {2048U, 5120U}) {
          const Projection p = blockProjection(n, k, 1);
          for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
            const LinearWorkload w{{n, k}, lanes * 8, LinearEpilogue::None};
            const LinearPlan bf16 = linear.plan(w, p), head = linear.plan(w, fp32(p));
            if (head.configuration() != bf16.configuration() || head.destination() != FloatOutput::Float32 ||
                head.input() != bf16.input() || head.storageRows() != bf16.storageRows() ||
                !sameScratch(head.scratchSize(), bf16.scratchSize()))
              broke("an fp32 plan differs from its bf16 plan", family, cores, w);
          }
        }
    }
  const Linear linear = gpu(10, 20);
  const Projection p = blockProjection(5120, 2048, 1);
  const LinearWorkload chunk{{5120, 2048}, 2048, LinearEpilogue::None};
  const LinearPlan chunkHead = linear.plan(chunk, fp32(p));
  if (chunkHead.configuration() != linear.plan(chunk, p).configuration() ||
      chunkHead.destination() != FloatOutput::Float32)
    broke("a chunk's fp32 plan differs from its bf16 plan", 10, 20, chunk);
  const std::initializer_list<LinearWorkload> others{
      {{5120, 2048}, 8, LinearEpilogue::Residual},      {{5120, 2048}, 8, LinearEpilogue::GateUp},
      {{5120, 2048}, 8, LinearEpilogue::UpWithGate},    {{5120, 2048}, 2048, LinearEpilogue::Residual},
      {{5120, 2048}, 2048, LinearEpilogue::UpWithGate}};
  for (const LinearWorkload &w : others) {
    (void)linear.plan(w, p);
    rejects([&] { (void)linear.plan(w, fp32(p)); }, "an fp32 destination takes a plain projection",
            "an fp32 plan of other than a plain projection was accepted");
  }
}

// Apple9's kernels of the matrix tile write outside their bounds.
void matrixTileFamilies() {
  uint32_t planned = 0, plans = 0;
  for (const uint32_t family : {9U, 10U, 11U})
    for (const uint32_t cores : {0U, 8U, 10U, 12U, 16U, 20U, 32U, 40U, 60U, 64U, 80U, 128U})
      for (const StepKind step : {StepKind::Prefill, StepKind::Decode}) {
        const Linear linear = gpu(family, cores, step);
        const bool quads = linear.calibration().matmulLanes == MatmulLanes::Quads;
        if (family == 9 && quads) broke("Apple9's calibration plans the matrix tile", family, cores, {});
        for (const auto &[n, k] : {std::pair{256U, 2048U}, {512U, 2048U}, {5120U, 2048U}, {5120U, 17408U}, {16640U, 5120U}}) {
          const Projection p = blockProjection(n, k, 1);
          for (uint32_t rows = 1; rows <= 2 * kMaximumStagedRows; ++rows)
            for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp,
                                        LinearEpilogue::UpWithGate}) {
              const LinearWorkload w{{n, k}, rows, epilogue};
              // A workload the planner takes: it refuses some of these rows and epilogues for every family.
              LinearTile tile;
              try {
                tile = linear.plan(w, p).configuration().tile;
              } catch (const std::invalid_argument &) {
                continue;
              }
              ++plans;
              if (tile != LinearTile::GgufMatrix) continue;
              if (!quads) broke("a family whose calibration plans no matrix tile planned one", family, cores, w);
              ++planned;
            }
        }
      }
  require(planned > 0 && plans > 100'000, "the sweep checks nothing: " + std::to_string(planned) +
                                               " matrix plans of " + std::to_string(plans));
}

// The register tile to 32 rows, the staged tile to 192, then the prefill tile, several tensors like one. Unsplit, the
// prefill tile takes 145 to 160 rows and those from 169 where its whole groups fill the cores.
void apple9StagesPastTheRegisterTile() {
  struct Step final {
    uint32_t rows, height, groups;   // of every count of rows from the step before's to `rows`
  };
  static constexpr Step kSteps[] = {{40, 40, 1},  {48, 48, 1},  {56, 56, 1},  {64, 64, 1},  {72, 24, 3},
                                    {80, 40, 2},  {96, 48, 2},  {112, 56, 2}, {120, 40, 3}, {128, 64, 2},
                                    {144, 48, 3}, {160, 40, 4}, {168, 56, 3}, {192, 48, 4}};
  static_assert(std::end(kSteps)[-1].rows == kMaximumStagedRows, "the steps end at the staged tile's most rows");
  const Projection down = blockProjection(5120, 17408, 1),
                   fused = blockProjection(12288, 2048, std::array<uint32_t, 3>{GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q80});
  for (const uint32_t cores : {1U, 10U, 11U, 14U, 40U, 60U, 80U})
    for (const StepKind step : {StepKind::Decode, StepKind::Prefill}) {
      const Linear linear = gpu(9, cores, step);
      uint32_t rows = kMaximumRegisterRows;
      const LinearWorkload registers{{5120, 17408}, rows, LinearEpilogue::Residual};
      if (linear.plan(registers, down).configuration().tile != LinearTile::GgufRegister)
        broke("Apple9 register tile", 9, cores, registers);
      for (const Step &last : kSteps)
        while (rows < last.rows) {
          const LinearPlan plan = linear.plan({{5120, 17408}, ++rows, LinearEpilogue::Residual}, down),
                           several = linear.plan({{12288, 2048}, rows}, fused);
          const auto holds = [&](const LinearPlan &p) {
            const LinearConfig c = p.configuration();
            return p.storageRows() == last.height * last.groups &&
                   (c.tile == LinearTile::GgufStaged ? p.rowGroups() == last.groups
                                                     : c.tile == LinearTile::GgufPrefill && unsplitLeavesRowGroups(rows));
          };
          if (!holds(plan) || !holds(several))
            broke("Apple9 staged rows", 9, cores, plan.workload());
        }
      const LinearPlan past = linear.plan({{5120, 17408}, rows + 1, LinearEpilogue::Residual}, down);
      if (past.configuration().tile != LinearTile::GgufPrefill) broke("Apple9 prefill tile", 9, cores, past.workload());
    }
}

// Apple9's staged row groups whatever the grid and format; a prefill chunk's plans are a decode step's of its rows.
void decodeStepsRunRowGroups() {
  const Projection down = blockProjection(5120, 17408, 1), gdn = blockProjection(16640, 5120, 1),
                   mixDown = blockProjection(320, 10240, 1), mixUp = blockProjection(10240, 320, 1),
                   five = blockProjection(5120, 17408, 1, GGUF_FMT_Q5K),
                   grid = blockProjection(5120, 17408, 1, GGUF_FMT_IQ2XXS);
  for (const uint32_t cores : {10U, 60U, 80U})
    for (const Projection *p : {&down, &gdn, &mixDown, &mixUp, &five, &grid})
      for (const uint32_t rows : {65U, 80U, 81U, 96U, 97U, 112U, 113U, 128U, 129U, 144U, 145U, 160U, 161U, 192U, 193U,
                                  448U, 449U}) {
        const LinearWorkload w{{p->outputSize, p->inputSize}, rows, LinearEpilogue::Residual};
        const LinearPlan step = gpu(9, cores, StepKind::Decode).plan(w, *p), chunk = gpu(9, cores).plan(w, *p);
        const bool groups = rows <= kMaximumStagedRows &&
                            (step.configuration().splits > 1 || !unsplitLeavesRowGroups(rows));
        if (step.configuration().tile != (groups ? LinearTile::GgufStaged : LinearTile::GgufPrefill) ||
            (groups && step.storageRows() != stagedTileRows(rows)) ||
            chunk.configuration() != step.configuration() || chunk.storageRows() != step.storageRows())
          broke("decode step row groups", 9, cores, w);
      }
  // The mix runs on its plain plan's tile where that takes it; past 64 rows Apple9's step takes the prefill tile.
  for (const auto [family, cores] :
       {std::pair{9U, 10U}, {9U, 60U}, {9U, 80U}, {10U, 16U}, {10U, 32U}, {10U, 64U}, {10U, 80U}, {11U, 12U}})
    for (uint32_t rows = 1; rows <= SPLASH_MAXIMUM_STEP_ROWS; ++rows) {
      const Linear step = gpu(family, cores, StepKind::Decode);
      const LinearConfig plain = step.plan(mixUp, rows).configuration();
      const std::optional<LinearPlan> mix = step.hyperMixPlan(mixUp, rows);
      const bool staged = plain.tile == LinearTile::GgufStaged || plain.tile == LinearTile::GgufRegister,
                 replaced = staged && rows > kMaximumDecodeTileRows;
      if (mix.has_value() != (!staged || replaced) ||
          (mix && (mix->workload().epilogue != LinearEpilogue::HyperMix ||
                   mix->configuration() != (replaced ? LinearConfig{.tile = LinearTile::GgufPrefill} : plain))))
        broke("hyper-connection mix", family, cores, {{mixUp.outputSize, mixUp.inputSize}, rows, LinearEpilogue::HyperMix});
    }
  static_assert(int8StorageRows(8) == 16 && int8StorageRows(33) == 48 && int8StorageRows(65) == 96 &&
                    int8StorageRows(97) == 128,
                "the int8 tiles store whole 16 rows up to 64, then whole 32");
  // No plan of 49 rows or more holds three or four accumulators a simdgroup, or computes a whole fragment of padding.
  static_assert(matrixStorageRows(65) == 80 && matrixStorageRows(80) == 80 && matrixStorageRows(81) == 96 &&
                    matrixStorageRows(97) == 112 && matrixStorageRows(128) == 128,
                "a matrix plan stores the 16-row fragments its rows fill");
  for (uint32_t rows = 1; rows <= kMaximumStagedRows; ++rows) {
    const MatrixRowGroups groups = matrixRowGroups(rows);
    require(groups.rows == (rows <= GGUF_FRAGMENT_ROWS ? GGUF_FRAGMENT_ROWS : 2 * GGUF_FRAGMENT_ROWS) &&
                groups.groups == (rows + groups.rows - 1) / groups.rows,
            "a matrix plan of " + std::to_string(rows) + " rows runs other than one 16-row group or groups of 32");
  }
}

// A bf16 plan's grid and weights pick the tile (prefillTakes), a chunk's and a step's alike.
void matrixAndPrefillLaw() {
  struct Case final {
    uint32_t family, cores, n, k, format, first, last;   // the rows past 32 on the matrix tile; none, 0 and 0
  };
  constexpr uint32_t kBudget = SPLASH_PREFILL_TOKEN_BUDGET;
  for (const Case &c : std::initializer_list<Case>{
           // The 27B's gate/up, whose row group fills every GPU's cores.
           {10, 16, 17408, 5120, GGUF_FMT_Q4K, 0, 0},     {11, 12, 17408, 5120, GGUF_FMT_Q4K, 0, 0},
           {10, 32, 17408, 5120, GGUF_FMT_Q4K, 49, 128},  {10, 40, 17408, 5120, GGUF_FMT_Q4K, 49, 192},
           // From 32 cores also the plans whose time is the memory's, up to 80 rows a byte of weight.
           {10, 32, 17408, 5120, GGUF_FMT_Q5K, 33, 64},   {10, 32, 17408, 5120, GGUF_FMT_Q6K, 33, 64},
           {10, 32, 17408, 5120, GGUF_FMT_Q80, 33, 64},   {10, 32, 17408, 5120, GGUF_FMT_BF16, 33, 128},
           {10, 16, 17408, 5120, GGUF_FMT_Q80, 0, 0},     {11, 12, 17408, 5120, GGUF_FMT_BF16, 0, 0},
           // Its down projection, whose 80 column tiles fill 12 cores, not 16, and 32 in three row groups.
           {11, 12, 5120, 17408, GGUF_FMT_Q4K, 49, 192},  {11, 12, 5120, 17408, GGUF_FMT_Q5K, 49, 64},
           {10, 16, 5120, 17408, GGUF_FMT_Q4K, 33, 192},  {10, 16, 5120, 17408, GGUF_FMT_Q5K, 33, 64},
           {10, 32, 5120, 17408, GGUF_FMT_Q5K, 33, 96},   {10, 32, 5120, 17408, GGUF_FMT_Q4K, 33, 512},
           // The 35B's output projection and a hyper-connection mix's down projection, down to ten 32-column tiles.
           {10, 16, 2048, 4096, GGUF_FMT_Q5K, 33, 96},    {10, 32, 2048, 4096, GGUF_FMT_Q5K, 33, 192},
           {11, 12, 2048, 4096, GGUF_FMT_Q4K, 33, 448},   {11, 12, 320, 10240, GGUF_FMT_Q5K, 33, 640},
           {10, 32, 320, 10240, GGUF_FMT_Q5K, 33, 1792},  {10, 40, 320, 10240, GGUF_FMT_Q5K, 33, kBudget},
           // Of fewer inputs six threadgroups a core decide: the 35B's GDN input, and a hyper-connection mix's.
           {10, 32, 8192, 256, GGUF_FMT_Q4K, 33, 48},     {10, 32, 5120, 2048, GGUF_FMT_Q4K, 33, 96},
           {10, 32, 12288, 2048, GGUF_FMT_Q80, 0, 0},     {10, 40, 12288, 2048, GGUF_FMT_Q80, 33, 48},
           {10, 32, 8192, 256, GGUF_FMT_BF16, 33, 48}}) {
    const Projection p = blockProjection(c.n, c.k, 1, c.format);
    const Linear bf16Chunk(simulatedDevice(c.family, c.cores), Int8Activations::Off, StepKind::Prefill),
        step = gpu(c.family, c.cores, StepKind::Decode);
    for (uint32_t rows = GGUF_COLUMN_ROWS + 1; rows <= kBudget; rows += rows < 160 ? 1 : 16)
      for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp, LinearEpilogue::UpWithGate}) {
        if (epilogue == LinearEpilogue::GateUp && rows > kMaximumDecodeTileRows) continue;
        const LinearWorkload w{{c.n, c.k}, rows, epilogue};
        const Projection *gate = epilogue == LinearEpilogue::GateUp ? &p : nullptr;
        const LinearConfig config = bf16Chunk.plan(w, p, gate).configuration();
        const bool matrix = rows <= kMatrixGroupRows || (rows >= c.first && rows <= c.last);
        if (config.tile != (matrix ? LinearTile::GgufMatrix : LinearTile::GgufPrefill))
          broke("a chunk's plan runs the tile of the other side of the law's rows", c.family, c.cores, w);
        if (rows <= SPLASH_MAXIMUM_STEP_ROWS && step.plan(w, p, gate).configuration() != config)
          broke("a decode step's plan is not the prompt chunk's", c.family, c.cores, w);
        const uint32_t groups = matrixRowGroups(rows).groups, threadgroups = c.n / GGUF_COLUMN_COLUMNS * groups;
        const auto fills = [&](uint32_t splits) { return 2 * threadgroups * splits >= 3 * c.cores; };
        const bool bounded = config.splits == 8 || c.k / (2 * config.splits) < 512;
        if (!matrix ? config.splits != 1
                    : groups > 1 && ((!fills(config.splits) && !bounded) || (config.splits > 1 && fills(config.splits / 2))))
          broke("a plan of several row groups splits other than the fewest that fill the cores", c.family, c.cores, w);
      }
  }
  // A fused projection is light only where each of its formats is.
  const Projection several = blockProjection(12288, 5120, std::array<uint32_t, 3>{GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q6K});
  for (const auto &[family, cores, first, last] : {std::tuple{10U, 32U, 33U, 64U}, {10U, 16U, 49U, 64U}, {11U, 12U, 0U, 0U}})
    for (uint32_t rows = kMatrixGroupRows + 1; rows <= kBudget; rows += 16) {
      const LinearPlan plan = Linear(simulatedDevice(family, cores), Int8Activations::Off, StepKind::Prefill).plan(several, rows);
      if (plan.configuration().tile != (rows >= first && rows <= last ? LinearTile::GgufMatrix : LinearTile::GgufPrefill))
        broke("a projection of several formats runs the tile of the other side of the law's rows", family, cores, plan.workload());
    }
  // All row groups walk side by side up to half the cores' count, past it in blocks of four, and on Apple11 in blocks
  // of two where the last runs one fragment of 8192 inputs or more.
  const MatrixLaw apple10 = gpu(10, 32).calibration().projection.matrixSplits,
                  apple11 = gpu(11, 12).calibration().projection.matrixSplits;
  for (const auto &[law, rows, k, cores, walk] :
       {std::tuple{&apple10, 512U, 5120U, 32U, 0U}, {&apple10, 513U, 5120U, 32U, 4U}, {&apple10, 80U, 17408U, 32U, 0U},
        {&apple11, 192U, 5120U, 12U, 0U}, {&apple11, 193U, 17408U, 12U, 4U}, {&apple11, 80U, 8192U, 12U, 2U},
        {&apple11, 96U, 8192U, 12U, 0U}, {&apple11, 80U, 8128U, 12U, 0U}, {&apple11, 16U, 17408U, 2U, 0U}})
    require(matrixWalkGroups(*law, rows, k, cores) == walk,
            "a matrix plan of " + std::to_string(rows) + " rows walks its groups in other blocks");
}

// A plan of some of a chunk's rows takes the chunk's configuration at its own height, in no more scratch.
void chunkRowPlans() {
  const Projection q4k = blockProjection(5120, 17408, 1), af4 = blockProjection(5120, 17408, 1, GGUF_FMT_AF4G64);
  require(!Linear::plan({{5120, 17408}, 8}, {.tile = LinearTile::GgufMatrix}, q4k).scratchSize().rotated,
          "an ordinary projection's plan of a given tile rotates its input as an oQh one's");
  for (const uint32_t family : {9U, 10U, 11U})
    for (const uint32_t cores : {10U, 12U, 16U, 20U, 32U, 40U, 60U, 64U, 80U}) {
      const Linear linear = gpu(family, cores);
      for (const Projection *weights : {&q4k, &af4})
        for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
          for (const uint32_t chunk : {1U, 7U, 32U, 33U, 64U, 65U, 300U, 2048U})
            for (const uint32_t rows : {1U, 4U, chunk}) {
              if (rows > chunk) continue;
              const LinearPlan whole = linear.plan(*weights, chunk, epilogue),
                               part = linear.plan(*weights, rows, epilogue, nullptr, chunk);
              const LinearScratchSize own = part.scratchSize(), bound = whole.scratchSize();
              if (part.configuration() != whole.configuration() || part.workload().rows != rows ||
                  own.partials > bound.partials || own.counters > bound.counters || own.input > bound.input ||
                  own.sums > bound.sums)
                broke("a chunk's rows departed from its plan", family, cores, part.workload());
            }
      rejects([&] { (void)linear.plan(q4k, 9, LinearEpilogue::None, nullptr, 8); },
              "a plan of a chunk's rows takes rows of its chunk", "a plan of more rows than its chunk was accepted");
    }
}

// A LoRA update adds its rows t, and for a bf16 destination its sums, to a projection's shape and scratch.
void loraShapes() {
  const Linear linear = gpu(10, 20);
  for (const FloatOutput destination : {FloatOutput::BFloat16, FloatOutput::Float32}) {
    Projection p = blockProjection(248320, 2048, 1);
    p.destination = destination;
    const ProjectionShape plain = p.shape();
    if (plain.loraValues || plain.float32Output != (destination == FloatOutput::Float32))
      throw std::runtime_error("a projection without a LoRA update has a shape of one, or not its destination");
    for (const uint32_t rows : {1U, 16U, 512U}) {
      const LinearScratchSize size = linear.scratchSize(plain, rows);
      if (size.loraDown || size.loraRows) throw std::runtime_error("a projection without an update holds LoRA scratch");
    }
    p.lora.rank = 32;
    p.lora.slots = 1;
    const ProjectionShape updated = p.shape();
    if (updated.loraValues != 32 || updated.float32Output != (destination == FloatOutput::Float32))
      throw std::runtime_error("a LoRA update's shape does not hold its rows t and its destination");
    require(linear.plan(p, 2048).int8Input() == LinearInput::Plain, "a LoRA update reads bf16 rows beside the int8 ones");
    // Gate and up run in turn and reuse t, on a decode tile and on the prefill tile's whole row groups.
    for (const uint32_t rows : {16U, 4 * GGUF_PREFILL_GROUP_ROWS}) {
      const LinearScratchSize size = linear.scratchSize(updated, rows);
      const uint64_t sums = destination == FloatOutput::Float32 ? 0 : uint64_t{rows} * p.outputSize * sizeof(float);
      require(size.loraDown == lora::rowsBytes(rows, updated.loraValues) && size.loraRows == sums,
              "a LoRA update needs one set of rows t and only a bf16 destination needs scratch for its sums");
    }
  }
}

// The base plan keeps its tile and rows and writes plain fp32 sums, for the epilogue follows B t.
void loraSums() {
  const Projection one = blockProjection(2048, 2048, 1);
  for (const uint32_t family : {9U, 10U, 11U})
    for (const StepKind step : {StepKind::Decode, StepKind::Prefill}) {
      const Linear linear = gpu(family, 16, step);
      for (const uint32_t rows : {1U, 8U, 24U, 32U, 33U, 64U, 65U, 128U, 200U, 2048U}) {
        for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate}) {
          const LinearPlan plan = linear.plan(one, rows, epilogue), sums = plan.sums();
          if (sums.configuration() != plan.configuration() || sums.destination() != FloatOutput::Float32 ||
              sums.workload() != LinearWorkload{plan.workload().matrix, rows, LinearEpilogue::None})
            broke("a LoRA plan changed its tile or kept its epilogue for the sums", family, 16, plan.workload());
        }
      }
    }
}

// Tensors side by side plan as one tensor does, in the arena bound of their shape; unlike ones are refused.
void sideBySidePlans() {
  for (const uint32_t format : {GGUF_FMT_Q80, GGUF_FMT_Q4K, GGUF_FMT_IQ4XS, GGUF_FMT_AF4G64}) {
    const Projection tensor = blockProjection(1024, 2304, 1, format);
    const std::array<const Projection *, 3> three{&tensor, &tensor, &tensor};
    for (const size_t count : {size_t{2}, size_t{3}}) {
      const std::optional<Projection> side = Projection::sideBySide(std::span(three).first(count));
      require(side && side->outputSize == count * 1024 && side->planOutputs() == 1024 &&
                  side->shape().planOutputs == 1024 && side->blocks().segments.size() == count &&
                  side->blocks().segments.back().columnOffset == (count - 1) * 1024,
              "tensors of one shape and format stand side by side");
      for (const uint32_t family : {9U, 10U, 11U})
        for (const uint32_t cores : {10U, 12U, 16U, 20U, 32U, 40U, 60U, 64U, 80U})
          for (const StepKind step : {StepKind::Prefill, StepKind::Decode}) {
            const Linear linear(simulatedDevice(family, cores), Int8Activations::On, step);
            for (const uint32_t rows : {1U, 2U, 3U, 8U, 9U, 16U, 24U, 32U, 33U, 48U, 64U, 65U, 96U, 128U, 129U, 2048U}) {
              const LinearPlan own = linear.plan(tensor, rows), plan = linear.plan(*side, rows);
              const LinearScratchSize needed = plan.scratchSize(), bound = linear.scratchSize(side->shape(), rows);
              if (plan.configuration() != own.configuration() || plan.storageRows() != own.storageRows() ||
                  plan.workload().matrix.outputSize != side->outputSize || needed.input > bound.input ||
                  needed.sums > bound.sums || needed.partials > bound.partials || needed.counters > bound.counters ||
                  linear.storageRows(rows, side->shape()) != linear.storageRows(rows, tensor.shape()))
                broke("a projection side by side departed from its tensors' plan", family, cores, plan.workload());
            }
          }
    }
  }
  const Projection q80 = blockProjection(1024, 2304, 1, GGUF_FMT_Q80), q4k = blockProjection(1024, 2304, 1),
                   wide = blockProjection(2048, 2304, 1, GGUF_FMT_Q80), fused = blockProjection(2048, 2304, 2);
  for (const auto &[a, b] : {std::pair{&q80, &q4k}, std::pair{&q80, &wide}, std::pair{&fused, &fused}})
    require(!Projection::sideBySide(std::array<const Projection *, 2>{a, b}),
            "tensors of two formats, two shapes or several segments stood side by side");
  rejects([&] { (void)Projection::sideBySide(std::array<const Projection *, 1>{&q80}); },
          "projections side by side are two or three", "one tensor stood side by side");
  rejects([&] { (void)Projection::sideBySide(std::array<const Projection *, 4>{&q80, &q80, &q80, &q80}); },
          "projections side by side are two or three", "four tensors stood side by side");
}

// By family, format, shape and activations. A shape's arena bound holds the tile's codes and scales wherever a plan of
// it, or of its formats, may take the tile.
void prefillInt8Rule() {
  const Projection af4 = blockProjection(5120, 17408, 1, GGUF_FMT_AF4G64);
  const Projection af5 = blockProjection(12288, 5120, 3, GGUF_FMT_AF5G64);
  const Projection q80 = blockProjection(8192, 2048, 2, GGUF_FMT_Q80);
  const std::array<uint32_t, 3> mixedFormats{GGUF_FMT_AF4G64, GGUF_FMT_AF5G64, GGUF_FMT_Q6K};
  const Projection mixed = blockProjection(12288, 5120, mixedFormats);
  Projection apart = mixed;
  apart.int8BySegment = true;
  Projection exact = af4;
  exact.bf16Inputs = true;
  const std::array<uint32_t, 3> lookupFormats{GGUF_FMT_IQ3XXS, GGUF_FMT_Q80, GGUF_FMT_Q4K},
      halfFormats{GGUF_FMT_IQ3S, GGUF_FMT_Q80, GGUF_FMT_NVFP4};
  const Projection lookup = blockProjection(12288, 5120, lookupFormats),
                   half = blockProjection(12288, 5120, halfFormats),
                   mixUp = blockProjection(10240, 320, 1, GGUF_FMT_Q80),
                   mixDown = blockProjection(320, 10240, 1, GGUF_FMT_Q80),
                   ragged = blockProjection(12288, 5184, 1, GGUF_FMT_IQ4NL);
  const std::set<const Projection *> refused{&mixed, &mixUp, &mixDown, &ragged};
  for (const auto [family, cores] : {std::pair{9U, 10U}, {9U, 40U}, {10U, 16U}, {10U, 32U}, {11U, 12U}}) {
    const Linear linear = gpu(family, cores), bf16(simulatedDevice(family, cores), Int8Activations::Off, StepKind::Prefill);
    const ProjectionCalibration &law = linear.calibration().projection;
    const bool int8 = family >= 10;
    require((law.prefillInt8Inputs != kNever) == int8 &&
                bf16.calibration().projection.prefillInt8Inputs == law.prefillInt8Inputs,
            "the int8 prefill tile takes Apple10's chunks past the staged tile and no Apple9 chunk, in the device's "
            "row whatever the setting");
    const LinearWorkload noFormats{{5120, 17408}, 2048, LinearEpilogue::None};
    require(linear.plan(noFormats).configuration() == bf16.plan(noFormats).configuration(),
            "int8 activations changed a prefill plan of no formats");
    require(linear.plan(exact, 2048).configuration() == bf16.plan(af4, 2048).configuration() &&
                (linear.plan(af4, 2048).configuration() == bf16.plan(af4, 2048).configuration()) == !int8,
            "a projection of bf16 inputs took the int8 tile, or none does");
    for (const uint32_t rows : {33U, 64U, 65U, 128U, 2048U})
      for (const auto &[p, epilogue] : {std::pair{&af4, LinearEpilogue::Residual}, {&af5, LinearEpilogue::None},
                                        {&af4, LinearEpilogue::UpWithGate}, {&q80, LinearEpilogue::None},
                                        {&q80, LinearEpilogue::Residual}, {&mixed, LinearEpilogue::None},
                                        {&apart, LinearEpilogue::None},
                                        {&lookup, LinearEpilogue::None}, {&half, LinearEpilogue::None},
                                        {&mixUp, LinearEpilogue::None}, {&mixDown, LinearEpilogue::None},
                                        {&ragged, LinearEpilogue::None}}) {
        const LinearPlan plan = linear.plan(*p, rows, epilogue), off = bf16.plan(*p, rows, epilogue);
        const LinearMatrix matrix = plan.workload().matrix;
        const uint32_t k = matrix.inputSize;
        const bool prefill = int8 ? prefillTakes(linear.calibration(), rows, matrix, unitFormats(std::array{p}))
                                  : rows > kMaximumStagedRows;
        const LinearTile bf16Tile = prefill ? LinearTile::GgufPrefill : int8 ? LinearTile::GgufMatrix : LinearTile::GgufStaged;
        const bool wide = (p != &lookup && p != &half) || 12288 / 32 * ((rows + 31) / 32) >= 24 * cores,
                   takes = int8 && wide && !refused.contains(p) && (p != &half || family == 11) &&
                           (p != &apart || rows > kWholeProjectionRows);
        const LinearTile tile =
            takes && rows > kMaximumDecodeTileRows ? LinearTile::GgufPrefillInt8 : bf16Tile;
        if (plan.configuration().tile != tile ||
            (tile == LinearTile::GgufPrefillInt8 &&
             (plan.storageRows() != prefillStorageRows(rows) || plan.input() != LinearInput::Plain ||
              !sameScratch(plan.scratchSize(), {gguf_prefill_int8_table_bytes(k, plan.storageRows()),
                                                gguf_int8_tiles_sums_bytes(k, plan.storageRows()), 0, 0}))))
          broke("int8 prefill tile rule", family, cores, plan.workload());
        // The affine ones of these alone do not read their rows by row tiles.
        const bool rowTiles = tile == LinearTile::GgufPrefillInt8 && (p == &q80 || p == &lookup || p == &half);
        if (plan.int8Input() != (rowTiles ? LinearInput::Int8Tiles : LinearInput::Plain))
          broke("the int8 rows a producer may write", family, cores, plan.workload());
        if (off.configuration().tile != bf16Tile || (tile == bf16Tile && off.configuration() != plan.configuration()))
          broke("int8 activations off keep the bf16 plans", family, cores, off.workload());
      }
    // A target trained with int8 inputs rounds them in every step, in scratch that any Q4_K shape holds too.
    const Projection q4k = blockProjection(5120, 17408, 1);
    for (const StepKind step : {StepKind::Prefill, StepKind::Decode})
      for (const uint32_t rows : {1U, 32U, 33U, 128U})
        for (const Projection *p : {&af4, &q80}) {
          const Linear every(simulatedDevice(family, cores), Int8Activations::EveryStep, step),
              on(simulatedDevice(family, cores), Int8Activations::On, step);
          const LinearPlan plan = every.plan(*p, rows, LinearEpilogue::None);
          LinearConfig rounded{.tile = rows <= kMatrixGroupRows ? LinearTile::GgufMatrixInt8
                                                               : LinearTile::GgufPrefillInt8};
          rounded.splits = plan.configuration().splits;  // int8PrefillStacks
          const LinearScratchSize held = every.scratchSize(p->shape(), rows), own = plan.scratchSize();
          const LinearConfig expected =
              int8 && p == &af4 ? rounded : on.plan(*p, rows, LinearEpilogue::None).configuration();
          if (plan.configuration() != expected ||
              held.input < own.input || held.sums < own.sums ||
              (int8 && every.scratchSize(q4k.shape(), rows).input < gguf_prefill_int8_table_bytes(17408, rows)))
            broke("int8 activations in every step", family, cores, plan.workload());
        }
    constexpr uint32_t kChunk = SPLASH_PREFILL_TOKEN_BUDGET;
    const LinearScratchSize bound = linear.scratchSize({5120, 17408}, kChunk),
                            bf16Bound = bf16.scratchSize({5120, 17408}, kChunk),
                            decodeTiles = linear.scratchSize({5120, 17408}, kMaximumDecodeTileRows);
    require(bound.input == std::max<uint64_t>(decodeTiles.input, int8 ? gguf_prefill_int8_table_bytes(17408, kChunk) : 0) &&
                bound.sums ==
                    std::max<uint64_t>(decodeTiles.sums, int8 ? gguf_int8_tiles_sums_bytes(17408, kChunk) : 0),
            "the chunk scratch bound holds the int8 tile's codes and scales where the family runs it");
    require(bf16Bound.input == decodeTiles.input && bf16Bound.sums == decodeTiles.sums &&
                bf16Bound.partials == bound.partials && bf16Bound.counters == bound.counters &&
                bf16Bound.rotated == bound.rotated,
            "the chunk scratch bound with int8 activations off holds no int8 codes or scales");
    const LinearScratchSize q6k = linear.scratchSize(blockProjection(5120, 17408, 1, GGUF_FMT_Q6K).shape(), kChunk),
                            mixedBound = linear.scratchSize(mixed.shape(), kChunk),
                            mixedDecode = linear.scratchSize(mixed.shape(), kMaximumDecodeTileRows);
    require(sameScratch(linear.scratchSize(af4.shape(), kChunk), bound) && sameScratch(q6k, bf16Bound) &&
                mixedBound.input == mixedDecode.input && mixedBound.sums == mixedDecode.sums,
            "the chunk scratch bound holds int8 codes and scales for a shape of formats the tile does not take");
  }
}

// A GGUF decode projection whose split count is pinned on one core count.
struct SplitAnchor final {
  const char *projection;
  uint32_t cores, n, k, rows;
  LinearEpilogue epilogue;
  uint32_t segments, splits;
};

LinearPlan anchorPlan(uint32_t family, const SplitAnchor &anchor) {
  return gpu(family, anchor.cores).plan({{anchor.n, anchor.k}, anchor.rows, anchor.epilogue},
                                        blockProjection(anchor.n, anchor.k, anchor.segments));
}

void requireAnchorSplits(const LinearPlan &plan, const SplitAnchor &anchor, const char *policy) {
  const uint32_t splits = plan.configuration().splits;
  if (splits != anchor.splits)
    throw std::runtime_error(std::string(policy) + ": " + anchor.projection + " on " + std::to_string(anchor.cores) +
                             " cores plans " + std::to_string(splits) + " K splits, not " +
                             std::to_string(anchor.splits));
}

constexpr auto kNone = LinearEpilogue::None, kResidual = LinearEpilogue::Residual, kGateUp = LinearEpilogue::GateUp;

// Apple10's matrix law on Q4_K: grids whose threadgroups keep fewer bytes in flight than kMatrixLaw asks split.
constexpr std::array kMatrixSplitAnchors{
    SplitAnchor{"27B down", 16, 5120, 17408, 8, kResidual, 1, 1},
    SplitAnchor{"27B down", 10, 5120, 17408, 8, kResidual, 1, 1},
    SplitAnchor{"27B down", 40, 5120, 17408, 8, kResidual, 1, 1},
    SplitAnchor{"35B output projection", 16, 2048, 4096, 8, kResidual, 1, 1},
    SplitAnchor{"35B shared-expert gate/up", 16, 512, 2048, 32, kGateUp, 1, 2},
    SplitAnchor{"27B gate/up", 16, 17408, 5120, 8, kGateUp, 1, 1},
    SplitAnchor{"two-segment fused projection", 16, 4096, 5120, 8, kNone, 2, 1},
    SplitAnchor{"27B three-segment GDN input", 40, 16640, 5120, 8, kNone, 3, 1},
    SplitAnchor{"27B vocabulary head", 16, 248320, 5120, 8, kNone, 1, 1},
    SplitAnchor{"narrow 1024 x 256 tensor", 16, 1024, 256, 32, kNone, 1, 1},
    SplitAnchor{"narrow 1024 x 3072 tensor", 16, 1024, 3072, 32, kNone, 1, 1},
    SplitAnchor{"Inkling-2-Mini k", 12, 1024, 2304, 8, kNone, 1, 1},
    SplitAnchor{"Inkling-2-Mini k", 40, 1024, 2304, 8, kNone, 1, 4},
    SplitAnchor{"Flash-Next hyper-connection down", 12, 320, 10240, 8, kNone, 1, 4},
    SplitAnchor{"Flash-Next hyper-connection down", 40, 320, 10240, 8, kNone, 1, 8}};

// One wave down to a 256-input unit a partition, eight while partitions keep 1024 inputs, sixteen splits at 512.
constexpr std::array kRegisterSplitAnchors{
    SplitAnchor{"27B down", 40, 5120, 17408, 8, kResidual, 1, 8},
    SplitAnchor{"27B out_proj, four lanes", 40, 5120, 6144, 32, kResidual, 1, 4},
    SplitAnchor{"27B three-segment GDN input, two lanes", 40, 16640, 5120, 16, kNone, 3, 4},
    SplitAnchor{"27B three-segment attention input", 40, 14336, 5120, 8, kNone, 3, 4},
    SplitAnchor{"27B gate/up, three lanes", 40, 17408, 5120, 24, kGateUp, 1, 4},
    SplitAnchor{"27B vocabulary head", 40, 248320, 5120, 8, kNone, 1, 1},
    SplitAnchor{"27B down", 10, 5120, 17408, 8, kResidual, 1, 4},
    SplitAnchor{"27B three-segment GDN input", 10, 16640, 5120, 8, kNone, 3, 2},
    SplitAnchor{"35B two-segment GDN input", 40, 12288, 2048, 8, kNone, 2, 2},
    SplitAnchor{"35B two-segment GDN input", 80, 12288, 2048, 8, kNone, 2, 2},
    SplitAnchor{"35B shared-expert gate/up", 40, 512, 2048, 8, kGateUp, 1, 8},
    SplitAnchor{"35B shared-expert down", 40, 2048, 512, 8, kResidual, 1, 2},
    SplitAnchor{"35B output projection", 40, 2048, 4096, 8, kResidual, 1, 8},
    SplitAnchor{"35B vocabulary head", 40, 248320, 2048, 8, kNone, 1, 1},
    SplitAnchor{"narrow 1024 x 5120 tensor", 40, 1024, 5120, 8, kNone, 1, 8},
    SplitAnchor{"narrow 512 x 5120 tensor", 40, 512, 5120, 8, kNone, 1, 8},
    SplitAnchor{"narrow 1024 x 1024 tensor", 40, 1024, 1024, 8, kNone, 1, 4},
    SplitAnchor{"Flash-Next hyper-connection down", 12, 320, 10240, 8, kNone, 1, 8},
    SplitAnchor{"Flash-Next hyper-connection down", 14, 320, 10240, 8, kNone, 1, 16},
    SplitAnchor{"Flash-Next hyper-connection down, four lanes", 40, 320, 10240, 32, kNone, 1, 16}};

uint64_t splitPartialsBytes(const LinearPlan &plan) {
  return uint64_t{plan.configuration().splits} * plan.storageRows() * plan.workload().matrix.outputSize *
         sizeof(float);
}
uint64_t splitCountersBytes(const LinearPlan &plan) {
  return uint64_t{plan.workload().matrix.outputSize / GGUF_TILE_COLUMNS} * sizeof(uint32_t);
}
uint64_t gateBytes(const LinearPlan &plan) {
  return uint64_t{plan.storageRows()} * plan.workload().matrix.outputSize * sizeof(uint16_t);
}

FloatTile floatTile(const Linear &linear, uint32_t rows, uint32_t columns, uint32_t format) {
  return linear.floatPlan(rows, QuantizedSegment::rows(format, columns, 4096, {})).tile;
}

void ggufPlans() {
  const Linear linear = gpu(10, 16);
  rejects([] { (void)Projection(5120, 17408, BlockWeights{}); }, "block projection has no segments",
          "a block projection without segments was accepted");
  // A gap, an overlap, another input width or a segment past the end is refused; padding past the last is not.
  const auto segment = [](uint32_t n, uint32_t k, uint32_t offset) {
    QuantizedSegment s = QuantizedSegment::planes(GGUF_FMT_Q4K, n, k, {}, {}, {});
    s.columnOffset = offset;
    return s;
  };
  rejects([&] { (void)Projection(768, 256, BlockWeights{{segment(256, 256, 0), segment(256, 256, 320)}}); },
          "block segments do not tile the projection", "segments with a gap between them were accepted");
  rejects([&] { (void)Projection(768, 256, BlockWeights{{segment(256, 256, 0), segment(256, 256, 128)}}); },
          "block segments do not tile the projection", "overlapping segments were accepted");
  rejects([&] { (void)Projection(768, 256, BlockWeights{{segment(256, 512, 0)}}); },
          "block segments do not tile the projection", "a segment of another input width was accepted");
  rejects([&] { (void)Projection(768, 256, BlockWeights{{segment(256, 256, 0), segment(768, 256, 256)}}); },
          "block segments do not tile the projection", "a segment past the projection's end was accepted");
  require(Projection(768, 256, BlockWeights{{segment(256, 256, 0), segment(256, 256, 256)}}).blocks().segments.size() == 2,
          "a projection with padding past its segments was rejected");
  // Apple10 runs 3 to 64 rows of a chunk, and to 128 of a decode step, on the matrix tile: the 27B's down unsplit.
  const LinearWorkload down{{5120, 17408}, 8, LinearEpilogue::Residual};
  const LinearPlan single = linear.plan(down, blockProjection(5120, 17408, 1));
  require(single.configuration() == LinearConfig{.tile = LinearTile::GgufMatrix, .splits = 1} &&
              single.input() == LinearInput::Plain && single.storageRows() == 16 &&
              sameScratch(single.scratchSize(), LinearScratchSize{}),
          "GGUF single-tensor decode plan");
  for (const SplitAnchor &anchor : kMatrixSplitAnchors) {
    const LinearPlan plan = anchorPlan(10, anchor);
    require(plan.configuration().tile == LinearTile::GgufMatrix, "Apple10 GGUF matrix plan");
    requireAnchorSplits(plan, anchor, "GGUF matrix split policy");
  }
  // Split, fp32 partials over its rows and a counter per 32 columns; a pair's gate pass writes its fragments' rows.
  const LinearPlan gateUpPlan = linear.plan({{512, 2048}, 32, LinearEpilogue::GateUp},
                                            blockProjection(512, 2048, 1));
  require(gateUpPlan.configuration().splits == 2 && gateUpPlan.gateScratchBytes() == gateBytes(gateUpPlan) &&
              gateUpPlan.scratchSize().partials == uint64_t{2} * 32 * 512 * sizeof(float) &&
              gateUpPlan.scratchSize().counters == 512 / GGUF_COLUMN_COLUMNS * sizeof(uint32_t),
          "GGUF matrix gate/up runs a gate pass into the gate scratch");
  // The matrix tile holds fragments of 16 rows: 24 rows run two.
  const LinearPlan three = linear.plan({{5120, 17408}, 24, LinearEpilogue::Residual},
                                       blockProjection(5120, 17408, 1));
  require(three.storageRows() == 32 && three.configuration() == single.configuration(),
          "GGUF matrix three-lane plans run two fragments");
  for (const auto [rows, storage] :
       {std::pair{1U, 16U}, {8U, 16U}, {9U, 16U}, {17U, 32U}, {25U, 32U}, {32U, 32U}, {33U, 48U}, {48U, 48U},
        {49U, 64U}, {64U, 64U}, {65U, 80U}, {100U, 112U}, {192U, 192U}, {193U, 224U}, {2048U, 2048U}}) {
    const LinearPlan prefill =
        Linear(simulatedDevice(10, 16), Int8Activations::Off, StepKind::Prefill)
            .plan({{5120, 17408}, rows, LinearEpilogue::UpWithGate}, blockProjection(5120, 17408, 1));
    // Whole fragments of 16 on the matrix tile, whole 32 rows on the prefill tile.
    const bool matrix = rows <= 192;
    require(prefill.storageRows() == storage && prefill.gateScratchBytes() == gateBytes(prefill) &&
                prefill.configuration().tile == (matrix ? LinearTile::GgufMatrix : LinearTile::GgufPrefill) &&
                prefill.configuration().splits == 1 && prefill.scratchSize().partials == 0,
            "GGUF tile rows and splits");
  }
  require(Linear::plan({{5120, 17408}, 192, LinearEpilogue::None},
                       {.tile = LinearTile::GgufStaged, .splits = 4}, FloatOutput::BFloat16)
                  .scratchSize()
                  .counters == 4 * 5120 / GGUF_STAGED_COLUMNS * sizeof(uint32_t),
          "four row groups count their partitions apart");
  rejects([&] { (void)Linear::plan(down, {.tile = LinearTile::GgufStaged, .splits = 3}, FloatOutput::BFloat16); },
          "staged block splits take whole pairs of 32-input steps", "the staged tile split K three ways");
  // Nor into partitions that start on an odd step: 2304 inputs, 72 steps, take four at most.
  rejects([&] { (void)Linear::plan({{1024, 2304}, 48, LinearEpilogue::None},
                                   {.tile = LinearTile::GgufStaged, .splits = 8}, FloatOutput::BFloat16); },
          "staged block splits take whole pairs of 32-input steps", "the staged tile took partitions of nine steps");
  {
    const Projection key = blockProjection(1024, 2304, 1, GGUF_FMT_AF4G64);
    const Linear wide = gpu(9, 20, StepKind::Decode);
    const LinearConfig register32 = wide.plan({{1024, 2304}, 32, LinearEpilogue::None}, key).configuration(),
                       staged48 = wide.plan({{1024, 2304}, 48, LinearEpilogue::None}, key).configuration();
    require(register32.tile == LinearTile::GgufRegister && register32.splits == 8 &&
                staged48.tile == LinearTile::GgufStaged && staged48.splits == 4,
            "the splits of Inkling-2-Mini's k and v on 20 Apple9 cores");
  }
  // The bound of the shape without its formats covers every plan on the decode tiles, the 64-row tile's the largest.
  const ProjectionShape downShape{5120, 17408};
  const LinearPlan most = linear.plan({{5120, 17408}, kMaximumDecodeTileRows, LinearEpilogue::Residual},
                                      blockProjection(5120, 17408, 1));
  require(most.storageRows() == kMaximumDecodeTileRows &&
              linear.scratchSize(downShape, kMaximumDecodeTileRows).partials == most.scratchSize().partials,
          "GGUF decode scratch bound");
  // The accelerator tile from 1.5 (BF16), 2 (F32) or 3 (quantized) tiles a core, never on Apple9 or below 16 rows.
  const Linear oneCore = gpu(10, 1);
  constexpr uint32_t kF32 = QuantizedSegment::kFloat32;
  for (const auto [format, first] : {std::pair{uint32_t{GGUF_FMT_BF16}, 129U}, std::pair{kF32, 193U},
                                     std::pair{uint32_t{GGUF_FMT_AF8G64}, 321U}, std::pair{uint32_t{GGUF_FMT_Q4K}, 321U}})
    require(floatTile(linear, 32, 256, format) == FloatTile::Simdgroup &&
                floatTile(linear, first - 1, 256, format) == FloatTile::Simdgroup &&
                floatTile(linear, first, 256, format) == FloatTile::NeuralAccelerator &&
                floatTile(linear, 2048, 256, format) == FloatTile::NeuralAccelerator &&
                floatTile(oneCore, 15, 256, format) == FloatTile::Simdgroup &&
                floatTile(oneCore, 16, 256, format) == FloatTile::NeuralAccelerator,
            std::string("GGUF float tile rule of ") + (format == kF32 ? "f32" : kQuantFormats[format].name) + " rows");
  require(floatTile(linear, 960, 64, kF32) == FloatTile::Simdgroup &&
              floatTile(linear, 961, 64, kF32) == FloatTile::NeuralAccelerator,
          "GGUF float tile rule of F32 alpha/beta");

  // All lanes in one threadgroup, and K splits from the core count; prefill stages.
  for (const SplitAnchor &anchor : kRegisterSplitAnchors) {
    const LinearPlan plan = anchorPlan(9, anchor);
    require(plan.configuration().tile == LinearTile::GgufRegister && plan.input() == LinearInput::Table16,
            "Apple9 GGUF register plan");
    requireAnchorSplits(plan, anchor, "Apple9 GGUF register split policy");
  }
  const Linear m3 = gpu(9, 40);
  for (const uint32_t rows : {8U, 32U}) {
    const LinearPlan plan = m3.plan({{5120, 17408}, rows, LinearEpilogue::Residual},
                                    blockProjection(5120, 17408, 1));
    const LinearScratchSize size = plan.scratchSize();
    require(plan.configuration().splits == 8 && size.input == tableBytes(17408, rows) &&
                size.sums == tableSumsBytes(LinearInput::Table16, 17408, rows) &&
                size.partials == splitPartialsBytes(plan) && size.counters == splitCountersBytes(plan) &&
                plan.gateScratchBytes() == 0,
            "Apple9 GGUF register scratch");
  }
  const LinearPlan head = m3.plan({{248320, 5120}, 8, LinearEpilogue::None},
                                  blockProjection(248320, 5120, 1));
  require(head.scratchSize().partials == 0 && head.scratchSize().counters == 0,
          "Apple9 GGUF register scratch without splits holds partials or counters");
  const LinearPlan registerGateUp = m3.plan({{17408, 5120}, 16, LinearEpilogue::GateUp},
                                            blockProjection(17408, 5120, 1));
  require(registerGateUp.gateScratchBytes() == gateBytes(registerGateUp),
          "Apple9 GGUF gate/up runs a gate pass into the gate scratch");
  require(floatTile(m3, 2048, 256, QuantizedSegment::kFloat32) == FloatTile::Simdgroup,
          "Apple9 float projections take the simdgroup tile");
  // The bound covers the register tile's 32 rows and the staged tile's 64.
  const LinearScratchSize bound = m3.scratchSize(downShape, kMaximumDecodeTileRows);
  require(bound.partials ==
              std::max(m3.plan({down.matrix, kMaximumRegisterRows, LinearEpilogue::Residual},
                               blockProjection(5120, 17408, 1)).scratchSize().partials,
                       m3.plan({down.matrix, kMaximumDecodeTileRows, LinearEpilogue::Residual},
                               blockProjection(5120, 17408, 1)).scratchSize().partials),
          "Apple9 GGUF decode scratch bound");
  // Apple9 stages the IQ2, IQ3_XXS and IQ1 formats, and Q2_K from two lanes, where every segment's format does.
  for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
    const auto plan = [&](std::initializer_list<uint32_t> formats) {
      const uint32_t n = uint32_t(formats.size()) * 1024;
      return m3.plan({{n, 5120}, lanes * 8, LinearEpilogue::None},
                     blockProjection(n, 5120, formats));
    };
    const LinearTile iq = LinearTile::GgufStaged, q2k = lanes >= 2 ? LinearTile::GgufStaged : LinearTile::GgufRegister;
    bool staged = true;
    for (const uint32_t format :
         {GGUF_FMT_IQ3XXS, GGUF_FMT_IQ2XXS, GGUF_FMT_IQ2XS, GGUF_FMT_IQ2S, GGUF_FMT_IQ1S, GGUF_FMT_IQ1M})
      staged = staged && plan({format}).configuration().tile == iq;
    require(staged && plan({GGUF_FMT_IQ3XXS, GGUF_FMT_IQ2S, GGUF_FMT_IQ1M}).configuration().tile == iq,
            "Apple9 stages the IQ2, IQ3_XXS and IQ1 formats");
    require(plan({GGUF_FMT_Q2K}).configuration().tile == q2k, "Apple9 stages Q2_K from two lanes");
    for (const uint32_t format : {GGUF_FMT_Q4K, GGUF_FMT_Q6K, GGUF_FMT_IQ4XS, GGUF_FMT_IQ3S, GGUF_FMT_Q80,
                                  GGUF_FMT_Q40, GGUF_FMT_Q50, GGUF_FMT_Q51, GGUF_FMT_MXFP4, GGUF_FMT_BF16})
      require(plan({format}).configuration().tile == LinearTile::GgufRegister, "Apple9 keeps other formats' registers");
    // F16, which the register tile does not take, stages at every lane count, alone or beside a register format.
    require(plan({GGUF_FMT_F16}).configuration().tile == LinearTile::GgufStaged &&
                plan({GGUF_FMT_Q4K, GGUF_FMT_F16}).configuration().tile == LinearTile::GgufStaged,
            "Apple9 stages a projection with an F16 segment");
    // Its decode storage holds the staged tile's rows.
    const ProjectionShape f16Shape = blockProjection(1024, 5120, std::array<uint32_t, 1>{GGUF_FMT_F16}).shape();
    require(!f16Shape.formats.registerTakes &&
                m3.storageRows(lanes * 8, f16Shape) == plan({GGUF_FMT_F16}).storageRows() &&
                m3.storageRows(lanes * 8, ProjectionShape{1024, 5120}) == lanes * 8,
            "Apple9 decode storage holds an F16 projection's staged rows");
    require(plan({GGUF_FMT_IQ3XXS, GGUF_FMT_Q4K}).configuration().tile == LinearTile::GgufRegister &&
                plan({GGUF_FMT_IQ3XXS}).storageRows() == plan({GGUF_FMT_Q4K}).storageRows(),
            "Apple9 keeps a mixed projection's registers, and a staged plan binds the register rows");
    // A gate/up plan runs its gate on the same tile: it stages only when the gate's formats do too.
    const LinearWorkload gateUp{{1024, 5120}, lanes * 8, LinearEpilogue::GateUp};
    const Projection up = blockProjection(1024, 5120, 1, GGUF_FMT_IQ2XXS),
                     iqGate = blockProjection(1024, 5120, 1, GGUF_FMT_IQ2XS), q4kGate = blockProjection(1024, 5120, 1);
    require(m3.plan(gateUp, up, &iqGate).configuration().tile == iq &&
                m3.plan(gateUp, up, &q4kGate).configuration().tile == LinearTile::GgufRegister,
            "Apple9 staged a gate/up plan whose gate keeps the register tile");
    const LinearPlan stagedDown = m3.plan({down.matrix, lanes * 8, LinearEpilogue::Residual},
                                          blockProjection(5120, 17408, 1, GGUF_FMT_IQ2XS));
    const LinearPlan registerPlan = m3.plan({down.matrix, lanes * 8, LinearEpilogue::Residual},
                                            blockProjection(5120, 17408, 1));
    for (const LinearScratchSize size : {stagedDown.scratchSize(), registerPlan.scratchSize()})
      require(bound.input >= size.input && bound.sums >= size.sums && bound.partials >= size.partials &&
                  bound.counters >= size.counters,
              "Apple9 GGUF decode scratch bound covers both tiles");
  }
  // Apple9 registers whole 64-input spans in a format of one group a meta unit and stages one of several groups.
  for (const uint32_t k : {64U, 192U, 320U, 640U}) {
    const Projection q80 = blockProjection(1024, k, 1, GGUF_FMT_Q80), q20 = blockProjection(1024, k, 1, GGUF_FMT_Q20);
    const LinearScratchSize narrow = m3.scratchSize(q80.shape(), kMaximumDecodeTileRows);
    for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
      const LinearWorkload w{{1024, k}, lanes * 8, kNone};
      const LinearPlan plan = m3.plan(w, q80);
      const LinearScratchSize need = plan.scratchSize();
      require(plan.configuration().tile == LinearTile::GgufRegister && narrow.input >= need.input &&
                  narrow.sums >= need.sums && narrow.partials >= need.partials && narrow.counters >= need.counters,
              "Apple9 registers Q8_0 projections of " + std::to_string(k) + " inputs within the scratch bound");
      require(m3.plan(w, q20).configuration().tile == LinearTile::GgufStaged &&
                  m3.scratchSize(q20.shape(), kMaximumDecodeTileRows).input == 0,
              "Apple9 registers a Q2_0 projection of " + std::to_string(k) + " inputs");
    }
  }
  // On Apple10 the matrix tile takes every format, a gate/up pair in two passes.
  require(linear.plan({{5120, 17408}, 24, LinearEpilogue::Residual},
                      blockProjection(5120, 17408, 1, GGUF_FMT_IQ2XXS)).configuration().tile == LinearTile::GgufMatrix,
          "Apple10 runs every format on the matrix tile");
  {
    // K splits by the bytes in flight at the rows of one row group: in two on 20 cores, in four on 32.
    const Projection hyperDown = blockProjection(320, 10240, 1, GGUF_FMT_Q80);
    for (const auto [cores, splits] : {std::pair{20U, 2U}, {32U, 4U}})
      for (uint32_t rows = GGUF_COLUMN_ROWS + 1; rows <= kMatrixGroupRows; ++rows)
        require(gpu(10, cores).plan({{320, 10240}, rows, kNone}, hyperDown).configuration() ==
                    LinearConfig{.tile = LinearTile::GgufMatrix, .splits = splits},
                "Apple10 splits the hyper-connection down projection by the matrix law");
    for (const uint32_t cores : {10U, 16U, 32U, 40U})
      for (const uint32_t format : {GGUF_FMT_Q4K, GGUF_FMT_IQ2XS, GGUF_FMT_Q20})
        for (const auto [n, k] : {std::pair{1024U, 5120U}, {512U, 2560U}, {2560U, 6144U}, {320U, 10240U}}) {
          const Linear m5 = gpu(10, cores, StepKind::Decode);
          const Projection p = blockProjection(n, k, 1, format), gate = blockProjection(n, k, 1, format);
          constexpr uint32_t kMost = 512;
          const LinearScratchSize most = m5.scratchSize(p.shape(), kMost);
          for (uint32_t rows = 8; rows <= kMost; rows += 8) {
            const bool pairs = rows <= kMaximumDecodeTileRows;
            const LinearPlan plan = m5.plan({{n, k}, rows, kNone}, p),
                             pair = pairs ? m5.plan({{n, k}, rows, kGateUp}, p, &gate) : plan;
            const LinearScratchSize need = plan.scratchSize(), bound = m5.scratchSize(p.shape(), rows);
            const bool matrix = plan.configuration().tile == LinearTile::GgufMatrix;
            require((matrix || plan.configuration().tile == LinearTile::GgufPrefill) &&
                        pair.configuration() == plan.configuration() &&
                        plan.storageRows() == (matrix ? matrixStorageRows(rows) : prefillStorageRows(rows)) &&
                        plan.storageRows() <= m5.storageRows(rows, p.shape()) && bound.partials >= need.partials &&
                        bound.counters >= need.counters,
                    "Apple10 decode storage and scratch bound hold the matrix and prefill tiles' plans");
            // The storage of a shape without formats holds any format's plan, and the bound of more rows any fewer's.
            const Linear step = gpu(10, cores, StepKind::Decode);
            require(step.plan({{n, k}, rows, kNone}, p).storageRows() <= step.storageRows(rows, ProjectionShape{n, k}) &&
                        most.partials >= need.partials && most.counters >= need.counters,
                    "Apple10 storage of a shape without its formats, or the scratch bound of more rows, is below a plan's");
          }
        }
  }
  // One lane's plan stores its tile's rows.
  for (const uint32_t family : {9U, 10U, 11U})
    for (const uint32_t cores : {0U, 10U, 12U, 16U, 20U, 32U, 40U, 60U, 64U, 80U}) {
      const Linear device = gpu(family, cores);
      for (const auto [n, k] : {std::pair{17408U, 5120U}, {5120U, 17408U}, {248320U, 5120U}, {1024U, 5120U}})
        for (const uint32_t format : {GGUF_FMT_IQ3XXS, GGUF_FMT_IQ4XS, GGUF_FMT_Q4K, GGUF_FMT_AF4G64, GGUF_FMT_Q80}) {
          const Projection p = blockProjection(n, k, 1, format);
          const LinearPlan one = device.plan({{n, k}, 8, kNone}, p);
          require(one.storageRows() == (family >= 10 ? 16U : 8U) &&
                      one.storageRows() <= device.storageRows(8, p.shape()),
                  "one lane's plan stores its tile's rows: family " + std::to_string(family) + ", " +
                      std::to_string(cores) + " cores, " + std::to_string(n) + " x " + std::to_string(k));
        }
    }
  // Apple9's staged tile splits K by the register tile's tiers of eight partitions.
  for (const auto [n, k, splits] : {std::tuple{17408U, 5120U, 4U}, {5120U, 17408U, 8U}, {320U, 10240U, 8U}}) {
    const LinearPlan decode = m3.plan({{n, k}, 8, LinearEpilogue::None},
                                      blockProjection(n, k, 1, GGUF_FMT_IQ2XXS));
    require(decode.configuration() == LinearConfig{.tile = LinearTile::GgufStaged, .splits = splits},
            "Apple9 staged split tiers");
  }
  for (const LinearConfig config :
       {LinearConfig{.tile = LinearTile::GgufRegister, .splits = 3},
        LinearConfig{.tile = LinearTile::GgufRegister, .splits = 2 * LinearConfig::kMaximumSplits}})
    rejects([&] { (void)Linear::plan(down, config, FloatOutput::BFloat16); },
            "the register block tile takes up to four table tiles' rows and a K unit per split",
            "the register tile took a K split that is not a power of two up to the maximum");
  // Split boundaries fall on coefficient units, of 64 inputs at the fewest; the register tile holds four table tiles.
  const LinearWorkload chunk{{5120, 17408}, 128, LinearEpilogue::None};
  rejects(
      [&] {
        (void)Linear::plan({{5120, 192}, 8, LinearEpilogue::None},
                           {.tile = LinearTile::GgufRegister, .splits = 4}, FloatOutput::BFloat16);
      },
      "the register block tile takes up to four table tiles' rows and a K unit per split",
      "the register tile split three K units four ways");
  for (const uint32_t rows : {kMaximumRegisterRows + 1, 128U})
    rejects(
        [&] {
          (void)Linear::plan({chunk.matrix, rows, LinearEpilogue::None}, {.tile = LinearTile::GgufRegister},
                             FloatOutput::BFloat16);
        },
        "the register block tile takes up to four table tiles' rows and a K unit per split",
        "a plan of " + std::to_string(rows) + " rows took the register tile");
  // The prefill tile runs plans of any rows on their matrix grid, unsplit.
  rejects([&] { (void)Linear::plan(chunk, {.tile = LinearTile::GgufPrefill, .splits = 2}, FloatOutput::BFloat16); },
          "invalid block prefill configuration", "the prefill tile split K");
  // The int8 prefill tile alone runs a gate/up pair of more rows than the decode tiles hold, and splits K to four ways.
  const LinearWorkload longPair{{17408, 5120}, kMaximumDecodeTileRows + 1, LinearEpilogue::GateUp};
  (void)Linear::plan(longPair, {.tile = LinearTile::GgufPrefillInt8, .splits = 4}, FloatOutput::BFloat16);
  rejects([&] { (void)Linear::plan(longPair, {.tile = LinearTile::GgufPrefill}, FloatOutput::BFloat16); },
          "a gate/up pair past the decode tiles' rows runs only on the int8 prefill tile",
          "the bf16 prefill tile took a long gate/up pair");
  rejects([&] { (void)Linear::plan(chunk, {.tile = LinearTile::GgufPrefillInt8, .splits = 8}, FloatOutput::BFloat16); },
          "invalid block prefill configuration", "the int8 prefill tile split K eight ways");
  const Projection iq = blockProjection(5120, 17408, 1, GGUF_FMT_IQ2XXS);
  for (const uint32_t family : {9U, 10U, 11U})
    for (const uint32_t cores : {8U, 12U, 15U, 16U, 20U, 40U, 60U, 64U, 80U}) {
      const Linear device = gpu(family, cores);
      for (const uint32_t rows : {8U, 33U, 64U}) {
        const LinearConfig decode =
            device.plan({down.matrix, rows, LinearEpilogue::Residual}, iq).configuration();
        require((decode.tile == LinearTile::GgufStaged) == (family == 9), "GGUF decode tile default");
      }
      // The gate runs into the gate scratch; the decode scratch bound covers the partials of either format's.
      for (const uint32_t n : {1024U, 17408U}) {
        const LinearMatrix matrix{n, 5120};
        const Projection up = blockProjection(n, 5120, 1, GGUF_FMT_IQ2XXS),
                         same = blockProjection(n, 5120, 1, GGUF_FMT_IQ2XXS),
                         other = blockProjection(n, 5120, 1, GGUF_FMT_IQ2XS);
        for (const uint32_t rows : {8U, 32U}) {
          const LinearWorkload gateUp{matrix, rows, LinearEpilogue::GateUp};
          const LinearPlan one = device.plan(gateUp, up, &same), two = device.plan(gateUp, up, &other);
          require(!one.configuration().oneGateUpPass && !two.configuration().oneGateUpPass &&
                      one.gateScratchBytes() == gateBytes(one),
                  "GGUF gate/up pass default");
          const LinearScratchSize bound = device.scratchSize({n, 5120}, kMaximumDecodeTileRows);
          for (const LinearPlan *plan : {&one, &two}) {
            const LinearScratchSize need = plan->scratchSize();
            const uint32_t splits = plan->configuration().splits;
            const bool matrixTile = plan->configuration().tile == LinearTile::GgufMatrix;
            const uint64_t partialRows = matrixTile ? rows : plan->storageRows();
            const uint32_t counterColumns = matrixTile ? GGUF_COLUMN_COLUMNS : plan->stagedColumns();
            require(bound.partials >= need.partials && bound.counters >= need.counters &&
                        need.partials == (splits > 1 ? uint64_t{splits} * partialRows * n * 4 : 0) &&
                        need.counters == (splits > 1 ? n / counterColumns * 4 : 0),
                    "GGUF gate/up scratch");
          }
        }
      }
    }
  // The 27B's pair, 17408 x 5120 in MLX 4-bit, runs the matrix tile in two passes, unsplit, on 16 to 40 cores.
  for (const uint32_t cores : {16U, 20U, 32U, 40U}) {
    const Projection up = blockProjection(17408, 5120, 1, GGUF_FMT_AF4G64),
                     gate = blockProjection(17408, 5120, 1, GGUF_FMT_AF4G64);
    const LinearConfig c =
        gpu(10, cores).plan({{17408, 5120}, 8, LinearEpilogue::GateUp}, up, &gate).configuration();
    require(c == LinearConfig{.tile = LinearTile::GgufMatrix, .splits = 1},
            "the 27B gate/up pair's passes on " + std::to_string(cores) + " cores");
  }
  constexpr const char *kOnePass =
      "only a column or int8 staged block gate/up of up to 16 rows runs gate and up in one pass";
  rejects(
      [&] {
        (void)Linear::plan(down, {.tile = LinearTile::GgufStaged, .oneGateUpPass = true, .decodeInt8 = true},
                           FloatOutput::BFloat16);
      },
      kOnePass, "a residual plan ran gate/up in one pass");
  rejects(
      [&] {
        (void)Linear::plan({{17408, 5120}, kMaximumPairRows + 1, LinearEpilogue::GateUp},
                           {.tile = LinearTile::GgufStaged, .oneGateUpPass = true, .decodeInt8 = true},
                           FloatOutput::BFloat16);
      },
      kOnePass, "a gate/up pair of 17 rows ran in one pass");
  rejects([&] { (void)Linear::plan({{17408, 5120}, 8, LinearEpilogue::GateUp},
                                   {.tile = LinearTile::GgufStaged, .oneGateUpPass = true}, FloatOutput::BFloat16); },
          kOnePass, "a staged pair in bf16 activations ran in one pass");
  // K splits keep whole PQ2_0 blocks; past the staged tile's 192 rows only the int8 tiles run a plan.
  for (const auto &[w, config, expected] :
       {std::tuple{LinearWorkload{down.matrix, 16, LinearEpilogue::Residual},
                   LinearConfig{.tile = LinearTile::GgufRegister, .decodeInt8 = true}, "runs int8 activations"},
        {LinearWorkload{down.matrix, kMaximumStagedRows + 1, LinearEpilogue::Residual},
         LinearConfig{.tile = LinearTile::GgufStaged}, "plans of up to 192 rows"},
        {LinearWorkload{{5120, 5120}, 16, LinearEpilogue::None},
         LinearConfig{.tile = LinearTile::GgufStaged, .splits = 16, .decodeInt8 = true}, "runs int8 activations"}})
    rejects([&] { (void)Linear::plan(w, config, FloatOutput::BFloat16); }, expected,
            "int8 activations took another tile or a split of a PQ2_0 block, or bf16 rows past the staged tile's");
  require(Linear::plan({down.matrix, SPLASH_MAXIMUM_STEP_ROWS - 8, LinearEpilogue::Residual},
                       {.tile = LinearTile::GgufStaged, .decodeInt8 = true}, FloatOutput::BFloat16)
                  .storageRows() == SPLASH_MAXIMUM_STEP_ROWS,
          "a plan past the staged tile's rows on the int8 tiles stores other than its row groups of 32");
  // A plan of fewer rows on the int8 tiles stores their 16.
  require(Linear::plan(down, {.tile = LinearTile::GgufStaged, .decodeInt8 = true}, FloatOutput::BFloat16)
                  .storageRows() == 16,
          "an 8-row plan on the int8 tiles stores 16 rows");
}

// A gate/up pair of one format in one pass; scratch only when split. More rows, partitions of fewer groups than its
// simdgroups and an up-with-gate are refused.
void columnPlans() {
  for (const auto [family, cores] : {std::pair{9U, 10U}, {10U, 32U}, {11U, 12U}})
    for (uint32_t format = 0; format < GGUF_FMT_COUNT; ++format)
      for (const uint32_t k : {2048U, 4096U}) {
        if (k % quant_column_unit(kQuantFormats[format].block_elements)) continue;
        const Linear linear = gpu(family, cores);
        const Projection up = blockProjection(4096, k, 1, format), gate = blockProjection(4096, k, 1, format);
        const uint32_t other = format == GGUF_FMT_Q4K ? GGUF_FMT_Q80 : GGUF_FMT_Q4K;
        const Projection mixed = blockProjection(4096, k, 1, other);
        for (const LinearEpilogue e : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp})
          for (uint32_t rows = 1; rows <= kMaximumDecodeTileRows; ++rows) {
            const bool gateUp = e == LinearEpilogue::GateUp;
            const LinearWorkload w{{4096, k}, rows, e};
            const LinearPlan plan = linear.plan(w, up, gateUp ? &gate : nullptr);
            const LinearConfig c = plan.configuration();
            if (rows > GGUF_COLUMN_ROWS) {
              require(c.tile != LinearTile::GgufColumn, "a plan of more than two rows ran the column tile");
              continue;
            }
            require(c.tile == LinearTile::GgufColumn && c.oneGateUpPass == gateUp,
                    "a plan of one or two rows runs the column tile");
            require(c.splits == 1 || 2 * kQuantFormats[format].block_bytes < kQuantFormats[format].block_elements,
                    "a projection of four bits or more split");
            const LinearScratchSize split{0, 0, uint64_t{c.splits} * rows * (gateUp ? 2 : 1) * 4096 * sizeof(float),
                                          4096 / GGUF_COLUMN_COLUMNS * sizeof(uint32_t)};
            require(plan.storageRows() == rows &&
                        sameScratch(plan.scratchSize(), c.splits > 1 ? split : LinearScratchSize{}) &&
                        plan.gateScratchBytes() == 0 && plan.input() == LinearInput::Plain,
                    "the column tile stores its rows and takes scratch for its partials alone");
            if (gateUp)
              require(linear.plan(w, up, &mixed).configuration().tile != LinearTile::GgufColumn,
                      "a gate/up pair of two formats ran the column tile");
          }
      }
  for (const auto &[w, config, rule] :
       {std::tuple{LinearWorkload{{4096, 2048}, GGUF_COLUMN_ROWS + 1, LinearEpilogue::None},
                   LinearConfig{.tile = LinearTile::GgufColumn}, "more rows"},
        {LinearWorkload{{4096, 2048}, 1, LinearEpilogue::None},
         LinearConfig{.tile = LinearTile::GgufColumn, .splits = 16}, "a partition of fewer groups than simdgroups"},
        {LinearWorkload{{4096, 2048}, 1, LinearEpilogue::UpWithGate},
         LinearConfig{.tile = LinearTile::GgufColumn}, "an up-with-gate"}})
    rejects([&] { (void)Linear::plan(w, config, FloatOutput::BFloat16); },
            "the column block tile takes up to GGUF_COLUMN_ROWS rows, a group per simdgroup, no up-with-gate",
            std::string("the column tile ran ") + rule);
  std::cout << "column plans: ok\n";
}

// The configurations a shape names (decodeConfigurations) take at least the scratch of every plan of the shape,
// and storageRows bounds both single-format and mixed-format gate/up fallback plans across rows 1..64.
void shapesBoundTheirPlans() {
  for (const auto [family, cores] : {std::pair{9U, 10U}, {9U, 20U}, {9U, 40U}, {9U, 80U}, {10U, 16U}, {10U, 32U},
                                     {10U, 80U}, {11U, 12U}}) {
    const Linear linear = gpu(family, cores, StepKind::Decode);
    for (const auto &[n, k] : {std::pair{17408U, 5120U}, {5120U, 17408U}, {5120U, 6144U}, {512U, 2048U}, {2048U, 512U}})
      for (uint32_t format = 0; format < GGUF_FMT_COUNT; ++format) {
        const Projection up = blockProjection(n, k, 1, format),
                         other = blockProjection(n, k, 1, format == GGUF_FMT_Q4K ? GGUF_FMT_Q80 : GGUF_FMT_Q4K);
        QuantizedSegment uniformSeg = QuantizedSegment::planes(GGUF_FMT_Q4K, n, k, {}, {}, {});
        uniformSeg.codes = QuantizedSegment::Codes::Uniform;
        const Projection uniformGate(n, k, BlockWeights{{std::move(uniformSeg)}});
        const Projection nonRegGate = blockProjection(n, k, 1, GGUF_FMT_F16);
        for (const auto &[epilogue, gate] :
             {std::pair{LinearEpilogue::None, static_cast<const Projection *>(nullptr)},
              {LinearEpilogue::Residual, nullptr},
              {LinearEpilogue::GateUp, &up},
              {LinearEpilogue::GateUp, &other},
              {LinearEpilogue::GateUp, &uniformGate},
              {LinearEpilogue::GateUp, &nonRegGate}})
          for (uint32_t rows = 1; rows <= kMaximumDecodeTileRows; ++rows) {
            const LinearPlan plan = linear.plan(up, rows, epilogue, gate);
            const uint32_t upStorage = linear.storageRows(rows, up.shape());
            const uint32_t pairStorage = std::max(upStorage, gate ? linear.storageRows(rows, gate->shape()) : 0U);
            if (plan.storageRows() > pairStorage ||
                ((!gate || gate->shape().formats.registerTakes >= up.shape().formats.registerTakes) &&
                 plan.storageRows() > upStorage))
              broke("a plan stores more rows than its shape's storageRows bound", family, cores, plan.workload());
            const LinearScratchSize need = plan.scratchSize();
            LinearScratchSize bound;
            for (const LinearConfig &each :
                 decodeConfigurations(linear.calibration(), linear.int8Activations(), StepKind::Decode, plan.workload(),
                                      unitFormats(up.shape())))
              bound.include(Linear::plan(plan.workload(), each, FloatOutput::BFloat16).scratchSize());
            if (need.input > bound.input || need.sums > bound.sums || need.partials > bound.partials ||
                need.counters > bound.counters)
              broke("a plan takes more scratch than its shape's configurations", family, cores, plan.workload());
          }
      }
  }
}

// A plan of 3 to 64 rows is that of its table tiles' rows (8 a tile), those past its own padding.
void decodeTileRows() {
  const Projection down = blockProjection(5120, 17408, 1), iq = blockProjection(17408, 5120, 1, GGUF_FMT_IQ2XXS),
                   af4 = blockProjection(17408, 5120, 1, GGUF_FMT_AF4G64),
                   af4Gate = blockProjection(17408, 5120, 1, GGUF_FMT_AF4G64);
  for (const auto [family, cores] : {std::pair{9U, 10U}, {9U, 40U}, {10U, 16U}, {10U, 32U}, {11U, 12U}}) {
    const Linear linear = gpu(family, cores);
    for (const auto &[p, epilogue, gate] :
         {std::tuple{&down, LinearEpilogue::Residual, static_cast<const Projection *>(nullptr)},
          {&iq, LinearEpilogue::None, nullptr}, {&af4, LinearEpilogue::GateUp, &af4Gate}})
      for (uint32_t rows = GGUF_COLUMN_ROWS + 1; rows <= kMaximumDecodeTileRows; ++rows) {
        const LinearPlan plan = linear.plan(*p, rows, epilogue, gate),
                         tiles = linear.plan(*p, tableTiles(rows) * 8, epilogue, gate);
        if (plan.configuration() != tiles.configuration() || plan.storageRows() != tiles.storageRows() ||
            plan.storageRows() < rows)
          broke("a plan on the decode tiles departed from its table tiles' plan", family, cores, plan.workload());
      }
  }
}

// The rotated rows of 64 rows in decode and 2048 in prefill; an unrotated projection has none.
void scratchBoundsRotated() {
  const Linear linear = gpu(10, 16);
  for (const bool rotated : {false, true}) {
    const ProjectionShape shape{5120, 17408, rotated};
    require(linear.scratchSize(shape, kMaximumDecodeTileRows).rotated == (rotated ? uint64_t{17408} * 64 * 2 : 0) &&
                linear.scratchSize(shape, SPLASH_PREFILL_TOKEN_BUDGET).rotated == (rotated ? uint64_t{17408} * 2048 * 2 : 0),
            "rotated scratch bounds");
  }
}

// At every core count, family and epilogue: one split at every batch width, a power of two whose partitions keep the
// kernel's floor, never less on more cores, more on a wider grid.
void ggufCoreLaws() {
  constexpr std::array<uint32_t, 16> widths{256, 512, 768, 1024, 1536, 2048, 3072, 4096, 5120,
                                            6144, 8192, 12288, 16384, 24576, 65536, 248320};
  constexpr std::array<uint32_t, 11> inputs{256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 8192, 12288, 17408};
  for (const uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores = 0; cores <= 128; ++cores) {
      const Linear linear = gpu(family, cores), more = gpu(family, cores + 1), twice = gpu(family, 2 * cores);
      for (const uint32_t format : {uint32_t{GGUF_FMT_Q4K}, uint32_t{GGUF_FMT_IQ4XS}})
        for (const uint32_t n : widths)
          for (const uint32_t k : inputs)
            for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp})
              for (uint32_t segments = 1; segments <= (epilogue == LinearEpilogue::None ? 3U : 1U); ++segments) {
                const bool gateUp = epilogue == LinearEpilogue::GateUp;
                const Projection p = blockProjection(n, k, segments, format), gate = blockProjection(n, k, 1, format);
                const auto plan = [&](const Linear &l, uint32_t width, uint32_t rows) {
                  const Projection up = blockProjection(width, k, segments, format),
                                   g = blockProjection(width, k, 1, format);
                  return l.plan({{width, k}, rows, epilogue}, up, gateUp ? &g : nullptr);
                };
                // One configuration at every batch width, whose split depends on the grid a core alone.
                const bool registers = family == 9;
                std::optional<LinearConfig> first;
                for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
                  const uint32_t rows = lanes * 8;
                  const LinearPlan other = plan(linear, n, rows);
                  const LinearConfig c = other.configuration();
                  const uint32_t s = c.splits;
                  require(c.tile == (registers ? LinearTile::GgufRegister : LinearTile::GgufMatrix) &&
                              (!first || c == *first) && !c.oneGateUpPass &&
                              other.input() == (registers ? LinearInput::Table16 : LinearInput::Plain) &&
                              other.storageRows() == (registers ? rows : matrixStorageRows(rows)),
                          "GGUF decode plan depends on the batch width");
                  require(s >= 1 && s <= (registers ? 16U : 8U) && (s & (s - 1)) == 0 &&
                              (s == 1 || (registers ? k / s >= 256 : k / s >= 512 && (k / 32) % s == 0)),
                          "GGUF decode partition below the kernel floor");
                  if (!first) first = c;
                }
                if (cores)
                  for (const uint32_t rows : {8U, 32U}) {
                    const LinearConfig at = plan(linear, n, rows).configuration();
                    require(plan(twice, 2 * n, rows).configuration() == at,
                            "GGUF decode plan depends on more than the grid per core");
                    require(plan(more, n, rows).configuration().splits >= at.splits,
                            "GGUF split count falls with more cores");
                    require(plan(linear, 2 * n, rows).configuration().splits <= at.splits,
                            "GGUF split count rises with the width");
                  }
                const LinearScratchSize bound = linear.scratchSize({n, k}, kMaximumDecodeTileRows);
                for (const uint32_t rows : {8U, 16U, 24U, 32U}) {
                  const LinearScratchSize need =
                      linear.plan({{n, k}, rows, epilogue}, p, gateUp ? &gate : nullptr)
                          .scratchSize();
                  require(bound.input >= need.input && bound.sums >= need.sums &&
                              bound.partials >= need.partials && bound.counters >= need.counters,
                          "GGUF decode arena bound below a plan");
                }
              }
    }
  // Once a chunk takes the accelerator, longer chunks, fewer cores and lighter rows keep it.
  constexpr std::array<uint32_t, 3> kByWork{GGUF_FMT_BF16, QuantizedSegment::kFloat32, GGUF_FMT_AF8G64};
  for (uint32_t cores = 1; cores <= 128; ++cores)
    for (const uint32_t n : {16U, 64U, 256U, 1024U})
      for (size_t w = 0; w < kByWork.size(); ++w) {
        const uint32_t format = kByWork[w];
        for (const uint32_t family : {10U, 11U}) {
          const Linear linear = gpu(family, cores), more = gpu(family, cores + 1);
          bool accelerator = false;
          for (uint32_t rows = 1; rows <= 2048; ++rows) {
            const bool now = floatTile(linear, rows, n, format) == FloatTile::NeuralAccelerator;
            require((!accelerator || now) && (!now || rows >= 16) &&
                        (floatTile(more, rows, n, format) == FloatTile::Simdgroup || now) &&
                        (!now || !w || floatTile(linear, rows, n, kByWork[w - 1]) == FloatTile::NeuralAccelerator),
                    "GGUF float tile is not monotone in rows, cores and work");
            accelerator = now;
          }
        }
        require(floatTile(gpu(9, cores), 2048, n, format) == FloatTile::Simdgroup, "Apple9 GGUF float tile");
      }
}

// Plain for a dispatch without the constant.
uint32_t decodeEpilogue(const metal::ComputeDispatch &dispatch) {
  return dispatch.constants.size() > GGUF_CONSTANT_DECODE_EPILOGUE ? dispatch.constants[GGUF_CONSTANT_DECODE_EPILOGUE]
                                                                   : GGUF_DECODE_PLAIN;
}

metal::MetalBuffer allocate(metal::MetalBackend &backend, uint64_t bytes) {
  if (!bytes) return {};
  auto buffer = test::sharedBuffer(backend, bytes);
  std::memset(buffer.contents(), 0, bytes);
  return buffer;
}

// Planes of whole tiles, unwritten: encoding reads only their sizes.
QuantizedSegment segmentPlanes(metal::MetalBackend &backend, uint32_t format, uint32_t n, uint32_t k,
                               uint32_t offset = 0) {
  const QuantFormat &f = kQuantFormats[format];
  const uint64_t units = uint64_t{(n + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS} * (k / 32);
  QuantizedSegment s =
      QuantizedSegment::planes(format, n, k, allocate(backend, units * f.plane0_bytes),
                               allocate(backend, units * f.plane1_bytes),
                               allocate(backend, units / f.meta_groups * f.meta_bytes));
  s.columnOffset = offset;
  return s;
}

// The row groups lie side by side from row 0 to the plan's last row, within its storage rows; the most whole ones end
// on the last 16-row fragment, with two short ones at most.
void prefillRowGroups() {
  for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; ++rows) {
    const uint32_t most = gguf_prefill_most_whole_groups(rows);
    for (const uint32_t whole : {0U, most}) {
      const uint32_t groups = gguf_prefill_groups(rows, whole);
      uint32_t next = 0;
      for (uint32_t group = 0; group < groups; ++group) {
        require(gguf_prefill_group_row(group, whole) == next && next < rows, "a prefill plan's row groups leave or repeat rows");
        next += group < whole ? GGUF_PREFILL_GROUP_ROWS : GGUF_PREFILL_SHORT_ROWS;
      }
      require(next >= rows && next <= prefillStorageRows(rows), "a prefill plan's row groups end past its storage");
      if (whole == most)
        require(next == std::max(GGUF_PREFILL_SHORT_ROWS, matrixStorageRows(rows)) && groups - whole <= 2,
                "a prefill plan's fewest row groups compute a padding fragment");
    }
  }
}

// A threadgroup for each column tile and row group, or on the shared stage for each column tile and 128 rows; the cases
// hold either side of every bound.
void prefillDispatches(metal::MetalBackend &backend) {
  // Encoding reads no weight: one buffer, never written, holds every operand.
  const metal::MetalBuffer any = test::sharedBuffer(backend, uint64_t{192} << 20);
  struct Case final {
    uint32_t family, cores, format, rows, columns, k, whole, groups, walk;
    bool shared = false;
  };
  for (const Case &c : std::initializer_list<Case>{
           {10, 32, GGUF_FMT_Q4K, 2048, 17408, 5120, 42, 43, 2}, {10, 32, GGUF_FMT_Q4K, 144, 17408, 5120, 3, 3, 2},
           {10, 32, GGUF_FMT_Q4K, 160, 17408, 5120, 2, 4, 2}, {11, 12, GGUF_FMT_Q4K, 136, 5120, 17408, 3, 3, 2},
           {9, 10, GGUF_FMT_Q4K, 2048, 5120, 17408, 42, 43, 2}, {9, 10, GGUF_FMT_Q4K, 256, 2048, 4096, 4, 6, 2},
           // The hyper-connection down projection's five column tiles, short of 6 threadgroups a core and past them.
           {9, 10, GGUF_FMT_Q4K, 256, 320, 10240, 0, 8, 2}, {9, 10, GGUF_FMT_Q4K, 1024, 320, 10240, 20, 22, 2},
           // 16-bit weights ask the memory of an Apple9 GPU for 0.8 of what it delivers: two groups at a time, never shared.
           {9, 10, GGUF_FMT_BF16, 144, 17408, 5120, 3, 3, 2}, {9, 10, GGUF_FMT_BF16, 2048, 5120, 17408, 42, 43, 2},
           // Of a 32-core M5 Max for 2.4 times that: the shared stage past four groups; of a 16-core M5 Pro for 1.9.
           {10, 32, GGUF_FMT_BF16, 192, 5120, 17408, 4, 4, 4}, {10, 32, GGUF_FMT_BF16, 193, 5120, 17408, 3, 5, 2, true},
           {10, 32, GGUF_FMT_BF16, 896, 1024, 5120, 18, 19, 2}, {10, 32, GGUF_FMT_BF16, 897, 1024, 5120, 19, 19, 2, true},
           {10, 16, GGUF_FMT_BF16, 144, 17408, 5120, 3, 3, 3}, {10, 16, GGUF_FMT_BF16, 2048, 17408, 5120, 42, 43, 2},
           // Of a 12-core M6 for 2.7 times that: shared past one group, from six threadgroups a core.
           {11, 12, GGUF_FMT_F16, 48, 5120, 17408, 1, 1, 1}, {11, 12, GGUF_FMT_F16, 49, 5120, 17408, 0, 2, 2, true},
           {11, 12, GGUF_FMT_F16, 1792, 320, 10240, 36, 38, 2}, {11, 12, GGUF_FMT_F16, 1793, 320, 10240, 37, 38, 2, true},
           // 8-bit weights of an M6 for 1.4 times: shared past twice its tiles' groups, above 8192 bytes a row; of an
           // M5 Max for 1.2, 6-bit ones of the M6 for 1.03: their own stages at any K.
           {11, 12, GGUF_FMT_Q80, 96, 5120, 17408, 2, 2, 2}, {11, 12, GGUF_FMT_Q80, 97, 5120, 17408, 1, 3, 3, true},
           {11, 12, GGUF_FMT_Q80, 192, 5120, 17408, 4, 4, 2}, {11, 12, GGUF_FMT_Q80, 193, 5120, 17408, 3, 5, 2, true},
           {11, 12, GGUF_FMT_Q80, 2048, 5120, 8192, 42, 43, 2}, {11, 12, GGUF_FMT_Q80, 2048, 5120, 8256, 42, 43, 2, true},
           {10, 32, GGUF_FMT_Q80, 144, 5120, 17408, 3, 3, 3}, {10, 32, GGUF_FMT_Q80, 2048, 5120, 17408, 42, 43, 2},
           {11, 12, GGUF_FMT_Q6K, 144, 5120, 17408, 3, 3, 3}, {11, 12, GGUF_FMT_Q6K, 2048, 5120, 17408, 42, 43, 2}}) {
    DeviceCapabilities device = simulatedDevice(c.family, c.cores);
    device.memoryBytesPerSecond = DeviceCapabilities::classMemoryBytesPerSecond(device.gpuClass(), c.cores);
    const Linear linear(device, Int8Activations::On, StepKind::Prefill);
    const Projection p(c.columns, c.k,
                       BlockWeights{{QuantizedSegment::planes(c.format, c.columns, c.k, any, any, any)}});
    const uint32_t columnTiles = c.columns / GGUF_TILE_COLUMNS;
    for (const auto &[epilogue, suffix] :
         {std::pair{LinearEpilogue::None, "_a"}, {LinearEpilogue::Residual, "_r"}, {LinearEpilogue::UpWithGate, "_g"},
          {LinearEpilogue::ClampedSquare, "_c"}}) {
      const LinearPlan plan =
          Linear::plan({{c.columns, c.k}, c.rows, epilogue}, {.tile = LinearTile::GgufPrefill}, FloatOutput::BFloat16);
      metal::CommandGraph graph;
      (void)linear.add(graph, {.input = any, .output = any, .residual = any, .gateScratch = any}, p, plan);
      require(graph.dispatches().size() == 1, "a prefill projection of one format is not one dispatch");
      const metal::ComputeDispatch &dispatch = graph.dispatches()[0];
      const auto &params = *static_cast<const GgufPrefillParams *>(dispatch.bytes.front().data);
      const std::string kernel = std::string("gguf_prefill_") + (c.shared ? "shared_" : "") + kQuantFormats[c.format].name + suffix;
      const bool grid = c.shared ? dispatch.threadgroups.x == (c.rows + 127) / 128 && dispatch.threadgroups.y == columnTiles &&
                                       dispatch.threadsPerThreadgroup.x == GGUF_PREFILL_SHARED_THREADS
                                 : dispatch.threadgroups.x == columnTiles * c.groups && dispatch.threadgroups.y == 1 &&
                                       dispatch.threadsPerThreadgroup.x == GGUF_STAGED_THREADS;
      if (dispatch.pipelineName != kernel || !grid || params.whole_groups != c.whole || params.walk != c.walk ||
          params.plane_input_size != c.k)
        broke("a prefill dispatch does not run its plan's row groups", c.family, c.cores, plan.workload());
    }
  }
  // One dispatch, the heaviest first; with an epilogue, into fp32 rows, on the shared stage, on Apple9 or for more than
  // kWholeProjectionRows rows one a format.
  const auto fused = [&](uint32_t family, uint32_t cores, uint32_t rows, std::array<uint32_t, 3> formats,
                         LinearEpilogue epilogue, FloatOutput destination, bool runs = true) {
    DeviceCapabilities device = simulatedDevice(family, cores);
    device.memoryBytesPerSecond = DeviceCapabilities::classMemoryBytesPerSecond(device.gpuClass(), cores);
    const Linear linear(device, Int8Activations::On, StepKind::Prefill);
    BlockWeights weights;
    for (const uint32_t format : formats) {
      const uint32_t offset = uint32_t(weights.segments.size()) * 5120;
      weights.segments.push_back(QuantizedSegment::planes(format, 5120, 5120, any, any, any));
      weights.segments.back().columnOffset = offset;
    }
    Projection p(15360, 5120, std::move(weights));
    p.destination = destination;
    metal::CommandGraph graph;
    if (!runs) graph.prepareAlternates();
    (void)linear.add(graph, {.input = any, .output = any, .residual = any, .gateScratch = any}, p,
                     Linear::plan({{15360, 5120}, rows, epilogue}, {.tile = LinearTile::GgufPrefill}, destination));
    return graph;
  };
  for (const auto &[formats, rows, whole, groups, walk] :
       {std::tuple{std::array<uint32_t, 3>{GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q6K}, 128U, 2U, 3U, 2U},
        {{GGUF_FMT_Q4K, GGUF_FMT_Q80, GGUF_FMT_Q4K}, 128U, 2U, 3U, 3U},
        {{GGUF_FMT_Q6K, GGUF_FMT_Q5K, GGUF_FMT_Q4K}, 96U, 2U, 2U, 2U}}) {
    const metal::CommandGraph graph = fused(10, 32, rows, formats, LinearEpilogue::None, FloatOutput::BFloat16);
    const auto dispatches = graph.dispatches();
    require(dispatches.size() == 1 && dispatches[0].pipelineName == "gguf_prefill_fused" &&
                dispatches[0].threadgroups.x == 240 * groups && dispatches[0].threadsPerThreadgroup.x == GGUF_STAGED_THREADS,
            "segments of several formats are not one prefill dispatch over their columns");
    const auto &params = *static_cast<const GgufPrefillFusedParams *>(dispatches[0].bytes.front().data);
    std::array<uint32_t, 3> sorted = formats;
    std::sort(sorted.begin(), sorted.end());
    const uint32_t distinct = uint32_t(std::unique(sorted.begin(), sorted.end()) - sorted.begin());
    std::fill(sorted.begin() + distinct, sorted.end(), sorted[distinct - 1]);
    const auto heaviest = std::max_element(formats.begin(), formats.end(), [](uint32_t a, uint32_t b) {
      return quant_plane_bytes(a) < quant_plane_bytes(b);
    });
    require(params.rows == rows && params.whole_groups == whole && params.walk == walk && params.fmt[0] == *heaviest &&
                params.offset[0] == uint32_t(heaviest - formats.begin()) * 5120 &&
                std::ranges::equal(dispatches[0].constants, sorted),
            "a fused prefill dispatch does not hold its segments, their formats or their row groups");
  }
  const std::array<uint32_t, 3> mixed{GGUF_FMT_Q4K, GGUF_FMT_Q4K, GGUF_FMT_Q6K};
  require(fused(10, 32, 128, mixed, LinearEpilogue::Residual, FloatOutput::BFloat16).dispatches().size() == 2 &&
              fused(10, 32, 128, mixed, LinearEpilogue::None, FloatOutput::Float32).dispatches().size() == 2,
          "the fused prefill kernel took an epilogue or fp32 rows, which it does not write");
  require(fused(10, 32, kWholeProjectionRows + 1, mixed, LinearEpilogue::None, FloatOutput::BFloat16)
                  .dispatches().size() == 2,
          "the segments of a long chunk are not a dispatch per format");
  const metal::CommandGraph onApple9 = fused(9, 10, 128, mixed, LinearEpilogue::None, FloatOutput::BFloat16);
  const auto apple9 = onApple9.dispatches();
  require(apple9.size() == 2 && apple9[0].pipelineName == "gguf_prefill_q4k_a" && apple9[1].pipelineName == "gguf_prefill_q6k_a",
          "Apple9 runs several formats in one prefill dispatch");
  const std::array<uint32_t, 3> sharing{GGUF_FMT_Q4K, GGUF_FMT_BF16, GGUF_FMT_Q4K};
  const metal::CommandGraph apart = fused(11, 12, 128, sharing, LinearEpilogue::None, FloatOutput::BFloat16);
  const auto shared = apart.dispatches();
  require(shared.size() == 2 && shared[1].pipelineName == "gguf_prefill_shared_bf16_a",
          "a format that runs on the shared stage was fused with the others");
  // A graph of those rows that never runs names what fewer rows run too: the one dispatch, and that format's own stages.
  std::vector<std::string> named;
  const metal::CommandGraph unrun = fused(11, 12, 256, sharing, LinearEpilogue::None, FloatOutput::BFloat16, false);
  for (const metal::ComputeDispatch &dispatch : unrun.dispatches())
    named.emplace_back(dispatch.pipelineName);
  require(named == std::vector<std::string>{"gguf_prefill_fused", "gguf_prefill_q4k_a", "gguf_prefill_shared_bf16_a",
                                            "gguf_prefill_bf16_a"},
          "a graph that never runs does not name the kernels of fewer rows of a projection on the shared stage");
}

// The walk, the K splits and the stacked row tiles that each dispatch binds and runs. The cases pin both rules on
// either side of each bound; every dispatch of theirs on seven devices takes the rules'.
void int8PrefillStacks(metal::MetalBackend &backend) {
  // Encoding reads no weight: one buffer, never written, holds every operand.
  const metal::MetalBuffer any = test::sharedBuffer(backend, uint64_t{128} << 20);
  struct Device final {
    uint32_t family, cores;
  };
  const auto dispatched = [&](Device device, uint32_t rows, uint32_t columns, uint32_t k, uint32_t format) {
    const Linear linear = gpu(device.family, device.cores);
    const bool uniform = format == GGUF_FMT_Q4K_UNIFORM;
    const uint32_t stored = uniform ? GGUF_FMT_Q4K : format;
    const bool second = kQuantFormats[stored].plane1_bytes;
    QuantizedSegment segment =
        QuantizedSegment::planes(stored, columns, k, any, second ? any : metal::MetalBuffer{}, any);
    if (uniform) segment.codes = QuantizedSegment::Codes::Uniform;
    const Projection p(columns, k, BlockWeights{{segment}});
    const uint32_t splits = linear.plan(p, rows).configuration().splits;
    const LinearPlan plan = Linear::plan({{columns, k}, rows}, {.tile = LinearTile::GgufPrefillInt8, .splits = splits},
                                         FloatOutput::BFloat16);
    metal::CommandGraph graph;
    (void)linear.add(graph, {.input = any, .output = any, .scratch = {any, any, {}, {}}}, p, plan);
    require(graph.dispatches().size() == 2, "an int8 prefill chunk is not a quantization and a GEMM");
    const metal::ComputeDispatch &gemm = graph.dispatches()[1];
    const auto &params = *static_cast<const GgufPrefillInt8Params *>(gemm.bytes.front().data);
    const uint32_t walk = params.walk, stack = params.stack,
                   rowTiles = (rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
    const auto threadgroup = int8PrefillThreadgroup(linear.calibration(), rows, columns, k, format, splits);
    require(stack == threadgroup.stack &&
                walk == std::max(int8PrefillWalk(linear.calibration(), rows, k, format), stack),
            "an int8 prefill dispatch does not take the walk and the stack its rules pick");
    // The tile of looked-up codes alone takes the constant, which Apple11 leaves off.
    const uint32_t ahead = device.family == 10;
    const uint32_t teams = device.family == 10 && quant_prefill_int8_team_format(format);
    require(gemm.constants == (quant_prefill_int8_stage_format(format)
                                   ? std::vector<uint32_t>{0, 0, 0, 0, 0, ahead}
                                   : std::vector<uint32_t>{0, 0, 0, 0, 0, 0, splits, 0, teams}),
            "an int8 prefill dispatch does not read ahead where its tile gains, or split K as its plan does");
    if (quant_prefill_int8_stage_format(format)) return std::tuple{stack, walk, splits};
    const bool bytes = quant_prefill_int8_byte_format(format);
    require(bytes || walk % stack == 0 || rowTiles == stack, "an int8 prefill walk splits a stack");
    require(rowTiles % walk <= 8 || rowTiles % walk >= 16, "an int8 prefill walk ends on a block of 9 to 15 row tiles");
    const uint64_t simdgroups = gemm.threadsPerThreadgroup.x / 32,
                   tiles = uint64_t{(rowTiles + stack - 1) / stack * stack} * (columns / 32),
                   groups = tiles * splits / simdgroups, width = teams ? groups : GGUF_PREFILL_INT8_GRID;
    require(simdgroups == stack * threadgroup.across * splits && tiles % (stack * threadgroup.across) == 0 &&
                (bytes || rowTiles % stack == 0) && gemm.threadgroups.x == width &&
                gemm.threadgroups.y == (groups + width - 1) / width,
            "an int8 prefill dispatch's threadgroups do not hold the chunk's tiles once, a simdgroup a split each");
    return std::tuple{stack, walk, splits};
  };
  constexpr Device kM5Max{10, 32}, kM5Max40{10, 40}, kM5Pro{10, 16}, kM6{11, 12};
  struct Case final {
    Device device;
    uint32_t rows, columns, k, format, stack, walk, splits = 1;
  };
  for (const Case &c : std::initializer_list<Case>{
           // The 27B's af4g64 gate/up on the M5 Max, 17 threadgroups a core: 3, 5 and 7 row tiles whole, others not.
           {kM5Max, 65, 17408, 5120, GGUF_FMT_AF4G64, 3, 8}, {kM5Max, 96, 17408, 5120, GGUF_FMT_AF4G64, 3, 8},
           {kM5Max, 160, 17408, 5120, GGUF_FMT_AF4G64, 5, 8}, {kM5Max, 224, 17408, 5120, GGUF_FMT_AF4G64, 7, 8},
           {kM5Max, 97, 17408, 5120, GGUF_FMT_AF4G64, 1, 8}, {kM5Max, 192, 17408, 5120, GGUF_FMT_AF4G64, 1, 8},
           {kM5Max, 288, 17408, 5120, GGUF_FMT_AF4G64, 1, 8}, {kM5Max, 2048, 17408, 5120, GGUF_FMT_AF4G64, 1, 8},
           {kM5Max, 96, 17408, 5120, GGUF_FMT_AF5G64, 3, 8}, {kM5Max, 2048, 17408, 5120, GGUF_FMT_AF5G64, 1, 8},
           // 12 threadgroups a core, and a column tile short of it.
           {kM5Max, 96, 12288, 5120, GGUF_FMT_AF4G64, 3, 8}, {kM5Max, 96, 12224, 5120, GGUF_FMT_AF4G64, 1, 8},
           {kM5Max40, 96, 17408, 5120, GGUF_FMT_AF4G64, 3, 8}, {kM5Max40, 96, 12288, 5120, GGUF_FMT_AF4G64, 1, 8},
           // Its down projection, by the weights a core. Apple11 walks 32, but not with 9 to 15 in the last block.
           {kM5Max, 96, 5120, 17408, GGUF_FMT_AF4G64, 1, 8}, {kM5Pro, 96, 5120, 17408, GGUF_FMT_AF4G64, 3, 8},
           {kM6, 96, 5120, 17408, GGUF_FMT_AF4G64, 3, 32}, {{11, 20}, 160, 5120, 17408, GGUF_FMT_AF4G64, 5, 32},
           {{11, 24}, 160, 5120, 17408, GGUF_FMT_AF4G64, 1, 32}, {kM6, 288, 5120, 17408, GGUF_FMT_AF4G64, 1, 8},
           {kM6, 512, 5120, 17408, GGUF_FMT_AF4G64, 2, 32}, {kM6, 2048, 17408, 5120, GGUF_FMT_AF5G64, 2, 32},
           {kM6, 800, 5120, 17408, GGUF_FMT_AF4G64, 1, 32}, {kM5Max, 512, 5120, 17408, GGUF_FMT_AF4G64, 1, 8},
           {kM6, 2048, 6656, 19968, GGUF_FMT_IQ3XXS, 8, 8}, {kM6, 2048, 2048, 2048, GGUF_FMT_AF4G64, 1, 4},
           // K split four ways below 13 simdgroups a core, two below 26, a deep one below 44, of uniform Q4_K.
           {kM5Max, 224, 5120, 17408, GGUF_FMT_Q4K_UNIFORM, 1, 8, 2}, {kM6, 96, 4096, 6656, GGUF_FMT_Q4K_UNIFORM, 1, 32},
           {kM5Max, 256, 5120, 17408, GGUF_FMT_Q4K_UNIFORM, 2, 8, 2},
           {kM5Max, 96, 4096, 6656, GGUF_FMT_Q4K_UNIFORM, 1, 8, 4},
           {kM5Max, 192, 4096, 6656, GGUF_FMT_Q4K_UNIFORM, 2, 8, 2},
           {kM5Max, 224, 4096, 6656, GGUF_FMT_Q4K_UNIFORM, 1, 8},
           {kM5Pro, 160, 5120, 17408, GGUF_FMT_Q4K_UNIFORM, 5, 8},
           // Codes of whole bytes: up to 4 row tiles, a chunk's spread evenly, on walks of 8 on any shape and GPU.
           {kM5Max, 65, 12288, 2048, GGUF_FMT_Q80, 3, 8}, {kM5Max, 128, 12288, 2048, GGUF_FMT_Q80, 4, 8},
           {kM5Max, 160, 12288, 2048, GGUF_FMT_Q80, 3, 8}, {kM5Max, 288, 12288, 2048, GGUF_FMT_Q80, 3, 8},
           {kM5Max, 2048, 12288, 2048, GGUF_FMT_Q80, 4, 8}, {kM5Max, 2048, 2048, 4096, GGUF_FMT_AF8G64, 4, 8},
           {kM6, 512, 5120, 17408, GGUF_FMT_Q80, 4, 8}, {kM6, 160, 5120, 17408, GGUF_FMT_AF8G64, 3, 8},
           // Looked-up codes: all of a short chunk's row tiles, and 9 and 17 in threadgroups of 5 and of 6.
           {kM5Max, 2048, 6656, 19968, GGUF_FMT_IQ3XXS, 8, 8}, {kM5Max, 96, 6656, 19968, GGUF_FMT_IQ3XXS, 3, 8},
           {kM5Max, 288, 19968, 6656, GGUF_FMT_IQ3XXS, 5, 8}, {kM5Max, 544, 19968, 6656, GGUF_FMT_IQ4XS, 6, 8}}) {
    const auto [stack, walk, splits] = dispatched(c.device, c.rows, c.columns, c.k, c.format);
    if (stack != c.stack || walk != c.walk || splits != c.splits)
      throw std::runtime_error("an int8 prefill chunk of " + std::to_string(c.rows) + " rows by " +
                               std::to_string(c.columns) + " columns of " + std::to_string(c.k) + " inputs stacks " +
                               std::to_string(stack) + " row tiles, walks " + std::to_string(walk) + " and splits " +
                               std::to_string(splits) + " ways on " +
                               std::to_string(c.device.cores) + " cores of family " + std::to_string(c.device.family) +
                               ", not " + std::to_string(c.stack) + " and " + std::to_string(c.walk));
  }
  for (const Device device : {kM6, kM5Pro, Device{10, 20}, kM5Max, kM5Max40, Device{10, 80}, Device{11, 24}})
    for (const auto [columns, k] : std::initializer_list<std::pair<uint32_t, uint32_t>>{
             {17408, 5120}, {16640, 5120}, {5120, 17408}, {5120, 6144}, {12288, 2048}, {2048, 4096}, {3072, 2304}})
      for (const uint32_t format :
           {GGUF_FMT_AF4G64, GGUF_FMT_AF5G64, GGUF_FMT_AF8G64, GGUF_FMT_Q80, GGUF_FMT_Q4K_UNIFORM})
        for (uint32_t rows = 65; rows <= SPLASH_PREFILL_TOKEN_BUDGET; rows += rows < 400 ? 31 : 211)
          (void)dispatched(device, rows, columns, k, format);
}

// Only the projection can reject what does not fit it: it dispatches as the plan's matrix, with every buffer it needs.
void ggufProjectionMatrix(metal::MetalBackend &backend) {
  const Linear linear = gpu(10, 16);
  const auto segment = [&](uint32_t n, uint32_t offset) {
    return segmentPlanes(backend, GGUF_FMT_Q4K, n, 17408, offset);
  };
  const Projection matching(5120, 17408, BlockWeights{{segment(5120, 0)}});
  const LinearPlan plan = linear.plan({{5120, 17408}, 8}, matching);
  const uint64_t rows = plan.storageRows();
  const LinearScratchSize scratch = plan.scratchSize();
  const LinearBuffers buffers{
      .input = allocate(backend, rows * 17408 * 2),
      .output = allocate(backend, rows * 5120 * 2),
      .gateScratch = allocate(backend, plan.gateScratchBytes()),
      .scratch = {allocate(backend, scratch.input), allocate(backend, scratch.sums),
                  allocate(backend, scratch.partials), allocate(backend, scratch.counters)}};
  {
    metal::CommandGraph graph;
    (void)linear.add(graph, buffers, matching, plan);
    require(graph.dispatches().size() == 1, "the matching block projection did not encode its dispatch");
  }
  // On 12 Apple11 cores 192 rows at once, 80, whose last group runs one fragment, in pairs, and 193 in blocks of four.
  for (const auto [walkedRows, walk] : {std::pair{192U, 0U}, {80U, 2U}, {193U, 4U}}) {
    const Linear step = gpu(11, 12, StepKind::Decode);
    const LinearPlan walked = Linear::plan({{5120, 17408}, walkedRows}, {.tile = LinearTile::GgufMatrix},
                                           FloatOutput::BFloat16);
    const LinearBuffers wide{.input = allocate(backend, uint64_t{walked.storageRows()} * 17408 * 2),
                             .output = allocate(backend, uint64_t{walked.storageRows()} * 5120 * 2)};
    metal::CommandGraph graph;
    (void)step.add(graph, wide, matching, walked);
    require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == "gguf_matrix_a_w32" &&
                static_cast<const GgufMatrixParams *>(graph.dispatches()[0].bytes.front().data)->walk == walk,
            "a matrix plan of " + std::to_string(walkedRows) + " rows encodes another walk than its law's");
  }
  // A family of pairs lanes refuses the tiles compiled for quads with nothing encoded.
  for (const LinearTile tile : {LinearTile::GgufPrefillInt8, LinearTile::GgufMatrixInt8, LinearTile::GgufMatrix}) {
    const LinearPlan quads = Linear::plan({{5120, 17408}, 8}, {.tile = tile}, FloatOutput::BFloat16);
    const LinearScratchSize size = quads.scratchSize();
    const LinearBuffers held{.input = allocate(backend, uint64_t{quads.storageRows()} * 17408 * 2),
                             .output = allocate(backend, uint64_t{quads.storageRows()} * 5120 * 2),
                             .scratch = {.input = allocate(backend, size.input), .sums = allocate(backend, size.sums)}};
    metal::CommandGraph graph;
    rejects([&] { (void)gpu(9, 10).add(graph, held, matching, quads); }, "this GPU family's matmul lanes",
            "a family of pairs lanes ran a tile of quads");
    require(graph.empty(), "a refused plan encoded a dispatch");
  }
  // The padding past a projection's segments is part of it, not room for a narrower plan.
  for (const auto &[projection, refusal] :
       {std::pair{Projection(5376, 17408, BlockWeights{{segment(5120, 0)}}), "block projection does not match plan"},
        std::pair{Projection(5120, 17408, BlockWeights{{segment(5088, 0), segment(32, 5088)}}),
                  "block segments do not fill whole column tiles"}}) {
    metal::CommandGraph graph;
    rejects([&] { (void)linear.add(graph, buffers, projection, plan); }, refusal,
            "a block projection that is not the plan's tiles was accepted");
    require(graph.empty(), "a block projection that is not the plan's tiles encoded a dispatch");
  }
  // The fused kernels have no fp32 instance, so several tensors take a dispatch each.
  Projection head = matching, fused(5120, 17408, BlockWeights{{segment(2560, 0), segment(2560, 2560)}});
  head.destination = fused.destination = FloatOutput::Float32;
  const LinearPlan fp32 = linear.plan({{5120, 17408}, 8}, head);
  LinearBuffers fp32Buffers = buffers;
  fp32Buffers.output = allocate(backend, rows * 5120 * sizeof(float));
  metal::CommandGraph graph;
  rejects([&] { (void)linear.add(graph, buffers, head, fp32); }, "projection output buffer holds",
          "fp32 rows were written into a bf16 output");
  require(graph.empty(), "an invalid fp32 block projection encoded a dispatch");
  (void)linear.add(graph, fp32Buffers, head, fp32);
  require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == "gguf_matrix_a_f32_m16",
          "the fp32 block projection did not encode its fp32 kernel (" +
              (graph.dispatches().empty() ? std::string("none") : std::string(graph.dispatches()[0].pipelineName)) + ")");
  for (const LinearConfig config : {LinearConfig{.tile = LinearTile::GgufStaged}, {.tile = LinearTile::GgufRegister}}) {
    const LinearPlan plan = Linear::plan({{5120, 17408}, 8}, config, FloatOutput::Float32);
    const LinearScratchSize size = plan.scratchSize();
    LinearBuffers tensors = fp32Buffers;
    tensors.scratch = {allocate(backend, size.input), allocate(backend, size.sums), allocate(backend, size.partials),
                       allocate(backend, size.counters)};
    metal::CommandGraph each;
    (void)linear.add(each, tensors, fused, plan);
    const bool staged = config.tile == LinearTile::GgufStaged;
    const std::string kernel = staged ? "gguf_decode_q4k_s1" : "gguf_decode_sg_q4k_l1";
    std::vector<uint32_t> offsets;
    for (const metal::ComputeDispatch &dispatch : each.dispatches())
      if (dispatch.pipelineName == kernel && decodeEpilogue(dispatch) == GGUF_DECODE_FLOAT32)
        offsets.push_back(static_cast<const GgufDecodeParams *>(dispatch.bytes.front().data)->out_offset);
    require(offsets == std::vector<uint32_t>{0, 2560},
            "an fp32 projection of two tensors did not run " + kernel + " into each one's columns");
  }
  // What each dispatch of one tensor stores is its pipeline's constant on both decode tiles.
  const Projection up(5120, 17408, BlockWeights{{segment(5120, 0)}});
  const auto bound = [&](const LinearPlan &each) {
    const LinearScratchSize size = each.scratchSize();
    LinearBuffers tensors = buffers;
    tensors.residual = allocate(backend, uint64_t{each.storageRows()} * 5120 * 2);
    tensors.gateScratch = allocate(backend, each.gateScratchBytes());
    tensors.scratch = {allocate(backend, size.input), allocate(backend, size.sums), allocate(backend, size.partials),
                       allocate(backend, size.counters)};
    return tensors;
  };
  for (const LinearTile tile : {LinearTile::GgufStaged, LinearTile::GgufRegister})
    for (const auto &[epilogue, stores] :
         {std::pair{LinearEpilogue::None, std::vector<uint32_t>{GGUF_DECODE_PLAIN}},
          {LinearEpilogue::Residual, {GGUF_DECODE_RESIDUAL}},
          {LinearEpilogue::ClampedSquare, {GGUF_DECODE_CLAMPED_SQUARE}},
          {LinearEpilogue::GateUp, {GGUF_DECODE_PLAIN, GGUF_DECODE_UP_WITH_GATE}}}) {
      const LinearPlan each = Linear::plan({{5120, 17408}, 8, epilogue}, {.tile = tile}, FloatOutput::BFloat16);
      metal::CommandGraph graph;
      (void)linear.add(graph, bound(each), up, each, epilogue == LinearEpilogue::GateUp ? &matching : nullptr);
      std::vector<uint32_t> constants;
      for (const metal::ComputeDispatch &dispatch : graph.dispatches())
        if (dispatch.pipelineName.starts_with("gguf_decode_")) constants.push_back(decodeEpilogue(dispatch));
      require(constants == stores, std::string(tile == LinearTile::GgufStaged ? "staged" : "register") +
                                       " dispatches of epilogue " + std::to_string(unsigned(epilogue)) +
                                       " do not store what it asks");
    }
  // A dispatch of several tensors holds their formats alone, each once and ascending, the last repeated to three.
  const Projection mixed(5120, 17408,
                         BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q80, 4096, 17408, 0),
                                       segmentPlanes(backend, GGUF_FMT_Q4K, 768, 17408, 4096),
                                       segmentPlanes(backend, GGUF_FMT_Q4K, 256, 17408, 4864)}});
  for (const auto &[tile, kernel] : {std::pair{LinearTile::GgufStaged, std::string("gguf_decode_fused_s1")},
                                     {LinearTile::GgufRegister, "gguf_decode_sg_fused_l1"}}) {
    const LinearPlan each = Linear::plan({{5120, 17408}, 8}, {.tile = tile}, FloatOutput::BFloat16);
    metal::CommandGraph graph;
    (void)linear.add(graph, bound(each), mixed, each);
    const metal::ComputeDispatch &fused = graph.dispatches()[graph.dispatches().size() - 1];
    require(fused.pipelineName == kernel &&
                std::ranges::equal(std::span(fused.constants).first(3), std::array{GGUF_FMT_Q4K, GGUF_FMT_Q80, GGUF_FMT_Q80}),
            kernel + " does not hold its dispatch's formats alone");
  }
  // One plan on the matrix or prefill tile, on Apple9 row groups of the staged tile.
  for (const auto &[family, cores, headRows, kernels, storage] :
       {std::tuple{9U, 16U, 66U, std::vector<std::string>{"gguf_decode_q4k_s1"}, 72U},
        {9U, 16U, 100U, {"gguf_decode_q4k_s2"}, 112U},
        {10U, 16U, 40U, {"gguf_matrix_a_f32_w32"}, 64U}, {10U, 16U, 66U, {"gguf_matrix_a_f32_w32"}, 96U},
        {10U, 4U, 66U, {"gguf_prefill_q4k_a_f32"}, 96U}, {10U, 4U, 128U, {"gguf_prefill_q4k_a_f32"}, 128U},
        {10U, 16U, 200U, {"gguf_prefill_q4k_a_f32"}, 224U}, {11U, 16U, 66U, {"gguf_matrix_a_f32_w32"}, 96U}}) {
    const Linear step = gpu(family, cores, StepKind::Decode);
    const LinearScratchSize size = step.scratchSize(head.shape(), headRows);
    const LinearBuffers tensors{
        .input = allocate(backend, uint64_t{storage} * 17408 * 2),
        .output = allocate(backend, uint64_t{storage} * 5120 * sizeof(float)),
        .scratch = {allocate(backend, size.input), allocate(backend, size.sums), allocate(backend, size.partials),
                    allocate(backend, size.counters)}};
    metal::CommandGraph graph;
    const LinearPlan plan = step.plan(head, headRows);
    (void)step.add(graph, tensors, head, plan);
    std::vector<std::string> ran;
    for (const metal::ComputeDispatch &dispatch : graph.dispatches()) {
      ran.emplace_back(dispatch.pipelineName);
      require(!ran.back().starts_with("gguf_decode_q4k_") || decodeEpilogue(dispatch) == GGUF_DECODE_FLOAT32,
              "a staged pass of a vocabulary head does not store fp32 rows");
    }
    const std::string what = "a vocabulary head of " + std::to_string(headRows) + " rows on Apple" + std::to_string(family);
    require(ran == kernels, what + " ran " + std::to_string(ran.size()) + " dispatches, the first " +
                                (ran.empty() ? "none" : ran.front()));
    require(step.storageRows(headRows, head.shape()) == storage && plan.input() == LinearInput::Plain,
            what + " reaches " + std::to_string(step.storageRows(headRows, head.shape())) +
                " rows of storage, not the " + std::to_string(storage) + " its plans store, or reads a table");
  }
}

// Only into scratch that holds it, else it is refused before anything is encoded; Plain runs the plain kernel.
void producerTableContract(metal::MetalBackend &backend) {
  constexpr uint32_t kLanes = 1, kRows = 8, kHidden = 5120;
  const NormWeights norm{allocate(backend, kHidden * 2)};
  const auto plainKernel = [](const metal::CommandGraph &graph, std::string_view kernel) {
    return graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == kernel;
  };
  {
    const metal::MetalBuffer rows = allocate(backend, kRows * kHidden * 2);
    metal::CommandGraph graph;
    rejects([&] { (void)Normalization::addRms(graph, rows, norm, rows, kHidden, kRows, {}, LinearInput::Table16); },
            "linear table buffer holds", "the norm wrote a table without scratch");
    require(graph.empty() &&
                Normalization::addRms(graph, rows, norm, rows, kHidden, kRows).layout == LinearInput::Plain &&
                plainKernel(graph, "norm_rms"),
            "the norm's table contract");
  }
  {
    const GdnShape shape{16, 32, 128, 8192, 12544};
    const uint64_t carried = 3 * uint64_t{shape.convolutionDimension} * 2,
                   recurrent = uint64_t{shape.valueHeads} * shape.headDimension * shape.headDimension * 4;
    const GdnStateStrides strides{carried, recurrent, carried, GdnStateFormat::Float32};
    // One allocation of the state and its tape, as a lane's cell holds them.
    const metal::MetalBuffer cell = allocate(backend, carried + recurrent + gdnTapeLayerBytes(shape));
    const metal::MetalBuffer state = backend.view(cell, 0, carried + recurrent),
                             tape = backend.view(cell, carried + recurrent, gdnTapeLayerBytes(shape));
    GdnDecodeBuffers buffers;
    buffers.packed = allocate(backend, kRows * shape.packedWidth * 2);
    buffers.convolutionWeights = allocate(backend, shape.convolutionDimension * 4 * 2);
    buffers.states = laneTable({std::span(&state, kLanes), std::span(&state, kLanes), std::span(&tape, kLanes),
                                std::span(&tape, kLanes)});
    const std::array<uint32_t, kLanes> paths{};
    buffers.pendingPaths = paths;
    buffers.laneRows = allocate(backend, kLanes * sizeof(SplashLaneRows));
    buffers.rows = buffers.laneCap = kRows;
    buffers.decayWeights = allocate(backend, shape.valueHeads * 4);
    buffers.timeBias = allocate(backend, shape.valueHeads * 2);
    buffers.mixerNorm = {allocate(backend, shape.headDimension * 2)};
    buffers.hidden = allocate(backend, kRows * shape.valueHeads * shape.headDimension * 2);
    buffers.tree = allocate(backend, kRows * sizeof(SplashTreeRow));
    metal::CommandGraph graph;
    rejects(
        [&] {
          (void)GDN::addDecode(graph, buffers, shape, 0, strides, GdnHeadOrder::Grouped, LinearInput::Table16);
        },
        "linear table buffer holds", "the GDN decode wrote a table without scratch");
    require(graph.empty() &&
                GDN::addDecode(graph, buffers, shape, 0, strides, GdnHeadOrder::Grouped, LinearInput::Plain)
                        .layout == LinearInput::Plain &&
                plainKernel(graph, "verify_gdn_fused_vh32"),
            "the GDN decode's table contract");
  }
  {
    // The 27B's attention, whose reduce writes the out-projection's rows.
    const kv::Layout layout{1, 4, 256};
    const metal::MetalBuffer packed = allocate(backend, kRows * (24 * 2 + 4 * 2) * 256 * 2);
    const metal::MetalBuffer queries = allocate(backend, 4 * 32 * 6 * 256 * 2);
    const metal::MetalBuffer hidden = allocate(backend, kRows * 24 * 256 * 2);
    const std::array lane{PagedAttention::chunkParams(0, kRows, 1)};
    const metal::MetalBuffer laneRows = allocate(backend, sizeof(SplashLaneRows));
    *static_cast<SplashLaneRows *>(laneRows.contents()) = {0, kRows};
    const AttentionRows rows{laneRows, kRows, {}, allocate(backend, sizeof(SplashAttentionSplits))};
    AttentionCalibration calibration = kApple10Attention;
    calibration.cores = 16;
    const AttentionPlan plan = PagedAttention::plan(lane, 24, layout, calibration, Int8Activations::Off,
                                                    PagedAttention::workspace(kv::kAttentionMaximumSplits, 24, layout),
                                                    StepKind::Decode);
    const metal::MetalBuffer partials = allocate(backend, plan.workspace().partialsBytes),
                             statistics = allocate(backend, plan.workspace().statisticsBytes);
    const LaneTable tables = laneTable({std::array{allocate(backend, sizeof(SplashKvPage))}});
    const std::array histories{AttentionHistory{{1, 0}}};
    const auto attend = [&](metal::CommandGraph &graph, LinearInput input) {
      return PagedAttention::addAttention(graph, plan, queries, partials, statistics, lane, tables, histories, rows,
                                          {packed, hidden, AttentionOutput::Every, {}, input});
    };
    metal::CommandGraph graph;
    rejects([&] { (void)attend(graph, LinearInput::Table16); }, "linear table buffer holds",
            "the attention reduce wrote a table without scratch");
    require(graph.empty() && attend(graph, LinearInput::Plain).layout == LinearInput::Plain &&
                graph.dispatches().size() == 2 && graph.dispatches()[1].pipelineName == "attention_reduce",
            "the attention reduce's table contract");
  }
}

// A rotated projection prepares its register table from the rotated rows, so it asks its producer for plain ones.
void rotatedRegisterInput(metal::MetalBackend &backend) {
  const Linear m3 = gpu(9, 40);
  Projection rotated = blockProjection(5120, 17408, 1, GGUF_FMT_PQ20);
  const Projection plain = rotated;
  rotated.rotation.signs = allocate(backend, 17408);
  const LinearScratch scratch{.input = allocate(backend, tableBytes(17408, 32)),
                              .sums = allocate(backend, tableSumsBytes(LinearInput::Table16, 17408, 32))};
  const NormWeights norm{allocate(backend, 17408 * 2)};
  const metal::MetalBuffer rows = allocate(backend, uint64_t{32} * 17408 * 2);
  for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
    const LinearPlan plan = m3.plan(rotated, lanes * SPLASH_DRAFT_QUERY_ROWS);
    require(plan.configuration().tile == LinearTile::GgufRegister && plan.input() == LinearInput::Plain &&
                m3.plan(plain, lanes * SPLASH_DRAFT_QUERY_ROWS).input() == LinearInput::Table16,
            "a rotated register plan's producer writes a table it discards");
    metal::CommandGraph graph;
    (void)Normalization::addRms(graph, rows, norm, rows, 17408, lanes * 8, scratch, plan.input());
    require(graph.dispatches().back().pipelineName.find("_table") == std::string::npos,
            "a rotated register plan's input norm wrote a table");
  }
}

// Off, the plans are the weights' unrotated twin's; on, those past the column tile's rows take the int8 tiles.
void decodeInt8Setting(metal::MetalBackend &backend) {
  constexpr uint32_t n = 8192, k = 5120;
  const Projection plain(n, k, BlockWeights{{segmentPlanes(backend, GGUF_FMT_PQ20, n, k)}});
  Projection rotated = plain;
  rotated.rotation.signs = allocate(backend, k);
  const Linear on = gpu(10, 16, StepKind::Decode), off(simulatedDevice(10, 16), Int8Activations::Off, StepKind::Decode);
  for (uint32_t rows = 1; rows <= SPLASH_MAXIMUM_STEP_ROWS; ++rows) {
    require(off.plan(rotated, rows).configuration() == off.plan(plain, rows).configuration(),
            "a rotated PQ2_0 projection in bf16 activations departed from the other formats' plans");
    require(on.plan(rotated, rows).configuration().decodeInt8 == (rows > GGUF_COLUMN_ROWS),
            "a rotated PQ2_0 decode plan of " + std::to_string(rows) + " rows took the wrong activations");
  }
}

// The precision line names the int8 decode tiles by the plans that took them: none at first, then decode's, then the
// short chunks' too.
void rotatedPrecisionClause(metal::MetalBackend &backend) {
  constexpr uint32_t n = 8192, k = 5120;
  Projection rotated(n, k, BlockWeights{{segmentPlanes(backend, GGUF_FMT_PQ20, n, k)}});
  rotated.rotation.signs = allocate(backend, k);
  const ExecutionPlans plans(simulatedDevice(10, 16), Int8Activations::On);
  const kv::Layout layout{1, 2, 256};
  const auto line = [&] { return plans.activationsDescription(layout, 8, 0, {}, {}); };
  require(line() == "auto, bf16 throughout for this model on this GPU", "a line named a path before a plan: " + line());
  require(plans.decodeLinear().plan(rotated, 16).configuration().decodeInt8 &&
              line() == "auto, int8 in rotated PQ2_0 projections in decode",
          "a decode plan's int8 tiles were not named in decode: " + line());
  require(!plans.linear().plan(rotated, 65).configuration().decodeInt8 &&
              line() == "auto, int8 in rotated PQ2_0 projections in decode",
          "a bf16 prefill chunk of 65 rows changed the line: " + line());
  require(plans.linear().plan(rotated, 64).configuration().decodeInt8 &&
              line() == "auto, int8 in rotated PQ2_0 projections in decode and prefill chunks of up to 64 rows",
          "a short prefill chunk's int8 tiles were not named: " + line());
}

// A plan in int8 activations over unrotated PQ2_0 weights is refused, not run in bf16.
void decodeInt8TakesRotation(metal::MetalBackend &backend) {
  constexpr uint32_t n = 256, k = 2048;
  const Projection plain(n, k, BlockWeights{{segmentPlanes(backend, GGUF_FMT_PQ20, n, k)}});
  const LinearPlan plan = Linear::plan({{n, k}, 8, LinearEpilogue::None},
                                       {.tile = LinearTile::GgufStaged, .decodeInt8 = true},
                                       FloatOutput::BFloat16);
  const LinearBuffers buffers{.input = allocate(backend, uint64_t{16} * k * 2),
                              .output = allocate(backend, uint64_t{16} * n * 2)};
  metal::CommandGraph graph;
  rejects([&] { (void)gpu(10, 16).add(graph, buffers, plain, plan); },
          "only a rotated PQ2_0 projection takes int8 activations", "an unrotated projection took int8 activations");
  require(graph.empty(), "a refused int8 plan encoded a dispatch");
}

// Each buffer that only a block projection's dispatches reach, at its extent and refused one element short.
void blockExtents(metal::MetalBackend &backend) {
  const Linear linear = gpu(10, 16);
  constexpr uint32_t n = 256, k = 2048;
  Projection rotated(n, k, BlockWeights{{segmentPlanes(backend, GGUF_FMT_PQ20, n, k)}});
  rotated.rotation.signs = allocate(backend, k);
  const LinearPlan plan = linear.plan(rotated, 8);
  const uint64_t rows = plan.storageRows();
  const LinearScratchSize scratch = plan.scratchSize();
  const LinearBuffers buffers{.input = allocate(backend, rows * k * 2),
                              .output = allocate(backend, rows * n * 2),
                              .scratch = {allocate(backend, scratch.input), allocate(backend, scratch.sums),
                                          allocate(backend, scratch.partials), allocate(backend, scratch.counters),
                                          allocate(backend, rows * k * 2)}};
  requireExtent(backend, rotated.rotation.signs, k, 1, "rotation sign",
                [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                  Projection changed = rotated;
                  changed.rotation.signs = view;
                  (void)linear.add(graph, buffers, changed, plan);
                });
  requireExtent(backend, buffers.scratch.rotated, rows * k * 2, 2, "projection rotated input",
                [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                  LinearBuffers changed = buffers;
                  changed.scratch.rotated = view;
                  (void)linear.add(graph, changed, rotated, plan);
                });

  constexpr uint32_t floatRows = 37, floatColumns = 64, outStride = 512, outOffset = 128;
  const QuantizedSegment weights =
      QuantizedSegment::floats(floatColumns, k, allocate(backend, uint64_t{floatColumns} * k * 4));
  const metal::MetalBuffer input = allocate(backend, uint64_t{floatRows} * k * 2),
                           output = allocate(backend, uint64_t{floatRows} * outStride * 4);
  const auto project = [&](metal::CommandGraph &graph, const metal::MetalBuffer &rowsIn,
                           const QuantizedSegment &segment, const metal::MetalBuffer &rowsOut) {
    addGgufFloat(graph, rowsIn, segment, rowsOut, floatRows, outStride, outOffset, FloatOutput::Float32,
                 FloatPlan{});
  };
  requireExtent(backend, weights.plane0, uint64_t{floatColumns} * k * 4, 4, "float projection weight",
                [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                  project(graph, input, QuantizedSegment::floats(floatColumns, k, view), output);
                });
  requireExtent(backend, input, uint64_t{floatRows} * k * 2, 2, "float projection input",
                [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                  project(graph, view, weights, output);
                });
  requireExtent(backend, output, (uint64_t{floatRows - 1} * outStride + outOffset + floatColumns) * 4, 4,
                "float projection output", [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                  project(graph, input, weights, view);
                });
  // The second projection of a dispatch of two, as the QSA indexer's key beside its query.
  const QuantizedSegment second =
      QuantizedSegment::floats(floatColumns, k, allocate(backend, uint64_t{floatColumns} * k * 4));
  const metal::MetalBuffer secondRows = allocate(backend, uint64_t{floatRows} * floatColumns * 4);
  const auto pair = [&](metal::CommandGraph &graph, const QuantizedSegment &segment,
                        const metal::MetalBuffer &rowsOut) {
    const std::array<FloatProjection, 2> projections{FloatProjection{&weights, output, outStride, outOffset},
                                                     FloatProjection{&segment, rowsOut, floatColumns, 0}};
    addGgufFloat(graph, input, projections, floatRows, FloatOutput::Float32);
  };
  requireExtent(backend, second.plane0, uint64_t{floatColumns} * k * 4, 4, "float projection weight",
                [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                  pair(graph, QuantizedSegment::floats(floatColumns, k, view), secondRows);
                });
  requireExtent(backend, secondRows, uint64_t{floatRows} * floatColumns * 4, 4, "float projection output",
                [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) { pair(graph, second, view); });

  // Each plane ends at its last row's unit of the last group, in the tile that holds it.
  const std::array segments{segmentPlanes(backend, GGUF_FMT_Q5K, 320, k),
                            segmentPlanes(backend, GGUF_FMT_Q4K, 192, k, 320)};
  const Projection fused(512, k, BlockWeights{{segments[0], segments[1]}});
  const LinearPlan fusedPlan = linear.plan(fused, 8);
  const LinearScratchSize fusedScratch = fusedPlan.scratchSize();
  const LinearBuffers fusedBuffers{.input = allocate(backend, fusedPlan.storageRows() * k * 2),
                                   .output = allocate(backend, fusedPlan.storageRows() * 512 * 2),
                                   .scratch = {allocate(backend, fusedScratch.input),
                                               allocate(backend, fusedScratch.sums),
                                               allocate(backend, fusedScratch.partials),
                                               allocate(backend, fusedScratch.counters)}};
  for (size_t index = 0; index < segments.size(); ++index) {
    const QuantFormat &format = kQuantFormats[segments[index].formatId];
    const uint64_t groups = k / 32, units = groups / format.meta_groups;
    const auto lastUnit = [&](uint64_t blocks) {
      const uint64_t last = (index == 0 ? 320 : 192) - 1;
      return (last / QUANT_TILE_ROWS * blocks + blocks - 1) * QUANT_TILE_ROWS + last % QUANT_TILE_ROWS + 1;
    };
    for (const auto &[member, bytes, element, name] :
         std::initializer_list<std::tuple<metal::MetalBuffer QuantizedSegment::*, uint64_t, uint64_t, const char *>>{
             {&QuantizedSegment::plane0, lastUnit(groups) * format.plane0_bytes, format.plane0_bytes,
              "projection plane0"},
             {&QuantizedSegment::plane1, lastUnit(groups) * format.plane1_bytes, format.plane1_bytes,
              "projection plane1"},
             {&QuantizedSegment::meta, lastUnit(units) * format.meta_bytes, format.meta_bytes, "projection meta"}}) {
      if (!bytes) continue;
      requireExtent(backend, segments[index].*member, bytes, element, name,
                    [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                      std::array changed = segments;
                      changed[index].*member = view;
                      (void)linear.add(graph, fusedBuffers, Projection(512, k, BlockWeights{{changed[0], changed[1]}}),
                                       fusedPlan);
                    });
    }
  }
}

// Each plane is read up to its last group. An element less, a matrix of the view's own size, a plan that takes no view
// and ranges of part of a unit or tile are refused.
void leadingInputViews(metal::MetalBackend &backend) {
  const Linear linear = gpu(10, 16);
  constexpr uint32_t n = 512, k = 512, wide = 1024, rows = 168;
  const auto buffersOf = [&](const LinearPlan &plan) {
    const uint64_t storage = plan.storageRows();
    const LinearScratchSize scratch = plan.scratchSize();
    return LinearBuffers{.input = allocate(backend, storage * k * 2),
                         .output = allocate(backend, storage * n * 2),
                         .residual = allocate(backend, storage * n * 2),
                         .gateScratch = allocate(backend, plan.gateScratchBytes()),
                         .scratch = {allocate(backend, scratch.input), allocate(backend, scratch.sums),
                                     allocate(backend, scratch.partials), allocate(backend, scratch.counters)}};
  };
  const auto residualPrefill = [&](LinearConfig config, LinearEpilogue epilogue) {
    return Linear::plan({{n, k}, rows, epilogue}, config, FloatOutput::BFloat16);
  };
  // The bytes a view reads of a plane: every tile but the last whole, then `readGroups` groups of the last.
  const auto reach = [](uint64_t rowGroups, uint64_t readGroups, uint64_t unitBytes) {
    return ((n / QUANT_TILE_ROWS - 1) * rowGroups + readGroups) * QUANT_TILE_ROWS * unitBytes;
  };

  const QuantFormat &q5k = kQuantFormats[GGUF_FMT_Q5K];
  const QuantizedSegment wideSegment = segmentPlanes(backend, GGUF_FMT_Q5K, n, wide);
  const auto ggufView = [&](const QuantizedSegment &planes) {
    return Projection(n, wide, BlockWeights{{planes}}).leadingInputs(k);
  };
  const Projection gguf = ggufView(wideSegment);
  const LinearPlan ggufPlan = residualPrefill({.tile = LinearTile::GgufPrefill}, LinearEpilogue::Residual);
  {
    metal::CommandGraph graph;
    (void)linear.add(graph, buffersOf(ggufPlan), gguf, ggufPlan);
    const std::string kernel = "gguf_prefill_q5k_r";
    const uint32_t whole = prefillWholeGroups(linear.calibration(), rows, n);
    const GgufPrefillParams params{{k, rows, n, {n, 0, 0}, {0, 0, 0}}, whole,
                                   prefillWalk(linear.calibration(), GGUF_FMT_Q5K, gguf_prefill_groups(rows, whole)), wide};
    require(graph.dispatches().size() == 1, "a view of leading inputs did not encode one dispatch");
    const metal::ComputeDispatch &dispatch = graph.dispatches()[0];
    require(dispatch.pipelineName == kernel && dispatch.bytes.size() == 1 &&
                dispatch.bytes[0].sizeBytes == sizeof(params) &&
                std::memcmp(dispatch.bytes[0].data, &params, sizeof(params)) == 0,
            "a view of leading inputs did not encode " + kernel + " with its parameters");
  }
  const LinearBuffers ggufBuffers = buffersOf(ggufPlan);
  const QuantizedSegment narrow = segmentPlanes(backend, GGUF_FMT_Q5K, n, k);
  for (const auto &[member, rowGroups, readGroups, unitBytes, name] :
       std::initializer_list<
           std::tuple<metal::MetalBuffer QuantizedSegment::*, uint64_t, uint64_t, uint64_t, const char *>>{
           {&QuantizedSegment::plane0, wide / 32, k / 32, q5k.plane0_bytes, "projection plane0"},
           {&QuantizedSegment::plane1, wide / 32, k / 32, q5k.plane1_bytes, "projection plane1"},
           {&QuantizedSegment::meta, wide / 32 / q5k.meta_groups, k / 32 / q5k.meta_groups, q5k.meta_bytes,
            "projection meta"}}) {
    const auto add = [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
      QuantizedSegment planes = wideSegment;
      planes.*member = view;
      (void)linear.add(graph, ggufBuffers, ggufView(planes), ggufPlan);
    };
    requireExtent(backend, wideSegment.*member, reach(rowGroups, readGroups, unitBytes), unitBytes, name, add);
    metal::CommandGraph graph;
    rejects([&] { add(graph, narrow.*member); }, std::string(name) + " buffer holds",
            "a view of leading inputs over planes of its own inputs was accepted");
    require(graph.empty(), "a view of leading inputs over planes of its own inputs encoded a dispatch");
  }

  Projection rotated = gguf;
  rotated.rotation.signs = allocate(backend, k);
  const auto refuses = [&](const Projection &view, const LinearPlan &plan) {
    metal::CommandGraph graph;
    rejects([&] { (void)linear.add(graph, buffersOf(plan), view, plan); },
            "a view of leading inputs runs only the quantized prefill residual tiles",
            "a view of leading inputs ran on a plan without its instance");
    require(graph.empty(), "a refused view of leading inputs encoded a dispatch");
  };
  // Its own plan is a prefill tile's at any rows, where the projection's would be another tile's.
  require(linear.plan(gguf, 8, LinearEpilogue::Residual).configuration() == LinearConfig{.tile = LinearTile::GgufPrefill},
          "a view of leading inputs planned a tile that cannot read it");
  for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::UpWithGate})
    refuses(gguf, residualPrefill({.tile = LinearTile::GgufPrefill}, epilogue));
  refuses(gguf, Linear::plan({{n, k}, 32, LinearEpilogue::Residual},
                             {.tile = LinearTile::GgufStaged}, FloatOutput::BFloat16));
  refuses(rotated, ggufPlan);

  // Inputs beyond the projection's or of part of a unit, and a projection of float or rotated weights or of a view, are
  // refused.
  const Projection wideGguf(n, wide, BlockWeights{{wideSegment}});
  constexpr std::string_view kInputs = "a view of leading inputs takes whole quant groups and meta units";
  constexpr std::string_view kSource = "a view of leading inputs takes one unrotated quantized tensor";
  rejects([&] { (void)wideGguf.leadingInputs(wide + 256); }, kInputs, "a view of more inputs than rows hold");
  rejects([&] { (void)wideGguf.leadingInputs(k + 16); }, kInputs, "a view of part of a quant group");
  rejects([&] { (void)wideGguf.leadingInputs(k + 64); }, kInputs, "a view of part of a Q5_K meta unit");
  const Projection floats(n, wide, BlockWeights{{QuantizedSegment::floats(n, wide, allocate(backend, n * wide * 4))}});
  Projection rotatedSource = wideGguf;
  rotatedSource.rotation.signs = allocate(backend, wide);
  rejects([&] { (void)floats.leadingInputs(k); }, kSource, "a view of float weights");
  rejects([&] { (void)rotatedSource.leadingInputs(k); }, kSource, "a view of rotated weights");
  rejects([&] { (void)gguf.leadingInputs(k / 2); }, kSource, "a view of a view");
  rejects([&] { (void)gguf.rows(backend, {{0, 256}}); }, "a view of rows takes a projection of one tensor",
          "a view of the rows of a view of leading inputs");

  // Whole plane tiles of its ranges in order, with the source's rotation and fp32 destination.
  Projection source = rotatedSource;
  source.destination = FloatOutput::Float32;
  const Projection ggufRows = source.rows(backend, {{0, 256}, {256, 0}, {n - 128, 128}});
  require(ggufRows.outputSize == 384 && ggufRows.inputSize == wide && !ggufRows.planeInputs() &&
              ggufRows.rotation.signs.sameView(source.rotation.signs) &&
              ggufRows.destination == FloatOutput::Float32 && ggufRows.blocks().segments.size() == 2,
          "a view of two ranges of Q5_K rows is not a projection of their 384 rows");
  const auto bytes = [&](uint32_t rows) {
    return std::array<uint64_t, 3>{uint64_t{rows} * (wide / 32) * q5k.plane0_bytes,
                                   uint64_t{rows} * (wide / 32) * q5k.plane1_bytes,
                                   uint64_t{rows} * (wide / 32 / q5k.meta_groups) * q5k.meta_bytes};
  };
  for (const auto &[index, first, count] : {std::tuple{0U, 0U, 256U}, std::tuple{1U, n - 128, 128U}}) {
    const QuantizedSegment &segment = ggufRows.blocks().segments[index];
    const std::array<uint64_t, 3> offset = bytes(first), size = bytes(count);
    require(segment.outputSize == count && segment.inputSize == wide && segment.columnOffset == index * 256 &&
                segment.plane0.sameView(backend.view(wideSegment.plane0, offset[0], size[0])) &&
                segment.plane1.sameView(backend.view(wideSegment.plane1, offset[1], size[1])) &&
                segment.meta.sameView(backend.view(wideSegment.meta, offset[2], size[2])),
            "a view of " + std::to_string(count) + " Q5_K rows from " + std::to_string(first) +
                " does not hold their tiles");
  }
  // Float rows lie in row order.
  const Projection floatRows = floats.rows(backend, {{n - 64, 64}});
  require(floatRows.blocks().segments.front().isFloat() &&
              floatRows.blocks().segments.front().plane0.sameView(
                  backend.view(floats.blocks().segments.front().plane0, uint64_t{n - 64} * wide * 4, 64 * wide * 4)),
          "a view of 64 float rows does not hold them");
  for (const Projection::RowRange range :
       {Projection::RowRange{0, QUANT_TILE_ROWS / 2}, {QUANT_TILE_ROWS / 2, QUANT_TILE_ROWS}, {0, n + QUANT_TILE_ROWS},
        {n - QUANT_TILE_ROWS, 2 * QUANT_TILE_ROWS}})
    rejects([&] { (void)wideGguf.rows(backend, {range}); }, "whole QUANT_TILE_ROWS tiles of the tensor's rows",
            "a view of " + std::to_string(range.count) + " rows from " + std::to_string(range.first));
  rejects([&] { (void)wideGguf.rows(backend, {{0, 0}}); }, "block projection has no segments", "a view of no rows");
}

// Each scratch field of a register plan that splits K, at its extent and refused one element short.
void registerTileExtents(metal::MetalBackend &backend) {
  const Linear m3 = gpu(9, 40);
  constexpr uint32_t n = 512, k = 2048, lanes = 2;
  constexpr uint64_t rows = lanes * 8;
  const Projection block(n, k, BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q4K, n, k)}});
  const LinearPlan plan = m3.plan(block, lanes * SPLASH_DRAFT_QUERY_ROWS);
  const LinearScratchSize scratch = plan.scratchSize();
  require(plan.configuration().tile == LinearTile::GgufRegister && scratch.input && scratch.sums &&
              scratch.partials && scratch.counters,
          "the GGUF Apple9 plan is not a register plan that splits K");
  const LinearBuffers buffers{.input = allocate(backend, rows * k * 2),
                              .output = allocate(backend, rows * n * 2),
                              .scratch = {allocate(backend, scratch.input), allocate(backend, scratch.sums),
                                          allocate(backend, scratch.partials), allocate(backend, scratch.counters)}};
  for (const auto &[member, bytes, element, name] :
       std::initializer_list<std::tuple<metal::MetalBuffer LinearScratch::*, uint64_t, uint64_t, const char *>>{
           {&LinearScratch::input, scratch.input, 2, "projection scratch table"},
           {&LinearScratch::sums, scratch.sums, 4, "projection scratch sums"},
           {&LinearScratch::partials, scratch.partials, 4, "projection partials"},
           {&LinearScratch::counters, scratch.counters, 4, "projection counters"}})
    requireExtent(backend, buffers.scratch.*member, bytes, element, name,
                  [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                    LinearBuffers changed = buffers;
                    changed.scratch.*member = view;
                    (void)m3.add(graph, changed, block, plan);
                  });
}

// Whole coefficient units of each segment's format, which a plan, knowing no format, bounds by the smallest, 64 inputs.
void registerSplitUnits(metal::MetalBackend &backend) {
  const Linear m3 = gpu(9, 40);
  constexpr uint32_t n = 512, rows = 8;
  for (const auto [format, k, splits, takes] :
       {std::tuple{GGUF_FMT_Q4K, 512U, 2U, true}, {GGUF_FMT_Q4K, 512U, 4U, false}, {GGUF_FMT_Q80, 512U, 4U, true},
        {GGUF_FMT_Q80, 192U, 2U, true}, {GGUF_FMT_Q2K, 256U, 2U, true}, {GGUF_FMT_Q2K, 256U, 4U, false}}) {
    const Projection block(n, k, BlockWeights{{segmentPlanes(backend, format, n, k)}});
    const LinearPlan plan = Linear::plan({{n, k}, rows, kNone},
                                         {.tile = LinearTile::GgufRegister, .splits = splits}, FloatOutput::BFloat16);
    const LinearScratchSize scratch = plan.scratchSize();
    const LinearBuffers buffers{.input = allocate(backend, uint64_t{rows} * k * 2),
                                .output = allocate(backend, uint64_t{rows} * n * 2),
                                .scratch = {allocate(backend, scratch.input), allocate(backend, scratch.sums),
                                            allocate(backend, scratch.partials), allocate(backend, scratch.counters)}};
    const std::string what = std::string(kQuantFormats[format].name) + " weights of " + std::to_string(k) +
                             " inputs in " + std::to_string(splits) + " splits";
    metal::CommandGraph graph;
    if (takes) {
      (void)m3.add(graph, buffers, block, plan);
      require(!graph.empty(), "the register tile encoded nothing for " + what);
    } else {
      rejects([&] { (void)m3.add(graph, buffers, block, plan); }, "the register tile takes a coefficient unit per split",
              "the register tile took " + what);
      require(graph.empty(), "the register tile encoded refused " + what);
    }
  }
}

} // namespace

// Row tiles on x from 256 rows on a 10-core Apple9, column tiles elsewhere (Linear::floatPlan).
void floatSegmentGrids(metal::MetalBackend &backend) {
  constexpr uint32_t n = 128, gates = 96, k = 5120, most = 2048;
  const Projection floats(
      n, k, BlockWeights{{QuantizedSegment::floats(gates, k, allocate(backend, uint64_t{gates} * k * 4))}});
  const LinearBuffers buffers{.input = allocate(backend, uint64_t{most} * k * 2),
                              .output = allocate(backend, uint64_t{most} * n * 2)};
  for (const auto &[family, cores] : {std::pair{9U, 10U}, {9U, 40U}, {10U, 16U}, {11U, 12U}}) {
    const Linear linear = gpu(family, cores);
    for (const uint32_t rows : {255U, 256U, most}) {
      metal::CommandGraph graph;
      (void)linear.add(graph, buffers, floats, linear.plan(floats, rows));
      const bool accelerator =
          floatTile(linear, rows, gates, QuantizedSegment::kFloat32) == FloatTile::NeuralAccelerator;
      const uint32_t columnTiles = gates / (accelerator ? 32 : 8),
                     rowTiles = accelerator ? (rows + 63) / 64 : (rows + 31) / 32;
      const bool rowsFirst = family == 9 && cores == 10 && rows >= 256;
      const metal::DispatchSize grid = graph.dispatches().front().threadgroups;
      require(grid.x == (rowsFirst ? rowTiles : columnTiles) && grid.y == (rowsFirst ? columnTiles : rowTiles) &&
                  grid.z == 1,
              "the grid of a float segment lies the wrong way: family " + std::to_string(family) + ", " +
                  std::to_string(cores) + " cores, " + std::to_string(rows) + " rows");
    }
  }
}


void onePassGateUpAndOverflowGuards() {
  using namespace splash::ops;
  const auto planeSeg = [](uint32_t fmt, uint32_t outCols, uint32_t colOff = 0,
                           QuantizedSegment::Codes codes = QuantizedSegment::Codes::Whole) {
    QuantizedSegment s = QuantizedSegment::planes(fmt, outCols, 4096, {}, {}, {});
    s.columnOffset = colOff;
    s.codes = codes;
    return s;
  };
  const LinearWorkload colPair{{256, 4096}, 1, LinearEpilogue::GateUp};

  const Projection upMatch(256, 4096, BlockWeights{{planeSeg(GGUF_FMT_Q4K, 256)}});
  const Projection gateMatch(256, 4096, BlockWeights{{planeSeg(GGUF_FMT_Q4K, 256)}});
  const Projection upUniformMatch(
      256, 4096, BlockWeights{{planeSeg(GGUF_FMT_Q4K, 256, 0, QuantizedSegment::Codes::Uniform)}});
  const Projection gateUniform(256, 4096, BlockWeights{{planeSeg(GGUF_FMT_Q4K, 256, 0, QuantizedSegment::Codes::Uniform)}});
  const Projection upQ4kRows(256, 4096, BlockWeights{{QuantizedSegment::rows(GGUF_FMT_Q4K, 256, 4096, {})}});
  const Projection gateQ4kRows(256, 4096, BlockWeights{{QuantizedSegment::rows(GGUF_FMT_Q4K, 256, 4096, {})}});
  QuantizedSegment uniformRowsSeg = QuantizedSegment::rows(GGUF_FMT_Q4K, 256, 4096, {});
  uniformRowsSeg.codes = QuantizedSegment::Codes::Uniform;
  const Projection upUniformRows(256, 4096, BlockWeights{{uniformRowsSeg}});
  const Projection upPadded(512, 4096, BlockWeights{{planeSeg(GGUF_FMT_Q4K, 256, 0, QuantizedSegment::Codes::Uniform)}});
  const Projection gateWide(512, 4096, BlockWeights{{planeSeg(GGUF_FMT_Q4K, 512, 0, QuantizedSegment::Codes::Uniform)}});
  const Projection gateShifted =
      Projection(512, 4096,
                 BlockWeights{{planeSeg(GGUF_FMT_Q4K, 256, 0, QuantizedSegment::Codes::Uniform),
                               planeSeg(GGUF_FMT_Q4K, 256, 256, QuantizedSegment::Codes::Uniform)}})
          .segmentView(1, 1);

  for (const auto [family, cores] : {std::pair{9U, 10U}, {10U, 16U}, {10U, 40U}, {11U, 12U}}) {
    const Linear device = gpu(family, cores);
    const KernelCalibration cal = device.calibration();
    KernelCalibration teamCal = cal;
    teamCal.projection.int8Teams = true;

    // Matching single-segment planes take oneGateUpPass on the column tile (1..2 rows) and int8PairTakes on Uniform Q4_K.
    const Projection *const matchPair[] = {&upMatch, &gateMatch};
    require(unitFormats(matchPair).oneFormat &&
                selectProjection(cal, Int8Activations::Off, StepKind::Decode, colPair, unitFormats(matchPair))
                    .oneGateUpPass &&
                int8PairTakes(cal, 128, gateUniform, upUniformMatch) == cal.projection.int8Teams &&
                int8PairTakes(teamCal, 128, gateUniform, upUniformMatch),
            "matching plane projections did not select one-pass gate/up");

    // 1. A rows-layout (float) gate or up sharing the same formatId/codes must not take one-pass.
    const Projection *const floatGatePair[] = {&upMatch, &gateQ4kRows};
    const Projection *const floatUpPair[] = {&upQ4kRows, &gateMatch};
    require(!unitFormats(floatGatePair).oneFormat && !unitFormats(floatUpPair).oneFormat &&
                !selectProjection(cal, Int8Activations::Off, StepKind::Decode, colPair, unitFormats(floatGatePair))
                     .oneGateUpPass &&
                !int8PairTakes(teamCal, 128, upUniformRows, upUniformMatch) &&
                !int8PairTakes(teamCal, 128, gateUniform, upUniformRows),
            "rows-layout segment with matching formatId was routed to one-pass block gate/up");

    // 2. Whole Q4_K vs Uniform Q4_K share formatId == 0 but differ in kernelFormat().
    const Projection *const uniformMismatch[] = {&upMatch, &gateUniform};
    require(!unitFormats(uniformMismatch).oneFormat &&
                !selectProjection(cal, Int8Activations::Off, StepKind::Decode, colPair, unitFormats(uniformMismatch))
                     .oneGateUpPass &&
                !int8PairTakes(teamCal, 128, gateUniform, upMatch),
            "Q4_K and Q4_K_UNIFORM mismatched kernelFormat() selected one-pass gate/up");

    // 3. Mismatched outputSize or columnOffset must not share a single-offset one-pass dispatch.
    const Projection *const sizeMismatch[] = {&upPadded, &gateWide};
    const Projection *const offsetMismatch[] = {&upPadded, &gateShifted};
    require(!unitFormats(sizeMismatch).oneFormat && !unitFormats(offsetMismatch).oneFormat &&
                !int8PairTakes(teamCal, 128, gateWide, upPadded) &&
                !int8PairTakes(teamCal, 128, gateShifted, upPadded),
            "mismatched outputSize or columnOffset selected one-pass gate/up");

    // 4. 64-bit rowsPerByte * weightBits16 product in prefillTakes does not wrap 32-bit arithmetic.
    if (cal.matmulLanes == MatmulLanes::Quads) {
      KernelCalibration wideLaw = cal;
      wideLaw.projection.matrixSplits.lightFromThreadgroups = 0;
      wideLaw.projection.matrixSplits.prefillFromThreadgroups = 0;
      const Projection *const singleUp[] = {&upMatch};
      UnitFormats heavyUnit = unitFormats(singleUp);
      heavyUnit.segments.weightBits16 = 256u;
      wideLaw.projection.matrixSplits.rowsPerByte = 16u; // 16 * 256 / 128 = 32 < 64 -> positive control takes prefill.
      require(prefillTakes(wideLaw, 64, {4096, 4096}, heavyUnit),
              "prefillTakes positive control failed with zeroed threadgroup floors");
      wideLaw.projection.matrixSplits.rowsPerByte = 16'777'217u; // 16,777,217 * 256 = 4,294,967,552 (32-bit wrap: 256).
      require(!prefillTakes(wideLaw, 64, {4096, 4096}, heavyUnit),
              "prefillTakes wrapped 32-bit rowsPerByte * weightBits16 product");
    }

    // 5. Trellis (oQh) + GGUF plane combinations and asymmetric rotations are rejected cleanly in planning.
    const QuantizedSegment trellisSeg{{}, {}, {}, 256, 4096, 0, GGUF_FMT_COUNT, QuantizedSegment::Layout::Trellis,
                                      TrellisT4, 256, TRELLIS_OUTPUT_BLOCK};
    const Projection trellisProj(256, 4096, BlockWeights{{trellisSeg}});
    const Projection *const planeTrellisPair[] = {&upMatch, &trellisProj};
    const Projection *const trellisPlanePair[] = {&trellisProj, &gateMatch};
    require(!unitFormats(planeTrellisPair).oneFormat && !unitFormats(trellisPlanePair).oneFormat,
            "trellis + plane pair was marked oneFormat");
    rejects([&] { (void)device.plan(upMatch, 1, LinearEpilogue::GateUp, &trellisProj); },
            "an oQh projection takes no gate/up pair", "planned plane up with trellis gate");
    rejects([&] { (void)device.plan(trellisProj, 1, LinearEpilogue::GateUp, &gateMatch); },
            "an oQh projection takes no gate/up pair", "planned trellis up with plane gate");
  }
}

void onePassGateUpEncodeGuards(metal::MetalBackend &backend) {
  using namespace splash::ops;
  for (const auto [family, cores] : {std::pair{9U, 10U}, {10U, 40U}, {11U, 12U}}) {
    const Linear device = gpu(family, cores);
    const LinearBuffers bufs{.input = allocate(backend, 96ULL * 4096 * 2),
                             .output = allocate(backend, 96ULL * 512 * 2),
                             .gateScratch = allocate(backend, 96ULL * 512 * 2),
                             .scratch = {.input = allocate(backend, 1024 * 1024),
                                         .sums = allocate(backend, 256 * 1024),
                                         .partials = allocate(backend, 8 * 1024 * 1024),
                                         .counters = allocate(backend, 128 * 1024),
                                         .rotated = allocate(backend, 96ULL * 4096 * 2)}};
    const Projection upMatch(256, 4096, BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q4K, 256, 4096)}});
    const Projection gateMatch(256, 4096, BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q4K, 256, 4096)}});
    QuantizedSegment uniformSeg = segmentPlanes(backend, GGUF_FMT_Q4K, 256, 4096);
    uniformSeg.codes = QuantizedSegment::Codes::Uniform;
    const Projection gateUniform(256, 4096, BlockWeights{{std::move(uniformSeg)}});
    const Projection gateRows(
        256, 4096, BlockWeights{{QuantizedSegment::rows(GGUF_FMT_Q4K, 256, 4096, allocate(backend, 256 * 4096 * 2))}});
    const Projection trellisGate(
        256, 4096,
        BlockWeights{{QuantizedSegment::trellis(TrellisT4, 256, TRELLIS_OUTPUT_BLOCK, 256, 4096,
                                                allocate(backend, (256 / 16) * (4096 / 16) * TrellisT4 * 4),
                                                allocate(backend, (4096 + 256) / 8), allocate(backend, 256 * 4))}});
    const Projection upPadded(512, 4096, BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q4K, 256, 4096, 0)}});
    const Projection upWide(512, 4096, BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q4K, 512, 4096, 0)}});
    const Projection gateNarrow(512, 4096, BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q4K, 256, 4096, 0)}});
    const Projection gateWide(512, 4096, BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q4K, 512, 4096, 0)}});
    const Projection gateContigTwoSeg(512, 4096,
                                      BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q4K, 256, 4096, 0),
                                                    segmentPlanes(backend, GGUF_FMT_Q80, 256, 4096, 256)}});
    const Projection gateGapped =
        Projection(512, 4096,
                   BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q4K, 128, 4096, 0),
                                 segmentPlanes(backend, GGUF_FMT_Q80, 128, 4096, 128),
                                 segmentPlanes(backend, GGUF_FMT_Q4K, 128, 4096, 256)}})
            .segmentsThat([](const QuantizedSegment &s) { return s.formatId == GGUF_FMT_Q4K; });
    const Projection upThreeEighths(512, 4096, BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q4K, 384, 4096, 0)}});
    const Projection gateShifted =
        Projection(512, 4096,
                   BlockWeights{{segmentPlanes(backend, GGUF_FMT_Q4K, 256, 4096, 0),
                                 segmentPlanes(backend, GGUF_FMT_Q4K, 256, 4096, 256)}})
            .segmentView(1, 1);
    const LinearPlan forcedOnePass = Linear::plan(
        {{256, 4096}, 1, LinearEpilogue::GateUp},
        {.tile = LinearTile::GgufColumn, .splits = 1, .oneGateUpPass = true}, FloatOutput::BFloat16);
    const LinearPlan forcedWideOnePass = Linear::plan(
        {{512, 4096}, 1, LinearEpilogue::GateUp},
        {.tile = LinearTile::GgufColumn, .splits = 1, .oneGateUpPass = true}, FloatOutput::BFloat16);

    // Forced one-pass rejects float gate, trellis gate/up, mismatched kernelFormat (Whole vs Uniform), and wider gate range,
    // leaving CommandGraph untouched.
    {
      metal::CommandGraph g;
      rejects([&] { (void)device.add(g, bufs, upMatch, forcedOnePass, &gateRows); },
              "float segments take no one-pass block gate/up", "onePassTensors accepted a float gate segment");
      rejects([&] { (void)device.add(g, bufs, upMatch, forcedOnePass, &trellisGate); },
              "an oQh projection takes no gate/up pair", "accepted trellis gate in paired add");
      rejects([&] { (void)device.add(g, bufs, trellisGate, forcedOnePass, &gateMatch); },
              "an oQh projection takes no gate/up pair", "accepted trellis up in paired add");
      rejects([&] { (void)device.add(g, bufs, upMatch, forcedOnePass, &gateUniform); },
              "a one-pass block gate/up takes a gate and an up of one format and column range",
              "onePassTensors accepted mismatched kernelFormat()");
      rejects([&] { (void)device.add(g, bufs, upPadded, forcedWideOnePass, &gateWide); },
              "a one-pass block gate/up takes a gate and an up of one format and column range",
              "onePassTensors accepted mismatched outputSize");
      require(g.dispatches().empty(), "rejected one-pass or trellis calls mutated command graph");
    }

    // Sibling decodeInt8 one-pass staged caller (addGgufStaged) and symmetric rotation checks in both directions.
    {
      const auto signsA = allocate(backend, 4096);
      const auto signsB = allocate(backend, 4096);
      Projection upPqPlain(256, 4096, BlockWeights{{segmentPlanes(backend, GGUF_FMT_PQ20, 256, 4096, 0)}});
      Projection gatePqPlain(256, 4096, BlockWeights{{segmentPlanes(backend, GGUF_FMT_PQ20, 256, 4096, 0)}});
      Projection upPqRot = upPqPlain;
      Projection gatePqRot = gatePqPlain;
      Projection gatePqOtherSigns = gatePqPlain;
      upPqRot.rotation = {signsA, GGUF_ROTATION_BLOCK};
      gatePqRot.rotation = {signsA, GGUF_ROTATION_BLOCK};
      gatePqOtherSigns.rotation = {signsB, GGUF_ROTATION_BLOCK};

      for (const auto &[badUp, badGate] : {std::pair{&upPqPlain, &gatePqRot},
                                           std::pair{&upPqRot, &gatePqPlain},
                                           std::pair{&upPqRot, &gatePqOtherSigns}}) {
        rejects([&] { (void)device.plan(*badUp, 1, LinearEpilogue::GateUp, badGate); },
                "a rotated gate/up pair takes one rotation", "planned asymmetric rotation gate/up pair");
        metal::CommandGraph g;
        rejects([&] { (void)device.add(g, bufs, *badUp, forcedOnePass, badGate); },
                "a rotated gate/up pair takes one rotation", "encoded asymmetric rotation gate/up pair");
        require(g.dispatches().empty(), "rejected rotation mismatch mutated command graph");
      }
      // Matching rotated pair succeeds on paired GateUp, and asymmetric rotation succeeds on separate-plan addGateUp.
      {
        metal::CommandGraph g;
        const LinearPlan rotPairPlan = device.plan(upPqRot, 1, LinearEpilogue::GateUp, &gatePqRot);
        (void)device.add(g, bufs, upPqRot, rotPairPlan, &gatePqRot);
        require(!g.dispatches().empty(), "matching rotated pair encoded no dispatches");
      }
      {
        metal::CommandGraph g;
        device.addGateUp(g, {&gatePqRot, &upPqPlain, nullptr},
                         {bufs.input, bufs.gateScratch, bufs.output, bufs.scratch}, 1);
        require(!g.dispatches().empty(), "separate-plan asymmetric rotation addGateUp encoded no dispatches");
      }

      Projection upPqPadded(512, 4096, BlockWeights{{segmentPlanes(backend, GGUF_FMT_PQ20, 256, 4096, 0)}});
      Projection gatePqWide(512, 4096, BlockWeights{{segmentPlanes(backend, GGUF_FMT_PQ20, 512, 4096, 0)}});
      upPqPadded.rotation = {signsA, GGUF_ROTATION_BLOCK};
      gatePqWide.rotation = {signsA, GGUF_ROTATION_BLOCK};
      const LinearPlan forcedDecodeInt8OnePass = Linear::plan(
          {{512, 4096}, 8, LinearEpilogue::GateUp},
          {.tile = LinearTile::GgufStaged, .splits = 1, .oneGateUpPass = true, .decodeInt8 = true},
          FloatOutput::BFloat16);
      metal::CommandGraph g;
      rejects([&] { (void)device.add(g, bufs, upPqPadded, forcedDecodeInt8OnePass, &gatePqWide); },
              "a one-pass block gate/up takes a gate and an up of one format and column range",
              "decodeInt8 onePassTensors accepted mismatched outputSize");
      require(g.dispatches().empty(), "rejected decodeInt8 one-pass call mutated command graph");

      // Mixed rotated PQ2_0 planes + F32/BF16 float segments (trailing as in Qwen GDN in_proj, or leading without OOB
      // kQuantFormats[255] access) continue to select and encode decodeInt8 on Apple10, while mixed quantized formats
      // fail closed before mutating CommandGraph.
      if (device.calibration().projection.decodeInt8) {
        const auto f32Leading = QuantizedSegment::floats(128, 4096, allocate(backend, uint64_t{128} * 4096 * 4));
        auto f32Trailing = QuantizedSegment::floats(128, 4096, allocate(backend, uint64_t{128} * 4096 * 4));
        f32Trailing.columnOffset = 256;
        Projection mixedTrailing(384, 4096,
                                 BlockWeights{{segmentPlanes(backend, GGUF_FMT_PQ20, 256, 4096, 0), f32Trailing}});
        Projection mixedLeading(
            384, 4096, BlockWeights{{f32Leading, segmentPlanes(backend, GGUF_FMT_PQ20, 256, 4096, 128)}});
        mixedTrailing.rotation = {signsA, GGUF_ROTATION_BLOCK};
        mixedLeading.rotation = {signsA, GGUF_ROTATION_BLOCK};
        for (const Projection *mixed : {&mixedTrailing, &mixedLeading}) {
          const LinearPlan mixedPlan = device.plan(*mixed, 8);
          require(mixedPlan.configuration().decodeInt8,
                  "mixed rotated PQ2_0 + float projection lost automatic decodeInt8 selection on Apple10");
          metal::CommandGraph mg;
          (void)device.add(mg, bufs, *mixed, mixedPlan);
          uint32_t rotInt8Count = 0;
          for (const auto &d : mg.dispatches())
            if (d.pipelineName == "gguf_rotate_int8") ++rotInt8Count;
          require(mg.dispatches().size() == 3 && rotInt8Count == 1,
                  "mixed rotated PQ2_0 + float projection did not encode float + one gguf_rotate_int8 + int8 staged");
        }
        Projection badMixedQuant(
            512, 4096,
            BlockWeights{{f32Leading, segmentPlanes(backend, GGUF_FMT_PQ20, 256, 4096, 128),
                          segmentPlanes(backend, GGUF_FMT_Q4K, 128, 4096, 384)}});
        badMixedQuant.rotation = {signsA, GGUF_ROTATION_BLOCK};
        const LinearPlan forcedMixedDecodeInt8 = Linear::plan(
            {{512, 4096}, 8, LinearEpilogue::None}, {.tile = LinearTile::GgufStaged, .splits = 1, .decodeInt8 = true},
            FloatOutput::BFloat16);
        metal::CommandGraph badG;
        rejects([&] { (void)device.add(badG, bufs, badMixedQuant, forcedMixedDecodeInt8); },
                "only a rotated PQ2_0 projection takes int8 activations",
                "accepted mixed PQ2_0 + Q4_K quantized planes on decodeInt8");
        require(badG.dispatches().empty(), "rejected mixed quantized decodeInt8 mutated command graph");
      }
    }

    // Shifted, narrower, and gapped gate coverage fail before dispatch on automatic, forced two-pass, and separate addGateUp.
    for (const auto &[badGate, badUp] :
         {std::pair{&gateShifted, &upPadded}, std::pair{&gateNarrow, &upWide}}) {
      const LinearPlan autoPlan = device.plan(*badUp, 1, LinearEpilogue::GateUp, badGate);
      metal::CommandGraph g;
      rejects([&] { (void)device.add(g, bufs, *badUp, autoPlan, badGate); },
              "gate projection does not cover up projection columns",
              "automatic two-pass plan accepted uncovered gate columns");
      const LinearTile twoPassTile =
          device.calibration().matmulLanes == MatmulLanes::Quads ? LinearTile::GgufMatrix : LinearTile::GgufStaged;
      const LinearPlan forcedTwoPass =
          Linear::plan({{512, 4096}, 1, LinearEpilogue::GateUp}, {.tile = twoPassTile, .splits = 1},
                       FloatOutput::BFloat16);
      rejects([&] { (void)device.add(g, bufs, *badUp, forcedTwoPass, badGate); },
              "gate projection does not cover up projection columns",
              "forced two-pass plan accepted uncovered gate columns");
      rejects([&] {
        device.addGateUp(g, {badGate, badUp, nullptr}, {bufs.input, bufs.gateScratch, bufs.output, bufs.scratch}, 80);
      }, "gate projection does not cover up projection columns", "separate addGateUp accepted uncovered gate columns");
      require(g.dispatches().empty(), "rejected uncovered gate mutated command graph");
    }
    {
      metal::CommandGraph g;
      rejects([&] {
        device.addGateUp(g, {&gateGapped, &upThreeEighths, nullptr},
                         {bufs.input, bufs.gateScratch, bufs.output, bufs.scratch}, 80);
      }, "gate projection does not cover up projection columns", "separate addGateUp accepted gapped gate coverage");
      require(g.dispatches().empty(), "rejected gapped gate mutated command graph");
    }

    // Valid two-pass and 80-row separate-plan execution succeed for wider gate, mixed Whole/Uniform format, and
    // contiguous multi-segment gate coverage.
    {
      metal::CommandGraph g;
      const LinearPlan widerPlan = device.plan(upPadded, 1, LinearEpilogue::GateUp, &gateWide);
      require(!widerPlan.configuration().oneGateUpPass, "wider gate selected one-pass");
      (void)device.add(g, bufs, upPadded, widerPlan, &gateWide);
      const LinearPlan mixedFmtPlan = device.plan(upMatch, 1, LinearEpilogue::GateUp, &gateUniform);
      require(!mixedFmtPlan.configuration().oneGateUpPass, "mixed Whole/Uniform selected one-pass");
      (void)device.add(g, bufs, upMatch, mixedFmtPlan, &gateUniform);
      const PrefillFfnBuffers ffnBufs{bufs.input, bufs.gateScratch, bufs.output, bufs.scratch};
      device.addGateUp(g, {&gateUniform, &upMatch, nullptr}, ffnBufs, 80);
      device.addGateUp(g, {&gateWide, &upPadded, nullptr}, ffnBufs, 80);
      device.addGateUp(g, {&gateContigTwoSeg, &upWide, nullptr}, ffnBufs, 80);
      require(!g.dispatches().empty(), "valid two-pass and 80-row separate addGateUp plans encoded no dispatches");
    }
  }
}

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: linear-plan <production.metallib|--cpu>");
    onePassGateUpAndOverflowGuards();
    ggufPlans();
    matrixTileFamilies();
    scratchBoundsRotated();
    columnPlans();
    shapesBoundTheirPlans();
    decodeTileRows();
    ggufCoreLaws();
    floatOutputPlans();
    apple9StagesPastTheRegisterTile();
    decodeStepsRunRowGroups();
    matrixAndPrefillLaw();
    chunkRowPlans();
    prefillRowGroups();
    sideBySidePlans();
    prefillInt8Rule();
    loraShapes();
    loraSums();
    if (std::string_view(argv[1]) == "--cpu") {
      std::cout << "Linear CPU plans: PASS\n";
      return 0;
    }
    metal::MetalBackend backend(argv[1]);
    onePassGateUpEncodeGuards(backend);
    ggufProjectionMatrix(backend);
    prefillDispatches(backend);
    int8PrefillStacks(backend);
    producerTableContract(backend);
    rotatedRegisterInput(backend);
    decodeInt8Setting(backend);
    rotatedPrecisionClause(backend);
    decodeInt8TakesRotation(backend);
    blockExtents(backend);
    floatSegmentGrids(backend);
    leadingInputViews(backend);
    registerTileExtents(backend);
    registerSplitUnits(backend);
    std::cout << "Linear plans: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "Linear plans: FAIL: " << error.what() << '\n';
    return 1;
  }
}
