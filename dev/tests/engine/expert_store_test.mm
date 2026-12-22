// Streamed experts (model::ExpertStore) at four MoE shapes in turn, a small
// one, the 35B's routing, Qwen3.8-Flash-Next's and Flint's: routed experts read from a
// file into slots of one block's experts and three more, which two blocks
// share, run decode steps and prefill chunks bitwise as the resident experts
// do, their slots holding the reference repack's planes, in as many rounds as
// the staging needs, and read ahead the next round's experts or the next
// block's a long chunk routes or a load of a decode cycle's rows at most
// predicts, a decode step's from its lanes' rows, also where they hold fewer
// rows than the step; a decode step's
// experts outlive long chunks of other blocks; the union of a block's steps
// loads at once, the steps sharing their expert passes' scratch as a prefill
// group's chunks do; a size of one block holds every expert, through a release
// and a restore; long chunks load in rounds through half the staging, also
// across a release while the next block's experts are read ahead, and so
// does a decode step of four lanes of 16 rows after a release; a read
// ahead that fails fails no load that does not route its expert, a read of a
// routed expert that fails fails the load, and a source written since it was
// opened fails the load's command, which the store reports; a command buffer
// that fails before a load's first round fails its command with its own error
// alone, the load's later rounds not run; memory one byte short of a block's
// slots is refused; a size keeps its slots in a floor chunk and smaller
// elastic chunks, the last of fewer slots, bitwise, through a release and a
// restore; a size gives its elastic chunks back one at a time down to its floor
// and takes them back, bitwise at every step, its slot tables and address
// tables never naming a chunk given back, also while a read-ahead still reads,
// through an idle release, a restore at the cap, refused and granted regrows, a
// restore refused past an elastic chunk and a release to the floor at once; two
// sizes beside a size of one block give their chunks back and take them again
// by their shares above their floors, which take more than one chunk each; a
// load whose host steps do not run after a shrink repacks nothing; a size of
// one block is its floor chunk alone, refused when the largest buffer does not
// hold it; a size that would take more chunks than the expert kernels'
// address table holds is refused; and a round that needs the places of
// experts it does not route that a read-ahead still reads ends those reads
// and takes them.
#include "MoeStep.hpp"
#include "MoeFixture.hpp"
#include "TestAdmission.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestMethodReplacement.hpp"
#include "TestStderr.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/Model.hpp"
#include "model/ModelPools.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightSource.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/MoE.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

// The bytes read with pread while gCountReads is set, the test's own reads
// and the store's: the engine's library, linked in, reads its sources with
// pread, which this definition takes before the system's. While gHoldFile
// is a file's inode, its reads from offsets between gHoldAfter and
// gHoldBefore sleep 50 ms first, counted in gHeldReads.
static std::atomic<bool> gCountReads{false};
static std::atomic<uint64_t> gReadBytes{0};
static std::atomic<uint64_t> gHoldFile{0}, gHoldAfter{0}, gHoldBefore{0};
static std::atomic<uint32_t> gHeldReads{0};
extern "C" ssize_t pread(int descriptor, void *buffer, size_t bytes, off_t offset) {
  using Pread = ssize_t (*)(int, void *, size_t, off_t);
  static const Pread system = reinterpret_cast<Pread>(dlsym(RTLD_NEXT, "pread"));
  struct stat file {};
  if (const uint64_t held = gHoldFile; held && uint64_t(offset) > gHoldAfter && uint64_t(offset) < gHoldBefore &&
                                       !fstat(descriptor, &file) && file.st_ino == held) {
    ++gHeldReads;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  const ssize_t read = system(descriptor, buffer, bytes, offset);
  if (read > 0 && gCountReads.load(std::memory_order_relaxed)) gReadBytes += uint64_t(read);
  return read;
}

namespace {

using splash::metal::AllocationFailure;
using splash::metal::AllocationResult;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBackendError;
using splash::metal::MetalBuffer;
using splash::model::ExpertStore;
using splash::model::ExpertStoreOptions;
using splash::model::ExpertStoreStats;
using splash::model::StreamedBlocks;
using splash::ops::BlockExpertProjection;
using splash::ops::BlockMoeWeights;
using splash::ops::MoE;
using splash::ops::MoeConfig;
using splash::ops::MoeExpertTile;
using splash::ops::MoeLoadPart;
using splash::ops::MoePlan;
using splash::ops::MoeScratch;
using splash::ops::MoeShape;
using splash::ops::QuantizedSegment;
using splash::test::MethodReplacement;
using splash::test::require;
using namespace gguf_reference;
using namespace moe_fixture;

// The shapes the store runs at: 16 experts, top 4, hidden 1024, 512 wide; the
// 35B's 256 experts, top 8, at hidden 256 and 512 wide; Qwen3.8-Flash-Next's
// 512 experts, top 10, hidden 256, 640 wide; and Flint's 256 experts, top 6
// by a sigmoid router, 512 wide, with a shared expert of two ungated slices,
// at hidden 256.
constexpr MoeShape kShapes[] = {{1024, 16, 4, 512},
                                {256, 256, 8, 512},
                                {256, 512, 10, 640},
                                {.hiddenSize = 256,
                                 .experts = 256,
                                 .expertsPerToken = 6,
                                 .expertIntermediateSize = 512,
                                 .router = splash::ops::MoeRouter::SigmoidNormalized,
                                 .sharedSlices = 2,
                                 .sharedGate = false}};

// Qwen3.8-Flash-Next's expert itself, hidden 2560 and 640 wide, in its Q2_0
// (with fewer experts): a row's 80 and 20 groups are spans of the expert
// load's (MOE_EXPERT_LOAD_SPAN) and parts of one, which the shapes above, of
// 8 to 32 groups, are not. Rows are whole tiles at every shape: a valid
// MoeShape's hidden and intermediate sizes are multiples of 64.
constexpr MoeShape kFlashNextExperts{2560, 16, 4, 640};

// Memory a store gets past the slots a test asks for, less than any slot
// takes: the store, which takes the most slots its memory holds, takes
// exactly those.
constexpr uint64_t kSpareBytes = 4096;

// The rows of a decode lane's verify block.
constexpr uint32_t kLaneRows = splash::model::ExecutionLimits::targetVerifyRows;

// A step a block runs: the plan of its rows and, of a decode step, its
// lanes, whose rows (ops::MoeBuffers::lanes), which alone route, make its
// loads a decode step's; a prefill chunk has none.
struct StepPlan final {
  MoePlan plan;
  uint32_t lanes = 0;
  // Each lane's rows of the step.
  std::array<SplashLaneRows, splash::model::ExecutionLimits::maximumBatchWidth> blocks{};
};

// A decode step of `lanes` lanes of `laneRows` rows each, on 8-row tiles.
StepPlan decodeStep(const MoeShape &shape, uint32_t lanes, uint32_t laneRows = kLaneRows) {
  StepPlan step{MoE::plan(shape, lanes * laneRows, MoeConfig{}), lanes, {}};
  for (uint32_t lane = 0; lane < lanes; ++lane) step.blocks[lane] = {lane * laneRows, laneRows};
  return step;
}

// A decode step of 16 rows whose two lanes hold 5 and 3 of them, its other 8
// rows of no lane (VerifyRowsParams), which route no expert.
StepPlan shortLanesStep(const MoeShape &shape) {
  StepPlan step{MoE::plan(shape, 16, MoeConfig{}), 2, {}};
  step.blocks[0] = {0, 5};
  step.blocks[1] = {5, 3};
  return step;
}

// A prefill chunk of `rows` rows on the staged 32-row tiles.
StepPlan prefillStep(const MoeShape &shape, uint32_t rows) {
  return {MoE::plan(shape, rows, MoeConfig{MoeExpertTile::M32})};
}

// `step` as the device's plans run it on the streamed experts of `m`: a
// prefill chunk on the matrix tile where they take it (MoeConfig::matrixTile),
// whose passes read the chunk's rows in place, beside the load and after it,
// with down threadgroups of `downColumnTiles` column tiles; any other step as
// it is.
StepPlan streamedStep(const MetalBackend &backend, const Model &m, const StepPlan &step, uint8_t downColumnTiles) {
  if (step.lanes ||
      splash::ops::KernelCalibration::of(backend.capabilities()).matmulLanes != splash::ops::MatmulLanes::Quads)
    return step;
  return {MoE::plan(m.shape, step.plan.rows(),
                    {.expertTile = MoeExpertTile::M32, .matrixTile = true, .downColumnTiles = downColumnTiles})};
}
// The step of resident experts whose bits `step` gives streamed ones: `step`
// itself on the staged tile, or on the matrix tile too where that sums the
// experts' products in another order (readByEntry).
StepPlan residentStep(const MetalBackend &backend, const Model &m, const StepPlan &step) {
  return moe_fixture::readByEntry(m) ? streamedStep(backend, m, step, 1) : step;
}
// Block `block`'s down column tiles: one in the first's threadgroups, several
// in the second's.
constexpr uint8_t downColumnTiles(uint32_t block) { return block ? splash::ops::kMoeDownColumnTiles : uint8_t{1}; }

// A model's routed experts' native rows written to `file`, gate, up and down
// back to back as a GGUF holds them, and the two blocks of them a store
// streams, two layers of a target.
// Whether an MLX checkpoint stores rows of format f, as its planes.
bool mlxFormat(int f) { return quant_affine_format(f) || f == MXFP4 || f == MXFP8; }

// The planes an MLX checkpoint stores native rows of format f as, which
// readSafetensorsRows interleaves back (model/GgufPreparation.cpp): an
// affine group's codes, its bf16 scale and its bias; an MXFP4 block's codes
// as MLX packs them (element e in bits 4 (e % 2) of byte e / 2) and its E8M0
// scale; an MXFP8 block's E4M3 values and its E8M0 scale.
std::array<std::vector<uint8_t>, 3> mlxPlanes(int f, const std::vector<uint8_t> &native) {
  const uint32_t block = kQuantFormats[f].block_bytes;
  std::array<std::vector<uint8_t>, 3> planes;
  for (size_t at = 0; at < native.size(); at += block) {
    const uint8_t *blk = native.data() + at;
    if (quant_affine_format(f)) {
      planes[0].insert(planes[0].end(), blk + 4, blk + block);
      planes[1].insert(planes[1].end(), blk, blk + 2);
      planes[2].insert(planes[2].end(), blk + 2, blk + 4);
      continue;
    }
    planes[1].push_back(blk[0]);
    if (f == MXFP8) {
      planes[0].insert(planes[0].end(), blk + 1, blk + block);
      continue;
    }
    // A native block_mxfp4's byte l holds element l (low nibble) and l + 16.
    const auto element = [&](uint32_t e) { return e < 16 ? blk[1 + e] & 15 : blk[1 + e - 16] >> 4; };
    for (uint32_t e = 0; e < 32; e += 2) planes[0].push_back(uint8_t(element(e) | element(e + 1) << 4));
  }
  return planes;
}

// The routed experts of a model in a file: each projection's native rows, or
// with `mlx` the planes an MLX checkpoint stores each projection of an MLX
// format as (stacked [experts, rows, ...], as switch_mlp's tensors), or with
// `fused` gate's and up's rows of each expert in turn in one tensor, each
// expert's part of it a source of its own, as a checkpoint's planner takes
// transformers' experts.gate_up_proj (safetensors::Builder::fusedExperts).
struct ExpertFile {
  ExpertFile(const Model &m, std::filesystem::path file, bool mlx = false, bool fused = false)
      : path(std::move(file)) {
    std::vector<uint8_t> bytes;
    std::array<uint64_t, 3> offsets{};
    std::array<std::array<uint64_t, 3>, 3> planeOffsets{};
    std::array<std::array<std::vector<uint8_t>, 3>, 3> planes;
    const uint64_t count = m.shape.experts;
    for (size_t p = 0; p < 3; ++p) {
      offsets[p] = bytes.size();
      if (fused && p < 2) {
        offsets[p] = offsets[0];
        if (p == 1) continue;
        const uint64_t part = m.routed[0].native.size() / count;
        for (uint64_t e = 0; e < count; ++e)
          for (size_t half = 0; half < 2; ++half)
            bytes.insert(bytes.end(), m.routed[half].native.begin() + e * part,
                         m.routed[half].native.begin() + (e + 1) * part);
        continue;
      }
      if (!mlx || !mlxFormat(m.formats[p])) {
        bytes.insert(bytes.end(), m.routed[p].native.begin(), m.routed[p].native.end());
        continue;
      }
      planes[p] = mlxPlanes(m.formats[p], m.routed[p].native);
      for (size_t plane = 0; plane < 3; ++plane) {
        planeOffsets[p][plane] = bytes.size();
        bytes.insert(bytes.end(), planes[p][plane].begin(), planes[p][plane].end());
      }
    }
    splash::test::writeFile(path, bytes);
    source = std::make_shared<splash::model::WeightSource>(path);
    splash::model::gguf::StreamedExperts experts;
    for (size_t p = 0; p < 3; ++p) {
      const Tensor &t = m.routed[p];
      const Fmt f = m.formats[p];
      splash::model::gguf::Repack &repack = experts.projections[p];
      repack.format = f;
      repack.rows = t.rows;
      repack.columns = t.columns;
      if (fused && p < 2) {
        const uint64_t rows = t.rows / count;
        for (uint64_t e = 0; e < count; ++e) {
          repack.sources.push_back({"experts-gate-up", kQuantFormats[f].ggml_type, offsets[p], rows,
                                    rowBytes(f, t.columns), {}, source.get()});
          repack.sources.back().first = (2 * e + p) * rows;
        }
        continue;
      }
      repack.sources.push_back({"experts-" + std::to_string(p), kQuantFormats[f].ggml_type, offsets[p], t.rows,
                                rowBytes(f, t.columns), {}, source.get()});
      if (planes[p][0].empty()) continue;
      // The types MLX stores the planes in: U32 codes, and an affine
      // format's bf16 scales and biases or an MXFP format's U8 exponents.
      const std::array<std::string, 3> dtypes{"U32", quant_affine_format(f) ? "BF16" : "U8", "BF16"};
      for (size_t plane = 0; plane < 3; ++plane)
        tensors[p][plane] = {source.get(), dtypes[plane], {}, planeOffsets[p][plane], planes[p][plane].size()};
      repack.sources.back().safetensors = {&tensors[p][0], &tensors[p][1],
                                           planes[p][2].empty() ? nullptr : &tensors[p][2]};
    }
    blocks.blocks = {experts, experts};
    blocks.sources = source;
    blocks.checks = {[file = source.get()] { file->checkUnchanged(); }};
  }
  ExpertFile(const ExpertFile &) = delete;
  ExpertFile &operator=(const ExpertFile &) = delete;

  std::filesystem::path path;
  std::shared_ptr<splash::model::WeightSource> source;
  std::array<std::array<splash::model::SourceTensor, 3>, 3> tensors;
  StreamedBlocks blocks;
};

// The bytes of `slots` experts of the model's formats in one chunk, each
// plane in a region of its own (model/ExpertStore.cpp), which a size's
// chunks of those slots take as well.
uint64_t arenaBytes(const Model &m, uint64_t slots) {
  uint64_t bytes = 0;
  for (size_t p = 0; p < 3; ++p) {
    const splash::model::GgufPlaneBytes planes = splash::model::ggufPlaneBytes(
        kQuantFormats[m.formats[p]], m.routed[p].rows / m.shape.experts, m.routed[p].columns);
    for (const uint64_t plane : {planes.plane0, planes.plane1, planes.meta})
      bytes += splash::model::alignWeightOffset(slots * plane);
  }
  return bytes;
}

// The readers every store of the test reads on.
const std::shared_ptr<splash::model::SsdReaders> &readers() {
  static const auto shared = std::make_shared<splash::model::SsdReaders>(splash::model::kSsdReaders);
  return shared;
}

// The options of a store of `blocks` whose chunks hold `arena` bytes of slots
// (ExpertStoreOptions::memoryBytes: the slots, its staging and tables).
ExpertStoreOptions storeOptions(uint64_t arena, const StreamedBlocks &blocks, const MoeShape &shape) {
  return {.memoryBytes = arena + ExpertStore::fixedBytes(blocks, shape), .readers = readers()};
}

// At the 35B shape each 40-block table occupies 40 KiB before Metal
// rounds it. MLX's source table also crosses a host page.
void checkStoreAllocation(MetalBackend &backend, const std::filesystem::path &directory) {
  std::mt19937 rng(422);
  const MoeShape &shape = kShapes[1];
  for (const auto [format, mlx] : {std::pair{int(Q4K), false}, std::pair{int(GGUF_FMT_AF4G64), true}}) {
    const Model m = makeModel(backend, shape, format, true, rng);
    ExpertFile file(m, directory / "allocation.bin", mlx);
    file.blocks.blocks.resize(40, file.blocks.blocks.front());
    const uint64_t bytes = ExpertStore::minimumBytes(file.blocks, shape);
    const uint64_t before = backend.memoryStats().allocatedBytes;
    ExpertStore store(backend, file.blocks, shape, {.memoryBytes = bytes, .readers = readers()});
    require(store.stats().liveBytes == bytes && backend.memoryStats().allocatedBytes - before == bytes,
            "the minimum expert store must match the bytes Metal allocates");
  }
}

// A floor spanning several buffers can still cover every expert. No
// alternate file should be opened until some expert can actually miss.
void splitFloorFileCache(MetalBackend &backend, const std::filesystem::path &directory) {
  const MoeShape &shape = kShapes[0];
  std::mt19937 rng(482);
  const Model m = makeModel(backend, shape, Q5K, true, rng);
  ExpertFile file(m, directory / "split-floor.bin");
  const auto descriptors = [&] {
    struct stat source {};
    require(!fstat(file.source->descriptor(), &source), "missing expert fixture descriptor");
    int count = 0;
    const int limit = getdtablesize();
    for (int fd = 0; fd < limit; ++fd) {
      struct stat status {};
      if (!fstat(fd, &status) && status.st_dev == source.st_dev && status.st_ino == source.st_ino) ++count;
    }
    return count;
  };
  ExpertStoreOptions options = storeOptions(arenaBytes(m, 2 * shape.experts), file.blocks, shape);
  options.bufferBytes = arenaBytes(m, shape.experts);
  options.fileCache = true;
  options.floorBytes = options.memoryBytes;
  {
    ExpertStore full(backend, file.blocks, shape, options);
    require(full.stats().chunks >= 2 && full.stats().slots == 2 * shape.experts, "fixture needs a split full floor");
    require(descriptors() == 1, "a full floor reopened its expert file");
  }
  options.floorBytes = ExpertStore::fixedBytes(file.blocks, shape) + arenaBytes(m, shape.experts);
  ExpertStore partial(backend, file.blocks, shape, options);
  require(descriptors() == 2, "the streamed blocks did not share one cached descriptor");
}

// A store built at its floor taken to its cap, as the engine's ledger takes
// it before Ready (MemoryGovernor::growToTargets): the cases that load into
// every slot start from it.
void growToCap(ExpertStore &store) {
  while (store.stats().growUnitBytes)
    require(static_cast<bool>(store.growTowardCap(splash::test::admitAll)), "a store's growth to its cap was refused");
}

// Whether a load of `rows` rows is a long chunk's (ExpertStore.cpp's
// kLongChunkRoutes), which reads every expert of its next block ahead.
bool longChunk(const MoeShape &shape, uint32_t rows) {
  return uint64_t{rows} * shape.expertsPerToken >= 3ULL * shape.experts;
}

// The host steps of a load of `rows` rows, a round each: the staging places
// the experts of a block a decode cycle's rows may route, and at least two; a
// load of at most a cycle's rows, which they hold, stages them all in one
// round, any other load half of them a round. A long chunk's load whose next
// block streams (`nextStreams`) reads it ahead in one step more.
uint32_t loadSteps(const MoeShape &shape, uint32_t rows, bool nextStreams) {
  // The store's (ExpertStore.cpp's kCycleRows), fewer than four 16-row lanes'.
  constexpr uint32_t cycleRows = 32;
  const uint64_t places =
      std::max<uint64_t>(2, std::min<uint64_t>(shape.experts, uint64_t{cycleRows} * shape.expertsPerToken));
  const uint64_t routable = std::min<uint64_t>(shape.experts, uint64_t{rows} * shape.expertsPerToken);
  const uint64_t perRound = rows <= cycleRows ? places : places / 2;
  return static_cast<uint32_t>((routable + perRound - 1) / perRound) + (longChunk(shape, rows) && nextStreams);
}

// A step's rows of input and residual, drawn from `rng`, and its output, fresh.
void freshRows(MetalBackend &backend, Buffers &b, const MoeShape &shape, std::mt19937 &rng) {
  b.input = activations(uint64_t{kMaximumRows} * shape.hiddenSize, rng);
  b.residual = activations(uint64_t{kMaximumRows} * shape.hiddenSize, rng);
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * shape.hiddenSize * 2, "moe-output");
}

// A step's buffers routing its decode lanes' rows, or none.
void verifyLanes(MetalBackend &backend, Buffers &b, const StepPlan &step) {
  b.moe.lanes = step.lanes;
  b.moe.laneRows =
      step.lanes ? upload(backend, step.blocks.data(), step.blocks.size() * sizeof(SplashLaneRows), "lane-rows")
                 : MetalBuffer{};
}

// The output rows of one MoE dispatch of `weights` over the first rows of a
// step's input, routing a decode step's lanes' verify blocks.
std::vector<uint16_t> runWeights(MetalBackend &backend, const BlockMoeWeights &weights, Buffers &b,
                                 const StepPlan &step) {
  const MoePlan &plan = step.plan;
  allocate(backend, b, plan);
  std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
  verifyLanes(backend, b, step);
  CommandGraph graph;
  splash::test::addMoeStep(graph, b.moe, weights, plan);
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  const auto *output = static_cast<const uint16_t *>(b.moe.output.contents());
  return {output, output + uint64_t{plan.rows()} * plan.shape().hiddenSize};
}

// The chunk of `chunks` that holds `slot`, and the slot's place in it: the
// floor chunk below floorSlots, an elastic chunk from it on
// (metal/abi/MoE.h).
std::pair<uint32_t, uint32_t> chunkOf(const splash::ops::ExpertChunks &chunks, uint32_t slot) {
  if (slot < chunks.floorSlots()) return {0, slot};
  const uint32_t elastic = slot - chunks.floorSlots();
  return {1 + elastic / chunks.chunkSlots(), elastic % chunks.chunkSlots()};
}

// Every expert the last dispatch routed holds its slot's planes, in the
// slot's chunk, as the reference repacked them: those of every row of a
// prompt chunk, and of a decode step's lanes' rows (b.moe.laneRows), a row
// of no lane routing none.
bool slotsHoldTheirExperts(const Model &m, const BlockMoeWeights &streamed, const Buffers &b, const MoePlan &plan) {
  const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
  const auto *table = static_cast<const uint32_t *>(streamed.slotTable.contents());
  const std::vector<MetalBuffer> &chunks = *streamed.chunks.planes();
  const BlockExpertProjection *resident[] = {&m.weights.gate, &m.weights.up, &m.weights.down};
  const auto *lanes = b.moe.lanes ? static_cast<const SplashLaneRows *>(b.moe.laneRows.contents()) : nullptr;
  const auto routed = [&](uint64_t row) {
    bool laid = !lanes;
    for (uint32_t lane = 0; lane < b.moe.lanes; ++lane)
      laid = laid || (row >= lanes[lane].first && row < uint64_t{lanes[lane].first} + lanes[lane].rows);
    return laid;
  };
  for (uint64_t route = 0; route < uint64_t{plan.rows()} * m.shape.routesPerToken(); ++route) {
    const uint32_t expert = selected[route];
    if (expert >= m.shape.experts || !routed(route / m.shape.routesPerToken())) continue;
    const auto [chunk, local] = chunkOf(streamed.chunks, table[expert]);
    for (size_t p = 0; p < 3; ++p) {
      const QuantizedSegment &experts = resident[p]->routed;
      const uint64_t rows = experts.outputSize / m.shape.experts;
      const splash::model::GgufPlaneBytes planes =
          splash::model::ggufPlaneBytes(kQuantFormats[experts.formatId], rows, experts.inputSize);
      const MetalBuffer *want[] = {&experts.plane0, &experts.plane1, &experts.meta};
      const uint64_t bytes[] = {planes.plane0, planes.plane1, planes.meta};
      for (size_t plane = 0; plane < 3; ++plane) {
        if (!bytes[plane]) continue;
        const MetalBuffer &region = chunks[uint64_t{chunk} * MOE_EXPERT_CHUNK_ADDRESSES + p * 3 + plane];
        const auto *got = static_cast<const uint8_t *>(region.contents()) + local * bytes[plane];
        const auto *wanted = static_cast<const uint8_t *>(want[plane]->contents()) + expert * bytes[plane];
        if (std::memcmp(got, wanted, bytes[plane])) return false;
      }
    }
  }
  return true;
}

// A format of experts and whether an MLX checkpoint stores them (its stored planes) rather than a GGUF.
using StreamedFormat = std::pair<int, bool>;
// GGUF experts, then an MLX checkpoint's: affine gate and up in 4 bits in groups of 32 and of 64 (mlx-lm's
// default), 3, 2 and 8 bits (and down in the next affine format that fits), mxfp4's and mxfp8's.
int streamedExperts(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory,
                    std::initializer_list<StreamedFormat> formatList = {
                        {IQ2S, false}, {IQ3S, false}, {IQ3XXS, false}, {Q4K, false}, {Q80, false}, {IQ4NL, false},
                        {MXFP4, false}, {Q20, false}, {GGUF_FMT_AF4G32, true}, {GGUF_FMT_AF4G64, true},
                        {GGUF_FMT_AF3G64, true}, {GGUF_FMT_AF2G64, true}, {GGUF_FMT_AF8G32, true}, {MXFP4, true},
                        {MXFP8, true}}) {
  std::mt19937 rng(211);
  int failures = 0;
  uint64_t decodePrefetched = 0;
  for (const auto [f, mlx] : formatList) {
    const Model m = makeModel(backend, shape, f, true, rng);
    const std::string formats = formatNames(m) + (mlx ? " (MLX)" : "");
    ExpertFile file(m, directory / "experts.bin", mlx);
    const uint64_t slots = shape.experts + 3;
    ExpertStoreOptions options = storeOptions(arenaBytes(m, slots) + kSpareBytes, file.blocks, shape);
    options.fileCache = mlx;
    ExpertStore store(backend, file.blocks, shape, options);
    growToCap(store);
    require(store.stats().slots == slots, formats + ": the store holds another number of slots");
    std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
    for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
    Buffers b;
    const int before = failures;
    // Decode steps of one to four lanes, and of lanes that hold fewer rows
    // than their step, and prefill chunks of fresh rows, the two blocks
    // taking turns, so each block's load evicts the other's experts; the long
    // chunks' first blocks read the second's ahead, and the first blocks of
    // steps of at most a cycle's rows (9 and 27) predict it. A decode step's
    // blocks read the same rows, so the first block (the first layer)
    // predicts the second's routes exactly (both have the same router) and
    // reads one missing expert ahead. The streamed experts run the steps as the device's
    // plans do (streamedStep), the resident ones on the staged tile where its
    // bits are theirs (residentStep).
    const StepPlan plans[] = {decodeStep(shape, 1), decodeStep(shape, 4), prefillStep(shape, 27),
                              prefillStep(shape, kRaggedChunkRows), decodeStep(shape, 3), prefillStep(shape, 9),
                              shortLanesStep(shape), decodeStep(shape, 2), prefillStep(shape, 64)};
    uint32_t index = 0;
    std::array<uint64_t, 2> rounds{};
    for (const StepPlan &step : plans)
      for (uint32_t block = 0; block < 2; ++block, ++index) {
        rounds[step.lanes ? 1 : 0] += loadSteps(shape, step.plan.rows(), block == 0);
        const bool prefill = !step.lanes;
        const uint64_t beforePrefetch = store.stats().uses[1].prefetched;
        if (block == 0 || prefill) freshRows(backend, b, shape, rng);
        const std::string label = formats + (prefill ? " prefill rows=" : " decode rows=") +
                                  std::to_string(step.plan.rows()) + " block " + std::to_string(block);
        const std::vector<uint16_t> want = runWeights(backend, m.weights, b, residentStep(backend, m, step));
        const std::vector<uint16_t> got =
            runWeights(backend, streamed[block], b, streamedStep(backend, m, step, downColumnTiles(block)));
        // One round on both blocks leaves only the prediction of block 1.
        // Wider steps also read ahead the next round of the same block.
        if (!prefill && block == 1 && loadSteps(shape, step.plan.rows(), true) == 1 &&
            store.stats().uses[1].prefetched > beforePrefetch + 1) {
          printf("  %s: read ahead more than one predicted expert FAIL\n", label.c_str());
          ++failures;
        }
        if (got != want) {
          printf("  %s: streamed experts' output differs from the resident experts' FAIL\n", label.c_str());
          ++failures;
        } else if (!slotsHoldTheirExperts(m, streamed[block], b, step.plan)) {
          printf("  %s: a routed expert's slot differs from its reference planes FAIL\n", label.c_str());
          ++failures;
        }
      }
    const ExpertStoreStats stats = store.stats();
    uint64_t loads = 0, routed = 0, read = 0;
    for (const ExpertStoreStats::Use &use : stats.uses) {
      loads += use.loads;
      routed += use.routed;
      read += use.read;
    }
    // Every projection is read from the file as it stores it, an MLX
    // format's planes or native rows, none built on the CPU: the store reads
    // a projection as stored where one of these finds it so (ExpertStore.cpp).
    for (const splash::model::gguf::StreamedExperts &experts : file.blocks.blocks)
      for (const splash::model::gguf::Repack &repack : experts.projections)
        if (!splash::model::storedPlanes(repack) && !splash::model::storedRepackRows(repack, 0, repack.rows)) {
          printf("  %s: a projection's experts are not read as the file stores them FAIL\n", formats.c_str());
          ++failures;
        }
    const ExpertStoreStats::Use &prefill = stats.uses[0], &decode = stats.uses[1];
    decodePrefetched += decode.prefetched;
    // A decode step's prediction names exactly the experts its next block's
    // load routes, a row of no lane's none (a prompt chunk's next block reads
    // fresh rows): where no decode step is a long chunk's, every expert a
    // decode step read ahead whole, that load found read ahead.
    const bool predictsAlone = !longChunk(shape, 4 * kLaneRows);
    if (loads != index || read <= stats.slots || stats.resident > stats.slots || routed < read || !prefill.loads ||
        !decode.loads || !prefill.prefetched || prefill.prefetched > prefill.read || decode.prefetched > decode.read ||
        prefill.readAhead < prefill.prefetched || decode.readAhead < decode.prefetched ||
        (predictsAlone && decode.readAhead != decode.prefetched) || !stats.failure.empty()) {
      printf("  %s: %llu loads routed %llu experts and read %llu (ahead: prefill %llu of %llu, decode %llu of %llu) "
             "into %llu slots%s%s FAIL\n",
             formats.c_str(), (unsigned long long)loads, (unsigned long long)routed, (unsigned long long)read,
             (unsigned long long)prefill.prefetched, (unsigned long long)prefill.readAhead,
             (unsigned long long)decode.prefetched, (unsigned long long)decode.readAhead,
             (unsigned long long)stats.slots, stats.failure.empty() ? "" : ", failed: ", stats.failure.c_str());
      ++failures;
    }
    // Every round of a load is one host step, whose round trip its command's
    // completion reported.
    for (size_t use = 0; use < 2; ++use)
      if (const ExpertStoreStats::Use &counted = stats.uses[use];
          counted.pickup.count != rounds[use] || counted.work.count != rounds[use] ||
          counted.resume.count != rounds[use]) {
        printf("  %s: %llu loads in %llu rounds reported %llu/%llu/%llu host-step round trips FAIL\n",
               formats.c_str(), (unsigned long long)counted.loads, (unsigned long long)rounds[use],
               (unsigned long long)counted.pickup.count, (unsigned long long)counted.work.count,
               (unsigned long long)counted.resume.count);
        ++failures;
      }
    printf("%-26s streamed decode B1-4, prefill 9/27/64/263 over two blocks: %llu of %llu routed experts read in "
           "%llu rounds (ahead: prefill %llu, decode %llu of %llu), %.1f MiB read, bitwise the resident "
           "experts' %s\n",
           formats.c_str(), (unsigned long long)read, (unsigned long long)routed,
           (unsigned long long)(rounds[0] + rounds[1]), (unsigned long long)prefill.prefetched,
           (unsigned long long)decode.prefetched, (unsigned long long)decode.read,
           double(prefill.readBytes + decode.readBytes) / (1 << 20), failures > before ? "FAIL" : "ok");
  }
  // The first block's prediction is exact, and the second block's load
  // follows it by two commands: some of its misses were read ahead whole.
  if (!decodePrefetched) {
    printf("  streamed decode steps never copied a predicted expert read ahead FAIL\n");
    ++failures;
  }
  return failures;
}

// A long prefill chunk's loads are recycled before the experts a decode step
// routed: three blocks share the slots of one block and the decode step's
// experts and three slots, and after a decode step of the last block two
// long chunks of the others load every expert of each, yet the same decode
// step reads nothing again (one recency order would evict its experts for
// the second chunk).
int streamedChunkOrder(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(213);
  const Model m = makeModel(backend, shape, Q4K, true, rng);
  ExpertFile file(m, directory / "experts.bin");
  StreamedBlocks blocks = file.blocks;
  blocks.blocks.push_back(blocks.blocks.front());
  Buffers b;
  const StepPlan decode = decodeStep(shape, 1);
  const StepPlan chunk = prefillStep(shape, kRaggedChunkRows);
  freshRows(backend, b, shape, rng);
  const std::vector<float> decodeInput = b.input, decodeResidual = b.residual;
  // The resident experts' routing of the decode rows.
  static_cast<void>(runWeights(backend, m.weights, b, decode));
  const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
  std::set<uint32_t> routed;
  for (uint32_t route = 0; route < decode.plan.rows() * shape.routesPerToken(); ++route)
    if (selected[route] < shape.experts) routed.insert(selected[route]);
  const uint64_t slots = shape.experts + routed.size() + 3;
  ExpertStore store(backend, blocks, shape, storeOptions(arenaBytes(m, slots) + kSpareBytes, blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 3> streamed{m.weights, m.weights, m.weights};
  for (uint32_t block = 0; block < 3; ++block) store.bind(block, streamed[block]);
  int failures = 0;
  const auto run = [&](uint32_t block, const StepPlan &plan, const std::string &label) {
    const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
    if (runWeights(backend, streamed[block], b, plan) != want) {
      printf("  streamed chunk order, %s: output differs from the resident experts' FAIL\n", label.c_str());
      ++failures;
    }
  };
  const auto decodeAgain = [&](const std::string &label) {
    b.input = decodeInput;
    b.residual = decodeResidual;
    b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
    b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
    run(2, decode, label);
  };
  decodeAgain("decode step");
  const uint64_t decodeRead = store.stats().uses[1].read;
  freshRows(backend, b, shape, rng);
  run(0, chunk, "first chunk");
  freshRows(backend, b, shape, rng);
  run(1, chunk, "second chunk");
  decodeAgain("decode step again");
  const ExpertStoreStats stats = store.stats();
  const uint64_t again = stats.uses[1].read - decodeRead;
  if (stats.slots != slots || decodeRead != routed.size() || again) {
    printf("  streamed chunk order: %llu slots, the decode step read %llu of %zu experts, again %llu FAIL\n",
           (unsigned long long)stats.slots, (unsigned long long)decodeRead, routed.size(), (unsigned long long)again);
    ++failures;
  }
  printf("streamed experts: a decode step's %zu experts outlive two long chunks of other blocks in %llu slots %s\n",
         routed.size(), (unsigned long long)slots, failures ? "FAIL" : "ok");
  return failures;
}

// Steps of one block that share a load and the scratch their expert passes
// gather into and write, as the chunks of a layer-major prefill group do
// (QwenTarget::addPrefillLayers, model::targetGroupTensor): each routes into
// routing scratch of its own, one load of their rows' rounds stages the union
// of their experts beside the first step's work on the experts resident
// before it, and each step's work then runs through its combine before the
// next step's begins, which gives the resident experts' bits (residentStep) on
// the passes the device's plans run (streamedStep). The two blocks
// take turns, so each union evicts the other block's experts; each load
// counts once.
int streamedUnionLoads(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(215);
  int failures = 0;
  for (const Fmt f : {Q4K, IQ3XXS}) {
    const Model m = makeModel(backend, shape, f, true, rng);
    ExpertFile file(m, directory / "experts.bin");
    const uint64_t slots = shape.experts + 3;
    ExpertStore store(backend, file.blocks, shape,
                      storeOptions(arenaBytes(m, slots) + kSpareBytes, file.blocks, shape));
    growToCap(store);
    std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
    for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
    constexpr std::array<uint32_t, 3> kRows{kRaggedChunkRows, 27, 9};
    std::array<Buffers, kRows.size()> steps;
    const int before = failures;
    for (uint32_t turn = 0; turn < 4; ++turn) {
      const uint32_t block = turn % 2;
      std::vector<std::vector<uint16_t>> want;
      std::vector<StepPlan> plans;
      for (size_t step = 0; step < steps.size(); ++step) {
        Buffers &b = steps[step];
        freshRows(backend, b, shape, rng);
        const StepPlan chunk = prefillStep(shape, kRows[step]);
        want.push_back(runWeights(backend, m.weights, b, residentStep(backend, m, chunk)));
        std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
        plans.push_back(streamedStep(backend, m, chunk, downColumnTiles(block)));
        allocate(backend, b, plans.back().plan);
      }
      std::vector<MoeLoadPart> parts;
      for (size_t step = 0; step < steps.size(); ++step) parts.push_back({&steps[step].moe, &plans[step].plan});
      // The first step's, of the most rows, is the scratch they share.
      for (size_t step = 1; step < steps.size(); ++step)
        for (const auto shared :
             {&MoeScratch::groupedInput, &MoeScratch::expertIntermediate, &MoeScratch::expertOutput})
          steps[step].moe.scratch.*shared = steps[0].moe.scratch.*shared;
      const ExpertStoreStats::Use used = store.stats().uses[0];
      CommandGraph graph;
      for (size_t step = 0; step < steps.size(); ++step)
        MoE::addRouting(graph, steps[step].moe, streamed[block], plans[step].plan);
      store.addLoad(graph, parts, block,
                    [&] { MoE::addResident(graph, steps[0].moe, streamed[block], plans[0].plan); });
      for (size_t step = 0; step < steps.size(); ++step) {
        if (step) MoE::addResident(graph, steps[step].moe, streamed[block], plans[step].plan);
        MoE::addRouted(graph, steps[step].moe, streamed[block], plans[step].plan);
      }
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
      for (size_t step = 0; step < steps.size(); ++step) {
        const auto *output = static_cast<const uint16_t *>(steps[step].moe.output.contents());
        if (!std::equal(want[step].begin(), want[step].end(), output) ||
            !slotsHoldTheirExperts(m, streamed[block], steps[step], plans[step].plan)) {
          printf("  %s block %u step of %u rows: a union load's output or slots differ from the resident "
                 "experts' FAIL\n",
                 fmtName(f), block, kRows[step]);
          ++failures;
        }
      }
      const ExpertStoreStats::Use &use = store.stats().uses[0];
      const uint32_t rounds = loadSteps(shape, kRows[0] + kRows[1] + kRows[2], block == 0);
      if (use.loads != used.loads + 1 || use.pickup.count != used.pickup.count + rounds) {
        printf("  %s: a union load counted %llu loads in %llu host steps, not %u FAIL\n", fmtName(f),
               (unsigned long long)(use.loads - used.loads),
               (unsigned long long)(use.pickup.count - used.pickup.count), rounds);
        ++failures;
      }
    }
    printf("%-20s streamed union loads of three steps (263/27/9 rows) over shared expert scratch, two blocks in "
           "turn, one load each: bitwise the resident experts' %s\n",
           fmtName(f), failures > before ? "FAIL" : "ok");
  }
  return failures;
}

// Once armed, the command buffer that raises a command's first host step's
// event (its value 1) never raises it and fails once it ends, as a buffer the
// GPU faults in, or whose wait Metal times out, does.
std::atomic<bool> faultFirstStep{false};
std::atomic<void *> faulted{nullptr};
IMP originalSignal = nullptr, originalStatus = nullptr, originalError = nullptr;

void signalUnlessFaulted(id command, SEL selector, id<MTLSharedEvent> event, uint64_t value) {
  if (value != 1 || !faultFirstStep.exchange(false)) {
    reinterpret_cast<void (*)(id, SEL, id<MTLSharedEvent>, uint64_t)>(originalSignal)(command, selector, event, value);
    return;
  }
  [command addCompletedHandler:^(id<MTLCommandBuffer> ended) {
    faulted.store((__bridge void *)ended);
  }];
}

MTLCommandBufferStatus faultedStatus(id command, SEL selector) {
  if ((__bridge void *)command == faulted.load()) return MTLCommandBufferStatusError;
  return reinterpret_cast<MTLCommandBufferStatus (*)(id, SEL)>(originalStatus)(command, selector);
}

NSError *faultedError(id command, SEL selector) {
  if ((__bridge void *)command == faulted.load())
    return [NSError errorWithDomain:MTLCommandBufferErrorDomain
                               code:MTLCommandBufferErrorTimeout
                           userInfo:@{NSLocalizedDescriptionKey : @"test timeout before a load's first round"}];
  return reinterpret_cast<NSError *(*)(id, SEL)>(originalError)(command, selector);
}

// A command buffer that fails before a load's first round (a GPU fault, or a
// wait Metal times out) leaves the round unrun: the load's later rounds do
// not run either, and the command fails with that buffer's error alone, not
// with a round of the load following another block's load. Block 0's long
// chunk loads, then block 1's, in rounds, with the buffer before its first
// round failing.
int streamedFaultBeforeRound(const std::string &metallibPath, const MoeShape &shape,
                             const std::filesystem::path &directory) {
  std::mt19937 rng(217);
  MetalBackend backend(metallibPath);
  const Model m = makeModel(backend, shape, Q4K, true, rng);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts;
  ExpertStore store(backend, file.blocks, shape, storeOptions(arenaBytes(m, slots), file.blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  Buffers b;
  freshRows(backend, b, shape, rng);
  const StepPlan chunk = prefillStep(shape, kRaggedChunkRows);
  static_cast<void>(runWeights(backend, streamed[0], b, chunk));
  std::string error;
  {
    id<MTLCommandBuffer> command = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
    MethodReplacement signal(command, @selector(encodeSignalEvent:value:),
                             reinterpret_cast<IMP>(signalUnlessFaulted));
    originalSignal = signal.original;
    MethodReplacement status(command, @selector(status), reinterpret_cast<IMP>(faultedStatus));
    originalStatus = status.original;
    MethodReplacement failure(command, @selector(error), reinterpret_cast<IMP>(faultedError));
    originalError = failure.original;
    faultFirstStep = true;
    try {
      static_cast<void>(runWeights(backend, streamed[1], b, chunk));
    } catch (const MetalBackendError &caught) {
      error = caught.what();
    }
  }
  faultFirstStep = false;
  faulted.store(nullptr);
  const uint32_t rounds = loadSteps(shape, chunk.plan.rows(), false);
  if (rounds < 2 || error.find("test timeout before a load's first round") == std::string::npos ||
      error.find("host step failed") != std::string::npos) {
    printf("  a buffer that failed before block 1's load of %u rounds failed its command with \"%s\" FAIL\n", rounds,
           error.c_str());
    return 1;
  }
  printf("streamed experts: a buffer that fails before a load's first round fails its command alone, the load's %u "
         "rounds not run ok\n",
         rounds);
  return 0;
}

// A size of one block in a format of its own (a layer a dynamic quantization
// gave other formats) holds every one of its experts: the store reads them
// when it is built and again when it is restored, and that block's steps
// load nothing (no host step, no read), while each load of the streamed size
// runs its rounds. It is its floor chunk alone: under a largest buffer of
// exactly its experts' bytes the store takes it, and under one a byte
// smaller refuses it. Each step gives the resident experts' bits.
int streamedLoneBlockSize(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(219);
  const Model trunk = makeModel(backend, shape, Q4K, true, rng), head = makeModel(backend, shape, Q80, true, rng);
  ExpertFile trunkFile(trunk, directory / "trunk.bin"), headFile(head, directory / "head.bin");
  StreamedBlocks blocks = trunkFile.blocks;
  blocks.blocks.push_back(headFile.blocks.blocks.front());
  blocks.checks.push_back(headFile.blocks.checks.front());
  const uint64_t trunkSlots = shape.experts + 3;
  ExpertStoreOptions options =
      storeOptions(arenaBytes(trunk, trunkSlots) + arenaBytes(head, shape.experts) + kSpareBytes, blocks, shape);
  options.bufferBytes = arenaBytes(head, shape.experts) - 1;
  splash::test::rejects([&] { ExpertStore refused(backend, blocks, shape, options); },
                        "more than the device's largest buffer",
                        "a size of one block larger than the largest buffer was taken");
  ++options.bufferBytes;
  ExpertStore store(backend, blocks, shape, options);
  growToCap(store);
  require(store.stats().slots == trunkSlots + shape.experts && store.stats().resident == shape.experts,
          "a size of one block holds another number of slots, or not every expert of its block");
  std::array<BlockMoeWeights, 3> streamed{trunk.weights, trunk.weights, head.weights};
  for (uint32_t block = 0; block < 3; ++block) store.bind(block, streamed[block]);
  require(streamed[0].stream && streamed[1].stream && !streamed[2].stream,
          "a block of a size of one block streams, or a streamed block does not");
  const splash::ops::ExpertChunks &lone = streamed[2].chunks;
  require(lone.planes()->size() == MOE_EXPERT_CHUNK_ADDRESSES && lone.floorSlots() == shape.experts,
          "a size of one block is not its floor chunk alone");
  const StepPlan chunk = prefillStep(shape, kRaggedChunkRows);
  const StepPlan decode = decodeStep(shape, 1);
  int failures = 0;
  const struct Step {
    uint32_t block;
    const StepPlan *plan;
    bool restores; // after a release and a restore of the store
  } steps[] = {{0, &chunk, false}, {2, &chunk, false}, {2, &decode, false},
               {1, &chunk, false}, {2, &chunk, true},  {0, &decode, false}};
  for (const Step &step : steps) {
    if (step.restores) {
      store.release();
      require(store.restore(splash::test::admitAll) && store.stats().resident == shape.experts,
              "a restored store does not hold every expert of a size of one block");
    }
    const Model &m = step.block == 2 ? head : trunk;
    Buffers b;
    freshRows(backend, b, shape, rng);
    const std::vector<uint16_t> want = runWeights(backend, m.weights, b, *step.plan);
    const ExpertStoreStats before = store.stats();
    const std::vector<uint16_t> got = runWeights(backend, streamed[step.block], b, *step.plan);
    const ExpertStoreStats after = store.stats();
    uint64_t hostSteps = 0, read = 0;
    for (size_t use = 0; use < 2; ++use) {
      hostSteps += after.uses[use].pickup.count - before.uses[use].pickup.count;
      read += after.uses[use].read - before.uses[use].read;
    }
    if (got != want || !slotsHoldTheirExperts(m, streamed[step.block], b, step.plan->plan) ||
        hostSteps != (step.block == 2 ? 0 : loadSteps(shape, step.plan->plan.rows(), step.block == 0)) ||
        (step.block == 2 && read)) {
      printf("  block %u%s: %llu host steps read %llu experts, or its output or slots differ from the resident "
             "experts' FAIL\n",
             step.block, step.restores ? " after a restore" : "", (unsigned long long)hostSteps,
             (unsigned long long)read);
      ++failures;
    }
  }
  printf("streamed experts beside a size of one block, which holds every expert and loads none, before and after "
         "a restore: bitwise the resident experts' %s\n",
         failures ? "FAIL" : "ok");
  return failures;
}

// Long prefill chunks load in rounds through half the staging each, the
// readers reading the next round's experts ahead into the other half while
// the GPU repacks, and after the last round the next block's: a store of
// two blocks' slots holds both blocks' experts, so a decode step of the first
// chunk's rows after the chunks reads nothing. A release while the
// read-ahead of the second block's experts runs ends it: the chunks after the
// restore read every expert they route again, and so does a decode step of
// the most lanes' most rows (model::ExecutionLimits::stepRows) after another
// release, in the rounds its rows take. Each step gives the resident experts'
// bits, and each load's host steps are its rounds.
int streamedRounds(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(221);
  const Model m = makeModel(backend, shape, Q4K, true, rng);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts;
  ExpertStore store(backend, file.blocks, shape, storeOptions(arenaBytes(m, slots), file.blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  const StepPlan decode = decodeStep(shape, 1);
  constexpr uint32_t kLanes = splash::model::ExecutionLimits::maximumBatchWidth;
  const StepPlan wideDecode = decodeStep(shape, kLanes, splash::model::ExecutionLimits::stepRows(kLanes) / kLanes);
  const StepPlan chunk = prefillStep(shape, kRaggedChunkRows);
  int failures = 0;
  const struct Step {
    uint32_t block;
    const StepPlan &plan;
    bool releases; // before the step, while the read-ahead of a step before runs
    bool reads;    // every expert it routes, of fresh rows; else none, of the first chunk's rows
  } steps[] = {{0, chunk, false, true},  {1, chunk, false, true}, {0, decode, false, false},
               {0, chunk, true, true},   {1, chunk, true, true},  {0, wideDecode, true, true}};
  Buffers b;
  std::vector<float> firstInput, firstResidual;
  for (const Step &step : steps) {
    if (step.releases) {
      store.release();
      require(store.restore(splash::test::admitAll), "the store was not restored");
    }
    const StepPlan &plan = step.plan;
    if (step.reads) {
      freshRows(backend, b, shape, rng);
      if (firstInput.empty()) {
        firstInput = b.input;
        firstResidual = b.residual;
      }
    } else {
      b.input = firstInput;
      b.residual = firstResidual;
      b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
      b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
    }
    const size_t useIndex = plan.lanes ? 1 : 0;
    const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
    const ExpertStoreStats::Use used = store.stats().uses[useIndex];
    const std::vector<uint16_t> got = runWeights(backend, streamed[step.block], b, plan);
    const ExpertStoreStats::Use &use = store.stats().uses[useIndex];
    const uint64_t hostSteps = use.pickup.count - used.pickup.count, read = use.read - used.read,
                   routed = use.routed - used.routed;
    const uint32_t rounds = loadSteps(shape, plan.plan.rows(), step.block == 0);
    if (got != want || !slotsHoldTheirExperts(m, streamed[step.block], b, plan.plan) || hostSteps != rounds ||
        read != (step.reads ? routed : 0) || !store.stats().failure.empty()) {
      printf("  block %u %s of %u rows%s: %llu host steps of %u rounds, %llu of %llu routed experts read, or its "
             "output or slots differ from the resident experts' FAIL\n",
             step.block, plan.lanes ? "decode step" : "chunk", plan.plan.rows(),
             step.releases ? " after a release" : "", (unsigned long long)hostSteps, rounds, (unsigned long long)read,
             (unsigned long long)routed);
      ++failures;
    }
  }
  printf("streamed experts loading long chunks in %u rounds through a staging of %llu KiB, across a release, and a "
         "decode step of %u rows in %u: bitwise the resident experts' %s\n",
         loadSteps(shape, chunk.plan.rows(), false), (unsigned long long)(store.stats().stagingBytes >> 10),
         wideDecode.plan.rows(), loadSteps(shape, wideDecode.plan.rows(), true), failures ? "FAIL" : "ok");
  return failures;
}

// A read that fails twice fails a load only when the load routes its
// expert. Of two blocks, the second reads a file whose last bytes were cut,
// so its last expert's rows cannot be read (and those whose rows,
// widened to whole pages, end past the cut). A decode step of the first
// block predicts the second block's routes and reads them ahead, the last
// expert among them, which fails; a chunk of the second block that routes
// none of the experts cut runs as the resident experts do, and the store
// reports no failure; the store then gives a chunk above its floor back. A
// chunk that routes the last expert fails its command and frees the slots it
// claimed; the store, which holds its failure, then neither gives another
// chunk back nor would take one; the backend refuses every later command,
// and the store keeps its failure.
int streamedReadFailures(const std::string &metallibPath, const MoeShape &shape,
                         const std::filesystem::path &directory) {
  std::mt19937 rng(223);
  MetalBackend backend(metallibPath);
  const Model m = makeModel(backend, shape, Q4K, true, rng);
  ExpertFile intact(m, directory / "intact.bin"), cut(m, directory / "cut.bin");
  StreamedBlocks blocks;
  blocks.blocks = {intact.blocks.blocks.front(), cut.blocks.blocks.front()};
  const uint64_t slots = 2 * shape.experts;
  ExpertStoreOptions options = storeOptions(arenaBytes(m, slots), blocks, shape);
  options.floorBytes = ExpertStore::fixedBytes(blocks, shape) + arenaBytes(m, shape.experts);
  options.elasticChunkBytes = arenaBytes(m, slots / 8);
  ExpertStore store(backend, blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  // The down rows are the file's last: cut half of the last expert's.
  const uint64_t fileBytes = std::filesystem::file_size(cut.path);
  const uint64_t downBytes = m.routed[2].native.size() / shape.experts;
  std::filesystem::resize_file(cut.path, fileBytes - downBytes / 2);
  const uint64_t downStart = fileBytes - m.routed[2].native.size();
  constexpr uint64_t kPage = 16 << 10;
  std::set<uint32_t> unreadable;
  for (uint32_t expert = 0; expert < shape.experts; ++expert)
    if ((downStart + (expert + 1) * downBytes + kPage - 1) / kPage * kPage > fileBytes - downBytes / 2)
      unreadable.insert(expert);
  // Fresh rows until the resident experts' routing of `plan`'s rows routes
  // the last expert or, with !last, none of the unreadable ones.
  const auto rowsRouting = [&](Buffers &b, const StepPlan &plan, bool last) {
    for (int attempt = 0; attempt < 1000; ++attempt) {
      freshRows(backend, b, shape, rng);
      static_cast<void>(runWeights(backend, m.weights, b, plan));
      const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
      bool routesLast = false, routesUnreadable = false;
      for (uint64_t route = 0; route < uint64_t{plan.plan.rows()} * shape.routesPerToken(); ++route) {
        routesLast |= selected[route] == shape.experts - 1;
        routesUnreadable |= unreadable.contains(selected[route]);
      }
      if (last ? routesLast : !routesUnreadable) return;
    }
    throw std::runtime_error("no rows route as the test needs");
  };
  int failures = 0;
  const StepPlan decode = decodeStep(shape, 1), row = prefillStep(shape, 1);
  Buffers b;
  // The first block's decode step twice: the second finds its experts
  // resident and reads the predicted ones ahead into all but its places.
  rowsRouting(b, decode, true);
  for (int pass = 0; pass < 2; ++pass) static_cast<void>(runWeights(backend, streamed[0], b, decode));
  rowsRouting(b, row, false);
  const std::vector<uint16_t> want = runWeights(backend, m.weights, b, row);
  if (runWeights(backend, streamed[1], b, row) != want || !store.stats().failure.empty()) {
    printf("  streamed read failures: a chunk that routes no expert cut differs or fails (%s) FAIL\n",
           store.stats().failure.c_str());
    ++failures;
  }
  if (!store.releaseAboveFloor() || !store.releaseAboveFloor()) {
    printf("  streamed read failures: the store above its floor gave no chunk back before the failed load FAIL\n");
    ++failures;
  }
  const uint64_t resident = store.stats().resident;
  rowsRouting(b, row, true);
  std::string error;
  try {
    static_cast<void>(runWeights(backend, streamed[1], b, row));
  } catch (const MetalBackendError &caught) {
    error = caught.what();
  }
  const ExpertStoreStats stats = store.stats();
  // The store refuses to shrink or grow while it holds a failure: it gives
  // no chunk back, though some lie above its floor, and would take none
  // back, though it gave some.
  if (store.releaseAboveFloor() || store.stats().growUnitBytes || store.stats().chunks != stats.chunks ||
      stats.chunks <= 1) {
    printf("  streamed read failures: the store gave a chunk back or would take one after a failed load FAIL\n");
    ++failures;
  }
  if (error.find("host step failed") == std::string::npos || stats.failure.find("truncated") == std::string::npos ||
      stats.resident != resident) {
    printf("  streamed read failures: a chunk that routes the expert cut did not fail its command (%s), the store "
           "reports \"%s\", or %llu experts are resident, not %llu FAIL\n",
           error.c_str(), stats.failure.c_str(), (unsigned long long)stats.resident, (unsigned long long)resident);
    ++failures;
  }
  error.clear();
  try {
    static_cast<void>(runWeights(backend, streamed[0], b, row));
  } catch (const MetalBackendError &caught) {
    error = caught.what();
  }
  if (error.empty() || store.stats().failure.find("truncated") == std::string::npos) {
    printf("  streamed read failures: a load after a failed one ran, or the store forgot its failure FAIL\n");
    ++failures;
  }
  printf("streamed experts: a failed read ahead of an expert no load routes fails nothing; a failed read of a routed "
         "expert fails its command, and the store keeps its failure %s\n",
         failures ? "FAIL" : "ok");
  return failures;
}

// A store refuses memory a byte short of a block's slots beside its staging
// and tables, and takes exactly that much.
int streamedRefusal(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(225);
  const Model m = makeModel(backend, shape, Q4K, true, rng);
  ExpertFile file(m, directory / "experts.bin");
  ExpertStoreOptions options = storeOptions(arenaBytes(m, shape.experts), file.blocks, shape);
  --options.memoryBytes;
  std::string refusal;
  try {
    ExpertStore refused(backend, file.blocks, shape, options);
  } catch (const std::invalid_argument &error) {
    refusal = error.what();
  }
  ++options.memoryBytes;
  ExpertStore store(backend, file.blocks, shape, options);
  growToCap(store);
  if (refusal.find("holds fewer slots") == std::string::npos || store.stats().slots != shape.experts) {
    printf("streamed experts: memory a byte short of a block's slots was not refused (%s), or exactly enough holds "
           "%llu slots FAIL\n",
           refusal.c_str(), (unsigned long long)store.stats().slots);
    return 1;
  }
  printf("streamed experts: memory a byte short of a block's slots is refused, exactly enough taken ok\n");
  return 0;
}

// A size keeps its slots in a floor chunk and elastic chunks of about
// ExpertStoreOptions::elasticChunkBytes: two blocks, in memory for both
// blocks' experts but three, with elastic chunks of a fourteenth of those
// slots' bytes, take them in a floor chunk of the floor share, more than a
// block's experts, and three elastic chunks of fewer slots than the floor,
// the last holding fewer, which together take the bytes of one chunk of them
// all and which the blocks share. Decode steps of one to four lanes and
// prefill chunks, the blocks taking turns so that their slots recycle across
// the chunks, give the resident experts' bits, their slots holding their planes
// (gate and up in Q5_K, whose second plane every chunk holds a region of),
// before and after a release, a restore and regrows, the blocks' experts
// sitting in more than one chunk.
int streamedChunks(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(227);
  const Model m = makeModel(backend, shape, Q5K, true, rng);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts - 3, arena = arenaBytes(m, slots);
  ExpertStoreOptions options = storeOptions(arena + kSpareBytes, file.blocks, shape);
  options.elasticChunkBytes = arenaBytes(m, slots / 14);
  ExpertStore store(backend, file.blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  const splash::ops::ExpertChunks &chunks = streamed[0].chunks;
  const uint64_t count = chunks.planes()->size() / MOE_EXPERT_CHUNK_ADDRESSES;
  const uint64_t floorSlots = chunks.floorSlots(), chunkSlots = chunks.chunkSlots();
  const uint64_t elastic = slots > floorSlots ? slots - floorSlots : 0;
  uint64_t chunkBytes = arenaBytes(m, std::min(floorSlots, slots));
  for (uint64_t first = floorSlots; first < slots; first += chunkSlots)
    chunkBytes += arenaBytes(m, std::min(chunkSlots, slots - first));
  int failures = 0;
  if (store.stats().slots != slots || count != 4 || floorSlots <= shape.experts || chunkSlots >= floorSlots ||
      !elastic || elastic % chunkSlots == 0 || count != 1 + (elastic + chunkSlots - 1) / chunkSlots ||
      streamed[1].chunks.planes() != chunks.planes() || chunkBytes != arena || store.stats().arenaBytes != arena) {
    printf("  chunks: %llu slots in a floor of %llu and %llu chunks in all of %llu slots, %llu bytes (%llu), not "
           "%llu slots in a floor of more than a block's experts and three smaller elastic chunks ending in a "
           "partial one, of %llu bytes FAIL\n",
           (unsigned long long)store.stats().slots, (unsigned long long)floorSlots, (unsigned long long)count,
           (unsigned long long)chunkSlots, (unsigned long long)store.stats().arenaBytes,
           (unsigned long long)chunkBytes, (unsigned long long)slots, (unsigned long long)arena);
    ++failures;
  }
  std::vector<StepPlan> plans;
  for (uint32_t lanes = 1; lanes <= 4; ++lanes) plans.push_back(decodeStep(shape, lanes));
  for (const uint32_t rows : {9u, 64u, kRaggedChunkRows}) plans.push_back(prefillStep(shape, rows));
  Buffers b;
  for (const bool restored : {false, true}) {
    if (restored) {
      // The restore takes the floor chunk back; regrows take the rest.
      store.release();
      require(store.restore(splash::test::admitAll), "the chunked store did not restore");
      while (store.stats().growUnitBytes)
        require(static_cast<bool>(store.growTowardCap(splash::test::admitAll)), "a regrow after a restore was refused");
    }
    for (const StepPlan &plan : plans)
      for (uint32_t block = 0; block < 2; ++block) {
        freshRows(backend, b, shape, rng);
        const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
        if (runWeights(backend, streamed[block], b, plan) != want ||
            !slotsHoldTheirExperts(m, streamed[block], b, plan.plan)) {
          printf("  chunks%s, block %u, %u rows: output or slots differ from the resident experts' FAIL\n",
                 restored ? " after a restore" : "", block, plan.plan.rows());
          ++failures;
        }
      }
  }
  // The blocks' resident experts sit in more than one chunk.
  std::set<uint32_t> named;
  for (const BlockMoeWeights &weights : streamed)
    for (uint32_t expert = 0; expert < shape.experts; ++expert)
      if (const uint32_t slot = static_cast<const uint32_t *>(weights.slotTable.contents())[expert];
          slot != MOE_SLOT_ABSENT)
        named.insert(chunkOf(chunks, slot).first);
  if (named.size() < 2) {
    printf("  chunks: the resident experts sit in one chunk FAIL\n");
    ++failures;
  }
  printf("streamed experts in a floor of %llu slots and %llu chunks in all of %llu, the last of fewer: bitwise the "
         "resident experts', through a restore %s\n",
         (unsigned long long)floorSlots, (unsigned long long)count, (unsigned long long)chunkSlots,
         failures ? "FAIL" : "ok");
  return failures;
}

// A size gives its elastic chunks back one at a time, the last live first, down
// to its floor, and takes them back: two blocks in memory for both blocks'
// experts but an eighth of a block's, with a floor of a block's experts
// (ExpertStoreOptions::floorBytes) and elastic chunks of an eighth of those
// slots' bytes. Each chunk given back returns its bytes; the experts it held
// that fit move below it, a shrink reads nothing, the store keeps as many
// experts as the live slots hold, no slot table names a slot past them, and
// both blocks' chunks name the live chunks alone, one list per count of them
// (the backend refuses a command whose address table reaches memory given
// back). Decode steps and prefill chunks after each step give the resident
// experts' bits, their slots holding their planes. A chunk also goes while a
// read-ahead of the next block's experts still reads into the staging, at once
// after the command whose last host step started it (a long chunk's read of the
// next block, a decode step's of the experts its prediction names), and the
// next block's load takes over what it read where the compaction left its
// slots. At the floor nothing more goes. An idle release after the shrinks
// releases the live chunks and counts none live, and a restore takes back the
// floor chunk and the staging alone, in one admission, leaving the next chunk
// to grow, which regrows take a chunk each; a refused regrow leaves its chunk
// released, granted ones add free slots up to the cap and read nothing; and a
// release to the floor gives every chunk above it back at once.
int streamedElastic(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(229);
  const Model m = makeModel(backend, shape, Q5K, true, rng);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts - shape.experts / 8, fixed = ExpertStore::fixedBytes(file.blocks, shape);
  ExpertStoreOptions options = storeOptions(arenaBytes(m, slots) + kSpareBytes, file.blocks, shape);
  options.floorBytes = fixed + arenaBytes(m, shape.experts);
  options.elasticChunkBytes = arenaBytes(m, slots / 8);
  ExpertStore store(backend, file.blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  const splash::ops::ExpertChunks &chunks = streamed[0].chunks;
  const uint32_t capChunks = chunks.chunks();
  const uint64_t floorSlots = chunks.floorSlots(), chunkSlots = chunks.chunkSlots();
  // The slots the first `live` chunks hold.
  const auto slotsOf = [&](uint32_t live) {
    return live ? std::min<uint64_t>(slots, floorSlots + uint64_t{live - 1} * chunkSlots) : 0;
  };
  int failures = 0;
  const auto fail = [&](const std::string &what) {
    printf("  elastic chunks %s FAIL\n", what.c_str());
    ++failures;
  };
  ExpertStoreStats stats = store.stats();
  if (capChunks < 3 || stats.capChunks != capChunks || stats.chunks != capChunks || stats.slots != slots ||
      floorSlots < shape.experts || stats.capBytes != fixed + arenaBytes(m, slots) ||
      stats.floorBytes != fixed + arenaBytes(m, floorSlots))
    fail("at the cap: " + std::to_string(stats.chunks) + " of " + std::to_string(capChunks) + " chunks of " +
         std::to_string(stats.slots) + " slots in a floor of " + std::to_string(floorSlots) + ", " +
         std::to_string(stats.capBytes) + " bytes at the cap and " + std::to_string(stats.floorBytes) +
         " at the floor, not at least three chunks of " + std::to_string(slots) +
         " slots in a floor of a block's experts");
  // Each count of live chunks has its one list, which both blocks name.
  std::vector<const std::vector<MetalBuffer> *> lists(capChunks + 1, nullptr);
  const auto requireLists = [&](uint32_t live, const std::string &when) {
    const std::vector<MetalBuffer> *list = chunks.planes().get();
    if (!lists[live]) lists[live] = list;
    bool distinct = true;
    for (uint32_t other = 1; other <= capChunks; ++other)
      distinct = distinct && (other == live || lists[other] != list);
    if (chunks.liveChunks() != live || list->size() != uint64_t{live} * MOE_EXPERT_CHUNK_ADDRESSES ||
        streamed[1].chunks.planes() != chunks.planes() || lists[live] != list || !distinct)
      fail(when + ": the blocks' chunks do not name the " + std::to_string(live) + " live chunks in their one list");
  };
  // No slot table names a slot past the live chunks' (an absent expert's
  // entry is MOE_SLOT_ABSENT).
  const auto tablesBelow = [&](uint64_t live) {
    for (const BlockMoeWeights &weights : streamed) {
      const auto *table = static_cast<const uint32_t *>(weights.slotTable.contents());
      for (uint32_t expert = 0; expert < shape.experts; ++expert)
        if (table[expert] != MOE_SLOT_ABSENT && table[expert] >= live) return false;
    }
    return true;
  };
  // Nothing was read since `before`.
  const auto readNothing = [&](const ExpertStoreStats &before) {
    const ExpertStoreStats now = store.stats();
    for (size_t use = 0; use < 2; ++use)
      if (now.uses[use].read != before.uses[use].read || now.uses[use].readBytes != before.uses[use].readBytes)
        return false;
    return true;
  };
  std::vector<StepPlan> plans;
  for (uint32_t lanes = 1; lanes <= 4; ++lanes) plans.push_back(decodeStep(shape, lanes));
  for (const uint32_t rows : {9u, 64u, kRaggedChunkRows}) plans.push_back(prefillStep(shape, rows));
  Buffers b;
  const auto run = [&](const std::string &when) {
    for (const StepPlan &plan : plans)
      for (uint32_t block = 0; block < 2; ++block) {
        freshRows(backend, b, shape, rng);
        const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
        if (runWeights(backend, streamed[block], b, plan) != want ||
            !slotsHoldTheirExperts(m, streamed[block], b, plan.plan))
          fail(when + ", block " + std::to_string(block) + ", " + std::to_string(plan.plan.rows()) +
               " rows: output or slots differ from the resident experts'");
      }
    if (!tablesBelow(store.stats().slots)) fail(when + ": a load claimed a slot past the live chunks");
  };
  // A chunk goes at once after block 0's `plan` on fresh rows, whose
  // command ended with a read-ahead of block 1's experts started, and block
  // 1's same plan on the same rows takes over what it read (the plan's
  // use's prefetched); where `evicts`, the store is full, so that the
  // compaction evicts experts as well as moving them. Block 0's plan runs
  // twice, and its second load finds every expert it routes resident and
  // stages none: a decode step's read-ahead takes only the places its round
  // left free, and a first load of four lanes at 16 experts stages an expert
  // in every place. A long chunk's read-ahead takes the whole staging for
  // block 1's experts that are not resident: its rows route more than fifteen
  // sixteenths of a block's experts, which block 0 then holds and block 1
  // routes alike (the same rows and router), in fewer slots than twice those,
  // so block 1 lacks some it routes.
  const auto shrinkUnderReadAhead = [&](const StepPlan &plan, bool evicts, const std::string &when) {
    const size_t use = plan.lanes ? 1 : 0;
    freshRows(backend, b, shape, rng);
    const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
    for (uint32_t step = 1; step <= 2; ++step)
      if (runWeights(backend, streamed[0], b, plan) != want)
        fail(when + ", block 0's step " + std::to_string(step) + ": output differs");
    const ExpertStoreStats before = store.stats();
    if (!store.releaseAboveFloor()) fail(when + ": no chunk went");
    const ExpertStoreStats shrunk = store.stats();
    if (evicts && before.resident <= shrunk.slots)
      fail(when + ": the store held " + std::to_string(before.resident) + " experts, which " +
           std::to_string(shrunk.slots) + " slots hold without an eviction");
    if (runWeights(backend, streamed[1], b, plan) != want || !slotsHoldTheirExperts(m, streamed[1], b, plan.plan))
      fail(when + ", block 1: output or slots differ from the resident experts'");
    const ExpertStoreStats after = store.stats();
    if (!tablesBelow(after.slots)) fail(when + ": a slot table names a slot past the live chunks");
    if (after.uses[use].prefetched <= before.uses[use].prefetched)
      fail(when + ": block 1's load took over nothing read ahead");
  };
  const StepPlan longChunk = prefillStep(shape, kRaggedChunkRows);
  requireLists(capChunks, "at the cap");
  run("at the cap");
  shrinkUnderReadAhead(longChunk, true, "a shrink at the cap under a long chunk's read-ahead");
  // Down to the floor, a chunk at a time.
  uint32_t live = capChunks - 1;
  requireLists(live, "after a shrink under a read-ahead");
  stats = store.stats();
  for (uint64_t bytes; (bytes = store.releaseAboveFloor()) != 0;) {
    const ExpertStoreStats before = stats;
    stats = store.stats();
    const std::string when = "after a shrink to " + std::to_string(--live);
    const uint64_t liveSlots = slotsOf(live);
    if (bytes != arenaBytes(m, slotsOf(live + 1) - liveSlots) || stats.chunks != live || stats.slots != liveSlots ||
        stats.arenaBytes != before.arenaBytes - bytes || stats.shrinks != before.shrinks + 1 ||
        stats.resident != std::min(before.resident, liveSlots))
      fail(when + ": gave back " + std::to_string(bytes) + " bytes and holds " + std::to_string(stats.resident) +
           " experts in " + std::to_string(stats.slots) + " slots of " + std::to_string(stats.chunks) +
           " chunks, not its last chunk's bytes and as many of its " + std::to_string(before.resident) +
           " experts as " + std::to_string(liveSlots) + " slots hold");
    if (!readNothing(before)) fail(when + ": the shrink read experts");
    if (!tablesBelow(liveSlots)) fail(when + ": a slot table names a slot past the live chunks");
    requireLists(live, when);
    run(when);
    stats = store.stats();
  }
  if (live != 1 || stats.slots != floorSlots || stats.arenaBytes + fixed != stats.floorBytes ||
      store.releaseAboveFloor() || store.stats().growUnitBytes != arenaBytes(m, slotsOf(2) - floorSlots))
    fail("at the floor: " + std::to_string(live) + " chunks of " + std::to_string(stats.slots) +
         " slots, or it gives more back or would take another chunk than the next");
  // An idle release after the shrinks, which counts nothing live, and a
  // restore of the floor and the staging alone, under one admission, whatever
  // it would admit; regrows take the elastic chunks back, a chunk each.
  store.release();
  stats = store.stats();
  if (!store.released() || stats.chunks || stats.arenaBytes || stats.slots || stats.resident)
    fail("after a release: " + std::to_string(stats.chunks) + " chunks of " + std::to_string(stats.slots) +
         " slots counted live");
  uint32_t admissions = 0;
  const auto counted = [&](uint64_t, const std::function<void()> &allocate) -> AllocationResult {
    ++admissions;
    allocate();
    return {};
  };
  require(store.restore(counted), "the shrunk store did not restore");
  stats = store.stats();
  if (admissions != 1 || stats.chunks != 1 || stats.slots != floorSlots || stats.liveBytes != stats.floorBytes ||
      store.stats().growUnitBytes != arenaBytes(m, slotsOf(2) - floorSlots))
    fail("after a restore: " + std::to_string(stats.chunks) + " chunks of " + std::to_string(stats.slots) +
         " slots, " + std::to_string(stats.liveBytes) + " bytes live after " + std::to_string(admissions) +
         " admissions, not the floor and the staging alone after one, the next chunk to grow");
  requireLists(1, "after a restore");
  for (live = 1; live < capChunks && store.stats().growUnitBytes; ++live)
    if (!store.growTowardCap(splash::test::admitAll) || store.stats().chunks != live + 1)
      fail("a regrow after a restore did not take the next chunk");
  stats = store.stats();
  if (live != capChunks || stats.slots != slots || stats.arenaBytes + fixed != stats.capBytes)
    fail("regrows after a restore took " + std::to_string(stats.chunks) + " chunks of " +
         std::to_string(stats.slots) + " slots, not the cap's");
  requireLists(capChunks, "after regrows from a restore");
  // Block 1 holds no expert after the restore, so block 0's decode step
  // reads ahead the experts its prediction names; then, the store full, a
  // long chunk's.
  shrinkUnderReadAhead(decodeStep(shape, 4), false,
                       "a shrink after a restore under a decode step's read-ahead");
  run("after a restore");
  shrinkUnderReadAhead(longChunk, true, "a shrink after a restore under a long chunk's read-ahead");
  // A refused regrow leaves the next chunk released, granted ones take them
  // back with their slots free.
  live = capChunks - 2;
  const auto refuse = [](uint64_t, const std::function<void()> &) -> AllocationResult {
    return AllocationFailure::EngineBudget;
  };
  stats = store.stats();
  if (store.growTowardCap(refuse).failure != AllocationFailure::EngineBudget || store.stats().chunks != live ||
      store.stats().regrows != stats.regrows)
    fail("a refused regrow did not report its refusal, or took its chunk");
  requireLists(live, "after a refused regrow");
  run("after a refused regrow");
  for (uint64_t bytes; live < capChunks && (bytes = store.stats().growUnitBytes) != 0;) {
    const ExpertStoreStats before = store.stats();
    const std::string when = "after a regrow to " + std::to_string(++live);
    if (!store.growTowardCap(splash::test::admitAll)) fail(when + ": refused under an admission of all");
    stats = store.stats();
    if (bytes != arenaBytes(m, slotsOf(live) - slotsOf(live - 1)) || stats.chunks != live ||
        stats.slots != slotsOf(live) || stats.arenaBytes != before.arenaBytes + bytes ||
        stats.regrows != before.regrows + 1 || stats.resident != before.resident || !readNothing(before))
      fail(when + ": took " + std::to_string(bytes) + " bytes into " + std::to_string(stats.chunks) +
           " chunks of " + std::to_string(stats.slots) + " slots, not the next chunk's free slots alone");
    requireLists(live, when);
    run(when);
  }
  stats = store.stats();
  if (live != capChunks || store.stats().growUnitBytes || !store.growTowardCap(splash::test::admitAll) ||
      store.stats().regrows != stats.regrows)
    fail("at the cap: " + std::to_string(live) + " chunks, or a regrow took one more");
  // Critical pressure gives every chunk above the floor back at once.
  stats = store.stats();
  const uint64_t toFloor = store.releaseToFloor();
  const ExpertStoreStats atFloor = store.stats();
  if (toFloor != arenaBytes(m, slots) - arenaBytes(m, floorSlots) || atFloor.chunks != 1 ||
      atFloor.slots != floorSlots || atFloor.shrinks != stats.shrinks + capChunks - 1 ||
      atFloor.resident != std::min(stats.resident, floorSlots) || store.releaseToFloor() ||
      store.releaseAboveFloor() || !readNothing(stats))
    fail("a release to the floor gave back " + std::to_string(toFloor) + " bytes into " +
         std::to_string(atFloor.chunks) + " chunks of " + std::to_string(atFloor.slots) +
         " slots, not every chunk above the floor at once");
  requireLists(1, "after a release to the floor");
  run("after a release to the floor");
  printf("streamed experts in %u chunks, a floor of %llu slots and %llu-slot elastic chunks: given back down to "
         "the floor and taken back, through a release, a restore of the floor and refused regrows, bitwise the "
         "resident experts' %s\n",
         capChunks, (unsigned long long)floorSlots, (unsigned long long)chunkSlots, failures ? "FAIL" : "ok");
  return failures;
}

// The store as an elastic pool (model::ExpertStorePool). The pool's state
// is the store's statistics: its live bytes, its floor and cap, the next
// chunk a shrink gives back and a regrow takes; release(1) gives the chunk
// releaseAboveFloor() would, as the store logs it, and everything above the
// floor goes in one compaction per size as releaseToFloor() would; a
// refused grow changes nothing and a granted one takes the chunk it named.
int streamedPool(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(231);
  const Model m = makeModel(backend, shape, Q5K, true, rng);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts - shape.experts / 8, fixed = ExpertStore::fixedBytes(file.blocks, shape);
  ExpertStoreOptions options = storeOptions(arenaBytes(m, slots) + kSpareBytes, file.blocks, shape);
  options.floorBytes = fixed + arenaBytes(m, shape.experts);
  options.elasticChunkBytes = arenaBytes(m, slots / 8);
  ExpertStore store(backend, file.blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  splash::model::ExpertStorePool pool(store);
  int failures = 0;
  const auto fail = [&](const std::string &what) {
    printf("  expert pool %s FAIL\n", what.c_str());
    ++failures;
  };
  // The state is the store's.
  const auto requireState = [&](const std::string &when) {
    const ExpertStoreStats stats = store.stats();
    const splash::model::PoolState state = pool.state();
    if (state.name != "experts" || state.currentBytes != stats.liveBytes || state.capBytes != stats.capBytes ||
        state.floorBytes != (stats.liveBytes ? stats.floorBytes : 0))
      fail(when + ": its state is not the store's");
    return state;
  };
  Buffers b;
  const auto load = [&](const StepPlan &plan, uint32_t block) {
    freshRows(backend, b, shape, rng);
    static_cast<void>(runWeights(backend, streamed[block], b, plan));
  };
  // A long chunk of block 0 leaves its routed experts resident, which the
  // shrinks below compact.
  load(prefillStep(shape, kRaggedChunkRows), 0);
  // Shrinks: one unit, then everything above the floor at once.
  splash::model::PoolState state = requireState("at the cap");
  if (state.growUnitBytes || !state.releaseUnitBytes) fail("at the cap grows or has no unit to give back");
  ExpertStoreStats before = store.stats();
  uint64_t given = 0;
  const std::string logged = splash::test::capturedStderr([&] { given = pool.release(1); });
  ExpertStoreStats after = store.stats();
  const size_t in = logged.find(" in "), ms = logged.find(" ms:");
  const double took = in != std::string::npos && ms != std::string::npos ? std::stod(logged.substr(in + 4)) : -1;
  if (given != state.releaseUnitBytes || after.shrinks != before.shrinks + 1 || took < 0)
    fail("release(1) gave back " + std::to_string(given) + " bytes, not the chunk it named, or logged no time");
  state = requireState("after a release of one unit");
  before = after;
  const uint64_t aboveFloor = state.currentBytes - state.floorBytes;
  given = pool.release(UINT64_MAX);
  after = store.stats();
  if (given != aboveFloor || after.liveBytes != after.floorBytes || pool.state().releaseUnitBytes ||
      after.shrinks <= before.shrinks || pool.release(1))
    fail("release(UINT64_MAX) gave back " + std::to_string(given) + " bytes, not the " + std::to_string(aboveFloor) +
         " above the floor at once");
  // A refused grow changes nothing; a granted one takes the unit it named.
  state = requireState("at the floor");
  const auto refuse = [](uint64_t, const std::function<void()> &) -> AllocationResult {
    return AllocationFailure::EngineBudget;
  };
  if (pool.grow(refuse).failure != AllocationFailure::EngineBudget || pool.state().currentBytes != state.currentBytes)
    fail("a refused grow changed the store");
  if (!pool.grow(splash::test::admitAll) || pool.state().currentBytes != state.currentBytes + state.growUnitBytes)
    fail("a granted grow did not take the unit it named");
  // Released, it holds nothing.
  store.release();
  if (pool.state().currentBytes || pool.state().floorBytes || pool.state().releaseUnitBytes ||
      pool.state().growUnitBytes || pool.release(UINT64_MAX))
    fail("released, it holds or gives something");
  printf("streamed experts as a pool: state, release by unit and to the floor and grow %s\n", failures ? "FAIL" : "ok");
  return failures;
}

// A size's slot planes as the store's chunk layout takes them
// (model/ExpertChunkLayout.hpp), gate's, up's and down's.
splash::model::ExpertSlotPlanes slotPlanes(const Model &m) {
  splash::model::ExpertSlotPlanes planes{};
  for (size_t p = 0; p < 3; ++p) {
    const splash::model::GgufPlaneBytes bytes = splash::model::ggufPlaneBytes(
        kQuantFormats[m.formats[p]], m.routed[p].rows / m.shape.experts, m.routed[p].columns);
    planes[p] = {bytes.plane0, bytes.plane1, bytes.meta};
  }
  return planes;
}

// A store starts at its floor whatever its cap: its floor chunks live, its
// elastic chunks reserved without memory, so the Metal memory it allocates
// holds none of them; regrows take them back with their slots free, up to
// the cap, and decode steps and prefill chunks give the resident experts'
// bits throughout. The floor is the share of its slots the model's plan
// sets (ExpertStoreOptions::floorShare): at 1.0 every chunk, so the store
// never gives one back; at the default 0.85 it gives chunks back down to it;
// and a floor given in bytes holds whatever the share. At 16 experts the
// elastic chunks fill fewer regions than the floor's.
int streamedStartsAtItsFloor(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(233);
  if (shape.experts < 256) return 0;
  const Model m = makeModel(backend, shape, Q5K, true, rng);
  ExpertFile file(m, directory / "start.bin");
  const uint64_t cap = 2 * shape.experts - shape.experts / 8, fixed = ExpertStore::fixedBytes(file.blocks, shape);
  ExpertStoreOptions options = storeOptions(arenaBytes(m, cap) + kSpareBytes, file.blocks, shape);
  options.elasticChunkBytes = arenaBytes(m, shape.experts / 8);
  const splash::model::ExpertChunkLayout layout = splash::model::streamedExpertChunkLayout(
      slotPlanes(m), static_cast<uint32_t>(cap), 0, shape.experts, backend.capabilities().maxBufferLengthBytes,
      options.elasticChunkBytes, splash::model::kExpertFloorShare);
  const uint64_t floorSlots = layout.first(layout.floorChunks);
  int failures = 0;
  const auto fail = [&](const std::string &what) {
    printf("  a store's start %s FAIL\n", what.c_str());
    ++failures;
  };
  if (layout.chunks < layout.floorChunks + 2) fail("fixture: fewer than two elastic chunks above the floor");
  const uint64_t allocated = backend.memoryStats().allocatedBytes;
  ExpertStore store(backend, file.blocks, shape, options);
  const uint64_t held = backend.memoryStats().allocatedBytes - allocated;
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  ExpertStoreStats stats = store.stats();
  if (stats.capChunks != layout.chunks || stats.chunks != layout.floorChunks || stats.slots != floorSlots ||
      stats.capBytes != fixed + arenaBytes(m, cap) || stats.floorBytes != stats.liveBytes ||
      stats.liveBytes != fixed + arenaBytes(m, floorSlots) || held < stats.liveBytes ||
      held - stats.liveBytes >= stats.capBytes - stats.liveBytes)
    fail("as it starts: " + std::to_string(stats.chunks) + " of " + std::to_string(stats.capChunks) +
         " chunks of " + std::to_string(stats.slots) + " slots, " + std::to_string(stats.liveBytes) +
         " bytes live of " + std::to_string(held) + " allocated, not its floor's " +
         std::to_string(layout.floorChunks) + " chunks of " + std::to_string(floorSlots) + " slots");
  std::vector<StepPlan> plans{decodeStep(shape, 2), prefillStep(shape, 64),
                             prefillStep(shape, kRaggedChunkRows)};
  Buffers b;
  const auto run = [&](const std::string &when) {
    for (const StepPlan &plan : plans)
      for (uint32_t block = 0; block < 2; ++block) {
        freshRows(backend, b, shape, rng);
        const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
        if (runWeights(backend, streamed[block], b, plan) != want ||
            !slotsHoldTheirExperts(m, streamed[block], b, plan.plan))
          fail(when + ", block " + std::to_string(block) + ", " + std::to_string(plan.plan.rows()) +
               " rows: output or slots differ from the resident experts'");
      }
  };
  run("as it starts");
  while (store.stats().growUnitBytes)
    if (!store.growTowardCap(splash::test::admitAll)) fail("a regrow from the floor was refused");
  stats = store.stats();
  if (stats.chunks != layout.chunks || stats.slots != cap || stats.liveBytes != stats.capBytes ||
      stats.regrows != layout.chunks - layout.floorChunks)
    fail("after regrows: " + std::to_string(stats.chunks) + " chunks of " + std::to_string(stats.slots) +
         " slots after " + std::to_string(stats.regrows) + " regrows, not the cap");
  run("after regrows to the cap");
  if (!store.releaseToFloor() || store.stats().liveBytes != stats.floorBytes)
    fail("the default floor share's store did not give its chunks back down to its floor");
  ExpertStoreOptions whole = options;
  whole.floorShare = 1.0;
  const ExpertStore pinned(backend, file.blocks, shape, whole);
  const ExpertStoreStats atCap = pinned.stats();
  if (atCap.chunks != atCap.capChunks || atCap.floorBytes != atCap.capBytes || atCap.liveBytes != atCap.capBytes ||
      atCap.releaseUnitBytes)
    fail("a floor share of 1.0 left a chunk to give back: " + std::to_string(atCap.chunks) + " of " +
         std::to_string(atCap.capChunks) + " chunks live, a floor of " + std::to_string(atCap.floorBytes) + " bytes");
  std::array<uint64_t, 2> givenFloors{};
  for (size_t index = 0; index < givenFloors.size(); ++index) {
    ExpertStoreOptions given = options;
    given.floorBytes = fixed + arenaBytes(m, shape.experts + shape.experts / 4) + kSpareBytes;
    given.floorShare = index ? 1.0 : 0.5;
    givenFloors[index] = ExpertStore(backend, file.blocks, shape, given).stats().floorBytes;
  }
  if (givenFloors[0] != givenFloors[1] || givenFloors[0] >= atCap.capBytes)
    fail("a floor given moved with the floor share: " + std::to_string(givenFloors[0]) + " and " +
         std::to_string(givenFloors[1]) + " bytes");
  printf("a store starting at its floor of %llu of %llu slots in %u of %u chunks, taken back to its cap, a floor "
         "share of 1.0 at its cap, a floor given kept: %s\n",
         (unsigned long long)floorSlots, (unsigned long long)cap, layout.floorChunks, layout.chunks,
         failures ? "FAIL" : "ok");
  return failures;
}
// Experts of BF16 values (BF16's form of 64-element blocks where a row is no
// whole 256-value block) and of Q8_0, gate and up stored fused as
// transformers' experts.gate_up_proj (ExpertFile `fused`): each expert's
// gate and up rows read as stored, a source each, into slots that hold them,
// the streamed experts' outputs the resident ones'.
int streamedFusedExperts(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(235);
  int failures = 0;
  for (const Fmt f : {BF16, Q80}) {
    const auto form = [&](uint32_t columns) { return f == BF16 && columns % 256 ? BF1664 : f; };
    const Model m = makeModel(backend, shape,
                              {form(shape.hiddenSize), form(shape.hiddenSize), form(shape.expertIntermediateSize),
                               form(shape.hiddenSize), form(shape.hiddenSize), form(shape.expertIntermediateSize)},
                              rng);
    const std::string formats = formatNames(m) + " (fused gate and up)";
    ExpertFile file(m, directory / "fused.bin", false, true);
    const uint64_t slots = shape.experts + 3;
    ExpertStore store(backend, file.blocks, shape,
                      storeOptions(arenaBytes(m, slots) + kSpareBytes, file.blocks, shape));
    growToCap(store);
    std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
    for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
    Buffers b;
    const StepPlan plans[] = {decodeStep(shape, 1), decodeStep(shape, 4), prefillStep(shape, 27),
                              prefillStep(shape, 64), decodeStep(shape, 2)};
    for (const StepPlan &step : plans)
      for (uint32_t block = 0; block < 2; ++block) {
        const bool prefill = !step.lanes;
        if (block == 0 || prefill) freshRows(backend, b, shape, rng);
        const std::string label = formats + (prefill ? " prefill rows=" : " decode rows=") +
                                  std::to_string(step.plan.rows()) + " block " + std::to_string(block);
        const std::vector<uint16_t> want = runWeights(backend, m.weights, b, step);
        const std::vector<uint16_t> got = runWeights(backend, streamed[block], b, step);
        if (got != want) {
          printf("  %s: streamed experts' output differs from the resident experts' FAIL\n", label.c_str());
          ++failures;
        } else if (!slotsHoldTheirExperts(m, streamed[block], b, step.plan)) {
          printf("  %s: a routed expert's slot differs from its reference planes FAIL\n", label.c_str());
          ++failures;
        }
      }
    for (const splash::model::gguf::Repack &repack : file.blocks.blocks[0].projections) {
      const uint64_t rows = repack.rows / shape.experts;
      for (uint64_t e = 0; e < shape.experts; ++e)
        if (!splash::model::storedRepackRows(repack, e * rows, rows)) {
          printf("  %s: expert %llu's rows are not read as the file stores them FAIL\n", formats.c_str(),
                 (unsigned long long)e);
          ++failures;
          break;
        }
    }
    if (!store.stats().failure.empty()) {
      printf("  %s: the store failed: %s FAIL\n", formats.c_str(), store.stats().failure.c_str());
      ++failures;
    }
    printf("  %s: %s\n", formats.c_str(), failures ? "FAIL" : "ok");
  }
  return failures;
}


// Two streamed sizes beside a size of one block give their chunks back and
// take them again by their shares above their floors: two blocks of Q8_0 and
// two of Q5_K, each size in memory for both blocks' experts but three, and
// one block of IQ2_S, its every expert, under a floor of a block's experts
// and a quarter more of each streamed size, and a largest buffer of the size
// of one block's bytes, which holds less than either streamed size's floor,
// so that each keeps its floor in its floor chunk and the elastic chunks
// after it (ExpertChunkLayout::floorChunks, at least two). The store lays
// them out as streamedExpertChunkLayout does. Each shrink gives back the last
// live chunk of the size with the larger share of its slots above its floor,
// and never the size of one block's; it stops at each size's floor chunks,
// past which no slot table names a slot, the floor's bytes those chunks',
// and the next chunk the size with the smaller share takes back. Each regrow
// takes back the next chunk of that size, and none of the size of one
// block's. After a release, a restore brings every size back at its floor in
// one admission, and regrows bring them back to their caps. Every block's decode steps and
// prefill chunks give the resident experts' bits at every step, their slots
// holding their planes, the size of one block reading nothing.
// Two MLX layouts in one streamed store, their blocks in turn as a checkpoint
// of mixed bit widths by layer holds them (mlx-community's
// Qwen3.8-Flash-Next-OptiQ-2bit: affine 2-bit in most layers, 4-bit in the
// rest), each read as its stored planes into places sized for the larger
// layout: every block's streamed experts compute what its resident ones do,
// and every routed expert's slot holds its planes, over decode steps and
// prefill chunks whose loads evict the other blocks' experts and read the
// next block ahead across layouts.
int streamedMlxLayouts(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(237);
  const Model low = makeModel(backend, shape, GGUF_FMT_AF2G64, true, rng),
              high = makeModel(backend, shape, GGUF_FMT_AF4G64, true, rng);
  ExpertFile lowFile(low, directory / "low.bin", true), highFile(high, directory / "high.bin", true);
  StreamedBlocks blocks = lowFile.blocks;
  blocks.blocks = {lowFile.blocks.blocks[0], highFile.blocks.blocks[0], lowFile.blocks.blocks[1],
                   highFile.blocks.blocks[1]};
  blocks.checks.push_back(highFile.blocks.checks.front());
  const Model *models[] = {&low, &high, &low, &high};
  const uint64_t slots = shape.experts + 3;
  ExpertStore store(backend, blocks, shape,
                    storeOptions(arenaBytes(low, slots) + arenaBytes(high, slots) + kSpareBytes, blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 4> streamed{low.weights, high.weights, low.weights, high.weights};
  for (uint32_t block = 0; block < 4; ++block) store.bind(block, streamed[block]);
  Buffers b;
  int failures = 0;
  const StepPlan plans[] = {decodeStep(shape, 1), decodeStep(shape, 4), prefillStep(shape, 27),
                            decodeStep(shape, 3), prefillStep(shape, 9), shortLanesStep(shape),
                            decodeStep(shape, 2), prefillStep(shape, 64)};
  for (const StepPlan &step : plans)
    for (uint32_t block = 0; block < 4; ++block) {
      const bool prefill = !step.lanes;
      if (block == 0 || prefill) freshRows(backend, b, shape, rng);
      const std::string label = std::string("MLX af2g64/af4g64 blocks ") + (prefill ? "prefill rows=" : "decode rows=") +
                                std::to_string(step.plan.rows()) + " block " + std::to_string(block);
      const std::vector<uint16_t> want = runWeights(backend, models[block]->weights, b, step);
      const std::vector<uint16_t> got = runWeights(backend, streamed[block], b, step);
      if (got != want) {
        printf("  %s: streamed experts' output differs from the resident experts' FAIL\n", label.c_str());
        ++failures;
      } else if (!slotsHoldTheirExperts(*models[block], streamed[block], b, step.plan)) {
        printf("  %s: a routed expert's slot differs from its reference planes FAIL\n", label.c_str());
        ++failures;
      }
    }
  if (!store.stats().failure.empty()) {
    printf("  MLX af2g64/af4g64 blocks: the store failed: %s FAIL\n", store.stats().failure.c_str());
    ++failures;
  }
  printf("%-26s streamed decode B1-4, prefill 9/27/64 over four blocks of two layouts, bitwise the resident experts' "
         "%s\n", "MLX af2g64/af4g64", failures ? "FAIL" : "ok");
  return failures;
}

int streamedElasticSizes(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(239);
  using splash::model::ExpertChunkLayout;
  const Model big = makeModel(backend, shape, Q80, true, rng), small = makeModel(backend, shape, Q5K, true, rng),
              lone = makeModel(backend, shape, IQ2S, true, rng);
  ExpertFile bigFile(big, directory / "big.bin"), smallFile(small, directory / "small.bin"),
      loneFile(lone, directory / "lone.bin");
  StreamedBlocks blocks = bigFile.blocks;
  blocks.blocks.insert(blocks.blocks.end(), smallFile.blocks.blocks.begin(), smallFile.blocks.blocks.end());
  blocks.blocks.push_back(loneFile.blocks.blocks.front());
  blocks.checks.push_back(smallFile.blocks.checks.front());
  blocks.checks.push_back(loneFile.blocks.checks.front());
  const Model *models[] = {&big, &big, &small, &small, &lone};
  const Model *sizes[] = {&big, &small};
  const uint32_t firstBlock[] = {0, 2};
  const uint64_t cap = 2 * shape.experts - 3, fixed = ExpertStore::fixedBytes(blocks, shape);
  // The floor's slots: a block's experts and a quarter more, or more where
  // one slot more of each streamed size would take no more bytes, so that the
  // store's floor share gives exactly those slots.
  uint64_t floor = shape.experts + shape.experts / 4;
  const auto streamedBytes = [&](uint64_t slots) { return arenaBytes(big, slots) + arenaBytes(small, slots); };
  while (streamedBytes(floor + 1) == streamedBytes(floor)) ++floor;
  ExpertStoreOptions options =
      storeOptions(streamedBytes(cap) + arenaBytes(lone, shape.experts) + kSpareBytes, blocks, shape);
  options.floorBytes = fixed + streamedBytes(floor) + arenaBytes(lone, shape.experts);
  options.bufferBytes = arenaBytes(lone, shape.experts);
  options.elasticChunkBytes = options.bufferBytes / 2;
  ExpertStore store(backend, blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 5> streamed{big.weights, big.weights, small.weights, small.weights, lone.weights};
  for (uint32_t block = 0; block < 5; ++block) store.bind(block, streamed[block]);
  int failures = 0;
  const auto fail = [&](const std::string &what) {
    printf("  elastic sizes %s FAIL\n", what.c_str());
    ++failures;
  };
  // Each streamed size's layout, as the store lays it out.
  std::array<ExpertChunkLayout, 2> layouts;
  for (size_t size = 0; size < 2; ++size) {
    layouts[size] = splash::model::streamedExpertChunkLayout(slotPlanes(*sizes[size]), static_cast<uint32_t>(cap),
                                                             static_cast<uint32_t>(floor), shape.experts,
                                                             options.bufferBytes, options.elasticChunkBytes,
                                                             splash::model::kExpertFloorShare);
    const splash::ops::ExpertChunks &chunks = streamed[firstBlock[size]].chunks;
    const ExpertChunkLayout &layout = layouts[size];
    if (streamed[firstBlock[size]].slots != cap || chunks.chunks() != layout.chunks ||
        chunks.floorSlots() != layout.floorSlots || chunks.chunkSlots() != layout.chunkSlots ||
        layout.floorChunks < 2 || layout.chunks <= layout.floorChunks)
      fail("size " + std::to_string(size) + ": " + std::to_string(chunks.chunks()) + " chunks of a floor chunk of " +
           std::to_string(chunks.floorSlots()) + " slots and elastic chunks of " +
           std::to_string(chunks.chunkSlots()) + ", not the layout's " + std::to_string(layout.chunks) +
           " chunks with its floor in " + std::to_string(layout.floorChunks) + ", at least two, and more above it");
  }
  if (failures) return failures;
  const splash::ops::ExpertChunks &loneChunks = streamed[4].chunks;
  const auto liveOf = [&](size_t size) { return streamed[firstBlock[size]].chunks.liveChunks(); };
  // A size's slots above its floor, as many as its live chunks hold.
  const auto aboveFloor = [&](size_t size) {
    return uint64_t{layouts[size].first(liveOf(size))} - layouts[size].first(layouts[size].floorChunks);
  };
  // The streamed size the store shrinks next (the larger share above its
  // floor, the first on a tie), or grows next (the smaller); -1 for none.
  const auto next = [&](bool shrinks) {
    int chosen = -1;
    for (int size = 0; size < 2; ++size) {
      const uint32_t live = liveOf(size);
      if (shrinks ? live <= layouts[size].floorChunks : live == layouts[size].chunks) continue;
      if (chosen < 0 || (shrinks ? aboveFloor(size) > aboveFloor(chosen) : aboveFloor(size) < aboveFloor(chosen)))
        chosen = size;
    }
    return chosen;
  };
  // The bytes of a size's chunk `chunk`.
  const auto chunkBytes = [&](size_t size, uint32_t chunk) {
    return arenaBytes(*sizes[size], layouts[size].held(chunk));
  };
  std::vector<StepPlan> plans{decodeStep(shape, 2), prefillStep(shape, 64),
                             prefillStep(shape, kRaggedChunkRows)};
  Buffers b;
  // Every block's plans, and the address and slot tables of each size naming
  // its live chunks alone.
  const auto run = [&](const std::string &when) {
    for (const StepPlan &plan : plans)
      for (uint32_t block = 0; block < 5; ++block) {
        freshRows(backend, b, shape, rng);
        const std::vector<uint16_t> want = runWeights(backend, models[block]->weights, b, plan);
        const ExpertStoreStats before = store.stats();
        if (runWeights(backend, streamed[block], b, plan) != want ||
            !slotsHoldTheirExperts(*models[block], streamed[block], b, plan.plan))
          fail(when + ", block " + std::to_string(block) + ", " + std::to_string(plan.plan.rows()) +
               " rows: output or slots differ from the resident experts'");
        const ExpertStoreStats after = store.stats();
        if (block == 4 && (after.uses[0].read != before.uses[0].read || after.uses[1].read != before.uses[1].read))
          fail(when + ": the size of one block read experts");
      }
    for (uint32_t block = 0; block < 5; ++block) {
      const splash::ops::ExpertChunks &chunks = streamed[block].chunks;
      const uint64_t live = block == 4 ? shape.experts : layouts[block / 2].first(chunks.liveChunks());
      const auto *table = static_cast<const uint32_t *>(streamed[block].slotTable.contents());
      for (uint32_t expert = 0; expert < shape.experts; ++expert)
        if (table[expert] != MOE_SLOT_ABSENT && table[expert] >= live) {
          fail(when + ", block " + std::to_string(block) + ": its slot table names a slot past its live chunks");
          break;
        }
      if (chunks.planes()->size() != uint64_t{chunks.liveChunks()} * MOE_EXPERT_CHUNK_ADDRESSES)
        fail(when + ", block " + std::to_string(block) + ": its address table names other than its live chunks");
    }
    if (loneChunks.liveChunks() != 1) fail(when + ": the size of one block's chunk went");
  };
  run("at the cap");
  // Down to the floors, a chunk at a time, by the shares above them.
  for (int step = 0;; ++step) {
    const int size = next(true);
    const std::array<uint32_t, 2> before{liveOf(0), liveOf(1)};
    const uint64_t bytes = store.releaseAboveFloor();
    const std::string when = "after shrink " + std::to_string(step);
    if (size < 0) {
      if (bytes) fail(when + ": a size at its floor gave a chunk back");
      break;
    }
    const int other = 1 - size;
    if (liveOf(size) != before[size] - 1 || liveOf(other) != before[other] ||
        bytes != chunkBytes(size, before[size] - 1)) {
      fail(when + ": gave back " + std::to_string(bytes) + " bytes, not size " + std::to_string(size) +
           "'s last live chunk, the larger share above its floor");
      if (!bytes) break;
    }
    run(when);
  }
  ExpertStoreStats stats = store.stats();
  uint64_t floorBytes = fixed + arenaBytes(lone, shape.experts);
  for (size_t size = 0; size < 2; ++size) {
    const ExpertChunkLayout &layout = layouts[size];
    floorBytes += arenaBytes(*sizes[size], layout.first(layout.floorChunks));
    if (liveOf(size) != layout.floorChunks || layout.first(layout.floorChunks) < floor ||
        layout.first(layout.floorChunks - 1) >= floor)
      fail("at the floor: size " + std::to_string(size) + " keeps " + std::to_string(liveOf(size)) +
           " chunks, not the " + std::to_string(layout.floorChunks) + " its floor of " + std::to_string(floor) +
           " slots takes");
  }
  const int grows = next(false);
  if (stats.floorBytes != floorBytes || store.releaseAboveFloor() || grows < 0 ||
      store.stats().growUnitBytes != chunkBytes(grows, liveOf(grows)))
    fail("at the floor: " + std::to_string(stats.floorBytes) + " bytes, not the floor chunks' " +
         std::to_string(floorBytes) + ", or it gives more back or would take another chunk than the next");
  // Back to the caps, a chunk at a time, by the shares above the floors.
  for (int size; (size = next(false)) >= 0;) {
    const std::array<uint32_t, 2> before{liveOf(0), liveOf(1)};
    const int other = 1 - size;
    if (!store.growTowardCap(splash::test::admitAll) || liveOf(size) != before[size] + 1 ||
        liveOf(other) != before[other] || loneChunks.liveChunks() != 1) {
      fail("a regrow took another chunk than size " + std::to_string(size) +
           "'s next, the smaller share above its floor");
      break;
    }
  }
  run("after the regrows");
  if (store.stats().growUnitBytes || liveOf(0) != layouts[0].chunks || liveOf(1) != layouts[1].chunks)
    fail("after the regrows: the sizes are not at their caps");
  // A restore takes back the floors alone, in one admission.
  store.release();
  uint32_t needed = 0;
  const auto admit = [&](uint64_t, const std::function<void()> &allocate) -> AllocationResult {
    ++needed;
    allocate();
    return {};
  };
  require(store.restore(admit), "a restore at the floors did not end");
  if (needed != 1 || liveOf(0) != layouts[0].floorChunks || liveOf(1) != layouts[1].floorChunks ||
      loneChunks.liveChunks() != 1 || store.stats().resident < shape.experts)
    fail("a restore took " + std::to_string(needed) + " admissions, not one for the floors alone");
  run("after a restore at the floors");
  while (store.stats().growUnitBytes)
    if (!store.growTowardCap(splash::test::admitAll)) {
      fail("a regrow after a restore at the floors was refused");
      break;
    }
  if (liveOf(0) != layouts[0].chunks || liveOf(1) != layouts[1].chunks)
    fail("regrows after a restore at the floors did not bring the sizes back to their caps");
  run("after regrows from the floors");
  printf("streamed experts of two sizes in %u and %u chunks, their floors in %u and %u, beside a size of one block: "
         "given back and taken back by their shares above their floors, through a restore at the floors, bitwise "
         "the resident experts' %s\n",
         layouts[0].chunks, layouts[1].chunks, layouts[0].floorChunks, layouts[1].floorChunks,
         failures ? "FAIL" : "ok");
  return failures;
}

// A load whose host steps do not run (one before them threw, as a streamed
// table's stage that fails does) still dispatches its repack, which then
// has no job: a shrink forgot the last load's, whose slots it gave back. Two
// blocks in memory for both blocks' experts but three, with a floor of a
// block's experts and elastic chunks of an eighth of the slots' bytes: block
// 1's long chunk loads into the floor chunk, then block 0's into the elastic
// chunks above it, its last round staging into the last; every chunk above
// the floor goes; then a command whose first host step throws before block
// 0's decode step's load fails with that step's error alone, and leaves the
// floor chunk's bytes and the slot tables as they were (run under
// MTL_SHADER_VALIDATION=1, a repack of the slots given back would also be an
// access out of bounds).
int streamedSkippedLoadAfterShrink(const std::string &metallibPath, const MoeShape &shape,
                                   const std::filesystem::path &directory) {
  std::mt19937 rng(241);
  MetalBackend backend(metallibPath);
  const Model m = makeModel(backend, shape, Q4K, true, rng);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts - 3;
  ExpertStoreOptions options = storeOptions(arenaBytes(m, slots) + kSpareBytes, file.blocks, shape);
  options.floorBytes = ExpertStore::fixedBytes(file.blocks, shape) + arenaBytes(m, shape.experts);
  options.elasticChunkBytes = arenaBytes(m, slots / 8);
  ExpertStore store(backend, file.blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  Buffers b;
  freshRows(backend, b, shape, rng);
  const StepPlan chunk = prefillStep(shape, kRaggedChunkRows), decode = decodeStep(shape, 1);
  static_cast<void>(runWeights(backend, streamed[1], b, chunk));
  static_cast<void>(runWeights(backend, streamed[0], b, chunk));
  if (!store.releaseToFloor() || streamed[0].chunks.liveChunks() != 1) {
    printf("  a skipped load after a shrink: the store gave nothing back FAIL\n");
    return 1;
  }
  // The floor chunk's regions and the slot tables, as they are.
  const auto contents = [](const MetalBuffer &buffer) {
    const auto *bytes = static_cast<const uint8_t *>(buffer.contents());
    return std::vector<uint8_t>(bytes, bytes + buffer.sizeBytes());
  };
  std::vector<std::vector<uint8_t>> regions;
  for (const MetalBuffer &region : *streamed[0].chunks.planes()) regions.push_back(contents(region));
  const std::vector<uint8_t> tables[] = {contents(streamed[0].slotTable), contents(streamed[1].slotTable)};
  allocate(backend, b, decode.plan);
  verifyLanes(backend, b, decode);
  CommandGraph graph;
  graph.host([] { throw std::runtime_error("test step before a load"); });
  splash::test::addMoeStep(graph, b.moe, streamed[0], decode.plan);
  std::string error;
  try {
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  } catch (const MetalBackendError &caught) {
    error = caught.what();
  }
  bool unchanged = contents(streamed[0].slotTable) == tables[0] && contents(streamed[1].slotTable) == tables[1];
  for (size_t region = 0; region < regions.size(); ++region)
    unchanged = unchanged && contents((*streamed[0].chunks.planes())[region]) == regions[region];
  if (error.find("test step before a load") == std::string::npos || !unchanged) {
    printf("  a load whose host steps did not run after a shrink failed its command with \"%s\", or a repack "
           "wrote the floor chunk or a slot table changed FAIL\n",
           error.c_str());
    return 1;
  }
  printf("streamed experts: a load whose host steps do not run after a shrink repacks nothing ok\n");
  return 0;
}

// A size whose slots would take more than MOE_EXPERT_MAX_CHUNKS chunks of the
// largest buffer, which the expert kernels' address table holds at most, is
// refused: two blocks in memory for a block's experts and three more, under a
// largest buffer of a sixtieth of their bytes.
int streamedChunkLimit(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  std::mt19937 rng(243);
  const Model m = makeModel(backend, shape, Q4K, true, rng);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = shape.experts + 3, arena = arenaBytes(m, slots);
  ExpertStoreOptions options = storeOptions(arena + kSpareBytes, file.blocks, shape);
  options.bufferBytes = arena / 60;
  const std::string expected = "takes more than " + std::to_string(MOE_EXPERT_MAX_CHUNKS);
  std::string refusal;
  try {
    ExpertStore refused(backend, file.blocks, shape, options);
  } catch (const std::invalid_argument &error) {
    refusal = error.what();
  }
  if (refusal.find(expected) == std::string::npos) {
    printf("streamed experts: a size of more than %u chunks of the largest buffer was not refused (%s) FAIL\n",
           MOE_EXPERT_MAX_CHUNKS, refusal.c_str());
    return 1;
  }
  printf("streamed experts: a size of more than %u chunks of the largest buffer is refused ok\n",
         MOE_EXPERT_MAX_CHUNKS);
  return 0;
}

// A source written since it was opened fails the load that reads it, which
// fails its command, and every later load; the store reports why.
int streamedSourceChanges(const std::string &metallibPath, const MoeShape &shape,
                          const std::filesystem::path &directory) {
  std::mt19937 rng(245);
  MetalBackend backend(metallibPath);
  const Model m = makeModel(backend, shape, Q4K, true, rng);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = shape.experts;
  ExpertStore store(backend, file.blocks, shape, storeOptions(arenaBytes(m, slots), file.blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 2> blocks{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, blocks[block]);
  const BlockMoeWeights &streamed = blocks[0];
  Buffers b;
  freshRows(backend, b, shape, rng);
  // A one-row chunk loads top-k of the block's experts, which leaves the long
  // chunk below experts to read; a decode step's rows could route them all.
  static_cast<void>(runWeights(backend, streamed, b, prefillStep(shape, 1)));
  {
    std::ofstream append(file.path, std::ios::binary | std::ios::app);
    append.put(0);
  }
  std::string error;
  try {
    // The chunk's rows route experts that are not resident.
    static_cast<void>(runWeights(backend, streamed, b, prefillStep(shape, kRaggedChunkRows)));
  } catch (const MetalBackendError &caught) {
    error = caught.what();
  }
  const std::string failure = store.stats().failure;
  if (error.find("host step failed") == std::string::npos ||
      error.find("written while the model is loaded") == std::string::npos ||
      failure.find("written while the model is loaded") == std::string::npos) {
    printf("streamed experts: a load of a written source did not fail its command (%s), or the store reports "
           "\"%s\" FAIL\n",
           error.c_str(), failure.c_str());
    return 1;
  }
  printf("streamed experts: a load of a written source fails its command, and the store reports it ok\n");
  return 0;
}

// Integer experts stored along their weight's columns (GPTQ's, AWQ's):
// reading any rows of an expert's tensors reads all of its codes
// (readIntegerRows), so the store reads them a whole expert a piece, each
// once. Eight experts of Qwen3.6-35B-A3B's projections (gate and up 512 x
// 2048, down 2048 x 512) of GPTQ's 4 bits in groups of 128, a size of one
// block, which the store reads as it is built, in pieces of at most 4 MiB:
// one holds six of an expert's 655,360 native bytes and would split the
// seventh.
int integerExpertsReadOnce(MetalBackend &backend, const std::filesystem::path &directory) {
  using splash::model::SourceTensor;
  using splash::model::gguf::TensorRows;
  const MoeShape shape{2048, 8, 2, 512};
  const uint32_t format = quant_zero_point_format_of(4, 128);
  const QuantFormat &q = kQuantFormats[format];
  const std::array<uint64_t, 3> rows{shape.expertIntermediateSize, shape.expertIntermediateSize, shape.hiddenSize},
      columns{shape.hiddenSize, shape.hiddenSize, shape.expertIntermediateSize};
  // Each expert's I32 .qweight [columns / 8, rows], F16 .scales [groups,
  // rows] (finite, 2^-7 to 2^-6) and I32 .qzeros [groups, rows / 8], back to
  // back.
  struct Placed final {
    uint64_t codes, scales, zeros;
  };
  std::array<std::vector<Placed>, 3> placed;
  std::vector<uint8_t> bytes;
  uint32_t seed = 77;
  const auto append = [&](uint64_t count, bool scales) {
    const uint64_t at = bytes.size();
    for (uint64_t i = 0; i < count; i += 2) {
      seed = seed * 1664525u + 1013904223u;
      const uint16_t value = scales ? uint16_t(0x2000 | (seed >> 22)) : uint16_t(seed >> 16);
      bytes.push_back(uint8_t(value));
      bytes.push_back(uint8_t(value >> 8));
    }
    return at;
  };
  for (size_t z = 0; z < 3; ++z)
    for (uint32_t e = 0; e < shape.experts; ++e) {
      const uint64_t groups = columns[z] / 128;
      const uint64_t codes = append(columns[z] / 8 * rows[z] * 4, false), scales = append(groups * rows[z] * 2, true);
      placed[z].push_back({codes, scales, append(groups * rows[z] / 8 * 4, false)});
    }
  const std::filesystem::path path = directory / "integer-experts.bin";
  splash::test::writeFile(path, bytes);
  const auto source = std::make_shared<splash::model::WeightSource>(path);
  std::deque<SourceTensor> tensors;
  splash::model::gguf::StreamedExperts experts;
  for (size_t z = 0; z < 3; ++z) {
    splash::model::gguf::Repack &repack = experts.projections[z];
    repack.format = format;
    repack.rows = shape.experts * rows[z];
    repack.columns = columns[z];
    const uint64_t groups = columns[z] / 128;
    for (const Placed &at : placed[z]) {
      const SourceTensor &codes =
          tensors.emplace_back(SourceTensor{source.get(), "I32", {columns[z] / 8, rows[z]}, at.codes, 0});
      const SourceTensor &scales =
          tensors.emplace_back(SourceTensor{source.get(), "F16", {groups, rows[z]}, at.scales, 0});
      const SourceTensor &zeros =
          tensors.emplace_back(SourceTensor{source.get(), "I32", {groups, rows[z] / 8}, at.zeros, 0});
      TensorRows expert;
      expert.name = "experts." + std::to_string(z);
      expert.type = q.ggml_type;
      expert.rows = rows[z];
      expert.rowBytes = splash::model::ggufRowBytes(q, columns[z]);
      expert.file = source.get();
      expert.safetensors = {.codes = &codes,
                            .scales = &scales,
                            .zeros = &zeros,
                            .layout = splash::model::gguf::IntegerLayout::Gptq,
                            .group = 128};
      repack.sources.push_back(expert);
    }
  }
  for (SourceTensor &tensor : tensors)
    tensor.bytes = tensor.shape[0] * tensor.shape[1] * (tensor.dtype == "F16" ? 2 : 4);
  StreamedBlocks blocks{{experts}, source, {[file = source.get()] { file->checkUnchanged(); }}};
  // Each expert's rows read alone, once.
  gReadBytes = 0;
  gCountReads = true;
  for (size_t z = 0; z < 3; ++z) {
    std::vector<uint8_t> native(rows[z] * splash::model::ggufRowBytes(q, columns[z]));
    for (uint32_t e = 0; e < shape.experts; ++e)
      splash::model::readRepackRows(experts.projections[z], e * rows[z], rows[z], native.data());
  }
  const uint64_t once = gReadBytes.exchange(0);
  uint64_t arena = 0;
  for (size_t z = 0; z < 3; ++z) {
    const splash::model::GgufPlaneBytes planes = splash::model::ggufPlaneBytes(q, rows[z], columns[z]);
    for (const uint64_t plane : {planes.plane0, planes.plane1, planes.meta})
      arena += splash::model::alignWeightOffset(shape.experts * plane);
  }
  uint64_t resident = 0;
  {
    ExpertStore store(backend, blocks, shape, storeOptions(arena + kSpareBytes, blocks, shape));
    gCountReads = false;
    resident = store.stats().resident;
  }
  const uint64_t read = gReadBytes.exchange(0);
  const bool ok = resident == shape.experts && read == once;
  printf("streamed experts: GPTQ experts are read once each as the store is built (%llu bytes, each read alone "
         "%llu) %s\n",
         (unsigned long long)read, (unsigned long long)once, ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

// A round that needs the places of experts it does not route, which a
// read-ahead still reads, ends those reads and takes their places, keeping
// those of the experts it routes that the read-ahead read. A block of 512
// experts, top 8, stages 256. Prefill predicts experts 0 to 7. Decode
// predicts just expert 1. Hold reads of 1 to 7 while the next block routes
// expert 0 and 255 more, so it must take back an unused read's place.
int streamedLateReadAhead(MetalBackend &backend, const std::filesystem::path &directory, bool decode) {
  std::mt19937 rng(247);
  const MoeShape shape{256, 512, 8, 256};
  const uint32_t hidden = shape.hiddenSize;
  Model m = makeModel(backend, shape, modelFormats(shape, Q40, false, true), rng);
  // Input column g < 64 routes experts 8g to 8g + 7, and column 64 expert 0
  // and 8 to 14.
  std::vector<float> router(uint64_t{shape.experts} * hidden, 0.0f);
  for (uint32_t e = 0; e < shape.experts; ++e) router[uint64_t{e} * hidden + e / 8] = 10.0f;
  for (const uint32_t e : {0u, 8u, 9u, 10u, 11u, 12u, 13u, 14u}) router[uint64_t{e} * hidden + 64] = 10.0f;
  router[hidden] = 11.0f; // expert 1 ranks first for column 0
  m.router.values = router;
  m.router.segment = floatSegment(backend, router, shape.experts, hidden);
  m.weights.router = m.router.segment;
  const ExpertFile file(m, directory / "late-read-ahead.bin");
  ExpertStore store(backend, file.blocks, shape, storeOptions(arenaBytes(m, 2 * shape.experts), file.blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  const StepPlan step = decode ? decodeStep(shape, 4, 8) : prefillStep(shape, 32);
  // A chunk that reads nothing ahead: its 33 rows are more than a cycle's
  // and fewer than a long chunk's.
  const StepPlan warm = prefillStep(shape, 33);
  // Fresh rows whose input in the router's columns is column(row)'s alone,
  // over the chunk's rows, which hold the step's.
  const auto rowsRouting = [&](Buffers &b, const auto &column) {
    freshRows(backend, b, shape, rng);
    for (uint32_t row = 0; row < warm.plan.rows(); ++row) {
      float *input = b.input.data() + uint64_t{row} * hidden;
      std::fill_n(input, 65, 0.0f);
      input[column(row)] = 1.0f;
    }
    b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  };
  Buffers first, second;
  rowsRouting(first, [](uint32_t) { return 0u; });
  rowsRouting(second, [](uint32_t row) { return row ? row + 1 : 64u; });
  const std::vector<uint16_t> want = runWeights(backend, m.weights, second, step);
  std::memset(second.moe.output.contents(), 0, second.moe.output.sizeBytes());
  // The first block's experts resident, by the chunk, so that no read ahead
  // runs before the command below, whose first step reads only the second
  // block's ahead.
  static_cast<void>(runWeights(backend, streamed[0], first, warm));
  allocate(backend, first, step.plan);
  verifyLanes(backend, first, step);
  const splash::model::gguf::TensorRows &gate = file.blocks.blocks[0].projections[0].sources[0];
  const auto gateOf = [&](uint32_t expert) {
    return gate.file->dataOffset() + gate.offset + uint64_t{expert} * shape.expertIntermediateSize * gate.rowBytes;
  };
  struct stat written {};
  require(!stat(file.path.c_str(), &written), "the test's expert file is gone");
  gHoldAfter = gateOf(0);
  gHoldBefore = gateOf(8);
  gHeldReads = 0;
  gHoldFile = written.st_ino;
  CommandGraph graph;
  splash::test::addMoeStep(graph, first.moe, streamed[0], step.plan);
  // The second block's load runs once a read ahead is held, or a second on.
  graph.host([] {
    for (int wait = 0; !gHeldReads && wait < 1000; ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    gHoldFile = 0;
  });
  splash::test::addMoeStep(graph, second.moe, streamed[1], step.plan);
  std::string error;
  try {
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  } catch (const std::exception &caught) {
    error = caught.what();
  }
  gHoldFile = 0;
  const auto *output = static_cast<const uint16_t *>(second.moe.output.contents());
  const bool ok = error.empty() && gHeldReads && std::equal(want.begin(), want.end(), output) &&
                  slotsHoldTheirExperts(m, streamed[1], second, step.plan) && store.stats().failure.empty();
  printf("streamed experts: a round that needs the places of experts it does not route that a read-ahead still "
         "reads ends those reads and takes them (%u reads held; \"%s\"; \"%s\") %s\n",
         gHeldReads.load(), error.c_str(), store.stats().failure.c_str(), ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: expert_store_test <metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      const splash::test::TemporaryDirectory directory("expert-store");
      int failures = 0;
      splitFloorFileCache(backend, directory.path());
      checkStoreAllocation(backend, directory.path());
      for (const MoeShape &shape : kShapes) {
        printf("%u experts, top %u, hidden %u, %u wide:\n", shape.experts, shape.expertsPerToken, shape.hiddenSize,
               shape.expertIntermediateSize);
        failures += streamedExperts(backend, shape, directory.path()) +
                    streamedChunkOrder(backend, shape, directory.path()) +
                    streamedUnionLoads(backend, shape, directory.path()) +
                    streamedLoneBlockSize(backend, shape, directory.path()) +
                    streamedRounds(backend, shape, directory.path()) +
                    streamedReadFailures(argv[1], shape, directory.path()) +
                    streamedFaultBeforeRound(argv[1], shape, directory.path()) +
                    streamedRefusal(backend, shape, directory.path()) +
                    streamedChunks(backend, shape, directory.path()) +
                    streamedElastic(backend, shape, directory.path()) +
                    streamedPool(backend, shape, directory.path()) +
                    streamedElasticSizes(backend, shape, directory.path()) +
                    streamedMlxLayouts(backend, shape, directory.path()) +
                    streamedFusedExperts(backend, shape, directory.path()) +
                    streamedStartsAtItsFloor(backend, shape, directory.path()) +
                    streamedSkippedLoadAfterShrink(argv[1], shape, directory.path()) +
                    streamedChunkLimit(backend, shape, directory.path()) +
                    streamedSourceChanges(argv[1], shape, directory.path());
      }
      printf("%u experts, top %u, hidden %u, %u wide:\n", kFlashNextExperts.experts, kFlashNextExperts.expertsPerToken,
             kFlashNextExperts.hiddenSize, kFlashNextExperts.expertIntermediateSize);
      failures += streamedExperts(backend, kFlashNextExperts, directory.path(), {{Q20, false}});
      failures += integerExpertsReadOnce(backend, directory.path());
      for (bool decode : {false, true}) failures += streamedLateReadAhead(backend, directory.path(), decode);
      if (failures) {
        std::cerr << "expert_store_test: " << failures << " failures\n";
        return 1;
      }
      std::cout << "expert_store_test: PASS\n";
    } catch (const std::exception &error) {
      std::cerr << "FAIL: " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}
