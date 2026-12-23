#include "diffusion/BlockStack.hpp"

#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "HostMemory.hpp"
#include "diffusion/Operators.hpp"
#include "diffusion/ReadPace.hpp"
#include "diffusion/StoredWeights.hpp"
#include "metal/abi/Diffusion.h"
#include "metal/abi/QuantFormat.h"
#include "model/WeightSource.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>
#include <exception>
#include <iterator>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;

// The streamed blocks in memory at once: the one the GPU runs, and the next one,
// which the readers fill meanwhile. A third would save no time: where a read
// takes longer than the GPU's work before it, the drive never idles.
constexpr uint32_t kSlots = 2;

// What the GPU writes of a packed projection (StoredProjection), each part from a page
// on, as the Neural Engine takes them: its rows in int8, their scales in fp32 and as
// the Neural Engine has them, or its rows in bf16.
struct WrittenValues final {
  uint64_t rows = 0, scales = 0, aneScales = 0;  // where each begins
  uint64_t end = 0;
  WrittenValues() = default;
  WrittenValues(uint64_t start, uint64_t outputs, uint64_t inputs, bool int8) : rows(start) {
    scales = rows + alignUp(outputs * inputs * (int8 ? 1 : 2));
    aneScales = scales + (int8 ? alignUp(outputs * sizeof(float)) : 0);
    end = aneScales + (int8 ? alignUp(outputs * sizeof(__fp16)) : 0);
  }
};

// A projection's values among its block's and, if they are packed, where the GPU
// writes them among those of the block that runs.
struct PlacedValues final {
  ProjectionWeights BlockWeights::*projection;
  uint64_t offset = 0;
  std::vector<PackedRows> packed{};
  std::vector<MetalBuffer> inputScales{};  // of each of these, bf16 or none
  WrittenValues written{};
};

struct StoredBlock final {
  BlockWeights weights;            // without its projections' values
  std::vector<PlacedValues> places;
  uint64_t writtenBytes = 0;       // of its packed projections
  bool int8 = false;               // whether these become int8
  std::vector<ValuePiece> pieces;  // of those values, one projection after another
  bool given = false;              // some of which another program has
  MetalBuffer kept;                // the values, of a block that stays in memory
  [[nodiscard]] uint64_t bytes() const noexcept { return pieces.back().end(); }
};

// Memory of a streamed block's values, and the block that is read into it.
struct Slot final {
  MetalBuffer memory;
  uint32_t block = 0;
  std::shared_ptr<model::SsdReaders::Batch> reads;
  // When they began and were done, in awakeMilliseconds().
  double begun = 0;
  std::shared_ptr<std::atomic<double>> done;
};

// The memory this process may still take: what macOS would give without
// compressing any, for which it keeps the file cache's floor, and the GPU's working
// set.
uint64_t availableBytes(const metal::MetalBackend &backend) {
  const uint64_t limit = backend.capabilities().recommendedMaxWorkingSetBytes,
                 allocated = backend.memoryStats().allocatedBytes;
  uint64_t available = limit - std::min(limit, allocated);
  if (const auto host = sampleHostPages())
    available = std::min(available, saturatingSubtract(host->memory(false).available,
                                                       fileCacheFloorPages().value_or(0) * host->pageSize));
  return available;
}

// The weights of a norm that a model leaves out.
MetalBuffer unitNorm(metal::MetalBackend &backend, size_t width) {
  MetalBuffer norm = backend.allocateBuffer(width * 2, metal::BufferStorage::Shared, "unit norm");
  std::ranges::fill(std::span(static_cast<__bf16 *>(norm.contents()), width), __bf16(1.0f));
  return norm;
}

StoredBlock storedBlock(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
                        const BlockSource &source) {
  StoredBlock block;
  block.int8 = source.packedArithmetic == Arithmetic::Int8;
  // Returns whether the Neural Engine may take a share of the projection.
  const auto place = [&](ProjectionSource BlockSource::*projection, ProjectionWeights BlockWeights::*weights) {
    if ((source.*projection).empty()) return false;
    StoredProjection stored = storedProjection(checkpoint, source.*projection);
    const bool shared = stored.shared();  // before its packed rows go to their place
    const std::string &label = (source.*projection).front().module;
    block.weights.*weights = {stored.outputs, stored.inputs, {}, loadPieces(backend, stored.scales, label),
                              loadPieces(backend, stored.bias, label)};
    // Each from a page on, as the Neural Engine takes them.
    PlacedValues placed{.projection = weights, .offset = block.pieces.empty() ? 0 : alignUp(block.bytes()),
                        .packed = std::move(stored.packed)};
    for (ValuePiece piece : stored.values) {
      piece.offset += placed.offset;
      block.pieces.push_back(std::move(piece));
    }
    if (!placed.packed.empty()) {
      for (const PackedRows &rows : placed.packed)
        placed.inputScales.push_back(rows.inputScales ? loadBf16(backend, *rows.inputScales, label) : MetalBuffer{});
      placed.written = {block.writtenBytes, stored.outputs, stored.inputs, block.int8};
      block.writtenBytes = placed.written.end;
    }
    block.places.push_back(std::move(placed));
    return shared;
  };
  block.weights.shared = true;
  for (const BlockProjection &projection : kBlockProjections)
    block.weights.shared &= place(projection.source, projection.weights);
  // Those of a ControlNet on its rows' way in and out stay with the GPU.
  place(&BlockSource::before, &BlockWeights::before);
  place(&BlockSource::after, &BlockWeights::after);
  block.given = std::ranges::any_of(block.pieces,
                                    [](const ValuePiece &piece) { return piece.tensor->file->descriptor() < 0; });
  const auto norm = [&](const std::string &tensor, size_t width) {
    return tensor.empty() ? unitNorm(backend, width) : loadBf16(backend, checkpoint, tensor);
  };
  block.weights.attentionNorm = norm(source.attentionNorm, block.weights.heads.inputs);
  block.weights.feedForwardNorm = norm(source.feedForwardNorm, block.weights.gate.inputs);
  const auto updateNorm = [&](const std::string &tensor) {
    return tensor.empty() ? MetalBuffer{} : loadBf16(backend, checkpoint, tensor);
  };
  block.weights.attentionUpdateNorm = updateNorm(source.attentionUpdateNorm);
  block.weights.feedForwardUpdateNorm = updateNorm(source.feedForwardUpdateNorm);
  // For the widest head.
  block.weights.queryNorm = norm(source.queryNorm, DIFFUSION_ATTENTION_WIDE_HEAD);
  block.weights.keyNorm = norm(source.keyNorm, DIFFUSION_ATTENTION_WIDE_HEAD);
  block.weights.attentionArithmetic = source.attentionArithmetic;
  return block;
}

} // namespace

struct BlockStack::Impl final {
  metal::MetalBackend &backend;
  model::SsdReaders &readers;
  // Whose blocks lie from `first` on.
  struct Included final {
    std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint;
    uint32_t first = 0, count = 0;
  };
  std::vector<Included> included;  // the first: what the stack was made of
  std::deque<StoredBlock> blocks;  // which stay where they are as others come
  uint64_t slotBytes = 0;          // the widest block's
  MetalBuffer written;             // the packed weights of the block that runs, for one block at a time
  std::vector<Slot> slots;         // in the order their blocks run
  std::vector<uint32_t> order;     // of the blocks that run, or ran last
  bool running = false, again = false;  // whether it runs, and whether another run follows
  uint32_t end = 0;                     // of the places in the order that run
  ReadPace pace;                        // of the streamed blocks' reads

  Impl(metal::MetalBackend &backend, model::SsdReaders &readers,
       const std::shared_ptr<const model::SafetensorsCheckpoint> &checkpoint, const std::vector<BlockSource> &sources)
      : backend(backend), readers(readers) {
    include(checkpoint, sources);
    slots.resize(std::min(kSlots, included.front().count));
    follow({});
  }
  ~Impl() { stopReads(); }

  uint32_t include(const std::shared_ptr<const model::SafetensorsCheckpoint> &checkpoint,
                   std::span<const BlockSource> sources) {
    const auto same = std::ranges::find(included, checkpoint, &Included::checkpoint);
    if (same != included.end()) return same->first;
    const Included made{checkpoint, static_cast<uint32_t>(blocks.size()), static_cast<uint32_t>(sources.size())};
    std::vector<StoredBlock> stored;
    for (const BlockSource &source : sources) stored.push_back(storedBlock(backend, *checkpoint, source));
    std::ranges::move(stored, std::back_inserter(blocks));
    included.push_back(made);
    slotBytes = widestBytes();
    return made.first;
  }
  void exclude(const model::SafetensorsCheckpoint &checkpoint) {
    const auto gone =
        std::ranges::find(included, &checkpoint, [](const Included &each) { return each.checkpoint.get(); });
    if (gone == included.end()) return;
    const Included theirs = *gone;
    included.erase(gone);
    slotBytes = widestBytes();
    for (Slot &slot : slots) {
      const bool holds = slot.block >= theirs.first && slot.block < theirs.first + theirs.count;
      if (!holds && slot.memory.sizeBytes() <= slotBytes) continue;
      if (slot.reads) readers.stop(*slot.reads);
      slot = {};
    }
    for (uint32_t index = theirs.first; index < theirs.first + theirs.count; ++index) blocks[index] = {};
    if (written.sizeBytes() > widestWritten()) written = {};
  }
  [[nodiscard]] uint64_t widestBytes() const {
    uint64_t widest = 0;
    for (const Included &each : included)
      for (uint32_t index = each.first; index < each.first + each.count; ++index)
        widest = std::max(widest, blocks[index].bytes());
    return widest;
  }

  // Has memory for what the GPU writes of a block, and of any other.
  void holdWritten(const StoredBlock &block) {
    if (written.sizeBytes() >= block.writtenBytes) return;
    written = backend.allocateBuffer(widestWritten(), metal::BufferStorage::Shared, "written weights");
  }
  [[nodiscard]] uint64_t widestWritten() const {
    return std::ranges::max(blocks, {}, &StoredBlock::writtenBytes).writtenBytes;
  }

  // Takes an order for the runs to come; none: of all blocks that it was made of.
  void follow(std::span<const uint32_t> next) {
    order.assign(next.begin(), next.end());
    if (!next.empty()) return;
    order.resize(included.front().count);
    std::iota(order.begin(), order.end(), 0u);
  }
  [[nodiscard]] StoredBlock &at(size_t place) { return blocks[order[place % order.size()]]; }
  // The blocks of the order that do not stay in memory.
  [[nodiscard]] size_t streamed() const {
    return static_cast<size_t>(std::ranges::count_if(order, [&](uint32_t index) { return !blocks[index].kept; }));
  }

  // Reads the streamed blocks from a place of the order on into the slots. The first
  // ones follow the last if the stack runs again.
  void readAhead(size_t place) {
    if (!streamed()) return;
    for (Slot &slot : slots) {
      while (at(place).kept) ++place;
      const bool later = !running || place >= end;
      if (later && ((running && !again) || at(place).given)) return;
      read(slot, order[place % order.size()]);
      while (repeats(place)) ++place;
      ++place;
    }
  }
  // Whether the block at a place runs at the next one too, as that of a ControlNet which
  // goes by two pictures does: it stays in its slot for that.
  [[nodiscard]] bool repeats(size_t place) const {
    const size_t at = place % order.size();
    return at + 1 < order.size() && order[at + 1] == order[at];
  }

  // Reads block `index` into `slot`, unless it holds or reads it already.
  void read(Slot &slot, uint32_t index) {
    const std::vector<ValuePiece> &pieces = blocks[index].pieces;
    if (slot.reads) {
      if (slot.memory && slot.block == index && slot.reads->taken() == pieces.size() && !slot.reads->failure()) return;
      readers.stop(*slot.reads);
    }
    if (!slot.memory || slot.memory.sizeBytes() < blocks[index].bytes())
      slot.memory = backend.allocateBuffer(slotBytes, metal::BufferStorage::Shared, "block weights");
    holdWritten(blocks[index]);
    slot.block = index;
    slot.begun = awakeMilliseconds();
    slot.reads = readers.start(
        pieces.size(),
        [&pieces, memory = static_cast<uint8_t *>(slot.memory.contents())](size_t piece) {
          pieces[piece].read(memory);
        },
        readers.readers(), [done = slot.done = std::make_shared<std::atomic<double>>()](const auto &) {
          *done = awakeMilliseconds();
        });
  }

  // Returns once block `index` is in memory.
  void finishReads(uint32_t index) {
    if (blocks[index].kept) return;
    Slot &slot = slotOf(index);
    readers.finish(*slot.reads);
    if (const std::exception_ptr failure = slot.reads->failure()) {
      slot.reads.reset();  // The next run reads it again.
      std::rethrow_exception(failure);
    }
  }

  void stopReads() {
    for (const Slot &slot : slots)
      if (slot.reads) readers.stop(*slot.reads);
  }

  Slot &slotOf(uint32_t index) { return *std::ranges::find(slots, index, &Slot::block); }

  // Block `index` with its values where they are read or, of packed ones, where the
  // GPU writes them at the start of the block's command.
  BlockWeights weights(metal::CommandGraph &graph, uint32_t index) {
    const StoredBlock &stored = blocks[index];
    BlockWeights block = stored.weights;
    const MetalBuffer &memory = stored.kept ? stored.kept : slotOf(index).memory;
    holdWritten(stored);
    for (const PlacedValues &place : stored.places) {
      ProjectionWeights &w = block.*place.projection;
      const uint64_t values = uint64_t{w.outputs} * w.inputs;
      if (place.packed.empty()) {
        w.values = backend.view(memory, place.offset, values * (w.quantized() ? 1 : 2));
        continue;
      }
      w.values = backend.view(written, place.written.rows, values * (stored.int8 ? 1 : 2));
      if (stored.int8) {
        w.scales = backend.view(written, place.written.scales, w.outputs * sizeof(float));
        w.aneScales = backend.view(written, place.written.aneScales, alignUp(w.outputs * sizeof(__fp16)));
      }
      for (size_t index = 0; index < place.packed.size(); ++index) {
        const PackedRows &rows = place.packed[index];
        // What is a row's of a buffer that has one, from the first of these on.
        const auto from = [&](const MetalBuffer &buffer, uint64_t rowBytes) {
          return buffer ? backend.view(buffer, rows.first * rowBytes, rows.count * rowBytes) : MetalBuffer{};
        };
        addWrittenRows(graph,
                       {backend.view(memory, place.offset + rows.offset,
                                     rows.count * quant_stored_row_bytes(rows.format, w.inputs)),
                        rows.format, place.inputScales[index]},
                       {from(w.values, w.inputs * (stored.int8 ? 1 : 2)), from(w.scales, sizeof(float))},
                       from(w.aneScales, sizeof(__fp16)), rows.count, w.inputs);
      }
    }
    return block;
  }

  // The GPU ran the block at a place, and does not at the next: its slot goes on to
  // the block after those ahead, or the block stays: in the slot's memory, which gets
  // other, or in memory of its own size where a wider block's was made for the slot.
  void release(size_t place) {
    StoredBlock &block = at(place);
    if (block.kept || (place + 1 < end && repeats(place))) return;
    const bool stays = again && pace.falls() && streamed() > slots.size();
    MetalBuffer &memory = slots.front().memory;
    const bool wider = memory.sizeBytes() > block.bytes();
    if ((block.given || stays) && availableBytes(backend) > (wider ? block.bytes() : slotBytes)) {
      if (!block.given) pace.relieve();
      block.kept = wider ? backend.allocateBuffer(block.bytes(), metal::BufferStorage::Shared, "block weights")
                         : std::exchange(memory, {});
      if (wider) std::memcpy(block.kept.contents(), memory.contents(), block.bytes());
    }
    std::ranges::rotate(slots, slots.begin() + 1);
    readAhead(place + 1);
  }

  // Gives back blocks that stay, spread evenly over all as they are.
  uint64_t giveBlocksBack(uint64_t bytes) {
    uint64_t given = 0;
    for (size_t step = blocks.size(); step && given < bytes; step /= 2)
      for (size_t index = 0; index < blocks.size() && given < bytes; index += step)
        if (const MetalBuffer kept = std::exchange(blocks[index].kept, {})) given += kept.sizeBytes();
    return given;
  }

  uint64_t giveSlotsBack() {
    stopReads();
    uint64_t given = 0;
    for (Slot &slot : slots)
      if (const MetalBuffer memory = std::exchange(slot, {}).memory) given += memory.sizeBytes();
    if (const MetalBuffer memory = std::exchange(written, {})) given += memory.sizeBytes();
    return given;
  }

  void run(const Encode &encode, const Finished &finished, uint32_t first) {
    readAhead(first);
    metal::CommandTicket running;
    double submitted = 0;
    // Waits for the block at a place, which the GPU runs, and tells of it before the
    // GPU has another one, which a run given up here would have to wait for.
    const auto await = [&](uint32_t place) {
      const double seconds = running.wait().gpuSeconds;
      if (finished) finished(place, seconds);
    };
    // While the GPU runs a block, the next one is encoded and read.
    for (uint32_t place = first; place < end; ++place) {
      const uint32_t index = order[place];
      metal::CommandGraph graph;
      const BlockWeights read = weights(graph, index);
      encode(graph, place, read);
      if (place > first) await(place - 1);
      const double idle = awakeMilliseconds();
      finishReads(index);
      const double ready = awakeMilliseconds();
      running = backend.submitCommandAsync(graph.command());
      if (place > first) {
        if (!blocks[index].kept) {
          const Slot &slot = slotOf(index);
          pace.read(slot.begun, *slot.done, idle);
        }
        pace.passed(ready - submitted);
        release(place - 1);
      }
      submitted = ready;
    }
    await(end - 1);
    release(end - 1);
  }
};

BlockStack::BlockStack(metal::MetalBackend &backend, model::SsdReaders &readers,
                       std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint, std::vector<BlockSource> blocks)
    : impl_(std::make_unique<Impl>(backend, readers, checkpoint, blocks)) {}
BlockStack::~BlockStack() = default;

uint64_t BlockStack::leastBytes(const model::SafetensorsCheckpoint &checkpoint, std::span<const BlockSource> blocks) {
  uint64_t widest = 0, written = 0;
  for (const BlockSource &block : blocks) {
    uint64_t bytes = 0, makes = 0;
    for (const BlockProjection &projection : kBlockProjections) {
      const StoredProjection stored = storedProjection(checkpoint, block.*projection.source);
      bytes += stored.values.back().end();
      if (!stored.packed.empty())
        makes = WrittenValues(makes, stored.outputs, stored.inputs, block.packedArithmetic == Arithmetic::Int8).end;
    }
    widest = std::max(widest, bytes);
    written = std::max(written, makes);
  }
  return kSlots * widest + written;
}

uint32_t BlockStack::include(const std::shared_ptr<const model::SafetensorsCheckpoint> &checkpoint,
                             std::span<const BlockSource> blocks) {
  return impl_->include(checkpoint, blocks);
}
void BlockStack::exclude(const model::SafetensorsCheckpoint &checkpoint) { impl_->exclude(checkpoint); }

void BlockStack::readAhead(std::span<const uint32_t> order) {
  impl_->follow(order);
  impl_->readAhead(0);
}

void BlockStack::run(const Encode &encode, const Finished &finished, bool again, const Part &part) {
  impl_->follow(part.order);
  impl_->end = std::min(part.end, static_cast<uint32_t>(impl_->order.size()));
  if (part.first >= impl_->end) throw std::invalid_argument("a run is of one block or more");
  impl_->again = again;
  impl_->running = true;
  try {
    impl_->run(encode, finished, part.first);
  } catch (...) {
    impl_->stopReads();
    impl_->running = false;
    throw;
  }
  impl_->running = false;
}

uint64_t BlockStack::giveBack(uint64_t bytes) {
  const uint64_t given = impl_->giveBlocksBack(bytes);
  return given < bytes ? given + impl_->giveSlotsBack() : given;
}

void BlockStack::makeRoom(uint64_t bytes) {
  const uint64_t available = availableBytes(impl_->backend);
  if (bytes > available) impl_->giveBlocksBack(bytes - available);
}

uint32_t BlockStack::blocks() const noexcept { return impl_->included.front().count; }

} // namespace splash::diffusion
