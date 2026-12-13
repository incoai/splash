#include "model/QwenState.hpp"

#include "metal/CommandGraph.hpp"
#include "ops/StateCodec.hpp"

#include <cstring>
#include <algorithm>
#include <thread>
#include <vector>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::model {
namespace {

using metal::MetalBuffer;

void *writableContents(const MetalBuffer &buffer, const char *name) {
  void *contents = buffer.contents();
  if (!contents) {
    throw std::logic_error(std::string(name) + " is not CPU-visible");
  }
  return contents;
}

// The buffer of a cell of no bytes is empty (QwenGdnCell): nothing to copy
// or clear. A large state (the 61.4 MiB cell, the 10 MiB rings) is split
// across a few engine threads: the copy is the same bytes, and one core's
// memcpy does not reach the machine's memory bandwidth. Small buffers stay
// on the caller's thread.
void copyExact(const MetalBuffer &destination, const MetalBuffer &source,
               const char *name) {
  if (destination.sizeBytes() != source.sizeBytes()) {
    throw std::logic_error(std::string(name) + " shape mismatch");
  }
  if (!destination)
    return;
  std::byte *to = static_cast<std::byte *>(writableContents(destination, name));
  const std::byte *from = static_cast<const std::byte *>(writableContents(source, name));
  const uint64_t bytes = destination.sizeBytes();
  constexpr uint64_t kParallelBytes = 8ull << 20;
  if (bytes < kParallelBytes) {
    std::memcpy(to, from, bytes);
    return;
  }
  // At most six: the destination is one buffer, and its pages are already
  // faulted by the state's allocation.
  constexpr uint32_t kThreads = 6;
  const uint64_t chunk = (bytes + kThreads - 1) / kThreads;
  std::array<std::thread, kThreads - 1> workers;
  uint32_t started = 0;
  try {
    for (uint32_t index = 1; index < kThreads; ++index) {
      const uint64_t begin = std::min(bytes, uint64_t{index} * chunk);
      const uint64_t end = std::min(bytes, begin + chunk);
      if (begin >= end)
        break;
      workers[started++] = std::thread([to, from, begin, end] { std::memcpy(to + begin, from + begin, end - begin); });
    }
  } catch (...) {
    // A thread the system would not start: finish its ranges here, then
    // join those that started below.
    for (uint32_t index = started + 1; index < kThreads; ++index) {
      const uint64_t begin = std::min(bytes, uint64_t{index} * chunk);
      const uint64_t end = std::min(bytes, begin + chunk);
      if (begin >= end)
        break;
      std::memcpy(to + begin, from + begin, end - begin);
    }
  }
  std::memcpy(to, from, std::min(bytes, chunk));
  for (uint32_t index = 0; index < started; ++index)
    workers[index].join();
}

void clear(const MetalBuffer &buffer, const char *name) {
  if (buffer)
    std::memset(writableContents(buffer, name), 0, buffer.sizeBytes());
}

// What a state file slot holds of a state: the first `cellBytes` of the
// buffer that holds its cached cell, unless the cell has no bytes, then its
// context window.
std::vector<std::span<std::byte>> stateSpans(const MetalBuffer &cell, uint64_t cellBytes, const MetalBuffer &window) {
  std::vector<std::span<std::byte>> spans;
  if (cellBytes)
    spans.emplace_back(static_cast<std::byte *>(writableContents(cell, "state IO")), cellBytes);
  spans.emplace_back(static_cast<std::byte *>(writableContents(window, "state IO")), window.sizeBytes());
  return spans;
}

// Copies what a cell holds beside its recurrent layers between a lane's cell
// and a cached one, whose layouts place it alike but for the auxiliary
// state's offset: every layer's convolution rows from the start, and the
// auxiliary state after the recurrent layers, each region whole.
void copyBesideRecurrent(const MetalBuffer &to, uint64_t toRecurrentBytes, const MetalBuffer &from,
                         uint64_t fromRecurrentBytes, const GdnStateLayout &layout) {
  if (!layout.cellBytes())
    return;
  auto *destination = static_cast<std::byte *>(writableContents(to, "GDN cell"));
  const auto *source = static_cast<const std::byte *>(writableContents(from, "GDN cell"));
  std::memcpy(destination, source, layout.convolutionBytes());
  std::memcpy(destination + layout.convolutionBytes() + toRecurrentBytes,
              source + layout.convolutionBytes() + fromRecurrentBytes, alignUp(layout.auxiliaryBytes));
}

class FileOffload final : public StateOffload {
public:
  FileOffload(std::shared_ptr<SlotFile::Operation> operation,
              std::shared_ptr<const CompositeState> state,
              std::shared_ptr<StateStaging> staging)
      : operation_(std::move(operation)), state_(std::move(state)),
        staging_(std::move(staging)) {
    if (staging_)
      ++staging_->writes;
  }
  // The staging copy is the write's source until the worker has stopped.
  ~FileOffload() override {
    operation_->drain();
    if (staging_)
      --staging_->writes;
  }
  bool ready() const noexcept override { return operation_->ready(); }
  bool finish() override { return operation_->wait(); }
  const std::shared_ptr<const CompositeState> &state() const noexcept override {
    return state_;
  }
private:
  std::shared_ptr<SlotFile::Operation> operation_;
  std::shared_ptr<const CompositeState> state_;
  std::shared_ptr<StateStaging> staging_;
};

class FileRestore final : public StateRestore {
public:
  FileRestore(std::shared_ptr<SlotFile::Operation> operation,
              std::function<void()> committed,
              std::function<std::shared_ptr<const CompositeState>()> snapshot)
      : operation_(std::move(operation)), committed_(std::move(committed)),
        snapshot_(std::move(snapshot)) {}
  ~FileRestore() override { operation_->drain(); }
  bool ready() const noexcept override { return operation_->ready(); }
  void cancel() noexcept override { operation_->cancel(); }
  bool finish() override {
    if (!operation_->wait()) return false;
    committed_();
    finished_ = true;
    return true;
  }
  std::shared_ptr<const CompositeState> snapshot() override {
    return finished_ ? snapshot_() : nullptr;
  }
private:
  std::shared_ptr<SlotFile::Operation> operation_;
  std::function<void()> committed_;
  std::function<std::shared_ptr<const CompositeState>()> snapshot_;
  bool finished_ = false;
};

// The views of a cell in `base` whose recurrent layers take
// `recurrentLayerBytes` each, a lane's or a cached state's.
GdnParityBuffers cellViews(metal::MetalBackend &backend, metal::MetalBuffer base, const GdnStateLayout &layout,
                           uint64_t recurrentLayerBytes) {
  const uint64_t recurrentBytes = uint64_t{layout.layers} * recurrentLayerBytes;
  if (base.sizeBytes() < layout.convolutionBytes() + recurrentBytes + alignUp(layout.auxiliaryBytes))
    throw std::invalid_argument("a GDN cell is larger than its buffer");
  GdnParityBuffers cell;
  cell.stateBase = std::move(base);
  cell.convolutionLayers.resize(layout.layers);
  cell.recurrentLayers.resize(layout.layers);
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    cell.convolutionLayers[layer] = backend.view(cell.stateBase, uint64_t{layer} * layout.convolutionLayerBytes(),
                                                 layout.convolutionLayerBytes());
    cell.recurrentLayers[layer] = backend.view(
        cell.stateBase, layout.convolutionBytes() + uint64_t{layer} * recurrentLayerBytes, recurrentLayerBytes);
  }
  if (layout.auxiliaryBytes)
    cell.auxiliary =
        backend.view(cell.stateBase, layout.convolutionBytes() + recurrentBytes, layout.auxiliaryBytes);
  return cell;
}

} // namespace

GdnParityBuffers gdnCellBuffers(metal::MetalBackend &backend, metal::MetalBuffer base, const GdnStateLayout &layout) {
  return cellViews(backend, std::move(base), layout, layout.recurrentLayerBytes());
}

uint64_t groupCellBytes(const GdnStateLayout &layout) noexcept {
  return layout.layers ? layout.convolutionLayerBytes() + layout.recurrentLayerBytes() + alignUp(layout.auxiliaryBytes)
                       : alignUp(layout.auxiliaryBytes);
}

GdnParityBuffers groupCellBuffers(metal::MetalBackend &backend, metal::MetalBuffer base, const GdnStateLayout &layout) {
  if (base.sizeBytes() < groupCellBytes(layout)) throw std::invalid_argument("a group cell is larger than its buffer");
  GdnParityBuffers cell;
  cell.stateBase = std::move(base);
  const uint64_t convolution = layout.layers ? layout.convolutionLayerBytes() : 0,
                 recurrent = layout.layers ? layout.recurrentLayerBytes() : 0;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    cell.convolutionLayers.push_back(backend.view(cell.stateBase, 0, convolution));
    cell.recurrentLayers.push_back(backend.view(cell.stateBase, convolution, recurrent));
  }
  if (layout.auxiliaryBytes)
    cell.auxiliary = backend.view(cell.stateBase, convolution + recurrent, layout.auxiliaryBytes);
  return cell;
}

GdnParityBuffers cachedCellBuffers(metal::MetalBackend &backend, metal::MetalBuffer base,
                                   const GdnStateLayout &layout) {
  return cellViews(backend, std::move(base), layout, layout.cachedRecurrentLayerBytes());
}

QwenGdnCell::QwenGdnCell(metal::MetalBackend &backend,
                         std::shared_ptr<StateAllocationTracker> tracker,
                         GdnStateLayout layout, GdnCellKind kind, std::string_view label)
    : tracker_(std::move(tracker)) {
  if (!tracker_)
    throw std::invalid_argument("Qwen state allocation tracker is empty");
  if (!layout.valid())
    throw std::invalid_argument("Qwen GDN state layout is invalid");
  const uint64_t bytes = kind == GdnCellKind::Running ? layout.cellBytes() : layout.cachedCellBytes();
  // Metal allocates no buffer of no bytes, and such a cell needs none.
  if (!bytes)
    return;
  const uint64_t before = backend.memoryStats().allocatedBytes;
  MetalBuffer base = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  buffers_ = kind == GdnCellKind::Running ? gdnCellBuffers(backend, std::move(base), layout)
                                          : cachedCellBuffers(backend, std::move(base), layout);
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  if (actualAllocatedBytes_ < bytes) {
    throw std::logic_error("Qwen GDN allocation is below declared bytes");
  }
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

QwenGdnCell::~QwenGdnCell() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

QwenStateReservation::QwenStateReservation(std::shared_ptr<QwenBufferPool> pool,
                                           QwenCachedBuffers buffers)
    : pool_(std::move(pool)), buffers_(std::move(buffers)) {
  if (!pool_ || !buffers_.gdn || !buffers_.window)
    throw std::invalid_argument("state reservation buffers are empty");
}

QwenStateReservation::~QwenStateReservation() {
  if (buffers_.gdn)
    pool_->give(std::move(buffers_));
}

const QwenCachedBuffers &QwenStateReservation::buffers() const {
  if (!buffers_.gdn)
    throw std::logic_error("a sealed state reservation holds no buffers");
  return buffers_;
}

QwenCompositeState::QwenCompositeState(std::shared_ptr<QwenBufferPool> pool,
                                       QwenCachedBuffers buffers,
                                       CompositeStateLayout layout,
                                       QwenLogicalLengths lengths,
                                       std::shared_ptr<SlotFile> file,
                                       std::shared_ptr<StateStaging> staging)
    : pool_(std::move(pool)), buffers_(std::move(buffers)), layout_(layout),
      lengths_(lengths), file_(std::move(file)), staging_(std::move(staging)) {
  if (!pool_ || !buffers_.gdn || !buffers_.window) {
    throw std::invalid_argument("composite state buffers are empty");
  }
}

QwenCompositeState::QwenCompositeState(CompositeStateLayout layout,
    QwenLogicalLengths lengths, std::shared_ptr<SlotFile> file,
    std::shared_ptr<SlotFile::Slot> disk)
    : layout_(layout), lengths_(lengths), file_(std::move(file)), disk_(std::move(disk)) {}

std::unique_ptr<StateOffload>
QwenCompositeState::offload(std::function<void()> completion) const {
  // The caller asked; nothing has changed since on the engine thread.
  if (!canOffload()) return {};
  const auto spans = stateSpans(buffers_.gdn->buffers().stateBase, layout_.target.cachedCellBytes(),
                                buffers_.window->buffer());
  return write(
      file_, staging_,
      [&](std::span<std::byte> staged) {
        std::byte *cursor = staged.data();
        for (auto span : spans)
          cursor = std::copy(span.begin(), span.end(), cursor);
      },
      layout_, lengths_, std::move(completion));
}

std::unique_ptr<StateOffload> QwenCompositeState::write(
    const std::shared_ptr<SlotFile> &file, const std::shared_ptr<StateStaging> &staging,
    const std::function<void(std::span<std::byte>)> &stage, CompositeStateLayout layout,
    QwenLogicalLengths lengths, std::function<void()> completion) {
  if (!staging->held())
    throw std::logic_error("a staged state write without the staging buffer");
  auto disk = file->acquire(layout.cachedBytes());
  if (!disk) return {};
  auto result = std::shared_ptr<const QwenCompositeState>(
      new QwenCompositeState(layout, lengths, file, disk));
  const std::span<std::byte> staged = staging->bytes();
  stage(staged);
  std::shared_ptr<SlotFile::Operation> operation;
  try {
    operation = file->write(
        std::move(disk), {std::span<const std::byte>(staged)},
        std::move(completion));
    // Callers check that the file takes writes, and only a failed write of
    // its own closes it: none is in flight beside this one.
    if (!operation)
      throw std::logic_error("the state file closed with no state write in flight");
    return std::make_unique<FileOffload>(operation, std::move(result), staging);
  } catch (...) {
    if (operation)
      operation->drain();
    throw;
  }
}

std::unique_ptr<StateOffload>
QwenCompositeState::persist(std::function<void()> completion) const {
  // As for offload(); it stages nothing.
  if (!canPersist())
    return {};
  auto disk = file_->acquire(layout_.cachedBytes());
  if (!disk)
    return {};
  auto copy = std::shared_ptr<const CompositeState>(
      new QwenCompositeState(layout_, lengths_, file_, disk));
  const auto spans = stateSpans(buffers_.gdn->buffers().stateBase, layout_.target.cachedCellBytes(),
                                buffers_.window->buffer());
  auto operation = file_->write(std::move(disk), {spans.begin(), spans.end()},
                                std::move(completion));
  // As for write(): nothing stops the file between the check and the write.
  if (!operation)
    throw std::logic_error("the state file closed with no state write in flight");
  return std::make_unique<FileOffload>(operation, std::move(copy), nullptr);
}

void QwenCompositeState::label(std::vector<std::byte> label) const {
  if (disk_)
    file_->label(disk_, std::move(label));
}

QwenCompositeState::~QwenCompositeState() {
  if (pool_)
    pool_->give(std::move(buffers_));
}

QwenStateStorage::QwenStateStorage(metal::MetalBackend &backend,
                                   metal::AllocationAdmission admitAllocation,
                                   CompositeStateLayout layout,
                                   std::shared_ptr<SlotFile> file)
    : backend_(backend), admitAllocation_(std::move(admitAllocation)),
      layout_(layout),
      allocations_(std::make_shared<StateAllocationTracker>()),
      pool_(std::make_shared<QwenBufferPool>()) {
  if (!admitAllocation_)
    throw std::invalid_argument("Qwen state allocation admission is required");
  if (!layout_.valid())
    throw std::invalid_argument("Qwen composite state layout is invalid");
  if (file) {
    file_ = std::move(file);
    staging_ = std::make_shared<StateStaging>();
    staging_->buffer = backend_.allocateBuffer(
        layout_.cachedBytes(), metal::BufferStorage::Shared, "qwen-state-staging");
  }
  if (!layout_.target.cellBytes())
    emptyCell_ = std::shared_ptr<QwenGdnCell>(
        new QwenGdnCell(backend_, allocations_, layout_.target, GdnCellKind::Running, "qwen-state-empty-gdn"));
}

QwenStateStorage::~QwenStateStorage() {
  pool_->open = false;
  pool_->cells.clear();
  pool_->cachedCells.clear();
  pool_->rings.clear();
  pool_->windows.clear();
}

PoolState QwenStateStorage::stagingState() const noexcept {
  if (!staging_)
    return {.name = "state_staging", .rebuildOnly = true};
  const uint64_t bytes = layout_.cachedBytes();
  const bool held = staging_->held(), takes = file_->takesWrite();
  const bool kept = held && (takes || staging_->writes);
  return {.name = "state_staging",
          .floorBytes = kept ? bytes : 0,
          .currentBytes = held ? bytes : 0,
          .capBytes = takes ? bytes : 0,
          .releaseUnitBytes = held && !kept ? bytes : 0,
          .growUnitBytes = takes && !held ? bytes : 0,
          .rebuildOnly = true};
}

uint64_t QwenStateStorage::releaseStaging() noexcept {
  if (!stagingState().releaseUnitBytes)
    return 0;
  const uint64_t bytes = staging_->buffer.sizeBytes();
  staging_->buffer = {};
  return bytes;
}

metal::AllocationResult QwenStateStorage::growStaging(const metal::AllocationAdmission &admit) {
  if (!stagingState().growUnitBytes)
    return {};
  return admit(layout_.cachedBytes(), [&] {
    staging_->buffer = backend_.allocateBuffer(layout_.cachedBytes(), metal::BufferStorage::Shared, "qwen-state-staging");
  });
}

const QwenLaneMetadata &QwenStateStorage::metadata(uint32_t index) const {
  return lane(index).metadata;
}

const GdnParityBuffers &QwenStateStorage::current(uint32_t index) const {
  const Lane &assigned = lane(index);
  requireAssigned(assigned);
  return assigned.cells.gdn[assigned.metadata.activeParity]->buffers();
}

const GdnParityBuffers &QwenStateStorage::next(uint32_t index) const {
  const Lane &assigned = lane(index);
  requireAssigned(assigned);
  return assigned.cells.gdn[assigned.metadata.activeParity ^ 1]->buffers();
}

const std::vector<DFlashDraftRingLayer> &
QwenStateStorage::draft(uint32_t index) const {
  const Lane &assigned = lane(index);
  requireAssigned(assigned);
  return assigned.cells.draft->layers();
}

const MetalBuffer &QwenStateStorage::window(uint32_t index) const {
  const Lane &assigned = lane(index);
  requireAssigned(assigned);
  return assigned.cells.window->buffer();
}

metal::AllocationResult
QwenStateStorage::tryActivateLane(uint32_t index, uint64_t requestId, uint64_t extraBytes,
                                  const std::function<void()> &allocateExtra) {
  if (!requestId)
    throw std::invalid_argument("request id must be non-zero");
  Lane &current = lane(index);
  if (current.metadata.assigned()) {
    throw std::logic_error("Qwen lane is already assigned");
  }
  Buffers buffers;
  if (auto admission =
          acquire(kLaneBuffers, "qwen-state-lane-" + std::to_string(index), buffers, extraBytes, allocateExtra);
      !admission)
    return admission;
  current.cells = std::move(buffers);
  current.metadata = {requestId, 0, {}, 0};
  return {};
}

void QwenStateStorage::releaseLane(uint32_t index, uint64_t requestId) {
  Lane &current = lane(index);
  requireAssigned(current);
  if (!requestId || current.metadata.requestId != requestId) {
    throw std::logic_error("Qwen lane owner mismatch");
  }
  // Parity one first, so the next activation pops parity zero first and a
  // reactivated lane gets its previous buffers back in the same order.
  for (uint32_t parity = current.cells.gdn.size(); parity > 0;) {
    --parity;
    QwenBufferPool::giveCell(pool_->cells, std::move(current.cells.gdn[parity]));
  }
  pool_->rings.push_back(std::move(current.cells.draft));
  pool_->windows.push_back(std::move(current.cells.window));
  current.metadata = {};
}

void QwenStateStorage::clearForColdStart(uint32_t index) {
  const Lane &target = lane(index);
  requireAssigned(target);
  if (target.metadata.lengths != QwenLogicalLengths{})
    throw std::logic_error("a cold start begins at logical length zero");
  clear(current(index).stateBase, "cold-start GDN state");
}

void QwenStateStorage::clearDraftRings(uint32_t index) {
  const Lane &target = lane(index);
  requireAssigned(target);
  // A failed lane's verify ticket can end while its draft tail still
  // reads the rings. Never write them after a wait was abandoned either.
  backend_.checkHealth();
  backend_.settleTail();
  for (const DFlashDraftRingLayer &layer : target.cells.draft->layers()) {
    clear(layer.keys, "draft ring keys");
    clear(layer.values, "draft ring values");
  }
}

uint64_t QwenStateStorage::releaseOneIdle(bool keepLane) noexcept {
  const BufferCounts kept = keptForStart(keepLane, false);
  // A pooled draft ring may be one that a decode cycle's tail still binds
  // (Runtime::decodeAsync), which holds its memory until the tail ends: wait
  // for the tail, as a release of memory does (MetalBackend::releaseMemory),
  // so that the ring's bytes return now. A tail that failed left the backend
  // unhealthy, which says why.
  if (idleCells() <= kept.cells && !idleCachedCells() && idleRings() > kept.rings) {
    try {
      backend_.settleTail();
    } catch (...) {
      return 0;
    }
  }
  const uint64_t before = backend_.memoryStats().allocatedBytes;
  if (idleCells() > kept.cells)
    pool_->cells.pop_back();
  else if (idleCachedCells())
    pool_->cachedCells.pop_back();
  else if (idleRings() > kept.rings)
    pool_->rings.pop_back();
  else if (idleWindows() > kept.windows)
    pool_->windows.pop_back();
  else
    return 0;
  const uint64_t after = backend_.memoryStats().allocatedBytes;
  return before >= after ? before - after : 0;
}

uint32_t QwenStateStorage::idleCells() const noexcept {
  return static_cast<uint32_t>(pool_->cells.size());
}

uint32_t QwenStateStorage::idleCachedCells() const noexcept {
  return static_cast<uint32_t>(pool_->cachedCells.size());
}

uint32_t QwenStateStorage::idleRings() const noexcept {
  return static_cast<uint32_t>(pool_->rings.size());
}

uint32_t QwenStateStorage::idleWindows() const noexcept {
  return static_cast<uint32_t>(pool_->windows.size());
}

QwenStateStorage::BufferCounts QwenStateStorage::idle() const noexcept {
  return {idleCells(), idleCachedCells(), idleRings(), idleWindows()};
}

QwenStateStorage::BufferCounts QwenStateStorage::keptForStart(bool keepLane, bool afterStart) const noexcept {
  const bool inService = afterStart || std::ranges::any_of(lanes_, [](const Lane &lane) {
    return lane.metadata.assigned();
  });
  return keepLane && !inService ? kLaneBuffers : BufferCounts{};
}

QwenStateStorage::BufferCounts QwenStateStorage::beyond(BufferCounts count, BufferCounts taken) noexcept {
  const auto left = [](uint32_t of, uint32_t less) { return of - std::min(of, less); };
  return {left(count.cells, taken.cells), left(count.cachedCells, taken.cachedCells), left(count.rings, taken.rings),
          left(count.windows, taken.windows)};
}

uint64_t QwenStateStorage::bytes(BufferCounts buffers) const noexcept {
  return uint64_t{buffers.cells} * layout_.target.cellBytes() +
         uint64_t{buffers.cachedCells} * layout_.target.cachedCellBytes() +
         uint64_t{buffers.rings} * layout_.draft.ringBytes() + uint64_t{buffers.windows} * layout_.draft.windowBytes();
}

std::optional<uint32_t> QwenStateStorage::statesToActivate() const noexcept {
  const BufferCounts lacked = beyond(kLaneBuffers, idle());
  // A lane takes no cell of the pool's when its cells have no bytes.
  if (lacked.rings || (lacked.cells && !emptyCell_))
    return std::nullopt;
  return lacked.windows;
}

uint64_t QwenStateStorage::idleBytes(uint32_t evictedStates, bool afterStart, bool keepLane) const noexcept {
  BufferCounts pooled = afterStart ? beyond(idle(), kLaneBuffers) : idle();
  pooled.cachedCells += evictedStates * kStateBuffers.cachedCells;
  pooled.windows += evictedStates * kStateBuffers.windows;
  return bytes(beyond(pooled, keptForStart(keepLane, afterStart)));
}

uint64_t QwenStateStorage::startBytes() const noexcept { return bytes(beyond(kLaneBuffers, idle())); }

void QwenStateStorage::updateLengths(uint32_t index,
                                     QwenLogicalLengths lengths) {
  validateLengths(lengths, false);
  Lane &current = lane(index);
  requireAssigned(current);
  current.metadata.lengths = lengths;
}

void QwenStateStorage::swapParity(uint32_t index) {
  Lane &current = lane(index);
  requireCommitted(current);
  current.metadata.activeParity ^= 1;
}

void QwenStateStorage::swapDecodeParity(uint32_t index, uint32_t path) {
  Lane &current = lane(index);
  requireAssigned(current);
  if (!(path & 1) || path >> ExecutionLimits::targetVerifyRows)
    throw std::invalid_argument("a decode step accepts a path of its rows from its anchor's");
  current.metadata.activeParity ^= 1;
  current.metadata.pendingPath = path;
}

// A prompt-end checkpoint's state: the lane's running cell and context
// window, copied, so it keeps a length the page-aligned cached form refuses.
// It is private to the storage that made it; the cache holds it as an
// opaque CompositeState and drops it with the checkpoint.
class QwenEndState final : public CompositeState {
public:
  QwenEndState(std::shared_ptr<QwenBufferPool> pool, std::shared_ptr<QwenGdnCell> cell,
               std::shared_ptr<DFlashDraftRing> rings, std::shared_ptr<DFlashContextWindow> window,
               CompositeStateLayout layout, QwenLogicalLengths lengths)
      : pool_(std::move(pool)), cell_(std::move(cell)), rings_(std::move(rings)),
        window_(std::move(window)), layout_(layout), lengths_(lengths),
        bytes_(layout.target.cellBytes() + layout.draft.ringBytes() + layout.draft.windowBytes()) {}
  ~QwenEndState() override {
    if (!pool_ || !pool_->open)
      return;
    if (cell_)
      pool_->cells.push_back(std::move(cell_));
    if (rings_)
      pool_->rings.push_back(std::move(rings_));
    if (window_)
      pool_->windows.push_back(std::move(window_));
  }
  [[nodiscard]] uint64_t bytes() const noexcept override { return bytes_; }
  [[nodiscard]] bool carriesDraftRings() const noexcept override { return true; }

private:
  std::shared_ptr<QwenBufferPool> pool_;
  std::shared_ptr<QwenGdnCell> cell_;
  std::shared_ptr<DFlashDraftRing> rings_;
  std::shared_ptr<DFlashContextWindow> window_;
  CompositeStateLayout layout_;
  QwenLogicalLengths lengths_;
  uint64_t bytes_ = 0;
  friend class QwenStateStorage;
};

std::shared_ptr<const QwenCompositeState>
QwenStateStorage::snapshot(uint32_t index) {
  return snapshot(index, lane(index).metadata.lengths);
}

std::shared_ptr<const QwenCompositeState>
QwenStateStorage::snapshot(uint32_t index, QwenLogicalLengths lengths) {
  return keep(index, lengths, [&](QwenStateReservation &reservation) { storeState(index, reservation); });
}

std::shared_ptr<const CompositeState>
QwenStateStorage::snapshotEnd(uint32_t index) {
  const Lane &source = lane(index);
  requireCommitted(source);
  const QwenLogicalLengths lengths = source.metadata.lengths;
  validateEndLengths(lengths);
  Buffers buffers;
  const metal::AllocationResult admitted =
      acquire(BufferCounts{.cells = 1, .rings = 1, .windows = 1}, "qwen-end-state", buffers);
  if (!admitted)
    return nullptr;
  const GdnParityBuffers &from = current(index);
  copyExact(buffers.gdn[0]->buffers().stateBase, from.stateBase, "end GDN state");
  const std::vector<DFlashDraftRingLayer> &fromRings = draft(index);
  const std::vector<DFlashDraftRingLayer> &toRings = buffers.draft->layers();
  for (size_t layer = 0; layer < fromRings.size(); ++layer) {
    copyExact(toRings[layer].keys, fromRings[layer].keys, "end draft ring keys");
    copyExact(toRings[layer].values, fromRings[layer].values, "end draft ring values");
  }
  copyExact(buffers.window->buffer(), window(index), "end context window");
  return std::shared_ptr<const CompositeState>(new QwenEndState(
      pool_, std::move(buffers.gdn[0]), std::move(buffers.draft), std::move(buffers.window),
      layout_, lengths));
}

std::shared_ptr<const QwenCompositeState>
QwenStateStorage::keep(uint32_t index, QwenLogicalLengths lengths,
                       const std::function<void(QwenStateReservation &)> &store) {
  // Before anything is allocated; `store` and seal() check again.
  requireCommitted(lane(index));
  validateLengths(lengths, true);
  metal::AllocationFailure refusal;
  const std::shared_ptr<QwenStateReservation> reservation = reserve(refusal);
  if (!reservation)
    return nullptr;
  store(*reservation);
  return seal(*reservation, lengths);
}

std::shared_ptr<QwenStateReservation>
QwenStateStorage::reserve(metal::AllocationFailure &refusal) {
  Buffers buffers;
  refusal = acquire(kStateBuffers, "qwen-state-cache", buffers).failure;
  if (refusal != metal::AllocationFailure::None)
    return nullptr;
  return std::shared_ptr<QwenStateReservation>(new QwenStateReservation(
      pool_, {std::move(buffers.cached), std::move(buffers.window)}));
}

std::shared_ptr<const QwenCompositeState>
QwenStateStorage::saveReply(const MetalBuffer &cell, const MetalBuffer &window, QwenLogicalLengths lengths,
                            const std::function<void(uint64_t)> &fund) {
  if (!idleWindows())
    return {};
  if (!idleCachedCells() && !emptyCell_) {
    if (!idleCells() || layout_.target.cachedCellBytes() > layout_.target.cellBytes())
      return {};
    const uint64_t released = releaseOneIdle(false);
    if (released < layout_.target.cachedCellBytes())
      return {};
    fund(released);
  }
  metal::AllocationFailure refusal;
  const auto destination = reserve(refusal);
  if (!destination)
    return {};
  copyExact(destination->buffers().gdn->buffers().stateBase, cell, "reply cell");
  copyExact(destination->buffers().window->buffer(), window, "reply window");
  return seal(*destination, lengths);
}

void QwenStateStorage::addCode(metal::CommandGraph &graph, bool quantize, const GdnParityBuffers &cell,
                               const GdnParityBuffers &cached) const {
  const GdnStateLayout &gdn = layout_.target;
  const MetalBuffer running = backend_.view(cell.stateBase, gdn.convolutionBytes(), gdn.recurrentBytes());
  const MetalBuffer codes = backend_.view(cached.stateBase, gdn.convolutionBytes(), gdn.cachedRecurrentBytes());
  // A cached state in the running format is the lane's bytes; its layers
  // are as far apart as a lane's either way.
  if (!gdn.cachedCodes)
    ops::StateCodec::addCopy(graph, quantize ? running : codes, quantize ? codes : running, gdn.codecShape());
  else if (quantize)
    ops::StateCodec::addQuantize(graph, running, codes, gdn.codecShape());
  else
    ops::StateCodec::addDequantize(graph, codes, running, gdn.codecShape());
}

void QwenStateStorage::addCodecPreparation(metal::CommandGraph &graph, uint32_t index) const {
  if (!layout_.target.layers)
    return;
  addCode(graph, true, current(index), next(index));
  addCode(graph, false, current(index), next(index));
}

void QwenStateStorage::code(bool quantize, const GdnParityBuffers &cell, const GdnParityBuffers &cached) {
  const GdnStateLayout &gdn = layout_.target;
  if (gdn.layers) {
    metal::CommandGraph graph;
    addCode(graph, quantize, cell, cached);
    static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
  }
  if (quantize)
    copyBesideRecurrent(cached.stateBase, gdn.cachedRecurrentBytes(), cell.stateBase, gdn.recurrentBytes(), gdn);
  else
    copyBesideRecurrent(cell.stateBase, gdn.recurrentBytes(), cached.stateBase, gdn.cachedRecurrentBytes(), gdn);
}

void QwenStateStorage::storeState(uint32_t index, QwenStateReservation &reservation) {
  requireCommitted(lane(index));
  code(true, current(index), reservation.buffers().gdn->buffers());
  copyWindow(index, reservation);
}

void QwenStateStorage::copyBeside(uint32_t index, QwenStateReservation &reservation) const {
  requireCommitted(lane(index));
  const GdnStateLayout &gdn = layout_.target;
  copyBesideRecurrent(reservation.buffers().gdn->buffers().stateBase, gdn.cachedRecurrentBytes(),
                      current(index).stateBase, gdn.recurrentBytes(), gdn);
  copyWindow(index, reservation);
}

void QwenStateStorage::copyWindow(uint32_t index, QwenStateReservation &reservation) const {
  copyExact(reservation.buffers().window->buffer(), window(index), "cached context window");
}

std::shared_ptr<const QwenCompositeState>
QwenStateStorage::seal(QwenStateReservation &reservation, QwenLogicalLengths lengths) const {
  if (reservation.pool_ != pool_)
    throw std::invalid_argument("a state reservation of another storage");
  validateLengths(lengths, true);
  // A reservation sealed before holds no buffers, which the state refuses.
  return std::shared_ptr<const QwenCompositeState>(new QwenCompositeState(
      pool_, std::exchange(reservation.buffers_, {}), layout_, lengths, file_, staging_));
}

std::unique_ptr<StateOffload>
QwenStateStorage::snapshotToDisk(uint32_t index, std::function<void()> completion) {
  const Lane &source = lane(index);
  requireCommitted(source);
  validateLengths(source.metadata.lengths, true);
  // The caller asked; nothing has changed since on the engine thread.
  if (!canSnapshotToDisk())
    return {};
  // The staging holds a slot's bytes: a cached cell, then the window.
  return QwenCompositeState::write(
      file_, staging_,
      [&](std::span<std::byte> staged) {
        code(true, current(index), cachedCellBuffers(backend_, staging_->buffer, layout_.target));
        const MetalBuffer &from = window(index);
        std::memcpy(staged.data() + layout_.target.cachedCellBytes(), writableContents(from, "context window"),
                    from.sizeBytes());
      },
      layout_, source.metadata.lengths, std::move(completion));
}

metal::AllocationResult
QwenStateStorage::acquire(BufferCounts counts, std::string_view label, Buffers &buffers, uint64_t extraBytes,
                          const std::function<void()> &allocateExtra) {
  uint32_t cells = counts.cells;
  bool cached = counts.cachedCells != 0;
  const bool rings = counts.rings != 0;
  // Cells of no bytes are all the empty cell, which neither an admission nor
  // the pool sees.
  if (emptyCell_) {
    std::fill_n(buffers.gdn.begin(), cells, emptyCell_);
    if (cached)
      buffers.cached = emptyCell_;
    cells = 0;
    cached = false;
    counts.cells = counts.cachedCells = 0;
  }
  const uint32_t pooledCells =
      std::min(cells, static_cast<uint32_t>(pool_->cells.size()));
  const bool pooledCached = !pool_->cachedCells.empty();
  const bool pooledRings = !pool_->rings.empty();
  const bool pooledWindow = !pool_->windows.empty();
  Buffers fresh;
  if (const uint64_t missing = bytes(beyond(counts, idle())) + extraBytes) {
    const auto admission = admitAllocation_(missing, [&] {
      if (allocateExtra)
        allocateExtra();
      for (uint32_t cell = pooledCells; cell < cells; ++cell) {
        fresh.gdn[cell] = std::shared_ptr<QwenGdnCell>(new QwenGdnCell(
            backend_, allocations_, layout_.target, GdnCellKind::Running,
            std::string(label) + "-gdn-" + std::to_string(cell)));
      }
      if (cached && !pooledCached) {
        fresh.cached = std::shared_ptr<QwenGdnCell>(
            new QwenGdnCell(backend_, allocations_, layout_.target, GdnCellKind::Cached, std::string(label) + "-gdn"));
      }
      if (rings && !pooledRings) {
        fresh.draft = std::shared_ptr<DFlashDraftRing>(new DFlashDraftRing(
            backend_, allocations_, layout_.draft,
            std::string(label) + "-draft"));
      }
      if (!pooledWindow) {
        fresh.window = std::shared_ptr<DFlashContextWindow>(new DFlashContextWindow(
            backend_, allocations_, layout_.draft, std::string(label) + "-window"));
      }
    });
    // What a driver's refusal left of the attempt goes with `fresh`.
    if (!admission)
      return admission;
  }
  for (uint32_t cell = 0; cell < pooledCells; ++cell) {
    buffers.gdn[cell] = std::move(pool_->cells.back());
    pool_->cells.pop_back();
  }
  for (uint32_t cell = pooledCells; cell < cells; ++cell)
    buffers.gdn[cell] = std::move(fresh.gdn[cell]);
  const auto take = [](auto &pool, auto &allocated, bool pooled) {
    if (!pooled)
      return std::move(allocated);
    auto taken = std::move(pool.back());
    pool.pop_back();
    return taken;
  };
  if (cached)
    buffers.cached = take(pool_->cachedCells, fresh.cached, pooledCached);
  if (rings)
    buffers.draft = take(pool_->rings, fresh.draft, pooledRings);
  buffers.window = take(pool_->windows, fresh.window, pooledWindow);
  return {};
}

void QwenStateStorage::restore(uint32_t index, const QwenCompositeState &state,
                               bool restoreDraftState) {
  code(false, current(index), state.buffers_.gdn->buffers());
  if (restoreDraftState)
    copyExact(window(index), state.buffers_.window->buffer(), "restored context window");
  restoreLengths(index, state.lengths_, restoreDraftState);
}

void QwenStateStorage::restoreLengths(uint32_t index, QwenLogicalLengths lengths,
                                     bool restoreDraftState) {
  Lane &destination = lane(index);
  if (!restoreDraftState) {
    lengths.draftBase = lengths.targetTokens;
    lengths.draftLength = 0;
    lengths.windowEnd = lengths.targetTokens;
  }
  destination.metadata.lengths = lengths;
}

std::unique_ptr<StateRestore> QwenStateStorage::beginRestore(
    uint32_t index, const CompositeState &state, bool restoreDraftState,
    std::function<void()> completion, std::function<void()> committed) {
  if (const auto *end = dynamic_cast<const QwenEndState *>(&state)) {
    if (end->layout_ != layout_)
      throw std::invalid_argument("incompatible Qwen end state");
    validateEndLengths(end->lengths_);
    requireCommitted(lane(index));
    copyExact(current(index).stateBase, end->cell_->buffers().stateBase, "end GDN state");
    const std::vector<DFlashDraftRingLayer> &fromRings = end->rings_->layers();
    const std::vector<DFlashDraftRingLayer> &toRings = draft(index);
    for (size_t layer = 0; layer < fromRings.size(); ++layer) {
      copyExact(toRings[layer].keys, fromRings[layer].keys, "end draft ring keys");
      copyExact(toRings[layer].values, fromRings[layer].values, "end draft ring values");
    }
    copyExact(window(index), end->window_->buffer(), "end context window");
    restoreLengths(index, end->lengths_, restoreDraftState);
    committed();
    return {};
  }
  const auto *typed = dynamic_cast<const QwenCompositeState *>(&state);
  if (!typed || typed->layout_ != layout_)
    throw std::invalid_argument("incompatible Qwen composite state");
  validateLengths(typed->lengths_, true);
  requireCommitted(lane(index));
  if (!typed->disk_) {
    restore(index, *typed, restoreDraftState);
    committed();
    return {};
  }
  // The read takes the window along whether or not the restore uses it:
  // the copy that promotes the state copies it from the lane.
  auto spans = stateSpans(next(index).stateBase, layout_.target.cachedCellBytes(), window(index));
  auto commit = [this, index, lengths = typed->lengths_, restoreDraftState,
                 committed = std::move(committed)] {
    if (layout_.target.cachedCellBytes())
      code(false, current(index), landing(index));
    restoreLengths(index, lengths, restoreDraftState);
    committed();
  };
  auto operation = typed->file_->read(typed->disk_, std::move(spans), std::move(completion));
  try {
    return std::make_unique<FileRestore>(operation, std::move(commit),
        [this, index, lengths = typed->lengths_] { return promoteRead(index, lengths); });
  } catch (...) {
    operation->drain();
    throw;
  }
}

GdnParityBuffers QwenStateStorage::landing(uint32_t index) const {
  return cachedCellBuffers(backend_, next(index).stateBase, layout_.target);
}

std::shared_ptr<const QwenCompositeState>
QwenStateStorage::promoteRead(uint32_t index, QwenLogicalLengths lengths) {
  return keep(index, lengths, [&](QwenStateReservation &reservation) {
    if (const uint64_t bytes = layout_.target.cachedCellBytes())
      std::memcpy(writableContents(reservation.buffers().gdn->buffers().stateBase, "cached GDN state"),
                  writableContents(next(index).stateBase, "landed GDN state"), bytes);
    copyWindow(index, reservation);
  });
}

std::shared_ptr<const CompositeState> QwenStateStorage::adopt(const SlotRecord &record,
                                                              uint32_t tokens) {
  if (!file_)
    throw std::logic_error("Qwen states are taken back only from a disk tier");
  const uint32_t window = std::min(tokens, ExecutionLimits::draftContextTokens);
  const QwenLogicalLengths lengths{tokens, tokens - window, window, tokens};
  validateLengths(lengths, true);
  if (record.payloadBytes != layout_.cachedBytes())
    throw std::invalid_argument("a recorded Qwen state does not match the state layout");
  return std::shared_ptr<const CompositeState>(
      new QwenCompositeState(layout_, lengths, file_, file_->adopt(record)));
}

QwenStateStorage::Lane &QwenStateStorage::lane(uint32_t index) {
  if (index >= lanes_.size()) {
    throw std::out_of_range("invalid Qwen lane");
  }
  return lanes_[index];
}

const QwenStateStorage::Lane &QwenStateStorage::lane(uint32_t index) const {
  if (index >= lanes_.size()) {
    throw std::out_of_range("invalid Qwen lane");
  }
  return lanes_[index];
}

void QwenStateStorage::validateLengths(const QwenLogicalLengths &lengths,
                                       bool cacheSnapshot) const {
  if (lengths.draftLength > ExecutionLimits::draftContextTokens ||
      lengths.draftEnd() > lengths.targetTokens ||
      lengths.windowEnd > lengths.draftEnd()) {
    throw std::invalid_argument("invalid draft ring metadata");
  }
  if (cacheSnapshot &&
      (!lengths.targetTokens ||
       !lengths.hasCompleteDraftWindow(ExecutionLimits::draftContextTokens) ||
       lengths.targetTokens % kv::kPageTokens)) {
    throw std::invalid_argument(
        "composite snapshot requires equal page-aligned committed lengths");
  }
  // Prefill keeps the window with the rings, and so does decode where it
  // captures states.
  if (cacheSnapshot && !lengths.hasCurrentContextWindow())
    throw std::logic_error("a composite snapshot needs the context window of its draft rings");
}

void QwenStateStorage::validateEndLengths(const QwenLogicalLengths &lengths) const {
  if (lengths.draftLength > ExecutionLimits::draftContextTokens ||
      lengths.draftEnd() > lengths.targetTokens ||
      lengths.windowEnd > lengths.draftEnd()) {
    throw std::invalid_argument("invalid draft ring metadata");
  }
  if (!lengths.targetTokens ||
      !lengths.hasCompleteDraftWindow(ExecutionLimits::draftContextTokens) ||
      !lengths.hasCurrentContextWindow()) {
    throw std::invalid_argument("an end snapshot needs a complete draft window");
  }
}

void QwenStateStorage::requireAssigned(const Lane &current) {
  if (!current.metadata.assigned()) {
    throw std::logic_error("Qwen lane is not assigned");
  }
}

void QwenStateStorage::requireCommitted(const Lane &current) {
  requireAssigned(current);
  if (current.metadata.pendingPath)
    throw std::logic_error("Qwen lane state has decoded rows pending");
}

} // namespace splash::model
