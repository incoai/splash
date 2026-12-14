#include "video/model/OriginalWeights.hpp"

#include "AwakeClock.hpp"
#include "metal/abi/video/Layout.h"
#include "model/WeightImages.hpp"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>

namespace splash::video::model {
namespace {

using splash::AwakeClock;
using splash::millisecondsSince;

constexpr int64_t D = H3_DIT_HIDDEN, C = H3_DIT_INNER, F = H3_DIT_FFN;
constexpr int64_t kRows[OriginalStream::kTensors] = {3 * C, D, 2 * F, D};  // qkv: 3 of its parts
constexpr int64_t kColumns[OriginalStream::kTensors] = {D, C, D, F};
constexpr const char *kNames[OriginalStream::kTensors] = {"qkv", "out", "fc1", "fc2"};
// Slots of the ring: a bf16 block is 771 MB (2 x the int8 one); two keep the reader one block ahead of the GPU,
// which a step on the original weights (GEMMs 1.8 x the int8 kernels', R4.md) leaves time for.
constexpr int kSlots = 2;
// Weights per piece: the load step of bf16 output (its planes are 3/4 of that).
constexpr uint64_t kPieceWeights = splash::model::kLoadStepBytes / 2;

} // namespace

std::optional<OriginalRecipe> originalRecipe(const std::filesystem::path &ditDir) {
  std::filesystem::path folder = ditDir;
  folder += ".original";
  std::error_code missing;
  if (!std::filesystem::is_directory(folder, missing)) return std::nullopt;
  const std::filesystem::path path = folder / "recipe.json";
  NSDictionary *recipe = readManifest(path);
  OriginalRecipe r;
  r.folder = folder;
  if (![recipe[@"format"] isEqual:@"h3-orig12-recipe-v1"])
    throw std::invalid_argument(path.string() + ": not of format h3-orig12-recipe-v1");
  NSArray *steps = recipe[@"original_steps"];
  if (![steps isKindOfClass:[NSArray class]] || steps.count == 0)
    throw std::invalid_argument(path.string() + ": original_steps names no step");
  for (id step : steps) {
    const std::optional<int64_t> s = integer(step);
    if (!s || *s < 0) throw std::invalid_argument(path.string() + ": original_steps holds a value that is not a step");
    r.originalSteps.insert(static_cast<int32_t>(*s));
  }
  if (NSString *adapter = recipe[@"adapter_source"]; [adapter isKindOfClass:[NSString class]])
    r.adapterSource = std::filesystem::path(adapter.UTF8String);
  if (NSString *encoder = recipe[@"text_encoder"]; [encoder isKindOfClass:[NSString class]])
    r.textEncoder = std::string(encoder.UTF8String);
  return r;
}

OriginalStream::OriginalStream(metal::MetalBackend &backend, const OriginalRecipe &recipe, int32_t forwards,
                               int32_t qkvParts)
    : checkpoint_(recipe.folder), readers_(splash::model::kSsdReaders) {
  if (qkvParts != 3 && qkvParts != 4) throw std::invalid_argument("original stream: qkv of 3 or 4 parts");
  const auto rows = [qkvParts](int t) { return t == Qkv ? int64_t(qkvParts) * C : kRows[t]; };
  tensors_.resize(size_t(H3_DIT_BLOCKS) * kTensors);
  pieces_.resize(H3_DIT_BLOCKS);
  for (int b = 0; b < H3_DIT_BLOCKS; ++b)
    for (int t = 0; t < kTensors; ++t) {
      const std::string name = "blocks." + std::to_string(b) + ".orig." + kNames[t];
      PlanesTensor &p = tensors_[size_t(b) * kTensors + t];
      p.weights = uint64_t(rows(t)) * uint64_t(kColumns[t]);
      p.l = &tensor(checkpoint_, name + ".l", "U8", {int64_t(p.weights)});
      p.c = &tensor(checkpoint_, name + ".c", "U8", {int64_t(p.weights / 2)});
      uint8_t exponents[15];
      read(tensor(checkpoint_, name + ".e", "U8", {15}), exponents);
      p.table = bf16planes::tableOf(exponents);
      const SourceTensor &index = tensor(checkpoint_, name + ".pi", "U32");
      const SourceTensor &exponent = tensor(checkpoint_, name + ".pe", "U8");
      if (index.shape.size() != 1 || exponent.shape != index.shape || index.shape[0] < 1)
        throw std::invalid_argument(name + ": patch tensors of different or empty shapes");
      p.patchIndex.resize(index.shape[0]);
      p.patchExponent.resize(index.shape[0]);
      read(index, p.patchIndex.data());
      read(exponent, p.patchExponent.data());
      p.patches = p.patchIndex.size() - 1;
      if (p.patchIndex.back() != 0xFFFFFFFFu) throw std::invalid_argument(name + ": patch index without its sentinel");
      for (uint64_t at = 0; at < p.weights; at += kPieceWeights)
        pieces_[b].push_back({&p, t, at, std::min(kPieceWeights, p.weights - at)});
    }
  slots_.resize(kSlots);
  for (Slot &slot : slots_)
    for (int t = 0; t < kTensors; ++t)
      slot.tensor[t] = allocate(backend, uint64_t(rows(t)) * uint64_t(kColumns[t]) * 2, "original stream slot");
  end_ = int64_t(H3_DIT_BLOCKS) * forwards;
  for (size_t i = 0; i < slots_.size() && int64_t(i) < end_; ++i) fill(slots_[i], int64_t(i));
}

OriginalStream::~OriginalStream() {
  for (Slot &slot : slots_)
    if (slot.read) readers_.stop(*slot.read);
}

// Position n: block n % 50 into the slot. Each reader task reads a piece's two planes into its own staging bytes and
// decodes them into the slot (the decode reads and writes only the piece's own bytes).
void OriginalStream::fill(Slot &slot, int64_t n) {
  const std::vector<Piece> &pieces = pieces_[static_cast<size_t>(n % H3_DIT_BLOCKS)];
  slot.fill = n;
  slot.read = readers_.start(
      pieces.size(),
      [&pieces, &slot](size_t i) {
        const Piece &p = pieces[i];
        thread_local std::vector<uint8_t> staging;
        staging.resize(p.count + p.count / 2);
        p.tensor->l->read(p.first, std::span<uint8_t>(staging.data(), p.count));
        p.tensor->c->read(p.first / 2, std::span<uint8_t>(staging.data() + p.count, p.count / 2));
        auto *out = static_cast<uint16_t *>(slot.tensor[p.slotTensor].contents()) + p.first;
        // decode() reads the planes at `first` from their start and writes out[0, count): the staging bytes hold the
        // piece only, so their bases are given as the tensor's start (staging - first, never read below it)
        const uint8_t *l = staging.data(), *c = staging.data() + p.count;
        bf16planes::decode(l - p.first, c - p.first / 2, p.tensor->table, p.first, p.count, out);
        bf16planes::patch(p.tensor->patchIndex.data(), p.tensor->patchExponent.data(), p.tensor->patches, p.first,
                          p.count, out);
      },
      readers_.readers());
  for (const Piece &p : pieces) readBytes_ += p.count + p.count / 2;
}

OriginalStream::Slot &OriginalStream::next() {
  if (sequence_ >= end_) throw std::logic_error("original stream: more blocks asked for than its forwards hold");
  return slots_[static_cast<size_t>(sequence_++ % static_cast<int64_t>(slots_.size()))];
}

void OriginalStream::waitRead(Slot &slot) {
  const auto t0 = AwakeClock::now();
  readers_.finish(*slot.read);
  if (std::exception_ptr failure = slot.read->failure()) std::rethrow_exception(failure);
  waitMs_ += millisecondsSince(t0);
}

void OriginalStream::release(Slot &slot) {
  const int64_t n = slot.fill + static_cast<int64_t>(slots_.size());
  if (n < end_) fill(slot, n);
}

size_t OriginalStream::slotBytes() const {
  size_t total = 0;
  for (const Slot &slot : slots_)
    for (int t = 0; t < kTensors; ++t) total += slot.tensor[t].sizeBytes();
  return total;
}

} // namespace splash::video::model
