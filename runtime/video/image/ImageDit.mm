#include "video/image/ImageDit.hpp"

#include "AwakeClock.hpp"
#include "StderrLine.hpp"
#include "metal/abi/video/VsaABI.h"
#include "video/model/Hadamard.hpp"
#include "video/ops/DitIo.hpp"
#include "video/ops/Linear.hpp"
#include "video/ops/QkFix.hpp"
#include "video/ops/WindowAttention.hpp"

#include <cstring>
#include <format>
#include <stdexcept>

namespace splash::video::image {
namespace {

constexpr int32_t D = H3_DIT_HIDDEN, F = H3_DIT_FFN, C = H3_DIT_INNER;
// The image's own instances loop over K in blocks of BK and tile N exactly (metal/abi/video/ImageDitABI.h).
static_assert(F % H3_IMAGE_FC2_BK == 0 && D % H3_IMAGE_FC2_TN == 0, "fc2's K blocks or N tiles do not divide it");
static_assert(D % H3_IMAGE_FC1_BK == 0 && F % H3_IMAGE_FC1_TN == 0, "fc1's K blocks or N tiles do not divide it");

using model::Tensor;
using ops::AdaRow;

// The packed rows [text | target video] of a clip without audio, as the Dit's layoutOf lays out FastH3's rows (a tile
// of zeros after them).
ops::SequenceLayout sequenceOf(const ops::VideoGeometry &g, int32_t textRows) {
  ops::SequenceLayout lay;
  lay.text = textRows;
  lay.cond = 0;
  lay.condAudio = 0;
  lay.audio = 0;
  lay.frames = g.latentFrames;
  lay.tokensPerFrame = g.tokensPerFrame;
  lay.gridH = g.gridH;
  lay.gridW = g.gridW;
  lay.tailPad = H3_VSA_TILE;
  return lay;
}

std::unique_ptr<ops::VsaTable> uploadedVsaTable(metal::MetalBackend &backend, const ops::SequenceLayout &layout,
                                                const ops::VsaSpec &spec) {
  auto table = std::make_unique<ops::VsaTable>(layout, spec);
  table->upload(backend);
  return table;
}

std::unique_ptr<model::WeightStream> startedStream(metal::MetalBackend &backend, const model::DitWeights *weights,
                                                   const ops::VsaSpec &spec) {
  if (weights->streamed().empty()) return nullptr;
  // no adapter: fc1's rows in their converted order, which the image's fc1 kernels read
  return std::make_unique<model::WeightStream>(backend, weights->streamed(), weights->qkfixBlocks(), spec.dense, 0);
}

} // namespace

ImageDit::ImageDit(metal::MetalBackend &backend, const ImageGeometry &geometry, const ImageDitInputs &inputs,
                   std::unique_ptr<model::DitWeights> weights, const ImageHeads &heads, const ImageProfile &profile,
                   const device::Profile &shared)
    : ImageDit(backend, geometry.asVideoGeometry(), kImageVsaSpec, inputs, std::move(weights), heads, profile,
               shared) {}

ImageDit::ImageDit(metal::MetalBackend &backend, const ops::VideoGeometry &clip, const ops::VsaSpec &spec,
                   const ImageDitInputs &inputs, std::unique_ptr<model::DitWeights> weights, const ImageHeads &heads,
                   const ImageProfile &profile, const device::Profile &shared)
    : backend_(backend), layout_(sequenceOf(clip, inputs.textRows)), weights_(std::move(weights)),
      vsa_(uploadedVsaTable(backend, layout_, spec)), stream_(startedStream(backend, weights_.get(), spec)),
      plan_(backend, layout_, 0, vsa_.get()), heads_(&heads), profile_(&profile),
      dit_(ditProfile(profile, shared)), fc2_(fc2Profile(profile, shared)),
      fc1_(fc1Profile(profile, shared, layout_.rows())) {
  if (!weights_->fastH3()) throw std::invalid_argument("image DiT: the weights are not of FastH3's block layout");
  const int32_t M = layout_.rows();
  // the blocks see tile order; the final layer reads the packed slots
  vsa_->permute(inputs.slots, static_cast<uint8_t *>(plan_.view(Tensor::Tags).contents()), 1);
  vsa_->permute(inputs.rope, static_cast<uint16_t *>(plan_.view(Tensor::Rope).contents()), H3_DIT_ROPE);
  std::memcpy(plan_.view(Tensor::TagsPacked).contents(), inputs.slots, M);
  std::memcpy(plan_.view(Tensor::Text).contents(), inputs.text, size_t(layout_.text) * H3_DIT_HIDDEN * 2);
  const std::vector<int8_t> signsHidden = model::hadamardSigns(H3_DIT_HIDDEN);
  const std::vector<int8_t> signsFfn = model::hadamardSigns(H3_DIT_FFN);
  std::memcpy(plan_.view(Tensor::SignsHidden).contents(), signsHidden.data(), signsHidden.size());
  std::memcpy(plan_.view(Tensor::SignsFfn).contents(), signsFfn.data(), signsFfn.size());
  const double weightsMb = (weights_->residentBytes() + (stream_ ? stream_->slotBytes() : 0)) / 1048576.0;
  splash::logLine(std::format("H3 image DiT M={} L={} C={} F={} Spad={} tiles={} video_tiles={} tile={}x{}x{} qkfix={} "
                              "heads={} profile={} stream_slots={} weights_MB={:.0f} heads_MB={:.1f} "
                              "activations_MB={:.0f} device_MB={:.0f}",
                              M, layout_.text, layout_.cond, layout_.frames, layout_.paddedRows(), vsa_->tiles(),
                              vsa_->videoTiles(), spec.tileT, spec.tileH, spec.tileW, weights_->qkfixBlocks().size(),
                              heads_->count(), profile_->name, stream_ ? stream_->slots() : 0, weightsMb,
                              heads_->bytes() / 1048576.0, plan_.totalBytes() / 1048576.0, deviceMb(backend_)));
}

size_t ImageDit::activationBytes(const ImageGeometry &geometry, int32_t textRows) {
  const ops::SequenceLayout lay = sequenceOf(geometry.asVideoGeometry(), textRows);
  const ops::VsaTable table(lay, kImageVsaSpec);
  return model::MemoryPlan::bytesFor(lay, 0, &table);
}

ops::VsaBuffers ImageDit::vsaBuffers() const {
  ops::VsaBuffers v;
  v.pooledQ = plan_.view(Tensor::PooledQ);
  v.pooledK = plan_.view(Tensor::PooledK);
  v.pooledV = plan_.view(Tensor::PooledV);
  v.outC = plan_.view(Tensor::OutC);
  v.selected = plan_.view(Tensor::Selected);
  v.scores = plan_.view(Tensor::VsaScores);
  return v;
}

ops::AttentionBuffers ImageDit::attentionBuffers() const {
  ops::AttentionBuffers a;
  a.qHalf = plan_.view(Tensor::QueryHalf);
  a.kHalf = plan_.view(Tensor::KeyHalf);
  a.v = plan_.view(Tensor::Value);
  a.qInt8 = plan_.view(Tensor::QueryInt8);
  a.kInt8 = plan_.view(Tensor::KeyInt8);
  a.qScale = plan_.view(Tensor::QueryScale);
  a.kScale = plan_.view(Tensor::KeyScale);
  a.keyMean = plan_.view(Tensor::KeyMean);
  a.keyMeanPartial = plan_.view(Tensor::KeyMeanPartial);
  a.partials = plan_.view(Tensor::WindowPartials);
  a.partialStats = plan_.view(Tensor::WindowStats);
  a.rows = layout_.rows();
  a.paddedRows = layout_.paddedRows();
  return a;
}

// No linear branch: no raw q / k rows (rawRows 0 turns their stores off).
ops::QkvTargets ImageDit::qkvTargets() const {
  ops::QkvTargets t;
  t.q = plan_.view(Tensor::QueryHalf);
  t.k = plan_.view(Tensor::KeyHalf);
  t.v = plan_.view(Tensor::Value);
  t.rawQ = plan_.view(Tensor::RawQ);
  t.rawK = plan_.view(Tensor::RawK);
  t.paddedRows = layout_.paddedRows();
  t.rawRows = 0;
  t.text = 0;
  t.innerRow0 = 0;
  t.innerRowEnd = 0;
  return t;
}

ImageDit::BlockBinding ImageDit::residentBinding(int block) const {
  const model::DitBlockWeights &w = weights_->block(block);
  BlockBinding binding{&w, w.qkvg, w.out, w.fc1, w.fc2, {}, {}};
  if (weights_->qkfixBlocks().count(block)) {
    binding.qkfixWeight = weights_->qkfix(block).wqkv;
    binding.qkfixSplit = weights_->qkfix(block).splitDims;
  }
  return binding;
}

// The Dit's FastH3 block with dense attention (VsaSpec::dense), its kernels in the same order: norm1 -> QKV without
// gate rows (QKFIX blocks: the fp16 GEMM alone) -> int8 Q / K -> every 64-row chunk over all rows -> out; the MLP.
// Kernel order and the MemoryPlan aliases depend on each other as the Dit's do.
void ImageDit::encodeBlock(int block, const BlockBinding &bind, Encoder &e) const {
  const model::DitBlockWeights &w = *bind.w;
  const bool qkfix = weights_->qkfixBlocks().count(block) != 0;
  const ops::VsaTable &t = *vsa_;
  const int32_t M = layout_.rows();
  const BufferView x = plan_.view(Tensor::Residual), tags = plan_.view(Tensor::Tags);
  const BufferView rope = plan_.view(Tensor::Rope);
  const size_t adaBlockBytes = size_t(layout_.adaModalities()) * H3_ADA_ROWS * D * 2;
  const BufferView ada = plan_.view(Tensor::AdaBlocks) + size_t(block) * adaBlockBytes;
  const BufferView signsHidden = plan_.view(Tensor::SignsHidden), signsFfn = plan_.view(Tensor::SignsFfn);
  const BufferView gate = plan_.view(Tensor::Gate);
  const ops::ProducerOut linearIn{plan_.view(Tensor::LinearIn), plan_.view(Tensor::RowScale)};
  const ops::ProducerOut outProjIn{plan_.view(qkfix ? Tensor::OutProjInQkFix : Tensor::OutProjIn),
                                   plan_.view(Tensor::RowScale)};
  const BufferView attentionOut = plan_.view(qkfix ? Tensor::AttentionOutQkFix : Tensor::AttentionOut);
  const ops::AttentionBuffers attention = attentionBuffers();
  const ops::QkvTargets qkv = qkvTargets();
  const ops::QkFixTargets qkfixQkv{qkv, plan_.view(Tensor::QkFixQueryExact), plan_.view(Tensor::QkFixKeyExact)};
  const ops::VsaBuffers v = vsaBuffers();

  // ---- attention half: a QKFIX block reads no int8 x (its q / k / v come from the fp16 GEMM, no gate rows). The
  // weight stream reads only the qkv + gates rows qkvGate binds here (QkvOnly), by two facts: not a QKFIX block's int8
  // q / k / v rows, not the gate rows when the spec is dense (kImageVsaSpec is). A kernel that reads other rows of that
  // slot needs WeightStream's constructor changed with it.
  if (!qkfix) {
    ops::normQuantize(e, x, M, w.norm1, ada, AdaRow::Shift1, AdaRow::Scale1, tags, signsHidden, linearIn);
    ops::qkvGate(e, dit_, linearIn, M, bind.qkvg, w.qkvgScale, w.qNorm, w.kNorm, rope, qkv, BufferView(),
                 ops::QkvRows::QkvOnly);
    ops::quantize(e, attention);
  } else {
    ops::qkfixNormalize(e, x, M, w.norm1, ada, tags, plan_.view(Tensor::QkFixInput));
    ops::qkfixQkv(e, dit_, plan_.view(Tensor::QkFixInput), M, bind.qkfixWeight, bind.qkfixSplit, w.qNorm, w.kNorm,
                  rope, qkfixQkv);
  }
  ops::vsaAttention(e, dit_, t, attention, qkfix ? qkfixQkv.qExact : BufferView(),
                    qkfix ? qkfixQkv.kExact : BufferView(), v, attentionOut);
  const BufferView hidden = plan_.view(Tensor::Hidden);
  ops::vsaQuantize(e, t, attentionOut, gate, v, M, layout_.paddedRows(), signsFfn, outProjIn);
  ops::gatedResidual(e, dit_, outProjIn, M, C, bind.out, w.outScale, x, tags, ada, AdaRow::Gate1);

  // ---- MLP half: norm2 -> fc1 + SwiGLU -> fc2
  ops::normQuantize(e, x, M, w.norm2, ada, AdaRow::Shift2, AdaRow::Scale2, tags, signsHidden, linearIn);
  ops::fc1SwiGlu(e, fc1_, linearIn, M, bind.fc1, w.fc1Scale, hidden);
  ops::hiddenQuantize(e, hidden, M, signsFfn, linearIn);
  ops::gatedResidual(e, fc2_, linearIn, M, F, bind.fc2, w.fc2Scale, x, tags, ada, AdaRow::Gate2);
}

void ImageDit::forward(int32_t step, const uint16_t *adaBlocks, const uint16_t *adaFinal, const float *in,
                       float *velocity, ForwardStats &stats) {
  const auto t0 = splash::AwakeClock::now();
  const BufferView headWeight = heads_->weight(step), headBias = heads_->bias(step);
  stats = ForwardStats{};
  const size_t targetBytes = size_t(targetRows()) * H3_DIT_VIDEO_CHANNELS * 4;
  std::memcpy(plan_.view(Tensor::AdaBlocks).contents(), adaBlocks,
              size_t(H3_DIT_BLOCKS) * layout_.adaModalities() * H3_ADA_ROWS * D * 2);
  std::memcpy(plan_.view(Tensor::AdaFinal).contents(), adaFinal, size_t(layout_.finalSlots()) * 2 * D * 2);
  // the target (VideoIn shares its slab with raw q, so it is copied every forward)
  std::memcpy(plan_.view(Tensor::VideoIn).contents(), in, targetBytes);
  // the embedding and the final layer in packed order (a residual view and slots of their own), the blocks in tile
  // order
  const ops::IoBuffers io{plan_.view(Tensor::ResidualPacked), plan_.view(Tensor::TagsPacked),
                          plan_.view(Tensor::Text),           plan_.view(Tensor::AdaFinal),
                          plan_.view(Tensor::VideoIn),        plan_.view(Tensor::AudioIn),
                          plan_.view(Tensor::VideoOut),       plan_.view(Tensor::AudioOut)};
  const model::DitIoWeights &w = weights_->io();
  {
    Encoder e(backend_);
    ops::embed(e, layout_, w.videoProj, w.videoProjBias, w.audioProj, w.audioProjBias, io);
    ops::vsaPermute(e, io.residual, plan_.view(Tensor::Residual), vsa_->orderBuffer(), layout_.rows());
    (void)video::run(backend_, e);
  }

  if (stream_) stream_->resetStats();
  const auto blocksStart = splash::AwakeClock::now();
  metal::CommandTicket running;
  bool pending = false;
  model::WeightStream::Slot *runningSlot = nullptr, *runningQkFix = nullptr;
  for (int block = 0; block < blocks_; ++block) {
    BlockBinding binding = residentBinding(block);
    model::WeightStream::Slot *slot = nullptr, *qkfixSlot = nullptr;
    if (stream_) {
      slot = &stream_->next(&qkfixSlot);
      binding.qkvg = slot->tensor[model::WeightStream::Qkvg];
      binding.out = slot->tensor[model::WeightStream::Out];
      binding.fc1 = slot->tensor[model::WeightStream::Fc1];
      binding.fc2 = slot->tensor[model::WeightStream::Fc2];
      if (qkfixSlot) binding.qkfixWeight = qkfixSlot->tensor[0];
    }
    Encoder e(backend_);
    encodeBlock(block, binding, e);
    if (pending) {
      stats.blocksGpuMs += video::wait(running) * 1e3;
      if (runningSlot) stream_->release(*runningSlot, runningQkFix);
    }
    if (slot) stream_->waitRead(*slot, qkfixSlot);  // the readers have filled the block's slots
    running = video::submit(backend_, e);
    pending = true;
    runningSlot = slot;
    runningQkFix = qkfixSlot;
  }
  if (pending) stats.blocksGpuMs += video::wait(running) * 1e3;
  if (pending && runningSlot) stream_->release(*runningSlot, runningQkFix);
  stats.blocksSpanMs = splash::millisecondsSince(blocksStart);

  {
    Encoder e(backend_);
    ops::vsaPermute(e, plan_.view(Tensor::Residual), io.residual, vsa_->inverseBuffer(), layout_.rows());
    ops::finalLayer(e, layout_, w.finalNorm, headWeight, headBias, w.audioOut, w.audioOutBias, io);
    (void)video::run(backend_, e);
  }
  std::memcpy(velocity, plan_.view(Tensor::VideoOut).contents(), targetBytes);
  if (stream_) stats.stream = stream_->stats();
  stats.deviceMb = deviceMb(backend_);
  stats.wallMs = splash::millisecondsSince(t0);
}

} // namespace splash::video::image
