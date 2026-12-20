#include "video/stages/DenoisingStage.hpp"

#include "metal/abi/video/Layout.h"
#include "video/ops/Linear.hpp"
#include "video/ops/QkFix.hpp"

namespace splash::video {
namespace {

constexpr int32_t D = H3_DIT_HIDDEN, F = H3_DIT_FFN, C = H3_DIT_INNER;

using model::Tensor;
using ops::AdaRow;

} // namespace

ops::VsaBuffers Dit::vsaBuffers() const {
  ops::VsaBuffers v;
  v.pooledQ = plan_.view(Tensor::PooledQ);
  v.pooledK = plan_.view(Tensor::PooledK);
  v.pooledV = plan_.view(Tensor::PooledV);
  v.pooledKHalf = plan_.view(Tensor::PooledKHalf);
  v.pooledVHalf = plan_.view(Tensor::PooledVHalf);
  v.outC = plan_.view(Tensor::OutC);
  v.selected = plan_.view(Tensor::Selected);
  v.scores = plan_.view(Tensor::VsaScores);
  v.lse = plan_.view(Tensor::VsaLse);
  return v;
}

// A FastH3 block, its rows in tile order: norm1 -> QKV + compression gate -> VSA (tile means, routing, fine stage) ->
// O + gate (.) compressed output -> out; the MLP as VDN-H3's blocks. QKFIX blocks take q / k / v from the fp16 GEMM
// and the gate rows from the int8 GEMM, read before the fp16 x takes the LinearIn slab. Gate-free models
// may route a subset of video tiles without running the trained compression branch.
void Dit::encodeVsaBlock(int step, int block, const BlockBinding &bind, Encoder &e) const {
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
  ops::QkvTargets qkv = qkvTargets();
  qkv.rawRows = 0;  // no linear branch: no raw q / k (their slab holds the gate)
  const ops::QkFixTargets qkfixQkv{qkv, plan_.view(Tensor::QkFixQueryExact), plan_.view(Tensor::QkFixKeyExact)};
  const ops::VsaBuffers v = vsaBuffers();
  const model::AdapterBlock *ab = adapterBlock(block);
  const ops::LoraBinding none;
  const device::Profile &pr = *profile_;

  // The stream reads gate rows only for trained VSA. A gate-free QKFIX block takes all QKV from
  // its fp16 GEMM, so the gate and int8 QKV rows are absent even when routing is enabled.
  const bool hasGate = t.hasCompressionGate();
  const bool useDense = t.shouldRunDense(step, block, qkfix);
  if (hasGate || !qkfix) {
    ops::normQuantize(e, x, M, w.norm1, ada, AdaRow::Shift1, AdaRow::Scale1, tags, signsHidden, linearIn);
    ops::qkvGate(e, pr, linearIn, M, bind.qkvg, w.qkvgScale, w.qNorm, w.kNorm, rope, qkv, hasGate ? gate : BufferView(),
                 qkfix ? ops::QkvRows::GateOnly : (hasGate ? ops::QkvRows::All : ops::QkvRows::QkvOnly),
                 ab && !qkfix ? lora(ab->qkv) : none);
  }
  if (qkfix) {
    ops::qkfixNormalize(e, x, M, w.norm1, ada, tags, plan_.view(Tensor::QkFixInput));
    ops::qkfixQkv(e, pr, plan_.view(Tensor::QkFixInput), M, bind.qkfixWeight, bind.qkfixSplit, w.qNorm, w.kNorm, rope,
                  qkfixQkv, ab ? lora(ab->qkv, &ab->qkvPlain) : none);
  } else {
    ops::quantize(e, attention);
  }
  if (!useDense) {
    ops::vsaPool(e, t, attention, qkfixQkv.qExact, qkfixQkv.kExact, qkfix ? bind.qkfixSplit : BufferView(), v);
    ops::vsaRoute(e, t, attention, v, hasGate);
  }
  ops::vsaAttention(e, pr, t, attention, qkfix ? qkfixQkv.qExact : BufferView(),
                    qkfix ? qkfixQkv.kExact : BufferView(), v, attentionOut, useDense);
  if (!useDense && !qkfix && t.hasSolResidual()) ops::vsaResidualMerge(e, pr, t, attention, v, attentionOut);
  const BufferView hidden = plan_.view(Tensor::Hidden);
  ops::vsaQuantize(e, t, attentionOut, gate, v, M, layout_.paddedRows(), signsFfn, outProjIn);
  ops::gatedResidual(e, pr, outProjIn, M, C, bind.out, w.outScale, x, tags, ada, AdaRow::Gate1,
                     ab ? lora(ab->out) : none);

  // ---- MLP half: norm2 -> fc1 + SwiGLU -> fc2
  ops::normQuantize(e, x, M, w.norm2, ada, AdaRow::Shift2, AdaRow::Scale2, tags, signsHidden, linearIn);
  ops::fc1SwiGlu(e, pr, linearIn, M, bind.fc1, w.fc1Scale, hidden, ab ? lora(ab->fc1) : none);
  ops::hiddenQuantize(e, hidden, M, signsFfn, linearIn);
  ops::gatedResidual(e, pr, linearIn, M, F, bind.fc2, w.fc2Scale, x, tags, ada, AdaRow::Gate2,
                     ab ? lora(ab->fc2) : none);
}

// A FastH3 block on the original bf16 weights: norm1 -> bf16 q / k / v GEMM with the QKFIX epilogue (split dims of
// the QKFIX blocks; none elsewhere, with zero QS / KS) -> the QKFIX attention -> out on the bf16 attention output ->
// norm2 -> fc1 + SwiGLU -> fc2 on the bf16 h. The LoRA reads the unrotated A (Adapter::loadPlain). Slab use as the
// QKFIX block's: the bf16 x in QkFixInput (LinearIn, dead once the GEMM read it), O in AttentionOutQkFix (LinearIn), h
// in Hidden (QkHidden, whose fp16 Q / K the attention has read by then).
// Dense (pika-6): no gate rows, coarse stage or selection; out reads O alone, as dit_producer_vsa's mode 2. Sparse
// (fasth3-8): the GEMM's fourth part, the compression gate, to Gate as qkvGate writes it; the coarse stage on the fp16
// Q / K / V as encodeVsaBlock's (with the exact split term of the QKFIX blocks only); the fine stage; then O +
// out_c[tile] (.) gate in bf16 (dit16_producer_vsa, in place in O) is out's input.
void Dit::encode16Block(int block, const model::OriginalStream::Slot &slot, Encoder &e) const {
  if (!vsa_) throw std::logic_error("steps on the original weights run FastH3 blocks only");
  const model::DitBlockWeights &w = weights_->block(block);
  const bool qkfix = weights_->qkfixBlocks().count(block) != 0;
  const ops::VsaTable &t = *vsa_;
  const int32_t M = layout_.rows();
  const BufferView x = plan_.view(Tensor::Residual), tags = plan_.view(Tensor::Tags);
  const BufferView rope = plan_.view(Tensor::Rope);
  const size_t adaBlockBytes = size_t(layout_.adaModalities()) * H3_ADA_ROWS * D * 2;
  const BufferView ada = plan_.view(Tensor::AdaBlocks) + size_t(block) * adaBlockBytes;
  const BufferView x16 = plan_.view(Tensor::QkFixInput), attentionOut = plan_.view(Tensor::AttentionOutQkFix);
  const BufferView hidden = plan_.view(Tensor::Hidden);
  const ops::AttentionBuffers attention = attentionBuffers();
  ops::QkvTargets qkv = qkvTargets();
  qkv.rawRows = 0;
  const ops::QkFixTargets targets = qkfix ? ops::QkFixTargets{qkv, plan_.view(Tensor::QkFixQueryExact),
                                                              plan_.view(Tensor::QkFixKeyExact)}
                                          : ops::QkFixTargets{qkv, zeroQs_, zeroKs_};
  const BufferView split = qkfix ? weights_->qkfix(block).splitDims : BufferView(noSplit_);
  const ops::VsaBuffers v = vsaBuffers();
  const model::AdapterBlock *ab = adapterBlock(block);
  const ops::LoraBinding none;
  const device::Profile &pr = *profile_;

  ops::norm16(e, x, M, w.norm1, ada, AdaRow::Shift1, AdaRow::Scale1, tags, x16);
  const bool dense = t.spec().dense;
  const BufferView gate = dense ? BufferView() : plan_.view(Tensor::Gate);
  ops::qkv16(e, pr, x16, M, slot.tensor[model::OriginalStream::Qkv], dense ? 3 : 4, split, w.qNorm, w.kNorm, rope,
             targets, gate, dense ? 0 : C, ab ? lora(ab->qkv, &ab->qkvPlainAll) : none);
  if (!dense) {
    ops::vsaPool(e, t, attention, targets.qExact, targets.kExact, qkfix ? split : BufferView(), v);
    ops::vsaRoute(e, t, attention, v);
  }
  // Original-weight steps keep the model's native path. A dense block has no selection buffer contents.
  ops::vsaAttention(e, pr, t, attention, targets.qExact, targets.kExact, v, attentionOut, dense);
  if (!dense) ops::vsaCombine16(e, t, attentionOut, gate, v, M, layout_.paddedRows(), attentionOut);
  ops::gatedResidual16(e, pr, attentionOut, M, C, slot.tensor[model::OriginalStream::Out], x, tags, ada,
                       AdaRow::Gate1, ab ? lora(ab->out, &ab->outPlain) : none);
  ops::norm16(e, x, M, w.norm2, ada, AdaRow::Shift2, AdaRow::Scale2, tags, x16);
  ops::fc1SwiGlu16(e, pr, x16, M, slot.tensor[model::OriginalStream::Fc1], hidden,
                   ab ? lora(ab->fc1, &ab->fc1Plain) : none);
  ops::gatedResidual16(e, pr, hidden, M, F, slot.tensor[model::OriginalStream::Fc2], x, tags, ada, AdaRow::Gate2,
                       ab ? lora(ab->fc2, &ab->fc2Plain) : none);
}

} // namespace splash::video
