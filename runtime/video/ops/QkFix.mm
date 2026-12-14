#include "video/ops/QkFix.hpp"

#include "video/metal/DeviceProfile.hpp"
#include "metal/abi/video/LinearABI.h"
#include "metal/abi/video/QkFixABI.h"

#include <algorithm>

namespace splash::video::ops {
namespace {
constexpr int32_t D = H3_DIT_HIDDEN, H = H3_DIT_HEADS;
}

void qkfixNormalize(Encoder &e, BufferView x, int32_t rows, BufferView normWeight, BufferView ada, BufferView tags,
                    BufferView out) {
  const QkFixProducerParams p{rows, D, H3_ADA_ROWS * D, static_cast<int32_t>(AdaRow::Shift1) * D,
                              static_cast<int32_t>(AdaRow::Scale1) * D, device::kNormEps};
  e.pipeline("dit_qkfix_producer");
  e.bind(x, 0);
  e.bind(out, 1);
  e.bind(tags, 2);
  e.bind(normWeight, 3);
  e.bind(ada, 4);
  e.bytes(p, 5);
  e.dispatch(size3(rows, 1, 1), size3(256, 1, 1));
}

namespace {

// The q / k / v GEMM of 16-bit rows (fp16 or bf16 by the kernel) and its epilogue; N: the weight's rows.
void qkvRows(Encoder &e, const device::Profile &profile, const char *kernel, int32_t TM, BufferView in, int32_t rows,
             BufferView weight, int32_t N, BufferView splitDims, BufferView qNorm, BufferView kNorm, BufferView rope,
             const QkFixTargets &out, BufferView gate, int32_t gateStride, const LoraBinding &lora) {
  e.pipeline(kernel);
  for (int32_t r0 = 0; r0 < rows; r0 += profile.maxRowsPerDispatch) {
    const int32_t m = std::min(profile.maxRowsPerDispatch, rows - r0);
    const QkFixQkvParams p{m,         N,  D,           H,
                           out.qkv.paddedRows, r0, out.qkv.rawRows > 0 ? (1 | 2) : 0, out.qkv.rawRows,
                           out.qkv.text, out.qkv.innerRow0, out.qkv.innerRowEnd, profile.qkvSwizzle,
                           device::kNormEps, gateStride};
    e.bind(in + size_t(r0) * D * 2, 0);
    e.bind(weight, 1);
    e.bind(rope + size_t(r0) * H3_DIT_ROPE * 2, 2);
    e.bind(qNorm, 3);
    e.bind(kNorm, 4);
    e.bind(out.qkv.q, 5);
    e.bind(out.qkv.k, 6);
    e.bind(out.qkv.rawQ, 7);
    e.bind(out.qkv.rawK, 8);
    e.bind(out.qExact, 9);
    e.bind(out.kExact, 10);
    e.bind(splitDims, 11);
    e.bytes(p, 12);
    e.bind(out.qkv.v, 13);
    if (lora) {
      e.bind(lora.t + uint64_t(r0) * lora.ldt * 2, 14);
      e.bind(lora.b, 15);
      e.bytes(LoraUpParams{lora.ldt, (m + 63) / 64 * 64, H3_DIT_INNER, lora.segments}, 16);
    }
    if (gate) e.bind(gate, 17);
    e.dispatch(size3(N / 128, (m + TM - 1) / TM, 1), size3(128, 1, 1));
  }
}

} // namespace

void qkfixQkv(Encoder &e, const device::Profile &profile, BufferView in, int32_t rows, BufferView weight,
              BufferView splitDims, BufferView qNorm, BufferView kNorm, BufferView rope, const QkFixTargets &out,
              const LoraBinding &lora) {
  if (lora) loraDownHalf(e, profile, in, rows, D, lora);
  qkvRows(e, profile, lora ? profile.qkfixQkvLora : profile.qkfixQkv, profile.qkFixTileRows, in, rows, weight,
          H3_DIT_QKV, splitDims, qNorm, kNorm, rope, out, {}, 0, lora);
}

void qkv16(Encoder &e, const device::Profile &profile, BufferView in, int32_t rows, BufferView weight, int32_t parts,
           BufferView splitDims, BufferView qNorm, BufferView kNorm, BufferView rope, const QkFixTargets &out,
           BufferView gate, int32_t gateStride, const LoraBinding &lora) {
  if (lora) loraDown16(e, profile, in, rows, D, lora);
  // without gate rows the kernel never writes its gate target; v stands in for the binding
  qkvRows(e, profile, lora ? profile.qkv16Lora : profile.qkv16, profile.qkv16TileRows, in, rows, weight,
          parts * H3_DIT_INNER, splitDims, qNorm, kNorm, rope, out, gate ? gate : out.qkv.v, gateStride, lora);
}

} // namespace splash::video::ops
