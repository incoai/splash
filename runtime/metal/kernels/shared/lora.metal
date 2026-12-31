// Adds the LoRA update to the plain projection in FP32 before rounding; each simdgroup covers one tile of a segment.
#pragma clang fp reassociate(off)
#include "metal/abi/Lora.h"
#include "metal/abi/MoE.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/dense_epilogue.h"
#include "metal/kernels/common/lora_math.h"
#include "metal/kernels/common/lora_dora.h"
template <GgufEpilogue Ep, class Out>
kernel void lora_tile(device const float *sums [[buffer(0)]], device const bfloat *t [[buffer(1)]],
                      device const bfloat *b0 [[buffer(2)]], device const bfloat *b1 [[buffer(3)]],
                      device const bfloat *b2 [[buffer(4)]], device const bfloat *aux [[buffer(5)]],
                      device Out *y [[buffer(6)]], device const uint *indices [[buffer(7)]],
                      device const float *bias0 [[buffer(8)]], device const float *bias1 [[buffer(9)]],
                      device const float *bias2 [[buffer(10)]], device const float *ratio0 [[buffer(11)]],
                      device const float *ratio1 [[buffer(12)]], device const float *ratio2 [[buffer(13)]],
                      constant LoraTileParams &p [[buffer(14)]], uint2 tile [[threadgroup_position_in_grid]]) {
  // The threadgroup's segment s, its tile within it and the segment's first column.
  uint s = 0, local = tile.x, column = p.column;
  for (; s < 2; ++s) {
    const uint tiles = (p.cols[s] + GGUF_STAGED_COLUMNS - 1) / GGUF_STAGED_COLUMNS;
    if (local < tiles) break;
    local -= tiles;
    column += p.cols[s];
  }
  const uint origin = local * GGUF_STAGED_COLUMNS, row0 = tile.y * kLoraTileRows;
  auto acc = lora_matrix_delta(t, s == 0 ? b0 : s == 1 ? b1 : b2, row0, p.lora.t_stride,
                               p.lora.t_offset[s], p.lora.rank, p.cols[s], origin,
                               bool(p.lora.flags & (1u << s)));
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    const uint row = row0 + index[1];
    if (row >= p.rows || origin + index[0] >= p.cols[s]) continue;
    const uint physical = lora_output_row(p, indices, row);
    if (physical >= p.physical_rows) continue;
    const ulong at = ulong(physical) * p.row_stride + column + origin + index[0];
    const uint c = origin + index[0];
    float value = sums[at] + float(acc[i]);
    if (p.ratio_flags & (1u << s)) value *= (s == 0 ? ratio0 : s == 1 ? ratio1 : ratio2)[c];
    if (p.bias_flags & (1u << s)) value += (s == 0 ? bias0 : s == 1 ? bias1 : bias2)[c];
    y[at] = gguf_epilogue<Ep, Out>(value, aux, at);
  }
}
template <class Out>
using LoraTileKernel = void(device const float *, device const bfloat *, device const bfloat *, device const bfloat *,
                            device const bfloat *, device const bfloat *, device Out *, device const uint *,
                            device const float *, device const float *, device const float *, device const float *,
                            device const float *, device const float *, constant LoraTileParams &, uint2);
// lora_tile_<epilogue>: of a plain projection into bf16 (a) or fp32 (a_f32, the vocabulary head's logits), of a
// residual projection (r) and of an up projection of the gate's SiLU (g).
template [[host_name("lora_tile_a")]] kernel LoraTileKernel<bfloat> lora_tile<EpNone, bfloat>;
template [[host_name("lora_tile_a_f32")]] kernel LoraTileKernel<float> lora_tile<EpNone, float>;
template [[host_name("lora_tile_r")]] kernel LoraTileKernel<bfloat> lora_tile<EpResidual, bfloat>;
template [[host_name("lora_tile_g")]] kernel LoraTileKernel<bfloat> lora_tile<EpUpWithGate, bfloat>;

// Short decode rows do not fill a 32-row matrix tile. Eight lanes cooperate on each output column,
// so each group covers the same 32 columns as the matrix finisher without computing padding rows.
template <GgufEpilogue Ep, class Out>
kernel void lora_short(device const float *sums [[buffer(0)]], device const bfloat *t [[buffer(1)]],
                       device const bfloat *b0 [[buffer(2)]], device const bfloat *b1 [[buffer(3)]],
                       device const bfloat *b2 [[buffer(4)]], device const bfloat *aux [[buffer(5)]],
                       device Out *y [[buffer(6)]], device const uint *indices [[buffer(7)]],
                       device const float *bias0 [[buffer(8)]], device const float *bias1 [[buffer(9)]],
                       device const float *bias2 [[buffer(10)]], device const float *ratio0 [[buffer(11)]],
                       device const float *ratio1 [[buffer(12)]], device const float *ratio2 [[buffer(13)]],
                       constant LoraTileParams &p [[buffer(14)]], uint2 tile [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  uint s = 0, local = tile.x, column = p.column;
  for (; s < 2; ++s) {
    const uint tiles = (p.cols[s] + GGUF_STAGED_COLUMNS - 1) / GGUF_STAGED_COLUMNS;
    if (local < tiles) break;
    local -= tiles;
    column += p.cols[s];
  }
  const uint c = local * GGUF_STAGED_COLUMNS + tid / 8;
  const uint physical = lora_output_row(p, indices, tile.y);
  if (physical >= p.physical_rows || c >= p.cols[s]) return;
  const uint lane = tid % 8;
  float correction = 0.0f;
  if (p.lora.flags & (1u << s)) {
    device const bfloat *b = (s == 0 ? b0 : s == 1 ? b1 : b2) + ulong(c) * p.lora.rank;
    device const bfloat *row = t + ulong(tile.y) * p.lora.t_stride + p.lora.t_offset[s];
    correction = lora_short_delta(row, b, p.lora.rank, lane);
  }
  if (lane != 0) return;
  const ulong at = ulong(physical) * p.row_stride + column + c;
  float value = sums[at] + correction;
  if (p.ratio_flags & (1u << s)) value *= (s == 0 ? ratio0 : s == 1 ? ratio1 : ratio2)[c];
  if (p.bias_flags & (1u << s)) value += (s == 0 ? bias0 : s == 1 ? bias1 : bias2)[c];
  y[at] = gguf_epilogue<Ep, Out>(value, aux, at);
}
template <class Out>
using LoraShortKernel = void(device const float *, device const bfloat *, device const bfloat *, device const bfloat *,
                             device const bfloat *, device const bfloat *, device Out *, device const uint *,
                             device const float *, device const float *, device const float *, device const float *,
                             device const float *, device const float *, constant LoraTileParams &, uint2, uint);
template [[host_name("lora_short_a")]] kernel LoraShortKernel<bfloat> lora_short<EpNone, bfloat>;
template [[host_name("lora_short_a_f32")]] kernel LoraShortKernel<float> lora_short<EpNone, float>;
template [[host_name("lora_short_r")]] kernel LoraShortKernel<bfloat> lora_short<EpResidual, bfloat>;
template [[host_name("lora_short_g")]] kernel LoraShortKernel<bfloat> lora_short<EpUpWithGate, bfloat>;

// Gather one owner's lane ranges from the draft's device-laid-out step.
// Slots past the live total for this owner have no physical output row.
kernel void lora_verify_owner_rows(device const SplashLaneRows *lanes [[buffer(0)]],
                                   device uint *indices [[buffer(1)]],
                                   constant LoraLaneRowsParams &p [[buffer(2)]],
                                   uint slot [[thread_position_in_grid]]) {
  if (slot >= p.slots) return;
  uint remaining = slot;
  for (uint lane = 0; lane < p.lanes; ++lane) {
    if (!(p.lane_mask & (uint64_t{1} << lane))) continue;
    const SplashLaneRows range = lanes[lane];
    if (remaining < range.rows) {
      indices[slot] = range.first + remaining;
      return;
    }
    remaining -= range.rows;
  }
  indices[slot] = p.physical_rows;
}

// Pack only one owner's inputs. Padding has no destination in the epilogue.
kernel void lora_gather_rows(device const ushort *x [[buffer(0)]], device ushort *packed [[buffer(1)]],
                             device const uint *indices [[buffer(2)]], constant LoraGatherParams &p [[buffer(3)]],
                             uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.input_size) return;
  const uint row = at.y < p.rows ? lora_output_row(p, indices, at.y) : p.physical_rows;
  packed[ulong(at.y) * p.input_size + at.x] = row < p.physical_rows ? x[ulong(row) * p.input_size + at.x] : 0;
}

kernel void lora_scatter_f32_rows(device const float *packed [[buffer(0)]], device float *output [[buffer(1)]],
                                  device const uint *indices [[buffer(2)]], constant LoraHeadScatterParams &head [[buffer(3)]],
                                  uint2 at [[thread_position_in_grid]]) {
  constant LoraGatherParams &p = head.rows;
  if (at.x >= p.input_size || at.y >= p.rows) return;
  const uint row = lora_output_row(p, indices, at.y);
  if (row < p.physical_rows) {
    float value = at.x < head.tokens ? packed[ulong(at.y) * p.input_size + at.x] : -INFINITY;
    if (at.x < head.tokens && head.softcap != 0.0f)
      value = head.softcap * precise::tanh(value / head.softcap);
    output[ulong(row) * p.input_size + at.x] = value;
  }
}

// Replace a logical slice of the base sums before the normal epilogue.
inline float replacement_float(bfloat value) { return as_type<float>(uint(as_type<ushort>(value)) << 16); }
inline float replacement_float(float value) { return value; }
template <class Weight>
kernel void lora_replace(device const bfloat *x [[buffer(0)]], device const Weight *weight [[buffer(1)]],
                         device const float *bias [[buffer(2)]], device float *sums [[buffer(3)]],
                         device const uint *indices [[buffer(4)]], constant LoraReplacementParams &p [[buffer(5)]],
                         uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = lora_output_row(p, indices, group.y);
  if (row >= p.physical_rows || group.x >= p.outputs) return;
  float value = 0;
  for (uint k = lane; k < p.inputs; k += 32)
    value += replacement_float(x[ulong(row) * p.inputs + k]) *
             replacement_float(weight[ulong(group.x) * p.inputs + k]);
  value = simd_sum(value);
  if (!lane) sums[ulong(row) * p.row_stride + p.column + group.x] = value + (p.has_bias ? bias[group.x] : 0.0f);
}
template <class Weight>
using LoraReplacementKernel = void(device const bfloat *, device const Weight *, device const float *, device float *,
                                   device const uint *, constant LoraReplacementParams &, uint2, uint);
template [[host_name("lora_replace_bf16")]] kernel LoraReplacementKernel<bfloat> lora_replace<bfloat>;
template [[host_name("lora_replace_f32")]] kernel LoraReplacementKernel<float> lora_replace<float>;

// The single shared expert occupies the last route of each input row.
// Its grouped position follows the resident experts and varies by batch.
// MoE shapes guarantee a multiple of 256 hidden values.
kernel void lora_shared_output(device const uint4 *rows [[buffer(0)]], device const uint *route_rows [[buffer(1)]],
                               device uint4 *grouped [[buffer(2)]], device const uint *indices [[buffer(3)]],
                               constant LoraSharedOutputParams &p [[buffer(4)]],
                               uint2 pos [[thread_position_in_grid]]) {
  const uint row = lora_output_row(p, indices, pos.y);
  if (row >= p.physical_rows) return;
  const uint dst = route_rows[(row + 1) * p.routes_per_row - 1];
  const uint stride = p.hidden_size / 8;
  grouped[ulong(dst) * stride + pos.x] = rows[ulong(row) * stride + pos.x];
}
