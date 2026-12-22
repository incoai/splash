// Finish the plain projection in FP32 before rounding its output. Each
// simdgroup covers one tile of one segment. Segments without an update
// still take the same epilogue. The last tile may be partial in either
// dimension. Only t is padded to whole tiles of rows.
#pragma clang fp reassociate(off)
#include "metal/abi/Lora.h"
#include "metal/abi/MoE.h"
#include "metal/kernels/common/dense_epilogue.h"
#include "metal/kernels/common/gguf_staged_tile.h"

constant constexpr ushort kLoraTileRows = 32;
template <GgufEpilogue Ep, class Out>
kernel void lora_tile(device const float *sums [[buffer(0)]], device const bfloat *t [[buffer(1)]],
                      device const bfloat *b0 [[buffer(2)]], device const bfloat *b1 [[buffer(3)]],
                      device const bfloat *b2 [[buffer(4)]], device const bfloat *aux [[buffer(5)]],
                      device Out *y [[buffer(6)]], constant LoraTileParams &p [[buffer(7)]],
                      uint2 tile [[threadgroup_position_in_grid]]) {
  // The threadgroup's segment s, its tile within it and the segment's first column.
  uint s = 0, local = tile.x, column = p.column;
  for (; s < 2; ++s) {
    const uint tiles = (p.cols[s] + GGUF_STAGED_COLUMNS - 1) / GGUF_STAGED_COLUMNS;
    if (local < tiles) break;
    local -= tiles;
    column += p.cols[s];
  }
  const uint origin = local * GGUF_STAGED_COLUMNS, row0 = tile.y * kLoraTileRows;
  constexpr ushort Cols = GGUF_STAGED_COLUMNS, KS = GGUF_STAGED_STEP;
  using Matrix = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
  constexpr auto descriptor = matmul2d_descriptor(kLoraTileRows, Cols, KS, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  auto acc = operation.template get_destination_cooperative_tensor<Matrix, Matrix, float>();
  gguf_zero(acc);
  if (p.lora.flags & (1u << s)) {
    const uint rank = p.lora.rank;
    Matrix a(const_cast<device bfloat *>(t) + ulong(row0) * p.lora.t_stride + p.lora.t_offset[s],
             dextents<int, 2>{int(rank), kLoraTileRows}, array<int, 2>{1, int(p.lora.t_stride)});
    Matrix b(const_cast<device bfloat *>(s == 0 ? b0 : s == 1 ? b1 : b2),
             dextents<int, 2>{int(rank), int(p.cols[s])}, array<int, 2>{1, int(rank)});
    for (uint step = 0; step < rank; step += KS) {
      auto x = a.template slice<KS, kLoraTileRows>(step, 0);
      auto w = b.template slice<KS, Cols>(step, origin);
      operation.run(x, w, acc);
    }
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    const uint row = row0 + index[1];
    if (row >= p.rows || origin + index[0] >= p.cols[s]) continue;
    const ulong at = ulong(row) * p.row_stride + column + origin + index[0];
    y[at] = gguf_epilogue<Ep, Out>(sums[at] + float(acc[i]), aux, at);
  }
}
template <class Out>
using LoraTileKernel = void(device const float *, device const bfloat *, device const bfloat *, device const bfloat *,
                            device const bfloat *, device const bfloat *, device Out *, constant LoraTileParams &,
                            uint2);
// lora_tile_<epilogue>: of a plain projection into bf16 (a) or fp32 (a_f32, the vocabulary head's logits), of a
// residual projection (r) and of an up projection of the gate's SiLU (g).
template [[host_name("lora_tile_a")]] kernel LoraTileKernel<bfloat> lora_tile<EpNone, bfloat>;
template [[host_name("lora_tile_a_f32")]] kernel LoraTileKernel<float> lora_tile<EpNone, float>;
template [[host_name("lora_tile_r")]] kernel LoraTileKernel<bfloat> lora_tile<EpResidual, bfloat>;
template [[host_name("lora_tile_g")]] kernel LoraTileKernel<bfloat> lora_tile<EpUpWithGate, bfloat>;

// The single shared expert occupies the last route of each input row.
// Its grouped position follows the resident experts and varies by batch.
// MoE shapes guarantee a multiple of 256 hidden values.
kernel void lora_shared_output(device const uint4 *rows [[buffer(0)]], device const uint *route_rows [[buffer(1)]],
                               device uint4 *grouped [[buffer(2)]], constant MoeCombineParams &p [[buffer(3)]],
                               uint2 pos [[thread_position_in_grid]]) {
  const uint dst = route_rows[(pos.y + 1) * p.routes_per_row - 1];
  if (dst == ~0u) return;
  const uint stride = p.hidden_size / 8;
  grouped[ulong(dst) * stride + pos.x] = rows[ulong(pos.y) * stride + pos.x];
}

// Add the embedding's low-rank row to the base gather. GGUF transposes A
// for token lookup, storing adjacent rank values for each token.
template <class Out>
kernel void lora_embedding(device const uint *tokens [[buffer(0)]], device const float *a [[buffer(1)]],
                            device const float *b [[buffer(2)]], device Out *output [[buffer(3)]],
                            constant LoraEmbeddingParams &p [[buffer(4)]], uint index [[thread_position_in_grid]]) {
  const uint row = index / p.hidden, channel = index % p.hidden;
  if (row >= p.rows || tokens[row] >= p.vocabulary) return;
  const ulong ai = ulong(tokens[row]) * p.rank, bi = ulong(channel) * p.rank;
  float delta = 0;
  for (uint r = 0; r < p.rank; ++r) delta = fma(a[ai + r], b[bi + r], delta);
  output[index] = Out(float(output[index]) + p.scale * delta);
}
template [[host_name("lora_embedding")]] kernel void lora_embedding<bfloat>(
    device const uint *, device const float *, device const float *, device bfloat *, constant LoraEmbeddingParams &, uint);
template [[host_name("lora_embedding_f32")]] kernel void lora_embedding<float>(
    device const uint *, device const float *, device const float *, device float *, constant LoraEmbeddingParams &, uint);

// One threadgroup per live grouped route. All expert passes have produced
// the grouped intermediate and output, irrespective of the expert's slot.
kernel void lora_expert_down(device const bfloat *input [[buffer(0)]],
                             device const MoeTileDescriptor *tiles [[buffer(1)]],
                             device const MoeTileCount *count [[buffer(2)]],
                             device const float *a [[buffer(3)]], device const float *b [[buffer(4)]],
                             device const float *scales [[buffer(5)]], device bfloat *output [[buffer(6)]],
                             constant LoraExpertParams &p [[buffer(7)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                             uint localThread [[thread_index_in_threadgroup]]) {
  if (group.y >= count->tiles) return;
  const MoeTileDescriptor tile = tiles[group.y];
  if (group.x >= tile.rows || tile.expert >= p.experts) return;
  const uint row = tile.first_row + group.x, expert = tile.expert;
  const ulong ai = ulong(expert) * p.rank * p.inputs, bi = ulong(expert) * p.outputs * p.rank;
  threadgroup float reduced[256];
  for (uint r = simd; r < p.rank; r += 8) {
    float sum = 0;
    for (uint k = lane; k < p.inputs; k += 32)
      sum = fma(float(input[ulong(row) * p.inputs + k]), a[ai + ulong(r) * p.inputs + k], sum);
    sum = simd_sum(sum);
    if (!lane) reduced[r] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = p.scale * scales[2 * p.experts + expert];
  for (uint channel = localThread; channel < p.outputs; channel += 256) {
    float delta = 0;
    for (uint r = 0; r < p.rank; ++r) delta = fma(b[bi + ulong(channel) * p.rank + r], reduced[r], delta);
    const ulong index = ulong(row) * p.outputs + channel;
    output[index] = bfloat(float(output[index]) + delta * scale);
  }
}
