// Finish the plain projection in FP32 before rounding its output. Each
// simdgroup covers one tile of one segment. Segments without an update
// still take the same epilogue. The last tile may be partial in either
// dimension. Only t is padded to whole tiles of rows.
#pragma clang fp reassociate(off)
#include "metal/abi/Lora.h"
#include "metal/abi/MoE.h"
#include "metal/kernels/common/dense_epilogue.h"
#include "metal/kernels/common/gguf_staged_tile.h"

template <ushort TileRows, GgufEpilogue Ep, class Out>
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
  const uint origin = local * GGUF_STAGED_COLUMNS, row0 = tile.y * TileRows;
  constexpr ushort Cols = GGUF_STAGED_COLUMNS, KS = GGUF_STAGED_STEP;
  using Matrix = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
  constexpr auto descriptor = matmul2d_descriptor(TileRows, Cols, KS, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  auto acc = operation.template get_destination_cooperative_tensor<Matrix, Matrix, float>();
  gguf_zero(acc);
  if (p.lora.flags & (1u << s)) {
    const uint rank = p.lora.rank;
    Matrix a(const_cast<device bfloat *>(t) + ulong(row0) * p.lora.t_stride + p.lora.t_offset[s],
             dextents<int, 2>{int(rank), TileRows}, array<int, 2>{1, int(p.lora.t_stride)});
    Matrix b(const_cast<device bfloat *>(s == 0 ? b0 : s == 1 ? b1 : b2),
             dextents<int, 2>{int(rank), int(p.cols[s])}, array<int, 2>{1, int(rank)});
    for (uint step = 0; step < rank; step += KS) {
      auto x = a.template slice<KS, TileRows>(step, 0);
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
// lora_tile_m<rows>_<epilogue>: of a plain projection into bf16 (a) or fp32 (a_f32, the vocabulary head's logits),
// of a residual projection (r) and of an up projection of the gate's SiLU (g).
#define LORA_TILE(R, ep, Ep, Out)                                                                                    \
  template [[host_name("lora_tile_m" #R "_" #ep)]] kernel LoraTileKernel<Out> lora_tile<R, Ep, Out>;
#define LORA_TILE_ROWS(R)                                                                                            \
  LORA_TILE(R, a, EpNone, bfloat)                                                                                    \
  LORA_TILE(R, a_f32, EpNone, float)                                                                                 \
  LORA_TILE(R, r, EpResidual, bfloat)                                                                                \
  LORA_TILE(R, g, EpUpWithGate, bfloat)
LORA_TILE_ROWS(8)
LORA_TILE_ROWS(16)
LORA_TILE_ROWS(32)
#undef LORA_TILE_ROWS
#undef LORA_TILE

// The single shared expert occupies the last route of each input row.
// Its grouped position follows the resident experts and varies by batch.
// MoE shapes guarantee a multiple of 256 hidden values.
kernel void lora_shared_output(device const uint4 *rows [[buffer(0)]], device const uint *route_rows [[buffer(1)]],
                               device uint4 *grouped [[buffer(2)]], constant MoeCombineParams &p [[buffer(3)]],
                               uint2 pos [[thread_position_in_grid]]) {
  const uint dst = route_rows[(pos.y + 1) * p.routes_per_row - 1];
  const uint stride = p.hidden_size / 8;
  grouped[ulong(dst) * stride + pos.x] = rows[ulong(pos.y) * stride + pos.x];
}
