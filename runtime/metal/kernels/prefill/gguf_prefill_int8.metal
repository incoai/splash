// Int8-activation prefill GEMMs for the formats the tile decodes (QUANT_PREFILL_INT8_FORMATS): MLX affine 4-, 5- and
// 8-bit weights in groups of 64 (af4g64, af5g64, af8g64) and Q8_0 (ops::LinearTile::GgufPrefillInt8). Each 64-input
// group g of a chunk row is quantized to int8 codes qa with its own scale sa_g, and with w = s * q + z per affine
// weight group:
//
//   y[m][n] = sum_g ( (sa_g[m] s_g[n]) sum_{k in g} qa[m][k] q[n][k]  +  z_g[n] (sa_g[m] sum_{k in g} qa[m][k]) )
//
// where 8-bit codes q, unsigned, enter the int8 matmul as q - 128 with z + 128 s in z's place;
// and with w = d * q per Q8_0 32-group h of g (its codes int8 already):
//
//   y[m][n] = sum_g sa_g[m] sum_{h < 2} d_{g,h}[n] sum_{k in h} qa[m][k] q[n][k]
//
// The weights' codes feed int8 16x32x16 matmul2d fragments straight from the planes; each group's int32 sums (each
// Q8_0 32-group's) fold into fp32 once. The weights are exact; only the activations round, per row and group.
//
// The fragment schedule and the activations' slot order are adapted from oMLX's oQ A8 kernel (Apache-2.0 notice in
// THIRD_PARTY_NOTICES): in fragment step t (0-3) of a group, lane column x (coord.x / 4) supplies inputs
// 16x + 4t .. 16x + 4t + 3, 32-group x >> 1, chunk 2 (x & 1) + (t >> 1) of the planes (each weight column's 16 codes
// of the lane are one uint2 of its 4-bit plane), nibbles (word >> 4 (t & 1)) & 0x0f0f0f0f: chunk slots {0, 4, 1, 5}
// or {2, 6, 3, 7} (metal/abi/QuantFormat.h). The codes hold each 32-group in that order (gguf_int8_rows_position).
// Q8_0's tile reads the same codes in another schedule, so that a fused projection of both quantizes its rows once:
// steps 2h and 2h + 1 take 32-group h alone, lane column x the inputs at 32h + 8x + 4 (t & 1) .. +3, chunk x of the
// 32-group's plane record (one uint2 of its bytes, chunk slots {0, 4, 1, 5} from it in the even step, {2, 6, 3, 7} in
// the odd one). af8g64 keeps its codes in Q8_0's planes and takes Q8_0's schedule, its group's four steps summed before
// its fold.
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/int8_activations.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;

// grid (groups / GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS, rows): simdgroup s of threadgroup (b, row) writes group
// b * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + s of the row (Int8Rows).
kernel void gguf_prefill_int8_quantize(device const bfloat *input [[buffer(0)]], device char *codes [[buffer(1)]],
                                       device float2 *scales [[buffer(2)]],
                                       constant GgufPrefillInt8QuantizeParams &p [[buffer(3)]],
                                       uint2 tid [[threadgroup_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint g = tid.x * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + simd_group, row = tid.y;
  if (g >= p.input_size / GGUF_PREFILL_INT8_GROUP || row >= p.rows) return;
  device const bfloat *x = input + ulong(row) * p.input_size + g * GGUF_PREFILL_INT8_GROUP + 2 * lane;
  Int8Rows::write(codes, scales, p.input_size, p.storage_rows, g, row, lane, x[0], x[1]);
}

// The (column tile, row tile) of tile index `at` of grid.x column tiles by grid.y row tiles:
// GGUF_PREFILL_INT8_WALK row tiles take each column tile in turn before the next column tile, the last block of row
// tiles its remainder.
inline uint2 prefill_int8_walk(uint at, uint2 grid) {
  constexpr uint S = GGUF_PREFILL_INT8_WALK;
  const uint block = at / (S * grid.x), height = min(S, grid.y - block * S), i = at - block * S * grid.x;
  return uint2(i / height, block * S + i % height);
}

// grid (GGUF_PREFILL_INT8_WALK, its tiles / GGUF_PREFILL_INT8_WALK rounded up), GGUF_PREFILL_INT8_THREADS threads:
// threadgroup (x, y) takes tile index y GGUF_PREFILL_INT8_WALK + x of the column tiles by the chunk's row tiles of
// GGUF_PREFILL_INT8_ROWS (prefill_int8_walk), and those past the tiles none. A run of 16 threadgroups along x is so one
// column tile's row tiles of a block, whatever the column count; a grid of (column tiles, row tiles) would keep them
// together only where the column tiles are a multiple of 16. Every kernel takes up to three segments of its format
// (GgufPrefillInt8Params), as the plain bf16 prefill kernel does (kernels/common/gguf_segments.h), so the segments of a
// fused projection that share a format run as one dispatch; a single tensor is one segment. The tiles take the segments
// in turn, each segment's tiles on a walk of their own: one walk over all of their column tiles would come back to a
// column tile's weights for the next block only after every segment's. Bindings: the codes, the segments' planes
// (GGUF_SEGMENTS), output, aux (the residual or the gate, the output for the plain epilogue, which reads none), the
// scales, then GgufPrefillInt8Params. The plain kernel's _f32 instance writes the fp32 sums of a projection whose LoRA
// update a kernel after it adds (ops::Linear::add, lora_tile).
#define GGUF_PREFILL_INT8_KERNEL(F, f, ep, Ep, Out)                                                                    \
  kernel void gguf_prefill_int8_##f##_##ep(                                                                            \
      device const char *codes [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],                        \
      device const bfloat *aux [[buffer(11)]], device const float2 *scales [[buffer(12)]],                             \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint2 tid [[threadgroup_position_in_grid]],               \
      ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) {               \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                           \
    const uint rows = (p.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS,                                  \
               tiles[3] = {p.cols[0] / GGUF_TILE_COLUMNS * rows, p.cols[1] / GGUF_TILE_COLUMNS * rows,                 \
                           p.cols[2] / GGUF_TILE_COLUMNS * rows},                                                      \
               at = tid.y * GGUF_PREFILL_INT8_WALK + tid.x;                                                            \
    if (at >= tiles[0] + tiles[1] + tiles[2]) return;                                                                  \
    GGUF_SEGMENT_OF(at, tiles, 1u);                                                                                    \
    prefill_int8_tile<F, Ep>(codes, scales, w0, w1, meta, output, aux,                                                 \
                             {p.input_size, p.rows, params.storage_rows, p.out_stride, p.offset[s],                    \
                              params.plane_input_size},                                                                \
                             prefill_int8_walk(local, uint2(p.cols[s] / GGUF_TILE_COLUMNS, rows)), lane, simd_group);  \
  }
#define GGUF_PREFILL_INT8_FORMAT(F, f)                                                                                 \
  GGUF_PREFILL_INT8_KERNEL(F, f, a, EpNone, bfloat) GGUF_PREFILL_INT8_KERNEL(F, f, a_f32, EpNone, float)               \
  GGUF_PREFILL_INT8_KERNEL(F, f, r, EpResidual, bfloat) GGUF_PREFILL_INT8_KERNEL(F, f, g, EpUpWithGate, bfloat)
QUANT_PREFILL_INT8_FORMATS(GGUF_PREFILL_INT8_FORMAT)
#undef GGUF_PREFILL_INT8_FORMAT
#undef GGUF_PREFILL_INT8_KERNEL
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
