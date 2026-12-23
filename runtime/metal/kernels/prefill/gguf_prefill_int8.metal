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
#include "metal/kernels/common/glimmer_int8.h"
#include "metal/kernels/common/glimmer_lossy.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/int8_activations.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;

// grid (pairs of groups / GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS, rows / GGUF_PREFILL_INT8_QUANTIZE_ROWS): simdgroup s of
// threadgroup (b, r) writes pair b * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + s of each of its rows in turn (Int8Rows).
kernel void gguf_prefill_int8_quantize(device const bfloat *input [[buffer(0)]], device char *codes [[buffer(1)]],
                                       device float2 *scales [[buffer(2)]],
                                       constant GgufPrefillInt8QuantizeParams &p [[buffer(3)]],
                                       uint2 tid [[threadgroup_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = GGUF_PREFILL_INT8_QUANTIZE_ROWS;
  const uint span = tid.x * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + simd_group, groups = p.input_size / GGUF_PREFILL_INT8_GROUP;
  if (2 * span >= groups) return;
  const uint g = 2 * span + lane / 16;
  for (uint row = tid.y * Rows, end = min(row + Rows, p.rows); row < end; ++row) {
    const ulong group = ulong(row) * p.input_size + g * GGUF_PREFILL_INT8_GROUP;
    device const bfloat *x = input + group;
    Int8Rows::write([x](uint i) { return x[i]; }, g < groups, reinterpret_cast<device uint *>(codes + group),
                    reinterpret_cast<device uint2 *>(scales) + ulong(g) * p.storage_rows + row, lane);
  }
}

// The (column, row) of index `at` of a grid of threadgroups, grid.x by grid.y: runs of `down` of them take each column
// in turn before the next column, the last block of rows its remainder.
inline uint2 prefill_int8_walk(uint at, uint2 grid, uint down) {
  const uint block = at / (down * grid.x), height = min(down, grid.y - block * down), i = at - block * down * grid.x;
  return uint2(i / height, block * down + i % height);
}

// grid (GGUF_PREFILL_INT8_GRID, its threadgroups / GGUF_PREFILL_INT8_GRID rounded up), threads a simdgroup a tile: a
// threadgroup of params.stack row tiles holds that many tiles down one column of 32, and one of a single row tile
// GGUF_PREFILL_INT8_SIMDGROUPS tiles across it (ops::int8PrefillStack; the stack divides the chunk's row tiles, so none
// of its simdgroups idles). Threadgroup (x, y) takes index y GGUF_PREFILL_INT8_GRID + x of the chunk's, and those past
// them none: down a column of threadgroups params.walk row tiles at a time (prefill_int8_walk). Every kernel
// takes up to three segments of its format (GgufPrefillInt8Params), as the plain bf16 prefill kernel does
// (kernels/common/gguf_segments.h), so the segments of a fused projection that share a format run as one dispatch; a
// single tensor is one segment. The threadgroups take the segments in turn, each segment's on a walk of their own: one
// walk over all of their columns would come back to a column's weights for the next block only after every segment's.
// Bindings: the codes, the segments' planes (GGUF_SEGMENTS), output, aux (the residual or the gate, the output for the
// plain epilogue, which reads none), the scales, then GgufPrefillInt8Params. The plain kernel's _f32 instance writes
// the fp32 sums of a projection whose LoRA update a kernel after it adds (ops::Linear::add, lora_tile). Q4_K's
// simdgroups each stage their coefficients in GGUF_PREFILL_INT8_STAGE_WORDS of threadgroup memory (int8_group_sums).
// A kernel's walk: the stock tile's, or one of Muse Glimmer 1.5's (below).
enum GlimmerWalk { Standard, VectorAffine, PackedQ80 };
#define GGUF_PREFILL_INT8_KERNEL(F, f, ep, Ep, Out, Walk)                                                              \
  kernel void gguf_prefill_int8_##f##_##ep(                                                                            \
      device const char *codes [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],                        \
      device const bfloat *aux [[buffer(11)]], device const float2 *scales [[buffer(12)]],                             \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint2 tid [[threadgroup_position_in_grid]],               \
      ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) {               \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                           \
    const uint stack = params.stack, across = stack == 1 ? GGUF_PREFILL_INT8_SIMDGROUPS : 1,                           \
               width = GGUF_TILE_COLUMNS / GGUF_PREFILL_INT8_SIMDGROUPS * across,                                      \
               rows = (p.rows + GGUF_PREFILL_INT8_ROWS * stack - 1) / (GGUF_PREFILL_INT8_ROWS * stack),                \
               groups[3] = {p.cols[0] / width * rows, p.cols[1] / width * rows, p.cols[2] / width * rows},             \
               at = tid.y * GGUF_PREFILL_INT8_GRID + tid.x;                                                            \
    if (at >= groups[0] + groups[1] + groups[2]) return;                                                               \
    GGUF_SEGMENT_OF(at, groups, 1u);                                                                                   \
    const uint2 group = prefill_int8_walk(local, uint2(p.cols[s] / width, rows), params.walk / stack);                 \
    const PrefillInt8Shape shape{p.input_size, p.rows, params.storage_rows, p.out_stride, p.offset[s],                 \
                                 params.plane_input_size};                                                             \
    const uint2 tile(group.x * across + simd_group % across, group.y * stack + simd_group / across);                   \
    if constexpr (Walk == VectorAffine) {                                                                              \
      prefill_int8_tile<F, true, Ep, true>(codes, scales, w0, w1, meta, output, aux, shape, tile, lane);               \
    } else if constexpr (F == GGUF_FMT_Q4K_UNIFORM) {                                                                  \
      prefill_int8_tile<F, true, Ep, true>(codes, scales, w0, w1, meta, output, aux, shape, tile, lane);               \
    } else if constexpr (prefill_int8_uniform_q4k(F) || Walk != Standard) {                                            \
      threadgroup uint stage[GGUF_PREFILL_INT8_MOST_SIMDGROUPS * GGUF_PREFILL_INT8_STAGE_WORDS];                       \
      threadgroup uint *own = stage + simd_group * GGUF_PREFILL_INT8_STAGE_WORDS;                                      \
      if constexpr (Walk == PackedQ80)                                                                                 \
        glimmer_q80_tile<Ep>(codes, scales, w0, meta, output, aux, shape, tile, lane, own);                            \
      else                                                                                                             \
        prefill_int8_tile<F, false, Ep>(codes, scales, w0, w1, meta, output, aux, shape, tile, lane, own);             \
    } else {                                                                                                           \
      prefill_int8_tile<F, prefill_int8_early(F), Ep>(codes, scales, w0, w1, meta, output, aux, shape, tile, lane);    \
    }                                                                                                                  \
  }
#define GGUF_PREFILL_WALK(F, f, Walk)                                                                                  \
  GGUF_PREFILL_INT8_KERNEL(F, f, a, EpNone, bfloat, Walk) GGUF_PREFILL_INT8_KERNEL(F, f, a_f32, EpNone, float, Walk)   \
  GGUF_PREFILL_INT8_KERNEL(F, f, r, EpResidual, bfloat, Walk)                                                          \
  GGUF_PREFILL_INT8_KERNEL(F, f, g, EpUpWithGate, bfloat, Walk)
#define GGUF_PREFILL_INT8_FORMAT(F, f) GGUF_PREFILL_WALK(F, f, Standard)
QUANT_PREFILL_INT8_FORMATS(GGUF_PREFILL_INT8_FORMAT)
// Only for verified uniform superblocks, of 16-byte headers or compacted to one fp32 pair (q4ku). Q4_K in general
// cannot use the affine g64 schedule.
GGUF_PREFILL_INT8_FORMAT(GGUF_FMT_Q4K, q4k)
GGUF_PREFILL_INT8_FORMAT(GGUF_FMT_Q4K_UNIFORM, q4ku)
// Muse Glimmer 1.5's own walks (Projection::enableGlimmerFormats): Q8_0 on packed codes (glimmer_int8.h), and af4g64
// on vector loads of the stock codes.
GGUF_PREFILL_WALK(GGUF_FMT_Q80, q80_packed, PackedQ80)
GGUF_PREFILL_WALK(GGUF_FMT_AF4G64, af4g64_vector, VectorAffine)
#undef GGUF_PREFILL_WALK
// Muse Glimmer 1.5's K-quant walk (glimmer_int8.h): one row tile a threadgroup (GGUF_PREFILL_INT8_SIMDGROUPS
// simdgroups across its column tile, stack 1), each format's table filled first. Each segment runs its own inlined
// copy of the walk on its planes as kernel arguments: through planes selected at run time the walk took up to 15%
// more (Q3_K).
template <class D, GgufEpilogue Ep, class Out>
inline void glimmer_kq_walk(device const char *codes, device const float2 *scales, device const uchar *w0,
                            device const uchar *w1, device const uchar *meta, device Out *output,
                            device const bfloat *aux, PrefillInt8Shape shape, uint2 tile, ushort lane,
                            threadgroup uint *own, threadgroup const uint *table) {
  if constexpr (is_same_v<D, GlimmerQ2K>)
    glimmer_q2k_tile<Ep>(codes, scales,
                         (device const uint *)scales + ulong(shape.storage_rows / 32) * (shape.input_size / 64) * 64,
                         w0, meta, output, aux, shape, tile, lane, own);
  else if constexpr (GlimmerChain<D>::value)
    glimmer_q3k_tile<Ep>(codes, scales, w0, w1, meta, output, aux, shape, tile, lane, own);
  else
    glimmer_kq_tile<D, Ep>(codes, scales, w0, w1, meta, output, aux, shape, tile, lane, own, table);
}
#define GLIMMER_KQ_KERNEL(f, D, ep, Ep, Out)                                                                           \
  kernel void gguf_prefill_int8_##f##_glimmer_##ep(                                                                    \
      device const char *codes [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],                        \
      device const bfloat *aux [[buffer(11)]], device const float2 *scales [[buffer(12)]],                             \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint2 tid [[threadgroup_position_in_grid]],               \
      ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]],                 \
      ushort place [[thread_index_in_threadgroup]]) {                                                                 \
    threadgroup uint table[D::Table ? D::Table : 1];                                                                   \
    if constexpr (D::Table) glimmer_kq_table<D>(table, place, GGUF_PREFILL_INT8_THREADS);                             \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                           \
    const uint width = GGUF_TILE_COLUMNS, rows = (p.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS,       \
               groups[3] = {p.cols[0] / width * rows, p.cols[1] / width * rows, p.cols[2] / width * rows},             \
               at = tid.y * GGUF_PREFILL_INT8_GRID + tid.x;                                                            \
    if (at >= groups[0] + groups[1] + groups[2]) return;                                                               \
    GGUF_SEGMENT_INDEX(at, groups, 1u);                                                                                \
    const uint2 group = prefill_int8_walk(local, uint2(p.cols[s] / width, rows), params.walk);                         \
    const PrefillInt8Shape shape{p.input_size, p.rows, params.storage_rows, p.out_stride, p.offset[s],                 \
                                 params.plane_input_size};                                                             \
    const uint2 tile(group.x * GGUF_PREFILL_INT8_SIMDGROUPS + simd_group, group.y);                                    \
    threadgroup uint stage[GGUF_PREFILL_INT8_SIMDGROUPS * GLIMMER_KQ_STAGE_WORDS(D)];                                  \
    threadgroup uint *own = stage + simd_group * GLIMMER_KQ_STAGE_WORDS(D);                                            \
    if (s == 0)                                                                                                        \
      glimmer_kq_walk<D, Ep>(codes, scales, w0a, w1a, ma, output, aux, shape, tile, lane, own, table);                \
    else if (s == 1)                                                                                                   \
      glimmer_kq_walk<D, Ep>(codes, scales, w0b, w1b, mb, output, aux, shape, tile, lane, own, table);                \
    else                                                                                                               \
      glimmer_kq_walk<D, Ep>(codes, scales, w0c, w1c, mc, output, aux, shape, tile, lane, own, table);                \
  }
#define GLIMMER_KQ_FORMAT(f, D)                                                                                        \
  GLIMMER_KQ_KERNEL(f, D, a, EpNone, bfloat) GLIMMER_KQ_KERNEL(f, D, a_f32, EpNone, float)                             \
  GLIMMER_KQ_KERNEL(f, D, r, EpResidual, bfloat) GLIMMER_KQ_KERNEL(f, D, g, EpUpWithGate, bfloat)
GLIMMER_KQ_FORMAT(q4k, GlimmerQ4K)
GLIMMER_KQ_FORMAT(iq3s, GlimmerIQ3S)
GLIMMER_KQ_FORMAT(iq3xxs, GlimmerIQ3XXS)
GLIMMER_KQ_FORMAT(q40, GlimmerQ40)
GLIMMER_KQ_FORMAT(q41, GlimmerQ41)
GLIMMER_KQ_FORMAT(q50, GlimmerQ50)
GLIMMER_KQ_FORMAT(iq2xxs, GlimmerIQ2XXS)
GLIMMER_KQ_FORMAT(q3k, GlimmerQ3K)
GLIMMER_KQ_FORMAT(q2k, GlimmerQ2K)
#undef GLIMMER_KQ_FORMAT
#undef GLIMMER_KQ_KERNEL

// Muse Glimmer 1.5's lossy formats (glimmer_lossy.h, GlimmerLossy): the decode pass of a dispatch's segments of one
// format into the scratch (buffer 0), a thread a (column, 64-input group) on grid (columns, K / 64), and the tile on
// it, its segments' codes at their columns' place in the scratch (bound at w0a).
#define GLIMMER_LOSSY_DECODE(F, f)                                                                                     \
  kernel void gguf_prefill_int8_lossy_decode_##f(device uchar *scratch [[buffer(0)]], GGUF_SEGMENTS,                   \
                                                 constant GgufPrefillInt8Params &params [[buffer(10)]],                \
                                                 uint2 tid [[thread_position_in_grid]]) {                              \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                           \
    const uint columns = p.cols[0] + p.cols[1] + p.cols[2], k = p.input_size;                                          \
    if (tid.x >= columns || tid.y >= k / 64) return;                                                                   \
    GGUF_SEGMENT_OF(tid.x, p.cols, 1u);                                                                                \
    glimmer_lossy_decode<F>(w0, w1, meta, scratch, (device float *)(scratch + ulong(columns) * k), local, tid.x,      \
                            tid.y, k, params.plane_input_size);                                                       \
  }
GLIMMER_LOSSY_DECODE(FmtQ6K, q6k)
GLIMMER_LOSSY_DECODE(FmtNVFP4, nvfp4)
GLIMMER_LOSSY_DECODE(FmtIQ2XS, iq2xs)
GLIMMER_LOSSY_DECODE(FmtIQ2S, iq2s)
GLIMMER_LOSSY_DECODE(FmtIQ1M, iq1m)
GLIMMER_LOSSY_DECODE(FmtQ5K, q5k)
GLIMMER_LOSSY_DECODE(FmtQ51, q51)
GLIMMER_LOSSY_DECODE(FmtIQ4NL, iq4nl)
GLIMMER_LOSSY_DECODE(FmtIQ4XS, iq4xs)
GLIMMER_LOSSY_DECODE(FmtMXFP4, mxfp4)
GLIMMER_LOSSY_DECODE(FmtIQ1S, iq1s)
#undef GLIMMER_LOSSY_DECODE
#define GLIMMER_LOSSY_KERNEL(ep, Ep, Out)                                                                              \
  kernel void gguf_prefill_int8_lossy_glimmer_##ep(                                                                    \
      device const char *codes [[buffer(0)]], device const uchar *w0a [[buffer(1)]],                                   \
      device Out *output [[buffer(10)]],                                                                               \
      device const bfloat *aux [[buffer(11)]], device const float2 *scales [[buffer(12)]],                             \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint2 tid [[threadgroup_position_in_grid]],               \
      ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) {               \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                           \
    const uint stack = params.stack, across = stack == 1 ? GGUF_PREFILL_INT8_SIMDGROUPS : 1,                           \
               width = GGUF_TILE_COLUMNS / GGUF_PREFILL_INT8_SIMDGROUPS * across,                                      \
               rows = (p.rows + GGUF_PREFILL_INT8_ROWS * stack - 1) / (GGUF_PREFILL_INT8_ROWS * stack),                \
               groups[3] = {p.cols[0] / width * rows, p.cols[1] / width * rows, p.cols[2] / width * rows},             \
               at = tid.y * GGUF_PREFILL_INT8_GRID + tid.x;                                                            \
    if (at >= groups[0] + groups[1] + groups[2]) return;                                                               \
    GGUF_SEGMENT_INDEX(at, groups, 1u);                                                                                \
    const uint2 group = prefill_int8_walk(local, uint2(p.cols[s] / width, rows), params.walk / stack);                 \
    const PrefillInt8Shape shape{p.input_size, p.rows, params.storage_rows, p.out_stride, p.offset[s], p.input_size};  \
    const uint2 tile(group.x * across + simd_group % across, group.y * stack + simd_group / across);                   \
    const uint columns = p.cols[0] + p.cols[1] + p.cols[2],                                                            \
               first = s == 0 ? 0 : s == 1 ? p.cols[0] : p.cols[0] + p.cols[1];                                        \
    device const float *f = (device const float *)(w0a + ulong(columns) * p.input_size);                              \
    threadgroup uint stage[GGUF_PREFILL_INT8_MOST_SIMDGROUPS * 32];                                                    \
    glimmer_lossy_tile<Ep>(codes, scales, w0a + ulong(first) * p.input_size, f + ulong(first) * (p.input_size / 64),  \
                           output, aux, shape, tile, lane, stage + simd_group * 32);                                   \
  }
GLIMMER_LOSSY_KERNEL(a, EpNone, bfloat)
GLIMMER_LOSSY_KERNEL(a_f32, EpNone, float)
GLIMMER_LOSSY_KERNEL(r, EpResidual, bfloat)
GLIMMER_LOSSY_KERNEL(g, EpUpWithGate, bfloat)
#undef GLIMMER_LOSSY_KERNEL
#undef GGUF_PREFILL_INT8_FORMAT
#undef GGUF_PREFILL_INT8_KERNEL
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
