#include "metal/kernels/common/gdn_decode.h"

// A lane's state after the first `rows` rows of the path it accepted of its
// step (`retained_rows`, the row mask its acceptance wrote, metal/abi/
// VerifyTree.h), the one its next step folds when the lane retained exactly
// those, of one value head of one layer: those rows of the step's tape
// (`tape`, every layer's, of the cell the step wrote) folded into the state
// before them (that cell's state, `state`), and the convolution rows they
// leave, as the next step's prologue carries them, in `fold`, a cached
// state's cell: the rows at the lane cell's offsets, the recurrent state as
// the codes ops::StateCodec makes of it as the lane's cell would store it
// (the codec's arithmetic, common/state_codec.h, on the values the fold's
// lanes hold, gdn_first_column), or as the lane's cell would hold it with
// Exact (--cached-states exact). Nothing when the path holds fewer rows.
// Grid {value heads, layers}.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim, class State, bool Exact = false>
inline void gdn_fold_phase(device const uchar *state, device uchar *fold,
                           device uchar *tape, device const uint *retained_rows,
                           constant GDNFoldParams &params, uint2 group,
                           uint lane, uint simd_group,
                           threadgroup GdnPendingShared<HeadDim, SPLASH_TARGET_VERIFY_ROWS> &pending) {
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueHeads * HeadDim;
  constexpr uint Steps = 4, Columns = HeadDim / Steps;
  const uint path = retained_rows[0];
  // rows == 0 folds the whole accepted path (SoloSpec's dynamic decode fold).
  const uint rows = params.rows ? params.rows : uint(popcount(path));
  if (!rows || uint(popcount(path)) < rows)
    return;
  const uint value_head = group.x, layer = group.y;
  const GdnTape step = gdn_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(
      tape, ulong(layer) * gdn_tape_layer_bytes(ConvDim, KvWidth, ValueHeads));
  for (uint token = simd_group; token < rows; token += kDecodeSimdgroups)
    gdn_load_pending<KeyHeads, ValueHeads, HeadDim, SPLASH_TARGET_VERIFY_ROWS>(
        step, pending, token, splash_path_row(path, token), value_head, lane);
  // The head's v channels, and its key head's q and k channels from the first
  // of the key head's value heads.
  if (simd_group < SPLASH_GDN_CONVOLUTION_TAPS - 1) {
    const GdnConvHistory history = gdn_conv_history(
        reinterpret_cast<device const bfloat *>(state + ulong(layer) * params.conv_layer_bytes), step.inputs,
        ConvDim, ConvDim, rows, path);
    device bfloat *carried =
        reinterpret_cast<device bfloat *>(fold + ulong(layer) * params.conv_layer_bytes) +
        simd_group * ConvDim;
    const uint q_channel = value_head / HeadsPerKey * HeadDim + lane;
    const uint v_channel = 2 * KeyWidth + value_head * HeadDim + lane;
    for (uint g = 0; g < HeadDim / 32; ++g) {
      carried[v_channel + 32 * g] = history.at(simd_group, v_channel + 32 * g);
      if (value_head % HeadsPerKey == 0) {
        carried[q_channel + 32 * g] = history.at(simd_group, q_channel + 32 * g);
        carried[KeyWidth + q_channel + 32 * g] =
            history.at(simd_group, KeyWidth + q_channel + 32 * g);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const State *state_in = reinterpret_cast<device const State *>(
      state + params.convolution_state_bytes + ulong(layer) * params.recurrent_layer_bytes);
  device char *codes = reinterpret_cast<device char *>(fold + params.convolution_state_bytes +
                                                       ulong(layer) * params.codes_layer_bytes);
  device bfloat *scales =
      reinterpret_cast<device bfloat *>(codes + state_codec_scales_offset(ValueHeads * HeadDim, HeadDim));
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const uint column = gdn_first_column<Steps>(at);
  for (uint batch = simd_group; batch < HeadDim / 2; batch += kDecodeSimdgroups) {
    const uint value_dim = 2 * batch + at.fm / 4;
    const ulong cell = (ulong(value_head) * HeadDim + value_dim) * HeadDim + column;
    float2 values[Steps];
    for (uint i = 0; i < Steps; ++i)
      values[i] = float2(*reinterpret_cast<device const vec<State, 2> *>(state_in + cell + Columns * i));
    gdn_fold_rows(values, pending, rows, value_dim, at);
    for (uint i = 0; i < Steps; ++i)
      if (Exact)
        *reinterpret_cast<device vec<State, 2> *>(reinterpret_cast<device State *>(codes) + cell + Columns * i) =
            vec<State, 2>(values[i]);
      else
        state_code_pair<State>(values[i], codes + cell + Columns * i,
                               scales + (cell + Columns * i) / SPLASH_STATE_CODEC_BLOCK, column == 0);
  }
}

// Each entry of kDecodeSimdgroups simdgroups (gdn_sg16.metal: of sixteen).
#define GDN_DECODE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) \
  GDN_DECODE_STATES(GDN_DECODE_KERNEL, Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, kDecodeSimdgroups, W)
#define GDN_DECODE_TABLE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Layout, W) \
  GDN_DECODE_STATES(GDN_DECODE_TABLE_KERNEL, Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                    kDecodeSimdgroups, Layout, W)
GDN_DECODE_SHAPES(GDN_DECODE_ENTRY, GDN_DECODE_TABLE_ENTRY)

// The fold of a step's rows alone (GDN::addFold), over an fp32 state and, as
// Name_bf16_state, a bf16 one, for each head layout (SPLASH_GDN_HEAD_LAYOUTS):
// it reads no packed rows, so shapes of one layout share it. The
// verify_gdn_fold_exact... kernels fold into a cached state in the running
// format (--cached-states exact).
#define GDN_FOLD_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, State, Exact) \
  kernel void Name(device const uchar *state [[buffer(0)]], device uchar *fold [[buffer(1)]], \
      device uchar *tape [[buffer(2)]], device const uint *retained_rows [[buffer(3)]], \
      constant GDNFoldParams &params [[buffer(4)]], GDN_DECODE_THREADS) { \
    threadgroup GdnPendingShared<HeadDim, SPLASH_TARGET_VERIFY_ROWS> pending; \
    gdn_fold_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, State, Exact>( \
        state, fold, tape, retained_rows, params, group, lane, simd_group, pending); \
  }
#define GDN_FOLD_ENTRY(Name, KeyHeads, ValueHeads, Exact) \
  GDN_FOLD_KERNEL(Name, KeyHeads, ValueHeads, 128, (2 * KeyHeads + ValueHeads) * 128, float, Exact) \
  GDN_FOLD_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, 128, (2 * KeyHeads + ValueHeads) * 128, bfloat, Exact)
#define GDN_FOLD_LAYOUT(Suffix, KeyHeads, ValueHeads) \
  GDN_FOLD_ENTRY(verify_gdn_fold##Suffix, KeyHeads, ValueHeads, false)
#define GDN_FOLD_EXACT_LAYOUT(Suffix, KeyHeads, ValueHeads) \
  GDN_FOLD_ENTRY(verify_gdn_fold_exact##Suffix, KeyHeads, ValueHeads, true)

SPLASH_GDN_HEAD_LAYOUTS(GDN_FOLD_LAYOUT)
SPLASH_GDN_HEAD_LAYOUTS(GDN_FOLD_EXACT_LAYOUT)
#undef GDN_FOLD_EXACT_LAYOUT
#undef GDN_FOLD_LAYOUT
#undef GDN_FOLD_ENTRY
#undef GDN_FOLD_KERNEL
#undef GDN_DECODE_ENTRY
#undef GDN_DECODE_TABLE_ENTRY
#undef GDN_DECODE_SHAPES
#undef GDN_DECODE_STATES
#undef GDN_DECODE_KERNEL
#undef GDN_DECODE_TABLE_KERNEL
#undef GDN_DECODE_BODY
#undef GDN_DECODE_THREADS
#undef GDN_DECODE_BUFFERS
