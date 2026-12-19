// Mamba-2 selective state-space kernels (ops/Mamba2.cpp).
// Follows NemotronHMamba2Mixer (modeling_nemotron_h.py): 4-tap causal
// depthwise conv1d + bias + SiLU over x|B|C, FP32 selective scan recurrence
// with softplus(dt + dt_bias), dA = exp(dt * A), D skip, SiLU(z) gate, and
// grouped RMSNorm (norm_before_gate = False). Tape/fold conventions follow
// Splash's GDN decode state layout (adapted from PR #771's Mamba-2 design).
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/lane_bindings.h"

namespace {

inline float mamba2_silu(float x) {
  if (x < -80.0f) return 0.0f;
  return x / (1.0f + precise::exp(-x));
}

// Numerically stable softplus matching torch.nn.functional.softplus(x, beta=1, threshold=20).
inline float mamba2_softplus(float x) {
  if (x > 20.0f) return x;
  if (x < -80.0f) return 0.0f;
  return precise::log(1.0f + precise::exp(x));
}

template <uint P, uint N>
struct Mamba2HeadShared {
  bfloat x_hist[3][P];
  bfloat bc_hist[3][2 * N];
  float x_act[P];
  float b_act[N];
  float c_act[N];
};

// One Mamba-2 head's 4-tap causal conv1d + SiLU at a single token:
// reads raw x (P values) and B, C (N values each) from `xbc_row`, updates the
// 3-row ring history in `shared`, and writes activated x, B, C to `shared`.
template <uint Groups, uint Heads, uint P, uint N>
inline void mamba2_conv_step(device const bfloat *xbc_row, device const float *conv_w, device const float *conv_b,
                             uint head, uint group_idx, uint tid, uint ring_pos,
                             threadgroup Mamba2HeadShared<P, N> &shared) {
  constexpr uint Inner = Heads * P;
  constexpr uint BOffset = Inner;
  constexpr uint COffset = Inner + Groups * N;
  const uint r0 = ring_pos;
  const uint r1 = (ring_pos + 1u) % 3u;
  const uint r2 = (ring_pos + 2u) % 3u;

  if (tid < P) {
    const uint ch = head * P + tid;
    const bfloat raw = xbc_row[ch];
    const float w0 = conv_w[ch * 4u + 0u];
    const float w1 = conv_w[ch * 4u + 1u];
    const float w2 = conv_w[ch * 4u + 2u];
    const float w3 = conv_w[ch * 4u + 3u];
    const float acc = w0 * float(shared.x_hist[r0][tid]) + w1 * float(shared.x_hist[r1][tid]) +
                      w2 * float(shared.x_hist[r2][tid]) + w3 * float(raw) + conv_b[ch];
    shared.x_hist[r0][tid] = raw;
    shared.x_act[tid] = mamba2_silu(acc);
  }
  {
    const uint ch_b = BOffset + group_idx * N + tid;
    const bfloat raw_b = xbc_row[ch_b];
    const float acc_b = conv_w[ch_b * 4u + 0u] * float(shared.bc_hist[r0][tid]) +
                        conv_w[ch_b * 4u + 1u] * float(shared.bc_hist[r1][tid]) +
                        conv_w[ch_b * 4u + 2u] * float(shared.bc_hist[r2][tid]) +
                        conv_w[ch_b * 4u + 3u] * float(raw_b) + conv_b[ch_b];
    shared.bc_hist[r0][tid] = raw_b;
    shared.b_act[tid] = mamba2_silu(acc_b);

    const uint ch_c = COffset + group_idx * N + tid;
    const bfloat raw_c = xbc_row[ch_c];
    const float acc_c = conv_w[ch_c * 4u + 0u] * float(shared.bc_hist[r0][N + tid]) +
                        conv_w[ch_c * 4u + 1u] * float(shared.bc_hist[r1][N + tid]) +
                        conv_w[ch_c * 4u + 2u] * float(shared.bc_hist[r2][N + tid]) +
                        conv_w[ch_c * 4u + 3u] * float(raw_c) + conv_b[ch_c];
    shared.bc_hist[r0][N + tid] = raw_c;
    shared.c_act[tid] = mamba2_silu(acc_c);
  }
}

// Loads a head's 3-row conv history and FP32 state [P][N] into threadgroup and
// registers. 128 threads: 4 simdgroups x 32 lanes, each simdgroup owns P/4=16
// rows and each lane owns N/32=4 columns.
template <uint Groups, uint Heads, uint P, uint N, uint ConvDim>
inline void mamba2_load_state(device const bfloat *conv_in, device const float *state_in, uint head, uint group_idx,
                              uint tid, uint sg, uint lane, threadgroup Mamba2HeadShared<P, N> &shared,
                              thread float (&s)[P / 4][N / 32]) {
  constexpr uint Inner = Heads * P;
  constexpr uint BOffset = Inner;
  constexpr uint COffset = Inner + Groups * N;
  for (uint tap = 0; tap < 3u; ++tap) {
    device const bfloat *row = conv_in + ulong(tap) * ConvDim;
    if (tid < P) shared.x_hist[tap][tid] = row[head * P + tid];
    shared.bc_hist[tap][tid] = row[BOffset + group_idx * N + tid];
    shared.bc_hist[tap][N + tid] = row[COffset + group_idx * N + tid];
  }
  device const float *head_state = state_in + ulong(head) * P * N;
  for (uint r = 0; r < P / 4u; ++r) {
    const uint p = sg * (P / 4u) + r;
    for (uint c = 0; c < N / 32u; ++c) {
      const uint n = lane * (N / 32u) + c;
      s[r][c] = head_state[p * N + n];
    }
  }
}

template <uint Groups, uint Heads, uint P, uint N, uint ConvDim>
inline void mamba2_store_state(device bfloat *conv_out, device float *state_out, uint head, uint group_idx, uint tid,
                               uint sg, uint lane, uint ring_pos, threadgroup const Mamba2HeadShared<P, N> &shared,
                               thread const float (&s)[P / 4][N / 32]) {
  constexpr uint Inner = Heads * P;
  constexpr uint HeadsPerGroup = Heads / Groups;
  constexpr uint BOffset = Inner;
  constexpr uint COffset = Inner + Groups * N;
  const bool group_leader = (head % HeadsPerGroup) == 0u;
  for (uint tap = 0; tap < 3u; ++tap) {
    const uint src = (ring_pos + tap) % 3u;
    device bfloat *row = conv_out + ulong(tap) * ConvDim;
    if (tid < P) row[head * P + tid] = shared.x_hist[src][tid];
    if (group_leader) {
      row[BOffset + group_idx * N + tid] = shared.bc_hist[src][tid];
      row[COffset + group_idx * N + tid] = shared.bc_hist[src][N + tid];
    }
  }
  device float *head_state = state_out + ulong(head) * P * N;
  for (uint r = 0; r < P / 4u; ++r) {
    const uint p = sg * (P / 4u) + r;
    for (uint c = 0; c < N / 32u; ++c) {
      const uint n = lane * (N / 32u) + c;
      head_state[p * N + n] = s[r][c];
    }
  }
}

// Folds `pending_mask` rows from `pending_tape` into `(shared hist, s)` and
// returns the updated ring position.
template <uint Groups, uint Heads, uint P, uint N, uint ConvDim>
inline uint mamba2_fold_pending(device const uchar *pending_tape, uint pending_mask, uint head, uint group_idx,
                                uint tid, uint sg, uint lane, uint ring_pos,
                                threadgroup Mamba2HeadShared<P, N> &shared, thread float (&s)[P / 4][N / 32]) {
  if (pending_mask == 0u) return ring_pos;
  constexpr uint Inner = Heads * P;
  constexpr uint BxWidth = Groups * N + Inner;
  constexpr uint BOffset = Inner;
  constexpr uint COffset = Inner + Groups * N;
  device const bfloat *tape_conv = reinterpret_cast<device const bfloat *>(pending_tape);
  device const float *tape_bx = reinterpret_cast<device const float *>(pending_tape + mamba2_tape_bx_offset(ConvDim));
  device const float *tape_decay =
      reinterpret_cast<device const float *>(pending_tape + mamba2_tape_decay_offset(ConvDim, BxWidth));
  device const float *tape_dt =
      reinterpret_cast<device const float *>(pending_tape + mamba2_tape_dt_offset(ConvDim, BxWidth, Heads));

  uint mask = pending_mask;
  while (mask != 0u) {
    const uint k = ctz(mask);
    mask &= mask - 1u;
    device const bfloat *raw = tape_conv + ulong(k) * ConvDim;
    if (tid < P) shared.x_hist[ring_pos][tid] = raw[head * P + tid];
    shared.bc_hist[ring_pos][tid] = raw[BOffset + group_idx * N + tid];
    shared.bc_hist[ring_pos][N + tid] = raw[COffset + group_idx * N + tid];
    ring_pos = (ring_pos + 1u) % 3u;

    const float decay = tape_decay[k * Heads + head];
    const float dt = tape_dt[k * Heads + head];
    device const float *bx = tape_bx + ulong(k) * BxWidth;
    device const float *b_row = bx + group_idx * N;
    device const float *x_row = bx + Groups * N + head * P;
    for (uint r = 0; r < P / 4u; ++r) {
      const uint p = sg * (P / 4u) + r;
      const float dx = dt * x_row[p];
      for (uint c = 0; c < N / 32u; ++c) {
        const uint n = lane * (N / 32u) + c;
        s[r][c] = s[r][c] * decay + dx * b_row[n];
      }
    }
  }
  return ring_pos;
}

// Prefill scan over `params.tokens` consecutive rows from `params.row_begin`.
// Grid: {Heads, 1, 1}, threads: {128, 1, 1}.
template <uint Groups, uint Heads, uint P, uint N, uint ConvDim, uint PackedWidth, uint ZOffset, uint XbcOffset,
          uint DtOffset>
inline void mamba2_prefill_scan_impl(device const bfloat *packed, device const float *conv_w,
                                     device const float *conv_b, device const bfloat *conv_in,
                                     device const float *state_in, device bfloat *conv_out, device float *state_out,
                                     device const float *a, device const float *dt_bias, device const float *d,
                                     device float *y, constant Mamba2PrefillParams &params, uint head, uint lane,
                                     uint sg, threadgroup Mamba2HeadShared<P, N> &shared) {
  static_assert(P == 64u && N == 128u, "128-thread Mamba-2 head layout expects P=64, N=128");
  const uint tid = sg * 32u + lane;
  const uint group_idx = head / (Heads / Groups);
  float s[P / 4][N / 32];
  mamba2_load_state<Groups, Heads, P, N, ConvDim>(conv_in, state_in, head, group_idx, tid, sg, lane, shared, s);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float a_val = a[head];
  const float dt_b = dt_bias[head];
  const float d_val = d[head];
  uint ring_pos = 0u;

  for (uint t = 0; t < params.tokens; ++t) {
    const ulong row = ulong(params.row_begin + t);
    device const bfloat *packed_row = packed + row * PackedWidth;
    mamba2_conv_step<Groups, Heads, P, N>(packed_row + XbcOffset, conv_w, conv_b, head, group_idx, tid, ring_pos,
                                          shared);
    ring_pos = (ring_pos + 1u) % 3u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float dt = mamba2_softplus(float(packed_row[DtOffset + head]) + dt_b);
    const float decay = precise::exp(dt * a_val);
    device const bfloat *z_row = packed_row + ZOffset + head * P;
    device float *y_row = y + row * (Heads * P) + head * P;

    for (uint r = 0; r < P / 4u; ++r) {
      const uint p = sg * (P / 4u) + r;
      const float x_val = shared.x_act[p];
      const float dx = dt * x_val;
      float acc = 0.0f;
      for (uint c = 0; c < N / 32u; ++c) {
        const uint n = lane * (N / 32u) + c;
        s[r][c] = s[r][c] * decay + dx * shared.b_act[n];
        acc += s[r][c] * shared.c_act[n];
      }
      const float y_p = simd_sum(acc) + d_val * x_val;
      if (lane == 0u) y_row[p] = y_p * mamba2_silu(float(z_row[p]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  mamba2_store_state<Groups, Heads, P, N, ConvDim>(conv_out, state_out, head, group_idx, tid, sg, lane, ring_pos,
                                                   shared, s);
}

// Batched decode step: folds each lane's pending accepted path from
// `pending_tape` into its committed cell (`state_out`), then runs the lane's
// active verify rows (chain of 1..SPLASH_TARGET_VERIFY_ROWS rows from
// `lane_rows[lane]`), recording them onto `step_tape` and writing gated FP32
// outputs to `y`. Grid: {Heads, lanes, 1}, threads: {128, 1, 1}.
template <uint Groups, uint Heads, uint P, uint N, uint ConvDim, uint PackedWidth, uint ZOffset, uint XbcOffset,
          uint DtOffset>
inline void mamba2_decode_impl(device const bfloat *packed, device const float *conv_w, device const float *conv_b,
                               device const uchar *cell_in, device uchar *cell_out, device uchar *tape,
                               device const float *a, device const float *dt_bias, device const float *d,
                               device float *y, device const SplashLaneRows *lane_rows,
                               constant GDNDecodeBatchParams &params, uint head, uint lane_idx, uint lane, uint sg,
                               threadgroup Mamba2HeadShared<P, N> &shared) {
  static_assert(P == 64u && N == 128u, "128-thread Mamba-2 head layout expects P=64, N=128");
  constexpr uint Inner = Heads * P;
  constexpr uint HeadsPerGroup = Heads / Groups;
  constexpr uint BxWidth = Groups * N + Inner;
  constexpr uint BOffset = Inner;
  constexpr uint COffset = Inner + Groups * N;

  const uint tid = sg * 32u + lane;
  const uint group_idx = head / HeadsPerGroup;
  const bool group_leader = (head % HeadsPerGroup) == 0u;

  const ulong conv_off = ulong(params.layer) * params.conv_layer_bytes;
  const ulong rec_off = params.convolution_state_bytes + ulong(params.layer) * params.recurrent_layer_bytes;
  device const bfloat *conv_in = reinterpret_cast<device const bfloat *>(cell_in + conv_off);
  device const float *state_in = reinterpret_cast<device const float *>(cell_in + rec_off);
  device bfloat *conv_out = reinterpret_cast<device bfloat *>(cell_out + conv_off);
  device float *state_out = reinterpret_cast<device float *>(cell_out + rec_off);

  float s[P / 4][N / 32];
  mamba2_load_state<Groups, Heads, P, N, ConvDim>(conv_in, state_in, head, group_idx, tid, sg, lane, shared, s);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint ring_pos = mamba2_fold_pending<Groups, Heads, P, N, ConvDim>(
      tape + params.pending_tape[lane_idx], params.pending_path[lane_idx], head, group_idx, tid, sg, lane, 0u, shared,
      s);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Commit the state after folding the accepted pending path.
  mamba2_store_state<Groups, Heads, P, N, ConvDim>(conv_out, state_out, head, group_idx, tid, sg, lane, ring_pos,
                                                   shared, s);

  const SplashLaneRows lr = lane_rows[lane_idx];
  const float a_val = a[head];
  const float dt_b = dt_bias[head];
  const float d_val = d[head];

  device uchar *step_tape = tape + params.step_tape[lane_idx];
  device bfloat *tape_conv = reinterpret_cast<device bfloat *>(step_tape);
  device float *tape_bx = reinterpret_cast<device float *>(step_tape + mamba2_tape_bx_offset(ConvDim));
  device float *tape_decay =
      reinterpret_cast<device float *>(step_tape + mamba2_tape_decay_offset(ConvDim, BxWidth));
  device float *tape_dt =
      reinterpret_cast<device float *>(step_tape + mamba2_tape_dt_offset(ConvDim, BxWidth, Heads));

  for (uint t = 0; t < lr.rows; ++t) {
    const ulong row = ulong(lr.first + t);
    device const bfloat *packed_row = packed + row * PackedWidth;
    device const bfloat *xbc = packed_row + XbcOffset;

    // Save raw xBC to tape for subsequent fold.
    device bfloat *tconv = tape_conv + ulong(t) * ConvDim;
    if (tid < P) tconv[head * P + tid] = xbc[head * P + tid];
    if (group_leader) {
      tconv[BOffset + group_idx * N + tid] = xbc[BOffset + group_idx * N + tid];
      tconv[COffset + group_idx * N + tid] = xbc[COffset + group_idx * N + tid];
    }

    mamba2_conv_step<Groups, Heads, P, N>(xbc, conv_w, conv_b, head, group_idx, tid, ring_pos, shared);
    ring_pos = (ring_pos + 1u) % 3u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float dt = mamba2_softplus(float(packed_row[DtOffset + head]) + dt_b);
    const float decay = precise::exp(dt * a_val);

    // Save activated B, x, decay, dt to tape.
    device float *tbx = tape_bx + ulong(t) * BxWidth;
    if (group_leader) tbx[group_idx * N + tid] = shared.b_act[tid];
    if (tid < P) tbx[Groups * N + head * P + tid] = shared.x_act[tid];
    if (tid == 0u) {
      tape_decay[t * Heads + head] = decay;
      tape_dt[t * Heads + head] = dt;
    }

    device const bfloat *z_row = packed_row + ZOffset + head * P;
    device float *y_row = y + row * Inner + head * P;

    for (uint r = 0; r < P / 4u; ++r) {
      const uint p = sg * (P / 4u) + r;
      const float x_val = shared.x_act[p];
      const float dx = dt * x_val;
      float acc = 0.0f;
      for (uint c = 0; c < N / 32u; ++c) {
        const uint n = lane * (N / 32u) + c;
        s[r][c] = s[r][c] * decay + dx * shared.b_act[n];
        acc += s[r][c] * shared.c_act[n];
      }
      const float y_p = simd_sum(acc) + d_val * x_val;
      if (lane == 0u) y_row[p] = y_p * mamba2_silu(float(z_row[p]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Folds the first `params.rows` rows of a lane's step tape into a cached
// state cell (for decode-time prefix cache capture).
// Grid: {Heads, mamba_layers, 1}, threads: {128, 1, 1}.
template <uint Groups, uint Heads, uint P, uint N, uint ConvDim>
inline void mamba2_fold_impl(device const uchar *cell_in, device const uchar *tape, device uchar *cell_out,
                             constant GDNFoldParams &params, uint head, uint layer, uint lane, uint sg,
                             threadgroup Mamba2HeadShared<P, N> &shared) {
  constexpr uint Inner = Heads * P;
  constexpr uint BxWidth = Groups * N + Inner;
  const uint tid = sg * 32u + lane;
  const uint group_idx = head / (Heads / Groups);

  const ulong conv_off = ulong(layer) * params.conv_layer_bytes;
  const ulong rec_in_off = params.convolution_state_bytes + ulong(layer) * params.recurrent_layer_bytes;
  const ulong rec_out_off = params.convolution_state_bytes + ulong(layer) * params.codes_layer_bytes;
  device const bfloat *conv_in = reinterpret_cast<device const bfloat *>(cell_in + conv_off);
  device const float *state_in = reinterpret_cast<device const float *>(cell_in + rec_in_off);
  device bfloat *conv_out = reinterpret_cast<device bfloat *>(cell_out + conv_off);
  device float *state_out = reinterpret_cast<device float *>(cell_out + rec_out_off);

  float s[P / 4][N / 32];
  mamba2_load_state<Groups, Heads, P, N, ConvDim>(conv_in, state_in, head, group_idx, tid, sg, lane, shared, s);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint mask = params.rows >= 32u ? 0xFFFFFFFFu : ((1u << params.rows) - 1u);
  const ulong layer_tape = params.step_tape + ulong(layer) * mamba2_tape_layer_bytes(ConvDim, BxWidth, Heads);
  const uint ring_pos = mamba2_fold_pending<Groups, Heads, P, N, ConvDim>(
      tape + layer_tape, mask, head, group_idx, tid, sg, lane, 0u, shared, s);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  mamba2_store_state<Groups, Heads, P, N, ConvDim>(conv_out, state_out, head, group_idx, tid, sg, lane, ring_pos,
                                                   shared, s);
}

// Grouped RMSNorm over gated FP32 Mamba-2 outputs -> bf16 rows for out_proj.
// Grid: {Groups, rows, 1}, threads: {256, 1, 1}.
template <uint GroupWidth, uint Groups>
inline void mamba2_group_norm_impl(device const float *y, device const float *weights, device bfloat *hidden,
                                   constant Mamba2NormParams &params, uint2 group, uint tid, uint lane, uint sg,
                                   threadgroup float *partials) {
  constexpr uint Threads = 256u;
  constexpr uint PerThread = GroupWidth / Threads;
  static_assert(GroupWidth % Threads == 0u, "group width must be a multiple of 256");
  const ulong base = ulong(group.y) * (GroupWidth * Groups) + ulong(group.x) * GroupWidth;
  float vals[PerThread];
  float sum = 0.0f;
  for (uint k = 0; k < PerThread; ++k) {
    vals[k] = y[base + tid + Threads * k];
    sum += vals[k] * vals[k];
  }
  sum = simd_sum(sum);
  if (lane == 0u) partials[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < Threads / 32u; ++s) total += partials[s];
  const float inv = 1.0f / precise::sqrt(total / float(GroupWidth) + params.epsilon);
  for (uint k = 0; k < PerThread; ++k) {
    const uint idx = tid + Threads * k;
    hidden[base + idx] = bfloat(vals[k] * inv * weights[group.x * GroupWidth + idx]);
  }
}

} // namespace

// Cascade-3 30B-A3B geometry: 8 groups, 64 heads, P=64, N=128, inner=4096,
// conv_dim=6144, packed=10304 (z[0..4096), xBC[4096..10240), dt[10240..10304)).
#define MAMBA2_KERNELS(Suffix, Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, DtOffset, GroupWidth)    \
  kernel void prefill_mamba2_##Suffix(                                                                                 \
      device const bfloat *packed [[buffer(0)]], device const float *conv_w [[buffer(1)]],                             \
      device const float *conv_b [[buffer(2)]], device const bfloat *conv_in [[buffer(3)]],                            \
      device const float *state_in [[buffer(4)]], device bfloat *conv_out [[buffer(5)]],                               \
      device float *state_out [[buffer(6)]], device const float *a [[buffer(7)]],                                      \
      device const float *dt_bias [[buffer(8)]], device const float *d [[buffer(9)]], device float *y [[buffer(10)]],  \
      constant Mamba2PrefillParams &params [[buffer(11)]], uint group [[threadgroup_position_in_grid]],                \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup Mamba2HeadShared<P, N> shared;                                                                         \
    mamba2_prefill_scan_impl<Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, DtOffset>(                 \
        packed, conv_w, conv_b, conv_in, state_in, conv_out, state_out, a, dt_bias, d, y, params, group, lane, sg,     \
        shared);                                                                                                       \
  }                                                                                                                    \
  kernel void decode_mamba2_##Suffix(                                                                                  \
      device const bfloat *packed [[buffer(0)]], device const float *conv_w [[buffer(1)]],                             \
      device const float *conv_b [[buffer(2)]], device const uchar *cell_in0 [[buffer(3)]],                            \
      device const uchar *cell_in1 [[buffer(4)]], device const uchar *cell_in2 [[buffer(5)]],                          \
      device const uchar *cell_in3 [[buffer(6)]], device const uchar *cell_in4 [[buffer(7)]],                          \
      device const uchar *cell_in5 [[buffer(8)]], device const uchar *cell_in6 [[buffer(9)]],                          \
      device const uchar *cell_in7 [[buffer(10)]], device uchar *cell_out0 [[buffer(11)]],                             \
      device uchar *cell_out1 [[buffer(12)]], device uchar *cell_out2 [[buffer(13)]],                                  \
      device uchar *cell_out3 [[buffer(14)]], device uchar *cell_out4 [[buffer(15)]],                                  \
      device uchar *cell_out5 [[buffer(16)]], device uchar *cell_out6 [[buffer(17)]],                                  \
      device uchar *cell_out7 [[buffer(18)]], device uchar *tape [[buffer(19)]],                                       \
      device const float *a [[buffer(20)]], device const float *dt_bias [[buffer(21)]],                                \
      device const float *d [[buffer(22)]], device float *y [[buffer(23)]],                                            \
      device const SplashLaneRows *lane_rows [[buffer(24)]], constant GDNDecodeBatchParams &params [[buffer(25)]],     \
      uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                                    \
    threadgroup Mamba2HeadShared<P, N> shared;                                                                         \
    device const uchar *cin = SPLASH_LANE_BINDING(group.y, cell_in0, cell_in1, cell_in2, cell_in3, cell_in4, cell_in5, \
                                                  cell_in6, cell_in7);                                                 \
    device uchar *cout = SPLASH_LANE_BINDING(group.y, cell_out0, cell_out1, cell_out2, cell_out3, cell_out4,           \
                                             cell_out5, cell_out6, cell_out7);                                         \
    mamba2_decode_impl<Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, DtOffset>(                       \
        packed, conv_w, conv_b, cin, cout, tape, a, dt_bias, d, y, lane_rows, params, group.x, group.y, lane, sg,      \
        shared);                                                                                                       \
  }                                                                                                                    \
  kernel void fold_mamba2_##Suffix(                                                                                    \
      device const uchar *cell_in [[buffer(0)]], device const uchar *tape [[buffer(1)]],                               \
      device uchar *cell_out [[buffer(2)]], constant GDNFoldParams &params [[buffer(3)]],                              \
      uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                                    \
    threadgroup Mamba2HeadShared<P, N> shared;                                                                         \
    mamba2_fold_impl<Groups, Heads, P, N, ConvDim>(cell_in, tape, cell_out, params, group.x, group.y, lane, sg,        \
                                                   shared);                                                            \
  }                                                                                                                    \
  kernel void mamba2_group_norm_##Suffix(                                                                              \
      device const float *y [[buffer(0)]], device const float *weights [[buffer(1)]],                                  \
      device bfloat *hidden [[buffer(2)]], constant Mamba2NormParams &params [[buffer(3)]],                            \
      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                          \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup float partials[8];                                                                                     \
    mamba2_group_norm_impl<GroupWidth, Groups>(y, weights, hidden, params, group, tid, lane, sg, partials);            \
  }

MAMBA2_KERNELS(g8_h64, 8u, 64u, 64u, 128u, 6144u, 10304u, 0u, 4096u, 10240u, 512u)
#undef MAMBA2_KERNELS
