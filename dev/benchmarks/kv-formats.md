# Optional BF16 target KV

`--kv-format bf16` selects unquantized BF16 target KV at startup. INT8 remains
the default. Target weights, draft KV, GDN state, sampling, and scheduling are
unchanged. BF16 uses about twice the target KV memory; it is a quality/memory
choice, not a general speed improvement.

## Implementation boundaries

- One `kv::Layout` supplies allocation, admission, cache identity, and attention
  planning. Format is part of execution-policy keys, so policies cannot cross
  formats, and of the cache identity `/status` reports. One process serves one
  format and keeps KV only in its own extents and unlinked slot files, so
  cached blocks cannot cross formats either.
- `PageStorage` owns both formats. BF16 extents have no scale regions. Every
  region of an extent starts 64 KiB aligned, and extents target about 128 MiB.
  Logical prefix blocks remain 32 tokens.
- The shared Metal page loop specializes on the stored element type. BF16 stores
  preserve source bits and attention omits quantization scales at compile time.
  INT8 entry points, argument order, arithmetic, and dispatch policies remain.
  Both formats share the FP32 split reduction. Format-generic code is named for
  paged KV; only the INT8 entry points, quantization and scales say q8.
- Status reports the selected format and its actual byte geometry.

## Validation on 2026-09-21

Devices: M3 Max (Apple9, 40 GPU cores, 128 GB) and M5 Pro (Apple10, 16 GPU cores,
48 GB). Both ran on AC. The M3's 65 W supply could not sustain long full-load
runs; it was paused to recharge. Results are not a claim about every device or
power condition.

- Full runtime oracle: both 27B/35B models, both KV formats, both devices,
  eight runs passed. Covers state restore, prefill partitioning, constrained
  sampling, preemption, and batched execution.
- Shader-validated independent attention references: both formats and both
  attention geometries, including 131,072 and 260,096 history tokens. The latter
  prefill adds 2,048 rows and reaches 262,144 tokens. Decode includes B1–B4;
  long numerical cases use B4. Store checks include page boundaries, untouched
  bytes, and exact BF16 edge-pattern preservation.
- Storage admission/release and format-separated plan/cache identities pass.
- Final default-INT8 attention comparison against main (`e8fffde`): bit-identical
  outputs across histories 0, 2,048, 131,072, 260,096 and both model geometries.
  At long histories, elapsed-time changes ranged from -0.19% to +0.09% on M3 and
  -0.41% to +0.57% on M5 (17 alternating samples). Short microsecond cases are
  noisier and are not used to assert universal non-regression.
- Real-model decode profiling at 512 prompt tokens, B1–B4, seven cycles per
  width, order main/INT8/BF16/BF16/INT8/main: default INT8 cycle-time changes
  ranged from -0.08% to +0.81% on M3 and -0.71% to +0.07% on M5.
- Native long-context runs completed through 256K for 35B in both formats on
  both devices. With PR #92 integrated, the 27B 256K matrix completed
  as well: both formats on both devices, 262,016 input tokens plus 128 output
  tokens, followed by exact-prefix replay. Each replay reused 261,984 tokens
  and matched its cold run's 128-token output exactly. Active KV pages and
  state cells returned to zero after each request. The M5 INT8 output also
  matched the retained main run on the same input token-for-token.

The benchmark tools take the [server's KV formats](../../docs/server.md#kv-cache-precision)
for the models they support. `attention-sweep` accepts
`--compare-metallib BASELINE` and checks exact output equality (the baseline
must be built from a tree with `residency_kick`, which every backend loads);
`paged-attention-plan METALLIB --long` runs the long independent references.

## Combined serving validation with PR #92

The integrated build passed all four real HTTP and runtime-oracle combinations
(27B/35B, INT8/BF16) on M5 Pro 20. HTTP coverage includes tools, structured
output, images, prefix reuse, mixed scoring/chat, and timeout recovery. One
initial 35B load was refused by the host-memory preflight after switching
models; an unchanged retry passed. No memory guard or numerical threshold was
relaxed. M5 Pro 16 also passed all four runtime oracles and shader-validated
128K/256K independent attention references in both formats.

The combined Python suite ran 766 tests: 764 passed and two opt-in external CLI
routing tests were skipped. Production/CPU/sanitizers and Python 3.12–3.14 CI
passed, as did the full Metal gate with shader validation on M5 Pro 20.

These HTTP smoke and ABBA runs checked the running INT8 and BF16 formats
and their quantization and scale types. M5 Pro 20 HTTP ABBA
against main passed transcript/usage equality and the unchanged 2% regression
limit for both models (three samples per build, 2K/8K cold and cached requests,
plus 64-token decode). Native 256K runs establish completion and cache/resource
behavior on a synthetic repeated prompt; they are not a task-quality score or
a universal performance guarantee.

## State-oracle scope and numerical investigation

The runtime commit test now compares a budget-truncated greedy cycle with a
constrained cycle that retains the same proposal prefix using a larger budget.
It requires exact draft-cache bytes, proposal identity, and retained counts; a
cycle's GDN state is its cell from before the cycle and the retained rows,
which the next cycle folds in. Independent GDN kernel references cover the
recurrence and that fold.

This replaces the former whole-network prefill/decode state-cosine comparison;
it changes coverage rather than lowering that comparison's tolerance. The old
27B BF16 comparison still fails on M5: convolution cosine 0.984408 against 0.99.
The first differing GDN recurrence produces three one-step BF16 differences out
of 49,152 values; later layers amplify the perturbation. All 96 captured
layer/path checks satisfy the existing FP64-reference bounds. No production
arithmetic was changed to make the new test pass.

A separate diagnostic compared the exact failing eight-token sample with
unmodified MLX-LM 0.31.3 / MLX 0.32.0, after checking 677 target-weight sections.
Both Splash paths and MLX's aligned batch/single-token paths chose the same top
token at all eight positions. Mean KL against those references was
0.0000594–0.0002685; mean Splash cross-phase KL was 0.0001955. Repeated captures
were byte-identical and retained the original state-cosine failure. This is a
focused reproducer check, not a general task-quality or long-generation bound.
Diagnostic capture code and model tensors are not part of production sources.

## Qwen4-35B-A3B's NVFP4 KV

The HTTP smoke test takes `--kv-format nvfp4`. It checks that
`/status` reports `identity.kv.format` as `nvfp4`, `quantization` as
`e2m1_block16` and `scale_type` as `float8_e4m3`.

`--kv-format nvfp4` stores Qwen4-35B-A3B's target KV as the model was trained
to read it (vLLM's `_store_qat_row`, SGLang's `fp4_quant_blocks` with
`COMPRESSED_KV`): per 16 dimensions of a (KV head, token), 16 E2M1 codes, two a
byte, and one E4M3 scale, the block's largest magnitude times the fp32 1/6,
rounded to nearest even within 2^-9 and 448; 0x7F, E4M3's NaN, for a block
holding a NaN or an infinity. No calibration and no global scale.

- One table states every format's facts (`kv::kFormatFacts`: names, kernel
  prefix, bits, scales, status names) and one kernel trait
  (`SplashKvFormat`: stored and staged element, bits, scales) drives every
  page's byte geometry; INT8's and BF16's kernels are their 1.7.8 code
  function for function (the AIR of every one of 12,940 functions of the
  metallib, metadata numbering aside, is unchanged).
- Pages keep the four planes: codes in the key and value planes
  `[head][token][128]`, scales in the scale planes `[head][token][16]`; values
  token-major only. 18,432 B a layer page, extents aligned to 64 pages; SSD
  records of 2,304 B at a 4,096 B pitch.
- The q/k projection stores a row's blocks in one pass, each block the 16
  lanes of half a simdgroup; path commit moves bytes. The sparse split
  expands each block into its BF16 stage and runs the BF16 tile, steps of 16
  tokens: its output is the BF16 split's over pages of the same values, bit
  for bit (`paged-attention-plan`). The dense page loop and relative
  attention are not compiled for it.
- Only Qwen4-35B-A3B's geometry is compiled (`attention_nvfp4_qkv_kv2_g8_vt_f32`,
  `_sparse_kv2_g8_vt`, `_sparse_located_kv2_g8_vt`, `_commit_kv2_vt`); a
  family's `kvFormats` says which formats it takes, and a start or tool
  with another stops before planning (`model::kvFormatRefusal`).
- The store and read run with the engine's fast math: a non-finite block is
  told by its BF16 exponent bits and its scale's rounding by the fp32
  exponent bits. `paged-attention-plan` checks every block maximum's scale,
  every BF16's code at every scale and every code's read against an fp64
  reference, and stores of edge blocks byte for byte.
