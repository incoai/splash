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

The benchmark tools accept `--kv-format int8|bf16|nvfp4`. `attention-sweep` accepts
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

The real HTTP smoke and ABBA tools accept `--kv-format int8|bf16` and check
the running format and its quantization/scale identity. M5 Pro 20 HTTP ABBA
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

## Rotated formats: rot8, rot-k8v4, rot-k5v4 and rot4

The rotated formats trade attention quality for KV space: on Qwen3.8-27B a
token's KV takes 64 KB in `bf16`, 32.5 KB in `int8` and `rot8`, 25 KB in
`rot-k8v4`, 19.5 KB in `rot-k5v4` and 17.5 KB in `rot4`, so one GB of KV
memory holds 16,384, 32,263, 41,943, 53,773 and 59,918 tokens. Every family
reads them: Qwen3.8-27B, Qwen3.6 35B and 122B, Flint, Qwen3.8-Flash-Next and
Qwen4-35B-A3B (their selected blocks; Qwen4's beside its trained `nvfp4`) and
Inkling-2 (its relative attention).

`--kv-format rot8`, `rot-k8v4`, `rot-k5v4` and `rot4` turn every query and key head by
R = H diag(s) / sqrt(D), H the Walsh-Hadamard matrix of the head and s a
fixed sign per dimension (`kernels/common/kv_rotation.h`), after the q/k norm
and RoPE, so every score is unchanged; values are stored turned by R and the
reduce turns each output row back by R^T in fp32. Each tensor keeps INT8's
scale per (KV head, token), the row's largest magnitude over 127. INT8 codes
are as `int8`'s. A 4-bit tensor adds an int8 factor of that scale per group
of 32 dimensions, f = -127 e / a rounded (e the group's value of largest
magnitude, a the row's), and stores each value as its nearest of -8 .. 7
steps of f x scale / 8, as llama.cpp's q4_0 does in blocks of 32: 4.375 bits
a value at 256 dimensions, 4.5 at 128, scales included
(`kernels/common/kv_packed.h`). A code reads as the int8 level (code x f + 4) >> 3
at the row's scale, so the page loops expand a page's codes to int8 levels in
threadgroup memory and run INT8's matmuls and softmax on them. `rot-k5v4`'s
keys take -16 .. 15 steps of f x scale / 16, read as (code x f + 8) >> 4: the
low four bits are stored as a 4-bit code's, the fifth bits of a group as one
32-bit word after them, 5.375 bits a key value at 256 dimensions.

The codes were chosen by storing each candidate's values, quantized and
read back in fp32, in BF16 pages, so that the reader was BF16's exactly. Teacher-forced next-token KL
against BF16 KV, Qwen3.8-27B UD-Q4_K_XL, 512 positions after 8K and 32K
tokens of the project's own docs, M5 Ultra (64 GPU cores, 96 GB); bits a
value include the scales:

| Keys / values, rotated | Bits a value | KL at 8K | KL at 32K |
| --- | --- | --- | --- |
| rotation alone, BF16 | 16 | 4.0e-4 | 3.1e-4 |
| INT8 / INT8, factor per 32 | 8.25 | 3.5e-4 | 3.4e-4 |
| INT8 / INT8 (`rot8`) | 8.125 | 4.9e-4 | 3.5e-4 |
| INT8 / INT8 unrotated, per 32 | 9.0 | 4.8e-4 | 3.1e-4 |
| INT8 / INT8 unrotated (`int8` with bf16 queries) | 8.125 | 3.9e-4 | 4.7e-4 |
| INT8 / 4-bit Lloyd-Max at the row's RMS | 6.125 | 2.8e-3 | 2.5e-3 |
| INT8 / 4-bit, factor per 32 (`rot-k8v4`) | 6.25 | 1.9e-3 | 2.1e-3 |
| INT8 / q4_0 per 32, fp16 scales | 6.31 | 1.8e-3 | 2.0e-3 |
| 5-bit, factor per 32 / 5-bit, factor per 32 | 5.375 | 1.7e-3 | 1.9e-3 |
| 5-bit, factor per 32 / 4-bit, factor per 32 (`rot-k5v4`) | 4.875 | 2.5e-3 | 3.2e-3 |
| 5-bit per 32 / q4_0 per 32 | 5.0 | 3.0e-3 | 3.2e-3 |
| q4_1 per 32 (min and step) | 5.0 | 4.2e-3 | 5.4e-3 |
| q4_1 per 32 / q4_0 per 32 | 4.75 | 4.3e-3 | 5.7e-3 |
| q4_0 per 32, fp16 scales | 4.5 | 5.3e-3 | 6.0e-3 |
| 4-bit, factor per 32 (`rot4`) | 4.375 | 5.6e-3 | 6.7e-3 |
| 4-bit, factor per 64 | 4.25 | 6.6e-3 | 7.5e-3 |
| 4-bit Lloyd-Max at the row's RMS (before) | 4.125 | 7.2e-3 | 9.8e-3 |
| q4_0 per 32, no rotation | 4.5 | 6.9e-3 | 9.2e-3 |

Lloyd-Max levels at the row's RMS cut the tails a rotated row keeps; a step
per group of 32 keeps them, at 0.25 bit more. The int8 factor costs 5-12% of
q4_0's KL against fp16 scales and keeps INT8's reader. A sink page kept
exact, keys centred on the first page's mean, the first and last layers kept
exact, Lloyd-Max levels per group of 32 or 64, groups of 16 and min/step
codes for keys gained nothing at their bits, or less than the bits they
cost. BF16 storage of the same layers repeats byte for byte from run to
run, so 4.0e-4 / 3.1e-4 is the floor the rotation itself sets, and every
8-bit variant, rotated or not, per token or per group of 32, lies in that
band: groups buy nothing at 8 bits. At 4 bits they do, and keys take the
most from a fifth bit: 5-bit keys halve `rot4`'s KL for half a bit more, and
5-bit keys and values match `rot-k8v4` at 0.875 bit less. One measured gain
is not built: the newest 512 tokens kept exact cut a per-token 4-bit
format's KL by 27-34% (a re-quantization as tokens leave the window).

The formats as shipped, on the same tokens and Mac (`teacher-logits`):

| Model, format | KV a token | KL at 8K | KL at 32K |
| --- | --- | --- | --- |
| Qwen3.8-27B UD-Q4_K_XL, `bf16` | 64 KB | 0 | 0 |
| `int8` | 32.5 KB | 4.9e-4 | 4.6e-4 |
| `rot8` | 32.5 KB | 4.3e-4 | 4.0e-4 |
| `rot-k8v4` | 25 KB | 2.0e-3 | 2.1e-3 |
| `rot-k5v4` | 19.5 KB | 2.7e-3 | 3.3e-3 |
| `rot4` | 17.5 KB | 5.1e-3 | 6.4e-3 |
| Inkling-2-Mini, `int8` | | 6.2e-3 | 5.3e-3 |
| `rot8` | | 4.8e-3 | 4.3e-3 |
| `rot-k8v4` | | 1.15e-2 | 1.13e-2 |
| `rot-k5v4` | | 1.28e-2 | 1.20e-2 |
| `rot4` | | 1.59e-2 | 1.73e-2 |
| Qwen3.8-Flash-Next IQ3_S, `int8` | | 1.74e-2 | 1.55e-2 |
| `rot8` | | 1.71e-2 | 1.67e-2 |
| `rot-k8v4` | | 3.19e-2 | 3.51e-2 |
| `rot-k5v4` | | 3.38e-2 | 3.58e-2 |
| `rot4` | | 4.65e-2 | 4.57e-2 |

Inkling-2's heads have 128 dimensions, where the factors cost 0.125 bit
more a value and keys lose more to 4 bits. Flash-Next runs with
`--expert-memory 48G`, which changes no logit (40G and 48G give identical
bytes, as do two runs). Its larger KL is the model's sensitivity, not the KV
format's: its block indexer reads keys of its own projection, never the
stored ones; INT8 KV with every block attended (no selection) moves it as
far (1.7e-2 / 1.4e-2), as does INT8 inside the dense first 2,048 tokens
(1.2e-2, the 27B's 3.7e-4); and BF16 KV with only the recurrent state
rounded to BF16 moves it 1.8e-2, where the 27B moves 2.6e-4. Any such change
flips about 4% of the last layer's selected blocks and 3% of its expert
routes, and the differences grow from there.

Speed (`decode-profile`, Qwen3.8-27B, GPU time of the prefill of the prompt and
the median one-lane decode cycle with its DFlash draft, one run each;
`rot-k5v4` from a later run, whose `int8` took 4.96 / 21.72 / 48.96 s and
28.20 / 30.51 / 32.62 ms):

| Format | Prefill 8K / 32K / 64K (s) | Decode cycle 8K / 32K / 64K (ms) |
| --- | --- | --- |
| `int8` | 4.96 / 21.77 / 48.86 | 28.27 / 30.55 / 32.67 |
| `bf16` | 5.00 / 22.73 / 53.07 | 28.31 / 31.42 / 34.53 |
| `rot8` | 4.96 / 21.77 / 48.85 | 28.36 / 30.61 / 32.56 |
| `rot-k8v4` | 4.98 / 22.07 / 50.06 | 28.43 / 30.89 / 32.76 |
| `rot-k5v4` | 5.02 / 22.82 / 53.00 | 28.44 / 31.03 / 33.29 |
| `rot4` | 5.01 / 22.62 / 52.42 | 28.36 / 30.78 / 33.07 |

The 4-bit formats' cost is the page loop's expansion of the codes, which
grows with the history a split reads. These are the M5 Ultra's figures, with
INT8 queries on; M3 and M4 GPUs (Apple9), whose 4-bit loops expand codes into
threadgroup tiles on the ALUs their matrix work shares, were not measured.

Context: at `--max-memory 74G` every format serves Qwen3.8-27B's whole 256K
window. At `--max-memory 24G`, where KV binds, the automatic
context is 126,961 tokens with `int8` and `rot8`, 65,873 with `bf16`, 167,921
with `rot-k8v4`, 212,977 with `rot-k5v4` and 237,553 with `rot4`.
