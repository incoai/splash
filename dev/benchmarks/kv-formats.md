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
scale slot per (KV head, token), the row's largest magnitude over 127 (a
4-bit tensor's refit, below). INT8 codes are as `int8`'s. A 4- or 5-bit
tensor adds an int8 factor of that scale per group of 32 dimensions,
f = -127 e / a rounded (e the group's value of largest magnitude, a the
row's), and stores each value as its nearest of -8 .. 7 steps of
f x scale / 8, as llama.cpp's q4_0 does in blocks of 32: 4.375 bits
a value at 256 dimensions, 4.5 at 128, scales included
(`kernels/common/kv_packed.h`). A code reads as the int8 level (code x f + 4) >> 3
at the row's scale, so the page loops expand a page's codes to int8 levels in
threadgroup memory and run INT8's matmuls and softmax on them. `rot-k5v4`'s
keys take -16 .. 15 steps of f x scale / 16, read as (code x f + 8) >> 4: the
low four bits are stored as a 4-bit code's, the fifth bits of a group as one
32-bit word after them, 5.375 bits a key value at 256 dimensions.

A 4-bit tensor's store searches each group's factor rather than taking f
(`splash_kv_packed_search`): it tries f x {1, 0.97, 0.94, .., 0.79}, rounded,
keeps the candidate whose nearest levels leave the group the least squared
error at m / 127 (m the row's largest magnitude), stores each value as its
nearest level of that factor, and then stores as the row's scale the
least-squares fit of the row's values to their levels, <x, t> / <t, t>, in
the same fp32 slot. A shrunk factor clips the group's extreme for finer
steps, and the refit scale recovers part of what it clips. The levels, their
reading and the page bytes are unchanged, so no reader changes (every page
loop, commit, sparse and reduce kernel compiles to the same AIR; only the
q/k stores and relative attention's prepare and decode, which store rows,
differ) and SSD pages stored by the earlier encoder read as before. 5- and 8-bit
tensors keep the plain encoder.

The codes were chosen by quantizing candidates into BF16 pages and reading
them back in fp32: Lloyd-Max levels at the row's RMS, q4_0 and q4_1 with fp16
scales, groups of 16 or 64, a sink page or the first and last layers kept
exact, and centred keys did no better at their bits; 5-bit keys took the most
from an extra bit.

Teacher-forced next-token KL against BF16 KV (`teacher-logits`), mean of
2 windows of 2,048 rows after 8K and 32K tokens of the project's own docs,
M5 Ultra (64 GPU cores, 96 GB), Splash 1.8.0 with this branch (da65ac4d);
"earlier encoder" is the commit before it (995bc646). Bits a value include
the scales and KV a token is Qwen3.8-27B's (Inkling-2's 128-dimension heads
take 0.125 bit more in the 4- and 5-bit formats). Models: Qwen3.8-27B
UD-Q4_K_XL, Qwen4-35B-A3B UD-Q4_K_XL, Qwen3.8-Flash-Next UD-IQ4_XS
(`--expert-memory 57589M --ple-memory 2G`, which change no logit) and
Inkling-2-Mini UD-Q4_K_M (KL over the ids its reference does not mask):

| Format | Bits a value | KV a token | Qwen3.8-27B | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Inkling-2-Mini |
| --- | --- | --- | --- | --- | --- | --- |
| `bf16` | 16 | 64 KB | 0 | 0 | 0 | 0 |
| `int8` | 8.125 | 32.5 KB | 0.00050 | 0.0145 | 0.0132 | 0.0070 |
| `rot8` | 8.125 | 32.5 KB | 0.00040 | 0.0142 | 0.0131 | 0.0057 |
| `rot-k8v4` | 6.25 | 25 KB | 0.00216 | 0.0228 | 0.0266 | 0.0125 |
| `rot-k5v4` | 4.875 | 19.5 KB | 0.00326 | 0.0243 | 0.0280 | 0.0144 |
| `rot4` | 4.375 | 17.5 KB | 0.00553 | 0.0284 | 0.0339 | 0.0171 |
| `rot4`, earlier encoder | 4.375 | 17.5 KB | 0.00650 | 0.0289 | 0.0380 | 0.0181 |
| `nvfp4` (Qwen4 only) | 4.5 | | | 0.0318 | | |

Paired over the 4,098 rows, the searched encoder lowers `rot4`'s KL by 14.9%
on Qwen3.8-27B (z -4.0), 10.7% on Qwen3.8-Flash-Next (z -3.0), 5.3% on
Inkling-2-Mini (z -1.3) and 1.8% on Qwen4-35B-A3B (z -0.5). The 4-bit values
of `rot-k8v4` and `rot-k5v4` move by less than 4% either way, none
significant, as their keys dominate the loss. True-token NLL moves by less
than 0.01 everywhere. Flash-Next's and Qwen4's larger figures at every format
come from their block selection, which a KV change shifts: INT8 moves them
nearly as far as `rot4`.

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

These predate the searched encoder, which costs the store alone. `rot4`
against the earlier encoder (`decode-profile`, 64 decode cycles, median of 3
alternating rounds, prefill / one-lane decode cycle):

| Model | 8K | 32K | 128K |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | +0.1% / +1.6% | 0.0% / +1.1% | +0.2% / +0.1% |
| Qwen3.8-27B | 0.0% / +0.7% | +0.2% / +0.3% | +0.1% / +0.2% |

The decode cost is the store of a cycle's verify rows, and shrinks as the
history grows.

The 4-bit formats' cost is the page loop's expansion of the codes, which
grows with the history a split reads. These are the M5 Ultra's figures, with
INT8 queries on; M3 and M4 GPUs (Apple9), whose 4-bit loops expand codes into
threadgroup tiles on the ALUs their matrix work shares, were not measured.

Context: at `--max-memory 74G` every format serves Qwen3.8-27B's whole 256K
window. At `--max-memory 24G`, where KV binds, the automatic
context is 126,961 tokens with `int8` and `rot8`, 65,873 with `bf16`, 167,921
with `rot-k8v4`, 212,977 with `rot-k5v4` and 237,553 with `rot4`.
