# Models

## Upstream model loading

`splash serve --model OWNER/REPO` loads a repository of these families in any of
the formats below:

| Family | Context | Input |
| --- | --- | --- |
| Qwen4-35B-A3B | 1,048,576 tokens | Text, images |
| Qwen3.8-27B | 256K, to 1,010,000 [with YaRN](server.md#memory-and-context) | Text, images |
| Qwen3.8-Flash-Next | as Qwen3.8-27B | Text, images |
| Qwen3.6-35B-A3B | as Qwen3.8-27B | Text, images |
| Qwen3.5-122B-A10B | as Qwen3.8-27B | Text, images |
| Muse Glimmer 1.5 | 1,048,576 tokens | Text, images, video |
| [Mistral 5 Nano](#mistral-5-nano) (NemoChonk-Nano-95B-A7B) | 1,048,576 tokens | Text, images |
| Inkling 2 | 1,010,000 tokens | Text, images |
| Flint | 256K | Text |
| [Hy4-flash](#hy4-flash), from GGUFs | 1,048,576 tokens | Text, images |

| Format | Section |
| --- | --- |
| GGUF, also split, `BF16` and `F16` | [GGUF targets](#gguf-targets) |
| MLX: affine 2 to 8 bits, MXFP4, MXFP8, NVFP4 | [MLX targets](#mlx-targets) |
| oQh version 2 | [oQh v2](#oqh-v2) |
| NVFP4, FP8 and MXFP8 of Model Optimizer | [Model Optimizer targets](#model-optimizer-targets) |
| NVFP4, FP8, MXFP4, MXFP8 and integers of llm-compressor | [Compressed-tensors targets](#compressed-tensors-targets) |
| FP8 as Qwen publishes it | [Fine-grained FP8 targets](#fine-grained-fp8-targets) |
| GPTQ, AWQ and AutoRound | [Integer targets](#integer-targets) |
| BF16 and F16 releases | [16-bit weights](#16-bit-weights) |

Other methods, such as `bitsandbytes` and `hqq`, are refused by name. Splash runs no
Python code from a repository.

### More models

Beside the models of the [README](../README.md#models):

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen3.8-27B | [`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/tree/main) |
| Qwen3.6-35B-A3B | [`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/main) |
| Qwen3.5-122B-A10B (including Ornith-1.5-122B) | [`unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF/tree/main) | [`ornith-ai/Ornith-1.5-122B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-122B-MLX-4bit/tree/main) |
| Flint | [`unsloth/flint-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/flint-GGUF/tree/main) | [`mlx-community/flint-mixed-3-4bit`](https://huggingface.co/mlx-community/flint-mixed-3-4bit/tree/main) |

### The check before a download

Before it downloads a weight file, Splash reads the configuration and the headers
of the files and checks that it can serve them. A model it cannot serve is refused
with the reason, such as `safetensors weights this build cannot load: missing
source tensor: NAME`. The model is checked first, then its vision tower, then the
draft. Every start checks the installed files again.

### Families

Splash tells a model's family from its configuration, not from its name or model
card. A fine-tune loads as the family it comes from: Ornith-1.5-35B-A3B as
Qwen3.6-35B-A3B, Ornith-1.5-122B as Qwen3.5-122B-A10B.

`install/families.py` names the draft trained for each family (incoai's, but
Muse Glimmer's, its publisher's own,
`meta-models/Muse-Glimmer-1.5-30B-assistant`, and Mistral 5 Nano's,
`tlwu/NemoChonk-Nano-95B-A7B-DFlash2`;
`incoai/Qwen4-35B-A3B-DFlash2` is a fine-tune of RadixArk's
`RadixArk/Qwen4-35B-A3B-Dflash2`).

For contributors, a family in the code:

A layout type (`Qwen3_8.hpp`, `Qwen3_6Moe.hpp`, `Qwen4Exp.hpp`, `Flint.hpp`,
`Inkling2Loop.hpp`, `MuseGlimmer.hpp`, `NemoChonk.hpp` in `runtime/model/`) is an
architecture, whose code its families share, and each family is a value of it in one
list, `model::kFamilies` (`ModelDescriptor.hpp`): another size of an architecture is one
more value there.

A Qwen config holds its text model under `text_config`; Flint's is flat, its
keys at the top level, which the check reads only for a model type whose configs
are flat (a layout type's `flatModelTypes`). A `text_config` that names no model
type is its checkpoint's text model, of the config's own model type with `_text`
after it. So `ddalcu/Inkling-2-Mini-MLX-8bit`, whose sub-configurations name no
type, loads.

### Inkling 2

Inkling-2-Mini loads from a GGUF, from its release or from an MLX conversion
([Inkling 2's checkpoints](#inkling-2s-checkpoints)). It is served up to 1,010,000
tokens, a little less than its own window of 1,048,576.

### Muse Glimmer 1.5

Muse Glimmer 1.5 loads from a GGUF ([GGUF targets](#gguf-targets)) or from its
publisher's checkpoints and their MLX conversions ([Muse Glimmer's
checkpoints](#muse-glimmers-checkpoints)), and serves its whole window. Three of
four layers read only the last 2,048 tokens, the fourth all of them.

### Mistral 5 Nano

Mistral 5 Nano (family `NemoChonk-Nano-95B-A7B`) loads from GGUFs and from MLX
checkpoints, not from Mistral's own repository, which has a format of its own. Which
file fits which Mac:

| File | Size | Suggested from | Experts in memory there |
| --- | ---: | ---: | --- |
| `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS` | 27 GB | 36 GB | All with `--language-only`; else about four in five once it has read an image |
| `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS` | 37 GB | 48 GB | All with `--language-only`; else nearly nine in ten once it has read an image |
| `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`, whose experts are Mistral's own MXFP4 | 58 GB | 96 GB | All |

The others [stream from the SSD](server.md#streamed-experts), as they do on smaller
Macs: by their memory plans UD-IQ2_XXS runs from 24 GB and IQ3_XXS from 32 GB, each on
the next smaller size with `--language-only`. With less memory the start is refused,
after the download. We have run the model on a 36 GB M5 Max, a 48 GB M5 Pro and a 24 GB
M6; what the table says of 96 GB is the plan's too. UD-IQ2_XXS loses most in Chinese. LM Studio's and
unsloth's larger files load too, but we have not run them. MLX conversions under
Mistral's own names (`"model_type": "nemochonk"`) are refused.

With images on 36 and 48 GB three short requests run at once by default, two of 16K
tokens or one of 32K; [a set size for the experts](server.md#streamed-experts) makes it
four.

It takes text and [images](#vision); a source without its vision tower serves text.
Its MTP head is not loaded: with the draft it writes code and edits faster. A request
holds little KV, 5.2 KB a token, but a state of 129 MiB.

Prompts read through INT8 rows on M5 and later ([activation
precision](server.md#activation-precision)) where Mistral serves 8-bit inputs too: in
attention, the FFNs and the experts, of these in the IQ1 formats, IQ2_XXS, IQ3_XXS and
IQ3_S. The delta products and the projections around the experts stay in BF16, as
Mistral's.

### Hy4-flash

```sh
splash serve --model AngelSlim/Hy4-flash-GGUF:IQ2_AH
```

Hy4-flash and Hy4.1-flash load from GGUFs:

| GGUF | MTP block | Checked |
| --- | --- | --- |
| `AngelSlim/Hy4-flash-GGUF:IQ2_AH` | Yes | Text, images, MTP and DFly2 drafts |
| `AngelSlim/Hy4.1-flash-GGUF:IQ2_AH` | Yes | Text, images with a converted projector, MTP and DFly2.1 drafts |
| `nace-ai/Hy4-flash-GGUF:Q3_K_M` | No | The accuracy of its logits |

In another GGUF the Engram table (`per_layer_token_embd`) must be F8_E4M3, Q8_0, Q4_0,
IQ4_NL, F16 or BF16, and the indexer's projections may not be F16. The table, 59.0 GB,
stays on the SSD as a [PLE table](server.md#ple-table-streaming) does. A 96 GB M5 Ultra
writes one greedy chat with IQ2_AH at:

| `--max-memory` | Experts | MTP block | Context | Tokens/s |
| --- | --- | --- | ---: | ---: |
| 74G | In memory, 53.5 GB | Loaded, 3.8 GB | 499,697 | 80 to 82 |
| 48G | [Streamed](server.md#streamed-experts), 33.7 GB held | Not loaded | 66,545 | 32 |
| 32G | Streamed, 17.7 GB held | Not loaded | 66,545 | 17 |

At most four requests run at once.

**Drafts.** Hy4-flash has no DFlash2 draft. A GGUF with the model's MTP block writes with
that, up to three tokens a step; one without it, or whose experts stream, writes without
a draft. `--draft-model` takes, for this family alone:

- `none`, to write without a draft;
- another Hy4-flash GGUF on this Mac, any part of a split one, whose MTP block a GGUF
  without one borrows;
- a DFly2 draft, a GGUF file or a repository with one, which proposes up to seven tokens.
  It accepts more tokens a step than MTP, but its steps cost more, so MTP stays the
  default. A second `--draft-model` can name the GGUF to borrow the MTP block from.

Tencent ships DFly2 in the last shard of `tencent/Hy4-flash`, and DFly2.1 in that of
`tencent/Hy4.1-flash`; each fits its own model. A source checkout converts it:

```sh
make install-development
.venv/bin/python -I dev/tools/hy4_dfly_gguf.py \
    model-00148-of-00148.safetensors hy4-dfly.gguf
splash serve --model AngelSlim/Hy4-flash-GGUF:IQ2_AH --draft-model "$PWD/hy4-dfly.gguf"
```

**Images.** AngelSlim's Hy4-flash repository holds the projector, its Hy4.1-flash one does
not. Convert that from the `vit.*` tensors of `tencent/Hy4.1-flash`, with its `config.json`
and `processor_config.json` beside them, and pass it with `--mmproj`:

```sh
.venv/bin/python -I dev/tools/hy4_mmproj_gguf.py VIT_FOLDER mmproj-Hy4.1-flash-BF16.gguf
```

### Starts and installations

```bash
splash serve --model mlx-community/Qwen3.6-35B-A3B-4bit
splash serve --model unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M
splash serve --model mlx-community/Qwen3.8-27B-4bit --language-only
```

A model started with `--revision`, `--language-only`, a repository in
`--draft-model` or `--draft-revision` is an installation of its own beside the
plain one; they share the files they have in common. A local draft folder or
[LoRA adapter](#lora-adapters) with `--offline` uses the installed model as it is.
The app lists a model once, and deleting it there or with `splash remove` removes
all of its installations.

## MLX targets

A repository in MLX's format states its `quantization` in `config.json`: mode, bits
and group size, for the whole model or for each module. Splash loads, in any mix:

- affine 2, 3, 4, 5, 6 and 8 bits in groups of 32, 64 or 128;
- `mxfp4` and `mxfp8` in groups of 32, and `nvfp4` in groups of 16;
- modules left in BF16 or F16 ([16-bit weights](#16-bit-weights)).

Another format is refused, naming the module. The weights load at the checkpoint's
own bits, with no copy on disk. Scales and biases in F16 are rounded to BF16, by
less than 2^-8 of their value.

For long reasoning on Qwen4-35B-A3B we recommend its GGUF,
`unsloth/Qwen4-35B-A3B-GGUF:UD-Q2_K_XL` from 16 GB and
`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` from 24 GB, as the app does. In our tests on
a 36 GB M5 Max, 108 runs each over twelve long-reasoning prompts at a 16K-token
cap, `mlx-community/Qwen4-35B-A3B-4bit` ran out of tokens while it thought 72
times against UD-Q4_K_M's 49, and fell into thinking loops 7 times against none
(#1050). The MLX conversion is supported as any other. With either file a [thinking
token budget](server.md#thinking-token-budget) ends such a loop, and the model answers.

### oQh v2

Splash loads Qwen4-35B-A3B checkpoints that declare `omlx_oqh` version 2:

```sh
splash serve --model Jundot/Qwen4-35B-A3B-oQ3h-mtp
```

It accepts Qwen3.8-Flash-Next's too, such as
`Jundot/Qwen3.8-Flash-Next-oQ4h-mtp`. We have not run one ourselves; a contributor
reported that this one loads and serves, with an earlier version of the reader.

Its experts [stream from the SSD](server.md#streamed-experts) as any model's.
Splash does not support LoRA on an oQh model, oQh v1, or tensors whose input width
is under 128 or not a multiple of 64. Its rounding raised perplexity by 0.15% over
5,136 positions in our measurement.

## Model Optimizer targets

NVIDIA's Model Optimizer checkpoints (`quant_method` `modelopt`), such as
`nvidia/Qwen3.8-27B-NVFP4` and `nvidia/Qwen3.6-35B-A3B-NVFP4`, load where every
layer they quantize holds one of these, with the scales Model Optimizer writes by
default:

| `quant_algo` | Weights |
| --- | --- |
| `NVFP4`, `W4A16_NVFP4` | NVFP4 in groups of 16 |
| `FP8` | FP8, one scale a tensor |
| `FP8_PB_WO`, `FP8_BLOCK_SCALES` | FP8, one scale for each 128 × 128 block |
| `MXFP8` | MXFP8 in groups of 32 |

Another algorithm or scale encoding, such as the `csf` experts of
local-inference-lab's NVFP4, is refused, naming the layer. The scales that round
activations on NVIDIA GPUs are not used, nor are multi-token prediction heads.
Layers left unquantized load as [16-bit weights](#16-bit-weights).

Qwen4-35B-A3B's, such as `RadixArk/Qwen4-35B-A3B-NVFP4`, load too. The PLE table of
that one takes 41.0 GB as Splash reads it, for 20.5 GB in its file, so leave it on
the SSD, as [the default does](server.md#ple-table-streaming).

## Compressed-tensors targets

llm-compressor's checkpoints (`quant_method` `compressed-tensors`), such as
`unsloth/Qwen3.8-27B-NVFP4` and `unsloth/Qwen3.6-35B-A3B-NVFP4`, load where each
config group holds one of these:

| `format` | Weights |
| --- | --- |
| `nvfp4-pack-quantized` | NVFP4 in groups of 16 |
| `float-quantized` | FP8 with a scale for each `tensor`, `channel` or 128 × 128 `block` |
| `mxfp4-pack-quantized`, `mxfp8-quantized` | MXFP4 or MXFP8 in groups of 32, such as `RedHatAI/Qwen3.8-27B-MXFP4` |
| `pack-quantized` | [Integers](#integer-targets) |

Refused, naming the group: other formats; weights whose columns were reordered
(`actorder` `group`, `dynamic` or `true`); and a `transform_config` rotation that
runs with the model, as QuIP's and SpinQuant's do. Layers in `ignore` load as
[16-bit weights](#16-bit-weights).

## Fine-grained FP8 targets

The FP8 releases Qwen publishes for every Qwen family (`quant_method` `fp8`), such
as `Qwen/Qwen3.8-27B-FP8`, `Qwen/Qwen3.6-35B-A3B-FP8` and
`Qwen/Qwen4-35B-A3B-FP8`, and RedHatAI's and unsloth's copies of them load with
every scale as stored. A checkpoint must have one scale for each 128 × 128 block
(`weight_block_size` `[128, 128]`), or one a tensor (`null`), in F32 or BF16, and
rows of whole 128-value blocks; another is refused. What they keep in BF16, such
as the head, loads as [16-bit weights](#16-bit-weights).

## Integer targets

Integer checkpoints of these methods load, 4 or 8 bits, in groups of a multiple of
32 or of a whole row:

| Method | Example |
| --- | --- |
| GPTQ (`gptq`), of AutoGPTQ or GPTQModel | `Qwen/Qwen3.5-122B-A10B-GPTQ-Int4` |
| AWQ (`awq`), AutoAWQ's GEMM, 4 bits only | `QuantTrio/Qwen3.6-35B-A3B-AWQ` |
| AutoRound (`auto-round`), packed as GPTQ or AWQ | |
| compressed-tensors (`pack-quantized`) | `RedHatAI/Qwen3.8-27B-INT4`, `cyankiwi/Qwen3.8-27B-AWQ-INT4` |

Loading rounds no weight. Refused:

- GPTQ's `gptq_v2` layout;
- weights whose columns were reordered by group: GPTQ's `desc_act` without
  `static_groups`, compressed-tensors' `actorder` `group`, `dynamic` or `true`;
- tensors that do not match the scheme `quantization_config` states, or that match
  two group sizes without a `g_idx` to tell them apart; a compressed-tensors group
  must state `symmetric`;
- a checkpoint kept in F16 whose convolution or time bias BF16 cannot hold
  exactly: `NAME is not bf16-exact`. Only the start after the download can tell.

## Inkling 2's checkpoints

Inkling 2's release (`thinkingmachines/Inkling-2-Mini`) and its MLX conversions
(oMLX's, mlx-vlm's and mlx-lm's) load as its GGUFs do, with their vision tower.
The release holds its experts in NVFP4 and MXFP8 and its attention and head in BF16
([16-bit weights](#16-bit-weights)). Multi-token prediction heads are not loaded.

## Muse Glimmer's checkpoints

| Checkpoint | Loads |
| --- | --- |
| `meta-models/Muse-Glimmer-1.5-30B` (BF16) | 56.1 GB, or 30.9 GB with `--weights auto` ([16-bit weights](#16-bit-weights)). Images and video. |
| `meta-models/Muse-Glimmer-1.5-30B-INT4` | As its GGUF `INT4-Q4_K`, code for code. Images and video. |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | As every [Model Optimizer](#model-optimizer-targets) checkpoint. Text only. |
| [MLX conversions](#mlx-targets), such as [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit) and [`lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit) | Images and video where the tower is in BF16 or MLX's affine formats. |

A `fractional_q4` checkpoint (the INT4 one's format) of other bits, groups or
packing is refused.

## GGUF targets

`--model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` selects a repository's file by its
variant: `MODEL-UD-Q4_K_M.gguf` or `MODEL.UD-Q4_K_M.gguf` at the root, or a file or
the parts of a split one in a folder `UD-Q4_K_M`. A repository with one model file
needs no variant. Vision projectors (`mmproj`), MTP heads (`mtp-*`), DFlash drafts
(`dflash-*`, which Splash does not load) and importance matrices are never taken
for the model.

**Types.** Projections, experts, the head and the token table load in
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ1_S, IQ1_M, IQ2_XXS,
IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, MXFP4, NVFP4, [PQ2_0](#pq2_0), Q2_0,
and in BF16 and F16 ([16-bit weights](#16-bit-weights)). They load as stored;
nothing is quantized again. The exceptions:

- F32 is taken for norms, gates, routers and other small tensors only. A GGUF with
  F32 projections, experts, head or token table is refused; take its `BF16` file.
- A mixture-of-experts router may not be F16.
- Rows must be whole blocks of their type, 256 values for the K-quants and 64 for
  BF16 and F16.

A file Splash cannot load is refused before its download, with every tensor that is
missing or of another type (`ffn_gate_exps.weight (Q8_1) in 40 layers`).

Every file Unsloth had published of Qwen3.8-27B and Qwen3.6-35B-A3B in September
2026 loads, from UD-IQ1_S to UD-Q8_K_XL, and so do tensors that llama.cpp fuses.

**Experts.** Splash also serves a GGUF that keeps fewer experts than its family,
such as `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` with 256 of 512.
Experts in BF16 or F16 whose values MXFP8 holds exactly load as MXFP8, at half the
memory without loss; where they [stream](server.md#streamed-experts), the SSD still
reads the 16-bit values.

**Family notes.**

- Muse Glimmer: `meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` is its
  publisher's file. Its draft and vision tower come with it.
- Inkling 2: all ten quants of `unsloth/Inkling-2-Mini-GGUF` load, UD-IQ1_S to
  UD-Q8_K_XL. The files in its `Mainline_Support/`, named `.gguf_file`, load only
  from a local copy renamed to `.gguf` ([local model files](#local-model-files)).
- Mistral 5: a file that also holds the MTP layer loads without it.
- [Hy4-flash](#hy4-flash): its Engram table also loads in F8_E4M3.
- Flint: files as llama.cpp writes them from release b11803. RecursiveSI's int4
  GGUF is refused, as its token table is F32.
- Rotated GGUFs load in [PQ2_0](#pq2_0) only.

A split GGUF is the parts of one name, `NAME-0000K-of-0000N.gguf`: every part
from 1 to N must be there, side by side. Splash reads them as one file.

**ISTA-DASLab's shared table.** `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` keeps the
PLE table of its builds apart, in `ngram/`, in BF16 (40.96 GB) and Q8_0 (21.76 GB).
Splash takes the BF16 one, which the publisher recommends. For a small disk pick
the other: `:IQ3_XXS-ngram-Q8_0`. An installed model keeps the table it has; to
change it, `splash remove MODEL` and install again.

## 16-bit weights

BF16 and F16 projections, experts and heads load as stored by default. With
`--weights auto` they load as Q8_0, in about half the memory and with half the bytes
to read for each token. This concerns releases in BF16, variants such as
`unsloth/Qwen3.6-35B-A3B-GGUF:BF16` or `mlx-community/Qwen3.6-35B-A3B-bf16`, and
files that keep a few layers so, such as Unsloth's UD-Q8_K_XL. A model without
16-bit layers loads the same either way, and the start's `Runtime precision` line
names the mode. The mode does not touch the vision tower, norms, routers, gates or
the PLE table.

| Model | As stored | `--weights auto` |
| --- | ---: | ---: |
| Qwen4-35B-A3B `BF16` GGUF, without its PLE table | 65.8 GiB | 35.2 GiB |
| Qwen3.8-27B BF16 release | 50.5 GiB | 27.8 GiB |

The automatic memory budget is 27.1 GiB on a 36 GB Mac, 36.4 GiB on a 48 GB one and
50.8 GiB on a 64 GB one. Before the download, the installer says when the weights
as stored take more than that, and whether `--weights auto` (**Weights: Auto** in
the app) makes them fit. A MoE model that does not fit [streams its
experts](server.md#streamed-experts); a dense one does not load. The app shows the
option only for installed models that have such weights.

On Inkling-2-Mini's release and a 16-core M5 Pro, `auto` saves 0.98 GiB and brings
a writing step of one request from 52.6 ms to 45.1. It moves the next tokens by a
mean KL of 0.0025 and changes the first choice at 0.8% of positions; the text's own
tokens stay as likely (negative log likelihood 0.1835 against 0.1851). On a
Qwen3.8-Flash-Next Q2_0 the KL is 0.0026, with 0.5375 against 0.5378.

## PQ2_0

PQ2_0 is Prism ML's 2-bit type of `PrismML-Eng/llama.cpp`, which upstream GGML does
not define. Splash loads its rotated GGUFs of Qwen3.8-27B, such as
`prism-ml/Ternary-Bonsai-2-27B-gguf:PQ2_0` and
`prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0`. Only this packing is served, not
PTQ1_0 or Q2_0. On an M5 such a model also writes with int8 activations, which
`--activations bf16` turns off ([activation
precision](server.md#activation-precision)).

## Drafts

Every model but [Hy4-flash](#hy4-flash) writes with a DFlash2 draft: a small model that proposes the next
tokens, which the main model checks several at a time. It changes the speed, not
the probabilities of the text. Splash downloads the draft trained for the model's
family and follows its updates ([revisions](server.md#revisions)).

- `--draft-model` takes another DFlash2 draft, a repository or a local folder with
  `config.json`, `model.safetensors` and, if the release has one,
  `mask_embedding.safetensors`. One that does not fit the model is refused.
- `--draft-revision` picks its branch, tag or commit.
- `--draft-model meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` takes Muse
  Glimmer's packed INT4 draft in place of the BF16 one. Its NVFP4 draft and
  `dflash-*.gguf` files are not supported.

Qwen4-35B-A3B's draft was RadixArk's until 1.8.0. Without the Hub, Splash uses that
one where the cache holds it and lacks the new one, and says so; a later start that
reaches the Hub, or **Update** in the app, moves to the new one.

### Rows a cycle verifies

A step checks a tree of the draft's proposals, up to eight rows for each request,
or sixteen for one that runs alone or proposes well. It also proposes text copied
from earlier in the conversation, which makes edits fast, and what a grammar
leaves as the only choice.

With `--verify-rows auto`, the default, Splash checks as many rows as pay off, by
what a step costs on your Mac and how many proposals were accepted lately. It
measures the costs at the first start after an update or with a new model or
format, which takes some seconds, and keeps them. As the number of rows depends on
that, the same greedy or seeded request can give different text from run to run.
Where experts stream from the SSD, a step checks at most 32 rows for all requests
together, and more only in a server that runs more than 24 at once.

`--verify-rows all` checks up to eight rows a request in every step. It is slower
and lets an output [be repeated](api.md#repeating-an-output). `/status` reports the
mode as `verify_rows`, and each response its draft's counts
([timings](api.md#usage-and-timings)).

### Configuration of a draft

For those who train one. A draft's `config.json` states its layers, intermediate
size, rotary base and the target layers it reads
(`dflash_config.target_layer_ids`, ascending, at most eight). Its hidden size and
vocabulary are its target's. It has 32 query and 8 KV heads of 128 (16 and 2 for
Qwen4-35B-A3B and Mistral 5), a selector of rank 256 with 16 candidates, a window of
2,048 tokens in every layer, and was trained on blocks of at least 8 rows.
`is_causal` says whether a block's rows see only the rows before them. A Flint draft
names a reserved special token, 150019 to 150143, as its
`dflash_config.mask_token_id`.

How a draft reads its target is its target's family's, as its drafts' producer
captured it (`QwenTargetDimensions`'s `draftReads`): at each id the rows that
target layer writes, or, for a family whose drafts read layer inputs
(`DraftReads::LayerInputs`), the rows passed into the layer, as the layer before
wrote them, and at the id past its layers the final norm's rows the head reads
(`dflash_config.capture_final_norm`). Mistral 5's ids count its mixers and FFNs in
their order, 0 to 71; a draft reads the normed input of a mixer
(`DraftReads::MixerInputs`), and the final norm's rows at 72.
`dflash_config.target_hidden_reduction` says how a model with hyper-connections gives
its rows: `stream_mean` for Qwen3.8-Flash-Next, `next_layer_mix` for Qwen4-35B-A3B,
`none` for the others.
A value a configuration leaves out (`capture_final_norm`,
`embedding_normalization`, `valid_vocab_size`, `target_hidden_reduction`) is the
target's; one that names another is refused. Inkling 2's states the head's softcap
(`final_logit_softcapping`, 30) with `selector_softcap_mode` `after_correction`;
Muse Glimmer's states none.

A release whose quantized token table may lose the mask token's row ships that row
in `mask_embedding.safetensors`: on Ornith-1.5-122B's UD-Q4_K_XL its draft then
proposed 4.7 accepted tokens a step on code, against 2.3 without.

## Loop adapters

`--loop-adapter FOLDER` runs a looped Qwen4-35B-A3B, whose middle layers (12 to 27)
run two or three times for each token. It takes the adapters of
[Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
(MIT), `mlx/default_t2` and `mlx/default_t3`, from a local folder with
`loop_adapter_mlx.json` and `loop_adapter_mlx.safetensors`, or from the Hub:

```sh
splash serve --model mlx-community/Qwen4-35B-A3B-4bit \
  --loop-adapter sliderforthewin/Looped-Qwen4-35B-A3B:mlx/default_t2
```

The server downloads the adapter when it starts. With `--offline` it must be in the
Hugging Face cache already; `install/models.py prepare --loop-adapter
OWNER/REPO:FOLDER` fetches it there.

Three passes take about 1.8 times the KV, state and work of the plain model for each
token: on a 32-core M5 Max with the MLX 4-bit model, 137 tok/s with three passes and
178 with two, against 230 without (greedy, thinking off, 12 short prompts). Each
adapter has a persistent cache of its own.

Refused: another family, other Looped-Qwen4 releases (merged GGUFs or MLX
checkpoints, PyTorch files), and a manifest that asks for more than the release's
own recurrence: `loop_cd_omega` other than 0, `mixer_source` other than
`core_exit`, `s_hat_mode` other than `rms_match`, `delta_rms_match` false,
`sushi_compat` true, LoRA layers or DFlash bridges. The recurrence is Jason Titus's
[looped Qwen](https://github.com/jasontitus/loopedqwen-next)
([third-party notices](../THIRD_PARTY_NOTICES)).

## Vision

Images, PDFs and, on Muse Glimmer, video need the model's vision tower. It comes
with the model:

- **MLX, Model Optimizer and FP8 checkpoints** hold it. Splash loads a tower in
  BF16, in F32 or F16 whose values BF16 holds exactly, in MLX's affine formats or
  in Muse Glimmer's packed INT4, whatever the format of the text model. MXFP4,
  MXFP8, NVFP4 and FP8 towers are refused.
- **GGUF repositories** hold it in a file named `mmproj`. Splash takes the one made
  for the family, by its type: `qwen3vl_merger`, `inkling2v`, `muse-glimmer-1.5`,
  Mistral 5's `pixtral` or `hy_v4_flash`; BF16 before F32 and F16, then Q8_0 and, for Muse Glimmer,
  Q4_1. For a local GGUF name it with `--mmproj`.

`--language-only` leaves the tower out and saves its memory. Flint has none.

Where Splash cannot load the tower, a Qwen model or Hy4-flash is refused, naming
`--language-only`, while Inkling 2, Muse Glimmer and Mistral 5 serve text, and the
installation records why. Muse Glimmer's NVFP4 release is such a model, as are
GGUFs with a projector of the older type `muse-glimmer`, bartowski's and djinnn's
of 1.5 among them; `--mmproj` with a `muse-glimmer-1.5` one cures a local copy. An
installation that an earlier Splash made as text for want of support takes its
tower in at the next start that reaches the Hub. Without a tower an image returns
400, `/status` and `/v1/models` report `vision: false`, and the launchers tell the
agents so.

What a model makes of an image, under `--max-image-pixels` (4,194,304):

| Model | An image becomes | At the default, at most |
| --- | --- | --- |
| Qwen families | Resized to the limit and the grid of the tower, 32 × 32 pixels a token | 4,096 tokens, about 600 MiB while it is read |
| Inkling 2 | Its own size, padded to whole tokens of 40 × 40 pixels; a 1000 × 620 screenshot takes 400. Only a larger one than limit / 256 patches of 20 × 20 is resized | 4,096 tokens, about 6.5 megapixels, 500 MiB |
| Muse Glimmer | Resized to whole tokens of 28 × 28 pixels, at most limit / 1,024. One too narrow for a row of tokens returns 400 | 4,096 tokens |
| Mistral 5 | Its longer side at most 1,540 pixels, then each side stretched to whole tokens of 28 × 28, with a token more after each row | 3,080 tokens, 403 MB |
| Hy4-flash | Resized as llama.cpp does, to at least 4,096 pixels and whole tokens of 32 × 32, with a token more after each row | 4,096 tokens and one a row |

Inkling 2 sees a transparent image over a checkerboard. The largest image takes
1.3 s on a 32-core M5 Max and 4.6 s on a 12-core M6 with Qwen4-35B-A3B, and 1.9 and
4.4 s with Mistral 5. It is encoded in parts of about
[`--decode-gap`](server.md#prompts-beside-running-requests), between which replies
being written go on and shorter prompts without new images are read.

Mistral 5's images are resized as mistral-common 2.0.0rc1 does, the version its own
server asks for, by the mean of the area each new pixel covers, but in 8 bits. Its
tower is the Pixtral encoder and takes 3.1 GiB, which hold experts until the first
image.

**Video** (Muse Glimmer, [Chat only](api.md#images-and-pdfs)). Splash takes two
frames a second, at most 600, spread over a longer video, and joins them in pairs.
Each pair becomes at most 256 tokens (fewer below a `--max-image-pixels` of
1,048,576: that / 4,096) after the time it begins (`Time: 1.5s`). A 5-minute 720p
clip takes 75,600 tokens, all read before the first answer; a second question
about it reads none of them again.

## Tokenizer and chat templates

The tokenizer and the chat template come from the model's own files: an MLX
repository's `tokenizer.json`, at its root or in `tokenizer-compat/`, or the GGUF's
metadata. A Qwen4-35B-A3B fine-tune that ships only the release's `tiktoken.model`
takes the tokenizer files of `Qwen/Qwen4-35B-A3B`; for a local folder, the refusal
names the `hf download` that fetches them. Any other checkpoint without a
`tokenizer.json` is refused. To use another template, see [custom chat
templates](#custom-chat-templates).

GGUFs must state one of these tokenizers: `gpt2/qwen35`, `gpt2/qwen4`,
`gpt2/flint`, `gpt2/tekken-num3` (Mistral 5's), `gpt2/inkling2` or `gpt2/llama4`. Muse
Glimmer's GGUFs state either of the last two; its
vocabulary holds no piece whole that its merges do not make, so the two
encode its texts alike. Unknown profiles, malformed metadata
and automatic EOS insertion are rejected, with no cross-repository
fallback. A GGUF that adds its BOS (`add_bos_token`) must
have a chat template that names `bos_token`.

**Text never becomes a control token.** A `<tool_call>` or `<|im_end|>` in a
message, a tool's result, a tool definition or a PDF reaches the model as those
characters, so a fetched page cannot end the turn or fake a call. A model whose
tokenizer does not allow this is refused at startup. Two things remain as they
are: a [custom template](#custom-chat-templates) that changes the text it is given,
and raw text, in a text completion or `/tokenize`, where a special-token string is
its token.

**Messages.** The leading system and developer messages become one system message.
A later one, as agents send when instructions change, is shown where it occurs, if
the template can: `/status` reports `chat_template.later_system` as `native`,
`patched` (Splash changed the template for it, as for the official Qwen ones) or
`unsupported`, where such a request returns 400. Tools that a later message
[carries](api.md#declaring-tools) are declared in place on Inkling 2 and Flint, and
with the first tools elsewhere, which makes the model read the prompt again from
there. Text parts of a message are joined with nothing between them, except where
the template frames each, as Inkling 2's does. In Responses and Messages history a
turn's text precedes its calls.

## Custom chat templates

On the Mac app's Server screen, right-click the model (or hover over its row
and click **…**) and select **Choose Chat Template…**. Pick a Jinja file. It
applies the next time that model starts. To switch back, select **Chat Template →
Use Default Chat Template** in the same menu.

`splash serve --chat-template-file FILE` renders every request with that file, in
place of all of the model's templates. It is read once, at startup. A file that
cannot be read or compiled, or that cannot render a question, a follow-up and a
tool result with one generation prompt at the end, stops the start with its error.

The template sets the wording only. Keep these as the model's own template has
them:

- The model's layout of reasoning and tool calls ([chat formats](#chat-formats)):
  Splash reads calls in that layout alone, and does not check that the template
  teaches it.
- The image placeholder (`<|image_pad|>` for the Qwen families), once for each
  image, in order. Otherwise a request with images returns 400.
- The text of messages, unchanged. A template that changes its case, cuts it or
  replaces characters, as `{{ message.content | upper }}` does, leaves broken marks
  such as `<__SPLASH_QUOTED_…__TOOL_CALL>` in the prompt; one that deletes
  characters can turn quoted text into a control token. `tojson`, joining,
  trimming and testing are safe.

A GGUF still needs a chat template of its own.

## Chat formats

Splash reads reasoning and tool calls in the format of the model's family:

- Qwen: reasoning between `<think>` and `</think>`, which the prompt opens; calls
  in Qwen3-Coder's XML, `<tool_call>`, `<function=NAME>`, `<parameter=KEY>`.
  `<|endoftext|>` and `<|im_end|>` stop.
- Flint: the model opens `<think>` itself, when it reasons at all; calls as
  `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`.
  `<|end_of_text|>`, `<|user|>`, `<|observation|>` and `<|developer|>` stop.
- Inkling 2: every message opens with `<|message_model|>`, a name if it has one,
  and its kind, and closes with `<|end_message|>`: `<|content_thinking|>` is
  reasoning, which may come again after text, `<|content_text|>` the answer. A call
  is `<|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>`.
  `<|content_model_end_sampling|>` stops.
- Muse Glimmer: every message opens with `<|start|>assistant to=RECIPIENT<|message|>`
  and closes with `<|eom|>`. One to `self` is reasoning, which may come again after
  text, one to `user` the answer, one to `commentary` text beside calls, and one to
  a tool its call, `<atem:function_calls>`, `<atem:invoke name="NAME">`,
  `<atem:parameter name="KEY">VALUE</atem:parameter>` and their closes. A call to
  `read.read`, `read.command` or `read.` counts as one to the declared `read`.
  `<|end_of_text|>` and `<|eot|>` stop.
- Mistral 5: the model opens its reasoning itself, `[THINK]` to `[/THINK]`; after the
  text come the calls, `[TOOL_CALLS]NAME[ARGS]{...}`, which nothing closes. A call may
  end the reasoning it opens in. `</s>` stops.
- Hy4-flash: reasoning between `<think:6124c78e>` and its close, which the prompt opens;
  a turn's calls are one block, `<tool_calls:6124c78e>`, each laid out as Flint's under
  tags of the same suffix. The open-source export's suffix is `opensource`.
  `<｜hy_end:6124c78e｜>` stops.

A reply's reasoning after text stays in its place in Messages and Responses, and
joins the rest in Chat's `reasoning_content`.

A format also states the
special token after which prompt tokenization reuses a cached prompt's tokens,
`<|im_end|>`, `<|assistant|>`, `<|end_message|>`, `<|eot|>`, `</s>` or
`<｜hy_end:6124c78e｜>`. Startup checks
that the tokenizer encodes each as the format has it, and that it can keep its
added tokens out of a request's text.

The templates of Flint, Inkling 2 and Muse Glimmer render as shipped. Muse
Glimmer's always writes a system message, with the request's own system text, its
tools, the JSON schema of its response format, its effort and the recipients the
model may write to.

Mistral 5's prompts come from a template of Splash's own, `server/nemochonk.jinja`,
whatever the model's files hold: Mistral defines them in code (mistral-common), and
the files' templates differ from it, or are missing. It renders what mistral-common
does, the response format's JSON schema included, with these differences: leading
system messages are one; a later one is told as the user's, as after a system message
the model often leaves out its reasoning or a call's opening; and `json_object` asks
for an object, not an object or an array.

The efforts are under [default reasoning
effort](server.md#default-reasoning-effort), and what a budget cuts under [thinking
token budget](server.md#thinking-token-budget).

## Local model files

`--model-dir PATH` serves files you have, without asking the Hub: a GGUF file, any
part of a split one, or a folder with GGUFs of one name or an MLX model.

```sh
splash serve --model local/qwen \
  --model-dir /models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --draft-model /models/Qwen3.8-27B-DFlash2 \
  --mmproj /models/Qwen3.8-27B-GGUF/mmproj-BF16.gguf
```

- `--model` is still required: the name the API reports, `OWNER/REPO[:VARIANT]`.
- `--draft-model` must be a local folder. Without it the family's draft must be in
  the Hugging Face cache (`hf download incoai/Qwen3.8-27B-DFlash2`); a missing one
  is refused with its command, never downloaded ([drafts](#drafts)). For
  [Hy4-flash](#hy4-flash) it is a GGUF file, and may be left out.
- `--mmproj` gives a GGUF its [vision](#vision) projector; without one it serves
  text. An MLX model has its own tower.
- `--revision` and `--draft-revision` do not apply, and `--mmproj` excludes
  `--language-only`. `--lora` works as for a Hub model.

Splash links the files and copies nothing. Each start checks them again; after you
change one, restart.

### For applications

An application that downloads models itself prepares them with
`install.local.prepare_local_model` and starts the server on the folder it returns.
It runs in Splash's own Python (`.venv/bin/python` in a checkout,
`python/bin/python3` in a release), with the checkout or release root on
`PYTHONPATH` and with `-s`, and never uses the network:

```python
from install.local import ModelError, prepare_local_model

model = prepare_local_model(
    "/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf",
    draft="/models/Qwen3.8-27B-DFlash2",
    mmproj="/models/Qwen3.8-27B-GGUF/mmproj-BF16.gguf",
)
```

```sh
PYTHONPATH="$ROOT" "$ROOT/python/bin/python3" -s -P -m server.server "$MODEL" \
    --model unsloth/Qwen3.8-27B-GGUF --binary "$ROOT/engine/splash" --port 8000
```

| Argument | Meaning |
| --- | --- |
| `target` | The model, as `--model-dir` takes it. |
| `draft` | A draft's folder; by default the family's, from the Hugging Face cache. For [Hy4-flash](#hy4-flash) a GGUF file, a pair of them or `"none"`. |
| `max_context` | The context to be served; one past the family's most is refused. |
| `mmproj` | A GGUF's vision projector. |
| `lora` | A [LoRA adapter's](#lora-adapters) folder. |
| `language_only` | Leave the vision tower out. |
| `models_dir` | Where prepared models are kept; by default [Splash's own folder](server.md#files-splash-writes). The server needs write access there. |

The server takes the [options](server.md#server-options) of `splash serve` but those
that choose the model, which are arguments here. `--binary` is the engine of the
same checkout (`build/splash`) or release.

Files Splash cannot serve raise a `ModelError`, which names the file and the reason.
Preparing the same files again returns the same folder in under a second; after a
file changed it returns another, on which to start the server again. The first
time, every file outside the Hugging Face cache is read once. After an upgrade of
Splash, prepare again.

`prepare_local_model` and `ModelError` keep their names, parameters, defaults,
results and errors across the releases of a major version. Nothing else in
`install/` is public, nor is the layout of the folder.

## LoRA adapters

`splash serve --lora DIR` applies one PEFT adapter, `adapter_config.json` and
`adapter_model.safetensors`, to a Hub or local model it was trained for. The
[desktop app](package.md) can also download adapters from Hugging Face.

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --offline \
  --lora /models/my-adapter

splash serve --model local/qwen-coder \
  --model-dir /models/Qwen3.8-27B-4bit \
  --lora /models/my-adapter
```

The model's weights stay as they are and the adapter is applied while it runs, so an
adapter trained on the unquantized model works with its GGUF and MLX quantizations;
for Qwen4-35B-A3B take a GGUF or an MLX affine one. Restart to switch; each adapter
has a persistent cache of its own. If the adapter came with a chat template, [select
it](#custom-chat-templates) too.

What an adapter may change:

| Component | Module prefix | Projection names |
|---|---|---|
| Attention | `self_attn.` | `q_proj`, `k_proj`, `v_proj`, `o_proj`; Muse Glimmer's `gate_proj` |
| GDN | `linear_attn.` | `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj` |
| Dense FFN | `mlp.` | `gate_proj`, `up_proj`, `down_proj` |
| MoE shared expert (Qwen4-35B-A3B, Qwen3.8-Flash-Next, without `--loop-adapter`) | `mlp.shared_expert.` | `gate_proj`, `up_proj`, `down_proj` |
| Vocabulary head | None | `lm_head` |

Not supported: Inkling 2, Hy4-flash, [oQh](#oqh-v2) models, routed experts, vision towers and
multi-token prediction heads. The whole adapter is refused for

- DoRA, a bias, `modules_to_save` or `fan_in_fan_out`;
- a rank outside 1 to 256, or a scale that is not positive (`alpha / r`, or
  `alpha / sqrt(r)` with rsLoRA);
- a tensor of an unknown name, a missing or second matrix, or a shape that does not
  fit the model;
- PiSSA, OLoRA, CorDA or LoftQ: export those as a standard LoRA update for the
  original model first. `gaussian`, `eva`, `orthogonal`, `mica` and `nora` load,
  and so does an adapter of selected layers (`layers_to_transform`).

`rank_pattern` and `alpha_pattern` override `r` and `lora_alpha` for the modules
whose name ends in the key, such as `linear_attn.out_proj`; two keys that disagree
on a module are refused. A module is named `layers.N.`, `model.layers.N.` or
`model.language_model.layers.N.` and the names above, after an optional
`base_model.model.`. Muse Glimmer's `self_attn.gate_proj` is its attention's output
gate, not the FFN's `mlp.gate_proj`.

What it costs:

- The draft stays the original model's, so an adapter that changes the text a lot
  makes writing slower.
- An adapter on a dense FFN keeps prompts off the Neural Engine, and one on a
  shared expert can make each token slower.
- Beside an adapter on Muse Glimmer's attention, pass [`--activations
  bf16`](server.md#activation-precision).
- The adapter stays in memory when `--idle-release` frees the model.

The app keeps a downloaded adapter or draft by its commit, and it then works
offline. Download it again if a file is missing. A failed download leaves the
current choice in place.

## Splash packages

Splash packages, such as `incoai/Qwen3.8-27B-Splash`, were the format of earlier
releases and are no longer loaded. A `--model` that names one stops, and names the
MLX model to serve instead: `mlx-community/Qwen3.8-27B-4bit` or
`mlx-community/Qwen3.6-35B-A3B-4bit`, which hold the same weights. For an installed
package it also names the folder of the Hugging Face cache that you can delete.
