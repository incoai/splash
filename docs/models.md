# Models

## Upstream model loading

### The check before a download

A target is identified by its own configuration: an MLX `config.json`, or the
one `gguf.model_config` derives from the selected GGUF's header, read with a
few HTTP range requests. Before any weight file is downloaded, the installer
runs the engine's own check on it, `model-check` (`build/splash model-check`
in a checkout, `engine/splash model-check` in a packaged installation), which
holds it to the rules every start applies to the installation
(`inspectSourceConfiguration` in `ModelDescriptor.mm`) and names the family
it describes.

The check also takes the headers of the target's files, which the installer
copies as it reads them, and plans the target from them as every start plans it:
a GGUF's (`gguf::planImages`), its metadata (sizes, RoPE base, dimensions and
scaling, RMS epsilon, GDN sizes, FFN widths, experts and a family's arrays) and
each tensor's presence, type and shape; a safetensors checkpoint's, each of its
target shards' 8-byte length and JSON header, one HTTP range request of its
first 64 KiB (a second for a longer header), eight shards at a time
(`upstream.safetensors_headers`; 3.6 s for the 131 of
`Qwen/Qwen3.8-Flash-Next`), every tensor the family's images read by name, dtype
and shape (`safetensorsTargetPlan`, of a `SafetensorsCheckpoint` of headers
alone). Of a checkpoint's values the plan reads none: what they decide at a
start (whether its norms are stored as their multipliers or 1 below them, a
table's scale of 1, an MLX NVFP4 expert's global scales) the start reads, as it
reads a 16-bit expert's values to tell whether they are MXFP8's.

The target's text configuration is checked before its vision tower (a GGUF's
projector, an MLX target's processor and the shards holding its tower) and the
tower's configuration, so a model of no family Splash serves is told so whatever
its tower, and the check runs again with the draft's `config.json` once the
family's draft is chosen.

A model the engine refuses is refused with its reason, and no weight file is
downloaded for it: a checkpoint lacking a tensor the images read, or holding one
of a type or shape they do not, as `safetensors weights this build cannot load:
missing source tensor: NAME` (or `source tensor type or shape does not match:
NAME`). So is an MLX vision tower quantized otherwise than in MLX's affine
formats (`VisionPreparation.cpp`), whose names keep its modules' scales; its
values are checked once its files have downloaded ([Vision](#vision)) and at
every load.

### Families

`families.FAMILIES` names the draft trained for each family (incoai's, but
Muse Glimmer's, its publisher's own,
`meta-models/Muse-Glimmer-1.5-30B-assistant`;
`incoai/Qwen4-35B-A3B-DFlash2` is a fine-tune of RadixArk's
`RadixArk/Qwen4-35B-A3B-Dflash2`); repository names and model-card `base_model`
fields play no part. Families of one model type, Qwen3.6-35B-A3B and
Qwen3.5-122B-A10B (`qwen3_5_moe_text`, GGUF `qwen35moe`), are told apart by
their sizes, and a fine-tune of either, such as Ornith-1.5-35B-A3B or
Ornith-1.5-122B, is its family; so are Qwen3.8-Flash-Next and Qwen4-35B-A3B, of
one architecture (GGUF `qwen4exp`; `qwen4_exp_text` and `qwen4_moe_text`
checkpoints).

A layout type (`Qwen3_8.hpp`, `Qwen3_6Moe.hpp`, `Qwen4Exp.hpp`, `Flint.hpp`,
`Inkling2Loop.hpp`, `MuseGlimmer.hpp` in `runtime/model/`) is an architecture,
whose code its families share, and each family is a value of it in one list,
`model::kFamilies` (`ModelDescriptor.hpp`): another size of an architecture is
one more value there, built by the constructor from a `QwenHybridLayout` its
layout type gains with its second family (as `Qwen3_6MoeLayout`'s builds
`kQwen3_5_122BLayout`), its draft in `families.FAMILIES`, and, for a GDN or
attention shape no family had, its kernel instances (of bf16 norms only where a
family of it loads safetensors) and a row of the compiled shapes in
`ops/GDN.cpp` or `ops/PagedAttention.cpp`. The kernel tests take every family's
shapes from that list (`dev/tests/engine/TestFamilies.hpp`).

A Qwen config holds its text model under `text_config`; Flint's is flat, its
keys at the top level, which the check reads only for a model type whose configs
are flat (a layout type's `flatConfig`). A `text_config` that names no model
type is its checkpoint's text model, of the config's own model type with `_text`
after it (as every family's checkpoints name theirs, `inkling2_loop_text` of
`inkling2_loop`), and Inkling 2's `vision_config` without a model type or
`text_hidden_size` its checkpoint's tower, projecting into its text model's
width: so `ddalcu/Inkling-2-Mini-MLX-8bit`, whose sub-configs name neither,
loads.

Flint loads from a GGUF or an MLX checkpoint, and its configuration is held to
Flint's values key by key (its widths, router, window, `layer_types`,
`no_rope_layer_indices`, `mlp_only_layers` and `eos_token_id`; `softmax_type`,
`rope_theta` and the rest where it states them).

### Inkling 2

Inkling 2's layout states the dimensions the shared runtime runs on as the
layers a step runs, one per layer application (48: its 24 weight layers, the
loop's twelve three times), and keeps its weight layers, its loop and the
mapping of an application to its weight layer in its own members
(`Inkling2LoopSchedule`); its layers attend through relative attention, not
the shared attention, in the two variants its layout states, a full layer's
and a sliding layer's (a layout's `relativeAttention`, none for a family of
the shared attention): its target plans them, the start warms their kernels
and the kernel tests take them from it, and the tests' shared-attention
shapes leave it out.

It is served up to 1,010,000 tokens, below its own window of 1,048,576, which is
Splash's serving ceiling, the native window Qwen4-35B-A3B and Hy4-flash serve
whole. It loads from a GGUF or from its release's checkpoint or an MLX conversion of it
([Inkling 2's checkpoints](#inkling-2s-checkpoints)); its configuration, under
`text_config`, is held to its values key by key (its weight layers, its own
window at `model_max_length`, `unpadded_vocab_size`, `local_layer_ids`,
`loop_config`, its experts' width; the relative bias, clips, softcaps, routing
and the rest where it states them), its clip and log-scaling alpha as F32
values. Its vocabulary keeps no mask token: its draft reads its last unused
special token, `<|unused_200056|>` ([Drafts](#drafts)).

### Muse Glimmer 1.5

Muse Glimmer 1.5 (model type `muse_glimmer_text`, GGUF `muse-glimmer`) is an
architecture of its own, as Inkling 2 is: its layout, weights and loader in
`MuseGlimmer.hpp`, its GGUF plan in `MuseGlimmerGguf.cpp`, its checkpoints'
in `MuseGlimmerSafetensors.cpp` and its target, with its own layer loop, in
`MuseGlimmerTarget.hpp`; with the other families it shares operators and
kernels, the runtime's dimensions (`QwenHybridLayout`, of no GDN layers) and
the Qwen target's attention mixer and head, as they are.

Its 52 layers all attend, 32 query heads over 2 KV heads of 128 with an output
gate: three of every four, 39, over a sliding window of the 2,048 keys that end
at a row, rotated by RoPE over whole heads, and every fourth, 13, over every key
without RoPE. Each sublayer's output passes a norm of its own before it adds to
the residual, which Splash holds in fp32
(`QwenTargetDimensions::residualElement`): each such norm adds to it unrounded,
and only the rows its projections and its draft read are rounded to bf16. Its
token rows pass a norm without weights, and its logits take a multiplier and
then a softcap of 20.

It is served up to its native window, 1,048,576 tokens, as Qwen4-35B-A3B is: its
full layers have no RoPE to stretch ([memory and
context](server.md#memory-and-context)). It loads from a GGUF ([GGUF
targets](#gguf-targets)) or from its publisher's checkpoints and their MLX
conversions ([Muse Glimmer's checkpoints](#muse-glimmers-checkpoints)).

Its configuration, under `text_config` (its release's `config.json`, or the one
the installer derives from its GGUF), is held to its values key by key: its
sizes, FFN width, window, `layer_types` and `eos_token_id` (its two stop tokens,
200001 and 200008, as its generation config states them, or one of them, as its
`config.json` states the first), and where it states them each layer's RoPE base
(`layer_rope_theta`, 0 on its full layers), its norms' and post norms' epsilons
(`rms_norm_eps` 1e-5, `post_norm_eps` 1e-8), its queries' scale
(`qk_scale_factor` 3.87) and its logits' multiplier (`output_multiplier`), each
as its F32 value, and its softcap, activation, bias-free attention and untied
head. Its drafts' mask token is one of its reserved special tokens, 201818
([Drafts](#drafts)).

Its prefill splits each FFN with the Neural Engine as Qwen3.8-27B's does, the
FFN's post norm running where the two parts join ([Neural Engine
prefill](internals.md#neural-engine-prefill)). On a 36 GB M5 Max, running its
publisher's GGUF with its draft under INT8 KV and `--activations auto`, a decode
cycle cost what one of Qwen3.8-27B's (`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`) did,
47 to 49 ms at one lane. A [LoRA adapter](#lora-adapters) applies to its
attention's projections, its output gate's among them, its FFN's and its head.

### Starts and installations

An MLX target must declare `quantization` in `config.json` in formats it loads
([MLX targets](#mlx-targets)). Every start checks the configuration again.
Remote Python code is not loaded.

```bash
splash serve --model mlx-community/Qwen3.6-35B-A3B-4bit
splash serve --model unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M
splash serve --model mlx-community/Qwen3.8-27B-4bit --language-only
```

A model ID with `--revision`, `--language-only`, a draft repository in
`--draft-model` or `--draft-revision` has a separate installation. With
`--offline`, a local draft directory or [LoRA adapter](#lora-adapters)
can reuse the installed target without replacing it. A full installation
can also serve text only with these overrides. The app downloads and
updates a model with Text only on as its `--language-only` installation, and
lists the model installed so alone as it lists one installed without it;
deleting it in the app removes every installation of the model.

## MLX targets

A safetensors target's config names its quantization: MLX's `quantization`
object (below), or a transformers `quantization_config` of a `quant_method`
the images load, `modelopt` ([Model Optimizer
targets](#model-optimizer-targets)), `compressed-tensors`
([Compressed-tensors targets](#compressed-tensors-targets)), `fp8`
([Fine-grained FP8 targets](#fine-grained-fp8-targets)), `gptq`, `awq` or
`auto-round` ([Integer targets](#integer-targets)), one list in the engine
(`kQuantizationMethods`, `ModelDescriptor.mm`) that both the check and its
refusal of any other method (`bitsandbytes`, `hqq`, ...) read, by name. A
config that states neither, or states `null`, is a checkpoint of unquantized
weights, as each family's release and MLX's bf16 conversions are: its
projections, experts and head load as [16-bit weights](#16-bit-weights) and
its other tensors as an MLX target's unquantized ones do, each by the dtype
its header gives it; a config's `dtype` or `torch_dtype`, which Qwen's
releases state in `text_config` and Flint's at the top, plays no part.

An MLX target's `quantization` gives a mode, bits and group size, and may give
a module its own, as mlx-lm writes it; a module's entry wins, and its mode
defaults to affine. The engine loads affine 2, 3, 4, 5, 6 or 8 bits in groups
of 32, 64 or 128, mxfp4 and mxfp8 (4 and 8 bits in groups of 32) and nvfp4 (4
bits in groups of 16), mixed in any way across modules, and refuses any other
format, naming the module. A projection, an expert or the head the checkpoint
holds unquantized (an entry `false`, as mlx-lm writes for a module it leaves
so), in BF16 or F16, loads as a GGUF's BF16 and F16 projections do ([16-bit
weights](#16-bit-weights)): as stored by default, or with `--weights auto` as Q8_0; with `--weights original`
as its 16-bit values as stored, in the 16-bit form of 64-element blocks where
its rows are not whole 256-value blocks; rows that are not whole 64-value
blocks are refused, naming the module and its width. Experts whose 16-bit
values are exactly MXFP8's load as MXFP8 instead, losslessly, as a GGUF's do. The router, the shared-expert gate, GDN alpha and
beta and the token table load unquantized as stored, an F32 router or message
gate of BF16's values as BF16 ([GGUF targets](#gguf-targets)). An affine weight is
`s * q + z` for its group's bf16 `.scales` and `.biases` and its code `q`,
packed little-endian in `.weight`'s 32-bit words at every width; F16 scales
and biases, which MLX writes where it quantized F16 weights
(`ukisai/Swift-Qwen4-35B-A3B-MLX-4bit`'s), load rounded to the nearest bf16,
as the checkpoint with them cast to BF16 loads, each moved by less than 2^-8
of itself; an mxfp4 weight is an E2M1 code times
its group's power of two, a uint8 scale, which is GGUF's MXFP4; an mxfp8 weight
is an E4M3 value, a byte of `.weight`, times its group's power of two, the
same scale; an nvfp4 weight is an E2M1 code times its 16 elements' E4M3 scale,
a uint8, and the global scale its module holds where its converter kept
NVIDIA's (MLX's `global_scale` over the 6 × 448 MLX's dequantization divides
it by, or Model Optimizer's `weight_scale_2`), which is NVFP4 with that tensor
scale, 1 without one, in every family's checkpoints; an experts module holds
one per expert, its experts' scales. Rows of a
multiple of 64 inputs but not of 256 take NVFP4's 64-element form, as a
GGUF's do ([GGUF targets](#gguf-targets)).

An MLX target loads into the `MDGG0001` images a GGUF target's do
(`SafetensorsTargetLoader`, [Weight loading](internals.md#weight-loading)):
each quantized tensor in the format mlx-lm infers from its tensors, an affine
`af<bits>g<group>` format of `runtime/metal/abi/QuantFormat.h`, MXFP4, MXFP8
or NVFP4, at the checkpoint's bits per weight (NVFP4's at 4.625, its tensor scale
stored once per 256 weights); projections and experts as block planes, a
quantized token table as native rows and an unquantized one as its bf16 rows.
The MoE router keeps its format too, a quantized one as native rows, an
unquantized one as its bf16 or F32 rows, which the float projection runs
([Kernels](internals.md#kernels)). The MoE selection reads the shared-expert gate in F32,
so it loads as the F32 values of its quantization, and so do GDN alpha and
beta unless both are in one format. A Qwen hybrid's norms stay bf16 (Flint's
widen to the F32 its kernels are compiled for) and the GDN value heads in
MLX's grouped order. A checkpoint's names are mlx-vlm's (`language_model.model.*`,
as the Qwen releases') or mlx-lm's (`model.*` and `lm_head`, as
`mlx-community/flint-mixed-3-4bit`'s), told apart by where its token table is.
The order of an image's sections is stated once for both containers, with each
section's GGUF tensor and checkpoint module (`QwenHybridSections.hpp`; Inkling
2's and Muse Glimmer's families list theirs, [Inkling 2's
checkpoints](#inkling-2s-checkpoints)), and planned by the container's Builder
(`GgufImage.cpp`, `SafetensorsImage.cpp`).
Flint's sinks (`self_attn.softmax_offset`) widen to the F32 its GGUF holds, its
leading layers' FFN is dense and its shared expert, two routed experts wide and
ungated, runs as two slices.

For long reasoning on Qwen4-35B-A3B we recommend its GGUF, and the app
suggests it on every Mac it suggests Qwen4-35B-A3B on:
`unsloth/Qwen4-35B-A3B-GGUF:UD-Q2_K_XL` from 16 GB and
`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` from 24 GB
(`install/suggested-models.tsv` lists it before the MLX conversion, for the
same memory). In our tests on a 36 GB M5 Max, 108 runs each of UD-Q4_K_M and
the MLX conversion over twelve long-reasoning prompts at a 16K-token cap,
`mlx-community/Qwen4-35B-A3B-4bit`, which quantizes every linear layer to
4-bit affine in groups of 64, attention and GDN included, ran out of tokens
with its thinking open 72 times against the GGUF's 49 and fell into
verbatim thinking loops 7 times against none (#1050); on the GGUF Splash
loops no more than llama.cpp. The MLX conversion is supported and serves as
any other.

### oQh v2

Splash reads Qwen4-35B-A3B checkpoints that declare `omlx_oqh` version 2. Use
the Hugging Face repository directly, without converting the weights.

```sh
splash serve --model Jundot/Qwen4-35B-A3B-oQ3h-mtp
```

It accepts Qwen3.8-Flash-Next's too, such as
`Jundot/Qwen3.8-Flash-Next-oQ4h-mtp`. We have not run one on our own hardware
yet; a contributor reported that this one loads and serves, with an earlier
version of the reader.

Splash uses its usual DFlash2 draft. Its Metal kernels read the packed
trellis weights alongside ordinary MLX layers. Routed experts can
[stream from disk](server.md#streamed-experts) under the usual
`--expert-memory` settings. The shared expert stays in memory. PLE table
streaming is independent. Splash does not support LoRA on an oQh base,
oQh v1 checkpoints, or oQh tensors whose input width is not a multiple of 64
of at least 128.

An oQh projection rotates its input, and Splash rounds the rotated
activations to BF16, keeping a BF16 low part as well where the output is
fp32. In our measurement that rounding raised perplexity by 0.15% over 5,136
positions.

## Model Optimizer targets

NVIDIA's Model Optimizer checkpoints (`quantization_config` with
`quant_method` `modelopt`), such as `nvidia/Qwen3.8-27B-NVFP4` and
`nvidia/Qwen3.6-35B-A3B-NVFP4`, load as safetensors targets beside MLX's. Each
layer they quantize, by `quantized_layers` or else by `quant_algo` for every
layer the `ignore` patterns leave, must hold NVFP4 in groups of 16 (`NVFP4`,
`W4A16_NVFP4`), FP8 with one scale per tensor (`FP8`), FP8 with one scale
per 128 × 128 block (`FP8_PB_WO`, its `group_size` 128 where stated, or
`FP8_BLOCK_SCALES`, the name early Qwen3.8-Flash-Next checkpoints give it,
which load as [fine-grained FP8 targets](#fine-grained-fp8-targets) do) or
MXFP8 in groups of 32 (`MXFP8`), with the scales Model Optimizer writes by
default (a layer of another `weight_scale_encoding`, such as
local-inference-lab's `csf` NVFP4 experts, is refused); any other algorithm
is refused before any weight download, naming the layer, and a projection or
the head they leave unquantized loads as an MLX target's does ([16-bit
weights](#16-bit-weights)). An
NVFP4 weight is `g * e4m3 * e2m1`: its
E2M1 code (two per byte of `.weight`, U8), its 16 elements' E4M3 scale
(`.weight_scale`, F8_E4M3) and the tensor's FP32 `.weight_scale_2`; an FP8
weight is `g * e4m3`, its E4M3 value (`.weight`, F8_E4M3) and the tensor's
FP32 `.weight_scale`; an MXFP8 weight is `2^(e - 127) * e4m3`, its E4M3 value
(`.weight`) and its 32 values' E8M0 exponent (`.weight_scale`, U8 `[rows,
columns / 32]`), which load as MLX's mxfp8 of the same bytes does, the same
native rows bit for bit. The kernels read them weights-only, as NVFP4 and FP8 rows
of `runtime/metal/abi/QuantFormat.h` whose meta unit holds `g` beside the
E4M3 scales, so every kernel decodes them through the format table alone;
FP8 rows of a multiple of 128 inputs but not of 256 take FP8's form of
128-element blocks (`fp8128`, a `g` per 128 values), as NVFP4's take its
64-element one. `.input_scale` and the KV cache quantization, which scale activations on
NVIDIA GPUs, play no part. The checkpoints keep transformers' module names:
`model.language_model.*`, `lm_head`, each routed expert a module
`mlp.experts.<e>` of its own (stacked into one tensor's planes, each expert
with its own `g`), and RMSNorm weights stored 1 below the weight the norm
multiplies by, which load as the F32 `1 + w` (the GDN's gated norm as stored,
widened to F32). Their unquantized tensors (GDN alpha and beta, the router,
the shared-expert gate, the bf16 token table) load as an MLX target's do, and
their MTP modules are not read.

Qwen4-35B-A3B's checkpoints in this layout, such as
`RadixArk/Qwen4-35B-A3B-NVFP4` (NVFP4 routed experts, everything else but
its PLE table left bf16), keep the architecture's own modules under
transformers' names as Qwen4's release does: the hyper-connection mixes with
their injection weights in `block_inject_weight`, the depthwise convolutions
(GDN and PLE) as `[channels, 1, taps]`, the same bytes as MLX's
`[channels, taps, 1]`, and the PLE hash's buffers beside its table. The QSA
indexer's `index_qk_proj`, which the indexer's float projection runs, loads
as its queries' and key's bf16 rows, as a GGUF's bf16 indexer does. The PLE
table is its 128 `split_ngram_parts` shards back to back
(`ngram_embedding.shard_<s>`, which mlx-vlm names `shards.<s>`), and
RadixArk's quantizes it as one FP8 layer: E4M3 values under one
`ngram_embedding.weight_scale` (0.005126953125). Its rows of 128 values are
no whole 256-value FP8 block, so the table loads as the bf16 rows of `g *
e4m3`, the values the gather of FP8 rows would round them to, built from the
checkpoint's bytes as they load or stream: 41.0 GB of rows for its 20.5 GB of
FP8, which `splash serve` streams from the SSD by default ([PLE table
streaming](server.md#ple-table-streaming)).
A table of quantized modules, whose rows the gather reads as stored, takes a
`weight_scale` of 1 alone.

## Compressed-tensors targets

llm-compressor's checkpoints (`quantization_config` with `quant_method`
`compressed-tensors`), such as `unsloth/Qwen3.8-27B-NVFP4` and
`unsloth/Qwen3.6-35B-A3B-NVFP4`, load as Model Optimizer's do. Each config
group's weights must be NVFP4 (`nvfp4-pack-quantized`: float 4-bit by
`tensor_group` in groups of 16), FP8 (`float-quantized`: float 8-bit by
`channel`, `tensor` or `block` of `block_structure` `[128, 128]`, as
llm-compressor's `FP8_BLOCK` scheme writes it), MXFP4 or MXFP8
(`mxfp4-pack-quantized`, `mxfp8-quantized`: float 4- or 8-bit by `group` in
groups of 32, such as `RedHatAI/Qwen3.8-27B-MXFP4` and intel-ai's AutoRound
MXFP8 releases) or integers (`pack-quantized`, [below](#integer-targets)),
each the one its scheme names in a `mixed-precision` checkpoint whose groups
name no format, and in their stored column order (no `actorder` `group`, or
its aliases `dynamic` and `true`), floats symmetric; anything else is refused
before any weight download, naming the group. So is a `transform_config`
rotation (QuIP's, SpinQuant's) applied at inference, at a module's `input` or
`output` or attention's `q_attn` or `k_cache`; one at a weight's input or
output (`weight_input`, `weight_output`) is in the values stored. A projection
no group quantizes, or one an `ignore` entry names, such as the BF16 head of
RedHatAI's checkpoints, loads as an MLX target's does ([16-bit
weights](#16-bit-weights)). An
NVFP4
weight's codes are
`.weight_packed`, its `g` the reciprocal of the F32 `.weight_global_scale`;
an FP8 weight's F32 or BF16 `.weight_scale` is the tensor's `g` or, `[rows,
1]`, each row's, which that row's meta units hold, or, `[ceil(rows / 128),
columns / 128]`, each 128 × 128 block's, which loads as a [fine-grained FP8
target's](#fine-grained-fp8-targets) does. An MXFP4 weight's codes are
`.weight_packed` (U8, two a byte, the low nibble first) and an MXFP8 weight's
values `.weight` (F8_E4M3), each 32 under the U8 E8M0 exponent `e` of
`.weight_scale` (`2^(e - 127)`, compressed-tensors' `decompress_mx_scale`):
the bytes MLX's mxfp4 and mxfp8 hold, which they load as, bit for bit.

## Fine-grained FP8 targets

transformers' fine-grained FP8 checkpoints (`quantization_config` with
`quant_method` `fp8`), as Qwen publishes the FP8 releases of every Qwen family
(`Qwen/Qwen3.8-27B-FP8`, `Qwen/Qwen3.6-35B-A3B-FP8`, `Qwen/Qwen4-35B-A3B-FP8`,
...) and RedHatAI and unsloth copy them, load as Model Optimizer's do. Their
quantized weights are E4M3 values (`fmt` `e4m3` where stated) under one scale
per 128 × 128 block (`weight_block_size` `[128, 128]`, transformers' default;
`null` scales each tensor as a whole), F32 or BF16 multipliers of `scale_fmt`
`float` or `ue8m0` (powers of two, which those types hold exactly; the
F8_E8M0 grids transformers itself saves for `ue8m0` are a dtype Splash
refuses); any other block size or value or scale format is refused before any
weight download, and `activation_scheme` plays no part. A weight is `g * e4m3`
for its E4M3 value (`.weight`, F8_E4M3) and the scale of its block,
`.weight_scale_inv` `[ceil(rows / 128), columns / 128]` (F32 in
Qwen4-35B-A3B-FP8's experts, BF16 in the others), as llama.cpp's converter
(`dequant_simple`) and the block FP8 kernels of vLLM and SGLang read it: row
`r`'s value in column `c` takes the scale of block `(r / 128, c / 128)`, a
module's last block of rows only part of one (transformers' `Fp8Dequantize`
reads a grid of whole blocks alike). Such rows load as FP8's form of
128-element blocks (`fp8128`, 8.25 bits a weight), whose meta unit, four groups
wide, holds the `g` of its 128 values, so the kernels read every scale of a row
exactly, as stored, and the decode, prefill, MoE and gather tiles run it
through the format table as they run FP8 (the Apple9 register tile at rows of
a multiple of 256 inputs, the staged tile otherwise, as Qwen3.8-Flash-Next's
expert down projections of 640). The checkpoints keep transformers' module
names, each routed expert a module of its own, and
leave `modules_to_not_convert` (the head, the token table, GDN alpha and beta,
the router and shared-expert gate, the vision tower, and in Qwen4-35B-A3B and
Qwen3.8-Flash-Next every projection but the experts') in BF16, which loads as
an MLX target's 16-bit weights do ([16-bit weights](#16-bit-weights)). Qwen4's
FP8 PLE table, E4M3 under one `ngram_embedding.weight_scale`, and
Qwen3.8-Flash-Next-FP8's, of rows of 160 values, load as RadixArk's does
([Model Optimizer targets](#model-optimizer-targets)). A checkpoint whose rows
are not whole 128-value blocks is refused, naming the module.

## Integer targets

The integer checkpoints of GPTQ (`quant_method` `gptq`: AutoGPTQ's and
GPTQModel's, such as `Qwen/Qwen3.5-122B-A10B-GPTQ-Int4`), AWQ (`awq`:
AutoAWQ's GEMM, such as `QuantTrio/Qwen3.6-35B-A3B-AWQ`), AutoRound
(`auto-round`, packed as GPTQ's or AWQ's) and compressed-tensors
(`pack-quantized`, such as `RedHatAI/Qwen3.8-27B-INT4` and
`cyankiwi/Qwen3.8-27B-AWQ-INT4`) load as safetensors targets beside MLX's.
Their weights are `s * (q - z)`: a b-bit code `q`, 4 or 8 bits (AWQ's 4
alone), and its group's F16 or BF16 scale `s` and integer zero point `z`, in
groups of a multiple of 32 columns or of a whole row. They load in the zero-point formats
of `runtime/metal/abi/QuantFormat.h` (`zp<b>g<32, 64 or 128>`, the largest
group that divides both the row width and the checkpoint's group size): the
codes in the planes the MLX affine formats of their width use, and per group
a meta unit of `s`'s FP32 value, which holds any F16 or BF16 scale exactly,
with `z` in its low 9 bits, which are zero in it. The kernels compute `s * q
- s * z` in FP32, exactly, so a weight is its method's own value but for the
one rounding to half every format takes in the staged tiles; MLX's affine
meta (bf16 `s` and bias `-s * z`) holds neither an F16 scale nor most such
biases. Each layout as its method stores it (`IntegerLayout` in
`runtime/model/GgufImage.hpp`): compressed-tensors' `.weight_packed` `[rows,
columns b / 32]` (I32, codes along a row from the low bits, signed values
stored `2^(b-1)` above), `.weight_scale` `[rows, groups]` and, unless
symmetric (`z` then `2^(b-1)`), `.weight_zero_point` `[rows b / 32, groups]`;
GPTQ's `.qweight` `[columns b / 32, rows]`, `.scales` `[groups, rows]` and
`.qzeros` `[groups, rows b / 32]` use the v1 layout (`gptq_v2` is refused).
For GPTQ with `sym: true`, the zero point is always `2^(b-1)`. Otherwise
the v1 zero point is the packed value plus one. AWQ's `.qweight`
`[columns, rows b / 32]` and `.qzeros` in AWQ's order of a word's eight
codes, beside GPTQ's `.scales`. A `g_idx` (GPTQ's, compressed-tensors'
`.weight_g_idx`) whose groups each keep their columns together loads in the
order it gives the groups; one of act-order groups, whose columns the
weight's groups would need permuted (GPTQ's `desc_act` without
`static_groups`, compressed-tensors' `actorder` `group`, `dynamic` or `true`),
is refused, by the config before any download and by the loader otherwise. A
module's integer packing, bit width, number of scales and presence of zero
points must agree with a scheme in `quantization_config`. A compressed-tensors
integer group must state `symmetric`. A literal module name in its targets or
in AutoRound's `extra_config` selects that module's settings. For patterns and
GPTQModel's `dynamic`, Splash checks which declared packings fit the tensors.
A row has `ceil(columns / group_size)` groups. For example, both 128 and 160
give four groups over 512 columns. If both sizes fit, the checkpoint must
supply a `g_idx` to tell the groups apart. Missing or conflicting integer
packings are refused. A module left unquantized loads as
an MLX target's does ([16-bit weights](#16-bit-weights)). The codes stored
along a weight's columns (GPTQ, AWQ) are read as whole rows of their tensor,
every row of a repack chunk at once, and a streamed expert's a whole expert
a read. Many of these checkpoints keep their
unquantized tensors in F16 (AutoAWQ casts a model to F16; cyankiwi's
Qwen3.6-35B-A3B-AWQ-4bit): a transformers checkpoint's F16 or F32 norms load
as their F32 `1 + w` (its gated norm as the F32 value), its GDN convolution
and time bias as the bf16 values the kernels read, which each F16 value must
equal exactly (a cast of the release's bf16 does) or the load is refused, its
router, gates, GDN alpha and beta and float segments as the F32 values they
equal, its token table as stored, and its F16 projections and head as any
16-bit projection does ([16-bit weights](#16-bit-weights)). Loading never
rounds a weight, and a header names a tensor's type but not its values: the
installer's check of the headers takes such a checkpoint, and one whose F16
convolution or time bias holds a value bf16 does not (cast from F32, or
trained in F16) is refused by the start that loads it, once downloaded,
naming the tensor (`NAME is not bf16-exact`).

## Inkling 2's checkpoints

Inkling 2's release (`thinkingmachines/Inkling-2-Mini`, `model.llm.*`) and its
MLX conversions load into the images of its GGUFs
(`Inkling2LoopSafetensors.cpp`): each section its GGUF plan lays out
(`Inkling2LoopSections.hpp`) is read from the tensors a checkpoint names for
it, by the release's names or by those of its converters, which are aliases of
them: oMLX's (`model.*`, a sliding layer's queries, keys, values, relative
scores, gate and sinks fused into one `in_proj`, a full layer's queries,
relative scores, gate and sinks into its `q_proj` and its taps' projections
into its `k_proj` and `v_proj`, a loop layer's message gates transposed in two
tensors), mlx-vlm's (`model.language_model.*`) and mlx-lm's
(`language_model.model.*`, its experts' gate and up apart), told apart by the
token table's name. The release's routed experts are NVFP4 in layers 0-19, U8
codes and F8_E4M3 scales per 16 (`<module>_weight`, `_weight_scale`), each
expert's global scale its F32 `_weight_amax` over the
`_weight_outer_scale_denominator` (2688, `hf_quant_config.json`'s
`amax_denominator`), as llama.cpp's converter divides them into its GGUFs'
`.scale`, and MXFP8 in layers 20-23, F8_E4M3 values with a U8 E8M0 exponent per
32; their gate and up rows are interleaved, a row each, which the planner
takes as two windows of each row pair (oMLX's `w13` and mlx-vlm's
`gate_up_proj` keep them so). A conversion keeps those codes: nvfp4 experts with
MLX's `global_scale` (the release's amax) or mlx-lm's `weight_scale_2` (its
quotient), mxfp8 ones as they are ([MLX targets](#mlx-targets)). The release's
attention projections and head are BF16 and load as an MLX target's
unquantized projections do, as stored by default and as Q8_0 under `--weights auto` ([16-bit
weights](#16-bit-weights)), its token table as its bf16 rows, its routers as
their BF16 rows. A full layer's static
convolution taps (`static_w`) and the relative bias
(`rel_logits_proj.proj`) are stored transposed, the taps last first, and the
release keeps its loop layers' message queries in two lists of every loop
layer's (`middle_cycle_cross_pass_queries`, its q and FFN rows, and
`_kv_queries`, its k and v rows), its block mix queries in lists of every
layer's (`attn_res.attn_queries`, `mlp_queries`). A loop layer's message
gates load as stored, F32 or BF16, an F32 one of BF16's values as BF16
([GGUF targets](#gguf-targets)). The gates' kernels take a call's gates (its
q, k and v gates, or its FFN gate) in one format, so a call that mixes the
two has its BF16 rows widened to F32, exactly: mlx-vlm's conversions keep a
gate's down projection BF16 and its forget and gain F32, of the release's
BF16 values, so all of them load as BF16. A checkpoint's MTP head is not loaded;
its vision tower is ([Vision](#vision)). Where a checkpoint and a GGUF hold
the same values, the images are the same bytes (`gguf-preparation`).

## Muse Glimmer's checkpoints

Muse Glimmer's release (`meta-models/Muse-Glimmer-1.5-30B`, BF16), its Model
Optimizer checkpoint (`-NVFP4`), its packed INT4 checkpoint (`-INT4`) and
MLX conversions of them load into the images of its GGUFs
(`MuseGlimmerSafetensors.cpp`): each section its GGUF plan lays out
(`MuseGlimmerSections.hpp`) is read from the tensors a checkpoint names for
it, by the names its release gives them (`model.language_model.*`,
`lm_head`) or by those of its MLX conversions (`language_model.model.*`,
with the head under `language_model.lm_head` or an affine `lm_head`).
A checkpoint holds the model as its code reads it, where its GGUFs' converter
writes it otherwise ([GGUF targets](#gguf-targets)): each head's query and key
rows half-split, as the image holds them, so the plan reads them in no other
order; the queries' output gate a projection of its own,
`self_attn.gate_proj`, whose rows the image holds after every head's
queries; the weights `w` of its four layer norms, which multiply by `1 + w`
and load as the F32 `1 + w` the model's code computes; no q or k norm
weights, as those norms have none, the image holding the queries' scale,
3.87, as the q norm's weights beside a k norm of 1s; and the final norm's
weights as its GGUFs hold them, which the image holds times the logits'
multiplier. The release's projections and head are BF16 and load as an MLX
target's unquantized projections do ([16-bit weights](#16-bit-weights)): as
stored by default, and as Q8_0 under `--weights auto`; the engine's model
check plans 56.1 GB of its images for the one and 30.9 GB for the other.

Its Model Optimizer checkpoint (`quant_algo` `MIXED_PRECISION`) holds every
projection, the head and the token table in NVFP4 groups of 16 (its FFN
`NVFP4`, its attention, head and table `W4A16_NVFP4`), which load as every
Model Optimizer checkpoint's NVFP4 does ([Model Optimizer
targets](#model-optimizer-targets)), weights-only, its `input_scale` unread;
its head and token table load as native NVFP4 rows.

Its packed INT4 checkpoint (`quant_method` `fractional_q4`) stores each
projection, the head and the token table as 4-bit codes, two a byte
(`.weight_packed`, the low nibble the even column), and per 256 columns an F16
scale `s` (`.weight_scale`) and fractional zero point `o` (`.weight_offset`),
each value `(code + o) s`. Its GGUF holds the same codes as Q4_K, so the
checkpoint loads as Q4_K, no other format: preparation builds each group's block
as that GGUF's converter does (`RowOrigin::Fractional`), `d` the scale `s`,
every sub-block's 6-bit scale 1, and its 6-bit min `m`, of 1 to 63, the one
whose `dmin m` comes nearest `-s o` for `dmin` the F16 nearest `-s o / m`. Codes
and scales are the checkpoint's exactly; the min term `s o`, of up to 22
significant bits, rounds to the 17 of `dmin m`, which the token table keeps. The
projections and the head of either file hold `s` and `o` instead, 4 bytes a
block where Q4_K's header takes 16 (`GGUF_FMT_Q4K_UNIFORM`): `o` is the F16
nearest `-dmin m / d`, which is the checkpoint's own wherever `dmin m` is within
2^-12 of `-s o`, half an F16's least step, as it is in all 108.8 million blocks
of its GGUF. A plan takes these planes where four blocks it reads of each Q4_K
tensor have this form; the load checks that every block has one scale and one
min, and at one that differs plans the file again with Q4_K's headers. Read
whole, every projection, the head and the token table it loads into (3,625,600
rows, 15.67 GB) were the rows of its GGUF's images byte for byte, and only the
layer norms differed: its GGUF holds their `1 + w` rounded to bf16. A checkpoint
of another bit width, group or packing of `fractional_q4` is refused before any
download.

[MLX affine conversions](#mlx-targets) can use different formats for
`q_proj` and `gate_proj`. The output head must use one name for all its
tensors. F16 norm vectors, as stored by Locals in its 4-bit conversion
with groups of 128, widen directly to F32.

The BF16 and packed INT4 checkpoints serve images and video from
`model.vision_tower.*`, `model.vision_adapter.*` and
`model.vision_projection.weight`. An MLX conversion with the same BF16
tower, such as [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit),
also works with or without the `model.` prefix. So does one that quantizes
the tower in MLX's affine formats, such as
[`lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit),
whose tower holds the values of Meta's INT4 one. The quantization
of the text model does not determine the format of the tower.
The NVFP4 release serves text only. The installer records why and omits
shards holding only unsupported vision weights ([Vision](#vision)).

## GGUF targets

`--model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` selects the repository's GGUF
target for that variant (`upstream.select_gguf`). A target is a root-level
`.gguf` file (a lower-case extension, as the native loader requires), the
parts of a split GGUF at the root named by their model
(`MODEL-00001-of-0000N.gguf ...`, `upstream.root_targets`), or a folder's
GGUF: the parts of a split GGUF, as repositories publish files too large for
one (`VARIANT/MODEL-VARIANT-00001-of-0000N.gguf`), or one whole file
(`VARIANT/MODEL.VARIANT.gguf`, as DevQuasar publishes theirs;
`upstream.folder_targets`). Vision projectors (named `mmproj`), MTP heads
(`mtp-*.gguf`), DFlash drafts (`dflash-*.gguf`, which Splash does not load
from a GGUF, as `meta-models/Muse-Glimmer-1.5-30B-GGUF` and other
repositories of Muse Glimmer hold them beside its targets) and importance
matrices (`imatrix*.gguf`, `*-imatrix.gguf`
and `*.imatrix.gguf`) are never targets, at the root or in a folder
(`upstream.companion_named`), so a repository of an importance matrix alone
holds none. The variant names, in this order: the root target named with the
model name the root targets share, then `-UD-Q4_K_M`; the folder named
`UD-Q4_K_M`, in any case; the only root target whose name ends in
`-UD-Q4_K_M`, or, if none does, in `.UD-Q4_K_M` (as `:Q4_K_M` selects
mradermacher's `MODEL.Q4_K_M.gguf`), which the installer reports when the
repository holds several targets. A whole file
beside split parts of its name, such as their merge, is a target of its own,
which the name selects before the parts, by the variant or, as a repository's
or a local directory's only name, without one (`upstream.named_target`).
Before any weight download, the
engine's check plans the target from its header, which must list every tensor
the loader reads, of its shape and of a type it accepts for that tensor; one
error names each missing or unsupported tensor once, with the layers that
have it (`ffn_gate_exps.weight (Q8_1) in 40 layers`). The types it accepts:

- linears and experts: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q4_1,
  Q5_0, Q5_1, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS,
  IQ4_NL, MXFP4, NVFP4, PQ2_0, Q2_0, BF16 or F16, which load as stored by
  default and as Q8_0 under `--weights auto` ([16-bit
  weights](#16-bit-weights)); a tensor of a format of
  256-value blocks (the K-quants) whose rows are not whole blocks of it is
  refused by name; BF16 and F16 rows kept as stored that are not whole
  256-value blocks load in the type's form of 64-element blocks (below), and
  rows that are not whole 64-value blocks are refused by name and width;
- token embeddings: any of the linears' formats;
- norms: F32, BF16 or F16, loaded as the F32 values they hold;
- the MoE router: F32, BF16 or any of the linears' quantized formats (not
  F16), which the float projection runs as stored (an F32 one of BF16's
  values as BF16, below), a quantized one as its native rows (as an MLX
  target's quantized router loads);
- the shared-expert scalar gate and a hyper-connection mix's injection
  weights: F32, BF16 or any of the linears' formats, loaded as the F32 values
  they hold, every type but F32 and BF16 decoded on the GPU by its format's
  gather;
- the projections a family runs in fp32 (the Qwen4 families' QSA indexer
  projections, Inkling 2's message gates and sink projections): F32 or BF16
  as stored (an F32 one of BF16's values as BF16, below), or any of the
  linears' formats, loaded as the F32 values it
  holds (AtomicChat's Q8_0 and Q4_K/Q5_0 gates, the sink projections of
  lmstudio-community's and ggml-org's files in their queries' format); a
  call of Inkling 2's message gates that mixes BF16 with another format, as
  kaitchup's smallest quants keep some gates BF16 beside Q8_0 ones, has its
  BF16 gates widened to F32, exactly, as a checkpoint's are
  ([Inkling 2's checkpoints](#inkling-2s-checkpoints));
- the GDN convolution, decay and time-step bias: F32;
- GDN alpha and beta: each any of the linears' formats or F32. Two of one
  quantized type other than BF16 and F16 load as one segment of the GDN input
  projection in that format; a pair of BF16 or of F32 of BF16's values as one
  BF16 tensor (below); any other pair as one F32 tensor of the
  values each holds, every type but F32 decoded on the GPU by its format's
  gather (`gguf_embed_f32_<format>`), GGML's own F32 values. A BF16 or F16
  pair stays such a float segment: it reads the input unrotated, as Prism's
  BF16 alpha and beta need, and leaves the GDN input projection on Apple9's
  register tile, which takes no F16;
- Flint's attention sinks: F32, as llama.cpp writes them.

A hybrid layer's projections may come fused, each tensor the first part's
rows then the second's, as current llama.cpp writes them: `attn_qkv_gate`
(`attn_qkv` and `attn_gate`), `ssm_beta_alpha` (`ssm_beta` and `ssm_alpha`)
and a hyper-connection mix's `hc_*_down_inject` (`hc_*_down`, then the
injection rows `hc_*_inject`). The planner reads each part as a row range of
the fused tensor, of the types above for that part (the injection rows decode
to the F32 values they hold), which makes the image the separate tensors
make; a fused tensor beside one of its parts is refused as unused, and one of
another shape by name.

Flint's GGUFs (`flint`, as llama.cpp writes them from release b11803) differ
from Qwen's beyond their tensor types: every layer attends, its norm before the
FFN is `ffn_norm`, `leading_dense_block_count` leading layers have a dense FFN
and the others a MoE whose shared expert has no gate, and each layer carries
its attention sinks, `attn_sinks.weight`. Its derived configuration is flat,
as Flint's config.json is, and holds the keys of that file the header states
(`gguf.flint_text_config`): every size, the experts each token takes, the
router (`router_score_function` from `expert_gating_func`, `norm_topk_prob`),
`mlp_only_layers`, `sliding_window`, `layer_types` from
`attention.sliding_window_pattern`, `no_rope_layer_indices` from
`attention.rope_pattern`, and `eos_token_id` from
`tokenizer.ggml.eog_token_ids`, or, in a header without it (any but
unsloth's), the IDs of Flint's stop tokens in its vocabulary, each a control
token, one of them its EOS; the engine's check holds each to the family's,
and the header's layer patterns to them. The token table must be of a format:
RecursiveSI's int4 GGUF, whose table is F32, is refused before its download.

Inkling 2's GGUFs (`inkling2_loop`) state their head counts once per layer,
which every layer must share. Their derived configuration holds the text model
under `text_config`, as Inkling 2's config.json does, with the keys of that
`text_config` the header states (`gguf.inkling2_text_config`): every size, the
vocabulary padded to the token table's rows (`vocab_size`) and its tokens
(`unpadded_vocab_size`, which must be the tokenizer's), the relative bias
(`d_rel` from `attention.relative_length`, `rel_extent`), the full layers'
log scaling, the clips, `local_layer_ids` from
`attention.sliding_window_pattern` with the window and heads of those layers,
`sconv_kernel_size` from `shortconv.l_cache`, `n_layers_per_attn_res_block`
from `attn_res.block_size`, the logits' and the experts' softcaps
(`mlp_gate_softcap` and `mlp_up_softcap` from `activation.situ_beta` and
`situ_linear_beta`), the experts each token takes, their width and
`route_scale` from `expert_weights_scale`, and `loop_config` from the `loop`
keys; besides those, the sizes every family's configuration states
(`max_position_embeddings`, `num_experts`) and `eos_token_id`, which the
release states beside `text_config`. A float is the shortest decimal of the
header's float32 (`1e-06`), as the release writes it.
Unsloth's own layout of the same tensors (`inkling2`, the root files of
`unsloth/Inkling-2-Mini-GGUF`, which `--model
unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M` selects) states its layer counts, head
counts and sliding layers per layer application (48: the loop's layers once a
pass), its loop by `loop.core_start`, `loop.core_end` and `num_loops`, with no
`loop.varying`; it names a loop layer's message gates by the input they gate
(`loop_attn_`, `loop_k_`, `loop_v_` and `loop_mlp_` for llama.cpp's
`loop_q_ctrl_` to `loop_ffn_ctrl_`) and keeps every loop layer's message
queries in rows of two tensors of them all (`loop_res_query`, each layer's q
and FFN rows; `loop_kv_res_query`, its k and v rows). Its configuration is
derived by those keys (`num_hidden_layers` its weight layers, each layer's
values its first application's), and the engine plans it as the converter's,
into the same images (`Inkling2LoopGguf.cpp`). All ten of the repository's
quants load in either layout, from UD-IQ1_S to UD-Q8_K_XL (its BF16 experts
as MXFP8, below). The repository keeps the
converter's layout in `Mainline_Support/` with the extension `.gguf_file`,
which target selection does not read: such a file installs from a local copy
named `.gguf` ([Local model files](#local-model-files)). An installation of
one of the repository's quants holds its draft,
`incoai/Inkling-2-Mini-DFlash2` ([Drafts](#drafts)), and its vision tower, the
repository's `inkling2v` projector ([Vision](#vision)); a local copy takes a
projector with `--mmproj`. Inkling 2's decode captures a reply's state at
each page as the Qwen families' does, its convolutions' state folded at the
page ([Replay points and
checkpoints](internals.md#replay-points-and-checkpoints)), so a conversation's
next turn whose prompt renders the reply back resumes at the reply's last page
instead of prefilling the reply again.

Muse Glimmer's GGUFs (`muse-glimmer`, such as its publisher's
`meta-models/Muse-Glimmer-1.5-30B-GGUF`, whose
`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` holds the codes of its INT4 checkpoint
as Q4_K, every projection, its token table and its head, and its norms in
F32: [Muse Glimmer's checkpoints](#muse-glimmers-checkpoints)) derive a
configuration that holds the text model under `text_config`, as the
release's config.json does, with the keys of that `text_config` the header
states (`gguf.muse_glimmer_text_config`): every size, `intermediate_size`,
`rms_norm_eps`, `sliding_window`, `layer_types` from
`attention.sliding_window_pattern`, `output_multiplier` from `logit_scale`
and `final_logit_softcapping`, each float the shortest decimal of the
header's float32 (`0.19611613` for the release's 0.19611613513818404), and
`eos_token_id` from `tokenizer.ggml.eog_token_ids`, or, in a header without
it, as its publisher's is, its EOS and its EOT, 200001 and 200008, each a
control token. The header states no layer that rotates, no epsilon of the
post norms and no scale of the queries, which are the architecture's, so the
configuration states none of them either. The plan (`MuseGlimmerGguf.cpp`)
holds the header key by key to the layout: the sizes, heads and head widths,
the RMS epsilon (1e-5, as an F32), the window, a bool a layer for the layers
that slide, the RoPE base, and again for the sliding layers
(`rope.freq_base_swa`) and the rotated dimensions (128) where the header
states them, no RoPE scaling, and the logits' multiplier (`logit_scale`) and
softcap. The file stores three things otherwise than the kernels read them,
which the plan undoes as it lays out each layer's image, so that no kernel
reads the file's layout:

- The queries' projection and their output gate are two tensors, `attn_q`
  and `attn_gate`. The image holds them as one projection, the 128 rows of
  every query head and then the 128 gate rows of every head, as the kernels of its
  attention's geometry read them (`attentionGatesAfterQueries`), each tensor
  read whole: one tensor of the image where the two share a type, as in its
  publisher's GGUF, and the queries' and then the gates' where a
  quantization gave them two, as most of bartowski's files and several of
  Unsloth's do (`gguf::Section::gathered`). The attention's input projection
  then holds four segments, of up to four types, which the fused projection
  runs three at a time (`Projection::segmentView`): one dispatch more in each
  layer that holds them. Every row is the file's, none quantized again; a
  16-bit tensor takes the type `--weights` gives it, so F16 queries beside a
  Q8_0 gate load as one Q8_0 segment under `auto`.
- Its converter stored each head's rows of `attn_q` and `attn_k` with its
  RoPE pairs adjacent, rows 2j and 2j + 1 the pair j; the image holds them
  half-split, a head's first 64 rows the pairs' firsts and its last 64 their
  seconds, the pairs (j, j + 64) the kernels rotate
  (`gguf::RowOrder::pairedHeadRows`). Each row moves whole, as stored.
- The checkpoint's q and k norms have no weights, and its queries take a
  scale of 3.87 after theirs (`qk_scale_factor`): the converter writes the
  two norms' F32 weights, `attn_q_norm` all 3.87 and `attn_k_norm` all 1,
  which the shared q/k norm multiplies by, at an epsilon of 1e-5. A weight
  scales one element of a head, so the plan reads the two vectors in the
  order it reads the head's rows in, a weight a row
  (`gguf::Section::order`): a GGUF whose q or k norm's weights differ loads
  each beside the row it scales.

A layer's four norms (`attn_norm`, `post_attention_norm`, `ffn_norm`,
`post_ffw_norm`) store `1 + w`, the weight each multiplies by, which loads as
stored: its publisher's converter rounded it to bf16, where a checkpoint loads
the F32 sum. The final norm (`output_norm`) stores `w`, which loads times the
logits' multiplier, the F32 product rounded once (`Conversion::ScaledNorm`):
the head is linear, so its logits are then the multiplied ones, which the
softcap of 20 finishes as any softcapped head's (`ops::LogitFinish`). The
token rows' norm has no weights, and the head's image holds weights of 1 for
it, which no tensor holds (`Section::Kind::Ones`). Its publisher's,
Unsloth's and lmstudio-community's headers name the `inkling2` tokenizer
profile, and the other publishers' `llama4`, the GGUF converter's label of an
o200k tokenizer, which tokenizes this vocabulary alike ([Tokenizer and chat
templates](#tokenizer-and-chat-templates)); a header that inserts its BOS
(`add_bos_token`), as its publisher's does, is accepted as its chat template
names `bos_token`, which it writes first. Its publisher's repository is
selected without `:VARIANT`, or by `:Q4_K` or `:INT4-Q4_K`, and an
installation of it holds its draft, the publisher's BF16
`meta-models/Muse-Glimmer-1.5-30B-assistant` ([Drafts](#drafts)), and its
vision tower, the repository's `muse-glimmer-1.5` projector
([Vision](#vision)).

A split GGUF is the parts of one name, `NAME-0000K-of-0000N.gguf`: every part
from 1 to N must be present, at the root or in its folder, and a folder that
mixes the parts of several names is refused (`upstream.split_order`, and
`findTargetGgufs` in the engine). The parts install side by side in
`target/`, and the native loader reads them as one GGUF (`findTargetGgufs`,
`OpenGguf`): the first part's metadata, whose `split.count` and
`split.tensors.count` must describe the parts, and every part's tensors. The
installer copies each part's header under the part's name, and the engine's
check reads them so.

A root split GGUF that lacks only its last part takes as that part the PLE
n-gram table its repository keeps once for every build in `ngram/`, which
holds no target of its own, linked under the last part's name, as llama.cpp's
users link it (`upstream.shared_table`). `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`
keeps it at BF16 (40.96 GB) and Q8_0 (21.76 GB); a build takes the only
table, or of several the BF16 one, which ISTA-DASLab quantized their builds
against and recommend, else the Q8_0 one. `:VARIANT-ngram-TYPE` takes the
table of that type, such as `:IQ3_XXS-ngram-Q8_0` for a small disk: the
listing of targets names each target's size and the tables', and the line
naming the selection the other tables' IDs and sizes. An installation keeps the
table it links when a start installs a new commit or assembles it again, also
where it no longer verifies (its record names the table): one Splash 1.7.8
made, with the Q8_0 table, downloads no BF16 table until it is removed
(`install/models.py --model MODEL remove`) and installed again.

BF16 and F16 are formats of the image like the quantized ones, for the tensors a
quantized file keeps unquantized: UD-Q8_K_XL keeps the 27B's attention
projections and LM head and some of the 35B-A3B's projections and experts in
BF16, and other publishers keep alpha and beta, GDN projections, experts or the
token table in F16. A projection, routed expert or head of them loads as Q8_0
under `--weights auto`, and with `--weights original`, the default, its planes
hold the values as stored, with an FP32 scale of 1 per 256 values ([16-bit
weights](#16-bit-weights)); the staged tiles round each value once to half, the
Apple9 register tile reads BF16 exactly and takes no F16, so a projection with
an F16 weight stages there. A whole-BF16 or F16 GGUF, such as unsloth's `BF16`
variants, is a target like any other: its tensors are of formats the image
holds, and the engine's model check plans it from its headers before any
download (unsloth's `BF16` of Qwen3.6-35B-A3B, Qwen4-35B-A3B, Qwen3.8-27B,
Qwen3.8-Flash-Next, Flint and Ornith-1.5-122B). An F32 projection, routed expert
or head, as a whole-F32 file holds, is a type the planes do not hold, which the
model check refuses by name before any download, naming the repository's BF16
variant, which holds a BF16 release's values in half the bytes.

Routed experts of BF16 or F16 values load as MXFP8 where every 32 of their
values are exactly an MXFP8 block's (an E8M0 power of two times E4M3 values),
as a release's MXFP8 experts widened hold them: Inkling 2's last four layers'
experts in Unsloth's UD-Q8_K_XL, BF16 of the release's MXFP8. Lossless, at
half the bytes; each block takes the smallest exponent that holds its largest
magnitude, 2^-127 at least (`gguf::mxfp8Block`). Whether a tensor's values are
MXFP8's needs them, which a start reads once before it sizes and plans the
target (`exactlyMxfp8`, every value of each 16-bit expert tensor, on a thread
per core, until one is not; a layer's experts of a module each are one stack,
asked expert by expert). On an M5 Pro (48 GB), UD-Q8_K_XL's 8.15 GB of them took 1.05 s
beside the weights' 3.88 s load from a fresh copy of the file, which no cache
held, and 0.43 s beside 1.93 s from the page cache. Experts of other values
load as every 16-bit projection does ([16-bit weights](#16-bit-weights)): as
Q8_0 under `--weights auto`, or by default as stored, where rows that are not whole
256-value blocks take BF16's or F16's form of 64-element blocks (`bf1664`,
`f1664`, whose scale `g`, always 1, spans 64 values where it spans 256); rows
that are not whole 64-value blocks are refused, naming the tensor and its
width. The engine's model check, of headers alone, plans them so. A Mac that streams the routed experts ([Streamed
experts](server.md#streamed-experts)) reads such an expert's 16-bit values at
every load and builds its MXFP8 blocks again: twice the SSD bytes of the MXFP8
it holds.

An F32 tensor a float kernel reads (the MoE router, a float projection such as
Inkling 2's message gates and sink projections, GDN alpha and beta) loads as
BF16 rows where every value is a BF16 value (its low 16 bits zero), as a
BF16 release's tensors that a conversion writes as F32 hold them: lossless, at
half the bytes (`Conversion::NarrowToBfloat16`). The float projection gives the
same outputs bit for bit in decode, as it widens BF16 rows to the fp32 values
F32 rows hold, and so do the message gates of few rows; on Apple10 and Apple11
BF16 gates of four gated rows a core or more run on the neural accelerators,
whose sums round otherwise (`ops::MessageGate::plan`). A prefill chunk's tile
follows its rows' format (`selectFloatPlan`: the accelerator tile from 3
half-tiles a core for BF16 rows, 4 for F32), so a chunk of a size between the
two thresholds takes the faster tile, within the noise floor: Inkling-2-Mini's
Unsloth GGUFs at 449 to 576 rows on 20 cores, Qwen3.6-35B-A3B at 193 to 256. The
rule that plans the projections' 16-bit planes plans it (`gguf::weightForm`),
and as it loses nothing it holds under both `--weights auto` and `--weights
original` ([16-bit weights](#16-bit-weights)), as MXFP8's does; a float kernel's
BF16 tensor loads as stored under either. A start reads such a tensor's values
once to tell, as it reads experts' for MXFP8 (`exactlyBfloat16`). Unsloth's
Inkling-2-Mini GGUFs (UD-IQ3_XXS, UD-Q2_K_XL, UD-Q4_K_M) keep its message
gates (113 MB) and routers (28 MB) F32 of the release's BF16 values, UD-Q8_K_XL
its routers alone, and Qwen3.6-35B-A3B's UD-Q2_K_XL and UD-Q4_K_M its routers
(84 MB) and GDN alpha and beta (16 MB); mlx-community's and ddalcu's MLX
conversions of Inkling-2-Mini keep its routers and the gates' forget and gain
so; the release keeps them BF16. The engine's model check, of headers alone,
plans them F32.

Of Unsloth's files in September 2026 that covers every file of Qwen3.8-27B and
Qwen3.6-35B-A3B from UD-IQ1_S to UD-Q8_K_XL. llama-quantize's default type
selection stores alpha and beta in the file type's format (Q4_K in a Q4_K_M),
as in lmstudio-community's files, and the Qwen4 families' `hc_*_down_inject`
in it or another K-quant (Q4_K and Q6_K in mradermacher's Qwen4-35B-A3B
Q4_K_M), so those load too. A format's image takes
the bits per weight of its GGUF blocks, but for Q3_K's and Q6_K's padded meta
units (1/16 bit more), IQ3_S's chunk words (4.06 bits for its 3.44) and BF16's
and F16's scales (1/8 bit more, 1/2 in their 64-element form).
Qwen3.8-Flash-Next's hyper-connection projections of BF16 or F16, as some
GGUFs keep them (`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`'s), load as
every 16-bit projection does, with `--weights original` the up projections'
320 inputs in the 64-element form.

A MoE layer may hold its routed experts' gate and up weights in llama.cpp's
fused `ffn_gate_up_exps` (`create_tensor_gate_up_exps`, as byteshape's files
do), each expert's gate rows then its up rows. The planner reads each expert's
rows of it into the gate and up tensors, so the images are those of the two
tensors.

A MoE GGUF may keep fewer routed experts than its family, as
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` keeps 256 of
Qwen3.8-Flash-Next's 512. Its derived configuration states the header's
`expert_count` as `num_experts` (`gguf.model_config`), and the engine serves
any count of at most the family's that the MoE kernels route (`ops::MoeShape`,
at least the experts each token takes) and whose router's float projection
fills whole 8-column tiles (`ggufRoutedExperts`): the model check takes that
count, and every start plans, sizes and loads the model by it. Every other
dimension is the family's, and every start's planner holds the header's
`expert_count` and each router and expert tensor to the count. A configuration
without it, which an earlier release derived, states the family's; an MLX
target's count must be the family's.

llama.cpp's NVFP4 (type 40, as in `cdiamond/Qwen3.8-27B-iMatrix-NVFP4-MTP-GGUF`)
is `block_nvfp4`: 64 elements, a UE4M3 scale per 16 (an E4M3 byte whose bit 7
llama.cpp ignores, reading 0x7F as 0) and E2M1 codes, beside an optional F32
`.scale` tensor of one value for a projection, which llama.cpp multiplies the
products by; a `.scale` beside a projection of another type is refused, as
only NVFP4's rows hold one. An F32 `.input_scale` beside an NVFP4 weight
(NVIDIA's activation scale, as many values as `.scale`) plays no part, as in
Model Optimizer's targets; beside any other weight, or alone, it is refused.
It loads as Model Optimizer's NVFP4 does ([Model Optimizer
targets](#model-optimizer-targets)): four blocks make one 256-element NVFP4
block, whose meta unit holds a projection's `.scale` value as its `g` (1
without one), at 4.625 bits per weight for the file's 4.5. A tensor whose rows
are not whole 256-element blocks (llama.cpp writes any multiple of 64, an
expert down projection of 1152 inputs among them) loads in NVFP4's form of
64-element blocks instead (`nvfp464`): each block's four E4M3 scales and `g`
make its meta unit, which spans two 32-input groups, at 5 bits per weight;
every tile that takes the formats' list takes it.

An experts tensor (`_exps`) of any type may carry an F32 `.scale` of one value
per expert, which llama.cpp multiplies each expert's products by: NVFP4
releases have one, and Unsloth keeps it beside the experts it quantized from
NVFP4 to other types (IQ1_S to IQ3_XXS, Q3_K, Q2_0, MXFP4). It loads into the
layer's expert scales (`ops::BlockMoeWeights::expertScales`, F32 [3][experts]
after the routed experts in the layer's image, the fused `ffn_gate_up_exps`'s
for both gate and up, 1 without one), which the expert passes multiply their
fp32 sums by before rounding them: gate's and up's before the activation,
down's before the routing weight. An NVFP4 expert's `g` stays 1.

Q2_0 is GGUF tensor type 42, `block_q2_0`, as in the GSQ-RCO GGUFs:
2-bit codes q worth d (q - 1) with one half d per 64 weights. Its planes are
PQ2_0's ([PQ2_0](#pq2_0)), with a meta unit per 64 weights.

## 16-bit weights

Every matrix of BF16 or F16 values the projection kernels read, from a GGUF or a
safetensors checkpoint alike, loads by one rule (`gguf::weightForm`): the
attention, GDN, MLP and shared-expert projections, routed experts,
Qwen3.8-Flash-Next's hyper-connection and PLE projections and the output head.
Under `--weights original`, the default, each loads as its file stores it
(below). Under `--weights auto` each loads as Q8_0, the block_q8_0 rows the
reference GGUF quantization (`quantize_row_q8_0_ref`) makes of its values: every
decode cycle reads a projection whole, and Q8_0 holds a value in 1.06 bytes
where a 16-bit plane takes 2.02. A value or a block scale Q8_0 cannot hold (an
infinity, a NaN or past 65504 x 127) is refused by the tensor's name. Unsloth's
UD-Q8_K_XL files keep 16-bit attention projections and heads (Inkling-2-Mini's,
Qwen3.8-27B's), and some Qwen3.8-Flash-Next GGUFs BF16 PLE projections (ISTA's
Q2_0 `ple_value`). Unsloth's UD-Q4_K_M, UD-Q2_K_XL and UD-IQ3_XXS of
Inkling-2-Mini, Qwen3.6-35B-A3B and Qwen3.8-27B keep no 16-bit projection (the
Inkling ones hold BF16 tap and sink projections only, which load as stored) and
load the same under both modes. Under `--weights original` each loads as its
file stores it, in BF16's or F16's planes, or, for rows that are not whole
256-value blocks, in the type's form of 64-element blocks. Under either, routed
experts whose values are exactly MXFP8's load as MXFP8, lossless at half the
bytes ([GGUF targets](#gguf-targets)), a stack of them or each expert's module
of its own alike, and every other tensor loads as it always does: norms, Flint's
sinks, the token and PLE tables and GDN alpha and beta keep their stored values
(widened to F32 where the kernels read F32; an FP8 PLE table its scaled values
in bf16, [Model Optimizer targets](#model-optimizer-targets)). The tensors the
float kernels read stay as stored under either mode too: routers, the
shared-expert gate, Inkling 2's message gates and sink and tap projections, and
the Qwen4 families' QSA indexer projections; under either, an F32 router,
message gate, sink, tap or indexer projection, or GDN alpha and beta, whose
every value is a BF16 value loads as BF16, the same values in half the bytes
([GGUF targets](#gguf-targets)). Routers and the indexer pick experts or
positions, where an error flips a choice rather than nudging a value, and the
gates and small projections are a sliver of the bytes (Inkling-2-Mini's: 30
million values beside the 1.1 billion of its 16-bit projections and head). A
quantized weight loads as its file stores it under either; a model without
16-bit projections loads the same images under both, and the start's `Runtime
precision` line names the mode ([Activation
precision](server.md#activation-precision)). The draft's BF16 projections load
as MLX's 4-bit affine quantization makes them whatever the mode
([Drafts](#drafts)). `--weights` covers the language model: the vision tower
loads as its source stores it in both modes, a 16-bit or F32 tower as exact BF16
and a quantized one's projections in their own formats ([Vision](#vision)). Each
image's record names the format every tensor loads in, so the two modes of a
model with 16-bit projections never share a [persistent
cache](server.md#persistent-cache).

A model whose weights are all 16-bit, a GGUF's `BF16` variant or a
family's release, takes about twice the memory of its Q8_0: Qwen4-35B-A3B's
BF16 GGUF 65.8 GiB of weights as stored and 35.2 GiB under `--weights auto`,
its PLE table besides, which streams where memory is short. The engine's
model check of its headers reports both (`weight_bytes` beside
`quantizable_weights`) and the most the Mac's GPU holds of a start, its
automatic budget (`memory_budget_bytes`: 26.0 GiB on a 36 GB Mac, 35.5 GiB
on a 48 GB one, 49.5 GiB on a 64 GB one). Where the weights as stored take more than
that budget, the installer says so before any download: where they fit it
under `auto`, naming `--weights auto` (the app's Weights: Auto), as stored a
MoE model's routed experts would stream from the SSD, twice Q8_0's bytes at
every step, and a dense model would not load; where they take more than it
either way, as Qwen3.8-27B's BF16 release (50.5 GiB, 27.8 GiB under `auto`)
does on a 36 GB Mac, that a MoE model's routed experts stream under either
and a dense model does not load. It says nothing of a model that fits as
stored, or of one, such as Unsloth's UD-Q4_K_M and UD-Q8_K_XL, that keeps a
few projections 16-bit. No suggested
model (`install/suggested-models.tsv`) is a 16-bit variant: one installs by
its ID, such as `unsloth/Qwen3.6-35B-A3B-GGUF:BF16` or
`mlx-community/Qwen3.6-35B-A3B-bf16`, and `--weights` stays `original` by
default.

A safetensors checkpoint of 16-bit weights, as Qwen's and Flint's BF16
releases and mlx-community's bf16 conversions store them, loads by this rule
in any of its layouts. Its routed experts are read from whichever tensors hold
them, by the tensors it holds rather than its names: MLX's stacked
`mlp.switch_mlp.<projection>`, transformers' one tensor of every expert's
matrices (`mlp.experts.gate_up_proj` [experts, 2 x width, hidden], each
expert's gate rows then its up rows, as `Qwen3_5MoeExperts` chunks them, and
`mlp.experts.down_proj` [experts, hidden, width], as Qwen's MoE releases store
them), or a module of each expert's (`mlp.experts.<e>.<projection>`, as Model
Optimizer's checkpoints and, under mlx-lm's `model.` names, Flint's BF16
release store them). The same values write the same images in every layout,
and a layer's experts load in one form, as one stack of them does: MXFP8 where
every expert's values are MXFP8's. A BF16 or F16 PLE table loads as stored at
any width, loaded or streamed, as a GGUF's does: Qwen4-35B-A3B's release keeps
rows of 128 values, Qwen3.8-Flash-Next's of 160. A norm a checkpoint keeps in
F32 (Qwen3.5-122B-A10B's release keeps its GDN gated norms so) loads as the
values its BF16 form would: where the image holds its norms as stored, in
BF16, a start refuses one whose values BF16 does not hold exactly (`NAME is
not bf16-exact`).

What the mode costs, on Inkling-2-Mini's release
(thinkingmachines/Inkling-2-Mini, BF16 attention projections and head) on a
16-core M5 Pro, 48 GB: teacher-forced over 1,933 positions of five prompts on
bf16 activations, `--weights auto`'s logits are a mean KL of 0.0025 nats from
`--weights original`'s, the top-1 changes at 0.8% of positions, and the negative
log likelihood of the true tokens is 0.1835 against 0.1851 (under `--activations
auto`, which rounds Q8_0 projections' prefill rows to int8 on this Mac: KL
0.0025, top-1 changed at 1.2%, 0.1833 against 0.1852). Unsloth's UD-Q8_K_XL of
it gives the release's figures in either mode, to the last digit printed: its
BF16 attention projections and head hold the release's values. The BF16 values
take 0.98 GiB more weights and the bytes of reading them: after a 2,583-token
prompt a one-lane decode cycle took 52.6 ms where Q8_0's took 45.1, a four-lane
one 97.2 against 90.7, the prompt's prefill 1.79 s against 1.73, and under
`--max-memory 26G` the memory plan held a context of 306,193 tokens where Q8_0's
held 367,633. On ISTA's Qwen3.8-Flash-Next Q2_0 (an M6, its experts and PLE
table streamed), teacher-forced over 1,973 positions of the same five texts on
bf16 activations, `--weights auto`'s logits are a mean KL of 0.0026 nats from
`--weights original`'s, the top-1 changes at 1.6% of positions, and the negative
log likelihood of the true tokens is 0.5375 against 0.5378. The hyper-connection
projections alone as Q8_0 change the top-1 at 31 positions too, at a KL of
0.0026 (negative log likelihood 0.5369), and its `ple_value` alone at 31, at a
KL of 0.0016 (0.5346): near-ties of a 2-bit model, which any small change of its
weights moves, while two runs of one mode give the same logits bit for bit.

## Hy4-flash

```sh
splash serve --model AngelSlim/Hy4-flash-GGUF:IQ2_AH
```

Hy4-flash serves text and images from a GGUF. Its 42-layer trunk combines
sliding-window attention, sparse full attention over latent keys with an
indexer, latent experts and an Engram table. It serves its native window of
1,048,576 tokens, the most `--max-context` takes.

### GGUFs

| GGUF | MTP block | Checked |
|---|---|---|
| `AngelSlim/Hy4-flash-GGUF:IQ2_AH` | Yes | End to end: text, images, MTP and DFly2 drafts |
| `AngelSlim/Hy4.1-flash-GGUF:IQ2_AH` | Yes | End to end: text, images (a converted projector), MTP and DFly2.1 drafts |
| `nace-ai/Hy4-flash-GGUF:Q3_K_M` | No | Its logits' accuracy |

Another Hy4-flash GGUF loads where its tensors' formats follow two rules,
which the installer checks with the engine before its weights download. Its
Engram table (`per_layer_token_embd`) is stored in a format whose block
divides the Engram head's width, 96 values: F8_E4M3, Q8_0, Q4_0, IQ4_NL, F16
or BF16, not a format of 256-element blocks (K-quants, IQ2 and IQ3 types).
Its indexer projections and routers are not F16.

On a 96 GB M5 Ultra, `AngelSlim/Hy4-flash-GGUF:IQ2_AH` with `--expert-memory
auto` serves:

| `--max-memory` | Routed experts | MTP block | Context | Decode tok/s |
|---|---|---|---|---|
| 74G | Resident, 53.5 GB | Loaded, 3.8 GB | 499,697 | 80 to 82 |
| 48G | Streamed through a 33.7 GB store | Not loaded | 66,545 | 32 |
| 32G | Streamed through a 17.7 GB store | Not loaded | 66,545 | 17 |

Its 59.0 GB Engram table stays on the SSD behind a 1001 MB row cache, and its
BF16 KV takes 15.4 KB a token. Decode is one greedy chat's.

### Drafting

A GGUF with the next-token prediction (MTP) block drafts with it, up to
three tokens a cycle, with prompt-lookup chains beside it. A GGUF without
the block decodes without a draft, as does one whose routed experts stream
(`--expert-memory`): the block's experts would stream with them, so it stays
unloaded. `--draft-model none` turns the block off. Hy4-flash is the only
family that starts without a draft: every other family's installer refuses
`--draft-model none` before any download.

A GGUF without the block, such as nace's, can borrow another Hy4-flash
GGUF's, since the block is a layer of the same trunk. Name
the GGUF that holds one with `--draft-model`, as a file on this Mac (any
part of a split GGUF, whose parts lie beside it):

```sh
splash serve --model nace-ai/Hy4-flash-GGUF:Q3_K_M \
    --draft-model /models/Hy4-flash-IQ2_AH-00001-of-00002.gguf
```

The installation links that GGUF's files in the model's `mtp/` and records
their digests, so each borrowed block is an installation of its own. The
engine reads the block's tensors alone, in that file's quantization; the
target's head and embedding serve it. A target that holds a block of its own
drafts with it and refuses another's.

Tencent's DFly2 block drafter ships in the last shard of `tencent/Hy4-flash`
(`model-00148-of-00148.safetensors`) and fits a GGUF whose trunk matches that
release, as AngelSlim's IQ2_AH and nace's Q3_K_M do. Its converter,
`dev/tools/hy4_dfly_gguf.py`, is not installed with Splash (Homebrew's or the
app's), so converting the shard takes a source checkout of Splash, whose
`make install-development` installs the `gguf` package the converter reads
it with. Name the result with `--draft-model` (a GGUF file, or a repository
or directory holding one root GGUF whose header names the `hy4-dfly`
architecture). A second `--draft-model` names the GGUF a target without the
MTP block borrows one from, in either order:

```sh
make install-development
.venv/bin/python -I dev/tools/hy4_dfly_gguf.py \
    model-00148-of-00148.safetensors hy4-dfly.gguf
splash serve --model AngelSlim/Hy4-flash-GGUF:IQ2_AH \
    --draft-model "$PWD/hy4-dfly.gguf"
```

Hy4.1-flash's trunk has Hy4-flash's shapes and loads the same way. Its
checkpoint, `tencent/Hy4.1-flash`, ships DFly2.1 in its last shard
(`model-00132-of-00132.safetensors`), which the same converter takes. DFly2.1
keeps DFly2's five layers; it adds the fused anchor to the block's first three
slots through gates of their own, drafts its first token from the anchor's
slot (seven drafts from a block of seven), and corrects each draft's logits
through a rank of 128 instead of its hidden row; its confidence head reads
that rank too. The converter records the variant in the GGUF's `hy4-dfly.*`
metadata, which the engine reads; `--config config.json` checks the shard
against the checkpoint's configuration. A DFly2.1 GGUF fits Hy4.1-flash's
trunk, a DFly2 GGUF Hy4-flash's.

DFly2 accepts more tokens a cycle than MTP but costs more a cycle, so MTP
stays the default.

| Mode | When | Each cycle |
|---|---|---|
| MTP (default) | No DFly2 installed | The MTP block's chain, each token chosen by the request's own sampling with the noise the target chooses with at its position. |
| DFly2 | DFly2 installed (`--draft-model`) | DFly2's block of up to seven drafts. The MTP block, where loaded, drafts a cycle whose requests do not yet hold DFly2's indexer picks, such as the first after a prompt. |
| DFly2.1 | DFly2.1 installed (`--draft-model`) | As DFly2. Each draft's confidence follows the draft before it, so a cycle drafts its whole chain with the block, before the step. |

### Memory

The memory cap is automatic, as for any model; `--max-memory` sets another
([memory and context](server.md#memory-and-context)). The memory plan
counts the attention pages, the sliding windows (held in each lane's state),
the indexer's pending groups and the Engram cache. The Engram table stays
on the SSD and streams through the shared GGUF row gather; `--ple-memory
off` is refused for it. The KV cache defaults to BF16: INT8 pages, 57% of
the BF16 bytes of its latent keys, cost a little quality on long texts, so
`--kv-format int8` asks for them. Where the routed experts stay resident, the
MTP block's BF16 experts load as Q8_0 under either `--weights` mode, 3.59
GB against 6.75 stored, as a draft's weights load whatever the mode
([16-bit weights](#16-bit-weights)). The
model runs up to four decode lanes; further clients wait for a free one.

### Hy4-flash images

The vision tower is a 27-block, 1152-wide ViT with 16-pixel patches and a
learned 128 x 128 position grid, without RoPE. Its projector applies RMSNorm,
a 2x2 stride-2 convolution to 4608, GELU, and a 1x1 convolution to the
trunk's 3072. A newline embedding follows each row of merged tokens, so an
image of H x W patches takes (H / 2) x (W / 2 + 1) prompt rows, which image
spans count ([Vision](#vision)). Splash loads the projector from an
`hy_v4_flash` mmproj in llama.cpp's layout; AngelSlim publishes
`mmproj-Hy4-flash-bf16.gguf` in `AngelSlim/Hy4-flash-GGUF`. The installer
picks it like any GGUF repository's projector and checks it with the
engine's `vision-check`; `--language-only` skips it. Hy4.1-flash updated
the tower's weights (its shapes are Hy4-flash's), and
`AngelSlim/Hy4.1-flash-GGUF` publishes no projector, so Hy4.1-flash takes one
converted from `tencent/Hy4.1-flash` rather than Hy4-flash's. For a GGUF
without one, convert the `vit.*` tensors of `tencent/Hy4-flash` or
`tencent/Hy4.1-flash` (with its `config.json`
and `processor_config.json` beside them) in a source checkout, as DFly2's
shard above, and pass the result with `--mmproj`:

```sh
.venv/bin/python -I dev/tools/hy4_mmproj_gguf.py <vit-dir> \
    mmproj-Hy4-flash-BF16.gguf
splash serve --model local/Hy4-flash --model-dir <model.gguf> \
    --mmproj mmproj-Hy4-flash-BF16.gguf
```

Images are resized as llama.cpp's `hy_v4_flash` preprocessing resizes them:
Lanczos, sides rounded half up to whole 32-pixel blocks, and between 4,096
pixels and the serving cap (`--max-image-pixels`, at most 4,194,304). Image
rows take the next sequential positions in attention and in the indexer's
pooled keys, as llama.cpp's reference does; Splash does not apply the
`mrope_interleaved` sections in Tencent's `config.json`. An image row has no
token, so Engram masks its contribution. Cached prefixes key image rows by
the images' content digests, as Qwen's do.

## PQ2_0

PQ2_0 is Prism ML's type 142, `block_pq2_0` of PrismML-Eng/llama.cpp, which
upstream GGML does not define: 2-bit codes q worth d (q - 1) with one half d per
128 weights.

Prism ML's GGUFs, such as `prism-ml/Ternary-Bonsai-2-27B-gguf:PQ2_0` and
`prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0`, store
every projection for rotated inputs: the `prism.hadamard.*` metadata names the
tensors whose weights multiply H (D x), H the normalized Walsh-Hadamard
transform of each block of 1024 inputs and D an explicit sign per input, and the
token table, whose rows are stored as H (D e). The engine runs that one form, on
dense targets whose rotation names exactly the tensors the planner repacks
(every quantized projection and the head, and alpha/beta when quantized), a
PQ2_0 token table, and GDN value heads in grouped order (`GgufFile` checks the
parameters and the planner the rest, both before any download through the
engine's model check).

On an M5, such a model decodes in int8 activations, one scale per row and block
of 1024 rotated inputs (next-token KL 2.8e-4 against bf16), which
`--activations bf16` turns off
([activation precision](server.md#activation-precision)); on an M6 the bf16
kernels take less time.

Bonsai 2 keeps its GDN alpha/beta in BF16 and Bonsai 2.5 in F32. Either pair
loads as one float tensor, which reads its input unrotated: a BF16 pair as
stored, and an F32 pair as BF16 where every value is a BF16 value, else as F32.
Only the PQ2_0 packing is served: PTQ1_0 is a type the engine does not
implement, and Q2_0 keeps a Q2_0 token table the rotation cannot gather.

## Drafts

Every model decodes with a DFlash2 draft. Each family names the repository
of the DFlash2 checkpoint trained for it (`families.FAMILIES`), which holds
it as the release publishes it: `config.json` and `model.safetensors`
(or the shards its index names), and `mask_embedding.safetensors` when the
release ships its mask token's embedding. Installation downloads only those files and follows the repository's default
branch as it follows the target's ([Revisions](server.md#revisions)), or the
branch, tag or commit `--draft-revision` names, which a commit pins; `--draft-model`
accepts another repository, followed the same way, or a local directory that
holds them. A checkpoint is installed only when the engine accepts its
configuration with the target's (its `model-check`), so a draft of another
architecture never replaces one that loads.

A family also names the drafts it named before (`former_drafts`):
Qwen4-35B-A3B's was RadixArk's `RadixArk/Qwen4-35B-A3B-Dflash2` until 1.8.0.
Where the family's draft can come only from the Hub cache and the cache lacks
it, or holds only the part of it a download stopped before its weights left,
the first former draft the cache holds whole stands in: a new installation
without the Hub (`--offline`, a Hub that does not answer, `install/cached.py`),
and [local files](#local-model-files) prepared. Its line names it, and how the
family's own is had: a later start that reaches the Hub, for a new
installation; `hf download` of the family's own, for local files; nothing, at
a target commit (`--revision`), whose installation never asks for its draft
again. `install/cached.py` prints nothing; the app's notice says it. Without a
former draft, the family's own is refused as before, and `--draft-model` has
none standing in. A 40-hex `--draft-revision` without `--draft-model` is a
commit of the family's draft or of a former one, as 1.7.8's of Qwen4-35B-A3B
named RadixArk's: a new installation looks for it in each in turn, and one that
records it asks for no draft. An installation of a former draft moves to the
family's own at a start that asks the Hub for its draft, fetching it, as from
any other draft; one started without the Hub, or at a target commit
(`--revision`), keeps the draft it has. The app, whose starts ask the Hub
nothing about the model, offers Update, its check for updates, where the
installation a start serves by Text only as set has a former draft.

### Configuration of a draft

A draft's `config.json` states its layers, intermediate size, rotary base and
the target layers whose rows it reads (`dflash_config.target_layer_ids`,
ascending, at most eight); its hidden size, vocabulary and mask token are its
target's (Flint's vocabulary keeps no mask token: a Flint draft chooses one of
its reserved special tokens, 150019 to 150143, as its
`dflash_config.mask_token_id`, which the target's layout then holds,
`QwenTargetDimensions::firstDraftMaskToken`), and its attention (32 query and
8 KV heads of 128, as the other families' drafts have, or 16 and 2, as
Qwen4-35B-A3B's have), selector (rank 256, 16 candidates) and 2048-token
window in every layer (its `layer_types` all `sliding_attention`) are
those the kernels are built for. Its block rows see each other, or, where its
`is_causal` is true (Qwen4-35B-A3B's), each only those up to its own; either
way every row sees the window of context it reaches. A key its config states as
`null` reads as absent. It was trained on blocks of at least 8 rows, and a
cycle runs it on a block of 8, or on M5 and later Macs on one of 16 in a step
of one lane where it was trained on 16, as the Qwen3.5-122B-A10B and Muse
Glimmer drafts were (`readDraftLayout` in `ModelDescriptor.mm`,
`ExecutionPlans::draftBlockRows`); the kernels take any
hidden width of whole 16-channel convolution groups.

How a draft reads its target is its target's family's, as its drafts' producer
captured it (`QwenTargetDimensions`): at each id the rows that target layer
writes, or, for a family whose drafts read layer inputs
(`draftReadsLayerInputs`), the rows passed into the layer, as the layer before
wrote them, and at the id past its layers the final norm's rows the head reads
(`dflash_config.capture_final_norm`); and its own rows, its anchor's and its
mask's, are the token table's rows as the target's first layer reads them,
through the table's norm where the family's input takes one
(`draftEmbeddingNorm`, `embedding_normalization` `folded_rmsnorm`). Inkling 2's
drafts read layer inputs, as its producer captures its block residual's partial
sum before each layer application, with no shift by one: its draft's ids 5, 23
and 41 read the rows passed into those applications, the outputs of applications
4, 22 and 40 (not the mixes of the block residual their norms read), and 48 its
final norm's; their own rows take its table's norm. Its logits take the finish
of its target's head (`QwenTargetDimensions::logitSoftcap` and
`vocabularyTokens`, `DFlashDraft`): no padding row past the head's tokens is a
candidate (`dflash_config.valid_vocab_size`), and the head's softcap
(`final_logit_softcapping`) applies to each candidate's score after the
selector's edge (`selector_softcap_mode` `after_correction`, the one placement
the selector runs), before the probabilities its tree reads; a config states the
softcap where its target's head has one (Inkling 2's: 30).

Three values a config may leave to its target, as
`incoai/Inkling-2-Mini-DFlash2`'s release leaves them to its serving adapter:
whether the draft reads the final norm (`capture_final_norm`, which its ids say
by naming the id past the target's layers), how its own rows are made
(`embedding_normalization`) and the head's tokens (`valid_vocab_size`, Inkling
2's: 200,058 of 201,024 rows). One it states must be the one its target makes,
and one it leaves out is that one. A draft trained on others would only be
accepted less: the target verifies every token it proposes.

### Muse Glimmer's draft

Muse Glimmer's draft, its publisher's
`meta-models/Muse-Glimmer-1.5-30B-assistant` (5 layers, 32 query and 8 KV
heads of 128, a block of 16), reads the rows its target's layers 1, 13, 25,
37 and 49 write, each layer's output once its FFN's post norm has added to
its residual, and its own rows, its anchor's and its mask token's (201818),
are the token table's rows as stored, though its target's first layer reads
them through a norm without weights: the family's input takes that norm, its
drafts not (`draftEmbeddingNorm` false), as they were trained. Its RMS
epsilon is its target's, 1e-5 (`QwenTargetDimensions::rmsEpsilon`), which its
config states (`rms_norm_eps`) and its norms' and q/k norms' kernels are
compiled for (`DFlashDraftLayout::rmsEpsilon`, the `_e5` instances). Its
scores take neither the softcap nor the multiplier of its target's logits:
the layout says its drafts take no softcap (`draftSoftcap` false,
`QwenTargetDimensions::draftLogitFinish`), so its config states none, or 0,
and no placement of one (`selector_softcap_mode`), and the multiplier is in
the weights of the target's final norm ([GGUF targets](#gguf-targets)), which
the draft's head pass does not read: it reads the head's rows after its own
final norm. Every Muse Glimmer target defaults to the publisher's BF16
assistant. To use its packed INT4 assistant, pass
`--draft-model meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`.
Its context, attention and MLP projections load as the INT4 target's do
([Muse Glimmer's checkpoints](#muse-glimmers-checkpoints)). Both assistants
draft sixteen rows in an M5 or later Mac's step of one lane and eight a lane
in any other. The NVFP4 assistant and `dflash-*.gguf` files remain
unsupported.

For the default assistant, a chain of references independent of the engine, the
fp32 reference target's rows at those five layers, a numpy reference of the
draft from its BF16 weights and the target's head
(`dev/tools/muse_glimmer_reference.py --draft`), scored on four of the
engine's own outputs at the engine's anchors, accepted 2.74 draft tokens a
cycle, its first proposal the target's token 80% of the time and its
fourth 42%. The same chain accepted 2.25 with the
draft's rows passed through its target's token norm, and 2.88, 5% more, with
blocks of 16 rows. Alone in its step, a sampled request kept 5.5% more tokens
a cycle with them on a 32-core M5 Max (16 prompts) and 8.4% more on an M6 (32),
in cycles about 1% longer, as a pass of so few rows waits for its weights. An
M4 multiplies the draft's 16 rows in 1.7 times the time of 8, and at the 8 rows
it verifies they kept 2% more, so there a cycle drafts 8. More lanes' longer
blocks cost more too: on the M6 four sampled requests kept 9% more tokens in
cycles 12% longer, and two gained on code and mathematics and lost 3% on chat.
Qwen4-35B-A3B's draft was trained to fill 8 rows, and a cycle drafts 8; only
copied text goes on past them (below).

Served on a 64 GB M5 Pro to requests answered without reasoning, with the
publisher's GGUF, INT8 KV and `--activations auto`, a chain of one candidate a
row kept 16 to 25% fewer tokens a cycle than the trees its cycles verify, on
coding prompts, prose and chat.

### The mask token's embedding

A draft's rows after its anchor read the target's token table row of the mask
token, unless its release ships that token's BF16 embedding, which they read
instead (`DFlashDraft::addMaskRows`): `mask_embedding.safetensors`, one tensor
`mask_embedding` of the hidden size. A quantized table can lose the row:
Qwen3.5-122B-A10B's is of order 1e-6, below what the fp16 block scales of Q8_0
and the K-quants hold, so its GGUFs read zeros there: on an M5 Max serving
unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL with every row verified, its draft
accepted 2.3 tokens a cycle on code without the embedding, 4.7 with it.

### Rows a cycle verifies

Every family loads and runs its draft alike: a decode cycle drafts a block of
eight rows, the anchor and seven proposal positions, or of sixteen (above), and
the target verifies a tree of the draft's candidates at those positions and of
its host chain (below), as many of its rows as the cycle's step gives the lane,
up to sixteen (`ops::DraftSelector::addVerifyRows`), no more of them, and none
deeper, than the lane may still retain: the tokens its output budget leaves.

The host chooses a cycle's step before the cycle runs
(`model::StepCosts::choose`): the rows, from one a lane to sixteen a lane, at
most 512 in all, with the most expected accepted tokens over the cost of a step
of that many rows, from each lane's chances, no more of them than the tokens it
may still retain past its anchor (its draft's rows' estimates in its latest tree
with a draft child of its anchor, which grows to the tokens the lane may retain
whatever its step, every row's 1 before its first, a cycle of a forced chain,
beside whose tokens the draft's rows are dead, leaving them as they were; and
its host chain's, or without one those of its last chain's path that its draft
joined), and a table of what a step costs by its class: the steps whose kernels
are the same (`ops::ExecutionPlans::decodeRowClasses`: a projection's tile and
staged height, a float tile, a MoE target's expert tile), priced by a step of
the class's last rows, or on a MoE target, whose experts make each row cost, by
the line between a step of its first rows and one of its last.

The start measures the table on the Mac before it serves (in the decode warmups,
three passes over a step of each class at each lane count up to eight, then at
16, 32 and the start's own, each step's median wall time, but for the classes of
Apple9's staged tile between two others, which take the line between those
(`ops::ExecutionPlans::betweenRowClasses`): a first start's decode warmups of
Qwen3.8-27B on a 48 GB M5 Pro take 11.1 s, a later start's 1.0 s; a lane count
between two measured ones takes the price of its rows at the smaller while that
one's steps hold them at the step's lane cap, else at the larger, and what its
lanes add at the slope between the two, a lane adding no less than none; one
past the widest that memory let the start warm takes that one's price at the
slope of the widest two, its steps of no more rows than that one's last, while
those hold more than its anchors), later starts of the same build, models and
formats on the Mac read it back from beside the Neural Engine's calibrations
instead, and no cycle changes it. Such a start times the largest step of its
first lane count once more, and measures the tables again where the kept one is
more than a fifth above that time (`StepCosts::stale`).

The table's steps ran at a few tokens of history, and each attention pass, one
for a lane's first eight rows and one more for its rows past them, reads the
lane's whole history (on Qwen3.6-35B-A3B on a 48 GB M5 Pro a step at 32K takes
2.2 to 3.6 ms a pass more than at 2K), so a step costs its table's price plus k
times its passes over history: over its lanes, a lane's history in thousands of
tokens times the passes its rows take. k is one number for the model, none at
each start, which serving fits: the slope of its cycles' time less their table's
price on their passes over history, the latest cycles weighing most, from the
cycles of measured lane counts the costs chose that held no constrained lane
(`model::StepCosts::observeContext`).

A lane count whose lanes' state a start cannot hold beside the rest of its
memory (under `--max-memory`, or where the warmup's allocation fails) is not
measured: it is priced past the widest measured one, as above, and where that
one's steps hold no more than its anchors its cycles take eight rows a lane,
`--verify-rows all`'s step, as far as the lanes' chances fill it, until a start
that holds them measures it.

A lane holds up to eight rows unless the step's rows give one lane more of the
lanes' chances, sixteen then, at what the 16-row lane cap's GDN kernels and
attention tiles add to a step of eight rows a lane, which the start also
measures. Such a target verifies every row of its step that its lanes' trees
fill: a dense target's projections read their weights once for a step's rows, or
for each tile or row group of a wide step's, so a row costs it little, and a MoE
target's step, whose rows each route their own experts, which a rejected row
reads for nothing (a Qwen3.8-Flash-Next cycle of one lane routes about 43
experts a layer with all eight rows and 17 with two), is priced by the same
costs of its steps' rows.

### Rows over streamed experts

A target whose experts stream from the SSD ([Streamed
experts](server.md#streamed-experts)) measures no table, as what its rows cost
follows its store's state, which only serving sees: its cycles fit an online
cost line, a + b R ms for the R rows a cycle's lanes verify at each lane count
(`model::CostLine`), and verify a row exactly when the estimate that the target
accepts it is at least the line's floor, b times the tokens per ms of the lane
count's latest cycles: the price at which a row's chance of a token is worth its
time. A cycle applies the floor twice. Before it runs, the host applies it to
the lanes' chances, which pick only the kernels that run: the step is the last
rows of the kernel class that holds the rows the floor passes, no fewer than
eight in all, sixteen a lane at most where it passes more than eight of one, and
at most the store's fewest whole rounds of 32 rows that hold an anchor a lane
and eight rows more (one round up to 24 lanes). After its draft, the device
applies it to the trees' own estimates, which pick the rows: the lanes verify
the step's rows at or above the floor, and the others belong to no lane and
route no expert (`VerifyRowsParams`). Before the line's first sample the floor
is its seed's, and every 32nd cycle of a lane count verifies eight rows a lane
within the round, which keeps the line's rows spread.

### `--verify-rows all`

`--verify-rows all` has every cycle verify up to eight rows a request, whatever
output it has left. A greedy or seeded request then repeats its output where it
computes the same chunks over the same cached prefix: alone on the server, with
any Neural Engine split still serving, and with memory to spare, as a state
whose capture memory cuts short changes the chunks, which `/status` counts in
`cache.capture_cuts` and `scheduler.replans` ([Sampling](api.md#sampling)). A
repeat the prefix cache serves computes its rows past the state it restores in
chunks of their own, and its draft's context comes back from the state's 4-bit
window ([Replay points and
checkpoints](internals.md#replay-points-and-checkpoints)), so it can differ from
the first run even under `--cached-states exact`; to compare cold runs, give
each request a fresh `cache_salt`, which keeps the cache from serving it but not
memory from cutting its captures. The draft's proposals reach the target's
results under `all` too: on a MoE target through the rows that share an expert's
tiles, and through attention, which shares a row's history out over its splits
by the pages and the rows of the row's whole draft block, so that where the
earlier cycles' acceptance started the block can change the row's logits (#676).
The startup log says which rows the cycles verify and why, and `/status` reports
it as `verify_rows`.

### The tree of proposals

The selector grows each lane's verify rows into a tree over its candidates
(`draft_select_tree`): from the anchor, best first by the estimate that the
target accepts a row's path, the product of its steps' estimates, each row
taking its most likely candidates at the next position as children, but none
under a row of one of its target's stop tokens, after which acceptance retains
nothing, and no row of a stop token at all, since its parent selects the stop
with or without the row.

A lane whose thinking end starts at its anchor takes the end as a chain of its
own, whose rows the target selects
whatever its logits.

Any other lane also proposes a prompt-lookup chain beside its draft's rows, one
thinking under a budget no deeper than the thinking tokens it has left: the
tokens that followed the latest earlier occurrence of its last three or more
tokens (`model::LookupIndex`), each estimated by the match's length, its depth
and whether the draft's candidates there hold it (`model::LookupAcceptance`, fit
on traced cycles and refined by every unconstrained cycle's outcome under
`--verify-rows auto`, greedy and sampled lanes apart: a sampled lane accepts a
copied token only as often as it draws it); a lookup token that is a draft row's
joins that row. Where the copies alone fill the rows each lane may retain, at a
chance of 0.9 or more (`LookupAcceptance::kSure`), the cycle runs no draft,
whose step takes up to an eighth of it and could add little; nor does a cycle
end with the draft layers of the next where every lane will copy on so. A step
of the anchors alone still drafts, as the draft's chances size the next.

A constrained lane whose grammar forces the tokens after its anchor proposes
those instead, each estimated at 1: the server finds, with a cycle's masks,
the tokens the grammar forces after each row's path, and the next cycle takes
those of the path the lane retained where its anchor begins them (on 15
structured outputs of Qwen3.8-27B on a 48 GB M5 Pro, the masks admitted the
forced token alone at every one of 847 forced positions, and the chains
would add 1.4% to the tokens a cycle accepts, 16% on an answer whose long
keys only the schema names).

### The estimate of a row

A step to a candidate of probability q (the softmax at temperature 1 of its
position's candidates' scores after its parent's) is estimated by an online
model, logit(p) = slope * logit(q) + intercept[position], one intercept for the
seventh proposal and those past it, the probability that the target accepts it
once it accepted its parent, at most what the parent's host chain child (at its
chain's rate) and the parent's likelier children left of 1 (its cap), since the
target selects one token after the parent: the estimates of a row's children sum
to at most its own. Before the chain's child counted, on Qwen3.6-35B-A3B's
31K-token code prompts, a chain's first rows of rate 0.9 or more were retained
0.95-0.99 of the time and the draft rows beside them estimated 0.19-0.20 and
retained 0.02-0.09, the anchor's children summing to 1.14-1.16.

There is one model for greedy lanes and one for sampled lanes. The engine refits
each every 64 cycles on its last 4096 labels: each row of a lane's tree whose
parent the cycle's walk accepted, labeled with whether the target selected the
row's token there and carrying the row's cap (a label its cap bounds tells the
fit nothing), a row its lane did not verify too (its parent's selection says
whether the target would have accepted it), but none whose probability is not
one (a lookup chain's row that no draft step joined, a row of a chain the target
selects whatever its logits, or a draft row that is not finite) and none under a
selection a thinking cutoff made; by damped Newton steps under a prior fit to
Qwen3.8-Flash-Next's and Qwen3.6-35B-A3B's cycles, which also stands before any
label. Labels of a tree's rows, not only of its likeliest chain, keep the
estimates of a row's siblings true: over 7,309 greedy traced cycles of
Qwen3.8-27B, each workload under the fit of the others', trees of 16 rows grown
with the fit of their rows' labels had those rows' estimates within 0.012 of the
rate the target accepted them at (the mean over tenths of the estimate), against
0.021 with the fit of their chains' labels, under which rows estimated at 0.15
to 0.45 were accepted at 0.10 to 0.38.

A row's estimate is what verifying it adds to its lane's expected tokens; one
GPU step after the selector (`draft_verify_rows`) lays out the step's rows:
every lane its anchor and the rows of the largest estimates over the batch, a
lane's in the order its tree took them and none past a lane's cap, as many as
the cycle's rows hold, every one of which its lane verifies. It numbers a lane's
rows in preorder, its likeliest path on its first rows, packs the lanes' rows in
lane order, and writes each lane's rows (`DecodeTensor::LaneLayout`), which the
cycle's later kernels read on the GPU.

Where the trees hold fewer rows than the step (a sampled lane at a low
temperature gives fewer children than its last tree's chances promised), the
step's rows past the lanes' belong to no lane: the target's projections compute
them unread, as a tile's spare rows, each holding lane 0's anchor, but no
attention, GDN recurrence, MoE routing (`moe_group_routes_verified`), selection,
penalty or acceptance reads them.

### Sampled lanes

A sampled lane's target takes at each position the token x of largest
p(x) / E(x), p its distribution after penalties, masks, temperature, `min_p`,
`top_k` and `top_p`, and E(x) a standard exponential hashed from the request's
seed, the position in its context and x (`SPLASH_NOISE_STRIDE`,
`metal/abi/Sampling.h`). The least of independent exponentials of rates p(x) is
x's with probability p(x), and the positions' are independent, so each token is
a draw from the target given those before it, and it is one function of them
and the seed: no draft, tree or count of rows enters it, and a cycle keeps the
proposals that are those draws. The draft may therefore read the same noise. Its
candidates weigh q(x) / sqrt(E(x)), q the softmax of their scores at the lane's
temperature, normalized, in place of the q a greedy lane's take, and its tree
grows from them as a greedy lane's does. The root takes half of the noise's
logarithm, as the draft's scores stray from the target's and a token of much
noise and little q is seldom the target's: over recorded answers of
Qwen4-35B-A3B at temperature 1, shares of 0.3 to 0.7 decoded within 0.7% of
it, and the whole noise 3% slower. A fixed shorter block would do
worse: in agentic use about one cycle in six accepts all seven proposals and
one in five accepts none.

The step costs are those the Mac measured at a start, the cost of history
they add follows the cycles served, and its acceptance
model follows every request's labels, so the rows a cycle verifies depend on
the machine and on what the server served before, and a MoE row's result
depends on which rows share its expert tiles ([Kernels](internals.md#kernels)): under
`--verify-rows auto` the same greedy (temperature 0) or seeded request can give
different text from run to run, even alone on an idle server
([Sampling](api.md#sampling)); sampled outputs keep their exact distribution. Under `--verify-rows all`, every
cycle verifies up to eight rows a request whatever output it has left, which caps only what they
retain, so that an answer under a lower output limit starts the one under a higher. The speculation counts ([Output limits and
streaming](api.md#output-limits-and-streaming)) count the proposals a cycle verified.

### Rows a draft reads

The target writes the rows of the layers the draft reads, as its family names
them, for each row it reads; Qwen3.8-Flash-Next's, whose layers carry four
hyper-connection streams, as the streams' mean, summed in fp32 and stored as
bf16, as the draft was trained on it. Qwen4-35B-A3B's draft
reads at each id instead the mix of those streams the next layer's mixer
reads, its streams normalized, gated and averaged into its block input, as
SGLang's capture of a Qwen4 target records it (it captures each id's next
layer at its attention input), so that its draft reads no id of the target's
last layer. `dflash_config.target_hidden_reduction` states that reduction
(`stream_mean` for Flash-Next, `next_layer_mix` for Qwen4-35B-A3B, `none` for
a target without hyper-connections); a config without it takes its
target's, and one that names another is refused.

Native loading validates the configuration against the target again and loads
the draft like a target ([Weight loading](internals.md#weight-loading)):
`DraftCheckpointLoader` (`DraftCheckpoint.cpp`) plans the draft's `MDGG0001`
images, one per layer and one for the rest, and `GgufPreparation` quantizes each
projection into af4g64 planes, 4 bits in groups of 64 as MLX's affine
quantization rounds them, and copies every other tensor as stored. The draft
runs on the block kernels its target's projections run on.

### Tokens a draft may propose

The draft's logits are its target's vocabulary head's, which a cycle runs twice,
for the draft's proposals and for the target's verify; the draft's pass runs the
proposal rows of each lane's block, as its anchor's row proposes nothing
(`DFlashDraft::addHead`), and reads the head's rows of the tokens it may propose
(`DFlashDraft`), a padded head's rows past its tokens too, which its logits
leave out (Inkling 2's 966: its 200,058 tokens end inside a 64-row tile of the
head, and the last tile's 58 tokens hold its chat format's message tags, which
its drafts propose). The Qwen families' vocabulary of 248,320 holds English and
code first, Chinese from 95,726 to 148,274, then its other scripts, and its
chat, tool and thinking tokens from 248,044: a lane's draft proposes from its
first 95,744 tokens and its last 320 (`kQwenNarrowDraftVocabulary`, 38.7% of the
head's rows) while the lane's last 64 tokens, its anchor the last, lie there,
else from its first 148,288 and the same last 320 (`kQwenDraftVocabulary`,
59.8%) while they lie there, and from the whole vocabulary otherwise
(`DFlashDraft::proposesFrom`). The draft proposes no token outside its lane's
vocabulary (a lane's prompt-lookup chain alone may), so text that leaves one,
another script or a word of one, drafts over the next until 64 tokens have
passed inside it. The head runs its rows of the narrowest vocabulary for every
lane of a step, and those each wider one adds for the lanes that propose from it
alone (`DFlashDraft::addHead`), so a lane's vocabulary follows its own text
alone and one lane of another script costs a step that script's rows for one
lane: at 16 lanes of which one needs the whole vocabulary, Qwen3.8-27B's head
takes 34 ms in place of 77 on a 10-core M4 (its rows timed alone, on synthetic
weights). The rounding of a lane's logits still follows its step, whose rows
pick the projections' tiles, so a step of other rows may propose another token
where two are nearly as likely. The target verifies over its whole head, so a
greedy request's output stays the target's and a sampled one keeps its exact
distribution; only the proposals, and with them the tokens a cycle accepts, can
change: 99.98% of the tokens Qwen3.8-27B and Qwen3.6-35B-A3B committed decoding
agents, code and rewrites greedily lie in the wider subset
(`kQwenDraftVocabulary`). On an M5 Max that subset in place of the whole
vocabulary took the draft's head pass of a one-lane Qwen3.8-27B MLX 4-bit cycle
from 1.72 to 1.13 ms (a dispatch of the leading rows and one of the last 320).
Flint's vocabulary mixes its scripts through all its tokens (its first 98,304
hold 98.1% of English text's tokens and 88.5% of Russian text's), so its drafts
propose from all of them.

## Loop adapters

`--loop-adapter FOLDER` runs a looped Qwen4-35B-A3B: an adapter folder of
`loop_adapter_mlx.json` and `loop_adapter_mlx.safetensors`, local or of a Hub
repository as `OWNER/REPO:FOLDER` (such as
`sliderforthewin/Looped-Qwen4-35B-A3B:mlx/default_t2`), whose two files the
server fetches into the Hub cache when it starts, unless `HF_HUB_OFFLINE` is
set (`--offline`): an offline start serves the folder the cache holds, which
`install/models.py prepare --loop-adapter OWNER/REPO:FOLDER` fetches ahead of
it, taking one the cache holds without the Hub. The app's starts, offline,
run that first, so a start with Loop downloads the adapter once, and its log
names the adapter and its passes (`Loop adapter · OWNER/REPO:FOLDER, N
passes`). A folder holds the two files as
[Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
(MIT) ships them in `mlx/default_t2` and `mlx/default_t3`, the recurrence of Jason
Titus's [looped Qwen](https://github.com/jasontitus/loopedqwen-next)
(see [third-party notices](../THIRD_PARTY_NOTICES)). Other Looped-Qwen4 releases,
which store their loops otherwise (merged GGUFs or MLX checkpoints, PyTorch
files, adapters without this manifest), do not load. Its manifest names the
loop: layers 12 to 27 run `num_passes` times a token (two or three), layers 0
to 11 and 28 to 39 once, and the base weights serve every pass. Each pass after
the first starts from an entry that moves the streams that entered the loop
toward the pass before's exit, and adjusts the inputs of layers 15, 19, 23
and 27 by mixers of that exit; the norms, low-rank projections and gates of
both, a file of 24 MB, load as one image (`loop/adapter.bin`) of about twice
that, as the BF16 projections widen to F32.

Each pass's layers keep their own KV and GDN state: the target runs every
layer application as a layer of its own, 72 for three passes, so its KV and
state per token, and its decode work, are about 1.8 times the base model's.
On a 32-core M5 Max, Looped-Qwen4-35B-A3B decodes Qwen4-35B-A3B MLX 4-bit
at 137 tok/s with three passes and 178 with two, where the base model runs
230 (greedy, thinking off, 12 short prompts). A draft reads the last pass's rows of each
layer it reads (layers 19, 23, 27, 31 and 35, which its drafts read, become
applications 51, 55, 59, 63 and 67); though trained on the base model,
RadixArk's draft, from which incoai's was fine-tuned, accepted 54% of its
tokens there against the base model's 47%. An adapter of identity gates
(state and mix gates and gamma 0, kappa 1) gives the base model's tokens
exactly, three passes and all. The adapter's files count in the model's
identity, so neither the base model nor another adapter reuses its cached
prefixes.

Splash runs the release's open-channel recurrence alone: a manifest with
`loop_cd_omega` other than 0 (LoopCD), `mixer_source` other than `core_exit`,
`s_hat_mode` other than `rms_match`, `delta_rms_match` false, `sushi_compat`
true (the release's `sushi` folders), LoRA layers or DFlash bridges, or a loop that is not whole periods of the attention layers
after the PLE layer, is refused, as is any tensor the steps do not read and a
target of another family. Without `--loop-adapter` nothing of the loop runs or
is allocated: Qwen4-35B-A3B serves as before.

## Vision

Vision comes from the target repository: MLX's `vision_tower.*` tensors (or
transformers' `model.visual.*`, as Model Optimizer keeps them, whose patch
embedding is already in the image's order, or MLX-LM's `visual.*`), linking
only `config.json` and the shards holding them, or the GGUF repository's root
projector, a GGUF whose name holds `mmproj` (as `mmproj-BF16.gguf` or
`MODEL-mmproj-BF16.gguf`), chosen by its header: a `clip` projector of the
family's tower's type (`clip.projector_type` or `clip.vision.projector_type`;
`projector_type` in `install/families.py`: `qwen3vl_merger` for the Qwen
families), whose weights are a type that tower takes, in its order of
preference (`projectors`): BF16, F32 or F16 for the Qwen families. A
projector of another type is passed over, whatever its weights. An F16
projector made
from a BF16 tower, llama.cpp's default output, loads exactly: F16 rounds the
smallest BF16 weights onto its subnormal grid, and what that keeps is still a
BF16. The processor configuration (MLX `preprocessor_config.json`, or the
`image_processor` object of `processor_config.json`, where newer Transformers
releases save it; the GGUF's `clip.vision` metadata) must describe the
preprocessing Splash implements for the family's tower, such as
[Hy4-flash's](#hy4-flash-images) (`server/images.py`); it is checked before
any weight download and not installed. The engine's
`vision-check` binds a checkpoint's tower from its shard headers before
download, checking tensor names, types, shapes and quantization. It
takes MLX's affine formats (below) and Muse Glimmer's packed INT4 layout, and
rejects any other quantization, by its scales: MLX's `mxfp4`, `mxfp8` and
`nvfp4` `.scales`, Model Optimizer's `.weight_scale` and fine-grained FP8's
`.weight_scale_inv`. `--language-only` installs the text
without the tower's shards. The engine names the prefixes a tower's
tensors take (its `model-check`'s `vision_prefixes`), by which the installer
tells the tower's shards from the target's. The models of a
family without a vision tower (Flint; `vision` in `install/families.py`) serve
text only: their installation reads no projector, with or without
`--language-only`.

Each patch of a tower attends its whole image, or its window of 32 x 32 patches
in most of Muse Glimmer's blocks. On M5 and later Macs a threadgroup takes 128
patches' queries, 16 a simdgroup, and each simdgroup keeps its scores and their
softmax in the lanes where `matmul2d` leaves them (`dense_attention_lanes_…`). A
barrier every 256 keys holds the eight simdgroups to the same keys and values,
which each would otherwise read from memory again once an image outgrows the
caches: 128 x 128 patches of Qwen4-35B-A3B took a 12-core M6 over 13 s without it
and 4.6 s with it. On M3 and M4 Macs a threadgroup scores 32 patches through its
memory (`dense_attention_…`). Both take the same sums, in fp32, in another order.
The GPU time of an image with the first, against the second:

| Patches | Qwen4-35B-A3B, 32-core M5 Max | Qwen4-35B-A3B, 12-core M6 | Muse Glimmer INT4, 32-core M5 Max |
| --- | ---: | ---: | ---: |
| 32 x 32 | 28 ms (-12%) | 71 ms (-9%) | 93 ms (-6%) |
| 64 x 64 | 145 ms (-24%) | 422 ms (-20%) | 375 ms (-9%) |
| 68 x 120 | 402 ms (-30%) | 1,339 ms (-26%) | |
| 96 x 128 | | | 1,330 ms (-13%) |
| 128 x 128 | 1,267 ms (-35%) | 4,593 ms (-41%) | 1,901 ms (-14%) |

A tower of any family may be MLX affine-quantized (`mlx.core.quantize`: codes
of 2, 3, 4, 5, 6 or 8 bits in groups of 32, 64 or 128, each with a scale `s`
and a bias `z`, `s q + z`), each module in bits and groups of its own or not at
all, as its tensors state them. A projection keeps its codes, scales and biases
as the planes a text target's have ([MLX targets](#mlx-targets)), which the
GGUF prefill tile multiplies on bf16 inputs; where a tower stacks q, k and v
into one projection, each run of one format is a tensor of its own. A position
table, which MLX quantizes with its other embeddings (as
`ukisai/Swift-1.5-4bit-MLX` does), loads as the BF16 nearest each value. MLX
keeps F16 scales and biases where it quantized F16 weights: four-bit groups of
them load exactly, as Q4_1 blocks, and those of other widths round to BF16, as
a text target's do. Rounded to BF16 too, the 4-bit scales of
`lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit`'s tower, whose `v` and MLP
down are 8-bit, moved its embeddings by 1.3-4.9% (relative error, fp32, at
three image sizes and a video group); as it loads they move by 0.4-1.1%, and
with every weight rounded to BF16 instead by 0.5-3.8%. That tower takes 1.72 GB
where its BF16 form takes 3.85, which leaves a 36 GB Mac the model's whole
window of 1,048,576 tokens instead of 774,033. The engine's bf16 arithmetic,
which this tower amplifies (below), sets the two forms' embeddings 3-21% apart
on a 32-core M5 Max: at 32 x 32 patches, the 21%, each is 22% from the fp32
reference, and the reference's own bf16 run 45%. Against its BF16 form, on the
same Mac, it encodes images of 48 to 4,096 patches and a video group in 20%
less to 6% more time on a 10-core M4, 2-16% less on the M5 Max and 11-47% less
on a 12-core M6. Small images spread so on the M4 by how their rows fill the
tiles: a BF16 projection's rows go 64 to a tile, a quantized one's 48 or 32 to
a group, and each tile or group reads all the weights. The 80 patches of a 2 x
40 image take two of either, 128 rows against 80 (20% less time), and the 120
of a 2 x 60 one three groups against two tiles (6% more); from 192 patches on
it takes at most 3% more. Modules of mixed formats cost small images more, as
q, k and v are then dispatches of their own and codes of three, five and six
bits lie in two planes: on the M4 up to 6% in such a tower of Muse Glimmer's,
at 64 patches, and 2.4 ms (16%) in one of Inkling 2's at 48, within 3% from
1,024 on.

Inkling 2's tower loads from each of its sources: its release's checkpoint
(`model.visual.*`), an MLX conversion's (transformers' `model.vision_tower.*`,
unquantized, as `mlx-community/Inkling-2-Mini-4bit` keeps it), either under
`vision_tower.` in `model.visual.`'s place (oMLX's oQ conversions, as
`mlx-community/Inkling-2-Mini-oQ4e-mtp` keeps the release's names, and
thoddnn's nvfp4 conversion transformers' names beside the release's position
embedding and projector) and, beside its GGUFs, an `inkling2v` projector
(`clip.vision.projector_type`), which Unsloth
publishes as BF16, F16 and F32 and ggml-org as BF16 and Q8_0; the installer
prefers BF16, then F32 and F16, and takes Q8_0 last. A checkpoint's patch
embedding orders a patch's values by row, column and channel, which
preparation reorders to the image's channels first, so each source writes the
same image, byte for byte, from the same BF16 values. A Q8_0 projector keeps
its projections in Q8_0: each block's int8 quants and F16 scale, byte for
byte, as the planes a GGUF target's Q8_0 tensor has (329 MiB against the BF16
image's 610), which the GGUF bf16 prefill tile multiplies on bf16 inputs
whatever `--activations` says: rounded to int8 as a target's Q8_0 prefill
rounds them, an image's embeddings moved 4-12% from the BF16 tower's, against
1-2% for the Q8_0 values themselves. On a 16-core M5 Pro the tile encodes a
Q8_0 tower as fast as the dense bf16 tile encodes a BF16 one (156 against
160 ms at 3,072 patches). A Q8_0 tensor that is not a projection's matrix, or
one of q, k and v beside another type, is refused, naming it
(`model/InklingVision.hpp` lays out its image).
Its processor is transformers' `Inkling2ImageProcessor`, whose one
configuration is its class's defaults (a token of 40 x 40 pixels, mean and
deviation 0.5): an MLX conversion, which saves none, is installed with them.
Its `vision_config` may state its patches' side and merge as the release does
(`native_patch_size`, `adapter_merge_size`) or as transformers saves them
(`patch_size`, `spatial_merge_size`).

Inkling 2's images are not resized but padded right and bottom to whole tokens
of 40 x 40 pixels, four 20-pixel patches merged 2 x 2: an image of H x W pixels
takes ceil(H / 40) x ceil(W / 40) tokens (a 640 x 480 chart 192, a 1000 x 620
screenshot 400). A transparent image is composited onto its processor's 8-pixel
checkerboard of greys 204 and 153, after any resize, so its squares stay 8
pixels. The reference pads with -1 on the 0-255 scale, which no byte holds: a
request's padding is zero, and its image span gives the image's own height and
width, past which the encoder takes it as -1. Only an image past the patch
budget the image cap gives (`--max-image-pixels` / 256 patches, 4,096 of its
tokens at the default, llama.cpp's budget too) is resized: its sides scaled
alike, a pixel each at least, to the largest size whose padded tokens fit the
budget. One `<|unused_200054|>` per token stands for it in the prompt, between
`<|content_image|>` and `<|end_message|>`, and its rows take the projector's
embeddings as they are, without the norm the token embeddings get. Its encoder
(`ops::InklingVision`) appends a class token to the patches, runs 23 blocks of
16 heads of 64 with an axial 2D RoPE and LayerScale on the shared dense
operators Qwen's tower runs, and merges the patch rows 2 x 2 into a projector
without biases. Measured against an fp32 tower of the same BF16 weights
(`dev/tools/vision_reference.py`, which matched transformers 5.24's
`Inkling2VisionModel` to within 1e-5), its embeddings were within 0.7% to 1.7%
(relative error), the worst token within 2.0%, at grids of 2 x 2, 2 x 128,
128 x 2, 6 x 124, 20 x 200 and 60 x 60 patches, padded or not; `vision-encoder`
holds a 6 x 8 grid to within 3%.

Muse Glimmer's tower (`ops::VisionTower::MuseGlimmer`) uses the same
encoder for [checkpoints](#muse-glimmers-checkpoints) and GGUF projectors.
A checkpoint stores both frames of each patch in one row, frame first.
Preparation interleaves the frames per channel and pairs the two halves
of each query and key head, including their biases. Meta's packed INT4
tower stores adjacent four-bit codes in each byte, low nibble first.
Each group of 32 has an F16 scale and minimum. The value and MLP down
projections instead use signed eight-bit codes and an F16 scale.
Preparation copies the codes and metadata into the same Q4_1 and Q8_0
planes as the publisher's GGUF projector, without requantization.

A GGUF needs a `clip` projector of type `muse-glimmer-1.5`
(`clip.vision.projector_type`) with one patch embedding tensor per frame,
such as `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` or AtomicChat's F16
projector. For a local GGUF, `--mmproj` can supply a matching two-frame
projector. A projector of type `muse-glimmer`
with one patch tensor, the two frames' sum, is refused. That is the form the
GGUF converter wrote from 2026-10-15 to 2026-12-18 for Muse Glimmer 1.0 and
1.5 alike, bartowski's and djinnn's conversions of 1.5 among them: its header
cannot tell a 1.0 tower, which samples its position table transposed and
pools no video, from a 1.5 one, and a 1.5 file of that form stores the sum as
F32 values BF16 does not hold exactly ([weight
loading](internals.md#weight-loading)). The installer passes it over beside a
`muse-glimmer-1.5` projector, and a source with no other serves text (below).
It derives the `vision_config` its release states from the header
(`gguf.muse_glimmer_vision_config`), and the engine holds it to the tower's
values; the image processor's patch, temporal
frames, merge and normalization the header states are checked as the other
families' are (`gguf.processor_config`); a header that leaves `clip.use_gelu`
out, as most converters' do, takes the GELU its type fixes. Its publisher's projector
holds its q, k, attention output and MLP up projections in Q4_1 and its v and
MLP down in Q8_0, which the image keeps as the planes of a GGUF target's Q4_1
and Q8_0 tensors and the dense GGUF tile multiplies, its projector BF16 and
the rest F32 values BF16 holds exactly (`model/MuseGlimmerVision.hpp` lays
out its image); other publishers' are BF16, F16 or Q8_0. The installer
prefers BF16, then F32, F16, Q8_0 and Q4_1, a projector's precision told by
its tensors' types, not by its file's name.

Its images are resized, as its processor resizes them
(`images.prepare_muse`), into whole tokens of 28 x 28 pixels, four 14-pixel
patches merged 2 x 2: as many as the image holds, or where those pass the cap
(`--max-image-pixels` / 1,024 tokens, 4,096 at the default), as many as the
cap holds at its aspect ratio, of the grids a token under or over that on
either side the one whose ratio is nearest the image's, with the Lanczos
filter; a transparent pixel keeps the colour it stores, as the processor
composites nothing, and a strip so narrow that one row of tokens passes the
cap is refused with a 400. Its template writes `<|patch|>` for an image,
which the server widens to one `<|patch|>` a token between `<|image_start|>`
and `<|image_end|>`. Its encoder (`ops::MuseGlimmerVision`) puts an image's
one frame in both temporal slots of each patch (1,176 values), adds the
32 x 32 position table resampled bilinearly at the patches' centres, a tap
past the table's edge weighing nothing, where Inkling's tower clamps, and runs
50 blocks of 16 heads of 96 with an axial 2D RoPE, by each patch's column and
row counted from 1, each block attending within windows of 32 x 32 patches
but every fourth and the last, which attend the whole image; then it merges
the patch rows 2 x 2, channel-major, into a projector of three matrices
without biases, 6,144 to 4,096, 4,096 to 4,096 and 4,096 to the text width,
an exact GELU after the first two. Its rows keep the reference's window order
from the patches to the merge, so that a window's attention is the shared
dense attention over a view of its rows, and its residual stream stays fp32.
Its output takes no norm of its own: the target's norm of its token rows,
which the model applies to an image's rows too, runs once over every row of a
step, after the image's rows replace their placeholders, and its image rows
take their tokens' positions, as its text model rotates every row of a prompt
at its index, not the positions of an image's grid Qwen's rows take
(`sequentialImagePositions`). This tower amplifies rounding: one image's
output rows have norms of 7 to 2,938, and a bf16 run of the reference
implementation moves the publisher's projector's embeddings of a 36 x 40-patch
image by 18.6% (relative error) from its fp32 run. Measured against that fp32
run (`dev/tools/vision_reference.py`), the engine's were within 4.6%, and a
synthetic projector's of the same widths within 0.43%; `vision-encoder`
holds the publisher's, on each of its fixtures, to 1.5 times the engine's own
error measured there with the attention of M3 and M4 Macs
(`engine_errors.txt`): 2.76% and a worst row of 0.124 for its image, 22.1% and
1.37 for its video group; to twice it under shader validation, which rounds
otherwise. With the attention of M5 and later Macs they are 1.97% and 0.070,
16.6% and 0.96.

It takes video too, in Chat alone ([Images and PDFs](api.md#images-and-pdfs)),
as its processor prepares one: the frames it samples, two a second, at most 600,
in pairs, each resized as an image is into the grid of 56-pixel cells nearest
the video's shape, at most 256 cells, and each pair a group, whose first frame
the tower embeds in its patch embedding's first temporal slot and whose second
in the other, where an image fills both with its one frame, and whose patches it
averages 2 x 2 after its last LayerNorm, before the merge, in fp32: a group of H
x W patches gives (H / 4) x (W / 4) tokens, one a cell. Its template writes
`<|video|>` for a video, which the server widens to `<|vid_start|>`, then for
each group the time of its first frame as text (`Time: 1.5s`) and its tokens of
`<|video|>`, `<|vid_frame_separator|>` between two groups and `<|vid_end|>`
after the last. Each group is an image span of two frames, whose pixels are both
frames, and counts as one of the request's images. A start stages a whole
video's groups at once, for which the engine's staging limit has room for one
video at the format's most (600 frames of 256 cells), so it is the 64 MiB upload
that bounds a video: about 1.8 to 4.5 minutes of a real 720p clip at 2 to 5
Mb/s; 600 frames are 5 minutes at two a second, and a longer video's frames are
spread out to 600 ([Images and PDFs](api.md#images-and-pdfs)). A 5-minute 720p
clip is 300 groups, 75,600 tokens and 1.42 GB of pixels, whose 300 encodes and
prefill come before its first token; where its cached prefix holds the video, a
second question about it takes neither again. On the publisher's projector a
group of 36 x 8 patches came within 22.1% (relative error) of the fp32
reference's, whose own bf16 run is 33.3% from it, and with its two frames
swapped 84.7%, which the test refuses; a synthetic projector's within 0.40%. The
decoder's sandbox was checked on macOS 27.0 and 26.5.2.

A tower's sources are all written into one image, which its encoder
(`ops::ImageEncoder`) reads: BF16 tensors are
copied, F32 or F16 tensors are converted under the exact-BF16 rule of
[weight loading](internals.md#weight-loading), and quantized projections keep
their formats' planes.
Unsloth's mmproj stores its 1-D tensors, patch embedding and position table as
F32, all of them BF16-exact, and loads byte-identical to the MLX tower.
MLX towers of other than affine quantization, deepstack projectors and tensors
the tower does not use are rejected. The installer has the engine prepare a tower once its files
are downloaded, as every start prepares it (the engine's `vision-check`, under
a second and the image's memory): a tower it refuses, a GGUF projector of
names it does not bind, or either of a weight that is not exactly a BF16,
which headers do not show, is refused at installation, naming
`--language-only`, not at every start; a checkpoint's tower of names it does
not bind is refused before its download.
Inkling 2, which 1.7.2 served as text only, serves text instead, as from a
source without a tower Splash serves (a GGUF repository without an `inkling2v`
projector, a checkpoint without its tower): the installation records why
(`vision_unavailable`, for the Hub's listing of its commit), which later starts
do not ask again until the commit moves, or until a release's towers read more
sources than those that refused it (`tower_sources`). An Inkling 2 installation
that 1.7.2 made, text only, takes its tower in at its next start that reaches
the Hub (a GGUF repository's projector downloads), and so does one of either
family that 1.9.1 or earlier left text only for its MLX affine tower; offline,
or where its tower cannot download, it goes on serving text and is updated
otherwise as before. An installation with an MLX affine tower records
`tower_sources` too, which 1.9.1, whose engine refuses that tower, takes for an
invalid record: on the same models folder it installs the model again from the
Hub cache, text only (a Qwen model it refuses, naming `--language-only`), and
the next start of this version that reaches the Hub takes the tower in again,
neither downloading anything. Muse
Glimmer serves text so too, from a source that holds no tower Splash loads: a
GGUF repository with no projector or only a `muse-glimmer` one of one patch
tensor (above), as bartowski's and djinnn's of 1.5 hold, or a checkpoint
with an unsupported vision tower ([Muse Glimmer's
checkpoints](#muse-glimmers-checkpoints)).

A prefill command encodes the images whose rows begin in it, from no cached
rows, in a command of its own, and is submitted once that command has
completed: an encode takes about 0.3 s for a 1000 x 1400 page on an M5 Max
and seconds for a 4-megapixel image on a small GPU, which the scheduler,
timing it apart, counts in what the prefill owes decoding requests and
leaves out of the measured time it sizes later prefill commands by, and
which Metal would count against the 5 s it gives the prefill command's first
Neural Engine wait ([Host steps](internals.md#host-steps)).

`--language-only` links and loads no vision weights and removes them from
memory accounting. It skips a GGUF's mmproj download and an MLX shard that
holds only the tower (OptiQ keeps the tower in a subdirectory shard of its own);
vision tensors in the language model's shards download with them. The native
Ready event
announces vision only when the model loaded it. Without it, image and PDF input
fails with a 400 naming the modality. Every API shape converts its media to
image and file parts, and message normalization, the one place that accepts or
rejects them, checks before any image is decoded or PDF rendered, in user
turns, tool results and stored Responses history alike. `/status` and
`/v1/models` report `vision: false` and `input_modalities: ["text"]`, and the
launchers configure OpenCode, Hermes and Pi without attachments.

## Tokenizer and chat templates

An MLX target's configuration, tokenizer files and chat template come from its
resolved snapshot: its tokenizer files all from its root, or, where only
`tokenizer-compat/` holds a `tokenizer.json`, all from there, as Qwen4's
release and the checkpoints made of it keep a transformers tokenizer beside
the tiktoken one at their root, whose remote code Splash does not run. A
checkpoint of a family's release that holds only the release's tiktoken
tokenizer, `tiktoken.model` without `tokenizer-compat/` (as some Qwen4
fine-tunes ship), takes every tokenizer file of the release's
`tokenizer-compat/`, at the commit its family names
(`families.TokenizerRelease`: `Qwen/Qwen4-35B-A3B` for Qwen4-35B-A3B), once
each file of its tiktoken tokenizer has the SHA-256 the family records of the
release's: `tiktoken.model`, `tokenizer_config.json`, and the remote code that
tokenizes and renders a chat with them (`tokenization_qwen4.py`,
`encoding_qwen4.py`): its tokenizer is then the release's, whose transformers
form `tokenizer-compat/` is. A `chat_template.jinja` of its own beside
them renders its chats instead, which the installation says where it is not
the release's. The check runs before its draft is asked for or downloaded;
`model.json` names that release as a third source, `tokenizer`, whose
snapshot the installation pins. Any other such checkpoint, and one of a
family without a release, is refused. A local model directory takes the
release's files from the Hugging Face cache only, and a refusal names the
`hf download` that fetches them. For
GGUF, `install/gguf.py` reads the selected file's
metadata without mapping or decoding weight tensors. Vocabulary IDs, BPE merge
ranks, control/user-defined token types, BOS/EOS/padding IDs and template text
come from that file; the supported profiles supply the pre-tokenization
algorithms: `gpt2/qwen35` NFC and Qwen's split, `gpt2/qwen4` Qwen's split
without a normalizer and with `ignore_merges` (as Qwen4's tiktoken tokenizer
and its `tokenizer-compat/tokenizer.json` encode), `gpt2/flint` Flint's three
splits (digits in runs of up to three, runs of Han and kana, then o200k's
pattern) without a normalizer, `gpt2/inkling2` (Inkling 2's, and Muse
Glimmer's in its publisher's, Unsloth's and lmstudio-community's GGUFs)
o200k's pattern alone without a
normalizer, its BPE taking a piece its vocabulary holds whole as that token
before any merge (`ignore_merges`), and `gpt2/llama4`, the GGUF converter's
label of an o200k tokenizer, which the other GGUFs of Muse Glimmer state, the
same pattern with its pieces made by their merges alone, each before
byte-level BPE, as the release's own tokenizer.json has them. Muse Glimmer's
vocabulary holds no piece whole that its merges do not make, so the two
encode its texts alike. Unknown profiles, malformed metadata
and automatic EOS insertion are rejected, with no cross-repository
fallback; GGUF sidecar tokenizer/config files do not override embedded metadata.
A header that inserts its BOS (`tokenizer.ggml.add_bos_token`) derives a
tokenizer that sets the BOS before a text encoded with its special tokens, as a
raw completion's prompt is. A rendered chat prompt is encoded without them and
has the BOS only where its template writes it, so such a header is rejected
unless its chat template names `bos_token`.
Model geometry is translated from the same metadata, subtracting any declared
MTP layers from the layer count. Only the header is read before the download.
The tokenizer and configuration are derived from the downloaded file once and
cached under `models/.metadata`, keyed by the size and digest of each source
GGUF, `gguf.ADAPTER` and the `tokenizers` version; publication is
atomic and entries are hash-checked on use.

Request preparation merges the leading system and developer messages into one
system message, joined by a blank line: Responses instructions and developer
items, or an Anthropic `system` and a leading system message. A system message
after that, as agent clients send when they change instructions during a
conversation, renders where it occurs as a system turn in the template's own
markup. The tools a Chat system message carries ([tool calls](api.md#tool-calls))
are declared after the top-level tools where it leads, and where it occurs,
ahead of its text, where it follows another message and the template can
declare tools there (below).

A message whose content is several text parts, as Messages text blocks,
Responses `input_text` parts or Chat text parts, reaches the template as those
parts where the template frames each part on its own, as Inkling 2's writes
each as a message of its own, and as their text joined with nothing between
them where it does not: Qwen's templates join them so themselves, and Flint's
reads text alone. The startup probe finds which: it renders a conversation
with each message's text as one part, as two parts, and as those two joined. A
merged system message keeps each merged message's parts so, with a blank line
between one message's text and the next's as before.

Responses and Messages history replay an assistant turn as one message whose
text precedes its calls, the order the chat template renders, even where the
response wrote text after a call.

Only the chat template writes control tokens. A tokenizer finds the tokens it
adds beside its vocabulary wherever a prompt spells them: the turn and role
tokens, `<tool_call>`, `<tool_response>`, `<think>`, an image's
`<|image_pad|>`. Text that only quotes one, as a tool result showing a
parser's `tool_call_start = "<tool_call>"` does, would reach the model as the
token itself, and a `<|im_end|>` in a fetched page as the end of its turn. So
request preparation marks every added token of the tokenizer, special or not,
where it begins in all that a request gives the template: the content of
messages of every role, an assistant's reasoning and calls, tool results, tool
definitions, `chat_template_kwargs`, a PDF's text and a judgment's row. It
marks one a text spells whole, and one the text's end cuts off, which the
characters the template writes next could complete: Qwen's templates write `>`
after a call's name and after each of its argument's names, so a name ending
in `<|im_end|` would end the turn, and a message's text parts follow one
another. The prompt encodes each marked one as its characters, as a tokenizer
that had not added it reads them, so the tags the template writes itself are
the prompt's only control tokens, and each `<|image_pad|>` among them is one
the template wrote for an image. A prompt that quotes nothing encodes as the
tokenizer encodes it, token for token, but for
[replies this server generated](api.md#output-limits-and-streaming).

Muse Glimmer also quotes `<|`, `<image>` and `<video>` in caller text.
Its template would otherwise insert a space in a literal path such as
`parsers/<|im_end|>.py`. Tool and parameter names in XML attributes keep
the template's entity escaping.

The template renders marked text as any other text, so it finds no tag in a
request either. Several templates read tags there: Qwen's take a user message that is one
`<tool_response>…</tool_response>` block for a tool's result where they look
for the last question, Qwen3.6's split an assistant's content at `</think>`,
and Flint's deletes `<think>` and `</think>` from a message and rewrites its
role tokens. Each stays the text the client sent. A client sends an
assistant's reasoning as `reasoning_content` and a tool's result as a `tool`
message, which the template frames itself. Flint's template also deletes
U+0000 from a message, which would write whole a token the text spelled around
one, where nothing was marked: a U+0000 in a request's text reaches every
template as U+FFFD. With the templates of the families Splash serves, no text
of a request is then a token. What remains is a
[custom template](#custom-chat-templates)'s own doing: one that deletes or
rewrites characters of a text it is given, or that itself writes the first
characters of a token before a text, can still put a token together. A text
completion's prompt and `/tokenize` are raw text, in which a special-token
string is its token and a U+0000 stays.

Startup refuses a tokenizer whose added tokens it could not keep out of a
request's text, before the native runtime starts: one without a
`tokenizer.json`, one that finds an added token other than as its literal text
(normalized, stripping the space around it or matching whole words only) or
adds one of a single character, and one whose pipeline is not byte-level BPE
behind regex splits with NFC or no normalizer, where the text between two
added tokens might not encode on its own. The tokenizer Splash derives from a
GGUF is always one it serves.

`server/chat_templates.py` probes each of the tokenizer's templates, including
each named variant such as `tool_use`, once at startup, right after the
tokenizer is validated and before the native runtime starts, so a tokenizer
without a template Splash can serve stops startup before any weights load. The
probe renders a canary conversation whose later system message carries a
marker. Startup logs the outcome (`Chat template · ...`), and `/status` reports
it as `chat_template.later_system`:

- `native`: the marker renders in place; the template is used unchanged.
- `patched`: the template rejects the message (the official Qwen templates
  raise) or drops it (Unsloth's Qwen3.6 GGUF template skips it). Jinja's own
  parser finds the construct responsible: the `raise_exception` in the message
  loop's system branch, or the loop condition that excludes system messages.
  The patch renders the message there with the block the template gives a
  leading system message, and is kept only if ordinary conversations (with and
  without tools, every reasoning effort from `none` to `max`, preserved
  thinking, tool calls and results, images), each rendered as requests render
  it, are byte-identical and the canary renders in place.
- `unsupported`: the template renders the message out of place, has no single
  such construct, renders something before its system block (such as a BOS
  token), or its patch failed a probe. A request with a later system message
  fails with a 400 instead of losing it.

The probe also finds whether the template can declare the tools a later
system message carries where it occurs. Jinja's parser finds the template's
block for tools, the one `if` outside its message loop whose condition reads
`tools`, and a copy of it goes to the start of the loop, for a system message
that carries tools, with `tools` set to the message's. Requests that carry
such a message render with the copy, which is kept only if, under every
option the patch is verified under, a declaration after an answer (with and
without a system prompt) and after a tool call and its result renders as the
conversation without it, with what the template declares the same tools with
at the top level between the turns before and after it. Where the template
renders the earlier turns otherwise once a later one follows, as Qwen3.6's
does unless `preserve_thinking` is true, no prefix stays to keep, and the
probe checks none. Startup logs the outcome on the same line (`declares later
tools in place` or `with the top-level tools`), and `/status` reports it as
`chat_template.later_tools`, `in_place` or `top_level`. Inkling 2's and
Flint's templates keep the copy. The Qwen templates' tools block also writes
the system prompt, and Qwen3.8's the reasoning instructions, which a copy
would write again, so their later system messages' tools are declared with
the top-level tools, as are those of a template without such a block, or one
that declares tools after the conversation, and Muse Glimmer's, whose system
message also names each tool among the recipients its model may write to:
that request is served, and reads its prompt again from the tools on.

Every request, including image placeholder, token-count and judgment
(`/v1/judgments`, `/v1/systemone`) rendering, uses the template chosen at
startup; tokenizer files and the tokenizer object are unchanged. The probe's
upstream fixtures are in `dev/tests/fixtures/chat_templates/`.

## Custom chat templates

On the Mac app's Server screen, right-click the model (or hover over its row
and click **…**) and select **Choose Chat Template…**. Pick a Jinja file.
The change takes effect the next time that model starts. To switch back,
open the same menu and select **Chat Template → Use Default Chat Template**.

`--chat-template-file FILE`, of `splash serve` or the server, names a UTF-8
Jinja file that every request renders with, in place of every template the
tokenizer defines, `tool_use` included; without it, the tokenizer's templates
serve as before. The server reads the file once at startup, probes it as it
probes the tokenizer's, and logs its path (`Chat template file · ...`); a
later change to the file takes effect at the next start. A file that cannot be
read, is not UTF-8 or is blank stops startup, as does a template that would
serve no request, before any weights load: one transformers cannot compile
(the error names the line), one that cannot render a question, a follow-up or
a tool result (the error names the first of them it cannot, with the
template's own error), and one whose prompts for the three do not end with one
generation prompt, which every request's prompt must end with. Splash never
falls back to the model's templates.

The template supplies formatting alone: the vocabulary, special tokens and the
[chat format](#chat-formats) the output is read in remain the model's.
Whether a request thinks, and what `/v1/models` reports of reasoning, follow
the generation prompt the template renders for the request's effort, as with
the model's own. Startup does not check that the template writes the family's
format, so that is the template's to keep: the server reads tool calls only in
the family's layout, whatever layout the template shows the model, and serves
an image only where the template writes the family's image placeholder
(`<|image_pad|>`) once for each image of the request, in their order. The
server takes each placeholder among the prompt's tokens for an image's, a
request's own text being no token, and widens it to that image's tokens; a
request whose placeholders and images differ in number fails with a 400.
Preparation is unchanged: a GGUF still needs a chat template of its own.

The template must also write each text of a request as it is given. Request
preparation sets a mark inside every added token that a text begins and takes
the marks out of the rendered prompt
([tokenizer and chat templates](#tokenizer-and-chat-templates)), so a template
that changes a text's case, cuts it or replaces characters in it leaves a
broken mark in the prompt: `{{ message.content | upper }}` writes
`<__SPLASH_QUOTED_…__TOOL_CALL>` where a message quotes `<tool_call>`. One
that deletes characters inside a text, trims a text before characters of its
own that would complete a token, or writes a token's first characters itself
before a text can put together a token the request only quoted. Writing a
text as JSON (`tojson`), joining it to others, trimming it before a token or a
line break of the template's own and testing it leave it as it is; a test for
a tag in a text finds none, as in the model's own templates.

## Chat formats

Each family's model frames its reasoning and lays out its tool calls in a
format of its own, a value of `server/chat_format.py` that `families.FAMILIES`
names for the family. The server reads and constrains a model's output in the
format of the family its installation found, which the assembly records:

- Qwen's (`QWEN`): the generation prompt opens a think block where the request
  thinks, calls are Qwen3-Coder's XML (`QWEN_XML`), and `<|endoftext|>` and
  `<|im_end|>` stop.
- Flint's (`FLINT`): the generation prompt is `<|assistant|>` alone, and the
  model opens a think block itself, as its first token, when it reasons; calls
  are GLM-4.7's argument tags (`GLM_ARGS`),
  `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`,
  each tag a token; `<|end_of_text|>`, `<|user|>`, `<|observation|>` and
  `<|developer|>` stop.
- Inkling 2's (`INKLING2`): the template appends no generation prompt, and the
  model opens each of its messages itself, `<|message_model|>`, a content kind
  and its text, closed by `<|end_message|>`; it may name a message before its
  kind, `<|message_model|>NAME<|content_thinking|>`, and the kind decides the
  block whatever the name, as the vendor's `response_template` reads it:
  reasoning in `<|content_thinking|>` blocks, which may come again after text,
  the answer in `<|content_text|>` blocks (a `<|content_tool_error|>` or
  `<|content_invoke_tool_text|>` block is the answer's too), every tag a
  special token; calls are a JSON object in the model's message named for the
  function (`INKLING2_JSON`),
  `<|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>`;
  `<|content_model_end_sampling|>` stops.
- Muse Glimmer's (`MUSE_GLIMMER`): the generation prompt writes
  `<|start|>assistant`, and the model each of its messages from there,
  ` to=RECIPIENT<|message|>` and its text, the two tags special tokens and
  the recipient text between them; `<|eom|>` closes a message that another
  follows, and the stop token `<|eot|>` the turn's last. A message to `self`
  is reasoning, which may come again after text and which a thinking budget
  caps by its header; one to `user` is the answer and ends the turn, and one to
  `commentary` is the answer's text too, what the model tells the user
  before and between its calls: a blank line sets the texts of two messages
  apart in the one text a client reads. Where a grammar lets no call start
  (`tool_choice` `none`), it lets no message to `commentary` come either:
  the turn is its reasoning and its answer. A message to a tool the request
  declares is that tool's call, its arguments read from the call's block
  (`MUSE_ATEM`), `<atem:function_calls>`, `<atem:invoke name="NAME">`, an
  `<atem:parameter name="KEY">VALUE</atem:parameter>` for each argument,
  `</atem:invoke>` and `</atem:function_calls>`, a line each, the names
  attribute values and a value as it is; one that writes its arguments some
  other way is the call without them, as a call written wrong is in every
  format. A message to any other recipient is a call where it holds that
  block, to the tool the block names or else to the recipient, and text, its
  header with it, otherwise. A tool named `self`, `user` or `commentary`
  cannot be offered. A request's stop strings are searched for in the text of
  the messages, not in a header's recipient, which no client receives: `user`
  does not end the output at the answer's header. `<|end_of_text|>` and
  `<|eot|>` stop.

A format holds the model's vocabulary and the engine's stop tokens, which are
its target layout's; the tags that open and close its reasoning (`<think>` and
`</think>` for Qwen and Flint), with their tokens where the model opens its
reasoning itself, and those that frame its answer's text where it has any,
each frame and its close the format's visible tags, with text at most between
two of them, which grammars write as their tokens and that text (a frame that
text begins or ends, which text could spell, is refused where the format is
defined); what the generation prompt writes of the model's first message,
where it writes its start, and whether the turn's stop token closes the
turn's last message, each message then closing only where another follows;
the call syntax, with the tags a call opens and closes with and the token of
its opening, its arguments either tags around each argument or one JSON
object, after a header that names the function, whose keys for the name and
the arguments the syntax states (`"name"` and `"args"` for Inkling 2; a syntax
that lays a call out otherwise is refused where it is defined), where a call
of tags may name its function again, hold the names in its tags as attribute
values and set its arguments in a block of their own inside the message that
names the function, which is then, where it names no tool the request
declares, a call only where that block opens, and text otherwise; whether the
model opens its own message; the special tokens decoding
keeps in the text it reads (`visible_tags`: Inkling 2's tags, Muse Glimmer's
`<|start|>`, `<|message|>` and `<|eom|>`, every other special token, its stop
token among them, decoding to nothing); and the
special token after which prompt tokenization reuses a cached prompt's tokens,
`<|im_end|>`, `<|assistant|>`, `<|end_message|>` or `<|eot|>`. Startup checks
that the tokenizer encodes each as the format has it, and that it can keep its
added tokens out of a request's text ([tokenizer and chat
templates](#tokenizer-and-chat-templates)). Grammars write reasoning and calls
as the format lays
them out: Flint's optional think block may come before any constrained output,
and its tags, which the grammar compiler takes as tokens rather than text, are
written as their tokens. A model that opens its reasoning itself closes it
before a call, so a `<tool_call>` inside its think block is reasoning, as
Flint's own parser reads it. A call of JSON arguments streams them as the
model writes them, after the object's name, and its grammar writes them to
the tool's schema as JSON; where the format frames the answer's text, a
grammar's text and JSON answer are written in that frame. Where a message
closes only if another follows, a grammar writes the turn as messages with
their close between them: the reasoning and the text of a turn that goes on,
in the frame the format names for it, before a call and between calls, and
the answer last. Beside a response schema that text is left out, and the
reasoning alone comes before a call or the JSON answer: the first text of
such a turn is read as the answer's JSON.

Inkling 2's template renders as shipped, and tells the model the request's
effort in a system message before the first message that is not one
(`Thinking effort level: 0.9` unless the request names one; none and
`enable_thinking: false` render 0): `/v1/models` lists its efforts, and
`--reasoning-effort` sets every request's. A thinking budget caps all the
reasoning the model writes: each block it opens with `<|content_thinking|>`,
after `<|message_model|>` and any name, counts against it, and once it has
run out, the engine closes the open block with `<|end_message|>` and the model
opens no other, so it answers or calls a tool next. Reasoning the model writes
after text stays where it is in Messages and Responses, and joins the rest in
Chat Completions' `reasoning_content`.

Flint's template renders as shipped: its roles, the tools block it adds before
the first message that is not a system message, and where a later system
message declares tools, each assistant turn's reasoning and calls, and tool
results as `<|observation|>` turns. Request
preparation merges leading system and developer messages into one system
message for every family, so a developer message renders as `<|system|>`.

Muse Glimmer's template renders as shipped: its BOS, then a system message it
always writes, with the request's system text, its tools, the JSON schema of its
response format ([structured output](api.md#structured-output)), its effort as a
reasoning strength and the recipients the model may write to; each turn's
messages by their recipients, an assistant's reasoning to `self`, its text to
`user`, or to `commentary` before its calls, and each call to its function; a
tool's result as a `tool` turn of the tool's name, which it finds by the
result's `tool_call_id` ([tool calls](api.md#tool-calls)); and the generation
prompt `<|start|>assistant`, after which the model writes its first message's
recipient. A later system message renders where it occurs. The efforts it takes,
and what turns the model's reasoning off, which nothing in the template does
(`Frontend._reasoning_off`, `ChatFormat.answer_opening`), are under [default
reasoning effort](server.md#default-reasoning-effort). Otherwise the model opens
its reasoning itself and may reason again after text, as Inkling 2's does; its
reasoning stays where it is in Messages and Responses, and joins the rest in
Chat Completions' `reasoning_content`. A thinking budget caps all of it: each
message the model writes to `self` counts against it, found by its whole header,
and once it has run out the engine closes the open message with `<|eom|>` and
never selects `=self` after `<|start|>assistant to`, so the model writes its
next message to another recipient ([thinking token
budget](server.md#thinking-token-budget)).

## Local model files

`splash serve --model-dir PATH` prepares the target at `PATH` with
`install.local.prepare_local_model` and starts the server on the directory it
returns. `PATH` names a GGUF file, any part of a split GGUF, a directory
holding GGUF targets of one name, or an MLX model directory. It names the target
directly, rather than a library to search by repository ID:

```sh
splash serve --model local/qwen \
  --model-dir /models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --draft-model /models/Qwen3.8-27B-DFlash2 \
  --mmproj /models/Qwen3.8-27B-GGUF/mmproj-BF16.gguf
```

`--model` remains required in `OWNER/REPO[:VARIANT]` form as the API's model
name; it selects no files and makes no Hub request in this mode. Preparation
never contacts the Hub, whether or not `--offline` is set. `--draft-model`
must name a local compatible DFlash2 draft directory, or for Hy4-flash its
DFly2 GGUF file, the GGUF it borrows an MTP block from
([Hy4-flash](#hy4-flash)), or each of the two; without one, the family's
released draft must already be in the Hub cache at the commit its default
branch records, as `hf download REPO` or `splash serve` leaves it, or, where
the cache lacks it or holds only part of it, a draft the family named before
([Drafts](#drafts)): `RadixArk/Qwen4-35B-A3B-Dflash2` for Qwen4-35B-A3B, with
a line naming it and the `hf download` of the family's own, which the next
start takes. A missing draft is refused with its download instruction; it is
never downloaded implicitly.

`--mmproj` supplies a local GGUF vision projector of the family's tower's
type, BF16, F32 or F16 (or Q8_0, for Inkling 2; Q8_0 or Q4_1, for Muse
Glimmer). Without
one, a GGUF serves text only. An MLX target uses its own vision tower unless
`--language-only` is set. `--revision` and `--draft-revision` cannot be
combined with `--model-dir`, and `--mmproj` requires `--model-dir` and cannot be combined with
`--language-only`. `--lora` names the directory of a
[LoRA adapter](#lora-adapters) for a local or Hub target.
Files are linked, and each start prepares them again under
the same validation, publication and lifetime rules described below.

An application that downloads models itself prepares them for the server
with `install.local.prepare_local_model`, the installer's one public
interface, and starts the server on the directory it returns. It runs in
Splash's own Python (`.venv/bin/python` in a checkout, `python/bin/python3`
in a release) with the checkout or release root on `PYTHONPATH` and, since a
release's Python reads the user's site-packages ahead of its own, with `-s`;
it makes no network request:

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

`--model` is the ID the API reports, in `OWNER/REPO` form, and `--binary` the
engine of the same checkout or release (`build/splash` in a checkout). The
server takes the [server options](server.md#server-options) of `splash serve`; the
model's source options (`--revision`, `--draft-model`, `--draft-revision`,
`--language-only`, `--offline`, `--lora`, `--mmproj`) are `prepare_local_model`'s arguments instead,
or have no use.

- `target`: a GGUF file, any part of a split GGUF naming all its parts,
  which lie beside it; or a directory whose root holds an MLX model or else
  GGUF targets of one name ([GGUF targets](#gguf-targets)), beside any
  projectors named `mmproj`.
- `draft`: the directory of a DFlash2 draft ([Drafts](#drafts)); for
  Hy4-flash, its DFly2 GGUF file, the GGUF a target without an MTP block
  borrows one from, or a pair of the two ([Hy4-flash](#hy4-flash)). Without
  one, the family's released draft is taken from the Hugging Face cache, at
  the commit last recorded there for its default branch, as `hf download
  incoai/Qwen3.8-27B-DFlash2` and `splash serve` record it, or where the
  cache lacks it or holds only part of it a draft the family named before
  that it holds whole.
- `mmproj`: a GGUF target's vision projector ([Vision](#vision)); without
  one, a GGUF target serves text only, and a target of a family without a
  vision tower refuses one. An MLX target serves images with the tower in
  its checkpoint unless `language_only=True`.
- `lora`: the directory of a PEFT LoRA adapter trained for the target
  ([LoRA adapters](#lora-adapters)), which the engine applies as it runs.
- `models_dir`: where prepared models are kept, Splash's own models
  directory by default ([files Splash writes](server.md#files-splash-writes)).

The files are checked as a download is, by the engine's `model-check` on their
metadata and headers, a GGUF's or a checkpoint's shards' ([Upstream model
loading](#upstream-model-loading)) and its `vision-check` on a vision tower's
weights ([Vision](#vision)). When Splash cannot serve them without a
download (a missing file or split part, an unsupported format, a draft of
another model), a `ModelError` names the file and the reason. The directory
returned is an assembly of links to the files ([Installation](internals.md#installation)),
which never changes. Preparing the same files again returns it, reading only
their metadata, sizes and modification times and a vision tower's weights, which the engine
prepares at every preparation, in under a second; the first preparation reads
each file outside the Hugging Face cache once, for its digest. Once a file
changes, or a download moves the draft's default branch, preparing again
returns another directory: restart the server on it. The server holds the
directory it serves until it exits; one that no preparation returns any more
is removed only once no server holds it. The server takes the installation
lock of `models_dir` to hold it when it starts, so it needs write access
there.

`prepare_local_model` and `ModelError` keep their names, parameters,
defaults, results and errors across the releases of one major version; a
release may add keyword parameters whose defaults keep that behavior.
Nothing else in `install/` is public, nor is the layout of the prepared
directory, which is the server's and the engine's of the release that
prepared it: after an upgrade, prepare again, as `splash serve` installs at
every start.

## LoRA adapters

`splash serve --lora DIR` applies one PEFT adapter to a Hub or local target.
Pass a local directory containing `adapter_config.json` and
`adapter_model.safetensors`. The [desktop app](package.md) can also fetch
these files from Hugging Face. Use an adapter trained for the selected target.

The app keeps a record of each downloaded adapter or draft by Hub commit.
A complete download works offline. If a file goes missing or fails validation,
download the component again while online. As long as the local Hub cache
still points to the same commit for `main`, Splash repairs that commit,
including `mask_embedding.safetensors` for drafts that supplied it. If the
cached branch has moved, the new download can select another revision.
A failed download leaves the current selection in place.

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --offline \
  --lora /models/my-adapter

splash serve --model local/qwen-coder \
  --model-dir /models/Qwen3.8-27B-4bit \
  --lora /models/my-adapter
```

Splash leaves the base weights intact. For each adapted projection it
computes `W x + scale × B (A x)`, keeping the adapter matrices in BF16.
This preserves small corrections that could disappear if merged into
quantized weights. The prepared model records the adapter's digest, so a
retrained adapter gets separate SSD cache entries. Restart the server to
switch adapters. Omit `--lora` to serve the original model.

Each module has one `.lora_A.weight` and one `.lora_B.weight`, F32, F16 or
BF16, of the shapes its projection and rank require. After the optional
`base_model.model.` prefix, both tensors must name the same module. A
decoder module follows `layers.N.`, `model.layers.N.` or
`model.language_model.layers.N.`, where `N` is the layer number. The head's
whole name is `lm_head`.

In `adapter_config.json`, `rank_pattern` overrides `r` and `alpha_pattern`
overrides `lora_alpha` independently for each module. Ranks are integers
from 1 to 256. Alpha and the scale (`alpha / r`, or `alpha / sqrt(r)` for
rsLoRA) must be positive and finite. Each pattern key matches the module
name after the optional prefix or a suffix starting after a dot, such as
`linear_attn.out_proj`. A key must contain one or more letters, digits,
underscores or dots. As in PEFT, each dot in the key matches any one
character. If two keys in the same pattern give one module different
values, Splash refuses the adapter.

Splash accepts the following modules. For example, the query projection
on layer 3 is `layers.3.self_attn.q_proj`.

| Component | Module prefix | Projection names |
|---|---|---|
| Attention | `self_attn.` | `q_proj`, `k_proj`, `v_proj`, `o_proj`; Muse Glimmer's `gate_proj` |
| GDN | `linear_attn.` | `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj` |
| Dense FFN | `mlp.` | `gate_proj`, `up_proj`, `down_proj` |
| MoE shared expert | `mlp.shared_expert.` | `gate_proj`, `up_proj`, `down_proj` |
| Vocabulary head | None | `lm_head` |

Muse Glimmer keeps the attention's output gate in a module of its own,
`self_attn.gate_proj`, beside the FFN's `mlp.gate_proj`. Splash tells the
two apart by their prefix, so a name without one is refused. The Qwen
families' `q_proj` holds that gate, and they take no `self_attn.gate_proj`.

Shared expert updates require Qwen4-35B-A3B or Qwen3.8-Flash-Next with
looping off. An adapted shared expert runs separately on the GPU, which
can increase the time per token.

Routed experts (`target_parameters`), other families' shared experts,
Inkling 2's and Hy4-flash's layers, vision towers and multi-token
prediction heads take no updates. Splash checks the configuration before
the tensors. It refuses the whole adapter for settings such as DoRA, a
bias, `modules_to_save` or `fan_in_fan_out`, for an unrecognized tensor
path, a missing or duplicate matrix or a mismatch with the target's
projections. For selected layers (`layers_to_transform`, with or without
`layers_pattern`), Splash applies the modules the checkpoint holds.

Splash applies the saved A and B matrices to the original base weights.
It accepts boolean `init_lora_weights` values and the `gaussian`, `eva`,
`orthogonal`, `mica` and `nora` initializers. For PiSSA, OLoRA, CorDA or
LoftQ, export a standard LoRA update for the original base model before
loading it. Editing the configuration alone does not convert the weights.

An adapter trained on the unquantized model works with supported GGUF and
MLX quantizations of that model. For Qwen4-35B-A3B, choose a GGUF or MLX
affine checkpoint when using LoRA. [oQh v2](#oqh-v2) checkpoints cannot
load an adapter, even one that targets only `lm_head`. If the adapter uses
its own chat template, [select that template](#custom-chat-templates) too.

The DFlash2 draft uses the original weights, including the original
vocabulary head. The adapted target checks every proposal. If the adapter
changes which tokens the target prefers, it may accept fewer draft tokens.

If the adapter changes any dense FFN gate, up or down projection, Splash
runs the dense FFNs on the GPU. Adapters that leave these projections
unchanged can still use [Neural Engine prefill](internals.md#neural-engine-prefill).

Splash pads adapter ranks to multiples of 32. Active adapters stay in memory
when `--idle-release` or `POST /v1/memory/release` releases the base weights.
See [LoRA updates](internals.md#lora-updates) for the compute and memory
requirements.

## Splash packages

Splash packages, such as `incoai/Qwen3.8-27B-Splash`, are the prebuilt format
of earlier releases, which Splash no longer loads. A `--model` that names one,
installed or on the Hub, stops and names the MLX model of its family to serve
instead: `mlx-community/Qwen3.8-27B-4bit` or
`mlx-community/Qwen3.6-35B-A3B-4bit`, which load the packages' weights byte for
byte but for the 27B's GDN decay vectors, each within a float ULP. For an
installed package it also names the Hub cache folder holding the package's
files, which nothing reads any more and can be deleted. A package is
recognized by its `manifest.json`, which names the package format.
