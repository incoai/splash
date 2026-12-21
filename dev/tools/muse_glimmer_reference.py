#!/usr/bin/env python3
"""fp32 reference forward of Muse Glimmer, read from a GGUF or a checkpoint.

This is the executable specification Splash's Muse Glimmer target is graded
against. It reads a GGUF of the ``muse-glimmer`` architecture with gguf-py,
which also dequantizes its tensors, and runs the forward pass of the
checkpoint's reference implementation entirely in numpy fp32, one layer and
one projection at a time, so that it never holds more than one projection's
weights:

- the token table's rows, RMS-normed without a weight and not scaled. Every
  RMSNorm is ``x * rsqrt(mean(x^2) + eps) * w`` with the weight the GGUF
  holds: for a layer's four norms its converter stored ``1 + w`` of the
  checkpoint's weight, for the final norm the weight itself;
- per layer, ``x += post_attention_norm(attention(attn_norm(x)))``, then
  ``x += post_ffw_norm(ffn(ffn_norm(x)))``. The two norms that end a sublayer
  have an epsilon of their own, 1e-8, which is the architecture's: the header
  holds only ``layer_norm_rms_epsilon``, every other norm's;
- attention of 32 query heads over 2 KV heads of 128 (query head h reads KV
  head h // 16), no biases. Each head's q and k are RMS-normed and weighted by
  ``attn_q_norm`` and ``attn_k_norm`` (3.87, the checkpoint's
  qk_scale_factor, and 1 in a release), then rotated on the sliding layers
  (``sliding_window_pattern``) by ``rope.freq_base`` at absolute positions,
  and on no others: a full layer has no positional encoding. Scores are
  q.k / sqrt(128). A sliding layer's row attends the 2048
  (``sliding_window``) keys ending at it, its own included; a full layer's,
  every key up to it. The context, times sigmoid(``attn_gate``) of the layer's
  normed input, one gate a channel of the concatenated heads, goes through
  ``attn_output``;
- the FFN, ``down(silu(gate(x)) * up(x))``;
- the final norm, the untied output head, times ``logit_scale`` as the header
  stores it, then ``c * tanh(logits / c)`` with c ``final_logit_softcapping``.

The rotation turns the adjacent pairs (2j, 2j + 1) of a head, the order this
GGUF stores the rows of ``attn_q`` and ``attn_k`` in: its converter moved them
there from the checkpoint's half-split pairs (j, j + 64), row 2j being the
checkpoint's j and row 2j + 1 its 64 + j. Splash's target restores the
checkpoint's order when it plans the GGUF's image and rotates half-split
pairs, so the two read the file independently.

The geometry comes from the GGUF's ``muse-glimmer.*`` keys, so a small
synthetic Muse Glimmer GGUF runs as the real one does; a header or a tensor
the forward pass does not implement is refused by name. A projection beside
a ``.scale`` (an NVFP4 GGUF's) takes its value as its tensor scale, one value
(a scale of more is refused by name); its ``.input_scale``, its activations'
of NVFP4's W4A4, is not read.

MODEL may instead be a safetensors checkpoint's directory: its release's
(meta-models/Muse-Glimmer-1.5-30B, BF16), its Model Optimizer one's (-NVFP4),
its packed INT4 one's (-INT4, fractional_q4) or an MLX conversion of it,
read without the GGUF's conversion. Its geometry is its config.json's
text_config; its tensors are transformers' (model.language_model.*, lm_head)
or mlx-vlm's (language_model.model.*, language_model.lm_head), the vision
tower's left unread. A BF16 tensor is widened; an NVFP4 one (U8 codes, two a
byte, the low nibble first; F8_E4M3 scales of each 16; an F32 weight_scale_2
g) is dequantized exactly to fp32, each value ``e2m1(code) * e4m3(scale)``
(exact in fp32) times g, rounded once. Its input_scale, the activations'
scale of the FFN's W4A4, is not read: the model is served W4A16, as Splash
serves it. A fractional_q4 one (U8 codes, two a byte, the low nibble first;
an F16 scale s and fractional zero point o of each group, 256 in its
release) is its trained
weights, ``((code + o) * s)`` in fp32 rounded to bf16, as its
packed_quant_config.json dequantizes it. An MLX affine one (U32 codes, a
little-endian bit string of its bits each; BF16 or F16 scales and biases of
each group, its bits and group its config's quantization states, a module's
own entry first) is ``scale * code + bias`` in fp32, rounded once. A layer's four norms are stored
as w and taken as ``1 + w`` in fp32, the final norm as w; the q and k norms,
which a checkpoint does not hold, are its qk_scale_factor and 1; q and k rows
are read as stored, each head half-split, and rotated so: pair (j, j + 64).

With --lora DIR the forward pass is that of the model with a PEFT LoRA adapter
merged: DIR holds adapter_config.json and adapter_model.safetensors, and each
module the adapter names (a layer's self_attn.q_proj, k_proj, v_proj,
gate_proj and o_proj, its mlp.gate_proj, up_proj and down_proj, and lm_head,
after PEFT's base_model.model. and the text model's prefix) is read as
``W + scale * B @ A``, scale its ``lora_alpha / r`` (over sqrt(r) with
use_rslora), in fp32. An adapter's rows are the checkpoint's: the update of
q_proj and k_proj is moved to adjacent pairs where the model is a GGUF. The
head's update lies under the multiplier and the cap, as its weight does.
Splash applies the same update as it runs, without merging it. --lora runs
the target alone: its draft keeps the head without the update.

    python dev/tools/muse_glimmer_reference.py MODEL.gguf|CHECKPOINT_DIR TOKENS OUT_DIR

TOKENS is a .npy array or a text file of whitespace-separated token ids, as
the model's tokenizer and chat template give them. OUT_DIR receives:

- tokens.npy (uint32), and logits.npy, fp32 [tokens, vocabulary]: the logits
  after each prefix of the tokens, the last after all of them;
- residual_norms.npy, fp32 [layers, 2, tokens]: the L2 norm of each row of
  the residual stream after each layer's attention (0) and after its FFN (1);
- residuals.npy, fp32 [layers named, 2, tokens, hidden]: those rows of the
  layers --residual-layers names. A layer's rows after its FFN are the rows
  it writes, which a DFlash2 draft's target_layer_ids capture;
- sequences.txt, records.txt and logits.f32: the logits after --records
  prefixes spread over the tokens, the longest included, as a logits dump
  that ``dev/benchmarks/logit_compare.py`` compares with another engine's
  (``backend-benchmark --logits-from`` scores the same prefixes);
- reference.json: the GGUF or the checkpoint, its adapter if any, its layout
  and what was dumped.

With --draft DIR the model's DFlash2 draft runs too, in fp32, as its
reference implementation computes it. DIR holds the draft as its repository
releases it, config.json and BF16 or packed INT4 weights. --draft-anchors
names the positions of the tokens whose blocks it drafts, each after the
tokens before it:

- the draft reads, a row a token before the anchor, the rows the target's
  layers of its ``target_layer_ids`` write (a layer's rows after its FFN, as
  above), side by side in their order, through ``fc`` and ``hidden_norm``.
  Each draft layer's keys and values of those tokens are its own ``k_proj``
  and ``v_proj`` of that one row, the keys RMS-normed a head with ``k_norm``
  and rotated at the token's position;
- a block is --draft-rows rows (8, the rows a Splash cycle drafts): the
  token table's rows as stored, not normed, of the anchor and then of
  ``mask_token_id``, at the anchor's position and the ones after it;
- a layer adds to the block's rows its attention of their
  ``input_layernorm`` and then its SwiGLU of their
  ``post_attention_layernorm``. Each of the two runs inside a grouped
  convolution over the block's rows (``attention_conv``, ``mlp_conv``): its
  ``kernel_projection`` of a normed row gives, for the sublayer's input and
  for its output, a coefficient a tap and group of ``conv_group_size``
  channels, which adds to ``base_kernel``; tap t weighs the row t rows
  before, and a block's first rows have none before them;
- its attention: q and k RMS-normed a head with ``q_norm`` and ``k_norm``,
  rotated by halves (the pair (i, i + head_dim / 2), the checkpoint's own
  order) by ``rope_theta``, scores q.k / sqrt(head_dim), query head h
  reading KV head h // (heads / kv_heads). A block's row attends every token
  before the anchor and every row of its block, those after it too
  (``is_causal`` false);
- the block's rows after the anchor's, through ``norm``, are its proposal
  positions: the target's ``output`` head gives their logits, with no
  multiplier and no cap, and the selector scores, for each of a position's
  ``selector_top_k`` most likely tokens c after each candidate p of the
  position before (the anchor before the first),
  unary[c] + (A[p] * P h) . B[c], A and B the predecessor and successor
  codebooks' rows and P h ``hidden_projection`` of the position's row.

OUT_DIR then receives draft.json: the block's rows and, per anchor, its
position, its token and, as ``teacher-logits --draft yes`` lays out the
lattice of Splash's draft, the candidates (most likely first), their unary
scores and the edges [position][predecessor][candidate], and the proposals,
the chain that takes the best-scored candidate after each one it took. With
--draft-context FILE the target's forward does not run: the draft reads
FILE's rows, fp32 [tokens, layers x hidden] as ``teacher-logits --captures
yes`` writes them, in place of the reference's own, so that Splash's draft
and this one read the same rows, and OUT_DIR receives draft.json alone. The
draft's projections are read as stored; Splash rounds them to af4g64 when it
loads them. A draft this does not compute (causal blocks, a tensor that is
not BF16, a block whose rows reach past its sliding window) is refused by
name.

needs gguf-py, which the development requirements pin; its outputs are
reference data, not fixtures.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dev.tools.reference_common import (  # noqa: E402
    layer_list,
    read_tokens,
    record_prefixes,
    rms_norm,
    sigmoid,
    softcap,
    unweighted_norm,
)

ARCHITECTURE = "muse-glimmer"
# The epsilon of the two norms that end a layer's sublayers (the checkpoint's
# post_norm_eps). It is the architecture's: no key of the header holds it.
POST_NORM_EPSILON = 1e-8
# Query rows per attention block, which bounds its scores to heads x
# ATTENTION_ROWS x keys values.
ATTENTION_ROWS = 256
# Output head rows dequantized at once.
HEAD_ROWS = 16384
# The model's tensors and each layer's, as their GGUF names spell them
# (NAME.weight and blk.N.NAME.weight). The forward pass reads every one, and
# a GGUF that holds any other is not the model it computes.
MODEL_TENSORS = ("token_embd", "output_norm", "output")
LAYER_TENSORS = (
    "attn_norm",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_gate",
    "attn_q_norm",
    "attn_k_norm",
    "attn_output",
    "post_attention_norm",
    "ffn_norm",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
    "post_ffw_norm",
)


@dataclass(frozen=True)
class MuseGlimmerLayout:
    """The model's geometry, as the GGUF's muse-glimmer.* keys give it."""

    layers: int
    hidden: int
    vocabulary: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    # The keys a sliding layer's row attends, its own included.
    window: int
    sliding: tuple[bool, ...]
    rope_theta: float
    # The epsilon of every norm but the two that end a layer's sublayers.
    norm_eps: float
    # The output head's multiplier and the cap of its logits.
    logit_scale: float
    logit_softcap: float


class MuseGlimmerModel:
    """A Muse Glimmer GGUF's layout and its tensors, each dequantized to fp32
    as it is read."""

    # Each head's q and k rows are its RoPE pairs adjacent (2j, 2j + 1).
    half_split = False

    def __init__(self, path: Path):
        self.path = path
        self.reader = gguf.GGUFReader(path)
        self.tensors = {tensor.name: tensor for tensor in self.reader.tensors}
        self.layout = self.read_layout()

    def value(self, key, default=None):
        field = self.reader.get_field(key)
        if field is None:
            if default is None:
                raise ValueError(f"{self.path} lacks {key}")
            return default
        return field.contents()

    def read_layout(self) -> MuseGlimmerLayout:
        if (architecture := self.value("general.architecture")) != ARCHITECTURE:
            raise ValueError(
                f"{self.path} is a {architecture} GGUF, not {ARCHITECTURE}"
            )

        def key(name, default=None):
            return self.value(f"{ARCHITECTURE}.{name}", default)

        layers, head_dim = key("block_count"), key("attention.key_length")
        theta = key("rope.freq_base")
        # What the forward pass implements, which every Muse Glimmer release
        # has.
        if key("attention.value_length") != head_dim:
            raise ValueError("Muse Glimmer's keys and values have one head dimension")
        # The rotated dimensions, the whole head where a header does not
        # state them (its quantizer's GGUFs drop the key).
        if key("rope.dimension_count", head_dim) != head_dim:
            raise ValueError("Muse Glimmer rotates the whole head")
        if key("rope.freq_base_swa", theta) != theta:
            raise ValueError("Muse Glimmer's sliding layers rotate by rope.freq_base")
        if (scaling := key("rope.scaling.type", "none")) != "none":
            raise ValueError(f"Muse Glimmer's rotation has no {scaling} rope.scaling")
        sliding = tuple(key("attention.sliding_window_pattern"))
        if len(sliding) != layers:
            raise ValueError("Muse Glimmer's sliding window pattern names every layer")
        read = [f"{name}.weight" for name in MODEL_TENSORS] + [
            f"blk.{layer}.{name}.weight"
            for layer in range(layers)
            for name in LAYER_TENSORS
        ]
        for name in read:
            if name not in self.tensors:
                raise ValueError(f"{self.path} lacks {name}")
        # A projection's tensor scale (an NVFP4 GGUF's .scale, which its
        # values take) and its activations' (.input_scale, of NVFP4's W4A4,
        # which a W4A16 pass does not read).
        scales = {
            f"{name.removesuffix('.weight')}.{suffix}"
            for name in read
            for suffix in ("scale", "input_scale")
        }
        if unread := self.tensors.keys() - set(read) - scales:
            raise ValueError(
                f"{self.path} holds {min(unread)}, which Muse Glimmer's forward"
                " pass does not read"
            )
        return MuseGlimmerLayout(
            layers=layers,
            hidden=key("embedding_length"),
            vocabulary=int(self.tensors["output.weight"].shape[1]),
            heads=key("attention.head_count"),
            kv_heads=key("attention.head_count_kv"),
            head_dim=head_dim,
            intermediate=key("feed_forward_length"),
            window=key("attention.sliding_window"),
            sliding=sliding,
            rope_theta=theta,
            norm_eps=key("attention.layer_norm_rms_epsilon"),
            logit_scale=key("logit_scale"),
            logit_softcap=key("final_logit_softcapping"),
        )

    def tensor(self, name: str, rows=None) -> np.ndarray:
        """A tensor's fp32 values, row-major in the reverse of the GGUF's
        dimensions, or those of the given indices of its outermost one: the
        token table's rows, or a slice of the output head's."""
        tensor = self.tensors[name]
        # A tensor its quantizer stores of four dimensions, its trailing
        # ones 1 (leading here), as the GGUF's own shape.
        data = tensor.data
        while data.ndim > 1 and data.shape[0] == 1:
            data = data[0]
        data = data if rows is None else data[rows]
        values = np.asarray(gguf.dequantize(data, tensor.tensor_type), dtype=np.float32)
        # Times its tensor scale, where it has one (an NVFP4 GGUF's): one
        # value, as a per-channel scale is none this reads.
        scale = self.tensors.get(name.removesuffix(".weight") + ".scale")
        if scale is not None:
            if (scale_values := np.asarray(scale.data, np.float32)).size != 1:
                shape = [int(extent) for extent in scale.shape]
                raise ValueError(
                    f"{self.path} holds {scale.name} of shape {shape}: a tensor"
                    " scale is one value"
                )
            values = values * scale_values.reshape(-1)[0]
        return values

    def weight(self, layer: int, name: str) -> np.ndarray:
        return self.tensor(f"blk.{layer}.{name}.weight")

    def describe(self) -> dict:
        return {
            "gguf": str(self.path.absolute()),
            "gguf_bytes": self.path.stat().st_size,
        }


# A checkpoint's modules under a layer's GGUF names, the norms a layer's four
# of w (the token table's, the final norm's and the head's,
# MuseGlimmerCheckpoint.names, by its names).
CHECKPOINT_LAYER_TENSORS = {
    "attn_norm": "input_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_gate": "self_attn.gate_proj",
    "attn_output": "self_attn.o_proj",
    "post_attention_norm": "post_attention_layernorm",
    "ffn_norm": "pre_feedforward_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "post_ffw_norm": "post_feedforward_layernorm",
}
# The vision tower's tensors, which the forward pass of text does not read.
VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "vision_tower.",
    "vision_adapter.",
    "vision_projection.",
)
# E2M1's values by code (sign in bit 3) and E4M3's by byte (bias 7, subnormal
# below exponent 1; 0x7F and 0xFF are NaN).
E2M1 = np.array(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32
)
E4M3 = np.array(
    [
        (-1) ** (b >> 7)
        * (
            np.nan
            if (b & 0x7F) == 0x7F
            else (
                (b & 7) / 8 * 2.0**-6
                if not (b >> 3) & 15
                else (1 + (b & 7) / 8) * 2.0 ** (((b >> 3) & 15) - 7)
            )
        )
        for b in range(256)
    ],
    np.float32,
)
SAFETENSORS_TYPES = {
    "BF16": "<u2",
    "F16": "<f2",
    "F32": "<f4",
    "U8": "u1",
    "U32": "<u4",
    "F8_E4M3": "u1",
}
# The tensors beside a module's codes, by how it is stored: NVFP4's (its
# input_scale unread), fractional_q4's and MLX affine's.
QUANTIZED_TENSORS = {
    "nvfp4": (".weight", ".weight_scale", ".weight_scale_2"),
    "fractional_q4": (".weight_packed", ".weight_scale", ".weight_offset"),
    "affine": (".weight", ".scales", ".biases"),
}


def widen_bfloat16(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits).astype(np.uint32) << 16).view(np.float32)


def round_bfloat16(values: np.ndarray) -> np.ndarray:
    """fp32 values rounded to the nearest bf16, ties to even, as fp32."""
    bits = np.asarray(values, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def nibbles(packed: np.ndarray) -> np.ndarray:
    """Codes two a byte, the low nibble first."""
    codes = np.empty(packed.shape[:-1] + (2 * packed.shape[-1],), np.uint8)
    codes[..., 0::2], codes[..., 1::2] = packed & 15, packed >> 4
    return codes


def bit_codes(words: np.ndarray, bits: int) -> np.ndarray:
    """Each row's codes of `bits` bits, a little-endian bit string of its U32
    words, as MLX packs them."""
    data = np.ascontiguousarray(words).view(np.uint8)
    if bits == 8:
        return data
    if bits == 4:
        return nibbles(data)
    stream = np.unpackbits(data, axis=-1, bitorder="little")
    fields = stream.reshape(stream.shape[:-1] + (-1, bits))
    return (fields.astype(np.uint32) << np.arange(bits, dtype=np.uint32)).sum(-1)


def map_safetensors(directory: Path, *, skip_vision=False) -> tuple[dict, dict]:
    """Each tensor of a directory's safetensors files: its values as stored,
    a view of its file's one mapping, and its safetensors dtype."""
    arrays, dtypes = {}, {}
    for shard in sorted(directory.glob("*.safetensors")):
        with shard.open("rb") as file:
            length = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(length))
        mapped = np.memmap(shard, np.uint8, "r")
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            # The INT4 release also stores I8 projections in its vision shard.
            if skip_vision and name.startswith(VISION_PREFIXES):
                continue
            if entry["dtype"] not in SAFETENSORS_TYPES:
                raise ValueError(f"{shard.name} holds {name} of {entry['dtype']}")
            start, stop = (8 + length + offset for offset in entry["data_offsets"])
            stored = mapped[start:stop].view(SAFETENSORS_TYPES[entry["dtype"]])
            arrays[name] = stored.reshape(entry["shape"])
            dtypes[name] = entry["dtype"]
    return arrays, dtypes


def fractional_q4(arrays, dtypes, name, rows=None, group=None):
    """Meta's trained BF16 values from the source codes and fractional
    offsets, without the engine's conversion to Q4_K."""
    packed, scale, offset = (
        name + suffix for suffix in QUANTIZED_TENSORS["fractional_q4"]
    )
    for key, dtype in ((packed, "U8"), (scale, "F16"), (offset, "F16")):
        if dtypes.get(key) != dtype or arrays[key].ndim != 2:
            raise ValueError(f"expected a {dtype} matrix for {key}")
    n, width = arrays[packed].shape
    groups = arrays[scale].shape[1]
    if (
        not groups
        or 2 * width % groups
        or (group and 2 * width != group * groups)
        or arrays[scale].shape != (n, groups)
        or arrays[offset].shape != (n, groups)
    ):
        raise ValueError(
            f"{name}'s scales and zero points are not one a group of its codes"
        )
    pick = (lambda array: array) if rows is None else (lambda array: array[rows])
    codes = nibbles(pick(arrays[packed])).astype(np.float32)
    offsets = pick(arrays[offset]).astype(np.float32)
    scales = pick(arrays[scale]).astype(np.float32)
    grouped = codes.reshape(codes.shape[:-1] + (groups, -1))
    return round_bfloat16(
        ((grouped + offsets[..., None]) * scales[..., None]).reshape(codes.shape)
    )


class MuseGlimmerCheckpoint:
    """A Muse Glimmer safetensors checkpoint's layout and its tensors, read
    under the GGUF's names (MuseGlimmerModel's), each widened or dequantized
    to fp32 as it is read (see the module's description)."""

    # Each head's q and k rows are half-split, pair (j, j + head_dim / 2).
    half_split = True

    def __init__(self, path: Path):
        self.path = path
        self.config = json.loads((path / "config.json").read_text())
        # An MLX conversion's quantization, which its config also states as
        # a quantization_config of no method.
        self.mlx = self.config.get("quantization")
        self.arrays, self.dtypes = map_safetensors(path, skip_vision=True)
        # Its names: mlx-vlm's, where its token table is theirs, else
        # transformers'.
        mlx_names = "language_model.model.embed_tokens.weight" in self.arrays
        self.prefix = "language_model.model." if mlx_names else "model.language_model."
        nested_head = mlx_names and self.stored("lm_head") != "affine"
        self.names = {
            "token_embd": self.prefix + "embed_tokens",
            "output_norm": self.prefix + "norm",
            "output": "language_model.lm_head" if nested_head else "lm_head",
        }
        self.layout = self.read_layout()

    def stored(self, module: str) -> str | None:
        """How a module is stored: quantized (QUANTIZED_TENSORS' kinds), or
        None for an unquantized weight."""
        if module + ".weight_packed" in self.arrays:
            return "fractional_q4"
        return {"U8": "nvfp4", "U32": "affine"}.get(self.dtypes.get(module + ".weight"))

    def read_layout(self) -> MuseGlimmerLayout:
        text = self.config.get("text_config", self.config)
        if text.get("model_type") != "muse_glimmer_text":
            raise ValueError(
                f"{self.path} is a {text.get('model_type')} checkpoint, not muse_glimmer_text"
            )
        quantization = self.config.get("quantization_config")
        method = quantization and quantization.get("quant_method")
        if (
            quantization
            and not self.mlx
            and method not in ("modelopt", "fractional_q4")
        ):
            raise ValueError(
                f"{self.path} is quantized by {method}, not modelopt, fractional_q4 or MLX"
            )
        layers, theta = text["num_hidden_layers"], text["rope_parameters"]["rope_theta"]
        sliding = tuple(kind == "sliding_attention" for kind in text["layer_types"])
        if len(sliding) != layers:
            raise ValueError("Muse Glimmer's layer_types names every layer")
        bases = text.get(
            "layer_rope_theta", [theta if slides else 0 for slides in sliding]
        )
        if len(bases) != layers or any(
            base != (theta if slides else 0) for base, slides in zip(bases, sliding)
        ):
            raise ValueError(
                "Muse Glimmer's sliding layers rotate by rope_theta and its full layers not at all"
            )
        if text.get("post_norm_eps", POST_NORM_EPSILON) != POST_NORM_EPSILON:
            raise ValueError(
                f"Muse Glimmer's post norms' epsilon is {POST_NORM_EPSILON}"
            )
        modules = set(self.names.values()) | {
            f"{self.prefix}layers.{layer}.{module}"
            for layer in range(layers)
            for module in CHECKPOINT_LAYER_TENSORS.values()
        }
        read = set()
        for module in sorted(modules):
            kind = self.stored(module)
            names = [
                module + suffix for suffix in QUANTIZED_TENSORS.get(kind, (".weight",))
            ]
            if missing := [name for name in names if name not in self.arrays]:
                raise ValueError(f"{self.path} lacks {missing[0]}")
            read |= set(names)
            # An NVFP4 module's input_scale, which is not read (W4A16).
            if kind == "nvfp4" and module + ".input_scale" in self.arrays:
                read.add(module + ".input_scale")
        if unread := self.arrays.keys() - read:
            raise ValueError(
                f"{self.path} holds {min(unread)}, which Muse Glimmer's forward pass does not read"
            )
        self.qk_scale = float(text["qk_scale_factor"])
        return MuseGlimmerLayout(
            layers=layers,
            hidden=text["hidden_size"],
            vocabulary=int(
                self.arrays[self.names["output"] + self.weight_suffix("output")].shape[
                    0
                ]
            ),
            heads=text["num_attention_heads"],
            kv_heads=text["num_key_value_heads"],
            head_dim=text["head_dim"],
            intermediate=text["intermediate_size"],
            window=text["sliding_window"],
            sliding=sliding,
            rope_theta=theta,
            norm_eps=text["rms_norm_eps"],
            logit_scale=text["output_multiplier"],
            logit_softcap=text["final_logit_softcapping"],
        )

    def weight_suffix(self, name: str) -> str:
        """The suffix of the tensor that holds a GGUF name's module's rows."""
        return (
            ".weight_packed"
            if self.stored(self.names[name]) == "fractional_q4"
            else ".weight"
        )

    def module(self, name: str, rows=None) -> np.ndarray:
        """A module's or a norm's fp32 values, or those of the given rows."""
        kind = self.stored(name)
        pick = (lambda array: array) if rows is None else (lambda array: array[rows])
        if kind == "fractional_q4":
            return fractional_q4(self.arrays, self.dtypes, name, rows)
        codes, dtype = self.arrays[name + ".weight"], self.dtypes[name + ".weight"]
        if dtype == "BF16":
            return widen_bfloat16(pick(codes))
        if dtype == "F32" or (dtype == "F16" and name.endswith("norm")):
            return np.array(pick(codes), np.float32)
        if kind == "affine":
            entry = self.mlx.get(name, self.mlx) if isinstance(self.mlx, dict) else None
            if not entry or entry.get("mode", "affine") != "affine":
                raise ValueError(
                    f"{name} is not an MLX affine module its config states"
                )
            bits, group = int(entry["bits"]), int(entry["group_size"])
            values = bit_codes(pick(codes), bits).astype(np.float32)
            scales, biases = (
                pick(self.arrays[name + suffix]) for suffix in (".scales", ".biases")
            )
            if scales.shape[-1] * group != values.shape[-1]:
                raise ValueError(f"{name} is not {bits}-bit in groups of {group}")
            scales, biases = (
                widen_bfloat16(array)
                if array.dtype == np.uint16
                else array.astype(np.float32)
                for array in (scales, biases)
            )
            return values * np.repeat(scales, group, axis=-1) + np.repeat(
                biases, group, axis=-1
            )
        if dtype != "U8" or self.dtypes.get(name + ".weight_scale") != "F8_E4M3":
            raise ValueError(
                f"{name} is {dtype}: Muse Glimmer's checkpoints hold BF16, NVFP4, "
                "fractional_q4 or MLX affine"
            )
        packed = pick(codes)
        values = np.empty(packed.shape[:-1] + (2 * packed.shape[-1],), np.float32)
        values[..., 0::2], values[..., 1::2] = E2M1[packed & 15], E2M1[packed >> 4]
        scales = E4M3[pick(self.arrays[name + ".weight_scale"])]
        g = np.float32(np.asarray(self.arrays[name + ".weight_scale_2"]).reshape(-1)[0])
        return (values * np.repeat(scales, 16, axis=-1)) * g

    def tensor(self, name: str, rows=None) -> np.ndarray:
        """A GGUF name's tensor (MuseGlimmerModel.tensor): the token table's
        rows, a slice of the output head's, the final norm."""
        return self.module(self.names[name.removesuffix(".weight")], rows)

    def weight(self, layer: int, name: str) -> np.ndarray:
        if name in ("attn_q_norm", "attn_k_norm"):
            scale = self.qk_scale if name == "attn_q_norm" else 1.0
            return np.full(self.layout.head_dim, scale, np.float32)
        values = self.module(
            f"{self.prefix}layers.{layer}.{CHECKPOINT_LAYER_TENSORS[name]}"
        )
        return np.float32(1) + values if name.endswith("norm") else values

    def describe(self) -> dict:
        method = (self.config.get("quantization_config") or {}).get("quant_method")
        return {
            "checkpoint": str(self.path.absolute()),
            "checkpoint_bytes": sum(
                shard.stat().st_size for shard in self.path.glob("*.safetensors")
            ),
            "weights": "MLX affine"
            if self.mlx
            else "NVFP4, served W4A16 (input_scale not read)"
            if method == "modelopt"
            else "fractional_q4, its trained bf16 values"
            if method == "fractional_q4"
            else "BF16",
        }


# What a PEFT LoRA adapter's tensor names hold before a module's own: PEFT's
# wrapper, then the text model's prefix, with or without a vision tower.
LORA_PREFIXES = ("base_model.model.", "model.language_model.", "model.")
# The keys of adapter_config.json that change what a module computes, and the
# values a plain adapter gives them.
LORA_PLAIN = {
    "use_dora": False,
    "fan_in_fan_out": False,
    "bias": "none",
    "rank_pattern": {},
    "alpha_pattern": {},
}


class AdaptedModel:
    """A model with a PEFT LoRA adapter merged into the weights it reads (see
    the module's description): each module the adapter holds, by its
    checkpoint name, as fp32 A [r, in] and B [out, r]."""

    def __init__(self, model, path: Path):
        self.model, self.path = model, path
        self.layout, self.half_split = model.layout, model.half_split
        config = json.loads((path / "adapter_config.json").read_text())
        if config.get("peft_type") != "LORA":
            raise ValueError(f"{path} is a {config.get('peft_type')} adapter, not LORA")
        for key, plain in LORA_PLAIN.items():
            if (config.get(key) or plain) != plain:
                raise ValueError(f"{path} sets {key}, which the merge does not apply")
        rank = config["r"]
        self.scale = config["lora_alpha"] / (
            np.sqrt(rank) if config.get("use_rslora") else rank
        )
        projections = {
            module for module in CHECKPOINT_LAYER_TENSORS.values() if "_proj" in module
        }
        named = {"lm_head"} | {
            f"layers.{layer}.{module}"
            for layer in range(self.layout.layers)
            for module in projections
        }
        sides = {}
        arrays, dtypes = map_safetensors(path)
        for name, stored in arrays.items():
            dtype = dtypes[name]
            module, _, side = name.rpartition(".lora_")
            for prefix in LORA_PREFIXES:
                module = module.removeprefix(prefix)
            if module not in named or side not in ("A.weight", "B.weight"):
                raise ValueError(f"{path} holds {name}, which is no module's A or B")
            if dtype == "BF16":
                values = (stored.astype(np.uint32) << 16).view(np.float32)
            elif dtype in ("F16", "F32"):
                values = np.array(stored, np.float32)
            else:
                raise ValueError(f"{path} holds {name} of {dtype}")
            if values.shape[side == "B.weight"] != rank:
                raise ValueError(f"{path} holds {name}, which is not of rank {rank}")
            sides.setdefault(module, {})[side[0]] = values
        if lone := sorted(module for module, held in sides.items() if len(held) != 2):
            raise ValueError(f"{path} holds one of {lone[0]}'s A and B")
        self.modules = {
            module: (held["A"], held["B"]) for module, held in sides.items()
        }

    def update(self, module: str, shape, rows=None):
        """scale B A of a module of the given shape, or of the given rows of
        it; None of a module the adapter does not hold."""
        if module not in self.modules:
            return None
        a, b = self.modules[module]
        update = np.float32(self.scale) * ((b if rows is None else b[rows]) @ a)
        if update.shape != shape:
            raise ValueError(
                f"{self.path} holds {module} of {b.shape[0]} x {a.shape[1]}, not its projection's"
            )
        return update

    def tensor(self, name: str, rows=None) -> np.ndarray:
        values = self.model.tensor(name, rows)
        update = None
        if name == "output.weight":
            update = self.update("lm_head", values.shape, rows)
        return values if update is None else values + update

    def weight(self, layer: int, name: str) -> np.ndarray:
        values = self.model.weight(layer, name)
        module = f"layers.{layer}.{CHECKPOINT_LAYER_TENSORS.get(name)}"
        update = self.update(module, values.shape)
        if update is None:
            return values
        if name in ("attn_q", "attn_k") and not self.half_split:
            # Row 2j of a head is the checkpoint's j, row 2j + 1 its half + j.
            pairs = update.reshape(-1, 2, self.layout.head_dim // 2, update.shape[-1])
            update = pairs.swapaxes(1, 2).reshape(update.shape)
        return values + update

    def describe(self) -> dict:
        return {
            **self.model.describe(),
            "lora": str(self.path.absolute()),
            "lora_modules": sorted(self.modules),
            "lora_scale": self.scale,
        }


def open_model(path: Path, lora: Path | None = None):
    """A GGUF's model, or a checkpoint's of a directory, with the PEFT LoRA
    adapter of the directory lora merged where one is given."""
    model = MuseGlimmerCheckpoint(path) if path.is_dir() else MuseGlimmerModel(path)
    return AdaptedModel(model, lora) if lora else model


def rotary_angles(positions: np.ndarray, head_dim: int, theta: float) -> np.ndarray:
    """The angles, fp32 [positions, head_dim / 2], the rotation turns each
    position's dimension pair (2j, 2j + 1) by, as the checkpoint's reference
    implementation computes them, in fp32: the inverse frequencies
    1 / theta^(2j / head_dim) (the power correctly rounded, then its
    reciprocal), and their products with the positions. Near the end of the
    1,048,576-token window an angle's fp32 ulp is 2^-4 rad, so these are the
    angles the model was run with, which float64 ones are not."""
    exponents = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
    powers = (theta ** exponents.astype(np.float64)).astype(np.float32)
    frequencies = np.float32(1.0) / powers
    return np.asarray(positions, dtype=np.float32)[:, None] * frequencies


def rotary_table(count: int, head_dim: int, theta: float):
    """cos and sin, [count, 1, head_dim / 2], of positions 0 to count - 1's
    rotary_angles."""
    angles = rotary_angles(np.arange(count), head_dim, theta)[:, None, :]
    angles = angles.astype(np.float64)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def rotate(
    x: np.ndarray, cos: np.ndarray, sin: np.ndarray, half_split=False
) -> np.ndarray:
    """Each head's pairs turned by the table's angles: adjacent, the order the
    GGUF stores q and k in, or half-split, a checkpoint's."""
    half = x.shape[-1] // 2
    pairs = (
        (slice(0, half), slice(half, None))
        if half_split
        else (slice(0, None, 2), slice(1, None, 2))
    )
    first, second = x[..., pairs[0]], x[..., pairs[1]]
    turned = np.empty_like(x)
    turned[..., pairs[0]] = first * cos - second * sin
    turned[..., pairs[1]] = second * cos + first * sin
    return turned


def attention(model: MuseGlimmerModel, layer: int, x: np.ndarray, table) -> np.ndarray:
    """Layer's attention output for the normed rows x."""
    layout = model.layout
    count, group, dim = x.shape[0], layout.heads // layout.kv_heads, layout.head_dim
    queries = (x @ model.weight(layer, "attn_q").T).reshape(count, layout.heads, dim)
    keys = (x @ model.weight(layer, "attn_k").T).reshape(count, layout.kv_heads, dim)
    values = (x @ model.weight(layer, "attn_v").T).reshape(count, layout.kv_heads, dim)
    queries = rms_norm(queries, model.weight(layer, "attn_q_norm"), layout.norm_eps)
    keys = rms_norm(keys, model.weight(layer, "attn_k_norm"), layout.norm_eps)
    if layout.sliding[layer]:
        queries = rotate(queries, *table, model.half_split)
        keys = rotate(keys, *table, model.half_split)
    span = layout.window if layout.sliding[layer] else count
    context = np.empty((count, layout.heads, dim), np.float32)
    for start in range(0, count, ATTENTION_ROWS):
        stop = min(start + ATTENTION_ROWS, count)
        first = max(0, start - span + 1)
        rows = np.arange(start, stop)[:, None]
        columns = np.arange(first, stop)[None, :]
        visible = (columns <= rows) & (columns > rows - span)
        block = queries[start:stop].reshape(stop - start, layout.kv_heads, group, dim)
        block_keys = keys[first:stop].transpose(1, 2, 0)[:, None]
        # [KV head, query head of its group, row, key].
        scores = block.transpose(1, 2, 0, 3) @ block_keys
        scores = np.where(visible, scores * dim**-0.5, -np.inf)
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        mixed = weights @ values[first:stop].transpose(1, 0, 2)[:, None]
        context[start:stop] = mixed.transpose(2, 0, 1, 3).reshape(
            stop - start, layout.heads, dim
        )
    gate = sigmoid(x @ model.weight(layer, "attn_gate").T)
    return (context.reshape(count, -1) * gate) @ model.weight(layer, "attn_output").T


def ffn(model: MuseGlimmerModel, layer: int, x: np.ndarray) -> np.ndarray:
    """Layer's SwiGLU output for the normed rows x."""
    gate = x @ model.weight(layer, "ffn_gate").T
    up = x @ model.weight(layer, "ffn_up").T
    return (gate * sigmoid(gate) * up) @ model.weight(layer, "ffn_down").T


def head(model: MuseGlimmerModel, x: np.ndarray) -> np.ndarray:
    """Softcapped logits for the final rows x."""
    layout = model.layout
    normed = rms_norm(x, model.tensor("output_norm.weight"), layout.norm_eps)
    logits = np.empty((x.shape[0], layout.vocabulary), np.float32)
    for start in range(0, layout.vocabulary, HEAD_ROWS):
        rows = slice(start, min(start + HEAD_ROWS, layout.vocabulary))
        scaled = (normed @ model.tensor("output.weight", rows).T) * layout.logit_scale
        logits[:, rows] = softcap(scaled, layout.logit_softcap)
    return logits


class DraftCheckpoint:
    """A BF16 or packed INT4 DFlash2 draft, widened to fp32 as it is read."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.config = json.loads((directory / "config.json").read_text())
        self.flash = self.config["dflash_config"]
        self.arrays, self.dtypes = map_safetensors(directory)
        quant = self.config.get("quantization_config")
        self.packed = quant is not None
        if self.packed and not (
            isinstance(quant, dict)
            and quant.get("quant_method") == "fractional_q4"
            and quant.get("group_size") == 256
            and quant.get("bits") == 4
            and quant.get("format") in (None, "packed")
        ):
            raise ValueError("unsupported draft quantization")
        # What the forward pass implements, which every Muse Glimmer draft
        # has.
        if self.config.get("is_causal"):
            raise ValueError("a draft whose block rows attend causally is not computed")
        if self.config["num_attention_heads"] % self.config["num_key_value_heads"]:
            raise ValueError("a draft's query heads are whole groups of its KV heads")
        if self.config["hidden_size"] % self.flash["conv_group_size"]:
            raise ValueError("a draft's convolution groups divide its hidden size")

    def tensor(self, name: str, rows=None) -> np.ndarray:
        """A tensor's fp32 values, or those of the given rows of it: the
        selector's codebooks hold a row a token."""
        if self.packed and (name == "fc.weight" or name.endswith("_proj.weight")):
            if name in self.arrays:
                raise ValueError(f"unexpected {name} in a packed draft")
            return fractional_q4(
                self.arrays, self.dtypes, name.removesuffix(".weight"), rows, 256
            )
        if name not in self.arrays:
            raise ValueError(f"{self.directory} lacks {name}")
        if self.dtypes[name] != "BF16":
            raise ValueError(
                f"{name} is {self.dtypes[name]}: a draft's release is BF16"
            )
        stored = self.arrays[name]
        return widen_bfloat16(stored if rows is None else stored[rows])


def product(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """x [..., inputs] through an [outputs, inputs] weight, as one matrix
    product."""
    flat = x.reshape(-1, x.shape[-1]) @ weight.T
    return flat.reshape(*x.shape[:-1], weight.shape[0])


def rotate_halves(x: np.ndarray, positions, theta: float) -> np.ndarray:
    """Each head of x [rows, heads, head_dim], the order a checkpoint holds q
    and k in, turned at its row's position by rotary_angles."""
    angles = rotary_angles(np.asarray(positions), x.shape[-1], theta)[:, None, :]
    angles = angles.astype(np.float64)
    cos, sin = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
    return rotate(x, cos, sin, half_split=True)


def draft_convolution(x, coefficients, base, group: int) -> np.ndarray:
    """A draft's grouped convolution over each block's rows: x [blocks, rows,
    hidden], a row's coefficients [taps, groups] and base [taps, hidden]. Tap
    t weighs the row t rows before, none before a block's first."""
    kernel = base[None, None] + np.repeat(coefficients, group, axis=-1)
    out = kernel[:, :, 0] * x
    for tap in range(1, base.shape[0]):
        out[:, tap:] += kernel[:, tap:, tap] * x[:, :-tap]
    return out


def draft_proposal_rows(
    model: MuseGlimmerModel,
    draft: DraftCheckpoint,
    tokens: np.ndarray,
    target_rows: np.ndarray,
    anchors,
    rows: int,
) -> np.ndarray:
    """The draft's rows of each anchor's proposal positions, through its final
    norm, [anchors, rows - 1, hidden]: target_rows hold, a row a token, the
    rows of the target layers the draft reads, [tokens, layers x hidden]."""
    config, flash = draft.config, draft.flash
    hidden, heads = config["hidden_size"], config["num_attention_heads"]
    kv_heads, dim = config["num_key_value_heads"], config["head_dim"]
    eps, theta = config["rms_norm_eps"], config["rope_parameters"]["rope_theta"]
    taps, group = flash["conv_kernel_size"], flash["conv_group_size"]
    last = max(anchors)
    if rows < 2 or min(anchors) < 1 or last >= len(tokens):
        raise ValueError("a block of 2 or more rows follows a token after the first")
    if last + rows > config["sliding_window"]:
        raise ValueError("a block's rows reach past the draft's sliding window")
    if target_rows.shape[0] < last or target_rows.shape[1] != hidden * len(
        flash["target_layer_ids"]
    ):
        raise ValueError(
            "the draft reads a row of its target layers for every token before an anchor"
        )
    context = rms_norm(
        target_rows[:last] @ draft.tensor("fc.weight").T,
        draft.tensor("hidden_norm.weight"),
        eps,
    )
    # The token table's rows as stored: the target norms its own, the draft's
    # are not normed.
    ids = np.array(
        [[tokens[a]] + [flash["mask_token_id"]] * (rows - 1) for a in anchors]
    )
    unique, inverse = np.unique(ids, return_inverse=True)
    stream = model.tensor("token_embd.weight", unique)[inverse.reshape(ids.shape)]
    positions = np.array([np.arange(a, a + rows) for a in anchors])
    count = len(anchors)
    for layer in range(config["num_hidden_layers"]):
        started = time.monotonic()
        prefix = f"layers.{layer}."
        attn = prefix + "self_attn."
        q_weight, k_weight, v_weight = (
            draft.tensor(f"{attn}{name}_proj.weight") for name in "qkv"
        )
        q_norm = draft.tensor(attn + "q_norm.weight")
        k_norm = draft.tensor(attn + "k_norm.weight")
        context_keys = rotate_halves(
            rms_norm((context @ k_weight.T).reshape(last, kv_heads, dim), k_norm, eps),
            np.arange(last),
            theta,
        )
        context_values = (context @ v_weight.T).reshape(last, kv_heads, dim)

        def attention(x):
            q = rms_norm(
                product(x, q_weight).reshape(count, rows, heads, dim), q_norm, eps
            )
            k = rms_norm(
                product(x, k_weight).reshape(count, rows, kv_heads, dim), k_norm, eps
            )
            v = product(x, v_weight).reshape(count, rows, kv_heads, dim)
            mixed = np.empty((count, rows, heads, dim), np.float32)
            for block, anchor in enumerate(anchors):
                queries = rotate_halves(q[block], positions[block], theta)
                keys = np.concatenate(
                    [
                        context_keys[:anchor],
                        rotate_halves(k[block], positions[block], theta),
                    ]
                )
                values = np.concatenate([context_values[:anchor], v[block]])
                # [KV head, query head of its group, row, key].
                grouped = queries.reshape(rows, kv_heads, heads // kv_heads, dim)
                scores = (
                    grouped.transpose(1, 2, 0, 3) @ keys.transpose(1, 2, 0)[:, None]
                )
                scores = scores * dim**-0.5
                weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
                weights /= weights.sum(axis=-1, keepdims=True)
                attended = weights @ values.transpose(1, 0, 2)[:, None]
                mixed[block] = attended.transpose(2, 0, 1, 3).reshape(rows, heads, dim)
            return product(
                mixed.reshape(count, rows, heads * dim),
                draft.tensor(attn + "o_proj.weight"),
            )

        def swiglu(x):
            gate = product(x, draft.tensor(prefix + "mlp.gate_proj.weight"))
            up = product(x, draft.tensor(prefix + "mlp.up_proj.weight"))
            return product(
                gate * sigmoid(gate) * up, draft.tensor(prefix + "mlp.down_proj.weight")
            )

        for norm, convolution, sublayer in (
            ("input_layernorm", "attention_conv", attention),
            ("post_attention_layernorm", "mlp_conv", swiglu),
        ):
            x = rms_norm(stream, draft.tensor(f"{prefix}{norm}.weight"), eps)
            coefficients = product(
                x, draft.tensor(f"{prefix}{convolution}.kernel_projection.weight")
            ).reshape(count, rows, 2, taps, hidden // group)
            base = draft.tensor(f"{prefix}{convolution}.base_kernel")
            x = sublayer(draft_convolution(x, coefficients[:, :, 0], base[0], group))
            stream = stream + draft_convolution(
                x, coefficients[:, :, 1], base[1], group
            )
        print(
            f"draft layer {layer}: {time.monotonic() - started:.1f} s",
            file=sys.stderr,
            flush=True,
        )
    return rms_norm(stream, draft.tensor("norm.weight"), eps)[:, 1:]


def draft_lattices(
    model: MuseGlimmerModel,
    draft: DraftCheckpoint,
    proposal_rows: np.ndarray,
    tokens: np.ndarray,
    anchors,
) -> list[dict]:
    """Each anchor's lattice over its proposal positions (see the module's
    description of draft.json) from their rows, [anchors, positions,
    hidden]."""
    count, positions, hidden = proposal_rows.shape
    candidates = draft.flash["selector_top_k"]
    flat = proposal_rows.reshape(count * positions, hidden)
    vocabulary = model.layout.vocabulary
    top_values = np.empty((flat.shape[0], 0), np.float32)
    top_ids = np.empty((flat.shape[0], 0), np.int64)
    for start in range(0, vocabulary, HEAD_ROWS):
        rows = slice(start, min(start + HEAD_ROWS, vocabulary))
        logits = flat @ model.tensor("output.weight", rows).T
        values = np.concatenate([top_values, logits], axis=1)
        ids = np.concatenate(
            [top_ids, np.broadcast_to(np.arange(rows.start, rows.stop), logits.shape)],
            axis=1,
        )
        keep = np.argsort(-values, axis=1, kind="stable")[:, :candidates]
        top_values = np.take_along_axis(values, keep, 1)
        top_ids = np.take_along_axis(ids, keep, 1)
    top_ids = top_ids.reshape(count, positions, candidates)
    unary = top_values.reshape(count, positions, candidates)
    projected = product(
        proposal_rows, draft.tensor("candidate_selector.hidden_projection.weight")
    )
    selector = "candidate_selector."
    lattices = []
    for block, anchor in enumerate(anchors):
        edges = np.empty((positions, candidates, candidates), np.float32)
        proposals, taken = [], 0
        for position in range(positions):
            before = (
                np.full(candidates, tokens[anchor])
                if position == 0
                else top_ids[block, position - 1]
            )
            # Codebook rows in ascending order, as a memory map reads them.
            _, rows_of = np.unique(before, return_inverse=True)
            predecessor = draft.tensor(
                selector + "predecessor_codebook", np.unique(before)
            )[rows_of]
            order = np.argsort(top_ids[block, position])
            successor = np.empty((candidates, predecessor.shape[1]), np.float32)
            successor[order] = draft.tensor(
                selector + "successor_codebook", top_ids[block, position][order]
            )
            edges[position] = (predecessor * projected[block, position]) @ successor.T
            taken = int(np.argmax(unary[block, position] + edges[position, taken]))
            proposals.append(int(top_ids[block, position, taken]))
        lattices.append(
            {
                "position": int(anchor),
                "anchor": int(tokens[anchor]),
                "candidates": top_ids[block].reshape(-1).tolist(),
                "unary": unary[block].reshape(-1).astype(float).tolist(),
                "edges": edges.reshape(-1).astype(float).tolist(),
                "proposals": proposals,
            }
        )
    return lattices


def write_draft(
    model: MuseGlimmerModel,
    directory: Path,
    tokens: np.ndarray,
    target_rows: np.ndarray,
    anchors,
    rows: int,
    out: Path,
) -> None:
    """draft.json of the draft in directory after target_rows (see
    draft_proposal_rows)."""
    draft = DraftCheckpoint(directory)
    proposal_rows = draft_proposal_rows(
        model, draft, tokens, target_rows, anchors, rows
    )
    description = {
        "draft": str(directory.absolute()),
        "rows": rows,
        "target_layer_ids": draft.flash["target_layer_ids"],
        "blocks": draft_lattices(model, draft, proposal_rows, tokens, anchors),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "draft.json").write_text(json.dumps(description) + "\n")
    print(f"wrote the draft's lattices after {len(anchors)} anchors to {out}")


@dataclass
class Forward:
    """What one forward pass over a token sequence dumps (see the module's
    description of OUT_DIR)."""

    logits: np.ndarray
    residual_norms: np.ndarray
    residuals: np.ndarray


def forward(model: MuseGlimmerModel, tokens: np.ndarray, residual_layers=()) -> Forward:
    """The forward pass over tokens, keeping the residual rows of
    residual_layers."""
    layout, count = model.layout, len(tokens)
    residual_layers = list(residual_layers)
    if not count or tokens.min() < 0 or tokens.max() >= layout.vocabulary:
        raise ValueError(f"tokens must be 1 or more ids below {layout.vocabulary}")
    if any(not 0 <= layer < layout.layers for layer in residual_layers):
        raise ValueError(f"residual layers must be below {layout.layers}")
    norms = np.empty((layout.layers, 2, count), np.float32)
    residuals = np.empty((len(residual_layers), 2, count, layout.hidden), np.float32)
    table = rotary_table(count, layout.head_dim, layout.rope_theta)
    hidden = unweighted_norm(model.tensor("token_embd.weight", tokens), layout.norm_eps)
    for layer in range(layout.layers):
        started = time.monotonic()
        normed = rms_norm(hidden, model.weight(layer, "attn_norm"), layout.norm_eps)
        hidden = hidden + rms_norm(
            attention(model, layer, normed, table),
            model.weight(layer, "post_attention_norm"),
            POST_NORM_EPSILON,
        )
        stages = [hidden]
        normed = rms_norm(hidden, model.weight(layer, "ffn_norm"), layout.norm_eps)
        hidden = hidden + rms_norm(
            ffn(model, layer, normed),
            model.weight(layer, "post_ffw_norm"),
            POST_NORM_EPSILON,
        )
        stages.append(hidden)
        for stage, rows in enumerate(stages):
            norms[layer, stage] = np.linalg.norm(rows, axis=-1)
            if layer in residual_layers:
                residuals[residual_layers.index(layer), stage] = rows
        print(
            f"layer {layer}: {time.monotonic() - started:.1f} s",
            file=sys.stderr,
            flush=True,
        )
    return Forward(head(model, hidden), norms, residuals)


def write_reference(
    path: Path,
    tokens: np.ndarray,
    out: Path,
    residual_layers=(),
    records: int = 16,
    draft: Path | None = None,
    draft_anchors=(),
    draft_rows: int = 8,
    draft_context: Path | None = None,
    lora: Path | None = None,
) -> None:
    started = time.monotonic()
    if lora is not None and draft is not None:
        # A draft proposes with the head as the checkpoint holds it, without
        # an adapter's update, which a merged model no longer has.
        raise ValueError("--lora runs the target alone, without --draft")
    model = open_model(path, lora)
    residual_layers = list(residual_layers)
    if draft is not None and draft_context is not None:
        width = model.layout.hidden * len(
            DraftCheckpoint(draft).flash["target_layer_ids"]
        )
        rows = np.fromfile(draft_context, dtype="<f4")
        if rows.size % width:
            raise ValueError(
                f"{draft_context} is not whole rows of {width} fp32 values"
            )
        write_draft(
            model,
            draft,
            tokens,
            rows.reshape(-1, width),
            draft_anchors,
            draft_rows,
            out,
        )
        return
    read = DraftCheckpoint(draft).flash["target_layer_ids"] if draft is not None else []
    kept = residual_layers + [layer for layer in read if layer not in residual_layers]
    result = forward(model, tokens, kept)
    if draft is not None:
        # The rows the target's layers write, after their FFN, side by side.
        target_rows = np.concatenate(
            [result.residuals[kept.index(layer), 1] for layer in read], axis=1
        )
        write_draft(model, draft, tokens, target_rows, draft_anchors, draft_rows, out)
    result.residuals = result.residuals[: len(residual_layers)]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "tokens.npy", tokens.astype(np.uint32))
    np.save(out / "logits.npy", result.logits)
    np.save(out / "residual_norms.npy", result.residual_norms)
    np.save(out / "residuals.npy", result.residuals)
    prefixes = record_prefixes(len(tokens), records)
    if prefixes:
        (out / "sequences.txt").write_text(" ".join(map(str, tokens)) + "\n")
        (out / "records.txt").write_text("".join(f"0 {n}\n" for n in prefixes))
        rows = result.logits[[length - 1 for length in prefixes]]
        rows.astype("<f4").tofile(out / "logits.f32")
    description = {
        **model.describe(),
        "gguf_py": metadata.version("gguf"),
        "layout": asdict(model.layout),
        "tokens": len(tokens),
        "residual_layers": list(residual_layers),
        "records": prefixes,
        "seconds": round(time.monotonic() - started, 1),
    }
    (out / "reference.json").write_text(json.dumps(description, indent=2) + "\n")
    print(
        f"wrote the reference of {len(tokens)} tokens to {out} in "
        f"{description['seconds']} s; the next token is "
        f"{int(result.logits[-1].argmax())}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--residual-layers",
        type=layer_list,
        default=[],
        help="comma-separated layers whose residual rows to dump",
    )
    parser.add_argument(
        "--records", type=int, default=16, help="prefixes in the logits dump"
    )
    parser.add_argument(
        "--draft",
        type=Path,
        help="the directory of the model's DFlash2 draft, to run it too",
    )
    parser.add_argument(
        "--draft-anchors",
        type=layer_list,
        default=[],
        help="comma-separated positions of the tokens whose blocks the draft drafts",
    )
    parser.add_argument(
        "--draft-rows", type=int, default=8, help="the rows of a draft's block"
    )
    parser.add_argument(
        "--draft-context",
        type=Path,
        help="fp32 rows the draft reads in place of the reference's own; "
        "the target's forward does not run",
    )
    parser.add_argument(
        "--lora", type=Path, help="a PEFT LoRA adapter's directory, merged"
    )
    args = parser.parse_args()
    if (args.draft is None) != (not args.draft_anchors) or (
        args.draft_context and not args.draft
    ):
        parser.error("--draft, --draft-anchors and --draft-context go together")
    write_reference(
        args.model,
        read_tokens(args.tokens),
        args.output,
        args.residual_layers,
        args.records,
        args.draft,
        args.draft_anchors,
        args.draft_rows,
        args.draft_context,
        args.lora,
    )
