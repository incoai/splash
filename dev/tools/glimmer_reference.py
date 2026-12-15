#!/usr/bin/env python3
"""fp32 reference forward of Muse Glimmer, read from a GGUF or an MLX checkpoint.

This is the executable specification Splash's Muse Glimmer target is graded
against. It reads a GGUF of llama.cpp's ``muse-glimmer`` architecture with
gguf-py, which also dequantizes its tensors, or the directory of an MLX
checkpoint (mlx-vlm's ``muse_glimmer``: its config.json and affine-quantized
safetensors, which it dequantizes itself, as numpy reads them), and runs the
forward pass of mlx-vlm's ``muse_glimmer`` implementation entirely in numpy
fp32, one layer at a time, so that it never holds more than one layer's
weights:

- the token table's rows, then an RMS norm without weight
  (``x * rsqrt(mean(x^2) + eps)``);
- pre-norm and post-norm (sandwich) layers: the attention reads the RMS norm
  of the residual (``attn_norm``) and its output is RMS-normed
  (``post_attention_norm``, epsilon 1e-8) before it is added; the FFN alike
  (``ffn_norm``, ``post_ffw_norm``, epsilon 1e-8). The GGUF holds these
  norms' ``1 + w`` (llama.cpp's converter folds the checkpoint's centered
  scale), so they are ``x * rsqrt(mean(x^2) + eps) * w`` here;
- attention of 32 query heads over 2 KV heads of 128 (query head h reads KV
  head h // 16), each head's q and k RMS-normed by the GGUF's ``attn_q_norm``
  and ``attn_k_norm``, which the converter wrote as the checkpoint's
  ``qk_scale_factor`` and ones: the checkpoint's weightless q/k norm and its
  query scale. The GGUF's q and k rows are in llama.cpp's interleaved RoPE
  order (the converter's ``_unpermute_for_rope``), so a rotated layer turns
  dimension pairs (2i, 2i + 1) by p * theta^(-2i / 128), absolute position p,
  ``rope.freq_base``; the layers ``sliding_window_pattern`` names are rotated
  and attend the ``sliding_window`` keys ending at their row, the row's own
  included; the others attend every key up to their row without RoPE (NoPE).
  Scores are scaled by 1/sqrt(128), and each head's output rows are multiplied
  by the sigmoid of the head's gate (``attn_gate``, of the attention's input
  rows) before the output projection;
- a dense SwiGLU (``ffn_gate``, ``ffn_up``, ``ffn_down``) on every layer;
- the final norm (a plain weighted RMS norm, ``output_norm``), the untied
  output head in fp32, the logits times ``logit_scale`` (the checkpoint's
  ``output_multiplier``) and capped by ``cap * tanh(logits / cap)``
  (``final_logit_softcapping``).

The geometry comes from the GGUF's ``muse-glimmer.*`` keys, so a small
synthetic Muse Glimmer GGUF runs as the real one does. An MLX checkpoint
(GlimmerCheckpoint) is read as the GGUF llama.cpp's converter would write from
it: its centered norms' ``1 + w``, its q/k norms as its ``qk_scale_factor``
and ones, and its q and k rows, which it stores in rotate-half order, in the
interleaved order (a permutation of each head's dimensions that changes no
score), its geometry from its config.json's text_config.

    python dev/tools/glimmer_reference.py MODEL.gguf|MLX_DIR TOKENS OUT_DIR

TOKENS is a .npy array or a text file of whitespace-separated token ids, as
the model's tokenizer and chat template give them. OUT_DIR receives:

- tokens.npy (uint32), and logits.npy, fp32 [tokens, vocabulary]: the logits
  after each prefix of the tokens, the last after all of them, capped;
- residual_norms.npy, fp32 [layers, 2, tokens]: the L2 norm of each row of
  the residual stream after each layer's attention (0) and after its FFN (1);
- residuals.npy, fp32 [layers named, 2, tokens, hidden]: those rows of the
  layers --residual-layers names. A layer's rows after its FFN are what a
  DFlash2 draft's target_layer_ids capture;
- sequences.txt, records.txt and logits.f32: the logits after --records
  prefixes spread over the tokens, the longest included, as a logits dump
  that ``dev/benchmarks/logit_compare.py`` compares with another engine's
  (``backend-benchmark --logits-from`` scores the same prefixes);
- reference.json: the GGUF or checkpoint, its layout and what was dumped.

A GGUF needs gguf-py (pip install gguf, or llama.cpp's gguf-py/), an MLX
checkpoint numpy alone; its outputs are reference data, not fixtures.
"""

import argparse
import json
import struct
import sys
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import numpy as np

ARCHITECTURE = "muse-glimmer"
# The epsilon of the norms after the attention and the FFN, which llama.cpp's
# graph fixes (muse-glimmer.cpp post_norm_eps) and the GGUF does not store:
# the checkpoint's post_norm_eps.
POST_NORM_EPSILON = 1e-8
# Query rows per attention block, which bounds its scores to heads x
# ATTENTION_ROWS x keys values.
ATTENTION_ROWS = 256
# Output head rows dequantized at once.
HEAD_ROWS = 16384
# A SwiGLU's projections, as their GGUF names spell them.
GLU = ("gate", "up", "down")


@dataclass(frozen=True)
class GlimmerLayout:
    """The model's geometry, as the GGUF's muse-glimmer.* keys give it."""

    layers: int
    hidden: int
    intermediate: int
    vocabulary: int
    heads: int
    kv_heads: int
    head_dim: int
    # The keys a sliding layer's row attends, its own included.
    window: int
    sliding: tuple[bool, ...]
    rope_theta: float
    norm_eps: float
    logit_scale: float
    softcap: float


class GlimmerModel:
    """A Muse Glimmer GGUF's layout and its tensors, each dequantized to fp32
    as it is read."""

    def __init__(self, path: Path):
        import gguf

        self.gguf = gguf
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

    def read_layout(self) -> GlimmerLayout:
        if (architecture := self.value("general.architecture")) != ARCHITECTURE:
            raise ValueError(
                f"{self.path} is a {architecture} GGUF, not {ARCHITECTURE}"
            )

        def key(name, default=None):
            return self.value(f"{ARCHITECTURE}.{name}", default)

        layers, head_dim = key("block_count"), key("attention.key_length")
        # What the forward pass implements, which every Muse Glimmer release
        # has: one head dimension, whole heads rotated, one RoPE base (the
        # converter writes no separate sliding base).
        if key("attention.value_length") != head_dim:
            raise ValueError("Muse Glimmer's keys and values have one head dimension")
        if key("rope.dimension_count", head_dim) != head_dim:
            raise ValueError("Muse Glimmer rotates the whole head")
        theta = key("rope.freq_base")
        if key("rope.freq_base_swa", theta) != theta:
            raise ValueError("Muse Glimmer's sliding layers share the RoPE base")
        # A flag a layer, or (unsloth's GGUFs) a period n, which llama.cpp
        # reads as layer il sliding where il % n < n - 1.
        pattern = key("attention.sliding_window_pattern")
        if isinstance(pattern, int):
            if pattern < 1:
                raise ValueError("Muse Glimmer's sliding window period is positive")
            sliding = tuple(layer % pattern < pattern - 1 for layer in range(layers))
        else:
            sliding = tuple(bool(layer) for layer in pattern)
        if len(sliding) != layers:
            raise ValueError("Muse Glimmer's sliding window pattern names every layer")
        return GlimmerLayout(
            layers=layers,
            hidden=key("embedding_length"),
            intermediate=key("feed_forward_length"),
            vocabulary=int(self.tensors["output.weight"].shape[1]),
            heads=key("attention.head_count"),
            kv_heads=key("attention.head_count_kv"),
            head_dim=head_dim,
            window=key("attention.sliding_window"),
            sliding=sliding,
            rope_theta=theta,
            norm_eps=key("attention.layer_norm_rms_epsilon"),
            logit_scale=key("logit_scale"),
            softcap=key("final_logit_softcapping", 0.0),
        )

    def tensor(self, name: str, rows=None) -> np.ndarray:
        """A tensor's fp32 values, row-major in the reverse of the GGUF's
        dimensions, or those of the given indices of its outermost one: the
        token table's rows, or the head's."""
        tensor = self.tensors.get(name)
        if tensor is None:
            raise ValueError(f"{self.path} lacks {name}")
        data = tensor.data if rows is None else tensor.data[rows]
        return np.asarray(
            self.gguf.dequantize(data, tensor.tensor_type), dtype=np.float32
        )

    def weight(self, layer: int, name: str, rows=None) -> np.ndarray:
        return self.tensor(f"blk.{layer}.{name}.weight", rows)

    def description(self) -> dict:
        return {
            "gguf": str(self.path.absolute()),
            "gguf_bytes": self.path.stat().st_size,
            "gguf_py": metadata.version("gguf"),
        }


def bfloat16(raw: np.ndarray) -> np.ndarray:
    """The fp32 values of bf16 bits."""
    return (raw.astype(np.uint32) << 16).view(np.float32)


class GlimmerCheckpoint:
    """An MLX Muse Glimmer checkpoint (mlx-vlm's muse_glimmer names, affine
    quantization of any width and group, as each tensor's shapes give them),
    read as the GGUF of GlimmerModel: its tensors by their GGUF names, each
    dequantized to fp32 as it is read."""

    PREFIX = "language_model.model."
    # The GGUF name of each layer tensor, and its module.
    MODULES = {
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
    CENTERED = {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"}

    def __init__(self, path: Path):
        self.path = path
        self.config = json.loads((path / "config.json").read_text())
        self.headers = {}
        for shard in sorted(path.glob("*.safetensors")):
            with shard.open("rb") as stream:
                size = struct.unpack("<Q", stream.read(8))[0]
                header = json.loads(stream.read(size))
            header.pop("__metadata__", None)
            for name, entry in header.items():
                self.headers[name] = (shard, 8 + size, entry)
        self.layout = self.read_layout()

    def read_layout(self) -> GlimmerLayout:
        text = self.config["text_config"]
        if text.get("model_type") != "muse_glimmer_text":
            raise ValueError(f"{self.path} is not a Muse Glimmer checkpoint")
        layers = text["num_hidden_layers"]
        sliding = tuple(kind == "sliding_attention" for kind in text["layer_types"])
        theta = text["rope_parameters"]["rope_theta"]
        # What the forward pass implements: RoPE of one base on the sliding
        # layers, none on the full ones.
        if list(text["layer_rope_theta"]) != [theta if s else 0 for s in sliding]:
            raise ValueError(
                "Muse Glimmer rotates its sliding layers alone, by one base"
            )
        if len(sliding) != layers:
            raise ValueError("Muse Glimmer's layer types name every layer")
        return GlimmerLayout(
            layers=layers,
            hidden=text["hidden_size"],
            intermediate=text["intermediate_size"],
            vocabulary=text["vocab_size"],
            heads=text["num_attention_heads"],
            kv_heads=text["num_key_value_heads"],
            head_dim=text["head_dim"],
            window=text["sliding_window"],
            sliding=sliding,
            rope_theta=theta,
            norm_eps=text["rms_norm_eps"],
            logit_scale=text["output_multiplier"],
            softcap=text.get("final_logit_softcapping") or 0.0,
        )

    def raw(self, name: str, rows=None) -> np.ndarray:
        """A tensor's stored values (U32, BF16 as uint16 or F32), or the
        rows of its outermost dimension that rows (a slice, or an array of
        indices) gives."""
        if name not in self.headers:
            raise ValueError(f"{self.path} lacks {name}")
        shard, start, entry = self.headers[name]
        dtype = {"U32": np.uint32, "BF16": np.uint16, "F32": np.float32}[entry["dtype"]]
        begin = entry["data_offsets"][0]
        values = np.memmap(shard, dtype, "r", start + begin, tuple(entry["shape"]))
        return np.array(values if rows is None else values[rows])

    def module(self, module: str, columns: int, rows=None) -> np.ndarray:
        """A module's fp32 weight of `columns` columns: an affine-quantized
        one's scale * q + bias of its codes q, which MLX packs little-endian
        from bit 0 of a row's 32-bit words on, at the width and in the groups
        its shapes give for that many columns, as MLX infers them; or its bf16
        or F32 weight."""
        if f"{module}.scales" not in self.headers:
            weight = self.raw(f"{module}.weight", rows)
            return bfloat16(weight) if weight.dtype == np.uint16 else weight
        codes = self.raw(f"{module}.weight", rows)
        scales = bfloat16(self.raw(f"{module}.scales", rows))
        biases = bfloat16(self.raw(f"{module}.biases", rows))
        groups = scales.shape[-1]
        bits = codes.shape[-1] * 32 // columns
        if bits * columns != codes.shape[-1] * 32 or columns % groups:
            raise ValueError(f"{module} is not {columns} affine-quantized columns")
        stream = np.ascontiguousarray(codes).view(np.uint8)
        stream = np.concatenate(
            [stream, np.zeros(stream.shape[:-1] + (1,), np.uint8)], axis=-1
        )
        offsets = np.arange(columns, dtype=np.int64) * bits
        low, shift = offsets // 8, (offsets % 8).astype(np.uint16)
        pairs = stream[..., low].astype(np.uint16) | (
            stream[..., low + 1].astype(np.uint16) << 8
        )
        q = ((pairs >> shift) & ((1 << bits) - 1)).astype(np.float32)
        group = columns // groups
        q = q.reshape(q.shape[:-1] + (groups, group))
        return (q * scales[..., None] + biases[..., None]).reshape(
            q.shape[:-2] + (columns,)
        )

    def tensor(self, name: str, rows=None) -> np.ndarray:
        hidden = self.layout.hidden
        if name == "token_embd.weight":
            return self.module(self.PREFIX + "embed_tokens", hidden, rows)
        if name == "output.weight":
            return self.module("language_model.lm_head", hidden, rows)
        if name == "output_norm.weight":
            return self.module(self.PREFIX + "norm", hidden)
        raise ValueError(f"no checkpoint tensor stands for {name}")

    def weight(self, layer: int, name: str, rows=None) -> np.ndarray:
        layout = self.layout
        if name in ("attn_q_norm", "attn_k_norm"):
            scale = (
                self.config["text_config"]["qk_scale_factor"]
                if name == "attn_q_norm"
                else 1.0
            )
            return np.full(layout.head_dim, scale, np.float32)
        columns = {
            "attn_output": layout.heads * layout.head_dim,
            "ffn_down": layout.intermediate,
        }.get(name, layout.hidden)
        values = self.module(
            f"{self.PREFIX}layers.{layer}.{self.MODULES[name]}", columns, rows
        )
        if name in self.CENTERED:
            return 1.0 + values
        if name in ("attn_q", "attn_k"):
            # Each head's rotate-half rows (pair i: rows i and i + half) in
            # the interleaved order (pair i: rows 2i and 2i + 1).
            half = layout.head_dim // 2
            values = values.reshape(-1, 2, half, values.shape[-1]).transpose(0, 2, 1, 3)
            values = values.reshape(-1, values.shape[-1])
        return values

    def description(self) -> dict:
        return {
            "mlx": str(self.path.absolute()),
            "mlx_bytes": sum(p.stat().st_size for p in self.path.glob("*.safetensors")),
        }


def open_model(path: Path):
    """A GGUF's model, or an MLX checkpoint's directory's."""
    return GlimmerCheckpoint(path) if path.is_dir() else GlimmerModel(path)


def rms_norm(x: np.ndarray, weight, eps: float) -> np.ndarray:
    normed = x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))
    return normed if weight is None else normed * weight


def sigmoid(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def swiglu(x: np.ndarray, gate: np.ndarray, up: np.ndarray, down: np.ndarray):
    gated = x @ gate.T
    return (gated * sigmoid(gated) * (x @ up.T)) @ down.T


def rotary_table(count: int, head_dim: int, theta: float):
    """cos and sin, [count, 1, head_dim / 2], of the angle the rotation turns
    position p's dimension pair i by, p * theta^(-2i / head_dim), computed in
    float64."""
    frequencies = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    angles = np.arange(count, dtype=np.float64)[:, None, None] * frequencies
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def rotate_interleaved(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Pair i is dimensions (2i, 2i + 1), as llama.cpp's interleaved (NORM)
    RoPE reads the GGUF's rows."""
    first, second = x[..., 0::2], x[..., 1::2]
    rotated = np.empty_like(x)
    rotated[..., 0::2] = first * cos - second * sin
    rotated[..., 1::2] = second * cos + first * sin
    return rotated


def attention(model, layer: int, x: np.ndarray, table) -> np.ndarray:
    """Layer's attention output for the normed rows x, before its post norm."""
    layout = model.layout
    count, group, dim = x.shape[0], layout.heads // layout.kv_heads, layout.head_dim
    queries = (x @ model.weight(layer, "attn_q").T).reshape(count, layout.heads, dim)
    keys = (x @ model.weight(layer, "attn_k").T).reshape(count, layout.kv_heads, dim)
    values = (x @ model.weight(layer, "attn_v").T).reshape(count, layout.kv_heads, dim)
    gates = (x @ model.weight(layer, "attn_gate").T).reshape(count, layout.heads, dim)
    queries = rms_norm(queries, model.weight(layer, "attn_q_norm"), layout.norm_eps)
    keys = rms_norm(keys, model.weight(layer, "attn_k_norm"), layout.norm_eps)
    if layout.sliding[layer]:
        queries = rotate_interleaved(queries, *table)
        keys = rotate_interleaved(keys, *table)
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
        scores = block.transpose(1, 2, 0, 3) @ block_keys
        scores = np.where(visible, scores * dim**-0.5, -np.inf)
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        mixed = (
            weights @ values[first:stop].transpose(1, 0, 2)[:, None]
        ) / weights.sum(axis=-1, keepdims=True)
        context[start:stop] = mixed.transpose(2, 0, 1, 3).reshape(
            stop - start, layout.heads, dim
        )
    context = context * sigmoid(gates)
    return context.reshape(count, -1) @ model.weight(layer, "attn_output").T


def head(model, x: np.ndarray) -> np.ndarray:
    layout = model.layout
    normed = rms_norm(x, model.tensor("output_norm.weight"), layout.norm_eps)
    logits = np.empty((x.shape[0], layout.vocabulary), np.float32)
    for start in range(0, layout.vocabulary, HEAD_ROWS):
        rows = slice(start, min(start + HEAD_ROWS, layout.vocabulary))
        logits[:, rows] = normed @ model.tensor("output.weight", rows).T
    logits *= np.float32(layout.logit_scale)
    if layout.softcap:
        cap = np.float32(layout.softcap)
        logits = np.tanh(logits / cap) * cap
    return logits


@dataclass
class Forward:
    """What one forward pass over a token sequence dumps (see the module's
    description of OUT_DIR)."""

    logits: np.ndarray
    residual_norms: np.ndarray
    residuals: np.ndarray


def forward(model, tokens: np.ndarray, residual_layers=(), quiet=False) -> Forward:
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
    hidden = rms_norm(model.tensor("token_embd.weight", tokens), None, layout.norm_eps)
    for layer in range(layout.layers):
        started = time.monotonic()
        normed = rms_norm(hidden, model.weight(layer, "attn_norm"), layout.norm_eps)
        mixed = attention(model, layer, normed, table)
        hidden = hidden + rms_norm(
            mixed, model.weight(layer, "post_attention_norm"), POST_NORM_EPSILON
        )
        stages = [hidden]
        normed = rms_norm(hidden, model.weight(layer, "ffn_norm"), layout.norm_eps)
        ffn = swiglu(normed, *(model.weight(layer, f"ffn_{name}") for name in GLU))
        hidden = hidden + rms_norm(
            ffn, model.weight(layer, "post_ffw_norm"), POST_NORM_EPSILON
        )
        stages.append(hidden)
        for stage, rows in enumerate(stages):
            norms[layer, stage] = np.linalg.norm(rows, axis=-1)
            if layer in residual_layers:
                residuals[residual_layers.index(layer), stage] = rows
        if not quiet:
            print(
                f"layer {layer}: {time.monotonic() - started:.1f} s",
                file=sys.stderr,
                flush=True,
            )
    return Forward(head(model, hidden), norms, residuals)


def record_prefixes(count: int, records: int) -> list[int]:
    """Up to records prefix lengths spread evenly over 1 to count - 1, the
    longest included: the proper prefixes a logits dump scores."""
    if count < 2 or records < 1:
        return []
    spread = np.linspace(1, count - 1, min(records, count - 1))
    return sorted({int(length) for length in spread.round()})


def read_tokens(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.int64).reshape(-1)
    return np.array(path.read_text().split(), dtype=np.int64)


def write_reference(
    path: Path,
    tokens: np.ndarray,
    out: Path,
    residual_layers=(),
    records: int = 16,
) -> None:
    started = time.monotonic()
    model = open_model(path)
    layout = model.layout
    result = forward(model, tokens, residual_layers)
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
        **model.description(),
        "layout": asdict(layout),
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


def layer_list(text: str) -> list[int]:
    return [int(layer) for layer in text.split(",") if layer]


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
    args = parser.parse_args()
    write_reference(
        args.model,
        read_tokens(args.tokens),
        args.output,
        args.residual_layers,
        args.records,
    )
