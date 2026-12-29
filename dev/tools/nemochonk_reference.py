#!/usr/bin/env python3
"""fp32 reference forward of NemoChonk (Mistral 5 Nano), read from a GGUF.

    python dev/tools/nemochonk_reference.py MODEL.gguf TOKENS OUT_DIR [--blocks 3-7] [--served]

TOKENS is a .npy array or a text file of whitespace-separated ids. OUT_DIR receives
blockNN.npz, the rows inside each block; streams.npy [streams, tokens, hidden], the
residual after the last block run; and after the model's last block logits.npy [tokens,
vocabulary]. One matrix is decoded at a time and one routed expert, so a release's
blocks run in little memory. --blocks runs these alone, from the streams.npy that the
blocks before them left; without it, all from the tokens. --served rounds as Mistral
serves the model: the inputs of the matrices its checkpoint holds FP8 scales for to MXFP8,
the K/V and the indexer's queries and keys to FP8. The weights stay the file's.

A block is a mixer, a delta product or attention over selected tokens, then a mixture, a
dense FFN or nothing. Rows of k, v, beta and their filters are put in the engine's order,
a head's updates side by side.
"""

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dev.tools.reference_common import (  # noqa: E402
    read_tokens,
    rms_norm,
    sigmoid,
    softcap,
    unweighted_norm,
)

ARCHITECTURE = "nemochonk"
# Fixed by the architecture; no header key holds them.
UPDATES = 3
ACTIVATION_CLAMP = 16.0
KEY_EPSILON = 1e-6
# The matrices whose inputs are rounded where the model is served, but for a delta
# product's: Mistral's checkpoint holds no FP8 scales for those, nor for any others.
ROUNDED_INPUTS = frozenset(
    ("attn_q", "attn_k", "attn_v", "attn_output", "indexer.attn_q_b")
    + ("ffn_up", "ffn_down", "ffn_up_shexp", "ffn_down_shexp")
    + ("ffn_up_exps", "ffn_down_exps")
)
# Values that share a scale, in the inputs and in the K/V.
INPUT_BLOCK, CACHE_BLOCK = 32, 128
# Query rows and output head rows at once, which bound the memory.
ATTENTION_ROWS = 256
HEAD_ROWS = 16384


@dataclass(frozen=True)
class NemoChonkLayout:
    blocks: int
    hidden: int
    vocabulary: int
    streams: int
    attending: tuple[bool, ...]
    # Each block's FFN: "mixture", "dense" or "".
    ffn: tuple[str, ...]
    query_heads: int
    head_dim: int
    indexer_heads: int
    indexer_dim: int
    selected: int
    delta_heads: int
    # Widths of a delta head's keys and values.
    key: int
    value: int
    taps: int
    experts: int
    experts_per_token: int
    routed_scale: float
    # Whether the router's bias joins the logits, not their sigmoids.
    bias_on_logits: bool
    norm_eps: float
    indexer_eps: float


class NemoChonkModel:
    """A GGUF's layout and tensors, each dequantized to fp32 as it is read."""

    def __init__(self, path: Path, served=False):
        self.path, self.served = path, served
        self.reader = gguf.GGUFReader(path)
        self.tensors = {tensor.name: tensor for tensor in self.reader.tensors}
        self.layout = self.read_layout()

    def value(self, key, default=None):
        entry = self.reader.get_field(key)
        if entry is not None:
            return entry.contents()
        if default is None:
            raise ValueError(f"{self.path} lacks {key}")
        return default

    def read_layout(self) -> NemoChonkLayout:
        if (architecture := self.value("general.architecture")) != ARCHITECTURE:
            raise ValueError(
                f"{self.path} is a {architecture} GGUF, not {ARCHITECTURE}"
            )

        def key(name, default=None):
            return self.value(f"{ARCHITECTURE}.{name}", default)

        blocks = key("block_count") - key("nextn_predict_layers", 0)
        dense, mixture = (
            key("feed_forward_length"),
            key("expert_feed_forward_length"),
        )
        heads = key("ssm.group_count")
        return NemoChonkLayout(
            blocks=blocks,
            hidden=key("embedding_length"),
            vocabulary=len(self.tensors["output.weight"].data),
            streams=key("hyper_connection.count"),
            attending=tuple(
                count > 0 for count in key("attention.head_count_kv")[:blocks]
            ),
            ffn=tuple(
                "mixture" if mixture[block] else "dense" if dense[block] else ""
                for block in range(blocks)
            ),
            query_heads=key("attention.head_count"),
            head_dim=key("attention.key_length"),
            indexer_heads=key("attention.indexer.head_count"),
            indexer_dim=key("attention.indexer.key_length"),
            selected=key("attention.indexer.top_k"),
            delta_heads=heads,
            key=key("ssm.state_size"),
            value=key("ssm.inner_size") // heads,
            taps=key("ssm.conv_kernel"),
            experts=key("expert_count"),
            experts_per_token=key("expert_used_count"),
            routed_scale=key("expert_weights_scale"),
            bias_on_logits={"score": False, "logit": True}[key("router_bias_space")],
            norm_eps=key("attention.layer_norm_rms_epsilon"),
            indexer_eps=key("attention.layer_norm_epsilon"),
        )

    def tensor(self, name: str, rows=None) -> np.ndarray:
        """A tensor's fp32 values, row-major in the reverse of the GGUF's dimensions, or
        those at `rows` of its outermost one."""
        tensor = self.tensors.get(name)
        if tensor is None:
            raise ValueError(f"{self.path} lacks {name}")
        data = tensor.data if rows is None else tensor.data[rows]
        return np.asarray(gguf.dequantize(data, tensor.tensor_type), dtype=np.float32)

    def weight(self, block: int, name: str, rows=None) -> np.ndarray:
        return self.tensor(f"blk.{block}.{name}.weight", rows)

    def bias(self, block: int, name: str) -> np.ndarray:
        return self.tensor(f"blk.{block}.{name}.bias")

    def project(self, block: int, name: str, x: np.ndarray, expert=None) -> np.ndarray:
        if self.rounds_inputs(block, name):
            x = self.rounded(x, INPUT_BLOCK)
        return x @ self.weight(block, name, expert).T

    def rounds_inputs(self, block: int, name: str) -> bool:
        mixer = name.startswith("attn_")
        return name in ROUNDED_INPUTS and (self.layout.attending[block] or not mixer)

    def rounded(self, x: np.ndarray, block: int) -> np.ndarray:
        return fp8(x, block) if self.served else x


def fp8(x: np.ndarray, block: int) -> np.ndarray:
    """x as E4M3 values, each `block` of them times the least power of two that holds the
    largest, rounded to nearest, ties to even."""
    blocks = x.reshape(*x.shape[:-1], -1, block)
    mantissa, exponent = np.frexp(np.abs(blocks).max(axis=-1, keepdims=True) / 448)
    exponent -= mantissa == 0.5
    scaled = np.ldexp(blocks, -exponent)
    # Three bits past the leading one, which is at least 2^-6.
    step = np.maximum(np.frexp(scaled)[1] - 1, -6) - 3
    rounded = np.ldexp(np.rint(np.ldexp(scaled, -step)), step + exponent)
    return rounded.reshape(x.shape)


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def clamped_square(x: np.ndarray) -> np.ndarray:
    return np.maximum(softcap(x, ACTIVATION_CLAMP), 0) ** 2


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + KEY_EPSILON)


def layer_norm(x: np.ndarray, weight, bias, eps: float) -> np.ndarray:
    centred = x - x.mean(axis=-1, keepdims=True)
    return unweighted_norm(centred, eps) * weight + bias


def read(model: NemoChonkModel, name: str, streams: np.ndarray, norm: str):
    """The streams' weighted sum, normed, which a sublayer or the head reads."""
    rows = np.tensordot(model.tensor(f"{name}.weight"), streams, 1)
    return rms_norm(rows, model.tensor(f"{norm}.weight"), model.layout.norm_eps)


def write(model: NemoChonkModel, name: str, streams: np.ndarray, rows: np.ndarray):
    """The streams once a sublayer's rows are written: each keeps a part of itself."""
    count = model.layout.streams
    keep = model.tensor(f"{name}_mix.weight").reshape(count, count)
    if np.any(keep != np.diag(np.diag(keep))):
        raise ValueError(f"{name}_mix mixes streams")
    gain = model.tensor(f"{name}_write.weight")
    return np.diag(keep)[:, None, None] * streams + gain[:, None, None] * rows


def heads_first(model: NemoChonkModel, columns: np.ndarray, width: int) -> np.ndarray:
    """Columns [updates][heads][width], as a GGUF holds them, as [heads][updates][width]."""
    shape = (len(columns), UPDATES, model.layout.delta_heads, width)
    return columns.reshape(shape).swapaxes(1, 2).reshape(len(columns), -1)


def delta_product(model: NemoChonkModel, block: int, x: np.ndarray):
    """The mixer's output, its packed inputs, and its state after the last row: the
    convolution's last inputs and each head's [value][key]."""
    layout, count = model.layout, len(x)
    heads, key, value = layout.delta_heads, layout.key, layout.value

    def updates(name, width):
        return heads_first(model, model.project(block, name, x), width)

    convolved = [
        model.project(block, "attn_q", x),
        updates("attn_k", key),
        updates("attn_v", value),
    ]
    ends = np.cumsum([rows.shape[1] for rows in convolved])
    packed = np.concatenate(
        [
            *convolved,
            model.project(block, "attn_gate", x),
            updates("ssm_beta", 1),
            model.project(block, "ssm_alpha", x),
        ],
        axis=1,
    )
    gate, beta, alpha = np.split(
        packed[:, ends[-1] :],
        np.cumsum([heads * value, heads * UPDATES]),
        axis=1,
    )
    q, k, v = np.split(model.weight(block, "ssm_conv1d").T, ends[:-1], axis=1)
    filters = np.concatenate(
        [q, heads_first(model, k, key), heads_first(model, v, value)], axis=1
    )
    # Each filter's first tap is of the oldest row.
    history = np.zeros((layout.taps - 1, ends[-1]), np.float32)
    inputs = np.concatenate([history, packed[:, : ends[-1]]])
    mixed = silu(sum(inputs[at : at + count] * tap for at, tap in enumerate(filters)))
    q, k, v = np.split(mixed, ends[:-1], axis=1)
    q = unit(q.reshape(count, heads, key)) / np.sqrt(np.float32(key))
    k = unit(k.reshape(count, heads, UPDATES, key))
    v = v.reshape(count, heads, UPDATES, value)
    beta = sigmoid(beta).reshape(count, heads, UPDATES)
    # The GGUF holds -exp(A_log).
    rate = np.logaddexp(np.float32(0), alpha + model.bias(block, "ssm_dt"))
    decay = np.exp(model.weight(block, "ssm_a") * rate)
    memory = np.zeros((heads, value, key), np.float32)
    outputs = np.empty((count, heads, value), np.float32)
    for row in range(count):
        memory *= decay[row, :, None, None]
        for update in range(UPDATES):
            told = k[row, :, update]
            error = v[row, :, update] - np.einsum("hvk,hk->hv", memory, told)
            step = beta[row, :, update, None] * error
            memory += step[:, :, None] * told[:, None, :]
        outputs[row] = np.einsum("hvk,hk->hv", memory, q[row])
    gated = outputs * silu(gate).reshape(outputs.shape)
    normed = unweighted_norm(gated, layout.norm_eps).reshape(count, -1)
    result = model.project(
        block, "attn_output", normed * model.weight(block, "ssm_norm")
    )
    return result, packed, (inputs[count:], memory)


def visible_tokens(model: NemoChonkModel, block: int, x: np.ndarray, selected: int):
    """Whether row r attends to token t: all up to its own while they are no more than
    `selected`, then the best by the indexer's score, the lower position first."""
    layout, count = model.layout, len(x)
    visible = np.tri(count, dtype=bool)
    if count <= selected:
        return visible

    def norm(name, rows):
        name = f"indexer.{name}"
        return layer_norm(
            rows, model.weight(block, name), model.bias(block, name), layout.indexer_eps
        )

    queries = model.project(block, "indexer.attn_q_b", norm("q_norm", x))
    queries = queries.reshape(count, layout.indexer_heads, layout.indexer_dim)
    queries = model.rounded(queries, CACHE_BLOCK)
    keys = norm("k_norm", model.project(block, "indexer.attn_k", x))
    keys = model.rounded(keys, CACHE_BLOCK)
    # The definition divides these by a constant, which changes no order.
    weights = model.project(block, "indexer.proj", x)
    for row in range(selected, count):
        told = np.maximum(queries[row] @ keys[: row + 1].T, 0)
        order = np.argsort(-(weights[row] @ told), kind="stable")
        visible[row, order[selected:]] = False
    return visible


def attention(model: NemoChonkModel, block: int, x: np.ndarray, selected: int):
    layout, count, dim = model.layout, len(x), model.layout.head_dim
    visible = visible_tokens(model, block, x, selected)
    queries = model.project(block, "attn_q", x).reshape(count, layout.query_heads, dim)
    keys, values = (
        model.rounded(model.project(block, name, x), CACHE_BLOCK)
        for name in ("attn_k", "attn_v")
    )
    context = np.empty_like(queries)
    for start in range(0, count, ATTENTION_ROWS):
        rows = slice(start, start + ATTENTION_ROWS)
        scores = queries[rows] @ keys.T * dim**-0.5
        scores = np.where(visible[rows, None], scores, -np.inf)
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        context[rows] = weights / weights.sum(axis=-1, keepdims=True) @ values
    return model.project(block, "attn_output", context.reshape(count, -1))


def two_matrices(model: NemoChonkModel, block: int, name: str, x: np.ndarray):
    up = clamped_square(model.project(block, f"ffn_up{name}", x))
    return model.project(block, f"ffn_down{name}", up)


def mixture(model: NemoChonkModel, block: int, x: np.ndarray):
    """The routed experts' output, each row's experts, best first, and their weights."""
    layout = model.layout
    logits = model.project(block, "ffn_gate_inp", x)
    bias = model.bias(block, "exp_probs_b")
    scores = sigmoid(logits)
    ranks = sigmoid(logits + bias) if layout.bias_on_logits else scores + bias
    experts = np.argsort(-ranks, axis=1, kind="stable")[:, : layout.experts_per_token]
    weights = np.take_along_axis(scores, experts, axis=1)
    weights *= layout.routed_scale / weights.sum(axis=1, keepdims=True)
    latent = model.project(block, "ffn_latent_down", x)
    routed = np.zeros_like(latent)
    for expert in np.unique(experts):
        rows, places = np.nonzero(experts == expert)
        up = clamped_square(
            model.project(block, "ffn_up_exps", latent[rows], int(expert))
        )
        output = model.project(block, "ffn_down_exps", up, int(expert))
        routed[rows] += weights[rows, places, None] * output
    routed = rms_norm(routed, model.weight(block, "ffn_routed_norm"), layout.norm_eps)
    return model.project(block, "ffn_latent_up", routed), experts, weights


def run_block(model: NemoChonkModel, block: int, streams: np.ndarray, selected=None):
    """The streams [streams, tokens, hidden] after a block, and its rows by name; from an
    empty state."""
    layout, name = model.layout, f"blk.{block}"
    rows = {
        "mixer_input": read(model, f"{name}.hc_attn_read", streams, f"{name}.attn_norm")
    }
    if layout.ffn[block] == "mixture":
        # Routed experts read the streams as they are before the mixer writes.
        rows["router_input"] = read(
            model, f"{name}.hc_moe_read", streams, f"{name}.ffn_pre_exp_norm"
        )
    if layout.attending[block]:
        rows["mixer_output"] = attention(
            model, block, rows["mixer_input"], selected or layout.selected
        )
    else:
        rows["mixer_output"], rows["packed"], (rows["carry"], rows["memory"]) = (
            delta_product(model, block, rows["mixer_input"])
        )
    streams = write(model, f"{name}.hc_attn", streams, rows["mixer_output"])
    if not layout.ffn[block]:
        return streams, rows
    rows["ffn_input"] = read(model, f"{name}.hc_ffn_read", streams, f"{name}.ffn_norm")
    if layout.ffn[block] == "mixture":
        rows["shared"] = two_matrices(model, block, "_shexp", rows["ffn_input"])
        rows["routed"], rows["experts"], rows["expert_weights"] = mixture(
            model, block, rows["router_input"]
        )
        rows["ffn_output"] = rows["shared"] + rows["routed"]
    else:
        rows["ffn_output"] = two_matrices(model, block, "", rows["ffn_input"])
    return write(model, f"{name}.hc_ffn", streams, rows["ffn_output"]), rows


def embed(model: NemoChonkModel, tokens: np.ndarray) -> np.ndarray:
    layout = model.layout
    if not len(tokens) or tokens.min() < 0 or tokens.max() >= layout.vocabulary:
        raise ValueError(f"tokens must be 1 or more ids below {layout.vocabulary}")
    rows = model.tensor("token_embd.weight", tokens)
    return np.repeat(rows[None], layout.streams, axis=0)


def readout(model: NemoChonkModel, streams: np.ndarray):
    """The rows the output head reads, and its logits."""
    rows = read(model, "hc_head_read", streams, "output_norm")
    logits = np.empty((len(rows), model.layout.vocabulary), np.float32)
    for start in range(0, model.layout.vocabulary, HEAD_ROWS):
        part = slice(start, start + HEAD_ROWS)
        logits[:, part] = rows @ model.tensor("output.weight", part).T
    return rows, logits


@dataclass
class Forward:
    logits: np.ndarray
    # Rows a mixer reads, by block; at the block past the last, those the head reads.
    captures: dict[int, np.ndarray] = field(default_factory=dict)
    # Each mixture's experts and weights, and each delta product's state after the tokens.
    routes: dict[int, tuple] = field(default_factory=dict)
    states: dict[int, tuple] = field(default_factory=dict)


def forward(
    model: NemoChonkModel, tokens: np.ndarray, captures=(), selected=None
) -> Forward:
    result, streams = Forward(np.empty(0)), embed(model, tokens)
    for block in range(model.layout.blocks):
        streams, rows = run_block(model, block, streams, selected)
        if block in captures:
            result.captures[block] = rows["mixer_input"]
        if "experts" in rows:
            result.routes[block] = rows["experts"], rows["expert_weights"]
        if "memory" in rows:
            result.states[block] = rows["carry"], rows["memory"]
    rows, result.logits = readout(model, streams)
    if model.layout.blocks in captures:
        result.captures[model.layout.blocks] = rows
    return result


def block_range(text: str) -> range:
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blocks", type=block_range, help="FIRST-LAST, or one block")
    parser.add_argument("--served", action="store_true", help="round as Mistral serves")
    args = parser.parse_args()
    model = NemoChonkModel(args.model, args.served)
    blocks = args.blocks or range(model.layout.blocks)
    if not blocks or blocks[-1] >= model.layout.blocks:
        parser.error(f"--blocks must be below {model.layout.blocks}")
    args.output.mkdir(parents=True, exist_ok=True)
    kept = args.output / "streams.npy"
    streams = np.load(kept) if blocks[0] else embed(model, read_tokens(args.tokens))
    for block in blocks:
        started = time.monotonic()
        streams, rows = run_block(model, block, streams)
        np.savez(args.output / f"block{block:02}.npz", **rows)
        np.save(kept, streams)
        print(f"block {block}: {time.monotonic() - started:.1f} s", flush=True)
    if blocks[-1] == model.layout.blocks - 1:
        _, logits = readout(model, streams)
        np.save(args.output / "logits.npy", logits)
        print(f"the next token is {int(logits[-1].argmax())}")


if __name__ == "__main__":
    main()
