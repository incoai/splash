#!/usr/bin/env python3
"""fp32 reference for Muse Glimmer's vision tower of an installed model.

This is the executable specification the native Metal encoder of Muse
Glimmer's tower is graded against, as ``vision_reference.py`` is the Qwen
tower's. It reads the tower's weights from the source the engine loads: the
``vision_tower.*``, ``vision_adapter.*`` and ``vision_projection.*`` tensors
of an MLX checkpoint's ``vision/`` shards (or of a checkpoint directory
itself), whose projector may be MLX-affine quantized, or the ``v.*`` and
``mm.*`` tensors of llama.cpp's ``muse-glimmer`` projector,
``vision/mmproj.gguf``. It runs mlx-vlm's ``muse_glimmer`` vision path
(``vision.py`` and the ``Model._encode_image`` of ``muse_glimmer.py``)
entirely in numpy fp32:

- patchify the resized uint8 RGB pixels into 14x14 patches normalized by mean
  and std 0.5, each one frame repeated as the two temporal frames, a patch row
  ordered [frame, channel, patch-row, patch-col] in raster order of the grid;
- the patch embedding (no bias) plus the learned 32x32 position table
  resampled to the grid bilinearly at half-pixel centers, a tap outside the
  table weighing nothing, then ``ln_pre``;
- 50 pre-norm blocks (LayerNorm, epsilon 1e-5): attention of 16 heads of 96
  with q/k/v biases and 2D RoPE (theta 1e4) of the 1-indexed (column, row) of
  each patch, angles [column, row, column, row] over the 24 frequencies of
  each, rotated by halves; a block ``window_attention`` attends only within
  its patch's 32x32 window of the grid, a ``full_attention`` block (every
  fourth and the last) attends the whole image; then an exact (erf) GELU MLP;
- ``ln_post``, the 2x2 pixel shuffle, which writes a merged token's features
  channel-major: feature c * 4 + 2 * row + col of the merged token is channel
  c of the patch at (row, col) of its 2x2 block; merged tokens in raster order;
- the adapter (``fc1`` 6144 -> 4096, GELU, ``fc2``, GELU, no biases), the
  projection to the language width, and the RMS norm without weight
  (``perception_emb_norm``, epsilon 1e-5) that Glimmer's text embedding rows
  also get.

A GGUF projector's patch embedding is one [channel, patch-row, patch-col]
weight, the sum of the two frames' (llama.cpp's converter), and its q and k
rows (and biases) are in llama.cpp's interleaved RoPE order, which this
reference turns back into halves.

    python dev/tools/glimmer_vision_reference.py MODEL_ROOT OUT_DIR

writes a deterministic parity fixture (pixels, grid, fp32 embeddings) that
``dev/tests/engine/vision_encoder_test.mm`` reads; the default image is
504x560 pixels, a 36x40 patch grid, so the window blocks see four windows of
the grid, two of them partial.
"""

import argparse
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from install import gguf  # noqa: E402

PATCH = 14
FRAMES = 2
MERGE = 2
NORM_EPS = 1e-5
OUTPUT_NORM_EPS = 1e-5
ROPE_THETA = 10000.0


@dataclass(frozen=True)
class VisionLayout:
    """The tower's geometry, mirroring ``ops::kMuseGlimmerVisionLayout``."""

    depth: int = 50
    hidden: int = 1536
    patch_dim: int = FRAMES * 3 * PATCH * PATCH
    intermediate: int = 8960
    merged_hidden: int = 6144
    projector_hidden: int = 4096
    out_hidden: int = 6656
    heads: int = 16
    position_grid_side: int = 32
    window_side: int = 32

    def full_attention(self, block: int) -> bool:
        """Every fourth block and the last attend the whole image."""
        return (block + 1) % 4 == 0 or block == self.depth - 1


def tensor_names(layout: VisionLayout):
    """(reference name, checkpoint tensor name) of every weight the tower
    reads from an MLX checkpoint."""

    def pair(reference, mlx):
        yield reference + ".weight", "vision_tower." + mlx + ".weight"
        yield reference + ".bias", "vision_tower." + mlx + ".bias"

    yield "patch_embed.weight", "vision_tower.patch_embedder.patch_embedding.weight"
    yield "pos_embed", "vision_tower.patch_embedder.position_embedding_table.weight"
    yield from pair("ln_pre", "ln_pre")
    for block in range(layout.depth):
        prefix = f"blocks.{block}."
        mlx = f"layers.{block}."
        yield from pair(prefix + "norm1", mlx + "norm1")
        for projection in ("q", "k", "v"):
            yield from pair(prefix + projection, mlx + f"attn.{projection}_proj")
        yield from pair(prefix + "proj", mlx + "attn.proj")
        yield from pair(prefix + "norm2", mlx + "norm2")
        yield from pair(prefix + "fc1", mlx + "mlp.fc1")
        yield from pair(prefix + "fc2", mlx + "mlp.fc2")
    yield from pair("ln_post", "ln_post")
    yield "adapter.fc1.weight", "vision_adapter.fc1.weight"
    yield "adapter.fc2.weight", "vision_adapter.fc2.weight"
    yield "projection.weight", "vision_projection.weight"


def gguf_names(layout: VisionLayout):
    """(reference name, mmproj tensor name) of every weight the tower reads
    from llama.cpp's muse-glimmer projector."""

    def pair(reference, name):
        yield reference + ".weight", name + ".weight"
        yield reference + ".bias", name + ".bias"

    yield "patch_embed.weight", "v.patch_embd.weight"
    yield "pos_embed", "v.position_embd.weight"
    yield from pair("ln_pre", "v.pre_ln")
    for block in range(layout.depth):
        prefix, name = f"blocks.{block}.", f"v.blk.{block}."
        yield from pair(prefix + "norm1", name + "ln1")
        for projection in ("q", "k", "v"):
            yield from pair(prefix + projection, name + f"attn_{projection}")
        yield from pair(prefix + "proj", name + "attn_out")
        yield from pair(prefix + "norm2", name + "ln2")
        yield from pair(prefix + "fc1", name + "ffn_up")
        yield from pair(prefix + "fc2", name + "ffn_down")
    yield from pair("ln_post", "v.post_ln")
    yield "adapter.fc1.weight", "mm.0.weight"
    yield "adapter.fc2.weight", "mm.1.weight"
    yield "projection.weight", "mm.2.weight"


def bf16_to_f32(words: np.ndarray) -> np.ndarray:
    return (words.astype(np.uint32) << 16).view(np.float32)


def raw_to_f32(raw: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return bf16_to_f32(raw.view(np.uint16))
    if dtype == "F16":
        return raw.view(np.float16).astype(np.float32)
    if dtype == "F32":
        return raw.view(np.float32).copy()
    raise ValueError(f"unsupported vision tensor dtype {dtype}")


def dequantize_affine(
    packed: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int
):
    """An MLX affine-quantized weight [rows, columns] in fp32: each group of
    columns / scales.shape[1] values is q * scale + bias, q the unsigned
    `bits`-bit fields of the packed uint32 words, low bits first."""
    rows = packed.shape[0]
    per_word = 32 // bits
    shifts = (np.arange(per_word, dtype=np.uint32) * bits)[None, None, :]
    fields = (packed[:, :, None] >> shifts) & np.uint32((1 << bits) - 1)
    values = fields.reshape(rows, -1).astype(np.float32)
    group = values.shape[1] // scales.shape[1]
    values = values.reshape(rows, scales.shape[1], group)
    return (values * scales[:, :, None] + biases[:, :, None]).reshape(rows, -1)


def read_checkpoint(directory: Path, names, bits: int | None) -> dict:
    """The fp32 values of the named tensors among directory's safetensors
    shards, BF16, F16 or F32, or MLX-affine quantized (`bits` from the
    config's quantization) where a .scales tensor stands beside the weight."""
    headers = []
    for shard in sorted(directory.glob("*.safetensors")):
        with shard.open("rb") as file:
            length = struct.unpack("<Q", file.read(8))[0]
            headers.append((shard, length, json.loads(file.read(length))))

    def raw(name):
        for shard, length, header in headers:
            if name in header:
                record = header[name]
                begin, end = record["data_offsets"]
                data = np.memmap(shard, dtype=np.uint8, mode="r", offset=8 + length)
                return np.asarray(data[begin:end]), record["dtype"], record["shape"]
        return None

    found = {}
    for name in names:
        tensor = raw(name)
        if tensor is None:
            continue
        values, dtype, shape = tensor
        stem = name.rsplit(".", 1)[0]
        scales = raw(stem + ".scales") if name.endswith(".weight") else None
        if scales is not None:
            if dtype != "U32" or bits is None:
                raise ValueError(f"unexpected quantized tensor {name}")
            biases = raw(stem + ".biases")
            found[name] = dequantize_affine(
                values.view(np.uint32).reshape(shape),
                raw_to_f32(scales[0], scales[1]).reshape(scales[2]),
                raw_to_f32(biases[0], biases[1]).reshape(biases[2]),
                bits,
            )
        else:
            found[name] = raw_to_f32(values, dtype).reshape(shape)
    missing = sorted(set(names) - set(found))
    if missing:
        raise ValueError(f"{directory} lacks vision tensors: {', '.join(missing[:3])}")
    return found


# ggml type -> (name, element dtype); the ones a projector's tensors may be,
# and Q8_0 (blocks of an F16 scale and 32 signed bytes), which unsloth's
# mmproj-*-Q8_0.gguf quantizes its matrices to.
GGUF_TYPES = {0: ("F32", np.float32), 1: ("F16", np.float16), 30: ("BF16", np.uint16)}
Q8_0 = 8
Q8_BLOCK = np.dtype([("scale", "<f2"), ("values", "i1", (32,))])
# And Q4_K and Q6_K, which unsloth's mmproj-kquant.gguf quantizes its
# matrices to: super-blocks of 256 values (ggml-common.h).
Q4_K, Q6_K = 12, 14
Q4_K_BLOCK = np.dtype(
    [("d", "<f2"), ("dmin", "<f2"), ("scales", "u1", (12,)), ("qs", "u1", (128,))]
)
Q6_K_BLOCK = np.dtype(
    [("ql", "u1", (128,)), ("qh", "u1", (64,)), ("scales", "i1", (16,)), ("d", "<f2")]
)


def dequantize_q4_k(blocks):
    """GGML's dequantize_row_q4_K in fp32: [blocks, 256]."""
    s = blocks["scales"].astype(np.uint8)
    sc, mn = np.empty((len(s), 8), np.uint8), np.empty((len(s), 8), np.uint8)
    sc[:, :4], mn[:, :4] = s[:, 0:4] & 63, s[:, 4:8] & 63
    sc[:, 4:] = (s[:, 8:12] & 0xF) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    d = blocks["d"].astype(np.float32)[:, None] * sc.astype(np.float32)
    m = blocks["dmin"].astype(np.float32)[:, None] * mn.astype(np.float32)
    q = blocks["qs"].reshape(len(s), 4, 32)
    codes = np.stack([q & 0xF, q >> 4], axis=2).reshape(len(s), 8, 32)
    return (d[:, :, None] * codes.astype(np.float32) - m[:, :, None]).reshape(-1, 256)


def dequantize_q6_k(blocks):
    """GGML's dequantize_row_q6_K in fp32: [blocks, 256]."""
    n = len(blocks)
    ql = blocks["ql"].reshape(n, 2, 64)
    qh = blocks["qh"].reshape(n, 2, 32)
    sc = blocks["scales"].reshape(n, 2, 8).astype(np.float32)
    low = [
        ql[:, :, :32] & 0xF,
        ql[:, :, 32:] & 0xF,
        ql[:, :, :32] >> 4,
        ql[:, :, 32:] >> 4,
    ]
    q = np.stack(
        [
            (low[k] | (((qh >> (2 * k)) & 3) << 4)).astype(np.int16) - 32
            for k in range(4)
        ],
        axis=2,
    )  # [n, half, quarter, 32]
    scale = sc[
        :, :, np.arange(32) // 16 + 2 * np.arange(4)[:, None]
    ]  # [n, half, 4, 32]
    d = blocks["d"].astype(np.float32)[:, None, None, None]
    return (d * scale * q.astype(np.float32)).reshape(-1, 256)


def read_gguf_tensors(path: Path, names) -> dict:
    """The fp32 values of the named tensors of a muse-glimmer projector, F32,
    F16, BF16, Q8_0, Q4_K or Q6_K (dequantized in fp32 as GGML does), each
    row-major in the reversed GGUF shape."""
    header = gguf.Metadata(path, tensors=True)
    if header.values.get("general.architecture") != "clip" or (
        header.values.get("clip.projector_type") != "muse-glimmer"
    ):
        raise ValueError(f"{path} is not a clip muse-glimmer projector")
    alignment = header.values.get("general.alignment", 32)
    data = (len(header.raw) + alignment - 1) // alignment * alignment
    found = {}
    for name in names:
        if name not in header.tensors:
            continue
        dims, kind = header.extents[name], header.tensors[name]
        count = int(np.prod(dims))
        if kind in (Q4_K, Q6_K):
            block, dequantize = (
                (Q4_K_BLOCK, dequantize_q4_k)
                if kind == Q4_K
                else (Q6_K_BLOCK, dequantize_q6_k)
            )
            blocks = np.fromfile(
                path,
                dtype=block,
                count=count // 256,
                offset=data + header.offsets[name],
            )
            found[name] = dequantize(blocks).reshape(dims[::-1])
            continue
        if kind == Q8_0:
            blocks = np.fromfile(
                path,
                dtype=Q8_BLOCK,
                count=count // 32,
                offset=data + header.offsets[name],
            )
            values = blocks["scale"].astype(np.float32)[:, None] * blocks[
                "values"
            ].astype(np.float32)
            found[name] = values.reshape(dims[::-1])
            continue
        if kind not in GGUF_TYPES:
            raise ValueError(f"unsupported vision tensor type {kind}: {name}")
        label, dtype = GGUF_TYPES[kind]
        raw = np.fromfile(
            path, dtype=dtype, count=count, offset=data + header.offsets[name]
        )
        values = bf16_to_f32(raw) if label == "BF16" else raw.astype(np.float32)
        found[name] = values.reshape(dims[::-1])
    missing = sorted(set(names) - set(found))
    if missing:
        raise ValueError(f"{path} lacks vision tensors: {', '.join(missing[:3])}")
    return found


def halves_from_interleaved(values: np.ndarray, heads: int) -> np.ndarray:
    """Rows of llama.cpp's interleaved RoPE order back in halves: row
    (head, 2 j + p) of the GGUF is row (head, p * half + j) of the checkpoint
    (the inverse of the converter's _unpermute_for_rope)."""
    rows = values.shape[0]
    half = rows // heads // 2
    shaped = values.reshape(heads, half, 2, *values.shape[1:])
    return np.swapaxes(shaped, 1, 2).reshape(values.shape)


def load_model(root: Path) -> tuple[VisionLayout, dict]:
    """The model's vision layout and its fp32 weights by reference name:
    from ``vision/mmproj.gguf`` when the installation links one, else the
    ``vision/`` safetensors shards, else root's own shards (a checkpoint)."""
    config = json.loads((root / "config.json").read_text())
    text = config.get("text_config", config)
    layout = VisionLayout(out_hidden=text["hidden_size"])
    mmproj = root / "vision" / "mmproj.gguf"
    if mmproj.exists():
        names = dict(gguf_names(layout))
        values = read_gguf_tensors(mmproj, list(names.values()))
        weights = {reference: values[name] for reference, name in names.items()}
        summed = weights["patch_embed.weight"].reshape(layout.hidden, -1)
        # The two frames' weights are summed into one; the repeated frame
        # reads it once.
        weights["patch_embed.weight"] = np.concatenate(
            [summed, np.zeros_like(summed)], axis=1
        )
        for block in range(layout.depth):
            for projection in ("q", "k"):
                for kind in ("weight", "bias"):
                    name = f"blocks.{block}.{projection}.{kind}"
                    weights[name] = halves_from_interleaved(weights[name], layout.heads)
    else:
        shards = root / "vision" if (root / "vision").is_dir() else root
        quantization = config.get("quantization") or {}
        names = dict(tensor_names(layout))
        values = read_checkpoint(shards, list(names.values()), quantization.get("bits"))
        weights = {reference: values[name] for reference, name in names.items()}
    if weights["patch_embed.weight"].shape != (layout.hidden, layout.patch_dim):
        raise ValueError(
            f"unexpected patch embedding shape {weights['patch_embed.weight'].shape}"
        )
    return layout, weights


def patchify(pixels: np.ndarray) -> tuple[np.ndarray, int, int]:
    """pixels: (H, W, 3) uint8 with sides divisible by 28 -> raster-order
    patch rows (tokens, 1176) ordered [frame, channel, patch-row, patch-col]."""
    height, width, channels = pixels.shape
    if channels != 3 or height % (PATCH * MERGE) or width % (PATCH * MERGE):
        raise ValueError("image must be RGB with sides divisible by 28")
    grid_h, grid_w = height // PATCH, width // PATCH
    normalized = (pixels.astype(np.float32) / 255.0 - 0.5) / 0.5
    patches = normalized.transpose(2, 0, 1).reshape(3, grid_h, PATCH, grid_w, PATCH)
    patches = patches.transpose(1, 3, 0, 2, 4)[:, :, None]  # (gh, gw, 1, C, p, p)
    patches = np.repeat(patches, FRAMES, axis=2)
    return patches.reshape(grid_h * grid_w, -1), grid_h, grid_w


def interpolated_positions(table: np.ndarray, grid_h: int, grid_w: int, side: int):
    """The position table resampled to the grid, raster order: bilinear at
    half-pixel centers, a tap outside the table weighing nothing."""

    def taps(size):
        source = (np.arange(size, dtype=np.float32) + 0.5) * np.float32(
            side / size
        ) - 0.5
        lower = np.floor(source).astype(np.int64)
        fraction = source - lower
        tap = np.stack([lower, lower + 1], axis=1)
        weight = np.stack([1 - fraction, fraction], axis=1)
        weight = np.where((tap >= 0) & (tap < side), weight, 0).astype(np.float32)
        return np.clip(tap, 0, side - 1), weight

    h_taps, h_weights = taps(grid_h)
    w_taps, w_weights = taps(grid_w)
    indices = (h_taps[:, None, :, None] * side + w_taps[None, :, None, :]).reshape(
        -1, 4
    )
    weights = (h_weights[:, None, :, None] * w_weights[None, :, None, :]).reshape(-1, 4)
    return (table[indices] * weights[:, :, None]).sum(axis=1)


def rope_tables(grid_h: int, grid_w: int, head_dim: int):
    rows, cols = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
    rows = rows.reshape(-1).astype(np.float32) + 1
    cols = cols.reshape(-1).astype(np.float32) + 1
    spatial = head_dim // 2
    frequencies = 1.0 / (
        ROPE_THETA ** (np.arange(0, spatial, 2, dtype=np.float32) / spatial)
    )
    along_w = cols[:, None] * frequencies[None, :]
    along_h = rows[:, None] * frequencies[None, :]
    angles = np.concatenate([along_w, along_h, along_w, along_h], axis=1).astype(
        np.float32
    )
    return np.cos(angles), np.sin(angles)


def windows(grid_h: int, grid_w: int, side: int) -> np.ndarray:
    """The window of each raster-order patch: its row and column of
    side x side windows over the grid, numbered row-major."""
    rows, cols = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
    across = (grid_w + side - 1) // side
    return ((rows // side) * across + cols // side).reshape(-1)


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def layer_norm(x, weight, bias):
    mean = x.mean(axis=-1, keepdims=True)
    variance = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + NORM_EPS) * weight + bias


def rms_norm(x, epsilon):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + epsilon)


def linear(x, weight, bias=None):
    y = x @ weight.T
    return y if bias is None else y + bias


def erf(x):
    """Abramowitz & Stegun 7.1.26 in float64, |error| < 1.5e-7."""
    x = x.astype(np.float64)
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    polynomial = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    return (sign * (1.0 - polynomial * np.exp(-x * x))).astype(np.float32)


def gelu_erf(x):
    return 0.5 * x * (1.0 + erf(x * 0.7071067811865476))


def attention(queries, keys, values, scale, groups):
    """Softmax attention of each row over the rows of its group."""
    context = np.empty_like(queries)
    for group in np.unique(groups):
        rows = np.nonzero(groups == group)[0]
        scores = np.einsum("qhd,khd->hqk", queries[rows], keys[rows]) * scale
        scores -= scores.max(axis=-1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        context[rows] = np.einsum("hqk,khd->qhd", probabilities, values[rows])
    return context


def encode(layout: VisionLayout, weights: dict, pixels: np.ndarray) -> np.ndarray:
    """Returns (tokens / 4, out_hidden) fp32 language-space embeddings, merged
    tokens in raster order of the merged grid."""
    patches, grid_h, grid_w = patchify(pixels)
    tokens = grid_h * grid_w
    head_dim = layout.hidden // layout.heads
    x = linear(patches, weights["patch_embed.weight"])
    x = x + interpolated_positions(
        weights["pos_embed"], grid_h, grid_w, layout.position_grid_side
    )
    x = layer_norm(x, weights["ln_pre.weight"], weights["ln_pre.bias"])
    cos, sin = rope_tables(grid_h, grid_w, head_dim)
    window = windows(grid_h, grid_w, layout.window_side)
    whole = np.zeros(tokens, dtype=np.int64)
    scale = head_dim**-0.5
    for block in range(layout.depth):
        p = f"blocks.{block}."
        normalized = layer_norm(
            x, weights[p + "norm1.weight"], weights[p + "norm1.bias"]
        )
        q, k, v = (
            linear(
                normalized, weights[p + f"{name}.weight"], weights[p + f"{name}.bias"]
            ).reshape(tokens, layout.heads, head_dim)
            for name in ("q", "k", "v")
        )
        q = q * cos[:, None, :] + rotate_half(q) * sin[:, None, :]
        k = k * cos[:, None, :] + rotate_half(k) * sin[:, None, :]
        groups = whole if layout.full_attention(block) else window
        context = attention(q, k, v, scale, groups).reshape(tokens, layout.hidden)
        x = x + linear(context, weights[p + "proj.weight"], weights[p + "proj.bias"])
        normalized = layer_norm(
            x, weights[p + "norm2.weight"], weights[p + "norm2.bias"]
        )
        hidden = gelu_erf(
            linear(normalized, weights[p + "fc1.weight"], weights[p + "fc1.bias"])
        )
        x = x + linear(hidden, weights[p + "fc2.weight"], weights[p + "fc2.bias"])
    x = layer_norm(x, weights["ln_post.weight"], weights["ln_post.bias"])
    # The pixel shuffle: (merged rows, 2, merged columns, 2, hidden) to
    # (merged rows, merged columns, hidden, 2, 2).
    merged = x.reshape(grid_h // MERGE, MERGE, grid_w // MERGE, MERGE, layout.hidden)
    merged = merged.transpose(0, 2, 4, 1, 3).reshape(-1, layout.merged_hidden)
    merged = gelu_erf(linear(merged, weights["adapter.fc1.weight"]))
    merged = gelu_erf(linear(merged, weights["adapter.fc2.weight"]))
    return rms_norm(linear(merged, weights["projection.weight"]), OUTPUT_NORM_EPS)


def fixture_image(height: int = 504, width: int = 560) -> np.ndarray:
    """A deterministic image with structure along both axes and all channels."""
    rows = np.arange(height, dtype=np.float32)[:, None]
    cols = np.arange(width, dtype=np.float32)[None, :]
    red = 127.5 + 120.0 * np.sin(rows / 9.0) * np.cos(cols / 13.0)
    green = 255.0 * ((rows // 14 + cols // 14) % 2)
    blue = np.broadcast_to(255.0 * cols / (width - 1), (height, width))
    return np.clip(np.stack([red, green, blue], axis=-1), 0, 255).astype(np.uint8)


def write_fixture(root: Path, out: Path, height: int, width: int) -> None:
    layout, weights = load_model(root)
    pixels = fixture_image(height, width)
    expected = encode(layout, weights, pixels).astype(np.float32)
    out.mkdir(parents=True, exist_ok=True)
    (out / "grid.txt").write_text(f"{height // PATCH} {width // PATCH}\n")
    (out / "pixels.bin").write_bytes(pixels.tobytes())
    (out / "expected_fp32.bin").write_bytes(expected.tobytes())
    print(
        f"wrote parity fixture for grid {height // PATCH}x{width // PATCH}: {expected.shape} embeddings"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--height", type=int, default=504)
    parser.add_argument("--width", type=int, default=560)
    args = parser.parse_args()
    write_fixture(args.model, args.output, args.height, args.width)
