#!/usr/bin/env python3
"""fp32 reference for the vision tower of an installed model: Qwen3.5's,
Inkling 2's, Muse Glimmer 1.5's, Mistral 5's or Hy4-flash's.

This is the executable specification the native Metal encoder is graded
against. It reads the vision weights of an installed model from the source the
engine loads (``config.json`` gives the language width): the
``vision_tower.*`` tensors of an MLX checkpoint's ``vision/`` shards
(``model.vision_tower.*`` in Qwen4-35B-A3B's MLX conversions), a
checkpoint's ``model.visual.*`` in the same place, or the ``v.*`` and
``mm.*`` tensors of a GGUF projector, ``vision/mmproj.gguf``, bound as
``VisionLoader`` binds them. It encodes resized uint8 RGB pixels into
language-space embeddings entirely in numpy fp32: patchify and normalize,
patch embedding plus the bilinear (align-corners) resample of the learned
48x48 position table, 27 pre-norm blocks with 2D rotary attention, and the
2x2 spatial merger. Token order is spatial-merge-block-major throughout.

Inkling 2's tower (a clip inkling2v projector, whose matrices may be Q8_0)
encodes padded uint8 RGB pixels of 20-pixel patches: patch embedding plus the
bilinear (half-pixel) resample of its learned 32x32 position table, a class
token in front, a LayerNorm, 23 pre-norm blocks with LayerScale and 2D rotary
attention over interleaved pairs, and the 2x2 merge into its two-layer
projector (encode_inkling).

Muse Glimmer 1.5's tower (a clip muse-glimmer-1.5 projector, or a floating
point or Meta INT4 checkpoint) encodes uint8 RGB
pixels of 14-pixel patches, the frame in both of a patch's temporal slots:
patch embedding plus the bilinear (half-pixel, zero past the edges) resample
of its learned 32x32 position table, a LayerNorm, 50 pre-norm blocks with
axial 2D rotary attention, in windows of the table's side but in every
fourth block and the last, a LayerNorm, the channel-major 2x2 merge and its
projector of three matrices (encode_muse_glimmer). It is written from the
reference implementation in its own terms: raster order, the checkpoint's
half-split rotation (the mmproj's q and k rows moved back from their
adjacent pairs) and each window a group of raster rows.

Mistral 5's tower (a clip pixtral projector or an MLX checkpoint) encodes
uint8 RGB pixels of 14-pixel patches in CLIP's normalization: an RMS norm of
the patch embedding, 30 pre-norm blocks of RMS norms, 2D rotary attention
over the whole image and a gated SiLU, an RMS norm, the channel-major 2x2
merge and its projector (encode_pixtral).

Hy4-flash's tower (a clip hy_v4_flash projector) encodes resized uint8 RGB
pixels of 16-pixel patches: patch embedding plus its learned position table
resampled bilinearly onto the patch grid, 27 pre-norm blocks of LayerNorm,
full attention without RoPE and tanh GELU, then an RMS norm, the 2x2 and 1x1
convs of its merger, and its newline embedding after each row of merged
tokens (encode_hy4).
    python dev/tools/vision_reference.py MODEL_ROOT OUT_DIR

writes a small deterministic parity fixture (pixels, grid, fp32 embeddings)
consumed by ``dev/tests/engine/vision_encoder_test.mm``. The fixtures in
``dev/tests/fixtures/vision-parity/`` are the default image, 96x128 for a
Qwen or Hy4 tower, 120x160 for Inkling's, 168x112 for Mistral 5's and 476x28 for
Muse Glimmer's (34x2 patches: a whole window and a cut one, past the table's
side in its height), but the 35B's, which is ``--height 192 --width 192``. A Muse
Glimmer video group's (``--video --height 504 --width 112``) is the family's directory named with
``-video`` (muse-glimmer-1.5-30b-video), the one other fixture of a family
test-real runs. The BF16 tower has its own pair with a ``-bf16`` suffix
before ``-video``. For a Muse Glimmer or Mistral 5 fixture it also prints the errors
of the tower's own bf16 run against the fp32 one (bf16_run), which these
towers' rows amplify; the fixture's bars are the
engine's own errors on it (engine_errors.txt, as vision_encoder_test
measures them), which a fixture written over another loses: they are
measured again on the new one.
"""

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from install import gguf  # noqa: E402

PATCH = 16
MERGE = 2
NORM_EPS = 1e-6
ROPE_THETA = 10000.0
# Inkling 2's tower: 20-pixel patches, LayerNorms of epsilon 1e-5, and the
# pixel value its preprocessing pads with, -1 on the 0-255 scale.
INKLING_PATCH = 20
INKLING_NORM_EPS = 1e-5
INKLING_PAD = -1.0
# The epsilon is its LayerNorms' and the text model's weightless RMS norm's of every
# input row.
MUSE_PROJECTOR = "muse-glimmer-1.5"
MUSE_TEMPORAL = 2
# The side of the average pool of a video group's patch grid after ln_post:
# sqrt of the release's video_compression_ratio, 4.
MUSE_VIDEO_POOL = 2
MUSE_NORM_EPS = 1e-5
MUSE_TEXT_NORM_EPS = 1e-5
# CLIP's normalization of pixels in [0, 1], by channel.
PIXTRAL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_STD = (0.26862954, 0.26130258, 0.27577711)
PIXTRAL_NORM_EPS = 1e-5
# Hy4-flash's tower: its position table's side over which (side + 0.1) / 128
# scales the patch grid.
HY4_POSITION_SIDE = 128


@dataclass(frozen=True)
class VisionLayout:
    """The tower's geometry, mirroring ``ops::VisionLayout``."""

    depth: int = 27
    hidden: int = 1152
    patch_dim: int = 1536
    intermediate: int = 4304
    merged_hidden: int = 4608
    out_hidden: int = 5120
    heads: int = 16
    position_grid_side: int = 48


def tensor_names(layout: VisionLayout, namespace: str = "vision_tower."):
    """(reference name, checkpoint tensor name) of every weight the tower
    reads: MLX's ``vision_tower.*`` or the original ``model.visual.*``."""

    def pair(reference, mlx):
        yield reference + ".weight", namespace + mlx + ".weight"
        yield reference + ".bias", namespace + mlx + ".bias"

    yield from pair("patch_embed", "patch_embed.proj")
    yield "pos_embed", namespace + "pos_embed.weight"
    for block in range(layout.depth):
        prefix = f"blocks.{block}."
        yield from pair(prefix + "norm1", prefix + "norm1")
        yield from pair(prefix + "qkv", prefix + "attn.qkv")
        yield from pair(prefix + "proj", prefix + "attn.proj")
        yield from pair(prefix + "norm2", prefix + "norm2")
        yield from pair(prefix + "fc1", prefix + "mlp.linear_fc1")
        yield from pair(prefix + "fc2", prefix + "mlp.linear_fc2")
    yield from pair("merger.norm", "merger.norm")
    yield from pair("merger.fc1", "merger.linear_fc1")
    yield from pair("merger.fc2", "merger.linear_fc2")


def gguf_names(layout: VisionLayout):
    """(reference name, mmproj tensor name) of every weight the tower reads,
    as VisionLoader binds a clip qwen3vl_merger projector. The patch embedding
    is one [hidden, channel, patch-row, patch-col] weight per temporal frame,
    ``v.patch_embd.weight`` and ``v.patch_embd.weight.1``."""

    def pair(reference, gguf):
        yield reference + ".weight", gguf + ".weight"
        yield reference + ".bias", gguf + ".bias"

    yield "patch_embed.weight", "v.patch_embd.weight"
    yield "patch_embed.weight.1", "v.patch_embd.weight.1"
    yield "patch_embed.bias", "v.patch_embd.bias"
    yield "pos_embed", "v.position_embd.weight"
    for block in range(layout.depth):
        prefix, gguf = f"blocks.{block}.", f"v.blk.{block}."
        yield from pair(prefix + "norm1", gguf + "ln1")
        yield from pair(prefix + "qkv", gguf + "attn_qkv")
        yield from pair(prefix + "proj", gguf + "attn_out")
        yield from pair(prefix + "norm2", gguf + "ln2")
        yield from pair(prefix + "fc1", gguf + "ffn_up")
        yield from pair(prefix + "fc2", gguf + "ffn_down")
    yield from pair("merger.norm", "v.post_ln")
    yield from pair("merger.fc1", "mm.0")
    yield from pair("merger.fc2", "mm.2")


def bf16_to_f32(words: np.ndarray) -> np.ndarray:
    return (words.astype(np.uint32) << 16).view(np.float32)


def safetensors_names(directory: Path) -> set:
    """The tensor names of directory's safetensors shards."""
    names = set()
    for shard in sorted(directory.glob("*.safetensors")):
        with shard.open("rb") as file:
            length = struct.unpack("<Q", file.read(8))[0]
            names.update(json.loads(file.read(length)))
    names.discard("__metadata__")
    return names


# ggml type -> (name, element dtype, bytes of a block of 32 values for a
# quantized type); the ones a projector's tensors may be. Q8_0 is blocks of an
# F16 scale and 32 int8 values, Q4_1 (Muse Glimmer's) blocks of an F16 scale d,
# an F16 offset m and 32 4-bit codes q, each value d q + m.
GGUF_TYPES = {
    0: ("F32", np.float32, 0),
    1: ("F16", np.float16, 0),
    3: ("Q4_1", np.uint8, 20),
    8: ("Q8_0", np.uint8, 34),
    30: ("BF16", np.uint16, 0),
}


def dequantize_q8_0(raw: np.ndarray) -> np.ndarray:
    blocks = raw.reshape(-1, 34)
    scales = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    values = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
    return (scales * values).reshape(-1)


def dequantize_q4_1(raw: np.ndarray) -> np.ndarray:
    """A block's 16 code bytes hold values 0-15 in their low nibbles and
    16-31 in their high ones."""
    blocks = raw.reshape(-1, 20)
    scales = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    offsets = blocks[:, 2:4].copy().view(np.float16).astype(np.float32)
    codes = blocks[:, 4:]
    values = np.concatenate([codes & 0x0F, codes >> 4], axis=1).astype(np.float32)
    return (scales * values + offsets).reshape(-1)


def read_gguf_tensors(path: Path, names, projector: str = "qwen3vl_merger") -> dict:
    """The fp32 values of the named tensors of a GGUF file, F32, F16, BF16,
    Q8_0 or Q4_1. GGUF lists a tensor's dimensions innermost first; each value
    is returned row-major, in the reversed shape."""
    header = gguf.Metadata(path, tensors=True)
    # Qwen's projectors state their type as clip.projector_type, Inkling's
    # as clip.vision.projector_type.
    if header.values.get("general.architecture") != "clip" or projector not in (
        header.values.get("clip.projector_type"),
        header.values.get("clip.vision.projector_type"),
    ):
        raise ValueError(f"{path} is not a clip {projector} projector")
    # The data section starts at the first multiple of the alignment past
    # the header.
    alignment = header.values.get("general.alignment", 32)
    data = (len(header.raw) + alignment - 1) // alignment * alignment
    found = {}
    for name in names:
        if name not in header.tensors:
            continue
        dims, kind = header.extents[name], header.tensors[name]
        if kind not in GGUF_TYPES:
            raise ValueError(f"unsupported vision tensor type {kind}: {name}")
        label, dtype, block = GGUF_TYPES[kind]
        count = int(np.prod(dims))
        offset = data + header.offsets[name]
        if block:
            raw = np.fromfile(
                path, dtype=dtype, count=count // 32 * block, offset=offset
            )
            values = (dequantize_q8_0 if label == "Q8_0" else dequantize_q4_1)(raw)
        else:
            raw = np.fromfile(path, dtype=dtype, count=count, offset=offset)
            values = bf16_to_f32(raw) if label == "BF16" else raw.astype(np.float32)
        found[name] = values.reshape(dims[::-1])
    missing = sorted(set(names) - set(found))
    if missing:
        raise ValueError(f"{path} lacks vision tensors: {', '.join(missing[:3])}")
    return found


def read_tensors(directory: Path, names, *, codes=False) -> dict:
    """The fp32 values of the named tensors among directory's safetensors
    shards, BF16, F16 or F32. With codes, retain packed Muse bytes too."""
    found = {}
    for shard in sorted(directory.glob("*.safetensors")):
        with shard.open("rb") as file:
            length = struct.unpack("<Q", file.read(8))[0]
            header = json.loads(file.read(length))
        data = np.memmap(shard, dtype=np.uint8, mode="r", offset=8 + length)
        for name in names:
            if name in found or name not in header:
                continue
            record = header[name]
            begin, end = record["data_offsets"]
            raw = np.asarray(data[begin:end])
            if codes and record["dtype"] in ("I8", "U8"):
                values = raw.view(np.int8 if record["dtype"] == "I8" else np.uint8)
            elif record["dtype"] == "BF16":
                values = bf16_to_f32(raw.view(np.uint16))
            elif record["dtype"] == "F16":
                values = raw.view(np.float16).astype(np.float32)
            elif record["dtype"] == "F32":
                values = raw.view(np.float32).copy()
            else:
                raise ValueError(
                    f"unsupported vision tensor dtype {record['dtype']}: {name}"
                )
            found[name] = values.reshape(record["shape"])
    missing = sorted(set(names) - set(found))
    if missing:
        raise ValueError(f"{directory} lacks vision tensors: {', '.join(missing[:3])}")
    return found


def fixture_family(root: Path) -> str:
    """The pinned reference of the vision weights; empty without a tower, or for one
    MLX or a Qwen projector quantized, which have none."""
    model = json.loads((root / "model.json").read_text())
    if model["vision_format"] == "none":
        return ""
    vision = root / "vision"
    names = safetensors_names(vision)
    if any(
        name.removeprefix("model.").startswith("vis") and name.endswith(".scales")
        for name in names
    ):
        return ""
    family = model["family"].lower()
    types = {}
    if model["vision_format"] == "gguf":
        types = gguf.Metadata(vision / "mmproj.gguf", tensors=True).tensors
    if family.startswith("qwen"):
        quantized = any(GGUF_TYPES[kind][2] for kind in types.values())
        return "" if quantized else family
    if family != "muse-glimmer-1.5-30b":
        return family
    if model["vision_format"] == "safetensors":
        packed = any(
            name.removeprefix("model.")
            == "vision_tower.layers.0.attn.q_proj.weight_packed"
            for name in names
        )
    else:
        _, _, block = GGUF_TYPES[types["v.blk.0.attn_q.weight"]]
        packed = bool(block)
    return family if packed else family + "-bf16"


def load_model(root: Path) -> tuple[VisionLayout, dict]:
    """The installed model's vision layout and its fp32 weights by reference
    name, from ``vision/mmproj.gguf`` when the installation links one, else
    the ``vision/`` safetensors shards; Inkling's or Muse Glimmer's tower
    (inkling_weights, muse_glimmer_weights or muse_checkpoint) or Mistral 5's
    (PixtralWeights) when its config names one, the latter two with their geometry
    (MuseGlimmerTower, PixtralTower) in the layout's place.
    Patchify orders a patch [channel,
    frame, patch-row, patch-col]: MLX stores the patch embedding [frame,
    patch-row, patch-col, channel], the original layout [channel, frame,
    patch-row, patch-col], and a GGUF projector one [channel, patch-row,
    patch-col] weight per frame."""
    config = json.loads((root / "config.json").read_text())
    if config.get("vision_config", {}).get("model_type") == "inkling2_vision":
        return INKLING_LAYOUT, inkling_weights(root / "vision" / "mmproj.gguf")
    if config.get("vision_config", {}).get("model_type") == "pixtral":
        vision = config["vision_config"]
        tower = PixtralTower(
            depth=vision["num_hidden_layers"],
            heads=vision["num_attention_heads"],
            patch=vision["patch_size"],
            merge=config["spatial_merge_size"],
        )
        return tower, PixtralWeights(root / "vision", tower.heads)
    if config.get("model_type") == "hy_v4_flash":
        return HY4_LAYOUT, hy4_weights(root / "vision" / "mmproj.gguf")
    if config.get("vision_config", {}).get("model_type") == "muse_glimmer_vision":
        projector = root / "vision" / "mmproj.gguf"
        if projector.exists():
            return muse_glimmer_weights(projector)
        return muse_checkpoint(root / "vision", config["vision_config"])
    layout = VisionLayout(out_hidden=config["text_config"]["hidden_size"])
    mmproj = root / "vision" / "mmproj.gguf"
    if mmproj.exists():
        names = dict(gguf_names(layout))
        values = read_gguf_tensors(mmproj, list(names.values()))
        weights = {reference: values[name] for reference, name in names.items()}
        patch = np.stack(
            [weights.pop("patch_embed.weight"), weights.pop("patch_embed.weight.1")],
            axis=2,
        )
    else:
        shards = root / "vision"
        present = safetensors_names(shards)
        visual_names = "model.visual.patch_embed.proj.weight" in present
        namespace = "model.visual." if visual_names else "vision_tower."
        if "model.vision_tower.patch_embed.proj.weight" in present:
            namespace = "model.vision_tower."
        names = dict(tensor_names(layout, namespace))
        values = read_tensors(shards, list(names.values()))
        weights = {reference: values[name] for reference, name in names.items()}
        patch = weights["patch_embed.weight"]
        if patch.ndim == 2:
            # mlx-community's Qwen4-35B-A3B conversions store the Conv3d
            # weight flattened, in the image's order (VisionLoader).
            patch = patch.reshape(layout.hidden, 3, 2, PATCH, PATCH)
        elif not visual_names:
            patch = patch.transpose(0, 4, 1, 2, 3)
    if patch.shape != (layout.hidden, 3, 2, PATCH, PATCH):
        raise ValueError(f"unexpected patch embedding shape {patch.shape}")
    weights["patch_embed.weight"] = np.ascontiguousarray(patch).reshape(
        layout.hidden, layout.patch_dim
    )
    return layout, weights


def block_major_positions(grid_h: int, grid_w: int):
    """(row, col) per patch token in spatial-merge-block-major order."""
    rows, cols = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
    shape = (grid_h // MERGE, MERGE, grid_w // MERGE, MERGE)
    rows = rows.reshape(shape).transpose(0, 2, 1, 3).reshape(-1)
    cols = cols.reshape(shape).transpose(0, 2, 1, 3).reshape(-1)
    return rows, cols


def patchify(pixels: np.ndarray) -> tuple[np.ndarray, int, int]:
    """pixels: (H, W, 3) uint8 with sides divisible by 32 -> (tokens, 1536)."""
    height, width, channels = pixels.shape
    if channels != 3 or height % (PATCH * MERGE) or width % (PATCH * MERGE):
        raise ValueError("image must be RGB with sides divisible by 32")
    grid_h, grid_w = height // PATCH, width // PATCH
    normalized = pixels.astype(np.float32) / 127.5 - 1.0
    normalized = normalized.transpose(2, 0, 1)  # (C, H, W)
    patches = normalized.reshape(
        3, grid_h // MERGE, MERGE, PATCH, grid_w // MERGE, MERGE, PATCH
    )
    # (block_row, block_col, in_row, in_col, channel, patch_row, patch_col)
    patches = patches.transpose(1, 4, 2, 5, 0, 3, 6)
    patches = patches.reshape(grid_h * grid_w, 3, 1, PATCH, PATCH)
    patches = np.broadcast_to(patches, (grid_h * grid_w, 3, 2, PATCH, PATCH))
    return np.ascontiguousarray(patches).reshape(grid_h * grid_w, -1), grid_h, grid_w


def interpolated_positions(table: np.ndarray, grid_h: int, grid_w: int, side: int):
    rows, cols = block_major_positions(grid_h, grid_w)

    def taps(index, size):
        src = index * (side - 1) / max(size - 1, 1)
        lower = np.floor(src)
        offsets = np.arange(2)
        tap = np.clip(lower[:, None] + offsets, 0, side - 1).astype(np.int64)
        weight = np.clip(1.0 - np.abs(src[:, None] - lower[:, None] - offsets), 0, None)
        return tap, weight

    h_taps, h_weights = taps(rows, grid_h)
    w_taps, w_weights = taps(cols, grid_w)
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)
    return (table[indices] * weights[:, :, None].astype(np.float32)).sum(axis=1)


def rope_tables(grid_h: int, grid_w: int, head_dim: int):
    rows, cols = block_major_positions(grid_h, grid_w)
    frequencies = 1.0 / (
        ROPE_THETA
        ** (np.arange(0, head_dim // 2, 2, dtype=np.float32) / (head_dim // 2))
    )
    half = np.concatenate(
        [rows[:, None] * frequencies[None, :], cols[:, None] * frequencies[None, :]],
        axis=1,
    ).astype(np.float32)
    angles = np.concatenate([half, half], axis=1)
    return np.cos(angles), np.sin(angles)


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def layer_norm(x, weight, bias, epsilon=NORM_EPS):
    mean = x.mean(axis=-1, keepdims=True)
    variance = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + epsilon) * weight + bias


def linear(x, weight, bias):
    return x @ weight.T + bias


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))


def silu(x):
    return x / (1.0 + np.exp(np.minimum(-x, 80.0)))


def gelu_erf(x):
    from math import erf

    return 0.5 * x * (1.0 + np.vectorize(erf)(x * 0.7071067811865476))


def encode(layout: VisionLayout, weights: dict, pixels: np.ndarray) -> np.ndarray:
    """Returns (tokens / 4, out_hidden) fp32 language-space embeddings."""
    patches, grid_h, grid_w = patchify(pixels)
    tokens = grid_h * grid_w
    head_dim = layout.hidden // layout.heads
    x = linear(patches, weights["patch_embed.weight"], weights["patch_embed.bias"])
    x = x + interpolated_positions(
        weights["pos_embed"], grid_h, grid_w, layout.position_grid_side
    )
    cos, sin = rope_tables(grid_h, grid_w, head_dim)
    scale = head_dim**-0.5
    for block in range(layout.depth):
        p = f"blocks.{block}."
        normalized = layer_norm(
            x, weights[p + "norm1.weight"], weights[p + "norm1.bias"]
        )
        qkv = linear(normalized, weights[p + "qkv.weight"], weights[p + "qkv.bias"])
        qkv = qkv.reshape(tokens, 3, layout.heads, head_dim)
        queries = qkv[:, 0] * cos[:, None, :] + rotate_half(qkv[:, 0]) * sin[:, None, :]
        keys = qkv[:, 1] * cos[:, None, :] + rotate_half(qkv[:, 1]) * sin[:, None, :]
        values = qkv[:, 2]
        scores = np.einsum("qhd,khd->hqk", queries, keys) * scale
        scores -= scores.max(axis=-1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        context = np.einsum("hqk,khd->qhd", probabilities, values)
        context = context.reshape(tokens, layout.hidden)
        x = x + linear(context, weights[p + "proj.weight"], weights[p + "proj.bias"])
        normalized = layer_norm(
            x, weights[p + "norm2.weight"], weights[p + "norm2.bias"]
        )
        hidden = gelu_tanh(
            linear(normalized, weights[p + "fc1.weight"], weights[p + "fc1.bias"])
        )
        x = x + linear(hidden, weights[p + "fc2.weight"], weights[p + "fc2.bias"])
    merged = layer_norm(x, weights["merger.norm.weight"], weights["merger.norm.bias"])
    merged = merged.reshape(tokens // (MERGE * MERGE), layout.merged_hidden)
    merged = linear(merged, weights["merger.fc1.weight"], weights["merger.fc1.bias"])
    merged = gelu_erf(merged)
    return linear(merged, weights["merger.fc2.weight"], weights["merger.fc2.bias"])


# Inkling 2's tower, as ops::kInklingVisionLayout states it.
INKLING_LAYOUT = VisionLayout(
    depth=23,
    hidden=1024,
    patch_dim=3 * INKLING_PATCH * INKLING_PATCH,
    intermediate=4096,
    merged_hidden=4096,
    out_hidden=2304,
    heads=16,
    position_grid_side=32,
)


def inkling_weights(mmproj: Path) -> dict:
    """The fp32 weights of a clip inkling2v projector by its tensor names.
    The patch embedding is [hidden, channel, patch-row, patch-col], which
    patchify_inkling orders a patch's values by."""
    layout = INKLING_LAYOUT
    names = [
        "v.patch_embd.weight",
        "v.position_embd.weight",
        "v.class_embd",
        "v.class_position_embd.weight",
        "v.pre_ln.weight",
        "v.pre_ln.bias",
        "mm.1.weight",
        "mm.2.weight",
    ]
    for block in range(layout.depth):
        prefix = f"v.blk.{block}."
        for name in (
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_out",
            "ffn_up",
            "ffn_down",
            "ln1",
            "ln2",
        ):
            names += [prefix + name + ".weight", prefix + name + ".bias"]
        names += [prefix + "ls1.weight", prefix + "ls2.weight"]
    weights = read_gguf_tensors(mmproj, names, "inkling2v")
    weights["v.patch_embd.weight"] = weights["v.patch_embd.weight"].reshape(
        layout.hidden, layout.patch_dim
    )
    return weights


def patchify_inkling(pixels: np.ndarray, content: tuple[int, int] | None = None):
    """pixels: (H, W, 3) uint8 with sides divisible by 40 -> (patches, 1200)
    in spatial-merge-block order, each patch's values [channel, patch-row,
    patch-col], normalized x / 127.5 - 1. Pixels past content, the image's
    (height, width) before its padding, take the pad value, as Inkling's
    preprocessing pads them."""
    height, width, channels = pixels.shape
    align = INKLING_PATCH * MERGE
    if channels != 3 or height % align or width % align:
        raise ValueError("image must be RGB with sides divisible by 40")
    values = pixels.astype(np.float32)
    if content is not None:
        values[content[0] :, :, :] = INKLING_PAD
        values[:, content[1] :, :] = INKLING_PAD
    normalized = values / 127.5 - 1.0
    grid_h, grid_w = height // INKLING_PATCH, width // INKLING_PATCH
    patches = normalized.transpose(2, 0, 1).reshape(
        3, grid_h // MERGE, MERGE, INKLING_PATCH, grid_w // MERGE, MERGE, INKLING_PATCH
    )
    # (block_row, block_col, in_row, in_col, channel, patch_row, patch_col)
    patches = patches.transpose(1, 4, 2, 5, 0, 3, 6)
    return np.ascontiguousarray(patches).reshape(grid_h * grid_w, -1), grid_h, grid_w


def inkling_positions(table: np.ndarray, grid_h: int, grid_w: int, side: int):
    """The learned side x side table resampled to the grid as F.interpolate's
    bilinear mode without aligned corners (half-pixel centres, edges
    clamped), per patch in spatial-merge-block order."""
    rows, cols = block_major_positions(grid_h, grid_w)

    def taps(index, size):
        src = (index + 0.5) * side / size - 0.5
        lower = np.floor(src)
        offsets = np.arange(2)
        tap = np.clip(lower[:, None] + offsets, 0, side - 1).astype(np.int64)
        weight = np.clip(1.0 - np.abs(src[:, None] - lower[:, None] - offsets), 0, None)
        return tap, weight

    h_taps, h_weights = taps(rows, grid_h)
    w_taps, w_weights = taps(cols, grid_w)
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)
    return (table[indices] * weights[:, :, None].astype(np.float32)).sum(axis=1)


def inkling_rope(grid_h: int, grid_w: int, head_dim: int):
    """cos and sin per token, the class token's first at (0, 0), then each
    patch's at its 1-based (row, column): the first half of a head rotates
    by the column, the second by the row, each over interleaved pairs at the
    frequencies theta^(-2i / (head_dim / 2))."""
    rows, cols = block_major_positions(grid_h, grid_w)
    rows = np.concatenate([[0], rows + 1]).astype(np.float32)
    cols = np.concatenate([[0], cols + 1]).astype(np.float32)
    quarter = head_dim // 4
    frequencies = 1.0 / (
        ROPE_THETA ** (np.arange(quarter, dtype=np.float32) * 2 / (head_dim // 2))
    )
    angles = np.concatenate(
        [cols[:, None] * frequencies[None, :], rows[:, None] * frequencies[None, :]],
        axis=1,
    ).astype(np.float32)
    angles = np.repeat(angles, 2, axis=1)
    return np.cos(angles), np.sin(angles)


def rotate_pairs(x):
    pairs = x.reshape(*x.shape[:-1], -1, 2)
    return np.stack([-pairs[..., 1], pairs[..., 0]], axis=-1).reshape(x.shape)


def encode_inkling(weights: dict, pixels: np.ndarray, content=None) -> np.ndarray:
    """Returns (patches / 4, 2304) fp32 language-space embeddings, row-major
    over the merged grid."""
    layout = INKLING_LAYOUT
    patches, grid_h, grid_w = patchify_inkling(pixels, content)
    head_dim = layout.hidden // layout.heads
    x = patches @ weights["v.patch_embd.weight"].T
    x = x + inkling_positions(
        weights["v.position_embd.weight"], grid_h, grid_w, layout.position_grid_side
    )
    cls = weights["v.class_embd"] + weights["v.class_position_embd.weight"]
    x = np.concatenate([cls[None, :], x], axis=0)
    tokens = x.shape[0]
    x = layer_norm(
        x, weights["v.pre_ln.weight"], weights["v.pre_ln.bias"], INKLING_NORM_EPS
    )
    cos, sin = inkling_rope(grid_h, grid_w, head_dim)
    scale = head_dim**-0.5
    for block in range(layout.depth):
        p = f"v.blk.{block}."

        def project(values, name):
            return (
                values @ weights[p + name + ".weight"].T + weights[p + name + ".bias"]
            )

        normalized = layer_norm(
            x, weights[p + "ln1.weight"], weights[p + "ln1.bias"], INKLING_NORM_EPS
        )
        heads = (tokens, layout.heads, head_dim)
        queries = project(normalized, "attn_q").reshape(heads)
        keys = project(normalized, "attn_k").reshape(heads)
        values = project(normalized, "attn_v").reshape(heads)
        queries = queries * cos[:, None, :] + rotate_pairs(queries) * sin[:, None, :]
        keys = keys * cos[:, None, :] + rotate_pairs(keys) * sin[:, None, :]
        scores = np.einsum("qhd,khd->hqk", queries, keys) * scale
        scores -= scores.max(axis=-1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        context = np.einsum("hqk,khd->qhd", probabilities, values).reshape(
            tokens, layout.hidden
        )
        x = x + weights[p + "ls1.weight"] * project(context, "attn_out")
        normalized = layer_norm(
            x, weights[p + "ln2.weight"], weights[p + "ln2.bias"], INKLING_NORM_EPS
        )
        hidden = gelu_erf(project(normalized, "ffn_up"))
        x = x + weights[p + "ls2.weight"] * project(hidden, "ffn_down")
    merged = x[1:].reshape(tokens // (MERGE * MERGE), layout.merged_hidden)
    merged = gelu_erf(merged @ weights["mm.1.weight"].T)
    return merged @ weights["mm.2.weight"].T


HY4_LAYOUT = VisionLayout(
    depth=27,
    hidden=1152,
    patch_dim=3 * PATCH * PATCH,
    intermediate=4304,
    merged_hidden=4608,
    out_hidden=3072,
    heads=16,
    position_grid_side=HY4_POSITION_SIDE,
)


def hy4_weights(mmproj: Path) -> dict:
    """The fp32 weights of a clip hy_v4_flash projector by its tensor names.
    The patch embedding is [hidden, channel, patch-row, patch-col], which
    encode_hy4 orders a patch's values by."""
    names = list(gguf.Metadata(mmproj, tensors=True).tensors)
    weights = read_gguf_tensors(mmproj, names, "hy_v4_flash")
    weights["v.patch_embd.weight"] = weights["v.patch_embd.weight"].reshape(
        HY4_LAYOUT.hidden, HY4_LAYOUT.patch_dim
    )
    return weights


def hy4_positions(table: np.ndarray, grid_h: int, grid_w: int) -> np.ndarray:
    """The learned position table resampled onto the patch grid, row-major,
    in float32 as llama.cpp's hunyuanvl resample computes it: source index
    (i + 0.5) / ((size + 0.1) / side) - 0.5, edges clamped."""
    side = HY4_POSITION_SIDE
    grid = table.reshape(side, side, -1)

    def taps(size):
        scale = np.float32(size + np.float32(0.1)) / np.float32(side)
        source = (
            np.arange(size, dtype=np.float32) + np.float32(0.5)
        ) / scale - np.float32(0.5)
        lower = np.floor(source).astype(np.int64)
        first = np.clip(lower, 0, side - 1)
        second = np.clip(lower + 1, 0, side - 1)
        upper = np.clip(source - first.astype(np.float32), 0, 1).astype(np.float32)
        return first, second, np.float32(1) - upper, upper

    y0, y1, wy0, wy1 = taps(grid_h)
    x0, x1, wx0, wx1 = taps(grid_w)
    out = (
        (wy0[:, None] * wx0[None, :])[..., None] * grid[y0][:, x0]
        + (wy0[:, None] * wx1[None, :])[..., None] * grid[y0][:, x1]
        + (wy1[:, None] * wx0[None, :])[..., None] * grid[y1][:, x0]
        + (wy1[:, None] * wx1[None, :])[..., None] * grid[y1][:, x1]
    )
    return out.reshape(grid_h * grid_w, -1).astype(np.float32)


def encode_hy4(weights: dict, pixels: np.ndarray) -> np.ndarray:
    """pixels: uint8 (H, W, 3), sides divisible by 32 -> fp32
    ((H / 32) * (W / 32 + 1), 3072) language-space embeddings: each row of
    merged tokens, row-major, then the newline embedding."""
    layout = HY4_LAYOUT
    grid_h, grid_w = pixels.shape[0] // PATCH, pixels.shape[1] // PATCH
    x = pixels.astype(np.float32) / np.float32(127.5) - np.float32(1)
    # (h, 16, w, 16, 3) -> (h * w, 768) in (channel, row, col) order.
    patches = x.reshape(grid_h, PATCH, grid_w, PATCH, 3).transpose(0, 2, 4, 1, 3)
    patches = patches.reshape(grid_h * grid_w, layout.patch_dim)
    hidden = linear(
        patches, weights["v.patch_embd.weight"], weights["v.patch_embd.bias"]
    )
    hidden = hidden + hy4_positions(weights["v.position_embd.weight"], grid_h, grid_w)
    tokens = hidden.shape[0]
    head_dim = layout.hidden // layout.heads
    for block in range(layout.depth):
        p = f"v.blk.{block}."

        def project(values, name):
            return linear(
                values, weights[p + name + ".weight"], weights[p + name + ".bias"]
            )

        normalized = layer_norm(
            hidden,
            weights[p + "ln1.weight"],
            weights[p + "ln1.bias"],
            INKLING_NORM_EPS,
        )
        heads = (tokens, layout.heads, head_dim)
        queries = project(normalized, "attn_q").reshape(heads)
        keys = project(normalized, "attn_k").reshape(heads)
        values = project(normalized, "attn_v").reshape(heads)
        context = np.empty_like(queries)
        for head in range(layout.heads):
            scores = (queries[:, head] @ keys[:, head].T) / np.sqrt(
                np.float32(head_dim)
            )
            scores -= scores.max(axis=-1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            context[:, head] = probabilities @ values[:, head]
        hidden = hidden + project(context.reshape(tokens, -1), "attn_out")
        normalized = layer_norm(
            hidden,
            weights[p + "ln2.weight"],
            weights[p + "ln2.bias"],
            INKLING_NORM_EPS,
        )
        hidden = hidden + project(gelu_tanh(project(normalized, "ffn_up")), "ffn_down")
    normalized = (
        hidden
        / np.sqrt((hidden * hidden).mean(axis=-1, keepdims=True) + INKLING_NORM_EPS)
        * weights["mm.pre_norm.weight"]
    )
    # The 2x2 stride-2 conv over (h, w, C): each merged token's patches in
    # (row, col) order, against the kernel [out][C][row][col].
    merged = normalized.reshape(grid_h // MERGE, MERGE, grid_w // MERGE, MERGE, -1)
    merged = merged.transpose(0, 2, 4, 1, 3).reshape(
        (grid_h // MERGE) * (grid_w // MERGE), -1
    )
    kernel = weights["mm.0.weight"].reshape(layout.merged_hidden, -1)
    up = gelu_erf(linear(merged, kernel, weights["mm.0.bias"])).astype(np.float32)
    down = linear(
        up, weights["mm.2.weight"].reshape(layout.out_hidden, -1), weights["mm.2.bias"]
    )
    rows = down.reshape(grid_h // MERGE, grid_w // MERGE, layout.out_hidden)
    newline = np.broadcast_to(
        weights["v.image_newline"], (grid_h // MERGE, 1, layout.out_hidden)
    )
    return np.concatenate([rows, newline], axis=1).reshape(-1, layout.out_hidden)


@dataclass(frozen=True)
class MuseGlimmerTower:
    """Muse Glimmer's tower as its mmproj states it: its blocks, heads, patch
    side and merge, and the side of its position table, in patches, which is
    a window's side too."""

    depth: int
    heads: int
    patch: int
    merge: int
    side: int


def muse_glimmer_full(block: int, depth: int) -> bool:
    """Whether a block attends the whole image, not its windows: every
    fourth and the last (the configuration's layer_types, which the mmproj
    leaves to its projector type)."""
    return (block + 1) % 4 == 0 or block == depth - 1


def half_split(rows: np.ndarray, heads: int) -> np.ndarray:
    """A q or k projection's rows, or its bias, in the checkpoint's order,
    from the mmproj's: its converter moved each head's rotation pair (j,
    half + j) to rows (2j, 2j + 1)."""
    dim = rows.shape[0] // heads
    pairs = rows.reshape(heads, dim // 2, 2, *rows.shape[1:])
    return np.ascontiguousarray(np.swapaxes(pairs, 1, 2)).reshape(rows.shape)


def muse_checkpoint(directory: Path, config: dict) -> tuple[MuseGlimmerTower, dict]:
    """Read native half-split Q/K rows and frame-major patch rows directly.
    Only the names and packed block matrices need converting for the reference.
    """
    tower = MuseGlimmerTower(
        depth=config["num_hidden_layers"],
        heads=config["num_attention_heads"],
        patch=config["patch_size"],
        merge=config["merge_size"],
        side=config["pos_emb_height"],
    )
    prefix = ("vision_tower.", "vision_projection.", "vision_adapter.")
    names = {
        key.removeprefix("model."): key
        for key in safetensors_names(directory)
        if key.removeprefix("model.").startswith(prefix)
    }
    tensors = read_tensors(directory, names.values(), codes=True)

    def take(key):
        return tensors.pop(names[key])

    def weight(module):
        key = module + ".weight"
        if key + "_packed" in names:
            packed = take(key + "_packed")
            # The low and high nibbles are consecutive input columns.
            codes = np.stack((packed & 15, packed >> 4), axis=-1)
            scale = take(key + "_scale")
            minimum = take(key + "_min")
            blocks = codes.reshape(*scale.shape, 32)
            values = blocks * scale[..., None] + minimum[..., None]
        elif key + "_scale" in names:
            codes = take(key)
            scale = take(key + "_scale")
            values = codes.reshape(*scale.shape, 32) * scale[..., None]
        else:
            return take(key)
        return values.reshape(len(values), -1)

    weights = {
        "v.patch_embd.weight": take(
            "vision_tower.patch_embedder.patch_embedding.weight"
        ),
        "v.position_embd.weight": take(
            "vision_tower.patch_embedder.position_embedding_table.weight"
        ),
        "mm.0.weight": take("vision_adapter.fc1.weight"),
        "mm.1.weight": take("vision_adapter.fc2.weight"),
        "mm.2.weight": take("vision_projection.weight"),
    }

    def affine(dst, src):
        weights[dst + ".weight"] = weight(src)
        weights[dst + ".bias"] = take(src + ".bias")

    affine("v.pre_ln", "vision_tower.ln_pre")
    affine("v.post_ln", "vision_tower.ln_post")
    for i in range(tower.depth):
        for dst, src in (
            ("ln1", "norm1"),
            ("ln2", "norm2"),
            ("attn_q", "attn.q_proj"),
            ("attn_k", "attn.k_proj"),
            ("attn_v", "attn.v_proj"),
            ("attn_out", "attn.proj"),
            ("ffn_up", "mlp.fc1"),
            ("ffn_down", "mlp.fc2"),
        ):
            affine(f"v.blk.{i}.{dst}", f"vision_tower.layers.{i}.{src}")
    if tensors:
        raise ValueError(f"unused vision tensor: {next(iter(tensors))}")
    return tower, weights


def muse_glimmer_weights(mmproj: Path) -> tuple[MuseGlimmerTower, dict]:
    """The tower's geometry and its fp32 weights by their mmproj names: q's
    and k's rows half-split (half_split), the two frames' patch embeddings
    one [hidden, frame * channel * patch-row * patch-col] matrix, as the
    checkpoint's linear patch embedding orders a patch's values."""
    header = gguf.Metadata(mmproj, tensors=True)
    table = header.extents.get("v.position_embd.weight")
    side = math.isqrt(table[1]) if table else 0
    if not table or side * side != table[1]:
        raise ValueError(f"{mmproj} has no square position table")
    tower = MuseGlimmerTower(
        depth=header.values["clip.vision.block_count"],
        heads=header.values["clip.vision.attention.head_count"],
        patch=header.values["clip.vision.patch_size"],
        merge=header.values["clip.vision.spatial_merge_size"],
        side=side,
    )
    names = ["v.patch_embd.weight", "v.patch_embd.weight.1", "v.position_embd.weight"]
    names += [
        f"v.{norm}.{part}"
        for norm in ("pre_ln", "post_ln")
        for part in ("weight", "bias")
    ]
    names += [f"mm.{index}.weight" for index in range(3)]
    for block in range(tower.depth):
        for name in (
            "ln1",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_out",
            "ln2",
            "ffn_up",
            "ffn_down",
        ):
            names += [f"v.blk.{block}.{name}.weight", f"v.blk.{block}.{name}.bias"]
    weights = read_gguf_tensors(mmproj, names, MUSE_PROJECTOR)
    for block in range(tower.depth):
        for name in ("attn_q", "attn_k"):
            for part in ("weight", "bias"):
                key = f"v.blk.{block}.{name}.{part}"
                weights[key] = half_split(weights[key], tower.heads)
    hidden = weights["v.pre_ln.weight"].shape[0]
    frames = [weights.pop("v.patch_embd.weight"), weights.pop("v.patch_embd.weight.1")]
    weights["v.patch_embd.weight"] = np.concatenate(
        [frame.reshape(hidden, -1) for frame in frames], axis=1
    )
    return tower, weights


def patchify_muse_glimmer(pixels: np.ndarray, patch: int, merge: int, pool: int = 1):
    """pixels: (H, W, 3) uint8, an image, or (2, H, W, 3), a video's temporal
    group of two frames, sides multiples of a merged patch (of a pooled one
    for a group) -> (patches, 2 * 3 * patch^2) in raster order, each patch's
    values [frame, channel, patch-row, patch-col] normalized x / 127.5 - 1:
    the image's one frame in both temporal slots, as the reference's
    processor expands it, or the group's frames, the first in the first."""
    frames = pixels if pixels.ndim == 4 else pixels[None]
    count, height, width, channels = frames.shape
    align = patch * merge * pool
    if (
        count not in (1, MUSE_TEMPORAL)
        or channels != 3
        or height % align
        or width % align
    ):
        raise ValueError(f"frames must be RGB with sides divisible by {align}")
    grid_h, grid_w = height // patch, width // patch
    normalized = frames.astype(np.float32) / 127.5 - 1.0
    patches = normalized.transpose(0, 3, 1, 2).reshape(
        count, 3, grid_h, patch, grid_w, patch
    )
    patches = patches.transpose(2, 4, 0, 1, 3, 5).reshape(grid_h * grid_w, count, -1)
    patches = np.broadcast_to(
        patches, (grid_h * grid_w, MUSE_TEMPORAL, patches.shape[-1])
    )
    return np.ascontiguousarray(patches).reshape(grid_h * grid_w, -1), grid_h, grid_w


def muse_glimmer_positions(table: np.ndarray, grid_h: int, grid_w: int, side: int):
    """The learned side x side table resampled to the grid, in raster order,
    a patch's row over the table's rows and its column over its columns (the
    1.5 tower's use_ij_pos_encoding; 1.0's transposed the grid): bilinear at
    half-pixel centres, a tap past the table's edge weighing nothing
    (grid_sample's zero padding, which the reference keeps), the taps in fp32
    as the reference computes them."""

    def taps(size):
        scale = np.float32(side / size)
        source = (
            np.arange(size, dtype=np.float32) + np.float32(0.5)
        ) * scale - np.float32(0.5)
        lower = np.floor(source)
        fraction = source - lower
        tap = lower.astype(np.int64)[:, None] + np.arange(2)
        weight = np.stack([1 - fraction, fraction], axis=1)
        weight = np.where((tap >= 0) & (tap < side), weight, np.float32(0))
        return np.clip(tap, 0, side - 1), weight

    h_taps, h_weights = taps(grid_h)
    w_taps, w_weights = taps(grid_w)
    indices = h_taps[:, None, :, None] * side + w_taps[None, :, None, :]
    weights = h_weights[:, None, :, None] * w_weights[None, :, None, :]
    return (table[indices.reshape(-1, 4)] * weights.reshape(-1, 4, 1)).sum(axis=1)


def muse_glimmer_windows(grid_h: int, grid_w: int, side: int) -> list:
    """Each window's raster rows: side x side windows from the top left,
    those at the bottom and right edges cut there."""
    index = np.arange(grid_h * grid_w).reshape(grid_h, grid_w)
    return [
        index[top : top + side, left : left + side].reshape(-1)
        for top in range(0, grid_h, side)
        for left in range(0, grid_w, side)
    ]


def muse_glimmer_rope(grid_h: int, grid_w: int, head_dim: int):
    """cos and sin per patch in raster order at its 1-based (row, column),
    half-split over a head (rotate_half): frequencies by the column, the
    row, the column and the row again, each quarter of the head at
    theta^(-2i / (head_dim / 2))."""
    rows, cols = np.divmod(np.arange(grid_h * grid_w), grid_w)
    frequencies = 1.0 / (
        ROPE_THETA
        ** (np.arange(0, head_dim // 2, 2, dtype=np.float32) / (head_dim // 2))
    )
    by_col = (cols + 1).astype(np.float32)[:, None] * frequencies[None, :]
    by_row = (rows + 1).astype(np.float32)[:, None] * frequencies[None, :]
    angles = np.concatenate([by_col, by_row, by_col, by_row], axis=1)
    return np.cos(angles), np.sin(angles)


def bf16(values) -> np.ndarray:
    """Each value rounded to its nearest bfloat16, ties to even, as float32."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    bits = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    return bits.astype(np.uint32).view(np.float32)


def encode_muse_glimmer(
    tower: MuseGlimmerTower,
    weights: dict,
    pixels: np.ndarray,
    normed: bool = False,
    bf16_run: bool = False,
) -> np.ndarray:
    """Returns (patches / 4, width) fp32 language-space embeddings, row-major
    over the merged grid: the projector's output, which the text model's
    weightless RMS norm of its input rows takes next (normed applies it, as
    the reference's perception_emb_norm does before the rows replace their
    placeholders).

    pixels of two frames, (2, H, W, 3), are a video's temporal group: each
    patch embeds both, and after ln_post the raster grid is averaged in fp32
    over MUSE_VIDEO_POOL x MUSE_VIDEO_POOL patches (the reference's
    _pool_video_features, as get_video_features calls it), so the rows are
    patches / 16, over the pooled grid's merge.

    bf16_run rounds every value to bf16 where a bf16 run of the reference
    implementation stores one (its default attention, SDPA): the pixels, each
    projection's output, the positions and their sum with the patches, every
    LayerNorm's output, the residual stream after each add, q and k after
    their rotation, the attention's probabilities and output, and each GELU's;
    its sums, scores and softmax stay fp32. It is this tower's bf16 floor
    (write_fixture), which its outputs, of rows whose norms span three
    decades, amplify."""
    r = bf16 if bf16_run else (lambda values: values)
    pool = MUSE_VIDEO_POOL if pixels.ndim == 4 else 1
    patches, grid_h, grid_w = patchify_muse_glimmer(
        pixels, tower.patch, tower.merge, pool
    )
    tokens = grid_h * grid_w
    hidden = weights["v.pre_ln.weight"].shape[0]
    head_dim = hidden // tower.heads
    x = r(r(patches) @ weights["v.patch_embd.weight"].T)
    x = r(
        x
        + r(
            muse_glimmer_positions(
                weights["v.position_embd.weight"], grid_h, grid_w, tower.side
            )
        )
    )
    x = r(
        layer_norm(
            x, weights["v.pre_ln.weight"], weights["v.pre_ln.bias"], MUSE_NORM_EPS
        )
    )
    cos, sin = muse_glimmer_rope(grid_h, grid_w, head_dim)
    windows = muse_glimmer_windows(grid_h, grid_w, tower.side)
    scale = head_dim**-0.5
    for block in range(tower.depth):
        p = f"v.blk.{block}."

        def project(values, name):
            return r(
                values @ weights[p + name + ".weight"].T + weights[p + name + ".bias"]
            )

        normalized = r(
            layer_norm(
                x, weights[p + "ln1.weight"], weights[p + "ln1.bias"], MUSE_NORM_EPS
            )
        )
        heads = (tokens, tower.heads, head_dim)
        queries = project(normalized, "attn_q").reshape(heads)
        keys = project(normalized, "attn_k").reshape(heads)
        values = project(normalized, "attn_v").reshape(heads)
        queries = r(queries * cos[:, None, :] + rotate_half(queries) * sin[:, None, :])
        keys = r(keys * cos[:, None, :] + rotate_half(keys) * sin[:, None, :])
        context = np.empty_like(values)
        # Each row attends its group's rows alone, a head at a time.
        groups = (
            [np.arange(tokens)] if muse_glimmer_full(block, tower.depth) else windows
        )
        for group in groups:
            for head in range(tower.heads):
                scores = queries[group, head] @ keys[group, head].T * scale
                scores -= scores.max(axis=-1, keepdims=True)
                probabilities = np.exp(scores)
                probabilities /= probabilities.sum(axis=-1, keepdims=True)
                context[group, head] = r(r(probabilities) @ values[group, head])
        x = r(x + project(context.reshape(tokens, hidden), "attn_out"))
        normalized = r(
            layer_norm(
                x, weights[p + "ln2.weight"], weights[p + "ln2.bias"], MUSE_NORM_EPS
            )
        )
        x = r(x + project(r(gelu_erf(project(normalized, "ffn_up"))), "ffn_down"))
    x = r(
        layer_norm(
            x, weights["v.post_ln.weight"], weights["v.post_ln.bias"], MUSE_NORM_EPS
        )
    )
    if pool > 1:
        # The mean of each pool x pool block of the raster grid, in fp32.
        x = x.astype(np.float32).reshape(
            grid_h // pool, pool, grid_w // pool, pool, hidden
        )
        x = r(x.mean(axis=(1, 3), dtype=np.float32))
        grid_h, grid_w = grid_h // pool, grid_w // pool
        tokens = grid_h * grid_w
    # Merged token (i, j) holds channel c of its patch (2i + s // 2, 2j + s
    # % 2) at c * 4 + s: channel-major.
    m = tower.merge
    merged = x.reshape(grid_h // m, m, grid_w // m, m, hidden).transpose(0, 2, 4, 1, 3)
    merged = merged.reshape(tokens // (m * m), hidden * m * m)
    merged = r(gelu_erf(r(merged @ weights["mm.0.weight"].T)))
    merged = r(gelu_erf(r(merged @ weights["mm.1.weight"].T)))
    embeddings = r(merged @ weights["mm.2.weight"].T)
    if normed:
        mean_square = (embeddings**2).mean(axis=-1, keepdims=True)
        embeddings = r(embeddings / np.sqrt(mean_square + MUSE_TEXT_NORM_EPS))
    return embeddings


@dataclass(frozen=True)
class PixtralTower:
    """Mistral 5's tower: its blocks, heads, patch side and merge."""

    depth: int
    heads: int
    patch: int
    merge: int


# An mmproj's modules, without a block's prefix, and transformers' names for them.
PIXTRAL_MODULES = {
    "v.patch_embd": "vision_tower.patch_conv",
    "v.pre_ln": "vision_tower.ln_pre",
    "mm.input_norm": "multi_modal_projector.norm",
    "mm.patch_merger": "multi_modal_projector.patch_merger.merging_layer",
    "mm.1": "multi_modal_projector.linear_1",
    "mm.2": "multi_modal_projector.linear_2",
}
PIXTRAL_BLOCK_MODULES = {
    "ln1": "attention_norm",
    "attn_q": "attention.q_proj",
    "attn_k": "attention.k_proj",
    "attn_v": "attention.v_proj",
    "attn_out": "attention.o_proj",
    "ln2": "ffn_norm",
    "ffn_gate": "feed_forward.gate_proj",
    "ffn_up": "feed_forward.up_proj",
    "ffn_down": "feed_forward.down_proj",
}


class PixtralWeights:
    """The tower's fp32 weights by their mmproj module, each read when it is asked for:
    together they take 6.7 GB. The patch embedding is [hidden, channel * patch-row *
    patch-col], and a q or k head's rotation pairs lie in adjacent rows."""

    def __init__(self, vision: Path, heads: int):
        self.vision, self.heads = vision, heads
        self.mmproj = vision / "mmproj.gguf"
        self.stored = None if self.mmproj.exists() else safetensors_names(vision)

    def __getitem__(self, module: str) -> np.ndarray:
        if self.stored is None:
            name = module + ".weight"
            values = read_gguf_tensors(self.mmproj, [name], "pixtral")[name]
        else:
            if module.startswith("v.blk."):
                _, _, block, part = module.split(".")
                name = (
                    f"vision_tower.transformer.layers.{block}."
                    f"{PIXTRAL_BLOCK_MODULES[part]}.weight"
                )
            else:
                name = PIXTRAL_MODULES[module] + ".weight"
            values = read_tensors(self.vision, [name])[name]
            if module == "v.patch_embd":
                # MLX's order: patch-row, patch-col, channel.
                values = values.transpose(0, 3, 1, 2)
            if module.endswith((".attn_q", ".attn_k")):
                dim = len(values) // self.heads
                halves = values.reshape(self.heads, 2, dim // 2, -1)
                values = halves.swapaxes(1, 2).reshape(values.shape)
        return values.reshape(len(values), -1) if values.ndim > 2 else values


def pixtral_angles(grid_h: int, grid_w: int, head_dim: int) -> np.ndarray:
    """[patch, pair] in raster order, each patch at its (row, column) from 0: a head's
    first pairs turn by the row at the even ones of the frequencies theta^(-2i /
    head_dim), its last by the column at the odd ones."""
    rows, cols = np.divmod(np.arange(grid_h * grid_w), grid_w)
    frequencies = ROPE_THETA ** (-np.arange(0, head_dim, 2) / head_dim)
    angles = [rows[:, None] * frequencies[::2], cols[:, None] * frequencies[1::2]]
    return np.concatenate(angles, axis=1).astype(np.float32)


def encode_pixtral(
    tower: PixtralTower, weights, pixels: np.ndarray, bf16_run: bool = False
) -> np.ndarray:
    """Returns (patches / merge^2, width) fp32 language-space embeddings, row-major over
    the merged grid, without the row breaks, whose rows are the text model's own.
    Written from Mistral's vLLM fork (models/pixtral.py: VisionTransformer, PatchMerger,
    VisionLanguageAdapter). pixels: (H, W, 3), uint8 or the unrounded values. bf16_run
    rounds every value to bf16 where that code's bf16 run stores one."""
    r = bf16 if bf16_run else (lambda values: values)
    p, m = tower.patch, tower.merge
    height, width, channels = pixels.shape
    if channels != 3 or height % (p * m) or width % (p * m):
        raise ValueError(f"image must be RGB with sides divisible by {p * m}")
    grid_h, grid_w = height // p, width // p
    tokens = grid_h * grid_w
    mean, std = (np.float32(value) for value in (PIXTRAL_MEAN, PIXTRAL_STD))
    normalized = (pixels.astype(np.float32) / 255 - mean) / std
    patches = normalized.reshape(grid_h, p, grid_w, p, 3).transpose(0, 2, 4, 1, 3)

    def rms_norm(values, module):
        mean_square = (values**2).mean(axis=-1, keepdims=True)
        return r(values / np.sqrt(mean_square + PIXTRAL_NORM_EPS) * weights[module])

    x = r(r(patches.reshape(tokens, -1)) @ weights["v.patch_embd"].T)
    x = rms_norm(x, "v.pre_ln")
    head_dim = x.shape[1] // tower.heads
    turn = np.exp(1j * pixtral_angles(grid_h, grid_w, head_dim))[:, None, :]

    def rotated(values):
        pairs = values.reshape(tokens, tower.heads, -1, 2)
        turned = (pairs[..., 0] + 1j * pairs[..., 1]) * turn
        turned = np.stack([turned.real, turned.imag], axis=-1).astype(np.float32)
        return r(turned.reshape(tokens, tower.heads, -1))

    for block in range(tower.depth):
        module = f"v.blk.{block}."

        def project(values, name, module=module):
            return r(values @ weights[module + name].T)

        normalized = rms_norm(x, module + "ln1")
        queries, keys = (
            rotated(project(normalized, name)) for name in ("attn_q", "attn_k")
        )
        values = project(normalized, "attn_v").reshape(queries.shape)
        context = np.empty_like(values)
        for head in range(tower.heads):
            scores = queries[:, head] @ keys[:, head].T * head_dim**-0.5
            scores -= scores.max(axis=-1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            context[:, head] = r(probabilities @ values[:, head])
        x = r(x + project(context.reshape(tokens, -1), "attn_out"))
        normalized = rms_norm(x, module + "ln2")
        gate = r(silu(project(normalized, "ffn_gate")))
        hidden = r(gate * project(normalized, "ffn_up"))
        x = r(x + project(hidden, "ffn_down"))
    x = rms_norm(x, "mm.input_norm")
    # Channel c of the merged patch (2i + s // 2, 2j + s % 2) is value c * 4 + s.
    merged = x.reshape(grid_h // m, m, grid_w // m, m, -1).transpose(0, 2, 4, 1, 3)
    merged = r(merged.reshape(tokens // (m * m), -1) @ weights["mm.patch_merger"].T)
    merged = r(gelu_tanh(r(merged @ weights["mm.1"].T)))
    return r(merged @ weights["mm.2"].T)


def parity(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    """The errors vision_encoder_test bounds (its compare): the sum of
    absolute errors over the sum of absolute values, and the worst row's
    error over the mean row norm."""
    error = np.linalg.norm(actual - expected, axis=-1)
    norm = np.linalg.norm(expected, axis=-1)
    relative = float(np.abs(actual - expected).sum() / np.abs(expected).sum())
    return relative, float(error.max() / norm.mean())


def fixture_image(height: int = 96, width: int = 128) -> np.ndarray:
    """A deterministic image with structure along both axes and all channels."""
    rows = np.arange(height, dtype=np.float32)[:, None]
    cols = np.arange(width, dtype=np.float32)[None, :]
    red = 127.5 + 120.0 * np.sin(rows / 9.0) * np.cos(cols / 13.0)
    green = 255.0 * ((rows // 16 + cols // 16) % 2)
    blue = np.broadcast_to(255.0 * cols / (width - 1), (height, width))
    return np.clip(np.stack([red, green, blue], axis=-1), 0, 255).astype(np.uint8)


def video_group(height: int, width: int) -> np.ndarray:
    """Two frames of a video's temporal group, (2, H, W, 3): the fixture
    image, then the same scene moved down and right by 9 and 5 pixels with
    its red and blue channels swapped, so that the frames' order, the frames'
    patch embeddings and the pool all show in the rows."""
    first = fixture_image(height, width)
    second = np.roll(first, (9, 5), axis=(0, 1))[..., ::-1]
    return np.ascontiguousarray(np.stack([first, second]))


def write_fixture(
    root: Path, out: Path, height=None, width=None, content=None, video=False
) -> None:
    """content, an Inkling image's own (height, width) at the top left of
    the fixture's pixels: past it, they hold zero, as a request's padding
    does, and the expected embeddings pad it as the reference does. video,
    of a Muse Glimmer tower: a video's group of two frames (video_group),
    its sides multiples of a pooled merged patch, 56 pixels."""
    layout, weights = load_model(root)
    inkling = layout == INKLING_LAYOUT
    muse = isinstance(layout, MuseGlimmerTower)
    pixtral = isinstance(layout, PixtralTower)
    if video and not muse:
        raise ValueError("only a Muse Glimmer tower takes a video's group")
    patch = layout.patch if muse or pixtral else INKLING_PATCH if inkling else PATCH
    default = (
        (504, 56)
        if video
        else (476, 28)
        if muse
        else (168, 112)
        if pixtral
        else (120, 160)
        if inkling
        else (96, 128)
    )
    make = video_group if video else fixture_image
    pixels = make(height or default[0], width or default[1])
    if content is not None:
        pixels[content[0] :] = 0
        pixels[:, content[1] :] = 0
    floor = None
    if muse:
        expected = encode_muse_glimmer(layout, weights, pixels).astype(np.float32)
        # The tower's bf16 floor: its own bf16 run's errors against this.
        floor = parity(
            encode_muse_glimmer(layout, weights, pixels, bf16_run=True), expected
        )
    elif pixtral:
        expected = encode_pixtral(layout, weights, pixels).astype(np.float32)
        floor = parity(encode_pixtral(layout, weights, pixels, bf16_run=True), expected)
    elif inkling:
        expected = encode_inkling(weights, pixels, content).astype(np.float32)
    elif layout == HY4_LAYOUT:
        expected = encode_hy4(weights, pixels).astype(np.float32)
    else:
        expected = encode(layout, weights, pixels).astype(np.float32)
    out.mkdir(parents=True, exist_ok=True)
    # The engine's errors on the fixture this replaces, which vision_encoder_test
    # reads as its bars, are no measure of the new one's.
    measured = out / "engine_errors.txt"
    stale = measured.exists()
    measured.unlink(missing_ok=True)
    frame_shape = pixels.shape[-3:-1]
    sides = f"{frame_shape[0] // patch} {frame_shape[1] // patch}"
    if content is not None:
        sides += f" {content[0]} {content[1]}"
    if video:
        sides += f" {MUSE_TEMPORAL}"
    (out / "grid.txt").write_text(sides + "\n")
    (out / "pixels.bin").write_bytes(pixels.tobytes())
    (out / "expected_fp32.bin").write_bytes(expected.tobytes())
    print(
        f"wrote parity fixture for grid {frame_shape[0] // patch}x"
        f"{frame_shape[1] // patch}{' of two frames' if video else ''}: "
        f"{expected.shape} embeddings"
    )
    if floor is not None:
        print(
            f"its tower's own bf16 run: relative_error {floor[0]:.4f} "
            f"worst_row_error {floor[1]:.4f}"
        )
    if stale:
        print(
            f"removed {measured}, the engine's errors on the fixture it replaced: "
            "measure the engine's errors on this one again (vision_encoder_test "
            "prints them, on an Apple10 GPU without shader validation) and write "
            "them there"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument(
        "--content",
        help="HxW, an Inkling image's own pixels at the top left, padded past",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="a Muse Glimmer video's temporal group of two frames",
    )
    args = parser.parse_args()
    content = None
    if args.content:
        content = tuple(int(side) for side in args.content.split("x"))
    write_fixture(args.model, args.output, args.height, args.width, content, args.video)
