"""Prepare tiny vision towers of MLX's and transformers' safetensors names and of
a GGUF and compare them with an independently serialized vision/model.bin;
check the exact-BF16 rule, that invalid sources fail naming what is wrong, and
that a padded section written after another keeps its padding zero. Then the
same for a tiny Inkling tower: an inkling2v mmproj whose projection of whole
64-row tiles and 64-value spans may be Q8_0, kept as a GGUF image's Q8_0
planes, block for block, and any other Q8_0 tensor refused by name, and the
release's and
transformers' checkpoints and the two that rename the release's model.visual.
vision_tower., whose patch embedding orders a patch's values [row, column,
channel], each with its q, k and v stacked, its class token's two rows and
its zero biases. Last a tiny Muse Glimmer 1.5 tower: a muse-glimmer-1.5
mmproj of Q4_1 and Q8_0 matrices, each kept as a GGUF image's planes of its
format, its q and k stacked into one Q4_1 matrix, its patch embedding's two
frames interleaved per channel. The same oracle checks Meta INT4, BF16 and
MLX checkpoint layouts."""

import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dev.tests.fixture_files import (  # noqa: E402
    weight_file,
    write_gguf,
    write_safetensors,
)

DTYPES = ("BF16", "F16", "F32")
# The name prefix of each safetensors source's tower: MLX's, transformers'
# (as Model Optimizer keeps it), mlx-community's Qwen4-35B-A3B conversions',
# whose patch embedding is transformers' flattened, and MLX-LM's, an MLX
# tower under transformers' older names (ukisai/Swift-1.5-4bit-MLX).
TOWER = {
    "mlx": "vision_tower.",
    "transformers": "model.visual.",
    "mlx-community": "model.vision_tower.",
    "mlx-lm": "visual.",
}
GGML_TYPES = {"F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 8, "BF16": 30}
VISION_SHARD = "model-00001-of-00002.safetensors"
TEXT_SHARD = "model-00002-of-00002.safetensors"


def bfloat16(values):
    # The upper half of each value's F32 bits: the value itself when it is
    # exactly a BF16.
    return b"".join(struct.pack("<f", x)[2:] for x in values)


def encode(values, dtype):
    if dtype == "BF16":
        return bfloat16(values)
    code = {"F16": "e", "F32": "f", "F64": "d"}[dtype]
    return struct.pack("<" + code * len(values), *values)


def fixture(root, source, shift=0, case=None):
    """Writes a tiny tower (depth 2, width 8, 2x2 patches) of source "mlx",
    "transformers", "mlx-community", "mlx-lm" or "gguf" whose tensors cycle
    through BF16, F16 and F32,
    and the vision/model.bin it must prepare."""
    tensors = {}
    sections = []

    def add(mlx, gguf_name, rows, columns=1, padded_rows=None, padded_columns=None):
        index = len(sections)
        dtype = DTYPES[(index + shift) % 3]
        # Exact in every dtype: signed zero, infinity, 2^-24 (an F16
        # subnormal) and multiples of 1/64.
        values = [-0.0, math.inf, 2.0**-24] + [
            ((i * 7 + index * 11) % 255 - 127) / 64 for i in range(3, rows * columns)
        ]
        if case == "inexact-f32" and index == 0:
            values[5] = 1 + 2.0**-20
        if case == "inexact-f16" and index == 0:
            values[5] = 1 + 2.0**-10
        if index == 0:
            # One patch row is [frame, patch-row, patch-col, channel] in MLX and
            # [channel, patch-row, patch-col] per frame in GGUF. The image's rows
            # are [channel, frame, patch-row, patch-col], as transformers' are.
            def at(row, frame, pixel, channel):
                return values[row * 24 + (frame * 4 + pixel) * 3 + channel]

            image = [
                at(row, frame, pixel, channel)
                for row in range(rows)
                for channel in range(3)
                for frame in range(2)
                for pixel in range(4)
            ]
            if source in ("mlx", "mlx-lm"):
                tensors[TOWER[source] + mlx] = (
                    [rows, 2, 2, 2, 3],
                    dtype,
                    encode(values, dtype),
                )
            elif source in ("transformers", "mlx-community"):
                tensors[TOWER[source] + mlx] = (
                    [rows, 3, 2, 2, 2] if source == "transformers" else [rows, 24],
                    dtype,
                    encode(image, dtype),
                )
            else:
                for frame, suffix in enumerate(("", ".1")):
                    frame_values = [
                        at(row, frame, pixel, channel)
                        for row in range(rows)
                        for channel in range(3)
                        for pixel in range(4)
                    ]
                    tensors[gguf_name + suffix] = (
                        [2, 2, 3, rows],
                        dtype,
                        encode(frame_values, dtype),
                    )
            values = image
        else:
            name = TOWER[source] + mlx if source in TOWER else gguf_name
            if columns == 1:
                shape = [rows]
            else:
                shape = [rows, columns] if source in TOWER else [columns, rows]
            if case == "dtype" and mlx == "merger.linear_fc1.weight":
                dtype = "F64" if source in TOWER else "Q4_0"
            raw = encode(values, "F32" if dtype == "Q4_0" else dtype)
            tensors[name] = (shape, dtype, raw)
        output = []
        for row in range(padded_rows or rows):
            output.extend(
                values[row * columns : (row + 1) * columns]
                if row < rows
                else [0.0] * columns
            )
            output.extend([0.0] * ((padded_columns or columns) - columns))
        sections.append(bfloat16(output))

    def affine(mlx, gguf_name, rows, columns, padded_rows=None, padded_columns=None):
        add(
            mlx + ".weight",
            gguf_name + ".weight",
            rows,
            columns,
            padded_rows,
            padded_columns,
        )
        add(mlx + ".bias", gguf_name + ".bias", rows, padded_rows=padded_rows)

    def norm(mlx, gguf_name):
        add(mlx + ".weight", gguf_name + ".weight", 8)
        add(mlx + ".bias", gguf_name + ".bias", 8)

    affine("patch_embed.proj", "v.patch_embd", 8, 24)
    add("pos_embed.weight", "v.position_embd.weight", 4, 8)
    for layer in range(2):
        m, g = f"blocks.{layer}.", f"v.blk.{layer}."
        norm(m + "norm1", g + "ln1")
        affine(m + "attn.qkv", g + "attn_qkv", 24, 8)
        affine(m + "attn.proj", g + "attn_out", 8, 8)
        norm(m + "norm2", g + "ln2")
        affine(m + "mlp.linear_fc1", g + "ffn_up", 10, 8, padded_rows=16)
        affine(m + "mlp.linear_fc2", g + "ffn_down", 8, 10, padded_columns=16)
    norm("merger.norm", "v.post_ln")
    affine("merger.linear_fc1", "mm.0", 32, 32)
    affine("merger.linear_fc2", "mm.2", 8, 32)
    first = next(iter(tensors))
    if case == "shape":
        shape, dtype, raw = tensors[first]
        tensors[first] = ([math.prod(shape)], dtype, raw)
    (root / "expected.bin").write_bytes(weight_file("MDFV0001", 2, 0, sections))
    if source in TOWER:
        # A quantized module's scales: MLX's beside its packed weight, Model
        # Optimizer's weight_scale beside its codes, a fine-grained FP8
        # checkpoint's block scales' inverses beside its E4M3 values.
        if case == "quantized":
            tensors[quantized_scales(source)] = ([24, 1], "BF16", bytes(48))
        if case == "quantized-fp8":
            tensors[TOWER[source] + "blocks.0.attn.qkv.weight_scale_inv"] = (
                [1, 1],
                "F32",
                bytes(4),
            )
        write_safetensors(root / VISION_SHARD, tensors)
        norm = {
            "mlx": "language_model.model.norm.weight",
            "mlx-lm": "language_model.model.norm.weight",
            "mlx-community": "model.norm.weight",
        }.get(source, "model.language_model.norm.weight")
        write_safetensors(root / TEXT_SHARD, {norm: ([8], "BF16", bytes(16))})
        return
    metadata = {
        "general.architecture": "clip",
        "clip.projector_type": "qwen3vl_merger",
        "clip.vision.projection_dim": 8,
        "clip.vision.patch_size": 2,
        "clip.vision.embedding_length": 8,
        "clip.vision.feed_forward_length": 10,
        "clip.vision.block_count": 2,
        "clip.vision.attention.head_count": 2,
        "clip.vision.spatial_merge_size": 2,
        "clip.use_gelu": True,
        "clip.vision.attention.layer_norm_epsilon": 1e-6,
        "clip.vision.image_mean": [0.5] * 3,
        "clip.vision.image_std": [0.5] * 3,
        "clip.vision.is_deepstack_layers": [False] * 2,
        # Unknown metadata must not make an otherwise supported projector fail.
        "clip.unused": ["ignored"],
    }
    if case == "epsilon":
        metadata["clip.vision.attention.layer_norm_epsilon"] = 1e-5
    if case == "deepstack":
        metadata["clip.vision.is_deepstack_layers"] = [True, False]
    if case == "no-deepstack":
        del metadata["clip.vision.is_deepstack_layers"]
    if case == "unused":
        tensors["v.deepstack.0.fc1.weight"] = ([8, 8], "BF16", bytes(128))
    gguf_tensors = [
        (name, shape, GGML_TYPES[dtype], raw)
        for name, (shape, dtype, raw) in tensors.items()
    ]
    write_gguf(root / "mmproj.gguf", metadata, gguf_tensors)


def bf16_nearest(values):
    """The BF16 nearest each float32 value, ties to even (roundBfloat16)."""
    out = bytearray()
    for value in values:
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        out += struct.pack("<H", (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16)
    return bytes(out)


def q8_0(rows, columns, seed):
    """A Q8_0 tensor of rows x columns: its bytes (an F16 scale and 32 int8
    quants a block) and its values, scale times quant, each exact in float32
    (an F16 scale and a 7-bit quant need 18 bits)."""
    raw, values = bytearray(), []
    for row in range(rows):
        for block in range(columns // 32):
            scale = struct.unpack(
                "<e", struct.pack("<e", 0.0123 * (1 + (row + block + seed) % 7))
            )[0]
            quants = [
                ((row * 31 + block * 17 + i * 7 + seed) % 255) - 127 for i in range(32)
            ]
            raw += struct.pack("<e", scale) + struct.pack("<32b", *quants)
            values.extend(scale * q for q in quants)
    return bytes(raw), values


def quant_slot(e):
    """The chunk-order slot of element e of a 32-value group
    (metal/abi/QuantFormat.h)."""
    return 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3)


def q8_planes(raw, rows, columns):
    """A Q8_0 tensor's sections in a GGUF image: its descriptor (ggml type,
    rows, columns, 32 plane0 and 0 plane1 bytes a block, 2 meta bytes a block
    of one group, then the planes' totals), plane0 [rows / 64][G][64][32] of
    the codes at their slots and meta [rows / 64][G][64] of the F16 scales,
    each the source's bytes."""
    groups = columns // 32
    plane0, meta = bytearray(rows * groups * 32), bytearray(rows * groups * 2)
    for row in range(rows):
        for group in range(groups):
            block = raw[(row * groups + group) * 34 :][:34]
            record = ((row // 64) * groups + group) * 64 + row % 64
            for e in range(32):
                plane0[record * 32 + quant_slot(e)] = block[2 + e]
            meta[record * 2 : record * 2 + 2] = block[:2]
    descriptor = struct.pack("<7I", GGML_TYPES["Q8_0"], rows, columns, 32, 0, 2, 1)
    descriptor += bytes(4) + struct.pack("<3Q", len(plane0), 0, len(meta))
    return [descriptor, bytes(plane0), bytes(meta)]


# A tiny Inkling tower: depth 2, width 32, 2x2 patches (12 values, stored
# 16 wide), an MLP of 64, a 2x2 position grid, a merged width of 128 and a
# text width of 32 (inkling_layout in vision_preparation_test.cpp).
INKLING_HIDDEN, INKLING_FFN, INKLING_MERGED = 32, 64, 128
# The checkpoints' names for an mmproj's: the release's, under
# model.visual.backbone. with its projector's model.visual.proj_in and
# proj_out, and transformers' Inkling2VisionModel's, under model.vision_tower.
# (an MLX conversion's). A name ending in "." takes the mmproj's suffix.
INKLING_NAMES = {
    "release": {
        "tower": "model.visual.backbone.",
        "v.patch_embd.weight": "embeddings.patch_embedding.weight",
        "v.position_embd.weight": "embeddings.position_embedding",
        "v.class_embd": "embeddings.class_embedding",
        "v.class_position_embd.weight": "embeddings.cls_position_embedding",
        "v.pre_ln": "ln_pre.",
        "mm.1.weight": "/model.visual.proj_in.weight",
        "mm.2.weight": "/model.visual.proj_out.weight",
        "ln1": "ln_1.",
        "ln2": "ln_2.",
        "ffn_up": "mlp.c_fc.",
        "ffn_down": "mlp.c_proj.",
        "ls1": "ls_1.gamma",
        "ls2": "ls_2.gamma",
    },
    "transformers": {
        "tower": "model.vision_tower.",
        "v.patch_embd.weight": "embeddings.patch_embedding.weight",
        "v.position_embd.weight": "embeddings.position_embedding.weight",
        "v.class_embd": "embeddings.class_embedding",
        "v.class_position_embd.weight": "embeddings.cls_position_embedding",
        "v.pre_ln": "pre_layernorm.",
        "mm.1.weight": "merger.linear_1.weight",
        "mm.2.weight": "merger.linear_2.weight",
        "ln1": "layernorm_before.",
        "ln2": "layernorm_after.",
        "ffn_up": "mlp.fc1.",
        "ffn_down": "mlp.fc2.",
        "ls1": "lambda_1",
        "ls2": "lambda_2",
    },
}
# Either with the release's model.visual. renamed vision_tower.: oMLX's keep
# the backbone's names; an nvfp4 conversion gives it transformers' instead,
# beside the release's position embedding and projector.
INKLING_NAMES["omlx"] = INKLING_NAMES["release"] | {
    "tower": "vision_tower.backbone.",
    "mm.1.weight": "/vision_tower.proj_in.weight",
    "mm.2.weight": "/vision_tower.proj_out.weight",
}
INKLING_NAMES["nvfp4"] = INKLING_NAMES["transformers"] | {
    "tower": "vision_tower.",
    "v.position_embd.weight": "embeddings.position_embedding",
    "mm.1.weight": "/vision_tower.proj_in.weight",
    "mm.2.weight": "/vision_tower.proj_out.weight",
}
for names in INKLING_NAMES.values():
    names |= {f"attn_{p}": f"self_attn.{p}_proj." for p in "qkv"}
    names["attn_out"] = "self_attn.out_proj."


def inkling_name(source, gguf):
    """The checkpoint `source`'s name for the mmproj's tensor `gguf`."""
    names = INKLING_NAMES[source]
    stem, _, suffix = gguf.rpartition(".")
    if gguf in names:
        name = names[gguf]
    elif stem == "v.pre_ln":
        name = names[stem]
    else:  # v.blk.N.PART
        _, _, layer, part = stem.split(".")
        name = f"layers.{layer}." + names[part]
    name = name + suffix if name.endswith(".") else name
    return name[1:] if name.startswith("/") else names["tower"] + name


def inkling_fixture(root, source="gguf", shift=0, case=None):
    """Writes the tiny tower from `source`, its matrices of 32-wide rows
    cycling through BF16, F16, F32 and, in an mmproj.gguf, Q8_0, its other
    tensors through the first three, and the vision/model.bin it must
    prepare, which does not depend on the source."""
    tensors, sections = {}, []
    dtypes = ("BF16", "F16", "F32", "Q8_0")
    quantized = source == "gguf"

    def values_of(index, count):
        # Exact in every float dtype, as the Qwen fixture's.
        return [((i * 7 + index * 11) % 255 - 127) / 64 for i in range(count)]

    def tensor(name, rows, columns, planes=False):
        """The GGUF tensor `name` of rows x columns and its values: Q8_0 in
        the dtype cycle only where its section takes Q8_0 planes (`planes`),
        or where a case makes it Q8_0 elsewhere, which preparation refuses."""
        index = len(tensors)
        vector = rows == 1 or columns == 1
        quantizable = quantized and planes
        dtype = dtypes[(index + shift) % (4 if quantizable else 3)]
        if (case, name) in (
            ("q8-mixed", "v.blk.0.attn_q.weight"),
            ("q8-position", "v.position_embd.weight"),
        ):
            dtype = "Q8_0"
        shape = [rows * columns] if vector else [columns, rows]
        if name == "v.patch_embd.weight":
            shape = [2, 2, 3, rows]
        values = values_of(index, rows * columns)
        if dtype == "Q8_0":
            raw, values = q8_0(rows, columns, index)
        elif case == "q8-bias" and name == "v.blk.0.attn_out.bias":
            # A Q8_0 vector: one block of the 32 values.
            dtype, (raw, values) = "Q8_0", q8_0(1, rows * columns, index)
        else:
            raw = encode(values, dtype)
        tensors[name] = (shape, dtype, raw, values)
        return values

    def section(values, rows, columns, stored_columns=None):
        stored = stored_columns or columns
        out = []
        for row in range(rows):
            out.extend(values[row * columns : (row + 1) * columns])
            out.extend([0.0] * (stored - columns))
        sections.append(bf16_nearest(out))

    def single(name, rows, columns=1, stored_columns=None):
        section(tensor(name, rows, columns), rows, columns, stored_columns)

    def projection(name, rows, columns):
        """A projection's matrix: Q8_0 planes where it is Q8_0 of whole
        64-row tiles and 64-value pairs of blocks (merger.1's 128 x 128)."""
        values = tensor(name, rows, columns, rows % 64 == 0 and columns % 64 == 0)
        _, dtype, raw, _ = tensors[name]
        if dtype == "Q8_0" and rows % 64 == 0 and columns % 64 == 0:
            sections.extend(q8_planes(raw, rows, columns))
        else:
            section(values, rows, columns)

    def stacked(names, rows, columns=1):
        values = []
        for name in names:
            values += tensor(name, rows, columns)
        section(values, rows * len(names), columns)

    def zero(rows):
        section([0.0] * rows, rows, 1)

    def norm(name):
        single(name + ".weight", INKLING_HIDDEN)
        single(name + ".bias", INKLING_HIDDEN)

    single("v.patch_embd.weight", INKLING_HIDDEN, 12, 16)
    zero(INKLING_HIDDEN)
    single("v.position_embd.weight", 4, INKLING_HIDDEN)
    stacked(["v.class_embd", "v.class_position_embd.weight"], 1, INKLING_HIDDEN)
    norm("v.pre_ln")
    for layer in range(2):
        g = f"v.blk.{layer}."
        norm(g + "ln1")
        stacked(
            [g + p + ".weight" for p in ("attn_q", "attn_k", "attn_v")],
            INKLING_HIDDEN,
            INKLING_HIDDEN,
        )
        stacked(
            [g + p + ".bias" for p in ("attn_q", "attn_k", "attn_v")], INKLING_HIDDEN
        )
        projection(g + "attn_out.weight", INKLING_HIDDEN, INKLING_HIDDEN)
        single(g + "attn_out.bias", INKLING_HIDDEN)
        single(g + "ls1.weight", INKLING_HIDDEN)
        norm(g + "ln2")
        projection(g + "ffn_up.weight", INKLING_FFN, INKLING_HIDDEN)
        single(g + "ffn_up.bias", INKLING_FFN)
        projection(g + "ffn_down.weight", INKLING_HIDDEN, INKLING_FFN)
        single(g + "ffn_down.bias", INKLING_HIDDEN)
        single(g + "ls2.weight", INKLING_HIDDEN)
    projection("mm.1.weight", INKLING_MERGED, INKLING_MERGED)
    zero(INKLING_MERGED)
    projection("mm.2.weight", INKLING_HIDDEN, INKLING_MERGED)
    zero(INKLING_HIDDEN)
    (root / "expected.bin").write_bytes(weight_file("MDFV0001", 2, 0, sections))
    if source != "gguf":
        inkling_checkpoint(root, source, tensors, case)
        return
    metadata = {
        "general.architecture": "clip",
        "clip.vision.projector_type": "inkling2v",
        "clip.vision.projection_dim": INKLING_HIDDEN,
        "clip.vision.image_size": 4,
        "clip.vision.patch_size": 2,
        "clip.vision.embedding_length": INKLING_HIDDEN,
        "clip.vision.feed_forward_length": INKLING_FFN,
        "clip.vision.block_count": 2,
        "clip.vision.attention.head_count": 2,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.attention.layer_norm_epsilon": 1e-5,
        "clip.vision.image_mean": [0.5] * 3,
        "clip.vision.image_std": [0.5] * 3,
    }
    if case == "epsilon":
        metadata["clip.vision.attention.layer_norm_epsilon"] = 1e-6
    if case == "projector":
        metadata["clip.vision.projector_type"] = "qwen3vl_merger"
    if case == "unused":
        tensors["v.post_ln.weight"] = (
            [INKLING_HIDDEN],
            "F32",
            bytes(4 * INKLING_HIDDEN),
            [0.0] * INKLING_HIDDEN,
        )
    if case == "shape":
        shape, dtype, raw, values = tensors["v.blk.1.attn_k.weight"]
        tensors["v.blk.1.attn_k.weight"] = (shape[::-1] + [1], dtype, raw, values)
    gguf_tensors = [
        (name, shape, GGML_TYPES[dtype], raw)
        for name, (shape, dtype, raw, _) in tensors.items()
    ]
    write_gguf(root / "mmproj.gguf", metadata, gguf_tensors)


def inkling_checkpoint(root, source, tensors, case):
    """Writes the mmproj's `tensors` as the checkpoint `source`'s: row-major
    shapes, and a patch embedding of [output, row, column, channel] where the
    mmproj's is [output, channel, row, column]."""
    out = {}
    for gguf, (shape, dtype, raw, values) in tensors.items():
        shape = shape[::-1]
        if gguf == "v.patch_embd.weight":
            rows, channels, side = shape[0], shape[1], shape[2]
            values = [
                values[row * channels * side * side + (c * side + y) * side + x]
                for row in range(rows)
                for y in range(side)
                for x in range(side)
                for c in range(channels)
            ]
            shape, raw = [rows, channels * side * side], encode(values, dtype)
        out[inkling_name(source, gguf)] = (shape, dtype, raw)
    key = inkling_name(source, "v.blk.1.attn_k.weight")
    if case == "shape":
        shape, dtype, raw = out[key]
        out[key] = (shape + [1], dtype, raw)
    if case == "dtype":
        shape, dtype, raw = out[key]
        out[key] = (shape, "F64", encode([1.0] * math.prod(shape), "F64"))
    if case == "unused":
        # A projector bias, which no Inkling tower has.
        bias = inkling_name(source, "mm.1.weight").removesuffix(".weight") + ".bias"
        out[bias] = ([INKLING_MERGED], "BF16", bytes(2 * INKLING_MERGED))
    if case == "quantized":
        out[key.removesuffix(".weight") + ".scales"] = (
            [INKLING_HIDDEN, 1],
            "BF16",
            bytes(64),
        )
    write_safetensors(root / VISION_SHARD, out)
    norm = "model.language_model.norm.weight"
    write_safetensors(root / TEXT_SHARD, {norm: ([INKLING_HIDDEN], "BF16", bytes(64))})


def prepare_inkling(binary, directory, source):
    loader = "gguf" if source == "gguf" else "safetensors"
    command = [
        binary,
        "inkling-" + loader,
        str(directory),
        str(directory / "expected.bin"),
    ]
    return subprocess.run(command, text=True, capture_output=True)


def check_inkling(binary, root):
    """The tiny Inkling tower prepares as its oracle from an mmproj of each
    dtype shift and from each checkpoint of each, and each invalid source is
    refused naming what is wrong."""
    runs = [("gguf", shift) for shift in range(4)]
    runs += [(source, shift) for source in INKLING_NAMES for shift in range(3)]
    for source, shift in runs:
        directory = root / f"inkling-{source}-{shift}"
        directory.mkdir()
        inkling_fixture(directory, source, shift)
        result = prepare_inkling(binary, directory, source)
        assert result.returncode == 0, ("inkling", source, shift, result.stderr)
    rejected = {
        ("gguf", "epsilon"): ("epsilon",),
        ("gguf", "projector"): ("unsupported vision GGUF architecture",),
        ("gguf", "unused"): ("v.post_ln.weight", "{}", "does not use"),
        ("gguf", "shape"): ("v.blk.1.attn_k.weight", "shape"),
        ("gguf", "q8-bias"): ("v.blk.0.attn_out.bias", "{}", "blocks of 32"),
        ("gguf", "q8-mixed"): ("v.blk.0.attn_q.weight", "{}", "is Q8_0", "planes"),
        ("gguf", "q8-position"): ("v.position_embd.weight", "{}", "is Q8_0", "planes"),
    }
    for source in INKLING_NAMES:
        key = inkling_name(source, "v.blk.1.attn_k.weight")
        rejected |= {
            (source, "shape"): (key, "shape"),
            (source, "dtype"): (key, "{}", "F64"),
            (source, "quantized"): (
                "quantized",
                key.removesuffix(".weight") + ".scales",
                "{}",
            ),
            (source, "unused"): (
                inkling_name(source, "mm.1.weight").removesuffix(".weight") + ".bias",
                "does not use",
            ),
        }
    for (source, case), parts in rejected.items():
        directory = root / f"inkling-{source}-{case}"
        directory.mkdir()
        inkling_fixture(directory, source, 0, case)
        result = prepare_inkling(binary, directory, source)
        errors = result.stderr.strip().splitlines()
        assert result.returncode == 1 and errors, (
            "inkling",
            source,
            case,
            result.stderr,
        )
        file = "mmproj.gguf" if source == "gguf" else VISION_SHARD
        named = [part.format(directory / file) for part in parts]
        assert all(part in errors[-1] for part in named), (
            "inkling",
            source,
            case,
            named,
            result.stderr,
        )


GEMMA4_HIDDEN, GEMMA4_FFN, GEMMA4_FFN_PADDED, GEMMA4_OUT = 64, 96, 128, 16
GEMMA4_HEAD, GEMMA4_TABLE, GEMMA4_BITS, GEMMA4_GROUP = 32, 4, 6, 64


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def gemma4_fixture(root, shift=0, case=None):
    """Writes a tiny Gemma 4 tower as mlx-vlm's checkpoint names it, its
    tensors cycling through BF16, F16 and F32, its projector MLX affine 6-bit
    codes in groups of 64 with BF16 scales and biases, in one shard with a
    text tensor, and the vision/model.bin it must prepare: every tensor's BF16
    in model/Gemma4Vision.hpp's order, q, k and v stacked, zero biases, the
    gate and up rows and the down columns padded with zeros, and the
    projector's codes times their scale plus their bias in fp32, rounded to
    the nearest BF16."""
    tensors, sections = {}, []
    hidden = GEMMA4_HIDDEN

    def tensor(name, shape):
        index = len(tensors)
        count = math.prod(shape)
        values = [((i * 7 + index * 11) % 255 - 127) / 64 for i in range(count)]
        dtype = DTYPES[(index + shift) % 3]
        if case == "dtype" and name.endswith("layers.1.self_attn.k_proj.linear.weight"):
            dtype = "F64"
        tensors[name] = (shape, dtype, encode(values, dtype))
        return values

    def section(values, rows, columns=1, stored_rows=None, stored_columns=None):
        stored_columns = stored_columns or columns
        out = []
        for row in range(rows):
            out += values[row * columns : (row + 1) * columns]
            out += [0.0] * (stored_columns - columns)
        out += [0.0] * (((stored_rows or rows) - rows) * stored_columns)
        sections.append(bf16_nearest(out))

    def vector(name, width):
        section(tensor(name, [width]), width)

    def matrix(name, rows, columns, stored_rows=None, stored_columns=None):
        section(
            tensor(name, [rows, columns]), rows, columns, stored_rows, stored_columns
        )
        section([0.0] * (stored_rows or rows), stored_rows or rows)

    tower = "vision_tower."
    matrix(tower + "patch_embedder.input_proj.weight", hidden, 12)
    table = tower + "patch_embedder.position_embedding_table"
    section(tensor(table, [2, GEMMA4_TABLE, hidden]), 2 * GEMMA4_TABLE, hidden)
    for layer in range(2):
        block = f"{tower}encoder.layers.{layer}."
        attention = block + "self_attn."
        vector(block + "input_layernorm.weight", hidden)
        stacked = []
        for part in "qkv":
            stacked += tensor(f"{attention}{part}_proj.linear.weight", [hidden, hidden])
        section(stacked, 3 * hidden, hidden)
        section([0.0] * 3 * hidden, 3 * hidden)
        vector(attention + "q_norm.weight", GEMMA4_HEAD)
        vector(attention + "k_norm.weight", GEMMA4_HEAD)
        matrix(attention + "o_proj.linear.weight", hidden, hidden)
        vector(block + "post_attention_layernorm.weight", hidden)
        vector(block + "pre_feedforward_layernorm.weight", hidden)
        for name in ("gate_proj", "up_proj"):
            matrix(
                f"{block}mlp.{name}.linear.weight",
                GEMMA4_FFN,
                hidden,
                stored_rows=GEMMA4_FFN_PADDED,
            )
        matrix(
            block + "mlp.down_proj.linear.weight",
            hidden,
            GEMMA4_FFN,
            stored_columns=GEMMA4_FFN_PADDED,
        )
        vector(block + "post_feedforward_layernorm.weight", hidden)
    vector(tower + "std_bias", hidden)
    vector(tower + "std_scale", hidden)
    # The projector: codes LSB first across U32 words, a scale and bias per
    # group, exact BF16 values; dequantized as MLX does (scale x code, then
    # + bias, each rounded to fp32) and rounded to BF16.
    groups = hidden // GEMMA4_GROUP
    codes = [
        [(row * 13 + column * 5) % (1 << GEMMA4_BITS) for column in range(hidden)]
        for row in range(GEMMA4_OUT)
    ]
    scales = [[(row % 5 + 1) / 128 for _ in range(groups)] for row in range(GEMMA4_OUT)]
    biases = [[(row % 7 - 3) / 16 for _ in range(groups)] for row in range(GEMMA4_OUT)]
    words = bytearray()
    for row in codes:
        stream = sum(code << (column * GEMMA4_BITS) for column, code in enumerate(row))
        words += stream.to_bytes(hidden * GEMMA4_BITS // 8, "little")
    projector = "embed_vision.embedding_projection."
    tensors[projector + "weight"] = (
        [GEMMA4_OUT, hidden * GEMMA4_BITS // 32],
        "U32",
        bytes(words),
    )
    flat_scales = [value for row in scales for value in row]
    flat_biases = [value for row in biases for value in row]
    tensors[projector + "scales"] = (
        [GEMMA4_OUT, groups],
        "BF16",
        bfloat16(flat_scales),
    )
    tensors[projector + "biases"] = (
        [GEMMA4_OUT, groups],
        "BF16",
        bfloat16(flat_biases),
    )
    values = [
        f32(
            f32(codes[row][column] * scales[row][column // GEMMA4_GROUP])
            + biases[row][column // GEMMA4_GROUP]
        )
        for row in range(GEMMA4_OUT)
        for column in range(hidden)
    ]
    section(values, GEMMA4_OUT, hidden)
    section([0.0] * GEMMA4_OUT, GEMMA4_OUT)
    if case == "unused":
        # A clipping bound, which a checkpoint of use_clipped_linears has.
        name = tower + "encoder.layers.0.self_attn.q_proj.input_max"
        tensors[name] = ([1], "F32", encode([1.0], "F32"))
    if case == "projector-shape":
        # F32 scales, which MLX's affine matrices do not have.
        tensors[projector + "scales"] = (
            [GEMMA4_OUT, groups],
            "F32",
            encode(flat_scales, "F32"),
        )
    tensors["language_model.model.norm.weight"] = ([hidden], "BF16", bytes(2 * hidden))
    write_safetensors(root / VISION_SHARD, tensors)
    (root / "expected.bin").write_bytes(weight_file("MDFV0001", 2, 0, sections))


def check_gemma4(binary, root):
    """The tiny Gemma 4 tower prepares as its oracle from each dtype shift,
    and each invalid source is refused naming what is wrong."""
    command = lambda directory: [  # noqa: E731
        binary,
        "gemma4-safetensors",
        str(directory),
        str(directory / "expected.bin"),
    ]
    for shift in range(3):
        directory = root / f"gemma4-{shift}"
        directory.mkdir()
        gemma4_fixture(directory, shift)
        result = subprocess.run(command(directory), text=True, capture_output=True)
        assert result.returncode == 0, ("gemma4", shift, result.stderr)
    # Control: the oracle with one bit of the projector's last value flipped
    # (the image's last nonzero byte) no longer matches.
    expected = bytearray((directory / "expected.bin").read_bytes())
    last = max(index for index, byte in enumerate(expected) if byte)
    expected[last] ^= 1
    (directory / "expected.bin").write_bytes(bytes(expected))
    result = subprocess.run(command(directory), text=True, capture_output=True)
    assert result.returncode == 1 and "differs from the oracle" in result.stderr, (
        "gemma4 control",
        result.stderr,
    )
    rejected = {
        "dtype": (
            "vision_tower.encoder.layers.1.self_attn.k_proj.linear.weight",
            "F64",
        ),
        "unused": (
            "vision_tower.encoder.layers.0.self_attn.q_proj.input_max",
            "does not use",
        ),
        "projector-shape": ("embed_vision.embedding_projection", "MLX affine"),
    }
    for case, parts in rejected.items():
        directory = root / f"gemma4-{case}"
        directory.mkdir()
        gemma4_fixture(directory, 0, case)
        result = subprocess.run(command(directory), text=True, capture_output=True)
        errors = result.stderr.strip().splitlines()
        assert result.returncode == 1 and errors, ("gemma4", case, result.stderr)
        assert all(part in errors[-1] for part in parts), (
            "gemma4",
            case,
            result.stderr,
        )


def q4_1(rows, columns, seed):
    """A Q4_1 tensor of rows x columns: its bytes (an F16 scale d, an F16
    offset m and 16 bytes of 4-bit codes q a block, values 0-15 in the low
    nibbles) and its values, d q + m."""
    raw, values = bytearray(), []
    for row in range(rows):
        for block in range(columns // 32):
            d, m = (
                struct.unpack("<e", struct.pack("<e", x))[0]
                for x in (
                    0.0117 * (1 + (row + block + seed) % 5),
                    -0.07 * ((row + seed) % 3),
                )
            )
            codes = [(row * 13 + block * 5 + i * 3 + seed) % 16 for i in range(32)]
            raw += struct.pack("<ee", d, m)
            raw += bytes(codes[i] | codes[16 + i] << 4 for i in range(16))
            values.extend(d * q + m for q in codes)
    return bytes(raw), values


def q4_1_planes(raw, rows, columns):
    """A Q4_1 tensor's sections in a GGUF image: its descriptor (ggml type 3,
    rows, columns, 16 plane0 and 0 plane1 bytes a block, 4 meta bytes a block
    of one group, then the planes' totals), plane0 [rows / 64][G][64] of four
    words a block, word c holding slots 8c..8c+7, slot 8c + i at bit 16 (i %
    2) + 4 (i / 2), the codes at their slots (quant_slot), and meta
    [rows / 64][G][64] of each block's d and m, the source's bytes."""
    groups = columns // 32
    plane0, meta = bytearray(rows * groups * 16), bytearray(rows * groups * 4)
    for row in range(rows):
        for group in range(groups):
            block = raw[(row * groups + group) * 20 :][:20]
            record = ((row // 64) * groups + group) * 64 + row % 64
            slots = [0] * 32
            for i in range(16):
                slots[quant_slot(i)] = block[4 + i] & 15
                slots[quant_slot(16 + i)] = block[4 + i] >> 4
            for c in range(4):
                word = sum(
                    slots[8 * c + i] << ((i & 1) * 16 + 4 * (i >> 1)) for i in range(8)
                )
                plane0[record * 16 + 4 * c : record * 16 + 4 * c + 4] = struct.pack(
                    "<I", word
                )
            meta[record * 4 : record * 4 + 4] = block[:4]
    descriptor = struct.pack("<7I", 3, rows, columns, 16, 0, 4, 1)
    descriptor += bytes(4) + struct.pack("<3Q", len(plane0), 0, len(meta))
    return [descriptor, bytes(plane0), bytes(meta)]


# A tiny Muse Glimmer 1.5 tower: depth 2, width 64 (two heads of 32), 2x2
# patches of two frames (24 values, stored 32 wide), an MLP of 128, a 2x2
# position grid, a merged width of 256, a projector of 64 and a text width
# of 64 (muse_layout in vision_preparation_test.cpp). Its blocks' matrices
# are the published mmproj's types: q, k, attention output and MLP up Q4_1,
# v and MLP down Q8_0; its projector BF16, the rest F32.
MUSE_HIDDEN, MUSE_FFN, MUSE_MERGED, MUSE_PROJECTOR = 64, 128, 256, 64
MUSE_TYPES = {
    "attn_q": "Q4_1",
    "attn_k": "Q4_1",
    "attn_v": "Q8_0",
    "attn_out": "Q4_1",
    "ffn_up": "Q4_1",
    "ffn_down": "Q8_0",
}


def muse_checkpoint(root, tensors, prefix, case):
    """Encode the same tiny tower in checkpoint order. The oracle still
    uses the original two frames, adjacent Q/K pairs and GGUF blocks."""
    tower = prefix + "vision_tower."
    out = {}
    patch = tower + "patch_embedder.patch_embedding.weight"
    frames = [tensors["v.patch_embd.weight" + s][2] for s in ("", ".1")]
    stride = len(frames[0]) // MUSE_HIDDEN
    out[patch] = (
        [MUSE_HIDDEN, 24],
        "BF16",
        b"".join(
            frame[i : i + stride]
            for i in range(0, len(frames[0]), stride)
            for frame in frames
        ),
    )
    names = {
        "v.position_embd": tower + "patch_embedder.position_embedding_table",
        "v.pre_ln": tower + "ln_pre",
        "v.post_ln": tower + "ln_post",
        "mm.0": prefix + "vision_adapter.fc1",
        "mm.1": prefix + "vision_adapter.fc2",
        "mm.2": prefix + "vision_projection",
    }
    for layer in range(2):
        for gguf, module in (
            ("ln1", "norm1"),
            ("ln2", "norm2"),
            ("attn_q", "attn.q_proj"),
            ("attn_k", "attn.k_proj"),
            ("attn_v", "attn.v_proj"),
            ("attn_out", "attn.proj"),
            ("ffn_up", "mlp.fc1"),
            ("ffn_down", "mlp.fc2"),
        ):
            names[f"v.blk.{layer}.{gguf}"] = f"{tower}layers.{layer}.{module}"
    for source, (shape, dtype, raw) in tensors.items():
        if source.startswith("v.patch_embd"):
            continue
        stem, suffix = source.rsplit(".", 1)
        name = names[stem] + "." + suffix
        if stem.endswith(("attn_q", "attn_k")):
            stride = len(raw) // MUSE_HIDDEN
            raw = b"".join(
                raw[i * stride : (i + 1) * stride]
                for head in range(0, MUSE_HIDDEN, 32)
                for parity in (0, 1)
                for i in range(head + parity, head + 32, 2)
            )
        if dtype == "BF16":
            out[name] = (shape[::-1], dtype, raw)
            continue
        cols, rows = shape
        size = 20 if dtype == "Q4_1" else 34
        blocks = [raw[i : i + size] for i in range(0, len(raw), size)]
        groups = [rows, cols // 32]
        out[name + "_scale"] = (groups, "F16", b"".join(b[:2] for b in blocks))
        if dtype == "Q8_0":
            out[name] = ([rows, cols], "I8", b"".join(b[2:] for b in blocks))
        else:
            out[name + "_min"] = (groups, "F16", b"".join(b[2:4] for b in blocks))
            codes = [
                (x >> shift) & 15 for b in blocks for shift in (0, 4) for x in b[4:]
            ]
            packed = bytes(a | b << 4 for a, b in zip(codes[::2], codes[1::2]))
            out[name + "_packed"] = ([rows, cols // 2], "U8", packed)
    key = tower + "layers.1.attn.k_proj.weight"
    if case == "scale":
        shape, dtype, raw = out[key + "_scale"]
        out[key + "_scale"] = (shape[::-1], dtype, raw)
    if case == "minimum":
        del out[key + "_min"]
    if case == "mixed":
        shape, _, raw = out[key + "_packed"]
        out[key + "_packed"] = (shape, "I8", raw)
    if case == "extra":
        out[key.removesuffix("weight") + "scales"] = ([1], "BF16", bytes(2))
    if case == "namespace":
        out["model." + patch] = out[patch]
    if case == "frame":
        out[patch] = ([MUSE_HIDDEN, 12], "BF16", bytes(MUSE_HIDDEN * 24))
    write_safetensors(root / "model.safetensors", out)


def check_muse_checkpoints(binary, root):
    for source, case, refused in (
        ("bf16", None, ""),
        ("mlx", None, ""),
        ("int4", None, ""),
        ("int4", "scale", "k_proj.weight_scale"),
        ("int4", "minimum", "k_proj.weight_min"),
        ("int4", "mixed", "k_proj.weight_packed"),
        ("mlx", "extra", "k_proj.scales"),
        ("mlx", "namespace", "model.vision_tower"),
        ("bf16", "frame", "patch_embedding.weight"),
    ):
        directory = root / f"muse-{source}-{case}"
        directory.mkdir()
        muse_fixture(directory, case, source)
        result = subprocess.run(
            [
                binary,
                "muse-safetensors",
                str(directory),
                str(directory / "expected.bin"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == int(bool(refused)) and refused in result.stderr, (
            source,
            case,
            result.stderr,
        )


def muse_fixture(root, case=None, checkpoint=None):
    """Writes the tiny tower's source and the vision/model.bin it must
    prepare: its patch embedding's two frames interleaved per channel
    [channel, frame, row, column], q and k stacked into one Q4_1 matrix's
    planes, each other Q4_1 and Q8_0 matrix its own planes, and zero biases
    for the patch embedding and the projector."""
    tensors, sections = {}, []

    def add(name, shape, dtype, raw, values=None):
        tensors[name] = (shape, dtype, raw)
        return values

    def floats(name, rows, columns=1, dtype="F32"):
        if checkpoint:
            dtype = "BF16"
        index = len(tensors)
        values = [
            ((i * 7 + index * 11) % 255 - 127) / 64 for i in range(rows * columns)
        ]
        shape = [rows * columns] if columns == 1 else [columns, rows]
        return add(name, shape, dtype, encode(values, dtype), values)

    def section(values, rows, columns, stored_columns=None):
        out = []
        for row in range(rows):
            out.extend(values[row * columns : (row + 1) * columns])
            out.extend([0.0] * ((stored_columns or columns) - columns))
        sections.append(bf16_nearest(out))

    def quantized(name, rows, columns, dtype):
        if checkpoint in ("bf16", "mlx"):
            floats(name, rows, columns)
            return tensors[name][2]
        raw, _ = (q4_1 if dtype == "Q4_1" else q8_0)(rows, columns, len(tensors))
        add(name, [columns, rows], dtype, raw)
        return raw

    def planes(raw, rows, columns, dtype):
        if checkpoint in ("bf16", "mlx"):
            sections.append(raw)
            return
        sections.extend(
            (q4_1_planes if dtype == "Q4_1" else q8_planes)(raw, rows, columns)
        )

    def norm(name):
        section(floats(name + ".weight", MUSE_HIDDEN), MUSE_HIDDEN, 1)
        section(floats(name + ".bias", MUSE_HIDDEN), MUSE_HIDDEN, 1)

    # The two frames [output][channel][row][column], interleaved per channel.
    frames = [
        floats(f"v.patch_embd.weight{suffix}", MUSE_HIDDEN, 12) for suffix in ("", ".1")
    ]
    for suffix in ("", ".1"):
        name = "v.patch_embd.weight" + suffix
        tensors[name] = ([2, 2, 3, MUSE_HIDDEN],) + tensors[name][1:]
    patch = [
        frames[frame][row * 12 + channel * 4 + pixel]
        for row in range(MUSE_HIDDEN)
        for channel in range(3)
        for frame in range(2)
        for pixel in range(4)
    ]
    section(patch, MUSE_HIDDEN, 24, 32)
    section([0.0] * MUSE_HIDDEN, MUSE_HIDDEN, 1)
    section(floats("v.position_embd.weight", 4, MUSE_HIDDEN), 4, MUSE_HIDDEN)
    norm("v.pre_ln")
    for layer in range(2):
        g = f"v.blk.{layer}."
        norm(g + "ln1")
        types = dict(MUSE_TYPES)
        if not checkpoint and case == "mixed" and layer == 0:
            types["attn_k"] = "Q8_0"
        raws = [
            quantized(g + p + ".weight", MUSE_HIDDEN, MUSE_HIDDEN, types[p])
            for p in ("attn_q", "attn_k")
        ]
        if types["attn_k"] == "Q4_1":
            planes(b"".join(raws), 2 * MUSE_HIDDEN, MUSE_HIDDEN, "Q4_1")
        biases = floats(g + "attn_q.bias", MUSE_HIDDEN) + floats(
            g + "attn_k.bias", MUSE_HIDDEN
        )
        section(biases, 2 * MUSE_HIDDEN, 1)
        for part, rows, columns in (
            ("attn_v", MUSE_HIDDEN, MUSE_HIDDEN),
            ("attn_out", MUSE_HIDDEN, MUSE_HIDDEN),
            ("ffn_up", MUSE_FFN, MUSE_HIDDEN),
            ("ffn_down", MUSE_HIDDEN, MUSE_FFN),
        ):
            if part == "ffn_up":
                norm(g + "ln2")
            planes(
                quantized(g + part + ".weight", rows, columns, types[part]),
                rows,
                columns,
                types[part],
            )
            if case == "bias" and layer == 0 and part == "attn_out":
                raw, _ = q4_1(1, rows, len(tensors))
                add(g + part + ".bias", [rows], "Q4_1", raw)
            else:
                section(floats(g + part + ".bias", rows), rows, 1)
    norm("v.post_ln")
    for index, (rows, columns) in enumerate(
        (
            (MUSE_PROJECTOR, MUSE_MERGED),
            (MUSE_PROJECTOR, MUSE_PROJECTOR),
            (MUSE_HIDDEN, MUSE_PROJECTOR),
        )
    ):
        section(floats(f"mm.{index}.weight", rows, columns, "BF16"), rows, columns)
        section([0.0] * rows, rows, 1)
    (root / "expected.bin").write_bytes(weight_file("MDFV0001", 2, 0, sections))
    if checkpoint:
        muse_checkpoint(root, tensors, "" if checkpoint == "mlx" else "model.", case)
        return
    metadata = {
        "general.architecture": "clip",
        "clip.vision.projector_type": "muse-glimmer-1.5",
        "clip.vision.projection_dim": MUSE_HIDDEN,
        "clip.vision.image_size": 8,
        "clip.vision.patch_size": 2,
        "clip.vision.embedding_length": MUSE_HIDDEN,
        "clip.vision.feed_forward_length": MUSE_FFN,
        "clip.vision.block_count": 2,
        "clip.vision.attention.head_count": 2,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.attention.layer_norm_epsilon": 1e-5,
        "clip.vision.image_mean": [0.5] * 3,
        "clip.vision.image_std": [0.5] * 3,
        "clip.use_gelu": True,
    }
    if case == "projector":
        metadata["clip.vision.projector_type"] = "muse-glimmer"
    if case == "gelu":
        metadata["clip.use_gelu"] = False
    if case == "no-gelu":
        del metadata["clip.use_gelu"]
    if case == "unused":
        add("v.blk.0.attn_qkv.weight", [MUSE_HIDDEN], "F32", bytes(4 * MUSE_HIDDEN))
    gguf_tensors = [
        (name, shape, {**GGML_TYPES, "Q4_1": 3}[dtype], raw)
        for name, (shape, dtype, raw) in tensors.items()
    ]
    write_gguf(root / "mmproj.gguf", metadata, gguf_tensors)


def check_muse(binary, root):
    """The tiny Muse Glimmer tower prepares as its oracle from its mmproj, and
    each invalid one is refused naming what is wrong."""
    directory = root / "muse"
    directory.mkdir()
    muse_fixture(directory)
    command = [binary, "muse-gguf", str(directory), str(directory / "expected.bin")]
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, ("muse", result.stderr)
    # A converter that leaves clip.use_gelu out: the projector type fixes it.
    directory = root / "muse-no-gelu"
    directory.mkdir()
    muse_fixture(directory, "no-gelu")
    command = [binary, "muse-gguf", str(directory), str(directory / "expected.bin")]
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, ("muse", "no-gelu", result.stderr)
    rejected = {
        "projector": ("unsupported vision GGUF architecture",),
        "gelu": ("clip.use_gelu",),
        "unused": ("v.blk.0.attn_qkv.weight", "{}", "does not use"),
        "bias": ("v.blk.0.attn_out.bias", "{}", "blocks of 32"),
        "mixed": ("v.blk.0.attn_q.weight", "{}", "is Q4_1", "planes"),
    }
    for case, parts in rejected.items():
        directory = root / f"muse-{case}"
        directory.mkdir()
        muse_fixture(directory, case)
        command = [binary, "muse-gguf", str(directory), str(directory / "expected.bin")]
        result = subprocess.run(command, text=True, capture_output=True)
        errors = result.stderr.strip().splitlines()
        assert result.returncode == 1 and errors, ("muse", case, result.stderr)
        named = [part.format(directory / "mmproj.gguf") for part in parts]
        assert all(part in errors[-1] for part in named), (
            "muse",
            case,
            named,
            result.stderr,
        )


def quantized_scales(source):
    scales = (
        "scales" if source in ("mlx", "mlx-community", "mlx-lm") else "weight_scale"
    )
    return TOWER[source] + "blocks.0.attn.qkv." + scales


def prepare(binary, directory, source):
    # Every safetensors naming is the loader's safetensors source.
    loader = "gguf" if source == "gguf" else "safetensors"
    command = [binary, loader, str(directory), str(directory / "expected.bin")]
    return subprocess.run(command, text=True, capture_output=True)


def main():
    binary = str(Path(sys.argv[1]).resolve())
    # Every fixture prepares the same file: the values do not depend on the
    # source format or the dtypes.
    golden = json.loads(Path(sys.argv[2]).read_text())["vision_image"]
    with tempfile.TemporaryDirectory(prefix="splash-vision-preparation-") as temp:
        root = Path(temp)
        for source in ("mlx", "transformers", "mlx-community", "mlx-lm", "gguf"):
            safetensors = source in TOWER
            file = VISION_SHARD if safetensors else "mmproj.gguf"
            # Every tensor as BF16, F16 and F32; BF16 is copied and exact F32
            # or F16 values become their BF16 bits.
            for shift in range(3):
                directory = root / f"{source}-{shift}"
                directory.mkdir()
                fixture(directory, source, shift)
                result = prepare(binary, directory, source)
                assert result.returncode == 0, (source, shift, result.stderr)
                digest = result.stdout.split()[0]
                assert digest == golden, (source, shift, digest)
            patch = (
                TOWER[source] + "patch_embed.proj.weight"
                if safetensors
                else "v.patch_embd.weight"
            )
            merger = (
                TOWER[source] + "merger.linear_fc1.weight"
                if safetensors
                else "mm.0.weight"
            )
            dtype = "F64" if safetensors else "Q4_0"
            # What each refusal names: the tensor or key, the kind of problem
            # and, as "{}", the source file.
            inexact = (patch, "{}", "BF16")
            # The patch embedding is F32 with shift 2 and F16 with shift 1.
            rejected = {
                ("inexact-f32", 2): inexact,
                ("inexact-f16", 1): inexact,
                ("shape", 0): (patch, "shape"),
                ("dtype", 0): (merger, "{}", dtype),
            }
            if safetensors:
                rejected[("quantized", 0)] = (
                    "quantized",
                    quantized_scales(source),
                    "{}",
                )
                rejected[("quantized-fp8", 0)] = (
                    "quantized",
                    TOWER[source] + "blocks.0.attn.qkv.weight_scale_inv",
                    "{}",
                )
            else:
                rejected |= {
                    ("epsilon", 0): ("epsilon",),
                    ("deepstack", 0): ("deepstack", "unsupported"),
                    ("no-deepstack", 0): ("clip.vision.is_deepstack_layers",),
                    ("unused", 0): ("v.deepstack.0.fc1.weight", "{}", "does not use"),
                }
            for (case, shift), parts in rejected.items():
                directory = root / f"{source}-{case}"
                directory.mkdir()
                fixture(directory, source, shift, case)
                result = prepare(binary, directory, source)
                errors = result.stderr.strip().splitlines()
                assert result.returncode == 1 and errors, (source, case, result.stderr)
                named = [part.format(directory / file) for part in parts]
                assert all(part in errors[-1] for part in named), (
                    source,
                    case,
                    named,
                    result.stderr,
                )

        directory = root / "padding"
        directory.mkdir()
        result = subprocess.run(
            [binary, "padding", str(directory)], text=True, capture_output=True
        )
        assert result.returncode == 0, result.stderr
        check_inkling(binary, root)
        check_muse(binary, root)
        check_muse_checkpoints(binary, root)
        check_gemma4(binary, root)
        print(
            "Vision layouts from MLX, transformers, mlx-community's Qwen4, MLX-LM and "
            "GGUF, exact BF16 conversion, "
            "rejected sources and zero padding, Inkling's tower from an mmproj "
            "with Q8_0 matrices and from its release's and transformers' "
            "checkpoints and oMLX's and an nvfp4 conversion's under vision_tower, "
            "Muse Glimmer's from GGUF, BF16, MLX and packed INT4, "
            "and Gemma 4's tower with its 6-bit projector dequantized to BF16. PASS"
        )


if __name__ == "__main__":
    main()
