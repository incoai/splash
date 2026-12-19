"""Write a random Muse Glimmer 1.5 mmproj: the published projector's header and
tensor table (meta-models/Muse-Glimmer-1.5-30B-GGUF's
mmproj-Muse-Glimmer-1.5-30B-INT4.gguf, as dev/tests/install/
test_gguf_muse_glimmer_vision.py transcribes it) over random values, its
blocks' matrices quantized to the same Q4_1 and Q8_0, its other tensors BF16
or F32 values that BF16 holds, as the release's converter widened them. It
stands in for the release's on a Mac without it, for
muse_glimmer_vision_metal_test's whole tower against the reference
(dev/tools/vision_reference.py), and is written a tensor at a time.

    python dev/tests/engine/muse_glimmer_mmproj.py OUT_DIR [--seed N]

writes OUT_DIR/vision/mmproj.gguf and OUT_DIR/config.json, the vision
config the installer derives of it, which the reference reads.
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, quants

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dev.tests import fixture_files  # noqa: E402
from dev.tests.install import test_gguf_muse_glimmer_vision as published  # noqa: E402
from install import gguf as install_gguf  # noqa: E402

TYPES = {
    0: GGMLQuantizationType.F32,
    3: GGMLQuantizationType.Q4_1,
    8: GGMLQuantizationType.Q8_0,
    30: GGMLQuantizationType.BF16,
}
# The scale of each matrix's values over one of a unit row: the residual
# stream's outputs smaller, so 50 blocks keep it near the size the
# LayerNorms see.
OUTPUT_SCALE = {"attn_out.weight": 0.3, "ffn_down.weight": 0.3}


def values(name, shape, rng):
    """Random values of a tensor of `shape` (GGUF order, row length first),
    row-major in the reversed shape."""
    rows = shape[::-1]
    if (
        name.endswith("ln1.weight")
        or name.endswith("ln2.weight")
        or name.endswith("_ln.weight")
    ):
        return 1.0 + rng.standard_normal(rows) * 0.1
    if name.endswith(".bias"):
        return rng.standard_normal(rows) * 0.05
    if name == "v.position_embd.weight":
        return rng.standard_normal(rows) * 0.5
    scale = OUTPUT_SCALE.get(name.split(".", 3)[-1], 1.0) / math.sqrt(shape[0])
    if name.startswith("v.patch_embd"):
        scale = 1.0 / math.sqrt(2 * 3 * shape[0] * shape[1])
    return rng.standard_normal(rows) * scale


def stored_bytes(count, kind):
    """The bytes a tensor of `count` values of `kind` stores."""
    if kind in (GGMLQuantizationType.Q4_1, GGMLQuantizationType.Q8_0):
        block, size = quants.GGML_QUANT_SIZES[kind]
        return count // block * size
    return count * (2 if kind == GGMLQuantizationType.BF16 else 4)


def encode(data, kind):
    """The bytes a tensor of `kind` stores of these values: F32 and BF16 of
    their BF16 values (the top half of their fp32 bits), a quantized type's
    blocks of their rows."""
    if kind in (GGMLQuantizationType.Q4_1, GGMLQuantizationType.Q8_0):
        return quants.quantize(data.astype(np.float32), kind).tobytes()
    bits = data.astype(np.float32).view(np.uint32) & 0xFFFF0000
    if kind == GGMLQuantizationType.BF16:
        return (bits >> 16).astype("<u2").tobytes()
    return bits.view("<f4").tobytes()


def write(out: Path, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    metadata = published.metadata()
    table = [(name, shape, TYPES[kind]) for name, shape, kind, _ in published.tensors()]
    sizes = [stored_bytes(math.prod(shape), kind) for _, shape, kind in table]
    align = fixture_files.GGUF_ALIGNMENT
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(table), len(metadata)))
    for key, value in metadata.items():
        kind, encoded = fixture_files._gguf_value(value)
        header += fixture_files._gguf_string(key) + struct.pack("<I", kind) + encoded
    offset = 0
    for (name, shape, kind), size in zip(table, sizes, strict=True):
        header += fixture_files._gguf_string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *shape) + struct.pack(
            "<IQ", int(kind), offset
        )
        offset += size + (-size % align)
    header += bytes(-len(header) % align)
    path = out / "vision" / "mmproj.gguf"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(header)
        for (name, shape, kind), size in zip(table, sizes, strict=True):
            data = encode(values(name, shape, rng), kind)
            assert len(data) == size, name
            file.write(data + bytes(-size % align))
    vision = install_gguf.Metadata(path, tensors=True)
    config = {
        "text_config": {"hidden_size": metadata["clip.vision.projection_dim"]},
        "vision_config": install_gguf.vision_config(vision),
        **install_gguf.projector_config(vision),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(write(args.output, args.seed))
