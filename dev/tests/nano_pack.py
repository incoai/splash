"""A NemoChonk Nano GGUF of the real geometry with synthetic weights, for the
engine tests that need the whole target (resident-disk, hybrid-text's
NANO_DIRECTORY): python -m dev.tests.nano_pack ROOT writes ROOT/target.

The file is sparse: of each matrix only its first rows hold noise, and of the
token table and the head the rows of the tokens tests use, so it takes about
100 MB of the disk and the trunk's Q4_K size in memory. Routed experts are
zeros. Its text means nothing; its states and K/V are not zero."""

from __future__ import annotations

import fcntl
import json
import os
import random
import struct
import sys
from pathlib import Path

from dev.tests.fixture_files import GGUF_ALIGNMENT, write_gguf
from dev.tests.install.test_gguf_nemochonk import (
    SPARSE_BLOCKS,
    nemochonk_metadata,
    nemochonk_mtp_tensors,
    nemochonk_target_tensors,
)
from dev.tests.installer_fixtures import GGML

ROWS = 64
TOKENS = range(1000, 3200)
# Values and bytes of a block of each type.
BLOCKS = {
    GGML["F32"]: (1, 4),
    GGML["Q8_0"]: (32, 34),
    GGML["Q4_K"]: (256, 144),
    GGML["MXFP4"]: (32, 17),
}


def _type(name, kind):
    """Sparse attention's keys, values and index keys take no Q4_K rows, nor
    does the head the drafts' proxy is packed from."""
    if name == "output.weight":
        return GGML["Q8_0"]
    parts = name.split(".")
    sparse = parts[0] == "blk" and int(parts[1]) in SPARSE_BLOCKS | {40}
    if (
        sparse
        and kind == GGML["Q4_K"]
        and name.endswith((".attn_k.weight", ".attn_v.weight"))
    ):
        return GGML["Q8_0"]
    return kind


def _noise(kind, values, rng):
    if kind == GGML["F32"]:
        return struct.pack(f"<{values}f", *(rng.gauss(0, 0.02) for _ in range(values)))
    if kind == GGML["Q8_0"]:
        return b"".join(
            struct.pack("<e", 3e-4) + rng.randbytes(32) for _ in range(values // 32)
        )
    return b"".join(
        struct.pack("<ee", 1.5e-4, 1.1e-3) + rng.randbytes(140)
        for _ in range(values // 256)
    )


def _values(name, extents, kind, rng):
    """(offset, bytes) of what the tensor holds beside zeros."""
    row = extents[0]
    count = 1
    for extent in extents:
        count *= extent
    if name.endswith("ssm_a.weight"):
        return 0, struct.pack(f"<{count}f", *(-0.05 * (i + 1) for i in range(count)))
    if ".hc_" in name or name.startswith("hc_"):
        value = 0.95 if name.endswith("_mix.weight") else 0.5
        return 0, struct.pack(f"<{count}f", *[value] * count)
    if "norm" in name and name.endswith(".weight"):
        return 0, struct.pack(f"<{count}f", *[1.0] * count)
    if name.endswith("_exps.weight") or name.endswith(".bias"):
        return 0, b""
    if name in ("token_embd.weight", "output.weight"):
        width, size = BLOCKS[kind]
        return TOKENS.start * (row // width) * size, _noise(
            kind, row * len(TOKENS), rng
        )
    return 0, _noise(kind, min(count, row * ROWS), rng)


def _punch(file, begin, end):
    """Gives back the whole pages of [begin, end), which APFS allocates under
    a write past the end of a file (F_PUNCHHOLE)."""
    page = 16384
    begin += -begin % page
    end -= end % page
    if begin < end:
        fcntl.fcntl(file, 99, struct.pack("=IIqq", 0, 0, begin, end - begin))


def write(root: Path, seed=1):
    """Writes the pack; another seed is another model of the same layout."""
    rng = random.Random(seed)
    tensors = [
        (name, extents, _type(name, kind))
        for name, extents, kind in nemochonk_target_tensors("Q4_K")
        + nemochonk_mtp_tensors("Q4_K")
    ]
    (root / "target").mkdir(parents=True, exist_ok=True)
    path = root / "target" / "nano-synthetic.gguf"
    # The table's offsets follow from data write_gguf would hold in memory, so
    # it writes a table of zero offsets, whose entries end with them.
    write_gguf(path, nemochonk_metadata(mtp_layers=1), [(*t, b"") for t in tensors])
    header = bytearray(path.read_bytes())
    offsets, end = [], 0
    for _, extents, kind in tensors:
        width, size = BLOCKS[kind]
        count = 1
        for extent in extents:
            count *= extent
        offsets.append(end)
        end += count // width * size
        end += -end % GGUF_ALIGNMENT
    at = len(header)
    for (name, extents, _), offset in zip(
        reversed(tensors), reversed(offsets), strict=True
    ):
        header[at - 8 : at] = struct.pack("<Q", offset)
        at -= 8 + 4 + 8 * len(extents) + 4 + len(name) + 8
    header.extend(bytes(-len(header) % GGUF_ALIGNMENT))
    with path.open("wb", buffering=0) as file:
        file.write(header)
        held = len(header)
        for (name, extents, kind), offset in zip(tensors, offsets, strict=True):
            skip, data = _values(name, extents, kind, rng)
            if data:
                start = len(header) + offset + skip
                file.seek(start)
                file.write(data)
                _punch(file, held, start)
                held = start + len(data)
        file.truncate(len(header) + end)
        _punch(file, held, len(header) + end)
    (root / "config.json").write_text(json.dumps({"model_type": "nemochonk"}))
    return path


if __name__ == "__main__":
    written = write(Path(sys.argv[1]))
    print(written, os.stat(written).st_blocks * 512 >> 20, "MiB on disk")
