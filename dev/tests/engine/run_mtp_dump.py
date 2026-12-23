"""Run mtp_dump_test and read the INT8 shard it leaves with dev/tools/mtp_shard.py:
the synthetic model's values, computed here apart from the C++ test, must come
back from every position's record."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dev.tools.mtp_shard import MtpShard  # noqa: E402

POSITIONS, HIDDEN, VOCABULARY = 70, 6, 50
SLIDING, FULL = 1, 2


def bfloat16(x):
    # The nearest bf16, ties to even, as the engine rounds a row.
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    bits = (bits + 0x7FFF + (bits >> 16 & 1)) >> 16
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def key(layer, position, head, dim):
    return (position * 3 + head * 5 + dim + layer) % 17 - 8


def value(layer, position, head, dim):
    return (position + head * 7 + dim * 2 + layer) % 19 - 9


def kv(layer, position, heads, dims, keys):
    code, scale = (key, 0.25) if keys else (value, 0.125)
    return [
        code(layer, position, h, d) * scale * (h + 1)
        for h in range(heads)
        for d in range(dims)
    ]


def main():
    binary = sys.argv[1]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "int8.mtpd"
        subprocess.run([binary, "--write", str(path)], check=True)
        shard = MtpShard.open(path)
        hidden = MtpShard.open(f"{path}.hidden")
    # The hidden-only shard: its listed positions' hidden rows alone.
    listed = [0, 5, 31, 32, 63, 69]
    assert hidden.complete and hidden.header["version"] == 2
    assert hidden.header["at"] == listed
    assert [f["name"] for f in hidden.header["fields"]] == ["hidden"]
    for p in listed:
        assert hidden.record(p) == {"hidden": [bfloat16(p + i / 8) for i in range(HIDDEN)]}, p
    assert shard.complete, "the shard is finished with every position"
    assert shard.header["tokens"] == [100 + p for p in range(POSITIONS)]
    assert shard.header["layers"] == {"sliding": SLIDING, "full": FULL}
    assert shard.header["kv_format"] == "int8"
    for p in range(POSITIONS):
        record = shard.record(p)
        assert record["hidden"] == [bfloat16(p + i / 8) for i in range(HIDDEN)], p
        assert record["sliding_keys"] == kv(SLIDING, p, 2, 8, True), p
        assert record["sliding_values"] == kv(SLIDING, p, 2, 8, False), p
        assert record["full_keys"] == kv(FULL, p, 1, 16, True), p
        assert record["full_values"] == kv(FULL, p, 1, 16, False), p
        logits = [float((t * 13 + p) % VOCABULARY) for t in range(VOCABULARY)]
        top = sorted(range(VOCABULARY), key=lambda t: (-logits[t], t))[:32]
        assert record["top_ids"] == top, p
        assert record["top_logits"] == [logits[t] for t in top], p
    print("run_mtp_dump: PASS")


if __name__ == "__main__":
    main()
