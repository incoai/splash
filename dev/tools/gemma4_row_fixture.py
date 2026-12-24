"""Rows of the Gemma 4 26B-A4B QAT Q4_0 GGUF dequantized by gguf-py, for gemma4-loader.

Writes one line per row: tensor, expert (-1 for a 2-D tensor), row (within the expert), the row's values, the
SHA-256 of its float32 little-endian bytes and its first four values. gemma4-loader reads the same rows through the
engine's image plan (gguf::planImages, readRepackRows) and the CPU GGUF reference (GgufFormatReference.hpp
rowValues) and holds them to these hashes: Q4_0's nibble order (element j in the low nibble of byte j, j + 16 in its
high one) and Q6_K's, and the fused ffn_gate_up_exps split into gate and up rows.

  python3 dev/tools/gemma4_row_fixture.py GGUF > dev/tests/fixtures/gemma4/rows.txt
It needs the gguf and numpy packages (pip install gguf numpy); it reads the header and the named rows.
"""

import hashlib
import sys

import gguf
import numpy as np

ROWS = [
    ("blk.0.attn_q.weight", -1, 0),
    ("blk.0.attn_q.weight", -1, 1),
    ("blk.0.attn_q.weight", -1, 4095),
    ("blk.5.attn_q.weight", -1, 8191),
    ("blk.5.attn_k.weight", -1, 1023),
    ("blk.0.attn_v.weight", -1, 2047),
    ("blk.29.attn_output.weight", -1, 2815),
    ("blk.0.ffn_down.weight", -1, 100),
    ("blk.0.ffn_gate_up_exps.weight", 3, 5),
    ("blk.0.ffn_gate_up_exps.weight", 3, 709),
    ("blk.17.ffn_gate_up_exps.weight", 127, 1407),
    ("blk.29.ffn_down_exps.weight", 127, 2815),
    ("blk.29.ffn_down_exps.weight", 0, 0),
    ("token_embd.weight", -1, 2),
    ("token_embd.weight", -1, 262143),
]


def main(path):
    reader = gguf.GGUFReader(path, "r")
    tensors = {t.name: t for t in reader.tensors}
    print(
        "# tensor expert row values sha256(float32 LE) first4 -- gguf-py dequantize, dev/tools/gemma4_row_fixture.py"
    )
    for name, expert, row in ROWS:
        t = tensors[name]
        raw = t.data[expert, row] if expert >= 0 else t.data[row]
        values = np.asarray(
            gguf.quants.dequantize(np.asarray(raw)[None], t.tensor_type), dtype="<f4"
        ).reshape(-1)
        digest = hashlib.sha256(values.tobytes()).hexdigest()
        first = " ".join(f"{v:.9g}" for v in values[:4])
        print(f"{name} {expert} {row} {values.size} {digest} {first}")


if __name__ == "__main__":
    main(sys.argv[1])
