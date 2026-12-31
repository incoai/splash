#!/usr/bin/env python3
"""Writes the expected values of NemoChonk's target's engine test."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dev.tools.nemochonk_reference import NemoChonkModel, forward

# kSampledRows of nemochonk_target_test.mm: the ends of the prompt, of the tokens a row
# selects among whole, and of a delta block.
ROWS = (0, 1, 4, 5, 15, 16, 62, 63, 64, 65, 255, 256, 299)
# A tree row's parent where that is the prompt's last token.
ANCHOR = 0xFFFFFFFF
COMMANDS = (
    "build/engine-tests/nemochonk-target build/splash.metallib --write-fixture DIR",
    "python -m dev.tools.nemochonk_target_fixture DIR dev/tests/fixtures/nemochonk-target",
)


def paths(parents):
    """For each row that none follows, the rows from the prompt to it."""
    for leaf in sorted(set(range(len(parents))) - set(parents)):
        path = []
        while leaf != ANCHOR:
            path.append(leaf)
            leaf = parents[leaf]
        yield path[::-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "fixture",
        type=Path,
        help="the directory the test's --write-fixture wrote: target/*.gguf, "
        "prompt.u32 and tree.u32, a token and its parent's row for each row",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (path,) = (args.fixture / "target").glob("*.gguf")
    model = NemoChonkModel(path)
    prompt = np.fromfile(args.fixture / "prompt.u32", dtype="<u4").astype(np.int64)
    if len(prompt) != ROWS[-1] + 1:
        raise ValueError(f"the prompt holds {len(prompt)} ids, not {ROWS[-1] + 1}")
    tree = np.fromfile(args.fixture / "tree.u32", dtype="<u4").reshape(-1, 2)
    tokens, parents = tree[:, 0].astype(np.int64), tree[:, 1].tolist()
    head, blocks = model.layout.blocks, range(model.layout.blocks + 1)
    result = forward(model, prompt, blocks)
    outputs = np.array([result.captures[block][list(ROWS)] for block in blocks])
    ends = np.empty((len(tree), model.layout.hidden))
    for rows in paths(parents):
        path_result = forward(model, np.append(prompt, tokens[rows]), [head])
        ends[rows] = path_result.captures[head][len(prompt) :]
    args.output.mkdir(parents=True, exist_ok=True)
    parts = (outputs, result.logits[list(ROWS)], ends)
    values = b"".join(part.astype("<f4").tobytes() for part in parts)
    (args.output / "expected.f32").write_bytes(values)
    description = {
        "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "reference": "dev/tools/nemochonk_reference.py, fp32",
        "blocks": head,
        "rows": list(ROWS),
        "tree": tree.tolist(),
        "hidden": model.layout.hidden,
        "tokens": model.layout.vocabulary,
        "layout": "fp32 [blocks + 1][rows][hidden] rows each block's mixer reads and then "
        "the head, fp32 [rows][tokens] logits, then fp32 [tree rows][hidden] rows the "
        "head reads",
        "regenerate": list(COMMANDS),
    }
    (args.output / "expected.json").write_text(json.dumps(description, indent=2) + "\n")
    print(f"{args.output / 'expected.f32'}: {len(values)} bytes")


if __name__ == "__main__":
    main()
