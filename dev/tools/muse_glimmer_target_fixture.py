#!/usr/bin/env python3
"""Writes the expected values of Muse Glimmer's target's engine test."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dev.tools.muse_glimmer_reference import MuseGlimmerModel, forward

# kSampledRows of muse_glimmer_target_test.mm.
ROWS = (0, 1, 31, 32, 1023, 1024, 2046, 2047, 2048, 2049, 2080, 3071)
# Its kLogitRows, before the row of the first token after the prompt.
LOGIT_ROWS = (0, 1, 32, 999, 2047, 3071)
COMMANDS = (
    "build/engine-tests/muse-glimmer-target build/splash.metallib --write-fixture DIR",
    "python -m dev.tools.muse_glimmer_target_fixture DIR dev/tests/fixtures/muse-glimmer-target",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "fixture", type=Path, help="the directory the test's --write-fixture wrote"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    gguf_path = args.fixture / "target" / "muse-glimmer-fixture.gguf"
    model = MuseGlimmerModel(gguf_path)
    prompt = np.fromfile(args.fixture / "prompt.u32", dtype="<u4").astype(np.int64)
    if len(prompt) != ROWS[-1] + 1:
        raise ValueError(f"the prompt holds {len(prompt)} ids, not {ROWS[-1] + 1}")
    last = forward(model, prompt).logits[-1]
    first_token = int(last.argmax())
    margin = float(last[first_token] - np.partition(last, -2)[-2])
    layers = model.layout.layers
    result = forward(model, np.append(prompt, first_token), range(layers))
    if int(result.logits[len(prompt) - 1].argmax()) != first_token:
        raise ValueError("the prompt selects another token before its first token")
    outputs = result.residuals[:, 1, list(ROWS), :].astype("<f4")
    logit_rows = [*LOGIT_ROWS, len(prompt)]
    logits = result.logits[logit_rows].astype("<f4")
    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / "expected.f32", "wb") as file:
        file.write(outputs.tobytes())
        file.write(logits.tobytes())
    description = {
        "fixture_sha256": hashlib.sha256(gguf_path.read_bytes()).hexdigest(),
        "reference": "dev/tools/muse_glimmer_reference.py, fp32",
        "layers": layers,
        "rows": list(ROWS),
        "hidden": int(outputs.shape[-1]),
        "tokens": int(logits.shape[-1]),
        "logit_rows": logit_rows,
        "first_token": first_token,
        "first_token_margin": round(margin, 4),
        "layout": "fp32 [layers][rows][hidden] outputs, then fp32 [logit rows][tokens] logits",
        "regenerate": list(COMMANDS),
    }
    (args.output / "expected.json").write_text(json.dumps(description, indent=2) + "\n")
    print(
        f"{args.output / 'expected.f32'}: {outputs.nbytes + logits.nbytes} bytes;"
        f" the first token is {first_token}, {margin:.3f} ahead"
    )


if __name__ == "__main__":
    main()
