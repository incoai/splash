#!/usr/bin/env python3
"""Gemma 4's vision tower on Metal against its fp32 reference, for a window
in which the GPU is free (the production queues paused): it runs Metal.

What it does, in order:
 1. builds build/engine-tests/gemma4-vision-metal and build/splash.metallib
    (make, nice -n 19), unless --no-build;
 2. writes a fixture in a temporary directory: a random-weight checkpoint of
    the tower's full width (1152, 16 heads of 72, MLP 4304, 10240-row position
    tables) but --depth blocks (default 2), BF16, and its projector into
    --text-hidden (default 2816) as MLX affine 6-bit codes in groups of 64;
    the pixels server/images.py prepare_gemma4 makes of a fixture image at
    each --budget (default 70 and 280); the reference's embeddings
    (vision_reference.encode_gemma4, the projector dequantized and rounded to
    BF16 as preparation stores it) and a control's (its position tables'
    axes swapped);
 3. runs gemma4-vision-metal on each: the checkpoint bound, prepared and read
    as a start does (VisionLoader, writeVision, readGemma4Vision), the image
    encoded on the GPU, and its embeddings compared with the reference's:
    every token's cosine at least --min-cosine and the relative RMS at most
    --max-relative-rms; the control must fall outside them.
It loads no real checkpoint. Its log is logfmt, to stderr and --log.

    .venv/bin/python dev/tools/gemma4_vision_gpu_window.py --paused [--log FILE]

--paused states that the queues are paused; without it the tool refuses.
"""

import argparse
import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dev.tests.fixture_files import write_safetensors  # noqa: E402
from dev.tools import vision_reference as ref  # noqa: E402

TOOL_REV = 1
BINARY = ROOT / "build/engine-tests/gemma4-vision-metal"
METALLIB = ROOT / "build/splash.metallib"
BITS, GROUP = 6, 64


def log(stream, event, **fields):
    line = " ".join(
        [f"ts={time.time():.3f}", f"event={event}"]
        + [f"{key}={value}" for key, value in fields.items()]
    )
    print(line, file=sys.stderr)
    if stream:
        stream.write(line + "\n")
        stream.flush()


def bf16_bytes(values: np.ndarray) -> bytes:
    """values (already BF16, ref.round_bf16) as BF16 bytes."""
    return (values.astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()


def checkpoint(directory: Path, layout: ref.Gemma4Layout, seed: int):
    """A random tower and 6-bit projector as mlx-vlm's conversions name
    them, in one shard."""
    rng = np.random.default_rng(seed)
    tensors = {}
    head = layout.hidden // layout.heads
    shapes = {
        "vision_tower.patch_embedder.input_proj.weight": (layout.hidden, 768),
        "vision_tower.patch_embedder.position_embedding_table": (
            2,
            layout.position_table,
            layout.hidden,
        ),
        "vision_tower.std_bias": (layout.hidden,),
        "vision_tower.std_scale": (layout.hidden,),
    }
    for block in range(layout.depth):
        p = f"vision_tower.encoder.layers.{block}."
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[f"{p}self_attn.{name}.linear.weight"] = (
                layout.hidden,
                layout.hidden,
            )
        shapes[p + "self_attn.q_norm.weight"] = (head,)
        shapes[p + "self_attn.k_norm.weight"] = (head,)
        for name in ("gate_proj", "up_proj"):
            shapes[f"{p}mlp.{name}.linear.weight"] = (
                layout.intermediate,
                layout.hidden,
            )
        shapes[p + "mlp.down_proj.linear.weight"] = (layout.hidden, layout.intermediate)
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            shapes[f"{p}{name}.weight"] = (layout.hidden,)
    for name, shape in shapes.items():
        if name.endswith(("norm.weight", "std_scale")):
            values = 1.0 + 0.1 * rng.standard_normal(shape)
        elif "position" in name:
            values = 0.5 * rng.standard_normal(shape)
        else:
            values = 0.05 * rng.standard_normal(shape)
        tensors[name] = (list(shape), "BF16", bf16_bytes(ref.round_bf16(values)))
    rows, groups = layout.out_hidden, layout.hidden // GROUP
    codes = rng.integers(0, 1 << BITS, (rows, layout.hidden))
    words = bytearray()
    for row in codes:
        stream = sum(int(code) << (column * BITS) for column, code in enumerate(row))
        words += stream.to_bytes(layout.hidden * BITS // 8, "little")
    scales = ref.round_bf16(0.002 * (1 + rng.random((rows, groups))))
    biases = ref.round_bf16(-0.06 * (1 + 0.1 * rng.standard_normal((rows, groups))))
    projector = ref.GEMMA4_PROJECTOR
    tensors[projector + ".weight"] = (
        [rows, layout.hidden * BITS // 32],
        "U32",
        bytes(words),
    )
    tensors[projector + ".scales"] = ([rows, groups], "BF16", bf16_bytes(scales))
    tensors[projector + ".biases"] = ([rows, groups], "BF16", bf16_bytes(biases))
    write_safetensors(directory / "model.safetensors", tensors)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--paused", action="store_true", help="the production queues are paused"
    )
    parser.add_argument("--log", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--text-hidden", type=int, default=2816)
    parser.add_argument("--budget", type=int, action="append")
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--max-relative-rms", type=float, default=2e-2)
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()
    if not args.paused:
        parser.error("runs Metal: pause the queues, then pass --paused")
    from PIL import Image

    from server import images

    stream = args.log.open("a") if args.log else None
    scratch = Path(tempfile.mkdtemp(prefix="splash-gemma4-vision-gpu-"))
    failures = 0
    try:
        log(
            stream,
            "phase_start",
            tool="gemma4_vision_gpu_window",
            tool_rev=TOOL_REV,
            seed=args.seed,
        )
        if not args.no_build:
            subprocess.run(
                ["nice", "-n", "19", "make", "-j2", str(METALLIB), str(BINARY)],
                cwd=ROOT,
                check=True,
            )
        layout = ref.Gemma4Layout(depth=args.depth, out_hidden=args.text_hidden)
        checkpoint(scratch, layout, args.seed)
        weights = ref.gemma4_weights(scratch, layout)
        table = "vision_tower.patch_embedder.position_embedding_table"
        swapped = {**weights, table: weights[table][::-1]}
        for budget in args.budget or [70, 280]:
            fixture = scratch / f"budget-{budget}"
            fixture.mkdir()
            (fixture / "model.safetensors").symlink_to(scratch / "model.safetensors")
            buffer = io.BytesIO()
            Image.fromarray(ref.fixture_image(517, 211)).save(buffer, "PNG")
            prepared = images.prepare_gemma4(buffer.getvalue(), soft_tokens=budget)
            pixels = np.frombuffer(prepared.pixels, np.uint8).reshape(
                prepared.grid_height * ref.PATCH, prepared.grid_width * ref.PATCH, 3
            )
            (fixture / "pixels.bin").write_bytes(prepared.pixels)
            log(
                stream,
                "progress",
                phase="reference",
                budget=budget,
                tokens=prepared.tokens,
            )
            expected = ref.encode_gemma4(layout, weights, pixels).astype("<f4")
            control = ref.encode_gemma4(layout, swapped, pixels).astype("<f4")
            (fixture / "expected.bin").write_bytes(expected.tobytes())
            (fixture / "control.bin").write_bytes(control.tobytes())
            (fixture / "fixture.json").write_text(
                json.dumps(
                    {
                        "depth": layout.depth,
                        "text_hidden": layout.out_hidden,
                        "grid_height": prepared.grid_height,
                        "grid_width": prepared.grid_width,
                        "min_cosine": args.min_cosine,
                        "max_relative_rms": args.max_relative_rms,
                    }
                )
            )
            result = subprocess.run(
                [str(BINARY), str(METALLIB), str(fixture)],
                text=True,
                capture_output=True,
            )
            measured = dict(
                field.split("=", 1)
                for line in result.stdout.splitlines()
                if "min_cos=" in line
                for field in line.split()[1:]
            )
            passed = result.returncode == 0
            log(
                stream,
                "result",
                tool_rev=TOOL_REV,
                budget=budget,
                passed=passed,
                **measured,
                stderr=json.dumps(result.stderr.strip()[-300:]),
            )
            failures += not passed
        log(stream, "phase_end", tool_rev=TOOL_REV, failures=failures)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        if stream:
            stream.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
