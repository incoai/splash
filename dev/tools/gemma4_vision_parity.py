#!/usr/bin/env python3
"""Gemma 4's vision tower: Splash's fp32 reference (vision_reference.py
encode_gemma4, the specification its Metal encoder is graded against) against
mlx-vlm's (models/gemma4 VisionModel and embed_vision), both on the CPU, on a
tiny random-weight config (the checkpoint's 10240-row position tables) and
images both prepare at the budgets 70, 280 and 1120 soft tokens: mlx-vlm's
Gemma4ImageProcessor and Splash's server/images.py prepare_gemma4, whose pixels
must be the same bytes.

Two comparisons per image: `exact`, the projector dequantized from its 6-bit
codes as mlx-vlm computes it, within the fp32 bounds; and `bf16_projector`, the
projector rounded to BF16 as the engine's vision image stores it, within the
looser BF16_MIN_COSINE. Its numbers are a result only when its controls fail:
the reference with its position table's axes swapped, and with 1 % noise on
one block's o_proj.

Runs under a Python with mlx and mlx_vlm (oMLX's):

    PYTHONPATH=<oMLX site-packages>:. <oMLX python3.11> \\
        dev/tools/gemma4_vision_parity.py [--log FILE]

It loads no checkpoint, and runs no Metal: mlx's default device is the CPU.
The 1120 budget's 10080 patches take mlx-vlm's CPU attention to a peak
footprint near 15 GB (measured, /usr/bin/time -l) for about 25 s.
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dev.tools import vision_reference as ref  # noqa: E402

TOOL_REV = 4
# Fp32 against fp32: far above summation-order noise, far below a wrong
# weight's effect (the controls).
MAX_ABS_RATIO = 1e-4
MIN_COSINE = 0.999999
# The projector's BF16 rounding (2^-9 of a weight) alone.
BF16_MIN_COSINE = 0.99999

TINY = {
    "model_type": "gemma4_vision",
    "hidden_size": 128,
    "intermediate_size": 192,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 32,
    "global_head_dim": 32,
    "rms_norm_eps": 1e-6,
    "patch_size": 16,
    "pooling_kernel_size": 3,
    # The checkpoint's table rows, which the largest budget's sides need.
    "position_embedding_size": 10240,
    "default_output_length": 280,
    "standardize": True,
    "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
}
TEXT_HIDDEN = 256
# Soft-token budgets (images.GEMMA4_SOFT_TOKEN_CHOICES): the fewest, the
# default and the most; each image is scaled to fill its budget.
BUDGETS = (70, 280, 1120)
IMAGES = ((200, 300), (517, 211), (64, 64))
CONTROL = (280, "200x300")


def log(stream, event, **fields):
    line = " ".join(
        [f"ts={time.time():.3f}", f"event={event}"]
        + [f"{key}={value}" for key, value in fields.items()]
    )
    print(line, file=sys.stderr)
    if stream:
        stream.write(line + "\n")
        stream.flush()


def mlx_model(seed: int):
    """mlx-vlm's tower and projector with seeded random fp32 weights, the
    projector quantized 6-bit in groups of 64 as the checkpoint's."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_vlm.models.gemma4.config import VisionConfig
    from mlx_vlm.models.gemma4.gemma4 import MultimodalEmbedder
    from mlx_vlm.models.gemma4.vision import VisionModel

    rng = np.random.default_rng(seed)
    tower = VisionModel(VisionConfig(**TINY))
    embedder = MultimodalEmbedder(
        TINY["hidden_size"], TEXT_HIDDEN, TINY["rms_norm_eps"]
    )
    for module in (tower, embedder):
        params = []
        for name, value in tree_flatten(module.parameters()):
            if name.endswith(("norm.weight", "std_scale")):
                fresh = 1.0 + 0.1 * rng.standard_normal(value.shape)
            else:
                fresh = rng.standard_normal(value.shape) * (
                    0.5 if "position" in name else 0.05
                )
            params.append((name, mx.array(fresh.astype(np.float32))))
        module.update(tree_unflatten(params))
    nn.quantize(embedder, group_size=64, bits=6)
    return tower, embedder


def splash_weights(tower, embedder, bf16_projector: bool) -> dict:
    """The same weights by checkpoint name, the projector's from its codes
    (ref.dequantize_affine), rounded to BF16 as the engine's image stores it
    (ref.gemma4_weights) or exact."""
    from mlx.utils import tree_flatten

    weights = {
        "vision_tower." + name: np.array(value, np.float32)
        for name, value in tree_flatten(tower.parameters())
    }
    projection = embedder.embedding_projection
    matrix = ref.dequantize_affine(
        np.array(projection.weight),
        np.array(projection.scales, np.float32),
        np.array(projection.biases, np.float32),
        TINY["hidden_size"],
    )
    weights[ref.GEMMA4_PROJECTOR + ".weight"] = (
        ref.round_bf16(matrix) if bf16_projector else matrix
    )
    return weights


def compare(expected: np.ndarray, actual: np.ndarray) -> dict:
    expected = expected.astype(np.float64)
    actual = actual.astype(np.float64)
    cosine = (expected * actual).sum(-1) / (
        np.linalg.norm(expected, axis=-1) * np.linalg.norm(actual, axis=-1)
    )
    return {
        "tokens": expected.shape[0],
        "max_abs": float(np.abs(expected - actual).max()),
        "max_abs_ratio": float(
            np.abs(expected - actual).max() / np.abs(expected).max()
        ),
        "min_cos": float(cosine.min()),
        "mean_cos": float(cosine.mean()),
    }


def exact(metrics: dict) -> bool:
    return (
        metrics["min_cos"] >= MIN_COSINE and metrics["max_abs_ratio"] <= MAX_ABS_RATIO
    )


def fields(metrics: dict) -> dict:
    return {
        "tokens": metrics["tokens"],
        "max_abs": f"{metrics['max_abs']:.3e}",
        "max_abs_ratio": f"{metrics['max_abs_ratio']:.3e}",
        "min_cos": f"{metrics['min_cos']:.9f}",
        "mean_cos": f"{metrics['mean_cos']:.9f}",
    }


def image_bytes(height: int, width: int) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(ref.fixture_image(height, width)).save(out, "PNG")
    return out.getvalue()


def floor(args, stream) -> int:
    """mlx-vlm's own BF16 drift on a real checkpoint: its tower and projector
    with the checkpoint's BF16 weights on the GPU (as oMLX would serve them)
    against the same weights in fp32 on the CPU. The engine's error against
    the fp32 reference (gemma4_vision_gpu_window --checkpoint) is judged by
    this floor. Control: the fp32 path against itself must be exact. Runs
    Metal, so only with the queues paused."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_vlm.models.gemma4.config import VisionConfig
    from mlx_vlm.models.gemma4.gemma4 import MultimodalEmbedder
    from mlx_vlm.models.gemma4.processing_gemma4 import Gemma4ImageProcessor
    from mlx_vlm.models.gemma4.vision import VisionModel
    from PIL import Image

    config = json.loads((args.checkpoint / "config.json").read_text())
    vision = {
        k: v
        for k, v in config["vision_config"].items()
        if k in VisionConfig.__dataclass_fields__
    }
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    stored = {}
    for shard in sorted(
        {s for n, s in index["weight_map"].items() if n.startswith(("vision_tower.", "embed_vision."))}
    ):
        loaded = mx.load(str(args.checkpoint / shard))
        stored.update(
            {n: v for n, v in loaded.items() if n.startswith(("vision_tower.", "embed_vision."))}
        )

    def build(dtype):
        tower = VisionModel(VisionConfig(**vision))
        embedder = MultimodalEmbedder(
            vision["hidden_size"],
            config["text_config"]["hidden_size"],
            vision["rms_norm_eps"],
        )
        nn.quantize(embedder, group_size=64, bits=6)
        for module, prefix in ((tower, "vision_tower."), (embedder, "embed_vision.")):
            names = [name for name, _ in tree_flatten(module.parameters())]
            missing = [n for n in names if prefix + n not in stored]
            if missing:
                raise SystemExit(f"checkpoint lacks {missing[:3]}")
            module.update(
                tree_unflatten(
                    [
                        (
                            n,
                            stored[prefix + n]
                            if stored[prefix + n].dtype == mx.uint32
                            else stored[prefix + n].astype(dtype),
                        )
                        for n in names
                    ]
                )
            )
        return tower, embedder

    failures = 0
    log(stream, "phase_start", tool="gemma4_vision_parity", tool_rev=TOOL_REV, mode="floor")
    for budget in args.budget or [280]:
        for path in args.image:
            processor = Gemma4ImageProcessor(max_soft_tokens=budget)
            data, _ = processor(Image.open(path))
            values = np.asarray(data["pixel_values"], np.float32)[0]
            runs = {}
            for label, device, dtype in (
                ("fp32_cpu", mx.cpu, mx.float32),
                ("fp32_cpu_again", mx.cpu, mx.float32),
                ("bf16_gpu", mx.gpu, mx.bfloat16),
            ):
                mx.set_default_device(device)
                tower, embedder = build(dtype)
                out = embedder(tower(mx.array(values[None]).astype(dtype)))[0]
                runs[label] = np.array(out.astype(mx.float32), np.float32)
            control = compare(runs["fp32_cpu"], runs["fp32_cpu_again"])
            measured = compare(runs["fp32_cpu"], runs["bf16_gpu"])
            rel_rms = float(
                np.sqrt(((runs["fp32_cpu"] - runs["bf16_gpu"]) ** 2).mean())
                / np.sqrt((runs["fp32_cpu"] ** 2).mean())
            )
            passed = control["min_cos"] >= MIN_COSINE
            log(
                stream,
                "result",
                tool_rev=TOOL_REV,
                mode="floor",
                budget=budget,
                image=path.name,
                control_passed=passed,
                control_min_cos=f"{control['min_cos']:.9f}",
                rel_rms=f"{rel_rms:.6f}",
                **fields(measured),
            )
            failures += not passed
    log(stream, "phase_end", tool_rev=TOOL_REV, failures=failures)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--floor",
        action="store_true",
        help="mlx-vlm's BF16-on-GPU drift on --checkpoint and --image (runs Metal)",
    )
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--image", type=Path, action="append")
    parser.add_argument("--budget", type=int, action="append")
    args = parser.parse_args()
    if args.floor:
        if not (args.paused and args.checkpoint and args.image):
            parser.error("--floor needs --paused, --checkpoint and --image")
        stream = args.log.open("a") if args.log else None
        try:
            return floor(args, stream)
        finally:
            if stream:
                stream.close()
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    from mlx_vlm.models.gemma4.processing_gemma4 import Gemma4ImageProcessor
    from PIL import Image

    from server import images

    stream = args.log.open("a") if args.log else None
    failures = 0
    try:
        log(
            stream,
            "phase_start",
            tool="gemma4_vision_parity",
            tool_rev=TOOL_REV,
            seed=args.seed,
        )
        tower, embedder = mlx_model(args.seed)
        weights = splash_weights(tower, embedder, bf16_projector=False)
        rounded = splash_weights(tower, embedder, bf16_projector=True)
        layout = ref.Gemma4Layout.of(
            {"vision_config": TINY, "text_config": {"hidden_size": TEXT_HIDDEN}}
        )
        for budget, (height, width) in (
            (budget, size) for budget in BUDGETS for size in IMAGES
        ):
            name = f"{height}x{width}"
            processor = Gemma4ImageProcessor(max_soft_tokens=budget)
            payload = image_bytes(height, width)
            prepared = images.prepare_gemma4(payload, soft_tokens=budget)
            data, soft = processor(Image.open(io.BytesIO(payload)))
            values = np.asarray(data["pixel_values"], np.float32)[0]
            pixels = np.frombuffer(prepared.pixels, np.uint8).reshape(
                prepared.grid_height * ref.PATCH, prepared.grid_width * ref.PATCH, 3
            )
            same = np.array_equal(
                np.rint(values.transpose(1, 2, 0) * 255).astype(np.uint8), pixels
            )
            log(
                stream,
                "preprocessing",
                budget=budget,
                image=name,
                grid=f"{prepared.grid_height}x{prepared.grid_width}",
                tokens=prepared.tokens,
                mlx_tokens=soft[0],
                same_pixels=same,
            )
            failures += not (same and soft[0] == prepared.tokens)
            expected = np.array(embedder(tower(mx.array(values[None])))[0], np.float32)
            metrics = compare(expected, ref.encode_gemma4(layout, weights, pixels))
            passed = exact(metrics)
            log(
                stream,
                "result",
                tool_rev=TOOL_REV,
                budget=budget,
                image=name,
                comparison="exact",
                passed=passed,
                **fields(metrics),
            )
            failures += not passed
            metrics = compare(expected, ref.encode_gemma4(layout, rounded, pixels))
            passed = metrics["min_cos"] >= BF16_MIN_COSINE
            log(
                stream,
                "result",
                tool_rev=TOOL_REV,
                budget=budget,
                image=name,
                comparison="bf16_projector",
                passed=passed,
                **fields(metrics),
            )
            failures += not passed
            if (budget, name) != CONTROL:
                continue
            # Controls: mistakes the encoder could make, which must fail.
            table = "vision_tower.patch_embedder.position_embedding_table"
            o_proj = "vision_tower.encoder.layers.1.self_attn.o_proj.linear.weight"
            noise = np.random.default_rng(1).standard_normal(weights[o_proj].shape)
            controls = {
                "swapped_position_axes": {**weights, table: weights[table][::-1]},
                "o_proj_noise_1pct": {
                    **weights,
                    o_proj: weights[o_proj]
                    + (0.01 * weights[o_proj].std() * noise).astype(np.float32),
                },
            }
            for control, changed in controls.items():
                metrics = compare(expected, ref.encode_gemma4(layout, changed, pixels))
                passed = exact(metrics)
                log(
                    stream,
                    "control",
                    control=control,
                    passed=passed,
                    expected_pass=False,
                    **fields(metrics),
                )
                failures += passed
        log(stream, "phase_end", tool_rev=TOOL_REV, failures=failures)
    finally:
        if stream:
            stream.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
