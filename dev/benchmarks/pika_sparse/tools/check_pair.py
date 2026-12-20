#!/usr/bin/env python3
"""Check a Pika-6 pair and print comparable server, VAE, step and wall timings."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "experiments/2026-12-14-m4-480p"
REFERENCE = json.loads((ARCHIVE / "B.json").read_bytes())


def require(condition, why):
    if not condition:
        raise ValueError(why)


def check_route(mode, size, config, log):
    # DenoisingStage.mm logs the active policy. Checking the requested config
    # alone would also accept a server that silently used a different route.
    routes = re.findall(r"H3 DiT M=.*", log)
    require(len(routes) == 1, f"{mode}: expected one DiT route")
    line = routes[0]
    # 32 latent frames and 4x4x4 tiles, including partial spatial tiles.
    tiles = {"832x480": 224, "1344x768": 528}[size]
    if mode == "Dense":
        require(
            config == "dense"
            and " VSA tiles=" in line
            and f"video_tiles={tiles} topk={tiles} (sparsity 0.00) density=1.0000 "
            in line,
            "Dense: full attention not confirmed",
        )
        return
    require(config == REFERENCE["config"], "B: unexpected sparse config")
    sparsity, *fields = config.split(",")
    cfg = dict(field.split("=") for field in fields)
    cap = math.ceil((1 - float(sparsity)) * tiles)
    local = (2 * int(cfg["local_t"]) + 1) * (2 * int(cfg["local_hw"]) + 1) ** 2
    floor = max(local, math.ceil((1 - float(cfg["max_sparsity"])) * tiles))
    expected = (
        " Pika-Sparse tiles=",
        f"video_tiles={tiles} ",
        f"topk={cap}[min={floor}] (tf_sparsity {float(sparsity):.2f}, topk_est_density=",
        f"dense_steps={cfg['dense_steps']}, dense_head={cfg['dense_head']}, "
        f"dense_tail={cfg['dense_tail']}, dense_qkfix={cfg['dense_qkfix']}, "
        f"local={cfg['local_t']}x{cfg['local_hw']}, residual={cfg['residual']}, tau={float(cfg['tau']):.2f})",
    )
    require(
        all(token in line for token in expected),
        "B: unexpected sparse policy in engine log",
    )


def step_times(log):
    # Steps on the original weights include an extra marker in the timing log.
    steps = re.findall(r"H3 step (\d)/6( original)? wall ([\d.]+)s", log)
    require([i for i, _, _ in steps] == list("123456"), "Missing denoising step")
    require("H3 non-finite velocity" not in log, "Non-finite denoising output")
    return [float(t) for _, _, t in steps], tuple(
        i for i, original, _ in steps if original
    )


def read(folder, mode):
    meta = json.loads((folder / f"{mode}.json").read_text())
    log = (folder / f"{mode}.log").read_text(encoding="utf-8")
    video = folder / f"{mode}.mp4"
    # hashlib.file_digest requires 3.11. Offline checks also run on macOS Python 3.9.
    digest = hashlib.sha256()
    with video.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    require(digest.hexdigest() == meta["mp4_sha256"], f"{mode}: MP4 checksum mismatch")
    job = meta["job"]
    request = meta["request"]
    require(
        meta["run"] == mode
        and job["status"] == "completed"
        and job["model"] == meta["model"] == REFERENCE["model"]
        and f"Video · {job['id']} · completed · {job['phases']['total']['seconds']} s"
        in log,
        f"{mode}: job mismatch",
    )
    require(meta["encoder_bits"] in (4, 8), f"{mode}: unsupported encoder bits")
    require(
        meta["profile_ops"] is False and "H3 op-profile" not in log,
        f"{mode}: profiling enabled",
    )
    require(
        request["size"] in ("832x480", "1344x768")
        and request["variant"] == "pika-6"
        and request["seconds"] == "4"
        and request["audio"] is True
        and request["preview"] is False
        and all(job[k] == request[k] for k in ("variant", "size", "seconds", "preview"))
        and job.get("prompt", request["prompt"]) == request["prompt"]
        and job["seed"] == int(request["seed"]),
        f"{mode}: job does not match request",
    )
    check_route(mode, request["size"], meta["config"], log)
    matches = re.findall(
        r"H3 decode (\d+) frames wall ([\d.]+)s gpu [\d.]+s nonfinite (\d+)", log
    )
    require(
        len(matches) == 1 and matches[0][0] == "107" and matches[0][2] == "0",
        f"{mode}: check decoded frame count or nonfinite values",
    )
    steps, meta["original_steps"] = step_times(log)
    samples = [
        json.loads(x) for x in (folder / f"{mode}-power.jsonl").read_text().splitlines()
    ]
    require(
        samples and all("AC Power" in x["source"] for x in samples),
        f"{mode}: check power",
    )
    wall = meta["finish"]["unix"] - meta["start"]["unix"]
    awake = meta["finish"]["awake"] - meta["start"]["awake"]
    require(
        0 < job["phases"]["total"]["seconds"] <= wall and abs(wall - awake) < 1,
        f"{mode}: check sleep, clock change or server duration",
    )
    profile = re.search(r"H3 video profile (.*)", log)
    require(profile, f"{mode}: missing GPU profile")
    timings = {k: x["seconds"] for k, x in job["phases"].items()}
    timings["VAE core"] = float(matches[0][1])
    timings["steps 1-2"] = sum(steps[:2])
    timings["steps 3-6"] = sum(steps[2:])
    timings["client"] = wall
    print(
        f"{mode}: {profile[1]}, {len(samples)} AC samples, wall - awake = {wall - awake:+.3f}s"
    )
    return meta, profile[1], timings


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pair", type=Path, nargs="?", default=ARCHIVE)
    ap.add_argument(
        "--baseline480", type=Path, help="Directory with a matching 480p Dense run"
    )
    args = ap.parse_args()
    dense, device, d = read(args.pair, "Dense")
    sparse, other_device, b = read(args.pair, "B")
    common = (
        "model",
        "encoder_bits",
        "binary",
        "metallib",
        "model_json",
        "original_steps",
    )
    require(
        device == other_device
        and all(dense[k] == sparse[k] for k in (*common, "request")),
        "Device, build, model or request differs between runs",
    )
    print(f"{'Seconds':13} {'Dense':>10} {'B':>10} {'Dense - B':>10}")
    for k in (
        "total",
        "denoise",
        "steps 1-2",
        "steps 3-6",
        "decode",
        "VAE core",
        "client",
    ):
        print(f"{k:13} {d[k]:10.3f} {b[k]:10.3f} {d[k] - b[k]:10.3f}")
    print(
        f"Server time saved: {100 * (1 - b['total'] / d['total']):.2f}% "
        f"(speedup {d['total'] / b['total']:.3f}x)"
    )
    if args.baseline480:
        base, hw, ref = read(args.baseline480, "Dense")
        require(
            hw == device
            and all(base[k] == dense[k] for k in common)
            and dense["request"]["size"] == "1344x768"
            and base["request"] == dict(dense["request"], size="832x480"),
            "480p baseline must share device, build, model and prompt with 768p pair",
        )
        print(
            f"768p B / 480p Dense: {b['total'] / ref['total']:.3f}x "
            f"({b['total'] - ref['total']:+.3f}s)"
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise SystemExit(f"Pair check failed: {exc}") from None
