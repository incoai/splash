#!/usr/bin/env python3
"""Run Pika-6 in a fresh local server per clip, using the Dec 14 request and timing protocol."""

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[2]

REFERENCE = json.loads((PROJECT / "experiments/2026-12-14-m4-480p/B.json").read_text())
MODEL = REFERENCE["model"]
SPARSE = REFERENCE["config"]
if not isinstance(SPARSE, str) or not SPARSE.strip():
    raise ValueError("Missing sparse policy in the reference B.json")
SCENES = {
    "dog": (REFERENCE["request"]["seed"], REFERENCE["request"]["prompt"]),
    "crossing": (
        "401",
        "A medium wide shot of two people standing in a hallway: a woman in a "
        "bright red jacket on the left and a man in a dark blue coat on the right. "
        "They calmly walk past each other and swap sides while keeping their clothing consistent.",
    ),
    "knocks": (
        "601",
        "Close-up of a hand knocking firmly on a solid wooden door three distinct "
        "times with short pauses between knocks, quiet hallway ambiance.",
    ),
}


def now():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def thermal_state():
    lib = ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    ptr = ctypes.c_void_p
    for name in ("objc_getClass", "sel_registerName"):
        method = getattr(lib, name)
        method.restype = ptr
        method.argtypes = [ctypes.c_char_p]
    msg = ctypes.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", lib))
    value = ctypes.CFUNCTYPE(ctypes.c_long, ptr, ptr)(("objc_msgSend", lib))
    info = msg(
        lib.objc_getClass(b"NSProcessInfo"), lib.sel_registerName(b"processInfo")
    )
    if not info:
        return "unavailable"
    state = value(info, lib.sel_registerName(b"thermalState"))
    return (
        ("nominal", "fair", "serious", "critical")[state]
        if state in range(4)
        else "unknown"
    )


def sample():
    batt = subprocess.check_output(
        ["/usr/bin/pmset", "-g", "batt"], text=True
    ).splitlines()[0]
    # Optional telemetry may be restricted by the host. Keep the timing trace in that case.
    swap = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True, capture_output=True
    )
    return dict(
        at=now(),
        unix=time.time(),
        awake=time.monotonic(),
        thermal=thermal_state(),
        source=batt,
        swap=swap.stdout.strip() if swap.returncode == 0 else None,
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextlib.contextmanager
def stderr_log(path):
    # Capture stderr from child processes, restoring the console even on failure.
    saved = os.dup(2)
    try:
        with path.open("x") as log:
            sys.stderr.flush()
            os.dup2(log.fileno(), 2)
            yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)


@contextlib.contextmanager
def clip_environment(label):
    # The server inherits os.environ. Neither an old recipe nor a previous clip
    # should enable profiling or change the Dense control.
    keys = ("SPLASH_VIDEO_PROFILE_OPS", "SPLASH_PIKA_SPARSE")
    saved = {key: os.environ.pop(key) for key in keys if key in os.environ}
    try:
        if label == "B":
            os.environ["SPLASH_PIKA_SPARSE"] = SPARSE
        elif label != "Dense":
            raise ValueError("unknown label")
        yield
    finally:
        for key in keys:
            os.environ.pop(key, None)
        os.environ.update(saved)


def run_clip(launcher, label, output, weights, request, engine):
    result = output / (label + ".json")
    movie = output / (label + ".mp4")
    if movie.exists() or result.exists():
        raise FileExistsError(label)
    print("Starting", label, now(), sample(), flush=True)
    properties = dict(
        run=label,
        model=MODEL,
        request=request,
        config=os.getenv("SPLASH_PIKA_SPARSE", "dense"),
        profile_ops=False,
        binary=digest(engine / "build/splash"),
        metallib=digest(engine / "build/splash.metallib"),
        model_json=digest(weights / "model.json"),
        encoder_bits=json.loads((weights / "encoder/config.json").read_bytes())[
            "quantization"
        ]["bits"],
    )
    with (
        launcher._own_server(MODEL, weights, ()) as port,
        (output / (label + "-power.jsonl")).open("x") as trace,
    ):
        properties["start"] = sample()
        job = json.loads(
            launcher._call(
                port,
                "/v1/videos",
                json.dumps(request).encode(),
                "application/json",
                timeout=600,
            )
        )
        url = "/v1/videos/" + job["id"]
        last_phase = None
        next_sample = 0
        while True:
            phase = (job["phase"], job["progress"])
            if phase != last_phase or time.monotonic() >= next_sample:
                point = sample()
                point.update(phase=job["phase"], progress=job["progress"])
                print(json.dumps(point), file=trace, flush=True)
                next_sample = time.monotonic() + 25
                if phase != last_phase:
                    print(point["at"], label, *phase, point["thermal"], flush=True)
                last_phase = phase
            if job["status"] == "completed":
                break
            if job["status"] in ("failed", "cancelled", "canceled"):
                raise RuntimeError(job["error"])
            time.sleep(1)
            job = json.loads(launcher._call(port, url, timeout=60))
        clip = launcher._call(port, url + "/content", timeout=120)
        temporary = movie.with_suffix(".mp4.part")
        temporary.write_bytes(clip)
        temporary.rename(movie)
        properties.update(finish=sample(), job=job, mp4_sha256=digest(movie))
        result.write_text(json.dumps(properties, indent=2) + "\n")
        print("Completed", label, properties["finish"], job["phases"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--engine-root",
        type=Path,
        default=ROOT,
        help="Splash source checkout with its own build and environment.",
    )
    ap.add_argument(
        "--weights", type=Path, help="Override the installed Pika-6 model directory."
    )
    ap.add_argument("--size", choices=("832x480", "1344x768"), default="832x480")
    ap.add_argument("--scene", choices=SCENES, default="dog")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print requests without loading any model.",
    )
    ap.add_argument("modes", choices=("B", "Dense"), nargs="+")
    args = ap.parse_args()
    if len(set(args.modes)) != len(args.modes):
        ap.error("Use a new output directory for each repetition.")
    encoder = os.environ.get("SPLASH_H3_ENCODER", "8bit")
    if encoder not in ("4bit", "8bit"):
        ap.error(
            "SPLASH_H3_ENCODER must be 4bit or 8bit (default). BF16 is not supported here."
        )
    expected = 4 if encoder == "4bit" else 8
    seed, prompt = SCENES[args.scene]
    request = dict(REFERENCE["request"], size=args.size, seed=seed, prompt=prompt)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "model": MODEL,
                    "request": request,
                    "encoder_bits": expected,
                    "profile_ops": False,
                    "modes": {k: SPARSE if k == "B" else "dense" for k in args.modes},
                },
                indent=2,
            )
        )
        return
    engine = args.engine_root.expanduser().resolve()
    data = os.getenv("SPLASH_DATA_DIR")
    models = Path(data).expanduser() / "models" if data else engine / "install/models"
    weights = (args.weights or models / MODEL).expanduser().resolve()
    for item in (
        engine / ".venv/bin/python",
        engine / "build/splash",
        engine / "build/splash.metallib",
        weights / "model.json",
        weights / "encoder/config.json",
    ):
        if not item.is_file():
            ap.error(f"Missing {item}. Follow the setup in README.md.")
    try:
        bits = json.loads((weights / "encoder/config.json").read_bytes())[
            "quantization"
        ]["bits"]
    except (KeyError, TypeError, ValueError) as exc:
        ap.error(
            f"Cannot read quantization.bits from {weights / 'encoder/config.json'}: {exc}"
        )
    if bits != expected:
        ap.error(
            f"Model uses {bits} bits but recipe expects {expected}. Check SPLASH_H3_ENCODER."
        )
    if expected == 4 and engine == ROOT.resolve():
        ap.error(
            "This checkout uses the 8-bit encoder. Use --dry-run or a compatible legacy --engine-root for 4bit."
        )
    output = args.out.expanduser().resolve()
    if any(
        (output / (mode + suffix)).exists()
        for mode in args.modes
        for suffix in (".mp4", ".mp4.part", ".json", ".log", "-power.jsonl")
    ):
        ap.error("Output already exists. Choose a fresh directory.")
    # The offline preview also works on the system Python, without Splash installed.
    if not (3, 12) <= sys.version_info[:2] <= (3, 14):
        ap.error(
            "For generation use the engine checkout's .venv/bin/python (Python 3.12–3.14)."
        )
    sys.path.insert(0, str(engine))
    from install import launcher

    output.mkdir(parents=True, exist_ok=True)
    for i, mode in enumerate(args.modes):
        if i:
            time.sleep(180)
        with clip_environment(mode), stderr_log(output / (mode + ".log")):
            run_clip(launcher, mode, output, weights, request, engine)


if __name__ == "__main__":
    main()
