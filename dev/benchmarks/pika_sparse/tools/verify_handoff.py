#!/usr/bin/env python3
"""Offline checks. No model loading, network calls, or GPU jobs."""

import argparse
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from sparse_patch import PATCHES, checked_path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/2026-12-14-m4-480p"


def run(script, *args, capture=False, encoder="8bit"):
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "tools" / script), *args],
        cwd=ROOT,
        check=True,
        env=dict(os.environ, SPLASH_H3_ENCODER=encoder),
        stdout=subprocess.PIPE if capture else None,
    ).stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--torch", action="store_true", help="Also test the CPU reference with PyTorch"
    )
    args = ap.parse_args()
    for base in PATCHES:
        checked_path(base)
    for name, digest in (
        ("B", "dad8822fe2cb4b0f6692d1d727ab22bbcf533871d6587069a69939bd47041260"),
        ("Dense", "7fbe9e8fb931b4e9c17dd26ce06a495dbbdd8ed47482b062c549f06df8ccb001"),
    ):
        if sha256((ARCHIVE / (name + ".json")).read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Historical request changed: {name}. Use a new output directory."
            )
    run("check_pair.py")
    run("test_run_pair.py")
    run("test_h200_pair.py")
    preview = json.loads(
        run(
            "run_pair.py",
            "--out",
            "runs/preview",
            "--dry-run",
            "Dense",
            "B",
            capture=True,
        )
    )
    historical = json.loads(
        run(
            "run_pair.py",
            "--out",
            "runs/preview",
            "--dry-run",
            "Dense",
            "B",
            capture=True,
            encoder="4bit",
        )
    )
    plan = json.loads(run("h200_pair.py", "plan", "--count", "100", capture=True))
    if (
        preview["modes"]["B"] != plan["sparse_config_for_CtB_only"]
        or preview["encoder_bits"] != 8
        or historical["encoder_bits"] != 4
        or historical["modes"] != preview["modes"]
        or plan["frames"] != 124
        or len(plan["cases"]) != 100
    ):
        raise ValueError("Mac and H200 recipe check failed")
    if args.torch:
        run("test_pika_sparse_reference.py")
    print(
        "PASS: patches, M4 archive, Mac dry run and H200 plan"
        + (
            ", PyTorch CPU reference"
            if args.torch
            else " (use --torch for the PyTorch reference)"
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"FAIL: {exc}") from None
