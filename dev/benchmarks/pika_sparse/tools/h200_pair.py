#!/usr/bin/env python3
"""Make paired Pika-6 evaluation plans or check one matched raw RGB triple. No job submission."""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "configs/pika6-h200.json").read_bytes())


def plan(count, prompts=None):
    """Select case indices from the original file, without changing blank-line indices."""
    source = SPEC["source_prompts"]
    total, cases = source["lines"], source["cases"]
    if not 1 <= count <= cases:
        raise ValueError(f"count must be in 1..{cases}")
    if prompts is not None and len(prompts) != total:
        raise ValueError(f"Need {total} lines in {source['file']}, got {len(prompts)}")
    cfg = json.loads((ROOT / SPEC["sparse_source"]).read_bytes())["config"]
    rows = []
    for i in range(count):
        idx = (2 * i + 1) * total // (2 * cases)
        row = {"id": f"M{i + 1:03d}", "index_zero_based": idx}
        if prompts is not None:
            if not prompts[idx].strip():
                raise ValueError(f"Blank prompt at line {idx + 1}")
            row["prompt"] = prompts[idx]
        rows.append(row)
    return {**SPEC, "sparse_config_for_CtB_only": cfg, "cases": rows}


def score(paths, nbytes):
    """Three headerless RGB files. Stream chunks and sum squared error as integers."""
    import numpy as np

    for p in paths:
        if p.stat().st_size != nbytes:
            raise ValueError(f"{p} must contain exactly {nbytes} bytes of raw RGB")
    if any(paths[i].samefile(paths[j]) for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("A, Ct and CtB must be different files")
    sums = [0, 0]
    with paths[0].open("rb") as a, paths[1].open("rb") as ct, paths[2].open("rb") as b:
        remaining = nbytes
        while remaining:
            n = min(remaining, 1 << 20)
            ref = np.frombuffer(a.read(n), dtype=np.uint8).astype(np.int32)
            for i, f in enumerate((ct, b)):
                data = np.frombuffer(f.read(n), dtype=np.uint8)
                if len(ref) != n or len(data) != n:
                    raise ValueError(
                        "Short read. Wait for all three RGB exports to finish."
                    )
                diff = data - ref
                sums[i] += int((diff * diff).sum(dtype=np.int64))
            remaining -= n
    psnr = [10 * math.log10(255**2 * nbytes / s) if s else "inf" for s in sums]
    return {
        "Ct_vs_A_dB": psnr[0],
        "CtB_vs_A_dB": psnr[1],
        "delta_dB": psnr[1] - psnr[0] if all(sums) else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser(
        "plan", help="Print JSON. Defaults to one case and indices only."
    )
    make.add_argument("--count", type=int, default=1)
    make.add_argument(
        "--prompts", type=Path, help="Original 1003-line MovieGenVideoBench.txt"
    )
    check = sub.add_parser(
        "score", help="PSNR spot check only. Verify prompt and noise before use."
    )
    for name in ("A", "Ct", "CtB"):
        check.add_argument(
            name, type=Path, help=f"{name} frames.rgb from the same case"
        )
    args = parser.parse_args()
    try:
        if args.action == "plan":
            lines = (
                args.prompts.read_text(encoding="utf-8-sig").splitlines()
                if args.prompts
                else None
            )
            result = plan(args.count, lines)
        else:
            size = SPEC["width"] * SPEC["height"] * SPEC["frames"] * 3
            result = score([args.A, args.Ct, args.CtB], size)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
