"""Check paired steering-bench CSVs and report medians, one row per shape."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(rows, *, blocks, pairs):
    """Positive savings mean the ordered stack took less time than separate ops."""
    if blocks < 1 or pairs < 2 or pairs % 2:
        raise ValueError("need positive blocks and a positive even pair count")
    groups = defaultdict(dict)
    for row in rows:
        width, count = int(row["width"]), int(row["n"])
        shape = width, row["dtype"], int(row["rows"]), row["mix"], count
        block, pair = int(row["block"]), int(row["pair"])
        arm = row["arm"]
        key = block, pair, arm
        samples = groups[shape]
        if (
            not 0 <= block < blocks
            or not 0 <= pair < pairs
            or arm not in ("seq", "batch")
            or key in samples
            or int(row["pos"]) != (pair + block + (arm == "batch")) % 2
        ):
            raise ValueError(f"bad arm/order or duplicate: {shape} {key}")
        stacks = int(row["stacks"])
        if stacks != 36 or int(row["dispatches"]) != stacks * (
            count if arm == "seq" else 1
        ):
            raise ValueError(f"unexpected dispatch count: {shape} {key}")
        gpu, wall = float(row["gpu_us"]), float(row["wall_us"])
        if not all(t > 0 and math.isfinite(t) for t in (gpu, wall)):
            raise ValueError(f"invalid timing: {shape} {key}")
        samples[key] = gpu, wall, int(row["thermal"])
    if not groups:
        raise ValueError("no timings")
    for shape, samples in sorted(groups.items()):
        width, dtype, nrows, mix, count = shape
        if len(samples) != 2 * blocks * pairs:
            raise ValueError(f"incomplete shape: {shape}")
        results = []
        for block in range(blocks):
            for i in range(pairs):
                seq = samples[block, i, "seq"]
                batch = samples[block, i, "batch"]
                results.append(
                    tuple(100 * (a - b) / a for a, b in zip(seq[:2], batch[:2]))
                )
        gpu, wall = zip(*results)
        yield dict(
            width=width,
            dtype=dtype,
            rows=nrows,
            mix=mix,
            n=count,
            pairs=len(results),
            gpu_saving_pct=median(gpu),
            wall_saving_pct=median(wall),
            thermal_max=max(t[2] for t in samples.values()),
        )


def records(paths):
    for path in paths:
        with path.open(newline="", encoding="utf-8") as source:
            yield from csv.DictReader(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", required=True, type=int)
    parser.add_argument("--pairs", required=True, type=int)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        rows = list(
            summarize(records(args.files), blocks=args.blocks, pairs=args.pairs)
        )
        widths = {r["width"] for r in rows}
        expected = {
            (w, dtype, nrows, mix, count)
            for w in widths
            for dtype in ("bf16", "fp32")
            for nrows in (1, 16, 64, 65, 512)
            for count in range(1, 9)
            for mix in (("add",) if count == 1 else ("add", "mixed", "project"))
        }
        if expected != {
            (r["width"], r["dtype"], r["rows"], r["mix"], r["n"]) for r in rows
        }:
            parser.error("missing or unexpected shapes")
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
