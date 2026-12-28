"""Summarize paired replay receipts without exposing prompts or generated code."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def summarize(waves):
    wall = sum(w["score"]["wall_s"] for w in waves)
    rows = [r for w in waves for r in w["rows"]]
    clean = sum(r["status"] == "finished" and r["heldback"]["pass"] for r in rows)
    warm, first = [], []
    errors = rejected = turns = truncated = patches = 0
    for row in rows:
        for i, t in enumerate(row["trace"]):
            turns += 1
            calls = t["calls"]
            result = t.get("tool_result")
            truncated += t["finish"] == "length"
            if not (t["done"] and t["finish"] == "tool_calls" and len(calls) == 1):
                errors += 1
            elif result is None:
                errors += not (
                    calls[0]["function"]["name"] == "finish"
                    and row["status"] == "finished"
                )
            elif result.startswith("Tool error:"):
                errors += 1
            elif calls[0]["function"]["name"] == "apply_and_test":
                patches += 1
                rejected += bool(json.loads(result)["patch_error"])
            u = t["usage"]
            prompt = u.get("prompt_tokens") or 0
            cached = u.get("prompt_tokens_details", {}).get("cached_tokens") or 0
            if i and prompt and cached >= 0.8 * prompt and t["ttft_s"] is not None:
                warm.append(t["ttft_s"])
            if not i:
                first.append(t["finished_at_s"])
    return dict(
        tasks=len(rows),
        clean=clean,
        wall_s=wall,
        clean_per_min=60 * clean / wall,
        valid=turns - errors,
        turns=turns,
        truncated=truncated,
        patches=patches,
        rejected=rejected,
        warm_samples=len(warm),
        warm_p95_s=sorted(warm)[math.ceil(0.95 * len(warm)) - 1] if warm else None,
        median_first_turn_s=statistics.median(first) if first else None,
        failed=[
            r["task"]
            for r in rows
            if r["status"] != "finished" or not r["heldback"]["pass"]
        ],
    )


def report(folder, first=None):
    names = ("selected", "reliable", "reliable", "selected")
    if first is not None:

        def digest(path):
            return hashlib.sha256((path / "archive.json").read_bytes()).digest()

        if digest(first) != digest(folder) or (folder / "1-selected.json").exists():
            raise ValueError(
                "Resume requires identical archives and a missing first wave"
            )
    waves = []
    for i, name in enumerate(names, 1):
        root = first if first is not None and i == 1 else folder
        wave = json.loads((root / f"{i}-{name}.json").read_text())
        if wave["score"]["tasks"] != len(wave["rows"]) or len(wave["rows"]) not in (
            4,
            8,
        ):
            raise ValueError("Expected a complete four- or eight-task replay")
        waves.append(wave)
    if (
        len(
            {
                (
                    w["source_revision"],
                    w["suite"],
                    w["arm"],
                    tuple(r["task"] for r in w["rows"]),
                )
                for w in waves
            }
        )
        != 1
    ):
        raise ValueError("Unmatched task sets or source revisions")
    return {
        arm: summarize([w for name, w in zip(names, waves) if name == arm])
        for arm in dict.fromkeys(names)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--first", type=Path, help="First wave from a preempted run")
    args = parser.parse_args()
    print(json.dumps(report(args.folder, args.first), indent=2))
