"""Summarize completed private two-worker comparisons, including failed attempts."""

import json
import sys
from collections import Counter
from pathlib import Path

from hermes_replay_report import summarize


def paired(folder):
    a, b = (
        ("scoped", "adaptive")
        if (folder / "1-scoped.json").exists()
        else ("control", "scoped")
    )
    if (folder / "1-hermes.json").exists():
        candidates = [
            name
            for name in ("selective", "focused", "guided")
            if (folder / f"2-{name}.json").exists()
        ]
        if len(candidates) != 1:
            raise ValueError("Expected one candidate")
        a, b = "hermes", candidates[0]
    arms = {a: [], b: []}
    pairs = set()
    for i, policy in enumerate((a, b, b, a), 1):
        wave = json.loads((folder / f"{i}-{policy}.json").read_text())
        if (
            wave["policy"] != policy
            or len(wave["rows"]) != 2
            or wave["budget_s"] != 180
        ):
            raise ValueError("Wrong policy, worker count or time limit")
        if a == "hermes":
            archive = wave["score"]["archive_replay"]
            if len(archive) != 2 or any(
                item["pruned_tokens"] <= 0
                or item["archive_tokens"] <= 0
                or (
                    policy == "hermes"
                    and item["archive_tokens"] != item["pruned_tokens"]
                )
                or (
                    policy != "hermes"
                    and item["archive_tokens"] > 8192
                    and item["archive_tokens"] != item["pruned_tokens"]
                )
                for item in archive
            ):
                raise ValueError("Inconsistent Hermes replay")
        pairs.add(
            (
                wave["source_revision"],
                wave["suite"],
                wave["arm"],
                tuple(r["task"] for r in wave["rows"]),
                tuple(
                    sorted(
                        item["archive_tokens"]
                        for item in wave["score"]["archive_replay"]
                    )
                )
                if a != "hermes"
                else len(wave["score"]["archive_replay"]),
            )
        )
        arms[policy].append(wave)
    if len(pairs) != 1:
        raise ValueError("Mismatched workload or archive sizes")
    return arms


def slow_sources(rows):
    """Group slow warm follow-ups by preceding tool, using the same warm cutoff."""
    sources = Counter()
    for row in rows:
        for before, turn in zip(row["trace"], row["trace"][1:]):
            usage = turn["usage"]
            prompt = usage.get("prompt_tokens") or 0
            cached = usage.get("prompt_tokens_details", {}).get("cached_tokens") or 0
            if prompt and cached >= 0.8 * prompt and (turn["ttft_s"] or 0) >= 1:
                calls = before["calls"]
                name = calls[0]["function"]["name"] if len(calls) == 1 else "other"
                sources[name] += 1
    return dict(sources)


def report(folders):
    runs = [paired(path) for path in folders]
    results = {}
    if not runs or any(run.keys() != runs[0].keys() for run in runs):
        raise ValueError("Use one matched policy pair")
    for policy in runs[0]:
        waves = [wave for run in runs for wave in run[policy]]
        result = summarize(waves)
        rows = [r for w in waves for r in w["rows"]]
        clean = summarize(
            [
                dict(
                    w,
                    rows=[
                        r
                        for r in w["rows"]
                        if r["status"] == "finished" and r["heldback"]["pass"]
                    ],
                )
                for w in waves
            ]
        )
        result.update(
            clean_warm_samples=clean["warm_samples"],
            clean_warm_p95_s=clean["warm_p95_s"],
            saved_bytes=sum(r.get("saved_bytes", 0) for r in rows),
            skips=sum(r.get("skipped_repeats", 0) for r in rows),
            archive_tokens=[
                t["archive_tokens"] for w in waves for t in w["score"]["archive_replay"]
            ],
            warm_at_least_1s_after=slow_sources(rows),
            trusted=sum(bool(r["heldback"].get("trusted_pass")) for r in rows),
            heldback=sum(bool(r["heldback"]["pass"]) for r in rows),
            triggers=[r["adaptive_trigger"] for r in rows if r.get("adaptive_trigger")],
            yield_polls=sum(r["yield_count"] for r in rows),
            http_errors=sum(len(r["http_errors"]) for r in rows),
            max_prompt=max(
                t["usage"].get("prompt_tokens") or 0 for r in rows for t in r["trace"]
            ),
            tokens=sum(w["score"]["completion_tokens"] for w in waves),
        )
        results[policy] = result
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Provide at least one complete private run")
    print(json.dumps(report(map(Path, sys.argv[1:])), indent=2))
