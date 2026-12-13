"""Verify a complete matched concurrent run before deriving timing and accuracy."""

import json
import sys
from collections import Counter
from pathlib import Path

from hermes_concurrency_tasks import TASKS
from hermes_replay_report import summarize
from multifile_report import slow_sources


def report(folder, workers, hard=False):
    tasks = TASKS
    if hard:
        from hermes_hard import TASKS as tasks
    if workers not in (4, 8):
        raise ValueError("Expected four or eight workers")
    order = ["hermes", "guided", "guided", "hermes"]
    if workers == 8:
        order = ["guided", "hermes", "hermes", "guided"]
    groups = {"hermes": [], "guided": []}
    revisions = set()
    for index, policy in enumerate(order, 1):
        wave = json.loads((folder / f"{index}-{policy}.json").read_text())
        offset = 4 if workers == 4 and index > 2 else 0
        expected = [t["id"] for t in tasks[offset : offset + workers]]
        if (
            wave["policy"] != policy
            or wave["suite"] != ("hard" if hard else "challenge")
            or wave["arm"] != "base"
            or wave["budget_s"] != 180
            or [r["task"] for r in wave["rows"]] != expected
            or not 0 < wave["accepted_draft_tokens"] <= wave["drafted_tokens"]
        ):
            raise ValueError("Different tasks, model, drafting or deadline")
        archives = wave["score"]["archive_replay"]
        if len(archives) != workers or any(
            not 0 < a["archive_tokens"] <= a["pruned_tokens"]
            or (policy == "hermes" and a["archive_tokens"] != a["pruned_tokens"])
            or (policy == "guided" and a["archive_tokens"] > 8192)
            for a in archives
        ):
            raise ValueError("Evidence replay mismatch")
        revisions.add(wave["source_revision"])
        groups[policy].append(wave)
    if len(revisions) != 1:
        raise ValueError("Fixture changed")
    out = {}
    for name, waves in groups.items():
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
        result = summarize(waves)
        failures = Counter()
        for row in rows:
            for turn in row["trace"]:
                calls, text = turn["calls"], turn.get("tool_result") or ""
                if (
                    len(calls) == 1
                    and calls[0]["function"]["name"] == "apply_and_test"
                    and text.startswith("{")
                ):
                    error = json.loads(text).get("patch_error")
                    if error:
                        failures[
                            {
                                "KeyError: 'path'": "missing path",
                                "ValueError: unsupported import": "import",
                                "ValueError: edit anchor not unique or absent": "anchor",
                            }.get(error, "other")
                        ] += 1
        result.update(
            patch_failures=failures,
            trusted=sum(bool(r["heldback"].get("trusted_pass")) for r in rows),
            clean_warm_p95=clean["warm_p95_s"],
            clean_warm_n=clean["warm_samples"],
            status=Counter(r["status"] for r in rows),
            slow_after=slow_sources(rows),
            http_errors=sum(len(r["http_errors"]) for r in rows),
            skipped=sum(r.get("skipped_repeats", 0) for r in rows),
            yields=sum(r["yield_count"] for r in rows),
            outputs=sum(w["score"]["completion_tokens"] for w in waves),
        )
        out[name] = result
    return out


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]), int(sys.argv[2])), indent=2))
