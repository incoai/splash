"""Run installed Hermes pruning in a scratch home on pinned, non-customer source."""

import json
import os
import sys
import tempfile
from pathlib import Path


def cold(files):
    from agent.context_compressor import ContextCompressor

    compressor = ContextCompressor(
        "qwen4-35b-splash",
        threshold_percent=0.30,
        protect_first_n=3,
        protect_last_n=12,
        proactive_prune_tokens=48000,
        proactive_prune_min_result_chars=8000,
        proactive_prune_min_reclaim_tokens=4096,
        config_context_length=262144,
        quiet_mode=True,
    )
    messages = [{"role": "user", "content": "Inspect the repository."}]
    for path, body in files.items():
        if not body:
            continue
        key = str(len(messages))
        fn = {"name": "read_file", "arguments": json.dumps({"path": path})}
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "id": key, "function": fn}],
                },
                {"role": "tool", "tool_call_id": key, "content": body},
            ]
        )
    messages.append({"role": "assistant", "content": "Repository inspection complete."})
    pruned, n = compressor.prune_tool_results_only(messages, cold_cache=True)
    if not n or len(pruned) != len(messages):
        raise RuntimeError("Expected a cold Hermes prune")
    return {
        json.loads(pruned[i - 1]["tool_calls"][0]["function"]["arguments"])[
            "path"
        ]: row["content"]
        for i, row in enumerate(pruned)
        if row["role"] == "tool"
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        os.environ["HOME"] = os.environ["HERMES_HOME"] = scratch
        sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
        print(json.dumps(cold(json.load(sys.stdin))))
