# Adaptive evidence selection for Hermes coding turns

On an M5 Max with eight concurrent agents, the guided replay completed **2.77× as many clean fixes per minute** and reduced warm p95 time to first token by **49%**. This is a PHOTON-inspired agent policy. Splash served both arms with its default scheduler.

| Matched metric | Standard Hermes replay | Guided replay |
|---|---:|---:|
| Clean fixes | 8/16 | 11/16 |
| Held-back checks passed | 9/16 | 12/16 |
| Clean fixes per minute | 1.331 | 3.681 |
| Warm p95 TTFT | 2.711 s (136 turns) | 1.386 s (99 turns) |
| Median time to complete first turn | 70.586 s | 27.638 s |
| Valid tool turns | 150/156 | 116/116 |
| Accepted patch submissions | 42/89 | 55/55 |
| Output tokens | 175,555 | 83,960 |

## What was measured

Splash 1.8.1-based private build, Qwen4-35B-A3B UD-Q4_K_M, DFlash2, NVFP4 KV, RAM prefix cache. Eight two-module tasks ran twice per arm in guided, standard, standard, guided order. Each attempt had 180 seconds. Clean means explicit finish with generated and held-back checks passing. Warm means a follow-up with at least 80% cached input. Rates divide clean finishes by total wave wall time (360.552 and 179.299 seconds), including all attempts. Early stopping on duplicate edits contributes to elapsed time. These measurements describe the combined replay policy on eight distinct tasks. They do not estimate raw decoder speed or production-wide gains.

## How to use the tools

Run `python3 -B -m unittest discover` in this folder. The tests run offline.

For constrained replay, use one `hermes_selective.Selective` per task. Supply a JSON file mapping repository paths to original source, a completion callback and a per-task object with a turns list. Bind `replay.count` to the target tokenizer's token-count function. Set `HERMES_BENCH_ENV` to a trusted Hermes environment containing venv/bin/python and workspace. Use the same archive, tool definitions and model on both sides. Keep held-back examples in hermes_hard.py outside the model's messages. Use candidate=False for standard pruning. For guided replay enable candidate and focused, set thread.repair_files to a mapping of allowed paths to immutable source and enable thread.recovery and thread.adaptive_retry. Use Guard only with an isolated grader reset to that snapshot on each attempt. Run generated tests only in your own disposable sandbox.

The guided policy selects up to 8,192 tokens of older evidence, focuses repeat reads, identifies unambiguous edit paths and imports, and uses visible failure feedback for recovery. The grader and model transport remain caller-supplied. To score matching wave receipts use `hermes_concurrency_report.report(folder, 8, hard=True)` with a pathlib.Path containing 1-guided.json, 2-hermes.json, 3-hermes.json and 4-guided.json.

For mutable sessions, the separate opt-in `photon_adapter.adapt(request)` returns None or a wire request and reason. Pass a copy at request time and retain the original transcript. It preserves tool arguments, keeps recent reads and restores full feedback after visible failures. It uses an 8,192-byte excerpt budget and does not cache test executions. The table measures the constrained replay above. This adapter needs separate live measurement.

Related work in #1216 covers agent benchmark reporting and guidance.
