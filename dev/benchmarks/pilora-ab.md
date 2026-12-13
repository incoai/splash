# Pi-LoRA step 070 × Qwen4-35B-A3B-U — runtime-LoRA A/B on Splash

Measured 2026-12-13 on an Apple M4 Pro (64 GB) serving
`Qwen4-35B-A3B-Uncensored` GGUF Q4_K_M on :8000 with engine 1.8.1
(`--kv-format int8`, Inco DFlash2 draft via `--draft-model`,
`--default-reasoning-effort low`). The 1.8.1 release adds runtime LoRA
(`--lora DIR`); Atomic Chat shipped **Pi-LoRA step 070**, a GRPO-trained
adapter (r=8, alpha=16, only `layers.39.self_attn.{q_proj,v_proj}`, 0.4 MB)
that claims +6.25 pp on held-out UltraTerminal agent tasks. This A/B asks
whether that gain transfers to a Splash-served, uncensored-tuned base under
our own agent workload.

## Method

Scripts live in `dev/benchmarks/pilora-lora/` (see its `README.md`).

- **T1** `t1_bench.py` — 13 deterministic tasks (logic ordering, MCQ, format
  strictness, multi-hop arithmetic, code unit tests), two arms, temp=0.
- **T2** `run_t2.py` — 3 real pi-agent tasks (fix failing pytest suite, add a
  feature, a hidden multi-file ETL); pi runs `--mode json --no-session` in a
  `/tmp` mini repo, graded by hidden verifiers. Metrics: success, tool calls,
  output tokens, wall clock.
- **T3** `t3_multihiertt.py` — 2 two-table multi-hop questions (the panel
  where the official gain concentrated).
- **T4** draft acceptance — same 18 T1+T3 requests, read from the serve log's
  `Done ·` lines (`tok/cycle`).
- **T5** `probe_ttft.py` — cold/hot TTFT and decode tok/s at a fixed 4225-token
  prompt.

Each arm is a full `splash-model.sh` restart with/without
`--lora ~/Documents/splash/LoRAs/pi070`. The LoRA arm is verified live:
the resolved layout sha changes (`ba82b64c` → `9a559b60`) and identical
completions diverge across arms (71 vs 49 tokens for the same 「甲」 answer),
so the adapter is computed, not silently ignored.

## Result

| Metric | Baseline | +Pi-LoRA | Δ |
| --- | ---: | ---: | ---: |
| T1 deterministic (n=13, temp=0) | 12/13 | 12/13 | 0 (both miss the same code-merge test) |
| T2 simple agent tasks (3×3) | 9/9 | 11/12* | 0 (*1 grader misjudge; all functions passed) |
| T2 mean tool calls | 4.00 | 4.92 | **+23%** |
| T2 mean output tokens | 531 | 875 | **+65%** |
| T2 median wall clock | 6.5 s | 8.6 s | +32% (cold-prefix first round excluded) |
| T2-hard multi-file ETL (×3) | 3/3 | 3/3 | 0 (tokens 915→1007, wall 12.6→13.2 s) |
| T3 two-table multi-hop (n=2) | 2/2 | 2/2 | 0 (identical answers) |
| T4 draft acceptance (same 18 reqs) | 54.1% | 55.0% | +0.9 pp (no regression) |
| T5 decode median (T1 / T3) | 153.5 / 185.3 tok/s | 157.2 / 184.9 | +2.4% / 0 (noise) |
| T5 TTFT cold / hot | 5.33 s / 0.103 s | 5.32 s / 0.104 s | 0 |

**Verdict: not adopted.** No success-rate gain anywhere; the one stable
difference is verbosity on agent tasks (+65% tokens, +23% tool calls, slower
wall clock) with no failure recovered. Speed and draft acceptance are
untouched (<3%), i.e. a runtime LoRA on two projections does **not** desync
the DFlash2 draft.

## Why the official +6.25 pp did not reproduce

1. **Ceiling.** The official gain lives in the 17 of 96 UltraTerminal attempts
   the *base* fails. Our base passes every T2/T3 task on the first attempt —
   there is no failure for the adapter to recover.
2. **Base mismatch.** The adapter is trained on `Qwen/Qwen4-35B-A3B` (stock);
   we apply it to the uncensored fine-tune whose layer-39 neighbourhood the
   base already modified. Transfer is untested by the author.
3. **Regime.** Official evals run thinking off, 16k context, 512-token output
   caps; we run effort=low at 262k. The behaviour surface differs.

A fairer retest would pick tasks the base actually fails, or use the stock
base with thinking off and short output caps. The weights (1.3 MB) are kept
locally for that.

## Reproduce

```sh
cd dev/benchmarks/pilora-lora
python3 t1_bench.py --label baseline --effort low   # then repeat with --lora arm
python3 run_t2.py  --label baseline                 # needs `pi` on PATH + a venv with pytest
python3 t3_multihiertt.py --label baseline
python3 probe_ttft.py --label baseline
python3 analyze.py                                  # summarize → results/REPORT_DATA.json
```

`REPORT_DATA.json` here is the finished run's machine-readable summary.