# pilora-lora — Pi-LoRA step 070 runtime-LoRA A/B

A/B of AtomicChat's Pi-LoRA step 070 applied to `Qwen4-35B-A3B-Uncensored`
(Q4_K_M) on Splash 1.8.1, M4 Pro 64 GB. Write-up and verdict:
[`../pilora-ab.md`](../pilora-ab.md).

- `t1_bench.py` — 13 deterministic tasks (temp=0), `--label <arm>`
- `run_t2.py` — 3 real pi-agent tasks; needs `pi` on PATH and a venv with
  pytest at `/tmp/pilora-venv` (edit `VENV_BIN` if yours lives elsewhere)
- `t3_multihiertt.py` — 2 two-table multi-hop questions
- `probe_ttft.py` — cold/hot TTFT + decode tok/s at a fixed prompt
- `tasks.py` — shared task definitions
- `analyze.py` — summarize `results/<label>/` → `results/REPORT_DATA.json`
- `pi-tasks/templates/` — mini-repo fixtures for T2; `pi-tasks/hidden/` — verifiers
- `REPORT_DATA.json` — the finished run's machine-readable summary

Each arm = a full serve restart with/without `--lora <dir>`; run every script
once per arm with `--label baseline` / `--label lora`.