# DFlash2 draft A/B — RadixArk original vs Inco long-context fine-tune

Measured 2026-12-09 on an Apple M4 Pro (64 GB, macOS 27.2) serving
`Qwen4-35B-A3B-Uncensored` GGUF Q4_K_M on :8000 with engine 1.8.0
(`--kv-format nvfp4`, DFlash2 draft via `--draft-model`). The 1.8.0 release
notes ship an Inco fine-tune of the RadixArk draft, "fine-tuned from RadixArk's
draft on long contexts"; this probe asks whether that fine-tune shows up in
decode throughput on our workload.

## Method

`python3 dev/benchmarks/dflash2_draft_ab.py [--port 8000] [--model <id>] [--mem-file <path>]`

- Temperature 0, 300-token output cap, two runs per probe; the first run of a
  probe absorbs cold prefill, the second is the comparable number (we report
  the two-run mean).
- Switch drafts between runs by editing the draft directory (or passing
  `--draft-model`) and restarting the serve — switching drafts resets the
  persistent prefix cache, so the first request after a switch is slow either
  way.
- tok/s here is wall-clock per request (prefill included, identical prompts on
  both drafts). The serve log's `Done ·` lines carry the same decode tok/s plus
  speculative acceptance (`tok/cycle`) if you want the draft-side metric.

## Result (decode tok/s, two-run mean)

| Probe | RadixArk draft | Inco draft | Δ Inco |
| --- | ---: | ---: | ---: |
| p0 Chinese reasoning (short) | 91.0 | 89.7 | −1% |
| p1 English code (short) | 144.9 | 132.3 | −9% |
| p2 math word problem (short) | 105.6 | 104.7 | −1% |
| mid ~1.5k-token passage | 77.9 | 75.9 | −3% |
| mem ~22k-token context (`--mem-file`) | 81.3 | 75.7 | −7% |

Acceptance on the mem probe: RadixArk 2.7 / 2.7 tok/cycle vs Inco 2.8 / 2.6 —
a wash.

## Conclusion

On probes up to ~22k tokens the Inco long-context fine-tune shows **no
measurable advantage**; the RadixArk original is equal or faster (−9% on code,
−7% at 22k tokens). Two-run samples, so treat single-digit deltas as noise —
but nothing favors the fine-tune either.

Open question for maintainers: is the Inco fine-tune tuned for contexts beyond
this probe's reach (>100k tokens), or for a different model family? A probe at
that scale (or a second family) would settle it; happy to add it here.
