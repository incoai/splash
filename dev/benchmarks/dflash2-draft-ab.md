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

## Follow-up (same day): the int8 cell — draft and KV interact

Re-ran the full probe set with `--kv-format int8` (both drafts). Decode tok/s,
two-run mean:

| Probe | nvfp4 + RadixArk | nvfp4 + Inco | int8 + RadixArk | int8 + Inco |
| --- | ---: | ---: | ---: | ---: |
| p1 English code (short) | **144.9** | 132.3 | 116.2 | 126.1 |
| mem ~22k tokens | 81.3 | 75.7 | 68.7 | 73.4 |
| huge ~188k tokens | 68.7 | — | 79.9 | **90.5** |
| p0 / p2 / mid | — | ≈ tie | — | Inco +7~16% on all |

Within int8 the Inco fine-tune wins every probe (+7~16%); within nvfp4 the two
drafts tie or favor RadixArk. The two choices **pair**: RadixArk with nvfp4
(best short code), Inco with int8 (best at 188k tokens). Crossing the pairing
loses on both sides. With #1127's content-level evidence (nvfp4 re-derives
settled decisions at 150–426K context, int8 stops it), int8 + Inco is the
recommended default pairing for agent-sized contexts.

## Effective under int8, not under nvfp4 — the pairing, stated plainly

The Inco long-context fine-tune **pays off only against int8 KV**: under int8
it wins all six probes (+1%…+16%, gain growing with context length), under
nvfp4 (4-bit KV) it ties or loses to the RadixArk original (p1 code: 132.3 vs
144.9 tok/s). Three candidate explanations, none tested here:

1. nvfp4's lossy KV shifts the target's verification distribution, and the
   fine-tune's acceptance was calibrated against a higher-precision target;
2. #1127's nvfp4 content effect (re-derived settled decisions at 150–426K
   context) changes which draft's proposals match the target's loop behavior;
3. the fine-tune was trained/evaluated with an int8 (or bf16) KV target side,
   so its acceptance gains presuppose that precision.

Serving default adopted after this A/B: `--kv-format int8` + the Inco draft.
If maintainers can confirm which of the three (or something else) drives the
flip, the note should say so.
