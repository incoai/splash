# Running Splash on Memory-Constrained and Shared Macs

[Back to Splash](README.md)

Splash's default settings are tuned for peak throughput on a dedicated Mac. When you run large Mixture-of-Experts (MoE) models on a 24 GB Mac alongside everyday applications — or want a higher-quality quantization, cooler fanless operation, multi-agent coding sessions, or bitwise-reproducible outputs — several built-in options let you trade throughput for RAM headroom, lower thermals, or predictability.

All measured examples below were recorded on an Apple M3 MacBook Air (10-core Apple9 GPU, 24 GiB unified memory, fanless) running Splash 1.9.3 with `Qwen4-35B-A3B-GSQ-RCO` (`IQ3_XXS`, 14 GB) and `Qwen4-35B-A3B-IQ4_XS-Q8_0` (19 GB), each with its `Q8_0` Engram table (`--ple-memory 128M`), Inco `DFlash2` draft, and `--kv-format nvfp4`. Results are specific to this hardware and Qwen4-35B-A3B — not universal guarantees across other Apple Silicon chips or model architectures. Unless noted otherwise, examples configured `--max-context 163840` (configured ceiling) while measuring a 3-turn C++ coding workload occupying **~21,300 tokens**; see Section 2 for how memory and cold vs. cached TTFT scale up to 122,929 occupied tokens.

---

## 1. Trading RAM for SSD reads with `--expert-memory`

When routed experts stream from the SSD, `--expert-memory SIZE` fixes the expert cache budget instead of letting `auto` claim all remaining budget up to Metal's working-set limit. Lowering `--expert-memory` reduces Splash's actual physical footprint (`phys_footprint`) roughly gigabyte-for-gigabyte, at the cost of more SSD expert reads and slower decode:

| `--expert-memory` (`IQ3_XXS`, ~21.3K occupied / 163,840 max) | Peak `phys_footprint` | RAM Saved vs `auto` | Resident Expert Slots | Wall Time (3 turns) | Decode (Agg / Warm) | Swap Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `auto` (default) | 14.27 GiB | baseline | 8,431 | 65.93 s | 63.1 / 95.9 tok/s | +0.0 MB |
| `8G` | 12.64 GiB | −1.63 GiB | 6,901 | 74.52 s (+13.0%) | 50.0 / 72.7 tok/s | +0.0 MB |
| `6G` | 10.64 GiB | −3.63 GiB | 5,202 | 79.92 s (+21.2%) | 38.3 / 47.7 tok/s | +0.0 MB |
| `4G` | 8.64 GiB | −5.63 GiB | 3,580 | 108.90 s (+65.2%) | 17.7 / 20.5 tok/s | +0.0 MB |

### Preserving headroom for ordinary applications

Under `--expert-memory auto`, Splash sizes its expert store to the static Metal budget and pins 85% of that store as a non-shrinkable floor (`9,760 MiB` on a 24 GB Mac). If you run Splash alongside memory-hungry foreground apps (browsers, IDEs, containers, or compilers), macOS can be pushed into heavy compression and swapping.

With an active 4 GiB incompressible foreground workload running alongside `IQ3_XXS` (~21.3K occupied / 163,840 max):

| `--expert-memory` | Peak `phys_footprint` | System Swap Delta | Total / Decode SSD Reads | Wall Time | Decode (Agg / Warm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `auto` | 14.07 GiB | **+2,921.8 MB (+2.85 GiB)** | 24.6 / 10.0 GB | 72.14 s | 58.7 / 81.9 tok/s |
| `6G` | **10.52 GiB (−3.55 GiB)** | **0 MB growth (−80 MB)** | 67.4 / 40.5 GB | 83.64 s (+15.9%) | 37.6 / 42.5 tok/s |
| `4G` | **8.64 GiB (−5.43 GiB)** | **0 MB growth (−176 MB)** | 142.1 / 107.3 GB | 106.37 s (+47.4%) | 19.4 / 21.8 tok/s |

Setting `--expert-memory 6G` (or `8G` for lighter multitasking) keeps the rest of the Mac responsive and prevents swap growth while remaining interactive, at the cost of higher SSD expert read traffic.

---

## 2. Configured maximum vs. occupied context (cold vs. cached TTFT)

`--max-context` sets the ceiling, not the immediate KV footprint — KV memory scales with **actual occupied tokens**. On `IQ3_XXS` (`--expert-memory 6G --max-context 163840 --kv-format nvfp4 --max-cache-disk 0`), physical footprint grew linearly (~10.3 KiB per occupied token) with zero swap growth, and prefix caching cut warm follow-up TTFT by 61–870×:

| Actual Occupied Tokens | Cold Prefill TTFT (Speed) | Warm Cached TTFT | Peak `phys_footprint` | KV Allocated | Swap Delta |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15,428 | 37.45 s (412 tok/s) | 0.610 s (61×) | 10.43 GiB | 112 MiB | +0.0 MB |
| 61,490 | 165.92 s (371 tok/s) | 0.222 s (747×) | 10.93 GiB | 562 MiB | +0.0 MB |
| 122,929 | 350.77 s (350 tok/s) | 0.403 s (870×) | 11.67 GiB | 1,238 MiB | 0 MB (−88 MB) |

Prompts exceeding `--max-context` are rejected with HTTP 400.

---

## 3. Running higher-quality quantizations larger than RAM

Because MoE models activate only a small fraction of their routed experts per token, a higher-quality quantization whose full weights exceed available GPU RAM can still run comfortably when paired with `--expert-memory`.

On a 24 GB M3 MacBook Air, `Qwen4-35B-A3B-IQ4_XS-Q8_0` (19 GB of target weights, configured for `--max-context 163840`, measured at ~21.3K occupied tokens) ran with zero swap growth:

| `--expert-memory` (`IQ4_XS`, 19 GB) | Peak `phys_footprint` | RAM Saved vs `auto` | Resident Expert Slots | Total / Decode SSD Reads | Wall Time | Decode (Agg / Warm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `auto` | 15.55 GiB | baseline | 6,887 | 48.2 / 21.6 GB | 73.48 s | 48.0 / 68.9 tok/s |
| `8G` | **12.20 GiB** | **−3.35 GiB** | 4,777 | 84.1 / 46.4 GB | 80.21 s (+9.2%) | 34.1 / 37.9 tok/s |
| `6G` | **10.19 GiB** | **−5.36 GiB** | 3,517 | 122.0 / 75.5 GB | 91.26 s (+24.2%) | 23.8 / 24.8 tok/s |

At `--expert-memory 8G`, `IQ4_XS` fits in `12.20 GiB` of physical memory at `34.1 tok/s` (+9.2% wall time vs `auto`), leaving ~12 GiB for macOS and other apps.

---

## 4. Quieter and cooler operation with `--gpu-share`

`--gpu-share PERCENT` (50 to 100, default 100) inserts duty-cycle pauses between Metal commands so the GPU draws less power and leaves headroom for the desktop UI. You can also adjust it live without restarting via `POST /v1/gpu-share` with `{"percent": 75}`.

In back-to-back continuous coding rounds (~90–110 s) on a fanless M3 MacBook Air:

- `--gpu-share 100` (default): `88.49 s` wall time, decode faded `73.5 → 64.8 tok/s` (−11.8%) as macOS entered `Fair` thermal state.
- `--gpu-share 75`: `109.62 s` (+23.9% wall time), **0% decode fade** (`55.6 → 56.0 tok/s`), and macOS remained in `Nominal` thermal state for 100% of samples.

---

## 5. Reproducible single-lane outputs (`--verify-rows all`)

By default, `--verify-rows auto` adapts speculative verification width to measured step timings, and multi-lane batching changes floating-point reduction order. Both can change output tokens even when `temperature` is `0` or a `seed` is fixed.

For bitwise-reproducible debugging, regressions, or evaluations, start Splash with:

```sh
--verify-rows all --max-concurrent-requests 1
```

Under this configuration, both greedy (`temperature: 0`) and seeded (`temperature: 0.7`, fixed `seed`) requests repeat identically across runs.

---

## 6. Multi-agent prefix sharing and `cache_salt` isolation

When multiple coding agents share a common system prompt, tool schema, and repository context, Splash reuses the cached prefix across concurrent lanes instead of duplicating KV memory per agent:

- Set `--max-concurrent-requests N` (e.g., `3` or `4`) to match your active agents.
- Agents sharing the same prefix and `cache_salt` (or omitting `cache_salt`) reuse the cached KV prefix directly. In a 3-agent coding test sharing a 12,630-token repository prefix (`--max-concurrent-requests 3`, `--max-context 49152`), Splash reused **99.8%** (`12,608 / 12,630`) of the prefix across all 3 concurrent agents, cutting warm TTFT by **71–249×** (`30.4 s → 0.12–0.43 s`) while peaking at `16.09 GiB` with `0 MB` swap growth.
- Pass a distinct `"cache_salt": "<session-or-user-id>"` on each request whenever two clients or tenants must not share cached prompt states; requests with different `cache_salt` values have strictly `0` cross-salt cache hits.
