# Sparse softmax invariant hoist: Apple M4 review

The sparse attention tile now caches its per-row masked ancestors and causal
end once, instead of recomputing them in every softmax lane at every block
step. Padded fused rows keep mirroring the last active query. The existing
initial metadata barrier publishes the cache, and the score, probability
and reduction arithmetic is unchanged.

Measured on 2026-12-11 IST (2026-12-10 UTC), PR
`011e62e3ffbea4d42c5f99970e8ec8e083f4b5b0` against base
`9075511356aaa9e16cd5efcc52b75aff50b16e06`. Subsequent kernel edits add
explanatory comments only. Hardware: MacBook Air, Apple M4, GPU family 9,
10 GPU cores, 24 GB unified memory, macOS 27.0.1 (26A434), Xcode 26.6
(17F113). AC power was reported; thermal state was nominal and Low Power
Mode off at the initial pipeline inspection. Thermals were not controlled
throughout the runs.

## Assessment

Worthwhile as a small INT8 KV attention optimization on this device. The
three repeated Flash-Next/indexer sweeps show 2.6-3.9% shorter **prefill**
graphs at 2K, 8K and 32K histories in every repeat. Verify improvements vary,
and some repeats cross zero. BF16 and Qwen4 NVFP4 are mostly flat or mixed;
there is no general speedup claim for those formats or for whole models.

These are fused synthetic attention-layer graphs, including store, lists,
and the indexer where selected. They are not isolated softmax timings or
end-to-end serving measurements. One A/A control compares the PR library
with itself; its variation illustrates why differences near 1% need caution.
The summaries below are medians across different cases, not workload-weighted
model speedups or confidence intervals. Negative deltas mean less GPU time.

## Paired measurements

Each case warms the GPU, then times 11 fused graphs per library with their
order alternated each round. The INT8/indexer sweep was repeated twice more,
one with base as the first library. Shader validation was disabled and no
other review GPU tests ran during these timing sweeps.

| Sweep | Case pairs | Median delta | Minimum | Maximum |
|---|---:|---:|---:|---:|
| fn-int8-indexer-a | 12 | -2.79% | -4.28% | +0.11% |
| fn-int8-indexer-reverse | 9 | -2.62% | -4.79% | +0.78% |
| fn-int8-indexer-b | 9 | -3.03% | -4.56% | -0.73% |
| fn-bf16-indexer | 12 | -0.17% | -2.17% | +1.58% |
| q4-nvfp4-indexer | 12 | -0.19% | -6.87% | +0.45% |
| fn-int8-shared | 12 | -3.49% | -6.34% | -1.44% |
| aa-control | 3 | +0.53% | -0.36% | +1.19% |

For INT8/indexer, median of each matching case's deltas across the three
sweeps (131K was measured in the first sweep only):

| History | Prefill 2048 rows | Verify L1, 8 rows | Verify L4, 8 rows | Sweeps |
|---|---:|---:|---:|---:|
| 2048 | -3.55% | -3.03% | -3.56% | 3 |
| 8192 | -3.33% | -3.24% | -1.82% | 3 |
| 32768 | -3.47% | -0.73% | -0.92% | 3 |
| 131072 | -2.97% | -2.61% | -2.12% | 1 |

The isolated largest NVFP4 improvement is not representative of its near-flat
median. The A/A row uses PR/PR rather than PR/base and is a diagnostic, not
an optimization result.

## Correctness and memory

All 282 PR/base pairs and three A/A controls produced identical output
bytes/digests.
Beyond the timing matrix, edge coverage includes histories 0/2048/8192,
prefill rows 1/7/77/130, verify rows 1/3/7/8/9/16, and one/four lanes for
INT8, BF16 and NVFP4. Relocated-page comparisons cover single-tile verify
lanes of 1/3/7/8 rows. Both `paged-attention-plan` and `q8-flash-attention`
passed with `MTL_SHADER_VALIDATION=1`, after the timing phase. Their checks
cover numerical references, ragged tiles, tree paths, row masks and page
locations. CLI validation, CPU plan checks and architecture checks passed.

Compiled inspection of all ten sparse split/located variants confirms the
cache adds 512 bytes for GQA-8 and 768 for GQA-12. The largest allocation is
28,944 bytes, below the M4's 32,768-byte limit, and every variant supports the
256-thread dispatch. This does not measure occupancy or performance on
another GPU family.

### Existing baseline failure found by extra coverage

A **9-row relocated** INT8 Flash-Next lane at history 2048 with overlapping
QSA masks fails the benchmark's located-versus-paged bit check. Both a
base/base comparison and a PR/PR comparison exit 70 with the same failure.
It is not a new base-versus-PR mismatch and is **not counted as a pass**.
The cause is not established here. Multi-tile rows are also compared without
relocation; the completed relocation matrix covers one tile.

Reproducer, run once with `LIB` set to the base and once to the PR library:

```sh
./build/engine-tests/attention-sweep "$LIB" --compare-metallib "$LIB" \
  --shapes fn --kv-format int8 --qsa overlapping --histories 2048 \
  --lanes 1 --verify-rows 9 --repeat 3 --phases verify --located
```

Both [base](sparse-softmax-hoist/2026-12-11-apple-m4/known-baseline-failure-base.txt) and
[PR](sparse-softmax-hoist/2026-12-11-apple-m4/known-baseline-failure-pr.txt) failure logs are retained.

## Reproduce and inspect

Build the base's `build/splash.metallib` in a separate checkout of
`9075511356aaa9e16cd5efcc52b75aff50b16e06` and set `BASE_METALLIB` to its
absolute path. The local run reused a freshly compiled library from that
exact runtime/Metal source and toolchain; its hash and provenance are in the
manifest. Build the reviewed revision with:

```sh
make -j4 build/engine-tests/attention-sweep \
  build/engine-tests/paged-attention-plan build/engine-tests/q8-flash-attention
./build/engine-tests/attention-sweep build/splash.metallib \
  --compare-metallib "$BASE_METALLIB" --shapes fn --kv-format int8 \
  --qsa indexer --histories 2048,8192,32768,131072 --lanes 1,4 \
  --repeat 11 --phases both
MTL_SHADER_VALIDATION=1 ./build/engine-tests/paged-attention-plan \
  build/engine-tests/production-and-test.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/q8-flash-attention \
  build/engine-tests/q8-attention.metallib
```

The local Metal builds redirected their module cache into
`$PWD/build/module-cache`; optimization flags were unchanged. The
[environment manifest](sparse-softmax-hoist/2026-12-11-apple-m4/environment.json) records every sweep
command, revisions, exit codes, library hashes and original output hashes.
[comparisons.jsonl](sparse-softmax-hoist/2026-12-11-apple-m4/comparisons.jsonl) preserves every paired
fused time and output digest; [pipeline-memory.json](sparse-softmax-hoist/2026-12-11-apple-m4/pipeline-memory.json)
records compiled allocations; [validation.txt](sparse-softmax-hoist/2026-12-11-apple-m4/validation.txt)
records numerical test commands and results. Full original JSON with
per-dispatch timings and stderr remains in the author's local artifacts.

The [M3 Ultra results contributed on the PR](https://github.com/incoai/splash/pull/1134#issuecomment-7577774152)
are independent evidence: their author reports smaller whole-model prefill
gains and decode within noise. They were not rerun locally. This review does
not include local model-serving, acceptance, M5/M6, application, sanitizer,
or full release-gate validation.
