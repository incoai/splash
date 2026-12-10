# Apple M4 MoE layer baseline

This records synthetic MoE layer timings before future kernel work. It is
one device's measurement reference, not a runtime optimization or a complete
model-level performance baseline. No production code or kernel changes are
part of this measurement.

Measured on 2026-12-10 from PR revision
`6073bfaae53a10dcd41eeeb68c7c3966a5ccd9e9`, whose runtime and kernels are
identical to base `9075511356aaa9e16cd5efcc52b75aff50b16e06`.
Local benchmark edits add comments only. MacBook Air, Apple M4, GPU family 9,
10 GPU cores, 24 GB unified memory, macOS 27.0.1 (26A434), Xcode 26.6
(17F113); `pmset` reported AC power. The benchmark was built in a fresh
checkout. Shader validation was disabled for timings, and commands ran
sequentially without other review GPU tests.

## Reproduce

From the repository root on a supported Mac:

```sh
git checkout 6073bfaae53a10dcd41eeeb68c7c3966a5ccd9e9
make -j4 build/engine-tests/gguf-moe-benchmark
for mode in tiles partitions; do
  ./build/engine-tests/gguf-moe-benchmark build/splash.metallib "$mode" 35b 20
  ./build/engine-tests/gguf-moe-benchmark build/splash.metallib "$mode" flint 20
  ./build/engine-tests/gguf-moe-benchmark build/splash.metallib "$mode" flash-next 20 q4k iq4nl q80
done
```

The local build redirected the Metal module cache into `build/module-cache`
with `METAL="xcrun -sdk macosx metal -fmodules-cache-path=$PWD/build/module-cache"`
because the default user cache was outside the sandbox's writable paths.
Compiler optimization flags were unchanged. Flash-Next's default Q5_K down
format cannot tile width 640: omitting the explicit formats exits 2. This
restriction applies to `tiles` and `partitions`; `int8` defaults to affine
`af4g64/af4g64/af4g64`, which tiles all three shapes.

## Method and limits

`dev/benchmarks/gguf_moe_benchmark.mm` uses synthetic weights and routing from
an RNG seeded with 9. Random routing selects from all experts. Pooled routing
selects from a pool of three times top-k per lane of 16 rows in these modes.
Alternatives use independently drawn routes and inputs from that RNG, so
ratios include routing variation; they are not paired identical-input A/Bs.

Each timing discards one warmup command, then takes the upper middle GPU-time
sample of 20 commands, divided by the layers in the command. Tile comparisons
use 16 layers through 64 rows, two above; partition comparisons use 16. All
layers have their own inputs and scratch, sharing weights larger than the
system cache. M8/M32 is timed once per alternative; M32/M64 and partitions
average two medians in forward/reverse order. This is one sweep without
confidence intervals or controlled thermals. Remeasure on the target device
before changing policy, especially for ratios close to 1.0.

`tiles` forces expert tile sizes on **prefill** plans even at decode-sized
row counts; its "plan's tile" column is the prefill policy's choice.
`partitions` instead uses **decode** plans and overrides the gate/up and down
K partitions. Times cover the whole synthetic MoE layer, not an isolated
expert kernel or end-to-end serving.

## Shapes and formats for tiles and partitions

| Shape | Hidden x intermediate | Experts / top-k | Router / shared expert | Gate-up / down / shared |
|---|---|---|---|---|
| 35b | 2048 x 512 | 256 / 8 | softmax / 1 gated slice | q4k / q5k / q80 |
| flint | 2048 x 512 | 256 / 6 | sigmoid / 2 ungated slices | q4k / q5k / q80 |
| flash-next | 2560 x 640 | 512 / 10 | softmax / 1 gated slice | q4k / iq4nl / q80 |

These are benchmark geometries and synthetic format choices, not measurements
of downloaded model checkpoints.

## Tiles

GPU ms per layer, M8 / M32. Complete row sweeps and M32/M64 comparisons:
[35b](moe-baseline/2026-12-10-apple-m4/tiles-35b.txt), [flint](moe-baseline/2026-12-10-apple-m4/tiles-flint.txt), [flash-next](moe-baseline/2026-12-10-apple-m4/tiles-flash-next.txt).

| Shape | Rows | Random M8 / M32 | Pooled M8 / M32 | Prefill policy |
|---|---:|---:|---:|---|
| 35b | 8 | 1.2071 / 1.2038 | 0.5596 / 0.5469 | M8 |
| 35b | 16 | 2.2542 / 2.1060 | 0.7140 / 0.7139 | M8 |
| 35b | 32 | 4.0738 / 3.6109 | 1.4096 / 1.4428 | M8 |
| 35b | 64 | 4.8294 / 4.8800 | 2.8517 / 2.7057 | M32 |
| 35b | 128 | 6.9610 / 6.4929 | 5.4557 / 5.0153 | M32 |
| 35b | 512 | 17.5385 / 15.3746 | 18.2669 / 16.3301 | M32 |
| flint | 8 | 0.9350 / 0.9625 | 0.4732 / 0.4804 | M8 |
| flint | 16 | 1.6296 / 1.7006 | 0.6164 / 0.6086 | M8 |
| flint | 32 | 2.7953 / 2.8034 | 1.1919 / 1.1873 | M8 |
| flint | 64 | 4.1963 / 4.2247 | 2.5421 / 2.4032 | M32 |
| flint | 128 | 6.1319 / 6.1125 | 4.6641 / 4.3919 | M32 |
| flint | 512 | 16.5887 / 14.0144 | 16.2599 / 13.9907 | M32 |
| flash-next | 8 | 2.1797 / 2.1383 | 1.1102 / 1.2195 | M8 |
| flash-next | 16 | 3.9608 / 3.9619 | 1.7491 / 1.7831 | M8 |
| flash-next | 32 | 6.8261 / 7.0181 | 3.4448 / 3.2794 | M8 |
| flash-next | 64 | 13.4238 / 13.7150 | 7.4635 / 6.7046 | M32 |
| flash-next | 128 | 21.7808 / 21.9809 | 14.7894 / 13.7341 | M32 |
| flash-next | 512 | 51.5743 / 42.9660 | 48.5294 / 40.8554 | M32 |

The sampled prefill policy switches from M8 to M32 at 40 rows for 35b,
48 for Flint and 56 for Flash-Next. Individual forced-tile winners vary by
shape, row count and routing. This snapshot does not establish a new policy.

M64/M32 ratios across the 256-2048-row sweep:

| Shape | Minimum | Maximum | Prefill policy |
|---|---:|---:|---|
| 35b | 0.999 | 1.263 | M32 |
| flash-next | 0.992 | 1.251 | M32 |

Flint has no compiled M64 passes. A ratio below 1.0 records a lower observed
time in that case; it does not establish a consistent advantage across the sweep.

## Partitions

`2/1`, `1/2`, `2/2` denote gate/up and down K partitions. The last three
columns are elapsed-time ratios to `1/1`; below 1.0 is faster. Complete
sweeps (1, 2, 3, 4, 8, 16 rows), absolute timings and policy choices:
[35b](moe-baseline/2026-12-10-apple-m4/partitions-35b.txt), [flint](moe-baseline/2026-12-10-apple-m4/partitions-flint.txt), [flash-next](moe-baseline/2026-12-10-apple-m4/partitions-flash-next.txt).

| Shape | Rows | Routing | 1/1 ms | 2/1 ratio | 1/2 ratio | 2/2 ratio |
|---|---:|---|---:|---:|---:|---:|
| 35b | 1 | random | 0.2423 | 1.019 | 0.965 | 0.984 |
| 35b | 1 | pooled | 0.2368 | 1.016 | 0.981 | 0.993 |
| 35b | 8 | random | 1.2532 | 0.984 | 1.002 | 1.069 |
| 35b | 8 | pooled | 0.8231 | 1.042 | 1.053 | 1.047 |
| 35b | 16 | random | 2.2145 | 1.034 | 1.090 | 1.146 |
| 35b | 16 | pooled | 1.1345 | 0.977 | 0.971 | 0.943 |
| flint | 1 | random | 0.2402 | 0.962 | 0.962 | 0.989 |
| flint | 1 | pooled | 0.2345 | 0.977 | 0.973 | 0.965 |
| flint | 8 | random | 1.0275 | 0.986 | 1.005 | 0.990 |
| flint | 8 | pooled | 0.7278 | 0.994 | 1.004 | 0.991 |
| flint | 16 | random | 1.8536 | 1.016 | 1.046 | 1.092 |
| flint | 16 | pooled | 0.9510 | 1.009 | 0.989 | 0.969 |
| flash-next | 1 | random | 0.4459 | 0.964 | 0.986 | 0.962 |
| flash-next | 1 | pooled | 0.4509 | 0.968 | 0.995 | 0.971 |
| flash-next | 8 | random | 2.4692 | 1.040 | 1.060 | 1.086 |
| flash-next | 8 | pooled | 1.6679 | 1.024 | 0.882 | 0.862 |
| flash-next | 16 | random | 4.6787 | 1.061 | 1.033 | 1.103 |
| flash-next | 16 | pooled | 2.1396 | 0.986 | 0.952 | 0.946 |

Compare a proposed split change against the matching shape, row count and
routing, then confirm it with repeated runs on that device. A single faster
row does not establish that one split should replace `1/1` everywhere.

## INT8 is excluded from the M4 performance baseline

The benchmark's `int8` mode overrides `config.int8Passes`, bypassing the
device policy. Apple9 has `prefillInt8 = false`; the `int8Experts` check in
`dev/tests/engine/gguf_moe_test.mm` documents that these INT8 fragments do not
compute the required products on Apple9. Timing completion does not check
numerical correctness. The original note's claim that affine INT8 was
1.3-6.1x slower is therefore withdrawn as an invalid performance comparison.
Production continues to use the staged passes on this device.

All three original diagnostic commands were rerun at 20 rounds and exited
0, but their outputs are explicitly marked unsupported and must not guide
performance decisions:
[35b](moe-baseline/2026-12-10-apple-m4/int8-35b.txt), [flint](moe-baseline/2026-12-10-apple-m4/int8-flint.txt), [flash-next](moe-baseline/2026-12-10-apple-m4/int8-flash-next.txt).

For a valid comparison, use a device whose calibration enables these passes,
run the MoE numerical checks there, then measure `int8 <shape> 20` (affine
formats by default). Those results are a separate device baseline.

## Validation and remaining work

All six supported tile/partition commands and all three unsupported INT8
diagnostic commands exited 0. The Flash-Next default-format rejection exited
2 as expected. The clean benchmark build and architecture check passed.

After the measurement sweep, `gguf-moe`, `gguf-moe-e512`,
`gguf-moe-sigmoid` and `kernel-selection --library` all passed with
`MTL_SHADER_VALIDATION=1`. The MoE suites explicitly report that INT8 passes
are not run on this family. Exact validation commands and results are in
[validation.txt](moe-baseline/2026-12-10-apple-m4/validation.txt).

The [environment and run manifest](moe-baseline/2026-12-10-apple-m4/environment.json) records source
revisions, commands, exit codes, UTC start times and binary/library SHA-256s.
The sibling text files retain complete benchmark stdout and stderr.

Not measured: model-level decode profiles, per-pipeline timings, tuner
candidates on the intended devices, serving throughput, speculative
acceptance, or a speedup over the base branch. Those require their own
model/device runs before a production optimization is accepted. The complete
CPU, Metal, application and real-model release gates were not run for this
documentation and comments change.
