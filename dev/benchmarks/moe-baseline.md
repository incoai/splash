# MoE baseline (Phase 0)

Measured 2026-12-09 on one Apple M4 (GPU family 9, 10 cores), AC power, from
`main` at the time (including the then-current `moe.metal`/`MoE.cpp`). Median
GPU ms per layer of 20 rounds from `gguf-moe-benchmark`
(`make benchmark-gguf-moe GGUF_MOE_ARGS='<mode> <shape> 20 [formats]'`).
This is the referee table later MoE phases compare against; re-measure
before trusting it on another device or after kernel changes.

## Commands

```
./build/engine-tests/gguf-moe-benchmark build/splash.metallib tiles 35b 20
./build/engine-tests/gguf-moe-benchmark build/splash.metallib tiles flint 20
./build/engine-tests/gguf-moe-benchmark build/splash.metallib tiles flash-next 20 q4k iq4nl q80
./build/engine-tests/gguf-moe-benchmark build/splash.metallib partitions <shape> 20 [formats]
./build/engine-tests/gguf-moe-benchmark build/splash.metallib int8 <shape> 20
```

Flash-Next must name `q4k iq4nl q80`: the default `q4k/q5k/q80` do not tile
2560x640 (the benchmark refuses and says so).

## Shapes

| Shape | Geometry | Formats |
|---|---|---|
| 35b | 2048x512, 256 experts, top 8, softmax, 1 shared slice gated | q4k/q5k/q80 |
| flint | 2048x512, 256 experts, top 6, sigmoid, 2 shared slices | q4k/q5k/q80 |
| flash-next | 2560x640, 512 experts, top 10, softmax, 1 shared slice gated | q4k/iq4nl/q80 |

## Tiles (decode rows; plan's tile in the last column of the source run)

35b, ms per layer (M8 / M32):

| rows | random | pooled |
|---|---|---|
| 8 | 1.246 / 1.265 | 0.599 / 0.609 |
| 16 | 2.115 / 2.167 | 0.844 / 0.925 |
| 32 | 3.474 / 3.541 | 1.790 / 1.815 |
| 64 | 5.693 / 5.894 | 3.764 / 3.452 |
| 128 | 8.544 / 8.551 | 6.949 / 6.572 |
| 512 | 23.397 / 20.697 | 23.460 / 19.872 |

Plan: M8 to 32 rows, M32 from 40. M32/M8 is ~1.0 at decode rows, worse for
random routing at small rows, better for pooled routing at larger rows.
M64 never wins at these rows (M64/M32 0.98–1.25; plan stays M32); at
prefill-sized rows (512–2048) M32 ms: 35b 21.6–69.9, flash-next 71.9–187.2.

Flint follows the same shape (M8 to 40 rows, M32 from 48; at 8 rows random
1.055/1.060, pooled 0.677/0.843). Flash-Next at 8 rows: random 2.638/4.002
(M32 much worse), pooled 2.533/2.199; at 512: 70.894/59.363 random,
67.576/55.690 pooled.

## Partitions (K splits, ms per layer; plan is 1/1 everywhere)

Ratios against 1/1 mostly sit at 0.95–1.05. Splits help only narrowly:

- 35b: at 1 row random, 2/2 is 0.914x; at 16 rows random splits are
  1.10–1.16x (worse), pooled 0.92–0.98x (better). At 2 rows pooled splits
  are worse (1.03–1.08x).
- flint: 1 row 2/2 is 0.891x random; 16 rows random 1.10–1.14x worse,
  pooled 0.93–0.96x better.
- flash-next: 1 row random 0.917x at 2/2, but pooled 1 row splits are
  1.15–1.78x worse; 16 rows pooled ~0.92x, random ~1.00x.

Reading: on this device, K-split partitions are not a general decode win
for these shapes; any Phase 1 split-K variant must show where it wins
against this table, routing included.

## INT8 (affine int8 vs staged, ms per layer; plan is staged everywhere)

| shape | rows 64 staged/int8 | rows 512 | rows 2048 |
|---|---|---|---|
| 35b | 6.02 / 31.26 (5.19x) | 22.07 / 35.73 (1.62x) | 65.76 / 90.08 (1.37x) |
| flint | 4.97 / 26.67 (5.36x) | 18.60 / 36.96 (1.99x) | 61.65 / 84.06 (1.36x) |
| flash-next | 11.63 / 70.90 (6.10x) | 42.50 / 96.45 (2.27x) | 136.29 / 199.78 (1.47x) |

## Not measured here

- `benchmark-decode-profile` (per-pipeline ms, fused-vs-parts gap) and
  `tune-kernels`: need an installed model/device set not available on the
  measuring machine. Run before Phase 1 lands on its target devices.
- Acceptance statistics (`accepted_draft_tokens`): need a serving run.
