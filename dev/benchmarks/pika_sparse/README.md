# Pika-6 sparse attention experiments

This directory contains the [routing policy](../../../docs/video.md#optional-sparse-attention-for-pika-6),
a Mac comparison runner, a [PyTorch reference and H200 protocol](H200_REFERENCE.md)
and the measured [M4 comparison](experiments/2026-12-14-m4-480p/README.md).
The engine defaults to dense attention. Use the same model, prompt, noise,
seed, build and machine within each comparison.

## Start here

From a Git checkout of the PR, run these commands in a shell at the repository root.

```sh
cd dev/benchmarks/pika_sparse
python3 -B tools/verify_handoff.py
python3 -B tools/run_pair.py --out runs/preview --dry-run B Dense
python3 -B tools/h200_pair.py plan
```

The offline checks require Python 3.9+ and no weights or GPU. They verify the
sample and request hashes, logs, patches, Mac previews and the 100-case H200
plan. The RGB scoring test skips when NumPy is absent. With NumPy and
PyTorch 2.x installed, run `python3 -B tools/verify_handoff.py --torch` for
all 13 Python tests. The last line should start with `PASS`.

| Comparison | Text encoder | Size and frames | Seed | Evidence |
| --- | --- | --- | --- | --- |
| Archived M4, Dense vs B | 4-bit | 832×480, 107 | 42 | [Dense](experiments/2026-12-14-m4-480p/Dense.mp4) · [B](experiments/2026-12-14-m4-480p/B.mp4) · [report](experiments/2026-12-14-m4-480p/report.pdf) |
| Current Mac, Dense vs B | 8-bit | 832×480 or 1344×768, 107 | 42 for dog | [M5 protocol](M5-768p.md), generation pending |
| H200, A vs Ct vs CtB | BF16 | 832×480, 124 | 0 | [Configuration](configs/pika6-h200.json), evaluation pending |

Both runners read the sparse policy from the `config` field of
[B.json](experiments/2026-12-14-m4-480p/B.json). The H200 tool shares only
that field with the Mac request. It generates a plan and compares raw RGB.
The external Ct runner, model weights and full prompt set are required for
generation. Keep these outside the repository.

## Test or run the current Mac engine

Continue from this directory. Use full Xcode, the Metal toolchain, Python
3.12–3.14 and a checkout path without spaces. The [build guide](../../../docs/README.md)
and [video installation notes](../../../docs/video.md#video-installation) describe
the supported environment and model terms.

```sh
sh tools/check_metal.sh
```

The synthetic tests require no weights. Both must print `PASS` for the script
to succeed. On an M4 the current engine's numerical test reports `SKIP`
because it needs an Apple10+ GPU. The CPU test covers all 300 step/block
decisions, tile bounds, fallback paths and activation planning.

For model generation, install Pika-6 once if needed. This is a large download.
The runner starts a new local server for each clip, disables per-operation
profiling, sets the policy only for B and waits 180 seconds between clips.

```sh
../../../splash install MiniMaxAI/MiniMax-H3:pika-6
caffeinate -i ../../../.venv/bin/python tools/run_pair.py --out runs/480-first --size 832x480 B Dense
python3 -B tools/check_pair.py runs/480-first
```

For prepared weights pass `--weights /path/to/model`. Keep the machine on AC
power, lid open, with the GPU idle between runs. Use a new directory and
reverse the order for a repeat. The archived B log shows 224 video tiles,
`topk=112[min=27]` and `residual=1`. Dense shows `density=1.0000`.
Record any original-weight steps and keep them identical across the pair.

## Reproduce the archived comparison

The historical server took 2400.110 seconds for Dense and 2082.642 for B
on one prompt, one clip per setting, B first. The 13.23% time saving applies
only to that M4 run. The image and audio metrics compare encoded outputs
against Dense. They measure differences and do not establish perceptual parity.

With FFmpeg, ffprobe, NumPy and Pillow installed, compare the archived clips
and check against [metrics.txt](experiments/2026-12-14-m4-480p/metrics.txt).

```sh
sample=experiments/2026-12-14-m4-480p
python3 tools/eval_pika_sparse.py "$sample/Dense.mp4" "$sample/B.mp4"
```

To rebuild the old Apple9 source exactly, use a separate checkout. The old
sparse commit already contains the routing changes. Add only its 4-bit installer
option, keeping the current engine untouched.

```sh
legacy="$PWD/../../../../splash-m4-replay"
git clone --branch h3/pika-sparse-attention https://github.com/Qiqi723/splash.git "$legacy"
git -C "$legacy" switch --detach 087cad26f495ba5bff2730390f83163bec3a23c7
python3 tools/sparse_patch.py "$legacy" --apply
sh tools/check_metal.sh "$legacy"
SPLASH_H3_ENCODER=4bit "$legacy/splash" install MiniMaxAI/MiniMax-H3:pika-6
SPLASH_H3_ENCODER=4bit "$legacy/.venv/bin/python" tools/run_pair.py --engine-root "$legacy" --out runs/m4-replay B Dense
```

The resulting source tree is `ffc8108a22ca52fe0b193a582cb3c3bb44194c4d`.
The other [archived patches](patches/) preserve the original delta on
`26b9fe2cc13fdcda1c5302f5bbb959a66a979883` and its independent adaptation
to `df828932987567460e30b0abe70ef8c174b3207f`. The patch tool checks the
exact clean base and patch digest before applying a single delta. No patch is
needed for the current PR.
