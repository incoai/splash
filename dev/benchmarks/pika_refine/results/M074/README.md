# One-step Pika refinement on H200 · M074

**Keep Lanczos as the control.** In this clip, bilinear latent interpolation
produces multiple outlines around the glass, ice and bubbles. Re-encoding
through the VAE preserves the moving edges much better. I could not identify
a consistent gain in detail over Lanczos that would justify the extra work
on this sample.

[Watch the comparison](compare.mp4) · [480p draft](draft.mp4) · [Original report](report.json) · [Checksums](SHA256SUMS)

![At 4.2 seconds the middle column repeats the edge of the ice and the bubbles. Left to right are Lanczos, latent interpolation and VAE re-encoding.](preview.png)

The top row shows each full frame. The bottom row shows the same region at
source resolution in the comparison video. Use the individual MP4s below to
inspect the originals. The comparison is a separately encoded viewing aid.

## What to look for

- **0.33 s, frame 8.** Look at the two bubbles at the left corner of the ice.
  The latent route repeats their contours and breaks up the edge of the glass.
- **2.50 s, frame 60.** As the ice sinks, the liquid line splits into parallel
  curves in the latent result. The VAE and Lanczos versions keep a single edge.
- **4.21–4.25 s, frames 101–102.** The receding corner and ripple remain
  distinct after re-encoding. The latent result shows several offset edges.
  The repeated contours persist across frames. I saw no clear additional
  flicker in the VAE samples relative to Lanczos.

I reviewed the [six sampled frames](frames.png) and [four detail crops](crops.png)
before revealing the method names. Both sheets use **latent, Lanczos, VAE**
from left to right, unlike the labeled video. The frame rows are 0, 25, 51,
78, 103 and 123. The crop rows are 8, 60, 101 and 102. Frame numbers start at zero.

## Measurements

| 1344 × 768 output | Extra denoiser calls | PSNR (dB) | Luma SSIM | Seconds after draft |
| --- | ---: | ---: | ---: | ---: |
| [Lanczos](lanczos.mp4) | 0 | 40.36 | 0.9869 | 24.91 |
| [Bilinear latent interpolation](latent.mp4) | 1 | 23.07 | 0.7224 | 56.48 |
| [Lanczos and VAE re-encoding](reencoded.mp4) | 1 | 33.35 | 0.9548 | 94.80 |

The reference is the enlarged RGB draft **before** final H.264 encoding.
Even the Lanczos MP4 has compression loss. Higher scores mean closer agreement
with that reference. They cannot establish that a method adds detail. There
was no native 768p ground truth.

The six-step draft took 11.76 s. The full process took 282.10 s including
loading, all routes and verification. Peak PyTorch allocation was 81.95 GiB
(91.09 GiB reserved). Each route includes its own decoding and output encoding.
The two pixel routes also include the draft MP4 round trip and enlargement.
These are observations from one shared-host CUDA run, with VAE refinement
first. They do not establish a speedup or predict Metal performance.

[Frame-to-frame luma changes](rim-luma.csv) cover all 123 adjacent pairs in a
fixed 800 × 112 region at (270, 0) over the upper rim. The columns are the
mean absolute difference in decoded 8-bit luma. Motion and compression also
affect this diagnostic. To reproduce one column, substitute the corresponding
MP4 in the following command.

```sh
ffmpeg -v error -i latent.mp4 -vf 'crop=800:112:270:0,tblend=all_mode=difference,signalstats,metadata=mode=print:key=lavfi.signalstats.YAVG:file=-' -f null -
```

## Reproduce the pair

Use the [runner and setup from PR #1604 at b6cff9da](https://github.com/Qiqi723/splash/tree/b6cff9daae7b2c91f02294f27800cc8f4fd71adf/dev/benchmarks/pika_refine)
with the pinned Pika H3 Flex implementation, weights and MovieGen file.
The run used one NVIDIA H200, Python 3.12, PyTorch 2.13.0+cu129 and CUDA 12.9.
The runner used the published recipe unchanged.

```sh
bench=dev/benchmarks/pika_refine
python "$bench/test_compare.py"
HF_HUB_OFFLINE=1 python "$bench/compare.py" \
  --base "$BASE" --adapter "$FL2VA" --moviegen "$MOVIEGEN" \
  --case M074 --output "$HOME/pika-refine/M074-new"
```

MovieGen line 738 describes a melting ice cube in a warm drink. The 832 × 480
draft uses seeds 0 and 1. Both one-step routes share the draft audio latents,
target conditioning and seed-2 noise. The report includes the input hashes,
noise schedules, stage times, memory readings and scores.

Eight CPU checks passed. Three setup attempts stopped before inference while
the shared model cache was incomplete. The one generation attempt completed.
All four original files decoded as 124 silent frames at 24 fps with consecutive
timestamps. Run `shasum -a 256 -c SHA256SUMS` in this directory to verify the files.

Before choosing a default, compare both refinements with Lanczos on additional
prompts with fast motion and fine textures. Keep the draft and noise paired
within each prompt and review the clips without method labels.
