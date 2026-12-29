# One 768p refinement step from a 480p Pika draft

Does a trip through pixels preserve moving edges better than interpolating the
latent? Does either result add useful detail over plain enlargement?

This is a developer benchmark for one CUDA device. It uses the [Pika H3 Flex
reference implementation](https://github.com/Pika-Labs/Pika-H3-Flex/tree/f961d7ed09a5932b7533559211b7d233e8f1c8e8)
and a recipe exported from [Splash's video branch](https://github.com/jianc99/splash-public/tree/04a66279f8eaa68be69d67e0c740c46592975c3f).
It leaves Splash and its dependencies unchanged.

## Run one pair

Use a Git checkout of Splash. Release archives omit developer benchmarks.
In a separate Python 3.12 environment, follow the [pinned Pika setup](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/README.md#install)
including the Diffusers patches. Point the following variables at local files:

- `BASE` is the [MiniMax-H3 snapshot](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe)
  with `transformer`, `text_encoder`, `processor`, `tokenizer`, `vae` and `audio_vae`.
- `FL2VA` is the [fl2va directory](https://huggingface.co/Pika-Labs/Pika-H3-Flex/tree/0ddf55ad7067ca1e76812253bd7b4600df87f759/fl2va)
  containing `manifest.json` and `adapter.safetensors`. The loader checks the
  declared base revision and adapter digest. It trusts the local base files.
- `MOVIEGEN` is [MovieGenVideoBench.txt](https://github.com/facebookresearch/MovieGenBench/blob/bab7753fce1108def167a1efb4c1ae1d69b8f03a/benchmark/MovieGenVideoBench.txt)
  with its original bytes. M074 is line 738. The 100 case IDs take the middle
  row of each percentile of this 1,003-line file in order.

From the Splash checkout, with a single GPU visible:

```sh
bench=dev/benchmarks/pika_refine
python "$bench/test_compare.py"
HF_HUB_OFFLINE=1 python "$bench/compare.py" \
  --base "$BASE" --adapter "$FL2VA" --moviegen "$MOVIEGEN" \
  --case M074 --output "$HOME/pika-refine/M074"
```

The CPU tests use tiny tensors and the actual sampler. Generation keeps the
BF16 transformer and FP32 codecs resident together after text encoding.
Start with one H200 run to check memory. This path is unqualified on H200.
Choose a fresh output directory for each attempt. Inspect `report.json` for
`complete: true` before using a result. Keep failed cases in the count.

## What to compare

The six-step draft is 832 × 480. A five-second request gives 124 frames at
24 fps. The three candidates are 1344 × 768. Each MP4 is silent. Audio latents
still participate in every denoising step.

| File | Starting point | High-resolution denoiser calls |
| --- | --- | ---: |
| `lanczos.mp4` | Decode `draft.mp4` (H.264) and enlarge each RGB frame | 0 |
| `latent.mp4` | Bilinear interpolation of the draft's normalized latent grid, 30 × 52 to 48 × 84, independently per latent frame | 1 |
| `reencoded.mp4` | Encode the exact RGB input to the Lanczos control and normalize the posterior mean in FP32 | 1 |

The two refinements share the target conditioning, draft audio and an
independent noise pair drawn once with seed 2. The draft uses seeds 0 and 1.
For each modality the last step starts from `(1 - sigma) * clean + sigma * noise`.
Only the final interval runs, from 1/3 to zero for video and 1/9 to zero for
audio. Both full schedules must agree with the Pika manifest in FP32.

Review the three videos without method labels. Check double contours, flicker
and texture during motion. A smoother edge can hide lost detail. The pixel
route includes an H.264 round trip, so this comparison measures the whole
route. For a small follow-up, try M010, M031, M036, M046, M049, M066 and M083.
These are selected examples. Count one comparison per prompt.

- `fidelity_to_lanczos_rgb` compares each decoded MP4 with the same pre-codec
  enlarged RGB frames. It averages frame RGB PSNR and 8 × 8 non-overlapping
  luma SSIM. An identical frame makes mean PSNR infinite, reported as `null`.
  These scores measure preservation. They cannot establish a quality gain.
- `post_draft_seconds` adds the synchronized stages each route needs after the
  low-resolution latent is ready. It includes output encoding and charges the
  draft decode, file round trip and enlargement only to the pixel routes.
  `wall_seconds` includes setup, all routes and verification. The report also
  gives PyTorch peak allocated and reserved bytes per stage.
- Even cases run re-encoding first, odd cases interpolation first. A single
  pair includes warm-up effects. Use repeated runs for speed claims. The
  reference weights, arithmetic and random streams differ from Metal. Measure
  Mac latency and memory on the Mac.

## Verify the recipe

With `VIDEO` pointing to a separate checkout of the linked video commit,
run this from the same Splash root. The export needs no model files.

```sh
PYTHONPATH="$VIDEO" python3.13 "$bench/from_splash.py" | diff -u "$bench/recipe.json" -
```
