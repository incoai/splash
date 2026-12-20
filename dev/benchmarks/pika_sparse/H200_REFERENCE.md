# Pika-6 paired quality evaluation on H200

Use the [PyTorch reference](tools/pika_sparse_reference.py) to measure the effect of
sparse attention on an existing quantized Pika-6 implementation. This directory
provides a testable attention function, a case planner and a raw RGB comparison.
Bring the generation runner, weights, prompts and full scoring suite separately.
There are no H200 generation results here.

Run all commands from `dev/benchmarks/pika_sparse`. The planner uses the Python
standard library. Install NumPy for RGB scoring and PyTorch 2.x for the reference.
The following checks use synthetic inputs and need no GPU or weights.

```sh
python3 -B tools/test_h200_pair.py -v
python3 -B tools/test_pika_sparse_reference.py -v
python3 -B tools/h200_pair.py plan
```

Expect three planner and scoring tests, five attention tests, and a plan for
case M001 at zero-based index 5. Without NumPy the RGB test skips.

## Set up the three runs

Use the [evaluation settings](configs/pika6-h200.json) for all three runs.
Only the `config` string comes from the [archived Mac request](experiments/2026-12-14-m4-480p/B.json).

| Run | DiT | Attention |
| --- | --- | --- |
| A | Vendor BF16 implementation and weights | Original |
| Ct | Existing h3c quantized runner, BF16 on step 0, W8A8 with its usual exceptions on steps 1–5 | Existing Ct |
| CtB | Same as Ct | Apply policy B only at eligible blocks |

Use a BF16 text encoder, runtime LoRA, seed 0, 832×480, 124 frames and 24 fps.
Share the prompt and initial noise tensor across the three runs. Record the
noise fingerprint, runner revision, quantization settings, device and scoring
versions. Verify one triple before scheduling the remaining cases.

## Integrate CtB

Call the reference in joint self-attention before the output projection. Save
`q` and `k` after normalization and RoPE but before attention quantization.
Take `v` in the same row order. Add this directory's `tools` to the runner's
Python import path. The runner supplies `original_ct_attention`, the tensors,
and the zero-based step and block indices.

```python
from pika_sparse_reference import PikaSparseReference

# Reuse one instance per layout and device.
ref = PikaSparseReference((37, 15, 26), prefix_rows, device=q.device)
assert (ref.n, ref.min_keep, ref.max_keep) == (280, 28, 140)
assert q.size(-2) == prefix_rows + 14430

# Inside the block, preserve the original call and all of its options.
if ref.is_dense(step_id, block_id):
    out = original_ct_attention(q, k, v)
else:
    out = ref(
        q, k, v, step=step_id, block=block_id, fine_qk=(q_ct, k_ct_centered), chunk=128
    )
```

- Use floating tensors of shape `[batch, heads, tokens, dim]` on one device.
  Pika-6 has 56 heads of dimension 128. Count the text, conditioning and audio
  tokens in `prefix_rows`. Put the target video last in time, height, width order,
  width varying fastest. Undo any tile permutation first and restore it on the
  output. Use separate calls for different lengths. Omit padding and extra masks.
  The [sequence layout](../../../runtime/video/ops/Geometry.hpp) gives 37×15×26
  target tokens for 124 frames. The archived 107-frame case has 32×15×26.
- Pass the absolute sampler step (0–5) and block (0–49). Steps 0 and 1, blocks
  0 and 1 and QKFIX blocks 45, 48 and 49 use the original Ct call. If invoked
  there, the reference returns `None`. A six-step pass visits 120 protected and
  180 sparse positions. Check those counts and verify that outputs are finite.
- Supply dequantized Ct queries and centered keys as `fine_qk`, before scaling
  by `1/sqrt(dim)`. Center K using the original per-head mean over all valid
  rows, including the prefix. Check this convention against the runner. Omitting
  `fine_qk` is useful for debugging with floating-point Q/K only.
- The reference computes full scores in query chunks and masks skipped tokens.
  Reduce `chunk` or process fewer heads to lower peak memory. It disables
  autocast, uses FP32 internally and returns the query dtype. Disable TF32 for
  numerical comparison. Timing this reference cannot predict Metal performance.

## Check the policy

Each head scores 4×4×4 video tiles by the dot product of mean Q and mean K
divided by `sqrt(dim)`. Edge tiles count valid tokens only. Keep scores at or
above the row mean plus 0.7 population standard deviations and protect tiles
within one tile on every axis. When the count falls outside the budget, keep
the neighborhood first, then the highest scores, breaking ties by lower tile
index. The 124-frame grid keeps 28–140 of 280 tiles. The 107-frame grid keeps
27–112 of 224. See [VsaTable.mm](../../../runtime/video/ops/VsaTable.mm) and
[dit_vsa_route](../../../runtime/metal/kernels/video/dit/vsa.metal).

Prefix queries see all tokens. Video queries see all prefix tokens, each
selected video token and one pair of centroids per skipped tile, using
the centered mean K and the mean V. Add the natural logarithm of each tile's
token count to its logit. A joint softmax gives the same mathematical result
as merging the two branches by log-sum-exp. The reference does not emulate
Metal's intermediate rounding, online softmax or INT8 kernels.

## Check matched cases and scores

```sh
python3 -B tools/h200_pair.py plan --prompts /path/to/MovieGenVideoBench.txt --count 100 > plan.json
python3 -B tools/h200_pair.py score M001/A/frames.rgb M001/Ct/frames.rgb M001/CtB/frames.rgb
```

Keep all 1,003 input lines in order. Case `i` uses zero-based line index
`floor((i + 0.5) * 1003 / 100)` for `i = 0..99`. Compare the selected prompts
with the runner's manifest. Before scoring, check case ID, prompt, initial noise
and actual execution paths in the run logs. Raw pixels cannot establish a match.

Each file contains headerless uint8 RGB in `[124, 480, 832, 3]` order. The
script computes a single MSE across each whole clip and reports PSNR against
A. A negative `delta_dB` means CtB has lower PSNR than Ct. Exact matches yield
`"inf"` and a null delta. Report the paired changes, mean, median, range and
count at or above 20 dB. Inspect the largest regressions.

Use the same raw RGB scorers for SSIM and LPIPS throughout. For VQA_A, VQA_T,
DOVER++, Q-Align and FIRM-Video, encode all clips with the MP4 settings in the
configuration and run the external scorers. Keep the Mac sample's frame-averaged
MP4 scores separate from this raw RGB comparison.
