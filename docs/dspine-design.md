# DSpine drafts: design note (branch `dspine-drafter`, not for merge)

Goal: serve `tencent/Qwen3.8-27B-DSpine-b16` with `--draft-model`, no new flag,
by extending the DFlash2 draft path. Reference: Tencent/DSpine `dspine_mlx`
(`model.py`, `bridge.py`, `propose.py`), the checkpoint's `config.json` and
safetensors header (read, not downloaded).

## What a DSpine draft is, beside Splash's DFlash2 draft

Same as DFlash2 (no change needed):
- Context: target rows at `target_layer_ids` (layer outputs, as Splash's Qwen
  family captures them; DSpine reads 1, 16, 31, 46, 61), `fc` then
  `hidden_norm`, keys and values per draft layer, RoPE theta 1e7.
- 5 layers, hidden 5120, intermediate 17408, 32 query / 8 KV heads of 128,
  q/k norms, SiLU MLP, mask token 248070, anchor and mask rows from the
  target's token table, the target's head as the draft head.
- Candidates: the 16 best head logits of each proposal row.

Different:
1. **Layer body.** No grouped dynamic convolution (no `attention_dynamic`,
   `*_convolution`, `mlp_dynamic`). Separate q/k/v projections; the
   checkpoint loader packs them into Splash's fused QKV rows.
2. **Block-causal attention** (`draft_block_causal`, `is_causal: true`): a
   block row sees the context and the block rows at or before it. DFlash2's
   block rows see each other both ways. Because DSpine is causal, drafting
   only the first 8 of its 16 trained rows is exact.
3. **Code bridge after every layer** (the "per-position feature"): row t
   reads row t-1. Per layer l: RMS-normalize the layer output (f32),
   project to a 1024-dim code (`early_read_weights[l]`, `read_weight` for the
   last), L2-normalize times sqrt(1024); row 0 takes `sqrt(1024) *
   codebook[anchor]`. Pack codes through `[gate; predecessor_gate; prev]`
   (3 x 512). Message to row t = sigmoid(q_t + p_{t-1} + b) * v_{t-1}; row 0
   gets none. out = raw + rms * `feature_write_weights[l]` . message; then the
   next layer's input norm (or the final norm).
4. **Pairwise scores ("exact sender").** DFlash2 scores an edge from its
   selector rank-256 hidden and two codebooks. DSpine redoes the last write
   with the real predecessor candidate s instead of the predicted code:
   refined(s) = raw + rms * W_last . (sigmoid(q + G_p e_s + b) * A e_s),
   e_s = sqrt(1024) codebook[s]; score(s, c) = normalize(refined(s)) .
   norm_w . head[c]. No selector weights; `out.weight` is all zero.
5. **Window 8192** (`sliding_window`); Splash's kernels compile 2048.

DSpark dynamic verification and ReplaySSM: not needed. Splash already
chooses each cycle's verify rows from measured step costs and the draft's
estimates (`StepCosts::choose`), and already rolls back Qwen3.8-27B's GDN
state with its DFlash2 draft.

## Where it goes (one rule: a draft is layers, a per-position mixer, a score table)

- `ModelDescriptor.mm readDraftLayout`: `architectures` names the kind
  (`DFlash2DraftModel` or `DSpineDraftModel`); the layout gains the kind and
  the bridge's code size and rank. No flag; installer `model-check` takes it
  as is.
- `DraftCheckpoint.cpp`: plan DSpine images (fused QKV, bridge tensors kept
  BF16 as the reference requires, the version scalars checked and dropped).
- `DFlashDraft.cpp addDecode`: the layer's mixer stage is the kind's: DFlash2's
  two convolution stages, or DSpine's bridge after the MLP. Attention takes
  the kind's block mask (new kernel parameter, causal or not).
- Selector: today `draft_select_edges` writes unary + edge parts and the
  tree adds them. Change the interface to one score table [row][pred][cand]
  that the tree reads; DFlash2's edge kernel writes unary + edge, a new
  `draft_dspine_scores` kernel writes the exact-sender scores. The tree,
  verify and sampling code stay shared. This deletes the unary/edge split
  instead of adding a second path beside it.
- No precomputed tables: the reference builds TG/TSV tables (V x 512 and
  V x 1024, about 760 MB BF16 for this vocabulary). Splash computes the
  16 x 16 scores per row directly from the target's head as served (about
  0.5 G multiply-adds a lane a step).
- New Metal kernel `draft_code_bridge` (normalize, shift by one row inside
  each lane's 8 rows, gate, write); its projections run on the existing BF16
  draft linear.

## Decision needed: the window

Option taken unless told otherwise: serve with the kernels' 2048 window and
accept a draft trained for a larger one, as a draft trained for 16 rows is
already served with 8. Below 2048 tokens of context this is exact; past it
the draft sees less than it was trained on, which can only lower acceptance
(the target verifies every token). The real-model check measures acceptance
at 2K and 16K. If it drops, the window becomes a layout value, as a later
change (ring memory per lane grows 4x: about 170 MB at 8192).

## Tests (all in `make check`, no weights)

- `draft_code_bridge` Metal test against a NumPy port of `bridge.py`
  (random tiny shapes, BF16 rounding points as the reference).
- Score-table Metal test: exact-sender scores against a NumPy port of
  `propose.py sampled_table`; DFlash2's scores unchanged (existing
  `draft_selector_metal_test`).
- Block-causal attention: a block row's output does not change when later
  block rows change; DFlash2 (bidirectional) unchanged.
- `readDraftLayout`: the real DSpine config is accepted with no flag; a config
  with a selector and a bridge, or a bridge without `exact_sender`, is refused.
- A tiny random DSpine checkpoint end to end through `DraftCheckpointLoader`
  and `addDecode`, proposals against the NumPy reference greedy chain.

Real-model check (needs the live Splash stopped first): acceptance and
tok/s for Qwen3.8-27B with DSpine against its DFlash2 draft, short runs.
