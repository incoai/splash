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

## Where it goes (one rule: a draft is layers, a per-position mixer, an edge stage)

- `ModelDescriptor.mm readDraftLayout`: `architectures` names the kind
  (`DFlash2DraftModel` or `DSpineDraftModel`); the layout gains the kind and
  the bridge's code size and rank. No flag; installer `model-check` takes it
  as is.
- `DraftCheckpoint.cpp`: plan DSpine images (fused QKV, bridge tensors kept
  BF16 as the reference requires, the version scalars checked and dropped).
- `DFlashDraft.cpp addDecode`: the layer's mixer stage is the kind's: DFlash2's
  two convolution stages, or DSpine's bridge after the MLP. Attention takes
  the kind's block mask (new kernel parameter, causal or not).
- Selector (as built, the smallest change the one rule allows): the tree
  keeps reading unary + edge. The selector takes one edge stage per draft
  kind (`ops::DraftEdges`): DFlash2's `draft_select_edges` from its
  codebooks, unchanged, or DSpine's exact-sender stage, which writes
  edge = exact score - unary. Top-16, tree, verify and sampling stay shared.
- Exact-sender stage (`ops::DraftSenderEdges`, kernels `draft_select_senders`,
  `draft_sender_messages`, `draft_sender_edges`): each predecessor
  candidate's code, then [p; v] and W_last . m_s on the draft's BF16 linear
  over 16 sender rows a proposal row, then each edge as
  (n_o u_c + rms (m_s - m) . T_c) / n_s - u_c, where n_o and n_s are the norms
  of the row's output and of its output redone with s. The sender rows are
  each proposal row's 16 candidates (112 a lane), held in lane shares of 128
  rows, so a 128-row tile's padding stays in the sender tensors and adds no
  lane to the arena.
- Ranking approximation (kept for this revision; measured on real weights
  later): every score is built from bf16 rows where the reference's sampled
  table works on unrounded fp32 ones. u_c is the head's logit of the final
  norm's bf16 rows, as every draft score is. The bridge's output is rounded
  too: the last bridge writes its raw and output rows and each sender's
  write W_last . m_s as bf16. n_o is the norm of the bf16 output row; a
  sender's row is not stored but summed in fp32 from bf16 inputs (raw +
  rms . write) as n_s is taken, and the table term reads bf16 messages.
  Two candidates closer than that rounding may rank the other
  way: 58 of 53,760 candidate pairs in `draft-bridge`, the widest flipped gap
  0.0075 of the edges' RMS, with a case of its own (1.342670 < 1.343750
  here, 1.342514 > 1.341641 in the reference).
- One table (`model::DraftSenderTable`): T, each token's head row through the
  final norm's weight and W_last (V x 512 BF16, 254 MB for this vocabulary;
  1.3 TFLOP, on the draft's plans, 32 head rows at a time). It is built at the
  start, given back with the weights while the engine is idle, and built
  again from the head on the restore, after the images it reads. Its build
  buffers (20.7 MiB) stay with it and are counted in the decode plan, so a
  restore takes back exactly what the release gave and the governor admits
  it from the released bytes even when the cache has filled the limit. A
  failed build gives every buffer back and leaves the table released. The
  rebuild runs on the engine loop: 42 ms warm, 136 ms the first time, about
  50 ms release plus restore on a 40-core Apple10 GPU (synthetic full-size
  Q8_0 head). Every runtime takes the table from `model::startSenderTable`
  and refuses a DSpine model without it; the benchmarks and the oracle call
  it as a start does. Scoring the
  head's rows each step instead would need a gather of every quantized
  format's planes. The reference's second table (V x 1024) is computed per
  step instead (a 128-row projection).
- The draft's RMS norms round each normalized value to bf16 before they
  weight it, as the reference's Qwen3RMSNorm does
  (`ops::NormWeights::roundsNormalized`), and so do its q/k head norms in
  the prepare and context writers (`DraftAttentionShape::roundsNormalized`,
  the `_rounded` kernels). DFlash2 keeps its unrounded kernels. A persisted
  context window holds rows of the rounded hidden norm, so the persistent
  cache namespace names the rule (`DraftStateLayout::roundedContext`): no
  window of the other rule feeds a DSpine draft.
- Bridge kernels (`draft_bridge_read`, `_codes`, `_message`, `_write`); its
  projections run on the existing BF16 draft linear.

## Decision needed: the window

Option taken unless told otherwise: serve with the kernels' 2048 window and
accept a draft trained for a larger one, as a draft trained for 16 rows is
already served with 8. Below 2048 tokens of context this is exact; past it
the draft sees less than it was trained on, which can only lower acceptance
(the target verifies every token). The real-model check measures acceptance
at 2K, 16K and 32K+. If it drops, the window becomes a layout value, as a later
change (ring memory per lane grows 4x: about 170 MB at 8192).

## Tests (all in `make check`, no weights)

- `draft-bridge` Metal test: the bridge against a CPU port of `bridge.py`;
  the sender table, from a Q8_0 head, against the head through the final norm
  and W_last, and again after an idle release and restore; the exact-sender
  edges over the head's logits on a decode step's plans against a CPU port of
  `propose.py sampled_table` (0.9% of the edges' RMS); a close-ranking case;
  the rounded norm on each of its kernels; and a build that fails after the
  table is attached gives everything back. It fails when the code
  projection's parts are swapped or a sender's message is shifted.
- `model-execution-plans`: a DSpine draft's decode arena holds its bridge and
  sender plans, and the sender padding fits the lanes' shares.
- `draft-selector`: DFlash2's selection unchanged.
- `draft-attention`: block-causal rows against a reference; DFlash2's
  bidirectional rows unchanged; each shape's q/k norms follow its rounding
  rule with non-unit weights (0 misses each way).
- `runtime-resources`: a synthetic DSpine model starts through
  `RuntimeResources`; its table has the head's row structure; prompts and
  decodes run through the live arenas with nonzero sender edges, which
  change when the table is zeroed; an idle release and restore give the
  same table, tokens and edges; a runtime refuses the model without its
  table; a rounded context has its own cache namespace.
- `model-configuration` and `draft-preparation`: the real DSpine config is
  accepted with no flag, and a null key read as absent; options the kernels do
  not run are refused; a tiny DSpine checkpoint loads; missing tensors, wrong
  versions and a terminal projection that is not zeros are refused.
- Not built: a check that a live decode's sender edges match a reference
  value by value; `draft-bridge` checks the edges' arithmetic on the decode
  plans, the runtime test that the live decode reads the started table.

Real-model check (needs the live Splash stopped first): acceptance and
tok/s for Qwen3.8-27B with DSpine at 2K, 16K and 32K+ of context, against
its DFlash2 draft; and DFlash2's acceptance and tok/s on the same prompts
against the current build.
