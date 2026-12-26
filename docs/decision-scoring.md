# Decision scoring: `POST /v1/score`

Prefill-only scoring of fixed answers. A client that asks a model a yes/no or
multiple-choice question gets the probabilities of its answers from one
prefill of the prompt, with no decoding. The prompt is rendered and tokenized
exactly as `/v1/chat/completions` does. The answer position is the end of the
assistant turn's opening plus an optional `assistant_prefix` such as
`{"same":`. The labels are the single tokens that may follow there.

## Survey: where things live

| Concern | Where |
| --- | --- |
| HTTP routing, API-key auth, error bodies | `server/server.py` (`do_POST`: path allow-list, auth before body parsing, `_safe_error`/`_error`) |
| Chat request parsing and rendering | `server/frontend.py`: `_prepare_prompt` (model, `reasoning_effort` default, `chat_template_kwargs`, messages, tools) and `_render_prompt` (template, images, tokenization, generation-prompt probe) |
| Reasoning effort `none` | `template_options` sets `enable_thinking=False`. Qwen templates then render the generation prompt as `<|im_start|>assistant\n<think>\n\n</think>\n\n`, an empty closed think block. `_generation_prompt` reports whether the prompt leaves a think block open (`RenderedPrompt.thinking`). |
| Tokenizer | `server/tokenization.py` `PromptTokenizer.encode` (the HF fast tokenizer with `add_special_tokens=False`, reusing tokens at `<|im_end|>` boundaries). Prompts with images go through `_render_image_tokens` (offset mapping) and `_expand_image_pads`. |
| Scheduler | `runtime/engine/Scheduler.cpp`. Phases: queued, waiting_resources, waiting_prefix, prefill, decode, waiting_mask. Priorities: foreground, normal, background. A ragged prefill takes the shortest remaining sequences up to a 2048-row budget. Decode batches up to `maximumBatchWidth` = 4 lanes. `waiting_resources` holds requests without a state cell or KV pages, up to a 30 s resource wait. |
| Prefill and final-position logits | `runtime/model/Runtime.cpp`: ragged prefill, then each finished prompt's final row is copied to row 0 of its decode lane (`ops::RowCopy`) and `encodeInitialSelections` runs the target head into `DecodeTensor::Logits` (fp32, whole vocabulary). Generation runs the policy (sampler) there. A score request (`scoreTokens`) reads the row instead. |
| Sampler | `runtime/ops/Sampling.cpp` (greedy argmax, top-k/top-p, DFlash acceptance). It does not run for score requests. |
| Prefix cache | `runtime/engine/Cache.cpp`, `KvCache`, `StateCache`. KV is cached in 32-token pages. Qwen-Next GDN layers keep recurrent state, which the engine checkpoints at page boundaries (rolling checkpoints every 4096 tokens, junctions where requests diverge, the state before the generation prompt). A later request resumes from the deepest cached boundary of its prefix. |
| KV page lifecycle | Pages are allocated at admission, written by prefill and verify, and published to the prefix cache when a request finishes. They are released to the pool or kept by the cache under LRU. |
| Images | The frontend resizes images and expands placeholders into image spans. The engine runs the vision tower during prefill and injects image rows at the span positions. The prefix cache keys image blocks by content digest. |
| `/status` counters | Native JSON (`runtime/engine/Status.cpp`: scheduler, requests, metrics) plus frontend sections (`server/frontend.py` `status`). |

## Design

Splash already has a score-only native request: `EngineRequest.scoreTokens`.
The prompt is prefilled to its end, no token is generated, and the raw fp32
logits at the requested token ids are returned in `DoneEvent.score.optionLogits`.
`/v1/judgments` and `/v1/systemone` use it with a fixed prompt shape.
`/v1/score` reuses it with Chat's own rendering and adds a full-vocabulary
readout.

1. **Native readout.** When a score request's last prompt chunk completes,
   `Runtime.cpp` reads the fp32 logits row of the final position. From it,
   besides the label logits, it computes:
   - the log-sum-exp over the whole vocabulary (248 320 tokens, fp64
     accumulation),
   - the 20 highest logits, with ties broken toward the lower id.

   The engine carries both as one `ScoreReadout`, the `DoneEvent`'s
   `score`. The native protocol (version 22) appends
   `f64 log_normalizer, u32 top_count, u32 ids[], f32 logits[]` after the
   option logits, only when there are option logits; generation Done events
   keep their bytes. CPU cost is about 1 ms per score request.
2. **Rendering.** `prepare_score` calls `_prepare_prompt` and `_render_prompt`,
   the same calls Chat uses, so the template, reasoning default, images and
   tokens are identical. A score of a prompt that opens a think block is
   refused, because the answer would sit inside it; a read takes it (Reading a
   prompt, below). A model that opens its reasoning itself
   (Flint: its template has no thinking switch, `/status` `reasoning_switch`
   false) would open it right after the generation prompt, so an empty think
   block, `<think></think>`, comes first, as `/v1/judgments` and
   `/v1/systemone` read their slots after it; a prefix that starts with
   `<think>` replaces it. The assistant prefix is appended to the rendered
   text, and the result must extend Chat's tokens unchanged.
3. **Labels.** Each label must be exactly one token in its position: the
   prompt text plus prefix plus label must tokenize as the prompt tokens plus
   one token. The same check is used for `/v1/judgments` answer slots. A
   failing label gets a 400 with its token breakdown. `label_token_ids`
   bypasses the text check.
4. **Batch invariance.** A prefill command that contains a score request runs
   split-free (`QwenTargetPrefillBuffers::splitFree`), so a row's bits depend
   neither on where its prompt is cut nor on the rows beside it. A cold
   prompt's last chunk holds up to 2,048 rows, a cache-resumed tail a few
   dozen, and a ragged prefill other requests' rows too; in a MoE model a
   reordered sum can flip an expert choice. Split-free:
   - Projections (`ops::LinearWorkload::splitFree`): chunks of up to 32 rows
     use the decode tile with a single K pass, whose outputs equal the large
     prefill tile's bit for bit, instead of a K split that reorders fp32 sums.
   - MoE experts (`MoeConfig::stagedTiles`, function constant
     `MOE_CONSTANT_STAGED_ONLY` of `moe_gguf.metal`): every expert tile runs
     its pass's matmuls, not the column tile an expert's lone tile of one or
     two rows takes otherwise, and no int8 passes run.
   - Attention (`PagedAttention::plan`, `RelativeAttention::plan`): one
     history split a sequence. `attentionSplits` otherwise picks by the tiles
     a sequence holds in the command, so a cold prompt and its cached tail sum
     the same keys in different orders. Where a chunk runs in parts, each part
     takes one split and one pass too.
   - GDN layers (`ExecutionPlans::gdnPrefill`) scan by tokens at any rows. From
     a number of rows a GPU core on, a prompt's other chunks scan in blocks that
     start with the run's first row, so their rounding follows the cut.
   - Qwen4's PLE lead stays whole, its block lists are ranked in bf16 rather than
     by INT8 codes and read alone rather than in pairs, and its hyper-connection
     norms run the loaded kernel at any rows. Each is a choice by the chunk's rows
     otherwise.
   - The first-token head (`addHeadBatch`) runs `scoreLinear()` where a score
     request reads one of its rows.
   - Inkling-2-Mini's attention projections and message gates
     (`ExecutionPlans::messageGate`) take the same plans at any row count; its
     block residual mixes run one kernel at any rows for every request.

   With int8 cached GDN states (`--cached-states int8`, the default), a
   prefill continues past each capture from the capture's decoded codes, as a
   request restored from it does. This applies to every prefill, Chat's too:
   it changes Chat's bits with int8 states, not its speed (one small dispatch a
   capture). The command also runs on the GPU alone: the Neural Engine's fp16
   share of a dense FFN would make the logits depend on its split.

   Measured on Qwen3.6-35B-A3B (M3 Ultra, 1.7.4), the same score cold and
   cached differed by up to 1.05 in a label logprob before these plans, and 4
   or 8 concurrent requests against the same one alone by up to 0.85. With
   them, cold, cached, alone and concurrent are bit-identical on
   Qwen3.6-35B-A3B, Qwen3.8-27B and Inkling-2-Mini (documents of 1K-12K
   tokens; measured and fixed by Carlo Arpini). Limits:
   - A prefix cached by a Chat request was computed on Chat's plans, so a
     score that resumes from it can differ from the same score cold. A
     `cache_salt` that only score requests send keeps them apart.
   - A Chat request that shares a command with a score request runs
     split-free too.
   - With int8 cached GDN states, where a prefill rounds through its codes
     depends on the schedule as well as the prompt. The planned checkpoints
     (`plannedCheckpoints`) start one prefill chunk past where a request
     resumed, so which of them exist depends on what the cache held at
     admission; a shared-prefill boundary exists only while a peer with the
     same prefix is queued; and a disposable checkpoint is skipped when the
     same command reaches a later boundary. A score can then move with how
     the scheduler cuts and groups prompts: the same 64 letters sent as 16
     single requests in flight and as batches of 16 gave identical scores
     for 48-50 of them, up to 1.94 apart in a label logprob, with no label
     flipped (Qwen3.6-35B-A3B, M3 Ultra; measured by Carlo Arpini). With
     `--cached-states exact` a capture is a copy and all 64 were identical.
     Scores that must be bit-identical under load need
     `--cached-states exact`.
   - The staged expert pipelines are not warmed at start: the first score
     request after it compiles them (1-2 s).
   - Qwen3.8-Flash-Next takes these plans where they apply, but its float
     router and sparse attention keep theirs, and it has not been measured
     with them, so its scores are not guaranteed to be invariant.
5. **Scheduling.** A score job goes through the same scheduler as any prefill:
   priorities, ragged prefills and decode share. It never decodes and never
   drafts, so DFlash does not run. It releases its lane when its prefill
   ends. Its KV is admitted as any request's with no output: on a target
   whose KV can spill, a prompt that does not fit beside the other lanes
   spills to the SSD cache (or is refused with `kv_disk_quota` or
   `kv_write_budget`), and its readout is the same.
6. **Images.** Images are allowed. Score requests were text-only before;
   prefill encodes images the same way for scoring as for generation.
7. **Cache.** The job's `generation_prompt_tokens` is Chat's generation prompt
   plus the prefix tokens. Its reusable state therefore stays before the
   assistant turn, where a Chat request with the same messages or another
   score request with a different prefix resumes.
8. **Readout math (server).**
   - `logprob` = logit − log_normalizer: full-vocabulary log-softmax at T = 1,
     no penalties.
   - `prob` = softmax over the labels' logits / `temperature`.
   - `label_mass` = Σ exp(logprob) over the labels.
   - `argmax` = the label with the highest logit.
   - `top_k` = the first `return_top_k` (at most 20) of the native top tokens.
9. **Counters.** `/status` gains `score.score_requests`,
   `score.score_prompt_tokens` and `score.score_cached_tokens`, and
   `latency.score_request` is a latency histogram.

Chat and the other existing endpoints are unchanged. Done events for
generation keep their bytes, and only score jobs read the new fields.

## API

### `POST /v1/score`

```bash
curl -s http://127.0.0.1:8001/v1/score \
  -H "Authorization: Bearer $SPLASH_API_KEY" -H 'Content-Type: application/json' -d '{
  "model": "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL",
  "messages": [
    {"role": "system", "content": "Compare two products. Answer with JSON {\"same\": true|false, \"difference\": \"...\"}."},
    {"role": "user", "content": "A: Bosch GSR 12V-15, 2x2Ah\nB: Bosch GSR 12V-15 Professional, 2 batteries 2.0 Ah"}
  ],
  "assistant_prefix": "{\"same\":",
  "labels": [" true", " false"],
  "return_top_k": 5
}'
```

```json
{
  "object": "score",
  "model": "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL",
  "labels": [
    {"label": " true", "token_id": 830, "logprob": -0.021, "prob": 0.979, "logit": 31.2},
    {"label": " false", "token_id": 895, "logprob": -3.87, "prob": 0.021, "logit": 27.4}
  ],
  "label_mass": 0.9998,
  "argmax": " true",
  "top_k": [{"token_id": 830, "token": " true", "logprob": -0.021}],
  "usage": {"prompt_tokens": 96, "cached_tokens": 64},
  "timing": {"queue_ms": 0.4, "prefill_ms": 61.0, "total_ms": 61.4}
}
```

Fields:
- `messages`: as in Chat, including images but not videos.
- `tools`: optional, as in Chat. The template renders them into the prompt, so
  a score request with an agent's system prompt and tools starts as that
  agent's requests do.
- `reasoning_effort` and `chat_template_kwargs`: as in Chat. The server's
  `--default-reasoning-effort` applies, and thinking must end up disabled.
- `assistant_prefix`: optional text after the assistant turn's opening (after
  the empty think block for a model that opens its reasoning itself).
- `labels`: two or more labels, each one token in that position, or
  `label_token_ids`, which overrides the text labels. A request without both
  is a read: it prefills its prompt only and answers usage and timing
  (Reading a prompt, below).
- `temperature`: optional, default 1. It divides only the label logits used
  for `prob`.
- `return_top_k`: optional, 0 to 20.
- `priority` and `timeout`: as in Chat.
- `cache_salt`: as in Chat. The request shares cached prompts only with
  requests of the same salt.

Whether a label carries a leading space depends on the tokenizer and on what
the model writes. For Qwen3.6/3.8, `{"same":` followed by ` true` is the
tokenization of the model's own output `{"same": true`. A label that is not
one token gets a 400 that lists its tokens:

```json
{"error": {"message": "each label must be exactly one token after the assistant prefix",
  "type": "invalid_request_error", "code": "invalid_request_error",
  "details": {"labels": [{"label": "true false", "tokens": [{"id": 1866, "text": "true"}, {"id": 895, "text": " false"}]}]}}}
```

### Warming an agent's prompt

A score request prefills its prompt and decodes nothing, and the prefix cache
keeps that prompt as it keeps any other. One that carries an agent's system
prompt and tools therefore warms the agent's next requests: they resume from
the cache up to where their own messages begin. Its labels only have to be
valid; their probabilities do not matter here. An agent that sends a
`cache_salt` warms its requests only with a score request of the same salt.

```bash
curl -s http://127.0.0.1:8001/v1/score -H "Authorization: Bearer $SPLASH_API_KEY" \
  -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "system", "content": "You are a coding agent. ..."},
               {"role": "user", "content": "ping"}],
  "tools": [{"type": "function", "function": {"name": "read_file",
             "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
  "labels": [" yes", " no"],
  "reasoning_effort": "none"
}'
```

### Reading a prompt

A request without `labels` and without `label_token_ids` only reads its prompt:
the rule underneath is that a request that asks for no output tokens reads its
prompt, and score tokens, when it has them, add the readout at its end. A read
renders and prefills its prompt exactly as a score would, leaves its state in
the prefix cache as a score does, and answers with `usage` and `timing` only.
It runs the normal plan, not split-free: it reads no logits out, so nothing of
it depends on the requests beside it. `temperature` and `return_top_k` shape a
score's answer, so a read with either gets a 400. A read without
`assistant_prefix` also takes a prompt that opens a think block, as an agent's
requests at the default effort do: it prefills the prompt as Chat sends it and
appends nothing, not even the empty think block. A read with a prefix, which
would follow the reasoning, is refused as a score is.

A client reads ahead with it: it sends the turn it is about to send, such as
the draft a user is typing, and the real request finds that prompt cached and
reads only what changed. A batch may mix reads and scores. Splash's chat page
reads its draft this way after half a second without typing, with one read at
a time: a newer draft cancels the older read, and pressing enter on another
text cancels it too.

```bash
curl -s http://127.0.0.1:8001/v1/score -H "Authorization: Bearer $SPLASH_API_KEY" \
  -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Draft the reply: my flight is delayed again"}],
  "reasoning_effort": "none"
}'
```

```json
{"object": "score", "model": "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL",
 "usage": {"prompt_tokens": 42, "cached_tokens": 0},
 "timing": {"queue_ms": 0.3, "prefill_ms": 18.2, "total_ms": 18.5}}
```

### Choice by letter

```bash
curl -s http://127.0.0.1:8001/v1/score -H "Authorization: Bearer $SPLASH_API_KEY" \
  -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the product?\nA) drill\nB) battery\nC) charger\nD) accessory\nAnswer with the letter only."}],
  "labels": ["A", "B", "C", "D"]
}'
```

### With an image

```bash
IMG=$(base64 -i product.jpg)
curl -s http://127.0.0.1:8001/v1/score -H "Authorization: Bearer $SPLASH_API_KEY" \
  -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}},
    {"type": "text", "text": "Is this a cordless drill? Answer yes or no."}]}],
  "labels": ["yes", "no"]
}'
```

### Batch

`{"requests": [ ... ]}` scores up to 64 independent requests in one call. A
top-level `model`, `priority` and `cache_salt` apply to every item. All jobs are submitted
together. Prompts that share their beginning, such as our product against
1–3 candidates, are prefilled once up to the shared boundary: the engine lets
later requests wait for the first one's state there (`waiting_prefix`). The
response is `{"object": "list", "data": [ ...one score result per request ]}`;
items may mix reads and scores, and a read's entry holds its `usage` and
`timing` only.

### `POST /v1/decisions`

Several single-token questions over one shared input. Each question becomes a
score request whose user message is the input followed by the question. The
input's tokens are therefore a common prefix the cache computes once.
- `yes_no` asks for one word, yes or no.
- `choice` lists its options as letters A–H.
- `score` lists its levels as 0–9.

`model`, `priority`, `timeout`, `reasoning_effort`, `chat_template_kwargs`
and `cache_salt` apply to every question's score request.

```bash
curl -s http://127.0.0.1:8001/v1/decisions -H "Authorization: Bearer $SPLASH_API_KEY" \
  -H 'Content-Type: application/json' -d '{
  "system": "You classify product listings.",
  "input": "Listing: Bosch GSR 12V-15 Professional cordless drill, 2x 2.0 Ah battery, charger, case",
  "reasoning_effort": "none",
  "questions": {
    "is_tool": {"type": "yes_no", "question": "Is it a power tool?"},
    "category": {"type": "choice", "question": "Which category fits best?",
                 "options": ["accessory", "drill", "battery", "charger"]},
    "completeness": {"type": "score", "question": "How complete is the listing?",
                     "levels": ["poor", "fair", "good"]}
  }
}'
```

```json
{"object": "decisions", "model": "...",
 "answers": {
  "is_tool": {"type": "yes_no", "answer": "yes", "p_yes": 0.998,
              "probabilities": {"yes": 0.998, "no": 0.002}, "label_mass": 0.97},
  "category": {"type": "choice", "answer": "B", "option": "drill",
               "probabilities": {"A": 0.01, "B": 0.98, "C": 0.005, "D": 0.005},
               "legend": {"A": "accessory", "B": "drill", "C": "battery", "D": "charger"}, "label_mass": 0.99},
  "completeness": {"type": "score", "answer": 2, "level": "good", "expected": 1.93,
                   "probabilities": {"0": 0.01, "1": 0.05, "2": 0.94},
                   "legend": {"0": "poor", "1": "fair", "2": "good"}, "label_mass": 0.98}},
 "usage": {"prompt_tokens": 410, "cached_tokens": 192}}
```

`label_mass` shows how much of the model's next-token probability falls on
the expected answers. A low value means the model would rather write
something else, for example a capitalized "Yes"; such a question deserves
rewording before its probabilities are trusted.

## Limits

- Labels must be single tokens. A multi-token answer needs a prefix that ends
  where the answers diverge, or `label_token_ids`.
- Bit-identical results across packing and cache need the prefix rows to come
  from score prefills, or from prefill chunks of more than 32 rows. A prefix
  that a Chat request computed in small chunks carries its K-split rounding,
  which a score request resuming from it inherits.
- With the default `--cached-states int8`, a score can also depend on how the
  scheduler cuts and groups prompts (see Batch invariance); bit-identical
  scores under load need `--cached-states exact`.
- Score requests occupy a lane only during prefill. They follow the same
  priority and decode-share rules as Chat prefill.
