# API

Splash serves OpenAI's Chat Completions, Completions and Responses APIs and
Anthropic's Messages API. OpenAI SDKs take the base URL
`http://127.0.0.1:8000/v1` and Anthropic SDKs `http://127.0.0.1:8000`, on the
port `--port` sets. Any API key works unless the server
[requires one](server.md#network-and-authentication).

`model` names the served model or one of its
[aliases](server.md#api-model-aliases), as `/v1/models` lists them; another name
returns 404. Chat, text completion and Responses requests may leave it out or
empty; Messages requires it.

## Endpoints

| Method and path | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/completions` | OpenAI text completions |
| `POST /v1/responses` | OpenAI Responses |
| `GET`, `DELETE /v1/responses/{id}` | A stored response ([Responses state](#responses-state)) |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/messages/count_tokens`, `/v1/chat/completions/count_tokens` | A request's prompt tokens, images included, as `{"input_tokens": N}`, without inference |
| `GET /v1/models`, `/v1/models/{id}` | The served model and its aliases: the context limit, the input it takes (`input_modalities`), what a request may carry (`limits`: `request_bytes`, `images`, `image_bytes`, `image_source_pixels`, `image_jpeg_source_pixels`, `image_aspect`, `pdf_bytes`, `pdf_pages`) and what [reasoning efforts](server.md#default-reasoning-effort) do |
| `POST /tokenize`, `/apply-template` | A text's tokens, or a conversation's rendered prompt, without inference |
| `POST /v1/judgments`, `/v1/systemone` | Scores over fixed answers ([judgment contracts](#judgment-contracts)) |
| `POST /v1/memory/release` | Frees the model's memory now, as `--idle-release` does; the next request loads it again. No body, or `{}`. Answers `200` with `{"released": true, "weights": …}`; `409 engine_busy` while a request runs or the weights load; `503 engine_busy` when the engine does not answer within 5 s; `503 engine_recovering` or `server_shutdown`; `500 engine_failed` once the engine has stopped for good |
| `POST /v1/gpu-share` | Sets `--gpu-share` while the server runs. The body is `{"percent": P}`, 50 to 100. Answers `200` with `{"gpu_share": …}`; `202` when the engine takes it only after a long command; `400` for another body, `401` without the key, `415` for a body not sent as JSON; `503 engine_busy`, `engine_recovering`, `server_shutdown` or `runtime_unavailable` |
| `GET /status`, `/metrics` | JSON status and Prometheus metrics ([status](#status-readiness-and-metrics)) |
| `GET /health` | 200 while the server answers; public |
| `GET /ready` | 200 while the server takes requests, else 503; public |
| `GET /` | The chat page; public, off with `--no-webui` |

## Request fields

A field set to `null` counts as left out, also inside messages and content blocks.
In tool arguments, schemas and template variables `null` is a value.

Chat Completions, text completions, Responses and Messages share these fields:

| Field | Meaning |
| --- | --- |
| `stream` | Stream server-sent events. In Chat and text completions `stream_options.include_usage` adds usage to the stream. |
| `priority` | `foreground`, `normal` (the default) or `background`. Higher ones run first; one that waits moves up a level every 10 seconds, so a `normal` request makes progress about every 10 s beside steady `foreground` work and a `background` one every 20 s, as long as higher ones leave it one of the `--max-concurrent-requests` places. |
| `timeout` | Seconds the request may take from its arrival, then 504 `request_timeout`. It can only shorten `--request-timeout`. |
| `seed` | A 64-bit integer; random when left out or `-1` ([repeating an output](#repeating-an-output)). |
| `stop` | A string or up to four, each at most 16,384 characters. Messages takes `stop_sequences`, up to four, none of whitespace alone. A stop ends the output wherever it occurs, inside the reasoning, a [tool call](#tool-calls) or structured output too, which is then cut. |
| `return_progress` | With `stream`: report how far the prompt is read ([streaming](#output-limits-and-streaming)). |
| `ignore_eos` | Generate up to the output limit, for benchmarks ([output limits](#output-limits-and-streaming)). |
| `cache_salt` | A nonempty string. Only requests with the same salt share cached prompts; use one per user to keep them apart, or a fresh one to have a prompt computed anew. Encoded images are shared all the same. `"cache_prompt": false` does not turn caching off. |

What a request sends is text to the model, never one of its control tokens: a
`<tool_call>`, `<think>` or `<|im_end|>` in a message, a tool result or a
definition reaches the model as those characters. A reply is read the same way:
only a tag's own token ends the reasoning or opens a call, not text that spells
it. A U+0000 or lone surrogate in a request becomes U+FFFD.

### Chat Completions

Besides the shared fields and [sampling](#sampling): `messages`, `tools`,
`tool_choice` and `parallel_tool_calls` ([tool calls](#tool-calls)),
`response_format` ([structured output](#structured-output)),
`max_completion_tokens` or `max_tokens`, and for reasoning:

- `reasoning_effort`: `none` (or `off`), `minimal`, `low`, `medium`, `high`,
  `xhigh` or `max`;
- `chat_template_kwargs`: variables for the model's template. `enable_thinking` may
  also stand at the top level; sent both ways, the two must agree ([reasoning
  effort](server.md#default-reasoning-effort));
- `thinking_token_budget` ([thinking token budget](server.md#thinking-token-budget));
- `preserve_thinking`: whether earlier turns keep their reasoning in the prompt.
  Qwen3.6 keeps it only with `true`, Qwen3.8 and Qwen4 unless it is `false`.

The reply's reasoning comes in `reasoning_content`, beside `content`. **Send it
back with the assistant's message** (as `reasoning_content` or `reasoning`): over a
history without it, Qwen3.8 and Qwen4 often stop reasoning. A history tool call
whose `arguments` are not a JSON object is kept as text, or with Mistral 5 as a
call. Message content may also
hold Responses' `input_text`, `output_text` and `input_image` parts and a
`refusal`, which is text. `n` other than 1, `logprobs: true`, `top_logprobs` and
`continue_final_message: true` return 400.

### Text completions

`prompt` is one string, in which special-token strings count as tokens, or one
array of token IDs. The model's BOS is added unless the string has it, so what
`/apply-template` returns can be sent as it is. There is no chat template,
reasoning, tools or images. `max_tokens` defaults to 16. Batched prompts,
`suffix`, `echo`, `logprobs`, `best_of` and `n` other than 1 are refused.

### Responses

Takes `input`, `instructions`, `tools`, `tool_choice`, `parallel_tool_calls`,
`reasoning.effort`, `thinking_token_budget`, `text.format`, `max_output_tokens`,
the [sampling](#sampling) fields, Chat's `ignore_eos`, `chat_template_kwargs` and
`preserve_thinking`, and `store` and `previous_response_id`
([Responses state](#responses-state)). Reasoning comes back as `reasoning` items.
`conversation`, `background: true` and `truncation` other than `disabled` return
400; `context_management` changes nothing.

`tools` holds functions, custom tools, `tool_search` and `namespace` groups:

- Tools that OpenAI's servers run (`web_search`, `file_search`,
  `code_interpreter`, `image_generation`, a remote `mcp` server) return 400:
  Splash runs no tool itself. Offer a function your client runs instead.
- A custom tool, such as Codex's `apply_patch`, reaches the model as a function of
  one string, `input`; its `format` grammar is described to the model, not enforced.
  Calls come back as `custom_tool_call` items, answered by `custom_tool_call_output`
  items, and `tool_choice` `{"type": "custom", "name": ...}` names one.
- `tool_search` needs `"execution": "client"`. A call comes back as a
  `tool_search_call`, and the `tools` of your `tool_search_output` are offered
  from there on.
- An `additional_tools` input item offers its `tools` from where it occurs; one
  that declares a tool again replaces it.

A last input item `{"type": "compaction_trigger"}` asks for a summary to go on
from. The answer is one `compaction` item, whose `encrypted_content` holds the
summary in plain text; send it back in place of what it sums up. `tool_choice`,
`text.format` and `stop` do not apply. An answer without a summary fails with
`invalid_model_output`, and one the output limit cuts is `incomplete` with an
empty `output`. Another provider's `compaction` item returns 400.

### Messages

Takes `max_tokens`, `system`, `messages`, `tools`, `tool_choice` (`auto`, `any`,
`tool` or `none`, with `disable_parallel_tool_use`), `stop_sequences`, the
[sampling](#sampling) fields, Chat's `ignore_eos` and `chat_template_kwargs`,
`thinking` and `output_config`. Every tool is shown to the model, `defer_loading`
ones too. A system message's `tool_addition` and `tool_removal` blocks change the
tools from there on. A `tool_result`'s `tool_reference` blocks name the tools
found.

Thinking: `{"type": "enabled", "budget_tokens": N}` and `{"type": "adaptive"}`
reason at `output_config.effort`, one of `low`, `medium`,
`high` (the default), `xhigh` and `max`, while `{"type": "disabled"}` and an
omitted `thinking` ask for none, under which the Qwen families do not reason;
Flint, whose model decides each turn, and Inkling 2, which still reasons briefly,
may, and Mistral 5 and Muse Glimmer reason at `low` ([default reasoning
effort](server.md#default-reasoning-effort)). Enabled thinking requires `budget_tokens`,
an integer of at least 1024, which caps it ([thinking token
budget](server.md#thinking-token-budget)). `chat_template_kwargs`'
`enable_thinking` outranks `thinking`.

Reasoning comes back in `thinking` blocks. With `thinking.display` `omitted` or
`updates` a block has no text, and its reasoning travels encrypted in its
`signature`; send the block back and the model has its reasoning again. A
signature of another provider keeps only the block's visible text.

Structured output is `output_config.format` (or `output_format`) with a JSON
schema. In `context_management` only a `clear_thinking_20251015` edit with
`keep: "all"` has an effect: it sets `preserve_thinking`.

### Tokens and templates

`POST /tokenize` takes `{"content":"hello","add_special":false}` and returns
`{"tokens":[...]}`. Special-token strings count as tokens; `parse_special:false`
and `with_pieces:true` are not supported. `POST /apply-template` takes Chat's
`messages`, `tools` and reasoning fields and returns `{"prompt":"..."}`;
`add_generation_prompt` defaults to true. Images appear as placeholders.

To count a request, use `count_tokens`, not `/tokenize` on its rendered prompt:
only the first counts images, text that quotes a tag and replies this server
generated as the model reads them. All of these run without inference, also for
prompts longer than the context, and the count endpoints and `/apply-template`
take `cache_salt`.

## Request limits and timeouts

| Limit | Value |
| --- | --- |
| Request body | 128 MiB, or `--max-request-size`; larger returns 413. A `Content-Length` is required |
| Bodies of all requests together | 512 MiB, or twice `--max-request-size` if more; beyond, 503. Images count until their request ends |
| JSON nesting | 128 levels |
| Request line and headers | 30 seconds to arrive; past 4 KiB, 30 seconds without data |
| Upload | 30 seconds without data, and 30 seconds plus the body at 512 KiB/s in all (286 seconds for 128 MiB); then 408 |
| Requests at once | `--queue-size`; beyond, 503 |
| Connections at once | `--queue-size` + 64, 96 by default; beyond, a fixed 503 `frontend_overloaded` |
| Client that stops reading | 30 seconds, then its request ends |

Besides these, the JSON of a large body can take twice its size in memory while it
is read, outside `--max-memory`, and up to 40 times its size where it is all small
lists or objects. Images and the model's context have limits of their own.

A connection carries one request: every response says `Connection: close`. A
request ends when its client disconnects, and also when the client closes its
sending side, as `nc` does at the end of its input, or stops answering for 60
seconds.

## Sampling

Chat, text completions, Responses and Messages sample with `temperature`
(in [0, 2]), `top_p` (in (0, 1]), `top_k` (a positive integer, 0 or
-1), `min_p` (in [0, 1]), `presence_penalty` and `frequency_penalty` (0, in
[-2, 2]) and `repetition_penalty` (1, positive). The defaults of `temperature`,
`top_p`, `top_k` and `min_p` are the ones the served model's family publishes in its
`generation_config.json`, with thinking or without: 1.0, 0.95 and 20 for the
Qwen families and Flint, but 0.6, 0.95 and 20 for Qwen3.5-122B-A10B, for
Inkling-2-Mini `temperature` 1.0, `top_p` 1.0 and `top_k`
0, so that it samples over every token, and 1.0, 0.95 and 64 for
Muse-Glimmer-1.5-30B (its file's, and its GGUF's `general.sampling` keys). `min_p` is
0 for all of these. Mistral 5's are 1.0, 1.0 and 0 with a `min_p` of 0.005, without
which it can write one call over and over. The
publishers set no penalties: a
model card's other settings, such as Qwen's for thinking off (`temperature` 0.7,
`top_p` 0.8, `presence_penalty` 1.5), are yours to send or to set with
`--sampling-default`:

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --sampling-default temperature=0.6 --sampling-default presence_penalty=1.5
```

A value a request sends wins over the server's default; one out of range returns
400. After temperature, `min_p` drops tokens less likely than `min_p` times the
most likely one, `top_k` keeps the most likely (all at 0 or -1), and `top_p` the
fewest of those that sum past it. A temperature of 0, or a `min_p` or `top_k` of 1,
is greedy; one between 0 and 0.01 counts as 0.01. The draft changes no
probabilities.

**Leave the penalties out of a turn that may call tools**, or make its tools
strict. They count every token of the prompt or the output, a call's syntax too,
so they can delay calls, change copied names or, on Muse Glimmer, spoil the
calls. `logit_bias` is not supported: a non-empty one returns 400. Messages takes
the penalties and `min_p` too, though Anthropic defines none.

### Repeating an output

The same greedy or seeded request can give different text from run to run, even
alone on an idle server, as on other engines that batch requests: how rows are
grouped moves the last bits of the scores, and near-ties fall the other way. The
probabilities stay exact. To repeat an output:

- start the server with `--verify-rows all`;
- send one request at a time, with memory to spare;
- give each request a fresh `cache_salt`, so that it does not start from the
  cache, or let every run find the same prefixes cached.

`--activations bf16` and `--disable-ane` remove more causes: rounding that follows
the size of a batch, and a Neural Engine that pauses or stops while serving. Memory
that runs short, or experts that stream from the SSD, can still change an output;
`/status` counts the first in `cache.capture_cuts` and `scheduler.replans`.
A `seed` draws the same random numbers in every run.

## Output limits and streaming

Chat's `max_completion_tokens` or `max_tokens`, Responses' `max_output_tokens`, and
text completions' and Messages' `max_tokens` cap the output. A larger value than
the context has room for is lowered to it, and a [thinking token
budget](server.md#thinking-token-budget) keeps its share. Left out of Chat or
Responses, the output may use all the context the prompt leaves, so set a limit
where a client has none of its own.

A response the context ends finishes as one its limit ends; Messages then says
`model_context_window_exceeded`, not `max_tokens`. So does one whose KV the SSD
cache or memory holds no further ([KV on the SSD](server.md#kv-on-the-ssd)).
Messages refuses a final assistant message (prefill) with 400.

`"ignore_eos": true` makes the model go on until its limit or a stop string, for
benchmarks. It cannot be combined with a grammar: constrained tool calls,
`tool_choice` `none`, structured output or, on Muse Glimmer, a
`thinking_token_budget` of 0 return 400.

**Keepalives.** A stream that waits sends a keepalive about every two seconds, some
of them SSE comments. They show that the connection is open, not that the prompt
advances.

**Progress.** With `"stream": true` and `"return_progress": true` the server
reports how far the prompt is read, before the first output:

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Explain speculative decoding."}],
    "stream": true,
    "return_progress": true
  }'
```

Events then carry `prompt_progress` at their top level: `total`, `cache` (tokens
from the cache), `processed` (tokens read, the cached ones included) and
`time_ms` since reading began. Chat sends it on chunks with an empty delta, text
completions on chunks with empty text, Responses on `response.in_progress` and
Messages on `ping`. Waiting in the queue does not count. The numbers move as each
piece of the prompt is done, which can take a while.

**Cancelling.** Close the stream. Behind a proxy the request ends only when the
proxy closes its own connection; `requests.cancelled` and `active_requests` in
`/status` show it.

### Usage and timings

| | Chat | Responses | Messages |
| --- | --- | --- | --- |
| Prompt tokens | `prompt_tokens` | `input_tokens` | `input_tokens`, without the cached ones |
| From the cache | `prompt_tokens_details.cached_tokens` | `input_tokens_details.cached_tokens` | `cache_read_input_tokens` |
| Spent reasoning | `completion_tokens_details.reasoning_tokens` | `output_tokens_details.reasoning_tokens` | `output_tokens_details.thinking_tokens` |

Responses' `cache_write_tokens` is always 0, and Messages has no
`cache_creation_input_tokens`: caching costs nothing. Beside the cached tokens
stand:

- `prefix_tokens`: how far the prompt matched the cache; what lies past
  `cached_tokens` was read again;
- `state_source`: `"memory"`, `"disk"` or null;
- `reuse_end` and `reuse_end_tokens`: why and where the reuse stopped:
  `"nothing_matched"`, `"prefix_end"` (the prompt differs from there on),
  `"kv_without_state"` (more matched, but no point to resume from was kept) or
  `"disk_read_failed"`;
- `lost_state`: true when a point it could have resumed from was given up.

Every API also returns llama-server's `timings`, in a stream with its last events:
`prompt_n` (tokens read), `cache_n` (tokens from the cache), `prompt_ms`,
`prompt_per_second`, `predicted_n`, `predicted_ms` and `predicted_per_second`, and
for a drafted request `draft_n` and `draft_n_accepted`. The times start when the
engine starts the request and leave out the queue; the rates count only the tokens
of their interval, and one that cannot be given is 0. Chat and text completions
also return `metrics`: `request_latency` (with `ttft_ms`), `speculation` (the
draft's counts and `cycles`) and `cache` (with `deduplicated_tokens`, whose KV was
swapped for a cached copy).

### Going on from a reply

A next request that sends the reply back as it came starts right after it: a Chat
client with the assistant's message, a Responses client with
`previous_response_id` or the output items, a Messages client with the assistant's
turn. Keep it so:

- Send the reasoning back, and do not edit the reply, change a call's arguments or
  reorder them. Otherwise the prompt is read again from there.
- Send the same `tools` in the same order, the keys of their schemas too: the model
  reads them as sent, before the conversation, so another order reads all of it again.
- The model's template decides whether earlier reasoning stays: Qwen3.6 drops it
  after the next user message, unless `preserve_thinking` is true.
- Prompt token counts may differ by a few from the text's own, as the reply counts
  as the tokens the model wrote.
- A reply that was cancelled or cut by a `stop` string is reused up to about where
  it ended.

## Tool calls

With `tool_choice` `auto` the model writes its calls freely, and Splash reads them
from the format its chat template teaches. A grammar holds the output to the
format when

- `tool_choice` is `required` or names a tool;
- `tool_choice` is `none`, which shows the tools but prevents calls;
- `parallel_tool_calls` is `false`;
- a tool is `"strict": true`;
- the request also sets a response format.

It then holds each call to a declared name, and a strict tool's arguments to its
schema; other tools' arguments stay free. A Responses tool without `strict` is not
strict. Splash does not check calls against their schemas: your client reports
what its tool rejects.

If an agent stops in the middle of its thinking, see [strict
thinking](server.md#strict-thinking).

### Argument types

Most models write arguments as text, which Splash converts by the types your tool
declares:

- A parameter that cannot be a string takes the JSON its text spells; text that is
  not JSON stays text. For a boolean or null, `True`, `False` and `None` read too.
- One that may be a string becomes another type only when its text is JSON of a
  type it also declares.
- One without a declared type stays text, and so does one the tool does not declare,
  unless `additionalProperties` gives its type.

| Declared type | Text | Argument |
| --- | --- | --- |
| `integer` | `42` | `42` |
| `integer` | `4.5` | `4.5` |
| `number` | `2.0` | `2` |
| `boolean` | `True` | `true` |
| `["string", "number"]` | `12` | `12` |
| `["string", "number"]` | `12:00` | `"12:00"` |
| `["string", "integer"]` | `0800` | `"0800"` |
| `str` | `42` | `"42"` |
| `any` | `7` | `"7"` |
| not declared | `7` | `"7"` |
| not declared | `seven` | `"seven"` |

Type names read in any case, and `str` and `text`, `int`, `float`, `bool`, `dict`
and `list` count as the types they stand for. Any other name, such as `any`, gives
no type.

### Declaring tools

- A tool's name holds 1 to 256 characters in Unicode NFC, without `<`, `>`, line
  breaks or space at its ends. Two tools of one name return 400.
- Muse Glimmer cannot take a tool named `self`, `user` or `commentary`, and its
  `tool` messages need a `tool_call_id`; both return 400.
- A Responses `namespace` tool goes by `namespace__name`; `tool_choice` names it by
  `namespace` and `name`, and calls come back with their `namespace`.

**Strict tools.** The schema must be valid, nest at most 64 levels and reference no
remote document, or the request returns 400. Objects and arrays take nothing the
schema does not declare. A call follows the order of `properties`, and in Messages
it may leave out a parameter that `input_schema.required` does not list, so
require every one you need, such as `max_results`. Strings' `pattern`, `format`
and length are not enforced, nor are the keywords [structured
output](#structured-output) leaves out; an `enum` value that spells the tag that
closes an argument returns 400. The strict schemas of one request may take
16 MiB in all. A tool that is not strict is declared as sent, whatever its schema.

**Tools found during a conversation.** A Chat system or developer message may
carry `tools`, with or without `content`:

```json
{"role": "system", "tools": [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]}
```

They are offered from there on, and a tool declared again replaces the earlier
one. Send the message again in later requests. Where the model's template allows
it (Flint, Inkling 2; `/status` `chat_template.later_tools` is `in_place`), the
earlier turns stay cached; elsewhere (`top_level`) the prompt is read again from
the tools on.

### Reading calls

Which calls are returned, in every dialect:

- a call under the declared tool's name, whatever the case the model wrote it in;
  one whose name matches no tool, or several, comes back as the model wrote it, so
  that your client can say so and the model go on;
- streaming, a call streams as the model writes it, once its arguments begin;
  where the model writes them as
  JSON (Inkling) at their first non-space character, `{`: arguments that begin
  otherwise make the call its text; Mistral 5's, which nothing closes, comes whole once
  the next one opens or the output ends, and what follows its JSON object is text;
- not streaming, a call is returned once it closes, if its arguments read as a
  JSON object; otherwise it is the text the model wrote;
- text after a call stays content, and a parameter written twice keeps its first
  value.

When a call does not end as a call:

| case | Chat, streamed | Chat, complete | Messages, streamed | Messages, complete | Responses, streamed | Responses, complete |
|---|---|---|---|---|---|---|
| JSON arguments not beginning with `{` | text | text | text block | text block | message item | message item |
| cut by the token limit | call ends with the arguments it sent; `finish_reason` `length` | call left out; `length` | `tool_use` block closed with the input it sent; `stop_reason` `max_tokens` | block left out; `max_tokens` | `function_call` item `incomplete`; response `incomplete` | item left out; response `incomplete` |
| cut by a stop sequence | as above; `stop` | call left out; `stop` | as above; `stop_sequence` | block left out; `stop_sequence` | `function_call` item `incomplete`; response `completed` | item left out; `completed` |
| arguments not JSON at the close (model-written JSON) | call as sent; `tool_calls` | text; `stop` | `tool_use` as sent; `tool_use` | text block; `end_turn` | item as sent; `completed` | message item; `completed` |

A call cut before its arguments begin is left out of a stream too, as is one of
Mistral 5's cut anywhere. Text and calls before it stay. `/status` counts these calls
in `tool_calls.rejected` (`invalid_arguments`, `cut`), and the log has a line for each
request. No model output answers with a 500.

What a call looks like in each model's own format is under [chat
formats](models.md#chat-formats). Besides:

- where a family's format lets a call open inside the reasoning block, as
  Qwen's and Mistral 5's do, a call the model opens there, before the block's
  close, is a call where one may follow, and that close ends the
  reasoning, not the call: the text after the call is reasoning again up to
  the close, to the output's end where the model writes none. Chat sends
  it in `reasoning_content`, Responses in a `reasoning` item and Messages in a
  `thinking` block after the call's. In the other formats a call inside the
  reasoning is reasoning.

`dev/tests/server/test_tool_call_reading.py` holds model outputs with the calls
and content they read as, `dev/tests/server/test_chat_formats.py` Flint's,
Inkling 2's and Muse Glimmer's, and `dev/tests/server/test_nemochonk.py` Mistral 5's.

## Structured output

| API | JSON object | JSON schema |
| --- | --- | --- |
| Chat | `response_format`: `{"type": "json_object"}` | `response_format`: `{"type": "json_schema", "json_schema": {"schema": ..., "strict": ...}}` |
| Responses | `text.format`: `{"type": "json_object"}` | `text.format`: `{"type": "json_schema", "name": ..., "schema": ..., "strict": ...}` |
| Messages | | `output_config.format` (or `output_format`): `{"type": "json_schema", "schema": ...}` |

The format holds the output while it is written, and the answer is checked at the
end. **Describe the output you want in your messages too**: of the chat templates
only Muse Glimmer's and Mistral 5's tell the model the schema.

These keywords are not enforced while the answer is written: `not`,
`if`/`then`/`else`, `dependentSchemas`, `dependentRequired`, `dependencies`,
`propertyNames`, `unevaluatedProperties`, `unevaluatedItems`, `contains`,
`uniqueItems`, `$dynamicRef`, `$recursiveRef`, a `pattern` with look-around, word
boundaries or backreferences, `minItems`, `maxItems` or `multipleOf` above 256,
and `oneOf`, which counts as `anyOf`.

- With `strict: true`, and always in Messages, a schema that holds one is refused
  with 400, which names it, as in `unsupported output schema: uniqueItems at
  #/properties/tags is not enforced by the output grammar`. In a part that only a
  `$ref` reaches it is accepted, and not enforced.
- Without it, the default in Chat and Responses, the rest is enforced and the
  answer is returned as written. The log and `/status`
  (`structured_output.keywords_not_enforced`) name the keywords.

Limits:

- A schema nests at most 64 levels, references no remote document and has at most
  498 optional properties in a row.
- Its patterns, written out, may take 10,000 items more than they spell, where
  `[0-9]{4}` counts four more. One that turns on full case folding is refused.
- Matching a string to a pattern may take 50 ms, and all of an answer's 10
  seconds; past that the answer fails with 500 `output_validation_failed`, or an
  error event in a stream.
- A number with a bound is written without an exponent: `0.0001`, not `1e-4`.
- Up to 64 whitespace characters may stand between two tokens of the JSON, enough
  to indent 15 levels by four spaces.

## Images and PDFs

Images, PDFs and videos arrive inline as base64 `data:` URLs; a URL to fetch, a
`file_id` or a password-protected PDF returns 400.

| | Chat | Responses | Messages |
| --- | --- | --- | --- |
| Image: JPEG, PNG, WebP, GIF | `image_url` part | `input_image` item | `image` block, `base64` source |
| PDF | `file` part with `file_data` | `input_file` item | `document` block, base64 `application/pdf` source |
| Video, Muse Glimmer only: `video/mp4`, `video/quicktime` | `video_url`, `video` or `input_video` part, a string or `{"url": ...}` | | |

A model served without vision refuses them with 400: with `--language-only`, Flint,
a GGUF without a projector, or a source whose tower Splash does not load
([vision](models.md#vision)).

| Limit | Value |
| --- | --- |
| Images in a request, PDF pages and pairs of video frames included | 1,024 (`limits.images`) |
| Image file | 32 MiB, 67,108,864 pixels (`limits.image_source_pixels`), with Qwen models an aspect ratio of 200:1 (`limits.image_aspect`) |
| JPEG | 100 scans, 50 at the largest size (`limits.image_jpeg_source_pixels`) |
| PDFs in a request | 64 pages (`limits.pdf_pages`), 64 MiB together; no citations |
| Video | 64 MiB: about 1.8 to 4.5 minutes of 720p at 2 to 5 Mb/s; 60 s and 1 GiB to decode |

- An image is resized to at most `--max-image-pixels`; what a model makes of it is
  under [vision](models.md#vision). A PDF page becomes its text and an image of at
  most 1,048,576 pixels. A video is read at two frames a second, at most 600.
- A damaged or unknown image, or a JPEG past its scans, returns 400 `Could not
  process image`; one past its pixels, `source image exceeds the pixel limit`; a
  video Splash cannot take, `video could not be decoded:` and the reason. A
  request with too many images is told the path of its oldest one, such as
  `messages[2].content[1].image_url`.
- PDFs and videos are decoded one at a time in sandboxed processes that reach no
  network. While the request uses them, they, the rendered pages and the frames lie
  in [temporary files](server.md#files-splash-writes) in plain text.

**Memory.** Images take host memory that `--max-memory` does not count: up to 256
MiB of pixels for `foreground` requests and as much for all others, about 1.7 GB
each with Muse Glimmer, which takes video. Decoding an image of the most pixels
takes up to 1 GB more, a WebP 1.8 GB; for Mistral 5, 1.6 and 2.4 GB. A request
whose new images need more returns 400 `limit_exceeded` (22 uncached images of
2048 × 2048 pixels on a Qwen model do); one that finds the room taken gets 503
`image_staging_busy`. Images in the cached part of a conversation need none. The
frames of all requests' videos may take 16 GiB of disk (`http.video_frame_bytes` in
`/status`); beyond, 503 `frontend_overloaded`.

An A0 page rendered at 300 DPI is larger than an image may be. Poppler can limit
its longest side, which keeps every shape within the limit:

```sh
pdftoppm -png -scale-to 8192 drawing.pdf page
```

## Responses state

With `store` true, the default, a response and its history are kept in the
server's memory, at most 64 MiB, the least recently used dropped first, until the
server stops. `previous_response_id` continues one: its history comes before the
request's `input`. An ID no longer held returns 404 `previous_response_not_found`,
on which clients send the full history again. A response too large to keep reports
`"store": false`.

`GET /v1/responses/{id}` returns a stored response and `DELETE` removes it; an
unknown ID returns 404. `/status` reports the store under `response_store`.

## Judgment contracts

Both endpoints score fixed answers in one step instead of writing one. The scores
are the model's own, **not calibrated confidence**: measure them on your own data
before you use a threshold. They come without reasoning.

`POST /v1/systemone` takes the requests of [TypeSafe System
One](https://docs.typesafe.ai/), and its `typesafe-sdk` works with it. From Python
SDK 0.7.5 and JavaScript SDK 0.7.0 on, create the client with `compression=False`
(JavaScript: `compression: false`):

```python
from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

with TypeSafeClient(
    base_url="http://127.0.0.1:8000",
    api_key="local",  # Use SPLASH_API_KEY's value if server authentication is on.
    model="mlx-community/Qwen3.8-27B-4bit",
) as client:
    result = client.system_one(
        state={"message": "I was charged twice. Please fix this today."},
        questions={
            "billing": Noul(instructions="Is this about billing?"),
            "department": Choice(
                instructions="Which team should handle this?",
                criteria={"billing": None, "technical": None, "sales": None},
            ),
            "urgency": Score(
                instructions="How urgent is the request?",
                criteria=["No urgency", "This week", "Today"],
            ),
        },
    )
    print(result.choices["department"].choice)
```

- Required: `model`, the served model's ID and not a hosted Jev model's; `state`, a
  string, object or array; and `questions`, up to 64 and 1M prompt tokens in all.
  Also taken: `timeout`, `priority`, `cache_salt`, and `temperature`, which has no
  effect.
- A question has a `type`, `instructions`, which may be left out, and `criteria`:
  `true` and `false` or none for `noul`, 1 to 255 entries for `choice` and
  `score`. Any other field returns 422, as do the hosted API's `assets`: images
  are not supported.
- `confidence` is `1 - H(p) / log(K)`, how far the probabilities concentrate, and a
  score is the mean level, weighted by probability.
- All questions are checked before the first runs. They run one after another
  under one deadline. The response holds `model`, `answers` and `usage`, and an
  `x-typesafe-request-id` header. Prompts longer than the context are refused.

`POST /v1/judgments` scores one [SemIf](https://github.com/TheoLeeCJ/SemIf) row of
2 to 16 options:

```bash
curl http://127.0.0.1:8000/v1/judgments \
  -H 'Content-Type: application/json' \
  -d '{
    "id": "approval",
    "state": "The proposal is awaiting approval.",
    "question": "What is the current approval status?",
    "options": [
      {"id": "approved", "description": "Approval was explicitly given."},
      {"id": "pending", "description": "Approval has not been given."}
    ]
  }'
```

It returns the prompt's SHA-256, the answers' token IDs, their raw logits and
normalized probabilities. Besides the row it takes `model`, `timeout`, `priority`
and `cache_salt`; other generation fields return errors. The prompt is SemIf's
`direct-options-v1`. To compare scores, send one judgment at a time to an idle
server, each with a fresh `cache_salt`: prompts read together move each other's
logits slightly.

The prompt ends where the answer starts. A model that opens its reasoning itself gets an
empty one first. Flint's prompt ends with an empty think block, `<think></think>`, and
the answer slots are read after it, where its answer starts; so does Mistral 5's, with
`[THINK][/THINK]`. Muse Glimmer's, which opens its reasoning itself too, ends after its
generation prompt's `<|start|>assistant` with an empty message to `self` and the opening
of its answer, ` to=self<|message|><|eom|><|start|>assistant to=user<|message|>`. Every
answer must be one token there, which Splash checks before it scores: a label can change
only the tokens after the prompt's last message boundary (`<|im_end|>`, Flint's
`<|assistant|>`, Inkling 2's `<|end_message|>`, Muse Glimmer's `<|eot|>` or Mistral 5's
`</s>`), which the tokenizer encodes on its own, so each check encodes that end alone.

## Status, readiness and metrics

`GET /health` tells whether the server answers. It returns 503
`engine_exit_overdue` only when a failed engine's process does not end: alert
someone, as it holds its memory, starting another server can exhaust the Mac's,
and where it stays only a restart of the Mac frees it. A 503
`frontend_overloaded` means that every connection is taken.

`GET /ready` tells whether to send requests: 503 while the engine starts or
restarts, the server stops, or macOS reports critical memory pressure. A busy
engine keeps its last answer for up to 30 s. The server listens before its first
engine is ready, so an early client waits.

`GET /metrics` exports most of the counts below for Prometheus as `splash_…`,
counters ending in `_total`, with latency histograms in seconds. The memory left is
`splash_memory_headroom_bytes`, not `splash_kv_free_allocated_pages`. Expect
metrics to be missing while the engine is unavailable, and counters to start over
after a restart. A request's own counts are in its response's
[usage](#usage-and-timings).

`GET /status` returns JSON. A later release may add fields. A distribution
(`p50`, `p95`, `p99`, `max`, `total`, `samples`) is in milliseconds, its
percentiles within a factor of two unless noted, and counts since the engine
started.

**Requests**

| Field | Meaning |
| --- | --- |
| `requests.submitted`, `completed`, `cancelled`, `timed_out`, `failed` | Native request counters since engine start; a request a stop sequence ended counts as `completed`, not `cancelled`, and one that reached its deadline (the request's `timeout` or `--request-timeout`) as `timed_out`, not `failed`, which counts the engine's own failures |
| `active_requests` | Each request the engine holds, ordered by `id`: its `id`, `phase` (`queued`, `waiting_resources`, `waiting_prefix`, `prefill`, `decode` or `waiting_mask`), `priority`, `prompt_tokens` and how many of them are encoded (`prompt_processed`, cached ones included), `generated_tokens` of `max_new_tokens`, where a block-sparse target keeps its KV (`kv_mode`: `resident` or `spill`, only while its KV can go to the SSD), and `age_ms` since it arrived |
| `admission.stalled_wait_ms` | How far a waiting request is into the 30 s it may wait for memory while nothing ahead of it works |
| `memory_actual.current_bytes`, `peak_bytes` | Metal allocations, not process RSS |
| `weights.idle_release_seconds`, `released`, `restoring`, `restores`, `restore_failures` | `--idle-release` in seconds (`null` for `off`), whether the weights' memory is released now, whether a request's restore of it is under way (it stays `released` until the last image is back), the times it was restored for a request since engine start, and the restores that gave up for want of memory |
| `identity.cache.rope_scaling` | With a `--max-context` past 256K, the target's RoPE scaling, which every cached key went through: `type` `yarn`, its `factor` and `original_context_tokens`; `null` otherwise |
| `identity.cache.cached_states`, `activations` | The precision options every cached page and state was computed at besides the KV format (`identity.kv.format`): how cached states keep their recurrent layers (`--cached-states`: `int8` codes, `exact`, or `none` for a target without recurrent layers) and `--activations` (`auto` or `bf16`), as the start's `Runtime precision` line names them ([KV cache precision](server.md#kv-cache-precision)). `--weights` (`original` or `auto`), which the line names first, is in the weights' manifest that `identity.cache.loaded_model_layout_sha256` and `identity.kv.target_model_sha256` digest, which name the format each tensor loads in: the two modes of a model with 16-bit projections differ there ([16-bit weights](models.md#16-bit-weights)) |
| `streamed_table` | While the PLE table streams, the [streamed PLE table](server.md#ple-table-streaming)'s cache, stages, reads and prefetches; `null` otherwise |
| `streamed_experts` | While routed experts stream, the [streamed experts](server.md#streamed-experts)' store: its bytes at its cap and floor, its live chunks and those at the cap, the chunks it gave back and took back, its live chunks' bytes and slots, each streamed expert size's bytes a slot (`slot_bytes`: the store holds one share of each size's experts, its chunks' regions whole), per use its loads, reads, read-ahead and host-step round trips, and its failure; `null` when expert streaming is off, including for an MoE model with resident weights |
| `streamed_experts.experts`, `slots`, `resident` | `experts` counts the routed experts of every block in the store: 10,240 for 40 MoE blocks of 256 experts each. `slots` counts the slots of its live chunks, and `resident` those that hold an expert |
| `kv_spill` | While a block-sparse target's KV can go to the SSD, its [KV on the SSD](server.md#kv-on-the-ssd): the requests that started in each mode, converted to `spill`, had their output bounded (once per request, at its start or a resume) or ended at that bound (and of those, the converted ones: `converted_bounded`, `converted_length_ends`), and were refused for the quota, the write budget or a closed tier, and the starts waiting for the quota (`requests`); the pages that hold only their index and those whose KV is on the SSD; the write-through of spilling requests' pages; page moves (`spill_moves`), and of those the releases that gave a spilling request's pages' memory back for a claim and their pages (`releases`, `released_pages`); rewrites and restores; the quota of KV in service; the hot block cache's memory, hits, reads and host steps (`block_cache`; `read` over `resolves` is the blocks a layer's step missed on average) and the history streams' reads, how long each layer's took (`read_ms`, whose total gives with `bytes` the streams' bandwidth) and staging (`history_stream`); absent for a target whose KV stays in memory, whose plan's `memory_plan.budget.kv_spill` is `null` |
| `disk.read_bytes`, `spilled_kv_read_bytes`, `weights_read_bytes` | Bytes read from the SSD since engine start: by the [SSD cache](server.md#ssd-cache) (`read_bytes`: restored KV pages and states, and spilled K/V), of which spilled K/V a decode's block reads and a prefill's history stream took (`spilled_kv_read_bytes`); and from the model's own files by the weights that stay there, streamed experts and a streamed table (`weights_read_bytes`), which `read_bytes` does not count. A long prompt of a streamed model reads tens of GB of weights: 29 GB for 50,842 tokens of Qwen3.6-35B-A3B on a 16 GB Mac |
| `disk.written_last_hour_bytes`, `written_last_day_bytes` | The [SSD cache](server.md#ssd-cache)'s write rate: the bytes its writes took over the last hour and the last day the Mac was awake, in the host pages each write stores, as `--max-cache-disk-writes` counts them, with a write budget or without. Each window ends now and is exact to a minute; an engine that started less than an hour or a day ago has written all of its count |
| `cache.prompt_tokens`, `reused_tokens`, `reused_disk_tokens`, `token_hit_rate`; `cache.hit_rate` | Since engine start, the prompt tokens of the requests that started and the tokens they resumed from the cache, of which `reused_disk_tokens` came back from the [SSD cache](server.md#ssd-cache); `token_hit_rate` is `reused_tokens / prompt_tokens`. `hit_rate` counts requests: those that resumed from any cached prefix over all that started |
| `cache.reuse_ends.nothing_matched`, `prefix_end`, `kv_without_state`, `disk_read_failed` | The requests that started, by why their reuse stopped (each request's `reuse_end` in its usage) |
| `disk.quota_given_up.window_parts`, `kv_copies`, `state_copies`, `states`, `states_in_use` | The copies the [SSD cache](server.md#ssd-cache)'s quota gave up to make room since engine start, by kind: window parts no point needs, KV copies, copies of states RAM still holds, a state's only copy (the KV on the SSD its point alone needed goes after it as KV copies), and the only copy of a state in use |
| `disk.written_by.states`, `kv_demotions`, `kv_copies`, `kv_window_parts`; `disk.kv_rewrites`, `kv_rewritten_bytes` | What the [SSD cache](server.md#ssd-cache) wrote since engine start by class: states (evicted ones and restore points' alike), KV pages demoted as they left memory, and KV pages copied ahead, each the parts of a block's copy it wrote, and of those two the window parts of a model with a sliding window; a spilling request's writes through are under `kv_spill`. States count as each write starts, at the state's size, failed writes too; the KV classes as each write lands, at what each part's slot counts; so the classes do not sum to `written_bytes`, which counts each write's host pages as it is submitted. `kv_rewrites` counts the KV pages written again after a full cache gave their copy up while memory still held them, and `kv_rewritten_bytes` their bytes; `disk.kv_demotions` and `disk.kv_copies` count the pages demoted and copied ahead |
| `disk.damage.checksum_failures`, `cut_copies` | Damage the persistent cache's files showed since the engine started: copies taken back whose first read failed their checksums, each given up and recomputed by the request that needed it, and records that lay past the end of a file found cut short at the start, left behind. The log says each: a damaged copy once with its file and slot, a file cut short once with how short it is and how many of the restore points its records describe the start took back |
| `disk.write_behind.waiting`, `durable`, `unneeded`, `refused` | The restore points the [SSD cache](server.md#ssd-cache) copies ahead: those queued for their copies, the one being copied among them (`waiting`), and since engine start those copied (`durable`), gone on from first (`unneeded`) and not copied for want of room or a file that takes writes, or left at a clean stop while the write budget is spent (`refused`). An idle engine can report points waiting. Without `--persistent-cache` a point is copied only while a reclaim has reached cached KV or a state with no copy on the SSD within the last minute, 10 s after its publication once its request has ended; otherwise it waits for memory to run short, which may never happen, and is not work the engine owes. With it a point is written once it falls due, 2,048 tokens past its conversation's last point written or being written, and the newest at a clean stop (up to 6 s), so there `waiting` is SSD work still to come and the newest point of each conversation short of that |
| `kv.window` | For a target with sliding-window layers, its [windows](internals.md#sliding-windows): the `window_pages` a row's window and a state's tail read, the `pinned_blocks` states' tails hold, the `window_units` blocks hold (a block holds its window unit while a state's tail holds it), the `upgrades` of blocks that took the page of a writer that computed them again, and the `refused_states` not published because a block of their tail held no window unit; absent for other targets |
| `memory_plan.budget.kv_window` | For a target with sliding-window layers, the `floor_pages` of window units a lane holds whole beside its blocks' base pages (its window, its command and one block more), by which one request's KV capacity is counted; absent for other targets |
| `memory_plan.budget.concurrent_requests` | The requests the planned memory runs at once beside one request of the served context: the lanes, up to `maximum_batch_width` (`--max-concurrent-requests`), whose states fit beside its KV and what a spilling target holds from its start, in `dynamic_budget_bytes`; on a target whose KV spills, where the served context is past the resident one (`context_bounds.resident`), beside what that request holds in memory with its KV on the [SSD cache](server.md#kv-on-the-ssd), as the engine runs it: its floor, its lookup index and its readers. Where it is less, further requests wait for a lane's memory although lanes are free, and the start logs it; `more_requests_context_tokens` is then the most context that leaves room for one more lane's state (`--max-context`), and `more_requests_bytes` what the state and KV budget lacks for one more beside the served context (a larger `--max-memory`, or a smaller `--expert-memory` where the routed experts stream); both 0 where every lane fits |
| `memory_plan.budget.typical_requests` | The requests the planned memory runs at once where each holds a typical context, `context_tokens` of 4096, 16384 and 32768 up to the context served (a longer one is not listed): the lanes, up to `maximum_batch_width`, whose states and KV of that context fit together in `dynamic_budget_bytes`, each placed beside those before it as admission places a request of its tokens: its KV in memory where it fits and, on a target whose KV spills, past the history a row reads whole, on the SSD cache where it does not, if its floor, its lookup index and its readers hold less than its KV. Where the lanes' requests are far shorter than the served context, `concurrent_requests` understates them; the start logs these where they or `concurrent_requests` are short of the lanes |
| `memory_plan.budget.default_lanes_context_tokens` | The context four lanes would serve, with the same SSD cache staging and Neural Engine split and no more than `--max-context`, where more lanes serve less and stream no more of the weights; 0 otherwise |
| `memory_plan.budget.kv_smallest_extent_pages` | The KV layout's smallest extent, in pages, to which the startup runway (`minimum_dynamic_bytes`) rounds its warmup blocks' pages up |
| `memory_plan.model.memory.page_table_bytes`, `window_table_bytes` | The decode arena's page tables of one page a lane, in whole host pages, as a target without a window holds them, and what a windowed target's tables of its window unit's pages add to them; `shared_decode_bytes` counts both |
| `memory_plan.budget.context_bounds` | What bounds `maximum_context_tokens` ([memory and context](server.md#memory-and-context)): the model's `window`, one request's KV in memory (`resident`), the longest context a block-sparse target's floors hold (`spilled`) and its SSD cache's room holds (`disk`), the `--max-context` asked for (`asked`, 0 for the automatic context), and the `bound` that sets the limit: `asked`, `model`, `memory` or `disk` |
| `memory_plan.budget.host_held_back_bytes` | The expert store's chunks above its floor but those lent to it, which it started without and the memory ledger grows into as the host allows ([memory and context](server.md#memory-and-context)): no memory at the start, but among the fixed bytes, so that the context and the KV the plan holds are the limit's |
| `memory_plan.budget.cached_states_bytes` | Of the dynamic budget, the room kept for cached states beside one request's K/V where the routed experts stream: as many states as the K/V capacity holds the tails of (a windowed layout's), taken from the experts, so that the K/V reaches its capacity with them held; or one state's, taken from the PLE table's row cache where nothing else leaves it; 0 otherwise |
| `ane_ffn.state`, `share`, `minimum_rows`, `reason` | The prefill FFN's [Neural Engine split](internals.md#neural-engine-prefill): `split` while it serves, or pauses after a loss to the GPU alone, which only the log tells, over commands of `minimum_rows` rows or more, at most `share` of the FFN's channels (where commands of two steps take a larger share than those of one, `reason` gives both); `off` when the start left the GPU alone (`share` and `minimum_rows` 0); `stopped` once it stopped while serving, until the engine restarts. `reason` is the start's outcome, or why the split stopped |
| `ane_ffn.split_commands`, `evaluations`, `ane_ms`, `reruns` | Prefill units (a command, or one pass of it) the split ran since engine start, the Neural Engine's evaluations in them and its milliseconds over them (each evaluation's from the GPU's signal to start it, or the report of the one before it where that is later, to its report); and the chunks the GPU ran again alone after the split's work for them failed |
| `verify_rows` | The rows decode cycles verify ([drafts](models.md#drafts), `--verify-rows`): `auto` where each cycle's step is the one of the most expected accepted tokens per measured cost, with what its cycles show a long history adds to it, every row of which its lanes' trees fill is verified, or, where the target's experts stream, each cycle verifies the rows whose chance of a token is worth their time by its cycles' cost line (the default), `all` where each verifies up to eight rows a request, whatever output it has left (`--verify-rows all`) |
| `step_residual_ms` | Under `--verify-rows auto`, for each lane count whose decode steps a start measures (`b1` to `b8`, then `b16` and `b32` below the start's lanes, and the start's lanes), its decode cycles' wall time, at most twice their predicted cost, less that cost, a mean in which each cycle counts a 64th less than the one after it; a count memory kept from its measurement has its cycles priced from the widest measured one. `null` before such a cycle, and where the target's experts stream or under `--verify-rows all` |
| `model_timing.prefill.last_gpu_ms`, `total_gpu_ms` | GPU time of the last prefill command (of one in passes, its last pass), and of all since engine start, warmup included: each from its first Metal command buffer's start to its last one's end, so with the Neural Engine split it spans the GPU's waits on the Neural Engine; a chunk's image encodes, a command of their own ahead of it, add theirs, as a chunk run again adds the rerun's |
| `model_timing.burst` | `enabled` reflects `--burst-edit`. Since engine start, `max_window_rows` is the largest planned history window begun, including its anchor. `cycles` counts committed lookup-only decode blocks of up to 16 rows, `proposed_tokens` and `accepted_tokens` count proposals excluding the anchor and those retained, and `rejected_cycles` counts cycles retaining fewer than proposed, including partial matches and early stops. |
| `metrics.decode_tokens_per_second` | Aggregate native decode throughput, not a request's end-to-end rate |
| `metrics.decode_wall_ms` | Total wall time of the decode commands on the GPU, from submission to completion |
| `metrics.decode_cycle_ms` | Total engine time of the decode commands, each from the previous command's completion, or the end of the pause after it (`--gpu-share`), or its plan after idleness, to its own: the GPU command plus the host work between commands |
| `metrics.decode_gap_ms` | Every interval a request saw between two of its token events after its first, since engine start, undivided by the tokens an event carries (`itl_ms` divides it): what a streaming client waits between chunks, whatever the engine ran meanwhile. `p50`, `p95` and `p99` within a factor of two, `max` exact, `total` and `samples` |
| `metrics.decode_gap_causes` | The decode gaps since engine start longer than the bound the scheduler sizes contended prefill work by (`scheduler.decode_gap_target_ms`), each counted once under the first cause that held in it: `prefill_unit` (a prefill command or pass ran), `claim_wait` (the lane's memory claim waited for memory on its way back, or to retry what the host refused), `ssd_read` (the decode command that ended it read from the SSD: experts the store missed, or spilled K/V), `pool_release` (a pool gave a unit back), `replan` (a plan was made again) or `other`, a GPU share's pause among them, each with its `gaps` and their `ms`; and of the gaps a prefill unit caused, the time those units took (`prefill_ms`) |
| `metrics.ttft_parts_ms` | Each request's time to its first token since engine start, split by what held it, each interval counted once by precedence, the parts of a request summing to its native TTFT: `own_prefill` (a prefill command in flight carried its prompt's rows), `claim_wait` (its memory claim waited for memory on its way back, or to retry what the host refused), `decode` (a decode command ran), `other_prefill` (another request's prefill command ran), `unit_wait` (the next prefill unit waited, with nothing running, for a decoder whose memory was on its way back, at most as long as the last unit took) and `rest` (the host, admission, idle, a GPU share's pause), each in the shape of `metrics.decode_gap_ms`. The native log has one line per request at its first token with the same six parts |
| `scheduler.decode_gap_target_ms`, `contended_prefill_ms` | The decode gap the scheduler sizes contended prefill work by (`--decode-gap`), which bounds a decode cycle's predicted time too while a prefill of its priority waits, except under `--verify-rows all`, at a lane count no step table prices and on a model whose experts stream, and the wall time of each prefill unit (a command, or one pass of it) that ran while a request of its priority or a higher one decoded, in the shape of `metrics.decode_gap_ms`, its `p50`, `p95` and `p99` within a millisecond and never above `max` |
| `scheduler.prefill_units`, `pass_commands`, `abandoned_pass_commands` | Prefill units run since engine start, commands split into passes over the model's layers, and commands abandoned between passes for any reason |
| `scheduler.bound_cuts`, `index_page_conflicts`, `replans` | Times the scheduler cut the leader's rows to fit a prefill unit, excluded a request because the command reached its limit for lanes with index pages, or retried a plan because of memory limits, a state capture boundary or a switch to `spill` |
| `scheduler.prefill_unit_causes` | The prefill units since engine start by what sized them: `uncontended` (planned while no request of its priority or a higher one decoded), `cut` (the leader's rows its measured cost puts within the decode gap target), `floor` (the fewest rows a contended unit takes, 512 or the Neural Engine split's least where more, where fewer fit), `rest` (the rest of the leader's prompt, whole or in two halves) and `group_pass` (a pass of a command of a model whose experts stream, or of a prompt whose KV may be read from the SSD), each with the wall time of its units in the shape of `contended_prefill_ms` (`ms`), their `rows` (each pass counts its command's) and `lanes`, and the units an overdue request led (`overdue_leaders`), and the time overdue long prompts took of them from the long-prompt share of prefill time, leading requests that would lead them otherwise (`long_prompt_ms`, as the share counts it: the time its commands' rows took, image encoding left out) |
| `memory_governor.host_telemetry` | The host's memory as macOS counts it, beside the governor's estimate, which no rule acts on: the engine process's `phys_footprint_bytes` and the part of them macOS holds `compressed_bytes`, the host's `file_backed_bytes` (its file cache, active and inactive alike) and `inactive_bytes` (its inactive and speculative pages, file-backed and anonymous alike: macOS splits neither queue), and the file cache macOS keeps however short memory is (`filecache_min_bytes`, `vm.vm_page_filecache_min`); `null` where macOS does not report it |
| `memory_governor.accounts` | Each account of the engine's memory ledger, by the `name` its owner gives it (`kv`, `states`, `fixed`, or a model pool such as `experts`): its `floor_bytes`, `current_bytes` and `cap_bytes` (the bound its growth approaches), its `unit_bytes`, and the units it took (`grows`) and gave back (`shrinks`) since engine start |
| `memory_governor.owed`, `claims` | The `bytes` the `transfers` in flight or owed free when they land, the part of them owed to requests waiting for memory (`to_claims_bytes`) and the oldest transfer's age (`oldest_ms`); and the requests `waiting` for memory, the `bytes` they lack and how long the oldest has waited (`oldest_ms`) |
| `memory_governor.count_checks` | How the ledger's takes kept to its counts since engine start: the times it took memory for a claim on a count that covered what the claim lacked (`covered`); of those, the times it freed less though nothing it reached waited for a transfer and no allocation was refused meanwhile, by the host, the engine's limit or the driver (`overcounted`); and the releases of a lane's pages, taken first for a claim, that freed less than they counted as far as the claim lacked it, no allocation refused meanwhile (`short_releases`). A nonzero `overcounted` means a count promised memory its takes did not free, so a claim waited or came up short where it should have been met: unless a transfer in flight held what was counted, an accounting defect to report with the engine's log, which logs the ledger's decisions |
| `loop.max_tick_ms` | Longest whole iteration of the native loop: handing it the input its reader thread took in, a control pass and an engine step. The reader thread reads one request frame ahead meanwhile, so a frame write may wait up to one loop step: one that waits 30 s (`loop.stall_budget_ms`) fails the engine; while requests are pending the server asks for status every 10 s and fails an engine whose loop does not answer within 30 s. |
| `loop.stall_budget_ms` | The longest one whole iteration of the native loop (its input, a control pass and an engine step) may take, 30000: a request frame waits at most this long before the loop takes it, and a status request is answered within it |
| `loop.tick_host_ms` | The engine's host time in each step that submitted a command, from its first planning call (admission) to the command's submission, since engine start, in the shape of `metrics.decode_gap_ms` |
| `metal.pipelines_created_while_serving` | The kernel pipelines Metal created since Ready, each one no warmup of the start created ([warmup and pipelines](internals.md#warmup-and-pipelines)): its request, and the loop, waited for it, a load of milliseconds or, when the shader cache is cold (after an install or a macOS update), a compile of up to seconds. The native log names each once, with its function constants and time, as a warning where it took 100 ms or more |
| `maximum_context_tokens` | Declared context limit; available memory may limit admission |
| `gpu_share.percent`, `gpu_share.paused_ms` | The share of the time the engine keeps the GPU at work (`--gpu-share`, `POST /v1/gpu-share`), and the time it paused since engine start to pay what its commands owed, a pause an idle engine paid included, each counted as it ends ([GPU share](internals.md#gpu-share)) |
| `thermal_state` | The Mac's thermal state as macOS reports it: `nominal`, `fair`, `serious` or `critical`. As the Mac heats, its CPU and GPU clocks drop and prefill and decode slow down, on some Macs already at `fair`; readiness ignores it. The engine samples it twice a second and logs each change (`Thermal state: fair → serious`) |
| `vision`, `input_modalities` | Whether image and PDF input is accepted, and video where the model takes it (`video`); `false` and `["text"]` for a model serving without vision |
| `reasoning_switch` | Whether a request's reasoning effort or `enable_thinking` turns the model's reasoning on and off ([default reasoning effort](server.md#default-reasoning-effort)): `true` for the Qwen families; `false` for Flint, whose model decides each turn, for Inkling 2, whose model is told the effort but opens its reasoning itself and still reasons at `none`, and under `--reasoning-effort`, where the server sets every request's effort |
| `reasoning_effort` | The effort `--reasoning-effort` gives every request, whatever it asks; `null` without the option |
| `reasoning_effort_aliases` | Each reasoning effort, a request's own or the server's, that the chat template rejected since the server started, with the alias requests with it were served as, which the log names once ([default reasoning effort](server.md#default-reasoning-effort)): `{"medium": "high"}` once a Qwen4 request asks for `medium`, `{"none": "low"}` once a Muse Glimmer request asks for `none`; empty until then |
| `strict_thinking` | The `--strict-thinking` mode, `auto`, `on` or `off`, and since the server started: the `requests` it ran under (however each ended), and, of every request, those the output limit ended inside their thinking (`thinking_open_at_length`). A model that returns to thinking may have already emitted text ([strict thinking](server.md#strict-thinking)) |
| `chat_template.later_system` | `native`, `patched` or `unsupported`: how system messages after the first render (per name for named templates) |
| `chat_template.later_tools` | `in_place` or `top_level`: where the tools a system message after the first carries are declared, where it occurs or with the top-level tools ([tool calls](#tool-calls); per name for named templates) |
| `transport.status_stale`, `transport.restarts` | Whether the engine snapshot is stale, and the number of engine restarts since the server started |
| `transport.recovering`, `transport.stopped`, `transport.error` | Recovery is pending (including a wait for the old process to exit), or Splash stopped restarting the engine after a failure a restart would meet again, or after 6 failures in a row, and the server is exiting ([engine restarts](server.md#engine-restarts-and-sleep)); `error` names its failure, the last failed restart, or why restarts stopped |
| `capabilities.max_context_tokens` | The context the server serves now: the latest engine's, which a restart whose plan holds less may lower until a later one regains it |
| `console.dropped_lines` | The console lines, the server's and its engine's, dropped since the server started because stdout or stderr stopped draining with 1024 lines waiting; the log marks each gap with a `Warning · N console lines dropped …` line ([console](server.md#console)) |

**Speed**

| Field | Meaning |
| --- | --- |
| `metrics.decode_tokens_per_second` | Tokens written a second, of all requests together. |
| `metrics.ttft_ms`, `metrics.itl_ms` | Time to the first token, and between tokens. |
| `metrics.ttft_parts_ms` | What the time to the first token went to: `own_prefill`, `claim_wait` (for memory), `decode` and `other_prefill` (other requests' work), `unit_wait`, `rest`. |
| `metrics.decode_gap_ms`, `decode_gap_causes` | The pauses a streaming client sees, and the causes of those longer than `--decode-gap`: `prefill_unit`, `claim_wait`, `ssd_read`, `pool_release`, `replan` or `other`, each with its `gaps` and `ms`. |
| `metrics.decode_wall_ms`, `decode_cycle_ms` | Time of the writing steps on the GPU, and with the work between them. |
| `model_timing.prefill.last_gpu_ms`, `total_gpu_ms` | GPU time of the last prompt command and of all, warmup included. |
| `scheduler.decode_gap_target_ms`, `contended_prefill_ms` | `--decode-gap`, and how long prompts' pieces ran beside other requests' answers (percentiles within a millisecond). |
| `scheduler.prefill_units`, `pass_commands`, `abandoned_pass_commands` | Pieces of prompts run, commands split over the layers, and those given up in between. |
| `scheduler.prefill_unit_causes` | What sized each piece: `uncontended`, `cut` (to the gap), `floor` (the least piece), `rest` or `group_pass`, each with `ms`, `rows`, `lanes`, `overdue_leaders` and `long_prompt_ms`. |
| `scheduler.bound_cuts`, `index_page_conflicts`, `replans` | Times a piece was cut to fit, a request was left out of a command, and a plan was made again. |
| `verify_rows`, `step_residual_ms` | `--verify-rows`, and under `auto` how far steps take longer than their predicted cost, for each number of requests (`b1` to `b32`). |
| `gpu_share.percent`, `gpu_share.paused_ms` | `--gpu-share`, and the time paused for it. |
| `thermal_state` | `nominal`, `fair`, `serious` or `critical`. A hot Mac slows down, some already at `fair`. |
| `ane_ffn.state`, `share`, `minimum_rows`, `reason` | The [Neural Engine's](internals.md#neural-engine-prefill) part in reading prompts: `split`, `off` or `stopped`, its largest share, the tokens from which it helps, and why. |
| `ane_ffn.split_commands`, `evaluations`, `ane_ms`, `reruns` | Its commands, evaluations, time, and chunks the GPU ran again after a failure. |
| `loop.max_tick_ms`, `loop.stall_budget_ms`, `loop.tick_host_ms` | The engine loop's longest turn, the 30 s after which it counts as hung, and its host time before each command. |
| `metal.pipelines_created_while_serving` | GPU programs compiled after the start, each a possible pause of up to seconds. |

**Memory**

| Field | Meaning |
| --- | --- |
| `memory_actual.current_bytes`, `peak_bytes` | Metal memory, not the process's size. |
| `memory_pressure` | macOS's memory pressure. |
| `weights.idle_release_seconds`, `released`, `restoring`, `restores`, `restore_failures` | `--idle-release` (`null` for `off`), and whether the weights are released or on their way back, with counts. |
| `memory_plan.budget.context_bounds` | What bounds the context: the model's `window`, one request's KV in memory (`resident`), or on the SSD (`spilled` by memory, `disk` by its room), and `--max-context` (`asked`, 0 for auto). `bound` names the one that holds: `asked`, `model`, `memory` or `disk`. |
| `memory_plan.budget.concurrent_requests`, `more_requests_context_tokens`, `more_requests_bytes` | How many requests run at once beside one of the full context, and what one more would take: a `--max-context` of at most so much, or so many more bytes. Both 0 where all fit. |
| `memory_plan.budget.typical_requests` | The same where every request holds 4,096, 16,384 or 32,768 tokens (`context_tokens`, `requests`). |
| `memory_plan.budget.default_lanes_context_tokens` | The context four requests at once would leave, where `--max-concurrent-requests` serves less; else 0. |
| `memory_plan.budget.host_held_back_bytes` | Memory the experts start without and take as the Mac allows. |
| `memory_plan.budget.cached_states_bytes` | Memory kept for cached states. |
| `memory_plan.budget.kv_smallest_extent_pages`, `kv_window.floor_pages`; `memory_plan.model.memory.page_table_bytes`, `window_table_bytes` | How KV is allocated; the floor is what each request takes for its sliding windows. |
| `memory_governor.accounts` | Each part of the memory by `name` (`kv`, `states`, `fixed`, `experts`): `floor_bytes`, `current_bytes`, `cap_bytes`, `unit_bytes`, and how often it grew and shrank (`grows`, `shrinks`). |
| `memory_governor.owed`, `claims` | Memory on its way back (`transfers`, `bytes`, `to_claims_bytes`, `oldest_ms`), and requests waiting for some (`waiting`, `bytes`, `oldest_ms`). |
| `memory_governor.count_checks` | The ledger's own checks: `covered`, `overcounted`, `short_releases`. Report an `overcounted` above 0 with the engine's log. |
| `memory_governor.host_telemetry` | macOS's view: `phys_footprint_bytes`, `compressed_bytes`, `file_backed_bytes`, `inactive_bytes`, `filecache_min_bytes`. |
| `memory_audit.device_untracked_bytes` | Metal memory outside the engine's buffers. |
| `kv.window` | For a model with sliding windows: `window_pages`, `pinned_blocks`, `window_units`, `upgrades`, `refused_states`. |
| `streamed_experts` | The [streamed experts](server.md#streamed-experts), or `null`: `cap_bytes`, `floor_bytes`, `chunks` of `cap_chunks`, `shrinks`, `regrows`, `arena_bytes`, `staging_bytes`, `slots`, `slot_bytes`, `experts` in all and `resident` ones, `failure`; and for `prefill` and `decode` the `loads`, experts `routed`, `read`, `prefetched` and `read_ahead`, `hit_rate`, `read_bytes` and `host_steps`. |
| `streamed_table` | The [PLE table](server.md#ple-table-streaming), or Mistral 5's token table, while it streams, or `null`: `table`, `table_bytes`, `cache_bytes`, `cache_capacity_rows`, `cached_rows`, `evictions`; for `prefill` and `decode` the `stages`, `requested_rows`, `unique_rows`, `hit_rows`, `read_rows`, `hit_rate`, `read_stages`, `cached_stages`, `cached_read_rows` and `stage_ms`; `read_bytes`, `read_retries`, `read_errors`, `read_ms`; the `prefetch_…` rows; `file_cache`; `poisoned` and `failure`. |

**Cache and SSD**

| Field | Meaning |
| --- | --- |
| `cache.prompt_tokens`, `reused_tokens`, `reused_disk_tokens`, `token_hit_rate`; `cache.hit_rate` | Prompt tokens, those from the cache and from the SSD, and their share; and the share of requests that reused anything. |
| `cache.reuse_ends.nothing_matched`, `prefix_end`, `kv_without_state`, `disk_read_failed` | Requests by why their reuse stopped ([usage](#usage-and-timings)). |
| `cache.deduplicated_kv_tokens`, `cache.capture_cuts` | Tokens whose KV was swapped for a cached copy; commands cut short for want of memory. |
| `disk.capacity_bytes`, `limit_bytes`, `used_bytes`, `file_bytes`, `volume_available_bytes` | The [SSD cache's](server.md#ssd-cache) size, what the volume leaves of it, what it holds (`kv_bytes` of it in `kv_blocks` pages), what its files take, and the volume's free space. |
| `disk.off_reason` | Why a cache you asked for is off. |
| `disk.plain_deleted_bytes` | What this start deleted of unencrypted caches of 1.9.2 and older; absent where it found none. |
| `disk.writes_gated`, `write_budget_bytes`, `writes_deferred_ms` | What holds writes back (`no`, `budget`, or `closed` after a failed write), the bytes the write budget still allows, and how long writes waited for reads. |
| `disk.written_last_hour_bytes`, `written_last_day_bytes` | What it wrote lately. Choose `--max-cache-disk-writes` by the second. |
| `disk.read_bytes`, `spilled_kv_read_bytes`, `weights_read_bytes` | What was read: by the cache, for KV of long requests, and of the model's own files. A long prompt of a streamed model reads tens of GB of weights. |
| `disk.written_by.states`, `kv_demotions`, `kv_copies`, `kv_window_parts`; `disk.kv_rewrites`, `kv_rewritten_bytes` | What it wrote, by kind: states, KV that left memory, KV copied ahead, windows; and pages written again after a full cache gave them up. `disk.kv_demotions` and `disk.kv_copies` count the pages. |
| `disk.quota_given_up.window_parts`, `kv_copies`, `state_copies`, `states`, `states_in_use` | What a full cache gave up to make room. |
| `disk.write_behind.waiting`, `durable`, `unneeded`, `refused` | Points copied ahead: queued, written, gone on from first, and refused for want of room or budget. Points may wait on an idle engine: without `--persistent-cache` until memory runs short, which is no work still to come. |
| `disk.damage.checksum_failures`, `cut_copies` | Damaged or cut copies found in a persistent cache; each is computed again, and the log names it. |
| `disk.persistent`, `taken_back` | Whether the cache is persistent, and what the start took back. |
| `kv_spill` | [KV on the SSD](server.md#kv-on-the-ssd), where the model can: the `requests` by mode (`resident`, `spill`), `converted` from one to the other, `bounded` in their output, ended there (`length_ends`; `converted_…` counts the converted ones), `refused` (`quota`, `write_budget`, `closed`) and `waiting_quota`; `pages`, `write_through`, `spill_moves`, `releases`, `released_pages`, `rewrites`, `restores`, `quota`, `block_cache` and `history_stream`. `memory_plan.budget.kv_spill` holds its floors, or `null`. |
| `response_store` | The [stored responses](#responses-state): entries, bytes, evictions, hits and misses. |
| `tokenizer_cache` | Reused tokenized prompts: `hits`, `misses`, `evictions`. |
| `images.pixels_requested` | Images whose pixels the engine asked for. |

**Model and settings**

| Field | Meaning |
| --- | --- |
| `identity.kv.format`, `identity.cache.cached_states`, `identity.cache.activations` | The precision served: `--kv-format`, `--cached-states` (`none` for a model without recurrent states) and `--activations`. |
| `identity.kv.target_model_sha256`, `identity.cache.loaded_model_layout_sha256` | Digests of the weights as they loaded, which differ between the two `--weights` of a [16-bit model](models.md#16-bit-weights). |
| `identity.cache.rope_scaling` | YaRN of a `--max-context` past 256K: `type`, `factor`, `original_context_tokens`; else `null`. |
| `vision`, `input_modalities` | Whether images and PDFs are taken, and `video`. |
| `reasoning_switch` | Whether an effort of `none` turns the model's reasoning off ([reasoning effort](server.md#default-reasoning-effort)); `false` for Flint, Inkling 2, Mistral 5 and Muse Glimmer, and under `--reasoning-effort`. |
| `reasoning_effort`, `reasoning_effort_aliases` | `--reasoning-effort`, or `null`; and the efforts served as another, such as `{"medium": "high"}`. |
| `strict_thinking` | The [mode](server.md#strict-thinking), the `requests` it held and those the output limit ended while they thought (`thinking_open_at_length`). |
| `chat_template.later_system` | Whether system messages after the first render in place: `native`, `patched` or `unsupported`. |
| `chat_template.later_tools` | Where [their tools](#declaring-tools) are declared: `in_place` or `top_level`. |
| `tool_calls.rejected`, `structured_output.keywords_not_enforced` | Calls that did not end as calls, and schema keywords that were not enforced. |

**Server**

| Field | Meaning |
| --- | --- |
| `instance.pid`, `host`, `port` | The server's process and address; `port` is `null` on a UNIX socket. |
| `transport.recovering`, `transport.stopped`, `transport.error` | Whether the engine is being restarted or was given up ([engine restarts](server.md#engine-restarts-and-sleep)), and why. |
| `transport.status_stale`, `transport.restarts` | Whether this snapshot is old, and how often the engine was restarted. |
| `http.request_body_bytes`, `http.max_request_bytes`, `http.video_frame_bytes` | Request bodies held, their limit, and the disk that video frames take. |
| `latency` | Histograms of the server's own steps: body, preparation, tokenization, grammar, images, queue and first token (`http_ttft`, from before the upload). |
| `grammar_cache` | Whether compiled grammars are reused. |
| `console.dropped_lines` | Log lines dropped because nobody read them ([console](server.md#console)). |

## Errors

Every API answers an error in its own shape. OpenAI's: `{"error": {"message",
"type", "code"}}`, with `type` `server_error` for a 5xx status and
`invalid_request_error` otherwise. Anthropic's: `{"type": "error", "error":
{"type", "message"}}`, without a code: `type` is Anthropic's for the status, such
as `not_found_error` for 404 and `overloaded_error` for 503. `/v1/systemone` answers
an invalid request with 422 and `detail`, and uses 529 for every 503. A connection
refused before its request was read gets OpenAI's shape on every path.

Every 503 and 529 has a `Retry-After`: a second; while the engine restarts, about
as long as that should take, at most 59 s; for `kv_write_budget`, until the budget
has refilled. The codes a client may act on:

| Status | `code` | Meaning |
| --- | --- | --- |
| 400 | `invalid_request_error` | A malformed request, or a field Splash cannot honor; the message names it. |
| 400 | `limit_exceeded` | The new [images and videos](#images-and-pdfs) need more memory than one request may take. Send fewer or smaller ones. |
| 400 | `context_length_exceeded` | The prompt exceeds the context, or does not fit in this server's memory or SSD cache even alone. The message gives both counts (`prompt exceeds the context window: N tokens > M maximum input tokens`, in Messages `prompt is too long: …`) and what helps: a shorter conversation, a larger `--max-memory` or `--max-cache-disk`, free disk space, or for images a smaller image or `--max-image-pixels`. Agents compact on it. The log keeps the engine's own code (`capacity_exhausted`, `kv_disk_quota`). |
| 400 | `request_quarantined` | The engine failed twice in a row while it ran this request. It is refused for an hour, or until the server restarts ([engine restarts](server.md#engine-restarts-and-sleep)). |
| 401 | `authentication_error` | The API key is missing or wrong. |
| 403 | `forbidden` | A Host or Origin the server does not serve; the message names the flag that admits it. |
| 404 | `model_not_found` | `model` is neither the served ID nor an alias. |
| 404 | `previous_response_not_found` | The stored response is gone; send the full history. |
| 408 | `request_timeout` | The upload stalled or ran past its time. |
| 413 | `request_too_large` | The body exceeds `--max-request-size`. |
| 415 | `invalid_request_error` | The body is not `application/json`, or is compressed. |
| 500 | `engine_failed` | The engine failed for good; the server exits with status 69 ([engine restarts](server.md#engine-restarts-and-sleep)). |
| 500 | `model_result_invalid` | The model computed no valid number for this request; others go on ([failures](internals.md#failures-and-crash-traces)). |
| 500 | `vision_unreadable` | The model's vision tower could not be read from its file. Restore or reinstall the model and restart the server; the log names the file. |
| 500 | `output_validation_failed` | A structured answer could not be checked in time ([structured output](#structured-output)). |
| 500 | `internal_server_error` | A fault in the server; the log names where it arose. |
| 501 | `not_implemented` | An HTTP method the server does not have. |
| 503 | `engine_recovering`, `runtime_unavailable` | The engine is restarting; the first refuses a new request, the second ends one that ran. Retry. If the message says that recovery is blocked, the old engine does not exit: check `/health`. |
| 503 | `server_shutdown` | The server is stopping. |
| 503 | `frontend_overloaded` | Too many requests (`--queue-size`) or connections, or too much input at once; retry. |
| 503 | `image_staging_busy` | Other requests' [images](#images-and-pdfs) take the room; retry. |
| 503 | `resource_timeout` | The request got no memory, or no room on the SSD, in time; retry, or free memory. |
| 503 | `mask_timeout`, `runtime_busy` | The output's grammar could not be passed to the engine in time; retry. |
| 503 | `kv_unreadable` | Part of the request's KV could not be read back from the SSD; a retry computes it again. |
| 503 | `kv_write_budget` | The request's KV must go to the SSD, and `--max-cache-disk-writes` is spent; `Retry-After` says until when. |
| 504 | `request_timeout` | The request's `timeout`, or `--request-timeout`, ran out. |
| 505 | `http_version_not_supported` | Not HTTP/1.0 or HTTP/1.1. |
