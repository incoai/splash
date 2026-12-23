# API

Splash serves OpenAI's Chat Completions, Completions and Responses APIs and
Anthropic's Messages API. OpenAI SDKs take the base URL
`http://127.0.0.1:8000/v1` and Anthropic SDKs `http://127.0.0.1:8000`, on the
port `--port` sets. With [authentication](server.md#network-and-authentication) off any
API key works; with it on, clients send the server's key. `model` names the
served model ID or one of its [aliases](server.md#api-model-aliases), as `/v1/models`
lists them; another name returns 404 `model_not_found`, which Messages, whose
errors carry no code, answers as a `not_found_error`. Chat, text completion and
Responses requests that omit it, or send it empty, get the served model;
Messages requires it.

## Endpoints

| Method and path | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/completions` | OpenAI text completions |
| `POST /v1/responses` | OpenAI Responses |
| `GET`, `DELETE /v1/responses/{id}` | A stored response ([Responses state](#responses-state)) |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/messages/count_tokens` | A Messages request's prompt tokens, images included, as `{"input_tokens": N}`, without inference |
| `POST /v1/chat/completions/count_tokens` | A Chat request's prompt tokens, images included, as `{"input_tokens": N}`, without inference |
| `GET /v1/models`, `/v1/models/{id}` | The served model and its aliases, with the context limit, the input it takes (`input_modalities`), what a request may carry (`limits`: `request_bytes`, `images`, `image_bytes`, `image_source_pixels`, `image_jpeg_source_pixels`, `image_aspect`, `pdf_bytes`, `pdf_pages`, as [images and PDFs](#images-and-pdfs) has them) and what reasoning efforts do ([default reasoning effort](server.md#default-reasoning-effort)) |
| `POST /tokenize`, `/apply-template` | A text's tokens, or a conversation's rendered prompt, without inference |
| `POST /v1/judgments`, `/v1/systemone` | Scores over fixed answers ([judgment contracts](#judgment-contracts)) |
| `POST /v1/images/generations`, `/v1/images/edits` | OpenAI Images, with `--generation` ([images and videos](#images-and-videos)) |
| `GET`, `POST /v1/videos`, `GET`, `DELETE /v1/videos/{id}`, `GET /v1/videos/{id}/content` | OpenAI Videos, with `--generation` ([images and videos](#images-and-videos)) |
| `POST /v1/memory/release` | Gives the weights and the steps' scratch back now, as the idle release does, when no request is in service, and the prefix cache's memory as it writes the cache to the SSD cache (dropped where that cache takes no writes); the next request restores the weights and the scratch and reads back, or prefills again, what it reuses ([explicit release](internals.md#explicit-weights-release)). It takes no body (or `{}`); `200` with `{"released": true, "weights": …}`, `409 engine_busy` while the engine serves a request or restores its weights, `503 engine_busy` when the engine does not answer within 5 s, `503 engine_recovering` or `server_shutdown` while the engine restarts or the server stops, and `500 engine_failed` once the engine has stopped for good, before the server exits |
| `POST /v1/gpu-share` | Sets the share of the time the engine keeps the GPU at work, as `--gpu-share` does at the start, from the engine's next command on, and for every engine a restart starts after it ([GPU share](internals.md#gpu-share)). The body is `{"percent": P}`, a whole percent from 50 to 100; `200` with `{"gpu_share": …}`, the status's section; `202` with `{"gpu_share": {"percent": P}}` when the engine, in a long command, has the share but has not answered within 5 s: it takes it once that command ends, and a restart starts with it; `400` for another body, a percent below 50 too, `401` without the API key the server takes, `415` for a body not sent as JSON, `503 engine_busy` when the share could not reach the engine within 5 s, `503 engine_recovering` or `server_shutdown` while the engine restarts or the server stops, `503 runtime_unavailable` when the engine fails as it is asked, before a restart begins, `503 frontend_overloaded` while as many requests are in flight as the server takes |
| `GET /status`, `/metrics` | JSON status and Prometheus metrics ([status](#status-readiness-and-metrics)) |
| `GET /health` | 200 while the server answers, or 503 if a failed engine is overdue to exit; public |
| `GET /ready` | 200 while the engine is ready and the server admits requests, else 503; public |
| `GET /` | The chat page; public, and gone with `--no-webui` |

## Request fields

A field set to `null` is one left out, at a request's top level on every
endpoint and in the optional fields Splash reads in its messages, content blocks
and options, as clients that write every field they do not set as `null` mean
it; in tool arguments, schemas and template variables `null` is a value. Chat
Completions, text completions, Responses and Messages share these fields:

- `stream`: stream server-sent events. In Chat and text completions,
  `stream_options.include_usage` adds usage to the stream; their non-streaming
  responses always include it.
- `priority`: `foreground`, `normal` (the default) or `background`. Higher
  priorities run first. To keep lower priorities moving, Splash temporarily
  raises a request one level for every 10 seconds it spends waiting behind
  higher-priority work, including work waiting for a token mask, until a
  command commits its prompt rows or a token. Waiting among peers preserves
  the accumulated time without adding to it. Beside steady `foreground` work
  that leaves it a lane and memory, a `normal` request commits prompt rows or
  a token at least every 10 s and a `background` one every 20 s, each plus up
  to two commands: the one under way and its own. On a model whose prefill
  runs in passes such a command can take seconds. A promotion does not put
  a request at the head of its new priority: a long promoted prompt can wait
  longer behind `foreground` prompts with fewer rows left.

  If a higher-priority prefill directly replaces another between passes,
  the discarded computation also counts toward the interrupted requests'
  wait. If a request gives up its lane first, for example because all lanes
  are busy, it keeps its accumulated wait without credit for discarded work.

  A promoted request keeps its turn for one prefill command or decode step,
  its lane too: a request of the priority it was promoted to waits for that
  command. While a request of a higher original priority waits to prefill as
  the command is planned, the command holds at most one chunk (2,048 tokens).
  If restoring its history takes it back to decode, it keeps the turn for
  one decode step. Requests sharing a partially executed command move up
  together, so that the command goes on beside the work they waited behind.
  A prompt above the priority the command started at replaces it only if it
  holds a lane: a queued one can wait for the command's last pass.

  Promotion sets no deadline for the first token: a foreground request can
  wait several seconds for a promoted command. Promotion cannot reserve a
  free lane or override the memory limit. Memory pressure can still suspend
  a request according to its original priority.
  See [admission and eviction](internals.md#admission-and-eviction).
- `timeout`: the seconds a request may take from its arrival; it can only
  shorten `--request-timeout`. A request that runs out returns 504
  `request_timeout`.
- `seed`: a 64-bit integer, random when omitted or `-1`; another negative seed
  is taken as its 64 bits ([sampling](#sampling)).
- `stop`: a string or up to four strings, OpenAI's limit. Messages takes
  `stop_sequences`, an array of strings that each hold a character other than
  whitespace, as Anthropic requires; Anthropic sets no count, and Splash takes
  up to four, which bound the memory and time of its stop search. A stop is at
  most 16,384 characters (a longer one returns 400). A stop string ends the
  output where the model writes it, inside a tool call or structured output too,
  which it cuts as the token limit does ([tool calls](#tool-calls)): no call of
  the output counts as made, and the finish reason is the stop; a cut
  structured answer is not validated. It is searched for in what a client
  receives of the output: a format whose messages open with a header of text,
  as Muse Glimmer's `<|start|>assistant to=RECIPIENT<|message|>` spells its
  recipient in ordinary tokens, keeps its headers out of the search, so a stop
  such as `user`, `self` or `to=` ends no output at a header ([chat
  formats](models.md#chat-formats)).
- `return_progress`, with `stream` true: prompt progress before the output
  ([output limits and streaming](#output-limits-and-streaming)).
- `cache_salt`: a nonempty string. A request shares cached prompts, their
  tokens, KV and states, only with requests of the same salt, and a request
  without one only with others without one. A salt no other request uses
  makes it compute its whole prompt itself, except its images' encoded rows,
  which it may take from one cache the runtime keeps for every request, keyed
  by the image and not the salt. A unique salt still allows cache writes.
  Splash has no per-request cache opt-out. Sending `"cache_prompt":false`
  does not disable caching.

Chat Completions also takes `messages`, whose system and developer messages may
carry `tools` of their own, `tools`, `tool_choice` and `parallel_tool_calls`
([tool calls](#tool-calls)), `response_format`
([structured output](#structured-output)), `reasoning_effort` (`none`,
`minimal`, `low`, `medium`, `high`, `xhigh` or `max`; `off` is the same as
`none`, as Qwen4's template names it) and `chat_template_kwargs`
([default reasoning effort](server.md#default-reasoning-effort)),
`enable_thinking`, which is `chat_template_kwargs`' `enable_thinking` sent at
the top level (the two may not differ),
`thinking_token_budget` ([thinking token budget](server.md#thinking-token-budget)),
`preserve_thinking`, which reaches the template (Qwen3.6's keeps the reasoning
of turns before the last user message only with it, Qwen3.8's and Qwen4's unless
it is `false`), `max_completion_tokens` or `max_tokens`, `ignore_eos` and the
[sampling](#sampling) fields. The reply's reasoning comes in
`reasoning_content`, beside `content`, in the message and in each stream
delta, but for a request that turns Muse Glimmer's reasoning off, which gets
none ([default reasoning effort](server.md#default-reasoning-effort)). Send
an assistant message back with its `reasoning_content` (or `reasoning`
text): the templates of Qwen3.8 and Qwen4 render a think block for
every earlier turn, an empty one where the reasoning is missing, and over a
history of empty blocks the model often stops reasoning and plans in its answer.
Message content may hold Responses' `input_text`, `output_text` and
`input_image` parts too, and a `refusal` part, an assistant's refusal, is text.
What a request sends is text to the model, never one of its control tokens: a
`<tool_call>`, `<think>` or `<|im_end|>` that a message, a tool result, a call
or a tool definition spells reaches the model as those characters, in every API,
and so does one that a text only begins, such as a call's name ending in
`<|im_end|` before the `>` the template writes after it
([tokenizer and chat templates](models.md#tokenizer-and-chat-templates)). The
reply is read the same way: a tag ends the reasoning, frames the answer or opens
a call only where the model wrote the tag's token, and one the model spells in
text, as a reasoning or an answer that quotes `</think>` or `<tool_call>` does,
is that text, in the reasoning or the answer where the model wrote it. A
U+0000 in any of them reaches the model as U+FFFD, as a lone surrogate does: a
template may delete the character, and with it what kept a tag apart. A
history tool call whose `arguments` are not a JSON object,
such as one the output limit cut, is kept as text, so the conversation
continues. `n` other than 1, `logprobs: true` and a `top_logprobs` return 400.

`POST /v1/completions` serves OpenAI's legacy text completions. `prompt` is one
string, which the loaded tokenizer encodes as a raw prompt, adding its own
special tokens such as a BOS and recognizing special-token strings, or one array
of token IDs from its vocabulary. A string that already begins with the model's
BOS gets no second one, here and from `/tokenize` with `add_special`, so the
prompt `/apply-template` returns can be sent as it is; token IDs are the prompt
as sent. No chat template, reasoning split, tools or
images apply: `text` is the generated text, decoded without special tokens.
`max_tokens` defaults to 16, OpenAI's default for the endpoint; that or a
larger value is lowered to what the context leaves, as in Chat
([output limits](#output-limits-and-streaming)). The sampling fields
below, `seed`, `stop`, `priority`, `timeout` and `stream` with
`stream_options.include_usage` work as in Chat. Batched prompts, `suffix`,
`echo`, `logprobs`, `best_of` and `n` other than 1 are rejected.

Responses takes `input` and `instructions`, function and custom (freeform)
`tools` and `namespace` groups of them, `additional_tools` input items,
`tool_choice`,
`parallel_tool_calls`, `reasoning.effort` (Chat's `reasoning_effort` values),
`thinking_token_budget`,
`text.format` for structured output, `max_output_tokens`, the sampling fields,
Chat's `ignore_eos`, `chat_template_kwargs` and `preserve_thinking`, and `store`
and `previous_response_id` ([Responses state](#responses-state)). Reasoning
comes back as `reasoning` output items. `conversation`, `background: true` and
`truncation` other than `disabled` return 400; Splash compacts nothing, so
`context_management` leaves the input as sent. A tool that OpenAI's servers run
(`web_search`, `file_search`, `code_interpreter`, `image_generation` or a remote
`mcp` server) returns 400 saying so: Splash runs no tool itself, so offer it as
a function tool your client runs, or leave it out.

An `additional_tools` input item, as Codex sends in place of top-level
`tools`, offers its `tools`, which are what the top-level `tools` takes, from
where it occurs, as a Chat system message's `tools` do: a later item that
declares a tool again, as Codex does a tool that changed, replaces its earlier
definition.

A custom tool, such as Codex's `apply_patch`, reaches the model as a function
of one string parameter, `input`, whose description carries the tool's
`format` (its grammar, or plain text); the grammar describes the input and
does not constrain it. A call comes back as a `custom_tool_call` item with the
input as the model wrote it, streamed as one
`response.custom_tool_call_input.delta` and `.done` when the call closes;
`custom_tool_call` and `custom_tool_call_output` items are taken as input, and
`tool_choice` `{"type": "custom", "name": ...}` names one.

Messages takes `max_tokens`, `system`, `messages`, custom `tools` (every one
declared in the prompt, `defer_loading` ones too, so a `tool_result`'s
`tool_reference` blocks from a tool search render as text naming the tools
found; a system message's `tool_addition` and `tool_removal` blocks change
them in order: a `tool_definition` adds a tool or replaces the one of its name,
and a removed tool is left out until a later block adds it again),
`tool_choice` (`auto`, `any`, `tool` or `none`, with
`disable_parallel_tool_use`), `stop_sequences`, the [sampling](#sampling)
fields, of which Anthropic defines `temperature`, `top_p` and `top_k`, Chat's
`ignore_eos`, `thinking`, `output_config` and Chat's `chat_template_kwargs`,
whose `enable_thinking` outranks `thinking`. Otherwise `thinking` sets the
effort: `{"type": "enabled", "budget_tokens": N}` and
`{"type": "adaptive"}` reason at `output_config.effort`, one of `low`, `medium`,
`high` (the default), `xhigh` and `max`, while `{"type": "disabled"}` and an
omitted `thinking` ask for none, under which the Qwen families do not reason
and Muse Glimmer starts in its answer, or, offered a tool it may call, reasons
at `low` in no `thinking` block; Flint, whose model decides each turn,
and Inkling 2, which still reasons briefly at `none`, may ([default reasoning
effort](server.md#default-reasoning-effort)). Enabled thinking requires `budget_tokens`, an integer
of at least 1024, which caps it ([thinking token
budget](server.md#thinking-token-budget)). Reasoning comes back in `thinking` blocks.
With `thinking.display` `omitted` (or `updates`) a block carries no text, and its
reasoning travels encrypted in its `signature` under the key in `thinking.key`
([files Splash writes](server.md#files-splash-writes)); a later request that sends the
block back has the reasoning restored. A signature Splash cannot read, such as
another provider's, keeps the block's visible text without recovering the
private reasoning. Structured output is `output_config.format` (or
`output_format`) with a JSON schema. In `context_management`, a
`clear_thinking_20251015` edit with `keep: "all"` sets `preserve_thinking`;
Splash makes no other edit, so the model reads the conversation as sent.

`POST /tokenize` accepts `{"content":"hello","add_special":false}` and returns
`{"tokens":[...]}` using the loaded tokenizer. Special-token strings are recognized;
`parse_special:false` and `with_pieces:true` are unsupported.
`POST /apply-template` accepts Chat-style `messages`, `tools` and reasoning options,
and returns `{"prompt":"..."}` using the same template as generation.
`add_generation_prompt` defaults to true. Image and video prompts retain textual
placeholders, and a video is not decoded, its data URL only checked; raw
tokenization does not account for image or video embeddings (use `count_tokens`
for that).
Nor does it tell a tag a message quotes, which the prompt encodes as text, from
the template's own: `/tokenize` reads both as the token, so the tokens of a
returned prompt are the request's only where it quotes none.
Both endpoints run without inference and share bounded preparation capacity with
`count_tokens`; they can inspect prompts larger than the serving context limit.

`POST /v1/chat/completions/count_tokens` accepts the same `messages`, images,
tools and reasoning options as Chat Completions and returns `{"input_tokens": N}`.
The count includes the chat template and image embeddings, even when the prompt
exceeds the serving context. It does not generate an answer or reserve output
tokens. Both count endpoints and `/apply-template` take `cache_salt` as the
generation APIs do ([request fields](#request-fields)): the tokenized history
a prompt reuses and keeps is that salt's.

## Request limits and timeouts

HTTP request bodies need a `Content-Length` and are limited to 128 MiB;
`serve --max-request-size 256M` overrides this. Concurrent input bytes share a
budget of at least 512 MiB (or twice the request limit), including retained
generation inputs and the image data URLs needed to start or resume a request.
These URLs stay charged while the request holds them. An image decode already
in progress can hold them past cancellation. The budget covers input bytes.
Large ASCII/base64 strings can use roughly twice their encoded size during
JSON parsing alone. Decoded images and object-heavy JSON need additional memory.
Oversized requests return 413; exhausted ingress capacity returns 503. Image and
model context limits apply independently. Stored Responses history is charged
before decoding. Uploads allow 30 seconds of inactivity; total upload time is
limited to 30 seconds plus the body size at 512 KiB/s (286 seconds for 128 MiB),
capped by `--request-timeout` when set. Timed-out uploads return 408 and release
their input reservation. An upload refused before it is read, such as one over
the shared budget, is still received on these terms, so a client that sends its
whole body before reading the response gets the refusal. An inference request
ends when its client disconnects, and a client that shuts down its sending side
after the request, as `nc` does at the end of its input, counts as disconnected
and gets no response. So does a client that stops answering without closing its
connection, as a Mac asleep or off its network does: TCP keepalive drops the
connection 60 seconds after its last data. A response write waits up to 30
seconds for a client that has stopped reading, past `--request-timeout` too, and
the request counts against `--queue-size` until then. `/status` reports
`http.request_body_bytes` and `http.max_request_bytes`. A body's JSON nests at
most 128 levels of arrays and objects; deeper is refused as invalid JSON. A
history tool call's arguments nested deeper stay text, as other arguments that
are not a JSON object do.

The server holds at most `--queue-size` + 64 connections at once (96 by
default, 192 at `--max-concurrent-requests 64`), each in a connection slot. A
connection waits for its request without a thread until the request's head, its
request line and headers, has arrived, or its client has closed; one of the
server's worker threads, one per slot and all started with the server, then
reads and serves the request, and the connection
keeps its slot until it has been answered. A connection carries one request:
every response says `Connection: close`, and the server closes the connection
after it, so a client sends each request on a new connection, and one sent after
another on the same connection, pipelined, is not answered. The server takes
every connection the kernel holds at each wakeup and starts no thread while
connections arrive: macOS queues at most 128 connections the server has yet to
take and resets those beyond, so the accept loop must keep up with a burst. The
head is due 30 seconds after the server accepted the connection, which is closed
without a response if the head has not arrived by then; a head that passes 64
KiB goes to its thread unfinished, to be read with 30 seconds allowed between
reads. When every slot is taken, a connection still waiting for its head, or
receiving an upload refused unread, gives way to the new one, the longest
waiting first, so stalled clients cannot lock others out; when every slot holds
a request whose head has arrived, the new connection is refused. A connection
refused, or giving way, before its request is read gets a fixed 503 with code
`frontend_overloaded` in OpenAI's shape whatever its path ([errors](#errors)).
After any response, the server reads and drops what the client still sends until
the client closes or 2 seconds pass, so that the client reads the response
rather than a reset, even one that sends its request only after a refusal, or
another request after its first. At most 1024 such connections linger at once;
one more takes the place of the one answered longest ago. The server raises its
soft limit of open files to 10240 at start (macOS starts a process at 256), so
the connections it holds cannot exhaust it.

## Sampling

Chat, text completions, Responses and Messages sample with `temperature`
(in [0, 2]), `top_p` (in (0, 1]), `top_k` (a positive integer, 0 or
-1), `min_p` (0, in [0, 1]), `presence_penalty` and `frequency_penalty` (0, in
[-2, 2]) and `repetition_penalty` (1, positive). The defaults of `temperature`,
`top_p` and `top_k` are the ones the served model's family publishes in its
`generation_config.json`, with thinking or without: 1.0, 0.95 and 20 for the
Qwen families and Flint
(Qwen's, and the same numbers in Flint's GGUF release), but 0.6, 0.95 and 20
for Qwen3.5-122B-A10B (its and Ornith-1.5-122B's), for Inkling-2-Mini
`temperature` 1.0, the only value its file sets, with `top_p` 1.0 and `top_k`
0, so that it samples over every token, and 1.0, 0.95 and 64 for
Muse-Glimmer-1.5-30B (its file's, and its GGUF's `general.sampling` keys). The
publishers set no penalties: a
model card's other sets, such as Qwen's for thinking off (`temperature` 0.7,
`top_p` 0.8, `presence_penalty` 1.5) and the `presence_penalty` 1.5 that
Qwen3.6-35B-A3B's and Qwen3.5-122B-A10B's cards give for general tasks, are
for a client to send or for `--sampling-default`. Each field that is out of
range returns 400 naming it, on every route. A
nonzero temperature below 0.01 samples at 0.01, and the penalties rewrite the
raw logits before temperature, for greedy requests too: repetition divides a
positive logit and multiplies a negative one for every token of the prompt or of
the output so far, and presence and frequency lower the logit of every output
token by `presence_penalty` plus `frequency_penalty` times its count.
Speculative decoding stays exact: each verified draft position counts the draft
tokens before it, so a penalized request samples as it would without a draft.
Splash does not implement `logit_bias`: a non-empty one returns 400; `null` and
`{}` are accepted. Like HF, repetition counts every prompt token: with
the Qwen templates that includes the tool-call syntax every tool-enabled system
prompt carries, earlier tool calls and reasoning, and the `<think>` markers of
the generation prompt, so a `repetition_penalty` above 1 can delay tool calls
and the end of reasoning and change names copied from the context. The
penalties count and lower every token, control tokens among them, for every
family, and a call's syntax repeats from one call to the next: Qwen's tags
inside a call are text, and Muse Glimmer's messages open with headers of text,
`assistant`, ` to` and their recipient, and its calls spell `atem` six times
each in their `<atem:…>` tags, so a frequency penalty lowers a turn's later
calls most. On Muse Glimmer the penalties can make the model write stray text
of its call tags, such as `</tool:function_calls>`, into the content and drop
tool calls. Leave the penalties out of a turn that may call tools, or make its
tools strict, whose grammar holds each call to the template's layout ([tool
calls](#tool-calls)). Anthropic
defines no penalties and no `min_p` for Messages; Splash's Messages takes
them and `logit_bias` as Chat does, with the same 400 for a bad value, so that
a client whose requests go only to Messages can set them too.

`--sampling-default NAME=VALUE` (repeatable) sets the value a sampling field
takes when a request leaves it out, in place of the default above. A value
the request sends still wins, and of two pairs for one name the last wins.
`splash serve` refuses a value a request may not set before it downloads
anything, with the words of the request's 400.

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --sampling-default temperature=0.6 --sampling-default presence_penalty=1.5
```

After temperature, `min_p` first drops every token less
likely than `min_p` times the most likely one, `top_k` then keeps the most
likely of the rest, every one when it is 0 or -1 or past the vocabulary, and
`top_p` then the fewest of those whose probabilities, renormalized over them,
sum past it. All three apply to the whole vocabulary, exactly, for the first
token and every verified draft position alike: the sampler sums each row's
softmax denominator, finds where its distribution ends without sorting the
vocabulary, and draws over every token the distribution keeps, each verify row
with uniforms of its own. A verify row tests the draft tokens its draft drew
there, in the order drawn, keeping draft token i with probability
min(1, p_i / q_i) of the target's and the draft's probabilities after the
ones before it (the target's residual after each rejection), and draws from
the last residual where it keeps none ([Drafts](models.md#drafts)); a decode
cycle keeps a draft token only where the row before it selected that token,
and then the selection of the last row it keeps, so every token it emits is a
draw from the target. With speculative decoding a nonzero
`min_p` is one more cut of the target
distribution, which the draws read as they read the others, so sampling stays
exact. A request
that keeps only its most likely token, at a `min_p` of 1 or a `top_k` of 1,
decodes greedily, its draft's proposals too: it selects what sampling would
but for equally likely tokens, of which it takes the lowest id.

A lane's arithmetic can depend on the batch it decodes in and on how its prompt
is chunked. On a GGUF MoE target, an expert that a step routes at most two rows
to runs them on the column tile, which sums in another order than the staged
matmul, so a row's result also depends on the rows decoded or prefilled beside
it. Dense attention adds up a request's history in splits, whose size a decode
step sets for all its requests, so a score's last bits follow the requests
beside it. Inkling-2, Qwen4-35B-A3B and Muse Glimmer default to
`--activations bf16`. Other models default to `--activations auto`. On M5 and
later Macs with `auto`, attention over INT8 KV scores INT8 queries where its
splits read 8 pages or more, which follows the chunk's rows and history and,
in verify, the batch's longest lane; a target's Q8_0 projection or MLX one of
4, 5 or 8 bits in groups of 64 rounds
its prefill rows to int8 when their chunk, with the rows prefilled beside them,
has more than 64 rows; and a rotated PQ2_0 projection decodes in int8
activations on plans of 16 rows or more, though not on a lone lane's split plans
of 8 rows, which keep bf16.
Concurrent requests change the batch and the chunking, and chunk boundaries also
come from the cached boundary a request resumes from, from a boundary another
request waits to resume from, and from one whose state, or the KV past it,
memory could not hold. A GDN state rounds by the states a chunk captures too (a
replay point, junction or checkpoint): a scan in blocks starts its blocks again
after each ([Kernels](internals.md#kernels)), and with `--state-format bf16` the
state itself is rounded there. So under
`--verify-rows all` a greedy or seeded request repeats its output when it runs
alone with the same cached prefixes and memory to spare (below); alongside other
requests, or with other prefixes cached, it can differ. A request's own repeat
is such a case: served from the prefix cache, it computes only the rows past the
state its first run cached, and its draft's context comes back from 4-bit codes
([Drafts](models.md#drafts)), so its output can differ from that run's, which
computed the whole prompt; repeats meant to match each take a `cache_salt` of
their own (below). By default a decode cycle's rows follow the step costs the
Mac measured, and the cost of a long history and the acceptance learned from
the requests served before
([Drafts](models.md#drafts)), and a row's result depends on the rows its step holds
(on a MoE target, on which rows share its expert tiles too): the same greedy
(temperature 0) or seeded request can give different text from run to run even
alone on an idle server, as on other engines that batch requests, while sampled
outputs keep their exact distribution. A request that restores nothing can still read cached KV: once a
command completes, each block it filled whose prefix, tokens and identity
(images and cache salt) match a cached block is swapped for that block's page,
which another command computed, and its later commands read it. A request
suspended for memory or for a higher priority can also resume from a state
another request cached past the blocks it had computed, and its replay then
reads the KV of the blocks it restores there. The Done line of the request log
counts the tokens of both, as does `metrics.cache.deduplicated_tokens` in Chat
Completions and text completions responses (in a stream, its usage chunk), and
`/status` sums them in `cache.deduplicated_kv_tokens`. One case goes uncounted:
while a request is suspended, blocks it computed can be evicted and computed
again by another request, and when it resumes it reads those as its own. A
request with a `cache_salt` no other request uses reads no cached KV, though its
images' encoded rows may come from another request's encoding of the same image,
which gives the same rows. Alone, it computes what it would on a server that
served nothing before, with two exceptions. The [Neural Engine
split](internals.md#neural-engine-prefill) may have stopped: the split stays off
for the life of the process, so such a server prefills on the GPU alone the
chunks a fresh one splits. And where other requests' cache leaves its states no
free memory, a state's prefill command can end at the state's boundary instead
of capturing it inside a longer command, which changes the chunks: `/status`
counts such cuts in `cache.capture_cuts`, and the plans made again for them in
`scheduler.replans`. Either way the logits differ slightly.

## Output limits and streaming

Chat's `max_completion_tokens` or `max_tokens`, Responses' `max_output_tokens`,
and text completions' and Messages' `max_tokens` bound a response's output from
above: a larger value than the context the prompt leaves generates up to the
context limit, since clients such as Claude Code ask for the same limit on every
turn; a [thinking token budget](server.md#thinking-token-budget) then keeps its
share of the context left. Omitted from Chat or Responses, the output may use
all the context the prompt leaves: the context limit, and `--request-timeout`
when set, are the only server bounds on a request that names no limit. A
response the context limit ends finishes as one its limit ends; Messages gives
it the `stop_reason` `model_context_window_exceeded`, not `max_tokens`, and so
does one the engine ends before its limit at what the SSD cache or memory holds
of a long request's KV ([KV on the SSD](server.md#kv-on-the-ssd)). An
invalid value returns 400 naming the field the request sent. Messages refuses
a final assistant message (prefill) with 400; `count_tokens` still counts it.

Chat, text completions, Responses and Messages accept `"ignore_eos":true`
(default false): the model never selects its own
stop tokens, and a draft proposal of one is rejected, so generation runs to its
output budget and finishes with `length` (Messages' `max_tokens`) unless a stop
string ends it first. Benchmarks use it
to generate a fixed number of tokens. Constrained tool calls, output under
`tool_choice: "none"` and structured output generate under a grammar, which
decides where the output ends, so combining them with `ignore_eos` returns 400.

Streaming requests accept `"return_progress":true` (default false). Before output,
`prompt_progress` reports `{total, cache, processed, time_ms}`: prompt tokens,
initial cached tokens, completed tokens including cache, and elapsed milliseconds
since prefill admission. Updates follow completed chunks and never regress during
recovery; they are not a time estimate. Chat uses empty-delta chunks, text
completions empty-text chunks, Responses `response.in_progress`, and Messages
`ping`. Queueing and prompt preparation do not advance this counter.
Non-streaming requests cannot enable it.

To watch prefill before the first output token, stream with
`return_progress`; `-N` makes curl print each event as it arrives:

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Explain speculative decoding."}],
    "stream": true,
    "return_progress": true
  }'
```

Until the first output token, each progress event carries `prompt_progress`
at its top level, with an empty `choices[0].delta`; the first event, which
carries the assistant's role, and the keepalives carry none.

While waiting for engine events, an idle stream sends a keepalive about every
two seconds. Some are SSE comments that clients skip. A keepalive shows the
connection is open. To see whether prefill is advancing, enable
`return_progress` or compare `active_requests[].prompt_processed` across
[fresh status snapshots](#status-readiness-and-metrics). A long command can
leave that count unchanged until it finishes.

If you close a stream through a proxy, cancellation depends on the proxy
closing its connection to Splash. Check `requests.cancelled` and
`active_requests` in `/status`. A command already running can finish before
the request disappears. An increase in `transport.restarts` indicates an
engine restart. Check `/ready` before sending new work.

Usage counts cached prompt tokens and the output tokens spent reasoning in each
API's own fields: Chat `prompt_tokens_details.cached_tokens` and
`completion_tokens_details.reasoning_tokens`, Responses
`input_tokens_details.cached_tokens` and `output_tokens_details.reasoning_tokens`,
and Messages `cache_read_input_tokens` (with `input_tokens` the uncached rest)
and `output_tokens_details.thinking_tokens`, in a stream's `message_delta`.
Responses `cache_write_tokens` is 0: clients price cache writes apart from the
rest of the uncached input, and the prefix cache keeps a prompt as prefill
computes it, at no cost of its own. So uncached input is `input_tokens` less
`cached_tokens`, as in Messages, which reports no `cache_creation_input_tokens`.

Beside the cached tokens, the same object (Messages: `usage` itself) says what
the request reused: `prefix_tokens`, how far the cache matched its prompt's KV;
`state_source`, where the state it resumed from was (`"memory"`, `"disk"` for
the SSD cache's copy, or null for none); and `lost_state`, true when a matched
block past that state once held a state that is gone, or when the request
matched a state whose prefix memory could not hold and started without it.
`cached_tokens` is what
the request resumed from and did not read again; `prefix_tokens` can go past it
where no state was kept, the matched KV past the state then read again.
`reuse_end` says why the reuse stopped where it did, and `reuse_end_tokens` that
end's tokens: `"nothing_matched"` (0), `"prefix_end"`, the prompt parting from
what is cached where the matched KV ends (that token), `"kv_without_state"`, KV
matched past the state it resumed from (the tokens of that KV, read again), or
`"disk_read_failed"`, a read from the SSD cache that failed, the request then
resuming from less (the tokens the read would have restored). The server's
`Started` line gives the same reason.

Every API keeps a response's state where its generation ended: at the last
32-token page boundary, counted from the start of the prompt, that the prompt
and its generated tokens reach, beside the state before its generation prompt.
A next request whose prompt renders that reply back token for token resumes
there and prefills only what follows that boundary: a Chat client that sends the
assistant message back as it came, a Responses client that continues with
`previous_response_id` or sends the output items back, a Messages client that
sends the assistant turn back. The template decides what it renders: Qwen3.8's
renders an earlier turn's reasoning by default, Qwen3.6's only after the last
user message (an agent's tool loop) or with `preserve_thinking`, so a reply
that reasoned resumes there only when its reasoning is sent back and rendered.
A next prompt that renders the reply otherwise, as one that leaves out its
reasoning or a text the model generated as tokens the text does not encode to
(`Any` `where` for `Anywhere`), resumes from the state before the generation
prompt. A response cancelled, failed or ended by a `stop` sequence keeps the
state at the last boundary its generation crossed, which a next prompt that
renders back the text up to it resumes from.

Such a state is opportunistic: memory that runs short drops it first, and the
SSD cache never writes it, so a client that never sends a reply back as it came
costs the cache nothing. A request whose prompt renders an earlier reply back,
as far as a page of that reply, whether a state was kept there or not, shows
that its conversation renders replies back: its own reply's state is kept as an
ordinary state where it lies past the page the reply shares with its prompt, and
memory that runs short writes it to the SSD cache as any, so the next turn
resumes after the reply under memory pressure too, and so is the state of each
later such turn. A reply that ends within that shared page, a short tool call,
keeps the opportunistic state: its next turn computes under 32 tokens again
where memory ran short.

Chat and text completions include a llama-server-style `timings` object, both in
non-streaming responses and in the final finish-reason chunk of a stream,
even without `include_usage`. Messages and Responses include the same object
in a complete response, and in a stream in `message_delta` and in the response
of `response.completed` or `response.incomplete`. `prompt_n` and `predicted_n` are the full prompt
and output counts; `cache_n` is the cached prompt count. `prompt_ms` measures
native start to first emission, and `predicted_ms` measures first emission to
completion. These elapsed intervals exclude the initial admission queue and
are not isolated GPU timings. `prompt_per_second` uses only uncached prompt
tokens; `predicted_per_second` excludes the entire first emission (which can
contain multiple speculative tokens). Thus rates use tokens processed in the
measured interval, not the full counts. An unavailable rate is zero, including
responses completed in one emission. A request that drafted adds
llama-server's `draft_n` and `draft_n_accepted`: the tokens its draft proposed
that its cycles verified ([Drafts](models.md#drafts)) and those verification accepted,
but for accepted proposals past the output limit or from one of the model's
stop tokens on; those a `stop` string then cuts still count. The end tokens a
[thinking token budget](server.md#thinking-token-budget) puts in place of the draft's
proposals are neither. They count that request alone, so
they hold under concurrency. `metrics.speculation` carries them with the
request's speculative `cycles`, the decode cycles in which its draft proposed
tokens, and the Done line shows what the draft yields per cycle,
`1 + accepted / cycles`; a request whose thinking budget ran out also took the
end's tokens in its cycles.

## Tool calls

With `tool_choice` `auto`, parallel calls allowed and no tool marked
`"strict": true`, nothing constrains the output: the model writes its calls in
the chat template's layout as it would without a grammar, and each call reads
back as written. A grammar constrains the output when any of these holds:

- `tool_choice` is `required` or names a tool;
- `"parallel_tool_calls": false`;
- a tool is strict;
- the request also sets a response format;
- `tool_choice` is `"none"`, which renders the tools like any other choice and
  prevents calls; in a format that writes a turn as messages (Muse Glimmer's)
  it also refuses the commentary that would stand beside them, so that the
  turn is its reasoning and its answer ([chat
  formats](models.md#chat-formats)).

A grammar's output ends no thinking on a stop token. Without one, a request
that offers tools ends its thinking only at its close under
`--strict-thinking auto` or `on`; the default is `off` ([strict
thinking](server.md#strict-thinking)).

The grammar holds each call to the template's layout and an offered tool's
name, and a strict tool's arguments to its schema; other tools' arguments stay
free. A strict tool's call follows the order of `properties` in its schema.
Once the call emits a later parameter, it cannot go back to a skipped one.
In Messages, a parameter listed only in `input_schema.properties` can be
omitted even if the prompt asks for it. To require a limit such as
`max_results` on every call, include its name in `input_schema.required`.
OpenAI's strict mode requires every field. A Responses tool that omits
`strict` is not strict.

The model writes each argument as text, which converts by the JSON types the
tool declares for that parameter. A type name reads whatever its case and the
space around it, as `STRING` reads as `string`, and the common aliases count as
the types they name: `str` and `text` as `string`, `int` as `integer`, `float`
as `number`, `bool` as `boolean`, `dict` as `object` and `list` as `array`. A
strict tool's grammar generates the type such a name stands for where its
dialect takes the name, as Draft 3 takes any: a parameter typed `int` is
written as an integer. Any other name, such as Draft 3's `any`, stands for no
JSON type, and a type that holds one constrains none, as one the schema does
not give: `["integer", "any"]` constrains no type, and
`{"type": "integer", "allOf": [{"type": "any"}]}` is an integer.

- A parameter whose type the schema does not give stays the text as written:
  one declared without a type, or with a type that holds a name of no JSON
  type; one the tool does not declare, unless `additionalProperties` gives its
  type; and every parameter of a tool whose schema gives no types.
- A parameter that cannot be a string takes the JSON its text spells, of
  whatever type; text that is not JSON stays text. Where the tool declares a
  boolean or null, `True`, `False` and `None` also read as `true`, `false` and
  `null`, as templates that write values through Jinja's `string` filter spell
  them.
- A parameter that may be a string takes the JSON its text spells only when
  that is of another declared type (an integer counts as a number); otherwise
  it stays the text as written.

| Declared type | Text | Argument |
| --- | --- | --- |
| `integer` | `42` | `42` |
| `integer` | `4.5` | `4.5` |
| `boolean` | `True` | `true` |
| `["string", "number"]` | `12` | `12` |
| `["string", "number"]` | `12:00` | `"12:00"` |
| `["string", "integer"]` | `0800` | `"0800"` |
| `str` | `42` | `"42"` |
| `any` | `7` | `"7"` |
| not declared | `7` | `"7"` |
| not declared | `seven` | `"seven"` |

Calls are not validated against their schemas; a client reports what its tool
rejects. A `stop` string may cut a call ([request fields](#request-fields)).

Which calls are returned, in every dialect:

- a call is returned under the name of the tool in `tools` it names: that
  tool's, or that of the one declared tool its name matches whatever its case,
  as a model may write a name (Flint writes `Bash` as `bash`); a call whose
  name matches no declared tool, or several, is returned under the name the
  model wrote: its client answers it as it answers a call of any tool it does
  not have, and the model goes on, where the call as text in the answer would
  end an agent's turn;
- streaming, a call streams as the model writes it, as OpenAI and Anthropic
  stream one, once its arguments begin as an object: at once in Qwen's,
  Flint's and Muse Glimmer's tags, whose arguments the server writes (Muse
  Glimmer's message to a tool the request declares at its name, one to another
  name once its block opens), and at the first non-space
  character, `{`, where the model writes its arguments as JSON (Inkling);
  arguments that begin otherwise make the call its text;
- not streaming, a call is returned once it closes, if its arguments read as a
  JSON object; otherwise it is the text the model wrote.

When a call does not end as a call:

| case | Chat, streamed | Chat, complete | Messages, streamed | Messages, complete | Responses, streamed | Responses, complete |
|---|---|---|---|---|---|---|
| JSON arguments not beginning with `{` | text | text | text block | text block | message item | message item |
| cut by the token limit | call ends with the arguments it sent; `finish_reason` `length` | call left out; `length` | `tool_use` block closed with the input it sent; `stop_reason` `max_tokens` | block left out; `max_tokens` | `function_call` item `incomplete`; response `incomplete` | item left out; response `incomplete` |
| cut by a stop sequence | as above; `stop` | call left out; `stop` | as above; `stop_sequence` | block left out; `stop_sequence` | `function_call` item `incomplete`; response `completed` | item left out; `completed` |
| arguments not JSON at the close (model-written JSON) | call as sent; `tool_calls` | text; `stop` | `tool_use` as sent; `tool_use` | text block; `end_turn` | item as sent; `completed` | message item; `completed` |

Text before such a call, and calls closed before it, stay. Each such call is
counted in `/status` `tool_calls.rejected` (`invalid_arguments`, `cut`) and
`splash_tool_calls_rejected_total{reason}`, and its request logs one line,
`Tool calls · request N · ...`. No model output answers with a 500.

The output is read as the chat template lays calls out, in the family's
syntax ([chat formats](models.md#chat-formats)). In Qwen's XML a call opens at
`<tool_call>` and the newline before `<function=`, and a value ends at
`\n</parameter>\n` where the next parameter, `</function>` or `</tool_call>`
follows; in Flint's GLM tags a call opens at `<tool_call>`, the function's name
follows it up to the first tag, and a value ends at `</arg_value>` where the
next `<arg_key>` or `</tool_call>` follows. A value may hold the tags in any
other order, as a file an agent writes may. Tags written otherwise are text.
Muse Glimmer's call is a message of its own to the function,
`<|start|>assistant to=NAME<|message|>`, whose recipient names it, its
arguments in a block, `<atem:function_calls>`,
`<atem:invoke name="NAME">`, an `<atem:parameter name="KEY">` for each and
their closes: a message to a tool the request declares is that tool's call
whatever it holds, the call without its arguments where it writes them some
other way, and a message to any other recipient but `self`, `user` and
`commentary` is a call where its block opens right after the header, and
otherwise the text it holds, its header with it. A value ends at
`</atem:parameter>`, with or without the line break after it, where the next
`<atem:parameter name="`, `</atem:invoke>` or `<|eom|>` follows, and the call at
`</atem:invoke>`, with or without `</atem:function_calls>` after it; the names
in its tags are attribute values, read with `&amp;`, `&quot;`, `&#39;`, `&lt;`
and `&gt;` undone, and the name the block writes again in
`<atem:invoke name="...">` is not read (on the served model it was the
recipient's in 40 calls of 40). A tool named `self`, `user` or `commentary`,
whose call would open as the model's reasoning or text, cannot be offered to
it: a request that declares one returns 400. Its template names a tool's
result by the call it answers, so a Chat `tool` message without a
`tool_call_id` returns 400 before it renders, `messages[N] is a tool message
without a tool_call_id: this model's chat template names a tool's result by
the call it answers`, N the message's index in the request; the other
families' templates render such a result.
Besides:

- names lose the space around them, and a call's name is one a tool could be
  declared under, by the rule for a tool's name below: an opening that names
  no function, or whose name is not one, such as a name too long or one
  holding a line break, opens no call and reads as the text the model wrote,
  and a call after it still reads; a `</think>` token in text is dropped, and
  a `</think>` the model spells in text is text;
- where the model writes a call's arguments as JSON (Inkling), a call whose
  header names no function, `<|message_model|><|content_invoke_tool_json|>`,
  is named by its object's `name` as a header would name it, by the same rule,
  and is held until it closes; one whose object names no function is its text;
- a repeated parameter keeps its first value, which has streamed;
- text after a call stays content, with or without its `</tool_call>`, but
  after one the model opens in its reasoning (below);
- a call the token limit or a stop sequence cuts ends as the table above says;
- JSON that would decode to a lone surrogate or nest past 122 levels keeps its
  text, which writes back as valid JSON, so that the call's arguments read back
  within the 128 levels the server reads where a request carries them deepest,
  as a `tool_use` block's `input` in a Messages history, five levels into the
  body;
- where a family's format lets a call open inside the reasoning block, as
  Qwen's does, a call the model opens there, before the block's `</think>`, is
  a call where one may follow, and the block's own `</think>` ends the
  reasoning, not the call: the text after the call is reasoning again up to
  that `</think>`, to the output's end where the model writes none. Chat sends
  it in `reasoning_content`, Responses in a `reasoning` item and Messages in a
  `thinking` block after the call's. An opening there that names no function
  ends the reasoning, and its text and what follows are content. In a format
  that does not, Flint's, Inkling 2's and Muse Glimmer's, a call's opening
  inside the reasoning block is reasoning.

`dev/tests/server/test_tool_call_reading.py` holds model outputs with the calls
and content they read as, and `dev/tests/server/test_chat_formats.py` Flint's,
Inkling 2's and Muse Glimmer's.

A strict tool's schema is checked against its JSON Schema dialect on arrival,
and every tool's arguments are framed through schema composition and local
references, which give each parameter its types. A strict tool's framed
arguments are closed, so that an object or an array takes nothing it does not
declare. Its values are written in the family's tags: raw text where any string
may be the value, whose pattern, format and length go unenforced; otherwise one
of the values each member of the value's union lists, as its text, or JSON of a
member that lists none, leaving out array item bounds and `multipleOf` above 64
and patterns the grammar cannot compile (look-around, word boundaries,
backreferences). The framed schemas of a request's strict tools, whose grammars
are built together, are limited to 16 MiB in all. Any other tool is framed when
a call first names it, for its parameters' types alone, which take no copy of
its root schema as a grammar does, and the request's such tools share another
16 MiB. A strict tool's parameter names follow the rule for a tool's name
(below). What a grammar writes reads back as written: raw text ends at its
first `\n</parameter>\n`, and an enumerated value that holds one returns 400.

A strict tool's schema must pass that check, nest at most 64 levels of JSON
objects and arrays, in which an object's `properties` map is a level of its
own, and reference no remote document, or the request returns 400, as it does
for one whose local references chain deeper than the server can follow in
framing its grammar, but under Inkling, whose grammar takes the schema as JSON,
unframed. Any other tool is declared as sent, and its parameters take the types
its schema declares, valid or not; the arguments of one whose schema nests
deeper or allows no object, whose references form a cycle or chain deeper than
the server can follow, or whose framing exceeds the budget stay text, as those
of a parameter it does not declare. In framing, a keyword that holds another
kind of value than it takes, such as the `null` Go writes for a nil slice,
constrains nothing, as one its dialect does not define, and so do a value that
is not a schema where one belongs, a type name that stands for no JSON type,
such as Draft 3's `any`, and a reference to nothing in the document.

A tool's name is written in its calls' tags and read back from them, so it
holds 1 to 256 characters in Unicode NFC, which a tokenizer such as Qwen's
keeps text in, other than `<`, `>`, line breaks and lone surrogates, and does
not start or end with whitespace; a `tool_reference` names a tool the same way.
A Chat tool or named `tool_choice` that gives no `type` is a function. A
Responses `namespace` function or custom tool goes by `namespace__name`, a
named `tool_choice` names it by its `namespace` and `name`, and its calls come
back with the `namespace`; another tool the request offers that goes by the
same name returns 400.

A Chat system or developer message may carry `tools`, function tools as the
top-level `tools` takes them, to offer them from where it occurs, as a client
that finds a tool during a conversation does:
`{"role": "system", "tools": [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]}`,
with or without `content`; `null` and `[]` offer none. The tools of the
top level and of every message share one name space, one `tool_choice` and
one grammar. A list that offers a name twice returns 400; a message that
offers a name again, as a client whose tool changed during a conversation
does, replaces its earlier definition, and calls follow the last one. Before
the first user, assistant or tool message, a message's tools are declared
after the top-level ones, as its text joins the leading system message, a tool
declared again there in the place of its first. After it, they are declared
where the message occurs, ahead of its text, in the block the template
declares tools with, wherever the template can declare them there
([tokenizer and chat templates](models.md#tokenizer-and-chat-templates);
`/status` `chat_template.later_tools` is then `in_place`): the turns before
the message keep their tokens, an earlier definition of a tool it declares
again among them, so the cache reads only what follows them.
Elsewhere (`top_level`) they are declared after the top-level tools, as
though the request had sent them there, a tool declared again in the place
of its first with its last definition: the request is served, and its
prompt changes from the top-level tools on, which the cache reads again. A
later request sends the top-level `tools` and the messages, the declaration
among them, as before, for the model to see the tools in the same place.

## Structured output

Chat's `response_format` takes `{"type": "json_object"}` or
`{"type": "json_schema", "json_schema": {"schema": ...}}`. Responses takes them
in `text.format`, the second without the `json_schema` object around its
fields: `{"type": "json_schema", "name": ..., "schema": ..., "strict": ...}`.
Messages takes a schema in `output_config.format` (or
`output_format`) as `{"type": "json_schema", "schema": ...}`. A schema nests at
most 64 levels of JSON objects and arrays, as a strict tool's does, cannot
reference a remote document, and cannot combine `unevaluatedProperties` with
`patternProperties`. Validation matches an answer's strings, with the `regex`
module, to the patterns of the schemas it can reach: where a schema can stand
or a `$ref` leads. The `regex` module writes out what a counted repeat repeats
once more than its minimum count (`a{3}` four times, `a+` twice, `a*` once),
nested repeats multiplying, and the patterns of a schema may write out at most
10,000 items of their parse more than they spell: a character, a class and each
of its members, a group and each of its branches (`[0-9]{4}` writes out four
more, `[0-9a-f]{4}` twelve). A group is written out again for each direction
and fuzziness other than its own that a call reaches it in, as a call in a
look-behind to a group outside one does, and `\X` counts as six items. A
pattern that turns on full case folding (`(?i)` with `(?f)` or `(?V1)`) is
refused.
`response_format` constrains generation and validates final output. A chat
template that reads a `response_format` variable is given the request's, in
Chat Completions' form whichever API sent it, and tells the model of it as it
is written to: Muse Glimmer's states a JSON schema in its system message. No
other template is given it, and the prompt then says nothing of the format:
clients should describe their output requirements in their own messages.
Matching one of an answer's strings to a pattern stops after 50 ms, and all of
its matches after ten seconds of processor time: the answer then fails with
`output_validation_failed`, a 500, or an error event in a stream.

Some keywords the output grammar does not enforce: `not`, `if`/`then`/`else`,
`dependentSchemas`, `dependentRequired`, `dependencies`, `propertyNames`,
`unevaluatedProperties`, `unevaluatedItems`, `contains`, `uniqueItems`,
`$dynamicRef`, `$recursiveRef`, draft 3's `extends`, `disallow` and
`divisibleBy`, a `pattern` with look-around, word boundaries or
backreferences, `minItems`, `maxItems` or `multipleOf` above 256, and `oneOf`,
which it enforces as `anyOf`. What happens to a schema holding one follows the
strictness the request asks for, as in the API it speaks:

- strict (`json_schema.strict: true` in Chat, `text.format.strict: true` in
  Responses; both default to false, as OpenAI's; Messages is always strict, as
  Anthropic's structured outputs are): refused with 400 before generation,
  naming the keyword and its JSON pointer, for example `unsupported output
  schema: uniqueItems at #/properties/tags is not enforced by the output
  grammar`;
- not strict: best effort, as OpenAI's `strict: false`. The grammar enforces
  everything else, and the answer is checked only against what it enforced: a
  reply that breaks only a keyword it did not enforce is returned as written,
  never a 500. The request logs one line naming the keywords, `Schema keywords
  not enforced · request N · uniqueItems`, counted in `/status`
  `structured_output.keywords_not_enforced` and
  `splash_schema_keywords_not_enforced_total{keyword}`.

Both look for these keywords only where a schema can stand. In an object that
only a `$ref` reaches, such as one under `components`, strict mode accepts
them, and the answer is checked there against `oneOf` as `anyOf`, not against
`not`, `if`/`then`/`else`, `contains`, `uniqueItems`, `unevaluatedProperties`,
`unevaluatedItems`, `$dynamicRef`, `$recursiveRef` or `disallow`, and against
the others as the schema writes them.

A strict tool's schema is never refused for such a keyword: its grammar leaves
the keyword out, and calls are not validated.

The JSON is the answer's first token where no reasoning comes before it, so a
small output limit is spent on the value; after reasoning, up to 64 whitespace
characters may set it apart, as the template's blank line after `</think>`
does. Between the value's own tokens the model may write up to 64 whitespace
characters, which takes pretty printing 15 levels deep at four spaces;
whitespace inside strings is content and unbounded. A required or named tool
call starts the same way.

## Images and PDFs

Images arrive inline as base64 `data:` URLs: Chat `image_url` parts, Responses
`input_image` items and Messages `image` blocks with a `base64` source; an image
URL to fetch returns 400. JPEG, PNG, WebP and GIF decode; any other image, one
cut short, or a JPEG of more than 100 scans (libjpeg's default progressive
scripts write at most 18) returns 400 `Could not process image`, the words of
Anthropic's API, on which Claude Code takes the image out of the conversation
and goes on.
An image file may hold up to 32 MiB and 33,554,432 source pixels
(`limits.image_source_pixels`, width times height before resizing), with an aspect ratio
up to 200:1, and is resized to at most `--max-image-pixels` (4,194,304 by
default). A JPEG may hold 67,108,864 (`limits.image_jpeg_source_pixels`):
past 33,554,432 it decodes at a half, a quarter or an eighth of its size, the
smallest still at least the size it is resized to, so its grid is the one its
own sides give. Its scans may pass over no more blocks than 100 scans of
33,554,432 pixels do (50 at its limit); past them, or past Pillow's own bound
of 178,956,970 pixels, it returns 400 `Could not process image`. An image past
its limit otherwise returns 400 `source image exceeds the pixel limit`, which
gives its pixels and the limit. Inkling 2
takes an image of any aspect ratio at its own size, padded to whole 40-pixel
tokens, and resizes only an image of more patches than the cap gives
(`--max-image-pixels` / 256: 16,384 patches at the default, which make 4,096
tokens) ([Vision](models.md#vision)). Muse Glimmer resizes every image into
whole 28-pixel tokens, of the grid nearest its aspect ratio, at most
`--max-image-pixels` / 1,024 tokens (4,096 at the default), and refuses with a
400 an image so narrow that one row of its tokens passes that
([Vision](models.md#vision)); `/v1/models` reports
`limits.image_aspect` 200 for every model, Inkling 2 included. A request
carries at most 1,024 images, PDF pages included (`limits.images`), and its
PDFs at most 64 pages together (`limits.pdf_pages`). When a request exceeds
the image count, the error identifies the oldest image the client sent so
it can remove that image and retry. Messages uses Anthropic block paths
(`messages.2.content.0.image`). Chat completions and Responses use paths
such as `messages[2].content[1].image_url` and
`input[2].output[1].input_image`. For Responses, only the current input can
supply a path. Stored history and rendered PDF pages have no image path.

At 150 DPI an A0 page rendered to PNG exceeds the source pixel limit. If
your pipeline can change the render resolution, Poppler can scale the longest
side to 5,792 pixels while preserving the aspect ratio. Even a square page
then fits under 33,554,432 pixels. Rerendering can change the pixels the
model sees even when its patch grid has the same dimensions. The 32 MiB
file limit still applies.

```sh
pdftoppm -png -scale-to 5792 drawing.pdf page
```

A request reaches the engine with its images' sizes and content digests and
none of their pixels. The engine asks for the pixels of the images it encodes,
those past the cached prefix it restores, as a request starts or resumes,
before it takes a lane. Splash sends them one image at a time, three
bytes a pixel at the size the model takes them (Inkling 2's padding included),
from its image cache, which decodes again only an image it let go of. The
cached prefix of a conversation holds its earlier images, so a turn's pixels
are mostly its new screenshots, however many the conversation holds; the
engine lets go of the pixels once the lane of the start that asked for them
takes them, or the request ends. The engine reserves up to 256 MiB of RGB
across foreground requests and another 256 MiB across normal and background
requests; where a tower that takes video loads (Muse Glimmer's) each limit
is 256 MiB and one video at its format's most, 1,445,068,800 bytes more: up
to 1.7 GB a class, which images alone may fill too, and 3.4 GB for both. This
is host memory, held while the start waits for a lane or for memory too, and
`--max-memory` does not count it ([memory and
context](server.md#memory-and-context)). Each occurrence past the restored
prefix counts, including repeats. A start needing more than its class's
limit returns 400 `limit_exceeded`. For example, 22 uncached
2048 × 2048 images on Qwen need 264 MiB. If other transfers leave too
little room, the server returns 503 `image_staging_busy` with `Retry-After`.
A token count alone reserves no RGB.
A request holds its images' data URLs, which the request body budget charges,
until it ends. A suspended request can ask for pixels again as it resumes,
even after output begins. A re-run after an engine restart can do the same.
`/status.images.pixels_requested` counts the images whose pixels the engine
asked for.

PDFs arrive inline too: Chat `file` parts with `file_data`, Responses
`input_file` items and Messages `document` blocks with a base64
`application/pdf` source. Each page becomes its text and an image of at most
1,048,576 pixels. PDF input supports base64 documents within a shared 64 MiB
source/rendering budget and 64 pages a request, each page one of the
request's images.
Model context and isolated rendering limits also apply. URL inputs, `file_id`,
opening passwords and citations are unsupported. PDFs render one at a time: a
request waits for its turn and renders without holding any of the server's
preparation capacity, so other requests prepare meanwhile. Each renders in a
process of its own, with no environment variables, sandboxed to read only the
system's libraries and fonts and Splash's runtime, and to write nothing, reach
no network and start no program.

Videos arrive inline as base64 `data:` URLs too, in Chat alone and only for
a family whose model takes them, Muse Glimmer: `video_url` parts, and the
template's other names for one, `video` and `input_video`, the URL a string
or `{"url": ...}` in the part's `video_url` field (`video`'s for `video`), of
`video/mp4` or `video/quicktime` and up to 64 MiB. Every other family refuses
a video part with 400, `video_url content is not supported` for `video_url`,
`video content is not supported` for `video` and, as for a part of an unknown
type, `unsupported message content part` for `input_video`; Responses and
Messages have none. A video decodes as macOS decodes it (H.264, HEVC and
the rest AVFoundation reads), its first video track upright as its transform
shows it, in a process of the engine binary of its own: one at a time, without
holding any of the server's preparation capacity, for at most 60 s and 1 GiB,
sandboxed to read only the system's libraries, its binary and the video, and
to reach only the system's video decoder; a file it cannot take returns 400
`video could not be decoded:` and the reason. Its frames are sampled as the
model's processor samples them, two a second, at most 600, in pairs, each
frame resized to the grid of 56-pixel cells nearest its shape, at most 256
cells; under a `--max-image-pixels` below 1,048,576 at most that value /
4,096, fewer than the 256 the model's processor gives a frame, as the engine
holds a pair to the patches that cap allows. Each pair is one of the
request's images (`limits.images`), of one frame's cells in tokens after the
time it begins (`Time: 1.5s`). A video the request resends is described from
a cache, and decoded again only where the engine asks for its pixels; a
request keeps its videos' frames in a temporary file until it ends. Those
files hold at most 16 GiB across all requests, each video's charged whole as
its first frame is decoded, and a video past what is left gets 503
`frontend_overloaded`, `video frame capacity is exhausted; retry shortly`.
`/status` reports that limit and what is charged against it, each video's
whole size from its first frame until its file goes, as
`http.video_frame_bytes`, `null` for a model that takes no video. A pair's
pixels count towards the RGB the engine stages, whose limit holds a whole
video of 600 frames for such a model: a pair of frames of 256 cells is 4.8
MB, and a 5-minute 720p video 1.42 GB. The 64 MiB upload is what bounds a
video's length: about 1.8 to 4.5 minutes of a real 720p clip at 2 to 5 Mb/s.

A model serving without vision refuses all of them with 400: one served with
`--language-only`, one of a family without a vision tower such as Flint, a
GGUF served without a projector, or an Inkling 2 or Muse Glimmer installation
that serves text because its source has no tower Splash serves or it has not
taken its tower in yet ([vision](models.md#vision)).

## Images and videos

A server started with `--generation` also makes images and videos, with the
models of [`splash generate`](generate.md) that are installed. A request never
downloads one: `splash generate` installs a model with its first use, or the app
on its Server page, and the server takes it from then on. So it is with what a
number of [steps](generate.md#steps) needs beside its model. `/v1/models` lists
them after the chat model, with `output_modalities` `["image"]` or `["video"]`, and
with what a request may ask of each in `generation`, a field of Splash's own:

| In `generation` | |
| --- | --- |
| `title`, `weights` | What the model is called, and `INT8` or `BF16` |
| `steps` | The numbers of steps, the default first, each with whether what it needs is `installed`; empty of a model whose file alone says how many |
| `size`, `max_pixels` | The default size, and the most pixels it makes |
| `picture` | The `field` that takes a picture, and whether it is `required`; `null` of a model that takes none |
| `license` | Its `url`, a `notice` of what it allows, and whether it `limits_use` |

```python
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
image = client.images.generate(prompt="a red fox in snow", size="1024x1024")
video = client.videos.create_and_poll(
    prompt="She turns and laughs.",
    input_reference=Path("photo.heic"),
    size="480x832",
    seconds="5",
    extra_body={"seed": 7},
)
client.videos.download_content(video.id).write_to_file("laugh.mp4")
```

The server runs `splash generate` for each, so its [options](generate.md#options)
say what a field takes and what it is when left out, and its limits hold here:

| Field | Of | Meaning |
| --- | --- | --- |
| `prompt` | all | Required, at most 32,000 characters |
| `model` | all | An installed model that makes what the path makes. Left out, the first in the [table](generate.md) that is installed and takes what is given, and one [in 16 bits](generate.md#16-bit-weights) only where none in int8 does |
| `size` | all | `WIDTHxHEIGHT`; `auto` is the default size |
| `seed` | all | The answer names the one used |
| `adapter` | all | A LoRA by its file's name in the folder of `--generation-adapters`, `NAME` or `NAME=STRENGTH`, or a list of them |
| `image` | edits | The images to edit, one or several, required. In JSON also `images`, as OpenAI has it |
| `input_reference`, `first_frame` | videos | The image the video starts from |
| `last_frame` | videos | The image it ends on |
| `reference` | videos | Images, videos and sounds to make it from, one or several ([references](generate.md#references)) |
| `seconds` | videos | How long it lasts |
| `steps` | all | In how many [steps](generate.md#steps) to make it, of those its model has |
| `fast_decoder` | videos | `true` for the [fast decoder](generate.md#the-fast-decoder) |
| `no_snapback` | edits | `true` to keep all pixels of an edit by Ideogram as the model made them ([Edits by Ideogram](generate.md#edits-by-ideogram)) |
| `attention_activations` | all | `int8` or `bf16`, in place of [what the model attends in](generate.md#what-attention-computes-in) |
| `sparse_attention` | videos | `true` for [sparse attention](generate.md#sparse-attention) |
| `disable_ane` | all | `true` to compute on the GPU alone, with which [the same seed](generate.md#the-same-seed) always gives the same output |

The body is JSON, or a form (`multipart/form-data`), which holds files as they
are, and a field of several once for each, as `image` or `image[]`. A form has at
most 64 parts in all, and a field in JSON at most 64 values. In JSON a file is a
base64 `data:` URL, or an object with that as its `image_url`. A path or another
URL is refused. A video and a sound are decoded in a process of the engine binary
of their own, sandboxed as a chat's video is, with the system's sound decoders for
a sound, and with at most 2 GiB.

Of OpenAI's other fields, `n`, `quality`, `output_format`, `response_format` and
`partial_images` may only ask for what there is: one PNG, whole, as `b64_json`.
`background` may only be `auto`, as the prompt is what asks for a
[transparent](generate.md#transparent-images) one. `user`, `safety_identifier`
and `moderation` have no effect, and any other field is refused.

By its license Ideogram's model may serve others through this server only without
commerce, and on the conditions of the license's section 3. A commercial service that
gives others the model, as this API would, takes an agreement with Ideogram.

An image's request is answered once it is made, with its `model`, `size` and
`seed` beside `data`. A client that leaves, or a `timeout` that passes, cancels
it. With `stream` true it is answered with server-sent events: OpenAI's
`image_generation.completed`, or `image_edit.completed` of an edit, with the image as
`b64_json` beside its `model`, `size` and `seed` and the seconds it was `made_in`,
without the wait for others, or an `error`; and before that
`image_generation.progress`, or `image_edit.progress`, which are Splash's own. One
comes as soon as anything in it changes, and at least every 2 seconds:

```
event: image_generation.progress
data: {"type":"image_generation.progress","status":"in_progress","progress":31,"stage":"denoise","step":3,"steps":8}
```

`status` is `queued` or `in_progress`, `progress` a percentage, and `stage` `read`,
`text`, `denoise`, `decode` or `write`, as `splash generate --json` names them, or
`null` before the first. `step` is the one of the `steps` that is being computed, and
`null` in any other stage; both are `null` of a model whose file alone says how many
there are.

`POST /v1/videos` answers at once with a job, whose `status` goes from
`queued` through `in_progress`, with a `progress` in percent and with the `stage`,
`step` and `steps` of an image's events, to `completed`, with the seconds it was
`made_in`, or `failed`, with an `error`. With `stream` true, which OpenAI has not here,
it answers with events that each hold the job as it then is, `video.progress` and at
the end `video.completed` or an `error`, and the job ends with its request, as an
image's does: a client that leaves before cancels it. The video is at `/v1/videos/{id}/content`, and before
that is there the path answers 409 `video_not_ready`. A `DELETE` stops the job
or removes the video. The list has the newest first, 20 a page unless `limit`
says otherwise.

One is made at a time, in the order they were asked for, and at most 16 wait;
further ones get 503 `generation_overloaded`. The last 32 videos that ended
stay, until the server stops: they are in a temporary folder that goes with it,
so download the ones to keep. A stop ends what waits or is made at once, not
after `--shutdown-timeout`.

Before each, the chat model gives its memory back as with
`POST /v1/memory/release`, unless it is answering, and the next request to it
loads it again: Qwen4-35B-A3B in 4 bits in 3.6 seconds on an M5 Pro. Both can
run at once and share the GPU, which slows them both.

## Responses state

With `store` true, the default, a completed or incomplete response is kept with
its input history in a store of the server process, at most 64 MiB, which
drops the least recently used responses first and is lost when the server
restarts. A response too large for it reports `"store": false`.
`previous_response_id` continues a stored response: its history comes before
the request's `input`. An ID the store no longer holds returns 404
`previous_response_not_found`, on which clients resend the full history.
`GET /v1/responses/{id}` returns a stored response and
`DELETE /v1/responses/{id}` removes it; an unknown ID returns 404.
`/status.response_store` reports the store's entries, bytes, evictions, hits and
misses. Responses automatic truncation and unsupported history edits return
errors.

## Judgment contracts

`POST /v1/systemone` accepts the [TypeSafe System One](https://docs.typesafe.ai/)
request and response shapes: `noul`, `choice` and `score` questions over a shared
state. It works with the official `typesafe-sdk` (verified with 0.7.0). Use the
actual served model ID, not a hosted Jev model name; `/v1/models` answers both
OpenAI model discovery and the SDK's `models.list()`.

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

`POST /v1/judgments` scores one [SemIf](https://github.com/TheoLeeCJ/SemIf) row of
2–16 options and returns raw option logits:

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

`POST /v1/judgments` preserves SemIf's `direct-options-v1` JSON serialization,
system prompt and A–P option order. It returns the exact rendered prompt's SHA-256
(each lone surrogate read as U+FFFD, as every prompt is tokenized),
answer token IDs, raw option logits, normalized probabilities and zero completion
tokens. Every answer label must round-trip as one token, including at the actual
assistant prompt boundary. Prompts render without thinking, as effort `none`
renders them. A model that opens its reasoning itself (Flint), which no effort
turns off, would open it where the generation prompt ends: its prompt ends with
an empty think block, `<think></think>`, and the answer slots are read after it,
where its answer starts. Muse Glimmer's, which opens its reasoning itself too,
ends after its generation prompt's `<|start|>assistant` with an empty message
to `self` and the opening of its answer,
` to=self<|message|><|eom|><|start|>assistant to=user<|message|>`. Besides the
row it takes `model`, `timeout`,
`priority` and `cache_salt` as the generation APIs do ([request
fields](#request-fields)); other generation controls return errors rather than
silently changing the scoring protocol. A row's text is text to the model, as a
message's is: evidence that spells `<|im_end|>` ends no turn. SemIf-derived code
retains its MIT notice in `server/dialects/scoring.py`.

`POST /v1/systemone` requires the served `model`, a string/object/array `state`,
and a nonempty `questions` map, and takes `cache_salt` as the generation APIs
do. Instructions may be omitted, null or structured;
criteria descriptions may also be structured. Noul criteria may be omitted.
Choice and score domains contain 1–255 entries. Singletons return their sole
answer without inference. Other domains use deterministic, distinct single-token
slots selected from the tokenizer. All questions are validated before any inference.
A request holds at most 64 questions and 1M total prepared prompt tokens;
larger batches are rejected before any inference.
Questions run sequentially within a request under one shared deadline, allowing
prefix reuse without filling the admission queue; independent HTTP requests still
share the scheduler. Disconnects and timeouts cancel the current question.

Preparation renders each prompt once, then enforces the context limit and the
batch token budget before the per-slot boundary checks. A label can change only
the tokens after the prompt's last message boundary (`<|im_end|>`, Flint's
`<|assistant|>`, Inkling 2's `<|end_message|>` or Muse Glimmer's `<|eot|>`),
which the tokenizer encodes on its own, so each check encodes
that end with the option appended rather than the whole prompt. The checks
observe the request deadline and stop when the client disconnects.
Prompts that exceed the context limit are rejected, not truncated.

System One validation uses 422 `detail` arrays; successful responses contain
`model`, `answers`, and `usage`, plus an `x-typesafe-request-id` header. SDK model
discovery reports an empty `release_date` because Splash records none for a model.
The official SDK is a client only, not a server dependency. API compatibility does
not imply Jev weights, accuracy, proprietary confidence semantics or calibration.

These are local model scores, not calibrated confidence. Probabilities are a
softmax over the declared answer slots. Choice/score `confidence` is normalized
entropy concentration, `1 - H(p) / log(K)`, not an estimate of correctness.
Score answers are probability-weighted level indices. Measure accuracy and
calibrate on representative held-out data before using decision thresholds.

## Status, readiness and metrics

`GET /status` returns instance identity and the effective context limit as JSON,
in which a number that is not finite is `null`. Proxy consumers can use these
fields; additional fields may be added:

| Field | Meaning |
| --- | --- |
| `requests.submitted`, `completed`, `cancelled`, `timed_out`, `failed` | Native request counters since engine start; a request a stop sequence ended counts as `completed`, not `cancelled`, and one that reached its deadline (the request's `timeout` or `--request-timeout`) as `timed_out`, not `failed`, which counts the engine's own failures |
| `active_requests` | Each request the engine holds, ordered by `id`: its `id`, `phase` (`queued`, `waiting_resources`, `waiting_prefix`, `prefill`, `decode` or `waiting_mask`), `priority`, `prompt_tokens` and how many of them are encoded (`prompt_processed`, cached ones included), `generated_tokens` of `max_new_tokens`, where a block-sparse target keeps its KV (`kv_mode`: `resident` or `spill`, only while its KV can go to the SSD), and `age_ms` since it arrived |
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
| `disk.written_by.states`, `kv_demotions`, `kv_copies`, `kv_window_parts`; `disk.kv_rewrites`, `kv_rewritten_bytes` | What the [SSD cache](server.md#ssd-cache) wrote since engine start by class: states (evicted ones and restore points' alike), KV pages demoted as they left memory, and KV pages copied ahead, each the parts of a block's copy it wrote, and of those two the window parts of a model with a sliding window; a spilling request's writes through are under `kv_spill`. States count as each write starts, at the state's size, failed writes too; the KV classes as each write lands, at what each part's slot counts; so the classes do not sum to `written_bytes`, which counts each write's host pages as it is submitted. `kv_rewrites` counts the KV pages written again after a full cache gave their copy up while memory still held them, and `kv_rewritten_bytes` their bytes |
| `disk.damage.checksum_failures`, `cut_copies` | Damage the persistent cache's files showed since the engine started: copies taken back whose first read failed their checksums, each given up and recomputed by the request that needed it, and records that lay past the end of a file found cut short at the start, left behind. The log says each: a damaged copy once with its file and slot, a file cut short once with how short it is and how many of the restore points its records describe the start took back |
| `disk.write_behind.waiting`, `durable`, `unneeded`, `refused` | The restore points the [SSD cache](server.md#ssd-cache) copies ahead: those queued for their copies, the one being copied among them (`waiting`), and since engine start those copied (`durable`), gone on from first (`unneeded`) and not copied for want of room or a file that takes writes, or left at a clean stop while the write budget is spent (`refused`). An idle engine can report points waiting. Without `--persistent-cache` a point is copied only while a reclaim has reached cached KV or a state with no copy on the SSD within the last minute, 10 s after its publication once its request has ended; otherwise it waits for memory to run short, which may never happen, and is not work the engine owes. With it a point is written once it falls due, 2,048 tokens past its conversation's last point written or being written, and the newest at a clean stop (up to 6 s), so there `waiting` is SSD work still to come and the newest point of each conversation short of that |
| `kv.window` | For a target with sliding-window layers, its [windows](internals.md#sliding-windows): the `window_pages` a row's window and a state's tail read, the `pinned_blocks` states' tails hold, the `window_units` blocks hold (a block holds its window unit while a state's tail holds it), the `upgrades` of blocks that took the page of a writer that computed them again, and the `refused_states` not published because a block of their tail held no window unit; absent for other targets |
| `memory_plan.budget.kv_window` | For a target with sliding-window layers, the `floor_pages` of window units a lane holds whole beside its blocks' base pages (its window, its command and one block more), by which one request's KV capacity is counted; absent for other targets |
| `memory_plan.budget.concurrent_requests` | The requests the planned memory runs at once beside one request of the served context: the lanes, up to `maximum_batch_width` (`--max-concurrent-requests`), whose states fit beside its KV and what a spilling target holds from its start, in `dynamic_budget_bytes`; on a target whose KV spills, where the served context is past the resident one (`context_bounds.resident`), beside what that request holds in memory with its KV on the [SSD cache](server.md#kv-on-the-ssd), as the engine runs it: its floor, its lookup index and its readers. Where it is less, further requests wait for a lane's memory although lanes are free, and the start logs it; `more_requests_context_tokens` is then the most context that leaves room for one more lane's state (`--max-context`), and `more_requests_bytes` what the state and KV budget lacks for one more beside the served context (a larger `--max-memory`, or a smaller `--expert-memory` where the routed experts stream); both 0 where every lane fits |
| `memory_plan.budget.typical_requests` | The requests the planned memory runs at once where each holds a typical context, `context_tokens` of 4096, 16384 and 32768 up to the context served (a longer one is not listed): the lanes, up to `maximum_batch_width`, whose states and KV of that context fit together in `dynamic_budget_bytes`, each placed beside those before it as admission places a request of its tokens: its KV in memory where it fits and, on a target whose KV spills, past the history a row reads whole, on the SSD cache where it does not, if its floor, its lookup index and its readers hold less than its KV. Where the lanes' requests are far shorter than the served context, `concurrent_requests` understates them; the start logs these where they or `concurrent_requests` are short of the lanes |
| `memory_plan.budget.kv_smallest_extent_pages` | The KV layout's smallest extent, in pages, to which the startup runway (`minimum_dynamic_bytes`) rounds its warmup blocks' pages up |
| `memory_plan.model.memory.page_table_bytes`, `window_table_bytes` | The decode arena's page tables of one page a lane, in whole host pages, as a target without a window holds them, and what a windowed target's tables of its window unit's pages add to them; `shared_decode_bytes` counts both |
| `memory_plan.budget.context_bounds` | What bounds `maximum_context_tokens` ([memory and context](server.md#memory-and-context)): the model's `window`, one request's KV in memory (`resident`), the longest context a block-sparse target's floors hold (`spilled`) and its SSD cache's room holds (`disk`), the `--max-context` asked for (`asked`, 0 for the automatic context), and the `bound` that sets the limit: `asked`, `model`, `memory` or `disk` |
| `memory_plan.budget.host_held_back_bytes` | The expert store's chunks above its floor, which it started without and the memory ledger grows into as the host allows ([memory and context](server.md#memory-and-context)): no memory at the start, but among the fixed bytes, so that the context and the KV the plan holds are the limit's |
| `memory_plan.budget.cached_states_bytes` | Of the dynamic budget, the room kept for cached states beside one request's K/V where the routed experts stream: as many states as the K/V capacity holds the tails of (a windowed layout's), taken from the experts, so that the K/V reaches its capacity with them held; 0 where the experts load whole or the layout has no window |
| `ane_ffn.state`, `share`, `minimum_rows`, `reason` | The prefill FFN's [Neural Engine split](internals.md#neural-engine-prefill): `split` while it serves, over commands of `minimum_rows` rows or more, at most `share` of the FFN's channels (where commands of two steps take a larger share than those of one, `reason` gives both); `off` when the start left the GPU alone (`share` and `minimum_rows` 0); `stopped` once it stopped while serving, until the engine restarts. `reason` is the start's outcome, or why the split stopped |
| `ane_ffn.split_commands`, `evaluations`, `ane_ms`, `reruns` | Prefill commands the split ran since engine start, the Neural Engine's evaluations in them and its milliseconds over them (each evaluation's from the GPU's signal to start it to its report); and the chunks the GPU ran again alone after the split's work for them failed |
| `verify_rows` | The rows decode cycles verify ([drafts](models.md#drafts), `--verify-rows`): `auto` where each cycle's step is the one of the most expected accepted tokens per measured cost, with what its cycles show a long history adds to it, every row of which its lanes' trees fill is verified, or, where the target's experts stream, each cycle verifies the rows whose chance of a token is worth their time by its cycles' cost line (the default), `all` where each verifies every row of a draft's block a lane, whatever output the lane has left (`--verify-rows all`) |
| `step_residual_ms` | Under `--verify-rows auto`, for each lane count whose decode steps a start measures (`b1` to `b8`, then `b16` and `b32` below the start's lanes, and the start's lanes), its decode cycles' wall time, at most twice their predicted cost, less that cost, a mean in which each cycle counts a 64th less than the one after it; a count memory kept from its measurement has its cycles priced from the widest measured one. `null` before such a cycle, and where the target's experts stream or under `--verify-rows all` |
| `model_timing.prefill.last_gpu_ms`, `total_gpu_ms` | GPU time of the last prefill command, and of all since engine start, warmup included: each from its first Metal command buffer's start to its last one's end, so with the Neural Engine split it spans the GPU's waits on the Neural Engine; a chunk's image encodes, a command of their own ahead of it, add theirs, as a chunk run again adds the rerun's |
| `metrics.decode_tokens_per_second` | Aggregate native decode throughput, not a request's end-to-end rate |
| `metrics.decode_wall_ms` | Total wall time of the decode commands on the GPU, from submission to completion |
| `metrics.decode_cycle_ms` | Total engine time of the decode commands, each from the previous command's completion, or the end of the pause after it (`--gpu-share`), or its plan after idleness, to its own: the GPU command plus the host work between commands |
| `metrics.decode_gap_ms` | Every interval a request saw between two of its token events after its first, since engine start, undivided by the tokens an event carries (`itl_ms` divides it): what a streaming client waits between chunks, whatever the engine ran meanwhile. `p50`, `p95` and `p99` within a factor of two, `max` exact, `total` and `samples` |
| `metrics.decode_gap_causes` | The decode gaps since engine start longer than the bound the scheduler sizes contended prefill work by (`scheduler.decode_gap_target_ms`), each counted once under the first cause that held in it: `prefill_unit` (a prefill command or pass ran), `claim_wait` (the lane's memory claim waited for memory on its way back, or to retry what the host refused), `ssd_read` (the decode command that ended it read from the SSD: experts the store missed, or spilled K/V), `pool_release` (a pool gave a unit back), `replan` (a plan was made again) or `other`, a GPU share's pause among them, each with its `gaps` and their `ms`; and of the gaps a prefill unit caused, the time those units took (`prefill_ms`) |
| `metrics.ttft_parts_ms` | Each request's time to its first token since engine start, split by what held it, each interval counted once by precedence, the parts of a request summing to its native TTFT: `own_prefill` (a prefill command in flight carried its prompt's rows), `claim_wait` (its memory claim waited for memory on its way back, or to retry what the host refused), `decode` (a decode command ran), `other_prefill` (another request's prefill command ran), `unit_wait` (the next prefill unit waited, with nothing running, for a decoder whose memory was on its way back, at most as long as the last unit took) and `rest` (the host, admission, idle, a GPU share's pause), each in the shape of `metrics.decode_gap_ms`. The native log has one line per request at its first token with the same six parts |
| `scheduler.decode_gap_target_ms`, `contended_prefill_ms` | The decode gap the scheduler sizes contended prefill work by (`--decode-gap`), which bounds a decode cycle's predicted time too while a prefill of its priority waits, except under `--verify-rows all`, at a lane count no step table prices and on a model whose experts stream, and the wall time of each prefill unit (a command, or one pass of it) that ran while a request of its priority or a higher one decoded, in the shape of `metrics.decode_gap_ms`, its `p50`, `p95` and `p99` within a millisecond and never above `max` |
| `scheduler.prefill_units`, `pass_commands`, `abandoned_pass_commands` | Prefill units run since engine start, commands split into passes over the model's layers, and commands abandoned between passes for any reason |
| `scheduler.bound_cuts`, `index_page_conflicts`, `replans` | Times the scheduler cut the leader's rows to fit a prefill unit, excluded a request because the command reached its limit for lanes with index pages, or retried a plan because of memory limits, a state capture boundary or a switch to `spill` |
| `scheduler.prefill_unit_causes` | The prefill units since engine start by what sized them: `uncontended` (no request of the unit's priority or a higher one decoded), `cut` (the leader's rows its measured cost puts within the decode gap target), `floor` (the fewest rows a contended unit takes, 512 or the Neural Engine split's least where more, where fewer fit), `rest` (the rest of the leader's prompt, whole or in two halves) and `group_pass` (a pass of a command in passes), each with the wall time of its units in the shape of `contended_prefill_ms` (`ms`), their `rows` and `lanes`, and the units an overdue request led (`overdue_leaders`), and the time overdue long prompts took of them from the long-prompt share of prefill time, leading requests that would lead them otherwise (`long_prompt_ms`, as the share counts it: the time its commands' rows took, image encoding left out) |
| `memory_governor.host_telemetry` | The host's memory as macOS counts it, beside the governor's estimate, which no rule acts on: the engine process's `phys_footprint_bytes` and the part of them macOS holds `compressed_bytes`, the host's `file_backed_bytes` (its file cache, active and inactive alike) and `inactive_bytes` (its inactive and speculative pages, file-backed and anonymous alike: macOS splits neither queue), and the file cache macOS keeps however short memory is (`filecache_min_bytes`, `vm.vm_page_filecache_min`); `null` where macOS does not report it |
| `memory_governor.accounts` | Each account of the engine's memory ledger, by the `name` its owner gives it (`kv`, `states`, `fixed`, or a model pool such as `experts`): its `floor_bytes`, `current_bytes` and `cap_bytes` (the bound its growth approaches), its `unit_bytes`, and the units it took (`grows`) and gave back (`shrinks`) since engine start |
| `memory_governor.owed`, `claims` | The `bytes` the `transfers` in flight or owed free when they land, the part of them owed to requests waiting for memory (`to_claims_bytes`) and the oldest transfer's age (`oldest_ms`); and the requests `waiting` for memory, the `bytes` they lack and how long the oldest has waited (`oldest_ms`) |
| `memory_governor.count_checks` | How the ledger's takes kept to its counts since engine start: the times it took memory for a claim on a count that covered what the claim lacked (`covered`); of those, the times it freed less though nothing it reached waited for a transfer and no allocation was refused meanwhile, by the host, the engine's limit or the driver (`overcounted`); and the releases of a lane's pages, taken first for a claim, that freed less than they counted as far as the claim lacked it, no allocation refused meanwhile (`short_releases`). A nonzero `overcounted` means a count promised memory its takes did not free, so a claim waited or came up short where it should have been met: unless a transfer in flight held what was counted, an accounting defect to report with the engine's log, which logs the ledger's decisions |
| `loop.max_tick_ms` | Longest whole iteration of the native loop: handing it the input its reader thread took in, a control pass and an engine step. The reader thread reads one request frame ahead meanwhile, so a frame write may wait up to one loop step: one that waits 30 s (`loop.stall_budget_ms`) fails the engine; while requests are pending the server asks for status every 10 s and fails an engine whose loop does not answer within 30 s. |
| `loop.stall_budget_ms` | The longest one whole iteration of the native loop (its input, a control pass and an engine step) may take, 30000: a request frame waits at most this long before the loop takes it, and a status request is answered within it |
| `loop.tick_host_ms` | The engine's host time in each step that submitted a command, from its first planning call (admission) to the command's submission, since engine start, in the shape of `metrics.decode_gap_ms` |
| `metal.pipelines_created_while_serving` | The kernel pipelines Metal created since Ready, each one no warmup of the start created ([warmup and pipelines](internals.md#warmup-and-pipelines)): its request, and the loop, waited for it, a load of milliseconds or, when the shader cache is cold (after an install or a macOS update), a compile of up to seconds. The native log names each once, with its function constants and time, as a warning where it took 100 ms or more |
| `maximum_context_tokens` | Declared context limit; available memory may limit admission |
| `gpu_share.percent`, `gpu_share.paused_ms` | The share of the time the engine keeps the GPU at work (`--gpu-share`, `POST /v1/gpu-share`), and the time it paused since engine start to pay what its commands owed, a pause an idle engine paid included, each counted as it ends ([GPU share](internals.md#gpu-share)). Below 100 the decode's GPU time in `model_timing` spans the pauses: a decode command's span starts at the draft-ahead tail the command before it left on the GPU, which runs as the pause begins |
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
| `generation` | With `--generation`, the [images and videos](#images-and-videos) `running`, `waiting` and `kept`, with the most that wait (`waiting_capacity`) and stay (`kept_capacity`); `null` otherwise. `http.media` has how many requests for them are being answered |
| `console.dropped_lines` | The console lines, the server's and its engine's, dropped since the server started because stdout or stderr stopped draining with 1024 lines waiting; the log marks each gap with a `Warning · N console lines dropped …` line ([console](server.md#console)) |

The HTTP listener opens after the first engine is ready. `GET /health`
normally returns 200 with `{"status":"ok"}`, including during memory
pressure and routine engine restarts. If a failed engine has not
exited after the two 15-second stop periods, it returns 503 with
`{"status":"engine_exit_overdue"}` until that process exits. This check
never waits for an engine response. Use it to alert an operator. Starting
another server while the old engine is still alive can exhaust memory.
A 503 with `frontend_overloaded` instead means the HTTP connection pool
is full. Use `/ready` to decide when to send requests.

`GET /ready` is 200 while the engine's own `ready` is true and the server
admits requests: from a stop's first signal, as it drains, it is 503. While
the engine loop is busy, `/ready` keeps its last answer until the loop has left
status requests unanswered for 30 s; a loop that leaves a status refresh unanswered
that long fails the engine, which then restarts. `/ready` stays healthy under
warning pressure, and reports 503 while macOS reports critical pressure;
requests already running continue, and one that needs more memory is suspended
until the pressure lifts.

`GET /metrics` exports in Prometheus text format the `requests`,
`memory_actual` and `metrics` fields above, the status's scheduler, KV, cache,
admission and image counts, the SSD cache's quota, limit, use, volume space,
write budget, what holds its writes back, the bytes it read and wrote and those
it wrote over the last hour and day, and
readiness, memory pressure, thermal state and the GPU share with its time
paused. It also exports the decode gaps,
the scheduler's gap target, contended prefill units, bound cuts, index page
conflicts and replans, the memory ledger's owed and claimed bytes and per account
`splash_memory_account_bytes{account,measure}` (`floor`, `current`, `cap`)
with its grows and shrinks, the streamed experts' chunks, shrinks
and regrows, the requests that converted to `spill`, the loop's longest tick,
and the p99 and longest of its steps' host time to a submitted command; the
table's other fields are in `/status` alone. Each metric comes under its
`# TYPE` line: a counter for a name that ends in `_total`, a gauge otherwise.
`splash_kv_free_allocated_pages` counts free pages of allocated extents, not
remaining capacity; memory headroom is `splash_memory_headroom_bytes`. Consumers
should tolerate missing native fields while the engine is unavailable, and
counter resets after an engine restart. A proxy that displays per-request token
counts must read them from the responses' usage
([request fields](#request-fields)).

`/metrics` also exports fixed latency histograms in seconds, with a bounded
set of stages in `/status.latency`. HTTP duration includes body upload and
response writing for admitted API requests, without those for images and videos,
which say themselves how long each was `made_in`. Preparation, queue, template,
tokenization, output grammar preparation and image preparation are measured
separately; preparation includes its nested stages. Tokenization covers the
encoding call, including reuse when available. Histogram buckets are cumulative
and labeled by upper bound. HTTP TTFT (`http_ttft`) starts before upload and
ends at the first native token event; native TTFT (`metrics.ttft_ms`,
per-request `request_latency.ttft_ms`) starts when the engine receives the
request. Output intervals are between native token events, which can contain
multiple speculative tokens; they are not per-token latency. Native queue
timing is recorded from successful completions. These histograms live with the
HTTP process and survive a native engine restart.

For slow tool-bearing requests, the `latency` section of `/status` separates
preparation, tokenization, grammar preparation, native queueing and HTTP TTFT.
Grammar preparation includes construction, compilation/cache lookup and
per-request cloning; it does not include generation-time masks. The
`grammar_cache` counters show whether compiled output grammars are reused. Tool
definitions still contribute tokens to the prompt; saving their JSON alone
cannot avoid model prefill.

Exact-prefix caching reuses model work while the server runs, and across
restarts with `--persistent-cache` ([persistent cache](server.md#persistent-cache)).
Chat requests also reuse tokenized history at literal message-end boundaries,
with images and with tags a message quotes as without, where the family's
boundary is one added token of the tokenizer and no other holds it.
For prompts without quoted tags, the server can also reuse tokens within an
edited message. After 32,768 characters of uncached text, it looks for a safe
boundary before the last message ends, either after a word followed by a space
or after a newline followed by a word. If it finds one, it starts a new segment
and repeats the search. Otherwise it encodes the remaining text in one piece.
A later prompt can reuse a segment if its text and the next character match. This
applies to byte-level BPE tokenizers whose splits are Qwen's, Inkling 2's or
Flint's pattern (a GGUF's `qwen35`, `qwen4`, `inkling2`, `llama4` and `flint`
profiles) and whose added tokens hold no space or newline.
This process-local cache retains the newest prefix of up to four conversations a
lane (`--max-concurrent-requests`), sixteen at the default four, in storage
sized for four prompts of the served context however Python stores their text
(24 bytes a token) and however many lanes there are, and a request reuses only
the history of requests of its own `cache_salt`.
`/status.tokenizer_cache` reports its usage: `hits` and `misses` count the
prompts long enough to look up (4,096 characters through their last message
end) that found a cached prefix and that did not, and `evictions` the prefixes
dropped to make room. It does not alter prompt text, token IDs or the GPU KV cache.

## Errors

An error is answered as the API of its path answers it, whatever the method
and whether the request was read past its request line. OpenAI's paths, and
every path no other API has, answer `{"error": {"message", "type", "code"}}`,
with `type` `server_error` for a 5xx status and `invalid_request_error`
otherwise.
`/v1/messages` and the paths under it answer as Anthropic's API does,
`{"type": "error", "error": {"type", "message"}}`, with Anthropic's type for the
status, such as `overloaded_error` for 503. `/v1/systemone` answers invalid
requests with 422 `detail` arrays and every 503 with 529. Every 503, and every
529, carries `Retry-After: 1`, unless the engine says when a retry may succeed,
as `kv_write_budget` does. While the engine restarts (`engine_recovering`,
`runtime_unavailable`) it is the seconds until the next bound on the restarted
engine's start: ready as long after its spawn as the engine before took to
start, then up to 30 s more while it waits for memory the Mac refused, then the
start's timeout; before the spawn, while the restart waits for its backoff or for the engine before to
exit, as long after the later of now and the time the restart is due. It is
at least 1, and at most 59, the longest the JavaScript OpenAI and Anthropic
SDKs follow. A connection the server refuses before reading any of its
request, as when every connection slot is taken
([request limits](#request-limits-and-timeouts)), gets one fixed 503 whatever
its path, `/v1/systemone`'s included: OpenAI's `server_error` with code
`frontend_overloaded`. The codes a client may act on:

| Status | `code` | Meaning |
| --- | --- | --- |
| 400 | `invalid_request_error` | A malformed request, or a field Splash cannot honor; the message names it. |
| 400 | `limit_exceeded` | The [images and videos](#images-and-pdfs) past the restored prefix need more RGB than the engine stages: 256 MiB, and one video at its format's most beside it for a model that takes video. Send fewer or smaller images or videos. |
| 400 | `context_length_exceeded` | The prompt exceeds the context limit, or leaves no room in it for output; the message names both counts (`prompt exceeds the context window: N tokens > M maximum input tokens`, in Messages Anthropic's `prompt is too long: ...`). Also a request that cannot fit even alone, in memory or in the SSD cache's quota (`--max-cache-disk`), one included that memory has no room for beside the cached prefix it reuses and whose images do not fit without that prefix: its message names its tokens and, where the engine can say it and its prompt is what does not fit, the prompt tokens memory or the quota holds it now (`prompt does not fit in this server's memory: N tokens > M tokens it holds for this request now`, in Messages `prompt is too long: N tokens > M maximum input tokens ...`), and what helps (a shorter conversation or a larger `--max-memory`, `--max-cache-disk` for the quota, for a request with images a smaller image, `--max-memory` or `--max-image-pixels`); retrying it unchanged fails the same way, so agents compact as for an overlong prompt. The console line keeps the engine's code (`capacity_exhausted`, `kv_disk_quota`) and its sentence, with the same advice. |
| 400 | `request_quarantined` | The engine had started this request at each of two engine failures in a row, a failure while it ran only re-runs not counted; Splash refuses it for an hour after the second failure, or until the server restarts, and retrying within that hour fails the same way ([engine restarts](server.md#engine-restarts-and-sleep)). |
| 400 | `generation_failed` | An [image or video](#images-and-videos) could not be made of what was asked, and the message says why; 500 where the engine ended without an answer, and a retry may succeed. |
| 401 | `authentication_error` | The API key is missing or wrong. |
| 403 | `forbidden` | A Host or Origin the server does not serve; the message names the flag that admits it. |
| 404 | `model_not_found` | `model` is neither the served ID nor an alias, or no installed model makes the [image or video](#images-and-videos) asked for. |
| 404 | `previous_response_not_found` | The store no longer holds a Responses `previous_response_id`. |
| 408 | `request_timeout` | The upload stalled or ran past its time. |
| 409 | `video_not_ready` | The [video](#images-and-videos) is not made yet, or failed. |
| 413 | `request_too_large` | The body exceeds `--max-request-size`. |
| 415 | `invalid_request_error` | The body is not `application/json`, or for an [image or video](#images-and-videos) a form, or is compressed. |
| 500 | `engine_failed` | The engine failed in a way a restart would meet again, or failed 6 times in a row, and Splash stopped restarting it; the server exits with status 69 ([engine restarts](server.md#engine-restarts-and-sleep)). |
| 500 | `model_result_invalid` | The model produced a non-finite result for this request; others continue ([failures](internals.md#failures-and-crash-traces)). |
| 500 | `internal_server_error` | A fault in the server, not in the request; the console names the error's type and the server line it arose at. |
| 501 | `not_implemented` | The request's method is not one the server has. |
| 503 | `engine_recovering`, `runtime_unavailable` | The engine is recovering. Splash can retry once before output begins, unless the old process is overdue to exit ([engine restarts](server.md#engine-restarts-and-sleep)). `engine_recovering` refuses a new request (`engine is recovering; retry shortly (last failure: …)`), and `runtime_unavailable` ends one whose engine stopped under it (`the inference engine stopped unexpectedly. Retry the request`). While the old process is overdue to exit, both say instead that `engine recovery is blocked because the previous engine has not exited. Check /health and retry when /ready returns 200`. |
| 503 | `server_shutdown` | The server is stopping: requests that arrive or are still running get it. |
| 503 | `frontend_overloaded` | The server holds `--queue-size` requests, every connection slot holds a request ([request limits](#request-limits-and-timeouts)), or a shared input budget, the [video frames'](#images-and-pdfs) 16 GiB or request preparation is full; retry. |
| 503 | `generation_overloaded`, `generation_unavailable` | 16 [images and videos](#images-and-videos) wait already, or the disk could not hold the files of the request; retry. |
| 503 | `image_staging_busy` | Other requests hold the space needed to receive the [images](#images-and-pdfs). Retry after the indicated delay. |
| 503 | `resource_timeout` | The request waited for memory, or for the SSD cache's room for its KV, and got none in time; retry, or free memory. |
| 503 | `mask_timeout` | The server left the request's token mask unanswered for 5 s; retry. |
| 503 | `kv_unreadable` | KV of an earlier part of the request could not be read back from the SSD cache, which gave the copy up; a retry recomputes it. |
| 503 | `kv_write_budget` | The request's KV does not fit in memory and would go to the SSD cache, whose `--max-cache-disk-writes` budget is spent until it refills; `Retry-After` says when it covers what spilling requests were promised again. |
| 503 | `runtime_busy` | The server could not hand the request's token mask to the engine: its mask queue was full or the engine connection failed; retry. |
| 504 | `request_timeout` | The request's `timeout`, or `--request-timeout`, ran out. |
| 505 | `http_version_not_supported` | The request is not HTTP/1.0 or HTTP/1.1. |
